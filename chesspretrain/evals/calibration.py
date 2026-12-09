"""
Certainty where a position is forced, uncertainty where it is open.

At every move of the held-out games, the position is replayed with python-chess
and its number of legal moves is counted, while the model's predictive
distribution over the next token (the origin square of the move) is read from a
teacher-forced pass. If the model has learned the game, its distribution should
be sharp where the position is forced (one legal move: the reply to a check
that has a single escape, the only piece that can move...) and spread where it
is open (thirty legal moves in the starting position).

Three measures per position: the entropy of the distribution (in bits, over the
67 tokens), the probability of its most likely token, and the probability mass
on the squares that hold a legal move. The positions are bucketed by their
number of legal moves, and the Spearman correlation between the branching and
the entropy (positive) and the maximum probability (negative) is reported.

The forced positions (exactly one legal move) are also a test of accuracy: does
the model predict the move that must be played?
"""

import chess
import torch
import torch.nn.functional as F

from ..data import MAX_PLIES
from ..play import DEVICE, compute_logits, to_move

BUCKETS = [("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), ("10-19", 10, 19),
           ("20-29", 20, 29), ("30-39", 30, 39), ("40+", 40, 128)]


def replay_positions(games):
    """
    For each game, the position before every move: its number of legal moves and
    the squares that hold one, one entry per move, in order. The position before
    the end token is included: it is a position where no move is played. Games is
    a tensor of tokens as returned by load_games.
    """
    replays = []
    for game in games.tolist():
        board, positions = chess.Board(), []
        for k in range(MAX_PLIES + 1):
            legal = list(board.legal_moves)
            positions.append((len(legal), sorted({move.from_square for move in legal})))
            if k == MAX_PLIES or game[2 * k + 1] > 63:  # the end token, or the end of the row for a game that was cut
                break
            board.push(to_move(board, game[2 * k + 1], game[2 * k + 2]))
        replays.append(positions)
    return replays


@torch.no_grad()
def distributions(model, games, batch_size=500):
    """
    The model's distribution over the token that follows each position: a tensor
    of shape (games, LENGTH, 67). Entry (row, position, token) is the
    distribution over the token at row position position + 1: the origin square
    of move k is decided at position 2k, its destination at position 2k + 1.
    """
    probabilities = []
    for start in range(0, len(games), batch_size):
        inputs = games[start:start + batch_size, :-1].to(DEVICE).long()
        probabilities.append(F.softmax(compute_logits(model, inputs), dim=-1).cpu())
    return torch.cat(probabilities)


def _spearman(xs, ys):
    """The Spearman rank correlation of two lists."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        for rank, i in enumerate(order):
            result[i] = rank
        return result

    xs_ranks, ys_ranks = ranks(xs), ranks(ys)
    xs_mean, ys_mean = sum(xs_ranks) / len(xs_ranks), sum(ys_ranks) / len(ys_ranks)
    numerator = sum((x - xs_mean) * (y - ys_mean) for x, y in zip(xs_ranks, ys_ranks))
    xs_sq = sum((x - xs_mean) ** 2 for x in xs_ranks) ** 0.5
    ys_sq = sum((y - ys_mean) ** 2 for y in ys_ranks) ** 0.5
    return numerator / (xs_sq * ys_sq)


@torch.no_grad()
def _forced_move_agreement(model, games, replays, max_lookups=2_000):
    """
    In the forced positions of the games (exactly one legal move, and a move
    that was played): does the model's greedy move — its most likely origin
    square, then its most likely destination given that origin — equal the move
    that must be played? At most max_lookups positions are checked, the first
    ones: each needs two passes of the model.
    """
    forced = []
    for row, positions in enumerate(replays):
        board = chess.Board()
        for k, (n_legal, _) in enumerate(positions):
            played_origin = games[row, 2 * k + 1].item()
            if played_origin > 63:
                break
            if n_legal == 1:
                forced.append((row, k, next(iter(board.legal_moves))))
            board.push(to_move(board, played_origin, games[row, 2 * k + 2].item()))

    agreement = 0
    for row, k, legal in forced[:max_lookups]:
        prefix = games[row, :2 * k + 1].to(DEVICE).long().unsqueeze(0)  # the start token and the moves played so far
        origin = compute_logits(model, prefix)[0, -1].argmax().item()
        with_origin = torch.cat([prefix, torch.tensor([[origin]], device=DEVICE)], dim=1)
        destination = compute_logits(model, with_origin)[0, -1].argmax().item()
        agreement += (origin, destination) == (legal.from_square, legal.to_square)
    checked = min(len(forced), max_lookups)
    return agreement / checked if checked else None, len(forced)


def evaluate(model, games, batch_size=500, max_forced_lookups=2_000, **config):
    """The eval entry point: the certainty measures over all the moves of the games."""
    replays = replay_positions(games)
    probabilities = distributions(model, games, batch_size)

    entropies, maxima, legal_masses, branchings = [], [], [], []
    for row, positions in enumerate(replays):
        for k, (n_legal, legal_origins) in enumerate(positions):
            distribution = probabilities[row, 2 * k]
            entropies.append(-(distribution * distribution.clamp_min(1e-30).log2()).sum().item())
            maxima.append(distribution.max().item())
            legal_masses.append(sum(distribution[square].item() for square in legal_origins))
            branchings.append(n_legal)

    # The positions where the game is over (a checkmate or a stalemate) have no branching to correlate with
    playable = [i for i, n in enumerate(branchings) if n >= 1]
    entropies = [entropies[i] for i in playable]
    maxima = [maxima[i] for i in playable]
    legal_masses = [legal_masses[i] for i in playable]
    branchings = [branchings[i] for i in playable]

    bucketed = {}
    for name, low, high in BUCKETS:
        indices = [i for i, n in enumerate(branchings) if low <= n <= high]
        if not indices:
            bucketed[name] = {"positions": 0}
            continue
        bucketed[name] = {
            "positions": len(indices),
            "mean_entropy_bits": sum(entropies[i] for i in indices) / len(indices),
            "mean_max_probability": sum(maxima[i] for i in indices) / len(indices),
            "mean_legal_origin_mass": sum(legal_masses[i] for i in indices) / len(indices),
        }

    forced = [i for i, n in enumerate(branchings) if n == 1]
    forced_agreement, forced_total = _forced_move_agreement(model, games, replays, max_forced_lookups)

    return {
        "positions": len(branchings),
        "mean_entropy_bits": sum(entropies) / len(entropies),
        "mean_max_probability": sum(maxima) / len(maxima),
        "mean_legal_origin_mass": sum(legal_masses) / len(legal_masses),
        "by_number_of_legal_moves": bucketed,
        "spearman_entropy_branching": _spearman(branchings, entropies),
        "spearman_max_probability_branching": _spearman(branchings, maxima),
        "forced": {
            "positions": forced_total,
            "mean_entropy_bits": sum(entropies[i] for i in forced) / max(len(forced), 1),
            "mean_max_probability": sum(maxima[i] for i in forced) / max(len(forced), 1),
            "predicted_the_only_move": forced_agreement,
        },
    }
