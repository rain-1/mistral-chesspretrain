"""
Model-guided play: enumerate the legal moves and restrict the sampler to them,
then search a few plies deep with alpha-beta, letting the model prune.

The tokenizer writes a move as two tokens, so the model's probability of a
move is a product: P(origin) × P(destination | origin). Enumerating the legal
moves and renormalizing this product over them gives the model's true
distribution over the legal moves — the sampler that plays from it never
produces an illegal move, and never wastes probability on moves that do not
exist. (Sampling the origin then the destination, as the duels did before,
gives a different distribution: origins are weighted per origin, not per
move.)

The search is a negamax with alpha-beta where the model does the pruning and
the ordering: at each node, only the top-k most likely legal moves (by the
model) are searched, best-first — best-first ordering is what makes alpha-beta
effective. The leaves are scored by material, a static evaluator that knows
nothing but piece values; everything else — which moves are worth looking at,
in which order — is the model's.

    search_move(model, board, depth=2, top_k=8)   # the move of a depth-2 search
"""

import math
import random

import chess
import torch

from .data import MAX_PLIES
from .play import DEVICE, PIECE_VALUES, compute_logits, game_tokens, stockfish_path, to_move

MATE = 100_000  # the score of a won game, in the same units as material

@torch.no_grad()
def _move_scores(model, board):
    """
    The model's probability of every legal move — P(origin) × P(destination |
    origin), renormalized over the legal moves — and whether its greedy move
    (the two-token argmax, without any restriction) is legal. Returns
    ([(move, probability)], most likely first, raw_legal).
    """
    legal = [move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)]
    if not legal:
        return [], False

    tokens = game_tokens(board)
    context = torch.tensor([tokens], device=DEVICE)
    origin_logits = compute_logits(model, context)[0, -1]          # (67,)
    origins = sorted({move.from_square for move in legal})
    batch = torch.tensor([tokens + [origin] for origin in origins], device=DEVICE)
    destination_logits = compute_logits(model, batch)[:, -1]      # (origins, 67)
    origin_probabilities = torch.softmax(origin_logits, dim=-1)
    destination_probabilities = torch.softmax(destination_logits, dim=-1)

    # The raw legality: would the greedy move (the unrestricted two-token argmax) have been legal?
    greedy_origin = int(origin_logits.argmax())
    greedy_destination = int(destination_logits[origins.index(greedy_origin)].argmax()) if greedy_origin in origins else None
    raw_legal = (greedy_destination is not None and greedy_destination < 64
                 and board.is_legal(to_move(board, greedy_origin, greedy_destination)))

    by_origin = {origin: index for index, origin in enumerate(origins)}
    scores = [(move,
               origin_probabilities[move.from_square].item()
               * destination_probabilities[by_origin[move.from_square], move.to_square].item())
              for move in legal]
    total = sum(score for _, score in scores)
    scores.sort(key=lambda pair: -pair[1])
    return [(move, score / total) for move, score in scores], raw_legal

def legal_move_probabilities(model, board):
    """The model's probability of every legal move, most likely first. See _move_scores."""
    return _move_scores(model, board)[0]

def sample_legal_move(model, board, temperature, rng):
    """
    A move drawn from the model's distribution over the legal moves at the
    given temperature (probabilities to the power 1/T, renormalized: T → 0 is
    the greedy move, T = 1 plays as the model plays). Returns (move,
    raw_legal), as the duels expect.
    """
    probabilities, raw_legal = _move_scores(model, board)
    if temperature <= 0 or not rng:
        return probabilities[0][0], raw_legal

    weights = [score ** (1 / temperature) for _, score in probabilities]
    move = rng.choices([move for move, _ in probabilities], weights)[0]
    return move, raw_legal

def _material(board):
    """The material balance of the position, from the point of view of the side to move."""
    balance = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES.get(piece.piece_type, 0)  # the kings cancel; their value is in MATE
        balance += value if piece.color == board.turn else -value
    return balance

def _outcome_score(board):
    """The score of a finished position for the side to move: a lost game, or a draw."""
    if board.is_checkmate():
        return -MATE
    return 0  # stalemate, insufficient material: a draw

def _search(model, board, depth, alpha, beta, top_k):
    """
    Negamax with alpha-beta over the top_k most likely legal moves of the
    model. The leaves are scored by material, from the side to move.
    """
    if board.is_game_over():
        return _outcome_score(board)
    if depth == 0 or board.ply() >= 2 * MAX_PLIES:
        return _material(board)

    best = -math.inf
    for move, _ in _move_scores(model, board)[0][:top_k]:
        board.push(move)
        score = -_search(model, board, depth - 1, -beta, -alpha, top_k)
        board.pop()
        best = max(best, score)
        alpha = max(alpha, score)
        if alpha >= beta:
            break  # the opponent will not allow this line: prune
    return best

@torch.no_grad()
def search_move(model, board, depth=2, top_k=8, rng=None):
    """
    The move of a search of the given depth, where the model prunes and
    orders (see the module docstring). Ties between the best moves are drawn
    from the rng. Returns (move, raw_legal), as the duels expect.
    """
    probabilities, raw_legal = _move_scores(model, board)
    if not probabilities:
        raise RuntimeError("search_move on a finished game")

    if depth <= 0:  # no search: the model's most likely legal move
        return probabilities[0][0], raw_legal

    best, best_score = [], -math.inf
    for move, _ in probabilities[:top_k]:
        board.push(move)
        score = -_search(model, board, depth - 1, -math.inf, math.inf, top_k)
        board.pop()
        if score > best_score:
            best, best_score = [move], score
        elif score == best_score:
            best.append(move)
    chooser = rng if rng is not None else random.Random(0)
    return chooser.choice(best), raw_legal

def evaluate(model, opponents=("greedy",), num_games=100, seed=0, depth=2, top_k=8,
             stockfish_levels=(0, 1, 2), **config):
    """
    The eval entry point: duels where the model plays a search of the given
    depth, with the model pruning and ordering (top_k moves per node). The
    opponents are the given ones plus Stockfish at each level when it is
    installed. Returns {opponent: duel summary without the full games}, as the
    duels eval does.
    """

    from .evals.duels import duel

    def chooser(model, board, rng, depth=depth, top_k=top_k):
        return search_move(model, board, depth, top_k, rng)

    results = {}
    for opponent in opponents:
        summary = duel(model, opponent, num_games, seed, chooser=chooser)
        results[opponent] = {key: value for key, value in summary.items() if key != "games"}
    if stockfish_path() is not None:
        for level in stockfish_levels:
            summary = duel(model, "stockfish", num_games, seed, chooser=chooser, stockfish_level=level)
            results[f"stockfish-l{level}"] = {key: value for key, value in summary.items() if key != "games"}
    return results
