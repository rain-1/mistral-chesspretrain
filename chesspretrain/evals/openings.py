"""
The perplexity of the openings, against the rest of the games.

Openings are the part of chess that is most standardized: the same few first
moves are played again and again (the dataset names them: Sicilian Defense,
Italian Game...), so a language model should predict them better than the
middlegame that follows, where the positions are anything but standard. This
eval measures whether it does:

- the loss at every ply of the held-out games, averaged over the games that
  reached that ply: the curve of what the model finds easy, from the first move
  to the last;
- the perplexity of the first plies, of the middlegame, of the last plies
  before the end token, and of the whole games;
- the same, per opening: for the most common openings of the held-out games,
  the perplexity of their first plies against the middlegame of the same games.

The dataset gives each game its ECO code and opening name, as Lichess does. The
perplexity of a range of plies is exp of the mean cross-entropy over the two
tokens (origin, destination) of each ply in the range; the games that end before
the range contribute nothing.
"""

import torch
import torch.nn.functional as F

from ..data import MAX_PLIES, PAD
from ..play import DEVICE, compute_logits

DEFAULT_OPENING_PLIES = 10
DEFAULT_MIDDLEGAME = (20, 40)  # plies 20 to 39, both sides counted


@torch.no_grad()
def token_losses(model, games, batch_size=500):
    """
    The cross-entropy of every real token of the games, in nats: a tensor of
    shape (games, LENGTH), where entry (row, position) is the loss of the token
    at row position position + 1. The padding and what follows it are zero: they
    are not part of the game.
    """
    losses = []
    for start in range(0, len(games), batch_size):
        batch = games[start:start + batch_size].to(DEVICE).long()
        logits = compute_logits(model, batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), ignore_index=PAD,
                               reduction="none").view(len(batch), -1)
        loss = loss * (batch[:, 1:] != PAD)  # the positions after the first padding are not part of the game
        losses.append(loss.cpu())
    return torch.cat(losses)


def plies_of(game):
    """The number of plies of a game, and whether the tokenizer cut it (it then has no end token)."""
    tokens = game.tolist() if torch.is_tensor(game) else list(game)
    length = tokens.index(PAD) if PAD in tokens else len(tokens)
    if tokens[length - 1] > 63:  # the end token: the game ended there
        return (length - 2) // 2, False
    return MAX_PLIES, True  # a cut game: it reached the limit, and it did not end


def _perplexity(losses, rows, plies, first_ply, last_ply):
    """exp of the mean loss over the tokens of plies first_ply to last_ply (excluded), over the rows that reached them."""
    total, count = 0.0, 0
    for row in rows:
        if plies[row] >= last_ply:
            total += losses[row, 2 * first_ply:2 * last_ply].sum().item()
            count += 2 * (last_ply - first_ply)
    return float(torch.exp(torch.tensor(total / count)).item()) if count else None


def evaluate(model, games, dataset, opening_plies=DEFAULT_OPENING_PLIES, middlegame=DEFAULT_MIDDLEGAME,
             last_plies=10, top_openings=25, max_curve_plies=40, batch_size=500, **config):
    """
    The eval entry point. Games is the token tensor of the held-out games and
    dataset the rows that made it, in the same order, with their "eco" and
    "opening" columns.
    """
    losses = token_losses(model, games, batch_size)
    plies = [plies_of(game)[0] for game in games]
    all_rows = range(len(games))

    # The loss at every ply, averaged over the games that reached it
    curve = []
    for ply in range(max_curve_plies):
        rows = [row for row in all_rows if plies[row] > ply]
        if not rows:
            break
        mean = sum(losses[row, 2 * ply:2 * ply + 2].sum().item() for row in rows) / (2 * len(rows))
        curve.append({"ply": ply, "mean_loss": mean})

    # The perplexity of the whole games, end tokens included
    total, count = 0.0, 0
    for row in all_rows:
        n_plies, cut = plies_of(games[row])
        length = 2 + 2 * n_plies + (0 if cut else 1)  # start token, the moves, the end token if the game ended
        total += losses[row, :length - 1].sum().item()
        count += length - 1

    # The last plies before the end: they move with the game, so they are taken game by game
    tail_total, tail_count = 0.0, 0
    for row in all_rows:
        n_plies, cut = plies_of(games[row])
        if not cut and n_plies >= opening_plies + last_plies:
            start = max(2 * opening_plies, 2 * (n_plies - last_plies))
            tail_total += losses[row, start:2 * n_plies].sum().item()
            tail_count += 2 * n_plies - start

    results = {
        "games": len(games),
        "opening_plies": opening_plies,
        "middlegame_plies": list(middlegame),
        "perplexity_opening": _perplexity(losses, all_rows, plies, 0, opening_plies),
        "perplexity_middlegame": _perplexity(losses, all_rows, plies, *middlegame),
        "perplexity_last_plies": float(torch.exp(torch.tensor(tail_total / tail_count)).item()) if tail_count else None,
        "perplexity_whole_game": float(torch.exp(torch.tensor(total / count)).item()),
        "per_ply_loss_curve": curve,
        "openings": [],
    }

    # The most common openings, and their first plies against the middlegame of the same games
    # (load_split keeps the validation split whole whatever num_games says, so the rows are cut to the games)
    names = list(zip(dataset["opening"], dataset["eco"]))[:len(games)]
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    common = sorted(counts, key=lambda name: -counts[name])[:top_openings]

    rows_by_opening = {}
    for row, name in enumerate(names):
        rows_by_opening.setdefault(name, []).append(row)

    for name in common:
        rows = rows_by_opening[name]
        results["openings"].append({
            "opening": name[0],
            "eco": name[1],
            "games": len(rows),
            "perplexity_first_plies": _perplexity(losses, rows, plies, 0, opening_plies),
            "perplexity_middlegame": _perplexity(losses, rows, plies, *middlegame),
        })

    return results
