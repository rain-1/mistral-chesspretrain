"""
The loss and the perplexity on held-out games: the pretraining evaluation.

The loss is the cross-entropy averaged over all the real tokens of the games
(the padding is ignored), exactly as the validation loss of the smolchess blog
series, so the numbers compare. The perplexity is its exponential.

Two splits are reported: the validation split (games of all ratings), and the
strong split (games where both players are rated 2200 or more) — a second
opinion on the quality of play.
"""

import torch
import torch.nn.functional as F

from ..data import PAD
from ..play import DEVICE


@torch.no_grad()
def validation_loss(model, games, batch_size=500):
    """
    The loss on held-out games: the cross-entropy averaged over all their real
    tokens (the padding is ignored). Games is a tensor of tokens as returned by
    load_games: one game per row of LENGTH + 1 = 257 tokens.
    """
    total, count = 0.0, 0
    for start in range(0, len(games), batch_size):
        batch = games[start:start + batch_size].to(DEVICE).long()
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
            logits = model(inputs)
        total += F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=PAD,
                                 reduction="sum").item()
        count += (targets != PAD).sum().item()
    return total / count


def evaluate(model, splits, num_games=50_000, batch_size=500, **config):
    """
    The eval entry point. Splits is a list of (name, games tensor) pairs: for
    example [("validation", games), ("strong", games)]. Returns
    {name: {"loss": ..., "perplexity": ..., "games": ...}}.
    """
    results = {}
    for name, games in splits:
        loss = validation_loss(model, games, batch_size)
        results[name] = {"loss": loss, "perplexity": float(torch.exp(torch.tensor(loss))), "games": len(games)}
    return results
