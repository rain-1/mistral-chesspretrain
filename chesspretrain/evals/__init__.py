"""The evaluations, one module each, registered by name for the runner.

Every entry point is evaluate(model, ...) -> a JSON-serializable dict. The
"games" they take is the tensor of tokens of the held-out games, as returned by
load_games; the runner passes each eval its own slice and settings.
"""

from . import calibration, compression, duels, heldout_loss, legality, openings, validity
from .. import search

EVALS = {
    "loss": heldout_loss,
    "legality": legality,
    "valid_uci": validity,
    "duels": duels,
    "compression": compression,
    "calibration": calibration,
    "openings": openings,
    "search": search,
}

__all__ = ["EVALS"]
