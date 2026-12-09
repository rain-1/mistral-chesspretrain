"""
What the model learns first: the legal-move rate and the move agreement at each
saved checkpoint of a run, as in experiment 01 of the smolchess blog.

    python scripts/progression.py checkpoints/base 2000

Arguments: the checkpoint directory (step-<n>.pt files, from scripts/train.py),
and the number of held-out games to evaluate on.
"""

import re
import sys
from pathlib import Path

from chesspretrain.data import load_games
from chesspretrain.evals.legality import move_accuracy
from chesspretrain.model import load_checkpoint
from chesspretrain.play import DEVICE


def main(directory, num_games=2000):
    steps = sorted(int(match.group(1)) for match in
                   (re.fullmatch(r"step-(\d+)\.pt", path.name) for path in Path(directory).glob("step-*.pt"))
                   if match)
    games = load_games("validation")[:num_games]
    print(f"{len(steps)} checkpoints, on {len(games)} held-out games")
    for step in steps:
        model = load_checkpoint(Path(directory) / f"step-{step}.pt", device=DEVICE)
        result = move_accuracy(model, games)
        print(f"step {step:6} | legal {result['legal']:.3f} | agreement {result['agreement']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/base",
         int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
