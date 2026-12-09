"""
The end-to-end check: every evaluation on a small random-init model and a small
slice of the real held-out games. Downloads the validation split on the first
run. Run it with `python scripts/smoke.py`; `pytest -q` runs the unit tests
only (tests/integration.py runs this as a test).

Expect a few minutes on CPU: the games of free play and the duels are played
one move at a time.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from chesspretrain.data import load_games, load_split
from chesspretrain.evals import calibration, compression, duels, heldout_loss, legality, openings, validity
from chesspretrain.model import Model
from chesspretrain.play import DEVICE, DEVICE_NAME

PROBE_GAMES = 200     # the games of the teacher-forced evals
FREE_GAMES = 6         # the games of free play (valid_uci)
PLAY_GAMES = 4         # the games per opponent (duels)
COMPRESSION_GAMES = 20
OPENINGS_GAMES = 500


def main():
    print(f"Device: {DEVICE_NAME}")
    torch.manual_seed(0)
    model = Model(width=64, layers=2).to(DEVICE)  # a small random model: the plumbing is what is tested

    games = load_games("validation")[:PROBE_GAMES]
    print(f"Loaded {len(games)} held-out games\n")

    results = {}

    results["loss"] = heldout_loss.evaluate(model, [("validation", games)])
    print(f"loss:            {results['loss']['validation']['loss']:.4f} "
          f"(expect about ln(67) = {torch.log(torch.tensor(67.0)):.4f} for a random model)")

    results["legality"] = legality.evaluate(model, games)
    print(f"legality:        legal {results['legality']['legal']:.3f}, "
          f"agreement {results['legality']['agreement']:.3f} ({results['legality']['moves']} moves)")

    results["valid_uci"] = validity.evaluate(model, games, num_free_games=FREE_GAMES)
    free = results["valid_uci"]["free_play"]
    print(f"valid_uci:       free play valid UCI {free['valid_uci_rate']:.3f}, legal {free['legal_rate']:.3f}, "
          f"stops {free['stop_reasons']}")

    results["duels"] = duels.evaluate(model, num_games=PLAY_GAMES)
    for opponent, duel in results["duels"].items():
        print(f"duel {opponent:9}: score {duel['score']:.1f}/{duel['num_games']}, raw legal {duel['raw_legal']:.3f}")

    results["compression"] = compression.evaluate(model, load_games("validation")[:COMPRESSION_GAMES],
                                                  num_games=COMPRESSION_GAMES)
    print(f"compression:     model {results['compression']['model']['bits_per_game']:.0f} bits/game, "
          f"gzip UCI {results['compression']['gzip_uci_text']['bits_per_game']:.0f}, "
          f"uniform {results['compression']['uniform']['bits_per_game']:.0f}")

    results["calibration"] = calibration.evaluate(model, games)
    print(f"calibration:     {results['calibration']['positions']} positions, "
          f"ρ(entropy, branching) {results['calibration']['spearman_entropy_branching']:.3f}")

    results["openings"] = openings.evaluate(model, load_games("validation")[:OPENINGS_GAMES],
                                             dataset=load_split("validation", num_games=OPENINGS_GAMES),
                                             top_openings=5, max_curve_plies=20)
    print(f"openings:        ppl opening {results['openings']['perplexity_opening']:.2f}, "
          f"middlegame {results['openings']['perplexity_middlegame']:.2f}, "
          f"whole {results['openings']['perplexity_whole_game']:.2f}, "
          f"{len(results['openings']['openings'])} openings")

    print("\nAll evaluations ran. The numbers are those of a random model: only the plumbing is checked here.")
    return results


if __name__ == "__main__":
    main()
