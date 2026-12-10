"""
Run the held-out evaluations on one or more checkpoints.

    python -m chesspretrain.runner checkpoints/step-4096.pt [more.pt ...]
        [--evals all | loss,legality,valid_uci,duels,compression,calibration,openings]
        [--out results] [--device auto] [--seed 0] [--force]
        [--loss-games 50000] [--strong-games 50000] [--probe-games 5000]
        [--free-games 100] [--play-games 100] [--compression-games 1000] [--openings-games 50000]

Each evaluation of each checkpoint is saved as results/<checkpoint>/<eval>.json,
skipped when its file already exists (--force reruns it), and the summary of
them all is printed and saved as results/<checkpoint>/summary.json.

The games of the validation split are the held-out games: the 50,000 games of
all ratings that follow the training games. The strong split holds games where
both players are rated 2200 or more.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from .data import load_games, load_split
from .evals import EVALS
from .model import load_checkpoint
from .play import DEVICE, DEVICE_NAME


def save_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")


def model_info(model):
    return {"width": model.embedding.weight.shape[1], "layers": len(model.layers),
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameters_flops": model.num_parameters()}


def result_name(checkpoint, tag=None):
    """
    The directory of the results of a checkpoint: its path without the
    extension, relative to checkpoints/ (for example checkpoints/base/step-4096.pt
    -> base/step-4096), so that two runs do not collide on the same step name.
    A tag is appended (base/step-4096-t0.5), to keep apart the runs of one
    checkpoint with different settings, such as the duel temperature.
    """
    path = Path(checkpoint)
    try:
        name = str(path.with_suffix("").relative_to("checkpoints"))
    except ValueError:
        name = path.stem
    return f"{name}-{tag}" if tag else name


def run(model, checkpoint, args):
    """All the requested evaluations of one checkpoint, each skipped when its file already exists."""
    name = result_name(checkpoint, args.tag)
    out = Path(args.out) / name
    results = {}

    validation = load_games("validation")
    if args.evals == "all":
        evals = list(EVALS)
    else:
        evals = args.evals.split(",")
        unknown = [name for name in evals if name not in EVALS]
        if unknown:
            raise SystemExit(f"Unknown evaluations: {', '.join(unknown)}. Known: {', '.join(EVALS)}")

    for eval_name in evals:
        path = out / f"{eval_name}.json"
        if path.exists() and not args.force:
            print(f"  {eval_name}: exists, skipped")
            results[eval_name] = json.loads(path.read_text())["result"]
            continue

        start = time.time()
        if eval_name == "loss":
            splits = [("validation", validation[:args.loss_games])]
            if args.strong_games:
                splits.append(("strong", load_games("strong")[:args.strong_games]))
            result = EVALS[eval_name].evaluate(model, splits)
        elif eval_name == "legality":
            result = EVALS[eval_name].evaluate(model, validation[:args.probe_games])
        elif eval_name == "valid_uci":
            result = EVALS[eval_name].evaluate(model, validation[:args.probe_games],
                                               num_free_games=args.free_games, seed=args.seed)
        elif eval_name == "duels":
            levels = tuple(int(level) for level in args.stockfish_levels.split(","))
            result = EVALS[eval_name].evaluate(model, num_games=args.play_games, seed=args.seed,
                                               temperature=args.duel_temperature, stockfish_levels=levels)
        elif eval_name == "search":
            levels = tuple(int(level) for level in args.stockfish_levels.split(","))
            result = EVALS[eval_name].evaluate(model, num_games=args.search_games, seed=args.seed,
                                               depth=args.search_depth, top_k=args.search_top_k,
                                               stockfish_levels=levels)
        elif eval_name == "compression":
            result = EVALS[eval_name].evaluate(model, validation, num_games=args.compression_games)
        elif eval_name == "calibration":
            result = EVALS[eval_name].evaluate(model, validation[:args.probe_games])
        elif eval_name == "openings":
            result = EVALS[eval_name].evaluate(model, validation[:args.openings_games],
                                              dataset=load_split("validation", num_games=args.openings_games))
        else:
            raise SystemExit(f"Unknown evaluation: {eval_name}")

        save_result(path, {"checkpoint": str(checkpoint), "model": model_info(model), "eval": eval_name,
                           "device": DEVICE_NAME, "seconds": time.time() - start, "result": result})
        results[eval_name] = result
        print(f"  {eval_name}: {time.time() - start:.1f}s")

    return results


def print_summary(results):
    """The one-line summary of each evaluation, to compare checkpoints at a glance."""
    lines = []
    if "loss" in results:
        for split, values in results["loss"].items():
            lines.append(f"loss ({split})      {values['loss']:.4f}  ppl {values['perplexity']:.2f}")
    if "legality" in results:
        lines.append(f"legal moves       {results['legality']['legal']:.3f}  "
                     f"move agreement {results['legality']['agreement']:.3f}")
    if "valid_uci" in results:
        free, forced = results["valid_uci"]["free_play"], results["valid_uci"]["teacher_forced"]
        lines.append(f"valid UCI (free)  {free['valid_uci_rate']:.3f}  legal {free['legal_rate']:.3f}  "
                     f"teacher-forced well formed {forced['well_formed_rate']:.3f}")
    if "duels" in results:
        for opponent, duel in results["duels"].items():
            lines.append(f"vs {opponent:<11} score {duel['score']:.1f}/{duel['num_games']}  "
                         f"({duel['wins']}W {duel['draws']}D {duel['losses']}L)  raw legal {duel['raw_legal']:.3f}")
    if "search" in results:
        for opponent, duel in results["search"].items():
            lines.append(f"search vs {opponent:<8} score {duel['score']:.1f}/{duel['num_games']}  "
                         f"({duel['wins']}W {duel['draws']}D {duel['losses']}L)  raw legal {duel['raw_legal']:.3f}")
    if "compression" in results:
        model, baseline = results["compression"]["model"], results["compression"]["gzip_uci_text"]
        lines.append(f"compression       {model['bits_per_game']:.0f} bits/game (model)  "
                     f"{baseline['bits_per_game']:.0f} (gzip UCI)  "
                     f"{results['compression']['uniform']['bits_per_game']:.0f} (uniform)")
    if "calibration" in results:
        calibration = results["calibration"]
        forced = calibration["forced"]
        lines.append(f"calibration        entropy↔branching ρ={calibration['spearman_entropy_branching']:.3f}  "
                     f"forced ({forced['positions']}): H={forced['mean_entropy_bits']:.2f} bits, "
                     f"p̂={forced['mean_max_probability']:.3f}"
                     + (f", predicts the move {forced['predicted_the_only_move']:.3f}"
                        if forced["predicted_the_only_move"] is not None else ""))
    if "openings" in results:
        openings = results["openings"]
        lines.append(f"openings          ppl {openings['perplexity_opening']:.2f} (first "
                     f"{openings['opening_plies']} plies)  {openings['perplexity_middlegame']:.2f} "
                     f"(plies {openings['middlegame_plies'][0]}-{openings['middlegame_plies'][1]})  "
                     f"{openings['perplexity_whole_game']:.2f} (whole games)")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="checkpoint files: {'model': state_dict, ...} or a bare state_dict")
    parser.add_argument("--evals", default="all", help="all, or a comma-separated list among: " + ", ".join(EVALS))
    parser.add_argument("--out", default="results", help="the directory of the results")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the games played against the bots")
    parser.add_argument("--force", action="store_true", help="rerun the evaluations that already have a result file")
    parser.add_argument("--loss-games", type=int, default=50_000, help="validation games of the loss eval")
    parser.add_argument("--strong-games", type=int, default=50_000, help="strong games of the loss eval (0 to skip)")
    parser.add_argument("--probe-games", type=int, default=5_000,
                        help="validation games of the legality, valid-UCI and calibration evals")
    parser.add_argument("--free-games", type=int, default=100, help="games of free play in the valid-UCI eval")
    parser.add_argument("--play-games", type=int, default=100, help="games per opponent in the duels")
    parser.add_argument("--stockfish-levels", default="0,1,2",
                        help="the Stockfish skill levels of the duel ladder (it is skipped when not installed)")
    parser.add_argument("--duel-temperature", type=float, default=0.0,
                        help="0: the model plays its most likely legal move; positive: it samples")
    parser.add_argument("--tag", default=None,
                        help="a suffix of the results directory, to keep the runs of one checkpoint apart")
    parser.add_argument("--search-depth", type=int, default=2,
                        help="plies of the alpha-beta search of the search eval (the model prunes and orders)")
    parser.add_argument("--search-top-k", type=int, default=8,
                        help="moves searched per node of the search eval, the most likely ones")
    parser.add_argument("--search-games", type=int, default=100, help="games per opponent in the search eval")
    parser.add_argument("--compression-games", type=int, default=1_000, help="games of the compression eval")
    parser.add_argument("--openings-games", type=int, default=50_000, help="validation games of the openings eval")
    args = parser.parse_args()

    print(f"Device: {DEVICE_NAME}")
    for checkpoint in args.checkpoints:
        print(f"\n{checkpoint}")
        model = load_checkpoint(checkpoint, device=DEVICE)
        print(f"  model: width {model_info(model)['width']}, {model_info(model)['layers']} layers, "
              f"{model_info(model)['parameters']:,} parameters")
        torch.manual_seed(args.seed)
        results = run(model, checkpoint, args)
        name = result_name(checkpoint, args.tag)
        save_result(Path(args.out) / name / "summary.json",
                    {"checkpoint": str(checkpoint), "model": model_info(model), "device": DEVICE_NAME,
                     "evals": results})
        print("\n".join("  " + line for line in print_summary(results)))


if __name__ == "__main__":
    main()
