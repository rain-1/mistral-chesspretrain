"""
The charts of the report, drawn from the JSON results of the runner.

    python scripts/figures.py            # reads results/, writes figures/

One chart per evaluation table of REPORT.md. The models are the five runs of
the report; the learning progression of the base run is the table of §2.8 (the
progression script prints it; its numbers are embedded here).
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
FIGURES = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")

MODELS = [
    ("small", "small/step-4096", "small (0.2M)"),
    ("base", "base/step-4096", "base (0.8M)"),
    ("w256l8", "w256l8/step-15625", "w256l8 (6.3M)"),
    ("big", "big/step-15625", "big (38M)"),
    ("w768l14", "w768l14/step-15625", "w768l14 (99M)"),
]
PARAMS = [205_248, 804_224, 6_326_016, 37_824_000, 99_215_616]

# The learning progression of the base run (§2.8, scripts/progression.py, 2,000 held-out games)
PROGRESSION_STEPS = [0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
PROGRESSION_LEGAL = [0.003, 0.061, 0.133, 0.246, 0.459, 0.558, 0.634, 0.721, 0.785, 0.836]
PROGRESSION_AGREEMENT = [0.000, 0.021, 0.042, 0.062, 0.110, 0.141, 0.165, 0.195, 0.222, 0.258]

TEMPERATURES = [0.0, 0.3, 0.5, 0.7, 1.0]
OPPONENTS = ["random", "greedy", "stockfish-l0", "stockfish-l1", "stockfish-l2"]
OPPONENT_LABELS = ["random", "greedy", "Stockfish l0", "Stockfish l1", "Stockfish l2"]


def summary(name):
    """The results of one model: the per-evaluation JSONs, which survive the
    partial reruns that overwrite summary.json."""
    directory = RESULTS / name
    return {path.stem: json.load(open(path))["result"] for path in directory.glob("*.json")
            if path.stem != "summary"}


def save(figure, name):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"figures/{name}")


def chart_scaling():
    evaluations = [summary(path) for _, path, _ in MODELS]
    figure, axes = plt.subplots(figsize=(5.5, 3.4))
    axes.loglog(PARAMS, [e["loss"]["validation"]["loss"] for e in evaluations], "o-", label="validation")
    axes.loglog(PARAMS, [e["loss"]["strong"]["loss"] for e in evaluations], "s--", label="strong (both ≥2200)")
    for x, y in zip(PARAMS[3:], [e["loss"]["validation"]["loss"] for e in evaluations][3:]):
        axes.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 7), fontsize=8)
    axes.set_xlabel("parameters")
    axes.set_ylabel("held-out loss")
    axes.set_title("The loss against the width sweep (1M games for the last three)")
    axes.legend()
    axes.grid(True, which="both", alpha=0.3)
    save(figure, "scaling.png")


def chart_compression():
    evaluations = [summary(path) for _, path, _ in MODELS]
    bits = [e["compression"]["model"]["bits_per_game"] for e in evaluations]
    figure, axes = plt.subplots(figsize=(5.5, 3.4))
    axes.semilogx(PARAMS, bits, "o-", label="model's arithmetic coder")
    axes.axhline(931, color="gray", linestyle=":", label="gzip of the UCI text (931)")
    axes.axhline(736, color="gray", linestyle="--", label="gzip of the token bytes (736)")
    axes.axhline(839, color="gray", linestyle="-.", label="uniform, log2(67)/token (839)")
    for x, y in zip(PARAMS[-3:], bits[-3:]):
        axes.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 7), fontsize=8)
    axes.set_xlabel("parameters")
    axes.set_ylabel("bits per held-out game")
    axes.set_title("Compressive power against the baselines")
    axes.legend(fontsize=8)
    axes.grid(True, which="both", alpha=0.3)
    save(figure, "compression.png")


def chart_progression():
    figure, axes = plt.subplots(figsize=(5.5, 3.4))
    axes.semilogx([s + 1 for s in PROGRESSION_STEPS], PROGRESSION_LEGAL, "o-", label="legal move")
    axes.semilogx([s + 1 for s in PROGRESSION_STEPS], PROGRESSION_AGREEMENT, "s-", label="move agreement")
    axes.set_xlabel("training step (base run, 262k games)")
    axes.set_ylabel("fraction")
    axes.set_title("What the model learns first: the rules, then the play")
    axes.legend()
    axes.grid(True, which="both", alpha=0.3)
    save(figure, "progression.png")


def chart_ladder():
    evaluations = [summary(path) for _, path, _ in MODELS]
    width, offset = 0.15, 0.8
    figure, axes = plt.subplots(figsize=(7.2, 3.6))
    for index, (name, _, label) in enumerate(MODELS):
        scores = [evaluations[index]["duels"][opponent]["score"] for opponent in OPPONENTS]
        axes.bar([i + offset for i in range(len(OPPONENTS))], scores, width, label=label)
        offset -= 0.2
    axes.set_xticks(range(len(OPPONENTS)), OPPONENT_LABELS)
    axes.set_ylabel("score per 100 games (greedy play)")
    axes.set_title("The opponent ladder across the sweep")
    axes.legend(fontsize=8)
    axes.grid(True, axis="y", alpha=0.3)
    save(figure, "ladder.png")


def chart_temperature():
    """The two samplers: origin-then-destination (the first runs) and the move-level joint sampler."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    markers = {"random": "o", "greedy": "s", "stockfish-l0": "^", "stockfish-l1": "v", "stockfish-l2": "D"}

    for opponent in OPPONENTS:
        scores = []
        for temperature in TEMPERATURES:  # the first runs: two-step sampling
            tag = "" if temperature == 0 else f"-t{temperature}"
            scores.append(json.load(open(RESULTS / f"big/step-15625{tag}" / "duels.json"))["result"][opponent]["score"])
        left.plot(TEMPERATURES, scores, markers[opponent] + "-", label=OPPONENT_LABELS[OPPONENTS.index(opponent)])
        scores = []
        for tag in ["", "-t0.5j", "-t1.0j"]:  # the joint move-level sampler
            scores.append(json.load(open(RESULTS / f"big/step-15625{tag}" / "duels.json"))["result"][opponent]["score"])
        right.plot([0, 0.5, 1.0], scores, markers[opponent] + "-",
                   label=OPPONENT_LABELS[OPPONENTS.index(opponent)])

    left.set_title("sampling origin, then destination")
    right.set_title("sampling the legal moves (renormalized)")
    for axes in (left, right):
        axes.set_xlabel("temperature (0 = greedy)")
        axes.legend(fontsize=7)
        axes.grid(True, alpha=0.3)
    left.set_ylabel("score per 100 games (big, 38M)")
    save(figure, "temperature.png")


def chart_data_scaling():
    """The data-scaling runs of the 38M model: 1M, 5M and 10M training games."""
    runs = [("big/step-15625", "1M", 1), ("big-g5M/step-78125", "5M", 5), ("big-g10M/step-156250", "10M", 10)]

    def result(path, name):
        return json.load(open(RESULTS / path / f"{name}.json"))["result"]

    losses = [result(path, "loss") for path, _, _ in runs]
    duels = [result(path, "duels") for path, _, _ in runs]
    compression = [result(path, "compression") for path, _, _ in runs]
    games = [1, 5, 10]

    figure, (loss_axes, ladder_axes, compression_axes) = plt.subplots(1, 3, figsize=(11, 3.2))
    loss_axes.semilogx(games, [e["validation"]["loss"] for e in losses], "o-", label="validation")
    loss_axes.semilogx(games, [e["strong"]["loss"] for e in losses], "s--", label="strong (both ≥2200)")
    loss_axes.set_ylabel("held-out loss")
    loss_axes.set_title("The loss against the games of training")
    loss_axes.legend(fontsize=8)

    ladder_axes.semilogx(games, [d["stockfish-l0"]["score"] for d in duels], "o-", color="tab:red")
    ladder_axes.semilogx(games, [d["stockfish-l1"]["score"] for d in duels], "^-", color="tab:orange")
    ladder_axes.semilogx(games, [d["greedy"]["score"] for d in duels], "s-", color="tab:gray")
    ladder_axes.set_ylabel("score per 100 games")
    ladder_axes.set_title("Playing strength")
    ladder_axes.legend(["Stockfish level 0", "Stockfish level 1", "greedy mover"], fontsize=8)

    compression_axes.semilogx(games, [c["model"]["bits_per_game"] for c in compression], "o-")
    compression_axes.axhline(931, color="gray", linestyle=":", label="gzip of the UCI text")
    compression_axes.set_ylabel("bits per held-out game")
    compression_axes.set_title("Compressive power")
    compression_axes.legend(fontsize=8)

    for axes in (loss_axes, ladder_axes, compression_axes):
        axes.set_xlabel("training games (millions)")
        axes.grid(True, which="both", alpha=0.3)
    save(figure, "data-scaling.png")


def chart_search():
    """The policy against the alpha-beta search that the model prunes and orders."""
    policy = json.load(open(RESULTS / "big/step-15625/duels.json"))["result"]
    search2 = json.load(open(RESULTS / "big/step-15625-s2/search.json"))["result"]
    search3 = json.load(open(RESULTS / "big/step-15625-s3/search.json"))["result"]
    opponents = ["greedy", "stockfish-l0", "stockfish-l1", "stockfish-l2"]
    width, offset = 0.2, 0.7
    figure, axes = plt.subplots(figsize=(7.2, 3.6))
    for label, result, games in [("policy (greedy)", policy, 100), ("search depth 2", search2, 50),
                                 ("search depth 3", search3, 16)]:
        axes.bar([i + offset for i in range(len(opponents))],
                 [100 * result[opponent]["score"] / games for opponent in opponents], width, label=label)
        offset -= 0.25
    axes.set_xticks(range(len(opponents)),
                    ["greedy mover", "Stockfish l0", "Stockfish l1", "Stockfish l2"])
    axes.set_ylabel("score, % of the games (big, 38M)")
    axes.set_title("The model prunes and orders an alpha-beta search of material leaves")
    axes.legend(fontsize=8)
    axes.grid(True, axis="y", alpha=0.3)
    save(figure, "search.png")


def chart_calibration():
    figure, axes = plt.subplots(figsize=(5.5, 3.4))
    for name in ["small/step-4096", "w256l8/step-15625", "big/step-15625"]:
        buckets = summary(name)["calibration"]["by_number_of_legal_moves"]
        labels = [label for label in buckets if buckets[label].get("positions")]
        entropies = [buckets[label]["mean_entropy_bits"] for label in labels]
        style = "-" if "big" in name else "--" if "w256" in name else ":"
        axes.plot(range(len(labels)), entropies, style + "o", label=name.split("/")[0])
    axes.set_xticks(range(len(labels)), labels, rotation=45)
    axes.set_xlabel("legal moves in the position")
    axes.set_ylabel("entropy of the next-token distribution (bits)")
    axes.set_title("Certainty where forced, spread where open")
    axes.legend()
    axes.grid(True, alpha=0.3)
    save(figure, "calibration.png")


def chart_openings():
    evaluations = [summary(path) for _, path, _ in MODELS]
    phases = [("perplexity_opening", "first 10 plies"), ("perplexity_middlegame", "plies 20–40"),
              ("perplexity_last_plies", "last 10 plies"), ("perplexity_whole_game", "whole games")]
    width, offset = 0.18, 0.75
    figure, axes = plt.subplots(figsize=(7.2, 3.6))
    for index, (_, _, label) in enumerate(MODELS):
        axes.bar([i + offset for i in range(len(phases))],
                [evaluations[index]["openings"][key] for key, _ in phases], width, label=label)
        offset -= 0.19
    axes.set_xticks(range(len(phases)), [name for _, name in phases])
    axes.set_ylabel("perplexity")
    axes.set_title("Openings are memorized early; the middlegame pays with scale")
    axes.legend(fontsize=8)
    axes.grid(True, axis="y", alpha=0.3)
    save(figure, "openings.png")


if __name__ == "__main__":
    chart_scaling()
    chart_compression()
    chart_progression()
    chart_ladder()
    chart_temperature()
    chart_search()
    chart_data_scaling()
    chart_calibration()
    chart_openings()
    print(f"\n{len(list(FIGURES.glob('*.png')))} charts in {FIGURES}/")
