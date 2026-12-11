"""
The charts of the report, drawn from the JSON results of the runner.

    python scripts/figures.py            # reads results/, writes figures/

One chart per evaluation table of REPORT.md. The models are the five runs of
the report; the learning progression of the base run is the table of §2.8 (the
progression script prints it; its numbers are embedded here).
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy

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
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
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
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
    axes.grid(True, which="both", alpha=0.3)
    save(figure, "compression.png")


def chart_progression():
    figure, axes = plt.subplots(figsize=(5.5, 3.4))
    axes.semilogx([s + 1 for s in PROGRESSION_STEPS], PROGRESSION_LEGAL, "o-", label="legal move")
    axes.semilogx([s + 1 for s in PROGRESSION_STEPS], PROGRESSION_AGREEMENT, "s-", label="move agreement")
    axes.set_xlabel("training step (base run, 262k games)")
    axes.set_ylabel("fraction")
    axes.set_title("What the model learns first: the rules, then the play")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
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
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=5)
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
        axes.grid(True, alpha=0.3)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=5, fontsize=7,
                  bbox_to_anchor=(0.5, -0.08))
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
    law, parameters = _data_law([(1, losses[0]["validation"]["loss"]), (5, losses[1]["validation"]["loss"]),
                                 (10, losses[2]["validation"]["loss"])])
    span = numpy.logspace(0, math.log10(20), 100)  # the fit, from 1M to 20M games

    figure, (loss_axes, ladder_axes, compression_axes) = plt.subplots(1, 3, figsize=(11, 3.2))
    loss_axes.semilogx(games, [e["validation"]["loss"] for e in losses], "o-", label="validation")
    loss_axes.semilogx(games, [e["strong"]["loss"] for e in losses], "s--", label="strong (both ≥2200)")
    loss_axes.semilogx(span, [law(d) for d in span], ":", color="tab:blue",
                       label="power law fitted to the three points")
    loss_axes.plot(10, law(10) - WIDTH_OFFSET, "*", color="tab:red", markersize=14,
                   label="predicted: w768l14 on 10M games")
    loss_axes.set_ylabel("held-out loss")
    loss_axes.set_title("The loss against the games of training")
    loss_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7)

    ladder_axes.semilogx(games, [d["stockfish-l0"]["score"] for d in duels], "o-", color="tab:red")
    ladder_axes.semilogx(games, [d["stockfish-l1"]["score"] for d in duels], "^-", color="tab:orange")
    ladder_axes.semilogx(games, [d["greedy"]["score"] for d in duels], "s-", color="tab:gray")
    ladder_axes.set_ylabel("score per 100 games")
    ladder_axes.set_title("Playing strength")
    ladder_axes.legend(["Stockfish level 0", "Stockfish level 1", "greedy mover"],
                       loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7)

    compression_axes.semilogx(games, [c["model"]["bits_per_game"] for c in compression], "o-")
    compression_axes.axhline(931, color="gray", linestyle=":", label="gzip of the UCI text")
    compression_axes.set_ylabel("bits per held-out game")
    compression_axes.set_title("Compressive power")
    compression_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7)

    for axes in (loss_axes, ladder_axes, compression_axes):
        axes.set_xlabel("training games (millions)")
        axes.grid(True, which="both", alpha=0.3)
    save(figure, "data-scaling.png")


def _curve(name, smooth=200):
    """The train loss against the games seen, from training.json of a run."""


    curves = json.load(open(RESULTS / "curves" / name / "training.json"))["curves"]
    loss = numpy.array(curves["train_loss"], dtype=float)
    if smooth > 1 and len(loss) > smooth:
        loss = numpy.convolve(loss, numpy.ones(smooth) / smooth, mode="valid")
    games = (numpy.array(curves["step"][:len(loss)]) + 1) * 64
    return games, loss


# The 99M run on 10M games: its printed progress while it trains (games seen, train loss)
W768_G10M_IN_FLIGHT = [(1_000_000, 1.243), (2_000_000, 1.112)]
WIDTH_OFFSET = 0.0088  # the 99M model's advantage over the 38M one, measured at 1M games (0.9273 vs 0.9361)


def chart_scaling_curves():
    """The loss curves of every run, the in-flight 99M run, and the prediction for it."""
    figure, (linear, loglog) = plt.subplots(1, 2, figsize=(11, 3.8))
    past = [("small", "small (0.2M, 262k games)"), ("base", "base (0.8M, 262k)"),
            ("w256l8", "w256l8 (6.3M, 1M)"), ("big", "big (38M, 1M)"), ("w768l14", "w768l14 (99M, 1M)")]
    for name, label in past:
        games, loss = _curve(name)
        for axes in (linear, loglog):
            axes.plot(games, loss, linewidth=0.8, alpha=0.45, label=label)

    games, loss = _curve("big-g10M")
    for axes in (linear, loglog):
        axes.plot(games, loss, linewidth=1.6, color="tab:blue", label="big-g10M (38M, 10M)")
    games5, loss5 = _curve("big-g5M")
    for axes in (linear, loglog):
        axes.plot(games5, loss5, linewidth=1.2, color="tab:cyan", alpha=0.8, label="big-g5M (38M, 5M)")

    # The in-flight 99M run: the losses printed so far, and the prediction for the rest
    in_flight = numpy.array(W768_G10M_IN_FLIGHT, dtype=float)
    for axes in (linear, loglog):
        axes.plot(in_flight[:, 0], in_flight[:, 1], "o", color="tab:red", markersize=5,
                  label="w768l14-g10M (99M, measured so far)")
        axes.plot(games, loss - WIDTH_OFFSET, "--", color="tab:red", linewidth=1.4,
                  label="prediction: the big-g10M curve, less the width offset")
        axes.axhline(0.8245 - WIDTH_OFFSET, color="tab:red", linestyle=":", linewidth=1)
    linear.annotate(f"predicted final: {0.8245 - WIDTH_OFFSET:.3f}", (2_500_000, 0.8157),
                    textcoords="offset points", xytext=(0, -14), fontsize=8, color="tab:red")

    linear.set_xlabel("games seen")
    linear.set_ylabel("train loss")
    linear.set_title("linear axes")
    loglog.set_xscale("log")
    loglog.set_yscale("log")
    loglog.set_xlabel("games seen (log)")
    loglog.set_ylabel("train loss (log)")
    loglog.set_title("log-log")
    for axes in (linear, loglog):
        axes.grid(True, which="both", alpha=0.3)
    figure.suptitle("The predicted scaling law of the data runs:  L(D) = 0.778 + 0.158 · D^(-0.53)"
                   "  —  and the in-flight 99M model, predicted to land at 0.816",
                   fontsize=11, y=1.04)
    handles, labels = linear.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=7,
                  bbox_to_anchor=(0.5, -0.10))
    save(figure, "scaling-curves.png")


def _data_law(points):
    """
    The power law fitted to the held-out loss against training games,
    L(D) = c + a * D^-b, through the (games, loss) points, D in millions of
    games. Fitted numerically; with three points the parameters are exactly
    determined and the law passes through all three.
    """
    from scipy.optimize import curve_fit

    games, losses = zip(*points)
    (c, a, b), _ = curve_fit(lambda d, c, a, b: c + a * d ** -b, games, losses,
                             p0=(0.8, 0.15, 0.5), maxfev=10_000)
    return lambda d: c + a * d ** -b, (c, a, b)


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
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=3)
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
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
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
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=5)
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
    chart_scaling_curves()
    chart_calibration()
    chart_openings()
    print(f"\n{len(list(FIGURES.glob('*.png')))} charts in {FIGURES}/")
