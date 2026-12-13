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
    """The data-scaling runs of the 38M model: 1M, 5M, 10M and 20M training games.
    The 20M run is the test of the law fitted to the first three points."""
    runs = [("big/step-15625", "1M", 1), ("big-g5M/step-78125", "5M", 5),
            ("big-g10M/step-156250", "10M", 10), ("big-g20M/step-312500", "20M", 20)]

    def result(path, name):
        return json.load(open(RESULTS / path / f"{name}.json"))["result"]

    losses = [result(path, "loss") for path, _, _ in runs]
    duels = [result(path, "duels") for path, _, _ in runs]
    compression = [result(path, "compression") for path, _, _ in runs]
    games = [1, 5, 10, 20]
    law, parameters = _data_law([(1, losses[0]["validation"]["loss"]), (5, losses[1]["validation"]["loss"]),
                                 (10, losses[2]["validation"]["loss"])])
    span = numpy.logspace(0, math.log10(20), 100)  # the fit, from 1M to 20M games

    figure, (loss_axes, ladder_axes, compression_axes) = plt.subplots(1, 3, figsize=(11, 3.2))
    loss_axes.semilogx(games[:3], [e["validation"]["loss"] for e in losses[:3]], "o-", label="validation")
    loss_axes.semilogx(games[:3], [e["strong"]["loss"] for e in losses[:3]], "s--", label="strong (both ≥2200)")
    loss_axes.semilogx(span, [law(d) for d in span], ":", color="tab:blue",
                       label="power law fitted to the three points")
    # the 20M run: the test of the extrapolation
    loss_axes.semilogx([20], [losses[3]["validation"]["loss"]], "*", markersize=14, color="black",
                       label=f"the 20M test: {losses[3]['validation']['loss']:.4f} "
                             f"vs {law(20):.4f} predicted")
    loss_axes.plot([1, 10], [0.9273, 0.8110], "o-", color="tab:red",
                   label="w768l14 (99M): the 1M and 10M game runs")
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


# The 99M model's advantage over the 38M one, measured at 1M games (0.9273 vs 0.9361):
# the basis of the prediction that was made for the 99M run on 10M games
WIDTH_OFFSET = 0.0088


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

    # The 99M run on 10M games: its measured curve, and the prediction that was made for it
    games99, loss99 = _curve("w768l14-g10M")
    for axes in (linear, loglog):
        axes.plot(games99, loss99, color="tab:red", linewidth=1.4,
                  label="w768l14-g10M (99M, 10M games, measured)")
        axes.plot(games, loss - WIDTH_OFFSET, "--", color="tab:red", linewidth=1.2, alpha=0.7,
                  label="the prediction that was made: the big-g10M curve, less the width offset")
    linear.annotate("predicted 0.816 — measured 0.811", (2_200_000, 0.795),
                    textcoords="offset points", xytext=(0, -12), fontsize=8, color="tab:red")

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
    figure.suptitle("The predicted scaling law of the data runs:  L(D) = 0.778 + 0.158 · D^(-0.53)",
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


    print(f"\n{len(list(FIGURES.glob('*.png')))} charts in {FIGURES}/")


W768 = "w768l14-g10M/step-156250"   # the latest model: 99M parameters, 10M games


def _result(run, name):
    return json.load(open(RESULTS / run / f"{name}.json"))["result"]


def chart_w768_loss():
    """The full training loss curve of the latest model, with its held-out results."""
    games, loss = _curve("w768l14-g10M", smooth=500)
    figure, axes = plt.subplots(figsize=(7, 3.8))
    axes.plot(games, loss, color="tab:red", linewidth=1.4,
              label="train loss (smoothed)")
    axes.axhline(0.8110, color="tab:red", linestyle="--", linewidth=1,
                 label="held-out loss at the end: validation 0.811")
    axes.axhline(0.8121, color="tab:red", linestyle=":", linewidth=1,
                 label="strong split (both players ≥2200): 0.812")
    axes.annotate("final train loss 0.817", (games[-1], loss[-1]), xytext=(-110, 14),
                  textcoords="offset points", fontsize=8, color="tab:red")
    axes.set_xlabel("games seen")
    axes.set_ylabel("cross-entropy (nats per token)")
    axes.set_title("w768l14-g10M (99M parameters, 10M games): the full training run")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    axes.grid(True, alpha=0.3)
    save(figure, "w768-g10M-loss.png")


def chart_scaling_laws():
    """The fitted data-scaling laws of both big models, extrapolated to the whole dataset."""
    big_points = [(1, 0.9361), (5, 0.8452), (10, 0.8245)]
    big_law, _ = _data_law(big_points)
    # The 99M model: two measured points; its law takes the 38M one's shape (a, b), with the
    # floor that puts it through the 10M point.
    a, b = 0.158, 0.53
    floor_99 = 0.8110 - a * 10 ** -b
    span = numpy.logspace(0, math.log10(66.4), 200)

    figure, axes = plt.subplots(figsize=(7, 4))
    axes.semilogx([d for d, _ in big_points], [l for _, l in big_points], "o", color="tab:blue",
                  label="38M model: measured (1M, 5M, 10M games)")
    axes.semilogx(span, [big_law(d) for d in span], "--", color="tab:blue",
                  label="38M: fitted law, L(D) = 0.778 + 0.158 · D^(-0.53)")
    axes.semilogx([1, 10], [0.9273, 0.8110], "o", color="tab:red",
                  label="99M model: measured (1M and 10M games)")
    axes.semilogx(span, [floor_99 + a * d ** -b for d in span], "--", color="tab:red",
                  label="99M: the same shape, anchored at its 10M point")
    axes.axvline(66.4, color="gray", linestyle=":", linewidth=1)
    axes.annotate("the whole dataset (66.4M games):\n38M → 0.795,  99M → 0.781", (66.4, 0.90),
                  xytext=(-150, 0), textcoords="offset points", fontsize=8, color="gray")
    axes.set_xlabel("training games (millions, log scale)")
    axes.set_ylabel("held-out loss")
    axes.set_title("The data-scaling laws of the two big models")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    axes.grid(True, which="both", alpha=0.3)
    save(figure, "scaling-laws.png")


def chart_prediction():
    """The latest model's measured training curve against the prediction that was made."""
    games, loss = _curve("w768l14-g10M", smooth=500)
    predicted_games, predicted_loss = _curve("big-g10M", smooth=500)
    figure, axes = plt.subplots(figsize=(7, 3.8))
    axes.plot(predicted_games, predicted_loss - WIDTH_OFFSET, "--", color="tab:orange",
              linewidth=1.4, label="the prediction: the big-g10M curve, less the width offset")
    axes.plot(games, loss, color="tab:red", linewidth=1.4,
              label="w768l14-g10M: measured")
    axes.axhline(0.816, color="tab:orange", linestyle=":", linewidth=1,
                 label="predicted held-out loss at the end: 0.816")
    axes.axhline(0.8110, color="tab:red", linestyle=":", linewidth=1,
                 label="measured: 0.811")
    axes.annotate("measured 0.811\n(predicted 0.816)", (games[-1], 0.806), xytext=(-100, 10),
                  textcoords="offset points", fontsize=8, color="tab:red")
    axes.set_xlabel("games seen")
    axes.set_ylabel("train loss (smoothed)")
    axes.set_title("The 99M run against the prediction made for it, day of the launch")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    axes.grid(True, alpha=0.3)
    save(figure, "prediction.png")


def chart_w768_dashboard():
    """The latest model's performance, a battery of panels."""
    loss, legality = _result(W768, "loss"), _result(W768, "legality")
    duels, search = _result(W768, "duels"), _result(W768, "search")
    compression = _result(W768, "compression")
    calibration, openings = _result(W768, "calibration"), _result(W768, "openings")
    valid = _result(W768, "valid_uci")

    figure, panels = plt.subplots(2, 4, figsize=(15, 6.4))

    ladder, labels = [], ["random", "greedy", "SF l0", "SF l1", "SF l2"]
    for opponent in ["random", "greedy", "stockfish-l0", "stockfish-l1", "stockfish-l2"]:
        ladder.append(duels[opponent]["score"])
    axes = panels[0][0]
    axes.bar(labels, ladder, color=["tab:gray", "tab:gray", "tab:red", "tab:red", "tab:red"])
    axes.set_ylabel("score / 100")
    axes.set_title("greedy play, the opponent ladder")
    axes.tick_params(axis="x", rotation=30)
    axes.grid(True, axis="y", alpha=0.3)

    axes = panels[0][1]
    axes.bar(["greedy", "SF l0", "SF l1", "SF l2"],
             [search[opponent]["score"] for opponent in ["greedy", "stockfish-l0", "stockfish-l1", "stockfish-l2"]],
             color=["tab:gray", "tab:red", "tab:red", "tab:red"])
    axes.set_ylabel("score / 100")
    axes.set_title("search (depth 2, top-8 pruning)")
    axes.tick_params(axis="x", rotation=30)
    axes.grid(True, axis="y", alpha=0.3)

    axes = panels[0][2]
    codecs = ["model", "gzip\ntokens", "order-0", "uniform", "gzip\nUCI text"]
    bits = [compression["model"]["bits_per_game"], compression["gzip_token_bytes"]["bits_per_game"],
            compression["order_0"]["bits_per_game"], compression["uniform"]["bits_per_game"],
            compression["gzip_uci_text"]["bits_per_game"]]
    axes.bar(codecs, bits, color=["tab:red", "tab:gray", "tab:gray", "tab:gray", "tab:gray"])
    axes.set_ylabel("bits / held-out game")
    axes.set_title(f"compression ({compression['games']} games)")
    axes.tick_params(axis="x", rotation=30)
    axes.grid(True, axis="y", alpha=0.3)

    axes = panels[0][3]
    names = [label for label in calibration["by_number_of_legal_moves"]
             if calibration["by_number_of_legal_moves"][label].get("positions")]
    axes.plot(names, [calibration["by_number_of_legal_moves"][n]["mean_entropy_bits"] for n in names], "o-")
    axes.set_ylabel("entropy (bits)")
    axes.set_title("certainty by number of legal moves")
    axes.tick_params(axis="x", rotation=45)
    axes.grid(True, alpha=0.3)

    axes = panels[1][0]
    axes.bar(["first 10\nplies", "plies 20–40", "last 10\nplies", "whole\ngames"],
             [openings["perplexity_opening"], openings["perplexity_middlegame"],
              openings["perplexity_last_plies"], openings["perplexity_whole_game"]])
    axes.set_ylabel("perplexity")
    axes.set_title("perplexity by phase of the game")
    axes.grid(True, axis="y", alpha=0.3)

    axes = panels[1][1]
    stops = valid["free_play"]["stop_reasons"]
    axes.barh(list(stops.keys()), list(stops.values()), color="tab:gray")
    axes.set_xlabel("games of 100 (free play vs a random mover)")
    axes.set_title("how the free-play games ended")
    axes.grid(True, axis="x", alpha=0.3)

    axes = panels[1][2]
    curve = openings["per_ply_loss_curve"]
    axes.plot([point["ply"] for point in curve], [point["mean_loss"] for point in curve])
    axes.set_xlabel("ply")
    axes.set_ylabel("mean loss")
    axes.set_title("the loss at every ply of the held-out games")
    axes.grid(True, alpha=0.3)

    axes = panels[1][3]
    axes.axis("off")
    stats = (
        f"w768l14-g10M — 99,215,616 parameters, 10M games\n\n"
        f"held-out loss          {loss['validation']['loss']:.4f}   (ppl {loss['validation']['perplexity']:.2f})\n"
        f"strong split           {loss['strong']['loss']:.4f}   (ppl {loss['strong']['perplexity']:.2f})\n"
        f"move agreement         {legality['agreement']:.3f}\n"
        f"legal moves            {legality['legal']:.3f}\n"
        f"forced: predicts       {calibration['forced']['predicted_the_only_move']:.3f}\n"
        f"forced: entropy        {calibration['forced']['mean_entropy_bits']:.2f} bits\n"
        f"ρ (entropy, branching) {calibration['spearman_entropy_branching']:.3f}\n"
        f"free play legal        {valid['free_play']['legal_rate']:.3f}\n"
        f"compression            {compression['model']['bits_per_game']:.0f} bits/game\n"
        f"  vs gzip of the text  {compression['gzip_uci_text']['bits_per_game']:.0f} bits/game"
    )
    axes.text(0, 1, stats, family="monospace", fontsize=8.5, va="top")

    figure.suptitle("w768l14-g10M (99M parameters, 10M games): the battery of its performance",
                    fontsize=13, y=1.02)
    save(figure, "w768-g10M-dashboard.png")




# --------------------------------------------------------------------------- interpretability

INTERPRET_RUNS = [("w768l14-g10M", "99M"), ("big-g10M", "38M"), ("base", "0.8M")]
INTERPRET_COLORS = {"w768l14-g10M": "tab:red", "big-g10M": "tab:blue", "base": "tab:gray"}


def _interpret(run, suffix=""):
    return json.load(open(RESULTS / "interpret" / f"{run}{suffix}.json"))


def chart_interpret_sweeps():
    """The site sweep of every case study: where in the depth of the model each fact is written."""
    data = _interpret("w768l14-g10M")
    figure, panels = plt.subplots(2, 2, figsize=(9, 6))
    sites = list(range(0, 1 + data["layers"]))
    studies = [("result", "the result of the game (balanced accuracy)",
                lambda site: data["result"]["sweep"][str(site)], 1 / 3, sites),
               ("material", "the material balance (r2)",
                lambda site: data["material"]["sweep"][str(site)], 0.0, sites),
               ("board", "the board (mean square accuracy)",
                lambda site: data["board"]["sweep"][str(site)]["mean accuracy"],
                data["board"]["majority baseline"], sites),
               ("openings", "the opening, at ply 10 (balanced accuracy)",
                lambda site: data["openings"]["sweep at ply 10"][str(site)]["balanced accuracy"],
                data["openings"]["chance"], sites)]
    for axes, (name, title, values, chance, sites) in zip(panels.flat, studies):
        axes.plot(sites, [values(site) for site in sites], "o-", color="tab:red", label="the probe")
        axes.axhline(chance, color="gray", linestyle=":", linewidth=1, label="the chance / the majority baseline")
        axes.set_xlabel("site (0 = the embedding, 1-14 = the layers)")
        axes.set_title(title, fontsize=10)
        axes.grid(True, alpha=0.3)
    panels[0][0].set_ylabel("balanced accuracy")
    panels[0][1].set_ylabel("r2")
    panels[1][0].set_ylabel("accuracy")
    panels[1][1].set_ylabel("balanced accuracy")
    figure.suptitle("Where each fact is written: the linear probe at every site of the 99M model", y=1.0)
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    save(figure, "interpret-sweeps.png")


PIECE_LETTERS = {1: "P", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K",
                 7: "p", 8: "n", 9: "b", 10: "r", 11: "q", 12: "k"}


def _draw_board(axes, codes, title):
    """One 8x8 board from the 64 occupancy codes (a1 = 0, as in python-chess)."""
    from matplotlib.patches import Rectangle
    axes.set_xlim(0, 8)
    axes.set_ylim(0, 8)
    axes.axis("off")
    for square in range(64):
        file, rank = square % 8, square // 8
        axes.add_patch(Rectangle((file, 7 - rank), 1, 1, linewidth=0,
                                 color="#efefef" if (file + rank) % 2 == 0 else "#9f9f9f"))
    for example in range(64):
        file, rank = example % 8, example // 8
        if codes[example]:
            axes.text(file + 0.5, 7 - rank + 0.52, PIECE_LETTERS[codes[example]], ha="center", va="center",
                      fontsize=13, color="white" if codes[example] < 7 else "black",
                      fontweight="bold" if codes[example] < 7 else "normal")
    axes.set_title(title, fontsize=9)


def chart_interpret_boards():
    """The board read out of the residual stream: three held-out games, the truth against the probe."""
    data = _interpret("w768l14-g10M")
    examples = data["board"]["example boards"]
    figure, panels = plt.subplots(len(examples), 2, figsize=(4.6, 2.3 * len(examples)))
    for row, example in enumerate(examples):
        truth = example["true"]
        predicted = example["predicted"]
        wrong = [square for square in range(64) if truth[square] != predicted[square]]
        _draw_board(panels[row][0], truth, f"game {example['game']}, ply {example['ply']}: the truth")
        board_codes = list(predicted)
        _draw_board(panels[row][1], board_codes,
                    f"the linear probe: {64 - len(wrong)}/64 squares right" + (f" (wrong: {' '.join(PIECE_LETTERS_SQUARE_NAME(square) for square in wrong)})" if wrong else ""))
    figure.suptitle("The board state, extracted by one linear map from the 99M model's residual stream", y=1.01)
    figure.tight_layout()
    save(figure, "interpret-boards.png")


def PIECE_LETTERS_SQUARE_NAME(square):
    return "abcdefgh"[square % 8] + str(square // 8 + 1)


def chart_interpret_openings():
    """The accuracy of the opening probe against the ply: when does the opening end?"""
    figure, axes = plt.subplots(figsize=(7, 3.8))
    for run, label in INTERPRET_RUNS:
        data = _interpret(run)
        curve = data["openings"]["accuracy against ply"]
        axes.plot([point["ply"] for point in curve], [point["balanced accuracy"] for point in curve],
                  "o-", color=INTERPRET_COLORS[run], label=f"{label} parameters")
    axes.axhline(_interpret("w768l14-g10M")["openings"]["chance"], color="gray", linestyle=":",
                 linewidth=1, label="chance (1/100)")
    axes.annotate("the opening ends\naround here", (16, 0.42), xytext=(30, 0.5), fontsize=8, color="gray",
                  arrowprops=dict(arrowstyle="->", color="gray"))
    axes.set_xlabel("ply (both sides counted; a probe is trained fresh at every ply)")
    axes.set_ylabel("balanced accuracy on the 100 most common ECO codes")
    axes.set_title("When does the opening end: how long the ECO code stays readable in the residual stream")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    axes.grid(True, alpha=0.3)
    save(figure, "interpret-openings.png")


def chart_interpret_implicit():
    """The implicit moves and the last touch: where the board probe errs."""
    flagship = _interpret("w768l14-g10M", "-implicit")
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.8))

    # left: the error rate by the recency of the last touch, the flagship model
    axes = panels[0]
    recency = flagship["last touch recency"]["linear"]
    order = ["0-2", "3-5", "6-10", "11-20", "21-40", "41+", "never touched"]
    axes.plot(range(len(order)), [recency[bucket]["error rate"] for bucket in order], "o-", color="tab:red")
    axes.set_xticks(range(len(order)), order)
    axes.set_ylabel("error rate (the linear probe)")
    axes.set_xlabel("plies since the square was last touched")
    axes.set_title("the error by last-touch recency (99M):\nthe hot, just-touched squares are the hard ones", fontsize=10)
    axes.grid(True, alpha=0.3)

    # right: the implicit squares, against their controls, across the model sizes
    axes = panels[1]
    labels = ["rook origin\nafter castling", "same squares,\nnever castled", "rook destination\nafter castling",
              "the king's square\n(explicit move)", "captured pawn\nright after e.p.", "other squares of\nthe same positions"]
    width = 0.25
    for index, (run, label) in enumerate(INTERPRET_RUNS):
        data = _interpret(run, "-implicit")["implicit moves"]["linear"]
        castling, en_passant = data["castling"], data["en passant"]
        values = [castling["rook origin (implicit vacating)"]["after castling"],
                  castling["rook origin (implicit vacating)"]["same squares, never castled"],
                  castling["rook destination (implicit filling)"]["after castling"],
                  castling["king destination (explicit move)"],
                  en_passant["captured pawn square (implicit vacating)"]["right after"],
                  en_passant["other squares of the same positions"]]
        axes.bar([position + index * width for position in range(len(labels))], values, width,
                 color=INTERPRET_COLORS[run], label=f"{label} parameters")
    axes.set_xticks([position + width for position in range(len(labels))], labels, fontsize=7)
    axes.set_ylabel("error rate (the linear probe)")
    axes.set_title("the squares the tokens never mention, against their controls", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), fontsize=8, ncol=3)
    axes.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    save(figure, "interpret-implicit.png")


def chart_interpret_mlp():
    """The two-layer MLP probe against the linear one, across the model sizes."""
    figure, panels = plt.subplots(1, 3, figsize=(11, 3.4))
    studies = [("board", "occupied accuracy", lambda d, probe: d[probe]["occupied accuracy"], None),
               ("material", "material r2", lambda d, probe: d["material"][f"{'mlp' if probe == 'mlp' else 'linear'} r2"], 0.0),
               ("result", "balanced accuracy", lambda d, probe: d["result"][f"{'mlp' if probe == 'mlp' else 'linear'} balanced accuracy"], 1 / 3)]
    for axes, (name, title, values, chance) in zip(panels, studies):
        width = 0.35
        for index, (run, label) in enumerate(INTERPRET_RUNS):
            data = _interpret(run, "-implicit")
            axes.bar([index - width / 2], [values(data, "linear")], width, color="tab:orange", label="linear" if index == 0 else None)
            axes.bar([index + width / 2], [values(data, "mlp")], width, color="tab:purple", label="two-layer MLP" if index == 0 else None)
        if chance is not None:
            axes.axhline(chance, color="gray", linestyle=":", linewidth=1)
        axes.set_xticks(range(len(INTERPRET_RUNS)), [label for _, label in INTERPRET_RUNS])
        axes.set_title(f"{name}: {title}", fontsize=10)
        axes.grid(True, axis="y", alpha=0.3)
    handles, labels_ = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels_, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("How much is in the residual stream but not linearly readable", y=1.02)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    save(figure, "interpret-mlp.png")


def chart_interpret_attention():
    """The attention: the heads that look at the last touch of the query square."""
    data = _interpret("w768l14-g10M", "-attention")
    figure, panels = plt.subplots(1, 2, figsize=(11, 4.2),
                                  gridspec_kw={"width_ratios": [1, 1.4]})

    # left: the same-square mass of every head, destination queries
    last = numpy.array(data["destination queries"]["same_last"])
    recency = numpy.array(data["destination queries"]["recency"])
    image = panels[0].imshow(last - recency, aspect="auto", cmap="Reds")
    panels[0].set_xlabel("head")
    panels[0].set_ylabel("layer")
    panels[0].set_title("the last-touch mass above the recency baseline\n(destination queries, per head)", fontsize=9)
    figure.colorbar(image, ax=panels[0], shrink=0.8)

    # right: the mass by relative distance, a few layers
    axes = panels[1]
    distance = numpy.array(data["mass by distance (mean over heads, first 40)"])
    for layer in (0, 3, 6, 9, 12, 13):
        axes.plot(range(1, 41), distance[layer], label=f"layer {layer}")
    axes.set_xlabel("tokens back from the query")
    axes.set_ylabel("mean attention mass")
    axes.set_title("how far back each layer looks", fontsize=9)
    axes.set_yscale("log")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=6)
    axes.grid(True, alpha=0.3, which="both")
    figure.suptitle("Where the heads look: same-square tracking and the distance profile (99M model)", y=1.02)
    figure.tight_layout()
    save(figure, "interpret-attention.png")



def chart_interpret_behavior():
    """The raw move against the board probe: where legality fails, and whether misreads explain it."""
    data = _interpret("w768l14-g10M", "-behavior")
    r = data["raw move"]
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.6))

    axes = panels[0]
    stages = ["the raw origin\n(pointed at a movable piece)", "the raw destination,\ngiven a legal origin", "play restricted to\nthe legal moves (§4)"]
    values = [r["origin legality"], r["destination legality, given a legal origin"], 0.996]
    axes.bar(range(3), values, color=["tab:red", "tab:red", "tab:gray"])
    axes.set_xticks(range(3), stages, fontsize=8)
    axes.set_ylim(0, 1.09)
    axes.set_ylabel("fraction legal")
    for index, value in enumerate(values):
        axes.text(index, value + 0.02, f"{value:.1%}", ha="center", fontsize=9)
    axes.set_title("where the raw move of the 99M model is illegal", fontsize=10)
    axes.grid(True, axis="y", alpha=0.3)

    axes = panels[1]
    labels = ["origin square,\ngiven a legal origin", "origin square,\ngiven an illegal origin",
              "destination square,\ngiven a legal destination", "destination square,\ngiven an illegal destination"]
    values = [r["origin square misread, given legal"], r["origin square misread, given illegal"],
              r["destination square misread, given legal"], r["destination square misread, given illegal"]]
    axes.bar(range(4), values, color=["tab:blue", "tab:red", "tab:blue", "tab:red"])
    axes.set_xticks(range(4), labels, fontsize=7)
    axes.set_ylabel("the board probe misreads the square")
    for index, value in enumerate(values):
        axes.text(index, value + 0.005, f"{value:.1%}", ha="center", fontsize=9)
    axes.set_title(f"misread squares against legality ({r['origin illegal']} illegal origins of {data['test positions']})", fontsize=10)
    axes.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    save(figure, "interpret-behavior.png")


def chart_interpret_transpositions():
    """The residual stream of transposition pairs: does the model converge on the position?"""
    data = _interpret("w768l14-g10M", "-transpositions")
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.8))

    axes = panels[0]
    sites = list(range(len(data["cosine similarity by site"]["transpositions"])))
    axes.plot(sites, data["cosine similarity by site"]["transpositions"], "o-", color="tab:red",
              label="transpositions: the same position, different move orders")
    axes.plot(sites, data["cosine similarity by site"]["controls (different positions)"], "o-", color="tab:gray",
              label="controls: different positions, the same ply")
    axes.set_xlabel("site (0 = the embedding, 1-14 = the layers)")
    axes.set_ylabel("mean cosine similarity of the pair")
    axes.set_title("the residual stream converges on the position", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)
    axes.grid(True, alpha=0.3)

    axes = panels[1]
    trans = data["next move"]["transpositions"]
    control = data["next move"]["controls (different positions)"]
    labels = ["mean KL of the\nnext-move distribution", "median KL", "greedy move agreement"]
    trans_values = [trans["mean KL (nats)"], trans["median KL"], trans["greedy next-token agreement"]]
    control_values = [control["mean KL (nats)"], control["median KL"], control["greedy next-token agreement"]]
    width = 0.35
    axes.bar([0 - width / 2, 1 - width / 2, 2 - width / 2], trans_values, width, color="tab:red", label="transpositions")
    axes.bar([0 + width / 2, 1 + width / 2, 2 + width / 2], control_values, width, color="tab:gray", label="controls")
    axes.set_yscale("log")
    axes.set_xticks(range(3), labels, fontsize=8)
    axes.set_ylabel("KL (nats, log)  /  agreement")
    for x, value in zip([0 - width / 2, 1 - width / 2, 2 - width / 2], trans_values):
        axes.text(x, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    for x, value in zip([0 + width / 2, 1 + width / 2, 2 + width / 2], control_values):
        axes.text(x, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    axes.set_title("does the transposition matter to the predictions?", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)
    axes.grid(True, axis="y", alpha=0.3, which="both")
    figure.tight_layout()
    save(figure, "interpret-transpositions.png")


def chart_interpret_emergence():
    """The world model over training: when each fact becomes readable."""
    data = _interpret("emergence-w768l14-g10M")["checkpoints"]
    steps = sorted(int(step) for step in data)
    games = [int(step) * 64 / 1e6 for step in steps]  # batch 64 games per step
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.8))

    axes = panels[0]
    axes.semilogx(games, [data[str(step)]["held-out loss"] for step in steps], "o-", color="gray", label="held-out loss (right axis)")
    axes.set_xlabel("training games seen (millions, log)")
    axes.set_ylabel("probe accuracy / r2")
    axes2 = axes.twinx()
    axes.semilogx(games, [data[str(step)]["board accuracy"] for step in steps], "o-", color="tab:red",
                  label="board (mean square accuracy)")
    axes.semilogx(games, [data[str(step)]["material r2"] for step in steps], "o-", color="tab:purple", label="material (r2)")
    axes.semilogx(games, [data[str(step)]["result balanced accuracy"] for step in steps], "o-", color="tab:blue",
                  label="result (balanced accuracy)")
    axes.axhline(1 / 3, color="tab:blue", linestyle=":", linewidth=1)
    axes2.set_ylabel("held-out loss on the probe positions", color="gray")
    axes2.tick_params(axis="y", colors="gray")
    axes2.set_ylim(0, 4.8)
    axes.set_title("the board forms early; the material turns nonlinear", fontsize=10)
    handles, labels = axes.get_legend_handles_labels()
    order = [0, 2, 3, 1]
    axes.legend([handles[i] for i in order], [labels[i] for i in order],
                loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8, ncol=2)
    axes.grid(True, alpha=0.3)

    axes = panels[1]
    axes.semilogx(games, [data[str(step)]["en passant: captured square right"] for step in steps], "o-",
                  color="tab:green", label="the captured pawn's square read right")
    axes.semilogx(games, [data[str(step)]["en passant: pawn ghost rate"] for step in steps], "o-",
                  color="tab:red", label="the ghost pawn: the capture's victim still 'there'")
    axes.annotate("the rule arrives:\nghosts 33% → 9% → 0", xy=(2.1, 0.33), xytext=(0.35, 0.55), fontsize=8,
                  arrowprops=dict(arrowstyle="->"))
    axes.set_xlabel("training games seen (millions, log)")
    axes.set_ylabel("rate (right after an en passant capture)")
    axes.set_title("the en passant rule, a phase transition over training", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    save(figure, "interpret-emergence.png")



def chart_interpret_state():
    """The rest of the state: the attack map, check, the castling rights, the mobility."""
    data = _interpret("w768l14-g10M", "-state")
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.8))

    axes = panels[0]
    attack = data["attack map"]
    labels = ["the attack map\n(4 classes per square)", "occupied squares\nattacked right", "empty squares\nattacked right"]
    values = [attack["mean accuracy"], attack["accuracy on occupied squares"], attack["accuracy on empty squares"]]
    axes.bar(range(3), values, color=["tab:red", "tab:blue", "tab:gray"])
    axes.axhline(attack["majority baseline"], color="gray", linestyle=":", linewidth=1,
                 label=f"the majority baseline ({attack['majority baseline']:.3f})")
    for index, value in enumerate(values):
        axes.text(index, value + 0.01, f"{value:.3f}", ha="center", fontsize=9)
    axes.set_ylim(0.5, 1.0)
    axes.set_xticks(range(3), labels, fontsize=8)
    axes.set_ylabel("accuracy")
    axes.set_title("is this square attacked, and by whom", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    axes.grid(True, axis="y", alpha=0.3)

    axes = panels[1]
    facts = data["binary facts"]
    names = ["in check", "white O-O", "white O-O-O", "black O-O", "black O-O-O", "e.p. available\n(too rare to read)"]
    keys = ["check", "castling right: white kingside", "castling right: white queenside",
            "castling right: black kingside", "castling right: black queenside", "en passant available"]
    values = [facts[key]["balanced accuracy"] for key in keys]
    axes.bar(range(len(values)), values, color=["tab:red"] * 5 + ["tab:gray"])
    axes.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="chance")
    for index, value in enumerate(values):
        axes.text(index, value + 0.005, f"{value:.2f}", ha="center", fontsize=8)
    axes.set_ylim(0, 1.1)
    axes.set_xticks(range(len(values)), names, fontsize=7)
    axes.set_ylabel("balanced accuracy")
    axes.set_title(f"check and the castling rights; mobility r2 = {data['mobility']['r2']:.2f}", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    axes.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    save(figure, "interpret-state.png")


def chart_interpret_value():
    """The value probe: Stockfish's evaluation read out of the residual stream."""
    data = _interpret("w768l14-g10M", "-value")
    figure, axes = plt.subplots(figsize=(7, 3.8))
    r2 = data["r2"]
    names = ["the material\nbalance", "the material\nbalance, MLP", "the residual\nstream", "the residual\nstream, MLP",
             "the residual\n+ the material"]
    values = [r2["material (side to move), linear"], r2["material (side to move), mlp"],
              r2["residual stream, linear"], r2["residual stream, mlp"], r2["residual + material, linear"]]
    colors = ["tab:gray", "tab:gray", "tab:red", "tab:red", "tab:purple"]
    axes.bar(range(len(values)), values, color=colors)
    for index, value in enumerate(values):
        axes.text(index, value + 0.01, f"{value:.2f}", ha="center", fontsize=9)
    axes.set_xticks(range(len(values)), names, fontsize=8)
    axes.set_ylabel("r2 against Stockfish's evaluation (depth 12)")
    axes.set_title("Who is winning: the evaluation read from the residual stream beats the material balance")
    axes.grid(True, axis="y", alpha=0.3)
    save(figure, "interpret-value.png")


def chart_interpret_steering():
    """Steering: a piece written into the residual stream, and a piece removed from it."""
    data = _interpret("w768l14-g10M", "-steering")
    alphas = [str(alpha) for alpha in data["alphas"]]
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)

    for axes, (name, control, title) in zip(panels, (
            ("ghost", "ghost control (random direction)", "a ghost piece written to an empty square"),
            ("blinded", "blinded control (random direction)", "a real piece subtracted from its square"))):
        for label, key, color in (("the edited square", "delta origin logprob", "tab:red"),
                                  ("its peer squares (the flattening floor)", "delta logprob, peer squares", "tab:orange")):
            axes.plot(range(len(alphas)), [data["results"][name][alpha][key] for alpha in alphas],
                      "o-", color=color, label=label)
        axes.plot(range(len(alphas)),
                  [data["results"][control][alpha]["delta origin logprob"] for alpha in alphas],
                  "o--", color="gray", label="a random direction, on the same square")
        axes.set_xlabel("edit strength (fraction of the residual norm)")
        axes.set_title(title, fontsize=10)
        axes.grid(True, alpha=0.3)
        if name == "ghost":
            axes.annotate("the model's raw move\nbecomes this square\n(19% of positions)", (3, 6.7),
                          xytext=(1.2, 5.2), fontsize=8, arrowprops=dict(arrowstyle="->"))
    panels[0].set_ylabel("change in the square's raw origin logprob")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("Steering the residual stream: writing a piece in, and blinding the model to one", y=1.02)
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    save(figure, "interpret-steering.png")



LR_SWEEPS = [("w256l8-lr", "w256l8 (6.3M)", "tab:blue"), ("big-lr", "big (38M)", "tab:red")]


def _sweep_runs(prefix):
    """The runs of one LR sweep: (lr, validation loss, training curve) per run."""
    runs = []
    for directory in sorted((RESULTS / "curves").glob(f"{prefix}*")):
        if not (directory / "training.json").exists():
            continue  # a run that has not landed yet
        data = json.load(open(directory / "training.json"))
        if data["validation_loss"] is None or not data["curves"]["train_loss"]:
            continue
        games = [step * data["batch_size"] for step in data["curves"]["step"]]
        runs.append({"lr": data["learning_rate"], "validation": data["validation_loss"],
                     "games": games, "loss": data["curves"]["train_loss"]})
    return sorted(runs, key=lambda run: run["lr"])


def chart_lr_sweep():
    """The learning rate sweep: validation loss against the learning rate, and the runs."""
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.9))

    # left: validation loss against the learning rate, one line per model size
    axes = panels[0]
    for prefix, label, color in LR_SWEEPS:
        runs = _sweep_runs(prefix)
        if not runs:
            continue
        axes.loglog([run["lr"] for run in runs], [run["validation"] for run in runs],
                    "o-", color=color, label=f"{label} parameters")
    axes.axvline(0.0064, color="gray", linestyle=":", linewidth=1,
                 label="0.0064: the default of every run")
    axes.set_xlabel("peak learning rate (muP-scaled, log)")
    axes.set_ylabel("held-out loss")
    axes.set_title("the optimum sits at the default, with a sharp right edge", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    axes.grid(True, alpha=0.3, which="both")

    # right: the training curves of the medium model, one per learning rate
    axes = panels[1]
    runs = _sweep_runs("w256l8-lr")
    colormap = plt.cm.coolwarm(numpy.linspace(0.05, 0.95, len(runs)))
    for run, color in zip(runs, colormap):
        smooth = max(1, len(run["games"]) // 300)
        losses = numpy.array(run["loss"])
        trimmed = losses[:len(losses) // smooth * smooth].reshape(-1, smooth).mean(1)
        games = run["games"][:len(trimmed) * smooth:smooth]
        axes.plot(games, trimmed, linewidth=1.2, color=color, label=f"lr {run['lr']}")
    axes.set_xlabel("games seen")
    axes.set_ylabel("train loss (smoothed)")
    axes.set_title("the medium model (w256l8): each learning rate, same games", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=7, ncol=4)
    axes.grid(True, alpha=0.3)
    figure.tight_layout()
    save(figure, "lr-sweep.png")



def chart_ablation():
    """The ablation of the last-touch heads: what breaks when they are zeroed."""
    data = _interpret("w768l14-g10M", "-ablation")
    order = ["clean", "L7H6", "L4H17", "L7H6+L4H17",
             "same-layer controls (L4H1, L7H18)", "random pair [(12, 13), (13, 12)]"]
    conditions = [data["conditions"][name] for name in order]
    labels = ["clean", "L7H6", "L4H17", "both", "controls\n(same layers)", "random\npair"]
    last_touch = [True, True, True, True, False, False]  # the two control conditions
    colors = ["#4477aa", "#ee6677", "#ee6677", "#ee6677", "#777777", "#bbbbbb"]

    figure, panels = plt.subplots(1, 4, figsize=(16, 4.0))

    # the loss, the headline: the last-touch heads are 30x more costly than the controls
    axes = panels[0]
    axes.bar(range(6), [entry["loss"] for entry in conditions], color=colors)
    axes.axhline(conditions[0]["loss"], color="#4477aa", linestyle="--", linewidth=1)
    axes.set_xticks(range(6), labels, fontsize=8)
    axes.set_ylabel("loss on held-out games")
    axes.set_title("the loss", fontsize=10)
    axes.grid(True, alpha=0.3, axis="y")

    # the board probe: retrained on the ablated activations, and the clean probe applied to them
    axes = panels[1]
    width = 0.4
    retrained = [entry["board"]["mean accuracy"] for entry in conditions]
    transferred = [entry["board"]["clean probe, mean accuracy"] for entry in conditions]
    axes.bar(numpy.arange(6) - width / 2, retrained, width, label="probe retrained", color="#4477aa")
    axes.bar(numpy.arange(6) + width / 2, transferred, width, label="clean probe applied", color="#ee6677")
    axes.axhline(data["majority baseline"], color="black", linestyle=":", linewidth=1, label="majority baseline")
    axes.set_xticks(range(6), labels, fontsize=8)
    axes.set_ylabel("board accuracy")
    axes.set_ylim(0.90, 1.0)
    axes.set_title("the board, still readable", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=3)
    axes.grid(True, alpha=0.3, axis="y")

    # the raw two-step greedy move: the destination choice is what breaks
    axes = panels[2]
    axes.bar(range(6), [entry["raw move"]["origin legality"] for entry in conditions], color=colors)
    axes.set_xticks(range(6), labels, fontsize=8)
    axes.set_ylabel("origin legality of the raw move")
    axes.set_ylim(0.95, 1.0)
    axes.set_title("the raw move, origin step", fontsize=10)
    axes.grid(True, alpha=0.3, axis="y")

    # the errors by last-touch recency: the damage is on the just-touched squares
    axes = panels[3]
    buckets = ["1-2", "3-5", "6-10", "11-20", "21-40", "41+ plies ago"]
    picks = ["clean", "L7H6", "L7H6+L4H17", "same-layer controls (L4H1, L7H18)"]
    line_colors = ["#4477aa", "#ee6677", "#aa3377", "#777777"]
    for name, color in zip(picks, line_colors):
        entries = data["conditions"][name]["board"]["error by last-touch recency"]
        axes.plot(range(len(buckets)), [entries[b]["occupied error rate"] for b in buckets],
                  marker="o", color=color, label=name if name != picks[0] else "clean")
    axes.set_xticks(range(len(buckets)), buckets, fontsize=8)
    axes.set_xlabel("plies since the square was last touched")
    axes.set_ylabel("occupied error rate")
    axes.set_title("probe errors by last-touch recency", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
    axes.grid(True, alpha=0.3)

    figure.suptitle("Ablating the last-touch heads (99M model): the computation breaks, the board survives", y=1.03)
    figure.tight_layout()
    save(figure, "interpret-ablation.png")


def chart_rl():
    """The four RL runs: collapse, flattening, survival, and the expert-iteration
    damage — with the before/after bars of everything the runs touched."""
    def rl(name):
        return json.load(open(RESULTS / "rl" / f"{name}.json"))["iterations"]

    runs = [("big-g10M-rl-collapse", "v1: collapsed (repetition draws)", "#cc3311"),
            ("big-g10M-rl", "v2: flattened (entropy bonus 0.01)", "#ee7733"),
            ("big-g10M-rl3", "v3: tuned REINFORCE (survived)", "#009988"),
            ("big-g10M-exit", "v4: expert iteration (damaged)", "#33bbee")]

    figure, panels = plt.subplots(2, 2, figsize=(11, 6.4))

    # the draws during training: the v1 collapse
    axes = panels[0][0]
    for name, label, color in runs:
        line = rl(name)
        axes.plot([e["pl games"] / 1000 for e in line], [e["draws"] for e in line], color=color, label=label)
    axes.axhline(0.97, color="#cc3311", linestyle=":", linewidth=1)
    axes.text(1, 0.985, "the collapse: 97% draws", fontsize=7, color="#cc3311")
    axes.set_xlabel("self-play games (thousands)")
    axes.set_ylabel("drawn games")
    axes.set_title("draws during training", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7, ncol=2)
    axes.grid(True, alpha=0.3)

    # the policy entropy during training: the v2 flattening
    axes = panels[0][1]
    for name, label, color in runs:
        line = rl(name)
        axes.plot([e["pl games"] / 1000 for e in line], [e["entropy (bits)"] for e in line], color=color)
    axes.axhline(1.9, color="gray", linestyle=":", linewidth=1)
    axes.text(0.5, 4.45, "the flattening: entropy 1.9 → 4.4 bits", fontsize=7, color="#ee7733")
    axes.set_xlabel("self-play games (thousands)")
    axes.set_ylabel("policy entropy (bits)")
    axes.set_title("policy entropy during training", fontsize=10)
    axes.grid(True, alpha=0.3)

    # the bars: what each run did to the model
    axes = panels[1][0]
    labels = ["pretrained", "v2 flattened", "v3 tuned", "v4 expert it."]
    mates = [json.load(open(RESULTS / "interpret" / f"{n}-mates.json"))["restricted greedy"]["find rate"]
             for n in ("big-g10M", "big-g10M-rl", "big-g10M-rl3", "big-g10M-exit")]
    axes.bar(range(4), mates, color=["#4477aa", "#ee7733", "#009988", "#33bbee"])
    axes.axhline(0.040, color="gray", linestyle=":", linewidth=1, label="a random legal mover (0.040)")
    axes.axhline(0.489, color="#4477aa", linestyle=":", linewidth=1, label="the pretrained model (0.489)")
    axes.set_xticks(range(4), labels, fontsize=8)
    axes.set_ylabel("mate-in-1 find rate")
    axes.set_title("can it still find the mating move?", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7)
    axes.grid(True, alpha=0.3, axis="y")

    axes = panels[1][1]
    value_r2 = [json.load(open(RESULTS / "interpret" / f"{n}-value.json"))["r2"]["residual stream, linear"]
                for n in ("big-g10M", "big-g10M-rl", "big-g10M-rl3", "big-g10M-exit")]
    axes.bar(range(4), value_r2, color=["#4477aa", "#ee7733", "#009988", "#33bbee"])
    axes.set_xticks(range(4), labels, fontsize=8)
    axes.set_ylabel("value probe R² (residual, linear)")
    axes.set_title("who is winning, still readable?", fontsize=10)
    axes.grid(True, alpha=0.3, axis="y")

    figure.suptitle("Four attempts at RL on the 38M model: none installed the value function", y=0.99)
    figure.tight_layout()
    save(figure, "rl.png")


def chart_mates():
    """The mating move across models: the find rate, the mass on the mate, and
    the mate-in-2 path."""
    def mates(name):
        return json.load(open(RESULTS / "interpret" / f"{name}.json"))

    base = mates("base-mates") if (RESULTS / "interpret" / "base-mates.json").exists() else None
    figure, panels = plt.subplots(1, 2, figsize=(11, 3.6))

    # the find rate across models
    axes = panels[0]
    entries = [("base 0.8M", "base-mates"), ("big-g10M 38M", "big-g10M-mates"),
               ("w768l14-g10M 99M", "w768l14-g10M-mates"), ("RL v2", "big-g10M-rl-mates"),
               ("RL v3", "big-g10M-rl3-mates"), ("expert it.", "big-g10M-exit-mates")]
    labels, rates, masses = [], [], []
    for label, name in entries:
        path = RESULTS / "interpret" / f"{name}.json"
        if not path.exists():
            continue
        d = mates(name)
        labels.append(label)
        rates.append(d["restricted greedy"]["find rate"])
        masses.append(d["unique mates"]["mean mass on the mate"])
    axes.bar(range(len(labels)), rates, color=["#4477aa"] * 3 + ["#ee7733", "#009988", "#33bbee"])
    axes.axhline(0.040, color="gray", linestyle=":", linewidth=1, label="a random legal mover (0.040)")
    axes.set_xticks(range(len(labels)), labels, fontsize=8)
    axes.set_ylabel("mate-in-1 find rate")
    axes.set_title("the mating move, found (or not)", fontsize=10)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    axes.grid(True, alpha=0.3, axis="y")

    # the mass on the unique mate, and the mate-in-2 path of the 99M model
    axes = panels[1]
    axes.bar(range(len(labels)), masses, color=["#4477aa"] * 3 + ["#ee7733", "#009988", "#33bbee"])
    axes.set_xticks(range(len(labels)), labels, fontsize=8)
    axes.set_ylabel("probability mass on the unique mate")
    axes.set_title("the mass the model puts on the mating move", fontsize=10)
    axes.grid(True, alpha=0.3, axis="y")

    figure.suptitle("The mating move, from the transcripts of held-out games (n=1892)", y=1.02)
    figure.tight_layout()
    save(figure, "mates.png")


def chart_rl_value():
    """The value representation across the RL runs: the residual-stream value
    probe R2 at each layer-output site, before and after."""
    figure, (sweep_axes, mate_axes) = plt.subplots(1, 2, figsize=(11, 3.6))

    runs = [("big-g10M-value", "pretrained", "#4477aa"), ("big-g10M-rl-value", "v2 flattened", "#ee7733"),
            ("big-g10M-rl3-value", "v3 tuned", "#009988"), ("big-g10M-exit-value", "v4 expert it.", "#33bbee")]
    for name, label, color in runs:
        d = json.load(open(RESULTS / "interpret" / f"{name}.json"))
        sweep = d["residual site sweep"]
        sites = sorted(int(key) for key in sweep)
        sweep_axes.plot(sites, [sweep[str(site)] for site in sites],
                        "o-", color=color, label=f"{label} (best site {d['best site']})")
    sweep_axes.set_xlabel("layer-output site")
    sweep_axes.set_ylabel("value probe R² (linear)")
    sweep_axes.set_title("the value representation, site by site", fontsize=10)
    sweep_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    sweep_axes.grid(True, alpha=0.3)

    # the mating move by phase of the game, for the 99M model
    d = json.load(open(RESULTS / "interpret" / "w768l14-g10M-mates.json"))
    names = list(d["by ply"])
    values = [d["by ply"][n]["find rate"] for n in names]
    mate_axes.bar(range(len(names)), values, color="#4477aa")
    mate_axes.set_xticks(range(len(names)), names, fontsize=8)
    mate_axes.set_ylabel("mate-in-1 find rate")
    mate_axes.set_title("the 99M model: mates by phase of the game", fontsize=10)
    mate_axes.grid(True, alpha=0.3, axis="y")

    figure.suptitle("What RL touched: the value readout, and the mating move", y=1.02)
    figure.tight_layout()
    save(figure, "rl-value.png")


if __name__ == "__main__":
    chart_scaling()
    chart_compression()
    chart_progression()
    chart_ladder()
    chart_temperature()
    chart_search()
    chart_data_scaling()
    chart_scaling_curves()
    chart_w768_loss()
    chart_scaling_laws()
    chart_prediction()
    chart_w768_dashboard()
    chart_interpret_sweeps()
    chart_interpret_boards()
    chart_interpret_openings()
    chart_interpret_implicit()
    chart_interpret_mlp()
    chart_interpret_attention()
    chart_interpret_behavior()
    chart_interpret_transpositions()
    chart_interpret_emergence()
    chart_interpret_state()
    chart_interpret_value()
    chart_interpret_steering()
    chart_lr_sweep()
    chart_ablation()
    chart_rl()
    chart_mates()
    chart_rl_value()
    chart_calibration()
    chart_openings()








