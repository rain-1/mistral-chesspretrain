# Pretraining tiny language models on chess: training runs and held-out evaluation report

**Repository:** `mistral-chesspretrain` · **Compute:** goblin (NVIDIA RTX 4080, 16 GB) · **Data:** [dlouapre/smolchess](https://huggingface.co/datasets/dlouapre/smolchess)

Seven transformer language models — from 0.2M to 99M parameters — were
pretrained on Lichess games in UCI notation, scaled in both width (0.2M →
99M) and data (262k → 20M games), and studied from every angle this
repository could manage: a held-out evaluation suite with a Stockfish
skill-level ladder, sampled play, a model-guided search, scaling laws
(and their test), learning-rate sweeps under muP, a sixteen-study
interpretability program (complete reports in
[INTERPRETABILITY.md](INTERPRETABILITY.md)), and four attempts at
reinforcement learning — three of them cautionary tales, all of them
instructive (the complete report in [RL.md](RL.md)). This report describes the setup, the runs, and what they
show. All numbers come from the JSON results under `results/`, produced on
goblin.

**Contents** — §1 the setup · §2 the evaluation array · §3 scaling (the
width sweep, the data ceiling and breaking it, the 99M model, the learning
rate) · §4 sampled play · §5 the model-guided search · §6 interpretability
(the complete study reports) · §7 reinforcement learning (and the mating
move) · §8 reproducing everything · §9 limitations.

**Headline results**

| | small | base | w256l8 | big | w768l14 | big-g10M | w768l14-g10M | big-g20M |
|---|---|---|---|---|---|---|---|---|
| Parameters | 205,248 | 804,224 | 6,326,016 | 37,824,000 | 99,215,616 | 37,824,000 | **99,215,616** | 37,824,000 |
| Training games | 262,144 | 262,144 | 1,000,000 | 1,000,000 | 1,000,000 | 10,000,000 | **10,000,000** | 20,000,000 |
| Held-out loss | 1.736 | 1.461 | 1.034 | 0.936 | 0.927 | 0.824 | **0.811** | **0.806** |
| Legal moves (greedy) | 75.1% | 83.8% | 96.6% | 98.4% | 98.5% | 99.5% | **99.6%** | 99.6% |
| Score vs Stockfish level 0 / 1 / 2 | 0 / 0 / 0 | 0.5 / 1 / 0 | 4.5 / 3.5 / 3 | 13.5 / 9 / 6 | 12 / 9 / 5 | 42.5 / 23 / 21.5 | **47.5 / 33.5 / 22** | 48.5 / 31.5 / 21.5 |
| Compressed size of a held-out game | 351 bits | 296 bits | 210 bits | 191 bits | 189 bits | 169 bits | **166 bits** | 164 bits |
| Predicts the move in forced positions | 27% | 37% | 73% | 81% | 82% | 91% | **92%** | 93% |

Four findings stand out. First, **legality saturates early and strength grows
with scale**: every model produces well-formed UCI and (by 6M parameters)
96%+ legal moves, but only the models above ~6M parameters win games against a
Stockfish at its lowest levels. Second, **data is the lever**: at 1M games
the width sweep hit a data ceiling (38M → 99M parameters bought 0.009 nats);
at 10M games the same models improve by 0.112 and 0.116 nats respectively,
and the 99M model pulls ahead of the 38M one — capacity pays once the data
is abundant. Third, **the models carry a linear world model**: a single
linear map reads 95% of the board out of the residual stream, the attack
map, check, the castling rights and the en passant rule along with it —
and the representation is causally editable (steering: §6.13); one head
of 336, L7H6, carries the computation though not the information (its
ablation costs +0.34 loss while the board stays 94% readable, §6.14).
Fourth, **one learning rate fits all sizes**: under muP the default 0.0064
is the measured optimum for both the 6.3M and the 38M model, with the edge
of stability immediately above it (§3.4). Fifth,
**the data-scaling law extrapolates**: fitted to 1M/5M/10M games,
it predicted 0.810 for 20M; the run came in at 0.806 (§3.2). Sixth,
**the mating move is a lens**: from the transcripts of held-out games,
the models find mate-in-1 at 11% (0.8M) → 49% (38M) → 52% (99M) against
a 4% random mover, and stay on a mate-in-2 path at 55% vs 6% (§7.3) —
but RL can destroy the skill (§7). Seventh, **outcome-only RL at this
scale does not install a value function**: four attempts — collapse,
flattening, survival-without-gain, and an expert-iteration bootstrap
failure — leave the result and value probes at or below their pretrained
levels (§7).

---

## 1. Setup

### 1.1 Data and tokenizer

The dataset holds 66.4M rated Lichess games (September–August 2025; blitz,
rapid, classical; ≥10 plies; no underpromotions) in UCI notation, with three
splits: **train** (66.4M games), **validation** (50,000 games played after the
training games — the held-out set used everywhere in this report), and
**strong** (298,826 games where both players are rated 2200+).

The vocabulary has 67 tokens: the 64 squares numbered as in python-chess
(a1=0 … h8=63), plus start, end and padding. A move is two tokens — origin
square, destination square; the promotion letter is dropped (promotions are
always to a queen, castling is the king's move). Each game is padded or cut to
256 positions; a game is a row of 257 bytes, and the loss ignores padding.

### 1.2 Model and training recipe

A hand-written Llama-style transformer (RMSNorm, RoPE, SwiGLU, no biases), the
exact architecture of the smolchess blog series, so checkpoints are compatible
in both directions. All runs use the blog's base recipe: batch of 64 games,
learning rate 0.0064 with 100 warmup steps then a cosine to zero, AdamW
(β₁ 0.9, β₂ 0.95, weight decay 0.1 on the matrices only), gradient clipping at
1.0, bf16 autocast, `torch.compile`, seed 0. The width sweep runs use the μP
optimizer (`--mup`).

### 1.3 Runs

| Run | Width × layers | Params | Games | Wall time (RTX 4080) | Held-out loss |
|---|---|---|---|---|---|
| small | 64 × 4 | 205,248 | 262,144 | 18 s | 1.7359 |
| base | 128 × 4 | 804,224 | 262,144 | 28 s | 1.4612 |
| w256l8 | 256 × 8 | 6,326,016 | 1,000,000 | 6 min | 1.0339 |
| big | 512 × 12 | 37,824,000 | 1,000,000 | 21 min | 0.9361 |
| w768l14 | 768 × 14 | 99,215,616 | 1,000,000 | 49 min | 0.9273 |
| big-g5M | 512 × 12 | 37,824,000 | 5,000,000 | 1h45m | 0.8452 |
| big-g10M | 512 × 12 | 37,824,000 | 10,000,000 | 3h30m | 0.8245 |
| w768l14-g10M | 768 × 14 | 99,215,616 | 10,000,000 | 7h45m | **0.8110** |
| big-nomup | 512 × 12 | 37,824,000 | 1,000,000 | 24 min | 2.1489 (failed) |

**The μP lesson.** The first attempt at the big model — width 512 at the base
learning rate — plateaued at a held-out loss of 2.15, *worse than the 0.8M
model*: the learning rate that is optimal at width 128 is too large at width
512 under standard parametrization. Retrained with the blog's μP optimizer
(`--mup`, which scales the hidden and output learning rates by 128/width), the
same model reached 0.936: at the same step of the run the training loss was 1.30
with μP against 2.83 without. All width sweeps since then use `--mup`. The
failed run is kept at `checkpoints/big-nomup` for reference.

---

## 2. The evaluation array

Seven evaluations, run by `python -m chesspretrain.runner <checkpoint>`, each
saved as JSON and summarized below. Teacher-forced evals use 5,000 held-out
games (loss: all 50,000), duels play 100 games per opponent, compression codes
1,000 games. In the duels the model plays its most likely legal move (greedy),
unless stated otherwise; the Stockfish ladder of §2.4 explores both.

### 2.1 Pretraining loss (and the strong split)

| | small | base | w256l8 | big | w768l14 | big-g10M | w768l14-g10M |
|---|---|---|---|---|---|---|---|
| Loss, validation | 1.736 (ppl 5.67) | 1.461 (ppl 4.31) | 1.034 (ppl 2.81) | 0.936 (ppl 2.55) | 0.927 (ppl 2.53) |
| Loss, strong (both ≥2200) | 1.802 (ppl 6.06) | 1.516 (ppl 4.56) | 1.061 (ppl 2.89) | 0.956 (ppl 2.60) | 0.946 (ppl 2.58) |

Every model finds **strong players' games harder to predict** than the games of
all ratings (+0.02–0.07 loss). Stronger players presumably play more diverse,
less "dataset-typical" moves.

![Held-out loss against the width sweep.](figures/scaling.png)

### 2.2 Legal-move rate and move agreement (teacher-forced)

Before every move of the held-out games, the model predicts greedily: most
likely origin square, then most likely destination given that origin.

| | small | base | w256l8 | big | w768l14 | big-g10M | w768l14-g10M |
|---|---|---|---|---|---|---|---|
| Predicted move is legal | 75.1% | 83.8% | 96.6% | 98.4% | **98.5%** |
| Predicted move = move played | 20.9% | 25.8% | 38.0% | 42.2% | **42.5%** |

Legality is nearly saturated from 6M parameters on; agreement (a proxy for move
quality) keeps growing, slowly — and is the metric that still separates the top
two models.

### 2.3 Valid UCI notation (free play)

In free play against a random mover — no legality correction, the model's raw
greedy output — **every model produces 100% well-formed UCI moves** (a move is
two square tokens; emitting an end or padding token would break the notation,
and essentially never happens). The question then becomes legality:

| | small | base | w256l8 | big | w768l14 | big-g10M | w768l14-g10M |
|---|---|---|---|---|---|---|---|
| Free moves that are legal | 92.3% | 93.6% | 98.2% | **99.2%** | 98.7% |
| Games ended by an illegal move | 100/100 | 97/100 | 49/100 | 24/100 | 35/100 |
| Games ended by the rules of chess | 0 | 3 | 48 | 76 | 65 |

From 6M parameters on, the model finishes about half to three quarters of its
free-play games by the rules of chess — checkmates, stalemates, repetitions —
instead of stumbling into an illegal move. One curiosity: w256l8 "resigned"
three games by emitting the end token mid-game (big and w768l14 never do).

### 2.4 Duels: the opponent ladder and the Stockfish levels

100 games per opponent, alternating colors; the model plays its most likely
*legal* move (raw greedy legality tracked separately; a Stockfish judge
adjudicates games that reach the 127-ply limit). The ladder: a random mover, a
greedy mover (one-move lookahead: mate if available, else take the most
valuable piece), then Stockfish at skill levels 0, 1 and 2.

Score per 100 games, greedy play:

| Opponent | small | base | w256l8 | big | w768l14 |
|---|---|---|---|---|---|
| Random | 74.0 | 82.0 | 67.0 | 74.5 | 77.5 |
| Greedy | 0.5 | 15.5 | 60.5 | **76.0** | 75.5 |
| Stockfish level 0 | 0 | 0.5 | 4.5 | **13.5** | 12.0 |
| Stockfish level 1 | 0 | 1.0 | 3.5 | **9.0** | 9.0 |
| Stockfish level 2 | 0 | 0 | 3.0 | 6.0 | 5.0 |
| Raw legality in play | 72–75% | 80–83% | 93–97% | 96–99% | 96–99% |

Reading the ladder:

- **Strength is bimodal across scale.** Below ~1M parameters, models beat
  random play but are crushed by a one-move lookahead. At 6M parameters the
  model flips the greedy mover (60.5) and wins its first games against
  Stockfish (4.5 / 3.5 / 3); at 38M it takes 13.5 / 9 / 6 — with raw-legal
  rates above 96%, its losses to Stockfish are chess losses, not syntax
  failures.
- **The sweep models plateau against Stockfish** (w768l14 ≈ big at every
  level), consistent with the data ceiling of §2.1: more parameters without
  more games stop buying strength.
- The score **against the random mover dips for the stronger models** (82 at
  0.8M vs 67–77 for the 6M–99M models): greedy play repeats itself, and the
  stronger models steer into drawish repetitions (66 draws for w256l8) rather
  than converting their advantage — the move-level sampler of §4.2 converts
  at 91 with zero losses.

- Stockfish at its low levels draws its randomness from the clock, so its
  scores vary between runs (big scored 20.5 against level 0 in an earlier run,
  13.5 in the reported one); the ladder shape is stable.

![The opponent ladder across the sweep.](figures/ladder.png)

### 2.5 Compressive power

The model drives a 32-bit arithmetic coder over held-out games (teacher-forced
probabilities; one coded stream per game, round-trip verified):

| Bits per game (avg. 138.3 symbols) | Bits | Note |
|---|---|---|
| Model, small | 351 | ideal 347 |
| Model, base | 296 | ideal 292 |
| Model, w256l8 | 210 | ideal 206 |
| Model, big | 191 | ideal 187 |
| **Model, w768l14** | **189** | ideal 185; coder overhead ~2% |
| gzip of the token bytes | 736 | |
| Order-0 code (token frequencies) | 820 | |
| Uniform (log₂ 67 per token) | 839 | |
| gzip of the UCI text | 931 | |

![Compressive power against the baselines.](figures/compression.png)

The sweep compresses held-out chess games up to **4.9× better than gzip on the
same text** — and the compression curve has the same shape as the loss: it
drops steeply to 6M parameters (210 bits), then barely moves (191 → 189).

### 2.6 Certainty where forced, uncertainty where open

At every position of the held-out games, the model's predictive distribution
over the next token (the origin square) is compared with the position's number
of legal moves. A model that has learned the game should be sharp where the
position is forced and spread where it is open.

Branching buckets (big model):

| Legal moves in position | Positions | Entropy (bits) | Max probability | Mass on legal origins |
|---|---|---|---|---|
| 1 (forced) | 3,425 | 0.95 | 0.779 | 0.724 |
| 2–3 | 10,991 | 0.91 | 0.793 | 0.855 |
| 4–9 | 18,527 | 1.06 | 0.741 | 0.912 |
| 10–19 | 24,425 | 1.56 | 0.595 | 0.950 |
| 20–29 | 86,296 | 1.84 | 0.546 | 0.979 |
| 30–39 | 135,456 | 1.96 | 0.526 | 0.987 |
| 40+ | 63,075 | 2.01 | 0.515 | 0.989 |

Across the sweep:

| | small | base | w256l8 | big | w768l14 | big-g10M | w768l14-g10M |
|---|---|---|---|---|---|---|---|
| Spearman ρ (entropy ↔ branching) | 0.135 | 0.221 | 0.302 | 0.309 | 0.307 |
| Forced positions: entropy | 2.70 bits | 2.16 bits | 1.23 bits | 0.95 bits | **0.92 bits** |
| Forced positions: predicts the only legal move | 26.6% | 36.7% | 72.8% | 81.2% | **82.5%** |

The certainty–uncertainty structure exists already at 0.2M parameters but is
weak; it sharpens with scale and saturates around 38M–99M, like the loss. By
then the model is right on four forced moves out of five, with under one bit
of entropy, and its probability mass sits on the legal origins 99% of the time
in open positions.

![Entropy by number of legal moves.](figures/calibration.png)

### 2.7 Openings vs other sequences

Perplexity by phase of the held-out games (first 10 plies vs plies 20–40 vs the
last 10 plies before the end token):

| | small | base | w256l8 | big | w768l14 | big-g10M | w768l14-g10M |
|---|---|---|---|---|---|---|---|
| Openings (first 10 plies) | 2.44 | 2.32 | 2.20 | 2.18 | 2.18 |
| Middlegame (plies 20–40) | 5.68 | 4.22 | 2.81 | 2.57 | 2.54 |
| Last 10 plies | 8.13 | 5.69 | 3.11 | 2.68 | 2.65 |
| Whole games | 5.60 | 4.27 | 2.79 | 2.53 | 2.51 |

The hypothesis holds, and scaling tells the sharper story: **opening
perplexity is frozen across two orders of magnitude of model size (2.44 →
2.18) while middlegame perplexity collapses (5.68 → 2.54)**. Openings are a
small set of standard sequences that even a tiny model memorizes; the hard,
open-ended part of chess is the middlegame and the end, and that is where
parameters and data pay. Per-opening numbers agree (w768l14: Philidor 2.03,
Caro-Kann 2.01, Modern 2.37 on the first 10 plies) and are tabulated in
`results/*/openings.json`.

![Perplexity by phase of the game.](figures/openings.png)

### 2.8 What the model learns first

Legal-move rate and move agreement at every saved checkpoint of the base run
(`scripts/progression.py`, 2,000 held-out games):

| Step | 0 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|
| Legal | 0.003 | 0.061 | 0.133 | 0.246 | 0.459 | 0.558 | 0.634 | 0.721 | 0.785 | 0.836 |
| Agreement | 0.000 | 0.021 | 0.042 | 0.062 | 0.110 | 0.141 | 0.165 | 0.195 | 0.222 | 0.258 |

Legality is a property of the *positions*, and it is learned within the first
hundred steps; agreement with the moves actually played is a property of
*chess strength* and grows slowly for the whole run. The two metrics cleanly
separate "learned the rules" from "learned to play".

![What the model learns first.](figures/progression.png)

---

## 3. Scaling: the width sweep, the data ceiling, and breaking it

### 3.1 The width sweep

The five runs trace the loss against size (small and base see 262k games; the
three sweep models see 1M):

| Params (approx.) | 0.2M | 0.8M | 6.3M | 38M | 99M |
|---|---|---|---|---|---|
| Held-out loss | 1.736 | 1.461 | 1.034 | 0.936 | 0.927 |
| Δ from previous | — | −0.275 | −0.43 | −0.10 | −0.009 |

The first two decades of parameters pay handsomely; the last one barely does.
At 1M training games (1.5% of the dataset), a 99M-parameter model and a 38M one
are within 0.01 nats of each other — on validation loss, on compression (189
vs 191 bits), on the Stockfish ladder (12/9/5 vs 13.5/9/6), on calibration
(82.5% vs 81.2% on forced positions). **The models are data-limited, not
parameter-limited**: the next experiment is more games for the big
architectures, not more width. (The small/base pair, trained on 262k games,
cannot be compared to the sweep numerically — 4× less data — but the
legality/agreement/compression curves above are continuous across it.)

### 3.2 Breaking the ceiling: the data scaling

The 38M model was retrained on 5M and 10M games, the same recipe (μP, batch
64, cosine), 1h45m and 3h30m on the RTX 4080. Every metric improves,
monotonically, with no sign of saturation — and the validation–strong gap all
but disappears (strong players' games become as predictable as everyone's):

| big (38M) | 1M games | 5M games | 10M games | 20M games |
|---|---|---|---|---|
| Held-out loss (validation) | 0.936 | 0.845 | 0.824 | **0.806** |
| Held-out loss (strong ≥2200) | 0.956 | 0.853 | 0.829 | **0.806** |
| Train loss at the end | 0.936 | 0.849 | 0.830 | 0.814 |
| Move agreement | 42.2% | 46.5% | 47.6% | **48.5%** |
| Legal moves (greedy) | 98.4% | 99.4% | 99.5% | **99.6%** |
| vs greedy mover | 76.0 | 82.0 | 85.0 | **87.5** |
| vs Stockfish level 0 | 13.5 | 34.5 | 42.5 | **48.5** (45W 9D) |
| vs Stockfish level 1 / 2 | 9.0 / 6.0 | 16.0 / 17.5 | 23.0 / 21.5 | **31.5 / 21.5** |
| Search (depth 2) vs SF level 0 | 6.0 | 9.0 | 15.5 | **13.0** |
| Compression (bits/game) | 191 | 173 | 169 | **164** |
| Forced positions: predicts the move | 81.2% | 88.9% | 91.1% | **92.6%** |
| Openings ppl (first 10 plies / middlegame) | 2.18 / 2.57 | 2.16 / 2.35 | 2.16 / 2.30 | **2.15 / 2.28** |

![Data scaling of the 38M model (blue), with the 99M model at 1M and 10M games (red): loss, playing strength, compression.](figures/data-scaling.png)

Readings:

- **Data bought ten times what width bought.** The last 2.6× of parameters
  (38M→99M, at 1M games) improved the loss by 0.009; the last 10× of data (1M
  → 10M games, at 38M params) improved it by 0.112 — and is still descending.
  At this scale, games are the scarce resource, not parameters.
- **The strength ladder tracks the loss.** The Stockfish-level-0 score more
  than tripled (13.5 → 42.5), the greedy mover is now nearly always beaten
  (85/100 with one loss), and even the material-leaf search wins 15.5% against
  level 0 where it won 6% at 1M games — better priors make the same search
  better.
- **No overfitting yet**: train and validation losses are within 0.005 at
  10M games, and 15% of the dataset has been consumed. The strong-split gap
  fell from 0.019 to 0.004 nats: with five times more data, the games of
  strong players stop being a special case.
- **The law held its test.** The power law fitted to the three first points,
  L(D) = 0.778 + 0.158·D^−0.53, predicted 0.810 for 20M games — twice
  beyond the last fitted point. The run measured **0.8058**: the
  extrapolation was right to within 0.004 nats, the same margin by which
  the 99M model beat its own prediction (0.816 predicted, 0.811 measured).
  Two for two, the fitted laws in this repository extrapolate honestly —
  the 66.4M-game dataset extrapolates to 0.795 for the 38M model, worth
  ~3.5h more on the GPU if we ever want it. And the gain is not cosmetic:
  the 20M model scores 48.5 against Stockfish level 0 (the 10M model:
  42.5) and 31.5 against level 1 (23.0).

### 3.3 The 99M model pays its keep once the data is abundant

The 99M model, retrained on the same 10M games, ended at a held-out loss of
**0.8110** — against the 38M model's 0.8245. The capacity advantage over the
38M model, −0.009 at 1M games, grew to **−0.0135 at 10M games**: once the data
ceiling broke, the parameters started earning again.

| | big-g10M (38M) | w768l14-g10M (99M) |
|---|---|---|
| Held-out loss (validation / strong) | 0.8245 / 0.8286 | **0.8110 / 0.8121** |
| Move agreement | 47.6% | **48.3%** |
| vs Stockfish level 0 | 42.5 (36W) | **47.5 (41W)** |
| vs Stockfish level 1 / 2 | 23.0 / 21.5 | **33.5 / 22.0** |
| Search (depth 2) vs SF level 0 | 15.5 | **18.0** |
| Compression (bits/game) | 169 | **166** |
| Forced positions: predicts the move | 91.1% | **91.8%** |
| Openings ppl (first 10 plies / middlegame) | 2.16 / 2.30 | **2.15 / 2.27** |

The prediction that was made for this run — the fitted law of the 38M model,
shifted by the width advantage measured at 1M games — called **0.816**; the
run measured **0.811**, and its training curve tracked the dashed prediction
line within a few thousandths for the whole run. The width advantage is
itself growing with data, so the 99M model is still on the productive side of
both curves. The extrapolations now read: the whole 66M-game dataset should
take the 38M model to ≈ 0.795 and the 99M model lower still — the next rung
is more games, not more parameters.

**The fitted law.** The three data points of the 38M model fit a clean power
law, L(D) = c + a·D^−b with D the training games in millions:

    L(D) = 0.778 + 0.158 · D^(−0.53)

It passes through all three measured points, and extrapolates to 0.810 at
20M games and 0.795 at the whole 66M-game dataset — the curve is far from
flat. The prediction for the 99M run was this law shifted by the width
advantage measured at 1M games (0.9273 against 0.9361, −0.009): a final
held-out loss of ≈ 0.816 — the measured 0.811 beat it, because the width
advantage grows with data. The loss curves of every run, that prediction,
and the measured curve of the 99M run:

![The loss curves of the runs, the prediction that was made for the 99M run, and its measured curve — linear and log-log.](figures/scaling-curves.png)

The fitted law of the 38M model, the same-shape law of the 99M one anchored
at its 10M-game point, and both extrapolated to the whole dataset:

![The data-scaling laws of the two big models, extrapolated to 66M games.](figures/scaling-laws.png)

The full training run of the 99M model against that prediction, day of the
launch:

![The 99M run's measured curve against the prediction made for it.](figures/prediction.png)

And its full training curve, with the held-out results at the end:

![The full training run of the 99M model.](figures/w768-g10M-loss.png)

The whole battery of the 99M model's evaluations, one panel each:

![The battery of the latest model's performance: the opponent ladder, the search, compression, calibration, openings, free play, per-ply loss, and its headline numbers.](figures/w768-g10M-dashboard.png)

### 3.4 The learning rate: the default sits at the optimum

Every run of this report uses the same peak learning rate, 0.0064, tuned
once on the 0.8M base model and carried to every width by the muP
parameterization. A sweep of the medium model (w256l8, 6.3M parameters,
1M games, the configuration of §3.1) at seven muP-scaled rates — powers of
two from 0.0016 to 0.1024 — validates the choice:

| peak LR | 0.0016 | 0.0032 | 0.0064 | 0.0128 | 0.0256 | 0.0512 | 0.1024 |
|---|---|---|---|---|---|---|---|
| held-out loss | 1.105 | 1.067 | **1.034** | 1.268 | 2.084 | 2.664 | 3.207 |

Three observations. The default lands **exactly at the optimum** — the
rate tuned on a 0.8M model is the best rate for a 6.3M model, which is
muP doing its job. The valley is sharply asymmetric: halving the rate
costs 0.03 nats, doubling it costs 0.23, and the edge of stability sits
immediately to the right of the default — lucky, since the whole width
sweep of §3.1 ran one step below the cliff. And no rate outright
diverges: even at 16× the optimum the run recovers (under the cosine
schedule) to 3.21, worse than the 0.2M small model but still a model.

The same grid, one size up — the 38M model (big, 512×12, 1M games):

| peak LR | 0.0016 | 0.0032 | 0.0064 | 0.0128 | 0.0256 | 0.0512 | 0.1024 |
|---|---|---|---|---|---|---|---|
| big (38M) held-out loss | 0.961 | 0.947 | **0.937** | 1.107 | 1.978 | 2.780 | 3.034 |

The optimum stays **exactly at 0.0064** — muP's central promise, holding
the best rate in place from the 0.8M model it was tuned on to the 6.3M
and the 38M model. The shape holds too: the same sharp right edge (one
doubling costs +0.17 nats), the same gentle left slope (one halving,
+0.025), and again no outright divergence — the tail lands at 3.03,
marginally better than the medium model's 3.21 at the same rate: the
bigger model takes the moderate overdoses a little better (1.98 vs
2.08 at 4×) and the extreme ones about the same. Every run of this
report, in other words, trained at the rate a 0.8M-model sweep would
have picked.

![The learning rate sweep, medium and big.](figures/lr-sweep.png)

## 4. Sampling from the policy: enumerate the legal moves, renormalize — and the samples play at strength

The duel eval first played the model's most likely legal move (greedy), then
sampled by drawing the origin square from the model's distribution over the
origins that have a legal move, then the destination given that origin
(results tagged `t<temperature>`). That first temperature sweep showed
strength vanishing at the first sampling step (§4.1) — but it sampled the
*decomposition* of a move, not the moves themselves: origins are weighted per
origin, not per move, so an origin with a single legal destination carries far
more mass than the move-level distribution gives it, and the sampler constantly
drew from the strange tail of the policy.

Enumerating the legal moves and restricting the sampler to them — the model's
joint probability P(origin) × P(destination | origin), renormalized over the
legal moves (`search.sample_legal_move`, results tagged `t<temperature>j`) —
changes the picture completely.

### 4.1 The two-step sampler (origin, then destination) — big (38M), per 100 games

| Opponent | Greedy | T=0.3 | T=0.5 | T=0.7 | T=1.0 |
|---|---|---|---|---|---|
| Random | 74.5 (49W 51D 0L) | **90.5** (87W) | 88.5 (84W) | 88.5 (85W) | 88.0 (86W) |
| Greedy mover | **76.0** | 6.5 | 2.5 | 3.0 | 2.5 |
| Stockfish level 0 | **13.5** | 0 | 0 | 0.5 | 0 |
| Stockfish level 1 | **9.0** | 0 | 0 | 0 | 0 |
| Stockfish level 2 | **6.0** | 0 | 0 | 0 | 0 |

(w768l14: greedy 77.5 / 75.5 / 12 / 9 / 5, at T=0.3–0.7: 90.5–91 against
random, 3.0–3.5 against the greedy mover, 0 at every Stockfish level.)

### 4.2 The move-level sampler — the same model, the same opponents

| Opponent | Greedy | T=0.5, joint | T=1.0, joint |
|---|---|---|---|
| Random | 74.5 (49W 51D 0L) | **91.0** (82W 18D 0L) | 90.5 (81W 19D 0L) |
| Greedy mover | 76.0 (58W 36D 6L) | **78.5** (65W 27D 8L) | 62.5 (52W 21D 27L) |
| Stockfish level 0 | 13.5 | 12.0 (11W) | 0 |
| Stockfish level 1 | 9.0 | 7.0 | 0 |
| Stockfish level 2 | 6.0 | 5.5 | 0 |

![Strength against the temperature: the two-step sampler on the left, the move-level sampler on the right.](figures/temperature.png)

The conclusions of the first sweep, revised:

- **The move-level sampler plays at full strength at moderate temperature.**
  At T = 0.5 the model matches its greedy policy against the greedy mover
  (78.5 against 76.0) and against Stockfish (12.0 / 7.0 / 5.5 against 13.5 /
  9.0 / 6.0), while converting against the random mover better than greedy
  play ever does (91.0, with zero losses — sampling breaks the repetition
  loops that mode selection steers into: 46 repetition draws for greedy,
  none here). At T = 1.0 the degradation is graceful (62.5 against the greedy
  mover) instead of total (2.5).
- **The earlier collapse was a sampler artifact, not a policy property.** The
  two-step sampler inflates the mass of rarely-playable origins and so draws
  strange moves; the move-level distribution is sharp but meaningful. The
  policy is not a pure spike: it knows a good move *and* a few decent ones —
  it just puts very little weight on the rest, which still costs the full
  temperature range against Stockfish (0 at T = 1.0).
- **The practical recipe:** for pure strength, the greedy policy; for
  converting, or for varied moves, move-level sampling at T ≈ 0.5 — it is the
  same strength, and it finishes games.

## 5. A search the model prunes: alpha-beta over the policy

If the policy knows which moves are worth playing, it should also know which
moves are worth *searching*. The search eval (`search` in the runner) plays a
negamax with alpha-beta where the model does the pruning and the ordering: at
each node only the top-8 most likely legal moves (by the model's joint
move-level probabilities) are searched, best-first — best-first ordering is
what makes alpha-beta effective — and the leaves are scored by material, a
static evaluator that knows nothing but piece values.

Big (38M), depth 2 (50 games per opponent) and depth 3 (16 games per opponent,
a spot check — the search costs ~4 s per game at depth 2, ~25 s at depth 3):

| Opponent | Policy (greedy) | Search, depth 2 | Search, depth 3 |
|---|---|---|---|
| Greedy mover | 76.0% | **98.0%** (49/50, 0 losses) | **100%** (16/16) |
| Stockfish level 0 | 13.5% | 6.0% | 6.3% (1/16) |
| Stockfish level 1 | 9.0% | 4.0% | 6.3% (1/16) |
| Stockfish level 2 | 6.0% | 6.0% | 6.3% (1/16) |
| Mean game length vs greedy | 74 plies | 50 plies | 42 plies |

![The policy against the alpha-beta search that the model prunes.](figures/search.png)

- **The search crushes the materialist.** The greedy mover is a one-ply
  material evaluator; a depth-2 search of material leaves, pruned and ordered
  by the model, sees the reply and beats it 98–100%, winning in half the
  plies. The model's pruning is good enough that a search over 8 moves per
  node finds everything the tactic needs — including mates that the greedy
  policy often misses.
- **But the search loses to Stockfish where the policy did not.** The
  material-only leaf knows nothing of king safety, pawn structure or piece
  activity — the positional knowledge that lives in the policy (it was
  trained on 1M human games) is thrown away at the leaf, and Stockfish
  exploits it. The raw policy scores 13.5% against level 0; the search, 6%.
  The model is a better *evaluator* than material, but a worse one than
  Stockfish: the natural next step is a leaf that combines both — material
  plus the policy's own view of the position — or a deeper search with a
  model-based value function.
- The depth-3 spot check changed little (the top-8 pruning limits what
  deeper search can find); the leaf, not the depth, is the bottleneck.

---

## 6. Interpretability: what the model knows

The model was trained on nothing but next-move prediction — yet to predict a
move it must implicitly track the game. We ask what a set of *linear probes*
can read out of its residual stream: a linear probe is the weakest possible
reader, a single linear map from the activations to a label, so whatever it
extracts, the model must have linearly represented.

The protocol, for rigor: the probes are trained and tested on held-out
validation games only (never trained on); the probe train/test split is by
game, so no game contributes to both; every number comes with its chance (a
constant predictor scores a balanced accuracy of exactly 1/C); the residual
stream is probed at every site — the embedding output and each of the 14
layer outputs — with the sweep reported in full; the best site is chosen on
an inner split, never the test games; every headline is the mean over three
seeds with a shuffled-label control that must score at its chance (it
does, everywhere: 0.334 for a three-way task, 0.671 against the 0.677
majority for the board).

**The board.** One probe, 64 per-square softmaxes over the 13 possible
occupants, reads the whole board out of a single activation vector: 95.2% of
squares (90.8% of the *occupied* ones) against a 67.7% majority baseline.
The board is not given to the model — it is assembled: the site sweep climbs
monotonically from 0.69 at the embedding (no context, barely above majority)
to 0.95 at layer 13. Attention progressively assembles the board state, and
plateaus at the top layers. The wrong squares are the interesting ones: a
castled rook's implicit arrival (h8-f8 predicted empty), a quiet pawn move
one rank off (a7 pawn read on a6). Scale sharpens the representation — and
teaches the rules (see §6.4):

| board probe | base 0.8M | big 38M | w768 99M |
|---|---|---|---|
| mean square accuracy | 0.808 | 0.935 | 0.952 |
| occupied-square accuracy | 0.606 | 0.879 | 0.908 |

**The result.** A three-way probe (win/loss/draw, from the point of view of
whoever is to move) reads the eventual result at 0.425 balanced accuracy
against a 0.333 chance — above chance but modest, and read almost entirely
from the deepest layers. The interesting number is the split by phase:
0.346 in the opening, 0.392 in the middlegame, 0.486 late in the game. The
model's sense of who is winning is real and it grows as the game decides
itself. (The MLP probe below confirms this is a genuine limit of the model,
not of the linear readout.)

**The material.** A linear ridge on the material balance reads only
R² = 0.22 — the balance of gained and lost pieces is barely linearly
decodable, even though the board itself is 95% decodable. The two-layer MLP
probe tells why: R² jumps to 0.83. The model tracks material well, but in
a nonlinear form — the count is there, the linear direction is not. Per
piece-type counts average R² = 0.69; the binary "is the side to move
ahead" reads at 0.71 against a 0.5 chance.

**The openings.** A 100-way probe on the ECO code of the game, trained fresh
at every ply, answers when the opening ends. At ply 2 the code is already
0.24 readable (the first move splits e4/d4/c4/Nf3 families); the curve
peaks at ply 8 with 0.83 (chance 0.01), and halves by ply ~14. The opening,
as a linearly readable region of the residual stream, lasts about 8-20
plies — after that the position is a middlegame the model encodes
differently. (The full curve and every number of §6, with controls, are in
[INTERPRETABILITY.md](INTERPRETABILITY.md).)

![The site sweep of every case study on the 99M model.](figures/interpret-sweeps.png)

![The board state, read out of the residual stream for three held-out games.](figures/interpret-boards.png)

![When the opening ends: the ECO probe against the ply, across model sizes.](figures/interpret-openings.png)

### 6.4 The implicit moves: castling and en passant

Two moves change the board without any token saying so: the castled rook
(h1-f1 is implied by the king's e1g1) and the en passant captive (its square
never appears in the tokens). We sampled positions after each and measured
the board probe's error on exactly those squares, against two controls: the
same squares in positions where the move never happened, and all other
squares of the very same positions.

On the 99M model, castling barely registers: the rook's origin square errs
6.7% after the castling against 5.8% for never-castled rooks, the implicit
destination 10.7% against a 6.2% floor — a real cost, but small. The
"forgot the rook" rate (rook read as still on its origin after castling) is
2.7%. En passant is the striking one: **zero errors** — out of 315 en
passant positions, the captured pawn's square is read correctly every single
time, right after the capture, when no token has ever named that square.
The model has perfectly learned the rule. The scaling tells the story: the
0.8M model still sees the captured pawn 42% of the time (it has not learned
the rule at all), the 38M model errs on 1%, the 99M model never.

### 6.5 The last touch: how the board is tracked

A square's occupant is determined by its last touch. Bucketing the error on
every square by the recency of that touch gives the model's tracking clock —
and it is *not* a forgetting curve: errors peak on squares touched 0-2
plies ago (9.5%) and fall steadily with distance (4% beyond 40 plies, 2.1%
for never-touched squares). The model tracks distant state fine; it errs on
the hot squares, the busy central ones where anything can stand — the
hardest squares are hard because the position is hard, not because it is
far away.

### 6.6 The MLP probe: what is linear and what is not

A two-layer MLP probe, same games, same sites, against the linear one:

| | linear | two-layer MLP |
|---|---|---|
| board (occupied accuracy, 99M) | 0.888 | 0.817 |
| material r2 (99M) | 0.210 | 0.831 |
| result (balanced accuracy, 99M) | 0.434 | 0.424 |

The board is genuinely linearly stored (the MLP does worse — the linear
readout is the right one); the material is genuinely nonlinear (a 4× richer
readout); and the result barely improves at all — the model's weak sense of
the game's winner is a fact about the model, not about our probes.

### 6.7 Where the heads look

Our tokens *are* squares, so a previous token equal to the current one is
exactly a previous move that touched that square — and the most recent such
token is the last touch, the event that determines the occupant. Measuring
each head's attention mass on the last touch of the query square (against
the mass on the immediately preceding token, its recency baseline) finds
genuine square-tracking heads: layer 7 head 6 puts 5.6% of its mass on the
last touch of the destination square — 11× its recency baseline — and a
handful of others (layer 4 head 17: 3.5%) do the same for origins. The
distance profile of each layer peaks 1-2 tokens back but keeps a long tail:
the mean attended distance is 12-16 tokens, so the heads do look deep into
the game, which the recency result above says they can afford.

![The implicit moves and the last-touch recency.](figures/interpret-implicit.png)

![The linear probe against the two-layer MLP.](figures/interpret-mlp.png)

![The attention: same-square tracking heads and the distance profile.](figures/interpret-attention.png)

### 6.8 Do misread boards cause illegal moves?

The model's *raw* greedy move (the most likely origin token, then the most
likely destination given it, with no legality restriction) is examined at
20,000 held-out positions, with the board probe's read of the origin and
destination squares recorded alongside. The raw origin is a square holding
a movable piece of the side to move **99.90%** of the time — the model
essentially always points at a real piece. Its errors are in the
destination: given a legal origin, the raw destination is legal only **65.2%**
of the time. The legal-move restriction of §4 (renormalizing over the legal
moves) is what makes play 99.6% legal, and it does nearly all of its work
at the destination step.

Does a misread board cause the illegal moves? The destination square is
misread at 7.0% when the raw destination is legal and 3.2% when it is not —
misreadings do *not* explain illegal destinations. The model knows where
the pieces stand; when it errs, it errs in wanting to move a real piece to
a square that piece cannot reach. The raw origin is illegal too rarely
(4 of 4,000 test positions, misread 2 of those 4) to settle the origin
side of the question, but the picture is consistent: the board state is
not the bottleneck of legality — the move geometry is.

![The raw move against the board probe.](figures/interpret-behavior.png)

### 6.9 Position, not path

Two different move orders can reach the same position — a transposition.
A state-tracking model holds the same representation for both; a
path-tracking one remembers its history. We hash every ply of 30,000
held-out games (1.79M positions), find 4,000 transposition pairs — the
same position, reached by different moves, at the same ply — and compare
their residual streams against 4,000 controls: different positions from
different games at the same ply.

The model is a state tracker. The cosine similarity of a transposition
pair climbs monotonically through the depth, 0.63 at the embedding to
**0.97 at the last layer**, while controls never exceed 0.37 and *fall*
after layer 8: the model writes the position and discards the path.
Behaviorally the transposition barely matters: the KL divergence between
the two next-move distributions is **0.05 nats** (median 0.02) against
8.7 for controls, and the greedy move agrees in 86% of pairs against 3%
of controls. The board probe reads identical boards from both members in
75% of the test pairs — the residual differences that remain carry
neither the position nor, apparently, the moves.

![Transpositions: the residual stream converges on the position.](figures/interpret-transpositions.png)

### 6.10 When the world model appears

The same probe battery, run on every checkpoint of the 99M run, on fixed
positions (12,000 uniform, 383 en passant, held-out):

- **The board forms early.** At random initialization the probe already
  reads 0.814 — not tracking, a prior: the probe learns the ply-conditional
  *typical* board (at ply 10 the pieces mostly stand at home). Real
  tracking lifts it to 0.893 by step 1,024 (65k games) and 0.918 by step
  8,192 (0.5M games); the remaining 95% of training adds just 1.6 points.
  The linear board representation is essentially a feature of the first
  million games.
- **The material turns nonlinear.** Its linear R² *rises and then falls*:
  0.03 at initialization, 0.30 at step 4,096, 0.13 late in training. As
  the model trains, the material balance becomes *less* linearly readable —
  consistent with §6.6: the count is stored, but in an increasingly
  abstract, nonlinear form.
- **The en passant rule is a phase transition.** At initialization the
  prior reads the captured pawn's square as empty (5% ghosts). By step
  1,024 the model has learned pawn structure — and the ghost rate jumps to
  40%, peaking at 56%: it now *expects* the pawn the rule removes. Then
  the rule arrives: 33% at step 16,384, 8.6% at step 32,768 (2.1M games),
  0.5% at step 131,072, and zero at the end. The model first learns where
  pawns live, then unlearns the one case where the tokens disagree with
  the board.

![The world model over training.](figures/interpret-emergence.png)

### 6.11 The rest of the state: threats, check, rights, and mobility

Occupancy is not the whole of a chess position. This study probes the rest,
on 30,000 held-out positions, same protocol:

- **The attack map** — for every square, one of four classes: unattacked,
  attacked by white, by black, or by both. A threat is a *relational* fact,
  a function of the pieces and the geometry between them, so its
  readability measures how much the model has computed beyond piece
  locations. The answer: 0.806 mean accuracy against a 0.598 majority
  baseline (0.848 on occupied squares). Threats are linearly readable —
  at site 12, a layer shallower than occupancy peaks at.
- **Check** — the side to move is in check in 7.1% of positions, and the
  probe reads it at **0.984** balanced accuracy. Nearly perfect.
- **The castling rights** — all four read at ~0.97. The rights state, which
  changes only through moves that the tokens never mark, is tracked.
- **An en passant capture being legal** — unreadable at chance, but the
  class is 0.12% of positions: a dozen positives in the test games, so the
  probe is underpowered rather than refuted.
- **Mobility** — the number of legal moves, from five to eighty: R² =
  **0.85**, MAE 3.3 moves against a mean-predictor's 8.7. The model tracks
  a deep aggregate of the whole attack map.

![Threats, check, castling rights, mobility.](figures/interpret-state.png)

### 6.12 The value probe: who is winning, positionally

The result probe (§6) reads the *outcome* of the game — a noisy coin, half
decided after the probed position. The sharper question has a ground
truth: Stockfish's evaluation of the position itself. 10,000 held-out
positions evaluated at depth 12, probed from the side to move's
perspective, with the material balance (from the same perspective) as the
baseline:

| probe | linear | two-layer MLP |
|---|---|---|
| the material balance | 0.537 | 0.553 |
| the residual stream | **0.605** | **0.622** |
| the residual + the material | **0.651** | — |

The residual stream reads the evaluation *better than the material balance
does*, and the two are complementary. The model encodes positional facts —
structure, threats, king safety — beyond the count of wood. But the
ceiling is instructive: 0.62 is far from 1, so what is there is a slice of
positional understanding, not an evaluation function — consistent with the
weak outcome probe of §6 and with what RL should eventually install.

![The value probe.](figures/interpret-value.png)

### 6.13 Steering: moving a piece in the model's mind

Reading is correlation; the probe's directions claim to *be* the board.
The test is to write with them. A piece's direction (the probe's weight
row for that square and occupant) is added to the residual stream of a
held-out position, scaled by the activation's own norm, and the model is
asked what it wants to move. The measure is the raw origin logprob of the
edited square against its *peer* squares — the other empty (or other
own-piece) squares under the same edit — because any large perturbation
flattens the peaked move distribution and lifts low-probability squares;
only the contrast isolates the piece.

- **The ghost**: a knight or queen written to an empty square. The probe
  reads it back essentially perfectly (0.99-1.00), and the model's desire
  to move from that square rises above the flattening floor: +0.90 vs
  +0.15 nats at a quarter of the residual norm, growing to the raw argmax
  *becoming* the ghost's square in 19% of positions at strength 2. A
  random direction of the same norm moves nothing (the control shows no
  edited-vs-peer separation), and writing a *different* piece's direction
  makes the model consider that square too — the edit follows the
  direction, not the square's history.
- **The blinding**: the direction of a piece that really stands on the
  square is subtracted. The probe reads the square as empty (0.89), the
  model's desire to move that piece *falls* (−1.06 nats) while its peer
  squares rise with the flattening (+1.15) — a clean double dissociation —
  and when the model was about to move that piece, in 9% of positions it
  now moves something else.

The linear board representation is causally load-bearing: the model moves
the pieces it is made to see, and stops moving the ones it is made to
forget.

![Steering: writing and blinding.](figures/interpret-steering.png)

### 6.14 Ablation: the head that carries the computation

Steering edits the *representation*; ablation tests the *mechanism*. The
attention study (§6.7) found the square-tracking heads — L7H6 and L4H17,
which look at the last touch of the queried square an order of magnitude
above their recency baselines. Zeroing a head's attention output is an
exact surgery (the attention output is a bias-free linear map of the
concatenated heads), so on the same 20,000 held-out games:

| condition | held-out loss | Δ loss | board probe | dest. legality of the raw move |
|---|---|---|---|---|
| clean | 0.8105 | — | 94.3% | 65.2% |
| **L7H6 zeroed** | 1.1503 | **+0.340** | 94.1% | 59.1% |
| L4H17 zeroed | 0.8656 | +0.055 | 94.1% | 63.7% |
| both zeroed | 1.2156 | +0.405 | 93.9% | 58.3% |
| same-layer controls (L4H1, L7H18) | 0.8235 | +0.013 | 94.3% | 64.6% |
| random pair | 0.8219 | +0.011 | 94.2% | 64.9% |

The dissociation is the finding: one head out of 336 costs +0.34 loss —
the model falls back to roughly its 1M-game self — 30× what removing
*any* head from the same layers costs. Yet the board probe, retrained on
the ablated activations, still reads 94.1%, and the clean probe applied
to them 93.6%: the board information is still in the residual stream.
The representation is redundant across the plateau of tracking heads; the
computation is not — the specific pathway the model built to *use* the
board runs through L7H6. Its extra probe errors land on the just-touched
squares (13.5% → 16.0% occupied error at 1-2 plies since the touch, the
old squares unchanged): an event reader, not a memory store.

![Ablating the last-touch heads.](figures/interpret-ablation.png)

## 7. Reinforcement learning: four attempts, and the mating move

*(The complete standalone report of the RL program — every run's
dynamics, the mechanism of each failure, and the mating-move study — is
in [RL.md](RL.md). This section is the summary.)*

The interpretability program left a precise gap: the model knows the
board (95%), the rules (en passant, zero errors), and a *little* about
who is winning (result probe 0.42; value probe R² 0.60, its linear
ceiling) — but it was never rewarded for anything. The natural hypothesis:
fine-tune it by self-play and the value function, faint under imitation,
should snap into place. We ran four attempts at it on the 38M model
(big-g10M), each with the same eval battery, fresh probes, value probes
and mate study as the pretraining runs, so every claim below is a
before/after measurement on held-out games.

The four runs, all starting from the same checkpoint (val loss 0.824,
42.5 vs SF-l0, result probe 0.417, value R² 0.598, mate-in-1 find 0.489):

| run | what it was | val loss | vs SF-l0 | mate-in-1 | result probe | value R² |
|---|---|---|---|---|---|---|
| pretrained | the starting point | 0.824 | 42.5 | 0.489 | 0.417 | 0.598 |
| v1 | REINFORCE, outcome ±1, from the initial position | *collapsed* | — | — | — | — |
| v2 | + entropy bonus 0.01, opening pool | **3.82** | **0.0** | 0.029 | 0.377 | 0.147 |
| v3 | lr 3e-5, entropy 0.001 (tuned) | 0.882 | 30.5 | 0.446 | 0.413 | 0.585 |
| v4 | expert iteration (search distillation) | 2.73 | 0.5 | 0.211 | 0.386 | 0.281 |

![The four RL runs: draws and entropy during training, and what each run did to the model.](figures/rl.png)

### 7.1 The collapse (v1) and the flattening (v2)

Plain REINFORCE — every ply of a self-play game weighted by the final
outcome minus a baseline — collapsed within 100 iterations of 64 games:
white wins fell 0.30 → 0.03, draws rose to 0.97, and the terminations were
repetition draws. The mechanism is structural: the model plays both
sides, so a sharpening policy walks its own lines into a self-consistent
loop, the all-zero rewards stop the gradient, and there is no third party
to break the symmetry. (AlphaGo met the same failure and solved it with
an opponent pool; AlphaZero's inputs literally include the repetition
count — our model must infer the rule from its own transcript.)

v2 added an opening pool (every game starts from a random real-game
prefix) and an entropy bonus of 0.01. The collapse is gone — but the
entropy bonus overpowered the policy gradient (mean entropy rose 1.9 →
4.4 bits while the REINFORCE loss sat near 0.01), and the flattened model
is destroyed by any measure: held-out loss 3.82 (perplexity 45), 0.0
against every Stockfish level, mate-in-1 find 2.9% — *below the random
mover's 4%*. An entropy bonus is a blunt instrument: at one-hundredth of
the loss it still razed the pretrained policy.

### 7.2 The survival (v3) — and what it teaches

v3 (lr 3e-5, entropy 0.001, a 20k-opening pool) is the honest tuned
REINFORCE run, and it *survives*: mate finding 0.446 (pretrained 0.489),
result probe 0.413 (0.417), value probe R² 0.585 (0.598), the world model
intact (board probe 0.935). But it installs nothing: the in-run value head
never rose above R² ≈ 0, and play is slightly weaker (30.5 vs 42.5
against SF-l0; the held-out loss pays 0.06 nats of forgetting). The
diagnosis is the reward itself: at temperature sampling, 80% of self-play
games end at the ply cap as draws, so the value head regresses mostly
toward zero, and the ~70-ply credit assignment of outcome-only
REINFORCE is noise at 19k games of data. **At this scale, outcome-only
RL preserves what imitation built — it does not add to it.**

### 7.3 Expert iteration (v4): the bootstrap problem

The AlphaZero pivot replaces the policy gradient with distillation: a
shallow *expert* — the policy prunes and orders (top-8 of its
renormalized move distribution), the leaves scored by material plus a
jointly-trained value head, exact mates at the horizon, a PUCT-style
prior — plays the games, and the model is trained supervised on the
expert's moves. No advantage, no entropy, nothing to collapse.

It failed for a diagnosable reason: the value head starts at zero
("always draw"), so the expert at iteration 0 is a *material-greedy*
player — strictly weaker than the pretrained policy it is supposed to
teach. The search overrode the policy's own choice on 66% of moves, and
9,600 distilled games of material-chess pulled the model away from human
play: val loss 2.73, 0.5 vs SF-l0, value R² 0.281. Expert iteration
compounds only when the expert beats the apprentice; ours did not at
bootstrap. The fix is known and cheap: the pretrained trunk already
supports a linear value read at R² 0.598 — fit the head *offline* on
Stockfish evaluations first, and the expert becomes policy + a real
value function from iteration 0. That run (v5) is the natural next step.

### 7.4 The mating move: a lens on all of it

Puzzles need no setup in this repository: every decisive game passes
through mate-in-1 and mate-in-2 positions *inside the held-out games,
transcripts attached* — the model's only interface. `scripts/mates.py`
scans them (mate-in-1 detection is exact, by python-chess), hands the
model the prefix, and asks for the mating move. Find rates, against a
random legal mover at 4.0%:

| model | mate-in-1 find | mass on the unique mate | mate-in-2 path |
|---|---|---|---|
| base (0.8M) | 11.0% | 0.05 | — |
| big-g10M (38M) | 48.9% | 0.28 | — |
| w768l14-g10M (99M) | **51.8%** | 0.30 | **55.2%** (random: 6.2%) |
| RL v2 | 2.9% | 0.02 | — |
| RL v3 | 44.6% | 0.30 | — |
| expert iteration (v4) | 21.1% | 0.15 | — |

![The mating move across models.](figures/mates.png)

Two readings. First, **mate-finding scales** — it is a skill the
pretrained models acquire with size, at roughly the level of their
general move agreement (the 99M agrees with the human move 48% of the
time and finds the mate 52%): the mating move is, to the imitator, just
the most predictable move of the game, nothing more. Second, **it is
fragile under RL**: flattened v2 loses it entirely (below random), the
distillation damage takes half of it, and the tuned v3 keeps it — the
skill tracks the policy's entropy. Whether v5's value-bootstrapped
expert can push *past* the pretrained 49% — teaching the model that the
mating move is not just predictable but *good* — is the open question
this section leaves behind.

```bash
.venv/bin/python scripts/rl.py checkpoints/big-g10M/step-156250.pt --out results/rl/big-g10M-rl3.json --name big-g10M-rl3 --iterations 300 --batch 64 --lr 3e-5 --entropy 0.001 --openings 20000
.venv/bin/python scripts/exit.py checkpoints/big-g10M/step-156250.pt --out results/rl/big-g10M-exit.json --name big-g10M-exit --iterations 300 --batch 32
.venv/bin/python scripts/mates.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-mates.json --games 5000 --mate2
```

## 8. Reproducing

```bash
# on goblin (~/mistral-chesspretrain, venv in .venv, Stockfish at ~/bin/stockfish)
# the charts, from the synced results: python scripts/figures.py
.venv/bin/python -m chesspretrain.train --width 64  --layers 4  --name small              # 18 s
.venv/bin/python -m chesspretrain.train                                  --name base   # default: 128x4, 262k games, 28 s
.venv/bin/python -m chesspretrain.train --width 256 --layers 8  --games 1000000 --mup --name w256l8   # 6 min
.venv/bin/python -m chesspretrain.train --width 512 --layers 12 --games 1000000 --mup --name big     # 21 min
.venv/bin/python -m chesspretrain.train --width 768 --layers 14 --games 1000000 --mup --name w768l14 # 49 min

.venv/bin/python -m chesspretrain.runner checkpoints/big/step-15625.pt                 # full eval
.venv/bin/python -m chesspretrain.runner checkpoints/big/step-15625.pt --evals duels \
    --force --duel-temperature 0.5 --tag t0.5j                                     # move-level sampled duels
.venv/bin/python -m chesspretrain.runner checkpoints/big/step-15625.pt --evals search \
    --search-depth 2 --search-games 50 --tag s2                                   # the model-guided search
.venv/bin/python -u scripts/progression.py checkpoints/base 2000

# the interpretability studies (§6): the probes, then the implicit moves and the MLP,
# then the attention — each writes results/interpret/<name>.json
.venv/bin/python scripts/probes.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M.json
.venv/bin/python scripts/probes2.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-implicit.json
.venv/bin/python scripts/attention.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-attention.json
.venv/bin/python scripts/behavior.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-behavior.json
.venv/bin/python scripts/transpositions.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-transpositions.json
.venv/bin/python scripts/emergence.py checkpoints/w768l14-g10M --out results/interpret/emergence-w768l14-g10M.json
.venv/bin/python scripts/state.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-state.json
.venv/bin/python scripts/value.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-value.json
.venv/bin/python scripts/steer.py checkpoints/w768l14-g10M/step-156250.pt --out results/interpret/w768l14-g10M-steering.json
```

Results are written to `results/<run>/<step>/<eval>.json` (skipped when they
exist; `--force` reruns; `--tag` keeps the variants of one checkpoint apart)
with a `summary.json` per checkpoint.

## 9. Limitations and next steps

- **v5: bootstrap the expert's value head offline.** The one RL failure
  with a known, cheap fix (§7.3): fit the value head by regression on
  Stockfish evaluations of dataset positions before running expert
  iteration, so the search is guided by a real value function from
  iteration 0 instead of material greed. The 66.4M-game dataset run
  (0.795 predicted, §3.2) is the other obvious GPU purchase.
- **Data is the lever.** The width sweep is done and saturating; the
  20M run confirms the law, and 66M games are hours, not days, on the
  4080.
- **The search leaf is the bottleneck.** §5 shows the model prunes and orders
  a search well enough to crush a materialist, but the material-only leaves
  lose to Stockfish what the raw policy wins. The next steps there are a leaf
  that combines material with the model's own view (or a learned value
  function), and a deeper search over more moves per node.
- **Sampling now means the move-level sampler.** The duels at a positive
  temperature sample from the renormalized joint distribution over the legal
  moves (§4.2); the old origin-then-destination sampler's runs remain in the
  results as the `t0.3`–`t1.0` tags, and the joint runs as `t0.5j`, `t1.0j`.
- **Opponents are weak.** The ladder tops out at Stockfish level 2; a levels
  0–10 curve (and Elo estimation from the scores) would place the models on
  a human scale.
- **Eval design notes.** The legality protocol follows the blog exactly, so
  numbers compare with its posts. Compression encodes each game with
  teacher-forced probabilities; the decoder uses the same batch-evaluated
  distributions, since per-prefix re-evaluation differs in floating point and
  can flip an arithmetic-coder boundary (documented in the module).
- The end-of-game eval of the blog (P(end token) by way of ending) is not yet
  implemented here; the free-play "resignations" of w256l8 (§2.3) make it
  worth porting.
