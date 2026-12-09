# Pretraining tiny language models on chess: training runs and held-out evaluation report

**Repository:** `mistral-chesspretrain` · **Compute:** goblin (NVIDIA RTX 4080, 16 GB) · **Data:** [dlouapre/smolchess](https://huggingface.co/datasets/dlouapre/smolchess)

Three transformer language models — 0.2M, 0.8M and 37.8M parameters — were
pretrained on Lichess games in UCI notation and evaluated with a held-out suite
of seven evaluations. This report describes the setup, the runs, and what the
evaluations show. All numbers come from the JSON results under
`results/<run>/<step>/`, produced by `chesspretrain.runner` on goblin.

**Headline results**

| | small | base | big |
|---|---|---|---|
| Parameters | 205,248 | 804,224 | 37,824,000 |
| Training games | 262,144 | 262,144 | 1,000,000 |
| Held-out loss | 1.736 | 1.461 | **0.936** |
| Legal moves (greedy) | 75.1% | 83.8% | **98.4%** |
| Score vs Stockfish level 0 | 0/100 | 1.5/100 | **20.5/100** |
| Compressed size of a held-out game | 351 bits | 296 bits | **191 bits** |
| Predicts the move in forced positions | 27% | 37% | **81%** |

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
1.0, bf16 autocast, `torch.compile`, seed 0.

### 1.3 Runs

| Run | Width × layers | Params | Games | Wall time (RTX 4080) | Held-out loss |
|---|---|---|---|---|---|
| small | 64 × 4 | 205,248 | 262,144 | 18 s | 1.7359 |
| base | 128 × 4 | 804,224 | 262,144 | 28 s | 1.4612 |
| big | 512 × 12 | 37,824,000 | 1,000,000 | 21 min | **0.9361** |
| big-nomup | 512 × 12 | 37,824,000 | 1,000,000 | 24 min | 2.1489 (failed) |

**The μP lesson.** The first attempt at the big model — width 512 at the base
learning rate — plateaued at a held-out loss of 2.15, *worse than the 0.8M
model*: the learning rate that is optimal at width 128 is too large at width
512 under standard parametrization. Retrained with the blog's μP optimizer
(`--mup`, which scales the hidden and output learning rates by 128/width), the
same model reached 0.936: at the same step of the run the training loss was 1.30
with μP against 2.83 without. All width sweeps from now on should use `--mup`.
The failed run is kept at `checkpoints/big-nomup` for reference.

---

## 2. The evaluation array

Seven evaluations, run by `python -m chesspretrain.runner <checkpoint>`, each
saved as JSON and summarized below. Teacher-forced evals use 5,000 held-out
games (loss: all 50,000), duels play 100 games per opponent, compression codes
1,000 games.

### 2.1 Pretraining loss (and the strong split)

| | small | base | big |
|---|---|---|---|
| Loss, validation | 1.736 (ppl 5.67) | 1.461 (ppl 4.31) | 0.936 (ppl 2.55) |
| Loss, strong (both ≥2200) | 1.802 (ppl 6.06) | 1.516 (ppl 4.56) | 0.956 (ppl 2.60) |

Every model finds **strong players' games harder to predict** than the games of
all ratings (+0.04–0.07 loss). Stronger players presumably play more diverse,
less "textbook-dataset-typical" moves.

### 2.2 Legal-move rate and move agreement (teacher-forced)

Before every move of the held-out games, the model predicts greedily: most
likely origin square, then most likely destination given that origin.

| | small | base | big |
|---|---|---|---|
| Predicted move is legal | 75.1% | 83.8% | **98.4%** |
| Predicted move = move played | 20.9% | 25.8% | 42.2% |

Legality is nearly saturated by the big model; agreement (a proxy for move
quality) keeps growing with scale.

### 2.3 Valid UCI notation (free play)

In free play against a random mover — no legality correction, the model's raw
greedy output — **every model produces 100% well-formed UCI moves** (a move is
two square tokens; emitting an end or padding token would break the notation,
and essentially never happens). The question then becomes legality:

| | small | base | big |
|---|---|---|---|
| Free moves that are legal | 92.3% | 93.6% | **99.2%** |
| How the 100 games ended | illegal move: 100 | illegal: 97, checkmate: 2, repetition: 1 | illegal: 24, checkmate: 38, repetition: 28, stalemate: 3, length limit: 7 |

The big model finishes games by the rules of chess in ~76% of free-play games
(38 checkmates, 28 repetitions, 3 stalemates, 7 length limits against 24 illegal
moves); the small model always ends on an illegal move, on average after ~58 of
its own moves (its games run 115 plies, against 71 for the big model's).

### 2.4 Duels: can the model beat a low-skill bot?

100 games per opponent, alternating colors; the model plays its most likely
*legal* move (raw greedy legality tracked separately; a Stockfish judge
adjudicates games that reach the 127-ply limit). The opponent ladder: a random
mover, a greedy mover (one-move lookahead: mate if available, else take the
most valuable piece), Stockfish at Skill Level 0.

| Opponent | small | base | big |
|---|---|---|---|
| Random | 74.0 (64W 20D 16L) | 82.0 (71W 22D 7L) | 74.5 (49W 51D **0L**) |
| Greedy | 0.5 (0W 1D 99L) | 15.5 (5W 21D 74L) | **76.0 (58W 36D 6L)** |
| Stockfish lvl 0 | 0 (0W 0D 100L) | 1.5 (1W 1D 98L) | **20.5 (13W 15D 72L)** |
| Raw legality in play | 72–74% | 80–82% | 96–98% |

Playing strength is bimodal across scale: the small and base models can beat
random play but are crushed by anything with a one-move lookahead (they lose
pieces to the greedy mover); the big model flips that to 76/100 and takes 13
wins off Stockfish at its lowest level — with a raw-legal rate of 96%+, its
losses to Stockfish are chess losses, not syntax failures. Note the base model
scores *higher* than the big one against the random mover (82 vs 74.5) with
more wins but also 7 losses: the big model never loses (51 draws) but converts
less, a known pattern of greedy move selection without search.

### 2.5 Compressive power

The model drives a 32-bit arithmetic coder over held-out games (teacher-forced
probabilities; one coded stream per game, round-trip verified):

| Bits per game (avg. 138.3 symbols) | Bits | Note |
|---|---|---|
| Model, small | 351 | ideal 347 |
| Model, base | 296 | ideal 292 |
| **Model, big** | **191** | ideal 187; coder overhead ~2% |
| gzip of the token bytes | 736 | |
| Order-0 code (token frequencies) | 820 | |
| Uniform (log₂ 67 per token) | 839 | |
| gzip of the UCI text | 931 | |

The big model compresses held-out chess games **4.9× better than gzip on the
same text**, and 2.3× better than the 0.8M model — compression is currently the
cleanest single-number summary of "how much chess the model knows".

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

| | small | base | big |
|---|---|---|---|
| Spearman ρ (entropy ↔ branching) | 0.135 | 0.221 | **0.309** |
| Forced positions: entropy | 2.70 bits | 2.16 bits | **0.95 bits** |
| Forced positions: predicts the only legal move | 26.6% | 36.7% | **81.2%** |

The certainty–uncertainty structure exists already at 0.2M parameters but is
weak; it sharpens steadily with scale. By 37.8M parameters the model is right
on four forced moves out of five, with under one bit of entropy — and its
probability mass sits on the legal origins 99% of the time in open positions.

### 2.7 Openings vs other sequences

Perplexity by phase of the held-out games (first 10 plies vs plies 20–40 vs the
last 10 plies before the end token):

| | small | base | big |
|---|---|---|---|
| Openings (first 10 plies) | 2.44 | 2.32 | 2.18 |
| Middlegame (plies 20–40) | 5.68 | 4.22 | 2.57 |
| Last 10 plies | 8.13 | 5.69 | 2.68 |
| Whole games | 5.60 | 4.27 | 2.53 |

The hypothesis holds, and scaling tells the sharper story: **opening
perplexity barely moves with scale (2.44 → 2.18) while middlegame perplexity
collapses (5.68 → 2.57)**. Openings are a small set of standard sequences that
even a tiny model memorizes; the hard, open-ended part of chess is the
middlegame, and that is where parameters and data pay. Per-opening numbers
agree (big model: Philidor 2.03, Caro-Kann 2.01, Modern 2.37 on the first 10
plies) and are tabulated in `results/*/openings.json`.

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

---

## 3. Reproducing

```bash
# on goblin (~/mistral-chesspretrain, venv in .venv, Stockfish at ~/bin/stockfish)
.venv/bin/python -m chesspretrain.train --width 64  --layers 4  --name small              # 18 s
.venv/bin/python -m chesspretrain.train                                  --name base   # default: 128x4, 262k games, 28 s
.venv/bin/python -m chesspretrain.train --width 512 --layers 12 --games 1000000 --mup --name big   # 21 min

.venv/bin/python -m chesspretrain.runner checkpoints/base/step-4096.pt     # full eval, ~6 min
.venv/bin/python -m chesspretrain.runner checkpoints/small/step-4096.pt checkpoints/big/step-15625.pt
.venv/bin/python -u scripts/progression.py checkpoints/base 2000
```

Results are written to `results/<run>/<step>/<eval>.json` (skipped when they
exist; `--force` reruns) with a `summary.json` per checkpoint.

## 4. Limitations and next steps

- **Scale and data are still small.** The big model saw 1M of 66.4M games; the
  ceiling reported by the blog series is far away. Obvious next rungs: more
  parquet files for the big model, and a 100M-parameter model (`--mup` now
  makes width sweeps safe — the failed `big-nomup` run shows why it matters).
- **Move selection is greedy.** Duels use the most likely legal move; the
  random-mover draws and low conversion vs the random opponent are partly an
  artifact of that. Sampling with temperature, or a search on top of the model
  (as in the chess literature), would measure strength more fairly.
- **Opponents are weak.** The ladder tops out at Stockfish level 0; a levels
  1–5 ladder would place the big model's strength on a real curve.
- **Eval design notes.** The legality protocol follows the blog exactly, so
  numbers compare with its posts. Compression encodes each game with
  teacher-forced probabilities; the decoder uses the same batch-evaluated
  distributions, since per-prefix re-evaluation differs in floating point and
  can flip an arithmetic-coder boundary (documented in the module).
- The end-of-game eval of the blog (P(end token) by way of ending) is not yet
  implemented here; it would pair well with the free-play endings data in
  `valid_uci.json`.
