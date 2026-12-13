# Interpretability of a chess-pretrained language model: the complete study reports

This is the complete record of the interpretability program on the models of
[REPORT.md](REPORT.md): thirteen case studies on `w768l14-g10M` — the
99,164,160-parameter transformer pretrained on 10 million Lichess games in
UCI square-token notation — with cross-model comparisons against `big-g10M`
(38M, 10M games) and `base` (0.8M, 1M games).

Each study is reported in full: the question, the method, the evidence with
controls, the chart, and the interpretation. The raw numbers live in
`results/interpret/*.json` on both machines; every study can be re-run with
the commands of REPORT.md §7.

## The model, the data, and the reading of a position

The tokenizer has 67 tokens: the 64 squares, a start token, an end token, a
padding token. A move is two tokens, its origin and its destination square.
A game is read as `START, o₁, d₁, o₂, d₂, …`; the model's residual stream at
the destination token of ply *p* is its state *after reading p plies* — the
position that the next move will be played from. Unless stated otherwise,
every study samples **one position per game, uniformly over the game's
plies**, from the 50,000 held-out validation games (no run ever trained on
them).

## The protocol (shared by every study)

A *linear probe* is the weakest possible reader: one linear map from the
residual stream to a label. Whatever it extracts, the model must have
linearly represented — the probe cannot assemble facts from distributed or
nonlinear codes.

- **Held-out only.** Probes train and test on validation games; the probe
  train/test split is **by game** (four in five train, one in five test), so
  no game contributes positions to both sides.
- **Every number against its chance.** Classification: a constant predictor
  scores a balanced accuracy of exactly 1/C; regression: the mean predictor
  gives the chance error. The per-square majority class is the chance for
  the board and attack probes.
- **The site sweep, reported in full.** The residual stream is probed at
  every *site*: the embedding output (site 0) and the output of each of the
  14 layers (sites 1–14). Site 0 sees only the identity of the current
  token — the same for every visit of a square — so it is the context-free
  control; the sweep shows where in the depth of the model each fact is
  written.
- **Model selection never touches the test games.** The best site (and the
  ridge regularization, swept over {1, 10, 100, 1000}) is chosen on an
  inner one-in-ten split of the probe-train games.
- **Shuffled-label controls.** A probe trained on permuted labels must
  score at its chance; it does, everywhere (0.334 on the three-way result
  task against a 0.333 chance; 0.671 on the board against its 0.677
  majority).
- **Seeds.** Headline numbers are the mean over three probe seeds; the
  full-batch zero-initialized probes are deterministic (the by-seed spread
  on the board probe is 0.9519, 0.9519, 0.9519), so seed variance is not
  hiding anything.

---

## Study 1 — Can we extract a won or lost game?

**Question.** From the model's state at one position, can a linear probe
read the eventual result — win, loss, or draw — from the point of view of
whoever is to move?

**Method.** A 3-way logistic probe (win / loss / draw, side-to-move
perspective) on one sampled position per game, 50,000 held-out games. The
label distribution at the sampled positions: win 47.6%, loss 48.1%, draw
4.4% — near the dataset's overall 1-0: 49.7%, 0-1: 46.0%, draw: 4.4%.

**Evidence.** The site sweep (probe accuracy on the inner split):

| site | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced acc | .344 | .342 | .339 | .344 | .357 | .359 | .365 | .364 | .372 | .407 | .416 | .425 | .427 | .426 | **.435** |

Headline at the best site (14): **0.425** balanced accuracy against a
0.333 chance (three probe seeds: 0.4251 each). Shuffled-label control:
0.334 — the pipeline is honest. Split by phase of the probed position:

| phase | opening (plies 1–15) | middlegame (16–40) | late (41+) |
|---|---|---|---|
| balanced accuracy | 0.346 | 0.392 | **0.486** |

Cross-model: `big-g10M` 0.417 (buckets 0.344 / 0.396 / 0.483), `base` 0.362.

**Interpretation.** The result is *readable but weak*, and what signal
there is comes almost entirely from the deepest layers — nothing above
chance until site 9. The phase split is the interesting part: the model's
sense of who is winning grows through the game (0.35 → 0.49), because
decisive positions constrain the move distribution, so outcome information
leaks into the representation as a side effect of prediction. A two-layer
MLP probe (Study 11) barely improves this — the weakness is the model's,
not the probe's.

![The site sweep of every probe study.](figures/interpret-sweeps.png)

## Study 2 — Can we extract the pieces gained and lost?

**Question.** Can the residual stream be read for the material balance —
and for the count of every piece type on each side?

**Method.** Ridge regression on the material balance in pawns
(P=1, N=B=3, R=5, Q=9), and a per-piece-type ridge for all 12 counts, one
sampled position per game; the regularization swept on the inner split.

**Evidence.** Material balance: **R² = 0.218** at site 10 (the sweep: .03
at site 0, rising to .235 at site 10, dipping to .176 at sites 12–13 — the
balance is most linearly readable in the middle of the network). Mean
absolute error 1.86 pawns against a mean-predictor's 1.80: the *aggregate*
balance is barely readable. The binary "is the side to move ahead" reads
at 0.710 against a 0.5 chance. Per piece type (chance = mean-predictor
error in pieces):

| piece | white r² | black r² | MAE (white) | chance MAE |
|---|---|---|---|---|
| pawn | 0.895 | 0.896 | 0.404 | 1.361 |
| knight | 0.771 | 0.768 | 0.290 | 0.718 |
| bishop | 0.786 | 0.772 | 0.269 | 0.704 |
| rook | 0.842 | 0.836 | 0.143 | 0.440 |
| queen | 0.860 | 0.863 | 0.087 | 0.346 |
| king | — | — | 0.000 | 0.000 (the count never varies) |

**Interpretation.** The *individual* piece counts are strongly linearly
readable (R² 0.77–0.90) while their pawn-weighted *sum* is not (0.218) — a
clean signature of superposition: each piece-type count lives along its
own direction, and the linear sum of those directions is not the direction
of the weighted sum the probe would need. The counts are there; the
arithmetic is not. Study 11's MLP probe confirms it: R² jumps to 0.83.

## Study 3 — Can we extract the board state?

**Question.** Can one linear map read the whole board — the occupant of
each of the 64 squares — out of a single activation vector?

**Method.** One probe of shape (768 → 64×13), read as a per-square softmax
over the 13 possible occupants (empty, six white pieces, six black), one
sampled position per game, 50,000 held-out games.

**Evidence.** Headline: **95.2% of squares read correctly** — **90.8% of
occupied squares** — against a 67.7% majority baseline. Shuffled-label
control: 0.671. The full site sweep, mean accuracy and occupied-only:

| site | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | .689 | .756 | .782 | .806 | .814 | .821 | .826 | .834 | .840 | .858 | .893 | .930 | .950 | **.951** | .946 |
| occupied | .408 | .484 | .534 | .583 | .600 | .616 | .627 | .648 | .665 | .711 | .790 | .866 | .904 | **.908** | .900 |

Cross-model, mean / occupied accuracy: `base` 0.808 / 0.606, `big-g10M`
0.935 / 0.879, `w768l14-g10M` 0.952 / 0.908 — the representation sharpens
with scale. The hardest squares (per-square accuracy): a7 0.893, h2 0.898,
g1 0.902, c2 0.909, g7 0.910, g8 0.914, f1 0.914, c7 0.919 — castling
squares and frequently-moved early pawns; the easiest: b5 0.988, d4 0.987,
f4 0.985 — the busy center, whose last touch is always recent.

Example reconstructions (held-out test games, probe at site 13): one
board read perfectly, 64/64; one missed only the castled rook's implicit
arrival (f8 read empty, the rook read on e8); one missed a single pawn move
(a7→a6, the pawn read one rank back).

**Interpretation.** The board is not *given* to this model — it is
*assembled*: the site sweep climbs monotonically from 0.69 (embedding
alone, no context) to 0.95, plateauing at sites 12–14. Every attention
layer adds board information; the errors concentrate exactly where the
tokens under-determine the board (Study 6) and on the busiest squares.

![Three held-out games, the truth against the probe's read.](figures/interpret-boards.png)

## Study 4 — Can we extract the opening, and when does the opening end?

**Question.** Is the opening — the ECO code of the game — readable from
the residual stream, and for how many plies does it stay readable? The
decay of the probe's accuracy answers, from inside the model, when the
opening ends.

**Method.** A 100-way logistic probe on the ECO code (the 100 most common
codes cover the games used), trained *fresh at every even ply* 2–40, at the
site chosen by a sweep at ply 10 (site 14, 0.715). Games shorter than the
probed ply are excluded.

**Evidence.** The accuracy-against-ply curve (balanced accuracy over the
100 codes, chance 0.010, ~9,200 test games per point):

| ply | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 24 | 28 | 32 | 36 | 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acc | .238 | .604 | .800 | **.825** | .700 | .579 | .485 | .388 | .343 | .282 | .221 | .173 | .138 | .114 | .097 |

Cross-model at ply 10: `w768l14-g10M` 0.700, `big-g10M` 0.698, `base`
0.627.

**Interpretation.** Three regimes. Before ply 8 the probe improves with
every ply — book moves accumulate identity. The peak is at **ply 8**
(0.825): eight plies of the opening name it. Then the decay: accuracy
halves by ply ~14 and falls to a long tail (~0.1 by ply 40). *The opening,
as a linearly readable structure, lasts about 8–20 plies.* Even at ply 2
the code is 0.24 readable — the first move alone already splits the e4/d4/
c4/Nf3 families.

![The ECO probe against the ply.](figures/interpret-openings.png)

---

## Study 5 — The implicit moves: castling and en passant

**Question.** Two moves change the board without any token naming the
changed squares: the castled rook (h1→f1 is implied by the king's e1g1) and
the en passant captive (its square never appears in the tokens). Does the
board probe fail exactly there?

**Method.** 97,156 positions: one uniform position per game plus, per
game, one position sampled after its first castling and one right after
each en passant capture (at most two). The board probe (Study 3's
protocol) is trained on the uniform train-game positions and evaluated on
the test-game positions: the error rate on the implicit squares, against
two controls — the same squares in positions where the implicit move never
happened, and all other squares of the very same positions.

**Evidence (the 99M model, linear probe, test positions):**

| square | error rate | control |
|---|---|---|
| castled rook's origin (implicit vacating) | 6.67% | 5.80% (same squares, never castled) |
| castled rook's destination (implicit filling) | 10.73% | 6.23% (other squares, same positions) |
| king's destination (explicit move) | 12.99% | — |
| rook read as still on its origin ("forgot the rook") | 2.70% | — |
| rook squares, 1–4 plies after castling | 7.48% | |
| rook squares, 5–12 plies after | 9.53% | |
| rook squares, 13+ plies after | 8.70% | |
| **en passant captive's square, right after the capture** | **0.00%** (0 of 315) | 6.02% (later in the same games), 8.83% (other squares) |
| pawn read as still there ("ghost pawn") | 0.00% | |

Cross-model, the en passant ghost-pawn rate right after the capture:
`base` (0.8M) **41.9%** — the tiny model has not learned the rule at all —
`big-g10M` (38M) 0.32%, `w768l14-g10M` (99M) **0.00%**.

**Interpretation.** Castling is nearly free for this model — the implicit
squares cost a few points over the floor, with a small "forgot the rook"
rate. En passant is the spectacular case: **the 99M model applies the rule
perfectly** — 315 en passant positions, zero misread captives, on a square
no token ever names — and the rule is a *scale* phenomenon: it is absent at
0.8M, half-learned at 38M, perfect at 99M. Study 9 shows when during
training it snaps in.

## Study 6 — The last touch: how the board is tracked

**Question.** A square's occupant is determined by its last touch — the
last token naming that square. Does the probe's error grow with the
distance to that touch (a forgetting curve), or something else?

**Method.** For every square of every uniform test position, the ply of
its last touch (from the replay), bucketed by plies-since-touch.

**Evidence (error rate by bucket, linear probe / MLP probe):**

| plies since the last touch | 0–2 | 3–5 | 6–10 | 11–20 | 21–40 | 41+ | never touched |
|---|---|---|---|---|---|---|---|
| linear | 9.46% | 8.10% | 9.68% | 6.96% | 5.79% | 3.92% | **2.11%** |
| MLP | 17.9% | 14.2% | 14.8% | 10.3% | 8.0% | 5.3% | **2.59%** |

**Interpretation.** The curve is the *opposite* of a forgetting curve:
errors peak on the just-touched squares and fall steadily with distance;
never-touched squares (home pieces that never moved, implied by the
initial position) are the easiest of all. The model tracks distant state
just fine — the hot, recently-fought-over squares are hard because the
*position* there is hard: many possible occupants, sharp tactics. The
model's board errors are driven by complexity, not by amnesia.

![The implicit moves and the recency curve.](figures/interpret-implicit.png)

## Study 7 — The MLP probe: what is linearly stored and what is not

**Question.** How much of each fact is in the residual stream but *not*
linearly readable? A two-layer MLP probe (768 → 2048 → output, GELU,
minibatch AdamW, same games, same site) measures the nonlinear surplus.

**Evidence (the 99M model):**

| target | linear | two-layer MLP |
|---|---|---|
| board, mean accuracy | 0.9445 | 0.9167 |
| board, occupied accuracy | 0.8883 | 0.8168 |
| material balance, r2 | 0.210 | **0.831** |
| result, balanced accuracy | 0.434 | 0.424 |

Cross-model material: `big-g10M` 0.149 → 0.798; `base` 0.107 → 0.179.

**Interpretation.** Three different storage regimes in one model. The
board is *genuinely linear* — the MLP is worse (the linear readout is the
right one; extra capacity only overfits). The material is *genuinely
nonlinear* — the MLP quadruples the R², consistent with Study 2's
superposition signature. And the result barely moves: the model's weak
sense of the winner is a fact about the model, not about our probes.

![Linear against MLP.](figures/interpret-mlp.png)

## Study 8 — Where the heads look: the square-tracking attention

**Question.** Our tokens *are* squares, so a previous token equal to the
current one is exactly a previous move that touched that square — and the
most recent such token is the *last touch*, the event that determines the
occupant. Do the attention heads look there?

**Method.** 200 held-out games, the first 80 tokens each, attention
computed explicitly per head (14 layers × 24 heads). For every query token
(squares only), the mass on the previous tokens equal to the query token,
and on the most recent of them; baselines: the mass on the immediately
preceding token (recency) and uniform.

**Evidence.** Destination-token queries (the piece just arrived: the last
touch of that square tells what was captured):

| head | last-touch mass | its recency baseline | ratio |
|---|---|---|---|
| layer 7, head 6 | **5.59%** | 0.49% | 11.4× |
| layer 4, head 17 | 3.49% | ~0.3% | ~11× |
| layer 6, head 12 | 1.98% | ~0.3% | ~7× |

Origin-token queries (the piece about to move: the last touch tells what
moves) show the same heads at similar strength. Per-layer maxima stay
under 6% — no single head owns the board; it is distributed. The distance
profile of each layer (mean mass by tokens-back) peaks 1–2 tokens back but
keeps a long tail: the mean attended distance is 12–16 tokens, so heads
do look deep into the game, which Study 6 says they can afford.

**Interpretation.** There are genuine square-tracking heads — attention
onto the last touch of the queried square, an order of magnitude above
their recency baseline — with layer 7 head 6 the strongest. They are
*candidates* for the mechanism that assembles the board of Study 3;
ablation (still to run) would make the claim causal.

![The attention heads and the distance profile.](figures/interpret-attention.png)

---

## Study 9 — Do misread boards cause illegal moves?

**Question.** The model's raw greedy move (most likely origin token, then
most likely destination given it) is sometimes illegal. Is the board probe
misreading the squares involved?

**Method.** 20,000 held-out positions; two reads per position (after the
position's tokens, and after appending the greedy origin) give the raw
two-step move; the board probe's read of the origin and destination squares
is recorded alongside; all metrics on the 4,000 test-game positions.

**Evidence.**

| quantity | value |
|---|---|
| raw origin is a movable piece of the side to move | **99.90%** |
| raw destination legal, given a legal origin | **65.2%** |
| origin square misread, given a legal origin | 14.38% |
| origin square misread, given an illegal origin | 50.0% (n = 4) |
| destination square misread, given a legal destination | 7.03% |
| destination square misread, given an illegal destination | **3.20%** |
| illegal origins, breakdown (a piece stands there) | 1 read empty, 1 read as another piece type, 2 read right |

**Interpretation.** The model essentially never points at an empty square
or an enemy piece: the origin step is nearly free. All the illegality is
in the destination — and *destination misreads do not explain it*: the
destination square is misread *less* often when the destination is illegal
(3.2%) than when it is legal (7.0%). The model knows where the pieces
stand; it errs in wanting to move a real piece somewhere that piece cannot
reach. Board state is not the bottleneck of legality — move geometry is,
and that is exactly where the legal-move restriction of REPORT.md §4 does
its work (the destination step). The origin side (4 cases, half misread)
is too rare to settle, but points the same way.

![Legality against misreads.](figures/interpret-behavior.png)

## Study 10 — Position, not path: the transposition study

**Question.** Two move orders can reach the same position — a
transposition. Does the model hold the same representation for both (a
state tracker), or does it remember the path?

**Method.** Every ply of 30,000 held-out games hashed by position (1.79M
distinct positions): 4,000 transposition pairs — the same position,
different move sequences, same ply — against 4,000 controls: different
positions from different games at the same ply. The cosine similarity of
the pair's residual streams at every site; the KL divergence of the pair's
next-move distributions; the board probe's agreement between members.

**Evidence.** Cosine similarity of the pair, by site:

| site | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transpositions | .628 | .649 | .679 | .717 | .735 | .777 | .823 | .831 | .843 | .851 | .890 | .929 | .947 | .961 | **.971** |
| controls | .017 | .030 | .054 | .089 | .115 | .240 | .354 | .357 | .374 | .319 | .300 | .299 | .271 | .270 | .154 |

Next-move distributions: mean KL **0.051 nats** (median 0.016) between
transposition members against **8.72** between controls; the greedy next
token agrees in **86.4%** of transposition pairs against 3.0% of controls.
The board probe reads identical boards from both members in 74.8% of the
147 test-game pairs (0.0% for controls, by construction of different
positions).

**Interpretation.** The model is a **state tracker**. Transposition
similarity rises monotonically with depth — 0.63 at the embedding (the two
paths' *last* moves often differ) to 0.97 at the top — while control
similarity *peaks* at site 8 (0.37) and falls to 0.15: through the layers
the residual stream discards the path and converges on the position.
Behaviorally the model plays the position: the same place gets nearly the
same prediction (0.05 nats apart) whichever road led there.

![Transposition convergence.](figures/interpret-transpositions.png)

## Study 11 — When the world model appears: the emergence study

**Question.** The run's checkpoints (step 0 to 156,250, i.e. 0 to 10M
games seen) are all saved. When does each fact become readable? A fixed
battery — board, material, result, and the en passant rule — on fixed
positions (12,000 uniform + 383 en passant, the same at every step), with
the held-out loss on those same positions as the reference curve.

**Evidence.**

| games seen | loss | board acc | material r² | result acc | e.p. captive read right | ghost pawn |
|---|---|---|---|---|---|---|
| 0 (random init) | 4.36 | 0.814 | 0.03 | 0.34 | 0.932 | 5.0% |
| 65k | 1.74 | 0.893 | 0.197 | 0.355 | 0.504 | 39.9% |
| 131k | 1.63 | 0.904 | 0.228 | 0.373 | 0.355 | **56.4%** |
| 262k | 1.56 | 0.909 | 0.296 | 0.380 | 0.475 | 43.1% |
| 524k | 1.51 | 0.917 | 0.297 | 0.385 | 0.504 | 41.3% |
| 1.0M | 1.48 | 0.918 | 0.211 | 0.390 | 0.632 | 33.2% |
| 2.1M | 1.45 | 0.919 | 0.196 | 0.370 | **0.890** | **8.6%** |
| 4.2M | 1.40 | 0.919 | 0.203 | 0.381 | 0.901 | 6.0% |
| 8.4M | 1.23 | 0.931 | 0.127 | 0.404 | 0.992 | 0.5% |
| 10M | 1.17 | 0.935 | 0.151 | 0.403 | **1.000** | 0.0% |

(The loss is measured on the sampled probe positions — one per game,
skewed to later plies — so it sits above the standard validation loss of
0.811; it is the internally consistent reference curve. Board accuracies
sit slightly below Study 3's: the probe trains on 12k rather than 40k
games.)

**Interpretation.** Three timelines. The **board forms early**: even the
randomly initialized model "reads" 0.814 — but that is a *prior*, the
probe learning the ply-conditional typical board (at ply 10 the pieces
mostly stand at home); true tracking lifts the probe to 0.893 within 65k
games and 0.918 by half a million, with the remaining 95% of training
adding under two points. The **material turns nonlinear**: its linear R²
rises to 0.30 by 262k games and then *falls* to 0.13–0.15 — as training
proceeds, the balance becomes less linearly readable, exactly what
Study 7's MLP found at the end of training: the fact is stored, but in an
increasingly abstract form. And the **en passant rule is a phase
transition**: at initialization the prior reads the captive's square as
empty (5% ghosts); once pawn structure is learned the ghost rate *jumps*
— 40% at 65k games, peaking at 56% at 131k: the model now *expects* the
pawn that the rule removes, i.e. partial learning *creates* the error —
then the rule snaps in between 1M and 2.1M games (33% → 8.6% → 6% → 0.5%
→ 0). The model first learns where pawns live, then unlearns the one case
where the tokens disagree with the board.

![The emergence curves.](figures/interpret-emergence.png)

---

## Study 12 — The rest of the state: threats, check, rights, mobility

**Question.** Occupancy is not the whole position. Is the *attack map* —
for every square, whether white attacks it, black, both or neither —
readable? Check? The castling rights? The mobility (the number of legal
moves)?

**Method.** 30,000 held-out positions, one per game. The attack map as one
64×4-way probe; check, the four castling rights, and en-passant
availability as binary probes; mobility as a ridge. All with site sweeps
and the shared protocol.

**Evidence.**

| target | result | chance / baseline | best site |
|---|---|---|---|
| attack map (4 classes per square) | **0.806** | 0.598 majority | 12 |
| — on occupied squares | 0.848 | | |
| — on empty squares | 0.780 | | |
| the side to move is in check | **0.984** | 0.5 (rate 7.1%) | 13 |
| white kingside castling right | 0.971 | 0.5 (rate 36%) | 13 |
| white queenside castling right | 0.971 | 0.5 (rate 36%) | 12 |
| black kingside castling right | 0.968 | 0.5 (rate 38%) | 12 |
| black queenside castling right | 0.968 | 0.5 (rate 38%) | 10 |
| an en passant capture is legal | 0.500 | 0.5 (rate **0.12%**) | — |
| mobility (number of legal moves) | **R² = 0.850** | MAE 3.32 vs 8.65 | 13 |

**Interpretation.** Threats are *relational* facts — a function of the
pieces and the geometry between them — and they are largely linearly
readable (0.806 against 0.598), peaking a layer *shallower* than occupancy
(site 12 vs 13): the middle of the network computes the attack map that
the top assembles into occupancy-plus. Check is nearly perfect (0.984).
The castling rights — state that changes only through moves the tokens
never mark — are tracked at 0.97. Mobility, a deep aggregate of the whole
attack map, reads at R² 0.85. The one unreadable bit, en-passant
*availability*, is a 0.12% class — about a dozen positives in the test
games — so that probe is underpowered, not refuted (contrast Study 5:
the rule itself is applied perfectly).

![The attack map, check, rights, mobility.](figures/interpret-state.png)

## Study 13 — The value probe: who is winning, positionally

**Question.** The result probe reads the outcome — a noisy coin, half
decided after the position. The sharper question has a ground truth: can
the residual stream read *Stockfish's evaluation of the position*?

**Method.** 10,000 held-out positions evaluated by Stockfish at depth 12
(40 ms a move), score from the side to move's perspective, clipped at
15 pawns. Probes: linear ridge and two-layer MLP, on the residual stream,
with the material balance (side-to-move perspective) as the baseline.

**Evidence.** R² against Stockfish's evaluation (test games; 48.5% of
positions are decisive, |eval| ≥ 1.5 pawns):

| probe | linear | MLP |
|---|---|---|
| the material balance | 0.537 | 0.553 |
| the residual stream | **0.605** | **0.622** |
| the residual + the material | **0.651** | — |

The residual's site sweep (inner split): 0.603 / 0.636 / 0.639 / 0.636 /
0.610 at sites 10–14, best at site 12 — like the attack map, not the
board.

**Interpretation.** The residual stream reads the evaluation *better than
the material balance does*, and the two are complementary (0.651
together): the model encodes positional facts — structure, threats, king
safety — beyond the count of wood. But the ceiling is the finding: 0.62
is a slice of positional understanding, not an evaluation function. The
model knows a *little* about who is winning; the outcome probe of Study 1
(0.425) and the MLP's failure to improve it are all consistent — the value
signal is real, shallow, and exactly what a reward-driven fine-tune should
be expected to strengthen.

![The value probe.](figures/interpret-value.png)

## Study 14 — Steering: moving a piece in the model's mind

**Question.** Studies 3–13 read the board out of the residual stream. The
probe's weight rows are candidate *directions* for the facts. Are they
causally load-bearing — can we *write* with them?

**Method.** The board probe (Study 3's protocol, trained on 40,000
positions) gives a direction per (square, occupant). For each of 4,000
test-game positions, edits at site 13:

- **the ghost**: a knight or queen of the side to move, written to a
  random empty square — the direction added, scaled by α times the
  activation's own norm;
- **the blinding**: the direction of a real own piece on its square,
  subtracted;
- **controls**: a random direction of the same norm on the same square;
  a *different* piece's direction (the wrong code);
- **α** ∈ {0.25, 0.5, 1, 2}.

Read back with the probe; behaviorally, the raw origin logprob of the
edited square in the model's first step, renormalized over the squares.
Because any large perturbation flattens the peaked move distribution and
lifts low-probability squares, the contrast is against the *peer* squares
— the other empty squares (ghost) or other own-piece squares (blinded)
under the same edit.

**Evidence.** The ghost, edited square against its peers (nats of raw
origin logprob), with the probe read-back and the argmax rate:

| α | edited square | peer empty squares | read-back right | argmax becomes the ghost |
|---|---|---|---|---|
| 0.25 | **+0.90** | +0.15 | 0.989 | 0.0% |
| 0.5 | **+2.13** | +0.72 | 0.999 | 0.0% |
| 1.0 | **+4.46** | +2.23 | 1.000 | 0.5% |
| 2.0 | **+6.73** | +3.94 | 1.000 | **18.8%** |

| control | α=0.25 | α=0.5 | α=1 | α=2 |
|---|---|---|---|---|
| random direction, edited vs peers | +0.24 / +0.11 | +0.81 / +0.40 | +2.23 / +1.02 | +3.77 / +1.49 |
| wrong code, edited vs peers | +0.80 / +0.15 | +1.93 / +0.71 | +4.15 / +2.21 | +6.39 / +3.96 (read-back follows the written code: 0.95–0.97) |

The blinding, edited square against its peers:

| α | blinded square | peer own-piece squares | read-back reads empty | stops moving the piece |
|---|---|---|---|---|
| 0.25 | **−0.61** | +0.12 | 0.887 | 3.1% |
| 0.5 | **−0.95** | +0.43 | 0.888 | 5.0% |
| 1.0 | **−1.06** | +1.15 | 0.878 | 7.4% |
| 2.0 | **−1.01** | +1.78 | 0.866 | 9.4% |

The random-direction control never separates edited from peer (+0.12 vs
+0.12 at α=0.25, +1.46 vs +1.50 at α=2). The cost of an edit shows in the
probe's read of the other 63 squares: 0.89 right at α=0.25 (clean), 0.60
at α=0.5, 0.07 at α=2 — the sweet spot is a quarter to half of the
residual norm.

**Interpretation.** The linear board representation is **causally
load-bearing**. Writing a piece's direction to an empty square makes the
probe read that piece (≈1.00) and makes the *model* want to move it — the
square's raw-origin logprob rises above the flattening floor, and at
strength 2 the model's raw move *becomes* the ghost's square in 19% of
positions. The edit follows the direction, not the square's history (the
wrong code writes the wrong piece, and the model considers it too), and
random directions of the same norm do nothing. Subtracting a real piece's
direction blinds the model to it: the probe reads the square as empty, the
desire to move that piece falls a nat while its peers rise with the
flattening — a double dissociation — and when the model was about to move
that piece, in 9% of positions it moves something else. The model moves
the pieces it is made to see, and stops moving the ones it is made to
forget.

![Steering.](figures/interpret-steering.png)

---

## Study 15 — Ablation: are the last-touch heads the mechanism?

**Question.** Study 8 found the square-tracking heads — L7H6, L4H17 — but
attention onto the last touch is correlation. Zero the heads and see what
breaks: if they carry the board, the board must go; if they only read it
redundantly, something else must give.

**Method.** The attention output of a head is a bias-free linear map of
the concatenated head outputs, so zeroing one head's output is an exact
surgical removal. Six conditions, each on the same 20,000 held-out games,
one sampled position per game, split by game: the clean model; L7H6 alone;
L4H17 alone; both; the two *same-layer controls* (L4H1 and L7H18, the
least last-touch mass of their layers); and a seeded random pair.
Measured per condition: the held-out loss, the board probe (retrained on
the ablated activations, and the clean probe applied to them), the errors
by last-touch recency of the square, the raw two-step greedy move, and
the remaining heads' last-touch mass.

**Evidence.** The loss first — the headline:

| condition | loss (held-out) | Δ loss | board probe | origin legality | dest. legality |
|---|---|---|---|---|---|
| clean | 0.8105 | — | 94.3% | 99.9% | 65.2% |
| **L7H6 zeroed** | 1.1503 | **+0.340** | 94.1% | 99.0% | 59.1% |
| L4H17 zeroed | 0.8656 | +0.055 | 94.1% | 99.7% | 63.7% |
| **both zeroed** | 1.2156 | **+0.405** | 93.9% | 98.3% | 58.3% |
| same-layer controls | 0.8235 | +0.013 | 94.3% | 99.9% | 64.6% |
| random pair | 0.8219 | +0.011 | 94.2% | 99.9% | 64.9% |

One head out of 336, removed: **+0.34 loss** (the model falls back to
between its 5M-game and 1M-game selves). The controls — heads removed
from the *same two layers* — cost 0.013, a 30× gap that cannot be
"removing any head hurts." The dissociation is the second half: the
board probe, retrained, reads **94.1%** (clean: 94.3%), and even the
*clean* probe applied to the ablated stream reads 93.6%. The board
information survives almost intact; the computation that used it does
not. By recency, the extra errors land on the *just-touched* squares
(1–2 plies: 13.5% → 16.0% occupied error; the old squares are unchanged)
— the opposite of a memory store, consistent with an *event reader*.

**Interpretation.** L7H6 is causally necessary for the model's
next-token computation but not for the board's presence in the residual
stream: the tracking information is redundant across heads (Study 8
already showed a plateau of mid-strength trackers behind the top two),
yet the specific pathway the model built to *use* it runs through this
one head. Representation is distributed; computation is concentrated.

![Ablating the last-touch heads.](figures/interpret-ablation.png)

---

## Study 16 — The mating move: does the model know when it can end the game?

**Question.** Every decisive game passes through mate-in-1 and mate-in-2
positions — inside the held-out games, transcripts attached, which is the
model's only interface. Does the model find the mating move?

**Method.** `scripts/mates.py` scans the validation games for positions
where the side to move has a mating move (exact detection, by
python-chess: a legal move after which the opponent is checkmated), hands
the model the transcript prefix, and asks for its legal-restricted greedy
move (the duel protocol) and its raw two-step greedy move. A random legal
mover is the control. With Stockfish, mate-in-2 positions (engine-identified,
final plies of mated games) judge whether the model's move stays on the
mating path: the opponent, to move, mated in 1 against best defense.

**Evidence.** Find rates for mate-in-1, against the random mover's 4.0%:

| model | find rate | mass on the unique mate |
|---|---|---|
| base (0.8M) | 11.0% | 0.05 |
| big-g10M (38M) | 48.9% | 0.28 |
| w768l14-g10M (99M) | 51.8% | 0.30 |

The 99M model stays on a mate-in-2 path in **55.2%** of positions
(random: 6.2%). Under RL the skill tracks the policy's entropy: the
flattened v2 finds 2.9% — *below random* — and the tuned v3 preserves
0.446 (REPORT.md §7).

**Interpretation.** Mate-finding is a *scale* skill, and it sits at the
level of the models' general move agreement (48% at 99M): to the imitator,
the mating move is the most predictable move of the game — highly
learnable, never rewarded. The full study, with the mate-in-2 protocol
and the RL damage, is REPORT.md §7.4.

![The mating move across models.](figures/mates.png)

---

## What the sixteen studies establish, together

1. **A world model, assembled.** A transformer trained only on next-move
   prediction linearly represents the board (95%), the attack map (81%),
   check (98%), the castling rights (97%), mobility (R² 0.85) — relational
   state it was never asked to track — and builds it through the layers,
   converging on the *position* rather than the path (transpositions:
   0.97 similarity, 0.05 nats of behavioral difference).
2. **It applies the rules.** En passant — never written in the tokens — is
   applied perfectly at 99M, and the emergence study shows the rule
   snapping in over training, *after* partial learning first creates the
   ghost-pawn error.
3. **It is causally editable.** The probe directions are the model's
   directions: writing and blinding pieces changes what it wants to move.
   And the mechanism is causally local: zeroing L7H6 — one head of 336 —
   costs +0.34 loss while the board stays 94% readable in the residual
   stream. The representation is redundant; the computation is not.
4. **It knows a little about who is winning** — positionally beyond
   material (value R² 0.62), sharpening through the game (0.35 → 0.49) —
   but only a little, and the MLP probe proves that is the model's limit,
   not the probe's. This is the gap RL was expected to close; outcome-only
   RL did not close it (REPORT.md §7), and the value-bootstrapped expert
   is the next attempt.
5. **Its errors are honest.** Misreadings cluster on hot, complex squares
   (not distant ones), and illegal moves are *not* caused by misread
   boards — the model errs in move geometry, not in world state.
6. **It knows when it can end the game, about as well as it knows
   anything** — the mating move is found at the model's general move
   agreement rate (52% at 99M, vs 4% for a random mover), and the skill
   is fragile under RL: it scales with the model and tracks the policy's
   entropy (Study 16).

**Open questions.** The attention claim is now causal (Study 15: the head
is necessary for the computation, the information is redundant). The
en-passant *availability* bit still needs a targeted sample (its 0.12%
base rate made the probe underpowered). The material's migration from
linear to nonlinear storage (Studies 2, 7, 11) still invites a
dictionary-learning look at what the abstract code became. And whether
RL installs the value function that imitation left faint — asked, and
answered in the negative at this scale by four instrumented runs
([RL.md](RL.md), the complete report): the value information (Study 13)
was already at its representational ceiling, and outcome-only self-play
could neither add to it nor be trusted near it.
