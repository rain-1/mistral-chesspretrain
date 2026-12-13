# Reinforcement learning on a pretrained chess transformer: a complete report

**Repository:** `mistral-chesspretrain` · **Model:** big-g10M (38M
parameters, 10M training games, held-out loss 0.824) · **GPU:** goblin
(RTX 4080) · **Data:** [dlouapre/smolchess](https://huggingface.co/datasets/dlouapre/smolchess)

The interpretability program of this repository established that a
transformer pretrained on nothing but next-move prediction carries a
world model: the board (95% linearly readable), the rules (en passant,
zero errors), threats, check, castling rights — and a *faint* sense of
who is winning (result probe 0.42 balanced accuracy; value probe R² 0.60
against Stockfish at depth 12). The gap was precise: the model imitates
moves, but nothing in its training ever rewards a win. The hypothesis
this report tests: **fine-tune the model by self-play, and the value
function that imitation leaves faint should snap into place.**

We ran four attempts — three algorithms' worth of cautionary tales and
one instructive survival — every one with the same before/after
protocol: the full eval battery (duels against the Stockfish ladder),
fresh linear probes (result, material, board, openings), the value
probes (against Stockfish depth 12, at every residual site), the
held-out loss, and a new behavioral study, the mating move. Alongside
them, the same night of compute tested the data-scaling law's
extrapolation (§6) and measured mate-finding across model sizes (§5).
Everything below is a measurement on held-out games; the training
dynamics are from the runs' logged iterations.

---

## 1. The starting point, and the protocol

| pretrained big-g10M | the baseline every run is measured against |
|---|---|
| held-out loss | 0.824 (perplexity 2.28) |
| score vs Stockfish level 0 / 1 / 2 | 42.5 / 23.0 / 21.5 per 100 |
| mate-in-1 find rate | 48.9% (a random legal mover: 4.0%) |
| result probe (win/loss/draw) | 0.417 balanced accuracy (late game: 0.483) |
| value probe, residual linear | R² 0.598 (best site: layer 9) |
| board probe | 0.935 |

Every RL run:

- starts from this checkpoint, plays both sides of its own games, with
  every move drawn from the model's distribution restricted to the legal
  moves (the same restriction the duels use) at temperature 1.0;
- trains a **value head** — a single linear map from the final residual
  stream to the game value, zero-initialized ("always draw"), regressed
  on the outcome ±1 from the point of view of the side that moved;
- self-plays in batches (32–64 games), one gradient step per batch, a
  cosine learning rate, opening prefixes drawn from real *training*
  games (never the validation games the probes hold out);
- is followed by the full battery and the probes, so that "what did RL
  install?" is answered by measurement, not by training curves.

The four runs differ only in how the games become a gradient:

| run | algorithm | lr | entropy bonus |
|---|---|---|---|
| v1 | REINFORCE (outcome − baseline, per ply) | 1e-4 | — |
| v2 | REINFORCE + opening pool | 1e-4 | 0.01 |
| v3 | REINFORCE + opening pool | 3e-5 | 0.001 |
| v4 | expert iteration (search distillation) | 3e-5 | — |

---

## 2. v1: the collapse

Plain REINFORCE: every ply of a self-play game is weighted by the final
outcome minus the baseline. The trajectory is a textbook instability,
visible in the logged entropy of the policy:

| iteration | games | white wins | draws | entropy |
|---|---|---|---|---|
| 0 | 64 | 34% | 44% | 2.33 bits |
| 50 | 3,264 | 8% | 92% | **3.36 bits** |
| 100 | 6,464 | 6% | 94% | 1.47 bits |
| 111 | 7,168 | 11% | 88% | 1.23 bits |

Two phases. First the noisy outcome gradient *flattens* the policy (2.3 →
3.4 bits) — with ~70 plies per game and one ±1 at the end, the credit
assignment per move is mostly noise, and noise rounds a policy. Then the
policy locks into the sharpest self-consistent line it can find: **it
plays the same position the same way from both sides of the board**, and
the games end in repetition draws — the terminations are dominated by
threefold repetition, white wins fall to 3%, and with every reward ≈ 0
the gradient dies. A policy playing itself is a fixed-point hunt, and
the repetition draw is an attractor no third party ever disturbs.

This is a *structural* failure, not a tuning one, and it has famous
company: AlphaGo's RL phase needed an **opponent pool** (playing past
checkpoints) precisely to break the self-play symmetry; AlphaZero's
inputs include the repetition count as a visible plane — the rule that
killed our v1 is literally *given* to AlphaZero, while our model must
infer it from its own transcript. We kept the collapse record
(`results/rl/big-g10M-rl-collapse.json`) rather than delete it: it is
the honest first arm of the study.

---

## 3. v2: the flattening — an entropy bonus is a blunt instrument

v2 added the two standard fixes: a 5,000-opening pool (no self-play
symmetry to lock into) and an entropy bonus of 0.01 to resist lock-in.
The collapse is gone; the terminations show real checkmates (~19%). But
the entropy bonus overpowered the policy gradient: mean entropy rose
1.9 → 4.4 bits within 50 iterations and stayed there, while the
REINFORCE loss sat near 0.01 — the bonus was *larger* than the learning
signal it was guarding.

The flattened model is destroyed by any measure:

| | pretrained | v2 after |
|---|---|---|
| held-out loss | 0.824 | **3.82** (perplexity 45) |
| vs Stockfish level 0 | 42.5 | **0.0** — all 100 games lost by checkmate |
| raw greedy move is legal | ~99% | **10%** |
| mate-in-1 find rate | 48.9% | **2.9% — below the random mover's 4%** |
| result probe | 0.417 | 0.377 |
| value probe R² | 0.598 | **0.147** |

And the damage is *homogeneous*: the value-probe site sweep, which peaks
cleanly at layer 9 in the pretrained model (0.618, declining after), is
flat at ~0.23 across all sites after v2. Nothing was installed anywhere;
the value information that imitation had built was uniformly degraded.
One ten-thousandth of a learning rate was enough: the pretrained policy
is not a robust prior to be nudged, it is the whole model, and an entropy
bonus does not know that.

---

## 4. v3: survival — and the diagnosis of the whole program

The tuned run (lr 3e-5, entropy 0.001, a 20k-opening pool) is the honest
REINFORCE attempt, and it **survives**:

| | pretrained | v3 after |
|---|---|---|
| held-out loss | 0.824 | 0.882 (0.06 nats of forgetting) |
| vs Stockfish level 0 | 42.5 | 30.5 |
| mate-in-1 find rate | 48.9% | 44.6% |
| result probe | 0.417 | 0.413 |
| value probe R² | 0.598 | **0.585** |
| board probe | 0.935 | 0.935 |

But it **installs nothing**. The training logs say why, twice over:

1. **The policy barely moved.** Entropy held flat at 1.8–2.0 bits for all
   300 iterations, and the gradient norms (4–6) were clipped to 1.0 —
   the effective step was a fifth of the nominal learning rate. The
   0.06-nat rise in held-out loss is the drift this caused: enough to
   forget a little, not enough to learn anything new.
2. **The value head was starved.** Its in-run R² never left 0. The
   targets are the game outcomes — but 78–91% of self-play games end in
   draws (most at the ply cap), because *the model plays a copy of
   itself*. Two equal players at temperature 1.0 draw; the outcome
   distribution collapses toward zero; there is almost no signal to
   regress on.

This is the diagnosis of the whole program: **outcome-only RL on a
self-playing copy of a modest model provides almost no signal.** The
pretrained model consumed 10M games of dense move supervision; the RL
runs had ~19k games whose only label is one bit-ish number at the end.
Preservation was the best available outcome — and v3 achieved it. The
hypothesis "after RL it will know who's winning" is *refuted at this
scale*, in the cleanest way we could arrange: nothing was broken, and
still nothing appeared.

---

## 5. v4: expert iteration — the bootstrap problem

The AlphaZero pivot drops the policy gradient entirely: an *expert*
plays the games, the model is trained **supervised** on the expert's
choices (distillation), and the value head regresses on outcomes. Our
expert: the model's own renormalized distribution prunes and orders (top
8 moves), each candidate is pushed and scored — exact mate/stalemate at
the horizon, otherwise material + 3 pawns × the value head's prediction —
plus a PUCT-style prior bonus, with the move drawn at temperature 0.5.
Nothing to collapse, nothing to flatten: if the expert is good, the loop
compounds.

The expert was not good. The value head starts at zero ("always draw"),
so at iteration 0 the expert is a **material-greedy** player — strictly
weaker than the pretrained policy it is supposed to teach. The logs show
the consequence:

| iteration | override rate | distill loss | entropy | checkmate share |
|---|---|---|---|---|
| 0 | 63% | 3.07 | 1.84 | 18.8% |
| 50 | 71% | 2.14 | 3.00 | 12.5% |
| 100 | 67% | 1.83 | 2.62 | **3.1%** |
| 300 | 66% | 1.75 | 2.55 | 6.2% |

Three readings:

- **The override rate never fell.** In a healthy expert-iteration loop
  the apprentice absorbs the expert and the override rate declines; here
  it stayed flat at ~0.66 — the search kept overruling the policy because
  its scores came from material and noise, not from a learned value.
- **The distillation succeeded — at the wrong target.** The distill loss
  fell 3.07 → 1.75: the model faithfully learned to play like its
  expert. The expert's games tell on it: as training progressed the
  self-play games stopped ending in checkmates (19% → 3%) and started
  ending in **insufficient-material draws** (up to 12.5%) — the signature
  of material greed, trading everything off the board and then
  realizing no one can mate.
- **The damage shows in every after-measurement:** held-out loss 2.73
  (perplexity 15), 0.5 vs Stockfish level 0, raw-greedy legality 50%,
  mate-in-1 find 21.1%, value probe R² 0.281. Even its duels against the
  *greedy mover* end 26% in repetition draws — the distilled style has
  the same self-play smell as v1, inherited from an expert that never
  knew what a pawn is worth *long-term*.

The fix is known, cheap, and diagnostic: the pretrained trunk already
supports a linear value read at R² 0.598 — fit the value head **offline**
on Stockfish evaluations of dataset positions before the loop starts,
and the expert becomes *policy + a real value function* from iteration
0. That run (v5) is the natural continuation of this report.

---

## 6. The mating move: a behavioral lens on all of it

Puzzles need no setup here: every decisive game passes through mate-in-1
and mate-in-2 positions *inside the held-out games, transcripts
attached* — the model's only interface. `scripts/mates.py` scans the
validation games (mate-in-1 detection is exact, by python-chess), hands
the model the prefix, and asks for the mating move.

| model | mate-in-1 find (random: 4.0%) | mass on the unique mate |
|---|---|---|
| base (0.8M) | 11.0% | 0.05 |
| big-g10M (38M) | 48.9% | 0.28 |
| w768l14-g10M (99M) | **51.8%** | 0.33 |
| v2 | **2.9%** | 0.02 |
| v3 | 44.6% | 0.30 |
| v4 | 21.1% | 0.15 |

Three findings:

1. **Mate-finding is a scale skill.** 11% → 49% → 52% with parameters.
   The 99M model's raw two-step greedy (no legal restriction) finds 50.9%
   of mates — its unrestricted argmax move is the mating move about half
   the time.
2. **It tracks general move agreement, not reward.** The 99M agrees with
   the human move 48% of the time and finds the mate 52%: to the imitator,
   the mating move is simply *the most predictable move of the game* —
   nothing in its training says it is *good*. The phase breakdown agrees:
   it finds 76.5% of mate-in-1s in the opening (where the theory lines are
   sharp), 52.8% in the middlegame, 51.3% late. And with Stockfish as the
   judge, it stays on a mate-in-2 path in **55.2%** of positions against
   a random mover's 6.2% — it does not merely fall over the finish line,
   it often keeps the kill alive one move early.
3. **It is fragile under RL, tracking the policy's entropy.** Flattened
   v2 (4.4 bits) loses the skill *entirely* — below random, mass 0.02;
   the distillation damage of v4 takes half of it; the stable v3 (1.8
   bits) keeps it. The mating skill is not protected by being useful —
   the model never knew it was useful.

---

## 7. The scaling law held its test

The same night, the 38M model was trained on 20M games — twice beyond
the last fitted point of the law L(D) = 0.778 + 0.158·D^−0.53 (fitted on
the 1M, 5M and 10M runs). **Prediction: 0.810. Measurement: 0.8058** —
right to within 0.004 nats, the same margin by which the 99M model beat
its own prediction (0.816 predicted, 0.811 measured). Two for two, the
fitted laws of this repository extrapolate honestly. The gain is real
on the board as well: 48.5 vs Stockfish level 0 (was 42.5 at 10M games)
and 31.5 vs level 1 (was 23.0).

This matters for the RL chapter: it fixes the honest division of labor.
**At this scale, data is the lever that works** — 0.02 nats and six
Stockfish points for one night of GPU — while outcome-only RL is the
lever that does not. The 66.4M-game dataset extrapolates to 0.795 for
this model; that run is worth ~12 GPU-hours and nothing in this report
argues against it.

---

## 8. Synthesis

| run | held-out loss | vs SF-l0 | mate-in-1 | result probe | value R² | verdict |
|---|---|---|---|---|---|---|
| pretrained | 0.824 | 42.5 | 0.489 | 0.417 | 0.598 | — |
| v1 REINFORCE | — | — | — | — | — | collapsed |
| v2 + entropy | 3.82 | 0.0 | 0.029 | 0.377 | 0.147 | destroyed |
| v3 tuned | 0.882 | 30.5 | 0.446 | 0.413 | 0.585 | survived, installed nothing |
| v4 expert it. | 2.73 | 0.5 | 0.211 | 0.386 | 0.281 | damaged at bootstrap |

Four attempts, one conclusion, and a path:

- **The conclusion:** outcome-only RL at ~19k self-play games does not
  install a value function in a model of this size — not by policy
  gradient (starved by draw-heavy self-play and ~70-ply credit
  assignment), not by naive search distillation (the zero-init expert
  is weaker than its apprentice). The user-facing hypothesis is
  answered: *after RL — this RL — the model does not know who is
  winning any better than before.*
- **The mechanism, precisely:** the value information AlphaZero's loop
  needs must come from somewhere denser than terminal outcomes of
  self-drawn games. AlphaZero's search manufactures that density (800
  simulations per move, every position labelled by a value that already
  knows the game); our depth-1 expert manufactured nothing — its value
  head was blind at bootstrap, so the expert defaulted to material
  greed, and distilling material greed is worse than leaving the model
  alone.
- **The path (v5):** warm-start the value head offline — fit it by
  regression on Stockfish evaluations of dataset positions (the trunk
  supports R² 0.598 of it linearly, today, for free) — then run expert
  iteration. The expert becomes policy + a real value from iteration 0;
  the override rate should *fall* as the loop compounds, and the
  before/after probes should finally move: the result probe above
  0.417, the value probe above 0.598, the mate-in-1 rate above 0.489 —
  those are the three numbers v5 must beat, and none of them moved in
  four attempts.

---

## 9. Reproducing

```bash
# on goblin (~/mistral-chesspretrain, venv in .venv, Stockfish at ~/bin/stockfish)
.venv/bin/python scripts/rl.py checkpoints/big-g10M/step-156250.pt --out results/rl/big-g10M-rl3.json \
    --name big-g10M-rl3 --iterations 300 --batch 64 --lr 3e-5 --entropy 0.001 --openings 20000   # v3
.venv/bin/python scripts/rl.py checkpoints/big-g10M/step-156250.pt --out results/rl/big-g10M-rl.json \
    --name big-g10M-rl --iterations 300 --batch 64 --entropy 0.01 --openings 5000                # v2
.venv/bin/python scripts/exit.py checkpoints/big-g10M/step-156250.pt --out results/rl/big-g10M-exit.json \
    --name big-g10M-exit --iterations 300 --batch 32                                             # v4
.venv/bin/python scripts/mates.py checkpoints/w768l14-g10M/step-156250.pt \
    --out results/interpret/w768l14-g10M-mates.json --games 5000 --mate2                        # §5
.venv/bin/python -m chesspretrain.runner checkpoints/big-g10M-rl3/step-19264.pt                 # battery
.venv/bin/python scripts/probes.py  checkpoints/big-g10M-rl3/step-19264.pt --out results/interpret/big-g10M-rl3.json
.venv/bin/python scripts/value.py   checkpoints/big-g10M-rl3/step-19264.pt --out results/interpret/big-g10M-rl3-value.json
python scripts/figures.py                                                                        # the charts
```

Charts: `figures/rl.png` (the four runs' dynamics and after-bars),
`figures/rl-value.png` (the value representation site by site, and mates
by phase), `figures/mates.png` (the find rates across models),
`figures/data-scaling.png` (the 20M test star).
