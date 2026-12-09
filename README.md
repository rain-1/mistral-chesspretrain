# chesspretrain

Held-out evaluation suite for tiny language models pretrained on chess games, in
the setup of the blog series *Learning to pretrain with chess (when you're GPU
poor)*: models trained on [dlouapre/smolchess](https://huggingface.co/datasets/dlouapre/smolchess)
(Lichess games in UCI notation), with a 67-token tokenizer — the 64 squares,
plus start, end and padding; a move is its origin square then its destination
square.

The suite loads checkpoints in the smolchess format (`{"model": state_dict,
"step": ...}` — a bare state_dict works too; the width and the number of layers
are read from the weights) and runs an array of evaluations on the held-out
games. The 50,000 validation games are the held-out set; the 298,826 strong games
(both players rated 2200 or more) are a second opinion.

## The evaluations

| Eval | Question it answers |
|---|---|
| `loss` | Pretraining loss and perplexity on the held-out games (validation, and strong). |
| `legality` | Before every move of the held-out games, is the greedy move a legal chess move? And is it the move that was played (move agreement)? |
| `valid_uci` | Is the model producing valid UCI notation? In free play against a random mover (no legality correction), and teacher-forced: do its greedy predictions come out as square pairs? |
| `duels` | Can the model beat a low-skill bot? A ladder: a random mover, a greedy mover (one-move lookahead), and Stockfish at Skill Level 0 when it is installed. 100 games each, alternating colors. |
| `compression` | Compressive power on held-out games: the model drives an arithmetic coder; its bits per game against uniform, order-0, gzip of the UCI text and gzip of the token bytes. |
| `calibration` | Is the model certain where only one move is possible, and uncertain where many are? Entropy and max-probability bucketed by the number of legal moves; Spearman correlation; and on forced positions, does it predicts the move that must be played? |
| `openings` | Is the perplexity of the common openings much lower than other sequences? Per-ply loss curve, first/middle/last plies, and a per-opening table (ECO codes, top 25). |

## Usage

```bash
uv sync   # or: pip install -e ".[dev]" in a venv

python -m chesspretrain.runner model.pt                       # everything, default settings
python -m chesspretrain.runner model.pt --evals loss,duels    # a subset
python -m chesspretrain.runner a.pt b.pt c.pt --out results   # several checkpoints, side by side
```

Results land in `results/<checkpoint>/<eval>.json` (skipped when they exist,
`--force` to rerun) plus a `summary.json`, and a one-line summary per eval is
printed. Sensible knobs: `--loss-games`, `--probe-games`, `--free-games`,
`--play-games`, `--compression-games`, `--openings-games`, `--seed`.

A quick end-to-end check on a random-init model (downloads the validation split):

```bash
python scripts/smoke.py
```

Unit tests: `pytest` (the tokenizer and legality plumbing; `tests/test_integration.py`
additionally exercises the full suite on real games).

## Notes

- The tokenizer, the model and the teacher-forced legality protocol follow the
  [smolchess repository](https://github.com/scienceetonnante/smolchess) (MIT,
  David Louapre), so the numbers compare with the blog's.
- Duels against Stockfish need `stockfish` on the PATH; without it, games that
  reach the 127-ply length limit are scored as draws, and the Stockfish rung is
  skipped.
- Promotions are always to a queen (the dataset has no underpromotions, and the
  tokenizer cannot write one): a pawn reaching the last rank is a queen.
