"""
Reinforcement learning: the model plays itself, and learns from the result.

The pretrained model imitates: its objective is the next move of the game it
reads, and the game's result appears in its residual stream only as a faint
correlation (the result probe of the interpretability program reads 0.43
balanced accuracy, the value probe an R2 of 0.61). This study fine-tunes the
model by REINFORCE on the outcome of its own games — the cleanest test of
the hypothesis that RL installs the value function that imitation leaves
faint: the reward is the game result, +1 for a win, 0 for a draw, -1 for a
loss, from the point of view of the side that moved.

The loop, one iteration:

- self-play: a batch of games played all at once, both sides by the model,
  every move drawn from the model's own distribution restricted to the legal
  moves (the same restriction the duels use), at a sampling temperature;
- the value head: a single linear map from the final residual stream to the
  game value, zero-initialized (it starts as "always draw"), trained by
  regression on the outcome, and used as the REINFORCE baseline — the
  policy gradient is weighted by the advantage, the outcome minus the head's
  prediction;
- the loss, one pass over the batch of games, like a pretraining step: the
  played tokens weighted by their advantage, plus the value regression, plus
  an optional entropy bonus on the restricted distributions.

The perspective is the side to move everywhere, as in the probes. Games that
reach the ply cap are scored as draws. Checkpoints are saved in the usual
format ({"model": ...} loads with load_checkpoint), with the value head
beside them as "value".

Usage:
    python scripts/rl.py CHECKPOINT --out results/rl/NAME.json --name NAME
        [--iterations 200] [--batch 64] [--lr 1e-4] [--temperature 1.0]
        [--value-coef 1.0] [--entropy 0.0] [--seed 0] [--device auto]
"""

import argparse
import json
import math
import time
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

from chesspretrain.data import MAX_PLIES, PAD, START
from chesspretrain.model import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True, help="the run: checkpoints/<name>/step-<n>.pt")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--batch", type=int, default=64, help="games per iteration")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--entropy", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--openings", type=int, default=0,
                        help="the pool of real-game opening prefixes self-play starts from (0 = from the initial position)")
    parser.add_argument("--opening-max-ply", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def device_of(name):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def autocast(device):
    return torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu",
                          dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))


def to_move(board, origin, destination):
    promotion = chess.QUEEN if (board.piece_type_at(origin) == chess.PAWN
                                and chess.square_rank(destination) in (0, 7)) else None
    return chess.Move(origin, destination, promotion)


def _restricted_choice(logits, squares, temperature):
    """A draw from the model's renormalized distribution over the given squares."""
    values = logits[squares]
    if temperature <= 0:
        return squares[int(values.argmax())]
    logprobs = F.log_softmax(values / temperature, dim=-1)
    return squares[int(torch.multinomial(logprobs.exp(), 1))]


def _result(board):
    """+1 white won, -1 black won, 0 drawn (including the ply cap)."""
    result = board.result()
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    return 0.0


def _forward_rows(model, tokens, device):
    """The padded rows of a list of token lists, and the logits at each row's end."""
    lengths = [len(row) for row in tokens]
    width = max(lengths)
    rows = torch.full((len(tokens), width), PAD, dtype=torch.long)
    for number, row in enumerate(tokens):
        rows[number, :len(row)] = torch.tensor(row, dtype=torch.long)
    with autocast(device):
        logits = model(rows.to(device))
    return logits.float(), torch.tensor(lengths, device=device) - 1


@torch.no_grad()
def self_play(model, count, temperature, device, openings=None):
    """A batch of games, played all at once, the model against itself.

    With an opening pool, every game starts from a random real-game opening
    prefix: the model plays both sides, so a deterministic policy would
    always walk the same lines into repetition draws — diverse openings are
    what keeps the games (and the gradient) varied.

    Returns the games as token lists, per ply the chosen tokens, the legal
    sets they were drawn from and the side that moved, the results, and the
    termination reason of every game.
    """
    import random

    boards, tokens, plies = [], [], []
    results = [None] * count
    terminations = {}

    def fresh_game():
        """A board and its token prefix: a random opening, or the initial position."""
        while True:
            opening = random.choice(openings) if openings else None
            board = chess.Board()
            for move in (opening["moves"] if opening else []):
                board.push(move)
            if not board.is_game_over():
                return board, list(opening["tokens"]) if opening else [START]

    for game in range(count):
        board, prefix = fresh_game()
        boards.append(board)
        tokens.append(prefix)
        plies.append([])

    active = list(range(count))

    while active:
        # the origin of every active game's next move
        logits, index = _forward_rows(model, [tokens[game] for game in active], device)
        for row, game in enumerate(active):
            board = boards[game]
            origins = sorted({move.from_square for move in board.legal_moves})
            origin = _restricted_choice(logits[row, index[row]], origins, temperature)
            tokens[game].append(origin)
            plies[game].append([origin, None, origins, None, int(not board.turn)])

        # the destination, given the origin
        logits, index = _forward_rows(model, [tokens[game] for game in active], device)
        finished = []
        for row, game in enumerate(active):
            board = boards[game]
            origin, _, origins, _, side = plies[game][-1]
            destinations = sorted({move.to_square for move in board.legal_moves if move.from_square == origin})
            destination = _restricted_choice(logits[row, index[row]], destinations, temperature)
            tokens[game].append(destination)
            plies[game][-1][1] = destination
            plies[game][-1][3] = destinations
            board.push(to_move(board, origin, destination))
            if board.is_game_over() or len(board.move_stack) >= MAX_PLIES:
                outcome = board.outcome()
                if outcome is None:
                    reason = "ply cap"
                else:
                    reason = outcome.termination.name
                terminations[reason] = terminations.get(reason, 0) + 1
                results[game] = _result(board)
                finished.append(game)
        active = [game for game in active if game not in set(finished)]

    return tokens, plies, results, terminations


def opening_pool(count, max_ply, seed):
    """A pool of opening prefixes from the *training* split (never the
    validation games the probes are held out on): a random number of plies of
    a real game, as tokens and as a list of moves."""
    import random

    from chesspretrain.data import encode, load_split

    rng = random.Random(seed)
    pool = []
    for moves in load_split("train", count)["moves"]:
        moves = moves.split()
        if not moves:
            continue
        prefix = moves[:rng.randint(1, max_ply)]
        pool.append({"tokens": encode(prefix), "moves": [chess.Move.from_uci(m) for m in prefix]})
    return pool


def build_batch(tokens, plies, results, device):
    """The training tensors: the padded rows, and one entry per ply with the
    chosen tokens, the legal sets, and the outcome for the side that moved."""
    count = len(tokens)
    width = max(len(row) for row in tokens)
    rows = torch.full((count, width), PAD, dtype=torch.long)
    for game, row in enumerate(tokens):
        rows[game, :len(row)] = torch.tensor(row, dtype=torch.long)

    entries = []  # (game, read position, origin, destination, origins, destinations, z from the mover's view)
    for game in range(count):
        outcome = results[game] if results[game] is not None else 0.0
        offset = len(tokens[game]) - 1 - 2 * len(plies[game])  # the opening prefix, in read positions
        for ply, (origin, destination, origins, destinations, side) in enumerate(plies[game]):
            z = outcome if side == 0 else -outcome
            entries.append((game, offset + 2 * ply, origin, destination, origins, destinations, z))
    return rows.to(device), entries


def loss_and_step(model, value_head, rows, entries, optimizer, lr, value_coef, entropy_coef):
    """The REINFORCE step: one forward over the batch of games, the played
    tokens weighted by their advantage, plus the value regression and the
    entropy bonus. The baseline is detached: the value head learns, the
    policy does not chase it."""
    x = model.embedding(rows)
    for layer in model.layers:
        x = layer(x)
    residual = model.final_norm(x)
    logits = model.unembedding(residual)
    values = value_head(residual).squeeze(-1)          # (games, length)
    logprobs = F.log_softmax(logits, dim=-1)

    games = torch.tensor([entry[0] for entry in entries], device=rows.device)
    positions = torch.tensor([entry[1] for entry in entries], device=rows.device)
    outcomes = torch.tensor([entry[6] for entry in entries], device=rows.device, dtype=torch.float32)
    baselines = values[games, positions]
    advantages = outcomes - baselines.detach()

    policy, entropies = [], []
    for (game, position, origin, destination, origins, destinations, z), advantage in zip(entries, advantages):
        origin_lp = logprobs[game, position, origins] - logprobs[game, position, origins].logsumexp(-1)
        destination_lp = logprobs[game, position + 1, destinations] - \
            logprobs[game, position + 1, destinations].logsumexp(-1)
        policy.append(-advantage * (origin_lp[origins.index(origin)] + destination_lp[destinations.index(destination)]))
        entropies.append(-(origin_lp.exp() * origin_lp).sum() - (destination_lp.exp() * destination_lp).sum())
    policy_loss = torch.stack(policy).mean()
    entropy_loss = torch.stack(entropies).mean()
    value_loss = F.mse_loss(baselines, outcomes)

    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_loss
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(value_head.parameters()), 1.0)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    optimizer.zero_grad()

    with torch.no_grad():
        variance = outcomes.var()
        value_r2 = (1 - value_loss / variance).item() if variance > 0 else 0.0
    return {"policy loss": policy_loss.item(), "value loss": value_loss.item(),
            "value r2": value_r2, "entropy (bits)": entropy_loss.item() / math.log(2),
            "mean advantage": advantages.mean().item(), "grad norm": float(grad_norm)}


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.manual_seed(args.seed)
    import random as _random
    _random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.time()

    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    width = model.embedding.weight.shape[1]
    value_head = torch.nn.Linear(width, 1).to(device)
    torch.nn.init.zeros_(value_head.weight)
    torch.nn.init.zeros_(value_head.bias)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(value_head.parameters()),
                                  lr=args.lr, weight_decay=0.0)
    print(f"model: width {width}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {device}", flush=True)
    print(f"RL: {args.iterations} iterations of {args.batch} self-play games, "
          f"lr {args.lr}, temperature {args.temperature}", flush=True)

    out_dir = Path("checkpoints") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = {"checkpoint": str(args.checkpoint), "iterations": [], "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}

    openings = opening_pool(args.openings, args.opening_max_ply, args.seed) if args.openings else None
    if openings:
        print(f"opening pool: {len(openings)} prefixes of up to {args.opening_max_ply} plies", flush=True)

    for iteration in range(args.iterations + 1):
        # warmup then cosine to zero, as in pretraining
        warmup = min(1.0, (iteration + 1) / max(args.warmup, 1))
        decay = 0.5 * (1 + math.cos(math.pi * min(iteration / max(args.iterations, 1), 1.0)))
        lr = args.lr * warmup * decay

        tokens, plies, results, terminations = self_play(model, args.batch, args.temperature, device, openings)
        rows, entries = build_batch(tokens, plies, results, device)
        stats = loss_and_step(model, value_head, rows, entries, optimizer,
                              lr, args.value_coef, args.entropy)

        outcomes = [r if r is not None else 0.0 for r in results]
        line = {"iteration": iteration, "pl games": (iteration + 1) * args.batch,
                "white wins": sum(1 for r in outcomes if r > 0) / len(outcomes),
                "draws": sum(1 for r in outcomes if r == 0) / len(outcomes),
                "mean length": sum(len(p) for p in plies) / len(plies),
                "terminations": {name: round(count / max(sum(terminations.values()), 1), 3)
                                 for name, count in terminations.items()},
                **stats,
                "seconds": time.time() - start}
        out["iterations"].append(line)
        print(f"step {iteration:5d} | {(iteration + 1) * args.batch:7d} games | "
              f"white {line['white wins']:.2f} draws {line['draws']:.2f} | "
              f"len {line['mean length']:.1f} | policy {stats['policy loss']:+.4f} | "
              f"value r2 {stats['value r2']:+.3f} | entropy {stats['entropy (bits)']:.2f} | "
              f"grad {stats['grad norm']:.2f} | {line['terminations']} | {line['seconds']:.0f}s", flush=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")

        if iteration % args.save_every == 0 or iteration == args.iterations:
            step = (iteration + 1) * args.batch
            torch.save({"model": model.state_dict(), "value": value_head.state_dict(), "step": step},
                       out_dir / f"step-{step}.pt")

    out["seconds"] = time.time() - start
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
