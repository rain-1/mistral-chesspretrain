"""
Expert iteration: a search teaches the model, the model teaches the search.

REINFORCE hands the game's outcome to every ply and hopes the average finds
the credit: on our model it collapses (v1, repetition draws) or flattens
(v2, the entropy bonus destroying the policy). Expert iteration does what
AlphaZero does instead: an *expert* — here a shallow search, the policy
pruning and a value head scoring — plays the game, and the model is trained
*supervised* on the expert's choices. The search converts the sparse
terminal reward into a dense per-move signal; the value head is regressed
to the game outcome, and as it sharpens, the search sharpens, and the next
round's data with it.

The expert, one move of a batch of games played all at once:

- the model's distribution over the legal moves (P(origin) x P(destination
  | origin), renormalized as in the search eval), of which the top k are
  considered;
- every candidate is scored by pushing it: an immediate mate is worth MATE,
  an immediate stalemate 0, anything else the negated leaf evaluation of
  the position after it — material (pawns, side to move) plus the value
  head's outcome prediction scaled into pawns;
- the selection score adds the model's prior (a PUCT in spirit: quality
  plus a taste for what the model already likes), and the move is drawn
  from the softmax of the scores at a sampling temperature.

The training step, one pass over the batch of games like a pretraining
step: the played move's renormalized log-probability (the distillation
loss, no advantage, no entropy), plus the value regression to the outcome
at every position. Games start from random real-game opening prefixes (as
in the RL runs). The perspective is the side to move everywhere.

Usage:
    python scripts/exit.py CHECKPOINT --out results/rl/NAME.json --name NAME
        [--iterations 300] [--batch 32] [--top-k 8] [--leaf-w 3.0] [--prior-c 1.0]
        [--temperature 0.5] [--lr 3e-5] [--value-coef 1.0] [--openings 20000]
        [--seed 0] [--device auto]
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

from chesspretrain.data import MAX_PLIES, PAD, START
from chesspretrain.model import load_checkpoint

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
MATE = 100_000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32, help="games per iteration")
    parser.add_argument("--top-k", type=int, default=8, help="candidate moves the search considers")
    parser.add_argument("--leaf-w", type=float, default=3.0, help="pawns per unit of value-head prediction")
    parser.add_argument("--prior-c", type=float, default=1.0, help="pawns per unit of policy prior (PUCT)")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--openings", type=int, default=20_000)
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


def _result(board):
    result = board.result()
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    return 0.0


def material(board):
    """The material balance of the position, from the point of view of the side to move."""
    balance = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES.get(piece.piece_type, 0)
        balance += value if piece.color == board.turn else -value
    return balance


@torch.no_grad()
def forward_rows(model, value_head, rows, index, device):
    """The logits of the next token and the value-head prediction, at one
    read position per row. rows: (n, length), index: (n,) of read positions."""
    with autocast(device):
        x = model.embedding(rows)
        for layer in model.layers:
            x = layer(x)
        residual = model.final_norm(x)
        logits = model.unembedding(residual).float()
        values = value_head(residual).squeeze(-1).float()
    read = torch.arange(len(rows), device=device)
    return logits[read, index], values[read, index]


def padded_rows(token_lists, device):
    """The padded rows of a list of token lists, and the read index of each row's end."""
    lengths = [len(row) for row in token_lists]
    width = max(lengths)
    rows = torch.full((len(token_lists), width), PAD, dtype=torch.long)
    for number, row in enumerate(token_lists):
        rows[number, :len(row)] = torch.tensor(row, dtype=torch.long)
    return rows.to(device), torch.tensor(lengths, device=device) - 1


@torch.no_grad()
def expert_self_play(model, value_head, count, args, openings, device):
    """A batch of games played by the search, step-synchronous.

    Returns the games' token lists, per ply the expert's move and its legal
    sets, the results, the termination reasons, and how often the search
    overrode the model's own first choice (the signal the loop distills).
    """
    boards, tokens, plies = [], [], []
    results = [None] * count
    terminations, overrides, total_moves = {}, 0, 0

    def fresh_game():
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
        # 1. the model's renormalized distribution over the legal moves, per active game
        rows, index = padded_rows([tokens[game] for game in active], device)
        logits, _ = forward_rows(model, value_head, rows, index, device)
        candidates = []   # (row, game, [(move, prior)] of the top k, the policy's first choice)
        for row, game in enumerate(active):
            board = boards[game]
            legal = [move for move in board.legal_moves if move.promotion in (None, chess.QUEEN)]
            origins = sorted({move.from_square for move in legal})
            child_rows, child_index = padded_rows([tokens[game] + [origin] for origin in origins], device)
            destination_logits, _ = forward_rows(model, value_head, child_rows, child_index, device)
            origin_probs = F.softmax(logits[row], dim=-1)
            scores = []
            for number, origin in enumerate(origins):
                destination_probs = F.softmax(destination_logits[number], dim=-1)
                for move in legal:
                    if move.from_square == origin:
                        scores.append((move, float(origin_probs[origin]) * float(destination_probs[move.to_square])))
            total = sum(score for _, score in scores) or 1.0
            scores = [(move, score / total) for move, score in scores]
            scores.sort(key=lambda pair: -pair[1])
            candidates.append((row, game, scores[:args.top_k], scores[0][0]))

        # 2. every candidate is pushed and scored: mate, stalemate, or material + value head
        flat = []   # (row, game, move, prior, board after the move)
        for row, game, top, _ in candidates:
            for move, prior in top:
                board = boards[game].copy(stack=False)
                board.push(move)
                flat.append((row, game, move, prior, board))
        rows2, index2 = padded_rows([tokens[game] + [move.from_square, move.to_square]
                                     for _, game, move, _, _ in flat], device)
        _, child_values = forward_rows(model, value_head, rows2, index2, device)
        scored = []   # (row, game, move, selection score, prior bonus folded in)
        for number, (row, game, move, prior, board) in enumerate(flat):
            if board.is_checkmate():
                score = MATE
            elif board.is_game_over():   # stalemate, insufficient material: a draw
                score = 0.0
            else:
                score = -(material(board) + args.leaf_w * float(child_values[number]))
            scored.append((row, game, move, score + args.prior_c * prior))

        # 3. selection, per game, drawn from the softmax of the scores at the temperature
        by_game = {}
        for row, game, move, selection in scored:
            by_game.setdefault((row, game), []).append((move, selection))
        picks = []
        for (row, game), entries_ in by_game.items():
            selection = torch.tensor([value for _, value in entries_])
            weights = F.softmax(selection / args.temperature, dim=-1)
            picks.append((row, game, entries_[int(torch.multinomial(weights, 1))][0]))
        picked = {(row, game): move for row, game, move in picks}
        overrides += sum(1 for row, game, _, first in candidates if picked[(row, game)] != first)

        finished = []
        for row, game, move in picks:
            board = boards[game]
            origin, destination = move.from_square, move.to_square
            legal = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
            origins = sorted({m.from_square for m in legal})
            destinations = sorted({m.to_square for m in legal if m.from_square == origin})
            tokens[game] += [origin, destination]
            plies[game].append((origin, destination, origins, destinations, int(not board.turn)))
            board.push(move)
            total_moves += 1
            if board.is_game_over() or len(board.move_stack) >= MAX_PLIES:
                outcome = board.outcome()
                reason = outcome.termination.name if outcome is not None else "ply cap"
                terminations[reason] = terminations.get(reason, 0) + 1
                results[game] = _result(board)
                finished.append(game)
        active = [game for game in active if game not in set(finished)]

    return tokens, plies, results, terminations, overrides, total_moves


def opening_pool(count, max_ply, seed):
    rng = random.Random(seed)
    from chesspretrain.data import encode, load_split
    pool = []
    for moves in load_split("train", count)["moves"]:
        moves = moves.split()
        if not moves:
            continue
        prefix = moves[:rng.randint(1, max_ply)]
        pool.append({"tokens": encode(prefix), "moves": [chess.Move.from_uci(m) for m in prefix]})
    return pool


def build_batch(tokens, plies, results, device):
    count = len(tokens)
    width = max(len(row) for row in tokens)
    rows = torch.full((count, width), PAD, dtype=torch.long)
    for game, row in enumerate(tokens):
        rows[game, :len(row)] = torch.tensor(row, dtype=torch.long)

    entries = []  # (game, read position, origin, destination, origins, destinations, z)
    for game in range(count):
        outcome = results[game] if results[game] is not None else 0.0
        offset = len(tokens[game]) - 1 - 2 * len(plies[game])
        for ply, (origin, destination, origins, destinations, side) in enumerate(plies[game]):
            z = outcome if side == 0 else -outcome
            entries.append((game, offset + 2 * ply, origin, destination, origins, destinations, z))
    return rows.to(device), entries


def loss_and_step(model, value_head, rows, entries, optimizer, lr, value_coef):
    """The distillation loss (the expert's move, renormalized over the legal
    moves) plus the value regression, one pass over the batch of games."""
    x = model.embedding(rows)
    for layer in model.layers:
        x = layer(x)
    residual = model.final_norm(x)
    logits = model.unembedding(residual)
    values = value_head(residual).squeeze(-1)
    logprobs = F.log_softmax(logits, dim=-1)

    games = torch.tensor([entry[0] for entry in entries], device=rows.device)
    positions = torch.tensor([entry[1] for entry in entries], device=rows.device)
    outcomes = torch.tensor([entry[6] for entry in entries], device=rows.device, dtype=torch.float32)
    baselines = values[games, positions]

    distillation, entropies = [], []
    for game, position, origin, destination, origins, destinations, z in entries:
        origin_lp = logprobs[game, position, origins] - logprobs[game, position, origins].logsumexp(-1)
        destination_lp = logprobs[game, position + 1, destinations] - \
            logprobs[game, position + 1, destinations].logsumexp(-1)
        distillation.append(-(origin_lp[origins.index(origin)] + destination_lp[destinations.index(destination)]))
        entropies.append(-(origin_lp.exp() * origin_lp).sum() - (destination_lp.exp() * destination_lp).sum())
    policy_loss = torch.stack(distillation).mean()
    value_loss = F.mse_loss(baselines, outcomes)

    loss = policy_loss + value_coef * value_loss
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(value_head.parameters()), 1.0)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    optimizer.zero_grad()

    with torch.no_grad():
        variance = outcomes.var()
        value_r2 = (1 - value_loss / variance).item() if variance > 0 else 0.0
    return {"distillation loss": policy_loss.item(), "value loss": value_loss.item(),
            "value r2": value_r2, "entropy (bits)": torch.stack(entropies).mean().item() / math.log(2),
            "grad norm": float(grad_norm)}


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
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

    openings = opening_pool(args.openings, args.opening_max_ply, args.seed) if args.openings else None
    if openings:
        print(f"opening pool: {len(openings)} prefixes of up to {args.opening_max_ply} plies", flush=True)

    out_dir = Path("checkpoints") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = {"checkpoint": str(args.checkpoint), "iterations": [],
           "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}

    for iteration in range(args.iterations + 1):
        warmup = min(1.0, (iteration + 1) / max(args.warmup, 1))
        decay = 0.5 * (1 + math.cos(math.pi * min(iteration / max(args.iterations, 1), 1.0)))
        lr = args.lr * warmup * decay

        tokens, plies, results, terminations, overrides, total_moves = \
            expert_self_play(model, value_head, args.batch, args, openings, device)
        rows, entries = build_batch(tokens, plies, results, device)
        stats = loss_and_step(model, value_head, rows, entries, optimizer, lr, args.value_coef)

        outcomes = [r if r is not None else 0.0 for r in results]
        line = {"iteration": iteration, "pl games": (iteration + 1) * args.batch,
                "white wins": sum(1 for r in outcomes if r > 0) / len(outcomes),
                "draws": sum(1 for r in outcomes if r == 0) / len(outcomes),
                "mean length": sum(len(p) for p in plies) / len(plies),
                "search overrode the policy": overrides / max(total_moves, 1),
                "terminations": {name: round(count / max(sum(terminations.values()), 1), 3)
                                 for name, count in terminations.items()},
                **stats,
                "seconds": time.time() - start}
        out["iterations"].append(line)
        print(f"step {iteration:5d} | {(iteration + 1) * args.batch:7d} games | "
              f"white {line['white wins']:.2f} draws {line['draws']:.2f} | "
              f"len {line['mean length']:.1f} | override {line['search overrode the policy']:.3f} | "
              f"distill {stats['distillation loss']:.4f} | value r2 {stats['value r2']:+.3f} | "
              f"entropy {stats['entropy (bits)']:.2f} | {line['terminations']} | {line['seconds']:.0f}s", flush=True)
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
