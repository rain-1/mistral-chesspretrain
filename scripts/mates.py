"""
The mating move: does the model know when it can end the game?

Checkmate puzzles are usually external data, positions from nowhere — but
every decisive game passes through mate-in-1 and mate-in-2 positions, and
our held-out games carry their transcripts with them, which is exactly the
model's only interface. So the puzzle needs no setup: replay the game,
stop one ply before the mating blow, and ask the model to move.

The questions:

- find rate: in positions where the side to move has a mating move, does
  the model play one? (Its legal-restricted greedy move, the duel
  protocol; and its raw two-step greedy move, unrestricted.) A random
  legal mover is the control: it finds the mate at rate ~1/#legal.
- the mass on the mate: when the mate is unique, the model's renormalized
  probability of playing it, over its distribution restricted to the
  legal moves.
- whether mates are special: the find rate against the model's ordinary
  move agreement (0.483 with the played move on the 99M model) — is the
  mating move just another move to the imitator?
- mate in 2 (with Stockfish): positions where the engine says the mover
  mates in 2. The model's move is judged by the engine again: does it
  stay on the mating path — the opponent, to move, mated in 1 against
  the best defense? A random mover is the control.

The positions come only from the held-out validation games. Mate-in-1
detection is exact, by python-chess: a legal move after which the
opponent is checkmated. The mate-in-2 scan is expensive (an engine call
per position), so it looks only at the final plies of the games that
ended in checkmate, where such positions cluster.

Usage:
    python scripts/mates.py CHECKPOINT --out results/interpret/NAME-mates.json
        [--games 5000] [--seed 0] [--mate2] [--engine PATH] [--device auto]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine
import torch
import torch.nn.functional as F

from chesspretrain.data import PAD, START, VOCAB_SIZE
from chesspretrain.model import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mate2", action="store_true", help="the mate-in-2 study, with Stockfish")
    parser.add_argument("--engine", default=None, help="the Stockfish path (found as in play.py when omitted)")
    parser.add_argument("--mate2-positions", type=int, default=500)
    parser.add_argument("--max-per-game", type=int, default=4)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def device_of(name):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def mating_moves(board):
    """Every legal move that checkmates the opponent, exactly."""
    mates = []
    for move in board.legal_moves:
        if not board.gives_check(move):
            continue
        board.push(move)
        if board.is_checkmate():
            mates.append(move)
        board.pop()
    return mates


def restricted_move(model, tokens, board, logits):
    """The model's move in a position, the duel protocol: the most likely
    origin among the legal ones, then the most likely destination among the
    legal ones. Returns (move, origin probabilities, the origin, and the
    destination probabilities given the origin)."""
    origins = sorted({move.from_square for move in board.legal_moves})
    origin_logprobs = F.log_softmax(logits, dim=-1)
    origin = max(origins, key=lambda square: float(origin_logprobs[square]))
    origin_mass = (origin_logprobs[origins] - origin_logprobs[origins].logsumexp(-1)).exp()

    def destination_distribution(from_square):
        if not any(move.from_square == from_square for move in board.legal_moves):
            return None
        destination_logits = next_logits(model, [tokens + [from_square]], device=DEVICE)[0]
        destinations = sorted({move.to_square for move in board.legal_moves if move.from_square == from_square})
        logprobs = F.log_softmax(destination_logits, dim=-1)
        return destinations, logprobs

    distribution = destination_distribution(origin)
    destinations, destination_logprobs = distribution
    destination = max(destinations, key=lambda square: float(destination_logprobs[square]))
    destination_mass = (destination_logprobs[destinations] - destination_logprobs[destinations].logsumexp(-1)).exp()
    promotion = chess.QUEEN if (board.piece_type_at(origin) == chess.PAWN
                                and chess.square_rank(destination) in (0, 7)) else None
    return (chess.Move(origin, destination, promotion), origin_mass, origins, destination_mass, destinations)


@torch.no_grad()
def next_logits(model, tokens, device):
    """The logits of the next token after a list of token lists (padded rows)."""
    lengths = [len(row) for row in tokens]
    width = max(lengths)
    rows = torch.full((len(tokens), width), PAD, dtype=torch.long)
    for number, row in enumerate(tokens):
        rows[number, :len(row)] = torch.tensor(row, dtype=torch.long)
    with torch.autocast("cuda" if str(device).startswith("cuda") else "cpu",
                        dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        logits = model(rows.to(device))
    index = torch.tensor(lengths, device=device) - 1
    return logits[torch.arange(len(tokens), device=device), index].float()


def main():
    global DEVICE
    args = parse_args()
    DEVICE = device_of(args.device)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.time()

    from chesspretrain.data import load_split

    model = load_checkpoint(args.checkpoint, "cpu").to(DEVICE)
    print(f"model: width {model.embedding.weight.shape[1]}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {DEVICE}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list = split["moves"]

    # the scan: every position of every game, the ones where the side to move can mate
    positions = []   # (token prefix, fen, ply, number of legal moves)
    mated_games, ended_games = [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()[:127]
        board = chess.Board()
        prefix = [START]
        found_in_game, mated = [], False
        for ply, move_uci in enumerate(moves):
            mates = mating_moves(board)
            if mates:
                found_in_game.append((list(prefix), board.fen(), ply, board.legal_moves.count()))
            move = chess.Move.from_uci(move_uci)
            board.push(move)
            prefix += [move.from_square, move.to_square]
            if board.is_checkmate():
                mated = True
                break
        positions.extend(found_in_game[:args.max_per_game])
        if mated:
            mated_games.append((list(prefix), board.fen(), moves))
        ended_games.append(game)
        if game % 1000 == 999:
            print(f"  {game + 1}/{len(moves_list)} games, {len(positions)} mate-in-1 positions, "
                  f"{len(mated_games)} ended in checkmate, {time.time() - start:.0f}s", flush=True)
    print(f"{len(positions)} mate-in-1 positions in {len(moves_list)} games, "
          f"{len(mated_games)} of them ended in checkmate, {time.time() - start:.0f}s", flush=True)

    # the model's move in every position, batched over the origin step
    rng = random.Random(args.seed)
    restricted_found = raw_found = random_found = 0
    unique_masses = []
    raw_not_a_move = 0
    by_ply = {}
    for start_ in range(0, len(positions), 256):
        batch = positions[start_:start_ + 256]
        logits = next_logits(model, [tokens for tokens, _, _, _ in batch], DEVICE)

        for row, (tokens, fen, ply, legal_count) in enumerate(batch):
            board = chess.Board(fen)
            mates = mating_moves(board)

            move, origin_mass, origins, destination_mass, destinations = \
                restricted_move(model, tokens, board, logits[row])
            restricted_found += int(move in mates)

            # the raw two-step greedy move, no restriction
            raw_origin = int(logits[row].argmax())
            if raw_origin > 63:
                raw_not_a_move += 1
            else:
                raw_dest = int(next_logits(model, [tokens + [raw_origin]], DEVICE)[0].argmax())
                raw_found += int(raw_dest < 64 and chess.Move(raw_origin, raw_dest) in mates)

            # a random legal mover
            random_found += int(rng.choice(list(board.legal_moves)) in mates)

            # the probability mass on the unique mate, renormalized over the legal moves
            if len(mates) == 1:
                mate = mates[0]
                mate_origin_prob = float(origin_mass[origins.index(mate.from_square)])
                mate_destinations = sorted({m.to_square for m in board.legal_moves
                                            if m.from_square == mate.from_square})
                mate_logits = next_logits(model, [tokens + [mate.from_square]], DEVICE)[0]
                mate_logprobs = F.log_softmax(mate_logits, dim=-1)
                mate_dest_mass = (mate_logprobs[mate_destinations]
                                  - mate_logprobs[mate_destinations].logsumexp(-1)).exp()
                unique_masses.append(mate_origin_prob * float(mate_dest_mass[mate_destinations.index(mate.to_square)]))

            bucket = "opening (plies 1-15)" if ply <= 15 else "middlegame (16-40)" if ply <= 40 else "late (41-)"
            entry = by_ply.setdefault(bucket, {"positions": 0, "found": 0})
            entry["positions"] += 1
            entry["found"] += int(move in mates)

        print(f"  {min(start_ + 256, len(positions))}/{len(positions)} positions judged, "
              f"restricted find rate {restricted_found / max(start_ + 256, 1):.3f}, "
              f"{time.time() - start:.0f}s", flush=True)

    def rate(n):
        return n / max(len(positions), 1)

    out = {"checkpoint": str(args.checkpoint), "games": len(moves_list),
           "games ending in checkmate": len(mated_games),
           "mate-in-1 positions": len(positions),
           "restricted greedy": {"find rate": rate(restricted_found)},
           "raw two-step greedy": {"find rate": rate(raw_found),
                                   "not a move": raw_not_a_move},
           "random legal mover": {"find rate": rate(random_found)},
           "unique mates": {"positions": len(unique_masses),
                            "mean mass on the mate": sum(unique_masses) / max(len(unique_masses), 1)},
           "by ply": {name: {"positions": entry["positions"],
                             "find rate": entry["found"] / max(entry["positions"], 1)}
                      for name, entry in by_ply.items()}}

    # the mate-in-2 study, with Stockfish: the last plies of the mated games only
    if args.mate2:
        from chesspretrain.play import stockfish_path

        engine_path = args.engine or stockfish_path()
        engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        mate2_positions = []
        for prefix, fen, moves in mated_games:
            if len(mate2_positions) >= args.mate2_positions:
                break
            # the last plies of the game only: mate-in-2 positions cluster where the mate lands
            board = chess.Board()
            replayed = [([START], board.fen())]
            for move_uci in moves:
                move = chess.Move.from_uci(move_uci)
                board.push(move)
                tokens = replayed[-1][0] + [move.from_square, move.to_square]
                replayed.append((tokens, board.fen()))
            mate2_in_game = []
            for tokens, fen_ in reversed(replayed[-11:]):
                if len(replayed) - 11 < 8:
                    break  # too early in the game to be interesting
                candidate = chess.Board(fen_)
                if candidate.legal_moves.count() == 0 or mating_moves(candidate):
                    continue
                analysis = engine.analyse(candidate, chess.engine.Limit(depth=12))
                if analysis["score"].relative.mate() == 2:
                    mate2_in_game.append((tokens, fen_))
                if len(mate2_in_game) >= 2:
                    break
            mate2_positions.extend(mate2_in_game[:2])
        print(f"{len(mate2_positions)} mate-in-2 positions, {time.time() - start:.0f}s", flush=True)

        stayed = random_stayed = 0
        for tokens, fen in mate2_positions:
            board = chess.Board(fen)
            logits = next_logits(model, [tokens], DEVICE)[0]
            move, *_ = restricted_move(model, tokens, board, logits)
            board.push(move)
            score = engine.analyse(board, chess.engine.Limit(depth=12))["score"].relative
            stayed += int(score.mate() == -1)  # the opponent, to move, is mated in 1

            board.pop()
            board.push(rng.choice(list(board.legal_moves)))
            score = engine.analyse(board, chess.engine.Limit(depth=12))["score"].relative
            random_stayed += int(score.mate() == -1)
        engine.quit()
        out["mate-in-2"] = {"positions": len(mate2_positions),
                            "stays on the mating path": stayed / max(len(mate2_positions), 1),
                            "random mover, stays on the path": random_stayed / max(len(mate2_positions), 1)}

    out["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"mate-in-1 find rate: restricted {out['restricted greedy']['find rate']:.3f}, "
          f"raw {out['raw two-step greedy']['find rate']:.3f}, "
          f"random {out['random legal mover']['find rate']:.3f} "
          f"(unique-mate mean mass {out['unique mates']['mean mass on the mate']:.3f})", flush=True)
    if args.mate2:
        print(f"mate-in-2 stays on path: model {out['mate-in-2']['stays on the mating path']:.3f}, "
              f"random {out['mate-in-2']['random mover, stays on the path']:.3f}", flush=True)
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
