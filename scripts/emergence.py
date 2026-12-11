"""
The world model over training: when does the board become readable?

Every checkpoint of a run is probed with the same battery on the same
positions: the board (the site sweep and the best site's accuracy), the
material balance, the result, and the en passant rule — the captured pawn's
square, which no token ever names, read right after the capture. The
positions are fixed (one sampled position per game, one en passant position
per game that has one), so the curves across the checkpoints measure the
representation, not the sampling. The held-out loss on those same positions
is computed alongside, as the reference curve.

Usage:
    python scripts/emergence.py CHECKPOINT_DIR --out results/interpret/emergence-NAME.json
        [--games 12000] [--steps step-1,step-2,...]
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from probes import balanced_accuracy, capture, device_of, ridge, ridge_metrics, split_fit_inner, train_logistic
from probes2 import train_board_linear, board_predict

OCC_VALUE = [0.0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0]
PIECE_CODES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", default="", help="comma-separated step numbers; default: every checkpoint")
    return parser.parse_args()


def replay(moves, plies):
    board = chess.Board()
    for move in moves[:plies]:
        board.push(chess.Move.from_uci(move))
    occupancy = np.zeros(64, dtype=np.int64)
    for square, piece in board.piece_map().items():
        occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
    return board, occupancy


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.time()

    from chesspretrain.data import MAX_PLIES, encode_games, load_split
    from chesspretrain.model import load_checkpoint

    split = load_split("validation")[:args.games]
    moves_list = [moves.split() for moves in split["moves"]]
    games = torch.from_numpy(encode_games(split["moves"]))

    # the fixed positions: one uniform position per game, plus the en passant position
    # of every game that has one
    rng = random.Random(args.seed)
    uniform, ep_positions = [], []
    for game, moves in enumerate(moves_list):
        length = min(len(moves), MAX_PLIES)
        uniform.append((game, rng.randint(1, length)))
        board = chess.Board()
        for ply, move in enumerate(moves[:length], start=1):
            if board.is_en_passant(chess.Move.from_uci(move)):
                ep_positions.append((game, ply))
                break
            board.push(chess.Move.from_uci(move))
    positions = uniform + ep_positions
    game_ids = torch.tensor([game for game, _ in positions])
    plies = torch.tensor([ply for _, ply in positions])

    occupancies, materials, results, results_list = [], [], [], split["result"]
    ep_captured = {}
    for index, (game, ply) in enumerate(positions):
        board, occupancy = replay(moves_list[game], ply)
        occupancies.append(occupancy)
        materials.append([sum(OCC_VALUE[code] if code < 7 else -OCC_VALUE[code - 6]
                              for code in occupancy if code != 0)])
        result = results_list[game]
        side_to_move_is_white = ply % 2 == 0
        results.append(2 if result == "1/2-1/2" else
                       (0 if (result == "1-0") == side_to_move_is_white else 1))
        if index >= len(uniform):  # an en passant position: the captured pawn's square
            move = chess.Move.from_uci(moves_list[game][ply - 1])
            behind = -8 if ply % 2 == 1 else 8  # white captured when the ply is odd
            ep_captured[index] = move.to_square + behind
    occupancies = torch.stack([torch.from_numpy(o) for o in occupancies])
    materials = torch.tensor(materials, dtype=torch.float32)
    results = torch.tensor(results)
    print(f"{len(positions)} fixed positions ({len(uniform)} uniform, {len(ep_positions)} en passant), "
          f"{time.time() - start:.0f}s", flush=True)

    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    is_test = torch.tensor([int(game) in test_games for game in game_ids.tolist()])
    train_positions = torch.arange(len(uniform))[~is_test[:len(uniform)]]
    test_positions = torch.arange(len(uniform))[is_test[:len(uniform)]]
    fit_positions, inner_positions = split_fit_inner(train_positions, args.seed)

    checkpoints = sorted(args.checkpoint_dir.glob("step-*.pt"),
                         key=lambda path: int(re.search(r"step-(\d+)", path.name).group(1)))
    if args.steps:
        wanted = {f"step-{number}.pt" for number in args.steps.split(",")}
        checkpoints = [path for path in checkpoints if path.name in wanted]

    out = {"checkpoint_dir": str(args.checkpoint_dir), "positions": len(positions),
           "en passant positions": len(ep_positions), "checkpoints": {}}
    for checkpoint in checkpoints:
        step_start = time.time()
        model = load_checkpoint(checkpoint, "cpu").to(device)
        acts = capture(model, games[game_ids], 2 * plies, device).to(device)
        with torch.no_grad():
            logits = model.unembedding(model.final_norm(acts[:, -1].to(device)))
        # the held-out loss on the uniform positions: the reference curve
        targets = games[game_ids, 2 * plies + 1].clamp(max=256 - 1).to(device)
        loss = F.cross_entropy(logits[:len(uniform)], targets[:len(uniform)]).item()

        # the board probe, its site chosen on the inner split
        sweep = {}
        for site in range(max(0, acts.shape[1] - 5), acts.shape[1]):
            weight, bias = train_board_linear(acts[fit_positions, site], occupancies[fit_positions].to(device), args.seed)
            prediction = board_predict(acts[inner_positions, site], weight, bias)
            sweep[site] = (prediction == occupancies[inner_positions]).float().mean().item()
        best_site = max(sweep, key=sweep.get)
        weight, bias = train_board_linear(acts[train_positions, best_site],
                                          occupancies[train_positions].to(device), args.seed)
        board = board_predict(acts[:, best_site], weight, bias)
        board_accuracy = (board[test_positions] == occupancies[test_positions]).float().mean().item()

        # the material and the result at the same site
        ridge_weight, x_mean, y_mean = ridge(acts[train_positions, best_site],
                                             materials[train_positions].to(device), 10.0)
        material_r2, _ = ridge_metrics(acts[test_positions, best_site], materials[test_positions].to(device),
                                       ridge_weight, x_mean, y_mean)
        result_weight, result_bias = train_logistic(acts[train_positions, best_site],
                                                     results[train_positions].to(device), 3, args.seed)
        result_prediction = (acts[test_positions, best_site].to(device) @ result_weight + result_bias).argmax(1).cpu()
        result_accuracy = balanced_accuracy(result_prediction, results[test_positions], 3)

        # the en passant rule: the captured pawn's square, read right after the capture
        ep_indices = torch.tensor(sorted(ep_captured))
        ep_right = torch.tensor([board[index, ep_captured[int(index)]] == occupancies[index, ep_captured[int(index)]]
                                for index in ep_indices], dtype=torch.float32)
        ep_ghost = torch.tensor([board[index, ep_captured[int(index)]] in (1, 7)
                                and occupancies[index, ep_captured[int(index)]] == 0
                                for index in ep_indices], dtype=torch.float32)
        step = int(re.search(r"step-(\d+)", checkpoint.name).group(1))
        out["checkpoints"][step] = {
            "held-out loss": loss, "board site": best_site, "board site sweep": sweep,
            "board accuracy": board_accuracy, "material r2": material_r2,
            "result balanced accuracy": result_accuracy,
            "en passant: captured square right": ep_right.mean().item(),
            "en passant: pawn ghost rate": ep_ghost.mean().item(),
            "en passant positions": len(ep_indices),
            "seconds": time.time() - step_start,
        }
        entry = out["checkpoints"][step]
        print(f"step {step}: loss {entry['held-out loss']:.3f}, board {entry['board accuracy']:.3f} "
              f"(site {best_site}), material r2 {entry['material r2']:.3f}, "
              f"e.p. right {entry['en passant: captured square right']:.3f}, "
              f"ghost {entry['en passant: pawn ghost rate']:.3f}, "
              f"{entry['seconds']:.0f}s, {time.time() - start:.0f}s total", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")  # saved after every checkpoint

    print(f"saved {args.out} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
