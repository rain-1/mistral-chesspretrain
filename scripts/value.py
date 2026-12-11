"""
The value probe: does the model know who is winning, positionally?

The result probe of §6 reads the *outcome* of the game at 0.425 — weak. But
the outcome is a noisy coin, half decided after the probed position. This
study asks the sharper question with a ground truth: can the residual
stream read *Stockfish's evaluation of the position*? — the model's sense
of who is winning, measured against the strongest reference we have.

The baselines separate "knowing the board" from "knowing the position":
the same probes are trained on the material balance alone, and on the raw
board occupancy (a one-hot of the 64x13 occupants), both linear and as a
two-layer MLP. If the residual stream reads the evaluation better than the
raw board does, the model encodes *positional* facts — threats, structure,
king safety — beyond the pieces' locations.

Usage:
    python scripts/value.py CHECKPOINT --out results/interpret/NAME-value.json [--games 10000]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from probes import capture, device_of, ridge, ridge_metrics, split_fit_inner
from probes2 import train_mlp

OCC_VALUE = [0.0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--movetime", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.time()

    from chesspretrain.data import MAX_PLIES, encode_games, load_split
    from chesspretrain.model import load_checkpoint
    from chesspretrain.play import stockfish_path

    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    print(f"model: width {model.embedding.weight.shape[1]}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {device}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list = split["moves"]
    games = torch.from_numpy(encode_games(moves_list))

    rng = random.Random(args.seed)
    game_ids, plies = [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()
        game_ids.append(game)
        plies.append(rng.randint(1, min(len(moves), MAX_PLIES)))
    game_ids, plies = torch.tensor(game_ids), torch.tensor(plies)
    print(f"{len(game_ids)} positions, {time.time() - start:.0f}s", flush=True)

    # the labels: Stockfish's evaluation of every probed position, from the point of
    # view of the side to move, in centipawns, clipped at 15 pawns
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path())
    boards, evaluations = [], []
    for game, ply in zip(game_ids.tolist(), plies.tolist()):
        board = chess.Board()
        for move in moves_list[game].split()[:ply]:
            board.push(chess.Move.from_uci(move))
        boards.append(board)
        if board.is_game_over():
            evaluations.append(0.0)
            continue
        analysis = engine.analyse(board, chess.engine.Limit(depth=args.depth, time=args.movetime))
        score = analysis["score"].pov(board.turn).score(mate_score=1500)
        evaluations.append(max(-1500.0, min(1500.0, float(score))) / 100.0)  # in pawns
    engine.quit()
    values = torch.tensor(evaluations, dtype=torch.float32)
    print(f"stockfish: {len(boards)} positions evaluated, mean {values.mean():.2f} pawns, "
          f"{time.time() - start:.0f}s", flush=True)

    acts = capture(model, games[game_ids], 2 * plies, device).to(device)
    print(f"captured: {tuple(acts.shape)}, {time.time() - start:.0f}s", flush=True)

    # the baselines' features: the material, and the raw occupancy one-hot
    occupancies = []
    for board in boards:
        occupancy = np.zeros(64, dtype=np.int64)
        for square, piece in board.piece_map().items():
            occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
        occupancies.append(occupancy)
    occupancies = torch.stack([torch.from_numpy(o) for o in occupancies])
    # every feature is written from the point of view of the side to move — the same
    # perspective as the evaluation — with the turn as an explicit column
    materials = (torch.nn.functional.one_hot(occupancies, 13).float()
                 @ torch.tensor(OCC_VALUE)).sum(1)
    side_white = plies % 2 == 0
    materials = materials * torch.where(side_white, 1.0, -1.0)
    turn = torch.where(side_white, 1.0, -1.0)[:, None]
    occupancy_features = torch.cat([torch.nn.functional.one_hot(occupancies, 13).float()
                                    .reshape(len(boards), -1), turn], dim=1)

    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    is_test = torch.tensor([int(game) in test_games for game in game_ids.tolist()])
    train_positions = torch.arange(len(game_ids))[~is_test]
    test_positions = torch.arange(len(game_ids))[is_test]
    fit_positions, inner_positions = split_fit_inner(train_positions, args.seed)

    def r2_of(features, kind, lam=10.0, hidden=256, epochs=60):
        """R2 of a ridge (or a two-layer MLP) on the given features, trained on the
        train games, tested on the test games."""
        if kind == "ridge":
            weight, x_mean, y_mean = ridge(features[train_positions].to(device), values[train_positions, None].to(device), lam)
            return ridge_metrics(features[test_positions].to(device), values[test_positions, None].to(device),
                                weight, x_mean, y_mean)[0]
        predict = train_mlp(features[train_positions].to(device), values[train_positions].to(device),
                           1, "regress", hidden, epochs, seed=args.seed)
        prediction = predict(features[test_positions].to(device)).to(device)
        truth = values[test_positions].to(device)
        sse = ((prediction - truth) ** 2).sum().item()
        sst = ((truth - truth.mean()) ** 2).sum().item()
        return 1 - sse / sst

    sweep = {}
    for site in range(max(0, acts.shape[1] - 5), acts.shape[1]):
        weight, x_mean, y_mean = ridge(acts[fit_positions, site], values[fit_positions, None].to(device), 10.0)
        sweep[site] = ridge_metrics(acts[inner_positions, site], values[inner_positions, None].to(device),
                                    weight, x_mean, y_mean)[0]
    best_site = max(sweep, key=sweep.get)

    out = {"checkpoint": str(args.checkpoint), "positions": len(game_ids),
           "stockfish": {"depth": args.depth, "movetime": args.movetime,
                          "mean evaluation (pawns)": values.mean().item(),
                          "decisive (|eval| >= 1.5 pawns)": (values.abs() >= 1.5).float().mean().item()},
           "residual site sweep": sweep, "best site": best_site,
           "r2": {
               "material (side to move), linear": r2_of(materials[:, None], "ridge"),
               "material (side to move), mlp": r2_of(materials[:, None], "mlp"),
               "board occupancy, linear": r2_of(occupancy_features, "ridge"),
               "board occupancy, mlp": r2_of(occupancy_features, "mlp"),
               "residual stream, linear": r2_of(acts[:, best_site], "ridge"),
               "residual stream, mlp": r2_of(acts[:, best_site], "mlp"),
               "occupancy + material, linear": r2_of(
                   torch.cat([occupancy_features, materials[:, None]], dim=1), "ridge"),
               "residual + material, linear": r2_of(
                   torch.cat([acts[:, best_site].cpu(), materials[:, None]], dim=1), "ridge"),
           },
           "seconds": time.time() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for name, value in out["r2"].items():
        print(f"  {name}: {value:+.3f}", flush=True)
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
