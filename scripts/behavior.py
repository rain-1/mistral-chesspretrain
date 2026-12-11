"""
Behavior meets representation: do board misreadings cause illegal moves?

The model plays 99.6% legal when its moves are restricted to the legal ones,
but its *raw* greedy two-step move (most likely origin token, then most
likely destination given it) is sometimes illegal. This study links the two
findings of §6: when the model proposes an illegal move, is the origin square
one that the board probe misreads? Is the destination? And when the probe
misreads the piece *type* on the origin, does the model move it with the
geometry of the piece it imagines, rather than the piece that stands there?

The protocol: held-out games only, one sampled position per game, split by
game — the probe is trained on some games' positions and every legality
metric is computed on the other games, where the probe has not trained.

Usage:
    python scripts/behavior.py CHECKPOINT --out results/interpret/NAME-behavior.json [--games 20000]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from probes import capture, device_of, split_fit_inner
from probes2 import train_board_linear, board_predict

PIECE_GEOMETRY = {  # the squares a piece can reach in one move, as (|df|, |dr|) patterns
    chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
    chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def geometry(piece_type, origin, destination):
    """Does the displacement origin->destination look like a one-move pattern of the piece?"""
    df = abs(destination % 8 - origin % 8)
    dr = abs(destination // 8 - origin // 8)
    if piece_type == chess.KNIGHT:
        return {df, dr} == {1, 2}
    if piece_type == chess.BISHOP:
        return df == dr and df > 0
    if piece_type == chess.ROOK:
        return (df == 0) != (dr == 0)
    if piece_type == chess.QUEEN:
        return (df == dr and df > 0) or ((df == 0) != (dr == 0))
    if piece_type == chess.KING:
        return max(df, dr) == 1
    if piece_type == chess.PAWN:
        return dr in (1, 2) and (df == 0 or df == 1)  # a push or a capture
    return False


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.time()

    from chesspretrain.data import encode_games, load_split
    from chesspretrain.model import load_checkpoint

    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    print(f"model: width {model.embedding.weight.shape[1]}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {device}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list = split["moves"]
    games = torch.from_numpy(encode_games(moves_list))

    # one sampled position per game, with its labels
    rng = random.Random(args.seed)
    game_ids, plies = [], []
    occupancies, legal_origins, legal_destinations, terminal = [], [], [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()
        length = min(len(moves), 127)
        ply = rng.randint(1, length)
        board = chess.Board()
        for move in moves[:ply]:
            board.push(chess.Move.from_uci(move))
        game_ids.append(game)
        plies.append(ply)
        occupancy = np.zeros(64, dtype=np.int64)
        for square, piece in board.piece_map().items():
            occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
        occupancies.append(occupancy)
        legal = list(board.legal_moves)
        legal_origins.append({move.from_square for move in legal})
        destinations = {}
        for move in legal:
            destinations.setdefault(move.from_square, set()).add(move.to_square)
        legal_destinations.append(destinations)
        terminal.append(board.is_game_over())
    game_ids = torch.tensor(game_ids)
    plies = torch.tensor(plies)
    occupancies = torch.stack([torch.from_numpy(o) for o in occupancies])
    print(f"{len(game_ids)} positions labeled, {time.time() - start:.0f}s", flush=True)

    # the model's raw two-step greedy move needs two reads: the distribution over the
    # origin, then the distribution over the destination given the origin
    acts = capture(model, games[game_ids], 2 * plies, device).to(device)
    acts_next = capture(model, games[game_ids], 2 * plies + 1, device).to(device)
    print(f"captured: {tuple(acts.shape)} and {tuple(acts_next.shape)}, {time.time() - start:.0f}s", flush=True)

    with torch.no_grad():
        logits = model.unembedding(model.final_norm(acts[:, -1].to(device)))             # the origin step
        logits_next = model.unembedding(model.final_norm(acts_next[:, -1].to(device)))  # the destination step
    origins = logits.argmax(-1).cpu()
    # the destination is the model's choice after the origin token; when the origin was
    # not a square the move is not a move, and the analysis skips the position anyway
    destinations = logits_next.argmax(-1).cpu()

    # the board probe, trained on the train games, evaluated on the test games
    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    is_test = torch.tensor([int(game) in test_games for game in game_ids.tolist()])
    train_positions = torch.arange(len(game_ids))[~is_test]
    test_positions = torch.arange(len(game_ids))[is_test]
    fit_positions, inner_positions = split_fit_inner(train_positions, args.seed)
    site_sweep = {}
    for site in range(max(0, acts.shape[1] - 5), acts.shape[1]):
        weight, bias = train_board_linear(acts[fit_positions, site], occupancies[fit_positions].to(device), args.seed)
        prediction = board_predict(acts[inner_positions, site], weight, bias)
        site_sweep[site] = (prediction == occupancies[inner_positions]).float().mean().item()
    best_site = max(site_sweep, key=site_sweep.get)
    weight, bias = train_board_linear(acts[train_positions, best_site],
                                      occupancies[train_positions].to(device), args.seed)
    board = board_predict(acts[:, best_site], weight, bias)
    print(f"board probe: site {best_site}, accuracy "
          f"{(board[test_positions] == occupancies[test_positions]).float().mean():.4f}, "
          f"{time.time() - start:.0f}s", flush=True)

    # the analysis, on the test games only
    truth = occupancies
    n_terminal = 0
    not_a_move = 0
    origin_legal, origin_illegal = 0, 0
    origin_error_legal, origin_error_illegal = 0, 0
    breakdown = {"probe reads the origin as empty": 0, "probe reads another piece type": 0,
                 "probe reads the square right": 0, "probe reads the other side's piece": 0}
    destination_legal, destination_illegal = 0, 0
    destination_error_legal, destination_error_illegal = 0, 0
    imagined = {"n with a misread piece type": 0, "move matches the imagined piece": 0,
                "move matches the true piece": 0}
    for position in test_positions.tolist():
        if terminal[position]:
            n_terminal += 1
            continue
        origin, destination = int(origins[position]), int(destinations[position])
        if origin > 63 or destination > 63:
            not_a_move += 1
            continue
        origin_right = board[position, origin] == truth[position, origin]
        if origin in legal_origins[position]:
            origin_legal += 1
            origin_error_legal += int(not origin_right)
            if destination in legal_destinations[position].get(origin, set()):
                destination_legal += 1
                destination_error_legal += int(board[position, destination] != truth[position, destination])
            else:
                destination_illegal += 1
                destination_error_illegal += int(board[position, destination] != truth[position, destination])
        else:
            origin_illegal += 1
            origin_error_illegal += int(not origin_right)
            if truth[position, origin] != 0:
                if board[position, origin] == 0:
                    breakdown["probe reads the origin as empty"] += 1
                elif (board[position, origin] - 1) % 6 != (truth[position, origin] - 1) % 6:
                    breakdown["probe reads another piece type"] += 1
                    # does the model move with the geometry of the piece the probe imagines?
                    true_type = (truth[position, origin] - 1) % 6 + 1
                    probe_type = (board[position, origin] - 1) % 6 + 1
                    same_side = (board[position, origin] < 7) == (truth[position, origin] < 7)
                    if same_side and probe_type != true_type:
                        imagined["n with a misread piece type"] += 1
                        imagined["move matches the imagined piece"] += int(geometry(probe_type, origin, destination))
                        imagined["move matches the true piece"] += int(geometry(true_type, origin, destination))
                elif (board[position, origin] < 7) != (truth[position, origin] < 7):
                    breakdown["probe reads the other side's piece"] += 1
                else:
                    breakdown["probe reads the square right"] += 1

    out = {
        "checkpoint": str(args.checkpoint), "games": len(game_ids),
        "test positions": int(len(test_positions)), "terminal positions": n_terminal,
        "board site": best_site, "board site sweep": site_sweep,
        "board accuracy": (board[test_positions] == truth[test_positions]).float().mean().item(),
        "raw move": {
            "not a move (an end or padding token)": not_a_move,
            "origin legal": origin_legal, "origin illegal": origin_illegal,
            "origin legality": origin_legal / max(origin_legal + origin_illegal, 1),
            "origin square misread, given legal": origin_error_legal / max(origin_legal, 1),
            "origin square misread, given illegal": origin_error_illegal / max(origin_illegal, 1),
            "origin error breakdown (illegal moves, a piece stands there)": breakdown,
            "destination legality, given a legal origin": destination_legal / max(destination_legal + destination_illegal, 1),
            "destination square misread, given legal": destination_error_legal / max(destination_legal, 1),
            "destination square misread, given illegal": destination_error_illegal / max(destination_illegal, 1),
            "the imagined piece": imagined,
        },
        "seconds": time.time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
