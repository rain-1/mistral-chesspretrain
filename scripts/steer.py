"""
Steering: writing a piece into the model's mind.

The board probe of §6 reads the board out of the residual stream with one
linear map — so the map's rows are candidate *directions* for the facts.
This study tries the reverse operation: add a piece's direction to the
residual stream of a held-out position and see whether the model behaves as
if the piece stood there, and subtract a real piece's direction and see
whether the model goes blind to it.

The edits, each on fresh test positions:

- the ghost: a piece is added to an empty square, with the probe's own
  direction for (square, piece). Read back with the probe, and behaviorally:
  does the model's raw first step — its distribution over the origin of the
  next move — start pointing at the ghost's square?
- the blinding: the direction of a piece that really stands there is
  subtracted. Does the probe read the square as empty, and does the model
  stop wanting to move the piece?
- the controls: a random direction of the same norm (nothing should move), a
  random *other* piece code on the same square (the read-back should follow
  the code written, not the square's history), and alpha = 0 (sanity).

The step size is relative to the residual: delta = alpha * ||x|| * w_hat,
the direction of the probe row, the norm of the activation it is added to.

Usage:
    python scripts/steer.py CHECKPOINT --out results/interpret/NAME-steering.json [--games 20000]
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

EMPTY = 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alphas", default="0.25,0.5,1,2")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def replay(moves, plies):
    board = chess.Board()
    for move in moves[:plies]:
        board.push(chess.Move.from_uci(move))
    occupancy = np.zeros(64, dtype=np.int64)
    for square, piece in board.piece_map().items():
        occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
    return occupancy


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.time()

    from chesspretrain.data import MAX_PLIES, encode_games, load_split
    from chesspretrain.model import load_checkpoint

    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    print(f"model: width {model.embedding.weight.shape[1]}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {device}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list = split["moves"]
    games = torch.from_numpy(encode_games(moves_list))

    # the probe, trained on the train games as in §6; its weight rows are the directions
    rng = random.Random(args.seed)
    game_ids, plies, occupancies = [], [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()
        ply = rng.randint(1, min(len(moves), MAX_PLIES))
        game_ids.append(game)
        plies.append(ply)
        occupancies.append(replay(moves, ply))
    game_ids, plies = torch.tensor(game_ids), torch.tensor(plies)
    occupancies = torch.stack([torch.from_numpy(o) for o in occupancies])
    print(f"{len(game_ids)} positions labeled, {time.time() - start:.0f}s", flush=True)

    acts = capture(model, games[game_ids], 2 * plies, device).to(device)
    print(f"captured: {tuple(acts.shape)}, {time.time() - start:.0f}s", flush=True)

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
    print(f"board probe: site {best_site}, {time.time() - start:.0f}s", flush=True)

    # the directions of the probe, one per (square, occupant code)
    directions = weight.view(weight.shape[0], 64, 13)  # (width, square, code)

    with torch.no_grad():
        clean_logits = model.unembedding(model.final_norm(acts[:, best_site]))  # the raw first step

    def first_step(logits):
        """The distribution over the origin of the next move, renormalized over the squares."""
        return torch.log_softmax(logits[:, :64], dim=-1)

    clean_origin = first_step(clean_logits).cpu()

    rng = random.Random(args.seed + 1)
    numpy_rng = np.random.default_rng(args.seed + 1)
    alphas = [float(alpha) for alpha in args.alphas.split(",")]

    conditions_names = ("ghost", "ghost control (random direction)", "ghost wrong code",
                        "blinded", "blinded control (random direction)")
    results = {name: {str(alpha): {"n": 0, "read back right": 0, "delta origin logprob": 0.0,
                                   "delta logprob, peer squares": 0.0,
                                   "argmax moved": 0, "other squares right": 0.0}
                      for alpha in alphas} for name in conditions_names}

    def make_edit(position, square, code, alpha, mode):
        """The residual with a direction applied. Returns (the edited residual, the
        occupant code actually written, the square's expected read-back). Modes:
        "write" adds the probe's direction for (square, code); "wrong" adds a random
        other piece's direction; "subtract" removes the code's direction; "random"
        adds a direction of the same norm, drawn from the seeded numpy generator."""
        x = acts[position, best_site]
        if mode == "random":
            direction = torch.from_numpy(numpy_rng.standard_normal(x.shape[0]).astype(np.float32)).to(device)
            written = None
        elif mode == "wrong":
            other = rng.choice([c for c in range(1, 13) if c != code])
            direction = directions[:, square, other]
            written = other
        else:
            direction = directions[:, square, code]
            written = code
        direction = direction / direction.norm()
        sign = -1.0 if mode == "subtract" else 1.0
        return x + sign * alpha * x.norm() * direction, written

    def read_back(x):
        """The probe's read of all 64 squares and the raw first-step origin logprobs
        of every square, from an edited residual."""
        with torch.no_grad():
            logits = model.unembedding(model.final_norm(x[None]))[0]
            board_logits = (x[None] @ weight.view(x.shape[0], -1) + bias.view(-1)).view(64, 13)
            return board_logits.argmax(-1).cpu(), first_step(logits[None])[0].cpu()

    # the five conditions: (name, square selector, code, mode)
    for position in test_positions.tolist():
        truth = occupancies[position]
        side_white = int(plies[position]) % 2 == 0
        own_codes = (chess.KNIGHT, chess.QUEEN) if side_white else (chess.KNIGHT + 6, chess.QUEEN + 6)
        empty_squares = [square for square in range(64) if truth[square] == EMPTY]
        own_squares = [square for square in range(64)
                       if truth[square] != EMPTY and (truth[square] < 7) == side_white]
        if not empty_squares or not own_squares:
            continue
        ghost_square, blind_square = rng.choice(empty_squares), rng.choice(own_squares)
        ghost_code = own_codes[rng.randrange(2)]
        blind_code = int(truth[blind_square])
        conditions = {
            "ghost": (ghost_square, ghost_code, "write"),
            "ghost control (random direction)": (ghost_square, ghost_code, "random"),
            "ghost wrong code": (ghost_square, ghost_code, "wrong"),
            "blinded": (blind_square, blind_code, "subtract"),
            "blinded control (random direction)": (blind_square, blind_code, "random"),
        }
        for alpha in alphas:
            for name, (square, code, mode) in conditions.items():
                entry = results[name][str(alpha)]
                x, written = make_edit(position, square, code, alpha, mode)
                board_read, origin = read_back(x)
                entry["n"] += 1
                entry["delta origin logprob"] += float(origin[square] - clean_origin[position, square])
                # the peers: the other squares of the same kind, under the same edit —
                # the distribution-flattening confound lands on them too
                if mode in ("write", "wrong"):
                    peers = [other for other in empty_squares if other != square]
                else:
                    peers = [other for other in own_squares if other != square]
                if peers:
                    entry["delta logprob, peer squares"] += float(
                        (origin[peers] - clean_origin[position, peers]).mean())
                if mode == "subtract":
                    expected = EMPTY
                elif written is None:
                    expected = None
                else:
                    expected = written
                if expected is not None:
                    entry["read back right"] += int(board_read[square] == expected)
                    if mode == "subtract":
                        # the model was moving that piece, and stopped: blinded
                        entry["argmax moved"] += int(clean_origin[position].argmax() == square
                                                    and origin.argmax() != square)
                    else:
                        entry["argmax moved"] += int(origin.argmax() == square)
                others = [other for other in range(64) if other != square]
                entry["other squares right"] += float((board_read[others] == truth[others]).float().mean())

    for name, by_alpha in results.items():
        for alpha, entry in by_alpha.items():
            n = max(entry["n"], 1)
            for key in ("delta origin logprob", "delta logprob, peer squares", "other squares right"):
                entry[key] = entry[key] / n
            for key in ("read back right", "argmax moved"):
                entry[key] = entry[key] / n

    out = {"checkpoint": str(args.checkpoint), "positions": len(game_ids),
           "board site": best_site, "board site sweep": site_sweep,
           "alphas": alphas,
           "results": results,
           "seconds": time.time() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
