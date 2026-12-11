"""
Follow-up interpretability: the implicit moves, and a deeper probe.

A) Where does the board probe err? Two moves change the board without any
token saying so — castling (the rook's trip h1-f1 is implied by the king's
e1g1) and the en passant capture (the captured pawn's square is never a
token). This script samples positions after those moves, and measures the
probe's error rate on exactly the squares they change. The controls are the
same squares in positions where that side never castled, and the other
squares of the very same positions. It also buckets the error rate of every
square by the recency of its last touch — a square's occupant is determined
by its last touch, and the implicit moves are the subcase where the last
touch never appears in the tokens.

B) A two-layer MLP probe, against the linear one, on the same games and the
same site: how much of the board, the material and the result is in the
residual stream but not linearly readable?

Usage:
    python scripts/probes2.py CHECKPOINT --out results/interpret/NAME-implicit.json [--games 50000]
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from probes import balanced_accuracy, capture, device_of, ridge, ridge_metrics, split_fit_inner, train_logistic

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
OCC_VALUE = [0.0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0]  # occupancy code -> value, white positive
ROOK_CODES = (4, 10)  # white rook, black rook
PAWN_CODES = (1, 7)
CASTLE_SQUARES = {  # the rook squares of each castling, by the king's destination
    chess.G1: (chess.H1, chess.F1), chess.C1: (chess.A1, chess.D1),
    chess.G8: (chess.H8, chess.F8), chess.C8: (chess.A8, chess.D8),
}
RECENCY_BUCKETS = [("0-2", 0, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20),
                   ("21-40", 21, 40), ("41+", 41, 10**9), ("never touched", -1, -1)]
SITES = [10, 11, 12, 13, 14]  # the deep sites of the 14-layer model; the last sites of any other


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mlp-hidden", type=int, default=2048)
    parser.add_argument("--mlp-epochs", type=int, default=20)
    return parser.parse_args()


def replay(moves, plies):
    """The state after `plies` plies: the occupancy of the 64 squares, the castling and
    en passant events that happened up to that ply, and the ply of the last touch of
    every square — the last token that named it. The implicit squares (the castled rook's,
    the en passant captive's) never get a token, so their last touch stays in the past."""
    board = chess.Board()
    occupancy = np.zeros(64, dtype=np.int64)
    castles = []     # (ply, king_destination, rook_origin, rook_destination)
    en_passant = []  # (ply, captured_pawn_square)
    last_touch = np.full(64, -1, dtype=np.int64)
    for ply, move_uci in enumerate(moves[:plies], start=1):
        move = chess.Move.from_uci(move_uci)
        if board.is_castling(move):
            origin, destination = CASTLE_SQUARES[move.to_square]
            castles.append((ply, move.to_square, origin, destination))
        if board.is_en_passant(move):
            behind = -8 if board.turn == chess.WHITE else 8
            en_passant.append((ply, move.to_square + behind))
        last_touch[move.from_square] = ply
        last_touch[move.to_square] = ply
        board.push(move)
    for square, piece in board.piece_map().items():
        occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
    return occupancy, castles, en_passant, last_touch


def sample_positions(moves_list, seed):
    """Three kinds of positions per game: one uniform (the unbiased baseline), one
    uniformly in the rest of the game after its first castling (if it has one), and one
    right after each en passant capture (at most two)."""
    rng = random.Random(seed)
    game_ids, plies, kinds = [], [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()
        length = min(len(moves), 127)
        game_ids.append(game)
        plies.append(rng.randint(1, length))
        kinds.append("uniform")
        first_castle = None
        board, en_passant_found = chess.Board(), 0
        for ply, move_uci in enumerate(moves[:length], start=1):
            move = chess.Move.from_uci(move_uci)
            if board.is_castling(move) and first_castle is None:
                first_castle = ply
            if board.is_en_passant(move) and en_passant_found < 2:
                game_ids.append(game)
                plies.append(ply)
                kinds.append("en passant")
                en_passant_found += 1
            board.push(move)
        if first_castle is not None:
            game_ids.append(game)
            plies.append(rng.randint(first_castle, length))
            kinds.append("castle")
    return torch.tensor(game_ids), torch.tensor(plies), kinds


def board_labels(moves_list, game_ids, plies):
    """The labels of every sampled position."""
    occupancies, castle_info, ep_info, recencies = [], [], [], []
    for game, ply in zip(game_ids.tolist(), plies.tolist()):
        occupancy, castles, en_passant, last_touch = replay(moves_list[game].split(), ply)
        occupancies.append(occupancy)
        castle_info.append(castles)
        ep_info.append(en_passant)
        recencies.append(last_touch)
    return (torch.stack([torch.from_numpy(o) for o in occupancies]), castle_info, ep_info,
            torch.stack([torch.from_numpy(r) for r in recencies]))


# --------------------------------------------------------------------------- the probes


def train_board_linear(x_train, targets_train, seed, epochs=400):
    torch.manual_seed(seed)
    weight = torch.zeros(x_train.shape[1], 64 * 13, device=x_train.device, requires_grad=True)
    bias = torch.zeros(64 * 13, device=x_train.device, requires_grad=True)
    optimizer = torch.optim.AdamW([weight, bias], lr=3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = (x_train @ weight + bias).reshape(-1, 13)
        F.cross_entropy(logits, targets_train.reshape(-1)).backward()
        optimizer.step()
    return weight.detach(), bias.detach()


def board_predict(x, weight, bias):
    with torch.no_grad():
        logits = (x @ weight.view(x.shape[1], -1) + bias.view(-1)).view(-1, 64, 13)
        return logits.argmax(-1).cpu()


class MLP(torch.nn.Module):
    """The two-layer probe: a hidden layer, a GELU, and the readout."""

    def __init__(self, width, hidden, output):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(width, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, output))

    def forward(self, x):
        return self.network(x)


def train_mlp(x_train, y_train, output, loss_kind, hidden, epochs, batch_size=8192, lr=1e-3, seed=0):
    """A two-layer probe trained by minibatch AdamW. loss_kind: "board" (y is the 64
    occupancy codes, the loss a per-square softmax), "class" (a plain head), or
    "regress" (a single output, MSE). Returns a test-set prediction function."""
    torch.manual_seed(seed)
    model = MLP(x_train.shape[1], hidden, output).to(x_train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(epochs):
        permutation = torch.randperm(len(x_train), device=x_train.device)
        for start in range(0, len(x_train), batch_size):
            index = permutation[start:start + batch_size]
            optimizer.zero_grad()
            prediction = model(x_train[index])
            if loss_kind == "board":
                loss = F.cross_entropy(prediction.reshape(-1, 13), y_train[index].reshape(-1))
            elif loss_kind == "class":
                loss = F.cross_entropy(prediction, y_train[index])
            else:
                loss = F.mse_loss(prediction.squeeze(-1), y_train[index])
            loss.backward()
            optimizer.step()
    model.eval()

    def predict(x):
        with torch.no_grad():
            out = model(x)
            if loss_kind == "board":
                return out.view(-1, 64, 13).argmax(-1).cpu()
            if loss_kind == "class":
                return out.argmax(-1).cpu()
            return out.squeeze(-1).cpu()
    return predict


# --------------------------------------------------------------------------- main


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
    moves_list, results_list = split["moves"], split["result"]
    games = torch.from_numpy(encode_games(moves_list))
    game_ids, plies, kinds = sample_positions(moves_list, args.seed)
    occupancies, castle_info, ep_info, recencies = board_labels(moves_list, game_ids, plies)
    print(f"{len(game_ids)} positions ({kinds.count('uniform')} uniform, "
          f"{kinds.count('castle')} castled, {kinds.count('en passant')} en passant), "
          f"{time.time() - start:.0f}s", flush=True)

    sites = [site for site in SITES if site < 1 + len(model.layers)] or [len(model.layers)]
    acts = capture(model, games[game_ids], 2 * plies, device)[:, sites, :].to(device)
    print(f"sites: {sites}", flush=True)
    print(f"captured: {tuple(acts.shape)}, {time.time() - start:.0f}s", flush=True)

    # the game split of the first study: by game, one in five held out
    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    is_test = torch.tensor([int(game) in test_games for game in game_ids.tolist()])
    uniform = torch.tensor([kind == "uniform" for kind in kinds])
    train_positions = torch.arange(len(game_ids))[~is_test & uniform]
    test_positions = torch.arange(len(game_ids))[is_test]
    truth = occupancies

    # the linear board probe; its site is chosen on an inner split of the train games
    fit_positions, inner_positions = split_fit_inner(train_positions, args.seed)
    site_sweep = {}
    for index, site in enumerate(sites):
        weight, bias = train_board_linear(acts[fit_positions, index],
                                           occupancies[fit_positions].to(device), args.seed)
        prediction = board_predict(acts[inner_positions, index], weight, bias)
        site_sweep[site] = (prediction == occupancies[inner_positions]).float().mean().item()
    best = max(site_sweep, key=site_sweep.get)
    site_index = sites.index(best)
    weight, bias = train_board_linear(acts[train_positions, site_index],
                                      occupancies[train_positions].to(device), args.seed)
    linear = board_predict(acts[:, site_index], weight, bias)
    print(f"linear probe: site {best}, accuracy "
          f"{(linear[test_positions] == truth[test_positions]).float().mean():.4f}, "
          f"{time.time() - start:.0f}s", flush=True)

    mlp = train_mlp(acts[train_positions, site_index], occupancies[train_positions].to(device),
                    64 * 13, "board", args.mlp_hidden, args.mlp_epochs, seed=args.seed)
    mlp_prediction = mlp(acts[:, site_index])
    print(f"mlp probe: accuracy {(mlp_prediction[test_positions] == truth[test_positions]).float().mean():.4f}, "
          f"{time.time() - start:.0f}s", flush=True)

    def occupied_accuracy(probe):
        mask = truth[test_positions] != 0
        return (probe[test_positions][mask] == truth[test_positions][mask]).float().mean().item()

    out = {"checkpoint": str(args.checkpoint), "positions": len(game_ids),
           "kinds": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
           "board site": best, "board site sweep": site_sweep,
           "linear": {"mean accuracy": (linear[test_positions] == truth[test_positions]).float().mean().item(),
                      "occupied accuracy": occupied_accuracy(linear)},
           "mlp": {"mean accuracy": (mlp_prediction[test_positions] == truth[test_positions]).float().mean().item(),
                   "occupied accuracy": occupied_accuracy(mlp_prediction)}}

    # --- A) the implicit moves, and the recency of the last touch -----------------
    for name, probe in (("linear", linear), ("mlp", mlp_prediction)):
        castle_after = {"origin": [], "destination": [], "king": []}
        castle_control = []  # the four rook squares of a side that never castled
        since_castle = {}
        ep_after, ep_later, ep_other = [], [], []
        for position in test_positions.tolist():
            ply = plies[position].item()
            castled = set()
            for event_ply, king_destination, rook_origin, rook_dest in castle_info[position]:
                castled.add(0 if king_destination < 32 else 1)
                castle_after["origin"].append((position, rook_origin))
                castle_after["destination"].append((position, rook_dest))
                castle_after["king"].append((position, king_destination))
                bucket = ("1-4 plies after" if ply - event_ply <= 4 else
                          "5-12 plies after" if ply - event_ply <= 12 else "13+ plies after")
                since_castle.setdefault(bucket, []).extend([(position, rook_origin), (position, rook_dest)])
            for side, squares in ((0, (chess.H1, chess.F1, chess.A1, chess.D1)),
                                  (1, (chess.H8, chess.F8, chess.A8, chess.D8))):
                if side not in castled:
                    castle_control.extend((position, square) for square in squares)
            for event_ply, captured_square in ep_info[position]:
                if kinds[position] == "en passant" and event_ply == ply:
                    ep_after.append((position, captured_square))
                else:
                    ep_later.append((position, captured_square))
            if kinds[position] == "en passant":
                ep_other.extend((position, square) for square in range(64)
                                if all(square != captured for _, captured in ep_info[position]))

        def error_rate(pairs):
            if not pairs:
                return None
            wrong = sum(int(probe[p, s] != truth[p, s]) for p, s in pairs)
            return wrong / len(pairs)

        # the other squares of the very positions that contain a castling
        other_pairs = []
        for position in test_positions.tolist():
            if castle_info[position]:
                implicit = {square for _, _, origin, destination in castle_info[position]
                            for square in (origin, destination)}
                other_pairs.extend((position, square) for square in range(64) if square not in implicit)

        rook_still_there = (sum(int(probe[p, s] in ROOK_CODES and truth[p, s] == 0)
                                for p, s in castle_after["origin"]) / max(len(castle_after["origin"]), 1))
        pawn_still_there = (sum(int(probe[p, s] in PAWN_CODES and truth[p, s] == 0)
                                 for p, s in ep_after) / max(len(ep_after), 1))

        out.setdefault("implicit moves", {})[name] = {
            "castling": {
                "positions after a castling": len({p for p, _ in castle_after["origin"]}),
                "rook origin (implicit vacating)": {"after castling": error_rate(castle_after["origin"]),
                                                    "same squares, never castled": error_rate(castle_control)},
                "rook destination (implicit filling)": {"after castling": error_rate(castle_after["destination"]),
                                                        "same squares, never castled": error_rate(castle_control)},
                "king destination (explicit move)": error_rate(castle_after["king"]),
                "other squares of the same positions": error_rate(other_pairs),
                "rook read as still on its origin": rook_still_there,
                "rook squares by plies since castling": {bucket: error_rate(pairs)
                                                          for bucket, pairs in since_castle.items()},
            },
            "en passant": {
                "positions right after a capture": len({p for p, _ in ep_after}),
                "captured pawn square (implicit vacating)": {"right after": error_rate(ep_after),
                                                             "later in the same games": error_rate(ep_later)},
                "other squares of the same positions": error_rate(ep_other),
                "pawn read as still there": pawn_still_there,
            },
        }

        # the recency of the last touch, over every square of the uniform test positions
        buckets = {}
        for position in test_positions[uniform[test_positions]].tolist():
            ply = plies[position].item()
            for square in range(64):
                touch = int(recencies[position, square])
                since = ply - touch if touch > 0 else -1
                label = next(label for label, low, high in RECENCY_BUCKETS if low <= since <= high)
                buckets.setdefault(label, []).append((position, square))
        out.setdefault("last touch recency", {})[name] = {
            label: {"pairs": len(pairs), "error rate": error_rate(pairs)}
            for label, pairs in buckets.items()}

    # --- B) the material and the result, the MLP against the linear probe ----------
    values = torch.tensor(OCC_VALUE)
    materials = (torch.nn.functional.one_hot(occupancies, 13).float() @ values).sum(1)
    results = []
    for game, ply in zip(game_ids.tolist(), plies.tolist()):
        result = results_list[game]
        side_to_move_is_white = ply % 2 == 0
        results.append(2 if result == "1/2-1/2" else
                       (0 if (result == "1-0") == side_to_move_is_white else 1))
    results = torch.tensor(results)

    # the linear probes of the first study, retrained here on the same games.
    # The result study peaked at the deepest site, the material study a few shallower.
    deep = len(sites) - 1
    shallower = max(0, len(sites) - 4)
    weight, bias = train_logistic(acts[train_positions, deep],
                                   results[train_positions].to(device), 3, args.seed)
    linear_result = (acts[test_positions, deep] @ weight + bias).argmax(1).cpu()
    linear_material, x_mean, y_mean = ridge(acts[train_positions, shallower],
                                            materials[train_positions, None].to(device), 10.0)
    linear_material_r2, _ = ridge_metrics(acts[test_positions, shallower],
                                           materials[test_positions, None].to(device),
                                           linear_material, x_mean, y_mean)

    mlp_result = train_mlp(acts[train_positions, deep], results[train_positions].to(device),
                           3, "class", args.mlp_hidden, args.mlp_epochs, seed=args.seed)
    mlp_material = train_mlp(acts[train_positions, shallower], materials[train_positions].to(device),
                             1, "regress", args.mlp_hidden, args.mlp_epochs, seed=args.seed)
    material_prediction = mlp_material(acts[test_positions, shallower]).to(device)
    material_truth = materials[test_positions].to(device)
    sse = ((material_prediction - material_truth) ** 2).sum().item()
    sst = ((material_truth - material_truth.mean()) ** 2).sum().item()

    out["result"] = {"linear balanced accuracy": balanced_accuracy(linear_result, results[test_positions], 3),
                     "mlp balanced accuracy": balanced_accuracy(mlp_result(acts[test_positions, deep]),
                                                                results[test_positions], 3),
                     "chance": 1 / 3}
    out["material"] = {"linear r2": linear_material_r2,
                      "mlp r2": 1 - sse / sst, "chance": 0.0}

    out["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
