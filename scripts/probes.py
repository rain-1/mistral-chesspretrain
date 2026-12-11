"""
Interpretability case studies, by linear probe.

The question of every case study: what does the model *know*, in its residual
stream, as it reads a game? A linear probe is the weakest possible reader —
a single linear map from the residual stream to a label — so whatever it
extracts, the model must have linearly represented.

The case studies, one per question:

1. the result of the game (won, lost, drawn) — from the point of view of the
   side to move at the probed position;
2. the material balance, the pieces gained and lost, and the count of every
   piece type on each side;
3. the board itself: the occupant of each of the 64 squares;
4. the opening: which ECO code the game belongs to, and for how many plies
   that stays readable — the accuracy of the probe against the ply answers
   when the opening ends.

Scientific rigor:

- the probes are trained and tested on held-out games only (the validation
  split, which no run ever trained on);
- the probe train/test split is by game, so no game contributes positions to
  both sides;
- every accuracy comes with its chance: a constant predictor scores a balanced
  accuracy of exactly 1/C over C classes, the mean predictor gives the chance
  error of the regressions;
- the residual stream is probed at every site — the embedding output (site 0)
  and the output of each layer — and the sweep is reported in full: the
  embedding site holds only the identity of the current token, the same for
  every visit of a square, so it is the context-free control;
- the best site and the ridge regularization are chosen on an inner
  validation split, never on the test games; the headline numbers are the
  mean over three seeds, and a shuffled-label control probe must score at
  its chance.

Usage:
    python scripts/probes.py CHECKPOINT --out results/interpret/NAME.json
        [--games 50000] [--seed 0] [--device auto] [--eco-top 100] [--eco-max-ply 40]
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from chesspretrain.data import MAX_PLIES, encode_games, load_split
from chesspretrain.model import load_checkpoint

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
PIECE_NAMES = ["pawn", "knight", "bishop", "rook", "queen", "king"]
EMPTY = 0
RESULT_CLASSES = ["win", "loss", "draw"]  # from the point of view of the side to move at the probed position
SITES_HINT = None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eco-top", type=int, default=100)
    parser.add_argument("--eco-max-ply", type=int, default=40)
    parser.add_argument("--example-boards", type=int, default=3)
    return parser.parse_args()


def device_of(name):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------------------------------- the labels


def replay(moves, plies):
    """The state of the board after `plies` plies of the game: the occupant of each square
    (0 empty, 1-6 the white pieces, 7-12 the black ones, in chess.PAWN..chess.KING order),
    the material balance in pawns (white minus black), and the count of every piece type."""
    board = chess.Board()
    for move in moves[:plies]:
        board.push(chess.Move.from_uci(move))
    occupancy = np.zeros(64, dtype=np.int64)
    material = 0
    counts = np.zeros(12, dtype=np.int64)
    for square, piece in board.piece_map().items():
        base = 1 if piece.color == chess.WHITE else 7
        occupancy[square] = base + piece.piece_type - 1
        value = PIECE_VALUES.get(piece.piece_type, 0)
        material += value if piece.color == chess.WHITE else -value
        counts[base + piece.piece_type - 2] += 1
    return occupancy, material, counts


def sample_labels(moves_list, results_list, eco_list, seed):
    """One probed position per game: a ply sampled uniformly in the game, with its labels.

    The activation at the destination token of ply p is the model's state after reading
    p plies; the side to move from there is white when p is even.
    """
    rng = random.Random(seed)
    plies, occupancies, materials, counts, results, ecodes = [], [], [], [], [], []
    for moves, result, eco in zip(moves_list, results_list, eco_list):
        moves = moves.split()
        ply = rng.randint(1, min(len(moves), MAX_PLIES))
        occupancy, material, piece_counts = replay(moves, ply)
        plies.append(ply)
        occupancies.append(occupancy)
        materials.append([material])
        counts.append(piece_counts)
        side_to_move_is_white = ply % 2 == 0
        if result == "1/2-1/2":
            results.append(2)
        elif (result == "1-0") == side_to_move_is_white:
            results.append(0)
        else:
            results.append(1)
        ecodes.append(eco)
    return (torch.tensor(plies), torch.stack([torch.from_numpy(o) for o in occupancies]),
            torch.tensor(materials, dtype=torch.float32),
            torch.stack([torch.from_numpy(c) for c in counts]).float(),
            torch.tensor(results), ecodes)


# --------------------------------------------------------------------------- the capture


@torch.no_grad()
def capture(model, games, positions, device, batch_size=400):
    """The residual stream of each game at one input position: a tensor of shape
    (games, sites, width), where site 0 is the embedding output and site i the output
    of layer i-1. The input position of the destination token of ply p is 2p."""
    sites = 1 + len(model.layers)
    store = [[] for _ in range(sites)]
    holder = {"positions": None}

    def make_hook(slot):
        def hook(module, inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            pos = holder["positions"].to(out.device)
            rows = torch.arange(out.shape[0], device=out.device)
            store[slot].append(out[rows, pos].float().cpu())
        return hook

    handles = [model.embedding.register_forward_hook(make_hook(0))]
    for index, layer in enumerate(model.layers):
        handles.append(layer.register_forward_hook(make_hook(index + 1)))
    for start in range(0, len(games), batch_size):
        batch = games[start:start + batch_size].to(device).long()
        holder["positions"] = positions[start:start + batch_size]
        model(batch[:, :-1])
    for handle in handles:
        handle.remove()
    return torch.stack([torch.cat(part) for part in store], dim=1)  # (games, sites, width)


# --------------------------------------------------------------------------- the probes


def balanced_accuracy(prediction, target, num_classes):
    recalls = []
    for class_ in range(num_classes):
        mask = target == class_
        if mask.any():
            recalls.append((prediction[mask] == class_).float().mean())
    return torch.stack(recalls).mean().item()


def accuracy(prediction, target):
    return (prediction == target).float().mean().item()


def train_logistic(x, y, num_classes, seed, epochs=400, lr=3e-3, weight_decay=1e-2):
    """A linear probe trained full-batch with AdamW, zero-initialized: deterministic
    per seed, and only the label noise differs between the seeds."""
    torch.manual_seed(seed)
    weight = torch.zeros(x.shape[1], num_classes, device=x.device, requires_grad=True)
    bias = torch.zeros(num_classes, device=x.device, requires_grad=True)
    optimizer = torch.optim.AdamW([weight, bias], lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        optimizer.zero_grad()
        F.cross_entropy(x @ weight + bias, y).backward()
        optimizer.step()
    return weight.detach(), bias.detach()


def ridge(x, y, lam):
    """Ridge regression, solved in closed form. y is 2D, (games, targets)."""
    x_mean, y_mean = x.mean(0), y.mean(0)
    x_centered = x - x_mean
    gram = x_centered.T @ x_centered
    gram.diagonal().add_(lam)
    weight = torch.linalg.solve(gram, x_centered.T @ (y - y_mean))
    return weight, x_mean, y_mean


def ridge_metrics(x_test, y_test, weight, x_mean, y_mean):
    prediction = (x_test - x_mean) @ weight + y_mean
    sse = ((prediction - y_test) ** 2).sum().item()
    sst = ((y_test - y_test.mean(0)) ** 2).sum().item()
    mae = (prediction - y_test).abs().mean().item()
    return 1 - sse / sst if sst > 0 else 0.0, mae


def split_fit_inner(train_index, seed):
    """The fit games (nine in ten) and the inner validation games (one in ten), on
    which the site and the regularization are chosen — never the test games."""
    generator = torch.Generator().manual_seed(seed)
    inner = torch.randperm(len(train_index), generator=generator) % 10 == 0
    return train_index[~inner], train_index[inner]


def shuffled_labels(labels, seed=1234):
    return labels[torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))]


# --------------------------------------------------------------------------- the case studies


def study_result(acts, results, plies, train_index, test_index, seed):
    """Case study 1: the result of the game, from the point of view of the side to move."""
    fit_index, inner_index = split_fit_inner(train_index, seed)
    sweep = {}
    for site in range(acts.shape[1]):
        weight, bias = train_logistic(acts[fit_index, site].to(DEVICE), results[fit_index].to(DEVICE),
                                      len(RESULT_CLASSES), seed)
        prediction = (acts[inner_index, site].to(DEVICE) @ weight + bias).argmax(1).cpu()
        sweep[site] = balanced_accuracy(prediction, results[inner_index], len(RESULT_CLASSES))
    best_site = max(sweep, key=sweep.get)

    def probe_at(site, index, labels, probe_seed):
        weight, bias = train_logistic(acts[index, site].to(DEVICE), labels.to(DEVICE),
                                      len(RESULT_CLASSES), probe_seed)
        prediction = (acts[test_index, site].to(DEVICE) @ weight + bias).argmax(1).cpu()
        return balanced_accuracy(prediction, results[test_index], len(RESULT_CLASSES))

    by_seed = [probe_at(best_site, train_index, results[train_index], probe_seed)
               for probe_seed in (seed, seed + 1, seed + 2)]
    by_bucket = {}
    for name, (low, high) in {"opening (plies 1-15)": (1, 15), "middlegame (plies 16-40)": (16, 40),
                              "late (plies 41-)": (41, MAX_PLIES)}.items():
        bucket_test = test_index[(plies[test_index] >= low) & (plies[test_index] <= high)]
        bucket_train = train_index[(plies[train_index] >= low) & (plies[train_index] <= high)]
        if len(bucket_test) < 500:
            continue
        fit, _ = split_fit_inner(bucket_train, seed)
        weight, bias = train_logistic(acts[fit, best_site].to(DEVICE), results[fit].to(DEVICE),
                                      len(RESULT_CLASSES), seed)
        prediction = (acts[bucket_test, best_site].to(DEVICE) @ weight + bias).argmax(1).cpu()
        by_bucket[name] = {"test games": int(len(bucket_test)),
                           "balanced accuracy": balanced_accuracy(prediction, results[bucket_test], 3),
                           "chance": 1 / 3}
    return {"sweep": sweep, "best site": best_site, "balanced accuracy": sum(by_seed) / len(by_seed),
            "balanced accuracy by seed": by_seed, "chance": 1 / 3,
            "shuffled labels": probe_at(best_site, train_index, shuffled_labels(results[train_index]), seed),
            "by ply bucket": by_bucket}


def study_material(acts, materials, counts, train_index, test_index, seed):
    """Case study 2: the material balance in pawns, and the count of every piece type."""
    fit_index, inner_index = split_fit_inner(train_index, seed)
    sweep, sweep_lam = {}, {}
    for site in range(acts.shape[1]):
        best = (-2.0, None)
        for lam in (1.0, 10.0, 100.0, 1000.0):
            weight, x_mean, y_mean = ridge(acts[fit_index, site].to(DEVICE), materials[fit_index].to(DEVICE), lam)
            r2, _ = ridge_metrics(acts[inner_index, site].to(DEVICE), materials[inner_index].to(DEVICE),
                                 weight, x_mean, y_mean)
            if r2 > best[0]:
                best = (r2, lam)
        sweep[site], sweep_lam[site] = best
    best_site = max(sweep, key=sweep.get)
    lam = sweep_lam[best_site]

    def r2_at(site, fit, probe_seed=None):
        # the seeds shuffle the fit games: ridge itself is deterministic
        index = fit if probe_seed is None else fit[torch.randperm(len(fit), generator=torch.Generator().manual_seed(probe_seed))]
        weight, x_mean, y_mean = ridge(acts[index, site].to(DEVICE), materials[index].to(DEVICE), lam)
        return ridge_metrics(acts[test_index, site].to(DEVICE), materials[test_index].to(DEVICE),
                             weight, x_mean, y_mean)

    by_seed = [r2_at(best_site, train_index, probe_seed)[0] for probe_seed in (seed, seed + 1, seed + 2)]
    mae = sum(r2_at(best_site, train_index, probe_seed)[1] for probe_seed in (seed, seed + 1, seed + 2)) / 3

    per_piece = {}
    piece_r2 = []
    for piece in range(12):
        side = "white" if piece < 6 else "black"
        weight, x_mean, y_mean = ridge(acts[train_index, best_site].to(DEVICE),
                                       counts[train_index, piece:piece + 1].to(DEVICE), lam)
        r2, piece_mae = ridge_metrics(acts[test_index, best_site].to(DEVICE),
                                      counts[test_index, piece:piece + 1].to(DEVICE), weight, x_mean, y_mean)
        piece_r2.append(r2)
        per_piece[f"{side} {PIECE_NAMES[piece % 6]}"] = {
            "r2": r2, "mae": piece_mae,
            "chance mae": (counts[test_index, piece] - counts[train_index, piece].mean()).abs().mean().item()}

    ahead = (materials[:, 0] >= 0).long()  # the side to move is white when the probed ply is even
    weight, bias = train_logistic(acts[train_index, best_site].to(DEVICE), ahead[train_index].to(DEVICE), 2, seed)
    prediction = (acts[test_index, best_site].to(DEVICE) @ weight + bias).argmax(1).cpu()
    return {"sweep": sweep, "best site": best_site, "ridge lambda": lam,
            "material r2": sum(by_seed) / len(by_seed), "material r2 by seed": by_seed,
            "material mae (pawns)": mae,
            "chance mae (pawns)": (materials[test_index] - materials[train_index].mean(0)).abs().mean().item(),
            "ahead in material (balanced accuracy)": balanced_accuracy(prediction, ahead[test_index], 2),
            "chance (ahead)": 1 / 2,
            "piece counts": per_piece, "mean piece r2": sum(piece_r2) / len(piece_r2)}


def study_board(acts, occupancies, plies, train_index, test_index, seed, example_boards):
    """Case study 3: the occupant of every square. One probe of shape (width, 64, 13),
    read as a per-square softmax over the 13 possible occupants."""
    fit_index, inner_index = split_fit_inner(train_index, seed)

    def train_board(site, index, probe_seed, labels, epochs=400):
        torch.manual_seed(probe_seed)
        x = acts[index, site].to(DEVICE)
        targets = labels[index].to(DEVICE)
        weight = torch.zeros(x.shape[1], 64 * 13, device=DEVICE, requires_grad=True)
        bias = torch.zeros(64 * 13, device=DEVICE, requires_grad=True)
        optimizer = torch.optim.AdamW([weight, bias], lr=3e-3, weight_decay=1e-2)
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = (x @ weight + bias).reshape(-1, 13)
            F.cross_entropy(logits, targets.reshape(-1)).backward()
            optimizer.step()
        return weight.detach().view(x.shape[1], 64, 13), bias.detach().view(64, 13)

    def board_metrics(site, weight, bias, index):
        with torch.no_grad():
            x = acts[index, site].to(DEVICE)
            logits = (x @ weight.view(x.shape[1], -1) + bias.view(-1)).view(-1, 64, 13)
            prediction = logits.argmax(-1).cpu()
        truth = occupancies[index]
        per_square = [(prediction[:, square] == truth[:, square]).float().mean().item() for square in range(64)]
        occupied = truth != EMPTY
        return (sum(per_square) / 64, (prediction[occupied] == truth[occupied]).float().mean().item(), per_square)

    sweep = {}
    for site in range(acts.shape[1]):
        weight, bias = train_board(site, fit_index, seed, occupancies)
        mean, occupied, _ = board_metrics(site, weight, bias, inner_index)
        sweep[site] = {"mean accuracy": mean, "occupied accuracy": occupied}
    best_site = max(sweep, key=lambda site: sweep[site]["mean accuracy"])

    headline = [board_metrics(best_site, *train_board(best_site, train_index, probe_seed, occupancies), test_index)[:2]
                for probe_seed in (seed, seed + 1, seed + 2)]
    weight, bias = train_board(best_site, train_index, seed, occupancies)
    _, _, per_square = board_metrics(best_site, weight, bias, test_index)
    truth = occupancies[test_index]
    majority = [torch.bincount(occupancies[train_index][:, square], minlength=13).argmax().item()
                for square in range(64)]
    baseline = [(truth[:, square] == majority[square]).float().mean().item() for square in range(64)]
    shuffled = occupancies.clone()
    shuffled[train_index] = shuffled_labels(occupancies[train_index])
    shuffle_mean, shuffle_occupied, _ = board_metrics(
        best_site, *train_board(best_site, train_index, seed, shuffled), test_index)

    examples = []
    for game in test_index[:example_boards]:
        with torch.no_grad():
            x = acts[game, best_site].to(DEVICE)
            prediction = (x @ weight.view(x.shape[0], -1) + bias.view(-1)).view(64, 13).argmax(-1).cpu()
        examples.append({"game": int(game), "ply": int(plies[game]),
                         "true": occupancies[game].tolist(), "predicted": prediction.tolist()})

    return {"sweep": sweep, "best site": best_site,
            "mean accuracy": sum(a for a, _ in headline) / len(headline),
            "occupied accuracy": sum(o for _, o in headline) / len(headline),
            "mean accuracy by seed": [a for a, _ in headline],
            "majority baseline": sum(baseline) / 64,
            "shuffled labels": {"mean accuracy": shuffle_mean, "occupied accuracy": shuffle_occupied},
            "per square accuracy": per_square, "per square baseline": baseline,
            "example boards": examples}


def study_openings(model, games, ecodes, plies, num_plies, train_index, test_index, seed,
                   device, eco_top, eco_max_ply):
    """Case study 4: the opening. Which ECO code the game belongs to (a probe at ply 10),
    and for how many plies that stays readable — the accuracy of the probe against the ply."""
    common = [code for code, _ in Counter(ecodes).most_common(eco_top)]
    eco_class = {code: number for number, code in enumerate(common)}
    in_common = torch.tensor([code in eco_class for code in ecodes])
    labels = torch.tensor([eco_class.get(code, -1) for code in ecodes])

    def eco_probe(site, acts, fit_index, eval_index, probe_seed, epochs=600):
        weight, bias = train_logistic(acts[fit_index, site].to(DEVICE), labels[fit_index].to(DEVICE),
                                      len(common), probe_seed, epochs=epochs)
        prediction = (acts[eval_index, site].to(DEVICE) @ weight + bias).argmax(1).cpu()
        return {"balanced accuracy": balanced_accuracy(prediction, labels[eval_index], len(common)),
                "accuracy": accuracy(prediction, labels[eval_index])}

    # the site sweep at ply 10: every game probed at the same ply, only the games that
    # reached it and belong to a common code
    reached_ten = torch.tensor([min(n, MAX_PLIES) >= 10 for n in num_plies])
    usable = reached_ten & in_common
    eco_train = train_index[usable[train_index]]
    eco_test = test_index[usable[test_index]]
    fit_index, inner_index = split_fit_inner(eco_train, seed)
    acts_ten = capture(model, games, torch.full((len(games),), 20, dtype=torch.long), device)
    sweep = {site: eco_probe(site, acts_ten, fit_index, inner_index, seed) for site in range(acts_ten.shape[1])}
    best_site = max(sweep, key=lambda site: sweep[site]["balanced accuracy"])
    headline = [eco_probe(best_site, acts_ten, eco_train, eco_test, probe_seed)["balanced accuracy"]
                for probe_seed in (seed, seed + 1, seed + 2)]
    del acts_ten

    # the accuracy against the ply: a fresh probe per ply, at the site chosen above
    train_set = set(train_index.tolist())
    curve = []
    for ply in range(2, eco_max_ply + 1, 2):
        reached = torch.tensor([min(n, MAX_PLIES) >= ply for n in num_plies])
        usable = reached & in_common
        if usable.sum() < 1000:
            continue
        acts_ply = capture(model, games[reached], torch.full((int(reached.sum()),), 2 * ply, dtype=torch.long), device)
        sub_index = torch.arange(len(games))[reached]        # the global game ids of the captured rows
        position = torch.arange(len(sub_index))              # the rows of acts_ply, aligned with them
        in_train = torch.tensor([int(i) in train_set for i in sub_index.tolist()])
        usable = torch.tensor([bool(in_common[i]) for i in sub_index.tolist()])
        sub_train, sub_test = position[in_train & usable], position[~in_train & usable]
        labels_sub = labels[sub_index]                        # the labels of the captured rows, in the same order
        weight, bias = train_logistic(acts_ply[sub_train, best_site].to(DEVICE), labels_sub[sub_train].to(DEVICE),
                                      len(common), seed, epochs=600)
        prediction = (acts_ply[sub_test, best_site].to(DEVICE) @ weight + bias).argmax(1).cpu()
        curve.append({"ply": ply, "test games": int(len(sub_test)),
                      "balanced accuracy": balanced_accuracy(prediction, labels_sub[sub_test], len(common)),
                      "accuracy": accuracy(prediction, labels_sub[sub_test])})
        del acts_ply
    return {"eco codes": len(common), "games with a common code": int(in_common.sum()),
            "sweep at ply 10": sweep, "best site": best_site,
            "balanced accuracy at ply 10": sum(headline) / len(headline),
            "chance": 1 / len(common),
            "accuracy against ply": curve}


# --------------------------------------------------------------------------- main


def main():
    global DEVICE
    args = parse_args()
    DEVICE = device_of(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.time()

    model = load_checkpoint(args.checkpoint, "cpu").to(DEVICE)
    print(f"model: width {model.embedding.weight.shape[1]}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {DEVICE}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list, results_list, eco_list = split["moves"], split["result"], split["eco"]
    games = torch.from_numpy(encode_games(moves_list))
    num_plies = [len(moves.split()) for moves in moves_list]
    plies, occupancies, materials, counts, results, ecodes = sample_labels(
        moves_list, results_list, eco_list, args.seed)
    print(f"labels: {len(games)} games, mean sampled ply {plies.float().mean():.1f}, "
          f"{time.time() - start:.0f}s", flush=True)

    acts = capture(model, games, 2 * plies, DEVICE)
    print(f"captured: {tuple(acts.shape)}, {time.time() - start:.0f}s", flush=True)

    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_count = len(games) // 5
    test_index, train_index = order[:test_count], order[test_count:]

    out = {"checkpoint": str(args.checkpoint), "parameters": model.num_parameters(),
           "width": model.embedding.weight.shape[1], "layers": len(model.layers),
           "games": len(games), "seed": args.seed,
           "result distribution": {name: (results == number).float().mean().item()
                                   for number, name in enumerate(RESULT_CLASSES)},
           "sampled ply": {"mean": plies.float().mean().item(), "median": plies.float().median().item()}}

    def save_out():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")

    print("study 1: the result of the game", flush=True)
    out["result"] = study_result(acts, results, plies, train_index, test_index, args.seed)
    save_out()
    print(f"  best site {out['result']['best site']}: balanced accuracy "
          f"{out['result']['balanced accuracy']:.3f} (chance {out['result']['chance']:.3f})", flush=True)

    print("study 2: the material balance", flush=True)
    out["material"] = study_material(acts, materials, counts, train_index, test_index, args.seed)
    save_out()
    print(f"  best site {out['material']['best site']}: material r2 {out['material']['material r2']:.3f}", flush=True)

    print("study 3: the board", flush=True)
    out["board"] = study_board(acts, occupancies, plies, train_index, test_index, args.seed, args.example_boards)
    save_out()
    print(f"  best site {out['board']['best site']}: mean accuracy {out['board']['mean accuracy']:.3f}, "
          f"occupied {out['board']['occupied accuracy']:.3f} "
          f"(majority {out['board']['majority baseline']:.3f})", flush=True)

    del acts
    print("study 4: the openings", flush=True)
    out["openings"] = study_openings(model, games, ecodes, plies, num_plies, train_index, test_index,
                                     args.seed, DEVICE, args.eco_top, args.eco_max_ply)
    save_out()
    print(f"  best site {out['openings']['best site']}: balanced accuracy at ply 10 "
          f"{out['openings']['balanced accuracy at ply 10']:.3f} "
          f"(chance {out['openings']['chance']:.3f})", flush=True)

    out["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
