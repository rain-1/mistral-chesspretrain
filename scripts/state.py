"""
The rest of the state: threats, check, castling rights, and mobility.

The board probe of §6 reads *occupancy*. But a chess position is more than
where the pieces stand: every square is attacked or not, by each side; the
side to move may be in check; the castling rights may or may not have
survived; the number of legal moves — the mobility — varies from five to
eighty. This study probes all of it, with the same protocol as §6: held-out
games, one sampled position per game, split by game, site sweep, majority
and mean-predictor chances.

The headline question: are *threats* (the attack map) as linearly readable
as occupancy? A threat is a relational fact — a function of pieces and the
paths between them — so if the attack map is linearly readable, the model
has computed something well beyond piece positions.

Usage:
    python scripts/state.py CHECKPOINT --out results/interpret/NAME-state.json [--games 30000]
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
from probes import capture, device_of, ridge, ridge_metrics, split_fit_inner, train_logistic


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def sample_state(moves, plies):
    """The state after `plies` plies: occupancy, the attack classes of every square
    (0 unattacked, 1 attacked by white only, 2 by black only, 3 by both), whether the
    side to move is in check, the four castling rights, whether an en passant capture
    is legal, and the mobility (the number of legal moves)."""
    board = chess.Board()
    for move in moves[:plies]:
        board.push(chess.Move.from_uci(move))
    occupancy = np.zeros(64, dtype=np.int64)
    for square, piece in board.piece_map().items():
        occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
    attacks = np.zeros(64, dtype=np.int64)
    for square in range(64):
        white, black = board.is_attacked_by(chess.WHITE, square), board.is_attacked_by(chess.BLACK, square)
        attacks[square] = (1 if white else 0) + (2 if black else 0)
    rights = (board.has_kingside_castling_rights(chess.WHITE), board.has_queenside_castling_rights(chess.WHITE),
              board.has_kingside_castling_rights(chess.BLACK), board.has_queenside_castling_rights(chess.BLACK))
    en_passant = any(board.is_en_passant(move) for move in board.legal_moves)
    return (occupancy, attacks, board.is_check(), rights, en_passant, len(list(board.legal_moves)))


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

    rng = random.Random(args.seed)
    game_ids, plies = [], []
    occupancies, attacks, checks, rights, en_passants, mobilities = [], [], [], [], [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()
        ply = rng.randint(1, min(len(moves), MAX_PLIES))
        occupancy, attack, check, right, en_passant, mobility = sample_state(moves, ply)
        game_ids.append(game)
        plies.append(ply)
        occupancies.append(occupancy)
        attacks.append(attack)
        checks.append(int(check))
        rights.append([int(flag) for flag in right])
        en_passants.append(int(en_passant))
        mobilities.append([mobility])
    game_ids, plies = torch.tensor(game_ids), torch.tensor(plies)
    occupancies = torch.stack([torch.from_numpy(o) for o in occupancies])
    attacks = torch.stack([torch.from_numpy(a) for a in attacks])
    checks = torch.tensor(checks)
    rights = torch.tensor(rights)
    en_passants = torch.tensor(en_passants)
    mobilities = torch.tensor(mobilities, dtype=torch.float32)
    print(f"{len(game_ids)} positions labeled (check rate {checks.float().mean():.3f}, "
          f"e.p. rate {en_passants.float().mean():.3f}), {time.time() - start:.0f}s", flush=True)

    acts = capture(model, games[game_ids], 2 * plies, device).to(device)
    print(f"captured: {tuple(acts.shape)}, {time.time() - start:.0f}s", flush=True)

    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    is_test = torch.tensor([int(game) in test_games for game in game_ids.tolist()])
    train_positions = torch.arange(len(game_ids))[~is_test]
    test_positions = torch.arange(len(game_ids))[is_test]
    fit_positions, inner_positions = split_fit_inner(train_positions, args.seed)

    def sweep(train_fn, eval_fn):
        """train_fn(x, index): a probe on the features and the label index together —
        the sweep retrains on all the train games at the best site, so the labels
        must follow the features."""
        scores = {}
        for site in range(max(0, acts.shape[1] - 5), acts.shape[1]):
            probe = train_fn(acts[fit_positions, site], fit_positions)
            scores[site] = eval_fn(probe, acts[inner_positions, site], inner_positions)
        best = max(scores, key=scores.get)
        return best, train_fn(acts[train_positions, best], train_positions), scores

    out = {"checkpoint": str(args.checkpoint), "positions": len(game_ids),
           "check rate": checks.float().mean().item(),
           "en passant rate": en_passants.float().mean().item()}

    # the attack map: one probe, a per-square softmax over the four attack classes
    def train_attack(x, index):
        torch.manual_seed(args.seed)
        weight = torch.zeros(x.shape[1], 64 * 4, device=x.device, requires_grad=True)
        bias = torch.zeros(64 * 4, device=x.device, requires_grad=True)
        optimizer = torch.optim.AdamW([weight, bias], lr=3e-3, weight_decay=1e-2)
        for _ in range(400):
            optimizer.zero_grad()
            F.cross_entropy((x @ weight + bias).reshape(-1, 4),
                            attacks[index].to(device).reshape(-1)).backward()
            optimizer.step()
        return weight.detach(), bias.detach()

    def attack_accuracy(probe, x, index):
        weight, bias = probe
        prediction = (x @ weight.view(x.shape[1], -1) + bias.view(-1)).view(-1, 64, 4).argmax(-1).cpu()
        return (prediction == attacks[index]).float().mean().item()

    best_site, probe, scores = sweep(train_attack, attack_accuracy)
    weight, bias = probe
    prediction = (acts[test_positions, best_site] @ weight.view(weight.shape[0], -1) + bias.view(-1)) \
        .view(-1, 64, 4).argmax(-1).cpu()
    truth = attacks[test_positions]
    majority = [torch.bincount(attacks[train_positions][:, square], minlength=4).argmax().item()
                for square in range(64)]
    occupied = occupancies[test_positions] != 0
    out["attack map"] = {
        "best site": best_site, "sweep": scores,
        "mean accuracy": (prediction == truth).float().mean().item(),
        "majority baseline": sum((truth[:, square] == majority[square]).float().mean().item()
                                 for square in range(64)) / 64,
        "accuracy on occupied squares": (prediction[occupied] == truth[occupied]).float().mean().item(),
        "accuracy on empty squares": (prediction[~occupied] == truth[~occupied]).float().mean().item(),
    }
    print(f"attack map: site {best_site}, accuracy {out['attack map']['mean accuracy']:.4f}", flush=True)

    # the binary facts: check, the castling rights, an en passant capture being legal
    binary = {"check": (checks, "the side to move is in check"),
              "castling right: white kingside": (rights[:, 0], "white may castle kingside"),
              "castling right: white queenside": (rights[:, 1], "white may castle queenside"),
              "castling right: black kingside": (rights[:, 2], "black may castle kingside"),
              "castling right: black queenside": (rights[:, 3], "black may castle queenside"),
              "en passant available": (en_passants, "an en passant capture is legal")}
    out["binary facts"] = {}
    for name, (labels, _) in binary.items():
        def train_binary(x, index):
            weight, bias = train_logistic(x, labels[index].to(device), 2, args.seed)
            return weight, bias

        def binary_score(probe, x, index):
            weight, bias = probe
            prediction = (x @ weight + bias).argmax(-1).cpu()
            recalls = []
            for class_ in (0, 1):
                mask = labels[index] == class_
                if mask.any():
                    recalls.append((prediction[mask] == class_).float().mean())
            return torch.stack(recalls).mean().item()

        best_site, probe, scores = sweep(train_binary, binary_score)
        weight, bias = probe
        prediction = (acts[test_positions, best_site] @ weight + bias).argmax(-1).cpu()
        recalls = [(prediction[labels[test_positions] == class_] == class_).float().mean().item()
                   for class_ in (0, 1) if (labels[test_positions] == class_).any()]
        out["binary facts"][name] = {
            "best site": best_site, "sweep": scores,
            "balanced accuracy": sum(recalls) / len(recalls), "chance": 0.5,
            "rate": labels.float().mean().item()}
        print(f"{name}: site {best_site}, balanced accuracy {sum(recalls) / len(recalls):.4f}", flush=True)

    # the mobility: a ridge, against the mean predictor
    def train_mobility(x, index):
        return ridge(x, mobilities[index].to(device), 10.0)

    def mobility_score(probe, x, index):
        r2, _ = ridge_metrics(x, mobilities[index].to(device), *probe)
        return r2

    best_site, probe, scores = sweep(train_mobility, mobility_score)
    r2, mae = ridge_metrics(acts[test_positions, best_site], mobilities[test_positions].to(device), *probe)
    out["mobility"] = {
        "best site": best_site, "sweep": scores, "r2": r2, "mae (moves)": mae,
        "chance mae (moves)": (mobilities[test_positions] - mobilities[train_positions].mean()).abs().mean().item()}
    print(f"mobility: site {best_site}, r2 {r2:.4f}", flush=True)

    out["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
