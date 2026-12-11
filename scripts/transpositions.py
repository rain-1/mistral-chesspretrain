"""
Position or path: does the model converge on transpositions?

Two different move orders can reach the same position — a transposition. A
state-tracking model would then hold the same representation; a path-based
model would remember how it got there. This study finds transposition pairs
in the held-out games (same position, different move order, both games
reaching it at the same ply), captures the residual stream of both members,
and measures:

- the cosine similarity of the pair, site by site, against a control: pairs
  of *different* positions from different games at the same ply. If the
  curves separate as the layers deepen, the model is building a
  position-based representation out of a path-based one;
- the next-move distribution: the KL divergence between the two members'
  predictions, and how often their greedy move agrees — behaviorally, does
  the transposition matter to the model at all?
- the board probe's agreement: does it read the same board from both
  members?

Usage:
    python scripts/transpositions.py CHECKPOINT --out results/interpret/NAME-transpositions.json [--games 30000]
"""

import argparse
import itertools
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=30_000)
    parser.add_argument("--pairs", type=int, default=4000)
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

    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    print(f"model: width {model.embedding.weight.shape[1]}, layers {len(model.layers)}, "
          f"{model.num_parameters():,} parameters, on {device}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list = [moves.split() for moves in split["moves"]]
    games = torch.from_numpy(encode_games(split["moves"]))

    # hash every ply of every game by its position (the pieces, the turn, the castling
    # rights and the en passant square — python-chess's transposition key)
    occurrences = {}
    prefixes = {}
    for game, moves in enumerate(moves_list):
        board = chess.Board()
        for ply, move in enumerate(moves[:MAX_PLIES], start=1):
            board.push(chess.Move.from_uci(move))
            key = board._transposition_key()
            occurrences.setdefault(key, []).append((game, ply))
            prefixes[(game, ply)] = tuple(moves[:ply])
    print(f"hashed {sum(len(v) for v in occurrences.values())} positions "
          f"({len(occurrences)} distinct), {time.time() - start:.0f}s", flush=True)

    # the transposition pairs: the same position reached by different move orders
    rng = random.Random(args.seed)
    transposition_pairs, unequal_ply = [], 0
    keys = [key for key, occ in occurrences.items() if 2 <= len(occ) <= 16]
    rng.shuffle(keys)
    for key in keys:
        if len(transposition_pairs) >= args.pairs:
            break
        occ = occurrences[key]
        for (game_a, ply_a), (game_b, ply_b) in itertools.combinations(occ[:4], 2):
            if game_a == game_b:
                continue
            if ply_a != ply_b:
                unequal_ply += 1
                continue
            if prefixes[(game_a, ply_a)] == prefixes[(game_b, ply_b)]:
                continue  # the same position by the same moves: not a transposition
            transposition_pairs.append(((game_a, ply_a), (game_b, ply_b)))
            break

    # the control pairs: different positions, different games, the same ply
    plys = {}
    for key, occ in occurrences.items():
        if len(occ) == 1:
            game, ply = occ[0]
            plys.setdefault(ply, []).append((game, ply))
    # two members drawn from different single-occurrence keys are genuinely different
    # positions (a shared key would have two or more occurrences)
    control_pairs = []
    tries = 0
    ply_keys = list(plys)
    while len(control_pairs) < len(transposition_pairs) and tries < 10 * args.pairs:
        tries += 1
        ply = rng.choice(ply_keys)
        if len(plys[ply]) < 2:
            continue
        control_pairs.append(tuple(sorted(rng.sample(plys[ply], 2))))
    print(f"{len(transposition_pairs)} transposition pairs ({unequal_ply} unequal-ply ones skipped), "
          f"{len(control_pairs)} control pairs, {time.time() - start:.0f}s", flush=True)

    # capture the residual stream of every member, once
    members = sorted({member for pair in transposition_pairs + control_pairs for member in pair})
    index_of = {member: index for index, member in enumerate(members)}
    member_games = torch.tensor([game for game, _ in members])
    member_plies = torch.tensor([ply for _, ply in members])
    acts = capture(model, games[member_games], 2 * member_plies, device).to(device)
    print(f"captured: {tuple(acts.shape)}, {time.time() - start:.0f}s", flush=True)
    with torch.no_grad():
        logits = model.unembedding(model.final_norm(acts[:, -1].to(device))).cpu()

    def similarity(pairs):
        """The mean cosine similarity of the pair members, at every site."""
        if not pairs:
            return None
        left = torch.tensor([index_of[pair[0]] for pair in pairs], dtype=torch.long)
        right = torch.tensor([index_of[pair[1]] for pair in pairs], dtype=torch.long)
        a, b = acts[left].to(device), acts[right].to(device)
        return torch.nn.functional.cosine_similarity(a, b, dim=-1).mean(0).tolist()

    def behavior(pairs):
        """The KL divergence of the next-move distributions, and the greedy-move agreement."""
        if not pairs:
            return None
        left = torch.tensor([index_of[pair[0]] for pair in pairs], dtype=torch.long)
        right = torch.tensor([index_of[pair[1]] for pair in pairs], dtype=torch.long)
        log_p = torch.log_softmax(logits[left], dim=-1)
        log_q = torch.log_softmax(logits[right], dim=-1)
        kl = (log_p.exp() * (log_p - log_q)).sum(-1)
        agree = (logits[left].argmax(-1) == logits[right].argmax(-1)).float().mean().item()
        return {"mean KL (nats)": kl.mean().item(), "median KL": kl.median().item(),
                "greedy next-token agreement": agree,
                "greedy origin agreement": (logits[left][:, :64].argmax(-1)
                                            == logits[right][:, :64].argmax(-1)).float().mean().item()}

    # the board probe, trained on the train games' members, agreement measured on the test pairs
    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    train_members = torch.tensor([index for index, (game, _) in enumerate(members)
                                  if game not in test_games])
    fit_members, inner_members = split_fit_inner(train_members, args.seed)

    def labels(indexes):
        boards = []
        for index in indexes.tolist():
            game, ply = members[index]
            board = chess.Board()
            for move in moves_list[game][:ply]:
                board.push(chess.Move.from_uci(move))
            occupancy = np.zeros(64, dtype=np.int64)
            for square, piece in board.piece_map().items():
                occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
            boards.append(occupancy)
        return torch.stack([torch.from_numpy(b) for b in boards])

    site_sweep = {}
    for site in range(max(0, acts.shape[1] - 5), acts.shape[1]):
        weight, bias = train_board_linear(acts[fit_members, site], labels(fit_members).to(device), args.seed)
        prediction = board_predict(acts[inner_members, site], weight, bias)
        site_sweep[site] = (prediction == labels(inner_members)).float().mean().item()
    best_site = max(site_sweep, key=site_sweep.get)
    weight, bias = train_board_linear(acts[train_members, best_site],
                                      labels(train_members).to(device), args.seed)
    board = board_predict(acts[:, best_site], weight, bias)

    def board_agreement(pairs):
        if not pairs:
            return None
        left = torch.tensor([index_of[pair[0]] for pair in pairs], dtype=torch.long)
        right = torch.tensor([index_of[pair[1]] for pair in pairs], dtype=torch.long)
        return (board[left] == board[right]).all(-1).float().mean().item()

    test_transpositions = [pair for pair in transposition_pairs
                           if pair[0][0] in test_games and pair[1][0] in test_games]
    test_controls = [pair for pair in control_pairs
                     if pair[0][0] in test_games and pair[1][0] in test_games]

    out = {
        "checkpoint": str(args.checkpoint), "games hashed": len(moves_list),
        "distinct positions": len(occurrences),
        "transposition pairs": len(transposition_pairs), "control pairs": len(control_pairs),
        "board site": best_site, "board site sweep": site_sweep,
        "cosine similarity by site": {"transpositions": similarity(transposition_pairs),
                                      "controls (different positions)": similarity(control_pairs)},
        "next move": {"transpositions": behavior(transposition_pairs),
                      "controls (different positions)": behavior(control_pairs)},
        "board probe agreement": {"transpositions": board_agreement(test_transpositions),
                                  "controls (different positions)": board_agreement(test_controls),
                                  "test transposition pairs": len(test_transpositions)},
        "seconds": time.time() - start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
