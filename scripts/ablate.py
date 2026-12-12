"""
Ablation: are the last-touch heads the ones that write the board?

Study 8 found the heads that look at the last event of a square: L7H6 (5.6%
of its attention on the last touch, 11x its recency baseline) and L4H17
(3.5%). That is correlation. This study is the causal test: zero the
attention output of a head — its whole contribution, an exact surgery since
the attention output is a bias-free linear map of the concatenated heads —
and measure what breaks.

The conditions, each on the same held-out games and positions:

- clean: the unmodified model, the baseline for everything;
- L7H6, L4H17, and both together: the last-touch heads;
- the same-layer controls (L4H1, L7H18): the heads of the *least* last-touch
  mass in the same two layers — removing a head from the same layer, one
  that does not track squares, should break nothing;
- a random pair (seeded): any two heads anywhere.

The measurements, per condition:

- the loss on the held-out games (the padding ignored, as in training);
- the board, read by a linear probe from the residual stream: a probe
  *retrained* on the ablated activations (is the board still there in any
  linear form?), and the *clean* probe applied to them (was the direction
  itself destroyed?);
- the probe's errors by last-touch recency of the square: the sharp
  prediction is that removing the last-touch readers hurts the squares whose
  last touch is *old*, if these heads are the board's memory; a uniform
  degradation would say they are one reader among many;
- the raw two-step greedy move (origin legality, then destination legality):
  does the behavior break with the representation?
- the last-touch attention mass of every remaining head (on a subset of
  games): when L7H6 is removed, does another head take over its role?

Split by game, chance and controls throughout, as in every study here.

Usage:
    python scripts/ablate.py CHECKPOINT --out results/interpret/NAME-ablation.json
        [--games 20000] [--seed 0] [--mass-games 100] [--device auto] [--spec SPEC]

The spec names the conditions: NAME=layer:head+layer:head, semicolon-separated;
a condition with no heads is the clean baseline. The default spec is for the
w768l14-g10M model (14 layers, 24 heads); pass a smaller spec to smoke-test
on a small checkpoint.
"""

import argparse
import json
import random
import sys
import time
import types
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from probes import capture, device_of, split_fit_inner
from probes2 import train_board_linear, board_predict

DEFAULT_SPEC = ("clean=;"
                "L7H6=7:6;"
                "L4H17=4:17;"
                "L7H6+L4H17=7:6+4:17;"
                "same-layer controls (L4H1, L7H18)=4:1+7:18;"
                "random pair (seeded)=")

EMPTY = 0
RECENCY_BUCKETS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10 ** 9))
BUCKET_NAMES = ["1-2", "3-5", "6-10", "11-20", "21-40", "41+ plies ago"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mass-games", type=int, default=100)
    parser.add_argument("--mass-tokens", type=int, default=80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--spec", default=DEFAULT_SPEC)
    return parser.parse_args()


def parse_spec(spec, layers, heads, seed):
    """The conditions: a list of (name, [(layer, head), ...]). The empty
    'random pair' entry gets its heads drawn here, from the seeded rng."""
    rng = random.Random(seed)
    conditions = []
    for part in spec.split(";"):
        name, _, heads_spec = part.partition("=")
        pairs = []
        for item in heads_spec.split("+"):
            item = item.strip()
            if item:
                layer, head = item.split(":")
                pairs.append((int(layer), int(head)))
        if name.strip().startswith("random pair"):
            drawn = set()
            while len(drawn) < 2:
                pick = (rng.randrange(layers), rng.randrange(heads))
                if pick not in pairs:
                    drawn.add(pick)
            pairs = sorted(drawn)
            name = f"random pair {pairs}"
        conditions.append((name.strip(), pairs))
    return conditions


def ablated_layer_forward(self, x):
    """The layer's forward, with the ablated heads' attention outputs zeroed:
    the head is removed from the sum the attention output computes."""
    batch, length, width = x.shape
    q, k, v = self.qkv(self.attention_norm(x)).split(width, dim=-1)
    q, k, v = [t.view(batch, length, self.heads, 32).transpose(1, 2) for t in (q, k, v)]
    from chesspretrain.model import rope
    q, k = rope(q), rope(k)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    for head in self._ablated_heads:
        y[:, head] = 0
    y = y.transpose(1, 2).reshape(batch, length, width)
    x = x + self.attention_out(y)
    h = self.mlp_norm(x)
    x = x + self.down(F.silu(self.gate(h)) * self.up(h))
    return x


def install_ablation(model, heads):
    """Zero the given heads' outputs; returns a function that restores the model."""
    by_layer = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)
    for index, layer in enumerate(model.layers):
        layer._ablated_heads = by_layer.get(index, [])
        layer.forward = types.MethodType(ablated_layer_forward, layer)

    def restore():
        for layer in model.layers:
            del layer.forward
    return restore


@torch.no_grad()
def game_loss(model, games, device, batch_size=100):
    """The mean cross-entropy of the next token over the real tokens of the
    games, the padding ignored — the training loss, on held-out games."""
    from chesspretrain.data import PAD
    total, count = 0.0, 0
    for start in range(0, len(games), batch_size):
        batch = games[start:start + batch_size].to(device).long()
        logits = model(batch[:, :-1])
        targets = batch[:, 1:]
        mask = targets != PAD
        losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD, reduction="none")
        selected = losses.view(targets.shape)[mask]
        total += selected.sum().item()
        count += int(mask.sum())
    return total / max(count, 1)


def replay(moves, ply):
    """The board after `ply` plies, plus the ply of the last touch of every
    square (0 for the initial setup), the legal moves, and whether the game is over."""
    board = chess.Board()
    last_touch = np.zeros(64, dtype=np.int64)
    for number, move in enumerate(moves[:ply]):
        board.push(chess.Move.from_uci(move))
        for square in (chess.Move.from_uci(move).from_square, chess.Move.from_uci(move).to_square):
            last_touch[square] = number + 1
    occupancy = np.zeros(64, dtype=np.int64)
    for square, piece in board.piece_map().items():
        occupancy[square] = piece.piece_type if piece.color == chess.WHITE else piece.piece_type + 6
    legal = list(board.legal_moves)
    origins = {move.from_square for move in legal}
    destinations = {}
    for move in legal:
        destinations.setdefault(move.from_square, set()).add(move.to_square)
    return occupancy, last_touch, origins, destinations, board.is_game_over()


@torch.no_grad()
def same_last_mass(model, games_tokens, layers, heads, device, min_plies=40):
    """The mean attention mass of every head on the last touch of the query
    square, over destination queries — the statistic of study 8, recomputed
    here under ablation to see whether another head takes over the role."""
    from chesspretrain.model import rope
    same_last = torch.zeros(layers, heads, device=device)
    recency = torch.zeros(layers, heads, device=device)
    same_count, all_count = 0, 0
    for tokens in games_tokens:
        tokens = tokens.to(device)
        length = len(tokens)
        x = model.embedding(tokens[None])
        for index, layer in enumerate(model.layers):
            batch, seq, width = x.shape
            q, k, v = layer.qkv(layer.attention_norm(x)).split(width, dim=-1)
            q, k, v = [t.view(batch, seq, layer.heads, 32).transpose(1, 2) for t in (q, k, v)]
            q, k = rope(q), rope(k)
            scores = q @ k.transpose(-2, -1) / (32 ** 0.5)
            mask = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=device))
            attention = scores.masked_fill(~mask, float("-inf")).softmax(-1)[0].double()
            # accumulate this layer's same-last-touch mass over the destination queries
            for query in range(2, length, 2):
                token = int(tokens[query])
                if token > 63:
                    continue
                previous = (tokens[:query] == token).nonzero().flatten()
                mass = attention[:, query, :query]
                recency[index] += mass[:, -1]
                all_count += 1
                if len(previous):
                    same_last[index] += mass[:, previous[-1]]
                    same_count += 1
            y = (attention.float() @ v[0].float()).transpose(0, 1).reshape(batch, seq, width)
            x = x + layer.attention_out(y)
            h = layer.mlp_norm(x)
            x = x + layer.down(F.silu(layer.gate(h)) * layer.up(h))
    return {"same_last": (same_last / max(same_count, 1)).cpu().tolist(),
            "recency": (recency / max(all_count, 1)).cpu().tolist(),
            "queries": all_count, "with a last touch": same_count}


def main():
    args = parse_args()
    device = device_of(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.time()

    from chesspretrain.data import encode_games, load_split
    from chesspretrain.model import load_checkpoint

    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    layers, heads = len(model.layers), model.layers[0].heads
    width = model.embedding.weight.shape[1]
    conditions = parse_spec(args.spec, layers, heads, args.seed)
    print(f"model: width {width}, {layers} layers, {heads} heads, "
          f"{model.num_parameters():,} parameters, on {device}", flush=True)
    for name, pairs in conditions:
        print(f"condition: {name or 'clean'}: {pairs}", flush=True)

    split = load_split("validation")[:args.games]
    moves_list = split["moves"]
    games = torch.from_numpy(encode_games(moves_list))

    # one position per game, with its labels
    rng = random.Random(args.seed)
    game_ids, plies = [], []
    occupancies, last_touches, legal_origins, legal_destinations, terminal = [], [], [], [], []
    for game, moves in enumerate(moves_list):
        moves = moves.split()
        length = min(len(moves), 127)
        ply = rng.randint(1, length)
        occupancy, last_touch, origins, destinations, over = replay(moves, ply)
        game_ids.append(game)
        plies.append(ply)
        occupancies.append(occupancy)
        last_touches.append(last_touch)
        legal_origins.append(origins)
        legal_destinations.append(destinations)
        terminal.append(over)
    game_ids = torch.tensor(game_ids)
    plies = torch.tensor(plies)
    occupancies = torch.stack([torch.from_numpy(o) for o in occupancies])
    last_touches = torch.stack([torch.from_numpy(t) for t in last_touches])
    recencies = plies[:, None] - last_touches  # plies since the square was last touched
    print(f"{len(game_ids)} positions labeled, {time.time() - start:.0f}s", flush=True)

    order = torch.randperm(len(games), generator=torch.Generator().manual_seed(args.seed))
    test_games = set(order[:len(games) // 5].tolist())
    is_test = torch.tensor([int(game) in test_games for game in game_ids.tolist()])
    train_positions = torch.arange(len(game_ids))[~is_test]
    test_positions = torch.arange(len(game_ids))[is_test]
    fit_positions, inner_positions = split_fit_inner(train_positions, args.seed)

    # the games for the attention-mass subset
    from chesspretrain.data import encode
    mass_tokens = [torch.tensor(encode(m)[:args.mass_tokens])
                   for m in moves_list[:args.games] if len(m.split()) >= 40][:args.mass_games]
    print(f"{len(mass_tokens)} games for the attention-mass subset, {time.time() - start:.0f}s", flush=True)

    out = {"checkpoint": str(args.checkpoint), "parameters": model.num_parameters(),
           "layers": layers, "heads": heads, "width": width,
           "games": len(game_ids), "test positions": int(len(test_positions)),
           "seed": args.seed, "conditions": {}}

    clean_probe = None  # (site, weight, bias), trained on the clean activations
    clean_loss = None

    for name, pairs in conditions:
        label = name or "clean"
        restore = install_ablation(model, pairs)
        condition_start = time.time()

        entry = {"ablated heads": [list(pair) for pair in pairs]}

        # the loss on the held-out games
        entry["loss"] = game_loss(model, games, device)
        if clean_loss is None:
            clean_loss = entry["loss"]
        entry["loss delta"] = entry["loss"] - clean_loss
        print(f"  {label}: loss {entry['loss']:.4f} ({entry['loss delta']:+.4f}), "
              f"{time.time() - condition_start:.0f}s", flush=True)

        # the activations at the sampled positions, for the origin and the destination read
        acts = capture(model, games[game_ids], 2 * plies, device).to(device)
        acts_next = capture(model, games[game_ids], 2 * plies + 1, device).to(device)

        # the board probe, retrained on the ablated activations
        sweep = {}
        for site in range(max(0, acts.shape[1] - 5), acts.shape[1]):
            weight, bias = train_board_linear(acts[fit_positions, site],
                                              occupancies[fit_positions].to(device), args.seed)
            prediction = board_predict(acts[inner_positions, site], weight, bias)
            sweep[site] = (prediction == occupancies[inner_positions]).float().mean().item()
        best_site = max(sweep, key=sweep.get)
        weight, bias = train_board_linear(acts[train_positions, best_site],
                                          occupancies[train_positions].to(device), args.seed)
        board = board_predict(acts[:, best_site], weight, bias)
        truth = occupancies
        per_square = [(board[test_positions, square] == truth[test_positions, square]).float().mean().item()
                      for square in range(64)]
        occupied = truth != EMPTY
        entry["board"] = {
            "site sweep": sweep, "best site": best_site,
            "mean accuracy": (board[test_positions] == truth[test_positions]).float().mean().item(),
            "occupied accuracy": (board[test_positions][occupied[test_positions]]
                                  == truth[test_positions][occupied[test_positions]]).float().mean().item(),
            "per square accuracy": per_square}

        # the clean probe applied to the ablated activations: was the direction itself destroyed?
        if clean_probe is None:
            clean_probe = (best_site, weight, bias)
        clean_site, clean_weight, clean_bias = clean_probe
        clean_read = board_predict(acts[:, clean_site], clean_weight, clean_bias)
        entry["board"]["clean probe, mean accuracy"] = (clean_read[test_positions]
                                                        == truth[test_positions]).float().mean().item()
        entry["board"]["clean probe, occupied accuracy"] = (
            clean_read[test_positions][occupied[test_positions]]
            == truth[test_positions][occupied[test_positions]]).float().mean().item()

        # the errors by last-touch recency, with the retrained probe
        wrong = board[test_positions] != truth[test_positions]
        by_bucket = {}
        for number, (low, high) in enumerate(RECENCY_BUCKETS):
            in_bucket = (recencies[test_positions] >= low) & (recencies[test_positions] <= high)
            occupied_bucket = in_bucket & occupied[test_positions]
            if int(in_bucket.sum()) == 0:
                continue
            by_bucket[BUCKET_NAMES[number]] = {
                "squares": int(in_bucket.sum()),
                "error rate": wrong[in_bucket].float().mean().item(),
                "occupied squares": int(occupied_bucket.sum()),
                "occupied error rate": wrong[occupied_bucket].float().mean().item()
                if int(occupied_bucket.sum()) else None}
        entry["board"]["error by last-touch recency"] = by_bucket

        # the raw two-step greedy move
        with torch.no_grad():
            logits = model.unembedding(model.final_norm(acts[:, -1]))
            logits_next = model.unembedding(model.final_norm(acts_next[:, -1]))
        origins_greedy = logits.argmax(-1).cpu()
        destinations_greedy = logits_next.argmax(-1).cpu()
        not_a_move = origin_legal = origin_illegal = 0
        destination_legal = destination_illegal = 0
        for position in test_positions.tolist():
            if terminal[position]:
                continue
            origin, destination = int(origins_greedy[position]), int(destinations_greedy[position])
            if origin > 63 or destination > 63:
                not_a_move += 1
                continue
            if origin in legal_origins[position]:
                origin_legal += 1
                if destination in legal_destinations[position].get(origin, set()):
                    destination_legal += 1
                else:
                    destination_illegal += 1
            else:
                origin_illegal += 1
        entry["raw move"] = {
            "not a move": not_a_move,
            "origin legality": origin_legal / max(origin_legal + origin_illegal, 1),
            "destination legality, given a legal origin":
                destination_legal / max(destination_legal + destination_illegal, 1)}

        # the last-touch attention mass of every head, under this ablation
        if args.mass_games:
            entry["attention mass (destination queries)"] = same_last_mass(
                model, mass_tokens, layers, heads, device)
        print(f"  {label}: board {entry['board']['mean accuracy']:.4f} "
              f"(clean probe {entry['board']['clean probe, mean accuracy']:.4f}), "
              f"origin legality {entry['raw move']['origin legality']:.4f}, "
              f"{time.time() - condition_start:.0f}s", flush=True)

        out["conditions"][label] = entry
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        del acts, acts_next
        restore()

    # the chance of the board probe: the majority occupant of every square
    majority = [torch.bincount(occupancies[train_positions][:, square], minlength=13).argmax().item()
                for square in range(64)]
    truth = occupancies
    out["majority baseline"] = sum((truth[test_positions, square] == majority[square]).float().mean().item()
                                   for square in range(64)) / 64
    out["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
