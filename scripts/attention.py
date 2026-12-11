"""
Attention case study: where do the heads look?

The tokens of our vocabulary are the squares themselves, so a previous token
equal to the current square token is exactly a previous move that touched that
square — the last such token is the last event on the square, which determined
its current occupant. A head that tracks the board should look there:

- same-square mass: the attention mass on the previous tokens equal to the
  query token, and on the most recent of them (the last touch);
- the query is taken separately on origin tokens (the piece is about to move:
  the last touch of the origin square tells what moves) and on destination
  tokens (the piece arrives: the last touch of the destination square tells
  what was captured);
- the recency baseline: the mass on the token right before the query — the
  trivial explanation of any such score — and the uniform chance 1/position.

Also reported, per head: the mass on the start token (the attention sink),
and the mass by relative distance, averaged over the queries — how far back
each layer looks.

Usage:
    python scripts/attention.py CHECKPOINT --out results/interpret/NAME-attention.json
        [--games 200] [--tokens 80] [--device auto]
"""

import argparse
import json
import math
import time
from pathlib import Path


import torch
import torch.nn.functional as F

from chesspretrain.data import encode, load_split
from chesspretrain.model import load_checkpoint, rope


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--min-plies", type=int, default=40)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def device_of(name):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def attention_maps(model, tokens, device):
    """The attention of one game, computed by hand exactly as the model does:
    a list over layers of (heads, length, length) attention matrices, and the
    residual stream that the layers see (to check the forward matches)."""
    x = model.embedding(tokens)
    maps = []
    for layer in model.layers:
        batch, length, width = x.shape
        q, k, v = layer.qkv(layer.attention_norm(x)).split(width, dim=-1)
        heads = layer.heads
        q, k, v = [t.view(batch, length, heads, 32).transpose(1, 2) for t in (q, k, v)]
        q, k = rope(q), rope(k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(32)
        mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=scores.device))
        attention = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        maps.append(attention[0].cpu())
        y = (attention @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + layer.attention_out(y)
        h = layer.mlp_norm(x)
        x = x + layer.down(F.silu(layer.gate(h)) * layer.up(h))
    return maps


def main():
    args = parse_args()
    device = device_of(args.device)
    start = time.time()
    model = load_checkpoint(args.checkpoint, "cpu").to(device)
    layers, heads = len(model.layers), model.layers[0].heads
    print(f"model: {layers} layers, {heads} heads, {model.num_parameters():,} parameters", flush=True)

    split = load_split("validation")
    games, played = [], 0
    for row in split:
        if len(row["moves"].split()) >= args.min_plies:
            games.append(encode(row["moves"])[:args.tokens + 1])
            played += 1
            if played >= args.games:
                break
    print(f"{len(games)} games of at least {args.min_plies} plies, "
          f"{args.tokens} tokens each, {time.time() - start:.0f}s", flush=True)

    # the accumulators, per layer and head
    sums = {query: {key: torch.zeros(layers, heads) for key in
                   ("same_all", "same_last", "recency", "start", "uniform_sum")}
            for query in ("origin", "destination")}
    counts = {query: {"same": 0, "all": 0} for query in ("origin", "destination")}
    distance = torch.zeros(layers, heads, args.tokens)
    distance_count = 0

    for number, row_tokens in enumerate(games):
        tokens = torch.tensor(row_tokens[:args.tokens])
        for layer_index, attention in enumerate(attention_maps(model, tokens[None].to(device), device)):
            attention = attention.to(torch.float64)  # the statistics are small masses; sum them exactly
            for query_kind, positions in (
                    ("origin", range(1, args.tokens, 2)),      # positions 1, 3, 5...: the origin tokens
                    ("destination", range(2, args.tokens, 2))):  # positions 2, 4, 6...: the destination tokens
                for query in positions:
                    token = int(tokens[query])
                    if token > 63:
                        continue
                    previous = (tokens[:query] == token).nonzero().flatten()
                    mass = attention[:, query, :query].to(torch.float64)
                    sums[query_kind]["recency"][layer_index] += mass[:, -1]
                    sums[query_kind]["start"][layer_index] += attention[:, query, 0]
                    sums[query_kind]["uniform_sum"][layer_index] += 1.0 / query
                    counts[query_kind]["all"] += 1
                    if len(previous):
                        sums[query_kind]["same_all"][layer_index] += mass[:, previous].sum(-1)
                        sums[query_kind]["same_last"][layer_index] += mass[:, previous[-1]]
                        counts[query_kind]["same"] += 1
                    if query_kind == "destination":
                        distance[layer_index, :, :query] += mass.flip(-1)
                        distance_count += 1
        if number % 20 == 0:
            print(f"  {number + 1}/{len(games)} games, {time.time() - start:.0f}s", flush=True)

    def averaged(query_kind):
        same = counts[query_kind]["same"] or 1
        all_ = counts[query_kind]["all"] or 1
        return {key: (sums[query_kind][key] / (same if key in ("same_all", "same_last") else all_)).tolist()
                for key in ("same_all", "same_last", "recency", "start")}
    distance = distance / (distance_count or 1)

    # the top heads by same-square mass on destination queries
    destination_stats, origin_stats = averaged("destination"), averaged("origin")
    same_last = torch.tensor(destination_stats["same_last"])
    recency = torch.tensor(destination_stats["recency"])
    top_flat = same_last.flatten().topk(10).indices
    top = sorted(({"layer": int(index // heads), "head": int(index % heads),
                   "same last touch": float(same_last.flatten()[index]),
                   "recency there": float(recency.flatten()[index])}
                  for index in top_flat.tolist()),
                 key=lambda entry: -entry["same last touch"])

    out = {"checkpoint": str(args.checkpoint), "games": len(games), "tokens": args.tokens,
           "layers": layers, "heads": heads,
           "counts": {kind: dict(counts[kind]) for kind in counts},
           "destination queries": destination_stats,
           "origin queries": origin_stats,
           "mass by distance (mean over heads, first 40)": distance.mean(1)[:, :40].tolist(),
           "top heads by last-touch mass (destination queries)": top,
           "seconds": time.time() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {args.out} in {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
