"""
Pretraining: gradient steps on games, following the smolchess blog series.

The base configuration (post 1 of the blog) is the default: a model of width
128 and 4 layers (0.80M parameters), trained on the first 262,144 training
games (2^18), in 4,096 steps of 64 games, at the learning rate 0.0064, with a
warmup of 100 steps then a cosine to zero. Seed 0.

The games are read in order: each file of the training split is a random sample
of the games of its month, so a run that takes the first N games sees N random
games, already shuffled. The whole dataset of the run is tokenized once and
kept on the GPU: with 67 tokens, one game is 257 bytes.

The checkpoints are saved in the smolchess format: {"model": state_dict,
"optimizer": ..., "step": n} — evaluable by the runner as they are.

    python -m chesspretrain.train --name base                    # the base configuration
    python -m chesspretrain.train --width 64 --layers 4 --name small   # a 0.28M model
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import PAD, load_games
from .evals.heldout_loss import validation_loss
from .model import Model
from .play import DEVICE, DEVICE_NAME

LEARNING_RATE = 0.0064
BATCH_SIZE = 64
BASE_WIDTH = 128
WEIGHT_DECAY = 0.1
BETA1, BETA2 = 0.9, 0.95
EPSILON = 1e-8


def mup_optimizer(model):
    """Keeps the best learning rate the same when the width of the model changes. (Yang et al. 2022)"""
    m = model.embedding.embedding_dim / BASE_WIDTH
    hidden_and_output = [p for p in model.layers.parameters() if p.dim() == 2] + [model.unembedding.weight]
    gains = [p for p in model.parameters() if p.dim() == 1]
    optimizer = torch.optim.AdamW([
        {"params": hidden_and_output, "lr_factor": 1 / m, "weight_decay": WEIGHT_DECAY * m},
        {"params": [model.embedding.weight], "lr_factor": 1.0, "weight_decay": WEIGHT_DECAY},
        {"params": gains, "lr_factor": 1.0, "weight_decay": 0.0}],
        betas=(BETA1, BETA2), eps=EPSILON)
    return optimizer


def schedule_factor(step, num_steps, shape="cosine", warmup_steps=100):
    """Cosine or WSD schedule with warmup steps and decay to zero."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    if shape == "cosine":
        progress = (step + 1 - warmup_steps) / (num_steps - warmup_steps)  # reaches 1 at the last step
        return (1 + math.cos(math.pi * progress)) / 2

    if shape == "wsd":
        decay_range = 0.2
        decay_start = (1 - decay_range) * num_steps
        if step < decay_start:
            return 1.0
        progress = (step + 1 - decay_start) / (num_steps - decay_start)  # reaches 1 at the last step
        return 1 - progress

    raise ValueError(f"Unknown schedule: {shape}")


def train(model, games, learning_rate=LEARNING_RATE, schedule_shape="cosine", batch_size=BATCH_SIZE,
          max_grad_norm=1.0, warmup_steps=100, mup=False, checkpoints={}, resume_from=None, compile=True):
    """
    The training run: one step per batch of games. Checkpoints is a mapping
    {number of games seen: path}: {"model", "optimizer", "step"} is saved there
    during the run, so that it can continue or be evaluated. Returns the curve
    of the run: the loss, the gradient norm and the learning rate of every step.
    """
    # AdamW: the weight decay applies to the matrices, not to the gains of the norms
    matrices = [p for p in model.parameters() if p.dim() == 2]
    gains = [p for p in model.parameters() if p.dim() == 1]
    optimizer = torch.optim.AdamW([
        {"params": matrices, "lr_factor": 1.0, "weight_decay": WEIGHT_DECAY},
        {"params": gains, "lr_factor": 1.0, "weight_decay": 0.0}],
        betas=(BETA1, BETA2), eps=EPSILON)
    if mup:
        optimizer = mup_optimizer(model)  # μP: the same optimizer, with modified learning rates and weight decays

    start_step = 0
    if resume_from:
        checkpoint = torch.load(resume_from, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]

    if compile:
        torch.compiler.reset()  # forget the models compiled before, PyTorch stops compiling after 8 recompilations
        model.compile()

    games = games.to(DEVICE)
    num_steps = len(games) // batch_size
    checkpoint_steps = {num_games // batch_size: path for num_games, path in checkpoints.items()}
    print_every = max(1, (num_steps - start_step) // 10)  # a line of progress every 10% of the run
    print(f"{model.num_parameters():,} parameters, {num_steps - start_step:,} steps of {batch_size} games, "
          f"on {DEVICE}")

    train_losses = torch.zeros(num_steps - start_step, device=DEVICE)
    grad_norms = torch.zeros(num_steps - start_step, device=DEVICE)
    learning_rates = []

    start = time.time()
    for step in range(start_step, num_steps):

        # Set learning rate
        lr = learning_rate * schedule_factor(step, num_steps, schedule_shape, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_factor"]

        # Get data (the games are already shuffled)
        batch = games[step * batch_size:(step + 1) * batch_size].long()
        inputs, targets = batch[:, :-1], batch[:, 1:]

        # Forward pass (matmuls in bf16, weights in fp32; not on the CPU, where bf16 is slow)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
            logits = model(inputs)

        # Backward pass, then gradient clipping
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=PAD)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()

        i = step - start_step
        learning_rates.append(lr)
        train_losses[i] = loss.detach()
        grad_norms[i] = grad_norm

        # Checkpoints: what is needed to continue the run from here
        if step + 1 in checkpoint_steps:
            path = Path(checkpoint_steps[step + 1])
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1}, path)

        if (i + 1) % print_every == 0 or step == num_steps - 1:
            recent_loss = train_losses[max(0, i + 1 - print_every):i + 1].mean().item()
            print(f"step {step:6} | {(step + 1) * batch_size:10,} games | {time.time() - start:5.0f} s | "
                  f"lr {lr:.1e} | train loss {recent_loss:.3f} (mean since the last line)")

    return {
        "step": list(range(start_step, num_steps)),
        "learning_rate": learning_rates,
        "train_loss": train_losses.tolist(),
        "grad_norm": grad_norms.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--games", type=int, default=262_144, help="the training games (the first of the split)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"])
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None, help="the run: checkpoints/<name>/step-<n>.pt (default w<width>l<layers>-g<games>)")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--save-every-power", type=int, default=4,
                        help="save every 2^k steps, from 2^--save-every-power to the end (0: only the final step)")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--mup", action="store_true",
                        help="μP: keep the base learning rate when the width changes (Yang et al. 2022)")
    parser.add_argument("--validate", type=int, default=50_000, help="validation games of the final loss (0 to skip)")
    args = parser.parse_args()

    name = args.name or f"w{args.width}l{args.layers}-g{args.games}"
    directory = Path(args.out) / name
    directory.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    model = Model(width=args.width, layers=args.layers).to(DEVICE)
    torch.save({"model": model.state_dict(), "optimizer": None, "step": 0}, directory / "step-0.pt")

    steps = args.games // args.batch_size
    checkpoint_steps = {args.games: directory / f"step-{steps}.pt"}  # always the final step
    if args.save_every_power:
        for k in range(args.save_every_power, 21):  # ..., 16, 32, ..., 4096, ...
            if 2 ** k < steps:
                checkpoint_steps[2 ** k * args.batch_size] = directory / f"step-{2 ** k}.pt"

    curves = train(model, load_games("train", num_games=args.games), learning_rate=args.lr,
                   schedule_shape=args.schedule, batch_size=args.batch_size, warmup_steps=args.warmup,
                   mup=args.mup,
                   checkpoints=checkpoint_steps, compile=not args.no_compile)

    validation = validation_loss(model, load_games("validation")[:args.validate]) if args.validate else None
    if validation is not None:
        print(f"Loss on the {args.validate:,} validation games: {validation:.4f}")
    Path(directory, "training.json").write_text(json.dumps({
        "name": name, "width": args.width, "layers": args.layers, "games": args.games,
        "batch_size": args.batch_size, "learning_rate": args.lr, "schedule": args.schedule,
        "warmup": args.warmup, "seed": args.seed, "mup": args.mup, "device": DEVICE_NAME, "validation_loss": validation,
        "curves": curves}, indent=1) + "\n")


if __name__ == "__main__":
    main()
