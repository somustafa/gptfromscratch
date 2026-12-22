"""Part C - training pipeline.

Usage:  python train.py --config configs/M.json
"""

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch

from data import append_run, get_ids, VOCAB_SIZE
from model import GPT, GPTConfig

DEFAULTS = {
    "run_id": "M", "n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128,
    "dropout": 0.1, "batch_size": 32, "max_steps": 3000, "max_lr": 1e-3,
    "warmup_steps": 200, "eval_interval": 100, "seed": 42, "ablation": "none",
}
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
EVAL_BATCHES = 50
LOG_COLUMNS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]


# ---------------------------------------------------------------- utilities
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step: int, cfg: dict) -> float:
    """Linear warm-up 0 -> max_lr over warmup_steps, then cosine decay to 0.1 * max_lr at max_steps."""
    max_lr, warmup, max_steps = cfg["max_lr"], cfg["warmup_steps"], cfg["max_steps"]
    min_lr = 0.1 * max_lr
    if step < warmup:
        return max_lr * step / warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / max(1, max_steps - warmup)       # 0 -> 1
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def get_batch(ids: torch.Tensor, batch_size: int, block_size: int, gen: torch.Generator, device):
    """Random windows: x = ids[i : i+T], y = ids[i+1 : i+T+1] (same window shifted by one)."""
    starts = torch.randint(0, len(ids) - block_size - 1, (batch_size,), generator=gen)
    offsets = torch.arange(block_size)
    x = ids[starts[:, None] + offsets]          # [B, T]
    y = ids[starts[:, None] + offsets + 1]      # [B, T]
    return x.to(device), y.to(device)


def clip_grad_norm(params, max_norm: float) -> float:
    """Global gradient-norm clipping (written by hand): scale all grads so ||g|| <= max_norm."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads))
    scale = max_norm / (total + 1e-6)
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return total.item()


def make_optimizer(model: GPT, lr: float):
    """Weight decay only on parameters with >= 2 dimensions (weights, embeddings);
    no decay on 1-D parameters (LayerNorm weights and biases)."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=BETAS)


@torch.no_grad()
def estimate_val_loss(model, val_ids, cfg, gen, device) -> float:
    model.eval()
    losses = []
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(val_ids, cfg["batch_size"], cfg["block_size"], gen, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# --------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = {**DEFAULTS, **json.load(f)}
    run_id = cfg["run_id"]
    if cfg["ablation"] != "none":
        print(f"note: ablation='{cfg['ablation']}' is recorded but not implemented yet")

    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"run {run_id} on {device}")

    # data (tokenized once, cached in data/*.npy)
    train_np, val_np = get_ids()
    train_ids = torch.from_numpy(train_np.astype(np.int64))
    val_ids = torch.from_numpy(val_np.astype(np.int64))
    print(f"train tokens: {len(train_ids):,} | val tokens: {len(val_ids):,}")

    # two separate generators: evaluation never changes which training batches we draw
    train_gen = torch.Generator().manual_seed(cfg["seed"])
    val_gen = torch.Generator().manual_seed(cfg["seed"] + 1)

    model = GPT(GPTConfig(
        vocab_size=VOCAB_SIZE, block_size=cfg["block_size"], n_layer=cfg["n_layer"],
        n_head=cfg["n_head"], n_embd=cfg["n_embd"], dropout=cfg["dropout"],
    )).to(device)
    params = model.num_params()
    print(f"params: {params:,}")

    optimizer = make_optimizer(model, cfg["max_lr"])

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log_path = os.path.join("logs", f"{run_id}.csv")
    ckpt_path = os.path.join("checkpoints", f"{run_id}.pt")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(LOG_COLUMNS)

    tokens_per_step = cfg["batch_size"] * cfg["block_size"]
    best_val = float("inf")
    recent_train = []          # training losses since the last evaluation
    final_train_loss = float("nan")
    train_time = 0.0           # time spent in training steps only (for tokens/sec)
    t_start = time.time()

    model.train()
    for it in range(cfg["max_steps"]):
        t0 = time.time()

        lr = get_lr(it, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_ids, cfg["batch_size"], cfg["block_size"], train_gen, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm(model.parameters(), GRAD_CLIP)
        optimizer.step()

        if device == "cuda":
            torch.cuda.synchronize()
        train_time += time.time() - t0
        recent_train.append(loss.item())

        step = it + 1          # number of finished optimizer steps
        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            train_loss = sum(recent_train) / len(recent_train)
            recent_train = []
            final_train_loss = train_loss
            val_loss = estimate_val_loss(model, val_ids, cfg, val_gen, device)

            log.writerow([step, f"{train_loss:.4f}", f"{val_loss:.4f}", f"{lr:.6g}", step * tokens_per_step])
            log_file.flush()

            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "model": model.state_dict(), "config": cfg,
                    "step": step, "val_loss": val_loss,
                }, ckpt_path)
                marker = "  (best, saved)"
            print(f"step {step:5d} | train {train_loss:.4f} | val {val_loss:.4f} | lr {lr:.2e}{marker}")

    log_file.close()
    wall_min = (time.time() - t_start) / 60
    tokens_per_sec = cfg["max_steps"] * tokens_per_step / train_time

    append_run({
        "run_id": run_id, "n_layer": cfg["n_layer"], "n_head": cfg["n_head"],
        "n_embd": cfg["n_embd"], "block_size": cfg["block_size"], "max_lr": cfg["max_lr"],
        "max_steps": cfg["max_steps"], "ablation": cfg["ablation"], "params": params,
        "best_val_loss": f"{best_val:.4f}", "final_train_loss": f"{final_train_loss:.4f}",
        "tokens_per_sec": f"{tokens_per_sec:.0f}", "wall_time_min": f"{wall_min:.2f}",
    })
    print(f"done: best val {best_val:.4f} | {tokens_per_sec:,.0f} tok/s | {wall_min:.1f} min")


if __name__ == "__main__":
    main()
