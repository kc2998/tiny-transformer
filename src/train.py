"""Training loop for the Tiny Transformer.

Records per step train loss, per epoch validation loss and perplexity, and
saves a snapshot of the attention matrices for a fixed probe sequence after
every epoch so we can visualize how attention evolves during training.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import CHECKPOINTS_DIR, Config, pick_device, seed_all
from .dataset import make_dataloaders
from .model import TinyTransformer


def _linear_warmup_cosine(step: int, warmup: int, total: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


@torch.no_grad()
def evaluate_loss(model: TinyTransformer, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x).logits
        loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
        total_tokens += y.numel()
    model.train()
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def snapshot_attention(
    model: TinyTransformer,
    probe_tokens: torch.Tensor,
    device: torch.device,
) -> list[np.ndarray]:
    model.eval()
    out = model(probe_tokens.to(device), return_attentions=True)
    model.train()
    return [a.squeeze(0).cpu().numpy() for a in out.attentions]


def train(cfg: Config) -> dict:
    seed_all(cfg.seed)
    device = pick_device()

    train_loader, val_loader, splits = make_dataloaders(cfg)
    model = TinyTransformer(cfg, vocab_size=splits.vocab_size).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )
    total_steps = cfg.epochs * len(train_loader)

    probe_start = len(splits.train_ids) // 3
    probe_ids = splits.train_ids[probe_start : probe_start + cfg.snapshot_sample_seq_len]
    probe_tokens = torch.from_numpy(probe_ids).long().unsqueeze(0)

    history = {
        "config": cfg.to_dict(),
        "vocab_size": splits.vocab_size,
        "num_parameters": model.num_parameters(),
        "train_steps": [],
        "train_loss_step": [],
        "val_loss_epoch": [],
        "val_ppl_epoch": [],
        "epoch_time_sec": [],
        "probe_tokens": probe_ids.tolist(),
        "attention_snapshots": {},  # epoch -> list per layer of (heads, T, T)
    }

    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    global_step = 0
    model.train()

    run_dir = CHECKPOINTS_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot at initialization (epoch 0).
    init_attn = snapshot_attention(model, probe_tokens, device)
    history["attention_snapshots"]["0"] = [a.tolist() for a in init_attn]

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            lr_now = _linear_warmup_cosine(global_step, cfg.warmup_steps, total_steps, cfg.lr)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            logits = model(x).logits
            loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            if global_step % cfg.log_every == 0:
                history["train_steps"].append(global_step)
                history["train_loss_step"].append(float(loss.item()))
            global_step += 1

        val_loss = evaluate_loss(model, val_loader, device)
        val_ppl = math.exp(val_loss)
        history["val_loss_epoch"].append(val_loss)
        history["val_ppl_epoch"].append(val_ppl)
        history["epoch_time_sec"].append(time.time() - t0)

        if cfg.snapshot_every_epoch:
            ep_attn = snapshot_attention(model, probe_tokens, device)
            history["attention_snapshots"][str(epoch)] = [a.tolist() for a in ep_attn]

        print(
            f"[{cfg.run_name}] epoch {epoch:02d}  "
            f"val_loss={val_loss:.4f}  val_ppl={val_ppl:.2f}  "
            f"time={history['epoch_time_sec'][-1]:.1f}s"
        )

    ckpt = {
        "state_dict": model.state_dict(),
        "config": cfg.to_dict(),
        "vocab_size": splits.vocab_size,
    }
    torch.save(ckpt, run_dir / "model.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[{cfg.run_name}] saved model and history to {run_dir}")
    return history


if __name__ == "__main__":
    train(Config())
