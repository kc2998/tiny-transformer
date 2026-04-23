"""Quantitative analyses derived from attention snapshots and model outputs.

All functions are pure (no training side effects) and operate on either a
saved history JSON or a freshly loaded model.
"""
from __future__ import annotations

from dataclasses import dataclass

import time

import numpy as np
import torch
import torch.nn as nn

from .evaluate import load_history, load_model
from .dataset import make_dataloaders


# ---------- Attention metrics on a single snapshot ----------

def attention_entropy(attn: np.ndarray) -> np.ndarray:
    """Shannon entropy of each row of each head.

    attn has shape (heads, T, T). Returns (heads, T).
    Entropy is taken in nats and only over the valid (non masked) keys per row.
    """
    eps = 1e-12
    heads, T, _ = attn.shape
    ent = np.zeros((heads, T), dtype=np.float64)
    for h in range(heads):
        for t in range(T):
            row = attn[h, t, : t + 1]
            row = np.clip(row, eps, 1.0)
            ent[h, t] = -np.sum(row * np.log(row))
    return ent


def average_attention_distance(attn: np.ndarray) -> np.ndarray:
    """Mean lookback distance per head.

    For each query position t, the expected value of (t minus k) under the
    attention distribution over keys k in [0, t]. Averaged over t >= 1.
    Returns shape (heads,).
    """
    heads, T, _ = attn.shape
    out = np.zeros(heads, dtype=np.float64)
    for h in range(heads):
        dists = []
        for t in range(1, T):
            row = attn[h, t, : t + 1]
            ks = np.arange(t + 1)
            dists.append(np.sum(row * (t - ks)))
        out[h] = float(np.mean(dists)) if dists else 0.0
    return out


def diagonal_mass(attn: np.ndarray, width: int = 1) -> np.ndarray:
    """Fraction of attention placed on positions within `width` of the query.

    width = 0 means exact diagonal (self attention to same position).
    width = 1 includes positions t and t minus 1, and so on.
    Returns shape (heads,).
    """
    heads, T, _ = attn.shape
    out = np.zeros(heads, dtype=np.float64)
    for h in range(heads):
        vals = []
        for t in range(T):
            lo = max(0, t - width)
            vals.append(attn[h, t, lo : t + 1].sum())
        out[h] = float(np.mean(vals))
    return out


# ---------- Trajectories across training epochs ----------

@dataclass
class AttentionTrajectory:
    epochs: list[int]
    entropy: np.ndarray   # (epochs, layers, heads)
    distance: np.ndarray  # (epochs, layers, heads)
    diagonal: np.ndarray  # (epochs, layers, heads)


def compute_attention_trajectory(run_name: str, width: int = 1) -> AttentionTrajectory:
    h = load_history(run_name)
    snaps = h["attention_snapshots"]
    epochs = sorted(int(k) for k in snaps)
    layers0 = np.array(snaps[str(epochs[0])][0])
    n_layers = len(snaps[str(epochs[0])])
    n_heads = layers0.shape[0]

    entropy = np.zeros((len(epochs), n_layers, n_heads))
    distance = np.zeros((len(epochs), n_layers, n_heads))
    diagonal = np.zeros((len(epochs), n_layers, n_heads))

    for ei, ep in enumerate(epochs):
        for li in range(n_layers):
            mat = np.array(snaps[str(ep)][li])  # (heads, T, T)
            entropy[ei, li] = attention_entropy(mat).mean(axis=1)
            distance[ei, li] = average_attention_distance(mat)
            diagonal[ei, li] = diagonal_mass(mat, width=width)

    return AttentionTrajectory(
        epochs=epochs, entropy=entropy, distance=distance, diagonal=diagonal
    )


# ---------- Per position loss on the validation set ----------

@torch.no_grad()
def per_position_loss(run_name: str, max_batches: int | None = None) -> np.ndarray:
    """Mean cross entropy at each position in the window, computed over val.

    Returns shape (seq_len,).
    """
    model, cfg, _ = load_model(run_name)
    _, val_loader, _ = make_dataloaders(cfg)
    device = next(model.parameters()).device
    loss_fn = nn.CrossEntropyLoss(reduction="none")

    totals = torch.zeros(cfg.seq_len, device=device)
    counts = torch.zeros(cfg.seq_len, device=device)
    for i, (x, y) in enumerate(val_loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x).logits  # (B, T, V)
        flat = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1)).view(y.shape)
        totals += flat.sum(dim=0)
        counts += flat.shape[0]
    return (totals / counts.clamp(min=1)).cpu().numpy()


# ---------- Induction head probe ----------

@torch.no_grad()
def induction_probe(run_name: str, pattern_len: int = 4, repeats: int = 3) -> dict:
    """Insert a random token pattern repeated in the context; measure whether
    any head attends from the second occurrence back to the first.

    Returns a dict with the probe token ids and the per layer per head score,
    defined as mean attention weight from position of second occurrence of
    each token to one past the first occurrence (the ideal induction target).
    """
    model, cfg, vocab_size = load_model(run_name)
    device = next(model.parameters()).device
    torch.manual_seed(cfg.seed)

    pattern = torch.randint(0, vocab_size, (pattern_len,), device=device)
    seq = pattern.repeat(repeats).unsqueeze(0)
    total_len = seq.shape[1]
    if total_len > cfg.seq_len:
        seq = seq[:, : cfg.seq_len]
        total_len = cfg.seq_len

    out = model(seq, return_attentions=True)
    scores = []
    for layer_attn in out.attentions:
        a = layer_attn[0].cpu().numpy()  # (heads, T, T)
        per_head = np.zeros(a.shape[0])
        n_valid = 0
        for t in range(pattern_len, total_len - 1):
            src = t - pattern_len + 1
            if 0 <= src <= t:
                per_head += a[:, t, src]
                n_valid += 1
        per_head /= max(n_valid, 1)
        scores.append(per_head)
    return {
        "pattern_len": pattern_len,
        "repeats": repeats,
        "tokens": seq[0].cpu().tolist(),
        "scores_per_layer": [s.tolist() for s in scores],  # list of (heads,)
    }


# ---------- Runtime and memory profiling ----------

def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def _time_forward_components(model, x, device, iters: int = 20) -> dict:
    """Time forward pass broken into embedding, per block (attn + ffn), head."""
    from .model import TinyTransformer  # local import to avoid cycles
    assert isinstance(model, TinyTransformer)

    timings = {"embedding": 0.0, "head": 0.0}
    for li in range(model.cfg.n_layers):
        timings[f"block{li}_attn"] = 0.0
        timings[f"block{li}_ffn"] = 0.0

    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        h = model.token_emb(x) * (model.cfg.d_model ** 0.5)
        h = model.pos_enc(h)
        h = model.emb_drop(h)
        _sync(device); timings["embedding"] += time.perf_counter() - t0

        for li, block in enumerate(model.blocks):
            _sync(device); t1 = time.perf_counter()
            a, _ = block.attn(block.norm1(h))
            h = h + a
            _sync(device); timings[f"block{li}_attn"] += time.perf_counter() - t1

            _sync(device); t2 = time.perf_counter()
            h = h + block.ffn(block.norm2(h))
            _sync(device); timings[f"block{li}_ffn"] += time.perf_counter() - t2

        _sync(device); t3 = time.perf_counter()
        h = model.norm_out(h)
        _ = model.head(h)
        _sync(device); timings["head"] += time.perf_counter() - t3

    return {k: v / iters * 1000.0 for k, v in timings.items()}  # ms per iter


def profile_step(run_name: str, iters: int = 20) -> dict:
    """Measure forward, backward, and optimizer timings on a real batch."""
    model, cfg, _ = load_model(run_name)
    device = next(model.parameters()).device
    train_loader, _, _ = make_dataloaders(cfg)
    x, y = next(iter(train_loader))
    x, y = x.to(device), y.to(device)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    # Warmup
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x).logits
        loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        optimizer.step()
    _sync(device)

    # End to end timing (forward + backward + step)
    phases = {"forward": 0.0, "backward": 0.0, "optim": 0.0, "dataload": 0.0}
    for _ in range(iters):
        _sync(device); t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x).logits
        loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
        _sync(device); phases["forward"] += time.perf_counter() - t0

        t1 = time.perf_counter()
        loss.backward()
        _sync(device); phases["backward"] += time.perf_counter() - t1

        t2 = time.perf_counter()
        optimizer.step()
        _sync(device); phases["optim"] += time.perf_counter() - t2

    phases = {k: v / iters * 1000.0 for k, v in phases.items()}

    # Data load cost: time fetching one batch from the DataLoader
    it = iter(train_loader)
    load_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = next(it)
        load_times.append(time.perf_counter() - t0)
    phases["dataload"] = float(np.mean(load_times) * 1000.0)

    # Component breakdown of forward pass
    components = _time_forward_components(model, x, device, iters=iters)

    return {
        "run_name": run_name,
        "device": str(device),
        "batch_shape": list(x.shape),
        "num_parameters": model.num_parameters(),
        "phase_ms": phases,
        "component_ms_forward": components,
    }


def memory_footprint(run_name: str, batch_size: int = 64) -> dict:
    """Theoretical per batch memory: parameters, grads, activations."""
    model, cfg, vocab = load_model(run_name)
    n_params = model.num_parameters()

    bytes_per = 4  # float32
    param_bytes = n_params * bytes_per
    grad_bytes = param_bytes
    adamw_state_bytes = 2 * param_bytes  # first and second moment

    T = cfg.seq_len
    d = cfg.d_model
    n_layers = cfg.n_layers
    n_heads = cfg.n_heads

    act_embed = batch_size * T * d * bytes_per
    act_qkv = batch_size * T * 3 * d * bytes_per
    act_attn = batch_size * n_heads * T * T * bytes_per  # softmax scores
    act_ffn = batch_size * T * cfg.d_ff * bytes_per * 2   # gate + up
    act_logits = batch_size * T * vocab * bytes_per

    act_per_layer = act_qkv + act_attn + act_ffn
    activations = act_embed + n_layers * act_per_layer + act_logits

    return {
        "run_name": run_name,
        "parameters_mb": param_bytes / 1024**2,
        "gradients_mb": grad_bytes / 1024**2,
        "adamw_state_mb": adamw_state_bytes / 1024**2,
        "activations_mb": activations / 1024**2,
        "attention_scores_mb": n_layers * act_attn / 1024**2,
        "total_training_mb": (param_bytes + grad_bytes + adamw_state_bytes + activations) / 1024**2,
    }


if __name__ == "__main__":
    import json
    traj = compute_attention_trajectory("baseline")
    print(f"epochs recorded: {traj.epochs}")
    print(f"entropy shape: {traj.entropy.shape}")
    print(f"distance final: {traj.distance[-1]}")
    print(f"diagonal final: {traj.diagonal[-1]}")
    ppl = per_position_loss("baseline", max_batches=20)
    print(f"per position loss (first 10): {ppl[:10]}")

    prof = profile_step("baseline")
    print("\nprofile_step(baseline):")
    print(json.dumps(prof, indent=2))
    mem = memory_footprint("baseline")
    print("\nmemory_footprint(baseline):")
    print(json.dumps(mem, indent=2))
