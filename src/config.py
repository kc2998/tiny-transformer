"""Central configuration for HW3 Tiny Transformer.

All experiments import constants from here so the notebook, training script,
and ablations stay in sync.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "shakespeare_tiny_corpus.txt"
FIGURES_DIR = ROOT / "figures"
CHECKPOINTS_DIR = ROOT / "checkpoints"
TOKENIZER_PATH = CHECKPOINTS_DIR / "bpe_tokenizer.json"

for p in (FIGURES_DIR, CHECKPOINTS_DIR):
    p.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    # Tokenizer
    vocab_size: int = 500
    min_frequency: int = 2

    # Sequence
    seq_len: int = 64
    stride: int = 32
    val_fraction: float = 0.20

    # Model
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    use_positional_encoding: bool = True
    pe_type: str = "sinusoidal"  # {"sinusoidal", "none"}

    # Training
    batch_size: int = 64
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 200
    label_smoothing: float = 0.0

    # Logging and snapshots
    seed: int = 42
    log_every: int = 50
    snapshot_every_epoch: bool = True
    snapshot_sample_seq_len: int = 32

    # Generation
    gen_max_new_tokens: int = 120
    gen_temperature: float = 0.9
    gen_top_k: int = 20

    # Run identity (set per experiment)
    run_name: str = "baseline"

    def to_dict(self) -> dict:
        return asdict(self)


# Nature style plotting constants borrowed from the HW2 reference.
STYLE = {
    "figsize_2x2": (7.09, 4.0),
    "figsize_1x2": (7.09, 3.0),
    "figsize_1x1": (3.5, 3.0),
    "figsize_1x3": (7.09, 2.6),
    "dpi_save": 300,
    "font_family": "Arial",
    "font_size": 7,
    "tick_size": 6,
    "legend_size": 6,
    "title_size": 7,
    "axes_linewidth": 0.5,
    "tick_width": 0.5,
    "tick_length": 3,
    "line_width": 1.0,
    "colors": {
        "primary": "#1B9E77",   # teal
        "secondary": "#E7298A", # magenta
        "accent_a": "#8073AC",  # muted purple
        "accent_b": "#E08214",  # warm orange
        "neutral": "#555555",
    },
    "cmap_sequential": "Purples",
    "cmap_attention": "viridis",
    "cmap_diverging": "PuOr_r",
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # Deterministic algorithms where feasible on small models.
    os.environ["PYTHONHASHSEED"] = str(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
