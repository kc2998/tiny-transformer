"""Small hyperparameter sweep to study stability.

Three learning rates and two model sizes. Kept small so the whole sweep
still runs in a few minutes on a laptop.
"""
from __future__ import annotations

from src.config import Config
from src.train import train


RUNS = [
    # Learning rate dimension (baseline lr = 3e-4)
    dict(run_name="lr_1e4", lr=1e-4),
    dict(run_name="lr_1e3", lr=1e-3),
    # Model size dimension (baseline d_model = 128)
    dict(run_name="dmodel_64", d_model=64, d_ff=128, n_heads=4),
    # Context length dimension (baseline seq_len = 64)
    dict(run_name="seqlen_32", seq_len=32, stride=16, snapshot_sample_seq_len=32),
    dict(run_name="seqlen_128", seq_len=128, stride=64, snapshot_sample_seq_len=32),
]


def main() -> None:
    for overrides in RUNS:
        cfg = Config(**overrides)
        print(f"\n=== Running {cfg.run_name} ===")
        train(cfg)


if __name__ == "__main__":
    main()
