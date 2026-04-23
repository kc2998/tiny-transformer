"""Ablation: train without positional encodings to quantify their role."""
from __future__ import annotations

from src.config import Config
from src.train import train


def main() -> None:
    cfg = Config(run_name="no_posenc", use_positional_encoding=False, pe_type="none")
    train(cfg)


if __name__ == "__main__":
    main()
