"""Train the baseline Tiny Transformer."""
from __future__ import annotations

from src.config import Config
from src.train import train


def main() -> None:
    cfg = Config(run_name="baseline")
    train(cfg)


if __name__ == "__main__":
    main()
