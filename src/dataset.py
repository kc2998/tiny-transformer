"""Sliding window dataset for next token prediction on the Shakespeare corpus."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .tokenizer import encode_corpus, get_or_train_tokenizer


@dataclass
class TokenSplits:
    train_ids: np.ndarray
    val_ids: np.ndarray
    vocab_size: int


def build_token_splits(cfg: Config) -> TokenSplits:
    tok = get_or_train_tokenizer(vocab_size=cfg.vocab_size, min_frequency=cfg.min_frequency)
    ids = np.array(encode_corpus(tok), dtype=np.int64)
    split_idx = int(len(ids) * (1.0 - cfg.val_fraction))
    return TokenSplits(
        train_ids=ids[:split_idx],
        val_ids=ids[split_idx:],
        vocab_size=tok.get_vocab_size(),
    )


class SlidingWindowDataset(Dataset):
    """Overlapping windows of length seq_len+1 so input/target are shifted by one."""

    def __init__(self, token_ids: np.ndarray, seq_len: int, stride: int):
        if len(token_ids) <= seq_len + 1:
            raise ValueError(
                f"Corpus has {len(token_ids)} tokens, need more than seq_len+1={seq_len+1}."
            )
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.stride = stride
        self.starts = np.arange(0, len(token_ids) - seq_len - 1, stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = int(self.starts[idx])
        window = self.token_ids[s : s + self.seq_len + 1]
        x = torch.from_numpy(window[:-1]).long()
        y = torch.from_numpy(window[1:]).long()
        return x, y


def make_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader, TokenSplits]:
    splits = build_token_splits(cfg)
    train_ds = SlidingWindowDataset(splits.train_ids, cfg.seq_len, cfg.stride)
    val_ds = SlidingWindowDataset(splits.val_ids, cfg.seq_len, cfg.stride)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False, num_workers=0
    )
    return train_loader, val_loader, splits


if __name__ == "__main__":
    cfg = Config()
    tl, vl, splits = make_dataloaders(cfg)
    print(f"Vocab: {splits.vocab_size}")
    print(f"Train tokens: {len(splits.train_ids):,}  Val tokens: {len(splits.val_ids):,}")
    print(f"Train windows: {len(tl.dataset):,}  Val windows: {len(vl.dataset):,}")
    x, y = next(iter(tl))
    print(f"Batch x: {tuple(x.shape)}  y: {tuple(y.shape)}")
