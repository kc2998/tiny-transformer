"""Byte Pair Encoding tokenizer for the Tiny Shakespeare corpus.

We cap the vocabulary at 500 tokens as required by the assignment. The
tokenizers library (Rust backed, used by HuggingFace) is allowed here because
the assignment only restricts the model implementation to pure PyTorch.
"""
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

from .config import CORPUS_PATH, TOKENIZER_PATH


def train_bpe(
    corpus_path: Path = CORPUS_PATH,
    vocab_size: int = 500,
    min_frequency: int = 2,
    save_path: Path = TOKENIZER_PATH,
) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train(files=[str(corpus_path)], trainer=trainer)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(save_path))
    return tok


def load_tokenizer(path: Path = TOKENIZER_PATH) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def get_or_train_tokenizer(
    corpus_path: Path = CORPUS_PATH,
    vocab_size: int = 500,
    min_frequency: int = 2,
    save_path: Path = TOKENIZER_PATH,
    force: bool = False,
) -> Tokenizer:
    if save_path.exists() and not force:
        return load_tokenizer(save_path)
    return train_bpe(corpus_path, vocab_size, min_frequency, save_path)


def encode_corpus(tok: Tokenizer, corpus_path: Path = CORPUS_PATH) -> list[int]:
    text = Path(corpus_path).read_text(encoding="utf-8")
    return tok.encode(text).ids


if __name__ == "__main__":
    tok = get_or_train_tokenizer(force=True)
    vocab = tok.get_vocab_size()
    ids = encode_corpus(tok)
    print(f"Vocab size: {vocab}")
    print(f"Corpus length in tokens: {len(ids):,}")
    print(f"Sample decode: {tok.decode(ids[:40])!r}")
