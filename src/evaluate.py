"""Load a trained checkpoint, compute validation perplexity, and sample text."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import CHECKPOINTS_DIR, Config, pick_device
from .dataset import make_dataloaders
from .model import TinyTransformer
from .tokenizer import load_tokenizer
from .train import evaluate_loss


def load_model(run_name: str, device: torch.device | None = None) -> tuple[TinyTransformer, Config, int]:
    device = device or pick_device()
    ckpt = torch.load(CHECKPOINTS_DIR / run_name / "model.pt", map_location=device)
    cfg = Config(**ckpt["config"])
    vocab_size = ckpt["vocab_size"]
    model = TinyTransformer(cfg, vocab_size=vocab_size).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, vocab_size


def load_history(run_name: str) -> dict:
    return json.loads((CHECKPOINTS_DIR / run_name / "history.json").read_text())


def compute_val_perplexity(run_name: str) -> float:
    model, cfg, _ = load_model(run_name)
    _, val_loader, _ = make_dataloaders(cfg)
    loss = evaluate_loss(model, val_loader, next(model.parameters()).device)
    import math
    return math.exp(loss)


def generate_samples(
    run_name: str,
    prompts: list[str],
    max_new_tokens: int = 120,
    temperature: float = 0.9,
    top_k: int = 20,
) -> list[dict]:
    tok = load_tokenizer()
    model, cfg, _ = load_model(run_name)
    device = next(model.parameters()).device

    results = []
    for prompt in prompts:
        ids = tok.encode(prompt).ids
        if not ids:
            ids = [tok.token_to_id("<bos>") or 0]
        x = torch.tensor([ids], device=device)
        out_ids = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        text = tok.decode(out_ids[0].tolist())
        results.append({"prompt": prompt, "completion": text})
    return results


if __name__ == "__main__":
    ppl = compute_val_perplexity("baseline")
    print(f"Validation perplexity: {ppl:.2f}")
    for item in generate_samples("baseline", ["ROMEO:", "HAMLET:", "To be"]):
        print("\nPROMPT:", item["prompt"])
        print(item["completion"])
