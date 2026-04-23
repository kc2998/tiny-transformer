"""Tiny Transformer implemented from scratch in PyTorch.

Components:
    RMSNorm
    SinusoidalPositionalEncoding
    CausalMultiHeadSelfAttention (returns attention weights for visualization)
    FeedForward (SwiGLU style)
    TransformerBlock (pre norm residual)
    TinyTransformer (token embedding, stacked blocks, output head)

The attention module is explicit (no torch.nn.MultiheadAttention) so we can
inspect the post softmax attention matrix for every head and every layer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        y = self.resid_drop(self.out(y))
        return (y, attn) if return_weights else (y, None)


class SwiGLUFeedForward(nn.Module):
    """Gated linear unit variant used in modern LLMs."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalMultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        a, attn = self.attn(self.norm1(x), return_weights=return_weights)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x, attn


@dataclass
class TransformerOutput:
    logits: torch.Tensor
    attentions: list[torch.Tensor] | None = None


class TinyTransformer(nn.Module):
    def __init__(self, cfg: Config, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_enc: nn.Module
        if cfg.use_positional_encoding and cfg.pe_type == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=4096)
        else:
            self.pos_enc = nn.Identity()
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm_out = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        # Weight tying keeps the model light and typically improves PPL.
        self.head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        tokens: torch.Tensor,
        return_attentions: bool = False,
    ) -> TransformerOutput:
        h = self.token_emb(tokens) * math.sqrt(self.cfg.d_model)
        h = self.pos_enc(h)
        h = self.emb_drop(h)
        attns: list[torch.Tensor] | None = [] if return_attentions else None
        for block in self.blocks:
            h, a = block(h, return_weights=return_attentions)
            if return_attentions and a is not None:
                attns.append(a.detach())
        h = self.norm_out(h)
        logits = self.head(h)
        return TransformerOutput(logits=logits, attentions=attns)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        out = prompt_ids.clone()
        for _ in range(max_new_tokens):
            context = out[:, -self.cfg.seq_len :]
            logits = self.forward(context).logits[:, -1, :]
            if temperature != 1.0:
                logits = logits / max(temperature, 1e-6)
            if top_k is not None and top_k > 0:
                v, _ = logits.topk(top_k, dim=-1)
                logits = torch.where(
                    logits < v[:, [-1]],
                    torch.full_like(logits, float("-inf")),
                    logits,
                )
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_tok], dim=1)
        return out


if __name__ == "__main__":
    cfg = Config()
    model = TinyTransformer(cfg, vocab_size=cfg.vocab_size)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    out = model(x, return_attentions=True)
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Logits shape: {tuple(out.logits.shape)}")
    print(f"Attention layers captured: {len(out.attentions)}")
    print(f"Attention shape per layer: {tuple(out.attentions[0].shape)}")
