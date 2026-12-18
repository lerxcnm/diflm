"""Shared transformer building blocks: attention, RoPE, AdaLN, and block-causal masks."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sdpa(q, k, v, attn_mask=None, is_causal=False, dropout_p=0.0):
    """Scaled dot-product attention with q,k,v shaped [B, H, L, D]."""
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=is_causal, dropout_p=dropout_p
    )


def causal_bool_mask(length: int, device=None) -> torch.Tensor:
    """Lower-triangular boolean mask, True = may attend."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))


def block_causal_mask(n_blocks: int, block_size: int, device=None) -> torch.Tensor:
    """Block-causal mask: bidirectional inside a block, causal across blocks.

    Query in block i can attend to every token in blocks j <= i, and never to j > i.
    Shape [L, L] with L = n_blocks * block_size; True means attention is allowed.
    """
    length = n_blocks * block_size
    block_ids = torch.arange(length, device=device) // block_size
    return block_ids[None, :] <= block_ids[:, None]


def block_causal_window_mask(
    n_blocks: int, block_size: int, window_blocks: int, device=None
) -> torch.Tensor:
    """Block-causal mask restricted to a local block window.

    A query in block i attends to its own block and at most ``window_blocks``
    previous blocks (blocks j with ``i - window_blocks <= j <= i``). This is the
    inference-layout mask for ``[clean history blocks | noisy target block]``: the
    last noisy block sees its own block plus the previous W clean blocks. Passing
    ``window_blocks=None`` returns the full block-causal mask.
    """
    base = block_causal_mask(n_blocks, block_size, device=device)
    if window_blocks is None:
        return base
    w = max(0, int(window_blocks))
    length = n_blocks * block_size
    block_ids = torch.arange(length, device=device) // block_size
    return base & ((block_ids[:, None] - block_ids[None, :]) <= w)


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, is_causal=False):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        y = sdpa(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out_drop(self.out(y))


class CrossAttention(nn.Module):
    def __init__(self, d_model: int, kv_dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(kv_dim, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x, context, attn_mask=None):
        b, n, d = x.shape
        m = context.shape[1]
        q = self.q(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(context).view(b, m, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        y = sdpa(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out_drop(self.out(y))


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x), approximate="tanh")))


class FourierRoPE(nn.Module):
    """Rotary position embedding, applied to q/k shaped [B, H, L, D]."""

    def __init__(self, head_dim: int, max_seq_len: int = 256, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)  # [L, D/2]
        # Rotation pairs are the two halves of the head dimension.
        freqs = torch.cat([freqs, freqs], dim=-1)  # [L, D]
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k, positions=None):
        # q, k: [B, H, L, D]
        seq_len = q.shape[2]
        if positions is None:
            cos = self.cos[:seq_len].to(q.dtype)[None, None, :, :]
            sin = self.sin[:seq_len].to(q.dtype)[None, None, :, :]
        else:
            cos = self.cos[positions].to(q.dtype)[None, None, :, :]
            sin = self.sin[positions].to(q.dtype)[None, None, :, :]
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q, k


class RotaryDiTAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope: FourierRoPE, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope = rope
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, positions=None):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = self.rope(q, k, positions=positions)
        y = sdpa(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out_drop(self.out(y))


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of scalar t followed by an MLP."""

    def __init__(self, d_model: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or d_model
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.SiLU(), nn.Linear(hidden, d_model)
        )

    @staticmethod
    def sinusoidal(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t):
        return self.mlp(self.sinusoidal(t, self.d_model).to(self.mlp[0].weight.dtype))


def modulate(x, shift, scale):
    return x * (1.0 + scale) + shift
