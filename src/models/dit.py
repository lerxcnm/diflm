"""Block-causal flow-matching Diffusion Transformer operating on VAE latents.

Training uses a two-stream layout so every block is supervised in one forward pass:
  stream 0 (clean):  z0 for all blocks, block-causal attention among clean blocks
  stream 1 (noisy):  z_t for all blocks, each block attends to clean blocks < b and
                     to itself (bidirectionally), never to other noisy blocks.
Clean and noisy tokens share the same RoPE positions and are distinguished by a
type embedding and per-token timestep conditioning (clean tokens use t=1).
At inference the same function reduces to a single sequence
[clean history blocks | noisy target block] with a block-causal mask.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .blocks import (
    FourierRoPE,
    MLP,
    RotaryDiTAttention,
    TimestepEmbedder,
    block_causal_mask,
    block_causal_window_mask,
    modulate,
)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, rope: FourierRoPE, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = RotaryDiTAttention(d_model, n_heads, rope, dropout)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = MLP(d_model, d_ff, dropout)
        self.ada = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, attn_mask=None, positions=None):
        # c: [B, L, D] per-token conditioning
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(F.silu(c)).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_a, scale_a)
        x = x + gate_a * self.attn(h, attn_mask=attn_mask, positions=positions)
        h = modulate(self.norm2(x), shift_m, scale_m)
        x = x + gate_m * self.mlp(h)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        latent_dim: int = 16,
        block_size: int = 16,
        max_blocks: int = 16,
        d_model: int = 384,
        depth: int = 6,
        n_heads: int = 6,
        d_ff: int = 1536,
        dropout: float = 0.05,
        swa_window_blocks: int | None = None,
        global_attn_every: int | None = 4,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.swa_window_blocks = None if swa_window_blocks is None else int(swa_window_blocks)
        self.global_attn_every = None if global_attn_every is None else int(global_attn_every)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.config = dict(
            latent_dim=latent_dim,
            block_size=block_size,
            max_blocks=max_blocks,
            d_model=d_model,
            depth=depth,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            swa_window_blocks=self.swa_window_blocks,
            global_attn_every=self.global_attn_every,
            grad_checkpointing=self.grad_checkpointing,
        )
        self.latent_dim = latent_dim
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.max_seq_len = block_size * max_blocks
        self.d_model = d_model
        self.depth = depth

        head_dim = d_model // n_heads
        self.rope = FourierRoPE(head_dim, max_seq_len=self.max_seq_len)

        self.x_embed = nn.Linear(latent_dim, d_model)
        # 0 = clean historical block, 1 = noisy target block
        self.type_embed = nn.Embedding(2, d_model)
        self.t_embed = TimestepEmbedder(d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, n_heads, d_ff, self.rope, dropout) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Linear(d_model, 2 * d_model)
        self.final_linear = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

        self.apply(self._init_weights)
        # Re-zero zero-initialized AdaLN/final projections after generic init.
        for block in self.blocks:
            nn.init.zeros_(block.ada.weight)
            nn.init.zeros_(block.ada.bias)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def use_swa(self) -> bool:
        return self.swa_window_blocks is not None

    def is_global_layer(self, layer_idx: int) -> bool:
        """Whether layer index (0-based) uses full block-causal attention."""
        if self.swa_window_blocks is None:
            return True
        every = self.global_attn_every
        if not every or every <= 0:
            return False
        return (layer_idx + 1) % every == 0

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        attn_mask: torch.Tensor,
        type_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        sliding_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity for every token in z.

        z: [B, L, latent_dim]. t: [B] or [B, L] in [0, 1]. attn_mask: [L, L]
        full block-causal (or two-stream) boolean mask (True = attend).
        sliding_attn_mask: optional local-window version of ``attn_mask``; required
        by local layers when ``swa_window_blocks`` is set. type_ids: [L] or [B, L]
        of 0/1. positions: [L]. Returns [B, L, latent_dim].
        """
        b, length, _ = z.shape
        if t.ndim == 1:
            t = t[:, None].expand(b, length)
        if type_ids is None:
            type_ids = torch.zeros(length, dtype=torch.long, device=z.device)
        x = self.x_embed(z)
        type_emb = self.type_embed(type_ids.to(z.device))
        if type_emb.ndim == 2:
            type_emb = type_emb[None]
        x = x + type_emb
        x = self.drop(x)
        c = self.t_embed(t.reshape(-1)).reshape(b, length, self.d_model)
        for layer_idx, block in enumerate(self.blocks):
            if self.use_swa and not self.is_global_layer(layer_idx):
                if sliding_attn_mask is None:
                    raise ValueError(
                        "sliding_attn_mask is required for local layers when "
                        "swa_window_blocks is enabled"
                    )
                layer_mask = sliding_attn_mask
            else:
                layer_mask = attn_mask
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, c, layer_mask, positions, use_reentrant=False)
            else:
                x = block(x, c, layer_mask, positions)
        shift, scale = self.final_ada(F.silu(c)).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        return self.final_linear(x)


def two_stream_mask(n_blocks: int, block_size: int, device=None) -> torch.Tensor:
    """Attention mask for [clean blocks 0..B-1 | noisy blocks 0..B-1] (length 2L)."""
    length = n_blocks * block_size
    block = torch.arange(length, device=device) // block_size
    q_block = torch.cat([block, block])
    k_block = torch.cat([block, block])
    q_stream = torch.cat([
        torch.zeros(length, dtype=torch.bool, device=device),
        torch.ones(length, dtype=torch.bool, device=device),
    ])
    k_stream = q_stream
    # clean query -> clean keys with block <= q
    clean_allowed = (~q_stream[:, None]) & (~k_stream[None, :]) & (k_block[None, :] <= q_block[:, None])
    # noisy query -> clean keys with block < q, or noisy keys in the same block
    noisy_allowed = (
        q_stream[:, None] & (
            ((~k_stream[None, :]) & (k_block[None, :] < q_block[:, None]))
            | (k_stream[None, :] & (k_block[None, :] == q_block[:, None]))
        )
    )
    return clean_allowed | noisy_allowed


def two_stream_window_mask(
    n_blocks: int, block_size: int, window_blocks: int, device=None
) -> torch.Tensor:
    """Sliding-window version of ``two_stream_mask`` for local DiT layers.

    Clean block i attends clean blocks [i-W, i]; noisy block i attends clean blocks
    [i-W, i-1] plus its own noisy block. ``window_blocks=None`` returns the full mask.
    """
    base = two_stream_mask(n_blocks, block_size, device=device)
    if window_blocks is None:
        return base
    w = max(0, int(window_blocks))
    length = n_blocks * block_size
    block = torch.arange(length, device=device) // block_size
    all_blocks = torch.cat([block, block])
    block_diff = all_blocks[:, None] - all_blocks[None, :]
    return base & (block_diff <= w)


def sample_cfg_drop_mask(bsz: int, cfg_drop_prob: float, device, generator=None):
    """Per-sample boolean drop mask [B, 1, 1] for classifier-free-guidance dropout."""
    if cfg_drop_prob <= 0.0:
        return torch.zeros(bsz, 1, 1, dtype=torch.bool, device=device)
    if cfg_drop_prob >= 1.0:
        return torch.ones(bsz, 1, 1, dtype=torch.bool, device=device)
    return torch.rand(bsz, 1, 1, device=device, generator=generator) < cfg_drop_prob


def flow_loss_all_blocks(
    dit: DiT,
    z0_all: torch.Tensor,
    block_size: int,
    detach_clean: bool = False,
    t_blocks: torch.Tensor | None = None,
    eps: torch.Tensor | None = None,
    cfg_drop_prob: float = 0.0,
):
    """Two-stream flow-matching loss supervising every block in one forward pass.

    z0_all: [B, n_blocks, block_size, latent_dim] (may require grad in joint mode).
    With probability ``cfg_drop_prob`` per sample, all clean historical latents are
    replaced by zeros so the noisy stream learns the unconditional velocity field
    used by classifier-free guidance at inference.
    Returns (fm_mse, zero_velocity_mse, target_v, pred_target).
    """
    bsz, nb, t_len, dlat = z0_all.shape
    length = nb * t_len
    z0 = z0_all.reshape(bsz, length, dlat)
    if t_blocks is None:
        t_blocks = torch.rand(bsz, nb, device=z0.device, dtype=torch.float32)
    t_tok = t_blocks[:, :, None].expand(bsz, nb, t_len).reshape(bsz, length)
    if eps is None:
        eps = torch.randn(bsz, length, dlat, device=z0.device, dtype=torch.float32)
    t_exp = t_tok[:, :, None]
    z0_f = z0.float()
    z_t = (1.0 - t_exp) * eps + t_exp * z0_f
    target_v = z0_f - eps

    clean = z0_f.detach() if detach_clean else z0_f
    if cfg_drop_prob > 0.0:
        drop = sample_cfg_drop_mask(bsz, cfg_drop_prob, z0.device)
        clean = torch.where(drop, torch.zeros_like(clean), clean)
    seq = torch.cat([clean, z_t], dim=1)  # [B, 2L, D]
    ones = torch.ones(bsz, length, device=z0.device)
    t_seq = torch.cat([ones, t_tok], dim=1)
    type_ids = torch.cat([
        torch.zeros(length, dtype=torch.long, device=z0.device),
        torch.ones(length, dtype=torch.long, device=z0.device),
    ])
    positions = torch.cat([torch.arange(length, device=z0.device),
                           torch.arange(length, device=z0.device)])
    mask = two_stream_mask(nb, t_len, device=z0.device)
    swa_window = getattr(dit, "swa_window_blocks", None)
    sliding_mask = (
        two_stream_window_mask(nb, t_len, swa_window, device=z0.device)
        if swa_window is not None else None
    )
    pred = dit(
        seq, t_seq, attn_mask=mask, type_ids=type_ids, positions=positions,
        sliding_attn_mask=sliding_mask,
    )
    pred_target = pred[:, length:]
    fm = F.mse_loss(pred_target.float(), target_v)
    zero = target_v.pow(2).mean().detach()
    return fm, zero, target_v, pred_target


def predict_target_velocity(
    dit: DiT,
    history_latents: torch.Tensor,
    noisy_target: torch.Tensor,
    t_value: float,
) -> torch.Tensor:
    """Inference helper: predict target block velocity given clean history blocks.

    history_latents: [B, n_history * T, latent_dim] (may be empty on dim 1).
    noisy_target: [B, T, latent_dim]. t_value scalar. Returns [B, T, latent_dim].
    """
    bsz, hist_len, dlat = history_latents.shape
    t_len = noisy_target.shape[1]
    seq = torch.cat([history_latents.float(), noisy_target.float()], dim=1)
    total_len = hist_len + t_len
    t_seq = torch.ones(bsz, total_len, device=seq.device, dtype=torch.float32)
    t_seq[:, -t_len:] = float(t_value)
    type_ids = torch.zeros(total_len, dtype=torch.long, device=seq.device)
    type_ids[-t_len:] = 1
    positions = torch.arange(total_len, device=seq.device)
    n_blocks = total_len // t_len
    mask = block_causal_mask(n_blocks, t_len, device=seq.device)
    swa_window = getattr(dit, "swa_window_blocks", None)
    sliding_mask = (
        block_causal_window_mask(n_blocks, t_len, swa_window, device=seq.device)
        if swa_window is not None else None
    )
    pred = dit(
        seq, t_seq, attn_mask=mask, type_ids=type_ids, positions=positions,
        sliding_attn_mask=sliding_mask,
    )
    return pred[:, -t_len:].float()
