"""Per-block Text VAE: bidirectional masked encoder + causal cross-attending decoder."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CrossAttention, MLP, SelfAttention


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_latent: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = SelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, d_latent, n_heads, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, causal: bool = True):
        x = x + self.drop(self.self_attn(self.ln1(x), is_causal=causal))
        x = x + self.drop(self.cross_attn(self.ln2(x), memory))
        x = x + self.drop(self.mlp(self.ln3(x)))
        return x


class BlockVAE(nn.Module):
    """Text VAE operating independently on each block of ``block_size`` tokens.

    Each token yields one diagonal-Gaussian latent token of dimension ``latent_dim``.
    Latent shape is [B, n_blocks, block_size, latent_dim].
    """

    def __init__(
        self,
        vocab_size: int,
        real_vocab_size: int | None = None,
        mask_token_id: int | None = None,
        bos_token_id: int = 50256,
        d_model: int = 256,
        n_enc_layers: int = 4,
        n_dec_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 768,
        latent_dim: int = 16,
        block_size: int = 16,
        max_blocks: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size,
            real_vocab_size=real_vocab_size or vocab_size,
            mask_token_id=mask_token_id if mask_token_id is not None else vocab_size - 1,
            bos_token_id=bos_token_id,
            d_model=d_model,
            n_enc_layers=n_enc_layers,
            n_dec_layers=n_dec_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            latent_dim=latent_dim,
            block_size=block_size,
            max_blocks=max_blocks,
            dropout=dropout,
        )
        self.vocab_size = vocab_size
        self.real_vocab_size = self.config["real_vocab_size"]
        self.mask_token_id = self.config["mask_token_id"]
        self.bos_token_id = bos_token_id
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.block_size = block_size
        self.max_blocks = max_blocks

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, block_size, d_model))
        self.embed_drop = nn.Dropout(dropout)

        self.enc_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)]
        )
        self.enc_ln = nn.LayerNorm(d_model)
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

        self.dec_layers = nn.ModuleList(
            [DecoderLayer(d_model, latent_dim, n_heads, d_ff, dropout) for _ in range(n_dec_layers)]
        )
        self.dec_ln = nn.LayerNorm(d_model)

        self.apply(self._init_weights)
        nn.init.normal_(self.pos_embed, std=0.02)
        for block in list(self.enc_layers) + list(self.dec_layers):
            nn.init.zeros_(block.mlp.fc2.weight)
            nn.init.zeros_(block.mlp.fc2.bias)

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

    def encode(self, tokens: torch.Tensor, mask: torch.Tensor | None = None, sample: bool = True):
        """Encode tokens [B, nb, T] -> mu, logvar, z each [B, nb, T, latent_dim]."""
        b, nb, t = tokens.shape
        x_tokens = tokens
        if mask is not None:
            x_tokens = torch.where(mask, torch.full_like(tokens, self.mask_token_id), tokens)
        x = self.token_embed(x_tokens) + self.pos_embed[:, :t].to(self.token_embed.weight.dtype)
        x = self.embed_drop(x).reshape(b * nb, t, self.d_model)
        for layer in self.enc_layers:
            x = layer(x)
        x = self.enc_ln(x)
        mu = self.to_mu(x)
        logvar = self.to_logvar(x).clamp(-10.0, 10.0)
        if sample:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        shape = (b, nb, t, self.latent_dim)
        return mu.reshape(shape), logvar.reshape(shape), z.reshape(shape)

    def _decoder_hidden(self, inp: torch.Tensor, memory: torch.Tensor):
        """inp [N, L] decoder input ids; memory [N, T, latent_dim] -> hidden [N, L, D]."""
        n, length = inp.shape
        x = self.token_embed(inp) + self.pos_embed[:, :length].to(self.token_embed.weight.dtype)
        x = self.embed_drop(x)
        for layer in self.dec_layers:
            x = layer(x, memory)
        return self.dec_ln(x)

    def decode_hidden(self, z: torch.Tensor, targets: torch.Tensor):
        """Teacher-forced decoder hidden states for every target token.

        z: [B, nb, T, latent_dim], targets: [B, nb, T] -> hidden [B, nb, T, D].
        """
        b, nb, t, d = z.shape
        memory = z.reshape(b * nb, t, d)
        tg = targets.reshape(b * nb, t)
        bos = torch.full((b * nb, 1), self.bos_token_id, dtype=tg.dtype, device=tg.device)
        inp = torch.cat([bos, tg[:, :-1]], dim=1)
        h = self._decoder_hidden(inp, memory)
        return h.reshape(b, nb, t, self.d_model)

    def decode_logits(self, z: torch.Tensor, targets: torch.Tensor):
        """Teacher-forced next-token logits for every token in targets.

        z: [B, nb, T, latent_dim], targets: [B, nb, T] -> logits [B, nb, T, real_vocab].
        """
        h = self.decode_hidden(z, targets)
        head_weight = self.token_embed.weight[: self.real_vocab_size]
        logits = F.linear(h, head_weight)
        return logits

    @torch.no_grad()
    def decode_block_tokens(
        self,
        z: torch.Tensor,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> torch.Tensor:
        """Autoregressively decode latent blocks z [N, T, latent_dim] -> ids [N, T]."""
        n = z.shape[0]
        device = z.device
        tokens = torch.full((n, 1), self.bos_token_id, dtype=torch.long, device=device)
        max_len = z.shape[1]
        head_weight = self.token_embed.weight[: self.real_vocab_size]
        for _ in range(max_len):
            h = self._decoder_hidden(tokens, z)
            logits = F.linear(h[:, -1], head_weight).float()
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1)
            else:
                logits = logits / temperature
                if top_k and top_k > 0:
                    k = min(top_k, logits.shape[-1])
                    vals, idx = torch.topk(logits, k, dim=-1)
                    probs = torch.softmax(vals, dim=-1)
                    choice = torch.multinomial(probs, 1)
                    next_tok = idx.gather(-1, choice).squeeze(-1)
                else:
                    next_tok = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(-1)
            tokens = torch.cat([tokens, next_tok[:, None]], dim=1)
        return tokens[:, 1:]

    @torch.no_grad()
    def decode_block_beam(self, z: torch.Tensor, num_beams: int = 4) -> torch.Tensor:
        """Beam-search decode latent blocks z [N, T, latent_dim] -> ids [N, T]."""
        assert z.shape[0] == 1, "beam decoding is implemented for one block at a time"
        head_weight = self.token_embed.weight[: self.real_vocab_size]
        t_len = z.shape[1]
        memory = z.expand(num_beams, t_len, z.shape[-1]).contiguous()
        tokens = torch.full((num_beams, 1), self.bos_token_id, dtype=torch.long,
                            device=z.device)
        scores = torch.zeros(num_beams, device=z.device, dtype=torch.float32)
        scores[1:] = -1e9
        for _ in range(t_len):
            h = self._decoder_hidden(tokens, memory)
            logp = F.log_softmax(F.linear(h[:, -1], head_weight).float(), dim=-1)
            total = scores[:, None] + logp
            flat = total.reshape(-1)
            k = min(num_beams * 2, flat.numel())
            top_vals, top_idx = torch.topk(flat, k)
            # Keep the best num_beams distinct beam/token choices (prefixes are distinct,
            # so top-k entries are already unique).
            top_vals = top_vals[:num_beams]
            top_idx = top_idx[:num_beams]
            parent = top_idx // logp.shape[-1]
            tok = top_idx % logp.shape[-1]
            tokens = torch.cat([tokens[parent], tok[:, None]], dim=1)
            scores = top_vals
        best = int(scores.argmax().item())
        return tokens[best:best + 1, 1:]
