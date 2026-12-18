"""Pre-encode packed token shards into memory-mapped frozen-VAE latents.

The encoder is run once in eval mode with ``sample=False`` (posterior mean ``mu``)
per block. Output is a ``.npy`` memmap of shape
``(num_blocks, block_size, latent_dim)`` plus a JSON metadata sidecar (same stem,
``.json``) recording block size, latent dim, block count, and source checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.vae import BlockVAE
from src.training.common import (
    autocast_ctx,
    get_device,
    load_stage_config,
    use_bf16,
)


def metadata_path_for(path: str | Path) -> Path:
    return Path(path).with_suffix(".json")


def load_preencoded_metadata(path: str | Path) -> dict:
    """Read the JSON sidecar; fall back to array shape metadata if absent."""
    p = Path(path)
    candidates = (p.with_suffix(".json"), Path(str(p) + ".json"))
    for cand in candidates:
        if cand.exists():
            return json.loads(cand.read_text())
    return {}


class PreencodedLatentDataset(torch.utils.data.Dataset):
    """Contiguous ``num_blocks_per_seq`` block windows from a latent memmap."""

    def __init__(
        self,
        path: str | Path,
        seq_len: int = 256,
        block_size: int | None = None,
        num_blocks_per_seq: int | None = None,
        max_sequences: int | None = None,
    ):
        self.path = str(path)
        self.latents = np.load(self.path, mmap_mode="r")
        if self.latents.ndim != 3:
            raise ValueError(
                f"Expected latent memmap shape (num_blocks, block_size, latent_dim), "
                f"got {self.latents.shape}"
            )
        self.metadata = load_preencoded_metadata(self.path)
        total_blocks, meta_block_size, meta_latent_dim = self.latents.shape
        if self.metadata:
            declared = (
                int(self.metadata.get("block_size", meta_block_size)),
                int(self.metadata.get("latent_dim", meta_latent_dim)),
                int(self.metadata.get("num_blocks", total_blocks)),
            )
            if declared != (meta_block_size, meta_latent_dim, total_blocks):
                raise ValueError(
                    "Latent cache metadata does not match memmap shape: "
                    f"declared={declared}, actual={(total_blocks, meta_block_size, meta_latent_dim)}"
                )
        if block_size is not None and int(block_size) != meta_block_size:
            raise ValueError(
                f"block_size={block_size} does not match latent cache block_size={meta_block_size}"
            )
        if num_blocks_per_seq is None:
            if int(seq_len) % meta_block_size != 0:
                raise ValueError(f"seq_len={seq_len} is not divisible by block_size={meta_block_size}")
            num_blocks_per_seq = int(seq_len) // meta_block_size
        self.block_size = int(meta_block_size)
        self.latent_dim = int(meta_latent_dim)
        self.num_blocks = int(total_blocks)
        self.num_blocks_per_seq = int(num_blocks_per_seq)
        if self.num_blocks_per_seq <= 0:
            raise ValueError("num_blocks_per_seq must be positive")
        n = self.num_blocks // self.num_blocks_per_seq
        if max_sequences is not None:
            n = min(n, int(max_sequences))
        self.n_sequences = int(n)

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx += self.n_sequences
        if idx < 0 or idx >= self.n_sequences:
            raise IndexError(idx)
        start = idx * self.num_blocks_per_seq
        arr = np.array(
            self.latents[start:start + self.num_blocks_per_seq],
            dtype=self.latents.dtype,
            copy=True,
        )
        return torch.from_numpy(arr)


def preencode_latents(
    *,
    config_path: str | Path,
    vae_ckpt: str | Path,
    tokens_path: str | Path,
    out_path: str | Path,
    batch_size: int = 256,
    dtype: str = "float16",
) -> dict:
    """Encode all complete blocks in ``tokens_path`` and write memmap + metadata."""
    if dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported dtype {dtype!r}; choose 'float16' or 'float32'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    cfg = load_stage_config(config_path, stage="vae", output_dir="outputs")
    ck = torch.load(vae_ckpt, map_location="cpu", weights_only=False)
    model = BlockVAE(**ck["model_config"])
    model.load_state_dict(ck["model"])
    model.eval()
    device = get_device()
    model.to(device)
    amp = use_bf16(device)
    block_size = int(model.block_size)
    latent_dim = int(model.latent_dim)
    cfg_block = cfg.get("data", {}).get("block_size")
    if cfg_block is not None and int(cfg_block) != block_size:
        raise ValueError(
            f"Config data.block_size={cfg_block} does not match VAE block_size={block_size}"
        )

    tokens = np.load(tokens_path, mmap_mode="r").reshape(-1)
    num_blocks = int(tokens.size // block_size)
    if num_blocks <= 0:
        raise ValueError("Token shard has no complete blocks")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np_dtype = np.float16 if dtype == "float16" else np.float32
    out_memmap = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np_dtype,
        shape=(num_blocks, block_size, latent_dim),
    )

    done = 0
    batches = 0
    with torch.no_grad():
        while done < num_blocks:
            chunk = min(int(batch_size), num_blocks - done)
            tok_np = np.asarray(
                tokens[done * block_size:(done + chunk) * block_size], dtype=np.int64
            )
            tok = torch.from_numpy(tok_np).to(device).reshape(chunk, 1, block_size)
            with autocast_ctx(device, amp):
                mu, _, _ = model.encode(tok, sample=False)
            arr = (
                mu.detach().float().cpu().numpy()
                .reshape(chunk, block_size, latent_dim)
                .astype(np_dtype, copy=False)
            )
            out_memmap[done:done + chunk] = arr
            done += chunk
            batches += 1
            if batches % 20 == 0 or done == num_blocks:
                print(
                    f"[preencode] {done}/{num_blocks} blocks "
                    f"({done / num_blocks * 100:.1f}%)",
                    flush=True,
                )
    out_memmap.flush()
    del out_memmap

    metadata = {
        "block_size": block_size,
        "latent_dim": latent_dim,
        "num_blocks": num_blocks,
        "vae_ckpt": str(vae_ckpt),
        "tokens_path": str(tokens_path),
        "dtype": dtype,
        "num_tokens_used": int(num_blocks * block_size),
        "batch_size": int(batch_size),
        "config": str(config_path),
    }
    meta_path = metadata_path_for(out_path)
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(
        f"[preencode] wrote {num_blocks} blocks to {out_path} "
        f"(shape={(num_blocks, block_size, latent_dim)}, dtype={dtype})",
        flush=True,
    )
    return metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--vae-ckpt", required=True)
    ap.add_argument("--tokens-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=256,
                    help="number of latent blocks encoded per forward batch")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = ap.parse_args()
    preencode_latents(
        config_path=args.config,
        vae_ckpt=args.vae_ckpt,
        tokens_path=args.tokens_path,
        out_path=args.out,
        batch_size=args.batch_size,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
