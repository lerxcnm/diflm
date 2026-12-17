"""Fine-tune only the VAE decoder to tolerate off-manifold generated latents.

The Stage-1 encoder, token embeddings, and output head stay frozen, so prompt
encoding and the latent space seen by the DiT do not move. The decoder is trained
on posterior means plus Gaussian latent noise so that slightly imperfect latents
produced by ODE sampling still decode into fluent text.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.pipeline import PackedTokenDataset
from src.models.vae import BlockVAE
from src.training.common import (
    MetricLogger,
    atomic_save,
    autocast_ctx,
    fmt_secs,
    get_device,
    load_yaml,
    set_seed,
    use_bf16,
)
from src.training.losses import chunked_ce_stats, chunked_cross_entropy


@torch.no_grad()
def eval_noise_levels(model, loader, device, amp, max_batches, levels=(0.0, 0.3, 0.5), seed=777):
    model.eval()
    sums = {float(s): [] for s in levels}
    for bi, tokens in enumerate(loader):
        if bi >= max_batches:
            break
        tokens = tokens.to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            mu, _, _ = model.encode(tokens, sample=False)
            weight = model.token_embed.weight[: model.real_vocab_size]
            for s in levels:
                if s == 0.0:
                    z = mu
                else:
                    g = torch.Generator().manual_seed(seed + bi * 131 + int(s * 1000))
                    noise = torch.randn(mu.shape, generator=g).to(device).to(mu.dtype)
                    z = mu + float(s) * noise
                hidden = model.decode_hidden(z, tokens)
                ce, acc, _, _ = chunked_ce_stats(hidden, tokens, weight)
                sums[float(s)].append((ce, acc))
    out = {}
    for s, vals in sums.items():
        if vals:
            key = f"noise_{s:.1f}"
            out[f"{key}_ce"] = sum(v[0] for v in vals) / len(vals)
            out[f"{key}_acc"] = sum(v[1] for v in vals) / len(vals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vae_tinystories.yaml")
    ap.add_argument("--vae-ckpt", default="outputs/checkpoints/vae_best.pt")
    ap.add_argument("--out", default="outputs/checkpoints/vae_robust.pt")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--noise-min", type=float, default=0.1)
    ap.add_argument("--noise-max", type=float, default=0.6)
    ap.add_argument("--clean-prob", type=float, default=0.2)
    ap.add_argument("--val-every", type=int, default=300)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--metrics", default="outputs/metrics/decoder_ft.jsonl")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    amp = use_bf16(device)
    dcfg = cfg["data"]
    nw = dcfg.get("num_workers", 0)
    train_ds = PackedTokenDataset(dcfg["train_cache"], dcfg["seq_len"], dcfg["block_size"])
    val_ds = PackedTokenDataset(
        dcfg["val_cache"], dcfg["seq_len"], dcfg["block_size"],
        max_sequences=dcfg.get("val_max_sequences"),
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(32, len(val_ds)), shuffle=False, drop_last=False,
        num_workers=nw, pin_memory=device.type == "cuda", persistent_workers=nw > 0,
    )

    ck = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
    model = BlockVAE(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model"])
    # Freeze everything except the decoder transformer layers and final LN.
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for p in model.dec_layers.parameters():
        p.requires_grad_(True)
        params.append(p)
    for p in model.dec_ln.parameters():
        p.requires_grad_(True)
        params.append(p)
    n_train = sum(p.numel() for p in params)
    print(f"[decft] trainable params={n_train:,} (decoder only); rest frozen", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    logger = MetricLogger(args.metrics)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def validate(step):
        model.eval()
        m = eval_noise_levels(model, val_loader, device, amp, args.eval_batches)
        m.update({"type": "val", "step": step})
        logger.log(m)
        print(
            f"[decft][val {step}] ce0={m['noise_0.0_ce']:.3f} acc0={m['noise_0.0_acc']:.3f} "
            f"ce.3={m['noise_0.3_ce']:.3f} ce.5={m['noise_0.5_ce']:.3f}",
            flush=True,
        )
        return m

    def cycle(loader):
        while True:
            for b in loader:
                yield b

    it = iter(cycle(train_loader))
    t0 = time.time()
    ce_avg = 0.0
    log_n = 0
    last_val = validate(0)
    for step in range(1, args.steps + 1):
        tokens = next(it).to(device, non_blocking=True)
        bsz = tokens.shape[0]
        model.eval()
        with torch.no_grad():
            mu, _, _ = model.encode(tokens, sample=False)
        # Per-example noise scale; a fraction of examples stay clean.
        u = torch.rand(bsz, 1, 1, 1, device=device)
        sigma = args.noise_min + (args.noise_max - args.noise_min) * u
        clean = (torch.rand(bsz, 1, 1, 1, device=device) < args.clean_prob)
        sigma = torch.where(clean, torch.zeros_like(sigma), sigma)
        z_noisy = (mu + sigma * torch.randn_like(mu)).detach()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, amp):
            hidden = model.decode_hidden(z_noisy, tokens)
            weight = model.token_embed.weight[: model.real_vocab_size]
            ce = chunked_cross_entropy(hidden, tokens, weight)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        ce_avg += ce.detach().item()
        log_n += 1

        if step % 50 == 0 or step == 1:
            elapsed = time.time() - t0
            print(
                f"[decft] step {step}/{args.steps} ce={ce_avg / log_n:.3f} "
                f"lr={args.lr:.2e} elapsed={fmt_secs(elapsed)}",
                flush=True,
            )
            logger.log({"type": "train", "step": step, "ce": ce_avg / log_n,
                        "elapsed": elapsed})
            ce_avg = 0.0
            log_n = 0
        if step % args.val_every == 0:
            last_val = validate(step)
            atomic_save(
                {
                    "model": model.state_dict(),
                    "model_config": model.config,
                    "train_config": cfg,
                    "step": ck.get("step", 0),
                    "decoder_finetune_step": step,
                    "val_metrics": last_val,
                    "decoder_finetune_config": vars(args),
                    "noise_range": [args.noise_min, args.noise_max],
                },
                out_path,
            )
            print(f"[decft] saved {out_path}", flush=True)
    last_val = validate(args.steps)
    atomic_save(
        {
            "model": model.state_dict(),
            "model_config": model.config,
            "train_config": cfg,
            "step": ck.get("step", 0),
            "decoder_finetune_step": args.steps,
            "val_metrics": last_val,
            "decoder_finetune_config": vars(args),
            "noise_range": [args.noise_min, args.noise_max],
        },
        out_path,
    )
    print(f"[decft] done in {fmt_secs(time.time() - t0)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
