"""Stage 1: train the per-block Text VAE on real tokenized text."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.pipeline import PackedTokenDataset, get_tokenizer
from src.models.vae import BlockVAE
from src.training.common import (
    DeterministicBatchStream,
    MetricLogger,
    apply_hardware_scaling,
    atomic_save,
    autocast_ctx,
    build_adamw,
    build_training_checkpoint,
    capture_rng_state,
    fmt_secs,
    get_device,
    load_optimizer_scheduler,
    load_stage_config,
    lr_lambda,
    restore_rng_state,
    set_seed,
    use_bf16,
)
from src.training.losses import chunked_ce_stats, chunked_cross_entropy


def build_model(cfg: dict, device) -> BlockVAE:
    _, real_vocab, mask_id = get_tokenizer()
    m = cfg["model"]
    return BlockVAE(
        vocab_size=mask_id + 1,
        real_vocab_size=real_vocab,
        mask_token_id=mask_id,
        d_model=m["d_model"],
        n_enc_layers=m["n_enc_layers"],
        n_dec_layers=m["n_dec_layers"],
        n_heads=m["n_heads"],
        d_ff=m["d_ff"],
        latent_dim=m["latent_dim"],
        block_size=cfg["data"]["block_size"],
        max_blocks=cfg["data"]["seq_len"] // cfg["data"]["block_size"],
        dropout=m.get("dropout", 0.1),
    ).to(device)


def eval_mask(shape, p: float, seed: int, device):
    if p <= 0:
        return None
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=g).to(device) < p)


@torch.no_grad()
def evaluate_vae(model, loader, device, amp, cfg, max_batches: int, seed: int = 1234):
    model.eval()
    free_bits = cfg["train"]["free_bits"]
    p_mask = cfg["train"]["mask_prob"]
    results = {}
    for pass_idx, (tag, p) in enumerate([("clean", 0.0), ("masked", p_mask)]):
        ce_sum = acc_sum = 0.0
        sel_correct = 0
        sel_total = 0
        kl_sum = klfree_sum = 0.0
        kl_dim_sum = None
        std_sum = mu_sq_sum = 0.0
        n_batches = n_seqs = n_tokens = 0
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            tokens = batch.to(device, non_blocking=True)
            mask = eval_mask(tokens.shape, p, seed + pass_idx * 10000 + bi, device)
            with autocast_ctx(device, amp):
                mu, logvar, _ = model.encode(tokens, mask=mask, sample=False)
                hidden = model.decode_hidden(mu, tokens)
                weight = model.token_embed.weight[: model.real_vocab_size]
                ce, acc, sel_acc, n_sel = chunked_ce_stats(
                    hidden, tokens, weight, positions=mask
                )
            ce_sum += ce
            acc_sum += acc
            if mask is not None:
                sel_correct += int(round(sel_acc * n_sel))
                sel_total += n_sel
            kl_elem = 0.5 * (
                mu.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()
            )
            kl_per_tok = kl_elem.sum(dim=-1)
            klfree_per_tok = kl_elem.clamp(min=free_bits).sum(dim=-1)
            kl_sum += kl_per_tok.mean().item()
            klfree_sum += klfree_per_tok.mean().item()
            dkl = kl_elem.mean(dim=(0, 1, 2))
            kl_dim_sum = dkl if kl_dim_sum is None else kl_dim_sum + dkl
            std_sum += (0.5 * logvar.float()).exp().mean().item()
            mu_sq_sum += mu.float().pow(2).mean().item()
            n_seqs += tokens.shape[0]
            n_tokens += tokens.numel()
            n_batches += 1
        if n_batches == 0:
            raise RuntimeError("Validation loader produced no batches")
        kl_dim = kl_dim_sum / n_batches
        results[f"{tag}_ce"] = ce_sum / n_batches
        results[f"{tag}_acc"] = acc_sum / n_batches
        results[f"{tag}_kl"] = kl_sum / n_batches
        results[f"{tag}_kl_free"] = klfree_sum / n_batches
        results[f"{tag}_active_dims"] = int((kl_dim > 0.01).sum().item())
        results[f"{tag}_post_std"] = std_sum / n_batches
        results[f"{tag}_mu_rms"] = math.sqrt(mu_sq_sum / n_batches)
        if mask is not None:
            results[f"{tag}_pos_acc"] = sel_correct / max(1, sel_total)
        results["val_sequences"] = n_seqs
        results["val_tokens"] = n_tokens
    results["val_score"] = 0.5 * (results["clean_ce"] + results["masked_ce"])
    return results


def _vae_checkpoint(model, optimizer, scheduler, step, best_score, cfg, extra=None):
    state_extra = {
        "model": model.state_dict(),
        "model_config": model.config,
        "train_config": cfg,
    }
    if extra:
        state_extra.update(extra)
    return build_training_checkpoint(
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=step,
        best_val_metric=best_score,
        extra=state_extra,
    )


def save_last(path, model, optimizer, scheduler, step, best_score, cfg):
    atomic_save(_vae_checkpoint(model, optimizer, scheduler, step, best_score, cfg), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vae_tinystories.yaml")
    ap.add_argument("--output-dir", default="outputs",
                    help="root for checkpoints/metrics/data (e.g. Google Drive path)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default=None,
                    help="initialize model weights from a checkpoint and start at step 0")
    args = ap.parse_args()

    cfg = load_stage_config(args.config, stage="vae", output_dir=args.output_dir)
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size

    set_seed(cfg["seed"])
    device = get_device()
    amp = use_bf16(device)
    cfg = apply_hardware_scaling(cfg, device, "vae")
    dcfg, tcfg = cfg["data"], cfg["train"]
    print(
        f"[vae] device={device} bf16={amp} "
        f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB",
        flush=True,
    )
    print(f"[vae] output_root={cfg['output_root']} data={dcfg['train_cache']}", flush=True)

    train_ds = PackedTokenDataset(dcfg["train_cache"], dcfg["seq_len"], dcfg["block_size"])
    val_ds = PackedTokenDataset(
        dcfg["val_cache"], dcfg["seq_len"], dcfg["block_size"],
        max_sequences=dcfg.get("val_max_sequences"),
    )
    nw = dcfg.get("num_workers", 0)
    val_bs = min(32, max(1, len(val_ds)))
    val_loader = DataLoader(
        val_ds, batch_size=val_bs, shuffle=False, drop_last=False,
        num_workers=nw, pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
    )
    print(
        f"[vae] train seqs={len(train_ds):,} val seqs={len(val_ds):,} "
        f"batch={tcfg['batch_size']} accum={tcfg['grad_accum']}",
        flush=True,
    )

    model = build_model(cfg, device)
    if args.init_from and not args.resume:
        init_ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ck["model"])
        print(f"[vae] initialized weights from {args.init_from} (step 0)", flush=True)
    print(f"[vae] parameters={model.num_parameters():,}", flush=True)
    optimizer = build_adamw(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
        betas=(0.9, 0.95), use_8bit=bool(tcfg.get("use_8bit_adam", False)),
        label="vae",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_lambda(s, tcfg["warmup_steps"], tcfg["max_steps"],
                                      tcfg["min_lr_ratio"]),
    )
    out_dir = Path(cfg["out_dir"])
    metrics_dir = Path(cfg["metrics_dir"])
    best_path = out_dir / "vae_best.pt"
    last_path = out_dir / "vae_last.pt"

    step = 0
    best_score = float("inf")
    rng_to_restore = None
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        load_optimizer_scheduler(ck, optimizer, scheduler)
        step = int(ck.get("global_step", ck.get("step", 0)))
        if ck.get("best_val_metric") is not None:
            best_score = float(ck["best_val_metric"])
        elif best_path.exists():
            try:
                best_score = float(torch.load(
                    best_path, map_location="cpu", weights_only=False
                ).get("val_score", float("inf")))
            except Exception:
                pass
        rng_to_restore = ck.get("rng_state")
        print(f"[vae] resumed from step {step}, best_score={best_score:.4f}", flush=True)

    logger = MetricLogger(metrics_dir / "vae_metrics.jsonl", append=args.resume)

    def run_validation(s: int):
        nonlocal best_score
        t0 = time.time()
        rng_before_val = capture_rng_state()
        metrics = evaluate_vae(
            model, val_loader, device, amp, cfg, tcfg["eval_batches"], seed=cfg["seed"] + 1234
        )
        # Validation must not perturb the training RNG stream (DataLoader iterator
        # creation consumes CPU RNG even with no workers); this keeps resume exact.
        restore_rng_state(rng_before_val)
        metrics.update({"type": "val", "step": s, "val_secs": time.time() - t0})
        logger.log(metrics)
        print(
            f"[vae][val step {s}] clean_ce={metrics['clean_ce']:.3f} "
            f"clean_acc={metrics['clean_acc']:.3f} masked_ce={metrics['masked_ce']:.3f} "
            f"masked_acc={metrics['masked_acc']:.3f} pos_acc={metrics.get('masked_pos_acc', 0):.3f} "
            f"kl={metrics['masked_kl']:.2f} active={metrics['masked_active_dims']} "
            f"score={metrics['val_score']:.3f} ({metrics['val_secs']:.1f}s)",
            flush=True,
        )
        if metrics["val_score"] < best_score:
            best_score = metrics["val_score"]
            atomic_save(
                _vae_checkpoint(
                    model, optimizer, scheduler, s, best_score, cfg,
                    extra={"val_metrics": metrics, "val_score": best_score},
                ),
                best_path,
            )
            print(f"[vae] new best val_score={best_score:.4f} saved {best_path}", flush=True)
        model.train()

    if step == 0:
        run_validation(0)

    stream = DeterministicBatchStream(
        train_ds, batch_size=tcfg["batch_size"], seed=cfg["seed"],
        start_step=step, grad_accum=tcfg["grad_accum"],
    )
    model.train()
    if rng_to_restore is not None:
        restore_rng_state(rng_to_restore)
    t_start = time.time()
    session_start_step = step
    tokens_since_log = 0
    t_log = time.time()
    ce_acc = 0.0
    kl_acc = 0.0
    log_count = 0
    micro = tcfg["grad_accum"]

    while step < tcfg["max_steps"]:
        lr_current = optimizer.param_groups[0]["lr"]
        beta = tcfg["beta_max"] * min(1.0, step / max(1, tcfg["warmup_steps"]))
        optimizer.zero_grad(set_to_none=True)
        ce_micro = 0.0
        kl_micro = 0.0
        for _ in range(micro):
            tokens = stream.next_batch().to(device, non_blocking=True)
            mask = torch.rand(tokens.shape, device=device) < tcfg["mask_prob"]
            with autocast_ctx(device, amp):
                mu, logvar, z = model.encode(tokens, mask=mask, sample=True)
                hidden = model.decode_hidden(z, tokens)
                weight = model.token_embed.weight[: model.real_vocab_size]
                ce = chunked_cross_entropy(hidden, tokens, weight)
            kl_elem = 0.5 * (
                mu.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()
            )
            kl_free = kl_elem.clamp(min=tcfg["free_bits"]).sum(dim=-1).mean()
            loss = (ce + beta * kl_free) / micro
            loss.backward()
            ce_micro += ce.detach().item() / micro
            kl_micro += kl_free.detach().item() / micro
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        step += 1
        ce_acc += ce_micro
        kl_acc += kl_micro
        log_count += 1
        tokens_since_log += tokens.numel() * micro

        if step % tcfg["log_every"] == 0 or step == 1:
            dt = time.time() - t_log
            tps = tokens_since_log / max(1e-6, dt)
            elapsed = time.time() - t_start
            steps_left = tcfg["max_steps"] - step
            eta = steps_left * (elapsed / max(1, step - session_start_step))
            print(
                f"[vae] step {step}/{tcfg['max_steps']} ce={ce_acc / log_count:.3f} "
                f"kl={kl_acc / log_count:.2f} beta={beta:.4f} lr={lr_current:.2e} "
                f"tok/s={tps:,.0f} elapsed={fmt_secs(elapsed)} eta={fmt_secs(eta)}",
                flush=True,
            )
            logger.log(
                {
                    "type": "train", "step": step, "ce": ce_acc / log_count,
                    "kl": kl_acc / log_count, "beta": beta, "lr": lr_current,
                    "tokens_per_sec": tps, "elapsed": elapsed,
                }
            )
            ce_acc = kl_acc = 0.0
            log_count = 0
            tokens_since_log = 0
            t_log = time.time()

        if step % tcfg["val_every"] == 0:
            run_validation(step)
        if step % tcfg["ckpt_every"] == 0:
            save_last(last_path, model, optimizer, scheduler, step, best_score, cfg)

    run_validation(step)
    save_last(last_path, model, optimizer, scheduler, step, best_score, cfg)
    print(f"[vae] done at step {step}; elapsed={fmt_secs(time.time() - t_start)}", flush=True)


if __name__ == "__main__":
    main()
