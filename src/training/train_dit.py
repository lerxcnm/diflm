"""Stage 2: train the block-causal flow-matching DiT (frozen or joint VAE).

Every training forward uses the two-stream layout from ``src.models.dit`` so all
16 blocks are supervised at once, with clean historical blocks stop-gradient in
joint mode. Historical context is randomly dropped per sample (``cfg_drop_prob``)
so the same DiT learns both conditional and unconditional velocity fields for
classifier-free guidance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.pipeline import PackedTokenDataset, get_tokenizer
from src.data.preencode_latents import PreencodedLatentDataset
from src.inference.sample import load_default_prompts, sample_continuation
from src.models.dit import DiT, flow_loss_all_blocks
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


def build_dit(cfg, device) -> DiT:
    m = cfg["model"]
    return DiT(
        latent_dim=m.get("latent_dim", 16),
        block_size=cfg["data"]["block_size"],
        max_blocks=cfg["data"]["seq_len"] // cfg["data"]["block_size"],
        d_model=m["d_model"],
        depth=m["depth"],
        n_heads=m["n_heads"],
        d_ff=m["d_ff"],
        dropout=m.get("dropout", 0.05),
        swa_window_blocks=m.get("swa_window_blocks"),
        global_attn_every=m.get("global_attn_every", 4),
        grad_checkpointing=m.get("grad_checkpointing", False),
    ).to(device)


def load_vae_checkpoint(path, device, requires_grad: bool = False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = BlockVAE(**ck["model_config"])
    model.load_state_dict(ck["model"])
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(requires_grad)
    return model, ck


def load_dit_checkpoint(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DiT(**ck["dit_config"])
    model.load_state_dict(ck["dit"])
    return model.to(device), ck


def diag_gaussian_kl(mu_q, logvar_q, mu_p, logvar_p):
    """KL(q || p) for diagonal Gaussians, summed over the last dim."""
    vq = logvar_q.float().exp()
    vp = logvar_p.float().exp()
    kl = 0.5 * (
        logvar_p.float() - logvar_q.float()
        + (vq + (mu_q.float() - mu_p.float()).pow(2)) / vp
        - 1.0
    )
    return kl.sum(dim=-1)


def recon_block_indices(n_blocks: int) -> list[int]:
    return sorted({0, n_blocks // 3, (2 * n_blocks) // 3, n_blocks - 1})


@torch.no_grad()
def evaluate_dit(dit, vae, loader, device, amp, cfg, max_batches, seed=4321,
                 joint=False, ref_vae=None):
    dit.eval()
    vae.eval()
    if ref_vae is not None:
        ref_vae.eval()
    dcfg = cfg["data"]
    block_size = dcfg["block_size"]
    max_blocks = dcfg["seq_len"] // block_size
    sel = recon_block_indices(max_blocks)
    fm_sum = zero_sum = recon_sum = kl_sum = klref_sum = 0.0
    n_batches = 0
    for bi, tokens in enumerate(loader):
        if bi >= max_batches:
            break
        tokens = tokens.to(device, non_blocking=True)
        bsz = tokens.shape[0]
        g = torch.Generator().manual_seed(seed + bi * 7919)
        eps = torch.rand(bsz, max_blocks * block_size, vae.latent_dim, generator=g).to(device)
        t_blocks = torch.rand(bsz, max_blocks, generator=g).to(device)
        with autocast_ctx(device, amp):
            mu, logvar, _ = vae.encode(tokens, sample=False)
            fm, zero, _, _ = flow_loss_all_blocks(
                dit, mu, block_size, detach_clean=False, t_blocks=t_blocks, eps=eps
            )
            fm_v = fm.item()
            zero_v = zero.item()
            if joint:
                hidden = vae.decode_hidden(mu[:, sel], tokens[:, sel])
                weight = vae.token_embed.weight[: vae.real_vocab_size]
                ce, _, _, _ = chunked_ce_stats(hidden, tokens[:, sel], weight)
                recon_sum += ce
                kl_elem = 0.5 * (
                    mu.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float()
                )
                kl_sum += kl_elem.sum(dim=-1).mean().item()
                mu_ref, logvar_ref, _ = ref_vae.encode(tokens, sample=False)
                klref_sum += diag_gaussian_kl(mu, logvar, mu_ref, logvar_ref).mean().item()
        fm_sum += fm_v
        zero_sum += zero_v
        n_batches += 1
    if n_batches == 0:
        raise RuntimeError("Validation loader produced no batches")
    out = {
        "val_fm_mse": fm_sum / n_batches,
        "val_zero_mse": zero_sum / n_batches,
        "val_mse_ratio": (fm_sum / zero_sum) if zero_sum > 0 else float("nan"),
        "val_batches": n_batches,
    }
    if joint:
        val_recon = recon_sum / n_batches
        val_kl = kl_sum / n_batches
        val_ref = klref_sum / n_batches
        out.update(
            {
                "val_recon_ce": val_recon,
                "val_kl": val_kl,
                "val_ref_kl": val_ref,
                "val_score": out["val_fm_mse"] + 0.5 * val_recon + 0.05 * val_ref,
            }
        )
    else:
        out["val_score"] = out["val_fm_mse"]
    return out


@torch.no_grad()
def evaluate_dit_latents(dit, loader, device, amp, cfg, max_batches, seed=4321):
    """Validation flow loss directly on pre-encoded posterior-mean latents."""
    dit.eval()
    dcfg = cfg["data"]
    block_size = dcfg["block_size"]
    max_blocks = dcfg["seq_len"] // block_size
    fm_sum = zero_sum = 0.0
    n_batches = 0
    for bi, latents in enumerate(loader):
        if bi >= max_batches:
            break
        z0 = latents.to(device, non_blocking=True).float()
        bsz = z0.shape[0]
        g = torch.Generator().manual_seed(seed + bi * 7919)
        eps = torch.rand(bsz, max_blocks * block_size, dit.latent_dim, generator=g).to(device)
        t_blocks = torch.rand(bsz, max_blocks, generator=g).to(device)
        with autocast_ctx(device, amp):
            fm, zero, _, _ = flow_loss_all_blocks(
                dit, z0, block_size, detach_clean=False,
                t_blocks=t_blocks, eps=eps,
            )
        fm_sum += fm.item()
        zero_sum += zero.item()
        n_batches += 1
    if n_batches == 0:
        raise RuntimeError("Validation loader produced no batches")
    return {
        "val_fm_mse": fm_sum / n_batches,
        "val_zero_mse": zero_sum / n_batches,
        "val_mse_ratio": (fm_sum / zero_sum) if zero_sum > 0 else float("nan"),
        "val_batches": n_batches,
        "val_score": fm_sum / n_batches,
    }


def save_ckpt(path, dit, optimizer, scheduler, step, best_val_metric, cfg,
              vae=None, joint=False, extra=None, vae_config=None):
    state_extra = {
        "dit": dit.state_dict(),
        "dit_config": dit.config,
        "train_config": cfg,
        "joint_vae": joint,
    }
    if vae is not None:
        state_extra["vae"] = vae.state_dict()
        state_extra["vae_config"] = vae.config
    elif vae_config is not None:
        state_extra["vae_config"] = vae_config
    if extra:
        state_extra.update(extra)
    obj = build_training_checkpoint(
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=step,
        best_val_metric=best_val_metric,
        extra=state_extra,
    )
    atomic_save(obj, path)


def run_periodic_sampling(dit, vae, cfg, step, device, block_size, max_blocks):
    """Generate a small fixed-prompt sample sheet during long Colab runs."""
    tcfg, dcfg = cfg["train"], cfg["data"]
    tokenizer, _, _ = get_tokenizer()
    prompts = load_default_prompts(
        dcfg["val_cache"], tokenizer,
        num_prompts=int(tcfg.get("sample_prompts", 4)),
        n_tokens=int(tcfg.get("sample_prompt_tokens", 32)),
        block_size=block_size,
    )
    base_seed = int(tcfg.get("sample_seed", cfg["seed"]))
    cfg_scale = float(tcfg.get("sample_cfg_scale", 2.0))
    reencode = bool(tcfg.get("sample_reencode_history", False))
    records = []
    for i, (source, prompt_ids) in enumerate(prompts):
        seed = base_seed + i
        rec = sample_continuation(
            dit, vae, tokenizer, prompt_ids, device,
            block_size=block_size, max_blocks=max_blocks,
            max_new_blocks=int(tcfg.get("sample_max_new_blocks", 4)),
            solver=tcfg.get("sample_solver", "heun"),
            steps=int(tcfg.get("sample_steps", 16)),
            seed=seed, temperature=0.0, top_k=0,
            cfg_scale=cfg_scale, reencode_history=reencode, beam_size=0,
        )
        rec.update({
            "index": len(records), "prompt_source": source, "global_step": step,
            "cfg_scale": cfg_scale, "reencode_history": reencode,
        })
        records.append(rec)

    root = Path(cfg.get("output_root", Path(cfg["out_dir"]).parent))
    sample_dir = root / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    txt_path = sample_dir / f"step_{step:07d}.txt"
    jsonl_path = sample_dir / f"step_{step:07d}.jsonl"
    with open(txt_path, "w") as f:
        f.write(
            f"# periodic e2e samples | step={step} | solver={tcfg.get('sample_solver', 'heun')} "
            f"steps={tcfg.get('sample_steps', 16)} cfg_scale={cfg_scale} "
            f"reencode_history={reencode}\n"
        )
        for rec in records:
            f.write(
                f"\n===== sample {rec['index']} | {rec['prompt_source']} | "
                f"seed={rec['seed']} | generated_tokens={rec['num_generated_tokens']} =====\n"
            )
            f.write(f"PROMPT: {rec['prompt']}\n")
            f.write(f"CONTINUATION: {rec['continuation']}\n")
    with open(jsonl_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(
        f"[dit][sample step {step}] wrote {len(records)} samples to {txt_path}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dit_tinystories.yaml")
    ap.add_argument("--output-dir", default="outputs",
                    help="root for checkpoints/metrics/data (e.g. Google Drive path)")
    ap.add_argument("--joint-vae", action="store_true", default=None)
    ap.add_argument("--freeze-vae", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_stage_config(args.config, stage="dit", output_dir=args.output_dir)
    joint = bool(cfg.get("joint_vae", False))
    if args.joint_vae:
        joint = True
    if args.freeze_vae:
        joint = False
    cfg["joint_vae"] = joint
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size

    set_seed(cfg["seed"])
    device = get_device()
    amp = use_bf16(device)
    cfg = apply_hardware_scaling(cfg, device, "dit")
    dcfg, tcfg = cfg["data"], cfg["train"]
    block_size = dcfg["block_size"]
    max_blocks = dcfg["seq_len"] // block_size
    cfg_drop_prob = float(tcfg.get("cfg_drop_prob", 0.15))
    train_latents_cache = None if joint else dcfg.get("train_latents_cache")
    val_latents_cache = None if joint else dcfg.get("val_latents_cache")
    if joint and (dcfg.get("train_latents_cache") or dcfg.get("val_latents_cache")):
        print("[dit] joint VAE mode: ignoring pre-encoded latent caches", flush=True)
    train_latent_mode = bool(train_latents_cache)
    val_latent_mode = bool(val_latents_cache)
    if train_latent_mode and not val_latent_mode:
        raise ValueError(
            "val_latents_cache must be set when train_latents_cache is enabled "
            "(pre-encoded mode keeps the VAE off GPU during training)"
        )
    print(
        f"[dit] mode={'joint' if joint else 'frozen'} device={device} bf16={amp} "
        f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"cfg_drop_prob={cfg_drop_prob}",
        flush=True,
    )
    print(f"[dit] output_root={cfg['output_root']} data={dcfg['train_cache']}", flush=True)

    if train_latent_mode:
        train_ds = PreencodedLatentDataset(
            train_latents_cache, seq_len=dcfg["seq_len"], block_size=block_size
        )
    else:
        train_ds = PackedTokenDataset(dcfg["train_cache"], dcfg["seq_len"], block_size)
    if val_latent_mode:
        val_ds = PreencodedLatentDataset(
            val_latents_cache, seq_len=dcfg["seq_len"], block_size=block_size,
            max_sequences=dcfg.get("val_max_sequences"),
        )
    else:
        val_ds = PackedTokenDataset(
            dcfg["val_cache"], dcfg["seq_len"], block_size,
            max_sequences=dcfg.get("val_max_sequences"),
        )
    if train_latent_mode or val_latent_mode:
        print(
            f"[dit] latent caches: train={train_latents_cache or '-'} "
            f"val={val_latents_cache or '-'}",
            flush=True,
        )
    nw = dcfg.get("num_workers", 0)
    val_bs = min(16, max(1, len(val_ds)))
    val_loader = DataLoader(
        val_ds, batch_size=val_bs, shuffle=False, drop_last=False,
        num_workers=nw, pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
    )
    print(
        f"[dit] train seqs={len(train_ds):,} val seqs={len(val_ds):,} "
        f"batch={tcfg['batch_size']} accum={tcfg['grad_accum']}",
        flush=True,
    )

    dit = build_dit(cfg, device)
    dit.grad_checkpointing = bool(tcfg.get("grad_checkpointing", dit.grad_checkpointing))
    dit.config["grad_checkpointing"] = dit.grad_checkpointing
    if train_latent_mode and getattr(train_ds, "latent_dim", dit.latent_dim) != dit.latent_dim:
        raise ValueError(
            f"Latent cache latent_dim={train_ds.latent_dim} != DiT latent_dim={dit.latent_dim}"
        )
    ref_vae = None
    vae = None
    vae_config = None
    vae_ck_step = None
    if joint:
        vae, vae_ck = load_vae_checkpoint(cfg["vae_checkpoint"], device, requires_grad=True)
        vae_config = vae.config
        vae_ck_step = vae_ck.get("step")
        ref_vae, _ = load_vae_checkpoint(cfg["vae_checkpoint"], device, requires_grad=False)
        ref_vae.eval()
        for p in ref_vae.parameters():
            p.requires_grad_(False)
        vae.eval()
    elif train_latent_mode:
        # Keep VAE off GPU during cached-latent training; read config/step only.
        meta_ck = torch.load(cfg["vae_checkpoint"], map_location="cpu", weights_only=False)
        vae_config = meta_ck["model_config"]
        vae_ck_step = meta_ck.get("step")
        del meta_ck
    else:
        vae, vae_ck = load_vae_checkpoint(cfg["vae_checkpoint"], device, requires_grad=False)
        vae_config = vae.config
        vae_ck_step = vae_ck.get("step")
        vae.eval()
    vae_params = f"{vae.num_parameters():,}" if vae is not None else "not-loaded(cached-latents)"
    print(
        f"[dit] dit_params={dit.num_parameters():,} vae_params={vae_params} "
        f"vae_ckpt_step={vae_ck_step}",
        flush=True,
    )

    def ensure_vae():
        nonlocal vae
        if vae is None:
            print("[dit] lazily loading VAE onto GPU for periodic sampling", flush=True)
            vae, _ = load_vae_checkpoint(cfg["vae_checkpoint"], device, requires_grad=False)
            vae.eval()
        return vae

    def offload_vae_if_cached():
        nonlocal vae
        if train_latent_mode and not joint and vae is not None:
            del vae
            vae = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print("[dit] offloaded/freed VAE after periodic sampling", flush=True)

    suffix = "dit_joint" if joint else "dit"
    out_dir = Path(cfg["out_dir"])
    metrics_dir = Path(cfg["metrics_dir"])
    best_path = out_dir / f"{suffix}_best.pt"
    last_path = out_dir / f"{suffix}_last.pt"

    step = 0
    best_score = float("inf")
    resume_ck = None
    if args.resume and last_path.exists():
        resume_ck = torch.load(last_path, map_location="cpu", weights_only=False)
        dit.load_state_dict(resume_ck["dit"])
        if joint and "vae" in resume_ck:
            vae.load_state_dict(resume_ck["vae"])
            vae.eval()
        step = int(resume_ck.get("global_step", resume_ck.get("step", 0)))
        if resume_ck.get("best_val_metric") is not None:
            best_score = float(resume_ck["best_val_metric"])
        elif best_path.exists():
            best_score = float(torch.load(
                best_path, map_location="cpu", weights_only=False
            ).get("val_score", float("inf")))
        print(f"[dit] resumed from step {step}, best_score={best_score:.4f}", flush=True)
    elif cfg.get("dit_checkpoint"):
        dit, _ = load_dit_checkpoint(cfg["dit_checkpoint"], device)
        print(f"[dit] initialized DiT from {cfg['dit_checkpoint']} (step 0)", flush=True)

    groups = [{"params": list(dit.parameters()), "lr": tcfg["lr"]}]
    if joint:
        groups.append(
            {"params": list(vae.parameters()), "lr": tcfg.get("vae_lr", tcfg["lr"])}
        )
    optimizer = build_adamw(
        groups, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
        betas=(0.9, 0.95), use_8bit=bool(tcfg.get("use_8bit_adam", False)),
        label="dit",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_lambda(s, tcfg["warmup_steps"], tcfg["max_steps"],
                                      tcfg["min_lr_ratio"]),
    )
    if resume_ck is not None:
        load_optimizer_scheduler(resume_ck, optimizer, scheduler)
    logger = MetricLogger(metrics_dir / f"{suffix}_metrics.jsonl", append=args.resume)

    def set_modes():
        dit.train()
        if joint:
            vae.train()
        elif vae is not None:
            vae.eval()
        if ref_vae is not None:
            ref_vae.eval()

    def run_validation(s: int):
        nonlocal best_score
        t0 = time.time()
        rng_before_val = capture_rng_state()
        if val_latent_mode:
            metrics = evaluate_dit_latents(
                dit, val_loader, device, amp, cfg, tcfg["eval_batches"],
                seed=cfg["seed"] + 4321,
            )
        else:
            metrics = evaluate_dit(
                dit, vae, val_loader, device, amp, cfg, tcfg["eval_batches"],
                seed=cfg["seed"] + 4321, joint=joint, ref_vae=ref_vae,
            )
        # Keep validation from perturbing the training RNG stream for exact resume.
        restore_rng_state(rng_before_val)
        metrics.update({"type": "val", "step": s, "val_secs": time.time() - t0})
        logger.log(metrics)
        extra = ""
        if joint:
            extra = (
                f" recon_ce={metrics['val_recon_ce']:.3f} kl={metrics['val_kl']:.2f} "
                f"ref_kl={metrics['val_ref_kl']:.3f}"
            )
        print(
            f"[dit][val step {s}] fm_mse={metrics['val_fm_mse']:.4f} "
            f"zero_mse={metrics['val_zero_mse']:.4f} ratio={metrics['val_mse_ratio']:.3f}"
            f"{extra} score={metrics['val_score']:.4f} ({metrics['val_secs']:.1f}s)",
            flush=True,
        )
        if metrics["val_score"] < best_score:
            best_score = metrics["val_score"]
            save_ckpt(
                best_path, dit, optimizer, scheduler, s, best_score, cfg,
                vae=vae if joint else None, joint=joint,
                extra={"val_metrics": metrics, "val_score": best_score},
                vae_config=vae_config,
            )
            print(f"[dit] new best score={best_score:.4f} saved {best_path}", flush=True)
        set_modes()

    if step == 0:
        run_validation(0)

    stream = DeterministicBatchStream(
        train_ds, batch_size=tcfg["batch_size"], seed=cfg["seed"],
        start_step=step, grad_accum=tcfg["grad_accum"],
    )
    set_modes()
    if resume_ck is not None and resume_ck.get("rng_state") is not None:
        restore_rng_state(resume_ck["rng_state"])
    t_start = time.time()
    t_log = time.time()
    session_start_step = step
    micro = tcfg["grad_accum"]
    sel = recon_block_indices(max_blocks)
    acc = {"fm": 0.0, "recon": 0.0, "kl": 0.0, "ref_kl": 0.0}
    log_count = 0
    seqs_since_log = 0
    sample_every = int(tcfg.get("sample_every", 0))

    while step < tcfg["max_steps"]:
        lr_current = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        fm_micro = recon_micro = kl_micro = ref_micro = 0.0
        for _ in range(micro):
            batch = stream.next_batch().to(device, non_blocking=True)
            bsz = batch.shape[0]
            if train_latent_mode:
                z_all = batch.float()
                with autocast_ctx(device, amp):
                    fm, zero, _, _ = flow_loss_all_blocks(
                        dit, z_all, block_size, detach_clean=False,
                        cfg_drop_prob=cfg_drop_prob,
                    )
                loss = fm
            else:
                tokens = batch
                vae.eval()
                if not joint:
                    with torch.no_grad():
                        _, _, z_all = vae.encode(tokens, sample=True)
                    z_all = z_all.float()
                    with autocast_ctx(device, amp):
                        fm, zero, _, _ = flow_loss_all_blocks(
                            dit, z_all, block_size, detach_clean=False,
                            cfg_drop_prob=cfg_drop_prob,
                        )
                    loss = fm
                else:
                    with autocast_ctx(device, amp):
                        mu_all, logvar_all, z_all = vae.encode(tokens, sample=True)
                        # Clean history stream is detached inside the flow loss; only
                        # each block's own noisy-target prediction sends gradient to
                        # its latent.
                        fm, zero, _, _ = flow_loss_all_blocks(
                            dit, z_all, block_size, detach_clean=True,
                            cfg_drop_prob=cfg_drop_prob,
                        )
                        vae.train()  # enable decoder dropout for the reconstruction term
                        hidden = vae.decode_hidden(z_all[:, sel], tokens[:, sel])
                        weight = vae.token_embed.weight[: vae.real_vocab_size]
                        recon = chunked_cross_entropy(hidden, tokens[:, sel], weight)
                        kl_elem = 0.5 * (
                            mu_all.float().pow(2) + logvar_all.float().exp()
                            - 1.0 - logvar_all.float()
                        )
                        kl_free = kl_elem.clamp(min=tcfg["free_bits"]).sum(dim=-1).mean()
                        with torch.no_grad():
                            mu_ref, logvar_ref, _ = ref_vae.encode(tokens, sample=False)
                        kl_ref = diag_gaussian_kl(mu_all, logvar_all, mu_ref, logvar_ref).mean()
                        loss = (
                            fm
                            + tcfg["recon_weight"] * recon
                            + tcfg["beta_max"] * kl_free
                            + tcfg["ref_kl_weight"] * kl_ref
                        )
            loss = loss / micro
            loss.backward()
            fm_micro += fm.detach().item() / micro
            if joint:
                recon_micro += recon.detach().item() / micro
                kl_micro += kl_free.detach().item() / micro
                ref_micro += kl_ref.detach().item() / micro

        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], tcfg["grad_clip"]
        )
        optimizer.step()
        scheduler.step()
        step += 1
        acc["fm"] += fm_micro
        acc["recon"] += recon_micro
        acc["kl"] += kl_micro
        acc["ref_kl"] += ref_micro
        log_count += 1
        seqs_since_log += bsz * micro

        if step % tcfg["log_every"] == 0 or step == 1:
            dt = time.time() - t_log
            elapsed = time.time() - t_start
            eta = (tcfg["max_steps"] - step) * (
                elapsed / max(1, step - session_start_step)
            )
            msg = f"[dit] step {step}/{tcfg['max_steps']} fm={acc['fm'] / log_count:.4f}"
            if joint:
                msg += (
                    f" recon={acc['recon'] / log_count:.3f} kl={acc['kl'] / log_count:.2f}"
                    f" ref_kl={acc['ref_kl'] / log_count:.4f}"
                )
            msg += (
                f" lr={lr_current:.2e} "
                f"seq/s={seqs_since_log / max(1e-6, dt):,.2f} "
                f"elapsed={fmt_secs(elapsed)} eta={fmt_secs(eta)}"
            )
            print(msg, flush=True)
            rec = {
                "type": "train", "step": step, "fm_mse": acc["fm"] / log_count,
                "lr": lr_current,
                "seq_per_sec": seqs_since_log / max(1e-6, dt), "elapsed": elapsed,
            }
            if joint:
                rec.update({
                    "recon_ce": acc["recon"] / log_count,
                    "kl": acc["kl"] / log_count,
                    "ref_kl": acc["ref_kl"] / log_count,
                })
            logger.log(rec)
            for k in acc:
                acc[k] = 0.0
            log_count = 0
            seqs_since_log = 0
            t_log = time.time()

        if step % tcfg["val_every"] == 0:
            run_validation(step)
        if step % tcfg["ckpt_every"] == 0:
            save_ckpt(last_path, dit, optimizer, scheduler, step, best_score, cfg,
                      vae=vae if joint else None, joint=joint, vae_config=vae_config)
        if sample_every > 0 and step % sample_every == 0:
            rng_before_sample = capture_rng_state()
            vae_sample = ensure_vae()
            dit.eval()
            vae_sample.eval()
            run_periodic_sampling(dit, vae_sample, cfg, step, device, block_size, max_blocks)
            del vae_sample
            restore_rng_state(rng_before_sample)
            set_modes()
            offload_vae_if_cached()

    run_validation(step)
    save_ckpt(last_path, dit, optimizer, scheduler, step, best_score, cfg,
              vae=vae if joint else None, joint=joint, vae_config=vae_config)
    print(f"[dit] done at step {step}; elapsed={fmt_secs(time.time() - t_start)}", flush=True)


if __name__ == "__main__":
    main()
