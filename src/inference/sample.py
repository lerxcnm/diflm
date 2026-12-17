"""End-to-end prompt continuation: VAE encode -> block-causal ODE flow -> VAE decode."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.pipeline import get_tokenizer
from src.models.dit import DiT, predict_target_velocity
from src.models.vae import BlockVAE


@torch.no_grad()
def load_models(dit_ckpt: str, vae_ckpt: str | None, device):
    dit_ck = torch.load(dit_ckpt, map_location="cpu", weights_only=False)
    dit = DiT(**dit_ck["dit_config"]).to(device)
    dit.load_state_dict(dit_ck["dit"])
    dit.eval()
    if "vae" in dit_ck:
        vae_config = dit_ck["vae_config"]
        vae_state = dit_ck["vae"]
        vae_source = f"{dit_ckpt} (joint co-adapted VAE)"
    else:
        if vae_ckpt is None:
            raise ValueError("DiT checkpoint has no VAE; provide --vae-ckpt")
        vae_ck = torch.load(vae_ckpt, map_location="cpu", weights_only=False)
        # Stage-1 VAE checkpoints store model/model_config; frozen-DiT checkpoints
        # that embed a VAE use vae/vae_config.
        if "vae_config" in vae_ck:
            vae_config, vae_state = vae_ck["vae_config"], vae_ck["vae"]
        else:
            vae_config, vae_state = vae_ck["model_config"], vae_ck["model"]
        vae_source = vae_ckpt
    vae = BlockVAE(**vae_config).to(device)
    vae.load_state_dict(vae_state)
    vae.eval()
    return dit, vae, dit_ck, vae_source


def cfg_velocity(dit, history_flat, z, t_value, cfg_scale: float = 1.0):
    """Velocity for target block z [B, T, D], optionally with classifier-free guidance.

    Unconditional inference replaces the clean history with zeros, matching the
    per-sample context dropout used during training. At ``cfg_scale == 1.0`` this
    is exactly the conditional velocity (no unconditional forward pass).
    """
    v_cond = predict_target_velocity(dit, history_flat, z, t_value)
    if cfg_scale > 1.0:
        uncond_history = torch.zeros_like(history_flat)
        v_uncond = predict_target_velocity(dit, uncond_history, z, t_value)
        return v_uncond + cfg_scale * (v_cond - v_uncond)
    return v_cond


def velocity(dit, history_flat, z, t_value, n_history, block_size, cfg_scale=1.0):
    """Backward-compatible one-step velocity wrapper."""
    return cfg_velocity(dit, history_flat, z, t_value, cfg_scale=cfg_scale)


@torch.no_grad()
def integrate_flow(v_fn, noise: torch.Tensor, steps: int, solver: str = "euler") -> torch.Tensor:
    """Integrate dz/dt = v(z, t) from t=0 (noise) to t=1 (clean latent)."""
    z = noise
    dt = 1.0 / steps
    if solver == "euler":
        for i in range(steps):
            z = z + dt * v_fn(z, i * dt)
    elif solver == "heun":
        for i in range(steps):
            k1 = v_fn(z, i * dt)
            k2 = v_fn(z + dt * k1, (i + 1) * dt)
            z = z + 0.5 * dt * (k1 + k2)
    else:
        raise ValueError(f"Unknown solver {solver}")
    return z


@torch.no_grad()
def sample_continuation(
    dit, vae, tokenizer, prompt_ids, device, block_size=16, max_blocks=16,
    max_new_blocks=4, max_new_tokens: int | None = None, solver: str = "euler",
    steps: int = 16, seed: int = 0, temperature: float = 0.0, top_k: int = 0,
    reencode_history: bool = False, beam_size: int = 0, cfg_scale: float = 2.0,
):
    real_vocab = vae.real_vocab_size
    eos = tokenizer.eos_token_id
    max_prefix_blocks = max_blocks - max_new_blocks
    capacity = max_prefix_blocks * block_size
    prompt_ids = list(prompt_ids)
    if not prompt_ids:
        prompt_ids = [eos]
    if len(prompt_ids) > capacity:
        prompt_ids = prompt_ids[-capacity:]
    n_prefix = (len(prompt_ids) + block_size - 1) // block_size
    padded = prompt_ids + [eos] * (n_prefix * block_size - len(prompt_ids))
    prompt_tokens = torch.tensor(padded, dtype=torch.long, device=device).reshape(
        1, n_prefix, block_size
    )
    _, _, z_prefix = vae.encode(prompt_tokens, sample=False)
    # Flatten each clean block to [T, latent_dim]; keep list so history is easy to extend.
    history = [z_prefix[0, i].float() for i in range(n_prefix)]
    generated_ids: list[int] = []
    t_start = time.time()
    n_evals = 0

    for gen_idx in range(max_new_blocks):
        n_history = len(history)
        if n_history >= max_blocks:
            break
        if n_history > 0:
            history_flat = torch.cat(history, dim=0)[None].to(device)  # [1, b*T, D]
        else:
            history_flat = torch.empty((1, 0, vae.latent_dim), device=device)

        g = torch.Generator().manual_seed(int(seed) * 1009 + gen_idx * 100003 + 17)
        eps = torch.randn(1, block_size, vae.latent_dim, generator=g).to(device).float()

        def v_of(z, t_val):
            nonlocal n_evals
            n_evals += 2 if cfg_scale > 1.0 else 1
            return cfg_velocity(dit, history_flat, z, t_val, cfg_scale=cfg_scale)

        z0 = integrate_flow(v_of, eps, steps=steps, solver=solver)

        if beam_size and beam_size > 1:
            block_ids = vae.decode_block_beam(z0, num_beams=beam_size)[0].tolist()
        else:
            block_ids = vae.decode_block_tokens(
                z0, temperature=temperature, top_k=top_k
            )[0].tolist()
        stop = False
        for tok in block_ids:
            if tok == eos:
                stop = True
                break
            generated_ids.append(int(tok))
        if max_new_tokens is not None and len(generated_ids) >= max_new_tokens:
            generated_ids = generated_ids[:max_new_tokens]
            stop = True
        if stop:
            break
        if reencode_history:
            # Re-encode the decoded block to put the clean history back on the VAE
            # posterior manifold (reduces multi-block latent drift).
            hist_tokens = torch.tensor(block_ids, dtype=torch.long, device=device).reshape(
                1, 1, block_size
            )
            _, _, hist_z = vae.encode(hist_tokens, sample=False)
            history.append(hist_z[0, 0].detach().float())
        else:
            history.append(z0[0].detach().float())

    secs = time.time() - t_start
    effective_prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
    prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(prompt_ids + generated_ids, skip_special_tokens=True)
    if full_text.startswith(prompt_text):
        continuation = full_text[len(prompt_text):]
    else:
        continuation = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return {
        "prompt": effective_prompt_text,
        "continuation": continuation,
        "full_text": full_text,
        "prompt_ids": prompt_ids,
        "generated_ids": generated_ids,
        "num_generated_tokens": len(generated_ids),
        "seed": seed,
        "solver": solver,
        "steps": steps,
        "cfg_scale": float(cfg_scale),
        "n_denoiser_evals": n_evals,
        "gen_secs": secs,
    }


def load_default_prompts(val_cache: str, tokenizer, num_prompts: int = 4,
                         n_tokens: int = 40, block_size: int = 16):
    """Pick held-out prompt fragments that stay inside one story and align to blocks."""
    arr = np.load(val_cache, mmap_mode="r")
    seq_len = 256
    eos = tokenizer.eos_token_id
    n_seq = len(arr) // seq_len
    prompts = []
    seq_idx = 7
    while len(prompts) < num_prompts and seq_idx < n_seq:
        seq = [int(x) for x in arr[seq_idx * seq_len: seq_idx * seq_len + n_tokens]]
        cut = len(seq)
        for i, tok in enumerate(seq):
            if tok == eos:
                cut = i
                break
        keep = (min(n_tokens, cut) // block_size) * block_size
        # Skip fragments that start mid-story with an immediate EOS or do not
        # contain a full prompt block.
        if keep >= block_size:
            prompts.append((f"val[{seq_idx}]", seq[:keep]))
            seq_idx += 211
        else:
            seq_idx += 1
    if not prompts:
        prompts = [("val[0]", [int(arr[0])])]
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="outputs",
                    help="root for default checkpoints/data/outputs (e.g. Google Drive path)")
    ap.add_argument("--dit-ckpt", default=None)
    ap.add_argument("--vae-ckpt", default=None)
    ap.add_argument("--solver", choices=["euler", "heun"], default="euler")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--cfg-scale", type=float, default=2.0,
                    help="classifier-free guidance scale; 1.0 disables CFG")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--beam-size", type=int, default=0,
                    help="beam width for VAE decoder; 0/1 uses greedy or sampling")
    ap.add_argument("--max-new-blocks", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--reencode-history", action="store_true",
                    help="re-encode each decoded block before conditioning the next block")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--num-seeds", type=int, default=1)
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--prompts-file", default=None, help="JSON list of prompt strings")
    ap.add_argument("--val-cache", default=None)
    ap.add_argument("--num-prompts", type=int, default=4)
    ap.add_argument("--prompt-tokens", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-jsonl", default=None)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    # Resolve default paths under --output-dir; explicit CLI paths are respected.
    root = Path(args.output_dir)
    args.dit_ckpt = args.dit_ckpt or str(root / "checkpoints" / "dit_best.pt")
    args.vae_ckpt = args.vae_ckpt or str(root / "checkpoints" / "vae_best.pt")
    args.val_cache = args.val_cache or str(root / "data" / "tinystories_val.npy")
    args.out = args.out or str(root / "samples.txt")
    args.out_jsonl = args.out_jsonl or str(root / "samples.jsonl")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer, _, _ = get_tokenizer()
    dit, vae, dit_ck, vae_source = load_models(args.dit_ckpt, args.vae_ckpt, device)
    block_size = dit.block_size
    max_blocks = dit.max_blocks

    prompts = []
    if args.prompts_file:
        texts = json.loads(Path(args.prompts_file).read_text())
        for i, text in enumerate(texts):
            prompts.append((f"file[{i}]", tokenizer(text, add_special_tokens=False)["input_ids"]))
    elif args.prompt:
        for i, text in enumerate(args.prompt):
            prompts.append((f"cli[{i}]", tokenizer(text, add_special_tokens=False)["input_ids"]))
    else:
        prompts = load_default_prompts(
            args.val_cache, tokenizer, args.num_prompts, args.prompt_tokens, block_size
        )

    records = []
    t0 = time.time()
    for prompt_idx, (source, prompt_ids) in enumerate(prompts):
        # Distinct seeds per prompt: base_seed + prompt_index * num_seeds + replicate.
        seeds = [args.seed + prompt_idx * args.num_seeds + j for j in range(args.num_seeds)]
        for seed in seeds:
            rec = sample_continuation(
                dit, vae, tokenizer, prompt_ids, device,
                block_size=block_size, max_blocks=max_blocks,
                max_new_blocks=args.max_new_blocks, max_new_tokens=args.max_new_tokens,
                solver=args.solver, steps=args.steps, seed=seed,
                temperature=args.temperature, top_k=args.top_k,
                reencode_history=args.reencode_history,
                beam_size=args.beam_size, cfg_scale=args.cfg_scale,
            )
            rec.update({
                "index": len(records),
                "prompt_source": source,
                "dit_checkpoint": args.dit_ckpt,
                "vae_source": vae_source,
                "joint_vae_checkpoint": bool(dit_ck.get("joint_vae", False)),
                "max_new_blocks": args.max_new_blocks,
                "temperature": args.temperature,
                "top_k": args.top_k,
                "reencode_history": bool(args.reencode_history),
                "beam_size": args.beam_size,
                "prompt_index": prompt_idx,
            })
            records.append(rec)
            print(
                f"[sample {len(records) - 1}] {source} seed={seed} tokens={rec['num_generated_tokens']}"
                f" evals={rec['n_denoiser_evals']} secs={rec['gen_secs']:.1f} "
                f"text={rec['full_text']!r}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# e2e latent diffusion samples | dit={args.dit_ckpt} | vae={vae_source} | "
        f"solver={args.solver} steps={args.steps} max_new_blocks={args.max_new_blocks} "
        f"temperature={args.temperature} top_k={args.top_k} beam_size={args.beam_size} "
        f"reencode_history={args.reencode_history} cfg_scale={args.cfg_scale}\n"
    )
    mode = "a" if args.append else "w"
    with open(out_path, mode) as f:
        if not args.append:
            f.write(header)
        for rec in records:
            f.write(
                f"\n===== sample {rec['index']} | {rec['prompt_source']} | seed={rec['seed']} "
                f"| generated_tokens={rec['num_generated_tokens']} =====\n"
            )
            f.write(f"PROMPT: {rec['prompt']}\n")
            f.write(f"CONTINUATION: {rec['continuation']}\n")
            f.write(f"FULL: {rec['full_text']}\n")
    if args.out_jsonl:
        jp = Path(args.out_jsonl)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with open(jp, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
    print(
        f"[sample] wrote {len(records)} samples to {out_path} in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
