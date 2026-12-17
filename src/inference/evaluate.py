"""Held-out evaluation for VAE, DiT flow matching, and generated continuations."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.pipeline import PackedTokenDataset, get_tokenizer
from src.inference.sample import (
    load_default_prompts,
    load_models,
    sample_continuation,
)
from src.models.vae import BlockVAE
from src.training.common import autocast_ctx, use_bf16
from src.training.losses import chunked_ce_stats
from src.training.train_dit import flow_loss_all_blocks, recon_block_indices
from src.training.train_vae import evaluate_vae


@torch.no_grad()
def shuffle_latent_ce(model, loader, device, amp, max_batches: int = 16, seed: int = 99):
    model.eval()
    ce_sum = acc_sum = 0.0
    n = 0
    for bi, tokens in enumerate(loader):
        if bi >= max_batches:
            break
        tokens = tokens.to(device, non_blocking=True)
        bsz, nb, t = tokens.shape
        with autocast_ctx(device, amp):
            mu, _, _ = model.encode(tokens, sample=False)
            flat = mu.reshape(bsz * nb, t, model.latent_dim)
            g = torch.Generator().manual_seed(seed + bi)
            perm = torch.randperm(flat.shape[0], generator=g).to(device)
            shuffled = flat[perm].reshape(bsz, nb, t, model.latent_dim)
            hidden = model.decode_hidden(shuffled, tokens)
            weight = model.token_embed.weight[: model.real_vocab_size]
            ce, acc, _, _ = chunked_ce_stats(hidden, tokens, weight)
        ce_sum += ce
        acc_sum += acc
        n += 1
    return {"shuffled_ce": ce_sum / max(1, n), "shuffled_acc": acc_sum / max(1, n)}


@torch.no_grad()
def eval_dit_flow(dit, vae, val_cache, device, amp, max_batches: int = 12,
                  batch_size: int = 16, seed: int = 777):
    ds = PackedTokenDataset(val_cache, dit.block_size * dit.max_blocks, dit.block_size,
                            max_sequences=max_batches * batch_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    dit.eval()
    vae.eval()
    block_size = dit.block_size
    max_blocks = dit.max_blocks
    fm_sum = zero_sum = 0.0
    n = 0
    for bi, tokens in enumerate(loader):
        if bi >= max_batches:
            break
        tokens = tokens.to(device, non_blocking=True)
        bsz = tokens.shape[0]
        g = torch.Generator().manual_seed(seed + bi * 7919)
        eps = torch.rand(bsz, max_blocks * block_size, dit.latent_dim, generator=g).to(device)
        t_blocks = torch.rand(bsz, max_blocks, generator=g).to(device)
        with autocast_ctx(device, amp):
            mu, _, _ = vae.encode(tokens, sample=False)
            fm, zero, _, _ = flow_loss_all_blocks(
                dit, mu, block_size, detach_clean=False,
                t_blocks=t_blocks, eps=eps,
            )
        fm_sum += fm.item()
        zero_sum += zero.item()
        n += 1
    return {
        "fm_mse": fm_sum / max(1, n),
        "zero_mse": zero_sum / max(1, n),
        "mse_ratio": fm_sum / max(1e-9, zero_sum),
        "batches": n,
    }


_GPT2_CACHE: dict[str, tuple] = {}
_STOPWORDS = set(
    "a an the and or but if so to of in on at for with from by as is was were be been "
    "being it its this that these those he she they them his her their our your my me "
    "i you we not no do does did have has had will would can could should there here "
    "then than when what who how why once upon one day little named very just but".split()
)
_SENTENCE_STARTERS = {
    "once", "one", "there", "the", "when", "after", "then", "this", "that", "his",
    "her", "their", "they", "she", "he", "it", "on", "in", "from", "but", "and",
}


def _get_gpt2(device):
    key = str(device)
    if key not in _GPT2_CACHE:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
        _GPT2_CACHE[key] = (tok, model)
    return _GPT2_CACHE[key]


def _prompt_adherence(records: list[dict]):
    """Lexical prompt-adherence diagnostics (content-word and entity recall)."""
    content_scores = []
    entity_scores = []
    for r in records:
        prompt = r.get("prompt", "") or ""
        cont = r.get("continuation", "") or ""
        cont_words = set(re.findall(r"[a-zA-Z]+", cont.lower()))
        p_words = re.findall(r"[a-zA-Z]+", prompt.lower())
        content = [w for w in p_words if len(w) >= 3 and w not in _STOPWORDS]
        if content:
            content_scores.append(sum(w in cont_words for w in content) / len(content))
        cap_words = re.findall(r"\b[A-Z][a-z]+\b", prompt)
        entities = [
            w for w in cap_words
            if w.lower() not in _STOPWORDS and w.lower() not in _SENTENCE_STARTERS
        ]
        if entities:
            entity_scores.append(sum(w.lower() in cont_words for w in entities) / len(entities))
    return {
        "prompt_adherence": float(np.mean(content_scores)) if content_scores else float("nan"),
        "prompt_entity_recall": float(np.mean(entity_scores)) if entity_scores else float("nan"),
    }


def generation_metrics(records: list[dict], skip_gpt2: bool = False, device=None,
                       val_cache: str | None = None):
    n = len(records)
    if n == 0:
        return {"num_samples": 0}
    lens = [len(r.get("generated_ids", [])) for r in records]
    repeat4 = []
    repeat3 = []
    distinct = []
    for r in records:
        ids = r.get("generated_ids", [])
        if len(ids) >= 4:
            grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
            repeat4.append(1.0 - len(set(grams)) / len(grams))
        if len(ids) >= 3:
            grams = [tuple(ids[i:i + 3]) for i in range(len(ids) - 2)]
            repeat3.append(1.0 - len(set(grams)) / len(grams))
        if ids:
            distinct.append(len(set(ids)) / len(ids))
    out = {
        "num_samples": n,
        "avg_generated_tokens": float(np.mean(lens)),
        "min_generated_tokens": int(np.min(lens)),
        "max_generated_tokens": int(np.max(lens)),
        "empty_continuation_rate": float(np.mean([l == 0 for l in lens])),
        "repeat_4gram_rate": float(np.mean(repeat4)) if repeat4 else float("nan"),
        "repeat_3gram_rate": float(np.mean(repeat3)) if repeat3 else float("nan"),
        "distinct_token_ratio": float(np.mean(distinct)) if distinct else float("nan"),
        "avg_gen_secs": float(np.mean([r.get("gen_secs", 0.0) for r in records])),
    }
    out.update(_prompt_adherence(records))
    if not skip_gpt2:
        try:
            _, model = _get_gpt2(device)
            nlls = []
            total_nll = 0.0
            total_tok = 0
            for r in records:
                prompt_ids = r["prompt_ids"]
                gen_ids = r.get("generated_ids", [])
                if not gen_ids:
                    continue
                ids = prompt_ids + gen_ids
                if len(ids) > 1024:
                    ids = ids[-1024:]
                    n_prompt = max(0, len(prompt_ids) - (len(prompt_ids) + len(gen_ids) - 1024))
                else:
                    n_prompt = len(prompt_ids)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                labels = inp.clone()
                labels[:, :n_prompt] = -100
                with torch.no_grad():
                    loss = model(input_ids=inp, labels=labels).loss.item()
                # loss is mean NLL over supervised tokens.
                nt = max(1, len(ids) - n_prompt)
                nlls.append(loss)
                total_nll += loss * nt
                total_tok += nt
            if nlls:
                out["gpt2_cond_ppl_mean"] = float(np.mean([math.exp(min(x, 20)) for x in nlls]))
                out["gpt2_cond_ppl_median"] = float(np.median([math.exp(min(x, 20)) for x in nlls]))
                out["gpt2_cond_ppl_token_weighted"] = float(
                    math.exp(min(total_nll / max(1, total_tok), 20))
                )
            # Real held-out continuation baseline of comparable length.
            if val_cache and Path(val_cache).exists():
                arr = np.load(val_cache, mmap_mode="r")
                seq_len = 256
                n_seq = len(arr) // seq_len
                target_len = int(round(np.mean(lens)))
                real_nlls = []
                real_tok_nll = 0.0
                real_tok = 0
                prompt_len = max(1, min(len(records[0]["prompt_ids"]), 40))
                for si in range(min(128, n_seq)):
                    seq = arr[si * seq_len:(si + 1) * seq_len]
                    if len(seq) <= prompt_len:
                        continue
                    cont = seq[prompt_len:prompt_len + target_len]
                    if len(cont) < 4:
                        continue
                    ids = [int(x) for x in seq[:prompt_len]] + [int(x) for x in cont]
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    labels = inp.clone()
                    labels[:, :prompt_len] = -100
                    with torch.no_grad():
                        loss = model(input_ids=inp, labels=labels).loss.item()
                    real_nlls.append(loss)
                    real_tok_nll += loss * int(len(cont))
                    real_tok += int(len(cont))
                if real_nlls:
                    out["gpt2_real_cond_ppl_mean"] = float(
                        np.mean([math.exp(min(x, 20)) for x in real_nlls])
                    )
                    out["gpt2_real_cond_ppl_token_weighted"] = float(
                        math.exp(min(real_tok_nll / max(1, real_tok), 20))
                    )
        except Exception as e:  # pragma: no cover - optional scorer failure should be visible
            out["gpt2_error"] = repr(e)
    return out


def run_sampler_comparison(
    device,
    dit_ckpt: str,
    vae_ckpt: str,
    val_cache: str = "outputs/data/tinystories_val.npy",
    num_prompts: int = 4,
    prompt_tokens: int = 32,
    prompts_file: str | None = None,
    solver: str = "heun",
    steps: int = 16,
    max_new_blocks: int = 4,
    base_seed: int = 1337,
    reencode_options=(False, True),
    cfg_scales=(1.0, 1.5, 2.0, 2.5),
    skip_gpt2: bool = False,
    out_json: str = "outputs/metrics/sampler_comparison.json",
    out_jsonl: str = "outputs/metrics/sampler_comparison_samples.jsonl",
):
    """Generate the same prompts across (reencode_history x cfg_scale) settings.

    Logs every sample (JSONL) plus a summary JSON with GPT-2 conditional PPL,
    repetition, diversity, and lexical prompt-adherence diagnostics.
    """
    dit, vae, _, vae_source = load_models(dit_ckpt, vae_ckpt, device)
    tokenizer, _, _ = get_tokenizer()
    prompts = []
    if prompts_file:
        texts = json.loads(Path(prompts_file).read_text())
        for i, text in enumerate(texts):
            prompts.append((f"file[{i}]", tokenizer(text, add_special_tokens=False)["input_ids"]))
    else:
        prompts = load_default_prompts(
            val_cache, tokenizer, num_prompts=num_prompts, n_tokens=prompt_tokens,
            block_size=dit.block_size,
        )
    results = []
    all_records = []
    for reencode in reencode_options:
        for cfg_scale in cfg_scales:
            records = []
            for i, (source, prompt_ids) in enumerate(prompts):
                seed = base_seed + i  # distinct seed per prompt
                rec = sample_continuation(
                    dit, vae, tokenizer, prompt_ids, device,
                    block_size=dit.block_size, max_blocks=dit.max_blocks,
                    max_new_blocks=max_new_blocks, solver=solver, steps=steps,
                    seed=seed, temperature=0.0, top_k=0, beam_size=0,
                    cfg_scale=float(cfg_scale), reencode_history=bool(reencode),
                )
                rec.update({
                    "comparison_id": f"cfg{cfg_scale}_reenc{int(bool(reencode))}",
                    "prompt_source": source, "prompt_index": i,
                    "cfg_scale": float(cfg_scale),
                    "reencode_history": bool(reencode),
                })
                records.append(rec)
            gm = generation_metrics(records, skip_gpt2=skip_gpt2, device=device,
                                    val_cache=val_cache)
            summary = {"cfg_scale": float(cfg_scale),
                       "reencode_history": bool(reencode), **gm}
            results.append(summary)
            all_records.extend(records)
            print(
                f"[compare] cfg_scale={cfg_scale} reencode={bool(reencode)} "
                f"ppl_mean={gm.get('gpt2_cond_ppl_mean', float('nan')):.1f} "
                f"ppl_median={gm.get('gpt2_cond_ppl_median', float('nan')):.1f} "
                f"adherence={gm.get('prompt_adherence', float('nan')):.3f} "
                f"entity={gm.get('prompt_entity_recall', float('nan')):.3f} "
                f"empty={gm.get('empty_continuation_rate', 0.0):.3f}",
                flush=True,
            )
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dit_checkpoint": dit_ckpt,
        "vae_source": vae_source,
        "solver": solver, "steps": steps, "max_new_blocks": max_new_blocks,
        "base_seed": base_seed,
        "num_prompts": len(prompts),
        "cfg_scales": [float(c) for c in cfg_scales],
        "reencode_history": [bool(r) for r in reencode_options],
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")
    print(
        f"[compare] wrote summary {out_json} and {len(all_records)} samples to {out_jsonl}",
        flush=True,
    )
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="frozen")
    ap.add_argument("--vae-ckpt", default="outputs/checkpoints/vae_best.pt")
    ap.add_argument("--dit-ckpt", default="outputs/checkpoints/dit_best.pt")
    ap.add_argument("--samples-jsonl", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-vae", action="store_true")
    ap.add_argument("--skip-dit", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-gpt2", action="store_true")
    ap.add_argument("--max-vae-batches", type=int, default=32)
    ap.add_argument("--max-dit-batches", type=int, default=12)
    ap.add_argument("--device", default=None)
    # Sampler comparison grid: reencode_history in {False, True} x
    # cfg_scale in {1.0, 1.5, 2.0, 2.5}.
    ap.add_argument("--comparison", action="store_true",
                    help="run the reencode_history x cfg_scale sampler comparison grid")
    ap.add_argument("--comparison-prompts", type=int, default=4)
    ap.add_argument("--comparison-prompt-tokens", type=int, default=32)
    ap.add_argument("--comparison-prompts-file", default=None)
    ap.add_argument("--comparison-solver", choices=["euler", "heun"], default="heun")
    ap.add_argument("--comparison-steps", type=int, default=16)
    ap.add_argument("--comparison-max-new-blocks", type=int, default=4)
    ap.add_argument("--comparison-base-seed", type=int, default=1337)
    ap.add_argument("--comparison-val-cache", default="outputs/data/tinystories_val.npy")
    ap.add_argument("--comparison-out", default="outputs/metrics/sampler_comparison.json")
    ap.add_argument("--comparison-jsonl", default="outputs/metrics/sampler_comparison_samples.jsonl")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = use_bf16(device)
    report = {"tag": args.tag, "time": time.time()}

    if not args.skip_vae and Path(args.vae_ckpt).exists():
        ck = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
        cfg = ck["train_config"]
        model = BlockVAE(**ck["model_config"]).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        dcfg = cfg["data"]
        val_ds = PackedTokenDataset(dcfg["val_cache"], dcfg["seq_len"], dcfg["block_size"],
                                    max_sequences=dcfg.get("val_max_sequences"))
        bs = min(32, len(val_ds))
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, drop_last=False,
                                num_workers=dcfg.get("num_workers", 0),
                                pin_memory=device.type == "cuda")
        metrics = evaluate_vae(model, val_loader, device, amp, cfg,
                               args.max_vae_batches, seed=cfg["seed"] + 1234)
        metrics.update(shuffle_latent_ce(model, val_loader, device, amp,
                                         min(16, args.max_vae_batches), seed=cfg["seed"] + 5))
        metrics["ckpt_step"] = ck.get("step")
        report["vae"] = metrics
        print("[eval][vae] " + json.dumps(metrics, indent=2), flush=True)
        del model
        torch.cuda.empty_cache()

    if not args.skip_dit and Path(args.dit_ckpt).exists():
        dit, vae, dit_ck, vae_source = load_models(args.dit_ckpt, args.vae_ckpt, device)
        train_cfg = dit_ck.get("train_config", {})
        data_cfg = train_cfg.get("data", {})
        val_cache = data_cfg.get("val_cache", "outputs/data/tinystories_val.npy")
        # Evaluate flow matching with the VAE paired with this DiT checkpoint.
        flow = eval_dit_flow(
            dit, vae, val_cache, device, amp, max_batches=args.max_dit_batches,
            batch_size=16, seed=777,
        )
        pair = {
            "dit_checkpoint": args.dit_ckpt,
            "vae_source": vae_source,
            "joint_vae": bool(dit_ck.get("joint_vae", False)),
            "dit_step": dit_ck.get("step"),
            "dit_params": dit.num_parameters(),
            "vae_params": vae.num_parameters(),
            "flow": flow,
        }
        report["dit"] = pair
        print("[eval][dit] " + json.dumps(pair, indent=2), flush=True)

    if not args.skip_gen and args.samples_jsonl and Path(args.samples_jsonl).exists():
        records = [json.loads(line) for line in Path(args.samples_jsonl).read_text().splitlines() if line.strip()]
        gm = generation_metrics(records, skip_gpt2=args.skip_gpt2, device=device,
                                val_cache="outputs/data/tinystories_val.npy")
        report["generation"] = gm
        print("[eval][generation] " + json.dumps(gm, indent=2), flush=True)

    if args.comparison:
        comparison = run_sampler_comparison(
            device, args.dit_ckpt, args.vae_ckpt,
            val_cache=args.comparison_val_cache,
            num_prompts=args.comparison_prompts,
            prompt_tokens=args.comparison_prompt_tokens,
            prompts_file=args.comparison_prompts_file,
            solver=args.comparison_solver,
            steps=args.comparison_steps,
            max_new_blocks=args.comparison_max_new_blocks,
            base_seed=args.comparison_base_seed,
            cfg_scales=(1.0, 1.5, 2.0, 2.5),
            reencode_options=(False, True),
            skip_gpt2=args.skip_gpt2,
            out_json=args.comparison_out,
            out_jsonl=args.comparison_jsonl,
        )
        report["comparison"] = comparison

    out = Path(args.out or f"outputs/metrics/eval_{args.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
