# Phase 1 Evaluation Report

Environment: NVIDIA RTX 3080 (10 GB), Python 3.12, existing UV virtualenv at
`/home/lerxcnm/Code/.venv`; no new virtualenv was created. All numbers are on the
held-out TinyStories validation split (400k tokens cached, 1,024 × 256-token sequences
used for most evaluations).

## Reproduce the evaluation

```bash
# VAE metrics (baseline, smooth continuation, noise-robust decoder)
PYTHONPATH=. python -m src.inference.evaluate --tag vae --vae-ckpt outputs/checkpoints/vae_best.pt --skip-dit --skip-gen --out outputs/metrics/eval_vae.json
PYTHONPATH=. python -m src.inference.evaluate --tag vae_smooth --vae-ckpt outputs/checkpoints/vae_smooth.pt --skip-dit --skip-gen --out outputs/metrics/eval_vae_smooth.json
PYTHONPATH=. python -m src.inference.evaluate --tag vae_robust --vae-ckpt outputs/checkpoints/vae_robust.pt --skip-dit --skip-gen --out outputs/metrics/eval_vae_robust.json

# Frozen DiT + selected block-aligned samples
PYTHONPATH=. python -m src.inference.evaluate --tag frozen \
    --vae-ckpt outputs/checkpoints/vae_best.pt --dit-ckpt outputs/checkpoints/dit_best.pt \
    --samples-jsonl outputs/samples.jsonl --out outputs/metrics/eval_frozen.json

# Short story-prompt variant (generation metrics only)
PYTHONPATH=. python -m src.inference.evaluate --tag frozen_prompts --skip-vae --skip-dit \
    --samples-jsonl outputs/frozen_samples.jsonl --out outputs/metrics/eval_frozen_prompts.json

# Joint ablation (co-adapted VAE is embedded in the checkpoint)
PYTHONPATH=. python -m src.inference.evaluate --tag joint --skip-vae \
    --dit-ckpt outputs/checkpoints/dit_joint_last.pt \
    --samples-jsonl outputs/joint_samples.jsonl --out outputs/metrics/eval_joint.json
```

## 1. Text VAE (held-out, teacher-forced)

| Metric | Baseline VAE `vae_best` | β=0.016 continuation `vae_smooth` | Noise-robust decoder `vae_robust` |
|---|---:|---:|---:|
| Clean reconstruction CE | 0.104 | 0.107 | 0.130 |
| Clean token accuracy | 98.4% | 98.3% | 97.8% |
| Encoder-masked CE (15% BERT mask) | 0.445 | 0.449 | 0.606 |
| Encoder-masked accuracy | 91.6% | 91.4% | 89.8% |
| Accuracy on masked positions | 52.8% | 52.6% | 44.4% |
| Posterior KL (nats/latent token) | 43.3 | 23.4 | 42.6 (encoder frozen) |
| Posterior σ (mean) | 0.091 | 0.278 | 0.091 (encoder frozen) |
| Active latent dimensions | 16 / 16 | 16 / 16 | 16 / 16 |
| CE with shuffled latents | 15.67 | 15.09 | 12.72 |
| Shuffled-latent accuracy | 2.7% | 3.5% | 5.4% |

Interpretation:

- Reconstruction is very strong at the token level, and shuffled latents destroy
  reconstruction, so the decoder is not ignoring the latent code.
- The β=0.016 continuation keeps reconstruction essentially unchanged while reducing
  KL by 46% and increasing posterior σ from 0.09 to 0.28. Latent means remain
  near unit scale (`mu_rms ≈ 1.0`), well matched to the N(0, I) flow source.
- Decoder-only noise fine-tuning freezes the encoder, token embeddings, and output head.
  On the validation set, CE at latent noise σ=0.3 improves from **0.442 → 0.259** and at
  σ=0.5 from **1.735 → 0.706**, while clean CE moves only 0.104 → 0.130. This directly
  targets off-manifold latents produced by imperfect ODE integration.

## 2. Frozen Flow-Matching DiT

Two-stream training supervises all 16 blocks per forward pass (see README). Validation
flow MSE is computed on 12 fixed batches of 16 sequences with fixed noise/timesteps.

| Model | Held-out flow MSE | Zero-velocity MSE | MSE ratio |
|---|---:|---:|---:|
| Untrained DiT (zero init) | 1.613 | 1.613 | 1.000 |
| Frozen-VAE DiT, 3k steps | 0.720 | 1.613 | 0.446 |
| Frozen-VAE DiT, 12k steps (best ckpt step 11k) | 0.594 | 1.602 | 0.371 |
| Joint VAE+DiT, 1.5k joint steps (`dit_joint_last`) | 0.585 | 1.581 | 0.370 |

Residual velocity prediction improved through 12k steps (a further 800-step extension
at restored LR was still around ratio 0.38 and did not beat the saved best checkpoint,
so it was stopped). The checkpoint selected for generation is always the best held-out
flow MSE checkpoint at `outputs/checkpoints/dit_best.pt` (step 11k).

Joint-mode checks: reconstruction CE stayed at **0.077**, prior KL at **42.5**, and KL
to the frozen Stage-1 reference encoder stayed bounded at **≈0.25** over 1,500 joint
steps, so co-adaptation did not collapse or drift the latent space. It also did not
materially improve flow MSE or generation quality (see ablation below).

## 3. End-to-End Generation

Decoding: Heun-16 ODE from `t=0 → 1`, greedy VAE block decoding, up to 4 new blocks
(64 tokens), frozen DiT best checkpoint + robust decoder. Two prompt regimes were tested:

| Setting | Avg tokens | Empty | Repeat-4gram | Distinct-token | GPT-2 cond. PPL (mean / median / weighted) | Real TinyStories PPL (mean / weighted) |
|---|---:|---:|---:|---:|---:|---:|
| Block-aligned 32-token validation prompts (**selected**, `outputs/samples.txt`) | 51.3 | 0% | 0.20% | 0.790 | **135.1 / 122.0 / 135.9** | 12.8 / 12.2 |
| Short story prompts padded to block (`outputs/frozen_samples.txt`) | 57.5 | 0% | 0.20% | 0.779 | 229.5 / 184.4 / 197.2 | 14.9 / 14.15 |
| Joint `dit_joint_last` + embedded VAE, short story prompts (`outputs/joint_samples.txt`) | 43.1 | 12.5% | 0.23% | 0.809 | 454.5 / 446.3 / 406.0 | 16.1 / 15.1 |

GPT-2 conditional perplexity scores only generated continuation tokens given the
prompt, using the public GPT-2 scorer. The real baseline scores held-out TinyStories
continuations of comparable length under the same model.

Observations and limitations:

- Block-aligned prompts (two complete 16-token blocks, no EOS padding) are substantially
  better than short prompts padded with EOS: the model tends to treat EOS padding as the
  end of a story and starts a generic new story.
- At block-aligned prompts, the first generated block is often locally grammatical and
  on-topic; multi-block continuations gradually fall into recurring TinyStories-style
  templates and lose narrative specificity. Generated text is readable English but not
  consistently coherent over 64 tokens. This is the main quality gap.
- Heun-16 sampling is used because Euler-16 produced different (sometimes very short)
  decodings near block boundaries; Heun-16 matches Euler-32/64 trajectories. A unit test
  verifies both solvers reproduce a constant velocity field exactly.
- Beam-4 VAE decoding, top-k/temperature sampling, re-encoding generated history, and
  stronger-KL/smoother-latent DiT training were all tried as exploratory ablations; none
  consistently improved the selected validation GPT-2 PPL beyond the frozen-DiT +
  robust-decoder pipeline (re-encoding slightly lowered token-weighted PPL but worsened
  mean/median PPL). The β=0.016 smooth VAE is kept as a reproducible latent-space
  ablation (`outputs/checkpoints/vae_smooth.pt`, `configs/vae_mid3_tinystories.yaml`)
  because it halves KL at the same reconstruction quality, but the 6k-step DiT trained
  on it did not surpass the 12k-step baseline DiT in sample quality.

## 4. Acceptance Gates

Provisional gates defined at the start of the project (AGENTS.md referenced gates but
did not enumerate numeric thresholds):

| Gate | Result | Status |
|---|---|---|
| VAE reconstruction CE < 2.0 and accuracy > 55% | CE 0.104, accuracy 98.4% | PASS |
| Masked-encoder positions reconstructed above chance | 52.8% accuracy; masked CE 0.445 | PASS |
| No posterior collapse; all latent dims active | 16/16 dims active; σ=0.09 | PASS |
| Shuffling latents destroys reconstruction | CE 0.104 → 15.7 | PASS |
| Flow MSE beats zero-velocity baseline by ≥25% | ratio 0.371 (62.9% lower) | PASS |
| ODE solvers stable / correct | Heun-16 ≈ Euler-32/64; solver unit tests pass | PASS |
| Joint VAE drift bounded | ref KL ≈0.25; recon CE 0.077 | PASS |
| Readable, non-repetitive samples on held-out prompts | PPL 135 vs real 12.8; repeat-4gram 0.20%; locally fluent but multi-block narrative coherence limited | PARTIAL / WATCH |
| Joint mode improves over frozen baseline | flow ratio 0.370 vs 0.371, worse samples (PPL 406 vs 197 on same short-prompt setting) | NOT SELECTED |

The pipeline passes the quantitative reconstruction, latent-usage, flow-matching and ODE
gates and produces readable local continuations, but long-range narrative coherence and
arbitrary short-prompt alignment remain the clear limitations of this small Phase-1
model. Training was not stopped at a synthetic smoke test: all reported numbers come
from the real cached TinyStories validation split and checkpoints trained for thousands
of steps.
