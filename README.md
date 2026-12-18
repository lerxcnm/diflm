# Continuous Latent Diffusion Language Model (Phase 1)

A small-scale, from-scratch PyTorch implementation of a continuous latent diffusion
language model trained on real `roneneldan/TinyStories` text:

1. **Text VAE** — a per-block bidirectional transformer encoder with BERT-style 15%
   token masking produces a 16-d diagonal Gaussian latent per token. A causal
   transformer decoder cross-attends to the latent block and reconstructs tokens.
2. **Block-causal flow-matching DiT** — a Diffusion Transformer with RoPE and
   per-token AdaLN-Zero time conditioning learns rectified flow along
   `z_t = (1 - t) eps + t z0` with target velocity `v = z0 - eps`.
3. **End-to-end sampler** — encodes a prompt with the VAE, generates new latent blocks
   with Euler/Heun ODE integration, and decodes them autoregressively with the VAE decoder.

All runs used the existing UV virtualenv at `/home/lerxcnm/Code/.venv` on an
RTX 3080 (10 GB); this project does **not** create or manage a virtualenv.

## Layout

```text
configs/                     YAML configs (VAE, smooth-VAE continuation, frozen/joint DiT, prompts)
src/data/pipeline.py         GPT-2 tokenizer, streaming HF dataset cache, 16x16 block packing
src/data/preencode_latents.py frozen-VAE latent memmap cache + JSON metadata + dataset
src/models/blocks.py         attention, RoPE, AdaLN helpers, block-causal masks
src/models/vae.py            per-block Text VAE + greedy/beam/sampling block decoder
src/models/dit.py            two-stream block-causal flow DiT + inference helper
src/training/train_vae.py    Stage-1 VAE training (β schedule, free bits, masking)
src/training/train_dit.py    frozen or joint VAE flow training with hardware scaling
src/training/finetune_decoder.py  decoder-only latent-noise robustness fine-tune
src/training/losses.py       memory-efficient chunked 50k-vocab CE
src/inference/sample.py      ODE sampler + prompt continuation
src/inference/evaluate.py    held-out VAE / flow / generation evaluation
tests/test_core.py           masks, train/inference equivalence, flow identity, VAE, ODE tests
outputs/                     caches, checkpoints, metrics JSON, samples and logs
```

## Data

Real Hugging Face data is streamed once and cached as flat `uint16` token shards:

```bash
PYTHONPATH=. python -m src.data.pipeline --dataset tinystories --split train \
    --out outputs/data/tinystories_train.npy --max-tokens 12000000 --seed 1337 --shuffle
PYTHONPATH=. python -m src.data.pipeline --dataset tinystories --split validation \
    --out outputs/data/tinystories_val.npy --max-tokens 400000
```

`--dataset` also accepts `writingprompts` or `wikitext` (`wikitext-103-raw-v1`).
The cached shards contain 12,000,000 training tokens (53,504 documents) and
400,000 validation tokens (2,304 documents).

## Training

```bash
# Stage 1: baseline Text VAE (beta=0.002, 4000 steps)
PYTHONPATH=. python -m src.training.train_vae --config configs/vae_tinystories.yaml

# Optional Stage-1 refinement: continue at beta=0.016 for 900 steps from the
# baseline checkpoint to smooth the posterior / halve KL with near-identical CE.
# This writes checkpoints_smooth/vae_last.pt; the packaged final weights used for
# the ablation are outputs/checkpoints/vae_smooth.pt.
PYTHONPATH=. python -m src.training.train_vae \
    --config configs/vae_mid3_tinystories.yaml \
    --init-from outputs/checkpoints/vae_best.pt

# Optional decoder-only robustness fine-tune (encoder/embeddings frozen). Trains
# the decoder on posterior means + Gaussian latent noise so off-manifold generated
# latents decode more reliably. Produces outputs/checkpoints/vae_robust.pt.
PYTHONPATH=. python -m src.training.finetune_decoder \
    --config configs/vae_tinystories.yaml --vae-ckpt outputs/checkpoints/vae_best.pt \
    --out outputs/checkpoints/vae_robust.pt --steps 600 --batch-size 24 --lr 0.0001 \
    --noise-min 0.1 --noise-max 0.6 --clean-prob 0.2

# Stage 2a: frozen-VAE flow DiT (checkpoint best validation at each 250 steps;
# --resume --max-steps N continues training from dit_last.pt).
PYTHONPATH=. python -m src.training.train_dit --config configs/dit_tinystories.yaml

# Stage 2b: joint VAE+DiT co-adaptation initialized from the frozen DiT checkpoint
PYTHONPATH=. python -m src.training.train_dit --config configs/dit_joint_tinystories.yaml

# Unit tests (17 tests, including sliding-window equivalence, checkpointing,
# latent-cache windowing/resume, CFG, and full-state resume determinism)
PYTHONPATH=. python -m pytest -q tests/test_core.py
```

Both trainers call `apply_hardware_scaling`: they inspect `torch.cuda` VRAM at startup,
scale micro-batch size between 0.25x and 2x relative to `reference_vram_gb` while keeping
the effective batch roughly constant via gradient accumulation, and use bf16 autocast
when the GPU supports it (fp32 otherwise).

### Two-stream DiT training

Supervising one target block per sequence wastes most of a forward pass. Instead each
forward pass concatenates:

- a **clean stream** of `z0` for all 16 blocks with block-causal attention, and
- a **noisy stream** of `z_t` for all 16 blocks, where noisy block `b` attends only to
  clean blocks `< b` and to itself.

Clean and noisy streams share RoPE positions and are distinguished by a type embedding
and per-token timestep conditioning (clean tokens use `t = 1`). All 16 blocks are
supervised in one pass. At inference this reduces to
`[clean history blocks | noisy target block]` with a block-causal mask. A unit test
checks that the two-stream training forward and the inference helper are numerically
equivalent (`test_train_two_stream_matches_inference_block_causal`).

**Classifier-free guidance (CFG):** on every training step, historical clean context is
replaced with zeros for each sample independently with probability `cfg_drop_prob`
(default `0.15`, set in the DiT configs), so the same weights learn both conditional and
unconditional velocity fields. At inference, `--cfg-scale` defaults to `2.0`; when it is
greater than `1.0`, each ODE evaluation computes both
`v_uncond = v(zeros_history)` and `v_cond = v(history)` and combines
`v = v_uncond + cfg_scale * (v_cond - v_uncond)`. At `cfg_scale=1.0` only the
conditional pass is computed and trajectories are exactly identical to non-CFG
inference (covered by tests).

### Joint VAE mode

`--joint-vae` trains the DiT and VAE together. Every historical latent in the clean
stream is detached (`sg(z0^(<b))`); a block's latent receives flow gradient only from
its own noisy-target prediction. Extra terms are reconstruction CE on sampled blocks,
the prior KL, and a diagonal-Gaussian KL to a frozen copy of the Stage-1 encoder
posterior.

### Full checkpoint state, resume, and Colab / Google Drive

Both `vae_last.pt` / `dit_last.pt` and the corresponding `*_best.pt` checkpoints store the
full training state: model weights/config, optimizer, LR scheduler (`LambdaLR`), global
`step`/`global_step`, `best_val_metric`, RNG state (Python/NumPy/Torch/CUDA), and any
validation metrics. Training batches come from `DeterministicBatchStream`, which seeds
each epoch's shuffle by `seed + epoch` and resumes from `start_step * grad_accum`; thus
`--resume` restores model, optimizer, scheduler, best metric, RNG, and data position
exactly. Validation/sampling preserve the training RNG stream.

`train_vae.py`, `train_dit.py`, and `sample.py` accept `--output-dir` (default `outputs/`).
All config paths under `outputs/` are rebased under that root: checkpoints/logs go to
`<root>/checkpoints`, `<root>/metrics`, periodic sample sheets to `<root>/samples`, and
cached data paths under `outputs/data/` are read from `<root>/data/`.

For a scaled Colab run (100M TinyStories tokens, 12-layer / 512-wide DiT, bf16,
`cfg_drop_prob: 0.15`, checkpoint + sample generation every 2000 steps), use the combined
config `configs/colab_tinystories_100m.yaml`. It has both `vae:` and `dit:` sections that
`train_vae.py` and `train_dit.py` resolve automatically for their respective stages:

```bash
# Cache data once on Drive (example path from the config comments)
PYTHONPATH=. python -m src.data.pipeline --dataset tinystories --split train \
    --out /content/drive/MyDrive/latent_diff_run1/data/tinystories_100m_train.npy \
    --max-tokens 100000000 --seed 1337 --shuffle
PYTHONPATH=. python -m src.data.pipeline --dataset tinystories --split validation \
    --out /content/drive/MyDrive/latent_diff_run1/data/tinystories_100m_val.npy \
    --max-tokens 2000000

# Train either stage with all outputs/logs/data rebased to Google Drive
PYTHONPATH=. python -m src.training.train_vae \
    --config configs/colab_tinystories_100m.yaml \
    --output-dir /content/drive/MyDrive/latent_diff_run1
PYTHONPATH=. python -m src.training.train_dit \
    --config configs/colab_tinystories_100m.yaml \
    --output-dir /content/drive/MyDrive/latent_diff_run1
```

Periodic samples are written to `<output-dir>/samples/step_XXXXXXX.{txt,jsonl}` at
`sample_every` steps (they use distinct seeds per prompt and CFG from the config).

### Stage-2 performance / long-context options

All new fields are optional; old configs, checkpoints, and `--resume` remain compatible.

1. **Pre-encoded frozen-VAE latent cache** — `src/data/preencode_latents.py` runs the
   eval-mode VAE encoder once (`sample=False`, posterior mean `mu`) over a packed token
   shard and writes a memmap `(num_blocks, block_size, latent_dim)` plus a `.json`
   metadata sidecar (`block_size`, `latent_dim`, `num_blocks`, `vae_ckpt`, ...):

   ```bash
   PYTHONPATH=. python -m src.data.preencode_latents \
       --config configs/colab_tinystories_100m.yaml \
       --vae-ckpt /content/drive/MyDrive/latent_diff_run1/checkpoints/vae_best.pt \
       --tokens-path /content/drive/MyDrive/latent_diff_run1/data/tinystories_100m_train.npy \
       --out /content/drive/MyDrive/latent_diff_run1/data/tinystories_100m_train_latents.npy \
       --batch-size 256 --dtype float16
   ```

   Repeat for the validation shard with `val_latents_cache`. Set
   `data.train_latents_cache` and `data.val_latents_cache` in a DiT config
   (`configs/colab_tinystories_100m.yaml` already does). In frozen (`--joint-vae` off)
   mode `train_dit.py` uses `PreencodedLatentDataset` windows directly and does **not**
   load the VAE onto the GPU during training; if `sample_every > 0` it lazily loads the
   VAE for periodic samples and then offloads/frees it. Joint mode ignores latent caches.

2. **Sliding-window local layers + periodic global attention** — DiT model config fields
   `swa_window_blocks: null` (e.g. `8` = current block + previous 8 clean blocks) and
   `global_attn_every: 4` (layers 3, 7, 11, ... in 0-based order use full block-causal
   attention; all other layers use the sliding-window mask). Both the two-stream
   training mask and the inference helper apply the same local/global layer pattern and
   remain numerically equivalent. `null`/defaults reproduce the old full-attention model.

3. **Gradient checkpointing** — `train.grad_checkpointing: false` by default. When true,
   each DiT block forward is wrapped in `torch.utils.checkpoint.checkpoint(...,
   use_reentrant=False)` during training, reducing activation memory with matching
   gradients (covered by a smoke test).

4. **8-bit AdamW** — `train.use_8bit_adam: false` by default. When true both
   `train_vae.py` and `train_dit.py` try `bitsandbytes.optim.AdamW8bit`; if
   `bitsandbytes` is missing or fails to initialize, they log a clear warning and fall
   back to `torch.optim.AdamW`. Optimizer state saves/restores through the normal
   full-state checkpoint path.

`configs/colab_tinystories_100m.yaml` enables pre-encoded latent cache paths, SWA window
8 with global attention every 4 layers, gradient checkpointing, and 8-bit AdamW for the
scaled Colab preset. Existing `configs/dit_tinystories.yaml` and
`configs/dit_joint_tinystories.yaml` keep `swa_window_blocks: null`,
`grad_checkpointing: false`, `use_8bit_adam: false`, and `*_latents_cache: null`.

## Sampling and evaluation

```bash
# Recommended final sampling: block-aligned held-out TinyStories prompts (32 tokens =
# 2 full blocks), Heun-16 ODE, frozen DiT + noise-robust decoder.
PYTHONPATH=. python -m src.inference.sample \
    --dit-ckpt outputs/checkpoints/dit_best.pt \
    --vae-ckpt outputs/checkpoints/vae_robust.pt \
    --solver heun --steps 16 --max-new-blocks 4 \
    --num-prompts 8 --prompt-tokens 32 --cfg-scale 1.0 \
    --out outputs/samples.txt --out-jsonl outputs/samples.jsonl

# Arbitrary short story prompts (padded to a full block with EOS; see limitations)
PYTHONPATH=. python -m src.inference.sample \
    --dit-ckpt outputs/checkpoints/dit_best.pt \
    --vae-ckpt outputs/checkpoints/vae_robust.pt \
    --solver heun --steps 16 --max-new-blocks 4 --cfg-scale 1.0 \
    --prompts-file configs/prompts.json \
    --out outputs/frozen_samples.txt --out-jsonl outputs/frozen_samples.jsonl

# Joint-model ablation (uses the co-adapted VAE embedded in the checkpoint)
PYTHONPATH=. python -m src.inference.sample \
    --dit-ckpt outputs/checkpoints/dit_joint_last.pt \
    --solver heun --steps 16 --max-new-blocks 4 --cfg-scale 1.0 \
    --prompts-file configs/prompts.json \
    --out outputs/joint_samples.txt --out-jsonl outputs/joint_samples.jsonl

# Evaluation: VAE held-out metrics, DiT flow MSE, generation statistics + GPT-2 PPL
PYTHONPATH=. python -m src.inference.evaluate --tag frozen \
    --vae-ckpt outputs/checkpoints/vae_best.pt \
    --dit-ckpt outputs/checkpoints/dit_best.pt \
    --samples-jsonl outputs/samples.jsonl \
    --out outputs/metrics/eval_frozen.json

# Quick sampler diagnostic: reencode_history in {False, True} x
# cfg_scale in {1.0, 1.5, 2.0, 2.5}, logging samples + GPT-2 PPL + prompt adherence.
PYTHONPATH=. python -m src.inference.evaluate --tag compare --comparison \
    --skip-vae --skip-dit --skip-gen --comparison-prompts 4 \
    --comparison-val-cache outputs/data/tinystories_val.npy \
    --comparison-out outputs/metrics/sampler_comparison.json \
    --comparison-jsonl outputs/metrics/sampler_comparison_samples.jsonl \
    --out outputs/metrics/eval_compare.json
```

**Legacy note:** checkpoints in `outputs/` were trained before the CFG-dropout upgrade
(`cfg_drop_prob` was introduced afterwards), so the reproduction commands for existing
artifacts pass `--cfg-scale 1.0`. New training runs (including
`configs/colab_tinystories_100m.yaml`) train with context dropout and should use the
default `--cfg-scale 2.0`; the comparison grid above is the diagnostic for choosing a
scale on a CFG-trained checkpoint.

Sampler options include `--cfg-scale` (default `2.0`), `--solver euler|heun`, `--steps`,
`--temperature`, `--top-k`, `--beam-size`, `--reencode-history`, `--max-new-tokens`, and
`--output-dir` (default `outputs/`). Distinct seeds are assigned per prompt
(`base_seed + prompt_index * num_seeds + replicate`). Heun-16 is recommended: Euler-16
can still shift decoded tokens near block boundaries, while Heun-16 matches Euler-32/64
outputs. Generation is capped at the 16-block training context.

## Results

See [`EVALUATION.md`](EVALUATION.md) for the full held-out report, ablations, and
limitations. Summary of the selected pipeline:

- Stage-1 VAE: held-out clean CE **0.104**, token accuracy **98.4%**; masked-encoder CE
  **0.445** with **91.6%** accuracy; 16/16 active dims; shuffling latents raises CE to
  **15.7**, confirming the decoder genuinely uses the latents.
- Smooth VAE (β=0.016 continuation): clean CE **0.107**, accuracy **98.3%**, KL reduced
  from **43.3 → 23.4**, posterior σ **0.09 → 0.28**.
- Decoder robustness fine-tune: held-out CE at latent noise σ=0.5 improves from
  **1.74 → 0.71** while clean CE remains **0.130**.
- Frozen DiT: held-out flow MSE **0.594** vs zero-velocity baseline **1.602**
  (**0.371x**, a 63% reduction), best checkpoint at 11k steps of a 12k-step run.
- Generation (final samples, block-aligned prompts): GPT-2 conditional perplexity
  **135** mean / **122** median / **136** token-weighted (real TinyStories continuation
  baseline **12.8** mean), 0% empty continuations, 0.2% repeated 4-grams. Continuations
  are locally fluent English but long-range narrative coherence remains limited (see
  limitations).
