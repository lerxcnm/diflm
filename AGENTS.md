# AGENTS.md — Continuous Latent Diffusion Language Model (Phase 1)

## Project Goal
Build, train, and evaluate a real, small-scale, self-supervised **Continuous Latent Diffusion Language Model** in PyTorch from scratch. The objective of Phase 1 is to prove that the core architecture—compressing text blocks into a smooth continuous latent space via a Text VAE, then generating future latent blocks via a Block-Causal Flow-Matching Diffusion Transformer (DiT)—produces coherent, fluent text continuations on real narrative data.

## Hard Constraints (No Fake Smoke Tests)
- **No toy/dummy validation:** Do NOT stop after verifying tensor shapes or running 10 steps on synthetic data and declare the project complete.
- **Real data only:** Train and evaluate on real Hugging Face text datasets (default: `roneneldan/TinyStories`; configurable to `euclaise/writingprompts` or `Salesforce/wikitext` `wikitext-103-raw-v1`).
- **Hardware-aware scaling:** Detect available GPU/VRAM (`torch.cuda`) at startup and configure batch size, gradient accumulation, and `bf16`/`fp16` mixed precision appropriately so training actually converges on the user's machine.
- **Prove it with outputs:** Training is not considered working until held-out validation metrics pass the acceptance gates below AND readable generated continuations are saved to `outputs/samples.txt`.

## Architecture Specification

### 1. Tokenization & Data Pipeline
- Use a standard pretrained BPE tokenizer (`gpt2` via `transformers`)—do not train a custom tokenizer.
- Pack documents into fixed-length sequences (default `seq_len = 256` tokens) divided into contiguous blocks of `block_size = 16` tokens (`16` blocks per sequence).
- Support streaming or cached local tokenization via Hugging Face `datasets` so data loading does not bottleneck GPU training.

### 2. Stage 1: Text VAE (`src/models/vae.py`)
- **Encoder:** Bidirectional Transformer operating per block (or with block-level pooling/projection) that maps each token/block into a continuous Gaussian latent distribution $(\mu, \log \sigma^2)$ with compact `latent_dim = 16` per latent token.
- **Decoder:** Transformer decoder that reconstructs discrete tokens conditioned on the sampled continuous latents $z_0$.
- **Training Objectives (critical for a smooth latent space):**
  1. Cross-entropy token reconstruction loss.
  2. **BERT-style masked reconstruction:** Randomly mask 15% of input tokens fed to the encoder so the latent space learns semantic structure rather than brittle memorization.
  3. **KL Regularization:** Standard Gaussian prior KL loss with a small weight ($\beta$ schedule / free-bits floor) to prevent posterior collapse while keeping latents well-scaled for diffusion.

### 3. Stage 2: Block-Causal Flow-Matching DiT (`src/models/dit.py`)
- **Prior Transport (Rectified Flow / Flow Matching):**
  - Define linear interpolation from noise $t = 0$ ($\epsilon \sim \mathcal{N}(0, I)$) to clean latent $t = 1$ ($z_0$):
    $$z_t = (1 - t)\epsilon + t z_0$$
  - Target velocity: $v^* = z_0 - \epsilon$.
  - Train the DiT with MSE loss on predicted velocity $v_\theta(z_t^{(b)}, t \mid z_0^{(<b)})$.
- **Attention Structure:** Block-causal attention mask—tokens attend bidirectionally *within* the current noisy block $b$, and causally to clean historical blocks $<b$.
- **Joint vs. Frozen VAE Training:**
  - Support a `--joint-vae` mode (recommended default after Stage 1) where the VAE continues co-adapting alongside the DiT using stop-gradient on historical blocks `sg(z_0^(<b))` plus a frozen reference-encoder KL regularizer to prevent latent drift.
  - Also support `--freeze-vae` as a clean baseline ablation.

### 4. End-to-End Inference (`src/inference/sample.py`)
- Encode a text prompt prefix through the VAE encoder into clean latent blocks.
- For each new block to generate: sample Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, integrate the learned velocity field from $t = 0 \to 1$ using Euler or Heun ODE steps (configurable, default `16` steps) conditioned on prior blocks, then decode the resulting latent block to text tokens via the VAE decoder.

## Repository Structure
```text
configs/          # YAML configs (model sizes, dataset choice, hyperparameters)
src/
  data/           # Dataset loading, tokenization, block packing
  models/         # vae.py, dit.py, blocks.py (RoPE, AdaLN-Zero, block-causal masks)
  training/       # train_vae.py, train_dit.py, losses.py
  inference/      # sample.py (ODE sampler + prompt continuation)
tests/            # Fast unit tests for masks, shapes, ODE solver, and VAE round-trip
outputs/          # Checkpoints, training metrics CSV/JSON, and generated text samples