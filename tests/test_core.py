import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from src.data.preencode_latents import PreencodedLatentDataset
from src.models.blocks import block_causal_mask, block_causal_window_mask, causal_bool_mask
from src.models.dit import (
    DiT,
    flow_loss_all_blocks,
    predict_target_velocity,
    sample_cfg_drop_mask,
    two_stream_mask,
    two_stream_window_mask,
)
from src.models.vae import BlockVAE
from src.inference.sample import cfg_velocity, integrate_flow
from src.training.common import (
    DeterministicBatchStream,
    atomic_save,
    build_training_checkpoint,
    load_optimizer_scheduler,
    load_stage_config,
    restore_rng_state,
    set_seed,
)


def make_vae(block_size=8, latent_dim=4):
    return BlockVAE(
        vocab_size=65, real_vocab_size=64, mask_token_id=64, bos_token_id=63,
        d_model=32, n_enc_layers=1, n_dec_layers=1, n_heads=2, d_ff=64,
        latent_dim=latent_dim, block_size=block_size, max_blocks=4, dropout=0.0,
    )


def make_dit(block_size=8, latent_dim=4, max_blocks=4, randomize_ada=False,
             swa_window_blocks=None, global_attn_every=4, grad_checkpointing=False):
    dit = DiT(
        latent_dim=latent_dim, block_size=block_size, max_blocks=max_blocks,
        d_model=32, depth=2, n_heads=2, d_ff=64, dropout=0.0,
        swa_window_blocks=swa_window_blocks,
        global_attn_every=global_attn_every,
        grad_checkpointing=grad_checkpointing,
    )
    if randomize_ada:
        with torch.no_grad():
            for block in dit.blocks:
                block.ada.weight.normal_(std=0.05)
                block.ada.bias.normal_(std=0.05)
            dit.final_ada.weight.normal_(std=0.05)
            dit.final_ada.bias.normal_(std=0.05)
            dit.final_linear.weight.normal_(std=0.05)
    return dit.eval()


def test_block_causal_mask_semantics():
    m = block_causal_mask(3, 2)
    assert m.shape == (6, 6)
    assert m[2, 3] and m[3, 2]  # inside a block: bidirectional
    assert m[4, 1] and not m[1, 4]  # causal across blocks
    assert torch.all(torch.diag(m))


def test_two_stream_mask_semantics():
    nb, bs = 3, 2
    L = nb * bs
    m = two_stream_mask(nb, bs)
    assert m.shape == (2 * L, 2 * L)
    # clean block 1 query (index 2) sees clean blocks 0,1 but not clean block 2 or noisy
    assert m[2, 0] and m[2, 2] and not m[2, 5]
    assert not m[2, L:].any()
    # noisy block 1 query (index L+2) sees clean block 0 only, and noisy block 1 only
    assert m[L + 2, 0] and m[L + 2, 1]
    assert not m[L + 2, 2] and not m[L + 2, 3]  # not own/future clean
    assert m[L + 2, L + 2] and m[L + 2, L + 3]  # bidirectional noisy own block
    assert not m[L + 2, L + 0] and not m[L + 2, L + 4]  # no other noisy blocks
    # noisy block 0 sees no clean keys
    assert not m[L, :L].any()


def test_dit_block_causal_attention_direction():
    torch.manual_seed(0)
    dit = make_dit(randomize_ada=True)
    bsz, bs, nb, d = 2, 8, 3, 4
    z = torch.randn(bsz, nb * bs, d)
    t = torch.full((bsz, nb * bs), 0.4)
    mask = block_causal_mask(nb, bs)
    positions = torch.arange(nb * bs)
    with torch.no_grad():
        y1 = dit(z, t, mask, positions=positions)
        z2 = z.clone()
        z2[:, -bs:] += 1.0
        y2 = dit(z2, t, mask, positions=positions)
        # earlier blocks cannot see the changed final block
        assert torch.allclose(y1[:, :-bs], y2[:, :-bs], atol=1e-6)
        # token 0 of the final block can see later tokens in its own block
        assert not torch.allclose(y1[:, -bs], y2[:, -bs], atol=1e-6)


def test_train_two_stream_matches_inference_block_causal():
    torch.manual_seed(1)
    dit = make_dit(randomize_ada=True)
    bs, nb, d = 8, 3, 4
    z0 = torch.randn(1, nb, bs, d)
    t_blocks = torch.rand(1, nb)
    eps = torch.randn(1, nb * bs, d)
    with torch.no_grad():
        _, _, _, pred_target = flow_loss_all_blocks(
            dit, z0, block_size=bs, detach_clean=False, t_blocks=t_blocks, eps=eps
        )
    b = 2
    L = nb * bs
    t_b = t_blocks[0, b]
    z_t_b = (1 - t_b) * eps[:, b * bs:(b + 1) * bs] + t_b * z0[0, b]
    history = z0[:, :b].reshape(1, b * bs, d)
    with torch.no_grad():
        pred_inf = predict_target_velocity(dit, history, z_t_b, float(t_b))
    train_block_pred = pred_target[:, b * bs:(b + 1) * bs]
    assert torch.allclose(train_block_pred, pred_inf, atol=1e-5)


def test_flow_loss_zero_init_and_identity():
    torch.manual_seed(0)
    dit = make_dit()
    bs, nb, d = 8, 3, 4
    z0 = torch.randn(2, nb, bs, d)
    t_blocks = torch.rand(2, nb)
    eps = torch.randn(2, nb * bs, d)
    fm, zero, target_v, pred = flow_loss_all_blocks(
        dit, z0, block_size=bs, t_blocks=t_blocks, eps=eps
    )
    # zero-initialized DiT predicts zero velocity, so loss equals zero baseline
    assert torch.allclose(fm, zero, atol=1e-6)
    assert torch.allclose(pred, torch.zeros_like(pred), atol=1e-6)
    assert torch.allclose(target_v, z0.reshape(2, -1, d) - eps, atol=1e-6)


def test_vae_shapes_and_roundtrip():
    torch.manual_seed(0)
    vae = make_vae().eval()
    tokens = torch.randint(0, 64, (2, 3, 8))
    mu, logvar, z = vae.encode(tokens, sample=False)
    assert mu.shape == (2, 3, 8, 4)
    assert logvar.shape == mu.shape
    assert torch.equal(mu, z)
    hidden = vae.decode_hidden(z, tokens)
    assert hidden.shape == (2, 3, 8, 32)
    logits = vae.decode_logits(z, tokens)
    assert logits.shape == (2, 3, 8, 64)
    flat_z = z.reshape(2 * 3, 8, 4)
    ids = vae.decode_block_tokens(flat_z, temperature=0.0)
    assert ids.shape == (2 * 3, 8)
    assert ids.max().item() < 64 and ids.min().item() >= 0
    beam_ids = vae.decode_block_beam(flat_z[:1], num_beams=3)
    assert beam_ids.shape == (1, 8)
    assert beam_ids.max().item() < 64 and beam_ids.min().item() >= 0


def test_vae_masking_injects_mask_token():
    vae = make_vae().eval()
    tokens = torch.randint(0, 64, (1, 1, 8))
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[0, 0, 0] = True
    torch.manual_seed(1)
    mu_a, _, _ = vae.encode(tokens, sample=False)
    torch.manual_seed(1)
    mu_b, _, _ = vae.encode(tokens, mask=mask, sample=False)
    assert not torch.allclose(mu_a[0, 0, 0], mu_b[0, 0, 0])


def test_ode_solvers_reproduce_constant_velocity_field():
    z0 = torch.randn(1, 4, 3)
    eps = torch.randn_like(z0)
    target = z0 - eps
    for solver in ("euler", "heun"):
        out = integrate_flow(lambda z, t: target, eps.clone(), steps=16, solver=solver)
        assert torch.allclose(out, z0, atol=1e-5), solver


def test_causal_bool_mask():
    m = causal_bool_mask(4)
    assert bool(m[3, 0]) and not bool(m[0, 3])
    assert torch.equal(m, torch.tril(torch.ones(4, 4, dtype=torch.bool)))

def test_cfg_dropout_zeroes_history_and_drop_rate():
    torch.manual_seed(0)
    dit = make_dit(randomize_ada=True)
    bsz, nb, bs, d = 2, 3, 8, 4
    z0 = torch.randn(bsz, nb, bs, d)
    t_blocks = torch.rand(bsz, nb)
    eps = torch.randn(bsz, nb * bs, d)
    with torch.no_grad():
        _, _, _, pred_cond = flow_loss_all_blocks(
            dit, z0, block_size=bs, detach_clean=False,
            t_blocks=t_blocks, eps=eps, cfg_drop_prob=0.0,
        )
        _, _, _, pred_drop = flow_loss_all_blocks(
            dit, z0, block_size=bs, detach_clean=False,
            t_blocks=t_blocks, eps=eps, cfg_drop_prob=1.0,
        )
    # cf_drop_prob=1.0 must remove all historical conditioning from every sample.
    assert not torch.allclose(pred_cond, pred_drop, atol=1e-6)
    L = nb * bs
    z0f = z0.reshape(bsz, L, d)
    t_tok = t_blocks[:, :, None].expand(bsz, nb, bs).reshape(bsz, L)
    z_t = (1 - t_tok[..., None]) * eps + t_tok[..., None] * z0f
    seq = torch.cat([torch.zeros_like(z0f), z_t], dim=1)
    t_seq = torch.cat([torch.ones(bsz, L), t_tok], dim=1)
    type_ids = torch.cat([torch.zeros(L, dtype=torch.long), torch.ones(L, dtype=torch.long)])
    positions = torch.cat([torch.arange(L), torch.arange(L)])
    mask = two_stream_mask(nb, bs)
    with torch.no_grad():
        ref = dit(seq, t_seq, mask, type_ids=type_ids, positions=positions)[:, L:]
    assert torch.allclose(pred_drop, ref, atol=1e-5)
    # Per-sample dropout probability is wired to cfg_drop_prob (0.15).
    g = torch.Generator().manual_seed(123)
    drop = sample_cfg_drop_mask(20000, 0.15, "cpu", generator=g).float()
    assert abs(drop.mean().item() - 0.15) < 0.015
    assert torch.equal(
        sample_cfg_drop_mask(4, 0.0, "cpu"),
        torch.zeros(4, 1, 1, dtype=torch.bool),
    )
    assert torch.equal(
        sample_cfg_drop_mask(4, 1.0, "cpu"),
        torch.ones(4, 1, 1, dtype=torch.bool),
    )


def test_cfg_inference_equivalence_at_scale_one_and_formula():
    torch.manual_seed(3)
    dit = make_dit(randomize_ada=True).eval()
    bsz, b, bs, d = 1, 2, 8, 4
    history = torch.randn(bsz, b * bs, d)
    z = torch.randn(bsz, bs, d)
    t_value = 0.37
    with torch.no_grad():
        v_cond = predict_target_velocity(dit, history, z, t_value)
        v_cfg1 = cfg_velocity(dit, history, z, t_value, cfg_scale=1.0)
        v_uncond = predict_target_velocity(dit, torch.zeros_like(history), z, t_value)
        v_cfg2 = cfg_velocity(dit, history, z, t_value, cfg_scale=2.0)
    assert torch.allclose(v_cfg1, v_cond, atol=1e-6)
    assert torch.allclose(v_cfg2, v_uncond + 2.0 * (v_cond - v_uncond), atol=1e-6)
    # Full ODE trajectory at cfg_scale=1.0 is identical to conditional integration.
    noise = torch.randn(bsz, bs, d)
    with torch.no_grad():
        z_cfg1 = integrate_flow(
            lambda zz, tt: cfg_velocity(dit, history, zz, tt, cfg_scale=1.0),
            noise.clone(), steps=6, solver="heun",
        )
        z_cond = integrate_flow(
            lambda zz, tt: predict_target_velocity(dit, history, zz, tt),
            noise.clone(), steps=6, solver="heun",
        )
    assert torch.allclose(z_cfg1, z_cond, atol=1e-5)


def _assert_nested_close(a, b, atol=1e-6):
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            _assert_nested_close(a[k], b[k], atol=atol)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_nested_close(x, y, atol=atol)
    elif torch.is_tensor(a):
        assert torch.allclose(a.float(), b.float(), atol=atol)
    else:
        assert a == b


def test_full_checkpoint_resume_determinism(tmp_path):
    # Synthetic small problem exercising the same full-state checkpoint helpers,
    # LR scheduler, RNG state, and deterministic batch stream as the trainers.
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(64, 4), torch.randn(64, 2))

    def make_parts():
        torch.manual_seed(123)
        model = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.2), nn.Linear(8, 2)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s: 0.2 + 0.8 * (1.0 / (1.0 + 0.1 * s))
        )
        return model, optimizer, scheduler

    def train_step(model, optimizer, scheduler, stream):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(2):  # grad_accum=2
            xb, yb = stream.next_batch()
            loss = ((model(xb) - yb) ** 2).mean()
            (loss / 2).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        return sum(losses) / len(losses)

    # Uninterrupted run: 4 optimizer steps, checkpoint at step 2.
    set_seed(7)
    model, optimizer, scheduler = make_parts()
    stream = DeterministicBatchStream(data, batch_size=4, seed=11, start_step=0, grad_accum=2)
    best_metric = float("inf")
    ckpt_path = tmp_path / "last.pt"
    for step in range(1, 5):
        loss = train_step(model, optimizer, scheduler, stream)
        best_metric = min(best_metric, loss)
        if step == 2:
            ckpt = build_training_checkpoint(
                optimizer=optimizer, scheduler=scheduler, global_step=step,
                best_val_metric=best_metric, extra={"model": model.state_dict()},
            )
            atomic_save(ckpt, ckpt_path)
    next_batch_cont = stream.next_batch()
    next_rand_cont = torch.rand(6)

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "scheduler", "global_step", "step",
                "best_val_metric", "rng_state"):
        assert key in loaded
    assert loaded["global_step"] == loaded["step"] == 2

    # Resumed run from step 2 -> 4 in a fresh process-like state.
    set_seed(999)
    model2, optimizer2, scheduler2 = make_parts()
    model2.load_state_dict(loaded["model"])
    load_optimizer_scheduler(loaded, optimizer2, scheduler2)
    restore_rng_state(loaded["rng_state"])
    stream2 = DeterministicBatchStream(
        data, batch_size=4, seed=11, start_step=loaded["global_step"], grad_accum=2
    )
    best_metric2 = float(loaded["best_val_metric"])
    for step in range(loaded["global_step"] + 1, 5):
        loss = train_step(model2, optimizer2, scheduler2, stream2)
        best_metric2 = min(best_metric2, loss)
    next_batch_res = stream2.next_batch()
    next_rand_res = torch.rand(6)

    _assert_nested_close(model.state_dict(), model2.state_dict(), atol=1e-6)
    _assert_nested_close(optimizer.state_dict(), optimizer2.state_dict(), atol=1e-6)
    _assert_nested_close(scheduler.state_dict(), scheduler2.state_dict(), atol=1e-8)
    if torch.is_tensor(next_batch_cont):
        assert next_batch_cont.equal(next_batch_res)
    else:
        assert all(torch.equal(a, b) for a, b in zip(next_batch_cont, next_batch_res))
    assert torch.allclose(next_rand_cont, next_rand_res, atol=1e-7)
    assert abs(best_metric - best_metric2) < 1e-7


def test_colab_100m_config_and_output_dir_rebasing():
    root = "/content/drive/MyDrive/latent_diff_run1"
    cfg = load_stage_config(
        "configs/colab_tinystories_100m.yaml", stage="dit", output_dir=root
    )
    assert cfg["precision"] == "bf16"
    assert cfg["data"]["train_tokens"] == 100_000_000
    assert cfg["model"]["depth"] >= 12
    assert 512 <= cfg["model"]["d_model"] <= 768
    assert cfg["model"]["swa_window_blocks"] == 8
    assert cfg["model"]["global_attn_every"] == 4
    assert cfg["train"]["cfg_drop_prob"] == 0.15
    assert "grad_checkpointing" in cfg["train"]
    assert "use_8bit_adam" in cfg["train"]
    assert cfg["train"]["sample_every"] > 0
    assert cfg["train"]["ckpt_every"] > 0
    assert cfg["out_dir"] == f"{root}/checkpoints"
    assert cfg["metrics_dir"] == f"{root}/metrics"
    assert cfg["vae_checkpoint"] == f"{root}/checkpoints/vae_best.pt"
    assert cfg["data"]["train_cache"] == f"{root}/data/tinystories_100m_train.npy"
    assert cfg["data"]["val_cache"] == f"{root}/data/tinystories_100m_val.npy"
    assert cfg["data"]["train_latents_cache"] == f"{root}/data/tinystories_100m_train_latents.npy"
    assert cfg["data"]["val_latents_cache"] == f"{root}/data/tinystories_100m_val_latents.npy"
    vcfg = load_stage_config(
        "configs/colab_tinystories_100m.yaml", stage="vae", output_dir=root
    )
    assert vcfg["out_dir"] == f"{root}/checkpoints"
    assert vcfg["train"]["max_steps"] > 0
    assert "n_enc_layers" in vcfg["model"]

def test_windowed_block_and_two_stream_masks():
    m = block_causal_window_mask(4, 2, window_blocks=1)
    # block 3 query (token 6) attends blocks 2 and 3 only, never block 1/0
    assert m[6, 4] and m[6, 6] and m[6, 7]
    assert not m[6, 2] and not m[6, 0]
    # future blocks are still forbidden
    assert not m[2, 6]
    full = block_causal_window_mask(4, 2, window_blocks=None)
    assert torch.equal(full, block_causal_mask(4, 2))

    t = two_stream_window_mask(4, 2, window_blocks=1)
    L = 8
    # clean block 3 sees clean blocks 2,3 only
    assert t[6, 4] and t[6, 6] and not t[6, 2]
    # noisy block 3 sees previous-1 clean block 2 (not block 1) + its own noisy block
    assert t[L + 6, 4] and t[L + 6, L + 6]
    assert not t[L + 6, 2] and not t[L + 6, L + 2]
    # noisy block 0 sees no clean history
    assert not t[L, :L].any()


def test_sliding_window_two_stream_matches_inference_block_causal():
    torch.manual_seed(5)
    # depth=2 with global_attn_every=2: layer 0 is local sliding (W=1), layer 1 global.
    dit = make_dit(
        swa_window_blocks=1, global_attn_every=2, randomize_ada=True
    ).eval()
    bs, nb, d = 8, 3, 4
    z0 = torch.randn(1, nb, bs, d)
    t_blocks = torch.rand(1, nb)
    eps = torch.randn(1, nb * bs, d)
    with torch.no_grad():
        _, _, _, pred_target = flow_loss_all_blocks(
            dit, z0, block_size=bs, detach_clean=False,
            t_blocks=t_blocks, eps=eps,
        )
    for b in range(nb):
        t_b = t_blocks[0, b]
        z_t_b = (1 - t_b) * eps[:, b * bs:(b + 1) * bs] + t_b * z0[0, b]
        history = z0[:, :b].reshape(1, b * bs, d)
        with torch.no_grad():
            pred_inf = predict_target_velocity(dit, history, z_t_b, float(t_b))
        train_block_pred = pred_target[:, b * bs:(b + 1) * bs]
        assert torch.allclose(train_block_pred, pred_inf, atol=1e-5), b


def test_grad_checkpointing_matches_gradients():
    torch.manual_seed(7)
    dit_plain = make_dit(randomize_ada=True).train()
    dit_ckpt = make_dit(randomize_ada=True).train()
    dit_ckpt.load_state_dict(dit_plain.state_dict())
    dit_ckpt.grad_checkpointing = True
    bs, nb, d = 8, 3, 4
    z0 = torch.randn(2, nb, bs, d)
    t_blocks = torch.rand(2, nb)
    eps = torch.randn(2, nb * bs, d)
    fm_plain, _, _, _ = flow_loss_all_blocks(
        dit_plain, z0, block_size=bs, t_blocks=t_blocks, eps=eps, cfg_drop_prob=0.0
    )
    fm_ckpt, _, _, _ = flow_loss_all_blocks(
        dit_ckpt, z0, block_size=bs, t_blocks=t_blocks, eps=eps, cfg_drop_prob=0.0
    )
    assert torch.allclose(fm_plain, fm_ckpt, atol=1e-6)
    fm_plain.backward()
    fm_ckpt.backward()
    nonzero = 0
    for (name, p1), (_, p2) in zip(dit_plain.named_parameters(), dit_ckpt.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, name
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), name
        nonzero += int(p1.grad.abs().sum().item() > 0)
    assert nonzero > 0


def test_preencoded_latent_dataset_and_stream_resume(tmp_path):
    nb, bs, d = 20, 4, 3
    arr = np.arange(nb * bs * d, dtype=np.float32).reshape(nb, bs, d)
    path = tmp_path / "latents.npy"
    np.save(path, arr.astype(np.float16))
    path.with_suffix(".json").write_text(json.dumps({
        "block_size": bs, "latent_dim": d, "num_blocks": nb, "vae_ckpt": "dummy.pt"
    }))
    ds = PreencodedLatentDataset(path, seq_len=2 * bs, block_size=bs)
    assert len(ds) == 10
    x0 = ds[0]
    assert tuple(x0.shape) == (2, bs, d)
    assert x0.dtype == torch.float16
    assert torch.allclose(x0.float(), torch.tensor(arr[:2], dtype=torch.float32))
    assert torch.allclose(ds[9].float(), torch.tensor(arr[18:20], dtype=torch.float32))
    ds_limited = PreencodedLatentDataset(
        path, seq_len=2 * bs, block_size=bs, max_sequences=4
    )
    assert len(ds_limited) == 4

    # DeterministicBatchStream over pre-encoded windows resumes at the same global step.
    stream = DeterministicBatchStream(ds, batch_size=3, seed=5, start_step=0, grad_accum=1)
    batches = [stream.next_batch() for _ in range(6)]  # 3 batches/epoch, spans 2 epochs
    assert tuple(batches[0].shape) == (3, 2, bs, d)
    resumed = DeterministicBatchStream(ds, batch_size=3, seed=5, start_step=4, grad_accum=1)
    for expected in batches[4:6]:
        got = resumed.next_batch()
        assert torch.allclose(got.float(), expected.float())
