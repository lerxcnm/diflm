"""Shared training/evaluation utilities."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import default_collate


def load_yaml(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _rebase_output_path(path: str | Path, output_root: Path) -> str:
    """Rebase paths under ``outputs/`` to a custom output root (e.g. Google Drive)."""
    p = Path(path)
    if p.parts and p.parts[0] == "outputs":
        return str(output_root.joinpath(*p.parts[1:]))
    return str(p)


def apply_output_dir(cfg: dict, output_dir: str | Path = "outputs") -> dict:
    """Point checkpoints, metrics/logs, and cached-data paths at ``output_dir``.

    Configs are authored relative to ``outputs/``. With ``--output-dir DIR`` all
    paths beginning with ``outputs/`` are rebased under ``DIR``; absolute paths
    outside ``outputs/`` are kept as-is. ``out_dir`` becomes ``DIR/checkpoints``
    and ``metrics_dir`` becomes ``DIR/metrics``.
    """
    root = Path(output_dir)
    cfg["output_root"] = str(root)
    cfg["out_dir"] = str(root / "checkpoints")
    cfg["metrics_dir"] = str(root / "metrics")
    for key in ("vae_checkpoint", "dit_checkpoint"):
        if cfg.get(key):
            cfg[key] = _rebase_output_path(cfg[key], root)
    data = cfg.get("data")
    if isinstance(data, dict):
        for key in ("train_cache", "val_cache", "train_latents_cache", "val_latents_cache"):
            if data.get(key):
                data[key] = _rebase_output_path(data[key], root)
    return cfg


def load_stage_config(path: str | Path, stage: str | None = None,
                      output_dir: str | Path = "outputs") -> dict:
    """Load a single-stage YAML or a combined ``vae``/``dit`` Colab YAML.

    Combined configs have top-level common settings (``seed``, ``data``,
    ``precision``, ``vae_checkpoint``, ...) plus ``vae: {model, train}`` and
    ``dit: {model, train}`` sections. ``stage`` selects which section to run.
    """
    raw = load_yaml(path)
    if isinstance(raw.get("vae"), dict) and isinstance(raw.get("dit"), dict):
        if stage not in ("vae", "dit"):
            raise ValueError(
                f"{path} is a combined config; pass stage='vae' or stage='dit'"
            )
        cfg = {k: v for k, v in raw.items() if k not in ("vae", "dit")}
        sec = raw[stage]
        cfg["model"] = sec["model"]
        cfg["train"] = sec["train"]
        cfg["data"] = {**raw.get("data", {}), **sec.get("data", {})}
        for k, v in sec.items():
            if k not in ("model", "train", "data"):
                cfg[k] = v
    else:
        cfg = raw
    return apply_output_dir(cfg, output_dir)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def use_bf16(device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def apply_hardware_scaling(cfg: dict, device, label: str = "train") -> dict:
    """Adapt micro-batch size and gradient accumulation to detected VRAM.

    Configs are authored for a reference GPU. On smaller/larger GPUs the micro
    batch scales (0.25x..2x) while gradient accumulation keeps the effective
    batch approximately constant. bf16 autocast is selected separately from the
    device capability check.
    """
    tcfg = cfg["train"]
    if device.type != "cuda":
        print(f"[{label}] CPU run: keeping configured batch={tcfg['batch_size']}", flush=True)
        return cfg
    total_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    ref_gb = float(tcfg.get("reference_vram_gb", 10.7))
    base_bs = int(tcfg["batch_size"])
    base_accum = int(tcfg.get("grad_accum", 1))
    if tcfg.get("auto_scale_batch", True):
        scale = min(2.0, max(0.25, total_gb / ref_gb))
        new_bs = max(1, int(round(base_bs * scale)))
        new_accum = max(1, int(round((base_bs * base_accum) / new_bs)))
        tcfg["batch_size"] = new_bs
        tcfg["grad_accum"] = new_accum
        print(
            f"[{label}] hardware scaling: {total_gb:.1f}GB VRAM (ref {ref_gb:.1f}GB) "
            f"batch {base_bs}x{base_accum} -> {new_bs}x{new_accum} "
            f"(effective {new_bs * new_accum})",
            flush=True,
        )
    return cfg


def autocast_ctx(device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.amp.autocast(device_type="cpu", enabled=False)


def atomic_save(obj, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_adamw(
    param_groups,
    *,
    lr: float,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    use_8bit: bool = False,
    label: str = "train",
):
    """Create AdamW, optionally using bitsandbytes 8-bit AdamW with clean fallback."""
    if use_8bit:
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                param_groups, lr=lr, weight_decay=weight_decay, betas=betas
            )
            print(f"[{label}] optimizer=bitsandbytes.optim.AdamW8bit", flush=True)
            return optimizer
        except Exception as exc:  # ImportError, missing CUDA kernels, unsupported args
            print(
                f"[{label}] WARNING: use_8bit_adam requested but "
                f"bitsandbytes.optim.AdamW8bit is unavailable ({exc!r}); "
                "falling back to torch.optim.AdamW",
                flush=True,
            )
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=betas)


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict | None):
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except Exception:
            # CUDA device count can differ between a Colab session and local runs.
            pass


def build_training_checkpoint(
    *,
    optimizer,
    scheduler,
    global_step: int,
    best_val_metric: float | None,
    extra: dict | None = None,
    rng_state: dict | None = None,
) -> dict:
    """Build a full resumable checkpoint dictionary.

    ``extra`` carries model weights/configs and validation metrics. Optimizer,
    LR scheduler, global step, best validation metric, and RNG state are always
    included so both ``last.pt`` and ``best.pt`` are complete training states.
    """
    state = {
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "global_step": int(global_step),
        "step": int(global_step),
        "best_val_metric": None if best_val_metric is None else float(best_val_metric),
        "rng_state": capture_rng_state() if rng_state is None else rng_state,
    }
    if extra:
        state.update(extra)
    return state


def load_optimizer_scheduler(checkpoint: dict, optimizer=None, scheduler=None):
    """Restore optimizer and LR scheduler state; tolerate legacy checkpoints."""
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        sched_state = checkpoint.get("scheduler")
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)
        else:
            gstep = int(checkpoint.get("global_step", checkpoint.get("step", 0)))
            scheduler.last_epoch = gstep
            if optimizer is not None and getattr(scheduler, "lr_lambdas", None):
                for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
                    group["lr"] = base * scheduler.lr_lambdas[0](gstep)
    return optimizer, scheduler


class DeterministicBatchStream:
    """Epoch-shuffled training stream that resumes exactly at a global step.

    Shuffling for epoch ``e`` is seeded with ``seed + e`` independent of global
    RNG state, so constructing the stream with ``start_step=S`` reproduces the
    exact batches an uninterrupted run would see after S optimizer steps.
    """

    def __init__(self, dataset, batch_size: int, seed: int = 0,
                 start_step: int = 0, grad_accum: int = 1):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.grad_accum = int(grad_accum)
        self.batches_per_epoch = len(dataset) // self.batch_size
        if self.batches_per_epoch <= 0:
            raise ValueError("dataset must contain at least one full batch")
        self._micro_index = int(start_step) * self.grad_accum
        self._perm_epoch = -1
        self._perm: list[int] = []

    def _permutation(self, epoch: int) -> list[int]:
        if self._perm_epoch != epoch:
            g = torch.Generator()
            g.manual_seed(self.seed + int(epoch))
            self._perm = torch.randperm(len(self.dataset), generator=g).tolist()
            self._perm_epoch = epoch
        return self._perm

    def next_batch(self):
        epoch = self._micro_index // self.batches_per_epoch
        batch_idx = self._micro_index % self.batches_per_epoch
        perm = self._permutation(epoch)
        indices = perm[batch_idx * self.batch_size:(batch_idx + 1) * self.batch_size]
        batch = default_collate([self.dataset[i] for i in indices])
        self._micro_index += 1
        return batch


class MetricLogger:
    """Append metrics to JSONL and mimic a readable console log."""

    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not append or not self.path.exists():
            self.path.write_text("")

    def log(self, record: dict):
        record = {"time": time.time(), **record}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def lr_lambda(step: int, warmup: int, max_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = min(1.0, (step - warmup) / float(max(1, max_steps - warmup)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + np.cos(np.pi * progress))


def fmt_secs(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"
