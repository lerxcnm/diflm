"""Memory-efficient loss helpers for the 50k-vocab reconstruction head."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def chunked_cross_entropy(hidden, targets, weight, chunk_size: int = 512):
    """Cross entropy over a large vocabulary without materializing all logits at once.

    Head projection + loss are recomputed per chunk in backward via activation
    checkpointing, keeping peak memory proportional to ``chunk_size``.
    """
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    n = flat_t.numel()
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        hc = flat_h[start:end]
        tc = flat_t[start:end]

        def fn(h_chunk, t_chunk, w):
            logits = F.linear(h_chunk, w)
            return F.cross_entropy(logits.float(), t_chunk, reduction="sum")

        if torch.is_grad_enabled() and hc.requires_grad:
            part = checkpoint(fn, hc, tc, weight, use_reentrant=False)
        else:
            part = fn(hc, tc, weight)
        total = total + part
    return total / max(1, n)


@torch.no_grad()
def chunked_ce_stats(hidden, targets, weight, chunk_size: int = 512, positions=None):
    """Return CE, overall token accuracy, and accuracy on positions==True.

    ``positions`` is an optional boolean tensor shaped like targets.
    """
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1).long()
    flat_pos = positions.reshape(-1) if positions is not None else None
    n = flat_t.numel()
    loss_sum = 0.0
    correct = 0
    sel_correct = 0
    sel_total = 0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        logits = F.linear(flat_h[start:end], weight).float()
        tc = flat_t[start:end]
        loss_sum += F.cross_entropy(logits, tc, reduction="sum").item()
        pred = logits.argmax(dim=-1)
        hit = pred == tc
        correct += int(hit.sum().item())
        if flat_pos is not None:
            sel = flat_pos[start:end]
            sel_total += int(sel.sum().item())
            sel_correct += int((hit & sel).sum().item())
    acc = correct / max(1, n)
    sel_acc = (sel_correct / sel_total) if sel_total > 0 else float("nan")
    return loss_sum / max(1, n), acc, sel_acc, sel_total
