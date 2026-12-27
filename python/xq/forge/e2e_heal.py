# xq/python/xq/forge/e2e_heal.py
"""
XQ-Forge v2.2 +0 B End-to-End Forward-KL Scale & RMSNorm Healing (Optional PyTorch).

Optimizes ONLY the existing per-row FP32 scales (TXQ / RowF32), per-block FP16 scales
(VXQ / ATXQ Blk128F16), and existing RMSNorm weights while keeping 100% of quantized
integer/trellis codes FROZEN:
  - +0 extra wire bytes
  - 0 extra runtime FLOPs
  - Dimensionless multiplicative-gain re-parameterization:
        scale_eff = scale0 * clamp(gain, min_gain, max_gain)   (gain initialized to 1.0)
    eliminates scale-magnitude imbalance across layers (where raw scales span ~5e-4..5e-2).
  - Exact power-of-2 FP16 pre-scaling in FrozenXQLinear prevents FP16 Tensor Core overflow
    (>65504) when multiplying large integer trellis codes (`|q| <= 127`) over `K=12288`
    before applying small per-row scales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple


@dataclass
class E2EHealConfig:
    steps: int = 200
    grad_accum: int = 4
    lr_scale: float = 2.0e-3
    lr_norm: float = 1.0e-3
    warmup_steps: int = 16
    min_gain: float = 0.50
    max_gain: float = 1.50
    max_grad_norm: float = 1.0
    grad_scaler_init: float = 256.0
    grad_scaler_growth_factor: float = 1.5
    grad_scaler_growth_interval: int = 20
    log_interval: int = 20


def _require_torch():
    try:
        import torch  # type: ignore
        return torch
    except ImportError as exc:
        raise ImportError(
            "xq.forge.e2e_heal requires PyTorch (`pip install torch`)."
        ) from exc


def compute_safe_pow2_prescale(Q_int_abs_max: float, K: int) -> float:
    """
    Exact power-of-2 pre-scale `p2 = 2^floor(log2(c))` keeping `x_rot @ Q_int^T` well inside
    FP16 finite range (<= 65504) with zero mantissa rounding error in `s_eff / p2`.
    """
    c = 128.0 / (max(Q_int_abs_max, 1.0) * math.sqrt(max(float(K), 1.0)))
    return float(2.0 ** math.floor(math.log2(max(c, 1e-5))))


def build_frozen_xq_linear_class():
    """Return a `torch.nn.Module` subclass for frozen-code XQ linear projections."""
    torch = _require_torch()
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class FrozenXQLinear(nn.Module):
        """
        Frozen-code XQ linear layer with +0 B trainable multiplicative scale gains.

        Supports:
          - `mode="row"`: `Q_int` [M, K] (int8/int16) + `scale0` [M] (FP32) + optional `hadamard_fn`
          - `mode="block"`: `Q_int` [M, K] (int8/int16) + `scale0` [M, K // block_size] (FP16/FP32)
        """

        def __init__(
            self,
            Q_int,
            scale0,
            mode: str = "row",
            block_size: int = 128,
            min_gain: float = 0.50,
            max_gain: float = 1.50,
            hadamard_in: Optional[Callable] = None,
            hadamard_out: Optional[Callable] = None,
        ):
            super().__init__()
            if mode not in ("row", "block"):
                raise ValueError(f"Unsupported mode {mode!r}; expected 'row' or 'block'")
            self.mode = mode
            self.block_size = int(block_size)
            self.min_gain = float(min_gain)
            self.max_gain = float(max_gain)
            self.hadamard_in = hadamard_in
            self.hadamard_out = hadamard_out

            self.register_buffer("Q_int", Q_int.detach().contiguous())
            self.register_buffer("scale0", scale0.detach().to(torch.float32).contiguous())
            self.scale_gain = nn.Parameter(
                torch.ones_like(self.scale0, dtype=torch.float32)
            )

            if mode == "row":
                M, K = Q_int.shape
                q_max = float(Q_int.detach().abs().max().item()) if Q_int.numel() else 1.0
                self.prescale = compute_safe_pow2_prescale(q_max, K)
            else:
                self.prescale = 1.0

        def effective_scale(self):
            g = self.scale_gain.clamp(self.min_gain, self.max_gain)
            return self.scale0 * g

        def export_scale(self, round_fp16: bool = False):
            s = self.effective_scale().detach()
            if round_fp16:
                s = s.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
            return s

        def forward(self, x):
            xr = self.hadamard_in(x) if self.hadamard_in is not None else x
            if self.mode == "row":
                s_eff = self.effective_scale()
                p2 = self.prescale
                xr_s = (xr.float() * p2).to(torch.float16)
                y_raw = F.linear(xr_s, self.Q_int.to(torch.float16))
                y = (y_raw.float() * (s_eff / p2)).to(x.dtype)
            else:
                M, K = self.Q_int.shape
                nb = K // self.block_size
                s_eff = self.effective_scale().to(torch.float16)  # [M, nb]
                W_eff = (
                    self.Q_int.view(M, nb, self.block_size).to(torch.float16)
                    * s_eff.unsqueeze(-1)
                ).view(M, K)
                y = F.linear(xr.to(torch.float16), W_eff).to(x.dtype)
            if self.hadamard_out is not None:
                y = self.hadamard_out(y)
            return y

    return FrozenXQLinear


def sparse_topk_forward_kl(student_logits, teacher_indices, teacher_probs):
    """
    Memory-efficient exact Top-K Forward-KL:
      KL(P_T || P_S) = sum_{k in TopK} P_T(k) * (log P_T(k) - log P_S(k))
    Computes `log_softmax` in FP32 without materializing a full dense teacher tensor.
    """
    torch = _require_torch()
    import torch.nn.functional as F  # type: ignore

    log_p_s = F.log_softmax(student_logits.float(), dim=-1)
    gathered = torch.gather(log_p_s, -1, teacher_indices.long())
    p_t = teacher_probs.float().clamp_min(1e-12)
    kl = (p_t * (torch.log(p_t) - gathered)).sum(dim=-1)
    return kl.mean()


def heal_e2e_forward_kl(
    scale_params: Iterable,
    norm_params: Iterable,
    step_loss_fn: Callable[[int], object],
    config: Optional[E2EHealConfig] = None,
    on_log: Optional[Callable[[int, float, float, float, int], None]] = None,
) -> dict:
    """
    Run bulletproof +0 B E2E Forward-KL healing over dimensionless multiplicative gains.

    Parameters
    ----------
    scale_params:
        Trainable `scale_gain` parameters (initialized to 1.0) from `FrozenXQLinear` layers.
    norm_params:
        Trainable `norm_gain` parameters (initialized to 1.0) wrapping existing RMSNorm weights.
    step_loss_fn:
        Callable `(micro_step_idx) -> scalar_kl_tensor` executing one forward pass and returning
        the Forward-KL loss tensor (scaled internally by `1 / grad_accum`).
    config:
        `E2EHealConfig` hyperparameters.
    on_log:
        Optional callback `(step, mean_kl, lr_scale, grad_scale, skipped_steps)`.

    Returns
    -------
    dict with keys `initial_kl`, `final_kl`, `skipped_steps`, `steps_completed`.
    """
    torch = _require_torch()
    cfg = config or E2EHealConfig()

    s_list = [p for p in scale_params if p.requires_grad]
    n_list = [p for p in norm_params if p.requires_grad]
    all_params = s_list + n_list
    if not all_params:
        raise ValueError("No trainable scale_gain or norm_gain parameters supplied")

    param_groups = []
    if s_list:
        param_groups.append({"params": s_list, "lr": cfg.lr_scale})
    if n_list:
        param_groups.append({"params": n_list, "lr": cfg.lr_norm})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    use_cuda = any(p.is_cuda for p in all_params)
    scaler = torch.amp.GradScaler(
        "cuda" if use_cuda else "cpu",
        enabled=use_cuda,
        init_scale=cfg.grad_scaler_init,
        growth_factor=cfg.grad_scaler_growth_factor,
        growth_interval=cfg.grad_scaler_growth_interval,
    )

    def lr_mult(step_idx: int) -> float:
        if step_idx <= cfg.warmup_steps:
            return float(step_idx) / float(max(cfg.warmup_steps, 1))
        prog = float(step_idx - cfg.warmup_steps) / float(max(cfg.steps - cfg.warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    initial_kl: Optional[float] = None
    last_kl = float("nan")
    skipped = 0
    micro_idx = 0

    for step in range(1, cfg.steps + 1):
        mult = lr_mult(step)
        g_idx = 0
        if s_list:
            opt.param_groups[g_idx]["lr"] = cfg.lr_scale * mult
            g_idx += 1
        if n_list:
            opt.param_groups[g_idx]["lr"] = cfg.lr_norm * mult

        opt.zero_grad(set_to_none=True)
        acc_kl = 0.0
        bad_micro = False
        for _ in range(cfg.grad_accum):
            loss = step_loss_fn(micro_idx)
            micro_idx += 1
            if not torch.isfinite(loss):
                bad_micro = True
                break
            acc_kl += float(loss.detach().item()) / float(cfg.grad_accum)
            scaler.scale(loss / float(cfg.grad_accum)).backward()

        if bad_micro:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue

        scaler.unscale_(opt)
        all_finite = True
        for p in all_params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                all_finite = False
                break

        if not all_finite:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            scaler.update()
            continue

        torch.nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm)
        scaler.step(opt)
        scaler.update()

        with torch.no_grad():
            for p in all_params:
                p.clamp_(cfg.min_gain, cfg.max_gain)

        if initial_kl is None:
            initial_kl = acc_kl
        last_kl = acc_kl

        if on_log is not None and (step == 1 or step % cfg.log_interval == 0 or step == cfg.steps):
            cur_lr = opt.param_groups[0]["lr"]
            cur_scale = float(scaler.get_scale()) if use_cuda else 1.0
            on_log(step, acc_kl, cur_lr, cur_scale, skipped)

    return {
        "initial_kl": float(initial_kl) if initial_kl is not None else float("nan"),
        "final_kl": float(last_kl),
        "skipped_steps": int(skipped),
        "steps_completed": int(cfg.steps),
    }
