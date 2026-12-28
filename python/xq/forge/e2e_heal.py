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
  - Exact FP32 matmul accumulation inside `FrozenXQLinear` prevents FP16 Tensor Core overflow
    (>65504) when multiplying integer trellis codes (`|q| <= 127`) over `K=12288` with large
    activations, while `compute_safe_pow2_prescale(..., act_abs_max=...)` provides an exact
    power-of-2 helper for optional FP16 pre-scaled callers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple


@dataclass
class E2EHealConfig:
    steps: int = 200
    grad_accum: int = 4
    lr_scale: float = 1.5e-3
    lr_norm: float = 2.0e-3
    warmup_steps: int = 16
    min_gain: float = 0.50
    max_gain: float = 1.50
    max_grad_norm: float = 1.0
    grad_scaler_init: float = 256.0
    grad_scaler_growth_factor: float = 1.5
    grad_scaler_growth_interval: int = 20
    log_interval: int = 20
    prox_lambda: float = 5.0e-3


def _require_torch():
    try:
        import torch  # type: ignore
        return torch
    except ImportError as exc:
        raise ImportError(
            "xq.forge.e2e_heal requires PyTorch (`pip install torch`)."
        ) from exc


def compute_safe_pow2_prescale(Q_int_abs_max: float, K: int, act_abs_max: float = 1.0) -> float:
    """
    Exact power-of-2 pre-scale `p2 = 2^floor(log2(c))` guaranteeing the worst-case inner product
    `K * Q_int_abs_max * act_abs_max * p2 <= 32768.0 < 65504.0` stays strictly inside FP16 finite
    range with zero mantissa rounding error in `s_eff / p2`.
    """
    denom = max(float(Q_int_abs_max), 1.0) * max(float(act_abs_max), 1e-6) * max(float(K), 1.0)
    c = 32768.0 / denom
    return float(2.0 ** math.floor(math.log2(max(c, 1e-12))))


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
            with torch.autocast(device_type=xr.device.type, enabled=False):
                if self.mode == "row":
                    s_eff = self.effective_scale()  # FP32 [M]
                    # Exact FP32 inner product (even under FP16 autocast) eliminates GEMM overflow.
                    y_raw = F.linear(xr.float(), self.Q_int.float())
                    y = (y_raw * s_eff).to(x.dtype)
                else:
                    M, K = self.Q_int.shape
                    nb = K // self.block_size
                    s_eff = self.effective_scale()  # FP32 [M, nb]
                    W_eff = (
                        self.Q_int.view(M, nb, self.block_size).float()
                        * s_eff.unsqueeze(-1)
                    ).view(M, K)
                    y = F.linear(xr.float(), W_eff).to(x.dtype)
            if self.hadamard_out is not None:
                y = self.hadamard_out(y)
            return y

    return FrozenXQLinear


def sparse_topk_forward_kl(student_logits, teacher_indices, teacher_probs, include_tail: bool = True):
    """
    Memory-efficient exact Top-K Forward-KL in FP32 without materializing a full dense teacher tensor.

    Parameters
    ----------
    student_logits:
        Tensor `[..., V]` of student logits.
    teacher_indices:
        Integer tensor `[..., K]` of teacher top-K token indices.
    teacher_probs:
        Non-negative tensor `[..., K]` of teacher probabilities on `teacher_indices`.
    include_tail:
        If True (default), computes the exact `(K+1)`-outcome full-vocab Forward-KL including the
        residual tail mass `p_rest = 1 - sum_k p_k` in log-space via `logsumexp` over non-Top-K
        student logits (`KL >= 0`, exact gradient of the `(K+1)`-outcome aggregated distribution
        without tail-probability clamping; requires `0 < sum(teacher_probs) <= 1`).
        If False, normalizes `teacher_probs` by its per-token sum over the Top-K support before
        computing Forward-KL (`>= 0`).
    """
    torch = _require_torch()

    p_t = teacher_probs.float()
    if not torch.isfinite(p_t).all() or (p_t < 0.0).any():
        raise ValueError("teacher_probs must be finite and non-negative")
    p_sum = p_t.sum(dim=-1)
    if (p_sum <= 0.0).any():
        raise ValueError("teacher_probs must have strictly positive per-token probability mass")

    logits_f = student_logits.float()
    idx = teacher_indices.long()
    log_z = torch.logsumexp(logits_f, dim=-1, keepdim=True)
    gathered = torch.gather(logits_f, -1, idx) - log_z

    if include_tail:
        if (p_sum > 1.0 + 1e-4).any():
            raise ValueError("teacher_probs per-token sum exceeds 1.0 when include_tail=True")
        p_t_clamped = p_t / p_sum.clamp_min(1.0).unsqueeze(-1)
        pt_safe = p_t_clamped.clamp_min(1e-12)
        kl_top = torch.where(
            p_t_clamped > 0.0,
            p_t_clamped * (torch.log(pt_safe) - gathered),
            torch.zeros_like(p_t_clamped),
        ).sum(dim=-1)
        pt_rest = (1.0 - p_t_clamped.sum(dim=-1)).clamp_min(0.0)
        # Compute log P_S(rest) directly in log-space to avoid float32 cancellation & clamp gradient death.
        non_topk_logits = logits_f.scatter(-1, idx, float("-inf"))
        log_ps_rest_raw = torch.logsumexp(non_topk_logits, dim=-1) - log_z.squeeze(-1)
        if ((pt_rest > 1e-6) & (~torch.isfinite(log_ps_rest_raw))).any():
            raise ValueError(
                "Non-zero residual teacher tail mass (1 - sum(teacher_probs) > 0) requires at least one "
                "vocabulary token outside teacher_indices"
            )
        has_tail = (pt_rest > 0.0) & torch.isfinite(log_ps_rest_raw)
        log_ps_rest_safe = torch.where(has_tail, log_ps_rest_raw, torch.zeros_like(log_ps_rest_raw))
        pt_rest_safe = pt_rest.clamp_min(1e-12)
        kl_rest = torch.where(
            has_tail,
            pt_rest * (torch.log(pt_rest_safe) - log_ps_rest_safe),
            torch.zeros_like(pt_rest),
        )
        return (kl_top + kl_rest).mean()

    p_norm = p_t / p_sum.unsqueeze(-1)
    pn_safe = p_norm.clamp_min(1e-12)
    kl = torch.where(
        p_norm > 0.0,
        p_norm * (torch.log(pn_safe) - gathered),
        torch.zeros_like(p_norm),
    ).sum(dim=-1)
    return kl.mean()


def compute_ear_and_top1(student_logits, teacher_indices, teacher_probs):
    """
    Compute the Top-K + aggregated-tail Expected Acceptance Rate upper bound
    (`sum_{k in Top-K} min(P_T(k), P_S(k)) + min(P_T_tail, P_S_tail)`) and Top-1
    teacher-agreement rate in `[0, 1]`.

    Note: Because non-Top-K probabilities are collapsed into a single residual tail bucket,
    the returned EAR is an upper bound on exact full-vocabulary `sum_v min(P_T(v), P_S(v))`
    whenever `K < V` (and equals exact full-vocabulary EAR when full-vocab `K = V` is passed).
    """
    torch = _require_torch()
    with torch.no_grad():
        p_t = teacher_probs.float()
        if not torch.isfinite(p_t).all() or (p_t < 0.0).any():
            raise ValueError("teacher_probs must be finite and non-negative")
        p_sum = p_t.sum(dim=-1)
        if (p_sum <= 0.0).any() or (p_sum > 1.0 + 1e-4).any():
            raise ValueError("teacher_probs per-token sum must lie in (0, 1]")
        p_t = p_t / p_sum.clamp_min(1.0).unsqueeze(-1)

        logits_f = student_logits.float()
        idx = teacher_indices.long()
        log_z = torch.logsumexp(logits_f, dim=-1, keepdim=True)
        ps_top = torch.exp(torch.gather(logits_f, -1, idx) - log_z)

        pt_rest = (1.0 - p_t.sum(dim=-1)).clamp_min(0.0)
        ps_rest = (1.0 - ps_top.sum(dim=-1).clamp_max(1.0)).clamp_min(0.0)
        ear = (torch.minimum(p_t, ps_top).sum(dim=-1) + torch.minimum(pt_rest, ps_rest)).mean()
        teacher_top1 = torch.gather(idx, -1, torch.argmax(p_t, dim=-1, keepdim=True)).squeeze(-1)
        top1 = (torch.argmax(logits_f, dim=-1) == teacher_top1).float().mean()
        return float(ear.item()), float(top1.item())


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
        Trainable FP32 `scale_gain` parameters (initialized to 1.0) from `FrozenXQLinear` layers.
    norm_params:
        Trainable FP32 `norm_gain` parameters (initialized to 1.0) wrapping existing RMSNorm weights.
        Must be `torch.float32` so CUDA `GradScaler.unscale_()` never encounters FP16 gradients;
        cast inside the model's forward pass if lower-precision activations are desired.
    step_loss_fn:
        Callable `(micro_step_idx) -> scalar_kl_tensor` executing one forward pass and returning
        the Forward-KL loss tensor (scaled internally by `1 / grad_accum`).
    config:
        `E2EHealConfig` hyperparameters.
    on_log:
        Optional callback `(step, mean_kl, lr_scale, grad_scale, skipped_steps)`.

    Returns
    -------
    dict with keys `initial_kl`, `final_kl` (pre-update loss of last applied step),
    `skipped_steps`, `steps_applied`, and `steps_completed` (total attempted steps).
    """
    torch = _require_torch()
    cfg = config or E2EHealConfig()

    s_list = [p for p in scale_params if p.requires_grad]
    n_list = [p for p in norm_params if p.requires_grad]
    all_params = s_list + n_list
    if not all_params:
        raise ValueError("No trainable scale_gain or norm_gain parameters supplied")
    for p in all_params:
        if p.dtype != torch.float32:
            raise ValueError(
                f"All trainable healing gain parameters must have dtype torch.float32 (got {p.dtype}); "
                "keep master gains in FP32 and cast inside forward if needed."
            )

    param_groups = []
    if s_list:
        param_groups.append({"params": s_list, "lr": cfg.lr_scale})
    if n_list:
        param_groups.append({"params": n_list, "lr": cfg.lr_norm})
    base_lrs = [g["lr"] for g in param_groups]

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
    applied = 0
    micro_idx = 0

    for step in range(1, cfg.steps + 1):
        mult = lr_mult(step)
        for group, base_lr in zip(opt.param_groups, base_lrs):
            group["lr"] = base_lr * mult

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

        if cfg.prox_lambda > 0.0:
            # Exact OOD-regularized Proximal L2 Anchor toward identity gain=1.0 (0 extra autograd memory!)
            prox_coeff = 2.0 * float(cfg.prox_lambda) / float(max(1, len(all_params)))
            with torch.no_grad():
                for p in all_params:
                    if p.grad is not None:
                        p.grad.add_(p.data - 1.0, alpha=prox_coeff)

        torch.nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm)
        scaler.step(opt)
        scaler.update()

        with torch.no_grad():
            for p in all_params:
                p.clamp_(cfg.min_gain, cfg.max_gain)

        if initial_kl is None:
            initial_kl = acc_kl
        last_kl = acc_kl
        applied += 1

        if on_log is not None and (step == 1 or step % cfg.log_interval == 0 or step == cfg.steps):
            cur_lr = opt.param_groups[0]["lr"]
            cur_scale = float(scaler.get_scale()) if use_cuda else 1.0
            on_log(step, acc_kl, cur_lr, cur_scale, skipped)

    return {
        "initial_kl": float(initial_kl) if initial_kl is not None else float("nan"),
        "final_kl": float(last_kl),
        "skipped_steps": int(skipped),
        "steps_applied": int(applied),
        "steps_completed": int(cfg.steps),
    }
