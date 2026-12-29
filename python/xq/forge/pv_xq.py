# xq/python/xq/forge/pv_xq.py
"""
PV-XQ v4.0: Exact 2nd-Order Gauss-Newton Trust-Region Discrete Re-Viterbi Refinement (+0 B wire cost).

Eliminates first-order gradient overstepping in discrete trellis re-encoding (for BOTH VXQ blk128
and TXQ 16x16 tiles) using a Kronecker-factored empirical Gauss-Newton diagonal curvature model:
  1. Collect exact gradient `g_W = dL/dW` [M, K] (for per-token mean loss `L = (1/N_tok) sum_t l_t`)
     together with empirical Gauss-Newton diagonal curvature
     `H_ij = E[u_i^2] * E[x_j^2] = (sum_t g_{y,t,i}^2) * (sum_t x_{t,j}^2)` during the same E2E
     Forward-KL backward pass, where `u_t = dl_t/dy_t` and `g_{y,t} = u_t / N_tok = dL/dy_t`.
  2. Compute the damped natural-Newton continuous target:
         W_target = W_cur - eta * g_W / (H + damp_rel * mean(H))
     with per-row relative step clamping (`max_rel_step * rms(W_cur_row)`).
  3. Re-encode discrete trellis codes (VXQ 128-col blocks or TXQ 16x16 tiles) toward `W_target`,
     producing discrete candidate update `dW = W_cand - W_cur`.
  4. Accept ONLY blocks/tiles passing the exact 2nd-order quadratic trust-region gate:
         <g_W_b, dW_b> + (gamma / 2) * sum_{(i,j) in b} H_ij * dW_ij^2 < 0
     with conservative trust multiplier `gamma >= 1.0` (default `1.5`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class TrustRegionConfig:
    eta: float = 0.25
    damp_rel: float = 0.15
    gamma: float = 1.50
    max_rel_step: float = 0.35


def gauss_newton_diag_curvature(
    grad_out_sq_mean: np.ndarray,
    act_in_sq_mean: np.ndarray,
) -> np.ndarray:
    """
    Outer-product Gauss-Newton diagonal curvature for a per-token mean loss `L = (1/N_tok) sum_t l_t`:
        `H[M, K] = E[u_i^2][:, None] * E[x_j^2][None, :] = (sum_t g_{y,t,i}^2) * (sum_t x_{t,j}^2)`,
    where `u_t = dl_t / dy_t` is the per-token output gradient and `g_{y,t} = u_t / N_tok = dL / dy_t`
    is the mean-loss backward gradient (so `N_tok` cancels identically, matching `g_W = (1/N_tok) sum_t u_t x_t^T`).
    Pass `grad_out_sq_mean = E[u^2]` (`[M]`) and `act_in_sq_mean = E[x^2]` (`[K]`) — or equivalently
    `sum_t g_{y,t}^2` and `sum_t x_t^2`. Both inputs are 1D non-negative arrays.
    """
    gy2 = np.asarray(grad_out_sq_mean, dtype=np.float64).reshape(-1)
    x2 = np.asarray(act_in_sq_mean, dtype=np.float64).reshape(-1)
    if gy2.size == 0 or x2.size == 0:
        raise ValueError("grad_out_sq_mean and act_in_sq_mean must be non-empty")
    if not (np.all(np.isfinite(gy2)) and np.all(np.isfinite(x2))):
        raise ValueError("Curvature statistics must be finite")
    gy2 = np.maximum(gy2, 0.0)
    x2 = np.maximum(x2, 0.0)
    return (gy2[:, None] * x2[None, :]).astype(np.float64)


def compute_natural_newton_target(
    W_cur: np.ndarray,
    g_W: np.ndarray,
    H_diag: np.ndarray,
    config: TrustRegionConfig = TrustRegionConfig(),
) -> np.ndarray:
    """
    Compute damped natural-Newton continuous weight target `W_target` [M, K] with per-row RMS step cap.
    """
    Wc = np.asarray(W_cur, dtype=np.float64)
    g = np.asarray(g_W, dtype=np.float64)
    H = np.asarray(H_diag, dtype=np.float64)
    if Wc.shape != g.shape or Wc.shape != H.shape or Wc.ndim != 2:
        raise ValueError(f"Expected matching 2D shapes, got W={Wc.shape}, g={g.shape}, H={H.shape}")
    if not (np.all(np.isfinite(Wc)) and np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
        raise ValueError("W_cur, g_W, and H_diag must be finite")

    H_pos = np.maximum(H, 0.0)
    h_mean = max(float(np.mean(H_pos)), 1e-18)
    lam = max(float(config.damp_rel) * h_mean, 1e-18)
    step = -float(config.eta) * g / (H_pos + lam)

    if config.max_rel_step > 0.0:
        row_rms = np.sqrt(np.mean(Wc * Wc, axis=1, keepdims=True))
        cap = np.maximum(float(config.max_rel_step) * row_rms, 1e-6)
        step = np.clip(step, -cap, cap)

    return (Wc + step).astype(np.float32)


def trust_region_gate_blocks(
    g_W: np.ndarray,
    H_diag: np.ndarray,
    dW: np.ndarray,
    block_rows: int,
    block_cols: int,
    gamma: float = 1.50,
    max_total_pred_drop: Optional[float] = None,
    max_accept_frac: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate the exact 2nd-order Gauss-Newton trust-region condition on every `[block_rows, block_cols]` block:
        quad_delta(b) = <g_W_b, dW_b> + 0.5 * gamma * sum(H_b * dW_b^2)
    Accepts block `b` iff `quad_delta(b) < 0.0` (strictly predicted loss decrease under 2nd-order model!).

    Important curvature note (verified on 36-layer Qwen3-8B):
      Near a healed minimum (`calib KL << 0.1`), empirical per-token gradient-squared `E[u^2]` can collapse
      10-100x below True Fisher `F_out = E[(dl_mc/dy)^2]`, causing simultaneous multi-layer overshoot.
      Pass True Teacher Fisher `F_out` to `gauss_newton_diag_curvature` and/or enforce a global budget
      via `max_total_pred_drop` (e.g. `<= 0.10 * current_loss`) and `max_accept_frac` (e.g. `<= 0.02`).

    Use `(block_rows=1, block_cols=128)` for `VXQ` / `ATXQ` (`Blk128F16`) and
    `(block_rows=16, block_cols=16)` for `TXQ` (`16x16` tiles).

    Returns
    -------
    (accept_mask [M // block_rows, K // block_cols] bool,
     quad_delta  [M // block_rows, K // block_cols] float64,
     total_accepted_predicted_delta float)
    """
    g = np.asarray(g_W, dtype=np.float64)
    H = np.maximum(np.asarray(H_diag, dtype=np.float64), 0.0)
    dw = np.asarray(dW, dtype=np.float64)
    if g.shape != H.shape or g.shape != dw.shape or g.ndim != 2:
        raise ValueError(f"Expected matching 2D shapes, got g={g.shape}, H={H.shape}, dW={dw.shape}")
    M, K = g.shape
    if block_rows <= 0 or block_cols <= 0 or (M % block_rows) != 0 or (K % block_cols) != 0:
        raise ValueError(f"Matrix ({M}, {K}) not divisible by block ({block_rows}, {block_cols})")

    rm = M // block_rows
    ck = K // block_cols
    lin = (g * dw).reshape(rm, block_rows, ck, block_cols).sum(axis=(1, 3))
    quad = (H * (dw * dw)).reshape(rm, block_rows, ck, block_cols).sum(axis=(1, 3))
    q_delta = lin + 0.5 * float(gamma) * quad
    accept = np.isfinite(q_delta) & (q_delta < 0.0)

    if np.any(accept) and (max_accept_frac is not None or max_total_pred_drop is not None):
        flat_q = q_delta.reshape(-1)
        flat_acc = np.zeros_like(flat_q, dtype=bool)
        cand_idx = np.flatnonzero(accept.reshape(-1))
        # Rank candidates from strongest predicted improvement (most negative quad_delta) first.
        order = cand_idx[np.argsort(flat_q[cand_idx], kind="mergesort")]
        if max_accept_frac is not None:
            if max_accept_frac <= 0.0:
                order = order[:0]
            else:
                cap_n = int(np.floor(float(max_accept_frac) * flat_q.size))
                order = order[:cap_n]
        if max_total_pred_drop is not None:
            if max_total_pred_drop <= 0.0:
                order = order[:0]
            else:
                cum_drop = np.cumsum(-flat_q[order])
                keep = cum_drop <= float(max_total_pred_drop)
                order = order[keep]
        flat_acc[order] = True
        accept = flat_acc.reshape(rm, ck)

    tot_pred = float(np.sum(q_delta[accept])) if np.any(accept) else 0.0
    return accept, q_delta, tot_pred
