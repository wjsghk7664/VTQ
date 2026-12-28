# xq/python/xq/forge/healing.py
"""
+0 B Post-Quantization Row-Scale Healing (Analytical MSE & Forward-KL Logit Distillation).
Optimizes ONLY the existing per-row FP32 scales `alpha[M]` already stored in XQ containers -> ZERO extra bytes!
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def heal_row_scales_mse(
    W_ref: np.ndarray,
    W_q: np.ndarray,
    X_calib: np.ndarray,
    min_gain: float = 0.85,
    max_gain: float = 1.15,
    ridge_rel: float = 1e-4,
) -> Tuple[np.ndarray, float, float]:
    """
    Ridge-regularized closed-form +0 B per-row scale healing minimizing
      || X (W_ref - diag(g) W_q)^T ||_F^2 + ridge * || g - 1 ||_2^2.
    Returns (gain_vec[M], sqnr_before_db, sqnr_after_db).
    """
    Wr = np.asarray(W_ref, dtype=np.float64)
    Wq = np.asarray(W_q, dtype=np.float64)
    X = np.asarray(X_calib, dtype=np.float64)

    Y_ref = X @ Wr.T  # [N, M]
    Y_q = X @ Wq.T    # [N, M]

    sig = float(np.sum(Y_ref ** 2))
    sq_before = 10.0 * float(np.log10(sig / (float(np.sum((Y_ref - Y_q) ** 2)) + 1e-30)))

    num = np.sum(Y_ref * Y_q, axis=0)
    den = np.sum(Y_q * Y_q, axis=0)
    lam = ridge_rel * (float(np.mean(den)) + 1e-30)
    gain = np.clip((num + lam) / (den + lam + 1e-30), min_gain, max_gain)

    Y_healed = Y_q * gain[None, :]
    sq_after = 10.0 * float(np.log10(sig / (float(np.sum((Y_ref - Y_healed) ** 2)) + 1e-30)))
    return gain.astype(np.float32), sq_before, sq_after


def _softmax(z: np.ndarray) -> np.ndarray:
    zm = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(zm)
    return e / np.sum(e, axis=-1, keepdims=True)


def heal_row_scales_kl_logits(
    logits_teacher: np.ndarray,
    logits_student_base: np.ndarray,
    steps: int = 80,
    lr: float = 0.05,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, float, float]:
    """
    Pure-NumPy +0 B Forward-KL(P_teacher || P_student) row-scale healing on output logits [N, V].
    Optimizes per-row gain `g[V]` (applied to LM-head / final projection row scales at +0 B!).
    Returns (gain_vec[V], kl_before, kl_after).
    """
    zt = np.asarray(logits_teacher, dtype=np.float64) / temperature
    zs = np.asarray(logits_student_base, dtype=np.float64) / temperature
    pt = _softmax(zt)
    log_pt = np.log(np.maximum(pt, 1e-30))

    def kl_val(g: np.ndarray) -> Tuple[float, np.ndarray]:
        ps = _softmax(zs * g[None, :])
        kl = float(np.mean(np.sum(pt * (log_pt - np.log(np.maximum(ps, 1e-30))), axis=-1)))
        # Exact gradient dKL/dg_j = mean_n( (ps_nj - pt_nj) * zs_nj ):
        grad = np.mean((ps - pt) * zs, axis=0)
        return kl, grad

    g = np.ones(zs.shape[1], dtype=np.float64)
    kl0, _ = kl_val(g)
    # Adam optimizer in 10 lines of pure NumPy:
    m = np.zeros_like(g)
    v = np.zeros_like(g)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        _, grad = kl_val(g)
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * (grad * grad)
        m_hat = m / (1.0 - b1 ** step)
        v_hat = v / (1.0 - b2 ** step)
        g = np.clip(g - lr * m_hat / (np.sqrt(v_hat) + eps), 0.5, 1.5)
    kl1, _ = kl_val(g)
    return g.astype(np.float32), kl0, kl1


def heal_block_scales_joint_hessian(
    Q_int_rot: np.ndarray,
    W_ref_rot: np.ndarray,
    H_rot: np.ndarray,
    d0: np.ndarray,
    G_rot: np.ndarray | None = None,
    block_size: int = 128,
    min_gain: float = 0.50,
    max_gain: float = 1.50,
    ridge_rel: float = 1e-4,
    round_fp16: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    +0 B Joint All-Block-Scale Exact Hessian / Asymmetric Cross-Layer Re-Solve (`XQ-Forge v2`):
      Given fixed integer-level codes `Q_int_rot` [M, K] (in rotated block space), reference weights
      `W_ref_rot` [M, K], rotated student Hessian `H_rot` [K, K] (and optional blended teacher-student
      cross-Gram `G_rot` [K, K]), and initial per-block scales `d0` [M, nb], solves the exact batched
      `nb x nb` SPD system per row to jointly optimize ALL `nb = K // block_size` FP16 block scales:
        min_{d_m}  d_m^T G_m d_m - 2 r_m^T d_m + lam * || d_m - d0_m ||_2^2
      Returns (Q_healed_rot [M, K], d_new [M, nb]). Zero extra wire bytes, zero runtime decode cost!
    """
    Qi = np.asarray(Q_int_rot, dtype=np.float64)
    Wr = np.asarray(W_ref_rot, dtype=np.float64)
    H = np.asarray(H_rot, dtype=np.float64)
    G_tgt = np.asarray(G_rot, dtype=np.float64) if G_rot is not None else H
    d_init = np.asarray(d0, dtype=np.float64)
    M, K = Qi.shape
    nb = K // block_size
    Qi_blk = Qi.reshape(M, nb, block_size)
    WG = (Wr @ G_tgt).reshape(M, nb, block_size)
    rhs = np.sum(Qi_blk * WG, axis=2)  # [M, nb]

    G_sys = np.empty((M, nb, nb), dtype=np.float64)
    for b in range(nb):
        c0 = b * block_size
        c1 = c0 + block_size
        Vb = (Qi_blk[:, b, :] @ H[c0:c1, :]).reshape(M, nb, block_size)
        G_sys[:, :, b] = np.sum(Vb * Qi_blk, axis=2)

    G_sys = 0.5 * (G_sys + np.swapaxes(G_sys, 1, 2))
    diag_mean = np.maximum(np.mean(np.diagonal(G_sys, axis1=1, axis2=2), axis=1, keepdims=True), 1e-10)
    lam = ridge_rel * diag_mean  # [M, 1]
    idx = np.arange(nb)
    G_sys[:, idx, idx] += lam
    rhs = rhs + lam * d_init

    d_new = np.linalg.solve(G_sys, rhs[:, :, None])[:, :, 0]
    lo = d_init * min_gain
    hi = d_init * max_gain
    d_new = np.where(d_init > 0.0, np.clip(d_new, lo, hi), 0.0)
    if round_fp16:
        d_new = np.clip(d_new, -65504.0, 65504.0).astype(np.float16).astype(np.float32)
    else:
        d_new = d_new.astype(np.float32)
    Q_healed = (Qi_blk.astype(np.float32) * d_new[:, :, None]).reshape(M, K)
    return Q_healed, d_new


def heal_row_scales_hessian(
    Q_int_rot: np.ndarray,
    W_ref_rot: np.ndarray,
    H_rot: np.ndarray,
    rs_init: np.ndarray,
    G_rot: np.ndarray | None = None,
    min_gain: float = 0.50,
    max_gain: float = 1.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    +0 B Exact Closed-Form Hessian-Weighted Per-Row Scale Re-Solve (`XQ-Forge v2.2` for TXQ & RowF32):
      Minimizes sum_m (rs_m^2 * q_m^T H_rot q_m - 2 * rs_m * q_m^T G_rot^T w_m) over existing per-row FP32 scales:
        rs_new[m] = <q_m, (W_ref_rot @ G_tgt)[m]> / (q_m^T H_rot q_m)
      Returns (Q_healed_rot [M, K], rs_new [M]). Zero extra wire bytes, zero runtime cost!
    """
    Qi = np.asarray(Q_int_rot, dtype=np.float64)
    Wr = np.asarray(W_ref_rot, dtype=np.float64)
    if Qi.ndim != 2 or Wr.ndim != 2 or Qi.shape != Wr.shape:
        raise ValueError(f"Q_int_rot and W_ref_rot must be 2D with matching shape, got {Qi.shape} and {Wr.shape}")
    M, K = Qi.shape
    H = np.asarray(H_rot, dtype=np.float64)
    G_tgt = np.asarray(G_rot, dtype=np.float64) if G_rot is not None else H
    if H.shape != (K, K) or G_tgt.shape != (K, K):
        raise ValueError(f"H_rot and G_rot must have shape ({K}, {K}), got {H.shape} and {G_tgt.shape}")
    rs0 = np.asarray(rs_init, dtype=np.float64)
    if rs0.shape == (M, 1):
        rs0 = rs0.reshape(M)
    elif rs0.shape != (M,):
        raise ValueError(f"rs_init must have shape ({M},) or ({M}, 1), got {rs0.shape}")

    WG = Wr @ G_tgt
    QH = Qi @ H
    num = np.sum(Qi * WG, axis=1)
    den = np.maximum(np.sum(Qi * QH, axis=1), 1e-18)
    rs_new = num / den
    lo = rs0 * min_gain
    hi = rs0 * max_gain
    rs_new = np.where(rs0 > 1e-12, np.clip(rs_new, lo, hi), 0.0).astype(np.float32)
    Q_healed = (Qi.astype(np.float32) * rs_new[:, None])
    return Q_healed, rs_new
