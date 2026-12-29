# xq/python/xq/forge/bcd.py
"""
XQ-Forge v4.0 Exact Full-Hessian Block-Coordinate-Descent (BCD) Refinement (+0 B wire cost).

Given an initial quantized matrix `Q_cur` [M, K] (from Pass 1 Reverse-Cholesky LDLQ-Viterbi),
exact Block-Coordinate-Descent updates one column block `b = [c0:c1]` at a time by holding all
other columns `-b` fixed and solving the exact conditional quadratic objective:
    W_target_b = W_ref_b + (W_ref_{-b} - Q_cur_{-b}) @ H_{-b, b} @ H_{b, b}^{-1}
               = W_ref_b + ((W_ref - Q_cur) @ H[:, b] - (W_ref_b - Q_cur_b) @ H_{b, b}) @ H_{b, b}^{-1}
Because each block update is accepted per-row ONLY when the exact block quadratic objective
    (W_target_b - Q_new_b)^T H_{b, b} (W_target_b - Q_new_b)
strictly improves over `Q_cur_b`, every BCD sweep is mathematically guaranteed to be
monotonically non-increasing in exact full-matrix Hessian error `||(W_ref - Q) H^{1/2}||_F^2`!
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def compute_bcd_block_target(
    W_ref: np.ndarray,
    Q_cur: np.ndarray,
    H: np.ndarray,
    c0: int,
    c1: int,
    H_bb_inv: Optional[np.ndarray] = None,
    residual_H_col: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact conditional BCD target `W_target_b` [M, bs] for column block `[c0:c1]`.

    Parameters
    ----------
    W_ref:
        Reference weight matrix `[M, K]`.
    Q_cur:
        Current quantized matrix `[M, K]`.
    H:
        SPD input Hessian `[K, K]` (already regularized/damped).
    c0, c1:
        Half-open column range `[c0, c1)`.
    H_bb_inv:
        Optional precomputed inverse of `H[c0:c1, c0:c1]`.
    residual_H_col:
        Optional precomputed `(W_ref - Q_cur) @ H[:, c0:c1]` (`[M, bs]`) for O(M*bs*K) incremental sweeps.

    Returns
    -------
    (W_target_b [M, bs], H_bb [bs, bs])
    """
    Wr = np.asarray(W_ref, dtype=np.float64)
    Qc = np.asarray(Q_cur, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    H_bb = H64[c0:c1, c0:c1]
    if H_bb_inv is None:
        H_bb_inv = np.linalg.inv(H_bb)
    R_b = Wr[:, c0:c1] - Qc[:, c0:c1]
    if residual_H_col is None:
        RH_b = (Wr - Qc) @ H64[:, c0:c1]
    else:
        RH_b = np.asarray(residual_H_col, dtype=np.float64)
    off_term = RH_b - R_b @ H_bb
    W_target_b = Wr[:, c0:c1] + off_term @ H_bb_inv
    return W_target_b, H_bb


def block_quad_error_per_row(
    W_target_b: np.ndarray,
    Q_b: np.ndarray,
    H_bb: np.ndarray,
) -> np.ndarray:
    """Exact per-row quadratic error `diag((W_target_b - Q_b) @ H_bb @ (W_target_b - Q_b)^T)` `[M]`."""
    E = np.asarray(W_target_b, dtype=np.float64) - np.asarray(Q_b, dtype=np.float64)
    return np.sum((E @ np.asarray(H_bb, dtype=np.float64)) * E, axis=1)


def bcd_refine_blocks(
    W_ref: np.ndarray,
    Q_init: np.ndarray,
    H: np.ndarray,
    quant_block_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    block_size: int = 128,
    n_sweeps: int = 1,
    damp_rel: float = 0.01,
    monotonic: bool = True,
    block_rows: int = 1,
) -> Tuple[np.ndarray, float, float]:
    """
    Run `n_sweeps` passes of exact incremental Block-Coordinate-Descent over `K // block_size` blocks.

    Maintains `RH = (W_ref - Q_cur) @ H` incrementally in O(M * bs * K) per block (identical cost to
    one matrix-block multiply, ZERO O(K^3) re-factorization!).

    Parameters
    ----------
    quant_block_fn:
        Callable `(W_target_b [M, bs], H_bb [bs, bs], block_idx) -> Q_new_b [M, bs]`.
    monotonic:
        If True (default), accepts `Q_new_b` on each `[block_rows, block_size]` tile ONLY when its
        exact conditional quadratic loss strictly decreases (guarantees `loss_after <= loss_before`!).
    block_rows:
        Atomic row-group granularity for monotonic acceptance (`1` for `VXQ`/`ATXQ` `Blk128F16`,
        `16` for `TXQ` `[16x16]` circular-trellis tiles so 16-row tile validity is always preserved!).

    Returns
    -------
    (Q_refined [M, K] float32, h_loss_before, h_loss_after)
    """
    Wr = np.asarray(W_ref, dtype=np.float64)
    Qc = np.asarray(Q_init, dtype=np.float64).copy()
    H64 = np.asarray(H, dtype=np.float64).copy()
    M, K = Wr.shape
    if Qc.shape != (M, K) or H64.shape != (K, K):
        raise ValueError(f"Shape mismatch: W_ref={Wr.shape}, Q_init={Qc.shape}, H={H64.shape}")
    if block_size <= 0 or (K % block_size) != 0:
        raise ValueError(f"K={K} must be a positive multiple of block_size={block_size}")
    if block_rows <= 0 or (M % block_rows) != 0:
        raise ValueError(f"M={M} must be a positive multiple of block_rows={block_rows}")

    mean_d = float(np.mean(np.diag(H64)))
    if damp_rel > 0.0:
        H64[np.arange(K), np.arange(K)] += max(float(damp_rel) * mean_d, 1e-8)

    nb = K // block_size
    H_bb_invs = [np.linalg.inv(H64[b * block_size : (b + 1) * block_size, b * block_size : (b + 1) * block_size]) for b in range(nb)]

    RH = (Wr - Qc) @ H64  # [M, K]
    loss_before = float(np.sum((Wr - Qc) * RH))

    for _ in range(int(n_sweeps)):
        for b in range(nb):
            c0 = b * block_size
            c1 = c0 + block_size
            H_bb = H64[c0:c1, c0:c1]
            W_tgt, _ = compute_bcd_block_target(
                Wr, Qc, H64, c0, c1, H_bb_inv=H_bb_invs[b], residual_H_col=RH[:, c0:c1]
            )
            Q_old = Qc[:, c0:c1]
            Q_cand = np.asarray(quant_block_fn(W_tgt.astype(np.float32), H_bb, b), dtype=np.float64)
            if monotonic:
                err_old = block_quad_error_per_row(W_tgt, Q_old, H_bb)
                err_new = block_quad_error_per_row(W_tgt, Q_cand, H_bb)
                if block_rows == 1:
                    imp = err_new < err_old
                else:
                    tile_old = err_old.reshape(M // block_rows, block_rows).sum(axis=1)
                    tile_new = err_new.reshape(M // block_rows, block_rows).sum(axis=1)
                    imp = np.repeat(tile_new < tile_old, block_rows)
                if not np.any(imp):
                    continue
                Q_new = np.where(imp[:, None], Q_cand, Q_old)
            else:
                Q_new = Q_cand

            dQ = Q_new - Q_old  # [M, bs]
            Qc[:, c0:c1] = Q_new
            # Incremental update: R_new = R_old - dQ  =>  RH_new = RH_old - dQ @ H[c0:c1, :]
            RH -= dQ @ H64[c0:c1, :]

    loss_after = float(np.sum((Wr - Qc) * RH))
    return Qc.astype(np.float32), loss_before, loss_after
