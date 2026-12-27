# xq/python/xq/forge/gptaq.py
"""
GPTAQ (Asymmetric Cross-Layer Error Compensation) + Block-Cholesky Quantization Solver.
Minimizes || W X_teacher - W_hat X_student ||_F^2 (compensating upstream quantization drift at +0 B!).
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def gptaq_layer_solve(
    W: np.ndarray,
    X_teacher: np.ndarray,
    X_student: np.ndarray,
    quant_block_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    block_size: int = 128,
    damp_rel: float = 0.01,
    asym_alpha: float | None = None,
    actorder: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Rank-Safe Block-Cholesky GPTQ / Asymmetric GPTAQ Error-Compensating Quantizer:
      Given teacher activations X_t [N, K] and student activations X_s [N, K]:
      1. Applies rank-aware adaptive ridge damping when N < 2*K (e.g. wide FFN down-proj)
         to prevent nullspace noise amplification in H_s^{-1}.
      2. Optionally blends asymmetric cross-layer target W_star = W + asym_alpha * (W @ (G - H_raw) @ H_asym^{-1});
         auto-defaults to full asymmetric (1.0) when well-conditioned (N >= 2*K) and damped (0.0) when rank-deficient.
      3. Optionally applies Block-ActOrder (`actorder=True`, descending block Hessian diagonal energy) while writing
         blocks back to natural wire order (+0 B wire cost, zero runtime overhead).
      4. Runs exact Schur-complement block error diffusion across `block_size` columns using H_s^{-1}, passing the
         exact conditional block precision diagonal `diag((H_inv[bb, bb])^{-1})` to `quant_block_fn`.
      Returns (W_quantized, student_output_sqnr_db).
    """
    W64 = np.asarray(W, dtype=np.float64).copy()
    Xt = np.asarray(X_teacher, dtype=np.float64)
    Xs = np.asarray(X_student, dtype=np.float64)
    M, K = W64.shape
    N = max(1, Xs.shape[0])

    # Rank-aware adaptive damping: when N < 2*K (e.g., FFN down_proj K=12288, N=8192), H_s is rank-deficient!
    eff_damp_rel = max(damp_rel, 0.08) if N < 2 * K else damp_rel
    Hs_raw = (2.0 / N) * (Xs.T @ Xs)
    mean_diag = float(np.mean(np.diag(Hs_raw)))
    damp = max(eff_damp_rel * mean_diag, 1e-8)
    Hs = Hs_raw.copy()
    Hs[np.arange(K), np.arange(K)] += damp

    if asym_alpha is None:
        asym_alpha = 1.0 if N >= 2 * K else 0.0

    if asym_alpha > 0.0 and not np.array_equal(Xt, Xs):
        dG = (2.0 / N) * ((Xt - Xs).T @ Xs)
        H_asym = Hs_raw.copy()
        H_asym[np.arange(K), np.arange(K)] += max(max(eff_damp_rel, 0.05) * mean_diag, 1e-8)
        dW = np.linalg.solve(H_asym, (W64 @ dG).T).T
        W_star = W64 + asym_alpha * dW
    else:
        W_star = W64.copy()

    # Optional Block-ActOrder permutation (preserves fixed wire block alignment when K % block_size == 0)
    use_actorder = bool(actorder and block_size > 0 and (K % block_size) == 0 and (K // block_size) > 1)
    if use_actorder:
        nb = K // block_size
        blk_imp = np.diag(Hs).reshape(nb, block_size).mean(axis=1)
        blk_order = np.argsort(-blk_imp, kind="stable")
        col_perm = (blk_order[:, None] * block_size + np.arange(block_size)[None, :]).reshape(-1)
        inv_perm = np.empty_like(col_perm)
        inv_perm[col_perm] = np.arange(K)
        Hs_ord = Hs[np.ix_(col_perm, col_perm)]
        W_cur = W_star[:, col_perm].copy()
    else:
        Hs_ord = Hs
        W_cur = W_star

    # Exact SPD inverse via Cholesky solve (no unused factors, fail-closed SPD!)
    L = np.linalg.cholesky(Hs_ord)
    L_inv = np.linalg.solve(L, np.eye(K, dtype=np.float64))
    H_inv = L_inv.T @ L_inv

    W_q_ord = np.zeros_like(W_cur)
    for c0 in range(0, K, block_size):
        c1 = min(c0 + block_size, K)
        blk_w = W_cur[:, c0:c1].astype(np.float32)
        H_bb = H_inv[c0:c1, c0:c1]
        P_bb = np.linalg.inv(H_bb)
        blk_curv = np.maximum(np.diag(P_bb), 1e-12).astype(np.float32)
        blk_q = np.asarray(quant_block_fn(blk_w, blk_curv), dtype=np.float64)
        W_q_ord[:, c0:c1] = blk_q

        # Exact Schur-complement block error diffusion & trailing inverse Hessian update:
        if c1 < K:
            err_blk = blk_w.astype(np.float64) - blk_q  # [M, bs]
            H_br = H_inv[c0:c1, c1:]
            delta_rem = P_bb @ H_br
            W_cur[:, c1:] -= err_blk @ delta_rem
            H_inv[c1:, c1:] -= H_br.T @ delta_rem

    W_q = W_q_ord[:, inv_perm] if use_actorder else W_q_ord
    Y_t = Xt @ W64.T
    Y_s = Xs @ W_q.T
    sqnr = 10.0 * float(np.log10(np.sum(Y_t ** 2) / (np.sum((Y_t - Y_s) ** 2) + 1e-30)))
    return W_q.astype(np.float32), sqnr


def gptaq_compensate_blocks(
    W: np.ndarray,
    X_teacher: np.ndarray,
    X_student: np.ndarray,
    damp_rel: float = 0.01,
) -> np.ndarray:
    """Closed-form asymmetric weight target W_star = W @ (X_t^T X_s) @ (X_s^T X_s + damp I)^{-1}."""
    W64 = np.asarray(W, dtype=np.float64)
    Xt = np.asarray(X_teacher, dtype=np.float64)
    Xs = np.asarray(X_student, dtype=np.float64)
    N, K = Xs.shape
    Hs = (2.0 / max(1, N)) * (Xs.T @ Xs)
    damp = max(damp_rel * float(np.mean(np.diag(Hs))), 1e-8)
    Hs[np.arange(K), np.arange(K)] += damp
    G = (2.0 / max(1, N)) * (Xt.T @ Xs)
    return np.linalg.solve(Hs, (W64 @ G).T).T.astype(np.float32)
