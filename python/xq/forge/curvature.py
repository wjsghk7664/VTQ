# xq/python/xq/forge/curvature.py
"""Curvature Extraction (Input Hessian, LDL Diagonal, & Fused H_diag^{1/2} Preconditioning)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_input_hessian(X: np.ndarray, damp_rel: float = 0.01) -> np.ndarray:
    """Compute damped input Hessian H = (2 / N) * X^T X + lambda * I for X of shape [N, K]."""
    X64 = np.asarray(X, dtype=np.float64)
    n, k = X64.shape
    H = (2.0 / max(1, n)) * (X64.T @ X64)
    mean_diag = float(np.mean(np.diag(H)))
    damp = max(damp_rel * mean_diag, 1e-8)
    H[np.arange(k), np.arange(k)] += damp
    return H


def compute_ldl_curvature(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Cholesky/LDL factors of damped SPD Hessian H = L D L^T.
    Returns (L_unit_lower, D_diag) where D_diag captures true per-coordinate curvature
    after eliminating already-quantized columns!
    """
    H64 = np.asarray(H, dtype=np.float64)
    L_chol = np.linalg.cholesky(H64)
    d_sqrt = np.diag(L_chol).copy()
    D_diag = d_sqrt * d_sqrt
    L_unit = L_chol / d_sqrt[None, :]
    return L_unit.astype(np.float64), D_diag.astype(np.float32)


def compute_fused_preconditioner(
    H_diag: np.ndarray,
    W: np.ndarray,
    alpha: float = 0.5,
    clip_ratio: float = 8.0,
) -> np.ndarray:
    """
    SmoothQuant / FlatQuant-style diagonal column preconditioner `s_j` fusable into
    the preceding RMSNorm / Linear layer at ZERO runtime cost (`W' = W * s`, `X' = X / s`).
    Clips extreme dynamic range (`clip_ratio`) to prevent amplifying heavy-tail outliers!
    """
    hd = np.maximum(np.asarray(H_diag, dtype=np.float64), 1e-12)
    w_rms = np.sqrt(np.mean(np.asarray(W, dtype=np.float64) ** 2, axis=0) + 1e-12)
    s = (hd ** (0.5 * alpha)) / (w_rms ** (1.0 - alpha))
    med = float(np.median(s))
    s = np.clip(s / (med + 1e-30), 1.0 / clip_ratio, clip_ratio)
    return s.astype(np.float32)
