# xq/python/xq/forge/transforms.py
"""
XQ-Forge v4.0 Zero-Cost Equivariant Pre-Quantization Transforms (+0 B wire cost, 0 runtime overhead).

All transforms preserve exact FP32 forward-pass equivalence without absorbing RMSNorm weights
into projections (avoiding residual-stream outlier smearing across 128-col rotated blocks):
  - SwiGLU `ffn_up <-> ffn_down` equivariant diagonal scaling:
        (silu(W_g x) * ((W_u / s) x)) @ (W_d * s) == (silu(W_g x) * (W_u x)) @ W_d
  - Optional serpentine (zigzag) channel balancing for paired `ffn_gate/ffn_up/ffn_down` tensors.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_swiglu_equivariant_scale(
    x_down_rms: np.ndarray,
    alpha: float = 0.35,
    threshold: float = 8.0,
    max_scale: float = 3.5,
) -> np.ndarray:
    """
    Compute exact SwiGLU `ffn_up <-> ffn_down` outlier-only equivariant diagonal scale `s[I] >= 1.0`.

    Only channels whose activation RMS exceeds `threshold * median(x_down_rms)` are scaled:
        s_j = clamp((rms_j / (threshold * med))^alpha, 1.0, max_scale)
    Leaving normal channels strictly untouched (`s_j = 1.0`) avoids inflating row-scale variance
    in `ffn_up` while compressing massive intermediate-neuron condition numbers in `ffn_down`.

    Empirical guidance (Qwen3-8B real-silicon ablations):
      Recommended for block-unscaled / FP4 formats (`BXQ-NVFP4`, `BXQ-MXFP4`, `TXQ`) where
      `+0.16..+0.35 dB` FFN-output SQNR gain is observed; for per-block-128 FP16-scaled `VXQ`,
      omitting calibration-only FFN scaling avoids slight OOD-Code channel mismatch.
    """
    rms = np.asarray(x_down_rms, dtype=np.float64).reshape(-1)
    if rms.size == 0:
        raise ValueError("x_down_rms must be non-empty")
    if not np.all(np.isfinite(rms)):
        raise ValueError("x_down_rms must contain only finite values")
    if alpha < 0.0 or threshold <= 0.0 or max_scale < 1.0:
        raise ValueError(f"Invalid parameters: alpha={alpha}, threshold={threshold}, max_scale={max_scale}")
    if alpha == 0.0 or max_scale == 1.0:
        return np.ones_like(rms, dtype=np.float32)

    rms_pos = np.maximum(rms, 1e-6)
    med = max(float(np.median(rms_pos)), 1e-6)
    ratio = rms_pos / med
    s = np.where(
        ratio > float(threshold),
        np.clip(np.power(np.maximum(ratio / float(threshold), 1.0), float(alpha)), 1.0, float(max_scale)),
        1.0,
    )
    return s.astype(np.float32)


def apply_swiglu_equivariant_scale(
    W_up: np.ndarray,
    W_down: np.ndarray,
    scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply exact equivariant diagonal scaling `W_up' = W_up / s[:, None]`, `W_down' = W_down * s[None, :]`."""
    Wu = np.asarray(W_up, dtype=np.float32)
    Wd = np.asarray(W_down, dtype=np.float32)
    s = np.asarray(scale, dtype=np.float32).reshape(-1)
    if Wu.ndim != 2 or Wd.ndim != 2:
        raise ValueError(f"W_up and W_down must be 2D, got {Wu.shape} and {Wd.shape}")
    if Wu.shape[0] != s.shape[0] or Wd.shape[1] != s.shape[0]:
        raise ValueError(f"Scale length {s.shape[0]} mismatches W_up {Wu.shape} / W_down {Wd.shape}")
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("scale must be strictly positive and finite")
    return (Wu / s[:, None]).astype(np.float32), (Wd * s[None, :]).astype(np.float32)


def compute_zigzag_channel_permutation(importance: np.ndarray, n_blocks: int) -> np.ndarray:
    """
    Compute deterministic serpentine (zigzag) channel permutation balancing high-importance
    outlier channels evenly across `n_blocks` quantization blocks (+0 B wire cost).
    """
    imp = np.asarray(importance, dtype=np.float64).reshape(-1)
    C = imp.shape[0]
    if n_blocks <= 0 or C == 0 or (C % n_blocks) != 0:
        raise ValueError(f"Channel count {C} must be a positive multiple of n_blocks={n_blocks}")
    order = np.argsort(-imp, kind="stable")
    buckets = [[] for _ in range(n_blocks)]
    for pos, ch in enumerate(order):
        r_i, c_i = divmod(pos, n_blocks)
        b = c_i if (r_i % 2 == 0) else (n_blocks - 1 - c_i)
        buckets[b].append(int(ch))
    return np.array([ch for blk in buckets for ch in blk], dtype=np.int64)
