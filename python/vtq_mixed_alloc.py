#!/usr/bin/env python3
"""VTQ 1.1 Sensitivity-Aware Mixed-Precision Auto-Allocator (`--auto-mixed-bpw`).

Synthesizes per-layer and/or per-expert mixed-precision VTQ recipes (`VTQ_T2..VTQ_T5`
plus `Q8_0`/`BF16`/`F32` protection for norms, biases, routers, embeddings, `lm_head`,
and hyper-connection / control projections) automatically from a `--target-bpw` or
`--target-gb` budget.

Algorithm:
  1. Role Classification & Protection:
     Tensors whose role is critical (norms, biases, routers, embeddings, `lm_head`,
     hyper-connection / wide-residual / SSM / Engram / indexer control weights) or
     whose inner dimension `K` is not divisible by 128 are locked to their protected
     GGUF dtype and excluded from VTQ bit-reduction.
  2. Sensitivity Scoring (Calibration-Aware or Data-Free Hessian-Proxy):
     Each quantizable tensor or MoE expert receives a positive sensitivity weight
     combining:
       - Optional external calibration activation-energy / diagonal-Hessian (`H_diag`)
         or router-popularity (`expert_pop`) scores from `--sensitivity-json`;
       - Data-free weight-geometry Hessian proxy (mean-square energy, heavy-tail
         kurtosis penalty, channel-RMS concentration) when raw weights are provided;
       - Structural role priority (`attn`, `shared_ffn`, `moe_down`, `moe_gate_up`)
         and transformer boundary-layer protection (first/last blocks).
  3. Exact Convex-Hull Lagrangian Rate-Distortion Solver + Tight Knapsack Refinement:
     Models each unit's distortion as `E_i(t) = S_i * N_i * 10^(-SQNR_dB(t) / 10)`
     over its empirical VTQ tier ladder, constructs the lower convex envelope of
     `(bytes, distortion)` per unit, and allocates budget via a max-heap over marginal
     distortion reduction per byte (`-dE / dB`) followed by a tight residual packing
     pass. Guarantees exact budget adherence (`total_bytes <= target_bytes` whenever
     feasible), strict protection of locked tensors, and deterministic monotonicity.

Clean-room implementation under Apache-2.0. Mixed-precision sensitivity-guided
allocation workflow is conceptually inspired by classical rate-distortion bit
allocation and Morrowmake/fitq (Apache-2.0).

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import dataclasses
import heapq
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# GGUF custom/standard tensor type IDs matching `include/vtq/vtq.h` & GGUF v3 spec:
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I32 = 26
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
GGML_TYPE_GGML_NVFP4 = 40
GGML_TYPE_VTQ_T2 = 64
GGML_TYPE_VTQ_T2P5 = 65
GGML_TYPE_VTQ_T3 = 66
GGML_TYPE_VTQ_T3P5 = 67
GGML_TYPE_VTQ_T4 = 68
GGML_TYPE_VTQ_T5 = 69
GGML_TYPE_MXFP8 = 70

# XQ v4.0 native GGUF custom tensor type IDs (`include/xq/xq_common.h` & CUDAXceed `ggml_types.h`):
GGML_TYPE_VXQ_T0P5 = 80
GGML_TYPE_VXQ_T1 = 81
GGML_TYPE_VXQ_T1P5 = 82
GGML_TYPE_VXQ_T2 = 83
GGML_TYPE_VXQ_T2P5 = 84
GGML_TYPE_VXQ_T3 = 85
GGML_TYPE_VXQ_T3P5 = 86
GGML_TYPE_VXQ_T4 = 87
GGML_TYPE_VXQ_T4P5 = 88
GGML_TYPE_VXQ_T5 = 89
GGML_TYPE_VXQ_T5P5 = 90
GGML_TYPE_VXQ_T6 = 91
GGML_TYPE_VXQ_T4F = 92

GGML_TYPE_ATXQ_T0P5 = 96
GGML_TYPE_ATXQ_T1 = 97
GGML_TYPE_ATXQ_T1P5 = 98
GGML_TYPE_ATXQ_T2 = 99
GGML_TYPE_ATXQ_T2P5 = 100
GGML_TYPE_ATXQ_T3 = 101
GGML_TYPE_ATXQ_T3P5 = 102
GGML_TYPE_ATXQ_T4 = 103
GGML_TYPE_ATXQ_T4P5 = 104
GGML_TYPE_ATXQ_T5 = 105
GGML_TYPE_ATXQ_T5P5 = 106
GGML_TYPE_ATXQ_T6 = 107
GGML_TYPE_ATXQ_T4F = 108

GGML_TYPE_TXQ_T1P5 = 112
GGML_TYPE_TXQ_T2 = 113
GGML_TYPE_TXQ_T2P5 = 114
GGML_TYPE_TXQ_T3 = 115
GGML_TYPE_TXQ_T3P5 = 116
GGML_TYPE_TXQ_T4 = 117

VTQ_TIER_IDS: tuple[int, ...] = (
    GGML_TYPE_VTQ_T2,
    GGML_TYPE_VTQ_T2P5,
    GGML_TYPE_VTQ_T3,
    GGML_TYPE_VTQ_T3P5,
    GGML_TYPE_VTQ_T4,
    GGML_TYPE_VTQ_T5,
)

VXQ_STREAM_TIER_IDS: tuple[int, ...] = (
    GGML_TYPE_VXQ_T2,
    GGML_TYPE_VXQ_T2P5,
    GGML_TYPE_VXQ_T3,
    GGML_TYPE_VXQ_T3P5,
    GGML_TYPE_VXQ_T4F,
    GGML_TYPE_VXQ_T5,
)

ATXQ_STREAM_TIER_IDS: tuple[int, ...] = (
    GGML_TYPE_ATXQ_T2,
    GGML_TYPE_ATXQ_T2P5,
    GGML_TYPE_ATXQ_T3,
    GGML_TYPE_ATXQ_T3P5,
    GGML_TYPE_ATXQ_T4F,
    GGML_TYPE_ATXQ_T5,
)

VXQ_ALL_TIER_IDS: tuple[int, ...] = tuple(range(GGML_TYPE_VXQ_T0P5, GGML_TYPE_VXQ_T4F + 1))
ATXQ_ALL_TIER_IDS: tuple[int, ...] = tuple(range(GGML_TYPE_ATXQ_T0P5, GGML_TYPE_ATXQ_T4F + 1))
TXQ_ALL_TIER_IDS: tuple[int, ...] = tuple(range(GGML_TYPE_TXQ_T1P5, GGML_TYPE_TXQ_T4 + 1))
BXQ_MICROSCALE_TIER_IDS: tuple[int, ...] = (GGML_TYPE_MXFP4, GGML_TYPE_GGML_NVFP4, GGML_TYPE_MXFP8)
STREAM_TRELLIS_TIER_IDS: tuple[int, ...] = VTQ_TIER_IDS + VXQ_ALL_TIER_IDS + ATXQ_ALL_TIER_IDS
STREAM_QUANT_TIER_IDS: tuple[int, ...] = STREAM_TRELLIS_TIER_IDS + BXQ_MICROSCALE_TIER_IDS

# (name, block_elems, block_bytes, bpw, empirical_wx_sqnr_db)
# Empirical WX SQNR matches README/FORMAT heavy-tailed LLM MoE reference curve.
TIER_META: dict[int, tuple[str, int, int, float, float]] = {
    GGML_TYPE_VTQ_T2:    ("VTQ_T2",    128, 34,  2.125,  10.53),
    GGML_TYPE_VTQ_T2P5:  ("VTQ_T2P5",  128, 42,  2.625,  13.15),
    GGML_TYPE_VTQ_T3:    ("VTQ_T3",    128, 50,  3.125,  16.56),
    GGML_TYPE_VTQ_T3P5:  ("VTQ_T3P5",  128, 58,  3.625,  19.25),
    GGML_TYPE_VTQ_T4:    ("VTQ_T4",    128, 66,  4.125,  22.41),
    GGML_TYPE_VTQ_T5:    ("VTQ_T5",    128, 82,  5.125,  28.47),
    GGML_TYPE_VXQ_T0P5:  ("VXQ_T0P5",  128, 10,  0.625,   3.00),
    GGML_TYPE_VXQ_T1:    ("VXQ_T1",    128, 18,  1.125,   5.60),
    GGML_TYPE_VXQ_T1P5:  ("VXQ_T1P5",  128, 26,  1.625,   8.20),
    GGML_TYPE_VXQ_T2:    ("VXQ_T2",    128, 34,  2.125,  11.10),
    GGML_TYPE_VXQ_T2P5:  ("VXQ_T2P5",  128, 42,  2.625,  13.80),
    GGML_TYPE_VXQ_T3:    ("VXQ_T3",    128, 50,  3.125,  17.10),
    GGML_TYPE_VXQ_T3P5:  ("VXQ_T3P5",  128, 58,  3.625,  19.85),
    GGML_TYPE_VXQ_T4:    ("VXQ_T4",    128, 66,  4.125,  22.90),
    GGML_TYPE_VXQ_T4P5:  ("VXQ_T4P5",  128, 74,  4.625,  25.80),
    GGML_TYPE_VXQ_T5:    ("VXQ_T5",    128, 82,  5.125,  28.80),
    GGML_TYPE_VXQ_T5P5:  ("VXQ_T5P5",  128, 90,  5.625,  31.50),
    GGML_TYPE_VXQ_T6:    ("VXQ_T6",    128, 98,  6.125,  34.20),
    GGML_TYPE_VXQ_T4F:   ("VXQ_T4F",   128, 66,  4.125,  22.75),
    GGML_TYPE_ATXQ_T0P5: ("ATXQ_T0P5", 128, 10,  0.625,   3.00),
    GGML_TYPE_ATXQ_T1:   ("ATXQ_T1",   128, 18,  1.125,   5.60),
    GGML_TYPE_ATXQ_T1P5: ("ATXQ_T1P5", 128, 26,  1.625,   8.20),
    GGML_TYPE_ATXQ_T2:   ("ATXQ_T2",   128, 34,  2.125,  11.10),
    GGML_TYPE_ATXQ_T2P5: ("ATXQ_T2P5", 128, 42,  2.625,  13.80),
    GGML_TYPE_ATXQ_T3:   ("ATXQ_T3",   128, 50,  3.125,  17.10),
    GGML_TYPE_ATXQ_T3P5: ("ATXQ_T3P5", 128, 58,  3.625,  19.85),
    GGML_TYPE_ATXQ_T4:   ("ATXQ_T4",   128, 66,  4.125,  22.90),
    GGML_TYPE_ATXQ_T4P5: ("ATXQ_T4P5", 128, 74,  4.625,  25.80),
    GGML_TYPE_ATXQ_T5:   ("ATXQ_T5",   128, 82,  5.125,  28.80),
    GGML_TYPE_ATXQ_T5P5: ("ATXQ_T5P5", 128, 90,  5.625,  31.50),
    GGML_TYPE_ATXQ_T6:   ("ATXQ_T6",   128, 98,  6.125,  34.20),
    GGML_TYPE_ATXQ_T4F:  ("ATXQ_T4F",  128, 66,  4.125,  22.75),
    GGML_TYPE_TXQ_T1P5:  ("TXQ_T1P5",  256, 48,  1.508,   8.40),
    GGML_TYPE_TXQ_T2:    ("TXQ_T2",    256, 64,  2.008,  11.40),
    GGML_TYPE_TXQ_T2P5:  ("TXQ_T2P5",  256, 80,  2.508,  14.40),
    GGML_TYPE_TXQ_T3:    ("TXQ_T3",    256, 96,  3.008,  17.40),
    GGML_TYPE_TXQ_T3P5:  ("TXQ_T3P5",  256, 112, 3.508,  20.40),
    GGML_TYPE_TXQ_T4:    ("TXQ_T4",    256, 128, 4.008,  23.40),
    GGML_TYPE_MXFP4:     ("MXFP4",      32, 17,  4.250,  18.50),
    GGML_TYPE_GGML_NVFP4:("GGML_NVFP4", 64, 36,  4.500,  21.40),
    GGML_TYPE_MXFP8:     ("MXFP8",      32, 33,  8.250,  34.50),
    GGML_TYPE_Q8_0:      ("Q8_0",       32, 34,  8.500,  40.19),
    GGML_TYPE_BF16:      ("BF16",        1,  2, 16.000,  55.00),
    GGML_TYPE_F16:       ("F16",         1,  2, 16.000,  68.00),
    GGML_TYPE_F32:       ("F32",         1,  4, 32.000, 140.00),
    GGML_TYPE_I32:       ("I32",         1,  4, 32.000, 140.00),
}

TIER_NAME_TO_ID: dict[str, int] = {meta[0]: tid for tid, meta in TIER_META.items()}
TIER_NAME_TO_ID.update({meta[0].lower(): tid for tid, meta in TIER_META.items()})
TIER_NAME_TO_ID.update({
    "t2": GGML_TYPE_VTQ_T2,
    "2.1bpw": GGML_TYPE_VTQ_T2,
    "t2p5": GGML_TYPE_VTQ_T2P5,
    "2.6bpw": GGML_TYPE_VTQ_T2P5,
    "t3": GGML_TYPE_VTQ_T3,
    "3.1bpw": GGML_TYPE_VTQ_T3,
    "t3p5": GGML_TYPE_VTQ_T3P5,
    "3.6bpw": GGML_TYPE_VTQ_T3P5,
    "t4": GGML_TYPE_VTQ_T4,
    "4.1bpw": GGML_TYPE_VTQ_T4,
    "t5": GGML_TYPE_VTQ_T5,
    "5.1bpw": GGML_TYPE_VTQ_T5,
    "vxq_t2.0": GGML_TYPE_VXQ_T2,
    "vxq_t2.5": GGML_TYPE_VXQ_T2P5,
    "vxq_t3.0": GGML_TYPE_VXQ_T3,
    "vxq_t3.5": GGML_TYPE_VXQ_T3P5,
    "vxq_t4.0": GGML_TYPE_VXQ_T4,
    "vxq_t4.0-fast": GGML_TYPE_VXQ_T4F,
    "vxq_t5.0": GGML_TYPE_VXQ_T5,
    "atxq_t2.0": GGML_TYPE_ATXQ_T2,
    "atxq_t2.5": GGML_TYPE_ATXQ_T2P5,
    "atxq_t3.0": GGML_TYPE_ATXQ_T3,
    "atxq_t3.5": GGML_TYPE_ATXQ_T3P5,
    "atxq_t4.0": GGML_TYPE_ATXQ_T4,
    "atxq_t4.0-fast": GGML_TYPE_ATXQ_T4F,
    "atxq_t5.0": GGML_TYPE_ATXQ_T5,
    "txq_t1.5": GGML_TYPE_TXQ_T1P5,
    "txq_t2.0": GGML_TYPE_TXQ_T2,
    "txq_t2.5": GGML_TYPE_TXQ_T2P5,
    "txq_t3.0": GGML_TYPE_TXQ_T3,
    "txq_t3.5": GGML_TYPE_TXQ_T3P5,
    "txq_t4.0": GGML_TYPE_TXQ_T4,
    "mxfp4": GGML_TYPE_MXFP4,
    "bxq_mxfp4": GGML_TYPE_MXFP4,
    "nvfp4": GGML_TYPE_GGML_NVFP4,
    "ggml_nvfp4": GGML_TYPE_GGML_NVFP4,
    "bxq_nvfp4": GGML_TYPE_GGML_NVFP4,
    "mxfp8": GGML_TYPE_MXFP8,
    "bxq_mxfp8": GGML_TYPE_MXFP8,
    "q8_0": GGML_TYPE_Q8_0,
    "bf16": GGML_TYPE_BF16,
    "f16": GGML_TYPE_F16,
    "f32": GGML_TYPE_F32,
})

# Default role sensitivity multipliers (empirical MoE + hybrid-attention hierarchy):
ROLE_SENSITIVITY_MULT: dict[str, float] = {
    "attn": 2.20,
    "shared_ffn": 1.85,
    "dense_ffn": 1.60,
    "moe_down": 1.40,
    "moe_gate_up": 1.00,
    "other_matrix": 1.30,
}

# Protected roles are never lowered by the VTQ bit allocator:
PROTECTED_ROLES: frozenset[str] = frozenset({
    "norm",
    "bias",
    "router",
    "hc_ctrl",
    "embed",
    "lm_head",
    "metadata",
    "unaligned",
})

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def ggml_type_name(ggml_type: int) -> str:
    meta = TIER_META.get(int(ggml_type))
    return meta[0] if meta is not None else f"TYPE_{ggml_type}"


def ggml_type_bpw(ggml_type: int) -> float:
    meta = TIER_META.get(int(ggml_type))
    if meta is None:
        raise ValueError(f"Unknown GGUF type id for BPW lookup: {ggml_type}")
    return meta[3]


def ggml_type_distortion(ggml_type: int) -> float:
    """Normalized MSE distortion per unit weight energy: 10^(-SQNR_dB / 10)."""
    meta = TIER_META.get(int(ggml_type))
    if meta is None:
        raise ValueError(f"Unknown GGUF type id for distortion lookup: {ggml_type}")
    sqnr_db = meta[4]
    return float(10.0 ** (-sqnr_db / 10.0))


def calc_tensor_nbytes(n_elems: int, ggml_type: int) -> int:
    """Exact byte size of `n_elems` stored in `ggml_type`."""
    if n_elems < 0:
        raise ValueError(f"Negative element count: {n_elems}")
    if n_elems == 0:
        return 0
    meta = TIER_META.get(int(ggml_type))
    if meta is None:
        raise ValueError(f"Unsupported ggml_type for byte calculation: {ggml_type}")
    _, blk_elems, blk_bytes, _, _ = meta
    if n_elems % blk_elems != 0:
        raise ValueError(
            f"n_elems={n_elems} is not divisible by block size {blk_elems} for {meta[0]}"
        )
    return (n_elems // blk_elems) * blk_bytes


def parse_layer_index(name: str) -> int:
    """Extract block index from `blk.<L>.*` or return -1 for global tensors."""
    m = _BLK_RE.match(name)
    return int(m.group(1)) if m else -1


def classify_tensor_role(
    name: str,
    dims_gguf: Sequence[int],
    *,
    is_int_tensor: bool = False,
) -> tuple[str, bool, int]:
    """Classify a canonical GGUF tensor name into `(role, is_protected, default_protected_dtype)`.

    `dims_gguf` is in GGUF order `[ne0, ne1, ...]` where `ne0` is the innermost
    contiguous dimension (equivalent to PyTorch `shape[-1]`).
    """
    if is_int_tensor or name.endswith(".ffn_exp_ff") or name == "ffn_exp_ff":
        return ("metadata", True, GGML_TYPE_I32)

    if len(dims_gguf) == 0:
        return ("metadata", True, GGML_TYPE_F32)

    low = name.lower()
    m = _BLK_RE.match(low)
    suffix = m.group(2) if m else low

    # 1. Global embeddings & LM head (always protected by default):
    if low in ("token_embd.weight", "per_layer_token_embd.weight"):
        return ("embed", True, GGML_TYPE_BF16)
    if low == "output.weight":
        return ("lm_head", True, GGML_TYPE_Q8_0 if (dims_gguf[0] % 32 == 0) else GGML_TYPE_BF16)

    # 2. 1D tensors, norms, biases, scales, sinks, rotary frequencies:
    if (
        len(dims_gguf) < 2
        or "norm" in suffix
        or suffix.endswith(".bias")
        or suffix.endswith("_bias")
        or suffix.endswith(".scale")
        or "exp_probs_b" in suffix
        or suffix in ("ssm_a", "ssm_dt.bias", "attn_sink", "attn_sinks", "layer_output_scale.weight", "rope_freqs.weight")
        or "conv1d" in suffix
    ):
        return ("norm" if "norm" in suffix else "bias", True, GGML_TYPE_F32)

    # 3. Routers & gating heads (ultra-sensitive):
    if (
        "ffn_gate_inp" in suffix
        or "router" in suffix
        or suffix.endswith("gate.weight") and not suffix.startswith(("ffn_gate", "attn_gate"))
    ):
        return ("router", True, GGML_TYPE_F32)

    # 4. Hyper-connection / wide-residual / Engram control / indexer lightweight gates:
    if (
        "hc_" in suffix
        or "wide_res" in suffix
        or suffix.startswith(("engram_gate", "engram_pre_gamma", "engram_hc_", "engram_lookup", "engram_q", "engram_k"))
        or suffix.startswith(("indexer_compressor", "attn_compressor"))
        or suffix in ("indexer.proj.weight", "indexer.weights_proj.weight", "engram_kv_b.weight")
    ):
        return ("hc_ctrl", True, GGML_TYPE_F32)

    # 5. Alignment guard for 128-element VTQ blocks:
    k_dim = int(dims_gguf[0])
    if k_dim <= 0 or (k_dim % 128) != 0:
        fallback = GGML_TYPE_Q8_0 if (k_dim > 0 and k_dim % 32 == 0) else GGML_TYPE_BF16
        return ("unaligned", True, fallback)

    # 6. Quantizable weight matrices:
    if (
        "ffn_down_exps" in suffix
        or (".ffn_down_exps." in low)
    ):
        return ("moe_down", False, GGML_TYPE_Q8_0)

    if (
        "ffn_gate_exps" in suffix
        or "ffn_up_exps" in suffix
        or "ffn_gate_up_exps" in suffix
    ):
        return ("moe_gate_up", False, GGML_TYPE_Q8_0)

    if (
        "shexp" in suffix
        or "ffn_routed_down" in suffix
        or "ffn_routed_up" in suffix
        or "engram_kv" in suffix
        or suffix.startswith(("ple_key", "ple_value"))
    ):
        return ("shared_ffn", False, GGML_TYPE_Q8_0)

    if suffix.startswith(("ffn_gate", "ffn_up", "ffn_down")):
        return ("dense_ffn", False, GGML_TYPE_Q8_0)

    if (
        suffix.startswith(("attn_", "ssm_", "indexer."))
    ):
        return ("attn", False, GGML_TYPE_Q8_0)

    return ("other_matrix", False, GGML_TYPE_Q8_0)


def boundary_layer_prior(layer: int, n_layers: int) -> float:
    """Smooth U-shaped structural sensitivity prior protecting boundary layers."""
    if layer < 0 or n_layers <= 1:
        return 1.0
    if layer == 0 or layer == n_layers - 1:
        return 1.65
    if layer == 1 or layer == n_layers - 2:
        return 1.25
    return 1.0


def compute_weight_sensitivity(
    weights: np.ndarray | None = None,
    *,
    role: str = "moe_gate_up",
    layer: int = -1,
    n_layers: int = 1,
    hessian_diag: np.ndarray | None = None,
    act_energy: float | None = None,
    expert_popularity: float | None = None,
    external_score: float | None = None,
    max_sample_elems: int = 262_144,
) -> float:
    """Compute a strictly positive sensitivity score for a weight tensor or expert slice.

    Combines calibration evidence (if provided) with data-free weight-geometry
    Hessian proxies (RMS energy, heavy-tail excess kurtosis, channel energy spike)
    and structural role / boundary-layer priors.
    """
    if external_score is not None:
        val = float(external_score)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"External sensitivity score must be finite and > 0, got {val}")
        return val

    role_mult = ROLE_SENSITIVITY_MULT.get(role, 1.0)
    layer_mult = boundary_layer_prior(layer, n_layers)

    geom_score = 1.0
    if weights is not None and weights.size > 0:
        w = weights
        if w.size > max_sample_elems and hessian_diag is None:
            step = max(1, w.size // max_sample_elems)
            w_flat = np.asarray(w.reshape(-1)[::step], dtype=np.float32)
            w_2d = None
        else:
            w_f = np.asarray(w, dtype=np.float32)
            w_flat = w_f.reshape(-1)
            w_2d = w_f.reshape(-1, w_f.shape[-1]) if w_f.ndim >= 2 else None

        # 1. Hessian-weighted or raw weight energy:
        if hessian_diag is not None and w_2d is not None:
            hd = np.asarray(hessian_diag, dtype=np.float64).reshape(-1)
            if hd.size != w_2d.shape[1]:
                raise ValueError(
                    f"hessian_diag length {hd.size} does not match K={w_2d.shape[1]}"
                )
            hd_pos = np.maximum(hd, 0.0)
            col_e = np.mean(w_2d.astype(np.float64) ** 2, axis=0)
            h_mean = float(np.mean(hd_pos))
            w_e = float(np.mean(col_e * hd_pos)) / max(h_mean, 1e-12) if h_mean > 0.0 else float(np.mean(col_e))
            w_e = max(w_e, 1e-12)
        else:
            w_e = max(float(np.mean(w_flat.astype(np.float64) ** 2)), 1e-12)

        # 2. Heavy-tail excess kurtosis penalty (outlier channels hurt low-bit lattice grids):
        w64 = w_flat.astype(np.float64)
        mu = float(np.mean(w64))
        centered = w64 - mu
        var = float(np.mean(centered * centered))
        if var > 1e-18:
            m4 = float(np.mean((centered * centered) ** 2))
            kurt = m4 / (var * var)
        else:
            kurt = 3.0
        tail_factor = 1.0 + 0.15 * math.log1p(max(0.0, kurt - 3.0))

        # 3. Row/channel RMS concentration proxy (top-99% / median abs energy):
        abs_w = np.abs(w_flat)
        med = float(np.median(abs_w))
        p99 = float(np.percentile(abs_w, 99.0))
        spike_ratio = (p99 / max(med, 1e-8)) if med > 1e-8 else 1.0
        spike_factor = 1.0 + 0.05 * math.log1p(max(0.0, spike_ratio - 3.0))

        # Normalize RMS energy onto a well-conditioned positive scale (~O(1)):
        geom_score = math.sqrt(w_e) * tail_factor * spike_factor
        geom_score = max(geom_score, 1e-9)

    cal_mult = 1.0
    if act_energy is not None:
        ae = float(act_energy)
        if not math.isfinite(ae) or ae < 0.0:
            raise ValueError(f"act_energy must be finite and >= 0, got {ae}")
        cal_mult *= max(ae, 1e-6)
    if expert_popularity is not None:
        ep = float(expert_popularity)
        if not math.isfinite(ep) or ep < 0.0:
            raise ValueError(f"expert_popularity must be finite and >= 0, got {ep}")
        # Keep dead/rare experts non-zero so ranking stays strictly positive:
        cal_mult *= max(ep, 1e-4)

    return float(max(geom_score * role_mult * layer_mult * cal_mult, 1e-12))


def load_sensitivity_json(path: str | Path) -> dict[str, Any]:
    """Load an optional calibration/sensitivity profile JSON.

    Supported top-level keys (all optional):
      - `tensor_scores`: `{tensor_name: float}` (direct override score)
      - `act_energy`: `{tensor_name: float}` (activation energy multiplier)
      - `expert_scores`: `{tensor_name: [float, ...]}` (per-expert sensitivity)
      - `expert_popularity`: `{tensor_name: [float, ...]}` or `{layer_idx: [float, ...]}`
      - `pinned_tiers`: `{tensor_name: "VTQ_T4" | "Q8_0" | ...}` (hard pin)
      - `min_tiers`: `{role_or_tensor: "VTQ_T3" | ...}` (floor override)
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Sensitivity JSON must be a JSON object: {path}")
    return raw


def aggregate_expert_sensitivity(
    tensor_name: str,
    layer: int,
    prof: Mapping[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Aggregate optional per-expert `expert_scores` / `expert_popularity` onto a 3D MoE tensor.

    Because GGUF stores a 3D MoE tensor `[K, N, E]` under a single GGML type, per-expert
    sensitivity vectors are reduced into a single popularity-weighted scalar multiplier
    (mean score and mean popularity) for tensor-level mixed allocation.
    """
    if not prof:
        return None, None
    exp_scores_map = prof.get("expert_scores") or {}
    exp_pop_map = prof.get("expert_popularity") or {}

    raw_scores = exp_scores_map.get(tensor_name)
    if raw_scores is None and layer >= 0:
        raw_scores = exp_scores_map.get(str(layer))
    raw_pop = exp_pop_map.get(tensor_name)
    if raw_pop is None and layer >= 0:
        raw_pop = exp_pop_map.get(str(layer))

    scores_f: list[float] | None = None
    if raw_scores is not None:
        if not isinstance(raw_scores, (list, tuple)) or not raw_scores:
            raise ValueError(f"expert_scores[{tensor_name!r}] must be a non-empty list of floats")
        scores_f = [float(x) for x in raw_scores]
        if any(not math.isfinite(x) or x <= 0.0 for x in scores_f):
            raise ValueError(f"expert_scores[{tensor_name!r}] must contain finite values > 0")

    pop_f: list[float] | None = None
    if raw_pop is not None:
        if not isinstance(raw_pop, (list, tuple)) or not raw_pop:
            raise ValueError(f"expert_popularity[{tensor_name!r}] must be a non-empty list of floats")
        pop_f = [float(x) for x in raw_pop]
        if any(not math.isfinite(x) or x < 0.0 for x in pop_f):
            raise ValueError(f"expert_popularity[{tensor_name!r}] must contain finite values >= 0")

    if scores_f is not None and pop_f is not None:
        if len(scores_f) != len(pop_f):
            raise ValueError(
                f"Length mismatch between expert_scores ({len(scores_f)}) and expert_popularity ({len(pop_f)}) for {tensor_name!r}"
            )
        wsum = sum(pop_f)
        if wsum > 0.0:
            agg_score = sum(s * p for s, p in zip(scores_f, pop_f)) / wsum
        else:
            agg_score = sum(scores_f) / len(scores_f)
        agg_pop = sum(pop_f) / len(pop_f)
        return agg_score, agg_pop
    if scores_f is not None:
        return sum(scores_f) / len(scores_f), None
    if pop_f is not None:
        return None, sum(pop_f) / len(pop_f)
    return None, None


@dataclasses.dataclass(frozen=True)
class AllocUnit:
    """Single allocation unit (a full tensor or a single MoE expert slice)."""

    name: str
    n_params: int
    role: str
    layer: int = -1
    protected: bool = False
    protected_dtype: int = GGML_TYPE_F32
    sensitivity: float = 1.0
    allowed_tiers: tuple[int, ...] = VTQ_TIER_IDS
    # Optional metadata for per-expert grouping:
    parent_tensor: str = ""
    expert_id: int = -1
    # Optional exact byte count for protected tensors whose native GGML dtype is not in TIER_META (e.g. Q4_K):
    fixed_nbytes: int | None = None


@dataclasses.dataclass(frozen=True)
class AllocDecision:
    name: str
    role: str
    layer: int
    n_params: int
    protected: bool
    sensitivity: float
    assigned_dtype: int
    assigned_name: str
    nbytes: int
    bpw: float
    parent_tensor: str = ""
    expert_id: int = -1
    pinned: bool = False


@dataclasses.dataclass
class MixedAllocationPlan:
    decisions: dict[str, AllocDecision]
    target_bytes: int
    total_bytes: int
    protected_bytes: int
    quantizable_bytes: int
    header_overhead_bytes: int
    total_params: int
    protected_params: int
    quantizable_params: int
    effective_bpw: float
    quantizable_bpw: float
    target_bpw: float | None
    target_gb: float | None
    budget_feasible: bool
    weighted_sqnr_db: float
    tier_histogram: dict[str, dict[str, Any]]
    min_achievable_bytes: int
    max_achievable_bytes: int

    def to_report_dict(self) -> dict[str, Any]:
        return {
            "target_bytes": self.target_bytes,
            "target_gb": round(self.target_bytes / 1e9, 4),
            "total_bytes": self.total_bytes,
            "total_gb": round(self.total_bytes / 1e9, 4),
            "protected_bytes": self.protected_bytes,
            "quantizable_bytes": self.quantizable_bytes,
            "header_overhead_bytes": self.header_overhead_bytes,
            "total_params": self.total_params,
            "protected_params": self.protected_params,
            "quantizable_params": self.quantizable_params,
            "effective_bpw": round(self.effective_bpw, 4),
            "quantizable_bpw": round(self.quantizable_bpw, 4),
            "requested_target_bpw": self.target_bpw,
            "requested_target_gb": self.target_gb,
            "budget_feasible": self.budget_feasible,
            "weighted_sqnr_db": round(self.weighted_sqnr_db, 3),
            "min_achievable_gb": round(self.min_achievable_bytes / 1e9, 4),
            "max_achievable_gb": round(self.max_achievable_bytes / 1e9, 4),
            "tier_histogram": self.tier_histogram,
        }


def _lower_convex_hull_indices(pts: Sequence[tuple[int, float]]) -> list[int]:
    """Return indices forming the strictly-decreasing lower convex envelope of `(bytes, distortion)`."""
    # Filter to strictly decreasing distortion as bytes increase:
    mono: list[int] = []
    for idx, (b, d) in enumerate(pts):
        if not mono:
            mono.append(idx)
            continue
        pb, pd = pts[mono[-1]]
        if b > pb and d < pd:
            mono.append(idx)

    hull: list[int] = []
    for idx in mono:
        while len(hull) >= 2:
            i0, i1 = hull[-2], hull[-1]
            b0, d0 = pts[i0]
            b1, d1 = pts[i1]
            b2, d2 = pts[idx]
            # Slope from i0->i1 vs i1->idx: must become flatter (less negative) on lower hull:
            # -(d1 - d0)/(b1 - b0) <= -(d2 - d1)/(b2 - b1) => remove i1
            lhs = (d0 - d1) * (b2 - b1)
            rhs = (d1 - d2) * (b1 - b0)
            if lhs <= rhs:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def resolve_tier_id(spec: int | str) -> int:
    if isinstance(spec, int):
        if spec not in TIER_META:
            raise ValueError(f"Unknown GGUF tier id: {spec}")
        return spec
    key = spec.strip()
    if key in TIER_NAME_TO_ID:
        return TIER_NAME_TO_ID[key]
    low = key.lower()
    if low in TIER_NAME_TO_ID:
        return TIER_NAME_TO_ID[low]
    raise ValueError(f"Unknown tier specifier: {spec!r}")


def default_allowed_tiers_for_role(
    role: str,
    *,
    allow_q8_upgrade: bool = False,
    min_tier: int | None = None,
    max_tier: int | None = None,
    family: str = "vtq",
) -> tuple[int, ...]:
    """Return sorted allowed GGUF tier IDs for a quantizable role."""
    fam = family.strip().lower()
    if fam == "vxq":
        base_ladder = VXQ_STREAM_TIER_IDS
    elif fam == "atxq":
        base_ladder = ATXQ_STREAM_TIER_IDS
    else:
        base_ladder = VTQ_TIER_IDS
    lo_t = base_ladder[0] if min_tier is None else min_tier
    hi_t = (GGML_TYPE_Q8_0 if allow_q8_upgrade else base_ladder[-1]) if max_tier is None else max_tier
    ladder: list[int] = list(base_ladder)
    if allow_q8_upgrade or hi_t == GGML_TYPE_Q8_0:
        ladder.append(GGML_TYPE_Q8_0)
    min_bpw = ggml_type_bpw(lo_t)
    max_bpw = ggml_type_bpw(hi_t)
    tiers = [t for t in ladder if min_bpw - 1e-9 <= ggml_type_bpw(t) <= max_bpw + 1e-9]
    if not tiers:
        tiers = [lo_t]
    # Sort strictly by ascending BPW:
    tiers.sort(key=ggml_type_bpw)
    return tuple(tiers)


def allocate_mixed_vtq_plan(
    units: Sequence[AllocUnit],
    *,
    target_bpw: float | None = None,
    target_gb: float | None = None,
    bpw_scope: str = "total",
    header_overhead_bytes: int = 0,
    strict_budget: bool = False,
    pinned_tiers: Mapping[str, int | str] | None = None,
) -> MixedAllocationPlan:
    """Solve sensitivity-aware mixed-precision VTQ bit-budget allocation.

    Args:
        units: Sequence of `AllocUnit` descriptors covering both protected and
            quantizable tensors (or per-expert slices).
        target_bpw: Desired effective bits-per-weight (mutually exclusive with
            `target_gb`). Interpreted over `total` parameters by default
            (`bpw_scope="total"`), or only quantizable parameters if
            `bpw_scope="quantizable"`.
        target_gb: Desired total output size in SI gigabytes (`target_gb * 1e9` bytes),
            including protected tensors and `header_overhead_bytes`.
        bpw_scope: `"total"` (default) or `"quantizable"`.
        header_overhead_bytes: Fixed GGUF header / metadata / alignment overhead bytes.
        strict_budget: If True, raise `ValueError` when even minimum allowed tiers
            exceed the target budget; if False, clamp to minimum tiers and mark
            `budget_feasible = False`.
        pinned_tiers: Optional explicit per-unit dtype pins (`{unit.name: tier}`).

    Returns:
        `MixedAllocationPlan` with exact per-unit decisions and aggregate statistics.
    """
    if (target_bpw is None) == (target_gb is None):
        raise ValueError("Specify exactly one of target_bpw or target_gb")
    if target_bpw is not None and (not math.isfinite(target_bpw) or target_bpw <= 0.0):
        raise ValueError(f"target_bpw must be finite and > 0, got {target_bpw}")
    if target_gb is not None and (not math.isfinite(target_gb) or target_gb <= 0.0):
        raise ValueError(f"target_gb must be finite and > 0, got {target_gb}")
    if bpw_scope not in ("total", "quantizable"):
        raise ValueError(f"bpw_scope must be 'total' or 'quantizable', got {bpw_scope!r}")
    if header_overhead_bytes < 0:
        raise ValueError(f"header_overhead_bytes must be >= 0, got {header_overhead_bytes}")

    pins = {k: resolve_tier_id(v) for k, v in (pinned_tiers or {}).items()}
    seen_names: set[str] = set()
    for u in units:
        if u.name in seen_names:
            raise ValueError(f"Duplicate AllocUnit name: {u.name!r}")
        seen_names.add(u.name)

    total_params = sum(u.n_params for u in units)
    protected_units: list[AllocUnit] = []
    pinned_units: list[AllocUnit] = []
    quant_units: list[AllocUnit] = []
    protected_bytes = 0
    protected_params = 0
    pinned_bytes = 0
    pinned_params = 0

    for u in units:
        if u.protected or u.n_params == 0:
            protected_units.append(u)
            nb = int(u.fixed_nbytes) if u.fixed_nbytes is not None else calc_tensor_nbytes(u.n_params, u.protected_dtype)
            protected_bytes += nb
            protected_params += u.n_params
        elif u.name in pins:
            dt = pins[u.name]
            if u.allowed_tiers and dt not in u.allowed_tiers:
                raise ValueError(
                    f"Pinned tier {ggml_type_name(dt)} for unit {u.name!r} violates allowed_tiers "
                    f"{[ggml_type_name(t) for t in u.allowed_tiers]}"
                )
            pinned_units.append(u)
            pinned_bytes += calc_tensor_nbytes(u.n_params, dt)
            pinned_params += u.n_params
        else:
            quant_units.append(u)

    quant_params = sum(u.n_params for u in quant_units) + pinned_params

    if target_gb is not None:
        target_bytes = int(math.floor(target_gb * 1e9))
    else:
        assert target_bpw is not None
        if bpw_scope == "total":
            target_bytes = int(math.floor(target_bpw * total_params / 8.0))
        else:
            target_bytes = (
                int(header_overhead_bytes)
                + protected_bytes
                + int(math.floor(target_bpw * quant_params / 8.0))
            )

    # Precompute candidate tier ladders per quantizable unit:
    unit_tiers: list[tuple[int, ...]] = []
    unit_pts: list[list[tuple[int, float]]] = []
    unit_hull: list[list[int]] = []
    min_quant_bytes = 0
    max_quant_bytes = 0

    for u in quant_units:
        if not u.allowed_tiers:
            raise ValueError(f"Quantizable unit {u.name!r} has empty allowed_tiers")
        # Deduplicate & sort strictly by ascending byte cost:
        tiers = tuple(sorted(set(u.allowed_tiers), key=lambda t: calc_tensor_nbytes(u.n_params, t)))
        sens = float(u.sensitivity)
        if not math.isfinite(sens) or sens <= 0.0:
            raise ValueError(f"Unit {u.name!r} sensitivity must be finite and > 0, got {sens}")
        pts = [(calc_tensor_nbytes(u.n_params, t), sens * float(u.n_params) * ggml_type_distortion(t)) for t in tiers]
        hull = _lower_convex_hull_indices(pts)
        unit_tiers.append(tiers)
        unit_pts.append(pts)
        unit_hull.append(hull)
        min_quant_bytes += pts[0][0]
        max_quant_bytes += pts[-1][0]

    fixed_bytes = int(header_overhead_bytes) + protected_bytes + pinned_bytes
    min_total_bytes = fixed_bytes + min_quant_bytes
    max_total_bytes = fixed_bytes + max_quant_bytes
    avail_bytes = target_bytes - fixed_bytes
    budget_feasible = (min_total_bytes <= target_bytes)

    if not budget_feasible and strict_budget:
        raise ValueError(
            f"Target budget {target_bytes / 1e9:.4f} GB is below minimum achievable "
            f"{min_total_bytes / 1e9:.4f} GB (protected={protected_bytes / 1e9:.4f} GB, "
            f"min_quant={min_quant_bytes / 1e9:.4f} GB)"
        )

    # Initialize every quantizable unit at its minimum tier (index 0):
    chosen_idx = [0] * len(quant_units)
    hull_pos = [0] * len(quant_units)
    rem_bytes = max(0, avail_bytes - min_quant_bytes)

    if budget_feasible and rem_bytes > 0 and quant_units:
        # Phase 1: Exact upper-convex-hull Lagrangian max-heap allocation.
        # Heap item: (-slope, -sensitivity, layer, name, unit_idx, next_hull_pos)
        heap: list[tuple[float, float, int, str, int, int]] = []
        for idx, u in enumerate(quant_units):
            hull = unit_hull[idx]
            if len(hull) > 1:
                i0, i1 = hull[0], hull[1]
                b0, d0 = unit_pts[idx][i0]
                b1, d1 = unit_pts[idx][i1]
                slope = (d0 - d1) / float(b1 - b0)
                heapq.heappush(heap, (-slope, -u.sensitivity, u.layer, u.name, idx, 1))

        while heap and rem_bytes > 0:
            neg_slope, _, _, _, idx, nxt_hp = heapq.heappop(heap)
            if hull_pos[idx] != nxt_hp - 1:
                continue
            hull = unit_hull[idx]
            cur_i = hull[hull_pos[idx]]
            nxt_i = hull[nxt_hp]
            delta_b = unit_pts[idx][nxt_i][0] - unit_pts[idx][cur_i][0]
            if delta_b <= rem_bytes:
                chosen_idx[idx] = nxt_i
                hull_pos[idx] = nxt_hp
                rem_bytes -= delta_b
                if nxt_hp + 1 < len(hull):
                    i0, i1 = hull[nxt_hp], hull[nxt_hp + 1]
                    b0, d0 = unit_pts[idx][i0]
                    b1, d1 = unit_pts[idx][i1]
                    slope = (d0 - d1) / float(b1 - b0)
                    u = quant_units[idx]
                    heapq.heappush(heap, (-slope, -u.sensitivity, u.layer, u.name, idx, nxt_hp + 1))

        # Phase 2: Tight boundary refinement over any single-tier upgrades that fit in leftover budget
        # (handles non-hull intermediate tiers or small units when a large unit couldn't jump).
        if rem_bytes > 0:
            refine_heap: list[tuple[float, float, int, str, int, int]] = []
            for idx, u in enumerate(quant_units):
                ci = chosen_idx[idx]
                if ci + 1 < len(unit_tiers[idx]):
                    b0, d0 = unit_pts[idx][ci]
                    b1, d1 = unit_pts[idx][ci + 1]
                    db = b1 - b0
                    if db <= rem_bytes and d0 > d1:
                        slope = (d0 - d1) / float(db)
                        heapq.heappush(refine_heap, (-slope, -u.sensitivity, u.layer, u.name, idx, ci + 1))

            while refine_heap and rem_bytes > 0:
                _, _, _, _, idx, nxt_i = heapq.heappop(refine_heap)
                ci = chosen_idx[idx]
                if nxt_i != ci + 1:
                    continue
                b0, d0 = unit_pts[idx][ci]
                b1, d1 = unit_pts[idx][nxt_i]
                db = b1 - b0
                if db <= rem_bytes:
                    chosen_idx[idx] = nxt_i
                    rem_bytes -= db
                    if nxt_i + 1 < len(unit_tiers[idx]):
                        bn, dn = unit_pts[idx][nxt_i + 1]
                        db2 = bn - b1
                        if db2 <= rem_bytes and d1 > dn:
                            u = quant_units[idx]
                            slope2 = (d1 - dn) / float(db2)
                            heapq.heappush(refine_heap, (-slope2, -u.sensitivity, u.layer, u.name, idx, nxt_i + 1))

    # Materialize decisions & aggregate metrics:
    decisions: dict[str, AllocDecision] = {}
    tier_hist_counts: dict[str, dict[str, Any]] = {}

    def _record(dec: AllocDecision) -> None:
        decisions[dec.name] = dec
        ent = tier_hist_counts.setdefault(
            dec.assigned_name,
            {"ggml_type": dec.assigned_dtype, "units": 0, "params": 0, "bytes": 0},
        )
        ent["units"] += 1
        ent["params"] += dec.n_params
        ent["bytes"] += dec.nbytes

    for u in protected_units:
        dt = u.protected_dtype
        nb = int(u.fixed_nbytes) if u.fixed_nbytes is not None else calc_tensor_nbytes(u.n_params, dt)
        bpw_val = (nb * 8.0 / u.n_params) if (u.fixed_nbytes is not None and u.n_params > 0) else ggml_type_bpw(dt)
        _record(
            AllocDecision(
                name=u.name,
                role=u.role,
                layer=u.layer,
                n_params=u.n_params,
                protected=True,
                sensitivity=u.sensitivity,
                assigned_dtype=dt,
                assigned_name=ggml_type_name(dt),
                nbytes=nb,
                bpw=bpw_val,
                parent_tensor=u.parent_tensor,
                expert_id=u.expert_id,
                pinned=False,
            )
        )

    quant_bytes = 0
    total_weighted_signal = 0.0
    total_weighted_err = 0.0
    for u in pinned_units:
        dt = pins[u.name]
        nb = calc_tensor_nbytes(u.n_params, dt)
        quant_bytes += nb
        total_weighted_signal += u.sensitivity * float(u.n_params)
        total_weighted_err += u.sensitivity * float(u.n_params) * ggml_type_distortion(dt)
        _record(
            AllocDecision(
                name=u.name,
                role=u.role,
                layer=u.layer,
                n_params=u.n_params,
                protected=False,
                sensitivity=u.sensitivity,
                assigned_dtype=dt,
                assigned_name=ggml_type_name(dt),
                nbytes=nb,
                bpw=ggml_type_bpw(dt),
                parent_tensor=u.parent_tensor,
                expert_id=u.expert_id,
                pinned=True,
            )
        )

    for idx, u in enumerate(quant_units):
        ci = chosen_idx[idx]
        dt = unit_tiers[idx][ci]
        nb, dist = unit_pts[idx][ci]
        quant_bytes += nb
        total_weighted_signal += u.sensitivity * float(u.n_params)
        total_weighted_err += dist
        _record(
            AllocDecision(
                name=u.name,
                role=u.role,
                layer=u.layer,
                n_params=u.n_params,
                protected=False,
                sensitivity=u.sensitivity,
                assigned_dtype=dt,
                assigned_name=ggml_type_name(dt),
                nbytes=nb,
                bpw=ggml_type_bpw(dt),
                parent_tensor=u.parent_tensor,
                expert_id=u.expert_id,
                pinned=False,
            )
        )

    total_bytes = int(header_overhead_bytes) + protected_bytes + quant_bytes
    effective_bpw = (total_bytes * 8.0 / total_params) if total_params > 0 else 0.0
    quantizable_bpw = (quant_bytes * 8.0 / quant_params) if quant_params > 0 else 0.0
    if total_weighted_signal > 0.0 and total_weighted_err > 1e-30:
        weighted_sqnr_db = 10.0 * math.log10(total_weighted_signal / total_weighted_err)
    else:
        weighted_sqnr_db = 99.0

    # Format histogram with GB & share %:
    tier_histogram: dict[str, dict[str, Any]] = {}
    for tname, ent in sorted(tier_hist_counts.items(), key=lambda kv: ggml_type_bpw(kv[1]["ggml_type"])):
        tier_histogram[tname] = {
            "ggml_type": ent["ggml_type"],
            "units": ent["units"],
            "params": ent["params"],
            "bytes": ent["bytes"],
            "gb": round(ent["bytes"] / 1e9, 4),
            "param_pct": round(100.0 * ent["params"] / max(1, total_params), 2),
        }

    return MixedAllocationPlan(
        decisions=decisions,
        target_bytes=target_bytes,
        total_bytes=total_bytes,
        protected_bytes=protected_bytes,
        quantizable_bytes=quant_bytes,
        header_overhead_bytes=int(header_overhead_bytes),
        total_params=total_params,
        protected_params=protected_params,
        quantizable_params=quant_params,
        effective_bpw=effective_bpw,
        quantizable_bpw=quantizable_bpw,
        target_bpw=target_bpw,
        target_gb=target_gb,
        budget_feasible=budget_feasible,
        weighted_sqnr_db=weighted_sqnr_db,
        tier_histogram=tier_histogram,
        min_achievable_bytes=min_total_bytes,
        max_achievable_bytes=max_total_bytes,
    )


def build_units_from_gguf_records(
    records: Sequence[Mapping[str, Any]],
    *,
    n_layers: int = 0,
    sensitivity_profile: Mapping[str, Any] | None = None,
    allow_q8_upgrade: bool = False,
    min_tier: int = GGML_TYPE_VTQ_T2,
    max_tier: int = GGML_TYPE_VTQ_T5,
    preserve_prefixes: Sequence[str] = (),
    weight_loader: Any | None = None,
) -> list[AllocUnit]:
    """Build `AllocUnit` list from tensor descriptors `{name, dims, src_type?}`.

    Used by both `tools/convert_hf_to_vtq.py` and `tools/convert_qwen4_vtq.py` when
    `--auto-mixed-bpw` is enabled.
    """
    prof = sensitivity_profile or {}
    tensor_scores: Mapping[str, Any] = prof.get("tensor_scores", {})
    act_energies: Mapping[str, Any] = prof.get("act_energy", {})
    min_tier_overrides: Mapping[str, Any] = prof.get("min_tiers", {})

    inferred_layers = n_layers
    if inferred_layers <= 0:
        max_l = max((parse_layer_index(str(r["name"])) for r in records), default=-1)
        inferred_layers = max(1, max_l + 1)

    units: list[AllocUnit] = []
    for rec in records:
        name = str(rec["name"])
        dims = tuple(int(d) for d in rec["dims"])
        n_params = int(math.prod(dims)) if dims else 0
        src_type = rec.get("src_type")
        is_int = bool(rec.get("is_int", False)) or (src_type == GGML_TYPE_I32)
        layer = parse_layer_index(name)

        role, is_prot, prot_dtype = classify_tensor_role(name, dims, is_int_tensor=is_int)
        if any(name.startswith(p) for p in preserve_prefixes):
            is_prot = True
        if rec.get("force_protected"):
            is_prot = True
        if rec.get("protected_dtype") is not None:
            prot_dtype = int(rec["protected_dtype"])
        elif src_type in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_I32) and is_prot:
            # Keep existing protected precision for GGUF->GGUF pass-through if source type is provided:
            prot_dtype = int(src_type)

        w_arr = None
        if not is_prot and weight_loader is not None and name not in tensor_scores:
            w_arr = weight_loader(rec)

        sens = compute_weight_sensitivity(
            w_arr,
            role=role,
            layer=layer,
            n_layers=inferred_layers,
            act_energy=act_energies.get(name),
            external_score=tensor_scores.get(name),
        )

        # Role or tensor-specific floor tier:
        u_min = min_tier
        if name in min_tier_overrides:
            u_min = resolve_tier_id(min_tier_overrides[name])
        elif role in min_tier_overrides:
            u_min = resolve_tier_id(min_tier_overrides[role])

        allowed = default_allowed_tiers_for_role(
            role,
            allow_q8_upgrade=allow_q8_upgrade,
            min_tier=u_min,
            max_tier=max_tier,
        )

        units.append(
            AllocUnit(
                name=name,
                n_params=n_params,
                role=role,
                layer=layer,
                protected=is_prot,
                protected_dtype=prot_dtype,
                sensitivity=sens,
                allowed_tiers=allowed,
            )
        )
    return units
