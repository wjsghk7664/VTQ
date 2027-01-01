#!/usr/bin/env python3
"""VTQ 1.1 Zero-llama.cpp Common Infrastructure for Direct HF Safetensors -> VTQ GGUF v3.

Provides:
  - Pure-Python + NumPy safetensors reader (single-file, indexed sharded, glob sharded)
    supporting F32, F16, BF16, FP8_E4M3 (+ block/UE8M0 scales), OCP MXFP4 (E2M1 + UE8M0),
    I32, I64, and U8; plus a pure-Python safetensors writer for synthetic tests.
  - Pure-Python GGUF v3 streaming sharded writer & structural reader/validator.
  - Pure-Python HuggingFace `tokenizer.json` and Mistral `tekken.json` -> GGUF KV builder.
  - Unified VTQ encoding backend supporting both multi-GPU `libvtq_enc.so` / `vtq_enc.dll`
    and pure-NumPy CPU reference (`python/vtq_codec.py`), plus GGML `Q8_0` quantization.

Zero external dependencies beyond Python 3.10+ standard library and NumPy.

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import base64
import ctypes
import glob
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Mapping, Sequence

import numpy as np

# Ensure sibling `python/` directory is importable regardless of CWD:
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import vtq_codec  # noqa: E402
from vtq_mixed_alloc import (  # noqa: E402
    ATXQ_ALL_TIER_IDS,
    BXQ_MICROSCALE_TIER_IDS,
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_GGML_NVFP4,
    GGML_TYPE_I32,
    GGML_TYPE_MXFP4,
    GGML_TYPE_MXFP8,
    GGML_TYPE_Q8_0,
    GGML_TYPE_VTQ_T2,
    GGML_TYPE_VTQ_T2P5,
    GGML_TYPE_VTQ_T3,
    GGML_TYPE_VTQ_T3P5,
    GGML_TYPE_VTQ_T4,
    GGML_TYPE_VTQ_T5,
    STREAM_TRELLIS_TIER_IDS,
    TIER_META,
    VTQ_TIER_IDS,
    VXQ_ALL_TIER_IDS,
    calc_tensor_nbytes,
    ggml_type_name,
)


# =============================================================================
# GGUF v3 Constants
# =============================================================================

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


# =============================================================================
# Dtype Conversion Helpers (BF16, FP8 E4M3FN, OCP MXFP4 E2M1 + UE8M0, Q8_0)
# =============================================================================

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = s * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3FN_LUT = _build_fp8_e4m3fn_lut()


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact bit-shift BF16 (uint16) -> FP32."""
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> BF16 (uint16)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Preserve NaNs:
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    out = rounded.astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, np.uint16(0x7FC0), out)
    return out


def ue8m0_u8_to_f32(scales_u8: np.ndarray) -> np.ndarray:
    """Exact OCP UE8M0 uint8 -> FP32 scale factors (bit-exact with CUDA kernel)."""
    s = np.asarray(scales_u8, dtype=np.uint8)
    bits = np.where(
        s == np.uint8(0xFF),
        np.uint32(0x7FC00000),
        np.where(s == np.uint8(0), np.uint32(0x00400000), s.astype(np.uint32) << np.uint32(23)),
    )
    return bits.view(np.float32)


def dequant_mxfp4_to_f32(packed_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Dequantize OCP MXFP4 packed nibbles `[..., K/2]` + UE8M0 scales `[..., K/32]` -> FP32 `[..., K]`."""
    p = np.asarray(packed_u8, dtype=np.uint8)
    sc = ue8m0_u8_to_f32(scales_u8)
    lo = _E2M1_LUT[p & np.uint8(0x0F)]
    hi = _E2M1_LUT[(p >> np.uint8(4)) & np.uint8(0x0F)]
    out_shape = p.shape[:-1] + (p.shape[-1] * 2,)
    vals = np.empty(out_shape, dtype=np.float32)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    if vals.shape[-1] % 32 != 0:
        raise ValueError(f"MXFP4 inner dim {vals.shape[-1]} is not divisible by 32")
    sc_exp = np.repeat(sc, 32, axis=-1)
    return vals * sc_exp


def dequant_fp8_e4m3_to_f32(
    fp8_u8: np.ndarray,
    scale: np.ndarray | None = None,
    *,
    block_shape: Sequence[int] | None = None,
) -> np.ndarray:
    """Dequantize FP8 E4M3FN `[..., M, K]` with optional scalar/row/block scale (UE8M0 or F32).

    When ``block_shape`` is provided (e.g. ``(32, 32)`` or ``(128, 128)``), each scale
    element is repeated by the exact block dimension and truncated to the tensor shape,
    correctly handling non-divisible trailing blocks.
    """
    vals = _FP8_E4M3FN_LUT[np.asarray(fp8_u8, dtype=np.uint8)]
    if scale is None:
        return vals
    sc = ue8m0_u8_to_f32(scale) if scale.dtype == np.uint8 else np.asarray(scale, dtype=np.float32)
    if sc.ndim == 0 or sc.size == 1:
        return vals * float(sc.reshape(-1)[0])
    if sc.shape == vals.shape:
        return vals * sc
    if sc.ndim == vals.ndim:
        # Blockwise scale expansion (e.g. 32x32 or 128x128 blocks):
        blk_tail = [int(b) for b in block_shape] if block_shape is not None else None
        rep_factors: list[int] = []
        n_dims = vals.ndim
        for axis, (vd, sd) in enumerate(zip(vals.shape, sc.shape)):
            if sd == vd:
                rep_factors.append(1)
            elif sd == 1:
                rep_factors.append(vd)
            elif blk_tail is not None and axis >= n_dims - len(blk_tail):
                bs = blk_tail[axis - (n_dims - len(blk_tail))]
                if bs <= 0 or math.ceil(vd / bs) != sd:
                    raise ValueError(
                        f"FP8 block_shape={tuple(blk_tail)} incompatible with tensor shape {vals.shape} and scale shape {sc.shape}"
                    )
                rep_factors.append(bs)
            else:
                rep_factors.append(-1)  # infer below
        if -1 in rep_factors:
            # Prefer a consistent standard power-of-2 block size across all scaled axes (e.g. 32 or 128)
            scaled_axes = [i for i, r in enumerate(rep_factors) if r == -1]
            inferred_bs: int | None = None
            for cand_bs in (32, 128, 64, 16, 256):
                if all(math.ceil(vals.shape[i] / cand_bs) == sc.shape[i] for i in scaled_axes):
                    inferred_bs = cand_bs
                    break
            for i in scaled_axes:
                if inferred_bs is not None:
                    rep_factors[i] = inferred_bs
                else:
                    rep_factors[i] = int(math.ceil(vals.shape[i] / max(1, sc.shape[i])))
        sc_full = sc
        for axis, rep in enumerate(rep_factors):
            if rep > 1:
                sc_full = np.repeat(sc_full, rep, axis=axis)
        slices = tuple(slice(0, vd) for vd in vals.shape)
        return vals * sc_full[slices]
    return vals * sc


def quantize_q8_0(arr_f32: np.ndarray) -> tuple[bytes, float]:
    """Quantize FP32 array (total elems % 32 == 0) into standard GGML Q8_0 bytes + SQNR (dB)."""
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return b"", 99.0
    if x.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {x.size}")
    xb = x.reshape(-1, 32)
    amax = np.max(np.abs(xb), axis=1)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    q = np.clip(np.rint(xb * inv_d[:, None]), -127.0, 127.0).astype(np.int8)

    nb = xb.shape[0]
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q.view(np.uint8)

    rec = d_f32[:, None] * q.astype(np.float32)
    sig = float(np.sum(xb.astype(np.float64) ** 2))
    err = float(np.sum((xb.astype(np.float64) - rec.astype(np.float64)) ** 2))
    sqnr = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
    return out.tobytes(), sqnr


_UE4M3_POS_LUT = _FP8_E4M3FN_LUT[:127].copy()  # valid non-NaN positive E4M3FN values [0..448]


def _quantize_e2m1_nibbles(vals: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> 4-bit E2M1 codes (matches CUDAXceed `quant/nvfp4.h`)."""
    sign = (vals < 0.0).astype(np.uint8) << np.uint8(3)
    ax = np.abs(vals)
    mag = np.zeros(ax.shape, dtype=np.uint8)
    mag = np.where(ax > 0.25, 1, mag)
    mag = np.where(ax >= 0.75, 2, mag)
    mag = np.where(ax > 1.25, 3, mag)
    mag = np.where(ax >= 1.75, 4, mag)
    mag = np.where(ax > 2.50, 5, mag)
    mag = np.where(ax >= 3.50, 6, mag)
    mag = np.where(ax > 5.00, 7, mag)
    return (sign | mag).astype(np.uint8)


def _quantize_e4m3fn_u8(vals: np.ndarray) -> np.ndarray:
    """Vectorized FP32 -> signed E4M3FN byte (`[-448..448]`, nearest lookup against `_UE4M3_POS_LUT`)."""
    sign = (vals < 0.0).astype(np.uint8) << np.uint8(7)
    ax = np.clip(np.abs(vals), 0.0, 448.0).astype(np.float32)
    idx = np.clip(np.searchsorted(_UE4M3_POS_LUT, ax, side="left"), 0, 126)
    idx_lo = np.maximum(idx - 1, 0)
    choose_lo = np.abs(_UE4M3_POS_LUT[idx_lo] - ax) <= np.abs(_UE4M3_POS_LUT[idx] - ax)
    mag = np.where(choose_lo, idx_lo, idx).astype(np.uint8)
    return (sign | mag).astype(np.uint8)


def quantize_ggml_mxfp4(arr_f32: np.ndarray) -> tuple[bytes, float]:
    """Quantize `[..., K]` (`K % 32 == 0`) to canonical GGUF `MXFP4` (`id=39`, 17 B / 32 elems, SplitHalf32)."""
    x_in = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if x_in.size == 0:
        return b"", 99.0
    if x_in.shape[-1] % 32 != 0:
        raise ValueError(f"MXFP4 requires inner dim divisible by 32, got shape {x_in.shape}")
    x = x_in.reshape(-1, 32)
    amax = np.max(np.abs(x), axis=-1)
    target = np.maximum(amax / 6.0, 1e-38).astype(np.float32)
    u = target.view(np.uint32)
    exp = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) + (
        ((u & np.uint32(0x7FFFFF)) != 0).astype(np.int32)
    )
    exp = np.where(amax > 0.0, np.clip(exp, 1, 254), 0).astype(np.uint8)
    scales = np.where(exp > 0, (exp.astype(np.uint32) << np.uint32(23)).view(np.float32), 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-38), 0.0).astype(np.float32)
    q = _quantize_e2m1_nibbles(x * inv[:, None])
    packed = (q[:, :16] & np.uint8(0x0F)) | ((q[:, 16:] & np.uint8(0x0F)) << np.uint8(4))
    nb = x.shape[0]
    out = np.empty((nb, 17), dtype=np.uint8)
    out[:, 0] = exp
    out[:, 1:] = packed
    rec = _E2M1_LUT[q] * scales[:, None]
    sig = float(np.sum(x.astype(np.float64) ** 2))
    err = float(np.sum((x.astype(np.float64) - rec.astype(np.float64)) ** 2))
    sqnr = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
    return out.tobytes(), sqnr


def quantize_ggml_nvfp4(arr_f32: np.ndarray) -> tuple[bytes, float]:
    """Quantize `[..., K]` (`K % 64 == 0`) to canonical GGUF `GGML_NVFP4` (`id=40`, 36 B / 64 elems, SplitHalf16)."""
    x_in = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if x_in.size == 0:
        return b"", 99.0
    if x_in.shape[-1] % 64 != 0:
        raise ValueError(f"GGML_NVFP4 requires inner dim divisible by 64, got shape {x_in.shape}")
    x = x_in.reshape(-1, 4, 16)
    amax = np.max(np.abs(x), axis=-1)
    target = amax / 6.0
    idx = np.clip(np.searchsorted(_UE4M3_POS_LUT, target, side="left"), 0, 126).astype(np.uint8)
    idx = np.where(amax > 0.0, np.maximum(idx, 1), 0).astype(np.uint8)
    scales = _UE4M3_POS_LUT[idx]
    inv = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-30), 0.0).astype(np.float32)
    q = _quantize_e2m1_nibbles(x * inv[..., None])
    packed = (q[:, :, :8] & np.uint8(0x0F)) | ((q[:, :, 8:] & np.uint8(0x0F)) << np.uint8(4))
    nb = x.shape[0]
    out = np.empty((nb, 36), dtype=np.uint8)
    out[:, :4] = idx
    out[:, 4:] = packed.reshape(nb, 32)
    rec = _E2M1_LUT[q] * scales[..., None]
    sig = float(np.sum(x.astype(np.float64) ** 2))
    err = float(np.sum((x.astype(np.float64) - rec.astype(np.float64)) ** 2))
    sqnr = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
    return out.tobytes(), sqnr


def quantize_ggml_mxfp8(arr_f32: np.ndarray) -> tuple[bytes, float]:
    """Quantize `[..., K]` (`K % 32 == 0`) to canonical GGUF `MXFP8` (`id=70`, 33 B / 32 elems: `[1B UE8M0][32B E4M3FN]`)."""
    x_in = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if x_in.size == 0:
        return b"", 99.0
    if x_in.shape[-1] % 32 != 0:
        raise ValueError(f"MXFP8 requires inner dim divisible by 32, got shape {x_in.shape}")
    x = x_in.reshape(-1, 32)
    amax = np.max(np.abs(x), axis=-1)
    target = np.maximum(amax / 448.0, 1e-38).astype(np.float32)
    u = target.view(np.uint32)
    exp = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) + (
        ((u & np.uint32(0x7FFFFF)) != 0).astype(np.int32)
    )
    exp = np.where(amax > 0.0, np.clip(exp, 1, 254), 0).astype(np.uint8)
    scales = np.where(exp > 0, (exp.astype(np.uint32) << np.uint32(23)).view(np.float32), 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-38), 0.0).astype(np.float32)
    qs = _quantize_e4m3fn_u8(x * inv[:, None])
    nb = x.shape[0]
    out = np.empty((nb, 33), dtype=np.uint8)
    out[:, 0] = exp
    out[:, 1:] = qs
    rec = _FP8_E4M3FN_LUT[qs] * scales[:, None]
    sig = float(np.sum(x.astype(np.float64) ** 2))
    err = float(np.sum((x.astype(np.float64) - rec.astype(np.float64)) ** 2))
    sqnr = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
    return out.tobytes(), sqnr


def absorb_constant_rms_norm(
    weight: np.ndarray, norm_w: np.ndarray, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Constant-RMS norm absorption: `(x * nw) @ W^T == (x * c) @ (W * nw/c)^T` where `c = rms(nw)`."""
    w = np.asarray(weight, dtype=np.float32)
    nw = np.asarray(norm_w, dtype=np.float32)
    if w.shape[-1] != nw.shape[0]:
        raise ValueError(f"Norm absorption shape mismatch: W.shape={w.shape}, norm_w.shape={nw.shape}")
    c = float(np.sqrt(np.mean(nw * nw, dtype=np.float64) + eps))
    if c <= 0.0 or not np.isfinite(c):
        return w.copy(), nw.copy()
    return (w * (nw / c).astype(np.float32)), np.full_like(nw, c, dtype=np.float32)


# =============================================================================
# Pure-Python + NumPy Safetensors Reader & Writer
# =============================================================================

_ST_DTYPE_INFO: dict[str, tuple[np.dtype[Any] | None, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "F8_E4M3": (np.dtype("u1"), 1),
    "F8_E5M2": (np.dtype("u1"), 1),
    "F8_E8M0": (np.dtype("u1"), 1),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U64": (np.dtype("<u8"), 8),
    "U32": (np.dtype("<u4"), 4),
    "U16": (np.dtype("<u2"), 2),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}


def write_safetensors(
    path: str | Path,
    tensors: Mapping[str, tuple[str, np.ndarray] | np.ndarray],
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Pure-Python safetensors writer supporting F32, F16, BF16, F8_E4M3, U8, I32, I64."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        item = tensors[name]
        if isinstance(item, tuple):
            st_dtype, arr = item
            arr = np.ascontiguousarray(arr)
        else:
            arr = np.ascontiguousarray(item)
            if arr.dtype == np.float32:
                st_dtype = "F32"
            elif arr.dtype == np.float16:
                st_dtype = "F16"
            elif arr.dtype == np.uint8:
                st_dtype = "U8"
            elif arr.dtype == np.int32:
                st_dtype = "I32"
            elif arr.dtype == np.int64:
                st_dtype = "I64"
            elif arr.dtype == np.uint16:
                st_dtype = "BF16"
            else:
                raise ValueError(f"Unsupported array dtype {arr.dtype} for {name}")
        raw = arr.tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)


class SafetensorsIndex:
    """Zero-dependency sharded/single safetensors directory reader."""

    def __init__(self, hf_dir: str | Path, *, fp8_block_size: Sequence[int] | None = None) -> None:
        self.hf_dir = Path(hf_dir)
        self.fp8_block_size: tuple[int, ...] | None = tuple(int(x) for x in fp8_block_size) if fp8_block_size else None
        self._entries: dict[str, tuple[Path, int, str, tuple[int, ...], int, int]] = {}
        self._handles: dict[Path, BinaryIO] = {}
        self._discover()

    def _discover(self) -> None:
        shard_files: list[Path] = []
        for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
            idx_path = self.hf_dir / idx_name
            if idx_path.is_file():
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = idx_data.get("weight_map", {})
                seen: set[str] = set()
                for rel in sorted(set(wmap.values())):
                    if rel not in seen:
                        seen.add(rel)
                        sp = self.hf_dir / rel
                        if not sp.is_file():
                            raise FileNotFoundError(f"Safetensors shard listed in {idx_name} missing: {sp}")
                        shard_files.append(sp)
                break

        if not shard_files:
            for single in ("model.safetensors", "consolidated.safetensors"):
                sp = self.hf_dir / single
                if sp.is_file():
                    shard_files = [sp]
                    break

        if not shard_files:
            shard_files = sorted(Path(p) for p in glob.glob(str(self.hf_dir / "*.safetensors")))

        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.hf_dir}")

        for sp in shard_files:
            with open(sp, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                st_dtype = str(meta["dtype"])
                shape = tuple(int(d) for d in meta["shape"])
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                self._entries[name] = (sp, data_base, st_dtype, shape, start, end)

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except OSError:
                pass
        self._handles.clear()

    def __enter__(self) -> SafetensorsIndex:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self._entries.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def info(self, name: str) -> tuple[str, tuple[int, ...]]:
        _, _, st_dtype, shape, _, _ = self._entries[name]
        return st_dtype, shape

    def read_raw(self, name: str) -> tuple[str, tuple[int, ...], np.ndarray]:
        sp, data_base, st_dtype, shape, start, end = self._entries[name]
        np_dt, elem_b = _ST_DTYPE_INFO[st_dtype]
        assert np_dt is not None
        expected = int(math.prod(shape)) * elem_b if shape else elem_b
        if end - start != expected:
            raise ValueError(
                f"Safetensors byte length mismatch for {name}: got {end - start}, expected {expected}"
            )
        fh = self._handles.get(sp)
        if fh is None:
            fh = open(sp, "rb")
            self._handles[sp] = fh
        fh.seek(data_base + start)
        raw = fh.read(end - start)
        arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
        return st_dtype, shape, arr

    def _find_companion_scale_name(self, name: str) -> str | None:
        candidates: list[str] = []
        if name.endswith(".weight"):
            stem = name[: -len(".weight")]
            candidates.extend([
                f"{stem}.weight_scale_inv",
                f"{stem}.weight_scale",
                f"{stem}.scale",
            ])
        else:
            candidates.extend([f"{name}_scale_inv", f"{name}_scale", f"{name}_blocks_scale"])
        for c in candidates:
            if c in self._entries:
                return c
        return None

    def is_mxfp4(self, name: str) -> bool:
        """Return True when ``name`` is a packed U8/I8 OCP MXFP4 tensor with matching U8/F8_E8M0 scales."""
        st_dtype, shape = self.info(name)
        if st_dtype not in ("U8", "I8") or not shape:
            return False
        sc_name = self._find_companion_scale_name(name)
        if sc_name is None:
            return False
        sc_dt, sc_shape = self.info(sc_name)
        if sc_dt not in ("U8", "F8_E8M0"):
            return False
        return shape[:-1] == sc_shape[:-1] and (shape[-1] * 2) == (sc_shape[-1] * 32)

    def logical_shape(self, name: str) -> tuple[int, ...]:
        """Return logical unpacked tensor shape (doubling trailing dim for U8/I8 MXFP4 weights)."""
        _, shape = self.info(name)
        if self.is_mxfp4(name):
            return shape[:-1] + (shape[-1] * 2,)
        return shape

    def read_f32(self, name: str, *, fp8_block_size: Sequence[int] | None = None) -> np.ndarray:
        """Read tensor as FP32, automatically handling BF16/F16/F32/F8_E4M3(+scale)/MXFP4(U8|I8 + U8|F8_E8M0)."""
        st_dtype, _, arr = self.read_raw(name)
        if st_dtype == "F32":
            return arr
        if st_dtype == "F16":
            return arr.astype(np.float32)
        if st_dtype == "BF16":
            return bf16_u16_to_f32(arr)
        if st_dtype == "F8_E4M3":
            sc = self._find_companion_scale(name)
            blk = fp8_block_size if fp8_block_size is not None else self.fp8_block_size
            return dequant_fp8_e4m3_to_f32(arr, sc, block_shape=blk)
        if st_dtype in ("U8", "I8"):
            pair = self.read_mxfp4_pair(name)
            if pair is not None:
                return dequant_mxfp4_to_f32(pair[0], pair[1])
            return arr.astype(np.float32)
        return arr.astype(np.float32)

    def _find_companion_scale(self, name: str) -> np.ndarray | None:
        c = self._find_companion_scale_name(name)
        if c is None:
            return None
        st_dt, _, sc_arr = self.read_raw(c)
        if st_dt == "BF16":
            return bf16_u16_to_f32(sc_arr)
        if st_dt == "F16":
            return sc_arr.astype(np.float32)
        return sc_arr

    def read_mxfp4_pair(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        """If `name` is an OCP MXFP4 U8/I8 tensor with companion U8/F8_E8M0 scale, return `(packed_u8, scale_u8)`."""
        if not self.is_mxfp4(name):
            return None
        sc_name = self._find_companion_scale_name(name)
        assert sc_name is not None
        _, _, packed = self.read_raw(name)
        _, _, sc = self.read_raw(sc_name)
        packed_u8 = np.ascontiguousarray(packed.view(np.uint8) if packed.dtype == np.int8 else packed, dtype=np.uint8)
        sc_u8 = np.ascontiguousarray(sc, dtype=np.uint8)
        return packed_u8, sc_u8


# =============================================================================
# GGUF v3 Writer & Structural Validator
# =============================================================================

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_val(vtype: int, val: Any) -> bytes:
    if vtype == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(val))
    if vtype == GGUF_TYPE_INT8:
        return struct.pack("<b", int(val))
    if vtype == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(val))
    if vtype == GGUF_TYPE_INT16:
        return struct.pack("<h", int(val))
    if vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(val))
    if vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", int(val))
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(val))
    if vtype == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if bool(val) else 0)
    if vtype == GGUF_TYPE_STRING:
        return _pack_gguf_str(str(val))
    if vtype == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(val))
    if vtype == GGUF_TYPE_INT64:
        return struct.pack("<q", int(val))
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(val))
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, items = val
        buf = bytearray(struct.pack("<IQ", int(elem_type), len(items)))
        for it in items:
            buf.extend(_pack_gguf_val(int(elem_type), it))
        return bytes(buf)
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _align_up(pos: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = pos % align
    return pos if rem == 0 else pos + (align - rem)


def validate_model_prefix(prefix: str) -> str:
    """Validate that a GGUF output prefix is a pure filename stem (no paths, drives, or traversal)."""
    cleaned = str(prefix).strip()
    if (
        not cleaned
        or cleaned in (".", "..")
        or "/" in cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or Path(cleaned).is_absolute()
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(
            f"Invalid --model-prefix {prefix!r}: must be a plain filename prefix without directory separators or drive letters"
        )
    return cleaned


def calc_gguf_header_bytes(
    kvs: Sequence[tuple[str, int, Any]],
    tensors: Sequence[Mapping[str, Any]],
    *,
    align: int = GGUF_DEFAULT_ALIGNMENT,
) -> int:
    """Compute exact aligned byte size of a GGUF v3 header + KV table + tensor directory."""
    size = 4 + 4 + 8 + 8  # magic + version + n_tensors + n_kv
    for k, vt, v in kvs:
        size += len(_pack_gguf_str(k)) + 4 + len(_pack_gguf_val(int(vt), v))
    for t in tensors:
        dims = [int(d) for d in t["dims"]]
        size += len(_pack_gguf_str(str(t["name"]))) + 4 + (8 * len(dims)) + 12
    return _align_up(size, align)


def calc_gguf_shard_total_bytes(
    kvs: Sequence[tuple[str, int, Any]],
    tensors: Sequence[Mapping[str, Any]],
    *,
    align: int = GGUF_DEFAULT_ALIGNMENT,
) -> int:
    """Compute exact total GGUF v3 file bytes (header + aligned tensor payloads + trailing alignment)."""
    hdr_b = calc_gguf_header_bytes(kvs, tensors, align=align)
    data_b = 0
    for t in tensors:
        data_b = _align_up(data_b, align) + int(t["nbytes"])
    return hdr_b + _align_up(data_b, align)


def write_gguf_shard_streaming(
    out_path: str | Path,
    kvs: Sequence[tuple[str, int, Any]],
    tensors: Sequence[Mapping[str, Any]],
    payload_fn: Callable[[Mapping[str, Any]], bytes],
    *,
    align: int = GGUF_DEFAULT_ALIGNMENT,
) -> int:
    """Write a single GGUF v3 file atomically, computing aligned tensor offsets upfront."""
    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for k, vt, v in kvs:
        hdr.extend(_pack_gguf_str(k))
        hdr.extend(struct.pack("<I", int(vt)))
        hdr.extend(_pack_gguf_val(int(vt), v))

    cur_off = 0
    expected_offsets: list[int] = []
    for t in tensors:
        cur_off = _align_up(cur_off, align)
        expected_offsets.append(cur_off)
        dims = [int(d) for d in t["dims"]]
        hdr.extend(_pack_gguf_str(str(t["name"])))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", int(t["ggml_type"]), cur_off))
        cur_off += int(t["nbytes"])

    data_start = _align_up(len(hdr), align)
    hdr.extend(b"\x00" * (data_start - len(hdr)))

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        with open(tmp, "xb") as f:
            f.write(hdr)
            written_data = 0
            for t, exp_off in zip(tensors, expected_offsets):
                if written_data < exp_off:
                    f.write(b"\x00" * (exp_off - written_data))
                    written_data = exp_off
                blob = payload_fn(t)
                if len(blob) != int(t["nbytes"]):
                    raise ValueError(
                        f"Payload size mismatch for {t['name']}: got {len(blob)}, expected {t['nbytes']}"
                    )
                f.write(blob)
                written_data += len(blob)
            final_data = _align_up(written_data, align)
            if written_data < final_data:
                f.write(b"\x00" * (final_data - written_data))
                written_data = final_data
            f.flush()
            total_size = f.tell()
        os.replace(tmp, dst)
        return total_size
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def plan_sharded_gguf_layout(
    base_kvs: Sequence[tuple[str, int, Any]],
    tensors: Sequence[Mapping[str, Any]],
    *,
    max_shard_bytes: int = 32 * 1024 * 1024 * 1024,
    align: int = GGUF_DEFAULT_ALIGNMENT,
) -> tuple[list[list[Mapping[str, Any]]], list[list[tuple[str, int, Any]]], int]:
    """Partition tensors accounting for GGUF header, metadata, and per-tensor alignment overhead."""
    arch_kv = [kv for kv in base_kvs if kv[0] in ("general.architecture", "general.alignment", "general.file_type")]
    split_kv_pad = [
        ("split.no", GGUF_TYPE_UINT16, 0),
        ("split.count", GGUF_TYPE_UINT16, 1),
        ("split.tensors.count", GGUF_TYPE_INT32, len(tensors)),
    ]
    base_hdr_kv_b = calc_gguf_header_bytes(list(base_kvs) + split_kv_pad, [], align=align)
    sub_hdr_kv_b = calc_gguf_header_bytes(list(arch_kv) + split_kv_pad, [], align=align)

    shards: list[list[Mapping[str, Any]]] = []
    cur: list[Mapping[str, Any]] = []
    cur_tinfo_b = 0
    cur_data_b = 0

    for t in tensors:
        tb = int(t["nbytes"])
        tinfo_b = len(_pack_gguf_str(str(t["name"]))) + 4 + 8 * len(t["dims"]) + 12
        hdr_kv_b = base_hdr_kv_b if not shards else sub_hdr_kv_b
        next_hdr_b = _align_up(hdr_kv_b + cur_tinfo_b + tinfo_b, align)
        next_data_b = _align_up(_align_up(cur_data_b, align) + tb, align)
        if cur and (next_hdr_b + next_data_b) > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_tinfo_b = 0
            cur_data_b = 0
            hdr_kv_b = sub_hdr_kv_b
        if not cur:
            single_total_b = _align_up(hdr_kv_b + tinfo_b, align) + _align_up(tb, align)
            if single_total_b > max_shard_bytes:
                min_gb = single_total_b / float(1024 * 1024 * 1024)
                raise ValueError(
                    f"Tensor {t['name']!r} ({tb:,} B, shard total {single_total_b:,} B) exceeds "
                    f"--max-shard-gb limit ({max_shard_bytes:,} B); increase --max-shard-gb to at least {min_gb:.2f}"
                )
        cur.append(t)
        cur_tinfo_b += tinfo_b
        cur_data_b = _align_up(cur_data_b, align) + tb
    if cur or not shards:
        shards.append(cur)

    n_shards = len(shards)
    total_tensors = len(tensors)
    shard_kvs: list[list[tuple[str, int, Any]]] = []
    total_overhead = 0
    for sidx, stensors in enumerate(shards):
        if n_shards == 1:
            skvs = list(base_kvs)
        else:
            skvs = list(base_kvs) if sidx == 0 else list(arch_kv)
            skvs.extend([
                ("split.no", GGUF_TYPE_UINT16, sidx),
                ("split.count", GGUF_TYPE_UINT16, n_shards),
                ("split.tensors.count", GGUF_TYPE_INT32, total_tensors),
            ])
        shard_kvs.append(skvs)
        payload_sum = sum(int(t["nbytes"]) for t in stensors)
        total_overhead += calc_gguf_shard_total_bytes(skvs, stensors, align=align) - payload_sum
    return shards, shard_kvs, total_overhead


def write_sharded_gguf(
    out_dir: str | Path,
    model_prefix: str,
    base_kvs: Sequence[tuple[str, int, Any]],
    tensors: Sequence[Mapping[str, Any]],
    payload_fn: Callable[[Mapping[str, Any]], bytes],
    *,
    max_shard_bytes: int = 32 * 1024 * 1024 * 1024,
    align: int = GGUF_DEFAULT_ALIGNMENT,
) -> list[Path]:
    """Partition tensors into 1 or N GGUF v3 shards and write them atomically."""
    prefix = validate_model_prefix(model_prefix)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    shards, shard_kvs, _ = plan_sharded_gguf_layout(
        base_kvs, tensors, max_shard_bytes=max_shard_bytes, align=align
    )
    n_shards = len(shards)
    written_paths: list[Path] = []
    for sidx, (stensors, skvs) in enumerate(zip(shards, shard_kvs)):
        if n_shards == 1:
            fname = f"{prefix}.gguf"
        else:
            fname = f"{prefix}-{sidx + 1:05d}-of-{n_shards:05d}.gguf"
        fpath = out_root / fname
        write_gguf_shard_streaming(fpath, skvs, stensors, payload_fn, align=align)
        written_paths.append(fpath)
    return written_paths


def read_gguf_file(path: str | Path) -> dict[str, Any]:
    """Strict structural GGUF v3 parser for verification & testing."""
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {p}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rd_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8")

        def rd_val(vt: int) -> Any:
            if vt == GGUF_TYPE_UINT8:
                return struct.unpack("<B", f.read(1))[0]
            if vt == GGUF_TYPE_INT8:
                return struct.unpack("<b", f.read(1))[0]
            if vt == GGUF_TYPE_UINT16:
                return struct.unpack("<H", f.read(2))[0]
            if vt == GGUF_TYPE_INT16:
                return struct.unpack("<h", f.read(2))[0]
            if vt == GGUF_TYPE_UINT32:
                return struct.unpack("<I", f.read(4))[0]
            if vt == GGUF_TYPE_INT32:
                return struct.unpack("<i", f.read(4))[0]
            if vt == GGUF_TYPE_FLOAT32:
                return struct.unpack("<f", f.read(4))[0]
            if vt == GGUF_TYPE_BOOL:
                return bool(struct.unpack("<B", f.read(1))[0])
            if vt == GGUF_TYPE_STRING:
                return rd_str()
            if vt == GGUF_TYPE_UINT64:
                return struct.unpack("<Q", f.read(8))[0]
            if vt == GGUF_TYPE_INT64:
                return struct.unpack("<q", f.read(8))[0]
            if vt == GGUF_TYPE_FLOAT64:
                return struct.unpack("<d", f.read(8))[0]
            if vt == GGUF_TYPE_ARRAY:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [rd_val(et) for _ in range(cnt)]
            raise ValueError(f"Unknown GGUF KV type {vt}")

        kvs: dict[str, Any] = {}
        kv_types: dict[str, int] = {}
        for _ in range(n_kv):
            k = rd_str()
            vt = struct.unpack("<I", f.read(4))[0]
            kvs[k] = rd_val(vt)
            kv_types[k] = vt

        align = int(kvs.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            tname = rd_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype, toff = struct.unpack("<IQ", f.read(12))
            n_elems = int(math.prod(dims)) if dims else 0
            nbytes = calc_tensor_nbytes(n_elems, ttype)
            tensors[tname] = {
                "name": tname,
                "dims": dims,
                "ggml_type": ttype,
                "offset": toff,
                "nbytes": nbytes,
            }

        data_offset = _align_up(f.tell(), align)
        file_size = p.stat().st_size
        for t in tensors.values():
            if t["offset"] % align != 0:
                raise ValueError(f"Unaligned tensor {t['name']} offset={t['offset']} (align={align})")
            if data_offset + _align_up(t["offset"] + t["nbytes"], align) > file_size:
                raise ValueError(f"Truncated tensor {t['name']} in {p}")

    return {
        "path": str(p),
        "version": version,
        "alignment": align,
        "data_offset": data_offset,
        "kvs": kvs,
        "kv_types": kv_types,
        "tensors": tensors,
    }


def read_gguf_tensor_bytes(parsed_gguf: Mapping[str, Any], name: str) -> bytes:
    t = parsed_gguf["tensors"][name]
    with open(parsed_gguf["path"], "rb") as f:
        f.seek(int(parsed_gguf["data_offset"]) + int(t["offset"]))
        return f.read(int(t["nbytes"]))


# =============================================================================
# Universal Tokenizer -> GGUF Metadata (HF tokenizer.json + Mistral tekken.json)
# =============================================================================

def _extract_tok_id(cfg: Mapping[str, Any], key: str, default: int = -1) -> int:
    val = cfg.get(key)
    if isinstance(val, int):
        return val
    if isinstance(val, list) and val and isinstance(val[0], int):
        return int(val[0])
    return default


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_tekken_bpe_vocab_and_merges(
    tk_vocab: Sequence[Mapping[str, Any]], n_special: int, vocab_size: int
) -> tuple[dict[int, str], list[str]]:
    """Convert Tekken byte vocabulary into GPT-2 byte-unicode tokens and canonical BPE merges."""
    b2u = _gpt2_bytes_to_unicode()
    byte_to_rank: dict[bytes, int] = {}
    rank_items: list[tuple[int, bytes]] = []
    for item in tk_vocab:
        raw_b = base64.b64decode(item["token_bytes"])
        r = int(item["rank"])
        if 0 <= r + n_special < vocab_size:
            rank_items.append((r, raw_b))
            if raw_b not in byte_to_rank or r < byte_to_rank[raw_b]:
                byte_to_rank[raw_b] = r
    rank_items.sort(key=lambda x: x[0])

    # Ensure single-byte tokens exist in rank table for merge decomposition:
    tok_map: dict[int, str] = {}
    merges: list[str] = []
    for r, raw_b in rank_items:
        tok_str = "".join(b2u[b] for b in raw_b)
        tok_map[r + n_special] = tok_str
        if len(raw_b) >= 2:
            best_split: tuple[int, bytes, bytes] | None = None
            for split_i in range(1, len(raw_b)):
                left = raw_b[:split_i]
                right = raw_b[split_i:]
                rl = byte_to_rank.get(left)
                rr = byte_to_rank.get(right)
                if rl is not None and rr is not None and rl < r and rr < r:
                    cand = (max(rl, rr), left, right)
                    if best_split is None or cand[0] < best_split[0]:
                        best_split = cand
            if best_split is not None:
                _, lb, rb = best_split
                merges.append(f"{''.join(b2u[b] for b in lb)} {''.join(b2u[b] for b in rb)}")
            else:
                # Fallback split into single-byte prefix + remainder (keeps valid GPT-2 BPE merge pair)
                lb, rb = raw_b[:1], raw_b[1:]
                merges.append(f"{''.join(b2u[b] for b in lb)} {''.join(b2u[b] for b in rb)}")
    return tok_map, merges


def load_hf_tokenizer_kvs(
    hf_dir: str | Path,
    *,
    vocab_size: int,
    cfg: Mapping[str, Any] | None = None,
    default_pre: str = "default",
) -> list[tuple[str, int, Any]]:
    """Build `tokenizer.ggml.*` GGUF metadata KVs from `tekken.json` or `tokenizer.json`."""
    root = Path(hf_dir)
    cfg = cfg or {}
    kvs: list[tuple[str, int, Any]] = []

    tekken_p = root / "tekken.json"
    tok_json_p = root / "tokenizer.json"
    tok_cfg_p = root / "tokenizer_config.json"
    tok_compat_dir = root / "tokenizer-compat"
    if not tok_json_p.is_file() and (tok_compat_dir / "tokenizer.json").is_file():
        tok_json_p = tok_compat_dir / "tokenizer.json"
    tok_cfg: dict[str, Any] = json.loads(tok_cfg_p.read_text(encoding="utf-8")) if tok_cfg_p.is_file() else {}
    if (tok_compat_dir / "tokenizer_config.json").is_file():
        compat_cfg = json.loads((tok_compat_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        if isinstance(compat_cfg, dict):
            merged_tc = dict(tok_cfg)
            merged_tc.update(compat_cfg)
            tok_cfg = merged_tc

    if tekken_p.is_file():
        tk = json.loads(tekken_p.read_text(encoding="utf-8"))
        tk_cfg = tk.get("config", {})
        n_special = int(tk_cfg.get("default_num_special_tokens", 1000))
        tokens = [f"<special_{i}>" for i in range(vocab_size)]
        token_types = [3 if i < n_special else 1 for i in range(vocab_size)]
        special_by_str: dict[str, int] = {}
        for st in tk.get("special_tokens", []):
            rank = int(st["rank"])
            tstr = str(st.get("token_str", f"<special_{rank}>"))
            if 0 <= rank < vocab_size:
                tokens[rank] = tstr
                token_types[rank] = 3
                special_by_str.setdefault(tstr, rank)
        tok_map, merges = _build_tekken_bpe_vocab_and_merges(tk.get("vocab", []), n_special, vocab_size)
        for tid, tstr in tok_map.items():
            tokens[tid] = tstr
            token_types[tid] = 1

        unk_id = _extract_tok_id(cfg, "unk_token_id", special_by_str.get("<unk>", 0))
        bos_id = _extract_tok_id(cfg, "bos_token_id", special_by_str.get("<s>", 1))
        eos_id = _extract_tok_id(cfg, "eos_token_id", special_by_str.get("</s>", 2))
        pad_id = _extract_tok_id(
            cfg, "pad_token_id", _extract_tok_id(tok_cfg, "pad_token_id", special_by_str.get("<pad>", -1))
        )
        kvs.extend([
            ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
            ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "tekken"),
            ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
            ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)),
            ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, merges)),
            ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, bos_id),
            ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, eos_id),
            ("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, unk_id),
            ("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, True),
            ("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, False),
        ])
        if 0 <= pad_id < vocab_size:
            kvs.append(("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, pad_id))
        return kvs

    if tok_json_p.is_file():
        tj = json.loads(tok_json_p.read_text(encoding="utf-8"))
        model = tj.get("model", {})
        mtype = str(model.get("type", "BPE"))
        raw_vocab = model.get("vocab", {})

        tokens = [f"<unused_{i}>" for i in range(vocab_size)]
        scores = [0.0] * vocab_size
        token_types = [1] * vocab_size

        tok_to_id: dict[str, int] = {}
        if isinstance(raw_vocab, dict):
            for tok_str, tid in raw_vocab.items():
                i = int(tid)
                if 0 <= i < vocab_size:
                    tokens[i] = str(tok_str)
                    tok_to_id[str(tok_str)] = i
        elif isinstance(raw_vocab, list):
            for i, pair in enumerate(raw_vocab):
                if i < vocab_size and isinstance(pair, list) and len(pair) >= 2:
                    tokens[i] = str(pair[0])
                    scores[i] = float(pair[1])
                    tok_to_id[str(pair[0])] = i

        for at in tj.get("added_tokens", []):
            i = int(at["id"])
            if 0 <= i < vocab_size:
                c_str = str(at["content"])
                tokens[i] = c_str
                token_types[i] = 3 if at.get("special", False) else 4
                tok_to_id[c_str] = i

        def _tok_name_to_id(tcfg_obj: Mapping[str, Any], name_key: str) -> int:
            raw_v = tcfg_obj.get(name_key)
            if isinstance(raw_v, dict):
                raw_v = raw_v.get("content")
            if isinstance(raw_v, str) and raw_v in tok_to_id:
                return int(tok_to_id[raw_v])
            return -1

        ggml_model = "llama" if mtype.lower() == "unigram" else "gpt2"
        kvs.append(("tokenizer.ggml.model", GGUF_TYPE_STRING, ggml_model))
        kvs.append(("tokenizer.ggml.pre", GGUF_TYPE_STRING, default_pre))
        kvs.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)))
        if ggml_model == "llama":
            kvs.append(("tokenizer.ggml.scores", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, scores)))
        kvs.append(("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)))

        merges_raw = model.get("merges", [])
        if merges_raw:
            merges = [
                f"{m[0]} {m[1]}" if isinstance(m, list) else str(m)
                for m in merges_raw
            ]
            kvs.append(("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, merges)))

        bos_id = _extract_tok_id(tok_cfg, "bos_token_id", _tok_name_to_id(tok_cfg, "bos_token"))
        if bos_id < 0:
            bos_id = _extract_tok_id(cfg, "bos_token_id", -1)
        eos_id = _extract_tok_id(tok_cfg, "eos_token_id", _tok_name_to_id(tok_cfg, "eos_token"))
        if eos_id < 0:
            eos_id = _extract_tok_id(cfg, "eos_token_id", -1)
        pad_id = _extract_tok_id(tok_cfg, "pad_token_id", _tok_name_to_id(tok_cfg, "pad_token"))
        if pad_id < 0:
            pad_id = _extract_tok_id(cfg, "pad_token_id", -1)
        unk_id = _extract_tok_id(tok_cfg, "unk_token_id", _tok_name_to_id(tok_cfg, "unk_token"))
        if unk_id < 0:
            unk_id = _extract_tok_id(cfg, "unk_token_id", -1)
        if bos_id >= 0:
            kvs.append(("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, bos_id))
        if eos_id >= 0:
            kvs.append(("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, eos_id))
        if pad_id >= 0:
            kvs.append(("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, pad_id))
        if unk_id >= 0:
            kvs.append(("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, unk_id))
        if "add_bos_token" in tok_cfg:
            kvs.append(("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, bool(tok_cfg["add_bos_token"])))
        if "add_eos_token" in tok_cfg:
            kvs.append(("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, bool(tok_cfg["add_eos_token"])))
        if "clean_up_tokenization_spaces" in tok_cfg:
            kvs.append(("tokenizer.ggml.clean_spaces", GGUF_TYPE_BOOL, bool(tok_cfg["clean_up_tokenization_spaces"])))
        chat_tpl = tok_cfg.get("chat_template")
        if not (isinstance(chat_tpl, str) and chat_tpl):
            for ct_p in (tok_compat_dir / "chat_template.jinja", root / "chat_template.jinja"):
                if ct_p.is_file():
                    chat_tpl = ct_p.read_text(encoding="utf-8")
                    break
        if isinstance(chat_tpl, str) and chat_tpl:
            kvs.append(("tokenizer.chat_template", GGUF_TYPE_STRING, chat_tpl))
        return kvs

    # Fallback minimal tokenizer KVs when converting weight-only synthetic checkpoints:
    tokens = [f"<tok_{i}>" for i in range(vocab_size)]
    kvs.extend([
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, default_pre),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
    ])
    return kvs


# =============================================================================
# Unified VTQ Encoder Backend (GPU libvtq_enc.so OR Pure-NumPy CPU Reference)
# =============================================================================

class VTQEncoderBackend:
    """Encodes FP32/BF16/FP16/MXFP4 weight matrices into canonical VTQ 1.1 or XQ v4.0 (VXQ/ATXQ) bytes."""

    def __init__(
        self,
        lib_path: str | Path | None = None,
        gpu_ids: Sequence[int] = (0,),
        *,
        required_api: str | None = None,
    ) -> None:
        self.lib_path = Path(lib_path).resolve(strict=True) if lib_path else None
        self.gpu_ids = list(gpu_ids) if gpu_ids else [0]
        self._rr = 0
        self._lib: ctypes.CDLL | None = None
        self._has_vtq_api = False
        self._has_xq_api = False
        self._set_cuda_device: Callable[[int], None] | None = None
        if self.lib_path is not None:
            lib = ctypes.CDLL(str(self.lib_path))
            if hasattr(lib, "vtq128_encode_f32"):
                for fn_name in ("vtq128_encode_f32", "vtq128_encode_bf16", "vtq128_encode_f16"):
                    fn = getattr(lib, fn_name)
                    fn.argtypes = [
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
                        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                    ]
                    fn.restype = ctypes.c_int
                if hasattr(lib, "vtq128_encode_mxfp4"):
                    fn_mx = getattr(lib, "vtq128_encode_mxfp4")
                    fn_mx.argtypes = [
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int64, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                    ]
                    fn_mx.restype = ctypes.c_int
                self._has_vtq_api = True
            if hasattr(lib, "xq_encode_trellis_cuda"):
                fn_xq = lib.xq_encode_trellis_cuda
                fn_xq.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                ]
                fn_xq.restype = ctypes.c_int
                self._has_xq_api = True
                self._set_cuda_device = self._resolve_cuda_set_device(lib)
                if self._set_cuda_device is None and (len(self.gpu_ids) > 1 or any(g != 0 for g in self.gpu_ids)):
                    raise RuntimeError(
                        f"Requested CUDA gpu_ids={self.gpu_ids} for XQ native encoder, "
                        "but cudaSetDevice could not be resolved from cudart or torch.cuda."
                    )
            if not (self._has_vtq_api or self._has_xq_api):
                raise RuntimeError(f"Loaded library {self.lib_path} exports neither vtq128_encode_f32 nor xq_encode_trellis_cuda")
            self._lib = lib
        if required_api == "xq" and not self._has_xq_api:
            raise RuntimeError(
                f"Requested CUDA XQ encoding (--gpus), but '{self.lib_path}' does not export "
                "'xq_encode_trellis_cuda' (build libxq_enc.so or omit --gpus for CPU fallback)."
            )
        if required_api == "vtq" and not self._has_vtq_api:
            raise RuntimeError(
                f"Requested CUDA VTQ encoding (--gpus), but '{self.lib_path}' does not export "
                "'vtq128_encode_f32' (build libvtq_enc.so or omit --gpus for CPU fallback)."
            )

    @staticmethod
    def _resolve_cuda_set_device(lib: ctypes.CDLL) -> Callable[[int], None] | None:
        if hasattr(lib, "cudaSetDevice"):
            fn = lib.cudaSetDevice
            fn.argtypes = [ctypes.c_int]
            fn.restype = ctypes.c_int
            def _call_lib(gid: int) -> None:
                rc = int(fn(int(gid)))
                if rc != 0:
                    raise RuntimeError(f"cudaSetDevice({gid}) failed with rc={rc}")
            return _call_lib
        for rt_name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13", "cudart64_12.dll", "cudart64_13.dll"):
            try:
                rt = ctypes.CDLL(rt_name)
                if hasattr(rt, "cudaSetDevice"):
                    fn = rt.cudaSetDevice
                    fn.argtypes = [ctypes.c_int]
                    fn.restype = ctypes.c_int
                    def _call_rt(gid: int, _fn=fn) -> None:
                        rc = int(_fn(int(gid)))
                        if rc != 0:
                            raise RuntimeError(f"cudaSetDevice({gid}) failed with rc={rc}")
                    return _call_rt
            except OSError:
                continue
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                return lambda gid: torch.cuda.set_device(int(gid))
        except Exception:
            pass
        return None

    @property
    def is_gpu(self) -> bool:
        return self._lib is not None

    def _next_gpu(self) -> int:
        gid = self.gpu_ids[self._rr % len(self.gpu_ids)]
        self._rr += 1
        return gid

    def encode_xq_trellis_f32(self, arr_f32: np.ndarray, ggml_type: int, *, beam: int | None = None) -> tuple[bytes, float]:
        from xq import codecs as xq_codecs  # lazy import avoids cycle with xq.forge.pipeline

        if beam is None:
            beam = int(os.environ.get("XQ_CPU_BEAM", "32"))
        if ggml_type in VXQ_ALL_TIER_IDS:
            family_id, family_name, tier_idx = 0, "VXQ", int(ggml_type) - 80
        elif ggml_type in ATXQ_ALL_TIER_IDS:
            family_id, family_name, tier_idx = 1, "ATXQ", int(ggml_type) - 96
        else:
            raise ValueError(f"Expected VXQ (80..92) or ATXQ (96..108) type, got {ggml_type}")
        x = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if x.ndim < 2 or (x.shape[-1] % 128) != 0:
            raise ValueError(f"XQ {family_name} requires ndim>=2 and K%128==0, got shape {x.shape}")
        m_rows = int(math.prod(x.shape[:-1]))
        k_cols = int(x.shape[-1])
        x2d = x.reshape(m_rows, k_cols)
        n_blocks = m_rows * (k_cols // 128)
        bb = TIER_META[ggml_type][2]

        if self._lib is not None and self._has_xq_api:
            gid = self._next_gpu()
            if self._set_cuda_device is not None:
                self._set_cuda_device(gid)
            out = np.empty(n_blocks * bb, dtype=np.uint8)
            # Chunk rows so GPU peak buffer stays <= ~256 MiB even on 3D MoE tensors (`256*512 x 2048`)!
            max_chunk_rows = max(1, (64 * 1024 * 1024) // max(1, k_cols * 4))
            row_stride_out = (k_cols // 128) * bb
            for r0 in range(0, m_rows, max_chunk_rows):
                r1 = min(m_rows, r0 + max_chunk_rows)
                sub_x = np.ascontiguousarray(x2d[r0:r1], dtype=np.float32)
                sub_out = out[r0 * row_stride_out : r1 * row_stride_out]
                rc = self._lib.xq_encode_trellis_cuda(
                    sub_x.ctypes.data, r1 - r0, k_cols, tier_idx, family_id,
                    xq_codecs.SCALE_BLK128_F16, None, 128, sub_out.ctypes.data,
                )
                if rc != 0:
                    raise RuntimeError(f"xq_encode_trellis_cuda failed with rc={rc}")
            # Estimate SQNR cleanly on a small row sample (or exact for small tensors):
            sample_m = min(m_rows, 8)
            sample_blob = out[: sample_m * (k_cols // 128) * bb].tobytes()
            rec = xq_codecs.decode_trellis_matrix(
                sample_blob, sample_m, k_cols, tier_idx,
                family=family_name, scale_mode=xq_codecs.SCALE_BLK128_F16, rot_in=128,
            )
            sig = float(np.sum(x2d[:sample_m].astype(np.float64) ** 2))
            err = float(np.sum((x2d[:sample_m].astype(np.float64) - rec.astype(np.float64)) ** 2))
            sqnr_db = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
            return out.tobytes(), float(sqnr_db)

        blob, _ = xq_codecs.encode_trellis_matrix(
            x2d, tier_idx, family=family_name, scale_mode=xq_codecs.SCALE_BLK128_F16, rot_in=128, beam=beam
        )
        rec = xq_codecs.decode_trellis_matrix(
            blob, m_rows, k_cols, tier_idx, family=family_name, scale_mode=xq_codecs.SCALE_BLK128_F16, rot_in=128
        )
        sig = float(np.sum(x2d.astype(np.float64) ** 2))
        err = float(np.sum((x2d.astype(np.float64) - rec.astype(np.float64)) ** 2))
        sqnr_db = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
        return bytes(blob), float(sqnr_db)

    def encode_vtq_f32(self, arr_f32: np.ndarray, vtq_type: int) -> tuple[bytes, float]:
        if vtq_type in VXQ_ALL_TIER_IDS or vtq_type in ATXQ_ALL_TIER_IDS:
            return self.encode_xq_trellis_f32(arr_f32, vtq_type)
        if vtq_type not in VTQ_TIER_IDS:
            raise ValueError(f"Expected VTQ (64..69), VXQ (80..92), or ATXQ (96..108) type, got {vtq_type}")
        x = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if x.ndim < 2 or (x.shape[-1] % 128) != 0:
            raise ValueError(f"VTQ requires ndim>=2 and K%128==0, got shape {x.shape}")
        m_rows = int(math.prod(x.shape[:-1]))
        k_cols = int(x.shape[-1])
        x2d = x.reshape(m_rows, k_cols)
        n_blocks = m_rows * (k_cols // 128)
        bb = TIER_META[vtq_type][2]

        if self._lib is not None and self._has_vtq_api:
            out = np.empty(n_blocks * bb, dtype=np.uint8)
            sqnr = ctypes.c_double(0.0)
            rc = self._lib.vtq128_encode_f32(
                self._next_gpu(), vtq_type, x2d.ctypes.data, n_blocks, out.ctypes.data, ctypes.byref(sqnr)
            )
            if rc != 0:
                raise RuntimeError(f"vtq128_encode_f32 failed with rc={rc}")
            return out.tobytes(), float(sqnr.value)

        # Pure-NumPy bit-exact Layer-1 canonical reference encoder (`python/vtq_codec.py`):
        blob, rec_mat = vtq_codec.encode_canonical_vtq(x2d, vtq_type)
        sig = float(np.sum(x2d.astype(np.float64) ** 2))
        err = float(np.sum((x2d.astype(np.float64) - rec_mat.astype(np.float64)) ** 2))
        sqnr_db = (10.0 * math.log10(sig / err)) if (sig > 1e-30 and err > 1e-30) else 99.0
        return bytes(blob), float(sqnr_db)

    def encode_vtq_mxfp4(
        self, packed_u8: np.ndarray, scales_u8: np.ndarray, vtq_type: int
    ) -> tuple[bytes, float]:
        if vtq_type not in STREAM_TRELLIS_TIER_IDS:
            raise ValueError(f"Expected VTQ/VXQ/ATXQ tier id, got {vtq_type}")
        p = np.ascontiguousarray(
            packed_u8.view(np.uint8) if packed_u8.dtype == np.int8 else packed_u8,
            dtype=np.uint8,
        )
        s = np.ascontiguousarray(scales_u8, dtype=np.uint8)
        if p.ndim < 2:
            raise ValueError(f"MXFP4 packed tensor must have ndim>=2, got shape {p.shape}")
        k_cols = p.shape[-1] * 2
        if k_cols % 128 != 0:
            raise ValueError(f"MXFP4->VTQ requires K%128==0, got K={k_cols}")
        expected_sc_shape = p.shape[:-1] + (p.shape[-1] // 16,)
        if s.shape != expected_sc_shape:
            raise ValueError(
                f"MXFP4 scales shape {s.shape} != expected {expected_sc_shape} for packed shape {p.shape}"
            )
        if vtq_type in VTQ_TIER_IDS and self._lib is not None and self._has_vtq_api and hasattr(self._lib, "vtq128_encode_mxfp4"):
            n_blocks = int(math.prod(p.shape[:-1])) * (k_cols // 128)
            bb = TIER_META[vtq_type][2]
            out = np.empty(n_blocks * bb, dtype=np.uint8)
            sqnr = ctypes.c_double(0.0)
            rc = self._lib.vtq128_encode_mxfp4(
                self._next_gpu(), vtq_type, p.ctypes.data, s.ctypes.data,
                n_blocks, out.ctypes.data, ctypes.byref(sqnr),
            )
            if rc != 0:
                raise RuntimeError(f"vtq128_encode_mxfp4 failed with rc={rc}")
            return out.tobytes(), float(sqnr.value)
        return self.encode_vtq_f32(dequant_mxfp4_to_f32(p, s), vtq_type)

    def encode_tensor(self, arr: np.ndarray, ggml_type: int) -> tuple[bytes, float]:
        """Encode array into target GGUF dtype (`F32`, `F16`, `BF16`, `I32`, `Q8_0`, `MXFP4`, `GGML_NVFP4`, `MXFP8`, `VTQ`, `VXQ`, `ATXQ`)."""
        if ggml_type == GGML_TYPE_I32:
            return np.ascontiguousarray(arr, dtype="<i4").tobytes(), 99.0
        if ggml_type == GGML_TYPE_F32:
            return np.ascontiguousarray(arr, dtype="<f4").tobytes(), 99.0
        if ggml_type == GGML_TYPE_F16:
            return np.ascontiguousarray(arr, dtype="<f2").tobytes(), 68.0
        if ggml_type == GGML_TYPE_BF16:
            return f32_to_bf16_u16(arr).astype("<u2").tobytes(), 55.0
        if ggml_type == GGML_TYPE_Q8_0:
            return quantize_q8_0(arr)
        if ggml_type == GGML_TYPE_MXFP4:
            return quantize_ggml_mxfp4(arr)
        if ggml_type == GGML_TYPE_GGML_NVFP4:
            return quantize_ggml_nvfp4(arr)
        if ggml_type == GGML_TYPE_MXFP8:
            return quantize_ggml_mxfp8(arr)
        if ggml_type in STREAM_TRELLIS_TIER_IDS:
            return self.encode_vtq_f32(arr, ggml_type)
        raise ValueError(f"Unsupported target ggml_type={ggml_type} ({ggml_type_name(ggml_type)})")
