#!/usr/bin/env python3
"""VTQ 1.0 / 1.1 Clean-Room Reference Encoder, Bitstream Packer/Decoder, Imatrix, Knapsack & LDLQ Suite.

Implements both layers of the VTQ wire specification (GGUF band 64..69: VTQ_T2 .. VTQ_T5, 100% wire-compatible):
  - Layer 1: Canonical 128-element row-major GGUF disk blocks (34..82 B, all-topology sliceable)
  - Layer 2: Pre-Swizzled [M=8 x K=128] Volta Quadpair Super-Tiles (272..656 B, 16B/64B aligned)
  - Multi-scale grid + 2-pass monotonic least-squares FP16 scale solver (VTQ 1.0)
  - VTQ 1.1 Activation-Importance (--imatrix) Kronecker-Hadamard R_64 top-M parity-codebook & G_16^-1 BCD solver
  - VTQ 1.1 Sensitivity-Guided Pareto-Optimal Mixed-Tier Knapsack Bit Allocator (--knapsack / --target-bpw)
  - Block-32 Cholesky LDLQ Hessian error-feedback encoder for full-Hessian calibration
  - 0x6000 exact Direct-HMMA FP16 byte reconstruction (zero centre residual)

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import time
import numpy as np

VTQ_T2   = 64
VTQ_T2P5 = 65
VTQ_T3   = 66
VTQ_T3P5 = 67
VTQ_T4   = 68
VTQ_T5   = 69

ALL_TYPES = (VTQ_T2, VTQ_T2P5, VTQ_T3, VTQ_T3P5, VTQ_T4, VTQ_T5)

BLOCK_BYTES = {
    VTQ_T2:   34,   # 2.125 bpw
    VTQ_T2P5: 42,   # 2.625 bpw
    VTQ_T3:   50,   # 3.125 bpw
    VTQ_T3P5: 58,   # 3.625 bpw
    VTQ_T4:   66,   # 4.125 bpw
    VTQ_T5:   82,   # 5.125 bpw
}

TILE_BYTES = {k: 8 * v for k, v in BLOCK_BYTES.items()}

FORMAT_NAMES = {
    VTQ_T2:   "VTQ_T2",
    VTQ_T2P5: "VTQ_T2P5",
    VTQ_T3:   "VTQ_T3",
    VTQ_T3P5: "VTQ_T3P5",
    VTQ_T4:   "VTQ_T4",
    VTQ_T5:   "VTQ_T5",
}

TIER_VMAX = {
    VTQ_T2:   40.5,
    VTQ_T2P5: 45.5,
    VTQ_T3:   51.0,
    VTQ_T3P5: 56.0,
    VTQ_T4:   58.0,
    VTQ_T5:   61.5,
}

# Normative 0x6000 byte tables (exact match to include/vtq/vtq.h): v = 0.5 * (m - 128)
B2_M = np.array([
    [0x46, 0x6C, 0x87, 0xA4], [0x5C, 0x79, 0x94, 0xBA],
    [0x3F, 0x69, 0x87, 0xA9], [0x57, 0x79, 0x97, 0xC1],
    [0x37, 0x66, 0x88, 0xAE], [0x52, 0x78, 0x9A, 0xC9],
    [0x2F, 0x63, 0x89, 0xB3], [0x4D, 0x77, 0x9D, 0xD1],
], dtype=np.uint8)

B3_M = np.array([
    [0x35, 0x53, 0x66, 0x75, 0x84, 0x92, 0xA3, 0xB9], [0x47, 0x5D, 0x6E, 0x7C, 0x8B, 0x9A, 0xAD, 0xCB],
    [0x2D, 0x4E, 0x63, 0x74, 0x84, 0x94, 0xA7, 0xC0], [0x40, 0x59, 0x6C, 0x7C, 0x8C, 0x9D, 0xB2, 0xD3],
    [0x24, 0x49, 0x60, 0x73, 0x84, 0x97, 0xAB, 0xC6], [0x3A, 0x55, 0x69, 0x7C, 0x8D, 0xA0, 0xB7, 0xDC],
    [0x1A, 0x43, 0x5C, 0x71, 0x85, 0x99, 0xAF, 0xCE], [0x32, 0x51, 0x67, 0x7B, 0x8F, 0xA4, 0xBD, 0xE6],
], dtype=np.uint8)

B4_M = np.array([
    [0x29, 0x41, 0x50, 0x5B, 0x64, 0x6C, 0x74, 0x7B, 0x82, 0x89, 0x90, 0x98, 0xA1, 0xAB, 0xB7, 0xC8],
    [0x38, 0x49, 0x55, 0x5F, 0x68, 0x70, 0x77, 0x7E, 0x85, 0x8C, 0x94, 0x9C, 0xA5, 0xB0, 0xBF, 0xD7],
    [0x20, 0x3B, 0x4A, 0x57, 0x61, 0x6A, 0x72, 0x7A, 0x82, 0x8A, 0x92, 0x9B, 0xA4, 0xAF, 0xBD, 0xD0],
    [0x30, 0x43, 0x51, 0x5C, 0x65, 0x6E, 0x76, 0x7E, 0x86, 0x8E, 0x96, 0x9F, 0xA9, 0xB6, 0xC5, 0xE0],
    [0x17, 0x34, 0x45, 0x52, 0x5E, 0x68, 0x71, 0x7A, 0x82, 0x8B, 0x94, 0x9D, 0xA8, 0xB4, 0xC3, 0xD8],
    [0x28, 0x3D, 0x4C, 0x58, 0x63, 0x6C, 0x75, 0x7E, 0x86, 0x8F, 0x98, 0xA2, 0xAE, 0xBB, 0xCC, 0xE9],
    [0x0C, 0x2C, 0x3F, 0x4E, 0x5A, 0x65, 0x6F, 0x79, 0x82, 0x8C, 0x95, 0xA0, 0xAC, 0xB9, 0xC9, 0xE1],
    [0x1F, 0x37, 0x47, 0x54, 0x60, 0x6B, 0x74, 0x7E, 0x87, 0x91, 0x9B, 0xA6, 0xB2, 0xC1, 0xD4, 0xF4],
], dtype=np.uint8)

B5_M = np.array([
    [0x21, 0x34, 0x3F, 0x48, 0x4F, 0x55, 0x5A, 0x5F, 0x63, 0x67, 0x6B, 0x6F, 0x73, 0x76, 0x7A, 0x7D, 0x81, 0x84, 0x88, 0x8B, 0x8F, 0x93, 0x97, 0x9B, 0x9F, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC6, 0xD3],
    [0x2D, 0x3A, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x61, 0x65, 0x69, 0x6D, 0x71, 0x75, 0x78, 0x7C, 0x7F, 0x83, 0x86, 0x8A, 0x8D, 0x91, 0x95, 0x99, 0x9D, 0xA1, 0xA6, 0xAB, 0xB1, 0xB8, 0xC1, 0xCC, 0xDF],
    [0x18, 0x2D, 0x39, 0x42, 0x4A, 0x51, 0x56, 0x5C, 0x61, 0x65, 0x69, 0x6E, 0x72, 0x75, 0x79, 0x7D, 0x81, 0x85, 0x89, 0x8C, 0x90, 0x95, 0x99, 0x9D, 0xA2, 0xA7, 0xAC, 0xB3, 0xBA, 0xC2, 0xCC, 0xDB],
    [0x25, 0x34, 0x3E, 0x46, 0x4D, 0x54, 0x59, 0x5E, 0x63, 0x67, 0x6B, 0x70, 0x74, 0x77, 0x7B, 0x7F, 0x83, 0x87, 0x8B, 0x8E, 0x92, 0x97, 0x9B, 0x9F, 0xA4, 0xAA, 0xAF, 0xB6, 0xBE, 0xC7, 0xD3, 0xE8],
    [0x0F, 0x26, 0x33, 0x3D, 0x45, 0x4C, 0x53, 0x58, 0x5E, 0x63, 0x67, 0x6C, 0x70, 0x75, 0x79, 0x7D, 0x81, 0x85, 0x89, 0x8E, 0x92, 0x96, 0x9B, 0xA0, 0xA5, 0xAA, 0xB0, 0xB7, 0xBF, 0xC8, 0xD3, 0xE3],
    [0x1D, 0x2D, 0x38, 0x41, 0x49, 0x50, 0x56, 0x5B, 0x60, 0x65, 0x6A, 0x6E, 0x72, 0x77, 0x7B, 0x7F, 0x83, 0x87, 0x8B, 0x90, 0x94, 0x99, 0x9D, 0xA2, 0xA8, 0xAD, 0xB4, 0xBB, 0xC3, 0xCD, 0xDA, 0xF1],
    [0x05, 0x1E, 0x2C, 0x37, 0x40, 0x48, 0x4F, 0x55, 0x5B, 0x60, 0x65, 0x6A, 0x6F, 0x73, 0x78, 0x7D, 0x81, 0x86, 0x8A, 0x8F, 0x94, 0x98, 0x9D, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC4, 0xCE, 0xDB, 0xEC],
    [0x14, 0x25, 0x32, 0x3C, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x63, 0x68, 0x6C, 0x71, 0x76, 0x7A, 0x7F, 0x83, 0x88, 0x8D, 0x91, 0x96, 0x9B, 0xA0, 0xA5, 0xAB, 0xB1, 0xB8, 0xC0, 0xC9, 0xD4, 0xE2, 0xFB],
], dtype=np.uint8)

TABLES_F32 = {
    2: 0.5 * (B2_M.astype(np.float32) - 128.0),
    3: 0.5 * (B3_M.astype(np.float32) - 128.0),
    4: 0.5 * (B4_M.astype(np.float32) - 128.0),
    5: 0.5 * (B5_M.astype(np.float32) - 128.0),
}

TABLES_U8 = {2: B2_M, 3: B3_M, 4: B4_M, 5: B5_M}

SIGN64 = np.array(
    [-1.0 if ((w >> b) & 1) else 1.0 for w in (0xD4B26E19, 0x71E8A34D) for b in range(32)],
    dtype=np.float32,
)
SIGN64_F64 = SIGN64.astype(np.float64)

# Column permutation inside a 128-element block for sequential slices q=0..3, steps st=0..3:
STEP_COLS_128 = np.array(
    [(16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2)) for q in range(4) for st in range(4)],
    dtype=np.int32,
)  # shape (16,), each is base col of 8 weights
PERM_128 = np.concatenate([np.arange(c, c + 8, dtype=np.int32) for c in STEP_COLS_128])
INV_PERM_128 = np.argsort(PERM_128).astype(np.int32)

# Unnormalized 8x8 and 16x16 Sylvester Hadamard matrices for exact Kronecker-Hadamard R_64 block-Hessian diagonalization:
H8_MAT = np.array([[1.0]], dtype=np.float32)
for _h_step in range(3):
    H8_MAT = np.block([[H8_MAT, H8_MAT], [H8_MAT, -H8_MAT]]).astype(np.float32)
H16_MAT = np.block([[H8_MAT, H8_MAT], [H8_MAT, -H8_MAT]]).astype(np.float32)

# Parity-preserving 6-tail-coordinate flip masks sorted by Hamming weight:
#   EVEN_BITS_6[0..15] = 0-flip (1) + all 15 double-flips; [16..31] = 15 quad-flips + 6-flip
#   ODD_BITS_6[0..5]   = all 6 single-flips;               [6..25]  = all 20 triple-flips; [26..31] = 6 quintuple-flips
_EVEN_MASKS_6 = np.array(
    sorted([m for m in range(64) if bin(m).count("1") % 2 == 0], key=lambda m: (bin(m).count("1"), m)),
    dtype=np.uint8,
)
_ODD_MASKS_6 = np.array(
    sorted([m for m in range(64) if bin(m).count("1") % 2 == 1], key=lambda m: (bin(m).count("1"), m)),
    dtype=np.uint8,
)
EVEN_BITS_6 = ((_EVEN_MASKS_6[:, None] >> np.arange(6, dtype=np.uint8)[None, :]) & 1).astype(bool)
ODD_BITS_6 = ((_ODD_MASKS_6[:, None] >> np.arange(6, dtype=np.uint8)[None, :]) & 1).astype(bool)


def lane_row(lane: int) -> int:
    return (lane & 3) + 4 * (lane >> 4)


def lane_qp(lane: int) -> int:
    return (lane >> 2) & 3


def make_lane(row_j: int, qp_q: int) -> int:
    return ((row_j >> 2) << 4) | (qp_q << 2) | (row_j & 3)


def rot64_fwd(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = (x.reshape(-1, 64) * SIGN64[None, :]).copy()
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return (y.reshape(orig) * 0.125).astype(np.float32)


def rot64_fwd_f64(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = (np.asarray(x, dtype=np.float64).reshape(-1, 64) * SIGN64_F64[None, :]).copy()
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return y.reshape(orig) * 0.125


def rot64_inv(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = x.reshape(-1, 64).copy()
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return ((y.reshape(-1, 64) * 0.125) * SIGN64[None, :]).reshape(orig).astype(np.float32)


def tier_bits(vtype: int) -> tuple[int, int]:
    if vtype == VTQ_T2:   return (2, 2)
    if vtype == VTQ_T2P5: return (3, 2)
    if vtype == VTQ_T3:   return (3, 3)
    if vtype == VTQ_T3P5: return (4, 3)
    if vtype == VTQ_T4:   return (4, 4)
    if vtype == VTQ_T5:   return (5, 5)
    raise ValueError(f"Unknown VTQ type {vtype}")


def f32_to_f16_subnormal_safe(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).copy()
    nz = (arr != 0.0) & np.isfinite(arr)
    min_sub = np.float32(5.9604644775390625e-8)
    small = nz & (np.abs(arr) < min_sub)
    arr[small] = np.copysign(min_sub, arr[small])
    arr = np.clip(arr, -65504.0, 65504.0)
    arr[~np.isfinite(arr)] = 0.0
    return arr.astype(np.float16)


def _step_4out_closed_form(
    x8: np.ndarray, L_hi: np.ndarray, L_lo: np.ndarray, w8: np.ndarray | None = None
):
    """Exact Conway-Sloane closed-form solver for all 4 outgoing states (u0&1) + 2*(u1&1)."""
    n = x8.shape[0]
    e_hi = (x8[:, :4, None] - L_hi[None, None, :]) ** 2
    e_lo = (x8[:, 4:, None] - L_lo[None, None, :]) ** 2
    if w8 is not None:
        e_hi = e_hi * w8[:, :4, None]
        e_lo = e_lo * w8[:, 4:, None]

    ie_h = np.argmin(e_hi[:, :, 0::2], axis=2) * 2
    io_h = np.argmin(e_hi[:, :, 1::2], axis=2) * 2 + 1
    ie_l = np.argmin(e_lo[:, :, 0::2], axis=2) * 2
    io_l = np.argmin(e_lo[:, :, 1::2], axis=2) * 2 + 1

    rr = np.arange(n)[:, None]
    c4 = np.arange(4)[None, :]
    ie = np.concatenate([ie_h, ie_l], axis=1)
    io = np.concatenate([io_h, io_l], axis=1)
    de = np.concatenate([e_hi[rr, c4, ie_h], e_lo[rr, c4, ie_l]], axis=1)
    do = np.concatenate([e_hi[rr, c4, io_h], e_lo[rr, c4, io_l]], axis=1)

    pick_o_tail = do[:, 2:] < de[:, 2:]
    u_tail_best = np.where(pick_o_tail, io[:, 2:], ie[:, 2:])
    u_tail_alt  = np.where(pick_o_tail, ie[:, 2:], io[:, 2:])
    d_tail_best = np.where(pick_o_tail, do[:, 2:], de[:, 2:])
    d_tail_alt  = np.where(pick_o_tail, de[:, 2:], do[:, 2:])
    tail_par    = np.sum(u_tail_best, axis=1) & 1
    tail_sum_d  = np.sum(d_tail_best, axis=1)
    delta_tail  = d_tail_alt - d_tail_best
    fix_col     = np.argmin(delta_tail, axis=1)
    min_pen     = delta_tail[np.arange(n), fix_col]

    errs = np.zeros((n, 4), dtype=np.float32)
    us   = np.zeros((n, 4, 8), dtype=np.uint8)
    ys   = np.zeros((n, 4, 8), dtype=np.float32)

    for out_s in range(4):
        p0 = out_s & 1
        p1 = (out_s >> 1) & 1
        u0 = io[:, 0] if p0 else ie[:, 0]
        u1 = io[:, 1] if p1 else ie[:, 1]
        d01 = (do[:, 0] if p0 else de[:, 0]) + (do[:, 1] if p1 else de[:, 1])
        mismatch = (tail_par != (p0 ^ p1))
        errs[:, out_s] = d01 + tail_sum_d + np.where(mismatch, min_pen, 0.0)
        ut = u_tail_best.copy()
        if np.any(mismatch):
            mr = np.nonzero(mismatch)[0]
            ut[mr, fix_col[mr]] = u_tail_alt[mr, fix_col[mr]]
        u_all = np.concatenate([u0[:, None], u1[:, None], ut], axis=1).astype(np.uint8)
        us[:, out_s, :] = u_all
        ys[:, out_s, :4] = L_hi[u_all[:, :4]]
        ys[:, out_s, 4:] = L_lo[u_all[:, 4:]]
    return errs, us, ys


def _viterbi4_lanes(
    x_lanes: np.ndarray, b_hi: int, b_lo: int, w_lanes: np.ndarray | None = None
):
    """Exact 4-step, 4-state Viterbi over (N_lanes, 4, 8) scaled lane slices (vectorized across all 8 banks)."""
    n = x_lanes.shape[0]
    T_hi = TABLES_F32[b_hi]
    T_lo = TABLES_F32[b_lo]

    dp = np.full((n, 4), 1e30, dtype=np.float32)
    dp[:, 0] = 0.0
    bp_prev = np.zeros((n, 4, 4), dtype=np.int32)
    bp_c    = np.zeros((n, 4, 4), dtype=np.uint8)
    bp_u    = np.zeros((n, 4, 4, 8), dtype=np.uint8)
    bp_y    = np.zeros((n, 4, 4, 8), dtype=np.float32)

    ar = np.arange(n)
    b_idx3 = np.arange(8)[None, :, None]

    for st in range(4):
        xt = x_lanes[:, st, :]
        e_hi = (xt[:, None, :4, None] - T_hi[None, :, None, :]) ** 2
        e_lo = (xt[:, None, 4:, None] - T_lo[None, :, None, :]) ** 2
        if w_lanes is not None:
            wt = w_lanes[:, st, :]
            e_hi = e_hi * wt[:, None, :4, None]
            e_lo = e_lo * wt[:, None, 4:, None]

        ie_h = np.argmin(e_hi[:, :, :, 0::2], axis=3) * 2
        io_h = np.argmin(e_hi[:, :, :, 1::2], axis=3) * 2 + 1
        ie_l = np.argmin(e_lo[:, :, :, 0::2], axis=3) * 2
        io_l = np.argmin(e_lo[:, :, :, 1::2], axis=3) * 2 + 1

        ie = np.concatenate([ie_h, ie_l], axis=2).astype(np.uint8)
        io = np.concatenate([io_h, io_l], axis=2).astype(np.uint8)
        de = np.concatenate(
            [
                np.take_along_axis(e_hi, ie_h[..., None], axis=3)[..., 0],
                np.take_along_axis(e_lo, ie_l[..., None], axis=3)[..., 0],
            ],
            axis=2,
        )
        do = np.concatenate(
            [
                np.take_along_axis(e_hi, io_h[..., None], axis=3)[..., 0],
                np.take_along_axis(e_lo, io_l[..., None], axis=3)[..., 0],
            ],
            axis=2,
        )

        pick_o_tail = do[:, :, 2:] < de[:, :, 2:]
        u_tail_best = np.where(pick_o_tail, io[:, :, 2:], ie[:, :, 2:])
        u_tail_alt  = np.where(pick_o_tail, ie[:, :, 2:], io[:, :, 2:])
        d_tail_best = np.where(pick_o_tail, do[:, :, 2:], de[:, :, 2:])
        d_tail_alt  = np.where(pick_o_tail, de[:, :, 2:], do[:, :, 2:])
        tail_par    = np.sum(u_tail_best, axis=2) & 1
        tail_sum_d  = np.sum(d_tail_best, axis=2)
        delta_tail  = d_tail_alt - d_tail_best
        fix_col     = np.argmin(delta_tail, axis=2)
        min_pen     = np.take_along_axis(delta_tail, fix_col[..., None], axis=2)[..., 0]

        bank_errs = np.empty((n, 8, 4), dtype=np.float32)
        bank_us   = np.empty((n, 8, 4, 8), dtype=np.uint8)

        for out_s in range(4):
            p0 = out_s & 1
            p1 = (out_s >> 1) & 1
            u0 = io[:, :, 0] if p0 else ie[:, :, 0]
            u1 = io[:, :, 1] if p1 else ie[:, :, 1]
            d01 = (do[:, :, 0] if p0 else de[:, :, 0]) + (do[:, :, 1] if p1 else de[:, :, 1])
            mismatch = tail_par != (p0 ^ p1)
            bank_errs[:, :, out_s] = d01 + tail_sum_d + np.where(mismatch, min_pen, 0.0)
            ut = u_tail_best.copy()
            if np.any(mismatch):
                mn, mb = np.nonzero(mismatch)
                fc = fix_col[mn, mb]
                ut[mn, mb, fc] = u_tail_alt[mn, mb, fc]
            bank_us[:, :, out_s, 0] = u0
            bank_us[:, :, out_s, 1] = u1
            bank_us[:, :, out_s, 2:] = ut

        e0 = bank_errs[:, 0::2, :]
        e1 = bank_errs[:, 1::2, :]
        win1 = e1 < e0
        cand_cost = dp[:, :, None] + np.where(win1, e1, e0)
        cand_c    = win1.astype(np.uint8)
        cand_u    = np.where(win1[..., None], bank_us[:, 1::2], bank_us[:, 0::2])

        best_in = np.argmin(cand_cost, axis=1)
        nn = ar[:, None]
        oo = np.arange(4)[None, :]
        dp = cand_cost[nn, best_in, oo]
        bp_prev[:, st, :] = best_in
        bp_c[:, st, :]    = cand_c[nn, best_in, oo]
        win_u = cand_u[nn, best_in, oo, :]
        bp_u[:, st, :, :] = win_u
        win_bank = (best_in * 2 + bp_c[:, st, :])[:, :, None]
        bp_y[:, st, :, :4] = T_hi[win_bank, win_u[:, :, :4]]
        bp_y[:, st, :, 4:] = T_lo[win_bank, win_u[:, :, 4:]]

    cur_s = np.argmin(dp, axis=1)
    c_out = np.zeros((n, 4), dtype=np.uint8)
    u_out = np.zeros((n, 4, 8), dtype=np.uint8)
    y_out = np.zeros((n, 4, 8), dtype=np.float32)
    for st in range(3, -1, -1):
        c_out[:, st]    = bp_c[ar, st, cur_s]
        u_out[:, st, :] = bp_u[ar, st, cur_s, :]
        y_out[:, st, :] = bp_y[ar, st, cur_s, :]
        cur_s           = bp_prev[ar, st, cur_s]
    return c_out, u_out, y_out


def _pack_canonical_block(vtype: int, d_f16: np.float16, c_4x4: np.ndarray, u_4x4x8: np.ndarray) -> bytes:
    """Pack one canonical 128-element GGUF block (34..82 B, exact match to include/vtq/vtq.h Layer 1)."""
    bb = BLOCK_BYTES[vtype]
    out = bytearray(bb)
    out[0:2] = np.asarray(d_f16, dtype="<f2").tobytes()
    pay = memoryview(out)[2:]

    for q in range(4):
        if vtype == VTQ_T2:
            for st in range(4):
                c = int(c_4x4[q, st]) & 1
                u = [int(x) & 3 for x in u_4x4x8[q, st]]
                w16 = (c | (u[0] << 1) | (u[1] << 3) | (u[2] << 5) | (u[3] << 7)
                       | (u[4] << 9) | (u[5] << 11) | (u[6] << 13) | (((u[7] >> 1) & 1) << 15))
                struct.pack_into("<H", pay, q * 8 + 2 * st, w16)
        elif vtype == VTQ_T2P5:
            hi16 = 0
            for st in range(4):
                c = int(c_4x4[q, st]) & 1
                u = [int(x) for x in u_4x4x8[q, st]]
                w16 = (c | ((u[0] & 3) << 1) | ((u[1] & 3) << 3) | ((u[2] & 3) << 5) | ((u[3] & 3) << 7)
                       | ((u[4] & 3) << 9) | ((u[5] & 3) << 11) | ((u[6] & 3) << 13) | (((u[7] >> 1) & 1) << 15))
                struct.pack_into("<H", pay, q * 8 + 2 * st, w16)
                nib = ((u[0] >> 2) & 1) | (((u[1] >> 2) & 1) << 1) | (((u[2] >> 2) & 1) << 2) | (((u[3] >> 2) & 1) << 3)
                hi16 |= (nib << (4 * st))
            struct.pack_into("<H", pay, 32 + q * 2, hi16)
        elif vtype == VTQ_T3:
            hi32 = 0
            for st in range(4):
                c = int(c_4x4[q, st]) & 1
                u = [int(x) & 7 for x in u_4x4x8[q, st]]
                w24 = (c | (u[0] << 1) | (u[1] << 4) | (u[2] << 7) | (u[3] << 10)
                       | (u[4] << 13) | (u[5] << 16) | (u[6] << 19) | (((u[7] >> 1) & 3) << 22))
                struct.pack_into("<H", pay, q * 8 + 2 * st, w24 & 0xFFFF)
                hi32 |= ((w24 >> 16) & 0xFF) << (8 * st)
            struct.pack_into("<I", pay, 32 + q * 4, hi32)
        elif vtype == VTQ_T3P5:
            mid32 = 0
            hi16 = 0
            for st in range(4):
                c = int(c_4x4[q, st]) & 1
                u = [int(x) for x in u_4x4x8[q, st]]
                w24 = (c | ((u[0] & 7) << 1) | ((u[1] & 7) << 4) | ((u[2] & 7) << 7) | ((u[3] & 7) << 10)
                       | ((u[4] & 7) << 13) | ((u[5] & 7) << 16) | ((u[6] & 7) << 19) | (((u[7] >> 1) & 3) << 22))
                struct.pack_into("<H", pay, q * 8 + 2 * st, w24 & 0xFFFF)
                mid32 |= ((w24 >> 16) & 0xFF) << (8 * st)
                nib = ((u[0] >> 3) & 1) | (((u[1] >> 3) & 1) << 1) | (((u[2] >> 3) & 1) << 2) | (((u[3] >> 3) & 1) << 3)
                hi16 |= (nib << (4 * st))
            struct.pack_into("<I", pay, 32 + q * 4, mid32)
            struct.pack_into("<H", pay, 48 + q * 2, hi16)
        elif vtype == VTQ_T4:
            for st in range(4):
                c = int(c_4x4[q, st]) & 1
                u = [int(x) & 15 for x in u_4x4x8[q, st]]
                w32 = (c | (u[0] << 1) | (u[1] << 5) | (u[2] << 9) | (u[3] << 13)
                       | (u[4] << 17) | (u[5] << 21) | (u[6] << 25) | (((u[7] >> 1) & 7) << 29))
                struct.pack_into("<I", pay, q * 16 + 4 * st, w32 & 0xFFFFFFFF)
        elif vtype == VTQ_T5:
            hi32 = 0
            for st in range(4):
                c = int(c_4x4[q, st]) & 1
                u = [int(x) & 31 for x in u_4x4x8[q, st]]
                w40 = (c | (u[0] << 1) | (u[1] << 6) | (u[2] << 11) | (u[3] << 16)
                       | (u[4] << 21) | (u[5] << 26) | (u[6] << 31) | (((u[7] >> 1) & 15) << 36))
                struct.pack_into("<I", pay, q * 16 + 4 * st, w40 & 0xFFFFFFFF)
                hi32 |= ((w40 >> 32) & 0xFF) << (8 * st)
            struct.pack_into("<I", pay, 64 + q * 4, hi32)
        else:
            raise ValueError(vtype)
    return bytes(out)


def pack_canonical_to_qp(blob: bytes, m_rows: int, k_cols: int, vtype: int) -> bytes:
    """O(1) pure-memcpy swizzle from Layer-1 Canonical GGUF blocks to Layer-2 Quadpair Super-Tiles
    (exact match to pack_vtq_matrix_qp in include/vtq/vtq.h, including M % 8 != 0 tail rows)."""
    assert k_cols % 128 == 0
    nb = k_cols // 128
    bb = BLOCK_BYTES[vtype]
    tb = TILE_BYTES[vtype]
    row_stride = nb * bb
    assert len(blob) == m_rows * row_stride

    src = memoryview(blob)
    out = bytearray(len(blob))
    dst = memoryview(out)
    m_tiles = m_rows >> 3
    tile_row_bytes = nb * tb

    for mt in range(m_tiles):
        for b in range(nb):
            td_off = mt * tile_row_bytes + b * tb
            for j in range(8):
                sb_off = (mt * 8 + j) * row_stride + b * bb
                dst[td_off + 2 * j : td_off + 2 * j + 2] = src[sb_off : sb_off + 2]
            pay_d = td_off + 16
            for lane in range(32):
                j = lane_row(lane)
                q = lane_qp(lane)
                pay_s = (mt * 8 + j) * row_stride + b * bb + 2
                if vtype == VTQ_T2:
                    dst[pay_d + lane * 8 : pay_d + lane * 8 + 8] = src[pay_s + q * 8 : pay_s + q * 8 + 8]
                elif vtype == VTQ_T2P5:
                    dst[pay_d + lane * 8 : pay_d + lane * 8 + 8] = src[pay_s + q * 8 : pay_s + q * 8 + 8]
                    dst[pay_d + 256 + lane * 2 : pay_d + 256 + lane * 2 + 2] = src[pay_s + 32 + q * 2 : pay_s + 32 + q * 2 + 2]
                elif vtype == VTQ_T3:
                    dst[pay_d + lane * 8 : pay_d + lane * 8 + 8] = src[pay_s + q * 8 : pay_s + q * 8 + 8]
                    dst[pay_d + 256 + lane * 4 : pay_d + 256 + lane * 4 + 4] = src[pay_s + 32 + q * 4 : pay_s + 32 + q * 4 + 4]
                elif vtype == VTQ_T3P5:
                    dst[pay_d + lane * 8 : pay_d + lane * 8 + 8] = src[pay_s + q * 8 : pay_s + q * 8 + 8]
                    dst[pay_d + 256 + lane * 4 : pay_d + 256 + lane * 4 + 4] = src[pay_s + 32 + q * 4 : pay_s + 32 + q * 4 + 4]
                    dst[pay_d + 384 + lane * 2 : pay_d + 384 + lane * 2 + 2] = src[pay_s + 48 + q * 2 : pay_s + 48 + q * 2 + 2]
                elif vtype == VTQ_T4:
                    dst[pay_d + lane * 16 : pay_d + lane * 16 + 16] = src[pay_s + q * 16 : pay_s + q * 16 + 16]
                elif vtype == VTQ_T5:
                    dst[pay_d + lane * 16 : pay_d + lane * 16 + 16] = src[pay_s + q * 16 : pay_s + q * 16 + 16]
                    dst[pay_d + 512 + lane * 4 : pay_d + 512 + lane * 4 + 4] = src[pay_s + 64 + q * 4 : pay_s + 64 + q * 4 + 4]
                else:
                    raise ValueError(vtype)

    r_tail = m_tiles * 8
    if r_tail < m_rows:
        tail_off = m_tiles * tile_row_bytes
        dst[tail_off:] = src[r_tail * row_stride :]
    return bytes(out)


def unpack_qp_to_canonical(qp_blob: bytes, m_rows: int, k_cols: int, vtype: int) -> bytes:
    """Inverse swizzle from Layer-2 Quadpair Super-Tiles back to Layer-1 Canonical GGUF blocks
    (exact match to unpack_vtq_row_qp in include/vtq/vtq.h)."""
    assert k_cols % 128 == 0
    nb = k_cols // 128
    bb = BLOCK_BYTES[vtype]
    tb = TILE_BYTES[vtype]
    row_stride = nb * bb
    assert len(qp_blob) == m_rows * row_stride

    src = memoryview(qp_blob)
    out = bytearray(len(qp_blob))
    dst = memoryview(out)
    m_tiles = m_rows >> 3
    tile_row_bytes = nb * tb

    for r in range(m_rows):
        if r >= m_tiles * 8:
            tail_src = m_tiles * tile_row_bytes + (r - m_tiles * 8) * row_stride
            dst[r * row_stride : (r + 1) * row_stride] = src[tail_src : tail_src + row_stride]
            continue
        mt = r >> 3
        j = r & 7
        for b in range(nb):
            ts_off = mt * tile_row_bytes + b * tb
            db_off = r * row_stride + b * bb
            dst[db_off : db_off + 2] = src[ts_off + 2 * j : ts_off + 2 * j + 2]
            pay_s = ts_off + 16
            pay_d = db_off + 2
            for q in range(4):
                lane = make_lane(j, q)
                if vtype == VTQ_T2:
                    dst[pay_d + q * 8 : pay_d + q * 8 + 8] = src[pay_s + lane * 8 : pay_s + lane * 8 + 8]
                elif vtype == VTQ_T2P5:
                    dst[pay_d + q * 8 : pay_d + q * 8 + 8] = src[pay_s + lane * 8 : pay_s + lane * 8 + 8]
                    dst[pay_d + 32 + q * 2 : pay_d + 32 + q * 2 + 2] = src[pay_s + 256 + lane * 2 : pay_s + 256 + lane * 2 + 2]
                elif vtype == VTQ_T3:
                    dst[pay_d + q * 8 : pay_d + q * 8 + 8] = src[pay_s + lane * 8 : pay_s + lane * 8 + 8]
                    dst[pay_d + 32 + q * 4 : pay_d + 32 + q * 4 + 4] = src[pay_s + 256 + lane * 4 : pay_s + 256 + lane * 4 + 4]
                elif vtype == VTQ_T3P5:
                    dst[pay_d + q * 8 : pay_d + q * 8 + 8] = src[pay_s + lane * 8 : pay_s + lane * 8 + 8]
                    dst[pay_d + 32 + q * 4 : pay_d + 32 + q * 4 + 4] = src[pay_s + 256 + lane * 4 : pay_s + 256 + lane * 4 + 4]
                    dst[pay_d + 48 + q * 2 : pay_d + 48 + q * 2 + 2] = src[pay_s + 384 + lane * 2 : pay_s + 384 + lane * 2 + 2]
                elif vtype == VTQ_T4:
                    dst[pay_d + q * 16 : pay_d + q * 16 + 16] = src[pay_s + lane * 16 : pay_s + lane * 16 + 16]
                elif vtype == VTQ_T5:
                    dst[pay_d + q * 16 : pay_d + q * 16 + 16] = src[pay_s + lane * 16 : pay_s + lane * 16 + 16]
                    dst[pay_d + 64 + q * 4 : pay_d + 64 + q * 4 + 4] = src[pay_s + 512 + lane * 4 : pay_s + 512 + lane * 4 + 4]
                else:
                    raise ValueError(vtype)
    return bytes(out)


def encode_canonical_vtq_stats(
    w_mat: np.ndarray,
    vtype: int,
    *,
    max_chunk_blocks: int = 8192,
    encode_bytes: bool = True,
    return_reconstructed: bool = False,
) -> tuple[bytes | None, np.ndarray | None, float, float]:
    """Chunked, bounded-RAM Layer-1 Canonical GGUF encoder returning `(blob, rec_mat, err_sum_f64, sig_sum_f64)`."""
    if w_mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix [M, K], got shape {w_mat.shape}")
    m_rows, k_cols = w_mat.shape
    assert m_rows >= 1 and k_cols % 128 == 0, f"K={k_cols} must be divisible by 128"
    if max_chunk_blocks < 1:
        raise ValueError(f"max_chunk_blocks must be >= 1, got {max_chunk_blocks}")

    b_hi, b_lo = tier_bits(vtype)
    vmax = float(TIER_VMAX[vtype])
    bb = BLOCK_BYTES[vtype]
    nb = k_cols // 128
    n_blocks = m_rows * nb

    out_buf = bytearray(n_blocks * bb) if encode_bytes else None
    rec_full = np.empty((m_rows, k_cols), dtype=np.float32) if return_reconstructed else None
    total_err = 0.0
    total_sig = 0.0

    rows_step = max(1, max_chunk_blocks // nb)
    for r0 in range(0, m_rows, rows_step):
        r1 = min(m_rows, r0 + rows_step)
        w_rows = np.asarray(w_mat[r0:r1], dtype=np.float32)
        if not np.all(np.isfinite(w_rows)):
            raise ValueError("encode_canonical_vtq requires finite input weights")
        row_blocks_total = (r1 - r0) * nb
        w_row_blks = w_rows.reshape(row_blocks_total, 128)
        rec_row_blks = np.empty((row_blocks_total, 128), dtype=np.float32)

        for b0 in range(0, row_blocks_total, max_chunk_blocks):
            b1 = min(row_blocks_total, b0 + max_chunk_blocks)
            cur_nb = b1 - b0
            w_sub = w_row_blks[b0:b1]
            blks_rot = rot64_fwd(w_sub.reshape(-1, 64)).reshape(cur_nb, 128)
            slices_x = blks_rot[:, PERM_128].reshape(cur_nb, 4, 4, 8)
            x_flat = slices_x.reshape(cur_nb, 128)

            rms = np.sqrt(np.mean(blks_rot ** 2, axis=1))
            amax = np.max(np.abs(blks_rot), axis=1)
            cand_list = [
                f32_to_f16_subnormal_safe(rms * (alpha / 16.0)).astype(np.float32)
                for alpha in (0.82, 0.90, 0.96, 1.04, 1.16)
            ]
            cand_list.append(f32_to_f16_subnormal_safe(amax / vmax).astype(np.float32))

            best_err = np.full(cur_nb, np.inf, dtype=np.float32)
            best_d = np.zeros(cur_nb, dtype=np.float16)
            best_c = np.zeros((cur_nb, 4, 4), dtype=np.uint8)
            best_u = np.zeros((cur_nb, 4, 4, 8), dtype=np.uint8)
            best_y = np.zeros((cur_nb, 4, 4, 8), dtype=np.float32)

            for d_init in cand_list:
                d_cur = d_init.copy()
                for _ in range(2):
                    inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
                    scaled = (slices_x * inv_d[:, None, None, None]).reshape(-1, 4, 8)
                    c_out, u_out, y_out = _viterbi4_lanes(scaled, b_hi, b_lo)
                    y_blk = y_out.reshape(cur_nb, 128)
                    num = np.sum(x_flat * y_blk, axis=1)
                    den = np.sum(y_blk * y_blk, axis=1)
                    d_refit_f16 = f32_to_f16_subnormal_safe(np.where(den > 0.0, num / den, 0.0))
                    d_refit = d_refit_f16.astype(np.float32)

                    err = np.sum((x_flat - y_blk * d_refit[:, None]) ** 2, axis=1)
                    imp = err < best_err
                    if np.any(imp):
                        best_err[imp] = err[imp]
                        best_d[imp] = d_refit_f16[imp]
                        best_c[imp] = c_out.reshape(cur_nb, 4, 4)[imp]
                        best_u[imp] = u_out.reshape(cur_nb, 4, 4, 8)[imp]
                        best_y[imp] = y_out.reshape(cur_nb, 4, 4, 8)[imp]
                    d_cur = d_refit

            zero_mask = amax == 0.0
            if np.any(zero_mask):
                best_d[zero_mask] = np.float16(0.0)

            if out_buf is not None:
                g_blk0 = r0 * nb + b0
                for bi in range(cur_nb):
                    off_b = (g_blk0 + bi) * bb
                    out_buf[off_b : off_b + bb] = _pack_canonical_block(vtype, best_d[bi], best_c[bi], best_u[bi])

            rec_perm = best_y.reshape(cur_nb, 128) * best_d.astype(np.float32)[:, None]
            rec_rot = rec_perm[:, INV_PERM_128]
            rec_sub = rot64_inv(rec_rot.reshape(-1, 64)).reshape(cur_nb, 128)
            rec_row_blks[b0:b1] = rec_sub

            w64 = w_sub.astype(np.float64)
            r64 = rec_sub.astype(np.float64)
            total_sig += float(np.sum(w64 * w64))
            total_err += float(np.sum((w64 - r64) ** 2))

        if rec_full is not None:
            rec_full[r0:r1] = rec_row_blks.reshape(r1 - r0, k_cols)

    return (bytes(out_buf) if out_buf is not None else None), rec_full, total_err, total_sig


def encode_canonical_vtq(w_mat: np.ndarray, vtype: int) -> tuple[bytes, np.ndarray]:
    """Encode an [M, K] float32 matrix (any M >= 1, K % 128 == 0) into Layer-1 Canonical GGUF blocks
    using multi-scale candidate grid + 2-pass monotonic least-squares FP16 scale selection."""
    blob, rec_mat, _, _ = encode_canonical_vtq_stats(
        w_mat, vtype, encode_bytes=True, return_reconstructed=True
    )
    assert blob is not None and rec_mat is not None
    return blob, rec_mat


def decode_canonical_vtq(blob: bytes, m_rows: int, k_cols: int, vtype: int) -> np.ndarray:
    """Bit-exact Layer-1 Canonical GGUF decoder matching dequant_block_vtq_t* in include/vtq/vtq.h."""
    assert k_cols % 128 == 0
    nb = k_cols // 128
    bb = BLOCK_BYTES[vtype]
    n_blocks = m_rows * nb
    assert len(blob) == n_blocks * bb
    b_hi, b_lo = tier_bits(vtype)
    M_hi = TABLES_U8[b_hi]
    M_lo = TABLES_U8[b_lo]

    blks_rot = np.zeros((n_blocks, 128), dtype=np.float32)
    mv = memoryview(blob)
    bias_576 = np.uint16(0x6080).view(np.float16)

    for b in range(n_blocks):
        blk = mv[b * bb : (b + 1) * bb]
        d = float(np.frombuffer(blk[0:2], dtype="<f2")[0])
        pay = blk[2:]
        for q in range(4):
            state = 0
            for st in range(4):
                if vtype == VTQ_T2:
                    w16 = struct.unpack_from("<H", pay, q * 8 + 2 * st)[0]
                    c = w16 & 1
                    u = [(w16 >> (1 + 2 * i)) & 3 for i in range(7)]
                    u7_hi = (w16 >> 15) & 1
                elif vtype == VTQ_T2P5:
                    w16 = struct.unpack_from("<H", pay, q * 8 + 2 * st)[0]
                    hi4 = (struct.unpack_from("<H", pay, 32 + q * 2)[0] >> (4 * st)) & 0xF
                    c = w16 & 1
                    u = [((w16 >> (1 + 2 * i)) & 3) | (((hi4 >> i) & 1) << 2) for i in range(4)]
                    u += [(w16 >> (9 + 2 * i)) & 3 for i in range(3)]
                    u7_hi = (w16 >> 15) & 1
                elif vtype == VTQ_T3:
                    lo16 = struct.unpack_from("<H", pay, q * 8 + 2 * st)[0]
                    hi8 = (struct.unpack_from("<I", pay, 32 + q * 4)[0] >> (8 * st)) & 0xFF
                    w24 = lo16 | (hi8 << 16)
                    c = w24 & 1
                    u = [(w24 >> (1 + 3 * i)) & 7 for i in range(7)]
                    u7_hi = (w24 >> 22) & 3
                elif vtype == VTQ_T3P5:
                    lo16 = struct.unpack_from("<H", pay, q * 8 + 2 * st)[0]
                    mid8 = (struct.unpack_from("<I", pay, 32 + q * 4)[0] >> (8 * st)) & 0xFF
                    hi4 = (struct.unpack_from("<H", pay, 48 + q * 2)[0] >> (4 * st)) & 0xF
                    w24 = lo16 | (mid8 << 16)
                    c = w24 & 1
                    u = [((w24 >> (1 + 3 * i)) & 7) | (((hi4 >> i) & 1) << 3) for i in range(4)]
                    u += [(w24 >> (13 + 3 * i)) & 7 for i in range(3)]
                    u7_hi = (w24 >> 22) & 3
                elif vtype == VTQ_T4:
                    w32 = struct.unpack_from("<I", pay, q * 16 + 4 * st)[0]
                    c = w32 & 1
                    u = [(w32 >> (1 + 4 * i)) & 15 for i in range(7)]
                    u7_hi = (w32 >> 29) & 7
                elif vtype == VTQ_T5:
                    lo32 = struct.unpack_from("<I", pay, q * 16 + 4 * st)[0]
                    hi8 = (struct.unpack_from("<I", pay, 64 + q * 4)[0] >> (8 * st)) & 0xFF
                    w40 = lo32 | (hi8 << 32)
                    c = w40 & 1
                    u = [(w40 >> (1 + 5 * i)) & 31 for i in range(7)]
                    u7_hi = (w40 >> 36) & 15
                else:
                    raise ValueError(vtype)

                par = (u[0] ^ u[1] ^ u[2] ^ u[3] ^ u[4] ^ u[5] ^ u[6]) & 1
                u.append((u7_hi << 1) | par)
                bank = (state << 1) | c
                m_bytes = [int(M_hi[bank, u[i]]) for i in range(4)] + [int(M_lo[bank, u[i]]) for i in range(4, 8)]
                fp16_raw = np.array([0x6000 | m for m in m_bytes], dtype=np.uint16).view(np.float16)
                vals = (fp16_raw - bias_576).astype(np.float32) * d
                col_base = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                blks_rot[b, col_base : col_base + 8] = vals
                state = (u[0] & 1) | ((u[1] & 1) << 1)

    return rot64_inv(blks_rot.reshape(-1, 64)).reshape(m_rows, k_cols)


def prepare_ldlq_factors(hessian: np.ndarray, damping: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Compute rotated causal Cholesky LDLQ feedback matrix U (unit lower-triangular) and diagonal
    metric weights D in VTQ's slice-step order so (w - w_hat) H_perm (w - w_hat)^T = || D^{1/2} U (w - w_hat) ||_2^2."""
    k_cols = hessian.shape[0]
    assert hessian.shape == (k_cols, k_cols) and k_cols % 128 == 0
    if not np.isfinite(damping) or damping < 0.0 or not np.all(np.isfinite(hessian)):
        raise ValueError("prepare_ldlq_factors requires finite Hessian and non-negative finite damping")
    nb = k_cols // 128

    # 1. Rotate H -> R H R^T blockwise in FP64 using R_64 along rows and columns:
    h_f64 = 0.5 * (hessian.astype(np.float64) + hessian.astype(np.float64).T)
    diag_mean = float(np.mean(np.diag(h_f64)))
    h_reg = h_f64 + max(damping * diag_mean, 1e-8) * np.eye(k_cols, dtype=np.float64)

    # Apply R_64 in FP64 to rows and columns of H so small positive eigenvalues are preserved:
    hr = rot64_fwd_f64(h_reg.reshape(-1, 64)).reshape(k_cols, k_cols)
    h_rot = rot64_fwd_f64(hr.T.reshape(-1, 64)).reshape(k_cols, k_cols).T
    h_rot = 0.5 * (h_rot + h_rot.T)

    # 2. Permute into causal block-slice-step order [b = 0..nb-1, q = 0..3, st = 0..3, i = 0..7]:
    full_perm = np.concatenate([b * 128 + PERM_128 for b in range(nb)])
    h_perm = h_rot[np.ix_(full_perm, full_perm)]

    # 3. Reverse-order FP64 Cholesky: P H_perm P = L0 L0^T => H_perm = U^T D U with U unit lower-triangular!
    h_rev = h_perm[::-1, ::-1]
    l_chol = np.linalg.cholesky(h_rev)  # lower-triangular: h_rev = l_chol @ l_chol.T
    d_rev = np.diag(l_chol) ** 2
    l0 = l_chol / np.diag(l_chol)[None, :]  # unit lower-triangular: h_rev = l0 @ diag(d_rev) @ l0.T
    u_low = l0.T[::-1, ::-1].astype(np.float32)  # unit lower-triangular!
    d_diag = np.maximum(d_rev[::-1], np.finfo(np.float32).tiny).astype(np.float32)
    if not (np.all(np.isfinite(u_low)) and np.all(np.isfinite(d_diag))):
        raise ValueError("LDLQ factor overflow after FP32 conversion")
    return u_low, d_diag


def compute_slice32_ldlq_feedback(u_low: np.ndarray) -> np.ndarray:
    """Solve `U_SS @ B_SP = U_SP` in FP64 for each 32-weight Viterbi slice `S = [s0 : s0+32)` (`P = [0 : s0)`)."""
    k_cols = u_low.shape[0]
    assert u_low.shape == (k_cols, k_cols) and k_cols % 32 == 0
    u64 = u_low.astype(np.float64, copy=True)
    fb = np.zeros((k_cols, k_cols), dtype=np.float32)
    for s0 in range(32, k_cols, 32):
        s1 = s0 + 32
        solved = np.linalg.solve(u64[s0:s1, s0:s1], u64[s0:s1, :s0])
        if not np.all(np.isfinite(solved)):
            raise ValueError("Non-finite slice-32 LDLQ feedback factor")
        fb32 = solved.astype(np.float32)
        if not np.all(np.isfinite(fb32)):
            raise ValueError("Slice-32 LDLQ feedback factor overflow in FP32")
        fb[s0:s1, :s0] = fb32
    return fb


def encode_canonical_vtq_ldlq(
    w_mat: np.ndarray, vtype: int, hessian: np.ndarray, damping: float = 1e-2
) -> tuple[bytes, np.ndarray]:
    """Activation-aware Block-32 / Block-128 Cholesky LDLQ VTQ encoder (Layer-1 Canonical GGUF output).
    Propagates exact block-solved (`U_SS^{-1} U_SP`) causal Hessian error feedback across 128-element superblocks and
    32-weight slices while using D-weighted closed-form Conway-Sloane 4-state Viterbi inside every 32-weight slice."""
    m_rows, k_cols = w_mat.shape
    assert m_rows >= 1 and k_cols % 128 == 0
    if hessian.ndim != 2 or hessian.shape != (k_cols, k_cols):
        raise ValueError(f"Expected Hessian shape ({k_cols}, {k_cols}), got {hessian.shape}")
    if not np.all(np.isfinite(w_mat)):
        raise ValueError("encode_canonical_vtq_ldlq requires finite input weights")
    nb = k_cols // 128
    b_hi, b_lo = tier_bits(vtype)
    vmax = float(TIER_VMAX[vtype])

    u_low, d_diag = prepare_ldlq_factors(hessian, damping=damping)
    # Inter-slice block-solved feedback matrix B[S, P] = U_SS^{-1} U_SP:
    f_low = compute_slice32_ldlq_feedback(u_low)

    # Rotate W rows -> [M, K] and permute into causal [M, nb, 4, 4, 8] order:
    full_perm = np.concatenate([b * 128 + PERM_128 for b in range(nb)])
    inv_full_perm = np.argsort(full_perm).astype(np.int32)
    w_rot_orig = rot64_fwd(w_mat.reshape(-1, 64)).reshape(m_rows, k_cols)
    w_perm_orig = w_rot_orig[:, full_perm]  # (M, K)

    err_perm = np.zeros((m_rows, k_cols), dtype=np.float32)
    q_perm_rec = np.zeros((m_rows, k_cols), dtype=np.float32)

    all_d = np.zeros((m_rows, nb), dtype=np.float16)
    all_c = np.zeros((m_rows, nb, 4, 4), dtype=np.uint8)
    all_u = np.zeros((m_rows, nb, 4, 4, 8), dtype=np.uint8)

    for b in range(nb):
        c0 = b * 128
        c1 = c0 + 128
        # 1. Propagate cross-block causal feedback from all prior blocks 0..c0-1 into block b:
        if c0 > 0:
            fb_blk = err_perm[:, :c0] @ f_low[c0:c1, :c0].T
        else:
            fb_blk = np.zeros((m_rows, 128), dtype=np.float32)

        target_blk = w_perm_orig[:, c0:c1] + fb_blk
        w_metric_blk = d_diag[c0:c1]  # (128,)
        w_metric_norm = (w_metric_blk / max(float(np.mean(w_metric_blk)), 1e-20))[None, :]  # (1, 128)
        w_slices = np.broadcast_to(w_metric_norm.reshape(1, 4, 4, 8), (m_rows, 4, 4, 8)).reshape(-1, 4, 8)

        # 2. Choose optimal FP16 block scale d[r, b] with D-weighted multi-scale grid + LS refit:
        rms = np.sqrt(np.mean(target_blk ** 2, axis=1))
        amax = np.max(np.abs(target_blk), axis=1)
        cands = [f32_to_f16_subnormal_safe(rms * (a / 16.0)).astype(np.float32) for a in (0.84, 0.96, 1.08, 1.22)]
        cands.append(f32_to_f16_subnormal_safe(amax / vmax).astype(np.float32))

        best_e = np.full(m_rows, np.inf, dtype=np.float32)
        best_db = np.zeros(m_rows, dtype=np.float16)

        for d_init in cands:
            d_cur = d_init.copy()
            for _ in range(2):
                inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
                sc_x = (target_blk.reshape(m_rows, 4, 4, 8) * inv_d[:, None, None, None]).reshape(-1, 4, 8)
                _, _, y_out = _viterbi4_lanes(sc_x, b_hi, b_lo, w_slices)
                y_b = y_out.reshape(m_rows, 128)
                num = np.sum(w_metric_norm * target_blk * y_b, axis=1)
                den = np.sum(w_metric_norm * y_b * y_b, axis=1)
                d_f16 = f32_to_f16_subnormal_safe(np.where(den > 0.0, num / den, 0.0))
                d_f32 = d_f16.astype(np.float32)
                e = np.sum(w_metric_norm * ((target_blk - y_b * d_f32[:, None]) ** 2), axis=1)
                imp = e < best_e
                if np.any(imp):
                    best_e[imp] = e[imp]
                    best_db[imp] = d_f16[imp]
                d_cur = d_f32

        best_db[amax == 0.0] = np.float16(0.0)
        all_d[:, b] = best_db
        d_b_f32 = best_db.astype(np.float32)
        inv_db = np.where(d_b_f32 > 0.0, 1.0 / np.maximum(d_b_f32, 1e-20), 0.0)

        # 3. Sequential slice-by-slice (q = 0..3, 32 weights each) intra-block causal LDLQ feedback!
        for q in range(4):
            s0 = c0 + q * 32
            s1 = s0 + 32
            if s0 > 0:
                fb_sl = err_perm[:, :s0] @ f_low[s0:s1, :s0].T
            else:
                fb_sl = np.zeros((m_rows, 32), dtype=np.float32)
            x_sl = ((w_perm_orig[:, s0:s1] + fb_sl) * inv_db[:, None]).reshape(m_rows, 4, 8)
            w_sl = np.broadcast_to(w_metric_norm[:, q * 32 : (q + 1) * 32].reshape(1, 4, 8), (m_rows, 4, 8))
            c_q, u_q, y_q = _viterbi4_lanes(x_sl, b_hi, b_lo, w_sl)
            rec_sl = y_q.reshape(m_rows, 32) * d_b_f32[:, None]
            q_perm_rec[:, s0:s1] = rec_sl
            err_perm[:, s0:s1] = w_perm_orig[:, s0:s1] - rec_sl
            all_c[:, b, q, :] = c_q
            all_u[:, b, q, :, :] = u_q

    chunks = [
        _pack_canonical_block(vtype, all_d[r, b], all_c[r, b], all_u[r, b])
        for r in range(m_rows)
        for b in range(nb)
    ]
    rec_rot = q_perm_rec[:, inv_full_perm]
    rec_mat = rot64_inv(rec_rot.reshape(-1, 64)).reshape(m_rows, k_cols)
    return b"".join(chunks), rec_mat


def encode_matrix_vtq(w_mat: np.ndarray, vtype: int) -> tuple[bytes, np.ndarray]:
    """Encode an [M, K] float32 matrix (M % 8 == 0, K % 128 == 0) into Layer-2 VTQ Quadpair Super-Tiles."""
    m_rows, k_cols = w_mat.shape
    assert m_rows % 8 == 0 and k_cols % 128 == 0, f"Shape {w_mat.shape} must be multiple of (8, 128)"
    canon_blob, rec_mat = encode_canonical_vtq(w_mat, vtype)
    qp_blob = pack_canonical_to_qp(canon_blob, m_rows, k_cols, vtype)
    return qp_blob, rec_mat


def decode_matrix_vtq(blob: bytes, m_rows: int, k_cols: int, vtype: int) -> np.ndarray:
    """Bit-exact Layer-2 Quadpair Super-Tile decoder matching include/vtq/vtq.h (including M % 8 != 0 canonical tail rows)."""
    assert m_rows >= 1 and k_cols % 128 == 0, f"Invalid shape ({m_rows}, {k_cols}); require M >= 1 and K % 128 == 0"
    nb = k_cols // 128
    bb = BLOCK_BYTES[vtype]
    tb = TILE_BYTES[vtype]
    assert len(blob) == m_rows * nb * bb, f"Expected {m_rows * nb * bb} bytes, got {len(blob)}"
    m_tiles = m_rows >> 3
    n_tiles = m_tiles * nb
    b_hi, b_lo = tier_bits(vtype)
    M_hi = TABLES_U8[b_hi]
    M_lo = TABLES_U8[b_lo]

    mv = memoryview(blob)
    parts: list[np.ndarray] = []

    if n_tiles > 0:
        tiles_rot = np.zeros((n_tiles, 8, 128), dtype=np.float32)
        bias_576 = np.uint16(0x6080).view(np.float16)

        for t in range(n_tiles):
            tile = mv[t * tb : (t + 1) * tb]
            d_row = np.frombuffer(tile[0:16], dtype="<f2").astype(np.float32)
            pay = tile[16:]

            for lane in range(32):
                j = lane_row(lane)
                q = lane_qp(lane)
                state = 0
                for st in range(4):
                    if vtype == VTQ_T2:
                        w16 = struct.unpack_from("<H", pay, lane * 8 + 2 * st)[0]
                        c = w16 & 1
                        u = [(w16 >> (1 + 2 * i)) & 3 for i in range(7)]
                        u7_hi = (w16 >> 15) & 1
                    elif vtype == VTQ_T2P5:
                        w16 = struct.unpack_from("<H", pay, lane * 8 + 2 * st)[0]
                        hi4 = (struct.unpack_from("<H", pay, 256 + lane * 2)[0] >> (4 * st)) & 0xF
                        c = w16 & 1
                        u = [((w16 >> (1 + 2 * i)) & 3) | (((hi4 >> i) & 1) << 2) for i in range(4)]
                        u += [(w16 >> (9 + 2 * i)) & 3 for i in range(3)]
                        u7_hi = (w16 >> 15) & 1
                    elif vtype == VTQ_T3:
                        lo16 = struct.unpack_from("<H", pay, lane * 8 + 2 * st)[0]
                        hi8 = (struct.unpack_from("<I", pay, 256 + lane * 4)[0] >> (8 * st)) & 0xFF
                        w24 = lo16 | (hi8 << 16)
                        c = w24 & 1
                        u = [(w24 >> (1 + 3 * i)) & 7 for i in range(7)]
                        u7_hi = (w24 >> 22) & 3
                    elif vtype == VTQ_T3P5:
                        lo16 = struct.unpack_from("<H", pay, lane * 8 + 2 * st)[0]
                        mid8 = (struct.unpack_from("<I", pay, 256 + lane * 4)[0] >> (8 * st)) & 0xFF
                        hi4 = (struct.unpack_from("<H", pay, 384 + lane * 2)[0] >> (4 * st)) & 0xF
                        w24 = lo16 | (mid8 << 16)
                        c = w24 & 1
                        u = [((w24 >> (1 + 3 * i)) & 7) | (((hi4 >> i) & 1) << 3) for i in range(4)]
                        u += [(w24 >> (13 + 3 * i)) & 7 for i in range(3)]
                        u7_hi = (w24 >> 22) & 3
                    elif vtype == VTQ_T4:
                        w32 = struct.unpack_from("<I", pay, lane * 16 + 4 * st)[0]
                        c = w32 & 1
                        u = [(w32 >> (1 + 4 * i)) & 15 for i in range(7)]
                        u7_hi = (w32 >> 29) & 7
                    elif vtype == VTQ_T5:
                        lo32 = struct.unpack_from("<I", pay, lane * 16 + 4 * st)[0]
                        hi8 = (struct.unpack_from("<I", pay, 512 + lane * 4)[0] >> (8 * st)) & 0xFF
                        w40 = lo32 | (hi8 << 32)
                        c = w40 & 1
                        u = [(w40 >> (1 + 5 * i)) & 31 for i in range(7)]
                        u7_hi = (w40 >> 36) & 15
                    else:
                        raise ValueError(vtype)

                    par = (u[0] ^ u[1] ^ u[2] ^ u[3] ^ u[4] ^ u[5] ^ u[6]) & 1
                    u.append((u7_hi << 1) | par)
                    bank = (state << 1) | c

                    # Exact 0x6000 IEEE-754 binary16 hardware equivalence check:
                    m_bytes = [int(M_hi[bank, u[i]]) for i in range(4)] + [int(M_lo[bank, u[i]]) for i in range(4, 8)]
                    fp16_raw = np.array([0x6000 | m for m in m_bytes], dtype=np.uint16).view(np.float16)
                    vals = (fp16_raw - bias_576).astype(np.float32) * d_row[j]

                    col_base = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                    tiles_rot[t, j, col_base : col_base + 8] = vals
                    state = (u[0] & 1) | ((u[1] & 1) << 1)

        w_rot = tiles_rot.reshape(m_tiles, nb, 8, 128).transpose(0, 2, 1, 3).reshape(-1, 64)
        parts.append(rot64_inv(w_rot).reshape(m_tiles * 8, k_cols))

    m_tail = m_rows - m_tiles * 8
    if m_tail > 0:
        parts.append(decode_canonical_vtq(bytes(mv[n_tiles * tb :]), m_tail, k_cols, vtype))

    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def sqnr_db(ref: np.ndarray, rec: np.ndarray) -> float:
    return float(10.0 * np.log10(np.sum(ref.astype(np.float64) ** 2) / max(float(np.sum((ref.astype(np.float64) - rec.astype(np.float64)) ** 2)), 1e-30)))


# ============================================================================================================
# VTQ 1.1: Activation-Importance (--imatrix) Loader, Weighted R_64 Lattice Solver, and Knapsack Bit Allocator
# ============================================================================================================

IMATRIX_REL_FLOOR = 1e-4


def sanitize_imatrix_vector(h_arr: np.ndarray, rel_floor: float = IMATRIX_REL_FLOOR) -> np.ndarray:
    """Validate and sanitize a 1D `(K,)` or 2D `(E, K)` activation squared-norm importance array.

    Rejects non-finite (`NaN`/`Inf`) or negative entries, fills completely unrouted expert rows (`sum == 0`)
    from active experts' mean channel profile, and clamps near-zero/dead channels to `rel_floor * mean_pos`
    so `G_8` / `G_16` remain strictly positive-definite without zeroing dead channels.
    """
    arr = np.asarray(h_arr, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D or 2D imatrix array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("imatrix contains non-finite (NaN/Inf) entries")
    if np.any(arr < 0.0):
        raise ValueError("imatrix contains negative squared-norm entries")
    if not np.isfinite(rel_floor) or rel_floor <= 0.0:
        raise ValueError(f"Invalid rel_floor={rel_floor}")

    if arr.ndim == 1:
        pos = arr[arr > 0.0]
        if pos.size == 0:
            return np.ones(arr.shape, dtype=np.float32)
        floor_v = max(float(np.mean(pos)) * float(rel_floor), float(np.finfo(np.float32).tiny))
        out64 = np.maximum(arr, floor_v)
        # Rescale only if magnitude would overflow/underflow FP32 representation:
        max_v = float(np.max(out64))
        if max_v > 1e30 or max_v < 1e-30:
            out64 = out64 / max(float(np.mean(out64)), 1e-300)
        return out64.astype(np.float32)

    # 2D (E, K) per-expert importance matrix:
    out2d = arr.copy()
    row_sums = np.sum(out2d, axis=1)
    active_mask = row_sums > 0.0
    if not np.any(active_mask):
        return np.ones(out2d.shape, dtype=np.float32)
    if not np.all(active_mask):
        # Unrouted experts inherit active-expert mean channel profile at 10% routing weight so they quantize cleanly:
        mean_profile = np.mean(out2d[active_mask], axis=0)
        out2d[~active_mask] = 0.1 * mean_profile[None, :]

    for e_idx in range(out2d.shape[0]):
        row = out2d[e_idx]
        pos = row[row > 0.0]
        mean_p = float(np.mean(pos)) if pos.size > 0 else 1.0
        floor_v = max(mean_p * float(rel_floor), float(np.finfo(np.float32).tiny))
        out2d[e_idx] = np.maximum(row, floor_v)

    max_v = float(np.max(out2d))
    if max_v > 1e30 or max_v < 1e-30:
        out2d = out2d / max(float(np.mean(out2d)), 1e-300)
    return out2d.astype(np.float32)


def _validate_imatrix_for_matrix(imatrix: np.ndarray, m_rows: int, k_cols: int) -> np.ndarray:
    """Validate and sanitize `imatrix` against a 2D `(m_rows, k_cols)` matrix without materializing `(m_rows, k_cols)`."""
    h = sanitize_imatrix_vector(imatrix)
    if h.ndim == 1:
        if h.shape[0] != k_cols:
            raise ValueError(f"imatrix length {h.shape[0]} != k_cols {k_cols}")
        return h
    n_grp, width = h.shape
    if width != k_cols or n_grp <= 0 or (m_rows % n_grp) != 0:
        raise ValueError(
            f"imatrix shape {h.shape} incompatible with matrix shape ({m_rows}, {k_cols}); "
            f"require width == {k_cols} and m_rows % n_groups == 0"
        )
    return h


def _slice_imatrix_for_row_range(
    h_san: np.ndarray, m_rows: int, k_cols: int, r0: int, r1: int
) -> np.ndarray:
    """Return a `(r1 - r0, k_cols)` view or small slice of sanitized `h_san` for rows `[r0, r1)`."""
    cur_rows = r1 - r0
    if h_san.ndim == 1:
        return np.broadcast_to(h_san[None, :], (cur_rows, k_cols))
    n_grp = h_san.shape[0]
    if n_grp == 1:
        return np.broadcast_to(h_san, (cur_rows, k_cols))
    if n_grp == m_rows:
        return h_san[r0:r1]
    rows_per_grp = m_rows // n_grp
    grp_idx = np.arange(r0, r1, dtype=np.int64) // rows_per_grp
    return h_san[grp_idx]


def _expand_imatrix_to_rows(imatrix: np.ndarray, m_rows: int, k_cols: int) -> np.ndarray:
    """Broadcast a `(K,)`, `(E, K)`, or `(M, K)` sanitized importance array to `(m_rows, k_cols)`."""
    h = _validate_imatrix_for_matrix(imatrix, m_rows, k_cols)
    return _slice_imatrix_for_row_range(h, m_rows, k_cols, 0, m_rows)


def weighted_mse(ref: np.ndarray, rec: np.ndarray, imatrix: np.ndarray | None = None) -> float:
    """Compute mean activation-weighted squared reconstruction error `mean_r sum_k h_k (ref_{r,k} - rec_{r,k})^2 / K`."""
    ref64 = np.asarray(ref, dtype=np.float64)
    rec64 = np.asarray(rec, dtype=np.float64)
    if ref64.shape != rec64.shape:
        raise ValueError(f"Shape mismatch: {ref64.shape} vs {rec64.shape}")
    diff2 = (ref64 - rec64) ** 2
    if imatrix is None:
        return float(np.mean(diff2))
    m_rows = int(np.prod(ref64.shape[:-1])) if ref64.ndim > 1 else 1
    k_cols = ref64.shape[-1]
    h_rows = _expand_imatrix_to_rows(imatrix, m_rows, k_cols).astype(np.float64)
    return float(np.mean(diff2.reshape(m_rows, k_cols) * h_rows))


def weighted_sqnr_db(ref: np.ndarray, rec: np.ndarray, imatrix: np.ndarray | None = None) -> float:
    """Compute activation-weighted SQNR (dB): `10 * log10(sum h_k w_k^2 / sum h_k (w_k - w_hat_k)^2)`."""
    if imatrix is None:
        return sqnr_db(ref, rec)
    ref64 = np.asarray(ref, dtype=np.float64)
    rec64 = np.asarray(rec, dtype=np.float64)
    if ref64.shape != rec64.shape:
        raise ValueError(f"Shape mismatch: {ref64.shape} vs {rec64.shape}")
    m_rows = int(np.prod(ref64.shape[:-1])) if ref64.ndim > 1 else 1
    k_cols = ref64.shape[-1]
    h_rows = _expand_imatrix_to_rows(imatrix, m_rows, k_cols).astype(np.float64)
    w2d = ref64.reshape(m_rows, k_cols)
    r2d = rec64.reshape(m_rows, k_cols)
    sig = float(np.sum((w2d ** 2) * h_rows))
    err = float(np.sum(((w2d - r2d) ** 2) * h_rows))
    return float(10.0 * np.log10(max(sig, 1e-30) / max(err, 1e-30)))


def _parse_gguf_imatrix_bytes(raw: bytes, path_desc: str) -> dict[str, np.ndarray]:
    """Parse a standard `llama.cpp` GGUF `imatrix` file (`*.in_sum2` + `*.counts` or direct F32/F16/BF16 tensors)."""
    if len(raw) < 24 or raw[:4] != b"GGUF":
        raise ValueError(f"Not a GGUF imatrix file: {path_desc}")
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    if ver not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {ver} in imatrix {path_desc}")

    pos = 24
    n_len = len(raw)

    def rbytes(nb: int) -> memoryview:
        nonlocal pos
        if nb < 0 or pos + nb > n_len:
            raise ValueError(f"Truncated GGUF metadata in imatrix {path_desc}")
        mv = memoryview(raw)[pos : pos + nb]
        pos += nb
        return mv

    def rstr() -> str:
        ln = struct.unpack("<Q", rbytes(8))[0]
        return bytes(rbytes(ln)).decode("utf-8")

    def skip_val(vt: int):
        if vt in (0, 1, 7):
            v = struct.unpack("<B", rbytes(1))[0]
            return v
        if vt in (2, 3):
            return struct.unpack("<H", rbytes(2))[0]
        if vt == 4:
            return struct.unpack("<I", rbytes(4))[0]
        if vt == 5:
            return struct.unpack("<i", rbytes(4))[0]
        if vt == 6:
            return struct.unpack("<f", rbytes(4))[0]
        if vt == 8:
            return rstr()
        if vt == 9:
            et, cnt = struct.unpack("<IQ", rbytes(12))
            for _ in range(cnt):
                skip_val(et)
            return None
        if vt in (10, 11, 12):
            return struct.unpack("<Q", rbytes(8))[0]
        raise ValueError(f"Unknown GGUF KV type {vt} in {path_desc}")

    align = 32
    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack("<I", rbytes(4))[0]
        val = skip_val(vt)
        if k == "general.alignment" and isinstance(val, int):
            if val <= 0 or (val & (val - 1)) != 0:
                raise ValueError(f"Invalid general.alignment={val} in {path_desc}")
            align = val

    type_elem_bytes = {0: 4, 1: 2, 28: 8, 30: 2}
    tensor_recs = []
    seen = set()
    for _ in range(n_tensors):
        name = rstr()
        if name in seen:
            raise ValueError(f"Duplicate tensor {name!r} in GGUF imatrix {path_desc}")
        seen.add(name)
        nd = struct.unpack("<I", rbytes(4))[0]
        if nd == 0 or nd > 4:
            raise ValueError(f"Unsupported GGUF imatrix tensor rank {nd} for {name!r}")
        dims = struct.unpack(f"<{nd}Q", rbytes(8 * nd))
        if any(d <= 0 for d in dims):
            raise ValueError(f"Non-positive dimension {dims} for {name!r} in {path_desc}")
        tt, off = struct.unpack("<IQ", rbytes(12))
        if tt not in type_elem_bytes:
            raise ValueError(f"Unsupported GGUF imatrix tensor type {tt} for {name!r} in {path_desc}")
        n_el = math.prod(dims)
        nbytes = n_el * type_elem_bytes[tt]
        tensor_recs.append((name, dims, tt, off, nbytes))

    data_off = ((pos + align - 1) & ~(align - 1)) if n_tensors > 0 else pos
    raw_tensors: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}
    for name, dims, tt, off, nbytes in tensor_recs:
        start = data_off + off
        end = start + nbytes
        if start < 0 or end > n_len:
            raise ValueError(f"Truncated GGUF imatrix tensor {name!r} in {path_desc}")
        buf = memoryview(raw)[start:end]
        if tt == 0:
            arr = np.frombuffer(buf, dtype="<f4").astype(np.float64, copy=True)
        elif tt == 1:
            arr = np.frombuffer(buf, dtype="<f2").astype(np.float64, copy=True)
        elif tt == 28:
            arr = np.frombuffer(buf, dtype="<f8").astype(np.float64, copy=True)
        else:  # BF16 (30)
            u16 = np.frombuffer(buf, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view("<f4").astype(np.float64, copy=True)
        raw_tensors[name] = (dims, arr)

    out: dict[str, np.ndarray] = {}
    in_sum2_keys = [k for k in raw_tensors if k.endswith(".in_sum2")]
    if in_sum2_keys:
        for sk in in_sum2_keys:
            base = sk[: -len(".in_sum2")]
            dims, s_arr = raw_tensors[sk]
            c_rec = raw_tensors.get(f"{base}.counts")
            k_width = int(dims[0])
            n_outer = int(math.prod(dims[1:])) if len(dims) > 1 else 1
            mat = s_arr.reshape(n_outer, k_width) if n_outer > 1 else s_arr.reshape(k_width)
            if c_rec is not None:
                _, c_arr = c_rec
                if not np.all(np.isfinite(c_arr)) or np.any(c_arr < 0.0):
                    raise ValueError(f"Invalid counts tensor for {base!r} in {path_desc}")
                if c_arr.size == 1:
                    cnt = float(c_arr[0])
                    if cnt > 0.0:
                        mat = mat / cnt
                elif n_outer > 1 and c_arr.size == n_outer:
                    c_vec = c_arr.reshape(n_outer)
                    pos_c = c_vec > 0.0
                    mat = mat.copy()
                    mat[pos_c] = mat[pos_c] / c_vec[pos_c, None]
                    mat[~pos_c] = 0.0
                else:
                    raise ValueError(
                        f"Mismatched counts shape {c_arr.shape} vs in_sum2 dims {dims} for {base!r} in {path_desc}"
                    )
            out[base] = sanitize_imatrix_vector(mat)
        return out

    # Direct tensor GGUF format (each tensor key is already the weight name -> importance vector):
    for name, (dims, arr) in raw_tensors.items():
        k_width = int(dims[0])
        n_outer = int(math.prod(dims[1:])) if len(dims) > 1 else 1
        mat = arr.reshape(n_outer, k_width) if n_outer > 1 else arr.reshape(k_width)
        out[name] = sanitize_imatrix_vector(mat)
    if not out:
        raise ValueError(f"GGUF imatrix file {path_desc} contains zero entries")
    return out


def _parse_legacy_imatrix_dat(raw: bytes, path_desc: str) -> dict[str, np.ndarray]:
    """Parse classic `llama.cpp` binary `imatrix.dat` (`int32 n_entries`, `[len, name, ncall, nval, float32[nval]]`)."""
    n_len = len(raw)
    if n_len < 4:
        raise ValueError(f"Truncated imatrix.dat file: {path_desc}")
    (n_entries,) = struct.unpack_from("<i", raw, 0)
    # Each entry requires at least 12 bytes of header + 1 byte name + 4 bytes data = 17 bytes:
    if n_entries <= 0 or n_entries > (n_len - 4) // 16:
        raise ValueError(f"Invalid n_entries={n_entries} in imatrix.dat: {path_desc}")

    pos = 4
    out: dict[str, np.ndarray] = {}
    for _ in range(n_entries):
        if pos + 4 > n_len:
            raise ValueError(f"Unexpected EOF reading tensor name length in {path_desc}")
        (name_len,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        if name_len <= 0 or name_len > 4096 or pos + name_len + 8 > n_len:
            raise ValueError(f"Invalid tensor name length {name_len} in {path_desc}")
        try:
            name = raw[pos : pos + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 tensor name in {path_desc}") from exc
        pos += name_len
        ncall, nval = struct.unpack_from("<ii", raw, pos)
        pos += 8
        if ncall < 0 or nval <= 0 or pos + 4 * nval > n_len:
            raise ValueError(f"Invalid (ncall={ncall}, nval={nval}) for {name!r} in {path_desc}")
        vals = np.frombuffer(raw, dtype="<f4", count=nval, offset=pos).astype(np.float64, copy=True)
        pos += 4 * nval
        if not np.all(np.isfinite(vals)) or np.any(vals < 0.0):
            raise ValueError(f"Non-finite or negative values in imatrix entry {name!r} ({path_desc})")
        if ncall > 0:
            vals = vals / float(ncall)
        if name in out:
            raise ValueError(f"Duplicate tensor {name!r} in imatrix.dat: {path_desc}")
        # Note: for 3D MoE tensors in legacy imatrix.dat, nval may be K * E (flattened 1D); keep 1D here and reshape
        # against actual tensor dims=(K, ne1, E) inside `resolve_tensor_imatrix`.
        out[name] = vals.astype(np.float32)
    return out


def save_imatrix_dat(path: str | Path, entries: dict[str, np.ndarray], ncall: int = 1, dataset: str = "vtq_calib") -> None:
    """Write a standard `llama.cpp`-compatible binary `imatrix.dat` file."""
    if ncall <= 0 or not entries:
        raise ValueError("save_imatrix_dat requires ncall > 0 and non-empty entries")
    parts = [struct.pack("<i", len(entries))]
    for name, arr in entries.items():
        san = sanitize_imatrix_vector(arr)
        raw_vals = (san.astype(np.float64).reshape(-1) * float(ncall)).astype("<f4")
        nb = name.encode("utf-8")
        parts.append(struct.pack("<i", len(nb)))
        parts.append(nb)
        parts.append(struct.pack("<ii", int(ncall), int(raw_vals.size)))
        parts.append(raw_vals.tobytes())
    ds_bytes = dataset.encode("utf-8")
    parts.append(struct.pack("<ii", int(ncall), len(ds_bytes)))
    parts.append(ds_bytes)
    Path(path).write_bytes(b"".join(parts))


def save_imatrix_gguf(
    path: str | Path,
    entries: dict[str, np.ndarray],
    counts: dict[str, np.ndarray | float] | float = 1.0,
    *,
    chunk_size: int = 512,
    chunk_count: int | None = None,
    datasets: tuple[str, ...] | list[str] = ("vtq_calib",),
) -> None:
    """Write a standard `llama.cpp`-compatible GGUF v3 `imatrix.gguf` file (`<name>.in_sum2` + `<name>.counts`,
    including `imatrix.chunk_count`, `imatrix.chunk_size`, and `imatrix.datasets` required by `llama-quantize`)."""
    if not entries:
        raise ValueError("save_imatrix_gguf requires non-empty entries")
    if int(chunk_size) <= 0 or int(chunk_size) > 0xFFFFFFFF:
        raise ValueError(f"chunk_size must be a positive uint32, got {chunk_size}")
    ds_list = [str(d) for d in datasets if str(d)]
    if not ds_list:
        raise ValueError("save_imatrix_gguf requires at least one non-empty dataset name in datasets")

    if chunk_count is not None:
        eff_chunks = int(chunk_count)
        if eff_chunks <= 0 or eff_chunks > 0xFFFFFFFF:
            raise ValueError(f"chunk_count must be a positive uint32, got {chunk_count}")
    elif isinstance(counts, dict):
        max_c = max((float(np.max(np.asarray(v, dtype=np.float64))) for v in counts.values()), default=1.0)
        eff_chunks = min(0xFFFFFFFF, max(1, int(round(max_c))))
    else:
        eff_chunks = min(0xFFFFFFFF, max(1, int(round(float(np.max(np.asarray(counts, dtype=np.float64)))))))

    align = 32

    def p_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    ds_payload = struct.pack("<IQ", 8, len(ds_list)) + b"".join(p_str(d) for d in ds_list)
    kvs = [
        ("general.type", 8, p_str("imatrix")),
        ("general.architecture", 8, p_str("imatrix")),
        ("imatrix.chunk_count", 4, struct.pack("<I", eff_chunks)),
        ("imatrix.chunk_size", 4, struct.pack("<I", int(chunk_size))),
        ("imatrix.datasets", 9, ds_payload),
    ]
    t_list: list[tuple[str, tuple[int, ...], bytes]] = []
    for name, arr in entries.items():
        san = sanitize_imatrix_vector(arr).astype(np.float64)
        if san.ndim == 1:
            k_w = san.shape[0]
            dims_sum = (k_w,)
            c_val = counts[name] if isinstance(counts, dict) and name in counts else (counts if not isinstance(counts, dict) else 1.0)
            c_arr = np.asarray([float(np.asarray(c_val).reshape(-1)[0])], dtype="<f4")
            sum_arr = (san * float(c_arr[0])).astype("<f4")
            dims_cnt = (1,)
        else:
            n_e, k_w = san.shape
            dims_sum = (k_w, n_e)  # GGML dims: ne0=K contiguous, ne1=E outer
            c_val = counts[name] if isinstance(counts, dict) and name in counts else (counts if not isinstance(counts, dict) else 1.0)
            c_raw = np.asarray(c_val, dtype=np.float64).reshape(-1)
            if c_raw.size == 1:
                c_vec = np.full(n_e, float(c_raw[0]), dtype=np.float64)
            elif c_raw.size == n_e:
                c_vec = c_raw
            else:
                raise ValueError(f"Counts size {c_raw.size} incompatible with {san.shape} for {name!r}")
            sum_arr = (san * c_vec[:, None]).astype("<f4")
            c_arr = c_vec.astype("<f4")
            dims_cnt = (n_e,)
        t_list.append((f"{name}.in_sum2", dims_sum, sum_arr.tobytes()))
        t_list.append((f"{name}.counts", dims_cnt, c_arr.tobytes()))

    hdr = [b"GGUF", struct.pack("<IQQ", 3, len(t_list), len(kvs))]
    for k, vt, vb in kvs:
        hdr.append(p_str(k))
        hdr.append(struct.pack("<I", vt))
        hdr.append(vb)

    cur_off = 0
    offs = []
    for t_name, t_dims, t_bytes in t_list:
        cur_off = (cur_off + align - 1) & ~(align - 1)
        offs.append(cur_off)
        hdr.append(p_str(t_name))
        hdr.append(struct.pack("<I", len(t_dims)))
        hdr.append(struct.pack(f"<{len(t_dims)}Q", *t_dims))
        hdr.append(struct.pack("<IQ", 0, cur_off))  # 0 = F32
        cur_off += len(t_bytes)

    hdr_b = b"".join(hdr)
    data_start = (len(hdr_b) + align - 1) & ~(align - 1)
    out = [hdr_b]
    if data_start > len(hdr_b):
        out.append(b"\x00" * (data_start - len(hdr_b)))
    written = 0
    for off_i, (_, _, t_bytes) in zip(offs, t_list):
        if off_i > written:
            out.append(b"\x00" * (off_i - written))
            written = off_i
        out.append(t_bytes)
        written += len(t_bytes)
    tail_pad = ((written + align - 1) & ~(align - 1)) - written
    if tail_pad > 0:
        out.append(b"\x00" * tail_pad)
    Path(path).write_bytes(b"".join(out))


def load_imatrix(path: str | Path) -> dict[str, np.ndarray]:
    """Load activation importance vectors from `llama.cpp` `imatrix.dat`, GGUF `imatrix`, `.json`, `.npy`, or `.npz`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"imatrix file not found: {p}")
    sfx = p.suffix.lower()
    if sfx == ".npy":
        arr = np.load(str(p), allow_pickle=False)
        return {"*": sanitize_imatrix_vector(arr)}
    if sfx == ".npz":
        out_npz: dict[str, np.ndarray] = {}
        with np.load(str(p), allow_pickle=False) as zf:
            for k in zf.files:
                out_npz[k] = sanitize_imatrix_vector(zf[k])
        if not out_npz:
            raise ValueError(f"Empty .npz imatrix archive: {p}")
        return out_npz

    raw = p.read_bytes()
    if raw[:4] == b"GGUF":
        return _parse_gguf_imatrix_bytes(raw, str(p))
    if raw[:6] == b"\x93NUMPY":
        import io
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        return {"*": sanitize_imatrix_vector(arr)}

    stripped = raw.lstrip()
    if sfx == ".json" or stripped[:1] in (b"{", b"["):
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            if sfx == ".json":
                raise ValueError(f"Failed to parse JSON imatrix {p}: {exc}") from exc
            obj = None
        if obj is not None:
            if isinstance(obj, list):
                return {"*": sanitize_imatrix_vector(np.asarray(obj, dtype=np.float64))}
            if isinstance(obj, dict):
                inner = obj.get("tensors") if isinstance(obj.get("tensors"), dict) else (
                    obj.get("imatrix") if isinstance(obj.get("imatrix"), dict) else obj
                )
                out_j: dict[str, np.ndarray] = {}
                for k, v in inner.items():
                    if isinstance(v, (list, tuple)):
                        out_j[str(k)] = sanitize_imatrix_vector(np.asarray(v, dtype=np.float64))
                if not out_j:
                    raise ValueError(f"JSON imatrix {p} contains no tensor vectors")
                return out_j
            raise ValueError(f"Unsupported JSON imatrix root type in {p}")

    return _parse_legacy_imatrix_dat(raw, str(p))


_HF_TO_GGUF_ROLE_SUBS: tuple[tuple[str, str], ...] = (
    (".mlp.experts.gate_proj", ".ffn_gate_exps"),
    (".mlp.experts.up_proj", ".ffn_up_exps"),
    (".mlp.experts.gate_up_proj", ".ffn_gate_up_exps"),
    (".mlp.experts.down_proj", ".ffn_down_exps"),
    (".block_sparse_moe.experts.w1", ".ffn_gate_exps"),
    (".block_sparse_moe.experts.w3", ".ffn_up_exps"),
    (".block_sparse_moe.experts.w2", ".ffn_down_exps"),
    (".mlp.gate_proj", ".ffn_gate"),
    (".mlp.up_proj", ".ffn_up"),
    (".mlp.down_proj", ".ffn_down"),
    (".self_attn.q_proj", ".attn_q"),
    (".self_attn.k_proj", ".attn_k"),
    (".self_attn.v_proj", ".attn_v"),
    (".self_attn.o_proj", ".attn_output"),
)


def _normalize_imatrix_role(name: str) -> str:
    role = name[:-7] if name.endswith(".weight") else name
    m = re.match(r"^(?:model\.)?layers\.(\d+)\.(.+)$", role)
    if m:
        role = f"blk.{m.group(1)}.{m.group(2)}"
    for src_s, dst_s in _HF_TO_GGUF_ROLE_SUBS:
        if role.endswith(src_s):
            role = role[: -len(src_s)] + dst_s
            break
    return role


_SHARED_INPUT_ROLE_GROUPS: tuple[tuple[str, ...], ...] = (
    (".ffn_gate_exps", ".ffn_up_exps", ".ffn_gate_up_exps"),
    (".ffn_gate", ".ffn_up"),
    (".attn_q", ".attn_k", ".attn_v"),
)


def _sibling_imatrix_roles(role: str) -> list[str]:
    out: list[str] = []
    for sfx_group in _SHARED_INPUT_ROLE_GROUPS:
        for sfx in sfx_group:
            if role.endswith(sfx):
                stem = role[: -len(sfx)]
                for sib in sfx_group:
                    if sib != sfx:
                        out.append(f"{stem}{sib}")
                return out
    return out


def resolve_tensor_imatrix(
    imatrix_map: dict[str, np.ndarray],
    tensor_name: str,
    dims: tuple[int, ...],
) -> np.ndarray | None:
    """Match `tensor_name` (with GGUF `dims = (ne0, ...)`, `K = dims[0]`) against `imatrix_map`.

    Resolution order:
      1. Exact or HF->GGUF normalized self role match,
      2. Exact or HF->GGUF normalized shared-input sibling role match within the same layer,
      3. Wildcard `"*"` fallback (if shape matches).

    For 3D MoE GGUF tensors `(K, N_out, E)`, accepts only shared `(K,)` / `(1, K)` or exact per-expert `(E, K)` / `(E*K,)`.
    Raises `ValueError` if a matched entry has incompatible dimensions or mismatched expert count.
    """
    if not dims or dims[0] <= 0:
        raise ValueError(f"Invalid tensor dims {dims} for {tensor_name!r}")
    k_cols = int(dims[0])
    if len(dims) == 1:
        allowed_groups: tuple[int, ...] = (1,)
    elif len(dims) == 2:
        d1 = int(dims[1])
        allowed_groups = (1, d1) if d1 > 1 else (1,)
    elif len(dims) == 3:
        n_exps = int(dims[2])
        allowed_groups = (1, n_exps) if n_exps > 1 else (1,)
    else:
        outer = int(math.prod(dims[1:]))
        allowed_groups = (1, outer) if outer > 1 else (1,)

    role = _normalize_imatrix_role(tensor_name)
    norm_index: dict[str, np.ndarray] = {}
    for raw_k, raw_v in imatrix_map.items():
        if raw_k == "*":
            continue
        nr = _normalize_imatrix_role(str(raw_k))
        if nr not in norm_index:
            norm_index[nr] = raw_v

    # 1. Self match (exact raw keys first, then normalized HF/GGUF self role):
    matched: np.ndarray | None = None
    for self_k in (tensor_name, role, f"{role}.weight"):
        if self_k in imatrix_map:
            matched = imatrix_map[self_k]
            break
    if matched is None and role in norm_index:
        matched = norm_index[role]

    # 2. Shared-input sibling match within same layer (exact sibling keys first, then normalized sibling role):
    if matched is None:
        for sib_role in _sibling_imatrix_roles(role):
            if f"{sib_role}.weight" in imatrix_map:
                matched = imatrix_map[f"{sib_role}.weight"]
                break
            if sib_role in imatrix_map:
                matched = imatrix_map[sib_role]
                break
            if sib_role in norm_index:
                matched = norm_index[sib_role]
                break

    # 3. Wildcard fallback:
    if matched is None and "*" in imatrix_map:
        wc = np.asarray(imatrix_map["*"])
        if (wc.ndim == 1 and any(wc.size == g * k_cols for g in allowed_groups)) or (
            wc.ndim == 2 and wc.shape[1] == k_cols and wc.shape[0] in allowed_groups
        ):
            matched = wc

    if matched is None:
        return None

    arr = np.asarray(matched)
    if arr.ndim == 1:
        if arr.size == k_cols:
            return sanitize_imatrix_vector(arr)
        for g in allowed_groups:
            if g > 1 and arr.size == g * k_cols:
                return sanitize_imatrix_vector(arr.reshape(g, k_cols))
        exp_desc = " or ".join(str(g * k_cols) for g in allowed_groups)
        raise ValueError(
            f"imatrix vector length {arr.size} for {tensor_name!r} does not match dims {dims} (expected {exp_desc})"
        )
    if arr.ndim == 2:
        if arr.shape[1] == k_cols and arr.shape[0] in allowed_groups:
            san2 = sanitize_imatrix_vector(arr)
            return san2[0] if san2.shape[0] == 1 else san2
        exp_rows = " or ".join(str(g) for g in allowed_groups)
        raise ValueError(
            f"imatrix 2D shape {arr.shape} incompatible with tensor {tensor_name!r} dims {dims} "
            f"(expected ({exp_rows}, {k_cols}))"
        )
    raise ValueError(f"Unsupported imatrix rank {arr.ndim} for {tensor_name!r}")


def _viterbi4_lanes_imatrix(
    z_lanes: np.ndarray,
    hm8_lanes: np.ndarray,
    b_hi: int,
    b_lo: int,
    top_m: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4-step, 4-state Viterbi with Gosset E8 parity-codebook re-ranking under the exact
    Kronecker-Hadamard block-Hessian `G_8 = (1/8) H_8 diag(h_mod8) H_8` via batched Hadamard column updates."""
    if top_m < 1 or top_m > 32:
        raise ValueError(f"top_m must be in [1, 32], got {top_m}")
    n = z_lanes.shape[0]
    T_hi = TABLES_F32[b_hi]
    T_lo = TABLES_F32[b_lo]
    has_alt01 = T_hi.shape[1] >= 8
    max_hi = T_hi.shape[1] - 1

    dp = np.full((n, 4), 1e30, dtype=np.float32)
    dp[:, 0] = 0.0
    bp_prev = np.zeros((n, 4, 4), dtype=np.int32)
    bp_c = np.zeros((n, 4, 4), dtype=np.uint8)
    bp_u = np.zeros((n, 4, 4, 8), dtype=np.uint8)
    bp_y = np.zeros((n, 4, 4, 8), dtype=np.float32)

    # Match CUDA kernel candidate count: for top_m == 16, evaluate all <=2-flip even masks (16) and <=3-flip odd masks (26)
    m_even = 16 if top_m == 16 else top_m
    m_odd = 26 if top_m == 16 else top_m
    even_b = EVEN_BITS_6[:m_even]
    odd_b = ODD_BITS_6[:m_odd]
    even_f = even_b.astype(np.float32)
    odd_f = odd_b.astype(np.float32)
    h8_tail = H8_MAT[2:, :]  # (6, 8)
    h8_c0 = H8_MAT[0, :]     # (8,)
    h8_c1 = H8_MAT[1, :]     # (8,)

    rn = np.arange(n)
    b8 = np.arange(8)[None, :]
    b_idx3 = np.arange(8)[None, :, None]

    for st in range(4):
        zt = z_lanes[:, st, :]    # (N, 8)
        ht_w = (0.125 * hm8_lanes[:, st, :])[:, None, None, :]  # (N, 1, 1, 8)

        e_hi = (zt[:, None, :4, None] - T_hi[None, :, None, :]) ** 2
        e_lo = (zt[:, None, 4:, None] - T_lo[None, :, None, :]) ** 2
        ie_h = np.argmin(e_hi[:, :, :, 0::2], axis=3) * 2
        io_h = np.argmin(e_hi[:, :, :, 1::2], axis=3) * 2 + 1
        ie_l = np.argmin(e_lo[:, :, :, 0::2], axis=3) * 2
        io_l = np.argmin(e_lo[:, :, :, 1::2], axis=3) * 2 + 1

        ie = np.concatenate([ie_h, ie_l], axis=2).astype(np.uint8)
        io = np.concatenate([io_h, io_l], axis=2).astype(np.uint8)
        de = np.concatenate(
            [
                np.take_along_axis(e_hi, ie_h[..., None], axis=3)[..., 0],
                np.take_along_axis(e_lo, ie_l[..., None], axis=3)[..., 0],
            ],
            axis=2,
        )
        do = np.concatenate(
            [
                np.take_along_axis(e_hi, io_h[..., None], axis=3)[..., 0],
                np.take_along_axis(e_lo, io_l[..., None], axis=3)[..., 0],
            ],
            axis=2,
        )

        pick_o = do[:, :, 2:] < de[:, :, 2:]
        u_tb = np.where(pick_o, io[:, :, 2:], ie[:, :, 2:])  # (N, 8, 6)
        u_ta = np.where(pick_o, ie[:, :, 2:], io[:, :, 2:])  # (N, 8, 6)
        d_tb = np.where(pick_o, do[:, :, 2:], de[:, :, 2:])
        d_ta = np.where(pick_o, de[:, :, 2:], do[:, :, 2:])
        tail_par = (np.sum(u_tb, axis=2) & 1).astype(np.int32)  # (N, 8)
        fix_col1 = np.argmin(d_ta - d_tb, axis=2)               # (N, 8)

        y_tb = np.empty((n, 8, 6), dtype=np.float32)
        y_ta = np.empty((n, 8, 6), dtype=np.float32)
        y_tb[:, :, :2] = T_hi[b_idx3, u_tb[:, :, :2]]
        y_tb[:, :, 2:] = T_lo[b_idx3, u_tb[:, :, 2:]]
        y_ta[:, :, :2] = T_hi[b_idx3, u_ta[:, :, :2]]
        y_ta[:, :, 2:] = T_lo[b_idx3, u_ta[:, :, 2:]]
        dy_tail = y_ta - y_tb  # (N, 8, 6)

        # Precompute Hadamard tail contributions ONCE across all 4 outgoing states!
        # D_H[n, b, c, j] = dy_tail[n, b, c] * H8_MAT[2+c, j] -> (N, 8, 6, 8)
        dh_tail = dy_tail[:, :, :, None] * h8_tail[None, None, :, :]
        delta_h_even = np.matmul(even_f[None, None, :, :], dh_tail)  # (N, 8, M_even, 8)
        delta_h_odd = np.matmul(odd_f[None, None, :, :], dh_tail)    # (N, 8, M_odd, 8)
        # Base tail Hadamard contribution without coords 0,1:
        hb_tail_only = (y_tb - zt[:, None, 2:]) @ h8_tail            # (N, 8, 8)
        dh_fix1 = np.take_along_axis(dh_tail, fix_col1[:, :, None, None], axis=2)[:, :, 0, :]  # (N, 8, 8)

        bank_errs = np.empty((n, 8, 4), dtype=np.float32)
        bank_us = np.empty((n, 8, 4, 8), dtype=np.uint8)
        bank_ys = np.empty((n, 8, 4, 8), dtype=np.float32)

        for os_idx in range(4):
            p0 = os_idx & 1
            p1 = (os_idx >> 1) & 1
            u0_b = io[:, :, 0] if p0 else ie[:, :, 0]
            u1_b = io[:, :, 1] if p1 else ie[:, :, 1]
            y0_b = T_hi[b8, u0_b]
            y1_b = T_hi[b8, u1_b]

            hb = (
                hb_tail_only
                + (y0_b - zt[:, 0:1])[:, :, None] * h8_c0[None, None, :]
                + (y1_b - zt[:, 1:2])[:, :, None] * h8_c1[None, None, :]
            )  # (N, 8, 8)

            mismatch = tail_par != (p0 ^ p1)  # (N, 8)

            # Evaluate even and odd candidate costs with fast elementwise multiply + sum (no einsum!):
            h_ev = hb[:, :, None, :] + delta_h_even
            c_ev = np.sum(ht_w * (h_ev * h_ev), axis=3)  # (N, 8, M_even)
            w_ev = np.argmin(c_ev, axis=2)               # (N, 8)
            best_c_ev = np.take_along_axis(c_ev, w_ev[..., None], axis=2)[..., 0]

            h_od = hb[:, :, None, :] + delta_h_odd
            c_od = np.sum(ht_w * (h_od * h_od), axis=3)  # (N, 8, M_odd)
            w_od = np.argmin(c_od, axis=2)               # (N, 8)
            best_c_od = np.take_along_axis(c_od, w_od[..., None], axis=2)[..., 0]

            best_cost = np.where(mismatch, best_c_od, best_c_ev)
            win_bits = np.where(mismatch[:, :, None], odd_b[w_od], even_b[w_ev])  # (N, 8, 6)
            win_ut = np.where(win_bits, u_ta, u_tb)
            win_u0 = u0_b.copy()
            win_u1 = u1_b.copy()

            if has_alt01:
                hb_par = np.where(mismatch[:, :, None], hb + dh_fix1, hb)
                base_ut = u_tb.copy()
                if np.any(mismatch):
                    mn, mb = np.nonzero(mismatch)
                    fc = fix_col1[mn, mb]
                    base_ut[mn, mb, fc] = u_ta[mn, mb, fc]

                u0_alt = np.clip(
                    u0_b.astype(np.int32) + np.where(zt[:, 0:1] >= y0_b, 2, -2),
                    p0,
                    max_hi - (1 - p0),
                ).astype(np.uint8)
                dy0 = T_hi[b8, u0_alt] - y0_b
                h_a0 = hb_par + dy0[:, :, None] * h8_c0[None, None, :]
                c_a0 = np.sum(ht_w[:, :, 0, :] * (h_a0 * h_a0), axis=2)
                imp0 = (u0_alt != u0_b) & (c_a0 < best_cost)
                if np.any(imp0):
                    best_cost = np.where(imp0, c_a0, best_cost)
                    win_u0 = np.where(imp0, u0_alt, win_u0)
                    win_u1 = np.where(imp0, u1_b, win_u1)
                    win_ut = np.where(imp0[:, :, None], base_ut, win_ut)

                u1_alt = np.clip(
                    u1_b.astype(np.int32) + np.where(zt[:, 1:2] >= y1_b, 2, -2),
                    p1,
                    max_hi - (1 - p1),
                ).astype(np.uint8)
                dy1 = T_hi[b8, u1_alt] - y1_b
                h_a1 = hb_par + dy1[:, :, None] * h8_c1[None, None, :]
                c_a1 = np.sum(ht_w[:, :, 0, :] * (h_a1 * h_a1), axis=2)
                imp1 = (u1_alt != u1_b) & (c_a1 < best_cost)
                if np.any(imp1):
                    best_cost = np.where(imp1, c_a1, best_cost)
                    win_u0 = np.where(imp1, u0_b, win_u0)
                    win_u1 = np.where(imp1, u1_alt, win_u1)
                    win_ut = np.where(imp1[:, :, None], base_ut, win_ut)

            u_win = np.concatenate([win_u0[:, :, None], win_u1[:, :, None], win_ut], axis=2)
            y_win = np.empty((n, 8, 8), dtype=np.float32)
            y_win[:, :, :4] = T_hi[b_idx3, u_win[:, :, :4]]
            y_win[:, :, 4:] = T_lo[b_idx3, u_win[:, :, 4:]]

            bank_errs[:, :, os_idx] = best_cost
            bank_us[:, :, os_idx, :] = u_win
            bank_ys[:, :, os_idx, :] = y_win

        e0 = bank_errs[:, 0::2, :]
        e1 = bank_errs[:, 1::2, :]
        win1 = e1 < e0
        cand_cost = dp[:, :, None] + np.where(win1, e1, e0)
        cand_c = win1.astype(np.uint8)
        cand_u = np.where(win1[..., None], bank_us[:, 1::2], bank_us[:, 0::2])
        cand_y = np.where(win1[..., None], bank_ys[:, 1::2], bank_ys[:, 0::2])

        best_in = np.argmin(cand_cost, axis=1)
        nn = rn[:, None]
        oo = np.arange(4)[None, :]
        dp = cand_cost[nn, best_in, oo]
        bp_prev[:, st, :] = best_in
        bp_c[:, st, :] = cand_c[nn, best_in, oo]
        bp_u[:, st, :, :] = cand_u[nn, best_in, oo, :]
        bp_y[:, st, :, :] = cand_y[nn, best_in, oo, :]

    cur_s = np.argmin(dp, axis=1)
    c_out = np.zeros((n, 4), dtype=np.uint8)
    u_out = np.zeros((n, 4, 8), dtype=np.uint8)
    y_out = np.zeros((n, 4, 8), dtype=np.float32)
    for st in range(3, -1, -1):
        c_out[:, st] = bp_c[rn, st, cur_s]
        u_out[:, st, :] = bp_u[rn, st, cur_s, :]
        y_out[:, st, :] = bp_y[rn, st, cur_s, :]
        cur_s = bp_prev[rn, st, cur_s]
    return c_out, u_out, y_out


DEFAULT_IMATRIX_TOP_M = 16
DEFAULT_IMATRIX_BCD_SWEEPS = 3
DEFAULT_IMATRIX_DAMPING = 1e-2


def _encode_imatrix_block_chunk(
    w_blks: np.ndarray,
    h_full: np.ndarray,
    vtype: int,
    *,
    top_m: int,
    bcd_sweeps: int,
    damping: float,
    pack_bytes: bool,
) -> tuple[bytes | None, np.ndarray]:
    """Encode a bounded `(cur_nb, 128)` chunk of blocks with exact `G_8` + `G_16^-1` BCD + weighted `d*`."""
    b_hi, b_lo = tier_bits(vtype)
    vmax = float(TIER_VMAX[vtype])
    cur_nb = w_blks.shape[0]

    # Normalize h per 128-element block so FP32 block errors never overflow or underflow regardless of h scale:
    h_blk_mean = np.mean(h_full, axis=1, keepdims=True)
    h_blks = h_full / np.maximum(h_blk_mean, 1e-20)

    hm0 = h_blks[:, :64].reshape(cur_nb, 8, 8).mean(axis=1)
    hm1 = h_blks[:, 64:].reshape(cur_nb, 8, 8).mean(axis=1)
    hm0_reg = hm0 + float(damping) * np.mean(hm0, axis=1, keepdims=True)
    hm1_reg = hm1 + float(damping) * np.mean(hm1, axis=1, keepdims=True)
    hm_slice = np.stack([hm0_reg, hm0_reg, hm1_reg, hm1_reg], axis=1)  # (cur_nb, 4, 8)

    hm16_0 = h_blks[:, :64].reshape(cur_nb, 4, 16).mean(axis=1)
    hm16_1 = h_blks[:, 64:].reshape(cur_nb, 4, 16).mean(axis=1)
    inv_hm16_0 = 1.0 / np.maximum(hm16_0 + float(damping) * np.mean(hm16_0, axis=1, keepdims=True), 1e-12)
    inv_hm16_1 = 1.0 / np.maximum(hm16_1 + float(damping) * np.mean(hm16_1, axis=1, keepdims=True), 1e-12)

    blks_rot = rot64_fwd(w_blks.reshape(-1, 64)).reshape(cur_nb, 128)
    slices_x = blks_rot[:, PERM_128].reshape(cur_nb, 4, 4, 8)
    x_flat = slices_x.reshape(cur_nb, 128)

    rms = np.sqrt(np.mean(blks_rot ** 2, axis=1))
    w_rms = np.sqrt(np.mean(h_blks * (w_blks ** 2), axis=1))
    amax = np.max(np.abs(blks_rot), axis=1)

    init_scales = [
        (f32_to_f16_subnormal_safe(rms * (alpha / 16.0)).astype(np.float32), 2)
        for alpha in (0.82, 0.90, 0.96, 1.04, 1.16)
    ]
    init_scales.append((f32_to_f16_subnormal_safe(w_rms * (0.96 / 16.0)).astype(np.float32), 2))
    init_scales.append((f32_to_f16_subnormal_safe(amax / vmax).astype(np.float32), 2))

    best_err = np.full(cur_nb, np.inf, dtype=np.float32)
    best_d = np.zeros(cur_nb, dtype=np.float16)
    best_c = np.zeros((cur_nb, 4, 4), dtype=np.uint8)
    best_u = np.zeros((cur_nb, 4, 4, 8), dtype=np.uint8)
    best_y = np.zeros((cur_nb, 4, 4, 8), dtype=np.float32)

    for d_init, n_passes in init_scales:
        d_cur = d_init.copy()
        for _ in range(n_passes):
            inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
            scaled = (slices_x * inv_d[:, None, None, None]).reshape(-1, 4, 8)
            c_o, u_o, y_o = _viterbi4_lanes(scaled, b_hi, b_lo)
            y_blk = y_o.reshape(cur_nb, 128)
            y_rot = y_blk[:, INV_PERM_128]
            q_in = rot64_inv(y_rot.reshape(-1, 64)).reshape(cur_nb, 128)

            num_u = np.sum(x_flat * y_blk, axis=1)
            den_u = np.sum(y_blk * y_blk, axis=1)
            du_f16 = f32_to_f16_subnormal_safe(np.where(den_u > 0.0, num_u / den_u, 0.0))
            du_f32 = du_f16.astype(np.float32)
            err_u = np.sum(h_blks * ((w_blks - q_in * du_f32[:, None]) ** 2), axis=1)

            num_w = np.sum(h_blks * w_blks * q_in, axis=1)
            den_w = np.sum(h_blks * q_in * q_in, axis=1)
            dw_f16 = f32_to_f16_subnormal_safe(np.where(den_w > 0.0, num_w / den_w, 0.0))
            dw_f32 = dw_f16.astype(np.float32)
            err_w = np.sum(h_blks * ((w_blks - q_in * dw_f32[:, None]) ** 2), axis=1)

            use_w = err_w <= err_u
            d_win_f16 = np.where(use_w, dw_f16, du_f16)
            err_win = np.where(use_w, err_w, err_u)

            imp = err_win < best_err
            if np.any(imp):
                best_err[imp] = err_win[imp]
                best_d[imp] = d_win_f16[imp]
                best_c[imp] = c_o.reshape(cur_nb, 4, 4)[imp]
                best_u[imp] = u_o.reshape(cur_nb, 4, 4, 8)[imp]
                best_y[imp] = y_o.reshape(cur_nb, 4, 4, 8)[imp]
            d_cur = d_win_f16.astype(np.float32)

    d_cur = best_d.astype(np.float32)
    inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
    hm_all4 = np.broadcast_to(hm_slice[:, None, :, :], (cur_nb, 4, 4, 8)).reshape(-1, 4, 8)
    c0, u0, y0 = _viterbi4_lanes_imatrix(
        (slices_x * inv_d[:, None, None, None]).reshape(-1, 4, 8),
        hm_all4,
        b_hi,
        b_lo,
        top_m=top_m,
    )
    y0_rot = y0.reshape(cur_nb, 128)[:, INV_PERM_128]
    q0_in = rot64_inv(y0_rot.reshape(-1, 64)).reshape(cur_nb, 128)
    num0 = np.sum(h_blks * w_blks * q0_in, axis=1)
    den0 = np.sum(h_blks * q0_in * q0_in, axis=1)
    d0_f16 = f32_to_f16_subnormal_safe(np.where(den0 > 0.0, num0 / den0, 0.0))
    d0_f32 = d0_f16.astype(np.float32)
    err0 = np.sum(h_blks * ((w_blks - q0_in * d0_f32[:, None]) ** 2), axis=1)
    imp0 = err0 < best_err
    if np.any(imp0):
        best_err[imp0] = err0[imp0]
        best_d[imp0] = d0_f16[imp0]
        best_c[imp0] = c0.reshape(cur_nb, 4, 4)[imp0]
        best_u[imp0] = u0.reshape(cur_nb, 4, 4, 8)[imp0]
        best_y[imp0] = y0.reshape(cur_nb, 4, 4, 8)[imp0]

    d_cur = best_d.astype(np.float32)
    y_rot_cur = best_y.reshape(cur_nb, 128)[:, INV_PERM_128]
    q_in_cur = rot64_inv(y_rot_cur.reshape(-1, 64)).reshape(cur_nb, 128)

    for _ in range(bcd_sweeps):
        inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
        for q_idx in range(4):
            res_in = w_blks - q_in_cur * d_cur[:, None]
            g_rot = rot64_fwd((h_blks * res_in).reshape(-1, 64)).reshape(cur_nb, 128) * inv_d[:, None]
            g16_0 = g_rot[:, 16 * q_idx : 16 * q_idx + 16]
            g16_1 = g_rot[:, 64 + 16 * q_idx : 64 + 16 * q_idx + 16]
            d16_0 = 0.0625 * (((g16_0 @ H16_MAT) * inv_hm16_0) @ H16_MAT)
            d16_1 = 0.0625 * (((g16_1 @ H16_MAT) * inv_hm16_1) @ H16_MAT)
            delta_q = np.concatenate([d16_0.reshape(cur_nb, 2, 8), d16_1.reshape(cur_nb, 2, 8)], axis=1)
            z_q = best_y[:, q_idx, :, :] + delta_q
            c_new, u_new, y_new = _viterbi4_lanes_imatrix(z_q, hm_slice, b_hi, b_lo, top_m=top_m)

            y_try = best_y.copy()
            y_try[:, q_idx] = y_new
            y_rot_try = y_try.reshape(cur_nb, 128)[:, INV_PERM_128]
            q_in_try = rot64_inv(y_rot_try.reshape(-1, 64)).reshape(cur_nb, 128)
            err_try = np.sum(h_blks * ((w_blks - q_in_try * d_cur[:, None]) ** 2), axis=1)
            imp = err_try < best_err
            if np.any(imp):
                best_err[imp] = err_try[imp]
                best_c[imp, q_idx] = c_new[imp]
                best_u[imp, q_idx] = u_new[imp]
                best_y[imp, q_idx] = y_new[imp]
                q_in_cur[imp] = q_in_try[imp]

        num = np.sum(h_blks * w_blks * q_in_cur, axis=1)
        den = np.sum(h_blks * q_in_cur * q_in_cur, axis=1)
        d_f16 = f32_to_f16_subnormal_safe(np.where(den > 0.0, num / den, 0.0))
        d_try = d_f16.astype(np.float32)
        err_d = np.sum(h_blks * ((w_blks - q_in_cur * d_try[:, None]) ** 2), axis=1)
        imp_d = err_d < best_err
        if np.any(imp_d):
            best_err[imp_d] = err_d[imp_d]
            best_d[imp_d] = d_f16[imp_d]
            d_cur[imp_d] = d_try[imp_d]

    zero_mask = amax == 0.0
    if np.any(zero_mask):
        best_d[zero_mask] = np.float16(0.0)
        best_c[zero_mask] = 0
        best_u[zero_mask] = 0
        best_y[zero_mask, :, :, :4] = TABLES_F32[b_hi][0, 0]
        best_y[zero_mask, :, :, 4:] = TABLES_F32[b_lo][0, 0]

    chunk_blob = (
        b"".join(_pack_canonical_block(vtype, best_d[b], best_c[b], best_u[b]) for b in range(cur_nb))
        if pack_bytes
        else None
    )
    rec_perm = best_y.reshape(cur_nb, 128) * best_d.astype(np.float32)[:, None]
    rec_rot = rec_perm[:, INV_PERM_128]
    rec_blks = rot64_inv(rec_rot.reshape(-1, 64)).reshape(cur_nb, 128)
    return chunk_blob, rec_blks


def encode_canonical_vtq_imatrix_stats(
    w_mat: np.ndarray,
    vtype: int,
    imatrix: np.ndarray,
    *,
    top_m: int = DEFAULT_IMATRIX_TOP_M,
    bcd_sweeps: int = DEFAULT_IMATRIX_BCD_SWEEPS,
    damping: float = DEFAULT_IMATRIX_DAMPING,
    max_chunk_blocks: int = 2048,
    encode_bytes: bool = True,
    return_reconstructed: bool = False,
) -> tuple[bytes | None, np.ndarray | None, float, float]:
    """Chunked, bounded-RAM VTQ 1.1 `--imatrix` Layer-1 encoder returning `(blob, rec_mat, w_err_sum, w_sig_sum)`."""
    if w_mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix [M, K], got shape {w_mat.shape}")
    m_rows, k_cols = w_mat.shape
    if m_rows < 1 or (k_cols % 128) != 0:
        raise ValueError(f"Invalid matrix shape ({m_rows}, {k_cols}); require M >= 1 and K % 128 == 0")
    if not math.isfinite(damping) or damping < 0.0:
        raise ValueError(f"damping must be finite and >= 0, got {damping}")
    if bcd_sweeps < 0:
        raise ValueError(f"bcd_sweeps must be >= 0, got {bcd_sweeps}")
    if max_chunk_blocks < 1:
        raise ValueError(f"max_chunk_blocks must be >= 1, got {max_chunk_blocks}")

    tier_bits(vtype)
    bb = BLOCK_BYTES[vtype]
    nb = k_cols // 128
    n_blocks = m_rows * nb
    h_san = _validate_imatrix_for_matrix(imatrix, m_rows, k_cols)

    out_buf = bytearray(n_blocks * bb) if encode_bytes else None
    rec_full = np.empty((m_rows, k_cols), dtype=np.float32) if return_reconstructed else None
    total_w_err = 0.0
    total_w_sig = 0.0

    rows_step = max(1, max_chunk_blocks // nb)
    for r0 in range(0, m_rows, rows_step):
        r1 = min(m_rows, r0 + rows_step)
        w_rows = np.asarray(w_mat[r0:r1], dtype=np.float32)
        if not np.all(np.isfinite(w_rows)):
            raise ValueError("encode_canonical_vtq_imatrix requires finite input weights")
        h_rows = _slice_imatrix_for_row_range(h_san, m_rows, k_cols, r0, r1)
        row_blocks_total = (r1 - r0) * nb
        w_row_blks = w_rows.reshape(row_blocks_total, 128)
        h_row_blks = h_rows.reshape(row_blocks_total, 128)
        rec_row_blks = np.empty((row_blocks_total, 128), dtype=np.float32)

        for b0 in range(0, row_blocks_total, max_chunk_blocks):
            b1 = min(row_blocks_total, b0 + max_chunk_blocks)
            w_sub = w_row_blks[b0:b1]
            h_sub = h_row_blks[b0:b1]
            c_blob, rec_sub = _encode_imatrix_block_chunk(
                w_sub,
                h_sub,
                vtype,
                top_m=top_m,
                bcd_sweeps=bcd_sweeps,
                damping=damping,
                pack_bytes=encode_bytes,
            )
            if out_buf is not None and c_blob is not None:
                off_start = (r0 * nb + b0) * bb
                out_buf[off_start : off_start + len(c_blob)] = c_blob
            rec_row_blks[b0:b1] = rec_sub

            w64 = w_sub.astype(np.float64)
            r64 = rec_sub.astype(np.float64)
            h64 = h_sub.astype(np.float64)
            total_w_sig += float(np.sum((w64 * w64) * h64))
            total_w_err += float(np.sum(((w64 - r64) ** 2) * h64))

        if rec_full is not None:
            rec_full[r0:r1] = rec_row_blks.reshape(r1 - r0, k_cols)

    return (bytes(out_buf) if out_buf is not None else None), rec_full, total_w_err, total_w_sig


def encode_canonical_vtq_imatrix(
    w_mat: np.ndarray,
    vtype: int,
    imatrix: np.ndarray,
    *,
    top_m: int = DEFAULT_IMATRIX_TOP_M,
    bcd_sweeps: int = DEFAULT_IMATRIX_BCD_SWEEPS,
    damping: float = DEFAULT_IMATRIX_DAMPING,
    max_chunk_blocks: int = 2048,
) -> tuple[bytes, np.ndarray]:
    """VTQ 1.1 Activation-Importance (`--imatrix`) Layer-1 Canonical GGUF Encoder (100% VTQ 1.0 wire-compatible).

    Minimizes input-space activation-weighted distortion `|| (W_hat - W) diag(sqrt(h)) ||_F^2` in bounded
    block chunks (`max_chunk_blocks`) via:
      1. Multi-scale screening (including VTQ 1.0 unweighted + weighted FP16 scale candidates for strict non-regression),
      2. Pre-screened top-M parity-codebook Viterbi search under exact Kronecker-Hadamard `G_8 = (1/8) H_8 diag(h_mod8) H_8`,
      3. Gauss-Seidel Slice-32 Block Coordinate Descent using analytical `G_16^-1` in rotated coordinates, and
      4. Closed-form weighted FP16 block scale `d* = fp16(sum(h * w * q) / sum(h * q^2))` after inverse `R_64^T`.
    """
    blob, rec_mat, _, _ = encode_canonical_vtq_imatrix_stats(
        w_mat,
        vtype,
        imatrix,
        top_m=top_m,
        bcd_sweeps=bcd_sweeps,
        damping=damping,
        max_chunk_blocks=max_chunk_blocks,
        encode_bytes=True,
        return_reconstructed=True,
    )
    assert blob is not None and rec_mat is not None
    return blob, rec_mat


def encode_matrix_vtq_imatrix(
    w_mat: np.ndarray,
    vtype: int,
    imatrix: np.ndarray,
    **kwargs,
) -> tuple[bytes, np.ndarray]:
    """Encode an `[M, K]` float32 matrix (`M % 8 == 0, K % 128 == 0`) with `--imatrix` into Layer-2 Quadpair Super-Tiles."""
    m_rows, k_cols = w_mat.shape
    assert m_rows % 8 == 0 and k_cols % 128 == 0, f"Shape {w_mat.shape} must be multiple of (8, 128)"
    canon_blob, rec_mat = encode_canonical_vtq_imatrix(w_mat, vtype, imatrix, **kwargs)
    qp_blob = pack_canonical_to_qp(canon_blob, m_rows, k_cols, vtype)
    return qp_blob, rec_mat


@dataclass(frozen=True)
class KnapsackItem:
    """One decision group (a single tensor or a tied MoE `gate+up` pair) for optimal mixed-tier bit allocation."""
    name: str
    n_elems: int
    tier_bytes: dict[int, int]
    tier_distortions: dict[int, float]
    member_names: tuple[str, ...] = ()


def _lower_convex_hull(points: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """Compute the strict lower-left Pareto convex hull of `(tier, bytes, distortion)` points."""
    # Sort by increasing bytes, breaking ties by smaller distortion then lower tier ID:
    pts = sorted(points, key=lambda x: (x[1], x[2], x[0]))
    pareto: list[tuple[int, int, float]] = []
    best_e = math.inf
    for t, b, e in pts:
        if pareto and b == pareto[-1][1]:
            continue
        # Strict improvement in distortion required to spend additional bytes:
        if e < best_e - 1e-18:
            pareto.append((t, b, e))
            best_e = e
        elif not pareto:
            pareto.append((t, b, e))
            best_e = e

    hull: list[tuple[int, int, float]] = []
    for pt in pareto:
        while len(hull) >= 2:
            _, b0, e0 = hull[-2]
            _, b1, e1 = hull[-1]
            _, b2, e2 = pt
            # Slope (e1 - e0)/(b1 - b0) vs (e2 - e1)/(b2 - b1); keep hull strictly convex:
            if (e1 - e0) * (b2 - b1) >= (e2 - e1) * (b1 - b0) - 1e-18:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def solve_knapsack_tiers(
    items: list[KnapsackItem],
    budget_bytes: int,
    candidate_tiers: tuple[int, ...] = ALL_TYPES,
    *,
    max_exact_dp_work: int = 25_000_000,
) -> dict[str, object]:
    """Find a mixed-tier VTQ assignment minimizing `sum_g E_g(t_g)` subject to `sum_g B_g(t_g) <= budget_bytes`.

    Exploits the exact `8 * n_blocks` GCD structure of VTQ tiers (`34, 42, 50, 58, 66, 82 B`) to solve the
    Multi-Choice Knapsack Problem to 100% global integer optimality via vectorized Dynamic Programming whenever
    `len(items) * capacity_units <= max_exact_dp_work`, and falls back to a Lagrangian Pareto lower-convex-hull
    breakpoint heuristic with greedy slack + 1-swap local refinement on mega-scale prime-GCD grids.
    """
    if not items:
        raise ValueError("solve_knapsack_tiers requires at least 1 KnapsackItem")
    if not candidate_tiers:
        raise ValueError("candidate_tiers must be non-empty")
    if not isinstance(budget_bytes, (int, np.integer)) or int(budget_bytes) < 0:
        raise ValueError(f"Invalid budget_bytes={budget_bytes}")
    budget_b = int(budget_bytes)

    norm_opts: list[list[tuple[int, int, float]]] = []
    min_total_bytes = 0
    max_total_bytes = 0
    total_elems = 0

    for it in items:
        if it.n_elems <= 0:
            raise ValueError(f"Invalid n_elems={it.n_elems} on item {it.name!r}")
        total_elems += int(it.n_elems)
        pts: list[tuple[int, int, float]] = []
        for t in candidate_tiers:
            if t not in it.tier_bytes or t not in it.tier_distortions:
                continue
            b_val = int(it.tier_bytes[t])
            e_val = float(it.tier_distortions[t])
            if b_val <= 0 or not math.isfinite(e_val) or e_val < 0.0:
                raise ValueError(f"Invalid (bytes={b_val}, distortion={e_val}) on item {it.name!r} tier {t}")
            pts.append((int(t), b_val, e_val))
        if not pts:
            raise ValueError(f"Item {it.name!r} has no valid candidate tiers in {candidate_tiers}")
        # Prune dominated options (higher/equal bytes with higher/equal distortion):
        pts.sort(key=lambda x: (x[1], x[2], x[0]))
        pareto: list[tuple[int, int, float]] = []
        best_e = math.inf
        for t, b, e in pts:
            if pareto and b == pareto[-1][1]:
                continue
            if not pareto or e < best_e - 1e-18:
                pareto.append((t, b, e))
                best_e = e
        norm_opts.append(pareto)
        min_total_bytes += pareto[0][1]
        max_total_bytes += pareto[-1][1]

    if budget_b < min_total_bytes:
        min_bpw = (min_total_bytes * 8.0) / max(1, total_elems)
        req_bpw = (budget_b * 8.0) / max(1, total_elems)
        raise ValueError(
            f"Target byte budget {budget_b} ({req_bpw:.4f} bpw) is below minimum achievable VTQ size "
            f"{min_total_bytes} ({min_bpw:.4f} bpw)"
        )

    n_items = len(items)
    if budget_b >= max_total_bytes:
        chosen_idx = [len(opts) - 1 for opts in norm_opts]
        solver_method = "exact_unconstrained_max_tier"
        lambda_star = 0.0
    else:
        rem_budget = budget_b - min_total_bytes
        deltas_all: list[int] = [
            b - opts[0][1]
            for opts in norm_opts
            for (_, b, _) in opts[1:]
            if b > opts[0][1]
        ]
        unit_gcd = 0
        for d_b in deltas_all:
            unit_gcd = math.gcd(unit_gcd, d_b)
        unit_gcd = max(1, unit_gcd)
        cap_units = rem_budget // unit_gcd

        if cap_units == 0:
            chosen_idx = [0 for _ in norm_opts]
            solver_method = "exact_min_tier"
            lambda_star = math.inf
        elif n_items * (cap_units + 1) <= max_exact_dp_work:
            # Globally exact vectorized 1D Multi-Choice Knapsack DP!
            dp = np.full(cap_units + 1, np.inf, dtype=np.float64)
            dp[0] = 0.0
            back_choice = np.zeros((n_items, cap_units + 1), dtype=np.uint8)

            for g_idx, opts in enumerate(norm_opts):
                b0 = opts[0][1]
                e0 = opts[0][2]
                next_dp = dp + e0
                back_choice[g_idx, :] = 0
                for opt_k in range(1, len(opts)):
                    c_u = (opts[opt_k][1] - b0) // unit_gcd
                    if c_u > cap_units:
                        continue
                    cand = dp[: cap_units + 1 - c_u] + opts[opt_k][2]
                    target_slice = next_dp[c_u:]
                    imp = cand < target_slice - 1e-15
                    if np.any(imp):
                        target_slice[imp] = cand[imp]
                        back_choice[g_idx, c_u:][imp] = opt_k
                dp = next_dp

            # Pick minimum distortion across 0..cap_units (preferring smaller byte usage on exact ties):
            min_dist = float(np.min(dp))
            tol = max(1e-14 * abs(min_dist), 1e-24)
            best_u = int(np.nonzero(dp <= min_dist + tol)[0][0])
            chosen_idx = [0] * n_items
            cur_u = best_u
            for g_idx in range(n_items - 1, -1, -1):
                opt_k = int(back_choice[g_idx, cur_u])
                chosen_idx[g_idx] = opt_k
                cur_u -= (norm_opts[g_idx][opt_k][1] - norm_opts[g_idx][0][1]) // unit_gcd
            assert cur_u == 0
            solver_method = "exact_dp"
            lambda_star = 0.0
        else:
            # Exact Lagrangian lower-convex-hull breakpoint sweep + greedy/DP slack refinement:
            hulls = [_lower_convex_hull(opts) for opts in norm_opts]
            hull_to_opt_idx = [
                [{t: idx for idx, (t, _, _) in enumerate(opts)}[ht] for (ht, _, _) in h]
                for opts, h in zip(norm_opts, hulls)
            ]
            # Start at lambda = +inf (minimum-byte corner of every hull):
            cur_h_pos = [0] * n_items
            cur_bytes = sum(h[0][1] for h in hulls)
            transitions: list[tuple[float, int, int]] = []
            for g_idx, h in enumerate(hulls):
                for hp in range(len(h) - 1):
                    db = h[hp + 1][1] - h[hp][1]
                    de = h[hp][2] - h[hp + 1][2]
                    slope = de / float(db)
                    transitions.append((slope, g_idx, hp + 1))
            # Sweep descending marginal distortion-reduction per byte:
            transitions.sort(key=lambda x: (-x[0], hulls[x[1]][x[2]][1] - hulls[x[1]][x[2] - 1][1], x[1]))
            lambda_star = 0.0
            for slope, g_idx, next_hp in transitions:
                if cur_h_pos[g_idx] != next_hp - 1:
                    continue
                inc_b = hulls[g_idx][next_hp][1] - hulls[g_idx][next_hp - 1][1]
                if cur_bytes + inc_b <= budget_b:
                    cur_bytes += inc_b
                    cur_h_pos[g_idx] = next_hp
                    lambda_star = slope
                else:
                    if lambda_star == 0.0:
                        lambda_star = slope

            chosen_idx = [hull_to_opt_idx[g_idx][cur_h_pos[g_idx]] for g_idx in range(n_items)]
            # Fill any remaining non-hull integer slack greedily by marginal gain per byte:
            while True:
                rem_b = budget_b - cur_bytes
                best_gain_rate = 0.0
                best_move: tuple[int, int, int] | None = None
                for g_idx, opts in enumerate(norm_opts):
                    ci = chosen_idx[g_idx]
                    cb = opts[ci][1]
                    ce = opts[ci][2]
                    for ni in range(ci + 1, len(opts)):
                        db = opts[ni][1] - cb
                        if db <= rem_b:
                            rate = (ce - opts[ni][2]) / float(db)
                            if rate > best_gain_rate:
                                best_gain_rate = rate
                                best_move = (g_idx, ni, db)
                if best_move is None:
                    break
                chosen_idx[best_move[0]] = best_move[1]
                cur_bytes += best_move[2]
            # 1-swap local refinement across non-hull integer steps (bounded to <= 64 passes):
            for _ in range(64):
                rem_b = budget_b - cur_bytes
                best_net_gain = 1e-12
                best_swap: tuple[int, int, int, int, int] | None = None
                down_cands: list[tuple[int, int, int, float]] = []
                up_cands: list[tuple[int, int, int, float]] = []
                for g_idx, opts in enumerate(norm_opts):
                    ci = chosen_idx[g_idx]
                    cb, ce = opts[ci][1], opts[ci][2]
                    for li in range(ci):
                        down_cands.append((g_idx, li, cb - opts[li][1], opts[li][2] - ce))
                    for ui in range(ci + 1, len(opts)):
                        up_cands.append((g_idx, ui, opts[ui][1] - cb, ce - opts[ui][2]))
                for g_dn, li, freed_b, loss_e in down_cands:
                    avail_b = rem_b + freed_b
                    for g_up, ui, cost_b, gain_e in up_cands:
                        if g_dn == g_up or cost_b > avail_b:
                            continue
                        net_gain = gain_e - loss_e
                        if net_gain > best_net_gain:
                            best_net_gain = net_gain
                            best_swap = (g_dn, li, g_up, ui, cost_b - freed_b)
                if best_swap is None:
                    break
                chosen_idx[best_swap[0]] = best_swap[1]
                chosen_idx[best_swap[2]] = best_swap[3]
                cur_bytes += best_swap[4]
            solver_method = "lagrangian_hull_plus_slack"

    item_tiers: dict[str, int] = {}
    tensor_tiers: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    final_bytes = 0
    final_distortion = 0.0

    for it, opts, c_idx in zip(items, norm_opts, chosen_idx):
        vt, b_used, e_used = opts[c_idx]
        item_tiers[it.name] = vt
        members = it.member_names if it.member_names else (it.name,)
        for m_name in members:
            tensor_tiers[m_name] = vt
            t_label = FORMAT_NAMES.get(vt, f"type_{vt}")
            tier_counts[t_label] = tier_counts.get(t_label, 0) + 1
        final_bytes += b_used
        final_distortion += e_used

    assert final_bytes <= budget_b, f"Knapsack exceeded budget: {final_bytes} > {budget_b}"
    return {
        "item_tiers": item_tiers,
        "tensor_tiers": tensor_tiers,
        "tier_histogram": tier_counts,
        "budget_bytes": budget_b,
        "total_bytes": final_bytes,
        "min_possible_bytes": min_total_bytes,
        "max_possible_bytes": max_total_bytes,
        "total_elems": total_elems,
        "effective_bpw": (final_bytes * 8.0) / max(1, total_elems),
        "total_distortion": final_distortion,
        "solver": solver_method,
        "lambda_star": float(lambda_star),
    }


def default_moe_tied_groups(tensor_names: list[str] | tuple[str, ...]) -> list[tuple[str, str]]:
    """Auto-detect paired `(ffn_gate_exps, ffn_up_exps)` tensors within each layer using normalized roles."""
    pair_slots: dict[str, dict[str, str]] = {}
    for name in tensor_names:
        role = _normalize_imatrix_role(str(name))
        if role.endswith(".ffn_gate_exps"):
            pair_slots.setdefault(role[: -len(".ffn_gate_exps")], {})["gate"] = str(name)
        elif role.endswith(".ffn_up_exps"):
            pair_slots.setdefault(role[: -len(".ffn_up_exps")], {})["up"] = str(name)
    out: list[tuple[str, str]] = []
    for lkey in sorted(pair_slots.keys()):
        sl = pair_slots[lkey]
        if "gate" in sl and "up" in sl:
            out.append((sl["gate"], sl["up"]))
    return out


def allocate_model_tiers_knapsack(
    tensors: dict[str, np.ndarray],
    target_bpw: float,
    *,
    imatrix_map: dict[str, np.ndarray] | None = None,
    candidate_tiers: tuple[int, ...] = ALL_TYPES,
    tied_groups: list[tuple[str, ...]] | None = None,
    top_m: int = DEFAULT_IMATRIX_TOP_M,
    bcd_sweeps: int = DEFAULT_IMATRIX_BCD_SWEEPS,
    damping: float = DEFAULT_IMATRIX_DAMPING,
) -> dict[str, object]:
    """Evaluate per-tensor VTQ distortion across `candidate_tiers` (weighted by `imatrix_map` when supplied,
    or exact Frobenius distortion when data-free) and solve the mixed-tier assignment meeting `target_bpw`.
    When `tied_groups` is `None` (default), paired MoE `(ffn_gate_exps, ffn_up_exps)` tensors in the same layer
    are automatically tied; pass `tied_groups=[]` to disable automatic MoE pairing."""
    if not tensors:
        raise ValueError("allocate_model_tiers_knapsack requires non-empty tensors dict")
    if not math.isfinite(target_bpw) or target_bpw <= 0.0:
        raise ValueError(f"Invalid target_bpw={target_bpw}")

    per_t_bytes: dict[str, dict[int, int]] = {}
    per_t_dist: dict[str, dict[int, float]] = {}
    per_t_elems: dict[str, int] = {}

    for name, w_arr in tensors.items():
        w = np.asarray(w_arr, dtype=np.float32)
        if w.ndim < 2 or (w.shape[-1] % 128) != 0:
            raise ValueError(f"Tensor {name!r} shape {w.shape} must have >=2 dims and trailing K % 128 == 0")
        k_cols = int(w.shape[-1])
        m_rows = int(np.prod(w.shape[:-1]))
        w2d = w.reshape(m_rows, k_cols)
        # GGML dims convention for resolve_tensor_imatrix: ne0 = K contiguous
        ggml_dims = (k_cols, *reversed(w.shape[:-1])) if w.ndim > 2 else (k_cols, m_rows)
        h_vec = resolve_tensor_imatrix(imatrix_map, name, ggml_dims) if imatrix_map is not None else None
        n_blocks = m_rows * (k_cols // 128)
        per_t_elems[name] = m_rows * k_cols
        per_t_bytes[name] = {}
        per_t_dist[name] = {}

        for vt in candidate_tiers:
            if h_vec is not None:
                _, _, err, _ = encode_canonical_vtq_imatrix_stats(
                    w2d,
                    vt,
                    h_vec,
                    top_m=top_m,
                    bcd_sweeps=bcd_sweeps,
                    damping=damping,
                    encode_bytes=False,
                    return_reconstructed=False,
                )
            else:
                _, _, err, _ = encode_canonical_vtq_stats(
                    w2d, vt, encode_bytes=False, return_reconstructed=False
                )
            per_t_bytes[name][vt] = n_blocks * BLOCK_BYTES[vt]
            per_t_dist[name][vt] = err

    grouped_seen: set[str] = set()
    items: list[KnapsackItem] = []
    effective_groups = default_moe_tied_groups(list(tensors.keys())) if tied_groups is None else tied_groups
    if effective_groups:
        for grp in effective_groups:
            valid_m = tuple(m for m in grp if m in tensors)
            if not valid_m:
                continue
            for m in valid_m:
                if m in grouped_seen:
                    raise ValueError(f"Duplicate tensor {m!r} in tied_groups")
                grouped_seen.add(m)
            items.append(
                KnapsackItem(
                    name="+".join(valid_m),
                    n_elems=sum(per_t_elems[m] for m in valid_m),
                    tier_bytes={vt: sum(per_t_bytes[m][vt] for m in valid_m) for vt in candidate_tiers},
                    tier_distortions={vt: sum(per_t_dist[m][vt] for m in valid_m) for vt in candidate_tiers},
                    member_names=valid_m,
                )
            )
    for name in tensors:
        if name in grouped_seen:
            continue
        items.append(
            KnapsackItem(
                name=name,
                n_elems=per_t_elems[name],
                tier_bytes=per_t_bytes[name],
                tier_distortions=per_t_dist[name],
                member_names=(name,),
            )
        )

    total_elems = sum(per_t_elems.values())
    budget_bytes = int(math.floor((float(target_bpw) * float(total_elems)) / 8.0 + 1e-9))
    res = solve_knapsack_tiers(items, budget_bytes, candidate_tiers=candidate_tiers)
    res["per_tensor_distortions"] = per_t_dist
    res["per_tensor_bytes"] = per_t_bytes
    return res


def run_self_test(safetensors_path: str = "", tensor_name: str = "layers.0.mlp.gate_proj.weight") -> int:
    print("=== VTQ 1.0 Clean-Room Codec Self-Test (Layer-1 Canonical + Layer-2 QP + LDLQ, Types 64..69) ===")
    st_sample = Path(safetensors_path) if safetensors_path else None
    if st_sample is not None and st_sample.is_file():
        with st_sample.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            info = hdr[tensor_name]
            f.seek(8 + hlen + info["data_offsets"][0])
            u16 = np.frombuffer(f.read(16 * 2048 * 2), dtype=np.uint16)
            w_test = (u16.astype(np.uint32) << 16).view(np.float32).reshape(16, 2048)
        src_desc = f"BF16 safetensors weights ({tensor_name} [16, 2048])"
    else:
        rng = np.random.default_rng(42)
        w_test = rng.normal(0.0, 0.05, size=(16, 2048)).astype(np.float32)
        src_desc = "Synthetic Gaussian weights [16, 2048]"

    print(f"Source: {src_desc}\n")
    expected_min_db = {VTQ_T2: 10.1, VTQ_T2P5: 12.7, VTQ_T3: 15.9, VTQ_T3P5: 18.5, VTQ_T4: 21.8, VTQ_T5: 27.7}

    rng_tail = np.random.default_rng(123)
    w_tail = rng_tail.normal(0.0, 0.05, size=(19, 384)).astype(np.float32)

    for vt in ALL_TYPES:
        t0 = time.time()
        canon_blob, rec_enc = encode_canonical_vtq(w_test, vt)
        rec_canon_dec = decode_canonical_vtq(canon_blob, w_test.shape[0], w_test.shape[1], vt)
        qp_blob = pack_canonical_to_qp(canon_blob, w_test.shape[0], w_test.shape[1], vt)
        rec_qp_dec = decode_matrix_vtq(qp_blob, w_test.shape[0], w_test.shape[1], vt)
        unpacked_canon = unpack_qp_to_canonical(qp_blob, w_test.shape[0], w_test.shape[1], vt)
        dt_ms = (time.time() - t0) * 1000.0

        # Non-multiple-of-8 tail swizzle + decode check (M=19 -> 2 tiles + 3 tail rows, and M=3 -> 0 tiles + 3 tail rows):
        c_tail, rec_tail = encode_canonical_vtq(w_tail, vt)
        qp_tail = pack_canonical_to_qp(c_tail, 19, 384, vt)
        assert unpack_qp_to_canonical(qp_tail, 19, 384, vt) == c_tail, f"Tail swizzle mismatch on {FORMAT_NAMES[vt]}"
        assert float(np.max(np.abs(decode_matrix_vtq(qp_tail, 19, 384, vt) - rec_tail))) == 0.0, (
            f"Tail decode_matrix_vtq mismatch on {FORMAT_NAMES[vt]}"
        )
        c_sub8, rec_sub8 = encode_canonical_vtq(w_tail[:3], vt)
        qp_sub8 = pack_canonical_to_qp(c_sub8, 3, 384, vt)
        assert float(np.max(np.abs(decode_matrix_vtq(qp_sub8, 3, 384, vt) - rec_sub8))) == 0.0, (
            f"Sub-8 decode_matrix_vtq mismatch on {FORMAT_NAMES[vt]}"
        )

        diff_canon = float(np.max(np.abs(rec_enc - rec_canon_dec)))
        diff_qp = float(np.max(np.abs(rec_canon_dec - rec_qp_dec)))
        db = sqnr_db(w_test, rec_qp_dec)
        bpw = (len(qp_blob) * 8.0) / w_test.size
        tb = TILE_BYTES[vt]
        assert tb % 16 == 0 and (tb - 16) % 64 == 0, f"Alignment violation on {vt}"
        assert unpacked_canon == canon_blob, f"Canonical<->QP byte roundtrip mismatch on {FORMAT_NAMES[vt]}"
        assert diff_canon == 0.0 and diff_qp == 0.0, f"Bit-exactness mismatch on {FORMAT_NAMES[vt]}"
        assert db >= expected_min_db[vt], f"SQNR regression on {FORMAT_NAMES[vt]}: {db:.3f} < {expected_min_db[vt]}"
        print(
            f"  [PASS] {FORMAT_NAMES[vt]:8s} (id={vt}, blk={BLOCK_BYTES[vt]:2d} B, tile={tb:3d} B, {bpw:.3f} bpw) | "
            f"SQNR = {db:6.3f} dB | canon==qp diff = {max(diff_canon, diff_qp):.1e} | {dt_ms:6.1f} ms"
        )

    # Verify Block-8/32 Cholesky LDLQ activation-aware output SQNR gain on correlated activations:
    rng_h = np.random.default_rng(7)
    w_small = rng_h.normal(0.0, 0.04, size=(16, 256)).astype(np.float32)
    # Correlated calibration activations X [512, 256] (AR(1) + channel scale anisotropy):
    z = rng_h.normal(0.0, 1.0, size=(512, 256)).astype(np.float32)
    for col in range(1, 256):
        z[:, col] = 0.82 * z[:, col - 1] + np.sqrt(1.0 - 0.82 ** 2) * z[:, col]
    ch_gain = np.exp(np.linspace(-1.2, 1.8, 256)).astype(np.float32)
    x_cal = z * ch_gain[None, :]
    hess = (x_cal.T @ x_cal) / float(x_cal.shape[0])
    y_ref = w_small @ x_cal.T

    _, w_plain = encode_canonical_vtq(w_small, VTQ_T2)
    blob_ldlq, w_ldlq = encode_canonical_vtq_ldlq(w_small, VTQ_T2, hess, damping=1e-2)
    w_ldlq_dec = decode_canonical_vtq(blob_ldlq, 16, 256, VTQ_T2)
    assert float(np.max(np.abs(w_ldlq - w_ldlq_dec))) == 0.0
    out_db_plain = sqnr_db(y_ref, w_plain @ x_cal.T)
    out_db_ldlq = sqnr_db(y_ref, w_ldlq_dec @ x_cal.T)
    gain_db = out_db_ldlq - out_db_plain
    print(
        f"\n  [PASS] LDLQ Hessian Feedback Check (VTQ_T2 2.125 bpw, correlated X): "
        f"Output WX SQNR {out_db_plain:.2f} dB -> {out_db_ldlq:.2f} dB (+{gain_db:.2f} dB)"
    )
    assert gain_db >= 1.5, f"Expected LDLQ output SQNR gain >= 1.5 dB, got {gain_db:.2f} dB"

    # Verify ill-conditioned rank-deficient + 1e-7*I PD Hessian with damping=0 succeeds in FP64 rotation:
    rng_pd = np.random.default_rng(7)
    x_pd = rng_pd.standard_normal((64, 128))
    h_pd = (x_pd.T @ x_pd) / 64.0 + 1e-7 * np.eye(128, dtype=np.float64)
    u_pd, d_pd = prepare_ldlq_factors(h_pd, damping=0.0)
    assert u_pd.shape == (128, 128) and d_pd.shape == (128,) and float(np.min(d_pd)) > 0.0

    # Verify VTQ 1.1 Activation-Importance (--imatrix) Kronecker-Hadamard solver + dat/GGUF I/O + Knapsack solver:
    rng_im = np.random.default_rng(202611)
    w_im = (rng_im.normal(0.0, 0.035, size=(16, 256)) * (1.0 + 0.25 * rng_im.standard_normal((1, 256)))).astype(np.float32)
    h_im = np.exp(rng_im.normal(0.0, 1.3, size=256)).astype(np.float32)
    h_im[rng_im.choice(256, size=8, replace=False)] *= 120.0

    _, rec_base_t2 = encode_canonical_vtq(w_im, VTQ_T2)
    blob_im_t2, rec_im_t2 = encode_canonical_vtq_imatrix(w_im, VTQ_T2, h_im)
    dec_im_t2 = decode_canonical_vtq(blob_im_t2, 16, 256, VTQ_T2)
    assert float(np.max(np.abs(rec_im_t2 - dec_im_t2))) == 0.0, "VTQ 1.1 imatrix canonical decode bit-exact mismatch"
    qp_im_t2, rec_qp_im_t2 = encode_matrix_vtq_imatrix(w_im, VTQ_T2, h_im)
    assert float(np.max(np.abs(decode_matrix_vtq(qp_im_t2, 16, 256, VTQ_T2) - rec_qp_im_t2))) == 0.0

    db_im_base = weighted_sqnr_db(w_im, rec_base_t2, h_im)
    db_im_v11 = weighted_sqnr_db(w_im, dec_im_t2, h_im)
    im_gain = db_im_v11 - db_im_base
    print(
        f"  [PASS] VTQ 1.1 --imatrix Check (VTQ_T2 2.125 bpw, heavy-tailed h): "
        f"Weighted SQNR {db_im_base:.2f} dB -> {db_im_v11:.2f} dB (+{im_gain:.2f} dB)"
    )
    assert im_gain >= 3.0, f"Expected VTQ 1.1 --imatrix gain >= 3.0 dB, got {im_gain:.2f} dB"

    # Verify Knapsack mixed-tier solver beats uniform tier at matched 2.625 bpw budget across heterogeneous layers:
    sens_scales = [3.5, 0.4, 2.2, 0.3, 1.4, 0.35]
    het_tensors = {
        f"blk.{idx}.ffn_down_exps.weight": (rng_im.normal(0.0, 0.02 * sc, size=(8, 256))).astype(np.float32)
        for idx, sc in enumerate(sens_scales)
    }
    het_imatrix = {
        name: sanitize_imatrix_vector(np.exp(rng_im.normal(0.0, 1.1, size=256)) * (sc ** 2))
        for (name, _), sc in zip(het_tensors.items(), sens_scales)
    }
    ks_plan = allocate_model_tiers_knapsack(het_tensors, target_bpw=2.625, imatrix_map=het_imatrix)
    ks_dist = float(ks_plan["total_distortion"])
    unif_t2p5_dist = sum(float(ks_plan["per_tensor_distortions"][n][VTQ_T2P5]) for n in het_tensors)
    ks_gain_db = 10.0 * math.log10(max(unif_t2p5_dist, 1e-30) / max(ks_dist, 1e-30))
    assert float(ks_plan["effective_bpw"]) <= 2.625 + 1e-9
    assert ks_gain_db >= 1.5, f"Expected Knapsack gain >= 1.5 dB over uniform T2P5, got {ks_gain_db:.2f} dB"
    print(
        f"  [PASS] VTQ 1.1 --knapsack Check (target=2.625 bpw -> {ks_plan['effective_bpw']:.3f} bpw, "
        f"solver={ks_plan['solver']}): +{ks_gain_db:.2f} dB vs uniform VTQ_T2P5 ({ks_plan['tier_histogram']})"
    )

    print("\nALL 6 VTQ TIERS + CANONICAL<->QP SWIZZLE + CHOLESKY LDLQ + VTQ 1.1 IMATRIX & KNAPSACK PASSED.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="VTQ 1.0 Reference Codec, LDLQ & Verifier")
    ap.add_argument("--self-test", action="store_true", help="Run full 6-tier bit-exactness, swizzle & LDLQ verification")
    ap.add_argument("--safetensors", default="", help="Optional BF16 .safetensors file to sample [16, 2048] weights from")
    ap.add_argument("--tensor", default="layers.0.mlp.gate_proj.weight", help="Tensor key inside --safetensors")
    ap.add_argument("--dump-test-vectors", default="", help="Optional path to dump canonical binary test vectors for C++ cross-check")
    ap.add_argument("--dump-imatrix-test-vectors", default="", help="Optional path to dump VTQ 1.1 --imatrix binary test vectors for VTQ 1.0 C++ decoder parity check")
    args = ap.parse_args()
    if args.dump_imatrix_test_vectors:
        out_p = Path(args.dump_imatrix_test_vectors)
        rng = np.random.default_rng(202611)
        w = rng.normal(0.0, 0.05, size=(5, 384)).astype(np.float32)
        h = np.exp(rng.normal(0.0, 1.4, size=384)).astype(np.float32)
        h[rng.choice(384, size=12, replace=False)] *= 180.0
        parts = [struct.pack("<4sii", b"VTQV", 5, 384)]
        for vt in ALL_TYPES:
            c_blob, rec = encode_canonical_vtq_imatrix(w, vt, h)
            rec_bytes = np.ascontiguousarray(rec, dtype="<f4").tobytes()
            parts.append(struct.pack("<ii", int(vt), len(c_blob)))
            parts.append(c_blob)
            parts.append(rec_bytes)
        out_p.write_bytes(b"".join(parts))
        print(f"Wrote VTQ 1.1 --imatrix cross-language test vectors to {out_p}")
        raise SystemExit(0)
    if args.dump_test_vectors:
        out_p = Path(args.dump_test_vectors)
        rng = np.random.default_rng(2026)
        w = rng.normal(0.0, 0.05, size=(3, 256)).astype(np.float32)
        if out_p.suffix == ".bin":
            parts = [struct.pack("<4sii", b"VTQV", 3, 256)]
            for vt in ALL_TYPES:
                c_blob, rec = encode_canonical_vtq(w, vt)
                rec_bytes = np.ascontiguousarray(rec, dtype="<f4").tobytes()
                parts.append(struct.pack("<ii", int(vt), len(c_blob)))
                parts.append(c_blob)
                parts.append(rec_bytes)
            out_p.write_bytes(b"".join(parts))
        else:
            payload = {"m": 3, "k": 256, "tiers": {}}
            for vt in ALL_TYPES:
                c_blob, rec = encode_canonical_vtq(w, vt)
                payload["tiers"][str(vt)] = {
                    "hex": c_blob.hex(),
                    "rec_f32": rec.reshape(-1).tolist(),
                }
            out_p.write_text(json.dumps(payload), encoding="utf-8")
        print(f"Wrote VTQ cross-language test vectors to {out_p}")
        raise SystemExit(0)
    if args.self_test:
        raise SystemExit(run_self_test(args.safetensors, args.tensor))
    ap.print_help()
