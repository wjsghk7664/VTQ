#!/usr/bin/env python3
"""VTQ 1.0 Clean-Room Reference Encoder, Bitstream Packer/Decoder, LDLQ & Verification Suite.

Implements both layers of the VTQ 1.0 specification (GGUF band 64..69: VTQ_T2 .. VTQ_T5):
  - Layer 1: Canonical 128-element row-major GGUF disk blocks (34..82 B, all-topology sliceable)
  - Layer 2: Pre-Swizzled [M=8 x K=128] Volta Quadpair Super-Tiles (272..656 B, 16B/64B aligned)
  - Multi-scale grid + 2-pass monotonic least-squares FP16 scale solver
  - Block-8 Cholesky LDLQ Hessian error-feedback encoder for activation-aware conversion
  - 0x6000 exact Direct-HMMA FP16 byte reconstruction (zero centre residual)

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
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
    """Exact 4-step, 4-state Viterbi over (N_lanes, 4, 8) scaled lane slices."""
    n = x_lanes.shape[0]
    T_hi = TABLES_F32[b_hi]
    T_lo = TABLES_F32[b_lo]

    dp = np.full((n, 4), 1e30, dtype=np.float32)
    dp[:, 0] = 0.0
    bp_prev = np.zeros((n, 4, 4), dtype=np.int32)
    bp_c    = np.zeros((n, 4, 4), dtype=np.uint8)
    bp_u    = np.zeros((n, 4, 4, 8), dtype=np.uint8)
    bp_y    = np.zeros((n, 4, 4, 8), dtype=np.float32)

    for st in range(4):
        xt = x_lanes[:, st, :]
        wt = w_lanes[:, st, :] if w_lanes is not None else None
        cand_cost = np.full((n, 4, 4), 1e30, dtype=np.float32)
        cand_c    = np.zeros((n, 4, 4), dtype=np.uint8)
        cand_u    = np.zeros((n, 4, 4, 8), dtype=np.uint8)
        cand_y    = np.zeros((n, 4, 4, 8), dtype=np.float32)

        for s in range(4):
            e0, u0, y0 = _step_4out_closed_form(xt, T_hi[2 * s + 0], T_lo[2 * s + 0], wt)
            e1, u1, y1 = _step_4out_closed_form(xt, T_hi[2 * s + 1], T_lo[2 * s + 1], wt)
            win1 = e1 < e0
            cand_cost[:, s, :] = dp[:, s][:, None] + np.where(win1, e1, e0)
            cand_c[:, s, :]    = win1.astype(np.uint8)
            cand_u[:, s, :, :] = np.where(win1[:, :, None], u1, u0)
            cand_y[:, s, :, :] = np.where(win1[:, :, None], y1, y0)

        best_in = np.argmin(cand_cost, axis=1)
        nn = np.arange(n)[:, None]
        oo = np.arange(4)[None, :]
        dp = cand_cost[nn, best_in, oo]
        bp_prev[:, st, :] = best_in
        bp_c[:, st, :]    = cand_c[nn, best_in, oo]
        bp_u[:, st, :, :] = cand_u[nn, best_in, oo, :]
        bp_y[:, st, :, :] = cand_y[nn, best_in, oo, :]

    cur_s = np.argmin(dp, axis=1)
    c_out = np.zeros((n, 4), dtype=np.uint8)
    u_out = np.zeros((n, 4, 8), dtype=np.uint8)
    y_out = np.zeros((n, 4, 8), dtype=np.float32)
    ar = np.arange(n)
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


def encode_canonical_vtq(w_mat: np.ndarray, vtype: int) -> tuple[bytes, np.ndarray]:
    """Encode an [M, K] float32 matrix (any M >= 1, K % 128 == 0) into Layer-1 Canonical GGUF blocks
    using multi-scale candidate grid + 2-pass monotonic least-squares FP16 scale selection."""
    m_rows, k_cols = w_mat.shape
    assert m_rows >= 1 and k_cols % 128 == 0, f"K={k_cols} must be divisible by 128"
    if not np.all(np.isfinite(w_mat)):
        raise ValueError("encode_canonical_vtq requires finite input weights")
    b_hi, b_lo = tier_bits(vtype)
    vmax = float(TIER_VMAX[vtype])

    n_blocks = m_rows * (k_cols // 128)
    blks_rot = rot64_fwd(w_mat.reshape(-1, 64)).reshape(n_blocks, 128)
    # Reorder each 128-elem block into [4 slices q, 4 steps st, 8 elems]:
    slices_x = blks_rot[:, PERM_128].reshape(n_blocks, 4, 4, 8)

    rms = np.sqrt(np.mean(blks_rot ** 2, axis=1))
    amax = np.max(np.abs(blks_rot), axis=1)

    # 6-point candidate initial scale grid (5 RMS multipliers + 1 outlier-unclipped anchor):
    cand_list = [f32_to_f16_subnormal_safe(rms * (alpha / 16.0)).astype(np.float32)
                 for alpha in (0.82, 0.90, 0.96, 1.04, 1.16)]
    cand_list.append(f32_to_f16_subnormal_safe(amax / vmax).astype(np.float32))

    best_err = np.full(n_blocks, np.inf, dtype=np.float32)
    best_d = np.zeros(n_blocks, dtype=np.float16)
    best_c = np.zeros((n_blocks, 4, 4), dtype=np.uint8)
    best_u = np.zeros((n_blocks, 4, 4, 8), dtype=np.uint8)
    best_y = np.zeros((n_blocks, 4, 4, 8), dtype=np.float32)

    x_flat = slices_x.reshape(n_blocks, 128)

    for d_init in cand_list:
        d_cur = d_init.copy()
        for _ in range(2):
            inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
            scaled = (slices_x * inv_d[:, None, None, None]).reshape(-1, 4, 8)
            c_out, u_out, y_out = _viterbi4_lanes(scaled, b_hi, b_lo)
            y_blk = y_out.reshape(n_blocks, 128)
            num = np.sum(x_flat * y_blk, axis=1)
            den = np.sum(y_blk * y_blk, axis=1)
            d_refit_f16 = f32_to_f16_subnormal_safe(np.where(den > 0.0, num / den, 0.0))
            d_refit = d_refit_f16.astype(np.float32)

            err = np.sum((x_flat - y_blk * d_refit[:, None]) ** 2, axis=1)
            imp = err < best_err
            if np.any(imp):
                best_err[imp] = err[imp]
                best_d[imp] = d_refit_f16[imp]
                best_c[imp] = c_out.reshape(n_blocks, 4, 4)[imp]
                best_u[imp] = u_out.reshape(n_blocks, 4, 4, 8)[imp]
                best_y[imp] = y_out.reshape(n_blocks, 4, 4, 8)[imp]
            d_cur = d_refit

    # Zero-input block exact handling:
    zero_mask = (amax == 0.0)
    if np.any(zero_mask):
        best_d[zero_mask] = np.float16(0.0)

    chunks = [_pack_canonical_block(vtype, best_d[b], best_c[b], best_u[b]) for b in range(n_blocks)]
    rec_perm = best_y.reshape(n_blocks, 128) * best_d.astype(np.float32)[:, None]
    rec_rot = rec_perm[:, INV_PERM_128]
    rec_mat = rot64_inv(rec_rot.reshape(-1, 64)).reshape(m_rows, k_cols)
    return b"".join(chunks), rec_mat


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

    print("\nALL 6 VTQ 1.0 TIERS + CANONICAL<->QP SWIZZLE + CHOLESKY LDLQ PASSED.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="VTQ 1.0 Reference Codec, LDLQ & Verifier")
    ap.add_argument("--self-test", action="store_true", help="Run full 6-tier bit-exactness, swizzle & LDLQ verification")
    ap.add_argument("--safetensors", default="", help="Optional BF16 .safetensors file to sample [16, 2048] weights from")
    ap.add_argument("--tensor", default="layers.0.mlp.gate_proj.weight", help="Tensor key inside --safetensors")
    ap.add_argument("--dump-test-vectors", default="", help="Optional path to dump canonical binary test vectors for C++ cross-check")
    args = ap.parse_args()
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
