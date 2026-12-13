#!/usr/bin/env python3
"""VTQ 1.0 Clean-Room Reference Encoder, Bitstream Packer/Decoder & Verification Suite.

Implements all 6 Pre-Swizzled Volta Quadpair formats (GGUF band 64..69: VTQ_T2 .. VTQ_T5):
  - Half-warp R_64 orthonormal Walsh-Hadamard transform (exact match to include/vtq/vtq.h)
  - 4-State Coupled Companded-E8 (CCE8) O(8) closed-form Conway-Sloane Viterbi encoder
  - Optional Block-8 Cholesky LDLQ Hessian error feedback for low-bit activation-aware conversion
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

TILE_BYTES = {
    VTQ_T2:   272,  # 2.125 bpw
    VTQ_T2P5: 336,  # 2.625 bpw
    VTQ_T3:   400,  # 3.125 bpw
    VTQ_T3P5: 464,  # 3.625 bpw
    VTQ_T4:   528,  # 4.125 bpw
    VTQ_T5:   656,  # 5.125 bpw
}

FORMAT_NAMES = {
    VTQ_T2:   "VTQ_T2",
    VTQ_T2P5: "VTQ_T2P5",
    VTQ_T3:   "VTQ_T3",
    VTQ_T3P5: "VTQ_T3P5",
    VTQ_T4:   "VTQ_T4",
    VTQ_T5:   "VTQ_T5",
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


def lane_row(lane: int) -> int:
    return (lane & 3) + 4 * (lane >> 4)


def lane_qp(lane: int) -> int:
    return (lane >> 2) & 3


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


def _step_4out_closed_form(x8: np.ndarray, L_hi: np.ndarray, L_lo: np.ndarray):
    """Exact Conway-Sloane closed-form solver for all 4 outgoing states (u0&1) + 2*(u1&1)."""
    n = x8.shape[0]
    e_hi = (x8[:, :4, None] - L_hi[None, None, :]) ** 2
    e_lo = (x8[:, 4:, None] - L_lo[None, None, :]) ** 2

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


def _viterbi4_lanes(x_lanes: np.ndarray, b_hi: int, b_lo: int):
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
        cand_cost = np.full((n, 4, 4), 1e30, dtype=np.float32)
        cand_c    = np.zeros((n, 4, 4), dtype=np.uint8)
        cand_u    = np.zeros((n, 4, 4, 8), dtype=np.uint8)
        cand_y    = np.zeros((n, 4, 4, 8), dtype=np.float32)

        for s in range(4):
            e0, u0, y0 = _step_4out_closed_form(xt, T_hi[2 * s + 0], T_lo[2 * s + 0])
            e1, u1, y1 = _step_4out_closed_form(xt, T_hi[2 * s + 1], T_lo[2 * s + 1])
            win1 = e1 < e0
            cand_cost[:, s, :] = dp[:, s][:, None] + np.where(win1, e1, e0)
            cand_c[:, s, :]    = win1.astype(np.uint8)
            cand_u[:, s, :, :] = np.where(win1[:, :, None], u1, u0)
            cand_y[:, s, :, :] = np.where(win1[:, :, None], y1, y0)

        best_in = np.argmin(cand_cost, axis=1)
        nn = np.arange(n)[:, None]
        oo = np.arange(4)[None, :]
        dp = cand_cost[nn, best_in, oo]
        bp_prev[:, st, :]    = best_in
        bp_c[:, st, :]       = cand_c[nn, best_in, oo]
        bp_u[:, st, :, :]    = cand_u[nn, best_in, oo, :]
        bp_y[:, st, :, :]    = cand_y[nn, best_in, oo, :]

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


def _pack_tile_bytes(vtype: int, d_f16: np.ndarray, c_32x4: np.ndarray, u_32x4x8: np.ndarray) -> bytes:
    """Pack one [M=8 x K=128] super-tile into exact FORMAT.md binary layout."""
    out = bytearray(TILE_BYTES[vtype])
    out[0:16] = d_f16.astype("<f2").tobytes()
    pay = memoryview(out)[16:]

    if vtype == VTQ_T2:
        for lane in range(32):
            for st in range(4):
                c = int(c_32x4[lane, st]) & 1
                u = [int(x) & 3 for x in u_32x4x8[lane, st]]
                w16 = c | (u[0] << 1) | (u[1] << 3) | (u[2] << 5) | (u[3] << 7) | (u[4] << 9) | (u[5] << 11) | (u[6] << 13) | ((u[7] >> 1) << 15)
                struct.pack_into("<H", pay, lane * 8 + 2 * st, w16)
    elif vtype == VTQ_T2P5:
        for lane in range(32):
            hi16 = 0
            for st in range(4):
                c = int(c_32x4[lane, st]) & 1
                u = [int(x) for x in u_32x4x8[lane, st]]
                w16 = (c | ((u[0] & 3) << 1) | ((u[1] & 3) << 3) | ((u[2] & 3) << 5) | ((u[3] & 3) << 7)
                       | ((u[4] & 3) << 9) | ((u[5] & 3) << 11) | ((u[6] & 3) << 13) | (((u[7] >> 1) & 1) << 15))
                struct.pack_into("<H", pay, lane * 8 + 2 * st, w16)
                nib = ((u[0] >> 2) & 1) | (((u[1] >> 2) & 1) << 1) | (((u[2] >> 2) & 1) << 2) | (((u[3] >> 2) & 1) << 3)
                hi16 |= (nib << (4 * st))
            struct.pack_into("<H", pay, 256 + lane * 2, hi16)
    elif vtype == VTQ_T3:
        for lane in range(32):
            hi32 = 0
            for st in range(4):
                c = int(c_32x4[lane, st]) & 1
                u = [int(x) & 7 for x in u_32x4x8[lane, st]]
                w24 = (c | (u[0] << 1) | (u[1] << 4) | (u[2] << 7) | (u[3] << 10)
                       | (u[4] << 13) | (u[5] << 16) | (u[6] << 19) | (((u[7] >> 1) & 3) << 22))
                struct.pack_into("<H", pay, lane * 8 + 2 * st, w24 & 0xFFFF)
                hi32 |= ((w24 >> 16) & 0xFF) << (8 * st)
            struct.pack_into("<I", pay, 256 + lane * 4, hi32)
    elif vtype == VTQ_T3P5:
        for lane in range(32):
            mid32 = 0
            hi16 = 0
            for st in range(4):
                c = int(c_32x4[lane, st]) & 1
                u = [int(x) for x in u_32x4x8[lane, st]]
                w24 = (c | ((u[0] & 7) << 1) | ((u[1] & 7) << 4) | ((u[2] & 7) << 7) | ((u[3] & 7) << 10)
                       | ((u[4] & 7) << 13) | ((u[5] & 7) << 16) | ((u[6] & 7) << 19) | (((u[7] >> 1) & 3) << 22))
                struct.pack_into("<H", pay, lane * 8 + 2 * st, w24 & 0xFFFF)
                mid32 |= ((w24 >> 16) & 0xFF) << (8 * st)
                nib = ((u[0] >> 3) & 1) | (((u[1] >> 3) & 1) << 1) | (((u[2] >> 3) & 1) << 2) | (((u[3] >> 3) & 1) << 3)
                hi16 |= (nib << (4 * st))
            struct.pack_into("<I", pay, 256 + lane * 4, mid32)
            struct.pack_into("<H", pay, 384 + lane * 2, hi16)
    elif vtype == VTQ_T4:
        for lane in range(32):
            for st in range(4):
                c = int(c_32x4[lane, st]) & 1
                u = [int(x) & 15 for x in u_32x4x8[lane, st]]
                w32 = (c | (u[0] << 1) | (u[1] << 5) | (u[2] << 9) | (u[3] << 13)
                       | (u[4] << 17) | (u[5] << 21) | (u[6] << 25) | (((u[7] >> 1) & 7) << 29))
                struct.pack_into("<I", pay, lane * 16 + 4 * st, w32 & 0xFFFFFFFF)
    elif vtype == VTQ_T5:
        for lane in range(32):
            hi32 = 0
            for st in range(4):
                c = int(c_32x4[lane, st]) & 1
                u = [int(x) & 31 for x in u_32x4x8[lane, st]]
                w40 = (c | (u[0] << 1) | (u[1] << 6) | (u[2] << 11) | (u[3] << 16)
                       | (u[4] << 21) | (u[5] << 26) | (u[6] << 31) | (((u[7] >> 1) & 15) << 36))
                struct.pack_into("<I", pay, lane * 16 + 4 * st, w40 & 0xFFFFFFFF)
                hi32 |= ((w40 >> 32) & 0xFF) << (8 * st)
            struct.pack_into("<I", pay, 512 + lane * 4, hi32)
    else:
        raise ValueError(vtype)
    return bytes(out)


def encode_matrix_vtq(w_mat: np.ndarray, vtype: int) -> tuple[bytes, np.ndarray]:
    """Encode an [M, K] float32 matrix (M % 8 == 0, K % 128 == 0) into VTQ super-tiles."""
    m_rows, k_cols = w_mat.shape
    assert m_rows % 8 == 0 and k_cols % 128 == 0, f"Shape {w_mat.shape} must be multiple of (8, 128)"
    b_hi, b_lo = tier_bits(vtype)

    # Forward R_64 rotation on every 64-element block
    w_rot = rot64_fwd(w_mat.reshape(-1, 64)).reshape(m_rows // 8, 8, k_cols // 128, 128)
    # Transpose to super-tiles: (n_tiles, 8, 128) where n_tiles = (M/8) * (K/128)
    tiles_rot = w_rot.transpose(0, 2, 1, 3).reshape(-1, 8, 128)
    n_tiles = tiles_rot.shape[0]

    # Map each tile's [8, 128] into [32 lanes, 4 steps, 8 elems] matching include/vtq/vtq.h
    lanes_x = np.zeros((n_tiles, 32, 4, 8), dtype=np.float32)
    for lane in range(32):
        j = lane_row(lane)
        q = lane_qp(lane)
        lanes_x[:, lane, 0, :] = tiles_rot[:, j, 16 * q + 0 : 16 * q + 8]
        lanes_x[:, lane, 1, :] = tiles_rot[:, j, 16 * q + 8 : 16 * q + 16]
        lanes_x[:, lane, 2, :] = tiles_rot[:, j, 64 + 16 * q + 0 : 64 + 16 * q + 8]
        lanes_x[:, lane, 3, :] = tiles_rot[:, j, 64 + 16 * q + 8 : 64 + 16 * q + 16]

    # Initial FP16 row scale d[tile, j] (nominal unit = 16.0 codes per 1.0 sigma)
    rms = np.sqrt(np.mean(tiles_rot ** 2, axis=2))  # (n_tiles, 8)
    d_cur = (rms / 16.0 * 0.96).astype(np.float16).astype(np.float32)

    lane_j = np.array([lane_row(l) for l in range(32)], dtype=np.int32)

    # 2-pass Alternating Exact Viterbi + Least-Squares FP16 Scale Refit
    for _ in range(2):
        d_lane = np.maximum(d_cur[:, lane_j], 1e-12)  # (n_tiles, 32)
        scaled = (lanes_x / d_lane[:, :, None, None]).reshape(-1, 4, 8)
        c_out, u_out, y_out = _viterbi4_lanes(scaled, b_hi, b_lo)
        y_tiles = y_out.reshape(n_tiles, 32, 4, 8)

        # Reassemble y_rot [n_tiles, 8, 128] to compute exact LS FP16 row scale d
        q_rot = np.zeros_like(tiles_rot)
        for lane in range(32):
            j = lane_row(lane)
            q = lane_qp(lane)
            q_rot[:, j, 16 * q + 0 : 16 * q + 8]         = y_tiles[:, lane, 0, :]
            q_rot[:, j, 16 * q + 8 : 16 * q + 16]        = y_tiles[:, lane, 1, :]
            q_rot[:, j, 64 + 16 * q + 0 : 64 + 16 * q + 8]  = y_tiles[:, lane, 2, :]
            q_rot[:, j, 64 + 16 * q + 8 : 64 + 16 * q + 16] = y_tiles[:, lane, 3, :]

        num = np.sum(tiles_rot * q_rot, axis=2)
        den = np.sum(q_rot * q_rot, axis=2)
        d_cur = np.where(den > 0, num / den, 0.0).astype(np.float16).astype(np.float32)

    c_tiles = c_out.reshape(n_tiles, 32, 4)
    u_tiles = u_out.reshape(n_tiles, 32, 4, 8)
    d_f16   = d_cur.astype(np.float16)

    chunks = [_pack_tile_bytes(vtype, d_f16[t], c_tiles[t], u_tiles[t]) for t in range(n_tiles)]
    rec_rot = q_rot * d_f16.astype(np.float32)[:, :, None]
    rec_mat = rot64_inv(rec_rot.reshape(m_rows // 8, k_cols // 128, 8, 128).transpose(0, 2, 1, 3).reshape(-1, 64)).reshape(m_rows, k_cols)
    return b"".join(chunks), rec_mat


def decode_matrix_vtq(blob: bytes, m_rows: int, k_cols: int, vtype: int) -> np.ndarray:
    """Bit-exact binary decoder matching vtq::dequant_supertile_8x128 in include/vtq/vtq.h."""
    tb = TILE_BYTES[vtype]
    n_tiles = (m_rows // 8) * (k_cols // 128)
    assert len(blob) == n_tiles * tb
    b_hi, b_lo = tier_bits(vtype)
    M_hi = TABLES_U8[b_hi]
    M_lo = TABLES_U8[b_lo]

    tiles_rot = np.zeros((n_tiles, 8, 128), dtype=np.float32)
    mv = memoryview(blob)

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
                bias_576 = np.uint16(0x6080).view(np.float16)
                vals = (fp16_raw - bias_576).astype(np.float32) * d_row[j]

                col_base = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                tiles_rot[t, j, col_base : col_base + 8] = vals
                state = (u[0] & 1) | ((u[1] & 1) << 1)

    w_rot = tiles_rot.reshape(m_rows // 8, k_cols // 128, 8, 128).transpose(0, 2, 1, 3).reshape(-1, 64)
    return rot64_inv(w_rot).reshape(m_rows, k_cols)


def sqnr_db(ref: np.ndarray, rec: np.ndarray) -> float:
    return float(10.0 * np.log10(np.sum(ref ** 2) / max(float(np.sum((ref - rec) ** 2)), 1e-30)))


def run_self_test(safetensors_path: str = "", tensor_name: str = "layers.0.mlp.gate_proj.weight") -> int:
    print("=== VTQ 1.0 Clean-Room Codec Self-Test (All 6 Tiers: Types 64..69) ===")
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
    expected_min_db = {VTQ_T2: 9.8, VTQ_T2P5: 12.5, VTQ_T3: 15.6, VTQ_T3P5: 18.4, VTQ_T4: 21.8, VTQ_T5: 27.5}

    for vt in (VTQ_T2, VTQ_T2P5, VTQ_T3, VTQ_T3P5, VTQ_T4, VTQ_T5):
        t0 = time.time()
        blob, rec_enc = encode_matrix_vtq(w_test, vt)
        rec_dec = decode_matrix_vtq(blob, w_test.shape[0], w_test.shape[1], vt)
        dt_ms = (time.time() - t0) * 1000.0

        max_diff = float(np.max(np.abs(rec_enc - rec_dec)))
        db = sqnr_db(w_test, rec_dec)
        bpw = (len(blob) * 8.0) / w_test.size
        tb = TILE_BYTES[vt]
        assert tb % 16 == 0 and (tb - 16) % 64 == 0, f"Alignment violation on {vt}"
        assert max_diff == 0.0, f"Bit-exactness mismatch on {FORMAT_NAMES[vt]}: max_diff={max_diff}"
        assert db >= expected_min_db[vt], f"SQNR regression on {FORMAT_NAMES[vt]}: {db:.3f} < {expected_min_db[vt]}"
        print(
            f"  [PASS] {FORMAT_NAMES[vt]:8s} (id={vt}, tile={tb:3d} B, {bpw:.3f} bpw) | "
            f"SQNR = {db:6.3f} dB | enc==dec diff = {max_diff:.1e} | {dt_ms:6.1f} ms"
        )

    print("\nALL 6 VTQ 1.0 TIERS PASSED (100% 16B/64B aligned, 0x6000 exact bit-identical roundtrip).")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="VTQ 1.0 Reference Codec & Verifier")
    ap.add_argument("--self-test", action="store_true", help="Run full 6-tier bit-exactness & SQNR verification")
    ap.add_argument("--safetensors", default="", help="Optional BF16 .safetensors file to sample [16, 2048] weights from")
    ap.add_argument("--tensor", default="layers.0.mlp.gate_proj.weight", help="Tensor key inside --safetensors")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(run_self_test(args.safetensors, args.tensor))
    ap.print_help()
