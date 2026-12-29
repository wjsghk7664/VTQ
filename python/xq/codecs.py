# xq/python/xq/codecs.py
# Normative Bit-Exact Python/NumPy Reference Implementation for XQ v2.1:
#   - VXQ v2.1 (Volta Quadpair Warp-Chained 128-elem Ring, IDs 80..92)
#   - ATXQ v2  (AdaPair-S8 Warp-Chained 128-elem Ring, IDs 96..108)
#   - BXQ v1.1 (NVFP4 H-MultiScale 4/6/5/3/2.5 + 2-Term W4A4 + MXFP6-E2M3 + SP Swizzlers)
#   - XQ-KV    (H_256 + NVFP4 + 1-bit QJL Unbiased Residual)
#
# Copyright 2026 XQ Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import math
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

# ==============================================================================
# Normative Constants & 13-Tier Table (1:1 Bit-Exact with include/xq/xq_common.h)
# ==============================================================================

SCALE_ROW_F32 = 0
SCALE_BLK128_F16 = 1

VXQ_BASE_ID = 80    # 80..92
ATXQ_BASE_ID = 96   # 96..108
BXQ_MXFP4_ID = 39
BXQ_NVFP4_ID = 40
BXQ_MXFP8_ID = 70
BXQ_MXFP6_ID = 71

K0_CONST = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint64)
K1_CONST = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint64)

SIGN64_WORDS = (0xD4B26E19, 0x71E8A34D)
SIGN128_WORDS = (0xD4B26E19, 0x71E8A34D, 0x2B95C6E4, 0x8F4359B2)
SIGN256_WORDS = (
    0xD4B26E19, 0x71E8A34D, 0x2B95C6E4, 0x8F4359B2,
    0x5A3C9E61, 0xC61D4B8A, 0x93E7205C, 0x38A5F147,
)

INV_SQRT64 = np.float32(0.125)
INV_SQRT128 = np.float32(0.08838834764831844)
INV_SQRT256 = np.float32(0.0625)


@dataclasses.dataclass(frozen=True)
class TrellisTierSpec:
    tier_idx: int
    name: str
    bpw_x2: int
    coarse: str           # "Q2" | "Q4"
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    center_u8: int
    max_u8: int
    s8_bias: int
    safe_avx2_maddubs: bool
    qtr_coarse_b: int
    qtr_fine_b: int
    qtr_bytes: int

    @property
    def payload_bytes_128(self) -> int:
        return 4 * self.qtr_bytes

    def block_bytes_128(self, scale_mode: int) -> int:
        return self.payload_bytes_128 + (2 if scale_mode == SCALE_BLK128_F16 else 0)


TRELLIS_TIERS: Tuple[TrellisTierSpec, ...] = (
    TrellisTierSpec( 0, "T0.5",      1, "Q2", 16, 2, 0, 1, 0,  15,  30, 113, True,  2,  0,  2),
    TrellisTierSpec( 1, "T1.0",      2, "Q2", 32, 4, 0, 1, 0,  15,  30, 113, True,  4,  0,  4),
    TrellisTierSpec( 2, "T1.5",      3, "Q2", 24, 6, 0, 1, 0,  15,  30, 113, True,  6,  0,  6),
    TrellisTierSpec( 3, "T2.0",      4, "Q2", 32, 8, 0, 1, 0,  15,  30, 113, True,  8,  0,  8),
    TrellisTierSpec( 4, "T2.5",      5, "Q2", 24, 6, 1, 1, 6,  18,  36, 110, True,  6,  4, 10),
    TrellisTierSpec( 5, "T3.0",      6, "Q4", 32, 8, 1, 1, 8,  34,  68,  94, True,  8,  4, 12),
    TrellisTierSpec( 6, "T3.5",      7, "Q2", 24, 6, 2, 1, 4,  21,  42, 107, True,  6,  8, 14),
    TrellisTierSpec( 7, "T4.0",      8, "Q4", 32, 8, 2, 1, 4,  36,  72,  92, True,  8,  8, 16),
    TrellisTierSpec( 8, "T4.5",      9, "Q4", 24, 6, 3, 1, 4,  44,  88,  84, True,  6, 12, 18),
    TrellisTierSpec( 9, "T5.0",     10, "Q4", 32, 8, 3, 1, 4,  44,  88,  84, True,  8, 12, 20),
    TrellisTierSpec(10, "T5.5",     11, "Q2", 24, 6, 4, 3, 4,  75, 150,  53, False, 6, 16, 22),
    TrellisTierSpec(11, "T6.0",     12, "Q4", 32, 8, 4, 3, 4, 120, 240,   8, False, 8, 16, 24),
    TrellisTierSpec(12, "T4.0-Fast", 8, "Q2", 32, 8, 2, 1, 4,  21,  42, 107, True,  8,  8, 16),
)

TIER_BY_NAME: Dict[str, TrellisTierSpec] = {sp.name: sp for sp in TRELLIS_TIERS}

# ==============================================================================
# Exact IEEE-754 FP16, FWHT (R_64, R_128, R_256), and Lane Mappings
# ==============================================================================


def f32_to_f16_bits(x: float) -> int:
    h = np.float16(np.float32(x))
    return int(h.view(np.uint16))


def f16_bits_to_f32(h: int) -> np.float32:
    return np.uint16(h).view(np.float16).astype(np.float32)


def _sign_vec(words: Tuple[int, ...]) -> np.ndarray:
    out = np.ones(len(words) * 32, dtype=np.float32)
    for w_i, mask in enumerate(words):
        for b in range(32):
            if (mask >> b) & 1:
                out[w_i * 32 + b] = np.float32(-1.0)
    return out


_SIGN64 = _sign_vec(SIGN64_WORDS)
_SIGN128 = _sign_vec(SIGN128_WORDS)
_SIGN256 = _sign_vec(SIGN256_WORDS)


def _fwht_inplace_f32(v: np.ndarray, inv_sqrt: np.float32) -> np.ndarray:
    """Bit-exact float32 iterative FWHT matching xq_common.h::fwht_inplace."""
    n = v.shape[-1]
    y = np.array(v, dtype=np.float32, copy=True)
    stride = 1
    while stride < n:
        step = stride << 1
        y_view = y.reshape(*y.shape[:-1], n // step, 2, stride)
        a = y_view[..., 0, :].copy()
        b = y_view[..., 1, :].copy()
        y_view[..., 0, :] = np.float32(a + b)
        y_view[..., 1, :] = np.float32(a - b)
        stride <<= 1
    return (y * inv_sqrt).astype(np.float32)


def rot128_2x64_fwd(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float32).reshape(*np.asarray(v).shape[:-1], 2, 64)
    x = x * _SIGN64
    return _fwht_inplace_f32(x, INV_SQRT64).reshape(*np.asarray(v).shape)


def rot128_2x64_inv(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float32).reshape(*np.asarray(v).shape[:-1], 2, 64)
    x = _fwht_inplace_f32(x, INV_SQRT64)
    return (x * _SIGN64).reshape(*np.asarray(v).shape)


def rot128_fwd(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float32) * _SIGN128
    return _fwht_inplace_f32(x, INV_SQRT128)


def rot128_inv(v: np.ndarray) -> np.ndarray:
    x = _fwht_inplace_f32(np.asarray(v, dtype=np.float32), INV_SQRT128)
    return (x * _SIGN128).astype(np.float32)


def rot256_fwd(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float32) * _SIGN256
    return _fwht_inplace_f32(x, INV_SQRT256)


def rot256_inv(v: np.ndarray) -> np.ndarray:
    x = _fwht_inplace_f32(np.asarray(v, dtype=np.float32), INV_SQRT256)
    return (x * _SIGN256).astype(np.float32)


def vxq_step_col128(q: int, st: int) -> int:
    return (16 * q + 4 * st) if st < 4 else (64 + 16 * q + 4 * (st - 4))


def atxq_step_col128(q: int, st: int) -> int:
    return ((st >> 1) << 5) + ((st & 1) << 4) + (q << 2)


def step_col_perm(family: str) -> np.ndarray:
    """Returns perm[32, 4] mapping step t = 8*q + st -> 4 column indices inside 128-elem block."""
    fn = vxq_step_col128 if family.upper() == "VXQ" else atxq_step_col128
    perm = np.empty((32, 4), dtype=np.int32)
    for q in range(4):
        for st in range(8):
            c = fn(q, st)
            perm[8 * q + st] = [c, c + 1, c + 2, c + 3]
    return perm


_PERM_VXQ = step_col_perm("VXQ")
_PERM_ATXQ = step_col_perm("ATXQ")

# ==============================================================================
# Normative 0-rotr Algebraic Core (`Q2` / `Q4`) & Warp-Chained 32-Step Ring
# ==============================================================================


def decode_coarse_q2_vec(x: np.ndarray, phase: int) -> np.ndarray:
    A = ((x.astype(np.uint64) * K0_CONST[phase & 3]) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hi = (A >> np.uint32(4)) & np.uint32(0x0F0F0F0F)
    return ((A.astype(np.uint64) - np.uint64(15) * hi.astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def decode_coarse_q4_vec(x: np.ndarray, phase: int) -> np.ndarray:
    A = ((x.astype(np.uint64) * K0_CONST[phase & 3]) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    B = ((x.astype(np.uint64) * K1_CONST[phase & 3]) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    qA = ((A.astype(np.uint64) - np.uint64(15) * ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F)).astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    qB = ((B.astype(np.uint64) - np.uint64(15) * ((B >> np.uint32(4)) & np.uint32(0x0F0F0F0F)).astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return (qA + qB).astype(np.uint32)


def _prmt_u32(a: int, b: int, sel: int) -> int:
    ab = (a & 0xFFFFFFFF) | ((b & 0xFFFFFFFF) << 32)
    out = 0
    for i in range(4):
        idx = (sel >> (4 * i)) & 7
        out |= ((ab >> (8 * idx)) & 0xFF) << (8 * i)
    return out


def _quarter_coarse_tail(cpay: bytes, kS_c: int) -> int:
    if kS_c == 8:
        return struct.unpack_from("<I", cpay, 4)[0]
    if kS_c == 4:
        return struct.unpack_from(">I", cpay, 0)[0]
    if kS_c == 2:
        return struct.unpack_from(">H", cpay, 0)[0]
    return (cpay[3] << 16) | (cpay[4] << 8) | cpay[5]


def _quarter_coarse_states(cpay: bytes, prev_tail: int, kS_c: int) -> List[int]:
    if kS_c == 8:
        w0, w1 = struct.unpack_from("<II", cpay, 0)
        return [
            _prmt_u32(prev_tail, w0, 0x1234),
            _prmt_u32(prev_tail, w0, 0x2345),
            _prmt_u32(prev_tail, w0, 0x3456),
            _prmt_u32(w0,        w1, 0x0123),
            _prmt_u32(w0,        w1, 0x1234),
            _prmt_u32(w0,        w1, 0x2345),
            _prmt_u32(w0,        w1, 0x3456),
            _prmt_u32(w0,        w1, 0x4567),
        ]
    if kS_c == 4:
        cur_be = struct.unpack_from(">I", cpay, 0)[0]
        return [
            (((prev_tail << (4 * (st + 1))) | (cur_be >> (32 - 4 * (st + 1)))) & 0xFFFFFFFF)
            for st in range(7)
        ] + [cur_be]
    if kS_c == 2:
        cur16 = struct.unpack_from(">H", cpay, 0)[0]
        pair = ((prev_tail & 0xFFFF) << 16) | cur16
        out = []
        for st in range(8):
            s16 = (pair >> (14 - 2 * st)) & 0xFFFF
            out.append(s16 | (s16 << 16))
        return out
    # kS_c == 6
    hi24 = (cpay[0] << 16) | (cpay[1] << 8) | cpay[2]
    lo24 = (cpay[3] << 16) | (cpay[4] << 8) | cpay[5]
    s24 = [
        ((prev_tail << 6)  | (hi24 >> 18)) & 0xFFFFFF,
        ((prev_tail << 12) | (hi24 >> 12)) & 0xFFFFFF,
        ((prev_tail << 18) | (hi24 >> 6))  & 0xFFFFFF,
        hi24,
        ((hi24 << 6)  | (lo24 >> 18)) & 0xFFFFFF,
        ((hi24 << 12) | (lo24 >> 12)) & 0xFFFFFF,
        ((hi24 << 18) | (lo24 >> 6))  & 0xFFFFFF,
        lo24,
    ]
    return [v | ((v & 0xFF) << 24) for v in s24]


def _pack_quarter_coarse(syms8: np.ndarray, kS_c: int) -> bytes:
    """Pack 8 symbols (each kS_c bits) into qtr_coarse_b bytes matching _quarter_coarse_states."""
    if kS_c == 8:
        return bytes(int(s) & 0xFF for s in syms8)
    if kS_c == 4:
        v = 0
        for s in syms8:
            v = (v << 4) | (int(s) & 0xF)
        return struct.pack(">I", v & 0xFFFFFFFF)
    if kS_c == 2:
        v = 0
        for s in syms8:
            v = (v << 2) | (int(s) & 0x3)
        return struct.pack(">H", v & 0xFFFF)
    # kS_c == 6: 8 x 6 = 48 bits big-endian (6 bytes)
    v = 0
    for s in syms8:
        v = (v << 6) | (int(s) & 0x3F)
    return bytes((v >> (40 - 8 * i)) & 0xFF for i in range(6))


def _pack_quarter_fine(f_idx: np.ndarray, f_bits: int) -> bytes:
    """Pack (8, 4) fine indices into qtr_fine_b bytes matching xq_common.h::quarter_fine_word."""
    if f_bits == 0:
        return b""
    f = np.asarray(f_idx, dtype=np.uint32)  # (8, 4)
    if f_bits == 1:
        u0 = 0
        for st in range(8):
            w = (int(f[st, 0]) | (int(f[st, 1]) << 8) | (int(f[st, 2]) << 16) | (int(f[st, 3]) << 24))
            u0 |= w << st
        return struct.pack("<I", u0 & 0xFFFFFFFF)
    if f_bits == 2:
        words = [0, 0]
        for st in range(8):
            w = (int(f[st, 0]) | (int(f[st, 1]) << 8) | (int(f[st, 2]) << 16) | (int(f[st, 3]) << 24))
            words[st >> 2] |= w << (2 * (st & 3))
        return struct.pack("<II", words[0] & 0xFFFFFFFF, words[1] & 0xFFFFFFFF)
    if f_bits == 3:
        u0 = u1 = u2 = 0
        def pack4(row):
            return (int(row[0]) & 7) | ((int(row[1]) & 7) << 8) | ((int(row[2]) & 7) << 16) | ((int(row[3]) & 7) << 24)
        u0 |= pack4(f[0])
        u0 |= pack4(f[1]) << 3
        u1 |= pack4(f[2])
        u1 |= pack4(f[3]) << 3
        u2 |= pack4(f[4])
        u2 |= pack4(f[5]) << 3
        f6 = pack4(f[6])
        u0 |= (f6 & 0x03030303) << 6
        u1 |= (f6 & 0x04040404) << 4
        f7 = pack4(f[7])
        u1 |= (f7 & 0x01010101) << 7
        u2 |= (f7 & 0x06060606) << 5
        return struct.pack("<III", u0 & 0xFFFFFFFF, u1 & 0xFFFFFFFF, u2 & 0xFFFFFFFF)
    # f_bits == 4
    words = [0, 0, 0, 0]
    for st in range(8):
        w = (int(f[st, 0]) | (int(f[st, 1]) << 8) | (int(f[st, 2]) << 16) | (int(f[st, 3]) << 24))
        words[st >> 1] |= w << (4 * (st & 1))
    return struct.pack("<IIII", *(w & 0xFFFFFFFF for w in words))


def _unpack_quarter_fine_word(fpay: bytes, f_bits: int, st: int) -> int:
    if f_bits == 0:
        return 0
    if f_bits == 1:
        u0 = struct.unpack_from("<I", fpay, 0)[0]
        return (u0 >> (st & 7)) & 0x01010101
    if f_bits == 2:
        u = struct.unpack_from("<I", fpay, 4 * ((st >> 2) & 1))[0]
        return (u >> (2 * (st & 3))) & 0x03030303
    if f_bits == 3:
        u0, u1, u2 = struct.unpack_from("<III", fpay, 0)
        if st == 0: return u0 & 0x07070707
        if st == 1: return (u0 >> 3) & 0x07070707
        if st == 2: return u1 & 0x07070707
        if st == 3: return (u1 >> 3) & 0x07070707
        if st == 4: return u2 & 0x07070707
        if st == 5: return (u2 >> 3) & 0x07070707
        if st == 6: return ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
        return ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
    u = struct.unpack_from("<I", fpay, 4 * ((st >> 1) & 3))[0]
    return ((u >> 4) & 0x0F0F0F0F) if (st & 1) else (u & 0x0F0F0F0F)


def decode_trellis_block128(
    blk: bytes,
    tier_idx: int,
    family: str = "ATXQ",
    scale_mode: int = SCALE_BLK128_F16,
    row_scale: float = 1.0,
    rot_in: int = 128,
) -> np.ndarray:
    """Bit-exact canonical 128-element VXQ v2.1 / ATXQ v2 decoder matching C++/CUDA headers 1:1."""
    if not (0 <= tier_idx < len(TRELLIS_TIERS)):
        raise ValueError(f"Invalid tier_idx={tier_idx}")
    if scale_mode not in (SCALE_ROW_F32, SCALE_BLK128_F16):
        raise ValueError(f"Invalid scale_mode={scale_mode}")
    sp = TRELLIS_TIERS[tier_idx]
    expected_len = sp.block_bytes_128(scale_mode)
    if len(blk) != expected_len:
        raise ValueError(f"Block length {len(blk)} != expected {expected_len}")
    if scale_mode == SCALE_BLK128_F16:
        d = f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
        pay = blk[2:]
    else:
        d = np.float32(row_scale)
        pay = blk

    qb = sp.qtr_bytes
    tails = [_quarter_coarse_tail(pay[q * qb : q * qb + sp.qtr_coarse_b], sp.kS_c) for q in range(4)]
    perm = _PERM_VXQ if family.upper() == "VXQ" else _PERM_ATXQ
    y_rot = np.empty(128, dtype=np.float32)

    for q in range(4):
        qpay = pay[q * qb : (q + 1) * qb]
        cpay = qpay[: sp.qtr_coarse_b]
        fpay = qpay[sp.qtr_coarse_b :]
        prev_tail = 0 if q == 0 else tails[q - 1]
        xs = np.array(_quarter_coarse_states(cpay, prev_tail, sp.kS_c), dtype=np.uint32)
        for st in range(8):
            if sp.coarse == "Q2":
                cv = int(decode_coarse_q2_vec(xs[st : st + 1], st)[0])
            else:
                cv = int(decode_coarse_q4_vec(xs[st : st + 1], st)[0])
            fv = _unpack_quarter_fine_word(fpay, sp.f_bits, st)
            qw = (cv if sp.f_bits == 0 else ((sp.sc * cv + sp.delta * fv) & 0xFFFFFFFF))
            cols = perm[8 * q + st]
            for k in range(4):
                val = np.float32(float(((qw >> (8 * k)) & 0xFF) - sp.center_u8))
                y_rot[cols[k]] = np.float32(val * d)

    if rot_in == 64:
        return rot128_2x64_inv(y_rot)
    if rot_in == 128:
        return rot128_inv(y_rot)
    return y_rot


# Cached default scale factors (estimated once per tier from generator variance)
_TIER_STD_CACHE: Dict[int, float] = {}


def _tier_base_std(tier_idx: int) -> float:
    if tier_idx in _TIER_STD_CACHE:
        return _TIER_STD_CACHE[tier_idx]
    sp = TRELLIS_TIERS[tier_idx]
    rng = np.random.default_rng(777 + tier_idx)
    x = rng.integers(0, 1 << 32, size=20000, dtype=np.uint32)
    cv_u = decode_coarse_q2_vec(x, 0) if sp.coarse == "Q2" else decode_coarse_q4_vec(x, 0)
    b = np.stack([((cv_u >> (8 * i)) & 0xFF).astype(np.float32) for i in range(4)], axis=-1)
    c_mid = 15.0 if sp.coarse == "Q2" else 30.0
    sd_c = float((b - c_mid).std()) * sp.sc
    if sp.f_bits > 0:
        f_lv = 1 << sp.f_bits
        sd_f = sp.delta * math.sqrt((f_lv * f_lv - 1.0) / 12.0)
        sd = math.sqrt(sd_c * sd_c + sd_f * sd_f)
    else:
        sd = sd_c
    _TIER_STD_CACHE[tier_idx] = sd
    return sd


def _eval_trellis_step_f32(sp: TrellisTierSpec, states: np.ndarray, st: int) -> np.ndarray:
    if sp.L == 16:
        ev = states | (states << np.uint32(16))
    elif sp.L == 24:
        ev = states | ((states & np.uint32(0xFF)) << np.uint32(24))
    else:
        ev = states
    cv = decode_coarse_q2_vec(ev, st) if sp.coarse == "Q2" else decode_coarse_q4_vec(ev, st)
    c_mid = 15.0 if sp.coarse == "Q2" else 30.0
    b = np.stack([((cv >> (8 * i)) & 0xFF).astype(np.float32) - c_mid for i in range(4)], axis=-1)
    return b * float(sp.sc)


def _solve_ring32_open(
    targets_32x4: np.ndarray,
    sp: TrellisTierSpec,
    unit: float,
    beam: int = 128,
    weights_32x4: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact single-pass Open-Start (state=0) Beam-Viterbi solver for a Warp-Chained 32-step (128-element) block.
    Zero forced closing steps (eliminates circular tail-biting corruption at T4..T6) & 2.5x faster!
    """
    n_steps = 32
    kS = sp.kS_c
    n_br = 1 << kS
    br_vals = np.arange(n_br, dtype=np.uint32)
    mask = np.uint32((1 << sp.L) - 1) if sp.L < 32 else np.uint32(0xFFFFFFFF)
    f_levels = 1 << sp.f_bits
    f_center = 0.5 * (f_levels - 1)
    H = np.ones_like(targets_32x4) if weights_32x4 is None else weights_32x4

    states = np.array([0], dtype=np.uint32)
    costs = np.array([0.0], dtype=np.float64)
    hist_syms = np.zeros((1, n_steps), dtype=np.uint16)
    hist_f = np.zeros((1, n_steps, 4), dtype=np.uint8)
    hist_rec = np.zeros((1, n_steps, 4), dtype=np.float32)

    for t in range(n_steps):
        tgt = targets_32x4[t]
        hw = H[t]
        ns = states.shape[0]
        nxt = (((states[:, None] << np.uint32(kS)) | br_vals[None, :]) & mask).ravel()
        c4 = _eval_trellis_step_f32(sp, nxt, t & 7)
        if sp.f_bits > 0:
            fi = np.clip(np.rint((tgt[None, :] / unit - c4) / sp.delta + f_center), 0, f_levels - 1)
            q4 = (c4 + sp.delta * (fi - f_center)) * unit
        else:
            fi = np.zeros_like(c4)
            q4 = c4 * unit
        se = np.sum(hw[None, :] * (q4 - tgt[None, :]) ** 2, axis=1).reshape(ns, n_br)
        tc = (costs[:, None] + se).ravel()
        if tc.shape[0] > beam:
            idx = np.argpartition(tc, beam)[:beam]
        else:
            idx = np.arange(tc.shape[0])
        p_idx = idx // n_br
        b_idx = idx % n_br
        states = nxt[idx]
        costs = tc[idx]
        nh_s = np.empty((idx.shape[0], n_steps), dtype=np.uint16)
        nh_s[:, :t] = hist_syms[p_idx, :t]
        nh_s[:, t] = br_vals[b_idx]
        hist_syms = nh_s
        nh_f = np.empty((idx.shape[0], n_steps, 4), dtype=np.uint8)
        nh_f[:, :t, :] = hist_f[p_idx, :t, :]
        nh_f[:, t, :] = fi[idx].astype(np.uint8)
        hist_f = nh_f
        nh_r = np.empty((idx.shape[0], n_steps, 4), dtype=np.float32)
        nh_r[:, :t, :] = hist_rec[p_idx, :t, :]
        nh_r[:, t, :] = q4[idx]
        hist_rec = nh_r

    best = int(np.argmin(costs))
    return hist_syms[best], hist_f[best], hist_rec[best]


def encode_trellis_block128(
    w128: np.ndarray,
    tier_idx: int,
    family: str = "ATXQ",
    scale_mode: int = SCALE_BLK128_F16,
    row_scale: Optional[float] = None,
    rot_in: int = 128,
    beam: int = 128,
    h128: Optional[np.ndarray] = None,
) -> Tuple[bytes, float]:
    """Encode one 128-element vector into a canonical VXQ v2.1 / ATXQ v2 Warp-Chained block."""
    if not (0 <= tier_idx < len(TRELLIS_TIERS)):
        raise ValueError(f"Invalid tier_idx={tier_idx}")
    if scale_mode not in (SCALE_ROW_F32, SCALE_BLK128_F16):
        raise ValueError(f"Invalid scale_mode={scale_mode}")
    sp = TRELLIS_TIERS[tier_idx]
    w_arr = np.asarray(w128, dtype=np.float32)
    if w_arr.size != 128:
        raise ValueError(f"Expected 128 elements, got {w_arr.size}")
    w = w_arr.reshape(128)
    if rot_in == 64:
        wr = rot128_2x64_fwd(w)
    elif rot_in == 128:
        wr = rot128_fwd(w)
    else:
        wr = w.copy()

    perm = _PERM_VXQ if family.upper() == "VXQ" else _PERM_ATXQ
    targets = wr[perm]  # (32, 4)
    h_perm = None if (h128 is None or rot_in != 1) else np.asarray(h128, dtype=np.float32).reshape(128)[perm]

    rms = float(np.sqrt(np.mean(wr * wr)))
    has_pos_row_scale = (scale_mode == SCALE_ROW_F32 and row_scale is not None and row_scale > 0.0)
    # Only take zero-byte shortcut when effective decoder scale is zero (never under positive RowF32 scale!).
    if rms < 1e-12 and not has_pos_row_scale:
        zeros = bytes(sp.block_bytes_128(scale_mode))
        return zeros, 0.0

    base_u = rms / (_tier_base_std(tier_idx) * 1.05) if rms >= 1e-12 else 1.0
    if has_pos_row_scale:
        unit_cands = [float(row_scale)]
    elif sp.f_bits >= 3:
        unit_cands = [base_u * 0.95, base_u * 1.15, base_u * 1.35]
    else:
        unit_cands = [base_u * 0.90, base_u * 1.08]

    best_err = 1e38
    best_syms = None
    best_f = None
    best_d = base_u

    for u in unit_cands:
        syms, f_idx, rec = _solve_ring32_open(targets, sp, u, beam=beam, weights_32x4=h_perm)
        # Recompute optimal post-scale `d` directly from integer offsets `(rec / u)`:
        q_int = rec / u
        hw = np.ones_like(targets) if h_perm is None else h_perm
        if has_pos_row_scale:
            d_opt = float(row_scale)
        else:
            d_opt = float(np.sum(hw * targets * q_int) / (np.sum(hw * q_int * q_int) + 1e-30))
            if scale_mode == SCALE_BLK128_F16:
                d_opt = float(f16_bits_to_f32(f32_to_f16_bits(d_opt)))
        err = float(np.sum(hw * (targets - d_opt * q_int) ** 2))
        if err < best_err:
            best_err, best_syms, best_f, best_d = err, syms, f_idx, d_opt

    buf = bytearray()
    if scale_mode == SCALE_BLK128_F16:
        buf.extend(struct.pack("<H", f32_to_f16_bits(best_d)))
    for q in range(4):
        buf.extend(_pack_quarter_coarse(best_syms[8 * q : 8 * q + 8], sp.kS_c))
        buf.extend(_pack_quarter_fine(best_f[8 * q : 8 * q + 8], sp.f_bits))
    return bytes(buf), best_d


def encode_trellis_matrix(
    W: np.ndarray,
    tier_idx: int,
    family: str = "ATXQ",
    scale_mode: int = SCALE_BLK128_F16,
    rot_in: int = 128,
    beam: int = 128,
) -> Tuple[bytes, np.ndarray]:
    if not (0 <= tier_idx < len(TRELLIS_TIERS)):
        raise ValueError(f"Invalid tier_idx={tier_idx}")
    if scale_mode not in (SCALE_ROW_F32, SCALE_BLK128_F16):
        raise ValueError(f"Invalid scale_mode={scale_mode}")
    W = np.asarray(W, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError(f"Expected 2D matrix W, got shape={W.shape}")
    M, K = W.shape
    if M <= 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Expected M > 0 and K > 0 multiple of 128, got shape=({M}, {K})")
    nb = K // 128
    row_scales = np.zeros(M, dtype=np.float32)
    out = bytearray()
    base_sd = _tier_base_std(tier_idx)
    for r in range(M):
        rs = None
        if scale_mode == SCALE_ROW_F32:
            rms_r = float(np.sqrt(np.mean(W[r] * W[r])))
            rs = rms_r / (base_sd * 1.05) if rms_r > 1e-12 else 0.0
            row_scales[r] = np.float32(rs)
        for b in range(nb):
            blk, d = encode_trellis_block128(
                W[r, 128 * b : 128 * (b + 1)],
                tier_idx=tier_idx,
                family=family,
                scale_mode=scale_mode,
                row_scale=rs,
                rot_in=rot_in,
                beam=beam,
            )
            out.extend(blk)
    return bytes(out), row_scales


def decode_trellis_matrix(
    blob: bytes,
    M: int,
    K: int,
    tier_idx: int,
    family: str = "ATXQ",
    scale_mode: int = SCALE_BLK128_F16,
    row_scales: Optional[np.ndarray] = None,
    rot_in: int = 128,
) -> np.ndarray:
    if not (0 <= tier_idx < len(TRELLIS_TIERS)):
        raise ValueError(f"Invalid tier_idx={tier_idx}")
    if scale_mode not in (SCALE_ROW_F32, SCALE_BLK128_F16):
        raise ValueError(f"Invalid scale_mode={scale_mode}")
    if M <= 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"Expected M > 0 and K > 0 multiple of 128, got M={M}, K={K}")
    sp = TRELLIS_TIERS[tier_idx]
    bb = sp.block_bytes_128(scale_mode)
    nb = K // 128
    expected_bytes = M * nb * bb
    if len(blob) != expected_bytes:
        raise ValueError(f"Blob length {len(blob)} != expected {expected_bytes} for ({M}, {K})")
    if row_scales is not None and len(row_scales) != M:
        raise ValueError(f"row_scales length {len(row_scales)} != M={M}")
    out = np.empty((M, K), dtype=np.float32)
    for r in range(M):
        rs = float(row_scales[r]) if row_scales is not None else 1.0
        for b in range(nb):
            off = (r * nb + b) * bb
            out[r, 128 * b : 128 * (b + 1)] = decode_trellis_block128(
                blob[off : off + bb],
                tier_idx=tier_idx,
                family=family,
                scale_mode=scale_mode,
                row_scale=rs,
                rot_in=rot_in,
            )
    return out


# ==============================================================================
# Layer 2 O(1) Pure-Memcpy Coalesced SOA Pre-Swizzlers (1:1 Bit-Exact with C++/CUDA!)
# ==============================================================================


def _pack_tile32_lane_soa(sp: TrellisTierSpec, dst: bytearray, pay_base: int, lane: int, qtr_src: bytes) -> None:
    qb = sp.qtr_bytes
    if qb in (2, 4, 8, 16):
        do = pay_base + lane * qb
        dst[do : do + qb] = qtr_src
        return
    p = pay_base
    if sp.qtr_coarse_b == 8:
        dst[p + lane * 8 : p + lane * 8 + 8] = qtr_src[0:8]
        p += 32 * 8
    elif sp.qtr_coarse_b == 6:
        dst[p + lane * 4 : p + lane * 4 + 4] = qtr_src[0:4]
        p += 32 * 4
        dst[p + lane * 2 : p + lane * 2 + 2] = qtr_src[4:6]
        p += 32 * 2
    elif sp.qtr_coarse_b == 4:
        dst[p + lane * 4 : p + lane * 4 + 4] = qtr_src[0:4]
        p += 32 * 4
    else:
        dst[p + lane * 2 : p + lane * 2 + 2] = qtr_src[0:2]
        p += 32 * 2
    fs = qtr_src[sp.qtr_coarse_b :]
    if sp.qtr_fine_b == 4:
        dst[p + lane * 4 : p + lane * 4 + 4] = fs[0:4]
    elif sp.qtr_fine_b == 8:
        dst[p + lane * 8 : p + lane * 8 + 8] = fs[0:8]
    elif sp.qtr_fine_b == 12:
        dst[p + lane * 8 : p + lane * 8 + 8] = fs[0:8]
        dst[p + 32 * 8 + lane * 4 : p + 32 * 8 + lane * 4 + 4] = fs[8:12]
    elif sp.qtr_fine_b == 16:
        dst[p + lane * 16 : p + lane * 16 + 16] = fs[0:16]


def _unpack_tile32_lane_soa(sp: TrellisTierSpec, mat: bytes, pay_base: int, lane: int) -> bytes:
    qb = sp.qtr_bytes
    if qb in (2, 4, 8, 16):
        so = pay_base + lane * qb
        return mat[so : so + qb]
    out = bytearray(qb)
    p = pay_base
    if sp.qtr_coarse_b == 8:
        out[0:8] = mat[p + lane * 8 : p + lane * 8 + 8]
        p += 32 * 8
    elif sp.qtr_coarse_b == 6:
        out[0:4] = mat[p + lane * 4 : p + lane * 4 + 4]
        p += 32 * 4
        out[4:6] = mat[p + lane * 2 : p + lane * 2 + 2]
        p += 32 * 2
    elif sp.qtr_coarse_b == 4:
        out[0:4] = mat[p + lane * 4 : p + lane * 4 + 4]
        p += 32 * 4
    else:
        out[0:2] = mat[p + lane * 2 : p + lane * 2 + 2]
        p += 32 * 2
    fb = sp.qtr_coarse_b
    if sp.qtr_fine_b == 4:
        out[fb : fb + 4] = mat[p + lane * 4 : p + lane * 4 + 4]
    elif sp.qtr_fine_b == 8:
        out[fb : fb + 8] = mat[p + lane * 8 : p + lane * 8 + 8]
    elif sp.qtr_fine_b == 12:
        out[fb : fb + 8] = mat[p + lane * 8 : p + lane * 8 + 8]
        out[fb + 8 : fb + 12] = mat[p + 32 * 8 + lane * 4 : p + 32 * 8 + lane * 4 + 4]
    elif sp.qtr_fine_b == 16:
        out[fb : fb + 16] = mat[p + lane * 16 : p + lane * 16 + 16]
    return bytes(out)


def _vxq_make_lane(j: int, q: int) -> int:
    return ((j >> 2) << 4) | (q << 2) | (j & 3)


def _vxq_lane_row(lane: int) -> int:
    return (lane & 3) + 4 * (lane >> 4)


def _vxq_lane_q(lane: int) -> int:
    return (lane >> 2) & 3


def pack_vxq_matrix_qp(src: bytes, M: int, nb: int, tier_idx: int, scale_mode: int) -> bytes:
    sp = TRELLIS_TIERS[tier_idx]
    qb = sp.qtr_bytes
    bb = sp.block_bytes_128(scale_mode)
    tb = 8 * bb
    sc_off = 2 if scale_mode == SCALE_BLK128_F16 else 0
    tile_sc = 16 if scale_mode == SCALE_BLK128_F16 else 0
    m_tiles = M >> 3
    row_b = nb * bb
    dst = bytearray(M * row_b)
    for mt in range(m_tiles):
        for b in range(nb):
            to = (mt * nb + b) * tb
            if scale_mode == SCALE_BLK128_F16:
                for j in range(8):
                    so = (mt * 8 + j) * row_b + b * bb
                    dst[to + 2 * j : to + 2 * j + 2] = src[so : so + 2]
            for lane in range(32):
                j = _vxq_lane_row(lane)
                q = _vxq_lane_q(lane)
                so = (mt * 8 + j) * row_b + b * bb + sc_off + q * qb
                _pack_tile32_lane_soa(sp, dst, to + tile_sc, lane, src[so : so + qb])
    r_tail = m_tiles * 8
    if r_tail < M:
        dst[m_tiles * nb * tb :] = src[r_tail * row_b :]
    return bytes(dst)


def unpack_vxq_row_qp(mat: bytes, M: int, nb: int, r: int, tier_idx: int, scale_mode: int) -> bytes:
    sp = TRELLIS_TIERS[tier_idx]
    qb = sp.qtr_bytes
    bb = sp.block_bytes_128(scale_mode)
    tb = 8 * bb
    sc_off = 2 if scale_mode == SCALE_BLK128_F16 else 0
    tile_sc = 16 if scale_mode == SCALE_BLK128_F16 else 0
    m_tiles = M >> 3
    row_b = nb * bb
    if r >= m_tiles * 8:
        off = m_tiles * nb * tb + (r - m_tiles * 8) * row_b
        return mat[off : off + row_b]
    mt, j = r >> 3, r & 7
    out = bytearray(row_b)
    for b in range(nb):
        to = (mt * nb + b) * tb
        bo = b * bb
        if scale_mode == SCALE_BLK128_F16:
            out[bo : bo + 2] = mat[to + 2 * j : to + 2 * j + 2]
        for q in range(4):
            lane = _vxq_make_lane(j, q)
            out[bo + sc_off + q * qb : bo + sc_off + (q + 1) * qb] = _unpack_tile32_lane_soa(sp, mat, to + tile_sc, lane)
    return bytes(out)


def pack_atxq_matrix_adapair(src: bytes, M: int, nb: int, tier_idx: int, scale_mode: int) -> bytes:
    sp = TRELLIS_TIERS[tier_idx]
    qb = sp.qtr_bytes
    bb = sp.block_bytes_128(scale_mode)
    tb = 8 * bb
    sc_off = 2 if scale_mode == SCALE_BLK128_F16 else 0
    tile_sc = 16 if scale_mode == SCALE_BLK128_F16 else 0
    m_tiles = M >> 3
    row_b = nb * bb
    dst = bytearray(M * row_b)
    for mt in range(m_tiles):
        for b in range(nb):
            to = (mt * nb + b) * tb
            if scale_mode == SCALE_BLK128_F16:
                for j in range(8):
                    so = (mt * 8 + j) * row_b + b * bb
                    dst[to + 2 * j : to + 2 * j + 2] = src[so : so + 2]
            for lane in range(32):
                j, q = lane >> 2, lane & 3
                so = (mt * 8 + j) * row_b + b * bb + sc_off + q * qb
                _pack_tile32_lane_soa(sp, dst, to + tile_sc, lane, src[so : so + qb])
    r_tail = m_tiles * 8
    if r_tail < M:
        dst[m_tiles * nb * tb :] = src[r_tail * row_b :]
    return bytes(dst)


def unpack_atxq_row_adapair(mat: bytes, M: int, nb: int, r: int, tier_idx: int, scale_mode: int) -> bytes:
    sp = TRELLIS_TIERS[tier_idx]
    qb = sp.qtr_bytes
    bb = sp.block_bytes_128(scale_mode)
    tb = 8 * bb
    sc_off = 2 if scale_mode == SCALE_BLK128_F16 else 0
    tile_sc = 16 if scale_mode == SCALE_BLK128_F16 else 0
    m_tiles = M >> 3
    row_b = nb * bb
    if r >= m_tiles * 8:
        off = m_tiles * nb * tb + (r - m_tiles * 8) * row_b
        return mat[off : off + row_b]
    mt, j = r >> 3, r & 7
    out = bytearray(row_b)
    for b in range(nb):
        to = (mt * nb + b) * tb
        bo = b * bb
        if scale_mode == SCALE_BLK128_F16:
            out[bo : bo + 2] = mat[to + 2 * j : to + 2 * j + 2]
        for q in range(4):
            lane = (j << 2) | q
            out[bo + sc_off + q * qb : bo + sc_off + (q + 1) * qb] = _unpack_tile32_lane_soa(sp, mat, to + tile_sc, lane)
    return bytes(out)


def pack_atxq_matrix_adapair_aligned(src: bytes, M: int, nb: int, tier_idx: int) -> Tuple[bytes, bytes]:
    """128B-Aligned Separate-Scale-Plane AdaPair-S8 packer (+0 B vs interleaved Blk128F16, matching atxq.h 1:1)."""
    sp = TRELLIS_TIERS[tier_idx]
    qb = sp.qtr_bytes
    pay_b = 4 * qb
    bb = 2 + pay_b
    pb = 32 * qb
    m_tiles = M >> 3
    row_b = nb * bb
    dst_pay = bytearray(M * nb * pay_b)
    dst_sc = bytearray(M * nb * 2)
    for mt in range(m_tiles):
        for b in range(nb):
            sc_off = (mt * nb + b) * 16
            pay_off = (mt * nb + b) * pb
            for j in range(8):
                so = (mt * 8 + j) * row_b + b * bb
                dst_sc[sc_off + 2 * j : sc_off + 2 * j + 2] = src[so : so + 2]
            for lane in range(32):
                j, q = lane >> 2, lane & 3
                so = (mt * 8 + j) * row_b + b * bb + 2 + q * qb
                _pack_tile32_lane_soa(sp, dst_pay, pay_off, lane, src[so : so + qb])
    r_tail = m_tiles * 8
    for r in range(r_tail, M):
        tr = r - r_tail
        for b in range(nb):
            so = r * row_b + b * bb
            sc_off = (m_tiles * nb * 8 + tr * nb + b) * 2
            pay_off = m_tiles * nb * pb + (tr * nb + b) * pay_b
            dst_sc[sc_off : sc_off + 2] = src[so : so + 2]
            dst_pay[pay_off : pay_off + pay_b] = src[so + 2 : so + 2 + pay_b]
    return bytes(dst_pay), bytes(dst_sc)


def unpack_atxq_row_adapair_aligned(mat_pay: bytes, mat_sc: bytes, M: int, nb: int, r: int, tier_idx: int) -> bytes:
    sp = TRELLIS_TIERS[tier_idx]
    qb = sp.qtr_bytes
    pay_b = 4 * qb
    bb = 2 + pay_b
    pb = 32 * qb
    m_tiles = M >> 3
    r_tail = m_tiles * 8
    out = bytearray(nb * bb)
    if r >= r_tail:
        tr = r - r_tail
        for b in range(nb):
            bo = b * bb
            sc_off = (m_tiles * nb * 8 + tr * nb + b) * 2
            pay_off = m_tiles * nb * pb + (tr * nb + b) * pay_b
            out[bo : bo + 2] = mat_sc[sc_off : sc_off + 2]
            out[bo + 2 : bo + 2 + pay_b] = mat_pay[pay_off : pay_off + pay_b]
        return bytes(out)
    mt, j = r >> 3, r & 7
    for b in range(nb):
        bo = b * bb
        sc_off = (mt * nb + b) * 16
        pay_off = (mt * nb + b) * pb
        out[bo : bo + 2] = mat_sc[sc_off + 2 * j : sc_off + 2 * j + 2]
        for q in range(4):
            lane = (j << 2) | q
            out[bo + 2 + q * qb : bo + 2 + (q + 1) * qb] = _unpack_tile32_lane_soa(sp, mat_pay, pay_off, lane)
    return bytes(out)


# ==============================================================================
# BXQ v1.2 (Bit-Exact MXFP4 H-MultiScale, NVFP4 H-MultiScale, 2-Term W4A4, MXFP6-E2M3, & SP Swizzlers)
# ==============================================================================

_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1_to_f32(nib: int) -> float:
    m = _E2M1_MAG[nib & 7]
    return -m if (nib & 8) else m


def f32_to_e2m1(x: float) -> int:
    xf = float(np.float32(x))
    if math.isnan(xf):
        return 0
    s = 8 if xf < 0.0 else 0
    a = -xf if xf < 0.0 else xf
    if a <= 0.25: c = 0
    elif a < 0.75: c = 1
    elif a <= 1.25: c = 2
    elif a < 1.75: c = 3
    elif a <= 2.50: c = 4
    elif a < 3.50: c = 5
    elif a <= 5.00: c = 6
    else: c = 7
    return s | c


def e2m3_to_f32(code6: int) -> float:
    s = (code6 >> 5) & 1
    e = (code6 >> 3) & 3
    m = code6 & 7
    mag = (m * 0.125) if e == 0 else ((1.0 + m * 0.125) * float(1 << (e - 1)))
    return -mag if s else mag


def f32_to_e2m3(x: float) -> int:
    xf = np.float32(x)
    if math.isnan(float(xf)):
        return 0
    s = 32 if float(xf) < 0.0 else 0
    a = np.float32(-xf) if float(xf) < 0.0 else xf
    if float(a) >= 7.5:
        return s | 31
    if float(a) < 1.0:
        sc = np.float32(a * np.float32(8.0))
        m = int(sc)
        fr = float(np.float32(sc - np.float32(m)))
        if fr > 0.5 or (fr == 0.5 and (m & 1)):
            m += 1
        return s | m
    if float(a) < 2.0:
        sc = np.float32(np.float32(a - np.float32(1.0)) * np.float32(8.0))
        m = int(sc)
        fr = float(np.float32(sc - np.float32(m)))
        if fr > 0.5 or (fr == 0.5 and (m & 1)):
            m += 1
        return s | (8 + m)
    if float(a) < 4.0:
        sc = np.float32(np.float32(a - np.float32(2.0)) * np.float32(4.0))
        m = int(sc)
        fr = float(np.float32(sc - np.float32(m)))
        if fr > 0.5 or (fr == 0.5 and (m & 1)):
            m += 1
        return s | (16 + m)
    sc = np.float32(np.float32(a - np.float32(4.0)) * np.float32(2.0))
    m = int(sc)
    fr = float(np.float32(sc - np.float32(m)))
    if fr > 0.5 or (fr == 0.5 and (m & 1)):
        m += 1
    if m > 7:
        m = 7
    return s | (24 + m)


def fp8_e4m3fn_to_f32(b: int) -> float:
    sign = (b & 0x80) << 24
    exp = (b >> 3) & 0xF
    mant = b & 7
    if exp == 0xF and mant == 7:
        return 0.0
    if exp == 0:
        if mant == 0:
            return struct.unpack("<f", struct.pack("<I", sign))[0]
        mag = mant * (1.0 / 512.0)
        return -mag if sign else mag
    bits = sign | ((exp + 120) << 23) | (mant << 20)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def ue4m3_to_f32(b: int) -> float:
    return fp8_e4m3fn_to_f32(b & 0x7F)


def f32_to_ue4m3(x: float) -> int:
    xf = np.float32(x)
    if not (float(xf) > 0.0):
        return 0
    if float(xf) >= 448.0:
        return 0x7E
    if float(xf) < (1.0 / 512.0):
        return 1 if float(xf) > (1.0 / 1024.0) else 0
    if float(xf) < (1.0 / 64.0):
        sc = np.float32(xf * np.float32(512.0))
        m = int(sc)
        fr = float(np.float32(sc - np.float32(m)))
        if fr > 0.5 or (fr == 0.5 and (m & 1)):
            m += 1
        return 0x08 if m >= 8 else m
    bits = struct.unpack("<I", struct.pack("<f", float(xf)))[0]
    exp = ((bits >> 23) & 0xFF) - 120
    mant23 = bits & 0x7FFFFF
    r = mant23 + 0x7FFFF + ((mant23 >> 20) & 1)
    if r & 0x800000:
        r = 0
        exp += 1
    m3 = (r >> 20) & 7
    if exp >= 15 and m3 >= 7:
        return 0x7E
    if exp >= 16:
        return 0x7E
    if exp <= 0:
        return 0x08
    return (exp << 3) | m3


def ue8m0_to_f32(e: int) -> float:
    if e == 0xFF:
        return 0.0
    if e == 0:
        return struct.unpack("<f", struct.pack("<I", 0x00400000))[0]
    return struct.unpack("<f", struct.pack("<I", e << 23))[0]


def f32_to_ue8m0(target_scale: float) -> int:
    if not (target_scale > 0.0):
        return 0
    u = struct.unpack("<I", struct.pack("<f", float(target_scale)))[0]
    exp = (u >> 23) & 0xFF
    if (u & 0x7FFFFF) != 0 and exp < 254:
        exp += 1
    return max(1, min(254, exp))


def encode_bxq_mxfp4_block(src32: np.ndarray, curv32: Optional[np.ndarray] = None) -> bytes:
    """Bit-exact match with bxq.h::encode_block_mxfp4_hmultiscale (de in {0,-1,-2}, 17 B, pure FP32 ops)."""
    w_arr = np.asarray(src32, dtype=np.float32)
    if w_arr.size != 32:
        raise ValueError(f"Expected 32 elements for BXQ-MXFP4 block, got {w_arr.size}")
    w = w_arr.reshape(32)
    c = None if curv32 is None else np.asarray(curv32, dtype=np.float32).reshape(32)
    if not bool(np.all(np.isfinite(w))):
        return bytes(17)
    amax = np.float32(np.max(np.abs(w)))
    if not (float(amax) > 0.0):
        return bytes(17)
    eps30 = np.float32(1e-30)
    e_nom = f32_to_ue8m0(np.float32(amax / np.float32(6.0)))
    best_e = 0
    best_err = np.float32(1e38)
    best_q = [0] * 32
    found = False
    for de in (0, -1, -2):
        e_i = e_nom + de
        if e_i < 1 or e_i > 254:
            continue
        sc = np.float32(ue8m0_to_f32(e_i))
        if not (float(sc) > float(eps30)):
            continue
        inv_sc = np.float32(np.float32(1.0) / sc)
        herr = np.float32(0.0)
        qtmp = [0] * 32
        for i in range(32):
            q = f32_to_e2m1(np.float32(w[i] * inv_sc))
            qtmp[i] = q
            diff = np.float32(w[i] - np.float32(np.float32(e2m1_to_f32(q)) * sc))
            wt = c[i] if c is not None else np.float32(1.0)
            herr = np.float32(herr + np.float32(np.float32(wt * diff) * diff))
        if math.isfinite(float(herr)) and (not found or float(herr) < float(best_err)):
            found = True
            best_err, best_e, best_q = herr, e_i, qtmp
    if not found:
        return bytes(17)
    dst = bytearray(17)
    dst[0] = best_e
    # Canonical GGML_TYPE_MXFP4 (id=39) split-half nibble order: lo = elem[i], hi = elem[i + 16].
    for i in range(16):
        dst[1 + i] = (best_q[i] & 0xF) | ((best_q[i + 16] & 0xF) << 4)
    return bytes(dst)


def decode_bxq_mxfp4_block(src17: bytes) -> np.ndarray:
    if len(src17) != 17:
        raise ValueError(f"Expected 17 bytes for BXQ-MXFP4 block, got {len(src17)}")
    sc = np.float32(ue8m0_to_f32(src17[0]))
    out = np.empty(32, dtype=np.float32)
    for i in range(16):
        byte = src17[1 + i]
        out[i] = np.float32(e2m1_to_f32(byte & 0xF)) * sc
        out[i + 16] = np.float32(e2m1_to_f32(byte >> 4)) * sc
    return out


def quant_bxq_mxfp4_twoterm(src32: np.ndarray) -> Tuple[bytes, bytes]:
    w_arr = np.asarray(src32, dtype=np.float32)
    if w_arr.size != 32:
        raise ValueError(f"Expected 32 elements for BXQ-MXFP4 block, got {w_arr.size}")
    w = w_arr.reshape(32)
    t1 = encode_bxq_mxfp4_block(w)
    r1 = decode_bxq_mxfp4_block(t1)
    t2 = encode_bxq_mxfp4_block(w - r1)
    return t1, t2


def pack_bxq_mxfp4_sp(src: bytes, M: int, nb32: int) -> bytes:
    m_tiles = M >> 3
    row_b = nb32 * 17
    tile_rb = nb32 * 136
    dst = bytearray(M * row_b)
    for mt in range(m_tiles):
        for b in range(nb32):
            to = mt * tile_rb + b * 136
            for r in range(8):
                so = (mt * 8 + r) * row_b + b * 17
                dst[to + r] = src[so]
                dst[to + 8 + r * 16 : to + 8 + r * 16 + 16] = src[so + 1 : so + 17]
    r_tail = m_tiles * 8
    if r_tail < M:
        dst[m_tiles * tile_rb :] = src[r_tail * row_b :]
    return bytes(dst)


def unpack_bxq_mxfp4_row_sp(mat: bytes, M: int, nb32: int, r: int) -> bytes:
    m_tiles = M >> 3
    row_b = nb32 * 17
    tile_rb = nb32 * 136
    if r >= m_tiles * 8:
        off = m_tiles * tile_rb + (r - m_tiles * 8) * row_b
        return mat[off : off + row_b]
    mt, j = r >> 3, r & 7
    out = bytearray(row_b)
    for b in range(nb32):
        to = mt * tile_rb + b * 136
        bo = b * 17
        out[bo] = mat[to + j]
        out[bo + 1 : bo + 17] = mat[to + 8 + j * 16 : to + 8 + j * 16 + 16]
    return bytes(out)


def encode_bxq_nvfp4_block(
    src64: np.ndarray,
    scale2: float = 1.0,
    curv64: Optional[np.ndarray] = None,
) -> bytes:
    """Bit-exact match with bxq.h::encode_block_nvfp4_hmultiscale (4/6/5/3/2.5, +0 B!, pure FP32 ops)."""
    w_arr = np.asarray(src64, dtype=np.float32)
    if w_arr.size != 64:
        raise ValueError(f"Expected 64 elements for BXQ-NVFP4 block, got {w_arr.size}")
    w = w_arr.reshape(64)
    c = None if curv64 is None else np.asarray(curv64, dtype=np.float32).reshape(64)
    s2 = np.float32(scale2)
    eps30 = np.float32(1e-30)
    inv_s2 = np.float32(np.float32(1.0) / s2) if float(s2) > float(eps30) else np.float32(1.0)
    dst = bytearray(36)
    divs = (np.float32(6.0), np.float32(4.0), np.float32(5.0), np.float32(3.0), np.float32(2.5))
    for sb in range(4):
        p = w[sb * 16 : (sb + 1) * 16]
        d = None if c is None else c[sb * 16 : (sb + 1) * 16]
        if not bool(np.all(np.isfinite(p))):
            continue
        amax = np.float32(np.max(np.abs(p)))
        if not (float(amax) > 0.0):
            continue
        best_u8 = 0
        best_err = np.float32(1e38)
        best_q = [0] * 16
        found = False
        for dv in divs:
            cand_u8 = f32_to_ue4m3(np.float32(np.float32(amax / dv) * inv_s2))
            eff_d = np.float32(np.float32(ue4m3_to_f32(cand_u8)) * s2)
            if not (float(eff_d) > float(eps30)):
                continue
            inv_d = np.float32(np.float32(1.0) / eff_d)
            herr = np.float32(0.0)
            qtmp = [0] * 16
            for i in range(16):
                q = f32_to_e2m1(np.float32(p[i] * inv_d))
                qtmp[i] = q
                diff = np.float32(p[i] - np.float32(np.float32(e2m1_to_f32(q)) * eff_d))
                wt = d[i] if d is not None else np.float32(1.0)
                herr = np.float32(herr + np.float32(np.float32(wt * diff) * diff))
            if math.isfinite(float(herr)) and (not found or float(herr) < float(best_err)):
                found = True
                best_err = herr
                best_u8 = cand_u8
                best_q = qtmp
        if not found:
            continue
        dst[sb] = best_u8
        for i in range(8):
            dst[4 + sb * 8 + i] = (best_q[2 * i] & 0xF) | ((best_q[2 * i + 1] & 0xF) << 4)
    return bytes(dst)


def decode_bxq_nvfp4_block(src36: bytes, scale2: float = 1.0) -> np.ndarray:
    if len(src36) != 36:
        raise ValueError(f"Expected 36 bytes for BXQ-NVFP4 block, got {len(src36)}")
    out = np.empty(64, dtype=np.float32)
    s2 = np.float32(scale2)
    for sb in range(4):
        d = np.float32(ue4m3_to_f32(src36[sb])) * s2
        for i in range(8):
            byte = src36[4 + sb * 8 + i]
            out[sb * 16 + 2 * i] = np.float32(e2m1_to_f32(byte & 0xF)) * d
            out[sb * 16 + 2 * i + 1] = np.float32(e2m1_to_f32(byte >> 4)) * d
    return out


def quant_bxq_nvfp4_twoterm(src64: np.ndarray, scale2: float = 1.0) -> Tuple[bytes, bytes]:
    w_arr = np.asarray(src64, dtype=np.float32)
    if w_arr.size != 64:
        raise ValueError(f"Expected 64 elements for BXQ-NVFP4 block, got {w_arr.size}")
    w = w_arr.reshape(64)
    t1 = encode_bxq_nvfp4_block(w, scale2=scale2)
    r1 = decode_bxq_nvfp4_block(t1, scale2=scale2)
    t2 = encode_bxq_nvfp4_block(w - r1, scale2=scale2)
    return t1, t2


def pack_bxq_nvfp4_sp(src: bytes, M: int, nb64: int) -> bytes:
    m_tiles = M >> 3
    row_b = nb64 * 36
    tile_rb = nb64 * 288
    dst = bytearray(M * row_b)
    for mt in range(m_tiles):
        for b in range(nb64):
            to = mt * tile_rb + b * 288
            for r in range(8):
                so = (mt * 8 + r) * row_b + b * 36
                dst[to + r * 4 : to + r * 4 + 4] = src[so : so + 4]
                dst[to + 32 + r * 32 : to + 32 + r * 32 + 32] = src[so + 4 : so + 36]
    r_tail = m_tiles * 8
    if r_tail < M:
        dst[m_tiles * tile_rb :] = src[r_tail * row_b :]
    return bytes(dst)


def unpack_bxq_nvfp4_row_sp(mat: bytes, M: int, nb64: int, r: int) -> bytes:
    m_tiles = M >> 3
    row_b = nb64 * 36
    tile_rb = nb64 * 288
    if r >= m_tiles * 8:
        off = m_tiles * tile_rb + (r - m_tiles * 8) * row_b
        return mat[off : off + row_b]
    mt, j = r >> 3, r & 7
    out = bytearray(row_b)
    for b in range(nb64):
        to = mt * tile_rb + b * 288
        bo = b * 36
        out[bo : bo + 4] = mat[to + j * 4 : to + j * 4 + 4]
        out[bo + 4 : bo + 36] = mat[to + 32 + j * 32 : to + 32 + j * 32 + 32]
    return bytes(out)


def encode_bxq_mxfp6_block(src32: np.ndarray, curv32: Optional[np.ndarray] = None) -> bytes:
    w_arr = np.asarray(src32, dtype=np.float32)
    if w_arr.size != 32:
        raise ValueError(f"Expected 32 elements for BXQ-MXFP6 block, got {w_arr.size}")
    w = w_arr.reshape(32)
    c = None if curv32 is None else np.asarray(curv32, dtype=np.float32).reshape(32)
    if not bool(np.all(np.isfinite(w))):
        return bytes(25)
    amax = np.float32(np.max(np.abs(w)))
    if not (float(amax) > 0.0):
        return bytes(25)
    e_nom = f32_to_ue8m0(np.float32(amax / np.float32(7.5)))
    best_e = 0
    best_err = np.float32(1e38)
    best_c = [0] * 32
    found = False
    for de in (0, -1):
        e_i = e_nom + de
        if e_i < 1 or e_i > 254:
            continue
        sc = np.float32(ue8m0_to_f32(e_i))
        inv_sc = np.float32(np.float32(1.0) / sc)
        herr = np.float32(0.0)
        ctmp = [0] * 32
        for i in range(32):
            q = f32_to_e2m3(np.float32(w[i] * inv_sc))
            ctmp[i] = q
            diff = np.float32(w[i] - np.float32(np.float32(e2m3_to_f32(q)) * sc))
            wt = c[i] if c is not None else np.float32(1.0)
            herr = np.float32(herr + np.float32(np.float32(wt * diff) * diff))
        if math.isfinite(float(herr)) and (not found or float(herr) < float(best_err)):
            found = True
            best_err, best_e, best_c = herr, e_i, ctmp
    if not found:
        return bytes(25)
    dst = bytearray(25)
    dst[0] = best_e
    for g in range(8):
        w24 = (best_c[4 * g] & 63) | ((best_c[4 * g + 1] & 63) << 6) | ((best_c[4 * g + 2] & 63) << 12) | ((best_c[4 * g + 3] & 63) << 18)
        dst[1 + 3 * g + 0] = w24 & 0xFF
        dst[1 + 3 * g + 1] = (w24 >> 8) & 0xFF
        dst[1 + 3 * g + 2] = (w24 >> 16) & 0xFF
    return bytes(dst)


def decode_bxq_mxfp6_block(src25: bytes) -> np.ndarray:
    if len(src25) != 25:
        raise ValueError(f"Expected 25 bytes for BXQ-MXFP6 block, got {len(src25)}")
    sc = np.float32(ue8m0_to_f32(src25[0]))
    out = np.empty(32, dtype=np.float32)
    for g in range(8):
        w24 = src25[1 + 3 * g] | (src25[1 + 3 * g + 1] << 8) | (src25[1 + 3 * g + 2] << 16)
        out[4 * g + 0] = np.float32(e2m3_to_f32(w24 & 63)) * sc
        out[4 * g + 1] = np.float32(e2m3_to_f32((w24 >> 6) & 63)) * sc
        out[4 * g + 2] = np.float32(e2m3_to_f32((w24 >> 12) & 63)) * sc
        out[4 * g + 3] = np.float32(e2m3_to_f32((w24 >> 18) & 63)) * sc
    return out


def pack_bxq_mxfp6_sp(src: bytes, M: int, nb32: int) -> bytes:
    m_tiles = M >> 3
    row_b = nb32 * 25
    tile_rb = nb32 * 200
    dst = bytearray(M * row_b)
    for mt in range(m_tiles):
        for b in range(nb32):
            to = mt * tile_rb + b * 200
            for r in range(8):
                so = (mt * 8 + r) * row_b + b * 25
                dst[to + r] = src[so]
                dst[to + 8 + r * 24 : to + 8 + r * 24 + 24] = src[so + 1 : so + 25]
    r_tail = m_tiles * 8
    if r_tail < M:
        dst[m_tiles * tile_rb :] = src[r_tail * row_b :]
    return bytes(dst)


def unpack_bxq_mxfp6_row_sp(mat: bytes, M: int, nb32: int, r: int) -> bytes:
    m_tiles = M >> 3
    row_b = nb32 * 25
    tile_rb = nb32 * 200
    if r >= m_tiles * 8:
        off = m_tiles * tile_rb + (r - m_tiles * 8) * row_b
        return mat[off : off + row_b]
    mt, j = r >> 3, r & 7
    out = bytearray(row_b)
    for b in range(nb32):
        to = mt * tile_rb + b * 200
        bo = b * 25
        out[bo] = mat[to + j]
        out[bo + 1 : bo + 25] = mat[to + 8 + j * 24 : to + 8 + j * 24 + 24]
    return bytes(out)


# ==============================================================================
# XQ-KV (Bit-Exact head_dim=128 & head_dim=256: R_128 K4-Rot & NVFP4 + 1-Bit QJL)
# ==============================================================================

_QJL_CONST_128 = np.float32(0.110778366)
_QJL_CONST_256 = np.float32(0.078332135)
_QJL_RAD256 = np.array(
    [1.0 if ((((i * 0x9E3779B9 + 0x517CC1B7) & 0xFFFFFFFF) >> 16) & 1) else -1.0 for i in range(256)],
    dtype=np.float32,
)
_QJL_RAD128 = _QJL_RAD256[:128]


def encode_xq_kv_key128_k4_rot(k_in: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """Bit-exact match with xq_kv.h::encode_key_head128_k4_rot (80 B / 128-dim head, pure FP32 ops)."""
    k_rot = rot128_fwd(np.asarray(k_in, dtype=np.float32).reshape(128))
    codes = bytearray(64)
    meta8 = np.zeros(8, dtype=np.uint16)
    for g in range(4):
        p = k_rot[g * 32 : (g + 1) * 32]
        vmin = np.float32(np.min(p))
        vmax = np.float32(np.max(p))
        scale = np.float32(np.float32(vmax - vmin) / np.float32(15.0)) if float(vmax) > float(vmin) else np.float32(0.0)
        h_sc = f32_to_f16_bits(scale)
        h_mn = f32_to_f16_bits(vmin)
        meta8[2 * g + 0] = np.uint16(h_sc)
        meta8[2 * g + 1] = np.uint16(h_mn)
        sc = f16_bits_to_f32(h_sc)
        mn = f16_bits_to_f32(h_mn)
        inv = np.float32(np.float32(1.0) / sc) if float(sc) > 0.0 else np.float32(0.0)
        for j in range(16):
            q0 = max(0, min(15, int(np.rint(np.float32(np.float32(p[2 * j] - mn) * inv)))))
            q1 = max(0, min(15, int(np.rint(np.float32(np.float32(p[2 * j + 1] - mn) * inv)))))
            codes[g * 16 + j] = (q0 & 0xF) | ((q1 & 0xF) << 4)
    return bytes(codes), meta8


def dot_xq_kv_key128_k4_rot(q_in: np.ndarray, codes64: bytes, meta8: np.ndarray) -> float:
    q_rot = rot128_fwd(np.asarray(q_in, dtype=np.float32).reshape(128))
    acc = np.float32(0.0)
    for g in range(4):
        sc = f16_bits_to_f32(int(meta8[2 * g + 0]))
        mn = f16_bits_to_f32(int(meta8[2 * g + 1]))
        for j in range(16):
            byte = codes64[g * 16 + j]
            k0 = np.float32(np.float32(float(byte & 0xF)) * sc + mn)
            k1 = np.float32(np.float32(float(byte >> 4)) * sc + mn)
            acc = np.float32(acc + np.float32(q_rot[g * 32 + 2 * j] * k0 + q_rot[g * 32 + 2 * j + 1] * k1))
    return float(acc)


def encode_xq_kv_key128_nvfp4_qjl(k_in: np.ndarray) -> Tuple[bytes, bytes, np.ndarray]:
    """Bit-exact match with xq_kv.h::encode_key_head128_nvfp4_qjl (92 B / 128-dim head)."""
    k_rot = _fwht_inplace_f32(np.asarray(k_in, dtype=np.float32).reshape(128), INV_SQRT128)
    codes = bytearray(64)
    scales = bytearray(8)
    r = np.empty(128, dtype=np.float32)
    r2 = np.float32(0.0)
    for g in range(8):
        amax = np.float32(np.max(np.abs(k_rot[g * 16 : (g + 1) * 16])))
        sb = f32_to_ue4m3(float(np.float32(amax / np.float32(6.0))))
        scales[g] = sb
        sc = np.float32(ue4m3_to_f32(sb))
        inv = np.float32(np.float32(1.0) / sc) if float(sc) > 0.0 else np.float32(0.0)
        for j in range(8):
            i0, i1 = g * 16 + 2 * j, g * 16 + 2 * j + 1
            q0 = f32_to_e2m1(float(np.float32(k_rot[i0] * inv)))
            q1 = f32_to_e2m1(float(np.float32(k_rot[i1] * inv)))
            codes[g * 8 + j] = (q0 & 0xF) | ((q1 & 0xF) << 4)
            r[i0] = np.float32(k_rot[i0] - np.float32(np.float32(e2m1_to_f32(q0)) * sc))
            r[i1] = np.float32(k_rot[i1] - np.float32(np.float32(e2m1_to_f32(q1)) * sc))
            r2 = np.float32(r2 + np.float32(np.float32(r[i0] * r[i0]) + np.float32(r[i1] * r[i1])))
    sr = _fwht_inplace_f32(r * _QJL_RAD128, INV_SQRT128)
    qjl5 = np.zeros(5, dtype=np.uint32)
    for w_i in range(4):
        mask = 0
        for b in range(32):
            if float(sr[w_i * 32 + b]) >= 0.0:
                mask |= (1 << b)
        qjl5[w_i] = np.uint32(mask)
    rnorm_c = np.float32(_QJL_CONST_128 * np.float32(math.sqrt(float(r2))))
    qjl5[4] = rnorm_c.view(np.uint32)
    return bytes(codes), bytes(scales), qjl5


def dot_xq_kv_key128_nvfp4_qjl(q_in: np.ndarray, codes64: bytes, scales8: bytes, qjl5: np.ndarray) -> float:
    q_rot = _fwht_inplace_f32(np.asarray(q_in, dtype=np.float32).reshape(128), INV_SQRT128)
    base = np.float32(0.0)
    for g in range(8):
        sc = np.float32(ue4m3_to_f32(scales8[g]))
        for j in range(8):
            byte = codes64[g * 8 + j]
            base = np.float32(base + q_rot[g * 16 + 2 * j] * (np.float32(e2m1_to_f32(byte & 0xF)) * sc))
            base = np.float32(base + q_rot[g * 16 + 2 * j + 1] * (np.float32(e2m1_to_f32(byte >> 4)) * sc))
    sq = _fwht_inplace_f32(q_rot * _QJL_RAD128, INV_SQRT128)
    qjl_dot = np.float32(0.0)
    for w_i in range(4):
        bits = int(qjl5[w_i])
        for b in range(32):
            val = sq[w_i * 32 + b]
            qjl_dot = np.float32(qjl_dot + (val if ((bits >> b) & 1) else -val))
    rnorm_c = np.uint32(qjl5[4]).view(np.float32)
    return float(np.float32(base + rnorm_c * qjl_dot))


def encode_xq_kv_key256(k_in: np.ndarray) -> Tuple[bytes, bytes, np.ndarray]:
    k_rot = _fwht_inplace_f32(np.asarray(k_in, dtype=np.float32).reshape(256), INV_SQRT256)
    codes = bytearray(128)
    scales = bytearray(16)
    r = np.empty(256, dtype=np.float32)
    r2 = np.float32(0.0)
    for g in range(16):
        amax = np.float32(np.max(np.abs(k_rot[g * 16 : (g + 1) * 16])))
        sb = f32_to_ue4m3(float(np.float32(amax / np.float32(6.0))))
        scales[g] = sb
        sc = np.float32(ue4m3_to_f32(sb))
        inv = np.float32(np.float32(1.0) / sc) if float(sc) > 0.0 else np.float32(0.0)
        for j in range(8):
            i0, i1 = g * 16 + 2 * j, g * 16 + 2 * j + 1
            q0 = f32_to_e2m1(float(np.float32(k_rot[i0] * inv)))
            q1 = f32_to_e2m1(float(np.float32(k_rot[i1] * inv)))
            codes[g * 8 + j] = (q0 & 0xF) | ((q1 & 0xF) << 4)
            r[i0] = np.float32(k_rot[i0] - np.float32(np.float32(e2m1_to_f32(q0)) * sc))
            r[i1] = np.float32(k_rot[i1] - np.float32(np.float32(e2m1_to_f32(q1)) * sc))
            r2 = np.float32(r2 + np.float32(np.float32(r[i0] * r[i0]) + np.float32(r[i1] * r[i1])))
    sr = _fwht_inplace_f32(r * _QJL_RAD256, INV_SQRT256)
    qjl9 = np.zeros(9, dtype=np.uint32)
    for w_i in range(8):
        mask = 0
        for b in range(32):
            if float(sr[w_i * 32 + b]) >= 0.0:
                mask |= (1 << b)
        qjl9[w_i] = np.uint32(mask)
    rnorm_c = np.float32(_QJL_CONST_256 * np.float32(math.sqrt(float(r2))))
    qjl9[8] = rnorm_c.view(np.uint32)
    return bytes(codes), bytes(scales), qjl9


def dot_xq_kv_key256(q_in: np.ndarray, codes128: bytes, scales16: bytes, qjl9: np.ndarray) -> float:
    q_rot = _fwht_inplace_f32(np.asarray(q_in, dtype=np.float32).reshape(256), INV_SQRT256)
    base = np.float32(0.0)
    for g in range(16):
        sc = np.float32(ue4m3_to_f32(scales16[g]))
        for j in range(8):
            byte = codes128[g * 8 + j]
            base = np.float32(base + q_rot[g * 16 + 2 * j] * (np.float32(e2m1_to_f32(byte & 0xF)) * sc))
            base = np.float32(base + q_rot[g * 16 + 2 * j + 1] * (np.float32(e2m1_to_f32(byte >> 4)) * sc))
    sq = _fwht_inplace_f32(q_rot * _QJL_RAD256, INV_SQRT256)
    qjl_dot = np.float32(0.0)
    for w_i in range(8):
        bits = int(qjl9[w_i])
        for b in range(32):
            val = sq[w_i * 32 + b]
            qjl_dot = np.float32(qjl_dot + (val if ((bits >> b) & 1) else -val))
    rnorm_c = np.uint32(qjl9[8]).view(np.float32)
    return float(np.float32(base + rnorm_c * qjl_dot))


# ==============================================================================
# XQ-KV v2: Online Per-Head Mean-Centered Codecs (Exact Beta(128) Spherical Lloyd-Max)
# ==============================================================================

SPHERE_LLOYD_2 = np.array([-1.5052462, -0.4524794, 0.4524794, 1.5052462], dtype=np.float32)
SPHERE_LLOYD_3 = np.array(
    [-2.1315586, -1.3367026, -0.7534242, -0.2444649, 0.2444649, 0.7534242, 1.3367026, 2.1315586],
    dtype=np.float32,
)
SPHERE_LLOYD_4 = np.array(
    [
        -2.6894436, -2.0465935, -1.6050255, -1.2484086,
        -0.9376617, -0.6540799, -0.3866932, -0.1279871,
        +0.1279871, +0.3866932, +0.6540799, +0.9376617,
        +1.2484086, +1.6050255, +2.0465935, +2.6894436,
    ],
    dtype=np.float32,
)


class RunningHeadMean128:
    """Online per-head running mean accumulator (~1 KiB/head) matching xq_kv.h::RunningHeadMean128."""

    def __init__(self) -> None:
        self._sum = np.zeros(128, dtype=np.float64)
        self.count = 0

    def reset(self) -> None:
        self._sum.fill(0.0)
        self.count = 0

    def update(self, v: np.ndarray) -> None:
        arr = np.asarray(v, dtype=np.float32).reshape(128)
        self._sum += arr.astype(np.float64)
        self.count += 1

    def get_mean(self) -> np.ndarray:
        if self.count == 0:
            return np.zeros(128, dtype=np.float32)
        return (self._sum / float(self.count)).astype(np.float32)


def _sphere_lloyd_table(bits: int) -> np.ndarray:
    if bits == 2:
        return SPHERE_LLOYD_2
    if bits == 3:
        return SPHERE_LLOYD_3
    if bits == 4:
        return SPHERE_LLOYD_4
    raise ValueError(f"Unsupported spherical Lloyd-Max bitwidth={bits} (expected 2, 3, or 4)")


def _nearest_centroid_u8(z: np.float32, tbl: np.ndarray) -> int:
    best = 0
    d0 = np.float32(z - tbl[0])
    best_d = np.float32(d0 * d0)
    for i in range(1, tbl.shape[0]):
        di = np.float32(z - tbl[i])
        d = np.float32(di * di)
        if float(d) < float(best_d):
            best_d = d
            best = i
    return best


def _pack_sphere_codes_128(q: List[int], bits: int) -> bytes:
    if bits == 2:
        out = bytearray(32)
        for i in range(32):
            out[i] = (q[4 * i] & 3) | ((q[4 * i + 1] & 3) << 2) | ((q[4 * i + 2] & 3) << 4) | ((q[4 * i + 3] & 3) << 6)
        return bytes(out)
    if bits == 3:
        out = bytearray(48)
        for g in range(16):
            w24 = 0
            for j in range(8):
                w24 |= (q[8 * g + j] & 7) << (3 * j)
            out[3 * g + 0] = w24 & 0xFF
            out[3 * g + 1] = (w24 >> 8) & 0xFF
            out[3 * g + 2] = (w24 >> 16) & 0xFF
        return bytes(out)
    out = bytearray(64)
    for i in range(64):
        out[i] = (q[2 * i] & 0xF) | ((q[2 * i + 1] & 0xF) << 4)
    return bytes(out)


def _unpack_sphere_codes_128(codes: bytes, bits: int) -> List[int]:
    q = [0] * 128
    if bits == 2:
        if len(codes) != 32:
            raise ValueError(f"Expected 32 bytes for 2-bit spherical codes, got {len(codes)}")
        for i in range(32):
            b = codes[i]
            q[4 * i + 0] = b & 3
            q[4 * i + 1] = (b >> 2) & 3
            q[4 * i + 2] = (b >> 4) & 3
            q[4 * i + 3] = (b >> 6) & 3
    elif bits == 3:
        if len(codes) != 48:
            raise ValueError(f"Expected 48 bytes for 3-bit spherical codes, got {len(codes)}")
        for g in range(16):
            w24 = codes[3 * g] | (codes[3 * g + 1] << 8) | (codes[3 * g + 2] << 16)
            for j in range(8):
                q[8 * g + j] = (w24 >> (3 * j)) & 7
    else:
        if len(codes) != 64:
            raise ValueError(f"Expected 64 bytes for 4-bit spherical codes, got {len(codes)}")
        for i in range(64):
            b = codes[i]
            q[2 * i + 0] = b & 0xF
            q[2 * i + 1] = b >> 4
    return q


def encode_xq_kv_key128_k4_rot_centered(
    k_in: np.ndarray, mu_k: Optional[np.ndarray]
) -> Tuple[bytes, np.ndarray]:
    k_arr = np.asarray(k_in, dtype=np.float32).reshape(128)
    kc = k_arr if mu_k is None else np.float32(k_arr - np.asarray(mu_k, dtype=np.float32).reshape(128))
    return encode_xq_kv_key128_k4_rot(kc)


def dot_xq_kv_key128_k4_rot_centered(
    q_in: np.ndarray, mu_k: Optional[np.ndarray], codes64: bytes, meta8: np.ndarray
) -> float:
    q_arr = np.asarray(q_in, dtype=np.float32).reshape(128)
    mu_dot = np.float32(0.0)
    if mu_k is not None:
        m = np.asarray(mu_k, dtype=np.float32).reshape(128)
        for i in range(128):
            mu_dot = np.float32(mu_dot + np.float32(q_arr[i] * m[i]))
    return float(np.float32(mu_dot + np.float32(dot_xq_kv_key128_k4_rot(q_arr, codes64, meta8))))


def encode_xq_kv_key128_tq_qjl_centered(
    k_in: np.ndarray, mu_k: Optional[np.ndarray], k_bits: int = 3
) -> Tuple[bytes, np.ndarray]:
    """Bit-exact match with xq_kv.h::encode_key_head128_tq_qjl_centered (52 B @ 2b, 68 B @ 3b, 84 B @ 4b)."""
    tbl = _sphere_lloyd_table(k_bits)
    code_bytes = 16 * k_bits
    k_arr = np.asarray(k_in, dtype=np.float32).reshape(128)
    m_arr = None if mu_k is None else np.asarray(mu_k, dtype=np.float32).reshape(128)
    kc = np.empty(128, dtype=np.float32)
    n2 = np.float32(0.0)
    ok = True
    for i in range(128):
        v = np.float32(k_arr[i] - m_arr[i]) if m_arr is not None else k_arr[i]
        if not math.isfinite(float(v)):
            ok = False
        kc[i] = v
        n2 = np.float32(n2 + np.float32(v * v))
    unit_raw = np.float32(np.float32(math.sqrt(float(n2))) * INV_SQRT128)
    h_unit = f32_to_f16_bits(unit_raw) if (ok and math.isfinite(float(unit_raw)) and float(unit_raw) > 1e-12) else 0
    eff_unit = f16_bits_to_f32(h_unit)
    if not ok or not (float(eff_unit) > 0.0):
        return bytes(code_bytes), np.zeros(5, dtype=np.uint32)

    k_rot = rot128_fwd(kc)
    inv_unit = np.float32(np.float32(1.0) / eff_unit)
    q = [0] * 128
    r = np.empty(128, dtype=np.float32)
    r2 = np.float32(0.0)
    for i in range(128):
        qi = _nearest_centroid_u8(np.float32(k_rot[i] * inv_unit), tbl)
        q[i] = qi
        r[i] = np.float32(k_rot[i] - np.float32(tbl[qi] * eff_unit))
        r2 = np.float32(r2 + np.float32(r[i] * r[i]))
    codes = _pack_sphere_codes_128(q, k_bits)

    sr = _fwht_inplace_f32(r * _QJL_RAD128, INV_SQRT128)
    qjl5 = np.zeros(5, dtype=np.uint32)
    for w_i in range(4):
        mask = 0
        for b in range(32):
            if float(sr[w_i * 32 + b]) >= 0.0:
                mask |= (1 << b)
        qjl5[w_i] = np.uint32(mask)
    rnorm_c = np.float32(_QJL_CONST_128 * np.float32(math.sqrt(float(r2))))
    h_rn = f32_to_f16_bits(rnorm_c) if math.isfinite(float(rnorm_c)) else 0
    qjl5[4] = np.uint32((h_unit & 0xFFFF) | ((h_rn & 0xFFFF) << 16))
    return codes, qjl5


def dot_xq_kv_key128_tq_qjl_centered(
    q_in: np.ndarray, mu_k: Optional[np.ndarray], k_bits: int, codes: bytes, qjl5: np.ndarray
) -> float:
    tbl = _sphere_lloyd_table(k_bits)
    q_arr = np.asarray(q_in, dtype=np.float32).reshape(128)
    mu_dot = np.float32(0.0)
    if mu_k is not None:
        m = np.asarray(mu_k, dtype=np.float32).reshape(128)
        for i in range(128):
            mu_dot = np.float32(mu_dot + np.float32(q_arr[i] * m[i]))
    meta_u = int(qjl5[4])
    eff_unit = f16_bits_to_f32(meta_u & 0xFFFF)
    rn_c = f16_bits_to_f32((meta_u >> 16) & 0xFFFF)
    if not (float(eff_unit) > 0.0) and not (float(rn_c) > 0.0):
        return float(mu_dot)

    q_rot = rot128_fwd(q_arr)
    q = _unpack_sphere_codes_128(codes, k_bits)
    base = np.float32(0.0)
    for i in range(128):
        base = np.float32(base + np.float32(q_rot[i] * np.float32(tbl[q[i]] * eff_unit)))

    sq = _fwht_inplace_f32(q_rot * _QJL_RAD128, INV_SQRT128)
    qjl_dot = np.float32(0.0)
    for w_i in range(4):
        bits = int(qjl5[w_i])
        for b in range(32):
            val = sq[w_i * 32 + b]
            qjl_dot = np.float32(qjl_dot + (val if ((bits >> b) & 1) else -val))
    return float(np.float32(np.float32(mu_dot + base) + np.float32(rn_c * qjl_dot)))


def encode_xq_kv_val128_centered(
    v_in: np.ndarray, mu_v: Optional[np.ndarray], v_bits: int = 3
) -> Tuple[bytes, int]:
    """Bit-exact match with xq_kv.h::encode_val_head128_centered (34 B @ 2b, 50 B @ 3b, 66 B @ 4b)."""
    tbl = _sphere_lloyd_table(v_bits)
    code_bytes = 16 * v_bits
    v_arr = np.asarray(v_in, dtype=np.float32).reshape(128)
    m_arr = None if mu_v is None else np.asarray(mu_v, dtype=np.float32).reshape(128)
    vc = np.empty(128, dtype=np.float32)
    n2 = np.float32(0.0)
    ok = True
    for i in range(128):
        v = np.float32(v_arr[i] - m_arr[i]) if m_arr is not None else v_arr[i]
        if not math.isfinite(float(v)):
            ok = False
        vc[i] = v
        n2 = np.float32(n2 + np.float32(v * v))
    unit_raw = np.float32(np.float32(math.sqrt(float(n2))) * INV_SQRT128)
    h_unit = f32_to_f16_bits(unit_raw) if (ok and math.isfinite(float(unit_raw)) and float(unit_raw) > 1e-12) else 0
    eff_unit = f16_bits_to_f32(h_unit)
    if not ok or not (float(eff_unit) > 0.0):
        return bytes(code_bytes), 0
    v_rot = rot128_fwd(vc)
    inv_unit = np.float32(np.float32(1.0) / eff_unit)
    q = [_nearest_centroid_u8(np.float32(v_rot[i] * inv_unit), tbl) for i in range(128)]
    return _pack_sphere_codes_128(q, v_bits), h_unit


def decode_xq_kv_val128_centered_rot(codes: bytes, unit_f16: int, v_bits: int = 3) -> np.ndarray:
    tbl = _sphere_lloyd_table(v_bits)
    eff_unit = f16_bits_to_f32(unit_f16)
    if not (float(eff_unit) > 0.0):
        return np.zeros(128, dtype=np.float32)
    q = _unpack_sphere_codes_128(codes, v_bits)
    out = np.empty(128, dtype=np.float32)
    for i in range(128):
        out[i] = np.float32(tbl[q[i]] * eff_unit)
    return out


def decode_xq_kv_val128_centered(
    codes: bytes, unit_f16: int, mu_v: Optional[np.ndarray], v_bits: int = 3
) -> np.ndarray:
    v_out = rot128_inv(decode_xq_kv_val128_centered_rot(codes, unit_f16, v_bits))
    if mu_v is not None:
        v_out = np.float32(v_out + np.asarray(mu_v, dtype=np.float32).reshape(128))
    return v_out


# ==============================================================================
# Cross-Language Binary Test Vector Dumper (Python <-> C++ 0-Bit Mismatch Gate)
# ==============================================================================


def dump_cross_lang_vectors(out_path: str) -> None:
    """Dump deterministic test vectors for ALL 13 VXQ + ALL 13 ATXQ tiers + BXQ-FP4 + BXQ-FP6 + XQ-KV."""
    rng = np.random.default_rng(20260410)
    M, K = 10, 256  # tests full [8x128] super-tiles + tail rows (rows 8, 9) + multi-block K!
    W = rng.standard_normal((M, K)).astype(np.float32)
    buf = bytearray()
    buf.extend(b"XQV2")
    buf.extend(struct.pack("<iii", M, K, len(TRELLIS_TIERS)))

    for family, rot_in in (("VXQ", 64), ("ATXQ", 128)):
        for sp in TRELLIS_TIERS:
            # Test Blk128F16 self-contained mode (covers both FP16 scale, full ring, AND Layer-2 SOA parity!)
            blob, _ = encode_trellis_matrix(W, sp.tier_idx, family=family, scale_mode=SCALE_BLK128_F16, rot_in=rot_in, beam=32)
            rec = decode_trellis_matrix(blob, M, K, sp.tier_idx, family=family, scale_mode=SCALE_BLK128_F16, rot_in=rot_in)
            nb = K // 128
            sw_blob = (
                pack_vxq_matrix_qp(blob, M, nb, sp.tier_idx, SCALE_BLK128_F16)
                if family == "VXQ"
                else pack_atxq_matrix_adapair(blob, M, nb, sp.tier_idx, SCALE_BLK128_F16)
            )
            fam_id = 0 if family == "VXQ" else 1
            buf.extend(struct.pack("<iiii", fam_id, sp.tier_idx, rot_in, len(blob)))
            buf.extend(blob)
            buf.extend(sw_blob)
            buf.extend(rec.astype("<f4").tobytes())

    # BXQ-FP4 (64-elem blocks, H-MultiScale with non-trivial curvature!)
    # Dump raw W & curv so C++ independently re-encodes and verifies 0-byte-mismatch encode parity!
    curv = (10.0 ** rng.uniform(-1.0, 1.0, size=(M, K))).astype(np.float32)
    scale2 = np.float32(0.25)
    fp4_blob = bytearray()
    fp4_rec = np.empty((M, K), dtype=np.float32)
    for r in range(M):
        for b in range(K // 64):
            blk = encode_bxq_nvfp4_block(W[r, 64 * b : 64 * (b + 1)], scale2=scale2, curv64=curv[r, 64 * b : 64 * (b + 1)])
            fp4_blob.extend(blk)
            fp4_rec[r, 64 * b : 64 * (b + 1)] = decode_bxq_nvfp4_block(blk, scale2=scale2)
    buf.extend(W.astype("<f4").tobytes())
    buf.extend(curv.astype("<f4").tobytes())
    buf.extend(struct.pack("<fi", float(scale2), len(fp4_blob)))
    buf.extend(fp4_blob)
    buf.extend(fp4_rec.astype("<f4").tobytes())

    # Regression boundary vector for BXQ-NVFP4 FP32 encode parity ([0.2, 0.175, 0...] @ scale2=0.1f)
    b4_edge_in = np.zeros(64, dtype=np.float32)
    b4_edge_in[0] = np.float32(0.2)
    b4_edge_in[1] = np.float32(0.175)
    b4_edge_s2 = np.float32(0.1)
    b4_edge_enc = encode_bxq_nvfp4_block(b4_edge_in, scale2=b4_edge_s2)
    buf.extend(struct.pack("<f", float(b4_edge_s2)))
    buf.extend(b4_edge_in.astype("<f4").tobytes())
    buf.extend(b4_edge_enc)

    # BXQ-FP6 (32-elem blocks, E2M3)
    fp6_blob = bytearray()
    fp6_rec = np.empty((M, K), dtype=np.float32)
    for r in range(M):
        for b in range(K // 32):
            blk = encode_bxq_mxfp6_block(W[r, 32 * b : 32 * (b + 1)], curv32=curv[r, 32 * b : 32 * (b + 1)])
            fp6_blob.extend(blk)
            fp6_rec[r, 32 * b : 32 * (b + 1)] = decode_bxq_mxfp6_block(blk)
    buf.extend(struct.pack("<i", len(fp6_blob)))
    buf.extend(fp6_blob)
    buf.extend(fp6_rec.astype("<f4").tobytes())

    # XQ-KV (256-elem Key + Query dot)
    k_vec = rng.standard_normal(256).astype(np.float32)
    q_vec = rng.standard_normal(256).astype(np.float32)
    k_codes, k_scales, k_qjl = encode_xq_kv_key256(k_vec)
    kv_dot = dot_xq_kv_key256(q_vec, k_codes, k_scales, k_qjl)
    buf.extend(k_vec.astype("<f4").tobytes())
    buf.extend(q_vec.astype("<f4").tobytes())
    buf.extend(k_codes)
    buf.extend(k_scales)
    buf.extend(k_qjl.astype("<u4").tobytes())
    buf.extend(struct.pack("<f", float(kv_dot)))

    # XQ-KV head_dim=128 (NVFP4+QJL & R_128 K4-Rot)
    k128 = rng.standard_normal(128).astype(np.float32)
    q128 = rng.standard_normal(128).astype(np.float32)
    kc128, ks128, kqjl128 = encode_xq_kv_key128_nvfp4_qjl(k128)
    dot128_qjl = dot_xq_kv_key128_nvfp4_qjl(q128, kc128, ks128, kqjl128)
    k4c128, k4m128 = encode_xq_kv_key128_k4_rot(k128)
    dot128_k4 = dot_xq_kv_key128_k4_rot(q128, k4c128, k4m128)
    buf.extend(k128.astype("<f4").tobytes())
    buf.extend(q128.astype("<f4").tobytes())
    buf.extend(kc128)
    buf.extend(ks128)
    buf.extend(kqjl128.astype("<u4").tobytes())
    buf.extend(struct.pack("<f", float(dot128_qjl)))
    buf.extend(k4c128)
    buf.extend(k4m128.astype("<u2").tobytes())
    buf.extend(struct.pack("<f", float(dot128_k4)))

    # Extra 40-vector XQ-KV 128d K4-Rot stress batch (seed 42) verifying 0-byte encode mismatch with C++!
    rng42 = np.random.default_rng(42)
    k4_batch = rng42.standard_normal((40, 128)).astype(np.float32)
    buf.extend(struct.pack("<i", 40))
    for i in range(40):
        c_i, m_i = encode_xq_kv_key128_k4_rot(k4_batch[i])
        buf.extend(k4_batch[i].astype("<f4").tobytes())
        buf.extend(c_i)
        buf.extend(m_i.astype("<u2").tobytes())

    # TXQ v1 (IDs 112..117, kS=3..8, 16x16 circular LSB-first ring bitstream -> exact int8 [-30..+30])
    for kS in range(3, 9):
        syms = rng.integers(0, 1 << kS, size=128, dtype=np.uint8)
        words = pack_txq_tile_symbols(syms, kS)
        dec_s8 = decode_txq_tile_s8(words, kS)
        buf.extend(syms.tobytes())
        buf.extend(words.astype("<u4").tobytes())
        buf.extend(dec_s8.astype("<i1").tobytes())

    # BXQ-MXFP4 (32-elem blocks = 17 B, de in {0,-1,-2})
    mxfp4_blob = bytearray()
    mxfp4_rec = np.empty((M, K), dtype=np.float32)
    for r in range(M):
        for b in range(K // 32):
            blk = encode_bxq_mxfp4_block(W[r, 32 * b : 32 * (b + 1)], curv32=curv[r, 32 * b : 32 * (b + 1)])
            mxfp4_blob.extend(blk)
            mxfp4_rec[r, 32 * b : 32 * (b + 1)] = decode_bxq_mxfp4_block(blk)
    buf.extend(struct.pack("<i", len(mxfp4_blob)))
    buf.extend(mxfp4_blob)
    buf.extend(mxfp4_rec.astype("<f4").tobytes())

    # XQ-KV v2 Online Mean-Centered (K4-Rot-Centered, TQ2/TQ3+QJL-Centered, V3/V4-Centered)
    mu_k = (rng.standard_normal(128) * 3.0).astype(np.float32)
    k_raw = (mu_k + rng.standard_normal(128) * 0.4).astype(np.float32)
    q_raw = rng.standard_normal(128).astype(np.float32)
    mu_v = (rng.standard_normal(128) * 2.0).astype(np.float32)
    v_raw = (mu_v + rng.standard_normal(128) * 0.5).astype(np.float32)
    buf.extend(mu_k.astype("<f4").tobytes())
    buf.extend(k_raw.astype("<f4").tobytes())
    buf.extend(q_raw.astype("<f4").tobytes())
    buf.extend(mu_v.astype("<f4").tobytes())
    buf.extend(v_raw.astype("<f4").tobytes())

    k4c_c, k4m_c = encode_xq_kv_key128_k4_rot_centered(k_raw, mu_k)
    dot_k4c = dot_xq_kv_key128_k4_rot_centered(q_raw, mu_k, k4c_c, k4m_c)
    buf.extend(k4c_c)
    buf.extend(k4m_c.astype("<u2").tobytes())
    buf.extend(struct.pack("<f", float(dot_k4c)))

    for kb in (2, 3, 4):
        tc, tqjl = encode_xq_kv_key128_tq_qjl_centered(k_raw, mu_k, k_bits=kb)
        tdot = dot_xq_kv_key128_tq_qjl_centered(q_raw, mu_k, kb, tc, tqjl)
        buf.extend(tc)
        buf.extend(tqjl.astype("<u4").tobytes())
        buf.extend(struct.pack("<f", float(tdot)))

    for vb in (2, 3, 4):
        vc, vu = encode_xq_kv_val128_centered(v_raw, mu_v, v_bits=vb)
        vdec = decode_xq_kv_val128_centered(vc, vu, mu_v, v_bits=vb)
        buf.extend(vc)
        buf.extend(struct.pack("<H", int(vu)))
        buf.extend(vdec.astype("<f4").tobytes())

    with open(out_path, "wb") as f:
        f.write(buf)
    print(f"[PASS] Wrote XQ v4.0 cross-language vector file: {out_path} ({len(buf)} bytes)")


# ==============================================================================
# TXQ v1: Ultra-Low-Bit Edge-Indexed W=16 Tail-Biting Pure-INT8 IH4 Reference Codec
# ==============================================================================

TXQ_MULT = 0x9E3779B1
TXQ_CENTER_U8 = 30
TXQ_TIERS = (
    (112, 3, "TXQ_T1.5", 0.98),
    (113, 4, "TXQ_T2.0", 1.02),
    (114, 5, "TXQ_T2.5", 1.04),
    (115, 6, "TXQ_T3.0", 1.06),
    (116, 7, "TXQ_T3.5", 1.06),
    (117, 8, "TXQ_T4.0", 1.06),
)


def txq_decode_pair_s8(cw16: int) -> Tuple[int, int]:
    h = ((cw16 & 0xFFFF) * TXQ_MULT) & 0xFFFFFFFF
    a = (h - 15 * ((h >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
    p = (a + (a >> 16)) & 0xFFFFFFFF
    return (p & 0xFF) - TXQ_CENTER_U8, ((p >> 8) & 0xFF) - TXQ_CENTER_U8


def pack_txq_tile_symbols(syms128: np.ndarray, kS: int) -> np.ndarray:
    if not (3 <= kS <= 8):
        raise ValueError(f"TXQ kS={kS} must be in [3..8]")
    s_arr = np.asarray(syms128)
    if s_arr.size != 128:
        raise ValueError(f"Expected 128 symbols, got {s_arr.size}")
    s_flat = s_arr.reshape(128)
    n_words = 4 * kS
    words = np.zeros(n_words, dtype=np.uint32)
    smask = (1 << kS) - 1
    for j in range(128):
        bp = (127 - j) * kS
        w = bp >> 5
        sh = bp & 31
        v = int(s_flat[j]) & smask
        words[w] = np.uint32(int(words[w]) | ((v << sh) & 0xFFFFFFFF))
        if sh + kS > 32:
            words[w + 1] = np.uint32(int(words[w + 1]) | (v >> (32 - sh)))
    return words


def txq_ring_extract_u32(tile_u32: np.ndarray, kS: int, bit_start: int) -> int:
    total_bits = 128 * kS
    n_words = 4 * kS
    bs = bit_start % total_bits
    w0 = bs >> 5
    sh = bs & 31
    lo = int(tile_u32[w0])
    if sh == 0:
        return lo
    w1 = 0 if (w0 + 1 == n_words) else (w0 + 1)
    hi = int(tile_u32[w1])
    return ((lo >> sh) | ((hi << (32 - sh)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def decode_txq_tile_s8(tile_u32: np.ndarray, kS: int) -> np.ndarray:
    if not (3 <= kS <= 8):
        raise ValueError(f"TXQ kS={kS} must be in [3..8]")
    t_arr = np.asarray(tile_u32, dtype=np.uint32)
    if t_arr.size != 4 * kS:
        raise ValueError(f"Expected {4 * kS} u32 words for TXQ kS={kS}, got {t_arr.size}")
    t_flat = t_arr.reshape(4 * kS)
    out = np.empty(256, dtype=np.int8)
    for r in range(16):
        for p2 in range(4):
            pair_idx = r * 8 + p2 * 2
            bits = txq_ring_extract_u32(t_flat, kS, (126 - pair_idx) * kS)
            w0, w1 = txq_decode_pair_s8((bits >> kS) & 0xFFFF)
            w2, w3 = txq_decode_pair_s8(bits & 0xFFFF)
            base = r * 16 + p2 * 4
            out[base + 0] = w0
            out[base + 1] = w1
            out[base + 2] = w2
            out[base + 3] = w3
    return out


def decode_txq_matrix_f32(W_tiles: np.ndarray, row_scales: np.ndarray, M: int, K: int, kS: int) -> np.ndarray:
    if not (3 <= kS <= 8):
        raise ValueError(f"TXQ kS={kS} must be in [3..8]")
    if M <= 0 or K <= 0 or (M % 16) != 0 or (K % 128) != 0:
        raise ValueError(f"TXQ requires M > 0 multiple of 16 and K > 0 multiple of 128, got M={M}, K={K}")
    n_kt = K // 16
    n_words = 4 * kS
    expected_words = (M // 16) * n_kt * n_words
    t_arr = np.asarray(W_tiles, dtype=np.uint32)
    if t_arr.size != expected_words:
        raise ValueError(f"W_tiles size {t_arr.size} != expected {expected_words} for M={M}, K={K}, kS={kS}")
    rs = np.asarray(row_scales, dtype=np.float32)
    if rs.ndim != 1 or rs.shape[0] != M:
        raise ValueError(f"row_scales shape {rs.shape} != expected ({M},)")
    tiles = t_arr.reshape(M // 16, n_kt, n_words)
    out = np.empty((M, K), dtype=np.float32)
    for strip in range(M // 16):
        for kt in range(n_kt):
            ts8 = decode_txq_tile_s8(tiles[strip, kt], kS).reshape(16, 16).astype(np.float32)
            out[strip * 16 : (strip + 1) * 16, kt * 16 : (kt + 1) * 16] = ts8 * rs[strip * 16 : (strip + 1) * 16, None]
    for r in range(M):
        for b in range(K // 128):
            out[r, 128 * b : 128 * (b + 1)] = rot128_inv(out[r, 128 * b : 128 * (b + 1)])
    return out


def run_self_test() -> None:
    rng = np.random.default_rng(2026)
    W = rng.standard_normal((10, 256)).astype(np.float32)

    # 1. Verify exact integer centers, max_u8 <= 128 (T0.5..T5.0 + T4-Fast), & round-trip swizzles!
    for sp in TRELLIS_TIERS:
        cmax = 30 if sp.coarse == "Q2" else 60
        expected_max = sp.sc * cmax + sp.delta * ((1 << sp.f_bits) - 1)
        assert expected_max == sp.max_u8 == 2 * sp.center_u8, f"Invariant mismatch on {sp.name}"
        assert sp.s8_bias == 128 - sp.center_u8
        assert sp.safe_avx2_maddubs == (sp.max_u8 <= 128)

    # 2. Verify VXQ v2.1 & ATXQ v2 SQNR & Layer-2 Quadpair / AdaPair-S8 lossless pack/unpack!
    for family, rot_in, pack_fn, unpack_fn in (
        ("VXQ", 64, pack_vxq_matrix_qp, unpack_vxq_row_qp),
        ("ATXQ", 128, pack_atxq_matrix_adapair, unpack_atxq_row_adapair),
    ):
        for tidx in (0, 1, 2, 3, 5, 7, 9, 11, 12):
            sp = TRELLIS_TIERS[tidx]
            blob, _ = encode_trellis_matrix(W[:2, :128], tidx, family=family, scale_mode=SCALE_BLK128_F16, rot_in=rot_in, beam=64)
            rec = decode_trellis_matrix(blob, 2, 128, tidx, family=family, scale_mode=SCALE_BLK128_F16, rot_in=rot_in)
            sqnr = 10.0 * math.log10(float(np.sum(W[:2, :128] ** 2)) / (float(np.sum((W[:2, :128] - rec) ** 2)) + 1e-30))
            assert math.isfinite(sqnr) and sqnr > (sp.bpw_x2 * 2.0), f"{family} {sp.name} low SQNR={sqnr:.2f}"

        # Layer-2 round-trip on M=10 (1 full [8x128] SOA tile + 2 tail rows) x K=256 (nb=2) across ALL 13 tiers!
        for tidx in range(len(TRELLIS_TIERS)):
            sp = TRELLIS_TIERS[tidx]
            raw = rng.integers(0, 256, size=10 * 2 * sp.block_bytes_128(SCALE_BLK128_F16), dtype=np.uint8).tobytes()
            sw = pack_fn(raw, 10, 2, tidx, SCALE_BLK128_F16)
            rb = 2 * sp.block_bytes_128(SCALE_BLK128_F16)
            for r in range(10):
                assert unpack_fn(sw, 10, 2, r, tidx, SCALE_BLK128_F16) == raw[r * rb : (r + 1) * rb]
            if family == "ATXQ":
                ap, asc = pack_atxq_matrix_adapair_aligned(raw, 10, 2, tidx)
                for r in range(10):
                    assert unpack_atxq_row_adapair_aligned(ap, asc, 10, 2, r, tidx) == raw[r * rb : (r + 1) * rb]
    print("[PASS] VXQ v2.1 & ATXQ v2 all 13 tiers, Warp-Chained rings, SOA & aligned Layer-2 swizzles verified!")

    # 3. Verify BXQ-FP4 H-MultiScale, 2-Term W4A4, BXQ-FP6 E2M3, & SP swizzlers:
    w64 = W[0, :64]
    b4 = encode_bxq_nvfp4_block(w64, scale2=0.5)
    r4 = decode_bxq_nvfp4_block(b4, scale2=0.5)
    sq4 = 10.0 * math.log10(float(np.sum(w64 ** 2)) / (float(np.sum((w64 - r4) ** 2)) + 1e-30))
    assert sq4 > 19.0, f"BXQ-FP4 low SQNR={sq4:.2f}"
    t1, t2 = quant_bxq_nvfp4_twoterm(w64, scale2=0.5)
    r4_2 = decode_bxq_nvfp4_block(t1, 0.5) + decode_bxq_nvfp4_block(t2, 0.5)
    sq4_2 = 10.0 * math.log10(float(np.sum(w64 ** 2)) / (float(np.sum((w64 - r4_2) ** 2)) + 1e-30))
    assert sq4_2 > 38.0, f"BXQ 2-Term low SQNR={sq4_2:.2f}"

    b6 = encode_bxq_mxfp6_block(W[0, :32])
    r6 = decode_bxq_mxfp6_block(b6)
    sq6 = 10.0 * math.log10(float(np.sum(W[0, :32] ** 2)) / (float(np.sum((W[0, :32] - r6) ** 2)) + 1e-30))
    assert sq6 > 28.0, f"BXQ-FP6 low SQNR={sq6:.2f}"

    raw_fp4 = rng.integers(0, 256, size=10 * 4 * 36, dtype=np.uint8).tobytes()
    sw_fp4 = pack_bxq_nvfp4_sp(raw_fp4, 10, 4)
    for r in range(10):
        assert unpack_bxq_nvfp4_row_sp(sw_fp4, 10, 4, r) == raw_fp4[r * 144 : (r + 1) * 144]

    b4_m = encode_bxq_mxfp4_block(W[0, :32])
    r4_m = decode_bxq_mxfp4_block(b4_m)
    sqm4 = 10.0 * math.log10(float(np.sum(W[0, :32] ** 2)) / (float(np.sum((W[0, :32] - r4_m) ** 2)) + 1e-30))
    assert sqm4 > 15.0, f"BXQ-MXFP4 low SQNR={sqm4:.2f}"
    raw_m4 = rng.integers(0, 256, size=10 * 8 * 17, dtype=np.uint8).tobytes()
    sw_m4 = pack_bxq_mxfp4_sp(raw_m4, 10, 8)
    for r in range(10):
        assert unpack_bxq_mxfp4_row_sp(sw_m4, 10, 8, r) == raw_m4[r * 136 : (r + 1) * 136]

    raw_fp6 = rng.integers(0, 256, size=10 * 8 * 25, dtype=np.uint8).tobytes()
    sw_fp6 = pack_bxq_mxfp6_sp(raw_fp6, 10, 8)
    for r in range(10):
        assert unpack_bxq_mxfp6_row_sp(sw_fp6, 10, 8, r) == raw_fp6[r * 200 : (r + 1) * 200]
    print(f"[PASS] BXQ-MXFP4 ({sqm4:.2f} dB), BXQ-FP4 ({sq4:.2f} dB, 2-Term {sq4_2:.2f} dB) & BXQ-FP6-E2M3 ({sq6:.2f} dB) + SP swizzles verified!")

    # 4. Verify XQ-KV head_dim=256 & head_dim=128 unbiased inner-product accuracy:
    rng_kv = np.random.default_rng(20260412)
    k_vec = rng_kv.standard_normal(256).astype(np.float32)
    q_vec = rng_kv.standard_normal(256).astype(np.float32)
    kc, ks, kqjl = encode_xq_kv_key256(k_vec)
    approx = dot_xq_kv_key256(q_vec, kc, ks, kqjl)
    exact = float(np.dot(q_vec, k_vec))
    assert abs(approx - exact) < 2.0, f"XQ-KV 256 dot mismatch: approx={approx} exact={exact}"
    k128 = rng_kv.standard_normal(128).astype(np.float32)
    q128 = rng_kv.standard_normal(128).astype(np.float32)
    kc128, ks128, kqjl128 = encode_xq_kv_key128_nvfp4_qjl(k128)
    a128 = dot_xq_kv_key128_nvfp4_qjl(q128, kc128, ks128, kqjl128)
    k4c, k4m = encode_xq_kv_key128_k4_rot(k128)
    a128_k4 = dot_xq_kv_key128_k4_rot(q128, k4c, k4m)
    e128 = float(np.dot(q128, k128))
    assert abs(a128 - e128) < 2.0 and abs(a128_k4 - e128) < 1.0
    print(f"[PASS] XQ-KV 256d ({exact:.3f}/{approx:.3f}) & 128d (QJL {e128:.3f}/{a128:.3f}, K4 {a128_k4:.3f}) verified!")

    # 4b. Verify XQ-KV v2 Online Mean-Centered Codecs (K4-Rot, TQ2/TQ3+QJL, V3/V4):
    mu_k = (rng_kv.standard_normal(128) * 4.0).astype(np.float32)
    k_dc = (mu_k + rng_kv.standard_normal(128) * 0.3).astype(np.float32)
    q_dc = rng_kv.standard_normal(128).astype(np.float32)
    ex_dc = float(np.dot(q_dc, k_dc))
    c_k4, m_k4 = encode_xq_kv_key128_k4_rot_centered(k_dc, mu_k)
    d_k4 = dot_xq_kv_key128_k4_rot_centered(q_dc, mu_k, c_k4, m_k4)
    c_t3, q_t3 = encode_xq_kv_key128_tq_qjl_centered(k_dc, mu_k, k_bits=3)
    d_t3 = dot_xq_kv_key128_tq_qjl_centered(q_dc, mu_k, 3, c_t3, q_t3)
    assert abs(d_k4 - ex_dc) < 0.6 and abs(d_t3 - ex_dc) < 1.2
    mu_v = (rng_kv.standard_normal(128) * 3.0).astype(np.float32)
    v_dc = (mu_v + rng_kv.standard_normal(128) * 0.4).astype(np.float32)
    cv3, uv3 = encode_xq_kv_val128_centered(v_dc, mu_v, v_bits=3)
    dv3 = decode_xq_kv_val128_centered(cv3, uv3, mu_v, v_bits=3)
    sq_v3 = 10.0 * math.log10(float(np.sum(v_dc ** 2)) / (float(np.sum((v_dc - dv3) ** 2)) + 1e-30))
    assert sq_v3 > 25.0, f"XQ-KV v2 V3-Centered low SQNR={sq_v3:.2f}"
    print(f"[PASS] XQ-KV v2 Mean-Centered (K4 {d_k4:.3f}/{ex_dc:.3f}, TQ3+QJL {d_t3:.3f}, V3c {sq_v3:.2f} dB) verified!")

    # 5. Verify TXQ v1 (IDs 112..117, kS=3..8) exact circular LSB-first ring packing & IH4 [-30..+30] range:
    for gid, kS, name, _ in TXQ_TIERS:
        syms = rng.integers(0, 1 << kS, size=128, dtype=np.uint8)
        words = pack_txq_tile_symbols(syms, kS)
        assert words.shape == (4 * kS,)
        dec = decode_txq_tile_s8(words, kS)
        assert dec.shape == (256,) and int(dec.min()) >= -30 and int(dec.max()) <= 30
    print("[PASS] TXQ v1 (IDs 112..117, kS=3..8) circular LSB-first ring pack/decode verified!")

    # 6. Regression: RowF32 zero block inside non-zero row must NOT decode to -21*scale, and unaligned shapes raise ValueError
    W_zrow = np.concatenate([np.zeros((1, 128), dtype=np.float32), np.ones((1, 128), dtype=np.float32)], axis=1)
    for fam in ("VXQ", "ATXQ"):
        zb, zrs = encode_trellis_matrix(W_zrow, 12, family=fam, scale_mode=SCALE_ROW_F32, rot_in=128, beam=32)
        zrec = decode_trellis_matrix(zb, 1, 256, 12, family=fam, scale_mode=SCALE_ROW_F32, row_scales=zrs, rot_in=128)
        max_z = float(np.max(np.abs(zrec[0, :128])))
        if not (max_z < 0.25):
            raise AssertionError(f"{fam} RowF32 zero-block decoded max abs={max_z} (expected < 0.25)")
    for bad_call in (
        lambda: decode_trellis_matrix(bytes(66), 1, 192, 12),
        lambda: decode_txq_matrix_f32(np.zeros(128, dtype=np.uint32), np.ones(17, dtype=np.float32), 17, 128, 4),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError on unaligned/truncated matrix decoder input")
        except ValueError:
            pass
    print("[PASS] RowF32 zero-block regression & explicit ValueError shape/size guards verified!")
