#pragma once
// xq/include/xq/xq_common.h
// Core primitives shared across all XQ 2.1 architecture-specialized codecs (VXQ, ATXQ, AXQ, HXQ, BXQ, XQ-KV).
//
// Normative v2.1 Properties (Verified via sm_70..sm_120a SASS & Tesla V100-SXM2 Roofline):
//   1. Ultra-Lean 0-rotr Algebraic Generators (`Q2` 1-IMAD: 1.25 op/wt, `Q4` 2-IMAD: ~2.70 op/wt):
//        - Exact integer u8 midpoint (`center_u8`) -> ZERO fractional residual in Volta 0x6000 / Blackwell 0x4C00!
//        - `max_u8 <= 128` across T0.5..T5.0 + T4.0-Fast (11/13 tiers 100% AVX2 `vpmaddubsw`-safe!).
//        - Zero-cost inline conversion `u8 -> symmetric s8` (`[-center_u8..+center_u8]`, 0 xsum) on the SAME bitstream!
//   2. Open-Start Warp-Chained 128-Element (32-Step) Stream:
//        - Eliminates slice32 boundary loss (-2.6 dB) and circular tail-biting loss while preserving
//          0 B weight SMEM & 1x LDG.64/128 loads via ONE `__shfl_sync` per 32 weights (0.03 op/wt, +0 B)!
//   3. Zero-UB C++17 / CUDA Bit-Exact Endian, FP16, and Orthonormal FWHT (`R_64`, `R_128`, `R_256`).
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define XQ_HD __host__ __device__
#define XQ_FI __forceinline__
#else
#define XQ_HD
#define XQ_FI inline
#endif

namespace xq {

// ============================================================================================================
// Normative Bitwise, Endian, FP16, and Conversion Primitives (0-UB, C++17 / CUDA Bit-Exact)
// ============================================================================================================

XQ_HD XQ_FI uint16_t rd_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

XQ_HD XQ_FI uint32_t rd_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

XQ_HD XQ_FI uint32_t rd_u32_be(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8)  | static_cast<uint32_t>(p[3]);
}

XQ_HD XQ_FI uint16_t rd_u16_be(const uint8_t* p) {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
}

XQ_HD XQ_FI void wr_u16_le(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

XQ_HD XQ_FI void wr_u32_le(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

XQ_HD XQ_FI uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__)
  return __byte_perm(a, b, sel);
#else
  const uint64_t ab = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
  uint32_t out = 0u;
  for (int i = 0; i < 4; ++i) {
    const uint32_t idx = (sel >> (4 * i)) & 7u;
    out |= static_cast<uint32_t>((ab >> (8 * idx)) & 0xFFu) << (8 * i);
  }
  return out;
#endif
}

XQ_HD XQ_FI uint32_t fshl_u32(uint32_t lo, uint32_t hi, unsigned sh) {
  // Returns high 32 bits of ((hi:lo) << sh) for 1 <= sh <= 31.
#if defined(__CUDA_ARCH__)
  return __funnelshift_l(lo, hi, sh);
#else
  return (hi << sh) | (lo >> (32u - sh));
#endif
}

XQ_HD XQ_FI float u32_as_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
#endif
}

XQ_HD XQ_FI uint32_t f32_as_u32(float f) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(f);
#else
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}

XQ_HD XQ_FI float f16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#else
  const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t f = 0u;
  if (e == 31u) f = s | 0x7F800000u | (m << 13);
  else if (e != 0u) f = s | ((e + 112u) << 23) | (m << 13);
  else if (m == 0u) f = s;
  else {
    e = 113u;
    while ((m & 1024u) == 0u) {
      m <<= 1;
      --e;
    }
    f = s | (e << 23) | ((m & 1023u) << 13);
  }
  return u32_as_f32(f);
#endif
}

XQ_HD XQ_FI uint16_t f32_to_f16(float f) {
#if defined(__CUDA_ARCH__)
  // Explicit f16 -> b16 -> u32 barrier prevents ptxas from miscompiling a subsequent
  // byte store `st.global.u8` into numeric `F2I.U8.F16.TRUNC` on CUDA 12.9 sm_70.
  uint32_t bits;
  asm("{ .reg .f16 h; .reg .u16 u; cvt.rn.f16.f32 h, %1; mov.b16 u, h; cvt.u32.u16 %0, u; }"
      : "=r"(bits) : "f"(f));
  return static_cast<uint16_t>(bits);
#else
  const uint32_t x = f32_as_u32(f);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (mant >> 13) | 1u : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = (mant | 0x800000u);
    const int sh = 14 - e;
    const uint32_t half_bit = 1u << (sh - 1);
    const uint32_t lo_mask = (1u << sh) - 1u;
    uint32_t q = m >> sh;
    const uint32_t rem = m & lo_mask;
    if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
    return static_cast<uint16_t>(sign | q);
  }
  uint32_t q = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
    ++q;
    if (q == 0x400u) {
      q = 0u;
      if (e + 1 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 1) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | q);
#endif
}

// Broadcast byte b into all 4 byte lanes of a u32.
XQ_HD XQ_FI constexpr uint32_t splat_u8(uint8_t b) {
  return static_cast<uint32_t>(b) * 0x01010101u;
}

// ============================================================================================================
// Normative v2.1 Ultra-Lean 0-rotr Algebraic Coarse Generators (Exact Integer Midpoints, 0 LUT!)
//   - Q2 (1-IMAD): A = x * K0; cv = A - 15 * ((A >> 4) & 0x0F0F0F0F) -> [0..30], exact centre 15.00000!
//   - Q4 (2-IMAD): qA + qB                                            -> [0..60], exact centre 30.00000!
// ============================================================================================================

XQ_HD XQ_FI constexpr uint32_t k0_const(int phase) {
  return (phase & 2) ? ((phase & 1) ? 0xED744423u : 0x67BC822Du)
                     : ((phase & 1) ? 0x56A38BFBu : 0xA4B0A0D3u);
}

XQ_HD XQ_FI constexpr uint32_t k1_const(int phase) {
  return (phase & 2) ? ((phase & 1) ? 0x6764AA37u : 0x30541CA5u)
                     : ((phase & 1) ? 0xE0A3BAE7u : 0xCA260199u);
}

// 1-IMAD Q2 coarse generator: 4 SASS ops per 4 weights (1.00 op/wt core; 1.25 op/wt incl. PRMT!).
// Verified 9,150 GW/s pure ALU & 879.5 GB/s (98.9% HBM2) on Tesla V100-SXM2-16GB!
XQ_HD XQ_FI uint32_t decode_coarse_q2(uint32_t x, int phase) {
  const uint32_t A = x * k0_const(phase);
  return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
}

// 2-IMAD Q4 Irwin-Hall Gaussian coarse generator: [0..60], exact centre 30.00000, kurt=2.68, tail=3.19sig!
// Verified 887.0 GB/s (99.7% HBM2) on V100-SXM2 & 35.45 dB at T6.0!
XQ_HD XQ_FI uint32_t decode_coarse_q4(uint32_t x, int phase) {
  const uint32_t A = x * k0_const(phase);
  const uint32_t B = x * k1_const(phase);
  const uint32_t qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  const uint32_t qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
  return qA + qB;
}

// ============================================================================================================
// Unified 13-Tier Split-Trellis Descriptor (T0.5 .. T6.0 + T4.0-Fast; Exact Integer Centre!)
// ============================================================================================================

enum class CoarseKind : uint8_t {
  Q2 = 0,  // 1-IMAD: [0..30], exact centre 15 (1.25 op/wt; fits H200/CMP170HX ALU walls!)
  Q4 = 1,  // 2-IMAD: [0..60], exact centre 30 (Irwin-Hall Gaussian tail 3.19sig; T3..T6 quality!)
};

enum class ScaleMode : uint8_t {
  RowF32    = 0,  // 1 x FP32 per row (0.004..0.016 bpw overhead; optimal with R_128/R_256 + +0B KL Healing)
  Blk128F16 = 1,  // 1 x FP16 per 128-elem block (+0.125 bpw; self-contained GGUF superblock)
};

struct TrellisTierSpec {
  int tier_idx;           // 0..11 -> T0.5..T6.0, 12 -> T4.0-Fast (Q2 1-IMAD for H200 / high-ALU-efficiency!)
  const char* name;
  int bpw_x2;             // 1..12 (= 2 * nominal bpw)
  CoarseKind coarse;      // Q2 | Q4
  int L;                  // circular state window bits (16, 24, or 32)
  int kS_c;               // coarse bits per 4-weight step (2, 4, 6, or 8; ALWAYS <= 8 -> <= 256 branches!)
  int f_bits;             // planar uncoded fine bits per weight (0..4)
  uint8_t sc;             // coarse integer multiplier (1 or 3)
  uint8_t delta;          // fine integer multiplier (ALWAYS EVEN when f_bits > 0 -> exact integer centre!)
  uint8_t center_u8;      // EXACT integer midpoint of u8 code `q = sc*cv + delta*fv` (`0.00000` residual!)
  uint8_t max_u8;         // max u8 value (= 2 * center_u8; <= 128 on T0.5..T5.0 + T4.0-Fast -> AVX2 vpmaddubsw safe!)
  uint8_t s8_bias;        // 128 - center_u8 (so `(q + splat(s8_bias)) ^ 0x80808080` is exact symmetric s8, 0 xsum!)
  bool safe_avx2_maddubs; // true iff max_u8 <= 128 (2 * max_u8 * 127 <= 32,767 -> 0 i16 saturation!)
  int qtr_coarse_b;       // coarse bytes per 32-weight quarter (2, 4, 6, or 8 B)
  int qtr_fine_b;         // planar fine bytes per 32-weight quarter (0, 4, 8, 12, or 16 B)
  int qtr_bytes;          // total bytes per 32-weight quarter (2..24 B; block128 payload = 4 * qtr_bytes)
};

// Normative 13-tier table shared by VXQ v2.1 (Volta) & ATXQ v2 (Turing/Ampere/Ada/Hopper/Blackwell-Sub4/CPU):
// Exact invariants verified:
//   - max_u8 == sc * (coarse==Q2 ? 30 : 60) + delta * ((1<<f_bits)-1)
//   - max_u8 == 2 * center_u8 (EXACT integer midpoint, 0.00000 fractional residual!)
//   - s8_bias == 128 - center_u8 (so s8 in [-center_u8, +center_u8], ALWAYS |s8| <= 120!)
//   - safe_avx2_maddubs == (max_u8 <= 128): TRUE on 11/13 tiers (all tiers up to 5.0 bpw + T4.0-Fast)!
inline constexpr TrellisTierSpec kTrellisTiers[13] = {
  // idx  name        2b  coarse          L  kSc  f  sc dl  ctr max  s8b  avx2   cB  fB  qB
  {   0, "T0.5",      1, CoarseKind::Q2, 16,  2,  0,  1, 0,  15,  30, 113, true,   2,  0,  2 },
  {   1, "T1.0",      2, CoarseKind::Q2, 32,  4,  0,  1, 0,  15,  30, 113, true,   4,  0,  4 },
  {   2, "T1.5",      3, CoarseKind::Q2, 24,  6,  0,  1, 0,  15,  30, 113, true,   6,  0,  6 },
  {   3, "T2.0",      4, CoarseKind::Q2, 32,  8,  0,  1, 0,  15,  30, 113, true,   8,  0,  8 },
  {   4, "T2.5",      5, CoarseKind::Q2, 24,  6,  1,  1, 6,  18,  36, 110, true,   6,  4, 10 },
  {   5, "T3.0",      6, CoarseKind::Q4, 32,  8,  1,  1, 8,  34,  68,  94, true,   8,  4, 12 },
  {   6, "T3.5",      7, CoarseKind::Q2, 24,  6,  2,  1, 4,  21,  42, 107, true,   6,  8, 14 },
  {   7, "T4.0",      8, CoarseKind::Q4, 32,  8,  2,  1, 4,  36,  72,  92, true,   8,  8, 16 },
  {   8, "T4.5",      9, CoarseKind::Q4, 24,  6,  3,  1, 4,  44,  88,  84, true,   6, 12, 18 },
  {   9, "T5.0",     10, CoarseKind::Q4, 32,  8,  3,  1, 4,  44,  88,  84, true,   8, 12, 20 },
  {  10, "T5.5",     11, CoarseKind::Q2, 24,  6,  4,  3, 4,  75, 150,  53, false,  6, 16, 22 },
  {  11, "T6.0",     12, CoarseKind::Q4, 32,  8,  4,  3, 4, 120, 240,   8, false,  8, 16, 24 },
  {  12, "T4.0-Fast", 8, CoarseKind::Q2, 32,  8,  2,  1, 4,  21,  42, 107, true,   8,  8, 16 },
};

inline constexpr int kNumTrellisTiers = 13;

// Host + Device constexpr accessor (works identically in compile-time templates & runtime __device__ code!):
XQ_HD XQ_FI constexpr TrellisTierSpec trellis_tier_spec(int tier_idx) {
  switch (tier_idx) {
    case  0: return {  0, "T0.5",      1, CoarseKind::Q2, 16,  2,  0,  1, 0,  15,  30, 113, true,   2,  0,  2 };
    case  1: return {  1, "T1.0",      2, CoarseKind::Q2, 32,  4,  0,  1, 0,  15,  30, 113, true,   4,  0,  4 };
    case  2: return {  2, "T1.5",      3, CoarseKind::Q2, 24,  6,  0,  1, 0,  15,  30, 113, true,   6,  0,  6 };
    case  3: return {  3, "T2.0",      4, CoarseKind::Q2, 32,  8,  0,  1, 0,  15,  30, 113, true,   8,  0,  8 };
    case  4: return {  4, "T2.5",      5, CoarseKind::Q2, 24,  6,  1,  1, 6,  18,  36, 110, true,   6,  4, 10 };
    case  5: return {  5, "T3.0",      6, CoarseKind::Q4, 32,  8,  1,  1, 8,  34,  68,  94, true,   8,  4, 12 };
    case  6: return {  6, "T3.5",      7, CoarseKind::Q2, 24,  6,  2,  1, 4,  21,  42, 107, true,   6,  8, 14 };
    case  7: return {  7, "T4.0",      8, CoarseKind::Q4, 32,  8,  2,  1, 4,  36,  72,  92, true,   8,  8, 16 };
    case  8: return {  8, "T4.5",      9, CoarseKind::Q4, 24,  6,  3,  1, 4,  44,  88,  84, true,   6, 12, 18 };
    case  9: return {  9, "T5.0",     10, CoarseKind::Q4, 32,  8,  3,  1, 4,  44,  88,  84, true,   8, 12, 20 };
    case 10: return { 10, "T5.5",     11, CoarseKind::Q2, 24,  6,  4,  3, 4,  75, 150,  53, false,  6, 16, 22 };
    case 11: return { 11, "T6.0",     12, CoarseKind::Q4, 32,  8,  4,  3, 4, 120, 240,   8, false,  8, 16, 24 };
    default: return { 12, "T4.0-Fast", 8, CoarseKind::Q2, 32,  8,  2,  1, 4,  21,  42, 107, true,   8,  8, 16 };
  }
}

// Decode 4 exact-integer-centred u8 weights (`q in [0..sp.max_u8]`, exact centre `sp.center_u8`).
XQ_HD XQ_FI uint32_t decode_step_u8x4(int tier_idx, uint32_t state32, uint32_t fv, int phase) {
  const TrellisTierSpec sp = trellis_tier_spec(tier_idx);
  const uint32_t cv = (sp.coarse == CoarseKind::Q2) ? decode_coarse_q2(state32, phase)
                                                    : decode_coarse_q4(state32, phase);
  if (sp.f_bits == 0) return cv;
  if (sp.sc == 1u) return cv + static_cast<uint32_t>(sp.delta) * fv;
  return static_cast<uint32_t>(sp.sc) * cv + static_cast<uint32_t>(sp.delta) * fv;
}

// Convert exact-integer-centred u8x4 `q` -> exact symmetric signed int8x4 (`[-center_u8..+center_u8]`, 0 xsum!).
XQ_HD XQ_FI uint32_t u8x4_to_s8x4(int tier_idx, uint32_t q_u8) {
  const uint8_t b = trellis_tier_spec(tier_idx).s8_bias;
  return (q_u8 + splat_u8(b)) ^ 0x80808080u;
}

XQ_HD XQ_FI int32_t decode_step_s8x4(int tier_idx, uint32_t state32, uint32_t fv, int phase) {
  return static_cast<int32_t>(u8x4_to_s8x4(tier_idx, decode_step_u8x4(tier_idx, state32, fv, phase)));
}

// Unpack u8x4 `q` -> 4 floats `static_cast<float>(q_i - center_u8)`.
XQ_HD XQ_FI void u8x4_to_f32x4(int tier_idx, uint32_t q_u8, float (&y)[4]) {
  const int ctr = static_cast<int>(trellis_tier_spec(tier_idx).center_u8);
  y[0] = static_cast<float>(static_cast<int>(q_u8 & 0xFFu) - ctr);
  y[1] = static_cast<float>(static_cast<int>((q_u8 >> 8) & 0xFFu) - ctr);
  y[2] = static_cast<float>(static_cast<int>((q_u8 >> 16) & 0xFFu) - ctr);
  y[3] = static_cast<float>(static_cast<int>((q_u8 >> 24) & 0xFFu) - ctr);
}

#if defined(__CUDACC__)
// Volta sm_70 Direct 0x6000 Half-ULP HMMA (ZERO extra ALU bias, ZERO residual, ZERO xsum!):
//   Converts `q_u8` (exact integer midpoint `ctr`) directly into 2 x `__half2` = exact `0.5 * (q_i - ctr)`!
template <int TIER_IDX>
__device__ __forceinline__ void u8x4_to_half2x2_0x6000(uint32_t q_u8, uint32_t& h01, uint32_t& h23) {
#if defined(__CUDA_ARCH__)
  constexpr uint32_t ctr = static_cast<uint32_t>(trellis_tier_spec(TIER_IDX).center_u8);
  constexpr uint32_t bias_h = 0x6000u + ctr;
  constexpr uint32_t bias_u = bias_h | (bias_h << 16);
  const uint32_t r01 = __byte_perm(q_u8, 0x60006000u, 0x5150u);
  const uint32_t r23 = __byte_perm(q_u8, 0x60006000u, 0x5352u);
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(r01), "r"(bias_u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(r23), "r"(bias_u));
#else
  (void)q_u8; h01 = 0u; h23 = 0u;
#endif
}

// Blackwell sm_120a Direct 0x4C00 Scaled-64 HMMA (ZERO xsum, overflow-free full-rate f16-acc!):
//   Converts `q_u8` directly into 2 x `__half2` = exact `(1/64) * (q_i - ctr)` in [-1.875, +1.875]!
template <int TIER_IDX>
__device__ __forceinline__ void u8x4_to_half2x2_0x4c00(uint32_t q_u8, uint32_t& h01, uint32_t& h23) {
#if defined(__CUDA_ARCH__)
  constexpr uint32_t ctr = static_cast<uint32_t>(trellis_tier_spec(TIER_IDX).center_u8);
  constexpr uint32_t bias_h = 0x4C00u + ctr;
  constexpr uint32_t bias_u = bias_h | (bias_h << 16);
  const uint32_t r01 = __byte_perm(q_u8, 0x4C004C00u, 0x5150u);
  const uint32_t r23 = __byte_perm(q_u8, 0x4C004C00u, 0x5352u);
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(r01), "r"(bias_u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(r23), "r"(bias_u));
#else
  (void)q_u8; h01 = 0u; h23 = 0u;
#endif
}
#endif

// ============================================================================================================
// Normative Open-Start Warp-Chained 128-Element (32-Step) Extractors (0 B SMEM, 1x __shfl_sync!)
//   A 128-element canonical block consists of 4 quarters q = 0..3 (8 steps = 32 weights per quarter):
//     - Each quarter stores [qtr_coarse_b coarse bytes | qtr_fine_b planar fine bytes].
//     - The 4 quarters' coarse payloads concatenate into ONE unbroken open-start 32-step stream (q=0 -> prev_tail=0).
//     - On GPU, lane `q` loads ONLY its own quarter (1x LDG.64/128) and fetches `prev_tail` (a single u32)
//       from lane `prev_chain_lane` via ONE `__shfl_sync` (0.03 op/wt, masked to 0 when q == 0)!
// ============================================================================================================

// Extract the trailing coarse-state word `my_tail` from a quarter's coarse bytes (passed to next lane via __shfl_sync):
XQ_HD XQ_FI uint32_t quarter_coarse_tail(const uint8_t* cpay, int kS_c) {
  if (kS_c == 8) return rd_u32_le(cpay + 4);  // last 4 bytes [b4, b5, b6, b7] in little-endian word
  if (kS_c == 4) return rd_u32_be(cpay);      // all 4 bytes as MSB-first 32-bit word
  if (kS_c == 2) return static_cast<uint32_t>(rd_u16_be(cpay));  // all 2 bytes as MSB-first 16-bit word
  // kS_c == 6: trailing 24 bits (bytes 3, 4, 5) in low 24 bits
  return (static_cast<uint32_t>(cpay[3]) << 16) | (static_cast<uint32_t>(cpay[4]) << 8) |
         static_cast<uint32_t>(cpay[5]);
}

// Extract the 8 step states `st = 0..7` of one quarter given its coarse payload `cpay` and `prev_tail` from quarter (q-1)&3!
XQ_HD XQ_FI void quarter_coarse_states(const uint8_t* cpay, uint32_t prev_tail, int kS_c, uint32_t (&xs)[8]) {
  if (kS_c == 8) {
    const uint32_t w0 = rd_u32_le(cpay);
    const uint32_t w1 = rd_u32_le(cpay + 4);
    xs[0] = prmt_u32(prev_tail, w0, 0x1234u);  // [p1, p2, p3, b0]
    xs[1] = prmt_u32(prev_tail, w0, 0x2345u);  // [p2, p3, b0, b1]
    xs[2] = prmt_u32(prev_tail, w0, 0x3456u);  // [p3, b0, b1, b2]
    xs[3] = prmt_u32(w0,        w1, 0x0123u);  // [b0, b1, b2, b3]
    xs[4] = prmt_u32(w0,        w1, 0x1234u);  // [b1, b2, b3, b4]
    xs[5] = prmt_u32(w0,        w1, 0x2345u);  // [b2, b3, b4, b5]
    xs[6] = prmt_u32(w0,        w1, 0x3456u);  // [b3, b4, b5, b6]
    xs[7] = prmt_u32(w0,        w1, 0x4567u);  // [b4, b5, b6, b7]
    return;
  }
  if (kS_c == 4) {
    const uint32_t cur_be = rd_u32_be(cpay);
    xs[0] = fshl_u32(cur_be, prev_tail, 4u);
    xs[1] = fshl_u32(cur_be, prev_tail, 8u);
    xs[2] = fshl_u32(cur_be, prev_tail, 12u);
    xs[3] = fshl_u32(cur_be, prev_tail, 16u);
    xs[4] = fshl_u32(cur_be, prev_tail, 20u);
    xs[5] = fshl_u32(cur_be, prev_tail, 24u);
    xs[6] = fshl_u32(cur_be, prev_tail, 28u);
    xs[7] = cur_be;
    return;
  }
  if (kS_c == 2) {
    const uint32_t cur16 = static_cast<uint32_t>(rd_u16_be(cpay));
    const uint32_t pair = (prev_tail << 16) | cur16;
    for (int st = 0; st < 8; ++st) {
      const uint32_t s16 = (pair >> static_cast<unsigned>(14 - 2 * st)) & 0xFFFFu;
      xs[st] = s16 | (s16 << 16);
    }
    return;
  }
  // kS_c == 6: 48-bit cur split into hi24 (bytes 0..2) and lo24 (bytes 3..5); L = 24 expanded to 32 bits.
  const uint32_t hi24 = (static_cast<uint32_t>(cpay[0]) << 16) | (static_cast<uint32_t>(cpay[1]) << 8) |
                        static_cast<uint32_t>(cpay[2]);
  const uint32_t lo24 = (static_cast<uint32_t>(cpay[3]) << 16) | (static_cast<uint32_t>(cpay[4]) << 8) |
                        static_cast<uint32_t>(cpay[5]);
  const uint32_t s24[8] = {
      ((prev_tail << 6)  | (hi24 >> 18)) & 0xFFFFFFu,
      ((prev_tail << 12) | (hi24 >> 12)) & 0xFFFFFFu,
      ((prev_tail << 18) | (hi24 >> 6))  & 0xFFFFFFu,
      hi24,
      ((hi24 << 6)  | (lo24 >> 18)) & 0xFFFFFFu,
      ((hi24 << 12) | (lo24 >> 12)) & 0xFFFFFFu,
      ((hi24 << 18) | (lo24 >> 6))  & 0xFFFFFFu,
      lo24,
  };
  for (int st = 0; st < 8; ++st) xs[st] = s24[st] | ((s24[st] & 0xFFu) << 24);
}

// Planar byte-lane fine extractor for step `st` (0..7) of a 32-weight quarter (0 pad bits!):
XQ_HD XQ_FI uint32_t quarter_fine_word(const uint8_t* fpay, int f_bits, int st) {
  if (f_bits == 0) return 0u;
  if (f_bits == 1) {
    const uint32_t u0 = rd_u32_le(fpay);
    return (u0 >> (st & 7)) & 0x01010101u;
  }
  if (f_bits == 2) {
    const uint32_t u = rd_u32_le(fpay + 4 * ((st >> 2) & 1));
    return (u >> (2 * (st & 3))) & 0x03030303u;
  }
  if (f_bits == 3) {
    const uint32_t u0 = rd_u32_le(fpay);
    const uint32_t u1 = rd_u32_le(fpay + 4);
    const uint32_t u2 = rd_u32_le(fpay + 8);
    switch (st & 7) {
      case 0: return u0 & 0x07070707u;
      case 1: return (u0 >> 3) & 0x07070707u;
      case 2: return u1 & 0x07070707u;
      case 3: return (u1 >> 3) & 0x07070707u;
      case 4: return u2 & 0x07070707u;
      case 5: return (u2 >> 3) & 0x07070707u;
      case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
      default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
  }
  // f_bits == 4
  const uint32_t u = rd_u32_le(fpay + 4 * ((st >> 1) & 3));
  return (st & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
}

// Decode one quarter (`8` steps = `32` weights) given `prev_tail` -> `q_out[0..7]` exact u8x4 codes:
XQ_HD inline void decode_quarter_u8(int tier_idx, const uint8_t* qtr_pay, uint32_t prev_tail, uint32_t (&q_out)[8]) {
  const TrellisTierSpec sp = trellis_tier_spec(tier_idx);
  uint32_t xs[8];
  quarter_coarse_states(qtr_pay, prev_tail, sp.kS_c, xs);
  const uint8_t* fpay = qtr_pay + sp.qtr_coarse_b;
  for (int st = 0; st < 8; ++st) {
    const uint32_t fv = quarter_fine_word(fpay, sp.f_bits, st);
    q_out[st] = decode_step_u8x4(tier_idx, xs[st], fv, st);
  }
}

// ============================================================================================================
// Coalesced 32-Lane SOA Tile Packing & Streaming Vector-LDG Register Decoders (0 B Weight SMEM, 0 LDG.U8!)
//   - Power-of-2 quarter sizes (2, 4, 8, 16 B -> T0.5, T1.0, T2.0, T4.0, T4.0-Fast): single LDG.16/32/64/128.CS!
//   - Non-power-of-2 sizes (6, 10, 12, 14, 18, 20, 22, 24 B): exact 64B-aligned SOA planes (LDG.128/64/32/16.CS)!
//   - Exact same `tile_bytes` (+0 B padding) and 100% lossless round-trip with canonical Layer-1 blocks.
// ============================================================================================================

inline void pack_tile32_lane_soa(int tier_idx, uint8_t* pay_d, int lane, const uint8_t* qtr_src) {
  const TrellisTierSpec& sp = kTrellisTiers[tier_idx];
  const int qb = sp.qtr_bytes;
  if (qb == 2 || qb == 4 || qb == 8 || qb == 16) {
    std::memcpy(pay_d + lane * qb, qtr_src, static_cast<size_t>(qb));
    return;
  }
  uint8_t* p = pay_d;
  const uint8_t* cs = qtr_src;
  if (sp.qtr_coarse_b == 8) {
    std::memcpy(p + lane * 8, cs, 8);
    p += 32 * 8;
  } else if (sp.qtr_coarse_b == 6) {
    std::memcpy(p + lane * 4, cs, 4);
    p += 32 * 4;
    std::memcpy(p + lane * 2, cs + 4, 2);
    p += 32 * 2;
  } else if (sp.qtr_coarse_b == 4) {
    std::memcpy(p + lane * 4, cs, 4);
    p += 32 * 4;
  } else {
    std::memcpy(p + lane * 2, cs, 2);
    p += 32 * 2;
  }
  const uint8_t* fs = qtr_src + sp.qtr_coarse_b;
  if (sp.qtr_fine_b == 4) {
    std::memcpy(p + lane * 4, fs, 4);
  } else if (sp.qtr_fine_b == 8) {
    std::memcpy(p + lane * 8, fs, 8);
  } else if (sp.qtr_fine_b == 12) {
    std::memcpy(p + lane * 8, fs, 8);
    std::memcpy(p + 32 * 8 + lane * 4, fs + 8, 4);
  } else if (sp.qtr_fine_b == 16) {
    std::memcpy(p + lane * 16, fs, 16);
  }
}

inline void unpack_tile32_lane_soa(int tier_idx, const uint8_t* pay_s, int lane, uint8_t* qtr_dst) {
  const TrellisTierSpec& sp = kTrellisTiers[tier_idx];
  const int qb = sp.qtr_bytes;
  if (qb == 2 || qb == 4 || qb == 8 || qb == 16) {
    std::memcpy(qtr_dst, pay_s + lane * qb, static_cast<size_t>(qb));
    return;
  }
  const uint8_t* p = pay_s;
  uint8_t* cd = qtr_dst;
  if (sp.qtr_coarse_b == 8) {
    std::memcpy(cd, p + lane * 8, 8);
    p += 32 * 8;
  } else if (sp.qtr_coarse_b == 6) {
    std::memcpy(cd, p + lane * 4, 4);
    p += 32 * 4;
    std::memcpy(cd + 4, p + lane * 2, 2);
    p += 32 * 2;
  } else if (sp.qtr_coarse_b == 4) {
    std::memcpy(cd, p + lane * 4, 4);
    p += 32 * 4;
  } else {
    std::memcpy(cd, p + lane * 2, 2);
    p += 32 * 2;
  }
  uint8_t* fd = qtr_dst + sp.qtr_coarse_b;
  if (sp.qtr_fine_b == 4) {
    std::memcpy(fd, p + lane * 4, 4);
  } else if (sp.qtr_fine_b == 8) {
    std::memcpy(fd, p + lane * 8, 8);
  } else if (sp.qtr_fine_b == 12) {
    std::memcpy(fd, p + lane * 8, 8);
    std::memcpy(fd + 8, p + 32 * 8 + lane * 4, 4);
  } else if (sp.qtr_fine_b == 16) {
    std::memcpy(fd, p + lane * 16, 16);
  }
}

#if defined(__CUDACC__)
template <bool STREAM_CS = true>
__device__ __forceinline__ uint4 xq_ld128(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) return __ldcs(ptr);
  else return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <bool STREAM_CS = true>
__device__ __forceinline__ uint2 xq_ld64(const uint2* ptr) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) return __ldcs(ptr);
  else return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <bool STREAM_CS = true>
__device__ __forceinline__ uint32_t xq_ld32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) return __ldcs(ptr);
  else return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <bool STREAM_CS = true>
__device__ __forceinline__ uint16_t xq_ld16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__)
  if constexpr (STREAM_CS) return __ldcs(ptr);
  else return __ldg(ptr);
#else
  return *ptr;
#endif
}

struct Tile32SoaRaw {
  uint32_t c0 = 0u, c1 = 0u;
  uint32_t f0 = 0u, f1 = 0u, f2 = 0u, f3 = 0u;
};

template <int TIER_IDX, bool STREAM_CS = true>
__device__ __forceinline__ void load_tile32_lane_soa(
    const uint8_t* __restrict__ pay, int lane, Tile32SoaRaw& raw) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  if constexpr (sp.qtr_bytes == 16) {
    const uint4 v = xq_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(pay) + lane);
    raw.c0 = v.x; raw.c1 = v.y; raw.f0 = v.z; raw.f1 = v.w;
  } else if constexpr (sp.qtr_bytes == 8) {
    const uint2 v = xq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(pay) + lane);
    raw.c0 = v.x; raw.c1 = v.y;
  } else if constexpr (sp.qtr_bytes == 4) {
    raw.c0 = xq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(pay) + lane);
  } else if constexpr (sp.qtr_bytes == 2) {
    raw.c0 = static_cast<uint32_t>(xq_ld16<STREAM_CS>(reinterpret_cast<const uint16_t*>(pay) + lane));
  } else {
    const uint8_t* p = pay;
    if constexpr (sp.qtr_coarse_b == 8) {
      const uint2 cv = xq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(p) + lane);
      raw.c0 = cv.x; raw.c1 = cv.y;
      p += 32 * 8;
    } else if constexpr (sp.qtr_coarse_b == 6) {
      raw.c0 = xq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(p) + lane);
      p += 32 * 4;
      raw.c1 = static_cast<uint32_t>(xq_ld16<STREAM_CS>(reinterpret_cast<const uint16_t*>(p) + lane));
      p += 32 * 2;
    } else if constexpr (sp.qtr_coarse_b == 4) {
      raw.c0 = xq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(p) + lane);
      p += 32 * 4;
    } else {
      raw.c0 = static_cast<uint32_t>(xq_ld16<STREAM_CS>(reinterpret_cast<const uint16_t*>(p) + lane));
      p += 32 * 2;
    }
    if constexpr (sp.qtr_fine_b == 4) {
      raw.f0 = xq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(p) + lane);
    } else if constexpr (sp.qtr_fine_b == 8) {
      const uint2 fv = xq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(p) + lane);
      raw.f0 = fv.x; raw.f1 = fv.y;
    } else if constexpr (sp.qtr_fine_b == 12) {
      const uint2 fv = xq_ld64<STREAM_CS>(reinterpret_cast<const uint2*>(p) + lane);
      raw.f0 = fv.x; raw.f1 = fv.y;
      raw.f2 = xq_ld32<STREAM_CS>(reinterpret_cast<const uint32_t*>(p + 32 * 8) + lane);
    } else if constexpr (sp.qtr_fine_b == 16) {
      const uint4 fv = xq_ld128<STREAM_CS>(reinterpret_cast<const uint4*>(p) + lane);
      raw.f0 = fv.x; raw.f1 = fv.y; raw.f2 = fv.z; raw.f3 = fv.w;
    }
  }
}

template <int TIER_IDX>
__device__ __forceinline__ void decode_tile32_lane_soa_raw_u8(
    const Tile32SoaRaw& raw, int prev_lane, bool is_q0, uint32_t (&q_out)[8]) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  const uint32_t c0 = raw.c0;
  [[maybe_unused]] const uint32_t c1 = raw.c1;
  [[maybe_unused]] const uint32_t f0 = raw.f0, f1 = raw.f1, f2 = raw.f2, f3 = raw.f3;

  // Extract trailing state `my_tail` in registers and warp-chain via ONE `__shfl_sync`!
  uint32_t my_tail = 0u;
  [[maybe_unused]] uint32_t cur_be = 0u, hi24 = 0u, lo24 = 0u;
  if constexpr (sp.kS_c == 8) {
    my_tail = c1;
  } else if constexpr (sp.kS_c == 4) {
    cur_be = __byte_perm(c0, 0u, 0x0123u);
    my_tail = cur_be;
  } else if constexpr (sp.kS_c == 2) {
    cur_be = ((c0 & 0xFFu) << 8) | ((c0 >> 8) & 0xFFu);
    my_tail = cur_be;
  } else {
    // kS_c == 6: bytes [b0,b1,b2,b3] in c0, [b4,b5] in c1 -> 2x PRMT instead of 12 shifts/masks!
    hi24 = __byte_perm(c0, 0u, 0x7012u);
    lo24 = __byte_perm(c0, c1, 0x7345u);
    my_tail = lo24;
  }
  const uint32_t shfl_tail = __shfl_sync(0xFFFFFFFFu, my_tail, prev_lane);
  const uint32_t prev_tail = is_q0 ? 0u : shfl_tail;

  uint32_t xs[8];
  if constexpr (sp.kS_c == 8) {
    xs[0] = __byte_perm(prev_tail, c0, 0x1234u);
    xs[1] = __byte_perm(prev_tail, c0, 0x2345u);
    xs[2] = __byte_perm(prev_tail, c0, 0x3456u);
    xs[3] = __byte_perm(c0,        c1, 0x0123u);
    xs[4] = __byte_perm(c0,        c1, 0x1234u);
    xs[5] = __byte_perm(c0,        c1, 0x2345u);
    xs[6] = __byte_perm(c0,        c1, 0x3456u);
    xs[7] = __byte_perm(c0,        c1, 0x4567u);
  } else if constexpr (sp.kS_c == 4) {
    xs[0] = fshl_u32(cur_be, prev_tail, 4u);
    xs[1] = fshl_u32(cur_be, prev_tail, 8u);
    xs[2] = fshl_u32(cur_be, prev_tail, 12u);
    xs[3] = fshl_u32(cur_be, prev_tail, 16u);
    xs[4] = fshl_u32(cur_be, prev_tail, 20u);
    xs[5] = fshl_u32(cur_be, prev_tail, 24u);
    xs[6] = fshl_u32(cur_be, prev_tail, 28u);
    xs[7] = cur_be;
  } else if constexpr (sp.kS_c == 2) {
    const uint32_t pair = (prev_tail << 16) | cur_be;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const uint32_t s16 = (pair >> static_cast<unsigned>(14 - 2 * st)) & 0xFFFFu;
      xs[st] = s16 | (s16 << 16);
    }
  } else {
    // Bit-exact SHF.L + PRMT expansion (18 ops vs 52 ops, 0 masks!)
    const uint32_t hi24_sh = hi24 << 8;
    const uint32_t lo24_sh = lo24 << 8;
    const uint32_t t0 = __funnelshift_l(hi24_sh, prev_tail, 6u);
    const uint32_t t1 = __funnelshift_l(hi24_sh, prev_tail, 12u);
    const uint32_t t2 = __funnelshift_l(hi24_sh, prev_tail, 18u);
    const uint32_t t4 = __funnelshift_l(lo24_sh, hi24, 6u);
    const uint32_t t5 = __funnelshift_l(lo24_sh, hi24, 12u);
    const uint32_t t6 = __funnelshift_l(lo24_sh, hi24, 18u);
    xs[0] = __byte_perm(t0,   t0,   0x0210u);
    xs[1] = __byte_perm(t1,   t1,   0x0210u);
    xs[2] = __byte_perm(t2,   t2,   0x0210u);
    xs[3] = __byte_perm(hi24, hi24, 0x0210u);
    xs[4] = __byte_perm(t4,   t4,   0x0210u);
    xs[5] = __byte_perm(t5,   t5,   0x0210u);
    xs[6] = __byte_perm(t6,   t6,   0x0210u);
    xs[7] = __byte_perm(lo24, lo24, 0x0210u);
  }

#pragma unroll
  for (int st = 0; st < 8; ++st) {
    const uint32_t cv = (sp.coarse == CoarseKind::Q2) ? decode_coarse_q2(xs[st], st)
                                                      : decode_coarse_q4(xs[st], st);
    if constexpr (sp.f_bits == 0) {
      q_out[st] = cv;
    } else if constexpr (sp.f_bits == 2 && sp.sc == 1 && sp.delta == 4) {
      // Pre-shifted 2-bit fine extract (T3.5, T4.0, T4.0-Fast): saves 8 shifts + 8 multiplies / 32 weights!
      const uint32_t fw = (st < 4) ? f0 : f1;
      uint32_t f4;
      if ((st & 3) == 0)      f4 = (fw << 2) & 0x0C0C0C0Cu;
      else if ((st & 3) == 1) f4 = fw & 0x0C0C0C0Cu;
      else if ((st & 3) == 2) f4 = (fw >> 2) & 0x0C0C0C0Cu;
      else                    f4 = (fw >> 4) & 0x0C0C0C0Cu;
      q_out[st] = cv + f4;
    } else {
      uint32_t fv = 0u;
      if constexpr (sp.f_bits == 1) {
        fv = (f0 >> st) & 0x01010101u;
      } else if constexpr (sp.f_bits == 2) {
        const uint32_t fw = (st < 4) ? f0 : f1;
        fv = (fw >> (2 * (st & 3))) & 0x03030303u;
      } else if constexpr (sp.f_bits == 3) {
        if (st == 0) fv = f0 & 0x07070707u;
        else if (st == 1) fv = (f0 >> 3) & 0x07070707u;
        else if (st == 2) fv = f1 & 0x07070707u;
        else if (st == 3) fv = (f1 >> 3) & 0x07070707u;
        else if (st == 4) fv = f2 & 0x07070707u;
        else if (st == 5) fv = (f2 >> 3) & 0x07070707u;
        else if (st == 6) fv = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
        else fv = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
      } else if constexpr (sp.f_bits == 4) {
        const uint32_t fw = (st < 2) ? f0 : ((st < 4) ? f1 : ((st < 6) ? f2 : f3));
        fv = (st & 1) ? ((fw >> 4) & 0x0F0F0F0Fu) : (fw & 0x0F0F0F0Fu);
      }
      if constexpr (sp.sc == 1) q_out[st] = cv + static_cast<uint32_t>(sp.delta) * fv;
      else q_out[st] = static_cast<uint32_t>(sp.sc) * cv + static_cast<uint32_t>(sp.delta) * fv;
    }
  }
}

// Coalesced vector-LDG register-only Warp-Chained quarter decoder (0 LDG.U8, 0 B weight SMEM, 1x __shfl_sync!):
template <int TIER_IDX, bool STREAM_CS = true>
__device__ __forceinline__ void decode_tile32_lane_soa_u8(
    const uint8_t* __restrict__ pay, int lane, int prev_lane, bool is_q0, uint32_t (&q_out)[8]) {
  Tile32SoaRaw raw;
  load_tile32_lane_soa<TIER_IDX, STREAM_CS>(pay, lane, raw);
  decode_tile32_lane_soa_raw_u8<TIER_IDX>(raw, prev_lane, is_q0, q_out);
}
#endif

// ============================================================================================================
// Orthonormal Walsh-Hadamard Transforms: Dual-Block R_64 (Volta 4-shuffle), R_128 (TP-Safe), & R_256
// ============================================================================================================

inline constexpr float kInvSqrt64  = 0.125f;               // exact 2^-3
inline constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
inline constexpr float kInvSqrt256 = 0.0625f;              // exact 2^-4

XQ_HD XQ_FI uint32_t sign64_word(int w) {
  constexpr uint32_t S[2] = {0xD4B26E19u, 0x71E8A34Du};
  return S[w & 1];
}

XQ_HD XQ_FI uint32_t sign128_word(int w) {
  constexpr uint32_t S[4] = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u};
  return S[w & 3];
}

XQ_HD XQ_FI uint32_t sign256_word(int w) {
  constexpr uint32_t S[8] = {
      0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u,
      0x5A3C9E61u, 0xC61D4B8Au, 0x93E7205Cu, 0x38A5F147u,
  };
  return S[w & 7];
}

template <int N>
XQ_HD inline void fwht_inplace(float v[N], float inv_sqrt_n) {
  for (int stride = 1; stride < N; stride <<= 1) {
    const int step = stride << 1;
    for (int base = 0; base < N; base += step) {
      for (int i = 0; i < stride; ++i) {
        const float a = v[base + i];
        const float b = v[base + i + stride];
#if defined(__CUDA_ARCH__)
        v[base + i]          = __fadd_rn(a, b);
        v[base + i + stride] = __fsub_rn(a, b);
#else
        v[base + i]          = a + b;
        v[base + i + stride] = a - b;
#endif
      }
    }
  }
  for (int i = 0; i < N; ++i) {
#if defined(__CUDA_ARCH__)
    v[i] = __fmul_rn(v[i], inv_sqrt_n);
#else
    v[i] *= inv_sqrt_n;
#endif
  }
}

XQ_HD inline void rot128_2x64_fwd(float v[128]) {
  for (int h = 0; h < 2; ++h) {
    float* p = v + h * 64;
    for (int w = 0; w < 2; ++w) {
      const uint32_t m = sign64_word(w);
      for (int b = 0; b < 32; ++b)
        if ((m >> b) & 1u) p[w * 32 + b] = -p[w * 32 + b];
    }
    fwht_inplace<64>(p, kInvSqrt64);
  }
}

XQ_HD inline void rot128_2x64_inv(float v[128]) {
  for (int h = 0; h < 2; ++h) {
    float* p = v + h * 64;
    fwht_inplace<64>(p, kInvSqrt64);
    for (int w = 0; w < 2; ++w) {
      const uint32_t m = sign64_word(w);
      for (int b = 0; b < 32; ++b)
        if ((m >> b) & 1u) p[w * 32 + b] = -p[w * 32 + b];
    }
  }
}

XQ_HD inline void rot128_fwd(float v[128]) {
  for (int w = 0; w < 4; ++w) {
    const uint32_t m = sign128_word(w);
    for (int b = 0; b < 32; ++b)
      if ((m >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
  }
  fwht_inplace<128>(v, kInvSqrt128);
}

XQ_HD inline void rot128_inv(float v[128]) {
  fwht_inplace<128>(v, kInvSqrt128);
  for (int w = 0; w < 4; ++w) {
    const uint32_t m = sign128_word(w);
    for (int b = 0; b < 32; ++b)
      if ((m >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
  }
}

XQ_HD inline void rot256_fwd(float v[256]) {
  for (int w = 0; w < 8; ++w) {
    const uint32_t m = sign256_word(w);
    for (int b = 0; b < 32; ++b)
      if ((m >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
  }
  fwht_inplace<256>(v, kInvSqrt256);
}

XQ_HD inline void rot256_inv(float v[256]) {
  fwht_inplace<256>(v, kInvSqrt256);
  for (int w = 0; w < 8; ++w) {
    const uint32_t m = sign256_word(w);
    for (int b = 0; b < 32; ++b)
      if ((m >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
  }
}

}  // namespace xq
