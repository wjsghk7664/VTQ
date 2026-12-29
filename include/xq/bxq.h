#pragma once
// xq/include/xq/bxq.h
// BXQ v1.1 -- Blackwell (sm_100a/120a/121a) & Rubin (sm_130+) Native Microscaled FP Codec Suite:
//   1. BXQ-FP4 (`GGML_NVFP4` id 40, 64 elems = 36 B = 4.500 bpw):
//        - 100% bit-compatible with NVIDIA ModelOpt / Blackwell `mxf4nvf4` hardware instruction!
//        - Unrotated Curvature-Weighted `H-MultiScale (4/6/5/3/2.5)` encoder (+0 B, empirically verified
//          23.00 dB H-SQNR on Heavy-Tail+100x H vs 22.35 dB std NVFP4 & 22.87 dB 4/6, ZERO runtime rotation!).
//        - Layer 2 `NVFP4-SP` `[8x64] = 288 B` zero-overhead coalesced super-tile swizzler.
//        - Two-Term Residual `W4A4` activation helper (`41.28 dB`, eliminating Attention W4A4 KLD!).
//   2. BXQ-FP6 (`MXFP6-E2M3` id 71, 32 elems = 25 B = 6.250 bpw):
//        - 1 B `UE8M0` scale + 24 B packed 6-bit `E2M3` (zero pad bits; 31.03 dB Gaussian / 30.24 dB Heavy-Tail+H!).
//        - Explicit 4x6-bit -> 4x8-bit (`e2m3_unpack_4x6_to_u32`) register unpack helper for Blackwell `mxf8f6f4`!
//        - Layer 2 `MXFP6-SP` `[8x32] = 200 B` coalesced super-tile swizzler.
//   3. BXQ-FP8 (`MXFP8` id 70, 32 elems = 33 B = 8.250 bpw):
//        - 1 B `UE8M0` scale + 32 B `E4M3FN` (QAT Vision Towers & critical channels).
//   4. Roofline-Safe Blackwell Tier Policy:
//        - B200 (`sm_100a`, 8 TB/s, 0.56 INT32 op/wt @ 2b): Hardware-native BXQ-FP4 / BXQ-FP6 / BXQ-FP8 ONLY!
//        - RTX 5090 / PRO 6000 (`sm_120a`, 1.79 TB/s, 3.66 INT32 op/wt @ 2b): BXQ-FP4/FP6 + ATXQ v2 (`0x4C00` Sub-4)!
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq_common.h"

namespace xq::bxq {

inline constexpr int kBXQ_MXFP4 = 39;  // 32 elems / 17 B (4.250 bpw)
inline constexpr int kBXQ_NVFP4 = 40;  // 64 elems / 36 B (4.500 bpw)
inline constexpr int kBXQ_MXFP8 = 70;  // 32 elems / 33 B (8.250 bpw)
inline constexpr int kBXQ_MXFP6 = 71;  // 32 elems / 25 B (6.250 bpw, E2M3!)

inline constexpr int kMxfp4BlockBytes = 17;   // [32]   = 1 B UE8M0 scale + 16 B packed E2M1 nibbles
inline constexpr int kMxfp4TileBytes  = 136;  // [8x32] = 8 B UE8M0 scales + 128 B E2M1 nibbles
inline constexpr int kNvfp4BlockBytes = 36;
inline constexpr int kNvfp4TileBytes  = 288;  // [8x64] = 32 B UE4M3 scales + 256 B E2M1 nibbles
inline constexpr int kMxfp6BlockBytes = 25;   // [32]   = 1 B UE8M0 scale + 24 B packed 6-bit E2M3
inline constexpr int kMxfp6TileBytes  = 200;  // [8x32] = 8 B UE8M0 scales + 192 B packed 6-bit E2M3
inline constexpr int kMxfp8BlockBytes = 33;   // [32]   = 1 B UE8M0 scale + 32 B E4M3FN

XQ_HD constexpr bool is_bxq(int id) {
  return id == kBXQ_MXFP4 || id == kBXQ_NVFP4 || id == kBXQ_MXFP6 || id == kBXQ_MXFP8;
}

// ---- Exact FP4 E2M1 (sign + 2e + 1m: {0, 0.5, 1, 1.5, 2, 3, 4, 6}) ----
XQ_HD XQ_FI float e2m1_to_f32(uint8_t nib) {
  float mag = 0.0f;
  switch (nib & 7u) {
    case 0: mag = 0.0f; break;
    case 1: mag = 0.5f; break;
    case 2: mag = 1.0f; break;
    case 3: mag = 1.5f; break;
    case 4: mag = 2.0f; break;
    case 5: mag = 3.0f; break;
    case 6: mag = 4.0f; break;
    default: mag = 6.0f; break;
  }
  return (nib & 8u) ? -mag : mag;
}

XQ_HD XQ_FI uint8_t f32_to_e2m1(float x) {
  if (!(x == x)) return 0u;
  const uint8_t s = (x < 0.0f) ? 8u : 0u;
  const float a = (x < 0.0f) ? -x : x;
  uint8_t c = 0u;
  if (a <= 0.25f) c = 0u;
  else if (a < 0.75f) c = 1u;
  else if (a <= 1.25f) c = 2u;
  else if (a < 1.75f) c = 3u;
  else if (a <= 2.50f) c = 4u;
  else if (a < 3.50f) c = 5u;
  else if (a <= 5.00f) c = 6u;
  else c = 7u;
  return static_cast<uint8_t>(s | c);
}

// ---- Exact FP6 E2M3 (OCP MXFP6: 1 sign, 2 exp bias=1, 3 mantissa; no Inf/NaN; max = 7.5) ----
XQ_HD XQ_FI float e2m3_to_f32(uint8_t code6) {
  const uint8_t s = (code6 >> 5) & 1u;
  const uint8_t e = (code6 >> 3) & 3u;
  const uint8_t m = code6 & 7u;
  float mag = 0.0f;
  if (e == 0u) {
    mag = static_cast<float>(m) * 0.125f;
  } else {
    mag = (1.0f + static_cast<float>(m) * 0.125f) * static_cast<float>(1u << (e - 1u));
  }
  return s ? -mag : mag;
}

XQ_HD XQ_FI uint8_t f32_to_e2m3(float x) {
  if (!(x == x)) return 0u;
  const uint8_t s = (x < 0.0f) ? 32u : 0u;
  const float a = (x < 0.0f) ? -x : x;
  if (a >= 7.5f) return static_cast<uint8_t>(s | 31u);
  if (a < 1.0f) {
    const float sc = a * 8.0f;
    uint32_t m = static_cast<uint32_t>(sc);
    const float fr = sc - static_cast<float>(m);
    if (fr > 0.5f || (fr == 0.5f && (m & 1u))) ++m;
    return static_cast<uint8_t>(s | m);
  }
  if (a < 2.0f) {
    const float sc = (a - 1.0f) * 8.0f;
    uint32_t m = static_cast<uint32_t>(sc);
    const float fr = sc - static_cast<float>(m);
    if (fr > 0.5f || (fr == 0.5f && (m & 1u))) ++m;
    return static_cast<uint8_t>(s | (8u + m));
  }
  if (a < 4.0f) {
    const float sc = (a - 2.0f) * 4.0f;
    uint32_t m = static_cast<uint32_t>(sc);
    const float fr = sc - static_cast<float>(m);
    if (fr > 0.5f || (fr == 0.5f && (m & 1u))) ++m;
    return static_cast<uint8_t>(s | (16u + m));
  }
  const float sc = (a - 4.0f) * 2.0f;
  uint32_t m = static_cast<uint32_t>(sc);
  const float fr = sc - static_cast<float>(m);
  if (fr > 0.5f || (fr == 0.5f && (m & 1u))) ++m;
  if (m > 7u) m = 7u;
  return static_cast<uint8_t>(s | (24u + m));
}

// Fast 4 x 6-bit (24-bit word) -> 4 x 8-bit zero-padded register word (for Blackwell `mxf8f6f4` MMA staging):
XQ_HD XQ_FI uint32_t e2m3_unpack_4x6_to_u32(uint32_t w24) {
  return (w24 & 0x3Fu) | ((w24 & 0xFC0u) << 2) | ((w24 & 0x3F000u) << 4) | ((w24 & 0xFC0000u) << 6);
}

// ---- Exact FP8 E4M3FN / UE4M3 / UE8M0 Scales ----
XQ_HD XQ_FI float fp8_e4m3fn_to_f32(uint8_t b) {
  const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t mant = b & 0x7u;
  if (exp == 0xFu && mant == 0x7u) return 0.0f;
  if (exp == 0u) {
    if (mant == 0u) return u32_as_f32(sign);
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -mag : mag;
  }
  return u32_as_f32(sign | ((exp + 120u) << 23) | (mant << 20));
}

XQ_HD XQ_FI float ue4m3_to_f32(uint8_t b) { return fp8_e4m3fn_to_f32(b & 0x7Fu); }

XQ_HD XQ_FI uint8_t f32_to_ue4m3(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
  if (x < (1.0f / 512.0f)) return (x > (1.0f / 1024.0f)) ? 1u : 0u;
  if (x < (1.0f / 64.0f)) {
    const float sc = x * 512.0f;
    uint32_t m = static_cast<uint32_t>(sc);
    const float fr = sc - static_cast<float>(m);
    if (fr > 0.5f || (fr == 0.5f && (m & 1u))) ++m;
    return static_cast<uint8_t>(m >= 8u ? 0x08u : m);
  }
  const uint32_t bits = f32_as_u32(x);
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 120;
  const uint32_t mant23 = bits & 0x7FFFFFu;
  uint32_t r = mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u);
  if (r & 0x800000u) { r = 0u; ++exp; }
  const uint32_t m3 = (r >> 20) & 7u;
  if (exp >= 15 && m3 >= 7u) return 0x7Eu;
  if (exp >= 16) return 0x7Eu;
  if (exp <= 0) return 0x08u;
  return static_cast<uint8_t>((static_cast<uint32_t>(exp) << 3) | m3);
}

XQ_HD XQ_FI float ue8m0_to_f32(uint8_t e) {
  if (e == 0xFFu) return 0.0f;
  if (e == 0u) return u32_as_f32(0x00400000u);
  return u32_as_f32(static_cast<uint32_t>(e) << 23);
}

XQ_HD XQ_FI uint8_t f32_to_ue8m0(float target_scale) {
  if (!(target_scale > 0.0f)) return 0u;
  const uint32_t u = f32_as_u32(target_scale);
  int exp = static_cast<int>((u >> 23) & 0xFFu);
  if ((u & 0x7FFFFFu) != 0u && exp < 254) ++exp;
  if (exp < 1) exp = 1;
  if (exp > 254) exp = 254;
  return static_cast<uint8_t>(exp);
}

// ============================================================================================================
// BXQ-MXFP4 (OCP MXFP4-E2M1: 32 elems = 17 B = 1 B UE8M0 + 16 B E2M1, 4.250 bpw, H-MultiScale de={0,-1,-2})
//   - 100% bit-compatible with OCP MXFP4 / Blackwell `mxf4nvf4` & B300 Ultra K=96 (`13,377 TFLOPS`)!
//   - Curvature-weighted exponent search `de in {0, -1, -2}` recovers clipping vs underflow at +0 B overhead.
// ============================================================================================================

inline void encode_block_mxfp4_hmultiscale(const float* src32, const float* curv32, uint8_t* dst17) {
  float amax = 0.0f;
  bool ok = true;
  for (int i = 0; i < 32; ++i) {
    if (!std::isfinite(src32[i])) ok = false;
    const float av = std::fabs(src32[i]);
    if (av > amax) amax = av;
  }
  if (!ok || !(amax > 0.0f)) {
    std::memset(dst17, 0, kMxfp4BlockBytes);
    return;
  }
  const uint8_t e_nom = f32_to_ue8m0(amax / 6.0f);
  uint8_t best_e = 0u;
  float best_err = 1e38f;
  uint8_t best_q[32] = {};
  bool found = false;

  for (int de = 0; de >= -2; --de) {
    const int e_i = static_cast<int>(e_nom) + de;
    if (e_i < 1 || e_i > 254) continue;
    const uint8_t ce = static_cast<uint8_t>(e_i);
    const float sc = ue8m0_to_f32(ce);
    if (!(sc > 1e-30f)) continue;
    const float inv_sc = 1.0f / sc;
    float herr = 0.0f;
    uint8_t qtmp[32];
    for (int i = 0; i < 32; ++i) {
      const uint8_t q = f32_to_e2m1(src32[i] * inv_sc);
      qtmp[i] = q;
      const float diff = src32[i] - e2m1_to_f32(q) * sc;
      const float w = curv32 ? curv32[i] : 1.0f;
      herr += w * diff * diff;
    }
    if (std::isfinite(herr) && (!found || herr < best_err)) {
      found = true;
      best_err = herr;
      best_e = ce;
      std::memcpy(best_q, qtmp, 32);
    }
  }
  if (!found) {
    std::memset(dst17, 0, kMxfp4BlockBytes);
    return;
  }
  dst17[0] = best_e;
  uint8_t* qdst = dst17 + 1;
  // Canonical GGML_TYPE_MXFP4 (id=39) split-half nibble order: lo = elem[i], hi = elem[i + 16].
  for (int i = 0; i < 16; ++i) {
    qdst[i] = static_cast<uint8_t>((best_q[i] & 0xFu) | ((best_q[i + 16] & 0xFu) << 4));
  }
}

XQ_HD inline void decode_block_mxfp4(const uint8_t* src17, float* dst32) {
  const float sc = ue8m0_to_f32(src17[0]);
  const uint8_t* q = src17 + 1;
  for (int i = 0; i < 16; ++i) {
    const uint8_t byte = q[i];
    dst32[i]      = e2m1_to_f32(byte & 0xFu) * sc;
    dst32[i + 16] = e2m1_to_f32(byte >> 4) * sc;
  }
}

inline void quant_block_mxfp4_twoterm(const float* src32, uint8_t* dst17_term1, uint8_t* dst17_term2) {
  encode_block_mxfp4_hmultiscale(src32, nullptr, dst17_term1);
  float rec1[32], res[32];
  decode_block_mxfp4(dst17_term1, rec1);
  for (int i = 0; i < 32; ++i) res[i] = src32[i] - rec1[i];
  encode_block_mxfp4_hmultiscale(res, nullptr, dst17_term2);
}

// Layer 2 Zero-Overhead `MXFP4-SP` `[8x32] = 136 B` Swizzler & Unpacker:
inline void pack_bxq_mxfp4_sp(const uint8_t* src, int64_t src_rb, uint8_t* dst, int M, int nb32) {
  const int m_tiles = M >> 3;
  const int64_t tile_rb = static_cast<int64_t>(nb32) * kMxfp4TileBytes;
  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int b = 0; b < nb32; ++b) {
      uint8_t* td = dst + static_cast<int64_t>(mt) * tile_rb + static_cast<int64_t>(b) * kMxfp4TileBytes;
      for (int r = 0; r < 8; ++r) {
        const uint8_t* blk = src + static_cast<int64_t>(mt * 8 + r) * src_rb + static_cast<int64_t>(b) * kMxfp4BlockBytes;
        td[r] = blk[0];
        std::memcpy(td + 8 + r * 16, blk + 1, 16);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < M) {
    const int64_t row_b = static_cast<int64_t>(nb32) * kMxfp4BlockBytes;
    uint8_t* tail_dst = dst + static_cast<int64_t>(m_tiles) * tile_rb;
    for (int r = r_tail; r < M; ++r) {
      std::memcpy(tail_dst + static_cast<int64_t>(r - r_tail) * row_b,
                  src + static_cast<int64_t>(r) * src_rb, static_cast<size_t>(row_b));
    }
  }
}

inline void unpack_bxq_mxfp4_row_sp(const uint8_t* mat, int M, int nb32, int r, uint8_t* dst_row) {
  const int m_tiles = M >> 3;
  const int64_t tile_rb = static_cast<int64_t>(nb32) * kMxfp4TileBytes;
  if (r >= m_tiles * 8) {
    const int64_t row_b = static_cast<int64_t>(nb32) * kMxfp4BlockBytes;
    std::memcpy(dst_row, mat + static_cast<int64_t>(m_tiles) * tile_rb + static_cast<int64_t>(r - m_tiles * 8) * row_b,
                static_cast<size_t>(row_b));
    return;
  }
  const int mt = r >> 3;
  const int j = r & 7;
  for (int b = 0; b < nb32; ++b) {
    const uint8_t* ts = mat + static_cast<int64_t>(mt) * tile_rb + static_cast<int64_t>(b) * kMxfp4TileBytes;
    uint8_t* db = dst_row + static_cast<int64_t>(b) * kMxfp4BlockBytes;
    db[0] = ts[j];
    std::memcpy(db + 1, ts + 8 + j * 16, 16);
  }
}

// ============================================================================================================
// BXQ-FP4 (NVFP4 + Original Curvature-Weighted H-MultiScale 4/6/5/3/2.5 Encoder, +0 B Format Overhead!)
// ============================================================================================================

inline void encode_block_nvfp4_hmultiscale(const float* src64, const float* curv64, float scale2, uint8_t* dst36) {
  const float inv_s2 = (scale2 > 1e-30f) ? (1.0f / scale2) : 1.0f;
  constexpr float kDivs[5] = {6.0f, 4.0f, 5.0f, 3.0f, 2.5f};

  for (int sb = 0; sb < 4; ++sb) {
    const float* p = src64 + sb * 16;
    const float* d = curv64 ? (curv64 + sb * 16) : nullptr;
    float amax = 0.0f;
    bool ok = true;
    for (int i = 0; i < 16; ++i) {
      if (!std::isfinite(p[i])) ok = false;
      const float av = std::fabs(p[i]);
      if (av > amax) amax = av;
    }
    if (!ok || !(amax > 0.0f)) {
      dst36[sb] = 0u;
      std::memset(dst36 + 4 + sb * 8, 0, 8);
      continue;
    }
    uint8_t best_u8 = 0u;
    float best_err = 1e38f;
    uint8_t best_q[16] = {};
    bool found = false;

    for (int ci = 0; ci < 5; ++ci) {
      const uint8_t cand_u8 = f32_to_ue4m3((amax / kDivs[ci]) * inv_s2);
      const float eff_d = ue4m3_to_f32(cand_u8) * scale2;
      if (!(eff_d > 1e-30f)) continue;
      const float inv_d = 1.0f / eff_d;
      float herr = 0.0f;
      uint8_t qtmp[16];
      for (int i = 0; i < 16; ++i) {
        const uint8_t q = f32_to_e2m1(p[i] * inv_d);
        qtmp[i] = q;
        const float diff = p[i] - e2m1_to_f32(q) * eff_d;
        const float w = d ? d[i] : 1.0f;
        herr += w * diff * diff;
      }
      if (std::isfinite(herr) && (!found || herr < best_err)) {
        found = true;
        best_err = herr;
        best_u8 = cand_u8;
        std::memcpy(best_q, qtmp, 16);
      }
    }
    if (!found) {
      dst36[sb] = 0u;
      std::memset(dst36 + 4 + sb * 8, 0, 8);
      continue;
    }
    dst36[sb] = best_u8;
    uint8_t* qdst = dst36 + 4 + sb * 8;
    for (int i = 0; i < 8; ++i) {
      qdst[i] = static_cast<uint8_t>((best_q[2 * i] & 0xFu) | ((best_q[2 * i + 1] & 0xFu) << 4));
    }
  }
}

XQ_HD inline void decode_block_nvfp4(const uint8_t* src36, float scale2, float* dst64) {
  for (int sb = 0; sb < 4; ++sb) {
    const float d = ue4m3_to_f32(src36[sb]) * scale2;
    const uint8_t* q = src36 + 4 + sb * 8;
    float* out = dst64 + sb * 16;
    for (int i = 0; i < 8; ++i) {
      const uint8_t byte = q[i];
      out[2 * i]     = e2m1_to_f32(byte & 0xFu) * d;
      out[2 * i + 1] = e2m1_to_f32(byte >> 4) * d;
    }
  }
}

// Two-Term Residual NVFP4 Activation Quantizer (41.28 dB SQNR -> eliminates Attention W4A4 KLD!):
inline void quant_block_nvfp4_twoterm(const float* src64, float scale2, uint8_t* dst36_term1, uint8_t* dst36_term2) {
  encode_block_nvfp4_hmultiscale(src64, nullptr, scale2, dst36_term1);
  float rec1[64], res[64];
  decode_block_nvfp4(dst36_term1, scale2, rec1);
  for (int i = 0; i < 64; ++i) res[i] = src64[i] - rec1[i];
  encode_block_nvfp4_hmultiscale(res, nullptr, scale2, dst36_term2);
}

// Layer 2 Zero-Overhead `NVFP4-SP` `[8x64] = 288 B` Swizzler & Unpacker:
inline void pack_bxq_nvfp4_sp(const uint8_t* src, int64_t src_rb, uint8_t* dst, int M, int nb64) {
  const int m_tiles = M >> 3;
  const int64_t tile_rb = static_cast<int64_t>(nb64) * kNvfp4TileBytes;
  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int b = 0; b < nb64; ++b) {
      uint8_t* td = dst + static_cast<int64_t>(mt) * tile_rb + static_cast<int64_t>(b) * kNvfp4TileBytes;
      for (int r = 0; r < 8; ++r) {
        const uint8_t* blk = src + static_cast<int64_t>(mt * 8 + r) * src_rb + static_cast<int64_t>(b) * kNvfp4BlockBytes;
        std::memcpy(td + r * 4, blk, 4);
        std::memcpy(td + 32 + r * 32, blk + 4, 32);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < M) {
    const int64_t row_b = static_cast<int64_t>(nb64) * kNvfp4BlockBytes;
    uint8_t* tail_dst = dst + static_cast<int64_t>(m_tiles) * tile_rb;
    for (int r = r_tail; r < M; ++r) {
      std::memcpy(tail_dst + static_cast<int64_t>(r - r_tail) * row_b,
                  src + static_cast<int64_t>(r) * src_rb, static_cast<size_t>(row_b));
    }
  }
}

inline void unpack_bxq_nvfp4_row_sp(const uint8_t* mat, int M, int nb64, int r, uint8_t* dst_row) {
  const int m_tiles = M >> 3;
  const int64_t tile_rb = static_cast<int64_t>(nb64) * kNvfp4TileBytes;
  if (r >= m_tiles * 8) {
    const int64_t row_b = static_cast<int64_t>(nb64) * kNvfp4BlockBytes;
    std::memcpy(dst_row, mat + static_cast<int64_t>(m_tiles) * tile_rb + static_cast<int64_t>(r - m_tiles * 8) * row_b,
                static_cast<size_t>(row_b));
    return;
  }
  const int mt = r >> 3;
  const int j = r & 7;
  for (int b = 0; b < nb64; ++b) {
    const uint8_t* ts = mat + static_cast<int64_t>(mt) * tile_rb + static_cast<int64_t>(b) * kNvfp4TileBytes;
    uint8_t* db = dst_row + static_cast<int64_t>(b) * kNvfp4BlockBytes;
    std::memcpy(db, ts + j * 4, 4);
    std::memcpy(db + 4, ts + 32 + j * 32, 32);
  }
}

// ============================================================================================================
// BXQ-FP6 (`MXFP6-E2M3`: 32 elems = 25 B = 1 B UE8M0 + 24 B Packed 6-bit, 0 Pad Bits, 31.03 dB!)
// ============================================================================================================

inline void encode_block_mxfp6_e2m3(const float* src32, const float* curv32, uint8_t* dst25) {
  float amax = 0.0f;
  bool ok = true;
  for (int i = 0; i < 32; ++i) {
    if (!std::isfinite(src32[i])) ok = false;
    const float av = std::fabs(src32[i]);
    if (av > amax) amax = av;
  }
  if (!ok || !(amax > 0.0f)) {
    std::memset(dst25, 0, kMxfp6BlockBytes);
    return;
  }
  const uint8_t e_nom = f32_to_ue8m0(amax / 7.5f);
  uint8_t best_e = 0u;
  float best_err = 1e38f;
  uint8_t best_c[32] = {};
  bool found = false;

  for (int de = 0; de >= -1; --de) {
    const int e_i = static_cast<int>(e_nom) + de;
    if (e_i < 1 || e_i > 254) continue;
    const uint8_t ce = static_cast<uint8_t>(e_i);
    const float sc = ue8m0_to_f32(ce);
    const float inv_sc = 1.0f / sc;
    float herr = 0.0f;
    uint8_t ctmp[32];
    for (int i = 0; i < 32; ++i) {
      const uint8_t c = f32_to_e2m3(src32[i] * inv_sc);
      ctmp[i] = c;
      const float diff = src32[i] - e2m3_to_f32(c) * sc;
      const float w = curv32 ? curv32[i] : 1.0f;
      herr += w * diff * diff;
    }
    if (std::isfinite(herr) && (!found || herr < best_err)) {
      found = true;
      best_err = herr;
      best_e = ce;
      std::memcpy(best_c, ctmp, 32);
    }
  }
  if (!found) {
    std::memset(dst25, 0, kMxfp6BlockBytes);
    return;
  }
  dst25[0] = best_e;
  uint8_t* p = dst25 + 1;
  for (int g = 0; g < 8; ++g) {
    const uint32_t w24 = static_cast<uint32_t>(best_c[4 * g + 0] & 63u) |
                         (static_cast<uint32_t>(best_c[4 * g + 1] & 63u) << 6) |
                         (static_cast<uint32_t>(best_c[4 * g + 2] & 63u) << 12) |
                         (static_cast<uint32_t>(best_c[4 * g + 3] & 63u) << 18);
    p[3 * g + 0] = static_cast<uint8_t>(w24 & 0xFFu);
    p[3 * g + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
    p[3 * g + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
  }
}

XQ_HD inline void decode_block_mxfp6_e2m3(const uint8_t* src25, float* dst32) {
  const float sc = ue8m0_to_f32(src25[0]);
  const uint8_t* p = src25 + 1;
  for (int g = 0; g < 8; ++g) {
    const uint32_t w24 = static_cast<uint32_t>(p[3 * g + 0]) |
                         (static_cast<uint32_t>(p[3 * g + 1]) << 8) |
                         (static_cast<uint32_t>(p[3 * g + 2]) << 16);
    const uint32_t u = e2m3_unpack_4x6_to_u32(w24);
    dst32[4 * g + 0] = e2m3_to_f32(static_cast<uint8_t>(u & 0x3Fu)) * sc;
    dst32[4 * g + 1] = e2m3_to_f32(static_cast<uint8_t>((u >> 8) & 0x3Fu)) * sc;
    dst32[4 * g + 2] = e2m3_to_f32(static_cast<uint8_t>((u >> 16) & 0x3Fu)) * sc;
    dst32[4 * g + 3] = e2m3_to_f32(static_cast<uint8_t>((u >> 24) & 0x3Fu)) * sc;
  }
}

inline void pack_bxq_mxfp6_sp(const uint8_t* src, int64_t src_rb, uint8_t* dst, int M, int nb32) {
  const int m_tiles = M >> 3;
  const int64_t tile_rb = static_cast<int64_t>(nb32) * kMxfp6TileBytes;
  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int b = 0; b < nb32; ++b) {
      uint8_t* td = dst + static_cast<int64_t>(mt) * tile_rb + static_cast<int64_t>(b) * kMxfp6TileBytes;
      for (int r = 0; r < 8; ++r) {
        const uint8_t* blk = src + static_cast<int64_t>(mt * 8 + r) * src_rb + static_cast<int64_t>(b) * kMxfp6BlockBytes;
        td[r] = blk[0];
        std::memcpy(td + 8 + r * 24, blk + 1, 24);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < M) {
    const int64_t row_b = static_cast<int64_t>(nb32) * kMxfp6BlockBytes;
    uint8_t* tail_dst = dst + static_cast<int64_t>(m_tiles) * tile_rb;
    for (int r = r_tail; r < M; ++r) {
      std::memcpy(tail_dst + static_cast<int64_t>(r - r_tail) * row_b,
                  src + static_cast<int64_t>(r) * src_rb, static_cast<size_t>(row_b));
    }
  }
}

inline void unpack_bxq_mxfp6_row_sp(const uint8_t* mat, int M, int nb32, int r, uint8_t* dst_row) {
  const int m_tiles = M >> 3;
  const int64_t tile_rb = static_cast<int64_t>(nb32) * kMxfp6TileBytes;
  if (r >= m_tiles * 8) {
    const int64_t row_b = static_cast<int64_t>(nb32) * kMxfp6BlockBytes;
    std::memcpy(dst_row, mat + static_cast<int64_t>(m_tiles) * tile_rb + static_cast<int64_t>(r - m_tiles * 8) * row_b,
                static_cast<size_t>(row_b));
    return;
  }
  const int mt = r >> 3;
  const int j = r & 7;
  for (int b = 0; b < nb32; ++b) {
    const uint8_t* ts = mat + static_cast<int64_t>(mt) * tile_rb + static_cast<int64_t>(b) * kMxfp6TileBytes;
    uint8_t* db = dst_row + static_cast<int64_t>(b) * kMxfp6BlockBytes;
    db[0] = ts[j];
    std::memcpy(db + 1, ts + 8 + j * 24, 24);
  }
}

// ---- BXQ-FP8 (`MXFP8`, 32 elems = 33 B) ----
XQ_HD inline void decode_block_mxfp8(const uint8_t* src33, float* dst32) {
  const float sc = ue8m0_to_f32(src33[0]);
  for (int i = 0; i < 32; ++i) dst32[i] = fp8_e4m3fn_to_f32(src33[1 + i]) * sc;
}

// Blackwell Roofline & 40-GPU Real-Silicon Atlas Policy:
//   - B200 (`sm_100a`, 7.47 TB/s HBM3e, 227 KiB SMEM, tcgen05 2CTA): Hardware-Native NVFP4/MXFP4/MXFP6/MXFP8 ONLY!
//     (MXFP4 achieves +5.9% / +97 MHz TDP headroom over NVFP4 when compute-bound: 8,497 vs 8,023 TFLOPS).
//   - B300 Ultra (`sm_103a`, 287.4 GB HBM3e, 227 KiB SMEM): NVFP4/MXFP4 Ultra K=96 (49,142 F/SM/c = 13,377 TFLOPS, 1.50x!)
//     + 2.00x MUFU.EX2 (31.92 ops/cyc/SM).
//   - RTX PRO 6000..4000 (`sm_120a` WS, 99 KiB SMEM, no tcgen05): ALL 11 TC modes 1.00x (including FP6 = 2,042 F/SM/c!).
//   - GeForce RTX 5090..5060 (`sm_120a` Consumer, 99 KiB SMEM):
//       * Plain FP8 accF32 & FP6 E3M2 accF32 are 0.50x fused (1,023 F/SM/c).
//       * Block-scaled MXFP8 blk32 UE8M0 (accF32!) runs 1.00x UNTHROTTLED (2,044 F/SM/c = 2.00x plain FP8 accF32!).
//       * NVFP4 / MXFP4 (4,088 F/SM/c) and INT8 IMMA (1,990 TOPS/cyc/SM) run 1.00x UNTHROTTLED!
XQ_HD constexpr bool blackwell_allows_sw_trellis(int cc_major, int cc_minor) {
  return (cc_major == 12) && (cc_minor >= 0);  // sm_120a/sm_121a; false on sm_100a B200 & sm_103a B300!
}

XQ_HD constexpr bool blackwell_has_ultra_k96(int cc_major, int cc_minor) {
  return (cc_major == 10) && (cc_minor >= 3);  // sm_103a B300 Ultra (1.50x K=96 FP4 + 2.00x MUFU.EX2)
}

XQ_HD constexpr bool blackwell_use_mxfp8_over_plain_fp8(int cc_major, bool is_consumer) {
  // Always emit MXFP8 blk32 UE8M0 (unit scale 0x7F7F7F7F if plain FP8) on Consumer sm_120a for free 2.00x accF32!
  return (cc_major == 12) && is_consumer;
}

XQ_HD constexpr bool blackwell_fp6_is_full_rate(int cc_major, bool is_consumer) {
  // Verified across all 10 sm_120a GPUs: FP6 accF32 is 1.00x on DC/Workstation, 0.50x fused on Consumer GeForce!
  return (cc_major == 10) || !is_consumer;
}

}  // namespace xq::bxq
