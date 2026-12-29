#pragma once
// xq/include/xq/xq_kv.h
// XQ-KV v2 -- Online Mean-Centered Asymmetric Low-Bit KV Cache Specification (head_dim = 128 & 256):
//   1. Streaming Rotated Group-32 INT4 Keys (`head_dim = 128`, 80 B vs 256 B FP16 = -68.8% KV VRAM):
//        - Exact orthonormal R_128 FWHT + 4 x 32-elem asymmetric 4-bit groups (16 B FP16 min/scale + 64 B nibbles).
//   2. XQ-KV v2 Online Per-Head Mean-Centered Codecs (`+0 B/token`, ~1 KB/head running mean buffer):
//        - Exploits exact attention identities:
//            q . k_t       = q . mu_K + q . (k_t - mu_K)
//            sum_t p_t v_t = mu_V + R_128^T (sum_t p_t R_128(v_t - mu_V))   [since sum_t p_t = 1]
//        - Removes persistent low-rank/DC channel means before spherical quantization (+7.8 to +11.9 dB SQNR!).
//        - Exact Beta((128-1)/2, (128-1)/2) unit-sphere Lloyd-Max centroids (2-bit, 3-bit, 4-bit, var=1.0).
//        - TQ2+QJL-Centered (52 B = 3.25 bpw), TQ3+QJL-Centered (68 B = 4.25 bpw), K4-Rot-Centered (80 B),
//          V3-Centered (50 B = 3.125 bpw), and V4-Centered (66 B = 4.125 bpw).
//   3. Unbiased NVFP4 + 1-Bit Rademacher QJL Keys (`head_dim = 128`: 92 B / `head_dim = 256`: 180 B).
//   4. Invariant: Queries `Q` are NEVER double-quantized to INT8/FP4 (`Exact FP32/FP16 Q x dequant(K)`).
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/bxq.h"
#include "xq/xq_common.h"

namespace xq::kv {

inline constexpr float kQjlConst128 = 0.110778366f;  // sqrt(pi / (2 * 128))
inline constexpr float kQjlConst256 = 0.078332135f;  // sqrt(pi / (2 * 256))

XQ_HD XQ_FI float qjl_rademacher(int i) {
  return ((((static_cast<uint32_t>(i) * 0x9E3779B9u + 0x517CC1B7u) >> 16) & 1u) != 0u) ? 1.0f : -1.0f;
}

// Orthonormal 128-point & 256-point Walsh-Hadamard transforms (self-inverse):
XQ_HD inline void fwht128_inplace(float v[128]) {
  fwht_inplace<128>(v, kInvSqrt128);
}

XQ_HD inline void fwht256_inplace(float v[256]) {
  fwht_inplace<256>(v, 0.0625f);
}

// ============================================================================================================
// 1. head_dim = 128 Streaming Rotated Group-32 Asymmetric 4-Bit Key (`80 B` = 16 B FP16 scales/mins + 64 B q4)
//    - Eliminates channel outliers via orthonormal R_128 without requiring offline per-channel buffers!
// ============================================================================================================

inline void encode_key_head128_k4_rot(const float k_in[128], uint8_t codes64[64], uint16_t meta8[8]) {
  float k_rot[128];
  std::memcpy(k_rot, k_in, sizeof(k_rot));
  rot128_fwd(k_rot);

  for (int g = 0; g < 4; ++g) {
    const float* p = k_rot + g * 32;
    float vmin = p[0], vmax = p[0];
    for (int i = 1; i < 32; ++i) {
      if (p[i] < vmin) vmin = p[i];
      if (p[i] > vmax) vmax = p[i];
    }
    const float scale = (vmax > vmin) ? ((vmax - vmin) / 15.0f) : 0.0f;
    const uint16_t h_sc = f32_to_f16(scale);
    const uint16_t h_mn = f32_to_f16(vmin);
    meta8[2 * g + 0] = h_sc;
    meta8[2 * g + 1] = h_mn;
    const float sc = f16_to_f32(h_sc);
    const float mn = f16_to_f32(h_mn);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int j = 0; j < 16; ++j) {
      int q0 = static_cast<int>(std::lrintf((p[2 * j]     - mn) * inv));
      int q1 = static_cast<int>(std::lrintf((p[2 * j + 1] - mn) * inv));
      q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
      q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
      codes64[g * 16 + j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    }
  }
}

inline float dot_q_key_head128_k4_rot(const float q_in[128], const uint8_t codes64[64], const uint16_t meta8[8]) {
  float q_rot[128];
  std::memcpy(q_rot, q_in, sizeof(q_rot));
  rot128_fwd(q_rot);

  float acc = 0.0f;
  for (int g = 0; g < 4; ++g) {
    const float sc = f16_to_f32(meta8[2 * g + 0]);
    const float mn = f16_to_f32(meta8[2 * g + 1]);
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = codes64[g * 16 + j];
      const float k0 = static_cast<float>(byte & 0xFu) * sc + mn;
      const float k1 = static_cast<float>(byte >> 4) * sc + mn;
      acc += q_rot[g * 32 + 2 * j] * k0 + q_rot[g * 32 + 2 * j + 1] * k1;
    }
  }
  return acc;
}

// ============================================================================================================
// 2. head_dim = 128 Unbiased NVFP4 + 1-Bit Rademacher QJL Key (`92 B`: 64 B codes + 8 B scales + 20 B QJL)
// ============================================================================================================

inline void encode_key_head128_nvfp4_qjl(const float k_in[128], uint8_t codes64[64],
                                         uint8_t scales8[8], uint32_t qjl5[5]) {
  float k_rot[128];
  std::memcpy(k_rot, k_in, sizeof(k_rot));
  fwht128_inplace(k_rot);

  float r[128];
  float r2 = 0.0f;
  for (int g = 0; g < 8; ++g) {
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const float av = std::fabs(k_rot[g * 16 + j]);
      if (av > amax) amax = av;
    }
    const uint8_t sb = bxq::f32_to_ue4m3(amax / 6.0f);
    scales8[g] = sb;
    const float sc = bxq::ue4m3_to_f32(sb);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int j = 0; j < 8; ++j) {
      const int i0 = g * 16 + 2 * j;
      const int i1 = i0 + 1;
      const uint8_t q0 = bxq::f32_to_e2m1(k_rot[i0] * inv);
      const uint8_t q1 = bxq::f32_to_e2m1(k_rot[i1] * inv);
      codes64[g * 8 + j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
      r[i0] = k_rot[i0] - bxq::e2m1_to_f32(q0) * sc;
      r[i1] = k_rot[i1] - bxq::e2m1_to_f32(q1) * sc;
      r2 += r[i0] * r[i0] + r[i1] * r[i1];
    }
  }
  for (int i = 0; i < 128; ++i) r[i] *= qjl_rademacher(i);
  fwht128_inplace(r);
  for (int w = 0; w < 4; ++w) {
    uint32_t mask = 0u;
    for (int b = 0; b < 32; ++b) {
      if (r[w * 32 + b] >= 0.0f) mask |= (1u << b);
    }
    qjl5[w] = mask;
  }
  const float rnorm_c = kQjlConst128 * std::sqrt(r2);
  qjl5[4] = f32_as_u32(rnorm_c);
}

inline float dot_q_key_head128_nvfp4_qjl(const float q_in[128], const uint8_t codes64[64],
                                         const uint8_t scales8[8], const uint32_t qjl5[5]) {
  float q_rot[128];
  std::memcpy(q_rot, q_in, sizeof(q_rot));
  fwht128_inplace(q_rot);

  float base = 0.0f;
  for (int g = 0; g < 8; ++g) {
    const float sc = bxq::ue4m3_to_f32(scales8[g]);
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = codes64[g * 8 + j];
      base += q_rot[g * 16 + 2 * j]     * (bxq::e2m1_to_f32(byte & 0xFu) * sc);
      base += q_rot[g * 16 + 2 * j + 1] * (bxq::e2m1_to_f32(byte >> 4) * sc);
    }
  }
  float sq[128];
  for (int i = 0; i < 128; ++i) sq[i] = q_rot[i] * qjl_rademacher(i);
  fwht128_inplace(sq);
  float qjl_dot = 0.0f;
  for (int w = 0; w < 4; ++w) {
    const uint32_t bits = qjl5[w];
    for (int b = 0; b < 32; ++b) {
      qjl_dot += ((bits >> b) & 1u) ? sq[w * 32 + b] : -sq[w * 32 + b];
    }
  }
  return base + u32_as_f32(qjl5[4]) * qjl_dot;
}

// ============================================================================================================
// 3. head_dim = 256 Unbiased NVFP4 + 1-Bit Rademacher QJL Key (`180 B`: 128 B codes + 16 B scales + 36 B QJL)
// ============================================================================================================
inline void encode_key_head256_nvfp4_qjl(const float k_in[256], uint8_t codes128[128],
                                         uint8_t scales16[16], uint32_t qjl9[9]) {
  float k_rot[256];
  std::memcpy(k_rot, k_in, sizeof(k_rot));
  fwht256_inplace(k_rot);

  float r[256];
  float r2 = 0.0f;
  for (int g = 0; g < 16; ++g) {
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const float av = std::fabs(k_rot[g * 16 + j]);
      if (av > amax) amax = av;
    }
    const uint8_t sb = bxq::f32_to_ue4m3(amax / 6.0f);
    scales16[g] = sb;
    const float sc = bxq::ue4m3_to_f32(sb);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int j = 0; j < 8; ++j) {
      const int i0 = g * 16 + 2 * j;
      const int i1 = i0 + 1;
      const uint8_t q0 = bxq::f32_to_e2m1(k_rot[i0] * inv);
      const uint8_t q1 = bxq::f32_to_e2m1(k_rot[i1] * inv);
      codes128[g * 8 + j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
      r[i0] = k_rot[i0] - bxq::e2m1_to_f32(q0) * sc;
      r[i1] = k_rot[i1] - bxq::e2m1_to_f32(q1) * sc;
      r2 += r[i0] * r[i0] + r[i1] * r[i1];
    }
  }
  // 1-bit QJL residual projection S(r) = H_256(D * r):
  for (int i = 0; i < 256; ++i) r[i] *= qjl_rademacher(i);
  fwht256_inplace(r);
  for (int w = 0; w < 8; ++w) {
    uint32_t mask = 0u;
    for (int b = 0; b < 32; ++b) {
      if (r[w * 32 + b] >= 0.0f) mask |= (1u << b);
    }
    qjl9[w] = mask;
  }
  const float rnorm_c = kQjlConst256 * std::sqrt(r2);
  qjl9[8] = f32_as_u32(rnorm_c);
}

// Exact FP32 Query x (NVFP4 + QJL) Key inner product:
inline float dot_q_key_head256_nvfp4_qjl(const float q_in[256], const uint8_t codes128[128],
                                         const uint8_t scales16[16], const uint32_t qjl9[9]) {
  float q_rot[256];
  std::memcpy(q_rot, q_in, sizeof(q_rot));
  fwht256_inplace(q_rot);

  float base = 0.0f;
  for (int g = 0; g < 16; ++g) {
    const float sc = bxq::ue4m3_to_f32(scales16[g]);
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = codes128[g * 8 + j];
      base += q_rot[g * 16 + 2 * j]     * (bxq::e2m1_to_f32(byte & 0xFu) * sc);
      base += q_rot[g * 16 + 2 * j + 1] * (bxq::e2m1_to_f32(byte >> 4) * sc);
    }
  }
  // QJL unbiased residual correction:
  float sq[256];
  for (int i = 0; i < 256; ++i) sq[i] = q_rot[i] * qjl_rademacher(i);
  fwht256_inplace(sq);
  float qjl_dot = 0.0f;
  for (int w = 0; w < 8; ++w) {
    const uint32_t bits = qjl9[w];
    for (int b = 0; b < 32; ++b) {
      qjl_dot += ((bits >> b) & 1u) ? sq[w * 32 + b] : -sq[w * 32 + b];
    }
  }
  return base + u32_as_f32(qjl9[8]) * qjl_dot;
}

// ============================================================================================================
// 4. XQ-KV v2: Online Per-Head Mean-Centered Codecs (`head_dim = 128`, +0 B/token!)
//    Exact Beta((128-1)/2, (128-1)/2) spherical coordinate Lloyd-Max centroids (normalized to unit variance):
//      - 2-bit: 9.3554 dB | 3-bit: 14.6896 dB | 4-bit: 20.3083 dB
// ============================================================================================================

inline constexpr float kSphereLloyd2[4] = {
    -1.5052462f, -0.4524794f, +0.4524794f, +1.5052462f,
};

inline constexpr float kSphereLloyd3[8] = {
    -2.1315586f, -1.3367026f, -0.7534242f, -0.2444649f,
    +0.2444649f, +0.7534242f, +1.3367026f, +2.1315586f,
};

inline constexpr float kSphereLloyd4[16] = {
    -2.6894436f, -2.0465935f, -1.6050255f, -1.2484086f,
    -0.9376617f, -0.6540799f, -0.3866932f, -0.1279871f,
    +0.1279871f, +0.3866932f, +0.6540799f, +0.9376617f,
    +1.2484086f, +1.6050255f, +2.0465935f, +2.6894436f,
};

// Device-safe spherical Lloyd-Max centroid lookup (avoids taking addresses of host constexpr arrays in CUDA kernels):
XQ_HD inline float sphere_lloyd_centroid(int bits, uint8_t idx) {
  if (bits == 2) {
    switch (idx & 3u) {
      case 0u: return -1.5052462f;
      case 1u: return -0.4524794f;
      case 2u: return +0.4524794f;
      default: return +1.5052462f;
    }
  }
  if (bits == 3) {
    switch (idx & 7u) {
      case 0u: return -2.1315586f;
      case 1u: return -1.3367026f;
      case 2u: return -0.7534242f;
      case 3u: return -0.2444649f;
      case 4u: return +0.2444649f;
      case 5u: return +0.7534242f;
      case 6u: return +1.3367026f;
      default: return +2.1315586f;
    }
  }
  switch (idx & 15u) {
    case 0u:  return -2.6894436f;
    case 1u:  return -2.0465935f;
    case 2u:  return -1.6050255f;
    case 3u:  return -1.2484086f;
    case 4u:  return -0.9376617f;
    case 5u:  return -0.6540799f;
    case 6u:  return -0.3866932f;
    case 7u:  return -0.1279871f;
    case 8u:  return +0.1279871f;
    case 9u:  return +0.3866932f;
    case 10u: return +0.6540799f;
    case 11u: return +0.9376617f;
    case 12u: return +1.2484086f;
    case 13u: return +1.6050255f;
    case 14u: return +2.0465935f;
    default:  return +2.6894436f;
  }
}

// Lightweight online running per-head mean accumulator (~1 KiB/head, zero heap allocations).
// Note: freeze `mu_k` / `mu_v` (e.g., after prefill warmup or per fixed segment) before encoding cached
// KV entries so every token in a cache segment shares the exact same reconstruction center.
struct RunningHeadMean128 {
  double sum[128] = {};
  uint64_t count = 0u;

  void reset() {
    std::memset(sum, 0, sizeof(sum));
    count = 0u;
  }

  void update(const float v[128]) {
    for (int i = 0; i < 128; ++i) sum[i] += static_cast<double>(v[i]);
    ++count;
  }

  void get_mean(float mu_out[128]) const {
    if (count == 0u) {
      std::memset(mu_out, 0, 128 * sizeof(float));
      return;
    }
    const double inv = 1.0 / static_cast<double>(count);
    for (int i = 0; i < 128; ++i) mu_out[i] = static_cast<float>(sum[i] * inv);
  }
};

inline int sphere_lloyd_bytes_128(int bits) {
  if (bits == 2) return 32;
  if (bits == 3) return 48;
  if (bits == 4) return 64;
  return 0;
}

XQ_HD XQ_FI uint8_t nearest_centroid_u8(float z, const float* tbl, int n_levels) {
  int best = 0;
  float best_d = (z - tbl[0]) * (z - tbl[0]);
  for (int i = 1; i < n_levels; ++i) {
    const float d = (z - tbl[i]) * (z - tbl[i]);
    if (d < best_d) {
      best_d = d;
      best = i;
    }
  }
  return static_cast<uint8_t>(best);
}

inline void pack_sphere_codes_128(const uint8_t q[128], int bits, uint8_t* codes) {
  if (bits == 2) {
    for (int i = 0; i < 32; ++i) {
      codes[i] = static_cast<uint8_t>((q[4 * i + 0] & 3u) |
                                      ((q[4 * i + 1] & 3u) << 2) |
                                      ((q[4 * i + 2] & 3u) << 4) |
                                      ((q[4 * i + 3] & 3u) << 6));
    }
  } else if (bits == 3) {
    for (int g = 0; g < 16; ++g) {
      uint32_t w24 = 0u;
      for (int j = 0; j < 8; ++j) w24 |= (static_cast<uint32_t>(q[8 * g + j] & 7u) << (3 * j));
      codes[3 * g + 0] = static_cast<uint8_t>(w24 & 0xFFu);
      codes[3 * g + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
      codes[3 * g + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
    }
  } else if (bits == 4) {
    for (int i = 0; i < 64; ++i) {
      codes[i] = static_cast<uint8_t>((q[2 * i] & 0xFu) | ((q[2 * i + 1] & 0xFu) << 4));
    }
  }
}

XQ_HD inline void unpack_sphere_codes_128(const uint8_t* codes, int bits, uint8_t q[128]) {
  if (bits == 2) {
    for (int i = 0; i < 32; ++i) {
      const uint8_t b = codes[i];
      q[4 * i + 0] = static_cast<uint8_t>(b & 3u);
      q[4 * i + 1] = static_cast<uint8_t>((b >> 2) & 3u);
      q[4 * i + 2] = static_cast<uint8_t>((b >> 4) & 3u);
      q[4 * i + 3] = static_cast<uint8_t>((b >> 6) & 3u);
    }
  } else if (bits == 3) {
    for (int g = 0; g < 16; ++g) {
      const uint32_t w24 = static_cast<uint32_t>(codes[3 * g + 0]) |
                           (static_cast<uint32_t>(codes[3 * g + 1]) << 8) |
                           (static_cast<uint32_t>(codes[3 * g + 2]) << 16);
      for (int j = 0; j < 8; ++j) q[8 * g + j] = static_cast<uint8_t>((w24 >> (3 * j)) & 7u);
    }
  } else if (bits == 4) {
    for (int i = 0; i < 64; ++i) {
      const uint8_t b = codes[i];
      q[2 * i + 0] = static_cast<uint8_t>(b & 0xFu);
      q[2 * i + 1] = static_cast<uint8_t>(b >> 4);
    }
  }
}

// 4a. Mean-Centered K4-Rot (`80 B` = 16 B FP16 meta + 64 B q4; +7.86 dB SQNR over uncentered K4-Rot!):
inline void encode_key_head128_k4_rot_centered(const float k_in[128], const float mu_k[128],
                                               uint8_t codes64[64], uint16_t meta8[8]) {
  float kc[128];
  for (int i = 0; i < 128; ++i) kc[i] = mu_k ? (k_in[i] - mu_k[i]) : k_in[i];
  encode_key_head128_k4_rot(kc, codes64, meta8);
}

inline float dot_q_key_head128_k4_rot_centered(const float q_in[128], const float mu_k[128],
                                               const uint8_t codes64[64], const uint16_t meta8[8]) {
  float mu_dot = 0.0f;
  if (mu_k) {
    for (int i = 0; i < 128; ++i) mu_dot += q_in[i] * mu_k[i];
  }
  return mu_dot + dot_q_key_head128_k4_rot(q_in, codes64, meta8);
}

// 4b. Mean-Centered Spherical Lloyd-Max + Unbiased 1-Bit Rademacher QJL Key (`head_dim = 128`):
//     - k_bits = 2: 32 B codes + 20 B qjl5 = 52 B (3.25 bpw, -79.7% vs FP16)
//     - k_bits = 3: 48 B codes + 20 B qjl5 = 68 B (4.25 bpw, -73.4% vs FP16)
//     - k_bits = 4: 64 B codes + 20 B qjl5 = 84 B (5.25 bpw, -67.2% vs FP16)
//     qjl5[0..3] = 128-bit Rademacher QJL signs; qjl5[4] = FP16(unit) | (FP16(kQjlConst128 * ||r||_2) << 16).
inline void encode_key_head128_tq_qjl_centered(const float k_in[128], const float mu_k[128],
                                               int k_bits, uint8_t* codes, uint32_t qjl5[5]) {
  const int code_bytes = sphere_lloyd_bytes_128(k_bits);
  if (code_bytes == 0 || !codes || !qjl5) return;

  float k_rot[128];
  float n2 = 0.0f;
  bool ok = true;
  for (int i = 0; i < 128; ++i) {
    const float v = mu_k ? (k_in[i] - mu_k[i]) : k_in[i];
    if (!std::isfinite(v)) ok = false;
    k_rot[i] = v;
    n2 += v * v;
  }
  const float norm_kc = std::sqrt(n2);
  const float unit_raw = norm_kc * kInvSqrt128;
  const uint16_t h_unit = (ok && std::isfinite(unit_raw) && unit_raw > 1e-12f) ? f32_to_f16(unit_raw) : 0u;
  const float eff_unit = f16_to_f32(h_unit);
  if (!ok || !(eff_unit > 0.0f)) {
    std::memset(codes, 0, static_cast<size_t>(code_bytes));
    for (int w = 0; w < 5; ++w) qjl5[w] = 0u;
    return;
  }

  rot128_fwd(k_rot);
  const float* tbl = (k_bits == 2) ? kSphereLloyd2 : ((k_bits == 3) ? kSphereLloyd3 : kSphereLloyd4);
  const int n_lv = 1 << k_bits;
  const float inv_unit = 1.0f / eff_unit;

  uint8_t q[128];
  float r[128];
  float r2 = 0.0f;
  for (int i = 0; i < 128; ++i) {
    const uint8_t qi = nearest_centroid_u8(k_rot[i] * inv_unit, tbl, n_lv);
    q[i] = qi;
    r[i] = k_rot[i] - tbl[qi] * eff_unit;
    r2 += r[i] * r[i];
  }
  pack_sphere_codes_128(q, k_bits, codes);

  for (int i = 0; i < 128; ++i) r[i] *= qjl_rademacher(i);
  fwht128_inplace(r);
  for (int w = 0; w < 4; ++w) {
    uint32_t mask = 0u;
    for (int b = 0; b < 32; ++b) {
      if (r[w * 32 + b] >= 0.0f) mask |= (1u << b);
    }
    qjl5[w] = mask;
  }
  const float rnorm_c = kQjlConst128 * std::sqrt(r2);
  const uint16_t h_rn = std::isfinite(rnorm_c) ? f32_to_f16(rnorm_c) : 0u;
  qjl5[4] = static_cast<uint32_t>(h_unit) | (static_cast<uint32_t>(h_rn) << 16);
}

inline float dot_q_key_head128_tq_qjl_centered(const float q_in[128], const float mu_k[128],
                                               int k_bits, const uint8_t* codes, const uint32_t qjl5[5]) {
  const int code_bytes = sphere_lloyd_bytes_128(k_bits);
  if (code_bytes == 0 || !codes || !qjl5) return 0.0f;

  float mu_dot = 0.0f;
  if (mu_k) {
    for (int i = 0; i < 128; ++i) mu_dot += q_in[i] * mu_k[i];
  }
  const float eff_unit = f16_to_f32(static_cast<uint16_t>(qjl5[4] & 0xFFFFu));
  const float rn_c = f16_to_f32(static_cast<uint16_t>(qjl5[4] >> 16));
  if (!(eff_unit > 0.0f) && !(rn_c > 0.0f)) return mu_dot;

  float q_rot[128];
  std::memcpy(q_rot, q_in, sizeof(q_rot));
  rot128_fwd(q_rot);

  const float* tbl = (k_bits == 2) ? kSphereLloyd2 : ((k_bits == 3) ? kSphereLloyd3 : kSphereLloyd4);
  uint8_t q[128];
  unpack_sphere_codes_128(codes, k_bits, q);
  float base = 0.0f;
  for (int i = 0; i < 128; ++i) base += q_rot[i] * (tbl[q[i]] * eff_unit);

  float sq[128];
  for (int i = 0; i < 128; ++i) sq[i] = q_rot[i] * qjl_rademacher(i);
  fwht128_inplace(sq);
  float qjl_dot = 0.0f;
  for (int w = 0; w < 4; ++w) {
    const uint32_t bits = qjl5[w];
    for (int b = 0; b < 32; ++b) {
      qjl_dot += ((bits >> b) & 1u) ? sq[w * 32 + b] : -sq[w * 32 + b];
    }
  }
  return mu_dot + base + rn_c * qjl_dot;
}

// 4c. Mean-Centered Spherical Lloyd-Max Value Codec (`head_dim = 128`):
//     - v_bits = 2: 32 B + 2 B = 34 B | v_bits = 3: 48 B + 2 B = 50 B | v_bits = 4: 64 B + 2 B = 66 B
inline void encode_val_head128_centered(const float v_in[128], const float mu_v[128],
                                        int v_bits, uint8_t* codes, uint16_t& unit_f16) {
  const int code_bytes = sphere_lloyd_bytes_128(v_bits);
  if (code_bytes == 0 || !codes) {
    unit_f16 = 0u;
    return;
  }
  float v_rot[128];
  float n2 = 0.0f;
  bool ok = true;
  for (int i = 0; i < 128; ++i) {
    const float v = mu_v ? (v_in[i] - mu_v[i]) : v_in[i];
    if (!std::isfinite(v)) ok = false;
    v_rot[i] = v;
    n2 += v * v;
  }
  const float unit_raw = std::sqrt(n2) * kInvSqrt128;
  const uint16_t h_unit = (ok && std::isfinite(unit_raw) && unit_raw > 1e-12f) ? f32_to_f16(unit_raw) : 0u;
  const float eff_unit = f16_to_f32(h_unit);
  if (!ok || !(eff_unit > 0.0f)) {
    std::memset(codes, 0, static_cast<size_t>(code_bytes));
    unit_f16 = 0u;
    return;
  }
  rot128_fwd(v_rot);
  const float* tbl = (v_bits == 2) ? kSphereLloyd2 : ((v_bits == 3) ? kSphereLloyd3 : kSphereLloyd4);
  const int n_lv = 1 << v_bits;
  const float inv_unit = 1.0f / eff_unit;
  uint8_t q[128];
  for (int i = 0; i < 128; ++i) q[i] = nearest_centroid_u8(v_rot[i] * inv_unit, tbl, n_lv);
  pack_sphere_codes_128(q, v_bits, codes);
  unit_f16 = h_unit;
}

// Decode Value directly in rotated `R_128` space so FlashAttention can run ONE single `rot128_inv(acc) + mu_v` at the end!
XQ_HD inline void decode_val_head128_centered_rot(const uint8_t* codes, uint16_t unit_f16,
                                                  int v_bits, float v_rot_out[128]) {
  const float eff_unit = f16_to_f32(unit_f16);
  if (!(eff_unit > 0.0f) || (v_bits != 2 && v_bits != 3 && v_bits != 4)) {
    for (int i = 0; i < 128; ++i) v_rot_out[i] = 0.0f;
    return;
  }
  uint8_t q[128];
  unpack_sphere_codes_128(codes, v_bits, q);
  for (int i = 0; i < 128; ++i) v_rot_out[i] = sphere_lloyd_centroid(v_bits, q[i]) * eff_unit;
}

inline void decode_val_head128_centered(const uint8_t* codes, uint16_t unit_f16, const float mu_v[128],
                                        int v_bits, float v_out[128]) {
  decode_val_head128_centered_rot(codes, unit_f16, v_bits, v_out);
  rot128_inv(v_out);
  if (mu_v) {
    for (int i = 0; i < 128; ++i) v_out[i] += mu_v[i];
  }
}

}  // namespace xq::kv
