#pragma once
// xq/include/xq/xq_kv.h
// XQ-KV -- Asymmetric Low-Bit KV Cache Specification (head_dim = 128 & head_dim = 256):
//   1. Streaming Rotated Group-32 INT4 Keys (`head_dim = 128`, 80 B vs 256 B FP16 = -68.8% KV VRAM):
//        - Exact orthonormal R_128 FWHT + 4 x 32-elem asymmetric 4-bit groups (16 B FP16 min/scale + 64 B nibbles).
//   2. Unbiased NVFP4 + 1-Bit Rademacher QJL Keys (`head_dim = 128`: 92 B / `head_dim = 256`: 180 B):
//        - Orthonormal H_128 / H_256 WHT + NVFP4 (4.50 bpw) + 1-bit Rademacher QJL unbiased residual sketch.
//   3. Invariant: Queries `Q` are NEVER double-quantized to INT8/FP4 (`Exact FP32/FP16 Q x dequant(K)`).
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

}  // namespace xq::kv
