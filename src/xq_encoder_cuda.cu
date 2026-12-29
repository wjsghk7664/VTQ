// xq/src/xq_encoder_cuda.cu
// XQ v4.0 Multi-Architecture Turbo CUDA Encoder & Verification Suite
//   - 4-Warp/CTA In-Register Warp-Bitonic Open-Start Warp-Chained GPU Encoder
//     for VXQ v2.1 (Volta Quadpair) & ATXQ v2 (AdaPair-S8) across all 13 tiers (T0.5..T6.0 + T4.0-Fast)
//   - XQ-Forge v2 (`Beam=16, LA=4`) & XQ-Forge v4 (`Beam=32, LA=4/6`, top-3/lane warp-bitonic merge,
//     optional refined `d_init_sc` scales for exact Block-Coordinate-Descent) Causal Step-4 LDLQ-Viterbi GPU Encoders
//   - TXQ v1 Edge-Indexed W=16 Tail-Biting Pure-INT8 IH4 GPU Encoder (`xq_encode_txq_w16[_fisher]_cuda[_device]`:
//     100% SMEM-resident FP32 Viterbi, canonical LSB-first ring bitstream packing, all 6 tiers kS=3..8)
//   - High-throughput GPU Encoders for BXQ-MXFP4 (de={0,-1,-2}), BXQ-FP4 (NVFP4 H-MultiScale 4/6/5/3/2.5),
//     & BXQ-FP6-E2M3
//   - Clean C ABI exports (`libxq_enc.so` / `xq_enc.dll`)
//   - Compile with `-DXQ_ENC_MAIN=1` to run full GPU encode + 0.0e+00 decode parity across
//     all 13 VXQ, 13 ATXQ, 6 TXQ (incl. production dp4a/imma kernels), ForgeV2, ForgeV4,
//     BXQ-MXFP4/FP4/FP6, and fail-closed edge cases!
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq.h"
#include "xq/txq_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <vector>

namespace xq::cuda_enc {

template <int TIER_IDX>
__device__ __forceinline__ constexpr float tier_rms_div_ce() {
  constexpr float kRmsDiv[13] = {
      6.30f,  6.30f,  6.30f,  6.30f,   // T0.5..T2.0 (Q2, f=0)
      6.48f,                           // T2.5 (Q2, f=1, dl=6)
      9.52f,                           // T3.0 (Q4, f=1, dl=8)
      7.56f,                           // T3.5 (Q2, f=2, dl=4)
      8.64f,                           // T4.0 (Q4, f=2, dl=4)
      12.32f,                          // T4.5 (Q4, f=3, dl=4)
      12.32f,                          // T5.0 (Q4, f=3, dl=4)
      24.00f,                          // T5.5 (Q2, f=4, sc=3, dl=4)
      28.80f,                          // T6.0 (Q4, f=4, sc=3, dl=4)
      7.56f,                           // T4.0-Fast (Q2, f=2, dl=4)
  };
  return kRmsDiv[TIER_IDX];
}

template <int TIER_IDX>
__device__ __forceinline__ constexpr float tier_amax_div_ce() {
  constexpr float kAmaxDiv[13] = {
      0.00f,  0.00f,  0.00f,  0.00f,   // T0.5..T2.0 (RMS-optimal)
      0.00f,                           // T2.5
      22.50f,                          // T3.0 (Q4 Irwin-Hall reachable tail ~22.5; prevents massive-activation clipping!)
      19.95f,                          // T3.5
      23.50f,                          // T4.0 (Q4 Irwin-Hall reachable tail ~23.5)
      29.00f,                          // T4.5
      32.00f,                          // T5.0
      66.00f,                          // T5.5
      86.40f,                          // T6.0
      19.95f,                          // T4.0-Fast
  };
  return kAmaxDiv[TIER_IDX];
}

// ============================================================================================================
// In-Register Warp FWHT (Bit-Exact with xq::rot128_2x64_fwd & xq::rot128_fwd)
// ============================================================================================================

__device__ __forceinline__ void rot128_2x64_in_reg_f32(float& v0, float& v1, float& v2, float& v3, int lane) {
  const int sub16 = lane & 15;
  const uint32_t sm = (sign64_word(sub16 >> 3) >> ((sub16 & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 8; mask <<= 1) {
    const bool hi = (sub16 & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= kInvSqrt64;
  v1 *= kInvSqrt64;
  v2 *= kInvSqrt64;
  v3 *= kInvSqrt64;
}

__device__ __forceinline__ void rot128_in_reg_f32(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

// ============================================================================================================
// Zero-SMEM Warp-Level Batcher Bitonic Sort & Top-32 Merge (Registers Only!)
// ============================================================================================================

__device__ __forceinline__ void warp_bitonic_sort_32(float& key, uint32_t& val, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) == 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float ok = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
      const bool lo = ((lane & stride) == 0);
      const bool swap = (dir == lo) ? (ok < key || (ok == key && ov < val))
                                    : (ok > key || (ok == key && ov > val));
      if (swap) {
        key = ok;
        val = ov;
      }
    }
  }
}

__device__ __forceinline__ void warp_merge_top32(float& k0, uint32_t& m0, float k1, uint32_t m1, int lane) {
  const float rk1 = __shfl_sync(0xFFFFFFFFu, k1, 31 - lane);
  const uint32_t rm1 = __shfl_sync(0xFFFFFFFFu, m1, 31 - lane);
  if (rk1 < k0 || (rk1 == k0 && rm1 < m0)) {
    k0 = rk1;
    m0 = rm1;
  }
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const float ok = __shfl_xor_sync(0xFFFFFFFFu, k0, stride);
    const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, m0, stride);
    const bool lo = ((lane & stride) == 0);
    const bool swap = lo ? (ok < k0 || (ok == k0 && ov < m0))
                         : (ok > k0 || (ok == k0 && ov > m0));
    if (swap) {
      k0 = ok;
      m0 = ov;
    }
  }
}

// ============================================================================================================
// Integer-Normalized Fast Step Evaluator (Zero `unit` Multiplies Inside Inner Viterbi Loop!)
//   Expects pre-scaled targets `y_k = target_k / unit`. Returns squared error in unit^2 coordinates.
// ============================================================================================================

template <int TIER_IDX>
__device__ __forceinline__ float eval_step_norm_fast(uint32_t st_raw, uint32_t k0m, uint32_t k1m,
                                                     float y0, float y1, float y2, float y3) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  uint32_t ev = st_raw;
  if constexpr (sp.L == 16) ev = st_raw | (st_raw << 16);
  else if constexpr (sp.L == 24) ev = st_raw | ((st_raw & 0xFFu) << 24);

  uint32_t cv;
  if constexpr (sp.coarse == CoarseKind::Q2) {
    const uint32_t A = ev * k0m;
    cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  } else {
    const uint32_t A = ev * k0m;
    const uint32_t B = ev * k1m;
    const uint32_t qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
    cv = qA + qB;
  }

  constexpr float cmid = (sp.coarse == CoarseKind::Q2) ? 15.0f : 30.0f;
  constexpr float sc_f = static_cast<float>(sp.sc);
  const float c0 = (static_cast<float>(cv & 0xFFu) - cmid) * sc_f;
  const float c1 = (static_cast<float>((cv >> 8) & 0xFFu) - cmid) * sc_f;
  const float c2 = (static_cast<float>((cv >> 16) & 0xFFu) - cmid) * sc_f;
  const float c3 = (static_cast<float>((cv >> 24) & 0xFFu) - cmid) * sc_f;

  if constexpr (sp.f_bits == 0) {
    const float d0 = c0 - y0, d1 = c1 - y1, d2 = c2 - y2, d3 = c3 - y3;
    return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
  } else {
    constexpr int f_max = (1 << sp.f_bits) - 1;
    constexpr float f_ctr = 0.5f * static_cast<float>(f_max);
    constexpr float dl = static_cast<float>(sp.delta);
    constexpr float inv_dl = 1.0f / dl;
    auto err1 = [&](float c, float y) -> float {
      const float r = y - c;
      int fi = __float2int_rn(fmaf(r, inv_dl, f_ctr));
      fi = fi < 0 ? 0 : (fi > f_max ? f_max : fi);
      const float d = fmaf(dl, static_cast<float>(fi) - f_ctr, -r);
      return d * d;
    };
    return err1(c0, y0) + err1(c1, y1) + err1(c2, y2) + err1(c3, y3);
  }
}

template <int TIER_IDX>
__device__ __forceinline__ void eval_step_reconstruct(uint32_t st_raw, int phase,
                                                      float y0, float y1, float y2, float y3,
                                                      uint8_t f_out[4], float qint_out[4]) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  uint32_t ev = st_raw;
  if constexpr (sp.L == 16) ev = st_raw | (st_raw << 16);
  else if constexpr (sp.L == 24) ev = st_raw | ((st_raw & 0xFFu) << 24);

  const uint32_t cv = (sp.coarse == CoarseKind::Q2) ? decode_coarse_q2(ev, phase) : decode_coarse_q4(ev, phase);
  constexpr float cmid = (sp.coarse == CoarseKind::Q2) ? 15.0f : 30.0f;
  constexpr float sc_f = static_cast<float>(sp.sc);
  const float c[4] = {
      (static_cast<float>(cv & 0xFFu) - cmid) * sc_f,
      (static_cast<float>((cv >> 8) & 0xFFu) - cmid) * sc_f,
      (static_cast<float>((cv >> 16) & 0xFFu) - cmid) * sc_f,
      (static_cast<float>((cv >> 24) & 0xFFu) - cmid) * sc_f,
  };
  if constexpr (sp.f_bits == 0) {
    (void)y0; (void)y1; (void)y2; (void)y3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      f_out[k] = 0u;
      qint_out[k] = c[k];
    }
  } else {
    const float y[4] = {y0, y1, y2, y3};
    constexpr int f_max = (1 << sp.f_bits) - 1;
    constexpr float f_ctr = 0.5f * static_cast<float>(f_max);
    constexpr float dl = static_cast<float>(sp.delta);
    constexpr float inv_dl = 1.0f / dl;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int fi = __float2int_rn(fmaf(y[k] - c[k], inv_dl, f_ctr));
      fi = fi < 0 ? 0 : (fi > f_max ? f_max : fi);
      f_out[k] = static_cast<uint8_t>(fi);
      qint_out[k] = fmaf(dl, static_cast<float>(fi) - f_ctr, c[k]);
    }
  }
}

__device__ __forceinline__ void pack_qtr_coarse_dev(const uint8_t s[8], int kS_c, uint8_t* dst) {
  if (kS_c == 8) {
    for (int i = 0; i < 8; ++i) dst[i] = s[i];
  } else if (kS_c == 4) {
    for (int i = 0; i < 4; ++i) dst[i] = static_cast<uint8_t>(((s[2 * i] & 0xFu) << 4) | (s[2 * i + 1] & 0xFu));
  } else if (kS_c == 2) {
    dst[0] = static_cast<uint8_t>(((s[0] & 3u) << 6) | ((s[1] & 3u) << 4) | ((s[2] & 3u) << 2) | (s[3] & 3u));
    dst[1] = static_cast<uint8_t>(((s[4] & 3u) << 6) | ((s[5] & 3u) << 4) | ((s[6] & 3u) << 2) | (s[7] & 3u));
  } else {
    uint64_t v = 0ull;
    for (int i = 0; i < 8; ++i) v = (v << 6) | (static_cast<uint64_t>(s[i]) & 63ull);
    for (int i = 0; i < 6; ++i) dst[i] = static_cast<uint8_t>((v >> (40 - 8 * i)) & 0xFFull);
  }
}

__device__ __forceinline__ void pack_qtr_fine_dev(const uint8_t f[8][4], int f_bits, uint8_t* dst) {
  if (f_bits == 0) return;
  auto pack4 = [&](int st) -> uint32_t {
    return static_cast<uint32_t>(f[st][0]) | (static_cast<uint32_t>(f[st][1]) << 8) |
           (static_cast<uint32_t>(f[st][2]) << 16) | (static_cast<uint32_t>(f[st][3]) << 24);
  };
  if (f_bits == 1) {
    uint32_t u0 = 0u;
    for (int st = 0; st < 8; ++st) u0 |= pack4(st) << st;
    wr_u32_le(dst, u0);
  } else if (f_bits == 2) {
    uint32_t w[2] = {0u, 0u};
    for (int st = 0; st < 8; ++st) w[st >> 2] |= pack4(st) << (2 * (st & 3));
    wr_u32_le(dst, w[0]);
    wr_u32_le(dst + 4, w[1]);
  } else if (f_bits == 3) {
    uint32_t u0 = pack4(0) | (pack4(1) << 3);
    uint32_t u1 = pack4(2) | (pack4(3) << 3);
    uint32_t u2 = pack4(4) | (pack4(5) << 3);
    const uint32_t f6 = pack4(6), f7 = pack4(7);
    u0 |= (f6 & 0x03030303u) << 6;
    u1 |= (f6 & 0x04040404u) << 4;
    u1 |= (f7 & 0x01010101u) << 7;
    u2 |= (f7 & 0x06060606u) << 5;
    wr_u32_le(dst, u0);
    wr_u32_le(dst + 4, u1);
    wr_u32_le(dst + 8, u2);
  } else {
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    for (int st = 0; st < 8; ++st) w[st >> 1] |= pack4(st) << (4 * (st & 1));
    for (int i = 0; i < 4; ++i) wr_u32_le(dst + 4 * i, w[i]);
  }
}

// ============================================================================================================
// Turbo 1-Pass RMS+AMAX Adaptive 4-Warp/CTA In-Register Warp-Bitonic Open-Start GPU Encoder
//   - 1 Warp = 1 x 128-element block; 4 Warps/CTA -> 0 B stack frame, 0 spills, 40-54 regs, 0 CTA barriers!
//   - For n_br >= 32 (T1.5..T6.0 + T4.0-Fast): Beam-16 with kSubLanes=2 (140-370+ MW/s on V100!)
//   - For n_br <= 16 (T0.5, T1.0): Beam-32 with kSubLanes=1 (500+ MW/s on V100!)
//   - Block-adaptive unit = max(rms / rms_div, amax / amax_div) eliminates tail clipping in 1 single pass!
// ============================================================================================================

inline constexpr int kWarpsPerCta = 4;

template <int TIER_IDX>
__global__ void __launch_bounds__(128, 6) k_encode_trellis_blocks128_t(
    const float* __restrict__ W, int n_blocks, int family_id,
    int scale_mode, const float* __restrict__ row_scales, int nb_per_row, int rot_in,
    uint8_t* __restrict__ out_blocks) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  constexpr int kS = sp.kS_c;
  constexpr int n_br = 1 << kS;
  constexpr uint32_t mask = (sp.L < 32) ? ((1u << sp.L) - 1u) : 0xFFFFFFFFu;
  constexpr int kWin = sp.L / kS;  // 8 for T0.5/T1.0, 4 for T1.5..T6.0
  constexpr int kBeam = (n_br >= 32) ? 16 : 32;
  constexpr int kSubLanes = 32 / kBeam;
  constexpr int kChunk = (n_br >= kSubLanes) ? (n_br / kSubLanes) : 1;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk_id = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp;
  if (blk_id >= n_blocks) return;

  const ScaleMode sm_mode = static_cast<ScaleMode>(scale_mode);
  const int bb = (family_id == 0) ? vxq::block_bytes_128(TIER_IDX, sm_mode)
                                  : atxq::block_bytes_128(TIER_IDX, sm_mode);

  // Per-warp SMEM (~2.2 KB/warp -> ~8.8 KB/CTA -> high SM occupancy, 0 B stack frame!)
  __shared__ float sm_t[kWarpsPerCta][128];
  __shared__ float sm_y[kWarpsPerCta][128];
  __shared__ uint8_t sm_prev[kWarpsPerCta][32][kBeam];
  __shared__ uint8_t sm_sym[kWarpsPerCta][32][kBeam];
  __shared__ uint8_t sm_path[kWarpsPerCta][32];
  __shared__ uint8_t sm_f[kWarpsPerCta][32][4];

  float* stgt = sm_t[warp];
  float* sy = sm_y[warp];
  auto& s_prev = sm_prev[warp];
  auto& s_sym = sm_sym[warp];

  // 1. Load 128 floats coalesced (float4 per lane) + in-register FWHT rotation!
  const float4 v = __ldg(reinterpret_cast<const float4*>(W + static_cast<size_t>(blk_id) * 128 + lane * 4));
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  if (rot_in == 64) rot128_2x64_in_reg_f32(v0, v1, v2, v3, lane);
  else if (rot_in == 128) rot128_in_reg_f32(v0, v1, v2, v3, lane);

  // Compute block RMS and AMAX in warp registers
  float lsq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lsq += __shfl_xor_sync(0xFFFFFFFFu, lsq, off);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const float rms = sqrtf(lsq * (1.0f / 128.0f));

  uint8_t* dst = out_blocks + static_cast<size_t>(blk_id) * bb;
  const bool finite_ok = isfinite(rms) && isfinite(amax);
  const bool is_row_sc = (sm_mode == ScaleMode::RowF32);
  const float rs_val = is_row_sc ? (row_scales != nullptr ? __ldg(row_scales + (blk_id / nb_per_row)) : 1.0f) : 0.0f;

  // Only take the zero-byte shortcut when the effective decoder scale is zero (never under positive RowF32 scale!).
  if (!is_row_sc) {
    if (!finite_ok || !(rms > 1e-12f)) {
      for (int i = lane; i < bb; i += 32) dst[i] = 0u;
      return;
    }
  } else {
    if (!isfinite(rs_val) || !(rs_val > 0.0f)) {
      for (int i = lane; i < bb; i += 32) dst[i] = 0u;
      return;
    }
    if (!finite_ok) {
      v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
    }
  }

  // Compute block-adaptive optimal unit in 1 pass (or fixed positive RowF32 scale)
  constexpr float kAmaxDiv = tier_amax_div_ce<TIER_IDX>();
  float unit = 1.0f;
  if (is_row_sc) {
    unit = rs_val;
  } else {
    unit = rms / tier_rms_div_ce<TIER_IDX>();
    if constexpr (kAmaxDiv > 0.0f) unit = fmaxf(unit, amax / kAmaxDiv);
  }
  const float inv_unit = 1.0f / unit;

  // Permute rotated floats directly into step order `stgt[step * 4 + k]` & pre-scale `sy`!
  int step_id;
  if (family_id == 0) {
    const int hi = lane >> 4;
    const int q = (lane >> 2) & 3;
    const int st = (hi << 2) | (lane & 3);
    step_id = (q << 3) | st;
  } else {
    const int q = lane & 3;
    const int st = lane >> 2;
    step_id = (q << 3) | st;
  }
  stgt[step_id * 4 + 0] = v0;
  stgt[step_id * 4 + 1] = v1;
  stgt[step_id * 4 + 2] = v2;
  stgt[step_id * 4 + 3] = v3;
  sy[step_id * 4 + 0] = v0 * inv_unit;
  sy[step_id * 4 + 1] = v1 * inv_unit;
  sy[step_id * 4 + 2] = v2 * inv_unit;
  sy[step_id * 4 + 3] = v3 * inv_unit;
  __syncwarp();

  const int parent_id = lane / kSubLanes;
  const int sub_id = lane % kSubLanes;
  uint32_t b_state = 0u;
  float b_cost = (lane == 0) ? 0.0f : 1e30f;

  // 2. Single-pass zero-SMEM Warp-Bitonic Beam Viterbi!
  for (int t = 0; t < 32; ++t) {
    const int phase = t & 3;
    const uint32_t k0m = k0_const(phase);
    const uint32_t k1m = k1_const(phase);
    const float y0 = sy[t * 4 + 0];
    const float y1 = sy[t * 4 + 1];
    const float y2 = sy[t * 4 + 2];
    const float y3 = sy[t * 4 + 3];

    if (t == 0) {
      float k0 = 1e30f;
      uint32_t m0 = 0u;
      if constexpr (n_br <= 32) {
        if (lane < n_br) {
          const uint32_t sym = static_cast<uint32_t>(lane);
          k0 = eval_step_norm_fast<TIER_IDX>(sym & mask, k0m, k1m, y0, y1, y2, y3);
          m0 = sym;
        }
        warp_bitonic_sort_32(k0, m0, lane);
      } else {
        float k1 = 1e30f;
        uint32_t m1 = 0u;
        constexpr int kPerLane = n_br / 32;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
          const uint32_t sym = static_cast<uint32_t>(lane * kPerLane + i);
          const float e = eval_step_norm_fast<TIER_IDX>(sym & mask, k0m, k1m, y0, y1, y2, y3);
          if (e < k0) { k1 = k0; m1 = m0; k0 = e; m0 = sym; }
          else if (e < k1) { k1 = e; m1 = sym; }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);
      }
      b_cost = (lane < kBeam) ? k0 : 1e30f;
      b_state = (m0 & 0xFFu) & mask;
      if (lane < kBeam) {
        s_prev[0][lane] = 0u;
        s_sym[0][lane] = static_cast<uint8_t>(m0 & 0xFFu);
      }
    } else {
      const uint32_t p_state = (kSubLanes == 1) ? b_state : __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
      const float p_cost = (kSubLanes == 1) ? b_cost : __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);
      float k0 = 1e30f, k1 = 1e30f;
      uint32_t m0 = 0u, m1 = 0u;
      if (p_cost < 1e29f) {
        const uint32_t base_s = p_state << kS;
        const uint32_t p_hi = static_cast<uint32_t>(parent_id) << 8;
        const uint32_t sb = static_cast<uint32_t>(sub_id * kChunk);
        const uint32_t se = sb + static_cast<uint32_t>(kChunk);
        for (uint32_t sym = sb; sym < se; ++sym) {
          const float tot = p_cost + eval_step_norm_fast<TIER_IDX>((base_s | sym) & mask, k0m, k1m, y0, y1, y2, y3);
          if (tot < k0) {
            k1 = k0; m1 = m0;
            k0 = tot; m0 = p_hi | sym;
          } else if (tot < k1) {
            k1 = tot; m1 = p_hi | sym;
          }
        }
      }
      warp_bitonic_sort_32(k0, m0, lane);
      warp_bitonic_sort_32(k1, m1, lane);
      warp_merge_top32(k0, m0, k1, m1, lane);

      const int parent = static_cast<int>(m0 >> 8);
      const uint32_t sym = m0 & 0xFFu;
      const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent);
      b_state = ((ps << kS) | sym) & mask;
      b_cost = (lane < kBeam) ? k0 : 1e30f;
      if (lane < kBeam) {
        s_prev[t][lane] = static_cast<uint8_t>(parent);
        s_sym[t][lane] = static_cast<uint8_t>(sym);
      }
    }
  }

  // 3. Backtrack winning path in O(32), then all 32 lanes reconstruct fine codes + optimal post-scale `d_opt`!
  if (lane == 0) {
    int cur = 0;
    for (int t = 31; t >= 0; --t) {
      sm_path[warp][t] = s_sym[t][cur];
      cur = static_cast<int>(s_prev[t][cur]);
    }
  }
  __syncwarp();

  uint32_t my_state = 0u;
  const int w0 = (lane >= kWin) ? (lane - (kWin - 1)) : 0;
  for (int s = w0; s <= lane; ++s) {
    my_state = ((my_state << kS) | static_cast<uint32_t>(sm_path[warp][s])) & mask;
  }

  uint8_t f4[4];
  float qi4[4];
  eval_step_reconstruct<TIER_IDX>(my_state, lane & 7,
                                  sy[lane * 4 + 0], sy[lane * 4 + 1], sy[lane * 4 + 2], sy[lane * 4 + 3],
                                  f4, qi4);
  sm_f[warp][lane][0] = f4[0];
  sm_f[warp][lane][1] = f4[1];
  sm_f[warp][lane][2] = f4[2];
  sm_f[warp][lane][3] = f4[3];

  const float t0 = stgt[lane * 4 + 0], t1 = stgt[lane * 4 + 1], t2 = stgt[lane * 4 + 2], t3 = stgt[lane * 4 + 3];
  float num = fmaf(t0, qi4[0], fmaf(t1, qi4[1], fmaf(t2, qi4[2], t3 * qi4[3])));
  float den = fmaf(qi4[0], qi4[0], fmaf(qi4[1], qi4[1], fmaf(qi4[2], qi4[2], qi4[3] * qi4[3])));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
  }
  float best_d = is_row_sc ? unit : (num / (den + 1e-30f));
  if (!isfinite(best_d)) best_d = 0.0f;
  best_d = fminf(fmaxf(best_d, -65504.0f), 65504.0f);
  __syncwarp();

  // 4. Write canonical block (4 lanes pack 4 quarters in parallel, lane 0 writes FP16 scale!)
  uint8_t* pay = dst;
  if (sm_mode == ScaleMode::Blk128F16) {
    if (lane == 0) wr_u16_le(dst, f32_to_f16(best_d));
    pay = dst + 2;
  }
  if (lane < 4) {
    const int q = lane;
    uint8_t* qp = pay + q * sp.qtr_bytes;
    uint8_t sq[8];
    for (int st = 0; st < 8; ++st) sq[st] = sm_path[warp][8 * q + st];
    pack_qtr_coarse_dev(sq, kS, qp);
    uint8_t fq[8][4];
    for (int st = 0; st < 8; ++st)
      for (int k = 0; k < 4; ++k) fq[st][k] = sm_f[warp][8 * q + st][k];
    pack_qtr_fine_dev(fq, sp.f_bits, qp + sp.qtr_coarse_b);
  }
}

static void launch_encode_trellis_tier(int tier_idx, const float* d_W, int n_blocks, int family_id,
                                       int scale_mode, const float* d_rs, int nb, int rot_in, uint8_t* d_out) {
  const int grid = (n_blocks + kWarpsPerCta - 1) / kWarpsPerCta;
  const int threads = kWarpsPerCta * 32;
  switch (tier_idx) {
    case  0: k_encode_trellis_blocks128_t< 0><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  1: k_encode_trellis_blocks128_t< 1><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  2: k_encode_trellis_blocks128_t< 2><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  3: k_encode_trellis_blocks128_t< 3><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  4: k_encode_trellis_blocks128_t< 4><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  5: k_encode_trellis_blocks128_t< 5><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  6: k_encode_trellis_blocks128_t< 6><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  7: k_encode_trellis_blocks128_t< 7><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  8: k_encode_trellis_blocks128_t< 8><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case  9: k_encode_trellis_blocks128_t< 9><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case 10: k_encode_trellis_blocks128_t<10><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    case 11: k_encode_trellis_blocks128_t<11><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
    default: k_encode_trellis_blocks128_t<12><<<grid, threads>>>(d_W, n_blocks, family_id, scale_mode, d_rs, nb, rot_in, d_out); break;
  }
}

// ============================================================================================================
// XQ-Forge v2: Exact In-Block 128-Col Causal Step-4 Sliding-Window Lookahead-4 LDLQ-Viterbi GPU Encoder
//   - Exact 4x4 quadratic Hessian metric M4[32, 10] + causal Step-4 error diffusion G_upd[128, 128]
//   - 1-pass exact coordinate fine-index polish under M4 on commit
//   - Multi-scale grid search (`n_scales` in {1, 3, 5}) evaluated under exact global Schur objective
//   - Optionally writes canonical packed Blk128F16 bytes (`out_blocks != nullptr`) ready for +0 B joint healing
// ============================================================================================================

template <int TIER_IDX>
__device__ __forceinline__ float eval_step_quad_err_only(
    uint32_t st_raw, int phase, float d, float inv_d,
    float w0, float w1, float w2, float w3,
    const float* __restrict__ mp) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  uint32_t ev = st_raw;
  if constexpr (sp.L == 16) ev = st_raw | (st_raw << 16);
  else if constexpr (sp.L == 24) ev = st_raw | ((st_raw & 0xFFu) << 24);
  const uint32_t cv = (sp.coarse == CoarseKind::Q2) ? decode_coarse_q2(ev, phase) : decode_coarse_q4(ev, phase);
  constexpr int cmid = (sp.coarse == CoarseKind::Q2) ? 15 : 30;
  constexpr int sc_i = sp.sc;
  const float ws[4] = {w0, w1, w2, w3};
  float e[4];
  if constexpr (sp.f_bits == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qi = (static_cast<int>((cv >> (8 * k)) & 0xFFu) - cmid) * sc_i;
      e[k] = static_cast<float>(qi) * d - ws[k];
    }
  } else {
    constexpr int fmax = (1 << sp.f_bits) - 1;
    constexpr int dl = sp.delta;
    constexpr int half_dl_fmax = (dl * fmax) >> 1;
    constexpr float inv_dl = 1.0f / static_cast<float>(dl);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int ck = (static_cast<int>((cv >> (8 * k)) & 0xFFu) - cmid) * sc_i;
      int f = __float2int_rn((ws[k] * inv_d - static_cast<float>(ck)) * inv_dl + 0.5f * static_cast<float>(fmax));
      f = f < 0 ? 0 : (f > fmax ? fmax : f);
      const int qi = ck + dl * f - half_dl_fmax;
      e[k] = static_cast<float>(qi) * d - ws[k];
    }
  }
  return __ldg(mp + 0) * e[0] * e[0] + __ldg(mp + 1) * e[1] * e[1] +
         __ldg(mp + 2) * e[2] * e[2] + __ldg(mp + 3) * e[3] * e[3] +
         __ldg(mp + 4) * e[0] * e[1] + __ldg(mp + 5) * e[0] * e[2] +
         __ldg(mp + 6) * e[0] * e[3] + __ldg(mp + 7) * e[1] * e[2] +
         __ldg(mp + 8) * e[1] * e[3] + __ldg(mp + 9) * e[2] * e[3];
}

template <int TIER_IDX, bool POLISH_FINE = false>
__device__ __forceinline__ void eval_step_quad_v2(
    uint32_t st_raw, int phase, float d, float inv_d,
    float w0, float w1, float w2, float w3,
    const float* __restrict__ mp,
    float& err_out, int16_t qi_out[4], uint8_t fi_out[4]) {
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  uint32_t ev = st_raw;
  if constexpr (sp.L == 16) ev = st_raw | (st_raw << 16);
  else if constexpr (sp.L == 24) ev = st_raw | ((st_raw & 0xFFu) << 24);
  const uint32_t cv = (sp.coarse == CoarseKind::Q2) ? decode_coarse_q2(ev, phase) : decode_coarse_q4(ev, phase);
  constexpr int cmid = (sp.coarse == CoarseKind::Q2) ? 15 : 30;
  constexpr int sc_i = sp.sc;
  const float ws[4] = {w0, w1, w2, w3};
  float e[4];
  auto qcost = [&](const float er[4]) -> float {
    return __ldg(mp + 0) * er[0] * er[0] + __ldg(mp + 1) * er[1] * er[1] +
           __ldg(mp + 2) * er[2] * er[2] + __ldg(mp + 3) * er[3] * er[3] +
           __ldg(mp + 4) * er[0] * er[1] + __ldg(mp + 5) * er[0] * er[2] +
           __ldg(mp + 6) * er[0] * er[3] + __ldg(mp + 7) * er[1] * er[2] +
           __ldg(mp + 8) * er[1] * er[3] + __ldg(mp + 9) * er[2] * er[3];
  };

  if constexpr (sp.f_bits == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qi = (static_cast<int>((cv >> (8 * k)) & 0xFFu) - cmid) * sc_i;
      qi_out[k] = static_cast<int16_t>(qi);
      fi_out[k] = 0u;
      e[k] = static_cast<float>(qi) * d - ws[k];
    }
  } else {
    constexpr int fmax = (1 << sp.f_bits) - 1;
    constexpr int dl = sp.delta;
    constexpr int half_dl_fmax = (dl * fmax) >> 1;
    constexpr float inv_dl = 1.0f / static_cast<float>(dl);
    int fi[4], cki[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int ck = (static_cast<int>((cv >> (8 * k)) & 0xFFu) - cmid) * sc_i;
      cki[k] = ck;
      int f = __float2int_rn((ws[k] * inv_d - static_cast<float>(ck)) * inv_dl + 0.5f * static_cast<float>(fmax));
      f = f < 0 ? 0 : (f > fmax ? fmax : f);
      fi[k] = f;
      const int qi = ck + dl * f - half_dl_fmax;
      qi_out[k] = static_cast<int16_t>(qi);
      fi_out[k] = static_cast<uint8_t>(f);
      e[k] = static_cast<float>(qi) * d - ws[k];
    }
    if constexpr (POLISH_FINE) {
      float cur_c = qcost(e);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int f0 = fi[k];
#pragma unroll
        for (int df = -1; df <= 1; df += 2) {
          const int fn = f0 + df;
          if (fn >= 0 && fn <= fmax) {
            const float old_ek = e[k];
            const int qn = cki[k] + dl * fn - half_dl_fmax;
            e[k] = static_cast<float>(qn) * d - ws[k];
            const float nc = qcost(e);
            if (nc < cur_c) {
              cur_c = nc;
              fi[k] = fn;
              fi_out[k] = static_cast<uint8_t>(fn);
              qi_out[k] = static_cast<int16_t>(qn);
            } else {
              e[k] = old_ek;
            }
          }
        }
      }
      err_out = cur_c;
      return;
    }
  }
  err_out = qcost(e);
}

template <int TIER_IDX, int LOOKAHEAD = 4>
__global__ void __launch_bounds__(128, 4) k_xq_block128_causal_ldlq(
    const float* __restrict__ W_blk,     // [M, 128] in canonical step order
    const float* __restrict__ M4_all,    // [32, 10]
    const float* __restrict__ G_upd,     // [128, 128]
    const float* __restrict__ h_diag,    // [128]
    int M, int n_scales,
    float* __restrict__ Q_int_out,       // [M, 128] exact integer codes as float (optional)
    float* __restrict__ d_out,           // [M] exact FP16-rounded block scale (optional)
    float* __restrict__ Q_out,           // [M, 128] Q_int_out * d_out (optional)
    uint8_t* __restrict__ out_blocks) {  // [M, bb] canonical Blk128F16 bytes (optional)
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  constexpr int kS = sp.kS_c;
  constexpr int n_br = 1 << kS;
  constexpr uint32_t mask = (sp.L < 32) ? ((1u << sp.L) - 1u) : 0xFFFFFFFFu;
  constexpr int kBeam = 16;
  constexpr int bb = 2 + 4 * sp.qtr_bytes;

  const uint32_t warp_u = blockIdx.x * 4u + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int w_loc = (static_cast<int>(threadIdx.x) >> 5) & 3;
  if (warp_u >= static_cast<uint32_t>(M)) return;
  const int warp = static_cast<int>(warp_u);

  __shared__ float   sm_W[4][128];
  __shared__ int16_t sm_Qtrial[4][128];
  __shared__ int16_t sm_Qbest[4][128];
  __shared__ uint8_t sm_prev[4][LOOKAHEAD][kBeam];
  __shared__ uint8_t sm_sym[4][LOOKAHEAD][kBeam];
  __shared__ uint8_t sm_sym_trial[4][32];
  __shared__ uint8_t sm_sym_best[4][32];
  __shared__ uint8_t sm_f_trial[4][32][4];
  __shared__ uint8_t sm_f_best[4][32][4];

  const float* W_row = W_blk + static_cast<size_t>(warp) * 128;

  float h_w2 = 0.0f, h_sum = 0.0f, amax = 0.0f;
  bool all_fin = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = lane + i * 32;
    const float wv = W_row[j];
    const float hv = h_diag[j];
    if (!isfinite(wv) || !isfinite(hv)) all_fin = false;
    h_w2 += hv * wv * wv;
    h_sum += hv;
    amax = fmaxf(amax, fabsf(wv));
  }
  const bool row_ok = (__all_sync(0xFFFFFFFFu, all_fin) != 0);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    h_w2 += __shfl_xor_sync(0xFFFFFFFFu, h_w2, off);
    h_sum += __shfl_xor_sync(0xFFFFFFFFu, h_sum, off);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const float h_rms = sqrtf(h_w2 / fmaxf(h_sum, 1e-30f));
  constexpr float kRmsDiv = tier_rms_div_ce<TIER_IDX>();
  constexpr float kAmaxDiv = tier_amax_div_ce<TIER_IDX>();
  const float d_amax = (kAmaxDiv > 0.0f) ? (amax / kAmaxDiv) : 0.0f;
  const float d_base = fmaxf(h_rms / kRmsDiv, d_amax);
  if (!row_ok || !(d_base > 1e-12f) || !isfinite(d_base)) {
    if (d_out && lane == 0) d_out[warp] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + i * 32;
      if (Q_int_out) Q_int_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
      if (Q_out) Q_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
    }
    if (out_blocks) {
      uint8_t* dst = out_blocks + static_cast<size_t>(warp) * bb;
      for (int i = lane; i < bb; i += 32) dst[i] = 0u;
    }
    return;
  }

  static constexpr float kMults5[5] = {1.00f, 0.90f, 1.09f, 0.82f, 1.20f};
  static constexpr float kMults3[3] = {1.00f, 0.91f, 1.10f};
  const int ns = (n_scales < 1) ? 1 : (n_scales > 5 ? 5 : n_scales);
  float best_total_loss = 1e30f;
  float best_d = 0.0f;
  bool found = false;

  const int parent_id = lane >> 1;
  const int sub_id = lane & 1;

  for (int si = 0; si < ns; ++si) {
    const float mult = (ns == 1) ? 1.0f : ((ns <= 3) ? kMults3[si] : kMults5[si]);
    float d_raw = fmaxf(d_base * mult, (kAmaxDiv > 0.0f && si == 0) ? d_amax : 1e-7f);
    d_raw = fminf(d_raw, 65504.0f);
    const float d = __half2float(__float2half(d_raw));
    if (!(d > 0.0f)) continue;
    const float inv_d = 1.0f / d;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + i * 32;
      sm_W[w_loc][j] = W_row[j];
    }
    __syncwarp();

    uint32_t cur_state = 0u;
    float trial_loss = 0.0f;

    for (int t = 0; t < 32; ++t) {
      const int L_win = (32 - t < LOOKAHEAD) ? (32 - t) : LOOKAHEAD;
      uint32_t b_state = cur_state;
      float b_cost = (lane == 0) ? 0.0f : 1e30f;

      for (int dt = 0; dt < L_win; ++dt) {
        const int st_idx = t + dt;
        const int phase = st_idx & 3;
        const float w0 = sm_W[w_loc][st_idx * 4 + 0];
        const float w1 = sm_W[w_loc][st_idx * 4 + 1];
        const float w2 = sm_W[w_loc][st_idx * 4 + 2];
        const float w3 = sm_W[w_loc][st_idx * 4 + 3];
        const float* mp = M4_all + st_idx * 10;

        float k0 = 1e30f, k1 = 1e30f;
        uint32_t m0 = 0u, m1 = 0u;

        if (dt == 0) {
          const uint32_t base_s = (cur_state << kS) & mask;
          for (int sym = lane; sym < n_br; sym += 32) {
            const float e = eval_step_quad_err_only<TIER_IDX>(
                (base_s | static_cast<uint32_t>(sym)) & mask, phase, d, inv_d, w0, w1, w2, w3, mp);
            if (e < k0) { k1 = k0; m1 = m0; k0 = e; m0 = static_cast<uint32_t>(sym); }
            else if (e < k1) { k1 = e; m1 = static_cast<uint32_t>(sym); }
          }
        } else {
          const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
          const float pc = __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);
          if (pc < 1e29f) {
            constexpr int half_br = n_br >> 1;
            const int sb = sub_id * half_br, se = sb + half_br;
            const uint32_t base_s = (ps << kS) & mask;
            const uint32_t p_hi = static_cast<uint32_t>(parent_id) << 8;
            for (int sym = sb; sym < se; ++sym) {
              const float e = eval_step_quad_err_only<TIER_IDX>(
                  (base_s | static_cast<uint32_t>(sym)) & mask, phase, d, inv_d, w0, w1, w2, w3, mp);
              const float tot = pc + e;
              if (tot < k0) { k1 = k0; m1 = m0; k0 = tot; m0 = p_hi | static_cast<uint32_t>(sym); }
              else if (tot < k1) { k1 = tot; m1 = p_hi | static_cast<uint32_t>(sym); }
            }
          }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);

        const int par = static_cast<int>(m0 >> 8);
        const uint32_t sym = m0 & 0xFFu;
        const uint32_t par_st = __shfl_sync(0xFFFFFFFFu, b_state, par);
        b_state = ((par_st << kS) | sym) & mask;
        b_cost = (lane < kBeam) ? k0 : 1e30f;
        if (lane < kBeam) {
          sm_prev[w_loc][dt][lane] = static_cast<uint8_t>(par);
          sm_sym[w_loc][dt][lane] = static_cast<uint8_t>(sym);
        }
        __syncwarp();
      }

      uint32_t win_sym = 0u;
      if (lane == 0) {
        int cur = 0;
        for (int dt = L_win - 1; dt > 0; --dt) cur = sm_prev[w_loc][dt][cur];
        win_sym = sm_sym[w_loc][0][cur];
      }
      win_sym = __shfl_sync(0xFFFFFFFFu, win_sym, 0);
      cur_state = ((cur_state << kS) | win_sym) & mask;

      float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
      if (lane == 0) {
        const float w0 = sm_W[w_loc][t * 4 + 0], w1 = sm_W[w_loc][t * 4 + 1];
        const float w2 = sm_W[w_loc][t * 4 + 2], w3 = sm_W[w_loc][t * 4 + 3];
        const float* mp = M4_all + t * 10;
        int16_t qi[4]; uint8_t fi[4]; float se;
        eval_step_quad_v2<TIER_IDX, true>(cur_state, t & 3, d, inv_d, w0, w1, w2, w3, mp, se, qi, fi);
        trial_loss += se;
        sm_sym_trial[w_loc][t] = static_cast<uint8_t>(win_sym);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          sm_Qtrial[w_loc][t * 4 + k] = qi[k];
          sm_f_trial[w_loc][t][k] = fi[k];
        }
        e0 = w0 - static_cast<float>(qi[0]) * d;
        e1 = w1 - static_cast<float>(qi[1]) * d;
        e2 = w2 - static_cast<float>(qi[2]) * d;
        e3 = w3 - static_cast<float>(qi[3]) * d;
      }
      e0 = __shfl_sync(0xFFFFFFFFu, e0, 0);
      e1 = __shfl_sync(0xFFFFFFFFu, e1, 0);
      e2 = __shfl_sync(0xFFFFFFFFu, e2, 0);
      e3 = __shfl_sync(0xFFFFFFFFu, e3, 0);

      if (t < 31) {
        const float* g0 = G_upd + (t * 4 + 0) * 128;
        const float* g1 = G_upd + (t * 4 + 1) * 128;
        const float* g2 = G_upd + (t * 4 + 2) * 128;
        const float* g3 = G_upd + (t * 4 + 3) * 128;
        for (int j = (t + 1) * 4 + lane; j < 128; j += 32) {
          sm_W[w_loc][j] -= fmaf(e0, g0[j], fmaf(e1, g1[j], fmaf(e2, g2[j], e3 * g3[j])));
        }
      }
      __syncwarp();
    }

    trial_loss = __shfl_sync(0xFFFFFFFFu, trial_loss, 0);
    if (isfinite(trial_loss) && (!found || trial_loss < best_total_loss)) {
      found = true;
      best_total_loss = trial_loss;
      best_d = d;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = lane + i * 32;
        sm_Qbest[w_loc][j] = sm_Qtrial[w_loc][j];
      }
      sm_sym_best[w_loc][lane] = sm_sym_trial[w_loc][lane];
#pragma unroll
      for (int k = 0; k < 4; ++k) sm_f_best[w_loc][lane][k] = sm_f_trial[w_loc][lane][k];
      __syncwarp();
    }
  }

  if (!found) {
    if (d_out && lane == 0) d_out[warp] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + i * 32;
      if (Q_int_out) Q_int_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
      if (Q_out) Q_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
    }
    if (out_blocks) {
      uint8_t* dst = out_blocks + static_cast<size_t>(warp) * bb;
      for (int i = lane; i < bb; i += 32) dst[i] = 0u;
    }
    return;
  }

  if (d_out && lane == 0) d_out[warp] = best_d;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = lane + i * 32;
    const float qi = static_cast<float>(sm_Qbest[w_loc][j]);
    if (Q_int_out) Q_int_out[static_cast<size_t>(warp) * 128 + j] = qi;
    if (Q_out) Q_out[static_cast<size_t>(warp) * 128 + j] = qi * best_d;
  }
  if (out_blocks) {
    uint8_t* dst = out_blocks + static_cast<size_t>(warp) * bb;
    if (lane == 0) wr_u16_le(dst, f32_to_f16(best_d));
    if (lane < 4) {
      uint8_t* qp = dst + 2 + lane * sp.qtr_bytes;
      pack_qtr_coarse_dev(&sm_sym_best[w_loc][8 * lane], kS, qp);
      pack_qtr_fine_dev(&sm_f_best[w_loc][8 * lane], sp.f_bits, qp + sp.qtr_coarse_b);
    }
  }
}

static void launch_forge_v2_block128(
    int tier_idx, const float* d_W, const float* d_M4, const float* d_Gupd, const float* d_hdiag,
    int M, int n_scales, float* d_Qint, float* d_sc, float* d_Q, uint8_t* d_out_blocks) {
  const int gs = 1 + (M - 1) / 4;
  switch (tier_idx) {
    case  0: k_xq_block128_causal_ldlq< 0><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  1: k_xq_block128_causal_ldlq< 1><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  2: k_xq_block128_causal_ldlq< 2><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  3: k_xq_block128_causal_ldlq< 3><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  4: k_xq_block128_causal_ldlq< 4><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  5: k_xq_block128_causal_ldlq< 5><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  6: k_xq_block128_causal_ldlq< 6><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  7: k_xq_block128_causal_ldlq< 7><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  8: k_xq_block128_causal_ldlq< 8><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  9: k_xq_block128_causal_ldlq< 9><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case 10: k_xq_block128_causal_ldlq<10><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case 11: k_xq_block128_causal_ldlq<11><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    default: k_xq_block128_causal_ldlq<12><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
  }
}

// ============================================================================================================
// XQ-Forge v4: Full Beam-32 / Lookahead-6 + Top-3/Lane Warp-Bitonic Merge + Refined-Scale BCD GPU Encoder
//   - Keeps all 32 warp lanes as active beam parents (eliminates parent shuffles & doubles beam width 16 -> 32)
//   - Tracks Top-3 transitions per lane (96 candidates -> exact warp-bitonic Top-32 merge)
//   - Optional `d_init_sc` [M] centers scale refinement around joint-healed BCD scales (+0.17 to +0.21 dB free!)
//   - ~6.75 KiB SMEM/CTA (4 warps/CTA), 0 B stack frame, 100% bit-compatible Blk128F16 wire format!
// ============================================================================================================

template <int TIER_IDX, int LOOKAHEAD>
__global__ void __launch_bounds__(128, 4) k_xq_block128_causal_ldlq_v4(
    const float* __restrict__ W_blk,     // [M, 128] in canonical step order
    const float* __restrict__ M4_all,    // [32, 10]
    const float* __restrict__ G_upd,     // [128, 128]
    const float* __restrict__ h_diag,    // [128]
    const float* __restrict__ d_init_sc, // [M] optional refined initial scale (nullptr -> compute from W/h)
    int M, int n_scales,
    float* __restrict__ Q_int_out,       // [M, 128] exact integer codes as float (optional)
    float* __restrict__ d_out,           // [M] exact FP16-rounded block scale (optional)
    float* __restrict__ Q_out,           // [M, 128] Q_int_out * d_out (optional)
    uint8_t* __restrict__ out_blocks) {  // [M, bb] canonical Blk128F16 bytes (optional)
  constexpr TrellisTierSpec sp = trellis_tier_spec(TIER_IDX);
  constexpr int kS = sp.kS_c;
  constexpr int n_br = 1 << kS;
  constexpr uint32_t mask = (sp.L < 32) ? ((1u << sp.L) - 1u) : 0xFFFFFFFFu;
  constexpr int kBeam = 32;
  constexpr int bb = 2 + 4 * sp.qtr_bytes;

  const uint32_t warp_u = blockIdx.x * 4u + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int w_loc = (static_cast<int>(threadIdx.x) >> 5) & 3;
  if (warp_u >= static_cast<uint32_t>(M)) return;
  const int warp = static_cast<int>(warp_u);

  __shared__ float   sm_W[4][128];
  __shared__ int16_t sm_Qtrial[4][128];
  __shared__ int16_t sm_Qbest[4][128];
  __shared__ uint8_t sm_prev[4][LOOKAHEAD][kBeam];
  __shared__ uint8_t sm_sym[4][LOOKAHEAD][kBeam];
  __shared__ uint8_t sm_sym_trial[4][32];
  __shared__ uint8_t sm_sym_best[4][32];
  __shared__ uint8_t sm_f_trial[4][32][4];
  __shared__ uint8_t sm_f_best[4][32][4];

  const float* W_row = W_blk + static_cast<size_t>(warp) * 128;

  float h_w2 = 0.0f, h_sum = 0.0f, amax = 0.0f;
  bool all_fin = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = lane + i * 32;
    const float wv = W_row[j];
    const float hv = h_diag[j];
    if (!isfinite(wv) || !isfinite(hv)) all_fin = false;
    h_w2 += hv * wv * wv;
    h_sum += hv;
    amax = fmaxf(amax, fabsf(wv));
  }
  const bool row_ok = (__all_sync(0xFFFFFFFFu, all_fin) != 0);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    h_w2 += __shfl_xor_sync(0xFFFFFFFFu, h_w2, off);
    h_sum += __shfl_xor_sync(0xFFFFFFFFu, h_sum, off);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  const float h_rms = sqrtf(h_w2 / fmaxf(h_sum, 1e-30f));
  constexpr float kRmsDiv = tier_rms_div_ce<TIER_IDX>();
  constexpr float kAmaxDiv = tier_amax_div_ce<TIER_IDX>();
  const float d_amax = (kAmaxDiv > 0.0f) ? (amax / kAmaxDiv) : 0.0f;
  float d_base = fmaxf(h_rms / kRmsDiv, d_amax);
  bool has_init_sc = false;
  if (d_init_sc) {
    const float di = d_init_sc[warp];
    if (isfinite(di) && di > 1e-12f) {
      d_base = di;
      has_init_sc = true;
    }
  }
  if (!row_ok || !(d_base > 1e-12f) || !isfinite(d_base)) {
    if (d_out && lane == 0) d_out[warp] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + i * 32;
      if (Q_int_out) Q_int_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
      if (Q_out) Q_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
    }
    if (out_blocks) {
      uint8_t* dst = out_blocks + static_cast<size_t>(warp) * bb;
      for (int i = lane; i < bb; i += 32) dst[i] = 0u;
    }
    return;
  }

  static constexpr float kMults5[5] = {1.00f, 0.90f, 1.09f, 0.82f, 1.20f};
  static constexpr float kMults3[3] = {1.00f, 0.91f, 1.10f};
  static constexpr float kMults5Ref[5] = {1.00f, 0.94f, 1.06f, 0.88f, 1.13f};
  static constexpr float kMults3Ref[3] = {1.00f, 0.95f, 1.05f};
  const int ns = (n_scales < 1) ? 1 : (n_scales > 5 ? 5 : n_scales);
  float best_total_loss = 1e30f;
  float best_d = 0.0f;
  bool found = false;

  for (int si = 0; si < ns; ++si) {
    const float mult = (ns == 1) ? 1.0f
                                 : (has_init_sc ? ((ns <= 3) ? kMults3Ref[si] : kMults5Ref[si])
                                                : ((ns <= 3) ? kMults3[si] : kMults5[si]));
    float d_raw = fmaxf(d_base * mult, (!has_init_sc && kAmaxDiv > 0.0f && si == 0) ? d_amax : 1e-7f);
    d_raw = fminf(d_raw, 65504.0f);
    const float d = __half2float(__float2half(d_raw));
    if (!(d > 0.0f)) continue;
    const float inv_d = 1.0f / d;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + i * 32;
      sm_W[w_loc][j] = W_row[j];
    }
    __syncwarp();

    uint32_t cur_state = 0u;
    float trial_loss = 0.0f;

    for (int t = 0; t < 32; ++t) {
      const int L_win = (32 - t < LOOKAHEAD) ? (32 - t) : LOOKAHEAD;
      uint32_t b_state = cur_state;
      float b_cost = (lane == 0) ? 0.0f : 1e30f;

      for (int dt = 0; dt < L_win; ++dt) {
        const int st_idx = t + dt;
        const int phase = st_idx & 3;
        const float w0 = sm_W[w_loc][st_idx * 4 + 0];
        const float w1 = sm_W[w_loc][st_idx * 4 + 1];
        const float w2 = sm_W[w_loc][st_idx * 4 + 2];
        const float w3 = sm_W[w_loc][st_idx * 4 + 3];
        const float* mp = M4_all + st_idx * 10;

        float k0 = 1e30f, k1 = 1e30f, k2 = 1e30f;
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u;

        if (dt == 0) {
          const uint32_t base_s = (cur_state << kS) & mask;
          for (int sym = lane; sym < n_br; sym += 32) {
            const float e = eval_step_quad_err_only<TIER_IDX>(
                (base_s | static_cast<uint32_t>(sym)) & mask, phase, d, inv_d, w0, w1, w2, w3, mp);
            if (e < k0) { k2 = k1; m2 = m1; k1 = k0; m1 = m0; k0 = e; m0 = static_cast<uint32_t>(sym); }
            else if (e < k1) { k2 = k1; m2 = m1; k1 = e; m1 = static_cast<uint32_t>(sym); }
            else if (e < k2) { k2 = e; m2 = static_cast<uint32_t>(sym); }
          }
        } else if (b_cost < 1e29f) {
          const uint32_t base_s = (b_state << kS) & mask;
          const uint32_t p_hi = static_cast<uint32_t>(lane) << 8;
          for (int sym = 0; sym < n_br; ++sym) {
            const float tot = b_cost + eval_step_quad_err_only<TIER_IDX>(
                (base_s | static_cast<uint32_t>(sym)) & mask, phase, d, inv_d, w0, w1, w2, w3, mp);
            if (tot < k0) { k2 = k1; m2 = m1; k1 = k0; m1 = m0; k0 = tot; m0 = p_hi | static_cast<uint32_t>(sym); }
            else if (tot < k1) { k2 = k1; m2 = m1; k1 = tot; m1 = p_hi | static_cast<uint32_t>(sym); }
            else if (tot < k2) { k2 = tot; m2 = p_hi | static_cast<uint32_t>(sym); }
          }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);
        warp_bitonic_sort_32(k2, m2, lane);
        warp_merge_top32(k0, m0, k2, m2, lane);

        const int par = static_cast<int>(m0 >> 8);
        const uint32_t sym = m0 & 0xFFu;
        const uint32_t par_st = __shfl_sync(0xFFFFFFFFu, b_state, par);
        b_state = ((par_st << kS) | sym) & mask;
        b_cost = k0;
        sm_prev[w_loc][dt][lane] = static_cast<uint8_t>(par);
        sm_sym[w_loc][dt][lane] = static_cast<uint8_t>(sym);
        __syncwarp();
      }

      uint32_t win_sym = 0u;
      if (lane == 0) {
        int cur = 0;
        for (int dt = L_win - 1; dt > 0; --dt) cur = sm_prev[w_loc][dt][cur];
        win_sym = sm_sym[w_loc][0][cur];
      }
      win_sym = __shfl_sync(0xFFFFFFFFu, win_sym, 0);
      cur_state = ((cur_state << kS) | win_sym) & mask;

      float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
      if (lane == 0) {
        const float w0 = sm_W[w_loc][t * 4 + 0], w1 = sm_W[w_loc][t * 4 + 1];
        const float w2 = sm_W[w_loc][t * 4 + 2], w3 = sm_W[w_loc][t * 4 + 3];
        const float* mp = M4_all + t * 10;
        int16_t qi[4]; uint8_t fi[4]; float se;
        eval_step_quad_v2<TIER_IDX, true>(cur_state, t & 3, d, inv_d, w0, w1, w2, w3, mp, se, qi, fi);
        trial_loss += se;
        sm_sym_trial[w_loc][t] = static_cast<uint8_t>(win_sym);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          sm_Qtrial[w_loc][t * 4 + k] = qi[k];
          sm_f_trial[w_loc][t][k] = fi[k];
        }
        e0 = w0 - static_cast<float>(qi[0]) * d;
        e1 = w1 - static_cast<float>(qi[1]) * d;
        e2 = w2 - static_cast<float>(qi[2]) * d;
        e3 = w3 - static_cast<float>(qi[3]) * d;
      }
      e0 = __shfl_sync(0xFFFFFFFFu, e0, 0);
      e1 = __shfl_sync(0xFFFFFFFFu, e1, 0);
      e2 = __shfl_sync(0xFFFFFFFFu, e2, 0);
      e3 = __shfl_sync(0xFFFFFFFFu, e3, 0);

      if (t < 31) {
        const float* g0 = G_upd + (t * 4 + 0) * 128;
        const float* g1 = G_upd + (t * 4 + 1) * 128;
        const float* g2 = G_upd + (t * 4 + 2) * 128;
        const float* g3 = G_upd + (t * 4 + 3) * 128;
        for (int j = (t + 1) * 4 + lane; j < 128; j += 32) {
          sm_W[w_loc][j] -= fmaf(e0, g0[j], fmaf(e1, g1[j], fmaf(e2, g2[j], e3 * g3[j])));
        }
      }
      __syncwarp();
    }

    trial_loss = __shfl_sync(0xFFFFFFFFu, trial_loss, 0);
    if (isfinite(trial_loss) && (!found || trial_loss < best_total_loss)) {
      found = true;
      best_total_loss = trial_loss;
      best_d = d;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = lane + i * 32;
        sm_Qbest[w_loc][j] = sm_Qtrial[w_loc][j];
      }
      sm_sym_best[w_loc][lane] = sm_sym_trial[w_loc][lane];
#pragma unroll
      for (int k = 0; k < 4; ++k) sm_f_best[w_loc][lane][k] = sm_f_trial[w_loc][lane][k];
      __syncwarp();
    }
  }

  if (!found) {
    if (d_out && lane == 0) d_out[warp] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + i * 32;
      if (Q_int_out) Q_int_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
      if (Q_out) Q_out[static_cast<size_t>(warp) * 128 + j] = 0.0f;
    }
    if (out_blocks) {
      uint8_t* dst = out_blocks + static_cast<size_t>(warp) * bb;
      for (int i = lane; i < bb; i += 32) dst[i] = 0u;
    }
    return;
  }

  if (d_out && lane == 0) d_out[warp] = best_d;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = lane + i * 32;
    const float qi = static_cast<float>(sm_Qbest[w_loc][j]);
    if (Q_int_out) Q_int_out[static_cast<size_t>(warp) * 128 + j] = qi;
    if (Q_out) Q_out[static_cast<size_t>(warp) * 128 + j] = qi * best_d;
  }
  if (out_blocks) {
    uint8_t* dst = out_blocks + static_cast<size_t>(warp) * bb;
    if (lane == 0) wr_u16_le(dst, f32_to_f16(best_d));
    if (lane < 4) {
      uint8_t* qp = dst + 2 + lane * sp.qtr_bytes;
      pack_qtr_coarse_dev(&sm_sym_best[w_loc][8 * lane], kS, qp);
      pack_qtr_fine_dev(&sm_f_best[w_loc][8 * lane], sp.f_bits, qp + sp.qtr_coarse_b);
    }
  }
}

template <int LOOKAHEAD>
static void launch_forge_v4_block128_la(
    int tier_idx, const float* d_W, const float* d_M4, const float* d_Gupd, const float* d_hdiag,
    const float* d_init_sc, int M, int n_scales,
    float* d_Qint, float* d_sc, float* d_Q, uint8_t* d_out_blocks) {
  const int gs = 1 + (M - 1) / 4;
  switch (tier_idx) {
    case  0: k_xq_block128_causal_ldlq_v4< 0, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  1: k_xq_block128_causal_ldlq_v4< 1, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  2: k_xq_block128_causal_ldlq_v4< 2, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  3: k_xq_block128_causal_ldlq_v4< 3, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  4: k_xq_block128_causal_ldlq_v4< 4, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  5: k_xq_block128_causal_ldlq_v4< 5, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  6: k_xq_block128_causal_ldlq_v4< 6, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  7: k_xq_block128_causal_ldlq_v4< 7, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  8: k_xq_block128_causal_ldlq_v4< 8, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case  9: k_xq_block128_causal_ldlq_v4< 9, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case 10: k_xq_block128_causal_ldlq_v4<10, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    case 11: k_xq_block128_causal_ldlq_v4<11, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
    default: k_xq_block128_causal_ldlq_v4<12, LOOKAHEAD><<<gs, 128>>>(d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks); break;
  }
}

// ============================================================================================================
// TXQ v1: 100%-SMEM Edge-Indexed W=16 Tail-Biting Pure-INT8 IH4 GPU Encoder (All 6 Tiers kS=3..8)
//   - EXACT full-avalanche canonical ring transition matching `xq/txq.h` & `xq/txq_kernels.cuh`:
//       Destination vertex state `s_dst = cw & (S - 1)` (M_BITS = 16 - kS bits, S = 1 << M_BITS states)
//       Incoming edge codeword   `cw    = (p << M_BITS) | s_dst`  for p in [0 .. 2^kS - 1]
//       Predecessor vertex state `s_prev = cw >> kS`
//       Emitted kS-bit symbol    `sym    = cw & ((1 << kS) - 1)` (LOW kS bits -> full 32-bit carry cascade!)
//       Packed at bit offset `(127 - j) * kS` so ONE `__funnelshift_r` reads both `cw[j]` & `cw[j+1]`!
//   - Automatic global-cost fallback ONLY if `2*S*4 + 4608 > device_max_optin_smem` (e.g., kS=3 on sm_75 64 KiB)
// ============================================================================================================

__global__ void k_build_txq_cb_h2(__half2* __restrict__ cb_h2) {
  const int cw = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (cw < 65536) {
    int i0, i1;
    txq::decode_pair_s8(static_cast<uint32_t>(cw), i0, i1);
    cb_h2[cw] = __floats2half2_rn(static_cast<float>(i0), static_cast<float>(i1));
  }
}

template <int KS, bool USE_SMEM>
__global__ void __launch_bounds__(256) k_encode_txq_w16_smem(
    const float* __restrict__ W_tiles,     // [n_tiles, 256]
    const float* __restrict__ d_scale,     // [n_tiles]
    const float* __restrict__ h_tile,      // [256] optional curvature weights
    const float* __restrict__ h_row_tiles, // [n_tiles, 16] optional per-tile row Fisher * rs^2 weights
    const __half2* __restrict__ cb_h2,     // [65536] L2-resident IH4 pair codebook
    uint8_t* __restrict__ bp_buf,          // [n_tiles, 128, S]
    float* __restrict__ c_glb,             // [n_tiles, 2 * S] used only when USE_SMEM == false
    int n_tiles,
    uint32_t* __restrict__ dst_tiles,      // [n_tiles, 4 * KS] canonical packed ring words (optional)
    float* __restrict__ Q_int_out,         // [n_tiles, 256] exact int8 codes as float (optional)
    float* __restrict__ Q_out) {           // [n_tiles, 256] Q_int_out * d (optional)
  constexpr int M_BITS = 16 - KS;
  constexpr int S = 1 << M_BITS;
  constexpr int P = 1 << KS;
  constexpr int N_WORDS = 4 * KS;
  constexpr int WARM = (KS <= 4) ? 16 : 12;

  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= n_tiles) return;
  const int tid = static_cast<int>(threadIdx.x);

  const float d = d_scale[tile];
  const float wv_raw = W_tiles[static_cast<size_t>(tile) * 256 + tid];
  float hv_raw = h_tile ? h_tile[tid] : 1.0f;
  if (h_row_tiles) {
    const float rf = h_row_tiles[static_cast<size_t>(tile) * 16 + (tid >> 4)];
    hv_raw *= (isfinite(rf) && rf > 0.0f) ? rf : 1.0f;
  }

  __shared__ float sm_W[256];
  __shared__ float sm_H[256];

  // Zero/invalid scale: zero-word shortcut is consistent with zero output scale.
  // Under positive scale, always run Viterbi (sanitizing any non-finite device input to 0) so
  // dst_tiles decodes bit-identically to Q_int_out (never raw 0u -> -30!).
  if (!(d > 1e-12f) || !isfinite(d)) {
    if (Q_int_out) Q_int_out[static_cast<size_t>(tile) * 256 + tid] = 0.0f;
    if (Q_out) Q_out[static_cast<size_t>(tile) * 256 + tid] = 0.0f;
    if (dst_tiles && tid < N_WORDS) dst_tiles[static_cast<size_t>(tile) * N_WORDS + tid] = 0u;
    return;
  }

  const float inv_d = 1.0f / d;
  const float wv_clean = isfinite(wv_raw) ? wv_raw : 0.0f;
  const float hv_clean = isfinite(hv_raw) ? hv_raw : 1.0f;
  sm_W[tid] = wv_clean * inv_d;
  sm_H[tid] = fmaxf(hv_clean, 1e-12f);
  __syncthreads();

  extern __shared__ float sm_dyn[];
  float* c_prev = USE_SMEM ? sm_dyn : (c_glb + static_cast<size_t>(tile) * 2 * S);
  float* c_curr = c_prev + S;

  for (int s = tid; s < S; s += 256) c_prev[s] = 0.0f;
  __syncthreads();

  // Phase 1: Tail-biting circular warmup on the last WARM pairs to find optimal pinned vertex state `pin`
  for (int j = 128 - WARM; j < 128; ++j) {
    const float t0 = sm_W[2 * j], t1 = sm_W[2 * j + 1];
    const float h0 = sm_H[2 * j], h1 = sm_H[2 * j + 1];
    for (int s_dst = tid; s_dst < S; s_dst += 256) {
      float best = 1e30f;
#pragma unroll 4
      for (int p = 0; p < P; ++p) {
        const uint32_t cw = (static_cast<uint32_t>(p) << M_BITS) | static_cast<uint32_t>(s_dst);
        const float2 q = __half22float2(__ldg(cb_h2 + cw));
        const float e0 = q.x - t0, e1 = q.y - t1;
        const float c = c_prev[cw >> KS] + fmaf(h0, e0 * e0, h1 * e1 * e1);
        if (c < best) best = c;
      }
      c_curr[s_dst] = best;
    }
    __syncthreads();
    const float ref = c_curr[0];
    __syncthreads();
    for (int s = tid; s < S; s += 256) c_curr[s] -= ref;
    __syncthreads();
    float* tmp = c_prev; c_prev = c_curr; c_curr = tmp;
  }

  __shared__ float sm_bv[256];
  __shared__ int sm_bi[256];
  __shared__ int sm_pin;
  float bc = 1e30f;
  int bi = 0;
  for (int s = tid; s < S; s += 256) {
    if (c_prev[s] < bc) { bc = c_prev[s]; bi = s; }
  }
  sm_bv[tid] = bc;
  sm_bi[tid] = bi;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off && sm_bv[tid + off] < sm_bv[tid]) {
      sm_bv[tid] = sm_bv[tid + off];
      sm_bi[tid] = sm_bi[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) sm_pin = sm_bi[0];
  __syncthreads();

  const int pin = sm_pin;
  for (int s = tid; s < S; s += 256) c_prev[s] = (s == pin) ? 0.0f : 1e20f;
  __syncthreads();

  // Phase 2: Exact pinned-cycle forward Viterbi DP across all 128 pairs
  uint8_t* bp_tile = bp_buf + static_cast<size_t>(tile) * 128 * S;
  for (int j = 0; j < 128; ++j) {
    const float t0 = sm_W[2 * j], t1 = sm_W[2 * j + 1];
    const float h0 = sm_H[2 * j], h1 = sm_H[2 * j + 1];
    uint8_t* bp_row = bp_tile + static_cast<size_t>(j) * S;
    for (int s_dst = tid; s_dst < S; s_dst += 256) {
      float best = 1e30f;
      uint8_t bp = 0u;
#pragma unroll 4
      for (int p = 0; p < P; ++p) {
        const uint32_t cw = (static_cast<uint32_t>(p) << M_BITS) | static_cast<uint32_t>(s_dst);
        const float2 q = __half22float2(__ldg(cb_h2 + cw));
        const float e0 = q.x - t0, e1 = q.y - t1;
        const float c = c_prev[cw >> KS] + fmaf(h0, e0 * e0, h1 * e1 * e1);
        if (c < best) { best = c; bp = static_cast<uint8_t>(p); }
      }
      c_curr[s_dst] = best;
      bp_row[s_dst] = bp;
    }
    __syncthreads();
    if ((j & 7) == 7) {
      const float ref = c_curr[0];
      __syncthreads();
      for (int s = tid; s < S; s += 256) c_curr[s] -= ref;
      __syncthreads();
    }
    float* tmp = c_prev; c_prev = c_curr; c_curr = tmp;
  }

  // Phase 3: Exact tail-biting backtrack + canonical full-avalanche ring packing + reconstruction
  __shared__ uint8_t sm_syms[128];
  __shared__ uint32_t sm_words[N_WORDS];
  if (tid == 0) {
    int cur = pin;
    constexpr uint32_t smask = (1u << KS) - 1u;
    for (int j = 127; j >= 0; --j) {
      const uint8_t p = bp_tile[static_cast<size_t>(j) * S + cur];
      const uint32_t cw = (static_cast<uint32_t>(p) << M_BITS) | static_cast<uint32_t>(cur);
      sm_syms[j] = static_cast<uint8_t>(cw & smask);
      if (Q_int_out || Q_out) {
        int i0, i1;
        txq::decode_pair_s8(cw, i0, i1);
        if (Q_int_out) {
          Q_int_out[static_cast<size_t>(tile) * 256 + 2 * j + 0] = static_cast<float>(i0);
          Q_int_out[static_cast<size_t>(tile) * 256 + 2 * j + 1] = static_cast<float>(i1);
        }
        if (Q_out) {
          Q_out[static_cast<size_t>(tile) * 256 + 2 * j + 0] = static_cast<float>(i0) * d;
          Q_out[static_cast<size_t>(tile) * 256 + 2 * j + 1] = static_cast<float>(i1) * d;
        }
      }
      cur = static_cast<int>(cw >> KS);
    }
    if (dst_tiles) {
      for (int w = 0; w < N_WORDS; ++w) sm_words[w] = 0u;
      for (int j = 0; j < 128; ++j) {
        const int bit_pos = (127 - j) * KS;
        const int w = bit_pos >> 5;
        const int sh = bit_pos & 31;
        const uint32_t v = static_cast<uint32_t>(sm_syms[j]) & smask;
        sm_words[w] |= (v << sh);
        if (sh + KS > 32) sm_words[w + 1] |= (v >> (32 - sh));
      }
      uint32_t* out_w = dst_tiles + static_cast<size_t>(tile) * N_WORDS;
      for (int w = 0; w < N_WORDS; ++w) out_w[w] = sm_words[w];
    }
  }
}

struct TxqWorkspace {
  size_t bp_cap = 0;
  size_t cg_cap = 0;
  uint8_t* bp = nullptr;
  float* cg = nullptr;
  __half2* cb = nullptr;

  bool has_allocs() const { return bp != nullptr || cg != nullptr || cb != nullptr; }

  void release() {
    if (bp) { cudaFree(bp); bp = nullptr; bp_cap = 0; }
    if (cg) { cudaFree(cg); cg = nullptr; cg_cap = 0; }
    if (cb) { cudaFree(cb); cb = nullptr; }
  }

  bool init_for_device() {
    if (!cb) {
      if (cudaMalloc(&cb, 65536 * sizeof(__half2)) != cudaSuccess) return false;
      k_build_txq_cb_h2<<<256, 256>>>(cb);
      if (cudaGetLastError() != cudaSuccess) {
        cudaFree(cb);
        cb = nullptr;
        return false;
      }
    }
    return true;
  }

  bool ensure_bp(size_t bytes) {
    if (bytes <= bp_cap) return true;
    if (bp) { cudaFree(bp); bp = nullptr; bp_cap = 0; }
    if (cudaMalloc(&bp, bytes) != cudaSuccess) return false;
    bp_cap = bytes;
    return true;
  }

  bool ensure_cg(size_t floats) {
    const size_t bytes = floats * sizeof(float);
    if (bytes <= cg_cap) return true;
    if (cg) { cudaFree(cg); cg = nullptr; cg_cap = 0; }
    if (cudaMalloc(&cg, bytes) != cudaSuccess) return false;
    cg_cap = bytes;
    return true;
  }
};

inline constexpr int kMaxTxqDevs = 32;
struct TxqDeviceSlot {
  std::mutex mtx;
  TxqWorkspace ws;
};
static TxqDeviceSlot g_txq_slots[kMaxTxqDevs];

template <int KS>
static int launch_encode_txq_w16_t(
    const float* d_W, const float* d_sc, const float* d_h, const float* d_hrow, int n_tiles,
    uint32_t* d_tiles, float* d_Qint, float* d_Q) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxTxqDevs) return -2;
  std::lock_guard<std::mutex> lock(g_txq_slots[dev].mtx);
  TxqWorkspace& ws = g_txq_slots[dev].ws;
  if (!ws.init_for_device()) return -2;
  constexpr int S = 1 << (16 - KS);
  constexpr int N_WORDS = 4 * KS;
  constexpr size_t SMEM = static_cast<size_t>(2) * S * sizeof(float);
  int max_optin = 49152;
  if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    max_optin = 49152;
  }
  const bool use_smem = (static_cast<int>(SMEM) + 4608 <= max_optin);
  if (use_smem && SMEM >= 32768) {
    if (cudaFuncSetAttribute(k_encode_txq_w16_smem<KS, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(SMEM)) != cudaSuccess) {
      return -2;
    }
  }
  const int B_MAX = (KS == 3) ? 256 : ((KS == 4) ? 512 : 2048);
  const int batch_cap = std::min(n_tiles, B_MAX);
  if (!ws.ensure_bp(static_cast<size_t>(batch_cap) * 128 * S)) return -2;
  if (!use_smem && !ws.ensure_cg(static_cast<size_t>(batch_cap) * 2 * S)) return -2;

  for (int t0 = 0; t0 < n_tiles; t0 += B_MAX) {
    const int bt = std::min(B_MAX, n_tiles - t0);
    uint32_t* dt = d_tiles ? (d_tiles + static_cast<size_t>(t0) * N_WORDS) : nullptr;
    float* qi = d_Qint ? (d_Qint + static_cast<size_t>(t0) * 256) : nullptr;
    float* qo = d_Q ? (d_Q + static_cast<size_t>(t0) * 256) : nullptr;
    const float* hr = d_hrow ? (d_hrow + static_cast<size_t>(t0) * 16) : nullptr;
    if (use_smem) {
      k_encode_txq_w16_smem<KS, true><<<bt, 256, SMEM>>>(
          d_W + static_cast<size_t>(t0) * 256, d_sc + t0, d_h, hr, ws.cb,
          ws.bp, nullptr, bt, dt, qi, qo);
    } else {
      k_encode_txq_w16_smem<KS, false><<<bt, 256>>>(
          d_W + static_cast<size_t>(t0) * 256, d_sc + t0, d_h, hr, ws.cb,
          ws.bp, ws.cg, bt, dt, qi, qo);
    }
    if (cudaGetLastError() != cudaSuccess) return -3;
  }
  // Synchronize before unlocking so shared per-device workspace buffers cannot race with concurrent callers/release.
  return (cudaStreamSynchronize(0) == cudaSuccess) ? 0 : -3;
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  DevBuf() = default;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  bool alloc(size_t count) {
    return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)) == cudaSuccess;
  }
  bool upload(const T* src, size_t count) {
    return cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  bool download(T* dst, size_t count) const {
    return cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }
};

// ============================================================================================================
// GPU BXQ-MXFP4 (de={0,-1,-2}), BXQ-FP4 (H-MultiScale 4/6/5/3/2.5), & BXQ-FP6-E2M3 High-Throughput Encoders
// ============================================================================================================

__global__ void k_encode_bxq_mxfp4(const float* __restrict__ W, const float* __restrict__ curv,
                                   int n_blocks32, uint8_t* __restrict__ out17) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= n_blocks32) return;
  const float* src32 = W + static_cast<size_t>(b) * 32;
  const float* d32 = curv ? (curv + static_cast<size_t>(b) * 32) : nullptr;
  uint8_t* dst = out17 + static_cast<size_t>(b) * 17;
  float amax = 0.0f;
  bool ok = true;
  for (int i = 0; i < 32; ++i) {
    if (!isfinite(src32[i])) ok = false;
    amax = fmaxf(amax, fabsf(src32[i]));
  }
  if (!ok || !(amax > 0.0f)) {
    for (int i = 0; i < 17; ++i) dst[i] = 0u;
    return;
  }
  const uint8_t e_nom = bxq::f32_to_ue8m0(amax / 6.0f);
  uint8_t best_e = 0u;
  float best_err = 1e38f;
  uint8_t best_q[32] = {};
  bool found = false;
  for (int de = 0; de >= -2; --de) {
    const int e_i = static_cast<int>(e_nom) + de;
    if (e_i < 1 || e_i > 254) continue;
    const uint8_t ce = static_cast<uint8_t>(e_i);
    const float sc = bxq::ue8m0_to_f32(ce);
    if (!(sc > 1e-30f)) continue;
    const float inv_sc = 1.0f / sc;
    float herr = 0.0f;
    uint8_t qtmp[32];
    for (int i = 0; i < 32; ++i) {
      const uint8_t q = bxq::f32_to_e2m1(__fmul_rn(src32[i], inv_sc));
      qtmp[i] = q;
      const float dq = __fmul_rn(bxq::e2m1_to_f32(q), sc);
      const float diff = __fsub_rn(src32[i], dq);
      const float wt = d32 ? d32[i] : 1.0f;
      herr = __fadd_rn(herr, __fmul_rn(__fmul_rn(wt, diff), diff));
    }
    if (isfinite(herr) && (!found || herr < best_err)) {
      found = true;
      best_err = herr;
      best_e = ce;
      for (int i = 0; i < 32; ++i) best_q[i] = qtmp[i];
    }
  }
  if (!found) {
    for (int i = 0; i < 17; ++i) dst[i] = 0u;
    return;
  }
  dst[0] = best_e;
  // Canonical GGML_TYPE_MXFP4 (id=39) split-half nibble order: lo = elem[i], hi = elem[i + 16].
  for (int i = 0; i < 16; ++i)
    dst[1 + i] = static_cast<uint8_t>((best_q[i] & 0xFu) | ((best_q[i + 16] & 0xFu) << 4));
}

__global__ void k_encode_bxq_nvfp4(const float* __restrict__ W, const float* __restrict__ curv,
                                   int n_blocks64, float scale2, uint8_t* __restrict__ out36) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= n_blocks64) return;
  const float* src64 = W + static_cast<size_t>(b) * 64;
  const float* d64 = curv ? (curv + static_cast<size_t>(b) * 64) : nullptr;
  uint8_t* dst = out36 + static_cast<size_t>(b) * 36;
  const float inv_s2 = (scale2 > 1e-30f) ? (1.0f / scale2) : 1.0f;
  constexpr float kDivs[5] = {6.0f, 4.0f, 5.0f, 3.0f, 2.5f};

  for (int sb = 0; sb < 4; ++sb) {
    const float* p = src64 + sb * 16;
    const float* d = d64 ? (d64 + sb * 16) : nullptr;
    float amax = 0.0f;
    bool ok = true;
    for (int i = 0; i < 16; ++i) {
      if (!isfinite(p[i])) ok = false;
      amax = fmaxf(amax, fabsf(p[i]));
    }
    if (!ok || !(amax > 0.0f)) {
      dst[sb] = 0u;
      for (int i = 0; i < 8; ++i) dst[4 + sb * 8 + i] = 0u;
      continue;
    }
    uint8_t best_u8 = 0u;
    float best_err = 1e38f;
    uint8_t best_q[16] = {};
    bool found = false;
    for (int ci = 0; ci < 5; ++ci) {
      const uint8_t cu = bxq::f32_to_ue4m3((amax / kDivs[ci]) * inv_s2);
      const float eff_d = bxq::ue4m3_to_f32(cu) * scale2;
      if (!(eff_d > 1e-30f)) continue;
      const float inv_d = 1.0f / eff_d;
      float herr = 0.0f;
      uint8_t qtmp[16];
      for (int i = 0; i < 16; ++i) {
        const uint8_t q = bxq::f32_to_e2m1(p[i] * inv_d);
        qtmp[i] = q;
        const float diff = p[i] - bxq::e2m1_to_f32(q) * eff_d;
        herr += (d ? d[i] : 1.0f) * diff * diff;
      }
      if (isfinite(herr) && (!found || herr < best_err)) {
        found = true;
        best_err = herr;
        best_u8 = cu;
        for (int i = 0; i < 16; ++i) best_q[i] = qtmp[i];
      }
    }
    if (!found) {
      dst[sb] = 0u;
      for (int i = 0; i < 8; ++i) dst[4 + sb * 8 + i] = 0u;
      continue;
    }
    dst[sb] = best_u8;
    for (int i = 0; i < 8; ++i)
      dst[4 + sb * 8 + i] = static_cast<uint8_t>((best_q[2 * i] & 0xFu) | ((best_q[2 * i + 1] & 0xFu) << 4));
  }
}

__global__ void k_encode_bxq_mxfp6(const float* __restrict__ W, const float* __restrict__ curv,
                                   int n_blocks32, uint8_t* __restrict__ out25) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= n_blocks32) return;
  const float* src32 = W + static_cast<size_t>(b) * 32;
  const float* d32 = curv ? (curv + static_cast<size_t>(b) * 32) : nullptr;
  uint8_t* dst = out25 + static_cast<size_t>(b) * 25;
  float amax = 0.0f;
  bool ok = true;
  for (int i = 0; i < 32; ++i) {
    if (!isfinite(src32[i])) ok = false;
    amax = fmaxf(amax, fabsf(src32[i]));
  }
  if (!ok || !(amax > 0.0f)) {
    for (int i = 0; i < 25; ++i) dst[i] = 0u;
    return;
  }
  const uint8_t e_nom = bxq::f32_to_ue8m0(amax / 7.5f);
  uint8_t best_e = 0u;
  float best_err = 1e38f;
  uint8_t best_c[32] = {};
  bool found = false;
  for (int de = 0; de >= -1; --de) {
    const int e_i = static_cast<int>(e_nom) + de;
    if (e_i < 1 || e_i > 254) continue;
    const uint8_t ce = static_cast<uint8_t>(e_i);
    const float sc = bxq::ue8m0_to_f32(ce);
    const float inv_sc = 1.0f / sc;
    float herr = 0.0f;
    uint8_t ctmp[32];
    for (int i = 0; i < 32; ++i) {
      const uint8_t c = bxq::f32_to_e2m3(src32[i] * inv_sc);
      ctmp[i] = c;
      const float diff = src32[i] - bxq::e2m3_to_f32(c) * sc;
      herr += (d32 ? d32[i] : 1.0f) * diff * diff;
    }
    if (isfinite(herr) && (!found || herr < best_err)) {
      found = true;
      best_err = herr;
      best_e = ce;
      for (int i = 0; i < 32; ++i) best_c[i] = ctmp[i];
    }
  }
  if (!found) {
    for (int i = 0; i < 25; ++i) dst[i] = 0u;
    return;
  }
  dst[0] = best_e;
  for (int g = 0; g < 8; ++g) {
    const uint32_t w24 = static_cast<uint32_t>(best_c[4 * g] & 63u) |
                         (static_cast<uint32_t>(best_c[4 * g + 1] & 63u) << 6) |
                         (static_cast<uint32_t>(best_c[4 * g + 2] & 63u) << 12) |
                         (static_cast<uint32_t>(best_c[4 * g + 3] & 63u) << 18);
    dst[1 + 3 * g + 0] = static_cast<uint8_t>(w24 & 0xFFu);
    dst[1 + 3 * g + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
    dst[1 + 3 * g + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
  }
}

// ============================================================================================================
// GPU Warp-Chained Layer-2 Verification Kernels (Proves 0.0e+00 Parity with CPU Layer-1!)
// ============================================================================================================

template <int TIER_IDX>
__global__ void k_verify_vxq_qp_decode_h2(const uint8_t* __restrict__ mat_qp, int m_tiles, int nb,
                                          float* __restrict__ out_rot) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= m_tiles * nb) return;
  const int mt = tile_idx / nb;
  const int b = tile_idx - mt * nb;
  const int lane = static_cast<int>(threadIdx.x);
  const int tb = vxq::tile_bytes_qp(TIER_IDX, ScaleMode::Blk128F16);
  const uint8_t* tp = mat_qp + static_cast<size_t>(tile_idx) * tb;

  float sc = 0.0f;
  uint32_t h2[16];
  vxq::vxq_qp_load_decode_lane_h2<TIER_IDX, ScaleMode::Blk128F16>(tp, lane, 1.0f, sc, h2);

  const int j = vxq::lane_row(lane);
  const int q = vxq::lane_quadpair(lane);
  const int row = mt * 8 + j;
  float* dst = out_rot + static_cast<size_t>(row) * (nb * 128) + static_cast<size_t>(b) * 128;
  for (int st = 0; st < 8; ++st) {
    const int col = vxq::slice_step_col128(q, st);
    const uint32_t p01 = h2[2 * st];
    const uint32_t p23 = h2[2 * st + 1];
    dst[col + 0] = (f16_to_f32(static_cast<uint16_t>(p01 & 0xFFFFu)) * 2.0f) * sc;
    dst[col + 1] = (f16_to_f32(static_cast<uint16_t>(p01 >> 16)) * 2.0f) * sc;
    dst[col + 2] = (f16_to_f32(static_cast<uint16_t>(p23 & 0xFFFFu)) * 2.0f) * sc;
    dst[col + 3] = (f16_to_f32(static_cast<uint16_t>(p23 >> 16)) * 2.0f) * sc;
  }
}

template <int TIER_IDX, bool EMIT_S8>
__global__ void k_verify_atxq_adapair_decode(const uint8_t* __restrict__ mat_ap, int m_tiles, int nb,
                                             float* __restrict__ out_rot) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= m_tiles * nb) return;
  const int mt = tile_idx / nb;
  const int b = tile_idx - mt * nb;
  const int lane = static_cast<int>(threadIdx.x);
  const int tb = atxq::tile_bytes_adapair(TIER_IDX, ScaleMode::Blk128F16);
  const uint8_t* tp = mat_ap + static_cast<size_t>(tile_idx) * tb;

  float sc = 0.0f;
  uint32_t qw[8];
  atxq::atxq_adapair_load_decode<TIER_IDX, ScaleMode::Blk128F16, EMIT_S8>(tp, lane, 1.0f, sc, qw);

  const int j = atxq::adapair_row(lane);
  const int q = atxq::adapair_slice(lane);
  const int row = mt * 8 + j;
  float* dst = out_rot + static_cast<size_t>(row) * (nb * 128) + static_cast<size_t>(b) * 128;
  for (int st = 0; st < 8; ++st) {
    const int col = atxq::adapair_step_col128(q, st);
    const uint32_t u = qw[st];
    for (int k = 0; k < 4; ++k) {
      float v = 0.0f;
      if constexpr (EMIT_S8) {
        v = static_cast<float>(static_cast<int8_t>((u >> (8 * k)) & 0xFFu));
      } else {
        constexpr int ctr = static_cast<int>(trellis_tier_spec(TIER_IDX).center_u8);
        v = static_cast<float>(static_cast<int>((u >> (8 * k)) & 0xFFu) - ctr);
      }
      dst[col + k] = v * sc;
    }
  }
}

}  // namespace xq::cuda_enc

// ============================================================================================================
// C ABI Exports (`libxq_enc.so` / `xq_enc.dll`)
// ============================================================================================================

#if defined(_WIN32)
#  if defined(XQ_ENC_MAIN)
#    define XQ_ENC_API
#  else
#    define XQ_ENC_API __declspec(dllexport)
#  endif
#else
#  define XQ_ENC_API __attribute__((visibility("default")))
#endif

extern "C" {

XQ_ENC_API int xq_encode_trellis_cuda(const float* h_W, int M, int K, int tier_idx, int family_id,
                                      int scale_mode, const float* h_row_scales, int rot_in, uint8_t* h_out) {
  if (!h_W || !h_out || M <= 0 || K <= 0 || (K % 128) != 0 || tier_idx < 0 || tier_idx >= xq::kNumTrellisTiers ||
      (family_id != 0 && family_id != 1) || (scale_mode != 0 && scale_mode != 1))
    return -1;
  const xq::ScaleMode sm = static_cast<xq::ScaleMode>(scale_mode);
  if (sm == xq::ScaleMode::RowF32 && !h_row_scales) return -1;
  const int nb = K / 128;
  const int n_blocks = M * nb;
  const int bb = (family_id == 0) ? xq::vxq::block_bytes_128(tier_idx, sm)
                                  : xq::atxq::block_bytes_128(tier_idx, sm);
  const size_t w_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
  xq::cuda_enc::DevBuf<float> d_W, d_rs;
  xq::cuda_enc::DevBuf<uint8_t> d_out;
  if (!d_W.alloc(w_elems) || !d_out.alloc(out_bytes)) return -2;
  if (!d_W.upload(h_W, w_elems)) return -3;
  if (h_row_scales) {
    if (!d_rs.alloc(static_cast<size_t>(M))) return -2;
    if (!d_rs.upload(h_row_scales, static_cast<size_t>(M))) return -3;
  }
  xq::cuda_enc::launch_encode_trellis_tier(tier_idx, d_W.ptr, n_blocks, family_id, scale_mode, d_rs.ptr, nb, rot_in, d_out.ptr);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return -3;
  return d_out.download(h_out, out_bytes) ? 0 : -3;
}

XQ_ENC_API int xq_encode_trellis_cuda_device(const float* d_W, int M, int K, int tier_idx, int family_id,
                                             int scale_mode, const float* d_row_scales, int rot_in, uint8_t* d_out) {
  if (!d_W || !d_out || M <= 0 || K <= 0 || (K % 128) != 0 || tier_idx < 0 || tier_idx >= xq::kNumTrellisTiers ||
      (family_id != 0 && family_id != 1) || (scale_mode != 0 && scale_mode != 1))
    return -1;
  if (static_cast<xq::ScaleMode>(scale_mode) == xq::ScaleMode::RowF32 && !d_row_scales) return -1;
  const int nb = K / 128;
  const int n_blocks = M * nb;
  xq::cuda_enc::launch_encode_trellis_tier(tier_idx, d_W, n_blocks, family_id, scale_mode, d_row_scales, nb, rot_in, d_out);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

XQ_ENC_API int xq_encode_bxq_mxfp4_cuda(const float* h_W, const float* h_curv, int M, int K, uint8_t* h_out) {
  if (!h_W || !h_out || M <= 0 || K <= 0 || (K % 32) != 0) return -1;
  const int n_blocks = M * (K / 32);
  const size_t w_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t out_bytes = static_cast<size_t>(n_blocks) * 17;
  xq::cuda_enc::DevBuf<float> d_W, d_c;
  xq::cuda_enc::DevBuf<uint8_t> d_out;
  if (!d_W.alloc(w_elems) || !d_out.alloc(out_bytes)) return -2;
  if (!d_W.upload(h_W, w_elems)) return -3;
  if (h_curv) {
    if (!d_c.alloc(w_elems)) return -2;
    if (!d_c.upload(h_curv, w_elems)) return -3;
  }
  const int bs = 256, gs = (n_blocks + bs - 1) / bs;
  xq::cuda_enc::k_encode_bxq_mxfp4<<<gs, bs>>>(d_W.ptr, d_c.ptr, n_blocks, d_out.ptr);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return -3;
  return d_out.download(h_out, out_bytes) ? 0 : -3;
}

XQ_ENC_API int xq_encode_bxq_nvfp4_cuda(const float* h_W, const float* h_curv, int M, int K, float scale2, uint8_t* h_out) {
  if (!h_W || !h_out || M <= 0 || K <= 0 || (K % 64) != 0) return -1;
  const int n_blocks = M * (K / 64);
  const size_t w_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t out_bytes = static_cast<size_t>(n_blocks) * 36;
  xq::cuda_enc::DevBuf<float> d_W, d_c;
  xq::cuda_enc::DevBuf<uint8_t> d_out;
  if (!d_W.alloc(w_elems) || !d_out.alloc(out_bytes)) return -2;
  if (!d_W.upload(h_W, w_elems)) return -3;
  if (h_curv) {
    if (!d_c.alloc(w_elems)) return -2;
    if (!d_c.upload(h_curv, w_elems)) return -3;
  }
  const int bs = 256, gs = (n_blocks + bs - 1) / bs;
  xq::cuda_enc::k_encode_bxq_nvfp4<<<gs, bs>>>(d_W.ptr, d_c.ptr, n_blocks, scale2, d_out.ptr);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return -3;
  return d_out.download(h_out, out_bytes) ? 0 : -3;
}

XQ_ENC_API int xq_encode_bxq_mxfp6_cuda(const float* h_W, const float* h_curv, int M, int K, uint8_t* h_out) {
  if (!h_W || !h_out || M <= 0 || K <= 0 || (K % 32) != 0) return -1;
  const int n_blocks = M * (K / 32);
  const size_t w_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t out_bytes = static_cast<size_t>(n_blocks) * 25;
  xq::cuda_enc::DevBuf<float> d_W, d_c;
  xq::cuda_enc::DevBuf<uint8_t> d_out;
  if (!d_W.alloc(w_elems) || !d_out.alloc(out_bytes)) return -2;
  if (!d_W.upload(h_W, w_elems)) return -3;
  if (h_curv) {
    if (!d_c.alloc(w_elems)) return -2;
    if (!d_c.upload(h_curv, w_elems)) return -3;
  }
  const int bs = 256, gs = (n_blocks + bs - 1) / bs;
  xq::cuda_enc::k_encode_bxq_mxfp6<<<gs, bs>>>(d_W.ptr, d_c.ptr, n_blocks, d_out.ptr);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return -3;
  return d_out.download(h_out, out_bytes) ? 0 : -3;
}

XQ_ENC_API int xq_forge_v2_block128_cuda_device(const float* d_W, const float* d_M4, const float* d_Gupd, const float* d_hdiag,
                                                int M, int tier_idx, int n_scales,
                                                float* d_Qint, float* d_sc, float* d_Q, uint8_t* d_out_blocks) {
  if (!d_W || !d_M4 || !d_Gupd || !d_hdiag || M <= 0 || tier_idx < 0 || tier_idx >= xq::kNumTrellisTiers) return -1;
  xq::cuda_enc::launch_forge_v2_block128(tier_idx, d_W, d_M4, d_Gupd, d_hdiag, M, n_scales, d_Qint, d_sc, d_Q, d_out_blocks);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

XQ_ENC_API int xq_forge_v2_block128_cuda(const float* h_W, const float* h_M4, const float* h_Gupd, const float* h_hdiag,
                                         int M, int tier_idx, int n_scales,
                                         float* h_Qint, float* h_sc, float* h_Q, uint8_t* h_out_blocks) {
  if (!h_W || !h_M4 || !h_Gupd || !h_hdiag || M <= 0 || tier_idx < 0 || tier_idx >= xq::kNumTrellisTiers) return -1;
  const int bb = xq::vxq::block_bytes_128(tier_idx, xq::ScaleMode::Blk128F16);
  const size_t w_elems = static_cast<size_t>(M) * 128;
  xq::cuda_enc::DevBuf<float> d_W, d_M4, d_G, d_h, d_Qi, d_sc, d_Q;
  xq::cuda_enc::DevBuf<uint8_t> d_blk;
  if (!d_W.alloc(w_elems) || !d_M4.alloc(32 * 10) || !d_G.alloc(128 * 128) || !d_h.alloc(128)) return -2;
  if (!d_W.upload(h_W, w_elems) || !d_M4.upload(h_M4, 32 * 10) ||
      !d_G.upload(h_Gupd, 128 * 128) || !d_h.upload(h_hdiag, 128)) return -3;
  if (h_Qint && !d_Qi.alloc(w_elems)) return -2;
  if (h_sc && !d_sc.alloc(static_cast<size_t>(M))) return -2;
  if (h_Q && !d_Q.alloc(w_elems)) return -2;
  if (h_out_blocks && !d_blk.alloc(static_cast<size_t>(M) * static_cast<size_t>(bb))) return -2;
  xq::cuda_enc::launch_forge_v2_block128(tier_idx, d_W.ptr, d_M4.ptr, d_G.ptr, d_h.ptr, M, n_scales,
                                         d_Qi.ptr, d_sc.ptr, d_Q.ptr, d_blk.ptr);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return -3;
  if (h_Qint && !d_Qi.download(h_Qint, w_elems)) return -3;
  if (h_sc && !d_sc.download(h_sc, static_cast<size_t>(M))) return -3;
  if (h_Q && !d_Q.download(h_Q, w_elems)) return -3;
  if (h_out_blocks && !d_blk.download(h_out_blocks, static_cast<size_t>(M) * static_cast<size_t>(bb))) return -3;
  return 0;
}

XQ_ENC_API int xq_forge_v4_block128_cuda_device(const float* d_W, const float* d_M4, const float* d_Gupd,
                                                const float* d_hdiag, const float* d_init_sc,
                                                int M, int tier_idx, int n_scales, int lookahead,
                                                float* d_Qint, float* d_sc, float* d_Q, uint8_t* d_out_blocks) {
  if (!d_W || !d_M4 || !d_Gupd || !d_hdiag || M <= 0 || tier_idx < 0 || tier_idx >= xq::kNumTrellisTiers) return -1;
  if (lookahead <= 4) {
    xq::cuda_enc::launch_forge_v4_block128_la<4>(tier_idx, d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales,
                                                 d_Qint, d_sc, d_Q, d_out_blocks);
  } else {
    xq::cuda_enc::launch_forge_v4_block128_la<6>(tier_idx, d_W, d_M4, d_Gupd, d_hdiag, d_init_sc, M, n_scales,
                                                 d_Qint, d_sc, d_Q, d_out_blocks);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

XQ_ENC_API int xq_forge_v4_block128_cuda(const float* h_W, const float* h_M4, const float* h_Gupd,
                                         const float* h_hdiag, const float* h_init_sc,
                                         int M, int tier_idx, int n_scales, int lookahead,
                                         float* h_Qint, float* h_sc, float* h_Q, uint8_t* h_out_blocks) {
  if (!h_W || !h_M4 || !h_Gupd || !h_hdiag || M <= 0 || tier_idx < 0 || tier_idx >= xq::kNumTrellisTiers) return -1;
  const int bb = xq::vxq::block_bytes_128(tier_idx, xq::ScaleMode::Blk128F16);
  const size_t w_elems = static_cast<size_t>(M) * 128;
  xq::cuda_enc::DevBuf<float> d_W, d_M4, d_G, d_h, d_isc, d_Qi, d_sc, d_Q;
  xq::cuda_enc::DevBuf<uint8_t> d_blk;
  if (!d_W.alloc(w_elems) || !d_M4.alloc(32 * 10) || !d_G.alloc(128 * 128) || !d_h.alloc(128)) return -2;
  if (!d_W.upload(h_W, w_elems) || !d_M4.upload(h_M4, 32 * 10) ||
      !d_G.upload(h_Gupd, 128 * 128) || !d_h.upload(h_hdiag, 128)) return -3;
  if (h_init_sc) {
    if (!d_isc.alloc(static_cast<size_t>(M))) return -2;
    if (!d_isc.upload(h_init_sc, static_cast<size_t>(M))) return -3;
  }
  if (h_Qint && !d_Qi.alloc(w_elems)) return -2;
  if (h_sc && !d_sc.alloc(static_cast<size_t>(M))) return -2;
  if (h_Q && !d_Q.alloc(w_elems)) return -2;
  if (h_out_blocks && !d_blk.alloc(static_cast<size_t>(M) * static_cast<size_t>(bb))) return -2;
  const int rc = xq_forge_v4_block128_cuda_device(
      d_W.ptr, d_M4.ptr, d_G.ptr, d_h.ptr, d_isc.ptr, M, tier_idx, n_scales, lookahead,
      d_Qi.ptr, d_sc.ptr, d_Q.ptr, d_blk.ptr);
  if (rc != 0 || cudaDeviceSynchronize() != cudaSuccess) return -3;
  if (h_Qint && !d_Qi.download(h_Qint, w_elems)) return -3;
  if (h_sc && !d_sc.download(h_sc, static_cast<size_t>(M))) return -3;
  if (h_Q && !d_Q.download(h_Q, w_elems)) return -3;
  if (h_out_blocks && !d_blk.download(h_out_blocks, static_cast<size_t>(M) * static_cast<size_t>(bb))) return -3;
  return 0;
}

XQ_ENC_API int xq_encode_txq_w16_fisher_cuda_device(const float* d_W, const float* d_sc, const float* d_h,
                                                    const float* d_hrow, int n_tiles, int kS,
                                                    uint32_t* d_tiles, float* d_Qint, float* d_Q) {
  if (!d_W || !d_sc || n_tiles <= 0 || kS < 3 || kS > 8) return -1;
  switch (kS) {
    case 3: return xq::cuda_enc::launch_encode_txq_w16_t<3>(d_W, d_sc, d_h, d_hrow, n_tiles, d_tiles, d_Qint, d_Q);
    case 4: return xq::cuda_enc::launch_encode_txq_w16_t<4>(d_W, d_sc, d_h, d_hrow, n_tiles, d_tiles, d_Qint, d_Q);
    case 5: return xq::cuda_enc::launch_encode_txq_w16_t<5>(d_W, d_sc, d_h, d_hrow, n_tiles, d_tiles, d_Qint, d_Q);
    case 6: return xq::cuda_enc::launch_encode_txq_w16_t<6>(d_W, d_sc, d_h, d_hrow, n_tiles, d_tiles, d_Qint, d_Q);
    case 7: return xq::cuda_enc::launch_encode_txq_w16_t<7>(d_W, d_sc, d_h, d_hrow, n_tiles, d_tiles, d_Qint, d_Q);
    case 8: return xq::cuda_enc::launch_encode_txq_w16_t<8>(d_W, d_sc, d_h, d_hrow, n_tiles, d_tiles, d_Qint, d_Q);
    default: return -1;
  }
}

XQ_ENC_API int xq_encode_txq_w16_cuda_device(const float* d_W, const float* d_sc, const float* d_h, int n_tiles, int kS,
                                             uint32_t* d_tiles, float* d_Qint, float* d_Q) {
  return xq_encode_txq_w16_fisher_cuda_device(d_W, d_sc, d_h, nullptr, n_tiles, kS, d_tiles, d_Qint, d_Q);
}

XQ_ENC_API int xq_encode_txq_w16_fisher_cuda(const float* h_W, const float* h_sc, const float* h_h,
                                             const float* h_hrow, int n_tiles, int kS,
                                             uint32_t* h_tiles, float* h_Qint, float* h_Q) {
  if (!h_W || !h_sc || n_tiles <= 0 || kS < 3 || kS > 8) return -1;
  // Fail closed on non-finite host inputs so bitstreams never silently diverge from weights.
  const size_t w_elems = static_cast<size_t>(n_tiles) * 256;
  const size_t hr_elems = static_cast<size_t>(n_tiles) * 16;
  for (int t = 0; t < n_tiles; ++t) {
    if (!std::isfinite(h_sc[t])) return -1;
  }
  for (size_t i = 0; i < w_elems; ++i) {
    if (!std::isfinite(h_W[i])) return -1;
  }
  if (h_h) {
    for (int i = 0; i < 256; ++i) {
      if (!std::isfinite(h_h[i])) return -1;
    }
  }
  if (h_hrow) {
    for (size_t i = 0; i < hr_elems; ++i) {
      if (!std::isfinite(h_hrow[i])) return -1;
    }
  }
  const int n_words = xq::txq::txq_tile_words(kS);
  const size_t t_words = static_cast<size_t>(n_tiles) * static_cast<size_t>(n_words);
  xq::cuda_enc::DevBuf<float> d_W, d_sc, d_h, d_hrow, d_Qi, d_Q;
  xq::cuda_enc::DevBuf<uint32_t> d_t;
  if (!d_W.alloc(w_elems) || !d_sc.alloc(static_cast<size_t>(n_tiles))) return -2;
  if (!d_W.upload(h_W, w_elems) || !d_sc.upload(h_sc, static_cast<size_t>(n_tiles))) return -3;
  if (h_h) {
    if (!d_h.alloc(256)) return -2;
    if (!d_h.upload(h_h, 256)) return -3;
  }
  if (h_hrow) {
    if (!d_hrow.alloc(hr_elems)) return -2;
    if (!d_hrow.upload(h_hrow, hr_elems)) return -3;
  }
  if (h_tiles && !d_t.alloc(t_words)) return -2;
  if (h_Qint && !d_Qi.alloc(w_elems)) return -2;
  if (h_Q && !d_Q.alloc(w_elems)) return -2;
  const int rc = xq_encode_txq_w16_fisher_cuda_device(
      d_W.ptr, d_sc.ptr, d_h.ptr, d_hrow.ptr, n_tiles, kS, d_t.ptr, d_Qi.ptr, d_Q.ptr);
  if (rc != 0) return rc;
  if (h_tiles && !d_t.download(h_tiles, t_words)) return -3;
  if (h_Qint && !d_Qi.download(h_Qint, w_elems)) return -3;
  if (h_Q && !d_Q.download(h_Q, w_elems)) return -3;
  return 0;
}

XQ_ENC_API int xq_encode_txq_w16_cuda(const float* h_W, const float* h_sc, const float* h_h, int n_tiles, int kS,
                                      uint32_t* h_tiles, float* h_Qint, float* h_Q) {
  return xq_encode_txq_w16_fisher_cuda(h_W, h_sc, h_h, nullptr, n_tiles, kS, h_tiles, h_Qint, h_Q);
}

XQ_ENC_API void xq_txq_release_workspace() {
  int orig_dev = -1;
  const bool had_dev = (cudaGetDevice(&orig_dev) == cudaSuccess);
  for (int d = 0; d < xq::cuda_enc::kMaxTxqDevs; ++d) {
    std::lock_guard<std::mutex> lock(xq::cuda_enc::g_txq_slots[d].mtx);
    if (xq::cuda_enc::g_txq_slots[d].ws.has_allocs()) {
      if (cudaSetDevice(d) == cudaSuccess) {
        cudaStreamSynchronize(0);
        xq::cuda_enc::g_txq_slots[d].ws.release();
      }
    }
  }
  if (had_dev && orig_dev >= 0) cudaSetDevice(orig_dev);
}

}  // extern "C"

#if defined(XQ_ENC_MAIN)

template <int TIER_IDX>
static bool test_gpu_tier_parity(const std::vector<float>& W, int M, int K) {
  using namespace xq;
  const int nb = K / 128;
  const int m_tiles = M >> 3;
  const TrellisTierSpec& sp = kTrellisTiers[TIER_IDX];
  const int bb = vxq::block_bytes_128(TIER_IDX, ScaleMode::Blk128F16);

  std::vector<uint8_t> vxq_blk(static_cast<size_t>(M) * nb * bb);
  std::vector<uint8_t> vxq_qp(vxq_blk.size());
  if (xq_encode_trellis_cuda(W.data(), M, K, TIER_IDX, 0, 1, nullptr, 128, vxq_blk.data()) != 0) return false;
  vxq::pack_vxq_matrix_qp(TIER_IDX, ScaleMode::Blk128F16, vxq_blk.data(), static_cast<int64_t>(nb) * bb, vxq_qp.data(), M, nb);

  uint8_t* d_qp = nullptr; float* d_rot = nullptr;
  cudaMalloc(&d_qp, vxq_qp.size());
  cudaMalloc(&d_rot, static_cast<size_t>(M) * K * sizeof(float));
  cudaMemcpy(d_qp, vxq_qp.data(), vxq_qp.size(), cudaMemcpyHostToDevice);
  cuda_enc::k_verify_vxq_qp_decode_h2<TIER_IDX><<<m_tiles * nb, 32>>>(d_qp, m_tiles, nb, d_rot);
  cudaDeviceSynchronize();
  std::vector<float> gpu_rot(static_cast<size_t>(M) * K);
  cudaMemcpy(gpu_rot.data(), d_rot, gpu_rot.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_qp);

  double sig = 0.0, err = 0.0;
  float max_diff = 0.0f;
  for (int r = 0; r < M; ++r) {
    for (int b = 0; b < nb; ++b) {
      float cpu_rot[128], cpu_rec[128];
      const uint8_t* bp = vxq_blk.data() + static_cast<size_t>(r * nb + b) * bb;
      vxq::decode_block128_rot(TIER_IDX, bp, ScaleMode::Blk128F16, 1.0f, cpu_rot);
      std::memcpy(cpu_rec, cpu_rot, sizeof(cpu_rec));
      rot128_inv(cpu_rec);
      for (int i = 0; i < 128; ++i) {
        const float gd = gpu_rot[static_cast<size_t>(r) * K + b * 128 + i];
        max_diff = std::max(max_diff, std::fabs(gd - cpu_rot[i]));
        const float wv = W[static_cast<size_t>(r) * K + b * 128 + i];
        sig += wv * wv;
        err += (wv - cpu_rec[i]) * (wv - cpu_rec[i]);
      }
    }
  }
  const double vxq_sqnr = 10.0 * std::log10(sig / (err + 1e-30));

  std::vector<uint8_t> atxq_blk(static_cast<size_t>(M) * nb * bb);
  std::vector<uint8_t> atxq_ap(atxq_blk.size());
  if (xq_encode_trellis_cuda(W.data(), M, K, TIER_IDX, 1, 1, nullptr, 128, atxq_blk.data()) != 0) return false;
  atxq::pack_atxq_matrix_adapair(TIER_IDX, ScaleMode::Blk128F16, atxq_blk.data(), static_cast<int64_t>(nb) * bb, atxq_ap.data(), M, nb);

  uint8_t* d_ap = nullptr;
  cudaMalloc(&d_ap, atxq_ap.size());
  cudaMemcpy(d_ap, atxq_ap.data(), atxq_ap.size(), cudaMemcpyHostToDevice);
  std::vector<float> gpu_u8(static_cast<size_t>(M) * K), gpu_s8(static_cast<size_t>(M) * K);
  cuda_enc::k_verify_atxq_adapair_decode<TIER_IDX, false><<<m_tiles * nb, 32>>>(d_ap, m_tiles, nb, d_rot);
  cudaDeviceSynchronize();
  cudaMemcpy(gpu_u8.data(), d_rot, gpu_u8.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cuda_enc::k_verify_atxq_adapair_decode<TIER_IDX, true><<<m_tiles * nb, 32>>>(d_ap, m_tiles, nb, d_rot);
  cudaDeviceSynchronize();
  cudaMemcpy(gpu_s8.data(), d_rot, gpu_s8.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_ap); cudaFree(d_rot);

  double a_err = 0.0;
  float max_du8 = 0.0f, max_ds8 = 0.0f;
  for (int r = 0; r < M; ++r) {
    for (int b = 0; b < nb; ++b) {
      float cpu_rot[128], cpu_rec[128];
      const uint8_t* bp = atxq_blk.data() + static_cast<size_t>(r * nb + b) * bb;
      atxq::decode_block128_rot(TIER_IDX, bp, ScaleMode::Blk128F16, 1.0f, cpu_rot);
      std::memcpy(cpu_rec, cpu_rot, sizeof(cpu_rec));
      rot128_inv(cpu_rec);
      for (int i = 0; i < 128; ++i) {
        const size_t idx = static_cast<size_t>(r) * K + b * 128 + i;
        max_du8 = std::max(max_du8, std::fabs(gpu_u8[idx] - cpu_rot[i]));
        max_ds8 = std::max(max_ds8, std::fabs(gpu_s8[idx] - cpu_rot[i]));
        a_err += (W[idx] - cpu_rec[i]) * (W[idx] - cpu_rec[i]);
      }
    }
  }
  const double atxq_sqnr = 10.0 * std::log10(sig / (a_err + 1e-30));
  const double min_expected = sp.bpw_x2 * 2.5 - 0.5;
  const bool pass = (max_diff == 0.0f && max_du8 == 0.0f && max_ds8 == 0.0f &&
                     vxq_sqnr >= min_expected && atxq_sqnr >= min_expected);
  std::printf("  [%s] %-9s (%3.1fb, ctr=%3d, max=%3d) | VXQ_0x6000=%5.2f dB (diff=%.1e) | ATXQ_u8/s8=%5.2f dB (diff=%.1e/%.1e)\n",
              pass ? "PASS" : "FAIL", sp.name, sp.bpw_x2 * 0.5, sp.center_u8, sp.max_u8,
              vxq_sqnr, max_diff, atxq_sqnr, max_du8, max_ds8);
  return pass;
}

template <int KS>
static bool test_gpu_txq_parity(const std::vector<float>& W, int M, int K) {
  using namespace xq;
  const int n_kt = K / 16;
  const int n_strips = M / 16;
  const int n_tiles = n_strips * n_kt;
  const int n_words = txq::txq_tile_words(KS);
  const txq::TxqTierSpec& sp = txq::kTxqTiers[KS - 3];

  std::vector<float> tiles(static_cast<size_t>(n_tiles) * 256);
  for (int s = 0; s < n_strips; ++s)
    for (int kt = 0; kt < n_kt; ++kt)
      for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
          tiles[(static_cast<size_t>(s) * n_kt + kt) * 256 + r * 16 + c] =
              W[static_cast<size_t>(s * 16 + r) * K + kt * 16 + c];

  const float d_nom = sp.nominal_scale_mult / txq::kTxqIh4Std;
  std::vector<float> scales(n_tiles, d_nom);
  std::vector<uint32_t> packed(static_cast<size_t>(n_tiles) * n_words);
  std::vector<float> q_int(static_cast<size_t>(n_tiles) * 256);
  std::vector<float> q_out(static_cast<size_t>(n_tiles) * 256);
  if (xq_encode_txq_w16_cuda(tiles.data(), scales.data(), nullptr, n_tiles, KS,
                             packed.data(), q_int.data(), q_out.data()) != 0) return false;

  // 1. CPU decode parity (`txq::decode_txq_tile_s8`) vs GPU encoder `Q_int` + Gaussian SQNR
  float max_code_diff = 0.0f;
  double sig = 0.0, err = 0.0;
  std::vector<int8_t> W_s8(static_cast<size_t>(M) * K);
  for (int s = 0; s < n_strips; ++s) {
    for (int kt = 0; kt < n_kt; ++kt) {
      const int tidx = s * n_kt + kt;
      int8_t dec256[256];
      txq::decode_txq_tile_s8(packed.data() + static_cast<size_t>(tidx) * n_words, KS, dec256);
      for (int i = 0; i < 256; ++i) {
        const float gi = q_int[static_cast<size_t>(tidx) * 256 + i];
        max_code_diff = std::max(max_code_diff, std::fabs(gi - static_cast<float>(dec256[i])));
        const float wv = tiles[static_cast<size_t>(tidx) * 256 + i];
        const float qv = static_cast<float>(dec256[i]) * d_nom;
        sig += wv * wv;
        err += (wv - qv) * (wv - qv);
        const int r = i >> 4, c = i & 15;
        W_s8[static_cast<size_t>(s * 16 + r) * K + kt * 16 + c] = dec256[i];
      }
    }
  }
  const double sqnr = 10.0 * std::log10(sig / (err + 1e-30));

  // 2. Production GPU R=1 `k_txq_gemv_r1_dp4a<KS>` parity vs exact CPU integer dot product!
  std::mt19937 rng(4242 + KS);
  std::uniform_int_distribution<int> ud(-64, 64);
  std::vector<int8_t> h_X(K);
  for (int i = 0; i < K; ++i) h_X[i] = static_cast<int8_t>(ud(rng));
  std::vector<float> h_rs(M, d_nom), h_Y_gpu(M, 0.0f), h_Y_cpu(M, 0.0f);
  const float x_scale = 0.0125f;
  for (int r = 0; r < M; ++r) {
    int32_t acc = 0;
    for (int c = 0; c < K; ++c) acc += static_cast<int32_t>(W_s8[static_cast<size_t>(r) * K + c]) * static_cast<int32_t>(h_X[c]);
    h_Y_cpu[r] = static_cast<float>(acc) * h_rs[r] * x_scale;
  }
  uint32_t* d_W = nullptr; float *d_rs = nullptr, *d_Y = nullptr; int8_t* d_X = nullptr;
  cudaMalloc(&d_W, packed.size() * sizeof(uint32_t));
  cudaMalloc(&d_rs, M * sizeof(float));
  cudaMalloc(&d_X, K * sizeof(int8_t));
  cudaMalloc(&d_Y, M * sizeof(float));
  cudaMemcpy(d_W, packed.data(), packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_rs, h_rs.data(), M * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_X, h_X.data(), K * sizeof(int8_t), cudaMemcpyHostToDevice);
  txq::k_txq_gemv_r1_dp4a<KS><<<n_strips, 128>>>(d_W, d_rs, d_X, x_scale, d_Y, M, K);
  cudaDeviceSynchronize();
  cudaMemcpy(h_Y_gpu.data(), d_Y, M * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_W); cudaFree(d_rs); cudaFree(d_X); cudaFree(d_Y);

  float max_gemv_diff = 0.0f;
  for (int r = 0; r < M; ++r) max_gemv_diff = std::max(max_gemv_diff, std::fabs(h_Y_gpu[r] - h_Y_cpu[r]));

  const double min_sqnr = 8.1 + (KS - 3) * 2.9;
  // 3. On sm_80+, also verify production batched Direct INT8 IMMA kernel `k_txq_imma_k64<KS, 16, 1>` (M=64, N=16)!
  float max_imma_diff = 0.0f;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major >= 8 && (M % 64) == 0) {
    constexpr int NBATCH = 16;
    std::vector<int8_t> h_Xb(NBATCH * K);
    std::vector<float> h_xs(NBATCH, x_scale), h_Yb_gpu(NBATCH * M, 0.0f), h_Yb_cpu(NBATCH * M, 0.0f);
    for (int i = 0; i < NBATCH * K; ++i) h_Xb[i] = static_cast<int8_t>(ud(rng));
    for (int n = 0; n < NBATCH; ++n) {
      for (int r = 0; r < M; ++r) {
        int32_t acc = 0;
        for (int c = 0; c < K; ++c)
          acc += static_cast<int32_t>(W_s8[static_cast<size_t>(r) * K + c]) *
                 static_cast<int32_t>(h_Xb[static_cast<size_t>(n) * K + c]);
        h_Yb_cpu[static_cast<size_t>(n) * M + r] = static_cast<float>(acc) * h_rs[r] * h_xs[n];
      }
    }
    uint32_t* d_W2 = nullptr; float *d_rs2 = nullptr, *d_xs2 = nullptr, *d_Y2 = nullptr; int8_t* d_X2 = nullptr;
    cudaMalloc(&d_W2, packed.size() * sizeof(uint32_t));
    cudaMalloc(&d_rs2, M * sizeof(float));
    cudaMalloc(&d_xs2, NBATCH * sizeof(float));
    cudaMalloc(&d_X2, h_Xb.size() * sizeof(int8_t));
    cudaMalloc(&d_Y2, h_Yb_gpu.size() * sizeof(float));
    cudaMemcpy(d_W2, packed.data(), packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rs2, h_rs.data(), M * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xs2, h_xs.data(), NBATCH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_X2, h_Xb.data(), h_Xb.size() * sizeof(int8_t), cudaMemcpyHostToDevice);
    dim3 g2(M / 64, NBATCH / 16, 1);
    txq::k_txq_imma_k64<KS, 16, 1><<<g2, 128>>>(d_W2, d_rs2, d_X2, d_xs2, d_Y2, M, NBATCH, K);
    cudaDeviceSynchronize();
    cudaMemcpy(h_Yb_gpu.data(), d_Y2, h_Yb_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_W2); cudaFree(d_rs2); cudaFree(d_xs2); cudaFree(d_X2); cudaFree(d_Y2);
    for (size_t i = 0; i < h_Yb_gpu.size(); ++i)
      max_imma_diff = std::max(max_imma_diff, std::fabs(h_Yb_gpu[i] - h_Yb_cpu[i]));
  }
  const bool pass = (max_code_diff == 0.0f && max_gemv_diff == 0.0f && max_imma_diff == 0.0f && sqnr >= min_sqnr);
  std::printf("  [%s] %-9s (kS=%d, S=%4d, %3d B/tile) | SQNR=%5.2f dB | ring=%.1e | dp4a=%.1e | imma=%.1e\n",
              pass ? "PASS" : "FAIL", sp.name, KS, sp.n_states, sp.tile_bytes, sqnr, max_code_diff, max_gemv_diff, max_imma_diff);
  return pass;
}

static bool test_gpu_forge_v2_parity() {
  using namespace xq;
  constexpr int M = 16, TIER_IDX = 12;
  const int bb = vxq::block_bytes_128(TIER_IDX, ScaleMode::Blk128F16);
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> W(M * 128), M4(32 * 10, 0.0f), G_upd(128 * 128, 0.0f), h_diag(128, 1.0f);
  for (float& v : W) v = nd(rng);
  for (int t = 0; t < 32; ++t) {
    const float diag = 1.0f + 0.1f * static_cast<float>(t & 3);
    M4[t * 10 + 0] = diag; M4[t * 10 + 1] = diag; M4[t * 10 + 2] = diag; M4[t * 10 + 3] = diag;
    M4[t * 10 + 4] = 0.15f; M4[t * 10 + 7] = -0.10f; M4[t * 10 + 9] = 0.12f;
    for (int k = 0; k < 4; ++k) h_diag[t * 4 + k] = diag;
    if (t < 31) G_upd[(t * 4 + 3) * 128 + (t + 1) * 4] = 0.15f;
  }
  std::vector<float> Qint(M * 128), sc(M), Q(M * 128);
  std::vector<uint8_t> blks(M * bb);
  if (xq_forge_v2_block128_cuda(W.data(), M4.data(), G_upd.data(), h_diag.data(), M, TIER_IDX, 3,
                                Qint.data(), sc.data(), Q.data(), blks.data()) != 0) return false;
  float max_diff = 0.0f;
  for (int r = 0; r < M; ++r) {
    float dec_rot[128];
    vxq::decode_block128_rot(TIER_IDX, blks.data() + static_cast<size_t>(r) * bb, ScaleMode::Blk128F16, 1.0f, dec_rot);
    for (int st = 0; st < 32; ++st) {
      const int q = st >> 3, s = st & 7;
      const int col = vxq::slice_step_col128(q, s);
      for (int k = 0; k < 4; ++k) {
        max_diff = std::max(max_diff, std::fabs(dec_rot[col + k] - Q[static_cast<size_t>(r) * 128 + st * 4 + k]));
      }
    }
  }
  const bool pass = (max_diff == 0.0f);
  std::printf("  [%s] XQ-Forge v2 causal Step-4 LDLQ GPU->packed-Blk128F16 parity (diff=%.1e)\n",
              pass ? "PASS" : "FAIL", max_diff);
  return pass;
}

static bool test_gpu_forge_v4_parity() {
  using namespace xq;
  constexpr int M = 16, TIER_IDX = 3;  // VXQ_T2.0
  const int bb = vxq::block_bytes_128(TIER_IDX, ScaleMode::Blk128F16);
  std::mt19937 rng(779);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> W(M * 128), M4(32 * 10, 0.0f), G_upd(128 * 128, 0.0f), h_diag(128, 1.0f);
  for (float& v : W) v = nd(rng);
  for (int t = 0; t < 32; ++t) {
    const float diag = 1.0f + 0.1f * static_cast<float>(t & 3);
    M4[t * 10 + 0] = diag; M4[t * 10 + 1] = diag; M4[t * 10 + 2] = diag; M4[t * 10 + 3] = diag;
    M4[t * 10 + 4] = 0.15f; M4[t * 10 + 7] = -0.10f; M4[t * 10 + 9] = 0.12f;
    for (int k = 0; k < 4; ++k) h_diag[t * 4 + k] = diag;
    if (t < 31) G_upd[(t * 4 + 3) * 128 + (t + 1) * 4] = 0.15f;
  }
  std::vector<float> Qint(M * 128), sc(M), Q(M * 128), Q2(M * 128);
  std::vector<uint8_t> blks(M * bb);
  if (xq_forge_v4_block128_cuda(W.data(), M4.data(), G_upd.data(), h_diag.data(), nullptr, M, TIER_IDX, 3, 6,
                                Qint.data(), sc.data(), Q.data(), blks.data()) != 0) return false;
  float max_diff = 0.0f;
  for (int r = 0; r < M; ++r) {
    float dec_rot[128];
    vxq::decode_block128_rot(TIER_IDX, blks.data() + static_cast<size_t>(r) * bb, ScaleMode::Blk128F16, 1.0f, dec_rot);
    for (int st = 0; st < 32; ++st) {
      const int q = st >> 3, s = st & 7;
      const int col = vxq::slice_step_col128(q, s);
      for (int k = 0; k < 4; ++k) {
        max_diff = std::max(max_diff, std::fabs(dec_rot[col + k] - Q[static_cast<size_t>(r) * 128 + st * 4 + k]));
      }
    }
  }
  // Also test refined-scale `d_init_sc` path (LA=4, n_scales=1):
  if (xq_forge_v4_block128_cuda(W.data(), M4.data(), G_upd.data(), h_diag.data(), sc.data(), M, TIER_IDX, 1, 4,
                                nullptr, nullptr, Q2.data(), blks.data()) != 0) return false;
  for (int r = 0; r < M; ++r) {
    float dec_rot[128];
    vxq::decode_block128_rot(TIER_IDX, blks.data() + static_cast<size_t>(r) * bb, ScaleMode::Blk128F16, 1.0f, dec_rot);
    for (int st = 0; st < 32; ++st) {
      const int q = st >> 3, s = st & 7;
      const int col = vxq::slice_step_col128(q, s);
      for (int k = 0; k < 4; ++k) {
        max_diff = std::max(max_diff, std::fabs(dec_rot[col + k] - Q2[static_cast<size_t>(r) * 128 + st * 4 + k]));
      }
    }
  }
  const bool pass = (max_diff == 0.0f);
  std::printf("  [%s] XQ-Forge v4 Beam-32/LA-6 + d_init_sc GPU->packed-Blk128F16 parity (diff=%.1e)\n",
              pass ? "PASS" : "FAIL", max_diff);
  return pass;
}

__global__ void k_test_xq_kv_v2_device_val(const uint8_t* codes, uint16_t unit_f16, int v_bits, float* out128) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    xq::kv::decode_val_head128_centered_rot(codes, unit_f16, v_bits, out128);
  }
}

static bool test_gpu_xq_kv_v2_device() {
  float v_in[128], mu_v[128];
  for (int i = 0; i < 128; ++i) {
    mu_v[i] = 0.25f * static_cast<float>((i % 7) - 3);
    v_in[i] = mu_v[i] + 0.1f * static_cast<float>(((i * 13) % 17) - 8);
  }
  uint8_t* d_codes = nullptr;
  float* d_out = nullptr;
  if (cudaMalloc(&d_codes, 64) != cudaSuccess || cudaMalloc(&d_out, 128 * sizeof(float)) != cudaSuccess) {
    if (d_codes) cudaFree(d_codes);
    if (d_out) cudaFree(d_out);
    return false;
  }
  float max_diff = 0.0f;
  bool ok = true;
  for (int bits : {2, 3, 4}) {
    uint8_t h_codes[64] = {};
    uint16_t h_unit = 0u;
    xq::kv::encode_val_head128_centered(v_in, mu_v, bits, h_codes, h_unit);
    float h_ref[128] = {}, h_gpu[128] = {};
    xq::kv::decode_val_head128_centered_rot(h_codes, h_unit, bits, h_ref);
    cudaMemcpy(d_codes, h_codes, 64, cudaMemcpyHostToDevice);
    k_test_xq_kv_v2_device_val<<<1, 1>>>(d_codes, h_unit, bits, d_out);
    if (cudaDeviceSynchronize() != cudaSuccess) ok = false;
    cudaMemcpy(h_gpu, d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 128; ++i) max_diff = std::max(max_diff, std::fabs(h_ref[i] - h_gpu[i]));
  }
  cudaFree(d_codes);
  cudaFree(d_out);
  const bool pass = ok && (max_diff == 0.0f);
  std::printf("  [%s] XQ-KV v2 device decode_val_head128_centered_rot (2/3/4-bit) GPU==CPU parity (diff=%.1e)\n",
              pass ? "PASS" : "FAIL", max_diff);
  return pass;
}

int main() {
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  std::printf("=== XQ v4.0 Turbo GPU Verification (%s, sm_%d%d) ===\n",
              prop.name, prop.major, prop.minor);

  const int M = 64, K = 512;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> W(static_cast<size_t>(M) * K);
  for (float& v : W) v = nd(rng);

  bool ok = true;
  ok &= test_gpu_tier_parity< 0>(W, M, K);
  ok &= test_gpu_tier_parity< 1>(W, M, K);
  ok &= test_gpu_tier_parity< 2>(W, M, K);
  ok &= test_gpu_tier_parity< 3>(W, M, K);
  ok &= test_gpu_tier_parity< 4>(W, M, K);
  ok &= test_gpu_tier_parity< 5>(W, M, K);
  ok &= test_gpu_tier_parity< 6>(W, M, K);
  ok &= test_gpu_tier_parity< 7>(W, M, K);
  ok &= test_gpu_tier_parity< 8>(W, M, K);
  ok &= test_gpu_tier_parity< 9>(W, M, K);
  ok &= test_gpu_tier_parity<10>(W, M, K);
  ok &= test_gpu_tier_parity<11>(W, M, K);
  ok &= test_gpu_tier_parity<12>(W, M, K);

  ok &= test_gpu_txq_parity<3>(W, M, K);
  ok &= test_gpu_txq_parity<4>(W, M, K);
  ok &= test_gpu_txq_parity<5>(W, M, K);
  ok &= test_gpu_txq_parity<6>(W, M, K);
  ok &= test_gpu_txq_parity<7>(W, M, K);
  ok &= test_gpu_txq_parity<8>(W, M, K);
  ok &= test_gpu_forge_v2_parity();
  ok &= test_gpu_forge_v4_parity();
  ok &= test_gpu_xq_kv_v2_device();

  std::vector<uint8_t> gpu_m4(static_cast<size_t>(M) * (K / 32) * 17), cpu_m4(gpu_m4.size());
  xq_encode_bxq_mxfp4_cuda(W.data(), nullptr, M, K, gpu_m4.data());
  for (int b = 0; b < M * (K / 32); ++b)
    xq::bxq::encode_block_mxfp4_hmultiscale(W.data() + b * 32, nullptr, cpu_m4.data() + b * 17);
  bool m4_exact = (gpu_m4 == cpu_m4);
  // Regression: IEEE-754 FMA-free tie-break parity on [0.205f, 3.52f, 0, ...] (must select exp=127 on both GPU & CPU)
  {
    std::vector<float> w_fma(32, 0.0f);
    w_fma[0] = 0.205f;
    w_fma[1] = 3.52f;
    std::vector<uint8_t> g_fma(17, 0u), c_fma(17, 0u);
    xq_encode_bxq_mxfp4_cuda(w_fma.data(), nullptr, 1, 32, g_fma.data());
    xq::bxq::encode_block_mxfp4_hmultiscale(w_fma.data(), nullptr, c_fma.data());
    if (g_fma != c_fma || g_fma[0] != 127u) m4_exact = false;
  }

  std::vector<uint8_t> gpu_fp4(static_cast<size_t>(M) * (K / 64) * 36), cpu_fp4(gpu_fp4.size());
  xq_encode_bxq_nvfp4_cuda(W.data(), nullptr, M, K, 0.25f, gpu_fp4.data());
  for (int b = 0; b < M * (K / 64); ++b)
    xq::bxq::encode_block_nvfp4_hmultiscale(W.data() + b * 64, nullptr, 0.25f, cpu_fp4.data() + b * 36);
  const bool fp4_exact = (gpu_fp4 == cpu_fp4);

  std::vector<uint8_t> gpu_fp6(static_cast<size_t>(M) * (K / 32) * 25), cpu_fp6(gpu_fp6.size());
  xq_encode_bxq_mxfp6_cuda(W.data(), nullptr, M, K, gpu_fp6.data());
  for (int b = 0; b < M * (K / 32); ++b)
    xq::bxq::encode_block_mxfp6_e2m3(W.data() + b * 32, nullptr, cpu_fp6.data() + b * 25);
  const bool fp6_exact = (gpu_fp6 == cpu_fp6);

  std::printf("  [%s] BXQ-MXFP4 | [%s] BXQ-NVFP4 | [%s] BXQ-FP6-E2M3 GPU==CPU byte-exact parity\n",
              m4_exact ? "PASS" : "FAIL", fp4_exact ? "PASS" : "FAIL", fp6_exact ? "PASS" : "FAIL");
  ok &= m4_exact && fp4_exact && fp6_exact;

  // Fail-closed GPU edge-case test: all-zero, NaN, +Inf, and extreme +-1e4 blocks must produce 100% finite output!
  {
    std::vector<float> W_edge(4 * 128, 0.0f);
    W_edge[128 + 0] = std::nanf("");
    W_edge[256 + 0] = std::numeric_limits<float>::infinity();
    W_edge[384 + 0] = 1.0e4f; W_edge[384 + 1] = -1.0e4f;
    std::vector<uint8_t> out_t(4 * xq::vxq::block_bytes_128(12, xq::ScaleMode::Blk128F16));
    xq_encode_trellis_cuda(W_edge.data(), 4, 128, 12, 0, 1, nullptr, 128, out_t.data());
    bool edge_ok = true;
    for (int b = 0; b < 4; ++b) {
      float rec[128];
      xq::vxq::dequant_block128(12, out_t.data() + b * xq::vxq::block_bytes_128(12, xq::ScaleMode::Blk128F16),
                                xq::ScaleMode::Blk128F16, 1.0f, 128, rec);
      for (int i = 0; i < 128; ++i) {
        if (!std::isfinite(rec[i])) edge_ok = false;
        if (b < 3 && rec[i] != 0.0f) edge_ok = false;
      }
    }
    std::vector<uint8_t> out_m4(16 * 17), out_4(8 * 36), out_6(16 * 25);
    xq_encode_bxq_mxfp4_cuda(W_edge.data(), nullptr, 4, 128, out_m4.data());
    xq_encode_bxq_nvfp4_cuda(W_edge.data(), nullptr, 4, 128, 1.0f, out_4.data());
    xq_encode_bxq_mxfp6_cuda(W_edge.data(), nullptr, 4, 128, out_6.data());
    for (int b = 0; b < 12; ++b) {
      float rm4[32]; xq::bxq::decode_block_mxfp4(out_m4.data() + b * 17, rm4);
      for (int i = 0; i < 32; ++i) if (!std::isfinite(rm4[i])) edge_ok = false;
    }
    for (int b = 0; b < 6; ++b) {
      float r4[64]; xq::bxq::decode_block_nvfp4(out_4.data() + b * 36, 1.0f, r4);
      for (int i = 0; i < 64; ++i) if (!std::isfinite(r4[i])) edge_ok = false;
    }
    for (int b = 0; b < 12; ++b) {
      float r6[32]; xq::bxq::decode_block_mxfp6_e2m3(out_6.data() + b * 25, r6);
      for (int i = 0; i < 32; ++i) if (!std::isfinite(r6[i])) edge_ok = false;
    }
    // Regression: RowF32 null row_scales must fail closed (-1), and zero block under positive row_scale must decode near 0 (never -21!)
    {
      std::vector<float> w_row(256, 0.0f);
      for (int i = 128; i < 256; ++i) w_row[i] = 1.0f;
      const int bb_r = xq::vxq::block_bytes_128(12, xq::ScaleMode::RowF32);
      std::vector<uint8_t> out_r(2 * bb_r, 0u);
      if (xq_encode_trellis_cuda(w_row.data(), 1, 256, 12, 0, 0, nullptr, 128, out_r.data()) != -1) edge_ok = false;
      const float rs = 1.0f;
      if (xq_encode_trellis_cuda(w_row.data(), 1, 256, 12, 0, 0, &rs, 128, out_r.data()) != 0) edge_ok = false;
      float dec0[128];
      xq::vxq::dequant_block128(12, out_r.data(), xq::ScaleMode::RowF32, rs, 128, dec0);
      float max_z = 0.0f;
      for (int i = 0; i < 128; ++i) max_z = std::max(max_z, std::fabs(dec0[i]));
      if (!(max_z < 2.0f)) edge_ok = false;
    }
    // Regression: BXQ-NVFP4 all-underflow subblock (0.001f @ scale2=1.0) & Forge tiny 1e-7f must emit clean zeros (no UB)
    {
      std::vector<float> w_tiny64(64, 0.001f);
      std::vector<uint8_t> g_t4(36, 0xAAu), c_t4(36, 0x55u);
      if (xq_encode_bxq_nvfp4_cuda(w_tiny64.data(), nullptr, 1, 64, 1.0f, g_t4.data()) != 0) edge_ok = false;
      xq::bxq::encode_block_nvfp4_hmultiscale(w_tiny64.data(), nullptr, 1.0f, c_t4.data());
      if (g_t4 != c_t4) edge_ok = false;
      for (uint8_t b : g_t4) if (b != 0u) edge_ok = false;

      std::vector<float> w_tiny128(128, 1e-7f), m4_z(32 * 10, 0.0f), g_z(128 * 128, 0.0f), h_o(128, 1.0f);
      for (int t = 0; t < 32; ++t) m4_z[t * 10 + 0] = m4_z[t * 10 + 1] = m4_z[t * 10 + 2] = m4_z[t * 10 + 3] = 1.0f;
      float q_tiny[128], sc_tiny = 1.0f;
      std::vector<uint8_t> b_tiny(xq::vxq::block_bytes_128(12, xq::ScaleMode::Blk128F16), 0xAAu);
      if (xq_forge_v2_block128_cuda(w_tiny128.data(), m4_z.data(), g_z.data(), h_o.data(), 1, 12, 1,
                                    nullptr, &sc_tiny, q_tiny, b_tiny.data()) != 0) edge_ok = false;
      if (sc_tiny != 0.0f) edge_ok = false;
      for (int i = 0; i < 128; ++i) if (q_tiny[i] != 0.0f) edge_ok = false;
      for (uint8_t b : b_tiny) if (b != 0u) edge_ok = false;
    }
    // Regression: TXQ zero scale -> zeros, positive scale zero tile -> consistent ring near 0 (not -30!), NaN/Inf -> fail-closed (-1)
    {
      std::vector<float> txq_zero(2 * 256, 0.0f), txq_sc = {0.0f, 1.0f};
      const int nw = xq::txq::txq_tile_words(4);
      std::vector<uint32_t> txq_out(2 * nw, 0xFFFFFFFFu);
      std::vector<float> txq_qi(2 * 256, 1.0f), txq_q(2 * 256, 1.0f);
      if (xq_encode_txq_w16_cuda(txq_zero.data(), txq_sc.data(), nullptr, 2, 4, txq_out.data(), txq_qi.data(), txq_q.data()) != 0)
        edge_ok = false;
      for (int w = 0; w < nw; ++w) if (txq_out[w] != 0u) edge_ok = false;
      for (int i = 0; i < 256; ++i) if (txq_q[i] != 0.0f) edge_ok = false;
      int8_t dec_t1[256];
      xq::txq::decode_txq_tile_s8(txq_out.data() + nw, 4, dec_t1);
      for (int i = 0; i < 256; ++i) {
        if (static_cast<float>(dec_t1[i]) != txq_qi[256 + i]) edge_ok = false;
        if (std::fabs(txq_q[256 + i]) > 4.0f) edge_ok = false;
      }
      std::vector<float> txq_nan(256, 0.0f);
      txq_nan[0] = std::nanf("");
      const float sc1 = 1.0f;
      if (xq_encode_txq_w16_cuda(txq_nan.data(), &sc1, nullptr, 1, 4, txq_out.data(), nullptr, nullptr) != -1)
        edge_ok = false;
      // Fisher-weighted Viterbi parity & fail-closed non-finite h_hrow check (XQ v3.0)
      std::vector<float> txq_w(256), txq_hr(16);
      for (int i = 0; i < 256; ++i) txq_w[i] = static_cast<float>(((i * 17) % 19) - 9) * 0.1f;
      for (int r = 0; r < 16; ++r) txq_hr[r] = (r < 8) ? 4.0f : 0.25f;
      if (xq_encode_txq_w16_fisher_cuda(txq_w.data(), &sc1, nullptr, txq_hr.data(), 1, 4,
                                        txq_out.data(), txq_qi.data(), txq_q.data()) != 0)
        edge_ok = false;
      int8_t dec_f[256];
      xq::txq::decode_txq_tile_s8(txq_out.data(), 4, dec_f);
      for (int i = 0; i < 256; ++i) {
        if (static_cast<float>(dec_f[i]) != txq_qi[i]) edge_ok = false;
      }
      txq_hr[3] = std::nanf("");
      if (xq_encode_txq_w16_fisher_cuda(txq_w.data(), &sc1, nullptr, txq_hr.data(), 1, 4,
                                        txq_out.data(), nullptr, nullptr) != -1)
        edge_ok = false;
    }
    xq_txq_release_workspace();
    std::printf("  [%s] GPU fail-closed edge cases (all-zero, NaN, Inf, +-1e4, RowF32, underflow, TXQ)\n", edge_ok ? "PASS" : "FAIL");
    ok &= edge_ok;
  }

  if (!ok) {
    std::fprintf(stderr, "FAIL: One or more XQ v4.0 GPU verification checks failed!\n");
    return 1;
  }
  std::printf("ALL 13 VXQ + 13 ATXQ + 6 TXQ (RING+DP4A+IMMA) + FORGE-V2/V4 + BXQ-MXFP4/FP4/FP6 + EDGE CASES PASSED WITH 0.0e+00 ERROR!\n");
  return 0;
}
#endif
