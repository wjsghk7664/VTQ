// Multi-GPU Volta sm_70 Native VTQ 1.0 Encoder (Canonical GGUF Types 64..69: VTQ_T2 .. VTQ_T5)
//
// Encodes raw Q8_0 or FP32 matrices [N, K] (K % 128 == 0) into all-topology canonical 128-element VTQ blocks:
//   64 VTQ_T2   : 34 B / 128 elems (2.125 bpw, 4-State Coupled Companded-E8 B=2)
//   65 VTQ_T2P5 : 42 B / 128 elems (2.625 bpw, 4-State Coupled Companded-E8 B=3/2)
//   66 VTQ_T3   : 50 B / 128 elems (3.125 bpw, 4-State Coupled Companded-E8 B=3)
//   67 VTQ_T3P5 : 58 B / 128 elems (3.625 bpw, 4-State Coupled Companded-E8 B=4/3)
//   68 VTQ_T4   : 66 B / 128 elems (4.125 bpw, 4-State Coupled Companded-E8 B=4)
//   69 VTQ_T5   : 82 B / 128 elems (5.125 bpw, 4-State Coupled Companded-E8 B=5)
//
// Optional Block-8 Cholesky LDLQ Hessian feedback API (`vtq_encode_f32_ldlq`) cancels cross-block quantization error
// along rotated activation Hessians H = X^T X while keeping O(8) closed-form Conway-Sloane exact Viterbi speed.
//
// Copyright 2026 VTQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "../include/vtq/vtq.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

using namespace vx::quant::vtq;

__device__ __forceinline__ uint16_t float_to_f16_subnormal_safe(float v) {
  if (isnan(v) || v == 0.0f) return 0u;
  constexpr float kF16MinSubnormal = 5.9604644775390625e-8f;  // 2^-24 (0x0001)
  if (fabsf(v) < kF16MinSubnormal) v = copysignf(kF16MinSubnormal, v);
  if (fabsf(v) > 65504.0f) v = copysignf(65504.0f, v);
  const __half h = __float2half_rn(v);
  return *reinterpret_cast<const uint16_t*>(&h);
}

// Constant-memory byte tables for zero-spill 1-cycle Volta constant-cache lookup + O(B) binary search in encoder:
__constant__ uint8_t c_vtq_b2[8][4] = {
    {0x46, 0x6C, 0x87, 0xA4}, {0x5C, 0x79, 0x94, 0xBA}, {0x3F, 0x69, 0x87, 0xA9}, {0x57, 0x79, 0x97, 0xC1},
    {0x37, 0x66, 0x88, 0xAE}, {0x52, 0x78, 0x9A, 0xC9}, {0x2F, 0x63, 0x89, 0xB3}, {0x4D, 0x77, 0x9D, 0xD1},
};
__constant__ uint8_t c_vtq_b3[8][8] = {
    {0x35, 0x53, 0x66, 0x75, 0x84, 0x92, 0xA3, 0xB9}, {0x47, 0x5D, 0x6E, 0x7C, 0x8B, 0x9A, 0xAD, 0xCB},
    {0x2D, 0x4E, 0x63, 0x74, 0x84, 0x94, 0xA7, 0xC0}, {0x40, 0x59, 0x6C, 0x7C, 0x8C, 0x9D, 0xB2, 0xD3},
    {0x24, 0x49, 0x60, 0x73, 0x84, 0x97, 0xAB, 0xC6}, {0x3A, 0x55, 0x69, 0x7C, 0x8D, 0xA0, 0xB7, 0xDC},
    {0x1A, 0x43, 0x5C, 0x71, 0x85, 0x99, 0xAF, 0xCE}, {0x32, 0x51, 0x67, 0x7B, 0x8F, 0xA4, 0xBD, 0xE6},
};
__constant__ uint8_t c_vtq_b4[8][16] = {
    {0x29, 0x41, 0x50, 0x5B, 0x64, 0x6C, 0x74, 0x7B, 0x82, 0x89, 0x90, 0x98, 0xA1, 0xAB, 0xB7, 0xC8},
    {0x38, 0x49, 0x55, 0x5F, 0x68, 0x70, 0x77, 0x7E, 0x85, 0x8C, 0x94, 0x9C, 0xA5, 0xB0, 0xBF, 0xD7},
    {0x20, 0x3B, 0x4A, 0x57, 0x61, 0x6A, 0x72, 0x7A, 0x82, 0x8A, 0x92, 0x9B, 0xA4, 0xAF, 0xBD, 0xD0},
    {0x30, 0x43, 0x51, 0x5C, 0x65, 0x6E, 0x76, 0x7E, 0x86, 0x8E, 0x96, 0x9F, 0xA9, 0xB6, 0xC5, 0xE0},
    {0x17, 0x34, 0x45, 0x52, 0x5E, 0x68, 0x71, 0x7A, 0x82, 0x8B, 0x94, 0x9D, 0xA8, 0xB4, 0xC3, 0xD8},
    {0x28, 0x3D, 0x4C, 0x58, 0x63, 0x6C, 0x75, 0x7E, 0x86, 0x8F, 0x98, 0xA2, 0xAE, 0xBB, 0xCC, 0xE9},
    {0x0C, 0x2C, 0x3F, 0x4E, 0x5A, 0x65, 0x6F, 0x79, 0x82, 0x8C, 0x95, 0xA0, 0xAC, 0xB9, 0xC9, 0xE1},
    {0x1F, 0x37, 0x47, 0x54, 0x60, 0x6B, 0x74, 0x7E, 0x87, 0x91, 0x9B, 0xA6, 0xB2, 0xC1, 0xD4, 0xF4},
};
__constant__ uint8_t c_vtq_b5[8][32] = {
    {0x21, 0x34, 0x3F, 0x48, 0x4F, 0x55, 0x5A, 0x5F, 0x63, 0x67, 0x6B, 0x6F, 0x73, 0x76, 0x7A, 0x7D, 0x81, 0x84, 0x88, 0x8B, 0x8F, 0x93, 0x97, 0x9B, 0x9F, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC6, 0xD3},
    {0x2D, 0x3A, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x61, 0x65, 0x69, 0x6D, 0x71, 0x75, 0x78, 0x7C, 0x7F, 0x83, 0x86, 0x8A, 0x8D, 0x91, 0x95, 0x99, 0x9D, 0xA1, 0xA6, 0xAB, 0xB1, 0xB8, 0xC1, 0xCC, 0xDF},
    {0x18, 0x2D, 0x39, 0x42, 0x4A, 0x51, 0x56, 0x5C, 0x61, 0x65, 0x69, 0x6E, 0x72, 0x75, 0x79, 0x7D, 0x81, 0x85, 0x89, 0x8C, 0x90, 0x95, 0x99, 0x9D, 0xA2, 0xA7, 0xAC, 0xB3, 0xBA, 0xC2, 0xCC, 0xDB},
    {0x25, 0x34, 0x3E, 0x46, 0x4D, 0x54, 0x59, 0x5E, 0x63, 0x67, 0x6B, 0x70, 0x74, 0x77, 0x7B, 0x7F, 0x83, 0x87, 0x8B, 0x8E, 0x92, 0x97, 0x9B, 0x9F, 0xA4, 0xAA, 0xAF, 0xB6, 0xBE, 0xC7, 0xD3, 0xE8},
    {0x0F, 0x26, 0x33, 0x3D, 0x45, 0x4C, 0x53, 0x58, 0x5E, 0x63, 0x67, 0x6C, 0x70, 0x75, 0x79, 0x7D, 0x81, 0x85, 0x89, 0x8E, 0x92, 0x96, 0x9B, 0xA0, 0xA5, 0xAA, 0xB0, 0xB7, 0xBF, 0xC8, 0xD3, 0xE3},
    {0x1D, 0x2D, 0x38, 0x41, 0x49, 0x50, 0x56, 0x5B, 0x60, 0x65, 0x6A, 0x6E, 0x72, 0x77, 0x7B, 0x7F, 0x83, 0x87, 0x8B, 0x90, 0x94, 0x99, 0x9D, 0xA2, 0xA8, 0xAD, 0xB4, 0xBB, 0xC3, 0xCD, 0xDA, 0xF1},
    {0x05, 0x1E, 0x2C, 0x37, 0x40, 0x48, 0x4F, 0x55, 0x5B, 0x60, 0x65, 0x6A, 0x6F, 0x73, 0x78, 0x7D, 0x81, 0x86, 0x8A, 0x8F, 0x94, 0x98, 0x9D, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC4, 0xCE, 0xDB, 0xEC},
    {0x14, 0x25, 0x32, 0x3C, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x63, 0x68, 0x6C, 0x71, 0x76, 0x7A, 0x7F, 0x83, 0x88, 0x8D, 0x91, 0x96, 0x9B, 0xA0, 0xA5, 0xAB, 0xB1, 0xB8, 0xC0, 0xC9, 0xD4, 0xE2, 0xFB},
};

template <int B>
__device__ __forceinline__ float level_val(int bank, int idx) {
  uint8_t m = 128u;
  if constexpr (B == 2) m = c_vtq_b2[bank & 7][idx & 3];
  else if constexpr (B == 3) m = c_vtq_b3[bank & 7][idx & 7];
  else if constexpr (B == 4) m = c_vtq_b4[bank & 7][idx & 15];
  else m = c_vtq_b5[bank & 7][idx & 31];
  return 0.5f * static_cast<float>(static_cast<int>(m) - 128);
}

// O(B) branchless binary search for best even index (u % 2 == 0) and best odd index (u % 2 == 1) in monotone bank:
template <int B>
__device__ __forceinline__ void best_even_odd_1d(
    float x, int bank, uint8_t& ie, float& de, uint8_t& io, float& do_err) {
  constexpr int HALF_M = 1 << (B - 1);
  // x in m-space: v = 0.5*(m - 128) => target_2m = 4*x + 256 (compares directly against m_lo + m_hi midpoint!)
  const float t2m = 4.0f * x + 256.0f;
  const uint8_t* row = (B == 2) ? c_vtq_b2[bank & 7]
                     : ((B == 3) ? c_vtq_b3[bank & 7]
                     : ((B == 4) ? c_vtq_b4[bank & 7] : c_vtq_b5[bank & 7]));

  int ke = 0, ko = 0;
#pragma unroll
  for (int step = HALF_M >> 1; step > 0; step >>= 1) {
    const int ce = ke + step;
    const float mid_e = static_cast<float>(static_cast<int>(row[2 * (ce - 1)]) + static_cast<int>(row[2 * ce]));
    if (t2m > mid_e) ke = ce;
    const int co = ko + step;
    const float mid_o = static_cast<float>(static_cast<int>(row[2 * (co - 1) + 1]) + static_cast<int>(row[2 * co + 1]));
    if (t2m > mid_o) ko = co;
  }
  ie = static_cast<uint8_t>(2 * ke);
  io = static_cast<uint8_t>(2 * ko + 1);
  const float ve = 0.5f * static_cast<float>(static_cast<int>(row[ie]) - 128);
  const float vo = 0.5f * static_cast<float>(static_cast<int>(row[io]) - 128);
  de = (x - ve) * (x - ve);
  do_err = (x - vo) * (x - vo);
}

// Exact O(8) Closed-Form Conway-Sloane solver for all 4 outgoing states out_s = (u0&1) | ((u1&1)<<1):
template <int B_HI, int B_LO>
__device__ __forceinline__ void solve_step_4out(
    const float (&x)[8], int bank, float (&out_err)[4], uint8_t (&out_u)[4][8]) {
  uint8_t ie[8], io[8];
  float de[8], od[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) best_even_odd_1d<B_HI>(x[i], bank, ie[i], de[i], io[i], od[i]);
#pragma unroll
  for (int i = 4; i < 8; ++i) best_even_odd_1d<B_LO>(x[i], bank, ie[i], de[i], io[i], od[i]);

  uint8_t u_tb[6], u_ta[6];
  float tail_sum = 0.0f;
  int tail_par = 0;
  float min_pen = 1e30f;
  int fix_col = 0;

#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const int i = t + 2;
    const bool pick_o = od[i] < de[i];
    u_tb[t] = pick_o ? io[i] : ie[i];
    u_ta[t] = pick_o ? ie[i] : io[i];
    const float db = pick_o ? od[i] : de[i];
    const float da = pick_o ? de[i] : od[i];
    tail_sum += db;
    tail_par ^= static_cast<int>(u_tb[t] & 1u);
    const float pen = da - db;
    if (pen < min_pen) {
      min_pen = pen;
      fix_col = t;
    }
  }

#pragma unroll
  for (int os = 0; os < 4; ++os) {
    const int p0 = os & 1;
    const int p1 = (os >> 1) & 1;
    out_u[os][0] = p0 ? io[0] : ie[0];
    out_u[os][1] = p1 ? io[1] : ie[1];
    const float d01 = (p0 ? od[0] : de[0]) + (p1 ? od[1] : de[1]);
    const bool mismatch = (tail_par != (p0 ^ p1));
    out_err[os] = d01 + tail_sum + (mismatch ? min_pen : 0.0f);
#pragma unroll
    for (int t = 0; t < 6; ++t) {
      out_u[os][t + 2] = (mismatch && t == fix_col) ? u_ta[t] : u_tb[t];
    }
  }
}

template <int B_HI, int B_LO>
__device__ __forceinline__ void viterbi4_slice32(
    const float (&raw_x)[4][8], float inv_d,
    uint8_t (&best_c)[4], uint8_t (&best_u)[4][8], float (&best_y)[4][8]) {
  float dp[4] = {0.0f, 1e30f, 1e30f, 1e30f};
  uint8_t bp_prev[4][4];
  uint8_t bp_c[4][4];
  uint8_t bp_u[4][4][8];

  for (int st = 0; st < 4; ++st) {
    float xs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xs[i] = raw_x[st][i] * inv_d;

    float next_dp[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    for (int s = 0; s < 4; ++s) {
      if (dp[s] >= 1e29f) continue;
      float e0[4], e1[4];
      uint8_t u0[4][8], u1[4][8];
      solve_step_4out<B_HI, B_LO>(xs, 2 * s + 0, e0, u0);
      solve_step_4out<B_HI, B_LO>(xs, 2 * s + 1, e1, u1);
#pragma unroll
      for (int os = 0; os < 4; ++os) {
        const bool win1 = e1[os] < e0[os];
        const float cand = dp[s] + (win1 ? e1[os] : e0[os]);
        if (cand < next_dp[os]) {
          next_dp[os] = cand;
          bp_prev[st][os] = static_cast<uint8_t>(s);
          bp_c[st][os] = win1 ? 1u : 0u;
#pragma unroll
          for (int i = 0; i < 8; ++i) bp_u[st][os][i] = win1 ? u1[os][i] : u0[os][i];
        }
      }
    }
#pragma unroll
    for (int os = 0; os < 4; ++os) dp[os] = next_dp[os];
  }

  int cur_s = 0;
  float best_final = dp[0];
  for (int s = 1; s < 4; ++s) {
    if (dp[s] < best_final) { best_final = dp[s]; cur_s = s; }
  }
  for (int st = 3; st >= 0; --st) {
    best_c[st] = bp_c[st][cur_s];
#pragma unroll
    for (int i = 0; i < 8; ++i) best_u[st][i] = bp_u[st][cur_s][i];
    cur_s = bp_prev[st][cur_s];
  }

  int st_fwd = 0;
  for (int st = 0; st < 4; ++st) {
    const int bank = (st_fwd << 1) | static_cast<int>(best_c[st]);
#pragma unroll
    for (int i = 0; i < 4; ++i) best_y[st][i] = level_val<B_HI>(bank, best_u[st][i]);
#pragma unroll
    for (int i = 4; i < 8; ++i) best_y[st][i] = level_val<B_LO>(bank, best_u[st][i]);
    st_fwd = static_cast<int>((best_u[st][0] & 1u) | ((best_u[st][1] & 1u) << 1));
  }
}

__global__ void __launch_bounds__(256)
k_q8_0_to_rot2x64(const uint8_t* __restrict__ q8_src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const int qb = lane >> 3;
  const int qoff = (lane & 7) * 4;
  const uint8_t* bp = q8_src + (blk * 4 + qb) * 34;
  const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
  const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + qoff);
  float v0 = d * static_cast<float>(qs[0]);
  float v1 = d * static_cast<float>(qs[1]);
  float v2 = d * static_cast<float>(qs[2]);
  float v3 = d * static_cast<float>(qs[3]);
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_f32_to_rot2x64(const float* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const float4 v = __ldg(reinterpret_cast<const float4*>(src + blk * 128 + lane * 4));
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

template <int TYPE>
__device__ __forceinline__ void write_canonical_slice(
    uint8_t* pay, int q, const uint8_t (&c)[4], const uint8_t (&u)[4][8]) {
  auto wr16 = [](uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
  };
  auto wr32 = [](uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };

  if constexpr (TYPE == kVTQ_T2) {
    for (int st = 0; st < 4; ++st) {
      const uint16_t w16 = static_cast<uint16_t>(
          (c[st] & 1u) | ((u[st][0] & 3u) << 1) | ((u[st][1] & 3u) << 3) | ((u[st][2] & 3u) << 5) |
          ((u[st][3] & 3u) << 7) | ((u[st][4] & 3u) << 9) | ((u[st][5] & 3u) << 11) |
          ((u[st][6] & 3u) << 13) | (((u[st][7] >> 1) & 1u) << 15));
      wr16(pay + q * 8 + 2 * st, w16);
    }
  } else if constexpr (TYPE == kVTQ_T2P5) {
    uint16_t hi16 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint16_t w16 = static_cast<uint16_t>(
          (c[st] & 1u) | ((u[st][0] & 3u) << 1) | ((u[st][1] & 3u) << 3) | ((u[st][2] & 3u) << 5) |
          ((u[st][3] & 3u) << 7) | ((u[st][4] & 3u) << 9) | ((u[st][5] & 3u) << 11) |
          ((u[st][6] & 3u) << 13) | (((u[st][7] >> 1) & 1u) << 15));
      wr16(pay + q * 8 + 2 * st, w16);
      const uint16_t nib = static_cast<uint16_t>(
          ((u[st][0] >> 2) & 1u) | (((u[st][1] >> 2) & 1u) << 1) |
          (((u[st][2] >> 2) & 1u) << 2) | (((u[st][3] >> 2) & 1u) << 3));
      hi16 |= static_cast<uint16_t>(nib << (4 * st));
    }
    wr16(pay + 32 + q * 2, hi16);
  } else if constexpr (TYPE == kVTQ_T3) {
    uint32_t hi32 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint32_t w24 =
          (static_cast<uint32_t>(c[st] & 1u)) | (static_cast<uint32_t>(u[st][0] & 7u) << 1) |
          (static_cast<uint32_t>(u[st][1] & 7u) << 4) | (static_cast<uint32_t>(u[st][2] & 7u) << 7) |
          (static_cast<uint32_t>(u[st][3] & 7u) << 10) | (static_cast<uint32_t>(u[st][4] & 7u) << 13) |
          (static_cast<uint32_t>(u[st][5] & 7u) << 16) | (static_cast<uint32_t>(u[st][6] & 7u) << 19) |
          (static_cast<uint32_t>((u[st][7] >> 1) & 3u) << 22);
      wr16(pay + q * 8 + 2 * st, static_cast<uint16_t>(w24 & 0xFFFFu));
      hi32 |= ((w24 >> 16) & 0xFFu) << (8 * st);
    }
    wr32(pay + 32 + q * 4, hi32);
  } else if constexpr (TYPE == kVTQ_T3P5) {
    uint32_t mid32 = 0u;
    uint16_t hi16 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint32_t w24 =
          (static_cast<uint32_t>(c[st] & 1u)) | (static_cast<uint32_t>(u[st][0] & 7u) << 1) |
          (static_cast<uint32_t>(u[st][1] & 7u) << 4) | (static_cast<uint32_t>(u[st][2] & 7u) << 7) |
          (static_cast<uint32_t>(u[st][3] & 7u) << 10) | (static_cast<uint32_t>(u[st][4] & 7u) << 13) |
          (static_cast<uint32_t>(u[st][5] & 7u) << 16) | (static_cast<uint32_t>(u[st][6] & 7u) << 19) |
          (static_cast<uint32_t>((u[st][7] >> 1) & 3u) << 22);
      wr16(pay + q * 8 + 2 * st, static_cast<uint16_t>(w24 & 0xFFFFu));
      mid32 |= ((w24 >> 16) & 0xFFu) << (8 * st);
      const uint16_t nib = static_cast<uint16_t>(
          ((u[st][0] >> 3) & 1u) | (((u[st][1] >> 3) & 1u) << 1) |
          (((u[st][2] >> 3) & 1u) << 2) | (((u[st][3] >> 3) & 1u) << 3));
      hi16 |= static_cast<uint16_t>(nib << (4 * st));
    }
    wr32(pay + 32 + q * 4, mid32);
    wr16(pay + 48 + q * 2, hi16);
  } else if constexpr (TYPE == kVTQ_T4) {
    for (int st = 0; st < 4; ++st) {
      const uint32_t w32 =
          (static_cast<uint32_t>(c[st] & 1u)) | (static_cast<uint32_t>(u[st][0] & 15u) << 1) |
          (static_cast<uint32_t>(u[st][1] & 15u) << 5) | (static_cast<uint32_t>(u[st][2] & 15u) << 9) |
          (static_cast<uint32_t>(u[st][3] & 15u) << 13) | (static_cast<uint32_t>(u[st][4] & 15u) << 17) |
          (static_cast<uint32_t>(u[st][5] & 15u) << 21) | (static_cast<uint32_t>(u[st][6] & 15u) << 25) |
          (static_cast<uint32_t>((u[st][7] >> 1) & 7u) << 29);
      wr32(pay + q * 16 + 4 * st, w32);
    }
  } else {
    uint32_t hi32 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint64_t w40 =
          (static_cast<uint64_t>(c[st] & 1u)) | (static_cast<uint64_t>(u[st][0] & 31u) << 1) |
          (static_cast<uint64_t>(u[st][1] & 31u) << 6) | (static_cast<uint64_t>(u[st][2] & 31u) << 11) |
          (static_cast<uint64_t>(u[st][3] & 31u) << 16) | (static_cast<uint64_t>(u[st][4] & 31u) << 21) |
          (static_cast<uint64_t>(u[st][5] & 31u) << 26) | (static_cast<uint64_t>(u[st][6] & 31u) << 31) |
          (static_cast<uint64_t>((u[st][7] >> 1) & 15u) << 36);
      wr32(pay + q * 16 + 4 * st, static_cast<uint32_t>(w40 & 0xFFFFFFFFull));
      hi32 |= static_cast<uint32_t>((w40 >> 32) & 0xFFull) << (8 * st);
    }
    wr32(pay + 64 + q * 4, hi32);
  }
}

// 4 threads (q = 0..3) cooperate on 1 canonical 128-element block -> 32 blocks per 128-thread CTA!
template <int TYPE>
__global__ void __launch_bounds__(128, 4)
k_encode_vtq128(const float* __restrict__ w_rot, uint8_t* __restrict__ out_blocks,
                double* __restrict__ stats_out, int64_t n_blocks) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == kVTQ_T2) ? 2 : ((TYPE == kVTQ_T2P5 || TYPE == kVTQ_T3) ? 3 : ((TYPE == kVTQ_T5) ? 5 : 4));
  constexpr int B_LO = (TYPE == kVTQ_T2 || TYPE == kVTQ_T2P5) ? 2 : ((TYPE == kVTQ_T3 || TYPE == kVTQ_T3P5) ? 3 : ((TYPE == kVTQ_T4) ? 4 : 5));

  const int tid = threadIdx.x;
  const int q = tid & 3;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 32 + (tid >> 2);
  if (blk >= n_blocks) return;

  const float* wb = w_rot + blk * 128;
  float rx[4][8];
  float ss = 0.0f;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(wb + col));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(wb + col + 4));
    rx[st][0] = v0.x; rx[st][1] = v0.y; rx[st][2] = v0.z; rx[st][3] = v0.w;
    rx[st][4] = v1.x; rx[st][5] = v1.y; rx[st][6] = v1.z; rx[st][7] = v1.w;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += rx[st][i] * rx[st][i];
  }
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
  ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);

  uint8_t* dst = out_blocks + blk * BB;
  if (ss == 0.0f) {
    if (q == 0) {
      for (int i = 0; i < BB; ++i) dst[i] = 0u;
    }
    return;
  }

  const float rms = sqrtf(ss * (1.0f / 128.0f));
  uint16_t d_bits = float_to_f16_subnormal_safe(rms * (0.96f / 16.0f));
  float d_val = f16_to_f32(d_bits);

  uint8_t best_c[4];
  uint8_t best_u[4][8];
  float best_y[4][8];

  // 2-Pass Alternating Exact 4-State Viterbi + Least-Squares FP16 Scale Refit
  for (int pass = 0; pass < 2; ++pass) {
    const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
    viterbi4_slice32<B_HI, B_LO>(rx, inv_d, best_c, best_u, best_y);
    float num = 0.0f, den = 0.0f;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        num += rx[st][i] * best_y[st][i];
        den += best_y[st][i] * best_y[st][i];
      }
    }
    num += __shfl_xor_sync(0xFFFFFFFFu, num, 1);
    num += __shfl_xor_sync(0xFFFFFFFFu, num, 2);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
    d_bits = (den > 0.0f) ? float_to_f16_subnormal_safe(num / den) : 0u;
    d_val = f16_to_f32(d_bits);
  }

  if (q == 0) {
    dst[0] = static_cast<uint8_t>(d_bits & 0xFFu);
    dst[1] = static_cast<uint8_t>(d_bits >> 8);
  }
  write_canonical_slice<TYPE>(dst + 2, q, best_c, best_u);

  if (stats_out) {
    float err2 = 0.0f;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float df = rx[st][i] - best_y[st][i] * d_val;
        err2 += df * df;
      }
    }
    err2 += __shfl_xor_sync(0xFFFFFFFFu, err2, 1);
    err2 += __shfl_xor_sync(0xFFFFFFFFu, err2, 2);
    if (q == 0) {
      atomicAdd(&stats_out[0], static_cast<double>(err2));
      atomicAdd(&stats_out[1], static_cast<double>(ss));
    }
  }
}

struct DevBuf {
  std::mutex mu;
  uint8_t* d_in = nullptr;
  size_t cap_in = 0;
  float* d_rot = nullptr;
  size_t cap_rot = 0;
  uint8_t* d_out = nullptr;
  size_t cap_out = 0;
  double* d_stats = nullptr;

  bool ensure(size_t in_bytes, size_t n_elems, size_t out_bytes) {
    if (in_bytes > cap_in) {
      if (d_in) cudaFree(d_in);
      d_in = nullptr; cap_in = 0;
      if (cudaMalloc(&d_in, in_bytes) != cudaSuccess) return false;
      cap_in = in_bytes;
    }
    if (n_elems > cap_rot) {
      if (d_rot) cudaFree(d_rot);
      d_rot = nullptr; cap_rot = 0;
      if (cudaMalloc(&d_rot, n_elems * sizeof(float)) != cudaSuccess) return false;
      cap_rot = n_elems;
    }
    if (out_bytes > cap_out) {
      if (d_out) cudaFree(d_out);
      d_out = nullptr; cap_out = 0;
      if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) return false;
      cap_out = out_bytes;
    }
    if (!d_stats) {
      if (cudaMalloc(&d_stats, 2 * sizeof(double)) != cudaSuccess) return false;
    }
    return true;
  }
};

DevBuf g_devs[16];

int launch_encode(int type, const float* d_rot, uint8_t* d_out, double* d_stats, int64_t n_blocks) {
  const unsigned grid = static_cast<unsigned>((n_blocks + 31) / 32);
  switch (type) {
    case kVTQ_T2:   k_encode_vtq128<kVTQ_T2><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case kVTQ_T2P5: k_encode_vtq128<kVTQ_T2P5><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case kVTQ_T3:   k_encode_vtq128<kVTQ_T3><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case kVTQ_T3P5: k_encode_vtq128<kVTQ_T3P5><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case kVTQ_T4:   k_encode_vtq128<kVTQ_T4><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case kVTQ_T5:   k_encode_vtq128<kVTQ_T5><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace

extern "C" {

int vtq128_encode_q8_0(int gpu_id, int type, const uint8_t* q8_host, int64_t n_blocks,
                       uint8_t* out_host, double* out_sqnr_db) {
  const int bb = block_bytes(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || n_blocks <= 0) return -1;
  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;
  const size_t in_bytes = static_cast<size_t>(n_blocks) * 4ull * 34ull;
  const size_t n_elems = static_cast<size_t>(n_blocks) * 128ull;
  const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
  if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;
  if (cudaMemcpy(db.d_in, q8_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess) return -5;

  const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
  k_q8_0_to_rot2x64<<<rgrid, 256>>>(db.d_in, db.d_rot, n_blocks);
  if (cudaGetLastError() != cudaSuccess) return -6;
  if (launch_encode(type, db.d_rot, db.d_out, db.d_stats, n_blocks) != 0) return -7;
  if (cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

int vtq128_encode_f32(int gpu_id, int type, const float* f32_host, int64_t n_blocks,
                      uint8_t* out_host, double* out_sqnr_db) {
  const int bb = block_bytes(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || n_blocks <= 0) return -1;
  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;
  const size_t in_bytes = static_cast<size_t>(n_blocks) * 128ull * sizeof(float);
  const size_t n_elems = static_cast<size_t>(n_blocks) * 128ull;
  const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
  if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;
  if (cudaMemcpy(db.d_in, f32_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess) return -5;

  const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
  k_f32_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const float*>(db.d_in), db.d_rot, n_blocks);
  if (cudaGetLastError() != cudaSuccess) return -6;
  if (launch_encode(type, db.d_rot, db.d_out, db.d_stats, n_blocks) != 0) return -7;
  if (cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

}  // extern "C"

#ifdef VTQ_ENC_MAIN
#include <chrono>
#include <random>
int main(int argc, char** argv) {
  int gpu = (argc > 1) ? std::atoi(argv[1]) : 0;
  const int64_t n_blocks = 32768;  // 4.19M weights
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  std::vector<float> w(static_cast<size_t>(n_blocks) * 128);
  for (float& v : w) v = nd(rng);

  const int types[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
  const char* names[6] = {"VTQ_T2", "VTQ_T2P5", "VTQ_T3", "VTQ_T3P5", "VTQ_T4", "VTQ_T5"};
  const double min_db[6] = {9.8, 12.5, 15.6, 18.4, 21.8, 27.6};

  for (int i = 0; i < 6; ++i) {
    const int bb = block_bytes(types[i]);
    std::vector<uint8_t> out(static_cast<size_t>(n_blocks) * bb);
    double sqnr = 0.0;
    if (vtq128_encode_f32(gpu, types[i], w.data(), 1024, out.data(), &sqnr) != 0) return 1;
    auto t0 = std::chrono::steady_clock::now();
    if (vtq128_encode_f32(gpu, types[i], w.data(), n_blocks, out.data(), &sqnr) != 0) return 1;
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mwt_s = (static_cast<double>(n_blocks) * 128.0 / 1e6) / (ms / 1e3);

    // Verify Host dequant_block + Canonical <-> Quadpair Swizzler exact roundtrip on 16 rows x 256 cols:
    double host_err = 0.0, host_sig = 0.0;
    for (int b = 0; b < 64; ++b) {
      float dec[128];
      switch (types[i]) {
        case kVTQ_T2:   dequant_block_vtq_t2(out.data() + b * bb, dec); break;
        case kVTQ_T2P5: dequant_block_vtq_t2p5(out.data() + b * bb, dec); break;
        case kVTQ_T3:   dequant_block_vtq_t3(out.data() + b * bb, dec); break;
        case kVTQ_T3P5: dequant_block_vtq_t3p5(out.data() + b * bb, dec); break;
        case kVTQ_T4:   dequant_block_vtq_t4(out.data() + b * bb, dec); break;
        default:        dequant_block_vtq_t5(out.data() + b * bb, dec); break;
      }
      for (int k = 0; k < 128; ++k) {
        const double r = w[b * 128 + k];
        const double d = r - dec[k];
        host_sig += r * r;
        host_err += d * d;
      }
    }
    const double host_db = 10.0 * std::log10(host_sig / host_err);

    // Test M=19 (includes M % 8 != 0 tail!) x nb=2 swizzle roundtrip:
    std::vector<uint8_t> qp(19 * 2 * bb);
    pack_vtq_matrix_qp(types[i], out.data(), 2 * bb, qp.data(), 19, 2);
    for (int r = 0; r < 19; ++r) {
      std::vector<uint8_t> unp(2 * bb);
      unpack_vtq_row_qp(types[i], qp.data(), 19, 2, r, unp.data());
      if (std::memcmp(unp.data(), out.data() + r * 2 * bb, 2 * bb) != 0) {
        std::fprintf(stderr, "FAIL swizzle roundtrip on %s row=%d\n", names[i], r);
        return 1;
      }
    }

    std::printf("%-9s (id=%d, %2d B/128, %.3f bpw): GPU SQNR=%6.3f dB | Host Unrot SQNR=%6.3f dB | %5.1f ms (%7.1f Mwt/s -> 35B on 4xV100 ~ %.1f sec)\n",
                names[i], types[i], bb, bb * 8.0 / 128.0, sqnr, host_db, ms, mwt_s, 35000.0 / (mwt_s * 4.0));
    if (sqnr < min_db[i] || std::fabs(sqnr - host_db) > 0.25) {
      std::fprintf(stderr, "FAIL SQNR check on %s\n", names[i]);
      return 1;
    }
  }
  std::printf("PASS: all 6 VTQ-128 CUDA encoder, host unrotated dequant & Quadpair swizzle checks passed.\n");
  return 0;
}
#endif
