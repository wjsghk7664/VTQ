// Multi-GPU Volta sm_70 Native VTQ 1.0 Encoder (Canonical GGUF Types 64..69: VTQ_T2 .. VTQ_T5)
//
// Encodes BF16, FP16, FP32, or Q8_0 matrices [N, K] (K % 128 == 0) into all-topology canonical 128-element VTQ blocks:
//   64 VTQ_T2   : 34 B / 128 elems (2.125 bpw, 4-State Coupled Companded-E8 B=2)
//   65 VTQ_T2P5 : 42 B / 128 elems (2.625 bpw, 4-State Coupled Companded-E8 B=3/2)
//   66 VTQ_T3   : 50 B / 128 elems (3.125 bpw, 4-State Coupled Companded-E8 B=3)
//   67 VTQ_T3P5 : 58 B / 128 elems (3.625 bpw, 4-State Coupled Companded-E8 B=4/3)
//   68 VTQ_T4   : 66 B / 128 elems (4.125 bpw, 4-State Coupled Companded-E8 B=4)
//   69 VTQ_T5   : 82 B / 128 elems (5.125 bpw, 4-State Coupled Companded-E8 B=5)
//
// Features:
//   - 6-candidate multi-scale grid + 2-pass monotonic least-squares FP16 scale selector
//   - Direct BF16 (`vtq128_encode_bf16`), FP16 (`vtq128_encode_f16`), FP32 (`vtq128_encode_f32`),
//     and Q8_0 (`vtq128_encode_q8_0`) GPU encoders
//   - Activation-aware causal Cholesky LDLQ Hessian feedback GPU encoder (`vtq128_encode_f32_ldlq`)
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
#include <limits>
#include <mutex>
#include <new>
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

template <int TYPE>
__host__ __device__ constexpr float tier_vmax() {
  if constexpr (TYPE == kVTQ_T2) return 40.5f;
  else if constexpr (TYPE == kVTQ_T2P5) return 45.5f;
  else if constexpr (TYPE == kVTQ_T3) return 51.0f;
  else if constexpr (TYPE == kVTQ_T3P5) return 56.0f;
  else if constexpr (TYPE == kVTQ_T4) return 58.0f;
  else return 61.5f;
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
    float x, float w_metric, int bank, uint8_t& ie, float& de, uint8_t& io, float& do_err) {
  constexpr int HALF_M = 1 << (B - 1);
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
  de = w_metric * (x - ve) * (x - ve);
  do_err = w_metric * (x - vo) * (x - vo);
}

// Exact O(8) Closed-Form Conway-Sloane solver for all 4 outgoing states out_s = (u0&1) | ((u1&1)<<1):
template <int B_HI, int B_LO>
__device__ __forceinline__ void solve_step_4out_w(
    const float (&x)[8], const float (&wm)[8], int bank, float (&out_err)[4], uint8_t (&out_u)[4][8]) {
  uint8_t ie[8], io[8];
  float de[8], od[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) best_even_odd_1d<B_HI>(x[i], wm[i], bank, ie[i], de[i], io[i], od[i]);
#pragma unroll
  for (int i = 4; i < 8; ++i) best_even_odd_1d<B_LO>(x[i], wm[i], bank, ie[i], de[i], io[i], od[i]);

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
__device__ __forceinline__ bool viterbi4_slice32_w(
    const float (&raw_x)[4][8], const float (&wm)[4][8], float inv_d,
    uint8_t (&best_c)[4], uint8_t (&best_u)[4][8], float (&best_y)[4][8]) {
  if (!isfinite(inv_d)) return false;
  float dp[4] = {0.0f, 1e30f, 1e30f, 1e30f};
  uint8_t bp_prev[4][4] = {};
  uint8_t bp_c[4][4] = {};
  uint8_t bp_u[4][4][8] = {};

  for (int st = 0; st < 4; ++st) {
    float xs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xs[i] = raw_x[st][i] * inv_d;
      if (!isfinite(xs[i]) || !isfinite(wm[st][i]) || wm[st][i] < 0.0f) return false;
    }

    float next_dp[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    for (int s = 0; s < 4; ++s) {
      if (dp[s] >= 1e29f) continue;
      float e0[4], e1[4];
      uint8_t u0[4][8], u1[4][8];
      solve_step_4out_w<B_HI, B_LO>(xs, wm[st], 2 * s + 0, e0, u0);
      solve_step_4out_w<B_HI, B_LO>(xs, wm[st], 2 * s + 1, e1, u1);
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
  if (!(best_final < 1e29f)) return false;
  for (int st = 3; st >= 0; --st) {
    best_c[st] = bp_c[st][cur_s];
#pragma unroll
    for (int i = 0; i < 8; ++i) best_u[st][i] = bp_u[st][cur_s][i];
    cur_s = bp_prev[st][cur_s] & 3u;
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
  return true;
}

template <int B_HI, int B_LO>
__device__ __forceinline__ bool viterbi4_slice32(
    const float (&raw_x)[4][8], float inv_d,
    uint8_t (&best_c)[4], uint8_t (&best_u)[4][8], float (&best_y)[4][8]) {
  const float unit_w[4][8] = {
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
  };
  return viterbi4_slice32_w<B_HI, B_LO>(raw_x, unit_w, inv_d, best_c, best_u, best_y);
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

__global__ void __launch_bounds__(256)
k_bf16_to_rot2x64(const uint16_t* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + blk * 128 + lane * 4));
  float v0 = __uint_as_float((p.x & 0xFFFFu) << 16);
  float v1 = __uint_as_float(p.x & 0xFFFF0000u);
  float v2 = __uint_as_float((p.y & 0xFFFFu) << 16);
  float v3 = __uint_as_float(p.y & 0xFFFF0000u);
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_f16_to_rot2x64(const uint16_t* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + blk * 128 + lane * 4));
  const uint16_t h0 = static_cast<uint16_t>(p.x & 0xFFFFu);
  const uint16_t h1 = static_cast<uint16_t>(p.x >> 16);
  const uint16_t h2 = static_cast<uint16_t>(p.y & 0xFFFFu);
  const uint16_t h3 = static_cast<uint16_t>(p.y >> 16);
  float v0 = __half2float(*reinterpret_cast<const __half*>(&h0));
  float v1 = __half2float(*reinterpret_cast<const __half*>(&h1));
  float v2 = __half2float(*reinterpret_cast<const __half*>(&h2));
  float v3 = __half2float(*reinterpret_cast<const __half*>(&h3));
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
__global__ void __launch_bounds__(128, 3)
k_encode_vtq128(const float* __restrict__ w_rot, uint8_t* __restrict__ out_blocks,
                double* __restrict__ stats_out, int* __restrict__ bad_out, int64_t n_blocks) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == kVTQ_T2) ? 2 : ((TYPE == kVTQ_T2P5 || TYPE == kVTQ_T3) ? 3 : ((TYPE == kVTQ_T5) ? 5 : 4));
  constexpr int B_LO = (TYPE == kVTQ_T2 || TYPE == kVTQ_T2P5) ? 2 : ((TYPE == kVTQ_T3 || TYPE == kVTQ_T3P5) ? 3 : ((TYPE == kVTQ_T4) ? 4 : 5));
  constexpr float kVmax = tier_vmax<TYPE>();

  const int tid = threadIdx.x;
  const int q = tid & 3;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 32 + (tid >> 2);
  if (blk >= n_blocks) return;
  const uint32_t qmask = 0xFu << (tid & 28);

  const float* wb = w_rot + blk * 128;
  float rx[4][8];
  float ss = 0.0f;
  float amax = 0.0f;
  bool nonfinite_local = false;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(wb + col));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(wb + col + 4));
    rx[st][0] = v0.x; rx[st][1] = v0.y; rx[st][2] = v0.z; rx[st][3] = v0.w;
    rx[st][4] = v1.x; rx[st][5] = v1.y; rx[st][6] = v1.z; rx[st][7] = v1.w;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!isfinite(rx[st][i])) nonfinite_local = true;
      const float av = fabsf(rx[st][i]);
      ss += av * av;
      if (av > amax) amax = av;
    }
  }
  ss += __shfl_xor_sync(qmask, ss, 1);
  ss += __shfl_xor_sync(qmask, ss, 2);
  amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));

  uint8_t* dst = out_blocks ? (out_blocks + blk * BB) : nullptr;
  if (__any_sync(qmask, nonfinite_local || !isfinite(ss) || !isfinite(amax))) {
    if (q == 0) {
      if (dst) {
        for (int i = 0; i < BB; ++i) dst[i] = 0u;
      }
      if (bad_out) atomicExch(bad_out, 1);
    }
    return;
  }
  if (amax == 0.0f) {
    if (q == 0 && dst) {
      for (int i = 0; i < BB; ++i) dst[i] = 0u;
    }
    return;
  }

  const float rms = sqrtf(ss * (1.0f / 128.0f));
  const uint16_t init_bits[6] = {
      float_to_f16_subnormal_safe(rms * (0.82f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (0.90f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (0.96f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (1.04f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (1.16f / 16.0f)),
      float_to_f16_subnormal_safe(amax * (1.0f / kVmax)),
  };

  float best_err2 = 1e38f;
  uint16_t best_d_bits = init_bits[2];
  uint8_t best_c[4] = {};
  uint8_t best_u[4][8] = {};

  for (int ci = 0; ci < 6; ++ci) {
    uint16_t d_bits = init_bits[ci];
    if (ci > 0 && d_bits == init_bits[ci - 1]) continue;
    float d_val = f16_to_f32(d_bits);

    for (int pass = 0; pass < 2; ++pass) {
      uint8_t cur_c[4] = {};
      uint8_t cur_u[4][8] = {};
      float cur_y[4][8] = {};
      const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
      const bool ok_vit = viterbi4_slice32<B_HI, B_LO>(rx, inv_d, cur_c, cur_u, cur_y);
      if (__any_sync(qmask, !ok_vit)) {
        if (q == 0 && bad_out) atomicExch(bad_out, 1);
        return;
      }

      float num = 0.0f, den = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          num += rx[st][i] * cur_y[st][i];
          den += cur_y[st][i] * cur_y[st][i];
        }
      }
      num += __shfl_xor_sync(qmask, num, 1);
      num += __shfl_xor_sync(qmask, num, 2);
      den += __shfl_xor_sync(qmask, den, 1);
      den += __shfl_xor_sync(qmask, den, 2);
      d_bits = (den > 0.0f) ? float_to_f16_subnormal_safe(num / den) : 0u;
      d_val = f16_to_f32(d_bits);

      float err2 = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float df = rx[st][i] - cur_y[st][i] * d_val;
          err2 += df * df;
        }
      }
      err2 += __shfl_xor_sync(qmask, err2, 1);
      err2 += __shfl_xor_sync(qmask, err2, 2);

      if (err2 < best_err2) {
        best_err2 = err2;
        best_d_bits = d_bits;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          best_c[st] = cur_c[st];
#pragma unroll
          for (int i = 0; i < 8; ++i) best_u[st][i] = cur_u[st][i];
        }
      }
    }
  }

  if (best_err2 >= 1e37f) {
    if (q == 0 && bad_out) atomicExch(bad_out, 1);
    return;
  }
  if (dst) {
    if (q == 0) {
      dst[0] = static_cast<uint8_t>(best_d_bits & 0xFFu);
      dst[1] = static_cast<uint8_t>(best_d_bits >> 8);
    }
    write_canonical_slice<TYPE>(dst + 2, q, best_c, best_u);
  }

  if (stats_out && q == 0) {
    atomicAdd(&stats_out[0], static_cast<double>(best_err2));
    atomicAdd(&stats_out[1], static_cast<double>(ss));
  }
}

// ============================================================================================================
// VTQ 1.1: Activation-Importance (--imatrix) Weighted R_64 + Kronecker-Hadamard G_8 Top-M & G_16^-1 BCD Kernel
//   - 100.0% wire-compatible with canonical GGUF types 64..69 (zero extra bytes, zero runtime decoder changes)
//   - 1 warp (32 lanes = 4 slices q x 8 codebook banks) cooperates on 1 canonical 128-element block
// ============================================================================================================

enum VtqSrcKind : int {
  kSrcF32  = 0,
  kSrcBF16 = 1,
  kSrcF16  = 2,
  kSrcQ8_0 = 3,
};

template <int SRC_KIND>
__device__ __forceinline__ void load_src_lane4(
    const uint8_t* __restrict__ src_base, int64_t blk, int lane,
    float& v0, float& v1, float& v2, float& v3) {
  if constexpr (SRC_KIND == kSrcF32) {
    const float* sp = reinterpret_cast<const float*>(src_base) + blk * 128 + lane * 4;
    const float4 v = __ldg(reinterpret_cast<const float4*>(sp));
    v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
  } else if constexpr (SRC_KIND == kSrcBF16) {
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(src_base) + blk * 128 + lane * 4;
    const uint2 p = __ldg(reinterpret_cast<const uint2*>(sp));
    v0 = __uint_as_float((p.x & 0xFFFFu) << 16);
    v1 = __uint_as_float(p.x & 0xFFFF0000u);
    v2 = __uint_as_float((p.y & 0xFFFFu) << 16);
    v3 = __uint_as_float(p.y & 0xFFFF0000u);
  } else if constexpr (SRC_KIND == kSrcF16) {
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(src_base) + blk * 128 + lane * 4;
    const uint2 p = __ldg(reinterpret_cast<const uint2*>(sp));
    const uint16_t h0 = static_cast<uint16_t>(p.x & 0xFFFFu);
    const uint16_t h1 = static_cast<uint16_t>(p.x >> 16);
    const uint16_t h2 = static_cast<uint16_t>(p.y & 0xFFFFu);
    const uint16_t h3 = static_cast<uint16_t>(p.y >> 16);
    v0 = __half2float(*reinterpret_cast<const __half*>(&h0));
    v1 = __half2float(*reinterpret_cast<const __half*>(&h1));
    v2 = __half2float(*reinterpret_cast<const __half*>(&h2));
    v3 = __half2float(*reinterpret_cast<const __half*>(&h3));
  } else {
    const int qb = lane >> 3;
    const int qoff = (lane & 7) * 4;
    const uint8_t* bp = src_base + (blk * 4 + qb) * 34;
    const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + qoff);
    v0 = d * static_cast<float>(qs[0]);
    v1 = d * static_cast<float>(qs[1]);
    v2 = d * static_cast<float>(qs[2]);
    v3 = d * static_cast<float>(qs[3]);
  }
}

__device__ __forceinline__ void rot128_2x64_inv_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const int sub16 = lane & 15;
  const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
  const float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
  v0 = __fadd_rn(a0, a2);
  v1 = __fadd_rn(a1, a3);
  v2 = __fsub_rn(a0, a2);
  v3 = __fsub_rn(a1, a3);

#pragma unroll
  for (int mask = 1; mask <= 8; mask <<= 1) {
    const bool hi = (sub16 & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
    v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
    v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
    v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
  }
  v0 *= kInvSqrt64;
  v1 *= kInvSqrt64;
  v2 *= kInvSqrt64;
  v3 *= kInvSqrt64;

  const uint32_t sm = (sign64_word(sub16 >> 3) >> ((sub16 & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;
}

__device__ __forceinline__ void fwht8_unnorm_reg(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5];
  const float a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
  v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
}

__device__ __forceinline__ void add_h8_col(const float (&h_in)[8], int col, float delta, float (&h_out)[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float sgn = ((0x96u >> (j & col)) & 1u) ? -delta : delta;
    h_out[j] = h_in[j] + sgn;
  }
}

__device__ __forceinline__ float eval_g8_cost(const float (&hv)[8], const float (&hm8)[8]) {
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += hm8[j] * hv[j] * hv[j];
  return 0.125f * s;
}

__device__ __forceinline__ uint64_t pack_u8x8(
    uint8_t u0, uint8_t u1, const uint8_t (&u_tb)[6], const uint8_t (&u_ta)[6], uint32_t flip_mask) {
  uint64_t p = static_cast<uint64_t>(u0) | (static_cast<uint64_t>(u1) << 8);
#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const uint8_t ut = ((flip_mask >> t) & 1u) ? u_ta[t] : u_tb[t];
    p |= static_cast<uint64_t>(ut) << (8 * (t + 2));
  }
  return p;
}

__device__ __forceinline__ void unpack_u8x8(uint64_t p, uint8_t (&u)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) u[i] = static_cast<uint8_t>((p >> (8 * i)) & 0xFFull);
}

// Single-bank exact Kronecker-Hadamard G_8 parity-codebook solver across all 4 outgoing states os = 0..3:
template <int B_HI, int B_LO>
__device__ __forceinline__ void solve_single_bank_4out_g8(
    const float (&z)[8], const float (&hm8)[8], int bank,
    float (&out_cost)[4], uint64_t (&out_upack)[4]) {
  uint8_t ie[8], io[8];
  float de[8], od[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) best_even_odd_1d<B_HI>(z[i], 1.0f, bank, ie[i], de[i], io[i], od[i]);
#pragma unroll
  for (int i = 4; i < 8; ++i) best_even_odd_1d<B_LO>(z[i], 1.0f, bank, ie[i], de[i], io[i], od[i]);

  uint8_t u_tb[6], u_ta[6];
  float y_tb[6], dy_tail[6];
  int tail_par = 0;
  float min_pen = 1e30f;
  int fix_col1 = 0;

#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const int i = t + 2;
    const bool pick_o = od[i] < de[i];
    u_tb[t] = pick_o ? io[i] : ie[i];
    u_ta[t] = pick_o ? ie[i] : io[i];
    const float vb = (i < 4) ? level_val<B_HI>(bank, u_tb[t]) : level_val<B_LO>(bank, u_tb[t]);
    const float va = (i < 4) ? level_val<B_HI>(bank, u_ta[t]) : level_val<B_LO>(bank, u_ta[t]);
    y_tb[t] = vb;
    dy_tail[t] = va - vb;
    tail_par ^= static_cast<int>(u_tb[t] & 1u);
    const float pen = (pick_o ? de[i] : od[i]) - (pick_o ? od[i] : de[i]);
    if (pen < min_pen) {
      min_pen = pen;
      fix_col1 = t;
    }
  }

  for (int os = 0; os < 4; ++os) {
    const int p0 = os & 1;
    const int p1 = (os >> 1) & 1;
    const uint8_t u0_b = p0 ? io[0] : ie[0];
    const uint8_t u1_b = p1 ? io[1] : ie[1];
    const float y0_b = level_val<B_HI>(bank, u0_b);
    const float y1_b = level_val<B_HI>(bank, u1_b);

    float hb[8] = {
        y0_b - z[0], y1_b - z[1],
        y_tb[0] - z[2], y_tb[1] - z[3], y_tb[2] - z[4],
        y_tb[3] - z[5], y_tb[4] - z[6], y_tb[5] - z[7],
    };
    fwht8_unnorm_reg(hb);

    const bool mismatch = (tail_par != (p0 ^ p1));
    float best_c = 1e38f;
    uint64_t best_p = 0ull;

    if (!mismatch) {
      // Even parity: 0-flip (1) + all 15 double-flips:
      best_c = eval_g8_cost(hb, hm8);
      best_p = pack_u8x8(u0_b, u1_b, u_tb, u_ta, 0u);
      float h1[8], h2[8];
      for (int t1 = 0; t1 < 5; ++t1) {
        add_h8_col(hb, t1 + 2, dy_tail[t1], h1);
        for (int t2 = t1 + 1; t2 < 6; ++t2) {
          add_h8_col(h1, t2 + 2, dy_tail[t2], h2);
          const float c2 = eval_g8_cost(h2, hm8);
          if (c2 < best_c) {
            best_c = c2;
            best_p = pack_u8x8(u0_b, u1_b, u_tb, u_ta, (1u << t1) | (1u << t2));
          }
        }
      }
    } else {
      // Odd parity: all 6 single-flips + all 20 triple-flips:
      float h1[8], h2[8], h3[8];
      for (int t1 = 0; t1 < 6; ++t1) {
        add_h8_col(hb, t1 + 2, dy_tail[t1], h1);
        const float c1 = eval_g8_cost(h1, hm8);
        if (c1 < best_c) {
          best_c = c1;
          best_p = pack_u8x8(u0_b, u1_b, u_tb, u_ta, 1u << t1);
        }
        for (int t2 = t1 + 1; t2 < 5; ++t2) {
          add_h8_col(h1, t2 + 2, dy_tail[t2], h2);
          for (int t3 = t2 + 1; t3 < 6; ++t3) {
            add_h8_col(h2, t3 + 2, dy_tail[t3], h3);
            const float c3 = eval_g8_cost(h3, hm8);
            if (c3 < best_c) {
              best_c = c3;
              best_p = pack_u8x8(u0_b, u1_b, u_tb, u_ta, (1u << t1) | (1u << t2) | (1u << t3));
            }
          }
        }
      }
    }

    if constexpr (B_HI >= 3) {
      constexpr int kMaxHi = (1 << B_HI) - 1;
      float h_par[8], h_alt[8];
      const uint32_t base_mask = mismatch ? (1u << fix_col1) : 0u;
      if (mismatch) {
        add_h8_col(hb, fix_col1 + 2, dy_tail[fix_col1], h_par);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) h_par[j] = hb[j];
      }
      const int u0_i = static_cast<int>(u0_b) + ((z[0] >= y0_b) ? 2 : -2);
      const uint8_t u0_alt = static_cast<uint8_t>(max(p0, min(kMaxHi - (1 - p0), u0_i)));
      if (u0_alt != u0_b) {
        const float dy0 = level_val<B_HI>(bank, u0_alt) - y0_b;
        add_h8_col(h_par, 0, dy0, h_alt);
        const float ca0 = eval_g8_cost(h_alt, hm8);
        if (ca0 < best_c) {
          best_c = ca0;
          best_p = pack_u8x8(u0_alt, u1_b, u_tb, u_ta, base_mask);
        }
      }
      const int u1_i = static_cast<int>(u1_b) + ((z[1] >= y1_b) ? 2 : -2);
      const uint8_t u1_alt = static_cast<uint8_t>(max(p1, min(kMaxHi - (1 - p1), u1_i)));
      if (u1_alt != u1_b) {
        const float dy1 = level_val<B_HI>(bank, u1_alt) - y1_b;
        add_h8_col(h_par, 1, dy1, h_alt);
        const float ca1 = eval_g8_cost(h_alt, hm8);
        if (ca1 < best_c) {
          best_c = ca1;
          best_p = pack_u8x8(u0_b, u1_alt, u_tb, u_ta, base_mask);
        }
      }
    }

    out_cost[os] = best_c;
    out_upack[os] = best_p;
  }
}

struct alignas(16) WarpImatScratch {
  float w_in[128];
  float h_blk[128];
  float w_rot[128];
  float y_cur[128];
  float y_try[128];
  float g_rot[128];
  float z_in[4][4][8];
  float hm8[2][8];
  float inv_hm16[2][16];
  float bank_cost[4][8][4];
  uint64_t bank_upack[4][8][4];
  float dp[4][4];
  uint64_t bp_upack[4][4][4];
  uint8_t bp_prev[4][4][4];
  uint8_t bp_c[4][4][4];
  uint8_t cand_c[4][4];
  uint8_t cand_u[4][4][8];
  uint8_t best_c[4][4];
  uint8_t best_u[4][4][8];
};

// Cooperative 32-lane warp solver running 4 independent 32-weight trellises (g = 0..3) x 8 banks (bank = 0..7) in parallel!
template <int B_HI, int B_LO>
__device__ __forceinline__ void viterbi4_warp_g8(WarpImatScratch& s, int lane) {
  const int g = lane >> 3;
  const int bank = lane & 7;
  if (bank < 4) {
    s.dp[g][bank] = (bank == 0) ? 0.0f : 1e30f;
  }
  __syncwarp();

  for (int st = 0; st < 4; ++st) {
    float z8[8], hm[8];
    const int b64 = (st >= 2) ? 1 : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      z8[i] = s.z_in[g][st][i];
      hm[i] = s.hm8[b64][i];
    }
    float b_cost[4];
    uint64_t b_up[4];
    solve_single_bank_4out_g8<B_HI, B_LO>(z8, hm, bank, b_cost, b_up);
#pragma unroll
    for (int os = 0; os < 4; ++os) {
      s.bank_cost[g][bank][os] = b_cost[os];
      s.bank_upack[g][bank][os] = b_up[os];
    }
    __syncwarp();

    if (bank < 4) {
      const int os = bank;
      float best_v = 1e30f;
      uint8_t best_in = 0u;
      uint8_t best_c_bit = 0u;
      uint64_t best_up = 0ull;
      for (int sin = 0; sin < 4; ++sin) {
        const float prev_d = s.dp[g][sin];
        if (prev_d >= 1e29f) continue;
        const float c0 = s.bank_cost[g][2 * sin + 0][os];
        const float c1 = s.bank_cost[g][2 * sin + 1][os];
        const bool win1 = c1 < c0;
        const float tot = prev_d + (win1 ? c1 : c0);
        if (tot < best_v) {
          best_v = tot;
          best_in = static_cast<uint8_t>(sin);
          best_c_bit = win1 ? 1u : 0u;
          best_up = s.bank_upack[g][2 * sin + (win1 ? 1 : 0)][os];
        }
      }
      s.bank_cost[g][0][os] = best_v;
      s.bp_prev[g][st][os] = best_in;
      s.bp_c[g][st][os] = best_c_bit;
      s.bp_upack[g][st][os] = best_up;
    }
    __syncwarp();
    if (bank < 4) {
      s.dp[g][bank] = s.bank_cost[g][0][bank];
    }
    __syncwarp();
  }

  if (bank == 0) {
    int cur_s = 0;
    float best_f = s.dp[g][0];
    for (int si = 1; si < 4; ++si) {
      if (s.dp[g][si] < best_f) {
        best_f = s.dp[g][si];
        cur_s = si;
      }
    }
    for (int st = 3; st >= 0; --st) {
      s.cand_c[g][st] = s.bp_c[g][st][cur_s];
      unpack_u8x8(s.bp_upack[g][st][cur_s], s.cand_u[g][st]);
      cur_s = s.bp_prev[g][st][cur_s] & 3u;
    }
  }
  __syncwarp();
}

template <int B_HI, int B_LO>
__device__ __forceinline__ void decode_slice_levels_to_yrot(
    const uint8_t (&c_sl)[4], const uint8_t (&u_sl)[4][8], int q, float* y_rot_dst) {
  int st_fwd = 0;
  for (int st = 0; st < 4; ++st) {
    const int bank = (st_fwd << 1) | static_cast<int>(c_sl[st] & 1u);
    const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
#pragma unroll
    for (int i = 0; i < 4; ++i) y_rot_dst[col + i] = level_val<B_HI>(bank, u_sl[st][i]);
#pragma unroll
    for (int i = 4; i < 8; ++i) y_rot_dst[col + i] = level_val<B_LO>(bank, u_sl[st][i]);
    st_fwd = static_cast<int>((u_sl[st][0] & 1u) | ((u_sl[st][1] & 1u) << 1));
  }
}

__device__ __forceinline__ void eval_input_weighted_scale_and_err(
    const WarpImatScratch& s, const float* y_rot_buf, int lane,
    uint16_t& out_dw_bits, float& out_err_w, float fixed_d, float& out_err_fixed) {
  float q0 = y_rot_buf[lane * 4 + 0];
  float q1 = y_rot_buf[lane * 4 + 1];
  float q2 = y_rot_buf[lane * 4 + 2];
  float q3 = y_rot_buf[lane * 4 + 3];
  rot128_2x64_inv_in_reg(q0, q1, q2, q3, lane);

  const float w0 = s.w_in[lane * 4 + 0], w1 = s.w_in[lane * 4 + 1];
  const float w2 = s.w_in[lane * 4 + 2], w3 = s.w_in[lane * 4 + 3];
  const float h0 = s.h_blk[lane * 4 + 0], h1 = s.h_blk[lane * 4 + 1];
  const float h2 = s.h_blk[lane * 4 + 2], h3 = s.h_blk[lane * 4 + 3];

  float num = h0 * w0 * q0 + h1 * w1 * q1 + h2 * w2 * q2 + h3 * w3 * q3;
  float den = h0 * q0 * q0 + h1 * q1 * q1 + h2 * q2 * q2 + h3 * q3 * q3;
  for (int m = 16; m >= 1; m >>= 1) {
    num += __shfl_xor_sync(0xFFFFFFFFu, num, m);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, m);
  }
  out_dw_bits = (den > 0.0f) ? float_to_f16_subnormal_safe(num / den) : 0u;
  const float dw = f16_to_f32(out_dw_bits);

  const float e0_w = w0 - dw * q0, e1_w = w1 - dw * q1, e2_w = w2 - dw * q2, e3_w = w3 - dw * q3;
  float err_w = h0 * e0_w * e0_w + h1 * e1_w * e1_w + h2 * e2_w * e2_w + h3 * e3_w * e3_w;

  const float e0_f = w0 - fixed_d * q0, e1_f = w1 - fixed_d * q1, e2_f = w2 - fixed_d * q2, e3_f = w3 - fixed_d * q3;
  float err_f = h0 * e0_f * e0_f + h1 * e1_f * e1_f + h2 * e2_f * e2_f + h3 * e3_f * e3_f;

  for (int m = 16; m >= 1; m >>= 1) {
    err_w += __shfl_xor_sync(0xFFFFFFFFu, err_w, m);
    err_f += __shfl_xor_sync(0xFFFFFFFFu, err_f, m);
  }
  out_err_w = err_w;
  out_err_fixed = err_f;
}

template <int TYPE, int SRC_KIND>
__global__ void __launch_bounds__(128, 3)
k_encode_vtq128_imatrix(
    const uint8_t* __restrict__ src_in,
    const float* __restrict__ d_imatrix,
    uint8_t* __restrict__ out_blocks,
    double* __restrict__ stats_out,
    int* __restrict__ bad_out,
    int64_t blk_offset,
    int64_t cur_blocks,
    int nb_row,
    int64_t rows_per_group,
    int n_groups,
    float damping,
    double global_h_scale) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == kVTQ_T2) ? 2 : ((TYPE == kVTQ_T2P5 || TYPE == kVTQ_T3) ? 3 : ((TYPE == kVTQ_T5) ? 5 : 4));
  constexpr int B_LO = (TYPE == kVTQ_T2 || TYPE == kVTQ_T2P5) ? 2 : ((TYPE == kVTQ_T3 || TYPE == kVTQ_T3P5) ? 3 : ((TYPE == kVTQ_T4) ? 4 : 5));
  constexpr float kVmax = tier_vmax<TYPE>();

  __shared__ WarpImatScratch sm[4];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
  if (blk >= cur_blocks) return;

  WarpImatScratch& s = sm[warp_id];
  const int64_t global_blk = blk_offset + blk;
  const int64_t row = global_blk / nb_row;
  const int col_blk = static_cast<int>(global_blk - row * nb_row);
  int grp = 0;
  if (n_groups > 1) {
    const int64_t g64 = row / rows_per_group;
    grp = (g64 >= n_groups) ? (n_groups - 1) : static_cast<int>(g64);
  }

  float w0, w1, w2, w3;
  load_src_lane4<SRC_KIND>(src_in, blk, lane, w0, w1, w2, w3);
  const float* hb_ptr = d_imatrix + (static_cast<int64_t>(grp) * nb_row + col_blk) * 128 + lane * 4;
  const float4 hv = __ldg(reinterpret_cast<const float4*>(hb_ptr));

  const bool bad_lane = !isfinite(w0) || !isfinite(w1) || !isfinite(w2) || !isfinite(w3) ||
                        !isfinite(hv.x) || !isfinite(hv.y) || !isfinite(hv.z) || !isfinite(hv.w) ||
                        (hv.x <= 0.0f) || (hv.y <= 0.0f) || (hv.z <= 0.0f) || (hv.w <= 0.0f);

  float h_sum = hv.x + hv.y + hv.z + hv.w;
  float w_sig_raw = hv.x * w0 * w0 + hv.y * w1 * w1 + hv.z * w2 * w2 + hv.w * w3 * w3;
  for (int m = 16; m >= 1; m >>= 1) {
    h_sum += __shfl_xor_sync(0xFFFFFFFFu, h_sum, m);
    w_sig_raw += __shfl_xor_sync(0xFFFFFFFFu, w_sig_raw, m);
  }
  const float h_blk_mean = h_sum * (1.0f / 128.0f);
  const float inv_h_mean = (h_blk_mean > 0.0f) ? (1.0f / h_blk_mean) : 1.0f;

  uint8_t* dst = out_blocks ? (out_blocks + blk * BB) : nullptr;
  if (__any_sync(0xFFFFFFFFu, bad_lane || !isfinite(h_blk_mean) || !(h_blk_mean > 0.0f) || !isfinite(w_sig_raw))) {
    if (dst) {
      for (int i = lane; i < BB; i += 32) dst[i] = 0u;
    }
    if (lane == 0 && bad_out) atomicExch(bad_out, 1);
    return;
  }

  const float hn0 = hv.x * inv_h_mean, hn1 = hv.y * inv_h_mean;
  const float hn2 = hv.z * inv_h_mean, hn3 = hv.w * inv_h_mean;
  s.w_in[lane * 4 + 0] = w0; s.w_in[lane * 4 + 1] = w1; s.w_in[lane * 4 + 2] = w2; s.w_in[lane * 4 + 3] = w3;
  s.h_blk[lane * 4 + 0] = hn0; s.h_blk[lane * 4 + 1] = hn1; s.h_blk[lane * 4 + 2] = hn2; s.h_blk[lane * 4 + 3] = hn3;

  float r0 = w0, r1 = w1, r2 = w2, r3 = w3;
  rot128_2x64_in_reg(r0, r1, r2, r3, lane);
  s.w_rot[lane * 4 + 0] = r0; s.w_rot[lane * 4 + 1] = r1; s.w_rot[lane * 4 + 2] = r2; s.w_rot[lane * 4 + 3] = r3;

  float ss_rot = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
  float w_ss_in = hn0 * w0 * w0 + hn1 * w1 * w1 + hn2 * w2 * w2 + hn3 * w3 * w3;
  float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
  for (int m = 16; m >= 1; m >>= 1) {
    ss_rot += __shfl_xor_sync(0xFFFFFFFFu, ss_rot, m);
    w_ss_in += __shfl_xor_sync(0xFFFFFFFFu, w_ss_in, m);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
  }
  __syncwarp();

  if (amax == 0.0f) {
    if (dst) {
      for (int i = lane; i < BB; i += 32) dst[i] = 0u;
    }
    return;
  }

  // Precompute Kronecker-Hadamard eigenvalues hm8[b][0..7] and inv_hm16[b][0..15] for b in {0, 1}:
  {
    const int b64 = (lane >> 3) & 1;
    const int j8 = lane & 7;
    float sum8 = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) sum8 += s.h_blk[b64 * 64 + c * 8 + j8];
    const float hm8_v = sum8 * 0.125f;
    float m_b = hm8_v;
    for (int m = 4; m >= 1; m >>= 1) m_b += __shfl_xor_sync(0xFFFFFFFFu, m_b, m);
    m_b *= 0.125f;
    if (lane < 16) {
      s.hm8[b64][j8] = hm8_v + damping * m_b;
    }
  }
  {
    const int b64 = lane >> 4;
    const int j16 = lane & 15;
    float sum16 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) sum16 += s.h_blk[b64 * 64 + c * 16 + j16];
    const float hm16_v = sum16 * 0.25f;
    float m16 = hm16_v;
    for (int m = 8; m >= 1; m >>= 1) m16 += __shfl_xor_sync(0xFFFFFFFFu, m16, m);
    m16 *= 0.0625f;
    s.inv_hm16[b64][j16] = 1.0f / fmaxf(hm16_v + damping * m16, 1e-12f);
  }
  __syncwarp();

  const float rms = sqrtf(ss_rot * (1.0f / 128.0f));
  const float w_rms = sqrtf(w_ss_in * (1.0f / 128.0f));
  const uint16_t init_bits[7] = {
      float_to_f16_subnormal_safe(rms * (0.82f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (0.90f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (0.96f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (1.04f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (1.16f / 16.0f)),
      float_to_f16_subnormal_safe(w_rms * (0.96f / 16.0f)),
      float_to_f16_subnormal_safe(amax * (1.0f / kVmax)),
  };

  float best_err = 1e38f;
  uint16_t best_d_bits = init_bits[2];

  // Phase 1: Fast multi-scale screening (lanes 0..3 run closed-form Viterbi on slices q=0..3, all 32 lanes evaluate
  // exact input-space weighted d* & unweighted d_u so best_err is strictly <= VTQ 1.0 weighted distortion):
  float rx_q[4][8];
  if (lane < 4) {
    const int q = lane;
    for (int st = 0; st < 4; ++st) {
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
#pragma unroll
      for (int i = 0; i < 8; ++i) rx_q[st][i] = s.w_rot[col + i];
    }
  }

  for (int ci = 0; ci < 7; ++ci) {
    uint16_t d_bits = init_bits[ci];
    if (ci > 0 && d_bits == init_bits[ci - 1]) continue;
    float d_val = f16_to_f32(d_bits);

    for (int pass = 0; pass < 2; ++pass) {
      uint8_t tc[4] = {};
      uint8_t tu[4][8] = {};
      float ty[4][8] = {};
      float num_u = 0.0f, den_u = 0.0f;
      bool ok_vit = true;
      if (lane < 4) {
        const int q = lane;
        const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
        ok_vit = viterbi4_slice32<B_HI, B_LO>(rx_q, inv_d, tc, tu, ty);
        for (int st = 0; st < 4; ++st) {
          const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
          s.cand_c[q][st] = tc[st];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            s.cand_u[q][st][i] = tu[st][i];
            s.y_try[col + i] = ty[st][i];
            num_u += rx_q[st][i] * ty[st][i];
            den_u += ty[st][i] * ty[st][i];
          }
        }
      }
      if (__any_sync(0xFFFFFFFFu, !ok_vit)) {
        if (lane == 0 && bad_out) atomicExch(bad_out, 1);
        return;
      }
      for (int m = 16; m >= 1; m >>= 1) {
        num_u += __shfl_xor_sync(0xFFFFFFFFu, num_u, m);
        den_u += __shfl_xor_sync(0xFFFFFFFFu, den_u, m);
      }
      const uint16_t du_bits = (den_u > 0.0f) ? float_to_f16_subnormal_safe(num_u / den_u) : 0u;
      const float du_val = f16_to_f32(du_bits);
      __syncwarp();

      uint16_t dw_bits = 0u;
      float err_w = 1e38f, err_u = 1e38f;
      eval_input_weighted_scale_and_err(s, s.y_try, lane, dw_bits, err_w, du_val, err_u);
      const bool pick_w = (err_w <= err_u);
      const uint16_t win_bits = pick_w ? dw_bits : du_bits;
      const float win_err = pick_w ? err_w : err_u;

      if (win_err < best_err) {
        best_err = win_err;
        best_d_bits = win_bits;
        if (lane < 16) {
          const int q = lane >> 2;
          const int st = lane & 3;
          s.best_c[q][st] = s.cand_c[q][st];
#pragma unroll
          for (int i = 0; i < 8; ++i) s.best_u[q][st][i] = s.cand_u[q][st][i];
        }
        s.y_cur[lane * 4 + 0] = s.y_try[lane * 4 + 0];
        s.y_cur[lane * 4 + 1] = s.y_try[lane * 4 + 1];
        s.y_cur[lane * 4 + 2] = s.y_try[lane * 4 + 2];
        s.y_cur[lane * 4 + 3] = s.y_try[lane * 4 + 3];
      }
      __syncwarp();
      d_val = f16_to_f32(win_bits);
    }
  }

  // Phase 2a: Full 4-slice simultaneous G_8 parity-codebook pass at best_d_bits:
  {
    const float d_cur = f16_to_f32(best_d_bits);
    const float inv_d = (d_cur > 0.0f) ? (1.0f / d_cur) : 0.0f;
    if (lane < 16) {
      const int q = lane >> 2;
      const int st = lane & 3;
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
#pragma unroll
      for (int i = 0; i < 8; ++i) s.z_in[q][st][i] = s.w_rot[col + i] * inv_d;
    }
    __syncwarp();
    viterbi4_warp_g8<B_HI, B_LO>(s, lane);
    if (lane < 4) {
      decode_slice_levels_to_yrot<B_HI, B_LO>(s.cand_c[lane], s.cand_u[lane], lane, s.y_try);
    }
    __syncwarp();

    uint16_t dw_bits = 0u;
    float err_w = 1e38f, err_fixed = 1e38f;
    eval_input_weighted_scale_and_err(s, s.y_try, lane, dw_bits, err_w, d_cur, err_fixed);
    const bool pick_w = (err_w <= err_fixed);
    const uint16_t win_bits = pick_w ? dw_bits : best_d_bits;
    const float win_err = pick_w ? err_w : err_fixed;
    if (win_err < best_err) {
      best_err = win_err;
      best_d_bits = win_bits;
      if (lane < 16) {
        const int q = lane >> 2;
        const int st = lane & 3;
        s.best_c[q][st] = s.cand_c[q][st];
#pragma unroll
        for (int i = 0; i < 8; ++i) s.best_u[q][st][i] = s.cand_u[q][st][i];
      }
      s.y_cur[lane * 4 + 0] = s.y_try[lane * 4 + 0];
      s.y_cur[lane * 4 + 1] = s.y_try[lane * 4 + 1];
      s.y_cur[lane * 4 + 2] = s.y_try[lane * 4 + 2];
      s.y_cur[lane * 4 + 3] = s.y_try[lane * 4 + 3];
    }
    __syncwarp();
  }

  // Phase 2b: 3 sweeps of Gauss-Seidel Slice-32 Block Coordinate Descent using analytical G_16^-1
  // (evaluating 4 step sizes omega in {1.0, 0.70, 0.45, 1.20} in parallel across the 4 sub-warps!):
  constexpr float kOmegas[4] = {1.0f, 0.70f, 0.45f, 1.20f};
  for (int sweep = 0; sweep < 3; ++sweep) {
    float d_cur = f16_to_f32(best_d_bits);
    if (!(d_cur > 0.0f)) break;
    const float inv_d = 1.0f / d_cur;

    for (int q_idx = 0; q_idx < 4; ++q_idx) {
      // 1. Exact input-space weighted residual rotated back by R_128:
      float q0 = s.y_cur[lane * 4 + 0], q1 = s.y_cur[lane * 4 + 1];
      float q2 = s.y_cur[lane * 4 + 2], q3 = s.y_cur[lane * 4 + 3];
      rot128_2x64_inv_in_reg(q0, q1, q2, q3, lane);

      float gr0 = s.h_blk[lane * 4 + 0] * (s.w_in[lane * 4 + 0] - d_cur * q0);
      float gr1 = s.h_blk[lane * 4 + 1] * (s.w_in[lane * 4 + 1] - d_cur * q1);
      float gr2 = s.h_blk[lane * 4 + 2] * (s.w_in[lane * 4 + 2] - d_cur * q2);
      float gr3 = s.h_blk[lane * 4 + 3] * (s.w_in[lane * 4 + 3] - d_cur * q3);
      rot128_2x64_in_reg(gr0, gr1, gr2, gr3, lane);
      s.g_rot[lane * 4 + 0] = gr0 * inv_d;
      s.g_rot[lane * 4 + 1] = gr1 * inv_d;
      s.g_rot[lane * 4 + 2] = gr2 * inv_d;
      s.g_rot[lane * 4 + 3] = gr3 * inv_d;
      __syncwarp();

      // 2. Simultaneous 16-lane G_16^-1 on b64=0 (lanes 0..15) and b64=1 (lanes 16..31) in 8 shuffles:
      const int b64 = lane >> 4;
      const int j16 = lane & 15;
      const int col16 = b64 * 64 + 16 * q_idx + j16;
      float gv = s.g_rot[col16];
#pragma unroll
      for (int mask = 1; mask <= 8; mask <<= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        gv = ((j16 & mask) != 0) ? (pv - gv) : (gv + pv);
      }
      gv *= s.inv_hm16[b64][j16] * 0.0625f;
#pragma unroll
      for (int mask = 1; mask <= 8; mask <<= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        gv = ((j16 & mask) != 0) ? (pv - gv) : (gv + pv);
      }

      const float y_old_el = s.y_cur[col16];
      const int st_local = b64 * 2 + (j16 >> 3);
      const int i_local = j16 & 7;
#pragma unroll
      for (int om = 0; om < 4; ++om) {
        s.z_in[om][st_local][i_local] = y_old_el + kOmegas[om] * gv;
      }
      __syncwarp();

      // 3. Solve all 4 step-size candidates simultaneously across the 4 sub-warps:
      viterbi4_warp_g8<B_HI, B_LO>(s, lane);

      // 4. Monotonically accept any candidate that strictly reduces true input-space weighted error:
      for (int om = 0; om < 4; ++om) {
        s.y_try[lane * 4 + 0] = s.y_cur[lane * 4 + 0];
        s.y_try[lane * 4 + 1] = s.y_cur[lane * 4 + 1];
        s.y_try[lane * 4 + 2] = s.y_cur[lane * 4 + 2];
        s.y_try[lane * 4 + 3] = s.y_cur[lane * 4 + 3];
        __syncwarp();
        if (lane == 0) {
          decode_slice_levels_to_yrot<B_HI, B_LO>(s.cand_c[om], s.cand_u[om], q_idx, s.y_try);
        }
        __syncwarp();

        uint16_t unused_dw = 0u;
        float unused_ew = 0.0f, err_try = 1e38f;
        eval_input_weighted_scale_and_err(s, s.y_try, lane, unused_dw, unused_ew, d_cur, err_try);
        if (err_try < best_err) {
          best_err = err_try;
          if (lane < 4) {
            s.best_c[q_idx][lane] = s.cand_c[om][lane];
#pragma unroll
            for (int i = 0; i < 8; ++i) s.best_u[q_idx][lane][i] = s.cand_u[om][lane][i];
          }
          s.y_cur[lane * 4 + 0] = s.y_try[lane * 4 + 0];
          s.y_cur[lane * 4 + 1] = s.y_try[lane * 4 + 1];
          s.y_cur[lane * 4 + 2] = s.y_try[lane * 4 + 2];
          s.y_cur[lane * 4 + 3] = s.y_try[lane * 4 + 3];
        }
        __syncwarp();
      }
    }

    // End-of-sweep exact optimal weighted FP16 scale d* refit:
    uint16_t dw_bits = 0u;
    float err_w = 1e38f, err_cur = 1e38f;
    eval_input_weighted_scale_and_err(s, s.y_cur, lane, dw_bits, err_w, d_cur, err_cur);
    if (err_w < best_err) {
      best_err = err_w;
      best_d_bits = dw_bits;
    }
    __syncwarp();
  }

  if (!(best_err < 1e37f)) {
    if (lane == 0 && bad_out) atomicExch(bad_out, 1);
    return;
  }

  if (dst) {
    if (lane == 0) {
      dst[0] = static_cast<uint8_t>(best_d_bits & 0xFFu);
      dst[1] = static_cast<uint8_t>(best_d_bits >> 8);
    }
    if (lane < 4) {
      write_canonical_slice<TYPE>(dst + 2, lane, s.best_c[lane], s.best_u[lane]);
    }
  }

  if (stats_out && lane == 0) {
    const double scale_back = static_cast<double>(h_blk_mean) * global_h_scale;
    atomicAdd(&stats_out[0], static_cast<double>(best_err) * scale_back);
    atomicAdd(&stats_out[1], static_cast<double>(w_sig_raw) * global_h_scale);
  }
}

__host__ __device__ __forceinline__ int perm128_col(int idx128) {
  const int q = idx128 >> 5;
  const int st = (idx128 >> 3) & 3;
  const int i = idx128 & 7;
  return ((st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2))) + i;
}

__global__ void __launch_bounds__(256)
k_rot_to_causal_perm(const float* __restrict__ w_rot, float* __restrict__ w_perm, int m_rows, int k_cols) {
  const int64_t total = static_cast<int64_t>(m_rows) * k_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / k_cols);
  const int c = static_cast<int>(idx - static_cast<int64_t>(r) * k_cols);
  const int b = c >> 7;
  const int sub = c & 127;
  w_perm[idx] = w_rot[static_cast<int64_t>(r) * k_cols + b * 128 + perm128_col(sub)];
}

// 1 warp (32 threads) encodes 1 full row [k_cols] with exact causal Cholesky LDLQ feedback across blocks & slices:
template <int TYPE>
__global__ void __launch_bounds__(128, 2)
k_encode_vtq128_ldlq_row(const float* __restrict__ w_perm, const float* __restrict__ f_low,
                         const float* __restrict__ d_diag, float* __restrict__ err_buf,
                         uint8_t* __restrict__ out_blocks, double* __restrict__ stats_out,
                         int* __restrict__ bad_out, int m_rows, int k_cols) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == kVTQ_T2) ? 2 : ((TYPE == kVTQ_T2P5 || TYPE == kVTQ_T3) ? 3 : ((TYPE == kVTQ_T5) ? 5 : 4));
  constexpr int B_LO = (TYPE == kVTQ_T2 || TYPE == kVTQ_T2P5) ? 2 : ((TYPE == kVTQ_T3 || TYPE == kVTQ_T3P5) ? 3 : ((TYPE == kVTQ_T4) ? 4 : 5));
  constexpr float kVmax = tier_vmax<TYPE>();

  const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row >= m_rows) return;
  const int lane = threadIdx.x & 31;
  const int nb = k_cols >> 7;

  const float* wr = w_perm + static_cast<int64_t>(row) * k_cols;
  float* er = err_buf + static_cast<int64_t>(row) * k_cols;

  for (int b = 0; b < nb; ++b) {
    const int c0 = b * 128;
    // 1. Cross-block causal feedback into the 128 elements of block b (each lane computes 4 elements: 4*lane + 0..3):
    float t4[4], m4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int sub = lane * 4 + k;
      const int col = c0 + sub;
      float fb = 0.0f;
      const float* f_row = f_low + static_cast<int64_t>(col) * k_cols;
      for (int p = 0; p < c0; ++p) fb += er[p] * f_row[p];
      t4[k] = wr[col] + fb;
      m4[k] = d_diag[col];
    }

    float d_mean = m4[0] + m4[1] + m4[2] + m4[3];
    for (int m = 16; m >= 1; m >>= 1) d_mean += __shfl_xor_sync(0xFFFFFFFFu, d_mean, m);
    const float inv_d_mean = (d_mean > 1e-20f) ? (128.0f / d_mean) : 1.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) m4[k] *= inv_d_mean;

    float ss = 0.0f, amax = 0.0f;
    bool bad_lane = (!isfinite(d_mean) || !isfinite(inv_d_mean));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (!isfinite(t4[k]) || !isfinite(m4[k]) || m4[k] < 0.0f) bad_lane = true;
      const float av = fabsf(t4[k]);
      ss += av * av;
      if (av > amax) amax = av;
    }
    for (int m = 16; m >= 1; m >>= 1) {
      ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    }

    uint8_t* dst = out_blocks + (static_cast<int64_t>(row) * nb + b) * BB;
    if (__any_sync(0xFFFFFFFFu, bad_lane || !isfinite(ss) || !isfinite(amax))) {
      for (int i = lane; i < BB; i += 32) dst[i] = 0u;
      if (lane == 0 && bad_out) atomicExch(bad_out, 1);
      return;
    }
    if (amax == 0.0f) {
      for (int i = lane; i < BB; i += 32) dst[i] = 0u;
      for (int k = 0; k < 4; ++k) er[c0 + lane * 4 + k] = wr[c0 + lane * 4 + k];
      __syncwarp();
      continue;
    }

    // Gather slice q = (lane & 3) into lanes 0..3 for multi-scale FP16 block-scale optimization:
    float rx_q[4][8], wm_q[4][8];
#pragma unroll
    for (int src_lane = 0; src_lane < 32; ++src_lane) {
      const int sq = src_lane >> 3;
      const int idx32 = (src_lane & 7) * 4;
      const float tv0 = __shfl_sync(0xFFFFFFFFu, t4[0], src_lane);
      const float tv1 = __shfl_sync(0xFFFFFFFFu, t4[1], src_lane);
      const float tv2 = __shfl_sync(0xFFFFFFFFu, t4[2], src_lane);
      const float tv3 = __shfl_sync(0xFFFFFFFFu, t4[3], src_lane);
      const float mv0 = __shfl_sync(0xFFFFFFFFu, m4[0], src_lane);
      const float mv1 = __shfl_sync(0xFFFFFFFFu, m4[1], src_lane);
      const float mv2 = __shfl_sync(0xFFFFFFFFu, m4[2], src_lane);
      const float mv3 = __shfl_sync(0xFFFFFFFFu, m4[3], src_lane);
      if (lane == sq) {
        const int st = idx32 >> 3;
        const int off = idx32 & 7;
        rx_q[st][off + 0] = tv0; rx_q[st][off + 1] = tv1; rx_q[st][off + 2] = tv2; rx_q[st][off + 3] = tv3;
        wm_q[st][off + 0] = mv0; wm_q[st][off + 1] = mv1; wm_q[st][off + 2] = mv2; wm_q[st][off + 3] = mv3;
      }
    }

    const float rms = sqrtf(ss * (1.0f / 128.0f));
    const uint16_t init_bits[5] = {
        float_to_f16_subnormal_safe(rms * (0.84f / 16.0f)),
        float_to_f16_subnormal_safe(rms * (0.96f / 16.0f)),
        float_to_f16_subnormal_safe(rms * (1.08f / 16.0f)),
        float_to_f16_subnormal_safe(rms * (1.22f / 16.0f)),
        float_to_f16_subnormal_safe(amax * (1.0f / kVmax)),
    };

    float best_e = 1e38f;
    uint16_t best_d_bits = init_bits[1];
    for (int ci = 0; ci < 5; ++ci) {
      uint16_t d_bits = init_bits[ci];
      if (ci > 0 && d_bits == init_bits[ci - 1]) continue;
      float d_val = f16_to_f32(d_bits);
      for (int pass = 0; pass < 2; ++pass) {
        uint8_t tc[4] = {};
        uint8_t tu[4][8] = {};
        float ty[4][8] = {};
        float num = 0.0f, den = 0.0f;
        bool ok_vit = true;
        if (lane < 4) {
          const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
          ok_vit = viterbi4_slice32_w<B_HI, B_LO>(rx_q, wm_q, inv_d, tc, tu, ty);
#pragma unroll
          for (int st = 0; st < 4; ++st) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              num += wm_q[st][i] * rx_q[st][i] * ty[st][i];
              den += wm_q[st][i] * ty[st][i] * ty[st][i];
            }
          }
        }
        if (__any_sync(0xFFFFFFFFu, !ok_vit)) {
          if (lane == 0 && bad_out) atomicExch(bad_out, 1);
          return;
        }
        num += __shfl_xor_sync(0xFFFFFFFFu, num, 1);
        num += __shfl_xor_sync(0xFFFFFFFFu, num, 2);
        den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
        den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
        d_bits = __shfl_sync(0xFFFFFFFFu, (den > 0.0f) ? float_to_f16_subnormal_safe(num / den) : 0u, 0);
        d_val = f16_to_f32(d_bits);

        float e = 0.0f;
        if (lane < 4) {
#pragma unroll
          for (int st = 0; st < 4; ++st) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float df = rx_q[st][i] - ty[st][i] * d_val;
              e += wm_q[st][i] * df * df;
            }
          }
        }
        e += __shfl_xor_sync(0xFFFFFFFFu, e, 1);
        e += __shfl_xor_sync(0xFFFFFFFFu, e, 2);
        e = __shfl_sync(0xFFFFFFFFu, e, 0);
        if (e < best_e) {
          best_e = e;
          best_d_bits = d_bits;
        }
      }
    }

    if (lane == 0) {
      dst[0] = static_cast<uint8_t>(best_d_bits & 0xFFu);
      dst[1] = static_cast<uint8_t>(best_d_bits >> 8);
    }
    const float d_final = f16_to_f32(best_d_bits);
    const float inv_d_final = (d_final > 0.0f) ? (1.0f / d_final) : 0.0f;

    // 2. Sequential slice-by-slice (q = 0..3, 32 weights each) causal intra-block LDLQ feedback:
    for (int q = 0; q < 4; ++q) {
      const int s0 = c0 + q * 32;
      const int col = s0 + lane;
      float fb_el = 0.0f;
      const float* f_row = f_low + static_cast<int64_t>(col) * k_cols;
      for (int p = 0; p < s0; ++p) fb_el += er[p] * f_row[p];
      const float target_el = wr[col] + fb_el;
      const float wm_el = d_diag[col] * inv_d_mean;

      float sl_x[4][8], sl_w[4][8];
      for (int sl = 0; sl < 32; ++sl) {
        const float tx = __shfl_sync(0xFFFFFFFFu, target_el, sl);
        const float tw = __shfl_sync(0xFFFFFFFFu, wm_el, sl);
        sl_x[sl >> 3][sl & 7] = tx;
        sl_w[sl >> 3][sl & 7] = tw;
      }

      uint8_t qc[4] = {};
      uint8_t qu[4][8] = {};
      float qy[4][8] = {};
      bool ok_q = true;
      if (lane == 0) {
        ok_q = viterbi4_slice32_w<B_HI, B_LO>(sl_x, sl_w, inv_d_final, qc, qu, qy);
        if (ok_q) write_canonical_slice<TYPE>(dst + 2, q, qc, qu);
      }
      if (__any_sync(0xFFFFFFFFu, !ok_q)) {
        if (lane == 0 && bad_out) atomicExch(bad_out, 1);
        return;
      }
      float rec_lane = 0.0f;
      for (int sl = 0; sl < 32; ++sl) {
        const float yv = __shfl_sync(0xFFFFFFFFu, qy[sl >> 3][sl & 7], 0);
        if (lane == sl) rec_lane = yv * d_final;
      }
      er[col] = wr[col] - rec_lane;
      __syncwarp();
    }
  }

  // Exact Hessian-weighted output SQNR accumulation: ||D^{1/2} U w||^2 / ||D^{1/2} U (w - q)||^2
  // Using U_SS (x_S + U_SS^{-1} U_SP x_P) = U_SS x_S + U_SP x_P across each 32-weight slice S:
  if (stats_out) {
    double row_err = 0.0, row_sig = 0.0;
    for (int s0 = 0; s0 < k_cols; s0 += 32) {
      const int col = s0 + lane;
      const float* f_row = f_low + static_cast<int64_t>(col) * k_cols;
      double vw = wr[col], ve = er[col];
      for (int p = 0; p < s0; ++p) {
        const double fp = f_row[p];
        vw += fp * wr[p];
        ve += fp * er[p];
      }
      double uw = vw, ue = ve;
      for (int m = 0; m < 32; ++m) {
        const double vw_m = __shfl_sync(0xFFFFFFFFu, vw, m);
        const double ve_m = __shfl_sync(0xFFFFFFFFu, ve, m);
        if (m < lane) {
          const double u_lm = f_row[s0 + m];
          uw += u_lm * vw_m;
          ue += u_lm * ve_m;
        }
      }
      const double dv = d_diag[col];
      row_sig += dv * uw * uw;
      row_err += dv * ue * ue;
    }
    for (int m = 16; m >= 1; m >>= 1) {
      row_err += __shfl_xor_sync(0xFFFFFFFFu, row_err, m);
      row_sig += __shfl_xor_sync(0xFFFFFFFFu, row_sig, m);
    }
    if (lane == 0) {
      atomicAdd(&stats_out[0], row_err);
      atomicAdd(&stats_out[1], row_sig);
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
  float* d_imat = nullptr;
  size_t cap_imat = 0;
  double* d_stats = nullptr;
  int* d_bad = nullptr;

  bool ensure(size_t in_bytes, size_t n_elems, size_t out_bytes, size_t imat_elems = 0) {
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
    if (imat_elems > cap_imat) {
      if (d_imat) cudaFree(d_imat);
      d_imat = nullptr; cap_imat = 0;
      if (cudaMalloc(&d_imat, imat_elems * sizeof(float)) != cudaSuccess) return false;
      cap_imat = imat_elems;
    }
    if (!d_stats) {
      if (cudaMalloc(&d_stats, 2 * sizeof(double)) != cudaSuccess) return false;
    }
    if (!d_bad) {
      if (cudaMalloc(&d_bad, sizeof(int)) != cudaSuccess) return false;
    }
    return true;
  }
};

DevBuf g_devs[16];

int launch_encode(int type, const float* d_rot, uint8_t* d_out, double* d_stats, int* d_bad, int64_t n_blocks) {
  const unsigned grid = static_cast<unsigned>((n_blocks + 31) / 32);
  switch (type) {
    case kVTQ_T2:   k_encode_vtq128<kVTQ_T2><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T2P5: k_encode_vtq128<kVTQ_T2P5><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T3:   k_encode_vtq128<kVTQ_T3><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T3P5: k_encode_vtq128<kVTQ_T3P5><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T4:   k_encode_vtq128<kVTQ_T4><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T5:   k_encode_vtq128<kVTQ_T5><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int launch_encode_ldlq(int type, const float* d_w_perm, const float* d_f_low, const float* d_diag,
                       float* d_err, uint8_t* d_out, double* d_stats, int* d_bad, int m_rows, int k_cols) {
  const unsigned grid = static_cast<unsigned>((m_rows + 3) / 4);
  switch (type) {
    case kVTQ_T2:   k_encode_vtq128_ldlq_row<kVTQ_T2><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T2P5: k_encode_vtq128_ldlq_row<kVTQ_T2P5><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T3:   k_encode_vtq128_ldlq_row<kVTQ_T3><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T3P5: k_encode_vtq128_ldlq_row<kVTQ_T3P5><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T4:   k_encode_vtq128_ldlq_row<kVTQ_T4><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T5:   k_encode_vtq128_ldlq_row<kVTQ_T5><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

void apply_sign64_inplace_f64(double v[64]) {
  for (int w = 0; w < 2; ++w) {
    const uint32_t mask = sign64_word(w);
    for (int b = 0; b < 32; ++b) {
      if ((mask >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
    }
  }
}

void fwht64_inplace_f64(double v[64]) {
  for (int stride = 1; stride < 64; stride <<= 1) {
    const int step = stride << 1;
    for (int base = 0; base < 64; base += step) {
      for (int i = 0; i < stride; ++i) {
        const double a = v[base + i];
        const double b = v[base + i + stride];
        v[base + i] = a + b;
        v[base + i + stride] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) v[i] *= 0.125;
}

void rot128_2x64_fwd_f64(double v[128]) {
  apply_sign64_inplace_f64(&v[0]);
  fwht64_inplace_f64(&v[0]);
  apply_sign64_inplace_f64(&v[64]);
  fwht64_inplace_f64(&v[64]);
}

bool compute_rotated_ldlq_factors_host(const float* hessian_host, int k_cols, float damping,
                                       std::vector<float>& f_low_out, std::vector<float>& d_diag_out) {
  if (!std::isfinite(damping) || damping < 0.0f || k_cols <= 0 || (k_cols % 128) != 0) return false;
  const int nb = k_cols / 128;
  const size_t kk = static_cast<size_t>(k_cols) * static_cast<size_t>(k_cols);
  std::vector<double> hr(kk);
  double diag_sum = 0.0;
  for (int i = 0; i < k_cols; ++i) {
    for (int j = 0; j < k_cols; ++j) {
      const float hij = hessian_host[static_cast<size_t>(i) * k_cols + j];
      const float hji = hessian_host[static_cast<size_t>(j) * k_cols + i];
      if (!std::isfinite(hij) || !std::isfinite(hji)) return false;
      const double v = 0.5 * (static_cast<double>(hij) + static_cast<double>(hji));
      if (!std::isfinite(v)) return false;
      hr[static_cast<size_t>(i) * k_cols + j] = v;
    }
    diag_sum += hr[static_cast<size_t>(i) * k_cols + i];
  }
  if (!std::isfinite(diag_sum)) return false;
  const double reg_d = std::max(static_cast<double>(damping) * (diag_sum / std::max(1, k_cols)), 1e-8);
  if (!std::isfinite(reg_d)) return false;
  for (int i = 0; i < k_cols; ++i) hr[static_cast<size_t>(i) * k_cols + i] += reg_d;

  // Rotate rows and columns of H by R_64 blockwise in double precision:
  for (int i = 0; i < k_cols; ++i) {
    double* row = hr.data() + static_cast<size_t>(i) * k_cols;
    for (int b = 0; b < nb; ++b) rot128_2x64_fwd_f64(row + b * 128);
  }
  std::vector<double> col_buf(128);
  for (int j = 0; j < k_cols; ++j) {
    for (int b = 0; b < nb; ++b) {
      for (int t = 0; t < 128; ++t) col_buf[t] = hr[static_cast<size_t>(b * 128 + t) * k_cols + j];
      rot128_2x64_fwd_f64(col_buf.data());
      for (int t = 0; t < 128; ++t) hr[static_cast<size_t>(b * 128 + t) * k_cols + j] = col_buf[t];
    }
  }

  // Permute into causal [b, q, st, i] order and symmetrize in double precision:
  std::vector<int> full_perm(k_cols);
  for (int b = 0; b < nb; ++b) {
    for (int s = 0; s < 128; ++s) full_perm[b * 128 + s] = b * 128 + perm128_col(s);
  }
  std::vector<double> h_rev(kk);
  for (int i = 0; i < k_cols; ++i) {
    const int pi = full_perm[k_cols - 1 - i];
    for (int j = 0; j <= i; ++j) {
      const int pj = full_perm[k_cols - 1 - j];
      const double hij = 0.5 * (hr[static_cast<size_t>(pi) * k_cols + pj] +
                                hr[static_cast<size_t>(pj) * k_cols + pi]);
      if (!std::isfinite(hij)) return false;
      h_rev[static_cast<size_t>(i) * k_cols + j] = hij;
      h_rev[static_cast<size_t>(j) * k_cols + i] = hij;
    }
  }

  // In-place lower-triangular Cholesky on reversed H_perm: h_rev = L L^T
  for (int i = 0; i < k_cols; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = h_rev[static_cast<size_t>(i) * k_cols + j];
      for (int p = 0; p < j; ++p) {
        s -= h_rev[static_cast<size_t>(i) * k_cols + p] * h_rev[static_cast<size_t>(j) * k_cols + p];
      }
      if (i == j) {
        if (!std::isfinite(s) || !(s > 0.0)) return false;
        h_rev[static_cast<size_t>(i) * k_cols + i] = std::sqrt(s);
      } else {
        const double v = s / h_rev[static_cast<size_t>(j) * k_cols + j];
        if (!std::isfinite(v)) return false;
        h_rev[static_cast<size_t>(i) * k_cols + j] = v;
      }
    }
  }

  std::vector<double> u_f64(kk, 0.0);
  d_diag_out.assign(k_cols, 1.0f);
  for (int j_rev = 0; j_rev < k_cols; ++j_rev) {
    const double l_jj = h_rev[static_cast<size_t>(j_rev) * k_cols + j_rev];
    const int r_orig = k_cols - 1 - j_rev;
    const double d_sq = std::max(l_jj * l_jj, static_cast<double>(std::numeric_limits<float>::min()));
    const float d_val = static_cast<float>(d_sq);
    if (!std::isfinite(d_val) || !(d_val > 0.0f)) return false;
    d_diag_out[r_orig] = d_val;
    for (int i_rev = j_rev + 1; i_rev < k_cols; ++i_rev) {
      const int c_orig = k_cols - 1 - i_rev;  // c_orig < r_orig (strictly lower-triangular!)
      const double u_val = h_rev[static_cast<size_t>(i_rev) * k_cols + j_rev] / l_jj;
      if (!std::isfinite(u_val)) return false;
      u_f64[static_cast<size_t>(r_orig) * k_cols + c_orig] = u_val;
    }
  }

  // Solve U_SS * B_SP = U_SP in FP64 via forward substitution on each 32-weight slice S = [s0 : s0+32)
  // while preserving intra-slice U_SS entries in columns [s0 : s0+i):
  for (int s0 = 32; s0 < k_cols; s0 += 32) {
    for (int i = 1; i < 32; ++i) {
      const size_t row_i = static_cast<size_t>(s0 + i) * k_cols;
      for (int m = 0; m < i; ++m) {
        const double u_im = u_f64[row_i + static_cast<size_t>(s0 + m)];
        const size_t row_m = static_cast<size_t>(s0 + m) * k_cols;
        for (int p = 0; p < s0; ++p) {
          u_f64[row_i + p] -= u_im * u_f64[row_m + p];
        }
      }
    }
  }

  f_low_out.assign(kk, 0.0f);
  for (size_t idx = 0; idx < kk; ++idx) {
    const float f_val = static_cast<float>(u_f64[idx]);
    if (!std::isfinite(f_val)) return false;
    f_low_out[idx] = f_val;
  }
  return true;
}

template <int SRC_KIND>
int launch_encode_imatrix_kind(
    int type, const uint8_t* d_in, const float* d_imat, uint8_t* d_out,
    double* d_stats, int* d_bad, int64_t blk_off, int64_t cur_blocks,
    int nb_row, int64_t rows_per_group, int n_groups, float damping, double global_h_scale) {
  const unsigned grid = static_cast<unsigned>((cur_blocks + 3) / 4);
  switch (type) {
    case kVTQ_T2:
      k_encode_vtq128_imatrix<kVTQ_T2, SRC_KIND><<<grid, 128>>>(
          d_in, d_imat, d_out, d_stats, d_bad, blk_off, cur_blocks, nb_row, rows_per_group, n_groups, damping, global_h_scale);
      break;
    case kVTQ_T2P5:
      k_encode_vtq128_imatrix<kVTQ_T2P5, SRC_KIND><<<grid, 128>>>(
          d_in, d_imat, d_out, d_stats, d_bad, blk_off, cur_blocks, nb_row, rows_per_group, n_groups, damping, global_h_scale);
      break;
    case kVTQ_T3:
      k_encode_vtq128_imatrix<kVTQ_T3, SRC_KIND><<<grid, 128>>>(
          d_in, d_imat, d_out, d_stats, d_bad, blk_off, cur_blocks, nb_row, rows_per_group, n_groups, damping, global_h_scale);
      break;
    case kVTQ_T3P5:
      k_encode_vtq128_imatrix<kVTQ_T3P5, SRC_KIND><<<grid, 128>>>(
          d_in, d_imat, d_out, d_stats, d_bad, blk_off, cur_blocks, nb_row, rows_per_group, n_groups, damping, global_h_scale);
      break;
    case kVTQ_T4:
      k_encode_vtq128_imatrix<kVTQ_T4, SRC_KIND><<<grid, 128>>>(
          d_in, d_imat, d_out, d_stats, d_bad, blk_off, cur_blocks, nb_row, rows_per_group, n_groups, damping, global_h_scale);
      break;
    case kVTQ_T5:
      k_encode_vtq128_imatrix<kVTQ_T5, SRC_KIND><<<grid, 128>>>(
          d_in, d_imat, d_out, d_stats, d_bad, blk_off, cur_blocks, nb_row, rows_per_group, n_groups, damping, global_h_scale);
      break;
    default:
      return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

bool sanitize_imatrix_host(
    const float* imatrix_host, int n_groups, int k_cols,
    std::vector<float>& norm_out, double& global_scale_out) {
  if (!imatrix_host || n_groups <= 0 || k_cols <= 0 || (k_cols % 128) != 0) return false;
  const size_t total = static_cast<size_t>(n_groups) * static_cast<size_t>(k_cols);
  std::vector<double> work(total);
  std::vector<uint8_t> grp_active(static_cast<size_t>(n_groups), 0u);
  int n_active_grps = 0;

  for (int g = 0; g < n_groups; ++g) {
    double g_sum = 0.0;
    for (int k = 0; k < k_cols; ++k) {
      const float v = imatrix_host[static_cast<size_t>(g) * k_cols + k];
      if (!std::isfinite(v) || v < 0.0f) return false;
      const double dv = static_cast<double>(v);
      work[static_cast<size_t>(g) * k_cols + k] = dv;
      g_sum += dv;
    }
    if (!std::isfinite(g_sum)) return false;
    if (g_sum > 0.0) {
      grp_active[static_cast<size_t>(g)] = 1u;
      ++n_active_grps;
    }
  }

  if (n_active_grps == 0) {
    norm_out.assign(total, 1.0f);
    global_scale_out = 1.0;
    return true;
  }

  if (n_active_grps < n_groups) {
    std::vector<double> mean_prof(static_cast<size_t>(k_cols), 0.0);
    for (int g = 0; g < n_groups; ++g) {
      if (!grp_active[static_cast<size_t>(g)]) continue;
      for (int k = 0; k < k_cols; ++k) {
        mean_prof[static_cast<size_t>(k)] += work[static_cast<size_t>(g) * k_cols + k] / n_active_grps;
      }
    }
    for (int g = 0; g < n_groups; ++g) {
      if (grp_active[static_cast<size_t>(g)]) continue;
      for (int k = 0; k < k_cols; ++k) {
        work[static_cast<size_t>(g) * k_cols + k] = 0.1 * mean_prof[static_cast<size_t>(k)];
      }
    }
  }

  constexpr double kRelFloor = 1e-4;
  double total_sum = 0.0;
  for (int g = 0; g < n_groups; ++g) {
    double pos_sum = 0.0;
    int pos_cnt = 0;
    for (int k = 0; k < k_cols; ++k) {
      const double dv = work[static_cast<size_t>(g) * k_cols + k];
      if (dv > 0.0) {
        pos_sum += dv;
        ++pos_cnt;
      }
    }
    const double mean_pos = (pos_cnt > 0) ? (pos_sum / pos_cnt) : 1.0;
    const double floor_v = std::max(mean_pos * kRelFloor, 1e-300);
    for (int k = 0; k < k_cols; ++k) {
      double& cell = work[static_cast<size_t>(g) * k_cols + k];
      if (cell < floor_v) cell = floor_v;
      total_sum += cell;
    }
  }

  if (!std::isfinite(total_sum) || !(total_sum > 0.0)) return false;
  const double global_mean = total_sum / static_cast<double>(total);
  if (!std::isfinite(global_mean) || !(global_mean > 0.0)) return false;

  norm_out.resize(total);
  for (size_t idx = 0; idx < total; ++idx) {
    double nv = work[idx] / global_mean;
    if (nv < 1e-12) nv = 1e-12;
    if (nv > 1e12) nv = 1e12;
    const float fv = static_cast<float>(nv);
    if (!std::isfinite(fv) || !(fv > 0.0f)) return false;
    norm_out[idx] = fv;
  }
  global_scale_out = global_mean;
  return true;
}

template <typename KernelFn>
int encode_common_blocks_ex(int gpu_id, int type, const void* src_host, size_t in_block_bytes, int64_t n_blocks,
                            uint8_t* out_host, bool allow_null_out,
                            double* out_sqnr_db, double* out_err, double* out_sig, KernelFn launch_rot) {
  const int bb = block_bytes(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || in_block_bytes == 0 || n_blocks <= 0 || !src_host ||
      (!out_host && !allow_null_out)) {
    return -1;
  }
  constexpr int64_t kMaxChunkBlocks = 131072;
  const int64_t cap_blocks = std::min<int64_t>(n_blocks, kMaxChunkBlocks);

  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;

  const size_t cap_in_bytes = static_cast<size_t>(cap_blocks) * in_block_bytes;
  const size_t cap_elems = static_cast<size_t>(cap_blocks) * 128ull;
  const size_t cap_out_bytes = out_host ? (static_cast<size_t>(cap_blocks) * static_cast<size_t>(bb)) : 0ull;
  if (!db.ensure(cap_in_bytes, cap_elems, cap_out_bytes)) return -3;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess ||
      cudaMemset(db.d_bad, 0, sizeof(int)) != cudaSuccess) {
    return -5;
  }

  const uint8_t* src_bytes = static_cast<const uint8_t*>(src_host);
  uint8_t* d_out_ptr = out_host ? db.d_out : nullptr;
  for (int64_t blk_off = 0; blk_off < n_blocks; blk_off += kMaxChunkBlocks) {
    const int64_t cur_blocks = std::min<int64_t>(kMaxChunkBlocks, n_blocks - blk_off);
    const size_t cur_in_bytes = static_cast<size_t>(cur_blocks) * in_block_bytes;
    const size_t cur_out_bytes = static_cast<size_t>(cur_blocks) * static_cast<size_t>(bb);

    if (cudaMemcpy(db.d_in, src_bytes + static_cast<size_t>(blk_off) * in_block_bytes,
                   cur_in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      return -4;
    }
    const unsigned rgrid = static_cast<unsigned>((cur_blocks + 7) / 8);
    launch_rot(rgrid, db.d_in, db.d_rot, cur_blocks);
    if (cudaGetLastError() != cudaSuccess) return -6;
    if (launch_encode(type, db.d_rot, d_out_ptr, db.d_stats, db.d_bad, cur_blocks) != 0) return -7;
    int h_bad = 0;
    if (cudaMemcpy(&h_bad, db.d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    if (h_bad != 0) return -11;
    if (out_host) {
      if (cudaMemcpy(out_host + static_cast<size_t>(blk_off) * static_cast<size_t>(bb),
                     db.d_out, cur_out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -8;
      }
    }
  }

  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_err) *out_err = stats[0];
  if (out_sig) *out_sig = stats[1];
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

template <typename KernelFn>
int encode_common_blocks(int gpu_id, int type, const void* src_host, size_t in_block_bytes, int64_t n_blocks,
                         uint8_t* out_host, double* out_sqnr_db, KernelFn launch_rot) {
  return encode_common_blocks_ex(
      gpu_id, type, src_host, in_block_bytes, n_blocks, out_host, /*allow_null_out=*/false,
      out_sqnr_db, nullptr, nullptr, launch_rot);
}

template <int SRC_KIND>
int encode_common_blocks_imatrix(
    int gpu_id, int type, const void* src_host, size_t in_block_bytes,
    int64_t n_blocks, int k_cols, int64_t rows_per_group, int n_groups,
    const float* imatrix_host, uint8_t* out_host,
    double* out_weighted_err, double* out_weighted_sig) {
  const int bb = block_bytes(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || in_block_bytes == 0 || n_blocks <= 0 || !src_host ||
      !imatrix_host || k_cols <= 0 || (k_cols % 128) != 0 || n_groups <= 0 || rows_per_group <= 0) {
    return -1;
  }
  const int nb_row = k_cols / 128;
  if ((n_blocks % nb_row) != 0) return -1;
  const int64_t total_rows = n_blocks / nb_row;
  if (n_groups == 1) {
    if (rows_per_group != total_rows) return -1;
  } else {
    if ((total_rows % n_groups) != 0 || (total_rows / n_groups) != rows_per_group) return -1;
  }
  const size_t max_bytes_stride = std::max<size_t>(in_block_bytes, static_cast<size_t>(bb));
  if (static_cast<uint64_t>(n_blocks) > (static_cast<uint64_t>(SIZE_MAX) / max_bytes_stride)) return -1;

  std::vector<float> h_norm;
  double global_h_scale = 1.0;
  if (!sanitize_imatrix_host(imatrix_host, n_groups, k_cols, h_norm, global_h_scale)) return -10;

  constexpr int64_t kMaxChunkBlocks = 131072;
  const int64_t cap_blocks = std::min<int64_t>(n_blocks, kMaxChunkBlocks);

  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;

  const size_t cap_in_bytes = static_cast<size_t>(cap_blocks) * in_block_bytes;
  const size_t cap_out_bytes = out_host ? (static_cast<size_t>(cap_blocks) * static_cast<size_t>(bb)) : 0ull;
  if (!db.ensure(cap_in_bytes, 0ull, cap_out_bytes, h_norm.size())) return -3;

  if (cudaMemcpy(db.d_imat, h_norm.data(), h_norm.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess ||
      cudaMemset(db.d_bad, 0, sizeof(int)) != cudaSuccess) {
    return -4;
  }

  const uint8_t* src_bytes = static_cast<const uint8_t*>(src_host);
  uint8_t* d_out_ptr = out_host ? db.d_out : nullptr;
  for (int64_t blk_off = 0; blk_off < n_blocks; blk_off += kMaxChunkBlocks) {
    const int64_t cur_blocks = std::min<int64_t>(kMaxChunkBlocks, n_blocks - blk_off);
    const size_t cur_in_bytes = static_cast<size_t>(cur_blocks) * in_block_bytes;
    const size_t cur_out_bytes = static_cast<size_t>(cur_blocks) * static_cast<size_t>(bb);

    if (cudaMemcpy(db.d_in, src_bytes + static_cast<size_t>(blk_off) * in_block_bytes,
                   cur_in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      return -4;
    }
    if (launch_encode_imatrix_kind<SRC_KIND>(
            type, db.d_in, db.d_imat, d_out_ptr, db.d_stats, db.d_bad,
            blk_off, cur_blocks, nb_row, rows_per_group, n_groups, 1e-2f, global_h_scale) != 0) {
      return -7;
    }
    int h_bad = 0;
    if (cudaMemcpy(&h_bad, db.d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    if (h_bad != 0) return -11;
    if (out_host) {
      if (cudaMemcpy(out_host + static_cast<size_t>(blk_off) * static_cast<size_t>(bb),
                     db.d_out, cur_out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -8;
      }
    }
  }

  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_weighted_err) *out_weighted_err = stats[0];
  if (out_weighted_sig) *out_weighted_sig = stats[1];
  return 0;
}

}  // namespace

#if defined(_WIN32) && !defined(VTQ_ENC_MAIN)
#define VTQ_ENC_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define VTQ_ENC_API __attribute__((visibility("default")))
#else
#define VTQ_ENC_API
#endif

extern "C" {

VTQ_ENC_API int vtq128_encode_q8_0(int gpu_id, int type, const uint8_t* q8_host, int64_t n_blocks,
                                   uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, q8_host, 4ull * 34ull, n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_q8_0_to_rot2x64<<<rgrid, 256>>>(d_in, d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f32(int gpu_id, int type, const float* f32_host, int64_t n_blocks,
                                  uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, f32_host, 128ull * sizeof(float), n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_f32_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const float*>(d_in), d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_bf16(int gpu_id, int type, const uint16_t* bf16_host, int64_t n_blocks,
                                   uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, bf16_host, 128ull * sizeof(uint16_t), n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_bf16_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(d_in), d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f16(int gpu_id, int type, const uint16_t* f16_host, int64_t n_blocks,
                                  uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, f16_host, 128ull * sizeof(uint16_t), n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_f16_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(d_in), d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f32_ldlq(int gpu_id, int type, const float* f32_host, int m_rows, int k_cols,
                                       const float* hessian_host, float damping,
                                       uint8_t* out_host, double* out_sqnr_db) {
  try {
    const int bb = block_bytes(type);
    if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || m_rows <= 0 || k_cols <= 0 || (k_cols % 128) != 0 ||
        !f32_host || !hessian_host || !out_host) {
      return -1;
    }

    std::vector<float> f_low, d_diag;
    if (!compute_rotated_ldlq_factors_host(hessian_host, k_cols, damping, f_low, d_diag)) return -10;

    DevBuf& db = g_devs[gpu_id];
    std::lock_guard<std::mutex> lk(db.mu);
    if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;

    const int64_t n_blocks = static_cast<int64_t>(m_rows) * (k_cols / 128);
    const size_t n_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(k_cols);
    const size_t in_bytes = n_elems * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
    if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;

    float* d_w_perm = nullptr;
    float* d_err = nullptr;
    float* d_f_low = nullptr;
    float* d_d_diag = nullptr;
    auto cleanup = [&]() {
      if (d_w_perm) cudaFree(d_w_perm);
      if (d_err) cudaFree(d_err);
      if (d_f_low) cudaFree(d_f_low);
      if (d_d_diag) cudaFree(d_d_diag);
    };

    if (cudaMalloc(&d_w_perm, in_bytes) != cudaSuccess ||
        cudaMalloc(&d_err, in_bytes) != cudaSuccess ||
        cudaMalloc(&d_f_low, f_low.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_d_diag, d_diag.size() * sizeof(float)) != cudaSuccess) {
      cleanup();
      return -3;
    }

    int rc = 0;
    if (cudaMemcpy(db.d_in, f32_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_f_low, f_low.data(), f_low.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_d_diag, d_diag.data(), d_diag.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess ||
        cudaMemset(db.d_bad, 0, sizeof(int)) != cudaSuccess) {
      cleanup();
      return -4;
    }

    const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
    k_f32_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const float*>(db.d_in), db.d_rot, n_blocks);
    const unsigned pgrid = static_cast<unsigned>((n_elems + 255) / 256);
    k_rot_to_causal_perm<<<pgrid, 256>>>(db.d_rot, d_w_perm, m_rows, k_cols);
    if (cudaGetLastError() != cudaSuccess) {
      cleanup();
      return -6;
    }
    if (launch_encode_ldlq(type, d_w_perm, d_f_low, d_d_diag, d_err, db.d_out, db.d_stats, db.d_bad, m_rows, k_cols) != 0) {
      cleanup();
      return -7;
    }
    int h_bad = 0;
    if (cudaMemcpy(&h_bad, db.d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -9;
    if (rc == 0 && h_bad != 0) rc = -11;
    if (rc == 0 && cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) rc = -8;
    double stats[2] = {0.0, 0.0};
    if (rc == 0 && cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -9;
    cleanup();
    if (rc != 0) return rc;
    if (out_sqnr_db) {
      *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
    }
    return 0;
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

// ============================================================================================================
// VTQ 1.1 C ABI: Activation-Importance (--imatrix) GPU Encoders & Fast Knapsack Distortion Evaluators
//   Note: passing `out_host == nullptr` evaluates exact reconstruction distortion without copying encoded blocks.
// ============================================================================================================

VTQ_ENC_API int vtq128_encode_f32_imatrix(
    int gpu_id, int type, const float* f32_host,
    int64_t n_blocks, int k_cols, int64_t rows_per_group, int n_groups,
    const float* imatrix_host, uint8_t* out_host,
    double* out_weighted_err, double* out_weighted_sig) {
  try {
    return encode_common_blocks_imatrix<kSrcF32>(
        gpu_id, type, f32_host, 128ull * sizeof(float),
        n_blocks, k_cols, rows_per_group, n_groups, imatrix_host, out_host, out_weighted_err, out_weighted_sig);
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_bf16_imatrix(
    int gpu_id, int type, const uint16_t* bf16_host,
    int64_t n_blocks, int k_cols, int64_t rows_per_group, int n_groups,
    const float* imatrix_host, uint8_t* out_host,
    double* out_weighted_err, double* out_weighted_sig) {
  try {
    return encode_common_blocks_imatrix<kSrcBF16>(
        gpu_id, type, bf16_host, 128ull * sizeof(uint16_t),
        n_blocks, k_cols, rows_per_group, n_groups, imatrix_host, out_host, out_weighted_err, out_weighted_sig);
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f16_imatrix(
    int gpu_id, int type, const uint16_t* f16_host,
    int64_t n_blocks, int k_cols, int64_t rows_per_group, int n_groups,
    const float* imatrix_host, uint8_t* out_host,
    double* out_weighted_err, double* out_weighted_sig) {
  try {
    return encode_common_blocks_imatrix<kSrcF16>(
        gpu_id, type, f16_host, 128ull * sizeof(uint16_t),
        n_blocks, k_cols, rows_per_group, n_groups, imatrix_host, out_host, out_weighted_err, out_weighted_sig);
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_q8_0_imatrix(
    int gpu_id, int type, const uint8_t* q8_host,
    int64_t n_blocks, int k_cols, int64_t rows_per_group, int n_groups,
    const float* imatrix_host, uint8_t* out_host,
    double* out_weighted_err, double* out_weighted_sig) {
  try {
    return encode_common_blocks_imatrix<kSrcQ8_0>(
        gpu_id, type, q8_host, 4ull * 34ull,
        n_blocks, k_cols, rows_per_group, n_groups, imatrix_host, out_host, out_weighted_err, out_weighted_sig);
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_eval_f32(
    int gpu_id, int type, const float* f32_host, int64_t n_blocks, double* out_err, double* out_sig) {
  try {
    return encode_common_blocks_ex(
        gpu_id, type, f32_host, 128ull * sizeof(float), n_blocks, nullptr, /*allow_null_out=*/true,
        nullptr, out_err, out_sig,
        [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
          k_f32_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const float*>(d_in), d_rot, cur_blocks);
        });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_eval_bf16(
    int gpu_id, int type, const uint16_t* bf16_host, int64_t n_blocks, double* out_err, double* out_sig) {
  try {
    return encode_common_blocks_ex(
        gpu_id, type, bf16_host, 128ull * sizeof(uint16_t), n_blocks, nullptr, /*allow_null_out=*/true,
        nullptr, out_err, out_sig,
        [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
          k_bf16_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(d_in), d_rot, cur_blocks);
        });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_eval_f16(
    int gpu_id, int type, const uint16_t* f16_host, int64_t n_blocks, double* out_err, double* out_sig) {
  try {
    return encode_common_blocks_ex(
        gpu_id, type, f16_host, 128ull * sizeof(uint16_t), n_blocks, nullptr, /*allow_null_out=*/true,
        nullptr, out_err, out_sig,
        [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
          k_f16_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(d_in), d_rot, cur_blocks);
        });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_eval_q8_0(
    int gpu_id, int type, const uint8_t* q8_host, int64_t n_blocks, double* out_err, double* out_sig) {
  try {
    return encode_common_blocks_ex(
        gpu_id, type, q8_host, 4ull * 34ull, n_blocks, nullptr, /*allow_null_out=*/true,
        nullptr, out_err, out_sig,
        [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
          k_q8_0_to_rot2x64<<<rgrid, 256>>>(d_in, d_rot, cur_blocks);
        });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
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
  const double min_db[6] = {10.0, 12.6, 15.9, 18.6, 22.0, 28.0};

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

    std::printf("%-9s (id=%d, %2d B/128, %.3f bpw): GPU SQNR=%6.3f dB | Host Unrot SQNR=%6.3f dB | %5.1f ms (%7.1f Mwt/s)\n",
                names[i], types[i], bb, bb * 8.0 / 128.0, sqnr, host_db, ms, mwt_s);
    if (sqnr < min_db[i] || std::fabs(sqnr - host_db) > 0.25) {
      std::fprintf(stderr, "FAIL SQNR check on %s\n", names[i]);
      return 1;
    }

    // Tail-warp (n_blocks = 19, 19 % 8 != 0) + mixed zero/non-zero block check under Volta ITS:
    std::vector<float> w_tail(19 * 128);
    std::memcpy(w_tail.data(), w.data(), 19 * 128 * sizeof(float));
    std::memset(w_tail.data() + 17 * 128, 0, 128 * sizeof(float));  // zero block inside tail warp (blocks 16..18)
    std::vector<uint8_t> out_tail(19 * bb, 0xA5u);
    double sqnr_tail = 0.0;
    if (vtq128_encode_f32(gpu, types[i], w_tail.data(), 19, out_tail.data(), &sqnr_tail) != 0) {
      std::fprintf(stderr, "FAIL tail-warp encode on %s\n", names[i]);
      return 1;
    }
    for (int b_chk : {16, 17, 18}) {
      if (b_chk != 17 && std::memcmp(out_tail.data() + b_chk * bb, out.data() + b_chk * bb, bb) != 0) {
        std::fprintf(stderr, "FAIL tail-warp parity on %s block=%d\n", names[i], b_chk);
        return 1;
      }
      if (b_chk == 17) {
        for (int bi = 0; bi < bb; ++bi) {
          if (out_tail[17 * bb + bi] != 0u) {
            std::fprintf(stderr, "FAIL zero-block encode in tail warp on %s\n", names[i]);
            return 1;
          }
        }
      }
    }
  }

  // Verify direct BF16 & FP16 encoders:
  std::vector<uint16_t> w_bf16(1024 * 128), w_f16(1024 * 128);
  for (size_t idx = 0; idx < w_bf16.size(); ++idx) {
    uint32_t fb;
    std::memcpy(&fb, &w[idx], 4);
    w_bf16[idx] = static_cast<uint16_t>((fb + 0x7FFFu + ((fb >> 16) & 1u)) >> 16);
    const __half hf = __float2half_rn(w[idx]);
    std::memcpy(&w_f16[idx], &hf, 2);
  }
  std::vector<uint8_t> out_bf16(1024 * 82), out_f16(1024 * 82);
  double db_bf16 = 0.0, db_f16 = 0.0;
  if (vtq128_encode_bf16(gpu, kVTQ_T5, w_bf16.data(), 1024, out_bf16.data(), &db_bf16) != 0 || db_bf16 < 28.0) {
    std::fprintf(stderr, "FAIL BF16 encoder check (db=%.3f)\n", db_bf16);
    return 1;
  }
  if (vtq128_encode_f16(gpu, kVTQ_T5, w_f16.data(), 1024, out_f16.data(), &db_f16) != 0 || db_f16 < 28.0) {
    std::fprintf(stderr, "FAIL FP16 encoder check (db=%.3f)\n", db_f16);
    return 1;
  }
  std::printf("Direct BF16/FP16 VTQ_T5 SQNR: BF16=%.3f dB, FP16=%.3f dB [PASS]\n", db_bf16, db_f16);

  // Direct Q8_0 encoder byte-exact parity against unpacked FP32 across all 6 tiers:
  {
    constexpr int kQ8Blocks128 = 256;
    std::vector<uint8_t> w_q8(kQ8Blocks128 * 4 * 34);
    std::vector<float> w_q8_f32(kQ8Blocks128 * 128);
    for (int sub = 0; sub < kQ8Blocks128 * 4; ++sub) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w[sub * 32 + j]));
      const __half hd = __float2half_rn(amax > 0.0f ? (amax / 127.0f) : 0.0f);
      const float fd = __half2float(hd);
      uint8_t* dst_q8 = w_q8.data() + sub * 34;
      std::memcpy(dst_q8, &hd, 2);
      for (int j = 0; j < 32; ++j) {
        const int qv = (fd > 0.0f)
                           ? std::max(-127, std::min(127, static_cast<int>(std::nearbyint(w[sub * 32 + j] / fd))))
                           : 0;
        const int8_t qi = static_cast<int8_t>(qv);
        std::memcpy(dst_q8 + 2 + j, &qi, 1);
        w_q8_f32[sub * 32 + j] = fd * static_cast<float>(qi);
      }
    }
    const int tier_ids[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
    const size_t tier_bb[6] = {34, 42, 50, 58, 66, 82};
    for (int ti = 0; ti < 6; ++ti) {
      std::vector<uint8_t> o_q8(kQ8Blocks128 * tier_bb[ti]), o_f32(kQ8Blocks128 * tier_bb[ti]);
      double sq_q8 = 0.0, sq_f32 = 0.0;
      if (vtq128_encode_q8_0(gpu, tier_ids[ti], w_q8.data(), kQ8Blocks128, o_q8.data(), &sq_q8) != 0 ||
          vtq128_encode_f32(gpu, tier_ids[ti], w_q8_f32.data(), kQ8Blocks128, o_f32.data(), &sq_f32) != 0 ||
          o_q8 != o_f32) {
        std::fprintf(stderr, "FAIL Q8_0 vs FP32 parity check on tier %d\n", tier_ids[ti]);
        return 1;
      }
    }
    std::printf("Direct Q8_0 6-tier byte-exact parity against FP32 [PASS]\n");
  }

  // Verify GPU LDLQ Hessian feedback gain on correlated activations [64 x 256] + NaN rejection:
  constexpr int kM = 64, kK = 256, kSamples = 512;
  std::vector<float> x_cal(kSamples * kK);
  for (int s = 0; s < kSamples; ++s) {
    float prev = 0.0f;
    for (int c = 0; c < kK; ++c) {
      const float z = nd(rng) * 33.0f;
      prev = (c == 0) ? z : (0.82f * prev + std::sqrt(1.0f - 0.82f * 0.82f) * z);
      const float gain = std::exp(-1.2f + 3.0f * static_cast<float>(c) / (kK - 1));
      x_cal[s * kK + c] = prev * gain;
    }
  }
  std::vector<float> hess(kK * kK, 0.0f);
  for (int s = 0; s < kSamples; ++s) {
    const float* xs = x_cal.data() + s * kK;
    for (int i = 0; i < kK; ++i) {
      for (int j = 0; j < kK; ++j) hess[i * kK + j] += xs[i] * xs[j] / kSamples;
    }
  }
  std::vector<uint8_t> out_plain(kM * 2 * 34), out_ldlq(kM * 2 * 34);
  double db_p = 0.0, db_l = 0.0;
  if (vtq128_encode_f32(gpu, kVTQ_T2, w.data(), kM * 2, out_plain.data(), &db_p) != 0) return 1;
  if (vtq128_encode_f32_ldlq(gpu, kVTQ_T2, w.data(), kM, kK, hess.data(), 1e-2f, out_ldlq.data(), &db_l) != 0) return 1;

  auto eval_wx_sqnr = [&](const std::vector<uint8_t>& blob) {
    std::vector<float> w_dec(kM * kK);
    for (int b = 0; b < kM * 2; ++b) dequant_block_vtq_t2(blob.data() + b * 34, w_dec.data() + b * 128);
    double sig = 0.0, err = 0.0;
    for (int r = 0; r < kM; ++r) {
      for (int s = 0; s < kSamples; ++s) {
        double yr = 0.0, yq = 0.0;
        for (int c = 0; c < kK; ++c) {
          yr += static_cast<double>(w[r * kK + c]) * x_cal[s * kK + c];
          yq += static_cast<double>(w_dec[r * kK + c]) * x_cal[s * kK + c];
        }
        sig += yr * yr;
        err += (yr - yq) * (yr - yq);
      }
    }
    return 10.0 * std::log10(sig / err);
  };
  const double wx_plain = eval_wx_sqnr(out_plain);
  const double wx_ldlq = eval_wx_sqnr(out_ldlq);
  if (wx_ldlq - wx_plain < 1.5) {
    std::fprintf(stderr, "FAIL GPU LDLQ gain check (plain=%.2f, ldlq=%.2f)\n", wx_plain, wx_ldlq);
    return 1;
  }
  std::printf("GPU LDLQ Check (VTQ_T2 2.125 bpw): Plain WX=%.2f dB -> LDLQ WX=%.2f dB (+%.2f dB) [PASS]\n",
              wx_plain, wx_ldlq, wx_ldlq - wx_plain);

  // Non-finite input & Hessian rejection check:
  std::vector<float> w_nan(128, 0.0f);
  w_nan[7] = std::numeric_limits<float>::quiet_NaN();
  std::vector<uint8_t> out_nan(68);
  if (vtq128_encode_f32(gpu, kVTQ_T2, w_nan.data(), 1, out_nan.data(), nullptr) == 0) {
    std::fprintf(stderr, "FAIL expected non-zero error on NaN input\n");
    return 1;
  }
  std::vector<float> hess_nan = hess;
  hess_nan[0] = std::numeric_limits<float>::quiet_NaN();
  if (vtq128_encode_f32_ldlq(gpu, kVTQ_T2, w.data(), 1, kK, hess_nan.data(), 1e-2f, out_nan.data(), nullptr) == 0) {
    std::fprintf(stderr, "FAIL expected non-zero error on NaN Hessian\n");
    return 1;
  }

  // Multi-chunk streaming boundary check (> 131,072 blocks with non-multiple-of-8 tail):
  {
    const int64_t n_big = 131072 + 19;
    std::vector<uint16_t> bf_big(static_cast<size_t>(n_big) * 128ull, 0x3F80u);
    for (size_t idx = 0; idx < 128ull * 19ull; ++idx) {
      bf_big[131072ull * 128ull + idx] = w_bf16[idx];
    }
    std::vector<uint8_t> out_big(static_cast<size_t>(n_big) * 82ull);
    std::vector<uint8_t> out_tail(19ull * 82ull);
    double sq_big = 0.0, sq_tail = 0.0;
    if (vtq128_encode_bf16(gpu, kVTQ_T5, bf_big.data(), n_big, out_big.data(), &sq_big) != 0 ||
        vtq128_encode_bf16(gpu, kVTQ_T5, w_bf16.data(), 19, out_tail.data(), &sq_tail) != 0 ||
        std::memcmp(out_big.data() + 131072ull * 82ull, out_tail.data(), out_tail.size()) != 0 ||
        !std::isfinite(sq_big)) {
      std::fprintf(stderr, "FAIL multi-chunk streaming parity check\n");
      return 1;
    }
  }

  // Verify VTQ 1.1 GPU --imatrix encoder across all 6 tiers (F32/BF16/FP16/Q8_0, 2D expert groups, multi-chunk nb=3):
  {
    constexpr int kRows = 64, kCols = 384, kNbRow = kCols / 128;  // non-power-of-two K=384 (nb_row=3)
    constexpr int64_t kBlkCnt = static_cast<int64_t>(kRows) * kNbRow;
    std::vector<float> h_heavy(kCols);
    std::normal_distribution<float> h_nd(0.0f, 1.35f);
    for (int c = 0; c < kCols; ++c) h_heavy[c] = std::exp(h_nd(rng));
    for (int oi = 0; oi < 12; ++oi) h_heavy[(oi * 31 + 7) % kCols] *= 150.0f;

    for (int ti = 0; ti < 6; ++ti) {
      const int tp = types[ti];
      const int bb = block_bytes(tp);
      std::vector<uint8_t> out_v10(static_cast<size_t>(kBlkCnt) * bb);
      std::vector<uint8_t> out_v11(static_cast<size_t>(kBlkCnt) * bb);
      double sq10 = 0.0, w_err11 = 0.0, w_sig11 = 0.0;
      if (vtq128_encode_f32(gpu, tp, w.data(), kBlkCnt, out_v10.data(), &sq10) != 0) return 1;
      if (vtq128_encode_f32_imatrix(gpu, tp, w.data(), kBlkCnt, kCols, kRows, 1,
                                    h_heavy.data(), out_v11.data(), &w_err11, &w_sig11) != 0) {
        std::fprintf(stderr, "FAIL vtq128_encode_f32_imatrix on %s\n", names[ti]);
        return 1;
      }

      // Decode both with standard VTQ 1.0 host decoder (`dequant_block_vtq_t*`) to verify 100% wire compatibility:
      auto eval_h_db = [&](const std::vector<uint8_t>& blob, double& err_out) {
        double sig = 0.0, err = 0.0;
        float dec[128];
        for (int r = 0; r < kRows; ++r) {
          for (int b = 0; b < kNbRow; ++b) {
            const uint8_t* bp = blob.data() + (r * kNbRow + b) * bb;
            switch (tp) {
              case kVTQ_T2:   dequant_block_vtq_t2(bp, dec); break;
              case kVTQ_T2P5: dequant_block_vtq_t2p5(bp, dec); break;
              case kVTQ_T3:   dequant_block_vtq_t3(bp, dec); break;
              case kVTQ_T3P5: dequant_block_vtq_t3p5(bp, dec); break;
              case kVTQ_T4:   dequant_block_vtq_t4(bp, dec); break;
              default:        dequant_block_vtq_t5(bp, dec); break;
            }
            for (int i = 0; i < 128; ++i) {
              const double hk = h_heavy[b * 128 + i];
              const double wr = w[(r * kNbRow + b) * 128 + i];
              const double df = wr - dec[i];
              sig += hk * wr * wr;
              err += hk * df * df;
            }
          }
        }
        err_out = err;
        return 10.0 * std::log10(sig / err);
      };

      double h_err10 = 0.0, h_err11_host = 0.0;
      const double h_db10 = eval_h_db(out_v10, h_err10);
      const double h_db11 = eval_h_db(out_v11, h_err11_host);
      const double gpu_reported_db = 10.0 * std::log10(w_sig11 / w_err11);

      // Verify null out_host fast distortion evaluation matches encoded distortion:
      double eval_only_err = 0.0, eval_only_sig = 0.0;
      if (vtq128_encode_f32_imatrix(gpu, tp, w.data(), kBlkCnt, kCols, kRows, 1,
                                    h_heavy.data(), nullptr, &eval_only_err, &eval_only_sig) != 0 ||
          std::fabs(eval_only_err - w_err11) > 1e-4 * w_err11) {
        std::fprintf(stderr, "FAIL null-output distortion eval parity on %s\n", names[ti]);
        return 1;
      }

      std::printf("GPU VTQ 1.1 --imatrix %-8s: h-SQNR %.2f dB -> %.2f dB (+%.2f dB, GPU stat=%.2f dB) [PASS]\n",
                  names[ti], h_db10, h_db11, h_db11 - h_db10, gpu_reported_db);
      if (h_db11 - h_db10 < 4.0 || std::fabs(h_db11 - gpu_reported_db) > 0.15) {
        std::fprintf(stderr, "FAIL GPU imatrix gain/stat check on %s\n", names[ti]);
        return 1;
      }
    }

    // Multi-chunk (> 131,072 blocks) + non-power-of-two K=384 (nb_row=3, 131072 % 3 != 0!) column alignment check:
    const int64_t n_rows_big = 43698;  // 43698 * 3 = 131094 blocks (> 131072!)
    const int64_t n_blks_big = n_rows_big * kNbRow;
    std::vector<uint16_t> bf_imat_big(static_cast<size_t>(n_blks_big) * 128ull, 0x3D00u);
    const int64_t tail_rows = 7;
    const int64_t tail_start_blk = (n_rows_big - tail_rows) * kNbRow;  // starts at block 131073 (inside chunk 2!)
    for (size_t idx = 0; idx < static_cast<size_t>(tail_rows * kNbRow) * 128ull; ++idx) {
      bf_imat_big[static_cast<size_t>(tail_start_blk) * 128ull + idx] = w_bf16[idx];
    }
    std::vector<uint8_t> out_im_big(static_cast<size_t>(n_blks_big) * 42ull);
    std::vector<uint8_t> out_im_tail(static_cast<size_t>(tail_rows * kNbRow) * 42ull);
    if (vtq128_encode_bf16_imatrix(gpu, kVTQ_T2P5, bf_imat_big.data(), n_blks_big, kCols, n_rows_big, 1,
                                   h_heavy.data(), out_im_big.data(), nullptr, nullptr) != 0 ||
        vtq128_encode_bf16_imatrix(gpu, kVTQ_T2P5, w_bf16.data(), tail_rows * kNbRow, kCols, tail_rows, 1,
                                   h_heavy.data(), out_im_tail.data(), nullptr, nullptr) != 0 ||
        std::memcmp(out_im_big.data() + static_cast<size_t>(tail_start_blk) * 42ull,
                    out_im_tail.data(), out_im_tail.size()) != 0) {
      std::fprintf(stderr, "FAIL multi-chunk imatrix nb_row=3 column-alignment parity check\n");
      return 1;
    }

    // Negative / NaN imatrix rejection check:
    std::vector<float> h_bad = h_heavy;
    h_bad[3] = -0.1f;
    std::vector<uint8_t> tmp_o(3 * 34);
    if (vtq128_encode_f32_imatrix(gpu, kVTQ_T2, w.data(), 3, kCols, 1, 1, h_bad.data(), tmp_o.data(), nullptr, nullptr) == 0) {
      std::fprintf(stderr, "FAIL expected error on negative imatrix\n");
      return 1;
    }
    h_bad[3] = std::numeric_limits<float>::quiet_NaN();
    if (vtq128_encode_f32_imatrix(gpu, kVTQ_T2, w.data(), 3, kCols, 1, 1, h_bad.data(), tmp_o.data(), nullptr, nullptr) == 0) {
      std::fprintf(stderr, "FAIL expected error on NaN imatrix\n");
      return 1;
    }
  }

  std::printf("PASS: all 6 VTQ-128 CUDA encoders (F32/BF16/F16/Q8_0/LDLQ/VTQ-1.1-Imatrix), host dequant & Quadpair swizzle checks passed.\n");
  return 0;
}
#endif
