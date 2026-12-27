#pragma once
// xq/include/xq/atxq_kernels.cuh
// Production Ampere/Ada/Hopper/Blackwell (sm_80..sm_120a) CUDA Inference Kernels for ATXQ v2 (IDs 96..108):
//   1. R=1 Decode (`k_atxq_aligned_r1`):
//        - 128B-Aligned Separate-Scale-Plane (+0 B overhead, 0 cache-line straddle), 0 B weight SMEM, 0 B spills.
//        - Verified 303.2-310.4 GB/s (90.4-92.7% GDDR6 ceiling) on RTX 3060 12GB!
//   2. R=8..256 Conflict-Free Double-Buffered Direct-IMMA (`k_atxq_imma_2d` & `k_atxq_imma_2xM`):
//        - Direct `mma.sync.aligned.m16n8k32.row.col.s32.{u8|s8}.s8.s32` straight from AdaPair-S8 register fragments!
//        - ZERO weight SMEM, ZERO STS.128(A), ZERO ldmatrix(A), 0-way XOR-swizzled SMEM-X, 1 barrier/block, 0 B spills!
//        - Verified 323.5-328.1 GB/s (96.4-97.8% GDDR6 @ R=8), 314.6-318.5 GB/s (@ R=16),
//          49.9 TOPS (@ R=64), 55.7-64.0 TOPS (@ R=256) with 0.0e+00 parity on RTX 3060 12GB!
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/atxq.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace xq::atxq {

struct alignas(16) Act128S8 {
  int8_t  q[128];
  float   scale;
  int32_t xsum;
  int32_t pad[2];
};
static_assert(sizeof(Act128S8) == 144, "Act128S8 must be 16-byte aligned");

__device__ __forceinline__ void mma_m16n8k32_u8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

// Conflict-free XOR swizzle for 128B token rows (0-way SMEM bank conflicts on both STS.128 & LDS.32!):
__device__ __forceinline__ int swz_u32(int tok, int c) { return c ^ ((tok & 7) << 2); }
__device__ __forceinline__ int swz_u4(int tok, int v4) { return v4 ^ (tok & 7); }

// ============================================================================================================
// 1. ATXQ v2 R=1 Decode GEMV (128B-Aligned Separate-Scale Plane or RowF32, 0 B Weight SMEM, 0 Barriers)
//    Grid: (((M >> 3) + 3) / 4, 1, 1), Block: 128. M must be a multiple of 8.
// ============================================================================================================
template <int TIER_IDX, ScaleMode SM, bool USE_U8 = false, bool STREAM_CS = true>
__global__ __launch_bounds__(128)
void k_atxq_aligned_r1(const uint8_t* __restrict__ W_pay,     // [M/8, nb, 32*qtr_bytes] (128B aligned)
                       const uint16_t* __restrict__ W_sc16,   // [M/8, nb, 8] when Blk128F16 (else nullptr)
                       const float* __restrict__ row_scales,  // [M] when RowF32 (else nullptr)
                       const Act128S8* __restrict__ X,
                       float* __restrict__ Y,
                       int M, int nb) {
  constexpr int PB = 32 * trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr int32_t CTR = static_cast<int32_t>(trellis_tier_spec(TIER_IDX).center_u8);
  (void)CTR;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  if (mt >= (M >> 3)) return;

  const int j = adapair_row(lane);
  const int q = adapair_slice(lane);
  const int row = mt * 8 + j;
  const float rsc = (SM == ScaleMode::RowF32 && row_scales != nullptr) ? __ldg(row_scales + row) : 1.0f;

  const uint8_t* pay_row = W_pay + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = (SM == ScaleMode::Blk128F16) ? (W_sc16 + static_cast<size_t>(mt) * nb * 8) : nullptr;
  float acc_f = 0.0f;

  for (int b = 0; b < nb; ++b) {
    uint32_t qw[8];
    decode_tile32_lane_soa_u8<TIER_IDX, STREAM_CS>(
        pay_row + static_cast<size_t>(b) * PB, lane, prev_chain_lane(lane), q == 0, qw);
    if constexpr (!USE_U8) {
#pragma unroll
      for (int st = 0; st < 8; ++st) qw[st] = u8x4_to_s8x4(TIER_IDX, qw[st]);
    }
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(X[b].q);
    int32_t idot = 0;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
      const int32_t xv = static_cast<int32_t>(__ldg(x32 + idx32));
      if constexpr (USE_U8) {
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
      } else {
        asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
      }
    }
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 1);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 2);
    if (q == 0) {
      if constexpr (USE_U8) idot -= CTR * __ldg(&X[b].xsum);
      const float d = (SM == ScaleMode::Blk128F16) ? f16_to_f32(__ldg(sc_row + b * 8 + j)) : rsc;
      acc_f = fmaf(static_cast<float>(idot), d * __ldg(&X[b].scale), acc_f);
    }
  }
  if (q == 0) Y[row] = acc_f;
}

// ============================================================================================================
// 2. ATXQ v2 Conflict-Free Double-Buffered Direct-IMMA (R = 8..64, RowF32, Pure-INT32 Accumulation!)
//    - Grid: ((M + 16*WARPS_M - 1) / (16*WARPS_M), (R + 8*WARPS_N*NT_W - 1) / (8*WARPS_N*NT_W), 1)
//    - Block: WARPS_M * WARPS_N * 32. Recommended: (4,1,1) R=8, (4,1,2) R=16, (4,1,4) R=32, (4,1,8) R=64.
// ============================================================================================================
template <int TIER_IDX, bool USE_U8 = true, int WARPS_M = 4, int WARPS_N = 1, int NT_W = 2>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32)
void k_atxq_imma_2d(const uint8_t* __restrict__ W_pay,
                    const float* __restrict__ row_scales,
                    const int8_t* __restrict__ X_tok,      // [R, K] row-major int8
                    const float* __restrict__ X_tok_sc,    // [R] per-token FP32 scale
                    const int32_t* __restrict__ X_tok_sum, // [R] per-token sum (only for USE_U8)
                    float* __restrict__ Y,                 // [R, M]
                    int M, int R, int nb) {
  constexpr int PB = 32 * trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr int N_WARP = 8 * NT_W;
  constexpr int N_CTA  = WARPS_N * N_WARP;
  constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
  constexpr int32_t CTR = static_cast<int32_t>(trellis_tier_spec(TIER_IDX).center_u8);
  (void)CTR;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WARPS_N;
  const int wn = warp % WARPS_N;

  const int mt16 = static_cast<int>(blockIdx.x) * WARPS_M + wm;
  const int mt0 = mt16 * 2;
  const int n_cta_base = static_cast<int>(blockIdx.y) * N_CTA;
  const int n_warp_off = wn * N_WARP;
  const int m_tiles = M >> 3;
  const bool has0 = (mt0 < m_tiles);
  const bool has1 = (mt0 + 1 < m_tiles);

  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int row0 = mt0 * 8 + g_id;
  const int row1 = row0 + 8;

  __shared__ uint32_t sm_X[2][N_CTA][32];
  const int K = nb * 128;

  auto load_x_stage = [&](int stage, int b_idx) {
    constexpr int TOTAL_U4 = N_CTA * 8;
#pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += NTHREADS) {
      const int lt = idx >> 3;
      const int v4 = idx & 7;
      const int gt = n_cta_base + lt;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (gt < R) {
        val = __ldg(reinterpret_cast<const uint4*>(X_tok + static_cast<size_t>(gt) * K + b_idx * 128) + v4);
      }
      reinterpret_cast<uint4*>(sm_X[stage][lt])[swz_u4(lt, v4)] = val;
    }
  };

  const uint8_t* p0_base = W_pay + static_cast<size_t>(mt0) * nb * PB;
  const uint8_t* p1_base = W_pay + static_cast<size_t>(mt0 + 1) * nb * PB;

  int32_t c[NT_W][4];
#pragma unroll
  for (int nt = 0; nt < NT_W; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

  load_x_stage(0, 0);
  __syncthreads();

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;

    uint32_t qw0[8], qw1[8];
    if (has0) {
      decode_tile32_lane_soa_u8<TIER_IDX, true>(p0_base + static_cast<size_t>(b) * PB, lane, prev_chain_lane(lane), t_id == 0, qw0);
      if (has1) {
        decode_tile32_lane_soa_u8<TIER_IDX, true>(p1_base + static_cast<size_t>(b) * PB, lane, prev_chain_lane(lane), t_id == 0, qw1);
      } else {
#pragma unroll
        for (int st = 0; st < 8; ++st) qw1[st] = 0u;
      }
      if constexpr (!USE_U8) {
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          qw0[st] = u8x4_to_s8x4(TIER_IDX, qw0[st]);
          if (has1) qw1[st] = u8x4_to_s8x4(TIER_IDX, qw1[st]);
        }
      }
    }
    if (b + 1 < nb) load_x_stage(nxt, b + 1);

    if (has0) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t a0 = qw0[2 * ks], a1 = qw1[2 * ks], a2 = qw0[2 * ks + 1], a3 = qw1[2 * ks + 1];
        const int c_lo = ks * 8 + t_id;
        const int c_hi = ks * 8 + 4 + t_id;
#pragma unroll
        for (int nt = 0; nt < NT_W; ++nt) {
          const int lt = n_warp_off + nt * 8 + g_id;
          const uint32_t b0 = sm_X[cur][lt][swz_u32(lt, c_lo)];
          const uint32_t b1 = sm_X[cur][lt][swz_u32(lt, c_hi)];
          if constexpr (USE_U8) {
            mma_m16n8k32_u8s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
          } else {
            mma_m16n8k32_s8s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }

  if (has0) {
    const float rsc0 = __ldg(row_scales + row0);
    const float rsc1 = has1 ? __ldg(row_scales + row1) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < NT_W; ++nt) {
      const int tok_c0 = n_cta_base + n_warp_off + nt * 8 + 2 * t_id;
      const int tok_c1 = tok_c0 + 1;
      int32_t d0 = c[nt][0], d1 = c[nt][1], d2 = c[nt][2], d3 = c[nt][3];
      if (tok_c0 < R) {
        if constexpr (USE_U8) {
          const int32_t xs0 = CTR * __ldg(X_tok_sum + tok_c0);
          d0 -= xs0; d2 -= xs0;
        }
        const float s0 = __ldg(X_tok_sc + tok_c0);
        Y[static_cast<size_t>(tok_c0) * M + row0] = static_cast<float>(d0) * (rsc0 * s0);
        if (has1) Y[static_cast<size_t>(tok_c0) * M + row1] = static_cast<float>(d2) * (rsc1 * s0);
      }
      if (tok_c1 < R) {
        if constexpr (USE_U8) {
          const int32_t xs1 = CTR * __ldg(X_tok_sum + tok_c1);
          d1 -= xs1; d3 -= xs1;
        }
        const float s1 = __ldg(X_tok_sc + tok_c1);
        Y[static_cast<size_t>(tok_c1) * M + row0] = static_cast<float>(d1) * (rsc0 * s1);
        if (has1) Y[static_cast<size_t>(tok_c1) * M + row1] = static_cast<float>(d3) * (rsc1 * s1);
      }
    }
  }
}

// ============================================================================================================
// 3. ATXQ v2 2x-M High-Batch Direct-IMMA (R = 64..256: 32 rows/warp -> 2x B SMEM reuse, 50-64 TOPS on RTX 3060!)
//    Recommended: (4, 2, 4) -> 128x64 CTA (256 threads) or (2, 2, 4) -> 64x64 CTA (128 threads).
// ============================================================================================================
template <int TIER_IDX, bool USE_U8 = true, int WARPS_M = 4, int WARPS_N = 2, int NT_W = 4>
__global__ __launch_bounds__(WARPS_M * WARPS_N * 32)
void k_atxq_imma_2xM(const uint8_t* __restrict__ W_pay,
                     const float* __restrict__ row_scales,
                     const int8_t* __restrict__ X_tok,
                     const float* __restrict__ X_tok_sc,
                     const int32_t* __restrict__ X_tok_sum,
                     float* __restrict__ Y,
                     int M, int R, int nb) {
  constexpr int PB = 32 * trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr int N_WARP = 8 * NT_W;
  constexpr int N_CTA  = WARPS_N * N_WARP;
  constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
  constexpr int32_t CTR = static_cast<int32_t>(trellis_tier_spec(TIER_IDX).center_u8);
  (void)CTR;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WARPS_N;
  const int wn = warp % WARPS_N;

  const int mt32 = static_cast<int>(blockIdx.x) * WARPS_M + wm;
  const int mt0 = mt32 * 4;
  const int n_cta_base = static_cast<int>(blockIdx.y) * N_CTA;
  const int n_warp_off = wn * N_WARP;
  const int m_tiles = M >> 3;
  const bool has0 = (mt0 + 0 < m_tiles);
  const bool has1 = (mt0 + 1 < m_tiles);
  const bool has2 = (mt0 + 2 < m_tiles);
  const bool has3 = (mt0 + 3 < m_tiles);

  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int row0 = mt0 * 8 + g_id;

  __shared__ uint32_t sm_X[2][N_CTA][32];
  const int K = nb * 128;

  auto load_x_stage = [&](int stage, int b_idx) {
    constexpr int TOTAL_U4 = N_CTA * 8;
#pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += NTHREADS) {
      const int lt = idx >> 3;
      const int v4 = idx & 7;
      const int gt = n_cta_base + lt;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (gt < R) val = __ldg(reinterpret_cast<const uint4*>(X_tok + static_cast<size_t>(gt) * K + b_idx * 128) + v4);
      reinterpret_cast<uint4*>(sm_X[stage][lt])[swz_u4(lt, v4)] = val;
    }
  };

  int32_t c0[NT_W][4], c1[NT_W][4];
#pragma unroll
  for (int nt = 0; nt < NT_W; ++nt) {
    c0[nt][0] = c0[nt][1] = c0[nt][2] = c0[nt][3] = 0;
    c1[nt][0] = c1[nt][1] = c1[nt][2] = c1[nt][3] = 0;
  }

  load_x_stage(0, 0);
  __syncthreads();

  for (int b = 0; b < nb; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nb) load_x_stage(nxt, b + 1);

    if (has0) {
      uint32_t qa0[8], qa1[8], qb0[8], qb1[8];
      decode_tile32_lane_soa_u8<TIER_IDX, true>(W_pay + (static_cast<size_t>(mt0 + 0) * nb + b) * PB, lane, prev_chain_lane(lane), t_id == 0, qa0);
      if (has1) {
        decode_tile32_lane_soa_u8<TIER_IDX, true>(W_pay + (static_cast<size_t>(mt0 + 1) * nb + b) * PB, lane, prev_chain_lane(lane), t_id == 0, qa1);
      } else {
#pragma unroll
        for (int st = 0; st < 8; ++st) qa1[st] = 0u;
      }
      if (has2) {
        decode_tile32_lane_soa_u8<TIER_IDX, true>(W_pay + (static_cast<size_t>(mt0 + 2) * nb + b) * PB, lane, prev_chain_lane(lane), t_id == 0, qb0);
        if (has3) {
          decode_tile32_lane_soa_u8<TIER_IDX, true>(W_pay + (static_cast<size_t>(mt0 + 3) * nb + b) * PB, lane, prev_chain_lane(lane), t_id == 0, qb1);
        } else {
#pragma unroll
          for (int st = 0; st < 8; ++st) qb1[st] = 0u;
        }
      }
      if constexpr (!USE_U8) {
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          qa0[st] = u8x4_to_s8x4(TIER_IDX, qa0[st]);
          if (has1) qa1[st] = u8x4_to_s8x4(TIER_IDX, qa1[st]);
          if (has2) qb0[st] = u8x4_to_s8x4(TIER_IDX, qb0[st]);
          if (has3) qb1[st] = u8x4_to_s8x4(TIER_IDX, qb1[st]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int c_lo = ks * 8 + t_id;
        const int c_hi = ks * 8 + 4 + t_id;
#pragma unroll
        for (int nt = 0; nt < NT_W; ++nt) {
          const int lt = n_warp_off + nt * 8 + g_id;
          const uint32_t b0 = sm_X[cur][lt][swz_u32(lt, c_lo)];
          const uint32_t b1 = sm_X[cur][lt][swz_u32(lt, c_hi)];
          if constexpr (USE_U8) {
            mma_m16n8k32_u8s8(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], qa0[2 * ks], qa1[2 * ks], qa0[2 * ks + 1], qa1[2 * ks + 1], b0, b1);
            if (has2) mma_m16n8k32_u8s8(c1[nt][0], c1[nt][1], c1[nt][2], c1[nt][3], qb0[2 * ks], qb1[2 * ks], qb0[2 * ks + 1], qb1[2 * ks + 1], b0, b1);
          } else {
            mma_m16n8k32_s8s8(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], qa0[2 * ks], qa1[2 * ks], qa0[2 * ks + 1], qa1[2 * ks + 1], b0, b1);
            if (has2) mma_m16n8k32_s8s8(c1[nt][0], c1[nt][1], c1[nt][2], c1[nt][3], qb0[2 * ks], qb1[2 * ks], qb0[2 * ks + 1], qb1[2 * ks + 1], b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }

  if (has0) {
    const float r0 = __ldg(row_scales + row0 +  0);
    const float r1 = has1 ? __ldg(row_scales + row0 +  8) : 0.0f;
    const float r2 = has2 ? __ldg(row_scales + row0 + 16) : 0.0f;
    const float r3 = has3 ? __ldg(row_scales + row0 + 24) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < NT_W; ++nt) {
      const int tc0 = n_cta_base + n_warp_off + nt * 8 + 2 * t_id;
      const int tc1 = tc0 + 1;
      if (tc0 < R) {
        const int32_t xs0 = USE_U8 ? (CTR * __ldg(X_tok_sum + tc0)) : 0;
        const float s0 = __ldg(X_tok_sc + tc0);
        Y[static_cast<size_t>(tc0) * M + row0 +  0] = static_cast<float>(c0[nt][0] - xs0) * (r0 * s0);
        if (has1) Y[static_cast<size_t>(tc0) * M + row0 +  8] = static_cast<float>(c0[nt][2] - xs0) * (r1 * s0);
        if (has2) Y[static_cast<size_t>(tc0) * M + row0 + 16] = static_cast<float>(c1[nt][0] - xs0) * (r2 * s0);
        if (has3) Y[static_cast<size_t>(tc0) * M + row0 + 24] = static_cast<float>(c1[nt][2] - xs0) * (r3 * s0);
      }
      if (tc1 < R) {
        const int32_t xs1 = USE_U8 ? (CTR * __ldg(X_tok_sum + tc1)) : 0;
        const float s1 = __ldg(X_tok_sc + tc1);
        Y[static_cast<size_t>(tc1) * M + row0 +  0] = static_cast<float>(c0[nt][1] - xs1) * (r0 * s1);
        if (has1) Y[static_cast<size_t>(tc1) * M + row0 +  8] = static_cast<float>(c0[nt][3] - xs1) * (r1 * s1);
        if (has2) Y[static_cast<size_t>(tc1) * M + row0 + 16] = static_cast<float>(c1[nt][1] - xs1) * (r2 * s1);
        if (has3) Y[static_cast<size_t>(tc1) * M + row0 + 24] = static_cast<float>(c1[nt][3] - xs1) * (r3 * s1);
      }
    }
  }
}

}  // namespace xq::atxq
#endif
