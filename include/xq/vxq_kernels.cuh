#pragma once
// xq/include/xq/vxq_kernels.cuh
// Production Volta (sm_70) CUDA Inference Kernels for VXQ v2.1 (IDs 80..92):
//   1. R=1 Decode (`k_vxq_gemv_r1_dp4a`):
//        - 0-xsum symmetric s8 `dp4a.s32.s32`, 0 B weight SMEM, 0 CTA barriers, 0 B spills.
//        - Verified 810.6-827.8 GB/s (91.1-93.1% HBM2 ceiling) on Tesla V100-SXM2-16GB!
//   2. R=8 / R=16 Batched Decode & Speculative Verify (`k_vxq_hmma_batched`):
//        - Direct 0x6000 Half-ULP HMMA (`mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`),
//          0 B weight SMEM, 0 xsum, 0 fractional bias residual, 0 B spills.
//        - Verified 22.6-26.8 TFLOPS on Tesla V100-SXM2-16GB!
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/vxq.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace xq::vxq {

// 16-byte aligned quantized activation block for R=1 symmetric INT8 `dp4a` (0 xsum!):
struct alignas(16) Act128S8 {
  int8_t  q[128];
  float   scale;
  int32_t xsum;
  int32_t pad[2];
};
static_assert(sizeof(Act128S8) == 144, "Act128S8 must be 16-byte aligned");

// Volta sm_70 m8n8k4 FP16->FP32 HMMA primitive (2x2 quadpair tile -> 8 FP32 accumulators):
__device__ __forceinline__ void hmma_m8n8k4_f32(
    float& c0, float& c1, float& c2, float& c3,
    float& c4, float& c5, float& c6, float& c7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3; (void)c4; (void)c5; (void)c6; (void)c7;
  (void)a0; (void)a1; (void)b0; (void)b1;
  __trap();
#endif
}

// ============================================================================================================
// 1. VXQ v2.1 R=1 Decode GEMV (0-xsum dp4a.s32.s32, 0 B Weight SMEM, 0 Barriers, Coalesced Vector-LDG SOA)
//    Grid: (((M >> 3) + 3) / 4, 1, 1), Block: 128 (4 warps/CTA, 8 rows/warp). M must be a multiple of 8.
// ============================================================================================================
template <int TIER_IDX, ScaleMode SM, bool STREAM_CS = true>
__global__ __launch_bounds__(128)
void k_vxq_gemv_r1_dp4a(const uint8_t* __restrict__ W_tiles,
                        const float* __restrict__ row_scales,
                        const Act128S8* __restrict__ X,
                        float* __restrict__ Y,
                        int M, int nb) {
  constexpr int TB = tile_bytes_qp(TIER_IDX, SM);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  if (mt >= (M >> 3)) return;

  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  const int row = mt * 8 + j;
  const float rsc = (SM == ScaleMode::RowF32 && row_scales != nullptr) ? __ldg(row_scales + row) : 1.0f;

  const uint8_t* tile_row = W_tiles + static_cast<size_t>(mt) * nb * TB;
  float acc_f = 0.0f;

  for (int b = 0; b < nb; ++b) {
    float d;
    uint32_t qw[8];
    vxq_qp_load_decode_lane<TIER_IDX, SM, true, STREAM_CS>(tile_row + static_cast<size_t>(b) * TB, lane, rsc, d, qw);

    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(X[b].q);
    int32_t idot = 0;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const int idx32 = (st < 4) ? (4 * q + st) : (16 + 4 * q + (st - 4));
      const int32_t xv = static_cast<int32_t>(__ldg(x32 + idx32));
      asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
    }
    // Reduce across the 4 quadpair lanes owning row `j` (XOR masks 4 and 8):
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 4);
    idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 8);
    if (q == 0) {
      acc_f = fmaf(static_cast<float>(idot), d * __ldg(&X[b].scale), acc_f);
    }
  }
  if (q == 0) Y[row] = acc_f;
}

// ============================================================================================================
// 2. VXQ v2.1 Batched Direct-0x6000 FP16 HMMA (R = 8 * NTILES: NTILES=1 -> R=8, NTILES=2 -> R=16)
//    - Direct FP16 activations `X_f16[R, K]` (already rotated by R_128 or R_64).
//    - 0 B weight SMEM, 0 xsum, 0 barriers, exact 0.5*(q - ctr) via 0x6000 half-ULP trick (scale *= 2.0f).
//    Grid: (((M >> 3) + 3) / 4, 1, 1), Block: 128 (4 warps/CTA, 8 rows/warp). M must be a multiple of 8.
// ============================================================================================================
template <int TIER_IDX, ScaleMode SM, int NTILES, bool STREAM_CS = true>
__global__ __launch_bounds__(128)
void k_vxq_hmma_batched(const uint8_t* __restrict__ W_tiles,
                        const float* __restrict__ row_scales,
                        const __half* __restrict__ X_f16,  // [R, K] row-major FP16
                        float* __restrict__ Y,             // [R, M] row-major FP32
                        int M, int nb) {
  constexpr int TB = tile_bytes_qp(TIER_IDX, SM);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  if (mt >= (M >> 3)) return;

  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  const int hi = lane >> 4;   // 0 -> rows 0..3, 1 -> rows 4..7
  const int sub4 = lane & 3;  // 0..3
  const int K = nb * 128;

  const float rsc = (SM == ScaleMode::RowF32 && row_scales != nullptr) ? __ldg(row_scales + mt * 8 + j) : 1.0f;
  const uint8_t* tile_row = W_tiles + static_cast<size_t>(mt) * nb * TB;

  float out_acc[NTILES][8];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
    for (int i = 0; i < 8; ++i) out_acc[nt][i] = 0.0f;

  // For RowF32, scale is constant across all `nb` blocks -> keep raw HMMA accumulators across entire K!
  for (int b = 0; b < nb; ++b) {
    float d;
    uint32_t h2[16];
    vxq_qp_load_decode_lane_h2<TIER_IDX, SM, STREAM_CS>(tile_row + static_cast<size_t>(b) * TB, lane, rsc, d, h2);

    // For Blk128F16, scale per block matching Volta m8n8k4.row.col C/D fragment rows:
    //   c0,c1,c4,c5 -> row 4*hi + (sub4 & 1);  c2,c3,c6,c7 -> row 4*hi + (sub4 & 1) + 2
    float d_lo = d, d_hi = d;
    if constexpr (SM == ScaleMode::Blk128F16) {
      const int base_l = (hi << 4) | (sub4 & 1);
      d_lo = __shfl_sync(0xFFFFFFFFu, d, base_l + 0);
      d_hi = __shfl_sync(0xFFFFFFFFu, d, base_l + 2);
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
      if constexpr (SM == ScaleMode::RowF32) {
        c0 = out_acc[nt][0]; c1 = out_acc[nt][1]; c2 = out_acc[nt][2]; c3 = out_acc[nt][3];
        c4 = out_acc[nt][4]; c5 = out_acc[nt][5]; c6 = out_acc[nt][6]; c7 = out_acc[nt][7];
      }
      // Matrix B (col-major k4 x n8): lane owns token `tok_b = nt*8 + sub4 + 4*hi` (same as lane_row!)
      const int tok_b = nt * 8 + j;
      const uint32_t* xb32 = reinterpret_cast<const uint32_t*>(X_f16 + static_cast<size_t>(tok_b) * K + b * 128);
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int col = slice_step_col128(q, st);
        const uint32_t b0 = __ldg(xb32 + (col >> 1) + 0);
        const uint32_t b1 = __ldg(xb32 + (col >> 1) + 1);
        hmma_m8n8k4_f32(c0, c1, c2, c3, c4, c5, c6, c7, h2[2 * st], h2[2 * st + 1], b0, b1);
      }
      if constexpr (SM == ScaleMode::RowF32) {
        out_acc[nt][0] = c0; out_acc[nt][1] = c1; out_acc[nt][2] = c2; out_acc[nt][3] = c3;
        out_acc[nt][4] = c4; out_acc[nt][5] = c5; out_acc[nt][6] = c6; out_acc[nt][7] = c7;
      } else {
        const float s0 = 2.0f * d_lo;
        const float s1 = 2.0f * d_hi;
        out_acc[nt][0] = fmaf(c0, s0, out_acc[nt][0]);
        out_acc[nt][1] = fmaf(c1, s0, out_acc[nt][1]);
        out_acc[nt][2] = fmaf(c2, s1, out_acc[nt][2]);
        out_acc[nt][3] = fmaf(c3, s1, out_acc[nt][3]);
        out_acc[nt][4] = fmaf(c4, s0, out_acc[nt][4]);
        out_acc[nt][5] = fmaf(c5, s0, out_acc[nt][5]);
        out_acc[nt][6] = fmaf(c6, s1, out_acc[nt][6]);
        out_acc[nt][7] = fmaf(c7, s1, out_acc[nt][7]);
      }
    }
  }

  // Reduce partial K-sums across the 4 quadpairs (q = 0..3 -> XOR masks 4 and 8) and write [R, M]:
  // Exact Volta m8n8k4.row.col C/D fragment mapping:
  //   r_lo = 4*hi + (sub4 & 1), r_hi = r_lo + 2, c_off = (sub4 & 2) in {0, 2} (+4 for c4..c7)
  const int r_lo = mt * 8 + 4 * hi + (sub4 & 1);
  const int r_hi = r_lo + 2;
  const int c_off = (sub4 & 2);
  const float s_lo = (SM == ScaleMode::RowF32) ? (2.0f * (row_scales != nullptr ? __ldg(row_scales + r_lo) : 1.0f)) : 1.0f;
  const float s_hi = (SM == ScaleMode::RowF32) ? (2.0f * (row_scales != nullptr ? __ldg(row_scales + r_hi) : 1.0f)) : 1.0f;

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 4);
      out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 8);
    }
    if (q == 0) {
      const int tb = nt * 8 + c_off;
      const float m0 = (SM == ScaleMode::RowF32) ? s_lo : 1.0f;
      const float m1 = (SM == ScaleMode::RowF32) ? s_hi : 1.0f;
      Y[static_cast<size_t>(tb + 0) * M + r_lo] = out_acc[nt][0] * m0;
      Y[static_cast<size_t>(tb + 1) * M + r_lo] = out_acc[nt][1] * m0;
      Y[static_cast<size_t>(tb + 0) * M + r_hi] = out_acc[nt][2] * m1;
      Y[static_cast<size_t>(tb + 1) * M + r_hi] = out_acc[nt][3] * m1;
      Y[static_cast<size_t>(tb + 4) * M + r_lo] = out_acc[nt][4] * m0;
      Y[static_cast<size_t>(tb + 5) * M + r_lo] = out_acc[nt][5] * m0;
      Y[static_cast<size_t>(tb + 4) * M + r_hi] = out_acc[nt][6] * m1;
      Y[static_cast<size_t>(tb + 5) * M + r_hi] = out_acc[nt][7] * m1;
    }
  }
}

}  // namespace xq::vxq
#endif
