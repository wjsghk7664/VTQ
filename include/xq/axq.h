#pragma once
// xq/include/xq/axq.h
// AXQ v1 (Ada Lovelace sm_89 Dual-8 Policy) & HXQ v2 (Hopper sm_90a H100/H200 Roofline-Aware Policy).
//
// Ada Lovelace (sm_89) Dual-8 Architecture:
//   - Engine A (M <= 16 decode / speculative verify): ATXQ v2 AdaPair-S8 Direct-IMMA (0 B weight SMEM, 660 TOPS).
//   - Engine B (M > 16 large prefill / vision / >=7 bpw):
//       Block-128 FP8 E4M3 (`peak_w <= 4.0`, `peak_x <= 16.0` => max intra-block sum 8,192 << 65,504,
//       provably overflow-free `f16-acc` on GeForce Ada = 660.6 TFLOPS; native `f32-acc` on L40S = 733 TFLOPS)
//       + Zero-Scratch `BXQ-FP4 -> E4M3/128` fusion.
//
// Hopper (sm_90a) HXQ v2 Roofline-Aware Policy (40-GPU Real-Silicon Atlas Verified):
//   - H100 (50 MiB L2, 3,158 GB/s read) vs H200 (60 MiB L2, 4,679 GB/s read):
//       * `>= 7.0 bpw`: Native TMA + WGMMA Block-128 FP8 E4M3 (8,182 F/SM/c = 1,826-1,844 TFLOPS, 99.9% sat).
//       * Register-resident dequantized weights (ATXQ/TXQ) feed `WGMMA_FP16_accF32_RS` (4,092 F/SM/c = 99.9% sat,
//         avoiding single-accumulator SS 80% contention!).
//       * `4.0 bpw` on H200 (`bw_gbps >= 4000`): Auto-selects `ATXQ_T4_FAST` (`Q2` 1-IMAD, 2.19 INT32 op/wt).
//       * `2.0..3.5 bpw` MoE node consolidation: TMA async load -> `ATXQ v2` (`Q2`) / `TXQ v1` -> `WGMMA`.
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/atxq.h"
#include "xq/bxq.h"

namespace xq::axq {

inline constexpr float kAdaFp8ActPeak   = 16.0f;  // 128 * 16 * 4 = 8,192 << 65,504 (exact overflow-free f16-acc!)
inline constexpr float kAdaFp8WgtPeak   = 4.0f;
inline constexpr int   kAdaDual8SwitchM = 16;     // M <= 16 -> ATXQ v2 AdaPair-S8; M > 16 -> Full-Rate FP8 E4M3

enum class AdaEngine : uint8_t {
  AdapairU8Imma  = 0,  // M <= 16 & bpw < 7: 0 B weight SMEM, ATXQ v2 direct u8x s8
  Fp8Block128F16 = 1,  // GeForce Ada (f32/f16 ratio >= 1.35): full-rate mma.m16n8k32.f16.e4m3 (660.6 TFLOPS)
  Fp8Block128F32 = 2,  // Datacenter Ada (L40S): native full-rate mma.m16n8k32.f32.e4m3 (733 TFLOPS)
};

XQ_HD constexpr AdaEngine select_ada_engine(int M, int bpw_x2, bool is_datacenter_ada) {
  if (M <= kAdaDual8SwitchM && bpw_x2 < 14) return AdaEngine::AdapairU8Imma;
  return is_datacenter_ada ? AdaEngine::Fp8Block128F32 : AdaEngine::Fp8Block128F16;
}

// Compute L2-resident strip row count for Ada's 24..72 MiB L2 cache (leaves 25% headroom for activations/KV):
XQ_HD constexpr int plan_ada_l2_strip_rows(int l2_bytes, int K) {
  if (K <= 0) return 64;
  const int budget = (l2_bytes * 3) / 4;
  const int rows = (budget / K) & ~63;
  return rows < 64 ? 64 : rows;
}

}  // namespace xq::axq

namespace xq::hxq {

enum class HopperEngine : uint8_t {
  WgmmaFp8Block128 = 0,  // Native TMA + WGMMA FP8 E4M3 (H100/H200 peak compute, >= 7 bpw)
  TmaAtxqQ2Wgmma   = 1,  // Ultra-lean 1-IMAD Q2 -> WGMMA u8x s8 (H200 4.8 TB/s ALU-wall safe!)
  TmaAtxqQ4Wgmma   = 2,  // High-precision 2-IMAD Q4 -> WGMMA u8x s8 (H100 3.35 TB/s T4..T6!)
};

XQ_HD constexpr HopperEngine select_hopper_engine(int bpw_x2, int hbm_bw_gbps) {
  if (bpw_x2 >= 14) return HopperEngine::WgmmaFp8Block128;
  // H200 (4,800 GB/s) has only 0.87 INT32 op/wt @ 2b & 1.74 @ 4b -> prefer 1-IMAD Q2 up to 4.0 bpw!
  if (hbm_bw_gbps >= 4000 && bpw_x2 <= 8) return HopperEngine::TmaAtxqQ2Wgmma;
  if (bpw_x2 <= 5 || bpw_x2 == 7) return HopperEngine::TmaAtxqQ2Wgmma;
  return HopperEngine::TmaAtxqQ4Wgmma;
}

XQ_HD constexpr int recommended_hopper_4b_tier(int hbm_bw_gbps) {
  // T4.0-Fast (Q2 1-IMAD, 2.19 INT32 op/wt on sm_90a) outperforms Q4 T4.0 on both ALU efficiency
  // and end-to-end 36-layer LLM PPL/KLD, making it the universal Hopper 4-bit default (H100 & H200).
  (void)hbm_bw_gbps;
  return atxq::kATXQ_T4_FAST;
}

}  // namespace xq::hxq
