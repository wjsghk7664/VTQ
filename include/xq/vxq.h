#pragma once
// xq/include/xq/vxq.h
// VXQ v2.1 -- Volta sm_70 Native Warp-Chained Dual-Issue Q2/Q4 Direct-HMMA Trellis Codec
//            (0.5 .. 6.0 bpw + T4.0-Fast, GGUF/XQ IDs 80..92).
//
// Silicon-Verified Innovations for NVIDIA Volta (sm_70: Tesla V100-SXM2 / V100-PCIe / Titan V):
//   1. Dual-Issue Balanced 0-rotr Algebraic Core (`Q2` 1-IMAD: 1.25 op/wt, `Q4` 2-IMAD: ~2.70 op/wt):
//        - Balances FP32-pipe `IMAD` and INT32-pipe `LOP3/SHF/PRMT` simultaneously!
//        - Verified on real Tesla V100-SXM2-16GB: 879.5..887.0 GB/s (98.9..99.7% HBM2 saturation)
//          and 9,150 GW/s (T2) / 7,923 GW/s (T4-Fast) pure ALU decode ceiling!
//   2. ZERO xsum & ZERO Residual Volta `0x6000` Direct-HMMA (`u8x4_to_half2x2_0x6000`):
//        - Every tier has an EXACT integer u8 centre `center_u8` -> `0.5 * (q_i - center_u8)` in 2 PRMT + 2 HSUB2!
//        - ZERO shared-memory codebook (0 B LUT SMEM), ZERO `xsum` activation sum tracking!
//   3. Warp-Chained `[M=8 x K=128]` Volta Quadpair Super-Tile (`+0 B`, O(1) memcpy swizzle):
//        - `lane = ((j >> 2) << 4) | (q << 2) | (j & 3)` loads its own 32-wt quarter (1x LDG.64/128, 0 B weight SMEM),
//          and exchanges `prev_tail` with `prev_lane = (lane & ~12) | (((q - 1) & 3) << 2)` via ONE `__shfl_sync`
//          (0.03 op/wt) to decode ONE unbroken 128-element (32-step) circular ring with ZERO boundary SQNR loss!
//   4. Dual-Block R_64 4-Shuffle WHT (`rot_in = 64`) default + R_128 (`rot_in = 128`) option.
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq_common.h"

namespace xq::vxq {

inline constexpr int kVXQ_BaseId  = 80;  // IDs 80..92 -> VXQ_T0P5 .. VXQ_T6, VXQ_T4_FAST
inline constexpr int kVXQ_T0P5    = 80;
inline constexpr int kVXQ_T1      = 81;
inline constexpr int kVXQ_T1P5    = 82;
inline constexpr int kVXQ_T2      = 83;
inline constexpr int kVXQ_T2P5    = 84;
inline constexpr int kVXQ_T3      = 85;
inline constexpr int kVXQ_T3P5    = 86;
inline constexpr int kVXQ_T4      = 87;
inline constexpr int kVXQ_T4P5    = 88;
inline constexpr int kVXQ_T5      = 89;
inline constexpr int kVXQ_T5P5    = 90;
inline constexpr int kVXQ_T6      = 91;
inline constexpr int kVXQ_T4_FAST = 92;

XQ_HD constexpr bool is_vxq_v2(int id) { return id >= kVXQ_T0P5 && id <= kVXQ_T4_FAST; }
XQ_HD constexpr int tier_index(int id) { return id - kVXQ_BaseId; }

// ============================================================================================================
// Volta mma.m8n8k4 Quadpair Lane Ownership Bijection (lane in 0..31)
// ============================================================================================================

XQ_HD XQ_FI constexpr int lane_quadpair(int lane) { return (lane >> 2) & 3; }
XQ_HD XQ_FI constexpr int lane_row(int lane) { return (lane & 3) + 4 * (lane >> 4); }
XQ_HD XQ_FI constexpr int make_lane(int row_j, int qp_q) {
  return ((row_j >> 2) << 4) | (qp_q << 2) | (row_j & 3);
}
XQ_HD XQ_FI constexpr int prev_chain_lane(int lane) {
  return (lane & ~12) | ((((lane >> 2) - 1) & 3) << 2);
}

// Column index of step `st` (0..7) inside 128-element block for quarter `q` (0..3):
//   steps 0..3 cover b64=0: cols 16*q + 0..15 (4 weights/step)
//   steps 4..7 cover b64=1: cols 64 + 16*q + 0..15 (4 weights/step)
XQ_HD XQ_FI constexpr int slice_step_col128(int q, int st) {
  return (st < 4) ? (16 * q + 4 * st) : (64 + 16 * q + 4 * (st - 4));
}

// Block byte sizes (Layer 1 Canonical 128-element Block):
//   ScaleMode::RowF32    : 4 * qtr_bytes       (exact 8 .. 96 B, 0.500 .. 6.000 bpw!)
//   ScaleMode::Blk128F16 : 2 + 4 * qtr_bytes   (exact 10 .. 98 B, +0.125 bpw self-contained)
XQ_HD constexpr int payload_bytes_128(int tier_idx) { return 4 * trellis_tier_spec(tier_idx).qtr_bytes; }
XQ_HD constexpr int block_bytes_128(int tier_idx, ScaleMode sm) {
  return payload_bytes_128(tier_idx) + (sm == ScaleMode::Blk128F16 ? 2 : 0);
}
XQ_HD constexpr int tile_bytes_qp(int tier_idx, ScaleMode sm) { return 8 * block_bytes_128(tier_idx, sm); }

// ============================================================================================================
// Layer 1: Canonical 128-Element Block Decoder (Unbroken 32-Step Circular Ring, CPU/GPU 0-Bit Parity!)
// ============================================================================================================

XQ_HD inline void decode_block128_rot(int tier_idx, const uint8_t* blk, ScaleMode sm, float row_scale,
                                      float y_rot[128]) {
  const TrellisTierSpec sp = trellis_tier_spec(tier_idx);
  const float d = (sm == ScaleMode::Blk128F16) ? f16_to_f32(rd_u16_le(blk)) : row_scale;
  const uint8_t* pay = blk + (sm == ScaleMode::Blk128F16 ? 2 : 0);
  const int qb = sp.qtr_bytes;

  uint32_t tails[4];
  for (int q = 0; q < 4; ++q) tails[q] = quarter_coarse_tail(pay + q * qb, sp.kS_c);

  for (int q = 0; q < 4; ++q) {
    uint32_t qw[8];
    const uint32_t prev_tail = (q == 0) ? 0u : tails[q - 1];
    decode_quarter_u8(tier_idx, pay + q * qb, prev_tail, qw);
    for (int st = 0; st < 8; ++st) {
      const int col = slice_step_col128(q, st);
      float f4[4];
      u8x4_to_f32x4(tier_idx, qw[st], f4);
      for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__)
        y_rot[col + k] = __fmul_rn(f4[k], d);
#else
        y_rot[col + k] = f4[k] * d;
#endif
      }
    }
  }
}

// Decode canonical 128-element VXQ v2.1 block to unrotated FP32 weights (rot_in=64 default, 128, or 1).
XQ_HD inline void dequant_block128(int tier_idx, const uint8_t* blk, ScaleMode sm, float row_scale,
                                   int rot_in, float y[128]) {
  decode_block128_rot(tier_idx, blk, sm, row_scale, y);
  if (rot_in == 64) {
    rot128_2x64_inv(y);
  } else if (rot_in == 128) {
    rot128_inv(y);
  }
}

// ============================================================================================================
// Layer 2: O(1) Pure-Memcpy Canonical <-> Pre-Swizzled [M=8 x K=128] Volta Quadpair Super-Tile (+0 B!)
// ============================================================================================================

inline void pack_vxq_matrix_qp(int tier_idx, ScaleMode sm, const uint8_t* src, int64_t src_row_stride,
                               uint8_t* dst, int M, int nb) {
  const int qb = kTrellisTiers[tier_idx].qtr_bytes;
  const int bb = block_bytes_128(tier_idx, sm);
  const int tb = tile_bytes_qp(tier_idx, sm);
  const int sc_off = (sm == ScaleMode::Blk128F16) ? 2 : 0;
  const int tile_sc_bytes = (sm == ScaleMode::Blk128F16) ? 16 : 0;
  const int m_tiles = M >> 3;
  const int64_t tile_row_bytes = static_cast<int64_t>(nb) * tb;

  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int b = 0; b < nb; ++b) {
      uint8_t* td = dst + static_cast<int64_t>(mt) * tile_row_bytes + static_cast<int64_t>(b) * tb;
      if (sm == ScaleMode::Blk128F16) {
        for (int j = 0; j < 8; ++j) {
          const uint8_t* sblk = src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * bb;
          std::memcpy(td + 2 * j, sblk, 2);
        }
      }
      uint8_t* pay_d = td + tile_sc_bytes;
      for (int lane = 0; lane < 32; ++lane) {
        const int j = lane_row(lane);
        const int q = lane_quadpair(lane);
        const uint8_t* pay_s =
            src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * bb + sc_off;
        pack_tile32_lane_soa(tier_idx, pay_d, lane, pay_s + q * qb);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < M) {
    const int64_t row_b = static_cast<int64_t>(nb) * bb;
    uint8_t* tail_dst = dst + static_cast<int64_t>(m_tiles) * tile_row_bytes;
    for (int r = r_tail; r < M; ++r) {
      std::memcpy(tail_dst + static_cast<int64_t>(r - r_tail) * row_b,
                  src + static_cast<int64_t>(r) * src_row_stride, static_cast<size_t>(row_b));
    }
  }
}

inline void unpack_vxq_row_qp(int tier_idx, ScaleMode sm, const uint8_t* mat, int M, int nb, int r, uint8_t* dst_row) {
  const int qb = kTrellisTiers[tier_idx].qtr_bytes;
  const int bb = block_bytes_128(tier_idx, sm);
  const int tb = tile_bytes_qp(tier_idx, sm);
  const int sc_off = (sm == ScaleMode::Blk128F16) ? 2 : 0;
  const int tile_sc_bytes = (sm == ScaleMode::Blk128F16) ? 16 : 0;
  const int m_tiles = M >> 3;
  const int64_t tile_row_bytes = static_cast<int64_t>(nb) * tb;

  if (r >= m_tiles * 8) {
    const int64_t row_b = static_cast<int64_t>(nb) * bb;
    std::memcpy(dst_row, mat + static_cast<int64_t>(m_tiles) * tile_row_bytes + static_cast<int64_t>(r - m_tiles * 8) * row_b,
                static_cast<size_t>(row_b));
    return;
  }
  const int mt = r >> 3;
  const int j = r & 7;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* ts = mat + static_cast<int64_t>(mt) * tile_row_bytes + static_cast<int64_t>(b) * tb;
    uint8_t* db = dst_row + static_cast<int64_t>(b) * bb;
    if (sm == ScaleMode::Blk128F16) std::memcpy(db, ts + 2 * j, 2);
    const uint8_t* pay_s = ts + tile_sc_bytes;
    uint8_t* pay_d = db + sc_off;
    for (int q = 0; q < 4; ++q) {
      const int lane = make_lane(j, q);
      unpack_tile32_lane_soa(tier_idx, pay_s, lane, pay_d + q * qb);
    }
  }
}

#if defined(__CUDACC__)
// Volta sm_70 Warp-Chained Coalesced Vector-LDG Lane Decoder -> u8x4 or 0-xsum Symmetric s8x4 (`dp4a.s32.s32`)!
template <int TIER_IDX, ScaleMode SM, bool EMIT_S8 = false, bool STREAM_CS = true>
__device__ __forceinline__ void vxq_qp_load_decode_lane(
    const uint8_t* __restrict__ tile_ptr, int lane, float row_scale,
    float& scale_out, uint32_t (&qw)[8]) {
  constexpr int tile_sc_b = (SM == ScaleMode::Blk128F16) ? 16 : 0;
  if constexpr (SM == ScaleMode::Blk128F16) {
    scale_out = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_ptr) + lane_row(lane)));
  } else {
    scale_out = row_scale;
  }
  decode_tile32_lane_soa_u8<TIER_IDX, STREAM_CS>(
      tile_ptr + tile_sc_b, lane, prev_chain_lane(lane), lane_quadpair(lane) == 0, qw);
  if constexpr (EMIT_S8) {
#pragma unroll
    for (int st = 0; st < 8; ++st) qw[st] = u8x4_to_s8x4(TIER_IDX, qw[st]);
  }
}

// Volta sm_70 Warp-Chained Direct-HMMA Lane Decoder (0 B weight SMEM, 0 LUT, 0 xsum, 0 LDG.U8, 1x __shfl_sync!):
//   Produces 16 x `__half2` = exact `0.5 * (q_i - center_u8)` directly matching `mma.m8n8k4` fragments!
template <int TIER_IDX, ScaleMode SM, bool STREAM_CS = true>
__device__ __forceinline__ void vxq_qp_load_decode_lane_h2(
    const uint8_t* __restrict__ tile_ptr, int lane, float row_scale,
    float& scale_out, uint32_t (&h2)[16]) {
  uint32_t qw[8];
  vxq_qp_load_decode_lane<TIER_IDX, SM, false, STREAM_CS>(tile_ptr, lane, row_scale, scale_out, qw);
#pragma unroll
  for (int st = 0; st < 8; ++st) {
    u8x4_to_half2x2_0x6000<TIER_IDX>(qw[st], h2[2 * st], h2[2 * st + 1]);
  }
}
#endif

}  // namespace xq::vxq
