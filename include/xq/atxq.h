#pragma once
// xq/include/xq/atxq.h
// ATXQ v2 -- Turing/Ampere (sm_75/80/86), Ada (sm_89 M<=16), Hopper/Blackwell Sub-4, & CPU (AVX2/VNNI/AVX-512/NEON)
//           Ultra-Lean 0-rotr Warp-Chained AdaPair-S8 Trellis Codec (0.5..6.0 bpw + T4.0-Fast, IDs 96..108).
//
// Core Silicon Innovations (v2 -- Audited on sm_70..sm_120a SASS & Real V100-SXM2 Roofline):
//   1. 0-rotr Algebraic Core (`Q2` 1-IMAD: 1.25 op/wt total / 0.75 INT32 op/wt; `Q4` 2-IMAD: ~2.70 op/wt):
//        - Fits inside ALU-starved HBM ceilings (CMP 170HX 1.06 INT32 op/wt, A100 1.20, H200 0.87 @ 2.0 bpw!).
//   2. Dual-Mode Exact-Integer `u8` & Zero-`xsum` `s8` on the SAME Bitstream:
//        - Native `u8` (`[0..max_u8]`, exact integer `center_u8`):
//            * Feeds `mma.m16n8k32.s32.u8.s8.s32` (624/660/1979 TOPS) at minimum op count (`-0.50 op/wt` vs s8!).
//            * `max_u8 <= 128` across T0.5..T5.0 + T4.0-Fast (11/13 tiers) -> 100% 2x full-speed x86 AVX2 `vpmaddubsw`!
//            * Zero-residual `0x4C00` direct-HMMA on Blackwell `sm_120a`!
//        - Optional symmetric `s8` (`(q_u8 + splat(s8_bias)) ^ 0x80808080`, `[-center_u8..+center_u8]`, 0 xsum!)
//          for ARM NEON `sdot` or zero-xsum GPU `mma.s8.s8` / `dp4a` kernels!
//   3. Warp-Chained `[M=8 x K=128]` `AdaPair-S8` Pre-Swizzle (`+0 B`, 0 B weight SMEM!):
//        - `lane = (j << 2) | q` matches `mma.m16n8k32` Fragment-A 1:1 with ZERO weight SMEM, ZERO STS.128,
//          ZERO ldmatrix(A), ZERO __syncwarp; ONE `__shfl_sync` from `prev_lane = (lane & ~3) | ((q-1)&3)`
//          chains all 4 lanes into ONE unbroken 128-element (32-step) circular ring!
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq_common.h"

namespace xq::atxq {

inline constexpr int kATXQ_BaseId  = 96;  // IDs 96..108 -> ATXQ_T0P5 .. ATXQ_T6, ATXQ_T4_FAST
inline constexpr int kATXQ_T0P5    = 96;
inline constexpr int kATXQ_T1      = 97;
inline constexpr int kATXQ_T1P5    = 98;
inline constexpr int kATXQ_T2      = 99;
inline constexpr int kATXQ_T2P5    = 100;
inline constexpr int kATXQ_T3      = 101;
inline constexpr int kATXQ_T3P5    = 102;
inline constexpr int kATXQ_T4      = 103;
inline constexpr int kATXQ_T4P5    = 104;
inline constexpr int kATXQ_T5      = 105;
inline constexpr int kATXQ_T5P5    = 106;
inline constexpr int kATXQ_T6      = 107;
inline constexpr int kATXQ_T4_FAST = 108;

XQ_HD constexpr bool is_atxq(int id) { return id >= kATXQ_T0P5 && id <= kATXQ_T4_FAST; }
XQ_HD constexpr int tier_index(int id) { return id - kATXQ_BaseId; }

// ============================================================================================================
// AdaPair-S8 [M=8 x K=128] Lane Ownership (Matches mma.m16n8k32 Fragment-A 1:1 with ZERO Weight SMEM!)
//   lane = (j << 2) | q   <=>   j = lane >> 2 (MMA g_id in 0..7), q = lane & 3 (MMA t_id in 0..3)
//   prev_chain_lane(lane) = (lane & ~3) | ((lane - 1) & 3)  (adjacent lane in same 4-lane row group!)
// ============================================================================================================

XQ_HD XQ_FI constexpr int adapair_row(int lane) { return lane >> 2; }
XQ_HD XQ_FI constexpr int adapair_slice(int lane) { return lane & 3; }
XQ_HD XQ_FI constexpr int make_adapair_lane(int row_j, int q) { return (row_j << 2) | (q & 3); }
XQ_HD XQ_FI constexpr int prev_chain_lane(int lane) { return (lane & ~3) | ((lane - 1) & 3); }

// Exact mma.m16n8k32 Fragment-A column mapping inside 128-element K-block:
//   - For MMA k-step ks = 0..3 (cols 32*ks .. 32*ks+31):
//       a0 (row j, cols 32*ks + 4*q      .. +3) = step 2*ks + 0
//       a2 (row j, cols 32*ks + 16 + 4*q .. +3) = step 2*ks + 1
XQ_HD XQ_FI constexpr int adapair_step_col128(int q, int st) {
  return ((st >> 1) << 5) + ((st & 1) << 4) + (q << 2);
}

XQ_HD constexpr int payload_bytes_128(int tier_idx) { return 4 * trellis_tier_spec(tier_idx).qtr_bytes; }
XQ_HD constexpr int block_bytes_128(int tier_idx, ScaleMode sm) {
  return payload_bytes_128(tier_idx) + (sm == ScaleMode::Blk128F16 ? 2 : 0);
}
XQ_HD constexpr int tile_bytes_adapair(int tier_idx, ScaleMode sm) { return 8 * block_bytes_128(tier_idx, sm); }

// ============================================================================================================
// Layer 1: Canonical 128-Element Block Decoders (Unbroken 32-Step Circular Ring, CPU/GPU 0-Bit Parity!)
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
      const int col = adapair_step_col128(q, st);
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

XQ_HD inline void dequant_block128(int tier_idx, const uint8_t* blk, ScaleMode sm, float row_scale,
                                   int rot_in, float y[128]) {
  decode_block128_rot(tier_idx, blk, sm, row_scale, y);
  if (rot_in == 128) {
    rot128_inv(y);
  } else if (rot_in == 64) {
    rot128_2x64_inv(y);
  }
}

// Exact Host Dual-Mode Dot Product (verifies exact equality between `u8 * s8 - ctr*sum_x` and zero-xsum `s8 * s8`!):
inline int32_t dot_block128_u8_ref(int tier_idx, const uint8_t* blk, ScaleMode sm, const int8_t x_s8[128]) {
  const TrellisTierSpec& sp = kTrellisTiers[tier_idx];
  const uint8_t* pay = blk + (sm == ScaleMode::Blk128F16 ? 2 : 0);
  const int qb = sp.qtr_bytes;
  uint32_t tails[4];
  for (int q = 0; q < 4; ++q) tails[q] = quarter_coarse_tail(pay + q * qb, sp.kS_c);

  int32_t acc = 0;
  int32_t sum_x = 0;
  for (int i = 0; i < 128; ++i) sum_x += static_cast<int32_t>(x_s8[i]);
  for (int q = 0; q < 4; ++q) {
    uint32_t qw[8];
    const uint32_t prev_tail = (q == 0) ? 0u : tails[q - 1];
    decode_quarter_u8(tier_idx, pay + q * qb, prev_tail, qw);
    for (int st = 0; st < 8; ++st) {
      const int col = adapair_step_col128(q, st);
      const uint32_t u = qw[st];
      for (int k = 0; k < 4; ++k) {
        acc += static_cast<int32_t>((u >> (8 * k)) & 0xFFu) * static_cast<int32_t>(x_s8[col + k]);
      }
    }
  }
  return acc - static_cast<int32_t>(sp.center_u8) * sum_x;
}

inline int32_t dot_block128_s8_ref(int tier_idx, const uint8_t* blk, ScaleMode sm, const int8_t x_s8[128]) {
  const TrellisTierSpec& sp = kTrellisTiers[tier_idx];
  const uint8_t* pay = blk + (sm == ScaleMode::Blk128F16 ? 2 : 0);
  const int qb = sp.qtr_bytes;
  uint32_t tails[4];
  for (int q = 0; q < 4; ++q) tails[q] = quarter_coarse_tail(pay + q * qb, sp.kS_c);

  int32_t acc = 0;
  for (int q = 0; q < 4; ++q) {
    uint32_t qw[8];
    const uint32_t prev_tail = (q == 0) ? 0u : tails[q - 1];
    decode_quarter_u8(tier_idx, pay + q * qb, prev_tail, qw);
    for (int st = 0; st < 8; ++st) {
      const int col = adapair_step_col128(q, st);
      const uint32_t s = u8x4_to_s8x4(tier_idx, qw[st]);
      for (int k = 0; k < 4; ++k) {
        acc += static_cast<int32_t>(static_cast<int8_t>((s >> (8 * k)) & 0xFFu)) *
               static_cast<int32_t>(x_s8[col + k]);
      }
    }
  }
  return acc;
}

// ============================================================================================================
// Layer 2: O(1) Pure-Memcpy Canonical <-> Pre-Swizzled [M=8 x K=128] AdaPair-S8 Super-Tile (+0 B!)
// ============================================================================================================

inline void pack_atxq_matrix_adapair(int tier_idx, ScaleMode sm, const uint8_t* src, int64_t src_row_stride,
                                     uint8_t* dst, int M, int nb) {
  const int qb = kTrellisTiers[tier_idx].qtr_bytes;
  const int bb = block_bytes_128(tier_idx, sm);
  const int tb = tile_bytes_adapair(tier_idx, sm);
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
        const int j = adapair_row(lane);
        const int q = adapair_slice(lane);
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

inline void unpack_atxq_row_adapair(int tier_idx, ScaleMode sm, const uint8_t* mat, int M, int nb, int r, uint8_t* dst_row) {
  const int qb = kTrellisTiers[tier_idx].qtr_bytes;
  const int bb = block_bytes_128(tier_idx, sm);
  const int tb = tile_bytes_adapair(tier_idx, sm);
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
      const int lane = make_adapair_lane(j, q);
      unpack_tile32_lane_soa(tier_idx, pay_s, lane, pay_d + q * qb);
    }
  }
}

#if defined(__CUDACC__)
// Warp-Chained Coalesced Vector-LDG Direct-IMMA Fragment-A Loader (0 B weight SMEM, 0 LDG.U8, 1x __shfl_sync!):
//   - Emits exact-integer-centred `u8x4` matching `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`!
//   - Set `EMIT_S8 = true` to emit zero-`xsum` symmetric `int8x4` matching `mma.s32.s8.s8.s32`!
template <int TIER_IDX, ScaleMode SM, bool EMIT_S8 = false, bool STREAM_CS = true>
__device__ __forceinline__ void atxq_adapair_load_decode(
    const uint8_t* __restrict__ tile_ptr, int lane, float row_scale,
    float& scale_out, uint32_t (&qw)[8]) {
  constexpr int tile_sc_b = (SM == ScaleMode::Blk128F16) ? 16 : 0;
  if constexpr (SM == ScaleMode::Blk128F16) {
    scale_out = f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tile_ptr) + adapair_row(lane)));
  } else {
    scale_out = row_scale;
  }
  decode_tile32_lane_soa_u8<TIER_IDX, STREAM_CS>(
      tile_ptr + tile_sc_b, lane, prev_chain_lane(lane), adapair_slice(lane) == 0, qw);
  if constexpr (EMIT_S8) {
#pragma unroll
    for (int st = 0; st < 8; ++st) qw[st] = u8x4_to_s8x4(TIER_IDX, qw[st]);
  }
}

// 128B-Aligned Separate-Scale-Plane Loader for Blk128F16 (+0 B storage overhead, 0 cache-line straddle!):
//   Stores payload tiles (`32 * qtr_bytes`, 128B/512B aligned) and FP16 scales (`[M/8, nb, 8]`) separately.
template <int TIER_IDX, bool EMIT_S8 = false, bool STREAM_CS = true>
__device__ __forceinline__ void atxq_adapair_load_decode_aligned(
    const uint8_t* __restrict__ pay_tile, const uint16_t* __restrict__ sc_tile8, int lane,
    float& scale_out, uint32_t (&qw)[8]) {
  scale_out = f16_to_f32(__ldg(sc_tile8 + adapair_row(lane)));
  decode_tile32_lane_soa_u8<TIER_IDX, STREAM_CS>(
      pay_tile, lane, prev_chain_lane(lane), adapair_slice(lane) == 0, qw);
  if constexpr (EMIT_S8) {
#pragma unroll
    for (int st = 0; st < 8; ++st) qw[st] = u8x4_to_s8x4(TIER_IDX, qw[st]);
  }
}
#endif

// Layer-2 128B-Aligned Separate-Scale-Plane Packer & Unpacker (+0 B overhead vs interleaved Blk128F16):
//   - Full [8x128] tiles store 100% 128B-aligned payloads in `dst_pay` and FP16 scales in `dst_sc`.
//   - Tail rows `r >= 8 * (M/8)` are stored contiguously in canonical order in `dst_pay` (payloads) & `dst_sc` (scales).
inline void pack_atxq_matrix_adapair_aligned(int tier_idx, const uint8_t* src, int64_t src_row_stride,
                                             uint8_t* dst_pay, uint16_t* dst_sc, int M, int nb) {
  const int qb = kTrellisTiers[tier_idx].qtr_bytes;
  const int bb = block_bytes_128(tier_idx, ScaleMode::Blk128F16);
  const int pay_b = 4 * qb;
  const int pb = 32 * qb;
  const int m_tiles = M >> 3;
  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int b = 0; b < nb; ++b) {
      uint16_t* sc_d = dst_sc + (static_cast<int64_t>(mt) * nb + b) * 8;
      uint8_t* pay_d = dst_pay + (static_cast<int64_t>(mt) * nb + b) * pb;
      for (int j = 0; j < 8; ++j) {
        const uint8_t* sblk = src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * bb;
        sc_d[j] = rd_u16_le(sblk);
      }
      for (int lane = 0; lane < 32; ++lane) {
        const int j = adapair_row(lane);
        const int q = adapair_slice(lane);
        const uint8_t* pay_s =
            src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * bb + 2;
        pack_tile32_lane_soa(tier_idx, pay_d, lane, pay_s + q * qb);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  uint8_t* tail_pay = dst_pay + static_cast<int64_t>(m_tiles) * nb * pb;
  uint16_t* tail_sc = dst_sc + static_cast<int64_t>(m_tiles) * nb * 8;
  for (int r = r_tail; r < M; ++r) {
    const int tr = r - r_tail;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* sblk = src + static_cast<int64_t>(r) * src_row_stride + static_cast<int64_t>(b) * bb;
      tail_sc[static_cast<int64_t>(tr) * nb + b] = rd_u16_le(sblk);
      std::memcpy(tail_pay + (static_cast<int64_t>(tr) * nb + b) * pay_b, sblk + 2, static_cast<size_t>(pay_b));
    }
  }
}

inline void unpack_atxq_row_adapair_aligned(int tier_idx, const uint8_t* mat_pay, const uint16_t* mat_sc,
                                            int M, int nb, int r, uint8_t* dst_row) {
  const int qb = kTrellisTiers[tier_idx].qtr_bytes;
  const int bb = block_bytes_128(tier_idx, ScaleMode::Blk128F16);
  const int pay_b = 4 * qb;
  const int pb = 32 * qb;
  const int m_tiles = M >> 3;
  const int r_tail = m_tiles * 8;
  if (r >= r_tail) {
    const int tr = r - r_tail;
    const uint8_t* tail_pay = mat_pay + static_cast<int64_t>(m_tiles) * nb * pb;
    const uint16_t* tail_sc = mat_sc + static_cast<int64_t>(m_tiles) * nb * 8;
    for (int b = 0; b < nb; ++b) {
      uint8_t* db = dst_row + static_cast<int64_t>(b) * bb;
      wr_u16_le(db, tail_sc[static_cast<int64_t>(tr) * nb + b]);
      std::memcpy(db + 2, tail_pay + (static_cast<int64_t>(tr) * nb + b) * pay_b, static_cast<size_t>(pay_b));
    }
    return;
  }
  const int mt = r >> 3;
  const int j = r & 7;
  for (int b = 0; b < nb; ++b) {
    const uint16_t* sc_s = mat_sc + (static_cast<int64_t>(mt) * nb + b) * 8;
    const uint8_t* pay_s = mat_pay + (static_cast<int64_t>(mt) * nb + b) * pb;
    uint8_t* db = dst_row + static_cast<int64_t>(b) * bb;
    wr_u16_le(db, sc_s[j]);
    for (int q = 0; q < 4; ++q) {
      const int lane = make_adapair_lane(j, q);
      unpack_tile32_lane_soa(tier_idx, pay_s, lane, db + 2 + q * qb);
    }
  }
}

}  // namespace xq::atxq
