#pragma once
// xq/include/xq/txq.h
// TXQ v1 -- Ultra-Low-Bit Edge-Indexed W=16 Tail-Biting Pure-INT8 IH4 Trellis Specification (GGUF IDs 112..117).
//
// Design Summary:
//   - 0-LUT, 0-rotr, 0-FP16-ALU single-IMAD Irwin-Hall-4 (IH4) pair decoder:
//       h = cw * 0x9E3779B1u;                          // 16-bit edge codeword cw -> 32-bit hash
//       a = h - 15u * ((h >> 4) & 0x0F0F0F0Fu);        // 4 bytes in [0..30]
//       p = a + (a >> 16);                             // byte0, byte1 in [0..60], exact integer midpoint 30!
//       u4 = pack(p0.lo16, p1.lo16);                   // 4 x u8 in [0..60], AVX2 vpmaddubsw safe (60 << 128)
//       s8x4 = (u4 + 0x62626262u) ^ 0x80808080u;       // 4 x symmetric int8 in [-30..+30], ZERO xsum!
//   - Codebook distribution: IH4 exact integer [-30..+30], std = sqrt(85) = 9.219544, tail = +-3.254 sigma,
//     kurtosis = 2.697 (closely matches N(0,1) Gaussian across 1.5..3.5 bpw).
//   - Geometry: [16 x 16] tiles (256 weights = 128 pairs) along 1D R_128 rotated columns ONLY (ZERO 2D Output Hadamard!).
//     Per-row RowF32 scale (+0.008 bpw) equalizes all 16 rows in each tile to unit RMS before packing.
//     Two adjacent [16 x 16] tiles form one exact [16 x 32] INT8 IMMA (`mma.m16n8k32.s8.s8`) A-operand super-tile!
//   - Zero-overhead circular tail-biting: 128 pairs * kS bits/pair = 48/64/80/96/112/128 B/tile (all 16B uint4 aligned!).
//     Initial M_BITS = (16 - kS) vertex state is derived purely from the last ceil(M_BITS / kS) symbols of the tile.
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq_common.h"

namespace xq::txq {

inline constexpr int kTXQ_T1_5 = 112;  // 1.5 bpw (kS=3,  48 B / 16x16 tile, S=8192)
inline constexpr int kTXQ_T2_0 = 113;  // 2.0 bpw (kS=4,  64 B / 16x16 tile, S=4096)
inline constexpr int kTXQ_T2_5 = 114;  // 2.5 bpw (kS=5,  80 B / 16x16 tile, S=2048)
inline constexpr int kTXQ_T3_0 = 115;  // 3.0 bpw (kS=6,  96 B / 16x16 tile, S=1024)
inline constexpr int kTXQ_T3_5 = 116;  // 3.5 bpw (kS=7, 112 B / 16x16 tile, S= 512)
inline constexpr int kTXQ_T4_0 = 117;  // 4.0 bpw (kS=8, 128 B / 16x16 tile, S= 256)

inline constexpr int kNumTxqTiers = 6;
inline constexpr uint32_t kTxqMult = 0x9E3779B1u;
inline constexpr int kTxqCenterU8  = 30;
inline constexpr int kTxqMaxU8     = 60;
inline constexpr float kTxqIh4Std  = 9.219544457292887f;  // sqrt(85)

struct TxqTierSpec {
  int         tier_idx;       // 0..5
  int         gguf_id;        // 112..117
  int         kS;             // bits per pair (3..8) -> nominal bpw = kS / 2.0
  int         m_bits;         // vertex state width = 16 - kS (13..8)
  int         n_states;       // 1 << m_bits (8192..256)
  int         tile_bytes;     // 16 * kS bytes per 16x16 tile (48..128 B, always 16B aligned!)
  int         tile_words;     // 4 * kS uint32 words per 16x16 tile (12..32)
  float       nominal_scale_mult;
  const char* name;
};

inline constexpr TxqTierSpec kTxqTiers[kNumTxqTiers] = {
  {0, kTXQ_T1_5, 3, 13, 8192,  48, 12, 0.98f, "TXQ_T1.5"},
  {1, kTXQ_T2_0, 4, 12, 4096,  64, 16, 1.02f, "TXQ_T2.0"},
  {2, kTXQ_T2_5, 5, 11, 2048,  80, 20, 1.04f, "TXQ_T2.5"},
  {3, kTXQ_T3_0, 6, 10, 1024,  96, 24, 1.06f, "TXQ_T3.0"},
  {4, kTXQ_T3_5, 7,  9,  512, 112, 28, 1.06f, "TXQ_T3.5"},
  {5, kTXQ_T4_0, 8,  8,  256, 128, 32, 1.06f, "TXQ_T4.0"},
};

XQ_HD constexpr bool is_txq(int id) { return id >= kTXQ_T1_5 && id <= kTXQ_T4_0; }
XQ_HD constexpr int txq_tier_from_id(int id) { return is_txq(id) ? (id - kTXQ_T1_5) : -1; }
XQ_HD constexpr int txq_ks_from_id(int id) { return is_txq(id) ? (3 + (id - kTXQ_T1_5)) : 0; }
XQ_HD constexpr int txq_tile_bytes(int kS) { return 16 * kS; }
XQ_HD constexpr int txq_tile_words(int kS) { return 4 * kS; }

// ---- Core 0-rotr, 0-FP16-ALU, 1-IMAD Pure-INT8 IH4 Pair Decoder ----
XQ_HD XQ_FI void decode_pair_s8(uint32_t cw16, int& w0, int& w1) {
  const uint32_t h = (cw16 & 0xFFFFu) * kTxqMult;
  const uint32_t a = h - 15u * ((h >> 4) & 0x0F0F0F0Fu);
  const uint32_t p = a + (a >> 16);
  w0 = static_cast<int>(p & 0xFFu) - kTxqCenterU8;
  w1 = static_cast<int>((p >> 8) & 0xFFu) - kTxqCenterU8;
}

// Decode 2 consecutive pairs (4 weights) directly into packed 4 x u8 in [0..60] (midpoint 30):
XQ_HD XQ_FI uint32_t decode_4wt_u8(uint32_t cw0, uint32_t cw1) {
  const uint32_t h0 = (cw0 & 0xFFFFu) * kTxqMult;
  const uint32_t h1 = (cw1 & 0xFFFFu) * kTxqMult;
  const uint32_t a0 = h0 - 15u * ((h0 >> 4) & 0x0F0F0F0Fu);
  const uint32_t a1 = h1 - 15u * ((h1 >> 4) & 0x0F0F0F0Fu);
#if defined(__CUDA_ARCH__)
  // PRMT-first byte add: each byte of a0/a1 is in [0..30], so lo + hi is exact in [0..60] with zero carry!
  const uint32_t lo = __byte_perm(a0, a1, 0x5410u);
  const uint32_t hi = __byte_perm(a0, a1, 0x7632u);
  return lo + hi;
#else
  const uint32_t p0 = a0 + (a0 >> 16);
  const uint32_t p1 = a1 + (a1 >> 16);
  return (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
#endif
}

// Decode 2 consecutive pairs (4 weights) directly into zero-xsum symmetric int8x4 in [-30..+30]:
XQ_HD XQ_FI uint32_t decode_4wt_s8(uint32_t cw0, uint32_t cw1) {
  const uint32_t u4 = decode_4wt_u8(cw0, cw1);
  return (u4 + 0x62626262u) ^ 0x80808080u;
}

// ---- Circular Tail-Biting Bitstream Packing & Unpacking (128 pairs * kS bits/pair) ----
// Full-Avalanche Canonical Ring Bit Order (ZERO bit reversal, FULL 32-bit multiply carry cascade!):
//   - Step j in [0..127] stores its kS-bit symbol `syms[j]` at bit offset `(127 - j) * kS`
//     (i.e. `syms[0]` at the top bits, `syms[127]` at bit 0).
//   - Then the 16-bit edge codeword `cw[j]` starts at bit `(127 - j) * kS` (mod 128*kS):
//       low  kS bits      = `syms[j]`   (full carry cascade across ALL 32 bits of `cw * 0x9E3779B1u`!)
//       high (16-kS) bits = `prev_state` (older symbols `syms[j-1], syms[j-2], ...`)
//       `cw[j] = (prev_state << kS) | syms[j]`!
//   - Consecutive pair extraction from ONE 32-bit ring window `bits = ring32((126 - j) * kS)`:
//       `cw[j]   = (bits >> kS) & 0xFFFFu`
//       `cw[j+1] = bits & 0xFFFFu`!

XQ_HD XQ_FI uint32_t txq_next_cw(uint32_t prev_state_m, uint32_t sym, int kS) {
  return ((prev_state_m << kS) | (sym & ((1u << kS) - 1u))) & 0xFFFFu;
}

XQ_HD XQ_FI uint32_t txq_ring_extract_u32(const uint32_t* tile_u32, int kS, int bit_start) {
  const int total_bits = 128 * kS;
  const int n_words = 4 * kS;
  int bs = bit_start;
  while (bs < 0) bs += total_bits;
  while (bs >= total_bits) bs -= total_bits;
  const int w0 = bs >> 5;
  const int sh = bs & 31;
  const uint32_t lo = tile_u32[w0];
  if (sh == 0) return lo;
  const int w1 = (w0 + 1 == n_words) ? 0 : (w0 + 1);
  const uint32_t hi = tile_u32[w1];
#if defined(__CUDA_ARCH__)
  return __funnelshift_r(lo, hi, sh);
#else
  return (lo >> sh) | (hi << (32 - sh));
#endif
}

XQ_HD XQ_FI uint32_t txq_decode_4wt_s8_from_tile(const uint32_t* tile_u32, int kS, int pair_idx) {
  const uint32_t bits = txq_ring_extract_u32(tile_u32, kS, (126 - pair_idx) * kS);
  return decode_4wt_s8((bits >> kS) & 0xFFFFu, bits & 0xFFFFu);
}

XQ_HD XQ_FI uint32_t txq_decode_4wt_u8_from_tile(const uint32_t* tile_u32, int kS, int pair_idx) {
  const uint32_t bits = txq_ring_extract_u32(tile_u32, kS, (126 - pair_idx) * kS);
  return decode_4wt_u8((bits >> kS) & 0xFFFFu, bits & 0xFFFFu);
}

inline void pack_txq_tile_symbols(const uint8_t syms128[128], int kS, uint32_t* dst_words) {
  const int n_words = txq_tile_words(kS);
  std::memset(dst_words, 0, static_cast<size_t>(n_words) * sizeof(uint32_t));
  const uint32_t smask = (1u << kS) - 1u;
  for (int j = 0; j < 128; ++j) {
    const int bit_pos = (127 - j) * kS;
    const int w = bit_pos >> 5;
    const int sh = bit_pos & 31;
    const uint32_t v = static_cast<uint32_t>(syms128[j]) & smask;
    dst_words[w] |= (v << sh);
    if (sh + kS > 32) {
      dst_words[w + 1] |= (v >> (32 - sh));
    }
  }
}

inline void decode_txq_tile_s8(const uint32_t* tile_u32, int kS, int8_t dst256[256]) {
  for (int r = 0; r < 16; ++r) {
    for (int p2 = 0; p2 < 4; ++p2) {
      const uint32_t s4 = txq_decode_4wt_s8_from_tile(tile_u32, kS, r * 8 + p2 * 2);
      dst256[r * 16 + p2 * 4 + 0] = static_cast<int8_t>(s4 & 0xFFu);
      dst256[r * 16 + p2 * 4 + 1] = static_cast<int8_t>((s4 >> 8) & 0xFFu);
      dst256[r * 16 + p2 * 4 + 2] = static_cast<int8_t>((s4 >> 16) & 0xFFu);
      dst256[r * 16 + p2 * 4 + 3] = static_cast<int8_t>((s4 >> 24) & 0xFFu);
    }
  }
}

// Decode a full [M, K] RowF32 TXQ matrix (M % 16 == 0, K % 128 == 0) in 1D R_128 space and inverse-rotate along K:
inline void decode_txq_matrix_f32(const uint32_t* W_tiles, const float* row_scales,
                                  int M, int K, int kS, float* dst_f32) {
  const int n_kt = K >> 4;
  const int n_words = txq_tile_words(kS);
  const int nb128 = K >> 7;
  int8_t tile_s8[256];
  for (int strip = 0; strip < (M >> 4); ++strip) {
    for (int kt = 0; kt < n_kt; ++kt) {
      const uint32_t* tp = W_tiles + (static_cast<size_t>(strip) * n_kt + kt) * n_words;
      decode_txq_tile_s8(tp, kS, tile_s8);
      for (int r = 0; r < 16; ++r) {
        const int row = strip * 16 + r;
        const float sc = row_scales[row];
        float* out = dst_f32 + static_cast<size_t>(row) * K + kt * 16;
        for (int c = 0; c < 16; ++c) {
          out[c] = static_cast<float>(tile_s8[r * 16 + c]) * sc;
        }
      }
    }
    // Inverse 1D R_128 rotation per 128-column block (ZERO 2D Output Hadamard!):
    for (int r = 0; r < 16; ++r) {
      float* row_ptr = dst_f32 + static_cast<size_t>(strip * 16 + r) * K;
      for (int b = 0; b < nb128; ++b) {
        rot128_inv(row_ptr + b * 128);
      }
    }
  }
}

}  // namespace xq::txq
