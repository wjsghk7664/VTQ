// VTQ 1.0 Pure C++17 Host Verification Suite (All 6 Tiers: GGUF Types 64..69)
// Copyright 2026 VTQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "vtq/vtq.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

int verify_cross_lang_vectors(const char* bin_path) {
  using namespace vx::quant::vtq;
  std::ifstream in(bin_path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "FAIL: could not open vector file %s\n", bin_path);
    return 1;
  }
  char magic[4] = {};
  int32_t m = 0, k = 0;
  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&m), 4);
  in.read(reinterpret_cast<char*>(&k), 4);
  if (!in || std::memcmp(magic, "VTQV", 4) != 0 || m <= 0 || k <= 0 || (k % 128) != 0) {
    std::fprintf(stderr, "FAIL: invalid VTQV header in %s\n", bin_path);
    return 1;
  }
  const int64_t nb = k / 128;
  const int64_t n_blocks = static_cast<int64_t>(m) * nb;

  for (int ti = 0; ti < 6; ++ti) {
    int32_t vt = 0, blob_len = 0;
    in.read(reinterpret_cast<char*>(&vt), 4);
    in.read(reinterpret_cast<char*>(&blob_len), 4);
    const int bb = block_bytes(vt);
    if (!in || !is_vtq(vt) || static_cast<int64_t>(blob_len) != n_blocks * bb) {
      std::fprintf(stderr, "FAIL: malformed tier record vt=%d len=%d\n", vt, blob_len);
      return 1;
    }
    std::vector<uint8_t> blob(static_cast<size_t>(blob_len));
    std::vector<float> py_rec(static_cast<size_t>(m) * k);
    in.read(reinterpret_cast<char*>(blob.data()), blob_len);
    in.read(reinterpret_cast<char*>(py_rec.data()), static_cast<std::streamsize>(py_rec.size() * sizeof(float)));
    if (!in) {
      std::fprintf(stderr, "FAIL: unexpected EOF reading tier %d\n", vt);
      return 1;
    }

    size_t bit_mismatches = 0;
    for (int b = 0; b < n_blocks; ++b) {
      float cpp_dec[128];
      const uint8_t* bp = blob.data() + static_cast<size_t>(b) * bb;
      switch (vt) {
        case kVTQ_T2:   dequant_block_vtq_t2(bp, cpp_dec); break;
        case kVTQ_T2P5: dequant_block_vtq_t2p5(bp, cpp_dec); break;
        case kVTQ_T3:   dequant_block_vtq_t3(bp, cpp_dec); break;
        case kVTQ_T3P5: dequant_block_vtq_t3p5(bp, cpp_dec); break;
        case kVTQ_T4:   dequant_block_vtq_t4(bp, cpp_dec); break;
        default:        dequant_block_vtq_t5(bp, cpp_dec); break;
      }
      for (int i = 0; i < 128; ++i) {
        const float ref_v = py_rec[static_cast<size_t>(b) * 128 + i];
        if (!std::isfinite(cpp_dec[i]) || !std::isfinite(ref_v)) {
          std::fprintf(stderr, "FAIL: non-finite cross-lang value on vt=%d block=%d idx=%d\n", vt, b, i);
          return 1;
        }
        uint32_t cpp_bits = 0, py_bits = 0;
        std::memcpy(&cpp_bits, &cpp_dec[i], sizeof(uint32_t));
        std::memcpy(&py_bits, &ref_v, sizeof(uint32_t));
        if (cpp_bits != py_bits) {
          ++bit_mismatches;
        }
      }
    }
    if (bit_mismatches != 0) {
      std::fprintf(stderr, "FAIL: Python<->C++ canonical FP32 bit mismatch on vt=%d: count=%zu\n", vt, bit_mismatches);
      return 1;
    }
    std::printf("  [PASS] Cross-lang Python<->C++ FP32 bit-exact parity id=%d (0 bit mismatches)\n", vt);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace vx::quant::vtq;

  if (argc == 3 && std::string(argv[1]) == "--check-vectors") {
    return verify_cross_lang_vectors(argv[2]);
  }

  // 1. Verify Volta mma.m8n8k4 Quadpair lane <-> (row_j, qp_q) bijection across all 32 warp lanes:
  bool seen[8][4] = {};
  for (int lane = 0; lane < 32; ++lane) {
    const int j = lane_row(lane);
    const int q = lane_quadpair(lane);
    if (j < 0 || j >= 8 || q < 0 || q >= 4 || make_lane(j, q) != lane || seen[j][q]) {
      std::fprintf(stderr, "FAIL: lane bijection mismatch at lane=%d (j=%d, q=%d)\n", lane, j, q);
      return 1;
    }
    seen[j][q] = true;
  }

  // 2. Verify orthonormal R_64 dual-block Walsh-Hadamard roundtrip (rot128_2x64_fwd -> rot128_2x64_inv):
  std::mt19937 rng(20261213u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  float x_orig[128], x_work[128];
  double e_orig = 0.0, e_rot = 0.0;
  for (int i = 0; i < 128; ++i) {
    x_orig[i] = nd(rng);
    x_work[i] = x_orig[i];
    e_orig += static_cast<double>(x_orig[i]) * x_orig[i];
  }
  rot128_2x64_fwd(x_work);
  for (int i = 0; i < 128; ++i) {
    e_rot += static_cast<double>(x_work[i]) * x_work[i];
  }
  if (std::fabs(e_orig - e_rot) > 1e-4 * e_orig) {
    std::fprintf(stderr, "FAIL: Parseval energy mismatch %.6f vs %.6f\n", e_orig, e_rot);
    return 1;
  }
  rot128_2x64_inv(x_work);
  for (int i = 0; i < 128; ++i) {
    if (std::fabs(x_orig[i] - x_work[i]) > 1e-5f) {
      std::fprintf(stderr, "FAIL: R_64 roundtrip mismatch at %d: %.8f vs %.8f\n", i, x_orig[i], x_work[i]);
      return 1;
    }
  }

  // 3. Verify all 6 VTQ formats: alignment, canonical <-> Quadpair [M=19 x nb=3] swizzle roundtrip, and finite dequant:
  const int types[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
  const int expected_bb[6] = {34, 42, 50, 58, 66, 82};
  const char* names[6] = {"VTQ_T2", "VTQ_T2P5", "VTQ_T3", "VTQ_T3P5", "VTQ_T4", "VTQ_T5"};

  constexpr int kM = 19;   // Exercises 2 full 8-row Quadpair super-tiles + 3 canonical tail rows
  constexpr int kNb = 3;   // 384 columns

  for (int ti = 0; ti < 6; ++ti) {
    const int tp = types[ti];
    const int bb = block_bytes(tp);
    const int tb = tile_bytes(tp);
    if (!is_vtq(tp) || bb != expected_bb[ti] || tb != 8 * bb || (tb % 16) != 0 || ((tb - 16) % 64) != 0) {
      std::fprintf(stderr, "FAIL: geometry/alignment check failed on %s\n", names[ti]);
      return 1;
    }

    const size_t row_bytes = static_cast<size_t>(kNb * bb);
    std::vector<uint8_t> canonical(static_cast<size_t>(kM) * row_bytes);
    for (size_t i = 0; i < canonical.size(); ++i) {
      canonical[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    // Force normal FP16 scales (0x3400 = 0.25) so dequantized values are guaranteed finite:
    for (int r = 0; r < kM; ++r) {
      for (int b = 0; b < kNb; ++b) {
        uint8_t* blk = canonical.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b * bb);
        blk[0] = 0x00u;
        blk[1] = 0x34u;
      }
    }

    std::vector<uint8_t> swizzled(canonical.size(), 0u);
    pack_vtq_matrix_qp(tp, canonical.data(), static_cast<int64_t>(row_bytes), swizzled.data(), kM, kNb);

    std::vector<uint8_t> row_out(row_bytes);
    for (int r = 0; r < kM; ++r) {
      unpack_vtq_row_qp(tp, swizzled.data(), kM, kNb, r, row_out.data());
      if (std::memcmp(row_out.data(), canonical.data() + static_cast<size_t>(r) * row_bytes, row_bytes) != 0) {
        std::fprintf(stderr, "FAIL: pack/unpack Quadpair swizzle mismatch on %s row=%d\n", names[ti], r);
        return 1;
      }
    }

    float dec[128];
    switch (tp) {
      case kVTQ_T2:   dequant_block_vtq_t2(canonical.data(), dec); break;
      case kVTQ_T2P5: dequant_block_vtq_t2p5(canonical.data(), dec); break;
      case kVTQ_T3:   dequant_block_vtq_t3(canonical.data(), dec); break;
      case kVTQ_T3P5: dequant_block_vtq_t3p5(canonical.data(), dec); break;
      case kVTQ_T4:   dequant_block_vtq_t4(canonical.data(), dec); break;
      default:        dequant_block_vtq_t5(canonical.data(), dec); break;
    }
    for (int k = 0; k < 128; ++k) {
      if (!std::isfinite(dec[k])) {
        std::fprintf(stderr, "FAIL: non-finite dequant output on %s k=%d\n", names[ti], k);
        return 1;
      }
    }
    std::printf("  [PASS] %-8s (id=%d, block=%2d B, supertile=%3d B, %.3f bpw)\n",
                names[ti], tp, bb, tb, bb * 8.0 / 128.0);
  }

  std::printf("ALL VTQ 1.0 HOST HEADER CHECKS PASSED.\n");
  return 0;
}
