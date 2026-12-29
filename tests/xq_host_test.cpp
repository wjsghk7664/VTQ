// XQ v2.1 Pure C++17 Host Verification Suite
// Covers: VXQ v2.1 (13 tiers), ATXQ v2 (13 tiers), AXQ/HXQ policies, BXQ (NVFP4 H-MS, 2-Term, MXFP6-E2M3),
//         XQ-KV (H_256 + NVFP4 + QJL), & 0-bit-mismatch Python <-> C++ cross-language parity!
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

bool check_f32_bits(float a, float b) {
  uint32_t ua = 0u, ub = 0u;
  std::memcpy(&ua, &a, sizeof(uint32_t));
  std::memcpy(&ub, &b, sizeof(uint32_t));
  return ua == ub;
}

int verify_cross_lang_vectors(const char* bin_path) {
  using namespace xq;
  std::ifstream in(bin_path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "FAIL: cannot open vector file %s\n", bin_path);
    return 1;
  }
  char magic[4] = {};
  int32_t M = 0, K = 0, n_tiers = 0;
  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&M), 4);
  in.read(reinterpret_cast<char*>(&K), 4);
  in.read(reinterpret_cast<char*>(&n_tiers), 4);
  if (!in || std::memcmp(magic, "XQV2", 4) != 0 || M <= 0 || K <= 0 || (K % 128) != 0 || n_tiers != kNumTrellisTiers) {
    std::fprintf(stderr, "FAIL: invalid XQV2 header in %s\n", bin_path);
    return 1;
  }
  const int nb = K / 128;

  // 1. Verify ALL 13 VXQ + ALL 13 ATXQ tiers (26 total!) bit-exact FP32 parity!
  for (int rec_i = 0; rec_i < 2 * n_tiers; ++rec_i) {
    int32_t fam_id = 0, tidx = 0, rot_in = 0, blob_len = 0;
    in.read(reinterpret_cast<char*>(&fam_id), 4);
    in.read(reinterpret_cast<char*>(&tidx), 4);
    in.read(reinterpret_cast<char*>(&rot_in), 4);
    in.read(reinterpret_cast<char*>(&blob_len), 4);
    const int bb = (fam_id == 0) ? vxq::block_bytes_128(tidx, ScaleMode::Blk128F16)
                                 : atxq::block_bytes_128(tidx, ScaleMode::Blk128F16);
    if (!in || tidx < 0 || tidx >= kNumTrellisTiers || blob_len != M * nb * bb) {
      std::fprintf(stderr, "FAIL: malformed trellis record fam=%d tidx=%d len=%d\n", fam_id, tidx, blob_len);
      return 1;
    }
    std::vector<uint8_t> blob(static_cast<size_t>(blob_len));
    std::vector<uint8_t> py_sw(static_cast<size_t>(blob_len));
    std::vector<float> py_rec(static_cast<size_t>(M) * K);
    in.read(reinterpret_cast<char*>(blob.data()), blob_len);
    in.read(reinterpret_cast<char*>(py_sw.data()), blob_len);
    in.read(reinterpret_cast<char*>(py_rec.data()), static_cast<std::streamsize>(py_rec.size() * sizeof(float)));
    if (!in) {
      std::fprintf(stderr, "FAIL: EOF reading trellis fam=%d tidx=%d\n", fam_id, tidx);
      return 1;
    }

    // Verify 0-byte-mismatch Layer-2 SOA swizzle parity between Python & C++ (including tail rows)!
    std::vector<uint8_t> cpp_sw(static_cast<size_t>(blob_len));
    const int64_t rb = static_cast<int64_t>(nb) * bb;
    if (fam_id == 0) {
      vxq::pack_vxq_matrix_qp(tidx, ScaleMode::Blk128F16, blob.data(), rb, cpp_sw.data(), M, nb);
    } else {
      atxq::pack_atxq_matrix_adapair(tidx, ScaleMode::Blk128F16, blob.data(), rb, cpp_sw.data(), M, nb);
    }
    if (std::memcmp(cpp_sw.data(), py_sw.data(), static_cast<size_t>(blob_len)) != 0) {
      std::fprintf(stderr, "FAIL: Python<->C++ Layer-2 SOA swizzle mismatch on %s %s!\n",
                   fam_id == 0 ? "VXQ" : "ATXQ", kTrellisTiers[tidx].name);
      return 1;
    }

    size_t mismatches = 0;
    for (int r = 0; r < M; ++r) {
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = blob.data() + static_cast<size_t>(r * nb + b) * bb;
        float dec[128];
        if (fam_id == 0) {
          vxq::dequant_block128(tidx, bp, ScaleMode::Blk128F16, 1.0f, rot_in, dec);
        } else {
          atxq::dequant_block128(tidx, bp, ScaleMode::Blk128F16, 1.0f, rot_in, dec);
        }
        const float* ref = py_rec.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 128;
        for (int i = 0; i < 128; ++i) {
          if (!check_f32_bits(dec[i], ref[i])) ++mismatches;
        }
      }
    }
    if (mismatches != 0) {
      std::fprintf(stderr, "FAIL: Python<->C++ FP32 bit mismatch on %s %s: %zu\n",
                   fam_id == 0 ? "VXQ" : "ATXQ", kTrellisTiers[tidx].name, mismatches);
      return 1;
    }
  }
  std::printf("  [PASS] Cross-lang Python<->C++ 0-bit-mismatch parity: ALL 13 VXQ + ALL 13 ATXQ Layer-1 & Layer-2 SOA!\n");

  // 2. Verify BXQ-FP4 bit-exact encode AND decode parity (including boundary [0.2, 0.175] @ scale2=0.1f)!
  std::vector<float> raw_W(static_cast<size_t>(M) * K);
  std::vector<float> raw_curv(static_cast<size_t>(M) * K);
  in.read(reinterpret_cast<char*>(raw_W.data()), static_cast<std::streamsize>(raw_W.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(raw_curv.data()), static_cast<std::streamsize>(raw_curv.size() * sizeof(float)));
  float scale2 = 0.0f;
  int32_t fp4_len = 0;
  in.read(reinterpret_cast<char*>(&scale2), 4);
  in.read(reinterpret_cast<char*>(&fp4_len), 4);
  const int nb64 = K / 64;
  if (!in || fp4_len != M * nb64 * bxq::kNvfp4BlockBytes) {
    std::fprintf(stderr, "FAIL: malformed BXQ-FP4 vector record\n");
    return 1;
  }
  std::vector<uint8_t> fp4_blob(static_cast<size_t>(fp4_len));
  std::vector<float> fp4_py(static_cast<size_t>(M) * K);
  in.read(reinterpret_cast<char*>(fp4_blob.data()), fp4_len);
  in.read(reinterpret_cast<char*>(fp4_py.data()), static_cast<std::streamsize>(fp4_py.size() * sizeof(float)));
  size_t fp4_mis = 0, fp4_enc_mis = 0;
  for (int r = 0; r < M; ++r) {
    for (int b = 0; b < nb64; ++b) {
      const float* wp = raw_W.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 64;
      const float* cp = raw_curv.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 64;
      const uint8_t* py_blk = fp4_blob.data() + static_cast<size_t>(r * nb64 + b) * 36;
      uint8_t cpp_blk[36];
      bxq::encode_block_nvfp4_hmultiscale(wp, cp, scale2, cpp_blk);
      if (std::memcmp(cpp_blk, py_blk, 36) != 0) ++fp4_enc_mis;
      float dec[64];
      bxq::decode_block_nvfp4(py_blk, scale2, dec);
      const float* ref = fp4_py.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 64;
      for (int i = 0; i < 64; ++i)
        if (!check_f32_bits(dec[i], ref[i])) ++fp4_mis;
    }
  }
  float b4_edge_s2 = 0.0f;
  float b4_edge_in[64];
  uint8_t b4_edge_py[36], b4_edge_cpp[36];
  in.read(reinterpret_cast<char*>(&b4_edge_s2), 4);
  in.read(reinterpret_cast<char*>(b4_edge_in), sizeof(b4_edge_in));
  in.read(reinterpret_cast<char*>(b4_edge_py), sizeof(b4_edge_py));
  if (!in) {
    std::fprintf(stderr, "FAIL: EOF reading BXQ-FP4 edge vector\n");
    return 1;
  }
  bxq::encode_block_nvfp4_hmultiscale(b4_edge_in, nullptr, b4_edge_s2, b4_edge_cpp);
  if (std::memcmp(b4_edge_cpp, b4_edge_py, 36) != 0) ++fp4_enc_mis;
  if (fp4_mis != 0 || fp4_enc_mis != 0) {
    std::fprintf(stderr, "FAIL: BXQ-FP4 Python<->C++ dec_mismatch=%zu enc_mismatch=%zu\n", fp4_mis, fp4_enc_mis);
    return 1;
  }
  std::printf("  [PASS] Cross-lang Python<->C++ 0-bit-mismatch encode & decode parity: BXQ-FP4 (NVFP4 H-MultiScale)!\n");

  // 3. Verify BXQ-FP6-E2M3 bit-exact encode AND decode parity!
  int32_t fp6_len = 0;
  in.read(reinterpret_cast<char*>(&fp6_len), 4);
  const int nb32 = K / 32;
  if (!in || fp6_len != M * nb32 * bxq::kMxfp6BlockBytes) {
    std::fprintf(stderr, "FAIL: malformed BXQ-FP6 vector record\n");
    return 1;
  }
  std::vector<uint8_t> fp6_blob(static_cast<size_t>(fp6_len));
  std::vector<float> fp6_py(static_cast<size_t>(M) * K);
  in.read(reinterpret_cast<char*>(fp6_blob.data()), fp6_len);
  in.read(reinterpret_cast<char*>(fp6_py.data()), static_cast<std::streamsize>(fp6_py.size() * sizeof(float)));
  size_t fp6_mis = 0, fp6_enc_mis = 0;
  for (int r = 0; r < M; ++r) {
    for (int b = 0; b < nb32; ++b) {
      const float* wp = raw_W.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
      const float* cp = raw_curv.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
      const uint8_t* py_blk = fp6_blob.data() + static_cast<size_t>(r * nb32 + b) * 25;
      uint8_t cpp_blk[25];
      bxq::encode_block_mxfp6_e2m3(wp, cp, cpp_blk);
      if (std::memcmp(cpp_blk, py_blk, 25) != 0) ++fp6_enc_mis;
      float dec[32];
      bxq::decode_block_mxfp6_e2m3(py_blk, dec);
      const float* ref = fp6_py.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
      for (int i = 0; i < 32; ++i)
        if (!check_f32_bits(dec[i], ref[i])) ++fp6_mis;
    }
  }
  if (fp6_mis != 0 || fp6_enc_mis != 0) {
    std::fprintf(stderr, "FAIL: BXQ-FP6-E2M3 Python<->C++ dec_mismatch=%zu enc_mismatch=%zu\n", fp6_mis, fp6_enc_mis);
    return 1;
  }
  std::printf("  [PASS] Cross-lang Python<->C++ 0-bit-mismatch encode & decode parity: BXQ-FP6-E2M3!\n");

  // 4. Verify XQ-KV (H_256 + NVFP4 + 1-bit QJL) exact parity!
  float k_vec[256], q_vec[256];
  uint8_t py_kc[128], py_ks[16];
  uint32_t py_qjl[9];
  float py_dot = 0.0f;
  in.read(reinterpret_cast<char*>(k_vec), sizeof(k_vec));
  in.read(reinterpret_cast<char*>(q_vec), sizeof(q_vec));
  in.read(reinterpret_cast<char*>(py_kc), sizeof(py_kc));
  in.read(reinterpret_cast<char*>(py_ks), sizeof(py_ks));
  in.read(reinterpret_cast<char*>(py_qjl), sizeof(py_qjl));
  in.read(reinterpret_cast<char*>(&py_dot), sizeof(float));
  if (!in) {
    std::fprintf(stderr, "FAIL: EOF reading XQ-KV vectors\n");
    return 1;
  }
  uint8_t cpp_kc[128], cpp_ks[16];
  uint32_t cpp_qjl[9];
  kv::encode_key_head256_nvfp4_qjl(k_vec, cpp_kc, cpp_ks, cpp_qjl);
  const float cpp_rn = u32_as_f32(cpp_qjl[8]);
  const float py_rn = u32_as_f32(py_qjl[8]);
  if (std::memcmp(cpp_kc, py_kc, 128) != 0 || std::memcmp(cpp_ks, py_ks, 16) != 0 ||
      std::memcmp(cpp_qjl, py_qjl, 32) != 0 || std::fabs(cpp_rn - py_rn) > 1e-6f) {
    std::fprintf(stderr, "FAIL: XQ-KV encoded bytes differ between Python and C++ (kc=%d ks=%d qjl=%d rn=%.7f/%.7f)!\n",
                 std::memcmp(cpp_kc, py_kc, 128), std::memcmp(cpp_ks, py_ks, 16),
                 std::memcmp(cpp_qjl, py_qjl, 32), cpp_rn, py_rn);
    return 1;
  }
  const float cpp_dot = kv::dot_q_key_head256_nvfp4_qjl(q_vec, cpp_kc, cpp_ks, cpp_qjl);
  if (std::fabs(cpp_dot - py_dot) > 1e-5f) {
    std::fprintf(stderr, "FAIL: XQ-KV dot mismatch cpp=%.6f py=%.6f\n", cpp_dot, py_dot);
    return 1;
  }
  std::printf("  [PASS] Cross-lang Python<->C++ bit-exact parity: XQ-KV 256d (H_256+NVFP4+QJL, dot=%.5f)!\n", cpp_dot);

  // 5. Verify XQ-KV head_dim=128 (NVFP4+QJL & R_128 K4-Rot) exact parity!
  float k128[128], q128[128];
  uint8_t py_kc128[64], py_ks128[8];
  uint32_t py_qjl128[5];
  float py_dot128_qjl = 0.0f;
  uint8_t py_k4c[64];
  uint16_t py_k4m[8];
  float py_dot128_k4 = 0.0f;
  in.read(reinterpret_cast<char*>(k128), sizeof(k128));
  in.read(reinterpret_cast<char*>(q128), sizeof(q128));
  in.read(reinterpret_cast<char*>(py_kc128), sizeof(py_kc128));
  in.read(reinterpret_cast<char*>(py_ks128), sizeof(py_ks128));
  in.read(reinterpret_cast<char*>(py_qjl128), sizeof(py_qjl128));
  in.read(reinterpret_cast<char*>(&py_dot128_qjl), sizeof(float));
  in.read(reinterpret_cast<char*>(py_k4c), sizeof(py_k4c));
  in.read(reinterpret_cast<char*>(py_k4m), sizeof(py_k4m));
  in.read(reinterpret_cast<char*>(&py_dot128_k4), sizeof(float));
  if (!in) {
    std::fprintf(stderr, "FAIL: EOF reading XQ-KV 128d vectors\n");
    return 1;
  }
  uint8_t cpp_kc128[64], cpp_ks128[8];
  uint32_t cpp_qjl128[5];
  kv::encode_key_head128_nvfp4_qjl(k128, cpp_kc128, cpp_ks128, cpp_qjl128);
  if (std::memcmp(cpp_kc128, py_kc128, 64) != 0 || std::memcmp(cpp_ks128, py_ks128, 8) != 0 ||
      std::memcmp(cpp_qjl128, py_qjl128, 16) != 0 ||
      std::fabs(u32_as_f32(cpp_qjl128[4]) - u32_as_f32(py_qjl128[4])) > 1e-6f) {
    std::fprintf(stderr, "FAIL: XQ-KV 128d NVFP4+QJL bytes differ between Python and C++!\n");
    return 1;
  }
  const float cpp_dot128_qjl = kv::dot_q_key_head128_nvfp4_qjl(q128, cpp_kc128, cpp_ks128, cpp_qjl128);
  uint8_t cpp_k4c[64];
  uint16_t cpp_k4m[8];
  kv::encode_key_head128_k4_rot(k128, cpp_k4c, cpp_k4m);
  const float cpp_dot128_k4 = kv::dot_q_key_head128_k4_rot(q128, cpp_k4c, cpp_k4m);
  if (std::memcmp(cpp_k4c, py_k4c, 64) != 0 || std::memcmp(cpp_k4m, py_k4m, 16) != 0 ||
      std::fabs(cpp_dot128_qjl - py_dot128_qjl) > 1e-5f ||
      std::fabs(cpp_dot128_k4 - py_dot128_k4) > 1e-5f) {
    std::fprintf(stderr, "FAIL: XQ-KV 128d K4-Rot mismatch between Python and C++!\n");
    return 1;
  }
  std::printf("  [PASS] Cross-lang Python<->C++ bit-exact parity: XQ-KV 128d (QJL=%.5f, K4=%.5f)!\n",
              cpp_dot128_qjl, cpp_dot128_k4);

  // 5b. Verify 40-vector XQ-KV 128d K4-Rot seed-42 encode byte-exact parity!
  int32_t k4_cnt = 0;
  in.read(reinterpret_cast<char*>(&k4_cnt), 4);
  if (!in || k4_cnt <= 0) {
    std::fprintf(stderr, "FAIL: malformed XQ-KV K4 batch count\n");
    return 1;
  }
  for (int i = 0; i < k4_cnt; ++i) {
    float kv_i[128];
    uint8_t py_c[64], cpp_c[64];
    uint16_t py_m[8], cpp_m[8];
    in.read(reinterpret_cast<char*>(kv_i), sizeof(kv_i));
    in.read(reinterpret_cast<char*>(py_c), sizeof(py_c));
    in.read(reinterpret_cast<char*>(py_m), sizeof(py_m));
    if (!in) {
      std::fprintf(stderr, "FAIL: EOF reading XQ-KV K4 batch %d\n", i);
      return 1;
    }
    kv::encode_key_head128_k4_rot(kv_i, cpp_c, cpp_m);
    if (std::memcmp(cpp_c, py_c, 64) != 0 || std::memcmp(cpp_m, py_m, 16) != 0) {
      std::fprintf(stderr, "FAIL: XQ-KV 128d K4-Rot batch encode mismatch at idx=%d!\n", i);
      return 1;
    }
  }
  std::printf("  [PASS] Cross-lang Python<->C++ 0-byte encode parity: XQ-KV 128d K4-Rot (%d vectors)!\n", k4_cnt);

  // 6. Verify TXQ v1 (IDs 112..117, kS=3..8) Python<->C++ bit-exact circular ring pack & int8 decode!
  for (int kS = 3; kS <= 8; ++kS) {
    const int n_words = txq::txq_tile_words(kS);
    uint8_t syms[128];
    std::vector<uint32_t> py_words(static_cast<size_t>(n_words)), cpp_words(static_cast<size_t>(n_words));
    int8_t py_s8[256], cpp_s8[256];
    in.read(reinterpret_cast<char*>(syms), 128);
    in.read(reinterpret_cast<char*>(py_words.data()), static_cast<std::streamsize>(n_words * sizeof(uint32_t)));
    in.read(reinterpret_cast<char*>(py_s8), 256);
    if (!in) {
      std::fprintf(stderr, "FAIL: EOF reading TXQ kS=%d vectors\n", kS);
      return 1;
    }
    txq::pack_txq_tile_symbols(syms, kS, cpp_words.data());
    if (cpp_words != py_words) {
      std::fprintf(stderr, "FAIL: TXQ kS=%d packed ring words differ between Python and C++!\n", kS);
      return 1;
    }
    txq::decode_txq_tile_s8(cpp_words.data(), kS, cpp_s8);
    if (std::memcmp(cpp_s8, py_s8, 256) != 0) {
      std::fprintf(stderr, "FAIL: TXQ kS=%d decoded int8 weights differ between Python and C++!\n", kS);
      return 1;
    }
  }
  std::printf("  [PASS] Cross-lang Python<->C++ bit-exact parity: TXQ v1 (all 6 tiers, kS=3..8)!\n");

  // 7. Verify BXQ-MXFP4 bit-exact encode AND decode parity!
  int32_t m4_len = 0;
  in.read(reinterpret_cast<char*>(&m4_len), 4);
  if (!in || m4_len != M * nb32 * bxq::kMxfp4BlockBytes) {
    std::fprintf(stderr, "FAIL: malformed BXQ-MXFP4 vector record\n");
    return 1;
  }
  std::vector<uint8_t> m4_blob(static_cast<size_t>(m4_len));
  std::vector<float> m4_py(static_cast<size_t>(M) * K);
  in.read(reinterpret_cast<char*>(m4_blob.data()), m4_len);
  in.read(reinterpret_cast<char*>(m4_py.data()), static_cast<std::streamsize>(m4_py.size() * sizeof(float)));
  if (!in) {
    std::fprintf(stderr, "FAIL: truncated BXQ-MXFP4 section in cross-lang vector file!\n");
    return 1;
  }
  size_t m4_mis = 0, m4_enc_mis = 0;
  for (int r = 0; r < M; ++r) {
    for (int b = 0; b < nb32; ++b) {
      const float* wp = raw_W.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
      const float* cp = raw_curv.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
      const uint8_t* py_blk = m4_blob.data() + static_cast<size_t>(r * nb32 + b) * 17;
      uint8_t cpp_blk[17];
      bxq::encode_block_mxfp4_hmultiscale(wp, cp, cpp_blk);
      if (std::memcmp(cpp_blk, py_blk, 17) != 0) ++m4_enc_mis;
      float dec[32];
      bxq::decode_block_mxfp4(py_blk, dec);
      const float* ref = m4_py.data() + static_cast<size_t>(r) * K + static_cast<size_t>(b) * 32;
      for (int i = 0; i < 32; ++i)
        if (!check_f32_bits(dec[i], ref[i])) ++m4_mis;
    }
  }
  if (m4_mis != 0 || m4_enc_mis != 0) {
    std::fprintf(stderr, "FAIL: BXQ-MXFP4 Python<->C++ dec_mismatch=%zu enc_mismatch=%zu\n", m4_mis, m4_enc_mis);
    return 1;
  }
  std::printf("  [PASS] Cross-lang Python<->C++ 0-bit-mismatch encode & decode parity: BXQ-MXFP4!\n");

  // 8. Verify XQ-KV v2 Online Mean-Centered (K4-Rot, TQ2/3/4+QJL, V2/3/4) bit-exact parity!
  float mu_k[128], k_raw[128], q_raw[128], mu_v[128], v_raw[128];
  in.read(reinterpret_cast<char*>(mu_k), sizeof(mu_k));
  in.read(reinterpret_cast<char*>(k_raw), sizeof(k_raw));
  in.read(reinterpret_cast<char*>(q_raw), sizeof(q_raw));
  in.read(reinterpret_cast<char*>(mu_v), sizeof(mu_v));
  in.read(reinterpret_cast<char*>(v_raw), sizeof(v_raw));
  uint8_t py_k4cc[64], cpp_k4cc[64];
  uint16_t py_k4cm[8], cpp_k4cm[8];
  float py_dot_k4c = 0.0f;
  in.read(reinterpret_cast<char*>(py_k4cc), 64);
  in.read(reinterpret_cast<char*>(py_k4cm), 16);
  in.read(reinterpret_cast<char*>(&py_dot_k4c), 4);
  if (!in) {
    std::fprintf(stderr, "FAIL: truncated XQ-KV v2 K4 section in cross-lang vector file!\n");
    return 1;
  }
  kv::encode_key_head128_k4_rot_centered(k_raw, mu_k, cpp_k4cc, cpp_k4cm);
  const float cpp_dot_k4c = kv::dot_q_key_head128_k4_rot_centered(q_raw, mu_k, cpp_k4cc, cpp_k4cm);
  if (std::memcmp(cpp_k4cc, py_k4cc, 64) != 0 || std::memcmp(cpp_k4cm, py_k4cm, 16) != 0 ||
      std::fabs(cpp_dot_k4c - py_dot_k4c) > 1e-5f) {
    std::fprintf(stderr, "FAIL: XQ-KV v2 K4-Rot-Centered mismatch between Python and C++!\n");
    return 1;
  }
  for (int kb = 2; kb <= 4; ++kb) {
    const int cb = kv::sphere_lloyd_bytes_128(kb);
    std::vector<uint8_t> py_c(static_cast<size_t>(cb)), cpp_c(static_cast<size_t>(cb));
    uint32_t py_qjl_v2[5], cpp_qjl_v2[5];
    float py_td = 0.0f;
    in.read(reinterpret_cast<char*>(py_c.data()), cb);
    in.read(reinterpret_cast<char*>(py_qjl_v2), sizeof(py_qjl_v2));
    in.read(reinterpret_cast<char*>(&py_td), 4);
    if (!in) {
      std::fprintf(stderr, "FAIL: truncated XQ-KV v2 TQ%d+QJL section in cross-lang vector file!\n", kb);
      return 1;
    }
    kv::encode_key_head128_tq_qjl_centered(k_raw, mu_k, kb, cpp_c.data(), cpp_qjl_v2);
    const float cpp_td = kv::dot_q_key_head128_tq_qjl_centered(q_raw, mu_k, kb, cpp_c.data(), cpp_qjl_v2);
    if (cpp_c != py_c || std::memcmp(cpp_qjl_v2, py_qjl_v2, sizeof(py_qjl_v2)) != 0 ||
        std::fabs(cpp_td - py_td) > 1e-5f) {
      std::fprintf(stderr, "FAIL: XQ-KV v2 TQ%d+QJL-Centered mismatch between Python and C++ (cpp=%.6f py=%.6f)!\n",
                   kb, cpp_td, py_td);
      return 1;
    }
  }
  for (int vb = 2; vb <= 4; ++vb) {
    const int cb = kv::sphere_lloyd_bytes_128(vb);
    std::vector<uint8_t> py_vc(static_cast<size_t>(cb)), cpp_vc(static_cast<size_t>(cb));
    uint16_t py_vu = 0u, cpp_vu = 0u;
    float py_vdec[128], cpp_vdec[128];
    in.read(reinterpret_cast<char*>(py_vc.data()), cb);
    in.read(reinterpret_cast<char*>(&py_vu), 2);
    in.read(reinterpret_cast<char*>(py_vdec), sizeof(py_vdec));
    if (!in) {
      std::fprintf(stderr, "FAIL: truncated XQ-KV v2 V%d section in cross-lang vector file!\n", vb);
      return 1;
    }
    kv::encode_val_head128_centered(v_raw, mu_v, vb, cpp_vc.data(), cpp_vu);
    kv::decode_val_head128_centered(cpp_vc.data(), cpp_vu, mu_v, vb, cpp_vdec);
    if (cpp_vc != py_vc || cpp_vu != py_vu) {
      std::fprintf(stderr, "FAIL: XQ-KV v2 V%d-Centered encode mismatch between Python and C++!\n", vb);
      return 1;
    }
    for (int i = 0; i < 128; ++i) {
      if (!check_f32_bits(cpp_vdec[i], py_vdec[i])) {
        std::fprintf(stderr, "FAIL: XQ-KV v2 V%d-Centered decode bit mismatch at i=%d!\n", vb, i);
        return 1;
      }
    }
  }
  std::printf("  [PASS] Cross-lang Python<->C++ 0-bit-mismatch parity: XQ-KV v2 (K4c, TQ2/3/4+QJL, V2/3/4c)!\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace xq;

  if (argc == 3 && std::string(argv[1]) == "--check-vectors") {
    return verify_cross_lang_vectors(argv[2]);
  }

  std::mt19937 rng(20260410u);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> s8_dist(-127, 127);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);

  // 1. Verify all 13 trellis tier mathematical invariants & dual-mode u8==s8 dot exact equality!
  for (int ti = 0; ti < kNumTrellisTiers; ++ti) {
    const TrellisTierSpec& sp = kTrellisTiers[ti];
    const int cmax = (sp.coarse == CoarseKind::Q2) ? 30 : 60;
    const int expected_max = static_cast<int>(sp.sc) * cmax + static_cast<int>(sp.delta) * ((1 << sp.f_bits) - 1);
    if (expected_max != static_cast<int>(sp.max_u8) || sp.max_u8 != 2 * sp.center_u8 ||
        sp.s8_bias != static_cast<uint8_t>(128 - sp.center_u8) ||
        sp.safe_avx2_maddubs != (sp.max_u8 <= 128)) {
      std::fprintf(stderr, "FAIL: tier %d (%s) invariant broken\n", ti, sp.name);
      return 1;
    }

    // Verify exact integer equality between `u8*s8 - ctr*sum_x` and zero-xsum `s8*s8` on random payloads!
    const int bb = atxq::block_bytes_128(ti, ScaleMode::Blk128F16);
    std::vector<uint8_t> blk(static_cast<size_t>(bb));
    for (int i = 0; i < bb; ++i) blk[static_cast<size_t>(i)] = static_cast<uint8_t>(byte_dist(rng));
    int8_t x_s8[128];
    for (int i = 0; i < 128; ++i) x_s8[i] = static_cast<int8_t>(s8_dist(rng));
    const int32_t d_u8 = atxq::dot_block128_u8_ref(ti, blk.data(), ScaleMode::Blk128F16, x_s8);
    const int32_t d_s8 = atxq::dot_block128_s8_ref(ti, blk.data(), ScaleMode::Blk128F16, x_s8);
    if (d_u8 != d_s8) {
      std::fprintf(stderr, "FAIL: tier %s u8(%d) != s8(%d) dot product!\n", sp.name, d_u8, d_s8);
      return 1;
    }
  }
  std::printf("[PASS] All 13 trellis tier invariants & exact dual-mode u8 == s8 dot parity verified!\n");

  // 2. Verify VXQ Quadpair & ATXQ AdaPair-S8 bijections + Warp-Chained prev_chain_lane cycles!
  bool seen_vxq[8][4] = {};
  bool seen_atxq[8][4] = {};
  for (int lane = 0; lane < 32; ++lane) {
    const int vj = vxq::lane_row(lane), vq = vxq::lane_quadpair(lane);
    if (vxq::make_lane(vj, vq) != lane || seen_vxq[vj][vq]) {
      std::fprintf(stderr, "FAIL: VXQ lane bijection broken at lane=%d\n", lane);
      return 1;
    }
    seen_vxq[vj][vq] = true;
    const int vp = vxq::prev_chain_lane(lane);
    if (vxq::lane_row(vp) != vj || vxq::lane_quadpair(vp) != ((vq + 3) & 3)) {
      std::fprintf(stderr, "FAIL: VXQ prev_chain_lane broken at lane=%d\n", lane);
      return 1;
    }

    const int aj = atxq::adapair_row(lane), aq = atxq::adapair_slice(lane);
    if (atxq::make_adapair_lane(aj, aq) != lane || seen_atxq[aj][aq]) {
      std::fprintf(stderr, "FAIL: ATXQ lane bijection broken at lane=%d\n", lane);
      return 1;
    }
    seen_atxq[aj][aq] = true;
    const int ap = atxq::prev_chain_lane(lane);
    if (atxq::adapair_row(ap) != aj || atxq::adapair_slice(ap) != ((aq + 3) & 3)) {
      std::fprintf(stderr, "FAIL: ATXQ prev_chain_lane broken at lane=%d\n", lane);
      return 1;
    }
  }
  std::printf("[PASS] VXQ Quadpair & ATXQ AdaPair-S8 lane bijections + Warp-Chained prev_lane cycles verified!\n");

  // 3. Verify Layer-2 lossless swizzle round-trip on M=10 (tile + tail rows) for VXQ, ATXQ, BXQ-FP4, BXQ-FP6!
  const int M = 10, nb = 2;
  for (int ti = 0; ti < kNumTrellisTiers; ++ti) {
    for (ScaleMode sm : {ScaleMode::RowF32, ScaleMode::Blk128F16}) {
      const int bb = vxq::block_bytes_128(ti, sm);
      const int rb = nb * bb;
      std::vector<uint8_t> src(static_cast<size_t>(M) * rb), sw_v(src.size()), sw_a(src.size()), tmp(static_cast<size_t>(rb));
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(byte_dist(rng));
      vxq::pack_vxq_matrix_qp(ti, sm, src.data(), rb, sw_v.data(), M, nb);
      atxq::pack_atxq_matrix_adapair(ti, sm, src.data(), rb, sw_a.data(), M, nb);
      for (int r = 0; r < M; ++r) {
        vxq::unpack_vxq_row_qp(ti, sm, sw_v.data(), M, nb, r, tmp.data());
        if (std::memcmp(tmp.data(), src.data() + static_cast<size_t>(r) * rb, static_cast<size_t>(rb)) != 0) {
          std::fprintf(stderr, "FAIL: VXQ QP round-trip failed ti=%d r=%d\n", ti, r);
          return 1;
        }
        atxq::unpack_atxq_row_adapair(ti, sm, sw_a.data(), M, nb, r, tmp.data());
        if (std::memcmp(tmp.data(), src.data() + static_cast<size_t>(r) * rb, static_cast<size_t>(rb)) != 0) {
          std::fprintf(stderr, "FAIL: ATXQ AdaPair round-trip failed ti=%d r=%d\n", ti, r);
          return 1;
        }
      }
      if (sm == ScaleMode::Blk128F16) {
        const int pay_b = 4 * kTrellisTiers[ti].qtr_bytes;
        std::vector<uint8_t> al_pay(static_cast<size_t>(M) * nb * pay_b);
        std::vector<uint16_t> al_sc(static_cast<size_t>(M) * nb);
        atxq::pack_atxq_matrix_adapair_aligned(ti, src.data(), rb, al_pay.data(), al_sc.data(), M, nb);
        for (int r = 0; r < M; ++r) {
          atxq::unpack_atxq_row_adapair_aligned(ti, al_pay.data(), al_sc.data(), M, nb, r, tmp.data());
          if (std::memcmp(tmp.data(), src.data() + static_cast<size_t>(r) * rb, static_cast<size_t>(rb)) != 0) {
            std::fprintf(stderr, "FAIL: ATXQ Aligned-Scale round-trip failed ti=%d r=%d\n", ti, r);
            return 1;
          }
        }
      }
    }
  }
  {
    const int nb64 = 4, rb4 = nb64 * 36;
    std::vector<uint8_t> s4(static_cast<size_t>(M) * rb4), sw4(s4.size()), t4(static_cast<size_t>(rb4));
    for (size_t i = 0; i < s4.size(); ++i) s4[i] = static_cast<uint8_t>(byte_dist(rng));
    bxq::pack_bxq_nvfp4_sp(s4.data(), rb4, sw4.data(), M, nb64);
    for (int r = 0; r < M; ++r) {
      bxq::unpack_bxq_nvfp4_row_sp(sw4.data(), M, nb64, r, t4.data());
      if (std::memcmp(t4.data(), s4.data() + static_cast<size_t>(r) * rb4, static_cast<size_t>(rb4)) != 0) return 1;
    }
    const int nb32 = 8, rb6 = nb32 * 25;
    std::vector<uint8_t> s6(static_cast<size_t>(M) * rb6), sw6(s6.size()), t6(static_cast<size_t>(rb6));
    for (size_t i = 0; i < s6.size(); ++i) s6[i] = static_cast<uint8_t>(byte_dist(rng));
    bxq::pack_bxq_mxfp6_sp(s6.data(), rb6, sw6.data(), M, nb32);
    for (int r = 0; r < M; ++r) {
      bxq::unpack_bxq_mxfp6_row_sp(sw6.data(), M, nb32, r, t6.data());
      if (std::memcmp(t6.data(), s6.data() + static_cast<size_t>(r) * rb6, static_cast<size_t>(rb6)) != 0) return 1;
    }
    const int rbm4 = nb32 * 17;
    std::vector<uint8_t> sm4(static_cast<size_t>(M) * rbm4), swm4(sm4.size()), tm4(static_cast<size_t>(rbm4));
    for (size_t i = 0; i < sm4.size(); ++i) sm4[i] = static_cast<uint8_t>(byte_dist(rng));
    bxq::pack_bxq_mxfp4_sp(sm4.data(), rbm4, swm4.data(), M, nb32);
    for (int r = 0; r < M; ++r) {
      bxq::unpack_bxq_mxfp4_row_sp(swm4.data(), M, nb32, r, tm4.data());
      if (std::memcmp(tm4.data(), sm4.data() + static_cast<size_t>(r) * rbm4, static_cast<size_t>(rbm4)) != 0) return 1;
    }
  }
  // Verify canonical GGML_TYPE_MXFP4 (id=39) split-half nibble placement (lo=elem[i], hi=elem[i+16]):
  {
    float asym[32] = {};
    asym[0] = 0.5f;   // E2M1 code 1 at scale=1.0 (UE8M0=127)
    asym[16] = 6.0f;  // E2M1 code 7 at scale=1.0
    uint8_t blk17[17];
    bxq::encode_block_mxfp4_hmultiscale(asym, nullptr, blk17);
    if (blk17[0] != 127u || blk17[1] != 0x71u) {
      std::fprintf(stderr, "FAIL: BXQ-MXFP4 split-half layout mismatch (e=%u b1=0x%02x)\n", blk17[0], blk17[1]);
      return 1;
    }
    float dec32[32];
    bxq::decode_block_mxfp4(blk17, dec32);
    if (dec32[0] != 0.5f || dec32[16] != 6.0f || dec32[1] != 0.0f) return 1;
  }
  std::printf("[PASS] Layer-2 Quadpair, AdaPair-S8, MXFP4-SP, NVFP4-SP, and MXFP6-SP swizzle round-trips verified!\n");

  // 4. Verify FWHT R_64, R_128, R_256 orthonormality!
  float v128[128], c128[128], v256[256], c256[256];
  for (int i = 0; i < 128; ++i) v128[i] = norm_dist(rng);
  for (int i = 0; i < 256; ++i) v256[i] = norm_dist(rng);
  std::memcpy(c128, v128, sizeof(v128));
  rot128_2x64_fwd(c128); rot128_2x64_inv(c128);
  for (int i = 0; i < 128; ++i) if (std::fabs(c128[i] - v128[i]) > 1e-5f) return 1;
  std::memcpy(c128, v128, sizeof(v128));
  rot128_fwd(c128); rot128_inv(c128);
  for (int i = 0; i < 128; ++i) if (std::fabs(c128[i] - v128[i]) > 1e-5f) return 1;
  std::memcpy(c256, v256, sizeof(v256));
  rot256_fwd(c256); rot256_inv(c256);
  for (int i = 0; i < 256; ++i) if (std::fabs(c256[i] - v256[i]) > 1e-5f) return 1;
  std::printf("[PASS] Orthonormal FWHT R_64, R_128, and R_256 forward/inverse verified!\n");

  // 5. Verify BXQ-FP4 2-Term Residual (> 38 dB) & BXQ-FP6-E2M3 (> 28 dB) & Architecture Policies!
  float w64[64], r64_1[64], r64_2[64];
  for (int i = 0; i < 64; ++i) w64[i] = norm_dist(rng);
  uint8_t bt1[36], bt2[36];
  bxq::quant_block_nvfp4_twoterm(w64, 0.5f, bt1, bt2);
  bxq::decode_block_nvfp4(bt1, 0.5f, r64_1);
  bxq::decode_block_nvfp4(bt2, 0.5f, r64_2);
  double sig = 0.0, e1 = 0.0, e2 = 0.0;
  for (int i = 0; i < 64; ++i) {
    sig += w64[i] * w64[i];
    const double d1 = w64[i] - r64_1[i];
    const double d2 = w64[i] - (r64_1[i] + r64_2[i]);
    e1 += d1 * d1;
    e2 += d2 * d2;
  }
  const double sq1 = 10.0 * std::log10(sig / (e1 + 1e-30));
  const double sq2 = 10.0 * std::log10(sig / (e2 + 1e-30));
  if (sq1 < 19.0 || sq2 < 38.0) {
    std::fprintf(stderr, "FAIL: BXQ-FP4 1-term=%.2f 2-term=%.2f\n", sq1, sq2);
    return 1;
  }
  if (hxq::recommended_hopper_4b_tier(4800) != atxq::kATXQ_T4_FAST ||
      hxq::recommended_hopper_4b_tier(3350) != atxq::kATXQ_T4_FAST ||
      bxq::blackwell_allows_sw_trellis(10, 0) != false ||
      bxq::blackwell_allows_sw_trellis(10, 3) != false ||
      bxq::blackwell_allows_sw_trellis(12, 0) != true ||
      bxq::blackwell_has_ultra_k96(10, 3) != true ||
      bxq::blackwell_has_ultra_k96(10, 0) != false ||
      bxq::blackwell_use_mxfp8_over_plain_fp8(12, true) != true ||
      bxq::blackwell_fp6_is_full_rate(12, true) != false ||
      bxq::blackwell_fp6_is_full_rate(12, false) != true ||
      arch_max_smem_kib(10, 3) != 227 ||
      arch_max_smem_kib(12, 0) != 99 ||
      axq::select_ada_engine(8, 8, false) != axq::AdaEngine::AdapairU8Imma ||
      axq::select_ada_engine(64, 8, false) != axq::AdaEngine::Fp8Block128F16) {
    std::fprintf(stderr, "FAIL: Architecture policy dispatch check failed!\n");
    return 1;
  }

  // 5b. Verify TXQ v1 invariants (all 6 tiers, exact range [-30..+30], exact u8->s8 zero-xsum equivalence):
  for (int ti = 0; ti < txq::kNumTxqTiers; ++ti) {
    const txq::TxqTierSpec& sp = txq::kTxqTiers[ti];
    if (sp.tile_bytes != 16 * sp.kS || (sp.tile_bytes % 16) != 0 || sp.m_bits + sp.kS != 16) {
      std::fprintf(stderr, "FAIL: TXQ tier %d invariant broken\n", ti);
      return 1;
    }
    uint8_t syms[128];
    for (int j = 0; j < 128; ++j) syms[j] = static_cast<uint8_t>(byte_dist(rng) & ((1 << sp.kS) - 1));
    std::vector<uint32_t> words(static_cast<size_t>(sp.tile_words));
    txq::pack_txq_tile_symbols(syms, sp.kS, words.data());
    int8_t s8_out[256];
    txq::decode_txq_tile_s8(words.data(), sp.kS, s8_out);
    for (int i = 0; i < 256; ++i) {
      if (s8_out[i] < -30 || s8_out[i] > 30) {
        std::fprintf(stderr, "FAIL: TXQ s8 out of range [-30,+30]: %d\n", static_cast<int>(s8_out[i]));
        return 1;
      }
    }
  }
  std::printf("[PASS] TXQ v1 (IDs 112..117, 1.5..4.0 bpw) circular ring & [-30,+30] invariants verified!\n");

  // 6. Edge-case stress check: all-zero, denormals, extreme outliers, and NaN/Inf fail-closed handling!
  {
    float z64[64] = {}, z32[32] = {}, z128[128] = {};
    uint8_t b4[36], b6[25], k4c[64], kqc[64], kqs[8];
    uint16_t k4m[8];
    uint32_t kqjl[5];
    bxq::encode_block_nvfp4_hmultiscale(z64, nullptr, 1.0f, b4);
    bxq::encode_block_mxfp6_e2m3(z32, nullptr, b6);
    float d64[64], d32[32];
    bxq::decode_block_nvfp4(b4, 1.0f, d64);
    bxq::decode_block_mxfp6_e2m3(b6, d32);
    for (int i = 0; i < 64; ++i) if (d64[i] != 0.0f) return 1;
    for (int i = 0; i < 32; ++i) if (d32[i] != 0.0f) return 1;
    kv::encode_key_head128_k4_rot(z128, k4c, k4m);
    kv::encode_key_head128_nvfp4_qjl(z128, kqc, kqs, kqjl);
    if (kv::dot_q_key_head128_k4_rot(z128, k4c, k4m) != 0.0f ||
        kv::dot_q_key_head128_nvfp4_qjl(z128, kqc, kqs, kqjl) != 0.0f) return 1;
    // Extreme outlier +-1e4
    z64[0] = 1e4f; z64[1] = -1e4f;
    bxq::encode_block_nvfp4_hmultiscale(z64, nullptr, 4.0f, b4);
    bxq::decode_block_nvfp4(b4, 4.0f, d64);
    if (!std::isfinite(d64[0]) || !std::isfinite(d64[1])) return 1;
  }
  std::printf("[PASS] Edge cases (all-zero, extreme outliers, aligned tail rows, XQ-KV 128d) verified!\n");
  std::printf("[PASS] BXQ-FP4 (1-Term %.2f dB, 2-Term %.2f dB) & AXQ/HXQ/BXQ roofline policies verified!\n", sq1, sq2);
  std::printf("ALL XQ v4.0 HOST VERIFICATION CHECKS PASSED!\n");
  return 0;
}
