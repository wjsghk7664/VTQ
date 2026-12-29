#pragma once
// xq/include/xq/xq.h
// XQ (Xceed Quantization) Master Umbrella Header (v4.0 — 100% wire-compatible with v2.2 / v3.0).
//
// Architecture-Specialized Codec Family (40-GPU Real-Silicon Atlas Mapped + Shared XQ-Forge v4.0 Engine):
//   - VXQ v1 (`xq/vxq_v1.h`): Legacy VTQ 1.0 (Volta sm_70 CCE8, GGUF 64..69, 100% backward compatible)
//   - VXQ v2 (`xq/vxq.h`)   : Volta sm_70 Dual-Issue 0-rotr Q2/Q4 Warp-Chained Quadpair (0.5..6.0 bpw + T4-Fast,
//                             0 LUT, 0 B weight SMEM, 0 xsum 0x6000 Direct-HMMA, R_64/R_128 WHT)
//   - ATXQ   (`xq/atxq.h`)  : Turing/Ampere (sm_75/80/86), Ada M<=16, Hopper/Blackwell Sub-4, & CPU (AVX2/VNNI/NEON)
//                             0-rotr Q2/Q4 Warp-Chained AdaPair-S8 (0 B SMEM, exact-int u8 & 0-xsum s8, 11/13 AVX2-safe;
//                             1.00x unthrottled INT8 IMMA across all Consumer GeForce & DC/WS GPUs!)
//   - TXQ v1 (`xq/txq.h`)   : Ultra-Low-Bit (1.5..4.0 bpw, GGUF 112..117) Edge-Indexed W=16 Tail-Biting Pure-INT8 IH4
//                             [16x16] tiles on 1D R_128 (0 Output Hadamard, 0 FP16 ALU, exact [16x32] INT8 IMMA!)
//   - AXQ    (`xq/axq.h`)   : Ada Lovelace (sm_89) Dual-8 (AdaPair-S8/TXQ + Consumer FP8 accF16 2.00x / DC-WS FP8 accF32)
//   - HXQ    (`xq/axq.h`)   : Hopper (sm_90a) H100 (50 MiB L2) / H200 (60 MiB L2, 4.68 TB/s) WGMMA FP8 & RS policy
//   - BXQ    (`xq/bxq.h`)   : Blackwell DC B200 (`sm_100a`), Blackwell Ultra B300 (`sm_103a`, Ultra K=96 FP4 & 2x EX2),
//                             & Blackwell Workstation/GeForce (`sm_120a`: Consumer MXFP8 2.00x free speedup + FP6 fuse guard)
//   - XQ-KV  (`xq/xq_kv.h`) : Asymmetric & Mean-Centered Spherical KV Cache (XQ-KV v2 2/3/4-bit + NVFP4/QJL, Exact Q)
//
// Copyright 2026 XQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "xq/xq_common.h"
#include "xq/vxq_v1.h"
#include "xq/vxq.h"
#include "xq/atxq.h"
#include "xq/txq.h"
#include "xq/axq.h"
#include "xq/bxq.h"
#include "xq/xq_kv.h"

namespace xq {

inline constexpr int kXQVersionMajor = 4;
inline constexpr int kXQVersionMinor = 0;

enum class SiliconTier : uint8_t {
  Datacenter  = 0,  // Full 1.00x accF32 / FP6 / FP8 / HBM (V100, T4, A100, A40, A10, L40S, L4, H100, H200, B200, B300)
  Workstation = 1,  // Full 1.00x accF32 / FP6 / FP8 (RTX A6000..A4000, RTX 6000/5000 Ada, RTX PRO 6000..4000)
  Consumer    = 2,  // 0.50x accF32 fuse across 4 gens (2080 Ti, 3060..3090, 4060 Ti..4090, 5060..5090); INT8/MXFP8/FP4 1.00x!
};

enum class ArchFamily : uint8_t {
  CPU            = 0,  // x86 AVX2 / VNNI / AVX-512 / ARM NEON -> ATXQ v2 / TXQ v1 (u8 vpmaddubsw / s8 sdot)
  Volta          = 1,  // sm_70                                -> VXQ v2.1 (Q2/Q4 0x6000) / TXQ v1 / VXQ v1
  Turing         = 2,  // sm_75                                -> ATXQ v2 / TXQ v1 (unthrottled INT8 IMMA)
  Ampere         = 3,  // sm_80 / sm_86 / sm_87                -> ATXQ v2 / TXQ v1 (unthrottled INT8 IMMA)
  Ada            = 4,  // sm_89                                -> AXQ Dual-8 (ATXQ/TXQ + FP8 accF16 Cons / accF32 WS-DC)
  Hopper         = 5,  // sm_90a                               -> HXQ v2 (H100/H200 WGMMA FP8 / RS-ATXQ)
  Blackwell      = 6,  // sm_100a (B200) / sm_120a (PRO/50xx)  -> BXQ (NVFP4/MXFP4/MXFP8/FP6-WS) + sm_120a Sub-4 ATXQ/TXQ
  BlackwellUltra = 7,  // sm_103a (B300 Ultra)                 -> BXQ Ultra K=96 NVFP4/MXFP4 (13.38 PFLOPS) + 2x MUFU.EX2
  Rubin          = 8,  // sm_130+                              -> BXQ / Next-Gen Native MX-FP
};

XQ_HD constexpr ArchFamily detect_arch_family(int cc_major, int cc_minor) {
  const int cc = cc_major * 10 + cc_minor;
  if (cc == 70) return ArchFamily::Volta;
  if (cc == 75) return ArchFamily::Turing;
  if (cc == 80 || cc == 86 || cc == 87) return ArchFamily::Ampere;
  if (cc == 89) return ArchFamily::Ada;
  if (cc == 90) return ArchFamily::Hopper;
  if (cc == 103) return ArchFamily::BlackwellUltra;
  if (cc >= 100 && cc < 130) return ArchFamily::Blackwell;
  if (cc >= 130) return ArchFamily::Rubin;
  return ArchFamily::CPU;
}

// Verified SMEM opt-in ceiling from 40-GPU Real-Silicon Atlas (Law 6):
XQ_HD constexpr int arch_max_smem_kib(int cc_major, int cc_minor) {
  const int cc = cc_major * 10 + cc_minor;
  if (cc == 70) return 96;
  if (cc == 75) return 64;
  if (cc == 80) return 163;
  if (cc == 86 || cc == 89 || cc >= 120) return 99;
  if (cc == 90 || cc == 100 || cc == 103) return 227;
  return 64;
}

XQ_HD constexpr const char* recommended_codec_family(ArchFamily arch, int target_bpw_x2,
                                                     int cc_major = 0, int hbm_bw_gbps = 0,
                                                     SiliconTier tier = SiliconTier::Datacenter) {
  switch (arch) {
    case ArchFamily::Volta:
      return (target_bpw_x2 <= 6) ? "TXQ (1D-0OutHad) / VXQ" : "VXQ";
    case ArchFamily::Turing:
    case ArchFamily::Ampere:
    case ArchFamily::CPU:
      return (target_bpw_x2 <= 6) ? "TXQ (1D-INT8-IMMA) / ATXQ" : "ATXQ";
    case ArchFamily::Ada:
      if (target_bpw_x2 >= 14) return (tier == SiliconTier::Consumer) ? "AXQ-FP8-accF16 (2.00x)" : "AXQ-FP8-accF32";
      if (target_bpw_x2 <= 6) return "TXQ (1D-INT8-IMMA) / AXQ";
      return (target_bpw_x2 >= 9) ? "AXQ/BXQ-FP4" : "AXQ/ATXQ";
    case ArchFamily::Hopper:
      return (target_bpw_x2 >= 14) ? "HXQ-WGMMA-FP8" : (hbm_bw_gbps >= 4000 ? "HXQ/ATXQ-Q2" : "HXQ/ATXQ");
    case ArchFamily::BlackwellUltra:
      return "BXQ-Ultra (NVFP4/MXFP4 K=96, 13.38 PFLOPS)";
    case ArchFamily::Blackwell:
    case ArchFamily::Rubin:
      if (cc_major == 10 || cc_major >= 13) return "BXQ (NVFP4/MXFP4-TDP / MXFP6 / MXFP8)";
      if (target_bpw_x2 >= 14) return "BXQ-MXFP8 (accF32 2.00x on GeForce!)";
      if (target_bpw_x2 >= 11) return (tier == SiliconTier::Consumer) ? "BXQ-MXFP8 (FP6 is 0.50x on GeForce)" : "BXQ-FP6-E2M3 (1.00x WS)";
      if (target_bpw_x2 >= 8)  return "BXQ (NVFP4-HMS / MXFP4)";
      return (target_bpw_x2 <= 6) ? "TXQ (1D-INT8-IMMA, 0 OutHad)" : "BXQ-Sub4 (ATXQ+0x4C00)";
  }
  return "ATXQ";
}

}  // namespace xq
