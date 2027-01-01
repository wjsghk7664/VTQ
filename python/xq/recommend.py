# xq/python/xq/recommend.py
"""
40-GPU Silicon Atlas & XQ v4.0 Auto-Recipe Recommender (`python -m xq recommend`).

100% grounded in real-silicon PTX/SASS microbenchmark measurements across 40 distinct NVIDIA GPUs
(`sm_70` Volta through `sm_120a` Blackwell Workstation/Consumer and `sm_103a` B300 Ultra).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclasses.dataclass(frozen=True)
class GpuSpec:
    name: str
    sm_arch: str
    die: str
    segment: str          # "DC" | "WS" | "Consumer"
    sm_count: int
    vram_gb: float
    l2_mib: float
    smem_kib: int
    dram_read_gbs: float
    fp16_f16_tflops: float
    fp16_f32_tflops: float
    fp8_f16_tflops: float
    fp8_f32_tflops: float
    fp6_f32_tflops: float
    mxfp8_tflops: float
    nvfp4_tflops: float
    mxfp4_tflops: float
    int8_tops: float

    @property
    def is_consumer(self) -> bool:
        return self.segment == "Consumer"

    @property
    def vram_gib(self) -> float:
        # Atlas `vram_gb` stores physical decimal GB (bytes / 1e9); convert to binary GiB (bytes / 1024^3).
        return self.vram_gb * (1e9 / float(1024 ** 3))

    @property
    def usable_vram_gib(self) -> float:
        # Reserve practical OS/driver + CUDA context margin (~0.7 GiB on <=16 GiB, ~1.2 GiB on larger GPUs).
        reserve = 0.7 if self.vram_gib <= 16.5 else 1.2
        return max(1.0, self.vram_gib - reserve)

    @property
    def usable_vram_gb(self) -> float:
        return self.usable_vram_gib


# Exact 40-GPU real-silicon corpus (zero estimates, zero extrapolations).
SILICON_ATLAS_40GPU: Tuple[GpuSpec, ...] = (
    GpuSpec("Tesla V100-SXM2-16GB", "sm_70", "GV100", "DC", 80, 16.9, 6.00, 96, 758.7, 27.8, 26.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    GpuSpec("NVIDIA GeForce RTX 2080 Ti", "sm_75", "TU102", "Consumer", 68, 11.4, 5.50, 64, 542.4, 93.6, 47.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 128.0),
    GpuSpec("Tesla T4", "sm_75", "TU104", "DC", 40, 15.7, 4.00, 64, 267.8, 23.9, 23.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 49.0),
    GpuSpec("NVIDIA A100-SXM4-80GB", "sm_80", "GA100", "DC", 108, 85.1, 40.00, 163, 1650.0, 223.9, 203.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 408.1),
    GpuSpec("NVIDIA A100-SXM4-40GB", "sm_80", "GA100", "DC", 108, 42.4, 40.00, 163, 1334.9, 227.6, 196.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 392.2),
    GpuSpec("NVIDIA RTX A6000", "sm_86", "GA102", "WS", 84, 50.9, 6.00, 99, 701.6, 153.1, 153.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 306.1),
    GpuSpec("NVIDIA A40", "sm_86", "GA102", "DC", 84, 50.9, 6.00, 99, 667.5, 148.3, 148.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 296.6),
    GpuSpec("NVIDIA A10", "sm_86", "GA102", "DC", 72, 23.7, 6.00, 99, 515.9, 122.9, 121.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 240.2),
    GpuSpec("NVIDIA RTX A5000", "sm_86", "GA102", "WS", 64, 25.3, 6.00, 99, 710.7, 109.2, 109.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 219.2),
    GpuSpec("NVIDIA RTX A4000", "sm_86", "GA104", "WS", 48, 16.8, 4.00, 99, 408.7, 75.8, 75.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 151.7),
    GpuSpec("NVIDIA GeForce RTX 3090", "sm_86", "GA102", "Consumer", 82, 25.6, 6.00, 99, 887.1, 146.3, 73.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 291.6),
    GpuSpec("NVIDIA GeForce RTX 3080 Ti", "sm_86", "GA102", "Consumer", 80, 12.5, 6.00, 99, 864.1, 136.5, 69.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 273.1),
    GpuSpec("NVIDIA GeForce RTX 3080", "sm_86", "GA102", "Consumer", 68, 10.4, 5.00, 99, 724.9, 118.0, 59.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 236.0),
    GpuSpec("NVIDIA GeForce RTX 3070", "sm_86", "GA104", "Consumer", 46, 8.2, 4.00, 99, 418.0, 82.1, 41.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 164.1),
    GpuSpec("NVIDIA GeForce RTX 3060 Ti", "sm_86", "GA104", "Consumer", 38, 8.2, 3.00, 99, 424.4, 64.0, 32.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 128.0),
    GpuSpec("NVIDIA GeForce RTX 3060", "sm_86", "GA106", "Consumer", 28, 12.9, 2.25, 99, 339.2, 50.5, 25.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 101.0),
    GpuSpec("NVIDIA L40S", "sm_89", "AD102", "DC", 142, 47.7, 96.00, 99, 778.9, 356.4, 349.5, 712.8, 709.3, 0.0, 0.0, 0.0, 0.0, 723.4),
    GpuSpec("NVIDIA RTX 6000 Ada Generation", "sm_89", "AD102", "WS", 142, 50.9, 96.00, 99, 908.6, 356.4, 356.4, 705.9, 716.3, 0.0, 0.0, 0.0, 0.0, 712.8),
    GpuSpec("NVIDIA RTX 5000 Ada Generation", "sm_89", "AD102", "WS", 100, 33.8, 64.00, 99, 545.6, 255.4, 256.4, 509.7, 517.2, 0.0, 0.0, 0.0, 0.0, 512.2),
    GpuSpec("NVIDIA L4", "sm_89", "AD104", "DC", 58, 23.8, 48.00, 99, 269.6, 119.3, 119.3, 236.6, 240.4, 0.0, 0.0, 0.0, 0.0, 239.5),
    GpuSpec("NVIDIA GeForce RTX 4090", "sm_89", "AD102", "Consumer", 128, 25.3, 72.00, 99, 918.6, 324.4, 165.1, 648.9, 330.2, 0.0, 0.0, 0.0, 0.0, 652.1),
    GpuSpec("NVIDIA GeForce RTX 4080 SUPER", "sm_89", "AD103", "Consumer", 80, 16.7, 64.00, 99, 714.0, 185.3, 93.3, 367.4, 186.2, 0.0, 0.0, 0.0, 0.0, 372.4),
    GpuSpec("NVIDIA GeForce RTX 4070 Ti SUPER", "sm_89", "AD103", "Consumer", 66, 16.8, 48.00, 99, 641.9, 176.0, 89.2, 348.4, 178.3, 0.0, 0.0, 0.0, 0.0, 352.0),
    GpuSpec("NVIDIA GeForce RTX 4070 Ti", "sm_89", "AD104", "Consumer", 60, 12.5, 48.00, 99, 490.1, 160.8, 80.8, 318.3, 161.7, 0.0, 0.0, 0.0, 0.0, 321.7),
    GpuSpec("NVIDIA GeForce RTX 4070", "sm_89", "AD104", "Consumer", 46, 12.5, 36.00, 99, 478.8, 114.9, 58.4, 228.7, 116.9, 0.0, 0.0, 0.0, 0.0, 230.9),
    GpuSpec("NVIDIA GeForce RTX 4060 Ti", "sm_89", "AD106", "Consumer", 34, 16.7, 32.00, 99, 280.9, 87.5, 44.1, 174.1, 87.9, 0.0, 0.0, 0.0, 0.0, 174.9),
    GpuSpec("NVIDIA H200", "sm_90a", "GH100", "DC", 132, 150.1, 60.00, 227, 4678.5, 940.2, 930.5, 1880.9, 1844.2, 0.0, 0.0, 0.0, 0.0, 0.0),
    GpuSpec("NVIDIA H100 80GB HBM3", "sm_90a", "GH100", "DC", 132, 85.0, 50.00, 227, 3158.2, 933.1, 923.0, 1861.7, 1826.1, 0.0, 0.0, 0.0, 0.0, 0.0),
    GpuSpec("NVIDIA B200", "sm_100a", "GB100", "DC", 148, 191.5, 126.50, 227, 7470.0, 0.0, 2188.0, 0.0, 3981.2, 0.0, 3981.2, 8023.4, 8497.2, 0.0),
    GpuSpec("NVIDIA B300 SXM6 AC", "sm_103a", "GB102/Ultra", "DC", 148, 287.4, 126.50, 227, 6996.3, 0.0, 2302.6, 0.0, 4569.4, 0.0, 4513.4, 13376.8, 13244.0, 0.0),
    GpuSpec("NVIDIA RTX PRO 6000 Blackwell Server Edition", "sm_120a", "GB202", "WS", 188, 102.0, 128.00, 99, 1623.0, 440.0, 439.5, 873.3, 870.1, 872.2, 870.9, 1747.1, 1746.1, 853.0),
    GpuSpec("NVIDIA RTX PRO 5000 Blackwell", "sm_120a", "GB202", "WS", 110, 50.8, 96.00, 99, 1280.0, 289.4, 288.1, 577.9, 578.7, 577.1, 576.0, 1154.2, 1160.3, 576.6),
    GpuSpec("NVIDIA RTX PRO 4500 Blackwell", "sm_120a", "GB203", "WS", 82, 33.7, 64.00, 99, 845.5, 233.4, 233.6, 469.2, 471.1, 468.6, 461.4, 931.0, 930.5, 469.8),
    GpuSpec("NVIDIA RTX PRO 4000 Blackwell", "sm_120a", "GB203", "WS", 70, 25.2, 48.00, 99, 655.5, 176.2, 175.5, 351.2, 350.6, 350.8, 350.4, 702.0, 701.1, 351.1),
    GpuSpec("NVIDIA GeForce RTX 5090", "sm_120a", "GB202", "Consumer", 170, 33.8, 96.00, 99, 1611.2, 412.8, 206.4, 825.3, 413.3, 412.9, 822.2, 1645.7, 1649.1, 803.8),
    GpuSpec("NVIDIA GeForce RTX 5080", "sm_120a", "GB203", "Consumer", 84, 16.7, 64.00, 99, 1008.5, 242.4, 122.4, 485.0, 244.5, 244.7, 480.3, 970.4, 966.1, 474.4),
    GpuSpec("NVIDIA GeForce RTX 5070 Ti", "sm_120a", "GB203", "Consumer", 70, 16.6, 48.00, 99, 895.2, 201.6, 101.1, 402.1, 201.7, 201.2, 401.7, 806.2, 803.6, 402.1),
    GpuSpec("NVIDIA GeForce RTX 5070", "sm_120a", "GB205", "Consumer", 48, 12.4, 48.00, 99, 651.0, 145.3, 72.7, 290.5, 145.2, 145.4, 290.3, 581.0, 580.5, 282.8),
    GpuSpec("NVIDIA GeForce RTX 5060 Ti", "sm_120a", "GB206", "Consumer", 36, 16.6, 32.00, 99, 441.9, 104.5, 52.9, 211.0, 106.0, 106.0, 209.8, 420.3, 419.7, 210.4),
    GpuSpec("NVIDIA GeForce RTX 5060", "sm_120a", "GB206", "Consumer", 30, 8.1, 24.00, 99, 436.9, 86.3, 43.2, 172.7, 86.4, 86.4, 172.6, 344.9, 344.6, 172.8),
)


@dataclasses.dataclass(frozen=True)
class ModelPreset:
    key: str
    label: str
    params_b: float
    active_params_b: float
    n_layers: int
    n_head_kv: int
    head_dim: int
    is_moe: bool = False
    n_swa_layers: int = 0
    swa_window: int = 0
    global_head_dim: int = 0
    global_n_head_kv: int = 0
    embed_lmh_params_b: float = 0.6
    arch_adapter: str = ""


MODEL_PRESETS: Dict[str, ModelPreset] = {
    "qwen3-8b": ModelPreset("qwen3-8b", "Qwen3-8B (Dense 36L)", 8.19, 8.19, 36, 8, 128, False, 0, 0, 128, 8, 1.24),
    "qwen3-14b": ModelPreset("qwen3-14b", "Qwen3-14B (Dense 40L)", 14.77, 14.77, 40, 8, 128, False, 0, 0, 128, 8, 1.56),
    "qwen3-32b": ModelPreset("qwen3-32b", "Qwen3-32B (Dense 64L)", 32.76, 32.76, 64, 8, 128, False, 0, 0, 128, 8, 1.56),
    "muse-glimmer-30b": ModelPreset("muse-glimmer-30b", "Muse-Glimmer-1.5-30B (39 SWA-2048 + 13 NoPE, GQA 32:2)", 27.86, 27.86, 52, 2, 128, False, 39, 2048, 128, 2, 2.69),
    "gemma4-12b": ModelPreset("gemma4-12b", "Gemma-4-12B-IT (40 SWA D=256 + 8 Global D=512)", 11.91, 11.91, 48, 8, 256, False, 40, 512, 512, 4, 1.00, "gemma4"),
    "gemma4-31b": ModelPreset("gemma4-31b", "Gemma-4-31B-IT (50 SWA D=256 + 10 Global D=512)", 30.70, 30.70, 60, 8, 256, False, 50, 1024, 512, 4, 1.40, "gemma4"),
    "llama3-8b": ModelPreset("llama3-8b", "Llama-3-8B (Dense 32L)", 8.03, 8.03, 32, 8, 128, False, 0, 0, 128, 8, 1.05),
    "llama3-70b": ModelPreset("llama3-70b", "Llama-3-70B (Dense 80L)", 70.55, 70.55, 80, 8, 128, False, 0, 0, 128, 8, 2.10),
    "qwen4-35b-a3b": ModelPreset("qwen4-35b-a3b", "Qwen4-35B-A3B (MoE 40L)", 35.0, 3.0, 40, 4, 256, True, 0, 0, 256, 4, 0.80, "qwen4exp"),
    "qwen3.8-176b-moe": ModelPreset("qwen3.8-176b-moe", "Qwen3.8-176B-A10B (MoE 64L)", 176.0, 10.0, 64, 4, 256, True, 0, 0, 256, 4, 1.60, "qwen4exp"),
}


def resolve_gpu(query: str) -> GpuSpec:
    """Fuzzy-match a GPU model name or SM arch (e.g. 'v100', '3060', '5090', 'pro-6000', 'b300', 'sm_86')."""
    q = query.strip().lower().replace("_", " ").replace("-", " ")
    tokens = [t for t in q.split() if t]
    if not tokens:
        raise ValueError("Empty GPU query")

    # 1. Exact case-insensitive name match
    for g in SILICON_ATLAS_40GPU:
        if g.name.lower() == query.strip().lower():
            return g

    # 2. Substring / token-score match across all 40 GPUs
    best: Optional[GpuSpec] = None
    best_score = -1
    for g in SILICON_ATLAS_40GPU:
        norm = g.name.lower().replace("-", " ")
        if all(t in norm for t in tokens):
            # Prefer exact/shorter match (e.g., '3060' -> RTX 3060 over RTX 3060 Ti; '5070' -> 5070 over 5070 Ti)
            score = 1000 - len(norm)
            if score > best_score:
                best_score = score
                best = g
    if best is not None:
        return best

    # 3. Arch match fallback (`sm_70`, `sm_86`, `sm_120a`, etc.)
    arch_q = query.strip().lower()
    for g in SILICON_ATLAS_40GPU:
        if g.sm_arch.lower() == arch_q:
            return g

    names = ", ".join(g.name for g in SILICON_ATLAS_40GPU[:8])
    raise ValueError(f"Unknown GPU '{query}'. Examples: {names}, ... (40 GPUs total; run with --list-gpus)")


def estimate_kv_gib(model: ModelPreset, ctx: int, kv_mode: str) -> float:
    """Exact KV cache VRAM in GiB matching CUDAXceed `dense_planner.cpp` + `gpu_xq_kv_v2.cuh`."""
    m = kv_mode.lower()
    if m == "xq2":
        bpe = 86.0 / 256.0
    elif m == "xq3":
        bpe = 118.0 / 256.0
    elif m == "xq4":
        bpe = 150.0 / 256.0
    elif m == "int8":
        bpe = 1.03125
    else:
        bpe = 2.0

    n_swa = model.n_swa_layers
    n_glob = model.n_layers - n_swa
    g_hd = model.global_head_dim if model.global_head_dim > 0 else model.head_dim
    g_nkv = model.global_n_head_kv if model.global_n_head_kv > 0 else model.n_head_kv

    swa_rows = (model.swa_window + 512 + 40) if n_swa > 0 else 0
    glob_rows = ctx + 40
    total_bytes = (
        n_swa * swa_rows * 2.0 * (model.n_head_kv * model.head_dim) * bpe
        + n_glob * glob_rows * 2.0 * (g_nkv * g_hd) * bpe
    )
    return total_bytes / (1024.0 ** 3)


def estimate_weight_gib(model: ModelPreset, body_bpw: float, lmh_bpw: float = 4.125) -> float:
    """Exact weight VRAM in GiB (body projections at `body_bpw`, LM head at `lmh_bpw`, embed kept on host/VRAM)."""
    body_b = max(0.1, model.params_b - model.embed_lmh_params_b)
    # In CUDAXceed Dense, token_embd stays in host RAM while output_head is in VRAM (~half of embed_lmh_params_b).
    lmh_b = 0.5 * model.embed_lmh_params_b
    bytes_total = (body_b * 1e9 * (body_bpw / 8.0)) + (lmh_b * 1e9 * (lmh_bpw / 8.0))
    return bytes_total / (1024.0 ** 3)


def _arch_codec_candidates(gpu: GpuSpec, use_stream_converter: bool) -> List[Tuple[str, str, float, str]]:
    """
    Returns ordered list of `(recipe_id, codec_label, effective_bpw, hardware_note)` from highest quality
    down to ultra-compact 2.125 bpw, tailored to the GPU's measured Silicon Atlas laws.
    """
    a = gpu.sm_arch
    if use_stream_converter:
        # Streaming converter (`--mode moe-stream`) supports native VXQ/ATXQ tiers across MoE & Gemma-4.
        if a in ("sm_100a", "sm_103a"):
            hw_tag = "BXQ-FP4 Ultra K=96 (13.38 PFLOPS!)" if a == "sm_103a" else "BXQ-MXFP4 (+5.9% TDP headroom)"
            return [
                ("bxq_mxfp8", "MXFP8 blk32 UE8M0 (tcgen05 2CTA)", 8.25, "Lossless FP8 on Blackwell DC"),
                ("bxq_fp4", f"{hw_tag} (HW-Native)", 4.50, "Native FP4 Tensor Core; sw_trellis=False"),
                ("atxq_t2", "ATXQ_T2.0 Streaming (2.125 bpw)", 2.125, "Streaming 1-layer RAM footprint + INT8 IMMA"),
            ]
        if a == "sm_120a":
            if gpu.is_consumer:
                return [
                    ("bxq_mxfp8", "MXFP8 blk32 UE8M0 (2.00x free GeForce hack!)", 8.25, "2.00x plain FP8 accF32; NEVER use 0.50x-fused FP6 on GeForce"),
                    ("bxq_fp4", "BXQ-FP4 NVFP4/MXFP4 (1.00x unthrottled)", 4.50, "1.00x FP4 TC (4,088 F/SM/c)"),
                    ("atxq_t4f", "ATXQ_T4F Streaming (4.125 bpw, 1.00x INT8 IMMA)", 4.125, "Zero-overhead AdaPair-S8"),
                    ("atxq_t2", "ATXQ_T2.0 Streaming (2.125 bpw, 1.00x INT8 IMMA)", 2.125, "Streaming 1-layer RAM footprint + INT8 IMMA"),
                ]
            return [
                ("bxq_mxfp8", "MXFP8 blk32 UE8M0 (1.00x WS)", 8.25, "RTX PRO full 1.00x all 11 TC modes"),
                ("bxq_fp6", "BXQ-FP6 E2M3 (6.25 bpw, 1.00x WS!)", 6.25, "Unthrottled 1.00x FP6 on RTX PRO WS"),
                ("bxq_fp4", "BXQ-FP4 NVFP4 (4.50 bpw, 1.00x WS)", 4.50, "1.00x FP4 TC"),
                ("atxq_t4f", "ATXQ_T4F Streaming (4.125 bpw)", 4.125, "AdaPair-S8 INT8 IMMA"),
                ("atxq_t2", "ATXQ_T2.0 Streaming (2.125 bpw)", 2.125, "Streaming 1-layer RAM footprint + INT8 IMMA"),
            ]
        if a == "sm_70":
            return [
                ("vxq_t4f", "VXQ_T4F Streaming (4.125 bpw Volta Quadpair)", 4.125, "0x6000 HMMA, 0 B weight SMEM"),
                ("vxq_t2", "VXQ_T2.0 Streaming (2.125 bpw Volta Quadpair)", 2.125, "Streaming 1-layer RAM footprint + 0x6000 HMMA"),
            ]
        f_note = "1.00x INT8 IMMA"
        if a == "sm_89":
            f_note = "Consumer FP8 accF16 = 2.00x accF32!" if gpu.is_consumer else "WS/DC full 1.00x FP8 accF32"
        elif a in ("sm_80", "sm_86"):
            f_note = "1.00x INT8 IMMA (4x consumer FP16 accF32!)" if gpu.is_consumer else "Full 1.00x accF32 & INT8 IMMA"
        elif a == "sm_90a":
            f_note = "227 KiB SMEM, 2.19 INT32 op/wt"
        elif a == "sm_75":
            f_note = "64 KiB SMEM; dp4a R=1"
        return [
            ("atxq_t4f", "ATXQ_T4F Streaming (4.125 bpw AdaPair-S8)", 4.125, f_note),
            ("atxq_t2", "ATXQ_T2.0 Streaming (2.125 bpw AdaPair-S8)", 2.125, f"Streaming 1-layer RAM footprint; {f_note}"),
        ]

    if a in ("sm_100a", "sm_103a"):
        hw_tag = "BXQ-FP4 Ultra K=96 (13.38 PFLOPS!)" if a == "sm_103a" else "BXQ-MXFP4 (+5.9% TDP headroom)"
        return [
            ("bxq_mxfp8", "MXFP8 blk32 UE8M0 (tcgen05 2CTA)", 8.25, "Lossless FP8 on Blackwell DC"),
            ("bxq_fp4", f"{hw_tag} (HW-Native)", 4.50, "Native FP4 Tensor Core; sw_trellis=False"),
            ("v4_b2_atxq", "ATXQ v4.0 Mixed 2.25 bpw (Ultra-Compact Fallback)", 2.25, "Extreme VRAM fit only"),
        ]
    if a == "sm_120a":
        if gpu.is_consumer:
            return [
                ("bxq_mxfp8", "MXFP8 blk32 UE8M0 (2.00x free GeForce hack!)", 8.25, "2.00x plain FP8 accF32; NEVER use 0.50x-fused FP6 on GeForce"),
                ("bxq_fp4", "BXQ-FP4 NVFP4/MXFP4 (1.00x unthrottled)", 4.50, "1.00x FP4 TC (4,088 F/SM/c)"),
                ("atxq_t4f", "ATXQ_T4F (4.125 bpw, 1.00x INT8 IMMA)", 4.125, "Zero-overhead AdaPair-S8"),
                ("v4_b2_atxq", "XQ-Forge v4.0 144-Group Mixed ATXQ (2.25 bpw)", 2.25, "4xL Fisher-optimal fused + 1.00x INT8 IMMA"),
                ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad pure-INT8 IMMA"),
            ]
        return [
            ("bxq_mxfp8", "MXFP8 blk32 UE8M0 (1.00x WS)", 8.25, "RTX PRO full 1.00x all 11 TC modes"),
            ("bxq_fp6", "BXQ-FP6 E2M3 (6.25 bpw, 1.00x WS!)", 6.25, "Unthrottled 1.00x FP6 on RTX PRO WS"),
            ("bxq_fp4", "BXQ-FP4 NVFP4 (4.50 bpw, 1.00x WS)", 4.50, "1.00x FP4 TC"),
            ("atxq_t4f", "ATXQ_T4F (4.125 bpw)", 4.125, "AdaPair-S8 INT8 IMMA"),
            ("v4_b2_atxq", "XQ-Forge v4.0 144-Group Mixed ATXQ (2.25 bpw)", 2.25, "4xL Fisher-optimal fused"),
            ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad pure-INT8 IMMA"),
        ]
    if a == "sm_90a":
        return [
            ("hxq_t4f", "HXQ v2 (ATXQ_T4F + TMA WGMMA FP8)", 4.125, "227 KiB SMEM, 2.19 INT32 op/wt"),
            ("v4_b2_atxq", "XQ-Forge v4.0 144-Group Mixed ATXQ (2.25 bpw)", 2.25, "4xL Fisher-optimal fused"),
            ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad"),
        ]
    if a == "sm_89":
        f_note = "Consumer FP8 accF16 = 2.00x accF32!" if gpu.is_consumer else "WS/DC full 1.00x FP8 accF32"
        return [
            ("atxq_t4f", "AXQ v1 (ATXQ_T4F + Block-128 FP8 Prefill)", 4.125, f_note),
            ("v4_b2_atxq", "XQ-Forge v4.0 144-Group Mixed ATXQ (2.25 bpw)", 2.25, f"4xL Fisher-optimal fused; {f_note}"),
            ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad pure-INT8 IMMA"),
        ]
    if a in ("sm_80", "sm_86"):
        f_note = "1.00x INT8 IMMA (4x consumer FP16 accF32!)" if gpu.is_consumer else "Full 1.00x accF32 & INT8 IMMA"
        return [
            ("atxq_t4f", "ATXQ_T4F (4.125 bpw AdaPair-S8)", 4.125, f_note),
            ("v4_b2_atxq", "XQ-Forge v4.0 144-Group Mixed ATXQ (2.25 bpw)", 2.25, f"4xL Fisher-optimal fused; {f_note}"),
            ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad pure-INT8 IMMA"),
        ]
    if a == "sm_75":
        return [
            ("atxq_t4f", "ATXQ_T4F (4.125 bpw, Turing dp4a R=1)", 4.125, "64 KiB SMEM; dp4a R=1"),
            ("v4_b2_atxq", "XQ-Forge v4.0 144-Group Mixed ATXQ (2.25 bpw)", 2.25, "4xL Fisher-optimal fused"),
            ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad"),
        ]
    # sm_70 Volta (V100)
    return [
        ("vxq_t4f", "VXQ_T4F (4.125 bpw Volta Quadpair)", 4.125, "0x6000 HMMA, 0 B weight SMEM"),
        ("v4_b2", "XQ-Forge v4.0 144-Group Mixed VXQ (2.25 bpw)", 2.25, "4xL Fisher-optimal fused + 0x6000 HMMA"),
        ("v4_a2", "XQ-Forge v4.0 Uniform VXQ_T2.0 (2.125 bpw)", 2.125, "Uniform 2.125 bpw + VXQ_T4F LMH"),
        ("v4_c2", "XQ-Forge v4.0 Mixed TXQ 16x16 (2.125 bpw)", 2.125, "0 OutHad pure-INT8"),
    ]


@dataclasses.dataclass(frozen=True)
class Recommendation:
    gpu: GpuSpec
    num_gpus: int
    model: ModelPreset
    ctx: int
    workload: str
    recipe_id: str
    codec_label: str
    body_bpw: float
    kv_mode: str
    weight_gib: float
    kv_gib: float
    workspace_gib: float
    total_vram_gib: float
    usable_vram_gib: float
    fits_full_vram: bool
    parallel_mode: str
    silicon_law_note: str
    quantize_cmd: str
    run_cmd: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpu": dataclasses.asdict(self.gpu),
            "num_gpus": self.num_gpus,
            "model": dataclasses.asdict(self.model),
            "ctx": self.ctx,
            "workload": self.workload,
            "recipe_id": self.recipe_id,
            "codec_label": self.codec_label,
            "body_bpw": self.body_bpw,
            "kv_mode": self.kv_mode,
            "vram_gib": {
                "weights": round(self.weight_gib, 3),
                "kv_cache": round(self.kv_gib, 3),
                "workspace": round(self.workspace_gib, 3),
                "total": round(self.total_vram_gib, 3),
                "usable_budget": round(self.usable_vram_gib, 3),
                "fits_full_vram": self.fits_full_vram,
            },
            "parallel_mode": self.parallel_mode,
            "silicon_law_note": self.silicon_law_note,
            "quantize_cmd": self.quantize_cmd,
            "run_cmd": self.run_cmd,
        }


def recommend_recipe(
    gpu_query: str,
    *,
    model_preset: Optional[str] = None,
    params_b: Optional[float] = None,
    n_layers: int = 36,
    n_head_kv: int = 8,
    head_dim: int = 128,
    is_moe: bool = False,
    ctx: int = 8192,
    num_gpus: int = 1,
    workload: str = "balanced",
) -> Recommendation:
    gpu = resolve_gpu(gpu_query)
    if num_gpus < 1:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
    if ctx < 128:
        raise ValueError(f"ctx must be >= 128, got {ctx}")

    if model_preset:
        pk = model_preset.strip().lower()
        if pk not in MODEL_PRESETS:
            raise ValueError(f"Unknown model preset '{model_preset}'. Available: {', '.join(sorted(MODEL_PRESETS))}")
        model = MODEL_PRESETS[pk]
    else:
        pb = float(params_b if params_b is not None else 8.0)
        model = ModelPreset(
            key=f"custom-{pb:g}b",
            label=f"Custom {pb:g}B ({'MoE' if is_moe else 'Dense'} {n_layers}L, D={head_dim})",
            params_b=pb,
            active_params_b=pb * (0.15 if is_moe else 1.0),
            n_layers=int(n_layers),
            n_head_kv=int(n_head_kv),
            head_dim=int(head_dim),
            is_moe=bool(is_moe),
            embed_lmh_params_b=min(pb * 0.15, 1.6),
        )

    usable_total = gpu.usable_vram_gib * float(num_gpus)
    workspace_gib = (0.35 + (0.05 if num_gpus > 1 else 0.0)) * float(num_gpus)
    use_stream_converter = model.is_moe or (model.arch_adapter == "gemma4")
    cands = _arch_codec_candidates(gpu, use_stream_converter)

    wl = workload.strip().lower()
    xq_kv_supported = (not model.is_moe) and (model.head_dim in (128, 256, 512)) and (
        model.global_head_dim in (0, 128, 256, 512)
    )
    if wl == "longctx" and xq_kv_supported:
        kv_order = ["xq3", "xq4", "xq2", "int8", "f16"]
    elif wl == "ultra-compact":
        kv_order = ["xq3", "xq2", "xq4", "int8", "f16"] if xq_kv_supported else ["int8", "f16"]
    else:
        kv_order = ["f16", "int8", "xq4", "xq3", "xq2"] if xq_kv_supported else ["f16", "int8"]

    if wl == "ultra-compact":
        # Prefer compact 2.125-2.25 bpw recipes first
        cands = sorted(cands, key=lambda c: c[2])

    chosen = None
    for recipe_id, codec_label, bpw, note in cands:
        w_gib = estimate_weight_gib(model, bpw)
        for kvm in kv_order:
            kv_gib = estimate_kv_gib(model, ctx, kvm)
            tot = w_gib + kv_gib + workspace_gib
            if tot <= usable_total:
                chosen = (recipe_id, codec_label, bpw, note, kvm, w_gib, kv_gib, tot, True)
                break
        if chosen is not None:
            break

    if chosen is None:
        # Does not fit in full VRAM even at ultra-compact -> recommend most compact + 3-way hybrid CPU/DMA offload
        recipe_id, codec_label, bpw, note = min(cands, key=lambda c: c[2])
        kvm = "xq3" if xq_kv_supported else "int8"
        w_gib = estimate_weight_gib(model, bpw)
        kv_gib = estimate_kv_gib(model, ctx, kvm)
        tot = w_gib + kv_gib + workspace_gib
        chosen = (recipe_id, codec_label, bpw, note + " | Exceeds VRAM -> CUDAXceed 3-Way Hybrid VRAM+DMA+AVX2 Offload", kvm, w_gib, kv_gib, tot, False)

    recipe_id, codec_label, bpw, note, kvm, w_gib, kv_gib, tot, fits = chosen
    if num_gpus == 1:
        pmode = "single-gpu" if fits else "single-gpu-hybrid-offload"
        dev_flag = "--device 0"
    elif num_gpus in (2, 4) and fits:
        pmode = f"tp={num_gpus}"
        dev_flag = f"--devices {','.join(str(i) for i in range(num_gpus))} --tp {num_gpus}"
    else:
        pmode = f"pp={num_gpus}"
        dev_flag = f"--devices {','.join(str(i) for i in range(num_gpus))} --pp"

    stream_tier_map = {
        "vxq_t4f": "VXQ_T4F",
        "vxq_t2": "VXQ_T2",
        "v4_a2": "VXQ_T2",
        "atxq_t4f": "ATXQ_T4F",
        "hxq_t4f": "ATXQ_T4F",
        "atxq_t2": "ATXQ_T2",
    }
    kv_flag = f"--kv-mode {kvm}"
    if use_stream_converter:
        arch_flag = f" --arch {model.arch_adapter}" if model.arch_adapter else ""
        out_dir_name = f"out_{recipe_id}"
        if w_gib > 30.0:
            shard_path = (
                f"./{out_dir_name}/$(python3 -c \"import json; "
                f"print(json.load(open('./{out_dir_name}/vtq_manifest.json'))['shards'][0])\")"
            )
        else:
            shard_path = f"./{out_dir_name}/{out_dir_name}.gguf"
        if recipe_id in stream_tier_map:
            q_cmd = (
                f"python -m xq quantize <HF_MODEL_DIR> -o ./{out_dir_name} "
                f"--mode moe-stream{arch_flag} --tier {stream_tier_map[recipe_id]}"
            )
        else:
            q_cmd = (
                f"# Hardware-native {recipe_id.upper()} checkpoint "
                f"(or streaming fallback: python -m xq quantize <HF_MODEL_DIR> -o ./{out_dir_name} "
                f"--mode moe-stream{arch_flag} --tier ATXQ_T4F)"
            )
        if model.is_moe:
            r_cmd = f"vx serve {shard_path} --stages auto"
        else:
            r_cmd = f"vx dense run {shard_path} {dev_flag} --ctx {ctx} {kv_flag}"
    else:
        if recipe_id == "bxq_mxfp8":
            out_file = f"model_{recipe_id}.gguf"
            q_cmd = f"python -m xq quantize <HF_MODEL_DIR> -o {out_file} --recipe bxq_mxfp8 --data-free"
            r_cmd = f"vx dense run {out_file} {dev_flag} --ctx {ctx} {kv_flag}"
        else:
            mode_arg = (
                f"--recipe {recipe_id}"
                if recipe_id in ("v4_a2", "v4_b2", "v4_b2_atxq", "v4_c2", "vxq_t4f", "atxq_t4f", "atxq_t2", "txq_t2")
                else ("--recipe atxq_t4f" if recipe_id == "hxq_t4f" else "")
            )
            if mode_arg:
                out_file = f"model_{recipe_id}.gguf"
                q_cmd = f"python -m xq quantize <HF_MODEL_DIR> -o {out_file} {mode_arg}"
                r_cmd = f"vx dense run {out_file} {dev_flag} --ctx {ctx} {kv_flag}"
            else:
                out_file = f"model_{recipe_id}_atxq_t4f.gguf"
                q_cmd = (
                    f"# Hardware-native {recipe_id.upper()} checkpoint "
                    f"(or sub-4b fallback: python -m xq quantize <HF_MODEL_DIR> -o {out_file} --recipe atxq_t4f)"
                )
                r_cmd = f"vx dense run {out_file} {dev_flag} --ctx {ctx} {kv_flag}"

    return Recommendation(
        gpu=gpu,
        num_gpus=num_gpus,
        model=model,
        ctx=ctx,
        workload=wl,
        recipe_id=recipe_id,
        codec_label=codec_label,
        body_bpw=bpw,
        kv_mode=kvm,
        weight_gib=w_gib,
        kv_gib=kv_gib,
        workspace_gib=workspace_gib,
        total_vram_gib=tot,
        usable_vram_gib=usable_total,
        fits_full_vram=fits,
        parallel_mode=pmode,
        silicon_law_note=note,
        quantize_cmd=q_cmd,
        run_cmd=r_cmd,
    )


def format_recommendation(rec: Recommendation) -> str:
    g = rec.gpu
    fit_str = "YES (100% Full-VRAM)" if rec.fits_full_vram else "NO (Hybrid VRAM+DMA+AVX2 Offload)"
    lines = [
        "=" * 78,
        f" XQ v4.0 Silicon-Atlas Recipe Recommendation ({g.name} x{rec.num_gpus})",
        "=" * 78,
        f" Target Silicon : {g.name} ({g.sm_arch}, {g.die}, {g.segment}) | {g.sm_count} SMs | {g.vram_gib:.1f} GiB ({g.vram_gb:.1f} GB) | L2 {g.l2_mib:.2f} MiB | SMEM {g.smem_kib} KiB | {g.dram_read_gbs:.1f} GB/s",
        f" Model / Ctx    : {rec.model.label} | ctx={rec.ctx} | workload={rec.workload}",
        f" Weight Recipe  : {rec.recipe_id} -> {rec.codec_label} ({rec.body_bpw:.3f} bpw)",
        f" KV Cache Mode  : --kv-mode {rec.kv_mode} ({rec.kv_gib:.2f} GiB at ctx={rec.ctx})",
        f" VRAM Budget    : Weights {rec.weight_gib:.2f} + KV {rec.kv_gib:.2f} + WS {rec.workspace_gib:.2f} = {rec.total_vram_gib:.2f} / {rec.usable_vram_gib:.2f} GiB | Full-VRAM: {fit_str}",
        f" Execution Mode : {rec.parallel_mode}",
        f" Silicon Note   : {rec.silicon_law_note}",
        "-" * 78,
        f" 1) Quantize    : {rec.quantize_cmd}",
        f" 2) Run         : {rec.run_cmd}",
        "=" * 78,
    ]
    return "\n".join(lines)
