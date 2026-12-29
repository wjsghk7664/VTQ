# xq/python/xq/forge/pipeline.py
"""
XQ-Forge v4.0 One-Click End-to-End Quantization Pipeline (`python -m xq quantize`).

Directly converts HuggingFace Safetensors checkpoints into production CUDAXceed GGUF v3 files
with ZERO `llama.cpp` dependency:

  1. Dense Mode (`--mode dense`, default):
     - Calibrated GPU XQ-Forge v4.0 (PyTorch + CUDA + `libxq_enc.so`):
       * Multi-domain calibration (`--calib-tokens-npz` / `--calib-text-file` / built-in EN+Code+Math+KO corpus)
       * Empirical Two-Sided Diagonal Fisher & Rate-Distortion Profiler (`F_out` + `X_rms`)
       * `4*L` Engine-Fused Fisher-Optimal Mixed-Bit Allocation (`144` groups on 36L, `160` on 40L -> 0 extra launches)
       * Asymmetric GPTAQ (`asym_alpha=0.25`) + Reverse-Cholesky Batched Step-4 Beam-32 LA-6 (`libxq_enc.so`)
       * Fixed-RH Exact-Convex Monotonic Block-Coordinate Descent (BCD) + Exact Joint Block-Scale Hessian Healing
       * Dual-GPU parallel projection quantization (`--gpus 0,1`) for stateless VXQ/ATXQ
       * Optional Proximal E2E Forward-KL Healing (`--e2e-heal-steps N`)
       * Direct GGUF v3 export with full `{arch}.*`, `tokenizer.ggml.*`, and `xq.*` metadata
     - Zero-PyTorch Data-Free Streaming Fallback (`--data-free`, or automatic when CUDA/PyTorch unavailable):
       * Streams 1 layer at a time via `SafetensorsIndex` and encodes via `libxq_enc.so` or pure-NumPy `xq.codecs`

  2. Streaming MoE Mode (`--mode moe-stream`):
     - Delegates directly to the 1-layer streaming HF Safetensors -> GGUF v3 MoE converter
       with native XQ v4.0 (`VXQ` IDs 80..92, `ATXQ` IDs 96..108) and legacy VTQ 1.1 (`64..69`) support.

Copyright 2026 XQ Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .. import codecs as xq_codecs
from .allocator import (
    LayerCandidate,
    allocate_fused_group_budget,
    allocate_mixed_precision_budget,
    build_144_engine_fused_groups,
    make_fisher_row_weights as make_fisher_row_weights_np,
)

# Ensure sibling `tools/` and `python/` directories are importable cleanly:
_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOOLS_DIR = _REPO_ROOT / "tools"
_PY_DIR = _REPO_ROOT / "python"
for _p in (str(_TOOLS_DIR), str(_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vtq_hf_common import (  # noqa: E402
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    SafetensorsIndex,
    load_hf_tokenizer_kvs,
    quantize_q8_0,
    write_gguf_shard_streaming,
    f32_to_bf16_u16,
)
from vtq_mixed_alloc import (  # noqa: E402
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    calc_tensor_nbytes,
    ggml_type_name,
)


# ==============================================================================
# Canonical Recipe Registry
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class DenseRecipe:
    name: str
    family: str             # "vxq" | "atxq" | "txq"
    mixed: bool
    default_tier: int       # tier_idx (0..12) for vxq/atxq, or kS (3..8) for txq
    default_bpw: float
    min_tier: int
    max_tier: int
    default_lmhead: str     # "vxq4f" | "atxq4f" | "txq4" | "q8_0" | "none"
    description: str


DENSE_RECIPES: Dict[str, DenseRecipe] = {
    "v4_a2": DenseRecipe(
        "v4_a2", "vxq", False, 3, 2.125, 3, 3, "vxq4f",
        "Uniform VXQ_T2.0 (2.125 bpw) + VXQ_T4F LMHead [Volta/Universal ultra-compact]",
    ),
    "v4_b2": DenseRecipe(
        "v4_b2", "vxq", True, 3, 2.25, 3, 12, "vxq4f",
        "4*L Engine-Fused Fisher-Optimal Mixed VXQ (2.25 bpw, 0 extra launches) + VXQ_T4F LMHead [Flagship Quality/VRAM]",
    ),
    "v4_b2_atxq": DenseRecipe(
        "v4_b2_atxq", "atxq", True, 3, 2.25, 3, 12, "atxq4f",
        "4*L Engine-Fused Fisher-Optimal Mixed ATXQ (2.25 bpw, AdaPair-S8 INT8 IMMA) + ATXQ_T4F LMHead",
    ),
    "v4_c2": DenseRecipe(
        "v4_c2", "txq", True, 4, 2.125, 4, 8, "vxq4f",
        "Mixed TXQ 16x16 Pure-INT8 (2.125 bpw, 0 OutHad, Fisher-Viterbi + Monotonic BCD) + VXQ_T4F LMHead",
    ),
    "vxq_t4f": DenseRecipe(
        "vxq_t4f", "vxq", False, 12, 4.125, 12, 12, "vxq4f",
        "Uniform VXQ_T4F (4.125 bpw) + VXQ_T4F LMHead [Near-lossless Volta/Universal 4-bit]",
    ),
    "atxq_t4f": DenseRecipe(
        "atxq_t4f", "atxq", False, 12, 4.125, 12, 12, "atxq4f",
        "Uniform ATXQ_T4F (4.125 bpw, AdaPair-S8 INT8 IMMA) + ATXQ_T4F LMHead [Near-lossless sm_80..sm_120a]",
    ),
    "atxq_t2": DenseRecipe(
        "atxq_t2", "atxq", False, 3, 2.125, 3, 3, "atxq4f",
        "Uniform ATXQ_T2.0 (2.125 bpw, AdaPair-S8) + ATXQ_T4F LMHead",
    ),
    "txq_t2": DenseRecipe(
        "txq_t2", "txq", False, 4, 2.008, 4, 4, "txq4",
        "Uniform TXQ_T2.0 (2.008 bpw, 0 OutHad) + TXQ_T4.0 LMHead",
    ),
}

VXQ_QTR_BYTES = [sp.qtr_bytes for sp in xq_codecs.TRELLIS_TIERS]
TXQ_IH4_STD = math.sqrt(85.0)
TXQ_SCALE_MULT = {3: 0.98, 4: 1.02, 5: 1.04, 6: 1.06, 7: 1.06, 8: 1.06}

PROJ_SPECS = (
    ("attn_q", "self_attn.q_proj.weight"),
    ("attn_k", "self_attn.k_proj.weight"),
    ("attn_v", "self_attn.v_proj.weight"),
    ("attn_output", "self_attn.o_proj.weight"),
    ("ffn_gate", "mlp.gate_proj.weight"),
    ("ffn_up", "mlp.up_proj.weight"),
    ("ffn_down", "mlp.down_proj.weight"),
)

# Built-in diverse calibration passages (EN technical + Python/C++ code + Math + Korean) for offline calibration:
_BUILTIN_CALIB_TEXTS = (
    "In linear algebra, the Cholesky decomposition factors a Hermitian positive-definite matrix H into L L^T, "
    "enabling exact block Schur-complement error propagation during post-training weight quantization. "
    "When quantizing transformer linear projections under an input Hessian H = X^T X, rotating columns by a "
    "normalized Walsh-Hadamard transform R_128 equalizes coordinate variance and suppresses heavy-tailed outliers "
    "without introducing runtime overhead beyond an O(K log 128) in-register butterfly.",
    "def binary_search(nums: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(nums) - 1\n"
    "    while lo <= hi:\n"
    "        mid = lo + (hi - lo) // 2\n"
    "        if nums[mid] == target:\n"
    "            return mid\n"
    "        if nums[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n"
    "template <int BITS> __global__ void flash_attention_kernel(const half* Q, const uint8_t* K, float* O) {\n"
    "    float acc = 0.0f; for (int i = 0; i < 128; ++i) acc += __half2float(Q[i]); O[0] = acc;\n"
    "}",
    "Suppose a GPU with 80 streaming multiprocessors achieves 758.7 GB/s sustained DRAM read bandwidth and "
    "96 KiB shared memory per SM. At batch size M=1, dense matrix-vector multiplication is strictly memory-bandwidth "
    "bound, so reducing effective weight bit-width from 8.5 bpw to 2.25 bpw decreases DRAM traffic by 3.78x. "
    "Solving the constrained rate-distortion problem min sum_i L_i(b_i) subject to sum_i bytes_i(b_i) <= B via "
    "convex-hull marginal gain per byte yields the exact Pareto frontier.",
    "한국어 자연어 처리와 대규모 언어 모델 추론에서 극저비트 양자화는 메모리 대역폭 병목을 해소하는 핵심 기술입니다. "
    "각 아키텍처의 텐서 코어 명령어와 레지스터 파일 구조에 맞춰 가중치 타일을 정렬하면 추가 공유 메모리 사용 없이 "
    "높은 처리량과 낮은 KL 발산을 동시에 달성할 수 있습니다. 긴 문맥 처리에서는 키-값 캐시의 평균 중심화 및 구면 양자화가 "
    "메모리 사용량을 4배 이상 절감하면서도 원거리 정보 검색 정확도를 유지합니다.",
)


# ==============================================================================
# Shared Library Resolution / Auto-Build (`libxq_enc.so` / `xq_enc.dll`)
# ==============================================================================

def _bind_libxq_ctypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    if hasattr(lib, "xq_encode_trellis_cuda"):
        lib.xq_encode_trellis_cuda.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.xq_encode_trellis_cuda.restype = ctypes.c_int
    if hasattr(lib, "xq_forge_v4_block128_cuda_device"):
        lib.xq_forge_v4_block128_cuda_device.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.xq_forge_v4_block128_cuda_device.restype = ctypes.c_int
    if hasattr(lib, "xq_encode_txq_w16_fisher_cuda_device"):
        lib.xq_encode_txq_w16_fisher_cuda_device.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.xq_encode_txq_w16_fisher_cuda_device.restype = ctypes.c_int
    if hasattr(lib, "xq_txq_release_workspace"):
        lib.xq_txq_release_workspace.argtypes = []
        lib.xq_txq_release_workspace.restype = None
    return lib


def _find_existing_libxq_path(lib_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return path to an existing compiled `libxq_enc.so` / `xq_enc.dll` without building."""
    if lib_path:
        p = Path(lib_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Specified --lib not found: {p}")
        return p
    candidates: List[Path] = []
    env_lib = os.environ.get("XQ_ENC_LIB", "").strip()
    if env_lib:
        candidates.append(Path(env_lib).expanduser())
    lib_name = "xq_enc.dll" if os.name == "nt" else "libxq_enc.so"
    candidates.extend([
        _REPO_ROOT / "build" / lib_name,
        _REPO_ROOT / lib_name,
        Path("/tmp/xq_build") / lib_name,
    ])
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def resolve_or_build_libxq(
    lib_path: Optional[str | Path] = None,
    *,
    auto_build: bool = True,
    cuda_arch: Optional[str] = None,
    verbose: bool = True,
) -> Optional[ctypes.CDLL]:
    """Locate or auto-compile `libxq_enc.so` (from `src/xq_encoder_cuda.cu`)."""
    if lib_path:
        p = _find_existing_libxq_path(lib_path)
        assert p is not None
        return _bind_libxq_ctypes(ctypes.CDLL(str(p)))

    existing = _find_existing_libxq_path(None)
    if existing is not None:
        try:
            lib = _bind_libxq_ctypes(ctypes.CDLL(str(existing)))
            if hasattr(lib, "xq_forge_v4_block128_cuda_device"):
                return lib
        except OSError:
            pass

    if not auto_build:
        return None
    src_cu = _REPO_ROOT / "src" / "xq_encoder_cuda.cu"
    inc_dir = _REPO_ROOT / "include"
    nvcc = shutil.which("nvcc")
    if not nvcc and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc = "/usr/local/cuda/bin/nvcc"
    if not src_cu.is_file() or not nvcc or os.name == "nt":
        return None

    out_dir = Path("/tmp/xq_build")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_so = out_dir / "libxq_enc.so"
    if cuda_arch is None:
        try:
            import torch
            if torch.cuda.is_available():
                maj, min_ = torch.cuda.get_device_capability(0)
                cuda_arch = f"sm_{maj}{min_}"
        except Exception:
            cuda_arch = "sm_70"
    arch_flag = f"-arch={cuda_arch or 'sm_70'}"
    cmd = [
        nvcc, "-O3", "-std=c++20", "--shared", "-Xcompiler", "-fPIC",
        arch_flag, f"-I{inc_dir}", str(src_cu), "-o", str(out_so),
    ]
    if verbose:
        print(f"  [XQ-Forge] Compiling {out_so} ({arch_flag})...", flush=True)
    subprocess.run(cmd, check=True)
    return _bind_libxq_ctypes(ctypes.CDLL(str(out_so)))


# ==============================================================================
# HF Dense Config Parsing & GGUF Metadata Builder
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class DenseModelMeta:
    arch_gguf: str
    model_name: str
    n_layers: int
    hidden_size: int
    intermediate_size: int
    n_head: int
    n_head_kv: int
    head_dim: int
    vocab_size: int
    max_pos: int
    rms_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    has_qk_norm: bool
    has_qkv_bias: bool
    hidden_act: str


def parse_hf_dense_config(hf_dir: Path, st: SafetensorsIndex) -> DenseModelMeta:
    cfg_p = hf_dir / "config.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Missing config.json in {hf_dir}")
    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg = dict(raw)
    if isinstance(raw.get("text_config"), Mapping):
        cfg.update(raw["text_config"])

    mtype = str(cfg.get("model_type", "llama")).lower()
    if mtype.startswith("gemma"):
        raise ValueError(
            f"Model type '{mtype}' uses Gemma-specific layernorms / language_model tensor prefixes "
            "and is incompatible with `--mode dense`; use `--mode moe-stream --arch gemma4` instead "
            "(which supports both Gemma-4 Dense and MoE checkpoints)."
        )
    if mtype in ("qwen3", "qwen3_text"):
        arch_gguf = "qwen3"
    elif mtype in ("qwen2", "qwen2_5", "qwen"):
        arch_gguf = "qwen2"
    elif mtype in ("mistral",):
        arch_gguf = "llama"
    else:
        arch_gguf = "llama"

    n_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg.get("num_key_value_heads", n_head))
    head_dim = int(cfg.get("head_dim", hidden_size // n_head))
    vocab_size = int(cfg["vocab_size"])
    max_pos = int(cfg.get("max_position_embeddings", 32768))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0 if arch_gguf.startswith("qwen") else 10000.0))
    for rk_name in ("rope_scaling", "rope_parameters"):
        rs_val = cfg.get(rk_name)
        if isinstance(rs_val, Mapping) and len(rs_val) > 0:
            rtype = str(rs_val.get("rope_type", rs_val.get("type", ""))).strip().lower()
            rfactor = rs_val.get("factor", None)
            is_trivial_default = (rtype in ("", "default")) and (rfactor is None or float(rfactor) == 1.0)
            if not is_trivial_default:
                raise ValueError(
                    f"Unsupported active '{rk_name}'={dict(rs_val)!r} in {hf_dir}; "
                    "`--mode dense` currently supports standard unscaled RoPE only."
                )
    sw_val = cfg.get("sliding_window")
    if sw_val is not None and int(sw_val) > 0 and cfg.get("use_sliding_window", True) is not False:
        raise ValueError(
            f"Unsupported active sliding_window={sw_val} in {hf_dir}; "
            "`--mode dense` currently supports full causal attention only."
        )
    ltypes = cfg.get("layer_types")
    if isinstance(ltypes, (list, tuple)) and any("sliding" in str(lt).lower() for lt in ltypes):
        raise ValueError(
            f"Unsupported sliding-window layer_types in {hf_dir}; "
            "`--mode dense` currently supports full causal attention only."
        )
    tie_emb = bool(cfg.get("tie_word_embeddings", "lm_head.weight" not in st))
    has_qk_norm = ("model.layers.0.self_attn.q_norm.weight" in st) and ("model.layers.0.self_attn.k_norm.weight" in st)
    has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in st
    hidden_act = str(cfg.get("hidden_act", "silu")).lower()

    if "model.embed_tokens.weight" not in st:
        raise ValueError(f"Missing required tensor 'model.embed_tokens.weight' in {hf_dir}")
    if not tie_emb:
        if "lm_head.weight" not in st:
            raise ValueError(
                f"Untied checkpoint (tie_word_embeddings=false) in {hf_dir} is missing required 'lm_head.weight'."
            )
        lh_shape = tuple(st.logical_shape("lm_head.weight"))
        if lh_shape != (vocab_size, hidden_size):
            raise ValueError(
                f"Invalid 'lm_head.weight' shape {lh_shape} in {hf_dir}; expected ({vocab_size}, {hidden_size})."
            )

    if hidden_size % 128 != 0 or intermediate_size % 128 != 0 or (n_head * head_dim) % 128 != 0:
        raise ValueError(
            f"XQ Dense requires hidden_size ({hidden_size}), intermediate_size ({intermediate_size}), "
            f"and q_dim ({n_head * head_dim}) divisible by 128"
        )

    return DenseModelMeta(
        arch_gguf=arch_gguf,
        model_name=hf_dir.name,
        n_layers=n_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        vocab_size=vocab_size,
        max_pos=max_pos,
        rms_eps=rms_eps,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_emb,
        has_qk_norm=has_qk_norm,
        has_qkv_bias=has_qkv_bias,
        hidden_act=hidden_act,
    )


def build_dense_gguf_kvs(
    hf_dir: Path,
    meta: DenseModelMeta,
    *,
    recipe_name: str,
    effective_bpw: float,
    cfg_raw: Mapping[str, Any],
) -> List[Tuple[str, int, Any]]:
    a = meta.arch_gguf
    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, a),
        ("general.name", GGUF_TYPE_STRING, meta.model_name),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
        (f"{a}.context_length", GGUF_TYPE_UINT32, meta.max_pos),
        (f"{a}.embedding_length", GGUF_TYPE_UINT32, meta.hidden_size),
        (f"{a}.block_count", GGUF_TYPE_UINT32, meta.n_layers),
        (f"{a}.feed_forward_length", GGUF_TYPE_UINT32, meta.intermediate_size),
        (f"{a}.attention.head_count", GGUF_TYPE_UINT32, meta.n_head),
        (f"{a}.attention.head_count_kv", GGUF_TYPE_UINT32, meta.n_head_kv),
        (f"{a}.attention.key_length", GGUF_TYPE_UINT32, meta.head_dim),
        (f"{a}.attention.value_length", GGUF_TYPE_UINT32, meta.head_dim),
        (f"{a}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(meta.rms_eps)),
        (f"{a}.rope.dimension_count", GGUF_TYPE_UINT32, meta.head_dim),
        (f"{a}.rope.freq_base", GGUF_TYPE_FLOAT32, float(meta.rope_theta)),
        # HF safetensors always store split-half NeoX RoPE; declare explicitly so llama/mistral work without Q/K permutation!
        (f"{a}.rope.is_neox", GGUF_TYPE_UINT32, 1),
        ("xq.format_version", GGUF_TYPE_STRING, "4.0"),
        ("xq.recipe", GGUF_TYPE_STRING, recipe_name),
        ("xq.effective_bpw", GGUF_TYPE_FLOAT32, float(effective_bpw)),
    ]
    default_pre = "qwen2" if a.startswith("qwen") else "llama-bpe"
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=meta.vocab_size, cfg=cfg_raw, default_pre=default_pre))
    return kvs


# ==============================================================================
# Calibration Token Preparation (Zero-Overlap NPZ / Custom Text / Offline Built-in)
# ==============================================================================

def load_calibration_chunks(
    hf_dir: Path,
    meta: DenseModelMeta,
    *,
    calib_tokens_npz: Optional[str | Path] = None,
    calib_npz_key: str = "calib_multi",
    calib_text_file: Optional[str | Path] = None,
    n_chunks: int = 64,
    seq_len: int = 512,
) -> np.ndarray:
    """Return int64 calibration token array `[N, T]`."""
    if calib_tokens_npz:
        npz_path = Path(calib_tokens_npz)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Calibration NPZ file not found: {npz_path}")
        data = np.load(str(npz_path))
        if calib_npz_key not in data:
            raise KeyError(
                f"Calibration NPZ key '{calib_npz_key}' not found in {npz_path}; "
                f"available keys: {list(data.keys())}"
            )
        arr = np.asarray(data[calib_npz_key], dtype=np.int64)
        if arr.ndim == 1:
            n_full = arr.size // seq_len
            if n_full < 1:
                raise ValueError(
                    f"Calibration array '{calib_npz_key}' in {npz_path} has only {arr.size} tokens (< seq_len={seq_len})."
                )
            arr = arr[: n_full * seq_len].reshape(n_full, seq_len)
        elif arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
            raise ValueError(f"Calibration array '{calib_npz_key}' has invalid shape {arr.shape}")
        if arr.shape[0] > n_chunks:
            # Evenly strided pick preserves multi-domain balance!
            idx = np.linspace(0, arr.shape[0] - 1, n_chunks, dtype=np.int64)
            arr = arr[idx]
        if arr.shape[1] > seq_len:
            arr = arr[:, :seq_len]
        return np.ascontiguousarray(arr, dtype=np.int64)

    user_supplied_text = calib_text_file is not None
    if user_supplied_text:
        tf = Path(calib_text_file)  # type: ignore[arg-type]
        if not tf.is_file():
            raise FileNotFoundError(f"Calibration text file not found: {tf}")
        raw_text = tf.read_text(encoding="utf-8")
    else:
        raw_text = "\n\n".join(_BUILTIN_CALIB_TEXTS)

    ids: List[int] = []
    tok_err: Optional[Exception] = None
    # Prefer fast HuggingFace `tokenizers` or `transformers` if installed:
    tok_json = hf_dir / "tokenizer.json"
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore
            tok = Tokenizer.from_file(str(tok_json))
            ids = list(tok.encode(raw_text).ids)
        except Exception as e1:
            tok_err = e1
            try:
                from transformers import AutoTokenizer  # type: ignore
                tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=False)
                ids = list(tok.encode(raw_text))
                tok_err = None
            except Exception as e2:
                tok_err = e2
                ids = []
    elif user_supplied_text:
        try:
            from transformers import AutoTokenizer  # type: ignore
            tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=False)
            ids = list(tok.encode(raw_text))
        except Exception as e:
            tok_err = e
            ids = []

    if len(ids) < 32:
        if user_supplied_text:
            detail = f" (tokenizer error: {tok_err})" if tok_err is not None else ""
            raise RuntimeError(
                f"Failed to tokenize --calib-text-file '{calib_text_file}' into >= 32 tokens "
                f"(got {len(ids)}){detail}. Install `tokenizers` or `transformers`, or supply --calib-tokens-npz."
            )
        if tok_json.is_file() and tok_err is not None:
            raise RuntimeError(
                f"Found {tok_json} but could not load a tokenizer to encode built-in calibration text ({tok_err}). "
                "Install `tokenizers` or `transformers`, or supply --calib-tokens-npz."
            )
        rng = np.random.default_rng(20260410)
        lo = min(100, meta.vocab_size - 1)
        hi = max(lo + 1, min(meta.vocab_size, 32000))
        return rng.integers(lo, hi, size=(n_chunks, seq_len), dtype=np.int64)

    # Tile with deterministic offsets so we have `[n_chunks, seq_len]` valid token IDs:
    need = n_chunks * seq_len
    arr1d = np.array([int(t) % meta.vocab_size for t in ids], dtype=np.int64)
    reps = (need + arr1d.size - 1) // arr1d.size
    tiled = np.tile(arr1d, reps)[:need]
    return np.ascontiguousarray(tiled.reshape(n_chunks, seq_len), dtype=np.int64)


# ==============================================================================
# Pure-NumPy Data-Free Streaming Dense Pipeline (Zero PyTorch / Zero CUDA!)
# ==============================================================================

def _quantize_hf_dense_data_free(
    hf_root: Path,
    out_path: Path,
    meta: DenseModelMeta,
    cfg_raw: Mapping[str, Any],
    st: SafetensorsIndex,
    recipe: DenseRecipe,
    *,
    lmhead_mode: str,
    embd_dtype: int,
    libxq: Optional[ctypes.CDLL],
    gpu_ids: Sequence[int] = (0,),
    gpus_explicit: bool = False,
    lib_path: Optional[str | Path] = None,
    beam: int = 32,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Stream 1 layer at a time with ZERO PyTorch dependency (works on CPU-only CI and GPU hosts)."""
    t0 = time.time()
    fam = recipe.family.upper()
    if fam == "TXQ":
        raise ValueError("Data-free CPU fallback currently supports VXQ and ATXQ recipes; use GPU mode for TXQ.")
    base_id = xq_codecs.VXQ_BASE_ID if fam == "VXQ" else xq_codecs.ATXQ_BASE_ID
    fam_id = 0 if fam == "VXQ" else 1
    body_tier = recipe.default_tier
    body_gguf = base_id + body_tier

    if lmhead_mode == "vxq4f":
        lmh_gguf, lmh_fam, lmh_tier = 92, "VXQ", 12
    elif lmhead_mode == "atxq4f":
        lmh_gguf, lmh_fam, lmh_tier = 108, "ATXQ", 12
    elif lmhead_mode in ("q8_0", "none"):
        lmh_gguf, lmh_fam, lmh_tier = GGML_TYPE_Q8_0, "Q8_0", -1
    else:
        raise ValueError(f"Unsupported lmhead mode '{lmhead_mode}' in --data-free mode (use vxq4f|atxq4f|q8_0|none).")

    gpu_backend: Optional[Any] = None
    if lib_path is not None:
        from vtq_hf_common import VTQEncoderBackend  # noqa: E402
        gpu_backend = VTQEncoderBackend(
            lib_path=lib_path,
            gpu_ids=gpu_ids,
            required_api=("xq" if gpus_explicit else None),
        )
        if gpu_backend._lib is not None and not gpu_backend._has_xq_api and gpus_explicit:
            raise RuntimeError(
                f"Requested --gpus {','.join(str(g) for g in gpu_ids)} in --data-free mode, "
                f"but '{lib_path}' does not export 'xq_encode_trellis_cuda'."
            )
    elif gpus_explicit:
        if libxq is None or not hasattr(libxq, "xq_encode_trellis_cuda"):
            raise RuntimeError(
                f"--gpus {','.join(str(g) for g in gpu_ids)} was explicitly requested in --data-free mode, "
                "but no compiled libxq_enc library exporting 'xq_encode_trellis_cuda' was found. "
                "Pass --lib <path> (or omit --gpus to use pure-NumPy CPU streaming)."
            )

    rr_idx = [0]
    set_cuda_dev = None
    if gpu_backend is None and libxq is not None and hasattr(libxq, "xq_encode_trellis_cuda"):
        from vtq_hf_common import VTQEncoderBackend  # noqa: E402
        set_cuda_dev = VTQEncoderBackend._resolve_cuda_set_device(libxq)
        if set_cuda_dev is None and (len(gpu_ids) > 1 or any(int(g) != 0 for g in gpu_ids)):
            raise RuntimeError(
                f"Requested CUDA --gpus {list(gpu_ids)} in --data-free mode, "
                "but cudaSetDevice could not be resolved from cudart or torch.cuda."
            )

    def encode_xq_2d(w_f32: np.ndarray, t_idx: int, f_name: str, f_id: int) -> bytes:
        w2 = np.ascontiguousarray(w_f32, dtype=np.float32)
        M, K = w2.shape
        bb = xq_codecs.TRELLIS_TIERS[t_idx].block_bytes_128(xq_codecs.SCALE_BLK128_F16)
        if gpu_backend is not None and gpu_backend._has_xq_api:
            gguf_id = (xq_codecs.VXQ_BASE_ID if f_id == 0 else xq_codecs.ATXQ_BASE_ID) + t_idx
            blob, _ = gpu_backend.encode_xq_trellis_f32(w2, gguf_id, beam=beam)
            return bytes(blob)
        if libxq is not None and hasattr(libxq, "xq_encode_trellis_cuda"):
            gid = int(gpu_ids[rr_idx[0] % len(gpu_ids)])
            rr_idx[0] += 1
            if set_cuda_dev is not None:
                set_cuda_dev(gid)
            out = np.empty(M * (K // 128) * bb, dtype=np.uint8)
            rc = libxq.xq_encode_trellis_cuda(
                w2.ctypes.data, M, K, t_idx, f_id, xq_codecs.SCALE_BLK128_F16, None, 128, out.ctypes.data
            )
            if rc == 0:
                return out.tobytes()
            if gpus_explicit:
                raise RuntimeError(f"xq_encode_trellis_cuda failed on GPU {gid} with rc={rc}")
        elif gpus_explicit:
            raise RuntimeError(
                f"--gpus {','.join(str(g) for g in gpu_ids)} was explicitly requested in --data-free mode, "
                "but CUDA XQ encoder API is unavailable."
            )
        blob, _ = xq_codecs.encode_trellis_matrix(
            w2, t_idx, family=f_name, scale_mode=xq_codecs.SCALE_BLK128_F16, rot_in=128, beam=beam
        )
        return bytes(blob)

    records: List[Dict[str, Any]] = []
    loaders: Dict[str, Any] = {}

    def add_rec(gname: str, shape_pt: Tuple[int, ...], gtype: int, loader_fn: Any) -> None:
        dims_gguf = list(reversed(shape_pt))
        ne = int(math.prod(dims_gguf))
        records.append({
            "name": gname,
            "dims": dims_gguf,
            "ggml_type": int(gtype),
            "nbytes": calc_tensor_nbytes(ne, int(gtype)),
            "n_elems": ne,
        })
        loaders[gname] = loader_fn

    def encode_std(arr: np.ndarray, dt: int) -> bytes:
        if dt == GGML_TYPE_F32:
            return np.ascontiguousarray(arr, dtype="<f4").tobytes()
        if dt == GGML_TYPE_F16:
            return np.ascontiguousarray(arr, dtype="<f2").tobytes()
        if dt == GGML_TYPE_BF16:
            return f32_to_bf16_u16(arr).astype("<u2").tobytes()
        if dt == GGML_TYPE_Q8_0:
            b, _ = quantize_q8_0(arr)
            return b
        raise ValueError(f"Unsupported std dtype {dt}")

    emb_key = "model.embed_tokens.weight"
    emb_shape = st.logical_shape(emb_key)
    add_rec("token_embd.weight", emb_shape, embd_dtype, lambda k=emb_key, dt=embd_dtype: encode_std(st.read_f32(k), dt))

    norm_key = "model.norm.weight"
    add_rec("output_norm.weight", st.logical_shape(norm_key), GGML_TYPE_F32, lambda k=norm_key: encode_std(st.read_f32(k), GGML_TYPE_F32))

    if not meta.tie_word_embeddings and "lm_head.weight" in st:
        lh_key = "lm_head.weight"
        lh_shape = st.logical_shape(lh_key)
        if lmh_fam in ("VXQ", "ATXQ"):
            lf_id = 0 if lmh_fam == "VXQ" else 1
            add_rec("output.weight", lh_shape, lmh_gguf, lambda k=lh_key, ti=lmh_tier, fn=lmh_fam, fi=lf_id: encode_xq_2d(st.read_f32(k), ti, fn, fi))
        else:
            add_rec("output.weight", lh_shape, lmh_gguf, lambda k=lh_key, dt=lmh_gguf: encode_std(st.read_f32(k), dt))

    for l in range(meta.n_layers):
        hp = f"model.layers.{l}."
        gp = f"blk.{l}."
        add_rec(gp + "attn_norm.weight", st.logical_shape(hp + "input_layernorm.weight"), GGML_TYPE_F32,
                lambda k=hp + "input_layernorm.weight": encode_std(st.read_f32(k), GGML_TYPE_F32))
        add_rec(gp + "ffn_norm.weight", st.logical_shape(hp + "post_attention_layernorm.weight"), GGML_TYPE_F32,
                lambda k=hp + "post_attention_layernorm.weight": encode_std(st.read_f32(k), GGML_TYPE_F32))
        if meta.has_qk_norm:
            add_rec(gp + "attn_q_norm.weight", st.logical_shape(hp + "self_attn.q_norm.weight"), GGML_TYPE_F32,
                    lambda k=hp + "self_attn.q_norm.weight": encode_std(st.read_f32(k), GGML_TYPE_F32))
            add_rec(gp + "attn_k_norm.weight", st.logical_shape(hp + "self_attn.k_norm.weight"), GGML_TYPE_F32,
                    lambda k=hp + "self_attn.k_norm.weight": encode_std(st.read_f32(k), GGML_TYPE_F32))
        for g_proj, hf_proj in PROJ_SPECS:
            hk = hp + hf_proj
            add_rec(
                gp + g_proj + ".weight",
                st.logical_shape(hk),
                body_gguf,
                lambda k=hk, ti=body_tier, fn=fam, fi=fam_id: encode_xq_2d(st.read_f32(k), ti, fn, fi),
            )
            # Optional attention bias (e.g. Qwen2):
            b_hk = hk.replace(".weight", ".bias")
            if b_hk in st:
                add_rec(gp + g_proj + ".bias", st.logical_shape(b_hk), GGML_TYPE_F32,
                        lambda k=b_hk: encode_std(st.read_f32(k), GGML_TYPE_F32))

    body_params = sum(r["n_elems"] for r in records if r["name"].startswith("blk.") and r["name"].endswith(".weight") and "norm" not in r["name"])
    body_bytes = sum(r["nbytes"] for r in records if r["name"].startswith("blk.") and r["name"].endswith(".weight") and "norm" not in r["name"])
    eff_bpw = (body_bytes * 8.0) / max(1, body_params)

    kvs = build_dense_gguf_kvs(hf_root, meta, recipe_name=recipe.name + ":data_free", effective_bpw=eff_bpw, cfg_raw=cfg_raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_size = write_gguf_shard_streaming(out_path, kvs, records, lambda rec: loaders[str(rec["name"])]())
    tier_counts: Dict[str, int] = {}
    for r in records:
        tn = ggml_type_name(int(r["ggml_type"]))
        tier_counts[tn] = tier_counts.get(tn, 0) + 1
    manifest = {
        "pipeline": "xq_forge_v4_data_free",
        "model": meta.model_name,
        "arch": meta.arch_gguf,
        "recipe": recipe.name,
        "output_gguf": str(out_path),
        "file_bytes": total_size,
        "file_gib": round(total_size / (1024 ** 3), 4),
        "body_effective_bpw": round(eff_bpw, 4),
        "n_tensors": len(records),
        "tier_counts": tier_counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if verbose:
        print(f"[XQ-Forge v4 Data-Free] Wrote {out_path} ({manifest['file_gib']:.3f} GiB, body={eff_bpw:.3f} bpw) in {manifest['elapsed_sec']:.1f}s", flush=True)
    return manifest


# ==============================================================================
# Full Calibrated GPU XQ-Forge v4.0 Dense Pipeline (PyTorch + CUDA + libxq_enc)
# ==============================================================================

def _quantize_hf_dense_gpu_v4(
    hf_root: Path,
    out_path: Path,
    meta: DenseModelMeta,
    cfg_raw: Mapping[str, Any],
    st: SafetensorsIndex,
    recipe: DenseRecipe,
    *,
    target_bpw: Optional[float],
    lmhead_mode: str,
    embd_dtype: int,
    libxq: ctypes.CDLL,
    gpu_ids: Sequence[int],
    calib_chunks: np.ndarray,
    asym_alpha: float,
    damp_rel: float,
    bcd_sweeps: int,
    lookahead: int,
    e2e_heal_steps: int,
    prox_lambda: float,
    fisher_profile_path: Optional[str | Path],
    save_ckpt_path: Optional[str | Path],
    verbose: bool,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    t0 = time.time()
    g0 = gpu_ids[0]
    g1 = gpu_ids[1] if len(gpu_ids) > 1 else gpu_ids[0]
    dev0 = torch.device(f"cuda:{g0}")
    dev1 = torch.device(f"cuda:{g1}")
    dual_gpu = (g0 != g1)

    fam = recipe.family  # "vxq" | "atxq" | "txq"
    eff_target_bpw = float(target_bpw if (target_bpw is not None and target_bpw > 0.0) else recipe.default_bpw)

    # Exact R_128 orthogonal matrix (bit-exact with xq_common.h):
    def build_r128(device: Any, dtype: Any = torch.float32) -> Any:
        H = np.array([[1.0]], dtype=np.float64)
        for _ in range(7):
            H = np.block([[H, H], [H, -H]])
        H /= math.sqrt(128.0)
        s = np.ones(128, dtype=np.float64)
        for i in range(128):
            if (xq_codecs.SIGN128_WORDS[i >> 5] >> (i & 31)) & 1:
                s[i] = -1.0
        return torch.from_numpy(H * s[None, :]).to(device=device, dtype=dtype)

    def rot_fwd(X: Any, R: Any) -> Any:
        return (X.reshape(-1, 128) @ R.T).reshape(X.shape)

    def rot_inv(X: Any, R: Any) -> Any:
        return (X.reshape(-1, 128) @ R).reshape(X.shape)

    def rms_norm(x: Any, w: Any) -> Any:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + meta.rms_eps)).to(x.dtype) * w.to(x.dtype)

    def precompute_rope(seq_len: int, device: Any) -> Tuple[Any, Any]:
        inv_freq = 1.0 / (meta.rope_theta ** (torch.arange(0, meta.head_dim, 2, device=device, dtype=torch.float32) / meta.head_dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        return freqs.cos()[None, None, :, :].to(torch.float16), freqs.sin()[None, None, :, :].to(torch.float16)

    def apply_rope(x: Any, cos: Any, sin: Any) -> Any:
        h = x.shape[-1] // 2
        return torch.cat([x[..., :h] * cos - x[..., h:] * sin, x[..., h:] * cos + x[..., :h] * sin], dim=-1)

    def rev_cholesky(H_perm: Any, damp: float) -> Tuple[Any, Any]:
        dev_rc = H_perm.device
        K_dim = H_perm.shape[0]
        H_perm.diagonal().add_(damp)
        H_flip = H_perm.flip(0, 1).contiguous()
        del H_perm
        torch.cuda.empty_cache()
        Lf = None
        for mult in (1.0, 2.0, 5.0, 10.0, 25.0):
            try:
                if mult > 1.0:
                    H_flip.diagonal().add_((mult - 1.0) * damp)
                Lf = torch.linalg.cholesky(H_flip)
                break
            except RuntimeError:
                continue
        if Lf is None:
            raise RuntimeError("Reverse Cholesky failed even at 25x damping")
        del H_flip
        torch.cuda.empty_cache()
        L_up = Lf.flip(0, 1).contiguous()
        del Lf
        torch.cuda.empty_cache()
        eye_k = torch.eye(K_dim, device=dev_rc, dtype=torch.float64)
        L_inv = torch.linalg.solve_triangular(L_up, eye_k, upper=True)
        del eye_k
        torch.cuda.empty_cache()
        return L_up, L_inv

    def build_step4_batch(H_invs: Any, sp_t: Any) -> Tuple[Any, Any, Any]:
        nb = H_invs.shape[0]
        H_sub = H_invs[:, sp_t][:, :, sp_t].clone()
        M4 = torch.zeros((nb, 32, 10), device=H_invs.device, dtype=torch.float32)
        G_upd = torch.zeros((nb, 128, 128), device=H_invs.device, dtype=torch.float32)
        h_diag = torch.empty((nb, 128), device=H_invs.device, dtype=torch.float32)
        for st_i in range(32):
            s0 = 4 * st_i
            s1 = s0 + 4
            P4 = torch.linalg.inv(H_sub[:, s0:s1, s0:s1])
            M4[:, st_i, 0] = P4[:, 0, 0]
            M4[:, st_i, 1] = P4[:, 1, 1]
            M4[:, st_i, 2] = P4[:, 2, 2]
            M4[:, st_i, 3] = P4[:, 3, 3]
            M4[:, st_i, 4] = 2.0 * P4[:, 0, 1]
            M4[:, st_i, 5] = 2.0 * P4[:, 0, 2]
            M4[:, st_i, 6] = 2.0 * P4[:, 0, 3]
            M4[:, st_i, 7] = 2.0 * P4[:, 1, 2]
            M4[:, st_i, 8] = 2.0 * P4[:, 1, 3]
            M4[:, st_i, 9] = 2.0 * P4[:, 2, 3]
            h_diag[:, s0:s1] = torch.diagonal(P4, dim1=1, dim2=2).clamp(min=1e-12).float()
            if s1 < 128:
                H_sr = H_sub[:, s0:s1, s1:]
                U4 = torch.bmm(P4, H_sr)
                G_upd[:, s0:s1, s1:] = U4.float()
                H_sub[:, s1:, s1:].baddbmm_(H_sr.transpose(1, 2), U4, beta=1.0, alpha=-1.0)
        return M4, G_upd, h_diag

    def heal_block_scales_gpu(Q_int_rot: Any, W_rot_64: Any, H_s_64: Any, G_eff: Any, d0: Any, ridge_rel: float = 1e-4) -> Tuple[Any, Any]:
        M_r, K_c = Q_int_rot.shape
        nb = K_c // 128
        dev = Q_int_rot.device
        # Use FP32 for the O(M * K^2) Gram matrix accumulation (~4x faster on V100/Ampere), then solve in exact FP64!
        Qi_f = Q_int_rot.float().view(M_r, nb, 128)
        H_f = H_s_64.float()
        WG = (W_rot_64.float() @ G_eff.float()).double().view(M_r, nb, 128)
        rhs = torch.sum(Q_int_rot.double().view(M_r, nb, 128) * WG, dim=2)
        G_sys = torch.empty((M_r, nb, nb), device=dev, dtype=torch.float64)
        for b in range(nb):
            c0 = b * 128
            c1 = c0 + 128
            Vb = (Qi_f[:, b, :] @ H_f[c0:c1, :]).view(M_r, nb, 128)
            G_sys[:, :, b] = torch.sum(Vb * Qi_f, dim=2).double()
        del Qi_f, H_f, WG
        G_sys = 0.5 * (G_sys + G_sys.transpose(1, 2))
        diag_mean = torch.diagonal(G_sys, dim1=1, dim2=2).mean(dim=1, keepdim=True).clamp(min=1e-10)
        lam = ridge_rel * diag_mean
        idx = torch.arange(nb, device=dev)
        G_sys[:, idx, idx] += lam
        d_init = d0.double()
        d_new = torch.linalg.solve(G_sys, (rhs + lam * d_init).unsqueeze(-1)).squeeze(-1)
        d_new = torch.where(d_init > 0.0, torch.clamp(d_new, d_init * 0.50, d_init * 1.50), torch.zeros_like(d_new))
        d_new_f16 = torch.clamp(d_new, -65504.0, 65504.0).half()
        return d_new_f16.float(), d_new_f16

    def quantize_matrix_trellis_v4(
        W_fp16: Any, H_s_64: Any, G_64: Any, tier_idx: int,
        R128_32: Any, sp_t: Any, si_t: Any, dev: Any,
    ) -> Dict[str, Any]:
        torch.cuda.set_device(dev)
        W = W_fp16.to(device=dev, dtype=torch.float32)
        M_r, K_c = W.shape
        nb = K_c // 128
        bb = 2 + 4 * VXQ_QTR_BYTES[tier_idx]
        W_rot_64 = rot_fwd(W, R128_32).double()
        del W
        H_cpu = H_s_64.cpu() if H_s_64.is_cuda else H_s_64
        G_cpu = G_64.cpu() if G_64.is_cuda else G_64
        diag_h_cpu = torch.diagonal(H_cpu).clone()
        mean_d = float(diag_h_cpu.mean().item())
        damp = max(damp_rel * mean_d, 1e-8)

        if asym_alpha > 0.0:
            if K_c > 8192:
                # Stream (W_rot @ (G - H)) on GPU in 4096-col chunks: ~100x faster than CPU FP64 GEMM, < 1 GiB extra VRAM!
                WG_diff = torch.empty((M_r, K_c), device=dev, dtype=torch.float64)
                for c0 in range(0, K_c, 4096):
                    c1 = min(K_c, c0 + 4096)
                    dG_c = (G_cpu[:, c0:c1] - H_cpu[:, c0:c1]).to(dev)
                    WG_diff[:, c0:c1] = W_rot_64 @ dG_c
                    del dG_c
                H_asym = H_cpu.to(dev)
            else:
                dG = G_64.to(dev) - H_s_64.to(dev)
                WG_diff = W_rot_64 @ dG
                del dG
                H_asym = H_s_64.to(dev).clone()
            H_asym.diagonal().add_(max(max(damp_rel, 0.05) * mean_d, 1e-8))
            dW = torch.linalg.solve(H_asym, WG_diff.T).T
            del H_asym, WG_diff
            W_star_cpu = (W_rot_64 + asym_alpha * dW).cpu()
            del dW
        else:
            W_star_cpu = W_rot_64.cpu()
        W_rot_cpu = W_rot_64.cpu()
        del W_rot_64
        torch.cuda.empty_cache()

        blk_imp = diag_h_cpu.view(nb, 128).mean(dim=1)
        blk_order = torch.argsort(blk_imp, descending=True).to(dev)
        col_perm_cpu = (blk_order.cpu()[:, None] * 128 + torch.arange(128)[None, :]).reshape(-1)
        H_perm = H_cpu[col_perm_cpu][:, col_perm_cpu].to(dev).contiguous()
        L_up, L_inv = rev_cholesky(H_perm, damp)
        del H_perm
        torch.cuda.empty_cache()

        L_blks = torch.stack([L_up[128 * bi : 128 * bi + 128, 128 * bi : 128 * bi + 128] for bi in range(nb)], dim=0)
        H_invs_p1 = torch.linalg.inv(torch.bmm(L_blks, L_blks.transpose(1, 2)))
        M4_p1, Gupd_p1, hdiag_p1 = build_step4_batch(H_invs_p1, sp_t)
        del L_blks, H_invs_p1

        W_cur = W_star_cpu[:, col_perm_cpu].to(dev).contiguous()
        Q_int_out = torch.empty((M_r, K_c), device=dev, dtype=torch.float32)
        d_scales = torch.empty((M_r, nb), device=dev, dtype=torch.float32)
        blocks_out = torch.empty((M_r, nb, bb), device=dev, dtype=torch.uint8)
        d_Qint_b = torch.empty((M_r, 128), device=dev, dtype=torch.float32)
        d_sc_b = torch.empty((M_r,), device=dev, dtype=torch.float32)
        d_Q_b = torch.empty((M_r, 128), device=dev, dtype=torch.float32)
        d_blk_b = torch.empty((M_r, bb), device=dev, dtype=torch.uint8)

        for bi in range(nb):
            c0 = 128 * bi
            c1 = c0 + 128
            orig_b = int(blk_order[bi].item())
            W_blk_step = W_cur[:, c0:c1][:, sp_t].float().contiguous()
            torch.cuda.synchronize(dev)
            rc = libxq.xq_forge_v4_block128_cuda_device(
                W_blk_step.data_ptr(), M4_p1[bi].data_ptr(), Gupd_p1[bi].data_ptr(), hdiag_p1[bi].data_ptr(), 0,
                M_r, tier_idx, 5, lookahead,
                d_Qint_b.data_ptr(), d_sc_b.data_ptr(), d_Q_b.data_ptr(), d_blk_b.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"xq_forge_v4_block128_cuda_device failed rc={rc}")
            Q_int_out[:, 128 * orig_b : 128 * orig_b + 128] = d_Qint_b[:, si_t]
            d_scales[:, orig_b] = d_sc_b
            blocks_out[:, orig_b, :] = d_blk_b
            if c1 < K_c:
                E_blk = W_cur[:, c0:c1] - d_Q_b[:, si_t].double()
                L_b = L_up[c0:c1, c0:c1]
                W_cur[:, c1:] -= (E_blk @ L_b) @ L_inv[c0:c1, c1:]

        del L_up, L_inv, W_cur, M4_p1, Gupd_p1, hdiag_p1
        torch.cuda.empty_cache()

        W_rot_64 = W_rot_cpu.to(dev)
        H_s_re = H_cpu.to(dev)
        G_eff = (H_cpu + asym_alpha * (G_cpu - H_cpu)).to(dev)
        d_healed_f32, d_healed_f16 = heal_block_scales_gpu(Q_int_out, W_rot_64, H_s_re, G_eff, d_scales)
        blocks_out[:, :, :2] = d_healed_f16.view(torch.uint8).reshape(M_r, nb, 2)

        if bcd_sweeps > 0:
            del G_eff, W_rot_64
            torch.cuda.empty_cache()
            W_star = W_star_cpu.to(dev)
            H_bcd = H_s_re
            H_bcd.diagonal().add_(damp)
            H_bb_all = torch.stack([H_bcd[128 * b : 128 * b + 128, 128 * b : 128 * b + 128] for b in range(nb)], dim=0)
            H_bb_invs = torch.linalg.inv(H_bb_all)
            M4_b, Gupd_b, hdiag_b = build_step4_batch(H_bb_invs, sp_t)
            for _sw in range(bcd_sweeps):
                Q_cur = (Q_int_out.view(M_r, nb, 128) * d_healed_f32[:, :, None]).view(M_r, K_c).double()
                RH = (W_star - Q_cur) @ H_bcd
                for bi in range(nb):
                    orig_b = int(blk_order[bi].item())
                    c0 = 128 * orig_b
                    c1 = c0 + 128
                    H_bb = H_bb_all[orig_b]
                    Q_old_b = Q_cur[:, c0:c1].clone()
                    W_tgt_b = Q_old_b + RH[:, c0:c1] @ H_bb_invs[orig_b]
                    W_blk_step = W_tgt_b[:, sp_t].float().contiguous()
                    sc_init_b = d_healed_f32[:, orig_b].contiguous()
                    torch.cuda.synchronize(dev)
                    rc = libxq.xq_forge_v4_block128_cuda_device(
                        W_blk_step.data_ptr(), M4_b[orig_b].data_ptr(), Gupd_b[orig_b].data_ptr(), hdiag_b[orig_b].data_ptr(),
                        sc_init_b.data_ptr(), M_r, tier_idx, 3, lookahead,
                        d_Qint_b.data_ptr(), d_sc_b.data_ptr(), d_Q_b.data_ptr(), d_blk_b.data_ptr(),
                    )
                    if rc != 0:
                        raise RuntimeError(f"xq_forge_v4_block128_cuda_device BCD failed rc={rc}")
                    Q_cand_b = d_Q_b[:, si_t].double()
                    E_old = W_tgt_b - Q_old_b
                    E_new = W_tgt_b - Q_cand_b
                    err_old = ((E_old @ H_bb) * E_old).sum(dim=1)
                    err_new = ((E_new @ H_bb) * E_new).sum(dim=1)
                    imp = err_new < err_old
                    if bool(imp.any().item()):
                        Q_new_b = torch.where(imp[:, None], Q_cand_b, Q_old_b)
                        dQ = Q_new_b - Q_old_b
                        Q_cur[:, c0:c1] = Q_new_b
                        RH -= dQ @ H_bcd[c0:c1, :]
                        Q_int_out[:, c0:c1] = torch.where(imp[:, None], d_Qint_b[:, si_t], Q_int_out[:, c0:c1])
                        d_healed_f32[:, orig_b] = torch.where(imp, d_sc_b, d_healed_f32[:, orig_b])
                        blocks_out[:, orig_b, :] = torch.where(imp[:, None], d_blk_b, blocks_out[:, orig_b, :])
                del Q_cur, RH
                H_bcd.diagonal().sub_(damp)
                W_rot_64 = W_rot_cpu.to(dev)
                G_eff = (H_cpu + asym_alpha * (G_cpu - H_cpu)).to(dev)
                d_healed_f32, d_healed_f16 = heal_block_scales_gpu(Q_int_out, W_rot_64, H_bcd, G_eff, d_healed_f32)
                blocks_out[:, :, :2] = d_healed_f16.view(torch.uint8).reshape(M_r, nb, 2)
                del G_eff, W_rot_64
                if _sw + 1 < bcd_sweeps:
                    H_bcd.diagonal().add_(damp)
            del H_bcd, H_bb_all, H_bb_invs, M4_b, Gupd_b, hdiag_b, W_star
        else:
            del H_s_re, G_eff, W_rot_64

        del d_Qint_b, d_sc_b, d_Q_b, d_blk_b, W_rot_cpu, W_star_cpu, H_cpu, G_cpu
        W_hat = rot_inv((Q_int_out.view(M_r, nb, 128) * d_healed_f32[:, :, None]).view(M_r, K_c), R128_32).half()
        res = {
            "tier_idx": int(tier_idx),
            "Q_int_rot": Q_int_out.round().to(torch.int8).cpu(),
            "blk_scales": d_healed_f32.cpu(),
            "blocks_u8": blocks_out.cpu(),
            "W_hat_fp16": W_hat.cpu(),
        }
        del Q_int_out, d_scales, blocks_out, d_healed_f32, d_healed_f16, W_hat
        torch.cuda.empty_cache()
        return res

    def quantize_matrix_txq_v4(
        W_fp16: Any, H_s_64: Any, G_64: Any, kS: int, R128_32: Any, dev: Any,
        fout_vec: Any = None, fisher_power: float = 0.5,
    ) -> Dict[str, Any]:
        torch.cuda.set_device(dev)
        W = W_fp16.to(device=dev, dtype=torch.float32)
        M_r, K_c = W.shape
        n_mt, n_kt, n_words = M_r // 16, K_c // 16, 4 * kS
        W_rot_64 = rot_fwd(W, R128_32).double()
        del W
        H_cpu = H_s_64.cpu() if H_s_64.is_cuda else H_s_64
        G_cpu = G_64.cpu() if G_64.is_cuda else G_64
        diag_h_cpu = torch.diagonal(H_cpu).clone()
        diag_h = diag_h_cpu.to(dev)
        mean_d = float(diag_h_cpu.mean().item())
        damp = max(damp_rel * mean_d, 1e-8)

        if asym_alpha > 0.0:
            if K_c > 8192:
                WG_diff = torch.empty((M_r, K_c), device=dev, dtype=torch.float64)
                for c0 in range(0, K_c, 4096):
                    c1 = min(K_c, c0 + 4096)
                    dG_c = (G_cpu[:, c0:c1] - H_cpu[:, c0:c1]).to(dev)
                    WG_diff[:, c0:c1] = W_rot_64 @ dG_c
                    del dG_c
                H_asym = H_cpu.to(dev)
            else:
                dG = G_cpu.to(dev) - H_cpu.to(dev)
                WG_diff = W_rot_64 @ dG
                del dG
                H_asym = H_cpu.to(dev)
            H_asym.diagonal().add_(max(max(damp_rel, 0.05) * mean_d, 1e-8))
            dW = torch.linalg.solve(H_asym, WG_diff.T).T
            del H_asym, WG_diff
            W_star = W_rot_64 + asym_alpha * dW
            del dW
        else:
            W_star = W_rot_64.clone()

        blk_imp = diag_h_cpu.view(n_kt, 16).mean(dim=1)
        blk_order = torch.argsort(blk_imp, descending=True).to(dev)
        col_perm_cpu = (blk_order.cpu()[:, None] * 16 + torch.arange(16)[None, :]).reshape(-1)
        col_perm = col_perm_cpu.to(dev)
        H_perm = H_cpu[col_perm_cpu][:, col_perm_cpu].to(dev).contiguous()
        L_up, L_inv = rev_cholesky(H_perm, damp)
        del H_perm
        torch.cuda.empty_cache()

        W_star_perm = W_star[:, col_perm].contiguous()
        h_w = diag_h.clamp(min=1e-12)
        h_rms = torch.sqrt(torch.sum(W_star * W_star * h_w[None, :], dim=1) / torch.sum(h_w)).clamp(min=1e-12)
        rs_init = (h_rms / (TXQ_IH4_STD * TXQ_SCALE_MULT[kS])).float()

        def mk_hrow(rs_cur: Any) -> Any:
            if fout_vec is None:
                return None
            arr = make_fisher_row_weights_np(rs_cur.detach().cpu().numpy(), fout_vec.detach().cpu().numpy(), fisher_power=fisher_power)
            return torch.from_numpy(arr).to(dev).contiguous()

        def run_pass(rs_cur: Any) -> Tuple[Any, Any]:
            W_cur = W_star_perm.clone()
            d_sc = torch.ones(n_mt, device=dev, dtype=torch.float32)
            d_t = torch.empty((n_mt, n_words), device=dev, dtype=torch.int32)
            d_qi = torch.empty((n_mt, 256), device=dev, dtype=torch.float32)
            t_out = torch.empty((n_mt, n_kt, n_words), device=dev, dtype=torch.int32)
            q_out = torch.empty((M_r, K_c), device=dev, dtype=torch.float32)
            inv_rs = (1.0 / rs_cur.clamp(min=1e-12))[:, None]
            rs_64 = rs_cur.double()[:, None]
            d_hr = mk_hrow(rs_cur)
            hr_ptr = d_hr.data_ptr() if d_hr is not None else 0
            for bi in range(n_kt):
                c0 = 16 * bi
                c1 = c0 + 16
                orig_kt = int(blk_order[bi].item())
                L00 = L_up[c0:c1, c0:c1]
                h256 = torch.sum(L00 * L00, dim=1).clamp(min=1e-12).float().repeat(16).contiguous()
                blk_n = (W_cur[:, c0:c1].float() * inv_rs).view(n_mt, 16, 16).contiguous().view(n_mt, 256)
                torch.cuda.synchronize(dev)
                rc = libxq.xq_encode_txq_w16_fisher_cuda_device(
                    blk_n.data_ptr(), d_sc.data_ptr(), h256.data_ptr(), hr_ptr,
                    n_mt, kS, d_t.data_ptr(), d_qi.data_ptr(), 0,
                )
                if rc != 0:
                    raise RuntimeError(f"xq_encode_txq_w16_fisher_cuda_device failed rc={rc}")
                t_out[:, orig_kt, :] = d_t
                qb = d_qi.view(M_r, 16)
                q_out[:, 16 * orig_kt : 16 * orig_kt + 16] = qb
                if c1 < K_c:
                    E_b = W_cur[:, c0:c1] - qb.double() * rs_64
                    W_cur[:, c1:].addmm_(E_b @ L00, L_inv[c0:c1, c1:], beta=1.0, alpha=-1.0)
            return t_out, q_out

        def solve_rs(Qi_64: Any, Hs: Any, Ge: Any) -> Any:
            WG = W_rot_64 @ Ge
            QH = Qi_64 @ Hs
            num = torch.sum(Qi_64 * WG, dim=1)
            den = torch.sum(Qi_64 * QH, dim=1).clamp(min=1e-18)
            r = num / den
            lo, hi = rs_init.double() * 0.50, rs_init.double() * 1.50
            return torch.where(rs_init.double() > 1e-12, torch.clamp(r, lo, hi), torch.zeros_like(r)).float()

        tiles1, qi1 = run_pass(rs_init)
        if K_c > 4096:
            L_up_c, L_inv_c = L_up.cpu(), L_inv.cpu()
            del L_up, L_inv
            torch.cuda.empty_cache()
        Hs_re = H_cpu.to(dev)
        G_eff = (H_cpu + asym_alpha * (G_cpu - H_cpu)).to(dev)
        rs1 = solve_rs(qi1.double(), Hs_re, G_eff)
        best_t, best_q, best_rs = tiles1, qi1, rs1

        # Pass 2 coordinate descent:
        if K_c > 4096:
            del Hs_re, G_eff
            torch.cuda.empty_cache()
            L_up, L_inv = L_up_c.to(dev), L_inv_c.to(dev)
            del L_up_c, L_inv_c
        tiles2, qi2 = run_pass(rs1)
        del L_up, L_inv
        torch.cuda.empty_cache()
        Hs_re = H_cpu.to(dev)
        G_eff = (H_cpu + asym_alpha * (G_cpu - H_cpu)).to(dev)
        rs2 = solve_rs(qi2.double(), Hs_re, G_eff)
        Q1, Q2 = qi1.double() * rs1.double()[:, None], qi2.double() * rs2.double()[:, None]
        l1 = float((torch.sum((Q1 @ Hs_re) * Q1) - 2.0 * torch.sum((W_rot_64 @ G_eff) * Q1)).item())
        l2 = float((torch.sum((Q2 @ Hs_re) * Q2) - 2.0 * torch.sum((W_rot_64 @ G_eff) * Q2)).item())
        if l2 < l1:
            best_t, best_q, best_rs = tiles2, qi2, rs2
        del tiles1, qi1, tiles2, qi2, Q1, Q2, W_star_perm

        # Fixed-RH Exact-Convex Monotonic BCD:
        if bcd_sweeps > 0:
            H_bcd = Hs_re.clone()
            H_bcd.diagonal().add_(damp)
            H_bb_all = torch.stack([H_bcd[16 * kt : 16 * kt + 16, 16 * kt : 16 * kt + 16] for kt in range(n_kt)], dim=0)
            H_bb_invs = torch.linalg.inv(H_bb_all)
            d_hr = mk_hrow(best_rs)
            hr_ptr = d_hr.data_ptr() if d_hr is not None else 0
            d_sc1 = torch.ones(n_mt, device=dev, dtype=torch.float32)
            d_tb = torch.empty((n_mt, n_words), device=dev, dtype=torch.int32)
            d_qb = torch.empty((n_mt, 256), device=dev, dtype=torch.float32)
            for _sw in range(bcd_sweeps):
                Q_cur = (best_q * best_rs[:, None]).double()
                RH = (W_star - Q_cur) @ H_bcd
                inv_rs = torch.where(best_rs > 1e-12, 1.0 / best_rs, torch.zeros_like(best_rs))
                for bi in range(n_kt):
                    kt = int(blk_order[bi].item())
                    c0, c1 = 16 * kt, 16 * kt + 16
                    H_bb = H_bb_all[kt]
                    Q_old_b = Q_cur[:, c0:c1].clone()
                    W_tgt_b = Q_old_b + RH[:, c0:c1] @ H_bb_invs[kt]
                    W_norm = (W_tgt_b.float() * inv_rs[:, None]).view(n_mt, 256).contiguous()
                    h_tile = torch.diagonal(H_bb).clamp(min=1e-12).float().repeat(16).contiguous()
                    torch.cuda.synchronize(dev)
                    rc = libxq.xq_encode_txq_w16_fisher_cuda_device(
                        W_norm.data_ptr(), d_sc1.data_ptr(), h_tile.data_ptr(), hr_ptr,
                        n_mt, kS, d_tb.data_ptr(), d_qb.data_ptr(), 0,
                    )
                    if rc != 0:
                        raise RuntimeError(f"TXQ BCD failed rc={rc}")
                    Q_cand_int = d_qb.view(M_r, 16)
                    Q_cand_b = (Q_cand_int * best_rs[:, None]).double()
                    E_old = W_tgt_b - Q_old_b
                    E_new = W_tgt_b - Q_cand_b
                    err_old = ((E_old @ H_bb) * E_old).sum(dim=1).view(n_mt, 16).sum(dim=1)
                    err_new = ((E_new @ H_bb) * E_new).sum(dim=1).view(n_mt, 16).sum(dim=1)
                    imp_t = err_new < err_old
                    if bool(imp_t.any().item()):
                        imp_r = imp_t.repeat_interleave(16)
                        Q_new_b = torch.where(imp_r[:, None], Q_cand_b, Q_old_b)
                        dQ = Q_new_b - Q_old_b
                        Q_cur[:, c0:c1] = Q_new_b
                        RH -= dQ @ H_bcd[c0:c1, :]
                        best_q[:, c0:c1] = torch.where(imp_r[:, None], Q_cand_int, best_q[:, c0:c1])
                        best_t[:, kt, :] = torch.where(imp_t[:, None], d_tb, best_t[:, kt, :])
                del Q_cur, RH
                best_rs = solve_rs(best_q.double(), Hs_re, G_eff)
            del H_bcd, H_bb_all, H_bb_invs, d_tb, d_qb

        W_hat = rot_inv(best_q * best_rs[:, None], R128_32).half()
        res = {
            "kS": int(kS),
            "Q_int_rot": best_q.round().to(torch.int8).cpu(),
            "row_scale": best_rs.cpu(),
            "tiles_u32": best_t.cpu(),
            "W_hat_fp16": W_hat.cpu(),
        }
        del best_t, best_q, best_rs, W_hat, Hs_re, G_eff, W_rot_64, W_star, H_cpu, G_cpu
        torch.cuda.empty_cache()
        return res

    # 1. Load HF Dense state dict into CPU RAM (FP16 weights, F32 norms/biases):
    if verbose:
        print(f"=== [XQ-Forge v4.0] Loading {hf_root.name} ({meta.n_layers}L, H={meta.hidden_size}, FFN={meta.intermediate_size}, recipe={recipe.name}) ===", flush=True)

    sd: Dict[str, Any] = {}
    sd["token_embd.weight"] = torch.from_numpy(st.read_f32("model.embed_tokens.weight")).half()
    sd["output_norm.weight"] = torch.from_numpy(st.read_f32("model.norm.weight")).float()
    if not meta.tie_word_embeddings and "lm_head.weight" in st:
        sd["output.weight"] = torch.from_numpy(st.read_f32("lm_head.weight")).half()
    for l in range(meta.n_layers):
        hp, gp = f"model.layers.{l}.", f"blk.{l}."
        sd[gp + "attn_norm.weight"] = torch.from_numpy(st.read_f32(hp + "input_layernorm.weight")).float()
        sd[gp + "ffn_norm.weight"] = torch.from_numpy(st.read_f32(hp + "post_attention_layernorm.weight")).float()
        if meta.has_qk_norm:
            sd[gp + "attn_q_norm.weight"] = torch.from_numpy(st.read_f32(hp + "self_attn.q_norm.weight")).float()
            sd[gp + "attn_k_norm.weight"] = torch.from_numpy(st.read_f32(hp + "self_attn.k_norm.weight")).float()
        for g_proj, hf_proj in PROJ_SPECS:
            sd[gp + g_proj + ".weight"] = torch.from_numpy(st.read_f32(hp + hf_proj)).half()
            b_hk = (hp + hf_proj).replace(".weight", ".bias")
            if b_hk in st:
                sd[gp + g_proj + ".bias"] = torch.from_numpy(st.read_f32(b_hk)).float()

    # 2. Mixed-Precision Tier Map (`4*L` Engine-Fused Fisher-Optimal Allocation for v4_b2 / v4_b2_atxq / v4_c2):
    F_out: Optional[Dict[str, Any]] = None
    tier_map: Dict[str, int] = {}
    q_dim = meta.n_head * meta.head_dim
    kv_dim = meta.n_head_kv * meta.head_dim
    proj_shapes = {
        "attn_q": (q_dim, meta.hidden_size),
        "attn_k": (kv_dim, meta.hidden_size),
        "attn_v": (kv_dim, meta.hidden_size),
        "attn_output": (meta.hidden_size, q_dim),
        "ffn_gate": (meta.intermediate_size, meta.hidden_size),
        "ffn_up": (meta.intermediate_size, meta.hidden_size),
        "ffn_down": (meta.hidden_size, meta.intermediate_size),
    }

    fisher_source = "none"
    if recipe.mixed:
        fprof = None
        if fisher_profile_path:
            fp_path = Path(fisher_profile_path).expanduser()
            if not fp_path.is_file():
                raise FileNotFoundError(f"Specified --fisher-profile does not exist: {fisher_profile_path}")
            fprof = torch.load(str(fp_path), map_location="cpu", weights_only=False)
            if not isinstance(fprof, Mapping) or not isinstance(fprof.get("txq_curve"), Mapping):
                raise ValueError(
                    f"Invalid --fisher-profile '{fisher_profile_path}': expected a dict containing 'txq_curve'."
                )
            missing_keys = [
                f"blk.{l}.{pn}"
                for l in range(meta.n_layers)
                for pn, _ in PROJ_SPECS
                if f"blk.{l}.{pn}" not in fprof["txq_curve"]
            ]
            if missing_keys:
                raise ValueError(
                    f"Invalid --fisher-profile '{fisher_profile_path}': missing {len(missing_keys)} tensor curve keys "
                    f"(first: {missing_keys[0]})."
                )
            F_out = fprof.get("F_out")
            fisher_source = str(fp_path)
        else:
            fisher_source = "builtin_empirical"
            # Built-in exact two-sided Fisher + activation-weighted empirical distortion profiler!
            t_pf = time.time()
            if verbose:
                print(f"  [Fisher Profiler] Computing {4 * meta.n_layers}-group sensitivity curve on {min(16, calib_chunks.shape[0])} chunks...", flush=True)
            n_prof = min(16, calib_chunks.shape[0])
            T_pf = min(256, calib_chunks.shape[1])
            cos_p, sin_p = precompute_rope(T_pf, dev0)
            n_rep = meta.n_head // meta.n_head_kv
            # Forward teacher pass to gather exact per-layer input RMS & output sensitivity:
            with torch.no_grad():
                emb0 = sd["token_embd.weight"].to(dev0)
                H_pf = torch.empty((n_prof, T_pf, meta.hidden_size), dtype=torch.float16)
                for ci in range(n_prof):
                    ids = torch.from_numpy(calib_chunks[ci : ci + 1, :T_pf]).to(dev0)
                    H_pf[ci] = F.embedding(ids, emb0)[0].cpu()
                del emb0
                torch.cuda.empty_cache()

                x_e2: Dict[str, Any] = {}
                for l in range(meta.n_layers):
                    p = f"blk.{l}."
                    an = sd[p + "attn_norm.weight"].to(dev0)
                    fn = sd[p + "ffn_norm.weight"].to(dev0)
                    qn = sd[p + "attn_q_norm.weight"].to(dev0) if meta.has_qk_norm else None
                    kn = sd[p + "attn_k_norm.weight"].to(dev0) if meta.has_qk_norm else None
                    wq = sd[p + "attn_q.weight"].to(dev0)
                    wk = sd[p + "attn_k.weight"].to(dev0)
                    wv = sd[p + "attn_v.weight"].to(dev0)
                    wo = sd[p + "attn_output.weight"].to(dev0)
                    bq = sd[p + "attn_q.bias"].to(dev0, dtype=torch.float16) if (p + "attn_q.bias") in sd else None
                    bk = sd[p + "attn_k.bias"].to(dev0, dtype=torch.float16) if (p + "attn_k.bias") in sd else None
                    bv = sd[p + "attn_v.bias"].to(dev0, dtype=torch.float16) if (p + "attn_v.bias") in sd else None
                    bo = sd[p + "attn_output.bias"].to(dev0, dtype=torch.float16) if (p + "attn_output.bias") in sd else None
                    wg = sd[p + "ffn_gate.weight"].to(dev0)
                    wu = sd[p + "ffn_up.weight"].to(dev0)
                    wd = sd[p + "ffn_down.weight"].to(dev0)

                    acc_ai = torch.zeros(meta.hidden_size, device=dev0, dtype=torch.float64)
                    acc_ao = torch.zeros(q_dim, device=dev0, dtype=torch.float64)
                    acc_fi = torch.zeros(meta.hidden_size, device=dev0, dtype=torch.float64)
                    acc_fd = torch.zeros(meta.intermediate_size, device=dev0, dtype=torch.float64)
                    inv_tok = 1.0 / float(n_prof * T_pf)
                    for ci in range(0, n_prof, 2):
                        b = min(2, n_prof - ci)
                        ht = H_pf[ci : ci + b].to(dev0)
                        xn = rms_norm(ht, an)
                        acc_ai += xn.reshape(-1, meta.hidden_size).double().pow(2).sum(dim=0) * inv_tok
                        q = F.linear(xn, wq, bq).view(b, T_pf, meta.n_head, meta.head_dim)
                        k = F.linear(xn, wk, bk).view(b, T_pf, meta.n_head_kv, meta.head_dim)
                        v = F.linear(xn, wv, bv).view(b, T_pf, meta.n_head_kv, meta.head_dim).transpose(1, 2)
                        if qn is not None:
                            q = rms_norm(q, qn)
                            k = rms_norm(k, kn)
                        q = apply_rope(q.transpose(1, 2), cos_p, sin_p)
                        k = apply_rope(k.transpose(1, 2), cos_p, sin_p)
                        at = F.scaled_dot_product_attention(
                            q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), is_causal=True
                        ).transpose(1, 2).contiguous().view(b, T_pf, q_dim)
                        acc_ao += at.reshape(-1, q_dim).double().pow(2).sum(dim=0) * inv_tok
                        hm = ht + F.linear(at, wo, bo)
                        fnt = rms_norm(hm, fn)
                        acc_fi += fnt.reshape(-1, meta.hidden_size).double().pow(2).sum(dim=0) * inv_tok
                        mid = F.silu(F.linear(fnt, wg)) * F.linear(fnt, wu)
                        acc_fd += mid.reshape(-1, meta.intermediate_size).double().pow(2).sum(dim=0) * inv_tok
                        H_pf[ci : ci + b] = (hm + F.linear(mid, wd)).cpu()
                    x_e2[p + "attn_q"] = acc_ai.float().cpu()
                    x_e2[p + "attn_k"] = acc_ai.float().cpu()
                    x_e2[p + "attn_v"] = acc_ai.float().cpu()
                    x_e2[p + "attn_output"] = acc_ao.float().cpu()
                    x_e2[p + "ffn_gate"] = acc_fi.float().cpu()
                    x_e2[p + "ffn_up"] = acc_fi.float().cpu()
                    x_e2[p + "ffn_down"] = acc_fd.float().cpu()
                    del an, fn, qn, kn, wq, wk, wv, wo, bq, bk, bv, bo, wg, wu, wd
                del H_pf
                torch.cuda.empty_cache()

            # Build per-tensor Fisher-calibrated RD curve using boundary-aware role sensitivity * E[||W X||^2]:
            # Empirical SQNR ladder (dB) matching measured XQ v4.0 Gaussian/LLM curves:
            KS_SQNR_DB = {3: 8.40, 4: 11.40, 5: 14.40, 6: 17.40, 7: 20.40, 8: 23.40}
            ROLE_MULT = {
                "attn_q": 1.35, "attn_k": 1.65, "attn_v": 2.10, "attn_output": 1.50,
                "ffn_gate": 1.00, "ffn_up": 1.00, "ffn_down": 1.45,
            }
            curve_gen: Dict[str, Dict[int, Dict[str, Any]]] = {}
            for l in range(meta.n_layers):
                # U-shaped layer prior (first 2 & last 2 layers are highest sensitivity):
                l_mult = 2.40 if (l == 0 or l == meta.n_layers - 1) else (1.50 if (l == 1 or l == meta.n_layers - 2) else 1.00)
                for pn, _ in PROJ_SPECS:
                    key = f"blk.{l}.{pn}"
                    W = sd[key + ".weight"].float()
                    M_r, K_c = W.shape
                    xe = x_e2[key]
                    # Output-variance weighted sensitivity + excess kurtosis heavy-tail multiplier:
                    w2_xe = float(torch.sum((W * W) * xe[None, :]).item())
                    rms = float(torch.sqrt(torch.mean(W * W) + 1e-12).item())
                    kurt = float(torch.mean((W / max(rms, 1e-6)).pow(4)).item())
                    tail_m = max(1.0, min(3.0, math.sqrt(max(1.0, kurt / 3.0))))
                    base_e = w2_xe * ROLE_MULT[pn] * l_mult * tail_m
                    tdict: Dict[int, Dict[str, Any]] = {}
                    for ks, sq_db in KS_SQNR_DB.items():
                        b_txq = (M_r // 16) * (K_c // 16) * (16 * ks) + 4 * M_r
                        tdict[ks] = {
                            "bpw": ks * 0.5 + 0.008,
                            "bytes": b_txq,
                            "fisher_loss": base_e * (10.0 ** (-sq_db / 10.0)),
                        }
                    curve_gen[key] = tdict
            fprof = {"txq_curve": curve_gen, "F_out": None}
            if verbose:
                print(f"  [Fisher Profiler] Done in {time.time() - t_pf:.1f}s!", flush=True)

        curve = fprof["txq_curve"]
        if fam in ("vxq", "atxq"):
            ALL_T = [(3, 4, 2.125, 34), (4, 5, 2.625, 42), (5, 6, 3.125, 50), (6, 7, 3.625, 58), (12, 8, 4.125, 66)]
            cand_t = [t for t in ALL_T if recipe.min_tier <= t[0] <= recipe.max_tier]
            tensor_cands: Dict[str, List[LayerCandidate]] = {}
            for l in range(meta.n_layers):
                for pn, _ in PROJ_SPECS:
                    key = f"blk.{l}.{pn}"
                    M_r, K_c = proj_shapes[pn]
                    tensor_cands[key] = [
                        LayerCandidate(
                            tier_name=f"T{ti}", bpw=bpw,
                            byte_size=M_r * (K_c // 128) * bb,
                            loss_proxy=float(curve[key][ks]["fisher_loss"]),
                        )
                        for ti, ks, bpw, bb in cand_t
                    ]
            fused_groups = build_144_engine_fused_groups(meta.n_layers)
            tot_el = sum(meta.n_layers * m * k for m, k in proj_shapes.values())
            max_bytes = int(round(tot_el * eff_target_bpw / 8.0))
            sel, used_b, tot_l = allocate_fused_group_budget(tensor_cands, fused_groups, max_bytes)
            dist: Dict[int, int] = {}
            for k, c in sel.items():
                ti = int(c.tier_name[1:])
                tier_map[k] = ti
                dist[ti] = dist.get(ti, 0) + 1
            if verbose:
                print(
                    f"  [{4 * meta.n_layers}-Group Engine-Fused {fam.upper()} Allocator] "
                    f"budget={max_bytes / 1e6:.2f} MB | used={used_b / 1e6:.2f} MB ({used_b * 8.0 / tot_el:.3f} bpw) | "
                    f"tensor_dist={dict(sorted(dist.items()))}",
                    flush=True,
                )
        else:
            layer_cands: Dict[str, List[LayerCandidate]] = {}
            for key, tdict in curve.items():
                layer_cands[key] = [
                    LayerCandidate(
                        tier_name=f"kS{ks}", bpw=tdict[ks]["bpw"],
                        byte_size=int(tdict[ks]["bytes"]), loss_proxy=float(tdict[ks]["fisher_loss"]),
                    )
                    for ks in range(recipe.min_tier, recipe.max_tier + 1)
                ]
            tot_el = sum(meta.n_layers * m * k for m, k in proj_shapes.values())
            max_bytes = int(round(tot_el * eff_target_bpw / 8.0))
            sel, used_b, _ = allocate_mixed_precision_budget(layer_cands, max_bytes)
            dist_txq: Dict[int, int] = {}
            for k, c in sel.items():
                ks = int(c.tier_name[2:])
                tier_map[k] = ks
                dist_txq[ks] = dist_txq.get(ks, 0) + 1
            if verbose:
                print(
                    f"  [Mixed TXQ Allocator] budget={max_bytes / 1e6:.2f} MB | used={used_b / 1e6:.2f} MB | "
                    f"kS_dist={dict(sorted(dist_txq.items()))}",
                    flush=True,
                )
    else:
        tier_map = {f"blk.{l}.{pn}": recipe.default_tier for l in range(meta.n_layers) for pn, _ in PROJ_SPECS}

    # 3. Layer-Sequential Asymmetric GPTAQ + Beam-32 LA-6 + Fixed-RH Monotonic BCD:
    R128_0 = build_r128(dev0, torch.float32)
    R128_1 = build_r128(dev1, torch.float32) if dual_gpu else R128_0
    perm_np = xq_codecs.step_col_perm("VXQ" if fam != "atxq" else "ATXQ").reshape(128).astype(np.int64)
    inv_np = np.empty(128, dtype=np.int64)
    for i_p, c_p in enumerate(perm_np):
        inv_np[c_p] = i_p
    sp_0, si_0 = torch.from_numpy(perm_np).to(dev0), torch.from_numpy(inv_np).to(dev0)
    sp_1, si_1 = (torch.from_numpy(perm_np).to(dev1), torch.from_numpy(inv_np).to(dev1)) if dual_gpu else (sp_0, si_0)

    N_ch, T = calib_chunks.shape
    cos0, sin0 = precompute_rope(T, dev0)
    n_rep = meta.n_head // meta.n_head_kv
    inv_N = 2.0 / float(N_ch * T)
    BS = 2

    with torch.no_grad():
        emb0 = sd["token_embd.weight"].to(dev0)
        H_t = torch.empty((N_ch, T, meta.hidden_size), dtype=torch.float16)
        for ci in range(N_ch):
            ids = torch.from_numpy(calib_chunks[ci : ci + 1]).to(dev0)
            H_t[ci] = F.embedding(ids, emb0)[0].cpu()
        H_s = H_t.clone()
        del emb0
        torch.cuda.empty_cache()

        def q_one(key: str, W_t: Any, Hs: Any, Gs: Any, dev: Any = dev0) -> Dict[str, Any]:
            tv = tier_map[key]
            if fam in ("vxq", "atxq"):
                R_d = R128_0 if dev == dev0 else R128_1
                sp_d = sp_0 if dev == dev0 else sp_1
                si_d = si_0 if dev == dev0 else si_1
                return quantize_matrix_trellis_v4(W_t, Hs, Gs, tv, R_d, sp_d, si_d, dev)
            fv = F_out[key] if (F_out is not None and key in F_out) else None
            return quantize_matrix_txq_v4(W_t, Hs, Gs, tv, R128_0, dev0, fout_vec=fv)

        quant_layers: List[Dict[str, Dict[str, Any]]] = []
        t_q0 = time.time()
        for l in range(meta.n_layers):
            t_l = time.time()
            p = f"blk.{l}."
            L_orig = {
                "attn_norm": sd[p + "attn_norm.weight"].to(dev0),
                "ffn_norm": sd[p + "ffn_norm.weight"].to(dev0),
                "q_norm": sd[p + "attn_q_norm.weight"].to(dev0) if meta.has_qk_norm else None,
                "k_norm": sd[p + "attn_k_norm.weight"].to(dev0) if meta.has_qk_norm else None,
                "attn_q": sd[p + "attn_q.weight"].to(dev0),
                "attn_k": sd[p + "attn_k.weight"].to(dev0),
                "attn_v": sd[p + "attn_v.weight"].to(dev0),
                "attn_output": sd[p + "attn_output.weight"].to(dev0),
                "attn_q_bias": sd[p + "attn_q.bias"].to(dev0, dtype=torch.float16) if (p + "attn_q.bias") in sd else None,
                "attn_k_bias": sd[p + "attn_k.bias"].to(dev0, dtype=torch.float16) if (p + "attn_k.bias") in sd else None,
                "attn_v_bias": sd[p + "attn_v.bias"].to(dev0, dtype=torch.float16) if (p + "attn_v.bias") in sd else None,
                "attn_output_bias": sd[p + "attn_output.bias"].to(dev0, dtype=torch.float16) if (p + "attn_output.bias") in sd else None,
                "ffn_gate": sd[p + "ffn_gate.weight"].to(dev0),
                "ffn_up": sd[p + "ffn_up.weight"].to(dev0),
                "ffn_down": sd[p + "ffn_down.weight"].to(dev0),
            }

            H_ai = torch.zeros((meta.hidden_size, meta.hidden_size), device=dev0, dtype=torch.float64)
            G_ai = torch.zeros((meta.hidden_size, meta.hidden_size), device=dev0, dtype=torch.float64)
            for ci in range(0, N_ch, BS):
                b = min(BS, N_ch - ci)
                xt = rot_fwd(rms_norm(H_t[ci : ci + b].to(dev0), L_orig["attn_norm"]).reshape(-1, meta.hidden_size).float(), R128_0).double()
                xs = rot_fwd(rms_norm(H_s[ci : ci + b].to(dev0), L_orig["attn_norm"]).reshape(-1, meta.hidden_size).float(), R128_0).double()
                H_ai += (xs.T @ xs) * inv_N
                G_ai += (xt.T @ xs) * inv_N

            q_projs: Dict[str, Dict[str, Any]] = {}
            if fam in ("vxq", "atxq") and dual_gpu:
                H_ai_1, G_ai_1 = H_ai.to(dev1), G_ai.to(dev1)
                def _run_kv() -> Tuple[Dict[str, Any], Dict[str, Any]]:
                    return (
                        q_one(p + "attn_k", sd[p + "attn_k.weight"], H_ai_1, G_ai_1, dev1),
                        q_one(p + "attn_v", sd[p + "attn_v.weight"], H_ai_1, G_ai_1, dev1),
                    )
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fq = ex.submit(q_one, p + "attn_q", L_orig["attn_q"], H_ai, G_ai, dev0)
                    fkv = ex.submit(_run_kv)
                    q_projs["attn_q"] = fq.result()
                    q_projs["attn_k"], q_projs["attn_v"] = fkv.result()
                del H_ai_1, G_ai_1
            else:
                for pn in ("attn_q", "attn_k", "attn_v"):
                    q_projs[pn] = q_one(p + pn, L_orig[pn], H_ai, G_ai, dev0)
            del H_ai, G_ai

            wq_s = q_projs["attn_q"]["W_hat_fp16"].to(dev0)
            wk_s = q_projs["attn_k"]["W_hat_fp16"].to(dev0)
            wv_s = q_projs["attn_v"]["W_hat_fp16"].to(dev0)

            H_ao = torch.zeros((q_dim, q_dim), device=dev0, dtype=torch.float64)
            G_ao = torch.zeros((q_dim, q_dim), device=dev0, dtype=torch.float64)
            for ci in range(0, N_ch, BS):
                b = min(BS, N_ch - ci)
                xnt = rms_norm(H_t[ci : ci + b].to(dev0), L_orig["attn_norm"])
                qt = F.linear(xnt, L_orig["attn_q"], L_orig["attn_q_bias"]).view(b, T, meta.n_head, meta.head_dim)
                kt = F.linear(xnt, L_orig["attn_k"], L_orig["attn_k_bias"]).view(b, T, meta.n_head_kv, meta.head_dim)
                vt = F.linear(xnt, L_orig["attn_v"], L_orig["attn_v_bias"]).view(b, T, meta.n_head_kv, meta.head_dim).transpose(1, 2)
                if L_orig["q_norm"] is not None:
                    qt = rms_norm(qt, L_orig["q_norm"])
                    kt = rms_norm(kt, L_orig["k_norm"])
                qt, kt = apply_rope(qt.transpose(1, 2), cos0, sin0), apply_rope(kt.transpose(1, 2), cos0, sin0)
                at_t = F.scaled_dot_product_attention(
                    qt, kt.repeat_interleave(n_rep, dim=1), vt.repeat_interleave(n_rep, dim=1), is_causal=True
                ).transpose(1, 2).contiguous().view(-1, q_dim)

                xns = rms_norm(H_s[ci : ci + b].to(dev0), L_orig["attn_norm"])
                qs = F.linear(xns, wq_s, L_orig["attn_q_bias"]).view(b, T, meta.n_head, meta.head_dim)
                ks = F.linear(xns, wk_s, L_orig["attn_k_bias"]).view(b, T, meta.n_head_kv, meta.head_dim)
                vs = F.linear(xns, wv_s, L_orig["attn_v_bias"]).view(b, T, meta.n_head_kv, meta.head_dim).transpose(1, 2)
                if L_orig["q_norm"] is not None:
                    qs = rms_norm(qs, L_orig["q_norm"])
                    ks = rms_norm(ks, L_orig["k_norm"])
                qs, ks = apply_rope(qs.transpose(1, 2), cos0, sin0), apply_rope(ks.transpose(1, 2), cos0, sin0)
                at_s = F.scaled_dot_product_attention(
                    qs, ks.repeat_interleave(n_rep, dim=1), vs.repeat_interleave(n_rep, dim=1), is_causal=True
                ).transpose(1, 2).contiguous().view(-1, q_dim)

                at_tr = rot_fwd(at_t.float(), R128_0).double()
                at_sr = rot_fwd(at_s.float(), R128_0).double()
                H_ao += (at_sr.T @ at_sr) * inv_N
                G_ao += (at_tr.T @ at_sr) * inv_N

            q_projs["attn_output"] = q_one(p + "attn_output", L_orig["attn_output"], H_ao, G_ao, dev0)
            wo_s = q_projs["attn_output"]["W_hat_fp16"].to(dev0)
            del H_ao, G_ao

            H_fi = torch.zeros((meta.hidden_size, meta.hidden_size), device=dev0, dtype=torch.float64)
            G_fi = torch.zeros((meta.hidden_size, meta.hidden_size), device=dev0, dtype=torch.float64)
            H_t_mid = torch.empty_like(H_t)
            H_s_mid = torch.empty_like(H_s)
            for ci in range(0, N_ch, BS):
                b = min(BS, N_ch - ci)
                ht = H_t[ci : ci + b].to(dev0)
                hs = H_s[ci : ci + b].to(dev0)
                xnt = rms_norm(ht, L_orig["attn_norm"])
                qt = F.linear(xnt, L_orig["attn_q"], L_orig["attn_q_bias"]).view(b, T, meta.n_head, meta.head_dim)
                kt = F.linear(xnt, L_orig["attn_k"], L_orig["attn_k_bias"]).view(b, T, meta.n_head_kv, meta.head_dim)
                vt = F.linear(xnt, L_orig["attn_v"], L_orig["attn_v_bias"]).view(b, T, meta.n_head_kv, meta.head_dim).transpose(1, 2)
                if L_orig["q_norm"] is not None:
                    qt, kt = rms_norm(qt, L_orig["q_norm"]), rms_norm(kt, L_orig["k_norm"])
                qt, kt = apply_rope(qt.transpose(1, 2), cos0, sin0), apply_rope(kt.transpose(1, 2), cos0, sin0)
                ht_m = ht + F.linear(
                    F.scaled_dot_product_attention(qt, kt.repeat_interleave(n_rep, dim=1), vt.repeat_interleave(n_rep, dim=1), is_causal=True)
                    .transpose(1, 2).contiguous().view(b, T, q_dim),
                    L_orig["attn_output"],
                    L_orig["attn_output_bias"],
                )
                xns = rms_norm(hs, L_orig["attn_norm"])
                qs = F.linear(xns, wq_s, L_orig["attn_q_bias"]).view(b, T, meta.n_head, meta.head_dim)
                ks = F.linear(xns, wk_s, L_orig["attn_k_bias"]).view(b, T, meta.n_head_kv, meta.head_dim)
                vs = F.linear(xns, wv_s, L_orig["attn_v_bias"]).view(b, T, meta.n_head_kv, meta.head_dim).transpose(1, 2)
                if L_orig["q_norm"] is not None:
                    qs, ks = rms_norm(qs, L_orig["q_norm"]), rms_norm(ks, L_orig["k_norm"])
                qs, ks = apply_rope(qs.transpose(1, 2), cos0, sin0), apply_rope(ks.transpose(1, 2), cos0, sin0)
                hs_m = hs + F.linear(
                    F.scaled_dot_product_attention(qs, ks.repeat_interleave(n_rep, dim=1), vs.repeat_interleave(n_rep, dim=1), is_causal=True)
                    .transpose(1, 2).contiguous().view(b, T, q_dim),
                    wo_s,
                    L_orig["attn_output_bias"],
                )
                H_t_mid[ci : ci + b] = ht_m.cpu()
                H_s_mid[ci : ci + b] = hs_m.cpu()
                fnt = rot_fwd(rms_norm(ht_m, L_orig["ffn_norm"]).reshape(-1, meta.hidden_size).float(), R128_0).double()
                fns = rot_fwd(rms_norm(hs_m, L_orig["ffn_norm"]).reshape(-1, meta.hidden_size).float(), R128_0).double()
                H_fi += (fns.T @ fns) * inv_N
                G_fi += (fnt.T @ fns) * inv_N
            del wq_s, wk_s, wv_s, wo_s

            if fam in ("vxq", "atxq") and dual_gpu:
                H_fi_1, G_fi_1 = H_fi.to(dev1), G_fi.to(dev1)
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fg = ex.submit(q_one, p + "ffn_gate", L_orig["ffn_gate"], H_fi, G_fi, dev0)
                    fu = ex.submit(q_one, p + "ffn_up", sd[p + "ffn_up.weight"], H_fi_1, G_fi_1, dev1)
                    q_projs["ffn_gate"] = fg.result()
                    q_projs["ffn_up"] = fu.result()
                del H_fi_1, G_fi_1
            else:
                q_projs["ffn_gate"] = q_one(p + "ffn_gate", L_orig["ffn_gate"], H_fi, G_fi, dev0)
                q_projs["ffn_up"] = q_one(p + "ffn_up", L_orig["ffn_up"], H_fi, G_fi, dev0)
            wgate_s = q_projs["ffn_gate"]["W_hat_fp16"].to(dev0)
            wup_s = q_projs["ffn_up"]["W_hat_fp16"].to(dev0)
            del H_fi, G_fi

            H_fd = torch.zeros((meta.intermediate_size, meta.intermediate_size), device=dev0, dtype=torch.float64)
            G_fd = torch.zeros((meta.intermediate_size, meta.intermediate_size), device=dev0, dtype=torch.float64)
            for ci in range(0, N_ch, BS):
                b = min(BS, N_ch - ci)
                fnt = rms_norm(H_t_mid[ci : ci + b].to(dev0), L_orig["ffn_norm"])
                fns = rms_norm(H_s_mid[ci : ci + b].to(dev0), L_orig["ffn_norm"])
                mt = rot_fwd((F.silu(F.linear(fnt, L_orig["ffn_gate"])) * F.linear(fnt, L_orig["ffn_up"])).reshape(-1, meta.intermediate_size).float(), R128_0).double()
                ms = rot_fwd((F.silu(F.linear(fns, wgate_s)) * F.linear(fns, wup_s)).reshape(-1, meta.intermediate_size).float(), R128_0).double()
                H_fd += (ms.T @ ms) * inv_N
                G_fd += (mt.T @ ms) * inv_N

            if meta.intermediate_size > 8192:
                H_fd_c, G_fd_c = H_fd.cpu(), G_fd.cpu()
                del H_fd, G_fd
                torch.cuda.empty_cache()
                q_projs["ffn_down"] = q_one(p + "ffn_down", L_orig["ffn_down"], H_fd_c, G_fd_c, dev0)
                del H_fd_c, G_fd_c
            else:
                q_projs["ffn_down"] = q_one(p + "ffn_down", L_orig["ffn_down"], H_fd, G_fd, dev0)
                del H_fd, G_fd
            torch.cuda.empty_cache()
            wdown_s = q_projs["ffn_down"]["W_hat_fp16"].to(dev0)

            for ci in range(0, N_ch, BS):
                b = min(BS, N_ch - ci)
                ht_m = H_t_mid[ci : ci + b].to(dev0)
                hs_m = H_s_mid[ci : ci + b].to(dev0)
                fnt = rms_norm(ht_m, L_orig["ffn_norm"])
                fns = rms_norm(hs_m, L_orig["ffn_norm"])
                H_t[ci : ci + b] = (ht_m + F.linear(F.silu(F.linear(fnt, L_orig["ffn_gate"])) * F.linear(fnt, L_orig["ffn_up"]), L_orig["ffn_down"])).cpu()
                H_s[ci : ci + b] = (hs_m + F.linear(F.silu(F.linear(fns, wgate_s)) * F.linear(fns, wup_s), wdown_s)).cpu()

            for pn in q_projs:
                del q_projs[pn]["W_hat_fp16"]
            quant_layers.append(q_projs)
            del wgate_s, wup_s, wdown_s, H_t_mid, H_s_mid, L_orig
            torch.cuda.empty_cache()
            if verbose and ((l + 1) % 4 == 0 or l == 0 or l == meta.n_layers - 1):
                print(
                    f"  [Layer {l + 1:2d}/{meta.n_layers} {fam.upper()}] {time.time() - t_l:.1f}s "
                    f"(elapsed {time.time() - t_q0:.1f}s)",
                    flush=True,
                )

        # 4. LMHead (`output.weight`) Quantization using exact final hidden-state Hessian:
        q_lmhead: Optional[Dict[str, Any]] = None
        if not meta.tie_word_embeddings and "output.weight" in sd and lmhead_mode in ("vxq4f", "atxq4f", "txq4"):
            t_lh = time.time()
            out_norm = sd["output_norm.weight"].to(dev0)
            H_out = torch.zeros((meta.hidden_size, meta.hidden_size), device=dev0, dtype=torch.float64)
            G_out = torch.zeros((meta.hidden_size, meta.hidden_size), device=dev0, dtype=torch.float64)
            for ci in range(0, N_ch, BS):
                b = min(BS, N_ch - ci)
                ht = rot_fwd(rms_norm(H_t[ci : ci + b].to(dev0), out_norm).reshape(-1, meta.hidden_size).float(), R128_0).double()
                hs = rot_fwd(rms_norm(H_s[ci : ci + b].to(dev0), out_norm).reshape(-1, meta.hidden_size).float(), R128_0).double()
                H_out += (hs.T @ hs) * inv_N
                G_out += (ht.T @ hs) * inv_N
            W_lh = sd["output.weight"]
            M_lh = W_lh.shape[0]
            chunk_rows = 32768
            lh_perm = xq_codecs.step_col_perm("VXQ" if lmhead_mode == "vxq4f" else "ATXQ").reshape(128).astype(np.int64)
            lh_inv = np.empty(128, dtype=np.int64)
            for i_p, c_p in enumerate(lh_perm):
                lh_inv[c_p] = i_p
            lh_sp, lh_si = torch.from_numpy(lh_perm).to(dev0), torch.from_numpy(lh_inv).to(dev0)

            chunks_lh = []
            for r0 in range(0, M_lh, chunk_rows):
                r1 = min(M_lh, r0 + chunk_rows)
                if lmhead_mode == "txq4":
                    c = quantize_matrix_txq_v4(W_lh[r0:r1], H_out.clone(), G_out.clone(), 8, R128_0, dev0)
                else:
                    c = quantize_matrix_trellis_v4(W_lh[r0:r1], H_out.clone(), G_out.clone(), 12, R128_0, lh_sp, lh_si, dev0)
                del c["W_hat_fp16"]
                chunks_lh.append(c)
            if lmhead_mode == "txq4":
                q_lmhead = {
                    "mode": "txq4", "kS": 8, "gguf_t": 117,
                    "Q_int_rot": torch.cat([c["Q_int_rot"] for c in chunks_lh], dim=0),
                    "row_scale": torch.cat([c["row_scale"] for c in chunks_lh], dim=0),
                    "tiles_u32": torch.cat([c["tiles_u32"] for c in chunks_lh], dim=0),
                }
            else:
                q_lmhead = {
                    "mode": lmhead_mode, "tier_idx": 12, "gguf_t": 92 if lmhead_mode == "vxq4f" else 108,
                    "Q_int_rot": torch.cat([c["Q_int_rot"] for c in chunks_lh], dim=0),
                    "blk_scales": torch.cat([c["blk_scales"] for c in chunks_lh], dim=0),
                    "blocks_u8": torch.cat([c["blocks_u8"] for c in chunks_lh], dim=0),
                }
            del H_out, G_out, out_norm
            if verbose:
                print(f"  [LMHead -> {lmhead_mode}] done in {time.time() - t_lh:.1f}s", flush=True)

        # Precompute top-64 teacher logit cache BEFORE deleting H_t if E2E healing is requested:
        tr_idx = None
        tr_prob = None
        if e2e_heal_steps > 0:
            t_tc = time.time()
            out_n = sd["output_norm.weight"].to(dev0)
            w_lm_t = (sd["token_embd.weight"] if meta.tie_word_embeddings else sd["output.weight"]).to(dev0)
            tr_idx = torch.empty((N_ch, T - 1, 64), dtype=torch.int32)
            tr_prob = torch.empty((N_ch, T - 1, 64), dtype=torch.float16)
            for ci in range(N_ch):
                hp = rms_norm(H_t[ci].to(dev0), out_n)[:-1]
                for s0 in range(0, T - 1, 256):
                    s1 = min(T - 1, s0 + 256)
                    z = F.linear(hp[s0:s1], w_lm_t).float()
                    probs = torch.softmax(z, dim=-1)
                    pv, pi = torch.topk(probs, k=64, dim=-1)
                    tr_idx[ci, s0:s1] = pi.to(torch.int32).cpu()
                    tr_prob[ci, s0:s1] = pv.to(torch.float16).cpu()
            del out_n, w_lm_t
            if verbose:
                print(f"  [Teacher Top-64 Cache] {N_ch}x{T} built in {time.time() - t_tc:.1f}s", flush=True)
        del H_t, H_s
        torch.cuda.empty_cache()

    if hasattr(libxq, "xq_txq_release_workspace"):
        libxq.xq_txq_release_workspace()

    # 5. Optional Proximal E2E Forward-KL Healing (`+0 B` scale + norm refinement):
    healed_norms: Dict[str, np.ndarray] = {}
    if e2e_heal_steps > 0 and tr_idx is not None and tr_prob is not None:
        t_eh = time.time()
        split = meta.n_layers // 2 if dual_gpu else meta.n_layers

        class _FrozenLin(nn.Module):
            def __init__(self, qi: Any, sc: Any, f_tag: str, bias: Optional[Any] = None) -> None:
                super().__init__()
                self.f_tag = f_tag
                self.register_buffer("Q_int", qi)
                self.register_buffer("scale0", sc.float().clone())
                if bias is not None:
                    self.register_buffer("bias", bias.float().clone())
                else:
                    self.bias = None
                self.gain = nn.Parameter(torch.ones_like(sc, dtype=torch.float32))

            def eff_scale(self) -> Any:
                return self.scale0 * torch.clamp(self.gain, 0.50, 1.50)

            def forward(self, x: Any, R16: Any) -> Any:
                xr = (x.reshape(-1, 128) @ R16.T).reshape(x.shape)
                se = self.eff_scale()
                if self.f_tag == "txq":
                    c = float(se.detach().abs().max().item())
                    p2 = 2.0 ** math.floor(math.log2(max(c, 1e-5)))
                    y = F.linear((xr.float() * p2).to(torch.float16), self.Q_int.to(torch.float16)) * (se * (1.0 / p2)).to(torch.float16)
                else:
                    s_fp16 = se.half().float()
                    s_ste = se + (s_fp16 - se).detach()
                    M_r, K_c = self.Q_int.shape
                    We = (self.Q_int.view(M_r, K_c // 128, 128).to(torch.float16) * s_ste.unsqueeze(-1).to(torch.float16)).view(M_r, K_c)
                    y = F.linear(xr, We)
                if self.bias is not None:
                    y = y + self.bias.to(y.dtype)
                return y

        class _Blk(nn.Module):
            def __init__(self, l_idx: int) -> None:
                super().__init__()
                p = f"blk.{l_idx}."
                self.register_buffer("an0", sd[p + "attn_norm.weight"].float().clone())
                self.register_buffer("fn0", sd[p + "ffn_norm.weight"].float().clone())
                self.an_g = nn.Parameter(torch.ones_like(self.an0))
                self.fn_g = nn.Parameter(torch.ones_like(self.fn0))
                self.has_qk = meta.has_qk_norm
                if self.has_qk:
                    self.register_buffer("qn0", sd[p + "attn_q_norm.weight"].float().clone())
                    self.register_buffer("kn0", sd[p + "attn_k_norm.weight"].float().clone())
                    self.qn_g = nn.Parameter(torch.ones_like(self.qn0))
                    self.kn_g = nn.Parameter(torch.ones_like(self.kn0))
                sk = "row_scale" if fam == "txq" else "blk_scales"
                for pn, _ in PROJ_SPECS:
                    b_t = sd.get(p + pn + ".bias")
                    setattr(self, pn, _FrozenLin(quant_layers[l_idx][pn]["Q_int_rot"], quant_layers[l_idx][pn][sk], fam, bias=b_t))

            def forward(self, h: Any, cos: Any, sin: Any, R16: Any) -> Any:
                B_b, T_t, _ = h.shape
                xn = rms_norm(h, self.an0 * torch.clamp(self.an_g, 0.5, 1.5))
                q = self.attn_q(xn, R16).view(B_b, T_t, meta.n_head, meta.head_dim)
                k = self.attn_k(xn, R16).view(B_b, T_t, meta.n_head_kv, meta.head_dim)
                v = self.attn_v(xn, R16).view(B_b, T_t, meta.n_head_kv, meta.head_dim).transpose(1, 2)
                if self.has_qk:
                    q = rms_norm(q, self.qn0 * torch.clamp(self.qn_g, 0.5, 1.5))
                    k = rms_norm(k, self.kn0 * torch.clamp(self.kn_g, 0.5, 1.5))
                q, k = apply_rope(q.transpose(1, 2), cos, sin), apply_rope(k.transpose(1, 2), cos, sin)
                at = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), is_causal=True
                ).transpose(1, 2).contiguous().view(B_b, T_t, q_dim)
                h = h + self.attn_output(at, R16)
                fn = rms_norm(h, self.fn0 * torch.clamp(self.fn_g, 0.5, 1.5))
                return h + self.ffn_down(F.silu(self.ffn_gate(fn, R16)) * self.ffn_up(fn, R16), R16)

        class _Student(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                end_dev = dev1 if dual_gpu else dev0
                self.end_dev = end_dev
                self.register_buffer("emb", sd["token_embd.weight"].to(dev0))
                self.register_buffer("on0", sd["output_norm.weight"].float().clone().to(end_dev))
                self.on_g = nn.Parameter(torch.ones_like(self.on0))
                self.R0 = build_r128(dev0, torch.float16)
                self.R1 = build_r128(end_dev, torch.float16)
                self.c0, self.s0 = precompute_rope(T, dev0)
                self.c1, self.s1 = precompute_rope(T, end_dev)
                if q_lmhead is not None:
                    lh_f = "txq" if q_lmhead["mode"] == "txq4" else "vxq"
                    sk = "row_scale" if lh_f == "txq" else "blk_scales"
                    self.lm_xq = _FrozenLin(q_lmhead["Q_int_rot"], q_lmhead[sk], lh_f).to(end_dev)
                    self.lm_raw = None
                else:
                    self.lm_xq = None
                    w_l = sd["token_embd.weight"] if meta.tie_word_embeddings else sd["output.weight"]
                    self.register_buffer("lm_raw", w_l.to(end_dev))
                self.blocks = nn.ModuleList([_Blk(l).to(dev0 if l < split else end_dev) for l in range(meta.n_layers)])

            def lm_logits(self, hs: Any) -> Any:
                if self.lm_xq is not None:
                    return self.lm_xq(hs, self.R1).float()
                return F.linear(hs, self.lm_raw).float()

            def forward(self, x_ids: Any) -> Any:
                h = F.embedding(x_ids, self.emb).detach().requires_grad_(True)
                for l_i, blk in enumerate(self.blocks):
                    if dual_gpu and l_i == split:
                        h = h.to(self.end_dev)
                    c, s = (self.c0, self.s0) if l_i < split else (self.c1, self.s1)
                    R = self.R0 if l_i < split else self.R1
                    h = checkpoint(blk, h, c, s, R, use_reentrant=False)
                return rms_norm(h, self.on0 * torch.clamp(self.on_g, 0.5, 1.5))

        student = _Student()
        sc_p = [p for n, p in student.named_parameters() if n.endswith(".gain")]
        nm_p = [p for n, p in student.named_parameters() if not n.endswith(".gain")]
        all_p = sc_p + nm_p
        opt = torch.optim.AdamW([{"params": sc_p, "lr": 1.5e-3}, {"params": nm_p, "lr": 2.0e-3}], betas=(0.9, 0.99), eps=1e-6)
        warmup = max(5, e2e_heal_steps // 15)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: float(s + 1) / float(warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, e2e_heal_steps - warmup))),
        )
        scaler = torch.amp.GradScaler("cuda", init_scale=256.0, growth_factor=1.5, backoff_factor=0.5, growth_interval=40)
        rng_h = np.random.default_rng(2026)
        accum = min(4, N_ch)
        for step in range(1, e2e_heal_steps + 1):
            opt.zero_grad(set_to_none=True)
            step_kl, bad = 0.0, False
            picks = rng_h.choice(N_ch, size=accum, replace=False)
            for ci in picks:
                x_ids = torch.from_numpy(calib_chunks[ci : ci + 1]).to(dev0)
                hp = student(x_ids)[0, :-1]
                ic = tr_idx[ci].to(student.end_dev)
                pc = tr_prob[ci].to(student.end_dev).float().clamp(min=1e-12)
                tot_kl = 0.0
                for s0 in range(0, T - 1, 256):
                    s1 = min(T - 1, s0 + 256)
                    z = student.lm_logits(hp[s0:s1])
                    log_z = torch.logsumexp(z, dim=-1, keepdim=True)
                    log_ps_top = torch.gather(z, 1, ic[s0:s1].long()) - log_z
                    kl_top = torch.sum(pc[s0:s1] * (torch.log(pc[s0:s1]) - log_ps_top), dim=-1)
                    pt_rest = (1.0 - torch.sum(pc[s0:s1], dim=-1)).clamp(min=0.0)
                    ps_top_sum = torch.sum(torch.exp(log_ps_top), dim=-1).clamp(max=1.0 - 1e-7)
                    log_ps_rest = torch.log((1.0 - ps_top_sum).clamp(min=1e-12))
                    kl_rest = torch.where(pt_rest > 1e-7, pt_rest * (torch.log(pt_rest.clamp(min=1e-12)) - log_ps_rest), torch.zeros_like(pt_rest))
                    tot_kl = tot_kl + torch.sum(kl_top + kl_rest)
                loss = (tot_kl / float(T - 1)) / float(accum)
                if not torch.isfinite(loss):
                    bad = True
                    break
                scaler.scale(loss).backward()
                step_kl += float(loss.item())
            if not bad and prox_lambda > 0.0:
                with torch.no_grad():
                    gs = scaler.get_scale()
                    for p in all_p:
                        if p.grad is not None:
                            p.grad.add_(p.data - 1.0, alpha=(2.0 * prox_lambda * gs / max(1, len(all_p))))
            if bad:
                opt.zero_grad(set_to_none=True)
                scaler.update(max(scaler.get_scale() * 0.5, 1.0))
            else:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()
            if verbose and (step == 1 or step % 40 == 0 or step == e2e_heal_steps):
                print(f"    [E2E Heal {step:3d}/{e2e_heal_steps}] KL={step_kl:.4f} ({time.time() - t_eh:.1f}s)", flush=True)

        # Write healed scales and norms back into `quant_layers` / `q_lmhead` / `healed_norms`:
        with torch.no_grad():
            healed_norms["output_norm.weight"] = (student.on0 * torch.clamp(student.on_g, 0.5, 1.5)).detach().cpu().float().numpy()
            if q_lmhead is not None and student.lm_xq is not None:
                se = student.lm_xq.eff_scale().detach().cpu()
                if q_lmhead["mode"] == "txq4":
                    q_lmhead["row_scale"] = se.float()
                else:
                    M_l, K_l = q_lmhead["Q_int_rot"].shape
                    q_lmhead["blk_scales"] = se.half().float()
                    q_lmhead["blocks_u8"][:, :, :2] = se.half().view(torch.uint8).reshape(M_l, K_l // 128, 2)
            for l_i, blk in enumerate(student.blocks):
                p = f"blk.{l_i}."
                healed_norms[p + "attn_norm.weight"] = (blk.an0 * torch.clamp(blk.an_g, 0.5, 1.5)).detach().cpu().float().numpy()
                healed_norms[p + "ffn_norm.weight"] = (blk.fn0 * torch.clamp(blk.fn_g, 0.5, 1.5)).detach().cpu().float().numpy()
                if blk.has_qk:
                    healed_norms[p + "attn_q_norm.weight"] = (blk.qn0 * torch.clamp(blk.qn_g, 0.5, 1.5)).detach().cpu().float().numpy()
                    healed_norms[p + "attn_k_norm.weight"] = (blk.kn0 * torch.clamp(blk.kn_g, 0.5, 1.5)).detach().cpu().float().numpy()
                for pn, _ in PROJ_SPECS:
                    mod = getattr(blk, pn)
                    se = mod.eff_scale().detach().cpu()
                    if fam == "txq":
                        quant_layers[l_i][pn]["row_scale"] = se.float()
                    else:
                        M_r, K_c = quant_layers[l_i][pn]["Q_int_rot"].shape
                        quant_layers[l_i][pn]["blk_scales"] = se.half().float()
                        quant_layers[l_i][pn]["blocks_u8"][:, :, :2] = se.half().view(torch.uint8).reshape(M_r, K_c // 128, 2)
        del student, opt, sched
        torch.cuda.empty_cache()

    if save_ckpt_path:
        torch.save({"quant_layers": quant_layers, "q_lmhead": q_lmhead, "healed_norms": healed_norms, "tier_map": tier_map}, str(save_ckpt_path))

    # 6. Direct Streaming GGUF v3 Export (ZERO llama.cpp dependency!):
    records: List[Dict[str, Any]] = []
    payloads: Dict[str, Any] = {}

    def add_t(name: str, shape_pt: Tuple[int, ...], gtype: int, fn_bytes: Any) -> None:
        dims_gguf = list(reversed(shape_pt))
        ne = int(math.prod(dims_gguf))
        records.append({
            "name": name, "dims": dims_gguf, "ggml_type": int(gtype),
            "nbytes": calc_tensor_nbytes(ne, int(gtype)), "n_elems": ne,
        })
        payloads[name] = fn_bytes

    def std_bytes(arr_f32: np.ndarray, dt: int) -> bytes:
        if dt == GGML_TYPE_F32:
            return np.ascontiguousarray(arr_f32, dtype="<f4").tobytes()
        if dt == GGML_TYPE_F16:
            return np.ascontiguousarray(arr_f32, dtype="<f2").tobytes()
        if dt == GGML_TYPE_BF16:
            return f32_to_bf16_u16(arr_f32).astype("<u2").tobytes()
        if dt == GGML_TYPE_Q8_0:
            b, _ = quantize_q8_0(arr_f32)
            return b
        raise ValueError(f"Unsupported std dtype {dt}")

    add_t("token_embd.weight", tuple(sd["token_embd.weight"].shape), embd_dtype,
          lambda: std_bytes(sd["token_embd.weight"].float().numpy(), embd_dtype))
    out_n_arr = healed_norms.get("output_norm.weight", sd["output_norm.weight"].float().numpy())
    add_t("output_norm.weight", tuple(out_n_arr.shape), GGML_TYPE_F32, lambda a=out_n_arr: std_bytes(a, GGML_TYPE_F32))

    if not meta.tie_word_embeddings and "output.weight" in sd:
        lh_shape = tuple(sd["output.weight"].shape)
        if q_lmhead is not None:
            if q_lmhead["mode"] == "txq4":
                add_t("output.weight", lh_shape, 117, lambda: q_lmhead["tiles_u32"].contiguous().numpy().view(np.uint8).tobytes())
                add_t("output.weight.row_scale", (lh_shape[0],), GGML_TYPE_F32, lambda: q_lmhead["row_scale"].contiguous().float().numpy().tobytes())
            else:
                add_t("output.weight", lh_shape, int(q_lmhead["gguf_t"]), lambda: q_lmhead["blocks_u8"].contiguous().numpy().tobytes())
        else:
            add_t("output.weight", lh_shape, GGML_TYPE_Q8_0, lambda: std_bytes(sd["output.weight"].float().numpy(), GGML_TYPE_Q8_0))

    base_id = xq_codecs.VXQ_BASE_ID if fam == "vxq" else xq_codecs.ATXQ_BASE_ID
    for l in range(meta.n_layers):
        p = f"blk.{l}."
        for nk in ("attn_norm.weight", "ffn_norm.weight"):
            arr_n = healed_norms.get(p + nk, sd[p + nk].float().numpy())
            add_t(p + nk, tuple(arr_n.shape), GGML_TYPE_F32, lambda a=arr_n: std_bytes(a, GGML_TYPE_F32))
        if meta.has_qk_norm:
            for nk in ("attn_q_norm.weight", "attn_k_norm.weight"):
                arr_n = healed_norms.get(p + nk, sd[p + nk].float().numpy())
                add_t(p + nk, tuple(arr_n.shape), GGML_TYPE_F32, lambda a=arr_n: std_bytes(a, GGML_TYPE_F32))
        for pn, _ in PROJ_SPECS:
            tname = p + pn + ".weight"
            qrec = quant_layers[l][pn]
            shape_w = proj_shapes[pn]
            if fam == "txq":
                gt = 112 + (int(qrec["kS"]) - 3)
                add_t(tname, shape_w, gt, lambda qr=qrec: qr["tiles_u32"].contiguous().numpy().view(np.uint8).tobytes())
                add_t(tname + ".row_scale", (shape_w[0],), GGML_TYPE_F32, lambda qr=qrec: qr["row_scale"].contiguous().float().numpy().tobytes())
            else:
                gt = base_id + int(qrec["tier_idx"])
                add_t(tname, shape_w, gt, lambda qr=qrec: qr["blocks_u8"].contiguous().numpy().tobytes())
            bname = p + pn + ".bias"
            if bname in sd:
                barr = sd[bname].float().numpy()
                add_t(bname, tuple(barr.shape), GGML_TYPE_F32, lambda a=barr: std_bytes(a, GGML_TYPE_F32))

    body_params = sum(meta.n_layers * m * k for m, k in proj_shapes.values())
    body_bytes = sum(
        r["nbytes"] for r in records
        if r["name"].startswith("blk.") and (r["name"].endswith(".weight") or r["name"].endswith(".row_scale")) and "norm" not in r["name"]
    )
    eff_bpw = (body_bytes * 8.0) / max(1, body_params)

    kvs = build_dense_gguf_kvs(hf_root, meta, recipe_name=recipe.name, effective_bpw=eff_bpw, cfg_raw=cfg_raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_size = write_gguf_shard_streaming(out_path, kvs, records, lambda rec: payloads[str(rec["name"])]())
    tier_counts: Dict[str, int] = {}
    for r in records:
        tn = ggml_type_name(int(r["ggml_type"]))
        tier_counts[tn] = tier_counts.get(tn, 0) + 1

    manifest = {
        "pipeline": "xq_forge_v4_gpu",
        "model": meta.model_name,
        "arch": meta.arch_gguf,
        "recipe": recipe.name,
        "output_gguf": str(out_path),
        "file_bytes": total_size,
        "file_gib": round(total_size / (1024 ** 3), 4),
        "body_effective_bpw": round(eff_bpw, 4),
        "n_tensors": len(records),
        "tier_counts": tier_counts,
        "fisher_source": fisher_source,
        "bcd_sweeps": bcd_sweeps,
        "e2e_heal_steps": e2e_heal_steps,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if verbose:
        print(
            f"[XQ-Forge v4.0] Exported {out_path} ({manifest['file_gib']:.3f} GiB, body={eff_bpw:.3f} bpw, "
            f"{len(records)} tensors) in {manifest['elapsed_sec']:.1f}s!",
            flush=True,
        )
    return manifest


# ==============================================================================
# Public Entry Points (`quantize_hf_dense_model` & `quantize_hf_moe_streaming`)
# ==============================================================================

def _lexical_abs(p: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(p))))


def _collect_protected_hf_paths(hf_lex: Path, hf_real: Path) -> set[Path]:
    """Collect both lexical and symlink-resolved target paths of all files inside a source HF checkpoint dir."""
    protected: set[Path] = {hf_lex, hf_real}
    for root in (hf_lex, hf_real):
        if not root.exists():
            continue
        try:
            for dirpath, dirnames, filenames in os.walk(str(root), followlinks=False):
                dp = Path(dirpath)
                for name in (*dirnames, *filenames):
                    ep = dp / name
                    protected.add(_lexical_abs(ep))
                    try:
                        protected.add(ep.resolve())
                    except OSError:
                        pass
        except OSError:
            pass
    return protected


def _validate_dense_output_paths(
    hf_raw: Path,
    out_raw: Path,
    manifest_raw: Path,
    save_ckpt_raw: Optional[Path],
    extra_inputs: Sequence[Optional[str | Path]],
    *,
    force: bool,
) -> None:
    """Fail-closed guard preventing accidental overwrite of source HF checkpoints (incl. symlinks), input files, or existing outputs."""
    hf_lex = _lexical_abs(hf_raw)
    hf_real = hf_raw.expanduser().resolve()
    out_lex = _lexical_abs(out_raw)
    out_real = out_raw.expanduser().resolve()
    if (out_lex.exists() and out_lex.is_dir()) or (out_real.exists() and out_real.is_dir()):
        raise ValueError(f"Dense output path '{out_raw}' is an existing directory; pass a GGUF file path.")

    protected_hf = _collect_protected_hf_paths(hf_lex, hf_real)
    outputs: List[Tuple[str, Path, Path]] = [
        ("output GGUF", out_lex, out_real),
        ("manifest", _lexical_abs(manifest_raw), manifest_raw.expanduser().resolve()),
    ]
    if save_ckpt_raw is not None:
        outputs.append(("--save-ckpt", _lexical_abs(save_ckpt_raw), save_ckpt_raw.expanduser().resolve()))

    input_paths: set[Path] = set()
    for inp in extra_inputs:
        if inp:
            ip = Path(inp)
            input_paths.add(_lexical_abs(ip))
            try:
                input_paths.add(ip.expanduser().resolve())
            except OSError:
                pass

    seen: Dict[Path, str] = {}
    for label, p_lex, p_real in outputs:
        if (
            p_lex == hf_lex or hf_lex in p_lex.parents
            or p_lex == hf_real or hf_real in p_lex.parents
            or p_real == hf_real or hf_real in p_real.parents
            or p_real == hf_lex or hf_lex in p_real.parents
            or p_lex in protected_hf or p_real in protected_hf
        ):
            raise ValueError(
                f"Refusing to write {label} inside or onto source HF checkpoint '{hf_real}': {p_lex} (resolved: {p_real})"
            )
        if p_lex in input_paths or p_real in input_paths:
            raise ValueError(f"Refusing to overwrite input file with {label}: {p_lex}")
        for key in (p_lex, p_real):
            if key in seen and seen[key] != label:
                raise ValueError(f"Output path collision between {seen[key]} and {label}: {key}")
            seen[key] = label
        if (p_lex.exists() or p_real.exists()) and not force:
            raise FileExistsError(
                f"Refusing to overwrite existing {label} '{p_lex}' without --force."
            )


def quantize_hf_dense_model(
    hf_dir: str | Path,
    out_gguf: str | Path,
    *,
    recipe: str = "v4_b2",
    target_bpw: Optional[float] = None,
    lmhead: str = "auto",
    embd_dtype: str = "q8_0",
    lib_path: Optional[str | Path] = None,
    gpus: Sequence[int] = (0,),
    gpus_explicit: bool = False,
    data_free: bool = False,
    calib_tokens_npz: Optional[str | Path] = None,
    calib_npz_key: str = "calib_multi",
    calib_text_file: Optional[str | Path] = None,
    calib_chunks: int = 64,
    calib_seq_len: int = 512,
    asym_alpha: float = 0.25,
    damp_rel: float = 0.01,
    bcd_sweeps: int = 1,
    lookahead: int = 6,
    e2e_heal_steps: int = 0,
    prox_lambda: float = 5e-3,
    fisher_profile_path: Optional[str | Path] = None,
    save_ckpt_path: Optional[str | Path] = None,
    auto_build_lib: bool = True,
    beam: int = 32,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    rk = recipe.strip().lower()
    if rk not in DENSE_RECIPES:
        raise ValueError(f"Unknown recipe '{recipe}'. Available: {', '.join(sorted(DENSE_RECIPES))}")
    rec = DENSE_RECIPES[rk]

    hf_raw = Path(hf_dir)
    out_raw = Path(out_gguf)
    manifest_raw = out_raw.with_suffix(out_raw.suffix + ".xq_manifest.json")
    ckpt_raw = Path(save_ckpt_path) if save_ckpt_path else None
    _validate_dense_output_paths(
        hf_raw, out_raw, manifest_raw, ckpt_raw,
        (calib_tokens_npz, calib_text_file, fisher_profile_path),
        force=force,
    )
    hf_root = hf_raw.expanduser().resolve()
    out_path = out_raw.expanduser().resolve()
    manifest_path = manifest_raw.expanduser().resolve()
    ckpt_path = ckpt_raw.expanduser().resolve() if ckpt_raw else None
    cfg_raw = json.loads((hf_root / "config.json").read_text(encoding="utf-8"))

    emb_map = {"q8_0": GGML_TYPE_Q8_0, "f16": GGML_TYPE_F16, "bf16": GGML_TYPE_BF16, "f32": GGML_TYPE_F32}
    ek = embd_dtype.strip().lower()
    if ek not in emb_map:
        raise ValueError(f"Unknown embd_dtype '{embd_dtype}' (expected q8_0|f16|bf16|f32)")
    emb_dt = emb_map[ek]

    lmh_mode = rec.default_lmhead if lmhead.strip().lower() == "auto" else lmhead.strip().lower()
    if lmh_mode not in ("vxq4f", "atxq4f", "txq4", "q8_0", "none"):
        raise ValueError(f"Unknown lmhead mode '{lmh_mode}' (expected auto|vxq4f|atxq4f|txq4|q8_0|none)")

    if data_free:
        if rec.mixed or target_bpw is not None:
            raise ValueError(
                f"Recipe '{rec.name}' / --target-bpw requires calibrated mixed-precision GPU mode "
                "(cannot be combined with --data-free; use a uniform recipe such as v4_a2, vxq_t4f, atxq_t4f, or atxq_t2)."
            )
        if rec.family == "txq":
            raise ValueError("TXQ recipes require calibrated GPU mode (cannot be combined with --data-free).")
        if e2e_heal_steps > 0:
            raise ValueError("--e2e-heal-steps requires calibrated PyTorch + CUDA GPU mode (cannot be combined with --data-free).")
        if ckpt_path is not None:
            raise ValueError("--save-ckpt requires calibrated PyTorch + CUDA GPU mode (cannot be combined with --data-free).")
        if lmh_mode == "txq4":
            raise ValueError("--lmhead txq4 requires calibrated PyTorch + CUDA GPU mode (cannot be combined with --data-free).")
        if calib_tokens_npz or calib_text_file or fisher_profile_path:
            raise ValueError("Calibration/Fisher arguments cannot be combined with --data-free.")
    elif fisher_profile_path:
        fp_chk = Path(fisher_profile_path).expanduser()
        if not fp_chk.is_file():
            raise FileNotFoundError(f"Specified --fisher-profile does not exist: {fisher_profile_path}")

    with SafetensorsIndex(hf_root) as st:
        meta = parse_hf_dense_config(hf_root, st)

        if not data_free:
            try:
                import torch
                has_cuda = bool(torch.cuda.is_available())
            except ImportError as e:
                raise RuntimeError(
                    f"Calibrated XQ-Forge v4.0 recipe '{rec.name}' requires PyTorch with CUDA ({e}). "
                    "Install PyTorch+CUDA, or pass `--data-free` with a uniform VXQ/ATXQ recipe (e.g. `--recipe v4_a2 --data-free`)."
                ) from e
            if not has_cuda:
                raise RuntimeError(
                    f"Calibrated XQ-Forge v4.0 recipe '{rec.name}' requires a CUDA GPU (torch.cuda.is_available() is False). "
                    "Pass `--data-free` with a uniform VXQ/ATXQ recipe for CPU streaming quantization."
                )
            libxq = resolve_or_build_libxq(lib_path, auto_build=auto_build_lib, verbose=verbose)
            if libxq is None or not hasattr(libxq, "xq_forge_v4_block128_cuda_device"):
                raise RuntimeError(
                    f"Calibrated XQ-Forge v4.0 recipe '{rec.name}' requires libxq_enc.so / xq_enc.dll compiled with CUDA "
                    "(pass --lib <path> or ensure `nvcc` is on PATH). "
                    "For CPU-only uniform encoding, pass `--data-free` with a uniform VXQ/ATXQ recipe."
                )
            calib = load_calibration_chunks(
                hf_root, meta,
                calib_tokens_npz=calib_tokens_npz, calib_npz_key=calib_npz_key,
                calib_text_file=calib_text_file, n_chunks=calib_chunks, seq_len=calib_seq_len,
            )
            manifest = _quantize_hf_dense_gpu_v4(
                hf_root, out_path, meta, cfg_raw, st, rec,
                target_bpw=target_bpw, lmhead_mode=lmh_mode, embd_dtype=emb_dt,
                libxq=libxq, gpu_ids=gpus, calib_chunks=calib,
                asym_alpha=asym_alpha, damp_rel=damp_rel, bcd_sweeps=bcd_sweeps,
                lookahead=lookahead, e2e_heal_steps=e2e_heal_steps, prox_lambda=prox_lambda,
                fisher_profile_path=fisher_profile_path, save_ckpt_path=ckpt_path, verbose=verbose,
            )
        else:
            resolved_df_lib: Optional[str | Path] = lib_path
            if resolved_df_lib is None and gpus_explicit:
                resolved_df_lib = _find_existing_libxq_path(None)
            if resolved_df_lib is None and gpus_explicit:
                raise RuntimeError(
                    f"--gpus {','.join(str(g) for g in gpus)} was explicitly requested in --data-free mode, "
                    "but no compiled native CUDA encoder library (libxq_enc.so / xq_enc.dll) was found. "
                    "Pass --lib <path> (or omit --gpus to use pure-NumPy CPU streaming)."
                )
            manifest = _quantize_hf_dense_data_free(
                hf_root, out_path, meta, cfg_raw, st, rec,
                lmhead_mode=lmh_mode, embd_dtype=emb_dt, libxq=None,
                gpu_ids=gpus, gpus_explicit=gpus_explicit, lib_path=resolved_df_lib,
                beam=beam, verbose=verbose,
            )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def quantize_hf_moe_streaming(
    hf_dir: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "auto",
    tier: str = "VXQ_T2",
    family: str = "vxq",
    auto_mixed_bpw: bool = False,
    target_bpw: Optional[float] = None,
    target_gb: Optional[float] = None,
    dense_q8: bool = False,
    allow_q8_upgrade: bool = False,
    sensitivity_json: Optional[str | Path] = None,
    lib_path: Optional[str | Path] = None,
    gpus: Sequence[int] = (0,),
    gpus_explicit: bool = False,
    max_shard_gb: float = 32.0,
    model_prefix: str = "",
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """1-layer streaming MoE / Gemma-4 HF Safetensors -> native XQ v4.0 (VXQ/ATXQ) or VTQ 1.1 GGUF v3 converter."""
    from convert_hf_to_vtq import convert_hf_checkpoint_to_vtq  # noqa: E402

    hf_lex = _lexical_abs(hf_dir)
    hf_root = Path(hf_dir).expanduser().resolve()
    out_lex = _lexical_abs(out_dir)
    out_root = Path(out_dir).expanduser().resolve()
    protected_hf = _collect_protected_hf_paths(hf_lex, hf_root)
    if (
        out_lex == hf_lex or hf_lex in out_lex.parents or out_lex in hf_lex.parents
        or out_root == hf_root or hf_root in out_root.parents or out_root in hf_root.parents
        or any(
            out_lex == p or out_lex in p.parents or p in out_lex.parents
            or out_root == p or out_root in p.parents or p in out_root.parents
            for p in protected_hf
        )
    ):
        raise ValueError(
            f"Output directory '{out_lex}' overlaps or contains protected source HF files from '{hf_root}'."
        )

    resolved_lib: Optional[str | Path] = lib_path
    uses_xq_native = (
        (auto_mixed_bpw and family.strip().lower() in ("vxq", "atxq"))
        or (not auto_mixed_bpw and tier.strip().upper().startswith(("VXQ", "ATXQ")))
    )
    if resolved_lib is None and uses_xq_native:
        found = _find_existing_libxq_path(None)
        if found is not None:
            resolved_lib = found
    if resolved_lib is None and gpus_explicit:
        raise RuntimeError(
            f"--gpus {','.join(str(g) for g in gpus)} was explicitly requested in --mode moe-stream, "
            "but no compiled native CUDA encoder library (libxq_enc.so / libvtq_enc.so) was found. "
            "Pass --lib <path> (or omit --gpus to use pure-NumPy CPU streaming)."
        )

    return convert_hf_checkpoint_to_vtq(
        hf_dir,
        out_dir,
        arch=arch,
        tier=tier,
        family=family,
        dense_q8=dense_q8,
        auto_mixed_bpw=auto_mixed_bpw,
        target_bpw=target_bpw,
        target_gb=target_gb,
        allow_q8_upgrade=allow_q8_upgrade,
        sensitivity_json=sensitivity_json,
        lib_path=resolved_lib,
        gpu_ids=gpus,
        required_gpu_api=("xq" if uses_xq_native else "vtq") if gpus_explicit else None,
        max_shard_gb=max_shard_gb,
        model_prefix=model_prefix,
        force=force,
        verbose=verbose,
    )
