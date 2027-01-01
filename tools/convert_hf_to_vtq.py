#!/usr/bin/env python3
"""VTQ 1.1 Direct HuggingFace Safetensors -> VTQ GGUF v3 Converter (Zero llama.cpp Dependency).

Directly converts HuggingFace / native safetensors checkpoints into canonical VTQ 1.0/1.1
GGUF v3 shards (GGUF custom types 64..69) without requiring `llama.cpp`, PyTorch, or any
intermediate BF16/FP16 GGUF conversion pass.

Supported Model Families (matching CUDAXceed GGUF loader schemas):
  1. `qwen4exp`     — Qwen4-35B-A3B / Qwen3.8-Flash-Next (GDN + QSA + HyperConnections + MoE + PLE)
  2. `hy_v4_flash`  — Hy4.1-flash (Hybrid Gated-MLA DSA/SWA + iHC + LatentMoE + Engram)
  3. `mistral5`     — Mistral-5 Nano-95B (uniform) & Flash-422B (ragged pruned MXFP4/BF16, GDP + DSA + WideRes)
  4. `deepseek_v41` — DeepSeek-V4.1 (CSA2 + mHC + FP8 32x32 dense + MXFP4/BF16 MoE + Engram)
  5. `gemma4`       — Gemma-4 MoE (26B-A4B, SWA + Global K==V + Router Scales) & Gemma-4 Dense

Supports both:
  - Manual fixed-tier encoding (`--tier 5.1bpw|4.1bpw|3.6bpw|3.1bpw|2.6bpw|2.1bpw`, optional `--dense-q8`), AND
  - Sensitivity-aware mixed-precision auto-allocation (`--auto-mixed-bpw --target-bpw <F> | --target-gb <F>`).

Supports both GPU (`--lib ./libvtq_enc.so --gpus 0,1,...`) and CPU-only (`--cpu` / default when
`--lib` is omitted, via bit-exact `python/vtq_codec.py`).

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent
_PY_DIR = _TOOLS_DIR.parent / "python"
for _p in (str(_TOOLS_DIR), str(_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vtq_hf_common import (  # noqa: E402
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_INT64,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_UINT64,
    SafetensorsIndex,
    VTQEncoderBackend,
    load_hf_tokenizer_kvs,
    plan_sharded_gguf_layout,
    validate_model_prefix,
    write_sharded_gguf,
)
from vtq_mixed_alloc import (  # noqa: E402
    ATXQ_STREAM_TIER_IDS,
    BXQ_MICROSCALE_TIER_IDS,
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_GGML_NVFP4,
    GGML_TYPE_I32,
    GGML_TYPE_MXFP4,
    GGML_TYPE_MXFP8,
    GGML_TYPE_Q8_0,
    GGML_TYPE_VTQ_T2,
    GGML_TYPE_VTQ_T5,
    STREAM_QUANT_TIER_IDS,
    STREAM_TRELLIS_TIER_IDS,
    VTQ_TIER_IDS,
    VXQ_STREAM_TIER_IDS,
    AllocUnit,
    MixedAllocationPlan,
    aggregate_expert_sensitivity,
    allocate_mixed_vtq_plan,
    calc_tensor_nbytes,
    classify_tensor_role,
    compute_weight_sensitivity,
    default_allowed_tiers_for_role,
    ggml_type_bpw,
    ggml_type_name,
    load_sensitivity_json,
    parse_layer_index,
    resolve_tier_id,
)


# =============================================================================
# Planned Tensor Descriptor
# =============================================================================

@dataclasses.dataclass
class PlannedTensor:
    """Lazy tensor plan entry before final dtype assignment & streaming emission."""

    name: str
    # GGUF shape order `[ne0, ne1, ...]` (reversed from PyTorch row-major shape!)
    dims_gguf: tuple[int, ...]
    loader: Callable[[], np.ndarray]
    is_int: bool = False
    force_protected: bool = False
    protected_dtype: int | None = None
    # Optional direct MXFP4 passthrough hook for GPU fast path:
    mxfp4_loader: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None
    # Optional role override:
    role_override: str | None = None


def _pt_shape_to_gguf(shape: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(d) for d in reversed(shape))


def _first_present(st: SafetensorsIndex, candidates: Sequence[str]) -> str | None:
    for c in candidates:
        if c in st:
            return c
    return None


def _resolve_text_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested ``text_config`` on top of root ``cfg`` while preserving root fallbacks."""
    tc = cfg.get("text_config")
    if isinstance(tc, Mapping):
        merged = dict(cfg)
        merged.update(tc)
        return merged
    return dict(cfg)


def _opt_int(d: Mapping[str, Any], *keys: str, default: int = 0) -> int:
    for k in keys:
        val = d.get(k)
        if val is not None:
            return int(val)
    return int(default)


def _opt_float(d: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        val = d.get(k)
        if val is not None:
            return float(val)
    return float(default)


def _extract_fp8_block_size(cfg: Mapping[str, Any], arch: str) -> tuple[int, ...] | None:
    for container in (cfg.get("text_config"), cfg):
        if not isinstance(container, Mapping):
            continue
        qcfg = container.get("quantization_config")
        if isinstance(qcfg, Mapping):
            wbs = qcfg.get("weight_block_size")
            if isinstance(wbs, (list, tuple)) and wbs and all(x is not None for x in wbs):
                return tuple(int(x) for x in wbs)
    if arch == "deepseek_v41":
        return (32, 32)
    return None


def _make_direct_adder(st: SafetensorsIndex, plans: list[PlannedTensor]) -> Callable[..., bool]:
    def add_direct(
        gguf_name: str,
        hf_candidates: Sequence[str],
        *,
        required: bool = False,
        force_prot: bool = False,
        prot_dt: int | None = None,
        squeeze_mid1: bool = False,
        neg_exp: bool = False,
        add_one: bool = False,
        post_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        is_int: bool = False,
    ) -> bool:
        hk = _first_present(st, hf_candidates)
        if hk is None:
            if required:
                raise ValueError(
                    f"Missing required weight tensor for {gguf_name!r}: tried {list(hf_candidates)}"
                )
            return False
        eff_shape = st.logical_shape(hk)
        if squeeze_mid1 and len(eff_shape) == 3 and eff_shape[1] == 1:
            eff_shape = (eff_shape[0], eff_shape[2])

        def _load(
            k: str = hk,
            sq: bool = squeeze_mid1,
            ne: bool = neg_exp,
            ao: bool = add_one,
            pf: Callable[[np.ndarray], np.ndarray] | None = post_fn,
            ii: bool = is_int,
        ) -> np.ndarray:
            if ii:
                _, _, arr_i = st.read_raw(k)
                return np.ascontiguousarray(arr_i.astype(np.int32))
            arr = st.read_f32(k)
            if sq and arr.ndim == 3 and arr.shape[1] == 1:
                arr = arr[:, 0, :]
            if ne:
                arr = -np.exp(arr.astype(np.float32))
            if ao:
                arr = arr.astype(np.float32) + np.float32(1.0)
            if pf is not None:
                arr = np.ascontiguousarray(pf(arr))
            return arr

        plans.append(PlannedTensor(
            name=gguf_name,
            dims_gguf=_pt_shape_to_gguf(eff_shape),
            loader=_load,
            is_int=is_int,
            force_protected=force_prot,
            protected_dtype=prot_dt,
        ))
        return True

    return add_direct


def _gate_to_up_name(name: str) -> str | None:
    if name.endswith(".ffn_gate_exps.weight"):
        return name[: -len(".ffn_gate_exps.weight")] + ".ffn_up_exps.weight"
    if name.endswith(".ffn_gate_exps"):
        return name[: -len(".ffn_gate_exps")] + ".ffn_up_exps"
    return None


def _parse_indexer_type(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return int(val)
    s = str(val).strip().lower()
    if s in ("0", "none", "off", "swa", "sliding", "sliding_attention"):
        return 0
    if s in ("1", "full", "dsa", "full_attention", "global", "sparse"):
        return 1
    return int(s)


def _load_model_config(hf_dir: Path) -> tuple[dict[str, Any], str]:
    """Load `config.json` or Mistral native `params.json`."""
    cfg_p = hf_dir / "config.json"
    if cfg_p.is_file():
        return json.loads(cfg_p.read_text(encoding="utf-8")), "config.json"
    params_p = hf_dir / "params.json"
    if params_p.is_file():
        return json.loads(params_p.read_text(encoding="utf-8")), "params.json"
    raise FileNotFoundError(f"Neither config.json nor params.json found in {hf_dir}")


def detect_architecture(cfg: Mapping[str, Any], cfg_kind: str, st: SafetensorsIndex) -> str:
    """Auto-detect one of the 5 supported architectures from config + tensor keys."""
    if cfg_kind == "params.json":
        if "hybrid_layer_pattern" in cfg or "wide_residual" in cfg or "gdp" in cfg:
            return "mistral5"

    text_cfg = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    mtype = str(text_cfg.get("model_type", cfg.get("model_type", ""))).lower()
    archs = [str(a).lower() for a in cfg.get("architectures", [])]

    if mtype in ("qwen4", "qwen4_moe", "qwen4exp", "qwen3_8", "qwen3_next") or any("qwen4" in a for a in archs):
        return "qwen4exp"
    if mtype in ("hy_v4_flash", "hunyuan_v4", "hy4", "hy4_flash", "hunyuan_v4_flash") or any("hyv4" in a or "hy4" in a for a in archs):
        return "hy_v4_flash"
    if mtype in ("mistral5", "mistral_5", "mistral5_flash", "nemochonk") or "hybrid_layer_pattern" in text_cfg:
        return "mistral5"
    if mtype in ("deepseek_v41", "deepseek_v4", "ds41") or any("deepseekv4" in a for a in archs):
        return "deepseek_v41"
    if mtype in ("gemma4", "gemma4_text") or any("gemma4" in a for a in archs):
        return "gemma4"

    # Fallback heuristic from tensor key signatures:
    keys = st.keys()
    if any("attn_hyper_connection" in k for k in keys):
        return "qwen4exp"
    if any("hc_head" in k or "routed_down_proj" in k for k in keys):
        return "hy_v4_flash"
    if any("wide_res" in k for k in keys):
        return "mistral5"
    if any("attn.wq_a" in k or "hc_attn_fn" in k for k in keys):
        return "deepseek_v41"
    if any("router.per_expert_scale" in k or "layer_scalar" in k for k in keys):
        return "gemma4"
    raise ValueError(f"Unable to auto-detect architecture from model_type={mtype!r} / keys. Pass --arch explicitly.")


# =============================================================================
# Adapter 1: Qwen4-35B-A3B (`qwen4exp`)
# =============================================================================

def _plan_qwen4exp(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    tc = _resolve_text_config(cfg)
    arch = "qwen4exp"

    n_layers = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = _opt_int(tc, "max_position_embeddings", default=262144)
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    head_dim = _opt_int(tc, "head_dim", default=d_model // n_heads)
    v_dim = _opt_int(tc, "value_head_dim", default=head_dim)
    rope_dim = _opt_int(
        tc,
        "rope_dimension_count",
        default=int(round(head_dim * _opt_float(tc, "partial_rotary_factor", default=0.5))),
    )
    rope_theta = _opt_float(tc, "rope_theta", default=10_000_000.0)
    rms_eps = _opt_float(tc, "rms_norm_eps", default=1e-6)

    n_experts = _opt_int(tc, "num_experts", default=256)
    n_used = _opt_int(tc, "num_experts_per_tok", default=8)
    exp_ff = _opt_int(tc, "moe_intermediate_size", default=512)
    shexp_ff = _opt_int(tc, "shared_expert_intermediate_size", default=exp_ff)

    ssm_conv_k = _opt_int(tc, "linear_conv_kernel_dim", "ssm_conv_kernel", default=4)
    ssm_state = _opt_int(tc, "linear_key_head_dim", "ssm_state_size", default=128)
    ssm_groups = _opt_int(tc, "linear_num_key_heads", "ssm_group_count", default=16)
    ssm_dt_rank = _opt_int(tc, "linear_num_value_heads", "ssm_time_step_rank", default=32)
    ssm_v_head = _opt_int(tc, "linear_value_head_dim", default=128)
    ssm_inner = _opt_int(tc, "ssm_inner_size", default=ssm_dt_rank * ssm_v_head)

    full_attn_interval = _opt_int(tc, "full_attention_interval", default=4)
    hc_count = _opt_int(tc, "hyper_connection_count", "hc_count", default=4)
    hc_low_rank = _opt_int(tc, "hyper_connection_low_rank", "hc_low_rank", "hc_lowrank", default=256)

    idx_heads = _opt_int(tc, "indexer_n_heads", "indexer_num_heads", "index_n_heads", default=32)
    idx_kv_heads = _opt_int(tc, "indexer_kv_heads", "indexer_num_kv_heads", "index_kv_heads", default=1)
    idx_dim = _opt_int(tc, "indexer_head_dim", "index_head_dim", default=64)
    idx_topk = _opt_int(tc, "indexer_top_k", "index_topk", "indexer_budget", "token_budget", default=2048)
    qsa_compress = _opt_int(tc, "qsa_compress_ratio", "indexer_compress_ratio", "compress_ratio", default=4)

    if tc.get("compress_ratios") is not None:
        compress_ratios = [int(x) for x in tc["compress_ratios"]]
    elif tc.get("layer_types") is not None:
        compress_ratios = [0 if ("linear" in str(lt).lower() or "gdn" in str(lt).lower()) else qsa_compress for lt in tc["layer_types"]]
    else:
        compress_ratios = [qsa_compress if ((l + 1) % full_attn_interval == 0) else 0 for l in range(n_layers)]

    # Detect HF key prefix (`model.language_model.` vs `model.`):
    pref = "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."

    def _has_ple_weights(layer_idx: int) -> bool:
        lp_i = f"{pref}layers.{layer_idx}"
        return any(
            k in st
            for k in (
                f"{lp_i}.ple.conv1d.weight",
                f"{lp_i}.ple.key_proj.weight",
                f"{lp_i}.per_layer_embedding.conv1d.weight",
                f"{lp_i}.per_layer_embedding.key_proj.weight",
            )
        )

    raw_ple = tc.get("ple_layer_ids") if tc.get("ple_layer_ids") is not None else tc.get("ple_layers", [])
    raw_ple_ids = [int(x) for x in (raw_ple or [])]
    # Official Qwen4 configs encode 1-based ple_layer_ids (e.g. [2] -> layers.1.ple.*), while 0-based configs use [0] -> layers.0.ple.*.
    ple_layers: list[int] = []
    for rid in raw_ple_ids:
        if 0 <= rid < n_layers and _has_ple_weights(rid):
            ple_layers.append(rid)
        elif rid > 0 and (rid - 1) < n_layers and _has_ple_weights(rid - 1):
            ple_layers.append(rid - 1)
        else:
            raise KeyError(
                f"Missing required Qwen4 PLE weights for configured layer id {rid} "
                f"(checked {pref}layers.{rid}.ple.* and {pref}layers.{rid - 1}.ple.*)"
            )

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, hf_dir.name),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_layers),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, d_model),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, ctx_len),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, v_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta),
        (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_experts),
        (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_used),
        (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, exp_ff),
        (f"{arch}.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, shexp_ff),
        (f"{arch}.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_conv_k),
        (f"{arch}.ssm.state_size", GGUF_TYPE_UINT32, ssm_state),
        (f"{arch}.ssm.group_count", GGUF_TYPE_UINT32, ssm_groups),
        (f"{arch}.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_dt_rank),
        (f"{arch}.ssm.inner_size", GGUF_TYPE_UINT32, ssm_inner),
        (f"{arch}.full_attention_interval", GGUF_TYPE_UINT32, full_attn_interval),
        (f"{arch}.hyper_connection.count", GGUF_TYPE_UINT32, hc_count),
        (f"{arch}.hyper_connection.low_rank", GGUF_TYPE_UINT32, hc_low_rank),
        (f"{arch}.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_heads),
        (f"{arch}.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_dim),
        (f"{arch}.attention.indexer.top_k", GGUF_TYPE_UINT32, idx_topk),
        (f"{arch}.attention.compress_ratios", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, compress_ratios)),
        (f"{arch}.attention.recurrent_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [bool(r == 0) for r in compress_ratios])),
    ]
    if "rope_dimension_sections" in tc:
        rds = [int(x) for x in tc["rope_dimension_sections"]]
        kvs.append((f"{arch}.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, rds)))
    else:
        _rp = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), Mapping) else {}
        if isinstance(_rp.get("mrope_section"), (list, tuple)) and _rp["mrope_section"]:
            rds = [int(x) for x in _rp["mrope_section"]]
            if len(rds) == 3:
                rds.append(0)
            kvs.append((f"{arch}.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, rds)))

    # Resolve PLE embedding table first so actual table width feeds embedding_length_per_layer_input:
    plans: list[PlannedTensor] = []
    add_direct = _make_direct_adder(st, plans)
    ple_table_dim: int | None = None

    # Global tensors:
    add_direct("token_embd.weight", [f"{pref}embed_tokens.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_BF16)
    if not add_direct("output.weight", ["lm_head.weight", f"{pref}lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0):
        add_direct("output.weight", [f"{pref}embed_tokens.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_hc_norm.weight", [f"{pref}hyper_connection_mixer.hc_norm.weight", f"{pref}norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
    add_direct("output_hc_down.weight", [f"{pref}hyper_connection_mixer.input_mix_weight_down", f"{pref}hyper_connection_mixer.input_mix_weight_down.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("output_hc_up.weight", [f"{pref}hyper_connection_mixer.input_mix_weight_up", f"{pref}hyper_connection_mixer.input_mix_weight_up.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    if add_direct("per_layer_token_embd.weight", [f"{pref}embed_tokens_per_layer.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16):
        ple_table_dim = int(plans[-1].dims_gguf[0])
    else:
        # Support official Qwen4 sharded PLE embeddings (`ngram_embedding.shard_0`, `shard_1`, ...)
        ple_shard_re = re.compile(r"(?:^|\.)ngram_embedding\.shard_(\d+)(?:\.weight)?$")
        shard_matches: list[tuple[int, str]] = []
        for k in st.keys():
            m = ple_shard_re.search(k)
            if m and (k.startswith(pref) or k.startswith("ngram_embedding.")):
                shard_matches.append((int(m.group(1)), k))
        if shard_matches:
            shard_matches.sort(key=lambda x: x[0])
            ple_keys = [k for _, k in shard_matches]
            first_sh = st.logical_shape(ple_keys[0])
            total_rows = sum(st.logical_shape(k)[0] for k in ple_keys)
            comb_sh = (total_rows,) + first_sh[1:]
            ple_dims = _pt_shape_to_gguf(comb_sh)
            ple_table_dim = int(ple_dims[0])
            plans.append(PlannedTensor(
                name="per_layer_token_embd.weight",
                dims_gguf=ple_dims,
                loader=lambda ks=ple_keys: np.ascontiguousarray(np.concatenate([st.read_f32(k) for k in ks], axis=0)),
                force_protected=True,
                protected_dtype=GGML_TYPE_BF16,
            ))

    if ple_layers:
        ple_cfg = tc.get("ple_config") if isinstance(tc.get("ple_config"), Mapping) else {}
        ple_ngram_sz = _opt_int(tc, "ple_ngram_size", "max_ngram_size", "ngram_size", default=_opt_int(ple_cfg, "max_ngram_size", "ngram_size", default=2))
        ple_heads = _opt_int(tc, "ple_heads_per_ngram", "heads_per_ngram", "ngram_num_heads", "engram_n_head_per_ngram", default=_opt_int(ple_cfg, "heads_per_ngram", "ngram_num_heads", default=8))
        ple_conv_k = _opt_int(tc, "ple_conv_kernel", "ple_conv_kernel_size", default=_opt_int(ple_cfg, "conv_kernel_size", default=4))
        ple_embd_len = ple_table_dim if ple_table_dim is not None else _opt_int(tc, "embedding_length_per_layer_input", "ple_embed_dim", default=256)
        kvs.extend([
            (f"{arch}.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ple_layers)),
            (f"{arch}.ple.ngram_size", GGUF_TYPE_UINT32, ple_ngram_sz),
            (f"{arch}.ple.heads_per_ngram", GGUF_TYPE_UINT32, ple_heads),
            (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, ple_embd_len),
            (f"{arch}.ple.conv_kernel", GGUF_TYPE_UINT32, ple_conv_k),
        ])
        if tc.get("ple_embed_dim") is not None:
            kvs.append((f"{arch}.ple.embed_dim", GGUF_TYPE_UINT32, int(tc["ple_embed_dim"])))
        ple_eos = tc.get("eos_token_id")
        if isinstance(ple_eos, list) and ple_eos:
            ple_eos = ple_eos[0]
        if isinstance(ple_eos, int) and ple_eos >= 0:
            kvs.append((f"{arch}.ple.eos_token_id", GGUF_TYPE_UINT32, int(ple_eos)))
        ple_img = cfg.get("image_token_id", tc.get("image_token_id"))
        if isinstance(ple_img, int) and ple_img >= 0:
            kvs.append((f"{arch}.ple.image_token_id", GGUF_TYPE_UINT32, int(ple_img)))
        ple_l0 = ple_layers[0]
        lp_ple = f"{pref}layers.{ple_l0}"
        for kv_suffix, cfg_keys, st_cands in (
            (
                "layer_multipliers",
                ("layer_multipliers", "ple_layer_multipliers"),
                (f"{lp_ple}.ple.layer_multipliers", f"{lp_ple}.ple.ple_embedding.layer_multipliers"),
            ),
            (
                "head_offsets",
                ("head_offsets", "ngram_heads_offsets", "ple_head_offsets"),
                (f"{lp_ple}.ple.head_offsets", f"{lp_ple}.ple.ngram_heads_offsets", f"{lp_ple}.ple.ple_embedding.head_offsets", f"{lp_ple}.ple.ple_embedding.ngram_heads_offsets"),
            ),
            (
                "head_vocab_sizes",
                ("head_vocab_sizes", "ngram_heads_vocab_sizes", "ple_head_vocab_sizes", "ngram_vocab_sizes"),
                (f"{lp_ple}.ple.head_vocab_sizes", f"{lp_ple}.ple.ngram_heads_vocab_sizes", f"{lp_ple}.ple.ple_embedding.head_vocab_sizes", f"{lp_ple}.ple.ple_embedding.ngram_heads_vocab_sizes"),
            ),
        ):
            flat_ints: list[int] = []
            raw_arr = None
            for ck in cfg_keys:
                if tc.get(ck) is not None:
                    raw_arr = tc[ck]
                    break
                if ple_cfg.get(ck) is not None:
                    raw_arr = ple_cfg[ck]
                    break
            if isinstance(raw_arr, (list, tuple)) and raw_arr:
                for item in raw_arr:
                    if isinstance(item, (list, tuple)):
                        flat_ints.extend(int(v) for v in item)
                    else:
                        flat_ints.append(int(item))
            else:
                st_k = _first_present(st, st_cands)
                if st_k is not None:
                    _, _, arr_raw = st.read_raw(st_k)
                    flat_ints = [int(v) for v in arr_raw.reshape(-1).tolist()]
            if flat_ints:
                arr_t = GGUF_TYPE_UINT64 if all(v >= 0 for v in flat_ints) else GGUF_TYPE_INT64
                kvs.append((f"{arch}.ple.{kv_suffix}", GGUF_TYPE_ARRAY, (arr_t, flat_ints)))
    if "num_nextn_predict_layers" in tc:
        kvs.append((f"{arch}.nextn_predict_layers", GGUF_TYPE_UINT32, int(tc["num_nextn_predict_layers"])))
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=tc, default_pre="qwen4"))

    # Qwen4 GDN stores value heads group-interleaved in HF (`[g0_v0, g0_v1, g1_v0, g1_v1, ...]`),
    # whereas GGML/CUDAXceed `qwen4exp` expects head-major de-interleaved order (`reshape(groups, v_per_k).T`):
    _gdn_v_perm: np.ndarray | None = None
    _gdn_qk_dim = ssm_groups * ssm_state
    _gdn_v_dim = ssm_dt_rank * ssm_v_head
    if ssm_groups > 0 and ssm_dt_rank > ssm_groups and (ssm_dt_rank % ssm_groups) == 0:
        _gdn_v_perm = np.arange(ssm_dt_rank, dtype=np.int64).reshape(ssm_groups, ssm_dt_rank // ssm_groups).T.reshape(ssm_dt_rank)

    def _perm_v_heads_1d_or_rows(arr: np.ndarray) -> np.ndarray:
        if _gdn_v_perm is not None and arr.shape[0] == ssm_dt_rank:
            return arr[_gdn_v_perm]
        return arr

    def _perm_v_blocks_rows(arr: np.ndarray) -> np.ndarray:
        if _gdn_v_perm is not None and arr.ndim == 2 and arr.shape[0] == _gdn_v_dim:
            return arr.reshape(ssm_dt_rank, ssm_v_head, arr.shape[1])[_gdn_v_perm].reshape(arr.shape)
        return arr

    def _perm_qkv_rows(arr: np.ndarray) -> np.ndarray:
        if _gdn_v_perm is not None and arr.ndim == 2 and arr.shape[0] == (2 * _gdn_qk_dim + _gdn_v_dim):
            out = arr.copy()
            out[2 * _gdn_qk_dim :] = arr[2 * _gdn_qk_dim :].reshape(ssm_dt_rank, ssm_v_head, arr.shape[1])[_gdn_v_perm].reshape(_gdn_v_dim, arr.shape[1])
            return out
        return arr

    def _perm_qkvz_rows(arr: np.ndarray) -> np.ndarray:
        if _gdn_v_perm is not None and arr.ndim == 2 and arr.shape[0] == (2 * _gdn_qk_dim + 2 * _gdn_v_dim):
            out = arr.copy()
            v0, v1 = 2 * _gdn_qk_dim, 2 * _gdn_qk_dim + _gdn_v_dim
            out[v0:v1] = arr[v0:v1].reshape(ssm_dt_rank, ssm_v_head, arr.shape[1])[_gdn_v_perm].reshape(_gdn_v_dim, arr.shape[1])
            out[v1:] = arr[v1:].reshape(ssm_dt_rank, ssm_v_head, arr.shape[1])[_gdn_v_perm].reshape(_gdn_v_dim, arr.shape[1])
            return out
        return arr

    def _perm_ba_rows(arr: np.ndarray) -> np.ndarray:
        if _gdn_v_perm is not None and arr.ndim == 2 and arr.shape[0] == (2 * ssm_dt_rank):
            out = arr.copy()
            out[:ssm_dt_rank] = arr[:ssm_dt_rank][_gdn_v_perm]
            out[ssm_dt_rank:] = arr[ssm_dt_rank:][_gdn_v_perm]
            return out
        return arr

    def _perm_v_cols(arr: np.ndarray) -> np.ndarray:
        if _gdn_v_perm is not None and arr.ndim == 2 and arr.shape[1] == _gdn_v_dim:
            return arr.reshape(arr.shape[0], ssm_dt_rank, ssm_v_head)[:, _gdn_v_perm, :].reshape(arr.shape)
        return arr

    for l in range(n_layers):
        lp = f"{pref}layers.{l}"
        gp = f"blk.{l}"
        # HyperConnections (Attention & FFN): Qwen4 RMSNorms are zero-centered (+1.0)!
        for hf_sub, g_sub in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            add_direct(f"{gp}.{g_sub}_norm.weight", [f"{lp}.{hf_sub}.hc_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
            add_direct(f"{gp}.{g_sub}_down.weight", [f"{lp}.{hf_sub}.input_mix_weight_down", f"{lp}.{hf_sub}.input_mix_weight_down.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.{g_sub}_inject.weight", [f"{lp}.{hf_sub}.block_inject_weight", f"{lp}.{hf_sub}.block_inject_weight.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.{g_sub}_up.weight", [f"{lp}.{hf_sub}.input_mix_weight_up", f"{lp}.{hf_sub}.input_mix_weight_up.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if compress_ratios[l] == 0:
            # GDN linear attention layer (V/Z/beta/alpha/A/dt/conv1d/out_proj de-interleaved to head-major order):
            if not add_direct(f"{gp}.attn_qkv_gate.weight", [f"{lp}.linear_attn.in_proj_qkvz.weight"], post_fn=_perm_qkvz_rows):
                add_direct(f"{gp}.attn_qkv.weight", [f"{lp}.linear_attn.in_proj_qkv.weight"], required=True, post_fn=_perm_qkv_rows)
                add_direct(f"{gp}.attn_gate.weight", [f"{lp}.linear_attn.in_proj_z.weight"], post_fn=_perm_v_blocks_rows)
            if not add_direct(f"{gp}.ssm_beta_alpha.weight", [f"{lp}.linear_attn.in_proj_ba.weight"], post_fn=_perm_ba_rows):
                add_direct(f"{gp}.ssm_beta.weight", [f"{lp}.linear_attn.in_proj_b.weight"], post_fn=_perm_v_heads_1d_or_rows)
                add_direct(f"{gp}.ssm_alpha.weight", [f"{lp}.linear_attn.in_proj_a.weight"], post_fn=_perm_v_heads_1d_or_rows)
            add_direct(f"{gp}.ssm_a", [f"{lp}.linear_attn.A_log"], force_prot=True, prot_dt=GGML_TYPE_F32, neg_exp=True, post_fn=_perm_v_heads_1d_or_rows)
            add_direct(f"{gp}.ssm_conv1d.weight", [f"{lp}.linear_attn.conv1d.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, squeeze_mid1=True, post_fn=_perm_qkv_rows)
            add_direct(f"{gp}.ssm_dt.bias", [f"{lp}.linear_attn.dt_bias"], force_prot=True, prot_dt=GGML_TYPE_F32, post_fn=_perm_v_heads_1d_or_rows)
            add_direct(f"{gp}.ssm_norm.weight", [f"{lp}.linear_attn.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ssm_out.weight", [f"{lp}.linear_attn.out_proj.weight"], required=True, post_fn=_perm_v_cols)
        else:
            # QSA full/compressed sparse attention layer:
            add_direct(f"{gp}.attn_q.weight", [f"{lp}.self_attn.q_proj.weight"], required=True)
            add_direct(f"{gp}.attn_k.weight", [f"{lp}.self_attn.k_proj.weight"], required=True)
            add_direct(f"{gp}.attn_v.weight", [f"{lp}.self_attn.v_proj.weight"], required=True)
            add_direct(f"{gp}.attn_q_norm.weight", [f"{lp}.self_attn.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
            add_direct(f"{gp}.attn_k_norm.weight", [f"{lp}.self_attn.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
            add_direct(f"{gp}.attn_output.weight", [f"{lp}.self_attn.o_proj.weight"], required=True)
            has_iq = add_direct(f"{gp}.indexer.q_proj.weight", [f"{lp}.self_attn.indexer.q_proj.weight"])
            has_ik = add_direct(f"{gp}.indexer.k_proj.weight", [f"{lp}.self_attn.indexer.k_proj.weight"])
            if not (has_iq and has_ik):
                fused_iqk = _first_present(st, [f"{lp}.self_attn.indexer.index_qk_proj.weight"])
                if fused_iqk is not None:
                    iqk_sh = st.logical_shape(fused_iqk)
                    q_rows = idx_heads * idx_dim
                    k_rows = idx_kv_heads * idx_dim
                    if len(iqk_sh) != 2 or iqk_sh[0] != (q_rows + k_rows):
                        raise ValueError(
                            f"Unexpected fused indexer shape {iqk_sh} for {fused_iqk}; "
                            f"expected ({q_rows + k_rows}, d_model) from idx_heads={idx_heads}, "
                            f"idx_kv_heads={idx_kv_heads}, idx_dim={idx_dim}."
                        )
                    d_in_idx = iqk_sh[1]
                    if not has_iq:
                        plans.append(PlannedTensor(
                            name=f"{gp}.indexer.q_proj.weight",
                            dims_gguf=(d_in_idx, q_rows),
                            loader=lambda k=fused_iqk, qr=q_rows: np.ascontiguousarray(st.read_f32(k)[:qr, :]),
                        ))
                    if not has_ik:
                        plans.append(PlannedTensor(
                            name=f"{gp}.indexer.k_proj.weight",
                            dims_gguf=(d_in_idx, k_rows),
                            loader=lambda k=fused_iqk, qr=q_rows: np.ascontiguousarray(st.read_f32(k)[qr:, :]),
                        ))
            add_direct(f"{gp}.indexer.q_norm.weight", [f"{lp}.self_attn.indexer.q_layernorm.weight", f"{lp}.self_attn.indexer.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
            add_direct(f"{gp}.indexer.k_norm.weight", [f"{lp}.self_attn.indexer.k_layernorm.weight", f"{lp}.self_attn.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)

        # Shared expert & routers:
        add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.mlp.gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_gate_inp_shexp.weight", [f"{lp}.mlp.shared_expert_gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_gate_shexp.weight", [f"{lp}.mlp.shared_expert.gate_proj.weight"])
        add_direct(f"{gp}.ffn_up_shexp.weight", [f"{lp}.mlp.shared_expert.up_proj.weight"])
        add_direct(f"{gp}.ffn_down_shexp.weight", [f"{lp}.mlp.shared_expert.down_proj.weight"])

        # Routed MoE 3D experts (stacked OR per-expert):
        if n_experts > 0:
            gu_key = f"{lp}.mlp.experts.gate_up_proj"
            dn_key = f"{lp}.mlp.experts.down_proj"
            if gu_key in st or dn_key in st:
                if gu_key not in st or dn_key not in st:
                    missing = [k for k in (gu_key, dn_key) if k not in st]
                    raise KeyError(f"Incomplete fused MoE experts at Qwen4 layer {l}: missing {missing}")
                _, gu_sh = st.info(gu_key)
                _, dn_sh = st.info(dn_key)
                e_cnt, two_ff, d_in = gu_sh
                ff = two_ff // 2
                plans.append(PlannedTensor(
                    name=f"{gp}.ffn_gate_exps.weight",
                    dims_gguf=(d_in, ff, e_cnt),
                    loader=lambda k=gu_key, h=ff: np.ascontiguousarray(st.read_f32(k)[:, :h, :]),
                ))
                plans.append(PlannedTensor(
                    name=f"{gp}.ffn_up_exps.weight",
                    dims_gguf=(d_in, ff, e_cnt),
                    loader=lambda k=gu_key, h=ff: np.ascontiguousarray(st.read_f32(k)[:, h:, :]),
                ))
                plans.append(PlannedTensor(
                    name=f"{gp}.ffn_down_exps.weight",
                    dims_gguf=_pt_shape_to_gguf(dn_sh),
                    loader=lambda k=dn_key: st.read_f32(k),
                ))
            elif f"{lp}.mlp.experts.0.gate_proj.weight" in st:
                for proj, gname in (("gate_proj", "ffn_gate_exps.weight"), ("up_proj", "ffn_up_exps.weight"), ("down_proj", "ffn_down_exps.weight")):
                    keys_e = [f"{lp}.mlp.experts.{e}.{proj}.weight" for e in range(n_experts)]
                    missing_e = [k for k in keys_e if k not in st]
                    if missing_e:
                        raise KeyError(
                            f"Incomplete per-expert MoE weights at Qwen4 layer {l} ({proj}): missing {missing_e[:3]}"
                        )
                    _, e0_sh = st.info(keys_e[0])
                    plans.append(PlannedTensor(
                        name=f"{gp}.{gname}",
                        dims_gguf=(e0_sh[1], e0_sh[0], n_experts),
                        loader=lambda ks=keys_e: np.ascontiguousarray(np.stack([st.read_f32(k) for k in ks], axis=0)),
                    ))
            else:
                raise KeyError(
                    f"Missing required MoE expert weights at Qwen4 layer {l} "
                    f"(expected {gu_key} + {dn_key} or {lp}.mlp.experts.0..{n_experts - 1}.{{gate,up,down}}_proj.weight)"
                )

        # Optional PLE per-layer weights (hash metadata arrays are emitted as GGUF UINT64 KVs above):
        if l in ple_layers:
            add_direct(f"{gp}.ple_conv1d.weight", [f"{lp}.ple.conv1d.weight", f"{lp}.per_layer_embedding.conv1d.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32, squeeze_mid1=True)
            add_direct(f"{gp}.ple_key.weight", [f"{lp}.ple.key_proj.weight", f"{lp}.per_layer_embedding.key_proj.weight"], required=True)
            add_direct(f"{gp}.ple_value.weight", [f"{lp}.ple.value_proj.weight", f"{lp}.per_layer_embedding.value_proj.weight"], required=True)
            add_direct(f"{gp}.ple_norm_conv.weight", [f"{lp}.ple.norm_conv.weight", f"{lp}.per_layer_embedding.norm_conv.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
            add_direct(f"{gp}.ple_norm_key.weight", [f"{lp}.ple.norm_key.weight", f"{lp}.per_layer_embedding.norm_key.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)
            add_direct(f"{gp}.ple_norm_query.weight", [f"{lp}.ple.norm_query.weight", f"{lp}.per_layer_embedding.norm_query.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32, add_one=True)

    return arch, kvs, plans, n_layers


# =============================================================================
# Adapter 2: Hy4.1-flash (`hy_v4_flash`)
# =============================================================================

def _plan_hy_v4_flash(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    arch = "hy_v4_flash"
    tc = _resolve_text_config(cfg)
    n_layers = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = _opt_int(tc, "max_position_embeddings", default=262144)
    ffn_dense = _opt_int(tc, "intermediate_size", default=13824)
    leading_dense = _opt_int(tc, "first_k_dense_replace", "leading_dense_block_count", default=1)

    q_lora = _opt_int(tc, "q_lora_rank", default=1024)
    kv_lora = _opt_int(tc, "kv_lora_rank", default=512)
    qk_nope = _opt_int(tc, "qk_nope_head_dim", default=192)
    qk_rope = _opt_int(tc, "qk_rope_head_dim", default=64)
    v_head_dim = _opt_int(tc, "v_head_dim", default=256)
    qk_head_dim = qk_nope + qk_rope
    rms_eps = _opt_float(tc, "rms_norm_eps", default=1e-5)
    swa_window = _opt_int(tc, "sliding_window", default=512)
    rope_params = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), Mapping) else {}
    rope_dsa_p = (
        rope_params.get("deepseek_sparse_attention")
        if isinstance(rope_params.get("deepseek_sparse_attention"), Mapping)
        else (rope_params.get("full_attention") if isinstance(rope_params.get("full_attention"), Mapping) else {})
    )
    rope_swa_p = rope_params.get("sliding_attention") if isinstance(rope_params.get("sliding_attention"), Mapping) else {}
    rope_theta = _opt_float(rope_dsa_p, "rope_theta", default=_opt_float(tc, "rope_theta", default=10_000.0))
    rope_theta_swa = _opt_float(rope_swa_p, "rope_theta", default=_opt_float(tc, "rope_theta_swa", default=rope_theta))

    if tc.get("sliding_window_pattern") is not None:
        swa_pat = [bool(x) for x in tc["sliding_window_pattern"]]
    elif tc.get("layer_types") is not None:
        swa_pat = ["sliding" in str(lt).lower() or "swa" in str(lt).lower() for lt in tc["layer_types"]]
    else:
        swa_pat = [(l % 2 == 1) for l in range(n_layers)]

    if isinstance(tc.get("num_attention_heads"), list):
        head_counts = [int(x) for x in tc["num_attention_heads"]]
    else:
        h_dsa = _opt_int(tc, "num_attention_heads", default=32)
        h_swa = _opt_int(tc, "swa_num_attention_heads", "num_swa_attention_heads", default=h_dsa)
        head_counts = [h_swa if swa_pat[l] else h_dsa for l in range(n_layers)]

    n_experts = _opt_int(tc, "n_routed_experts", "num_experts", default=512)
    n_used = _opt_int(tc, "num_experts_per_tok", default=16)
    exp_ff = _opt_int(tc, "moe_intermediate_size", default=1536)
    exp_lat = _opt_int(tc, "moe_latent_size", "expert_latent_length", default=exp_ff)
    n_shared = _opt_int(tc, "n_shared_experts", default=1)
    route_scale = _opt_float(tc, "routed_scaling_factor", default=1.0)
    norm_topk = bool(tc.get("norm_topk_prob", True))
    hc_count = _opt_int(tc, "hyper_connection_count", "hc_count", default=4)
    idx_heads = _opt_int(tc, "index_n_heads", "indexer_n_heads", "indexer_num_heads", default=32)
    idx_dim = _opt_int(tc, "index_head_dim", "indexer_head_dim", default=128)
    idx_topk = _opt_int(tc, "index_topk", "indexer_top_k", default=2048)
    raw_idx_types = tc.get("indexer_types")
    if raw_idx_types is not None:
        idx_types = [_parse_indexer_type(x) for x in raw_idx_types]
    else:
        idx_types = [0 if s else 1 for s in swa_pat]
    idx_kpool = _opt_int(tc, "indexer_kpool", default=1)
    raw_clamp = tc.get("swiglu_clamp_exp")
    if isinstance(raw_clamp, list):
        clamp_exp = [float(x) for x in raw_clamp]
    elif raw_clamp is not None:
        clamp_exp = [float(raw_clamp)] * n_layers
    else:
        clamp_exp = [0.0] * n_layers
    raw_ple = (
        tc.get("engram_layer_ids")
        if tc.get("engram_layer_ids") is not None
        else (tc.get("engram_layers") if tc.get("engram_layers") is not None else tc.get("ple_layers", []))
    )
    ple_layers = [int(x) for x in (raw_ple or [])]

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, hf_dir.name),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_layers),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, ctx_len),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, d_model),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, ffn_dense),
        (f"{arch}.leading_dense_block_count", GGUF_TYPE_UINT32, leading_dense),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.attention.head_count", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, head_counts)),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, 1),
        (f"{arch}.attention.q_lora_rank", GGUF_TYPE_UINT32, q_lora),
        (f"{arch}.attention.kv_lora_rank", GGUF_TYPE_UINT32, kv_lora),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, kv_lora + qk_rope),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, kv_lora),
        (f"{arch}.attention.key_length_mla", GGUF_TYPE_UINT32, qk_head_dim),
        (f"{arch}.attention.value_length_mla", GGUF_TYPE_UINT32, v_head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, swa_window),
        (f"{arch}.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, swa_pat)),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, qk_rope),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta),
        (f"{arch}.rope.freq_base_swa", GGUF_TYPE_FLOAT32, rope_theta_swa),
        (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_experts),
        (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_used),
        (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, exp_ff),
        (f"{arch}.expert_latent_length", GGUF_TYPE_UINT32, exp_lat),
        (f"{arch}.expert_shared_count", GGUF_TYPE_UINT32, n_shared),
        (f"{arch}.expert_weights_scale", GGUF_TYPE_FLOAT32, route_scale),
        (f"{arch}.expert_weights_norm", GGUF_TYPE_BOOL, norm_topk),
        (f"{arch}.expert_gating_func", GGUF_TYPE_UINT32, 2),
        (f"{arch}.swiglu_clamp_exp", GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, clamp_exp)),
        (f"{arch}.hyper_connection.count", GGUF_TYPE_UINT32, hc_count),
        (f"{arch}.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_heads),
        (f"{arch}.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_dim),
        (f"{arch}.attention.indexer.top_k", GGUF_TYPE_UINT32, idx_topk),
        (f"{arch}.attention.indexer.types", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, idx_types)),
        (f"{arch}.attention.indexer.kpool", GGUF_TYPE_UINT32, idx_kpool),
    ]
    if ple_layers:
        kvs.extend([
            (f"{arch}.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ple_layers)),
            (f"{arch}.ple.ngram_size", GGUF_TYPE_UINT32, _opt_int(tc, "engram_max_ngram_size", "engram_ngram_size", default=2)),
            (f"{arch}.ple.heads_per_ngram", GGUF_TYPE_UINT32, _opt_int(tc, "engram_n_head_per_ngram", "engram_heads_per_ngram", default=8)),
            (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, _opt_int(tc, "engram_n_embed_per_ngram", "engram_dim", default=256)),
        ])
        if tc.get("engram_pad_id") is not None:
            kvs.append((f"{arch}.ple.pad_token_id", GGUF_TYPE_UINT32, int(tc["engram_pad_id"])))
        if tc.get("engram_seed") is not None:
            kvs.append((f"{arch}.ple.seed", GGUF_TYPE_UINT32, int(tc["engram_seed"])))
        if isinstance(tc.get("engram_vocab_size"), list) and tc["engram_vocab_size"]:
            kvs.append((f"{arch}.ple.vocab_size", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [int(x) for x in tc["engram_vocab_size"]])))
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=tc, default_pre="default"))

    pref = "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."
    plans: list[PlannedTensor] = []
    add_direct = _make_direct_adder(st, plans)

    add_direct("token_embd.weight", [f"{pref}embed_tokens.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_BF16)
    add_direct("output.weight", ["lm_head.weight", f"{pref}lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_norm.weight", [f"{pref}norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
    for part in ("base", "fn", "scale"):
        add_direct(f"output_hc_{part}.weight", [f"{pref}hc_head.hc_head_{part}", f"{pref}hc_head.hc_head_{part}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    for l in range(n_layers):
        lp = f"{pref}layers.{l}"
        gp = f"blk.{l}"
        h_l = head_counts[l]

        add_direct(f"{gp}.attn_norm.weight", [f"{lp}.input_layernorm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.post_attention_norm.weight", [f"{lp}.post_attention_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_norm.weight", [f"{lp}.pre_feedforward_layernorm.weight", f"{lp}.pre_mlp_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.post_ffw_norm.weight", [f"{lp}.post_feedforward_layernorm.weight", f"{lp}.post_mlp_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        for hf_hc, g_hc in (("attn_hc", "hc_attn"), ("mlp_hc", "hc_ffn")):
            for part in ("base", "fn", "scale"):
                add_direct(f"{gp}.{g_hc}_{part}.weight", [f"{lp}.{hf_hc}.{part}", f"{lp}.{hf_hc}.{part}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # MLA projections:
        add_direct(f"{gp}.attn_q_a.weight", [f"{lp}.self_attn.q_a_proj.weight"], required=True)
        add_direct(f"{gp}.attn_q_a_norm.weight", [f"{lp}.self_attn.q_a_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_q_b.weight", [f"{lp}.self_attn.q_b_proj.weight"], required=True)
        add_direct(f"{gp}.attn_kv_a_mqa.weight", [f"{lp}.self_attn.kv_a_proj_with_mqa.weight"], required=True)
        add_direct(f"{gp}.attn_kv_a_norm.weight", [f"{lp}.self_attn.kv_a_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        kv_b_key = f"{lp}.self_attn.kv_b_proj.weight"
        if kv_b_key in st:
            # HF kv_b_proj: [H * (qk_nope + v_head_dim), kv_lora]
            # -> attn_k_b.weight: [H, kv_lora, qk_nope] (GGUF [qk_nope, kv_lora, H])
            # -> attn_v_b.weight: [H, v_head_dim, kv_lora] (GGUF [kv_lora, v_head_dim, H])
            plans.append(PlannedTensor(
                name=f"{gp}.attn_k_b.weight",
                dims_gguf=(qk_nope, kv_lora, h_l),
                loader=lambda k=kv_b_key, h=h_l: np.ascontiguousarray(
                    st.read_f32(k).reshape(h, qk_nope + v_head_dim, kv_lora)[:, :qk_nope, :].transpose(0, 2, 1)
                ),
            ))
            plans.append(PlannedTensor(
                name=f"{gp}.attn_v_b.weight",
                dims_gguf=(kv_lora, v_head_dim, h_l),
                loader=lambda k=kv_b_key, h=h_l: np.ascontiguousarray(
                    st.read_f32(k).reshape(h, qk_nope + v_head_dim, kv_lora)[:, qk_nope:, :]
                ),
            ))
        add_direct(f"{gp}.attn_gate.weight", [f"{lp}.self_attn.gate_proj.weight"])
        add_direct(f"{gp}.attn_output.weight", [f"{lp}.self_attn.o_proj.weight"], required=True)
        add_direct(f"{gp}.attn_sinks", [f"{lp}.self_attn.sinks"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # DSA Indexer:
        if not swa_pat[l]:
            add_direct(f"{gp}.indexer.attn_q_b.weight", [f"{lp}.self_attn.indexer.wq_b.weight"])
            add_direct(f"{gp}.indexer.attn_k.weight", [f"{lp}.self_attn.indexer.wk.weight"])
            add_direct(f"{gp}.indexer.k_norm.weight", [f"{lp}.self_attn.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.indexer.proj.weight", [f"{lp}.self_attn.indexer.weights_proj.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            for comp in ("value", "gate", "ape", "norm"):
                add_direct(f"{gp}.indexer_compressor_{comp}.weight", [f"{lp}.self_attn.indexer.compressor.{comp}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # FFN (Leading dense vs LatentMoE):
        if l < leading_dense:
            add_direct(f"{gp}.ffn_gate.weight", [f"{lp}.mlp.gate_proj.weight"])
            add_direct(f"{gp}.ffn_up.weight", [f"{lp}.mlp.up_proj.weight"])
            add_direct(f"{gp}.ffn_down.weight", [f"{lp}.mlp.down_proj.weight"])
        else:
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.mlp.gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.exp_probs_b.bias", [f"{lp}.mlp.gate.e_score_correction_bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_routed_down.weight", [f"{lp}.mlp.routed_down_proj.weight"])
            add_direct(f"{gp}.ffn_routed_up.weight", [f"{lp}.mlp.routed_up_proj.weight"])
            add_direct(f"{gp}.ffn_gate_shexp.weight", [f"{lp}.mlp.shared_experts.gate_proj.weight"])
            add_direct(f"{gp}.ffn_up_shexp.weight", [f"{lp}.mlp.shared_experts.up_proj.weight"])
            add_direct(f"{gp}.ffn_down_shexp.weight", [f"{lp}.mlp.shared_experts.down_proj.weight"])

            gu_key = f"{lp}.mlp.experts.gate_up_proj"
            dn_key = f"{lp}.mlp.experts.down_proj"
            if gu_key in st and dn_key in st:
                _, gu_sh = st.info(gu_key)
                _, dn_sh = st.info(dn_key)
                e_cnt, two_ff, d_lat = gu_sh
                ff = two_ff // 2
                plans.append(PlannedTensor(
                    name=f"{gp}.ffn_gate_exps.weight",
                    dims_gguf=(d_lat, ff, e_cnt),
                    loader=lambda k=gu_key, h=ff: np.ascontiguousarray(st.read_f32(k)[:, :h, :]),
                ))
                plans.append(PlannedTensor(
                    name=f"{gp}.ffn_up_exps.weight",
                    dims_gguf=(d_lat, ff, e_cnt),
                    loader=lambda k=gu_key, h=ff: np.ascontiguousarray(st.read_f32(k)[:, h:, :]),
                ))
                plans.append(PlannedTensor(
                    name=f"{gp}.ffn_down_exps.weight",
                    dims_gguf=_pt_shape_to_gguf(dn_sh),
                    loader=lambda k=dn_key: st.read_f32(k),
                ))
            elif f"{lp}.mlp.experts.0.gate_proj.weight" in st:
                for proj, gname in (("gate_proj", "ffn_gate_exps.weight"), ("up_proj", "ffn_up_exps.weight"), ("down_proj", "ffn_down_exps.weight")):
                    _, e0_sh = st.info(f"{lp}.mlp.experts.0.{proj}.weight")
                    ks = [f"{lp}.mlp.experts.{e}.{proj}.weight" for e in range(n_experts)]
                    plans.append(PlannedTensor(
                        name=f"{gp}.{gname}",
                        dims_gguf=(e0_sh[1], e0_sh[0], n_experts),
                        loader=lambda keys=ks: np.ascontiguousarray(np.stack([st.read_f32(k) for k in keys], axis=0)),
                    ))

        # Optional Engram per-layer embeddings & projections:
        if l in ple_layers:
            add_direct(
                f"{gp}.engram_embd.weight",
                [
                    f"{lp}.engram.multi_head_embedding.embedding.weight",
                    f"{lp}.engram.embed.weight",
                    f"{lp}.engram.embedding.weight",
                ],
                force_prot=True,
                prot_dt=GGML_TYPE_BF16,
            )
            if f"{lp}.engram.value_proj.weight" in st:
                key_projs = [f"{lp}.engram.key_projs.{i}.weight" for i in range(hc_count) if f"{lp}.engram.key_projs.{i}.weight" in st]
                val_k = f"{lp}.engram.value_proj.weight"
                all_kv = key_projs + [val_k]
                rows_sum = sum(st.info(k)[1][0] for k in all_kv)
                cols_kv = st.info(val_k)[1][1]
                plans.append(PlannedTensor(
                    name=f"{gp}.engram_kv.weight",
                    dims_gguf=(cols_kv, rows_sum),
                    loader=lambda ks=all_kv: np.ascontiguousarray(np.concatenate([st.read_f32(k) for k in ks], axis=0)),
                ))
                add_direct(f"{gp}.engram_kv_b.weight", [f"{lp}.engram.kv_b.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
                nk_k = f"{lp}.engram.norm_key.weight"
                nq_k = f"{lp}.engram.norm_query.weight"
                if nk_k in st and nq_k in st:
                    _, nk_sh = st.info(nk_k)
                    plans.append(PlannedTensor(
                        name=f"{gp}.engram_gate.weight",
                        dims_gguf=_pt_shape_to_gguf(nk_sh),
                        loader=lambda a=nk_k, b=nq_k: (st.read_f32(a) * st.read_f32(b)).astype(np.float32),
                        force_protected=True,
                        protected_dtype=GGML_TYPE_F32,
                    ))
                add_direct(f"{gp}.engram_lookup_norm.weight", [f"{lp}.engram.lookup_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.engram_pre_gamma.weight", [f"{lp}.engram.pre_gamma.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.engram_hc_scale.weight", [f"{lp}.engram.hc_scale.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    return arch, kvs, plans, n_layers


# =============================================================================
# Adapter 3: Mistral-5 (`mistral5` — Nano-95B Uniform & Flash-422B Ragged/MXFP4)
# =============================================================================

def _parse_mistral5_blocks(pattern: str) -> list[tuple[int | None, str | None, int | None, str | None]]:
    """Parse Mistral-5 hybrid_layer_pattern sequentially into `(attn_idx, 'M'|'*'|None, ffn_idx, '-'|'E'|None)`.

    Supports both paired patterns (e.g. `M-*E`) and official Mistral-5 patterns with consecutive
    attention sublayers (e.g. `M-M-M*EM...`), preserving exact native sublayer indices.
    """
    blocks: list[tuple[int | None, str | None, int | None, str | None]] = []
    i = 0
    n = len(pattern)
    if n == 0:
        raise ValueError("Mistral-5 hybrid_layer_pattern must be non-empty")
    while i < n:
        ch = pattern[i]
        if ch in ("M", "*"):
            if i + 1 < n and pattern[i + 1] in ("-", "E"):
                blocks.append((i, ch, i + 1, pattern[i + 1]))
                i += 2
            else:
                blocks.append((i, ch, None, None))
                i += 1
        elif ch in ("-", "E"):
            blocks.append((None, None, i, ch))
            i += 1
        else:
            raise ValueError(f"Unexpected Mistral-5 hybrid_layer_pattern char at {i}: {ch!r}")
    return blocks


def _plan_mistral5(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    arch = "mistral5"
    tc = _resolve_text_config(cfg)
    pattern = str(tc["hybrid_layer_pattern"])
    blocks = _parse_mistral5_blocks(pattern)
    n_blocks = len(blocks)

    d_model = _opt_int(tc, "dim", "hidden_size")
    vocab_size = int(tc["vocab_size"])
    ctx_len = _opt_int(tc, "max_seq_len", "max_position_embeddings", default=262144)
    n_heads = _opt_int(tc, "n_heads", "num_attention_heads")
    n_kv = _opt_int(tc, "n_kv_heads", "num_key_value_heads")
    head_dim = _opt_int(tc, "head_dim", default=256)
    rms_eps = _opt_float(tc, "norm_eps", "rms_norm_eps", default=1e-5)
    ln_eps = _opt_float(tc, "layer_norm_eps", default=1e-5)

    gdp = tc.get("gdp") if isinstance(tc.get("gdp"), Mapping) else {}
    ssm_conv_k = _opt_int(gdp, "conv_kernel_size", "conv_kernel", default=_opt_int(tc, "ssm_conv_kernel", default=4))
    ssm_dt_rank = _opt_int(gdp, "n_v_heads", default=_opt_int(tc, "ssm_time_step_rank", default=32))
    ssm_groups = _opt_int(gdp, "n_qk_heads", "n_k_heads", default=_opt_int(tc, "ssm_group_count", default=16))
    ssm_state = _opt_int(gdp, "qk_head_dim", "state_size", default=_opt_int(tc, "ssm_state_size", default=128))
    gdp_v_hd = _opt_int(gdp, "v_head_dim", default=0)
    ssm_inner = _opt_int(
        gdp,
        "inner_size",
        default=(ssm_dt_rank * gdp_v_hd if gdp_v_hd > 0 else _opt_int(tc, "ssm_inner_size", default=d_model)),
    )
    gdp_hh = _opt_int(gdp, "num_householder", "householder_count", default=3)
    decay_cfg = gdp.get("decay") if isinstance(gdp.get("decay"), Mapping) else {}
    decay_min = _opt_float(decay_cfg, "lower_bound", default=_opt_float(gdp, "decay_min", default=0.0))

    res_cfg = tc.get("residual") if isinstance(tc.get("residual"), Mapping) else {}
    wr = (
        tc.get("wide_residual")
        if isinstance(tc.get("wide_residual"), Mapping)
        else (res_cfg.get("wide_residual") if isinstance(res_cfg.get("wide_residual"), Mapping) else {})
    )
    wr_streams = _opt_int(wr, "num_residuals", "stream_count", default=_opt_int(tc, "wide_residual_streams", default=4))
    wr_max_forget = _opt_float(wr, "max_forget", default=0.99)
    relu_clamp = _opt_float(tc, "squared_relu_tanh_clamp_scale", "relu_sqr_clamp", default=0.0)

    attn_cfg = tc.get("attention") if isinstance(tc.get("attention"), Mapping) else {}
    idx_cfg = (
        tc.get("dsa")
        if isinstance(tc.get("dsa"), Mapping)
        else (
            attn_cfg.get("dsa")
            if isinstance(attn_cfg.get("dsa"), Mapping)
            else (tc.get("indexer") if isinstance(tc.get("indexer"), Mapping) else {})
        )
    )
    idx_heads = _opt_int(idx_cfg, "n_heads", default=_opt_int(tc, "index_n_heads", default=32))
    idx_dim = _opt_int(idx_cfg, "head_dim", default=_opt_int(tc, "index_head_dim", default=128))
    idx_topk = _opt_int(idx_cfg, "topk", "top_k", default=_opt_int(tc, "index_topk", default=2048))

    moe = tc.get("moe") if isinstance(tc.get("moe"), Mapping) else {}
    n_experts = _opt_int(moe, "num_experts", default=_opt_int(tc, "num_experts", default=128))
    n_used = _opt_int(moe, "num_experts_per_tok", default=_opt_int(tc, "num_experts_per_tok", default=8))
    n_shared = _opt_int(moe, "num_shared_experts", default=_opt_int(tc, "num_shared_experts", default=1))
    shexp_ff = _opt_int(moe, "shared_intermediate_size", "shared_expert_hidden_dim", default=_opt_int(tc, "shared_expert_intermediate_size", default=4096))
    exp_ff_default = _opt_int(moe, "expert_hidden_dim", "intermediate_size", default=_opt_int(tc, "moe_intermediate_size", default=4096))
    dense_ff_default = _opt_int(tc, "hidden_dim", "intermediate_size", default=16384)
    exp_lat = _opt_int(moe, "expert_latent_dim", "latent_dim", default=_opt_int(tc, "expert_latent_length", default=768))
    exp_scale = _opt_float(moe, "routed_scale", "weights_scale", default=1.0)
    exp_norm = bool(moe.get("weights_norm", True))
    exp_bias_logits = bool(moe.get("use_load_balancing_bias", moe.get("bias_in_logits", True)))

    kv_heads_arr = [n_kv if a_ch == "*" else 0 for (_, a_ch, _, _) in blocks]
    ff_dense_arr = [dense_ff_default if f_ch == "-" else 0 for (_, _, _, f_ch) in blocks]
    ff_exp_arr = [exp_ff_default if f_ch == "E" else 0 for (_, _, _, f_ch) in blocks]
    idx_types_arr = [1 if a_ch == "*" else 0 for (_, a_ch, _, _) in blocks]

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, hf_dir.name),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_blocks),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, ctx_len),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, d_model),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, kv_heads_arr)),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        (f"{arch}.feed_forward_length", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ff_dense_arr)),
        (f"{arch}.expert_feed_forward_length", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ff_exp_arr)),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, ln_eps),
        (f"{arch}.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_conv_k),
        (f"{arch}.ssm.inner_size", GGUF_TYPE_UINT32, ssm_inner),
        (f"{arch}.ssm.state_size", GGUF_TYPE_UINT32, ssm_state),
        (f"{arch}.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_dt_rank),
        (f"{arch}.ssm.group_count", GGUF_TYPE_UINT32, ssm_groups),
        (f"{arch}.gdp.householder_count", GGUF_TYPE_UINT32, gdp_hh),
        (f"{arch}.wide_residual.stream_count", GGUF_TYPE_UINT32, wr_streams),
        (f"{arch}.wide_residual.max_forget", GGUF_TYPE_FLOAT32, wr_max_forget),
        (f"{arch}.activation.relu_sqr_clamp", GGUF_TYPE_FLOAT32, relu_clamp),
        (f"{arch}.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_heads),
        (f"{arch}.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_dim),
        (f"{arch}.attention.indexer.top_k", GGUF_TYPE_UINT32, idx_topk),
        (f"{arch}.attention.indexer.types", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, idx_types_arr)),
        (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_experts),
        (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_used),
        (f"{arch}.expert_shared_count", GGUF_TYPE_UINT32, n_shared),
        (f"{arch}.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, shexp_ff),
        (f"{arch}.expert_weights_scale", GGUF_TYPE_FLOAT32, exp_scale),
        (f"{arch}.expert_weights_norm", GGUF_TYPE_BOOL, exp_norm),
        (f"{arch}.expert_gating_func", GGUF_TYPE_UINT32, 2),
        (f"{arch}.expert_latent_length", GGUF_TYPE_UINT32, exp_lat),
        (f"{arch}.expert_bias_in_logits", GGUF_TYPE_BOOL, exp_bias_logits),
    ]
    if decay_min > 0.0:
        kvs.append((f"{arch}.ssm.decay_min", GGUF_TYPE_FLOAT32, decay_min))
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=cfg, default_pre="tekken"))

    plans: list[PlannedTensor] = []
    add_direct = _make_direct_adder(st, plans)

    add_direct("token_embd.weight", ["tok_embeddings.weight", "model.embed_tokens.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_BF16)
    add_direct("output.weight", ["output.weight", "lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_norm.weight", ["norm.weight", "model.norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("wide_res_readout.weight", ["wide_res_readout.weight", "model.wide_res_readout.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    for bid, (a_idx, a_ch, f_idx, f_ch) in enumerate(blocks):
        gp = f"blk.{bid}"
        if a_idx is not None and a_ch is not None:
            ap = f"layers.{a_idx}" if f"layers.{a_idx}.attention_norm.weight" in st or f"layers.{a_idx}.norm.weight" in st else f"model.layers.{a_idx}"

            add_direct(f"{gp}.attn_norm.weight", [f"{ap}.attention_norm.weight", f"{ap}.norm.weight", f"{ap}.input_layernorm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
            for wr_p in ("read", "write", "retention"):
                add_direct(f"{gp}.attn_wide_res_{wr_p}.weight", [f"{ap}.wide_res.{wr_p}.weight", f"{ap}.wide_res_{wr_p}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

            if a_ch == "M":
                # GDP linear attention:
                add_direct(f"{gp}.attn_q.weight", [f"{ap}.gdp.q_proj.weight", f"{ap}.attention.wq.weight"], required=True)
                add_direct(f"{gp}.attn_k.weight", [f"{ap}.gdp.k_proj.weight", f"{ap}.attention.wk.weight"], required=True)
                add_direct(f"{gp}.attn_v.weight", [f"{ap}.gdp.v_proj.weight", f"{ap}.attention.wv.weight"], required=True)
                add_direct(f"{gp}.attn_gate.weight", [f"{ap}.gdp.g_proj.weight", f"{ap}.gdp.gate_proj.weight"])
                add_direct(f"{gp}.ssm_out.weight", [f"{ap}.gdp.o_proj.weight", f"{ap}.gdp.out_proj.weight"], required=True)
                add_direct(f"{gp}.ssm_alpha.weight", [f"{ap}.gdp.alpha_proj.weight", f"{ap}.gdp.a_proj.weight"])
                add_direct(f"{gp}.ssm_beta.weight", [f"{ap}.gdp.beta_proj.weight", f"{ap}.gdp.b_proj.weight"])
                if not add_direct(f"{gp}.ssm_conv1d.weight", [f"{ap}.gdp.conv1d.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, squeeze_mid1=True):
                    ckeys = [f"{ap}.gdp.{c}_conv1d.weight" for c in ("q", "k", "v") if f"{ap}.gdp.{c}_conv1d.weight" in st]
                    if len(ckeys) == 3:
                        rows_c = sum(st.logical_shape(k)[0] for k in ckeys)
                        klen = st.logical_shape(ckeys[0])[-1]
                        plans.append(PlannedTensor(
                            name=f"{gp}.ssm_conv1d.weight",
                            dims_gguf=(klen, rows_c),
                            loader=lambda ks=ckeys: np.ascontiguousarray(
                                np.concatenate([st.read_f32(k).reshape(st.logical_shape(k)[0], -1) for k in ks], axis=0)
                            ),
                            force_protected=True,
                            protected_dtype=GGML_TYPE_F32,
                        ))
                add_direct(f"{gp}.ssm_a", [f"{ap}.gdp.A_log"], force_prot=True, prot_dt=GGML_TYPE_F32, neg_exp=True)
                add_direct(f"{gp}.ssm_dt.bias", [f"{ap}.gdp.dt_bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.ssm_norm.weight", [f"{ap}.gdp.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            else:
                # DSA sparse attention + indexer:
                add_direct(f"{gp}.attn_q.weight", [f"{ap}.attention.wq.weight", f"{ap}.self_attn.q_proj.weight"], required=True)
                add_direct(f"{gp}.attn_k.weight", [f"{ap}.attention.wk.weight", f"{ap}.self_attn.k_proj.weight"], required=True)
                add_direct(f"{gp}.attn_v.weight", [f"{ap}.attention.wv.weight", f"{ap}.self_attn.v_proj.weight"], required=True)
                add_direct(f"{gp}.attn_output.weight", [f"{ap}.attention.wo.weight", f"{ap}.self_attn.o_proj.weight"], required=True)
                add_direct(f"{gp}.indexer.attn_q_b.weight", [f"{ap}.attention.indexer.wq_b.weight", f"{ap}.indexer.wq_b.weight"])
                add_direct(f"{gp}.indexer.attn_k.weight", [f"{ap}.attention.indexer.wk.weight", f"{ap}.indexer.wk.weight"])
                add_direct(f"{gp}.indexer.proj.weight", [f"{ap}.attention.indexer.weights_proj.weight", f"{ap}.indexer.weights_proj.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.indexer.q_norm.weight", [f"{ap}.attention.indexer.q_norm.weight", f"{ap}.indexer.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.indexer.q_norm.bias", [f"{ap}.attention.indexer.q_norm.bias", f"{ap}.indexer.q_norm.bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.indexer.k_norm.weight", [f"{ap}.attention.indexer.k_norm.weight", f"{ap}.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
                add_direct(f"{gp}.indexer.k_norm.bias", [f"{ap}.attention.indexer.k_norm.bias", f"{ap}.indexer.k_norm.bias"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if f_idx is None or f_ch is None:
            continue

        fp = f"layers.{f_idx}" if f"layers.{f_idx}.ffn_norm.weight" in st or f"layers.{f_idx}.norm.weight" in st else f"model.layers.{f_idx}"
        # FFN / MoE sublayer:
        add_direct(f"{gp}.ffn_norm.weight", [f"{fp}.ffn_norm.weight", f"{fp}.norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        for wr_p in ("read", "write", "retention"):
            add_direct(f"{gp}.ffn_wide_res_{wr_p}.weight", [f"{fp}.wide_res.{wr_p}.weight", f"{fp}.wide_res_{wr_p}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if f_ch == "-":
            add_direct(f"{gp}.ffn_up.weight", [f"{fp}.feed_forward.w1.weight", f"{fp}.mlp.up_proj.weight"], required=True)
            add_direct(f"{gp}.ffn_down.weight", [f"{fp}.feed_forward.w2.weight", f"{fp}.mlp.down_proj.weight"], required=True)
        else:
            add_direct(f"{gp}.ffn_shortcut_wide_res_read.weight", [f"{fp}.shortcut_wide_res_read.weight", f"{fp}.feed_forward.shortcut_wide_res_read.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_shortcut_norm.weight", [f"{fp}.shortcut_norm.weight", f"{fp}.feed_forward.shortcut_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{fp}.feed_forward.gate.weight", f"{fp}.mlp.gate.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.exp_probs_b.bias", [f"{fp}.feed_forward.gate.bias", f"{fp}.feed_forward.e_score_correction_bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_routed_down.weight", [f"{fp}.feed_forward.routed_down.weight", f"{fp}.feed_forward.down_latent.weight"])
            add_direct(f"{gp}.ffn_routed_norm.weight", [f"{fp}.feed_forward.routed_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_routed_up.weight", [f"{fp}.feed_forward.routed_up.weight", f"{fp}.feed_forward.up_latent.weight"])
            add_direct(f"{gp}.ffn_up_shexp.weight", [f"{fp}.feed_forward.shared_expert.w1.weight", f"{fp}.mlp.shared_expert.up_proj.weight"])
            add_direct(f"{gp}.ffn_down_shexp.weight", [f"{fp}.feed_forward.shared_expert.w2.weight", f"{fp}.mlp.shared_expert.down_proj.weight"])

            # 2-matrix routed experts (supports BOTH uniform Nano-95B and ragged/pruned Flash-422B with MXFP4 or BF16!):
            ep_up_keys = [
                _first_present(st, [f"{fp}.feed_forward.experts.{e}.w1.weight", f"{fp}.mlp.experts.{e}.up_proj.weight"])
                for e in range(n_experts)
            ]
            ep_dn_keys = [
                _first_present(st, [f"{fp}.feed_forward.experts.{e}.w2.weight", f"{fp}.mlp.experts.{e}.down_proj.weight"])
                for e in range(n_experts)
            ]
            if any(k is not None for k in ep_up_keys):
                raw_ffs: list[int] = []
                for k in ep_up_keys:
                    if k is None:
                        raw_ffs.append(0)
                    else:
                        raw_ffs.append(int(st.logical_shape(k)[0]))
                is_ragged = (len(set(raw_ffs)) > 1) or (0 in raw_ffs)
                if not is_ragged:
                    eff_ff = raw_ffs[0]
                    k0_up = ep_up_keys[0]
                    assert k0_up is not None
                    d_lat_eff = int(st.logical_shape(k0_up)[1])

                    def _load_stack(ks: list[str | None]) -> np.ndarray:
                        return np.ascontiguousarray(np.stack([st.read_f32(k) for k in ks if k is not None], axis=0))

                    plans.append(PlannedTensor(
                        name=f"{gp}.ffn_up_exps.weight",
                        dims_gguf=(d_lat_eff, eff_ff, n_experts),
                        loader=lambda ks=ep_up_keys: _load_stack(ks),
                    ))
                    plans.append(PlannedTensor(
                        name=f"{gp}.ffn_down_exps.weight",
                        dims_gguf=(eff_ff, d_lat_eff, n_experts),
                        loader=lambda ks=ep_dn_keys: _load_stack(ks),
                    ))
                else:
                    padded_ffs = [0 if f == 0 else ((f + 127) // 128) * 128 for f in raw_ffs]
                    first_alive_k = next(k for k in ep_up_keys if k is not None)
                    d_lat_eff = int(st.logical_shape(first_alive_k)[1])
                    total_ff = sum(padded_ffs)

                    plans.append(PlannedTensor(
                        name=f"{gp}.ffn_exp_ff",
                        dims_gguf=(n_experts,),
                        loader=lambda pffs=padded_ffs: np.array(pffs, dtype=np.int32),
                        is_int=True,
                        force_protected=True,
                        protected_dtype=GGML_TYPE_I32,
                    ))

                    def _load_ragged_up(ks: list[str | None] = ep_up_keys, pffs: list[int] = padded_ffs, dlat: int = d_lat_eff) -> np.ndarray:
                        parts: list[np.ndarray] = []
                        for k, pf in zip(ks, pffs):
                            if pf == 0 or k is None:
                                continue
                            arr = st.read_f32(k)
                            if arr.shape[0] < pf:
                                pad = np.zeros((pf - arr.shape[0], dlat), dtype=np.float32)
                                arr = np.concatenate([arr, pad], axis=0)
                            parts.append(arr)
                        return np.ascontiguousarray(np.concatenate(parts, axis=0))

                    def _load_ragged_dn(ks: list[str | None] = ep_dn_keys, pffs: list[int] = padded_ffs, dlat: int = d_lat_eff) -> np.ndarray:
                        parts: list[np.ndarray] = []
                        for k, pf in zip(ks, pffs):
                            if pf == 0 or k is None:
                                continue
                            arr = st.read_f32(k)
                            if arr.shape[1] < pf:
                                pad = np.zeros((dlat, pf - arr.shape[1]), dtype=np.float32)
                                arr = np.concatenate([arr, pad], axis=1)
                            parts.append(arr)
                        return np.ascontiguousarray(np.concatenate(parts, axis=1))

                    plans.append(PlannedTensor(
                        name=f"{gp}.ffn_up_exps.weight",
                        dims_gguf=(d_lat_eff, total_ff),
                        loader=_load_ragged_up,
                    ))
                    plans.append(PlannedTensor(
                        name=f"{gp}.ffn_down_exps.weight",
                        dims_gguf=(total_ff, d_lat_eff),
                        loader=_load_ragged_dn,
                    ))

    return arch, kvs, plans, n_blocks


# =============================================================================
# Adapter 4: DeepSeek-V4.1 (`deepseek_v41`)
# =============================================================================

def _plan_deepseek_v41(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    arch = "deepseek_v41"
    tc = _resolve_text_config(cfg)
    n_layers = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = _opt_int(tc, "max_position_embeddings", default=262144)
    ffn_dense = _opt_int(tc, "intermediate_size", default=18432)
    leading_dense = _opt_int(tc, "first_k_dense_replace", default=1)
    exp_ff = _opt_int(tc, "moe_intermediate_size", default=2048)
    shexp_ff = _opt_int(tc, "shared_expert_intermediate_size", default=exp_ff)
    n_experts = _opt_int(tc, "n_routed_experts", "num_experts", default=256)
    n_used = _opt_int(tc, "num_experts_per_tok", default=8)
    n_shared = _opt_int(tc, "n_shared_experts", default=1)
    route_scale = _opt_float(tc, "routed_scaling_factor", default=2.5)
    norm_topk = bool(tc.get("norm_topk_prob", True))
    scoring_func = str(tc.get("scoring_func") or "sigmoid")
    swiglu_limit = _opt_float(tc, "swiglu_limit", default=0.0)

    n_heads = _opt_int(tc, "num_attention_heads", default=128)
    n_kv = _opt_int(tc, "num_key_value_heads", default=n_heads)
    qk_nope = _opt_int(tc, "qk_nope_head_dim", default=128)
    rope_dim = _opt_int(tc, "qk_rope_head_dim", default=64)
    qk_dim = _opt_int(tc, "qk_head_dim", "head_dim", default=qk_nope + rope_dim)
    v_dim = _opt_int(tc, "v_head_dim", "head_dim", default=128)
    q_lora = _opt_int(tc, "q_lora_rank", default=1536)
    o_lora = _opt_int(tc, "o_lora_rank", default=512)
    o_groups = _opt_int(tc, "o_groups", default=4)
    swa_win = _opt_int(tc, "sliding_window", default=4096)
    rms_eps = _opt_float(tc, "rms_norm_eps", default=1e-6)

    rope_theta = _opt_float(tc, "rope_theta", default=10_000.0)
    rope_comp_theta = _opt_float(tc, "compress_rope_theta", default=rope_theta)

    raw_cr = tc.get("csa_compress_ratios") if tc.get("csa_compress_ratios") is not None else tc.get("compress_ratios")
    raw_kv = tc.get("csa_kv_source_layer_ids") if tc.get("csa_kv_source_layer_ids") is not None else tc.get("kv_source_layer_ids")
    raw_idx = tc.get("csa_index_source_layer_ids") if tc.get("csa_index_source_layer_ids") is not None else tc.get("index_source_layer_ids")
    compress_ratios = [int(x) for x in raw_cr] if raw_cr is not None else [4] * n_layers
    kv_src_ids = [int(x) for x in raw_kv] if raw_kv is not None else list(range(n_layers))
    idx_src_ids = [int(x) for x in raw_idx] if raw_idx is not None else list(range(n_layers))
    idx_heads = _opt_int(tc, "index_n_heads", "indexer_n_heads", default=64)
    idx_dim = _opt_int(tc, "index_head_dim", "indexer_head_dim", default=128)
    idx_topk = _opt_int(tc, "index_topk", "indexer_top_k", default=2048)
    cand_src_id = _opt_int(tc, "candidate_source_layer_id", default=0)
    cand_topk_blk = _opt_int(tc, "candidate_topk_blocks", default=64)
    cand_blk_sz = _opt_int(tc, "candidate_block_size", default=64)

    hc_mult = _opt_int(tc, "hc_mult", default=4)
    hc_iters = _opt_int(tc, "hc_sinkhorn_iters", default=4)
    hc_eps = _opt_float(tc, "hc_eps", default=1e-6)

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, hf_dir.name),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, ctx_len),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, d_model),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_layers),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, ffn_dense),
        (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, exp_ff),
        (f"{arch}.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, shexp_ff),
        (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_experts),
        (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_used),
        (f"{arch}.expert_shared_count", GGUF_TYPE_UINT32, n_shared),
        (f"{arch}.expert_weights_scale", GGUF_TYPE_FLOAT32, route_scale),
        (f"{arch}.expert_weights_norm", GGUF_TYPE_BOOL, norm_topk),
        (f"{arch}.expert_scoring_func", GGUF_TYPE_STRING, scoring_func),
        (f"{arch}.swiglu_limit", GGUF_TYPE_FLOAT32, swiglu_limit),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, qk_dim),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, v_dim),
        (f"{arch}.attention.q_lora_rank", GGUF_TYPE_UINT32, q_lora),
        (f"{arch}.attention.o_lora_rank", GGUF_TYPE_UINT32, o_lora),
        (f"{arch}.attention.o_groups", GGUF_TYPE_UINT32, o_groups),
        (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, swa_win),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta),
        (f"{arch}.rope.compress_freq_base", GGUF_TYPE_FLOAT32, rope_comp_theta),
        (f"{arch}.csa.compress_ratios", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, compress_ratios)),
        (f"{arch}.csa.kv_source_layer_ids", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, kv_src_ids)),
        (f"{arch}.csa.index_source_layer_ids", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, idx_src_ids)),
        (f"{arch}.csa.index_head_count", GGUF_TYPE_UINT32, idx_heads),
        (f"{arch}.csa.index_head_dim", GGUF_TYPE_UINT32, idx_dim),
        (f"{arch}.csa.index_topk", GGUF_TYPE_UINT32, idx_topk),
        (f"{arch}.csa.candidate_source_layer_id", GGUF_TYPE_INT32, cand_src_id),
        (f"{arch}.csa.candidate_topk_blocks", GGUF_TYPE_UINT32, cand_topk_blk),
        (f"{arch}.csa.candidate_block_size", GGUF_TYPE_UINT32, cand_blk_sz),
        (f"{arch}.hc.mult", GGUF_TYPE_UINT32, hc_mult),
        (f"{arch}.hc.sinkhorn_iters", GGUF_TYPE_UINT32, hc_iters),
        (f"{arch}.hc.eps", GGUF_TYPE_FLOAT32, hc_eps),
    ]
    ds_engram_layers = [int(x) for x in (tc.get("engram_layer_ids") or [])]
    if ds_engram_layers:
        kvs.append((f"{arch}.engram.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ds_engram_layers)))
        if tc.get("engram_max_ngram_size") is not None:
            kvs.append((f"{arch}.engram.max_ngram_size", GGUF_TYPE_UINT32, int(tc["engram_max_ngram_size"])))
        if tc.get("engram_vocab_size") is not None:
            kvs.append((f"{arch}.engram.vocab_size", GGUF_TYPE_UINT32, int(tc["engram_vocab_size"])))
        if tc.get("engram_n_heads") is not None:
            kvs.append((f"{arch}.engram.head_count", GGUF_TYPE_UINT32, int(tc["engram_n_heads"])))
        if tc.get("engram_head_dim") is not None:
            kvs.append((f"{arch}.engram.head_dim", GGUF_TYPE_UINT32, int(tc["engram_head_dim"])))
        if tc.get("engram_pad_token_id") is not None:
            kvs.append((f"{arch}.engram.pad_token_id", GGUF_TYPE_UINT32, int(tc["engram_pad_token_id"])))
        if tc.get("engram_compressed_vocab_size") is not None:
            kvs.append((f"{arch}.engram.compressed_vocab_size", GGUF_TYPE_UINT32, int(tc["engram_compressed_vocab_size"])))
        if isinstance(tc.get("engram_num_embeddings"), list) and tc["engram_num_embeddings"]:
            num_embs = [int(x) for x in tc["engram_num_embeddings"]]
            kvs.append((f"{arch}.engram.num_embeddings", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT64, num_embs)))
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=tc, default_pre="deepseek-v3"))

    plans: list[PlannedTensor] = []
    add_direct = _make_direct_adder(st, plans)

    add_direct("token_embd.weight", ["embed.weight", "model.embed_tokens.weight", "model.language_model.embed_tokens.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_BF16)
    add_direct("output_norm.weight", ["norm.weight", "model.norm.weight", "model.language_model.norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("output.weight", ["head.weight", "lm_head.weight", "model.language_model.lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)

    if any(k.startswith("layers.0.") for k in st.keys()):
        pref = "layers."
    elif any(k.startswith("model.language_model.layers.0.") for k in st.keys()):
        pref = "model.language_model.layers."
    else:
        pref = "model.layers."

    for l in range(n_layers):
        lp = f"{pref}{l}"
        gp = f"blk.{l}"
        add_direct(f"{gp}.attn_norm.weight", [f"{lp}.attn_norm.weight", f"{lp}.input_layernorm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_norm.weight", [f"{lp}.ffn_norm.weight", f"{lp}.post_attention_layernorm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        for sub in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            add_direct(f"{gp}.{sub}", [f"{lp}.{sub}", f"{lp}.{sub}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # CSA2 Attention:
        add_direct(f"{gp}.attn_q_a.weight", [f"{lp}.attn.wq_a.weight"], required=True)
        add_direct(f"{gp}.attn_q_a_norm.weight", [f"{lp}.attn.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_q_b.weight", [f"{lp}.attn.wq_b.weight"], required=True)
        add_direct(f"{gp}.attn_kv.weight", [f"{lp}.attn.wkv.weight"], required=True)
        add_direct(f"{gp}.attn_kv_norm.weight", [f"{lp}.attn.kv_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_o_a.weight", [f"{lp}.attn.wo_a.weight"], required=True)
        add_direct(f"{gp}.attn_o_b.weight", [f"{lp}.attn.wo_b.weight"], required=True)
        add_direct(f"{gp}.attn_sink", [f"{lp}.attn.attn_sink"], force_prot=True, prot_dt=GGML_TYPE_F32)
        for comp_src, comp_dst in (("wkv", "kv"), ("wgate", "gate"), ("norm", "norm")):
            add_direct(f"{gp}.attn_compressor_{comp_dst}.weight", [f"{lp}.attn.compressor.{comp_src}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # Indexer:
        add_direct(f"{gp}.indexer.q_b.weight", [f"{lp}.attn.indexer.wq_b.weight"])
        add_direct(f"{gp}.indexer.k.weight", [f"{lp}.attn.indexer.wk.weight"])
        add_direct(f"{gp}.indexer.k_norm.weight", [f"{lp}.attn.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.indexer.weights_proj.weight", [f"{lp}.attn.indexer.weights_proj.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # Engram (required on configured engram_layer_ids, optional otherwise):
        is_ds_engram = l in ds_engram_layers
        add_direct(f"{gp}.engram_embd.weight", [f"{lp}.engram.embed.weight", f"{lp}.engram.embedding.weight"], required=is_ds_engram, force_prot=True, prot_dt=GGML_TYPE_BF16)
        add_direct(f"{gp}.engram_embd.scale", [f"{lp}.engram.embed.scale", f"{lp}.engram.scale", f"{lp}.engram.hc_scale"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.engram_kv.weight", [f"{lp}.engram.wkv.weight"])
        add_direct(f"{gp}.engram_q.weight", [f"{lp}.engram.q_weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.engram_k.weight", [f"{lp}.engram.k_weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # FFN / MoE:
        if l < leading_dense and f"{lp}.ffn.w1.weight" in st:
            add_direct(f"{gp}.ffn_gate.weight", [f"{lp}.ffn.w1.weight"], required=True)
            add_direct(f"{gp}.ffn_up.weight", [f"{lp}.ffn.w3.weight"], required=True)
            add_direct(f"{gp}.ffn_down.weight", [f"{lp}.ffn.w2.weight"], required=True)
        else:
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.ffn.gate.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.bias", [f"{lp}.ffn.gate.bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.bias_vl", [f"{lp}.ffn.gate.bias_vl"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_shexp.weight", [f"{lp}.ffn.shared_experts.w1.weight"])
            add_direct(f"{gp}.ffn_up_shexp.weight", [f"{lp}.ffn.shared_experts.w3.weight"])
            add_direct(f"{gp}.ffn_down_shexp.weight", [f"{lp}.ffn.shared_experts.w2.weight"])

            if f"{lp}.ffn.experts.0.w1.weight" in st:
                for wname, gname in (("w1", "ffn_gate_exps.weight"), ("w3", "ffn_up_exps.weight"), ("w2", "ffn_down_exps.weight")):
                    k0 = f"{lp}.ffn.experts.0.{wname}.weight"
                    sh0 = st.logical_shape(k0)
                    ks = [f"{lp}.ffn.experts.{e}.{wname}.weight" for e in range(n_experts)]
                    for k in ks:
                        if k not in st:
                            raise ValueError(f"Missing required DeepSeek-V4.1 expert weight {k!r}")
                    plans.append(PlannedTensor(
                        name=f"{gp}.{gname}",
                        dims_gguf=(sh0[1], sh0[0], n_experts),
                        loader=lambda keys=ks: np.ascontiguousarray(np.stack([st.read_f32(k) for k in keys], axis=0)),
                    ))

    return arch, kvs, plans, n_layers


# =============================================================================
# Adapter 5: Gemma-4 (`gemma4` — MoE 26B-A4B + Dense E2B/E4B/12B/31B)
# =============================================================================

def _plan_gemma4(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    arch = "gemma4"
    tc = _resolve_text_config(cfg)

    n_layers = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = _opt_int(tc, "max_position_embeddings", default=262144)
    ffn_len = int(tc["intermediate_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_swa = int(tc["num_key_value_heads"])
    n_kv_global = _opt_int(tc, "num_global_key_value_heads", default=n_kv_swa)
    head_dim_swa = _opt_int(tc, "head_dim", default=256)
    head_dim_global = _opt_int(tc, "global_head_dim", default=head_dim_swa)
    swa_window = _opt_int(tc, "sliding_window", default=1024)
    rms_eps = _opt_float(tc, "rms_norm_eps", default=1e-6)
    final_softcap = _opt_float(tc, "final_logit_softcapping", default=30.0)

    rope_params = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), Mapping) else {}
    rope_global_p = rope_params.get("full_attention") if isinstance(rope_params.get("full_attention"), Mapping) else {}
    rope_swa_p = rope_params.get("sliding_attention") if isinstance(rope_params.get("sliding_attention"), Mapping) else {}
    rope_theta_global = _opt_float(rope_global_p, "rope_theta", default=_opt_float(tc, "rope_theta", default=1_000_000.0))
    rope_theta_swa = _opt_float(rope_swa_p, "rope_theta", default=_opt_float(tc, "rope_local_base_freq", default=10_000.0))
    rot_factor_global = _opt_float(rope_global_p, "partial_rotary_factor", default=_opt_float(tc, "global_partial_rotary_factor", default=0.25))
    rope_dim_global = _opt_int(tc, "rope_dimension_count", default=int(round(head_dim_global * rot_factor_global)))
    rope_dim_swa = _opt_int(tc, "rope_dimension_count_swa", default=head_dim_swa)

    if tc.get("layer_types") is not None:
        swa_pat = [1 if "sliding" in str(lt).lower() else 0 for lt in tc["layer_types"]]
    else:
        swa_pat = [0 if ((l + 1) % 6 == 0) else 1 for l in range(n_layers)]
    kv_heads_arr = [n_kv_swa if s == 1 else n_kv_global for s in swa_pat]

    raw_n_experts = _opt_int(tc, "num_experts", default=0)
    is_moe = bool(tc.get("enable_moe_block", False)) or raw_n_experts > 0
    n_experts = raw_n_experts if is_moe else 0
    n_used = _opt_int(tc, "top_k_experts", "num_experts_per_tok", default=0) if is_moe else 0
    exp_ff = _opt_int(tc, "moe_intermediate_size", default=0) if is_moe else 0
    g4_ple_dim = _opt_int(tc, "hidden_size_per_layer_input", "embedding_length_per_layer_input", default=0)

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, hf_dir.name),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, n_layers),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, d_model),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, ctx_len),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, vocab_size),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, ffn_len),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, kv_heads_arr)),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, head_dim_global),
        (f"{arch}.attention.value_length", GGUF_TYPE_UINT32, head_dim_global),
        (f"{arch}.attention.key_length_swa", GGUF_TYPE_UINT32, head_dim_swa),
        (f"{arch}.attention.value_length_swa", GGUF_TYPE_UINT32, head_dim_swa),
        (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, swa_window),
        (f"{arch}.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, swa_pat)),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, rms_eps),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, rope_theta_global),
        (f"{arch}.rope.freq_base_swa", GGUF_TYPE_FLOAT32, rope_theta_swa),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim_global),
        (f"{arch}.rope.dimension_count_swa", GGUF_TYPE_UINT32, rope_dim_swa),
        (f"{arch}.final_logit_softcapping", GGUF_TYPE_FLOAT32, final_softcap),
    ]
    if is_moe:
        kvs.extend([
            (f"{arch}.expert_count", GGUF_TYPE_UINT32, n_experts),
            (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, n_used),
            (f"{arch}.expert_feed_forward_length", GGUF_TYPE_UINT32, exp_ff),
        ])
    if g4_ple_dim > 0:
        kvs.append((f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, g4_ple_dim))
        if tc.get("vocab_size_per_layer_input") is not None:
            kvs.append((f"{arch}.vocab_size_per_layer_input", GGUF_TYPE_UINT32, int(tc["vocab_size_per_layer_input"])))
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=tc, default_pre="gemma"))

    pref = "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."
    plans: list[PlannedTensor] = []
    add_direct = _make_direct_adder(st, plans)

    add_direct("token_embd.weight", [f"{pref}embed_tokens.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_BF16)
    if not bool(tc.get("tie_word_embeddings", True)):
        add_direct("output.weight", ["lm_head.weight", f"{pref}lm_head.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_norm.weight", [f"{pref}norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
    if g4_ple_dim > 0:
        add_direct("per_layer_token_embd.weight", [f"{pref}embed_tokens_per_layer.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_BF16)
        add_direct("per_layer_model_proj.weight", [f"{pref}per_layer_model_projection.weight"], required=True)
        add_direct("per_layer_proj_norm.weight", [f"{pref}per_layer_projection_norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)

    num_kv_shared_layers = _opt_int(tc, "num_kv_shared_layers", default=0)
    first_kv_shared_layer = n_layers - num_kv_shared_layers if num_kv_shared_layers > 0 else n_layers

    for l in range(n_layers):
        lp = f"{pref}layers.{l}"
        gp = f"blk.{l}"
        is_kv_shared = l >= first_kv_shared_layer
        add_direct(f"{gp}.attn_norm.weight", [f"{lp}.input_layernorm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.post_attention_norm.weight", [f"{lp}.post_attention_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_q.weight", [f"{lp}.self_attn.q_proj.weight"], required=True)
        # Gemma-4 E2B/E4B KV-shared upper layers omit k_proj/v_proj; require k_proj on KV-generating layers only:
        add_direct(f"{gp}.attn_k.weight", [f"{lp}.self_attn.k_proj.weight"], required=not is_kv_shared)
        # On Gemma-4 global layers with attention_k_eq_v=True (or KV-shared layers), v_proj is absent -> omit cleanly:
        add_direct(f"{gp}.attn_v.weight", [f"{lp}.self_attn.v_proj.weight"])
        add_direct(f"{gp}.attn_q_norm.weight", [f"{lp}.self_attn.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_k_norm.weight", [f"{lp}.self_attn.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_output.weight", [f"{lp}.self_attn.o_proj.weight"], required=True)

        add_direct(f"{gp}.ffn_norm.weight", [f"{lp}.pre_feedforward_layernorm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_gate.weight", [f"{lp}.mlp.gate_proj.weight"], required=True)
        add_direct(f"{gp}.ffn_up.weight", [f"{lp}.mlp.up_proj.weight"], required=True)
        add_direct(f"{gp}.ffn_down.weight", [f"{lp}.mlp.down_proj.weight"], required=True)
        add_direct(f"{gp}.post_ffw_norm.weight", [f"{lp}.post_feedforward_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        if g4_ple_dim > 0:
            add_direct(f"{gp}.inp_gate.weight", [f"{lp}.per_layer_input_gate.weight"], required=True)
            add_direct(f"{gp}.proj.weight", [f"{lp}.per_layer_projection.weight"], required=True)
            add_direct(f"{gp}.post_norm.weight", [f"{lp}.post_per_layer_input_norm.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.layer_output_scale.weight", [f"{lp}.layer_scalar"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if is_moe:
            add_direct(f"{gp}.post_ffw_norm_1.weight", [f"{lp}.post_feedforward_layernorm_1.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.pre_ffw_norm_2.weight", [f"{lp}.pre_feedforward_layernorm_2.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.post_ffw_norm_2.weight", [f"{lp}.post_feedforward_layernorm_2.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.router.proj.weight"], required=True, force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.scale", [f"{lp}.router.scale"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_down_exps.scale", [f"{lp}.router.per_expert_scale"], force_prot=True, prot_dt=GGML_TYPE_F32)

            gu_k = _first_present(st, [f"{lp}.experts.gate_up_proj", f"{lp}.experts.gate_up_proj.weight"])
            dn_k = _first_present(st, [f"{lp}.experts.down_proj", f"{lp}.experts.down_proj.weight"])
            if gu_k is not None or dn_k is not None:
                if gu_k is None or dn_k is None:
                    raise KeyError(
                        f"Incomplete fused MoE experts at Gemma-4 layer {l}: gate_up={gu_k!r}, down={dn_k!r}"
                    )
                add_direct(f"{gp}.ffn_gate_up_exps.weight", [gu_k], required=True)
                add_direct(f"{gp}.ffn_down_exps.weight", [dn_k], required=True)
            elif f"{lp}.experts.0.gate_proj.weight" in st:
                for proj, gname in (("gate_proj", "ffn_gate_exps.weight"), ("up_proj", "ffn_up_exps.weight"), ("down_proj", "ffn_down_exps.weight")):
                    ks = [f"{lp}.experts.{e}.{proj}.weight" for e in range(n_experts)]
                    missing_e = [k for k in ks if k not in st]
                    if missing_e:
                        raise KeyError(
                            f"Incomplete per-expert MoE weights at Gemma-4 layer {l} ({proj}): missing {missing_e[:3]}"
                        )
                    _, e0_sh = st.info(ks[0])
                    plans.append(PlannedTensor(
                        name=f"{gp}.{gname}",
                        dims_gguf=(e0_sh[1], e0_sh[0], n_experts),
                        loader=lambda keys=ks: np.ascontiguousarray(np.stack([st.read_f32(k) for k in keys], axis=0)),
                    ))
            else:
                raise KeyError(
                    f"Missing required MoE expert weights at Gemma-4 layer {l} "
                    f"(expected {lp}.experts.gate_up_proj + down_proj or per-expert weights)"
                )

    return arch, kvs, plans, n_layers


ADAPTERS: dict[str, Callable[[Path, Mapping[str, Any], SafetensorsIndex], tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]]] = {
    "qwen4exp": _plan_qwen4exp,
    "hy_v4_flash": _plan_hy_v4_flash,
    "mistral5": _plan_mistral5,
    "deepseek_v41": _plan_deepseek_v41,
    "gemma4": _plan_gemma4,
}


# =============================================================================
# Conversion Driver (Manual Tier OR Sensitivity-Aware `--auto-mixed-bpw`)
# =============================================================================

def _publish_staged_dir(stage_dir: Path, out_root: Path, *, existed: bool) -> None:
    """Publish staged conversion output directory to ``out_root`` atomically with rollback."""
    if not existed:
        stage_dir.rename(out_root)
        return
    backup_dir = out_root.parent / f".{out_root.name}.backup.{os.getpid()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    out_root.rename(backup_dir)
    try:
        stage_dir.rename(out_root)
    except Exception:
        if not out_root.exists() and backup_dir.exists():
            backup_dir.rename(out_root)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def convert_hf_checkpoint_to_vtq(
    hf_dir: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "auto",
    tier: str = "5.1bpw",
    family: str = "vtq",
    dense_q8: bool = False,
    dense_tier: str | None = None,
    head_tier: str | None = None,
    embd_tier: str | None = None,
    skip_ple_table: bool = False,
    auto_mixed_bpw: bool = False,
    target_bpw: float | None = None,
    target_gb: float | None = None,
    allow_q8_upgrade: bool = False,
    sensitivity_json: str | Path | None = None,
    lib_path: str | Path | None = None,
    gpu_ids: Sequence[int] = (0,),
    required_gpu_api: str | None = None,
    max_shard_gb: float = 32.0,
    model_prefix: str = "",
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """End-to-end direct HF safetensors -> VTQ GGUF v3 conversion returning manifest dict."""
    t0 = time.time()
    hf_root = Path(hf_dir).expanduser().resolve()
    out_root = Path(out_dir).expanduser().resolve()
    if out_root == hf_root or out_root in hf_root.parents:
        raise ValueError(
            f"Refusing to write output to {out_root}: output directory cannot equal or contain "
            f"input checkpoint directory {hf_root}"
        )
    prefix = validate_model_prefix(model_prefix.strip() or out_root.name)
    max_shard_bytes = int(max_shard_gb * 1024 * 1024 * 1024)

    out_existed = out_root.exists()
    if out_existed:
        if not out_root.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {out_root}")
        if any(out_root.iterdir()) and not force:
            raise FileExistsError(
                f"Output directory {out_root} is not empty (pass --force to replace it)"
            )

    cfg, cfg_kind = _load_model_config(hf_root)
    backend = VTQEncoderBackend(lib_path=lib_path, gpu_ids=gpu_ids, required_api=required_gpu_api)

    with SafetensorsIndex(hf_root) as st:
        resolved_arch = detect_architecture(cfg, cfg_kind, st) if arch == "auto" else arch
        if resolved_arch not in ADAPTERS:
            raise ValueError(f"Unsupported architecture {resolved_arch!r}; choose from {sorted(ADAPTERS.keys())}")
        st.fp8_block_size = _extract_fp8_block_size(cfg, resolved_arch)

        arch_name, base_kvs, plans, n_layers = ADAPTERS[resolved_arch](hf_root, cfg, st)
        if not plans:
            raise ValueError(f"Adapter {resolved_arch!r} produced zero tensors for {hf_root}")
        if "token_embd.weight" not in {p.name for p in plans}:
            raise ValueError(f"Adapter {resolved_arch!r} missing required token_embd.weight for {hf_root}")

        ple_table_omitted = False
        if skip_ple_table:
            orig_n = len(plans)
            plans = [p for p in plans if p.name != "per_layer_token_embd.weight"]
            ple_table_omitted = (len(plans) < orig_n)

        head_dt_override = resolve_tier_id(head_tier) if head_tier else None
        embd_dt_override = resolve_tier_id(embd_tier) if embd_tier else None
        dense_dt_override = resolve_tier_id(dense_tier) if dense_tier else (GGML_TYPE_Q8_0 if dense_q8 else None)

        def _can_use_dtype(dt: int, dims_gguf: tuple[int, ...]) -> bool:
            if not dims_gguf:
                return dt in (GGML_TYPE_F32, GGML_TYPE_I32)
            ne0 = int(dims_gguf[0])
            if dt in STREAM_TRELLIS_TIER_IDS:
                return len(dims_gguf) >= 2 and (ne0 % 128 == 0)
            if dt == GGML_TYPE_GGML_NVFP4:
                return len(dims_gguf) >= 2 and (ne0 % 64 == 0)
            if dt in (GGML_TYPE_MXFP4, GGML_TYPE_MXFP8, GGML_TYPE_Q8_0):
                return len(dims_gguf) >= 2 and (ne0 % 32 == 0)
            return True

        # Build base KVs before allocation so exact GGUF header/shard overhead enters --target-gb planning:
        kvs_base_extra = list(base_kvs) + [
            ("general.quantization_version", GGUF_TYPE_UINT32, 2),
            ("vtq.format_version", GGUF_TYPE_STRING, "1.1"),
            ("vtq.direct_hf_converter", GGUF_TYPE_BOOL, True),
        ]

        # Assign target GGUF dtype per tensor:
        mixed_plan: MixedAllocationPlan | None = None
        target_dtypes: dict[str, int] = {}

        if auto_mixed_bpw:
            if (target_bpw is None) == (target_gb is None):
                raise ValueError("--auto-mixed-bpw requires exactly one of --target-bpw or --target-gb")
            prof = load_sensitivity_json(sensitivity_json) if sensitivity_json else {}
            tensor_scores = prof.get("tensor_scores", {})
            act_energies = prof.get("act_energy", {})
            min_tier_ov = prof.get("min_tiers", {})
            raw_pinned = prof.get("pinned_tiers", {})

            # Pair `blk.{l}.ffn_gate_exps[.weight]` + `blk.{l}.ffn_up_exps[.weight]` so fused MoE
            # gate+up kernels always receive matching VTQ tiers and reconciled protection/pin/min constraints:
            plan_map = {p.name: p for p in plans}
            paired_up_skip: set[str] = set()
            pair_members: dict[str, tuple[str, str]] = {}
            for p in plans:
                up_name = _gate_to_up_name(p.name)
                if up_name is not None and up_name in plan_map and plan_map[up_name].dims_gguf == p.dims_gguf:
                    paired_up_skip.add(up_name)
                    pair_members[p.name] = (p.name, up_name)

            reconciled_pinned: dict[str, int] = {}
            units: list[AllocUnit] = []
            for p in plans:
                if p.name in paired_up_skip:
                    continue
                is_pair = p.name in pair_members
                up_p = plan_map[pair_members[p.name][1]] if is_pair else None
                members = (p, up_p) if up_p is not None else (p,)
                n_params = sum((int(math.prod(m.dims_gguf)) if m.dims_gguf else 0) for m in members)

                # Evaluate protection, pinned_tiers, and min_tiers across BOTH members of any pair:
                roles_m: list[str] = []
                prots_m: list[bool] = []
                prot_dts_m: list[int] = []
                pins_m: list[int] = []
                min_tiers_m: list[int] = []
                for m in members:
                    r_m, is_prot_m, prot_dt_m = classify_tensor_role(m.name, m.dims_gguf, is_int_tensor=m.is_int)
                    if m.role_override:
                        r_m = m.role_override
                    if m.force_protected:
                        is_prot_m = True
                    if m.protected_dtype is not None:
                        prot_dt_m = m.protected_dtype
                    if m.name == "output.weight" and head_dt_override is not None and _can_use_dtype(head_dt_override, m.dims_gguf):
                        prot_dt_m = head_dt_override
                    if m.name == "token_embd.weight" and embd_dt_override is not None and _can_use_dtype(embd_dt_override, m.dims_gguf):
                        prot_dt_m = embd_dt_override
                    if (
                        not is_prot_m
                        and dense_dt_override is not None
                        and r_m in ("attn", "shared_ffn", "dense_ffn")
                        and _can_use_dtype(dense_dt_override, m.dims_gguf)
                    ):
                        pins_m.append(dense_dt_override)
                    roles_m.append(r_m)
                    prots_m.append(is_prot_m)
                    prot_dts_m.append(prot_dt_m)
                    if m.name in raw_pinned:
                        pins_m.append(resolve_tier_id(raw_pinned[m.name]))
                    if m.name in min_tier_ov:
                        min_tiers_m.append(resolve_tier_id(min_tier_ov[m.name]))
                    elif r_m in min_tier_ov:
                        min_tiers_m.append(resolve_tier_id(min_tier_ov[r_m]))

                role = roles_m[0]
                is_prot = any(prots_m)
                prot_dt = prot_dts_m[0]
                if len(set(pins_m)) > 1:
                    raise ValueError(
                        f"Conflicting pinned_tiers for paired tensors {[m.name for m in members]}: {pins_m}"
                    )
                if pins_m and not is_prot:
                    reconciled_pinned[p.name] = pins_m[0]

                if is_prot:
                    sens = 1.0
                    allowed = (prot_dt,)
                else:
                    sens_vals: list[float] = []
                    for m, r_m in zip(members, roles_m):
                        lay_m = parse_layer_index(m.name)
                        exp_score, exp_pop = aggregate_expert_sensitivity(m.name, lay_m, prof)
                        ext_s = tensor_scores.get(m.name)
                        if ext_s is None and exp_score is not None:
                            ext_s = exp_score
                        w_arr = None if ext_s is not None else m.loader()
                        sens_vals.append(compute_weight_sensitivity(
                            w_arr,
                            role=r_m,
                            layer=lay_m,
                            n_layers=n_layers,
                            act_energy=act_energies.get(m.name),
                            expert_popularity=exp_pop,
                            external_score=ext_s,
                        ))
                    sens = sum(sens_vals) / len(sens_vals)
                    fam_norm = family.strip().lower()
                    fam_ladder = (
                        VXQ_STREAM_TIER_IDS if fam_norm == "vxq"
                        else (ATXQ_STREAM_TIER_IDS if fam_norm == "atxq" else VTQ_TIER_IDS)
                    )
                    u_min = max(min_tiers_m, key=ggml_type_bpw) if min_tiers_m else fam_ladder[0]
                    allowed = default_allowed_tiers_for_role(
                        role,
                        allow_q8_upgrade=allow_q8_upgrade,
                        min_tier=u_min,
                        max_tier=GGML_TYPE_Q8_0 if allow_q8_upgrade else fam_ladder[-1],
                        family=fam_norm,
                    )
                units.append(AllocUnit(
                    name=p.name,
                    n_params=n_params,
                    role=role,
                    layer=parse_layer_index(p.name),
                    protected=is_prot,
                    protected_dtype=prot_dt,
                    sensitivity=sens,
                    allowed_tiers=allowed,
                ))

            # Estimate exact GGUF header + shard alignment overhead (2-pass convergence for --target-gb):
            kvs_for_est = kvs_base_extra + [
                ("vtq.mixed_auto_alloc", GGUF_TYPE_BOOL, True),
                ("vtq.effective_bpw", GGUF_TYPE_FLOAT32, 0.0),
            ]
            est_overhead = 0
            unit_by_name = {u.name: u for u in units}
            up_to_gate = {uk: gk for gk, (_, uk) in pair_members.items()}
            if target_gb is not None:
                # Pass 1: estimate overhead with valid minimum payload dtypes
                dummy_recs = []
                for p in plans:
                    key_u = up_to_gate.get(p.name, p.name)
                    u = unit_by_name[key_u]
                    if u.protected:
                        dt_init = u.protected_dtype
                    elif key_u in reconciled_pinned:
                        dt_init = reconciled_pinned[key_u]
                    else:
                        dt_init = min(u.allowed_tiers, key=ggml_type_bpw)
                    ne_c = int(math.prod(p.dims_gguf)) if p.dims_gguf else 0
                    dummy_recs.append({
                        "name": p.name,
                        "dims": list(p.dims_gguf),
                        "ggml_type": dt_init,
                        "nbytes": calc_tensor_nbytes(ne_c, dt_init),
                    })
                _, _, est_overhead = plan_sharded_gguf_layout(
                    kvs_for_est, dummy_recs, max_shard_bytes=max_shard_bytes
                )

            for _ in range(3):
                mixed_plan = allocate_mixed_vtq_plan(
                    units,
                    target_bpw=target_bpw,
                    target_gb=target_gb,
                    header_overhead_bytes=est_overhead if target_gb is not None else 0,
                    pinned_tiers=reconciled_pinned,
                )
                if target_gb is None:
                    break
                cand_recs = []
                for p in plans:
                    key_u = up_to_gate.get(p.name, p.name)
                    dt_c = mixed_plan.decisions[key_u].assigned_dtype
                    ne_c = int(math.prod(p.dims_gguf)) if p.dims_gguf else 0
                    cand_recs.append({
                        "name": p.name,
                        "dims": list(p.dims_gguf),
                        "ggml_type": dt_c,
                        "nbytes": calc_tensor_nbytes(ne_c, dt_c),
                    })
                _, _, actual_overhead = plan_sharded_gguf_layout(
                    kvs_for_est, cand_recs, max_shard_bytes=max_shard_bytes
                )
                if actual_overhead == est_overhead:
                    break
                est_overhead = actual_overhead

            assert mixed_plan is not None
            for p in plans:
                if p.name in paired_up_skip:
                    continue
                dt = mixed_plan.decisions[p.name].assigned_dtype
                target_dtypes[p.name] = dt
                if p.name in pair_members:
                    target_dtypes[pair_members[p.name][1]] = dt
        else:
            default_vtq = resolve_tier_id(tier)
            if default_vtq not in STREAM_QUANT_TIER_IDS:
                raise ValueError(
                    f"--tier must resolve to a VTQ (64..69), VXQ (80..92), ATXQ (96..108), "
                    f"or BXQ (MXFP4/NVFP4/MXFP8) tier, got {tier!r}"
                )
            for p in plans:
                role, is_prot, prot_dt = classify_tensor_role(p.name, p.dims_gguf, is_int_tensor=p.is_int)
                if p.force_protected:
                    is_prot = True
                if p.protected_dtype is not None:
                    prot_dt = p.protected_dtype
                if p.name == "output.weight" and head_dt_override is not None and _can_use_dtype(head_dt_override, p.dims_gguf):
                    target_dtypes[p.name] = head_dt_override
                elif p.name == "token_embd.weight" and embd_dt_override is not None and _can_use_dtype(embd_dt_override, p.dims_gguf):
                    target_dtypes[p.name] = embd_dt_override
                elif is_prot:
                    target_dtypes[p.name] = prot_dt
                elif dense_dt_override is not None and role in ("attn", "shared_ffn", "dense_ffn") and _can_use_dtype(dense_dt_override, p.dims_gguf):
                    target_dtypes[p.name] = dense_dt_override
                elif _can_use_dtype(default_vtq, p.dims_gguf):
                    target_dtypes[p.name] = default_vtq
                else:
                    target_dtypes[p.name] = prot_dt

        # Build GGUF tensor metadata records:
        tensor_records: list[dict[str, Any]] = []
        plan_by_name: dict[str, PlannedTensor] = {}
        for p in plans:
            dt = target_dtypes[p.name]
            n_elems = int(math.prod(p.dims_gguf)) if p.dims_gguf else 0
            nbytes = calc_tensor_nbytes(n_elems, dt)
            plan_by_name[p.name] = p
            tensor_records.append({
                "name": p.name,
                "dims": list(p.dims_gguf),
                "ggml_type": dt,
                "nbytes": nbytes,
                "n_elems": n_elems,
            })

        vtq_sqnrs: list[float] = []
        tier_counts: dict[str, int] = {}
        for rec in tensor_records:
            tn = ggml_type_name(rec["ggml_type"])
            tier_counts[tn] = tier_counts.get(tn, 0) + 1

        def _payload_fn(rec: Mapping[str, Any]) -> bytes:
            p = plan_by_name[str(rec["name"])]
            dt = int(rec["ggml_type"])
            arr = p.loader()
            blob, sqnr = backend.encode_tensor(arr, dt)
            if dt in STREAM_QUANT_TIER_IDS:
                vtq_sqnrs.append(sqnr)
            return blob

        kvs_final = list(kvs_base_extra)
        if auto_mixed_bpw and mixed_plan is not None:
            kvs_final.append(("vtq.mixed_auto_alloc", GGUF_TYPE_BOOL, True))
            kvs_final.append(("vtq.effective_bpw", GGUF_TYPE_FLOAT32, float(mixed_plan.effective_bpw)))

        # Stage all shards and vtq_manifest.json in a sibling temporary directory, then publish atomically:
        out_root.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = out_root.parent / f".{out_root.name}.stage.{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=False, exist_ok=False)
        try:
            stage_shard_paths = write_sharded_gguf(
                stage_dir,
                prefix,
                kvs_final,
                tensor_records,
                _payload_fn,
                max_shard_bytes=max_shard_bytes,
            )

            total_params = sum(int(r["n_elems"]) for r in tensor_records)
            total_payload_bytes = sum(int(r["nbytes"]) for r in tensor_records)
            total_file_bytes = sum(p.stat().st_size for p in stage_shard_paths)

            manifest: dict[str, Any] = {
                "architecture": arch_name,
                "format": "VTQ 1.1 (Direct HF Safetensors -> GGUF v3, Zero llama.cpp)",
                "backend": "cuda" if backend.is_gpu else "cpu_numpy",
                "mode": "auto_mixed_bpw" if auto_mixed_bpw else f"fixed_tier:{tier}",
                "total_tensors": len(tensor_records),
                "total_params": total_params,
                "total_payload_bytes": total_payload_bytes,
                "total_file_bytes": total_file_bytes,
                "effective_bpw": round(total_payload_bytes * 8.0 / max(1, total_params), 4),
                "tier_tensor_counts": tier_counts,
                "vtq_sqnr_db": {
                    "count": len(vtq_sqnrs),
                    "mean_db": round(sum(vtq_sqnrs) / max(1, len(vtq_sqnrs)), 3) if vtq_sqnrs else 0.0,
                    "min_db": round(min(vtq_sqnrs), 3) if vtq_sqnrs else 0.0,
                    "max_db": round(max(vtq_sqnrs), 3) if vtq_sqnrs else 0.0,
                },
                "shards": [p.name for p in stage_shard_paths],
                "ple_sidecar_omitted": ple_table_omitted,
                "elapsed_sec": round(time.time() - t0, 3),
            }
            if mixed_plan is not None:
                manifest["mixed_allocation"] = mixed_plan.to_report_dict()

            (stage_dir / "vtq_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _publish_staged_dir(stage_dir, out_root, existed=out_existed)
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    shard_paths = [out_root / name for name in manifest["shards"]]
    if verbose:
        print(
            f"[VTQ-HF] Converted {arch_name} ({len(tensor_records)} tensors, "
            f"{manifest['effective_bpw']:.3f} bpw, {total_file_bytes / 1e6:.2f} MB) -> "
            f"{shard_paths[0]} in {manifest['elapsed_sec']:.2f}s"
        )
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Direct HuggingFace Safetensors -> VTQ 1.1 GGUF v3 Converter (Zero llama.cpp Dependency)"
    )
    ap.add_argument("--hf-dir", required=True, help="Directory containing config.json/params.json + *.safetensors")
    ap.add_argument("--out-dir", required=True, help="Output directory for GGUF shard(s) and vtq_manifest.json")
    ap.add_argument("--arch", default="auto", choices=["auto", *sorted(ADAPTERS.keys())], help="Model family (default: auto)")
    ap.add_argument("--tier", default="5.1bpw", help="Fixed VTQ/VXQ/ATXQ/BXQ tier when --auto-mixed-bpw is not set (e.g. 5.1bpw, VTQ_T4, VXQ_T2, ATXQ_T4F, MXFP4, NVFP4, MXFP8)")
    ap.add_argument("--family", default="vtq", choices=["vtq", "vxq", "atxq"], help="Trellis codec family for --auto-mixed-bpw (default: vtq)")
    ap.add_argument("--dense-q8", action="store_true", help="Keep non-MoE dense projections (attn/shared_ffn) at Q8_0")
    ap.add_argument("--dense-tier", default="", help="Optional tier override for non-MoE dense/attn/shared projections (e.g. NVFP4, ATXQ_T4F, Q8_0)")
    ap.add_argument("--head-tier", default="", help="Optional tier override for output.weight (e.g. Q8_0, NVFP4, ATXQ_T4F, VXQ_T4F)")
    ap.add_argument("--embd-tier", default="", help="Optional tier override for token_embd.weight (e.g. BF16, Q8_0, NVFP4, MXFP4)")
    ap.add_argument("--skip-ple-table", action="store_true", help="Omit per_layer_token_embd.weight from output shard (pair with shared PLE sidecar shard)")
    ap.add_argument("--auto-mixed-bpw", action="store_true", help="Enable sensitivity-aware mixed-precision bit-budget allocator")
    ap.add_argument("--target-bpw", type=float, default=None, help="Target overall BPW (with --auto-mixed-bpw)")
    ap.add_argument("--target-gb", type=float, default=None, help="Target total model size in SI GB (with --auto-mixed-bpw)")
    ap.add_argument("--allow-q8-upgrade", action="store_true", help="Allow --auto-mixed-bpw to upgrade ultra-sensitive matrices to Q8_0")
    ap.add_argument("--sensitivity-json", default="", help="Optional calibration/sensitivity JSON profile")
    ap.add_argument("--lib", default="", help="Optional path to libvtq_enc.so / vtq_enc.dll (omit for CPU-only pure-NumPy backend)")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs when --lib is provided")
    ap.add_argument("--max-shard-gb", type=float, default=32.0, help="Maximum GGUF shard size in GiB (default: 32.0)")
    ap.add_argument("--model-prefix", default="", help="Optional output GGUF filename prefix (default: out-dir name)")
    ap.add_argument("--force", action="store_true", help="Replace an existing non-empty output directory")
    args = ap.parse_args(list(argv) if argv is not None else None)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    convert_hf_checkpoint_to_vtq(
        args.hf_dir,
        args.out_dir,
        arch=args.arch,
        tier=args.tier,
        family=args.family,
        dense_q8=bool(args.dense_q8),
        dense_tier=args.dense_tier or None,
        head_tier=args.head_tier or None,
        embd_tier=args.embd_tier or None,
        skip_ple_table=bool(args.skip_ple_table),
        auto_mixed_bpw=bool(args.auto_mixed_bpw),
        target_bpw=args.target_bpw,
        target_gb=args.target_gb,
        allow_q8_upgrade=bool(args.allow_q8_upgrade),
        sensitivity_json=args.sensitivity_json or None,
        lib_path=args.lib or None,
        gpu_ids=gpu_ids,
        max_shard_gb=args.max_shard_gb,
        model_prefix=args.model_prefix,
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
