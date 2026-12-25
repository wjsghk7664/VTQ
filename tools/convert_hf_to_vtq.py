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
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    SafetensorsIndex,
    VTQEncoderBackend,
    load_hf_tokenizer_kvs,
    write_sharded_gguf,
)
from vtq_mixed_alloc import (  # noqa: E402
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_I32,
    GGML_TYPE_Q8_0,
    GGML_TYPE_VTQ_T2,
    GGML_TYPE_VTQ_T5,
    VTQ_TIER_IDS,
    AllocUnit,
    MixedAllocationPlan,
    allocate_mixed_vtq_plan,
    calc_tensor_nbytes,
    classify_tensor_role,
    compute_weight_sensitivity,
    default_allowed_tiers_for_role,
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
    tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    arch = "qwen4exp"

    n_layers = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = int(tc.get("max_position_embeddings", 262144))
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc.get("head_dim", d_model // n_heads))
    v_dim = int(tc.get("value_head_dim", head_dim))
    rope_dim = int(tc.get("rope_dimension_count", int(round(head_dim * float(tc.get("partial_rotary_factor", 0.5))))))
    rope_theta = float(tc.get("rope_theta", 10_000_000.0))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))

    n_experts = int(tc.get("num_experts", 256))
    n_used = int(tc.get("num_experts_per_tok", 8))
    exp_ff = int(tc.get("moe_intermediate_size", 512))
    shexp_ff = int(tc.get("shared_expert_intermediate_size", exp_ff))

    ssm_conv_k = int(tc.get("linear_conv_kernel_dim", tc.get("ssm_conv_kernel", 4)))
    ssm_state = int(tc.get("linear_key_head_dim", tc.get("ssm_state_size", 128)))
    ssm_groups = int(tc.get("linear_num_key_heads", tc.get("ssm_group_count", 16)))
    ssm_dt_rank = int(tc.get("linear_num_value_heads", tc.get("ssm_time_step_rank", 32)))
    ssm_v_head = int(tc.get("linear_value_head_dim", 128))
    ssm_inner = int(tc.get("ssm_inner_size", ssm_dt_rank * ssm_v_head))

    full_attn_interval = int(tc.get("full_attention_interval", 4))
    hc_count = int(tc.get("hyper_connection_count", tc.get("hc_count", 4)))
    hc_low_rank = int(tc.get("hyper_connection_low_rank", tc.get("hc_low_rank", 256)))

    idx_heads = int(tc.get("indexer_num_heads", tc.get("index_n_heads", 32)))
    idx_dim = int(tc.get("indexer_head_dim", tc.get("index_head_dim", 64)))
    idx_topk = int(tc.get("indexer_top_k", tc.get("index_topk", 2048)))
    qsa_compress = int(tc.get("qsa_compress_ratio", tc.get("compress_ratio", 4)))

    if "compress_ratios" in tc:
        compress_ratios = [int(x) for x in tc["compress_ratios"]]
    elif "layer_types" in tc:
        compress_ratios = [0 if ("linear" in str(lt).lower() or "gdn" in str(lt).lower()) else qsa_compress for lt in tc["layer_types"]]
    else:
        compress_ratios = [qsa_compress if ((l + 1) % full_attn_interval == 0) else 0 for l in range(n_layers)]

    ple_layers = [int(x) for x in tc.get("ple_layers", [])]

    # Detect HF key prefix (`model.language_model.` vs `model.`):
    pref = "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."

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
    ]
    if "rope_dimension_sections" in tc:
        kvs.append((f"{arch}.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [int(x) for x in tc["rope_dimension_sections"]])))
    if ple_layers:
        kvs.extend([
            (f"{arch}.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ple_layers)),
            (f"{arch}.ple.ngram_size", GGUF_TYPE_UINT32, int(tc.get("ple_ngram_size", 2))),
            (f"{arch}.ple.heads_per_ngram", GGUF_TYPE_UINT32, int(tc.get("ple_heads_per_ngram", 8))),
            (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, int(tc.get("embedding_length_per_layer_input", 256))),
            (f"{arch}.ple.conv_kernel", GGUF_TYPE_UINT32, int(tc.get("ple_conv_kernel", 4))),
        ])
    if "num_nextn_predict_layers" in tc:
        kvs.append((f"{arch}.nextn_predict_layers", GGUF_TYPE_UINT32, int(tc["num_nextn_predict_layers"])))
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=tc, default_pre="qwen2"))

    plans: list[PlannedTensor] = []

    def add_direct(gguf_name: str, hf_candidates: Sequence[str], *, force_prot: bool = False, prot_dt: int | None = None, squeeze_mid1: bool = False, neg_exp: bool = False) -> bool:
        hk = _first_present(st, hf_candidates)
        if hk is None:
            return False
        _, shape = st.info(hk)
        eff_shape = shape
        if squeeze_mid1 and len(shape) == 3 and shape[1] == 1:
            eff_shape = (shape[0], shape[2])

        def _load(k: str = hk, sq: bool = squeeze_mid1, ne: bool = neg_exp) -> np.ndarray:
            arr = st.read_f32(k)
            if sq and arr.ndim == 3 and arr.shape[1] == 1:
                arr = arr[:, 0, :]
            if ne:
                arr = -np.exp(arr.astype(np.float32))
            return arr

        plans.append(PlannedTensor(
            name=gguf_name,
            dims_gguf=_pt_shape_to_gguf(eff_shape),
            loader=_load,
            force_protected=force_prot,
            protected_dtype=prot_dt,
        ))
        return True

    # Global tensors:
    add_direct("token_embd.weight", [f"{pref}embed_tokens.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16)
    if not add_direct("output.weight", ["lm_head.weight", f"{pref}lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0):
        add_direct("output.weight", [f"{pref}embed_tokens.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_hc_norm.weight", [f"{pref}hyper_connection_mixer.hc_norm.weight", f"{pref}norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("output_hc_down.weight", [f"{pref}hyper_connection_mixer.input_mix_weight_down", f"{pref}hyper_connection_mixer.input_mix_weight_down.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("output_hc_up.weight", [f"{pref}hyper_connection_mixer.input_mix_weight_up", f"{pref}hyper_connection_mixer.input_mix_weight_up.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("per_layer_token_embd.weight", [f"{pref}embed_tokens_per_layer.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16)

    for l in range(n_layers):
        lp = f"{pref}layers.{l}"
        gp = f"blk.{l}"
        # HyperConnections (Attention & FFN):
        for hf_sub, g_sub in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            add_direct(f"{gp}.{g_sub}_norm.weight", [f"{lp}.{hf_sub}.hc_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.{g_sub}_down.weight", [f"{lp}.{hf_sub}.input_mix_weight_down", f"{lp}.{hf_sub}.input_mix_weight_down.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.{g_sub}_inject.weight", [f"{lp}.{hf_sub}.block_inject_weight", f"{lp}.{hf_sub}.block_inject_weight.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.{g_sub}_up.weight", [f"{lp}.{hf_sub}.input_mix_weight_up", f"{lp}.{hf_sub}.input_mix_weight_up.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if compress_ratios[l] == 0:
            # GDN linear attention layer:
            if not add_direct(f"{gp}.attn_qkv_gate.weight", [f"{lp}.linear_attn.in_proj_qkvz.weight"]):
                add_direct(f"{gp}.attn_qkv.weight", [f"{lp}.linear_attn.in_proj_qkv.weight"])
                add_direct(f"{gp}.attn_gate.weight", [f"{lp}.linear_attn.in_proj_z.weight"])
            if not add_direct(f"{gp}.ssm_beta_alpha.weight", [f"{lp}.linear_attn.in_proj_ba.weight"]):
                add_direct(f"{gp}.ssm_beta.weight", [f"{lp}.linear_attn.in_proj_b.weight"])
                add_direct(f"{gp}.ssm_alpha.weight", [f"{lp}.linear_attn.in_proj_a.weight"])
            add_direct(f"{gp}.ssm_a", [f"{lp}.linear_attn.A_log"], force_prot=True, prot_dt=GGML_TYPE_F32, neg_exp=True)
            add_direct(f"{gp}.ssm_conv1d.weight", [f"{lp}.linear_attn.conv1d.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, squeeze_mid1=True)
            add_direct(f"{gp}.ssm_dt.bias", [f"{lp}.linear_attn.dt_bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ssm_norm.weight", [f"{lp}.linear_attn.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ssm_out.weight", [f"{lp}.linear_attn.out_proj.weight"])
        else:
            # QSA full/compressed sparse attention layer:
            add_direct(f"{gp}.attn_q.weight", [f"{lp}.self_attn.q_proj.weight"])
            add_direct(f"{gp}.attn_k.weight", [f"{lp}.self_attn.k_proj.weight"])
            add_direct(f"{gp}.attn_v.weight", [f"{lp}.self_attn.v_proj.weight"])
            add_direct(f"{gp}.attn_q_norm.weight", [f"{lp}.self_attn.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.attn_k_norm.weight", [f"{lp}.self_attn.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.attn_output.weight", [f"{lp}.self_attn.o_proj.weight"])
            add_direct(f"{gp}.indexer.q_proj.weight", [f"{lp}.self_attn.indexer.q_proj.weight"])
            add_direct(f"{gp}.indexer.k_proj.weight", [f"{lp}.self_attn.indexer.k_proj.weight"])
            add_direct(f"{gp}.indexer.q_norm.weight", [f"{lp}.self_attn.indexer.q_layernorm.weight", f"{lp}.self_attn.indexer.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.indexer.k_norm.weight", [f"{lp}.self_attn.indexer.k_layernorm.weight", f"{lp}.self_attn.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # Shared expert & routers:
        add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.mlp.gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_gate_inp_shexp.weight", [f"{lp}.mlp.shared_expert_gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_gate_shexp.weight", [f"{lp}.mlp.shared_expert.gate_proj.weight"])
        add_direct(f"{gp}.ffn_up_shexp.weight", [f"{lp}.mlp.shared_expert.up_proj.weight"])
        add_direct(f"{gp}.ffn_down_shexp.weight", [f"{lp}.mlp.shared_expert.down_proj.weight"])

        # Routed MoE 3D experts (stacked OR per-expert):
        gu_key = f"{lp}.mlp.experts.gate_up_proj"
        dn_key = f"{lp}.mlp.experts.down_proj"
        if gu_key in st and dn_key in st:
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
                _, e0_sh = st.info(f"{lp}.mlp.experts.0.{proj}.weight")
                keys_e = [f"{lp}.mlp.experts.{e}.{proj}.weight" for e in range(n_experts)]
                plans.append(PlannedTensor(
                    name=f"{gp}.{gname}",
                    dims_gguf=(e0_sh[1], e0_sh[0], n_experts),
                    loader=lambda ks=keys_e: np.ascontiguousarray(np.stack([st.read_f32(k) for k in ks], axis=0)),
                ))

        # Optional PLE per-layer weights:
        if l in ple_layers:
            add_direct(f"{gp}.ple_conv1d.weight", [f"{lp}.ple.conv1d.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, squeeze_mid1=True)
            add_direct(f"{gp}.ple_key.weight", [f"{lp}.ple.key_proj.weight"])
            add_direct(f"{gp}.ple_value.weight", [f"{lp}.ple.value_proj.weight"])
            add_direct(f"{gp}.ple_norm_conv.weight", [f"{lp}.ple.norm_conv.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ple_norm_key.weight", [f"{lp}.ple.norm_key.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ple_norm_query.weight", [f"{lp}.ple.norm_query.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    return arch, kvs, plans, n_layers


# =============================================================================
# Adapter 2: Hy4.1-flash (`hy_v4_flash`)
# =============================================================================

def _plan_hy_v4_flash(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    arch = "hy_v4_flash"
    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    vocab_size = int(cfg["vocab_size"])
    ctx_len = int(cfg.get("max_position_embeddings", 262144))
    ffn_dense = int(cfg.get("intermediate_size", 13824))
    leading_dense = int(cfg.get("first_k_dense_replace", cfg.get("leading_dense_block_count", 1)))

    q_lora = int(cfg.get("q_lora_rank", 1024))
    kv_lora = int(cfg.get("kv_lora_rank", 512))
    qk_nope = int(cfg.get("qk_nope_head_dim", 192))
    qk_rope = int(cfg.get("qk_rope_head_dim", 64))
    v_head_dim = int(cfg.get("v_head_dim", 256))
    qk_head_dim = qk_nope + qk_rope
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    swa_window = int(cfg.get("sliding_window", 512))
    rope_theta = float(cfg.get("rope_theta", 10_000.0))
    rope_theta_swa = float(cfg.get("rope_theta_swa", rope_theta))

    if "sliding_window_pattern" in cfg:
        swa_pat = [bool(x) for x in cfg["sliding_window_pattern"]]
    elif "layer_types" in cfg:
        swa_pat = ["sliding" in str(lt).lower() or "swa" in str(lt).lower() for lt in cfg["layer_types"]]
    else:
        swa_pat = [(l % 2 == 1) for l in range(n_layers)]

    if isinstance(cfg.get("num_attention_heads"), list):
        head_counts = [int(x) for x in cfg["num_attention_heads"]]
    else:
        h_dsa = int(cfg.get("num_attention_heads", 32))
        h_swa = int(cfg.get("num_swa_attention_heads", h_dsa))
        head_counts = [h_swa if swa_pat[l] else h_dsa for l in range(n_layers)]

    n_experts = int(cfg.get("n_routed_experts", cfg.get("num_experts", 512)))
    n_used = int(cfg.get("num_experts_per_tok", 16))
    exp_ff = int(cfg.get("moe_intermediate_size", 1536))
    exp_lat = int(cfg.get("moe_latent_size", cfg.get("expert_latent_length", exp_ff)))
    n_shared = int(cfg.get("n_shared_experts", 1))
    route_scale = float(cfg.get("routed_scaling_factor", 1.0))
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    hc_count = int(cfg.get("hyper_connection_count", cfg.get("hc_count", 4)))
    idx_heads = int(cfg.get("index_n_heads", 32))
    idx_dim = int(cfg.get("index_head_dim", 128))
    idx_topk = int(cfg.get("index_topk", 2048))
    idx_types = [int(x) for x in cfg.get("indexer_types", [0 if s else 1 for s in swa_pat])]
    idx_kpool = int(cfg.get("indexer_kpool", 1))
    clamp_exp = [float(x) for x in cfg.get("swiglu_clamp_exp", [0.0] * n_layers)]
    ple_layers = [int(x) for x in cfg.get("engram_layers", cfg.get("ple_layers", []))]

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
            (f"{arch}.ple.ngram_size", GGUF_TYPE_UINT32, int(cfg.get("engram_ngram_size", 2))),
            (f"{arch}.ple.heads_per_ngram", GGUF_TYPE_UINT32, int(cfg.get("engram_heads_per_ngram", 8))),
            (f"{arch}.embedding_length_per_layer_input", GGUF_TYPE_UINT32, int(cfg.get("engram_dim", 256))),
        ])
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=cfg, default_pre="default"))

    plans: list[PlannedTensor] = []

    def add_direct(gguf_name: str, hf_candidates: Sequence[str], *, force_prot: bool = False, prot_dt: int | None = None) -> bool:
        hk = _first_present(st, hf_candidates)
        if hk is None:
            return False
        _, shape = st.info(hk)
        plans.append(PlannedTensor(
            name=gguf_name,
            dims_gguf=_pt_shape_to_gguf(shape),
            loader=lambda k=hk: st.read_f32(k),
            force_protected=force_prot,
            protected_dtype=prot_dt,
        ))
        return True

    add_direct("token_embd.weight", ["model.embed_tokens.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16)
    add_direct("output.weight", ["lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_norm.weight", ["model.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    for part in ("base", "fn", "scale"):
        add_direct(f"output_hc_{part}.weight", [f"model.hc_head.hc_head_{part}", f"model.hc_head.hc_head_{part}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    for l in range(n_layers):
        lp = f"model.layers.{l}"
        gp = f"blk.{l}"
        h_l = head_counts[l]

        add_direct(f"{gp}.attn_norm.weight", [f"{lp}.input_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.post_attention_norm.weight", [f"{lp}.post_attention_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_norm.weight", [f"{lp}.pre_feedforward_layernorm.weight", f"{lp}.pre_mlp_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.post_ffw_norm.weight", [f"{lp}.post_feedforward_layernorm.weight", f"{lp}.post_mlp_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        for hf_hc, g_hc in (("attn_hc", "hc_attn"), ("mlp_hc", "hc_ffn")):
            for part in ("base", "fn", "scale"):
                add_direct(f"{gp}.{g_hc}_{part}.weight", [f"{lp}.{hf_hc}.{part}", f"{lp}.{hf_hc}.{part}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # MLA projections:
        add_direct(f"{gp}.attn_q_a.weight", [f"{lp}.self_attn.q_a_proj.weight"])
        add_direct(f"{gp}.attn_q_a_norm.weight", [f"{lp}.self_attn.q_a_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_q_b.weight", [f"{lp}.self_attn.q_b_proj.weight"])
        add_direct(f"{gp}.attn_kv_a_mqa.weight", [f"{lp}.self_attn.kv_a_proj_with_mqa.weight"])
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
        add_direct(f"{gp}.attn_output.weight", [f"{lp}.self_attn.o_proj.weight"])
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

        # Optional Engram per-layer projections:
        if l in ple_layers and f"{lp}.engram.value_proj.weight" in st:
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

def _parse_mistral5_blocks(pattern: str) -> list[tuple[int, str, int, str]]:
    """Pair hybrid sublayer indices: each block has (attn_idx, 'M'|'*', ffn_idx, '-'|'E')."""
    blocks: list[tuple[int, str, int, str]] = []
    i = 0
    n = len(pattern)
    while i + 1 < n:
        a_ch, f_ch = pattern[i], pattern[i + 1]
        if a_ch not in ("M", "*") or f_ch not in ("-", "E"):
            raise ValueError(f"Unexpected Mistral-5 hybrid_layer_pattern pair at {i}: {a_ch}{f_ch}")
        blocks.append((i, a_ch, i + 1, f_ch))
        i += 2
    return blocks


def _plan_mistral5(
    hf_dir: Path, cfg: Mapping[str, Any], st: SafetensorsIndex
) -> tuple[str, list[tuple[str, int, Any]], list[PlannedTensor], int]:
    arch = "mistral5"
    pattern = str(cfg["hybrid_layer_pattern"])
    blocks = _parse_mistral5_blocks(pattern)
    n_blocks = len(blocks)

    d_model = int(cfg.get("dim", cfg.get("hidden_size")))
    vocab_size = int(cfg["vocab_size"])
    ctx_len = int(cfg.get("max_seq_len", cfg.get("max_position_embeddings", 262144)))
    n_heads = int(cfg.get("n_heads", cfg.get("num_attention_heads")))
    n_kv = int(cfg.get("n_kv_heads", cfg.get("num_key_value_heads")))
    head_dim = int(cfg.get("head_dim", 256))
    rms_eps = float(cfg.get("norm_eps", cfg.get("rms_norm_eps", 1e-5)))
    ln_eps = float(cfg.get("layer_norm_eps", 1e-5))

    gdp = cfg.get("gdp", {})
    ssm_conv_k = int(gdp.get("conv_kernel", cfg.get("ssm_conv_kernel", 4)))
    ssm_inner = int(gdp.get("inner_size", cfg.get("ssm_inner_size", d_model)))
    ssm_state = int(gdp.get("state_size", cfg.get("ssm_state_size", 128)))
    ssm_dt_rank = int(gdp.get("n_v_heads", cfg.get("ssm_time_step_rank", 32)))
    ssm_groups = int(gdp.get("n_k_heads", cfg.get("ssm_group_count", 16)))
    gdp_hh = int(gdp.get("householder_count", 3))
    decay_min = float(gdp.get("decay_min", 0.0))

    wr = cfg.get("wide_residual", {})
    wr_streams = int(wr.get("stream_count", cfg.get("wide_residual_streams", 4)))
    wr_max_forget = float(wr.get("max_forget", 0.99))
    relu_clamp = float(cfg.get("relu_sqr_clamp", 0.0))

    idx_cfg = cfg.get("indexer", {})
    idx_heads = int(idx_cfg.get("n_heads", cfg.get("index_n_heads", 32)))
    idx_dim = int(idx_cfg.get("head_dim", cfg.get("index_head_dim", 128)))
    idx_topk = int(idx_cfg.get("top_k", cfg.get("index_topk", 2048)))

    moe = cfg.get("moe", {})
    n_experts = int(moe.get("num_experts", cfg.get("num_experts", 128)))
    n_used = int(moe.get("num_experts_per_tok", cfg.get("num_experts_per_tok", 8)))
    n_shared = int(moe.get("num_shared_experts", cfg.get("num_shared_experts", 1)))
    shexp_ff = int(moe.get("shared_intermediate_size", cfg.get("shared_expert_intermediate_size", 4096)))
    exp_ff_default = int(moe.get("intermediate_size", cfg.get("moe_intermediate_size", 4096)))
    dense_ff_default = int(cfg.get("hidden_dim", cfg.get("intermediate_size", 16384)))
    exp_lat = int(moe.get("latent_dim", cfg.get("expert_latent_length", 768)))
    exp_scale = float(moe.get("weights_scale", 1.0))
    exp_norm = bool(moe.get("weights_norm", True))
    exp_bias_logits = bool(moe.get("bias_in_logits", True))

    kv_heads_arr = [0 if a_ch == "M" else n_kv for (_, a_ch, _, _) in blocks]
    ff_dense_arr = [dense_ff_default if f_ch == "-" else 0 for (_, _, _, f_ch) in blocks]
    ff_exp_arr = [exp_ff_default if f_ch == "E" else 0 for (_, _, _, f_ch) in blocks]
    idx_types_arr = [0 if a_ch == "M" else 1 for (_, a_ch, _, _) in blocks]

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

    def add_direct(gguf_name: str, cands: Sequence[str], *, force_prot: bool = False, prot_dt: int | None = None, squeeze_mid1: bool = False, neg_exp: bool = False) -> bool:
        hk = _first_present(st, cands)
        if hk is None:
            return False
        st_dt, shape = st.info(hk)
        eff_shape = shape
        if st_dt == "U8" and st.read_mxfp4_pair(hk) is not None:
            eff_shape = shape[:-1] + (shape[-1] * 2,)
        if squeeze_mid1 and len(eff_shape) == 3 and eff_shape[1] == 1:
            eff_shape = (eff_shape[0], eff_shape[2])

        def _load(k: str = hk, sq: bool = squeeze_mid1, ne: bool = neg_exp) -> np.ndarray:
            arr = st.read_f32(k)
            if sq and arr.ndim == 3 and arr.shape[1] == 1:
                arr = arr[:, 0, :]
            if ne:
                arr = -np.exp(arr.astype(np.float32))
            return arr

        plans.append(PlannedTensor(
            name=gguf_name,
            dims_gguf=_pt_shape_to_gguf(eff_shape),
            loader=_load,
            force_protected=force_prot,
            protected_dtype=prot_dt,
        ))
        return True

    add_direct("token_embd.weight", ["tok_embeddings.weight", "model.embed_tokens.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16)
    add_direct("output.weight", ["output.weight", "lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_norm.weight", ["norm.weight", "model.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("wide_res_readout.weight", ["wide_res_readout.weight", "model.wide_res_readout.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    for bid, (a_idx, a_ch, f_idx, f_ch) in enumerate(blocks):
        gp = f"blk.{bid}"
        ap = f"layers.{a_idx}" if f"layers.{a_idx}.attention_norm.weight" in st or f"layers.{a_idx}.norm.weight" in st else f"model.layers.{a_idx}"
        fp = f"layers.{f_idx}" if f"layers.{f_idx}.ffn_norm.weight" in st or f"layers.{f_idx}.norm.weight" in st else f"model.layers.{f_idx}"

        add_direct(f"{gp}.attn_norm.weight", [f"{ap}.attention_norm.weight", f"{ap}.norm.weight", f"{ap}.input_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        for wr_p in ("read", "write", "retention"):
            add_direct(f"{gp}.attn_wide_res_{wr_p}.weight", [f"{ap}.wide_res.{wr_p}.weight", f"{ap}.wide_res_{wr_p}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if a_ch == "M":
            # GDP linear attention:
            add_direct(f"{gp}.attn_q.weight", [f"{ap}.gdp.q_proj.weight", f"{ap}.attention.wq.weight"])
            add_direct(f"{gp}.attn_k.weight", [f"{ap}.gdp.k_proj.weight", f"{ap}.attention.wk.weight"])
            add_direct(f"{gp}.attn_v.weight", [f"{ap}.gdp.v_proj.weight", f"{ap}.attention.wv.weight"])
            add_direct(f"{gp}.attn_gate.weight", [f"{ap}.gdp.g_proj.weight", f"{ap}.gdp.gate_proj.weight"])
            add_direct(f"{gp}.ssm_out.weight", [f"{ap}.gdp.o_proj.weight", f"{ap}.gdp.out_proj.weight"])
            add_direct(f"{gp}.ssm_alpha.weight", [f"{ap}.gdp.alpha_proj.weight", f"{ap}.gdp.a_proj.weight"])
            add_direct(f"{gp}.ssm_beta.weight", [f"{ap}.gdp.beta_proj.weight", f"{ap}.gdp.b_proj.weight"])
            if not add_direct(f"{gp}.ssm_conv1d.weight", [f"{ap}.gdp.conv1d.weight"], force_prot=True, prot_dt=GGML_TYPE_F32, squeeze_mid1=True):
                ckeys = [f"{ap}.gdp.{c}_conv1d.weight" for c in ("q", "k", "v") if f"{ap}.gdp.{c}_conv1d.weight" in st]
                if len(ckeys) == 3:
                    rows_c = sum(st.info(k)[1][0] for k in ckeys)
                    klen = st.info(ckeys[0])[1][-1]
                    plans.append(PlannedTensor(
                        name=f"{gp}.ssm_conv1d.weight",
                        dims_gguf=(klen, rows_c),
                        loader=lambda ks=ckeys: np.ascontiguousarray(
                            np.concatenate([st.read_f32(k).reshape(st.info(k)[1][0], -1) for k in ks], axis=0)
                        ),
                        force_protected=True,
                        protected_dtype=GGML_TYPE_F32,
                    ))
            add_direct(f"{gp}.ssm_a", [f"{ap}.gdp.A_log"], force_prot=True, prot_dt=GGML_TYPE_F32, neg_exp=True)
            add_direct(f"{gp}.ssm_dt.bias", [f"{ap}.gdp.dt_bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ssm_norm.weight", [f"{ap}.gdp.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        else:
            # DSA sparse attention + indexer:
            add_direct(f"{gp}.attn_q.weight", [f"{ap}.attention.wq.weight", f"{ap}.self_attn.q_proj.weight"])
            add_direct(f"{gp}.attn_k.weight", [f"{ap}.attention.wk.weight", f"{ap}.self_attn.k_proj.weight"])
            add_direct(f"{gp}.attn_v.weight", [f"{ap}.attention.wv.weight", f"{ap}.self_attn.v_proj.weight"])
            add_direct(f"{gp}.attn_output.weight", [f"{ap}.attention.wo.weight", f"{ap}.self_attn.o_proj.weight"])
            add_direct(f"{gp}.indexer.attn_q_b.weight", [f"{ap}.attention.indexer.wq_b.weight", f"{ap}.indexer.wq_b.weight"])
            add_direct(f"{gp}.indexer.attn_k.weight", [f"{ap}.attention.indexer.wk.weight", f"{ap}.indexer.wk.weight"])
            add_direct(f"{gp}.indexer.proj.weight", [f"{ap}.attention.indexer.weights_proj.weight", f"{ap}.indexer.weights_proj.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.indexer.q_norm.weight", [f"{ap}.attention.indexer.q_norm.weight", f"{ap}.indexer.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.indexer.q_norm.bias", [f"{ap}.attention.indexer.q_norm.bias", f"{ap}.indexer.q_norm.bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.indexer.k_norm.weight", [f"{ap}.attention.indexer.k_norm.weight", f"{ap}.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.indexer.k_norm.bias", [f"{ap}.attention.indexer.k_norm.bias", f"{ap}.indexer.k_norm.bias"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # FFN / MoE sublayer:
        add_direct(f"{gp}.ffn_norm.weight", [f"{fp}.ffn_norm.weight", f"{fp}.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        for wr_p in ("read", "write", "retention"):
            add_direct(f"{gp}.ffn_wide_res_{wr_p}.weight", [f"{fp}.wide_res.{wr_p}.weight", f"{fp}.wide_res_{wr_p}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if f_ch == "-":
            add_direct(f"{gp}.ffn_up.weight", [f"{fp}.feed_forward.w1.weight", f"{fp}.mlp.up_proj.weight"])
            add_direct(f"{gp}.ffn_down.weight", [f"{fp}.feed_forward.w2.weight", f"{fp}.mlp.down_proj.weight"])
        else:
            add_direct(f"{gp}.ffn_shortcut_wide_res_read.weight", [f"{fp}.shortcut_wide_res_read.weight", f"{fp}.feed_forward.shortcut_wide_res_read.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_shortcut_norm.weight", [f"{fp}.shortcut_norm.weight", f"{fp}.feed_forward.shortcut_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{fp}.feed_forward.gate.weight", f"{fp}.mlp.gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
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
                        _, sh = st.info(k)
                        raw_ffs.append(int(sh[0]))
                is_ragged = (len(set(raw_ffs)) > 1) or (0 in raw_ffs)
                if not is_ragged:
                    # Uniform 3D [E, exp_ff, D_lat] / [E, D_lat, exp_ff]:
                    eff_ff = raw_ffs[0]
                    k0_up = ep_up_keys[0]
                    assert k0_up is not None
                    st_dt0, sh0 = st.info(k0_up)
                    d_lat_eff = sh0[1] * 2 if (st_dt0 == "U8" and st.read_mxfp4_pair(k0_up) is not None) else sh0[1]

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
                    # Ragged Flash-422B dead-neuron-pruned experts:
                    # Pad each alive expert's ff_e up to multiple of 128 for VTQ K-alignment on ffn_down_exps;
                    # dead experts stay 0! Emit `blk.{bid}.ffn_exp_ff` I32[n_experts] + concatenated 2D matrices.
                    padded_ffs = [0 if f == 0 else ((f + 127) // 128) * 128 for f in raw_ffs]
                    first_alive_k = next(k for k in ep_up_keys if k is not None)
                    st_dt_a, sh_a = st.info(first_alive_k)
                    d_lat_eff = sh_a[1] * 2 if (st_dt_a == "U8" and st.read_mxfp4_pair(first_alive_k) is not None) else sh_a[1]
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
    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    vocab_size = int(cfg["vocab_size"])
    ctx_len = int(cfg.get("max_position_embeddings", 262144))
    ffn_dense = int(cfg.get("intermediate_size", 18432))
    leading_dense = int(cfg.get("first_k_dense_replace", 1))
    exp_ff = int(cfg.get("moe_intermediate_size", 2048))
    shexp_ff = int(cfg.get("shared_expert_intermediate_size", exp_ff))
    n_experts = int(cfg.get("n_routed_experts", cfg.get("num_experts", 256)))
    n_used = int(cfg.get("num_experts_per_tok", 8))
    n_shared = int(cfg.get("n_shared_experts", 1))
    route_scale = float(cfg.get("routed_scaling_factor", 2.5))
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    scoring_func = str(cfg.get("scoring_func", "sigmoid"))
    swiglu_limit = float(cfg.get("swiglu_limit", 0.0))

    n_heads = int(cfg.get("num_attention_heads", 128))
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    qk_dim = int(cfg.get("qk_head_dim", 192))
    v_dim = int(cfg.get("v_head_dim", 128))
    q_lora = int(cfg.get("q_lora_rank", 1536))
    o_lora = int(cfg.get("o_lora_rank", 512))
    o_groups = int(cfg.get("o_groups", 4))
    swa_win = int(cfg.get("sliding_window", 4096))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))

    rope_dim = int(cfg.get("qk_rope_head_dim", 64))
    rope_theta = float(cfg.get("rope_theta", 10_000.0))
    rope_comp_theta = float(cfg.get("compress_rope_theta", rope_theta))

    compress_ratios = [int(x) for x in cfg.get("csa_compress_ratios", [4] * n_layers)]
    kv_src_ids = [int(x) for x in cfg.get("csa_kv_source_layer_ids", list(range(n_layers)))]
    idx_src_ids = [int(x) for x in cfg.get("csa_index_source_layer_ids", list(range(n_layers)))]
    idx_heads = int(cfg.get("index_n_heads", 64))
    idx_dim = int(cfg.get("index_head_dim", 128))
    idx_topk = int(cfg.get("index_topk", 2048))
    cand_src_id = int(cfg.get("candidate_source_layer_id", 0))
    cand_topk_blk = int(cfg.get("candidate_topk_blocks", 64))
    cand_blk_sz = int(cfg.get("candidate_block_size", 64))

    hc_mult = int(cfg.get("hc_mult", 4))
    hc_iters = int(cfg.get("hc_sinkhorn_iters", 4))
    hc_eps = float(cfg.get("hc_eps", 1e-6))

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
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=cfg, default_pre="deepseek-v3"))

    plans: list[PlannedTensor] = []

    def add_direct(gguf_name: str, cands: Sequence[str], *, force_prot: bool = False, prot_dt: int | None = None) -> bool:
        hk = _first_present(st, cands)
        if hk is None:
            return False
        st_dt, shape = st.info(hk)
        eff_shape = shape[:-1] + (shape[-1] * 2,) if (st_dt == "U8" and st.read_mxfp4_pair(hk) is not None) else shape
        plans.append(PlannedTensor(
            name=gguf_name,
            dims_gguf=_pt_shape_to_gguf(eff_shape),
            loader=lambda k=hk: st.read_f32(k),
            force_protected=force_prot,
            protected_dtype=prot_dt,
        ))
        return True

    add_direct("token_embd.weight", ["embed.weight", "model.embed_tokens.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16)
    add_direct("output_norm.weight", ["norm.weight", "model.norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
    add_direct("output.weight", ["head.weight", "lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)

    pref = "layers." if any(k.startswith("layers.0.") for k in st.keys()) else "model.layers."

    for l in range(n_layers):
        lp = f"{pref}{l}"
        gp = f"blk.{l}"
        add_direct(f"{gp}.attn_norm.weight", [f"{lp}.attn_norm.weight", f"{lp}.input_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_norm.weight", [f"{lp}.ffn_norm.weight", f"{lp}.post_attention_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        for sub in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            add_direct(f"{gp}.{sub}", [f"{lp}.{sub}", f"{lp}.{sub}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # CSA2 Attention:
        add_direct(f"{gp}.attn_q_a.weight", [f"{lp}.attn.wq_a.weight"])
        add_direct(f"{gp}.attn_q_a_norm.weight", [f"{lp}.attn.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_q_b.weight", [f"{lp}.attn.wq_b.weight"])
        add_direct(f"{gp}.attn_kv.weight", [f"{lp}.attn.wkv.weight"])
        add_direct(f"{gp}.attn_kv_norm.weight", [f"{lp}.attn.kv_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_o_a.weight", [f"{lp}.attn.wo_a.weight"])
        add_direct(f"{gp}.attn_o_b.weight", [f"{lp}.attn.wo_b.weight"])
        add_direct(f"{gp}.attn_sink", [f"{lp}.attn.attn_sink"], force_prot=True, prot_dt=GGML_TYPE_F32)
        for comp_src, comp_dst in (("wkv", "kv"), ("wgate", "gate"), ("norm", "norm")):
            add_direct(f"{gp}.attn_compressor_{comp_dst}.weight", [f"{lp}.attn.compressor.{comp_src}.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # Indexer:
        add_direct(f"{gp}.indexer.q_b.weight", [f"{lp}.attn.indexer.wq_b.weight"])
        add_direct(f"{gp}.indexer.k.weight", [f"{lp}.attn.indexer.wk.weight"])
        add_direct(f"{gp}.indexer.k_norm.weight", [f"{lp}.attn.indexer.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.indexer.weights_proj.weight", [f"{lp}.attn.indexer.weights_proj.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # Engram (optional):
        add_direct(f"{gp}.engram_kv.weight", [f"{lp}.engram.wkv.weight"])
        add_direct(f"{gp}.engram_q.weight", [f"{lp}.engram.q_weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.engram_k.weight", [f"{lp}.engram.k_weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

        # FFN / MoE:
        if l < leading_dense and f"{lp}.ffn.w1.weight" in st:
            add_direct(f"{gp}.ffn_gate.weight", [f"{lp}.ffn.w1.weight"])
            add_direct(f"{gp}.ffn_up.weight", [f"{lp}.ffn.w3.weight"])
            add_direct(f"{gp}.ffn_down.weight", [f"{lp}.ffn.w2.weight"])
        else:
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.ffn.gate.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.bias", [f"{lp}.ffn.gate.bias"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.bias_vl", [f"{lp}.ffn.gate.bias_vl"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_shexp.weight", [f"{lp}.ffn.shared_experts.w1.weight"])
            add_direct(f"{gp}.ffn_up_shexp.weight", [f"{lp}.ffn.shared_experts.w3.weight"])
            add_direct(f"{gp}.ffn_down_shexp.weight", [f"{lp}.ffn.shared_experts.w2.weight"])

            if f"{lp}.ffn.experts.0.w1.weight" in st:
                for wname, gname in (("w1", "ffn_gate_exps.weight"), ("w3", "ffn_up_exps.weight"), ("w2", "ffn_down_exps.weight")):
                    k0 = f"{lp}.ffn.experts.0.{wname}.weight"
                    st_dt0, sh0 = st.info(k0)
                    k_eff = sh0[1] * 2 if (st_dt0 == "U8" and st.read_mxfp4_pair(k0) is not None) else sh0[1]
                    ks = [f"{lp}.ffn.experts.{e}.{wname}.weight" for e in range(n_experts)]
                    plans.append(PlannedTensor(
                        name=f"{gp}.{gname}",
                        dims_gguf=(k_eff, sh0[0], n_experts),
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
    tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg

    n_layers = int(tc["num_hidden_layers"])
    d_model = int(tc["hidden_size"])
    vocab_size = int(tc["vocab_size"])
    ctx_len = int(tc.get("max_position_embeddings", 262144))
    ffn_len = int(tc["intermediate_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_swa = int(tc["num_key_value_heads"])
    n_kv_global = int(tc.get("num_global_key_value_heads", n_kv_swa))
    head_dim_swa = int(tc.get("head_dim", 256))
    head_dim_global = int(tc.get("global_head_dim", head_dim_swa))
    swa_window = int(tc.get("sliding_window", 1024))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    final_softcap = float(tc.get("final_logit_softcapping", 30.0))

    rope_params = tc.get("rope_parameters", {})
    rope_global_p = rope_params.get("full_attention", {}) if isinstance(rope_params, dict) else {}
    rope_swa_p = rope_params.get("sliding_attention", {}) if isinstance(rope_params, dict) else {}
    rope_theta_global = float(rope_global_p.get("rope_theta", tc.get("rope_theta", 1_000_000.0)))
    rope_theta_swa = float(rope_swa_p.get("rope_theta", tc.get("rope_local_base_freq", 10_000.0)))
    rot_factor_global = float(rope_global_p.get("partial_rotary_factor", tc.get("global_partial_rotary_factor", 0.25)))
    rope_dim_global = int(tc.get("rope_dimension_count", int(round(head_dim_global * rot_factor_global))))
    rope_dim_swa = int(tc.get("rope_dimension_count_swa", head_dim_swa))

    if "layer_types" in tc:
        swa_pat = [1 if "sliding" in str(lt).lower() else 0 for lt in tc["layer_types"]]
    else:
        swa_pat = [0 if ((l + 1) % 6 == 0) else 1 for l in range(n_layers)]
    kv_heads_arr = [n_kv_swa if s == 1 else n_kv_global for s in swa_pat]

    is_moe = bool(tc.get("enable_moe_block", False)) or int(tc.get("num_experts", 0)) > 0
    n_experts = int(tc.get("num_experts", 0))
    n_used = int(tc.get("top_k_experts", tc.get("num_experts_per_tok", 0)))
    exp_ff = int(tc.get("moe_intermediate_size", 0))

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
    kvs.extend(load_hf_tokenizer_kvs(hf_dir, vocab_size=vocab_size, cfg=tc, default_pre="gemma"))

    pref = "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."
    plans: list[PlannedTensor] = []

    def add_direct(gguf_name: str, cands: Sequence[str], *, force_prot: bool = False, prot_dt: int | None = None) -> bool:
        hk = _first_present(st, cands)
        if hk is None:
            return False
        _, shape = st.info(hk)
        plans.append(PlannedTensor(
            name=gguf_name,
            dims_gguf=_pt_shape_to_gguf(shape),
            loader=lambda k=hk: st.read_f32(k),
            force_protected=force_prot,
            protected_dtype=prot_dt,
        ))
        return True

    add_direct("token_embd.weight", [f"{pref}embed_tokens.weight"], force_prot=True, prot_dt=GGML_TYPE_BF16)
    if not bool(tc.get("tie_word_embeddings", True)):
        add_direct("output.weight", ["lm_head.weight", f"{pref}lm_head.weight"], force_prot=True, prot_dt=GGML_TYPE_Q8_0)
    add_direct("output_norm.weight", [f"{pref}norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)

    for l in range(n_layers):
        lp = f"{pref}layers.{l}"
        gp = f"blk.{l}"
        add_direct(f"{gp}.attn_norm.weight", [f"{lp}.input_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.post_attention_norm.weight", [f"{lp}.post_attention_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_q.weight", [f"{lp}.self_attn.q_proj.weight"])
        add_direct(f"{gp}.attn_k.weight", [f"{lp}.self_attn.k_proj.weight"])
        # On Gemma-4 global layers with attention_k_eq_v=True, v_proj is absent -> omit cleanly:
        add_direct(f"{gp}.attn_v.weight", [f"{lp}.self_attn.v_proj.weight"])
        add_direct(f"{gp}.attn_q_norm.weight", [f"{lp}.self_attn.q_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_k_norm.weight", [f"{lp}.self_attn.k_norm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.attn_output.weight", [f"{lp}.self_attn.o_proj.weight"])

        add_direct(f"{gp}.ffn_norm.weight", [f"{lp}.pre_feedforward_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.ffn_gate.weight", [f"{lp}.mlp.gate_proj.weight"])
        add_direct(f"{gp}.ffn_up.weight", [f"{lp}.mlp.up_proj.weight"])
        add_direct(f"{gp}.ffn_down.weight", [f"{lp}.mlp.down_proj.weight"])
        add_direct(f"{gp}.post_ffw_norm.weight", [f"{lp}.post_feedforward_layernorm.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
        add_direct(f"{gp}.layer_output_scale.weight", [f"{lp}.layer_scalar"], force_prot=True, prot_dt=GGML_TYPE_F32)

        if is_moe:
            add_direct(f"{gp}.post_ffw_norm_1.weight", [f"{lp}.post_feedforward_layernorm_1.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.pre_ffw_norm_2.weight", [f"{lp}.pre_feedforward_layernorm_2.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.post_ffw_norm_2.weight", [f"{lp}.post_feedforward_layernorm_2.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.weight", [f"{lp}.router.proj.weight"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_gate_inp.scale", [f"{lp}.router.scale"], force_prot=True, prot_dt=GGML_TYPE_F32)
            add_direct(f"{gp}.ffn_down_exps.scale", [f"{lp}.router.per_expert_scale"], force_prot=True, prot_dt=GGML_TYPE_F32)

            gu_k = _first_present(st, [f"{lp}.experts.gate_up_proj", f"{lp}.experts.gate_up_proj.weight"])
            dn_k = _first_present(st, [f"{lp}.experts.down_proj", f"{lp}.experts.down_proj.weight"])
            if gu_k is not None and dn_k is not None:
                add_direct(f"{gp}.ffn_gate_up_exps.weight", [gu_k])
                add_direct(f"{gp}.ffn_down_exps.weight", [dn_k])
            elif f"{lp}.experts.0.gate_proj.weight" in st:
                for proj, gname in (("gate_proj", "ffn_gate_exps.weight"), ("up_proj", "ffn_up_exps.weight"), ("down_proj", "ffn_down_exps.weight")):
                    _, e0_sh = st.info(f"{lp}.experts.0.{proj}.weight")
                    ks = [f"{lp}.experts.{e}.{proj}.weight" for e in range(n_experts)]
                    plans.append(PlannedTensor(
                        name=f"{gp}.{gname}",
                        dims_gguf=(e0_sh[1], e0_sh[0], n_experts),
                        loader=lambda keys=ks: np.ascontiguousarray(np.stack([st.read_f32(k) for k in keys], axis=0)),
                    ))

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

def convert_hf_checkpoint_to_vtq(
    hf_dir: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "auto",
    tier: str = "5.1bpw",
    dense_q8: bool = False,
    auto_mixed_bpw: bool = False,
    target_bpw: float | None = None,
    target_gb: float | None = None,
    allow_q8_upgrade: bool = False,
    sensitivity_json: str | Path | None = None,
    lib_path: str | Path | None = None,
    gpu_ids: Sequence[int] = (0,),
    max_shard_gb: float = 32.0,
    model_prefix: str = "",
    verbose: bool = True,
) -> dict[str, Any]:
    """End-to-end direct HF safetensors -> VTQ GGUF v3 conversion returning manifest dict."""
    t0 = time.time()
    hf_root = Path(hf_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg, cfg_kind = _load_model_config(hf_root)
    backend = VTQEncoderBackend(lib_path=lib_path, gpu_ids=gpu_ids)

    with SafetensorsIndex(hf_root) as st:
        resolved_arch = detect_architecture(cfg, cfg_kind, st) if arch == "auto" else arch
        if resolved_arch not in ADAPTERS:
            raise ValueError(f"Unsupported architecture {resolved_arch!r}; choose from {sorted(ADAPTERS.keys())}")

        arch_name, base_kvs, plans, n_layers = ADAPTERS[resolved_arch](hf_root, cfg, st)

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
            pinned = prof.get("pinned_tiers", {})

            # Pair `blk.{l}.ffn_gate_exps.weight` + `blk.{l}.ffn_up_exps.weight` so fused MoE
            # gate+up kernels always receive matching VTQ tiers within each layer:
            plan_map = {p.name: p for p in plans}
            paired_up_skip: set[str] = set()
            pair_members: dict[str, tuple[str, str]] = {}
            for p in plans:
                if p.name.endswith(".ffn_gate_exps.weight"):
                    up_name = p.name[: -len(".ffn_gate_exps.weight")] + ".ffn_up_exps.weight"
                    if up_name in plan_map and plan_map[up_name].dims_gguf == p.dims_gguf:
                        paired_up_skip.add(up_name)
                        pair_members[p.name] = (p.name, up_name)

            units: list[AllocUnit] = []
            for p in plans:
                if p.name in paired_up_skip:
                    continue
                is_pair = p.name in pair_members
                up_p = plan_map[pair_members[p.name][1]] if is_pair else None
                n_params = int(math.prod(p.dims_gguf)) if p.dims_gguf else 0
                if up_p is not None:
                    n_params += int(math.prod(up_p.dims_gguf)) if up_p.dims_gguf else 0

                role, is_prot, prot_dt = classify_tensor_role(p.name, p.dims_gguf, is_int_tensor=p.is_int)
                if p.role_override:
                    role = p.role_override
                if p.force_protected:
                    is_prot = True
                if p.protected_dtype is not None:
                    prot_dt = p.protected_dtype
                if is_prot:
                    sens = 1.0
                    allowed = (prot_dt,)
                else:
                    w_arr = None if p.name in tensor_scores else p.loader()
                    sens = compute_weight_sensitivity(
                        w_arr,
                        role=role,
                        layer=parse_layer_index(p.name),
                        n_layers=n_layers,
                        act_energy=act_energies.get(p.name),
                        external_score=tensor_scores.get(p.name),
                    )
                    if up_p is not None:
                        w_up = None if up_p.name in tensor_scores else up_p.loader()
                        sens_up = compute_weight_sensitivity(
                            w_up,
                            role=role,
                            layer=parse_layer_index(up_p.name),
                            n_layers=n_layers,
                            act_energy=act_energies.get(up_p.name),
                            external_score=tensor_scores.get(up_p.name),
                        )
                        sens = 0.5 * (sens + sens_up)
                    u_min = GGML_TYPE_VTQ_T2
                    if p.name in min_tier_ov:
                        u_min = resolve_tier_id(min_tier_ov[p.name])
                    elif role in min_tier_ov:
                        u_min = resolve_tier_id(min_tier_ov[role])
                    allowed = default_allowed_tiers_for_role(
                        role,
                        allow_q8_upgrade=allow_q8_upgrade,
                        min_tier=u_min,
                        max_tier=GGML_TYPE_Q8_0 if allow_q8_upgrade else GGML_TYPE_VTQ_T5,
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

            mixed_plan = allocate_mixed_vtq_plan(
                units,
                target_bpw=target_bpw,
                target_gb=target_gb,
                pinned_tiers=pinned,
            )
            for p in plans:
                if p.name in paired_up_skip:
                    continue
                dt = mixed_plan.decisions[p.name].assigned_dtype
                target_dtypes[p.name] = dt
                if p.name in pair_members:
                    target_dtypes[pair_members[p.name][1]] = dt
        else:
            default_vtq = resolve_tier_id(tier)
            if default_vtq not in VTQ_TIER_IDS:
                raise ValueError(f"--tier must resolve to a VTQ tier (64..69), got {tier!r}")
            for p in plans:
                role, is_prot, prot_dt = classify_tensor_role(p.name, p.dims_gguf, is_int_tensor=p.is_int)
                if p.force_protected:
                    is_prot = True
                if p.protected_dtype is not None:
                    prot_dt = p.protected_dtype
                if is_prot:
                    target_dtypes[p.name] = prot_dt
                elif dense_q8 and role in ("attn", "shared_ffn", "dense_ffn"):
                    target_dtypes[p.name] = GGML_TYPE_Q8_0
                else:
                    target_dtypes[p.name] = default_vtq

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
            if dt in VTQ_TIER_IDS:
                vtq_sqnrs.append(sqnr)
            return blob

        prefix = model_prefix.strip() or f"{out_root.name}"
        kvs_final = list(base_kvs) + [
            ("general.quantization_version", GGUF_TYPE_UINT32, 2),
            ("vtq.format_version", GGUF_TYPE_STRING, "1.1"),
            ("vtq.direct_hf_converter", GGUF_TYPE_BOOL, True),
        ]
        if auto_mixed_bpw and mixed_plan is not None:
            kvs_final.append(("vtq.mixed_auto_alloc", GGUF_TYPE_BOOL, True))
            kvs_final.append(("vtq.effective_bpw", GGUF_TYPE_FLOAT32, float(mixed_plan.effective_bpw)))

        shard_paths = write_sharded_gguf(
            out_root,
            prefix,
            kvs_final,
            tensor_records,
            _payload_fn,
            max_shard_bytes=int(max_shard_gb * 1024 * 1024 * 1024),
        )

    total_params = sum(int(r["n_elems"]) for r in tensor_records)
    total_payload_bytes = sum(int(r["nbytes"]) for r in tensor_records)
    total_file_bytes = sum(p.stat().st_size for p in shard_paths)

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
        "shards": [p.name for p in shard_paths],
        "elapsed_sec": round(time.time() - t0, 3),
    }
    if mixed_plan is not None:
        manifest["mixed_allocation"] = mixed_plan.to_report_dict()

    (out_root / "vtq_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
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
    ap.add_argument("--tier", default="5.1bpw", help="Fixed VTQ tier when --auto-mixed-bpw is not set (e.g. 5.1bpw, VTQ_T4)")
    ap.add_argument("--dense-q8", action="store_true", help="Keep non-MoE dense projections (attn/shared_ffn) at Q8_0 in fixed-tier mode")
    ap.add_argument("--auto-mixed-bpw", action="store_true", help="Enable sensitivity-aware mixed-precision bit-budget allocator")
    ap.add_argument("--target-bpw", type=float, default=None, help="Target overall BPW (with --auto-mixed-bpw)")
    ap.add_argument("--target-gb", type=float, default=None, help="Target total model size in SI GB (with --auto-mixed-bpw)")
    ap.add_argument("--allow-q8-upgrade", action="store_true", help="Allow --auto-mixed-bpw to upgrade ultra-sensitive matrices to Q8_0")
    ap.add_argument("--sensitivity-json", default="", help="Optional calibration/sensitivity JSON profile")
    ap.add_argument("--lib", default="", help="Optional path to libvtq_enc.so / vtq_enc.dll (omit for CPU-only pure-NumPy backend)")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs when --lib is provided")
    ap.add_argument("--max-shard-gb", type=float, default=32.0, help="Maximum GGUF shard size in GiB (default: 32.0)")
    ap.add_argument("--model-prefix", default="", help="Optional output GGUF filename prefix (default: out-dir name)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    convert_hf_checkpoint_to_vtq(
        args.hf_dir,
        args.out_dir,
        arch=args.arch,
        tier=args.tier,
        dense_q8=bool(args.dense_q8),
        auto_mixed_bpw=bool(args.auto_mixed_bpw),
        target_bpw=args.target_bpw,
        target_gb=args.target_gb,
        allow_q8_upgrade=bool(args.allow_q8_upgrade),
        sensitivity_json=args.sensitivity_json or None,
        lib_path=args.lib or None,
        gpu_ids=gpu_ids,
        max_shard_gb=args.max_shard_gb,
        model_prefix=args.model_prefix,
    )


if __name__ == "__main__":
    main()
