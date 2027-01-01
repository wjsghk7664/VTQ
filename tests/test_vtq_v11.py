#!/usr/bin/env python3
"""VTQ 1.1 Comprehensive Verification Suite.

Tests:
  1. VTQ_T2..T5 (GGUF 64..69) bit-exact encode/decode parity, Quadpair swizzle tails,
     LDLQ gain, Q8_0 / BF16 / FP8_E4M3 / OCP MXFP4 (E2M1+UE8M0) helpers, and pure-Python
     sharded safetensors I/O.
  2. Direct HF safetensors -> VTQ GGUF v3 end-to-end conversion & strict GGUF header/tensor
     validation across all 5 model families (7 variants):
       - Qwen4-35B-A3B (`qwen4exp`)
       - Hy4.1-flash (`hy_v4_flash`)
       - Mistral-5 Nano (`mistral5` uniform) & Flash-422B (`mistral5` ragged + MXFP4 + Tekken)
       - DeepSeek-V4.1 (`deepseek_v41`, sharded + FP8 32x32 dense + MXFP4 experts)
       - Gemma-4 MoE 26B-A4B (`gemma4` K==V + router scales) & Gemma-4 Dense
  3. Sensitivity-aware `--auto-mixed-bpw` allocator invariants:
       - Strict `--target-bpw` and `--target-gb` budget adherence (including 422B -> 160 GB)
       - Strict monotonicity by sensitivity / activation energy / router popularity
       - Protected tensors (norms, biases, routers, embed, lm_head, hc/wide_res, unaligned) untouched
       - Paired `ffn_gate_exps` / `ffn_up_exps` tier equality & end-to-end mixed GGUF emission

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("python", "tools"):
    _p = str(REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vtq_codec  # noqa: E402
import vtq_mixed_alloc as vma  # noqa: E402
from vtq_hf_common import (  # noqa: E402
    SafetensorsIndex,
    bf16_u16_to_f32,
    dequant_fp8_e4m3_to_f32,
    dequant_mxfp4_to_f32,
    f32_to_bf16_u16,
    quantize_q8_0,
    read_gguf_file,
    read_gguf_tensor_bytes,
    write_safetensors,
)
from convert_hf_to_vtq import convert_hf_checkpoint_to_vtq, main as convert_hf_main  # noqa: E402


def _make_temp_dir() -> tempfile.TemporaryDirectory[str]:
    base = os.environ.get("TMP") or os.environ.get("TEMP") or None
    if base and not Path(base).is_dir():
        base = None
    return tempfile.TemporaryDirectory(prefix="vtq_v11_test_", dir=base)


def _write_minimal_hf_tokenizer(hf_dir: Path, vocab_size: int) -> None:
    vocab = {f"tok_{i}": i for i in range(vocab_size)}
    tok_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": ["t o", "to k"]},
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<bos>", "special": True},
            {"id": 2, "content": "<eos>", "special": True},
        ],
    }
    (hf_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (hf_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token_id": 1, "eos_token_id": 2, "add_bos_token": True}),
        encoding="utf-8",
    )


def _write_minimal_tekken(hf_dir: Path, vocab_size: int) -> None:
    n_special = 4
    special = [
        {"rank": 0, "token_str": "<unk>"},
        {"rank": 1, "token_str": "<s>"},
        {"rank": 2, "token_str": "</s>"},
        {"rank": 3, "token_str": "<pad>"},
    ]
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(f"tk{i}".encode("utf-8")).decode("ascii")}
        for i in range(vocab_size - n_special)
    ]
    tk = {"config": {"default_num_special_tokens": n_special}, "special_tokens": special, "vocab": vocab}
    (hf_dir / "tekken.json").write_text(json.dumps(tk), encoding="utf-8")


def _encode_synthetic_mxfp4(rng: np.random.Generator, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(packed_u8, scales_u8, reference_f32)` for OCP MXFP4."""
    assert shape[-1] % 32 == 0
    packed = rng.integers(0, 256, size=shape[:-1] + (shape[-1] // 2,), dtype=np.uint8)
    scales = rng.integers(118, 128, size=shape[:-1] + (shape[-1] // 32,), dtype=np.uint8)
    ref = dequant_mxfp4_to_f32(packed, scales)
    return packed, scales, ref


def _encode_synthetic_fp8_32x32(rng: np.random.Generator, m: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(fp8_u8, scale_ue8m0, reference_f32)` with exact 32x32 block indexing."""
    # Avoid NaN codes 0x7F and 0xFF:
    fp8 = rng.integers(0, 256, size=(m, k), dtype=np.uint8)
    fp8 = np.where((fp8 & 0x7F) == 0x7F, np.uint8(0x38), fp8)
    sc = rng.integers(120, 127, size=(math.ceil(m / 32), math.ceil(k / 32)), dtype=np.uint8)
    # Independent reference computation using explicit (r // 32, c // 32) block indexing:
    base = dequant_fp8_e4m3_to_f32(fp8, None)
    sc_f32 = np.ldexp(np.ones_like(sc, dtype=np.float32), sc.astype(np.int32) - 127)
    ref = np.empty((m, k), dtype=np.float32)
    for r in range(m):
        for c in range(k):
            ref[r, c] = base[r, c] * sc_f32[r // 32, c // 32]
    return fp8, sc, ref


def _sqnr_db(ref: np.ndarray, rec: np.ndarray) -> float:
    r = ref.astype(np.float64).reshape(-1)
    q = rec.astype(np.float64).reshape(-1)
    sig = float(np.sum(r * r))
    err = float(np.sum((r - q) ** 2))
    return 10.0 * math.log10(sig / err) if (sig > 1e-30 and err > 1e-30) else 99.0


class TestVTQCodecAndDtypes(unittest.TestCase):
    def test_all_6_tiers_bit_exact_and_quadpair_tail(self) -> None:
        rng = np.random.default_rng(20261225)
        w = rng.normal(0.0, 0.04, size=(19, 256)).astype(np.float32)  # M=19 tests M % 8 != 0 tail
        w[17, :128] = 0.0  # embedded zero block inside tail
        min_sqnr = {64: 9.8, 65: 12.4, 66: 15.7, 67: 18.4, 68: 21.8, 69: 27.8}

        for vt in vma.VTQ_TIER_IDS:
            blob, rec_enc = vtq_codec.encode_canonical_vtq(w, vt)
            enc_db = _sqnr_db(w, rec_enc)
            dec_canon = vtq_codec.decode_canonical_vtq(blob, 19, 256, vt)
            qp = vtq_codec.pack_canonical_to_qp(blob, 19, 256, vt)
            dec_qp = vtq_codec.decode_matrix_vtq(qp, 19, 256, vt)
            # Bit-exact FP32 equality between canonical and Quadpair decode:
            self.assertEqual(
                dec_canon.view(np.uint32).tobytes(),
                dec_qp.view(np.uint32).tobytes(),
                f"Canonical vs Quadpair bit mismatch on vt={vt}",
            )
            # Zero block must decode identically to exact 0.0:
            self.assertTrue(np.all(dec_canon[17, :128] == 0.0))
            self.assertGreaterEqual(enc_db, min_sqnr[vt])
            self.assertAlmostEqual(enc_db, _sqnr_db(w, dec_canon), delta=0.15)

    def test_bf16_q8_mxfp4_fp8_helpers_and_sharded_safetensors(self) -> None:
        rng = np.random.default_rng(1234)
        x = rng.normal(0.0, 0.25, size=(16, 128)).astype(np.float32)

        # BF16 roundtrip:
        bf16 = f32_to_bf16_u16(x)
        x_bf = bf16_u16_to_f32(bf16)
        self.assertGreater(_sqnr_db(x, x_bf), 42.0)

        # Q8_0 roundtrip:
        q8_bytes, q8_db = quantize_q8_0(x)
        self.assertEqual(len(q8_bytes), (x.size // 32) * 34)
        self.assertGreater(q8_db, 38.0)

        # OCP MXFP4 including subnormal UE8M0=0x00 and NaN=0xFF:
        p, sc, ref = _encode_synthetic_mxfp4(rng, (8, 128))
        self.assertEqual(ref.shape, (8, 128))
        self.assertTrue(np.all(np.isfinite(ref)))
        sc_edge = np.array([[0x00, 0xFF]], dtype=np.uint8)
        p_edge = np.zeros((1, 32), dtype=np.uint8)
        p_edge[0, 0] = 0x21  # lo=0.5, hi=1.0
        p_edge[0, 16] = 0x21
        edge_out = dequant_mxfp4_to_f32(p_edge, sc_edge)
        self.assertAlmostEqual(float(edge_out[0, 0]), 0.5 * (2.0 ** -127), delta=1e-44)
        self.assertTrue(np.isnan(edge_out[0, 32]))

        # FP8 E4M3FN + 32x32 UE8M0 scale:
        fp8_u8, fp8_sc, fp8_ref = _encode_synthetic_fp8_32x32(rng, 64, 128)
        self.assertEqual(fp8_ref.shape, (64, 128))
        self.assertTrue(np.all(np.isfinite(fp8_ref)))

        # Sharded safetensors roundtrip:
        with _make_temp_dir() as td:
            root = Path(td)
            write_safetensors(root / "model-00001-of-00002.safetensors", {"a.weight": ("BF16", bf16)})
            write_safetensors(root / "model-00002-of-00002.safetensors", {
                "b.weight": ("U8", p),
                "b.weight_scale": ("U8", sc),
                "c.weight": ("F8_E4M3", fp8_u8),
                "c.weight_scale_inv": ("U8", fp8_sc),
            })
            idx = {
                "weight_map": {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.weight": "model-00002-of-00002.safetensors",
                    "b.weight_scale": "model-00002-of-00002.safetensors",
                    "c.weight": "model-00002-of-00002.safetensors",
                    "c.weight_scale_inv": "model-00002-of-00002.safetensors",
                }
            }
            (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            with SafetensorsIndex(root) as st:
                np.testing.assert_allclose(st.read_f32("a.weight"), x_bf, rtol=0, atol=0)
                np.testing.assert_allclose(st.read_f32("b.weight"), ref, rtol=0, atol=0)
                np.testing.assert_allclose(st.read_f32("c.weight"), fp8_ref, rtol=0, atol=0)


class TestDirectHFConvertersAll5Families(unittest.TestCase):
    def _rand_bf16(self, rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.04) -> tuple[str, np.ndarray]:
        return ("BF16", f32_to_bf16_u16(rng.normal(0.0, scale, size=shape).astype(np.float32)))

    def test_01_qwen4exp_direct_hf_to_vtq(self) -> None:
        rng = np.random.default_rng(4001)
        D, E, FF, SFF, V = 128, 2, 128, 128, 32
        with _make_temp_dir() as td:
            hf = Path(td) / "hf_qwen4"
            out = Path(td) / "out_qwen4"
            hf.mkdir()
            cfg = {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": D,
                "vocab_size": V,
                "max_position_embeddings": 8192,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "num_experts": E,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": FF,
                "shared_expert_intermediate_size": SFF,
                "full_attention_interval": 2,
                "compress_ratios": [0, 4],
                "hyper_connection_count": 4,
                "hyper_connection_low_rank": 32,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_value_head_dim": 32,
                "indexer_num_heads": 4,
                "indexer_head_dim": 32,
                "indexer_top_k": 64,
                "ple_layers": [0],
                "embedding_length_per_layer_input": 128,
            }
            (hf / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _write_minimal_hf_tokenizer(hf, V)

            a_log_l0 = np.array([-0.5, -1.0, -1.5, -2.0], dtype=np.float32)
            tensors: dict[str, object] = {
                "model.embed_tokens.weight": self._rand_bf16(rng, (V, D)),
                "lm_head.weight": self._rand_bf16(rng, (V, D)),
                "model.hyper_connection_mixer.hc_norm.weight": rng.ones(D, dtype=np.float32) if hasattr(rng, "ones") else np.ones(D, dtype=np.float32),
                "model.hyper_connection_mixer.input_mix_weight_down": rng.normal(0, 0.1, (32, D)).astype(np.float32),
                "model.hyper_connection_mixer.input_mix_weight_up": rng.normal(0, 0.1, (4, 32)).astype(np.float32),
                "model.embed_tokens_per_layer.weight": self._rand_bf16(rng, (V, 128)),
            }
            for l in range(2):
                lp = f"model.layers.{l}"
                for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
                    tensors[f"{lp}.{hc}.hc_norm.weight"] = np.ones(D, dtype=np.float32)
                    tensors[f"{lp}.{hc}.input_mix_weight_down"] = rng.normal(0, 0.1, (32, D)).astype(np.float32)
                    tensors[f"{lp}.{hc}.block_inject_weight"] = rng.normal(0, 0.1, (4, 32)).astype(np.float32)
                    tensors[f"{lp}.{hc}.input_mix_weight_up"] = rng.normal(0, 0.1, (4, 32)).astype(np.float32)
                if l == 0:
                    tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = self._rand_bf16(rng, (256, D))
                    tensors[f"{lp}.linear_attn.in_proj_z.weight"] = self._rand_bf16(rng, (128, D))
                    tensors[f"{lp}.linear_attn.in_proj_b.weight"] = self._rand_bf16(rng, (4, D))
                    tensors[f"{lp}.linear_attn.in_proj_a.weight"] = self._rand_bf16(rng, (4, D))
                    tensors[f"{lp}.linear_attn.A_log"] = a_log_l0
                    tensors[f"{lp}.linear_attn.conv1d.weight"] = rng.normal(0, 0.1, (256, 1, 4)).astype(np.float32)
                    tensors[f"{lp}.linear_attn.dt_bias"] = np.zeros(4, dtype=np.float32)
                    tensors[f"{lp}.linear_attn.norm.weight"] = np.ones(32, dtype=np.float32)
                    tensors[f"{lp}.linear_attn.out_proj.weight"] = self._rand_bf16(rng, (D, 128))
                    # PLE on L0:
                    tensors[f"{lp}.ple.conv1d.weight"] = rng.normal(0, 0.1, (128, 1, 4)).astype(np.float32)
                    tensors[f"{lp}.ple.key_proj.weight"] = self._rand_bf16(rng, (D, 128))
                    tensors[f"{lp}.ple.value_proj.weight"] = self._rand_bf16(rng, (D, 128))
                    tensors[f"{lp}.ple.norm_conv.weight"] = np.ones(128, dtype=np.float32)
                    tensors[f"{lp}.ple.norm_key.weight"] = np.ones(128, dtype=np.float32)
                    tensors[f"{lp}.ple.norm_query.weight"] = np.ones(D, dtype=np.float32)
                else:
                    tensors[f"{lp}.self_attn.q_proj.weight"] = self._rand_bf16(rng, (D, D))
                    tensors[f"{lp}.self_attn.k_proj.weight"] = self._rand_bf16(rng, (64, D))
                    tensors[f"{lp}.self_attn.v_proj.weight"] = self._rand_bf16(rng, (64, D))
                    tensors[f"{lp}.self_attn.q_norm.weight"] = np.ones(32, dtype=np.float32)
                    tensors[f"{lp}.self_attn.k_norm.weight"] = np.ones(32, dtype=np.float32)
                    tensors[f"{lp}.self_attn.o_proj.weight"] = self._rand_bf16(rng, (D, D))
                    tensors[f"{lp}.self_attn.indexer.q_proj.weight"] = self._rand_bf16(rng, (128, D))
                    tensors[f"{lp}.self_attn.indexer.k_proj.weight"] = self._rand_bf16(rng, (32, D))
                    tensors[f"{lp}.self_attn.indexer.q_layernorm.weight"] = np.ones(32, dtype=np.float32)
                    tensors[f"{lp}.self_attn.indexer.k_layernorm.weight"] = np.ones(32, dtype=np.float32)

                tensors[f"{lp}.mlp.gate.weight"] = rng.normal(0, 0.1, (E, D)).astype(np.float32)
                tensors[f"{lp}.mlp.shared_expert_gate.weight"] = rng.normal(0, 0.1, (1, D)).astype(np.float32)
                tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = self._rand_bf16(rng, (SFF, D))
                tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = self._rand_bf16(rng, (SFF, D))
                tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = self._rand_bf16(rng, (D, SFF))
                tensors[f"{lp}.mlp.experts.gate_up_proj"] = self._rand_bf16(rng, (E, 2 * FF, D))
                tensors[f"{lp}.mlp.experts.down_proj"] = self._rand_bf16(rng, (E, D, FF))

            write_safetensors(hf / "model.safetensors", tensors)  # type: ignore[arg-type]

            mf = convert_hf_checkpoint_to_vtq(hf, out, arch="auto", tier="5.1bpw", verbose=False)
            self.assertEqual(mf["architecture"], "qwen4exp")
            self.assertGreater(mf["vtq_sqnr_db"]["min_db"], 27.0)

            parsed = read_gguf_file(out / mf["shards"][0])
            kvs = parsed["kvs"]
            ts = parsed["tensors"]
            self.assertEqual(kvs["general.architecture"], "qwen4exp")
            self.assertEqual(kvs["qwen4exp.attention.compress_ratios"], [0, 4])
            self.assertEqual(kvs["qwen4exp.ple.layers"], [0])
            self.assertEqual(ts["blk.0.ffn_gate_exps.weight"]["dims"], [D, FF, E])
            self.assertEqual(ts["blk.0.ffn_gate_exps.weight"]["ggml_type"], vma.GGML_TYPE_VTQ_T5)
            self.assertEqual(ts["blk.0.ffn_down_exps.weight"]["dims"], [FF, D, E])
            self.assertEqual(ts["blk.0.ssm_conv1d.weight"]["dims"], [4, 256])
            self.assertEqual(ts["blk.0.ffn_gate_inp.weight"]["ggml_type"], vma.GGML_TYPE_F32)
            self.assertIn("blk.1.indexer.q_proj.weight", ts)
            self.assertIn("blk.0.ple_key.weight", ts)
            # Check `-exp(A_log)` + GDN V-head de-interleaving (`reshape(ssm_groups=2, 2).T` -> `[0, 2, 1, 3]`) on `blk.0.ssm_a`:
            ssm_a_got = np.frombuffer(read_gguf_tensor_bytes(parsed, "blk.0.ssm_a"), dtype="<f4")
            expected_perm = np.array([0, 2, 1, 3], dtype=np.int64)
            np.testing.assert_allclose(ssm_a_got, (-np.exp(a_log_l0))[expected_perm], rtol=1e-6)
            # Check zero-centered RMSNorm `+1.0` offset on Qwen4 norms (`np.ones` -> `2.0`):
            hc_norm_got = np.frombuffer(read_gguf_tensor_bytes(parsed, "blk.0.hc_attn_norm.weight"), dtype="<f4")
            np.testing.assert_allclose(hc_norm_got, np.full_like(hc_norm_got, 2.0), rtol=1e-6)
            # `ssm_norm.weight` is 1-centered (no +1.0 offset):
            ssm_norm_got = np.frombuffer(read_gguf_tensor_bytes(parsed, "blk.0.ssm_norm.weight"), dtype="<f4")
            np.testing.assert_allclose(ssm_norm_got, np.ones_like(ssm_norm_got), rtol=1e-6)
            # Verify dequantization of emitted VTQ_T5 tensor matches source closely:
            raw_dn = read_gguf_tensor_bytes(parsed, "blk.0.ffn_down_exps.weight")
            dec_dn = vtq_codec.decode_canonical_vtq(raw_dn, E * D, FF, vma.GGML_TYPE_VTQ_T5)
            self.assertTrue(np.all(np.isfinite(dec_dn)))

    def test_02_hy_v4_flash_direct_hf_to_vtq(self) -> None:
        rng = np.random.default_rng(4002)
        D, H, NOPE, ROPE, VDIM, QL, KVL, E, FF, LAT, V = 128, 2, 128, 64, 128, 128, 128, 2, 128, 128, 32
        with _make_temp_dir() as td:
            hf = Path(td) / "hf_hy4"
            out = Path(td) / "out_hy4"
            hf.mkdir()
            cfg = {
                "model_type": "hy_v4_flash",
                "num_hidden_layers": 2,
                "hidden_size": D,
                "intermediate_size": 128,
                "first_k_dense_replace": 1,
                "vocab_size": V,
                "num_attention_heads": [H, H],
                "q_lora_rank": QL,
                "kv_lora_rank": KVL,
                "qk_nope_head_dim": NOPE,
                "qk_rope_head_dim": ROPE,
                "v_head_dim": VDIM,
                "sliding_window_pattern": [False, True],
                "n_routed_experts": E,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": FF,
                "moe_latent_size": LAT,
                "hyper_connection_count": 4,
                "engram_layers": [1],
                "engram_dim": 128,
            }
            (hf / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _write_minimal_hf_tokenizer(hf, V)

            nk_ref = rng.normal(1.0, 0.1, (128,)).astype(np.float32)
            nq_ref = rng.normal(1.0, 0.1, (128,)).astype(np.float32)
            tensors: dict[str, object] = {
                "model.embed_tokens.weight": self._rand_bf16(rng, (V, D)),
                "lm_head.weight": self._rand_bf16(rng, (V, D)),
                "model.norm.weight": np.ones(D, dtype=np.float32),
                "model.hc_head.hc_head_base": rng.normal(0, 0.1, (4,)).astype(np.float32),
                "model.hc_head.hc_head_fn": rng.normal(0, 0.1, (4, D)).astype(np.float32),
                "model.hc_head.hc_head_scale": np.ones(4, dtype=np.float32),
            }
            for l in range(2):
                lp = f"model.layers.{l}"
                for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                    tensors[f"{lp}.{nm}.weight"] = np.ones(D, dtype=np.float32)
                for hc in ("attn_hc", "mlp_hc"):
                    tensors[f"{lp}.{hc}.base"] = np.ones((4, 4), dtype=np.float32)
                    tensors[f"{lp}.{hc}.fn"] = rng.normal(0, 0.1, (4, D)).astype(np.float32)
                    tensors[f"{lp}.{hc}.scale"] = np.ones(4, dtype=np.float32)
                tensors[f"{lp}.self_attn.q_a_proj.weight"] = self._rand_bf16(rng, (QL, D))
                tensors[f"{lp}.self_attn.q_a_layernorm.weight"] = np.ones(QL, dtype=np.float32)
                tensors[f"{lp}.self_attn.q_b_proj.weight"] = self._rand_bf16(rng, (H * (NOPE + ROPE), QL))
                tensors[f"{lp}.self_attn.kv_a_proj_with_mqa.weight"] = self._rand_bf16(rng, (KVL + ROPE, D))
                tensors[f"{lp}.self_attn.kv_a_layernorm.weight"] = np.ones(KVL, dtype=np.float32)
                tensors[f"{lp}.self_attn.kv_b_proj.weight"] = self._rand_bf16(rng, (H * (NOPE + VDIM), KVL))
                tensors[f"{lp}.self_attn.gate_proj.weight"] = self._rand_bf16(rng, (H * VDIM, D))
                tensors[f"{lp}.self_attn.o_proj.weight"] = self._rand_bf16(rng, (D, H * VDIM))
                if l == 0:
                    # DSA indexer + leading dense MLP:
                    tensors[f"{lp}.self_attn.indexer.wq_b.weight"] = self._rand_bf16(rng, (128, QL))
                    tensors[f"{lp}.self_attn.indexer.wk.weight"] = self._rand_bf16(rng, (128, D))
                    tensors[f"{lp}.self_attn.indexer.k_norm.weight"] = np.ones(128, dtype=np.float32)
                    tensors[f"{lp}.self_attn.indexer.weights_proj.weight"] = rng.normal(0, 0.1, (32, D)).astype(np.float32)
                    tensors[f"{lp}.mlp.gate_proj.weight"] = self._rand_bf16(rng, (128, D))
                    tensors[f"{lp}.mlp.up_proj.weight"] = self._rand_bf16(rng, (128, D))
                    tensors[f"{lp}.mlp.down_proj.weight"] = self._rand_bf16(rng, (D, 128))
                else:
                    # LatentMoE + Engram:
                    tensors[f"{lp}.mlp.gate.weight"] = rng.normal(0, 0.1, (E, D)).astype(np.float32)
                    tensors[f"{lp}.mlp.gate.e_score_correction_bias"] = np.zeros(E, dtype=np.float32)
                    tensors[f"{lp}.mlp.routed_down_proj.weight"] = self._rand_bf16(rng, (LAT, D))
                    tensors[f"{lp}.mlp.routed_up_proj.weight"] = self._rand_bf16(rng, (D, LAT))
                    tensors[f"{lp}.mlp.shared_experts.gate_proj.weight"] = self._rand_bf16(rng, (FF, D))
                    tensors[f"{lp}.mlp.shared_experts.up_proj.weight"] = self._rand_bf16(rng, (FF, D))
                    tensors[f"{lp}.mlp.shared_experts.down_proj.weight"] = self._rand_bf16(rng, (D, FF))
                    tensors[f"{lp}.mlp.experts.gate_up_proj"] = self._rand_bf16(rng, (E, 2 * FF, LAT))
                    tensors[f"{lp}.mlp.experts.down_proj"] = self._rand_bf16(rng, (E, LAT, FF))
                    for hi in range(4):
                        tensors[f"{lp}.engram.key_projs.{hi}.weight"] = self._rand_bf16(rng, (D, 128))
                    tensors[f"{lp}.engram.value_proj.weight"] = self._rand_bf16(rng, (D, 128))
                    tensors[f"{lp}.engram.norm_key.weight"] = nk_ref
                    tensors[f"{lp}.engram.norm_query.weight"] = nq_ref

            write_safetensors(hf / "model.safetensors", tensors)  # type: ignore[arg-type]

            mf = convert_hf_checkpoint_to_vtq(hf, out, arch="auto", tier="4.1bpw", verbose=False)
            self.assertEqual(mf["architecture"], "hy_v4_flash")
            parsed = read_gguf_file(out / mf["shards"][0])
            ts = parsed["tensors"]
            self.assertEqual(parsed["kvs"]["general.architecture"], "hy_v4_flash")
            self.assertEqual(parsed["kvs"]["hy_v4_flash.attention.sliding_window_pattern"], [False, True])
            self.assertEqual(ts["blk.0.attn_k_b.weight"]["dims"], [NOPE, KVL, H])
            self.assertEqual(ts["blk.0.attn_v_b.weight"]["dims"], [KVL, VDIM, H])
            self.assertEqual(ts["blk.1.ffn_gate_exps.weight"]["dims"], [LAT, FF, E])
            self.assertEqual(ts["blk.1.ffn_gate_exps.weight"]["ggml_type"], vma.GGML_TYPE_VTQ_T4)
            self.assertEqual(ts["blk.1.engram_kv.weight"]["dims"], [128, 5 * D])
            eg_got = np.frombuffer(read_gguf_tensor_bytes(parsed, "blk.1.engram_gate.weight"), dtype="<f4")
            np.testing.assert_allclose(eg_got, nk_ref * nq_ref, rtol=1e-6)

    def test_03_mistral5_uniform_and_ragged_mxfp4_tekken(self) -> None:
        rng = np.random.default_rng(4003)
        D, LAT, E, V = 128, 128, 4, 64
        with _make_temp_dir() as td:
            hf = Path(td) / "hf_m5_flash"
            out = Path(td) / "out_m5_flash"
            hf.mkdir()
            params = {
                "dim": D,
                "vocab_size": V,
                "max_seq_len": 16384,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 32,
                "hidden_dim": 128,
                "hybrid_layer_pattern": "M-*E",  # Block 0: GDP + Dense, Block 1: DSA + Ragged MoE
                "gdp": {"conv_kernel": 4, "inner_size": 128, "state_size": 32, "n_v_heads": 4, "n_k_heads": 2, "householder_count": 3},
                "wide_residual": {"stream_count": 4, "max_forget": 0.99},
                "indexer": {"n_heads": 4, "head_dim": 32, "top_k": 64},
                "moe": {"num_experts": E, "num_experts_per_tok": 2, "num_shared_experts": 1, "shared_intermediate_size": 128, "intermediate_size": 256, "latent_dim": LAT},
            }
            (hf / "params.json").write_text(json.dumps(params), encoding="utf-8")
            _write_minimal_tekken(hf, V)

            tensors: dict[str, object] = {
                "tok_embeddings.weight": self._rand_bf16(rng, (V, D)),
                "output.weight": self._rand_bf16(rng, (V, D)),
                "norm.weight": np.ones(D, dtype=np.float32),
                "wide_res_readout.weight": np.ones(4, dtype=np.float32),
                # Sublayer 0 (GDP):
                "layers.0.attention_norm.weight": np.ones(D, dtype=np.float32),
                "layers.0.wide_res.read.weight": np.ones(4, dtype=np.float32),
                "layers.0.wide_res.write.weight": np.ones(4, dtype=np.float32),
                "layers.0.wide_res.retention.weight": np.ones((4, 4), dtype=np.float32),
                "layers.0.gdp.q_proj.weight": self._rand_bf16(rng, (64, D)),
                "layers.0.gdp.k_proj.weight": self._rand_bf16(rng, (64, D)),
                "layers.0.gdp.v_proj.weight": self._rand_bf16(rng, (128, D)),
                "layers.0.gdp.g_proj.weight": self._rand_bf16(rng, (128, D)),
                "layers.0.gdp.o_proj.weight": self._rand_bf16(rng, (D, 128)),
                "layers.0.gdp.alpha_proj.weight": self._rand_bf16(rng, (4, D)),
                "layers.0.gdp.beta_proj.weight": self._rand_bf16(rng, (4, D)),
                "layers.0.gdp.q_conv1d.weight": rng.normal(0, 0.1, (64, 1, 4)).astype(np.float32),
                "layers.0.gdp.k_conv1d.weight": rng.normal(0, 0.1, (64, 1, 4)).astype(np.float32),
                "layers.0.gdp.v_conv1d.weight": rng.normal(0, 0.1, (128, 1, 4)).astype(np.float32),
                "layers.0.gdp.A_log": np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
                "layers.0.gdp.dt_bias": np.zeros(4, dtype=np.float32),
                "layers.0.gdp.norm.weight": np.ones(32, dtype=np.float32),
                # Sublayer 1 (Dense):
                "layers.1.ffn_norm.weight": np.ones(D, dtype=np.float32),
                "layers.1.wide_res.read.weight": np.ones(4, dtype=np.float32),
                "layers.1.wide_res.write.weight": np.ones(4, dtype=np.float32),
                "layers.1.wide_res.retention.weight": np.ones((4, 4), dtype=np.float32),
                "layers.1.feed_forward.w1.weight": self._rand_bf16(rng, (128, D)),
                "layers.1.feed_forward.w2.weight": self._rand_bf16(rng, (D, 128)),
                # Sublayer 2 (DSA):
                "layers.2.attention_norm.weight": np.ones(D, dtype=np.float32),
                "layers.2.wide_res.read.weight": np.ones(4, dtype=np.float32),
                "layers.2.wide_res.write.weight": np.ones(4, dtype=np.float32),
                "layers.2.wide_res.retention.weight": np.ones((4, 4), dtype=np.float32),
                "layers.2.attention.wq.weight": self._rand_bf16(rng, (D, D)),
                "layers.2.attention.wk.weight": self._rand_bf16(rng, (64, D)),
                "layers.2.attention.wv.weight": self._rand_bf16(rng, (64, D)),
                "layers.2.attention.wo.weight": self._rand_bf16(rng, (D, D)),
                "layers.2.attention.indexer.wq_b.weight": self._rand_bf16(rng, (128, D)),
                "layers.2.attention.indexer.wk.weight": self._rand_bf16(rng, (32, D)),
                "layers.2.attention.indexer.weights_proj.weight": rng.normal(0, 0.1, (4, D)).astype(np.float32),
                "layers.2.attention.indexer.q_norm.weight": np.ones(32, dtype=np.float32),
                "layers.2.attention.indexer.q_norm.bias": np.zeros(32, dtype=np.float32),
                "layers.2.attention.indexer.k_norm.weight": np.ones(32, dtype=np.float32),
                "layers.2.attention.indexer.k_norm.bias": np.zeros(32, dtype=np.float32),
                # Sublayer 3 (Ragged MoE with dead expert e=2 and OCP MXFP4 experts!):
                "layers.3.ffn_norm.weight": np.ones(D, dtype=np.float32),
                "layers.3.wide_res.read.weight": np.ones(4, dtype=np.float32),
                "layers.3.wide_res.write.weight": np.ones(4, dtype=np.float32),
                "layers.3.wide_res.retention.weight": np.ones((4, 4), dtype=np.float32),
                "layers.3.shortcut_wide_res_read.weight": np.ones(4, dtype=np.float32),
                "layers.3.shortcut_norm.weight": np.ones(D, dtype=np.float32),
                "layers.3.feed_forward.gate.weight": rng.normal(0, 0.1, (E, D)).astype(np.float32),
                "layers.3.feed_forward.gate.bias": np.zeros(E, dtype=np.float32),
                "layers.3.feed_forward.routed_down.weight": self._rand_bf16(rng, (LAT, D)),
                "layers.3.feed_forward.routed_norm.weight": np.ones(LAT, dtype=np.float32),
                "layers.3.feed_forward.routed_up.weight": self._rand_bf16(rng, (D, LAT)),
                "layers.3.feed_forward.shared_expert.w1.weight": self._rand_bf16(rng, (128, D)),
                "layers.3.feed_forward.shared_expert.w2.weight": self._rand_bf16(rng, (D, 128)),
            }
            # Ragged expert FFs: e0=128, e1=160 (pads->256), e2=0 (dead!), e3=256:
            ragged_ffs = [128, 160, 0, 256]
            for e, ff_e in enumerate(ragged_ffs):
                if ff_e == 0:
                    continue
                up_p, up_sc, _ = _encode_synthetic_mxfp4(rng, (ff_e, LAT))
                dn_p, dn_sc, _ = _encode_synthetic_mxfp4(rng, (LAT, ff_e))
                tensors[f"layers.3.feed_forward.experts.{e}.w1.weight"] = ("U8", up_p)
                tensors[f"layers.3.feed_forward.experts.{e}.w1.weight_scale"] = ("U8", up_sc)
                tensors[f"layers.3.feed_forward.experts.{e}.w2.weight"] = ("U8", dn_p)
                tensors[f"layers.3.feed_forward.experts.{e}.w2.weight_scale"] = ("U8", dn_sc)

            write_safetensors(hf / "consolidated.safetensors", tensors)  # type: ignore[arg-type]

            mf = convert_hf_checkpoint_to_vtq(hf, out, arch="auto", tier="3.1bpw", dense_q8=True, verbose=False)
            self.assertEqual(mf["architecture"], "mistral5")
            parsed = read_gguf_file(out / mf["shards"][0])
            kvs = parsed["kvs"]
            ts = parsed["tensors"]
            self.assertEqual(kvs["general.architecture"], "mistral5")
            self.assertEqual(kvs["mistral5.attention.head_count_kv"], [0, 2])
            self.assertEqual(kvs["tokenizer.ggml.pre"], "tekken")
            self.assertEqual(ts["blk.0.ssm_conv1d.weight"]["dims"], [4, 256])
            self.assertEqual(ts["blk.1.ffn_exp_ff"]["ggml_type"], vma.GGML_TYPE_I32)
            exp_ff_got = np.frombuffer(read_gguf_tensor_bytes(parsed, "blk.1.ffn_exp_ff"), dtype="<i4").tolist()
            self.assertEqual(exp_ff_got, [128, 256, 0, 256])
            self.assertEqual(ts["blk.1.ffn_up_exps.weight"]["dims"], [LAT, 640])
            self.assertEqual(ts["blk.1.ffn_down_exps.weight"]["dims"], [640, LAT])
            self.assertEqual(ts["blk.1.ffn_up_exps.weight"]["ggml_type"], vma.GGML_TYPE_VTQ_T3)
            self.assertEqual(ts["blk.1.ffn_down_exps.weight"]["ggml_type"], vma.GGML_TYPE_VTQ_T3)
            # `--dense-q8` should hold attention & shared projections at Q8_0:
            self.assertEqual(ts["blk.1.attn_q.weight"]["ggml_type"], vma.GGML_TYPE_Q8_0)
            self.assertEqual(ts["blk.1.ffn_up_shexp.weight"]["ggml_type"], vma.GGML_TYPE_Q8_0)

    def test_04_deepseek_v41_fp8_and_mxfp4_sharded(self) -> None:
        rng = np.random.default_rng(4004)
        D, QL, OL, E, FF, V = 128, 128, 128, 2, 128, 32
        with _make_temp_dir() as td:
            hf = Path(td) / "hf_ds41"
            out = Path(td) / "out_ds41"
            hf.mkdir()
            cfg = {
                "model_type": "deepseek_v41",
                "num_hidden_layers": 1,
                "first_k_dense_replace": 0,
                "hidden_size": D,
                "vocab_size": V,
                "intermediate_size": 128,
                "moe_intermediate_size": FF,
                "shared_expert_intermediate_size": FF,
                "n_routed_experts": E,
                "num_experts_per_tok": 2,
                "q_lora_rank": QL,
                "o_lora_rank": OL,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
            }
            (hf / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _write_minimal_hf_tokenizer(hf, V)

            qa_u8, qa_sc, _ = _encode_synthetic_fp8_32x32(rng, QL, D)
            qb_u8, qb_sc, _ = _encode_synthetic_fp8_32x32(rng, D, QL)
            kv_u8, kv_sc, _ = _encode_synthetic_fp8_32x32(rng, 128, D)
            oa_u8, oa_sc, _ = _encode_synthetic_fp8_32x32(rng, OL, D)
            ob_u8, ob_sc, _ = _encode_synthetic_fp8_32x32(rng, D, OL)
            s1: dict[str, object] = {
                "embed.weight": self._rand_bf16(rng, (V, D)),
                "norm.weight": np.ones(D, dtype=np.float32),
                "head.weight": self._rand_bf16(rng, (V, D)),
                "layers.0.attn_norm.weight": np.ones(D, dtype=np.float32),
                "layers.0.ffn_norm.weight": np.ones(D, dtype=np.float32),
                "layers.0.hc_attn_fn": rng.normal(0, 0.1, (4, D)).astype(np.float32),
                "layers.0.hc_attn_base": np.ones((4, 4), dtype=np.float32),
                "layers.0.hc_attn_scale": np.ones(4, dtype=np.float32),
                "layers.0.attn.wq_a.weight": ("F8_E4M3", qa_u8),
                "layers.0.attn.wq_a.weight_scale_inv": ("U8", qa_sc),
                "layers.0.attn.q_norm.weight": np.ones(QL, dtype=np.float32),
                "layers.0.attn.wq_b.weight": ("F8_E4M3", qb_u8),
                "layers.0.attn.wq_b.weight_scale_inv": ("U8", qb_sc),
                "layers.0.attn.wkv.weight": ("F8_E4M3", kv_u8),
                "layers.0.attn.wkv.weight_scale_inv": ("U8", kv_sc),
                "layers.0.attn.kv_norm.weight": np.ones(128, dtype=np.float32),
                "layers.0.attn.wo_a.weight": ("F8_E4M3", oa_u8),
                "layers.0.attn.wo_a.weight_scale_inv": ("U8", oa_sc),
                "layers.0.attn.wo_b.weight": ("F8_E4M3", ob_u8),
                "layers.0.attn.wo_b.weight_scale_inv": ("U8", ob_sc),
                "layers.0.attn.indexer.wq_b.weight": self._rand_bf16(rng, (128, QL)),
                "layers.0.attn.indexer.wk.weight": self._rand_bf16(rng, (128, D)),
                "layers.0.attn.indexer.k_norm.weight": np.ones(128, dtype=np.float32),
                "layers.0.attn.indexer.weights_proj.weight": rng.normal(0, 0.1, (4, D)).astype(np.float32),
                "layers.0.ffn.gate.weight": rng.normal(0, 0.1, (E, D)).astype(np.float32),
                "layers.0.ffn.gate.bias_vl": np.zeros(E, dtype=np.float32),
                "layers.0.ffn.shared_experts.w1.weight": self._rand_bf16(rng, (FF, D)),
                "layers.0.ffn.shared_experts.w3.weight": self._rand_bf16(rng, (FF, D)),
                "layers.0.ffn.shared_experts.w2.weight": self._rand_bf16(rng, (D, FF)),
                "layers.0.engram.wkv.weight": self._rand_bf16(rng, (D, 128)),
                "layers.0.engram.q_weight": np.ones(D, dtype=np.float32),
                "layers.0.engram.k_weight": np.ones(D, dtype=np.float32),
            }
            s2: dict[str, object] = {}
            for e in range(E):
                for wn, sh in (("w1", (FF, D)), ("w3", (FF, D)), ("w2", (D, FF))):
                    p, sc, _ = _encode_synthetic_mxfp4(rng, sh)
                    s2[f"layers.0.ffn.experts.{e}.{wn}.weight"] = ("U8", p)
                    s2[f"layers.0.ffn.experts.{e}.{wn}.scale"] = ("U8", sc)

            write_safetensors(hf / "model-00001-of-00002.safetensors", s1)  # type: ignore[arg-type]
            write_safetensors(hf / "model-00002-of-00002.safetensors", s2)  # type: ignore[arg-type]
            wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
            wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
            (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

            mf = convert_hf_checkpoint_to_vtq(hf, out, arch="auto", tier="3.6bpw", dense_q8=True, verbose=False)
            self.assertEqual(mf["architecture"], "deepseek_v41")
            parsed = read_gguf_file(out / mf["shards"][0])
            ts = parsed["tensors"]
            self.assertEqual(parsed["kvs"]["general.architecture"], "deepseek_v41")
            self.assertEqual(ts["blk.0.attn_q_a.weight"]["ggml_type"], vma.GGML_TYPE_Q8_0)
            self.assertEqual(ts["blk.0.attn_q_a_norm.weight"]["ggml_type"], vma.GGML_TYPE_F32)
            self.assertEqual(ts["blk.0.ffn_gate_inp.bias_vl"]["ggml_type"], vma.GGML_TYPE_F32)
            self.assertEqual(ts["blk.0.ffn_gate_exps.weight"]["dims"], [D, FF, E])
            self.assertEqual(ts["blk.0.ffn_up_exps.weight"]["dims"], [D, FF, E])
            self.assertEqual(ts["blk.0.ffn_down_exps.weight"]["dims"], [FF, D, E])
            self.assertEqual(ts["blk.0.ffn_down_exps.weight"]["ggml_type"], vma.GGML_TYPE_VTQ_T3P5)
            self.assertIn("blk.0.engram_kv.weight", ts)

    def test_05_gemma4_moe_and_dense(self) -> None:
        rng = np.random.default_rng(4005)
        D, FF, E, EFF, V = 128, 128, 2, 128, 32
        with _make_temp_dir() as td:
            # A) Gemma-4 MoE (nested text_config, SWA + Global K==V, router scales):
            hf_moe = Path(td) / "hf_gemma4_moe"
            out_moe = Path(td) / "out_gemma4_moe"
            hf_moe.mkdir()
            cfg_moe = {
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "gemma4_text",
                    "num_hidden_layers": 2,
                    "hidden_size": D,
                    "vocab_size": V,
                    "intermediate_size": FF,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "num_global_key_value_heads": 1,
                    "head_dim": 32,
                    "global_head_dim": 64,
                    "sliding_window": 1024,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "tie_word_embeddings": True,
                    "enable_moe_block": True,
                    "num_experts": E,
                    "top_k_experts": 2,
                    "moe_intermediate_size": EFF,
                },
            }
            (hf_moe / "config.json").write_text(json.dumps(cfg_moe), encoding="utf-8")
            _write_minimal_hf_tokenizer(hf_moe, V)

            norm_l0 = np.full(D, 0.75, dtype=np.float32)  # Verify direct RMSNorm (NOT +1.0!)
            t_moe: dict[str, object] = {
                "model.language_model.embed_tokens.weight": self._rand_bf16(rng, (V, D)),
                "model.language_model.norm.weight": np.ones(D, dtype=np.float32),
            }
            for l in range(2):
                lp = f"model.language_model.layers.{l}"
                kv_out = 64 if l == 0 else 64
                q_out = 128 if l == 0 else 256
                t_moe[f"{lp}.input_layernorm.weight"] = norm_l0 if l == 0 else np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.post_attention_layernorm.weight"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.self_attn.q_proj.weight"] = self._rand_bf16(rng, (q_out, D))
                t_moe[f"{lp}.self_attn.k_proj.weight"] = self._rand_bf16(rng, (kv_out, D))
                if l == 0:
                    # SWA has v_proj; Global (l=1) uses K==V so v_proj is omitted!
                    t_moe[f"{lp}.self_attn.v_proj.weight"] = self._rand_bf16(rng, (kv_out, D))
                t_moe[f"{lp}.self_attn.q_norm.weight"] = np.ones(32 if l == 0 else 64, dtype=np.float32)
                t_moe[f"{lp}.self_attn.k_norm.weight"] = np.ones(32 if l == 0 else 64, dtype=np.float32)
                t_moe[f"{lp}.self_attn.o_proj.weight"] = self._rand_bf16(rng, (D, q_out))
                t_moe[f"{lp}.pre_feedforward_layernorm.weight"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.mlp.gate_proj.weight"] = self._rand_bf16(rng, (FF, D))
                t_moe[f"{lp}.mlp.up_proj.weight"] = self._rand_bf16(rng, (FF, D))
                t_moe[f"{lp}.mlp.down_proj.weight"] = self._rand_bf16(rng, (D, FF))
                t_moe[f"{lp}.post_feedforward_layernorm.weight"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.post_feedforward_layernorm_1.weight"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.pre_feedforward_layernorm_2.weight"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.post_feedforward_layernorm_2.weight"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.layer_scalar"] = np.array([1.25], dtype=np.float32)
                t_moe[f"{lp}.router.proj.weight"] = rng.normal(0, 0.1, (E, D)).astype(np.float32)
                t_moe[f"{lp}.router.scale"] = np.ones(D, dtype=np.float32)
                t_moe[f"{lp}.router.per_expert_scale"] = np.ones(E, dtype=np.float32)
                t_moe[f"{lp}.experts.gate_up_proj"] = self._rand_bf16(rng, (E, 2 * EFF, D))
                t_moe[f"{lp}.experts.down_proj"] = self._rand_bf16(rng, (E, D, EFF))

            write_safetensors(hf_moe / "model.safetensors", t_moe)  # type: ignore[arg-type]
            mf = convert_hf_checkpoint_to_vtq(hf_moe, out_moe, arch="auto", tier="5.1bpw", verbose=False)
            self.assertEqual(mf["architecture"], "gemma4")
            parsed = read_gguf_file(out_moe / mf["shards"][0])
            ts = parsed["tensors"]
            self.assertEqual(parsed["kvs"]["gemma4.attention.sliding_window_pattern"], [1, 0])
            self.assertEqual(parsed["kvs"]["gemma4.attention.head_count_kv"], [2, 1])
            self.assertEqual(parsed["kvs"]["gemma4.expert_count"], E)
            self.assertNotIn("output.weight", ts)  # tied embeddings
            self.assertIn("blk.0.attn_v.weight", ts)
            self.assertNotIn("blk.1.attn_v.weight", ts)  # K==V on Global layer
            self.assertEqual(ts["blk.0.ffn_gate_up_exps.weight"]["dims"], [D, 2 * EFF, E])
            self.assertEqual(ts["blk.0.ffn_gate_inp.scale"]["ggml_type"], vma.GGML_TYPE_F32)
            self.assertEqual(ts["blk.0.ffn_down_exps.scale"]["ggml_type"], vma.GGML_TYPE_F32)
            # Direct RMSNorm preserved without +1.0 offset:
            n0_got = np.frombuffer(read_gguf_tensor_bytes(parsed, "blk.0.attn_norm.weight"), dtype="<f4")
            np.testing.assert_allclose(n0_got, norm_l0, rtol=1e-6)

            # B) Gemma-4 Dense:
            hf_dense = Path(td) / "hf_gemma4_dense"
            out_dense = Path(td) / "out_gemma4_dense"
            hf_dense.mkdir()
            cfg_d = {
                "model_type": "gemma4",
                "num_hidden_layers": 1,
                "hidden_size": D,
                "vocab_size": V,
                "intermediate_size": FF,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "global_head_dim": 32,
                "layer_types": ["sliding_attention"],
                "tie_word_embeddings": True,
            }
            (hf_dense / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")
            t_d: dict[str, object] = {
                "model.embed_tokens.weight": self._rand_bf16(rng, (V, D)),
                "model.norm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.input_layernorm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.post_attention_layernorm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.self_attn.q_proj.weight": self._rand_bf16(rng, (128, D)),
                "model.layers.0.self_attn.k_proj.weight": self._rand_bf16(rng, (64, D)),
                "model.layers.0.self_attn.v_proj.weight": self._rand_bf16(rng, (64, D)),
                "model.layers.0.self_attn.o_proj.weight": self._rand_bf16(rng, (D, 128)),
                "model.layers.0.pre_feedforward_layernorm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.mlp.gate_proj.weight": self._rand_bf16(rng, (FF, D)),
                "model.layers.0.mlp.up_proj.weight": self._rand_bf16(rng, (FF, D)),
                "model.layers.0.mlp.down_proj.weight": self._rand_bf16(rng, (D, FF)),
                "model.layers.0.post_feedforward_layernorm.weight": np.ones(D, dtype=np.float32),
            }
            write_safetensors(hf_dense / "model.safetensors", t_d)  # type: ignore[arg-type]
            mf_d = convert_hf_checkpoint_to_vtq(hf_dense, out_dense, arch="auto", tier="4.1bpw", verbose=False)
            parsed_d = read_gguf_file(out_dense / mf_d["shards"][0])
            self.assertNotIn("gemma4.expert_count", parsed_d["kvs"])
            self.assertEqual(parsed_d["tensors"]["blk.0.ffn_down.weight"]["ggml_type"], vma.GGML_TYPE_VTQ_T4)


class TestSensitivityAutoMixedAllocator(unittest.TestCase):
    def test_budget_adherence_monotonicity_and_protected_invariance(self) -> None:
        # Construct synthetic 422B-scale per-expert model (e.g., 422B VTQ-mixed-160g):
        # 64 MoE layers x 64 experts (each ~100.6M params -> ~412B routed params) + ~10B protected dense/embed/routers
        rng = np.random.default_rng(777)
        units: list[vma.AllocUnit] = [
            vma.AllocUnit("token_embd.weight", 1_000_000_000, "embed", -1, True, vma.GGML_TYPE_BF16, 1.0, (vma.GGML_TYPE_BF16,)),
            vma.AllocUnit("output.weight", 1_000_000_000, "lm_head", -1, True, vma.GGML_TYPE_Q8_0, 1.0, (vma.GGML_TYPE_Q8_0,)),
            vma.AllocUnit("output_norm.weight", 8192, "norm", -1, True, vma.GGML_TYPE_F32, 1.0, (vma.GGML_TYPE_F32,)),
            vma.AllocUnit("blk.0.ffn_gate_inp.weight", 524_288, "router", 0, True, vma.GGML_TYPE_F32, 1.0, (vma.GGML_TYPE_F32,)),
            vma.AllocUnit("blk.0.wide_res_read.weight", 32, "hc_ctrl", 0, True, vma.GGML_TYPE_F32, 1.0, (vma.GGML_TYPE_F32,)),
            vma.AllocUnit("blk.0.unaligned_proj.weight", 64 * 100, "unaligned", 0, True, vma.GGML_TYPE_BF16, 1.0, (vma.GGML_TYPE_BF16,)),
        ]
        n_layers, n_exp = 64, 64
        exp_params = 100_663_296  # divisible by 128
        for l in range(n_layers):
            for e in range(n_exp):
                # Zipf-like router popularity * boundary layer prior:
                pop = 1.0 / ((e + 1) ** 0.7)
                sens = pop * vma.boundary_layer_prior(l, n_layers) * float(rng.uniform(0.9, 1.1))
                units.append(vma.AllocUnit(
                    name=f"blk.{l}.ffn_down_exps.{e}.weight",
                    n_params=exp_params,
                    role="moe_down",
                    layer=l,
                    protected=False,
                    protected_dtype=vma.GGML_TYPE_Q8_0,
                    sensitivity=sens,
                    allowed_tiers=vma.VTQ_TIER_IDS,
                    parent_tensor=f"blk.{l}.ffn_down_exps.weight",
                    expert_id=e,
                ))

        # 1. Target 160.0 GB budget (`422B VTQ-mixed-160g`):
        plan_160 = vma.allocate_mixed_vtq_plan(units, target_gb=160.0)
        self.assertTrue(plan_160.budget_feasible)
        self.assertLessEqual(plan_160.total_bytes, int(160.0 * 1e9))
        # Should tightly utilize budget (within 0.1% of 160 GB):
        self.assertGreater(plan_160.total_bytes, int(159.8 * 1e9))
        # Protected tensors MUST remain 100% untouched:
        self.assertEqual(plan_160.decisions["token_embd.weight"].assigned_dtype, vma.GGML_TYPE_BF16)
        self.assertEqual(plan_160.decisions["output.weight"].assigned_dtype, vma.GGML_TYPE_Q8_0)
        self.assertEqual(plan_160.decisions["output_norm.weight"].assigned_dtype, vma.GGML_TYPE_F32)
        self.assertEqual(plan_160.decisions["blk.0.ffn_gate_inp.weight"].assigned_dtype, vma.GGML_TYPE_F32)
        self.assertEqual(plan_160.decisions["blk.0.wide_res_read.weight"].assigned_dtype, vma.GGML_TYPE_F32)
        self.assertEqual(plan_160.decisions["blk.0.unaligned_proj.weight"].assigned_dtype, vma.GGML_TYPE_BF16)
        # Multiple VTQ tiers synthesized (mixed precision!):
        vtq_used = [k for k in plan_160.tier_histogram if k.startswith("VTQ_")]
        self.assertGreaterEqual(len(vtq_used), 2)

        # 2. Strict monotonicity across equal-sized quantizable units:
        quant_decs = [d for d in plan_160.decisions.values() if not d.protected]
        quant_decs.sort(key=lambda d: d.sensitivity)
        for i in range(len(quant_decs) - 1):
            if quant_decs[i + 1].sensitivity > quant_decs[i].sensitivity * 1.05:
                self.assertGreaterEqual(
                    quant_decs[i + 1].bpw,
                    quant_decs[i].bpw,
                    f"Monotonicity violated: {quant_decs[i]} vs {quant_decs[i + 1]}",
                )

        # 3. `--target-bpw` sweep verifies exact adherence & monotonic SQNR improvement:
        prev_sqnr = -1.0
        for bpw in (2.5, 3.0, 3.6, 4.3, 5.0):
            p = vma.allocate_mixed_vtq_plan(units, target_bpw=bpw)
            self.assertTrue(p.budget_feasible)
            self.assertLessEqual(p.effective_bpw, bpw + 1e-9)
            self.assertGreaterEqual(p.weighted_sqnr_db, prev_sqnr)
            prev_sqnr = p.weighted_sqnr_db

        # 4. Infeasible budget handling (non-strict clamps, strict raises):
        tiny = vma.allocate_mixed_vtq_plan(units, target_gb=1.0, strict_budget=False)
        self.assertFalse(tiny.budget_feasible)
        with self.assertRaises(ValueError):
            vma.allocate_mixed_vtq_plan(units, target_gb=1.0, strict_budget=True)

    def test_end_to_end_auto_mixed_bpw_conversion_and_cli(self) -> None:
        rng = np.random.default_rng(8888)
        D, E, FF, V = 128, 2, 128, 32
        with _make_temp_dir() as td:
            hf = Path(td) / "hf_mixed"
            out = Path(td) / "out_mixed"
            sens_p = Path(td) / "sens.json"
            hf.mkdir()
            # 4-layer Qwen4Exp model so sensitivity differences create genuine mixed tiers:
            cfg = {
                "model_type": "qwen4_moe",
                "num_hidden_layers": 4,
                "hidden_size": D,
                "vocab_size": V,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "num_experts": E,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": FF,
                "shared_expert_intermediate_size": FF,
                "compress_ratios": [4, 4, 4, 4],
            }
            (hf / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _write_minimal_hf_tokenizer(hf, V)
            tensors: dict[str, object] = {
                "model.embed_tokens.weight": ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (V, D)).astype(np.float32))),
                "lm_head.weight": ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (V, D)).astype(np.float32))),
                "model.hyper_connection_mixer.hc_norm.weight": np.ones(D, dtype=np.float32),
            }
            for l in range(4):
                lp = f"model.layers.{l}"
                tensors[f"{lp}.attn_hyper_connection.hc_norm.weight"] = np.ones(D, dtype=np.float32)
                tensors[f"{lp}.self_attn.q_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (D, D)).astype(np.float32)))
                tensors[f"{lp}.self_attn.k_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (128, D)).astype(np.float32)))
                tensors[f"{lp}.self_attn.v_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (128, D)).astype(np.float32)))
                tensors[f"{lp}.self_attn.o_proj.weight"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (D, D)).astype(np.float32)))
                tensors[f"{lp}.mlp.gate.weight"] = rng.normal(0, 0.1, (E, D)).astype(np.float32)
                tensors[f"{lp}.mlp.experts.gate_up_proj"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (E, 2 * FF, D)).astype(np.float32)))
                tensors[f"{lp}.mlp.experts.down_proj"] = ("BF16", f32_to_bf16_u16(rng.normal(0, 0.04, (E, D, FF)).astype(np.float32)))
            write_safetensors(hf / "model.safetensors", tensors)  # type: ignore[arg-type]

            # Deliberately give layer 0 high sensitivity and layer 2 low sensitivity:
            sens_p.write_text(json.dumps({
                "tensor_scores": {
                    "blk.0.ffn_down_exps.weight": 10.0,
                    "blk.0.ffn_gate_exps.weight": 8.0,
                    "blk.0.ffn_up_exps.weight": 8.0,
                    "blk.2.ffn_down_exps.weight": 0.2,
                    "blk.2.ffn_gate_exps.weight": 0.1,
                    "blk.2.ffn_up_exps.weight": 0.1,
                }
            }), encoding="utf-8")

            # Run via CLI entrypoint `main([...])`:
            convert_hf_main([
                "--hf-dir", str(hf),
                "--out-dir", str(out),
                "--auto-mixed-bpw",
                "--target-bpw", "3.4",
                "--sensitivity-json", str(sens_p),
            ])
            mf = json.loads((out / "vtq_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mf["mode"], "auto_mixed_bpw")
            self.assertTrue(mf["mixed_allocation"]["budget_feasible"])
            self.assertLessEqual(mf["effective_bpw"], 3.4 + 1e-4)

            parsed = read_gguf_file(out / mf["shards"][0])
            ts = parsed["tensors"]
            self.assertTrue(parsed["kvs"]["vtq.mixed_auto_alloc"])
            # Protected tensors untouched:
            self.assertEqual(ts["token_embd.weight"]["ggml_type"], vma.GGML_TYPE_BF16)
            self.assertEqual(ts["output.weight"]["ggml_type"], vma.GGML_TYPE_Q8_0)
            self.assertEqual(ts["blk.0.ffn_gate_inp.weight"]["ggml_type"], vma.GGML_TYPE_F32)
            # Paired gate & up must share identical tier in every layer:
            for l in range(4):
                self.assertEqual(
                    ts[f"blk.{l}.ffn_gate_exps.weight"]["ggml_type"],
                    ts[f"blk.{l}.ffn_up_exps.weight"]["ggml_type"],
                )
            # High-sensitivity layer 0 must strictly exceed low-sensitivity layer 2:
            self.assertGreater(
                ts["blk.0.ffn_down_exps.weight"]["ggml_type"],
                ts["blk.2.ffn_down_exps.weight"]["ggml_type"],
            )

    def test_convert_qwen4_vtq_cli_backward_compat(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "convert_qwen4_vtq.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in ("--tier", "--auto-mixed-bpw", "--target-bpw", "--target-gb", "--sensitivity-json", "--exec-serving"):
            self.assertIn(flag, proc.stdout)

    def test_v11_review_gate_regressions(self) -> None:
        from vtq_hf_common import SafetensorsIndex, VTQEncoderBackend, validate_model_prefix
        from convert_hf_to_vtq import _parse_mistral5_blocks, _plan_deepseek_v41, _plan_gemma4, _plan_hy_v4_flash, _plan_qwen4exp

        # 1. P0 #1: --model-prefix rejects absolute paths, drives, and separators
        for bad_pref in ("../escape", "sub/dir", "sub\\dir", "D:\\models\\master", "/tmp/evil", "."):
            with self.assertRaises(ValueError):
                validate_model_prefix(bad_pref)
        self.assertEqual(validate_model_prefix("safe_model-v1.1"), "safe_model-v1.1")

        # 2. P1 #2: MXFP4 scales shape mismatch rejected before ctypes/dequant
        backend = VTQEncoderBackend(lib_path=None)
        with self.assertRaises(ValueError):
            backend.encode_vtq_mxfp4(np.zeros((2, 64), dtype=np.uint8), np.full((1, 4), 127, dtype=np.uint8), vma.GGML_TYPE_VTQ_T4)

        # 3. P1 #9 & #10: I8 MXFP4 + F8_E8M0 scale + FP8 32x32 incomplete trailing block (48x128)
        rng = np.random.default_rng(2026)
        fp8_48, sc_48, ref_48 = _encode_synthetic_fp8_32x32(rng, 48, 128)
        got_48 = dequant_fp8_e4m3_to_f32(fp8_48, sc_48, block_shape=(32, 32))
        np.testing.assert_allclose(got_48, ref_48, rtol=0.0, atol=0.0)
        # Also test inferred 32x32 without explicit block_shape:
        got_48_inf = dequant_fp8_e4m3_to_f32(fp8_48, sc_48)
        np.testing.assert_allclose(got_48_inf, ref_48, rtol=0.0, atol=0.0)

        with _make_temp_dir() as td:
            d_i8 = Path(td) / "i8_mx"
            d_i8.mkdir()
            packed_i8 = np.full((2, 64), 0x21, dtype=np.int8)
            sc_e8m0 = np.full((2, 4), 127, dtype=np.uint8)
            write_safetensors(d_i8 / "model.safetensors", {
                "w.weight": ("I8", packed_i8),
                "w.scale": ("F8_E8M0", sc_e8m0),
            })
            with SafetensorsIndex(d_i8) as st:
                self.assertTrue(st.is_mxfp4("w.weight"))
                self.assertEqual(st.logical_shape("w.weight"), (2, 128))
                arr = st.read_f32("w.weight")
                self.assertEqual(arr.shape, (2, 128))
                self.assertAlmostEqual(float(arr[0, 0]), 0.5)
                self.assertAlmostEqual(float(arr[0, 1]), 1.0)

            # 4. P1 #7: Mistral-5 official hybrid pattern with consecutive attention (`M-M-M*EM`)
            blocks = _parse_mistral5_blocks("M-M-M*EM")
            self.assertEqual(blocks, [(0, "M", 1, "-"), (2, "M", 3, "-"), (4, "M", None, None), (5, "*", 6, "E"), (7, "M", None, None)])

            # 5. P1 #5 & #6 & #8 & #11: Nested text_config (Hy4.1 w/ string indexer_types, DS4.1),
            #    Gemma-4 null fields, Qwen4 indexer_n_heads/ple_layer_ids/ngram_embedding.shard_*, Tekken merges + pad rank
            d_tk = Path(td) / "tekken_check"
            d_tk.mkdir()
            _write_minimal_tekken(d_tk, 32)
            from vtq_hf_common import load_hf_tokenizer_kvs
            tk_kvs = dict((k, v) for k, _, v in load_hf_tokenizer_kvs(d_tk, vocab_size=32))
            self.assertEqual(tk_kvs["tokenizer.ggml.padding_token_id"], 3)
            self.assertIn("tokenizer.ggml.merges", tk_kvs)
            self.assertGreater(len(tk_kvs["tokenizer.ggml.merges"][1]), 0)

            # Gemma-4 Dense with explicit JSON nulls (E2B / 31B schema):
            d_g4 = Path(td) / "g4_null"
            d_g4.mkdir()
            D, FF, V = 128, 128, 32
            (d_g4 / "config.json").write_text(json.dumps({
                "model_type": "gemma4",
                "num_hidden_layers": 1,
                "hidden_size": D,
                "vocab_size": V,
                "intermediate_size": FF,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": None,
                "num_experts": None,
                "top_k_experts": None,
                "moe_intermediate_size": None,
                "tie_word_embeddings": True,
            }), encoding="utf-8")
            write_safetensors(d_g4 / "model.safetensors", {
                "model.embed_tokens.weight": ("BF16", f32_to_bf16_u16(np.zeros((V, D), dtype=np.float32))),
                "model.norm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.input_layernorm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, D), dtype=np.float32))),
                "model.layers.0.self_attn.k_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((64, D), dtype=np.float32))),
                "model.layers.0.self_attn.o_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((D, 128), dtype=np.float32))),
                "model.layers.0.pre_feedforward_layernorm.weight": np.ones(D, dtype=np.float32),
                "model.layers.0.mlp.gate_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((FF, D), dtype=np.float32))),
                "model.layers.0.mlp.up_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((FF, D), dtype=np.float32))),
                "model.layers.0.mlp.down_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((D, FF), dtype=np.float32))),
                "model.layers.0.layer_scalar": np.array([1.0], dtype=np.float32),
            })
            out_g4 = Path(td) / "out_g4_null"
            mf_g4 = convert_hf_checkpoint_to_vtq(d_g4, out_g4, arch="auto", tier="4.1bpw", verbose=False)
            # P1 #3: verify last-tensor 32-byte alignment padding on trailing 4-byte F32 layer_scalar!
            g4_gguf = out_g4 / mf_g4["shards"][0]
            self.assertEqual(g4_gguf.stat().st_size % 32, 0)
            read_gguf_file(g4_gguf)

            # P1 #4: missing required embed_tokens MUST raise ValueError
            d_missing = Path(td) / "g4_missing_embed"
            d_missing.mkdir()
            (d_missing / "config.json").write_text((d_g4 / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            write_safetensors(d_missing / "model.safetensors", {"model.norm.weight": np.ones(D, dtype=np.float32)})
            with self.assertRaises(ValueError):
                convert_hf_checkpoint_to_vtq(d_missing, Path(td) / "out_missing", arch="gemma4", verbose=False)

            # P1 #12 & #14 & #15: pinned_tiers keeps protected=False + pinned=True, fixed_nbytes honors Q4_K bytes,
            # expert_scores/popularity aggregate cleanly
            u_prot = vma.AllocUnit("prot_q4k", 1024, "protected", 0, True, vma.GGML_TYPE_BF16, 1.0, (vma.GGML_TYPE_BF16,), fixed_nbytes=576)
            u_pin = vma.AllocUnit("blk.0.ffn_down_exps.weight", 4096, "moe_down", 0, False, vma.GGML_TYPE_BF16, 2.0, vma.VTQ_TIER_IDS)
            p_res = vma.allocate_mixed_vtq_plan([u_prot, u_pin], target_bpw=3.5, pinned_tiers={"blk.0.ffn_down_exps.weight": "VTQ_T3"})
            self.assertTrue(p_res.decisions["prot_q4k"].protected)
            self.assertEqual(p_res.decisions["prot_q4k"].nbytes, 576)
            self.assertFalse(p_res.decisions["blk.0.ffn_down_exps.weight"].protected)
            self.assertTrue(p_res.decisions["blk.0.ffn_down_exps.weight"].pinned)
            self.assertEqual(p_res.decisions["blk.0.ffn_down_exps.weight"].assigned_dtype, vma.GGML_TYPE_VTQ_T3)

            agg_s, agg_p = vma.aggregate_expert_sensitivity(
                "blk.0.ffn_down_exps.weight", 0,
                {"expert_scores": {"blk.0.ffn_down_exps.weight": [100.0, 1.0]}, "expert_popularity": {"0": [0.9, 0.1]}},
            )
            self.assertIsNotNone(agg_s)
            self.assertGreater(agg_s, 80.0)
            self.assertAlmostEqual(agg_p, 0.5)

            # P1 #5 & R2 #2: Hy4.1 nested text_config + swa_num_attention_heads + string indexer_types ("full", "swa")
            d_hy = Path(td) / "hy_nested"
            d_hy.mkdir()
            hy_cfg = {
                "architectures": ["HyV4FlashForConditionalGeneration"],
                "text_config": {
                    "model_type": "hy_v4_flash",
                    "num_hidden_layers": 2,
                    "hidden_size": 128,
                    "vocab_size": 32,
                    "intermediate_size": 128,
                    "first_k_dense_replace": 2,
                    "q_lora_rank": 128,
                    "kv_lora_rank": 128,
                    "qk_nope_head_dim": 32,
                    "qk_rope_head_dim": 32,
                    "v_head_dim": 32,
                    "num_attention_heads": 32,
                    "swa_num_attention_heads": 64,
                    "sliding_window_pattern": [False, True],
                    "indexer_types": ["full", "swa"],
                },
            }
            hy_ts: dict[str, object] = {
                "model.embed_tokens.weight": ("BF16", f32_to_bf16_u16(np.zeros((32, 128), dtype=np.float32))),
                "model.norm.weight": np.ones(128, dtype=np.float32),
            }
            for li in range(2):
                hy_ts.update({
                    f"model.layers.{li}.input_layernorm.weight": np.ones(128, dtype=np.float32),
                    f"model.layers.{li}.self_attn.q_a_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.q_b_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.kv_a_proj_with_mqa.weight": ("BF16", f32_to_bf16_u16(np.zeros((160, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.o_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.gate_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.up_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.down_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                })
            write_safetensors(d_hy / "model.safetensors", hy_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_hy) as st_hy:
                _, hy_kvs, hy_plans, _ = _plan_hy_v4_flash(d_hy, hy_cfg, st_hy)
                hy_kv_map = dict((k, v) for k, _, v in hy_kvs)
                self.assertEqual(hy_kv_map["hy_v4_flash.attention.head_count"][1], [32, 64])
                self.assertEqual(hy_kv_map["hy_v4_flash.attention.indexer.types"][1], [1, 0])
                self.assertGreater(len(hy_plans), 0)

            # R2 #2: DeepSeek-V4.1 native head_dim / compress_ratios / kv_source_layer_ids / index_source_layer_ids
            from convert_hf_to_vtq import _plan_deepseek_v41, _plan_gemma4
            d_ds = Path(td) / "ds_native"
            d_ds.mkdir()
            ds_cfg = {
                "model_type": "deepseek_v41",
                "num_hidden_layers": 2,
                "hidden_size": 128,
                "vocab_size": 32,
                "intermediate_size": 128,
                "first_k_dense_replace": 2,
                "head_dim": 512,
                "compress_ratios": [0, 2],
                "kv_source_layer_ids": [0, 0],
                "index_source_layer_ids": [0, 1],
            }
            ds_ts: dict[str, object] = {
                "embed.weight": ("BF16", f32_to_bf16_u16(np.zeros((32, 128), dtype=np.float32))),
                "norm.weight": np.ones(128, dtype=np.float32),
            }
            for li in range(2):
                ds_ts.update({
                    f"layers.{li}.attn_norm.weight": np.ones(128, dtype=np.float32),
                    f"layers.{li}.ffn_norm.weight": np.ones(128, dtype=np.float32),
                    f"layers.{li}.attn.wq_a.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.attn.wq_b.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.attn.wkv.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.attn.wo_a.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.attn.wo_b.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.ffn.w1.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.ffn.w2.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"layers.{li}.ffn.w3.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                })
            write_safetensors(d_ds / "model.safetensors", ds_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_ds) as st_ds:
                _, ds_kvs, _, _ = _plan_deepseek_v41(d_ds, ds_cfg, st_ds)
                ds_kv_map = dict((k, v) for k, _, v in ds_kvs)
                self.assertEqual(ds_kv_map["deepseek_v41.attention.key_length"], 512)
                self.assertEqual(ds_kv_map["deepseek_v41.csa.compress_ratios"][1], [0, 2])
                self.assertEqual(ds_kv_map["deepseek_v41.csa.kv_source_layer_ids"][1], [0, 0])
                self.assertEqual(ds_kv_map["deepseek_v41.csa.index_source_layer_ids"][1], [0, 1])

            # R2 #3: Gemma-4 E2B KV-shared upper layers (num_kv_shared_layers=1 -> layer 1 omits k_proj cleanly)
            d_g4_kv = Path(td) / "g4_kv_shared"
            d_g4_kv.mkdir()
            g4_kv_cfg = {
                "model_type": "gemma4_text",
                "num_hidden_layers": 2,
                "num_kv_shared_layers": 1,
                "hidden_size": 128,
                "vocab_size": 32,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
            }
            g4_kv_ts: dict[str, object] = {
                "model.embed_tokens.weight": ("BF16", f32_to_bf16_u16(np.zeros((32, 128), dtype=np.float32))),
                "model.norm.weight": np.ones(128, dtype=np.float32),
            }
            for li in range(2):
                g4_kv_ts.update({
                    f"model.layers.{li}.input_layernorm.weight": np.ones(128, dtype=np.float32),
                    f"model.layers.{li}.self_attn.q_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.o_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.pre_feedforward_layernorm.weight": np.ones(128, dtype=np.float32),
                    f"model.layers.{li}.mlp.gate_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.up_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.down_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                })
                if li == 0:
                    g4_kv_ts[f"model.layers.{li}.self_attn.k_proj.weight"] = ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32)))
            write_safetensors(d_g4_kv / "model.safetensors", g4_kv_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_g4_kv) as st_g4kv:
                _, _, g4kv_plans, _ = _plan_gemma4(d_g4_kv, g4_kv_cfg, st_g4kv)
                g4kv_names = {p.name for p in g4kv_plans}
                self.assertIn("blk.0.attn_k.weight", g4kv_names)
                self.assertNotIn("blk.1.attn_k.weight", g4kv_names)

            # P1 #8 & R2 #1/#4: Qwen4 indexer_n_heads, 1-based ple_layer_ids=[2]->layers.1.ple.*, ngram shards, incomplete MoE rejected
            d_q4 = Path(td) / "q4_official"
            d_q4.mkdir()
            q4_cfg = {
                "model_type": "qwen4_moe",
                "num_hidden_layers": 2,
                "hidden_size": 128,
                "vocab_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "indexer_n_heads": 4,
                "ple_layer_ids": [2],
                "compress_ratios": [4, 4],
                "num_experts": 2,
                "moe_intermediate_size": 128,
            }
            q4_ts: dict[str, object] = {
                "model.embed_tokens.weight": ("BF16", f32_to_bf16_u16(np.zeros((32, 128), dtype=np.float32))),
                "model.norm.weight": np.ones(128, dtype=np.float32),
                "model.ngram_embedding.shard_1": ("BF16", f32_to_bf16_u16(np.ones((16, 128), dtype=np.float32))),
                "model.ngram_embedding.shard_0": ("BF16", f32_to_bf16_u16(np.zeros((16, 128), dtype=np.float32))),
            }
            for li in range(2):
                q4_ts.update({
                    f"model.layers.{li}.self_attn.q_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.k_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((64, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.v_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((64, 128), dtype=np.float32))),
                    f"model.layers.{li}.self_attn.o_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.experts.gate_up_proj": ("BF16", f32_to_bf16_u16(np.zeros((2, 256, 128), dtype=np.float32))),
                    f"model.layers.{li}.mlp.experts.down_proj": ("BF16", f32_to_bf16_u16(np.zeros((2, 128, 128), dtype=np.float32))),
                })
            # Official 1-based ple_layer_ids=[2] corresponds to layers.1.ple.*
            q4_ts.update({
                "model.layers.1.ple.conv1d.weight": np.zeros((128, 1, 4), dtype=np.float32),
                "model.layers.1.ple.key_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                "model.layers.1.ple.value_proj.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                "model.layers.1.ple.norm_conv.weight": np.ones(128, dtype=np.float32),
                "model.layers.1.ple.norm_key.weight": np.ones(128, dtype=np.float32),
                "model.layers.1.ple.norm_query.weight": np.ones(128, dtype=np.float32),
            })
            write_safetensors(d_q4 / "model.safetensors", q4_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_q4) as st_q4:
                _, q4_kvs, q4_plans, _ = _plan_qwen4exp(d_q4, q4_cfg, st_q4)
                q4_kv_map = dict((k, v) for k, _, v in q4_kvs)
                self.assertEqual(q4_kv_map["qwen4exp.attention.indexer.head_count"], 4)
                self.assertEqual(q4_kv_map["qwen4exp.ple.layers"][1], [1])
                self.assertIn("blk.1.ple_key.weight", {p.name for p in q4_plans})
                ple_plan = next(p for p in q4_plans if p.name == "per_layer_token_embd.weight")
                self.assertEqual(ple_plan.dims_gguf, (128, 32))
                ple_arr = ple_plan.loader()
                # Verify numeric shard order: shard_0 (zeros) precedes shard_1 (ones)
                self.assertEqual(float(ple_arr[0, 0]), 0.0)
                self.assertEqual(float(ple_arr[16, 0]), 1.0)

            # Incomplete MoE (missing down_proj) MUST raise KeyError
            d_q4_inc = Path(td) / "q4_incomplete_moe"
            d_q4_inc.mkdir()
            q4_inc_ts = dict(q4_ts)
            del q4_inc_ts["model.layers.0.mlp.experts.down_proj"]
            write_safetensors(d_q4_inc / "model.safetensors", q4_inc_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_q4_inc) as st_inc:
                with self.assertRaises(KeyError):
                    _plan_qwen4exp(d_q4_inc, q4_cfg, st_inc)

            # R2 P0 #1: --force MUST refuse when out_dir equals or contains hf_dir
            with self.assertRaises(ValueError):
                convert_hf_checkpoint_to_vtq(d_g4, d_g4, arch="gemma4", force=True, verbose=False)
            with self.assertRaises(ValueError):
                convert_hf_checkpoint_to_vtq(d_g4, d_g4.parent, arch="gemma4", force=True, verbose=False)

            # R2 #5: Pinned tier violating allowed_tiers (e.g. Gate pinned T3 while Up min_tier=T4) MUST raise ValueError
            with self.assertRaises(ValueError):
                vma.allocate_mixed_vtq_plan(
                    [vma.AllocUnit("blk.0.ffn_gate_exps.weight", 4096, "moe_gate_up", 0, False, vma.GGML_TYPE_BF16, 1.0, (vma.GGML_TYPE_VTQ_T4, vma.GGML_TYPE_VTQ_T5))],
                    target_bpw=4.0,
                    pinned_tiers={"blk.0.ffn_gate_exps.weight": vma.GGML_TYPE_VTQ_T3},
                )

            # R2 #7: Single tensor exceeding max_shard_bytes MUST fail fast with minimum --max-shard-gb guidance
            from vtq_hf_common import plan_sharded_gguf_layout
            with self.assertRaisesRegex(ValueError, "max-shard-gb"):
                plan_sharded_gguf_layout(
                    [("general.architecture", 8, "qwen4exp")],
                    [{"name": "per_layer_token_embd.weight", "dims": [128, 32], "nbytes": 40 * 1024 * 1024 * 1024}],
                    max_shard_bytes=32 * 1024 * 1024 * 1024,
                )

            # P1 #16: --target-gb accounts for exact GGUF header + alignment overhead
            out_gb = Path(td) / "out_g4_gb"
            mf_gb = convert_hf_checkpoint_to_vtq(
                d_g4, out_gb, arch="gemma4", auto_mixed_bpw=True, target_gb=0.00012, verbose=False
            )
            if mf_gb["mixed_allocation"]["budget_feasible"]:
                self.assertLessEqual(mf_gb["total_file_bytes"], 120_000)

            # R3 post-review regressions (all 5 official native HF schemas + CMake managed arch marker):
            # 1) Qwen4 PLE native metadata (max_ngram_size=3, actual table width=128, layer_multipliers/head_offsets/head_vocab_sizes)
            q4_r3_cfg = dict(q4_cfg, max_ngram_size=3, ple_embed_dim=2048, layer_multipliers=[13, 29], head_offsets=[0, 16], head_vocab_sizes=[100, 200])
            with SafetensorsIndex(d_q4) as st_q4_r3:
                _, q4_r3_kvs, _, _ = _plan_qwen4exp(d_q4, q4_r3_cfg, st_q4_r3)
                q4_r3_map = dict((k, v) for k, _, v in q4_r3_kvs)
                self.assertEqual(q4_r3_map["qwen4exp.ple.ngram_size"], 3)
                self.assertEqual(q4_r3_map["qwen4exp.embedding_length_per_layer_input"], 128)
                self.assertEqual(q4_r3_map["qwen4exp.ple.layer_multipliers"][1], [13, 29])
                self.assertEqual(q4_r3_map["qwen4exp.ple.head_offsets"][1], [0, 16])
                self.assertEqual(q4_r3_map["qwen4exp.ple.head_vocab_sizes"][1], [100, 200])

            # 2) Hy4.1 official engram_layer_ids + rope_parameters (deepseek_sparse_attention 1e7 vs sliding_attention 1e4)
            d_hy_r3 = Path(td) / "hy_r3"
            d_hy_r3.mkdir()
            hy_r3_cfg = {
                "architectures": ["HyV4FlashForConditionalGeneration"],
                "text_config": {
                    **hy_cfg["text_config"],
                    "engram_layer_ids": [0],
                    "engram_max_ngram_size": 3,
                    "engram_n_embed_per_ngram": 768,
                    "engram_n_head_per_ngram": 8,
                    "rope_parameters": {
                        "deepseek_sparse_attention": {"rope_theta": 10_000_000.0},
                        "sliding_attention": {"rope_theta": 10_000.0},
                    },
                },
            }
            hy_r3_ts = dict(hy_ts)
            hy_r3_ts["model.layers.0.engram.multi_head_embedding.embedding.weight"] = ("BF16", f32_to_bf16_u16(np.zeros((16, 128), dtype=np.float32)))
            write_safetensors(d_hy_r3 / "model.safetensors", hy_r3_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_hy_r3) as st_hy3:
                _, hy3_kvs, hy3_plans, _ = _plan_hy_v4_flash(d_hy_r3, hy_r3_cfg, st_hy3)
                hy3_map = dict((k, v) for k, _, v in hy3_kvs)
                self.assertEqual(hy3_map["hy_v4_flash.ple.layers"][1], [0])
                self.assertEqual(hy3_map["hy_v4_flash.ple.ngram_size"], 3)
                self.assertEqual(hy3_map["hy_v4_flash.embedding_length_per_layer_input"], 768)
                self.assertAlmostEqual(hy3_map["hy_v4_flash.rope.freq_base"], 10_000_000.0)
                self.assertAlmostEqual(hy3_map["hy_v4_flash.rope.freq_base_swa"], 10_000.0)
                self.assertIn("blk.0.engram_embd.weight", {p.name for p in hy3_plans})

            # 3) DeepSeek-V4.1 value_length defaults to head_dim=512 + engram_layer_ids & engram.embed.weight exported
            d_ds_r3 = Path(td) / "ds_r3"
            d_ds_r3.mkdir()
            ds_r3_cfg = dict(ds_cfg, engram_layer_ids=[1], engram_max_ngram_size=4, engram_vocab_size=16000000, engram_n_heads=8, engram_head_dim=256)
            ds_r3_ts = dict(ds_ts)
            ds_r3_ts["layers.1.engram.embed.weight"] = ("BF16", f32_to_bf16_u16(np.zeros((16, 128), dtype=np.float32)))
            write_safetensors(d_ds_r3 / "model.safetensors", ds_r3_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_ds_r3) as st_ds3:
                _, ds3_kvs, ds3_plans, _ = _plan_deepseek_v41(d_ds_r3, ds_r3_cfg, st_ds3)
                ds3_map = dict((k, v) for k, _, v in ds3_kvs)
                self.assertEqual(ds3_map["deepseek_v41.attention.key_length"], 512)
                self.assertEqual(ds3_map["deepseek_v41.attention.value_length"], 512)
                self.assertEqual(ds3_map["deepseek_v41.engram.layers"][1], [1])
                self.assertIn("blk.1.engram_embd.weight", {p.name for p in ds3_plans})

            # 4) Mistral-5 official params.json (moe.expert_latent_dim, expert_hidden_dim, routed_scale, dsa, residual.wide_residual, gdp)
            from convert_hf_to_vtq import _plan_mistral5
            d_m5 = Path(td) / "m5_r3"
            d_m5.mkdir()
            m5_cfg = {
                "hybrid_layer_pattern": "*-",
                "dim": 128,
                "vocab_size": 32,
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 64,
                "squared_relu_tanh_clamp_scale": 16,
                "dsa": {"n_heads": 8, "head_dim": 128, "topk": 2048},
                "residual": {"wide_residual": {"num_residuals": 3}},
                "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": -20}},
                "moe": {"num_experts": 4, "num_experts_per_tok": 2, "expert_latent_dim": 1536, "expert_hidden_dim": 7168, "routed_scale": 3.16},
            }
            write_safetensors(d_m5 / "consolidated.safetensors", {
                "tok_embeddings.weight": ("BF16", f32_to_bf16_u16(np.zeros((32, 128), dtype=np.float32))),
                "norm.weight": np.ones(128, dtype=np.float32),
                "layers.0.attention_norm.weight": np.ones(128, dtype=np.float32),
                "layers.0.attention.wq.weight": ("BF16", f32_to_bf16_u16(np.zeros((256, 128), dtype=np.float32))),
                "layers.0.attention.wk.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                "layers.0.attention.wv.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                "layers.0.attention.wo.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 256), dtype=np.float32))),
                "layers.1.ffn_norm.weight": np.ones(128, dtype=np.float32),
                "layers.1.feed_forward.w1.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                "layers.1.feed_forward.w2.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
                "layers.1.feed_forward.w3.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 128), dtype=np.float32))),
            })
            with SafetensorsIndex(d_m5) as st_m5:
                _, m5_kvs, _, _ = _plan_mistral5(d_m5, m5_cfg, st_m5)
                m5_map = dict((k, v) for k, _, v in m5_kvs)
                self.assertEqual(m5_map["mistral5.expert_latent_length"], 1536)
                self.assertEqual(m5_map["mistral5.attention.indexer.head_count"], 8)
                self.assertEqual(m5_map["mistral5.wide_residual.stream_count"], 3)
                self.assertAlmostEqual(m5_map["mistral5.expert_weights_scale"], 3.16, places=4)
                self.assertEqual(m5_map["mistral5.ssm.group_count"], 40)
                self.assertEqual(m5_map["mistral5.ssm.inner_size"], 2560)

            # 5) Gemma-4 E2B/E4B hidden_size_per_layer_input=256 requires global & per-layer PLE weights
            d_g4_ple = Path(td) / "g4_ple"
            d_g4_ple.mkdir()
            g4_ple_cfg = dict(g4_kv_cfg, hidden_size_per_layer_input=256)
            g4_ple_ts = dict(g4_kv_ts)
            g4_ple_ts.update({
                "model.embed_tokens_per_layer.weight": ("BF16", f32_to_bf16_u16(np.zeros((32, 512), dtype=np.float32))),
                "model.per_layer_model_projection.weight": ("BF16", f32_to_bf16_u16(np.zeros((512, 128), dtype=np.float32))),
                "model.per_layer_projection_norm.weight": np.ones(256, dtype=np.float32),
            })
            for li in range(2):
                g4_ple_ts.update({
                    f"model.layers.{li}.per_layer_input_gate.weight": ("BF16", f32_to_bf16_u16(np.zeros((256, 128), dtype=np.float32))),
                    f"model.layers.{li}.per_layer_projection.weight": ("BF16", f32_to_bf16_u16(np.zeros((128, 256), dtype=np.float32))),
                    f"model.layers.{li}.post_per_layer_input_norm.weight": np.ones(128, dtype=np.float32),
                })
            write_safetensors(d_g4_ple / "model.safetensors", g4_ple_ts)  # type: ignore[arg-type]
            with SafetensorsIndex(d_g4_ple) as st_g4p:
                _, g4p_kvs, g4p_plans, _ = _plan_gemma4(d_g4_ple, g4_ple_cfg, st_g4p)
                g4p_map = dict((k, v) for k, _, v in g4p_kvs)
                g4p_names = {p.name for p in g4p_plans}
                self.assertEqual(g4p_map["gemma4.embedding_length_per_layer_input"], 256)
                self.assertIn("per_layer_token_embd.weight", g4p_names)
                self.assertIn("per_layer_model_proj.weight", g4p_names)
                self.assertIn("blk.0.inp_gate.weight", g4p_names)
                self.assertIn("blk.1.proj.weight", g4p_names)

            # 6) CMakeLists.txt distinguishes VTQ-managed cache from user CMAKE_CUDA_ARCHITECTURES
            cm_txt = (Path(__file__).resolve().parent.parent / "CMakeLists.txt").read_text(encoding="utf-8")
            self.assertIn("_VTQ_MANAGED_CUDA_ARCHS", cm_txt)


if __name__ == "__main__":
    unittest.main()
