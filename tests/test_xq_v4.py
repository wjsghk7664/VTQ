# xq/tests/test_xq_v4.py
"""Unit tests for XQ v4.0 codecs (BXQ-MXFP4, XQ-KV v2) and XQ-Forge v4.0 modules."""

import math
import unittest

import numpy as np

from xq.codecs import (
    RunningHeadMean128,
    decode_bxq_mxfp4_block,
    decode_xq_kv_val128_centered,
    decode_xq_kv_val128_centered_rot,
    dot_xq_kv_key128_k4_rot_centered,
    dot_xq_kv_key128_tq_qjl_centered,
    encode_bxq_mxfp4_block,
    encode_xq_kv_key128_k4_rot_centered,
    encode_xq_kv_key128_tq_qjl_centered,
    encode_xq_kv_val128_centered,
    pack_bxq_mxfp4_sp,
    quant_bxq_mxfp4_twoterm,
    rot128_inv,
    unpack_bxq_mxfp4_row_sp,
)
from xq.forge import (
    LayerCandidate,
    TrustRegionConfig,
    allocate_fused_group_budget,
    apply_swiglu_equivariant_scale,
    bcd_refine_blocks,
    build_144_engine_fused_groups,
    compute_natural_newton_target,
    compute_swiglu_equivariant_scale,
    compute_zigzag_channel_permutation,
    gauss_newton_diag_curvature,
    trust_region_gate_blocks,
)


class TestXqV4(unittest.TestCase):
    def test_bxq_mxfp4_codec_twoterm_and_sp(self) -> None:
        rng = np.random.default_rng(4001)
        w = rng.standard_normal(32).astype(np.float32)
        curv = (10.0 ** rng.uniform(-1.0, 1.0, size=32)).astype(np.float32)
        blk = encode_bxq_mxfp4_block(w, curv32=curv)
        self.assertEqual(len(blk), 17)
        rec = decode_bxq_mxfp4_block(blk)
        sq1 = 10.0 * math.log10(float(np.sum(w ** 2)) / (float(np.sum((w - rec) ** 2)) + 1e-30))
        self.assertGreater(sq1, 15.0)

        t1, t2 = quant_bxq_mxfp4_twoterm(w)
        rec2 = decode_bxq_mxfp4_block(t1) + decode_bxq_mxfp4_block(t2)
        sq2 = 10.0 * math.log10(float(np.sum(w ** 2)) / (float(np.sum((w - rec2) ** 2)) + 1e-30))
        self.assertGreater(sq2, 32.0)
        self.assertEqual(quant_bxq_mxfp4_twoterm(w.reshape(32, 1)), (t1, t2))

        # Canonical GGML_TYPE_MXFP4 (id=39) split-half nibble placement (lo=elem[i], hi=elem[i+16]):
        asym = np.zeros(32, dtype=np.float32)
        asym[0] = 0.5
        asym[16] = 6.0
        ab = encode_bxq_mxfp4_block(asym)
        self.assertEqual(ab[0], 127)
        self.assertEqual(ab[1], 0x71)
        adec = decode_bxq_mxfp4_block(ab)
        self.assertEqual(float(adec[0]), 0.5)
        self.assertEqual(float(adec[16]), 6.0)
        self.assertEqual(float(adec[1]), 0.0)

        # IEEE-754 FMA-free tie-break regression vector ([0.205, 3.52, 0, ...] -> exp=127):
        fma_vec = np.zeros(32, dtype=np.float32)
        fma_vec[0] = np.float32(0.205)
        fma_vec[1] = np.float32(3.52)
        self.assertEqual(encode_bxq_mxfp4_block(fma_vec)[0], 127)

        # Fail-closed zeros / NaN / Inf:
        for bad in (np.zeros(32, dtype=np.float32), np.array([np.nan] + [1.0] * 31, dtype=np.float32)):
            b = encode_bxq_mxfp4_block(bad)
            self.assertEqual(b, bytes(17))
            self.assertTrue(np.all(decode_bxq_mxfp4_block(b) == 0.0))

        # SP swizzle round-trip with tail rows (M=10 = 1 full 8-row tile + 2 tail rows):
        raw = rng.integers(0, 256, size=10 * 4 * 17, dtype=np.uint8).tobytes()
        sw = pack_bxq_mxfp4_sp(raw, 10, 4)
        for r in range(10):
            self.assertEqual(unpack_bxq_mxfp4_row_sp(sw, 10, 4, r), raw[r * 68 : (r + 1) * 68])

    def test_xq_kv_v2_mean_centered_accuracy_and_unbiased(self) -> None:
        rng = np.random.default_rng(4002)
        # Simulate real LLM Layer-0 keys where mean/rms ~ 0.99 (huge DC offset per head!):
        mu_true = (rng.standard_normal(128) * 5.0).astype(np.float32)
        K_seq = (mu_true[None, :] + rng.standard_normal((64, 128)) * 0.4).astype(np.float32)
        V_seq = (mu_true[None, :] * 0.5 + rng.standard_normal((64, 128)) * 0.3).astype(np.float32)
        q = rng.standard_normal(128).astype(np.float32)

        tracker_k = RunningHeadMean128()
        tracker_v = RunningHeadMean128()
        for t in range(64):
            tracker_k.update(K_seq[t])
            tracker_v.update(V_seq[t])
        mu_k = tracker_k.get_mean()
        mu_v = tracker_v.get_mean()

        exact_dots = K_seq @ q
        k4_uncent = np.array([
            dot_xq_kv_key128_k4_rot_centered(q, None, *encode_xq_kv_key128_k4_rot_centered(K_seq[t], None))
            for t in range(64)
        ])
        k4_cent = np.array([
            dot_xq_kv_key128_k4_rot_centered(q, mu_k, *encode_xq_kv_key128_k4_rot_centered(K_seq[t], mu_k))
            for t in range(64)
        ])
        tq3_uncent = np.array([
            dot_xq_kv_key128_tq_qjl_centered(q, None, 3, *encode_xq_kv_key128_tq_qjl_centered(K_seq[t], None, 3))
            for t in range(64)
        ])
        tq3_cent = np.array([
            dot_xq_kv_key128_tq_qjl_centered(q, mu_k, 3, *encode_xq_kv_key128_tq_qjl_centered(K_seq[t], mu_k, 3))
            for t in range(64)
        ])

        err_k4_u = float(np.mean((exact_dots - k4_uncent) ** 2))
        err_k4_c = float(np.mean((exact_dots - k4_cent) ** 2))
        err_tq3_u = float(np.mean((exact_dots - tq3_uncent) ** 2))
        err_tq3_c = float(np.mean((exact_dots - tq3_cent) ** 2))
        self.assertLess(err_k4_c, err_k4_u * 0.05)   # >13 dB MSE drop!
        self.assertLess(err_tq3_c, err_tq3_u * 0.05)

        # Verify FlashAttention single-final-inverse identity for V3-Centered:
        weights = np.exp(exact_dots - np.max(exact_dots))
        weights /= np.sum(weights)
        v_acc_rot = np.zeros(128, dtype=np.float32)
        v_acc_dir = np.zeros(128, dtype=np.float32)
        for t in range(64):
            vc, vu = encode_xq_kv_val128_centered(V_seq[t], mu_v, v_bits=3)
            v_acc_rot += float(weights[t]) * decode_xq_kv_val128_centered_rot(vc, vu, v_bits=3)
            v_acc_dir += float(weights[t]) * decode_xq_kv_val128_centered(vc, vu, mu_v, v_bits=3)
        v_fused = rot128_inv(v_acc_rot) + mu_v
        self.assertLess(float(np.max(np.abs(v_fused - v_acc_dir))), 1e-4)

        # Fail-closed zero / NaN inputs:
        zc, zqjl = encode_xq_kv_key128_tq_qjl_centered(np.array([np.nan] + [0.0] * 127, dtype=np.float32), mu_k, 2)
        self.assertEqual(zc, bytes(32))
        self.assertTrue(np.all(zqjl == 0))

    def test_swiglu_equivariant_transform_and_zigzag(self) -> None:
        rng = np.random.default_rng(4003)
        X = rng.standard_normal((16, 32)).astype(np.float32)
        Wg = rng.standard_normal((64, 32)).astype(np.float32)
        Wu = rng.standard_normal((64, 32)).astype(np.float32)
        Wd = rng.standard_normal((32, 64)).astype(np.float32)

        rms = np.ones(64, dtype=np.float32)
        rms[3] = 25.0
        rms[19] = 40.0
        s = compute_swiglu_equivariant_scale(rms, alpha=0.5, threshold=4.0, max_scale=6.0)
        self.assertGreater(float(s[3]), 1.0)
        self.assertGreater(float(s[19]), 1.0)
        self.assertEqual(float(s[0]), 1.0)

        Wu_s, Wd_s = apply_swiglu_equivariant_scale(Wu, Wd, s)
        silu = lambda z: z / (1.0 + np.exp(-z))
        y_ref = (silu(X @ Wg.T) * (X @ Wu.T)) @ Wd.T
        y_eq = (silu(X @ Wg.T) * (X @ Wu_s.T)) @ Wd_s.T
        self.assertLess(float(np.max(np.abs(y_ref - y_eq))), 1e-4)

        perm = compute_zigzag_channel_permutation(rms, n_blocks=4)
        self.assertEqual(sorted(perm.tolist()), list(range(64)))

    def test_bcd_monotonic_improvement(self) -> None:
        rng = np.random.default_rng(4004)
        M, K = 16, 64
        A = rng.standard_normal((128, K))
        H = (2.0 / 128.0) * (A.T @ A) + 0.05 * np.eye(K)
        W = rng.standard_normal((M, K)).astype(np.float32)
        # Coarse 2-bit uniform grid quantizer (simulates discrete codebook)
        Q_init = np.round(W * 2.0) / 2.0
        def q_fn(W_tgt, H_bb, blk_idx):
            return (np.round(W_tgt * 2.0) / 2.0).astype(np.float32)
        Q_ref, l0, l1 = bcd_refine_blocks(W, Q_init, H, q_fn, block_size=16, n_sweeps=2, damp_rel=0.0, monotonic=True)
        self.assertLessEqual(l1, l0)
        self.assertLess(l1, l0 * 0.99)

        # Atomic 16-row tile acceptance (`block_rows=16`, required for TXQ 16x16 circular-trellis tiles):
        W_t = np.zeros((16, 16), dtype=np.float32)
        Q0_t = np.ones((16, 16), dtype=np.float32)
        # Candidate improves rows 0..8 (error 1 -> 0) but worsens rows 9..15 (error 1 -> 4), increasing total tile loss!
        cand_bad = np.zeros((16, 16), dtype=np.float32)
        cand_bad[9:, :] = 2.0
        Q_atom, lt0, lt1 = bcd_refine_blocks(
            W_t, Q0_t, np.eye(16), lambda _w, _h, _b: cand_bad,
            block_size=16, n_sweeps=1, damp_rel=0.0, monotonic=True, block_rows=16,
        )
        # Must reject the ENTIRE 16-row tile atomically (zero partial-row corruption!):
        self.assertTrue(np.array_equal(Q_atom, Q0_t))
        self.assertAlmostEqual(lt1, lt0, places=6)

    def test_pv_xq_trust_region_rejects_overstep(self) -> None:
        rng = np.random.default_rng(4005)
        M, K = 16, 128
        W = rng.standard_normal((M, K)).astype(np.float32)
        g_W = rng.standard_normal((M, K)).astype(np.float32)
        H = gauss_newton_diag_curvature(np.ones(M) * 2.0, np.ones(K) * 3.0)
        W_tgt = compute_natural_newton_target(W, g_W, H, TrustRegionConfig(eta=0.25))
        dW_good = W_tgt - W
        # Good damped Newton step should be accepted across blocks:
        acc_good, _, pred_good = trust_region_gate_blocks(g_W, H, dW_good, 1, 128, gamma=1.5)
        self.assertTrue(np.all(acc_good))
        self.assertLess(pred_good, 0.0)
        # Huge overstep along -g_W (1st-order <g, dW> < 0, but 2nd-order quadratic blows up!) must be REJECTED!
        dW_huge = -5.0 * g_W
        acc_bad, _, _ = trust_region_gate_blocks(g_W, H, dW_huge, 1, 128, gamma=1.5)
        self.assertFalse(np.any(acc_bad))
        # Also verify TXQ 16x16 tile granularity:
        acc_txq, _, _ = trust_region_gate_blocks(g_W, H, dW_good, 16, 16, gamma=1.5)
        self.assertEqual(acc_txq.shape, (1, 8))
        self.assertTrue(np.all(acc_txq))
        # Global trust-region budget cap (`max_accept_frac` & `max_total_pred_drop`) prevents overshoot:
        acc_frac, _, _ = trust_region_gate_blocks(g_W, H, dW_good, 1, 128, gamma=1.5, max_accept_frac=0.25)
        self.assertEqual(int(np.sum(acc_frac)), 4)
        budget = 0.25 * abs(pred_good)
        acc_bud, _, pred_bud = trust_region_gate_blocks(g_W, H, dW_good, 1, 128, gamma=1.5, max_total_pred_drop=budget)
        self.assertLessEqual(abs(pred_bud), budget + 1e-12)
        self.assertGreater(int(np.sum(acc_bud)), 0)
        self.assertLess(int(np.sum(acc_bud)), 16)

    def test_144_engine_fused_groups_allocator(self) -> None:
        groups = build_144_engine_fused_groups(36)
        self.assertEqual(len(groups), 144)
        cands = {}
        for _, members in groups:
            for m in members:
                cands[m] = [
                    LayerCandidate("T2.0", 2.125, 100, 10.0),
                    LayerCandidate("T3.0", 3.125, 150, 2.0),
                ]
        sel, used, _ = allocate_fused_group_budget(cands, groups, max_total_bytes=252 * 100 + 20 * 50)
        self.assertEqual(len(sel), 252)
        self.assertLessEqual(used, 252 * 100 + 20 * 50)
        # QKV tied together, Gate+Up tied together, Wo and Down independent!
        for l in range(36):
            p = f"blk.{l}."
            self.assertEqual(sel[p + "attn_q"].tier_name, sel[p + "attn_k"].tier_name)
            self.assertEqual(sel[p + "attn_q"].tier_name, sel[p + "attn_v"].tier_name)
            self.assertEqual(sel[p + "ffn_gate"].tier_name, sel[p + "ffn_up"].tier_name)

    def test_recommend_40gpu_silicon_atlas_and_laws(self) -> None:
        from xq.recommend import MODEL_PRESETS, SILICON_ATLAS_40GPU, recommend_recipe, resolve_gpu
        from xq.forge import DENSE_RECIPES

        self.assertEqual(len(SILICON_ATLAS_40GPU), 40)
        # Every one of the 40 real-silicon GPUs resolves cleanly and produces a valid recommendation
        # with matching output/run artifact paths across ALL 40 GPUs x 9 presets (360 combinations!):
        import re as _re
        for g in SILICON_ATLAS_40GPU:
            self.assertEqual(resolve_gpu(g.name), g)
            for mp in MODEL_PRESETS:
                rec = recommend_recipe(g.name, model_preset=mp, ctx=8192)
                self.assertGreater(rec.total_vram_gib, 0.0)
                if rec.model.is_moe:
                    self.assertIn("vx serve", rec.run_cmd)
                else:
                    self.assertIn("--kv-mode", rec.run_cmd)
                m_out = _re.search(r"-o\s+(\S+)", rec.quantize_cmd)
                if m_out:
                    out_tok = m_out.group(1)
                    if out_tok.startswith("./out_"):
                        self.assertIn(out_tok + "/", rec.run_cmd, f"MoE mismatch for {g.name}/{mp}: {rec.quantize_cmd} vs {rec.run_cmd}")
                    else:
                        self.assertIn(out_tok, rec.run_cmd, f"Dense mismatch for {g.name}/{mp}: {rec.quantize_cmd} vs {rec.run_cmd}")
                if rec.quantize_cmd.startswith("python -m xq quantize") and "--recipe " in rec.quantize_cmd:
                    r_tok = rec.quantize_cmd.split("--recipe ")[1].split()[0]
                    self.assertIn(r_tok, DENSE_RECIPES)

        # Disambiguation checks (`3060` vs `3060 ti`, `5070` vs `5070 ti`):
        self.assertEqual(resolve_gpu("3060").name, "NVIDIA GeForce RTX 3060")
        self.assertEqual(resolve_gpu("3060 ti").name, "NVIDIA GeForce RTX 3060 Ti")
        self.assertEqual(resolve_gpu("5070").name, "NVIDIA GeForce RTX 5070")
        self.assertEqual(resolve_gpu("5070 ti").name, "NVIDIA GeForce RTX 5070 Ti")

        # GeForce Blackwell sm_120a law: MXFP8 2.00x hack & NEVER FP6; RTX PRO WS allows 1.00x FP6:
        rec_5090 = recommend_recipe("rtx 5090", model_preset="gemma4-31b", ctx=32768)
        self.assertEqual(rec_5090.recipe_id, "bxq_mxfp8")
        self.assertIn("2.00x", rec_5090.silicon_law_note)
        rec_5090_32b = recommend_recipe("rtx 5090", model_preset="qwen3-32b", ctx=32768)
        self.assertNotEqual(rec_5090_32b.recipe_id, "bxq_fp6")
        rec_pro4500 = recommend_recipe("pro 4500", model_preset="qwen3-32b", ctx=32768)
        self.assertEqual(rec_pro4500.recipe_id, "bxq_fp6")
        self.assertTrue(rec_pro4500.fits_full_vram)

        # Boundary regression (decimal GB -> binary GiB): RTX 3060 (12.01 GiB, usable ~11.31 GiB) must NEVER claim >12.0 GiB fits!
        rec_3060_14b = recommend_recipe("RTX 3060", model_preset="qwen3-14b", ctx=32768)
        self.assertLessEqual(rec_3060_14b.usable_vram_gib, 11.4)
        self.assertLessEqual(rec_3060_14b.total_vram_gib, rec_3060_14b.usable_vram_gib)
        self.assertNotEqual(rec_3060_14b.kv_mode, "f16")

        # MoE recommendation emits matching --tier & directory output (never hardcoded VXQ_T2 or *.gguf dir):
        rec_4090_moe = recommend_recipe("rtx 4090", model_preset="qwen4-35b-a3b", ctx=8192)
        self.assertEqual(rec_4090_moe.recipe_id, "atxq_t4f")
        self.assertIn("--mode moe-stream", rec_4090_moe.quantize_cmd)
        self.assertIn("--tier ATXQ_T4F", rec_4090_moe.quantize_cmd)
        self.assertIn("-o ./out_atxq_t4f", rec_4090_moe.quantize_cmd)
        self.assertIn("./out_atxq_t4f/out_atxq_t4f.gguf", rec_4090_moe.run_cmd)
        # Multi-shard (>32 GiB) MoE uses vtq_manifest.json shards[0] instead of nonexistent single-file path:
        rec_h200_176b = recommend_recipe("h200", model_preset="qwen3.8-176b-moe", ctx=8192)
        self.assertIn("vtq_manifest.json", rec_h200_176b.run_cmd)
        self.assertIn("shards", rec_h200_176b.run_cmd)
        self.assertNotIn("out_atxq_t4f.gguf", rec_h200_176b.run_cmd)

        # Gemma-4-12B D=256/512 routes to --mode moe-stream --arch gemma4 & longctx selects XQ-KV3 cleanly:
        rec_g4 = recommend_recipe("v100", model_preset="gemma4-12b", ctx=32768, workload="longctx")
        self.assertEqual(rec_g4.kv_mode, "xq3")
        self.assertTrue(rec_g4.fits_full_vram)
        self.assertIn("--mode moe-stream --arch gemma4", rec_g4.quantize_cmd)

        # Muse-Glimmer-1.5-30B preset & RTX 5090 BXQ-MXFP8 1-click quantize command:
        rec_mg_5090 = recommend_recipe("rtx 5090", model_preset="muse-glimmer-30b", ctx=32768)
        self.assertEqual(rec_mg_5090.recipe_id, "bxq_mxfp8")
        self.assertIn("--recipe bxq_mxfp8 --data-free", rec_mg_5090.quantize_cmd)
        self.assertTrue(rec_mg_5090.fits_full_vram)
        self.assertEqual(len(MODEL_PRESETS), 10)

    def test_quantize_dense_data_free_gguf_roundtrip(self) -> None:
        import json
        import sys
        import tempfile
        from pathlib import Path
        from xq.codecs import SCALE_BLK128_F16, decode_trellis_matrix
        from xq.forge import quantize_hf_dense_model

        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from vtq_hf_common import read_gguf_file, read_gguf_tensor_bytes, write_safetensors

        rng = np.random.default_rng(4006)
        H, FFN, V, L = 128, 128, 16, 1
        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "tiny_qwen3"
            hf_dir.mkdir()
            cfg = {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": H,
                "intermediate_size": FFN,
                "num_hidden_layers": L,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 128,
                "vocab_size": V,
                "max_position_embeddings": 2048,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": False,
            }
            (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            tensors = {
                "model.embed_tokens.weight": rng.standard_normal((V, H)).astype(np.float32),
                "model.norm.weight": np.ones((H,), dtype=np.float32),
                "lm_head.weight": rng.standard_normal((V, H)).astype(np.float32),
            }
            for l in range(L):
                p = f"model.layers.{l}."
                tensors[p + "input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
                tensors[p + "post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
                tensors[p + "self_attn.q_norm.weight"] = np.ones((128,), dtype=np.float32)
                tensors[p + "self_attn.k_norm.weight"] = np.ones((128,), dtype=np.float32)
                tensors[p + "self_attn.q_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.k_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.v_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.o_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "mlp.gate_proj.weight"] = rng.standard_normal((FFN, H)).astype(np.float32)
                tensors[p + "mlp.up_proj.weight"] = rng.standard_normal((FFN, H)).astype(np.float32)
                tensors[p + "mlp.down_proj.weight"] = rng.standard_normal((H, FFN)).astype(np.float32)
            write_safetensors(hf_dir / "model.safetensors", tensors)

            out_gguf = Path(td) / "tiny_vxq.gguf"
            man = quantize_hf_dense_model(hf_dir, out_gguf, recipe="v4_a2", data_free=True, beam=4, verbose=False)
            self.assertTrue(out_gguf.is_file())
            self.assertGreater(man["file_bytes"], 0)

            parsed = read_gguf_file(out_gguf)
            self.assertEqual(parsed["kvs"]["general.architecture"], "qwen3")
            self.assertEqual(parsed["kvs"]["qwen3.block_count"], L)
            self.assertEqual(parsed["kvs"]["qwen3.rope.is_neox"], 1)
            self.assertEqual(parsed["tensors"]["blk.0.attn_q.weight"]["ggml_type"], 83)   # VXQ_T2
            self.assertEqual(parsed["tensors"]["output.weight"]["ggml_type"], 92)          # VXQ_T4F
            self.assertEqual(parsed["tensors"]["token_embd.weight"]["ggml_type"], 8)       # Q8_0

            # Decode VXQ_T2 tensor directly from GGUF payload and verify SQNR:
            raw_q = read_gguf_tensor_bytes(parsed, "blk.0.attn_q.weight")
            rec_q = decode_trellis_matrix(raw_q, H, H, 3, family="VXQ", scale_mode=SCALE_BLK128_F16, rot_in=128)
            orig_q = tensors["model.layers.0.self_attn.q_proj.weight"]
            sq = 10.0 * math.log10(float(np.sum(orig_q ** 2)) / (float(np.sum((orig_q - rec_q) ** 2)) + 1e-30))
            self.assertGreater(sq, 8.5)

            # Also verify ATXQ_T4F recipe (`atxq_t4f` -> ID 108):
            out_atxq = Path(td) / "tiny_atxq.gguf"
            quantize_hf_dense_model(hf_dir, out_atxq, recipe="atxq_t4f", data_free=True, beam=4, verbose=False)
            p_atxq = read_gguf_file(out_atxq)
            self.assertEqual(p_atxq["tensors"]["blk.0.attn_q.weight"]["ggml_type"], 108)  # ATXQ_T4F

            # Review-gate regressions:
            # 1) P0 overwrite guard: refuse writing inside source HF checkpoint dir & refuse overwriting without --force:
            with self.assertRaises(ValueError):
                quantize_hf_dense_model(hf_dir, hf_dir / "model.safetensors", recipe="v4_a2", data_free=True, force=True, verbose=False)
            with self.assertRaises(FileExistsError):
                quantize_hf_dense_model(hf_dir, out_gguf, recipe="v4_a2", data_free=True, force=False, verbose=False)
            # 2) Fail-closed on incompatible data-free options (mixed recipe / healing / save_ckpt / txq4 lmhead):
            with self.assertRaises(ValueError):
                quantize_hf_dense_model(hf_dir, Path(td) / "bad1.gguf", recipe="v4_b2", data_free=True, verbose=False)
            with self.assertRaises(ValueError):
                quantize_hf_dense_model(hf_dir, Path(td) / "bad2.gguf", recipe="v4_a2", data_free=True, e2e_heal_steps=10, verbose=False)
            with self.assertRaises(ValueError):
                quantize_hf_dense_model(hf_dir, Path(td) / "bad3.gguf", recipe="v4_a2", data_free=True, lmhead="txq4", verbose=False)
            # 3) Fail-closed on missing untied lm_head.weight:
            hf_nolm = Path(td) / "tiny_nolm"
            hf_nolm.mkdir()
            (hf_nolm / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            tensors_nolm = {k: v for k, v in tensors.items() if k != "lm_head.weight"}
            write_safetensors(hf_nolm / "model.safetensors", tensors_nolm)
            with self.assertRaises(ValueError):
                quantize_hf_dense_model(hf_nolm, Path(td) / "bad_nolm.gguf", recipe="v4_a2", data_free=True, verbose=False)
            # 4) Fail-closed on Gemma-4 routed to --mode dense:
            hf_g4 = Path(td) / "tiny_g4_dense"
            hf_g4.mkdir()
            cfg_g4 = dict(cfg, model_type="gemma4")
            (hf_g4 / "config.json").write_text(json.dumps(cfg_g4), encoding="utf-8")
            write_safetensors(hf_g4 / "model.safetensors", tensors)
            with self.assertRaises(ValueError):
                quantize_hf_dense_model(hf_g4, Path(td) / "bad_g4.gguf", recipe="v4_a2", data_free=True, verbose=False)
            # 5) Fail-closed on missing calibration NPZ key or untokenizable user calib text:
            from xq.forge.pipeline import DenseModelMeta, load_calibration_chunks
            meta_stub = DenseModelMeta("qwen3", "tiny", 1, 128, 128, 1, 1, 128, 16, 2048, 1e-6, 1e6, False, True, False, "silu")
            npz_p = Path(td) / "calib.npz"
            np.savez(str(npz_p), wrong_key=np.ones((4, 32), dtype=np.int64))
            with self.assertRaises(KeyError):
                load_calibration_chunks(hf_dir, meta_stub, calib_tokens_npz=npz_p, calib_npz_key="calib_multi")
            txt_p = Path(td) / "short.txt"
            txt_p.write_text("hi", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_calibration_chunks(hf_dir, meta_stub, calib_text_file=txt_p)
            # 6) Fail-closed on explicit --gpus without compiled native lib or mismatched API in moe-stream:
            import ctypes as _ctypes
            from unittest.mock import patch as _patch
            from xq.forge import quantize_hf_moe_streaming
            with _patch("xq.forge.pipeline._find_existing_libxq_path", return_value=None):
                with self.assertRaises(RuntimeError):
                    quantize_hf_moe_streaming(hf_dir, Path(td) / "bad_moe", tier="VXQ_T2", gpus=(0, 1), gpus_explicit=True, verbose=False)
            # VTQ-only lib (missing xq_encode_trellis_cuda) must fail closed for --tier VXQ_T2 --gpus 0,1:
            fake_lib = Path(td) / "libvtq_only.so"
            fake_lib.write_bytes(b"stub")
            class _VtqOnlyStub:
                class _Fn:
                    argtypes = None
                    restype = None
                vtq128_encode_f32 = _Fn()
                vtq128_encode_bf16 = _Fn()
                vtq128_encode_f16 = _Fn()
            with _patch.object(_ctypes, "CDLL", return_value=_VtqOnlyStub()):
                with self.assertRaises(RuntimeError):
                    quantize_hf_moe_streaming(
                        hf_dir, Path(td) / "bad_moe_api", tier="VXQ_T2",
                        lib_path=fake_lib, gpus=(0, 1), gpus_explicit=True, verbose=False,
                    )
            # 7) Fail-closed on HF snapshot symlink targeting an external blob (even with force=True):
            from xq.forge.pipeline import _validate_dense_output_paths
            blobs_dir = Path(td) / "blobs"
            blobs_dir.mkdir()
            ext_blob = blobs_dir / "sha256_weights"
            ext_blob.write_bytes(b"IMMUTABLE_BLOB")
            snap_dir = Path(td) / "snapshot"
            snap_dir.mkdir()
            snap_link = snap_dir / "model.safetensors"
            try:
                snap_link.symlink_to(ext_blob)
                has_sym = True
            except OSError:
                has_sym = False
            if has_sym:
                for bad_out in (snap_link, ext_blob):
                    with self.assertRaises(ValueError):
                        _validate_dense_output_paths(
                            snap_dir, bad_out, bad_out.with_suffix(".gguf.xq_manifest.json"), None, (), force=True,
                        )
                # R3 P0-1: MoE --force targeting parent dir containing symlinked weights MUST refuse:
                with self.assertRaises(ValueError):
                    quantize_hf_moe_streaming(snap_dir, blobs_dir, tier="VXQ_T2", force=True, verbose=False)
            else:
                # Even without OS symlink privilege, lexical inside-hf_dir check must refuse even with force=True:
                with self.assertRaises(ValueError):
                    _validate_dense_output_paths(
                        hf_dir, hf_dir / "model.safetensors", Path(td) / "m.json", None, (), force=True,
                    )
            # 8) R3 P1-2: Dense parser fails closed on active rope_scaling / sliding_window, allows use_sliding_window=False:
            from xq.forge.pipeline import parse_hf_dense_config
            from vtq_hf_common import SafetensorsIndex
            for bad_cfg_patch in (
                {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}},
                {"sliding_window": 4096},
                {"layer_types": ["sliding_attention"]},
            ):
                bad_hf = Path(td) / f"bad_cfg_{next(iter(bad_cfg_patch))}"
                bad_hf.mkdir()
                c2 = dict(cfg)
                c2.update(bad_cfg_patch)
                (bad_hf / "config.json").write_text(json.dumps(c2), encoding="utf-8")
                write_safetensors(bad_hf / "model.safetensors", tensors)
                with SafetensorsIndex(bad_hf) as st_bad:
                    with self.assertRaises(ValueError):
                        parse_hf_dense_config(bad_hf, st_bad)
            # Qwen3-style inactive sliding_window (use_sliding_window=False) must remain accepted:
            ok_sw_hf = Path(td) / "ok_qwen3_sw_false"
            ok_sw_hf.mkdir()
            c_ok = dict(cfg)
            c_ok.update({"use_sliding_window": False, "sliding_window": 4096})
            (ok_sw_hf / "config.json").write_text(json.dumps(c_ok), encoding="utf-8")
            write_safetensors(ok_sw_hf / "model.safetensors", tensors)
            with SafetensorsIndex(ok_sw_hf) as st_ok:
                m_ok = parse_hf_dense_config(ok_sw_hf, st_ok)
                self.assertEqual(m_ok.arch_gguf, "qwen3")

            # 9) R3 P1-4: Dense --data-free with explicit --gpus fails closed without lib & switches CUDA device via VTQEncoderBackend:
            with _patch("xq.forge.pipeline._find_existing_libxq_path", return_value=None):
                with self.assertRaises(RuntimeError):
                    quantize_hf_dense_model(
                        hf_dir, Path(td) / "bad_df_gpu.gguf", recipe="v4_a2", data_free=True,
                        gpus=(1,), gpus_explicit=True, beam=4, verbose=False,
                    )
            seen_gids: list[int] = []
            class _XqCudaStub:
                class _DevFn:
                    argtypes = None
                    restype = None
                    def __call__(self, gid: int) -> int:
                        seen_gids.append(int(gid))
                        return 0
                class _EncFn:
                    argtypes = None
                    restype = None
                    def __call__(self, *args) -> int:
                        return 0
                cudaSetDevice = _DevFn()
                xq_encode_trellis_cuda = _EncFn()
            fake_xq_lib = Path(td) / "libxq_stub.so"
            fake_xq_lib.write_bytes(b"stub")
            with _patch.object(_ctypes, "CDLL", return_value=_XqCudaStub()):
                quantize_hf_dense_model(
                    hf_dir, Path(td) / "ok_df_gpu1.gguf", recipe="v4_a2", data_free=True,
                    lib_path=fake_xq_lib, gpus=(1,), gpus_explicit=True, beam=4, verbose=False,
                )
            self.assertTrue(seen_gids and all(g == 1 for g in seen_gids), f"expected GPU 1 selection, got {seen_gids}")

            # 10) R3 P1-5: Explicit missing --fisher-profile fails closed before loading weights:
            with self.assertRaises(FileNotFoundError):
                quantize_hf_dense_model(
                    hf_dir, Path(td) / "bad_fp.gguf", recipe="v4_b2",
                    fisher_profile_path=Path(td) / "typo_missing_profile.pt", verbose=False,
                )

    def test_quantize_moe_stream_native_vxq_and_atxq(self) -> None:
        import json
        import sys
        import tempfile
        from pathlib import Path
        from xq.forge import quantize_hf_moe_streaming

        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from vtq_hf_common import read_gguf_file, write_safetensors

        rng = np.random.default_rng(4007)
        H, E, E_FF, V = 128, 2, 128, 16
        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "tiny_gemma4_moe"
            hf_dir.mkdir()
            cfg = {
                "architectures": ["Gemma4ForConditionalGeneration"],
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": H,
                    "intermediate_size": 128,
                    "moe_intermediate_size": E_FF,
                    "num_experts": E,
                    "top_k_experts": 1,
                    "enable_moe_block": True,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "global_head_dim": 128,
                    "vocab_size": V,
                    "layer_types": ["full_attention"],
                },
            }
            (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            p = "model.language_model.layers.0."
            tensors = {
                "model.language_model.embed_tokens.weight": rng.standard_normal((V, H)).astype(np.float32),
                "model.language_model.norm.weight": np.ones((H,), dtype=np.float32),
                p + "input_layernorm.weight": np.ones((H,), dtype=np.float32),
                p + "post_attention_layernorm.weight": np.ones((H,), dtype=np.float32),
                p + "pre_feedforward_layernorm.weight": np.ones((H,), dtype=np.float32),
                p + "post_feedforward_layernorm.weight": np.ones((H,), dtype=np.float32),
                p + "self_attn.q_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                p + "self_attn.k_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                p + "self_attn.v_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                p + "self_attn.o_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                p + "mlp.gate_proj.weight": rng.standard_normal((128, H)).astype(np.float32),
                p + "mlp.up_proj.weight": rng.standard_normal((128, H)).astype(np.float32),
                p + "mlp.down_proj.weight": rng.standard_normal((H, 128)).astype(np.float32),
                p + "router.proj.weight": rng.standard_normal((E, H)).astype(np.float32),
                p + "experts.gate_up_proj": rng.standard_normal((E, 2 * E_FF, H)).astype(np.float32),
                p + "experts.down_proj": rng.standard_normal((E, H, E_FF)).astype(np.float32),
            }
            write_safetensors(hf_dir / "model.safetensors", tensors)

            import os
            old_beam = os.environ.get("XQ_CPU_BEAM")
            os.environ["XQ_CPU_BEAM"] = "4"
            try:
                out_vxq = Path(td) / "out_moe_vxq"
                man_v = quantize_hf_moe_streaming(hf_dir, out_vxq, arch="gemma4", tier="VXQ_T2", verbose=False)
                p_v = read_gguf_file(out_vxq / man_v["shards"][0])
                self.assertEqual(p_v["tensors"]["blk.0.ffn_down_exps.weight"]["ggml_type"], 83)  # VXQ_T2

                out_atxq = Path(td) / "out_moe_atxq_mixed"
                man_a = quantize_hf_moe_streaming(
                    hf_dir, out_atxq, arch="gemma4", family="atxq",
                    auto_mixed_bpw=True, target_bpw=3.2, verbose=False,
                )
                p_a = read_gguf_file(out_atxq / man_a["shards"][0])
                self.assertIn(p_a["tensors"]["blk.0.ffn_down_exps.weight"]["ggml_type"], range(96, 109))
            finally:
                if old_beam is None:
                    os.environ.pop("XQ_CPU_BEAM", None)
                else:
                    os.environ["XQ_CPU_BEAM"] = old_beam

    def test_muse_glimmer_dense_config_allocator_and_quantize(self) -> None:
        import json
        import sys
        import tempfile
        from pathlib import Path
        from xq.forge import quantize_hf_dense_model

        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from vtq_hf_common import read_gguf_file, read_gguf_tensor_bytes, write_safetensors

        # 1) Engine-fused groups with attn_gate (208 groups on 52L, 16 groups on 4L):
        groups4 = build_144_engine_fused_groups(4, has_attn_gate=True)
        self.assertEqual(len(groups4), 16)
        self.assertEqual(
            groups4[0],
            ("L0.qkv", ("blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_gate")),
        )
        self.assertEqual(len(build_144_engine_fused_groups(52, has_attn_gate=True)), 208)

        # 2) Synthetic 4-layer Muse-Glimmer (3 SWA-2048 + 1 Full NoPE, centered norms, attn_gate, softcap):
        rng = np.random.default_rng(4008)
        H, FFN, V, L = 128, 128, 16, 4
        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "tiny_muse_glimmer"
            hf_dir.mkdir()
            cfg = {
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "model_type": "muse_glimmer",
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "hidden_size": H,
                    "intermediate_size": FFN,
                    "num_hidden_layers": L,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "vocab_size": V,
                    "max_position_embeddings": 8192,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611613513818404,
                    "final_logit_softcapping": 20.0,
                    "sliding_window": 2048,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "rope_parameters": {"rope_theta": 500000.0},
                    "tie_word_embeddings": False,
                },
            }
            (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            pref = "model.language_model."
            tensors = {
                pref + "embed_tokens.weight": rng.standard_normal((V, H)).astype(np.float32),
                pref + "norm.weight": np.full((H,), 0.25, dtype=np.float32),  # uncentered!
                "lm_head.weight": rng.standard_normal((V, H)).astype(np.float32),
            }
            for l in range(L):
                p = f"{pref}layers.{l}."
                tensors[p + "input_layernorm.weight"] = np.full((H,), 0.25, dtype=np.float32)  # centered -> 1.25
                tensors[p + "post_attention_layernorm.weight"] = np.full((H,), -0.10, dtype=np.float32)  # -> 0.90
                tensors[p + "pre_feedforward_layernorm.weight"] = np.full((H,), 0.50, dtype=np.float32)  # -> 1.50
                tensors[p + "post_feedforward_layernorm.weight"] = np.full((H,), 0.0, dtype=np.float32)  # -> 1.00
                tensors[p + "self_attn.q_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.k_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.v_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.gate_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "self_attn.o_proj.weight"] = rng.standard_normal((H, H)).astype(np.float32)
                tensors[p + "mlp.gate_proj.weight"] = rng.standard_normal((FFN, H)).astype(np.float32)
                tensors[p + "mlp.up_proj.weight"] = rng.standard_normal((FFN, H)).astype(np.float32)
                tensors[p + "mlp.down_proj.weight"] = rng.standard_normal((H, FFN)).astype(np.float32)
            write_safetensors(hf_dir / "model.safetensors", tensors)

            # A) BXQ-MXFP8 (id=70, pure CPU 0-GPU)
            out_mx8 = Path(td) / "muse_bxq_mxfp8.gguf"
            quantize_hf_dense_model(hf_dir, out_mx8, recipe="bxq_mxfp8", data_free=True, verbose=False)
            p_mx8 = read_gguf_file(out_mx8)
            self.assertEqual(p_mx8["kvs"]["general.architecture"], "muse_glimmer")
            self.assertEqual(p_mx8["kvs"]["muse_glimmer.has_embed_norm"], 1)
            self.assertEqual(list(p_mx8["kvs"]["muse_glimmer.attention.sliding_window_pattern"]), [2048, 2048, 2048, 0])
            self.assertEqual(list(p_mx8["kvs"]["muse_glimmer.rope.freq_base"]), [500000.0, 500000.0, 500000.0, 0.0])
            self.assertAlmostEqual(float(p_mx8["kvs"]["muse_glimmer.final_logit_softcapping"]), 20.0, places=4)
            self.assertEqual(p_mx8["tensors"]["blk.0.attn_gate.weight"]["ggml_type"], 70)  # MXFP8
            self.assertEqual(p_mx8["tensors"]["blk.3.ffn_down.weight"]["ggml_type"], 70)   # MXFP8
            self.assertEqual(p_mx8["tensors"]["output.weight"]["ggml_type"], 8)            # Q8_0

            # Verify centered norm +1.0 baking vs uncentered output_norm + synthesized qk_scale=3.87:
            in_norm = np.frombuffer(read_gguf_tensor_bytes(p_mx8, "blk.0.attn_norm.weight"), dtype="<f4")
            out_norm = np.frombuffer(read_gguf_tensor_bytes(p_mx8, "output_norm.weight"), dtype="<f4")
            q_norm = np.frombuffer(read_gguf_tensor_bytes(p_mx8, "blk.0.attn_q_norm.weight"), dtype="<f4")
            k_norm = np.frombuffer(read_gguf_tensor_bytes(p_mx8, "blk.0.attn_k_norm.weight"), dtype="<f4")
            self.assertAlmostEqual(float(in_norm[0]), 1.25, places=5)
            self.assertAlmostEqual(float(out_norm[0]), 0.25, places=5)
            self.assertAlmostEqual(float(q_norm[0]), 3.87, places=4)
            self.assertAlmostEqual(float(k_norm[0]), 1.00, places=5)

            # B) ATXQ_T4F (id=108)
            out_atxq = Path(td) / "muse_atxq_t4f.gguf"
            quantize_hf_dense_model(hf_dir, out_atxq, recipe="atxq_t4f", data_free=True, beam=4, verbose=False)
            p_at = read_gguf_file(out_atxq)
            self.assertEqual(p_at["tensors"]["blk.0.attn_gate.weight"]["ggml_type"], 108)  # ATXQ_T4F
            self.assertEqual(p_at["tensors"]["blk.0.ffn_gate.weight"]["ggml_type"], 108)   # ATXQ_T4F

    def test_qwen4exp_indexer_split_skip_ple_and_bxq_tiers(self) -> None:
        import json
        import os
        import sys
        import tempfile
        from pathlib import Path
        from xq.forge import quantize_hf_moe_streaming

        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from vtq_hf_common import read_gguf_file, write_safetensors

        rng = np.random.default_rng(4009)
        H, E, E_FF, V = 128, 2, 128, 16
        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "tiny_qwen4exp"
            hf_dir.mkdir()
            cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe",
                    "hidden_size": H,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "vocab_size": V,
                    "num_experts": E,
                    "num_experts_per_tok": 1,
                    "moe_intermediate_size": E_FF,
                    "shared_expert_intermediate_size": E_FF,
                    "full_attention_interval": 1,
                    "layer_types": ["full_attention"],
                    "indexer_num_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 64,
                    "indexer_budget": 1024,
                    "indexer_compress_ratio": 4,
                    "hc_lowrank": 64,
                    "ple_layer_ids": [1],  # 1-based -> layer 0
                },
            }
            (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            pref = "model.language_model."
            lp = pref + "layers.0."
            tensors = {
                pref + "embed_tokens.weight": rng.standard_normal((V, H)).astype(np.float32),
                "lm_head.weight": rng.standard_normal((V, H)).astype(np.float32),
                pref + "norm.weight": np.ones((H,), dtype=np.float32),
                pref + "embed_tokens_per_layer.weight": rng.standard_normal((V, 64)).astype(np.float32),
                lp + "ple.conv1d.weight": rng.standard_normal((64, 1, 4)).astype(np.float32),
                lp + "ple.key_proj.weight": rng.standard_normal((H, 64)).astype(np.float32),
                lp + "ple.value_proj.weight": rng.standard_normal((H, 64)).astype(np.float32),
                lp + "ple.norm_conv.weight": np.ones((64,), dtype=np.float32),
                lp + "ple.norm_key.weight": np.ones((H,), dtype=np.float32),
                lp + "ple.norm_query.weight": np.ones((H,), dtype=np.float32),
                lp + "self_attn.q_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                lp + "self_attn.k_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                lp + "self_attn.v_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                lp + "self_attn.o_proj.weight": rng.standard_normal((H, H)).astype(np.float32),
                # Real Qwen4-35B-A3B fused index_qk_proj: (2*64 + 1*64 = 192, H=128) -> splits to (128,128) + (64,128):
                lp + "self_attn.indexer.index_qk_proj.weight": rng.standard_normal((192, H)).astype(np.float32),
                lp + "mlp.gate.weight": rng.standard_normal((E, H)).astype(np.float32),
                lp + "mlp.shared_expert.gate_proj.weight": rng.standard_normal((E_FF, H)).astype(np.float32),
                lp + "mlp.shared_expert.up_proj.weight": rng.standard_normal((E_FF, H)).astype(np.float32),
                lp + "mlp.shared_expert.down_proj.weight": rng.standard_normal((H, E_FF)).astype(np.float32),
                lp + "mlp.experts.gate_up_proj": rng.standard_normal((E, 2 * E_FF, H)).astype(np.float32),
                lp + "mlp.experts.down_proj": rng.standard_normal((E, H, E_FF)).astype(np.float32),
            }
            write_safetensors(hf_dir / "model.safetensors", tensors)

            # A) Pure BXQ microscale hybrid (MXFP4 routed + NVFP4 dense + Q8_0 head, skip_ple_table=True):
            out_bxq = Path(td) / "out_q4_bxq"
            man_b = quantize_hf_moe_streaming(
                hf_dir, out_bxq, arch="qwen4exp", tier="MXFP4",
                dense_tier="NVFP4", head_tier="Q8_0", skip_ple_table=True, verbose=False,
            )
            p_b = read_gguf_file(out_bxq / man_b["shards"][0])
            self.assertNotIn("per_layer_token_embd.weight", p_b["tensors"])
            self.assertIn("blk.0.indexer.q_proj.weight", p_b["tensors"])
            self.assertIn("blk.0.indexer.k_proj.weight", p_b["tensors"])
            self.assertEqual(p_b["tensors"]["blk.0.indexer.q_proj.weight"]["dims"], [128, 128])
            self.assertEqual(p_b["tensors"]["blk.0.indexer.k_proj.weight"]["dims"], [128, 64])
            self.assertEqual(p_b["tensors"]["blk.0.ffn_down_exps.weight"]["ggml_type"], 39)  # MXFP4
            self.assertEqual(p_b["tensors"]["blk.0.attn_q.weight"]["ggml_type"], 40)         # GGML_NVFP4
            self.assertEqual(p_b["tensors"]["output.weight"]["ggml_type"], 8)                # Q8_0

            # B) Blackwell hybrid ATXQ_T2P5 routed + NVFP4 dense + Q8_0 head:
            old_beam = os.environ.get("XQ_CPU_BEAM")
            os.environ["XQ_CPU_BEAM"] = "4"
            try:
                out_hyb = Path(td) / "out_q4_atxq_nvfp4"
                man_h = quantize_hf_moe_streaming(
                    hf_dir, out_hyb, arch="qwen4exp", tier="ATXQ_T2P5",
                    dense_tier="NVFP4", head_tier="Q8_0", skip_ple_table=True, verbose=False,
                )
                p_h = read_gguf_file(out_hyb / man_h["shards"][0])
                self.assertEqual(p_h["tensors"]["blk.0.ffn_down_exps.weight"]["ggml_type"], 100)  # ATXQ_T2P5
                self.assertEqual(p_h["tensors"]["blk.0.attn_q.weight"]["ggml_type"], 40)          # GGML_NVFP4
                self.assertEqual(p_h["tensors"]["output.weight"]["ggml_type"], 8)                 # Q8_0
            finally:
                if old_beam is None:
                    os.environ.pop("XQ_CPU_BEAM", None)
                else:
                    os.environ["XQ_CPU_BEAM"] = old_beam


if __name__ == "__main__":
    unittest.main()
