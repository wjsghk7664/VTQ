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


if __name__ == "__main__":
    unittest.main()
