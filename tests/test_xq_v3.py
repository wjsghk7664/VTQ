# tests/test_xq_v3.py
"""Unit tests for XQ-Forge v3.0 additions (Fisher row weights, Fused-Group allocator,
Reverse-Cholesky LDLQ factors, Proximal E2E Forward-KL healing, and EAR / Top-1 metrics)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from xq.forge import (
    E2EHealConfig,
    LayerCandidate,
    allocate_fused_group_budget,
    make_fisher_row_weights,
    reverse_cholesky_ldlq_factors,
)


class TestXqForgeV3Numpy(unittest.TestCase):
    def test_reverse_cholesky_matches_exact_schur_ldlq(self):
        rng = np.random.default_rng(42)
        K, bs = 48, 16
        A = rng.standard_normal((K * 2, K))
        H = (A.T @ A) / float(K)
        L_up, L_inv = reverse_cholesky_ldlq_factors(H, damp_rel=0.01)

        # Verify H + damp*I == L_up @ L_up.T and L_up is upper triangular
        damp = max(0.01 * float(np.mean(np.diag(H))), 1e-8)
        H_d = H + damp * np.eye(K)
        self.assertLess(float(np.max(np.abs(np.tril(L_up, k=-1)))), 1e-12)
        self.assertLess(float(np.max(np.abs(L_up @ L_up.T - H_d))), 1e-10)
        self.assertLess(float(np.max(np.abs(L_up @ L_inv - np.eye(K)))), 1e-10)

        # Verify exact Schur-complement block precision & update equivalence with H_inv loop
        H_inv = np.linalg.inv(H_d)
        for c0 in range(0, K, bs):
            c1 = c0 + bs
            L00 = L_up[c0:c1, c0:c1]
            P_rev = L00 @ L00.T
            P_ref = np.linalg.inv(H_inv[c0:c1, c0:c1])
            self.assertLess(float(np.max(np.abs(P_rev - P_ref))), 1e-9)
            if c1 < K:
                U_rev = L00 @ L_inv[c0:c1, c1:]
                U_ref = P_ref @ H_inv[c0:c1, c1:]
                self.assertLess(float(np.max(np.abs(U_rev - U_ref))), 1e-9)
                H_inv[c1:, c1:] -= H_inv[c0:c1, c1:].T @ U_ref

    def test_make_fisher_row_weights_normalization_and_bounds(self):
        rs = np.linspace(0.01, 0.10, 32, dtype=np.float32)
        f_out = np.concatenate([np.full(16, 1.0), np.linspace(0.01, 100.0, 16)]).astype(np.float32)
        w = make_fisher_row_weights(rs, f_out=f_out, fisher_power=0.5, tile_rows=16, clip_lo=0.15, clip_hi=6.0)
        self.assertEqual(w.shape, (2, 16))
        self.assertEqual(w.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertGreaterEqual(float(w.min()), 0.15 - 1e-6)
        self.assertLessEqual(float(w.max()), 6.0 + 1e-6)
        # Uniform rs + uniform f_out -> exact 1.0 everywhere
        w_unif = make_fisher_row_weights(np.ones(16, dtype=np.float32), f_out=np.ones(16, dtype=np.float32))
        self.assertLess(float(np.max(np.abs(w_unif - 1.0))), 1e-6)

    def test_allocate_fused_group_budget_enforces_homogeneity_and_budget(self):
        # 2 fused groups (attn0 = 4 tensors, ffn0 = 3 tensors) + 1 standalone tensor
        tensor_cands = {}
        attn_members = ["blk.0.q", "blk.0.k", "blk.0.v", "blk.0.o"]
        ffn_members = ["blk.0.gate", "blk.0.up", "blk.0.down"]
        for m in attn_members:
            tensor_cands[m] = [
                LayerCandidate("T2.0", 2.125, 100, 10.0),
                LayerCandidate("T2.5", 2.625, 125, 4.0),
                LayerCandidate("T3.0", 3.125, 150, 1.5),
            ]
        for m in ffn_members:
            tensor_cands[m] = [
                LayerCandidate("T2.0", 2.125, 400, 2.0),
                LayerCandidate("T2.5", 2.625, 500, 1.2),
                LayerCandidate("T3.0", 3.125, 600, 0.8),
            ]
        tensor_cands["lm_head"] = [
            LayerCandidate("T2.0", 2.125, 200, 0.5),
            LayerCandidate("T3.0", 3.125, 300, 0.4),
        ]
        groups = [("blk.0.attn", attn_members), ("blk.0.ffn", ffn_members)]
        # Min budget = 4*100 + 3*400 + 200 = 1800; give +200 extra -> should upgrade blk.0.attn to T3.0!
        sel, used, loss = allocate_fused_group_budget(tensor_cands, groups, max_total_bytes=2000)
        self.assertLessEqual(used, 2000)
        self.assertEqual(used, 2000)
        # Every member in attn_members MUST share the exact same tier!
        self.assertEqual({sel[m].tier_name for m in attn_members}, {"T3.0"})
        self.assertEqual({sel[m].tier_name for m in ffn_members}, {"T2.0"})
        self.assertEqual(sel["lm_head"].tier_name, "T2.0")
        self.assertAlmostEqual(loss, 4 * 1.5 + 3 * 2.0 + 0.5, places=6)
        # Fail-closed on duplicate group name or standalone collision
        with self.assertRaises(ValueError):
            allocate_fused_group_budget(tensor_cands, [("dup", attn_members), ("dup", ffn_members)], 2000)
        with self.assertRaises(ValueError):
            allocate_fused_group_budget(tensor_cands, [("lm_head", attn_members)], 2000)

    def test_e2e_heal_config_positional_backward_compat(self):
        cfg_pos = E2EHealConfig(200, 4, 0.002, 0.001, 16, 0.5, 1.5)
        self.assertEqual(cfg_pos.steps, 200)
        self.assertEqual(cfg_pos.grad_accum, 4)
        self.assertAlmostEqual(cfg_pos.lr_scale, 0.002)
        self.assertAlmostEqual(cfg_pos.lr_norm, 0.001)
        self.assertEqual(cfg_pos.warmup_steps, 16)
        self.assertAlmostEqual(cfg_pos.min_gain, 0.5)
        self.assertAlmostEqual(cfg_pos.max_gain, 1.5)
        self.assertAlmostEqual(cfg_pos.prox_lambda, 5.0e-3)


class TestXqForgeV3Torch(unittest.TestCase):
    def test_compute_ear_and_top1_and_proximal_heal(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")

        from xq.forge import compute_ear_and_top1, heal_e2e_forward_kl, sparse_topk_forward_kl

        torch.manual_seed(0)
        logits = torch.tensor([[5.0, 2.0, 0.5, -1.0], [0.0, 4.0, 1.0, -2.0]])
        probs_full = torch.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs_full, k=2, dim=-1)

        # Identical student & teacher -> EAR == 1.0, Top1 == 1.0 (even when teacher_indices are unsorted!)
        ear_id, top1_id = compute_ear_and_top1(logits, top_idx, top_vals)
        self.assertAlmostEqual(ear_id, 1.0, places=5)
        self.assertAlmostEqual(top1_id, 1.0, places=5)
        ear_rev, top1_rev = compute_ear_and_top1(logits, torch.flip(top_idx, dims=[-1]), torch.flip(top_vals, dims=[-1]))
        self.assertAlmostEqual(ear_rev, 1.0, places=5)
        self.assertAlmostEqual(top1_rev, 1.0, places=5)

        # Perturbed student -> 0 < EAR < 1
        ear_p, top1_p = compute_ear_and_top1(logits * 0.2, top_idx, top_vals)
        self.assertGreater(ear_p, 0.0)
        self.assertLess(ear_p, 0.99)
        self.assertAlmostEqual(top1_p, 1.0, places=5)

        # Verify prox_lambda anchors gain closer to 1.0 while still decreasing KL
        def run_heal(prox_lam: float):
            torch.manual_seed(7)
            gain = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
            base = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float32)

            def loss_fn(_):
                st_logits = (base * gain).unsqueeze(0).expand(2, 4)
                return sparse_topk_forward_kl(st_logits, top_idx, top_vals)

            cfg = E2EHealConfig(steps=25, grad_accum=1, lr_scale=5e-2, prox_lambda=prox_lam, warmup_steps=3)
            res = heal_e2e_forward_kl([gain], [], loss_fn, config=cfg)
            return res, float((gain.detach() - 1.0).pow(2).sum().item())

        res0, dist0 = run_heal(0.0)
        res_p, dist_p = run_heal(0.5)
        self.assertLess(res0["final_kl"], res0["initial_kl"])
        self.assertLess(res_p["final_kl"], res_p["initial_kl"])
        self.assertLess(dist_p, dist0)


if __name__ == "__main__":
    unittest.main()
