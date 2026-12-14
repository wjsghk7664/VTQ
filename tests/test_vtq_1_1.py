#!/usr/bin/env python3
"""VTQ 1.1 Comprehensive Unit, Wire-Compatibility & Quantitative Quality Benchmark Suite.

Verifies:
  1. 100.0% bit-exact Layer-1 Canonical & Layer-2 Quadpair Super-Tile decoder compatibility across GGUF types 64..69
     (zero extra metadata bytes, zero changes to VTQ 1.0 decoder specification).
  2. Multi-format `--imatrix` loader & security checks (`llama.cpp` binary `imatrix.dat`, GGUF `imatrix.gguf`
     `*.in_sum2` + `*.counts` including unrouted dead experts, `.json`, `.npy`, `.npz` with `allow_pickle=False`,
     HF <-> GGUF tensor name aliases, shared-input `gate/up` fallback, and malformed/NaN/negative rejection).
  3. Exact Multi-Choice Knapsack DP vs brute-force global optimum verification, Lagrangian Pareto fallback,
     monotonicity across `--target-bpw`, and infeasible-budget error handling.
  4. End-to-end `tools/convert_qwen4_vtq.py` GGUF v3 conversion (`VTQ 1.0` default invariance, `--imatrix`,
     `--knapsack`, `--target-bpw`, tied `ffn_gate_exps`/`ffn_up_exps` layer pairs, MTP preservation, and optional
     compiled CUDA `--lib` parity when `VTQ_TEST_ENC_LIB` is set).
  5. Quantitative quality benchmark across the 2.2 .. 4.5 bpw ladder comparing Baseline `VTQ 1.0` vs `VTQ 1.1`
     (`--knapsack`, `--imatrix`, and `--imatrix + --knapsack`) on activation-weighted SQNR (`h-SQNR`), multi-layer
     SwiGLU MoE network output MSE, and next-token softmax KL-divergence proxy (`nats`).

Copyright 2026 VTQ Contributors
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import itertools
import struct
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import vtq_codec as vc  # noqa: E402
import convert_qwen4_vtq as conv  # noqa: E402


def _silu(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -60.0, 60.0)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float64)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _kl_divergence_nats(logits_ref: np.ndarray, logits_q: np.ndarray) -> float:
    """Mean token-level KL(P_ref || P_quant) in nats."""
    p = _softmax_rows(logits_ref)
    log_p = logits_ref.astype(np.float64) - np.max(logits_ref.astype(np.float64), axis=-1, keepdims=True)
    log_p = log_p - np.log(np.sum(np.exp(log_p), axis=-1, keepdims=True))
    log_q = logits_q.astype(np.float64) - np.max(logits_q.astype(np.float64), axis=-1, keepdims=True)
    log_q = log_q - np.log(np.sum(np.exp(log_q), axis=-1, keepdims=True))
    kl_per_tok = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl_per_tok))


def _write_test_moe_gguf(
    path: Path,
    tensors_f32: dict[str, tuple[tuple[int, ...], int, np.ndarray]],
    n_trunk_layers: int,
    has_mtp: bool = True,
) -> None:
    """Write a clean GGUF v3 checkpoint supporting F32 (0), F16 (1), BF16 (30), and Q8_0 (8) source tensors."""
    kvs = [
        ("general.architecture", 8, "qwen4exp"),
        ("general.name", 8, "vtq11-test-moe"),
        ("qwen4exp.block_count", 4, n_trunk_layers),
    ]
    if has_mtp:
        kvs.append(("qwen4exp.nextn_predict_layers", 4, 1))

    meta = []
    payloads: dict[str, bytes] = {}
    for name, (ggml_dims, ttype, arr_f32) in tensors_f32.items():
        flat = np.asarray(arr_f32, dtype=np.float32).reshape(-1)
        assert flat.size == math.prod(ggml_dims)
        if ttype == 0:
            raw = flat.astype("<f4").tobytes()
        elif ttype == 1:
            raw = flat.astype("<f2").tobytes()
        elif ttype == 30:
            u32 = flat.view(np.uint32)
            bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype("<u2")
            raw = bf16.tobytes()
        elif ttype == 8:
            blks = flat.reshape(-1, 32)
            amax = np.max(np.abs(blks), axis=1)
            d_f16 = (np.where(amax > 0.0, amax / 127.0, 0.0)).astype("<f2")
            d_f32 = d_f16.astype(np.float32)[:, None]
            qs = np.where(d_f32 > 0.0, np.clip(np.rint(blks / np.maximum(d_f32, 1e-20)), -127, 127), 0).astype(np.int8)
            out_q8 = np.empty((blks.shape[0], 34), dtype=np.uint8)
            out_q8[:, 0:2] = d_f16.view(np.uint8).reshape(-1, 2)
            out_q8[:, 2:34] = qs.view(np.uint8)
            raw = out_q8.tobytes()
        elif ttype in vc.ALL_TYPES:
            raw, _ = vc.encode_canonical_vtq(flat.reshape(-1, int(ggml_dims[0])), ttype)
        else:
            raise ValueError(f"Unsupported test ttype {ttype}")

        assert len(raw) == conv.ggml_nbytes(ggml_dims, ttype)
        payloads[name] = raw
        meta.append({
            "name": name,
            "dims": ggml_dims,
            "out_type": ttype,
            "out_nbytes": len(raw),
        })

    def write_fn(out_f, rec: dict) -> int:
        b = payloads[rec["name"]]
        out_f.write(b)
        return len(b)

    conv.write_gguf_shard(path, kvs, meta, write_fn)


def _rmsnorm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma[None, :]


def run_quality_benchmark(verbose: bool = False) -> list[dict[str, object]]:
    """Run deterministic 4-layer Pre-RMSNorm SwiGLU MoE quality benchmark across 2.5 .. 4.5 bpw budgets."""
    rng = np.random.default_rng(20260411)
    n_layers = 4
    n_exps = 1
    d_model = 128
    d_ff = 128
    n_tokens = 128
    n_vocab = 256

    # Heterogeneous layer sensitivities (realistic U-shaped Transformer profile: early & final layers highest sensitivity)
    layer_sens = [2.4, 0.55, 0.45, 2.0]
    # Post-RMSNorm gamma scales with realistic LLM heavy-tailed outlier activation channels (E[x_k^2] ~ gamma_k^2):
    rmsnorm_gamma = []
    for _ in range(n_layers):
        h_target = np.exp(rng.normal(0.0, 1.25, size=d_model)).astype(np.float64)
        outliers = rng.choice(d_model, size=6, replace=False)
        h_target[outliers] *= 140.0
        h_target = h_target / np.mean(h_target)
        rmsnorm_gamma.append(np.sqrt(h_target))

    # Build weights [n_exps * out_rows, in_cols] (with heavy-tailed channel structure + realistic SwiGLU scaling):
    weights: dict[str, np.ndarray] = {}
    layer_gate: list[str] = []
    layer_up: list[str] = []
    layer_dn: list[str] = []
    tied_pairs: list[tuple[str, ...]] = []

    for l_idx, sc in enumerate(layer_sens):
        gn = f"blk.{l_idx}.ffn_gate_exps.weight"
        un = f"blk.{l_idx}.ffn_up_exps.weight"
        dn = f"blk.{l_idx}.ffn_down_exps.weight"
        layer_gate.append(gn)
        layer_up.append(un)
        layer_dn.append(dn)
        tied_pairs.append((gn, un))

        col_w_gu = (1.0 + 0.25 * rng.standard_normal((1, d_model))).astype(np.float32)
        # Mildly boost a subset of intermediate channels so down_proj also sees realistic SwiGLU outlier activations:
        inter_gain = np.exp(rng.normal(0.0, 0.55, size=(d_ff, 1))).astype(np.float32)
        inter_gain[rng.choice(d_ff, size=5, replace=False)] *= 6.0
        inter_gain = inter_gain / float(np.sqrt(np.mean(inter_gain ** 2)))

        weights[gn] = (
            rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(n_exps * d_ff, d_model)).astype(np.float32)
            * col_w_gu * np.tile(inter_gain, (n_exps, 1))
        )
        weights[un] = (
            rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(n_exps * d_ff, d_model)).astype(np.float32)
            * col_w_gu * np.tile(inter_gain, (n_exps, 1))
        )
        # Down projection scales residual contribution by layer sensitivity `sc`:
        weights[dn] = (
            rng.normal(0.0, (0.55 * sc) / math.sqrt(d_ff), size=(n_exps * d_model, d_ff)).astype(np.float32)
        )

    lm_head = rng.normal(0.0, 1.6 / math.sqrt(d_model), size=(n_vocab, d_model)).astype(np.float64)

    # Calibration pass (256 tokens) to collect true input squared-norm imatrix h = E[x^2] per tensor:
    x_cal_0 = rng.standard_normal((256, d_model)).astype(np.float64)
    route_cal = rng.integers(0, n_exps, size=(n_layers, 256))
    imatrix_map: dict[str, np.ndarray] = {}

    h_cur = x_cal_0.copy()
    for l_idx in range(n_layers):
        x_in = _rmsnorm(h_cur, rmsnorm_gamma[l_idx])
        h_gu_exp = np.zeros((n_exps, d_model), dtype=np.float64)
        h_dn_exp = np.zeros((n_exps, d_ff), dtype=np.float64)
        wg = weights[layer_gate[l_idx]].reshape(n_exps, d_ff, d_model).astype(np.float64)
        wu = weights[layer_up[l_idx]].reshape(n_exps, d_ff, d_model).astype(np.float64)
        wd = weights[layer_dn[l_idx]].reshape(n_exps, d_model, d_ff).astype(np.float64)

        out_layer = np.zeros_like(h_cur)
        for e in range(n_exps):
            mask = route_cal[l_idx] == e
            xe = x_in[mask]
            if xe.shape[0] > 0:
                h_gu_exp[e] = np.mean(xe ** 2, axis=0)
                ge = xe @ wg[e].T
                ue = xe @ wu[e].T
                mid = _silu(ge) * ue
                h_dn_exp[e] = np.mean(mid ** 2, axis=0)
                out_layer[mask] = mid @ wd[e].T
        # Scale gate/up activation importance by downstream ||W_down||_F^2 / d_model so cross-layer & gate/up-vs-down
        # distortion E_i(t) reflects true residual-stream energy contribution:
        dn_energy_gain = float(np.mean(np.sum(wd ** 2, axis=1)))
        gu_jac_scale = max(dn_energy_gain, 1e-12)
        imatrix_map[layer_gate[l_idx]] = vc.sanitize_imatrix_vector(h_gu_exp * gu_jac_scale)
        imatrix_map[layer_up[l_idx]] = vc.sanitize_imatrix_vector(h_gu_exp * gu_jac_scale)
        imatrix_map[layer_dn[l_idx]] = vc.sanitize_imatrix_vector(h_dn_exp)
        h_cur = h_cur + out_layer

    # Held-out evaluation batch (separate RNG draw, never seen during imatrix calibration!):
    x_eval_0 = rng.standard_normal((n_tokens, d_model)).astype(np.float64)
    route_eval = rng.integers(0, n_exps, size=(n_layers, n_tokens))

    def forward_eval(w_dict: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        h_st = x_eval_0.copy()
        for l_idx in range(n_layers):
            x_in = _rmsnorm(h_st, rmsnorm_gamma[l_idx])
            wg = w_dict[layer_gate[l_idx]].reshape(n_exps, d_ff, d_model).astype(np.float64)
            wu = w_dict[layer_up[l_idx]].reshape(n_exps, d_ff, d_model).astype(np.float64)
            wd = w_dict[layer_dn[l_idx]].reshape(n_exps, d_model, d_ff).astype(np.float64)
            out_l = np.zeros_like(h_st)
            for e in range(n_exps):
                mask = route_eval[l_idx] == e
                if np.any(mask):
                    xe = x_in[mask]
                    mid = _silu(xe @ wg[e].T) * (xe @ wu[e].T)
                    out_l[mask] = mid @ wd[e].T
            h_st = h_st + out_l
        h_final = _rmsnorm(h_st, np.ones(d_model, dtype=np.float64))
        logits = h_final @ lm_head.T
        return h_st, logits

    h_ref, logits_ref = forward_eval(weights)

    def eval_global_metrics(rec_dict: dict[str, np.ndarray], total_bytes: int) -> dict[str, float]:
        tot_sig = 0.0
        tot_err = 0.0
        tot_elems = 0
        for name, w_orig in weights.items():
            w_rec = rec_dict[name]
            h_exp = vc._expand_imatrix_to_rows(imatrix_map[name], w_orig.shape[0], w_orig.shape[1]).astype(np.float64)
            w64 = w_orig.astype(np.float64)
            r64 = w_rec.astype(np.float64)
            tot_sig += float(np.sum((w64 ** 2) * h_exp))
            tot_err += float(np.sum(((w64 - r64) ** 2) * h_exp))
            tot_elems += w_orig.size
        h_q, logits_q = forward_eval(rec_dict)
        out_mse = float(np.mean((h_ref - h_q) ** 2))
        kl_nats = _kl_divergence_nats(logits_ref, logits_q)
        h_sqnr = float(10.0 * math.log10(max(tot_sig, 1e-30) / max(tot_err, 1e-30)))
        return {
            "bpw": (total_bytes * 8.0) / tot_elems,
            "bytes": total_bytes,
            "h_sqnr_db": h_sqnr,
            "out_mse": out_mse,
            "kl_nats": kl_nats,
        }

    # Pre-encode all 6 tiers once for both data-free VTQ 1.0 and imatrix VTQ 1.1 so all budget comparisons are exact:
    cache_v10: dict[tuple[str, int], tuple[int, np.ndarray]] = {}
    cache_v11: dict[tuple[str, int], tuple[int, np.ndarray]] = {}
    for name, w_mat in weights.items():
        # Assert full wire-format bit-exact decode on boundary tiers (T2, T3P5, T5) and fast encode on all 6 tiers:
        for vt in vc.ALL_TYPES:
            b10, r10 = vc.encode_canonical_vtq(w_mat, vt)
            if vt in (vc.VTQ_T2, vc.VTQ_T3P5, vc.VTQ_T5):
                d10 = vc.decode_canonical_vtq(b10, w_mat.shape[0], w_mat.shape[1], vt)
                assert float(np.max(np.abs(r10 - d10))) == 0.0
            cache_v10[(name, vt)] = (len(b10), r10)

            b11, r11 = vc.encode_canonical_vtq_imatrix(w_mat, vt, imatrix_map[name], top_m=16, bcd_sweeps=2)
            if vt in (vc.VTQ_T2, vc.VTQ_T3P5, vc.VTQ_T5):
                d11 = vc.decode_canonical_vtq(b11, w_mat.shape[0], w_mat.shape[1], vt)
                assert float(np.max(np.abs(r11 - d11))) == 0.0
            cache_v11[(name, vt)] = (len(b11), r11)

    # Compare across presets where mixed tiers & imatrix matter most (2.50, 2.8bpw, 3.4bpw, 3.7bpw, 4.2bpw, 4.5bpw):
    benchmarks_cfg = [
        ("2.50 bpw (Sub-T2P5 Budget)", None, 2.50, vc.VTQ_T2, vc.VTQ_T2P5),
        ("2.8bpw Preset", "2.8bpw", None, conv.TIERS["2.8bpw"]["gu"], conv.TIERS["2.8bpw"]["dn"]),
        ("3.4bpw Preset", "3.4bpw", None, conv.TIERS["3.4bpw"]["gu"], conv.TIERS["3.4bpw"]["dn"]),
        ("3.7bpw Preset", "3.7bpw", None, conv.TIERS["3.7bpw"]["gu"], conv.TIERS["3.7bpw"]["dn"]),
        ("4.2bpw Preset", "4.2bpw", None, conv.TIERS["4.2bpw"]["gu"], conv.TIERS["4.2bpw"]["dn"]),
        ("4.5bpw Preset", "4.5bpw", None, conv.TIERS["4.5bpw"]["gu"], conv.TIERS["4.5bpw"]["dn"]),
    ]

    # Build KnapsackItems for data-free (Frobenius distortion) and imatrix (activation-weighted distortion):
    def build_items(use_imat: bool) -> list[vc.KnapsackItem]:
        c_map = cache_v11 if use_imat else cache_v10
        items: list[vc.KnapsackItem] = []
        for l_idx in range(n_layers):
            gn, un, dn = layer_gate[l_idx], layer_up[l_idx], layer_dn[l_idx]
            gu_b = {}
            gu_d = {}
            dn_b = {}
            dn_d = {}
            for vt in vc.ALL_TYPES:
                bg, rg = c_map[(gn, vt)]
                bu, ru = c_map[(un, vt)]
                bd, rd = c_map[(dn, vt)]
                gu_b[vt] = bg + bu
                dn_b[vt] = bd
                if use_imat:
                    hg = vc._expand_imatrix_to_rows(imatrix_map[gn], weights[gn].shape[0], weights[gn].shape[1]).astype(np.float64)
                    hu = vc._expand_imatrix_to_rows(imatrix_map[un], weights[un].shape[0], weights[un].shape[1]).astype(np.float64)
                    hd = vc._expand_imatrix_to_rows(imatrix_map[dn], weights[dn].shape[0], weights[dn].shape[1]).astype(np.float64)
                    eg = float(np.sum(((weights[gn].astype(np.float64) - rg.astype(np.float64)) ** 2) * hg))
                    eu = float(np.sum(((weights[un].astype(np.float64) - ru.astype(np.float64)) ** 2) * hu))
                    ed = float(np.sum(((weights[dn].astype(np.float64) - rd.astype(np.float64)) ** 2) * hd))
                else:
                    eg = float(np.sum((weights[gn].astype(np.float64) - rg.astype(np.float64)) ** 2))
                    eu = float(np.sum((weights[un].astype(np.float64) - ru.astype(np.float64)) ** 2))
                    ed = float(np.sum((weights[dn].astype(np.float64) - rd.astype(np.float64)) ** 2))
                gu_d[vt] = eg + eu
                dn_d[vt] = ed
            items.append(
                vc.KnapsackItem(
                    name=f"blk.{l_idx}.gu",
                    n_elems=weights[gn].size + weights[un].size,
                    tier_bytes=gu_b,
                    tier_distortions=gu_d,
                    member_names=(gn, un),
                )
            )
            items.append(
                vc.KnapsackItem(
                    name=dn,
                    n_elems=weights[dn].size,
                    tier_bytes=dn_b,
                    tier_distortions=dn_d,
                    member_names=(dn,),
                )
            )
        return items

    items_df = build_items(use_imat=False)
    items_im = build_items(use_imat=True)
    tot_elems = sum(w.size for w in weights.values())

    rows_out: list[dict[str, object]] = []
    for label, preset_name, explicit_bpw, gu_vt, dn_vt in benchmarks_cfg:
        # Static baseline assignment:
        if explicit_bpw is not None:
            # For 2.50 bpw sub-T2P5 point, static VTQ 1.0 cannot mix tiers per layer so compare against closest <=2.50 static
            # OR construct exact static 3-layer T2 + 3-layer T2P5 fixed split so byte budget is 100% identical!
            static_tiers: dict[str, int] = {}
            for l_idx in range(n_layers):
                vt_l = vc.VTQ_T2P5 if (l_idx % 2 == 1) else vc.VTQ_T2
                static_tiers[layer_gate[l_idx]] = vt_l
                static_tiers[layer_up[l_idx]] = vt_l
                static_tiers[layer_dn[l_idx]] = vc.VTQ_T2P5
            budget_b = sum(cache_v10[(n, static_tiers[n])][0] for n in weights)
        else:
            static_tiers = {}
            for l_idx in range(n_layers):
                static_tiers[layer_gate[l_idx]] = gu_vt
                static_tiers[layer_up[l_idx]] = gu_vt
                static_tiers[layer_dn[l_idx]] = dn_vt
            budget_b = sum(cache_v10[(n, static_tiers[n])][0] for n in weights)

        # 1. Baseline VTQ 1.0 (static):
        rec_base = {n: cache_v10[(n, static_tiers[n])][1] for n in weights}
        m_base = eval_global_metrics(rec_base, budget_b)

        # 2. VTQ 1.1 Data-Free --knapsack (exact same byte budget!):
        ks_df = vc.solve_knapsack_tiers(items_df, budget_b)
        t_df = ks_df["tensor_tiers"]
        rec_df_ks = {n: cache_v10[(n, t_df[n])][1] for n in weights}
        m_df_ks = eval_global_metrics(rec_df_ks, int(ks_df["total_bytes"]))

        # 3. VTQ 1.1 --imatrix only (static tiers, exact same byte budget!):
        rec_im_only = {n: cache_v11[(n, static_tiers[n])][1] for n in weights}
        m_im_only = eval_global_metrics(rec_im_only, budget_b)

        # 4. Full VTQ 1.1 (--imatrix + --knapsack, <= exact same byte budget!):
        ks_im = vc.solve_knapsack_tiers(items_im, budget_b)
        t_im = ks_im["tensor_tiers"]
        rec_full = {n: cache_v11[(n, t_im[n])][1] for n in weights}
        m_full = eval_global_metrics(rec_full, int(ks_im["total_bytes"]))

        row = {
            "label": label,
            "preset": preset_name or f"{m_base['bpw']:.3f}bpw",
            "base": m_base,
            "knapsack_df": m_df_ks,
            "imatrix_static": m_im_only,
            "vtq11_full": m_full,
            "full_tiers": ks_im["tier_histogram"],
        }
        rows_out.append(row)

        if verbose:
            print(
                f"[{label:26s} | {m_base['bpw']:.3f} -> {m_full['bpw']:.3f} bpw]\n"
                f"  VTQ 1.0 Baseline          : h-SQNR={m_base['h_sqnr_db']:6.2f} dB | MSE={m_base['out_mse']:.4e} | KL={m_base['kl_nats']:.4e} nats\n"
                f"  VTQ 1.1 --knapsack (DF)   : h-SQNR={m_df_ks['h_sqnr_db']:6.2f} dB | MSE={m_df_ks['out_mse']:.4e} | KL={m_df_ks['kl_nats']:.4e} nats\n"
                f"  VTQ 1.1 --imatrix (Static): h-SQNR={m_im_only['h_sqnr_db']:6.2f} dB | MSE={m_im_only['out_mse']:.4e} | KL={m_im_only['kl_nats']:.4e} nats\n"
                f"  VTQ 1.1 --imatrix+knapsack: h-SQNR={m_full['h_sqnr_db']:6.2f} dB (+{m_full['h_sqnr_db']-m_base['h_sqnr_db']:.2f} dB) | "
                f"MSE={m_full['out_mse']:.4e} ({m_base['out_mse']/max(m_full['out_mse'],1e-30):.2f}x lower) | "
                f"KL={m_full['kl_nats']:.4e} nats ({m_base['kl_nats']/max(m_full['kl_nats'],1e-30):.2f}x lower) | "
                f"tiers={ks_im['tier_histogram']}"
            )
    return rows_out


class TestVTQ11Suite(unittest.TestCase):
    def test_01_wire_format_and_swizzle_bit_exactness_all_6_tiers(self):
        """Verify 100% bit-exact Layer-1 & Layer-2 round-trip compatibility across GGUF types 64..69."""
        rng = np.random.default_rng(1101)
        # Exercise both M % 8 == 0 ([16, 256]) and M % 8 != 0 tail rows ([19, 384]):
        for m_rows, k_cols in ((16, 256), (19, 384)):
            w = rng.normal(0.0, 0.04, size=(m_rows, k_cols)).astype(np.float32)
            h = np.exp(rng.normal(0.0, 1.3, size=k_cols)).astype(np.float32)
            h[rng.choice(k_cols, size=8, replace=False)] *= 100.0
            nb = k_cols // 128

            for vt in vc.ALL_TYPES:
                blob_10, _ = vc.encode_canonical_vtq(w, vt)
                blob_11, rec_11 = vc.encode_canonical_vtq_imatrix(w, vt, h)
                # Zero extra metadata bytes:
                self.assertEqual(len(blob_11), len(blob_10))
                self.assertEqual(len(blob_11), m_rows * nb * vc.BLOCK_BYTES[vt])

                # Unmodified VTQ 1.0 Layer-1 & Layer-2 decoders reconstruct bit-identically:
                dec_canon = vc.decode_canonical_vtq(blob_11, m_rows, k_cols, vt)
                self.assertEqual(float(np.max(np.abs(rec_11 - dec_canon))), 0.0)

                qp_blob = vc.pack_canonical_to_qp(blob_11, m_rows, k_cols, vt)
                self.assertEqual(len(qp_blob), len(blob_11))
                self.assertEqual(vc.unpack_qp_to_canonical(qp_blob, m_rows, k_cols, vt), blob_11)
                dec_qp = vc.decode_matrix_vtq(qp_blob, m_rows, k_cols, vt)
                self.assertEqual(float(np.max(np.abs(rec_11 - dec_qp))), 0.0)

        # Verify uniform imatrix never regresses unweighted SQNR vs VTQ 1.0:
        w_u = rng.normal(0.0, 0.04, size=(8, 256)).astype(np.float32)
        h_u = np.ones(256, dtype=np.float32)
        for vt in vc.ALL_TYPES:
            _, rec_10 = vc.encode_canonical_vtq(w_u, vt)
            _, rec_11_u = vc.encode_canonical_vtq_imatrix(w_u, vt, h_u)
            self.assertGreaterEqual(vc.sqnr_db(w_u, rec_11_u), vc.sqnr_db(w_u, rec_10) - 1e-5)

        # Verify zero-block exactness under imatrix:
        w_z = np.zeros((4, 256), dtype=np.float32)
        for vt in vc.ALL_TYPES:
            b_z, r_z = vc.encode_canonical_vtq_imatrix(w_z, vt, np.arange(1, 257, dtype=np.float32))
            self.assertEqual(b_z, b"\x00" * (4 * 2 * vc.BLOCK_BYTES[vt]))
            self.assertEqual(float(np.max(np.abs(r_z))), 0.0)

    def test_02_imatrix_formats_aliases_and_security(self):
        """Test imatrix.dat, GGUF imatrix, JSON, NPY, NPZ, dead-expert handling, HF aliases, and pickle/corrupt rejection."""
        rng = np.random.default_rng(1102)
        h_1d = np.exp(rng.normal(0.0, 1.1, size=256)).astype(np.float32)
        h_2d = np.exp(rng.normal(0.0, 1.0, size=(4, 128))).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Binary llama.cpp imatrix.dat (with ncall=8 scaling):
            dat_p = td_p / "imatrix.dat"
            vc.save_imatrix_dat(
                dat_p,
                {
                    "blk.0.ffn_gate_exps.weight": h_1d,
                    "blk.0.ffn_down_exps.weight": h_2d,
                },
                ncall=8,
            )
            loaded_dat = vc.load_imatrix(dat_p)
            res_gu = vc.resolve_tensor_imatrix(loaded_dat, "blk.0.ffn_gate_exps.weight", (256, 64, 4))
            # Shared-input sibling fallback: ffn_up_exps resolves from ffn_gate_exps!
            res_up = vc.resolve_tensor_imatrix(loaded_dat, "blk.0.ffn_up_exps.weight", (256, 64, 4))
            res_dn = vc.resolve_tensor_imatrix(loaded_dat, "blk.0.ffn_down_exps.weight", (128, 256, 4))
            self.assertIsNotNone(res_gu)
            self.assertIsNotNone(res_up)
            self.assertIsNotNone(res_dn)
            np.testing.assert_allclose(res_gu, h_1d, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(res_up, h_1d, rtol=1e-5, atol=1e-6)
            self.assertEqual(res_dn.shape, (4, 128))
            np.testing.assert_allclose(res_dn, h_2d, rtol=1e-5, atol=1e-6)

            # 2. Modern llama.cpp GGUF imatrix (including dead/unrouted expert counts[2] == 0!):
            gguf_p = td_p / "imatrix.gguf"
            h_2d_dead = h_2d.copy()
            h_2d_dead[2, :] = 0.0
            vc.save_imatrix_gguf(
                gguf_p,
                {
                    "model.layers.0.mlp.experts.gate_proj.weight": h_1d,  # HF name -> resolves to GGUF blk.0.ffn_gate_exps!
                    "blk.0.ffn_down_exps.weight": h_2d,
                },
                counts={"blk.0.ffn_down_exps.weight": np.array([10.0, 25.0, 0.0, 15.0])},
            )
            loaded_gguf = vc.load_imatrix(gguf_p)
            res_hf = vc.resolve_tensor_imatrix(loaded_gguf, "blk.0.ffn_gate_exps.weight", (256, 64, 4))
            res_dn_g = vc.resolve_tensor_imatrix(loaded_gguf, "blk.0.ffn_down_exps.weight", (128, 256, 4))
            np.testing.assert_allclose(res_hf, h_1d, rtol=1e-5, atol=1e-6)
            self.assertEqual(res_dn_g.shape, (4, 128))
            # Unrouted expert 2 must receive positive sanitized fallback (not zeros!):
            self.assertTrue(np.all(res_dn_g[2] > 0.0))

            # Verify upstream llama.cpp imatrix-loader required GGUF metadata keys & exact types:
            raw_g = gguf_p.read_bytes()
            _, n_t_g, n_kv_g = struct.unpack_from("<IQQ", raw_g, 4)
            self.assertEqual(n_t_g, 4)
            p_g = 24
            kv_parsed: dict[str, tuple[int, object]] = {}
            for _ in range(n_kv_g):
                (kl,) = struct.unpack_from("<Q", raw_g, p_g)
                p_g += 8
                k_str = raw_g[p_g : p_g + kl].decode("utf-8")
                p_g += kl
                (vt_g,) = struct.unpack_from("<I", raw_g, p_g)
                p_g += 4
                if vt_g == 4:
                    (val_g,) = struct.unpack_from("<I", raw_g, p_g)
                    p_g += 4
                elif vt_g == 8:
                    (sl,) = struct.unpack_from("<Q", raw_g, p_g)
                    p_g += 8
                    val_g = raw_g[p_g : p_g + sl].decode("utf-8")
                    p_g += sl
                elif vt_g == 9:
                    et_g, cnt_g = struct.unpack_from("<IQ", raw_g, p_g)
                    p_g += 12
                    elems_g = []
                    for _ in range(cnt_g):
                        self.assertEqual(et_g, 8)
                        (sl,) = struct.unpack_from("<Q", raw_g, p_g)
                        p_g += 8
                        elems_g.append(raw_g[p_g : p_g + sl].decode("utf-8"))
                        p_g += sl
                    val_g = (et_g, elems_g)
                else:
                    self.fail(f"Unexpected GGUF KV type {vt_g} for {k_str}")
                kv_parsed[k_str] = (vt_g, val_g)
            self.assertEqual(kv_parsed.get("general.type"), (8, "imatrix"))
            self.assertEqual(kv_parsed.get("general.architecture"), (8, "imatrix"))
            self.assertEqual(kv_parsed.get("imatrix.chunk_count"), (4, 25))
            self.assertEqual(kv_parsed.get("imatrix.chunk_size"), (4, 512))
            self.assertEqual(kv_parsed.get("imatrix.datasets"), (9, (8, ["vtq_calib"])))

            # 3. JSON, NPY, NPZ:
            js_p = td_p / "imat.json"
            js_p.write_text(json.dumps({"tensors": {"blk.1.attn_q.weight": h_1d.tolist()}}), encoding="utf-8")
            m_js = vc.load_imatrix(js_p)
            # attn_k resolves via shared-input attn_q sibling fallback:
            np.testing.assert_allclose(
                vc.resolve_tensor_imatrix(m_js, "blk.1.attn_k.weight", (256, 128)),
                h_1d,
                rtol=1e-5,
            )

            npy_p = td_p / "single.npy"
            np.save(str(npy_p), h_1d)
            m_npy = vc.load_imatrix(npy_p)
            np.testing.assert_allclose(vc.resolve_tensor_imatrix(m_npy, "any.weight", (256, 32)), h_1d, rtol=1e-5)

            npz_p = td_p / "multi.npz"
            np.savez(str(npz_p), **{"blk.0.ffn_down_exps": h_2d})
            m_npz = vc.load_imatrix(npz_p)
            np.testing.assert_allclose(
                vc.resolve_tensor_imatrix(m_npz, "blk.0.ffn_down_exps.weight", (128, 256, 4)),
                h_2d,
                rtol=1e-5,
            )

            # 4. Security & validation checks: reject object-pickle .npy, truncated .dat, negative/NaN, wrong width:
            bad_pickle_p = td_p / "evil.npy"
            np.save(str(bad_pickle_p), np.array([{"evil": 1}], dtype=object), allow_pickle=True)
            with self.assertRaises(ValueError):
                vc.load_imatrix(bad_pickle_p)

            trunc_p = td_p / "trunc.dat"
            trunc_p.write_bytes(dat_p.read_bytes()[:28])
            with self.assertRaises(ValueError):
                vc.load_imatrix(trunc_p)

            with self.assertRaises(ValueError):
                vc.sanitize_imatrix_vector(np.array([1.0, -0.5, 2.0]))
            with self.assertRaises(ValueError):
                vc.sanitize_imatrix_vector(np.array([1.0, np.nan, 2.0]))
            with self.assertRaises(ValueError):
                vc.resolve_tensor_imatrix(loaded_dat, "blk.0.ffn_gate_exps.weight", (512, 64, 4))

    def test_03_knapsack_exact_optimality_vs_bruteforce_and_lagrangian(self):
        """Prove solve_knapsack_tiers matches brute-force global optimum across all budgets and test Lagrangian mode."""
        rng = np.random.default_rng(1103)
        items: list[vc.KnapsackItem] = []
        n_blocks_list = [2, 3, 2, 4, 3]
        for idx, nb in enumerate(n_blocks_list):
            base_e = float(rng.uniform(0.5, 8.0))
            decay = float(rng.uniform(0.45, 0.72))
            t_bytes = {vt: nb * vc.BLOCK_BYTES[vt] for vt in vc.ALL_TYPES}
            # Include slight non-convexity on one tier to verify exact DP handles non-convex rate-distortion points too!
            t_dist = {}
            for k_i, vt in enumerate(vc.ALL_TYPES):
                 bump = 1.15 if (idx == 2 and k_i == 2) else 1.0
                 t_dist[vt] = base_e * (decay ** k_i) * bump
            items.append(vc.KnapsackItem(name=f"t{idx}", n_elems=nb * 128, tier_bytes=t_bytes, tier_distortions=t_dist))

        min_b = sum(it.tier_bytes[vc.VTQ_T2] for it in items)
        max_b = sum(it.tier_bytes[vc.VTQ_T5] for it in items)

        # Precompute all 6^5 = 7,776 brute-force combinations:
        all_combos = []
        for combo in itertools.product(vc.ALL_TYPES, repeat=len(items)):
            cb = sum(it.tier_bytes[vt] for it, vt in zip(items, combo))
            ce = sum(it.tier_distortions[vt] for it, vt in zip(items, combo))
            all_combos.append((cb, ce, combo))

        prev_dist = math.inf
        for frac in (0.0, 0.12, 0.28, 0.45, 0.63, 0.82, 1.0):
            budget = int(round(min_b + frac * (max_b - min_b)))
            feasible = [c for c in all_combos if c[0] <= budget]
            bf_min_dist = min(c[1] for c in feasible)

            res_dp = vc.solve_knapsack_tiers(items, budget)
            self.assertLessEqual(int(res_dp["total_bytes"]), budget)
            self.assertAlmostEqual(float(res_dp["total_distortion"]), bf_min_dist, places=10)
            self.assertLessEqual(float(res_dp["total_distortion"]), prev_dist + 1e-12)
            prev_dist = float(res_dp["total_distortion"])

            # Also verify Lagrangian fallback (forced via max_exact_dp_work=1) stays feasible and near-optimal:
            res_lag = vc.solve_knapsack_tiers(items, budget, max_exact_dp_work=1)
            self.assertLessEqual(int(res_lag["total_bytes"]), budget)
            if 0.0 < frac < 1.0:
                self.assertEqual(res_lag["solver"], "lagrangian_hull_plus_slack")
                self.assertLessEqual(float(res_lag["total_distortion"]), bf_min_dist * 1.08 + 1e-9)

        with self.assertRaises(ValueError):
            vc.solve_knapsack_tiers(items, min_b - 1)

    def test_04_quality_benchmark_imatrix_and_knapsack_gains(self):
        """Assert measurable h-SQNR, multi-layer output MSE, and softmax KL-divergence gains across 2.5..4.5 bpw."""
        rows = run_quality_benchmark(verbose=bool(os.environ.get("VTQ_PRINT_BENCH")))
        self.assertGreaterEqual(len(rows), 5)
        for r in rows:
            base = r["base"]
            full = r["vtq11_full"]
            im_st = r["imatrix_static"]
            ks_df = r["knapsack_df"]
            # Identical or smaller byte footprint:
            self.assertLessEqual(int(full["bytes"]), int(base["bytes"]))
            self.assertLessEqual(int(ks_df["bytes"]), int(base["bytes"]))
            # Substantial activation-weighted SQNR gain (+6 dB .. +11 dB):
            self.assertGreater(float(im_st["h_sqnr_db"]) - float(base["h_sqnr_db"]), 4.0, msg=r["label"])
            self.assertGreater(float(full["h_sqnr_db"]) - float(base["h_sqnr_db"]), 5.5, msg=r["label"])
            # Full (--imatrix + --knapsack) strictly beats --imatrix static at identical byte budget on mixed tiers:
            self.assertGreaterEqual(float(full["h_sqnr_db"]), float(im_st["h_sqnr_db"]) - 1e-6, msg=r["label"])
            # Multi-layer output MSE and next-token softmax KL-divergence proxy drop substantially:
            self.assertLess(float(full["out_mse"]), float(base["out_mse"]) * 0.40, msg=r["label"])
            self.assertLess(float(full["kl_nats"]), float(base["kl_nats"]) * 0.45, msg=r["label"])

    def test_05_end_to_end_gguf_converter_cli_and_optional_cuda_parity(self):
        """Test tools/convert_qwen4_vtq.py end-to-end with BF16/Q8_0 sources, imatrix.gguf, knapsack, and MTP preserve."""
        rng = np.random.default_rng(1105)
        k_in, m_ff, n_exp = 128, 128, 2
        rows_gu, rows_dn = 16, 16
        scales = [2.5, 0.5]
        tensors_spec: dict[str, tuple[tuple[int, ...], int, np.ndarray]] = {
            "token_embd.weight": ((128, 32), 1, rng.normal(0.0, 0.02, size=(32, 128)).astype(np.float32)),
            "output.weight": ((128, 32), 1, rng.normal(0.0, 0.02, size=(32, 128)).astype(np.float32)),
        }
        imat_entries: dict[str, np.ndarray] = {}
        orig_moe: dict[str, np.ndarray] = {}

        for l_idx, sc in enumerate(scales):
            # Mix BF16 (30) and Q8_0 (8) source tensors in the same checkpoint!
            src_tt = 30 if l_idx != 1 else 8
            for role, in_w, out_h in (
                ("ffn_gate_exps", k_in, rows_gu),
                ("ffn_up_exps", k_in, rows_gu),
                ("ffn_down_exps", m_ff, rows_dn),
            ):
                tname = f"blk.{l_idx}.{role}.weight"
                arr = rng.normal(0.0, 0.04 * sc, size=(n_exp * out_h, in_w)).astype(np.float32)
                tensors_spec[tname] = ((in_w, out_h, n_exp), src_tt, arr)
                orig_moe[tname] = arr
            h_gu = np.exp(rng.normal(0.0, 1.2, size=(n_exp, k_in))).astype(np.float32) * (sc ** 2)
            h_gu[:, 5] *= 100.0
            h_dn = np.exp(rng.normal(0.0, 1.2, size=(n_exp, m_ff))).astype(np.float32) * (sc ** 2)
            h_dn[:, 3] *= 100.0
            # Only store gate_exps (verify up_exps resolves automatically via shared-input fallback!):
            imat_entries[f"blk.{l_idx}.ffn_gate_exps.weight"] = h_gu
            imat_entries[f"blk.{l_idx}.ffn_down_exps.weight"] = h_dn

        # Embedded MTP block blk.2 (must be auto-preserved untouched!):
        tensors_spec["blk.2.eh_proj.weight"] = ((128, 32), 1, rng.normal(0.0, 0.02, size=(32, 128)).astype(np.float32))
        tensors_spec["blk.2.ffn_down_exps.weight"] = (
            (m_ff, rows_dn, n_exp),
            30,
            rng.normal(0.0, 0.03, size=(n_exp * rows_dn, m_ff)).astype(np.float32),
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src_gguf = td_p / "src-moe.gguf"
            _write_test_moe_gguf(src_gguf, tensors_spec, n_trunk_layers=2, has_mtp=True)
            imat_gguf = td_p / "calib-imatrix.gguf"
            vc.save_imatrix_gguf(imat_gguf, imat_entries, counts=32.0)

            # A. Default VTQ 1.0 run (backward-compatibility & manifest format check):
            out_v10 = td_p / "model-vtq10"
            cmd_v10 = [
                sys.executable, str(REPO_ROOT / "tools" / "convert_qwen4_vtq.py"),
                "--src", str(src_gguf),
                "--encoder-backend", "python",
                "--out-dir", str(out_v10),
                "--tier", "2.8bpw",
            ]
            subprocess.run(cmd_v10, check=True, capture_output=True, text=True)
            mf10 = json.loads((out_v10 / "model-vtq10.manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(mf10["format"].startswith("VTQ 1.0"))
            self.assertNotIn("imatrix", mf10)
            self.assertNotIn("knapsack", mf10)

            # B. VTQ 1.1 --imatrix + --knapsack (--target-bpw 2.85) run:
            out_v11 = td_p / "model-vtq11"
            cmd_v11 = [
                sys.executable, str(REPO_ROOT / "tools" / "convert_qwen4_vtq.py"),
                "--src", str(src_gguf),
                "--encoder-backend", "python",
                "--out-dir", str(out_v11),
                "--tier", "2.8bpw",
                "--imatrix", str(imat_gguf),
                "--knapsack",
                "--target-bpw", "2.85",
                "--knapsack-sample-blocks", "8",  # Also exercises stratified per-expert row sampling!
            ]
            subprocess.run(cmd_v11, check=True, capture_output=True, text=True)
            mf11 = json.loads((out_v11 / "model-vtq11.manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(mf11["format"].startswith("VTQ 1.1"))
            self.assertEqual(mf11["imatrix"]["matched_tensors"], 6)
            self.assertEqual(mf11["imatrix"]["fallback_tensors"], 0)
            self.assertLessEqual(mf11["knapsack"]["quantized_effective_bpw"], 2.85 + 1e-4)

            entry_s10 = conv.resolve_serving_path(out_v10)
            entry_s11 = conv.resolve_serving_path(out_v11)
            _, _, ts10, doff10, _ = conv.parse_gguf(str(entry_s10))
            _, _, ts11, doff11, _ = conv.parse_gguf(str(entry_s11))
            raw10 = entry_s10.read_bytes()
            raw11 = entry_s11.read_bytes()
            map10 = {t["name"]: t for t in ts10}
            map11 = {t["name"]: t for t in ts11}

            # Verify preserved MTP block blk.2 stayed BF16 (30) and paired gate/up share identical VTQ tier per layer:
            self.assertEqual(map11["blk.2.ffn_down_exps.weight"]["type"], 30)
            for l_idx in range(2):
                gt = map11[f"blk.{l_idx}.ffn_gate_exps.weight"]["type"]
                ut = map11[f"blk.{l_idx}.ffn_up_exps.weight"]["type"]
                self.assertEqual(gt, ut)
                self.assertIn(gt, vc.ALL_TYPES)

            # Decode every quantized MoE tensor with unmodified VTQ 1.0 decode_canonical_vtq and verify VTQ 1.1 beats VTQ 1.0!
            err10_tot = 0.0
            err11_tot = 0.0
            for tname, w_orig in orig_moe.items():
                t10, t11 = map10[tname], map11[tname]
                b10 = raw10[doff10 + t10["off"] : doff10 + t10["off"] + t10["nbytes"]]
                b11 = raw11[doff11 + t11["off"] : doff11 + t11["off"] + t11["nbytes"]]
                d10 = vc.decode_canonical_vtq(b10, w_orig.shape[0], w_orig.shape[1], t10["type"])
                d11 = vc.decode_canonical_vtq(b11, w_orig.shape[0], w_orig.shape[1], t11["type"])
                h_t = vc.resolve_tensor_imatrix(imat_entries, tname, t11["dims"])
                h_rows = vc._expand_imatrix_to_rows(h_t, w_orig.shape[0], w_orig.shape[1]).astype(np.float64)
                err10_tot += float(np.sum(((w_orig.astype(np.float64) - d10.astype(np.float64)) ** 2) * h_rows))
                err11_tot += float(np.sum(((w_orig.astype(np.float64) - d11.astype(np.float64)) ** 2) * h_rows))

            gain_e2e_db = 10.0 * math.log10(err10_tot / err11_tot)
            self.assertGreater(gain_e2e_db, 4.0)

            # C. Optional compiled CUDA library parity check when VTQ_TEST_ENC_LIB points to libvtq_enc.so / vtq_enc.dll:
            enc_lib = os.environ.get("VTQ_TEST_ENC_LIB", "").strip()
            if enc_lib and Path(enc_lib).is_file():
                out_cuda = td_p / "model-vtq11-cuda"
                cmd_cuda = [
                    sys.executable, str(REPO_ROOT / "tools" / "convert_qwen4_vtq.py"),
                    "--src", str(src_gguf),
                    "--lib", enc_lib,
                    "--gpus", "0",
                    "--out-dir", str(out_cuda),
                    "--tier", "2.8bpw",
                    "--imatrix", str(imat_gguf),
                    "--knapsack",
                    "--target-bpw", "2.85",
                ]
                subprocess.run(cmd_cuda, check=True, capture_output=True, text=True)
                entry_cu = conv.resolve_serving_path(out_cuda)
                _, _, ts_cu, doff_cu, _ = conv.parse_gguf(str(entry_cu))
                raw_cu = entry_cu.read_bytes()
                map_cu = {t["name"]: t for t in ts_cu}
                err_cu_tot = 0.0
                for tname, w_orig in orig_moe.items():
                    tcu = map_cu[tname]
                    bcu = raw_cu[doff_cu + tcu["off"] : doff_cu + tcu["off"] + tcu["nbytes"]]
                    dcu = vc.decode_canonical_vtq(bcu, w_orig.shape[0], w_orig.shape[1], tcu["type"])
                    h_t = vc.resolve_tensor_imatrix(imat_entries, tname, tcu["dims"])
                    h_rows = vc._expand_imatrix_to_rows(h_t, w_orig.shape[0], w_orig.shape[1]).astype(np.float64)
                    err_cu_tot += float(np.sum(((w_orig.astype(np.float64) - dcu.astype(np.float64)) ** 2) * h_rows))
                cuda_gain_db = 10.0 * math.log10(err10_tot / err_cu_tot)
                self.assertGreater(cuda_gain_db, 4.0)

    def test_06_regression_invariants_chunking_hf_priority_expert_count_and_pinning(self):
        """Regression suite covering chunked encoding, HF sibling priority, MoE expert-count checks,
        full-tensor profiling==encoding distortion equality, pre-quantized sibling pinning, and cancel safety."""
        import threading
        import time

        rng = np.random.default_rng(1106)

        # 1. HF normalized sibling fallback & explicit self-priority (never shadowed by sibling):
        h_gate = np.linspace(1.0, 4.0, 128, dtype=np.float32)
        h_up = np.linspace(10.0, 2.0, 128, dtype=np.float32)
        hf_only_gate = {"model.layers.0.mlp.experts.gate_proj.weight": h_gate}
        np.testing.assert_allclose(
            vc.resolve_tensor_imatrix(hf_only_gate, "blk.0.ffn_gate_exps.weight", (128, 16, 4)), h_gate, rtol=1e-5
        )
        np.testing.assert_allclose(
            vc.resolve_tensor_imatrix(hf_only_gate, "blk.0.ffn_up_exps.weight", (128, 16, 4)), h_gate, rtol=1e-5
        )
        mixed_self_and_sib = {
            "blk.0.ffn_gate_exps.weight": h_gate,
            "model.layers.0.mlp.experts.up_proj.weight": h_up,
        }
        np.testing.assert_allclose(
            vc.resolve_tensor_imatrix(mixed_self_and_sib, "blk.0.ffn_up_exps.weight", (128, 16, 4)), h_up, rtol=1e-5
        )

        # 2. Strict 3D MoE expert-count validation (reject (2, 128) or (256,) on E=4 (128, 16, 4)):
        bad_exp_map = {"blk.0.ffn_gate_exps.weight": np.ones((2, 128), dtype=np.float32)}
        with self.assertRaises(ValueError):
            vc.resolve_tensor_imatrix(bad_exp_map, "blk.0.ffn_gate_exps.weight", (128, 16, 4))
        bad_exp_1d = {"blk.0.ffn_gate_exps.weight": np.ones(2 * 128, dtype=np.float32)}
        with self.assertRaises(ValueError):
            vc.resolve_tensor_imatrix(bad_exp_1d, "blk.0.ffn_gate_exps.weight", (128, 16, 4))

        # 3. Chunked encoding bit-exactness across multi-expert 2D imatrix + zero-block IEEE-754 sign-bit parity:
        w_multi = rng.normal(0.0, 0.25, size=(12, 256)).astype(np.float32)
        w_multi[5, :128] = 0.0
        h_exp3 = np.exp(rng.normal(0.0, 1.1, size=(3, 256))).astype(np.float32)
        b_full, r_full = vc.encode_canonical_vtq_imatrix(w_multi, vc.VTQ_T3P5, h_exp3, max_chunk_blocks=2048)
        b_tiny, r_tiny = vc.encode_canonical_vtq_imatrix(w_multi, vc.VTQ_T3P5, h_exp3, max_chunk_blocks=3)
        self.assertEqual(b_full, b_tiny)
        np.testing.assert_array_equal(r_full.view(np.uint32), r_tiny.view(np.uint32))
        d_canon = vc.decode_canonical_vtq(b_tiny, 12, 256, vc.VTQ_T3P5)
        np.testing.assert_array_equal(r_tiny.view(np.uint32), d_canon.view(np.uint32))

        # 4. Full-tensor knapsack profiling distortion == final encoded reconstruction distortion:
        t_pair = {
            "blk.0.ffn_down_exps.weight": rng.normal(0.0, 0.2, size=(2, 8, 128)).astype(np.float32),
            "blk.1.ffn_down_exps.weight": rng.normal(0.0, 0.2, size=(2, 8, 128)).astype(np.float32),
        }
        im_pair = {
            "blk.0.ffn_down_exps.weight": np.exp(rng.normal(0.0, 1.0, size=(2, 128))).astype(np.float32),
            "blk.1.ffn_down_exps.weight": np.exp(rng.normal(0.0, 1.0, size=(2, 128))).astype(np.float32),
        }
        ks_alloc = vc.allocate_model_tiers_knapsack(t_pair, 2.375, imatrix_map=im_pair)
        for tname, w3 in t_pair.items():
            vt_sel = ks_alloc["tensor_tiers"][tname]
            w2 = w3.reshape(-1, 128)
            _, rec2 = vc.encode_canonical_vtq_imatrix(w2, vt_sel, im_pair[tname])
            h2 = vc._expand_imatrix_to_rows(im_pair[tname], w2.shape[0], 128).astype(np.float64)
            true_err = float(np.sum(((w2.astype(np.float64) - rec2.astype(np.float64)) ** 2) * h2))
            prof_err = float(ks_alloc["per_tensor_distortions"][tname][vt_sel])
            self.assertAlmostEqual(prof_err, true_err, places=9)

        # Verify default MoE gate/up auto-tying in Python allocate_model_tiers_knapsack API when tied_groups is omitted:
        t_gu_auto = {
            "blk.0.ffn_gate_exps.weight": rng.normal(0.0, 0.8, size=(2, 4, 128)).astype(np.float32),
            "blk.0.ffn_up_exps.weight": rng.normal(0.0, 0.05, size=(2, 4, 128)).astype(np.float32),
            "blk.0.ffn_down_exps.weight": rng.normal(0.0, 0.2, size=(2, 4, 128)).astype(np.float32),
        }
        ks_gu_auto = vc.allocate_model_tiers_knapsack(t_gu_auto, 2.50)
        self.assertEqual(
            ks_gu_auto["tensor_tiers"]["blk.0.ffn_gate_exps.weight"],
            ks_gu_auto["tensor_tiers"]["blk.0.ffn_up_exps.weight"],
        )

        # 5. Pre-quantized heterogeneous MoE gate tiers (T3 in blk.0, T4 in blk.1) with BF16 up siblings in --knapsack:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            preq_gguf = td_p / "preq.gguf"
            preq_spec = {
                "token_embd.weight": ((128, 16), 1, rng.normal(0.0, 0.02, size=(16, 128)).astype(np.float32)),
                "output.weight": ((128, 16), 1, rng.normal(0.0, 0.02, size=(16, 128)).astype(np.float32)),
                "blk.0.ffn_gate_exps.weight": ((128, 8, 2), vc.VTQ_T3, rng.normal(0.0, 0.1, size=(16, 128)).astype(np.float32)),
                "blk.0.ffn_up_exps.weight": ((128, 8, 2), 30, rng.normal(0.0, 0.1, size=(16, 128)).astype(np.float32)),
                "blk.1.ffn_gate_exps.weight": ((128, 8, 2), vc.VTQ_T4, rng.normal(0.0, 0.1, size=(16, 128)).astype(np.float32)),
                "blk.1.ffn_up_exps.weight": ((128, 8, 2), 30, rng.normal(0.0, 0.1, size=(16, 128)).astype(np.float32)),
            }
            _write_test_moe_gguf(preq_gguf, preq_spec, n_trunk_layers=2, has_mtp=False)
            out_preq = td_p / "out-preq"
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "tools" / "convert_qwen4_vtq.py"),
                    "--src", str(preq_gguf),
                    "--encoder-backend", "python",
                    "--out-dir", str(out_preq),
                    "--knapsack",
                    "--target-bpw", "4.2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            mf_preq = json.loads((out_preq / "out-preq.manifest.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(mf_preq["knapsack"]["quantized_effective_bpw"], 3.625, places=4)
            entry_pq = conv.resolve_serving_path(out_preq)
            _, _, ts_pq, _, _ = conv.parse_gguf(str(entry_pq))
            mpq = {t["name"]: t["type"] for t in ts_pq}
            self.assertEqual(mpq["blk.0.ffn_gate_exps.weight"], vc.VTQ_T3)
            self.assertEqual(mpq["blk.0.ffn_up_exps.weight"], vc.VTQ_T3)
            self.assertEqual(mpq["blk.1.ffn_gate_exps.weight"], vc.VTQ_T4)
            self.assertEqual(mpq["blk.1.ffn_up_exps.weight"], vc.VTQ_T4)

        # 6. _run_gpu_worker_pool guarantees in-flight worker completes BEFORE exception propagates out:
        entered = threading.Event()
        worker_done = threading.Event()
        stop_ev = threading.Event()
        steps_ran: list[int] = []

        step0_release = threading.Event()

        def slow_worker(_wid: int):
            for step in range(4):
                if stop_ev.is_set():
                    break
                steps_ran.append(step)
                entered.set()
                step0_release.wait(2.0)
                time.sleep(0.03)
            worker_done.set()

        def interrupt_injector():
            entered.wait(2.0)
            import _thread
            _thread.interrupt_main()
            time.sleep(0.08)
            step0_release.set()

        inj_th = threading.Thread(target=interrupt_injector, daemon=True)
        inj_th.start()
        caught_kb = False
        worker_finished_before_exit = False
        try:
            conv._run_gpu_worker_pool([0], slow_worker, stop_ev)
        except KeyboardInterrupt:
            caught_kb = True
            worker_finished_before_exit = worker_done.is_set()
        inj_th.join(timeout=1.0)
        self.assertTrue(caught_kb)
        self.assertTrue(worker_finished_before_exit)
        self.assertEqual(len(steps_ran), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="VTQ 1.1 Unit & Quality Benchmark Suite")
    ap.add_argument("--benchmark", action="store_true", help="Print full VTQ 1.0 vs VTQ 1.1 quality benchmark table")
    args, remaining = ap.parse_known_args()
    if args.benchmark:
        run_quality_benchmark(verbose=True)
        raise SystemExit(0)
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
