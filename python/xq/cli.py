# xq/python/xq/cli.py
"""Command-line entry point for XQ v2.2 (`python -m xq`)."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np

from .codecs import TRELLIS_TIERS, TXQ_TIERS, dump_cross_lang_vectors, run_self_test
from .manifest import XQManifest, XQTensorEntry
from .forge import (
    DENSE_RECIPES,
    E2EHealConfig,
    LayerCandidate,
    allocate_mixed_precision_budget,
    compute_input_hessian,
    compute_ldl_curvature,
    compute_safe_pow2_prescale,
    gptaq_layer_solve,
    heal_block_scales_joint_hessian,
    heal_row_scales_hessian,
    heal_row_scales_kl_logits,
    heal_row_scales_mse,
    quantize_hf_dense_model,
    quantize_hf_moe_streaming,
)
from .recommend import (
    MODEL_PRESETS,
    SILICON_ATLAS_40GPU,
    format_recommendation,
    recommend_recipe,
)


def _run_forge_self_test() -> None:
    rng = np.random.default_rng(999)
    N, K, M = 1024, 128, 32
    # Correlated activations (realistic LLM hidden states) + upstream quantization drift:
    A_mix = rng.standard_normal((K, K)).astype(np.float32) * (1.0 / np.sqrt(K))
    Xt = rng.standard_normal((N, K)).astype(np.float32) @ A_mix
    Xs = Xt * 0.94 + 0.08 * rng.standard_normal((N, K)).astype(np.float32)
    W = rng.standard_normal((M, K)).astype(np.float32)

    H = compute_input_hessian(Xs)
    _, D = compute_ldl_curvature(H)
    assert D.shape == (K,) and np.all(D > 0)

    def simple_q3(blk_w: np.ndarray, _curv: np.ndarray) -> np.ndarray:
        amax = np.max(np.abs(blk_w), axis=1, keepdims=True) + 1e-30
        d = amax / 3.5
        return np.clip(np.rint(blk_w / d), -4, 3) * d

    Wq_plain = simple_q3(W, D)
    Y_t = Xt @ W.T
    sq_plain = 10.0 * float(np.log10(np.sum(Y_t ** 2) / (np.sum((Y_t - Xs @ Wq_plain.T) ** 2) + 1e-30)))
    Wq_gptaq, sq_gptaq = gptaq_layer_solve(W, Xt, Xs, simple_q3, block_size=64)
    assert sq_gptaq > sq_plain, f"GPTAQ failed to improve: {sq_gptaq:.2f} <= {sq_plain:.2f}"
    Wq_ao, sq_ao = gptaq_layer_solve(W, Xt, Xs, simple_q3, block_size=16, actorder=True)
    assert np.all(np.isfinite(Wq_ao)) and sq_ao > sq_plain, f"ActOrder GPTAQ failed: {sq_ao:.2f} <= {sq_plain:.2f}"

    gains, sq_b, sq_a = heal_row_scales_mse(W, Wq_gptaq, Xs)
    assert sq_a >= sq_b - 1e-5, f"MSE healing regressed: {sq_a:.2f} < {sq_b:.2f}"

    # Verify XQ-Forge v2.2 +0 B Exact Closed-Form Hessian Row-Scale Re-Solve (for TXQ & RowF32):
    rs0 = np.ones((M,), dtype=np.float32) * 0.25
    Qi_mock = np.rint(W / 0.25).astype(np.float32)
    Q_before = Qi_mock * 0.25
    Q_rsh, rs_h = heal_row_scales_hessian(Qi_mock, W, H, rs0)
    err_rb = float(np.sum(((W - Q_before) @ H) * (W - Q_before)))
    err_ra = float(np.sum(((W - Q_rsh) @ H) * (W - Q_rsh)))
    assert np.all(np.isfinite(rs_h)) and err_ra <= err_rb + 1e-6, f"Row-scale Hessian solve failed: {err_ra} > {err_rb}"

    # Verify XQ-Forge v2 +0 B Joint All-Block-Scale Exact Hessian Re-Solve (nb=2 blocks of 64 cols):
    d0 = np.ones((M, 2), dtype=np.float32) * 0.25
    Q_jnt, d_jnt = heal_block_scales_joint_hessian(Qi_mock, W, H, d0, block_size=64)
    err_b = err_rb
    err_a = float(np.sum(((W - Q_jnt) @ H) * (W - Q_jnt)))
    assert np.all(np.isfinite(d_jnt)) and err_a <= err_b * 1.005, f"Joint block-scale solve failed: {err_a} > {err_b}"

    z_t = rng.standard_normal((64, 32)).astype(np.float32) * 2.0
    z_s = z_t * rng.uniform(0.85, 1.15, size=(1, 32)).astype(np.float32) + 0.15 * rng.standard_normal((64, 32)).astype(np.float32)
    _, kl0, kl1 = heal_row_scales_kl_logits(z_t, z_s, steps=80, lr=0.05)
    assert kl1 < kl0, f"KL healing did not decrease KL: {kl1:.5f} >= {kl0:.5f}"

    cands = {
        "attn": [LayerCandidate("T2", 2.0, 200, 0.20), LayerCandidate("T4", 4.0, 400, 0.02)],
        "mlp":  [LayerCandidate("T2", 2.0, 400, 0.08), LayerCandidate("T4", 4.0, 800, 0.01)],
    }
    sel, tot_b, _ = allocate_mixed_precision_budget(cands, max_total_bytes=800)
    assert sel["attn"].tier_name == "T4" and sel["mlp"].tier_name == "T2" and tot_b == 800
    # Also verify rank-deficient N < K stability (e.g. wide FFN down_proj):
    Xs_short = Xs[:64]
    Xt_short = Xt[:64]
    Wq_rd, sq_rd = gptaq_layer_solve(W, Xt_short, Xs_short, simple_q3, block_size=64)
    assert np.all(np.isfinite(Wq_rd)) and np.isfinite(sq_rd), "Rank-deficient GPTAQ produced non-finite values"

    # Regression: 3-block sequential Schur-complement H_inv update must produce exact [0, 0, 1]
    X_3b = np.tile(np.vstack([np.ones(3), np.eye(3)]), (2, 1))
    W_3b = np.array([[0.0, 0.4, 0.35]], dtype=np.float32)
    Wq_3b, _ = gptaq_layer_solve(W_3b, X_3b, X_3b, lambda w, _h: np.rint(w), block_size=1)
    assert np.allclose(Wq_3b, np.array([[0.0, 0.0, 1.0]], dtype=np.float32)), f"GPTAQ 3-block Schur mismatch: {Wq_3b}"

    # Regression: atomic XQManifest.save preserves existing manifest on serialization error
    with tempfile.TemporaryDirectory() as td:
        mp = os.path.join(td, "xq_manifest.json")
        m_ok = XQManifest(model_id="test", tensors=[XQTensorEntry("w", "ATXQ", "T4.0-Fast", [8, 128], "Blk128F16", 128, 4.125, 528)])
        m_ok.save(mp)
        with open(mp, "r", encoding="utf-8") as f:
            orig_text = f.read()
        m_ok.metadata["bad_float32"] = np.float32(0.02)
        try:
            m_ok.save(mp)
            raise AssertionError("Expected TypeError when saving non-JSON-serializable metadata")
        except TypeError:
            pass
        with open(mp, "r", encoding="utf-8") as f:
            assert f.read() == orig_text, "Existing manifest was corrupted after failed save!"

    p2 = compute_safe_pow2_prescale(30.0, 12288, act_abs_max=6.0)
    assert p2 > 0.0 and p2 <= 1.0 and (p2 == 2.0 ** round(np.log2(p2))), f"Bad pow2 prescale: {p2}"
    assert 30.0 * 6.0 * 12288.0 * p2 <= 32768.0, f"Prescale did not prevent FP16 overflow: {p2}"
    assert E2EHealConfig().min_gain < 1.0 < E2EHealConfig().max_gain

    # Regression: heal_row_scales_hessian accepts [M] and [M, 1], rejects mismatched shapes
    rs_1d = np.full((W.shape[0],), 0.05, dtype=np.float32)
    q_h1, rs_h1 = heal_row_scales_hessian(W / 0.05, W, H, rs_1d)
    q_h2, rs_h2 = heal_row_scales_hessian(W / 0.05, W, H, rs_1d[:, None])
    assert q_h1.shape == W.shape and rs_h1.shape == (W.shape[0],)
    assert q_h2.shape == W.shape and rs_h2.shape == (W.shape[0],)
    assert np.allclose(rs_h1, rs_h2, atol=1e-6)
    try:
        heal_row_scales_hessian(W / 0.05, W, H, np.ones((W.shape[0], 2), dtype=np.float32))
        raise AssertionError("Expected ValueError for invalid rs_init shape [M, 2]")
    except ValueError:
        pass

    print(f"[PASS] XQ-Forge verified (GPTAQ {sq_plain:.2f}->{sq_gptaq:.2f} dB, rank-def={sq_rd:.2f} dB, 3-blk Schur OK, pow2={p2:g}, atomic manifest OK, MSE heal {sq_b:.2f}->{sq_a:.2f} dB, KL {kl0:.4f}->{kl1:.4f})!")


def _inspect_arch(arch: str, hbm_bw_gbps: int, tier: str = "datacenter") -> int:
    a = arch.strip().lower()
    t = tier.strip().lower()
    is_cons = (t == "consumer")
    if a == "sm_70":
        fam, tile, rec4, rec2 = "VXQ v2.1 + TXQ v1", "[8x128] Quadpair (0x6000 HMMA) / [16x16] TXQ-IH4", "VXQ_T4_FAST (id=92)", "TXQ_T2.0/T3.0 (id=113/115)"
        note = "Volta HBM2 (889 GB/s, 96 KiB SMEM, 6 MiB L2), 0 B weight SMEM"
    elif a == "sm_75":
        fam = "ATXQ v2 + TXQ v1 (Turing dp4a Path)"
        tile = "[8x128] AdaPair-S8 / [16x16] TXQ-IH4 -> dp4a.s32 (R=1); batched mma.m16n8k32 s8.s8 requires sm_80+"
        rec4, rec2 = "ATXQ_T4_FAST (id=108)", "TXQ_T2.0/T3.0 (id=113/115, 0 OutHad)"
        fuse = "Consumer 0.50x accF32 fuse; use R=1 dp4a (batched IMMA requires sm_80+)" if is_cons else "use R=1 dp4a (batched IMMA requires sm_80+)"
        note = f"64 KiB SMEM; {fuse}"
    elif a in ("sm_80", "sm_86"):
        fam = "ATXQ v2 + TXQ v1"
        tile = "[8x128] AdaPair-S8 / [16x16] TXQ-IH4 -> Direct mma.m16n8k32 s8.s8"
        rec4, rec2 = "ATXQ_T4_FAST (id=108)", "TXQ_T2.0/T3.0 (id=113/115, 0 OutHad)"
        smem = "163 KiB" if a == "sm_80" else "99 KiB"
        fuse = "Consumer 0.50x accF32 fuse -> unthrottled 1.00x INT8 IMMA (4x over FP16 accF32!)" if is_cons else f"Full 1.00x accF32 & INT8 IMMA ({smem} SMEM)"
        note = f"{smem} SMEM; {fuse}"
    elif a == "sm_89":
        fam = "AXQ v1 (ATXQ v2 + TXQ v1 + FP8)"
        tile = "Dual-8: M<=16 AdaPair-S8/TXQ + M>16 Block-128 FP8 E4M3"
        rec4, rec2 = "ATXQ_T4_FAST (id=108)", "TXQ_T2.0/T3.0 (id=113/115, 0 OutHad)"
        note = "99 KiB SMEM; Consumer FP8 accF16 (2,015 F/SM/c = 2.00x accF32!)" if is_cons else "99 KiB SMEM; DC/WS FP8 accF32 (2,045 F/SM/c, 1.00x)"
    elif a in ("sm_90", "sm_90a"):
        bw = hbm_bw_gbps if hbm_bw_gbps > 0 else 3158
        l2 = "60 MiB L2 (H200)" if bw >= 4000 else "50 MiB L2 (H100)"
        eng = "TmaAtxqQ2Wgmma + WGMMA_FP16_accF32_RS (99.9% sat)"
        fam, tile, rec4, rec2 = f"HXQ v2 ({eng})", "[8x128] AdaPair-S8 / TMA WGMMA FP8", "ATXQ_T4_FAST (id=108, 2.19 INT32 op/wt)", "TXQ_T2.0/T3.0 (id=113/115)"
        note = f"227 KiB SMEM, {l2}, HBM read={bw} GB/s"
    elif a in ("sm_100", "sm_100a"):
        fam, tile, rec4, rec2 = "BXQ v1.1 (HW-Native Only)", "tcgen05 2CTA NVFP4-SP / MXFP4 / MXFP6-SP / MXFP8", "BXQ-FP4 HMS5 (id=40) / MXFP4 (id=39, +5.9% TDP)", "HW-Native Only (sw_trellis=False)"
        note = "B200: 227 KiB SMEM, 126.5 MiB L2, 7.47 TB/s HBM3e, 8,023/8,497 TFLOPS FP4"
    elif a in ("sm_103", "sm_103a"):
        fam, tile, rec4, rec2 = "BXQ-Ultra (HW-Native Ultra K=96)", "tcgen05 Ultra K=96 NVFP4/MXFP4 (13,377 TFLOPS, 1.50x!)", "BXQ-FP4 Ultra K=96 (id=40) / MXFP4 (id=39)", "HW-Native Only (sw_trellis=False)"
        note = "B300 Ultra: 287.4 GB HBM3e, 227 KiB SMEM, 2.00x MUFU.EX2 (31.92 ops/c/SM)"
    elif a in ("sm_120", "sm_120a", "sm_121a"):
        if is_cons:
            fam = "BXQ v1.1 (Consumer MXFP8 2.00x + NVFP4) + ATXQ/TXQ Sub-4"
            tile = "NVFP4-SP / MXFP8 blk32 UE8M0 (2.00x plain FP8!) + 1.00x INT8 IMMA TXQ/ATXQ"
            rec4 = "BXQ-FP4 HMS5 (id=40) / MXFP8 (id=70, avoid 0.50x FP6 on GeForce!)"
            note = "99 KiB SMEM, no tcgen05; GeForce MXFP8 accF32=2,044 F/SM/c (2.00x plain FP8!), FP6=0.50x fused"
        else:
            fam = "BXQ v1.1 (Workstation 1.00x All Modes) + ATXQ/TXQ Sub-4"
            tile = "NVFP4-SP / MXFP6-SP (1.00x WS) / MXFP8 + INT8 IMMA TXQ/ATXQ"
            rec4 = "BXQ-FP4 HMS5 (id=40) / BXQ-FP6-E2M3 (id=71, 1.00x WS)"
            note = "99 KiB SMEM, no tcgen05; RTX PRO 6000..4000 full 1.00x across all 11 TC modes"
        rec2 = "TXQ_T2.0/T3.0 (id=113/115, 0 OutHad, 1.00x INT8 IMMA)"
    else:
        print(f"Unknown architecture: {arch} (expected sm_70, sm_75, sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_103a, sm_120a)", file=sys.stderr)
        return 2
    print(f"Architecture : {a} (tier={t})")
    print(f"Codec Family : {fam}")
    print(f"Tile / Path  : {tile}")
    print(f"Rec. 4-bit+  : {rec4}")
    print(f"Rec. 1.5-3b  : {rec2}")
    print(f"Roofline Note: {note}")
    return 0


def _cmd_recommend(argv: list[str]) -> int:
    import json
    rp = argparse.ArgumentParser(
        prog="xq recommend",
        description="XQ v4.0 40-GPU Real-Silicon Atlas Auto-Recipe & XQ-KV Recommender",
    )
    rp.add_argument("--gpu", default="", help="GPU name or SM arch (e.g. 'v100', '3060', '4090', '5090', 'pro 6000', 'h100', 'b200', 'b300')")
    rp.add_argument("--model-preset", default="", help=f"Built-in model preset ({', '.join(sorted(MODEL_PRESETS))})")
    rp.add_argument("--params-b", type=float, default=None, help="Custom model size in billions of parameters (if --model-preset omitted)")
    rp.add_argument("--n-layers", type=int, default=36, help="Custom transformer layer count")
    rp.add_argument("--n-head-kv", type=int, default=8, help="Custom KV head count")
    rp.add_argument("--head-dim", type=int, default=128, help="Custom attention head_dim")
    rp.add_argument("--moe", action="store_true", help="Custom model is Mixture-of-Experts")
    rp.add_argument("--ctx", type=int, default=8192, help="Target sequence context length (default: 8192)")
    rp.add_argument("--num-gpus", type=int, default=1, help="Number of identical GPUs (default: 1)")
    rp.add_argument("--workload", choices=("balanced", "longctx", "ultra-compact"), default="balanced", help="Optimization target")
    rp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    rp.add_argument("--list-gpus", action="store_true", help="List all 40 measured GPUs in the Silicon Atlas")
    rp.add_argument("--list-presets", action="store_true", help="List all built-in model presets")
    ra = rp.parse_args(argv)

    if ra.list_gpus:
        print(f"{'GPU Name':46s} {'SM':7s} {'Seg':8s} {'SMs':>4s} {'VRAM':>6s} {'L2':>7s} {'ReadGB/s':>8s}")
        for g in SILICON_ATLAS_40GPU:
            print(f"{g.name:46s} {g.sm_arch:7s} {g.segment:8s} {g.sm_count:4d} {g.vram_gb:5.1f}G {g.l2_mib:6.2f}M {g.dram_read_gbs:8.1f}")
        return 0
    if ra.list_presets:
        for k, mp in sorted(MODEL_PRESETS.items()):
            print(f"{k:18s} | {mp.label:48s} | {mp.params_b:6.2f}B | {mp.n_layers:2d}L | D={mp.head_dim}")
        return 0
    if not ra.gpu:
        rp.error("--gpu is required (or pass --list-gpus / --list-presets)")

    rec = recommend_recipe(
        ra.gpu,
        model_preset=ra.model_preset or None,
        params_b=ra.params_b,
        n_layers=ra.n_layers,
        n_head_kv=ra.n_head_kv,
        head_dim=ra.head_dim,
        is_moe=bool(ra.moe),
        ctx=ra.ctx,
        num_gpus=ra.num_gpus,
        workload=ra.workload,
    )
    if ra.json:
        print(json.dumps(rec.to_dict(), indent=2))
    else:
        print(format_recommendation(rec))
    return 0


def _cmd_quantize(argv: list[str]) -> int:
    qp = argparse.ArgumentParser(
        prog="xq quantize",
        description="XQ-Forge v4.0 One-Click HF Safetensors -> Production CUDAXceed GGUF v3 Quantizer",
    )
    qp.add_argument("hf_dir", nargs="?", default="", help="HuggingFace checkpoint directory (config.json + *.safetensors)")
    qp.add_argument("-o", "--output", default="", help="Output GGUF file (dense) or output directory (moe-stream)")
    qp.add_argument("--mode", choices=("dense", "moe-stream"), default="dense", help="Quantization pipeline mode")
    qp.add_argument("--recipe", default="v4_b2", choices=sorted(DENSE_RECIPES.keys()), help="Dense XQ-Forge v4.0 recipe (default: v4_b2)")
    qp.add_argument("--target-bpw", type=float, default=None, help="Target body BPW for mixed recipes (e.g. 2.25 for v4_b2, 2.125 for v4_c2)")
    qp.add_argument("--lmhead", default="auto", choices=("auto", "vxq4f", "atxq4f", "txq4", "mxfp8", "q8_0", "none"), help="LMHead quantization mode")
    qp.add_argument("--embd-dtype", default="q8_0", choices=("q8_0", "f16", "bf16", "f32"), help="Token embedding GGUF dtype (default: q8_0)")
    qp.add_argument("--lib", default="", help="Path to libxq_enc.so / xq_enc.dll (or libvtq_enc.so in moe-stream)")
    qp.add_argument("--gpus", default=None, help="Comma-separated CUDA GPU IDs (e.g. '0' or '0,1' for dual-GPU)")
    qp.add_argument("--data-free", action="store_true", help="Run zero-PyTorch streaming data-free dense encoder")
    qp.add_argument("--calib-tokens-npz", default="", help="Optional pre-tokenized multi-domain calibration .npz")
    qp.add_argument("--calib-npz-key", default="calib_multi", help="Array key inside --calib-tokens-npz")
    qp.add_argument("--calib-text-file", default="", help="Optional UTF-8 text file for calibration")
    qp.add_argument("--calib-chunks", type=int, default=64, help="Calibration chunks (default: 64)")
    qp.add_argument("--calib-seq-len", type=int, default=512, help="Calibration sequence length (default: 512)")
    qp.add_argument("--asym-alpha", type=float, default=0.25, help="Asymmetric GPTAQ teacher-student damping alpha (default: 0.25)")
    qp.add_argument("--bcd-sweeps", type=int, default=1, help="Fixed-RH monotonic BCD sweeps (default: 1)")
    qp.add_argument("--lookahead", type=int, default=6, choices=(4, 6), help="XQ-Forge v4 causal Viterbi lookahead (default: 6)")
    qp.add_argument("--e2e-heal-steps", type=int, default=0, help="Optional Proximal E2E Forward-KL healing steps (default: 0)")
    qp.add_argument("--prox-lambda", type=float, default=5e-3, help="E2E healing proximal L2 anchor (default: 5e-3)")
    qp.add_argument("--fisher-profile", default="", help="Optional precomputed Fisher profile .pt")
    qp.add_argument("--save-ckpt", default="", help="Optional path to save quantized PyTorch checkpoint")
    qp.add_argument("--resume", action="store_true", help="Enable atomic per-layer checkpointing & resume under <save-ckpt>.layers/")
    qp.add_argument("--no-auto-build-lib", action="store_true", help="Disable auto-compiling libxq_enc.so when --lib is omitted")
    qp.add_argument("--beam", type=int, default=32, help="Beam width for CPU pure-NumPy data-free fallback")
    # MoE streaming flags:
    qp.add_argument("--arch", default="auto", help="MoE architecture adapter (moe-stream mode)")
    qp.add_argument("--tier", default="VXQ_T2", help="Fixed tier in moe-stream mode (e.g. VXQ_T2, ATXQ_T4F, MXFP4, NVFP4, MXFP8, VTQ_T4)")
    qp.add_argument("--family", default="vxq", choices=("vxq", "atxq", "vtq"), help="Trellis family for --auto-mixed-bpw in moe-stream mode")
    qp.add_argument("--auto-mixed-bpw", action="store_true", help="Enable sensitivity-aware mixed allocator in moe-stream mode")
    qp.add_argument("--target-gb", type=float, default=None, help="Target total GB in moe-stream --auto-mixed-bpw mode")
    qp.add_argument("--dense-q8", action="store_true", help="Keep non-MoE dense layers at Q8_0 in moe-stream mode")
    qp.add_argument("--dense-tier", default="", help="Optional tier override for non-MoE dense/attn/shared layers in moe-stream mode (e.g. NVFP4, ATXQ_T4F, Q8_0)")
    qp.add_argument("--head-tier", default="", help="Optional tier override for output.weight in moe-stream mode (e.g. Q8_0, NVFP4, ATXQ_T4F)")
    qp.add_argument("--embd-tier", default="", help="Optional tier override for token_embd.weight in moe-stream mode (e.g. BF16, Q8_0, NVFP4, MXFP4)")
    qp.add_argument("--skip-ple-table", action="store_true", help="Omit 20.5B PLE table from shard-1 (pair with shared PLE sidecar shard)")
    qp.add_argument("--sensitivity-json", default="", help="Optional calibration sensitivity JSON for moe-stream --auto-mixed-bpw")
    qp.add_argument("--force", action="store_true", help="Overwrite existing output file/directory")
    qp.add_argument("--list-recipes", action="store_true", help="Print all built-in dense XQ-Forge v4.0 recipes")
    qa = qp.parse_args(argv)

    if qa.list_recipes:
        for k, r in sorted(DENSE_RECIPES.items()):
            print(f"{k:12s} | fam={r.family:4s} | bpw={r.default_bpw:5.3f} | lmh={r.default_lmhead:6s} | {r.description}")
        return 0
    if not qa.hf_dir or not qa.output:
        qp.error("Both hf_dir and -o/--output are required (or pass --list-recipes)")

    gpus_explicit = qa.gpus is not None
    gpu_ids = [int(x.strip()) for x in (qa.gpus if gpus_explicit else "0").split(",") if x.strip()]
    if not gpu_ids:
        qp.error("--gpus must specify at least one integer GPU ID")
    if qa.mode == "moe-stream":
        quantize_hf_moe_streaming(
            qa.hf_dir,
            qa.output,
            arch=qa.arch,
            tier=qa.tier,
            family=qa.family,
            auto_mixed_bpw=bool(qa.auto_mixed_bpw),
            target_bpw=qa.target_bpw,
            target_gb=qa.target_gb,
            dense_q8=bool(qa.dense_q8),
            dense_tier=qa.dense_tier or None,
            head_tier=qa.head_tier or None,
            embd_tier=qa.embd_tier or None,
            skip_ple_table=bool(qa.skip_ple_table),
            sensitivity_json=qa.sensitivity_json or None,
            lib_path=qa.lib or None,
            gpus=gpu_ids,
            gpus_explicit=gpus_explicit,
            force=bool(qa.force),
        )
        return 0

    quantize_hf_dense_model(
        qa.hf_dir,
        qa.output,
        recipe=qa.recipe,
        target_bpw=qa.target_bpw,
        lmhead=qa.lmhead,
        embd_dtype=qa.embd_dtype,
        lib_path=qa.lib or None,
        gpus=gpu_ids,
        gpus_explicit=gpus_explicit,
        data_free=bool(qa.data_free),
        calib_tokens_npz=qa.calib_tokens_npz or None,
        calib_npz_key=qa.calib_npz_key,
        calib_text_file=qa.calib_text_file or None,
        calib_chunks=qa.calib_chunks,
        calib_seq_len=qa.calib_seq_len,
        asym_alpha=qa.asym_alpha,
        bcd_sweeps=qa.bcd_sweeps,
        lookahead=qa.lookahead,
        e2e_heal_steps=qa.e2e_heal_steps,
        prox_lambda=qa.prox_lambda,
        fisher_profile_path=qa.fisher_profile or None,
        save_ckpt_path=qa.save_ckpt or None,
        resume_layers=bool(qa.resume),
        auto_build_lib=not bool(qa.no_auto_build_lib),
        beam=qa.beam,
        force=bool(qa.force),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else list(argv)
    if args_in and args_in[0] == "recommend":
        return _cmd_recommend(args_in[1:])
    if args_in and args_in[0] == "quantize":
        return _cmd_quantize(args_in[1:])
    if args_in and args_in[0] == "inspect":
        ip = argparse.ArgumentParser(prog="xq inspect", description="Inspect XQ v4.0 40-GPU Silicon Atlas dispatch & roofline policy")
        ip.add_argument("--arch", required=True, help="CUDA SM target (e.g. sm_70, sm_86, sm_89, sm_90a, sm_100a, sm_103a, sm_120a)")
        ip.add_argument("--hbm-bw-gbps", type=int, default=0, help="HBM bandwidth in GB/s (e.g. 4679 for H200)")
        ip.add_argument("--tier", choices=("datacenter", "workstation", "consumer"), default="datacenter", help="Silicon product tier")
        ia = ip.parse_args(args_in[1:])
        return _inspect_arch(ia.arch, ia.hbm_bw_gbps, ia.tier)

    ap = argparse.ArgumentParser(
        prog="xq",
        description="XQ v4.0 Architecture-Specialized Quantization Toolkit (subcommands: recommend, quantize, inspect)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run full XQ codecs + TXQ + XQ-Forge v2 self-test")
    ap.add_argument("--dump-test-vectors", metavar="PATH", help="Dump cross-language binary vectors for C++ verification")
    ap.add_argument("--list-tiers", action="store_true", help="Print normative 13-tier VXQ/ATXQ + 6-tier TXQ tables")
    args = ap.parse_args(args_in)

    if args.list_tiers:
        print(f"{'Idx':>3s} {'Name':10s} {'bpw':>4s} {'Coarse':6s} {'L':>2s} {'kSc':>3s} {'f':>1s} {'sc':>2s} {'dl':>2s} {'ctr':>3s} {'max':>3s} {'AVX2':>4s} {'B/128':>5s}")
        for sp in TRELLIS_TIERS:
            print(f"{sp.tier_idx:3d} {sp.name:10s} {sp.bpw_x2/2:4.1f} {sp.coarse:6s} {sp.L:2d} {sp.kS_c:3d} {sp.f_bits:1d} {sp.sc:2d} {sp.delta:2d} {sp.center_u8:3d} {sp.max_u8:3d} {'YES' if sp.safe_avx2_maddubs else 'no':>4s} {sp.payload_bytes_128:5d}")
        print("\nTXQ v1 (16x16 Row-Normalized 1D R_128 Edge-Indexed W=16 Pure-INT8 IH4, 0 Output Hadamard):")
        print(f"{'ID':>4s} {'Name':10s} {'bpw':>4s} {'kS':>3s} {'M_bits':>6s} {'States':>6s} {'B/tile':>6s} {'Range':>10s}")
        for gid, kS, name, _ in TXQ_TIERS:
            print(f"{gid:4d} {name:10s} {kS*0.5:4.1f} {kS:3d} {16-kS:6d} {1<<(16-kS):6d} {16*kS:6d} {'[-30,+30]':>10s}")
        return 0
    if args.self_test:
        run_self_test()
        _run_forge_self_test()
        assert _inspect_arch("sm_120a", 0, "consumer") == 0
        assert _inspect_arch("sm_103a", 0, "datacenter") == 0
        assert _inspect_arch("sm_90a", 4679, "datacenter") == 0
        return 0
    if args.dump_test_vectors:
        dump_cross_lang_vectors(args.dump_test_vectors)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
