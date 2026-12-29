# XQ (Xceed Quantization) v4.0

**English** | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

**Architecture-Specialized Quantization Suite for NVIDIA GPUs (`sm_70` – `sm_120a` / `sm_103a`) & AVX2 / AVX-VNNI / AVX-512 CPUs.**

Normative binary & mathematical specification (100% wire-compatible with v2.2 / v3.0): [`FORMAT.md`](FORMAT.md) ([한국어](FORMAT.ko.md) · [简体中文](FORMAT.zh-CN.md) · [日本語](FORMAT.ja.md))

---

## 1. Design Philosophy

Every GPU microarchitecture has a distinct hardware bottleneck across HBM/GDDR bandwidth, INT32 vs. FP32 ALU issue ratio, Tensor Core input formats (`FP16`, `INT8`, `FP8`, `NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`), SMEM ceilings (`64–227 KiB`), and consumer `accF32` fuse limits. **XQ v4.0** (100% wire-compatible with v2.2 / v3.0) separates quantization into **architecture-specialized wire & kernel families** backed by **0-LUT algebraic trellis cores**, **`XQ-Forge v4.0`**, **native `BXQ-MXFP4` (`id=39`)**, **mean-centered spherical `XQ-KV v2`**, a **40-GPU Real-Silicon Atlas dispatcher**, and a portable **`xq_manifest.json`** descriptor:

- **Ultra-Lean 0-`rotr` Algebraic Trellis Core (`VXQ v2.1` & `ATXQ v2`, `3.5–6.0 bpw` primary)**:
  - `Q2` (`1-IMAD`): `A = x * K0(phase); cv = A - 15 * ((A >> 4) & 0x0F0F0F0F)` → `[0..30]`, exact integer midpoint `15`, **`1.25 op/wt`** (`0.75 INT32 op/wt`).
  - `Q4` (`2-IMAD` Irwin-Hall): `qA + qB` → `[0..60]`, exact integer midpoint `30`, Gaussian-like tail (`3.19σ`, kurtosis `2.68`), **`~2.70 op/wt`**.
  - **Exact integer `center_u8` (`0.00000` fractional residual)** across all 13 tiers → direct `0x6000` (Volta `m8n8k4`) and `0x4C00` (Blackwell `FP16`) HMMA with **0 `xsum`**, **0 B weight SMEM**, and **0 LUT**.
  - **Dual-mode `u8` / symmetric `s8`** on the exact same bitstream: `(q_u8 + splat(s8_bias)) ^ 0x80808080` produces zero-`xsum` `int8` in `[-center_u8, +center_u8]` feeding **`1.00×` unthrottled INT8 IMMA** across all Consumer GeForce & DC/WS GPUs.
  - **AVX2 `vpmaddubsw` safety**: `max_u8 <= 128` on **11/13 tiers** (`T0.5`–`T5.0` and `T4.0-Fast`, `2 × 88 × 127 = 22,352 < 32,767`, zero `i16` saturation).
- **Ultra-Low-Bit Edge-Indexed `W=16` Pure-INT8 Trellis (`TXQ v1`, `1.5–4.0 bpw`, GGUF IDs `112..117`)**:
  - **Zero-phase `1-IMAD` `IH4` pair decoder** (`[-30..+30]`, exact midpoint `30`, `0` LUT, `0` `rotr`, `0` FP16 ALU, AVX2 `vpmaddubsw`-safe) on `[16×16]` tiles (`48..128 B`, always `16B`-aligned) with full-avalanche circular tail-biting (`0.000 bpw` state overhead).
  - **1D `R_128` Row-Normalized Geometry (ZERO 2D Output Hadamard!)**: Eliminates runtime output Hadamard overhead completely; two adjacent `[16×16]` tiles form one exact `[16×32]` `mma.m16n8k32.s8.s8` A-operand super-tile decoded directly in warp registers (`include/xq/txq_kernels.cuh`, `0 B` weight SMEM, `0 B` spills).
- **Open-Start Warp-Chained 128-Element (32-Step) Stream**:
  - Each 128-element `VXQ`/`ATXQ` block splits into 4 quarters (`q = 0..3`, 8 steps = 32 weights/lane). Every GPU lane loads only its own quarter (`1× LDG.64/128`) and receives `prev_tail` via **one `__shfl_sync`** (`0.03 op/wt`, masked to `0` at `q == 0`), preserving full 32-step quality at `0 B` weight SMEM and `+0 B` wire overhead.
- **40-GPU Real-Silicon Atlas Dispatch (`AXQ v1` / `HXQ v2` / `BXQ v1.2`)**:
  - **Consumer `sm_120a` (`RTX 5090..5060`) `MXFP8` `2.00×` Free Speedup & `FP6` Guard**: Uses block-scaled `MXFP8` (`UE8M0`, `accF32`) at full `1.00×` unthrottled rate (`2.00×` faster than `0.50×`-fused plain `FP8 accF32`), and guards `MXFP6-E2M3` (`1.00×` on Workstation `RTX PRO 6000..4000` / DC, `0.50×` on Consumer GeForce).
  - **Blackwell Ultra `sm_103a` (`B300`)**: Dispatches native `Ultra K=96` `NVFP4`/`MXFP4` (`1.50×` throughput) and `2×` `MUFU.EX2` (`227 KiB` SMEM vs. `99 KiB` on `sm_120a`).
  - **4-Gen Consumer `accF32` `0.50×` Fuse Awareness (`sm_75`/`86`/`89`/`120a`)**: Routes sub-4 / 4-bit decode to unthrottled `1.00×` `INT8 IMMA` (`ATXQ`/`TXQ`) and Ada Consumer `FP8` prefill to `accF16` (`2.00×`).
  - **Hopper `sm_90a` (`H100` `50 MiB` L2 / `H200` `60 MiB` L2)**: Dispatches `WGMMA_FP8` and register-resident `WGMMA_FP16_accF32_RS` (`T4.0-Fast` `Q2` for `H200` `4.8 TB/s` ALU ceiling).
- **Unbiased & Mean-Centered Spherical KV-Cache Quantization (`XQ-KV` / `XQ-KV v2`)**:
  - `head_dim = 128`: Streaming rotated Group-32 INT4 Keys (`R_128`, **`80 B`** vs. `256 B` FP16 = **`-68.8%` KV VRAM**) and **`XQ-KV v2`** online per-head mean-centered spherical Lloyd-Max `2/3/4-bit` Keys/Values (`RunningHeadMean128`, `k4_rot_centered` `80 B`, `tq_qjl_centered` `52/68/84 B`, `val_centered` `34/50/66 B`, exact single-final-inverse FlashAttention identity) plus unbiased `H_128` + `NVFP4` + `1-bit` Rademacher QJL Keys (`92 B`).
  - `head_dim = 256`: Orthonormal `H_256` Hadamard rotation + `NVFP4` (`16`-elem `UE4M3`) + `1-bit` Rademacher QJL residual (`180 B`), always keeping exact `FP32`/`FP16` Queries.
- **Native Blackwell Microscaling (`BXQ v1.3`, `GGUF 39/40/70/71`)**:
  - Adds native **`BXQ-MXFP4` (`id=39`, `17 B/32 = 4.250 bpw`)** using canonical split-half nibble packing (`byte[1+i] = lo(elem[i]) | (hi(elem[i+16]) << 4)` for `i = 0..15`), `[8×32]=136 B` SP tiles, `H-MultiScale de ∈ {0,-1,-2}`, and 2-Term residual encoding alongside `BXQ-NVFP4` (`id=40`), `BXQ-MXFP8` (`id=70`, `2.00×` consumer `sm_120a`), and `BXQ-MXFP6-E2M3` (`id=71`).
- **Shared Calibration & Healing (`XQ-Forge v4.0`, `+0 B` wire overhead)**:
  - **Beam-32 / Lookahead-6 Warp-Bitonic CUDA Encoder** (`xq_forge_v4_block128_cuda`, `0 B` spills across all 13 tiers): doubles active beam width (`16 → 32`) with Top-3/lane warp-bitonic merging and optional `d_init_sc` scale warm-start.
  - **Exact Monotonic Full-Hessian Block Coordinate Descent (`bcd.py`)**: updates `RH = (W_star - Q_cur) @ H` with exact Schur-complement residual tracking across both `VXQ` (`Blk128F16`) and `TXQ` (`[16×16]` tiles).
  - **144-Block Engine-Fused Mixed-Bit Allocator (`build_144_engine_fused_groups`)**: decouples `wo` and `ffn_down` from `{QKV}` and `{Gate+Up}` packed groups (`144` independent groups on 36L models, `0` extra kernel launches on VRAM-resident layers) with `min_tier=T2.0` (zero `T1.5`).
  - **Fisher-Weighted `W=16` Viterbi CUDA Encoder** (`xq_encode_txq_w16_fisher_cuda`), **Proximal-Anchored E2E Forward-KL Healing** (`240` steps, `prox_lambda=5e-3`, cutting 0%-overlap OOD-AVG KL by **`-60.7%` to `-66.1%`** vs. v2.2), **`PV-XQ v4` 2nd-Order Trust-Region Gate (`pv_xq.py`)** with True-Fisher guidance and global acceptance caps, and **SwiGLU Equivariant `TopOut` Transform (`transforms.py`)** (recommended for block-unscaled/FP4 formats).
- **100% Legacy Compatibility (`VXQ v1` / `VTQ 1.0`)**:
  - `include/vtq/vtq.h`, `python/vtq_codec.py`, and `libvtq_enc.so` preserve full bit-exact compatibility with existing `VTQ 1.0` (`GGUF 64..69`) artifacts.

---

## 2. Architecture Codec Matrix

| Codec Family | Target Silicon | GGUF / XQ IDs | Tile Layout & Execution Path | Scale Modes |
|---|---|---|---|---|
| **`VXQ v2.1`** | Volta (`sm_70`: V100 / Titan V) | `80..92` | `[8×128]` Quadpair → `0x6000` Direct `FP16` HMMA (`m8n8k4`, `0 B` weight SMEM, `0` `xsum`) | `RowF32` / `Blk128F16` |
| **`VXQ v1` (`VTQ 1.0`)** | Volta (`sm_70` legacy) | `64..69` | Legacy `[8×128]` Quadpair `VTQ_T2..VTQ_T5` (`+0.125 bpw` FP16 scale) | `Blk128F16` |
| **`ATXQ v2`** | Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90a`), Blackwell Sub-4 (`sm_120a`), x86 AVX2 / VNNI | `96..108` | `[8×128]` `AdaPair-S8` → dual-mode `u8` (`vpmaddubsw`) / symmetric `s8` (`1.00×` `mma.s8`, `0` `xsum`) | `RowF32` / `Blk128F16` |
| **`TXQ v1`** | All GPU (`sm_70`–`sm_120a`) & CPU (`1.5..3.0 bpw` primary) | `112..117` | `[16×16]` 1D `R_128` (`0` OutHad) → `[16×32]` pure-`INT8` `IH4` (`0` FP16 ALU, `1.00×` `dp4a`/`mma.s8`) | `RowF32` (`+0.008 bpw`) |
| **`AXQ v1`** | Ada Lovelace (`sm_89`: RTX 4090 / 6000 Ada / L40S) | `ATXQ`/`TXQ` + `FP8` policy | Dual-8: `ATXQ`/`TXQ` decode + Consumer `FP8 accF16` (`2.00×`) / DC-WS `FP8 accF32` prefill | `RowF32` / `Blk128F16` |
| **`HXQ v2`** | Hopper (`sm_90a`: H100 `50 MiB` L2 / H200 `60 MiB` L2) | `ATXQ` + `FP8` policy | `WGMMA_FP8` & `WGMMA_FP16_accF32_RS`; auto-selects `T4.0-Fast` (`Q2`) for H200 `4.8 TB/s` | `RowF32` / `Blk128F16` |
| **`BXQ v1.3`** | Blackwell (`sm_100a` B200, `sm_103a` B300 Ultra, `sm_120a` PRO/50xx) | `39` (`MXFP4`), `40` (`NVFP4`), `70` (`MXFP8`), `71` (`MXFP6`) | Native `MXFP4` (`id=39` split-half, `17 B/32`), `NVFP4` (`K=96` on `sm_103a`), `MXFP6-E2M3` (DC/WS `1.00×`), `MXFP8` (Consumer `2.00×` `accF32`) | `UE4M3` / `UE8M0` |
| **`XQ-KV v2`** | All GPU & CPU targets | `34..84 B` (`128-dim`), `180 B` (`256-dim`) | Mean-centered spherical Lloyd-Max `2/3/4-bit` (`k4_rot_centered` `80 B`, `tq_qjl_centered` `52/68/84 B`, `val_centered` `34/50/66 B`); `H_256` + `NVFP4` + QJL (`180 B`) | `FP16` / `UE4M3` + `FP32` |

---

## 3. Normative Trellis Tables & Verified Real-Silicon Measurements

### 3.1 `VXQ v2.1` & `ATXQ v2` 13-Tier Table (`V100 sm_70` & `RTX 3060 sm_86`, `0.0e+00` parity, `0` spills)

| Tier | VXQ / ATXQ ID | Nominal `bpw` | Core | `L` / `kS_c` / `f` | `sc` / `Δ` | `center_u8` / `max_u8` | AVX2 `vpmaddubsw` Safe | `VXQ v2.1` Gaussian SQNR (V100, `R_128`) | `ATXQ v2` Gaussian SQNR (V100, `R_128`) | Internal Delta vs. `VXQ v1` (`VTQ 1.0`, V100) |
|---|---:|---:|---|---|---|---:|:---:|---:|---:|---:|
| **`T0.5`** | `80` / `96` | `0.5` | `Q2` | `16` / `2` / `0` | `1` / `0` | `15` / `30` | Yes | `2.23 dB` | `2.23 dB` | — |
| **`T1.0`** | `81` / `97` | `1.0` | `Q2` | `32` / `4` / `0` | `1` / `0` | `15` / `30` | Yes | `5.03 dB` | `5.03 dB` | — |
| **`T1.5`** | `82` / `98` | `1.5` | `Q2` | `24` / `6` / `0` | `1` / `0` | `15` / `30` | Yes | `8.07 dB` | `8.04 dB` | — |
| **`T2.0`** | `83` / `99` | `2.0` | `Q2` | `32` / `8` / `0` | `1` / `0` | `15` / `30` | Yes | `10.94 dB` | `10.94 dB` | `+0.73 dB` (`10.21 dB`) |
| **`T2.5`** | `84` / `100` | `2.5` | `Q2` | `24` / `6` / `1` | `1` / `6` | `18` / `36` | Yes | `13.83 dB` | `13.83 dB` | `+1.02 dB` (`12.81 dB`) |
| **`T3.0`** | `85` / `101` | `3.0` | `Q4` | `32` / `8` / `1` | `1` / `8` | `34` / `68` | Yes | `16.65 dB` | `16.62 dB` | `+0.48 dB` (`16.17 dB`) |
| **`T3.5`** | `86` / `102` | `3.5` | `Q2` | `24` / `6` / `2` | `1` / `4` | `21` / `42` | Yes | `19.86 dB` | `19.86 dB` | `+0.94 dB` (`18.92 dB`) |
| **`T4.0`** | `87` / `103` | `4.0` | `Q4` | `32` / `8` / `2` | `1` / `4` | `36` / `72` | Yes | `22.67 dB` | `22.70 dB` | `+0.36 dB` (`22.31 dB`) |
| **`T4.5`** | `88` / `104` | `4.5` | `Q4` | `24` / `6` / `3` | `1` / `4` | `44` / `88` | Yes | `25.64 dB` | `25.68 dB` | — |
| **`T5.0`** | `89` / `105` | `5.0` | `Q4` | `32` / `8` / `3` | `1` / `4` | `44` / `88` | Yes | `28.79 dB` | `28.82 dB` | `+0.43 dB` (`28.36 dB`) |
| **`T5.5`** | `90` / `106` | `5.5` | `Q2` | `24` / `6` / `4` | `3` / `4` | `75` / `150` | `i16` path* | `31.76 dB` | `31.78 dB` | — |
| **`T6.0`** | `91` / `107` | `6.0` | `Q4` | `32` / `8` / `4` | `3` / `4` | `120` / `240` | `i16` path* | `34.77 dB` | `34.81 dB` | — |
| **`T4.0-Fast`** | `92` / `108` | `4.0` | `Q2` | `32` / `8` / `2` | `1` / `4` | `21` / `42` | Yes | `22.93 dB` | `22.96 dB` | `+0.62 dB` (`22.31 dB`) |

### 3.2 `TXQ v1` 6-Tier Table (`W=16` Full-Avalanche Ring, `V100` & `RTX 3060`, `ring/dp4a/imma = 0.0e+00`, `0` spills)

| Tier | GGUF ID | Nominal `bpw` | `kS` / `S` | Tile Size (`[16×16]`) | `V100` Gaussian SQNR (`262K` wts) | `RTX 3060` `xq_enc_test` SQNR (`32K` wts) | Ring / `dp4a` / `IMMA` Parity |
|---|---:|---:|---|---:|---:|---:|:---:|
| **`TXQ_T1.5`** | `112` | `1.5` | `3` / `8,192` | `48 B` | `8.40 dB` | `8.41 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.0`** | `113` | `2.0` | `4` / `4,096` | `64 B` | `11.47 dB` | `11.32 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.5`** | `114` | `2.5` | `5` / `2,048` | `80 B` | `14.41 dB` | `14.28 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.0`** | `115` | `3.0` | `6` / `1,024` | `96 B` | `17.36 dB` | `17.24 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.5`** | `116` | `3.5` | `7` / `512` | `112 B` | `20.26 dB` | `20.13 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T4.0`** | `117` | `4.0` | `8` / `256` | `128 B` | `23.01 dB` | `22.94 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |

> *\*`T5.5` and `T6.0` run at full native speed on all GPUs (`sm_70`–`sm_120a`), AVX-VNNI, and AVX-512 VNNI; legacy AVX2-only CPUs widen to `i16`. All 6 `TXQ` tiers have `max_u8 = 60 <= 128` (100% AVX2-safe).*

### Real-Silicon Kernel Roofline & 9-Architecture SASS Audit

- **Volta `sm_70` (`Tesla V100-SXM2-16GB`, raw `uint4` HBM2 ceiling = `889.4 GB/s`, `[12288×8192]` `RowF32`, `0 B` spills, `0 B` weight SMEM)**:
  - `VXQ/ATXQ` `R=1` (`dp4a.s32`): `T2.0` **`741.0 GB/s`** (`83.3%`) · `T4.0-Fast` **`810.6 GB/s`** (`91.1%`) · `T6.0` **`827.8 GB/s`** (**`93.1%` HBM2**); `R=8/16` (`0x6000` HMMA): **`22.6–26.8 TFLOPS`**.
  - `TXQ v1` `R=1` (`dp4a.s32`, `0` OutHad): `TXQ_T2.0` **`0.071 ms` (`353.4 GB/s`)** · `TXQ_T3.0` **`0.094 ms` (`401.7 GB/s`)**.
- **Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, raw `uint4` GDDR6 ceiling = `335.5 GB/s`, dense INT8 `IMMA` peak = `100.1 TOPS`, `0 B` spills, `0.0e+00` parity)**:
  - `ATXQ v2` (`[12288×8192]`): `R=1` `T4.0-Fast` **`310.4 GB/s`** (`92.7%` GDDR6); `R=8` IMMA `T4.0-Fast` **`323.5 GB/s`** (`96.4%`) · `T5.0` **`328.1 GB/s`** (`97.8%`); `R=256` `T4.0-Fast` **`55.7 TOPS`** · `T2.0` **`64.0 TOPS`**.
  - `TXQ v1` (`0` OutHad, `0` FP16 ALU, `0 B` weight SMEM):
    - `[4096×4096]`: `TXQ_T2.0` `R=1` **`0.031 ms`**, `R=16` **`0.079 ms` (`6.8 TOPS`)**, `R=64` **`0.109 ms` (`19.7 TOPS`)**, `R=256` **`0.263 ms` (`32.6 TOPS`)**; `TXQ_T3.0` `R=1` **`0.042 ms`**, `R=64` **`0.104 ms` (`20.6 TOPS`)**, `R=256` **`0.317 ms` (`27.1 TOPS`)**.
    - `[12288×8192]`: `TXQ_T2.0` `R=1` **`0.148 ms` (`170.3 GB/s`)**, `R=64` **`38.4 TOPS`**, `R=256` **`43.4 TOPS`**; `TXQ_T3.0` `R=1` **`0.194 ms` (`194.5 GB/s`)**, `R=64` **`32.1 TOPS`**, `R=256` **`34.8 TOPS`**.
- **9-Architecture Cubin `0`-Spill & `nvdisasm` SASS Audit (`nvcc 12.9 -O3`) + Windows MSVC `/W4 /WX`**:
  - All entry kernels across **`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, and `sm_120a`** (both this repo's reference signed `include/xq/txq_kernels.cuh` kernels and the downstream `CUDAXceed` `1d426dc` runtime `PRMT`-first `decode_4wt_u8` + `dp4a.u32.s32` + `sum_a` `W=8/SK=3` kernel, `40–57 regs`, `<= 8.5 KiB` SMEM) compile with **`0 B` spill stores / `0 B` spill loads**; Windows MSVC 2022 (`/W4 /WX`) + `nvcc 12.9 sm_86` (`CUDAXceed` `CX_MODEL_SCOPE=all`, `46/46`) passes with **`0` warnings** and **`0` spills**.
  - Decode INT32 ALU footprint (`nvdisasm`): `ATXQ T2.0` **`1.41–1.50 op/wt`**; `ATXQ T4.0-Fast` **`2.09–2.19 op/wt`**; `TXQ v1` (`32` wts → `int8x4`) **`4.56–4.59 op/wt` (`0` FP16 ops)**.

### Real 36-Layer `Qwen3-8B` End-to-End WikiText-2 PPL & Forward-KL Verification

#### A. `XQ v2.2` + `XQ-Forge v2.2` (`seq = 2048`, Full `146`-Chunk = `299,008` Input / `298,862` Scored WikiText-2 Test Tokens, `131,072` Disjoint Cal Tokens)

Evaluated on `Qwen3-8B-Q8_0.gguf` (all 36 layers / 252 linear projections quantized, exact embedded BPE tokenizer; `wiki.test.raw` tokenizes to `299,078` tokens and splits into `146` non-overlapping `2048`-token chunks = `299,008` input tokens with the trailing `70` remainder tokens dropped, scoring `146 × 2047 = 298,862` next-token targets for both PPL and full-vocab Top-64+tail Forward-KL; calibrated & healed strictly on disjoint `wiki.train.raw` with `64 × 2048 = 131,072` tokens = `10.67×` full rank for `K = 12,288`; `Q8_0` Teacher baseline **`PPL = 9.7397`**):

| Configuration (`Qwen3-8B`) | Eff. `bpw` | GGUF Size | Scale Mode | Pre-Heal PPL | Pre-Heal Test KL | **Post `+0 B` Heal PPL** | **Post-Heal Test KL** | Heal Steps (`skip=0`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`Q8_0` Teacher Reference** | `8.500` | `8.11 GiB` | `Blk32` | `9.7397` | `0.0000` | — | — | — |
| **`VXQ_T4.0-Fast`** (`Q2` 1-IMAD) | `4.125` | `4.574 GiB` | `Blk128F16` | **`9.8598`** (`+0.120`) | **`0.0162`** | **`9.6218`**\* | **`0.0170`** | `120` |
| **`VXQ_T3.5`** | `3.625` | `4.169 GiB` | `Blk128F16` | **`9.9761`** (`+0.236`) | **`0.0325`** | **`9.6068`**\* | **`0.0307`** | `150` |
| **`VXQ_T3.0`** | `3.125` | `3.765 GiB` | `Blk128F16` | **`10.1784`** (`+0.439`) | **`0.0625`** | **`9.7137`**\* | **`0.0546`** | `180` |
| **`TXQ_T3.0` (`1D-0OutHad`)** | **`3.008`** | **`3.669 GiB`** | `RowF32` | **`10.1843`** (`+0.445`) | **`0.0703`** | **`9.8376`** (`+0.098` / `+1.00%`) | **`0.0602`** (`-14.4%`) | `200` |
| **`TXQ_T2.5` (`1D-0OutHad`)** | **`2.508`** | **`3.265 GiB`** | `RowF32` | **`10.7298`** (`+0.990`) | **`0.1344`** | **`10.0698`** (`+0.330` / `+3.39%`) | **`0.1050`** (`-21.9%`) | `200` |
| **`VXQ_T2.0`** | **`2.125`** | **`2.957 GiB`** | `Blk128F16` | **`11.7020`** (`+1.962`) | **`0.2716`** | **`10.4818`** (`+0.742` / `+7.62%`) | **`0.1904`** (`-29.9%`) | `200` |
| **`TXQ_T2.0` (`1D-0OutHad`)** | **`2.008`** | **`2.861 GiB`** | `RowF32` | **`11.9490`** (`+2.209`) | **`0.2886`** | **`10.6359`** (`+0.896` / `+9.20%`) | **`0.1956`** (`-32.2%`) | `250` |
| `TXQ-2D` (2D Double-Had A/B) | `2.008` | — | `RowF32` | `11.8066` | `0.2646` | `10.6517` (`+0.912`) | `0.1939` | `250` |
| `TXQ_T2.0` RTN (Ablation) | `2.008` | — | `RowF32` | `45.9511` | `1.7604` | `45.9511` (`+36.21`) | `1.7604` | `0` |

> *\*Note on `VXQ` (`Blk128F16`, `54.26M` per-block FP16 scales): `+0 B` Forward-KL healing on strictly disjoint `wiki.train.raw` both improves teacher fidelity (`Test KL` drops `0.0625 → 0.0546` at `T3.0` and `0.0325 → 0.0307` at `T3.5`) and introduces mild domain calibration on `wiki.test.raw`, placing post-heal PPL slightly below `Q8_0` (`9.7397`); both Pre-Heal PPL, Post-Heal PPL, and Teacher Forward-KL are reported together. Controlled `TXQ-1D` vs. `TXQ-2D` A/B at `2.008 bpw` proves `1D-0OutHad` (`10.6359`) beats `2D` (`10.6517`) after `+0 B` healing because 1D `RowF32` scales map 1:1 onto physical output neurons with zero runtime output-Hadamard cost.*

#### B. `BXQ` Native Microscaling & `XQ-KV` Cache (`Q8_0` Ref **`PPL = 14.5128`**, `8K`–`16K` Cal Tokens)

| Configuration | Effective `bpw` | Mode | WikiText-2 PPL | Mean Token KLD (vs. `Q8_0`) | Top-1 Agreement |
|---|---:|---|---:|---:|---:|
| **`Q8_0` Reference** | `8.500` | Reference | `14.5128` | `0.00000` | `100.00%` |
| **`VXQ v2.1 T5.0` / `T6.0`** | `5.125` / `6.125` | Data-free (`Blk128F16`) | `14.4811` / `14.5805` | `0.01967` / `0.00529` | `93.46%` / `96.83%` |
| **`BXQ-FP4` (`HMS5` / `+Real-H`)** | `4.500` | `+0 B` 5-divisor / `diag(H)` weighted | `14.8915` / `14.9827` | `0.06254` / `0.05133` | `88.81%` / `89.91%` |
| **`BXQ-FP6-E2M3` (`+Real-H`)** | `6.250` | `diag(H)` weighted (`+0 B`) | **`14.5366`** | **`0.00747`** | **`96.14%`** |
| **`XQ-KV` (`128-dim k4_rot`, `FP16 V` / `+V4`)** | `80 B K` | On `Q8_0` weights (`-68.8%` K VRAM, rec.) | **`14.5825`** / **`14.6170`** | **`0.02624`** / **`0.02828`** | **`93.27%`** / **`93.22%`** |
| **`XQ-KV` (`128-dim nvfp4_qjl`, `FP16 V`)** | `92 B K` | On `Q8_0` weights (`-64.1%` K VRAM) | `15.1675` | `0.08383` | `88.22%` |

#### C. End-to-End CUDAXceed Dense Runtime Benchmarks (`Qwen3-8B`, 100% Full-VRAM, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `--no-drafter`, Best-of-3)

- **Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, 28 SMs, 2.25 MiB L2, `335 GB/s` GDDR6, Windows 11 WDDM, MSVC 19.44 `/W4 /WX` + CUDA 12.9)**:

| Configuration (`Qwen3-8B`) | Size | `N=1` Decode (EN / KO) | `4K` / `16K` / `32K` Pure Prefill (`vx-prefill`) | `C=16` Pure Decode (`agg`) |
|---|---:|---:|---:|---:|
| `VTQ_T4` (`Q8_0` head, `22.31 dB`) | `4.57 GiB` | `41.44 tok/s` | `1,695.9 tok/s` (`4K`) | `261.03 tok/s` (`225.24`) |
| **`ATXQ_T4F`** (`Q8_0` head, `22.91 dB`) | `4.57 GiB` | **`60.40 tok/s`** (`+45.8%`) | **`2,329.8 tok/s`** (`4K`, `+37.4%`) | **`292.14 tok/s`** (`257.46`) |
| **`ATXQ_T4F` Full** (`ATXQ_T4F` head) | `3.94 GiB` | **`72.28 tok/s`** (`~95%` matmul BW) | `2,301.3 tok/s` (`4K`) | **`799.60 tok/s`** (`572.64`, `3.06×`) |
| **`TXQ_T3.0` Full** (`TXQ_T3` head) | `3.27 GiB` | **`76.61 tok/s`** (`13.05 ms/tok`) | `2,294.6 tok/s` (`4K`) | **`757.02 tok/s`** (`549.64`) |
| **`TXQ_T3.0`** (`Q8_0` head, `PRMT` `W=8/SK=3`) | `3.67 GiB` | **`69.16`** / **`69.38 tok/s`** (`+10.8%`) | **`2,067.6 / 1,472.9 / 1,051.5 tok/s`** | **`564.30 tok/s`** (`496.09`, `kv=int8 ctx=1024`) |
| **`TXQ_T2.0`** (`Q8_0` head, `PRMT` `W=8/SK=3`) | `2.86 GiB` | **`75.03`** / **`75.24 tok/s`** (`+16.4%`) | **`2,126.0 / 1,592.1 / 1,065.5 tok/s`** | **`546.38 tok/s`** (`481.12`, `kv=int8 ctx=1024`) |

- **Volta `sm_70` (`Tesla V100-SXM2-16GB`, 80 SMs, `815 GB/s` real HBM2 D2D, `Q8_0` LM head apples-to-apples + Full quantized-head run)**:

| Configuration (`Qwen3-8B`) | Size | `1×` Decode (EN / KO) | `2× NVLink TP=2` | `4K` / `16K` / `32K` Pure Prefill | `C=16` Pure Decode (`agg`, `TTFT`) |
|---|---:|---:|---:|---:|---:|
| `Q8_0` Reference | `8.11 GiB` | `80.26 tok/s` | `119.63 tok/s` | `3,473.1 / 2,428.4 / 1,780.6 tok/s` | `249.82 tok/s` (`167.50`, `255.8 ms`) |
| **`VXQ_T4.0-Fast`** (`Q2` 1-IMAD) | `4.57 GiB` | **`127.20`** / `126.65` | **`166.22 tok/s`** | `3,591.0 / 2,485.9 / 1,804.7 tok/s` | **`881.45 tok/s`** (`774.65`, `21.1 ms`, `4.62×`) |
| **`VXQ_T3.5`** | `4.17 GiB` | **`117.09`** / `116.88` | **`153.44 tok/s`** | `3,571.8 / 2,487.7 / 1,810.2 tok/s` | **`853.74 tok/s`** (`753.69`, `21.1 ms`, `4.50×`) |
| **`VXQ_T3.0`** | `3.77 GiB` | **`120.42`** / `120.33` | **`175.86 tok/s`** | `3,571.4 / 2,486.1 / 1,809.4 tok/s` | **`851.18 tok/s`** (`751.71`, `21.1 ms`, `4.49×`) |
| **`VXQ_T2.0`** | `2.96 GiB` | **`150.50`** / `150.64` (`1.88×`) | **`207.66 tok/s`** (`1.74×`) | `3,593.4 / 2,487.9 / 1,803.9 tok/s` | **`932.66 tok/s`** (`814.31`, `21.0 ms`, **`4.86×`**) |
| **`TXQ_T3.0`** (`PRMT` `W=8/SK=3`) | `3.67 GiB` | **`132.14 tok/s`** (`+19.3%`, `1.65×`) | **`169.20 tok/s`** | **`3,619.0 / 2,504.0 / 1,807.7 tok/s`** | `576.77 tok/s` (`462.79`, `56.4 ms`, `2.76×`) |
| **`TXQ_T2.5`** (`PRMT` `W=8/SK=3`) | `3.27 GiB` | **`135.78`** / `135.30` (`1.69×`) | **`170.94 tok/s`** | — | — |
| **`TXQ_T2.0`** (`PRMT` `W=8/SK=3`) | `2.86 GiB` | **`141.96`** / `141.76` (`1.77×`) | **`191.36 tok/s`** (`1.60×`) | `3,610.2 / 2,495.2 / 1,812.1 tok/s` | `535.92 tok/s` (`429.64`, `54.9 ms`, `2.56×`) |
| **`VXQ_T4F` Full** (`VXQ_T4F` head) | `4.00 GiB` | **`141.92 tok/s`** (`>95%` HBM2) | — | — | **`1,024.80 tok/s`** (`759.28`) |

#### D. `XQ v4.0` vs. `XQ v3.0`: 0%-Overlap 4-Split OOD Quality & Single-V100 Runtime Breakthrough (`Qwen3-8B`)

Calibrated and healed (`200` steps for v3, `240` steps for v4; Proximal Forward-KL, `prox_lambda=5e-3`) strictly on disjoint balanced multi-domain chunks (0% overlap with `wt_test`, `ood_code`, `ood_en`, and `ood_ko`; Teacher `Q8_0` PPL `9.740 / 3.115 / 8.124 / 6.235`, `Q8_0` LMH body comparison; `KL` and `EAR` evaluated via `Top-64 + aggregated-tail` sparse teacher probabilities, where `EAR` is the Top-64 + aggregated-tail upper bound):

| Configuration (`Qwen3-8B`) | Eff. `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL (vs. v2.2)** | **OOD-AVG EAR** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 4 v2.2 `VXQ_T2.0` (baseline) | `2.125` | `10.481 / 0.1904` | — | — | — | `0.4716` | `0.7788` |
| Wave 4 v2.2 `TXQ_T2.0` (baseline) | `2.008` | `10.635 / 0.1955` | — | — | — | `0.4690` | `0.7827` |
| Wave 4 v2.2 `TXQ_T2.5` (baseline) | `2.508` | `10.071 / 0.1050` | — | — | — | `0.2469` | `0.8514` |
| Wave 4 v2.2 `TXQ_T3.0` (baseline) | `3.008` | `9.835 / 0.0602` | — | — | — | `0.1382` | `0.8931` |
| `B8` `VXQ_T2.0` v3 (uniform) | `2.125` | `11.399 / 0.2775` | `3.717 / 0.2774 / 0.8619` | `8.899 / 0.2071 / 0.8625` | `6.342 / 0.0905 / 0.9095` | `0.1917` (`-59.4%`) | `0.8780` |
| **`V4_A2` `VXQ_T2.0` v4.0** (uniform, `+0 B`) | `2.125` | **`11.359 / 0.2662`** | **`3.727 / 0.2696 / 0.8653`** | **`8.966 / 0.2011 / 0.8652`** | **`6.347 / 0.0859 / 0.9121`** | **`0.1855`** (`-60.7%`) | **`0.8809`** |
| `B1` `TXQ_2.0` v3 (uniform) | `2.008` | `11.223 / 0.2616` | `3.681 / 0.2633 / 0.8673` | `8.899 / 0.2002 / 0.8636` | `6.309 / 0.0883 / 0.9113` | `0.1839` (`-60.8%`) | `0.8807` |
| `B7` `TXQ_2.0` v3 Mixed (`min_ks=3`) | `2.008` | `11.230 / 0.2570` | `3.669 / 0.2582 / 0.8701` | `8.898 / 0.1966 / 0.8669` | `6.352 / 0.0851 / 0.9131` | `0.1800` (`-61.6%`) | `0.8834` |
| `B10` 72-Block Fused Mixed-`VXQ` v3 | `2.250` | `11.255 / 0.2527` | `3.654 / 0.2567 / 0.8688` | `8.864 / 0.1866 / 0.8714` | `6.359 / 0.0778 / 0.9166` | `0.1737` (`-63.2%`) | `0.8856` |
| **`V4_B2` 144-Block Fused Mixed-`VXQ` v4.0** | **`2.250`** | **`11.219 / 0.2456`** | **`3.663 / 0.2519 / 0.8701`** | **`8.865 / 0.1848 / 0.8724`** | **`6.311 / 0.0770 / 0.9178`** | **`0.1712`** (`-63.7%`) | **`0.8868`** |
| `B9` `TXQ_2.125` v3 Mixed (`min_ks=4`) | `2.125` | `10.994 / 0.2259` | `3.618 / 0.2367 / 0.8769` | `8.730 / 0.1741 / 0.8748` | `6.315 / 0.0734 / 0.9194` | `0.1614` (`-65.8%`) | `0.8904` |
| **`V4_C2` `TXQ_2.125` v4.0 Mixed** (`min_ks=4`, `+0 B`) | **`2.125`** | **`11.043 / 0.2251`** | **`3.606 / 0.2338 / 0.8777`** | **`8.817 / 0.1727 / 0.8775`** | **`6.286 / 0.0699 / 0.9211`** | **`0.1588`** (`-66.1%`) | **`0.8921`** |

**Live Single-V100 Runtime (`CUDAXceed v4.0`, `Tesla V100-SXM2-16GB`, 100% Full-VRAM, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3)**:

| Configuration (`Qwen3-8B` + `VXQ_T4F` LMHead unless noted) | GGUF Size | `M=1` Decode (EN / KO) | `C=16` Serve (`agg / pure_dec`, `TTFT`) | `4K / 16K / 32K` Pure Prefill |
|---|---:|---:|---:|---:|
| **`V4_A2` `VXQ_T2.0` v4.0 + `VXQ_T4F` LMH** (uniform fused) | `2.640 GiB` | **`232.83 / 231.24 tok/s`** (`+15.2%` vs v3) | **`1,002.01 / 1,180.77 tok/s`** (`20.2 ms`) | **`3,760.5 / 2,642.2 / 1,896.7 tok/s`** |
| **`V4_A2` `VXQ_T2.0` v4.0 + `Q8_0` LMH** | `2.957 GiB` | **`214.45 / 212.36 tok/s`** | **`857.81 / 983.56 tok/s`** (`20.1 ms`) | — |
| **`V4_B2` 144-Block Fused Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.741 GiB`** | **`222.61 / 221.23 tok/s`** (`+13.3%` vs v3) | **`977.51 / 1,149.39 tok/s`** (`20.4 ms`) | **`3,711.7 / 2,583.9 / 1,881.6 tok/s`** |
| **`V4_B2` 144-Block Fused Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.058 GiB` | **`204.41 / 203.22 tok/s`** (`+11.7%` vs v3) | **`843.67 / 967.31 tok/s`** (`20.4 ms`) | — |
| **`V4_C2` Mixed-`TXQ` `2.125` (5 tiers) + `VXQ_T4F` LMH** | `2.639 GiB` | **`155.10 / 154.71 tok/s`** (`+6.6%` vs v3) | **`796.47 / 900.58 tok/s`** (`19.7 ms`) | **`3,628.0 / 2,581.7 / 1,862.1 tok/s`** |
| **`V4_C2` Mixed-`TXQ` `2.125` (5 tiers) + `Q8_0` LMH** | `2.956 GiB` | **`147.77 / 146.89 tok/s`** | **`703.41 / 783.17 tok/s`** (`19.8 ms`) | — |
| `B8` `VXQ_T2.0` v3 + `VXQ_T4F` LMH (v3 baseline) | `2.640 GiB` | `202.18 tok/s` | `1,012.76 / 1,161.38 tok/s` (`20.7 ms`) | `3,594.2 / 2,509.2 / 1,823.4 tok/s` |
| `B10` 72-Block Fused Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH (v3) | `2.740 GiB` | `196.48 tok/s` | `964.12 / 1,130.07 tok/s` (`20.0 ms`) | `3,737.7 / 2,634.9 / 1,892.1 tok/s` |
| `B9` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH (v3) | `2.639 GiB` | `145.49 tok/s` | `799.63 / 850.68 tok/s` | `3,607.5 / 2,563.2 tok/s` (`4K / 16K`) |

#### E. Multi-Model Generalization (`Qwen3-14B` `2.250 bpw`, `4.611 GiB`) & Real Downstream / `300/300` `4K–32K` NIAH

- **`Qwen3-14B` `V4_B2 HEAL-1` (`160` decoupled groups, `2.250 bpw`, `4.611 GiB`, `VXQ_T4F` LMHead, `160`-step Proximal E2E Forward-KL `+0 B`)**:
  - **0%-Overlap 4-Split Full-Vocab OOD (`8,176` scored tok/split vs. `BF16`)**: `wt_test` `12.8172 → 12.0372` (`KL -16.6%`), `ood_code` `4.7203 → 4.2964` (`KL -14.1%`), `ood_en` `9.4365 → 9.0986` (`KL -11.0%`), `ood_ko` `9.5687 → 9.5322` (`+0.218` vs. `BF16 9.3144`, `KL -9.0%`); 3-split OOD-AVG `KL 0.21718 → 0.19054` (`-12.3%`), `Top-1 84.70% → 85.34%`.
  - **Live Runtime (`CUDAXceed`, `T=0.0`, Best-of-3)**: `1× V100` `M=1` **`125.81 / 125.27 tok/s`** (EN/KO), `32K` prefill **`1,184.3`** (`XQ-KV3`) / **`1,184.4`** (`XQ-KV2`, `99.4%` of `FP16 1,191.7`), `C=16 ctx=4096` `XQ-KV2` **`460.91 / 644.37 tok/s`** (`5.88 GiB` vs. `FP16 14.28 GiB`); `2× V100 NV2 TP=2` `M=1` **`176.59 / 175.43 tok/s`**, `32K` prefill **`2,232.9`** (`XQ-KV3`, `99.5%` FP16), `13.7K / 27.5K` decode `XQ-KV3` **`80.43 / 52.83`** & `XQ-KV2` **`85.41 / 57.35 tok/s`** (`5.40× / 6.91×` vs. TP=2 FP16); consumer `1× RTX 3060 12GB` (`5.16 GiB` Win11 WDDM guard) runs **`32K` context 100% Full-VRAM (`4.90 / 5.16 GiB`) under `XQ-KV2` at `1,072.2 / 851.6 / 656.9 tok/s`** (`FP16` OOM, `INT8` spills `60.5%` FFN).
- **Real Downstream & `4K–32K` NIAH (`T=0.0`, `/no_think`, `1× V100`, `15` `Qwen3-8B`/`14B` weight × KV configs = `300 / 300 = 100.0%` NIAH)**:
  - `Qwen3-14B V4_B2 HEAL-1` (`4.611 GiB`): `FP16` **HumanEval `121/164 (73.78%)`** · **GSM8K `172/200 (86.0%)`** · **ARC-C `209/250 (83.6%)`** · **NIAH `20/20`**; **`XQ-KV3`** (`4.34×`↓) **HumanEval `116/164 (70.73%)`** · **GSM8K `172/200 (86.0%)`** · **ARC-C `213/250 (85.2%)`** · **NIAH `20/20`**; **`XQ-KV2`** (`5.95×`↓) **NIAH `20/20`**.
  - `Qwen3-8B` (`Q8_0` Teacher `73.2% / 90.5% / 88.4%`): `TXQ 2.125 bpw` (`2.70 GiB`) `65.9% / 87.0% / 79.2%` (`NIAH 20/20`); `VXQ 2.25 bpw` (`2.80 GiB`) `65.2% / 80.0% / 77.6%` (`65.9%` HumanEval under `XQ-KV3`; `NIAH 20/20` across `FP16/XQ-KV4/XQ-KV3/XQ-KV2`).

---

## 4. Build & Quick Start

### CMake (C++17 Headers, CUDA Encoder Shared Libraries, & Full 8-Suite CTest)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DXQ_ENABLE_CUDA=ON -DXQ_BUILD_TESTS=ON -DXQ_WERROR=ON \
  -DXQ_CUDA_ARCHS="70;75;80;86;89;120"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Run real-GPU verification on your CUDA device (includes `VXQ`/`ATXQ` 13-tier, `TXQ v1` 6-tier ring+`dp4a`+`IMMA`, `XQ-Forge v2/v4` Beam-32/LA-6, `BXQ-MXFP4`/`BXQ-NVFP4`/`BXQ-FP6`, edge cases, and legacy `VTQ 1.0`):

```bash
./build/xq_enc_test
./build/vtq_enc_test 0
```

### Python CLI & `XQ-Forge v4.0`

```bash
# Run full codec + TXQ v1 + XQ-Forge v3.0 / v4.0 (Beam-32/LA-6, BCD, 144-block fused allocator, BXQ-MXFP4, XQ-KV v2, PV-XQ v4) tests
PYTHONPATH=python python3 -m xq --self-test
PYTHONPATH=python python3 tests/test_xq_v3.py -v
PYTHONPATH=python python3 tests/test_xq_v4.py -v

# Inspect 40-GPU Real-Silicon Atlas dispatch policies
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier consumer
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier workstation
PYTHONPATH=python python3 -m xq inspect --arch sm_103a
PYTHONPATH=python python3 -m xq inspect --arch sm_90a --hbm-bw-gbps 4800

# 40-GPU Silicon Atlas auto-recipe & XQ-KV v2 recommender
PYTHONPATH=python python3 -m xq recommend --gpu "RTX 3060" --model-preset qwen3-14b --ctx 32768
PYTHONPATH=python python3 -m xq recommend --gpu "V100" --model-preset qwen3-8b --ctx 16384 --num-gpus 2
PYTHONPATH=python python3 -m xq recommend --list-gpus

# One-click XQ-Forge v4.0 HF safetensors -> CUDAXceed GGUF v3 quantizer (Dense & 1-layer streaming MoE)
PYTHONPATH=python python3 -m xq quantize --list-recipes
PYTHONPATH=python python3 -m xq quantize /path/to/hf-dense -o model-v4b2.gguf \
  --mode dense --recipe v4_b2 --target-bpw 2.25 --e2e-heal-steps 160 --gpus 0,1
PYTHONPATH=python python3 -m xq quantize /path/to/hf-dense -o model-df.gguf \
  --mode dense --recipe v4_a2 --data-free
PYTHONPATH=python python3 -m xq quantize /path/to/hf-moe -o ./out-moe-vxq \
  --mode moe-stream --tier VXQ_T2 --dense-q8 --lib ./build/libxq_enc.so --gpus 0,1,2,3
PYTHONPATH=python python3 -m xq quantize /path/to/hf-moe -o ./out-moe-mixed \
  --mode moe-stream --auto-mixed-bpw --family vxq --target-bpw 3.4 --lib ./build/libxq_enc.so --gpus 0,1,2,3
```

### Legacy VTQ 1.1 Direct HF Converter, `--auto-mixed-bpw`, & Streaming GGUF Converter

`tools/convert_hf_to_vtq.py` (standalone pure-Python converter; supports `qwen4exp`, `hy_v4_flash`, `mistral5`, `deepseek_v41`, `gemma4`), `tools/convert_qwen4_vtq.py`, and `python/vtq_mixed_alloc.py` remain 100% supported for producing `VTQ 1.0/1.1` (`VXQ v1`, GGUF `64..69`) checkpoints. When passing `--auto-mixed-bpw`, specify **exactly one** of `--target-gb` or `--target-bpw`:

```bash
# 1. Direct HuggingFace safetensors -> VTQ GGUF v3 (multi-GPU CUDA; omit --lib for CPU-only NumPy)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 2. Sensitivity-aware mixed-precision budget (--auto-mixed-bpw requires --target-gb OR --target-bpw)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-mixed-160G \
  --auto-mixed-bpw --target-gb 160.0 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-mixed-3.4bpw \
  --auto-mixed-bpw --target-bpw 3.4 \
  --sensitivity-json /path/to/sensitivity.json \
  --lib ./build/libvtq_enc.so --gpus 0,1

# 3. Streaming BF16/FP16/Q8_0 GGUF -> versioned sharded VTQ GGUF v3 (also supports --auto-mixed-bpw)
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# Resolve active version-unique shard-1 path or run serving under a shared `.reader.lock` lease
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
python3 tools/convert_qwen4_vtq.py --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto
```

---

## 5. Repository Layout

```text
xq/
├── include/
│   ├── xq/
│   │   ├── xq.h             # Master v4.0 umbrella header & 40-GPU Silicon Atlas dispatch
│   │   ├── xq_common.h      # 0-rotr Q2/Q4, 13-tier table, 0x6000/0x4C00, Warp-Chained, FWHT R_64/128/256
│   │   ├── vxq.h            # VXQ v2.1 (Volta sm_70 Quadpair, IDs 80..92)
│   │   ├── vxq_kernels.cuh  # Production Volta sm_70 R=1 dp4a & R=8/16 0x6000 HMMA CUDA kernels
│   │   ├── vxq_v1.h         # Alias header forwarding to standalone `include/vtq/vtq.h` (IDs 64..69)
│   │   ├── atxq.h           # ATXQ v2 (AdaPair-S8 dual u8/s8, IDs 96..108)
│   │   ├── atxq_kernels.cuh # Production sm_80..sm_120a R=1 aligned & R=8..256 Direct-IMMA kernels
│   │   ├── txq.h            # TXQ v1 (Ultra-low-bit W=16 pure-INT8 IH4, IDs 112..117, 0 OutHad)
│   │   ├── txq_kernels.cuh  # Production sm_70..sm_120a TXQ R=1 dp4a & K64-pipelined Direct-IMMA kernels
│   │   ├── axq.h            # AXQ v1 (Ada sm_89) & HXQ v2 (Hopper sm_90a H100/H200 policy)
│   │   ├── bxq.h            # BXQ v1.3 (Blackwell sm_100a/103a/120a MXFP4 id=39/NVFP4/MXFP6/MXFP8)
│   │   └── xq_kv.h          # XQ-KV v2 (Mean-centered spherical 2/3/4-bit + 128/256-dim NVFP4 + QJL KV cache)
│   └── vtq/vtq.h            # Standalone single-header VTQ 1.0/1.1 (`VXQ v1`, GGUF 64..69) codec
├── src/
│   ├── xq_encoder_cuda.cu   # Multi-arch CUDA encoder (VXQ/ATXQ/TXQ/ForgeV2/ForgeV4/BXQ-MXFP4) & `xq_enc_test`
│   └── vtq_encoder_sm70.cu  # Legacy VTQ 1.0 CUDA encoder (`libvtq_enc.so`, `vtq_enc_test`)
├── python/
│   ├── xq/
│   │   ├── codecs.py        # Bit-exact Python/NumPy reference codecs (VXQ/ATXQ/TXQ/BXQ-MXFP4/XQ-KV v2)
│   │   ├── manifest.py      # Portable `xq_manifest.json` schema & I/O
│   │   ├── recommend.py     # 40-GPU Real-Silicon Atlas auto-recipe & XQ-KV v2 recommender (`xq recommend`)
│   │   ├── cli.py           # `python -m xq` CLI (`recommend`, `quantize`, `inspect`, `--self-test`)
│   │   └── forge/           # Curvature, GPTAQ, BCD, PV-XQ v4, SwiGLU transforms, 144-group allocator, healing, & one-click `pipeline.py`
│   ├── vtq_codec.py         # Legacy VTQ 1.0/1.1 Python reference codec
│   └── vtq_mixed_alloc.py   # VTQ 1.1 sensitivity-aware mixed-precision auto-allocator (`--auto-mixed-bpw`)
├── tools/
│   ├── vtq_hf_common.py     # Pure-Python safetensors / GGUF v3 / MXFP4 / FP8 conversion utilities
│   ├── convert_hf_to_vtq.py # Direct HF safetensors -> VTQ GGUF v3 converter (5 model families)
│   └── convert_qwen4_vtq.py # Low-RAM streaming GGUF -> versioned sharded VTQ GGUF v3 converter
├── tests/
│   ├── xq_host_test.cpp     # C++17 host & cross-language bit-exact verifier (incl. TXQ v1, BXQ-MXFP4 & Atlas)
│   ├── vtq_host_test.cpp    # Legacy VTQ 1.0/1.1 C++17 host verifier
│   ├── test_vtq_v11.py      # VTQ 1.1 direct HF converter & --auto-mixed-bpw verification suite
│   ├── test_xq_v3.py        # XQ-Forge v3.0 Fisher-Viterbi, fused allocator, LDLQ & EAR unit tests
│   └── test_xq_v4.py        # XQ v4.0 BXQ-MXFP4, XQ-KV v2, BCD, 144-group allocator & PV-XQ v4 unit tests
├── FORMAT{,.ko,.zh-CN,.ja}.md
├── README{,.ko,.zh-CN,.ja}.md
└── NOTICE / LICENSE
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
