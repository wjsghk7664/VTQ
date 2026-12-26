# VTQ — Tensor-Core Lattice Quantization (`sm_70` – `sm_120`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/Spec-VTQ%201.0%20%2F%201.1%20%28FORMAT.md%29-2563EB.svg" alt="Spec VTQ 1.0 / 1.1" /></a>
  <a href="#build--quick-start"><img src="https://img.shields.io/badge/CUDA%20Archs-sm__70%20%7C%2075%20%7C%2080%20%7C%2086%20%7C%2089%20%7C%20120-76B900.svg" alt="CUDA Archs sm_70 to sm_120" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

**VTQ** is a clean-room weight quantization format built from first principles for **NVIDIA Volta (`sm_70`: Tesla V100 & Titan V)** and generalized in **VTQ 1.1** across modern CUDA architectures (**`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120` / `sm_120a`**) with 100% bit-exact parity with the VTQ 1.0 `VTQ_T2..VTQ_T5` specification (GGUF types `64..69`).

It ships a header-only C++17/CUDA decoder library, a zero-stack (`STACK:0`, `LOCAL:0`) multi-architecture CUDA encoder library, a zero-`llama.cpp` direct HuggingFace `safetensors` → VTQ GGUF v3 converter covering 5 model families, and a sensitivity-aware mixed-precision auto-allocator (`--auto-mixed-bpw`).

**Jump to:** [Build & Quick Start](#build--quick-start) · [Direct HF Converters](#3-direct-huggingface-safetensors--vtq-gguf-v3-zero-llamacpp) · [Auto-Mixed BPW](#4-sensitivity-aware-mixed-precision-auto-allocator---auto-mixed-bpw) · [Why VTQ?](#why-vtq) · [Format Ladder](#format-ladder-gguf-band-6469) · [GGUF Quality Equivalence](#quality--size-advantage-vs-standard-gguf) · [V100 Benchmarks](#empirical-volta-sm_70-benchmark-vtq-51-vs-fitq-51) · [Spec (`FORMAT.md`)](FORMAT.md)

---

## Build & Quick Start

### 1. Pure Python & Host C++17 Verification (No GPU Required)

```bash
python3 python/vtq_codec.py --self-test
python3 -m unittest discover -s tests -p "test_*.py" -v

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF -DVTQ_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. Multi-Architecture CUDA Encoder Library (`sm_70;75;80;86;89;120` / `120a`)

Exports `vtq128_encode_bf16`, `vtq128_encode_f16`, `vtq128_encode_f32`, `vtq128_encode_q8_0`, `vtq128_encode_mxfp4`, and `vtq128_encode_f32_ldlq` via `extern "C"`. Every kernel compiles warnings-free (`-DVTQ_WERROR=ON`) with `STACK:0` and `LOCAL:0` across all 6 architectures:

```bash
# Via CMake (default builds all 6 architectures: 70;75;80;86;89;120)
cmake -S . -B build -DVTQ_CUDA_ARCHS="70;75;80;86;89;120" -DVTQ_WERROR=ON
cmake --build build --parallel
./build/vtq_enc_test 0

# Blackwell architecture-accelerated target (sm_120a)
cmake -S . -B build-120a -DVTQ_CUDA_ARCHS="70;75;80;86;89;120a" -DVTQ_WERROR=ON
cmake --build build-120a --parallel

# Or via Make (defaults to VTQ_CUDA_ARCHS="70 75 80 86 89 120"; supports legacy CUDA_ARCH=sm_70)
make all
./vtq_enc_test 0
```

### 3. Direct HuggingFace `safetensors` → `VTQ` GGUF v3 (Zero `llama.cpp`)

`tools/convert_hf_to_vtq.py` converts single or sharded HuggingFace / native `safetensors` (`BF16`, `FP16`, `FP32`, `FP8 E4M3FN` + block scales, and OCP `MXFP4` E2M1 + UE8M0) directly into sharded VTQ GGUF v3 without `llama.cpp` or PyTorch. Pass `--lib ./libvtq_enc.so --gpus 0,1,...` for multi-GPU CUDA encoding, or omit `--lib` for the bit-exact CPU-only NumPy backend:

| `--arch` | Model Family | Key Native Features Handled |
| :--- | :--- | :--- |
| `qwen4exp` | **Qwen4-35B-A3B** / Qwen3.8-Flash-Next | Hybrid GDN (`-exp(A_log)`) + QSA + Indexer + HyperConnections + 3D MoE + PLE |
| `hy_v4_flash` | **Hy4.1-flash** | Hybrid Gated-MLA (DSA/SWA), `kv_b_proj` → `attn_k_b`/`attn_v_b` split, iHC, LatentMoE, Engram |
| `mistral5` | **Mistral-5** (`Nano-95B` & `Flash-422B`) | `params.json`/`config.json`, `tekken.json`, GDP + DSA + WideRes, uniform & ragged dead-neuron-pruned `ffn_exp_ff` (128-aligned) + MXFP4 |
| `deepseek_v41` | **DeepSeek-V4.1** (`ds41`) | CSA2 + mHC + FP8 32×32 dense projections + MXFP4/BF16 routed MoE (`w1/w3/w2`) + Engram |
| `gemma4` | **Gemma-4** (`26B-A4B` MoE & Dense) | SWA + Global `K==V` (`v_proj` omission), proportional RoPE, direct RMSNorm, router/expert scales, `layer_scalar` |

```bash
# Auto-detect architecture and convert directly from HF safetensors (GPU accelerated)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# CPU-only bit-exact conversion (omit --lib)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-4.1bpw \
  --arch auto --tier 4.1bpw
```

### 4. Sensitivity-Aware Mixed-Precision Auto-Allocator (`--auto-mixed-bpw`)

Synthesizes per-layer / per-tensor mixed VTQ recipes (`VTQ_T2..VTQ_T5`, e.g., `422B VTQ-mixed-160g`; optional per-expert `expert_scores` / `expert_popularity` profiles are aggregated onto each 3D MoE tensor) automatically from a `--target-bpw` or `--target-gb` budget while strictly protecting norms, biases, routers, embeddings, `lm_head`, hyper-connection/wide-residual control weights, and non-128-aligned tensors, and keeping paired `ffn_gate_exps`/`ffn_up_exps` tensors tier-matched:

```bash
# Synthesize a 160 GB mixed-precision VTQ checkpoint directly from HF safetensors
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/Mistral5-Flash-422B \
  --out-dir /path/to/Mistral5-Flash-422B-VTQ-160G \
  --auto-mixed-bpw --target-gb 160.0 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# Or target an exact effective BPW with an optional activation/Hessian sensitivity JSON profile
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-mixed-3.4bpw \
  --auto-mixed-bpw --target-bpw 3.4 \
  --sensitivity-json /path/to/sensitivity.json \
  --lib ./build/libvtq_enc.so --gpus 0,1
```

### 5. Convert an Existing `BF16` / `FP16` / `Q8_0` GGUF Master to Versioned `VTQ`

Passing shard 1 (`*-00001-of-0000N.gguf`) auto-discovers sibling shards and streams conversion with bounded host RAM (supports both legacy manual `--tier` flags and `--auto-mixed-bpw --target-bpw/--target-gb`):

```bash
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# Launch serving engine under a shared `.reader.lock` lease (protects active version from `--keep-versions` pruning)
python3 tools/convert_qwen4_vtq.py \
  --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto

# Or resolve the active version-unique shard-1 path (in Python, use `with hold_serving_version(out_dir):`)
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
```

> [!NOTE]
> **Migrating legacy flat checkpoints**
>
> Legacy directories whose `.gguf` shards live directly at the root of `--out-dir` (without `.vtq_versions/`) cannot be overwritten in-place.
>
> Publish into a fresh versioned `--out-dir` and switch to `--exec-serving` or `--resolve-serving-path`.

---

## Why VTQ?

Ampere-era lattice/trellis formats assume `sm_80+` hardware (`INT8 IMMA`, `cp.async`, `redux.sync`) and emit non-integer-centered `uint8` codes.

On Volta, that forces extra FP16 staging or `xsum` residual planes — whereas **VTQ 1.0/1.1** targets Volta's native hardware directly while encoding cleanly across `sm_70` through `sm_120`:

- **`125 TFLOPS` FP16 `mma.sync.aligned.m8n8k4` HMMA Tensor Cores** (direct Quadpair fragment layout).
- **Concurrent `INT32` + `FP16x2` + `HMMA` issue pipes** (`PRMT` `__byte_perm` + `__hsub2`).
- **`0 B` SMEM staging & `0` `__syncwarp`** tailored to Volta's `6 MiB` L2 and `96 KiB` SMEM (no `cp.async`).
- **8-wide x86 AVX2 (`__m256`)** broadcast FMA symmetry for hybrid CPU+GPU 3-tier execution.

### Five Core Architectural Innovations

1. **Two-Layer All-Topology Layout (`128-Elem GGUF Block` $\leftrightarrow$ `[8×128]` Quadpair Super-Tile)**
   - **Disk (`Layer 1`)**: Row-independent 128-elem blocks (`34..82 B`) stay 100% byte-sliceable across offload, `PP`, and `TP+EP` without re-encoding.
   - **Memory (`Layer 2`)**: $O(1)$ load-time `memcpy` swizzle (`pack_vtq_matrix_qp`) maps 8 rows to `mma.m8n8k4` lanes with `0 B` overhead (`16 B` FP16 Scale + `64 B`-aligned Payloads).
2. **Half-Warp `R_64` Orthonormal Walsh-Hadamard Basis**
   - Splits 128 elements into two 64-elem signed WHT blocks (`1/8 = 2^-3` exact scaling), rotating across one warp in **4 `__shfl_xor_sync` steps** (`mask = 1, 2, 4, 8`).
3. **`0-IMUL` 4-State Coupled Companded-$E_8$ (`CCE8`) Codebooks**
   - Combines 8D Gosset lattice ($E_8 = D_8 \cup (D_8 + \frac{1}{2})$), Gaussian Lloyd-Max quantiles, and intra-lane 4-state shell coupling.
   - Requires zero cross-lane shuffles and zero 32-bit `IMUL` instructions.
4. **`0x6000` Half-ULP Direct-HMMA Reconstruction (`0 B` `xsum`)**
   - Encodes half-integers $v \in [-63.0, +63.5]$ as $m = 2(v + 64) \in [2..254]$, exploiting binary16 `1 ULP = 0.5` in `[512, 1024)` (`0x6000`).
   - `__byte_perm` + `__hsub2(..., 0x60806080u)` produces exact zero-centered `half2` fragments directly in registers.
5. **Zero-Stack Closed-Form Conway-Sloane $O(8)$ Viterbi + Cholesky LDLQ Encoder**
   - Multi-architecture CUDA solver (`src/vtq_encoder_sm70.cu`, `STACK:0`/`LOCAL:0` across `sm_70..sm_120`/`120a`) with 6-point multi-scale search and 2-pass monotonic FP16 scale refit.
   - Supports direct `BF16`, `FP16`, `FP32`, `Q8_0`, OCP `MXFP4`, and optional causal `LDLQ` Hessian feedback (`vtq128_encode_f32_ldlq`).

---

## Format Ladder (`GGUF Band 64..69`)

| GGUF ID | Format | Disk Block (`128` elems) | Super-Tile (`8×128`) | Effective BPW | Gaussian SQNR | Lane Payload (`32` weights = `4 × E8`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.2 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.8 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~16.2 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.9 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~22.3 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~28.4 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## Quality & Size Advantage vs Standard GGUF

**VTQ delivers `1 to 1.5` higher GGUF quality tiers at a smaller footprint**:

- **Minimal Scale Overhead (`0.125 bpw`)**: `94–98%` of every byte holds weights (vs `0.44–1.56 bpw` overhead in `Q*_0`/`Q*_K`).
- **`R_64` Outlier Equalization**: Spreads heavy-tailed LLM outliers (`kurtosis > 90`) into near-Gaussian coordinates.
- **`CCE8` Lattice + Optional `LDLQ`**: Adds **`+2.0 to +3.4 dB`** layer-output `WX SQNR` with Hessian calibration.

| VTQ Tier | BPW | Plain `WX SQNR` | `+LDLQ` `WX SQNR` | Equivalent GGUF Grade | Size Savings & Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`VTQ_T5`** | **`5.125`** | **`28.47 dB`** | **`31.81 dB`** | `> Q5_K_M` plain / **`> Q6_K`** w/ LDLQ | **`-21.9%`** vs `Q6_K`, **`-39.7%`** vs `Q8_0`; saturates `DFlash2` ($\mathbb{E}[\tau]=9.00\text{–}9.22$) |
| **`VTQ_T4`** | **`4.125`** | **`22.41 dB`** | **`25.65 dB`** | `> Q5_0` plain / **`Q5_K_M`** w/ LDLQ | **`-8.3%`** vs `Q4_K_M` (already beats `Q5_0`), **`-25.0%`** vs `Q5_K_M` |
| **`VTQ_T3P5`** | **`3.625`** | **`19.25 dB`** | **`22.51 dB`** | Near-`Q4_K_M` / **`> Q5_0`** w/ LDLQ | `+3.7 dB` over `Q4_0` plain; **`-34.1%`** smaller than `Q5_0` w/ LDLQ |
| **`VTQ_T3`** | **`3.125`** | **`16.56 dB`** | **`19.87 dB`** | `> Q3_K_M & Q4_0` / **`Q4_K_M`** w/ LDLQ | **`-9.1%`** vs `Q3_K_M`; **`-30.6%`** smaller than `Q4_K_M` w/ LDLQ |
| **`VTQ_T2P5`** | **`2.625`** | **`13.15 dB`** | **`16.55 dB`** | `Q3_K_M`–`Q4_0` at `Q2_K` size | Same `2.625 bpw` as `Q2_K` with **`+5.8 to +9.2 dB`** higher SQNR |
| **`VTQ_T2`** | **`2.125`** | **`10.53 dB`** | **`14.13 dB`** | Above `Q2_K` *(near `Q3_K_M` w/ LDLQ)* | **`-19.0%`** smaller than `Q2_K` |

> **Reference `WX SQNR`** on heavy-tailed LLM MoE weights (`kurtosis = 92.8`):
>
> - `Q2_K`: `7.39 dB` (`2.625`) · `Q3_K_M`: `15.25` (`3.438`) · `Q4_0`: `15.56` (`4.50`) · `Q4_K_M`: `20.08` (`4.50`)
>
> - `Q5_0`: `21.97` (`5.50`) · `Q5_K_M`: `25.99` (`5.50`) · `Q6_K`: `30.53` (`6.563`) · `Q8_0`: `40.19 dB` (`8.50 bpw`)

---

## Empirical Volta `sm_70` Benchmark: `VTQ-5.1` vs `FITQ-5.1`

Apples-to-apples benchmark on **`2× Tesla V100-SXM2-16GB`** running **`Qwen4-35B-A3B-KO` (`5.1bpw`)** in `TP-2` (`100%` VRAM):

- **Hardware & Run Setup**: `GPU A: 1053 MHz`, `GPU B: 1080 MHz`, `350 W` cap, `30–53°C`, `ECC DBE = 0`; **`DFlash2-B16`** (`rows=16`, Best-of-3, `256` tokens, `ctx=4096`).
- **Key Takeaway**: Direct `[8×128]` Quadpair → `m8n8k4` reaches **`663.5 tok/s` lossless** (`+10% ~ +31.7%` faster than `FITQ`) at **`20–25 W` lower GPU power**.
- **Raw Decode (`R=1`)**: `160.36` vs `164.69 tok/s` (NVLink); `139.68` vs `143.59 tok/s` (PCIe).
- **Pure Prefill (`4K / 16K / 32K`)**:
  - **NVLink**: **`6,176.7 / 5,824.4 / 5,762.0 tok/s`** (`~97%` of `FITQ`'s `6,375.4 / 5,997.8 / 5,925.0`).
  - **PCIe**: **`3,473.7 / 3,355.1 / 3,334.8 tok/s`** (vs `FITQ` `4,295.7 / 4,117.2 / 4,081.2`).

### 1. `DFlash2-B16` Exact Lossless (`--no-relax`, `invariance_mismatches = 0`, `C=1`)

| Workload (`T=0.0` / `T=0.7`) | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL Gain | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN Struct (`T=0.0`)** | `595.86` ($\tau=8.79$) | **`663.50`** ($\tau=9.00$) | **`+11.4%`** | `522.11` ($\tau=8.90$) | **`559.47`** ($\tau=8.90$) | **`+7.2%`** |
| **KO Struct (`T=0.0`)** | `601.74` ($\tau=9.11$) | **`662.93`** ($\tau=9.11$) | **`+10.2%`** | `517.68` ($\tau=9.11$) | **`574.30`** ($\tau=9.00$) | **`+10.9%`** |
| **EN Code (`T=0.0`)** | `571.87` ($\tau=9.11$) | **`625.79`** ($\tau=9.22$) | **`+9.4%`** | `497.02` ($\tau=8.90$) | **`542.57`** ($\tau=7.89$) | **`+9.2%`** |
| **KO Code (`T=0.0`)** | `615.99` ($\tau=8.60$) | **`646.49`** ($\tau=7.65$) | **`+5.0%`** | `460.54` ($\tau=6.95$) | **`559.60`** ($\tau=8.32$) | **`+21.5%`** |
| **EN JSON Free (`T=0.0`)** | `363.19` ($\tau=4.18$) | **`445.62`** ($\tau=4.84$) | **`+22.7%`** | `341.66` ($\tau=4.40$) | **`374.05`** ($\tau=4.64$) | **`+9.5%`** |
| **KO JSON Free (`T=0.0`)** | `445.92` ($\tau=5.93$) | **`492.62`** ($\tau=5.50$) | **`+10.5%`** | `389.04` ($\tau=5.84$) | `369.22` ($\tau=4.72$) | `-5.1%` |
| **EN JSON Guided (`T=0.0`)** | `301.00` ($\tau=4.25$) | **`312.42`** ($\tau=4.45$) | **`+3.8%`** | `260.06` ($\tau=4.18$) | **`293.58`** ($\tau=4.64$) | **`+12.9%`** |
| **KO JSON Guided (`T=0.0`)** | `310.67` ($\tau=4.64$) | **`328.57`** ($\tau=4.66$) | **`+5.8%`** | `288.18` ($\tau=4.81$) | **`326.61`** ($\tau=5.88$) | **`+13.3%`** |
| **EN Struct (`T=0.7`)** | `547.47` ($\tau=8.50$) | **`599.63`** ($\tau=8.69$) | **`+9.5%`** | `471.78` ($\tau=8.90$) | **`506.80`** ($\tau=8.79$) | **`+7.4%`** |
| **KO Struct (`T=0.7`)** | `556.95` ($\tau=9.11$) | **`614.76`** ($\tau=9.11$) | **`+10.4%`** | `472.14` ($\tau=8.90$) | **`498.37`** ($\tau=8.90$) | **`+5.6%`** |
| **KO Code (`T=0.7`)** | `526.17` ($\tau=8.23$) | **`586.11`** ($\tau=8.60$) | **`+11.4%`** | `398.53` ($\tau=6.89$) | **`506.24`** ($\tau=8.90$) | **`+27.0%`** |
| **KO JSON Free (`T=0.7`)** | `410.45` ($\tau=5.93$) | **`491.21`** ($\tau=6.59$) | **`+19.7%`** | `346.14` ($\tau=5.93$) | **`410.47`** ($\tau=6.32$) | **`+18.6%`** |
| **Peak Card Power** | `327.0 / 348.9 W` | **`304.2 / 324.4 W`** | **`-24.5 W`** | `286.7 / 314.9 W` | **`262.1 / 296.0 W`** | **`-24.6 W`** |

### 2. `DFlash2-B16` Full-Acceleration (`--relax 0.30`, `pf_hi`, `T=0.0`, `C=1`)

| Workload | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL Gain | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN Structured** | `592.45 tok/s` | **`653.04 tok/s`** | **`+10.2%`** | `524.41 tok/s` | **`559.65 tok/s`** | **`+6.7%`** |
| **EN Code** | `584.74 tok/s` | **`643.34 tok/s`** | **`+10.0%`** | `494.70 tok/s` | **`568.32 tok/s`** | **`+14.9%`** |
| **EN JSON** | `396.02 tok/s` | **`451.74 tok/s`** | **`+14.1%`** | `341.85 tok/s` | **`384.44 tok/s`** | **`+12.5%`** |
| **EN Prose** | `352.22 tok/s` | **`355.45 tok/s`** | **`+0.9%`** | `295.55 tok/s` | **`315.97 tok/s`** | **`+6.9%`** |
| **KO Structured** | `598.54 tok/s` | **`656.77 tok/s`** | **`+9.7%`** | `510.12 tok/s` | **`558.28 tok/s`** | **`+9.4%`** |
| **KO Code** | `611.86 tok/s` | **`660.45 tok/s`** | **`+7.9%`** | `510.04 tok/s` | **`557.95 tok/s`** | **`+9.4%`** |
| **KO JSON** | `431.35 tok/s` | **`568.08 tok/s`** | **`+31.7%`** | `373.84 tok/s` | **`452.85 tok/s`** | **`+21.1%`** |
| **KO Prose** | `282.24 tok/s` | `280.02 tok/s` | `-0.8%` | `245.63 tok/s` | **`277.44 tok/s`** | **`+13.0%`** |
| **Peak Card Power** | `322.6 / 341.7 W` | **`299.0 / 318.7 W`** | **`-23.0 W`** | `280.3 / 307.3 W` | **`260.4 / 297.7 W`** | **`-19.9 W`** |

---

## Repository Layout

```text
vtq/
├── include/vtq/vtq.h          # Header-only C++17 host & CUDA VTQ 1.0/1.1 codec + Quadpair swizzler
├── src/vtq_encoder_sm70.cu    # Zero-stack multi-arch CUDA encoder (sm_70..120/120a: BF16/FP16/FP32/Q8_0/MXFP4 + LDLQ)
├── python/vtq_codec.py        # Clean-room NumPy reference encoder/decoder (Layer-1/Layer-2 + LDLQ)
├── python/vtq_mixed_alloc.py  # Sensitivity-aware mixed-precision rate-distortion bit-budget allocator (--auto-mixed-bpw)
├── tools/vtq_hf_common.py     # Zero-llama.cpp pure-Python safetensors/GGUF v3/tokenizer/Q8_0/MXFP4/FP8 engine
├── tools/convert_hf_to_vtq.py # Direct HF safetensors -> VTQ GGUF v3 converter (qwen4exp/hy_v4_flash/mistral5/deepseek_v41/gemma4)
├── tools/convert_qwen4_vtq.py # Low-RAM streaming GGUF -> versioned sharded VTQ GGUF v3 converter
├── tests/vtq_host_test.cpp    # C++17 host verification + Python<->C++ canonical bit-exact parity test
├── tests/test_vtq_v11.py      # End-to-end verification for all 6 VTQ tiers, 5 HF model families, and --auto-mixed-bpw
├── FORMAT.md / FORMAT.ko.md   # Normative binary specification (English / Korean)
├── CMakeLists.txt / Makefile  # Multi-arch CMake & Make build definitions (VTQ_CUDA_ARCHS + VTQ_WERROR + host-only mode)
├── NOTICE                     # Clean-room provenance & algorithmic acknowledgments
└── LICENSE                    # Apache-2.0 License
```

---

## Clean-Room Provenance & License

**VTQ 1.0 / 1.1** is an original specification and clean-room implementation built solely on public-domain mathematics and public NVIDIA PTX ISA semantics.

Its design draws on Sylvester Walsh-Hadamard transforms, 8D Gosset $E_8$ lattice (Conway-Sloane 1982 decoding), Lloyd-Max quantization, Cholesky LDL error feedback, and Lagrangian rate-distortion bit allocation (with sensitivity-guided mixed-precision workflow conceptually inspired by `Morrowmake/fitq`, Apache-2.0; see [`NOTICE`](NOTICE)).

Released under the **[Apache License, Version 2.0](LICENSE)**.
