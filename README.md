# VTQ — Volta Tensor-Core Lattice Quantization (`sm_70`)

**Language**: English | [한국어](README.ko.md) &nbsp;·&nbsp; **Specification**: [FORMAT.md](FORMAT.md) | [FORMAT.ko.md](FORMAT.ko.md) &nbsp;·&nbsp; **License**: [Apache-2.0](LICENSE)

**VTQ** is a clean-room, first-principles weight quantization format, header-only C++17/CUDA `sm_70` decoder library, and multi-GPU GGUF v3 conversion engine engineered specifically for the **NVIDIA Volta (`sm_70`: Tesla V100 & Titan V)** microarchitecture.

---

## Why VTQ?

Post-Volta lattice/trellis quantization formats (such as Ampere-targeted `INT8` formats) are designed around `sm_80+` hardware primitives (`mma.sync.m16n8k32.s8`, `cp.async` shared-memory pipelines, and `redux.sync`) and emit `uint8` codes with non-integer centres that require extra FP16 staging or activation-sum (`xsum`) residual correction planes on Volta.

**VTQ 1.0** is designed directly around Volta's native hardware execution model:
- **`125 TFLOPS` FP16 `mma.sync.aligned.m8n8k4` HMMA Tensor Cores** (Quadpair register fragment layout),
- Concurrent **`INT32` + `FP16x2` + `HMMA`** dual/triple-issue execution pipes (`PRMT` `__byte_perm` + `__hsub2`),
- `6 MiB` L2 cache and `96 KiB` shared memory without `cp.async`, and
- 8-wide x86 **AVX2 (`__m256`)** broadcast FMA symmetry for hybrid CPU+GPU 3-tier execution.

---

## Five Core Architectural Innovations

1. **Two-Layer All-Topology Layout (`Canonical 128-Elem GGUF Block` $\leftrightarrow$ `[M=8 × K=128]` Volta Quadpair Super-Tile)**
   - **On Disk (`Layer 1`)**: Row-independent 128-element GGUF blocks (`34..82 B`) remain 100% byte-sliceable across single-GPU 3-tier offload, Pipeline Parallel (`PP`), Tensor/Expert Parallel (`TP+EP` row/column sharding), and asymmetric VRAM setups without re-encoding.
   - **In Memory (`Layer 2`)**: $O(1)$ pure-`memcpy` load-time swizzling (`pack_vtq_matrix_qp`) interleaves 8 output rows across the 32 warp lanes in native `mma.m8n8k4` fragment order (`j = (lane & 3) + 4 * (lane >> 4)`, `q = (lane >> 2) & 3`) with **zero byte overhead** whenever $M \bmod 8 = 0$.
   - Every super-tile (`272..656 B`) has a **16-byte FP16 Scale Plane** and **64-byte-aligned warp-coalesced Payload Planes**, eliminating shared-memory staging (`0 B` SMEM) and warp barriers (`0` `__syncwarp`).
2. **Half-Warp `R_64` Orthonormal Walsh-Hadamard Basis**
   - Splits each 128-element superblock into two independent 64-element signed Walsh-Hadamard blocks (`1/8 = 2^-3` exact power-of-two scaling, zero mantissa rounding), rotating 128 activations across one warp in **4 `__shfl_xor_sync` steps (`mask = 1, 2, 4, 8`)**.
3. **`0-IMUL` 4-State Coupled Companded-$E_8$ (`CCE8`) Lattice Codebooks**
   - Combines the 8D Gosset lattice ($E_8 = D_8 \cup (D_8 + \frac{1}{2})$, 1 coset bit + 1 XOR even-parity bit) with non-linear Gaussian Lloyd-Max quantiles and 4-state radial shell coupling inside each lane's 32-weight slice (zero cross-lane state shuffles, zero 32-bit integer multiplies).
4. **`0x6000` Half-ULP Direct-HMMA Reconstruction (`Zero Centre Residual`, `0 B` `xsum`)**
   - Encodes every signed half-integer quantile $v \in [-63.0, +63.5]$ as an unsigned byte $m = 2(v + 64) \in [2..254]$.
   - Exploiting IEEE-754 binary16's `1 ULP = 0.5` spacing in the `[512, 1024)` exponent band (`0x6000`), one `__byte_perm(m4, 0x60006000u, sel)` + `__hsub2(..., 0x60806080u)` (`576.0`) produces exact zero-centered `half2` HMMA fragments directly in registers (`Residual == 0.0f`).
5. **Closed-Form Conway-Sloane $O(8)$ Viterbi + Block-8 Cholesky LDLQ Encoder**
   - Exact closed-form 4-state Conway-Sloane solver on Volta CUDA (`src/vtq_encoder_sm70.cu`) encodes a full 35B MoE model across 4× V100 GPUs in seconds, with optional Block-8 Cholesky Hessian error feedback for activation-aware low-bit quantization.

---

## Format Ladder (`GGUF Band 64..69`)

| GGUF ID | Format | Disk Block (`128` elems) | Super-Tile (`8×128`) | Effective BPW | Gaussian SQNR | Lane Payload (`32` weights = `4 × E8`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.1 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.7 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~15.9 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.6 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b` `CCE8-B4/B3`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~21.8 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~27.7 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## Empirical Volta `sm_70` Benchmark: `VTQ-5.1bpw` vs `FITQ-5.1bpw`

Measured apples-to-apples on **`2× NVIDIA Tesla V100-SXM2-16GB`** (`GPU A: 1053 MHz HBM2`, `GPU B: 1080 MHz HBM2`, `350 W` power limit so `sw_power_cap` throttling is `< 1%`, `30–53°C`, `ECC DBE = 0`) running **`Qwen4-35B-A3B-KO` (`5.1bpw`)** in **2-GPU Tensor+Expert Parallel (`TP-2`, 100% VRAM resident)** with **`DFlash2-B16`** (`rows=16`, Best-of-3 excluding warmup, `256` tokens, `ctx=4096`).

### 1. `DFlash2-B16` Full-Acceleration (`--relax 0.30`, `pf_hi`, `T=0.0`, `C=1`)

| Workload | NVLink `TP-2` (`FITQ-5.1`) | NVLink `TP-2` (`VTQ-5.1`) | NVLink Gain | PCIe `TP-2` (`FITQ-5.1`) | PCIe `TP-2` (`VTQ-5.1`) | PCIe Gain |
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

### 2. `DFlash2-B16` Exact Lossless (`--no-relax`, `invariance_mismatches = 0`, `C=1`)

| Workload (`T=0.0` / `T=0.7`) | NVLink `TP-2` (`FITQ-5.1`) | NVLink `TP-2` (`VTQ-5.1`) | NVLink Gain | PCIe `TP-2` (`FITQ-5.1`) | PCIe `TP-2` (`VTQ-5.1`) | PCIe Gain |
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

- **Raw (`R=1`, `--no-drafter`) & Pure Prefill (`vx-prefill`, `pf_hi`)**:
  - Raw decode: NVLink `160.36 tok/s` (`VTQ`) vs `164.69 tok/s` (`FITQ`); PCIe `139.68 tok/s` (`VTQ`) vs `143.59 tok/s` (`FITQ`).
  - Pure Prefill (`4K / 16K / 32K`): NVLink **`6,176.7 / 5,824.4 / 5,762.0 tok/s`** (`VTQ`, `~97%` of `FITQ`'s `6,375.4 / 5,997.8 / 5,925.0 tok/s`); PCIe **`3,473.7 / 3,355.1 / 3,334.8 tok/s`** (`VTQ`) vs `4,295.7 / 4,117.2 / 4,081.2 tok/s` (`FITQ`).
  - **Key Takeaway**: Because `VTQ`'s pre-swizzled `[8×128]` Quadpair tiles feed `mma.sync.aligned.m8n8k4` directly without intermediate FP16 dequantization staging, multi-row (`rows=16`) speculative decoding achieves **up to `663.5 tok/s` lossless (`+10% ~ +31.7%` faster than `FITQ`) while drawing `20 ~ 25 W` less GPU power**.

---

## Repository Layout

```text
vtq/
├── include/vtq/vtq.h          # Header-only C++17 host & CUDA sm_70 VTQ 1.0 codec + Quadpair swizzler
├── src/vtq_encoder_sm70.cu    # Multi-GPU Volta CUDA closed-form Conway-Sloane encoder & C ABI
├── python/vtq_codec.py        # Clean-room NumPy reference encoder/decoder & 6-tier bit-exactness suite
├── tools/convert_qwen4_vtq.py # Multi-GPU Q8_0 GGUF -> sharded VTQ 1.0 GGUF v3 converter
├── tests/vtq_host_test.cpp    # Pure C++17 host verification test (alignment, R_64, Quadpair roundtrip)
├── FORMAT.md / FORMAT.ko.md   # Normative binary specification (English / Korean)
├── CMakeLists.txt / Makefile  # CMake & Make build definitions (CUDA sm_70 + host-only mode)
└── LICENSE                    # Apache-2.0 License
```

---

## Build & Quickstart

### 1. Pure Python & Host C++17 Verification (No GPU Required)

```bash
python3 python/vtq_codec.py --self-test

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. Build Volta `sm_70` CUDA Encoder Library & GPU Self-Test

```bash
# Via Make:
make all
./vtq_enc_test 0

# Or via CMake:
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --parallel
./build/vtq_enc_test 0
```

### 3. Convert a `Q8_0` GGUF Model to Multi-Shard `VTQ 1.0` GGUF v3

```bash
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-Q8_0-00001-of-00002.gguf \
  --lib ./libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw \
  --gpus 0,1,2,3
```

---

## Clean-Room Provenance & License

**VTQ 1.0** is an original specification and clean-room implementation built solely on classical public-domain mathematics (Sylvester Walsh-Hadamard transforms, the 8D Gosset $E_8$ lattice and Conway & Sloane 1982 nearest-point decoding, Lloyd-Max quantization, and Cholesky LDL error feedback) and public NVIDIA Volta `sm_70` PTX ISA hardware semantics.

Released under the **[Apache License, Version 2.0](LICENSE)**.
