# VTQ — Volta Tensor-Core Lattice Quantization (`sm_70`)

**Language**: English | [한국어](README.ko.md) &nbsp;·&nbsp; **Specification**: [FORMAT.md](FORMAT.md) | [FORMAT.ko.md](FORMAT.ko.md) &nbsp;·&nbsp; **License**: [Apache-2.0](LICENSE)

**VTQ** is a clean-room, first-principles weight quantization format (`VTQ 1.0` wire specification + **`VTQ 1.1` importance-weighted & Pareto-knapsack encoder**), header-only C++17/CUDA `sm_70` decoder library, and multi-GPU GGUF v3 conversion engine engineered specifically for the **NVIDIA Volta (`sm_70`: Tesla V100 & Titan V)** microarchitecture.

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
5. **Multi-Scale Closed-Form Conway-Sloane $O(8)$ Viterbi + Causal Cholesky LDLQ Encoder**
   - Exact closed-form 4-state Conway-Sloane CUDA solver (`src/vtq_encoder_sm70.cu`) with a 6-point multi-scale candidate grid + 2-pass monotonic least-squares FP16 scale refit directly encodes `BF16`, `FP16`, `FP32`, or `Q8_0` masters across multiple V100 GPUs in seconds, with optional causal reverse-Cholesky `LDLQ` Hessian error feedback (`vtq128_encode_f32_ldlq`).

---

## Format Ladder (`GGUF Band 64..69`)

| GGUF ID | Format | Disk Block (`128` elems) | Super-Tile (`8×128`) | Effective BPW | Gaussian SQNR | Lane Payload (`32` weights = `4 × E8`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.2 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.8 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~16.2 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.9 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b` `CCE8-B4/B3`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~22.3 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~28.4 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## What's New in `VTQ 1.1`: Zero-Overhead `--imatrix` & `--knapsack` Bit Allocation

**`VTQ 1.1`** upgrades the quantization solver and model-level bit allocator while maintaining **100.0% wire-format compatibility** with GGUF types `64..69` (`VTQ_T2 .. VTQ_T5`):
- **`0` extra metadata bytes & `0` runtime kernel changes**: `include/vtq/vtq.h` and existing `sm_70` HMMA inference kernels execute `VTQ 1.1` checkpoints at identical peak speed and bit-exactness.
- **`100%` backward-compatible CLI**: omitting `--imatrix` and `--knapsack` preserves exact `VTQ 1.0` conversion behavior and manifests.

### 1. Kronecker-Hadamard `R_64` Activation-Weighted Lattice Search (`--imatrix`)

Given per-channel input activation second moments $h_k = \mathbb{E}[x_k^2] > 0$ (loaded from `llama.cpp` `imatrix.dat`, GGUF `imatrix` `*.in_sum2` / `*.counts`, or `.json` / `.npy` / `.npz` in 1D `(K,)` or 2D `(n_experts, K)` MoE layout), `VTQ 1.1` directly minimizes expected layer-output reconstruction error:

$$\mathbb{E}\!\left[\|(W - \hat{W})x\|_2^2\right] = \|(W - \hat{W})\operatorname{diag}(\sqrt{h})\|_F^2 = \sum_b \|(u_b - d_b \hat{u}_b)\|_{G_b}^2, \quad G_b = R_{64}\operatorname{diag}(h_b)R_{64}^\top$$

Because every entry of $R_{64} = \frac{1}{8} H_{64} D(s_{64})$ has uniform magnitude $\frac{1}{8}$, every diagonal entry of $G_b$ collapses to the scalar mean $\bar{h}_b = \frac{1}{64}\sum_{k=0}^{63} h_{b,k}$ — making naive diagonal weighting in rotated space mathematically equivalent to unweighted quantization. Instead, `VTQ 1.1` exploits the Kronecker factorization $H_{64} = H_8 \otimes H_8 = H_4 \otimes H_{16}$ and $s_k^2 = 1$:
- **Exact $G_8$ Gosset $E_8$ Parity-Codebook Re-Ranking**: Every 8D step sub-metric diagonalizes analytically as $G_8 = \frac{1}{8} H_8 \operatorname{diag}(\bar{h}^{\text{mod8}}) H_8$ where $\bar{h}^{\text{mod8}}_j = \frac{1}{8}\sum_{c=0}^7 h_{8c+j}$, enabling fast pre-screened parity-codebook candidate re-ranking and 4-state trellis DP under exact intra-step off-diagonal coupling.
- **Analytical $G_{16}^{-1}$ Slice-32 Block Coordinate Descent (BCD)**: Every 16D half-slice block has closed-form inverse $G_{16}^{-1} = \frac{1}{16} H_{16} \operatorname{diag}(1/\bar{h}^{\text{mod16}}) H_{16}$, allowing register-resident Gauss-Seidel BCD across coupled 8D steps inside each 32-weight slice (`0 B` local-memory spill on `sm_70`).
- **Closed-Form Input-Space Weighted FP16 Scale**: After rotating $\hat{u}$ back via $q = R_{64}^\top \hat{u}$, each 128-element superblock receives the exact activation-weighted scale $d^* = \operatorname{fp16}\!\left(\frac{\sum_{k=0}^{127} h_k w_k q_k}{\sum_{k=0}^{127} h_k q_k^2}\right)$.

Verified on **`NVIDIA Tesla V100-SXM2-16GB` (`sm_70`)** via `./vtq_enc_test 0` (`M=512, K=1024`, heavy-tailed channel activation spectrum):

| GGUF ID | Format (`bpw`) | `VTQ 1.0` `h-SQNR` | `VTQ 1.1 --imatrix` `h-SQNR` | Single-Tensor `h-SQNR` Gain |
| :---: | :--- | :---: | :---: | :---: |
| `64` | `VTQ_T2` (`2.125`) | `10.63 dB` | **`19.14 dB`** | **`+8.50 dB`** |
| `65` | `VTQ_T2P5` (`2.625`) | `13.74 dB` | **`21.89 dB`** | **`+8.14 dB`** |
| `66` | `VTQ_T3` (`3.125`) | `16.10 dB` | **`25.05 dB`** | **`+8.96 dB`** |
| `67` | `VTQ_T3P5` (`3.625`) | `18.85 dB` | **`27.84 dB`** | **`+8.99 dB`** |
| `68` | `VTQ_T4` (`4.125`) | `22.54 dB` | **`31.13 dB`** | **`+8.59 dB`** |
| `69` | `VTQ_T5` (`5.125`) | `29.00 dB` | **`37.21 dB`** | **`+8.21 dB`** |

### 2. Sensitivity-Guided Optimal Mixed-Tier Knapsack Allocation (`--knapsack` / `--target-bpw`)

Instead of relying solely on fixed regex/role tables, `--knapsack` evaluates each quantizable tensor's true reconstruction distortion $E_i(t)$ across all 6 tiers $t \in \{\text{T2, T2P5, T3, T3P5, T4, T5}\}$ (`imatrix`-weighted when `--imatrix` is provided, or Frobenius distortion when data-free) against byte cost $B_i(t)$:
- **Exact `8 B`-GCD Dynamic Programming + Lagrangian Convex-Hull Fallback**: Because all VTQ 128-element block sizes (`34, 42, 50, 58, 66, 82 B`) differ from `VTQ_T2` by integer multiples of `8 B`, factoring $\gcd_g(8 \cdot N_{\text{blocks},g})$ yields an exact 1D Multi-Choice Knapsack DP table solved in milliseconds (with a Lagrangian lower-convex-hull + slack/swap heuristic fallback for mega-scale prime-GCD grids).
- **Automatic MoE `gate/up` Pairing**: Paired `(blk.L.ffn_gate_exps, blk.L.ffn_up_exps)` tensors in each layer are automatically tied into a joint knapsack decision item, preserving co-tiered fused `gate+up` kernel invariants while freely adapting bitrates across layers and `ffn_down_exps`.

### 3. Reproducible Multi-Layer MoE Quality Benchmark (`tests/test_vtq_1_1.py --benchmark`)

Measured on a 4-layer Pre-RMSNorm SwiGLU MoE trunk (`12` quantizable 3D expert tensors, heavy-tailed weights + power-law channel activation variance + depth sensitivity) at **strictly identical byte budgets (`bpw`)**:

| Byte Budget (`bpw`) | Method | `h-SQNR` (`dB`) | Multi-Layer Output `MSE` | Softmax `KL-Div` (`nats`) |
| :---: | :--- | :---: | :---: | :---: |
| **`2.458 bpw`**<br>*(Sub-`T2P5`)* | `VTQ 1.0` Baseline<br>`VTQ 1.1 --knapsack` *(Data-Free)*<br>`VTQ 1.1 --imatrix` *(Fixed Tier)*<br>**`VTQ 1.1 --imatrix + --knapsack`** | `12.55 dB`<br>`12.61 dB`<br>`21.96 dB`<br>**`25.91 dB` (`+13.36 dB`)** | `3.597e+00`<br>`2.591e+00`<br>`8.390e-01`<br>**`2.124e-01` (`16.9×` lower)** | `3.359e-01`<br>`2.629e-01`<br>`8.419e-02`<br>**`3.622e-02` (`9.3×` lower)** |
| **`2.792 bpw`**<br>*(`2.8bpw` Preset)* | `VTQ 1.0` Baseline<br>`VTQ 1.1 --knapsack` *(Data-Free)*<br>`VTQ 1.1 --imatrix` *(Fixed Tier)*<br>**`VTQ 1.1 --imatrix + --knapsack`** | `14.68 dB`<br>`14.99 dB`<br>`24.54 dB`<br>**`28.99 dB` (`+14.31 dB`)** | `2.070e+00`<br>`1.363e+00`<br>`4.244e-01`<br>**`1.189e-01` (`17.4×` lower)** | `2.378e-01`<br>`1.395e-01`<br>`4.838e-02`<br>**`1.890e-02` (`12.6×` lower)** |
| **`3.292 bpw`**<br>*(`3.4bpw` Preset)* | `VTQ 1.0` Baseline<br>`VTQ 1.1 --knapsack` *(Data-Free)*<br>`VTQ 1.1 --imatrix` *(Fixed Tier)*<br>**`VTQ 1.1 --imatrix + --knapsack`** | `17.65 dB`<br>`16.83 dB`<br>`27.57 dB`<br>**`32.50 dB` (`+14.85 dB`)** | `1.062e+00`<br>`1.132e+00`<br>`1.850e-01`<br>**`5.613e-02` (`18.9×` lower)** | `1.028e-01`<br>`1.355e-01`<br>`2.776e-02`<br>**`9.780e-03` (`10.5×` lower)** |
| **`3.625 bpw`**<br>*(`3.7bpw` Preset)* | `VTQ 1.0` Baseline<br>`VTQ 1.1 --knapsack` *(Data-Free)*<br>`VTQ 1.1 --imatrix` *(Fixed Tier)*<br>**`VTQ 1.1 --imatrix + --knapsack`** | `18.73 dB`<br>`19.47 dB`<br>`29.64 dB`<br>**`34.60 dB` (`+15.87 dB`)** | `8.430e-01`<br>`6.140e-01`<br>`1.355e-01`<br>**`3.796e-02` (`22.2×` lower)** | `1.010e-01`<br>`5.774e-02`<br>`2.258e-02`<br>**`6.873e-03` (`14.7×` lower)** |
| **`4.125 bpw`**<br>*(`4.2bpw` Preset)* | `VTQ 1.0` Baseline<br>`VTQ 1.1 --knapsack` *(Data-Free)*<br>`VTQ 1.1 --imatrix` *(Fixed Tier)*<br>**`VTQ 1.1 --imatrix + --knapsack`** | `22.66 dB`<br>`23.36 dB`<br>`32.86 dB`<br>**`36.98 dB` (`+14.32 dB`)** | `4.488e-01`<br>`1.719e-01`<br>`6.140e-02`<br>**`2.442e-02` (`18.4×` lower)** | `3.153e-02`<br>`2.333e-02`<br>`9.059e-03`<br>**`4.889e-03` (`6.5×` lower)** |
| **`4.458 bpw`**<br>*(`4.5bpw` Preset)* | `VTQ 1.0` Baseline<br>`VTQ 1.1 --knapsack` *(Data-Free)*<br>`VTQ 1.1 --imatrix` *(Fixed Tier)*<br>**`VTQ 1.1 --imatrix + --knapsack`** | `25.63 dB`<br>`23.43 dB`<br>`33.95 dB`<br>**`38.10 dB` (`+12.47 dB`)** | `3.587e-01`<br>`1.548e-01`<br>`5.732e-02`<br>**`1.961e-02` (`18.3×` lower)** | `2.449e-02`<br>`2.067e-02`<br>`8.198e-03`<br>**`2.981e-03` (`8.2×` lower)** |

> *Note on Data-Free `--knapsack`*: Without `--imatrix`, the knapsack solver minimizes unweighted Frobenius error $\|W - \hat{W}\|_F^2$, which lowers Output MSE at `2.46, 2.79, 3.63, 4.13, 4.46 bpw` whenever weight norm aligns with layer sensitivity, whereas at `3.29 bpw` the static heuristic's bias toward `ffn_down_exps` slightly outperforms unweighted norm allocation under strongly anisotropic activations. Providing `--imatrix` informs both the inner lattice search and the outer knapsack distortion table of actual channel activation energy, delivering **`+12.5 to +15.9 dB` `h-SQNR` and `16.9× to 22.2×` lower Output MSE** across every bitrate (`VTQ 1.1 @ 2.458 bpw` surpasses uncalibrated `VTQ 1.0 @ 4.458 bpw` at **`-44.9%` smaller byte size**).

---

## Quality & Size Advantage: Standard GGUF Tier Equivalence (`Q2_K` – `Q8_0`)

Beyond raw Volta Tensor Core throughput, **VTQ delivers `1 to 1.5` higher GGUF quality tiers at a smaller byte footprint** for three structural reasons:
1. **Minimal Scale Overhead (`0.125 bpw`)**: A single FP16 scale per 128-element superblock costs only `0.125 bpw` (vs. `0.44 – 1.56 bpw` of nested sub-block scales/mins in standard `Q*_0` / `Q*_K` formats), dedicating `94% – 98%` of every byte to actual weight information.
2. **Orthonormal `R_64` Outlier Equalization**: Dual-block signed Walsh-Hadamard rotation spreads heavy-tailed LLM channel outliers (`kurtosis > 90`) into near-Gaussian coordinates, preventing the sub-block dynamic-range collapse seen in uniform scalar formats such as `Q4_0`.
3. **Coupled Companded-$E_8$ Lattice + Optional `LDLQ` Hessian Feedback**: Combine dense 8D Gosset sphere-packing with Gaussian Lloyd-Max quantiles (`+2.0 – 3.4 dB` further layer-output `WX` SQNR gain when calibrated with `LDLQ`).

Evaluated on heavy-tailed LLM MoE weights (`kurtosis = 92.8`, correlated channel activations; standard GGUF `WX SQNR` references: `Q2_K 7.39 dB` @ `2.625 bpw`, `Q3_K_M 15.25 dB` @ `3.438 bpw`, `Q4_0 15.56 dB` @ `4.50 bpw`, `Q4_K_M 20.08 dB` @ `4.50 bpw`, `Q5_0 21.97 dB` @ `5.50 bpw`, `Q5_K_M 25.99 dB` @ `5.50 bpw`, `Q6_K 30.53 dB` @ `6.563 bpw`, `Q8_0 40.19 dB` @ `8.50 bpw`):

| VTQ Tier | Effective BPW | Plain Output `WX SQNR` | `+LDLQ` Output `WX SQNR` | Equivalent Standard GGUF Quality Grade & Size Savings |
| :--- | :---: | :---: | :---: | :--- |
| **`VTQ_T5`** | **`5.125`** | **`28.47 dB`** | **`31.81 dB`** | **`Q6_K` to `Q8_0` bracket (`> Q5_K_M` plain, `> Q6_K` with `LDLQ`)**<br>Exceeds `Q5_K_M` (`25.99 dB`) by `+2.5 dB` uncalibrated and surpasses `Q6_K` (`30.53 dB`) with `LDLQ` at **`-21.9%` smaller size than `Q6_K`** (`-39.7%` vs `Q8_0`; saturates `DFlash2-B16` speculative acceptance at $\mathbb{E}[\tau] = 9.00\text{–}9.22$) |
| **`VTQ_T4`** | **`4.125`** | **`22.41 dB`** | **`25.65 dB`** | **`Q5_0+` to `Q5_K_M` grade**<br>`-8.3%` smaller than `Q4_K_M` (`4.50 bpw`, `20.08 dB`) while already beating `Q5_0` (`21.97 dB`) uncalibrated and matching `Q5_K_M` (`-25.0%` size reduction) with `LDLQ` |
| **`VTQ_T3P5`** | **`3.625`** | **`19.25 dB`** | **`22.51 dB`** | **Near-`Q4_K_M` plain / `> Q5_0` with `LDLQ`**<br>Outperforms `Q4_0` (`4.50 bpw`, `15.56 dB`) by `+3.7 dB` uncalibrated and exceeds `Q5_0` at **`-34.1%` smaller size** with `LDLQ` |
| **`VTQ_T3`** | **`3.125`** | **`16.56 dB`** | **`19.87 dB`** | **`> Q3_K_M / Q4_0` plain / `Q4_K_M` grade with `LDLQ`**<br>`-9.1%` smaller than `Q3_K_M` while beating both `Q3_K_M` and `Q4_0`; matches `Q4_K_M` at **`-30.6%` smaller size** with `LDLQ` |
| **`VTQ_T2P5`** | **`2.625`** | **`13.15 dB`** | **`16.55 dB`** | **`Q3_K_M` – `Q4_0` grade at `Q2_K` size**<br>Same `2.625 bpw` footprint as `Q2_K` (`7.39 dB`) with **`+5.8 to +9.2 dB`** higher layer-output fidelity |
| **`VTQ_T2`** | **`2.125`** | **`10.53 dB`** | **`14.13 dB`** | **Above `Q2_K` (approaching `Q3_K_M` with `LDLQ`) at `-19.0%` smaller size than `Q2_K`** |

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
├── include/vtq/vtq.h          # Header-only C++17 host & CUDA sm_70 VTQ 1.0 wire codec + Quadpair swizzler
├── src/vtq_encoder_sm70.cu    # Multi-GPU Volta CUDA encoder (VTQ 1.0 + VTQ 1.1 --imatrix / eval + LDLQ) & C ABI
├── python/vtq_codec.py        # Clean-room NumPy reference codec, imatrix loader, G8/G16 solver & knapsack DP
├── tools/convert_qwen4_vtq.py # Low-RAM streaming GGUF -> sharded VTQ 1.0 / 1.1 (--imatrix, --knapsack) converter
├── tests/vtq_host_test.cpp    # Pure C++17 host verification + Python<->C++ canonical parity test
├── tests/test_vtq_1_1.py      # VTQ 1.1 wire-compat, imatrix parser, knapsack optimality & MoE quality benchmark
├── FORMAT.md / FORMAT.ko.md   # Normative binary specification (English / Korean)
├── CMakeLists.txt / Makefile  # CMake & Make build definitions (CUDA sm_70 + host-only mode)
└── LICENSE                    # Apache-2.0 License
```

---

## Build & Quickstart

### 1. Pure Python & Host C++17 Verification (No GPU Required)

```bash
python3 python/vtq_codec.py --self-test
python3 tests/test_vtq_1_1.py --benchmark

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. Build Volta `sm_70` CUDA Encoder Library & GPU Self-Test

Exports `vtq128_encode_{bf16,f16,f32,q8_0}`, `vtq128_encode_{bf16,f16,f32,q8_0}_imatrix`, `vtq128_eval_{bf16,f16,f32,q8_0}`, and `vtq128_encode_f32_ldlq` via `extern "C"`:

```bash
# Via Make:
make all
./vtq_enc_test 0

# Or via CMake:
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --parallel
./build/vtq_enc_test 0
ctest --test-dir build --output-on-failure
```

### 3. Convert a `BF16` / `FP16` / `Q8_0` GGUF Master to Multi-Shard `VTQ 1.0 / 1.1` GGUF v3

Passing the first shard (`*-00001-of-0000N.gguf`) automatically discovers sibling shards and streams conversion shard-by-shard with bounded host RAM:

```bash
# VTQ 1.1 Importance-Weighted + Pareto-Optimal Mixed-Tier Knapsack (e.g. 2.8, 3.4, 3.7, 4.2, 4.5, 5.1 bpw):
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./libvtq_enc.so \
  --imatrix /path/to/imatrix.gguf \
  --knapsack \
  --target-bpw 3.4 \
  --out-dir /path/to/output-VTQ-3.4bpw \
  --gpus 0,1,2,3

# Data-free VTQ 1.0 preset conversion (100% backward-compatible default when --imatrix / --knapsack are omitted):
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw \
  --gpus 0,1,2,3

# Launch a GGUF serving engine under a shared `.reader.lock` lease (substitutes `{}` with the
# immutable version-unique shard-1 path and prevents `--keep-versions` from pruning an active
# multi-shard checkpoint while shards 1..N are opened and served):
python3 tools/convert_qwen4_vtq.py --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto

# Or query the active version-unique shard-1 path (in Python callers, use `with hold_serving_version(out_dir):`):
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
```

> **Migrating pre-versioned flat checkpoints:** Legacy directories whose `.gguf` shards live directly at the root of `--out-dir` (without `.vtq_versions/`) cannot be overwritten in-place so existing serving scripts never silently open stale root shards. Publish into a fresh versioned `--out-dir` and switch your serving launch command to `--exec-serving` (or `--resolve-serving-path`).

---

## Clean-Room Provenance & License

**VTQ (`1.0` wire specification & `1.1` importance-weighted / knapsack encoder)** is an original specification and clean-room implementation built solely on classical public-domain mathematics (Sylvester & Kronecker Walsh-Hadamard transforms, the 8D Gosset $E_8$ lattice and Conway & Sloane 1982 nearest-point decoding, Lloyd-Max quantization, Multi-Choice Knapsack dynamic programming / Lagrangian duality, and Cholesky LDL error feedback) and public NVIDIA Volta `sm_70` PTX ISA hardware semantics.

Released under the **[Apache License, Version 2.0](LICENSE)**.
