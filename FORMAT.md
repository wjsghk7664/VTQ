# XQ v4.0 Binary Format Specification (100% Wire-Compatible with v2.2 & v3.0)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="FORMAT.ko.md">한국어</a> &nbsp;|&nbsp; <a href="FORMAT.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="FORMAT.ja.md">日本語</a>
</p>

---

## 1. Codec Family Registry

**XQ (Xceed Quantization) v4.0** defines a unified, bit-exact, architecture-specialized quantization suite (100% wire-compatible with `v2.2` and `v3.0`) sharing a common calibration/healing engine (`XQ-Forge v4.0`) and a portable manifest (`xq_manifest.json`):

| Codec Family | Format IDs | Target Silicon | Core Primitive | Block / Super-Tile |
|---|---|---|---|---|
| **`VXQ v1`** *(Legacy `VTQ 1.0`)* | `64..69` | NVIDIA Volta (`sm_70`) | 4-state `CCE8` + `0x6000` HMMA | `128` (`34..82 B`) ↔ `[8×128]` Quadpair |
| **`VXQ v2.1`** | `80..92` | NVIDIA Volta (`sm_70`) | 0-rotr `Q2`/`Q4` + `0x6000` Direct-HMMA (`0` `xsum`) | `128` (`8..98 B`) ↔ `[8×128]` Quadpair |
| **`ATXQ v2`** | `96..108` | Turing/Ampere (`sm_75/80/86`), Ada `M<=16`, Hopper/Blackwell Sub-4, CPU (`AVX2/VNNI/AVX-512/NEON`) | 0-rotr `Q2`/`Q4` exact-int `u8` & `0-xsum` `s8` (`1.00×` unthrottled INT8 IMMA on Consumer & DC/WS) | `128` (`8..98 B`) ↔ `[8×128]` `AdaPair-S8` |
| **`TXQ v1`** | `112..117` | All GPU (`sm_70..sm_120a`) & CPU targets (`1.5..4.0 bpw`) | Edge-indexed `W=16` tail-biting pure-INT8 `IH4` (`[-30..+30]`, `1-IMAD`, `0` LUT, `0` FP16 ALU, `0` 2D Output Hadamard) | `[16×16]` (`48..128 B`, `16B`-aligned) → `[16×32]` INT8 IMMA super-tile |
| **`AXQ v1`** | Policy + `FP8`/`ATXQ`/`TXQ`/`BXQ-FP4` | NVIDIA Ada (`sm_89`) | Dual-8 (`M<=16` `AdaPair-S8`/`TXQ`; `M>16` Consumer `FP8 accF16` `2.00×` vs. DC/WS `FP8 accF32`) | `128` / `[8×128]` / `[16×16]` |
| **`HXQ v2`** | Policy + `FP8`/`ATXQ` | NVIDIA Hopper (`sm_90a`, H100 `50 MiB` L2 / H200 `60 MiB` L2) | Roofline-aware TMA + `WGMMA_FP8` / `WGMMA_FP16_accF32_RS` (`ATXQ-Q2` `T4.0-Fast` for H200 `4.8 TB/s`) | `128` / `[8×128]` |
| **`BXQ v1.3`** | `39, 40, 70, 71` | NVIDIA Blackwell (`sm_100a` B200, `sm_103a` B300 Ultra `K=96`, `sm_120a` PRO/GeForce) & Rubin | Native `MXFP4` (`id=39`, `17 B/32` = `4.250 bpw`, `H-MultiScale` + 2-Term), `NVFP4` (`H-MultiScale` + 2-Term `W4A4`), `MXFP6-E2M3` (WS/DC `1.00×`), `MXFP8` (Consumer `sm_120a` `2.00×` free `accF32`) | `32` (`17 B`) ↔ `136 B` SP / `64` (`36 B`) ↔ `288 B` SP / `32` (`25 B`) ↔ `200 B` SP |
| **`XQ-KV v2`** | Asymmetric KV | All GPU & CPU Backends | Online per-head mean-centered (`+0 B/tok`): `R_128` `k4_rot_centered` (`80 B`), spherical Lloyd-Max `2/3/4b` + 1-bit QJL (`52/68/84 B` K), `val_centered` (`34/50/66 B` V); plus v1 `NVFP4+QJL` (`92/180 B`); Exact `FP32/FP16` Queries | `128`-dim K = `52/68/80/84/92 B`, V = `34/50/66 B`; `256`-dim K = `180 B` |

---

## 2. Normative 13-Tier Split-Trellis Table (`VXQ v2.1` & `ATXQ v2`)

Every tier satisfies:
- Branch cap $k_{S,c} \le 8$ ($\le 256$ transitions per 4-weight step).
- Exact integer midpoint: $\text{max\_u8} = 2 \cdot \text{center\_u8}$ ($0.00000$ fractional bias residual).
- `s8_bias = 128 - center_u8`, mapping exact `u8` codes to symmetric signed `int8` in $[-\text{center\_u8}, +\text{center\_u8}]$ ($|\text{s8}| \le 120$) on the **same bitstream**.
- `AVX2 Safe`: $\text{max\_u8} \le 128 \implies 2 \cdot \text{max\_u8} \cdot 127 \le 32{,}767$, guaranteeing zero 16-bit saturation in `vpmaddubsw` across all 11 tiers from `T0.5` through `T5.0` plus `T4.0-Fast`.

| Tier Idx | Name | `bpw` | Coarse | `L` | `kS_c` | `f` | `sc` | `delta` | `center_u8` | `max_u8` | `s8_bias` | `AVX2 Safe` | Payload / 128 (`RowF32` / `Blk128F16`) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0` | `T0.5` | `0.5` | `Q2` | `16` | `2` | `0` | `1` | `0` | `15` | `30` | `113` | Yes | `8 B` / `10 B` |
| `1` | `T1.0` | `1.0` | `Q2` | `32` | `4` | `0` | `1` | `0` | `15` | `30` | `113` | Yes | `16 B` / `18 B` |
| `2` | `T1.5` | `1.5` | `Q2` | `24` | `6` | `0` | `1` | `0` | `15` | `30` | `113` | Yes | `24 B` / `26 B` |
| `3` | `T2.0` | `2.0` | `Q2` | `32` | `8` | `0` | `1` | `0` | `15` | `30` | `113` | Yes | `32 B` / `34 B` |
| `4` | `T2.5` | `2.5` | `Q2` | `24` | `6` | `1` | `1` | `6` | `18` | `36` | `110` | Yes | `40 B` / `42 B` |
| `5` | `T3.0` | `3.0` | `Q4` | `32` | `8` | `1` | `1` | `8` | `34` | `68` | `94` | Yes | `48 B` / `50 B` |
| `6` | `T3.5` | `3.5` | `Q2` | `24` | `6` | `2` | `1` | `4` | `21` | `42` | `107` | Yes | `56 B` / `58 B` |
| `7` | `T4.0` | `4.0` | `Q4` | `32` | `8` | `2` | `1` | `4` | `36` | `72` | `92` | Yes | `64 B` / `66 B` |
| `8` | `T4.5` | `4.5` | `Q4` | `24` | `6` | `3` | `1` | `4` | `44` | `88` | `84` | Yes | `72 B` / `74 B` |
| `9` | `T5.0` | `5.0` | `Q4` | `32` | `8` | `3` | `1` | `4` | `44` | `88` | `84` | Yes | `80 B` / `82 B` |
| `10` | `T5.5` | `5.5` | `Q2` | `24` | `6` | `4` | `3` | `4` | `75` | `150` | `53` | No (`i16`/VNNI) | `88 B` / `90 B` |
| `11` | `T6.0` | `6.0` | `Q4` | `32` | `8` | `4` | `3` | `4` | `120` | `240` | `8` | No (`i16`/VNNI) | `96 B` / `98 B` |
| `12` | `T4.0-Fast` | `4.0` | `Q2` | `32` | `8` | `2` | `1` | `4` | `21` | `42` | `107` | Yes | `64 B` / `66 B` |

---

## 3. Normative 0-rotr Algebraic Step Generators

Phase multiplier tables (`phase = st & 3`):
- `K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}`
- `K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}`

For a 32-bit trellis state word `x`, 4 packed byte-lane coarse values `cv` are computed with zero LUTs and zero shared memory:
- **`Q2` (`1-IMAD`, `[0..30]`, exact midpoint `15`)**:
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  ```
- **`Q4` (`2-IMAD`, `[0..60]`, exact midpoint `30`, Irwin-Hall Gaussian tail `3.19σ`)**:
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t B  = x * K1[phase];
  uint32_t cv = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu))
              + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
  ```

Combined step code `q_u8 = sc * cv + delta * fv` (`0 <= q_i <= max_u8`):
- **FP32 dequant**: `w_rot[i] = float(int(q_i) - center_u8) * d`
- **Volta `0x6000` Direct-HMMA (`0` `xsum`)**: `__hsub2(__byte_perm(q_u8, 0x60006000u, sel), 0x6000 + center_u8)` emits exact $0.5 \cdot (q_i - \text{center\_u8})$ as FP16.
- **Blackwell `0x4C00` Direct-HMMA (`0` `xsum`)**: `__hsub2(__byte_perm(q_u8, 0x4C004C00u, sel), 0x4C00 + center_u8)` emits exact $(1/64) \cdot (q_i - \text{center\_u8})$ for overflow-free `f16-acc`.
- **Zero-`xsum` Symmetric `s8`**: `s8 = (q_u8 + splat(128 - center_u8)) ^ 0x80808080u`.

---

## 4. Two-Layer All-Topology Layout & Open-Start Warp-Chained `128`-Element Stream

### 4.1 Layer 1 Canonical `128`-Element Block
Optional `[2 B FP16 scale d]` (when `ScaleMode::Blk128F16`) followed by 4 contiguous 32-weight quarters `q = 0, 1, 2, 3`:
- Each quarter holds `[qtr_coarse_b coarse bytes | qtr_fine_b planar fine bytes]` (zero pad bits).
- The 4 quarters form ONE unbroken **Open-Start 32-step trellis chain** (`q = 0` starts with `prev_tail = 0`; `q = 1, 2, 3` inherit `prev_tail` from quarter `q - 1`).
- **Step-to-Column Bijection (`st = 0..7` per quarter `q = 0..3`)**:
  - `VXQ` (Volta Quadpair): `col128(q, st) = (st < 4) ? (16*q + 4*st) : (64 + 16*q + 4*(st - 4))`
  - `ATXQ` (`AdaPair-S8`): `col128(q, st) = ((st >> 1) << 5) + ((st & 1) << 4) + (q << 2)`

### 4.2 Layer 2 Pre-Swizzled `[M = 8 × K = 128]` Super-Tiles (`+0 B`, Coalesced SOA & Aligned Scale Plane)
Formed at load time by pure `memcpy` (tail rows $r \ge 8\lfloor M/8 \rfloor$ remain canonical row-major):
- **`VXQ` Quadpair**: `lane = ((j >> 2) << 4) | (q << 2) | (j & 3)`, `prev_chain_lane(lane) = (lane & ~12) | (((q - 1) & 3) << 2)`.
- **`ATXQ` `AdaPair-S8`**: `lane = (j << 2) | q`, `prev_chain_lane(lane) = (lane & ~3) | ((q - 1) & 3)`.
- **Coalesced SOA Payload Sub-Planes**: Power-of-two quarter sizes (`T0.5`, `T1.0`, `T2.0`, `T4.0`, `T4.0-Fast`: `2, 4, 8, 16 B`) are stored interleaved per lane (`1× LDG.16/32/64/128`); non-power-of-two tiers (`T1.5`, `T2.5`, `T3.0`, `T3.5`, `T4.5`, `T5.0`, `T5.5`, `T6.0`: `6, 10, 12, 14, 18, 20, 22, 24 B`) split each tile's `32`-lane coarse and fine bytes into contiguous `32 × {2, 4, 8, 16 B}` Structure-of-Arrays sub-planes so every warp load remains 100% coalesced (`0 B` weight SMEM, bit-exact across C++ and Python).
- **128B-Aligned Separate-Scale Plane (`+0 B`, `pack_atxq_matrix_adapair_aligned`)**: For `ATXQ` `ScaleMode::Blk128F16`, optional load-time scale separation stores the `[M/8 × nb]` super-tile payloads contiguously (`128 B` aligned for `T2.0`/`T4.0`/`T4.0-Fast`) followed by a separate `[M × nb × 2 B]` FP16 scale plane (plus tail rows), eliminating `528 B` 5-cache-line straddles at `+0 B` total footprint.
- **Warp-Chained Register Reconstruction**: Each lane loads ONLY its own quarter, receives `shfl_tail = __shfl_sync(0xFFFFFFFFu, my_tail, prev_chain_lane(lane))`, and sets `prev_tail = (q == 0) ? 0u : shfl_tail`. Reference production CUDA GEMV/GEMM kernels ship in `include/xq/vxq_kernels.cuh` (`sm_70`) and `include/xq/atxq_kernels.cuh` (`sm_80..sm_120a`, XOR-swizzled double-buffered `SMEM-X`).

---

## 5. `TXQ v1` Ultra-Low-Bit Edge-Indexed `W=16` Pure-INT8 `IH4` Trellis (`IDs 112..117`)

Designed for `1.5–4.0 bpw` ultra-low-bit quantization with **zero 2D Output Hadamard**, **zero LUTs**, **zero FP16 ALU**, and **100% unthrottled INT8 IMMA** (`mma.m16n8k32.s8.s8`):

| Format ID | Name | Nominal `bpw` | `kS` (bits/pair) | Vertex Width `M_BITS` | States `S` | Tile Size (`[16×16]` = 256 wts) | Words (`u32`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `112` | `TXQ_T1.5` | `1.5` | `3` | `13` | `8,192` | `48 B` (`16B`-aligned) | `12` |
| `113` | `TXQ_T2.0` | `2.0` | `4` | `12` | `4,096` | `64 B` (`16B`-aligned) | `16` |
| `114` | `TXQ_T2.5` | `2.5` | `5` | `11` | `2,048` | `80 B` (`16B`-aligned) | `20` |
| `115` | `TXQ_T3.0` | `3.0` | `6` | `10` | `1,024` | `96 B` (`16B`-aligned) | `24` |
| `116` | `TXQ_T3.5` | `3.5` | `7` | `9` | `512` | `112 B` (`16B`-aligned) | `28` |
| `117` | `TXQ_T4.0` | `4.0` | `8` | `8` | `256` | `128 B` (`16B`-aligned) | `32` |

- **Zero-Phase 1-IMAD `IH4` Pair Decoder (`[-30..+30]`, exact midpoint `30`, $\sigma = \sqrt{85} \approx 9.2195$, AVX2 `vpmaddubsw`-safe)**:
  ```c
  uint32_t h  = (cw16 & 0xFFFFu) * 0x9E3779B1u;
  uint32_t a  = h - 15u * ((h >> 4) & 0x0F0F0F0Fu);   // 4 bytes in [0..30]
  uint32_t p  = a + (a >> 16);                        // byte0, byte1 in [0..60]
  uint32_t u4 = byte_perm(p0, p1, 0x5410u);           // 4 x u8 in [0..60]
  uint32_t s4 = (u4 + 0x62626262u) ^ 0x80808080u;     // 4 x symmetric int8 in [-30..+30], 0 xsum!
  ```
- **Full-Avalanche Tail-Biting Circular Ring Bit Order (`0.000 bpw` state overhead)**:
  - Each `[16×16]` tile contains `128` weight pairs (`j = 0..127`, row-major). Symbol `syms[j]` (`kS` bits) is packed at bit offset `(127 - j) * kS` in the `128 * kS`-bit ring (`N_WORDS = 4 * kS` `uint32_t` words).
  - Consequently, edge codeword `cw[j] = (prev_state << kS) | syms[j]` places `syms[j]` in the **lowest `kS` bits** for full 32-bit carry avalanche across `cw * 0x9E3779B1u`.
  - One 32-bit funnel-shift `bits = ring32((126 - j) * kS)` extracts two consecutive codewords simultaneously (`cw[j] = (bits >> kS) & 0xFFFFu`, `cw[j+1] = bits & 0xFFFFu`) with zero wrap branches.
- **1D `R_128` Row-Normalized Geometry (`0` 2D Output Hadamard)**:
  - Weights are rotated ONLY along input dimension `K` (`1D R_128`) and scaled per output row (`RowF32`, `+0.008 bpw` at `K=4096`).
  - Two adjacent `[16×16]` tiles form one exact `[16×32]` `mma.m16n8k32.s8.s8` A-operand super-tile decoded directly in warp registers (`include/xq/txq_kernels.cuh`, `0 B` weight SMEM, `0 B` spills).

---

## 6. Orthonormal Walsh-Hadamard Bases (`R_64`, `R_128`, `R_256`)

For block size $N \in \{64, 128, 256\}$, $\tilde{w} = \frac{1}{\sqrt{N}} H_N (s_N \odot w)$ and $w = s_N \odot (\frac{1}{\sqrt{N}} H_N \tilde{w})$:
- `S64  = {0xD4B26E19u, 0x71E8A34Du}` (`1/sqrt(64) = 0.125f` exact)
- `S128 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u}`
- `S256 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u, 0x5A3C9E61u, 0xC61D4B8Au, 0x93E7205Cu, 0x38A5F147u}` (`1/sqrt(256) = 0.0625f` exact)

---

## 7. `BXQ v1.3` Microscaled Floating-Point Formats & Real-Silicon Dispatch Policies

1. **`BXQ-MXFP4` (`id = 39`, `32` elems = `17 B` = `4.250 bpw`)**:
   - `[1 B UE8M0 shared power-of-two scale (exp + 127)] + [16 B packed FP4 E2M1 nibbles]` using canonical `GGML_TYPE_MXFP4` split-half nibble order (`byte[1 + i] = lo(elem[i]) | (hi(elem[i + 16]) << 4)` for `i = 0..15`).
   - Encoded via curvature-weighted **`H-MultiScale` (`de ∈ {0, -1, -2}`, `+0 B`, `encode_block_mxfp4_hmultiscale` / `xq_encode_bxq_mxfp4_cuda`)** with optional Two-Term residual (`quant_block_mxfp4_twoterm`); Layer 2 **`MXFP4-SP`** `[8×32] = 136 B` (`8 B` scales + `128 B` nibbles, `pack_bxq_mxfp4_sp`).
   - On `B200` (`sm_100a`), `MXFP4` sustains higher boost clocks (`+97 MHz` TDP headroom vs. `NVFP4`), and on `B300` (`sm_103a`), dispatches native `Ultra K=96` (`k_size=1<<31`).
2. **`BXQ-FP4` (`id = 40`, `64` elems = `36 B` = `4.500 bpw`)**:
   - `[4 B UE4M3 block scales (1 per 16 elems)] + [32 B packed FP4 E2M1 nibbles]` + per-tensor FP32 `scale2`.
   - Encoded via unrotated curvature-weighted **`H-MultiScale` (`divs = {6.0, 4.0, 5.0, 3.0, 2.5}`, `+0 B`)**; Layer 2 **`NVFP4-SP`** `[8×64] = 288 B` (`32 B` scales + `256 B` nibbles).
   - **Two-Term Residual `W4A4`**: encodes activation $A \approx s_2 (Q_1 S_1 + Q_2 S_2)$ using two `36 B` terms sharing `scale2`, reading weights once.
   - **Blackwell Ultra `sm_103a` (`B300`)**: dispatches native `Ultra K=96` (`k_size=1<<31`) `NVFP4`/`MXFP4` Tensor Core instructions alongside `2×` `MUFU.EX2` (`227 KiB` SMEM ceiling).
3. **`BXQ-FP6` (`id = 71`, `MXFP6-E2M3`, `32` elems = `25 B` = `6.250 bpw`)**:
   - `[1 B UE8M0 power-of-two scale] + [24 B tightly packed 6-bit E2M3 codes]` (4 codes per 3-byte little-endian `w24`, zero pad bits; max magnitude `7.5`).
   - Layer 2 **`MXFP6-SP`** `[8×32] = 200 B` (`8 B` scales + `192 B` codes).
   - **Consumer `sm_120a` Fuse Guard**: Full `1.00×` rate on Blackwell Datacenter (`sm_100a`/`sm_103a`) and Workstation (`RTX PRO 6000..4000`); throttled to `0.50×` on Consumer GeForce `sm_120a`, which automatically routes `>= 6 bpw` to full-rate `MXFP8`.
4. **`BXQ-FP8` (`id = 70`, `MXFP8`, `32` elems = `33 B` = `8.250 bpw`)**: `[1 B UE8M0] + [32 B E4M3FN]`.
   - On Consumer GeForce `sm_120a` (`RTX 5090..5060`), block-scaled `MXFP8` (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...f32.e4m3.e4m3.f32.ue8m0`) runs at **`1.00×` unthrottled (`2.00×` faster than fused plain `FP8 accF32`)** with exact FP32 accumulation (`99 KiB` SMEM ceiling on `sm_120a`).

---

## 8. `XQ-KV v2` Online Mean-Centered Asymmetric KV Cache (`head_dim = 128` & `256`)

- **Online Per-Head Mean Centering (`RunningHeadMean128`, `+0 B/token`)**: Tracks streaming Welford per-head means $\mu_K, \mu_V \in \mathbb{R}^{128}$ once per head (`+0 B/token`), removing massive DC channel bias before rotation/quantization and folding the exact scalar $q \cdot \mu_K$ once per query head.
- **`head_dim = 128` Mean-Centered Rotated Group-32 INT4 (`80 B`, `-68.8%` vs `256 B` FP16)**: Applies exact orthonormal $R_{128}(k - \mu_K)$ followed by `4 × 32`-elem asymmetric 4-bit groups (`16 B` FP16 scale/min metadata + `64 B` packed nibbles; `encode_key_head128_k4_rot_centered` / v1 `encode_key_head128_k4_rot`).
- **`head_dim = 128` Mean-Centered Spherical Lloyd-Max + 1-Bit QJL Keys (`52 B / 68 B / 84 B` at `2 / 3 / 4-bit`)**: Rotates $k - \mu_K$ by $R_{128}$, quantizes normalized coordinates with exact $\text{Beta}((d-1)/2, (d-1)/2)$ spherical Lloyd-Max tables (`sphere_lloyd_centroid` / `kSphereLloyd{2,3,4}`: `32 / 48 / 64 B` packed codes), and appends a `20 B` (`5 × u32`) QJL + metadata trailer (`qjl5[0..3]` = `16 B` 1-bit Rademacher signs, `qjl5[4]` = low 16b `FP16 unit_scale` | high 16b `FP16 residual_scale` $\sqrt{\pi / 256}\|r\|_2$; total `32/48/64 + 20 = 52/68/84 B`; `encode_key_head128_tq_qjl_centered`).
- **`head_dim = 128` Mean-Centered Spherical Lloyd-Max Values (`34 B / 50 B / 66 B` at `2 / 3 / 4-bit`)**: Quantizes $R_{128}(v - \mu_V)$ (`encode_val_head128_centered`), supporting FlashAttention's single-final-inverse identity (`decode_val_head128_centered_rot`: accumulate rotated Values across all tokens and apply $R_{128}^{-1}$ + $\mu_V$ once at epilogue).
- **`head_dim = 128` & `256` Unbiased `NVFP4 + QJL` (`92 B` / `180 B`)**: Orthonormal $H_{128}$/`H_{256}` + `NVFP4` (`16`-elem `UE4M3`) + 1-bit Rademacher QJL residual (`encode_key_head128_nvfp4_qjl`, `encode_key_head256_nvfp4_qjl`).
- Queries `Q` remain exact FP32/FP16 (`Q` is never double-quantized).

---

## 9. `XQ-Forge v4.0` Calibration, `+0 B` Proximal Healing, `PV-XQ v4`, & Legacy `VTQ 1.0` Compatibility

- **`XQ-Forge v4.0` Stage 0 — Zero-Cost Equivariant SwiGLU Outlier Scaling (`xq.forge.transforms`, `+0 B`, `0` runtime FLOPs)**:
  - Scales only outlier intermediate FFN channels (`rms > threshold * median`, default `alpha=0.35, threshold=8.0, max_scale=3.5`) via exact SwiGLU equivariance `W_up' = W_up / s[:, None]`, `W_down' = W_down * s[None, :]` with **zero RMSNorm weight absorption** (avoiding residual-stream outlier smearing across `128`-col rotated blocks).
- **`XQ-Forge v4.0` Stage 1 — `Beam-32 / Lookahead-6` GPU Causal LDLQ + Exact Monotonic Full-Hessian BCD (`xq_forge_v4_block128_cuda`, `xq.forge.bcd`, `xq_encode_txq_w16_fisher_cuda`)**:
  - Sorts blocks (`block_size=16` for `TXQ`, `block_size=128` for `VXQ`/`ATXQ`) in descending diagonal Hessian energy (Block-ActOrder) and executes exact Schur-complement block-LDLQ with Asymmetric GPTAQ cross-layer drift compensation (`asym_alpha = 0.25`) using immutable Reverse-Cholesky factors (`reverse_cholesky_ldlq_factors`) and full-rank calibration (`N / K >= 10×`).
  - Inside each `128`-col block (`VXQ`/`ATXQ`), `k_xq_block128_causal_ldlq_v4` runs full `32`-lane warp-resident `Beam-32 / Lookahead-6` with Top-3/lane warp-bitonic merge (`0 B` spills, `~6.4–6.9 KiB` SMEM) and optional refined initial scale `d_init_sc`, followed by incremental exact full-Hessian Block Coordinate Descent (`RH = (W_star - Q_cur) @ H_bcd`, strictly monotonic atomic acceptance with `block_rows=1` for `VXQ`/`ATXQ` and `block_rows=16` for `TXQ` `[16×16]` tiles) and `+0 B` ridge-stabilized joint block-scale re-solve (`heal_block_scales_joint_hessian`) or closed-form Hessian row-scale solve (`heal_row_scales_hessian` for `TXQ`/`RowF32`).
  - **144-Block Engine-Fused Mixed-Bit Allocation (`build_144_engine_fused_groups`)**: Decouples `{attn_output}` and `{ffn_down}` on VRAM-resident layers into 4 independent groups per layer (`{QKV}`, `{Wo}`, `{Gate+Up}`, `{Down}` × `L` layers = `144` groups on 36-layer models), preserving 100% fused packed-QKV / packed-GateUp GPU dispatch (`attn_homog` & `ffn_homog_gated`) with `0` extra kernel launches.
- **`XQ-Forge v4.0` Stage 2 — `+0 B` Proximal E2E Forward-KL Healing + Exact 2nd-Order Gauss-Newton Trust-Region `PV-XQ v4` (`xq.forge.e2e_heal`, `xq.forge.pv_xq`)**:
  - Optimizes existing scales and RMSNorm gains via dimensionless multiplicative gains (`scale_eff = scale0 * clamp(g, 0.5, 1.5)`), full-vocab Top-K + residual-tail sparse teacher Forward-KL (`KL(P_T || P_S)`), and zero-extra-memory Proximal L2 Anchor regularization toward `g = 1.0` (`prox_lambda = 5e-3`), followed by **`PV-XQ v4`**: for a per-token mean loss $\mathcal{L} = \frac{1}{N_{\text{tok}}}\sum_{t=1}^{N_{\text{tok}}}\ell_t$ with per-token output gradient $u_t = \partial\ell_t/\partial y_t$, mean-loss backward gradient $g_{y,t} = \frac{1}{N_{\text{tok}}} u_t = \partial\mathcal{L}/\partial y_t$, and mean weight gradient $g_W = \frac{1}{N_{\text{tok}}}\sum_t u_t x_{\text{rot},t}^\top$, forms the $N_{\text{tok}}$-invariant Gauss-Newton diagonal curvature $H_{ij} = \mathbb{E}[u_i^2]\,\mathbb{E}[x_{\text{rot},j}^2] = (\sum_t g_{y,t,i}^2)(\sum_t x_{\text{rot},t,j}^2)$ (with True-Fisher `F_out` guidance near healed minima), damped natural-Newton discrete re-encoding (`VXQ [1,128]` & `TXQ [16,16]`), strict 2nd-order trust-region acceptance $\langle g_W, \Delta W \rangle + \frac{\gamma}{2}\sum H_{ij}\Delta W_{ij}^2 < 0$ ($\gamma = 1.5$) with global acceptance caps, and post-PV scale/norm polish — adding **+0 wire bytes** and **0 runtime FLOPs**.
- **Bit-Exact `TXQ v1` CUDA Decode Paths (`include/xq/txq.h` & `txq_kernels.cuh`)**:
  - On CUDA, `decode_4wt_u8` performs `PRMT`-first byte lane permutation (`__byte_perm(a0, a1, 0x5410u) + __byte_perm(a0, a1, 0x7632u)`, exact in `[0..60]` with zero carry), and `decode_4wt_s8` converts it to symmetric signed `int8` `[-30..+30]`. The reference kernels in `include/xq/txq_kernels.cuh` execute signed `__dp4a(int, int, ...)` (4-warp reduction, zero `sum_a` correction) and `mma.m16n8k32.s8.s8`; downstream runtimes (such as `CUDAXceed`) may alternatively feed `decode_4wt_u8` directly into unsigned-weight `dp4a.u32.s32` with per-block `30 · sum_a` bias compensation (`W=8/SK=3`), preserving exact bit-for-bit parity with the normative `[-30..+30]` specification.
- **Legacy `VTQ 1.0` (`VXQ v1`) Compatibility**: Header `include/vtq/vtq.h` forwards to `include/xq/vxq_v1.h`, preserving 100% binary and API compatibility for `VTQ 1.0` (`GGUF Types 64..69`, `4`-state `CCE8`, `R_64` Dual-Block WHT, and `Quadpair` swizzle).
