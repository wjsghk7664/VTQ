# VTQ 1.0 Binary Format Specification

**Language**: English | [한국어](FORMAT.ko.md)

---

## 1. Two-Layer All-Topology Architecture

**VTQ 1.0** (`GGUF Types 64..69`) separates on-disk row sliceability from in-memory Volta Tensor Core warp coalescing with **zero byte overhead** whenever $M \bmod 8 = 0$:

1. **Layer 1 — Canonical 128-Element GGUF Disk Block (`34 .. 82 B`)**
   - Row-independent 128-element superblock (`[2B IEEE-754 FP16 scale d] + [4 × 32-weight slices q = 0..3]`).
   - 100% byte-sliceable without re-encoding across single-GPU 3-tier offload, Pipeline Parallel (`PP`), Tensor/Expert Parallel (`TP+EP` row/column sharding), asymmetric VRAM topologies, and GDN head splits.
2. **Layer 2 — In-Memory Pre-Swizzled `[M = 8 × K = 128]` Volta Quadpair Super-Tile (`272 .. 656 B`)**
   - Formed at load time via $O(1)$ pure-`memcpy` byte swizzling (`pack_vtq_matrix_qp` / `unpack_vtq_row_qp`; tail rows when $M \bmod 8 \neq 0$ remain in canonical row-major layout).
   - Every super-tile begins with a **16-byte FP16 Scale Plane** (`uint16_t d[8]`), followed by **64-byte-aligned warp-coalesced Payload Planes** indexed directly by Volta `mma.sync.aligned.m8n8k4` lane `0..31`.

---

## 2. Dual-Block `R_64` Orthonormal Walsh-Hadamard Basis

Within each 128-element block, columns `0..63` (`b64 = 0`) and `64..127` (`b64 = 1`) are transformed independently by the orthonormal signed Walsh-Hadamard transform $R_{64}$:

$$\tilde{w} = R_{64}(w) = \frac{1}{8} H_{64} \left( s_{64} \odot w \right), \qquad w = R_{64}^T(\tilde{w}) = s_{64} \odot \left( \frac{1}{8} H_{64} \tilde{w} \right)$$

where:
- $H_{64}$ is the unnormalized $64 \times 64$ Sylvester Walsh-Hadamard matrix (exact $1/8 = 2^{-3}$ normalization introduces zero IEEE-754 mantissa rounding), and
- $s_{64} \in \{-1, +1\}^{64}$ is defined by the balanced 64-bit sign mask `S64 = {0xD4B26E19u, 0x71E8A34Du}` (bit `1` $\to -1$, bit `0` $\to +1$).

On Volta `sm_70`, `rot128_2x64_in_reg` transforms an entire 128-element activation vector across one 32-lane warp (two 16-lane half-warps) using only **4 `__shfl_xor_sync` steps (`mask = 1, 2, 4, 8`)** and **0 B of shared memory**.

---

## 3. Volta `mma.m8n8k4` Quadpair Lane Ownership

For warp lane `lane` $\in \{0..31\}$:
- **Quadpair slice**: `q = (lane >> 2) & 3` $\in \{0, 1, 2, 3\}$
- **Tile row index**: `j = (lane & 3) + 4 * (lane >> 4)` $\in \{0..7\}$
- **Inverse bijection**: `lane = ((j >> 2) << 4) | (q << 2) | (j & 3)`

Lane `lane` owns **32 rotated weights** of row `j`, organized as **4 sequential 8-element $E_8$ steps (`step = 0..3`)**:
- `step 0`: columns `16 * q + 0 .. 16 * q + 7` (inside `b64 = 0`)
- `step 1`: columns `16 * q + 8 .. 16 * q + 15` (inside `b64 = 0`)
- `step 2`: columns `64 + 16 * q + 0 .. 64 + 16 * q + 7` (inside `b64 = 1`)
- `step 3`: columns `64 + 16 * q + 8 .. 64 + 16 * q + 15` (inside `b64 = 1`)

Because the 4-state trellis starts at `state = 0` at `step = 0` and evolves purely across `step 0 -> 1 -> 2 -> 3` within each `q` slice owned by a single lane, **decoding requires zero cross-lane shuffles, zero `__syncwarp` barriers, and zero shared-memory staging**.

---

## 4. 4-State Coupled Companded-$E_8$ (`CCE8`) Step Decoder

At each `step` $\in \{0..3\}$ with incoming trellis state `s` $\in \{0, 1, 2, 3\}$ (`s = 0` at `step = 0`):

1. Extract 1 coset bit `c` $\in \{0, 1\}$, 7 coordinate indices $u_0, \dots, u_6$, and the upper $(B_{\text{lo}} - 1)$ bits $u_{7,\text{hi}}$ of coordinate 7 (applying bitwise inversion when coset reflection encoding is active in canonical blocks).
2. Recover the LSB of $u_7$ from the Gosset $E_8$ even-parity invariant $\sum_{i=0}^7 u_i \equiv 0 \pmod 2$:
   $$u_{7,\text{lsb}} = (u_0 \oplus u_1 \oplus u_2 \oplus u_3 \oplus u_4 \oplus u_5 \oplus u_6) \& 1, \qquad u_7 = (u_{7,\text{hi}} \ll 1) \mid u_{7,\text{lsb}}$$
3. Select codebook bank $\text{bank} = 2s + c \in \{0..7\}$:
   - Pure tiers (`VTQ_T2`, `VTQ_T3`, `VTQ_T4`, `VTQ_T5`) use $B \in \{2, 3, 4, 5\}$ bits for all 8 coordinates.
   - Half-bit tiers (`VTQ_T2P5`, `VTQ_T3P5`) use $B_{\text{hi}} = B_{\text{lo}} + 1$ bits for coordinates `0..3` and $B_{\text{lo}}$ bits for coordinates `4..7`.
4. Look up unsigned byte codes $m_i = \text{Table}_B[\text{bank}][u_i] \in [2..254]$ via Volta `PRMT` (`__byte_perm`).
5. Advance trellis state:
   $$s_{\text{next}} = (u_0 \& 1) \mid ((u_1 \& 1) \ll 1) \in \{0, 1, 2, 3\}$$

---

## 5. `0x6000` Exact Direct-FP16 Reconstruction (`Zero Residual`)

Every codebook byte $m \in [2..254]$ encodes an exact signed half-integer quantile:

$$v = 0.5 \times (m - 128) = \text{fp16}(\text{0x6000} \mid m) - \text{fp16}(\text{0x6080})$$

Because IEEE-754 binary16 has $1\text{ ULP} = 0.5$ across the $[512, 1024)$ exponent band (`0x6000`) and $\text{0x6080} = 576.0 = 512.0 + 0.5 \times 128$, one `__byte_perm(m4, 0x60006000u, sel)` followed by `__hsub2(..., 0x60806080u)` constructs exact zero-centered `half2` HMMA fragments directly in registers:

$$\hat{\tilde{w}}_{j, k} = v_{j, k} \cdot \text{f32}(d_j), \qquad \text{Residual Centre Error} \equiv 0.0$$

No auxiliary `xsum` activation-sum correction plane is needed.

---

## 6. Byte Layouts (`GGUF Types 64..69`)

### 6.1 Layer 1: Canonical 128-Element GGUF Disk Block (`34 .. 82 B`)

Each 128-element block begins with `uint16_t d` (`[0..1]`, IEEE-754 FP16 scale), followed by payload slices `q = 0..3`:

| ID | Format | Block Bytes | BPW | Canonical Payload (`blk + 2`) |
| :---: | :--- | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `2.125` | `32 B` (`q=0..3 × 4 × u16`) |
| `65` | `VTQ_T2P5` | `42 B` | `2.625` | `32 B` base (`q=0..3 × 4 × u16`) + `8 B` hi (`q=0..3 × u16`) |
| `66` | `VTQ_T3` | `50 B` | `3.125` | `32 B` lo16 (`q=0..3 × 4 × u16`) + `16 B` hi8 (`q=0..3 × u32`) |
| `67` | `VTQ_T3P5` | `58 B` | `3.625` | `32 B` lo16 + `16 B` mid8 (`q=0..3 × u32`) + `8 B` hi4 (`q=0..3 × u16`) |
| `68` | `VTQ_T4` | `66 B` | `4.125` | `64 B` w32 (`q=0..3 × 4 × u32`) |
| `69` | `VTQ_T5` | `82 B` | `5.125` | `64 B` lo32 (`q=0..3 × 4 × u32`) + `16 B` hi8 (`q=0..3 × u32`) |

### 6.2 Layer 2: Pre-Swizzled `[M=8 × K=128]` Volta Quadpair Super-Tile (`272 .. 656 B`)

Every super-tile begins with `[0 .. 15]`: `uint16_t d[8]` (`16 B`), followed by 64-byte-aligned warp-coalesced planes indexed by `lane` $\in \{0..31\}$:

- **`VTQ_T2` (`64`, `272 B`)**: `[16 .. 271]` (`256 B`): `uint2 p64[32]` (`1× LDG.64` per lane; 4 × `16-bit` step words: `bit 0 = c`, `bits 1..14 = u0..u6`, `bit 15 = u7_hi`).
- **`VTQ_T2P5` (`65`, `336 B`)**: `[16 .. 271]` (`256 B`): `uint2 base64[32]` + `[272 .. 335]` (`64 B`): `uint16_t hi16[32]` (MSB bit 2 of `u0..u3` for steps `0..3`).
- **`VTQ_T3` (`66`, `400 B`)**: `[16 .. 271]` (`256 B`): `uint2 lo64[32]` + `[272 .. 399]` (`128 B`): `uint32_t hi32[32]` (4 × `24-bit` step words: `bit 0 = c`, `bits 1..21 = u0..u6`, `bits 22..23 = u7_hi`).
- **`VTQ_T3P5` (`67`, `464 B`)**: `[16 .. 271]` (`256 B`): `uint2 lo64[32]` + `[272 .. 399]` (`128 B`): `uint32_t mid32[32]` + `[400 .. 463]` (`64 B`): `uint16_t hi16[32]` (MSB bit 3 of `u0..u3` for steps `0..3`).
- **`VTQ_T4` (`68`, `528 B`)**: `[16 .. 527]` (`512 B`): `uint4 p128[32]` (`1× LDG.128` per lane; 4 × `32-bit` step words: `bit 0 = c`, `bits 1..28 = u0..u6`, `bits 29..31 = u7_hi`).
- **`VTQ_T5` (`69`, `656 B`)**: `[16 .. 527]` (`512 B`): `uint4 lo128[32]` + `[528 .. 655]` (`128 B`): `uint32_t hi32[32]` (`LDG.128 + LDG.32` per lane; 4 × `40-bit` step words: `bit 0 = c`, `bits 1..35 = u0..u6`, `bits 36..39 = u7_hi`).
