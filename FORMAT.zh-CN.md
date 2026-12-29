# XQ v4.0 二进制格式规范（与 v2.2 / v3.0 100% 线格式兼容）

<p align="center">
  <a href="FORMAT.md">English</a> &nbsp;|&nbsp; <a href="FORMAT.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="FORMAT.ja.md">日本語</a>
</p>

---

## 1. 编解码器家族注册表

**XQ (Xceed Quantization) v4.0** 定义了一套面向不同硬件微架构特化、按位精确的量化编解码器家族（与 `v2.2` / `v3.0` 100% 线格式兼容），共享统一校准与修复引擎（`XQ-Forge v4.0`）和可移植清单格式（`xq_manifest.json`）：

| 编解码器家族 | 格式 ID | 目标芯片架构 | 核心原语 | 块 / 超级瓦片布局 |
|---|---|---|---|---|
| **`VXQ v1`** *(兼容 `VTQ 1.0`)* | `64..69` | NVIDIA Volta (`sm_70`) | 4 状态 `CCE8` + `0x6000` HMMA | `128` (`34..82 B`) ↔ `[8×128]` Quadpair |
| **`VXQ v2.1`** | `80..92` | NVIDIA Volta (`sm_70`) | 零旋转 `Q2`/`Q4` + `0x6000` 直连 HMMA（零 `xsum`） | `128` (`8..98 B`) ↔ `[8×128]` Quadpair |
| **`ATXQ v2`** | `96..108` | Turing/Ampere (`sm_75/80/86`)、Ada `M<=16`、Hopper/Blackwell Sub-4、CPU (`AVX2/VNNI/AVX-512/NEON`) | 零旋转 `Q2`/`Q4` 精确整数 `u8` 与零 `xsum` `s8`（消费级与 DC/WS 全系 `1.00×` 满速 INT8 IMMA） | `128` (`8..98 B`) ↔ `[8×128]` `AdaPair-S8` |
| **`TXQ v1`** | `112..117` | 全部 GPU (`sm_70..sm_120a`) 与 CPU 目标（`1.5..4.0 bpw`） | 边索引 `W=16` 尾咬纯 INT8 `IH4`（`[-30..+30]`、`1-IMAD`、零 LUT、零 FP16 ALU、零 2D 输出阿达玛） | `[16×16]`（`48..128 B`，`16B` 对齐）→ `[16×32]` INT8 IMMA 超级瓦片 |
| **`AXQ v1`** | 策略 + `FP8`/`ATXQ`/`TXQ`/`BXQ-FP4` | NVIDIA Ada (`sm_89`) | Dual-8（`M<=16` `AdaPair-S8`/`TXQ`；`M>16` 消费级 `FP8 accF16` `2.00×` vs. DC/WS `FP8 accF32`） | `128` / `[8×128]` / `[16×16]` |
| **`HXQ v2`** | 策略 + `FP8`/`ATXQ` | NVIDIA Hopper (`sm_90a`, H100 `50 MiB` L2 / H200 `60 MiB` L2) | 屋顶线感知 TMA + `WGMMA_FP8` / `WGMMA_FP16_accF32_RS`（面向 H200 `4.8 TB/s` 的 `ATXQ-Q2` `T4.0-Fast`） | `128` / `[8×128]` |
| **`BXQ v1.3`** | `39, 40, 70, 71` | NVIDIA Blackwell（`sm_100a` B200、`sm_103a` B300 Ultra `K=96`、`sm_120a` PRO/GeForce）与 Rubin | 原生 `MXFP4`（`id=39`，`17 B/32` = `4.250 bpw`，`H-MultiScale` + 2-Term）、`NVFP4`（`H-MultiScale` + 2-Term `W4A4`）、`MXFP6-E2M3`（WS/DC `1.00×`）、`MXFP8`（消费级 `sm_120a` `2.00×` 免费 `accF32`） | `32` (`17 B`) ↔ `136 B` SP / `64` (`36 B`) ↔ `288 B` SP / `32` (`25 B`) ↔ `200 B` SP |
| **`XQ-KV v2`** | 非对称 KV | 全部 GPU 与 CPU 后端 | 在线按头均值中心化（`+0 B/tok`）：`R_128` `k4_rot_centered`（`80 B`）、球面 Lloyd-Max `2/3/4b` + 1-bit QJL（`52/68/84 B` K）、`val_centered`（`34/50/66 B` V）；以及 v1 `NVFP4+QJL`（`92/180 B`）；Query 保持精确 `FP32/FP16` | `128` 维 K = `52/68/80/84/92 B`，V = `34/50/66 B`；`256` 维 K = `180 B` |

---

## 2. 规范 13 档分裂网格表（`VXQ v2.1` 与 `ATXQ v2`）

所有档位均严格满足：
- 分支上限 $k_{S,c} \le 8$（每 4 权重步最多 `256` 个分支）。
- 精确整数中点：$\text{max\_u8} = 2 \cdot \text{center\_u8}$（零小数偏置残差 `0.00000`）。
- `s8_bias = 128 - center_u8`，在**同一比特流**上将精确 `u8` 码无损映射为对称有符号 `int8`（$[-\text{center\_u8}, +\text{center\_u8}]$，$|\text{s8}| \le 120$）。
- `AVX2 安全`：$\text{max\_u8} \le 128 \implies 2 \cdot \text{max\_u8} \cdot 127 \le 32{,}767$，确保 `T0.5`~`T5.0` 与 `T4.0-Fast` 共 11 档在 `vpmaddubsw` 16 位累加中零饱和溢出。

| 档位 | 名称 | `bpw` | 粗码 | `L` | `kS_c` | `f` | `sc` | `delta` | `center_u8` | `max_u8` | `s8_bias` | `AVX2 安全` | 128 元素负载（`RowF32` / `Blk128F16`） |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0` | `T0.5` | `0.5` | `Q2` | `16` | `2` | `0` | `1` | `0` | `15` | `30` | `113` | 是 | `8 B` / `10 B` |
| `1` | `T1.0` | `1.0` | `Q2` | `32` | `4` | `0` | `1` | `0` | `15` | `30` | `113` | 是 | `16 B` / `18 B` |
| `2` | `T1.5` | `1.5` | `Q2` | `24` | `6` | `0` | `1` | `0` | `15` | `30` | `113` | 是 | `24 B` / `26 B` |
| `3` | `T2.0` | `2.0` | `Q2` | `32` | `8` | `0` | `1` | `0` | `15` | `30` | `113` | 是 | `32 B` / `34 B` |
| `4` | `T2.5` | `2.5` | `Q2` | `24` | `6` | `1` | `1` | `6` | `18` | `36` | `110` | 是 | `40 B` / `42 B` |
| `5` | `T3.0` | `3.0` | `Q4` | `32` | `8` | `1` | `1` | `8` | `34` | `68` | `94` | 是 | `48 B` / `50 B` |
| `6` | `T3.5` | `3.5` | `Q2` | `24` | `6` | `2` | `1` | `4` | `21` | `42` | `107` | 是 | `56 B` / `58 B` |
| `7` | `T4.0` | `4.0` | `Q4` | `32` | `8` | `2` | `1` | `4` | `36` | `72` | `92` | 是 | `64 B` / `66 B` |
| `8` | `T4.5` | `4.5` | `Q4` | `24` | `6` | `3` | `1` | `4` | `44` | `88` | `84` | 是 | `72 B` / `74 B` |
| `9` | `T5.0` | `5.0` | `Q4` | `32` | `8` | `3` | `1` | `4` | `44` | `88` | `84` | 是 | `80 B` / `82 B` |
| `10` | `T5.5` | `5.5` | `Q2` | `24` | `6` | `4` | `3` | `4` | `75` | `150` | `53` | 否（`i16`/VNNI） | `88 B` / `90 B` |
| `11` | `T6.0` | `6.0` | `Q4` | `32` | `8` | `4` | `3` | `4` | `120` | `240` | `8` | 否（`i16`/VNNI） | `96 B` / `98 B` |
| `12` | `T4.0-Fast` | `4.0` | `Q2` | `32` | `8` | `2` | `1` | `4` | `21` | `42` | `107` | 是 | `64 B` / `66 B` |

---

## 3. 规范零旋转代数步进生成器

相位乘数表（`phase = st & 3`）：
- `K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}`
- `K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}`

对于 32 位状态字 `x`，无需查表和共享内存即可生成 4 字节打包粗码 `cv`：
- **`Q2`（`1-IMAD`，`[0..30]`，精确中点 `15`）**：
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  ```
- **`Q4`（`2-IMAD`，`[0..60]`，精确中点 `30`，Irwin-Hall 高斯尾部 `3.19σ`）**：
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t B  = x * K1[phase];
  uint32_t cv = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu))
              + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
  ```

组合步进码 `q_u8 = sc * cv + delta * fv`（`0 <= q_i <= max_u8`）：
- **FP32 反量化**：`w_rot[i] = float(int(q_i) - center_u8) * d`
- **Volta `0x6000` 直连 HMMA（零 `xsum`）**：`__hsub2(__byte_perm(q_u8, 0x60006000u, sel), 0x6000 + center_u8)` 直接产生精确 $0.5 \cdot (q_i - \text{center\_u8})$ FP16。
- **Blackwell `0x4C00` 直连 HMMA（零 `xsum`）**：`__hsub2(__byte_perm(q_u8, 0x4C004C00u, sel), 0x4C00 + center_u8)` 直接产生无溢出 `f16-acc` 所需的 $(1/64) \cdot (q_i - \text{center\_u8})$。
- **零 `xsum` 对称 `s8`**：`s8 = (q_u8 + splat(128 - center_u8)) ^ 0x80808080u`。

---

## 4. 双层全拓扑布局与 Open-Start 线程束链式 128 元素流

### 4.1 第一层：规范 128 元素磁盘块
可选 `[2 B FP16 缩放因子 d]`（`ScaleMode::Blk128F16` 时）后接 4 个连续 32 权重四分区 `q = 0, 1, 2, 3`：
- 每个四分区按 `[qtr_coarse_b 粗码字节 | qtr_fine_b 平面精码字节]` 紧密排列（零填充位）。
- 4 个四分区组成一条连续的 **Open-Start 32 步网格链**（`q = 0` 以 `prev_tail = 0` 起步，`q = 1, 2, 3` 继承 `q - 1` 的 `prev_tail`）。
- **步进到列双射（`q = 0..3`，`st = 0..7`）**：
  - `VXQ`（Volta Quadpair）：`col128(q, st) = (st < 4) ? (16*q + 4*st) : (64 + 16*q + 4*(st - 4))`
  - `ATXQ`（`AdaPair-S8`）：`col128(q, st) = ((st >> 1) << 5) + ((st & 1) << 4) + (q << 2)`

### 4.2 第二层：预重排 `[M = 8 × K = 128]` 超级瓦片（`+0 B`，合并 SOA 与对齐缩放平面）
加载时纯 `memcpy` 生成（$r \ge 8\lfloor M/8 \rfloor$ 尾部行保持规范行优先）：
- **`VXQ` Quadpair**：`lane = ((j >> 2) << 4) | (q << 2) | (j & 3)`，`prev_chain_lane(lane) = (lane & ~12) | (((q - 1) & 3) << 2)`。
- **`ATXQ` `AdaPair-S8`**：`lane = (j << 2) | q`，`prev_chain_lane(lane) = (lane & ~3) | ((q - 1) & 3)`。
- **合并 SOA 负载子平面**：2 的幂次四分区大小（`T0.5`、`T1.0`、`T2.0`、`T4.0`、`T4.0-Fast`：`2, 4, 8, 16 B`）按 lane 交错存放（`1× LDG.16/32/64/128`）；非 2 的幂次档位（`T1.5`、`T2.5`、`T3.0`、`T3.5`、`T4.5`、`T5.0`、`T5.5`、`T6.0`：`6, 10, 12, 14, 18, 20, 22, 24 B`）将 32 个 lane 的粗码与精码字节拆分为连续的 `32 × {2, 4, 8, 16 B}` SOA 子平面，确保每次线程束访存 100% 合并（权重 SMEM `0 B`，C++ 与 Python 按位一致）。
- **128B 对齐独立缩放平面（`+0 B`，`pack_atxq_matrix_adapair_aligned`）**：在 `ATXQ` `ScaleMode::Blk128F16` 模式下，可选的加载期缩放分离将 `[M/8 × nb]` 超级瓦片负载连续对齐存放（`T2.0`/`T4.0`/`T4.0-Fast` 为 `128 B` 对齐），后接独立的 `[M × nb × 2 B]` FP16 缩放平面（及尾部行），以 `+0 B` 额外开销消除 `528 B` 跨 5 缓存行访问。
- **线程束链式寄存器重建**：每个 lane 仅读取自己的四分区，通过单次 `shfl_tail = __shfl_sync(0xFFFFFFFFu, my_tail, prev_chain_lane(lane))` 并令 `prev_tail = (q == 0) ? 0u : shfl_tail` 还原完整 32 步状态。生产级参考 CUDA GEMV/GEMM 内核位于 `include/xq/vxq_kernels.cuh`（`sm_70`）与 `include/xq/atxq_kernels.cuh`（`sm_80..sm_120a`，XOR 混淆双缓冲 `SMEM-X`）。

---

## 5. `TXQ v1` 超低比特边索引 `W=16` 纯 INT8 `IH4` 网格（`IDs 112..117`）

面向 `1.5–4.0 bpw` 超低比特量化设计，具备**零 2D 输出阿达玛**、**零 LUT**、**零 FP16 ALU**与 **100% 满速 INT8 IMMA**（`mma.m16n8k32.s8.s8`）：

| 格式 ID | 名称 | 标称 `bpw` | `kS`（位/对） | 顶点位宽 `M_BITS` | 状态数 `S` | 瓦片大小（`[16×16]` = 256 权重） | 字数（`u32`） |
|---:|---|---:|---:|---:|---:|---:|---:|
| `112` | `TXQ_T1.5` | `1.5` | `3` | `13` | `8,192` | `48 B`（`16B` 对齐） | `12` |
| `113` | `TXQ_T2.0` | `2.0` | `4` | `12` | `4,096` | `64 B`（`16B` 对齐） | `16` |
| `114` | `TXQ_T2.5` | `2.5` | `5` | `11` | `2,048` | `80 B`（`16B` 对齐） | `20` |
| `115` | `TXQ_T3.0` | `3.0` | `6` | `10` | `1,024` | `96 B`（`16B` 对齐） | `24` |
| `116` | `TXQ_T3.5` | `3.5` | `7` | `9` | `512` | `112 B`（`16B` 对齐） | `28` |
| `117` | `TXQ_T4.0` | `4.0` | `8` | `8` | `256` | `128 B`（`16B` 对齐） | `32` |

- **无相位 1-IMAD `IH4` 成对解码器（`[-30..+30]`，精确中点 `30`，$\sigma = \sqrt{85} \approx 9.2195$，AVX2 `vpmaddubsw` 安全）**：
  ```c
  uint32_t h  = (cw16 & 0xFFFFu) * 0x9E3779B1u;
  uint32_t a  = h - 15u * ((h >> 4) & 0x0F0F0F0Fu);   // 4 字节位于 [0..30]
  uint32_t p  = a + (a >> 16);                        // byte0, byte1 位于 [0..60]
  uint32_t u4 = byte_perm(p0, p1, 0x5410u);           // 4 x u8 位于 [0..60]
  uint32_t s4 = (u4 + 0x62626262u) ^ 0x80808080u;     // 4 x 对称 int8 位于 [-30..+30]，零 xsum!
  ```
- **全雪崩（Full-Avalanche）尾咬环形比特序（`0.000 bpw` 状态开销）**：
  - 每个 `[16×16]` 瓦片包含 `128` 个权重对（`j = 0..127`，行优先）。符号 `syms[j]`（`kS` 位）打包在 `128 * kS` 位环的偏移 `(127 - j) * kS` 处（`N_WORDS = 4 * kS` 个 `uint32_t` 字）。
  - 由此边码字 `cw[j] = (prev_state << kS) | syms[j]` 将最新 `syms[j]` 置于**最低 `kS` 位**，使乘法进位贯穿 `cw * 0x9E3779B1u` 全 32 位。
  - 单次 32 位漏斗移位 `bits = ring32((126 - j) * kS)` 即可无分支同步提取两个相邻码字（`cw[j] = (bits >> kS) & 0xFFFFu`，`cw[j+1] = bits & 0xFFFFu`）。
- **1D `R_128` 行归一化几何（零 2D 输出阿达玛）**：
  - 权重仅沿输入维 `K` 旋转（`1D R_128`），并按输出行缩放（`RowF32`，`K=4096` 时仅 `+0.008 bpw`）。
  - 两个相邻 `[16×16]` 瓦片正好构成一个 `[16×32]` `mma.m16n8k32.s8.s8` A 操作数超级瓦片，在线程束寄存器中直接解码（`include/xq/txq_kernels.cuh`，权重 SMEM `0 B`，`0 B` 溢出）。

---

## 6. 正交沃尔什-阿达玛基（`R_64`、`R_128`、`R_256`）

对于块长 $N \in \{64, 128, 256\}$，$\tilde{w} = \frac{1}{\sqrt{N}} H_N (s_N \odot w)$，$w = s_N \odot (\frac{1}{\sqrt{N}} H_N \tilde{w})$：
- `S64  = {0xD4B26E19u, 0x71E8A34Du}`（`1/sqrt(64) = 0.125f` 精确）
- `S128 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u}`
- `S256 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u, 0x5A3C9E61u, 0xC61D4B8Au, 0x93E7205Cu, 0x38A5F147u}`（`1/sqrt(256) = 0.0625f` 精确）

---

## 7. `BXQ v1.3` 微缩放浮点格式与实测芯片调度策略

1. **`BXQ-MXFP4`（`id = 39`，`32` 元素 = `17 B` = `4.250 bpw`）**：
   - `[1 B UE8M0 共享二的幂缩放 (exp + 127)] + [16 B 打包 FP4 E2M1 半字节]`，采用标准 `GGML_TYPE_MXFP4` 半区拆分顺序（`i = 0..15`：`byte[1 + i] = lo(elem[i]) | (hi(elem[i + 16]) << 4)`）。
   - 采用曲率加权 **`H-MultiScale`（`de ∈ {0, -1, -2}`，`+0 B`，`encode_block_mxfp4_hmultiscale` / `xq_encode_bxq_mxfp4_cuda`）** 与可选双项残差（`quant_block_mxfp4_twoterm`）编码；第二层 **`MXFP4-SP`** `[8×32] = 136 B`（`8 B` 缩放 + `128 B` 半字节，`pack_bxq_mxfp4_sp`）。
   - 在 `B200`（`sm_100a`）上，`MXFP4` 相比 `NVFP4` 拥有更充裕的 TDP 余量（`+97 MHz` 加速时钟）；在 `B300`（`sm_103a`）上调度原生 `Ultra K=96`（`k_size=1<<31`）。
2. **`BXQ-FP4`（`id = 40`，`64` 元素 = `36 B` = `4.500 bpw`）**：
   - `[4 B UE4M3 块缩放（每 16 元素 1 B）] + [32 B 打包 FP4 E2M1 半字节]` + 每张量 FP32 `scale2`。
   - 采用无旋转曲率加权 **`H-MultiScale`（`divs = {6.0, 4.0, 5.0, 3.0, 2.5}`，`+0 B`）** 编码；第二层 **`NVFP4-SP`** `[8×64] = 288 B`（`32 B` 缩放 + `256 B` 码字）。
   - **双项残差 `W4A4`**：用共享 `scale2` 的两个 `36 B` 项表示激活 $A \approx s_2 (Q_1 S_1 + Q_2 S_2)$，权重仅读取一次。
   - **Blackwell Ultra `sm_103a`（`B300`）**：调度原生 `Ultra K=96`（`k_size=1<<31`）`NVFP4`/`MXFP4` Tensor Core 指令与 `2×` `MUFU.EX2`（`227 KiB` SMEM 上限）。
3. **`BXQ-FP6`（`id = 71`，`MXFP6-E2M3`，`32` 元素 = `25 B` = `6.250 bpw`）**：
   - `[1 B UE8M0 二的幂缩放] + [24 B 紧凑 6 位 E2M3 编码]`（每 3 字节小端 `w24` 存放 4 个码字，零填充位，最大幅值 `7.5`）。
   - 第二层 **`MXFP6-SP`** `[8×32] = 200 B`（`8 B` 缩放 + `192 B` 码字）。
   - **消费级 `sm_120a` 熔断保护**：Blackwell 数据中心（`sm_100a`/`sm_103a`）与工作站（`RTX PRO 6000..4000`）全速 `1.00×`，但消费级 GeForce `sm_120a` 被限速至 `0.50×`，因此 `>= 6 bpw` 自动路由至满速 `MXFP8`。
4. **`BXQ-FP8`（`id = 70`，`MXFP8`，`32` 元素 = `33 B` = `8.250 bpw`）**：`[1 B UE8M0] + [32 B E4M3FN]`。
   - 在消费级 GeForce `sm_120a`（`RTX 5090..5060`）上，块缩放 `MXFP8`（`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...f32.e4m3.e4m3.f32.ue8m0`）以精确 FP32 累加实现 **`1.00×` 满速（较普通 `FP8 accF32` 快 `2.00×`）**（`sm_120a` SMEM 上限 `99 KiB`）。

---

## 8. `XQ-KV v2` 在线均值中心化非对称 KV 缓存（`head_dim = 128` 与 `256`）

- **在线按头均值中心化（`RunningHeadMean128`，`+0 B/token`）**：按头流式维护 Welford 均值 $\mu_K, \mu_V \in \mathbb{R}^{128}$（`+0 B/token`），在旋转与量化前消除巨幅 DC 通道偏置，并在每个查询头中一次性精确合并标量 $q \cdot \mu_K$。
- **`head_dim = 128` 均值中心化旋转 Group-32 INT4（`80 B`，较 FP16 `256 B` 降低 `68.8%`）**：施加正交 $R_{128}(k - \mu_K)$ 后执行 `4 × 32` 元素非对称 4-bit 分组量化（`16 B` FP16 缩放/最小值元数据 + `64 B` 打包半字节；`encode_key_head128_k4_rot_centered` / v1 `encode_key_head128_k4_rot`）。
- **`head_dim = 128` 均值中心化球面 Lloyd-Max + 1-bit QJL Key（`2/3/4-bit`：`52 B / 68 B / 84 B`）**：对 $R_{128}(k - \mu_K)$ 归一化坐标采用精确 $\text{Beta}((d-1)/2, (d-1)/2)$ 球面 Lloyd-Max 码本（`sphere_lloyd_centroid` / `kSphereLloyd{2,3,4}`：`32/48/64 B` 打包码字）量化，并附加 `20 B`（`5 × u32`）QJL 与元数据尾部（`qjl5[0..3]` = `16 B` 1-bit Rademacher 符号位，`qjl5[4]` = 低 16b `FP16 unit_scale` | 高 16b `FP16 residual_scale` $\sqrt{\pi / 256}\|r\|_2$；总计 `32/48/64 + 20 = 52/68/84 B`；`encode_key_head128_tq_qjl_centered`）。
- **`head_dim = 128` 均值中心化球面 Lloyd-Max Value（`2/3/4-bit`：`34 B / 50 B / 66 B`）**：对 $R_{128}(v - \mu_V)$ 量化（`encode_val_head128_centered`），支持 FlashAttention 单次末尾逆变换恒等式（`decode_val_head128_centered_rot`：在旋转域累加全部 Value 后于末尾仅执行 1 次 $R_{128}^{-1}$ + $\mu_V$）。
- **`head_dim = 128` 与 `256` 无偏 `NVFP4 + QJL`（`92 B` / `180 B`）**：正交 $H_{128}$/$H_{256}$ + `NVFP4`（`16` 元素 `UE4M3`）+ 1-bit Rademacher QJL 残差（`encode_key_head128_nvfp4_qjl`、`encode_key_head256_nvfp4_qjl`）。
- Query `Q` 始终保持精确 FP32/FP16（严禁对 `Q` 二次量化）。

---

## 9. `XQ-Forge v4.0` 校准、`+0 B` 近端修复、`PV-XQ v4` 与旧版 `VTQ 1.0` 兼容性

- **`XQ-Forge v4.0` 阶段 0 — 零开销等变 SwiGLU 离群通道缩放（`xq.forge.transforms`，`+0 B`，运行时 `0` FLOP）**：
  - 仅对 FFN 中间层离群通道（`rms > threshold * median`，默认 `alpha=0.35, threshold=8.0, max_scale=3.5`）执行精确 SwiGLU 等变缩放 `W_up' = W_up / s[:, None]`、`W_down' = W_down * s[None, :]`，**严禁吸收 RMSNorm 权重**（避免将残差流离群值扩散到全部 `128` 列旋转块）。
- **`XQ-Forge v4.0` 阶段 1 — `Beam-32 / Lookahead-6` GPU 因果 LDLQ + 精确单调全海森 BCD（`xq_forge_v4_block128_cuda`、`xq.forge.bcd`、`xq_encode_txq_w16_fisher_cuda`）**：
  - 按对角海森能量降序排列块（`TXQ` 为 `block_size=16`、`VXQ`/`ATXQ` 为 `block_size=128`，Block-ActOrder），利用不可变反向 Cholesky 因子（`reverse_cholesky_ldlq_factors`）与满秩校准（`N / K >= 10×`）执行精确舒尔补块级 LDLQ 及非对称 GPTAQ 跨层漂移补偿（`asym_alpha = 0.25`）。
  - 在每个 `128` 列块（`VXQ`/`ATXQ`）内，`k_xq_block128_causal_ldlq_v4` 执行全 32-lane 线程束驻留 `Beam-32 / Lookahead-6` + 每 lane Top-3 线程束双调归并（`0 B` 溢出，`~6.4–6.9 KiB` SMEM）与可选精炼初始缩放 `d_init_sc`，随后运行增量精确全海森块坐标下降（`RH = (W_star - Q_cur) @ H_bcd`，`VXQ`/`ATXQ` 按 `block_rows=1`、`TXQ` `[16×16]` 瓦片按 `block_rows=16` 原子单调接受）并以 `+0 B` 执行联合块缩放重解（`heal_block_scales_joint_hessian`）或闭式海森逐行缩放求解（`heal_row_scales_hessian`）。
  - **144 块引擎融合混合比特分配器（`build_144_engine_fused_groups`）**：在全显存驻留层上解耦 `{attn_output}` 与 `{ffn_down}`，每层形成 4 个独立组（`{QKV}`、`{Wo}`、`{Gate+Up}`、`{Down}` × `L` 层 = 36 层共 `144` 组），在 `0` 额外内核启动的前提下 100% 保留融合 GPU 调度（`attn_homog` 与 `ffn_homog_gated`）。
- **`XQ-Forge v4.0` 阶段 2 — `+0 B` 近端端到端 Forward-KL 修复 + 精确二阶高斯-牛顿信赖域 `PV-XQ v4`（`xq.forge.e2e_heal`、`xq.forge.pv_xq`）**：
  - 通过无量纲乘性增益（`scale_eff = scale0 * clamp(g, 0.5, 1.5)`）、全词表 Top-K + 残余尾分布 Forward-KL（`KL(P_T || P_S)`）与近端 L2 锚点正则化（`prox_lambda = 5e-3`）优化现有缩放与 RMSNorm 增益，随后执行 **`PV-XQ v4`**：对逐 token 平均损失 $\mathcal{L} = \frac{1}{N_{\text{tok}}}\sum_{t=1}^{N_{\text{tok}}}\ell_t$（逐 token 输出梯度 $u_t = \partial\ell_t/\partial y_t$、平均损失反向梯度 $g_{y,t} = \frac{1}{N_{\text{tok}}} u_t = \partial\mathcal{L}/\partial y_t$、平均权重梯度 $g_W = \frac{1}{N_{\text{tok}}}\sum_t u_t x_{\text{rot},t}^\top$）计算 $N_{\text{tok}}$-不变高斯-牛顿对角曲率 $H_{ij} = \mathbb{E}[u_i^2]\,\mathbb{E}[x_{\text{rot},j}^2] = (\sum_t g_{y,t,i}^2)(\sum_t x_{\text{rot},t,j}^2)$（修复极值附近结合 True-Fisher `F_out` 引导），构造阻尼自然牛顿目标并离散重编码（`VXQ [1,128]` 与 `TXQ [16,16]`），仅接受满足二阶信赖域门控 $\langle g_W, \Delta W \rangle + \frac{\gamma}{2}\sum H_{ij}\Delta W_{ij}^2 < 0$（$\gamma = 1.5$）及全局接受上限的离散更新，并执行 PV 后缩放/归一化微调 — **零额外线缆字节（`+0 B`），零额外运行时 FLOP**。
- **位级一致的 `TXQ v1` CUDA 解码路径（`include/xq/txq.h` 与 `txq_kernels.cuh`）**：
  - 在 CUDA 路径上，`decode_4wt_u8` 执行 `PRMT` 优先字节重排（`__byte_perm(a0, a1, 0x5410u) + __byte_perm(a0, a1, 0x7632u)`，无进位精确落在 `[0..60]`），再由 `decode_4wt_s8` 转为对称有符号 `int8` `[-30..+30]`。本仓库参考内核（`include/xq/txq_kernels.cuh`）使用有符号 `__dp4a(int, int, ...)`（4-warp 归约，无需 `sum_a` 补偿）与 `mma.m16n8k32.s8.s8`；下游运行时（如 `CUDAXceed`）也可将 `decode_4wt_u8` 直接输入无符号权重 `dp4a.u32.s32` 并每块执行一次 `30 · sum_a` 偏置抵消（`W=8/SK=3`），与规范 `[-30..+30]` 定义保持逐位一致。
- **旧版 `VTQ 1.0`（`VXQ v1`）兼容性**：头文件 `include/vtq/vtq.h` 自动转发至 `include/xq/vxq_v1.h`，对 `VTQ 1.0`（`GGUF Types 64..69`、4 状态 `CCE8`、`R_64` 双块 WHT 及 `Quadpair` 重排）保持 100% 二进制与 API 向后兼容。
