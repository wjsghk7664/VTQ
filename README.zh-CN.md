# XQ (Xceed Quantization) v4.0

[English](README.md) | [한국어](README.ko.md) | **简体中文** | [日本語](README.ja.md)

**面向 NVIDIA GPU（`sm_70` – `sm_120a` / `sm_103a`）与 AVX2 / AVX-VNNI / AVX-512 CPU 的架构特化量化套件。**

规范二进制与数学规格说明（与 v2.2 / v3.0 100% 线格式兼容）：[`FORMAT.zh-CN.md`](FORMAT.zh-CN.md)（[English](FORMAT.md) · [한국어](FORMAT.ko.md) · [日本語](FORMAT.ja.md)）

---

## 1. 设计理念

每代 GPU 微架构在 HBM/GDDR 带宽、INT32 与 FP32 ALU 发射比例、Tensor Core 输入格式（`FP16`、`INT8`、`FP8`、`NVFP4`、`MXFP4`、`MXFP6`、`MXFP8`）、SMEM 上限（`64–227 KiB`）以及消费级 `accF32` 熔断限速方面都有截然不同的物理瓶颈。**XQ v4.0**（与 v2.2 / v3.0 100% 线格式兼容）在 **0-LUT 代数格状核心**、**`XQ-Forge v4.0`**、**原生 `BXQ-MXFP4`（`id=39`）**、**均值中心球面 `XQ-KV v2`**、**40-GPU 真实芯片图谱调度器**与可移植 **`xq_manifest.json`** 描述符之上，划分了**架构特化的线格式与内核家族**：

- **超精简 0-`rotr` 代数格状核心（`VXQ v2.1` 与 `ATXQ v2`，`3.5–6.0 bpw` 主力）**：
  - `Q2`（`1-IMAD`）：`A = x * K0(phase); cv = A - 15 * ((A >> 4) & 0x0F0F0F0F)` → `[0..30]`，精确整数中点 `15`，**`1.25 op/wt`**（`0.75 INT32 op/wt`）。
  - `Q4`（`2-IMAD` Irwin-Hall）：`qA + qB` → `[0..60]`，精确整数中点 `30`，类高斯尾部（`3.19σ`，峰度 `2.68`），**`~2.70 op/wt`**。
  - 全部 13 个档位均满足**精确整数 `center_u8`（`0.00000` 小数残差）** → Volta `0x6000`（`m8n8k4`）与 Blackwell `0x4C00`（`FP16`）直连 HMMA 实现 **`0` 次 `xsum`**、**`0 B` 权重 SMEM**、**`0` LUT**。
  - 同一比特流支持**双模式 `u8` / 对称 `s8`**：`(q_u8 + splat(s8_bias)) ^ 0x80808080` 零开销还原无 `xsum` 的 `[-center_u8, +center_u8]` `int8`，在全部消费级 GeForce 与 DC/WS GPU 上驱动 **`1.00×` 满速 INT8 IMMA**。
  - **AVX2 `vpmaddubsw` 安全性**：**11/13 个档位**（`T0.5`–`T5.0` 与 `T4.0-Fast`）满足 `max_u8 <= 128`（`2 × 88 × 127 = 22,352 < 32,767`，零 `i16` 饱和溢出）。
- **超低比特边索引 `W=16` 纯 INT8 格状编码（`TXQ v1`，`1.5–4.0 bpw`，GGUF ID `112..117`）**：
  - **无相位 `1-IMAD` `IH4` 成对解码器**（`[-30..+30]`，精确中点 `30`，`0` LUT、`0` `rotr`、`0` FP16 ALU，AVX2 `vpmaddubsw` 安全），配合 `[16×16]` 瓦片（`48..128 B`，恒为 `16B` 对齐）与全雪崩环形尾咬（`0.000 bpw` 状态开销）。
  - **1D `R_128` 行归一化几何（零 2D 输出阿达玛！）**：彻底消除运行时输出阿达玛开销；两个相邻 `[16×16]` 瓦片直接构成一个 `[16×32]` `mma.m16n8k32.s8.s8` A 操作数超级瓦片并在线程束寄存器内解码（`include/xq/txq_kernels.cuh`，权重 SMEM `0 B`，`0 B` 溢出）。
- **开放起点 Warp-Chained 128 元素（32 步）流**：
  - 每个 128 元素 `VXQ`/`ATXQ` 块切分为 4 个象限（`q = 0..3`，每 lane 8 步 = 32 权重）。每个 GPU lane 仅加载自身象限（`1× LDG.64/128`），通过**仅 1 次 `__shfl_sync`**（`0.03 op/wt`，`q == 0` 掩码为 `0`）获取 `prev_tail`，以 `0 B` 权重 SMEM 与 `+0 B` 线开销保持完整 32 步质量。
- **40-GPU 真实芯片图谱调度（`AXQ v1` / `HXQ v2` / `BXQ v1.2`）**：
  - **消费级 `sm_120a`（`RTX 5090..5060`）`MXFP8` `2.00×` 免费加速与 `FP6` 熔断保护**：以满速 `1.00×` 运行块缩放 `MXFP8`（`UE8M0`，`accF32`，较 `0.50×` 限速的普通 `FP8 accF32` 快 `2.00×`），并保护 `MXFP6-E2M3`（工作站 `RTX PRO 6000..4000`/DC 为 `1.00×`，消费级 GeForce 限速 `0.50×`）。
  - **Blackwell Ultra `sm_103a`（`B300`）**：调度原生 `Ultra K=96` `NVFP4`/`MXFP4`（`1.50×` 吞吐）与 `2×` `MUFU.EX2`（`227 KiB` SMEM vs. `sm_120a` `99 KiB`）。
  - **四代消费级 `accF32` `0.50×` 熔断感知（`sm_75`/`86`/`89`/`120a`）**：将 Sub-4 / 4-bit 解码路由至满速 `1.00×` `INT8 IMMA`（`ATXQ`/`TXQ`），将 Ada 消费级 `FP8` 预填充路由至 `accF16`（`2.00×`）。
  - **Hopper `sm_90a`（`H100` `50 MiB` L2 / `H200` `60 MiB` L2）**：调度 `WGMMA_FP8` 与寄存器驻留 `WGMMA_FP16_accF32_RS`（针对 `H200` `4.8 TB/s` ALU 上限启用 `T4.0-Fast` `Q2`）。
- **无偏与均值中心球面 KV-Cache 量化（`XQ-KV` / `XQ-KV v2`）**：
  - `head_dim = 128`：流式旋转 Group-32 INT4 Key（`R_128`，**`80 B`** 对比 `256 B` FP16 = **`-68.8%` KV VRAM**）与 **`XQ-KV v2`** 在线逐头均值中心球面 Lloyd-Max `2/3/4-bit` Key/Value（`RunningHeadMean128`、`k4_rot_centered` `80 B`、`tq_qjl_centered` `52/68/84 B`、`val_centered` `34/50/66 B`、FlashAttention 单次最终逆变换恒等式），以及无偏 `H_128` + `NVFP4` + `1-bit` Rademacher QJL Key（`92 B`）。
  - `head_dim = 256`：正交 `H_256` Hadamard 旋转 + `NVFP4`（`16` 元素 `UE4M3`）+ `1-bit` Rademacher QJL 残差（`180 B`），Query 始终保持精确 `FP32`/`FP16`。
- **原生 Blackwell 微缩放格式（`BXQ v1.3`，`GGUF 39/40/70/71`）**：
  - 新增原生 **`BXQ-MXFP4`（`id=39`，`17 B/32 = 4.250 bpw`）**，采用规范半拆分半字节打包（`i = 0..15` 时 `byte[1+i] = lo(elem[i]) | (hi(elem[i+16]) << 4)`）、`[8×32]=136 B` SP 瓦片、`H-MultiScale de ∈ {0,-1,-2}` 与 2 项残差编码，与 `BXQ-NVFP4`（`id=40`）、`BXQ-MXFP8`（`id=70`，消费级 `sm_120a` `2.00×`）和 `BXQ-MXFP6-E2M3`（`id=71`）协同工作。
- **共享校准与修复引擎（`XQ-Forge v4.0`，`+0 B` 线格式开销）**：
  - **Beam-32 / Lookahead-6 线程束双调 CUDA 编码器**（`xq_forge_v4_block128_cuda`，全部 13 档位 `0 B` 溢出）：将活动束宽翻倍（`16 → 32`），支持每 lane Top-3 双调归并与可选 `d_init_sc` 尺度热启动。
  - **精确单调全海森块坐标下降（`bcd.py`）**：通过精确舒尔补残差追踪 `RH = (W_star - Q_cur) @ H` 在 `VXQ`（`Blk128F16`）与 `TXQ`（`[16×16]` 瓦片）上保证单调误差下降。
  - **144 块引擎融合混合比特分配器（`build_144_engine_fused_groups`）**：将 `wo` 与 `ffn_down` 从 `{QKV}` 和 `{Gate+Up}` 打包组解耦，在全显存常驻层上以 `0` 额外内核启动开销实现 `144` 个独立精度组（`min_tier=T2.0`，零 `T1.5`）。
  - **Fisher 加权 `W=16` Viterbi CUDA 编码器**（`xq_encode_txq_w16_fisher_cuda`）、**Proximal 锚定端到端 Forward-KL 修复**（`240` 步，`prox_lambda=5e-3`，相对 v2.2 将零重叠 OOD-AVG KL 降低 **`-60.7%` 至 `-66.1%`**）、具备 True-Fisher 曲率引导与全局接受上限的 **`PV-XQ v4` 二阶信赖域门控（`pv_xq.py`）**，以及 **SwiGLU 等变 `TopOut` 变换（`transforms.py`）**（推荐用于无块尺度/FP4 格式）。
- **100% 历史兼容（`VXQ v1` / `VTQ 1.0`）**：
  - `include/vtq/vtq.h`、`python/vtq_codec.py` 与 `libvtq_enc.so` 对既有 `VTQ 1.0`（`GGUF 64..69`）资产保持逐比特完全兼容。

---

## 2. 架构编解码器矩阵

| 编解码器家族 | 目标硬件 | GGUF / XQ ID | 分块布局与执行路径 | 尺度模式 |
|---|---|---|---|---|
| **`VXQ v2.1`** | Volta（`sm_70`：V100 / Titan V） | `80..92` | `[8×128]` Quadpair → `0x6000` 直连 `FP16` HMMA（`m8n8k4`，`0 B` 权重 SMEM，`0` `xsum`） | `RowF32` / `Blk128F16` |
| **`VXQ v1`（`VTQ 1.0`）** | Volta（`sm_70` 历史兼容） | `64..69` | 历史 `[8×128]` Quadpair `VTQ_T2..VTQ_T5`（`+0.125 bpw` FP16 尺度） | `Blk128F16` |
| **`ATXQ v2`** | Turing（`sm_75`）、Ampere（`sm_80`/`sm_86`）、Ada（`sm_89`）、Hopper（`sm_90a`）、Blackwell Sub-4（`sm_120a`）、x86 AVX2 / VNNI | `96..108` | `[8×128]` `AdaPair-S8` → 双模式 `u8`（`vpmaddubsw`）/ 对称 `s8`（`1.00×` `mma.s8`，`0` `xsum`） | `RowF32` / `Blk128F16` |
| **`TXQ v1`** | 全 GPU（`sm_70`–`sm_120a`）与 CPU（`1.5..3.0 bpw` 主力） | `112..117` | `[16×16]` 1D `R_128`（`0` OutHad）→ `[16×32]` 纯 `INT8` `IH4`（`0` FP16 ALU，`1.00×` `dp4a`/`mma.s8`） | `RowF32`（`+0.008 bpw`） |
| **`AXQ v1`** | Ada Lovelace（`sm_89`：RTX 4090 / 6000 Ada / L40S） | `ATXQ`/`TXQ` + `FP8` 策略 | 双 8：`ATXQ`/`TXQ` 解码 + 消费级 `FP8 accF16`（`2.00×`）/ DC-WS `FP8 accF32` 预填充 | `RowF32` / `Blk128F16` |
| **`HXQ v2`** | Hopper（`sm_90a`：H100 `50 MiB` L2 / H200 `60 MiB` L2） | `ATXQ` + `FP8` 策略 | `WGMMA_FP8` 与 `WGMMA_FP16_accF32_RS`；面向 H200 `4.8 TB/s` 自动选用 `T4.0-Fast`（`Q2`） | `RowF32` / `Blk128F16` |
| **`BXQ v1.3`** | Blackwell（`sm_100a` B200、`sm_103a` B300 Ultra、`sm_120a` PRO/50xx） | `39`（`MXFP4`）、`40`（`NVFP4`）、`70`（`MXFP8`）、`71`（`MXFP6`） | 原生 `MXFP4`（`id=39` 半拆分，`17 B/32`）、`NVFP4`（`sm_103a` `K=96`）、`MXFP6-E2M3`（DC/WS `1.00×`）、`MXFP8`（消费级 `2.00×` `accF32`） | `UE4M3` / `UE8M0` |
| **`XQ-KV v2`** | 全 GPU 与 CPU 目标 | `34..84 B`（`128-dim`）、`180 B`（`256-dim`） | 均值中心球面 Lloyd-Max `2/3/4-bit`（`k4_rot_centered` `80 B`、`tq_qjl_centered` `52/68/84 B`、`val_centered` `34/50/66 B`）；`H_256` + `NVFP4` + QJL（`180 B`） | `FP16` / `UE4M3` + `FP32` |

---

## 3. 规范格状表与真实硅片实测验证

### 3.1 `VXQ v2.1` 与 `ATXQ v2` 13 档位表（`V100 sm_70` 与 `RTX 3060 sm_86`，误差 `0.0e+00`，`0` 溢出）

| 档位 | VXQ / ATXQ ID | 标称 `bpw` | 核心 | `L` / `kS_c` / `f` | `sc` / `Δ` | `center_u8` / `max_u8` | AVX2 `vpmaddubsw` 安全 | `VXQ v2.1` 高斯 SQNR（V100，`R_128`） | `ATXQ v2` 高斯 SQNR（V100，`R_128`） | 相对自家 `VXQ v1`（`VTQ 1.0`，V100） |
|---|---:|---:|---|---|---|---:|:---:|---:|---:|---:|
| **`T0.5`** | `80` / `96` | `0.5` | `Q2` | `16` / `2` / `0` | `1` / `0` | `15` / `30` | 是 | `2.23 dB` | `2.23 dB` | — |
| **`T1.0`** | `81` / `97` | `1.0` | `Q2` | `32` / `4` / `0` | `1` / `0` | `15` / `30` | 是 | `5.03 dB` | `5.03 dB` | — |
| **`T1.5`** | `82` / `98` | `1.5` | `Q2` | `24` / `6` / `0` | `1` / `0` | `15` / `30` | 是 | `8.07 dB` | `8.04 dB` | — |
| **`T2.0`** | `83` / `99` | `2.0` | `Q2` | `32` / `8` / `0` | `1` / `0` | `15` / `30` | 是 | `10.94 dB` | `10.94 dB` | `+0.73 dB`（`10.21 dB`） |
| **`T2.5`** | `84` / `100` | `2.5` | `Q2` | `24` / `6` / `1` | `1` / `6` | `18` / `36` | 是 | `13.83 dB` | `13.83 dB` | `+1.02 dB`（`12.81 dB`） |
| **`T3.0`** | `85` / `101` | `3.0` | `Q4` | `32` / `8` / `1` | `1` / `8` | `34` / `68` | 是 | `16.65 dB` | `16.62 dB` | `+0.48 dB`（`16.17 dB`） |
| **`T3.5`** | `86` / `102` | `3.5` | `Q2` | `24` / `6` / `2` | `1` / `4` | `21` / `42` | 是 | `19.86 dB` | `19.86 dB` | `+0.94 dB`（`18.92 dB`） |
| **`T4.0`** | `87` / `103` | `4.0` | `Q4` | `32` / `8` / `2` | `1` / `4` | `36` / `72` | 是 | `22.67 dB` | `22.70 dB` | `+0.36 dB`（`22.31 dB`） |
| **`T4.5`** | `88` / `104` | `4.5` | `Q4` | `24` / `6` / `3` | `1` / `4` | `44` / `88` | 是 | `25.64 dB` | `25.68 dB` | — |
| **`T5.0`** | `89` / `105` | `5.0` | `Q4` | `32` / `8` / `3` | `1` / `4` | `44` / `88` | 是 | `28.79 dB` | `28.82 dB` | `+0.43 dB`（`28.36 dB`） |
| **`T5.5`** | `90` / `106` | `5.5` | `Q2` | `24` / `6` / `4` | `3` / `4` | `75` / `150` | `i16` 路径* | `31.76 dB` | `31.78 dB` | — |
| **`T6.0`** | `91` / `107` | `6.0` | `Q4` | `32` / `8` / `4` | `3` / `4` | `120` / `240` | `i16` 路径* | `34.77 dB` | `34.81 dB` | — |
| **`T4.0-Fast`** | `92` / `108` | `4.0` | `Q2` | `32` / `8` / `2` | `1` / `4` | `21` / `42` | 是 | `22.93 dB` | `22.96 dB` | `+0.62 dB`（`22.31 dB`） |

### 3.2 `TXQ v1` 6 档位表（`W=16` 全雪崩环，`V100` 与 `RTX 3060`，`ring/dp4a/imma = 0.0e+00`，`0` 溢出）

| 档位 | GGUF ID | 标称 `bpw` | `kS` / `S` | 瓦片大小（`[16×16]`） | `V100` 高斯 SQNR（`262K` wts） | `RTX 3060` `xq_enc_test` SQNR（`32K` wts） | 环 / `dp4a` / `IMMA` 一致性 |
|---|---:|---:|---|---:|---:|---:|:---:|
| **`TXQ_T1.5`** | `112` | `1.5` | `3` / `8,192` | `48 B` | `8.40 dB` | `8.41 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.0`** | `113` | `2.0` | `4` / `4,096` | `64 B` | `11.47 dB` | `11.32 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.5`** | `114` | `2.5` | `5` / `2,048` | `80 B` | `14.41 dB` | `14.28 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.0`** | `115` | `3.0` | `6` / `1,024` | `96 B` | `17.36 dB` | `17.24 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.5`** | `116` | `3.5` | `7` / `512` | `112 B` | `20.26 dB` | `20.13 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T4.0`** | `117` | `4.0` | `8` / `256` | `128 B` | `23.01 dB` | `22.94 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |

> *\*`T5.5` 与 `T6.0` 在全部 GPU（`sm_70`–`sm_120a`）、AVX-VNNI 与 AVX-512 VNNI 上全速运行；仅旧版 AVX2 CPU 自动展宽至 `i16`。全部 6 个 `TXQ` 档位满足 `max_u8 = 60 <= 128`（100% AVX2 安全）。*

### 真实硅片内核屋顶线与 9 架构 SASS 审计

- **Volta `sm_70`（`Tesla V100-SXM2-16GB`，原始 `uint4` HBM2 上限 = `889.4 GB/s`，`[12288×8192]` `RowF32`，`0 B` 溢出，`0 B` 权重 SMEM）**：
  - `VXQ/ATXQ` `R=1`（`dp4a.s32`）：`T2.0` **`741.0 GB/s`**（`83.3%`）· `T4.0-Fast` **`810.6 GB/s`**（`91.1%`）· `T6.0` **`827.8 GB/s`**（**`93.1%` HBM2**）；`R=8/16`（`0x6000` HMMA）：**`22.6–26.8 TFLOPS`**。
  - `TXQ v1` `R=1`（`dp4a.s32`，`0` OutHad）：`TXQ_T2.0` **`0.071 ms`（`353.4 GB/s`）** · `TXQ_T3.0` **`0.094 ms`（`401.7 GB/s`）**。
- **Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`，原始 `uint4` GDDR6 上限 = `335.5 GB/s`，稠密 INT8 `IMMA` 峰值 = `100.1 TOPS`，`0 B` 溢出，误差 `0.0e+00`）**：
  - `ATXQ v2`（`[12288×8192]`）：`R=1` `T4.0-Fast` **`310.4 GB/s`**（`92.7%` GDDR6）；`R=8` IMMA `T4.0-Fast` **`323.5 GB/s`**（`96.4%`）· `T5.0` **`328.1 GB/s`**（`97.8%`）；`R=256` `T4.0-Fast` **`55.7 TOPS`** · `T2.0` **`64.0 TOPS`**。
  - `TXQ v1`（`0` OutHad，`0` FP16 ALU，`0 B` 权重 SMEM）：
    - `[4096×4096]`：`TXQ_T2.0` `R=1` **`0.031 ms`**，`R=16` **`0.079 ms`（`6.8 TOPS`）**，`R=64` **`0.109 ms`（`19.7 TOPS`）**，`R=256` **`0.263 ms`（`32.6 TOPS`）**；`TXQ_T3.0` `R=1` **`0.042 ms`**，`R=64` **`0.104 ms`（`20.6 TOPS`）**，`R=256` **`0.317 ms`（`27.1 TOPS`）**。
    - `[12288×8192]`：`TXQ_T2.0` `R=1` **`0.148 ms`（`170.3 GB/s`）**，`R=64` **`38.4 TOPS`**，`R=256` **`43.4 TOPS`**；`TXQ_T3.0` `R=1` **`0.194 ms`（`194.5 GB/s`）**，`R=64` **`32.1 TOPS`**，`R=256` **`34.8 TOPS`**。
- **9 架构 Cubin 零溢出与 `nvdisasm` SASS 审计（`nvcc 12.9 -O3`）+ Windows MSVC `/W4 /WX`**：
  - **`sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_89`、`sm_90a`、`sm_100a`、`sm_103a`、`sm_120a`** 全 9 架构入口内核（涵盖本仓库有符号参考 `include/xq/txq_kernels.cuh` 内核以及下游 `CUDAXceed` `1d426dc` 运行时的 `PRMT` 优先 `decode_4wt_u8` + `dp4a.u32.s32` + `sum_a` `W=8/SK=3` 内核，`40–57 regs`，`<= 8.5 KiB` SMEM）均以 **`0 B` 溢出写 / `0 B` 溢出读**通过；Windows MSVC 2022（`/W4 /WX`）+ `nvcc 12.9 sm_86`（`CUDAXceed` `CX_MODEL_SCOPE=all`，`46/46`）**`0` 警告 · `0` 溢出**通过。
  - 解码 INT32 ALU 指令数（`nvdisasm`）：`ATXQ T2.0` **`1.41–1.50 op/wt`**；`ATXQ T4.0-Fast` **`2.09–2.19 op/wt`**；`TXQ v1`（`32` 权重 → `int8x4`）**`4.56–4.59 op/wt`（`0` FP16 ops）**。

### 真实 36 层 `Qwen3-8B` 端到端 WikiText-2 PPL 与 Forward-KL 验证

#### A. `XQ v2.2` + `XQ-Forge v2.2`（`seq = 2048`，全量 `146` 块 = 输入 `299,008` / 计分 `298,862` WikiText-2 测试 Token，互不重叠 `131,072` 校准 Token）

基于 `Qwen3-8B-Q8_0.gguf`（36 层全部 252 个线性层量化，内嵌 BPE 分词器；`wiki.test.raw` 共分词为 `299,078` tokens，按 `146 × 2048 = 299,008` 互不重叠输入块切分并丢弃末尾 `70` 余数 token，PPL 与全词表 Top-64+残余尾 Forward-KL 均以 `146 × 2047 = 298,862` 个下一 token 预测为分母汇总；严格在互不重叠 `wiki.train.raw` `64 × 2048 = 131,072` tokens = `K = 12,288` 的 `10.67×` 满秩上校准与修复；`Q8_0` 教师基准 **`PPL = 9.7397`**）：

| 配置（`Qwen3-8B`） | 有效 `bpw` | GGUF 体积 | 缩放模式 | Pre-Heal PPL | Pre-Heal Test KL | **Post `+0 B` Heal PPL** | **Post-Heal Test KL** | 修复步数（`skip=0`） |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`Q8_0` 教师基准** | `8.500` | `8.11 GiB` | `Blk32` | `9.7397` | `0.0000` | — | — | — |
| **`VXQ_T4.0-Fast`**（`Q2` 1-IMAD） | `4.125` | `4.574 GiB` | `Blk128F16` | **`9.8598`**（`+0.120`） | **`0.0162`** | **`9.6218`**\* | **`0.0170`** | `120` |
| **`VXQ_T3.5`** | `3.625` | `4.169 GiB` | `Blk128F16` | **`9.9761`**（`+0.236`） | **`0.0325`** | **`9.6068`**\* | **`0.0307`** | `150` |
| **`VXQ_T3.0`** | `3.125` | `3.765 GiB` | `Blk128F16` | **`10.1784`**（`+0.439`） | **`0.0625`** | **`9.7137`**\* | **`0.0546`** | `180` |
| **`TXQ_T3.0`（`1D-0OutHad`）** | **`3.008`** | **`3.669 GiB`** | `RowF32` | **`10.1843`**（`+0.445`） | **`0.0703`** | **`9.8376`**（`+0.098` / `+1.00%`） | **`0.0602`**（`-14.4%`） | `200` |
| **`TXQ_T2.5`（`1D-0OutHad`）** | **`2.508`** | **`3.265 GiB`** | `RowF32` | **`10.7298`**（`+0.990`） | **`0.1344`** | **`10.0698`**（`+0.330` / `+3.39%`） | **`0.1050`**（`-21.9%`） | `200` |
| **`VXQ_T2.0`** | **`2.125`** | **`2.957 GiB`** | `Blk128F16` | **`11.7020`**（`+1.962`） | **`0.2716`** | **`10.4818`**（`+0.742` / `+7.62%`） | **`0.1904`**（`-29.9%`） | `200` |
| **`TXQ_T2.0`（`1D-0OutHad`）** | **`2.008`** | **`2.861 GiB`** | `RowF32` | **`11.9490`**（`+2.209`） | **`0.2886`** | **`10.6359`**（`+0.896` / `+9.20%`） | **`0.1956`**（`-32.2%`） | `250` |
| `TXQ-2D`（2D 双 Hadamard A/B） | `2.008` | — | `RowF32` | `11.8066` | `0.2646` | `10.6517`（`+0.912`） | `0.1939` | `250` |
| `TXQ_T2.0` RTN（消融基线） | `2.008` | — | `RowF32` | `45.9511` | `1.7604` | `45.9511`（`+36.21`） | `1.7604` | `0` |

> *\*关于 `VXQ`（`Blk128F16`，`54.26M` 逐块 FP16 缩放）的说明：在互不重叠 `wiki.train.raw` 上执行的 `+0 B` Forward-KL 修复既严格降低教师前向 KL（`T3.0` `0.0625 → 0.0546`、`T3.5` `0.0325 → 0.0307`），也带来轻微的域内分布校准，使 Post-Heal PPL 略低于 `Q8_0`（`9.7397`）；因此同时并列报告 Pre-Heal PPL、Post-Heal PPL 与 Teacher Forward-KL。`2.008 bpw` 的 `TXQ-1D` 对比 `TXQ-2D` 对照实验证明，经 `+0 B` 修复后 `1D-0OutHad`（`10.6359`）在质量与速度上双双优于 `2D`（`10.6517`），因为 1D `RowF32` 缩放与物理输出神经元 1:1 对应且零输出 Hadamard 运行时开销。*

#### B. `BXQ` 原生微缩放与 `XQ-KV` 缓存（`Q8_0` 基准 **`PPL = 14.5128`**，`8K`–`16K` 校准 Token）

| 配置 | 有效 `bpw` | 模式 | WikiText-2 PPL | 平均 Token KLD（相对 `Q8_0`） | Top-1 一致率 |
|---|---:|---|---:|---:|---:|
| **`Q8_0` 基准** | `8.500` | 基准 | `14.5128` | `0.00000` | `100.00%` |
| **`VXQ v2.1 T5.0` / `T6.0`** | `5.125` / `6.125` | 无数据（`Blk128F16`） | `14.4811` / `14.5805` | `0.01967` / `0.00529` | `93.46%` / `96.83%` |
| **`BXQ-FP4`（`HMS5` / `+Real-H`）** | `4.500` | `+0 B` 5 分母 / `diag(H)` 加权 | `14.8915` / `14.9827` | `0.06254` / `0.05133` | `88.81%` / `89.91%` |
| **`BXQ-FP6-E2M3`（`+Real-H`）** | `6.250` | `diag(H)` 加权（`+0 B`） | **`14.5366`** | **`0.00747`** | **`96.14%`** |
| **`XQ-KV`（`128-dim k4_rot`，`FP16 V` / `+V4`）** | `80 B K` | 基于 `Q8_0` 权重（`-68.8%` K 显存，推荐） | **`14.5825`** / **`14.6170`** | **`0.02624`** / **`0.02828`** | **`93.27%`** / **`93.22%`** |
| **`XQ-KV`（`128-dim nvfp4_qjl`，`FP16 V`）** | `92 B K` | 基于 `Q8_0` 权重（`-64.1%` K 显存） | `15.1675` | `0.08383` | `88.22%` |

#### C. CUDAXceed Dense 运行时端到端实测基准（`Qwen3-8B`，100% 全显存，`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`，纯自回归 `T=0.0`，`--no-drafter`，3 次取最佳）

- **Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`，28 SMs，2.25 MiB L2，GDDR6 `335 GB/s`，Windows 11 WDDM，MSVC 19.44 `/W4 /WX` + CUDA 12.9）**：

| 配置（`Qwen3-8B`） | 体积 | `N=1` 解码（EN / KO） | `4K` / `16K` / `32K` 纯预填充（`vx-prefill`） | `C=16` 纯解码（`agg`） |
|---|---:|---:|---:|---:|
| `VTQ_T4`（`Q8_0` 头，`22.31 dB`） | `4.57 GiB` | `41.44 tok/s` | `1,695.9 tok/s`（`4K`） | `261.03 tok/s`（`225.24`） |
| **`ATXQ_T4F`**（`Q8_0` 头，`22.91 dB`） | `4.57 GiB` | **`60.40 tok/s`**（`+45.8%`） | **`2,329.8 tok/s`**（`4K`，`+37.4%`） | **`292.14 tok/s`**（`257.46`） |
| **`ATXQ_T4F` Full**（`ATXQ_T4F` 头） | `3.94 GiB` | **`72.28 tok/s`**（矩阵乘带宽 `~95%`） | `2,301.3 tok/s`（`4K`） | **`799.60 tok/s`**（`572.64`，`3.06×`） |
| **`TXQ_T3.0` Full**（`TXQ_T3` 头） | `3.27 GiB` | **`76.61 tok/s`**（`13.05 ms/tok`） | `2,294.6 tok/s`（`4K`） | **`757.02 tok/s`**（`549.64`） |
| **`TXQ_T3.0`**（`Q8_0` 头，`PRMT` `W=8/SK=3`） | `3.67 GiB` | **`69.16`** / **`69.38 tok/s`**（`+10.8%`） | **`2,067.6 / 1,472.9 / 1,051.5 tok/s`** | **`564.30 tok/s`**（`496.09`，`kv=int8 ctx=1024`） |
| **`TXQ_T2.0`**（`Q8_0` 头，`PRMT` `W=8/SK=3`） | `2.86 GiB` | **`75.03`** / **`75.24 tok/s`**（`+16.4%`） | **`2,126.0 / 1,592.1 / 1,065.5 tok/s`** | **`546.38 tok/s`**（`481.12`，`kv=int8 ctx=1024`） |

- **Volta `sm_70`（`Tesla V100-SXM2-16GB`，80 SMs，实测 HBM2 D2D `815 GB/s`，统一 `Q8_0` 头同口径实测 + Full 量化头实测）**：

| 配置（`Qwen3-8B`） | 体积 | `1×` 解码（EN / KO） | `2× NVLink TP=2` | `4K` / `16K` / `32K` 纯预填充 | `C=16` 纯解码（`agg`，`TTFT`） |
|---|---:|---:|---:|---:|---:|
| `Q8_0` 基准 | `8.11 GiB` | `80.26 tok/s` | `119.63 tok/s` | `3,473.1 / 2,428.4 / 1,780.6 tok/s` | `249.82 tok/s`（`167.50`，`255.8 ms`） |
| **`VXQ_T4.0-Fast`**（`Q2` 1-IMAD） | `4.57 GiB` | **`127.20`** / `126.65` | **`166.22 tok/s`** | `3,591.0 / 2,485.9 / 1,804.7 tok/s` | **`881.45 tok/s`**（`774.65`，`21.1 ms`，`4.62×`） |
| **`VXQ_T3.5`** | `4.17 GiB` | **`117.09`** / `116.88` | **`153.44 tok/s`** | `3,571.8 / 2,487.7 / 1,810.2 tok/s` | **`853.74 tok/s`**（`753.69`，`21.1 ms`，`4.50×`） |
| **`VXQ_T3.0`** | `3.77 GiB` | **`120.42`** / `120.33` | **`175.86 tok/s`** | `3,571.4 / 2,486.1 / 1,809.4 tok/s` | **`851.18 tok/s`**（`751.71`，`21.1 ms`，`4.49×`） |
| **`VXQ_T2.0`** | `2.96 GiB` | **`150.50`** / `150.64`（`1.88×`） | **`207.66 tok/s`**（`1.74×`） | `3,593.4 / 2,487.9 / 1,803.9 tok/s` | **`932.66 tok/s`**（`814.31`，`21.0 ms`，**`4.86×`**） |
| **`TXQ_T3.0`**（`PRMT` `W=8/SK=3`） | `3.67 GiB` | **`132.14 tok/s`**（`+19.3%`，`1.65×`） | **`169.20 tok/s`** | **`3,619.0 / 2,504.0 / 1,807.7 tok/s`** | `576.77 tok/s`（`462.79`，`56.4 ms`，`2.76×`） |
| **`TXQ_T2.5`**（`PRMT` `W=8/SK=3`） | `3.27 GiB` | **`135.78`** / `135.30`（`1.69×`） | **`170.94 tok/s`** | — | — |
| **`TXQ_T2.0`**（`PRMT` `W=8/SK=3`） | `2.86 GiB` | **`141.96`** / `141.76`（`1.77×`） | **`191.36 tok/s`**（`1.60×`） | `3,610.2 / 2,495.2 / 1,812.1 tok/s` | `535.92 tok/s`（`429.64`，`54.9 ms`，`2.56×`） |
| **`VXQ_T4F` Full**（`VXQ_T4F` 头） | `4.00 GiB` | **`141.92 tok/s`**（HBM2 `>95%`） | — | — | **`1,024.80 tok/s`**（`759.28`） |

#### D. `XQ v4.0` 对比 `XQ v3.0`：零重叠 4 分割 OOD 质量与单卡 V100 运行时突破（`Qwen3-8B`）

严格在 `wt_test`、`ood_code`、`ood_en`、`ood_ko` 四个测试分割零重叠的均衡多域校准块上完成校准与 Proximal Forward-KL 修复（v3 `200` 步，v4 `240` 步，`prox_lambda=5e-3`；教师 `Q8_0` PPL `9.740 / 3.115 / 8.124 / 6.235`，`Q8_0` LMH 主体同口径对比；`KL` 与 `EAR` 基于稀疏教师 `Top-64 + 聚合残余尾` 计算，其中 `EAR` 为 Top-64 + 聚合尾上界）：

| 配置（`Qwen3-8B`） | 有效 `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL（相对 v2.2）** | **OOD-AVG EAR** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 4 v2.2 `VXQ_T2.0`（基准） | `2.125` | `10.481 / 0.1904` | — | — | — | `0.4716` | `0.7788` |
| Wave 4 v2.2 `TXQ_T2.0`（基准） | `2.008` | `10.635 / 0.1955` | — | — | — | `0.4690` | `0.7827` |
| Wave 4 v2.2 `TXQ_T2.5`（基准） | `2.508` | `10.071 / 0.1050` | — | — | — | `0.2469` | `0.8514` |
| Wave 4 v2.2 `TXQ_T3.0`（基准） | `3.008` | `9.835 / 0.0602` | — | — | — | `0.1382` | `0.8931` |
| `B8` `VXQ_T2.0` v3（均匀） | `2.125` | `11.399 / 0.2775` | `3.717 / 0.2774 / 0.8619` | `8.899 / 0.2071 / 0.8625` | `6.342 / 0.0905 / 0.9095` | `0.1917`（`-59.4%`） | `0.8780` |
| **`V4_A2` `VXQ_T2.0` v4.0**（均匀，`+0 B`） | `2.125` | **`11.359 / 0.2662`** | **`3.727 / 0.2696 / 0.8653`** | **`8.966 / 0.2011 / 0.8652`** | **`6.347 / 0.0859 / 0.9121`** | **`0.1855`**（`-60.7%`） | **`0.8809`** |
| `B1` `TXQ_2.0` v3（均匀） | `2.008` | `11.223 / 0.2616` | `3.681 / 0.2633 / 0.8673` | `8.899 / 0.2002 / 0.8636` | `6.309 / 0.0883 / 0.9113` | `0.1839`（`-60.8%`） | `0.8807` |
| `B7` `TXQ_2.0` v3 混合（`min_ks=3`） | `2.008` | `11.230 / 0.2570` | `3.669 / 0.2582 / 0.8701` | `8.898 / 0.1966 / 0.8669` | `6.352 / 0.0851 / 0.9131` | `0.1800`（`-61.6%`） | `0.8834` |
| `B10` 72 块融合 Mixed-`VXQ` v3 | `2.250` | `11.255 / 0.2527` | `3.654 / 0.2567 / 0.8688` | `8.864 / 0.1866 / 0.8714` | `6.359 / 0.0778 / 0.9166` | `0.1737`（`-63.2%`） | `0.8856` |
| **`V4_B2` 144 块融合 Mixed-`VXQ` v4.0** | **`2.250`** | **`11.219 / 0.2456`** | **`3.663 / 0.2519 / 0.8701`** | **`8.865 / 0.1848 / 0.8724`** | **`6.311 / 0.0770 / 0.9178`** | **`0.1712`**（`-63.7%`） | **`0.8868`** |
| `B9` `TXQ_2.125` v3 混合（`min_ks=4`） | `2.125` | `10.994 / 0.2259` | `3.618 / 0.2367 / 0.8769` | `8.730 / 0.1741 / 0.8748` | `6.315 / 0.0734 / 0.9194` | `0.1614`（`-65.8%`） | `0.8904` |
| **`V4_C2` `TXQ_2.125` v4.0 混合**（`min_ks=4`，`+0 B`） | **`2.125`** | **`11.043 / 0.2251`** | **`3.606 / 0.2338 / 0.8777`** | **`8.817 / 0.1727 / 0.8775`** | **`6.286 / 0.0699 / 0.9211`** | **`0.1588`**（`-66.1%`） | **`0.8921`** |

**单卡 V100 实机运行时（`CUDAXceed v4.0`，`Tesla V100-SXM2-16GB`，100% 全显存，`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`，纯自回归 `T=0.0`，`lossless=yes`，3 次取最佳）**：

| 配置（`Qwen3-8B` + 除另注外均为 `VXQ_T4F` LMHead） | GGUF 体积 | `M=1` 解码（EN / KO） | `C=16` 并发服务（`agg / pure_dec`，`TTFT`） | `4K / 16K / 32K` 纯预填充 |
|---|---:|---:|---:|---:|
| **`V4_A2` `VXQ_T2.0` v4.0 + `VXQ_T4F` LMH**（均匀融合） | `2.640 GiB` | **`232.83 / 231.24 tok/s`**（较 v3 `+15.2%`） | **`1,002.01 / 1,180.77 tok/s`**（`20.2 ms`） | **`3,760.5 / 2,642.2 / 1,896.7 tok/s`** |
| **`V4_A2` `VXQ_T2.0` v4.0 + `Q8_0` LMH** | `2.957 GiB` | **`214.45 / 212.36 tok/s`** | **`857.81 / 983.56 tok/s`**（`20.1 ms`） | — |
| **`V4_B2` 144 块融合 Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.741 GiB`** | **`222.61 / 221.23 tok/s`**（较 v3 `+13.3%`） | **`977.51 / 1,149.39 tok/s`**（`20.4 ms`） | **`3,711.7 / 2,583.9 / 1,881.6 tok/s`** |
| **`V4_B2` 144 块融合 Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.058 GiB` | **`204.41 / 203.22 tok/s`**（较 v3 `+11.7%`） | **`843.67 / 967.31 tok/s`**（`20.4 ms`） | — |
| **`V4_C2` Mixed-`TXQ` `2.125`（5 档位）+ `VXQ_T4F` LMH** | `2.639 GiB` | **`155.10 / 154.71 tok/s`**（较 v3 `+6.6%`） | **`796.47 / 900.58 tok/s`**（`19.7 ms`） | **`3,628.0 / 2,581.7 / 1,862.1 tok/s`** |
| **`V4_C2` Mixed-`TXQ` `2.125`（5 档位）+ `Q8_0` LMH** | `2.956 GiB` | **`147.77 / 146.89 tok/s`** | **`703.41 / 783.17 tok/s`**（`19.8 ms`） | — |
| `B8` `VXQ_T2.0` v3 + `VXQ_T4F` LMH（v3 基准） | `2.640 GiB` | `202.18 tok/s` | `1,012.76 / 1,161.38 tok/s`（`20.7 ms`） | `3,594.2 / 2,509.2 / 1,823.4 tok/s` |
| `B10` 72 块融合 Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH（v3） | `2.740 GiB` | `196.48 tok/s` | `964.12 / 1,130.07 tok/s`（`20.0 ms`） | `3,737.7 / 2,634.9 / 1,892.1 tok/s` |
| `B9` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH（v3） | `2.639 GiB` | `145.49 tok/s` | `799.63 / 850.68 tok/s` | `3,607.5 / 2,563.2 tok/s`（`4K / 16K`） |

#### E. 多模型泛化（`Qwen3-14B` `2.250 bpw`，`4.611 GiB`）与真实下游 / `300/300` `4K–32K` NIAH

- **`Qwen3-14B` `V4_B2 HEAL-1`（`160` 解耦组，`2.250 bpw`，`4.611 GiB`，`VXQ_T4F` LMHead，`160` 步 Proximal E2E Forward-KL `+0 B`）**：
  - **零重叠 4 分割全词表 OOD（每分割 `8,176` 计分 token，相对 `BF16`）**：`wt_test` `12.8172 → 12.0372`（`KL -16.6%`）、`ood_code` `4.7203 → 4.2964`（`KL -14.1%`）、`ood_en` `9.4365 → 9.0986`（`KL -11.0%`）、`ood_ko` `9.5687 → 9.5322`（较 `BF16 9.3144` 仅 `+0.218`，`KL -9.0%`）；3 分割 OOD 均值 `KL 0.21718 → 0.19054`（`-12.3%`），`Top-1 84.70% → 85.34%`。
  - **真机运行时（`CUDAXceed`，`T=0.0`，3 次取最佳）**：`1× V100` `M=1` **`125.81 / 125.27 tok/s`**（EN/KO），`32K` 预填充 **`1,184.3`**（`XQ-KV3`）/ **`1,184.4`**（`XQ-KV2`，`FP16 1,191.7` 的 `99.4%`），`C=16 ctx=4096` `XQ-KV2` **`460.91 / 644.37 tok/s`**（`5.88 GiB` vs. `FP16 14.28 GiB`）；`2× V100 NV2 TP=2` `M=1` **`176.59 / 175.43 tok/s`**，`32K` 预填充 **`2,232.9`**（`XQ-KV3`，FP16 的 `99.5%`），`13.7K / 27.5K` 解码 `XQ-KV3` **`80.43 / 52.83`** 与 `XQ-KV2` **`85.41 / 57.35 tok/s`**（较 TP=2 FP16 达 `5.40× / 6.91×`）；消费级 `1× RTX 3060 12GB`（`5.16 GiB` Win11 WDDM 保护）在 **`XQ-KV2` 下以 100% 全显存（`4.90 / 5.16 GiB`）运行 `32K` 上下文（`1,072.2 / 851.6 / 656.9 tok/s`）**（`FP16` OOM，`INT8` 溢出 `60.5%` FFN）。
- **真实下游任务与 `4K–32K` NIAH（`T=0.0`，`/no_think`，`1× V100`，`15` 组 `Qwen3-8B`/`14B` 权重 × KV 配置 = `300 / 300 = 100.0%` NIAH）**：
  - `Qwen3-14B V4_B2 HEAL-1`（`4.611 GiB`）：`FP16` **HumanEval `121/164 (73.78%)`** · **GSM8K `172/200 (86.0%)`** · **ARC-C `209/250 (83.6%)`** · **NIAH `20/20`**；**`XQ-KV3`**（`4.34×`↓）**HumanEval `116/164 (70.73%)`** · **GSM8K `172/200 (86.0%)`** · **ARC-C `213/250 (85.2%)`** · **NIAH `20/20`**；**`XQ-KV2`**（`5.95×`↓）**NIAH `20/20`**。
  - `Qwen3-8B`（`Q8_0` 教师 `73.2% / 90.5% / 88.4%`）：`TXQ 2.125 bpw`（`2.70 GiB`）`65.9% / 87.0% / 79.2%`（`NIAH 20/20`）；`VXQ 2.25 bpw`（`2.80 GiB`）`65.2% / 80.0% / 77.6%`（`XQ-KV3` HumanEval `65.9%`；`FP16/XQ-KV4/XQ-KV3/XQ-KV2` 全部 `NIAH 20/20`）。

---

## 4. 构建与快速开始

### CMake（C++17 头文件、CUDA 编码器共享库及全部 8 项 CTest）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DXQ_ENABLE_CUDA=ON -DXQ_BUILD_TESTS=ON -DXQ_WERROR=ON \
  -DXQ_CUDA_ARCHS="70;75;80;86;89;120"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

在 CUDA 设备上运行真实 GPU 验证（含 `VXQ`/`ATXQ` 13 档位、`TXQ v1` 6 档位环+`dp4a`+`IMMA`、`XQ-Forge v2/v4` Beam-32/LA-6、`BXQ-MXFP4`/`BXQ-NVFP4`/`BXQ-FP6`、边界异常与历史 `VTQ 1.0`）：

```bash
./build/xq_enc_test
./build/vtq_enc_test 0
```

### Python CLI 与 `XQ-Forge v4.0`

```bash
# 运行完整编解码器 + TXQ v1 + XQ-Forge v3.0 / v4.0（Beam-32/LA-6、BCD、144 块融合分配器、BXQ-MXFP4、XQ-KV v2、PV-XQ v4）测试
PYTHONPATH=python python3 -m xq --self-test
PYTHONPATH=python python3 tests/test_xq_v3.py -v
PYTHONPATH=python python3 tests/test_xq_v4.py -v

# 查看 40-GPU 真实芯片图谱调度策略
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier consumer
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier workstation
PYTHONPATH=python python3 -m xq inspect --arch sm_103a
PYTHONPATH=python python3 -m xq inspect --arch sm_90a --hbm-bw-gbps 4800

# 40-GPU 真实芯片图谱自动配方与 XQ-KV v2 推荐器
PYTHONPATH=python python3 -m xq recommend --gpu "RTX 3060" --model-preset qwen3-14b --ctx 32768
PYTHONPATH=python python3 -m xq recommend --gpu "V100" --model-preset qwen3-8b --ctx 16384 --num-gpus 2
PYTHONPATH=python python3 -m xq recommend --list-gpus

# 一键式 XQ-Forge v4.0 HF safetensors -> CUDAXceed GGUF v3 量化（Dense 与单层流式 MoE）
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

### 历史 VTQ 1.1 直接 HF 转换器、`--auto-mixed-bpw` 与流式 GGUF 转换器

`tools/convert_hf_to_vtq.py`（独立纯 Python 转换器；支持 `qwen4exp`、`hy_v4_flash`、`mistral5`、`deepseek_v41`、`gemma4`）、`tools/convert_qwen4_vtq.py` 和 `python/vtq_mixed_alloc.py` 保持 100% 向后兼容，继续用于生成 `VTQ 1.0/1.1`（`VXQ v1`，GGUF `64..69`）检查点。启用 `--auto-mixed-bpw` 时，必须且仅能指定 `--target-gb` 或 `--target-bpw` 之一：

```bash
# 1. 直接将 HuggingFace safetensors 转换为 VTQ GGUF v3（多 GPU CUDA；省略 --lib 则使用纯 CPU NumPy）
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 2. 敏感度感知混合精度预算（--auto-mixed-bpw 必须配合 --target-gb 或 --target-bpw）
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

# 3. 流式将 BF16/FP16/Q8_0 GGUF 转换为版本化分片 VTQ GGUF v3（同样支持 --auto-mixed-bpw）
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# 解析当前活跃版本的唯一分片-1 路径，或在共享 `.reader.lock` 租约下启动服务
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
python3 tools/convert_qwen4_vtq.py --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto
```

---

## 5. 仓库目录结构

```text
xq/
├── include/
│   ├── xq/
│   │   ├── xq.h             # v4.0 主总控头文件与 40-GPU 芯片图谱调度
│   │   ├── xq_common.h      # 0-rotr Q2/Q4、13 档位表、0x6000/0x4C00、Warp-Chained、FWHT R_64/128/256
│   │   ├── vxq.h            # VXQ v2.1（Volta sm_70 Quadpair，ID 80..92）
│   │   ├── vxq_kernels.cuh  # 生产级 Volta sm_70 R=1 dp4a 与 R=8/16 0x6000 HMMA CUDA 内核
│   │   ├── vxq_v1.h         # 转发至独立 `include/vtq/vtq.h` 的别名头文件（ID 64..69）
│   │   ├── atxq.h           # ATXQ v2（AdaPair-S8 双模式 u8/s8，ID 96..108）
│   │   ├── atxq_kernels.cuh # 生产级 sm_80..sm_120a R=1 对齐与 R=8..256 直连 IMMA 内核
│   │   ├── txq.h            # TXQ v1（超低比特 W=16 纯 INT8 IH4，ID 112..117，0 OutHad）
│   │   ├── txq_kernels.cuh  # 生产级 sm_70..sm_120a TXQ R=1 dp4a 与 K64 直连 IMMA 内核
│   │   ├── axq.h            # AXQ v1（Ada sm_89）与 HXQ v2（Hopper sm_90a H100/H200 策略）
│   │   ├── bxq.h            # BXQ v1.3（Blackwell sm_100a/103a/120a MXFP4 id=39/NVFP4/MXFP6/MXFP8）
│   │   └── xq_kv.h          # XQ-KV v2（均值中心球面 2/3/4-bit 与 128/256 维 NVFP4 + QJL KV 缓存）
│   └── vtq/vtq.h            # 独立单头文件 VTQ 1.0/1.1（`VXQ v1`，GGUF 64..69）编解码器
├── src/
│   ├── xq_encoder_cuda.cu   # 多架构 CUDA 编码器（VXQ/ATXQ/TXQ/ForgeV2/ForgeV4/BXQ-MXFP4）与 `xq_enc_test`
│   └── vtq_encoder_sm70.cu  # 历史 VTQ 1.0 CUDA 编码器（`libvtq_enc.so`、`vtq_enc_test`）
├── python/
│   ├── xq/
│   │   ├── codecs.py        # 逐比特一致 Python/NumPy 参考编解码器（VXQ/ATXQ/TXQ/BXQ-MXFP4/XQ-KV v2）
│   │   ├── manifest.py      # 可移植 `xq_manifest.json` 架构与读写
│   │   ├── recommend.py     # 40-GPU 真实芯片图谱自动配方与 XQ-KV v2 推荐器（`xq recommend`）
│   │   ├── cli.py           # `python -m xq` CLI（`recommend`、`quantize`、`inspect`、`--self-test`）
│   │   └── forge/           # 曲率、GPTAQ、BCD、PV-XQ v4、SwiGLU 变换、144 组分配器、修复及一键 `pipeline.py`
│   ├── vtq_codec.py         # 历史 VTQ 1.0/1.1 Python 参考编解码器
│   └── vtq_mixed_alloc.py   # VTQ 1.1 敏感度感知混合精度自动分配器（`--auto-mixed-bpw`）
├── tools/
│   ├── vtq_hf_common.py     # 纯 Python safetensors / GGUF v3 / MXFP4 / FP8 转换工具
│   ├── convert_hf_to_vtq.py # 直接 HF safetensors -> VTQ GGUF v3 转换器（5 大模型家族）
│   └── convert_qwen4_vtq.py # 低内存流式 GGUF -> 版本化分片 VTQ GGUF v3 转换器
├── tests/
│   ├── xq_host_test.cpp     # C++17 主机端与跨语言逐比特验证器（含 TXQ v1、BXQ-MXFP4 与图谱）
│   ├── vtq_host_test.cpp    # 历史 VTQ 1.0/1.1 C++17 主机端验证器
│   ├── test_vtq_v11.py      # VTQ 1.1 直接 HF 转换器与 --auto-mixed-bpw 验证套件
│   ├── test_xq_v3.py        # XQ-Forge v3.0 Fisher-Viterbi、融合分配器、LDLQ 与 EAR 单元测试
│   └── test_xq_v4.py        # XQ v4.0 BXQ-MXFP4、XQ-KV v2、BCD、144 组分配器与 PV-XQ v4 单元测试
├── FORMAT{,.ko,.zh-CN,.ja}.md
├── README{,.ko,.zh-CN,.ja}.md
└── NOTICE / LICENSE
```

---

## 许可证

Apache License 2.0 — 详见 [`LICENSE`](LICENSE)。
