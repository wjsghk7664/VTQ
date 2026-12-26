# VTQ — Tensor Core 格点量化 (`sm_70` – `sm_120`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/Spec-VTQ%201.0%20%2F%201.1%20%28FORMAT.md%29-2563EB.svg" alt="VTQ 1.0 / 1.1 规范" /></a>
  <a href="#构建与快速开始"><img src="https://img.shields.io/badge/CUDA%20Archs-sm__70%20%7C%2075%20%7C%2080%20%7C%2086%20%7C%2089%20%7C%20120-76B900.svg" alt="CUDA 架构 sm_70 至 sm_120" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0 许可证" /></a>
</p>

**VTQ** 是一款专为 **NVIDIA Volta（`sm_70`：Tesla V100 与 Titan V）** 从第一性原理出发净室设计的权重量化格式，并在 **VTQ 1.1** 中扩展至主流现代 CUDA 架构（**`sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_89`、`sm_120` / `sm_120a`**），同时与 VTQ 1.0 `VTQ_T2..VTQ_T5` 规范（GGUF 类型 `64..69`）保持 100% 比特级一致（bit-exact）。

项目提供纯头文件（header-only）的 C++17/CUDA 解码库、零栈帧（`STACK:0`、`LOCAL:0`）多架构 CUDA 编码库、零 `llama.cpp` 依赖的 5 大模型家族 HuggingFace `safetensors` → VTQ GGUF v3 直接转换器，以及敏感度感知混合精度自动分配器（`--auto-mixed-bpw`）。

**快速跳转：** [构建与快速开始](#构建与快速开始) · [直接 HF 转换器](#3-直接从-huggingface-safetensors--vtq-gguf-v3-转换零-llamacpp-依赖) · [自动混合 BPW](#4-敏感度感知混合精度自动分配器---auto-mixed-bpw) · [为什么选择 VTQ?](#为什么选择-vtq) · [格式阶梯](#格式阶梯-gguf-band-6469) · [GGUF 质量等效对比](#相比标准-gguf-的质量与体积优势) · [V100 实测基准](#volta-sm_70-实测基准-vtq-51-vs-fitq-51) · [格式规范 (`FORMAT.md`)](FORMAT.md)

---

## 构建与快速开始

### 1. 纯 Python 与主机端 C++17 验证（无需 GPU）

```bash
python3 python/vtq_codec.py --self-test
python3 -m unittest discover -s tests -p "test_*.py" -v

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF -DVTQ_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. 多架构 CUDA 编码库（`sm_70;75;80;86;89;120` / `120a`）

通过 `extern "C"` 导出 `vtq128_encode_bf16`、`vtq128_encode_f16`、`vtq128_encode_f32`、`vtq128_encode_q8_0`、`vtq128_encode_mxfp4` 和 `vtq128_encode_f32_ldlq`。所有核函数在全部 6 个架构上均可零警告（`-DVTQ_WERROR=ON`）且以 `STACK:0`、`LOCAL:0` 编译：

```bash
# 通过 CMake（默认构建全部 6 个架构：70;75;80;86;89;120）
cmake -S . -B build -DVTQ_CUDA_ARCHS="70;75;80;86;89;120" -DVTQ_WERROR=ON
cmake --build build --parallel
./build/vtq_enc_test 0

# 包含 Blackwell 架构加速目标（sm_120a）
cmake -S . -B build-120a -DVTQ_CUDA_ARCHS="70;75;80;86;89;120a" -DVTQ_WERROR=ON
cmake --build build-120a --parallel

# 或通过 Make（默认 VTQ_CUDA_ARCHS="70 75 80 86 89 120"；兼容旧版单架构 CUDA_ARCH=sm_70）
make all
./vtq_enc_test 0
```

### 3. 直接从 HuggingFace `safetensors` → `VTQ` GGUF v3 转换（零 `llama.cpp` 依赖）

`tools/convert_hf_to_vtq.py` 可将单文件或分片的 HuggingFace / 原生 `safetensors`（支持 `BF16`、`FP16`、`FP32`、`FP8 E4M3FN` + 分块缩放因子以及 OCP `MXFP4` E2M1 + UE8M0）直接转换为多分片 VTQ GGUF v3，无需 `llama.cpp` 或 PyTorch。传入 `--lib ./libvtq_enc.so --gpus 0,1,...` 可启用多 GPU CUDA 加速编码；省略 `--lib` 则使用比特级一致的纯 CPU NumPy 后端：

| `--arch` | 模型家族 | 支持的核心原生结构特性 |
| :--- | :--- | :--- |
| `qwen4exp` | **Qwen4-35B-A3B** / Qwen3.8-Flash-Next | 混合 GDN（`-exp(A_log)`）+ QSA + Indexer + HyperConnections + 3D MoE + PLE |
| `hy_v4_flash` | **Hy4.1-flash** | 混合 Gated-MLA（DSA/SWA）、`kv_b_proj` → `attn_k_b`/`attn_v_b` 拆分、iHC、LatentMoE、Engram |
| `mistral5` | **Mistral-5**（`Nano-95B` 与 `Flash-422B`） | `params.json`/`config.json`、`tekken.json`、GDP + DSA + WideRes、均匀及死神经元剪枝非均匀 `ffn_exp_ff`（128 对齐）+ MXFP4 |
| `deepseek_v41` | **DeepSeek-V4.1**（`ds41`） | CSA2 + mHC + FP8 32×32 稠密投影 + MXFP4/BF16 路由 MoE（`w1/w3/w2`）+ Engram |
| `gemma4` | **Gemma-4**（`26B-A4B` MoE 与 Dense） | SWA + Global `K==V`（省略 `v_proj`）、比例 RoPE、直接 RMSNorm、路由/专家缩放因子、`layer_scalar` |

```bash
# 自动检测架构并直接从 HF safetensors 转换（GPU 加速）
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 纯 CPU 比特级一致转换（省略 --lib）
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-4.1bpw \
  --arch auto --tier 4.1bpw
```

### 4. 敏感度感知混合精度自动分配器（`--auto-mixed-bpw`）

根据 `--target-bpw` 或 `--target-gb` 预算自动合成逐层/逐张量混合 VTQ 配方（`VTQ_T2..VTQ_T5`，例如 `422B VTQ-mixed-160g`；可选的逐专家 `expert_scores`/`expert_popularity` 配置会聚合映射到对应 3D MoE 张量），同时严格保护归一化层、偏置、路由器、词嵌入、`lm_head`、超连接/宽残差控制权重以及非 128 对齐张量，并保证同层配对的 `ffn_gate_exps`/`ffn_up_exps` 档位一致：

```bash
# 直接从 HF safetensors 自动合成 160 GB 混合精度 VTQ 检查点
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/Mistral5-Flash-422B \
  --out-dir /path/to/Mistral5-Flash-422B-VTQ-160G \
  --auto-mixed-bpw --target-gb 160.0 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 或结合可选的激活/Hessian 敏感度 JSON 配置文件按精确目标 BPW 分配
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-mixed-3.4bpw \
  --auto-mixed-bpw --target-bpw 3.4 \
  --sensitivity-json /path/to/sensitivity.json \
  --lib ./build/libvtq_enc.so --gpus 0,1
```

### 5. 将已有 `BF16` / `FP16` / `Q8_0` GGUF 母本转换为版本化多分片 `VTQ`

传入第 1 个分片（`*-00001-of-0000N.gguf`）即可自动发现其余同组分片，并在受限主机内存占用下流式完成转换（同时兼容传统手动 `--tier` 标志与 `--auto-mixed-bpw --target-bpw/--target-gb`）：

```bash
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# 在共享 `.reader.lock` 租约保护下启动推理服务（防止 `--keep-versions` 清理正在使用的版本）
python3 tools/convert_qwen4_vtq.py \
  --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto

# 或解析当前生效版本唯一的首分片路径（Python 中可使用 `with hold_serving_version(out_dir):`）
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
```

> [!NOTE]
> **迁移旧版扁平目录检查点**
>
> `.gguf` 分片直接存放在 `--out-dir` 根目录（不含 `.vtq_versions/`）的旧版目录无法就地覆盖。
>
> 请发布到全新的版本化 `--out-dir`，并切换为 `--exec-serving` 或 `--resolve-serving-path`。

---

## 为什么选择 VTQ?

Ampere 时代的格点/网格（lattice/trellis）格式均以 `sm_80+` 硬件（`INT8 IMMA`、`cp.async`、`redux.sync`）为前提，并输出非整数中心化的 `uint8` 编码。

在 Volta 架构上，这会迫使引入额外的 FP16 暂存（staging）或 `xsum` 残差平面；而 **VTQ 1.0/1.1** 则直接面向 Volta 原生硬件特性设计，并可在 `sm_70` 至 `sm_120` 全系列架构上无缝编码：

- **`125 TFLOPS` FP16 `mma.sync.aligned.m8n8k4` HMMA Tensor Core**（直接映射 Quadpair 片段布局）。
- **并发 `INT32` + `FP16x2` + `HMMA` 发射管线**（`PRMT` `__byte_perm` + `__hsub2`）。
- **`0 B` SMEM 暂存与 `0` 次 `__syncwarp`**，精准契合 Volta 的 `6 MiB` L2 与 `96 KiB` SMEM（无 `cp.async`）。
- **8 路 x86 AVX2（`__m256`）** 广播 FMA 对称性，支持 CPU+GPU 混合三层执行。

### 五项核心架构创新

1. **双层全拓扑布局（`128 元素 GGUF 块` $\leftrightarrow$ `[8×128]` Quadpair 超级瓦片）**
   - **磁盘层（`Layer 1`）**：行独立的 128 元素块（`34..82 B`）在卸载（offload）、`PP` 以及 `TP+EP` 切分场景下保持 100% 字节级可切分，无需重新编码。
   - **内存层（`Layer 2`）**：加载时 $O(1)$ 的 `memcpy` 重排（`pack_vtq_matrix_qp`）以 `0 B` 额外开销将 8 行映射到 `mma.m8n8k4` 通道（`16 B` FP16 缩放因子 + `64 B` 对齐载荷）。
2. **半 Warp `R_64` 标准正交 Walsh-Hadamard 基**
   - 将 128 个元素拆分为两个 64 元素带符号 WHT 块（`1/8 = 2^-3` 精确缩放），仅需 **4 步 `__shfl_xor_sync`**（`mask = 1, 2, 4, 8`）即可在单个 warp 内完成旋转。
3. **`0-IMUL` 4 状态耦合压扩 $E_8$（`CCE8`）码本**
   - 结合 8 维 Gosset 格（$E_8 = D_8 \cup (D_8 + \frac{1}{2})$）、高斯 Lloyd-Max 分位数以及通道内 4 状态壳层耦合。
   - 无需任何跨通道 shuffle，也无需任何 32 位 `IMUL` 指令。
4. **`0x6000` 半 ULP 直达 HMMA 重构（`0 B` `xsum`）**
   - 利用 binary16 在 `[512, 1024)`（`0x6000`）区间内 `1 ULP = 0.5` 的特性，将半整数 $v \in [-63.0, +63.5]$ 编码为 $m = 2(v + 64) \in [2..254]$。
   - 通过 `__byte_perm` + `__hsub2(..., 0x60806080u)` 直接在寄存器中生成精确零中心化的 `half2` 片段。
5. **零栈帧闭式 Conway-Sloane $O(8)$ Viterbi + Cholesky LDLQ 编码器**
   - 多架构 CUDA 求解器（`src/vtq_encoder_sm70.cu`，在 `sm_70..sm_120`/`120a` 全系列保持 `STACK:0`/`LOCAL:0`），具备 6 点多尺度搜索与两遍单调 FP16 缩放因子重拟合。
   - 支持直接 `BF16`、`FP16`、`FP32`、`Q8_0`、OCP `MXFP4` 以及可选的因果 `LDLQ` Hessian 误差反馈（`vtq128_encode_f32_ldlq`）。

---

## 格式阶梯 (`GGUF Band 64..69`)

| GGUF ID | 格式 | 磁盘块（`128` 元素） | 超级瓦片（`8×128`） | 有效 BPW | 高斯 SQNR | 通道载荷（`32` 权重 = `4 × E8`） |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.2 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.8 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~16.2 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.9 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~22.3 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~28.4 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## 相比标准 GGUF 的质量与体积优势

**VTQ 在更小体积下实现高出 `1 到 1.5` 个 GGUF 质量档位的精度**：

- **极低缩放开销（`0.125 bpw`）**：每字节中有 `94–98%` 用于存放权重（而 `Q*_0`/`Q*_K` 的元数据开销为 `0.44–1.56 bpw`）。
- **`R_64` 离群值均衡**：将重尾 LLM 离群值（`kurtosis > 90`）摊平为近似高斯分布坐标。
- **`CCE8` 格点 + 可选 `LDLQ`**：结合 Hessian 校准后，可额外带来 **`+2.0 到 +3.4 dB`** 的层输出 `WX SQNR` 提升。

| VTQ 档位 | BPW | 纯编码 `WX SQNR` | `+LDLQ` `WX SQNR` | 等效 GGUF 档位 | 体积节省与说明 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`VTQ_T5`** | **`5.125`** | **`28.47 dB`** | **`31.81 dB`** | 纯编码 `> Q5_K_M` / 加 LDLQ **`> Q6_K`** | 较 `Q6_K` **`-21.9%`**，较 `Q8_0` **`-39.7%`**；打满 `DFlash2`（$\mathbb{E}[\tau]=9.00\text{–}9.22$） |
| **`VTQ_T4`** | **`4.125`** | **`22.41 dB`** | **`25.65 dB`** | 纯编码 `> Q5_0` / 加 LDLQ **`Q5_K_M`** | 较 `Q4_K_M` **`-8.3%`**（已超越 `Q5_0`），较 `Q5_K_M` **`-25.0%`** |
| **`VTQ_T3P5`** | **`3.625`** | **`19.25 dB`** | **`22.51 dB`** | 接近 `Q4_K_M` / 加 LDLQ **`> Q5_0`** | 纯编码较 `Q4_0` 高 `+3.7 dB`；加 LDLQ 较 `Q5_0` 小 **`-34.1%`** |
| **`VTQ_T3`** | **`3.125`** | **`16.56 dB`** | **`19.87 dB`** | `> Q3_K_M & Q4_0` / 加 LDLQ **`Q4_K_M`** | 较 `Q3_K_M` **`-9.1%`**；加 LDLQ 较 `Q4_K_M` 小 **`-30.6%`** |
| **`VTQ_T2P5`** | **`2.625`** | **`13.15 dB`** | **`16.55 dB`** | 以 `Q2_K` 体积达到 `Q3_K_M`–`Q4_0` | 与 `Q2_K` 同为 `2.625 bpw`，SQNR 高出 **`+5.8 到 +9.2 dB`** |
| **`VTQ_T2`** | **`2.125`** | **`10.53 dB`** | **`14.13 dB`** | 高于 `Q2_K` *（加 LDLQ 接近 `Q3_K_M`）* | 较 `Q2_K` 缩小 **`-19.0%`** |

> **重尾 LLM MoE 权重（`kurtosis = 92.8`）参考 `WX SQNR`**：
>
> - `Q2_K`: `7.39 dB` (`2.625`) · `Q3_K_M`: `15.25` (`3.438`) · `Q4_0`: `15.56` (`4.50`) · `Q4_K_M`: `20.08` (`4.50`)
>
> - `Q5_0`: `21.97` (`5.50`) · `Q5_K_M`: `25.99` (`5.50`) · `Q6_K`: `30.53` (`6.563`) · `Q8_0`: `40.19 dB` (`8.50 bpw`)

---

## Volta `sm_70` 实测基准: `VTQ-5.1` vs `FITQ-5.1`

在 **`2× Tesla V100-SXM2-16GB`** 上以 `TP-2`（`100%` 显存驻留）运行 **`Qwen4-35B-A3B-KO`（`5.1bpw`）** 的同条件对比测试：

- **硬件与测试条件**：`GPU A: 1053 MHz`、`GPU B: 1080 MHz`、`350 W` 功耗上限、`30–53°C`、`ECC DBE = 0`；**`DFlash2-B16`**（`rows=16`，3 次取最优，`256` tokens，`ctx=4096`）。
- **核心结论**：直接 `[8×128]` Quadpair → `m8n8k4` 达到 **`663.5 tok/s` 无损吞吐**（较 `FITQ` 快 `+10% ~ +31.7%`），同时 GPU 功耗降低 **`20–25 W`**。
- **纯解码（`R=1`）**：`160.36` vs `164.69 tok/s`（NVLink）；`139.68` vs `143.59 tok/s`（PCIe）。
- **纯预填充（`4K / 16K / 32K`）**：
  - **NVLink**：**`6,176.7 / 5,824.4 / 5,762.0 tok/s`**（约为 `FITQ` `6,375.4 / 5,997.8 / 5,925.0` 的 `~97%`）。
  - **PCIe**：**`3,473.7 / 3,355.1 / 3,334.8 tok/s`**（对比 `FITQ` `4,295.7 / 4,117.2 / 4,081.2`）。

### 1. `DFlash2-B16` 严格无损（`--no-relax`，`invariance_mismatches = 0`，`C=1`）

| 工作负载（`T=0.0` / `T=0.7`） | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL 增益 | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe 增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN 结构化（`T=0.0`）** | `595.86` ($\tau=8.79$) | **`663.50`** ($\tau=9.00$) | **`+11.4%`** | `522.11` ($\tau=8.90$) | **`559.47`** ($\tau=8.90$) | **`+7.2%`** |
| **KO 结构化（`T=0.0`）** | `601.74` ($\tau=9.11$) | **`662.93`** ($\tau=9.11$) | **`+10.2%`** | `517.68` ($\tau=9.11$) | **`574.30`** ($\tau=9.00$) | **`+10.9%`** |
| **EN 代码（`T=0.0`）** | `571.87` ($\tau=9.11$) | **`625.79`** ($\tau=9.22$) | **`+9.4%`** | `497.02` ($\tau=8.90$) | **`542.57`** ($\tau=7.89$) | **`+9.2%`** |
| **KO 代码（`T=0.0`）** | `615.99` ($\tau=8.60$) | **`646.49`** ($\tau=7.65$) | **`+5.0%`** | `460.54` ($\tau=6.95$) | **`559.60`** ($\tau=8.32$) | **`+21.5%`** |
| **EN 自由 JSON（`T=0.0`）** | `363.19` ($\tau=4.18$) | **`445.62`** ($\tau=4.84$) | **`+22.7%`** | `341.66` ($\tau=4.40$) | **`374.05`** ($\tau=4.64$) | **`+9.5%`** |
| **KO 自由 JSON（`T=0.0`）** | `445.92` ($\tau=5.93$) | **`492.62`** ($\tau=5.50$) | **`+10.5%`** | `389.04` ($\tau=5.84$) | `369.22` ($\tau=4.72$) | `-5.1%` |
| **EN 约束 JSON（`T=0.0`）** | `301.00` ($\tau=4.25$) | **`312.42`** ($\tau=4.45$) | **`+3.8%`** | `260.06` ($\tau=4.18$) | **`293.58`** ($\tau=4.64$) | **`+12.9%`** |
| **KO 约束 JSON（`T=0.0`）** | `310.67` ($\tau=4.64$) | **`328.57`** ($\tau=4.66$) | **`+5.8%`** | `288.18` ($\tau=4.81$) | **`326.61`** ($\tau=5.88$) | **`+13.3%`** |
| **EN 结构化（`T=0.7`）** | `547.47` ($\tau=8.50$) | **`599.63`** ($\tau=8.69$) | **`+9.5%`** | `471.78` ($\tau=8.90$) | **`506.80`** ($\tau=8.79$) | **`+7.4%`** |
| **KO 结构化（`T=0.7`）** | `556.95` ($\tau=9.11$) | **`614.76`** ($\tau=9.11$) | **`+10.4%`** | `472.14` ($\tau=8.90$) | **`498.37`** ($\tau=8.90$) | **`+5.6%`** |
| **KO 代码（`T=0.7`）** | `526.17` ($\tau=8.23$) | **`586.11`** ($\tau=8.60$) | **`+11.4%`** | `398.53` ($\tau=6.89$) | **`506.24`** ($\tau=8.90$) | **`+27.0%`** |
| **KO 自由 JSON（`T=0.7`）** | `410.45` ($\tau=5.93$) | **`491.21`** ($\tau=6.59$) | **`+19.7%`** | `346.14` ($\tau=5.93$) | **`410.47`** ($\tau=6.32$) | **`+18.6%`** |
| **峰值单卡功耗** | `327.0 / 348.9 W` | **`304.2 / 324.4 W`** | **`-24.5 W`** | `286.7 / 314.9 W` | **`262.1 / 296.0 W`** | **`-24.6 W`** |

### 2. `DFlash2-B16` 全速加速（`--relax 0.30`，`pf_hi`，`T=0.0`，`C=1`）

| 工作负载 | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL 增益 | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe 增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN 结构化** | `592.45 tok/s` | **`653.04 tok/s`** | **`+10.2%`** | `524.41 tok/s` | **`559.65 tok/s`** | **`+6.7%`** |
| **EN 代码** | `584.74 tok/s` | **`643.34 tok/s`** | **`+10.0%`** | `494.70 tok/s` | **`568.32 tok/s`** | **`+14.9%`** |
| **EN JSON** | `396.02 tok/s` | **`451.74 tok/s`** | **`+14.1%`** | `341.85 tok/s` | **`384.44 tok/s`** | **`+12.5%`** |
| **EN 文本** | `352.22 tok/s` | **`355.45 tok/s`** | **`+0.9%`** | `295.55 tok/s` | **`315.97 tok/s`** | **`+6.9%`** |
| **KO 结构化** | `598.54 tok/s` | **`656.77 tok/s`** | **`+9.7%`** | `510.12 tok/s` | **`558.28 tok/s`** | **`+9.4%`** |
| **KO 代码** | `611.86 tok/s` | **`660.45 tok/s`** | **`+7.9%`** | `510.04 tok/s` | **`557.95 tok/s`** | **`+9.4%`** |
| **KO JSON** | `431.35 tok/s` | **`568.08 tok/s`** | **`+31.7%`** | `373.84 tok/s` | **`452.85 tok/s`** | **`+21.1%`** |
| **KO 文本** | `282.24 tok/s` | `280.02 tok/s` | `-0.8%` | `245.63 tok/s` | **`277.44 tok/s`** | **`+13.0%`** |
| **峰值单卡功耗** | `322.6 / 341.7 W` | **`299.0 / 318.7 W`** | **`-23.0 W`** | `280.3 / 307.3 W` | **`260.4 / 297.7 W`** | **`-19.9 W`** |

---

## 仓库目录结构

```text
vtq/
├── include/vtq/vtq.h          # 纯头文件 C++17 主机端与 CUDA VTQ 1.0/1.1 编解码器 + Quadpair 重排器
├── src/vtq_encoder_sm70.cu    # 零栈帧多架构 CUDA 编码器 (sm_70..120/120a: BF16/FP16/FP32/Q8_0/MXFP4 + LDLQ)
├── python/vtq_codec.py        # 净室 NumPy 参考编解码器 (Layer-1/Layer-2 + LDLQ)
├── python/vtq_mixed_alloc.py  # 敏感度感知混合精度率失真比特预算分配器 (--auto-mixed-bpw)
├── tools/vtq_hf_common.py     # 零 llama.cpp 纯 Python safetensors/GGUF v3/分词器/Q8_0/MXFP4/FP8 引擎
├── tools/convert_hf_to_vtq.py # 直接 HF safetensors -> VTQ GGUF v3 转换器 (qwen4exp/hy_v4_flash/mistral5/deepseek_v41/gemma4)
├── tools/convert_qwen4_vtq.py # 低内存流式 GGUF -> 版本化分片 VTQ GGUF v3 转换器
├── tests/vtq_host_test.cpp    # C++17 主机端验证 + Python<->C++ 规范比特级一致测试
├── tests/test_vtq_v11.py      # 全 6 档 VTQ、5 大 HF 模型家族直接转换与 --auto-mixed-bpw 端到端测试
├── FORMAT.md / FORMAT.ko.md   # 二进制格式规范文档 (英文 / 韩文)
├── CMakeLists.txt / Makefile  # 多架构 CMake 与 Make 构建定义 (VTQ_CUDA_ARCHS + VTQ_WERROR + 仅主机端模式)
├── NOTICE                     # 净室来源声明与算法参考致谢
└── LICENSE                    # Apache-2.0 许可证
```

---

## 净室设计来源与许可证

**VTQ 1.0 / 1.1** 是一项原创规范及净室实现，完全基于公有领域数学理论与公开的 NVIDIA PTX ISA 语义构建。

其设计基于 Sylvester Walsh-Hadamard 变换、8 维 Gosset $E_8$ 格（Conway-Sloane 1982 解码算法）、Lloyd-Max 量化、Cholesky LDL 误差反馈以及拉格朗日率失真比特分配（敏感度引导混合精度分配工作流在概念上受 `Morrowmake/fitq`（Apache-2.0）启发，详见 [`NOTICE`](NOTICE)）。

本项目基于 **[Apache License, Version 2.0](LICENSE)** 许可证发布。
