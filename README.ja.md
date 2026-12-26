# VTQ — Tensor-Core 格子量子化 (`sm_70` – `sm_120`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/Spec-VTQ%201.0%20%2F%201.1%20%28FORMAT.md%29-2563EB.svg" alt="Spec VTQ 1.0 / 1.1" /></a>
  <a href="#ビルドとクイックスタート"><img src="https://img.shields.io/badge/CUDA%20Archs-sm__70%20%7C%2075%20%7C%2080%20%7C%2086%20%7C%2089%20%7C%20120-76B900.svg" alt="CUDA Archs sm_70 to sm_120" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

**VTQ** は、**NVIDIA Volta (`sm_70`: Tesla V100 および Titan V)** 向けに第一原理からクリーンルーム設計された重み量子化フォーマットであり、**VTQ 1.1** では最新の CUDA アーキテクチャ群（**`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120` / `sm_120a`**）へ拡張しつつ、VTQ 1.0 `VTQ_T2..VTQ_T5` 仕様（GGUF タイプ `64..69`）との 100% ビット完全一致（bit-exact）を維持します。

ヘッダオンリーの C++17/CUDA デコーダライブラリ、ゼロスタック（`STACK:0`, `LOCAL:0`）なマルチアーキテクチャ CUDA エンコーダライブラリ、`llama.cpp` 非依存で 5 つのモデルファミリーに対応する HuggingFace `safetensors` → VTQ GGUF v3 直接コンバータ、および感度認識型の混合精度自動割り当て器（`--auto-mixed-bpw`）を同梱しています。

**目次:** [ビルドとクイックスタート](#ビルドとクイックスタート) · [直接 HF コンバータ](#3-huggingface-safetensors--vtq-gguf-v3-直接変換-llamacpp-非依存) · [自動混合 BPW](#4-感度認識型混合精度自動割り当て器---auto-mixed-bpw) · [なぜ VTQ なのか？](#なぜ-vtq-なのか) · [フォーマット階層](#フォーマット階層-gguf-band-6469) · [GGUF 相当品質](#標準-gguf-に対する品質とサイズの優位性) · [V100 ベンチマーク](#volta-sm_70-実測ベンチマーク-vtq-51-vs-fitq-51) · [仕様 (`FORMAT.md`)](FORMAT.md)

---

## ビルドとクイックスタート

### 1. Pure Python およびホスト C++17 検証 (GPU 不要)

```bash
python3 python/vtq_codec.py --self-test
python3 -m unittest discover -s tests -p "test_*.py" -v

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF -DVTQ_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. マルチアーキテクチャ CUDA エンコーダライブラリ (`sm_70;75;80;86;89;120` / `120a`)

`extern "C"` 経由で `vtq128_encode_bf16`、`vtq128_encode_f16`、`vtq128_encode_f32`、`vtq128_encode_q8_0`、`vtq128_encode_mxfp4`、および `vtq128_encode_f32_ldlq` をエクスポートします。全 6 アーキテクチャにおいて警告ゼロ（`-DVTQ_WERROR=ON`）かつ全カーネル `STACK:0`・`LOCAL:0` でコンパイルされます。

```bash
# CMake を使用する場合 (デフォルトで全 6 アーキテクチャをビルド: 70;75;80;86;89;120)
cmake -S . -B build -DVTQ_CUDA_ARCHS="70;75;80;86;89;120" -DVTQ_WERROR=ON
cmake --build build --parallel
./build/vtq_enc_test 0

# Blackwell アーキテクチャ特化ターゲットを含む場合 (sm_120a)
cmake -S . -B build-120a -DVTQ_CUDA_ARCHS="70;75;80;86;89;120a" -DVTQ_WERROR=ON
cmake --build build-120a --parallel

# または Make を使用する場合 (デフォルト VTQ_CUDA_ARCHS="70 75 80 86 89 120"、従来の単一指定 CUDA_ARCH=sm_70 も互換維持)
make all
./vtq_enc_test 0
```

### 3. HuggingFace `safetensors` → `VTQ` GGUF v3 直接変換 (`llama.cpp` 非依存)

`tools/convert_hf_to_vtq.py` は、単一またはシャード化された HuggingFace / ネイティブ `safetensors`（`BF16`、`FP16`、`FP32`、`FP8 E4M3FN` + ブロックスケール、OCP `MXFP4` E2M1 + UE8M0）を `llama.cpp` や PyTorch なしでシャード化 VTQ GGUF v3 へ直接変換します。`--lib ./libvtq_enc.so --gpus 0,1,...` を渡すとマルチ GPU CUDA エンコードを実行し、`--lib` を省略するとビット一致の CPU 専用 NumPy バックエンドを使用します。

| `--arch` | モデルファミリー | 対応する主なネイティブ構造 |
| :--- | :--- | :--- |
| `qwen4exp` | **Qwen4-35B-A3B** / Qwen3.8-Flash-Next | ハイブリッド GDN (`-exp(A_log)`) + QSA + Indexer + HyperConnections + 3D MoE + PLE |
| `hy_v4_flash` | **Hy4.1-flash** | ハイブリッド Gated-MLA (DSA/SWA)、`kv_b_proj` → `attn_k_b`/`attn_v_b` 分割、iHC、LatentMoE、Engram |
| `mistral5` | **Mistral-5** (`Nano-95B` & `Flash-422B`) | `params.json`/`config.json`、`tekken.json`、GDP + DSA + WideRes、均一およびデッドニューロン枝刈り不均一 `ffn_exp_ff` (128 整列) + MXFP4 |
| `deepseek_v41` | **DeepSeek-V4.1** (`ds41`) | CSA2 + mHC + FP8 32×32 密射影 + MXFP4/BF16 ルーテッド MoE (`w1/w3/w2`) + Engram |
| `gemma4` | **Gemma-4** (`26B-A4B` MoE & Dense) | SWA + Global `K==V` (`v_proj` 省略)、比例 RoPE、直接 RMSNorm、ルータ/エキスパートスケール、`layer_scalar` |

```bash
# アーキテクチャを自動検出し HF safetensors から直接変換 (GPU 高速化)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# CPU 専用ビット完全一致変換 (--lib を省略)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-4.1bpw \
  --arch auto --tier 4.1bpw
```

### 4. 感度認識型混合精度自動割り当て器 (`--auto-mixed-bpw`)

`--target-bpw` または `--target-gb` 予算から、レイヤー別・テンソル別の混合 VTQ レシピ（`VTQ_T2..VTQ_T5`、例: `422B VTQ-mixed-160g`；オプションのエキスパート別 `expert_scores`/`expert_popularity` プロファイルは各 3D MoE テンソルへ集約反映）を自動合成します。正規化層・バイアス・ルータ・埋め込み・`lm_head`・ハイパーコネクション/ワイド残差制御重み・128 非整列テンソルを厳格に保護しつつ、同一レイヤーの `ffn_gate_exps`/`ffn_up_exps` ペアのティア一致を保証します。

```bash
# HF safetensors から 160 GB 目標の混合精度 VTQ チェックポイントを自動合成
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/Mistral5-Flash-422B \
  --out-dir /path/to/Mistral5-Flash-422B-VTQ-160G \
  --auto-mixed-bpw --target-gb 160.0 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# オプションの活性化 / ヘシアン感度 JSON プロファイルを併用して目標 BPW で割り当て
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-mixed-3.4bpw \
  --auto-mixed-bpw --target-bpw 3.4 \
  --sensitivity-json /path/to/sensitivity.json \
  --lib ./build/libvtq_enc.so --gpus 0,1
```

### 5. 既存の `BF16` / `FP16` / `Q8_0` GGUF マスターからバージョン管理シャード化 `VTQ` への変換

シャード 1 (`*-00001-of-0000N.gguf`) を指定すると、残りのシャードを自動検出し、ホスト RAM 使用量を抑えながらストリーミング変換します（従来の手動 `--tier` フラグおよび `--auto-mixed-bpw --target-bpw/--target-gb` の両方に対応）。

```bash
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# 共有 `.reader.lock` リース下でサービングエンジンを起動 (`--keep-versions` による実行中バージョンの削除を防止)
python3 tools/convert_qwen4_vtq.py \
  --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto

# または有効なバージョン固有のシャード 1 パスを解決 (Python では `with hold_serving_version(out_dir):` を使用)
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
```

> [!NOTE]
> **レガシーなフラットチェックポイントからの移行**
>
> `.vtq_versions/` を持たず、`--out-dir` 直下に `.gguf` シャードが配置されたレガシーディレクトリは、そのままインプレースで上書きできません。
>
> 新規のバージョン管理対応 `--out-dir` に出力し、`--exec-serving` または `--resolve-serving-path` へ切り替えてください。

---

## なぜ VTQ なのか？

Ampere 世代以降の格子・トレリス量子化フォーマットは `sm_80+` ハードウェア (`INT8 IMMA`、`cp.async`、`redux.sync`) を前提としており、非整数中心の `uint8` コードを出力します。

Volta 上ではこれが余分な FP16 ステージングや `xsum` 残差プレーンを強いるのに対し、**VTQ 1.0/1.1** は Volta ネイティブのハードウェア機構を直接ターゲットにしつつ、`sm_70` から `sm_120` まで一貫してエンコード可能です。

- **`125 TFLOPS` FP16 `mma.sync.aligned.m8n8k4` HMMA Tensor Core** (Quadpair フラグメントレイアウトへの直接マッピング)。
- **`INT32` + `FP16x2` + `HMMA` 同時発行パイプライン** (`PRMT` `__byte_perm` + `__hsub2`)。
- **`0 B` SMEM ステージングおよび `0` 回の `__syncwarp`**: Volta の `6 MiB` L2 と `96 KiB` SMEM に最適化 (`cp.async` 非依存)。
- **8 ワイド x86 AVX2 (`__m256`)** ブロードキャスト FMA の対称性により、ハイブリッド CPU+GPU 3 階層実行に対応。

### 5 つのコアアーキテクチャ革新

1. **全トポロジ対応 2 層レイアウト (`128 要素 GGUF ブロック` $\leftrightarrow$ `[8×128]` Quadpair スーパータイル)**
   - **ディスク (`Layer 1`)**: 行独立な 128 要素ブロック (`34..82 B`) により、オフロード、`PP`、`TP+EP` のいずれでも再エンコードなしで 100% バイト単位のスライスが可能です。
   - **メモリ (`Layer 2`)**: ロード時の $O(1)$ `memcpy` スウィズル (`pack_vtq_matrix_qp`) により、`0 B` オーバーヘッド (`16 B` FP16 スケール + `64 B` アラインペイロード) で 8 行を `mma.m8n8k4` レーンへマップします。
2. **ハーフワープ `R_64` 正規直交 Walsh-Hadamard 基底**
   - 128 要素を 2 つの 64 要素符号付き WHT ブロック (`1/8 = 2^-3` の厳密スケーリング) に分割し、1 ワープ内で **4 ステップの `__shfl_xor_sync`** (`mask = 1, 2, 4, 8`) により回転を完了します。
3. **`0-IMUL` 4 状態結合 Companded-$E_8$ (`CCE8`) コードブック**
   - 8 次元 Gosset 格子 ($E_8 = D_8 \cup (D_8 + \frac{1}{2})$)、ガウス Lloyd-Max 分位点、およびレーン内 4 状態シェル結合を組み合わせています。
   - レーン間シャッフルも 32 ビット `IMUL` 命令も一切不要です。
4. **`0x6000` ハーフ ULP 直接 HMMA 再構成 (`0 B` `xsum`)**
   - binary16 の `[512, 1024)` (`0x6000`) 領域における `1 ULP = 0.5` の特性を利用し、半整数 $v \in [-63.0, +63.5]$ を $m = 2(v + 64) \in [2..254]$ として符号化します。
   - `__byte_perm` + `__hsub2(..., 0x60806080u)` により、ゼロ中心の厳密な `half2` フラグメントをレジスタ上で直接生成します。
5. **ゼロスタック閉形式 Conway-Sloane $O(8)$ Viterbi + Cholesky LDLQ エンコーダ**
   - 6 点マルチスケール探索と 2 パスの単調 FP16 スケールリフィットを備えたマルチアーキテクチャ CUDA ソルバ (`src/vtq_encoder_sm70.cu`、`sm_70..sm_120`/`120a` 全域で `STACK:0`/`LOCAL:0`) です。
   - 直接 `BF16`、`FP16`、`FP32`、`Q8_0`、OCP `MXFP4` およびオプションの因果的 `LDLQ` ヘシアンフィードバック (`vtq128_encode_f32_ldlq`) をサポートします。

---

## フォーマット階層 (`GGUF Band 64..69`)

| GGUF ID | フォーマット | ディスクブロック (`128` 要素) | スーパータイル (`8×128`) | 実効 BPW | ガウス SQNR | レーンペイロード (`32` 重み = `4 × E8`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.2 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.8 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~16.2 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.9 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~22.3 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~28.4 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## 標準 GGUF に対する品質とサイズの優位性

**VTQ は、より小さなフットプリントで GGUF 基準より `1〜1.5` ランク上の量子化品質を実現します。**

- **最小限のスケールオーバーヘッド (`0.125 bpw`)**: 全バイトの `94–98%` を重み本体に割り当てます (`Q*_0`/`Q*_K` のオーバーヘッドは `0.44–1.56 bpw`)。
- **`R_64` 外れ値平滑化**: 裾の重い LLM の外れ値 (`kurtosis > 90`) をほぼガウス分布の座標系へ分散します。
- **`CCE8` 格子 + オプション `LDLQ`**: ヘシアンキャリブレーションにより、層出力 `WX SQNR` を **`+2.0〜+3.4 dB`** 上積みします。

| VTQ ティア | BPW | 標準 `WX SQNR` | `+LDLQ` `WX SQNR` | 相当する GGUF グレード | サイズ削減効果と補足 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`VTQ_T5`** | **`5.125`** | **`28.47 dB`** | **`31.81 dB`** | 標準で `> Q5_K_M` / LDLQ 併用で **`> Q6_K`** | `Q6_K` 比 **`-21.9%`**、`Q8_0` 比 **`-39.7%`**。`DFlash2` を飽和 ($\mathbb{E}[\tau]=9.00\text{–}9.22$) |
| **`VTQ_T4`** | **`4.125`** | **`22.41 dB`** | **`25.65 dB`** | 標準で `> Q5_0` / LDLQ 併用で **`Q5_K_M`** | `Q4_K_M` 比 **`-8.3%`** (標準時点で `Q5_0` 超え)、`Q5_K_M` 比 **`-25.0%`** |
| **`VTQ_T3P5`** | **`3.625`** | **`19.25 dB`** | **`22.51 dB`** | `Q4_K_M` 近傍 / LDLQ 併用で **`> Q5_0`** | 標準で `Q4_0` より `+3.7 dB` 高品質。LDLQ 併用で `Q5_0` 比 **`-34.1%`** 省サイズ |
| **`VTQ_T3`** | **`3.125`** | **`16.56 dB`** | **`19.87 dB`** | 標準で `> Q3_K_M & Q4_0` / LDLQ 併用で **`Q4_K_M`** | `Q3_K_M` 比 **`-9.1%`**。LDLQ 併用で `Q4_K_M` 比 **`-30.6%`** 省サイズ |
| **`VTQ_T2P5`** | **`2.625`** | **`13.15 dB`** | **`16.55 dB`** | `Q2_K` サイズで `Q3_K_M`–`Q4_0` 級 | `Q2_K` と同じ `2.625 bpw` で SQNR が **`+5.8〜+9.2 dB`** 向上 |
| **`VTQ_T2`** | **`2.125`** | **`10.53 dB`** | **`14.13 dB`** | `Q2_K` 超え *(LDLQ 併用で `Q3_K_M` 近傍)* | `Q2_K` 比 **`-19.0%`** 省サイズ |

> **リファレンス `WX SQNR`** (裾の重い LLM MoE 重み、`kurtosis = 92.8`):
>
> - `Q2_K`: `7.39 dB` (`2.625`) · `Q3_K_M`: `15.25` (`3.438`) · `Q4_0`: `15.56` (`4.50`) · `Q4_K_M`: `20.08` (`4.50`)
>
> - `Q5_0`: `21.97` (`5.50`) · `Q5_K_M`: `25.99` (`5.50`) · `Q6_K`: `30.53` (`6.563`) · `Q8_0`: `40.19 dB` (`8.50 bpw`)

---

## Volta `sm_70` 実測ベンチマーク: `VTQ-5.1` vs `FITQ-5.1`

**`2× Tesla V100-SXM2-16GB`** 上で **`Qwen4-35B-A3B-KO` (`5.1bpw`)** を `TP-2` (`100%` VRAM 常駐) で実行した同一条件比較ベンチマークです。

- **ハードウェアおよび計測条件**: `GPU A: 1053 MHz`、`GPU B: 1080 MHz`、`350 W` 電力上限、`30–53°C`、`ECC DBE = 0`、**`DFlash2-B16`** (`rows=16`、Best-of-3、`256` トークン、`ctx=4096`)。
- **主な結果**: `[8×128]` Quadpair → `m8n8k4` の直接実行により、**ロスレスで `663.5 tok/s`** (`FITQ` 比 `+10% ~ +31.7%` 高速) を達成しつつ、**GPU 消費電力を `20–25 W` 低減**しました。
- **Raw Decode (`R=1`)**: `160.36` vs `164.69 tok/s` (NVLink)、`139.68` vs `143.59 tok/s` (PCIe)。
- **Pure Prefill (`4K / 16K / 32K`)**:
  - **NVLink**: **`6,176.7 / 5,824.4 / 5,762.0 tok/s`** (`FITQ` の `6,375.4 / 5,997.8 / 5,925.0` の `~97%`)。
  - **PCIe**: **`3,473.7 / 3,355.1 / 3,334.8 tok/s`** (`FITQ`: `4,295.7 / 4,117.2 / 4,081.2`)。

### 1. `DFlash2-B16` 完全ロスレス (`--no-relax`, `invariance_mismatches = 0`, `C=1`)

| ワークロード (`T=0.0` / `T=0.7`) | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL 差分 | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe 差分 |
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
| **カード最大消費電力** | `327.0 / 348.9 W` | **`304.2 / 324.4 W`** | **`-24.5 W`** | `286.7 / 314.9 W` | **`262.1 / 296.0 W`** | **`-24.6 W`** |

### 2. `DFlash2-B16` フルアクセラレーション (`--relax 0.30`, `pf_hi`, `T=0.0`, `C=1`)

| ワークロード | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL 差分 | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe 差分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN Structured** | `592.45 tok/s` | **`653.04 tok/s`** | **`+10.2%`** | `524.41 tok/s` | **`559.65 tok/s`** | **`+6.7%`** |
| **EN Code** | `584.74 tok/s` | **`643.34 tok/s`** | **`+10.0%`** | `494.70 tok/s` | **`568.32 tok/s`** | **`+14.9%`** |
| **EN JSON** | `396.02 tok/s` | **`451.74 tok/s`** | **`+14.1%`** | `341.85 tok/s` | **`384.44 tok/s`** | **`+12.5%`** |
| **EN Prose** | `352.22 tok/s` | **`355.45 tok/s`** | **`+0.9%`** | `295.55 tok/s` | **`315.97 tok/s`** | **`+6.9%`** |
| **KO Structured** | `598.54 tok/s` | **`656.77 tok/s`** | **`+9.7%`** | `510.12 tok/s` | **`558.28 tok/s`** | **`+9.4%`** |
| **KO Code** | `611.86 tok/s` | **`660.45 tok/s`** | **`+7.9%`** | `510.04 tok/s` | **`557.95 tok/s`** | **`+9.4%`** |
| **KO JSON** | `431.35 tok/s` | **`568.08 tok/s`** | **`+31.7%`** | `373.84 tok/s` | **`452.85 tok/s`** | **`+21.1%`** |
| **KO Prose** | `282.24 tok/s` | `280.02 tok/s` | `-0.8%` | `245.63 tok/s` | **`277.44 tok/s`** | **`+13.0%`** |
| **カード最大消費電力** | `322.6 / 341.7 W` | **`299.0 / 318.7 W`** | **`-23.0 W`** | `280.3 / 307.3 W` | **`260.4 / 297.7 W`** | **`-19.9 W`** |

---

## リポジトリ構成

```text
vtq/
├── include/vtq/vtq.h          # ヘッダオンリー C++17 ホスト & CUDA VTQ 1.0/1.1 コーデック + Quadpair スウィズラ
├── src/vtq_encoder_sm70.cu    # ゼロスタック・マルチアーキテクチャ CUDA エンコーダ (sm_70..120/120a: BF16/FP16/FP32/Q8_0/MXFP4 + LDLQ)
├── python/vtq_codec.py        # クリーンルーム NumPy リファレンスエンコーダ / デコーダ (Layer-1 / Layer-2 + LDLQ)
├── python/vtq_mixed_alloc.py  # 感度認識型混合精度レート歪みビット予算割り当て器 (--auto-mixed-bpw)
├── tools/vtq_hf_common.py     # llama.cpp 非依存 Pure Python safetensors/GGUF v3/トークナイザ/Q8_0/MXFP4/FP8 エンジン
├── tools/convert_hf_to_vtq.py # 直接 HF safetensors -> VTQ GGUF v3 コンバータ (qwen4exp/hy_v4_flash/mistral5/deepseek_v41/gemma4)
├── tools/convert_qwen4_vtq.py # 低 RAM ストリーミング GGUF -> バージョン管理シャード化 VTQ GGUF v3 コンバータ
├── tests/vtq_host_test.cpp    # C++17 ホスト検証 + Python<->C++ 正規ビット完全一致テスト
├── tests/test_vtq_v11.py      # 全 6 VTQ ティア、5 つの HF モデルファミリー直接変換、--auto-mixed-bpw 統合テスト
├── FORMAT.md / FORMAT.ko.md   # 規範バイナリ仕様書 (英語 / 韓国語)
├── CMakeLists.txt / Makefile  # マルチアーキテクチャ CMake / Make ビルド定義 (VTQ_CUDA_ARCHS + VTQ_WERROR + ホスト専用モード)
├── NOTICE                     # クリーンルーム由来およびアルゴリズム参照表記
└── LICENSE                    # Apache-2.0 ライセンス
```

---

## クリーンルーム実装の由来とライセンス

**VTQ 1.0 / 1.1** は、パブリックドメインの数学理論と公開されている NVIDIA PTX ISA 仕様のみに基づいて構築された独自仕様およびクリーンルーム実装です。

その設計は、Sylvester Walsh-Hadamard 変換、8 次元 Gosset $E_8$ 格子 (Conway-Sloane 1982 デコーディング)、Lloyd-Max 量子化、Cholesky LDL 誤差フィードバック、およびラグランジュ・レート歪みビット割り当てに依拠しています（感度誘導型の混合精度割り当てワークフローは `Morrowmake/fitq`（Apache-2.0）の概念から着想を得ており、詳細は [`NOTICE`](NOTICE) に記載しています）。

**[Apache License, Version 2.0](LICENSE)** のもとで公開されています。
