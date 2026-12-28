# XQ (Xceed Quantization) v2.2

[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | **日本語**

**NVIDIA GPU（`sm_70` – `sm_120a` / `sm_103a`）および AVX2 / AVX-VNNI / AVX-512 CPU 向けアーキテクチャ特化量子化スイート。**

規範バイナリ・数理仕様書：[`FORMAT.ja.md`](FORMAT.ja.md)（[English](FORMAT.md) · [한국어](FORMAT.ko.md) · [简体中文](FORMAT.zh-CN.md)）

---

## 1. 設計思想

各世代の GPU マイクロアーキテクチャは、HBM/GDDR 帯域幅、INT32 対 FP32 ALU 発行比率、Tensor Core 入力形式（`FP16`、`INT8`、`FP8`、`NVFP4`、`MXFP4`、`MXFP6`、`MXFP8`）、SMEM 上限（`64–227 KiB`）、コンシューマ `accF32` ヒューズ制限において異なる物理ボトルネックを持ちます。**XQ v2.2** は、**0-LUT 代数トレリスコア**、**`XQ-Forge v2`**、**40-GPU 実機シリコン・アトラス・ディスパッチャ**、可搬な **`xq_manifest.json`** 記述子の上に、**アーキテクチャ特化のワイヤ形式・カーネル群**を分離設計しています：

- **超軽量 0-`rotr` 代数トレリスコア（`VXQ v2.1` & `ATXQ v2`、`3.5–6.0 bpw` 主力）**：
  - `Q2`（`1-IMAD`）：`A = x * K0(phase); cv = A - 15 * ((A >> 4) & 0x0F0F0F0F)` → `[0..30]`、厳密整数中央値 `15`、**`1.25 op/wt`**（`0.75 INT32 op/wt`）。
  - `Q4`（`2-IMAD` Irwin-Hall）：`qA + qB` → `[0..60]`、厳密整数中央値 `30`、ガウス状裾野（`3.19σ`、尖度 `2.68`）、**`~2.70 op/wt`**。
  - 全 13 ティアで**厳密整数 `center_u8`（小数残差 `0.00000`）**を達成 → Volta `0x6000`（`m8n8k4`）および Blackwell `0x4C00`（`FP16`）直結 HMMA において **`xsum` 0 回**、**重み SMEM `0 B`**、**LUT 0 個**。
  - 同一ビットストリーム上で**デュアルモード `u8` / 対称 `s8`** に両対応：`(q_u8 + splat(s8_bias)) ^ 0x80808080` により `xsum` 不要な `[-center_u8, +center_u8]` の `int8` を復元し、全コンシューマ GeForce および DC/WS GPU で **`1.00×` フルレート INT8 IMMA** を駆動します。
  - **AVX2 `vpmaddubsw` 安全性**：**11/13 ティア**（`T0.5`–`T5.0` および `T4.0-Fast`）で `max_u8 <= 128`（`2 × 88 × 127 = 22,352 < 32,767`、`i16` 飽和ゼロ）。
- **超低ビット・エッジ添字 `W=16` 純 INT8 トレリス（`TXQ v1`、`1.5–4.0 bpw`、GGUF ID `112..117`）**：
  - **無位相 `1-IMAD` `IH4` ペアデコーダ**（`[-30..+30]`、厳密中心 `30`、`0` LUT、`0` `rotr`、`0` FP16 ALU、AVX2 `vpmaddubsw` 安全）を `[16×16]` タイル（`48..128 B`、常に `16B` 境界）およびフル・アバランシェ環状テールバイティング（状態オーバーヘッド `0.000 bpw`）と統合しました。
  - **1D `R_128` 行正規化ジオメトリ（2D 出力アダマールゼロ！）**：実行時の出力アダマール負荷を完全に排除し、隣接 2 枚の `[16×16]` タイルがそのまま 1 つの `[16×32]` `mma.m16n8k32.s8.s8` A オペランドスーパータイルを構成しワープレジスタ内で直接デコードされます（`include/xq/txq_kernels.cuh`、重み SMEM `0 B`、`0 B` スピル）。
- **オープンスタート Warp-Chained 128 要素（32 ステップ）ストリーム**：
  - 128 要素の `VXQ`/`ATXQ` ブロックを 4 クォータ（`q = 0..3`、1 レーン 8 ステップ = 32 重み）へ分割します。各 GPU レーンは自身のクォータのみを読み込み（`1× LDG.64/128`）、**1 回の `__shfl_sync`**（`0.03 op/wt`、`q == 0` は `0` マスク）で `prev_tail` を受け取り、重み SMEM `0 B`・ワイヤ追加 `+0 B` で完全な 32 ステップ品質を保持します。
- **40-GPU 実機シリコン・アトラス・ディスパッチ（`AXQ v1` / `HXQ v2` / `BXQ v1.2`）**：
  - **コンシューマ `sm_120a`（`RTX 5090..5060`）`MXFP8` `2.00×` 無料高速化＆`FP6` ヒューズ保護**：ブロックスケール `MXFP8`（`UE8M0`、`accF32`）をフルレート `1.00×`（`0.50×` 制限の通常 `FP8 accF32` 比 `2.00×`）で駆動し、ワークステーション（`RTX PRO 6000..4000`）/DC で `1.00×`、コンシューマ GeForce で `0.50×` となる `MXFP6-E2M3` を自動保護します。
  - **Blackwell Ultra `sm_103a`（`B300`）**：ネイティブ `Ultra K=96` `NVFP4`/`MXFP4`（`1.50×` 処理量）および `2×` `MUFU.EX2`（`227 KiB` SMEM 対 `sm_120a` `99 KiB`）を自動ディスパッチします。
  - **4 世代コンシューマ `accF32` `0.50×` ヒューズ認識（`sm_75`/`86`/`89`/`120a`）**：Sub-4 / 4-bit デコードをフルレート `1.00×` `INT8 IMMA`（`ATXQ`/`TXQ`）へ、Ada コンシューマ `FP8` プリフィルを `accF16`（`2.00×`）へルーティングします。
  - **Hopper `sm_90a`（`H100` `50 MiB` L2 / `H200` `60 MiB` L2）**：`WGMMA_FP8` およびレジスタ常駐 `WGMMA_FP16_accF32_RS`（`H200` `4.8 TB/s` ALU 上限向け `T4.0-Fast` `Q2`）をディスパッチします。
- **不偏 KV キャッシュ量子化（`XQ-KV`）**：
  - `head_dim = 128`：ストリーミング回転 Group-32 INT4 Key（`R_128`、**`80 B`** 対 `256 B` FP16 = **`-68.8%` KV VRAM**、推奨）および不偏 `H_128` + `NVFP4` + `1-bit` ラデマッハー QJL Key（`92 B`）。
  - `head_dim = 256`：直交 `H_256` アダマール回転 + `NVFP4`（`16` 要素 `UE4M3`）+ `1-bit` ラデマッハー QJL 残差（`180 B`）、Query は常に厳密な `FP32`/`FP16` を保持。
- **共通キャリブレーション・ヒーリングエンジン（`XQ-Forge v2`）**：
  - **ブロック内 128 列因果 Step-4 スライディングウィンドウ Lookahead-4 LDLQ-ビタビ**（`xq_forge_v2_block128_cuda`：厳密な `4×4` 二次ヘシアンブロック `M4` + マルチスケール探索 `n_scales=3`）および有限校正ランク向けマルチェンコ・パスツール減衰（`damp=0.05`）付き **`+0 B` 全ブロックスケール連立ヘシアン再求解**（`heal_block_scales_joint_hessian`）をワイヤ形式変更ゼロで適用します。
- **100% レガシー互換性（`VXQ v1` / `VTQ 1.0`）**：
  - `include/vtq/vtq.h`、`python/vtq_codec.py`、`libvtq_enc.so` により既存の `VTQ 1.0`（`GGUF 64..69`）資産とビット完全互換を維持します。

---

## 2. アーキテクチャ別コーデック一覧

| コーデック系統 | 対象シリコン | GGUF / XQ ID | タイル配置および実行パス | スケールモード |
|---|---|---|---|---|
| **`VXQ v2.1`** | Volta（`sm_70`: V100 / Titan V） | `80..92` | `[8×128]` Quadpair → `0x6000` 直結 `FP16` HMMA（`m8n8k4`、重み SMEM `0 B`、`xsum` 0） | `RowF32` / `Blk128F16` |
| **`VXQ v1`（`VTQ 1.0`）** | Volta（`sm_70` レガシー） | `64..69` | レガシー `[8×128]` Quadpair `VTQ_T2..VTQ_T5`（`+0.125 bpw` FP16 スケール） | `Blk128F16` |
| **`ATXQ v2`** | Turing（`sm_75`）、Ampere（`sm_80`/`sm_86`）、Ada（`sm_89`）、Hopper（`sm_90a`）、Blackwell Sub-4（`sm_120a`）、x86 AVX2 / VNNI | `96..108` | `[8×128]` `AdaPair-S8` → デュアル `u8`（`vpmaddubsw`）/ 対称 `s8`（`1.00×` `mma.s8`、`xsum` 0） | `RowF32` / `Blk128F16` |
| **`TXQ v1`** | 全 GPU（`sm_70`–`sm_120a`）・CPU（`1.5..3.0 bpw` 主力） | `112..117` | `[16×16]` 1D `R_128`（`0` OutHad）→ `[16×32]` 純 `INT8` `IH4`（`0` FP16 ALU、`1.00×` `dp4a`/`mma.s8`） | `RowF32`（`+0.008 bpw`） |
| **`AXQ v1`** | Ada Lovelace（`sm_89`: RTX 4090 / 6000 Ada / L40S） | `ATXQ`/`TXQ` + `FP8` ポリシー | デュアル 8：`ATXQ`/`TXQ` デコード + コンシューマ `FP8 accF16`（`2.00×`）/ DC-WS `FP8 accF32` プリフィル | `RowF32` / `Blk128F16` |
| **`HXQ v2`** | Hopper（`sm_90a`: H100 `50 MiB` L2 / H200 `60 MiB` L2） | `ATXQ` + `FP8` ポリシー | `WGMMA_FP8` & `WGMMA_FP16_accF32_RS`；H200 `4.8 TB/s` 向け `T4.0-Fast`（`Q2`）自動選択 | `RowF32` / `Blk128F16` |
| **`BXQ v1.2`** | Blackwell（`sm_100a` B200、`sm_103a` B300 Ultra、`sm_120a` PRO/50xx） | `39`（`MXFP4`）、`40`（`NVFP4`）、`70`（`MXFP8`）、`71`（`MXFP6`） | ネイティブ `NVFP4`/`MXFP4`（`sm_103a` `K=96`）、`MXFP6-E2M3`（DC/WS `1.00×`）、`MXFP8`（コンシューマ `2.00×` `accF32`） | `UE4M3` / `UE8M0` |
| **`XQ-KV`** | 全 GPU・CPU 対象 | `80 B` / `92 B`（`128-dim`）、`180 B`（`256-dim`） | `R_128` + `4×32` `k4_rot`（`80 B`、推奨）；`H_128`/`H_256` + `NVFP4` + `1-bit` QJL（`92`/`180 B`） | `FP16` / `UE4M3` + `FP32` |

---

## 3. 規範トレリス表および実機シリコン検証結果

### 3.1 `VXQ v2.1` & `ATXQ v2` 13 ティア表（`V100 sm_70` & `RTX 3060 sm_86`、誤差 `0.0e+00`、スピル `0`）

| ティア | VXQ / ATXQ ID | 公称 `bpw` | コア | `L` / `kS_c` / `f` | `sc` / `Δ` | `center_u8` / `max_u8` | AVX2 `vpmaddubsw` 安全 | `VXQ v2.1` ガウス SQNR（V100, `R_128`） | `ATXQ v2` ガウス SQNR（V100, `R_128`） | 自社 `VXQ v1`（`VTQ 1.0`, V100）比 |
|---|---:|---:|---|---|---|---:|:---:|---:|---:|---:|
| **`T0.5`** | `80` / `96` | `0.5` | `Q2` | `16` / `2` / `0` | `1` / `0` | `15` / `30` | 可 | `2.23 dB` | `2.23 dB` | — |
| **`T1.0`** | `81` / `97` | `1.0` | `Q2` | `32` / `4` / `0` | `1` / `0` | `15` / `30` | 可 | `5.03 dB` | `5.03 dB` | — |
| **`T1.5`** | `82` / `98` | `1.5` | `Q2` | `24` / `6` / `0` | `1` / `0` | `15` / `30` | 可 | `8.07 dB` | `8.04 dB` | — |
| **`T2.0`** | `83` / `99` | `2.0` | `Q2` | `32` / `8` / `0` | `1` / `0` | `15` / `30` | 可 | `10.94 dB` | `10.94 dB` | `+0.73 dB`（`10.21 dB`） |
| **`T2.5`** | `84` / `100` | `2.5` | `Q2` | `24` / `6` / `1` | `1` / `6` | `18` / `36` | 可 | `13.83 dB` | `13.83 dB` | `+1.02 dB`（`12.81 dB`） |
| **`T3.0`** | `85` / `101` | `3.0` | `Q4` | `32` / `8` / `1` | `1` / `8` | `34` / `68` | 可 | `16.65 dB` | `16.62 dB` | `+0.48 dB`（`16.17 dB`） |
| **`T3.5`** | `86` / `102` | `3.5` | `Q2` | `24` / `6` / `2` | `1` / `4` | `21` / `42` | 可 | `19.86 dB` | `19.86 dB` | `+0.94 dB`（`18.92 dB`） |
| **`T4.0`** | `87` / `103` | `4.0` | `Q4` | `32` / `8` / `2` | `1` / `4` | `36` / `72` | 可 | `22.67 dB` | `22.70 dB` | `+0.36 dB`（`22.31 dB`） |
| **`T4.5`** | `88` / `104` | `4.5` | `Q4` | `24` / `6` / `3` | `1` / `4` | `44` / `88` | 可 | `25.64 dB` | `25.68 dB` | — |
| **`T5.0`** | `89` / `105` | `5.0` | `Q4` | `32` / `8` / `3` | `1` / `4` | `44` / `88` | 可 | `28.79 dB` | `28.82 dB` | `+0.43 dB`（`28.36 dB`） |
| **`T5.5`** | `90` / `106` | `5.5` | `Q2` | `24` / `6` / `4` | `3` / `4` | `75` / `150` | `i16` 経路* | `31.76 dB` | `31.78 dB` | — |
| **`T6.0`** | `91` / `107` | `6.0` | `Q4` | `32` / `8` / `4` | `3` / `4` | `120` / `240` | `i16` 経路* | `34.77 dB` | `34.81 dB` | — |
| **`T4.0-Fast`** | `92` / `108` | `4.0` | `Q2` | `32` / `8` / `2` | `1` / `4` | `21` / `42` | 可 | `22.93 dB` | `22.96 dB` | `+0.62 dB`（`22.31 dB`） |

### 3.2 `TXQ v1` 6 ティア表（`W=16` フル・アバランシェ環、`V100` & `RTX 3060`、`ring/dp4a/imma = 0.0e+00`、スピル `0`）

| ティア | GGUF ID | 公称 `bpw` | `kS` / `S` | タイルサイズ（`[16×16]`） | `V100` ガウス SQNR（`262K` wts） | `RTX 3060` `xq_enc_test` SQNR（`32K` wts） | 環 / `dp4a` / `IMMA` 一致性 |
|---|---:|---:|---|---:|---:|---:|:---:|
| **`TXQ_T1.5`** | `112` | `1.5` | `3` / `8,192` | `48 B` | `8.40 dB` | `8.41 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.0`** | `113` | `2.0` | `4` / `4,096` | `64 B` | `11.47 dB` | `11.32 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.5`** | `114` | `2.5` | `5` / `2,048` | `80 B` | `14.41 dB` | `14.28 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.0`** | `115` | `3.0` | `6` / `1,024` | `96 B` | `17.36 dB` | `17.24 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.5`** | `116` | `3.5` | `7` / `512` | `112 B` | `20.26 dB` | `20.13 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T4.0`** | `117` | `4.0` | `8` / `256` | `128 B` | `23.01 dB` | `22.94 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |

> *\*`T5.5` および `T6.0` は全 GPU（`sm_70`–`sm_120a`）、AVX-VNNI、AVX-512 VNNI 上でフルレート動作し、旧来の AVX2 専用 CPU のみ `i16` 経路へ拡張されます。全 6 つの `TXQ` ティアは `max_u8 = 60 <= 128`（100% AVX2 安全）です。*

### 実機シリコン・カーネルルーフラインおよび 9 アーキテクチャ SASS 監査

- **Volta `sm_70`（`Tesla V100-SXM2-16GB`、純 `uint4` HBM2 上限 = `889.4 GB/s`、`[12288×8192]` `RowF32`、スピル `0 B`、重み SMEM `0 B`）**：
  - `VXQ/ATXQ` `R=1`（`dp4a.s32`）：`T2.0` **`741.0 GB/s`**（`83.3%`）· `T4.0-Fast` **`810.6 GB/s`**（`91.1%`）· `T6.0` **`827.8 GB/s`**（**`93.1%` HBM2**）；`R=8/16`（`0x6000` HMMA）：**`22.6–26.8 TFLOPS`**。
  - `TXQ v1` `R=1`（`dp4a.s32`、`0` OutHad）：`TXQ_T2.0` **`0.071 ms`（`353.4 GB/s`）** · `TXQ_T3.0` **`0.094 ms`（`401.7 GB/s`）**。
- **Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`、純 `uint4` GDDR6 上限 = `335.5 GB/s`、密 INT8 `IMMA` 上限 = `100.1 TOPS`、スピル `0 B`、誤差 `0.0e+00`）**：
  - `ATXQ v2`（`[12288×8192]`）：`R=1` `T4.0-Fast` **`310.4 GB/s`**（`92.7%` GDDR6）；`R=8` IMMA `T4.0-Fast` **`323.5 GB/s`**（`96.4%`）· `T5.0` **`328.1 GB/s`**（`97.8%`）；`R=256` `T4.0-Fast` **`55.7 TOPS`** · `T2.0` **`64.0 TOPS`**。
  - `TXQ v1`（`0` OutHad、`0` FP16 ALU、重み SMEM `0 B`）：
    - `[4096×4096]`：`TXQ_T2.0` `R=1` **`0.031 ms`**、`R=16` **`0.079 ms`（`6.8 TOPS`）**、`R=64` **`0.109 ms`（`19.7 TOPS`）**、`R=256` **`0.263 ms`（`32.6 TOPS`）**；`TXQ_T3.0` `R=1` **`0.042 ms`**、`R=64` **`0.104 ms`（`20.6 TOPS`）**、`R=256` **`0.317 ms`（`27.1 TOPS`）**。
    - `[12288×8192]`：`TXQ_T2.0` `R=1` **`0.148 ms`（`170.3 GB/s`）**、`R=64` **`38.4 TOPS`**、`R=256` **`43.4 TOPS`**；`TXQ_T3.0` `R=1` **`0.194 ms`（`194.5 GB/s`）**、`R=64` **`32.1 TOPS`**、`R=256` **`34.8 TOPS`**。
- **9 アーキテクチャ Cubin `0`-スピル＆`nvdisasm` SASS 監査（`nvcc 12.9 -O3`）+ Windows MSVC `/W4 /WX`**：
  - **`sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_89`、`sm_90a`、`sm_100a`、`sm_103a`、`sm_120a`** 全 9 アーキテクチャのエントリカーネル（本リポジトリの符号付きリファレンス `include/xq/txq_kernels.cuh` カーネルおよび下流 `CUDAXceed` `1d426dc` ランタイムの `PRMT` 先行 `decode_4wt_u8` + `dp4a.u32.s32` + `sum_a` `W=8/SK=3` カーネルを含む、`40–57 regs`、`<= 8.5 KiB` SMEM）すべて **`0 B` スピルストア / `0 B` スピルロード**を達成；Windows MSVC 2022（`/W4 /WX`）+ `nvcc 12.9 sm_86`（`CUDAXceed` `CX_MODEL_SCOPE=all`、`46/46`）で**警告 `0`・スピル `0`** 通過。
  - デコード INT32 ALU 命令数（`nvdisasm`）：`ATXQ T2.0` **`1.41–1.50 op/wt`**；`ATXQ T4.0-Fast` **`2.09–2.19 op/wt`**；`TXQ v1`（`32` 重み → `int8x4`）**`4.56–4.59 op/wt`（`0` FP16 ops）**。

### 実機 36 層 `Qwen3-8B` エンドツーエンド WikiText-2 PPL・Forward-KL 検証

#### A. `XQ v2.2` + `XQ-Forge v2.2`（`seq = 2048`、全 `146` チャンク = 入力 `299,008` / 評価 `298,862` WikiText-2 テストトークン、完全分離 `131,072` 校正トークン）

`Qwen3-8B-Q8_0.gguf` 基準（36 層全 252 線形射影を量子化、組込 BPE トークナイザ；`wiki.test.raw` 全 `299,078` トークンから非重複 `146 × 2048 = 299,008` 入力トークンへ分割し末尾余り `70` トークンを除外、PPL および全語彙 Top-64+テール Forward-KL は `146 × 2047 = 298,862` 次トークン予測を分母として集計；完全分離 `wiki.train.raw` `64 × 2048 = 131,072` トークン = `K = 12,288` に対し `10.67×` フルランクでキャリブレーション＆ヒーリング；`Q8_0` 教師基準 **`PPL = 9.7397`**）：

| 構成（`Qwen3-8B`） | 実効 `bpw` | GGUF 容量 | スケール方式 | Pre-Heal PPL | Pre-Heal Test KL | **Post `+0 B` Heal PPL** | **Post-Heal Test KL** | ヒーリング歩数（`skip=0`） |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`Q8_0` 教師基準** | `8.500` | `8.11 GiB` | `Blk32` | `9.7397` | `0.0000` | — | — | — |
| **`VXQ_T4.0-Fast`**（`Q2` 1-IMAD） | `4.125` | `4.574 GiB` | `Blk128F16` | **`9.8598`**（`+0.120`） | **`0.0162`** | **`9.6218`**\* | **`0.0170`** | `120` |
| **`VXQ_T3.5`** | `3.625` | `4.169 GiB` | `Blk128F16` | **`9.9761`**（`+0.236`） | **`0.0325`** | **`9.6068`**\* | **`0.0307`** | `150` |
| **`VXQ_T3.0`** | `3.125` | `3.765 GiB` | `Blk128F16` | **`10.1784`**（`+0.439`） | **`0.0625`** | **`9.7137`**\* | **`0.0546`** | `180` |
| **`TXQ_T3.0`（`1D-0OutHad`）** | **`3.008`** | **`3.669 GiB`** | `RowF32` | **`10.1843`**（`+0.445`） | **`0.0703`** | **`9.8376`**（`+0.098` / `+1.00%`） | **`0.0602`**（`-14.4%`） | `200` |
| **`TXQ_T2.5`（`1D-0OutHad`）** | **`2.508`** | **`3.265 GiB`** | `RowF32` | **`10.7298`**（`+0.990`） | **`0.1344`** | **`10.0698`**（`+0.330` / `+3.39%`） | **`0.1050`**（`-21.9%`） | `200` |
| **`VXQ_T2.0`** | **`2.125`** | **`2.957 GiB`** | `Blk128F16` | **`11.7020`**（`+1.962`） | **`0.2716`** | **`10.4818`**（`+0.742` / `+7.62%`） | **`0.1904`**（`-29.9%`） | `200` |
| **`TXQ_T2.0`（`1D-0OutHad`）** | **`2.008`** | **`2.861 GiB`** | `RowF32` | **`11.9490`**（`+2.209`） | **`0.2886`** | **`10.6359`**（`+0.896` / `+9.20%`） | **`0.1956`**（`-32.2%`） | `250` |
| `TXQ-2D`（2D 二重アダマール A/B） | `2.008` | — | `RowF32` | `11.8066` | `0.2646` | `10.6517`（`+0.912`） | `0.1939` | `250` |
| `TXQ_T2.0` RTN（アブレーション） | `2.008` | — | `RowF32` | `45.9511` | `1.7604` | `45.9511`（`+36.21`） | `1.7604` | `0` |

> *\*`VXQ`（`Blk128F16`、`54.26M` ブロック別 FP16 スケール）に関する注記：完全分離 `wiki.train.raw` での `+0 B` Forward-KL ヒーリングは教師忠実度を厳密に向上させつつ（`Test KL` `T3.0` `0.0625 → 0.0546`、`T3.5` `0.0325 → 0.0307`）、`wiki.test.raw` に対する軽微なドメイン校正効果により Post-Heal PPL が `Q8_0`（`9.7397`）をわずかに下回るため、Pre-Heal PPL・Post-Heal PPL・Teacher Forward-KL の 3 指標を併記しています。`2.008 bpw` での `TXQ-1D` 対 `TXQ-2D` 統制 A/B により、`+0 B` ヒーリング後は 1D `RowF32` スケールが物理出力ニューロンへ 1:1 対応し出力アダマール負荷ゼロの `1D-0OutHad`（`10.6359`）が `2D`（`10.6517`）を品質・速度の両面で上回ることが実証されました。*

#### B. `BXQ` ネイティブ・マイクロスケーリング＆`XQ-KV` キャッシュ（`Q8_0` 基準 **`PPL = 14.5128`**、`8K`–`16K` 校正トークン）

| 構成 | 実効 `bpw` | モード | WikiText-2 PPL | 平均トークン KLD（`Q8_0` 比） | Top-1 一致率 |
|---|---:|---|---:|---:|---:|
| **`Q8_0` 基準** | `8.500` | 基準 | `14.5128` | `0.00000` | `100.00%` |
| **`VXQ v2.1 T5.0` / `T6.0`** | `5.125` / `6.125` | データフリー（`Blk128F16`） | `14.4811` / `14.5805` | `0.01967` / `0.00529` | `93.46%` / `96.83%` |
| **`BXQ-FP4`（`HMS5` / `+Real-H`）** | `4.500` | `+0 B` 5 分母 / `diag(H)` 重み付き | `14.8915` / `14.9827` | `0.06254` / `0.05133` | `88.81%` / `89.91%` |
| **`BXQ-FP6-E2M3`（`+Real-H`）** | `6.250` | `diag(H)` 重み付き（`+0 B`） | **`14.5366`** | **`0.00747`** | **`96.14%`** |
| **`XQ-KV`（`128-dim k4_rot`、`FP16 V` / `+V4`）** | `80 B K` | `Q8_0` 重み上（`-68.8%` K VRAM、推奨） | **`14.5825`** / **`14.6170`** | **`0.02624`** / **`0.02828`** | **`93.27%`** / **`93.22%`** |
| **`XQ-KV`（`128-dim nvfp4_qjl`、`FP16 V`）** | `92 B K` | `Q8_0` 重み上（`-64.1%` K VRAM） | `15.1675` | `0.08383` | `88.22%` |

#### C. CUDAXceed Dense ランタイム実機エンドツーエンド計測（`Qwen3-8B`、100% Full-VRAM、`sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`、純 AR `T=0.0`、`--no-drafter`、Best-of-3）

- **Ampere `sm_86`（`NVIDIA GeForce RTX 3060 12GB`、28 SMs、2.25 MiB L2、GDDR6 `335 GB/s`、Windows 11 WDDM、MSVC 19.44 `/W4 /WX` + CUDA 12.9）**：

| 構成（`Qwen3-8B`） | 容量 | `N=1` デコード（EN / KO） | `4K` / `16K` / `32K` 純プリフィル（`vx-prefill`） | `C=16` 純デコード（`agg`） |
|---|---:|---:|---:|---:|
| `VTQ_T4`（`Q8_0` ヘッド、`22.31 dB`） | `4.57 GiB` | `41.44 tok/s` | `1,695.9 tok/s`（`4K`） | `261.03 tok/s`（`225.24`） |
| **`ATXQ_T4F`**（`Q8_0` ヘッド、`22.91 dB`） | `4.57 GiB` | **`60.40 tok/s`**（`+45.8%`） | **`2,329.8 tok/s`**（`4K`、`+37.4%`） | **`292.14 tok/s`**（`257.46`） |
| **`ATXQ_T4F` Full**（`ATXQ_T4F` ヘッド） | `3.94 GiB` | **`72.28 tok/s`**（行列積帯域 `~95%`） | `2,301.3 tok/s`（`4K`） | **`799.60 tok/s`**（`572.64`、`3.06×`） |
| **`TXQ_T3.0` Full**（`TXQ_T3` ヘッド） | `3.27 GiB` | **`76.61 tok/s`**（`13.05 ms/tok`） | `2,294.6 tok/s`（`4K`） | **`757.02 tok/s`**（`549.64`） |
| **`TXQ_T3.0`**（`Q8_0` ヘッド、`PRMT` `W=8/SK=3`） | `3.67 GiB` | **`69.16`** / **`69.38 tok/s`**（`+10.8%`） | **`2,067.6 / 1,472.9 / 1,051.5 tok/s`** | **`564.30 tok/s`**（`496.09`、`kv=int8 ctx=1024`） |
| **`TXQ_T2.0`**（`Q8_0` ヘッド、`PRMT` `W=8/SK=3`） | `2.86 GiB` | **`75.03`** / **`75.24 tok/s`**（`+16.4%`） | **`2,126.0 / 1,592.1 / 1,065.5 tok/s`** | **`546.38 tok/s`**（`481.12`、`kv=int8 ctx=1024`） |

- **Volta `sm_70`（`Tesla V100-SXM2-16GB`、80 SMs、実測 HBM2 D2D `815 GB/s`、統一 `Q8_0` ヘッド同条件比較 + Full 量子化ヘッド実測）**：

| 構成（`Qwen3-8B`） | 容量 | `1×` デコード（EN / KO） | `2× NVLink TP=2` | `4K` / `16K` / `32K` 純プリフィル | `C=16` 純デコード（`agg`、`TTFT`） |
|---|---:|---:|---:|---:|---:|
| `Q8_0` 基準 | `8.11 GiB` | `80.26 tok/s` | `119.63 tok/s` | `3,473.1 / 2,428.4 / 1,780.6 tok/s` | `249.82 tok/s`（`167.50`、`255.8 ms`） |
| **`VXQ_T4.0-Fast`**（`Q2` 1-IMAD） | `4.57 GiB` | **`127.20`** / `126.65` | **`166.22 tok/s`** | `3,591.0 / 2,485.9 / 1,804.7 tok/s` | **`881.45 tok/s`**（`774.65`、`21.1 ms`、`4.62×`） |
| **`VXQ_T3.5`** | `4.17 GiB` | **`117.09`** / `116.88` | **`153.44 tok/s`** | `3,571.8 / 2,487.7 / 1,810.2 tok/s` | **`853.74 tok/s`**（`753.69`、`21.1 ms`、`4.50×`） |
| **`VXQ_T3.0`** | `3.77 GiB` | **`120.42`** / `120.33` | **`175.86 tok/s`** | `3,571.4 / 2,486.1 / 1,809.4 tok/s` | **`851.18 tok/s`**（`751.71`、`21.1 ms`、`4.49×`） |
| **`VXQ_T2.0`** | `2.96 GiB` | **`150.50`** / `150.64`（`1.88×`） | **`207.66 tok/s`**（`1.74×`） | `3,593.4 / 2,487.9 / 1,803.9 tok/s` | **`932.66 tok/s`**（`814.31`、`21.0 ms`、**`4.86×`**） |
| **`TXQ_T3.0`**（`PRMT` `W=8/SK=3`） | `3.67 GiB` | **`132.14 tok/s`**（`+19.3%`、`1.65×`） | **`169.20 tok/s`** | **`3,619.0 / 2,504.0 / 1,807.7 tok/s`** | `576.77 tok/s`（`462.79`、`56.4 ms`、`2.76×`） |
| **`TXQ_T2.5`**（`PRMT` `W=8/SK=3`） | `3.27 GiB` | **`135.78`** / `135.30`（`1.69×`） | **`170.94 tok/s`** | — | — |
| **`TXQ_T2.0`**（`PRMT` `W=8/SK=3`） | `2.86 GiB` | **`141.96`** / `141.76`（`1.77×`） | **`191.36 tok/s`**（`1.60×`） | `3,610.2 / 2,495.2 / 1,812.1 tok/s` | `535.92 tok/s`（`429.64`、`54.9 ms`、`2.56×`） |
| **`VXQ_T4F` Full**（`VXQ_T4F` ヘッド） | `4.00 GiB` | **`141.92 tok/s`**（HBM2 `>95%`） | — | — | **`1,024.80 tok/s`**（`759.28`） |

---

## 4. ビルドとクイックスタート

### CMake（C++17 ヘッダ、CUDA エンコーダ共有ライブラリ、全 7 種の CTest）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DXQ_ENABLE_CUDA=ON -DXQ_BUILD_TESTS=ON -DXQ_WERROR=ON \
  -DXQ_CUDA_ARCHS="70;75;80;86;89;120"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CUDA デバイス上での実機 GPU 検証（`VXQ`/`ATXQ` 13 ティア、`TXQ v1` 6 ティア環+`dp4a`+`IMMA`、`XQ-Forge v2`、`BXQ-FP4`/`BXQ-FP6`、異常系およびレガシー `VTQ 1.0`）：

```bash
./build/xq_enc_test
./build/vtq_enc_test 0
```

### Python CLI および `XQ-Forge v2`

```bash
# 全コーデック + TXQ v1 + XQ-Forge v2（連立スケール修復、GPTAQ、割当器）セルフテスト実行
PYTHONPATH=python python3 -m xq --self-test

# 40-GPU 実機シリコン・アトラス・ディスパッチ方針の確認
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier consumer
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier workstation
PYTHONPATH=python python3 -m xq inspect --arch sm_103a
PYTHONPATH=python python3 -m xq inspect --arch sm_90a --hbm-bw-gbps 4800
```

### レガシー VTQ 1.1 直接 HF コンバータ、`--auto-mixed-bpw`、およびストリーミング GGUF コンバータ

`tools/convert_hf_to_vtq.py`（独立 Pure-Python コンバータ；`qwen4exp`、`hy_v4_flash`、`mistral5`、`deepseek_v41`、`gemma4` 対応）、`tools/convert_qwen4_vtq.py`、`python/vtq_mixed_alloc.py` は `VTQ 1.0/1.1`（`VXQ v1`、GGUF `64..69`）チェックポイント生成向けとして 100% 後方互換を維持します。`--auto-mixed-bpw` を指定する場合は `--target-gb` または `--target-bpw` の**どちらか 1 つ**を必ず指定してください：

```bash
# 1. HuggingFace safetensors -> VTQ GGUF v3 直接変換（マルチ GPU CUDA；--lib 省略で CPU 専用 NumPy）
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 2. 感度認識型混合精度バジェット（--auto-mixed-bpw には --target-gb または --target-bpw が必須）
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

# 3. ストリーミング BF16/FP16/Q8_0 GGUF -> バージョン管理分割 VTQ GGUF v3（--auto-mixed-bpw 同等対応）
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# アクティブ版の固有シャード-1 パスを解決、または共有 `.reader.lock` リース下でサービング起動
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
python3 tools/convert_qwen4_vtq.py --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto
```

---

## 5. リポジトリ構成

```text
xq/
├── include/
│   ├── xq/
│   │   ├── xq.h             # v2.2 マスター統合ヘッダおよび 40-GPU シリコン・アトラス・ディスパッチ
│   │   ├── xq_common.h      # 0-rotr Q2/Q4、13 ティア表、0x6000/0x4C00、Warp-Chained、FWHT R_64/128/256
│   │   ├── vxq.h            # VXQ v2.1（Volta sm_70 Quadpair、ID 80..92）
│   │   ├── vxq_kernels.cuh  # 本番 Volta sm_70 R=1 dp4a および R=8/16 0x6000 HMMA CUDA カーネル
│   │   ├── vxq_v1.h         # 独立 `include/vtq/vtq.h` へのエイリアス転送ヘッダ（ID 64..69）
│   │   ├── atxq.h           # ATXQ v2（AdaPair-S8 デュアル u8/s8、ID 96..108）
│   │   ├── atxq_kernels.cuh # 本番 sm_80..sm_120a R=1 整列および R=8..256 直結 IMMA カーネル
│   │   ├── txq.h            # TXQ v1（超低ビット W=16 純 INT8 IH4、ID 112..117、0 OutHad）
│   │   ├── txq_kernels.cuh  # 本番 sm_70..sm_120a TXQ R=1 dp4a および K64 直結 IMMA カーネル
│   │   ├── axq.h            # AXQ v1（Ada sm_89）および HXQ v2（Hopper sm_90a H100/H200 方針）
│   │   ├── bxq.h            # BXQ v1.2（Blackwell sm_100a/103a/120a NVFP4/MXFP4/MXFP6/MXFP8）
│   │   └── xq_kv.h          # XQ-KV（128 次元 k4_rot 80 B および 128/256 次元 NVFP4 + 1-bit QJL KV キャッシュ）
│   └── vtq/vtq.h            # 独立シングルヘッダ VTQ 1.0/1.1（`VXQ v1`、GGUF 64..69）コーデック
├── src/
│   ├── xq_encoder_cuda.cu   # マルチアーキテクチャ CUDA エンコーダ（VXQ/ATXQ/TXQ/ForgeV2/BXQ）＆ `xq_enc_test`
│   └── vtq_encoder_sm70.cu  # レガシー VTQ 1.0 CUDA エンコーダ（`libvtq_enc.so`、`vtq_enc_test`）
├── python/
│   ├── xq/
│   │   ├── codecs.py        # ビット完全一致 Python/NumPy リファレンスコーデック（VXQ/ATXQ/TXQ/BXQ/XQ-KV）
│   │   ├── manifest.py      # 可搬な `xq_manifest.json` スキーマおよび入出力
│   │   ├── cli.py           # 40-GPU シリコン・アトラス `--tier` 対応 `python -m xq` CLI
│   │   └── forge/           # 曲率、GPTAQ、割当器、+0 B 連立ヘシアン / MSE / KL ヒーリング
│   ├── vtq_codec.py         # レガシー VTQ 1.0/1.1 Python リファレンスコーデック
│   └── vtq_mixed_alloc.py   # VTQ 1.1 感度認識型混合精度自動割当器（`--auto-mixed-bpw`）
├── tools/
│   ├── vtq_hf_common.py     # Pure Python safetensors / GGUF v3 / MXFP4 / FP8 変換ユーティリティ
│   ├── convert_hf_to_vtq.py # 直接 HF safetensors -> VTQ GGUF v3 コンバータ（5 モデルファミリー）
│   └── convert_qwen4_vtq.py # 低 RAM ストリーミング GGUF -> バージョン管理分割 VTQ GGUF v3 コンバータ
├── tests/
│   ├── xq_host_test.cpp     # C++17 ホストおよびクロス言語ビット完全一致検証器（TXQ v1・アトラス含む）
│   ├── vtq_host_test.cpp    # レガシー VTQ 1.0/1.1 C++17 ホスト検証器
│   └── test_vtq_v11.py      # VTQ 1.1 直接 HF コンバータおよび --auto-mixed-bpw 検証スイート
├── FORMAT{,.ko,.zh-CN,.ja}.md
├── README{,.ko,.zh-CN,.ja}.md
└── NOTICE / LICENSE
```

---

## ライセンス

Apache License 2.0 — 詳細は [`LICENSE`](LICENSE) をご覧ください。
