# XQ v4.0 バイナリフォーマット仕様書（v2.2 / v3.0 と 100% ワイヤ互換）

<p align="center">
  <a href="FORMAT.md">English</a> &nbsp;|&nbsp; <a href="FORMAT.ko.md">한국어</a> &nbsp;|&nbsp; <a href="FORMAT.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

---

## 1. コーデックファミリー一覧

**XQ (Xceed Quantization) v4.0** は、共通のキャリブレーション・ヒーリングエンジン（`XQ-Forge v4.0`）と移植性の高いマニフェスト（`xq_manifest.json`）を共有しながら、各ハードウェアアーキテクチャにビット厳密に特化した量子化規格スイートです（`v2.2` / `v3.0` と 100% ワイヤ互換）。

| コーデックファミリー | フォーマット ID | 対象シリコン | コアプリミティブ | ブロック / スーパータイル |
|---|---|---|---|---|
| **`VXQ v1`** *（旧 `VTQ 1.0`）* | `64..69` | NVIDIA Volta (`sm_70`) | 4状態 `CCE8` + `0x6000` HMMA | `128` (`34..82 B`) ↔ `[8×128]` Quadpair |
| **`VXQ v2.1`** | `80..92` | NVIDIA Volta (`sm_70`) | 0-rotr `Q2`/`Q4` + `0x6000` Direct-HMMA（`xsum` 不要） | `128` (`8..98 B`) ↔ `[8×128]` Quadpair |
| **`ATXQ v2`** | `96..108` | Turing/Ampere (`sm_75/80/86`)、Ada `M<=16`、Hopper/Blackwell Sub-4、CPU (`AVX2/VNNI/AVX-512/NEON`) | 0-rotr `Q2`/`Q4` 厳密整数 `u8` および `0-xsum` `s8`（コンシューマ・DC/WS 全機種 `1.00×` フルレート INT8 IMMA） | `128` (`8..98 B`) ↔ `[8×128]` `AdaPair-S8` |
| **`TXQ v1`** | `112..117` | 全 GPU（`sm_70..sm_120a`）・CPU ターゲット（`1.5..4.0 bpw`） | エッジ添字 `W=16` テールバイティング純 INT8 `IH4`（`[-30..+30]`、`1-IMAD`、`0` LUT、`0` FP16 ALU、`0` 2D 出力アダマール） | `[16×16]`（`48..128 B`、`16B` 境界）→ `[16×32]` INT8 IMMA スーパータイル |
| **`AXQ v1`** | ポリシー + `FP8`/`ATXQ`/`TXQ`/`BXQ-FP4` | NVIDIA Ada (`sm_89`) | Dual-8（`M<=16` `AdaPair-S8`/`TXQ`、`M>16` コンシューマ `FP8 accF16` `2.00×` vs. DC/WS `FP8 accF32`） | `128` / `[8×128]` / `[16×16]` |
| **`HXQ v2`** | ポリシー + `FP8`/`ATXQ` | NVIDIA Hopper (`sm_90a`、H100 `50 MiB` L2 / H200 `60 MiB` L2) | ルーフライン認識 TMA + `WGMMA_FP8` / `WGMMA_FP16_accF32_RS`（H200 `4.8 TB/s` 向け `ATXQ-Q2` `T4.0-Fast`） | `128` / `[8×128]` |
| **`BXQ v1.3`** | `39, 40, 70, 71` | NVIDIA Blackwell（`sm_100a` B200、`sm_103a` B300 Ultra `K=96`、`sm_120a` PRO/GeForce）および Rubin | ネイティブ `MXFP4`（`id=39`、`17 B/32` = `4.250 bpw`、`H-MultiScale` + 2-Term）、`NVFP4`（`H-MultiScale` + 2-Term `W4A4`）、`MXFP6-E2M3`（WS/DC `1.00×`）、`MXFP8`（コンシューマ `sm_120a` `2.00×` 無料 `accF32`） | `32` (`17 B`) ↔ `136 B` SP / `64` (`36 B`) ↔ `288 B` SP / `32` (`25 B`) ↔ `200 B` SP |
| **`XQ-KV v2`** | 非対称 KV | 全 GPU・CPU バックエンド | オンラインヘッド別平均中心化（`+0 B/tok`）: `R_128` `k4_rot_centered`（`80 B`）、球面 Lloyd-Max `2/3/4b` + 1-bit QJL（`52/68/84 B` K）、`val_centered`（`34/50/66 B` V）；および v1 `NVFP4+QJL`（`92/180 B`）；Query は厳密 `FP32/FP16` | `128` 次元 K = `52/68/80/84/92 B`、V = `34/50/66 B`；`256` 次元 K = `180 B` |

---

## 2. 規範 13 ティア分割トレリス表（`VXQ v2.1` & `ATXQ v2`）

全ティアが以下の不変条件を満たします。
- 分岐上限 $k_{S,c} \le 8$（4 重みステップあたり最大 `256` 分岐）。
- 厳密整数中心: $\text{max\_u8} = 2 \cdot \text{center\_u8}$（小数バイアス残差 `0.00000`）。
- `s8_bias = 128 - center_u8`: **同一ビットストリーム**から厳密 `u8` コードを対称符号付き `int8`（$[-\text{center\_u8}, +\text{center\_u8}]$、$|\text{s8}| \le 120$）へ変換可能。
- `AVX2 安全`: $\text{max\_u8} \le 128 \implies 2 \cdot \text{max\_u8} \cdot 127 \le 32{,}767$ により、`T0.5`〜`T5.0` および `T4.0-Fast` の全 11 ティアで `vpmaddubsw` の 16 ビット飽和が発生しません。

| ティア | 名称 | `bpw` | Coarse | `L` | `kS_c` | `f` | `sc` | `delta` | `center_u8` | `max_u8` | `s8_bias` | `AVX2 安全` | 128 要素ペイロード（`RowF32` / `Blk128F16`） |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0` | `T0.5` | `0.5` | `Q2` | `16` | `2` | `0` | `1` | `0` | `15` | `30` | `113` | 可 | `8 B` / `10 B` |
| `1` | `T1.0` | `1.0` | `Q2` | `32` | `4` | `0` | `1` | `0` | `15` | `30` | `113` | 可 | `16 B` / `18 B` |
| `2` | `T1.5` | `1.5` | `Q2` | `24` | `6` | `0` | `1` | `0` | `15` | `30` | `113` | 可 | `24 B` / `26 B` |
| `3` | `T2.0` | `2.0` | `Q2` | `32` | `8` | `0` | `1` | `0` | `15` | `30` | `113` | 可 | `32 B` / `34 B` |
| `4` | `T2.5` | `2.5` | `Q2` | `24` | `6` | `1` | `1` | `6` | `18` | `36` | `110` | 可 | `40 B` / `42 B` |
| `5` | `T3.0` | `3.0` | `Q4` | `32` | `8` | `1` | `1` | `8` | `34` | `68` | `94` | 可 | `48 B` / `50 B` |
| `6` | `T3.5` | `3.5` | `Q2` | `24` | `6` | `2` | `1` | `4` | `21` | `42` | `107` | 可 | `56 B` / `58 B` |
| `7` | `T4.0` | `4.0` | `Q4` | `32` | `8` | `2` | `1` | `4` | `36` | `72` | `92` | 可 | `64 B` / `66 B` |
| `8` | `T4.5` | `4.5` | `Q4` | `24` | `6` | `3` | `1` | `4` | `44` | `88` | `84` | 可 | `72 B` / `74 B` |
| `9` | `T5.0` | `5.0` | `Q4` | `32` | `8` | `3` | `1` | `4` | `44` | `88` | `84` | 可 | `80 B` / `82 B` |
| `10` | `T5.5` | `5.5` | `Q2` | `24` | `6` | `4` | `3` | `4` | `75` | `150` | `53` | 不可（`i16`/VNNI） | `88 B` / `90 B` |
| `11` | `T6.0` | `6.0` | `Q4` | `32` | `8` | `4` | `3` | `4` | `120` | `240` | `8` | 不可（`i16`/VNNI） | `96 B` / `98 B` |
| `12` | `T4.0-Fast` | `4.0` | `Q2` | `32` | `8` | `2` | `1` | `4` | `21` | `42` | `107` | 可 | `64 B` / `66 B` |

---

## 3. 規範 0-rotr 代数ステップ生成器

位相乗数テーブル（`phase = st & 3`）:
- `K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}`
- `K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}`

32 ビット状態語 `x` から LUT・共有メモリゼロで 4 バイトパック粗値 `cv` を計算します。
- **`Q2`（`1-IMAD`、`[0..30]`、厳密中心 `15`）**:
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  ```
- **`Q4`（`2-IMAD`、`[0..60]`、厳密中心 `30`、Irwin-Hall ガウス裾 `3.19σ`）**:
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t B  = x * K1[phase];
  uint32_t cv = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu))
              + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
  ```

結合ステップコード `q_u8 = sc * cv + delta * fv`（`0 <= q_i <= max_u8`）:
- **FP32 逆量子化**: `w_rot[i] = float(int(q_i) - center_u8) * d`
- **Volta `0x6000` Direct-HMMA（`0` `xsum`）**: `__hsub2(__byte_perm(q_u8, 0x60006000u, sel), 0x6000 + center_u8)` で厳密な $0.5 \cdot (q_i - \text{center\_u8})$ FP16 を生成。
- **Blackwell `0x4C00` Direct-HMMA（`0` `xsum`）**: `__hsub2(__byte_perm(q_u8, 0x4C004C00u, sel), 0x4C00 + center_u8)` で無オーバーフロー `f16-acc` 向け $(1/64) \cdot (q_i - \text{center\_u8})$ を生成。
- **`0-xsum` 対称 `s8`**: `s8 = (q_u8 + splat(128 - center_u8)) ^ 0x80808080u`。

---

## 4. 2 層全トポロジ構造と Open-Start ワープチェイン 128 要素ストリーム

### 4.1 第 1 層: 規範 128 要素ディスクブロック
任意の `[2 B FP16 スケール d]`（`ScaleMode::Blk128F16` 時）に続き、4 つの連続 32 重みクォータ `q = 0, 1, 2, 3` を格納します。
- 各クォータは `[qtr_coarse_b 粗バイト | qtr_fine_b プレーナ精バイト]`（パディングビットゼロ）。
- 4 クォータは途切れのない 1 本の **Open-Start 32 ステップトレリス連鎖**を構成します（`q = 0` は `prev_tail = 0` 開始、`q = 1, 2, 3` は `q - 1` の `prev_tail` を継承）。
- **ステップ→列全単射（`q = 0..3`, `st = 0..7`）**:
  - `VXQ`（Volta Quadpair）: `col128(q, st) = (st < 4) ? (16*q + 4*st) : (64 + 16*q + 4*(st - 4))`
  - `ATXQ`（`AdaPair-S8`）: `col128(q, st) = ((st >> 1) << 5) + ((st & 1) << 4) + (q << 2)`

### 4.2 第 2 層: 事前スウィズル `[M = 8 × K = 128]` スーパータイル（`+0 B`、コアレス SOA・アライン済みスケール面）
ロード時に純粋な `memcpy` で生成されます（$r \ge 8\lfloor M/8 \rfloor$ の末尾行は規範行優先を維持）:
- **`VXQ` Quadpair**: `lane = ((j >> 2) << 4) | (q << 2) | (j & 3)`、`prev_chain_lane(lane) = (lane & ~12) | (((q - 1) & 3) << 2)`。
- **`ATXQ` `AdaPair-S8`**: `lane = (j << 2) | q`、`prev_chain_lane(lane) = (lane & ~3) | ((q - 1) & 3)`。
- **コアレス SOA ペイロードサブプレーン**: 2 のべき乗クォータサイズ（`T0.5`、`T1.0`、`T2.0`、`T4.0`、`T4.0-Fast`: `2, 4, 8, 16 B`）はレーン毎にインターリーブ格納（`1× LDG.16/32/64/128`）され、非 2 のべき乗ティア（`T1.5`、`T2.5`、`T3.0`、`T3.5`、`T4.5`、`T5.0`、`T5.5`、`T6.0`: `6, 10, 12, 14, 18, 20, 22, 24 B`）は 32 レーンの粗・精バイトを連続 `32 × {2, 4, 8, 16 B}` SOA サブプレーンへ分離することで全ワープロードを 100% コアレス化します（重み SMEM `0 B`、C++↔Python ビット厳密一致）。
- **128B アライン独立スケール面（`+0 B`、`pack_atxq_matrix_adapair_aligned`）**: `ATXQ` `ScaleMode::Blk128F16` においてロード時のスケール分離を有効化すると、`[M/8 × nb]` スーパータイルペイロード（`T2.0`/`T4.0`/`T4.0-Fast` で `128 B` アライン）の後に独立した `[M × nb × 2 B]` FP16 スケール面（および末尾行）を配置し、追加バイト `+0 B` で `528 B` 5 キャッシュライン跨ぎを排除します。
- **ワープチェイン・レジスタ復元**: 各レーンは自身のクォータのみを読み込み、1 回の `shfl_tail = __shfl_sync(0xFFFFFFFFu, my_tail, prev_chain_lane(lane))` と `prev_tail = (q == 0) ? 0u : shfl_tail` で 32 ステップ状態を復元します。本番リファレンス CUDA GEMV/GEMM カーネルは `include/xq/vxq_kernels.cuh`（`sm_70`）および `include/xq/atxq_kernels.cuh`（`sm_80..sm_120a`、XOR スウィズル二重バッファ `SMEM-X`）に含まれます。

---

## 5. `TXQ v1` 超低ビット・エッジ添字 `W=16` 純 INT8 `IH4` トレリス（`IDs 112..117`）

**2D 出力アダマールゼロ**、**LUT ゼロ**、**FP16 ALU ゼロ**、そして **100% フルレート INT8 IMMA**（`mma.m16n8k32.s8.s8`）向けに設計された `1.5–4.0 bpw` 超低ビット規格です。

| フォーマット ID | 名称 | 公称 `bpw` | `kS`（ビット/組） | 頂点幅 `M_BITS` | 状態数 `S` | タイルサイズ（`[16×16]` = 256 重み） | 語数（`u32`） |
|---:|---|---:|---:|---:|---:|---:|---:|
| `112` | `TXQ_T1.5` | `1.5` | `3` | `13` | `8,192` | `48 B`（`16B` 境界） | `12` |
| `113` | `TXQ_T2.0` | `2.0` | `4` | `12` | `4,096` | `64 B`（`16B` 境界） | `16` |
| `114` | `TXQ_T2.5` | `2.5` | `5` | `11` | `2,048` | `80 B`（`16B` 境界） | `20` |
| `115` | `TXQ_T3.0` | `3.0` | `6` | `10` | `1,024` | `96 B`（`16B` 境界） | `24` |
| `116` | `TXQ_T3.5` | `3.5` | `7` | `9` | `512` | `112 B`（`16B` 境界） | `28` |
| `117` | `TXQ_T4.0` | `4.0` | `8` | `8` | `256` | `128 B`（`16B` 境界） | `32` |

- **無位相 1-IMAD `IH4` ペアデコーダ（`[-30..+30]`、厳密中心 `30`、$\sigma = \sqrt{85} \approx 9.2195$、AVX2 `vpmaddubsw` 安全）**:
  ```c
  uint32_t h  = (cw16 & 0xFFFFu) * 0x9E3779B1u;
  uint32_t a  = h - 15u * ((h >> 4) & 0x0F0F0F0Fu);   // [0..30] の 4 バイト
  uint32_t p  = a + (a >> 16);                        // byte0, byte1 が [0..60]
  uint32_t u4 = byte_perm(p0, p1, 0x5410u);           // [0..60] の u8 x 4
  uint32_t s4 = (u4 + 0x62626262u) ^ 0x80808080u;     // [-30..+30] の対称 int8 x 4、0 xsum!
  ```
- **フル・アバランシェ（Full-Avalanche）テールバイティング環状ビット順（状態オーバーヘッド `0.000 bpw`）**:
  - 各 `[16×16]` タイルは `128` 重みペア（`j = 0..127`、行優先）で構成されます。シンボル `syms[j]`（`kS` ビット）は `128 * kS` ビット環のオフセット `(127 - j) * kS`（`N_WORDS = 4 * kS` 個の `uint32_t` 語）に格納されます。
  - これによりエッジ符号語 `cw[j] = (prev_state << kS) | syms[j]` は最新 `syms[j]` を**最下位 `kS` ビット**に配置し、`cw * 0x9E3779B1u` の全 32 ビットへ桁上げが完全波及します。
  - 1 回の 32 ビットファネルシフト `bits = ring32((126 - j) * kS)` で連続 2 符号語を分岐なしで同時抽出します（`cw[j] = (bits >> kS) & 0xFFFFu`、`cw[j+1] = bits & 0xFFFFu`）。
- **1D `R_128` 行正規化ジオメトリ（2D 出力アダマールゼロ）**:
  - 重みは入力次元 `K` のみへ回転（`1D R_128`）し、出力行単位のスケール（`RowF32`、`K=4096` で `+0.008 bpw`）で正規化します。
  - 隣接する 2 つの `[16×16]` タイルがそのまま 1 つの `[16×32]` `mma.m16n8k32.s8.s8` A オペランドスーパータイルを構成し、ワープレジスタ内で直接デコードされます（`include/xq/txq_kernels.cuh`、重み SMEM `0 B`、スピル `0 B`）。

---

## 6. 正規直交ウォルシュ・アダマール基底（`R_64`, `R_128`, `R_256`）

ブロック長 $N \in \{64, 128, 256\}$ に対し $\tilde{w} = \frac{1}{\sqrt{N}} H_N (s_N \odot w)$、$w = s_N \odot (\frac{1}{\sqrt{N}} H_N \tilde{w})$:
- `S64  = {0xD4B26E19u, 0x71E8A34Du}`（`1/sqrt(64) = 0.125f` 厳密）
- `S128 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u}`
- `S256 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u, 0x5A3C9E61u, 0xC61D4B8Au, 0x93E7205Cu, 0x38A5F147u}`（`1/sqrt(256) = 0.0625f` 厳密）

---

## 7. `BXQ v1.3` マイクロスケーリング浮動小数点フォーマット＆実シリコン・ディスパッチ方針

1. **`BXQ-MXFP4`（`id = 39`、`32` 要素 = `17 B` = `4.250 bpw`）**:
   - `[1 B UE8M0 共有 2 のべき乗スケール (exp + 127)] + [16 B パック FP4 E2M1 ニブル]` — 標準 `GGML_TYPE_MXFP4` スプリットハーフ・ニブル順（`i = 0..15` に対し `byte[1 + i] = lo(elem[i]) | (hi(elem[i + 16]) << 4)`）。
   - 曲率重み付き **`H-MultiScale`（`de ∈ {0, -1, -2}`、`+0 B`、`encode_block_mxfp4_hmultiscale` / `xq_encode_bxq_mxfp4_cuda`）** および任意 2-Term 残差（`quant_block_mxfp4_twoterm`）でエンコード；第 2 層 **`MXFP4-SP`** `[8×32] = 136 B`（`8 B` スケール + `128 B` ニブル、`pack_bxq_mxfp4_sp`）。
   - `B200`（`sm_100a`）では `MXFP4` が `NVFP4` 比で TDP 余裕による高いブーストクロック（`+97 MHz`）を維持し、`B300`（`sm_103a`）ではネイティブ `Ultra K=96`（`k_size=1<<31`）をディスパッチします。
2. **`BXQ-FP4`（`id = 40`、`64` 要素 = `36 B` = `4.500 bpw`）**:
   - `[4 B UE4M3 ブロックスケール（16 要素ごと 1 B）] + [32 B パック FP4 E2M1 ニブル]` + テンソル単位 FP32 `scale2`。
   - 無回転曲率重み付き **`H-MultiScale`（`divs = {6.0, 4.0, 5.0, 3.0, 2.5}`、`+0 B`）** でエンコード；第 2 層 **`NVFP4-SP`** `[8×64] = 288 B`（`32 B` スケール + `256 B` コード）。
   - **2-Term 残差 `W4A4`**: 同一 `scale2` を共有する 2 つの `36 B` 項で活性 $A \approx s_2 (Q_1 S_1 + Q_2 S_2)$ を表現し、重みの読み出しを 1 回に抑えます。
   - **Blackwell Ultra `sm_103a`（`B300`）**: ネイティブ `Ultra K=96`（`k_size=1<<31`）`NVFP4`/`MXFP4` Tensor Core 命令と `2×` `MUFU.EX2`（SMEM 上限 `227 KiB`）をディスパッチします。
3. **`BXQ-FP6`（`id = 71`、`MXFP6-E2M3`、`32` 要素 = `25 B` = `6.250 bpw`）**:
   - `[1 B UE8M0 2 のべき乗スケール] + [24 B 高密度パック 6 ビット E2M3 コード]`（リトルエンディアン 3 バイト `w24` あたり 4 コード、パディングゼロ、最大値 `7.5`）。
   - 第 2 層 **`MXFP6-SP`** `[8×32] = 200 B`（`8 B` スケール + `192 B` コード）。
   - **コンシューマ `sm_120a` ヒューズ保護**: Blackwell データセンター（`sm_100a`/`sm_103a`）およびワークステーション（`RTX PRO 6000..4000`）では `1.00×` フルレート動作ですが、コンシューマ GeForce `sm_120a` では `0.50×` に制限されるため、`>= 6 bpw` を自動でフルレート `MXFP8` へルーティングします。
4. **`BXQ-FP8`（`id = 70`、`MXFP8`、`32` 要素 = `33 B` = `8.250 bpw`）**: `[1 B UE8M0] + [32 B E4M3FN]`。
   - コンシューマ GeForce `sm_120a`（`RTX 5090..5060`）では、ブロックスケール `MXFP8`（`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...f32.e4m3.e4m3.f32.ue8m0`）が厳密な FP32 累積を保ったまま **`1.00×` フルレート（通常 `FP8 accF32` 比 `2.00×` 高速）** で動作します（`sm_120a` の SMEM 上限 `99 KiB`）。

---

## 8. `XQ-KV v2` オンライン平均中心化・非対称 KV キャッシュ（`head_dim = 128` および `256`）

- **オンラインヘッド別平均中心化（`RunningHeadMean128`、`+0 B/トークン`）**: ヘッドごとにストリーミング Welford 平均 $\mu_K, \mu_V \in \mathbb{R}^{128}$ を追跡（`+0 B/トークン`）し、回転・量子化前に巨大な DC チャネルバイアスを除去してクエリヘッドあたり 1 回のみスカラー $q \cdot \mu_K$ を厳密加算します。
- **`head_dim = 128` 平均中心化回転 Group-32 INT4（`80 B`、FP16 `256 B` 比 `-68.8%`）**: 正規直交 $R_{128}(k - \mu_K)$ 後に `4 × 32` 要素非対称 4 ビットグループ（`16 B` FP16 スケール/最小値 + `64 B` パックニブル；`encode_key_head128_k4_rot_centered` / v1 `encode_key_head128_k4_rot`）。
- **`head_dim = 128` 平均中心化球面 Lloyd-Max + 1-bit QJL Key（`2/3/4-bit`: `52 B / 68 B / 84 B`）**: $R_{128}(k - \mu_K)$ の正規化座標を厳密な $\text{Beta}((d-1)/2, (d-1)/2)$ 球面 Lloyd-Max テーブル（`sphere_lloyd_centroid` / `kSphereLloyd{2,3,4}`: `32/48/64 B` パックコード）で量子化し、`20 B`（`5 × u32`）の QJL+メタデータトレイラ（`qjl5[0..3]` = `16 B` 1-bit Rademacher 符号、`qjl5[4]` = 下位 16b `FP16 unit_scale` | 上位 16b `FP16 residual_scale` $\sqrt{\pi / 256}\|r\|_2$；合計 `32/48/64 + 20 = 52/68/84 B`、`encode_key_head128_tq_qjl_centered`）を付与します。
- **`head_dim = 128` 平均中心化球面 Lloyd-Max Value（`2/3/4-bit`: `34 B / 50 B / 66 B`）**: $R_{128}(v - \mu_V)$ を量子化（`encode_val_head128_centered`）し、FlashAttention の単一最終逆変換恒等式（`decode_val_head128_centered_rot`: 全トークンの回転 Value を累積後にエピローグで $R_{128}^{-1}$ + $\mu_V$ を 1 回適用）に対応します。
- **`head_dim = 128` & `256` 不偏 `NVFP4 + QJL`（`92 B` / `180 B`）**: 正規直交 $H_{128}$/$H_{256}$ + `NVFP4`（`16` 要素 `UE4M3`）+ 1-bit Rademacher QJL 残差（`encode_key_head128_nvfp4_qjl`、`encode_key_head256_nvfp4_qjl`）。
- Query `Q` は常に厳密 FP32/FP16 を維持します（`Q` の二重量子化を禁止）。

---

## 9. `XQ-Forge v4.0` キャリブレーション・`+0 B` 近接ヒーリング・`PV-XQ v4` および旧 `VTQ 1.0` 互換性

- **`XQ-Forge v4.0` ステージ 0 — ゼロコスト等変 SwiGLU 外れ値スケーリング（`xq.forge.transforms`、`+0 B`、ランタイム `0` FLOP）**:
  - `RMSNorm` 重み吸収を一切行わず（残差ストリーム外れ値が `128` 列回転ブロック全体へ拡散するのを回避）、外れ値 FFN 中間チャネル（`rms > threshold * median`、既定 `alpha=0.35, threshold=8.0, max_scale=3.5`）のみを厳密な SwiGLU 等変式 `W_up' = W_up / s[:, None]`、`W_down' = W_down * s[None, :]` でスケーリングします。
- **`XQ-Forge v4.0` ステージ 1 — `Beam-32 / Lookahead-6` GPU 因果 LDLQ + 厳密単調全ヘシアン BCD（`xq_forge_v4_block128_cuda`、`xq.forge.bcd`、`xq_encode_txq_w16_fisher_cuda`）**:
  - 対角ヘシアンエネルギー降順にブロック（`TXQ` は `block_size=16`、`VXQ`/`ATXQ` は `block_size=128`、Block-ActOrder）を並べ替え、不変逆コレスキー因子（`reverse_cholesky_ldlq_factors`）とフルランク・キャリブレーション（`N / K >= 10×`）で厳密シューア補元ブロック LDLQ および非対称 GPTAQ 層間ドリフト補償（`asym_alpha = 0.25`）を実行します。
  - 各 `128` 列ブロック（`VXQ`/`ATXQ`）内では `k_xq_block128_causal_ldlq_v4` が全 32 レーンワープ常駐 `Beam-32 / Lookahead-6` + レーンあたり Top-3 ワープバイトニック併合（`0 B` スピル、`~6.4–6.9 KiB` SMEM）と任意初期精密スケール `d_init_sc` を実行した後、増分厳密全ヘシアンブロック座標降下（`RH = (W_star - Q_cur) @ H_bcd`、`VXQ`/`ATXQ` は `block_rows=1`、`TXQ` `[16×16]` タイルは `block_rows=16` で原子的に単調採択）および `+0 B` 連立ブロックスケール再求解（`heal_block_scales_joint_hessian`）または閉形式行スケール求解（`heal_row_scales_hessian`）で仕上げます。
  - **144 ブロック・エンジン融合混合ビット割当器（`build_144_engine_fused_groups`）**: VRAM 常駐層で `{attn_output}` と `{ffn_down}` を分離し、層あたり 4 独立グループ（`{QKV}`、`{Wo}`、`{Gate+Up}`、`{Down}` × `L` 層 = 36 層で `144` グループ）として割り当てつつ、追加カーネル起動 `0` 回で 100% 融合 GPU ディスパッチ（`attn_homog`・`ffn_homog_gated`）を保持します。
- **`XQ-Forge v4.0` ステージ 2 — `+0 B` 近接（Proximal）E2E Forward-KL ヒーリング + 厳密 2 次ガウス・ニュートン信頼領域 `PV-XQ v4`（`xq.forge.e2e_heal`、`xq.forge.pv_xq`）**:
  - 既存スケール・RMSNorm ゲインを無次元乗算ゲイン（`scale_eff = scale0 * clamp(g, 0.5, 1.5)`）、全語彙 Top-K + 残余テール Forward-KL（`KL(P_T || P_S)`）、近接 L2 アンカー（`prox_lambda = 5e-3`）で最適化した後、**`PV-XQ v4`** でトークン平均損失 $\mathcal{L} = \frac{1}{N_{\text{tok}}}\sum_{t=1}^{N_{\text{tok}}}\ell_t$（トークン別出力勾配 $u_t = \partial\ell_t/\partial y_t$、平均損失逆伝播勾配 $g_{y,t} = \frac{1}{N_{\text{tok}}} u_t = \partial\mathcal{L}/\partial y_t$、平均重み勾配 $g_W = \frac{1}{N_{\text{tok}}}\sum_t u_t x_{\text{rot},t}^\top$）に対する $N_{\text{tok}}$-不変ガウス・ニュートン対角曲率 $H_{ij} = \mathbb{E}[u_i^2]\,\mathbb{E}[x_{\text{rot},j}^2] = (\sum_t g_{y,t,i}^2)(\sum_t x_{\text{rot},t,j}^2)$（ヒーリング近傍では True-Fisher `F_out` ガイダンス併用）に基づく減衰自然ニュートン離散再エンコード（`VXQ [1,128]` および `TXQ [16,16]`）、全体受容上限付き厳密 2 次信頼領域ゲート $\langle g_W, \Delta W \rangle + \frac{\gamma}{2}\sum H_{ij}\Delta W_{ij}^2 < 0$（$\gamma = 1.5$）、さらに PV 後スケール/ノルム微調整を実行します — **追加ワイヤバイト `+0 B`、追加ランタイム FLOP `0`**。
- **ビット厳密一致の `TXQ v1` CUDA デコード経路（`include/xq/txq.h` & `txq_kernels.cuh`）**:
  - CUDA 経路では `decode_4wt_u8` が `PRMT` 先行バイト並べ替え（`__byte_perm(a0, a1, 0x5410u) + __byte_perm(a0, a1, 0x7632u)`、桁上がりゼロで `[0..60]` を厳密計算）を行い、`decode_4wt_s8` が対称符号付き `int8` `[-30..+30]` へ変換します。本リポジトリのリファレンスカーネル（`include/xq/txq_kernels.cuh`）は符号付き `__dp4a(int, int, ...)`（4 ワープ縮約、`sum_a` 補正不要）および `mma.m16n8k32.s8.s8` を実行し、下流ランタイム（`CUDAXceed` 等）は代替として `decode_4wt_u8` を符号なし重み `dp4a.u32.s32` とブロックあたり 1 回の `30 · sum_a` バイアス補償（`W=8/SK=3`）へ直結でき、規範 `[-30..+30]` 仕様とビット完全一致を保ちます。
- **旧 `VTQ 1.0`（`VXQ v1`）互換性**: ヘッダ `include/vtq/vtq.h` は `include/xq/vxq_v1.h` へ転送され、`VTQ 1.0`（`GGUF Types 64..69`、4 状態 `CCE8`、`R_64` 二重ブロック WHT、`Quadpair` スウィズル）との 100% バイナリ・API 後方互換性を維持します。
