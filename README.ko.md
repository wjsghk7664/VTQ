# XQ (Xceed Quantization) v4.0

[English](README.md) | **한국어** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

**NVIDIA GPU(`sm_70` – `sm_120a` / `sm_103a`) 및 AVX2 / AVX-VNNI / AVX-512 CPU를 위한 아키텍처 특화 양자화 스위트.**

규범 이진·수학 명세서(v2.2 / v3.0과 100% 와이어 호환): [`FORMAT.ko.md`](FORMAT.ko.md) ([English](FORMAT.md) · [简体中文](FORMAT.zh-CN.md) · [日本語](FORMAT.ja.md))

---

## 1. 설계 철학

모든 GPU 마이크로아키텍처는 HBM/GDDR 대역폭, INT32 대 FP32 ALU 발행 비율, 텐서 코어 입력 포맷(`FP16`, `INT8`, `FP8`, `NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`), SMEM 상한(`64–227 KiB`), 소비자 `accF32` 퓨즈 제한에서 서로 다른 물리 병목을 가집니다. **XQ v4.0**(v2.2 / v3.0과 100% 와이어 호환)은 **0-LUT 대수 트렐리스 코어**, **`XQ-Forge v4.0`**, **네이티브 `BXQ-MXFP4` (`id=39`)**, **평균 중심 구면 `XQ-KV v2`**, **40-GPU 실리콘 아틀라스 디스패처**, 이식형 **`xq_manifest.json`** 기술자 위에 **아키텍처별 전용 와이어·커널 패밀리**를 분리 설계합니다:

- **초경량 0-`rotr` 대수 트렐리스 코어 (`VXQ v2.1` & `ATXQ v2`, `3.5–6.0 bpw` 주력)**:
  - `Q2` (`1-IMAD`): `A = x * K0(phase); cv = A - 15 * ((A >> 4) & 0x0F0F0F0F)` → `[0..30]`, 정확한 정수 중심 `15`, **`1.25 op/wt`** (`0.75 INT32 op/wt`).
  - `Q4` (`2-IMAD` Irwin-Hall): `qA + qB` → `[0..60]`, 정확한 정수 중심 `30`, 가우시안형 꼬리(`3.19σ`, 첨도 `2.68`), **`~2.70 op/wt`**.
  - 13개 전 티어에서 **정확한 정수 `center_u8` (`0.00000` 소수 잔차)** 달성 → Volta `0x6000` (`m8n8k4`) 및 Blackwell `0x4C00` (`FP16`) 직결 HMMA에서 **`xsum` 0회**, **가중치 SMEM `0 B`**, **LUT 0개**.
  - 동일한 비트스트림 위에서 **이중 모드 `u8` / 대칭 `s8`** 동시 지원: `(q_u8 + splat(s8_bias)) ^ 0x80808080`로 `xsum` 없는 `[-center_u8, +center_u8]` `int8`을 복원해 모든 소비자 GeForce 및 DC/WS GPU에서 **`1.00×` 무제한 INT8 IMMA**를 구동합니다.
  - **AVX2 `vpmaddubsw` 안전성**: **11/13 티어**(`T0.5`–`T5.0` 및 `T4.0-Fast`)에서 `max_u8 <= 128` (`2 × 88 × 127 = 22,352 < 32,767`, `i16` 포화 0건).
- **초저비트 에지 인덱싱 `W=16` 순수-INT8 트렐리스 (`TXQ v1`, `1.5–4.0 bpw`, GGUF ID `112..117`)**:
  - **무위상 `1-IMAD` `IH4` 페어 디코더** (`[-30..+30]`, 정확 중심 `30`, `0` LUT, `0` `rotr`, `0` FP16 ALU, AVX2 `vpmaddubsw` 안전)를 `[16×16]` 타일(`48..128 B`, 항상 `16B` 정렬) 및 풀-애벌랜치 원형 테일바이팅(`0.000 bpw` 상태 오버헤드)에 결합했습니다.
  - **1D `R_128` 행 정규화 기하 (2D 출력 아다마르 0회!)**: 런타임 출력 아다마르 오버헤드를 완전히 제거했으며, 인접한 두 `[16×16]` 타일이 정확히 하나의 `[16×32]` `mma.m16n8k32.s8.s8` A-피연산자 슈퍼타일을 이루어 워프 레지스터에서 직접 디코딩됩니다(`include/xq/txq_kernels.cuh`, 가중치 SMEM `0 B`, `0 B` 스필).
- **오픈-스타트 워프-체인 128-원소(32-스텝) 스트림**:
  - 각 128-원소 `VXQ`/`ATXQ` 블록을 4개 쿼터(`q = 0..3`, 레인당 8스텝 = 32가중치)로 분할합니다. 각 GPU 레인은 자기 쿼터만 로드(`1× LDG.64/128`)하고 **단 1회 `__shfl_sync`**(`0.03 op/wt`, `q == 0`은 `0` 마스킹)로 `prev_tail`을 수신해 가중치 SMEM `0 B`·와이어 `+0 B`로 완전한 32스텝 품질을 유지합니다.
- **40-GPU 실리콘 아틀라스 디스패치 (`AXQ v1` / `HXQ v2` / `BXQ v1.2`)**:
  - **소비자 `sm_120a` (`RTX 5090..5060`) `MXFP8` `2.00×` 공짜 가속 & `FP6` 가드**: 블록 스케일 `MXFP8` (`UE8M0`, `accF32`)을 `1.00×` 무제한 속도(일반 `FP8 accF32` 대비 `2.00×`)로 활용하며, 워크스테이션(`RTX PRO 6000..4000`)/DC에서 `1.00×`인 `MXFP6-E2M3`가 소비자 GeForce에서 `0.50×`로 제한되는 퓨즈를 자동 가드합니다.
  - **Blackwell Ultra `sm_103a` (`B300`)**: 네이티브 `Ultra K=96` `NVFP4`/`MXFP4` (`1.50×` 처리량) 및 `2×` `MUFU.EX2` (`227 KiB` SMEM vs. `sm_120a` `99 KiB`)를 자동 디스패치합니다.
  - **4세대 소비자 `accF32` `0.50×` 퓨즈 인지 (`sm_75`/`86`/`89`/`120a`)**: Sub-4/4비트 디코드를 무제한 `1.00×` `INT8 IMMA`(`ATXQ`/`TXQ`)로, Ada 소비자 `FP8` 프리필을 `accF16` (`2.00×`)으로 라우팅합니다.
  - **Hopper `sm_90a` (`H100` `50 MiB` L2 / `H200` `60 MiB` L2)**: `WGMMA_FP8` 및 레지스터 상주 `WGMMA_FP16_accF32_RS`(`H200` `4.8 TB/s` ALU 상한용 `T4.0-Fast` `Q2`)를 디스패치합니다.
- **무편향·평균 중심 구면 KV-캐시 양자화 (`XQ-KV` / `XQ-KV v2`)**:
  - `head_dim = 128`: 스트리밍 회전 Group-32 INT4 Key (`R_128`, **`80 B`** vs. `256 B` FP16 = **`-68.8%` KV VRAM**) 및 **`XQ-KV v2`** 온라인 헤드별 평균 중심 구면 Lloyd-Max `2/3/4-bit` Key/Value (`RunningHeadMean128`, `k4_rot_centered` `80 B`, `tq_qjl_centered` `52/68/84 B`, `val_centered` `34/50/66 B`, FlashAttention 단일 최종 역변환 항등식) + 무편향 `H_128` + `NVFP4` + `1-bit` 라데마허 QJL Key (`92 B`).
  - `head_dim = 256`: 직교 `H_256` 아다마르 회전 + `NVFP4` (`16`-원소 `UE4M3`) + `1-bit` 라데마허 QJL 잔차 (`180 B`), Query는 항상 무손실 `FP32`/`FP16` 유지.
- **네이티브 Blackwell 마이크로 스케일링 (`BXQ v1.3`, `GGUF 39/40/70/71`)**:
  - 정규 분할-반부 니블 패킹(`i = 0..15`에 대해 `byte[1+i] = lo(elem[i]) | (hi(elem[i+16]) << 4)`), `[8×32]=136 B` SP 타일, `H-MultiScale de ∈ {0,-1,-2}`, 2-항 잔차 인코딩을 적용한 네이티브 **`BXQ-MXFP4` (`id=39`, `17 B/32 = 4.250 bpw`)**를 `BXQ-NVFP4` (`id=40`), `BXQ-MXFP8` (`id=70`, 소비자 `sm_120a` `2.00×`), `BXQ-MXFP6-E2M3` (`id=71`)과 함께 제공합니다.
- **공통 캘리브레이션·힐링 엔진 (`XQ-Forge v4.0`, 와이어 오버헤드 `+0 B`)**:
  - **Beam-32 / Lookahead-6 워프-바이토닉 CUDA 인코더**(`xq_forge_v4_block128_cuda`, 전 13티어 `0 B` 스필): 활성 빔 폭을 `16 → 32`로 2배 확장하고 레인당 Top-3 워프-바이토닉 병합 및 선택적 `d_init_sc` 스케일 웜스타트를 지원합니다.
  - **정확 단조 전-헤시안 블록 좌표 하강법 (`bcd.py`)**: `VXQ`(`Blk128F16`) 및 `TXQ`(`[16×16]` 타일) 모두에서 정확한 슈어 보수 잔차 추적 `RH = (W_star - Q_cur) @ H`로 단조 오차 감소를 보장합니다.
  - **144-블록 엔진 융합 혼합 비트 할당기 (`build_144_engine_fused_groups`)**: `wo`와 `ffn_down`을 `{QKV}`·`{Gate+Up}` 패킹 그룹에서 디커플링해 VRAM 상주 레이어에서 추가 커널 런치 `0`회로 `144`개 독립 그룹을 할당(`min_tier=T2.0`, `T1.5` 제로)합니다.
  - **피셔 가중 `W=16` 비터비 CUDA 인코더**(`xq_encode_txq_w16_fisher_cuda`), **Proximal-앵커 E2E Forward-KL 힐링**(`240`스텝, `prox_lambda=5e-3`, v2.2 대비 0%-overlap OOD-AVG KL **`-60.7%`~`-66.1%`** 감축), True-Fisher 가이드 및 전역 수락 상한을 갖춘 **`PV-XQ v4` 2차 신뢰영역 게이트 (`pv_xq.py`)**, 그리고 **SwiGLU 등변 `TopOut` 변환 (`transforms.py`)**(블록 비스케일/FP4 포맷 권장)을 제공합니다.
- **100% 레거시 호환성 (`VXQ v1` / `VTQ 1.0`)**:
  - `include/vtq/vtq.h`, `python/vtq_codec.py`, `libvtq_enc.so`로 기존 `VTQ 1.0` (`GGUF 64..69`) 아티팩트와 비트 단위 완전 호환을 유지합니다.

---

## 2. 아키텍처별 코덱 매트릭스

| 코덱 패밀리 | 대상 실리콘 | GGUF / XQ ID | 타일 레이아웃 및 실행 경로 | 스케일 모드 |
|---|---|---|---|---|
| **`VXQ v2.1`** | Volta (`sm_70`: V100 / Titan V) | `80..92` | `[8×128]` Quadpair → `0x6000` 직결 `FP16` HMMA (`m8n8k4`, 가중치 SMEM `0 B`, `xsum` 0) | `RowF32` / `Blk128F16` |
| **`VXQ v1` (`VTQ 1.0`)** | Volta (`sm_70` 레거시) | `64..69` | 레거시 `[8×128]` Quadpair `VTQ_T2..VTQ_T5` (`+0.125 bpw` FP16 스케일) | `Blk128F16` |
| **`ATXQ v2`** | Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90a`), Blackwell Sub-4 (`sm_120a`), x86 AVX2 / VNNI | `96..108` | `[8×128]` `AdaPair-S8` → 이중 모드 `u8` (`vpmaddubsw`) / 대칭 `s8` (`1.00×` `mma.s8`, `xsum` 0) | `RowF32` / `Blk128F16` |
| **`TXQ v1`** | 전 GPU (`sm_70`–`sm_120a`) 및 CPU (`1.5..3.0 bpw` 주력) | `112..117` | `[16×16]` 1D `R_128` (`0` OutHad) → `[16×32]` 순수-`INT8` `IH4` (`0` FP16 ALU, `1.00×` `dp4a`/`mma.s8`) | `RowF32` (`+0.008 bpw`) |
| **`AXQ v1`** | Ada Lovelace (`sm_89`: RTX 4090 / 6000 Ada / L40S) | `ATXQ`/`TXQ` + `FP8` 정책 | 듀얼-8: `ATXQ`/`TXQ` 디코드 + 소비자 `FP8 accF16` (`2.00×`) / DC-WS `FP8 accF32` 프리필 | `RowF32` / `Blk128F16` |
| **`HXQ v2`** | Hopper (`sm_90a`: H100 `50 MiB` L2 / H200 `60 MiB` L2) | `ATXQ` + `FP8` 정책 | `WGMMA_FP8` & `WGMMA_FP16_accF32_RS`; H200 `4.8 TB/s`용 `T4.0-Fast` (`Q2`) 자동 선택 | `RowF32` / `Blk128F16` |
| **`BXQ v1.3`** | Blackwell (`sm_100a` B200, `sm_103a` B300 Ultra, `sm_120a` PRO/50xx) | `39` (`MXFP4`), `40` (`NVFP4`), `70` (`MXFP8`), `71` (`MXFP6`) | 네이티브 `MXFP4` (`id=39` 분할-반부, `17 B/32`), `NVFP4` (`sm_103a` `K=96`), `MXFP6-E2M3` (DC/WS `1.00×`), `MXFP8` (소비자 `2.00×` `accF32`) | `UE4M3` / `UE8M0` |
| **`XQ-KV v2`** | 전 GPU 및 CPU 대상 | `34..84 B` (`128-dim`), `180 B` (`256-dim`) | 평균 중심 구면 Lloyd-Max `2/3/4-bit` (`k4_rot_centered` `80 B`, `tq_qjl_centered` `52/68/84 B`, `val_centered` `34/50/66 B`); `H_256` + `NVFP4` + QJL (`180 B`) | `FP16` / `UE4M3` + `FP32` |

---

## 3. 규범 트렐리스 표 및 실제 실리콘 검증 결과

### 3.1 `VXQ v2.1` & `ATXQ v2` 13-티어 표 (`V100 sm_70` & `RTX 3060 sm_86`, 오차 `0.0e+00`, 스필 `0`)

| 티어 | VXQ / ATXQ ID | 명목 `bpw` | 코어 | `L` / `kS_c` / `f` | `sc` / `Δ` | `center_u8` / `max_u8` | AVX2 `vpmaddubsw` 안전 | `VXQ v2.1` 가우시안 SQNR (V100, `R_128`) | `ATXQ v2` 가우시안 SQNR (V100, `R_128`) | 자사 `VXQ v1` (`VTQ 1.0`, V100) 대비 |
|---|---:|---:|---|---|---|---:|:---:|---:|---:|---:|
| **`T0.5`** | `80` / `96` | `0.5` | `Q2` | `16` / `2` / `0` | `1` / `0` | `15` / `30` | 예 | `2.23 dB` | `2.23 dB` | — |
| **`T1.0`** | `81` / `97` | `1.0` | `Q2` | `32` / `4` / `0` | `1` / `0` | `15` / `30` | 예 | `5.03 dB` | `5.03 dB` | — |
| **`T1.5`** | `82` / `98` | `1.5` | `Q2` | `24` / `6` / `0` | `1` / `0` | `15` / `30` | 예 | `8.07 dB` | `8.04 dB` | — |
| **`T2.0`** | `83` / `99` | `2.0` | `Q2` | `32` / `8` / `0` | `1` / `0` | `15` / `30` | 예 | `10.94 dB` | `10.94 dB` | `+0.73 dB` (`10.21 dB`) |
| **`T2.5`** | `84` / `100` | `2.5` | `Q2` | `24` / `6` / `1` | `1` / `6` | `18` / `36` | 예 | `13.83 dB` | `13.83 dB` | `+1.02 dB` (`12.81 dB`) |
| **`T3.0`** | `85` / `101` | `3.0` | `Q4` | `32` / `8` / `1` | `1` / `8` | `34` / `68` | 예 | `16.65 dB` | `16.62 dB` | `+0.48 dB` (`16.17 dB`) |
| **`T3.5`** | `86` / `102` | `3.5` | `Q2` | `24` / `6` / `2` | `1` / `4` | `21` / `42` | 예 | `19.86 dB` | `19.86 dB` | `+0.94 dB` (`18.92 dB`) |
| **`T4.0`** | `87` / `103` | `4.0` | `Q4` | `32` / `8` / `2` | `1` / `4` | `36` / `72` | 예 | `22.67 dB` | `22.70 dB` | `+0.36 dB` (`22.31 dB`) |
| **`T4.5`** | `88` / `104` | `4.5` | `Q4` | `24` / `6` / `3` | `1` / `4` | `44` / `88` | 예 | `25.64 dB` | `25.68 dB` | — |
| **`T5.0`** | `89` / `105` | `5.0` | `Q4` | `32` / `8` / `3` | `1` / `4` | `44` / `88` | 예 | `28.79 dB` | `28.82 dB` | `+0.43 dB` (`28.36 dB`) |
| **`T5.5`** | `90` / `106` | `5.5` | `Q2` | `24` / `6` / `4` | `3` / `4` | `75` / `150` | `i16` 경로* | `31.76 dB` | `31.78 dB` | — |
| **`T6.0`** | `91` / `107` | `6.0` | `Q4` | `32` / `8` / `4` | `3` / `4` | `120` / `240` | `i16` 경로* | `34.77 dB` | `34.81 dB` | — |
| **`T4.0-Fast`** | `92` / `108` | `4.0` | `Q2` | `32` / `8` / `2` | `1` / `4` | `21` / `42` | 예 | `22.93 dB` | `22.96 dB` | `+0.62 dB` (`22.31 dB`) |

### 3.2 `TXQ v1` 6-티어 표 (`W=16` 풀-애벌랜치 링, `V100` & `RTX 3060`, `ring/dp4a/imma = 0.0e+00`, 스필 `0`)

| 티어 | GGUF ID | 명목 `bpw` | `kS` / `S` | 타일 크기 (`[16×16]`) | `V100` 가우시안 SQNR (`262K` wts) | `RTX 3060` `xq_enc_test` SQNR (`32K` wts) | 링 / `dp4a` / `IMMA` 패리티 |
|---|---:|---:|---|---:|---:|---:|:---:|
| **`TXQ_T1.5`** | `112` | `1.5` | `3` / `8,192` | `48 B` | `8.40 dB` | `8.41 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.0`** | `113` | `2.0` | `4` / `4,096` | `64 B` | `11.47 dB` | `11.32 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T2.5`** | `114` | `2.5` | `5` / `2,048` | `80 B` | `14.41 dB` | `14.28 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.0`** | `115` | `3.0` | `6` / `1,024` | `96 B` | `17.36 dB` | `17.24 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T3.5`** | `116` | `3.5` | `7` / `512` | `112 B` | `20.26 dB` | `20.13 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |
| **`TXQ_T4.0`** | `117` | `4.0` | `8` / `256` | `128 B` | `23.01 dB` | `22.94 dB` | `0.0e+00` / `0.0e+00` / `0.0e+00` |

> *\*`T5.5` 및 `T6.0`은 전 GPU(`sm_70`–`sm_120a`), AVX-VNNI, AVX-512 VNNI에서 정속 동작하며 구형 AVX2 전용 CPU만 `i16` 경로를 사용합니다. `TXQ` 6개 티어는 모두 `max_u8 = 60 <= 128`로 100% AVX2 안전합니다.*

### 실제 실리콘 커널 루프라인 및 9-아키텍처 SASS 감사

- **Volta `sm_70` (`Tesla V100-SXM2-16GB`, 순수 `uint4` HBM2 상한 = `889.4 GB/s`, `[12288×8192]` `RowF32`, 스필 `0 B`, 가중치 SMEM `0 B`)**:
  - `VXQ/ATXQ` `R=1` (`dp4a.s32`): `T2.0` **`741.0 GB/s`** (`83.3%`) · `T4.0-Fast` **`810.6 GB/s`** (`91.1%`) · `T6.0` **`827.8 GB/s`** (**`93.1%` HBM2**); `R=8/16` (`0x6000` HMMA): **`22.6–26.8 TFLOPS`**.
  - `TXQ v1` `R=1` (`dp4a.s32`, `0` OutHad): `TXQ_T2.0` **`0.071 ms` (`353.4 GB/s`)** · `TXQ_T3.0` **`0.094 ms` (`401.7 GB/s`)**.
- **Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, 순수 `uint4` GDDR6 상한 = `335.5 GB/s`, dense INT8 `IMMA` 상한 = `100.1 TOPS`, 스필 `0 B`, 오차 `0.0e+00`)**:
  - `ATXQ v2` (`[12288×8192]`): `R=1` `T4.0-Fast` **`310.4 GB/s`** (`92.7%` GDDR6); `R=8` IMMA `T4.0-Fast` **`323.5 GB/s`** (`96.4%`) · `T5.0` **`328.1 GB/s`** (`97.8%`); `R=256` `T4.0-Fast` **`55.7 TOPS`** · `T2.0` **`64.0 TOPS`**.
  - `TXQ v1` (`0` OutHad, `0` FP16 ALU, 가중치 SMEM `0 B`):
    - `[4096×4096]`: `TXQ_T2.0` `R=1` **`0.031 ms`**, `R=16` **`0.079 ms` (`6.8 TOPS`)**, `R=64` **`0.109 ms` (`19.7 TOPS`)**, `R=256` **`0.263 ms` (`32.6 TOPS`)**; `TXQ_T3.0` `R=1` **`0.042 ms`**, `R=64` **`0.104 ms` (`20.6 TOPS`)**, `R=256` **`0.317 ms` (`27.1 TOPS`)**.
    - `[12288×8192]`: `TXQ_T2.0` `R=1` **`0.148 ms` (`170.3 GB/s`)**, `R=64` **`38.4 TOPS`**, `R=256` **`43.4 TOPS`**; `TXQ_T3.0` `R=1` **`0.194 ms` (`194.5 GB/s`)**, `R=64` **`32.1 TOPS`**, `R=256` **`34.8 TOPS`**.
- **9-아키텍처 Cubin `0`-스필 & `nvdisasm` SASS 감사 (`nvcc 12.9 -O3`) + Windows MSVC `/W4 /WX`**:
  - **`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`** 전 9개 아키텍처 엔트리 커널(본 저장소의 부호형 레퍼런스 `include/xq/txq_kernels.cuh` 커널 및 하위 `CUDAXceed` `1d426dc` 런타임의 `PRMT` 우선 `decode_4wt_u8` + `dp4a.u32.s32` + `sum_a` `W=8/SK=3` 커널 포함, `40–57 regs`, `<= 8.5 KiB` SMEM) **`0 B` spill stores / `0 B` spill loads** 통과; Windows MSVC 2022 (`/W4 /WX`) + `nvcc 12.9 sm_86` (`CUDAXceed` `CX_MODEL_SCOPE=all`, `46/46`) **경고 `0`건 · 스필 `0`건** 통과.
  - 디코드 INT32 ALU 명령 수 (`nvdisasm`): `ATXQ T2.0` **`1.41–1.50 op/wt`**; `ATXQ T4.0-Fast` **`2.09–2.19 op/wt`**; `TXQ v1` (`32`가중치 → `int8x4`) **`4.56–4.59 op/wt` (`0` FP16 ops)**.

### 실제 36-레이어 `Qwen3-8B` 종단 WikiText-2 PPL 및 Forward-KL 검증

#### A. `XQ v2.2` + `XQ-Forge v2.2` (`seq = 2048`, 전체 `146`-청크 = 입력 `299,008` / 채점 `298,862` WikiText-2 Test 토큰, 완전 분리 `131,072` 캘리브레이션 토큰)

`Qwen3-8B-Q8_0.gguf` 기준(36레이어 252개 선형 행렬 전부 양자화, 내장 BPE 토크나이저; `wiki.test.raw` 원본 `299,078` 토큰을 비중복 `146 × 2048 = 299,008` 입력 토큰으로 분할하고 마지막 `70` 잔여 토큰은 제외했으며, PPL 및 전 어휘 Top-64+꼬리 Forward-KL 모두 `146 × 2047 = 298,862`개 다음 토큰 예측을 분모로 집계; 완전 분리 `wiki.train.raw` `64 × 2048 = 131,072` 토큰 = `K = 12,288` 대비 `10.67×` 풀랭크 캘리브레이션·힐링; `Q8_0` 교사 기준선 **`PPL = 9.7397`**):

| 구성 (`Qwen3-8B`) | 실효 `bpw` | GGUF 용량 | 스케일 모드 | Pre-Heal PPL | Pre-Heal Test KL | **Post `+0 B` Heal PPL** | **Post-Heal Test KL** | 힐링 스텝 (`skip=0`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`Q8_0` 교사 기준선** | `8.500` | `8.11 GiB` | `Blk32` | `9.7397` | `0.0000` | — | — | — |
| **`VXQ_T4.0-Fast`** (`Q2` 1-IMAD) | `4.125` | `4.574 GiB` | `Blk128F16` | **`9.8598`** (`+0.120`) | **`0.0162`** | **`9.6218`**\* | **`0.0170`** | `120` |
| **`VXQ_T3.5`** | `3.625` | `4.169 GiB` | `Blk128F16` | **`9.9761`** (`+0.236`) | **`0.0325`** | **`9.6068`**\* | **`0.0307`** | `150` |
| **`VXQ_T3.0`** | `3.125` | `3.765 GiB` | `Blk128F16` | **`10.1784`** (`+0.439`) | **`0.0625`** | **`9.7137`**\* | **`0.0546`** | `180` |
| **`TXQ_T3.0` (`1D-0OutHad`)** | **`3.008`** | **`3.669 GiB`** | `RowF32` | **`10.1843`** (`+0.445`) | **`0.0703`** | **`9.8376`** (`+0.098` / `+1.00%`) | **`0.0602`** (`-14.4%`) | `200` |
| **`TXQ_T2.5` (`1D-0OutHad`)** | **`2.508`** | **`3.265 GiB`** | `RowF32` | **`10.7298`** (`+0.990`) | **`0.1344`** | **`10.0698`** (`+0.330` / `+3.39%`) | **`0.1050`** (`-21.9%`) | `200` |
| **`VXQ_T2.0`** | **`2.125`** | **`2.957 GiB`** | `Blk128F16` | **`11.7020`** (`+1.962`) | **`0.2716`** | **`10.4818`** (`+0.742` / `+7.62%`) | **`0.1904`** (`-29.9%`) | `200` |
| **`TXQ_T2.0` (`1D-0OutHad`)** | **`2.008`** | **`2.861 GiB`** | `RowF32` | **`11.9490`** (`+2.209`) | **`0.2886`** | **`10.6359`** (`+0.896` / `+9.20%`) | **`0.1956`** (`-32.2%`) | `250` |
| `TXQ-2D` (2D 이중 하다마드 A/B) | `2.008` | — | `RowF32` | `11.8066` | `0.2646` | `10.6517` (`+0.912`) | `0.1939` | `250` |
| `TXQ_T2.0` RTN (어블레이션) | `2.008` | — | `RowF32` | `45.9511` | `1.7604` | `45.9511` (`+36.21`) | `1.7604` | `0` |

> *\*`VXQ` (`Blk128F16`, `54.26M` 블록별 FP16 스케일) 주석: 완전 분리 `wiki.train.raw`에서의 `+0 B` Forward-KL 힐링은 교사 충실도를 엄격히 개선(`Test KL` `T3.0` `0.0625 → 0.0546`, `T3.5` `0.0325 → 0.0307`)하는 동시에 `wiki.test.raw`에 소폭의 도메인 보정 효과를 부여해 Post-Heal PPL이 `Q8_0`(`9.7397`)을 소폭 하회할 수 있으므로 Pre-Heal PPL, Post-Heal PPL, Teacher Forward-KL을 모두 병기합니다. `2.008 bpw` 통제 `TXQ-1D` vs `TXQ-2D` A/B 결과 `+0 B` 힐링 후에는 `1D-0OutHad` (`10.6359`)가 `2D` (`10.6517`)를 품질·속도 모두에서 앞섭니다(1D `RowF32` 스케일이 물리 출력 뉴런에 1:1 매핑되며 런타임 출력 하다마드 비용 0).*

#### B. `BXQ` 네이티브 마이크로스케일링 & `XQ-KV` 캐시 (`Q8_0` 기준 **`PPL = 14.5128`**, `8K`–`16K` 캘리브레이션 토큰)

| 구성 | 실효 `bpw` | 모드 | WikiText-2 PPL | 평균 토큰 KLD (`Q8_0` 대비) | Top-1 일치율 |
|---|---:|---|---:|---:|---:|
| **`Q8_0` 기준선** | `8.500` | 기준선 | `14.5128` | `0.00000` | `100.00%` |
| **`VXQ v2.1 T5.0` / `T6.0`** | `5.125` / `6.125` | 데이터 프리 (`Blk128F16`) | `14.4811` / `14.5805` | `0.01967` / `0.00529` | `93.46%` / `96.83%` |
| **`BXQ-FP4` (`HMS5` / `+Real-H`)** | `4.500` | `+0 B` 5-분모 / `diag(H)` 가중 | `14.8915` / `14.9827` | `0.06254` / `0.05133` | `88.81%` / `89.91%` |
| **`BXQ-FP6-E2M3` (`+Real-H`)** | `6.250` | `diag(H)` 가중 (`+0 B`) | **`14.5366`** | **`0.00747`** | **`96.14%`** |
| **`XQ-KV` (`128-dim k4_rot`, `FP16 V` / `+V4`)** | `80 B K` | `Q8_0` 가중치 상 (`-68.8%` K VRAM, 권장) | **`14.5825`** / **`14.6170`** | **`0.02624`** / **`0.02828`** | **`93.27%`** / **`93.22%`** |
| **`XQ-KV` (`128-dim nvfp4_qjl`, `FP16 V`)** | `92 B K` | `Q8_0` 가중치 상 (`-64.1%` K VRAM) | `15.1675` | `0.08383` | `88.22%` |

#### C. CUDAXceed Dense 런타임 종단 실측 벤치마크 (`Qwen3-8B`, 100% Full-VRAM, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `--no-drafter`, Best-of-3)

- **Ampere `sm_86` (`NVIDIA GeForce RTX 3060 12GB`, 28 SMs, 2.25 MiB L2, GDDR6 `335 GB/s`, Windows 11 WDDM, MSVC 19.44 `/W4 /WX` + CUDA 12.9)**:

| 구성 (`Qwen3-8B`) | 용량 | `N=1` 디코드 (EN / KO) | `4K` / `16K` / `32K` 순수 프리필 (`vx-prefill`) | `C=16` 순수 디코드 (`agg`) |
|---|---:|---:|---:|---:|
| `VTQ_T4` (`Q8_0` 헤드, `22.31 dB`) | `4.57 GiB` | `41.44 tok/s` | `1,695.9 tok/s` (`4K`) | `261.03 tok/s` (`225.24`) |
| **`ATXQ_T4F`** (`Q8_0` 헤드, `22.91 dB`) | `4.57 GiB` | **`60.40 tok/s`** (`+45.8%`) | **`2,329.8 tok/s`** (`4K`, `+37.4%`) | **`292.14 tok/s`** (`257.46`) |
| **`ATXQ_T4F` Full** (`ATXQ_T4F` 헤드) | `3.94 GiB` | **`72.28 tok/s`** (matmul 대역 `~95%`) | `2,301.3 tok/s` (`4K`) | **`799.60 tok/s`** (`572.64`, `3.06×`) |
| **`TXQ_T3.0` Full** (`TXQ_T3` 헤드) | `3.27 GiB` | **`76.61 tok/s`** (`13.05 ms/tok`) | `2,294.6 tok/s` (`4K`) | **`757.02 tok/s`** (`549.64`) |
| **`TXQ_T3.0`** (`Q8_0` 헤드, `PRMT` `W=8/SK=3`) | `3.67 GiB` | **`69.16`** / **`69.38 tok/s`** (`+10.8%`) | **`2,067.6 / 1,472.9 / 1,051.5 tok/s`** | **`564.30 tok/s`** (`496.09`, `kv=int8 ctx=1024`) |
| **`TXQ_T2.0`** (`Q8_0` 헤드, `PRMT` `W=8/SK=3`) | `2.86 GiB` | **`75.03`** / **`75.24 tok/s`** (`+16.4%`) | **`2,126.0 / 1,592.1 / 1,065.5 tok/s`** | **`546.38 tok/s`** (`481.12`, `kv=int8 ctx=1024`) |

- **Volta `sm_70` (`Tesla V100-SXM2-16GB`, 80 SMs, 실측 HBM2 D2D `815 GB/s`, 동일 `Q8_0` 헤드 통제 비교 + Full 양자화 헤드 실측)**:

| 구성 (`Qwen3-8B`) | 용량 | `1×` 디코드 (EN / KO) | `2× NVLink TP=2` | `4K` / `16K` / `32K` 순수 프리필 | `C=16` 순수 디코드 (`agg`, `TTFT`) |
|---|---:|---:|---:|---:|---:|
| `Q8_0` 기준선 | `8.11 GiB` | `80.26 tok/s` | `119.63 tok/s` | `3,473.1 / 2,428.4 / 1,780.6 tok/s` | `249.82 tok/s` (`167.50`, `255.8 ms`) |
| **`VXQ_T4.0-Fast`** (`Q2` 1-IMAD) | `4.57 GiB` | **`127.20`** / `126.65` | **`166.22 tok/s`** | `3,591.0 / 2,485.9 / 1,804.7 tok/s` | **`881.45 tok/s`** (`774.65`, `21.1 ms`, `4.62×`) |
| **`VXQ_T3.5`** | `4.17 GiB` | **`117.09`** / `116.88` | **`153.44 tok/s`** | `3,571.8 / 2,487.7 / 1,810.2 tok/s` | **`853.74 tok/s`** (`753.69`, `21.1 ms`, `4.50×`) |
| **`VXQ_T3.0`** | `3.77 GiB` | **`120.42`** / `120.33` | **`175.86 tok/s`** | `3,571.4 / 2,486.1 / 1,809.4 tok/s` | **`851.18 tok/s`** (`751.71`, `21.1 ms`, `4.49×`) |
| **`VXQ_T2.0`** | `2.96 GiB` | **`150.50`** / `150.64` (`1.88×`) | **`207.66 tok/s`** (`1.74×`) | `3,593.4 / 2,487.9 / 1,803.9 tok/s` | **`932.66 tok/s`** (`814.31`, `21.0 ms`, **`4.86×`**) |
| **`TXQ_T3.0`** (`PRMT` `W=8/SK=3`) | `3.67 GiB` | **`132.14 tok/s`** (`+19.3%`, `1.65×`) | **`169.20 tok/s`** | **`3,619.0 / 2,504.0 / 1,807.7 tok/s`** | `576.77 tok/s` (`462.79`, `56.4 ms`, `2.76×`) |
| **`TXQ_T2.5`** (`PRMT` `W=8/SK=3`) | `3.27 GiB` | **`135.78`** / `135.30` (`1.69×`) | **`170.94 tok/s`** | — | — |
| **`TXQ_T2.0`** (`PRMT` `W=8/SK=3`) | `2.86 GiB` | **`141.96`** / `141.76` (`1.77×`) | **`191.36 tok/s`** (`1.60×`) | `3,610.2 / 2,495.2 / 1,812.1 tok/s` | `535.92 tok/s` (`429.64`, `54.9 ms`, `2.56×`) |
| **`VXQ_T4F` Full** (`VXQ_T4F` 헤드) | `4.00 GiB` | **`141.92 tok/s`** (HBM2 `>95%`) | — | — | **`1,024.80 tok/s`** (`759.28`) |

#### D. `XQ v4.0` vs. `XQ v3.0`: 0%-Overlap 4-Split OOD 품질 및 단일 V100 런타임 돌파 (`Qwen3-8B`)

`wt_test`·`ood_code`·`ood_en`·`ood_ko` 4개 테스트 스플릿과 0% 중복인 균형 멀티 도메인 청크로만 캘리브레이션 및 Proximal Forward-KL 힐링(v3 `200`스텝, v4 `240`스텝, `prox_lambda=5e-3`) 수행(교사 `Q8_0` PPL `9.740 / 3.115 / 8.124 / 6.235`, `Q8_0` LMH 본체 통제 비교; `KL` 및 `EAR`는 희소 교사 `Top-64 + 집계 잔여 꼬리` 기준으로 산출하며, `EAR`는 Top-64 + 집계 꼬리 상한):

| 구성 (`Qwen3-8B`) | 실효 `bpw` | `wt_test` PPL / KL | `ood_code` PPL / KL / EAR | `ood_en` PPL / KL / EAR | `ood_ko` PPL / KL / EAR | **OOD-AVG KL (v2.2 대비)** | **OOD-AVG EAR** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 4 v2.2 `VXQ_T2.0` (기준선) | `2.125` | `10.481 / 0.1904` | — | — | — | `0.4716` | `0.7788` |
| Wave 4 v2.2 `TXQ_T2.0` (기준선) | `2.008` | `10.635 / 0.1955` | — | — | — | `0.4690` | `0.7827` |
| Wave 4 v2.2 `TXQ_T2.5` (기준선) | `2.508` | `10.071 / 0.1050` | — | — | — | `0.2469` | `0.8514` |
| Wave 4 v2.2 `TXQ_T3.0` (기준선) | `3.008` | `9.835 / 0.0602` | — | — | — | `0.1382` | `0.8931` |
| `B8` `VXQ_T2.0` v3 (균일) | `2.125` | `11.399 / 0.2775` | `3.717 / 0.2774 / 0.8619` | `8.899 / 0.2071 / 0.8625` | `6.342 / 0.0905 / 0.9095` | `0.1917` (`-59.4%`) | `0.8780` |
| **`V4_A2` `VXQ_T2.0` v4.0** (균일, `+0 B`) | `2.125` | **`11.359 / 0.2662`** | **`3.727 / 0.2696 / 0.8653`** | **`8.966 / 0.2011 / 0.8652`** | **`6.347 / 0.0859 / 0.9121`** | **`0.1855`** (`-60.7%`) | **`0.8809`** |
| `B1` `TXQ_2.0` v3 (균일) | `2.008` | `11.223 / 0.2616` | `3.681 / 0.2633 / 0.8673` | `8.899 / 0.2002 / 0.8636` | `6.309 / 0.0883 / 0.9113` | `0.1839` (`-60.8%`) | `0.8807` |
| `B7` `TXQ_2.0` v3 혼합 (`min_ks=3`) | `2.008` | `11.230 / 0.2570` | `3.669 / 0.2582 / 0.8701` | `8.898 / 0.1966 / 0.8669` | `6.352 / 0.0851 / 0.9131` | `0.1800` (`-61.6%`) | `0.8834` |
| `B10` 72-블록 융합 Mixed-`VXQ` v3 | `2.250` | `11.255 / 0.2527` | `3.654 / 0.2567 / 0.8688` | `8.864 / 0.1866 / 0.8714` | `6.359 / 0.0778 / 0.9166` | `0.1737` (`-63.2%`) | `0.8856` |
| **`V4_B2` 144-블록 융합 Mixed-`VXQ` v4.0** | **`2.250`** | **`11.219 / 0.2456`** | **`3.663 / 0.2519 / 0.8701`** | **`8.865 / 0.1848 / 0.8724`** | **`6.311 / 0.0770 / 0.9178`** | **`0.1712`** (`-63.7%`) | **`0.8868`** |
| `B9` `TXQ_2.125` v3 혼합 (`min_ks=4`) | `2.125` | `10.994 / 0.2259` | `3.618 / 0.2367 / 0.8769` | `8.730 / 0.1741 / 0.8748` | `6.315 / 0.0734 / 0.9194` | `0.1614` (`-65.8%`) | `0.8904` |
| **`V4_C2` `TXQ_2.125` v4.0 혼합** (`min_ks=4`, `+0 B`) | **`2.125`** | **`11.043 / 0.2251`** | **`3.606 / 0.2338 / 0.8777`** | **`8.817 / 0.1727 / 0.8775`** | **`6.286 / 0.0699 / 0.9211`** | **`0.1588`** (`-66.1%`) | **`0.8921`** |

**단일 V100 실측 런타임 (`CUDAXceed v4.0`, `Tesla V100-SXM2-16GB`, 100% Full-VRAM, `sparkDash` / `sparkDash-KO` `code_c1` & `code_c16`, Pure-AR `T=0.0`, `lossless=yes`, Best-of-3)**:

| 구성 (`Qwen3-8B` + 별도 표기 외 `VXQ_T4F` LMHead) | GGUF 용량 | `M=1` 디코드 (EN / KO) | `C=16` 서빙 (`agg / pure_dec`, `TTFT`) | `4K / 16K / 32K` 순수 프리필 |
|---|---:|---:|---:|---:|
| **`V4_A2` `VXQ_T2.0` v4.0 + `VXQ_T4F` LMH** (균일 융합) | `2.640 GiB` | **`232.83 / 231.24 tok/s`** (v3 대비 `+15.2%`) | **`1,002.01 / 1,180.77 tok/s`** (`20.2 ms`) | **`3,760.5 / 2,642.2 / 1,896.7 tok/s`** |
| **`V4_A2` `VXQ_T2.0` v4.0 + `Q8_0` LMH** | `2.957 GiB` | **`214.45 / 212.36 tok/s`** | **`857.81 / 983.56 tok/s`** (`20.1 ms`) | — |
| **`V4_B2` 144-블록 융합 Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH** | **`2.741 GiB`** | **`222.61 / 221.23 tok/s`** (v3 대비 `+13.3%`) | **`977.51 / 1,149.39 tok/s`** (`20.4 ms`) | **`3,711.7 / 2,583.9 / 1,881.6 tok/s`** |
| **`V4_B2` 144-블록 융합 Mixed-`VXQ` `2.25` + `Q8_0` LMH** | `3.058 GiB` | **`204.41 / 203.22 tok/s`** (v3 대비 `+11.7%`) | **`843.67 / 967.31 tok/s`** (`20.4 ms`) | — |
| **`V4_C2` Mixed-`TXQ` `2.125` (5티어) + `VXQ_T4F` LMH** | `2.639 GiB` | **`155.10 / 154.71 tok/s`** (v3 대비 `+6.6%`) | **`796.47 / 900.58 tok/s`** (`19.7 ms`) | **`3,628.0 / 2,581.7 / 1,862.1 tok/s`** |
| **`V4_C2` Mixed-`TXQ` `2.125` (5티어) + `Q8_0` LMH** | `2.956 GiB` | **`147.77 / 146.89 tok/s`** | **`703.41 / 783.17 tok/s`** (`19.8 ms`) | — |
| `B8` `VXQ_T2.0` v3 + `VXQ_T4F` LMH (v3 기준선) | `2.640 GiB` | `202.18 tok/s` | `1,012.76 / 1,161.38 tok/s` (`20.7 ms`) | `3,594.2 / 2,509.2 / 1,823.4 tok/s` |
| `B10` 72-블록 융합 Mixed-`VXQ` `2.25` + `VXQ_T4F` LMH (v3) | `2.740 GiB` | `196.48 tok/s` | `964.12 / 1,130.07 tok/s` (`20.0 ms`) | `3,737.7 / 2,634.9 / 1,892.1 tok/s` |
| `B9` Mixed-`TXQ` `2.125` + `VXQ_T4F` LMH (v3) | `2.639 GiB` | `145.49 tok/s` | `799.63 / 850.68 tok/s` | `3,607.5 / 2,563.2 tok/s` (`4K / 16K`) |

#### E. 멀티-모델 일반화 (`Qwen3-14B` `2.250 bpw`, `4.611 GiB`) 및 실전 Downstream / `300/300` `4K–32K` NIAH

- **`Qwen3-14B` `V4_B2 HEAL-1` (`160` 디커플링 그룹, `2.250 bpw`, `4.611 GiB`, `VXQ_T4F` LMHead, `160`스텝 Proximal E2E Forward-KL `+0 B`)**:
  - **0%-Overlap 4-Split 전 어휘 OOD (스플릿당 `8,176` 채점 토큰, `BF16` 대비)**: `wt_test` `12.8172 → 12.0372` (`KL -16.6%`), `ood_code` `4.7203 → 4.2964` (`KL -14.1%`), `ood_en` `9.4365 → 9.0986` (`KL -11.0%`), `ood_ko` `9.5687 → 9.5322` (`BF16 9.3144` 대비 `+0.218`, `KL -9.0%`); 3-Split OOD 평균 `KL 0.21718 → 0.19054` (`-12.3%`), `Top-1 84.70% → 85.34%`.
  - **실물 런타임 (`CUDAXceed`, `T=0.0`, Best-of-3)**: `1× V100` `M=1` **`125.81 / 125.27 tok/s`** (EN/KO), `32K` 프리필 **`1,184.3`** (`XQ-KV3`) / **`1,184.4`** (`XQ-KV2`, `FP16 1,191.7`의 `99.4%`), `C=16 ctx=4096` `XQ-KV2` **`460.91 / 644.37 tok/s`** (`5.88 GiB` vs. `FP16 14.28 GiB`); `2× V100 NV2 TP=2` `M=1` **`176.59 / 175.43 tok/s`**, `32K` 프리필 **`2,232.9`** (`XQ-KV3`, FP16의 `99.5%`), `13.7K / 27.5K` 디코드 `XQ-KV3` **`80.43 / 52.83`** & `XQ-KV2` **`85.41 / 57.35 tok/s`** (`TP=2 FP16` 대비 `5.40× / 6.91×`); 소비자 `1× RTX 3060 12GB` (`5.16 GiB` Win11 WDDM 가드)에서 **`XQ-KV2`로 `32K` 컨텍스트 100% Full-VRAM (`4.90 / 5.16 GiB`, `1,072.2 / 851.6 / 656.9 tok/s`)** 실행(`FP16` OOM, `INT8` FFN `60.5%` CPU 스필).
- **실전 Downstream 및 `4K–32K` NIAH (`T=0.0`, `/no_think`, `1× V100`, `15`개 `Qwen3-8B`/`14B` 가중치 × KV 조합 = `300 / 300 = 100.0%` NIAH)**:
  - `Qwen3-14B V4_B2 HEAL-1` (`4.611 GiB`): `FP16` **HumanEval `121/164 (73.78%)`** · **GSM8K `172/200 (86.0%)`** · **ARC-C `209/250 (83.6%)`** · **NIAH `20/20`**; **`XQ-KV3`** (`4.34×`↓) **HumanEval `116/164 (70.73%)`** · **GSM8K `172/200 (86.0%)`** · **ARC-C `213/250 (85.2%)`** · **NIAH `20/20`**; **`XQ-KV2`** (`5.95×`↓) **NIAH `20/20`**.
  - `Qwen3-8B` (`Q8_0` 교사 `73.2% / 90.5% / 88.4%`): `TXQ 2.125 bpw` (`2.70 GiB`) `65.9% / 87.0% / 79.2%` (`NIAH 20/20`); `VXQ 2.25 bpw` (`2.80 GiB`) `65.2% / 80.0% / 77.6%` (`XQ-KV3` HumanEval `65.9%`; `FP16/XQ-KV4/XQ-KV3/XQ-KV2` 전원 `NIAH 20/20`).

---

## 4. 빌드 및 빠른 시작

### CMake (C++17 헤더, CUDA 인코더 공유 라이브러리 및 전체 8종 CTest)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DXQ_ENABLE_CUDA=ON -DXQ_BUILD_TESTS=ON -DXQ_WERROR=ON \
  -DXQ_CUDA_ARCHS="70;75;80;86;89;120"
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CUDA GPU에서 실제 실리콘 검증 실행 (`VXQ`/`ATXQ` 13티어, `TXQ v1` 6티어 링+`dp4a`+`IMMA`, `XQ-Forge v2/v4` Beam-32/LA-6, `BXQ-MXFP4`/`BXQ-NVFP4`/`BXQ-FP6`, 예외 케이스 및 레거시 `VTQ 1.0`):

```bash
./build/xq_enc_test
./build/vtq_enc_test 0
```

### Python CLI 및 `XQ-Forge v4.0`

```bash
# 전체 코덱 + TXQ v1 + XQ-Forge v3.0 / v4.0 (Beam-32/LA-6, BCD, 144-블록 융합 할당기, BXQ-MXFP4, XQ-KV v2, PV-XQ v4) 테스트 실행
PYTHONPATH=python python3 -m xq --self-test
PYTHONPATH=python python3 tests/test_xq_v3.py -v
PYTHONPATH=python python3 tests/test_xq_v4.py -v

# 40-GPU 실리콘 아틀라스 디스패치 정책 조회
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier consumer
PYTHONPATH=python python3 -m xq inspect --arch sm_120a --tier workstation
PYTHONPATH=python python3 -m xq inspect --arch sm_103a
PYTHONPATH=python python3 -m xq inspect --arch sm_90a --hbm-bw-gbps 4800

# 40-GPU 실리콘 아틀라스 자동 레시피 및 XQ-KV v2 추천기
PYTHONPATH=python python3 -m xq recommend --gpu "RTX 3060" --model-preset qwen3-14b --ctx 32768
PYTHONPATH=python python3 -m xq recommend --gpu "V100" --model-preset qwen3-8b --ctx 16384 --num-gpus 2
PYTHONPATH=python python3 -m xq recommend --list-gpus

# 원클릭 XQ-Forge v4.0 HF safetensors -> CUDAXceed GGUF v3 양자화 (Dense 및 1-레이어 스트리밍 MoE)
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

### 레거시 VTQ 1.1 직접 HF 변환기, `--auto-mixed-bpw` 및 스트리밍 GGUF 변환기

`tools/convert_hf_to_vtq.py`(독립 순수 Python 변환기; `qwen4exp`, `hy_v4_flash`, `mistral5`, `deepseek_v41`, `gemma4` 지원), `tools/convert_qwen4_vtq.py`, `python/vtq_mixed_alloc.py`는 `VTQ 1.0/1.1`(`VXQ v1`, GGUF `64..69`) 체크포인트 생성용으로 100% 하위 호환 유지됩니다. `--auto-mixed-bpw` 지정 시 `--target-gb` 또는 `--target-bpw` 중 **정확히 하나**를 함께 전달해야 합니다:

```bash
# 1. HuggingFace safetensors -> VTQ GGUF v3 직접 변환 (멀티 GPU CUDA; --lib 생략 시 CPU 전용 NumPy)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 2. 민감도 기반 혼합 정밀도 예산 할당 (--auto-mixed-bpw는 --target-gb 또는 --target-bpw 필수)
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

# 3. 스트리밍 BF16/FP16/Q8_0 GGUF -> 버전 관리 분할 VTQ GGUF v3 (--auto-mixed-bpw 동일 지원)
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# 활성 버전 고유 샤드-1 경로 조회 또는 공유 `.reader.lock` 리스 하에 서빙 실행
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
python3 tools/convert_qwen4_vtq.py --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto
```

---

## 5. 저장소 구성

```text
xq/
├── include/
│   ├── xq/
│   │   ├── xq.h             # v4.0 마스터 통합 헤더 및 40-GPU 실리콘 아틀라스 디스패치
│   │   ├── xq_common.h      # 0-rotr Q2/Q4, 13-티어 표, 0x6000/0x4C00, 워프-체인, FWHT R_64/128/256
│   │   ├── vxq.h            # VXQ v2.1 (Volta sm_70 Quadpair, ID 80..92)
│   │   ├── vxq_kernels.cuh  # 프로덕션 Volta sm_70 R=1 dp4a 및 R=8/16 0x6000 HMMA CUDA 커널
│   │   ├── vxq_v1.h         # 독립 헤더 `include/vtq/vtq.h`로 연결되는 별칭 헤더 (ID 64..69)
│   │   ├── atxq.h           # ATXQ v2 (AdaPair-S8 이중 u8/s8, ID 96..108)
│   │   ├── atxq_kernels.cuh # 프로덕션 sm_80..sm_120a R=1 정렬 및 R=8..256 직결 IMMA 커널
│   │   ├── txq.h            # TXQ v1 (초저비트 W=16 순수-INT8 IH4, ID 112..117, 0 OutHad)
│   │   ├── txq_kernels.cuh  # 프로덕션 sm_70..sm_120a TXQ R=1 dp4a 및 K64 직결 IMMA 커널
│   │   ├── axq.h            # AXQ v1 (Ada sm_89) 및 HXQ v2 (Hopper sm_90a H100/H200 정책)
│   │   ├── bxq.h            # BXQ v1.3 (Blackwell sm_100a/103a/120a MXFP4 id=39/NVFP4/MXFP6/MXFP8)
│   │   └── xq_kv.h          # XQ-KV v2 (평균 중심 구면 2/3/4-bit 및 128/256-dim NVFP4 + QJL KV 캐시)
│   └── vtq/vtq.h            # 단독 단일 헤더 VTQ 1.0/1.1 (`VXQ v1`, GGUF 64..69) 코덱
├── src/
│   ├── xq_encoder_cuda.cu   # 멀티-아키텍처 CUDA 인코더 (VXQ/ATXQ/TXQ/ForgeV2/ForgeV4/BXQ-MXFP4) 및 `xq_enc_test`
│   └── vtq_encoder_sm70.cu  # 레거시 VTQ 1.0 CUDA 인코더 (`libvtq_enc.so`, `vtq_enc_test`)
├── python/
│   ├── xq/
│   │   ├── codecs.py        # 비트 완전 일치 Python/NumPy 레퍼런스 코덱 (VXQ/ATXQ/TXQ/BXQ-MXFP4/XQ-KV v2)
│   │   ├── manifest.py      # 이식형 `xq_manifest.json` 스키마 및 입출력
│   │   ├── recommend.py     # 40-GPU 실리콘 아틀라스 자동 레시피 및 XQ-KV v2 추천기 (`xq recommend`)
│   │   ├── cli.py           # `python -m xq` CLI (`recommend`, `quantize`, `inspect`, `--self-test`)
│   │   └── forge/           # 곡률, GPTAQ, BCD, PV-XQ v4, SwiGLU 변환, 144-그룹 할당기, 힐링, 원클릭 `pipeline.py`
│   ├── vtq_codec.py         # 레거시 VTQ 1.0/1.1 Python 레퍼런스 코덱
│   └── vtq_mixed_alloc.py   # VTQ 1.1 민감도 기반 혼합 정밀도 자동 할당기 (`--auto-mixed-bpw`)
├── tools/
│   ├── vtq_hf_common.py     # 순수 Python safetensors / GGUF v3 / MXFP4 / FP8 변환 유틸리티
│   ├── convert_hf_to_vtq.py # 직접 HF safetensors -> VTQ GGUF v3 변환기 (5개 모델 계열)
│   └── convert_qwen4_vtq.py # 저RAM 스트리밍 GGUF -> 버전 관리 분할 VTQ GGUF v3 변환기
├── tests/
│   ├── xq_host_test.cpp     # C++17 호스트 및 크로스 언어 비트 일치 검증기 (TXQ v1, BXQ-MXFP4 및 아틀라스 포함)
│   ├── vtq_host_test.cpp    # 레거시 VTQ 1.0/1.1 C++17 호스트 검증기
│   ├── test_vtq_v11.py      # VTQ 1.1 직접 HF 변환기 및 --auto-mixed-bpw 검증 스위트
│   ├── test_xq_v3.py        # XQ-Forge v3.0 피셔 비터비, 융합 할당기, LDLQ 및 EAR 단위 테스트
│   └── test_xq_v4.py        # XQ v4.0 BXQ-MXFP4, XQ-KV v2, BCD, 144-그룹 할당기 및 PV-XQ v4 단위 테스트
├── FORMAT{,.ko,.zh-CN,.ja}.md
├── README{,.ko,.zh-CN,.ja}.md
└── NOTICE / LICENSE
```

---

## 라이선스

Apache License 2.0 — 자세한 내용은 [`LICENSE`](LICENSE)를 참고하세요.
