# VTQ — Tensor-Core 격자 양자화 (`sm_70` – `sm_120`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="FORMAT.ko.md"><img src="https://img.shields.io/badge/Spec-VTQ%201.0%20%2F%201.1%20%28FORMAT.ko.md%29-2563EB.svg" alt="Spec VTQ 1.0 / 1.1" /></a>
  <a href="#빌드-및-빠른-시작"><img src="https://img.shields.io/badge/CUDA%20Archs-sm__70%20%7C%2075%20%7C%2080%20%7C%2086%20%7C%2089%20%7C%20120-76B900.svg" alt="CUDA Archs sm_70 to sm_120" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-yellow.svg" alt="Apache-2.0" /></a>
</p>

**VTQ (Volta Tensor-Core Lattice Quantization)**는 **NVIDIA Volta (`sm_70`: Tesla V100 및 Titan V)** 전용으로 제1원리부터 클린룸 설계되었으며, **VTQ 1.1**에서 최신 CUDA 아키텍처(**`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120` / `sm_120a`**) 전반으로 확장되면서 VTQ 1.0 `VTQ_T2..VTQ_T5` 규격(GGUF 타입 `64..69`)과 100% 비트 일치(bit-exact) 호환을 유지합니다.

헤더 온리 C++17/CUDA 디코더 라이브러리, 제로스택(`STACK:0`, `LOCAL:0`) 멀티 아키텍처 CUDA 인코더 라이브러리, `llama.cpp` 의존성 없는 5개 모델 계열 직접 HuggingFace `safetensors` → VTQ GGUF v3 변환기, 그리고 민감도 기반 혼합 정밀도 자동 할당기(`--auto-mixed-bpw`)를 함께 제공합니다.

**빠른 이동:** [빌드 · 빠른 시작](#빌드-및-빠른-시작) · [직접 HF 변환기](#3-직접-huggingface-safetensors--vtq-gguf-v3-변환-llamacpp-불필요) · [자동 혼합 BPW](#4-민감도-기반-혼합-정밀도-자동-할당기---auto-mixed-bpw) · [왜 VTQ인가?](#설계-배경-왜-vtq인가) · [포맷 구성표](#포맷-구성표-gguf-band-6469) · [GGUF 품질 대응표](#용량-대비-품질-우위-표준-gguf-대응표) · [V100 실측 비교](#volta-sm_70-실측-비교-vtq-51-vs-fitq-51) · [포맷 명세 (`FORMAT.ko.md`)](FORMAT.ko.md)

---

## 빌드 및 빠른 시작

### 1. Python 및 호스트 C++17 자체 검증 (GPU 불필요)

```bash
python3 python/vtq_codec.py --self-test
python3 -m unittest discover -s tests -p "test_*.py" -v

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF -DVTQ_WERROR=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. 멀티 아키텍처 CUDA 인코더 라이브러리 (`sm_70;75;80;86;89;120` / `120a`)

`libvtq_enc.so`는 `extern "C"` ABI로 `vtq128_encode_bf16`, `vtq128_encode_f16`, `vtq128_encode_f32`, `vtq128_encode_q8_0`, `vtq128_encode_mxfp4`, `vtq128_encode_f32_ldlq`를 제공합니다. 모든 커널이 6개 아키텍처 전반에서 경고 0건(`-DVTQ_WERROR=ON`) 및 `STACK:0`, `LOCAL:0`으로 컴파일됩니다.

```bash
# CMake 사용 시 (기본값으로 6개 아키텍처 전체 빌드: 70;75;80;86;89;120)
cmake -S . -B build -DVTQ_CUDA_ARCHS="70;75;80;86;89;120" -DVTQ_WERROR=ON
cmake --build build --parallel
./build/vtq_enc_test 0

# Blackwell 아키텍처 가속 타깃 포함 (sm_120a)
cmake -S . -B build-120a -DVTQ_CUDA_ARCHS="70;75;80;86;89;120a" -DVTQ_WERROR=ON
cmake --build build-120a --parallel

# 또는 Make 사용 시 (기본값 VTQ_CUDA_ARCHS="70 75 80 86 89 120", 단일 지정 CUDA_ARCH=sm_70 하위 호환)
make all
./vtq_enc_test 0
```

### 3. 직접 HuggingFace `safetensors` → `VTQ` GGUF v3 변환 (`llama.cpp` 불필요)

`tools/convert_hf_to_vtq.py`는 단일 또는 분할 HuggingFace / 네이티브 `safetensors`(`BF16`, `FP16`, `FP32`, `FP8 E4M3FN` + 블록 스케일, OCP `MXFP4` E2M1 + UE8M0)를 `llama.cpp`나 PyTorch 없이 분할 VTQ GGUF v3로 직접 변환합니다. `--lib ./libvtq_enc.so --gpus 0,1,...`를 전달하면 멀티 GPU CUDA 인코딩을 사용하고, `--lib`를 생략하면 비트 일치 CPU 전용 NumPy 백엔드를 사용합니다.

| `--arch` | 모델 계열 | 지원되는 핵심 네이티브 구조 |
| :--- | :--- | :--- |
| `qwen4exp` | **Qwen4-35B-A3B** / Qwen3.8-Flash-Next | 하이브리드 GDN(`-exp(A_log)`) + QSA + Indexer + HyperConnections + 3D MoE + PLE |
| `hy_v4_flash` | **Hy4.1-flash** | 하이브리드 Gated-MLA(DSA/SWA), `kv_b_proj` → `attn_k_b`/`attn_v_b` 분리, iHC, LatentMoE, Engram |
| `mistral5` | **Mistral-5** (`Nano-95B` & `Flash-422B`) | `params.json`/`config.json`, `tekken.json`, GDP + DSA + WideRes, 균일 및 비정형 죽은 뉴런 프루닝 `ffn_exp_ff`(128 정렬) + MXFP4 |
| `deepseek_v41` | **DeepSeek-V4.1** (`ds41`) | CSA2 + mHC + FP8 32×32 밀집 투영 + MXFP4/BF16 라우팅 MoE(`w1/w3/w2`) + Engram |
| `gemma4` | **Gemma-4** (`26B-A4B` MoE & Dense) | SWA + Global `K==V`(`v_proj` 생략), 비례 RoPE, 직접 RMSNorm, 라우터/전문가 스케일, `layer_scalar` |

```bash
# 아키텍처 자동 감지 후 HF safetensors에서 직접 변환 (GPU 가속)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --arch auto --tier 5.1bpw --dense-q8 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# CPU 전용 비트 일치 변환 (--lib 생략)
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-4.1bpw \
  --arch auto --tier 4.1bpw
```

### 4. 민감도 기반 혼합 정밀도 자동 할당기 (`--auto-mixed-bpw`)

`--target-bpw` 또는 `--target-gb` 예산만으로 레이어·텐서별 혼합 VTQ 레시피(`VTQ_T2..VTQ_T5`, 예: `422B VTQ-mixed-160g`; 선택형 전문가별 `expert_scores`/`expert_popularity` 프로파일은 각 3D MoE 텐서 단위로 집계 반영)를 자동 합성합니다. 노름·바이어스·라우터·임베딩·`lm_head`·하이퍼커넥션/와이드레지듀얼 제어 가중치·비128정렬 텐서는 엄격히 보호하며, 쌍을 이루는 `ffn_gate_exps`/`ffn_up_exps`의 티어 일치를 보장합니다.

```bash
# HF safetensors에서 160 GB 목표 혼합 정밀도 VTQ 체크포인트 자동 합성
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/Mistral5-Flash-422B \
  --out-dir /path/to/Mistral5-Flash-422B-VTQ-160G \
  --auto-mixed-bpw --target-gb 160.0 \
  --lib ./build/libvtq_enc.so --gpus 0,1,2,3

# 선택형 활성화/헤시안 민감도 JSON 프로파일을 함께 사용해 목표 BPW로 할당
python3 tools/convert_hf_to_vtq.py \
  --hf-dir /path/to/hf-checkpoint \
  --out-dir /path/to/output-VTQ-mixed-3.4bpw \
  --auto-mixed-bpw --target-bpw 3.4 \
  --sensitivity-json /path/to/sensitivity.json \
  --lib ./build/libvtq_enc.so --gpus 0,1
```

### 5. 기존 `BF16` / `FP16` / `Q8_0` GGUF 마스터 → 버전형 멀티 샤드 `VTQ` 변환

첫 번째 샤드(`*-00001-of-0000N.gguf`)만 지정하면 나머지 샤드를 자동 탐색해 낮은 호스트 RAM 점유율로 스트리밍 변환합니다(기존 `--tier` 수동 옵션 및 `--auto-mixed-bpw --target-bpw/--target-gb` 모두 지원).

```bash
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./build/libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw --gpus 0,1,2,3

# 공유 `.reader.lock` 임대를 유지한 채 서빙 실행 (`--keep-versions` 정리로부터 활성 버전 보호)
python3 tools/convert_qwen4_vtq.py \
  --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto

# 또는 현재 활성 버전의 첫 번째 샤드 경로만 조회 (Python에서는 `with hold_serving_version(out_dir):` 사용)
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
```

> [!NOTE]
> **구형 평면(비버전) 체크포인트 전환 안내**
>
> 루트에 `.gguf`가 직접 놓인 구형 출력 디렉터리(`.vtq_versions/` 없음)는 인플레이스 덮어쓰기가 거부됩니다.
>
> 새 `--out-dir`에 버전형 체크포인트를 생성한 뒤 `--exec-serving` 또는 `--resolve-serving-path`로 전환하세요.

---

## 설계 배경: 왜 VTQ인가?

Ampere(`sm_80+`)용 격자·트렐리스 포맷은 `INT8 IMMA`, `cp.async`, `redux.sync`를 전제로 비정수 중심 `uint8` 코드를 출력합니다.

Volta에서는 추가 FP16 스테이징이나 `xsum` 보정 평면이 필요하지만, **VTQ 1.0/1.1**은 Volta 고유 하드웨어에 직접 맞춰 설계되면서도 `sm_70`부터 `sm_120`까지 깔끔하게 인코딩합니다.

- **`125 TFLOPS` FP16 `mma.sync.aligned.m8n8k4` HMMA 텐서 코어** (Quadpair 프래그먼트 직결).
- **`INT32` + `FP16x2` + `HMMA` 동시 발행 파이프라인** (`PRMT` `__byte_perm` + `__hsub2`).
- **`0 B` SMEM 스테이징 & `0` `__syncwarp`** (`cp.async` 없는 `6 MiB` L2 / `96 KiB` SMEM 구조 최적화).
- **8-wide x86 AVX2 (`__m256`)** 브로드캐스트 FMA 대칭성 (하이브리드 CPU+GPU 3계층 실행).

### 5대 핵심 아키텍처 혁신

1. **전 토폴로지 2계층 레이아웃 (`128원소 GGUF 블록` $\leftrightarrow$ `[8×128]` Quadpair 슈퍼타일)**
   - **디스크 (`Layer 1`)**: 행 독립 128원소 블록(`34..82 B`)으로 재인코딩 없이 오프로드·`PP`·`TP+EP` 바이트 슬라이싱 가능.
   - **메모리 (`Layer 2`)**: 적재 시 $O(1)$ `memcpy` 스위즐(`pack_vtq_matrix_qp`)만으로 추가 용량 `0 B`로 `mma.m8n8k4` 레인 순서 배치(`16 B` 스케일 + `64 B` 정렬 페이로드).
2. **하프워프 `R_64` 정규직교 월시-아다마르 기저**
   - 128원소를 2개의 64원소 부호화 WHT 블록(`1/8 = 2^-3` 정확한 정규화)으로 분할해 단일 워프에서 **4회 `__shfl_xor_sync`**(`mask = 1, 2, 4, 8`)로 회전 완료.
3. **`0-IMUL` 4-상태 결합 압신-$E_8$ (`CCE8`) 코드북**
   - 8차원 고셋 격자($E_8 = D_8 \cup (D_8 + \frac{1}{2})$), 가우시안 Lloyd-Max 분위수, 레인 내부 4-상태 쉘 결합 적용.
   - 레인 간 셔플과 32비트 `IMUL` 명령을 완전히 제거.
4. **`0x6000` Half-ULP Direct-HMMA 무잔차 복원 (`xsum 0 B`)**
   - 반정수 레벨 $v \in [-63.0, +63.5]$를 $m = 2(v + 64) \in [2..254]$로 인코딩하며, binary16 `[512, 1024)` 구간(`0x6000`, `1 ULP = 0.5`)을 활용.
   - `__byte_perm` + `__hsub2(..., 0x60806080u)`로 레지스터에서 중심 잔차 `0.0f`의 `half2` 프래그먼트 즉시 복원.
5. **제로스택 닫힌 형식 Conway-Sloane $O(8)$ 비터비 + Cholesky LDLQ 인코더**
   - 멀티 아키텍처 CUDA 솔버(`src/vtq_encoder_sm70.cu`, `sm_70..sm_120`/`120a` 전 구간 `STACK:0`/`LOCAL:0`)에 6점 멀티스케일 탐색과 2-패스 단조 FP16 스케일 보정 탑재.
   - 직접 `BF16`, `FP16`, `FP32`, `Q8_0`, OCP `MXFP4` 및 선택형 인과 `LDLQ` 헤시안 피드백(`vtq128_encode_f32_ldlq`) 지원.

---

## 포맷 구성표 (`GGUF Band 64..69`)

| GGUF ID | 포맷명 | 디스크 블록 (`128`원소) | 슈퍼타일 (`8×128`) | 유효 BPW | 가우시안 SQNR | 레인당 페이로드 (`32`가중치 = `4 × E8`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.2 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.8 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~16.2 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.9 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~22.3 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~28.4 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## 용량 대비 품질 우위: 표준 GGUF 대응표

**VTQ는 더 작은 용량으로 표준 GGUF 대비 `1~1.5단계` 상위 품질을 달성합니다.**

- **최소 스케일 오버헤드 (`0.125 bpw`)**: 전체 용량의 `94–98%`를 순수 가중치에 투입(`Q*_0`/`Q*_K`는 `0.44–1.56 bpw` 오버헤드).
- **`R_64` 이상치 평탄화**: 고첨도 LLM 채널 이상치(`kurtosis > 90`)를 가우시안 분포로 분산.
- **`CCE8` 격자 + 선택형 `LDLQ`**: 헤시안 보정 시 레이어 출력 `WX SQNR`이 **`+2.0 ~ +3.4 dB`** 추가 상승.

| VTQ 티어 | BPW | 기본 `WX SQNR` | `+LDLQ` `WX SQNR` | 표준 GGUF 대응 등급 | 용량 절감률 및 특징 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`VTQ_T5`** | **`5.125`** | **`28.47 dB`** | **`31.81 dB`** | 기본 `> Q5_K_M` / LDLQ **`> Q6_K`** | `Q6_K` 대비 **`-21.9%`**, `Q8_0` 대비 **`-39.7%`** (`DFlash2` $\mathbb{E}[\tau]=9.00\text{–}9.22$) |
| **`VTQ_T4`** | **`4.125`** | **`22.41 dB`** | **`25.65 dB`** | 기본 `> Q5_0` / LDLQ **`Q5_K_M`** | `Q4_K_M`보다 **`-8.3%`** 작으면서 `Q5_0` 상회; `Q5_K_M` 대비 **`-25.0%`** |
| **`VTQ_T3P5`** | **`3.625`** | **`19.25 dB`** | **`22.51 dB`** | `Q4_K_M` 근접 / LDLQ **`> Q5_0`** | 기본 `Q4_0` 대비 `+3.7 dB`; LDLQ 시 `Q5_0` 대비 **`-34.1%`** 절감 |
| **`VTQ_T3`** | **`3.125`** | **`16.56 dB`** | **`19.87 dB`** | `> Q3_K_M·Q4_0` / LDLQ **`Q4_K_M`** | `Q3_K_M` 대비 **`-9.1%`**; LDLQ 시 `Q4_K_M` 대비 **`-30.6%`** 절감 |
| **`VTQ_T2P5`** | **`2.625`** | **`13.15 dB`** | **`16.55 dB`** | `Q2_K` 용량으로 `Q3_K_M`~`Q4_0`급 | 동일 `2.625 bpw` `Q2_K` 대비 **`+5.8 ~ +9.2 dB`** 우위 |
| **`VTQ_T2`** | **`2.125`** | **`10.53 dB`** | **`14.13 dB`** | `Q2_K` 상회 *(LDLQ 시 `Q3_K_M` 근접)* | `Q2_K` 대비 **`-19.0%`** 더 작은 용량 |

> **표준 GGUF 참조 `WX SQNR`** (고첨도 LLM MoE 가중치, `kurtosis = 92.8`):
>
> - `Q2_K`: `7.39 dB` (`2.625`) · `Q3_K_M`: `15.25` (`3.438`) · `Q4_0`: `15.56` (`4.50`) · `Q4_K_M`: `20.08` (`4.50`)
>
> - `Q5_0`: `21.97` (`5.50`) · `Q5_K_M`: `25.99` (`5.50`) · `Q6_K`: `30.53` (`6.563`) · `Q8_0`: `40.19 dB` (`8.50 bpw`)

---

## Volta `sm_70` 실측 비교: `VTQ-5.1` vs `FITQ-5.1`

**`2× Tesla V100-SXM2-16GB`**에서 **`Qwen4-35B-A3B-KO` (`5.1bpw`)** `TP-2` (`100%` VRAM) 동일 조건 실측 비교 결과입니다:

- **하드웨어 & 측정 조건**: `GPU A: 1053 MHz`, `GPU B: 1080 MHz`, `350 W` 제한, `30–53°C`, `ECC DBE = 0`; **`DFlash2-B16`**(`rows=16`, Best-of-3, `256` 토큰, `ctx=4096`).
- **핵심 요약**: `[8×128]` Quadpair → `m8n8k4` 직결 실행으로 **무손실 최고 `663.5 tok/s`(`FITQ` 대비 `+10% ~ +31.7%` 가속)**와 **`20–25 W` 낮은 소비 전력** 달성.
- **Raw 디코드 (`R=1`)**: `160.36` vs `164.69 tok/s`(NVLink), `139.68` vs `143.59 tok/s`(PCIe).
- **순수 프리필 (`4K / 16K / 32K`)**:
  - **NVLink**: **`6,176.7 / 5,824.4 / 5,762.0 tok/s`** (`FITQ` `6,375.4 / 5,997.8 / 5,925.0`의 `~97%`).
  - **PCIe**: **`3,473.7 / 3,355.1 / 3,334.8 tok/s`** (vs `FITQ` `4,295.7 / 4,117.2 / 4,081.2`).

### 1. `DFlash2-B16` 엄격 무손실 (`--no-relax`, 불일치 `0건`, `C=1`)

| 워크로드 (`T=0.0` / `T=0.7`) | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL 향상 | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe 향상 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN Struct (`T=0.0`)** | `595.86` ($\tau=8.79$) | **`663.50`** ($\tau=9.00$) | **`+11.4%`** | `522.11` ($\tau=8.90$) | **`559.47`** ($\tau=8.90$) | **`+7.2%`** |
| **KO Struct (`T=0.0`)** | `601.74` ($\tau=9.11$) | **`662.93`** ($\tau=9.11$) | **`+10.2%`** | `517.68` ($\tau=9.11$) | **`574.30`** ($\tau=9.00$) | **`+10.9%`** |
| **EN Code (`T=0.0`)** | `571.87` ($\tau=9.11$) | **`625.79`** ($\tau=9.22$) | **`+9.4%`** | `497.02` ($\tau=8.90$) | **`542.57`** ($\tau=7.89$) | **`+9.2%`** |
| **KO Code (`T=0.0`)** | `615.99` ($\tau=8.60$) | **`646.49`** ($\tau=7.65$) | **`+5.0%`** | `460.54` ($\tau=6.95$) | **`559.60`** ($\tau=8.32$) | **`+21.5%`** |
| **EN JSON 자유 (`T=0.0`)** | `363.19` ($\tau=4.18$) | **`445.62`** ($\tau=4.84$) | **`+22.7%`** | `341.66` ($\tau=4.40$) | **`374.05`** ($\tau=4.64$) | **`+9.5%`** |
| **KO JSON 자유 (`T=0.0`)** | `445.92` ($\tau=5.93$) | **`492.62`** ($\tau=5.50$) | **`+10.5%`** | `389.04` ($\tau=5.84$) | `369.22` ($\tau=4.72$) | `-5.1%` |
| **EN JSON 스키마 (`T=0.0`)** | `301.00` ($\tau=4.25$) | **`312.42`** ($\tau=4.45$) | **`+3.8%`** | `260.06` ($\tau=4.18$) | **`293.58`** ($\tau=4.64$) | **`+12.9%`** |
| **KO JSON 스키마 (`T=0.0`)** | `310.67` ($\tau=4.64$) | **`328.57`** ($\tau=4.66$) | **`+5.8%`** | `288.18` ($\tau=4.81$) | **`326.61`** ($\tau=5.88$) | **`+13.3%`** |
| **EN Struct (`T=0.7`)** | `547.47` ($\tau=8.50$) | **`599.63`** ($\tau=8.69$) | **`+9.5%`** | `471.78` ($\tau=8.90$) | **`506.80`** ($\tau=8.79$) | **`+7.4%`** |
| **KO Struct (`T=0.7`)** | `556.95` ($\tau=9.11$) | **`614.76`** ($\tau=9.11$) | **`+10.4%`** | `472.14` ($\tau=8.90$) | **`498.37`** ($\tau=8.90$) | **`+5.6%`** |
| **KO Code (`T=0.7`)** | `526.17` ($\tau=8.23$) | **`586.11`** ($\tau=8.60$) | **`+11.4%`** | `398.53` ($\tau=6.89$) | **`506.24`** ($\tau=8.90$) | **`+27.0%`** |
| **KO JSON 자유 (`T=0.7`)** | `410.45` ($\tau=5.93$) | **`491.21`** ($\tau=6.59$) | **`+19.7%`** | `346.14` ($\tau=5.93$) | **`410.47`** ($\tau=6.32$) | **`+18.6%`** |
| **최대 소비 전력** | `327.0 / 348.9 W` | **`304.2 / 324.4 W`** | **`-24.5 W`** | `286.7 / 314.9 W` | **`262.1 / 296.0 W`** | **`-24.6 W`** |

### 2. `DFlash2-B16` 풀가속 (`--relax 0.30`, `pf_hi`, `T=0.0`, `C=1`)

| 워크로드 | NVLink `FITQ-5.1` | NVLink `VTQ-5.1` | NVL 향상 | PCIe `FITQ-5.1` | PCIe `VTQ-5.1` | PCIe 향상 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN Structured** | `592.45 tok/s` | **`653.04 tok/s`** | **`+10.2%`** | `524.41 tok/s` | **`559.65 tok/s`** | **`+6.7%`** |
| **EN Code** | `584.74 tok/s` | **`643.34 tok/s`** | **`+10.0%`** | `494.70 tok/s` | **`568.32 tok/s`** | **`+14.9%`** |
| **EN JSON** | `396.02 tok/s` | **`451.74 tok/s`** | **`+14.1%`** | `341.85 tok/s` | **`384.44 tok/s`** | **`+12.5%`** |
| **EN Prose** | `352.22 tok/s` | **`355.45 tok/s`** | **`+0.9%`** | `295.55 tok/s` | **`315.97 tok/s`** | **`+6.9%`** |
| **KO Structured** | `598.54 tok/s` | **`656.77 tok/s`** | **`+9.7%`** | `510.12 tok/s` | **`558.28 tok/s`** | **`+9.4%`** |
| **KO Code** | `611.86 tok/s` | **`660.45 tok/s`** | **`+7.9%`** | `510.04 tok/s` | **`557.95 tok/s`** | **`+9.4%`** |
| **KO JSON** | `431.35 tok/s` | **`568.08 tok/s`** | **`+31.7%`** | `373.84 tok/s` | **`452.85 tok/s`** | **`+21.1%`** |
| **KO Prose** | `282.24 tok/s` | `280.02 tok/s` | `-0.8%` | `245.63 tok/s` | **`277.44 tok/s`** | **`+13.0%`** |
| **최대 소비 전력** | `322.6 / 341.7 W` | **`299.0 / 318.7 W`** | **`-23.0 W`** | `280.3 / 307.3 W` | **`260.4 / 297.7 W`** | **`-19.9 W`** |

---

## 디렉터리 구조

```text
vtq/
├── include/vtq/vtq.h          # 헤더 온리 C++17 호스트 및 CUDA VTQ 1.0/1.1 코덱 + Quadpair 스위즐러
├── src/vtq_encoder_sm70.cu    # 제로스택 멀티 아키텍처 CUDA 인코더 (sm_70..120/120a: BF16/FP16/FP32/Q8_0/MXFP4 + LDLQ)
├── python/vtq_codec.py        # 클린룸 NumPy 레퍼런스 인코더/디코더 (Layer-1/Layer-2 + LDLQ 검증)
├── python/vtq_mixed_alloc.py  # 민감도 기반 혼합 정밀도 율-왜곡 비트 예산 할당기 (--auto-mixed-bpw)
├── tools/vtq_hf_common.py     # llama.cpp 비의존 순수 Python safetensors/GGUF v3/토크나이저/Q8_0/MXFP4/FP8 엔진
├── tools/convert_hf_to_vtq.py # 직접 HF safetensors -> VTQ GGUF v3 변환기 (qwen4exp/hy_v4_flash/mistral5/deepseek_v41/gemma4)
├── tools/convert_qwen4_vtq.py # 저메모리 스트리밍 GGUF -> 버전형 분할 VTQ GGUF v3 변환기
├── tests/vtq_host_test.cpp    # 순수 C++17 호스트 검증 및 Python<->C++ 바이너리 벡터 일치 테스트
├── tests/test_vtq_v11.py      # VTQ 6개 티어, 5개 HF 모델 계열 직접 변환, --auto-mixed-bpw 통합 테스트
├── FORMAT.md / FORMAT.ko.md   # 바이너리 포맷 정규 명세서 (영문 / 국문)
├── CMakeLists.txt / Makefile  # 멀티 아키텍처 CMake/Make 빌드 구성 (VTQ_CUDA_ARCHS + VTQ_WERROR + 호스트 전용 모드)
├── NOTICE                     # 클린룸 출처 및 알고리즘 참조 표기
└── LICENSE                    # Apache-2.0 라이선스
```

---

## 클린룸 출처 및 라이선스

**VTQ 1.0 / 1.1**은 고전 공개 수학 이론과 공개된 NVIDIA PTX ISA 명세만을 기반으로 독자 설계·구현된 클린룸 프로젝트입니다.

핵심 알고리즘은 실베스터 월시-아다마르 변환, 8차원 고셋 $E_8$ 격자 및 Conway & Sloane(1982) 디코딩, Lloyd-Max 양자화, Cholesky LDL 오차 피드백, 그리고 라그랑주 율-왜곡 비트 할당에 기반합니다(민감도 기반 혼합 정밀도 할당 워크플로는 `Morrowmake/fitq`, Apache-2.0의 개념에서 영감을 받았으며 [`NOTICE`](NOTICE)에 명시되어 있습니다).

본 저장소는 **[Apache License, Version 2.0](LICENSE)** 하에 배포됩니다.
