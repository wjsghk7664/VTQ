# VTQ — Volta Tensor-Core 격자 양자화 (`sm_70`)

**언어**: [English](README.md) | 한국어 &nbsp;·&nbsp; **포맷 명세**: [FORMAT.ko.md](FORMAT.ko.md) | [FORMAT.md](FORMAT.md) &nbsp;·&nbsp; **추론 엔진**: [VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) &nbsp;·&nbsp; **라이선스**: [Apache-2.0](LICENSE)

**VTQ (Volta Tensor-Core Lattice Quantization)**는 **NVIDIA Volta (`sm_70`: Tesla V100 및 Titan V)** 마이크로아키텍처 전용으로 제1원리(First Principles)부터 클린룸 설계·구현된 가중치 양자화 포맷이자, 헤더 온리 C++17/CUDA `sm_70` 디코더 라이브러리 및 멀티 GPU GGUF v3 변환 엔진입니다.

> **Volta `sm_70` 생태계 & Tesla V100 `1,002.26 tok/s` 실기 쇼케이스**: 전용 추론 엔진 **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** ([PR #29 `feat/vtq-runtime-dflash2-v49`](https://github.com/wjsghk7664/VoltaXceed/pull/29))는 `VTQ 1.0` GGUF v3 샤드(`GGUF types 64..69`)를 Volta `HMMA.884` Tensor Core에서 `0-ULP` 직결 디코딩(가중치 복원 경로 `0 B` SMEM 스테이징)하여, **[volta-doctor](https://github.com/wjsghk7664/volta-doctor)** 무플래싱 안전 언락(`ECC DBE = 0, SBE = 0`)이 적용된 `6× Tesla V100-SXM2-16GB`에서 **[karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw)** 기준 **단일 스트림 `1,002.26 tok/s`(100% 엄격 무손실 `--no-relax` `886.28 tok/s`, 불변성 불일치 `0`)** 및 **`C=16` 기본 모드 `2,356.96 tok/s` steady (`2,458.69 tok/s` overlap; 무손실 `--no-relax` `2,350.71` steady / `2,473.94 tok/s` overlap)**를 달성합니다(PR #29에서 `5.1bpw`는 `vx pull qwen4-vtq-5.1bpw`, `2.2 → 5.1 bpw` 7개 전체 프리셋은 `vx pull --list` 참조).

---

## 설계 배경: 왜 Volta 전용 양자화(`VTQ`)인가?

Ampere(`sm_80+`) 이상을 겨냥한 기존 격자·트렐리스 양자화 포맷들은 `INT8 IMMA`(`mma.sync.m16n8k32.s8`), `cp.async` 비동기 공유 메모리 파이프라인, `redux.sync` 명령어를 전제로 설계되어 비정수(non-integer) 중심을 갖는 `uint8` 코드를 출력합니다. 이를 Volta(`sm_70`)에서 구동할 경우 중간 FP16 언패킹 스테이징이나 활성값 합(`xsum`) 잔차 보정 평면이 추가로 필요해 멀티 행(`rows=16`) 투기적 디코딩에서 전력과 대역폭 오버헤드가 발생합니다.

**VTQ 1.0**은 Volta의 고유 하드웨어 강점에만 정밀하게 맞춰 설계되었습니다.
- **`125 TFLOPS` FP16 `mma.sync.aligned.m8n8k4` HMMA Tensor Core** (Quadpair 레지스터 프래그먼트 구조 직결),
- **`INT32` + `FP16x2` + `HMMA` 분리 실행 파이프라인 중첩** (`PRMT` `__byte_perm` + `__hsub2`),
- `cp.async` 없이 동작하는 `6 MiB` L2 캐시 및 `96 KiB` 공유 메모리 구조(`0 B` SMEM 스테이징),
- 하이브리드 CPU+GPU 3계층 오프로드를 위한 8-wide x86 **AVX2 (`__m256`)** 브로드캐스트 FMA 대칭성.

---

## 5대 핵심 아키텍처 혁신

1. **전 토폴로지 대응 2계층 레이아웃 (`표준 128원소 GGUF 블록` $\leftrightarrow$ `[M=8 × K=128]` Volta Quadpair 슈퍼타일)**
   - **디스크 계층 (`Layer 1`)**: 행 독립적인 128원소 GGUF 블록(`34..82 B`)으로 저장되어 재인코딩 없이 단일 GPU 오프로드, 파이프라인 병렬(`PP`), 텐서·전문가 병렬(`TP+EP` 행/열 분할), 비대칭 VRAM 토폴로지에서 100% 바이트 단위 슬라이싱이 가능합니다.
   - **메모리 계층 (`Layer 2`)**: 적재 시 타일당 $O(1)$(전체 행렬 $O(MK)$) 순수 `memcpy` 스위즐링(`pack_vtq_matrix_qp`)만으로 $M \bmod 8 = 0$일 때 **추가 용량 `0 B`**로 8개 출력 행을 Volta `mma.m8n8k4` 워프 레인 순서(`j = (lane & 3) + 4 * (lane >> 4)`, `q = (lane >> 2) & 3`)로 재배열합니다.
   - 모든 슈퍼타일(`272..656 B`)이 **16 B 스케일 평면**과 **워프 병합 페이로드 평면(`256..640 B`, `64 B`의 정확한 배수)**으로 구성되어 공유 메모리 스테이징(`0 B` SMEM)과 워프 배리어(`0` `__syncwarp`)를 완전히 제거합니다.
2. **하프워프 `R_64` 정규직교 월시-아다마르(Walsh-Hadamard) 기저**
   - 128원소 블록을 2개의 독립 64원소 부호화 월시-아다마르 블록(`1/8 = 2^-3` 정확한 2의 거듭제곱 정규화로 가수부 반올림 오차 `0`)으로 분할해, 단일 워프 내에서 **4단계의 `__shfl_xor_sync` 연산(`mask = 1, 2, 4, 8`, 단계당 4회 · 총 16회)**만으로 128원소 활성값 회전을 완료합니다.
3. **`0-IMUL` 4-상태 결합 압신-$E_8$ (`CCE8`) 격자 코드북**
   - 8차원 고셋(Gosset) 격자($E_8 = D_8 \cup (D_8 + \frac{1}{2})$, 코셋 1비트 + 짝수 패리티 XOR 1비트)와 비선형 가우시안 Lloyd-Max 분위수, 그리고 각 레인의 32가중치 슬라이스 내부에서만 전이되는 4-상태 방사형 쉘 결합을 결합해 레인 간 상태 셔플과 32비트 정수 곱셈(`IMUL`)을 완전히 제거했습니다.
4. **`0x6000` Half-ULP Direct-HMMA 무잔차 복원 (`중심 잔차 0.0f`, `xsum 0 B`)**
   - 모든 반정수 양자화 레벨 $v \in [-63.0, +63.0]$을 부호 없는 바이트 $m = 2(v + 64) \in [2..254]$로 인코딩합니다.
   - IEEE-754 binary16의 `[512, 1024)` 지수 구간(`0x6000`)에서 `1 ULP = 0.5`인 성질을 활용해, `__byte_perm(m4, 0x60006000u, sel)` + `__hsub2(..., 0x60806080u)`(`576.0`) 단 두 단계로 레지스터에서 중심 잔차가 **정확히 `0.0f`**인 `half2` HMMA 프래그먼트를 직접 복원합니다.
5. **멀티스케일 닫힌 형식(Closed-Form) Conway-Sloane $O(8)$ 비터비 + 인과적 Cholesky LDLQ 인코더**
   - 6점 멀티스케일 후보 탐색 및 2-패스 단조 최소제곱 FP16 스케일 보정이 결합된 닫힌 형식 4-상태 Conway-Sloane CUDA 솔버(`src/vtq_encoder_sm70.cu`)를 통해 `BF16`, `FP16`, `FP32`, `Q8_0` 원본을 직접 초고속 인코딩하며, 활성값 헤시안 기반 Cholesky `LDLQ` 오차 피드백(`vtq128_encode_f32_ldlq`)을 지원합니다.

---

## 포맷 구성표 (`GGUF Band 64..69`)

| GGUF ID | 포맷명 | 디스크 블록 (`128`원소) | 슈퍼타일 (`8×128`) | 유효 BPW | 가우시안 SQNR | 레인당 페이로드 (`32`가중치 = `4 × E8`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `64` | `VTQ_T2` | `34 B` | `272 B` (`16B d + 256B`) | `2.125` | `~10.2 dB` | `64 bits` (`1× LDG.64`: `4 × 16b` `CCE8-B2`) |
| `65` | `VTQ_T2P5` | `42 B` | `336 B` (`16B d + 320B`) | `2.625` | `~12.8 dB` | `80 bits` (`LDG.64 + u16`: `4 × 20b` `CCE8-B3/B2`) |
| `66` | `VTQ_T3` | `50 B` | `400 B` (`16B d + 384B`) | `3.125` | `~16.2 dB` | `96 bits` (`LDG.64 + LDG.32`: `4 × 24b` `CCE8-B3`) |
| `67` | `VTQ_T3P5` | `58 B` | `464 B` (`16B d + 448B`) | `3.625` | `~18.9 dB` | `112 bits` (`LDG.64 + LDG.32 + u16`: `4 × 28b` `CCE8-B4/B3`) |
| `68` | `VTQ_T4` | `66 B` | `528 B` (`16B d + 512B`) | `4.125` | `~22.3 dB` | `128 bits` (`1× LDG.128`: `4 × 32b` `CCE8-B4`) |
| `69` | `VTQ_T5` | `82 B` | `656 B` (`16B d + 640B`) | `5.125` | `~28.4 dB` | `160 bits` (`LDG.128 + LDG.32`: `4 × 40b` `CCE8-B5`) |

---

## 용량 대비 품질 우위: 표준 GGUF (`Q2_K` ~ `Q8_0`) 등급 대응표

**VTQ**는 Volta에서의 추론 속도 가속뿐만 아니라, **동일하거나 더 적은 용량으로 표준 GGUF 대비 `1 ~ 1.5단계` 상위 등급의 복원 품질**을 달성합니다.
1. **최소 스케일 오버헤드 (`0.125 bpw`)**: 128원소 블록당 단일 FP16 스케일만 저장하므로(`0.125 bpw` — 아래 비교 대상인 표준 `Q2_K` ~ `Q8_0`의 서브블록 스케일·오프셋 오버헤드 `0.4375 ~ 0.625 bpw` 대비 절감), 전체 용량의 `94% ~ 98%`를 순수 가중치 정보에 투입합니다.
2. **정규직교 `R_64` 이상치 평탄화**: 부호화 월시-아다마르 회전이 LLM 특유의 고첨도 채널 이상치(`kurtosis > 90`)를 가우시안 분포로 고르게 분산시켜, `Q4_0` 등 균일 스칼라 양자화에서 발생하는 이상치 블록 동적 범위 붕괴를 원천 차단합니다.
3. **결합 압신-$E_8$ 격자 + `LDLQ` 헤시안 피드백**: 8차원 고셋 격자 구 채우기 이득과 비균일 가우시안 Lloyd-Max 코드북을 결합하며, 보정 데이터 헤시안(`LDLQ`) 적용 시 아래 6개 티어의 레이어 출력 보존율(`WX SQNR`)이 `+3.24 ~ +3.60 dB` 추가 상승합니다.

실제 고첨도 LLM MoE 가중치(`kurtosis = 92.8`, 상관 채널 활성값 기준 — 표준 GGUF 참조 `WX SQNR`: `Q2_K 7.39 dB` @ `2.625 bpw`, `Q3_K_M 15.25 dB` @ `3.438 bpw`, `Q4_0 15.56 dB` @ `4.50 bpw`, `Q4_K_M 20.08 dB` @ `4.50 bpw`, `Q5_0 21.97 dB` @ `5.50 bpw`, `Q5_K_M 25.99 dB` @ `5.50 bpw`, `Q6_K 30.53 dB` @ `6.563 bpw`, `Q8_0 40.19 dB` @ `8.50 bpw`)와 직접 대조한 등급 대응표입니다:

| VTQ 티어 | 유효 비트율 (`bpw`) | 기본 출력 품질 (`WX SQNR`) | `+LDLQ` 적용 시 (`WX SQNR`) | 표준 GGUF 대응 품질 등급 및 용량 절감률 |
| :--- | :---: | :---: | :---: | :--- |
| **`VTQ_T5`** | **`5.125`** | **`28.47 dB`** | **`31.81 dB`** | **`Q6_K` ~ `Q8_0` 구간 (`Q5_K_M` 초과 ~ `Q6_K` 이상 실질 무손실 등급)**<br>기본도 `Q5_K_M`(`25.99 dB`)을 `+2.5 dB` 상회하며, `LDLQ` 시 **`Q6_K`(`30.53 dB`)마저 상회** (`Q6_K` 대비 용량 **`-21.9%`**, `Q8_0` 대비 **`-39.7%`**; `DFlash2-B16` 투기 수락 길이 $\mathbb{E}[\tau] = 9.00\text{–}9.22$ 포화) |
| **`VTQ_T4`** | **`4.125`** | **`22.41 dB`** | **`25.65 dB`** | **`Q5_0` 이상 ~ `Q5_K_M`급**<br>`Q4_K_M`(`4.50 bpw`, `20.08 dB`)보다 **`-8.3%` 더 작으면서** 기본도 `Q5_0`(`21.97 dB`) 상회, `LDLQ` 시 **`Q5_K_M` 동급 (`-25.0%` 용량 절감)** |
| **`VTQ_T3P5`** | **`3.625`** | **`19.25 dB`** | **`22.51 dB`** | **`Q4_K_M` 근접 ~ `Q5_0` 상회**<br>`Q4_0`(`4.50 bpw`, `15.56 dB`) 대비 기본 `+3.7 dB` 우위, `LDLQ` 시 **`Q5_0` 상회 (`-34.1%` 용량 절감)** |
| **`VTQ_T3`** | **`3.125`** | **`16.56 dB`** | **`19.87 dB`** | **`Q3_K_M` / `Q4_0` 상회 ~ `Q4_K_M`급**<br>`Q3_K_M`(`3.44 bpw`)보다 `-9.1%` 작으면서 기본 품질 우위, `LDLQ` 시 **`Q4_K_M` 동급 (`-30.6%` 용량 절감)** |
| **`VTQ_T2P5`** | **`2.625`** | **`13.15 dB`** | **`16.55 dB`** | **`Q2_K`와 동일 용량에서 `Q3_K_M` ~ `Q4_0`급**<br>동일 `2.625 bpw`인 `Q2_K`(`7.39 dB`) 대비 **`+5.8 ~ +9.2 dB`** 출력 품질 우위 |
| **`VTQ_T2`** | **`2.125`** | **`10.53 dB`** | **`14.13 dB`** | **`Q2_K` 대비 `-19.0%` 더 작은 용량으로 `Q2_K` 크게 상회 (`LDLQ` 시 `Q3_K_M` 근접)** |

---

## Volta `sm_70` 동일 조건 실측 비교: `VTQ-5.1bpw` vs `FITQ-5.1bpw`

**[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** ([PR #29](https://github.com/wjsghk7664/VoltaXceed/pull/29)) 추론 엔진 및 **`2× NVIDIA Tesla V100-SXM2-16GB`** (`GPU A: HBM2 1053 MHz`, `GPU B: HBM2 1080 MHz`, 전력 제한 스로틀링 배제를 위한 **`350 W`** 설정으로 디코딩 구간 `sw_power_cap < 1%`, 구동 온도 `30–53°C`, `ECC DBE = 0`) 환경에서 **`Qwen4-35B-A3B-KO` (`5.1bpw`)** 모델을 **2-GPU 텐서·전문가 병렬(`TP-2`, 100% VRAM 상주)** 및 **`DFlash2-B16`**(`rows=16`, 워밍업 제외 3회 측정 Best-of-3, `256` 토큰, `ctx=4096`) 동일 조건으로 비교 측정한 결과입니다. *(`6× V100-SXM2-16GB` 확장 시 VoltaXceed PR #29 + [`VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw)로 단일 스트림 `1,002.26 tok/s` 및 `C=16` `2,356.96 tok/s` steady 달성.)*

### 1. `DFlash2-B16` 풀가속 (`--relax 0.30`, `pf_hi`, `T=0.0`, `C=1`)

| 워크로드 | NVLink `TP-2` (`FITQ-5.1`) | NVLink `TP-2` (`VTQ-5.1`) | NVLink 향상률 | PCIe `TP-2` (`FITQ-5.1`) | PCIe `TP-2` (`VTQ-5.1`) | PCIe 향상률 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN Structured** | `592.45 tok/s` | **`653.04 tok/s`** | **`+10.2%`** | `524.41 tok/s` | **`559.65 tok/s`** | **`+6.7%`** |
| **EN Code** | `584.74 tok/s` | **`643.34 tok/s`** | **`+10.0%`** | `494.70 tok/s` | **`568.32 tok/s`** | **`+14.9%`** |
| **EN JSON** | `396.02 tok/s` | **`451.74 tok/s`** | **`+14.1%`** | `341.85 tok/s` | **`384.44 tok/s`** | **`+12.5%`** |
| **EN Prose** | `352.22 tok/s` | **`355.45 tok/s`** | **`+0.9%`** | `295.55 tok/s` | **`315.97 tok/s`** | **`+6.9%`** |
| **KO Structured** | `598.54 tok/s` | **`656.77 tok/s`** | **`+9.7%`** | `510.12 tok/s` | **`558.28 tok/s`** | **`+9.4%`** |
| **KO Code** | `611.86 tok/s` | **`660.45 tok/s`** | **`+7.9%`** | `510.04 tok/s` | **`557.95 tok/s`** | **`+9.4%`** |
| **KO JSON** | `431.35 tok/s` | **`568.08 tok/s`** | **`+31.7%`** | `373.84 tok/s` | **`452.85 tok/s`** | **`+21.1%`** |
| **KO Prose** | `282.24 tok/s` | `280.02 tok/s` | `-0.8%` | `245.63 tok/s` | **`277.44 tok/s`** | **`+13.0%`** |
| **최대 소비 전력** | `322.6 / 341.7 W` | **`299.0 / 318.7 W`** | **`-23.0 W`** | `280.3 / 307.3 W` | **`260.4 / 297.7 W`** | **`-9.6 W`** |

### 2. `DFlash2-B16` 엄격 무손실 (`--no-relax`, 불변성 불일치 `0건`, `C=1`)

| 워크로드 (`T=0.0` / `T=0.7`) | NVLink `TP-2` (`FITQ-5.1`) | NVLink `TP-2` (`VTQ-5.1`) | NVLink 향상률 | PCIe `TP-2` (`FITQ-5.1`) | PCIe `TP-2` (`VTQ-5.1`) | PCIe 향상률 |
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
| **최대 소비 전력** | `327.0 / 348.9 W` | **`304.2 / 324.4 W`** | **`-24.5 W`** | `286.7 / 314.9 W` | **`262.1 / 296.0 W`** | **`-18.9 W`** |

- **Raw (`R=1`, 무투기) 및 순수 프리필(`vx-prefill`, `pf_hi`)**:
  - Raw 디코딩: NVLink `160.36 tok/s`(`VTQ`) vs `164.69 tok/s`(`FITQ`), PCIe `139.68 tok/s`(`VTQ`) vs `143.59 tok/s`(`FITQ`).
  - 순수 프리필(`4K / 16K / 32K`): NVLink **`6,176.7 / 5,824.4 / 5,762.0 tok/s`**(`VTQ`, `FITQ` `6,375.4 / 5,997.8 / 5,925.0 tok/s` 대비 `~97%` 동급 유지), PCIe **`3,473.7 / 3,355.1 / 3,334.8 tok/s`**(`VTQ`) vs `4,295.7 / 4,117.2 / 4,081.2 tok/s`(`FITQ`).
  - **핵심 요약**: `VTQ`는 `[8×128]` Quadpair 슈퍼타일에서 중간 FP16 언패킹 스테이징 없이 `mma.sync.aligned.m8n8k4`로 직결되므로, 멀티 행(`rows=16`) 투기적 디코딩에서 **엄격 무손실 최고 `663.50 tok/s`(`FITQ-5.1` 대비 `+11.4%`, 무손실 전 워크로드 `-5.1% ~ +27.0%`, 풀가속 `--relax 0.30` 최대 `+31.7%`)를 달성하면서도 최대 카드 피크 소비 전력은 `9.6 ~ 24.5 W` 더 낮습니다.**

---

## 디렉터리 구조

```text
vtq/
├── include/vtq/vtq.h          # 헤더 온리 C++17 호스트 및 CUDA sm_70 VTQ 1.0 코덱 + Quadpair 스위즐러
├── src/vtq_encoder_sm70.cu    # 멀티 GPU Volta CUDA 인코더 (BF16/FP16/FP32/Q8_0 + Cholesky LDLQ) 및 C ABI
├── python/vtq_codec.py        # 클린룸 NumPy 레퍼런스 인코더/디코더 (Layer-1/Layer-2 + LDLQ 검증)
├── tools/convert_qwen4_vtq.py # 저메모리 스트리밍 BF16/FP16/FP32/Q8_0 GGUF -> 분할 VTQ 1.0 GGUF v3 변환기
├── tests/vtq_host_test.cpp    # 순수 C++17 호스트 검증 및 Python<->C++ 바이너리 벡터 일치 테스트
├── FORMAT.md / FORMAT.ko.md   # 바이너리 포맷 정규 명세서 (영문 / 국문)
├── CMakeLists.txt / Makefile  # CMake 및 Make 빌드 구성 (CUDA sm_70 + 호스트 전용 모드 지원)
└── LICENSE                    # Apache-2.0 라이선스
```

---

## 빌드 및 빠른 시작

### 1. Python 및 호스트 C++17 자체 검증 (GPU 불필요)

```bash
python3 python/vtq_codec.py --self-test

cmake -S . -B build -DVTQ_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 2. Volta `sm_70` CUDA 인코더 라이브러리 및 GPU 셀프 테스트 빌드

`libvtq_enc.so`는 `extern "C"` ABI로 `vtq128_encode_bf16`, `vtq128_encode_f16`, `vtq128_encode_f32`, `vtq128_encode_q8_0`, `vtq128_encode_f32_ldlq`를 모두 제공합니다.

```bash
# Make 사용 시:
make all
./vtq_enc_test 0

# CMake 사용 시:
cmake -S . -B build -DVTQ_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --parallel
./build/vtq_enc_test 0
```

### 3. `BF16` / `FP16` / `Q8_0` GGUF 마스터 모델을 `VTQ 1.0` GGUF v3로 멀티 GPU 변환

첫 번째 샤드(`*-00001-of-0000N.gguf`)만 지정하면 나머지 코어 샤드를 자동 탐색하며, 출력 샤드 단위로 스트리밍 변환해 호스트 RAM 점유율을 낮게 유지합니다(Make 빌드 시 `--lib ./libvtq_enc.so`, CMake 빌드 시 `--lib ./build/libvtq_enc.so` 지정).

```bash
python3 tools/convert_qwen4_vtq.py \
  --src /path/to/model-BF16-00001-of-00004.gguf \
  --lib ./libvtq_enc.so \
  --out-dir /path/to/output-VTQ-5.1bpw \
  --tier 5.1bpw \
  --gpus 0,1,2,3

# 공유 `.reader.lock` 임대를 유지한 채 서빙 엔진 실행 (`{}` 자리에 버전 고유 첫 번째 샤드 경로를
# 치환하며, 다중 샤드 적재 및 서빙 중 `--keep-versions` 정리가 해당 버전을 삭제하지 않도록 보호):
python3 tools/convert_qwen4_vtq.py --exec-serving /path/to/output-VTQ-5.1bpw -- ./vx serve {} --stages auto

# 또는 현재 활성 버전의 첫 번째 샤드 경로만 조회 (Python 로더에서는 `with hold_serving_version(out_dir):` 사용):
python3 tools/convert_qwen4_vtq.py --resolve-serving-path /path/to/output-VTQ-5.1bpw
```

> **구형 평면(비버전) 체크포인트 전환 안내:** 루트 디렉터리에 `.gguf` 샤드가 직접 놓인 구형 비버전 출력 디렉터리는 기존 서빙 스크립트가 구버전 루트 샤드를 계속 여는 문제를 방지하기 위해 인플레이스 덮어쓰기를 거부합니다. 새 `--out-dir`에 버전형 체크포인트를 게시한 뒤 서빙 진입점을 `--exec-serving`(또는 `--resolve-serving-path`)으로 전환해 주세요.

---

## 클린룸 출처 및 라이선스

**VTQ 1.0**은 고전 공개 수학 이론(실베스터 월시-아다마르 변환, 8차원 고셋 $E_8$ 격자 및 Conway & Sloane 1982 최근접 격자점 디코딩, Lloyd-Max 비선형 양자화, Cholesky LDL 오차 피드백)과 공개된 NVIDIA Volta `sm_70` PTX ISA 하드웨어 명세만을 기반으로 독자 설계·구현된 클린룸 프로젝트입니다.

본 저장소는 **[Apache License, Version 2.0](LICENSE)** 하에 배포됩니다.
