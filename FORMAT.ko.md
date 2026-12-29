# XQ v4.0 바이너리 포맷 명세서 (v2.2·v3.0과 100% 와이어 호환)

<p align="center">
  <a href="FORMAT.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="FORMAT.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="FORMAT.ja.md">日本語</a>
</p>

---

## 1. 코덱 패밀리 레지스트리

**XQ (Xceed Quantization) v4.0**은 공통 캘리브레이션·힐링 엔진(`XQ-Forge v4.0`)과 이식 가능한 매니페스트(`xq_manifest.json`)를 공유하면서 각 하드웨어 실리콘에 bit-exact로 특화된 양자화 규격 모음입니다(`v2.2`·`v3.0`과 100% 와이어 호환).

| 코덱 패밀리 | 포맷 ID | 타겟 실리콘 | 핵심 프리미티브 | 블록 / 슈퍼타일 |
|---|---|---|---|---|
| **`VXQ v1`** *(레거시 `VTQ 1.0`)* | `64..69` | NVIDIA Volta (`sm_70`) | 4-상태 `CCE8` + `0x6000` HMMA | `128` (`34..82 B`) ↔ `[8×128]` Quadpair |
| **`VXQ v2.1`** | `80..92` | NVIDIA Volta (`sm_70`) | 0-rotr `Q2`/`Q4` + `0x6000` Direct-HMMA (`0` `xsum`) | `128` (`8..98 B`) ↔ `[8×128]` Quadpair |
| **`ATXQ v2`** | `96..108` | Turing/Ampere (`sm_75/80/86`), Ada `M<=16`, Hopper/Blackwell Sub-4, CPU (`AVX2/VNNI/AVX-512/NEON`) | 0-rotr `Q2`/`Q4` 정확 정수 `u8` 및 `0-xsum` `s8` (소비자·DC/WS 전 기종 `1.00×` 무제한 INT8 IMMA) | `128` (`8..98 B`) ↔ `[8×128]` `AdaPair-S8` |
| **`TXQ v1`** | `112..117` | 전체 GPU (`sm_70..sm_120a`) 및 CPU 타겟 (`1.5..4.0 bpw`) | 에지 인덱싱 `W=16` 테일바이팅 순수-INT8 `IH4` (`[-30..+30]`, `1-IMAD`, `0` LUT, `0` FP16 ALU, `0` 2D 출력 아다마르) | `[16×16]` (`48..128 B`, `16B` 정렬) → `[16×32]` INT8 IMMA 슈퍼타일 |
| **`AXQ v1`** | 정책 + `FP8`/`ATXQ`/`TXQ`/`BXQ-FP4` | NVIDIA Ada (`sm_89`) | Dual-8 (`M<=16` `AdaPair-S8`/`TXQ`; `M>16` 소비자 `FP8 accF16` `2.00×` vs. DC/WS `FP8 accF32`) | `128` / `[8×128]` / `[16×16]` |
| **`HXQ v2`** | 정책 + `FP8`/`ATXQ` | NVIDIA Hopper (`sm_90a`, H100 `50 MiB` L2 / H200 `60 MiB` L2) | 루프라인 인지 TMA + `WGMMA_FP8` / `WGMMA_FP16_accF32_RS` (H200 `4.8 TB/s`용 `ATXQ-Q2` `T4.0-Fast`) | `128` / `[8×128]` |
| **`BXQ v1.3`** | `39, 40, 70, 71` | NVIDIA Blackwell (`sm_100a` B200, `sm_103a` B300 Ultra `K=96`, `sm_120a` PRO/GeForce) 및 Rubin | 네이티브 `MXFP4` (`id=39`, `17 B/32` = `4.250 bpw`, `H-MultiScale` + 2-Term), `NVFP4` (`H-MultiScale` + 2-Term `W4A4`), `MXFP6-E2M3` (WS/DC `1.00×`), `MXFP8` (소비자 `sm_120a` `2.00×` 공짜 `accF32`) | `32` (`17 B`) ↔ `136 B` SP / `64` (`36 B`) ↔ `288 B` SP / `32` (`25 B`) ↔ `200 B` SP |
| **`XQ-KV v2`** | 비대칭 KV | 전체 GPU 및 CPU 백엔드 | 온라인 헤드별 평균 중심화(`+0 B/tok`): `R_128` `k4_rot_centered` (`80 B`), 구면 Lloyd-Max `2/3/4b` + 1-bit QJL (`52/68/84 B` K), `val_centered` (`34/50/66 B` V); v1 `NVFP4+QJL` (`92/180 B`); 무손실 `FP32/FP16` Query | `128`-차원 K = `52/68/80/84/92 B`, V = `34/50/66 B`; `256`-차원 K = `180 B` |

---

## 2. 규범 13-티어 분할 트렐리스 표 (`VXQ v2.1` & `ATXQ v2`)

모든 티어는 다음 불변식을 만족합니다.
- 분기 상한 $k_{S,c} \le 8$ (4가중치 스텝당 최대 `256` 분기).
- 정확 정수 중심: $\text{max\_u8} = 2 \cdot \text{center\_u8}$ (소수 바이어스 잔차 `0.00000`).
- `s8_bias = 128 - center_u8`: **동일한 비트스트림**에서 정확한 `u8` 코드를 대칭 부호 `int8` ($[-\text{center\_u8}, +\text{center\_u8}]$, $|\text{s8}| \le 120$)로 변환.
- `AVX2 Safe`: $\text{max\_u8} \le 128 \implies 2 \cdot \text{max\_u8} \cdot 127 \le 32{,}767$이므로 `T0.5`~`T5.0` 및 `T4.0-Fast` 전 11티어에서 `vpmaddubsw` 16비트 포화가 절대 발생하지 않습니다.

| 티어 | 이름 | `bpw` | Coarse | `L` | `kS_c` | `f` | `sc` | `delta` | `center_u8` | `max_u8` | `s8_bias` | `AVX2 Safe` | 128원소 페이로드 (`RowF32` / `Blk128F16`) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `0` | `T0.5` | `0.5` | `Q2` | `16` | `2` | `0` | `1` | `0` | `15` | `30` | `113` | 예 | `8 B` / `10 B` |
| `1` | `T1.0` | `1.0` | `Q2` | `32` | `4` | `0` | `1` | `0` | `15` | `30` | `113` | 예 | `16 B` / `18 B` |
| `2` | `T1.5` | `1.5` | `Q2` | `24` | `6` | `0` | `1` | `0` | `15` | `30` | `113` | 예 | `24 B` / `26 B` |
| `3` | `T2.0` | `2.0` | `Q2` | `32` | `8` | `0` | `1` | `0` | `15` | `30` | `113` | 예 | `32 B` / `34 B` |
| `4` | `T2.5` | `2.5` | `Q2` | `24` | `6` | `1` | `1` | `6` | `18` | `36` | `110` | 예 | `40 B` / `42 B` |
| `5` | `T3.0` | `3.0` | `Q4` | `32` | `8` | `1` | `1` | `8` | `34` | `68` | `94` | 예 | `48 B` / `50 B` |
| `6` | `T3.5` | `3.5` | `Q2` | `24` | `6` | `2` | `1` | `4` | `21` | `42` | `107` | 예 | `56 B` / `58 B` |
| `7` | `T4.0` | `4.0` | `Q4` | `32` | `8` | `2` | `1` | `4` | `36` | `72` | `92` | 예 | `64 B` / `66 B` |
| `8` | `T4.5` | `4.5` | `Q4` | `24` | `6` | `3` | `1` | `4` | `44` | `88` | `84` | 예 | `72 B` / `74 B` |
| `9` | `T5.0` | `5.0` | `Q4` | `32` | `8` | `3` | `1` | `4` | `44` | `88` | `84` | 예 | `80 B` / `82 B` |
| `10` | `T5.5` | `5.5` | `Q2` | `24` | `6` | `4` | `3` | `4` | `75` | `150` | `53` | 아니오 (`i16`/VNNI) | `88 B` / `90 B` |
| `11` | `T6.0` | `6.0` | `Q4` | `32` | `8` | `4` | `3` | `4` | `120` | `240` | `8` | 아니오 (`i16`/VNNI) | `96 B` / `98 B` |
| `12` | `T4.0-Fast` | `4.0` | `Q2` | `32` | `8` | `2` | `1` | `4` | `21` | `42` | `107` | 예 | `64 B` / `66 B` |

---

## 3. 규범 0-rotr 대수 스텝 생성기

위상 곱셈 상수(`phase = st & 3`):
- `K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}`
- `K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}`

32비트 트렐리스 상태 `x`에서 LUT와 공유 메모리 없이 4바이트 패킹 coarse 값 `cv`를 계산합니다.
- **`Q2` (`1-IMAD`, `[0..30]`, 정확 중심 `15`)**:
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
  ```
- **`Q4` (`2-IMAD`, `[0..60]`, 정확 중심 `30`, Irwin-Hall 가우시안 꼬리 `3.19σ`)**:
  ```c
  uint32_t A  = x * K0[phase];
  uint32_t B  = x * K1[phase];
  uint32_t cv = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu))
              + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
  ```

결합 스텝 코드 `q_u8 = sc * cv + delta * fv` (`0 <= q_i <= max_u8`):
- **FP32 역양자화**: `w_rot[i] = float(int(q_i) - center_u8) * d`
- **Volta `0x6000` Direct-HMMA (`0` `xsum`)**: `__hsub2(__byte_perm(q_u8, 0x60006000u, sel), 0x6000 + center_u8)`로 정확한 $0.5 \cdot (q_i - \text{center\_u8})$ FP16 생성.
- **Blackwell `0x4C00` Direct-HMMA (`0` `xsum`)**: `__hsub2(__byte_perm(q_u8, 0x4C004C00u, sel), 0x4C00 + center_u8)`로 무오버플로우 `f16-acc`용 $(1/64) \cdot (q_i - \text{center\_u8})$ 생성.
- **무-`xsum` 대칭 `s8`**: `s8 = (q_u8 + splat(128 - center_u8)) ^ 0x80808080u`.

---

## 4. 2계층 전 토폴로지 레이아웃 & Open-Start 워프 체이닝 128원소 스트림

### 4.1 계층 1 표준 128원소 블록
선택적 `[2 B FP16 스케일 d]`(`ScaleMode::Blk128F16`일 때) 뒤에 4개의 연속된 32가중치 쿼터 `q = 0, 1, 2, 3`이 배치됩니다.
- 각 쿼터는 `[qtr_coarse_b coarse 바이트 | qtr_fine_b 평면 fine 바이트]`로 패딩 비트 없이 구성됩니다.
- 4개 쿼터는 하나의 끊김 없는 **Open-Start 32스텝 트렐리스 체인**을 이룹니다(`q = 0`은 `prev_tail = 0` 시작; `q = 1, 2, 3`은 `q - 1`의 `prev_tail`을 승계).
- **스텝-열 전단사 매핑 (`q = 0..3`, `st = 0..7`)**:
  - `VXQ` (Volta Quadpair): `col128(q, st) = (st < 4) ? (16*q + 4*st) : (64 + 16*q + 4*(st - 4))`
  - `ATXQ` (`AdaPair-S8`): `col128(q, st) = ((st >> 1) << 5) + ((st & 1) << 4) + (q << 2)`

### 4.2 계층 2 사전 스위즐링 `[M = 8 × K = 128]` 슈퍼타일 (`+0 B`, 병합 SOA & 정렬 스케일 플레인)
적재 시 순수 `memcpy`로 변환됩니다($r \ge 8\lfloor M/8 \rfloor$ 꼬리 행은 표준 행 우선 유지):
- **`VXQ` Quadpair**: `lane = ((j >> 2) << 4) | (q << 2) | (j & 3)`, `prev_chain_lane(lane) = (lane & ~12) | (((q - 1) & 3) << 2)`.
- **`ATXQ` `AdaPair-S8`**: `lane = (j << 2) | q`, `prev_chain_lane(lane) = (lane & ~3) | ((q - 1) & 3)`.
- **병합 SOA 페이로드 서브플레인**: 2의 거듭제곱 쿼터 크기(`T0.5`, `T1.0`, `T2.0`, `T4.0`, `T4.0-Fast`: `2, 4, 8, 16 B`)는 레인당 인터리브 저장(`1× LDG.16/32/64/128`)되며, 비-2의 거듭제곱 티어(`T1.5`, `T2.5`, `T3.0`, `T3.5`, `T4.5`, `T5.0`, `T5.5`, `T6.0`: `6, 10, 12, 14, 18, 20, 22, 24 B`)는 32레인 coarse/fine 바이트를 연속 `32 × {2, 4, 8, 16 B}` SOA 서브플레인으로 분리해 모든 워프 로드가 100% 병합됩니다(가중치 SMEM `0 B`, C++↔Python 비트 일치).
- **128B 정렬 분리 스케일 플레인 (`+0 B`, `pack_atxq_matrix_adapair_aligned`)**: `ATXQ` `ScaleMode::Blk128F16`에서 선택적 적재 시 스케일 분리를 사용하면 `[M/8 × nb]` 슈퍼타일 페이로드(`T2.0`/`T4.0`/`T4.0-Fast` 기준 `128 B` 정렬)와 별도의 `[M × nb × 2 B]` FP16 스케일 플레인(및 꼬리 행)을 배치해 총 바이트 증가 `+0 B`로 `528 B` 5-캐시라인 걸침을 제거합니다.
- **워프 체이닝 레지스터 복원**: 각 레인은 자기 쿼터만 로드하고 `shfl_tail = __shfl_sync(0xFFFFFFFFu, my_tail, prev_chain_lane(lane))` 1회로 `prev_tail = (q == 0) ? 0u : shfl_tail`을 복원합니다. 프로덕션 참조 CUDA GEMV/GEMM 커널은 `include/xq/vxq_kernels.cuh`(`sm_70`) 및 `include/xq/atxq_kernels.cuh`(`sm_80..sm_120a`, XOR 스위즐 이중 버퍼 `SMEM-X`)에 패키징되어 있습니다.

---

## 5. `TXQ v1` 초저비트 에지 인덱싱 `W=16` 순수-INT8 `IH4` 트렐리스 (`IDs 112..117`)

**2D 출력 아다마르 0회**, **LUT 0개**, **FP16 ALU 0회**, 그리고 **100% 무제한 INT8 IMMA**(`mma.m16n8k32.s8.s8`)를 위해 설계된 `1.5–4.0 bpw` 초저비트 규격입니다.

| 포맷 ID | 이름 | 공칭 `bpw` | `kS` (비트/페어) | 정점 폭 `M_BITS` | 상태 수 `S` | 타일 크기 (`[16×16]` = 256가중치) | 워드 수 (`u32`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `112` | `TXQ_T1.5` | `1.5` | `3` | `13` | `8,192` | `48 B` (`16B` 정렬) | `12` |
| `113` | `TXQ_T2.0` | `2.0` | `4` | `12` | `4,096` | `64 B` (`16B` 정렬) | `16` |
| `114` | `TXQ_T2.5` | `2.5` | `5` | `11` | `2,048` | `80 B` (`16B` 정렬) | `20` |
| `115` | `TXQ_T3.0` | `3.0` | `6` | `10` | `1,024` | `96 B` (`16B` 정렬) | `24` |
| `116` | `TXQ_T3.5` | `3.5` | `7` | `9` | `512` | `112 B` (`16B` 정렬) | `28` |
| `117` | `TXQ_T4.0` | `4.0` | `8` | `8` | `256` | `128 B` (`16B` 정렬) | `32` |

- **무위상 1-IMAD `IH4` 페어 디코더 (`[-30..+30]`, 정확 중심 `30`, $\sigma = \sqrt{85} \approx 9.2195$, AVX2 `vpmaddubsw` 안전)**:
  ```c
  uint32_t h  = (cw16 & 0xFFFFu) * 0x9E3779B1u;
  uint32_t a  = h - 15u * ((h >> 4) & 0x0F0F0F0Fu);   // [0..30] 4바이트
  uint32_t p  = a + (a >> 16);                        // byte0, byte1 in [0..60]
  uint32_t u4 = byte_perm(p0, p1, 0x5410u);           // [0..60] u8 x 4
  uint32_t s4 = (u4 + 0x62626262u) ^ 0x80808080u;     // [-30..+30] 대칭 int8 x 4, 0 xsum!
  ```
- **풀-애벌랜치(Full-Avalanche) 테일바이팅 원형 링 비트 순서 (`0.000 bpw` 상태 오버헤드)**:
  - 각 `[16×16]` 타일은 `128`개 가중치 페어(`j = 0..127`, 행 우선)로 구성됩니다. 심볼 `syms[j]`(`kS`비트)는 `128 * kS`비트 링의 비트 오프셋 `(127 - j) * kS`(`N_WORDS = 4 * kS`개 `uint32_t` 워드)에 패킹됩니다.
  - 따라서 에지 코드워드 `cw[j] = (prev_state << kS) | syms[j]`는 최신 `syms[j]`를 **최하위 `kS`비트**에 배치해 `cw * 0x9E3779B1u`의 32비트 전체로 곱셈 캐리가 완전 전파됩니다.
  - 단 1회의 32비트 퍼널 시프트 `bits = ring32((126 - j) * kS)`로 연속 2개 코드워드를 분기 없이 동시 추출합니다(`cw[j] = (bits >> kS) & 0xFFFFu`, `cw[j+1] = bits & 0xFFFFu`).
- **1D `R_128` 행 정규화 기하 (`0` 2D 출력 아다마르)**:
  - 가중치는 입력 차원 `K`로만 회전(`1D R_128`)하고 출력 행별 스케일(`RowF32`, `K=4096` 기준 `+0.008 bpw`)로 정규화합니다.
  - 인접한 두 `[16×16]` 타일이 정확히 하나의 `[16×32]` `mma.m16n8k32.s8.s8` A-피연산자 슈퍼타일을 이루며 워프 레지스터에서 직접 디코딩됩니다(`include/xq/txq_kernels.cuh`, 가중치 SMEM `0 B`, `0 B` 스필).

---

## 6. 정규직교 월시-아다마르(Walsh-Hadamard) 기저 (`R_64`, `R_128`, `R_256`)

블록 크기 $N \in \{64, 128, 256\}$에 대해 $\tilde{w} = \frac{1}{\sqrt{N}} H_N (s_N \odot w)$, $w = s_N \odot (\frac{1}{\sqrt{N}} H_N \tilde{w})$:
- `S64  = {0xD4B26E19u, 0x71E8A34Du}` (`1/sqrt(64) = 0.125f` 정확)
- `S128 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u}`
- `S256 = {0xD4B26E19u, 0x71E8A34Du, 0x2B95C6E4u, 0x8F4359B2u, 0x5A3C9E61u, 0xC61D4B8Au, 0x93E7205Cu, 0x38A5F147u}` (`1/sqrt(256) = 0.0625f` 정확)

---

## 7. `BXQ v1.3` 마이크로스케일 부동소수점 포맷 & 실리콘 아틀라스 디스패치 정책

1. **`BXQ-MXFP4` (`id = 39`, `32`원소 = `17 B` = `4.250 bpw`)**:
   - `[1 B UE8M0 공유 2의 거듭제곱 스케일 (exp + 127)] + [16 B 패킹 FP4 E2M1 니블]` — 표준 `GGML_TYPE_MXFP4` 분할-하프 니블 순서(`i = 0..15`에 대해 `byte[1 + i] = lo(elem[i]) | (hi(elem[i + 16]) << 4)`).
   - 곡률 가중 **`H-MultiScale` (`de ∈ {0, -1, -2}`, `+0 B`, `encode_block_mxfp4_hmultiscale` / `xq_encode_bxq_mxfp4_cuda`)** 및 선택적 2-Term 잔차(`quant_block_mxfp4_twoterm`)로 인코딩; 계층 2 **`MXFP4-SP`** `[8×32] = 136 B` (`8 B` 스케일 + `128 B` 니블, `pack_bxq_mxfp4_sp`).
   - `B200` (`sm_100a`)에서 `MXFP4`는 `NVFP4` 대비 TDP 여유로 더 높은 부스트 클럭(`+97 MHz`)을 유지하며, `B300` (`sm_103a`)에서는 네이티브 `Ultra K=96` (`k_size=1<<31`)을 디스패치합니다.
2. **`BXQ-FP4` (`id = 40`, `64`원소 = `36 B` = `4.500 bpw`)**:
   - `[4 B UE4M3 블록 스케일(16원소당 1 B)] + [32 B 패킹 FP4 E2M1 니블]` + 텐서당 FP32 `scale2`.
   - 무회전 곡률 가중 **`H-MultiScale` (`divs = {6.0, 4.0, 5.0, 3.0, 2.5}`, `+0 B`)**로 인코딩; 계층 2 **`NVFP4-SP`** `[8×64] = 288 B` (`32 B` 스케일 + `256 B` 니블).
   - **2-Term 잔차 `W4A4`**: 활성화 $A \approx s_2 (Q_1 S_1 + Q_2 S_2)$를 동일 `scale2` 공유 2개 `36 B` 항으로 인코딩하고 가중치는 1회만 읽습니다.
   - **Blackwell Ultra `sm_103a` (`B300`)**: 네이티브 `Ultra K=96` (`k_size=1<<31`) `NVFP4`/`MXFP4` Tensor Core 명령어와 `2×` `MUFU.EX2`(`227 KiB` SMEM 상한)를 디스패치합니다.
3. **`BXQ-FP6` (`id = 71`, `MXFP6-E2M3`, `32`원소 = `25 B` = `6.250 bpw`)**:
   - `[1 B UE8M0 2의 거듭제곱 스케일] + [24 B 밀집 패킹 6비트 E2M3 코드]` (3바이트 리틀엔디안 `w24`당 4개 코드, 패딩 비트 0, 최대 크기 `7.5`).
   - 계층 2 **`MXFP6-SP`** `[8×32] = 200 B` (`8 B` 스케일 + `192 B` 코드).
   - **소비자 `sm_120a` 퓨즈 가드**: Blackwell 데이터센터(`sm_100a`/`sm_103a`) 및 워크스테이션(`RTX PRO 6000..4000`)에서는 `1.00×` 정속 동작하지만, 소비자 GeForce `sm_120a`에서는 `0.50×`로 제한되므로 `>= 6 bpw`를 자동으로 정속 `MXFP8`로 라우팅합니다.
4. **`BXQ-FP8` (`id = 70`, `MXFP8`, `32`원소 = `33 B` = `8.250 bpw`)**: `[1 B UE8M0] + [32 B E4M3FN]`.
   - 소비자 GeForce `sm_120a` (`RTX 5090..5060`)에서 블록 스케일 `MXFP8` (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...f32.e4m3.e4m3.f32.ue8m0`)은 정확한 FP32 누산을 유지하면서 **`1.00×` 무제한(일반 `FP8 accF32` 대비 `2.00×` 가속)**으로 동작합니다(`sm_120a` SMEM 상한 `99 KiB`).

---

## 8. `XQ-KV v2` 온라인 평균 중심화 비대칭 KV 캐시 (`head_dim = 128` 및 `256`)

- **온라인 헤드별 평균 중심화 (`RunningHeadMean128`, `+0 B/토큰`)**: 스트리밍 Welford 평균 $\mu_K, \mu_V \in \mathbb{R}^{128}$를 헤드당 1회 추적해(`+0 B/토큰`) 회전·양자화 전에 거대한 DC 채널 바이어스를 제거하고, 쿼리 헤드당 스칼라 $q \cdot \mu_K$를 1회 정확 합산합니다.
- **`head_dim = 128` 평균 중심화 회전 Group-32 INT4 (`80 B`, FP16 `256 B` 대비 `-68.8%`)**: 정규직교 $R_{128}(k - \mu_K)$ 후 `4 × 32`-원소 비대칭 4비트 그룹(`16 B` FP16 스케일/최솟값 + `64 B` 패킹 니블; `encode_key_head128_k4_rot_centered` / v1 `encode_key_head128_k4_rot`).
- **`head_dim = 128` 평균 중심화 구면 Lloyd-Max + 1-bit QJL Key (`2/3/4-bit`: `52 B / 68 B / 84 B`)**: $R_{128}(k - \mu_K)$ 정규화 좌표를 정확한 $\text{Beta}((d-1)/2, (d-1)/2)$ 구면 Lloyd-Max 코드북(`sphere_lloyd_centroid` / `kSphereLloyd{2,3,4}`: `32/48/64 B` 패킹 코드)으로 양자화하고 `20 B` (`5 × u32`) QJL+메타데이터 트레일러(`qjl5[0..3]` = `16 B` 1-bit Rademacher 부호, `qjl5[4]` = 하위 16b `FP16 unit_scale` | 상위 16b `FP16 residual_scale` $\sqrt{\pi / 256}\|r\|_2$; 총 `32/48/64 + 20 = 52/68/84 B`; `encode_key_head128_tq_qjl_centered`)를 결합합니다.
- **`head_dim = 128` 평균 중심화 구면 Lloyd-Max Value (`2/3/4-bit`: `34 B / 50 B / 66 B`)**: $R_{128}(v - \mu_V)$를 양자화(`encode_val_head128_centered`)하며, FlashAttention 단일 최종 역회전 항등식(`decode_val_head128_centered_rot`: 전 토큰 회전 Value 누산 후 에필로그에서 $R_{128}^{-1}$ + $\mu_V$ 1회 적용)을 지원합니다.
- **`head_dim = 128` & `256` 비편향 `NVFP4 + QJL` (`92 B` / `180 B`)**: 정규직교 $H_{128}$/$H_{256}$ + `NVFP4`(`16`-원소 `UE4M3`) + 1-bit Rademacher QJL 잔차(`encode_key_head128_nvfp4_qjl`, `encode_key_head256_nvfp4_qjl`).
- Query `Q`는 항상 무손실 FP32/FP16을 유지합니다(`Q` 이중 양자화 금지).

---

## 9. `XQ-Forge v4.0` 캘리브레이션·`+0 B` 근접 힐링·`PV-XQ v4` 및 레거시 `VTQ 1.0` 호환성

- **`XQ-Forge v4.0` 0단계 — 무비용 동변(Equivariant) SwiGLU 이상치 스케일링 (`xq.forge.transforms`, `+0 B`, 런타임 `0` FLOP)**:
  - `RMSNorm` 가중치 흡수 없이(잔차 스트림 이상치가 `128`열 회전 블록 전체로 번지는 현상 차단) 이상치 중간 FFN 채널(`rms > threshold * median`, 기본 `alpha=0.35, threshold=8.0, max_scale=3.5`)만 정확한 SwiGLU 동변식 `W_up' = W_up / s[:, None]`, `W_down' = W_down * s[None, :]`로 스케일링합니다.
- **`XQ-Forge v4.0` 1단계 — `Beam-32 / Lookahead-6` GPU 인과 LDLQ + 정확 단조 전체-헤시안 BCD (`xq_forge_v4_block128_cuda`, `xq.forge.bcd`, `xq_encode_txq_w16_fisher_cuda`)**:
  - 대각 헤시안 에너지 내림차순으로 블록(`TXQ` `block_size=16`, `VXQ`/`ATXQ` `block_size=128`)을 정렬(Block-ActOrder)하고, 불변 역-콜레스키 인수(`reverse_cholesky_ldlq_factors`)와 풀랭크 캘리브레이션(`N / K >= 10×`)으로 슈어 보완 블록-LDLQ 및 비대칭 GPTAQ 층간 드리프트 보정(`asym_alpha = 0.25`)을 수행합니다.
  - 각 `128`열 블록(`VXQ`/`ATXQ`) 내부에서는 `k_xq_block128_causal_ldlq_v4`가 전 32레인 워프 상주 `Beam-32 / Lookahead-6` + 레인당 Top-3 워프 바이토닉 병합(`0 B` 스필, `~6.4–6.9 KiB` SMEM)과 선택적 초기 정밀 스케일 `d_init_sc`를 실행한 뒤, 증분 전체-헤시안 블록 좌표 하강(`RH = (W_star - Q_cur) @ H_bcd`, `VXQ`/`ATXQ` `block_rows=1` 및 `TXQ` `[16×16]` 타일 `block_rows=16` 원자적 단조 수용)과 `+0 B` 공동 블록 스케일 재최적화(`heal_block_scales_joint_hessian`) 또는 폐형식 행 스케일 해(`heal_row_scales_hessian`)로 마감합니다.
  - **144-블록 엔진 융합 혼합비트 할당기 (`build_144_engine_fused_groups`)**: VRAM 상주 레이어에서 `{attn_output}` 및 `{ffn_down}`을 분리해 레이어당 4개 독립 그룹(`{QKV}`, `{Wo}`, `{Gate+Up}`, `{Down}` × `L` 레이어 = 36레이어 기준 `144` 그룹)으로 할당하면서도 `0` 추가 커널 런치로 100% 융합 GPU 디스패치(`attn_homog`·`ffn_homog_gated`)를 유지합니다.
- **`XQ-Forge v4.0` 2단계 — `+0 B` 근접(Proximal) E2E Forward-KL 힐링 + 정확 2차 가우스-뉴턴 신뢰영역 `PV-XQ v4` (`xq.forge.e2e_heal`, `xq.forge.pv_xq`)**:
  - 기존 스케일·RMSNorm 게인을 무차원 승수 게인(`scale_eff = scale0 * clamp(g, 0.5, 1.5)`), 전체 어휘 Top-K + 잔여 꼬리 Forward-KL(`KL(P_T || P_S)`), 근접 L2 앵커(`prox_lambda = 5e-3`)로 최적화한 뒤, **`PV-XQ v4`**에서 토큰 평균 손실 $\mathcal{L} = \frac{1}{N_{\text{tok}}}\sum_{t=1}^{N_{\text{tok}}}\ell_t$(토큰별 출력 기울기 $u_t = \partial\ell_t/\partial y_t$, 평균 손실 역전파 기울기 $g_{y,t} = \frac{1}{N_{\text{tok}}} u_t = \partial\mathcal{L}/\partial y_t$, 평균 가중치 기울기 $g_W = \frac{1}{N_{\text{tok}}}\sum_t u_t x_{\text{rot},t}^\top$)에 대한 $N_{\text{tok}}$-불변 가우스-뉴턴 대각 곡률 $H_{ij} = \mathbb{E}[u_i^2]\,\mathbb{E}[x_{\text{rot},j}^2] = (\sum_t g_{y,t,i}^2)(\sum_t x_{\text{rot},t,j}^2)$(힐링 근방 True-Fisher `F_out` 가이드 포함) 기반 감쇠 자연-뉴턴 이산 재인코딩(`VXQ [1,128]` 및 `TXQ [16,16]`), 전역 수락 상한이 결합된 엄격 2차 신뢰영역 게이트 $\langle g_W, \Delta W \rangle + \frac{\gamma}{2}\sum H_{ij}\Delta W_{ij}^2 < 0$ ($\gamma = 1.5$), 그리고 PV 후 스케일/노름 폴리싱을 수행합니다 — **추가 와이어 바이트 `+0 B`, 런타임 추가 FLOP `0`**.
- **비트 일치 `TXQ v1` CUDA 디코드 경로 (`include/xq/txq.h` & `txq_kernels.cuh`)**:
  - CUDA 경로에서 `decode_4wt_u8`는 `PRMT` 우선 바이트 재배열(`__byte_perm(a0, a1, 0x5410u) + __byte_perm(a0, a1, 0x7632u)`, 캐리 0으로 `[0..60]` 정확 계산)을 수행하고 `decode_4wt_s8`가 대칭 부호형 `int8` `[-30..+30]`로 변환합니다. 본 저장소 레퍼런스 커널(`include/xq/txq_kernels.cuh`)은 부호형 `__dp4a(int, int, ...)`(4-워프 축소, 별도 `sum_a` 보정 없음) 및 `mma.m16n8k32.s8.s8`을 실행하며, 하위 런타임(`CUDAXceed` 등)은 `decode_4wt_u8`를 비부호 가중치 `dp4a.u32.s32`와 블록당 1회 `30 · sum_a` 바이어스 보정(`W=8/SK=3`)에 직결해 규범 `[-30..+30]` 스펙과 비트 단위 완전 일치를 유지할 수 있습니다.
- **레거시 `VTQ 1.0` (`VXQ v1`) 호환성**: `include/vtq/vtq.h` 헤더는 `include/xq/vxq_v1.h`로 포워딩되며 `VTQ 1.0`(`GGUF Types 64..69`, 4-상태 `CCE8`, `R_64` 이중 블록 WHT, `Quadpair` 스위즐)과 100% 바이너리·API 하위 호환을 유지합니다.
