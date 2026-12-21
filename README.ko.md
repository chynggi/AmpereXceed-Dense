# AmpereXceed-Dense (`axd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

**AmpereXceed-Dense (`axd`)**는 **NVIDIA Ampere (`sm_86` GeForce RTX 30시리즈 / A4000–A6000 및 `sm_80` A100 / CMP 170HX)** 전용으로 설계된 네이티브 C++20 / CUDA 추론 엔진입니다. **Muse-Glimmer-1.5-30B** 및 범용 Dense LLM/VLM의 **공식 `FITQ 1.0` (`.fitq`)**과 **`FITQ-128` (`.gguf`)** 포맷을 모두 네이티브로 지원하며, 저용량 VRAM 환경에서도 **극한 3-Way 하이브리드 오프로딩(`Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`)** 성능을 극한까지 끌어올립니다.

소비자용 **12GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM)** 단일 카드에서 **27.85B Dense 30B 모델(`Muse-Glimmer-1.5-30B`)**을 **100% 무손실(`--no-relax`) `DFlash-2` 투기적 디코딩**으로 최대 **`80.68 tok/s` (영문)** / **`78.76 tok/s` (한국어)**, **순수 AR (`M=1`) `11.39–12.72 tok/s`**, 그리고 **4K–32K 순수 프리필 `534.6–598.8 tok/s`** 속도로 구동합니다.

![AmpereXceed-Dense RTX 3060 12GB 벤치마크](docs/bench_sm86_rtx3060.png)

---

## RTX 3060 12GB (`sm_86`) 표준 벤치마크 결과

아래 모든 수치는 표준 **`sparkDash` EN** 및 **`sparkDash-KO`** 프롬프트 세트 기준으로 실측했습니다(**Best-of-3**, `--reps 3`, `--no-relax` 100% 무손실, 디코드 `--ctx 8192`, `4K / 16K / 32K` 순수 프리필 `--ctx 32832`).

- **측정 시스템**: NVIDIA GeForce RTX 3060 12GB (`sm_86`, 28 SMs, GDDR6 ~325 GB/s, PCIe 3.0 x16 ~13.16 GB/s, Windows WDDM) + AMD Ryzen Threadripper 2970WX (물리 24코어 / 48스레드, 4 NUMA 노드, DDR4).
- **대상 모델**: `Muse-Glimmer-1.5-30B` (`27.85B` Dense 텍스트 파라미터, `52L`, `H=6656`, `FFN=19968`) + VRAM 상주 `DFlash-2` 드래프터 (`5L`, `B=16`, `1.23 GiB`).
  - **공식 `FITQ 1.0` (`.fitq`)**: 텍스트 디코더 `11.09 GiB` (**실효 `3.42 bpw`**; `Attn=t3p5/t4/t5`, `FFN=t2p5/t3/t3p5`, `Head=plain8`, `Embed=int8row`).
  - **`FITQ-128` (`.gguf`)**: `12.10 GiB` (**실효 `3.73 bpw`**; `Attn=FITQ_T4`, `FFN=FITQ_T3P5`).

### 1. 순수 AR 디코드 (`M=1`, `--drafter none`, `T=0.0`, 100% 무손실)

| 구성 | 포맷 및 비트율 | FFN 3-Way 배치 (`VRAM / DMA / CPU`) | 처리량 (Best-of-3) | 베이스라인 대비 배속 |
|---|---|---|---:|---:|
| 베이스라인 `v0.5.0` | `.gguf` (`3.73 bpw`) | 하이브리드 오프로드 (`v0.5.0`) | `5.89 tok/s` | `1.00×` |
| 최적화 `FITQ-128` | `.gguf` (`3.73 bpw`) | `73.9%` / `11.4%` / `14.8%` | `9.16 tok/s` | `1.56×` |
| **공식 `FITQ 1.0`** | **`.fitq` (`3.42 bpw`)** | `88.8%` / `6.4%` / `4.8%` | **`11.39 tok/s`** | **`1.93×`** (`.gguf` 대비 `+24.3%`) |
| **공식 `FITQ 1.0` (피크)** | **`.fitq` (`3.42 bpw`)** | `91.2%` / `5.1%` / `3.7%` | **`12.72 tok/s`** | **`2.16×`** |

### 2. DFlash-2 투기적 디코딩 — `sparkDash` EN (`T=0.0`, `--no-relax`, 100% 무손실)

`DFlash-2` (`1.23 GiB`)를 VRAM에 상주시킨 상태에서 공식 `.fitq` (`3.42 bpw`)는 FFN의 **`64.8%`**를 정적 VRAM에 유지(`28.6%` DMA / `6.6%` CPU, CPU 부담 단 `0.43 GiB`)해 `.gguf` (`53.6–56.2%` VRAM, CPU `1.33–1.64 GiB`) 대비 전 항목 **`+10.1% ~ +19.1%`** 더 높은 디코드 처리량을 달성합니다.

| 프롬프트 (`sparkDash` EN) | 유형 | 베이스라인 `v0.5.0` (`.gguf`) | 최적화 `.gguf` (`3.73 bpw`) | 공식 `.fitq` (`3.42 bpw`) | 무손실 여부 | 베이스 / `.gguf` 대비 |
|---|---|---:|---:|---:|:---:|---:|
| `structured_c1` (`1→200`) | 구조화 생성 | `31.32 tok/s` | `67.75 tok/s` (`E[τ]=15.88`) | **`80.68 tok/s`** (`E[τ]=15.94`) | 100% 무손실 | **`2.58×`** / **`+19.1%`** |
| `code_c1` (`binary_search`) | 코드 | `28.36 tok/s` | `60.76 tok/s` (`E[τ]=14.50`) | **`66.87 tok/s`** (`E[τ]=14.17`) | 100% 무손실 | **`2.36×`** / **`+10.1%`** |
| `prose_c1` (`hash-map`) | 산문 | `9.99 tok/s` | `18.16 tok/s` (`E[τ]=4.70`) | **`21.63 tok/s`** (`E[τ]=4.40`) | 100% 무손실 | **`2.17×`** / **`+19.1%`** |
| `json_c1` | 자유 JSON | `17.29 tok/s` | `29.78 tok/s` (`E[τ]=8.47`) | **`33.39 tok/s`** (`E[τ]=7.50`) | 100% 무손실 | **`1.93×`** / **`+12.1%`** |
| `json_guided_c1` | JSON 스키마 가이디드 | `18.20 tok/s` | `34.41 tok/s` (`E[τ]=8.47`, 유효) | **`40.30 tok/s`** (`E[τ]=8.23`, 유효) | 100% 무손실 | **`2.21×`** / **`+17.1%`** |

### 3. DFlash-2 투기적 디코딩 — `sparkDash-KO` (`T=0.0`, `--no-relax`, 100% 무손실)

| 프롬프트 (`sparkDash-KO`) | 유형 | 최적화 `.gguf` (`3.73 bpw`) | 공식 `.fitq` (`3.42 bpw`) | 무손실 여부 | `.fitq` vs `.gguf` |
|---|---|---:|---:|:---:|---:|
| `structured_c1` | 구조화 생성 (KO) | `56.85 tok/s` (`E[τ]=15.94`) | **`78.76 tok/s`** (`E[τ]=15.94`) | 100% 무손실 | **`+38.5%`** |
| `code_c1` | 코드 (KO) | `51.49 tok/s` (`E[τ]=14.50`) | **`59.43 tok/s`** (`E[τ]=12.75`) | 100% 무손실 | **`+15.4%`** |
| `prose_c1` | 산문 (KO) | `9.28 tok/s` (`E[τ]=2.68`) | **`14.66 tok/s`** (`E[τ]=2.97`) | 100% 무손실 | **`+58.0%`** |
| `json_c1` | 자유 JSON (KO) | `23.74 tok/s` (`E[τ]=8.79`) | **`33.73 tok/s`** (`E[τ]=7.73`) | 100% 무손실 | **`+42.1%`** |
| `json_guided_c1` | JSON 스키마 가이디드 (KO) | `32.30 tok/s` (`E[τ]=8.50`, 유효) | **`51.90 tok/s`** (`E[τ]=10.62`, 유효) | 100% 무손실 | **`+60.7%`** |

### 4. DFlash-2 샘플링 (`T=0.7`, 비편향 멀티-브랜치 SpecInfer, `--no-relax`, 100% 무손실)

공식 `.fitq` (`3.42 bpw`, Best-of-3) 기준 비편향 확률 검증(Unbiased SpecInfer) 결과:

| 세트 및 프롬프트 | 온도 | 처리량 (Best-of-3) | 라운드당 평균 수락 `E[τ]` | 분포 무손실 여부 |
|---|:---:|---:|---:|:---:|
| `sparkDash` EN — `code_c1` | `T=0.7` | **`68.70 tok/s`** | `14.50` | 100% 비편향 무손실 |
| `sparkDash` EN — `prose_c1` | `T=0.7` | **`19.68 tok/s`** | `3.92` | 100% 비편향 무손실 |
| `sparkDash-KO` — `code_c1` | `T=0.7` | **`65.92 tok/s`** | `14.50` | 100% 비편향 무손실 |
| `sparkDash-KO` — `prose_c1` | `T=0.7` | **`14.27 tok/s`** | `2.77` | 100% 비편향 무손실 |

### 5. Layer-First Super-Chunk 순수 프리필 (`--drafter none`, `4K / 16K / 32K`)

TTFT와 분리된 순수 프리필 처리량(`--prefill-only`, `sc_cap=4096, micro=256`, Best-of-3)입니다. 장문 프리필에서는 균일 128-원소 타일로 `rot_in=512` FWHT 오버헤드가 없는 `.gguf` (`FITQ-SP8`)가 7–12% 앞서는 반면, 두 포맷 모두 12GB VRAM에서 32K 컨텍스트까지 `467–599 tok/s`의 높은 프리필 속도를 유지합니다.

| 입력 길이 | 베이스라인 `v0.5.0` (Super-Chunk 미적용) | 최적화 `.gguf` (`3.73 bpw`, VRAM 70–73%) | 공식 `.fitq` (`3.42 bpw`, `--ctx 32832`, VRAM 83.0%) |
|---|---:|---:|---:|
| **`4K`** (`4,096 tok`) | `420.6 tok/s` | **`598.8 tok/s`** (`6.84 s`) | **`534.6 tok/s`** (`7.66 s`) *(`--ctx 4160` 시 `572.8 tok/s`)* |
| **`16K`** (`16,384 tok`) | — | **`548.1 tok/s`** (`29.89 s`) | **`498.5 tok/s`** (`32.87 s`) |
| **`32K`** (`32,768 tok`) | — | **`500.7 tok/s`** (`65.44 s`) | **`467.0 tok/s`** (`70.17 s`) |

---

## 핵심 아키텍처 및 Ampere 최적화

- **듀얼 네이티브 FITQ 엔진 (`.fitq` + `.gguf`)**:
  - **공식 `FITQ 1.0` (`.fitq`)**: Hessian 캘리브레이션 혼합 정밀도 컨테이너(`t2..t6`, `plain8` LM 헤드, `int8row` 임베딩, `exact` 비전) 직독 및 회전 경계(`lcm(rot_out, rot_in)`) 기반 비트-일치 3-Way FFN 가로 분할.
  - **`FITQ-128` (`.gguf`)**: 무캘리브레이션 Hadamard-128 트렐리스(`FITQ_T2..T5`), 코얼레싱 `FITQ-SP8` 슈퍼타일 및 GPU 내장 양자화기(`axd quantize`).
- **Ampere `sm_86` / `sm_80` Tensor Core 커널**:
  - **`128×64` 3-스테이지 `cp.async` + `ldmatrix` + 융합 `inv_rot128` INT8 IMMA** (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`) 커널로 `FITQ 1.0` 및 `FITQ-SP8` 프리필·투기적 검증(`R >= 8`) 가속.
  - **2-스테이지 `cp.async` `plain8` IMMA LM 헤드** (`R >= 8`) 및 대형 K 워프-레지스터 `rot512_a8` 활성화 양자화.
  - KV-Q8 / FP16 캐시를 지원하는 **`m16n8k16` FlashPrefill** FP16 Tensor Core 어텐션.
- **극한 3-Way 하이브리드 오프로딩 파이프라인**:
  - 레이어 내 **`Static VRAM || Depth-2 비동기 PCIe H2D DMA || 멀티-NUMA AVX2 CPU`** 동시 실행 및 **Zero-WDDM-Flush Mapped INT8 D2H + 스핀 도어벨** 동기화.
  - **사전 언팩 Zero-Decode `u8` AVX2 NUMA 풀**: `.fitq` 전용 1.0× 가중치 읽기(`bar1b` 배리어 제거) 22P 워크스틸링 풀과, CPU 오프로드 비중이 큰 `.gguf` 전용 24P NUMA 스트라이프 제로-일드 풀.
  - **물리 NVML WDDM 가드**: Windows WDDM 가상 예산 왜곡을 우회해 실제 물리 `nvml_free`를 직접 조회(`320 MiB` 안전 마진)함으로써 무음 시스템 RAM 페이징과 `max_batch` / `sc_cap` 조기 축소를 동시에 방지.
- **Layer-First Super-Chunk 오프로드 프리필**: 최대 `4,096`토큰 슈퍼청크(`micro=256`) 단위로 오프로드 가중치 PCIe H2D 전송을 상각하고 `sm_86` INT8 IMMA 연산 뒤에 완전 은닉.
- **투기적 디코딩, 문법 제약 및 비전**:
  - VRAM 상주 **`DFlash-2`** (`B=16`) + 오프로드 특화 **와이드 멀티-브랜치 SpecTree (`M=32`)**, 비편향 `T > 0` SpecInfer, 자동 도메인 라우터(`to=user`/`to=self`), Byte-Trie JSON Schema Grammar 및 50레이어 Auto-Tier 비전 인코더.
  - `.fitq` 및 `.gguf` 모두를 지원하는 OpenAI 호환 HTTP/SSE 서버(`axd serve`): **Muse-Glimmer 1.5 `<atem:function_calls>` 공식 Tool Calling**(`tools`, `tool_choice`, `parallel_tool_calls`, `role: "tool"`, SSE 스트리밍), **`axd serve` 및 `axd run` 양쪽의 0%-누출 멀티-세그먼트 추론 분리**(`reasoning_content` / `content`), 풀 OpenAI 샘플링(`top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`), 확장 JSON Schema(`$ref`/`$defs`, `enum`, `const`, `anyOf`/`oneOf`, 128B/UTF-8 키), Web UI, 프리픽스 KV 캐시, 인증·소켓 타임아웃·로컬 이미지 옵트인(`--allow-local-images`) 보안 강화.
- **`v0.5.1` 실기 안정화 및 플랫폼 호환성**:
  - **CUDA 12.x / 13.x**(`cublasLt`/`cublas` 로더 및 `cudaMemAdvise`/`cudaMemPrefetchAsync` v2 ABI), Windows UTF-8 경로/CLI(`utf8.manifest` + `CommandLineToArgvW`), WDDM 단일 차감 플래너(`--vram-margin-mb` / `--wddm-margin-mib`), `AXD_MAX_BATCH` 프리필 상한, `FITQ_T2/T3` AVX2 `int16` 오버플로 방지, `O(N log N)` BPE + RFC 3629 `StreamDecoder`, 기본 100% 무손실(`--relax 0.0`).

---

## 빌드 및 검증 (Windows / Linux)

**CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, **C++20 컴파일러**(Windows MSVC 2022 또는 Linux GCC 11+ / Clang 15+)가 필요합니다.

```powershell
# Ampere 듀얼 아키텍처 Release 빌드 (sm_86 RTX 30시리즈/A4000-A6000 + sm_80 A100/CMP 170HX)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# 호스트 단위 테스트 (15/15) 및 실장비 GPU/CPU 커널 정합성 검증 (kcheck: 0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

---

## 빠른 시작 및 벤치마크 재현 명령어

### 1. 공식 `FITQ 1.0` (`.fitq`) + `DFlash-2` 무손실 추론 및 벤치마크

```powershell
# 단일 프롬프트 실행 (100% 무손실 T=0.0)
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --prompt "파이썬으로 반복적 이진 탐색(binary_search) 함수와 엣지 케이스 테스트를 작성해줘." `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --device 0

# 표준 sparkDash-KO Best-of-3 벤치마크
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash_ko\structured_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash_ko\code_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash_ko\prose_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash_ko\json_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash_ko\json_guided_c1.json `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0
```

### 2. 순수 AR (`M=1`) 및 `4K / 16K / 32K` Layer-First Super-Chunk 순수 프리필

```powershell
# 순수 AR 디코드 (M=1, 드래프터 미사용)
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter none `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\code_c1.json `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 순수 프리필 (4K / 16K / 32K, Best-of-3)
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter none --ctx 32832 `
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 `
  --reps 3 --device 0
```

### 3. `FITQ-128` (`.gguf`) 실행 및 OpenAI 호환 서버

```powershell
# FITQ-128 .gguf + DFlash-2
.\build-cuda\axd.exe run `
  --model D:\fitq_models\muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\structured_c1.json `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# OpenAI 호환 HTTP/SSE 서버 (/v1/chat/completions + Web UI)
.\build-cuda\axd.exe serve `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --host 127.0.0.1 --port 8080 --ctx 8192 --device 0
```

---

## 하드웨어 프로브 및 오프로드 플래너

```powershell
# 로컬 Ampere GPU GDDR6/HBM2e, PCIe H2D/D2H, Per-NUMA AVX2 RAM 대역폭 실측
.\build-cuda\axd.exe probe

# sm_86 / sm_80 카드별 3-Way 하이브리드 오프로드 분할 및 루프라인 예측 확인
.\build-cuda\axd.exe plan --preset muse-glimmer-30b --card all-sm86 --ctx 8192
```
