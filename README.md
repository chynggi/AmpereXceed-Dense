# AmpereXceed-Dense (`axd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

**AmpereXceed-Dense (`axd`)** is a native C++20 / CUDA inference engine engineered for **NVIDIA Ampere (`sm_86` GeForce RTX 30-Series / A4000–A6000 & `sm_80` A100 / CMP 170HX)**, built to maximize **Extreme 3-Way Hybrid Offloading** (`Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`) and Full-VRAM performance on **Muse-Glimmer-1.5-30B** and general Dense LLMs/VLMs in both **Official `FITQ 1.0` (`.fitq`)** and **`FITQ-128` (`.gguf`)** formats.

On a consumer **12 GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM)**, `axd` runs a **27.85B-parameter dense 30B model (`Muse-Glimmer-1.5-30B`)** with **100% lossless (`--no-relax`) `DFlash-2` speculative decoding** at up to **`80.68 tok/s` (EN)** / **`78.76 tok/s` (KO)**, **`11.39–12.72 tok/s` Pure AR (`M=1`)**, and **`534.6–598.8 tok/s` 4K–32K Pure Prefill**.

![AmpereXceed-Dense RTX 3060 12GB Benchmark](docs/bench_sm86_rtx3060.png)

---

## RTX 3060 12GB (`sm_86`) Standard Benchmarks

All results below were measured on local hardware following our standard **`sparkDash` EN** & **`sparkDash-KO`** benchmark suite (**Best-of-3**, `--reps 3`, `--no-relax` 100% lossless, `--ctx 8192` for decode, `--ctx 32832` for `4K / 16K / 32K` pure prefill).

- **Test System**: NVIDIA GeForce RTX 3060 12GB (`sm_86`, 28 SMs, GDDR6 ~325 GB/s, PCIe 3.0 x16 ~13.16 GB/s, Windows WDDM) + AMD Ryzen Threadripper 2970WX (24 physical cores / 48 threads, 4 NUMA nodes, DDR4).
- **Target Model**: `Muse-Glimmer-1.5-30B` (`27.85B` dense text parameters, `52L`, `H=6656`, `FFN=19968`) + VRAM-resident `DFlash-2` drafter (`5L`, `B=16`, `1.23 GiB`).
  - **Official `FITQ 1.0` (`.fitq`)**: `11.09 GiB` text decoder (**`3.42 bpw`** effective; `Attn=t3p5/t4/t5`, `FFN=t2p5/t3/t3p5`, `Head=plain8`, `Embed=int8row`).
  - **`FITQ-128` (`.gguf`)**: `12.10 GiB` (**`3.73 bpw`** effective; `Attn=FITQ_T4`, `FFN=FITQ_T3P5`).

### 1. Pure AR Decode (`M=1`, `--drafter none`, `T=0.0`, 100% Lossless)

| Configuration | Format & Bitrate | FFN 3-Way Placement (`VRAM / DMA / CPU`) | Throughput (Best-of-3) | Speedup vs Baseline |
|---|---|---|---:|---:|
| Baseline `v0.5.0` | `.gguf` (`3.73 bpw`) | Hybrid Offload (`v0.5.0`) | `5.89 tok/s` | `1.00×` |
| Optimized `FITQ-128` | `.gguf` (`3.73 bpw`) | `73.9%` / `11.4%` / `14.8%` | `9.16 tok/s` | `1.56×` |
| **Official `FITQ 1.0`** | **`.fitq` (`3.42 bpw`)** | `88.8%` / `6.4%` / `4.8%` | **`11.39 tok/s`** | **`1.93×`** (`+24.3%` vs `.gguf`) |
| **Official `FITQ 1.0` (Peak)** | **`.fitq` (`3.42 bpw`)** | `91.2%` / `5.1%` / `3.7%` | **`12.72 tok/s`** | **`2.16×`** |

### 2. DFlash-2 Speculative Decode — `sparkDash` EN (`T=0.0`, `--no-relax`, 100% Lossless)

With `DFlash-2` resident in VRAM (`1.23 GiB`), Official `.fitq` (`3.42 bpw`) keeps **`64.8%`** of FFN in Static VRAM (`28.6%` DMA / `6.6%` CPU, only `0.43 GiB` on CPU) versus `53.6–56.2%` Static VRAM on `.gguf` (`1.33–1.64 GiB` on CPU), delivering **`+10.1%` to `+19.1%`** higher decode throughput across every workload.

| Prompt (`sparkDash` EN) | Category | Baseline `v0.5.0` (`.gguf`) | Optimized `.gguf` (`3.73 bpw`) | Official `.fitq` (`3.42 bpw`) | Lossless | Speedup vs Base / `.gguf` |
|---|---|---:|---:|---:|:---:|---:|
| `structured_c1` (`1→200`) | Structured | `31.32 tok/s` | `67.75 tok/s` (`E[τ]=15.88`) | **`80.68 tok/s`** (`E[τ]=15.94`) | Yes (100%) | **`2.58×`** / **`+19.1%`** |
| `code_c1` (`binary_search`) | Code | `28.36 tok/s` | `60.76 tok/s` (`E[τ]=14.50`) | **`66.87 tok/s`** (`E[τ]=14.17`) | Yes (100%) | **`2.36×`** / **`+10.1%`** |
| `prose_c1` (`hash-map`) | Prose | `9.99 tok/s` | `18.16 tok/s` (`E[τ]=4.70`) | **`21.63 tok/s`** (`E[τ]=4.40`) | Yes (100%) | **`2.17×`** / **`+19.1%`** |
| `json_c1` | Free JSON | `17.29 tok/s` | `29.78 tok/s` (`E[τ]=8.47`) | **`33.39 tok/s`** (`E[τ]=7.50`) | Yes (100%) | **`1.93×`** / **`+12.1%`** |
| `json_guided_c1` | JSON Schema Guided | `18.20 tok/s` | `34.41 tok/s` (`E[τ]=8.47`, valid) | **`40.30 tok/s`** (`E[τ]=8.23`, valid) | Yes (100%) | **`2.21×`** / **`+17.1%`** |

### 3. DFlash-2 Speculative Decode — `sparkDash-KO` (`T=0.0`, `--no-relax`, 100% Lossless)

| Prompt (`sparkDash-KO`) | Category | Optimized `.gguf` (`3.73 bpw`) | Official `.fitq` (`3.42 bpw`) | Lossless | `.fitq` vs `.gguf` |
|---|---|---:|---:|:---:|---:|
| `structured_c1` | Structured (KO) | `56.85 tok/s` (`E[τ]=15.94`) | **`78.76 tok/s`** (`E[τ]=15.94`) | Yes (100%) | **`+38.5%`** |
| `code_c1` | Code (KO) | `51.49 tok/s` (`E[τ]=14.50`) | **`59.43 tok/s`** (`E[τ]=12.75`) | Yes (100%) | **`+15.4%`** |
| `prose_c1` | Prose (KO) | `9.28 tok/s` (`E[τ]=2.68`) | **`14.66 tok/s`** (`E[τ]=2.97`) | Yes (100%) | **`+58.0%`** |
| `json_c1` | Free JSON (KO) | `23.74 tok/s` (`E[τ]=8.79`) | **`33.73 tok/s`** (`E[τ]=7.73`) | Yes (100%) | **`+42.1%`** |
| `json_guided_c1` | JSON Schema Guided (KO) | `32.30 tok/s` (`E[τ]=8.50`, valid) | **`51.90 tok/s`** (`E[τ]=10.62`, valid) | Yes (100%) | **`+60.7%`** |

### 4. DFlash-2 Sampling (`T=0.7`, Unbiased Multi-Branch SpecInfer, `--no-relax`, 100% Lossless)

Measured on Official `.fitq` (`3.42 bpw`, Best-of-3) with unbiased stochastic SpecInfer verification:

| Suite & Prompt | Temperature | Throughput (Best-of-3) | Mean Accepted `E[τ]` | Lossless Distribution |
|---|:---:|---:|---:|:---:|
| `sparkDash` EN — `code_c1` | `T=0.7` | **`68.70 tok/s`** | `14.50` | Yes (100% unbiased) |
| `sparkDash` EN — `prose_c1` | `T=0.7` | **`19.68 tok/s`** | `3.92` | Yes (100% unbiased) |
| `sparkDash-KO` — `code_c1` | `T=0.7` | **`65.92 tok/s`** | `14.50` | Yes (100% unbiased) |
| `sparkDash-KO` — `prose_c1` | `T=0.7` | **`14.27 tok/s`** | `2.77` | Yes (100% unbiased) |

### 5. Layer-First Super-Chunk Pure Prefill (`--drafter none`, `4K / 16K / 32K`)

Pure prefill throughput separated from TTFT (`--prefill-only`, `sc_cap=4096, micro=256`, Best-of-3). On long prefill, `.gguf` (`FITQ-SP8`) edges ahead by ~7–12% because uniform 128-element tiles avoid per-block `rot_in=512` FWHT overhead between GLU and Down, while both formats sustain `~467–599 tok/s` all the way to 32K context inside 12 GB VRAM.

| Prompt Length | Baseline `v0.5.0` (No Super-Chunk) | Optimized `.gguf` (`3.73 bpw`, 70–73% VRAM) | Official `.fitq` (`3.42 bpw`, `--ctx 32832`, 83.0% VRAM) |
|---|---:|---:|---:|
| **`4K`** (`4,096 tok`) | `420.6 tok/s` | **`598.8 tok/s`** (`6.84 s`) | **`534.6 tok/s`** (`7.66 s`) *(572.8 tok/s @ `--ctx 4160`)* |
| **`16K`** (`16,384 tok`) | — | **`548.1 tok/s`** (`29.89 s`) | **`498.5 tok/s`** (`32.87 s`) |
| **`32K`** (`32,768 tok`) | — | **`500.7 tok/s`** (`65.44 s`) | **`467.0 tok/s`** (`70.17 s`) |

---

## Core Architecture & Ampere Optimizations

- **Dual Native FITQ Engines (`.fitq` + `.gguf`)**:
  - **Official `FITQ 1.0` (`.fitq`)**: Native direct loader for Hessian-calibrated mixed-precision containers (`t2..t6`, `plain8` LM head, `int8row` embeddings, `exact` Vision) with bit-exact horizontal FFN slicing along `lcm(rot_out, rot_in)` boundaries.
  - **`FITQ-128` (`.gguf`)**: Calibration-free Hadamard-128 trellis (`FITQ_T2..T5`) with coalesced `FITQ-SP8` super-tiles and built-in GPU quantizer (`axd quantize`).
- **Ampere `sm_86` / `sm_80` Tensor Core Kernels**:
  - **`128×64` 3-Stage `cp.async` + `ldmatrix` + Fused `inv_rot128` INT8 IMMA** (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`) for `FITQ 1.0` and `FITQ-SP8` prefill & wide speculative verify (`R >= 8`).
  - **2-Stage `cp.async` `plain8` IMMA LM Head** (`R >= 8`) + large-K warp-register `rot512_a8` activation quantization.
  - **`m16n8k16` FlashPrefill** FP16 Tensor Core attention with KV-Q8 / FP16 cache support.
- **Extreme 3-Way Hybrid Offload Pipeline**:
  - Intra-layer simultaneous **`Static VRAM || Depth-2 Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`** execution with **zero-WDDM-flush mapped INT8 D2H + spin-doorbell** synchronization.
  - **Pre-Unpacked Zero-Decode `u8` AVX2 NUMA Pools**: Work-stealing 22P convoy-free pool with 1.0× weight reads (eliminated `bar1b` barrier) for `.fitq`, and static 24P NUMA-striped zero-yield pool for heavy-CPU `.gguf` slices.
  - **Physical NVML WDDM Guard**: Queries true physical `nvml_free` directly with a `320 MiB` safety margin, preventing both silent Windows WDDM shared-RAM paging and false single-process virtual budget collapse.
- **Layer-First Super-Chunk Offload Prefill**: Amortizes offloaded PCIe H2D weight transfers across up to `4,096`-token super-chunks (`micro=256`) hidden behind `sm_86` INT8 IMMA compute.
- **Speculative Decoding, Grammar & Vision**:
  - VRAM-resident **`DFlash-2`** (`B=16`) + offload-aware **Wide Multi-Branch SpecTree (`M=32`)**, unbiased `T > 0` SpecInfer, Auto Domain Router (`to=user` / `to=self`), Byte-Trie JSON Schema Grammar, and 50-layer Auto-Tier Vision Encoder.
  - Unified OpenAI-compatible HTTP/SSE server (`axd serve`) supporting both `.fitq` and `.gguf` with **Muse-Glimmer 1.5 `<atem:function_calls>` Tool Calling** (`tools`, `tool_choice`, `parallel_tool_calls`, `role: "tool"`, SSE streaming), **0%-leak multi-segment reasoning separation** (`reasoning_content` vs `content` in both `axd serve` and `axd run`), full OpenAI sampling (`top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`), advanced JSON Schema (`$ref`/`$defs`, `enum`, `const`, `anyOf`/`oneOf`, 128B/UTF-8 keys), Web UI, prefix KV caching, and hardened auth/socket/local-image security (`--allow-local-images` opt-in).
- **`v0.5.1` Hardening & Platform Compatibility**:
  - **CUDA 12.x / 13.x** (`cublasLt` & `cublas` loader, `cudaMemAdvise` / `cudaMemPrefetchAsync` v2 struct ABI), Windows UTF-8 CLI/paths (`utf8.manifest` + `CommandLineToArgvW`), WDDM single-deduction planner (`--vram-margin-mb` / `--wddm-margin-mib`), `AXD_MAX_BATCH` prefill cap, `FITQ_T2/T3` AVX2 `int16` overflow guard, `O(N log N)` BPE + RFC 3629 `StreamDecoder`, and strict lossless default (`--relax 0.0`).

---

## Build & Verification (Windows & Linux)

Requires **CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, and a **C++20 compiler** (MSVC 2022 on Windows or GCC 11+ / Clang 15+ on Linux).

```powershell
# Dual-architecture Ampere Release build (sm_86 RTX 30-series/A4000-A6000 + sm_80 A100/CMP 170HX)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (15/15) & live GPU/CPU kernel parity verification (kcheck: 0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

---

## Quick Start & Reproduction Commands

### 1. Official `FITQ 1.0` (`.fitq`) + `DFlash-2` Lossless Inference & Benchmark

```powershell
# Interactive / single prompt (100% lossless T=0.0)
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --prompt "Write an iterative binary search in Python with edge-case tests." `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --device 0

# Standard sparkDash EN / KO Best-of-3 benchmark
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\structured_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\code_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\prose_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\json_c1.json `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\json_guided_c1.json `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0
```

### 2. Pure AR (`M=1`) & `4K / 16K / 32K` Layer-First Super-Chunk Pure Prefill

```powershell
# Pure AR Decode (M=1, no drafter)
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter none `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\code_c1.json `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# Pure Prefill (4K / 16K / 32K, Best-of-3)
.\build-cuda\axd.exe run `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter none --ctx 32832 `
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 `
  --reps 3 --device 0
```

### 3. `FITQ-128` (`.gguf`) Inference & OpenAI-Compatible Server

```powershell
# FITQ-128 .gguf + DFlash-2
.\build-cuda\axd.exe run `
  --model D:\fitq_models\muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --prompt-file ..\amperexceed\benchmarks\prompts\qwen4_35b\sparkdash\structured_c1.json `
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# OpenAI-compatible HTTP/SSE server (/v1/chat/completions + Web UI)
.\build-cuda\axd.exe serve `
  --model D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq `
  --drafter D:\fitq_models\muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf `
  --host 127.0.0.1 --port 8080 --ctx 8192 --device 0
```

---

## Hardware Probe & Offload Planner

```powershell
# Measure local Ampere GPU GDDR6/HBM2e, PCIe H2D/D2H, and Per-NUMA AVX2 RAM bandwidth
.\build-cuda\axd.exe probe

# Inspect exact 3-Way Hybrid Offload split & roofline estimates for any sm_86 / sm_80 card
.\build-cuda\axd.exe plan --preset muse-glimmer-30b --card all-sm86 --ctx 8192
```
