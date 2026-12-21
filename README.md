# AmpereXceed-Dense (`axd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/version-v0.5.1-2563EB.svg" alt="Version v0.5.1" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Ampere%20sm__86%20%7C%20sm__80-76B900.svg" alt="CUDA Ampere sm_86 | sm_80" /></a>
  <a href="#rtx-3060-12gb-sm_86-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203060%2012GB-80.7%20tok%2Fs%20Lossless-059669.svg" alt="RTX 3060 12GB 80.7 tok/s" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**AmpereXceed-Dense (`axd`)** is a native C++20/CUDA inference engine for **NVIDIA Ampere (`sm_86` RTX 30-Series / A4000–A6000 & `sm_80` A100 / CMP 170HX)**, built for **Extreme 3-Way Hybrid Offloading** (`Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`) and Full-VRAM serving of **Muse-Glimmer-1.5-30B** and dense LLMs/VLMs in both **Official `FITQ 1.0` (`.fitq`)** and **`FITQ-128` (`.gguf`)** formats.

On a consumer **12 GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM)**, `axd` runs the **27.85B dense model** with **100% lossless (`--no-relax`) `DFlash-2`** at up to **`80.68 tok/s` (EN)** / **`78.76 tok/s` (KO)**, **`11.39–12.72 tok/s` Pure AR**, and **`534.6–598.8 tok/s` 4K–32K Pure Prefill**.

**Jump to:** [Quick Start](#quick-start) · [RTX 3060 12GB Benchmarks](#rtx-3060-12gb-sm_86-standard-benchmarks) · [Core Architecture](#core-architecture--ampere-optimizations) · [Probe & Offload Planner](#hardware-probe--offload-planner) · [License](#license)

<p align="center">
  <img src="docs/bench_sm86_rtx3060.png" alt="AmpereXceed-Dense RTX 3060 12GB Benchmark" width="760" />
</p>

---

## Quick Start

### 1. Build & Verify (Windows & Linux)

Requires **CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, and a **C++20 compiler** (MSVC 2022 or GCC 11+ / Clang 15+).

#### Linux (`x86_64`)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (15/15) & live GPU/CPU kernel parity check (0 failures)
./build-cuda/axd-host-tests
./build-cuda/axd kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (15/15) & live GPU/CPU kernel parity check (0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

### 2. Prepare Weights (`.fitq` or `.gguf`)

- **Option A — Official `FITQ 1.0` (`.fitq`)**: Quantize from HuggingFace with [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) or [`wjsghk7664/fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) (`--single-node`) into `./models/muse_glimmer_fitq/model.fitq`.
- **Option B — `FITQ-128` (`.gguf`)**: Convert directly from HuggingFace safetensors using the bundled GPU converters:

```bash
python3 tools/fitq128/convert_hf_muse_glimmer_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf

python3 tools/fitq128/convert_hf_dflash_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf
```

### 3. Run Lossless Inference, Benchmarks & OpenAI Server

> On Windows PowerShell, replace `./build-cuda/axd` with `.\build-cuda\axd.exe` and `\` with `` ` ``.

```bash
# 1. Single prompt with Official FITQ 1.0 (.fitq) + DFlash-2 (100% lossless T=0.0)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf \
  --prompt "Write an iterative binary search in Python with edge-case tests." \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --device 0

# 2. Pure AR Decode (M=1, no drafter)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter none --prompt-file /path/to/sparkdash/code_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 3. Layer-First Super-Chunk Pure Prefill (4K / 16K / 32K, Best-of-3)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter none --ctx 32832 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 4. OpenAI-compatible HTTP/SSE server (/v1/chat/completions + Web UI)
./build-cuda/axd serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --device 0
```

> Pass `--model ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf` to run the `FITQ-128` `.gguf` backend with the same flags. Standard `sparkDash` EN / KO JSON prompts are available in [`AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed/tree/main/benchmarks/prompts/qwen4_35b).

---

## RTX 3060 12GB (`sm_86`) Standard Benchmarks

Measured on local hardware using the standard **`sparkDash` EN** & **`sparkDash-KO`** suites (**Best-of-3**, `--reps 3`, `--no-relax` 100% lossless, `--ctx 8192` decode, `--ctx 32832` `4K / 16K / 32K` pure prefill).

- **Test System**: RTX 3060 12GB (`sm_86`, 28 SMs, GDDR6 ~325 GB/s, PCIe 3.0 x16 ~13.16 GB/s, Windows WDDM) + Threadripper 2970WX (24C/48T, 4 NUMA nodes, DDR4).
- **Target Model**: `Muse-Glimmer-1.5-30B` (`27.85B` dense, `52L`, `H=6656`, `FFN=19968`) + VRAM-resident `DFlash-2` (`5L`, `B=16`, `1.23 GiB`).
  - **Official `FITQ 1.0` (`.fitq`)**: `11.09 GiB` (`3.42 bpw` effective; `Attn=t3p5/t4/t5`, `FFN=t2p5/t3/t3p5`, `Head=plain8`, `Embed=int8row`).
  - **`FITQ-128` (`.gguf`)**: `12.10 GiB` (`3.73 bpw` effective; `Attn=FITQ_T4`, `FFN=FITQ_T3P5`).

### 1. Pure AR Decode (`M=1`, `--drafter none`, `T=0.0`, 100% Lossless)

| Configuration | Format & Bitrate | FFN 3-Way Placement (`VRAM / DMA / CPU`) | Throughput (Best-of-3) | Speedup vs Baseline |
| :--- | :--- | :--- | ---: | ---: |
| Baseline `v0.5.0` | `.gguf` (`3.73 bpw`) | Hybrid Offload (`v0.5.0`) | `5.89 tok/s` | `1.00×` |
| Optimized `FITQ-128` | `.gguf` (`3.73 bpw`) | `73.9%` / `11.4%` / `14.8%` | `9.16 tok/s` | `1.56×` |
| **Official `FITQ 1.0`** | **`.fitq` (`3.42 bpw`)** | `88.8%` / `6.4%` / `4.8%` | **`11.39 tok/s`** | **`1.93×`** (`+24.3%` vs `.gguf`) |
| **Official `FITQ 1.0` (Peak)** | **`.fitq` (`3.42 bpw`)** | `91.2%` / `5.1%` / `3.7%` | **`12.72 tok/s`** | **`2.16×`** |

### 2. DFlash-2 Speculative Decode — `sparkDash` EN (`T=0.0`, `--no-relax`, 100% Lossless)

With `DFlash-2` in VRAM (`1.23 GiB`), `.fitq` (`3.42 bpw`) keeps **`64.8%`** of FFN in Static VRAM (`28.6%` DMA / `6.6%` CPU, `0.43 GiB` CPU) vs `53.6–56.2%` on `.gguf` (`1.33–1.64 GiB` CPU), gaining **`+10.1%` to `+19.1%`** across every workload.

| Prompt (`sparkDash` EN) | Category | Baseline `v0.5.0` | Optimized `.gguf` (`3.73 bpw`) | Official `.fitq` (`3.42 bpw`) | Lossless | vs Base / `.gguf` |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| `structured_c1` (`1→200`) | Structured | `31.32 tok/s` | `67.75` (`E[τ]=15.88`) | **`80.68 tok/s`** (`15.94`) | 100% | **`2.58×`** / **`+19.1%`** |
| `code_c1` (`binary_search`) | Code | `28.36 tok/s` | `60.76` (`E[τ]=14.50`) | **`66.87 tok/s`** (`14.17`) | 100% | **`2.36×`** / **`+10.1%`** |
| `prose_c1` (`hash-map`) | Prose | `9.99 tok/s` | `18.16` (`E[τ]=4.70`) | **`21.63 tok/s`** (`4.40`) | 100% | **`2.17×`** / **`+19.1%`** |
| `json_c1` | Free JSON | `17.29 tok/s` | `29.78` (`E[τ]=8.47`) | **`33.39 tok/s`** (`7.50`) | 100% | **`1.93×`** / **`+12.1%`** |
| `json_guided_c1` | JSON Schema | `18.20 tok/s` | `34.41` (`E[τ]=8.47`, valid) | **`40.30 tok/s`** (`8.23`, valid) | 100% | **`2.21×`** / **`+17.1%`** |

### 3. DFlash-2 Speculative Decode — `sparkDash-KO` (`T=0.0`, `--no-relax`, 100% Lossless)

| Prompt (`sparkDash-KO`) | Category | Optimized `.gguf` (`3.73 bpw`) | Official `.fitq` (`3.42 bpw`) | Lossless | `.fitq` vs `.gguf` |
| :--- | :--- | ---: | ---: | :---: | ---: |
| `structured_c1` | Structured (KO) | `56.85` (`E[τ]=15.94`) | **`78.76 tok/s`** (`15.94`) | 100% | **`+38.5%`** |
| `code_c1` | Code (KO) | `51.49` (`E[τ]=14.50`) | **`59.43 tok/s`** (`12.75`) | 100% | **`+15.4%`** |
| `prose_c1` | Prose (KO) | `9.28` (`E[τ]=2.68`) | **`14.66 tok/s`** (`2.97`) | 100% | **`+58.0%`** |
| `json_c1` | Free JSON (KO) | `23.74` (`E[τ]=8.79`) | **`33.73 tok/s`** (`7.73`) | 100% | **`+42.1%`** |
| `json_guided_c1` | JSON Schema (KO) | `32.30` (`E[τ]=8.50`, valid) | **`51.90 tok/s`** (`10.62`, valid) | 100% | **`+60.7%`** |

### 4. DFlash-2 Sampling (`T=0.7`, Unbiased Multi-Branch SpecInfer, 100% Lossless)

| Suite & Prompt | Temp | Throughput (Best-of-3, `.fitq`) | Mean Accepted `E[τ]` | Distribution |
| :--- | :---: | ---: | ---: | :---: |
| `sparkDash` EN — `code_c1` | `T=0.7` | **`68.70 tok/s`** | `14.50` | 100% unbiased |
| `sparkDash` EN — `prose_c1` | `T=0.7` | **`19.68 tok/s`** | `3.92` | 100% unbiased |
| `sparkDash-KO` — `code_c1` | `T=0.7` | **`65.92 tok/s`** | `14.50` | 100% unbiased |
| `sparkDash-KO` — `prose_c1` | `T=0.7` | **`14.27 tok/s`** | `2.77` | 100% unbiased |

### 5. Layer-First Super-Chunk Pure Prefill (`--drafter none`, `4K / 16K / 32K`)

Pure prefill separated from TTFT (`--prefill-only`, `sc_cap=4096, micro=256`, Best-of-3). Both formats sustain `~467–599 tok/s` up to `32K` context inside 12 GB VRAM; `.gguf` (`FITQ-SP8`) edges ahead by ~7–12% on long prefill due to uniform 128-element tiles without `rot_in=512` FWHT between GLU and Down.

| Prompt Length | Baseline `v0.5.0` | Optimized `.gguf` (`3.73 bpw`, 70–73% VRAM) | Official `.fitq` (`3.42 bpw`, 83.0% VRAM) |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `420.6 tok/s` | **`598.8 tok/s`** (`6.84 s`) | **`534.6 tok/s`** (`7.66 s`) *(572.8 @ `--ctx 4160`)* |
| **`16K`** (`16,384 tok`) | — | **`548.1 tok/s`** (`29.89 s`) | **`498.5 tok/s`** (`32.87 s`) |
| **`32K`** (`32,768 tok`) | — | **`500.7 tok/s`** (`65.44 s`) | **`467.0 tok/s`** (`70.17 s`) |

---

## Core Architecture & Ampere Optimizations

### 1. Dual Native FITQ Engines & Ampere Tensor Cores
- **Official `FITQ 1.0` (`.fitq`)**: Direct loader for Hessian-calibrated containers (`t2..t6`, `plain8` LM head, `int8row` embed, `exact` Vision) with bit-exact horizontal FFN slicing on `lcm(rot_out, rot_in)` boundaries.
- **`FITQ-128` (`.gguf`)**: Calibration-free Hadamard-128 trellis (`FITQ_T2..T5`), coalesced `FITQ-SP8` super-tiles, and GPU quantizer (`axd quantize`).
- **Ampere `sm_86` / `sm_80` Kernels**: `128×64` 3-stage `cp.async` + `ldmatrix` + fused `inv_rot128` INT8 IMMA (`m16n8k32`), 2-stage `cp.async` `plain8` IMMA LM head, warp-register `rot512_a8`, and `m16n8k16` FlashPrefill (KV-Q8 / FP16).

### 2. Extreme 3-Way Hybrid Offload & Super-Chunk Prefill
- **3-Way Overlap**: Simultaneous `Static VRAM || Depth-2 Async PCIe H2D DMA || Multi-NUMA AVX2 CPU` with zero-WDDM-flush mapped INT8 D2H + spin-doorbell sync.
- **Pre-Unpacked Zero-Decode `u8` AVX2 Pools**: 22P convoy-free work-stealing pool (`1.0×` weight reads) for `.fitq`, and static 24P NUMA-striped pool for `.gguf`.
- **Physical NVML WDDM Guard & Super-Chunk Prefill**: Reads true physical `nvml_free` (`320 MiB` margin) to prevent WDDM paging, and amortizes PCIe H2D transfers across `4,096`-token super-chunks (`micro=256`).

### 3. Speculative Decoding, OpenAI Server & `v0.5.1` Hardening
- **SpecDecode & Vision**: VRAM-resident `DFlash-2` (`B=16`), Wide SpecTree (`M=32`), unbiased `T>0` SpecInfer, Auto Domain Router (`to=user`/`to=self`), Byte-Trie JSON Schema Grammar (`$ref`/`$defs`/`enum`/`const`/`anyOf`/`oneOf`, 128B/UTF-8 keys), and 50L Auto-Tier Vision.
- **OpenAI HTTP/SSE Server (`axd serve`)**:
  - Muse-Glimmer 1.5 `<atem:function_calls>` Tool Calling (`tools`, `tool_choice`, `parallel_tool_calls`, `role: "tool"`, SSE) and `0%`-leak multi-segment reasoning separation (`reasoning_content`).
  - Full OpenAI samplers, built-in Web UI, prefix KV cache, and hardened auth/socket/local-image security (`--allow-local-images` opt-in).
- **`v0.5.1` Compatibility & Hardening**:
  - CUDA 12.x/13.x (`cublasLt`/`cublas`, `cudaMemAdvise` v2 ABI), Windows UTF-8 CLI (`utf8.manifest` + `CommandLineToArgvW`), and WDDM single-deduction planner (`--vram-margin-mb`).
  - `AXD_MAX_BATCH` cap, `FITQ_T2/T3` AVX2 overflow guard, `O(N log N)` BPE + RFC 3629 `StreamDecoder`, and strict lossless default (`--relax 0.0`).

---

## Hardware Probe & Offload Planner

```bash
# Measure local Ampere GPU GDDR6/HBM2e, PCIe H2D/D2H, and Per-NUMA AVX2 RAM bandwidth
./build-cuda/axd probe

# Inspect exact 3-Way Hybrid Offload split & roofline estimates for any sm_86 / sm_80 card
./build-cuda/axd plan --preset muse-glimmer-30b --card all-sm86 --ctx 8192
```

---

## License

MIT License — see [LICENSE](LICENSE).
