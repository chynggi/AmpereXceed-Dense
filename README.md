# AmpereXceed-Dense (`axd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/version-v0.6.0-2563EB.svg" alt="Version v0.6.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Ampere%20sm__86%20%7C%20sm__80-76B900.svg" alt="CUDA Ampere sm_86 | sm_80" /></a>
  <a href="#rtx-3090-24gb-sm_86-full-vram-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203090%2024GB-527.6%20tok%2Fs%20Lossless-059669.svg" alt="RTX 3090 24GB 527.6 tok/s" /></a>
  <a href="#rtx-3060-12gb-sm_86-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203060%2012GB-80.7%20tok%2Fs%20Lossless-0284C7.svg" alt="RTX 3060 12GB 80.7 tok/s" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**AmpereXceed-Dense (`axd`)** is a native C++20/CUDA inference engine for **NVIDIA Ampere (`sm_86` RTX 30-Series / A4000–A6000 & `sm_80` A100 / CMP 170HX)**, built for **Full-VRAM Peak Roofline Serving** and **Extreme 3-Way Hybrid Offloading** (`Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`) of **Muse-Glimmer-1.5-30B** and dense LLMs/VLMs in **Official `FITQ 1.0` (`.fitq`)**, **`FITQ-128` / `VTQ-128` (`.gguf`)**, and standard GGML K-quant formats.

- On a **24 GB GeForce RTX 3090 (`sm_86`, Full-VRAM)** running **NVFP4-class+ [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** (`15.70 GiB` VRAM, `Eff=4.84 bpw`), `axd` delivers up to **`527.56 tok/s` (EN)** / **`525.42 tok/s` (KO)** with **100% lossless (`--no-relax`) `DFlash-2`**, **`45.54–45.62 tok/s` Pure AR (`85.9%` DRAM roofline)**, and **`2,527.2 / 2,375.8 / 2,223.2 tok/s`** Pure Prefill at **`4K / 16K / 32K`** (`284.5 TOP/s` FFN IMMA).
- On a consumer **12 GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM)**, `axd` runs the **27.85B dense model** with **100% lossless (`--no-relax`) `DFlash-2`** at up to **`80.68 tok/s` (EN)** / **`78.76 tok/s` (KO)**, **`11.39–12.72 tok/s` Pure AR**, and **`534.6–598.8 tok/s` 4K–32K Pure Prefill**.

**Jump to:** [Pre-Quantized FITQ Models](#pre-quantized-fitq-multi-model-hub-original--uncensored) · [Quick Start](#quick-start) · [RTX 3090 24GB Benchmarks](#rtx-3090-24gb-sm_86-full-vram-standard-benchmarks) · [RTX 3060 12GB Benchmarks](#rtx-3060-12gb-sm_86-standard-benchmarks) · [Core Architecture](#core-architecture--ampere-optimizations) · [Probe & Offload Planner](#hardware-probe--offload-planner) · [License](#license)

<p align="center">
  <img src="docs/bench_sm86_rtx3090.png" alt="AmpereXceed-Dense RTX 3090 24GB Benchmark" width="760" />
</p>

---

## Pre-Quantized FITQ Multi-Model Hub (Original & Uncensored)

Pre-converted **Official `FITQ 1.0` (`.fitq`)** and **`FITQ-128` (`.gguf`)** bundles for **Muse-Glimmer-1.5-30B**, **Gemma 4 12B / 31B**, **Qwen3-32B**, and **Llama-3.3-70B-Instruct** are available on HuggingFace with bundled `DFlash` / `Companion` speculative drafters and `SHA256SUMS.txt`. All `Llama-3.3-70B` builds include **Constant-RMS Norm Absorption** in `tools/fitq128/convert_hf_gemma4_fitq.py` (pre-quantization mathematical equivalence within FP32 rounding absorbing `37.48×` pre-norm outliers) and were E2E verified (`lossless=yes`) on real silicon.

| Model Family | Variant | HuggingFace Repository | Quantized Tiers & Bundled Drafter | Recommended Ampere GPU & E2E Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | Official `FITQ 1.0` (`4.5bpw`) | [`karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) | `Attn=t5/t6 · FFN=t4/t5 · Head=plain8` (`15.70 GiB`, `Eff=4.84 bpw`) + `DFlash-2 VTQ_T4` `1.49 GB` | **1× RTX 3090 24GB** Full-VRAM: **`527.6 tok/s`** EN / **`525.4 tok/s`** KO (`lossless=yes`), **`45.62 tok/s`** AR, **`2,527 / 2,223 tok/s`** 4K / 32K Prefill |
| **Gemma 4 12B** | Official Original | [`karwin7664/AX-Gemma-4-12B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** Full-VRAM + DFlash (`lossless=yes` verified) |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** Full-VRAM + DFlash (`lossless=yes` verified) |
| **Gemma 4 31B** | Official Original | [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** Full-VRAM or **RTX 3060 12GB** 3-Way Hybrid (`lossless=yes` verified) |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** Full-VRAM or **RTX 3060 12GB** 3-Way Hybrid (`lossless=yes` verified) |
| **Qwen3-32B** | Official Original | [`karwin7664/AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | `FITQ_T3` `12.46 GiB` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** Hybrid (`FITQ_T3P5_T4` EN Code `139.85`, `FITQ_T3` `110.51 tok/s` verified on V100) |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/AX-Qwen3-32B-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | `FITQ_T3` `12.46 GiB` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** Hybrid (`FITQ_T3` EN Code `112.14 tok/s`, `E[τ]=7.50` verified on V100) |
| **Llama-3.3-70B** | Official Original | [`karwin7664/AX-Llama-3.3-70B-Instruct-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** Full-VRAM or **RTX 3090 24GB** 3-Way Hybrid (`FITQ_T3` EN Code **`37.16 tok/s`**, `E[τ]=5.50`, KO Prose `21.46 tok/s` verified on V100 32GB) |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** Full-VRAM or **RTX 3090 24GB** 3-Way Hybrid (`FITQ_T3` EN Code **`28.33 tok/s`**, `E[τ]=4.40`, KO Prose `24.42 tok/s` verified on V100 32GB) |

---

## Quick Start

### 1. Build & Verify (Windows & Linux)

Requires **CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, and a **C++20 compiler** (MSVC 2022 or GCC 13+ / Clang 16+).

#### Linux (`x86_64`)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (19/19) & live GPU/CPU kernel parity check (0 failures)
./build-cuda/axd-host-tests
./build-cuda/axd kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (19/19) & live GPU/CPU kernel parity check (0 failures)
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

# 3. Pure Prefill separated from TTFT (4K / 16K / 32K, Best-of-3)
./build-cuda/axd vx-prefill \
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

## RTX 3090 24GB (`sm_86`) Full-VRAM Standard Benchmarks

Measured on full-TDP **RTX 3090 24GB** (`sm_86`, 82 SMs, Linux TCC, `GDDR 836–839 GB/s`) using the standard **`sparkDash` EN** & **`sparkDash-KO`** suites (**Best-of-3**, `--reps 3`, `--no-relax` 100% lossless, `--ctx 8192` decode, `axd vx-prefill --ctx 32832` for `4K / 16K / 32K` pure prefill).

- **Target Model**: [`karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`27.85B` dense, `52L`, `H=6656`, `FFN=19968`, `Attn=t5/t6`, `FFN=t4/t5`, `Head=plain8`, `Eff=4.84 bpw`, `15.70 GiB` active VRAM — **100% Full-VRAM**).
- **Speculative Drafter**: `muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf` (`5L`, `B=16`, `1.49 GB` VRAM-resident `VTQ_T4`).
- **TDP Disclosure**: `r4.1`–`r6` were measured on a stock `350 W` RTX 3090 (`GDDR 836.2 GB/s`); `r8` (final) was measured on a stock `390 W` AIB RTX 3090 (`GDDR 838.9 GB/s`).

### 1. Pure Prefill (`axd vx-prefill`, `4K / 16K / 32K`, Best-of-3)

FFN `M=512` sustains **`284.5 TOP/s` (~100% of RTX 3090 INT8 Tensor Core peak)** while double-buffered `FlashPrefill` + `exp2f` + `sm_86` full-rate `mma.f16.f16` preserves **`88.0%`** throughput at `32K` context.

| Prompt Length | `r4.1` (`350W`) | `r6` (`350W`) | **Final `r8` (`390W`)** | `r8` Time | vs `r6` / `r4.1` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `2,172.2 tok/s` | `2,274.4 tok/s` | **`2,527.2 tok/s`** | `1.62 s` | **`+11.1%`** / **`+16.3%`** |
| **`16K`** (`16,384 tok`) | `1,946.3 tok/s` | `2,046.5 tok/s` | **`2,375.8 tok/s`** | `6.90 s` | **`+16.1%`** / **`+22.1%`** |
| **`32K`** (`32,768 tok`) | `1,729.5 tok/s` | `1,799.7 tok/s` | **`2,223.2 tok/s`** | `14.74 s` | **`+23.5%`** / **`+28.6%`** |

### 2. Pure AR Decode (`M=1`, `--drafter none`, `T=0.0`, 100% Lossless)

Reaches **`85.9%` end-to-end effective DRAM roofline utilization** (`21.92 ms/tok` actual vs `18.82 ms` zero-overhead DRAM floor; `LM Head 100%`, `VRAM FFN 93.1%`).

| Prompt (`sparkDash` EN) | `r4.1` (`350W`) | `r6` (`350W`) | **Final `r8` (`390W`)** | Latency | vs `r6` / `r4.1` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `structured_c1` (`1→200`) | `41.79 tok/s` | `43.57 tok/s` | **`45.62 tok/s`** | `21.92 ms/tok` | **`+4.7%`** / **`+9.2%`** |
| `code_c1` (`binary_search`) | `40.94 tok/s` | `43.04 tok/s` | **`45.55 tok/s`** | `21.95 ms/tok` | **`+5.8%`** / **`+11.3%`** |
| `prose_c1` (`hash-map`) | `41.05 tok/s` | `42.84 tok/s` | **`45.54 tok/s`** | `21.96 ms/tok` | **`+6.3%`** / **`+10.9%`** |

### 3. Lossless `DFlash-2` (`M=16`, `sparkDash` EN & `sparkDash-KO`, `T=0.0` & `T=0.7`, `20/20 lossless=yes`)

20-case mean round time improved from `33.43 ms` (`r6`) to **`30.95 ms` (`r8`, `+8.0%`)** (`Target M=16`: `28.33 → 26.03 ms`, `DFlash-2`: `5.45 → 5.25 ms`).

| Suite & Prompt | Category | `T=0.0` (`r8`, Best-of-3) | `E[τ]` (`T=0.0`) | `T=0.7` (`r8`, Best-of-3) | `E[τ]` (`T=0.7`) | Lossless |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | Structured | **`527.56 tok/s`** | `15.94` | **`521.55 tok/s`** | `15.94` | 100% |
| `sparkDash` EN — `code_c1` | Code | **`417.03 tok/s`** | `12.14` | **`473.71 tok/s`** | `14.50` | 100% |
| `sparkDash` EN — `prose_c1` | Prose | **`139.75 tok/s`** | `4.25` | **`157.43 tok/s`** | `4.81` | 100% |
| `sparkDash` EN — `json_c1` | Free JSON | **`232.59 tok/s`** | `7.08` | **`288.21 tok/s`** | `9.81` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema | **`233.51 tok/s`** | `7.29` | **`272.24 tok/s`** | `8.50` | 100% |
| `sparkDash-KO` — `structured_c1` | Structured (KO) | **`525.42 tok/s`** | `15.94` | **`520.30 tok/s`** | `15.94` | 100% |
| `sparkDash-KO` — `code_c1` | Code (KO) | **`397.73 tok/s`** | `11.59` | **`393.00 tok/s`** | `11.59` | 100% |
| `sparkDash-KO` — `prose_c1` | Prose (KO) | **`107.13 tok/s`** | `3.23` | **`95.99 tok/s`** | `2.93` | 100% |
| `sparkDash-KO` — `json_c1` | Free JSON (KO) | **`238.43 tok/s`** | `7.97` | **`333.98 tok/s`** | `10.20` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema (KO) | **`233.95 tok/s`** | `8.23` | **`326.76 tok/s`** | `10.20` | 100% |

### 4. 24 GB Full-VRAM Layout & Maximum KV Cache Capacity (`Muse-Glimmer 30B 4.5bpw`)

With **39/52 Sliding-Window Attention (`W=2048`) ring buffers** (`~52 MiB` fixed) and **13 Global layers in INT8 KV (`6.60 KiB/tok`)**, KV memory is reduced by up to **7.7×** vs naive FP16 (`52.00 GiB → 6.75 GiB` at 1M). Because all 5 layers of the `DFlash-2` drafter are also SWA (`W=2048`), `DFlash-2` occupies a **constant `1.57 GiB` (`1,605.7 MiB`)** regardless of context length.

- **Fixed VRAM Base**: **`14.81 GiB`** Pure AR (Weights `14.45 GiB` + Workspace `0.36 GiB`) / **`16.38 GiB`** with `DFlash-2` ON
- **Available KV Headroom**: **`8.24 GiB`** (Pure AR) / **`6.67 GiB`** (`DFlash-2` ON) on Linux (`23.05 GiB` usable) · **`7.29 GiB` / `5.72 GiB`** on Windows WDDM (`~22.1 GiB` usable)

| Context (`ctx`) | INT8 KV (`axd` default) | FP16 SWA KV | Naive FP16 KV | Total VRAM (`DFlash-2` ON) | 24 GB Full-VRAM Fit |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`) | **`0.10 GiB`** | `0.20 GiB` | `0.41 GiB` | `16.48 GiB` | `+6.6 GiB` free |
| **`32K`** (`32,768`) | **`0.26 GiB`** | `0.50 GiB` | `1.62 GiB` | `16.64 GiB` | `+6.4 GiB` free |
| **`128K`** (`131,072`) | **`0.89 GiB`** | `1.72 GiB` | `6.50 GiB` | `17.27 GiB` | `+5.8 GiB` free |
| **`256K`** (`262,144`) | **`1.73 GiB`** | `3.35 GiB` | `13.00 GiB` | `18.10 GiB` | `+5.0 GiB` free |
| **`512K`** (`524,288`) | **`3.40 GiB`** | `6.60 GiB` | ~~`26.00 GiB`~~ | **`19.78 GiB`** | **Win & Linux OK** |
| **`1M`** (`1,048,576`) | **`6.75 GiB`** | `13.10 GiB` | ~~`52.00 GiB`~~ | **AR `21.56 GiB`** | **AR 1M · DFlash-2 `~1,012K` (Lin) / `~867K` (Win)** |

> Even with **FP16 KV (`--kv-f16`)**, 24 GB fits up to **`518K` (`DFlash-2` ON)** / **`641K` (Pure AR)** on Linux (`443K` / `567K` on Windows).

---

## RTX 3060 12GB (`sm_86`) Standard Benchmarks

<p align="center">
  <img src="docs/bench_sm86_rtx3060.png" alt="AmpereXceed-Dense RTX 3060 12GB Benchmark" width="760" />
</p>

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
- **Ampere `sm_86` / `sm_80` Kernels**:
  - `128×128` / `128×64` / `128×16` `cp.async` (`wait_group 1` overlap) + `ldmatrix.x4` + fused `inv_rot128` INT8 IMMA (`m16n8k32.u8.s8`), 2-stage `cp.async` `plain8` IMMA LM head, and native `k_vtq_qp_imma_sm86` with 4 KiB sign-baked SMEM LUT for `VTQ_T4`.
  - **155-Launch Epilogue/Norm Fusion**: 0-SMEM `postnorm_res_rmsnorm_rot512_a8` (eliminates 103 kernel launches & residual DRAM re-reads/step on 4-Norm models) and fused `flash_combine_sigmoid_rot4096_a8` (eliminates 52 Split-KV combine launches + `d_attn_out` round-trips/step).
  - **Ampere FlashAttention (`head_dim=128`, KV-INT8 / FP16)**: 48 KiB double-buffered `k_flash_prefill_m16n8k16_d128_sm86` & unified `1<=M<=32` `k_flash_spec_m16n8k16_d128_sm86` (`0.0e+00` M=1/M=16 invariance) with `exp2f`, smart SWA split capping, and full-rate `mma.f16.f16` on `sm_86`/`sm_89` (full-rate FP32-acc on `sm_80`).

### 2. Extreme 3-Way Hybrid Offload & Super-Chunk Prefill
- **3-Way Overlap**: Simultaneous `Static VRAM || Depth-2 Async PCIe H2D DMA || Multi-NUMA AVX2 CPU` with zero-WDDM-flush mapped INT8 D2H + spin-doorbell sync.
- **Pre-Unpacked Zero-Decode `u8` AVX2 Pools**: 22P convoy-free work-stealing pool (`1.0×` weight reads) for `.fitq`, and static 24P NUMA-striped pool for `.gguf`.
- **Physical NVML WDDM Guard & Super-Chunk Prefill**: Reads true physical `nvml_free` (`320 MiB` margin) to prevent WDDM paging, and amortizes PCIe H2D transfers across `4,096`-token super-chunks (`micro=256`).

### 3. Universal Dense Support, Speculative Decoding, OpenAI Server & `v0.6.0` Hardening
- **Universal Dense Architecture & Quantization Support (`v0.6.0`)**:
  - Broad support for standard dense LLMs via GGML K-quant & legacy quant formats (`14` native formats incl. `Q2_K..Q6_K`, `Q4_1..Q5_1`, `IQ4_NL/XS`), LayerNorm + non-gated GELU + projection biases + flexible `head_dim` + YaRN RoPE, alongside native `FITQ 1.0` (`.fitq`) and `FITQ-128` / `VTQ-128` (`.gguf`).
- **SpecDecode & Vision**: VRAM-resident `DFlash-2` (`B=16`), Wide SpecTree (`M=32`), unbiased `T>0` SpecInfer, Auto Domain Router (`to=user`/`to=self`), Byte-Trie JSON Schema Grammar (`$ref`/`$defs`/`enum`/`const`/`anyOf`/`oneOf`, 128B/UTF-8 keys), and 50L Auto-Tier Vision.
- **OpenAI HTTP/SSE Server (`axd serve`)**:
  - Muse-Glimmer 1.5 `<atem:function_calls>` Tool Calling (`tools`, `tool_choice`, `parallel_tool_calls`, `role: "tool"`, SSE) and `0%`-leak multi-segment reasoning separation (`reasoning_content`).
  - Full OpenAI samplers, built-in Web UI, prefix KV cache, and hardened auth/socket/local-image security (`--allow-local-images` opt-in).
- **Platform Compatibility & Hardening**:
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
