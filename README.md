# AmpereXceed-Dense (`axd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/version-v0.7.1-2563EB.svg" alt="Version v0.7.1" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Ampere%20sm__86%20%7C%20sm__80-76B900.svg" alt="CUDA Ampere sm_86 | sm_80" /></a>
  <a href="#rtx-3090-24gb-sm_86-full-vram-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203090%2024GB-1305%20E2E%20%7C%201930%20dec%20(C%3D16)-059669.svg" alt="RTX 3090 24GB 1305 E2E | 1930 pure dec C=16" /></a>
  <a href="#rtx-3060-12gb-sm_86-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203060%2012GB-80.7%20tok%2Fs%20Lossless-0284C7.svg" alt="RTX 3060 12GB 80.7 tok/s" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**AmpereXceed-Dense (`axd`)** is a native C++20/CUDA inference engine for **NVIDIA Ampere** (`sm_86` RTX 30-Series / A4000–A6000 & `sm_80` A100 / CMP 170HX).

It runs **Official `FITQ 1.0` (`.fitq`)**, **`FITQ-128` / `VTQ-128` (`.gguf`)**, and **all 30 GGML GGUF formats (28 standard + `MXFP4` + `GGML_NVFP4`)** natively on host and GPU:

- **Full-VRAM Peak Roofline Serving**: Continuous Batching (`C=1..32`) with Zero-Copy Paged Radix KV and 4-Bit FP4-KV.
- **Native Multimodal & Agents**: Gemma 4 and Muse-Glimmer Vision, Thinking, and Tool Calling.
- **Extreme 3-Way Hybrid Offloading**: Simultaneous `Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`.

### Highlights

- **24 GB GeForce RTX 3090 (`sm_86`, Full-VRAM)** — NVFP4-class+ [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`15.70 GiB` VRAM, `Eff=4.84 bpw`):
  - **Multi-Request Continuous Batching (`v0.7.1`, `C=1..16`, `390W` stock TDP)**:
    - **100% lossless Batched `DFlash-2` (`structured_c16`)**: **`1,305.26 tok/s` E2E / `1,929.65 tok/s` pure decode** (`81.6 tok/s/user`, `parity=16/16`, **`+75.6%`** over `v0.7.0`).
    - **100% lossless Batched `DFlash-2` (`code_c16`)**: **`771.63 tok/s` E2E / `1,031.21 tok/s` pure decode** (**`+57.8%`** over `v0.7.0`).
    - **Pure AR & Live SSE (`C=16`)**: **`546.67 tok/s` E2E / `628.60 tok/s` pure decode** (**`14.3×`** vs `C=1`, `parity=16/16`); **`383.09 tok/s`** 16-client HTTP/1.1 Keep-Alive SSE.
    - **4-Bit `NVFP4+FWHT-32` Paged KV**: **`243.1 MiB`** 16K-token pool (`-45.5%` vs INT8) and **`716.98 tok/s`** (`C=8`) via Zero-Copy Radix Prefix Sharing.
  - **Single-Stream Peak (`C=1`)**:
    - **100% lossless (`--no-relax`) `DFlash-2`**: up to **`527.56 tok/s` (EN)** / **`525.42 tok/s` (KO)**.
    - **Pure AR & Pure Prefill**: **`45.54–45.62 tok/s`** Pure AR (**`85.9%`** DRAM roofline); **`2,527.2 / 2,375.8 / 2,223.2 tok/s`** at **`4K / 16K / 32K`** (`284.5 TOP/s` FFN IMMA).
- **24 GB GeForce RTX 3090 (`sm_86`, `350 W` stock TDP, Full-VRAM)** — [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) (`30.70B` dense, `60L = 50 SWA + 10 Global K==V`, `13.75 GiB`, `Eff=3.84 bpw` + `DFlash` `756 MiB`):
  - **Single-Stream (`C=1`)**:
    - **100% lossless (`--no-relax`) `DFlash`**: up to **`336.77 tok/s` (EN)** / **`313.00 tok/s` (KO)** (`244.27 tok/s` KO Code, `213.61 tok/s` KO JSON Schema).
    - **Pure AR & Pure Prefill**: **`39.55–39.98 tok/s`** Pure AR; **`1,418.8 / 1,219.5 / 1,013.6 tok/s`** at **`4K / 16K / 32K`**.
  - **Multi-Request Continuous Batching (`C=16`) & Long Context**:
    - **Batched `DFlash`**: **`634.50 tok/s` E2E / `872.37 tok/s` pure decode** (`structured_c16`, `parity=16/16`) & **`339.69 tok/s` E2E / `413.79 tok/s` pure decode** (`code_c16`).
    - **Pure AR & `128K` FP4-KV**: **`326.20 / 343.92 tok/s`** Pure AR (**`9.5×`** vs `C=1`); **`128K`** Full-VRAM (`17.94 GiB` planned / `~18.05 GiB` runtime, saving `106.85 GiB` vs naive FP16).
- **12 GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM)** — **27.85B dense model** (`Muse-Glimmer-1.5-30B`):
  - **100% lossless (`--no-relax`) `DFlash-2`**: up to **`80.68 tok/s` (EN)** / **`78.76 tok/s` (KO)**.
  - **Pure AR & Pure Prefill**: **`11.39–12.72 tok/s`** Pure AR and **`534.6–598.8 tok/s`** `4K–32K` Pure Prefill.

**Jump to:** [Models](#pre-quantized-fitq-multi-model-hub-original--uncensored) · [Quick Start](#quick-start) · [RTX 3090 (Muse-Glimmer)](#rtx-3090-24gb-sm_86-full-vram-standard-benchmarks) · [RTX 3090 (Gemma 4 31B)](#6-gemma-4-31b-it-fitq_t3p5_t4-full-vram-benchmarks-350-w-stock-tdp) · [RTX 3060 12GB](#rtx-3060-12gb-sm_86-standard-benchmarks) · [Architecture](#core-architecture--ampere-optimizations) · [Probe & Planner](#hardware-probe--offload-planner) · [License](#license)

<p align="center">
  <img src="docs/bench_sm86_rtx3090.png" alt="AmpereXceed-Dense RTX 3090 24GB Benchmark" width="760" />
</p>

---

## Pre-Quantized FITQ Multi-Model Hub (Original & Uncensored)

Pre-converted **Official `FITQ 1.0` (`.fitq`)** and **`FITQ-128` (`.gguf`)** bundles are hosted on HuggingFace for **Muse-Glimmer-1.5-30B**, **Gemma 4 12B / 31B**, **Qwen3-32B**, and **Llama-3.3-70B-Instruct**.

- **Included Assets**: Bundled `DFlash` / `Companion` speculative drafters and `SHA256SUMS.txt`; every model family is E2E verified (`lossless=yes`) on real silicon.
- **`Llama-3.3-70B` Outlier Absorption**: Uses **Constant-RMS Norm Absorption** in `tools/fitq128/convert_hf_gemma4_fitq.py`.
  - Pre-quantization mathematical equivalence within FP32 rounding absorbs `37.48×` pre-norm outliers.

| Model Family | Variant | HuggingFace Repository | Quantized Tiers & Drafter | Recommended Ampere GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | Official `FITQ 1.0` (Original · 4 Tiers) | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | `11.08 / 12.77 / 15.70 / 18.63 GiB` + `DFlash-2 VTQ_T4` `1.49 GB` | **1× RTX 3090 24GB** Full-VRAM (`4.5bpw`: **`527.6`** EN / **`525.4 tok/s`** KO) |
| **Muse-Glimmer-1.5-30B** | Official `FITQ 1.0` (Uncensored · 4 Tiers) | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | `16G-32k` `11.08` · `3.5bpw` `12.77` · `4.5bpw` `15.70` · `5.5bpw` `18.63 GiB` | **1× RTX 3090 24GB / 16GB / RTX 3060 12GB** (`fitq verify` PASS) |
| **Gemma 4 12B** | Official Original | [`karwin7664/AX-Gemma-4-12B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** Full-VRAM + DFlash (`lossless=yes`) |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** Full-VRAM + DFlash (`lossless=yes`) |
| **Gemma 4 31B** | Official Original | [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** Full-VRAM (`336.8` EN / `313.0 tok/s` KO, `128K` FP4-KV) |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** 3-Way Hybrid |
| **Qwen3-32B** | Official Original | [`karwin7664/AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** Hybrid |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/AX-Qwen3-32B-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** Hybrid |
| **Llama-3.3-70B** | Official Original | [`karwin7664/AX-Llama-3.3-70B-Instruct-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** Full-VRAM / **RTX 3090 24GB** 3-Way Hybrid |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** Full-VRAM / **RTX 3090 24GB** 3-Way Hybrid |

#### E2E Verification & Bundle Notes

- **Muse-Glimmer Original (`4.5bpw` on RTX 3090 24GB)**: **`527.6 tok/s`** EN / **`525.4 tok/s`** KO (`lossless=yes`), **`45.62 tok/s`** AR, **`2,527 / 2,223 tok/s`** 4K / 32K Prefill.
  - Tier VRAM sizes: `16G-32k` `11.08 GiB` · `3.5bpw` `12.77 GiB` · `4.5bpw` `15.70 GiB` · `5.5bpw` `18.63 GiB`.
- **Muse-Glimmer Uncensored**: Built from `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` (`apache-2.0`, `1,645/1,645` tensors `fitq verify` PASS).
  - Tier disk sizes: `16G-32k` `11.08 GiB` (`13.83 GB`) · `3.5bpw` `12.77 GiB` (`15.63 GB`) · `4.5bpw` `15.70 GiB` (`18.78 GB`) · `5.5bpw` `18.63 GiB` (`21.93 GB`).
- **Gemma 4 12B (Original & Uncensored)**: E2E verified (`lossless=yes`) Full-VRAM + `DFlash` on RTX 3060 12GB / RTX 3090 24GB.
- **Gemma 4 31B (`FITQ_T3P5_T4`, `350W` RTX 3090 24GB)**:
  - Original: **`336.8 tok/s`** EN / **`313.0 tok/s`** KO (`lossless=yes`), **`39.98 tok/s`** AR, **`1,419 / 1,014 tok/s`** 4K / 32K Prefill, **`634.5 E2E / 872.4 dec`** @ `C=16`, up to **`128K`** FP4-KV.
  - Uncensored (Heretic): Same `13.75 GiB` Full-VRAM / `128K` FP4-KV profile on RTX 3090 24GB or 3-Way Hybrid on RTX 3060 12GB (`lossless=yes` verified).
- **Qwen3-32B (V100 E2E verified)**:
  - Original: `FITQ_T3P5_T4` EN Code **`139.85 tok/s`**, `FITQ_T3` **`110.51 tok/s`**.
  - Uncensored: `FITQ_T3` EN Code **`112.14 tok/s`** (`E[τ]=7.50`).
- **Llama-3.3-70B (V100 32GB E2E verified)**:
  - Original: `FITQ_T3` EN Code **`37.16 tok/s`** (`E[τ]=5.50`), KO Prose **`21.46 tok/s`**.
  - Uncensored: `FITQ_T3` EN Code **`28.33 tok/s`** (`E[τ]=4.40`), KO Prose **`24.42 tok/s`**.

---

## Quick Start

### 1. Build & Verify (Windows & Linux)

Requires **CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, and a **C++20 compiler** (MSVC 2022 or GCC 13+ / Clang 16+).

#### Linux (`x86_64`)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (26/26) & live GPU/CPU kernel parity check (0 failures)
./build-cuda/axd-host-tests
./build-cuda/axd kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (26/26) & live GPU/CPU kernel parity check (0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

### 2. Prepare Weights (`.fitq` or `.gguf`)

- **Option A — Official `FITQ 1.0` (`.fitq`)**: Quantize from HuggingFace via [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) or [`wjsghk7664/fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) (`--single-node`) to `./models/muse_glimmer_fitq/model.fitq`.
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

# 4. Production OpenAI HTTP/1.1 Keep-Alive + SSE Server
#    (Continuous Batching, Paged Radix KV, FP4-KV, LoRA, Multi-GPU)
./build-cuda/axd serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode int8 \
  --host 127.0.0.1 --port 8080 --ctx 8192 --no-relax --device 0
  # Optional: --kv-mode fp4 | --devices 0,1 | --lora adapter.gguf:0.8
  #           --mmproj gemma4_mmproj.gguf --vision-tokens 280 | --allow-remote-images

# 5. Multi-Request Continuous Batching Benchmark (sparkDash C=1..16, Best-of-3, Bit-Exact Parity)
./build-cuda/axd bench-serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --prompt-file /path/to/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --paged-kv-tokens 16384 \
  --ctx 4096 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity --device 0

# 6. Interactive Terminal REPL (`axd chat`, with /reset, /clear, /stats, /temp, /sys)
./build-cuda/axd chat \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 8192 --device 0
```

- Pass `--model ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf` to run the `FITQ-128` `.gguf` backend with the same flags.
- Standard `sparkDash` EN / KO JSON prompts are available in [`AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed/tree/main/benchmarks/prompts/qwen4_35b).

---

## RTX 3090 24GB (`sm_86`) Full-VRAM Standard Benchmarks

Measured on full-TDP **RTX 3090 24GB** (`sm_86`, 82 SMs, Linux TCC, `GDDR 836–839 GB/s`) with **`sparkDash` EN** & **`sparkDash-KO`**.

- **Protocol**: **Best-of-3** (`--reps 3`), `--no-relax` (100% lossless), `--ctx 8192` decode, `axd vx-prefill --ctx 32832` for `4K / 16K / 32K` pure prefill.
- **Target Model**: [`karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) (`27.85B` dense, `52L`, `H=6656`, `FFN=19968`, `Eff=4.84 bpw`, `15.70 GiB` active VRAM — **100% Full-VRAM**).
  - **Quant Recipe**: `Attn=t5/t6`, `FFN=t4/t5`, `Head=plain8`.
- **Speculative Drafter**: `muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf` (`5L`, `B=16`, `1.49 GB` VRAM-resident `VTQ_T4`).
- **TDP Disclosure**: `r4.1`–`r6` measured on stock `350 W` RTX 3090 (`GDDR 836.2 GB/s`); `r8` (final) measured on stock `390 W` AIB RTX 3090 (`GDDR 838.9 GB/s`).

### 1. Pure Prefill (`axd vx-prefill`, `4K / 16K / 32K`, Best-of-3)

- FFN `M=512` sustains **`284.5 TOP/s`** (~100% of RTX 3090 INT8 Tensor Core peak).
- Double-buffered `FlashPrefill` + `exp2f` + `sm_86` full-rate `mma.f16.f16` preserves **`88.0%`** throughput at `32K` context.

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

### 4. Multi-Request Continuous Batching (`v0.7.1`, `C=1..16`, Paged Radix KV & 4-Bit FP4-KV)

<p align="center">
  <img src="docs/bench_sm86_rtx3090_batch.png" alt="AmpereXceed-Dense v0.7.1 RTX 3090 Continuous Batching & FP4-KV Benchmark" width="760" />
</p>

- **Hardware & Footprint**: Full-TDP **`390 W` RTX 3090 24GB** (`sm_86`, Linux TCC, `GDDR 837.5 GB/s`, `15.37–17.77 GiB` 100% Full-VRAM).
- **Command & Suite**: `axd bench-serve --max-slots 16 --paged-kv-tokens 16384 --ctx 4096 --max-tokens 256 --no-relax --reps 3` on **`sparkDash` `structured_c16.json` & `code_c16.json`**.
- **Reported Metrics**: **End-to-End aggregate (`E2E`, including batched prefill)** and **Pure Decode (`pure_dec`, steady-state decode window)**.

#### 4a. `sparkDash` `structured_c16` & `code_c16` — Pure AR vs 100% Lossless Batched `DFlash-2` (`INT8 Paged+Radix KV`, `445.8 MiB`)

| Workload (`sparkDash`) | Concurrency | Pure AR (`T=0.0`, E2E / Pure Dec) | Batched `DFlash-2` (`T=0.0`, E2E / Pure Dec) | `E[τ]` (`T=0.0`) | Batched `DFlash-2` (`T=0.7`, E2E / Pure Dec) | `E[τ]` (`T=0.7`) | Lossless / Parity |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `43.57 / 44.09 tok/s` | **`437.47 / 520.06 tok/s`** | `15.94` | **`435.99 / 516.82 tok/s`** | `15.94` | 100% (`1/1`) |
| **`structured_c16`** | **`C=4`** | `160.81 / 167.06 tok/s` | **`910.05 / 1,184.99 tok/s`** (`227.5/u`) | `15.94` | **`899.06 / 1,163.86 tok/s`** | `15.94` | 100% (`4/4`) |
| **`structured_c16`** | **`C=8`** | `305.44 / 329.28 tok/s` | **`1,167.77 / 1,654.68 tok/s`** (`146.0/u`) | `15.94` | **`1,149.75 / 1,614.53 tok/s`** | `15.94` | 100% (`8/8`) |
| **`structured_c16`** | **`C=16`** | **`546.67 / 628.60 tok/s`** (**`14.3×`** dec) | **`1,305.26 / 1,929.65 tok/s`** (`81.6/u`) | `15.94` | **`1,277.68 / 1,869.41 tok/s`** (`79.9/u`) | `15.94` | 100% (`16/16`) |
| **`code_c16`** | **`C=1`** | `43.67 / 44.23 tok/s` | **`360.53 / 417.14 tok/s`** | `12.75` | **`306.41 / 459.14 tok/s`** | `14.50` | 100% |
| **`code_c16`** | **`C=4`** | `159.91 / 167.45 tok/s` | **`607.16 / 743.85 tok/s`** (`151.8/u`) | `10.62` | **`526.48 / 650.25 tok/s`** | `10.65` | 100% |
| **`code_c16`** | **`C=8`** | `301.92 / 330.06 tok/s` | **`725.68 / 923.96 tok/s`** (`90.7/u`) | `9.86` | **`685.11 / 878.83 tok/s`** | `9.96` | 100% |
| **`code_c16`** | **`C=16`** | **`487.81 / 573.98 tok/s`** (**`13.0×`** dec) | **`771.63 / 1,031.21 tok/s`** (`48.2/u`) | `9.83` | **`758.69 / 995.16 tok/s`** (`47.4/u`) | `9.56` | 100% |

**Ampere High-Concurrency Scaling Overhaul (`v0.7.1`, `+75.6%` E2E / `2.6×` Pure Decode at `C=16`)**:

- **`2×4` Warp-Tiled `128×128×64` FITQ IMMA + SM-Wave Split-K**:
  - Replaces `8×1` `K=32` with XOR-swizzled double-buffered SMEM `sm.a[2][128][64]` + `cp.async` `sm.b[2][128][64]`.
  - Overlaps 32 `mma.sync.m16n8k32` per single `__syncthreads()` (`4×` less B-SMEM traffic, `2×` fewer barriers, `0 B` spills).
  - Adds architecture-general `sms`-wave Split-K (`K >= 12288` for narrow-`M` `FFN Down`), cutting `M=256` target decode to **`102.6 ms`** (`attn 24.7 ms`, `vram_ffn 72.5 ms`, `head 3.3 ms`).
- **Batched Prefill + `max_batch=1024` + Anti-Stagger Coalescing**:
  - `k_flash_batch_prefill_m16n8k16_d128_sm86` packs multi-slot prefills into 1–3 fused Tensor-Core passes.
  - Enters decode with all `C=16` slots in `100%` lockstep (`avg_C=16.00`), cutting `C=16` prefill latency by `~2×`.
- **Native Ampere `VTQ_T4` `64×64` IMMA + Fused Plain8 LM-Argmax + Overlapped Async Tap Ingest**:
  - Eliminates scalar `dp4a` drafter bottlenecks and `202K`-vocab `d_logits` global traffic on greedy steps (`head = 2.8–3.3 ms` @ `M=64..256`).
  - Removes host sync stalls between target taps and DFlash proposals (`C=4` draft `13.5 → 9.8 ms/rnd`).

#### 4b. 4-Bit `NVFP4-E2M1 + FWHT-32` KV Cache (`--kv-mode fp4`) + Zero-Copy Radix Prefix Sharing

- **Configuration**: `--kv-mode fp4 --paged-kv-tokens 16384 --shared-prefix-repeats 4` on `code_c16.json`.
- **VRAM Savings**: Total 16-slot KV VRAM drops to **`243.1 MiB`** (**`-45.5%`** vs INT8 `445.8 MiB`, **`-92.7%`** vs naive FP16 `3.25 GiB`).
- **Prefix Reuse**: Reuses **`4,352`** prefix tokens at `C=16` (`50.9–58.0%` Paged Radix hit rate, **`+55.3%`** at `C=8` and **`+42.8%`** at `C=16` over `v0.7.0`).

| Concurrency | `FP4-KV` Pure AR (`T=0.0`, E2E / Pure Dec) | `FP4-KV` Batched `DFlash-2` (`T=0.0`, E2E / Pure Dec) | `E[τ]` (`DFlash-2`) | Amortized Prefill / Req | Reused Prefix Tokens | Paged Radix Hit Rate |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1`** | `40.64 / 40.67 tok/s` | **`312.61 / 321.71 tok/s`** | `12.14` | **`26.1 ms`** | `272 tok` | `42.1–58.0%` |
| **`C=8`** | `244.32 / 245.13 tok/s` | **`716.98 / 730.24 tok/s`** (`89.6/u`) | `11.61` | **`6.9 ms`** | `2,176 tok` | `48.8–51.1%` |
| **`C=16`** | `410.94 / 413.36 tok/s` | **`655.04 / 662.86 tok/s`** (`40.9/u`) | `10.23` | **`5.3 ms`** | **`4,352 tok`** | `50.9–52.2%` |

**Live `axd serve` v0.7.1 Commercial E2E Verification (`10/10 PASS` on RTX 3090 24GB)**:

- **Persistent HTTP/1.1 Keep-Alive Core**: `/health`, `/v1/models`, `/tokenize` & `/detokenize` roundtrip, `/slots` (`16` slots), and `/metrics` (Prometheus).
- **OpenAI API Coverage**: `/v1/embeddings` (`batch=2`, `dim=6656`, L2 norm `1.00000`) and `/v1/chat/completions` (`n=2`, `logprobs=true`, `top_logprobs=5`).
  - Also verified `/v1/completions` with multi-prompt arrays and token-ID arrays.
- **Tool Calling & Schema Coexistence**: Forced grammar-constrained tool calling + `response_format` coexistence (`{"city":"Seoul","unit":"celsius"}`).
- **Live Load & Cancellation**: **16-client concurrent Keep-Alive SSE (`383.09 tok/s` end-to-end HTTP SSE, `+36.9%` over `v0.7.0`)**.
  - Immediate client disconnect cancellation verified (`axd_requests_cancelled_total=1`, `active_slots=0`).

### 5. 24 GB Full-VRAM Layout & Maximum KV Cache Capacity (`Muse-Glimmer 30B 4.5bpw`)

- **Hybrid KV Layout**: **39/52 Sliding-Window Attention (`W=2048`)** ring buffers (`~52 MiB` INT8 / `~29 MiB` FP4 fixed).
  - **13 Global layers**: INT8 (`6.60 KiB/tok`) or 4-bit `NVFP4+FWHT-32` (`3.66 KiB/tok`).
- **Compression vs Naive FP16**: Up to **7.7× (INT8)** or **13.9× (FP4)** smaller (`52.00 GiB → 6.75 GiB` INT8 / **`3.74 GiB` FP4** at `1M`).
- **Constant Drafter Footprint**: All 5 layers of `DFlash-2` are SWA (`W=2048`), occupying a **constant `1.57 GiB` (`1,605.7 MiB`)** at any context length.
- **Fixed VRAM Base**: **`14.81 GiB`** Pure AR (Weights `14.45 GiB` + Workspace `0.36 GiB`) / **`16.38 GiB`** with `DFlash-2` ON.
- **Available KV Headroom**: **`8.24 GiB`** (Pure AR) / **`6.67 GiB`** (`DFlash-2` ON) on Linux (`23.05 GiB` usable) · **`7.29 GiB` / `5.72 GiB`** on Windows WDDM (`~22.1 GiB` usable).

| Context (`ctx`) | **FP4 KV (`--kv-mode fp4`)** | INT8 KV (`axd` default) | FP16 SWA KV | Naive FP16 KV | Total VRAM (`DFlash-2` + INT8 / FP4) | 24 GB Full-VRAM Fit |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`) | **`0.06 GiB`** | `0.10 GiB` | `0.20 GiB` | `0.41 GiB` | `16.48 / 16.44 GiB` | `+6.6 GiB` free |
| **`32K`** (`32,768`) | **`0.14 GiB`** | `0.26 GiB` | `0.50 GiB` | `1.62 GiB` | `16.64 / 16.52 GiB` | `+6.5 GiB` free |
| **`128K`** (`131,072`) | **`0.49 GiB`** | `0.89 GiB` | `1.72 GiB` | `6.50 GiB` | `17.27 / 16.87 GiB` | `+6.2 GiB` free |
| **`256K`** (`262,144`) | **`0.96 GiB`** | `1.73 GiB` | `3.35 GiB` | `13.00 GiB` | `18.10 / 17.34 GiB` | `+5.7 GiB` free |
| **`512K`** (`524,288`) | **`1.89 GiB`** | `3.40 GiB` | `6.60 GiB` | ~~`26.00 GiB`~~ | `19.78 / 18.27 GiB` | **Win & Linux OK** |
| **`1M`** (`1,048,576`) | **`3.74 GiB`** | `6.75 GiB` | `13.10 GiB` | ~~`52.00 GiB`~~ | **`20.12 GiB` (FP4 + DFlash-2!)** | **1M DFlash-2 OK on Win & Lin (FP4) · AR 1M (INT8)** |

- **FP16 KV (`--kv-f16`)**: 24 GB fits up to **`518K` (`DFlash-2` ON)** / **`641K` (Pure AR)** on Linux (`443K` / `567K` on Windows).
- **4-bit `FP4 KV`**: 24 GB comfortably fits **`1M+` context (`~1.8M` Linux / `~1.5M` Windows)** with `DFlash-2` enabled.

### 6. Gemma 4 31B IT (`FITQ_T3P5_T4` Full-VRAM Benchmarks, `350 W` Stock TDP)

Measured on a stock **`350 W` RTX 3090 24GB** (`sm_86`, 82 SMs, Linux TCC, `GDDR 835–837.5 GB/s`, `23.10 GiB` usable VRAM, zero thermal slowdown, commit `dbf7f17`).

- **Protocol**: Standard **`sparkDash` EN** & **`sparkDash-KO`** (**Best-of-3**, `--reps 3`, `--no-relax` 100% lossless, `--kv-mode int8`, `--ctx 8192` decode, `axd vx-prefill --ctx 32832` pure prefill).
- **Target Model**: [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) — `gemma4_31b_it_fitq_t3p5_t4.gguf` (`30.70B` dense, `60L = 50 Local SWA (D=256) + 10 Global K==V (D=512)`, Tied Head).
  - **Quant & Footprint**: `Attn=FITQ_T4`, `LocalFFN=FITQ_T3P5`, `GlobalFFN=FITQ_T4`, `Eff=3.84 bpw`, `13.74 GiB` weights / `13.75 GiB` disk (**100% Full-VRAM**).
- **Speculative Drafter**: `gemma4_31b_it_dflash_fitq_t4.gguf` (`5L`, `B=16`, `756 MiB` disk, `963.7 MiB` single-slot / `1,895.4 MiB` 16-slot VRAM reserve).

#### 6a. Pure Prefill (`axd vx-prefill`, `INT8 KV`, `max_batch=4096`) & Full-VRAM Context Budget

Powered by Ampere `sm_86` Tensor-Core `D=256/512` `FlashPrefill` (`5.8×` / `2.7×` in `axd kcheck` Suite 9) and Zero-SMEM `QKV-Prep` + `4-Norm` + `GeGLU` (`K=21504`) fusion:

| Prompt Length (`axd vx-prefill`, INT8 KV) | Throughput (Best-of-3) | Prefill Time | vs `4K` Retention |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | **`1,418.8 tok/s`** | `2.89 s` (`2,886.95 ms`) | `100.0%` |
| **`16K`** (`16,384 tok`) | **`1,219.5 tok/s`** | `13.44 s` (`13,435.47 ms`) | `86.0%` |
| **`32K`** (`32,768 tok`) | **`1,013.6 tok/s`** | `32.33 s` (`32,328.36 ms`) | `71.4%` |

| Context (`ctx`) & KV Mode (`axd plan`, `DFlash` ON) | KV Cache VRAM | Saved vs Naive FP16 KV | Total VRAM (`23.10 GiB` Linux) | 24 GB Full-VRAM Fit |
| :--- | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`, INT8 KV — runtime) | `966.5 MiB` | `5.93 GiB` (vs `6.88 GiB`) | `15.84 GiB` (`+7.26 GiB` free) | **Win & Linux OK** |
| **`32K`** (`32,768`, INT8 KV) | `1,956.5 MiB` | `25.59 GiB` (vs `27.50 GiB`) | `16.70 GiB` (`~16.81 GiB` rt) | **Win & Linux OK** |
| **`64K`** (`65,536`, INT8 KV) | `3,276.5 MiB` | `51.80 GiB` (vs `55.00 GiB`) | `17.98 GiB` (`~18.09 GiB` rt) | **Win & Linux OK** |
| **`64K`** (`65,536`, **FP4 KV**) | **`1,787.2 MiB`** | **`53.25 GiB`** (vs `55.00 GiB`) | **`16.53 GiB`** (`~16.64 GiB` rt) | **Win & Linux OK** |
| **`128K`** (`131,072`, **FP4 KV**) | **`3,227.2 MiB`** | **`106.85 GiB`** (vs `110.00 GiB`) | **`17.94 GiB`** (`~18.05 GiB` rt) | **+5.0 GiB free on 24 GB!** |

#### 6b. Single-Stream Pure AR (`M=1`) & 100% Lossless `DFlash` (`M=16`, `sparkDash` EN & `sparkDash-KO`, `T=0.0` & `T=0.7`)

- **Verification**: All 15 `DFlash` runs (`10× T=0.0` + `5× T=0.7`) and all 7 Pure AR runs passed with **`100% lossless=yes`**.
- **`M=32` Comparison (`T=0.0`)**: `structured_c1` `322.17 tok/s` (`E[τ]=12.75`), `code_c1` `212.26 tok/s` (`8.79`), `prose_c1` `98.39 tok/s` (`3.98`) — confirming `M=16` is optimal on Full-VRAM.

| Suite & Prompt | Category | Pure AR (`M=1`, `T=0.0`) | `DFlash` `M=16` (`T=0.0`, Best-of-3) | `E[τ]` (`T=0.0`) | vs AR | `DFlash` `M=16` (`T=0.7`, Best-of-3) | `E[τ]` (`T=0.7`) | Lossless |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | Structured | `39.98 tok/s` | **`336.77 tok/s`** | `13.42` | **`8.42×`** | **`332.65 tok/s`** | `13.42` | 100% |
| `sparkDash` EN — `code_c1` | Code | `39.71 tok/s` | **`219.16 tok/s`** | `8.79` | **`5.52×`** | **`210.55 tok/s`** | `8.50` | 100% |
| `sparkDash` EN — `prose_c1` | Prose | `39.87 tok/s` | **`98.20 tok/s`** | `3.92` | **`2.46×`** | **`80.70 tok/s`** | `3.27` | 100% |
| `sparkDash` EN — `json_c1` | Free JSON | `39.88 tok/s` | **`164.31 tok/s`** | `6.54` | **`4.12×`** | — | — | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema (`valid`) | `39.55 tok/s` | **`152.21 tok/s`** | `6.22` | **`3.85×`** | — | — | 100% |
| `sparkDash-KO` — `structured_c1` | Structured (KO) | — | **`313.00 tok/s`** | `12.75` | **`~7.83×`** | — | — | 100% |
| `sparkDash-KO` — `code_c1` | Code (KO) | `39.79 tok/s` | **`244.27 tok/s`** | `9.81` | **`6.14×`** | **`203.76 tok/s`** | `8.23` | 100% |
| `sparkDash-KO` — `prose_c1` | Prose (KO) | `39.95 tok/s` | **`67.10 tok/s`** | `2.68` | **`1.68×`** | **`51.37 tok/s`** | `2.09` | 100% |
| `sparkDash-KO` — `json_c1` | Free JSON (KO) | — | **`168.35 tok/s`** | `6.71` | **`~4.22×`** | — | — | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema (KO, `valid`) | — | **`213.61 tok/s`** | `8.79` | **`~5.40×`** | — | — | 100% |

#### 6c. Multi-Request Continuous Batching (`axd bench-serve`, `C=1..16`, `INT8 Paged Radix KV`)

- **Command**: `axd bench-serve --max-slots 16 --paged-kv-tokens 8192 --ctx 4096 --kv-mode int8 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity`.
- **VRAM Footprint**: `17.90 GiB` Pure AR / `19.75 GiB` Batched DFlash; 16-slot INT8 Paged KV `3,913.6 MiB` (saving `51.18 GiB` vs naive `55.00 GiB` FP16).

| Workload (`sparkDash`) | Concurrency | Pure AR (`T=0.0`, E2E / Pure Dec) | Batched `DFlash` (`T=0.0`, E2E / Pure Dec) | `E[τ]` (`DFlash`) | Mean TTFT (AR / DFlash) | Lossless / `C=1` Parity (AR / DFlash) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `35.89 / 36.13 tok/s` | **`279.37 / 303.36 tok/s`** | `12.75` | `74.5 / 75.5 ms` | 100% (`1/1` / `1/1`) |
| **`structured_c16`** | **`C=4`** | `95.28 / 96.41 tok/s` | **`461.07 / 493.38 tok/s`** (`115.3/u`) | `13.42` | `75.6 / 77.4 ms` | 100% (`4/4` / `4/4`) |
| **`structured_c16`** | **`C=8`** | `203.55 / 210.23 tok/s` | **`596.08 / 740.14 tok/s`** (`74.5/u`) | `13.42` | `76.1 / 77.9 ms` | 100% (`8/8` / `8/8`) |
| **`structured_c16`** | **`C=16`** | **`326.20 / 343.92 tok/s`** (**`9.5×`** dec) | **`634.50 / 872.37 tok/s`** (`39.7/u`) | `13.42` | `76.5 / 77.4 ms` | 100% (**`16/16` / `16/16`**) |
| **`code_c16`** | **`C=1`** | `35.79 / 36.12 tok/s` | **`205.96 / 221.94 tok/s`** | `9.44` | `93.3 / 93.8 ms` | 100% (`1/1` / `1/1`) |
| **`code_c16`** | **`C=4`** | `93.92 / 95.18 tok/s` | **`270.20 / 276.04 tok/s`** (`67.6/u`) | `7.85` | `92.1 / 94.2 ms` | 100% (`4/4` / `3/4`) |
| **`code_c16`** | **`C=8`** | `198.10 / 204.81 tok/s` | **`366.01 / 390.76 tok/s`** (`45.8/u`) | `7.82` | `92.4 / 93.3 ms` | 100% (`8/8` / `6/8`) |
| **`code_c16`** | **`C=16`** | **`310.66 / 326.99 tok/s`** (**`9.1×`** dec) | **`339.69 / 413.79 tok/s`** (`21.2/u`) | `6.71` | `92.3 / 93.5 ms` | 100% (`13/16` / `12/16`) |

- **Lossless & `structured_c16` Parity**: All runs verify `lossless=yes`, with `100%` exact `C=1` parity on `structured_c16` (`16/16`).
- **`code_c16` Note (`C>=4`)**: Minor token-branch diffs (`13/16` AR, `12/16` Batched DFlash) stem from near-tie greedy FP32 accumulation between `M=1` GEMV and batched `M>=4` Tensor-Core GEMM.

---

## RTX 3060 12GB (`sm_86`) Standard Benchmarks

<p align="center">
  <img src="docs/bench_sm86_rtx3060.png" alt="AmpereXceed-Dense RTX 3060 12GB Benchmark" width="760" />
</p>

Measured on local hardware using the standard **`sparkDash` EN** & **`sparkDash-KO`** suites (**Best-of-3**, `--reps 3`, `--no-relax` 100% lossless).

- **Context Settings**: `--ctx 8192` decode; `--ctx 32832` for `4K / 16K / 32K` pure prefill.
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

- With `DFlash-2` in VRAM (`1.23 GiB`), `.fitq` (`3.42 bpw`) keeps **`64.8%`** of FFN in Static VRAM (`28.6%` DMA / `6.6%` CPU, `0.43 GiB` CPU).
- Compared to `.gguf` (`53.6–56.2%` VRAM, `1.33–1.64 GiB` CPU), `.fitq` gains **`+10.1%` to `+19.1%`** across every workload.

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

- Pure prefill separated from TTFT (`--prefill-only`, `sc_cap=4096`, `micro=256`, Best-of-3), sustaining **`~467–599 tok/s`** up to `32K` inside 12 GB VRAM.
- `.gguf` (`FITQ-SP8`) edges ahead by ~7–12% on long prefill via uniform 128-element tiles without `rot_in=512` FWHT between GLU and Down.

| Prompt Length | Baseline `v0.5.0` | Optimized `.gguf` (`3.73 bpw`, 70–73% VRAM) | Official `.fitq` (`3.42 bpw`, 83.0% VRAM) |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `420.6 tok/s` | **`598.8 tok/s`** (`6.84 s`) | **`534.6 tok/s`** (`7.66 s`) *(572.8 @ `--ctx 4160`)* |
| **`16K`** (`16,384 tok`) | — | **`548.1 tok/s`** (`29.89 s`) | **`498.5 tok/s`** (`32.87 s`) |
| **`32K`** (`32,768 tok`) | — | **`500.7 tok/s`** (`65.44 s`) | **`467.0 tok/s`** (`70.17 s`) |

---

## Core Architecture & Ampere Optimizations

### 1. Dual Native FITQ Engines & Ampere Tensor Cores

- **Official `FITQ 1.0` (`.fitq`)**:
  - Direct loader for Hessian-calibrated containers (`t2..t6`, `plain8` LM head, `int8row` embed, `exact` Vision).
  - Bit-exact horizontal FFN slicing on `lcm(rot_out, rot_in)` boundaries.
- **`FITQ-128` (`.gguf`)**: Calibration-free Hadamard-128 trellis (`FITQ_T2..T5`), coalesced `FITQ-SP8` super-tiles, and GPU quantizer (`axd quantize`).
- **Ampere `sm_86` / `sm_80` GEMM & LM-Head Kernels**:
  - `128×128` / `128×64` / `128×16` `cp.async` (`wait_group 1` overlap) + `ldmatrix.x4` + fused `inv_rot128` INT8 IMMA (`m16n8k32.u8.s8`) with wave-tail Split-K (`K>=4096`).
  - **Persistent `R=2..32` & `128×128` `R>=33` `plain8` IMMA Fused LM-Argmax**: `0` global `d_logits` DRAM traffic (**92.6% peak memory bandwidth** on Gemma 4 `K=5376`).
  - **Native `VTQ_T4` IMMA**: `k_vtq_qp_imma_sm86` with 4 KiB sign-baked SMEM LUT.
- **Universal Multi-Model Zero-SMEM Epilogue/Norm/GLU Fusion**:
  - 0-SMEM `postnorm_res_rmsnorm_rot{256,512}_a8` across fused and mixed-code `Q/K/V` layers.
  - Eliminates 103–120+ launches & residual DRAM passes/step on Muse-Glimmer 52L and Gemma 4 31B 60L (`K=5376`) / 12B (`K=3840`).
  - **Zero-SMEM/Zero-Spill 2-Pass `GLU+FWHT-512+A8`** up to `K=32768` (Gemma 4 31B `21504`, Qwen3-32B `25600`, Llama-3.3-70B `28672`).
  - **Universal Zero-SMEM `SplitKV-Combine+FWHT-{256,512,4096}+A8`** (`D=128/256/512`, `K<=8192`).
- **Ampere Full-Rate Tensor-Core FlashAttention (`head_dim=128 / 256 / 512`, KV-INT8 / FP16 / FP4)**:
  - **Prefill**: XOR-swizzled `k_flash_prefill_m16n8k16_d{128,256,512}_sm86` (**`4.5×–7.9×`** on Gemma 4 `D=256/512`).
  - **Decode & Continuous Batching (`C=1..32`)**: Unified Split-KV Decode/SpecDecode `k_flash_tc_spec_batch_d{256,512}_sm86` (**`3.1×–5.1×`** on Gemma 4 `D=256/512`).
  - **Gemma 4 & FP4-KV**: Zero-SMEM `k_qkv_prep_gemma4_d{256,512_keqv}_fast` and register-pinned 4-bit FP4-KV (`D=128/256/512`).

### 2. Extreme 3-Way Hybrid Offload & Super-Chunk Prefill

- **3-Way Overlap**: Simultaneous `Static VRAM || Depth-2 Async PCIe H2D DMA || Multi-NUMA AVX2 CPU` with zero-WDDM-flush mapped INT8 D2H + spin-doorbell sync.
- **Pre-Unpacked Zero-Decode `u8` AVX2 Pools**: 22P convoy-free work-stealing pool (`1.0×` weight reads) for `.fitq`, and static 24P NUMA-striped pool for `.gguf`.
- **Physical NVML WDDM Guard**: Reads true physical `nvml_free` (`320 MiB` margin) to prevent WDDM paging.
- **Super-Chunk Prefill**: Amortizes PCIe H2D transfers across `4,096`-token super-chunks (`micro=256`).

### 3. `v0.7.0` Commercial Serving Engine, Multi-GPU, LoRA, PLE & Hardening

- **Continuous Batching & Dynamic Paged Radix KV (`v0.7.0`)**:
  - **`ContinuousBatchScheduler`**: `C=1..32` Pure AR & `C=1..16` **100% Lossless Batched `DFlash-2`** (greedy + GPU SpecInfer Theorem 3.1 `T>0`).
  - **Scheduling & Cancellation**: Chunked Prefill Interleaving (`--prefill-chunk`) and Immediate Client Disconnect Cancellation (queued & active slots).
  - **Dynamic Paged Radix KV**: `kKvBlockSize=16` Zero-Copy Radix Prefix Sharing (`--paged-kv-tokens`) with automatic LRU eviction and SWA block trimming.
  - **4-Bit `FP4-KV` (`--kv-mode fp4`)**: `NVFP4-E2M1 + FWHT-32` KV Cache (`-45.5%` VRAM vs INT8, register-pinned `head_dim=128` kernel).
- **Multi-GPU & Runtime LoRA**:
  - **Multi-GPU Pipeline Parallelism (`--devices 0,1,...`)**: Proportional VRAM layer sharding with bit-exact streaming (`max_logit_diff=0.00e+00`, `emb_cos=1.0000000`).
  - **Runtime LoRA (`--lora <adapter.gguf>[:scale]`)**: GPU `launch_lora_add` on Attention (`Q/K/V/O`) & FFN (`Gate/Up/Down`), Windows drive-safe CLI & multi-shard split GGUF support.
- **Gemma 4 Full Multimodal, Native Chat/Thinking/Tools & All-30 GGML Codecs**:
  - **Native Gemma 4 27L Vision Encoder**: `--mmproj`, `--vision-tokens 70..1120`, `tools/fitq128/convert_hf_gemma4_mmproj.py`.
    - 2D axial RoPE (`head_dim=72`), 3×3 spatial pooling, and RMS-no-scale projection.
    - **Bidirectional Intra-Image SWA FlashPrefill** (`d_vision_block_id`): preserves `>1K` SWA window bounds, multi-GPU pipeline stage spans, and chunk-boundary integrity.
  - **Official Gemma 4 Chat Template, Thinking & Native Tool Calling**:
    - Supports `<|think|>`, `<|channel>thought\n...<channel|>`, `<|tool>declaration:...<tool|>`, and recursive-descent `<|tool_call>call:...<tool_call|>` parsing.
    - Same-turn agentic loop KV prefix preservation, `0%`-leak `Gemma4OutputStreamParser`, and default `max_tokens=4096` (`AXD_DEFAULT_MAX_TOKENS`).
  - **`M=32` Wide SpecTree & DFlash v1/v2**:
    - Up to 32-node multi-branch speculative trees (`--spec-m 32`), lossless `T>0` unbiased dynamic tree builder, and `--spec-m 1` drafter-load bypass.
    - Supports `DFlash-2` (trilinear selector + `propose_chained_continuation`) and `DFlash v1` (`k_dflash1_build_proposal`).
  - **All 30 GGML GGUF Formats — 28 Standard + `MXFP4` + `GGML_NVFP4` (Host + Ampere `sm_86`/`sm_80` GPU)**:
    - Formats (`30/30` verified in `axd kcheck`): `F32, F16, BF16, Q4_0..Q8_1, Q1_0, Q2_0, Q2_K..Q8_K, IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4`.
    - Kernels: L2-streaming warp-per-row GEMV (`M=1..15`), cuBLAS Tensor Core FP16 strip prefill (`M>=16`), and ODR-free pre-uploaded GPU IQ LUTs.
    - Models & RoPE: Gemma 4 `E2B`/`E4B` PLE (`ple_dim`), `rope_freqs.weight`, Gemma 3/4 SWA RoPE isolation, LayerNorm + GELU + biases + YaRN/LongRoPE.
- **Commercial OpenAI HTTP/1.1 Server (`axd serve`) & Terminal REPL (`axd chat`)**:
  - **Keep-Alive & Streaming**: Persistent HTTP/1.1 Keep-Alive (including chunked Keep-Alive SSE) and parallel `n > 1` choices.
  - **Logprobs & Completions**: GPU `logprobs`/`top_logprobs` (`0..20`), plus multi-prompt and token-ID arrays on `/v1/completions`.
  - **Endpoints**: `POST /tokenize`, `POST /detokenize`, `GET /slots`, `GET /metrics` (Prometheus), `POST /v1/embeddings` (single/batch, L2-norm, float/base64).
  - **Tooling & Reasoning**: Constrained JSON Schema Tool Arguments (forced calls), `tools` + `response_format` coexistence, Muse-Glimmer 1.5 `<atem:function_calls>` & `0%`-leak `reasoning_content` separation.
  - **Remote Vision & Interfaces**: Remote HTTP/HTTPS URLs (`--allow-remote-images`, WinHTTP / shell-free `execvp("curl")`), built-in Web UI, and interactive `axd chat` REPL.
- **Platform Compatibility & Hardening**:
  - **CUDA & Windows**: CUDA 12.x/13.x (`cublasLt`/`cublas`, `cudaMemAdvise` v2 ABI), Windows UTF-8 CLI (`utf8.manifest` + `CommandLineToArgvW`), WDDM single-deduction planner (`--vram-margin-mb`).
  - **Correctness & Tokenization**: `DFlash-2` selector `__syncthreads()` race fix, `O(N log N)` BPE + RFC 3629 `StreamDecoder`, and strict lossless default (`--relax 0.0`).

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
