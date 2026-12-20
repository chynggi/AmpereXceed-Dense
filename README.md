# AmpereXceed-Dense (`axd`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

**AmpereXceed-Dense (`axd`)** is a native C++20 / CUDA inference engine engineered for **NVIDIA Ampere (`sm_86` GeForce RTX 30-Series / A4000–A6000 & `sm_80` A100 / CMP 170HX)**, built to deliver extreme **3-Way Hybrid Offloading** (`Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`) and Full-VRAM performance on **Muse-Glimmer-1.5-30B** and general Dense LLMs/VLMs (`FITQ 1.0` `.fitq` + `FITQ-128` `.gguf`).

## Core Architecture

- **Dual Native FITQ Support**:
  - **FITQ 1.0 (`.fitq`)**: Hessian-calibrated mixed-precision trellis (`t2..t6`, `plain8`, `int8row`, `exact` Vision) with bit-exact horizontal FFN slicing along `lcm(rot_out, rot_in)` boundaries.
  - **FITQ-128 (`.gguf`)**: Calibration-free Hadamard-128 trellis (`FITQ_T2..T5`) with coalesced `FITQ-SP` super-tiles and `101.9+ TOPS` Ampere `sm_86` INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` (`IMMA`) kernels.
- **Extreme 3-Way Offload Engine**:
  - Simultaneous **Static VRAM || Async PCIe DMA || Multi-NUMA AVX2** intra-layer co-execution with zero-WDDM-flush mapped spin synchronization.
  - **Layer-First Super-Chunk Offload Prefill** to amortize PCIe weight streaming behind `sm_86` INT8 IMMA Tensor Cores.
  - **VRAM-Resident `DFlash-2` + Wide Multi-Branch SpecTree Verification**, Auto Domain Router (`to=user` / `to=self`), Adaptive Relax, Token Recycling, Byte-Trie JSON Schema Grammar, and 50-layer Auto-Tier Vision Encoder.

## Build (Windows & Linux)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXD_CUDA_ARCH="86-real;80-real"
cmake --build build-cuda --parallel 8
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

*Live RTX 3060 12GB (`sm_86`) & heavy-offload benchmarks coming in `v0.5.0`.*
