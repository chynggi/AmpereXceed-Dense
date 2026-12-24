# AmpereXceed-Dense (`axd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/version-v0.8.2-2563EB.svg" alt="版本 v0.8.2" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Ampere%20sm__86%20%7C%20sm__80-76B900.svg" alt="CUDA Ampere sm_86 | sm_80" /></a>
  <a href="#2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-standard-benchmarks"><img src="https://img.shields.io/badge/2%C3%97%20A6000%20NVLink-1852%20E2E%20%7C%202700%20dec%20(C%3D16)-9333EA.svg" alt="2× A6000 NVLink 1852 端到端 | 2700 纯解码 C=16" /></a>
  <a href="#2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-standard-benchmarks"><img src="https://img.shields.io/badge/2%C3%97%20RTX%203090%20TP%3D2-3866%20Prefill%20%7C%201607%20E2E%20(C%3D16)-7C3AED.svg" alt="2× RTX 3090 TP=2 3866 预填充 | 1607 端到端 C=16" /></a>
  <a href="#rtx-3090-24gb-sm_86-full-vram-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203090%2024GB-3457%20Prefill%20%7C%201305%20E2E%20(C%3D16)-059669.svg" alt="RTX 3090 24GB 3457 预填充 | 1305 端到端 C=16" /></a>
  <a href="#rtx-3060-12gb-sm_86-standard-benchmarks"><img src="https://img.shields.io/badge/RTX%203060%2012GB-1071%20Prefill%20%7C%2080.7%20tok%2Fs-0284C7.svg" alt="RTX 3060 12GB 1071 预填充 | 80.7 tok/s" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="许可证：MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 生态统一收敛（`AmpereXceed-Dense` · `axd` (+ unified `vx` alias)）** — 面向 NVIDIA Ampere（`sm_80` A100 与 `sm_86` RTX 3060/3080/3090） 由 `CUDAXceed v1.0.0` SSOT 同步生成。
> - 由 **CUDAXceed v1.0.0 SSOT** 精简独立导出（共 `175` 个文件，**零 MoE 冗余**，独立 `CMakeLists.txt` v1.0.0 + 统一 GitHub Actions CI + `audit_ptxas_spills.py` 零溢出检查）。
> - 完整保留 Ampere 核心优势（**原生 INT4 TC 预填充**、**82-SM Split-K**、`fitq1_tp2_backend.cu` 三级 Host-DMA + `DP=2 DFlash-2`、自动 `max_batch`、WDDM 内存保护与统一 `vx::KvInvalidatedError`）。
> - 合入全生态 Dense v1.0.0 升级（**TP=2/TP=4 Extreme Collectives**、**Split-K Flash-Decoding**、**Pipeline Parallelism `pp_engine.cu`**、`kv_page_pool`、`gguf_writer`、`lora_adapter`、**Hyper-W3** 策略与统一三语 WebUI）。
> - 已通过 Linux GCC 13.3 `-Werror` **4/4 CTest PASS**（0 警告）；正式打标发布 `v1.0.0` 前将完成低显存/高显存 Vast.ai 实机基准测试。
<!-- XCEED_V1_CONVERGENCE_END -->

**AmpereXceed-Dense (`axd`)** 是一款专为 **NVIDIA Ampere**（`sm_86` RTX 30 系列 / A4000–A6000 与 `sm_80` A100 / CMP 170HX）打造的原生 C++20/CUDA 推理引擎。

它在主机端与 GPU 端原生运行 **官方 `FITQ 1.0` (`.fitq`)**、**`FITQ-128` / `VTQ-128` (`.gguf`)** 以及 **全部 30 种 GGML GGUF 格式（28 种标准格式 + `MXFP4` + `GGML_NVFP4`）**：

- **原生 Ampere INT4 Tensor Core 预填充（`m16n8k64.s4.s4`，`v0.8.2`）**：在官方 `FITQ 1.0` 与 `FITQ-128` 双后端上均实现零寄存器溢出（zero-spill）的 `64×256` / `128×128` INT4 Tensor Core GEMM，结合 82-SM 波尾 Split-K、自动 `max_batch=4096` 与严格的仅预填充门控（默认 `AXD_IMMA4_MODE=2`），完整保留 `100%` 无损 `parity=16/16` 解码与 `DFlash-2`。
- **原生双 GPU 张量并行（`TP=2` + `DP=2 DFlash-2`）**：全显存分片与支持 CUDA Graph 捕获的三级集合通信，全面覆盖 **NVLink 3.0（`NV4`，`93 GB/s` P2P）**、**PCIe P2P（`PIX`/`PHB` 关闭 ACS）** 与 **非 P2P 消费级 PCIe 4.0 x16 Host-DMA**，并内置实时两阶段 P2P 安全校验与自动回滚机制。
- **全显存峰值屋顶线（Roofline）服务**：支持连续批处理（`C=1..32`）、零拷贝分页基数 KV（Paged Radix KV）以及 4-Bit FP4-KV。
- **原生多模态与智能体支持**：原生支持 Gemma 4 与 Muse-Glimmer 视觉理解、深度思考（Thinking）及工具调用（Tool Calling）。
- **极致三路混合卸载**：同时并发重叠 `Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`。

### 核心亮点

- **24 GB GeForce RTX 3090（`sm_86`，全显存，`v0.8.2`）** — NVFP4 级以上品质 [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`15.70 GiB` 显存，`Eff=4.84 bpw`）：
  - **原生 INT4 Tensor Core 纯预填充（`v0.8.2`，`350 W` 默认 TDP，默认 `AXD_IMMA4_MODE=2`，自动 `max_batch=4096`）**：在 **`4K / 16K / 32K`** 下达到 **`3,457.0 / 3,208.0 / 2,944.1 tok/s`**（`1.18 s / 5.11 s / 11.13 s`，相比同卡 INT8 `2,401.7` 提升 **`+43.9%`**，相比 `v0.8.1 390 W` `r8` 提升 **`+36.8%` / `+35.0%` / `+32.4%`**，`32K` 吞吐保持率 `85.2%`；在更高 `4.84 bpw` 质量下，于 `16K` 领先 `Artiik373/amperite Q4_U` `2,258 tok/s` 达 **`+42.1%` / `+950 tok/s`**）。
  - **单流与多请求连续批处理（`100%` 无损 `--no-relax`）**：
    - **`v0.8.2`（`350 W` 默认 TDP）**：纯 AR 达 **`45.00 tok/s`**，`DFlash-2` 达 **`509.11`（EN）/ `503.83 tok/s`（KO）**（`20/20 lossless=yes`），批处理达到 **`1,282.00 E2E / 1,738.22 纯解码`**（`C=16`，`TTFT 51.5 ms`，`parity=16/16`）。
    - **`390 W` 非公版峰值（`v0.7.1` / `r8`）**：纯 AR 达 **`45.62 tok/s`**（`85.9%` DRAM 屋顶线利用率），`DFlash-2` 达 **`527.56`（EN）/ `525.42 tok/s`（KO）**，批处理达 **`1,305.26 E2E / 1,929.65 dec`**（`structured_c16` `C=16`，`parity=16/16`）、**`771.63 / 1,031.21`**（`code_c16`）、纯 AR **`546.67 / 628.60`**（`C=16`）、16 客户端并发 SSE **`383.09 tok/s`**，以及仅占 `243.1 MiB` 的 4-Bit `FP4-KV`（`C=8` 下 **`716.98 tok/s`**）。
- **24 GB GeForce RTX 3090（`sm_86`，`350 W` 默认 TDP，全显存，`v0.8.2`）** — [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)（`30.70B` 稠密模型，`60L = 50 SWA + 10 Global K==V`，`13.75 GiB`，`Eff=3.84 bpw` + `DFlash` `756 MiB`）：
  - **原生 INT4 纯预填充（`4K / 16K / 32K`）**：INT8 KV 达 **`2,072.5 / 1,610.2 / 1,251.5 tok/s`**（相比 `v0.8.0` 提升 **`+43.0%` / `+33.4%` / `+25.3%`**）· FP4 KV 达 **`1,892.9 / 1,402.9 / 1,062.2 tok/s`**（提升 **`+38.9%` / `+28.5%` / `+22.5%`**）。
  - **单流推理（`C=1`，`20/20 lossless=yes`）**：纯 AR **`41.28–41.74 tok/s`**；100% 无损 `DFlash` 最高达 **`389.48 tok/s`（EN `T=0.0`，`384.94` `T=0.7`）** / **`364.81 tok/s`（KO `T=0.0`，`377.94` `T=0.7`）**（EN 代码 `277.72`、KO 代码 `244.62`、KO JSON Schema `235.18 tok/s`）。
  - **多请求连续批处理（`C=16`，`--paged-kv-tokens 8192`）与 `128K` FP4-KV**：批处理 `DFlash` 达 **`811.50 E2E / 864.57 纯解码`**（`structured_c16`，`T=0.0`，`mean_ttft 20.4 ms` 相比 `v0.8.0` 降低 **`-34.6%`**，**`parity=16/16`**）、**`796.97 / 848.55`**（`T=0.7`）、**`434.18 / 462.27`**（`code_c16` `C=8`，E2E 相比 `v0.8.0` 提升 **`+8.5%`**）；纯 AR `C=16` 达 **`412.49 / 424.85`**（**`+5.0%`**，`16/16`）；**`128K`** FP4-KV 全显存容纳（规划 `17.94 GiB` / 运行时 `~18.05 GiB`，相比朴素 FP16 节省 `106.85 GiB`）。
- **2× GeForce RTX 3090 48GB（`sm_86`，`--parallel tp`，PCIe 4.0 x16 `PHB`，无 NVLink，`v0.8.2`）** — [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`WoMode=replicated+AG1` 将每步集合通信从 `156 → 104` 次减半式缩减，每卡剩余 `13.2–14.2 GiB` 可用显存）：
  - **原生 INT4 纯预填充（`4K / 16K / 32K`，默认 FP16 通信线）**：**`3,866.2 / 3,678.6 / 3,489.8 tok/s`**（`1.06 s / 4.45 s / 9.39 s`，相比 `v0.8.1` 提升 **`+10.6%–12.2%`**，相比 `PP=2` 提升 **`+60.2%–64.3%`**，`32K` 保持率 `90.3%`）。
  - **100% 无损批处理 `DP=2 DFlash-2`（`C=16`）与纯 AR（`C=32`）**：**`1,607.38 E2E / 2,270.57 dec`**（`T=0.0`，默认 `3Tier-F16`，`100.5 tok/s/user`，`TTFT 46.1 ms`，`parity=16/16`）、**`1,579.44 / 2,215.91`**（`T=0.7`），以及纯 AR **`1,032.59 E2E / 1,265.37 dec`**（`C=32`，`--max-tokens 256`，`TTFT 46.4 ms`，`parity=16/16`）。*（可选开启 `AXD_TP2_WIRE_I8=1`：`C=16` 下达 **`1,807.21 E2E / 2,491.24 dec`**，`113.0 tok/s/user`，`TTFT 38.6 ms`，`parity=16/16`，相比 `v0.8.1` 提升 **`+4.3%`**。）*
  - **单流 `DFlash-2`（`T=0.0` / `T=0.7`）**：**`575.75 / 571.92 tok/s`（EN）** · **`568.96 / 565.54 tok/s`（KO）**（`v0.8.1` 峰值：EN `579.16 / 609.14`，KO `571.41 / 610.85`；`lossless=yes`）；在 **`128K`** FP4-KV 下每卡仅占 **`9.22 / 23.07 GiB`**（**每卡剩余 `+13.85 GiB`**）。
- **2× RTX A6000 96GB NVLink（`sm_86` GA102，`NV4` `93 GB/s` P2P，`v0.8.1`）** — [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`3Tier-P2P-F16`，自动 `WoMode=row-sharded+AG2`）：
  - **100% 无损批处理 `DP=2 DFlash-2`（`C=16`，默认 FP16 通信线）**：**`1,852.48 tok/s` E2E / `2,699.60 tok/s` 纯解码**（`T=0.0`，`115.8 tok/s/user`，`TTFT 42.9 ms`，`parity=16/16`，相比同机 Host-DMA 提升 **`+53.9%` E2E / `+47.9%` dec**）、**`1,813.08 / 2,621.55 tok/s`**（`T=0.7`）以及 **`1,091.73 / 1,434.14 tok/s`**（`code_c16`）。
  - **纯 AR（`C=32`）与纯预填充（`4K / 16K / 32K`）**：**`951.31 / 1,404.40 tok/s`**（`C=32`，`TTFT 44.1 ms`，`parity=16/16`，相比同机 Host-DMA 提升 **`+50.1%`**）；预填充达 **`4,000.8`（`cta=16` 下 `4,073.7`）/ `3,799.0` / `3,570.6 tok/s`**（相比 `1× A6000` 达 **`1.74×–1.78×`**，相比同机 Host-DMA 提升 **`+67.2%`**）。
  - **单流 `DFlash-2`（`T=0.0` / `T=0.7`）**：**`583.73 / 625.84 tok/s`（EN）** · **`581.09 / 623.74 tok/s`（KO）**（`lossless=yes`）。
- **12 GB GeForce RTX 3060（`sm_86`，PCIe 3.0 x16，Windows WDDM，`v0.8.2`）** — **27.85B–30.70B 稠密模型**：
  - **`Muse-Glimmer-1.5-30B`（`3.42 bpw`）**：`4K / 16K / 32K` 纯预填充达 **`1,071.1 / 970.7 / 877.8 tok/s`**（相比此前 `534.6 / 498.5 / 467.0` 提升 **`2.00× / 1.95× / 1.88×`**），纯 AR 达 **`14.33 tok/s`**（`code_c1`，自 `11.39–12.72` 提升），100% 无损 `DFlash-2` 最高达 **`80.68 tok/s`（EN）** / **`78.76 tok/s`（KO）**。
  - **`Gemma 4 31B`（`3.84 bpw`，61.4% FFN 经由 PCIe 3.0 卸载）**：4K 纯预填充达 **`661.7 tok/s`**（相比 INT8 `460.3` 提升 **`+43.8%`**，WDDM 虚拟提交安全）。

**快速跳转：** [模型中心](#pre-quantized-fitq-multi-model-hub-original--uncensored) · [快速开始](#quick-start) · [RTX 3090 (Muse-Glimmer)](#rtx-3090-24gb-sm_86-full-vram-standard-benchmarks) · [RTX 3090 (Gemma 4 31B)](#6-gemma-4-31b-it-fitq_t3p5_t4-full-vram-benchmarks-350-w-stock-tdp-v082) · [2× RTX 3090 (非 P2P TP=2 vs PP=2)](#2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-standard-benchmarks) · [2× A6000 NVLink (sm_86)](#2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-standard-benchmarks) · [RTX 3060 12GB](#rtx-3060-12gb-sm_86-standard-benchmarks) · [核心架构](#core-architecture--ampere-optimizations) · [探测与规划器](#hardware-probe--offload-planner) · [许可证](#license)

<p align="center">
  <img src="docs/bench_sm86_rtx3090.png" alt="AmpereXceed-Dense v0.8.2 RTX 3090 24GB 原生 INT4 Tensor Core 基准测试" width="760" />
</p>

---

<a id="pre-quantized-fitq-multi-model-hub-original--uncensored"></a>
## 预量化 FITQ 多模型中心（原版与无审查版）

HuggingFace 上托管了面向 **Muse-Glimmer-1.5-30B**、**Gemma 4 12B / 31B**、**Qwen3-32B** 与 **Llama-3.3-70B-Instruct** 的预转换 **官方 `FITQ 1.0` (`.fitq`)** 和 **`FITQ-128` (`.gguf`)** 模型包。

- **随附资产**：内置 `DFlash` / `Companion` 投机草稿模型与 `SHA256SUMS.txt`；每个模型家族均已在真实硬件上通过端到端无损验证（`lossless=yes`）。
- **`Llama-3.3-70B` 离群值吸收**：在 `tools/fitq128/convert_hf_gemma4_fitq.py` 中采用 **Constant-RMS Norm Absorption** 技术。
  - 在 FP32 舍入误差范围内保持量化前数学等价，成功吸收 `37.48×` 归一化前离群值。

| 模型家族 | 变体 | HuggingFace 仓库 | 量化档位与草稿模型 | 推荐 Ampere GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | 官方 `FITQ 1.0`（原版 · 4 档位） | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | `11.08 / 12.77 / 15.70 / 18.63 GiB` + `DFlash-2 VTQ_T4` `1.49 GB` | **1× / 2× RTX 3090 / 2× A6000 NVLink**（`1× 3090`：**`3,457` 预填充** · `2× 3090 TP=2`：**`3,866` / `1,607 E2E`** · `NVLink`：**`1,852 / 2,700`** @ `C=16`） |
| **Muse-Glimmer-1.5-30B** | 官方 `FITQ 1.0`（无审查版 · 4 档位） | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | `16G-32k` `11.08` · `3.5bpw` `12.77` · `4.5bpw` `15.70` · `5.5bpw` `18.63 GiB` + `DFlash-2 VTQ_T4` `1.49 GB` | **1× / 2× RTX 3090 24GB / 16GB / RTX 3060 12GB**（`fitq verify` 通过） |
| **Gemma 4 12B** | 官方原版 | [`karwin7664/AX-Gemma-4-12B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** 全显存 + DFlash（`lossless=yes`） |
| **Gemma 4 12B** | 无审查版（Heretic） | [`karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** 全显存 + DFlash（`lossless=yes`） |
| **Gemma 4 31B** | 官方原版 | [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** 全显存（**`2,073`** 4K 预填充，**`389.5`** EN / **`364.8 tok/s`** KO，**`811.5 E2E`** @ `C=16`，`128K` FP4-KV） |
| **Gemma 4 31B** | 无审查版（Heretic） | [`karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** 全显存 / **RTX 3060 12GB** 三路混合卸载 |
| **Qwen3-32B** | 官方原版 | [`karwin7664/AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** 全显存 / **RTX 3060 12GB** 混合卸载 |
| **Qwen3-32B** | 无审查版（Abliterated） | [`karwin7664/AX-Qwen3-32B-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** 全显存 / **RTX 3060 12GB** 混合卸载 |
| **Llama-3.3-70B** | 官方原版 | [`karwin7664/AX-Llama-3.3-70B-Instruct-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** 全显存 / **RTX 3090 24GB** 三路混合卸载 |
| **Llama-3.3-70B** | 无审查版（Abliterated） | [`karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** 全显存 / **RTX 3090 24GB** 三路混合卸载 |

#### 端到端验证与模型包说明

- **Muse-Glimmer 原版（`4.5bpw`）**：
  - **1× RTX 3090 24GB**：4K / 16K / 32K 预填充 **`3,457 / 3,208 / 2,944 tok/s`**（`v0.8.2`，`350 W`），EN **`527.6 tok/s`** / KO **`525.4 tok/s`**（`390 W`；`350 W` 下 `509.1 / 503.8`，`lossless=yes`），AR **`45.62 tok/s`**（`350 W` 下 `45.00`），`C=16` 下 **`1,305 E2E / 1,930 dec`**（`350 W` 下 `1,282 / 1,738`）。
  - **2× RTX 3090 48GB（`TP=2`，PCIe 4.0 x16 非 NVLink，`v0.8.2`）**：4K / 16K / 32K 预填充 **`3,866 / 3,679 / 3,490 tok/s`**，`C=16` 下 **`1,607 E2E / 2,271 dec`**（`DP=2 DFlash-2`，可选 I8 通信线：**`1,807 / 2,491`**），`C=32` 纯 AR **`1,032.6 / 1,265.4`**（`--max-tokens 256`，`lossless=yes`）。
  - **2× RTX A6000 96GB NVLink（`TP=2`，`sm_86` `NV4` `93 GB/s`，`v0.8.1`）**：`C=16` 下 **`1,852 E2E / 2,700 dec`**（`DP=2 DFlash-2`，`T=0.0`，`parity=16/16`），4K / 32K 预填充 **`4,001 / 3,571 tok/s`**（`cta=16` 下 `4,074`），`C=32` 纯 AR **`951.3 / 1,404.4`**（`lossless=yes`）。
  - 各档位显存占用：`16G-32k` `11.08 GiB` · `3.5bpw` `12.77 GiB` · `4.5bpw` `15.70 GiB` · `5.5bpw` `18.63 GiB`。
- **Muse-Glimmer 无审查版**：基于 `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` 构建（`apache-2.0`，`1,645/1,645` 个张量全部通过 `fitq verify`）。
  - 各档位磁盘占用：`16G-32k` `11.08 GiB`（`13.83 GB`）· `3.5bpw` `12.77 GiB`（`15.63 GB`）· `4.5bpw` `15.70 GiB`（`18.78 GB`）· `5.5bpw` `18.63 GiB`（`21.93 GB`）。
- **Gemma 4 12B（原版与无审查版）**：已在 RTX 3060 12GB / RTX 3090 24GB 上通过全显存 + `DFlash` 端到端无损验证（`lossless=yes`）。
- **Gemma 4 31B（`FITQ_T3P5_T4`，`350W` RTX 3090 24GB，`v0.8.2`）**：
  - 原版：4K / 16K / 32K 预填充 **`2,073 / 1,610 / 1,252 tok/s`**（`INT8 KV`），EN **`389.5 tok/s`** / KO **`364.8 tok/s`**（`T=0.0`，KO `T=0.7` 为 `377.9`，`lossless=yes`），AR **`41.74 tok/s`**，`C=16` 下 **`811.5 E2E / 864.6 dec`**，最高支持 **`128K`** FP4-KV。
  - 无审查版（Heretic）：同样适用 `13.75 GiB` 全显存 / RTX 3090 24GB `128K` FP4-KV 配置或 RTX 3060 12GB 三路混合卸载配置（已通过 `lossless=yes` 验证）。
- **Qwen3-32B（V100 端到端验证）**：
  - 原版：`FITQ_T3P5_T4` EN 代码 **`139.85 tok/s`**，`FITQ_T3` **`110.51 tok/s`**。
  - 无审查版：`FITQ_T3` EN 代码 **`112.14 tok/s`**（`E[τ]=7.50`）。
- **Llama-3.3-70B（V100 32GB 端到端验证）**：
  - 原版：`FITQ_T3` EN 代码 **`37.16 tok/s`**（`E[τ]=5.50`），KO 散文 **`21.46 tok/s`**。
  - 无审查版：`FITQ_T3` EN 代码 **`28.33 tok/s`**（`E[τ]=4.40`），KO 散文 **`24.42 tok/s`**。

---

<a id="quick-start"></a>
## 快速开始

### 1. 编译与验证（Windows 与 Linux）

需要 **CUDA Toolkit 12.x / 13.x**、**CMake 3.24+**、**Ninja** 以及 **C++20 编译器**（MSVC 2022 或 GCC 13+ / Clang 16+）。

#### Linux（`x86_64`）

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (27/27) & live GPU/CPU kernel parity check (0 failures)
./build-cuda/axd-host-tests
./build-cuda/axd kcheck --device 0
```

#### Windows（`x64`，VS 2022 Native Tools PowerShell）

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# Host unit tests (27/27) & live GPU/CPU kernel parity check (0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

### 2. 准备权重（`.fitq` 或 `.gguf`）

- **方式 A — 官方 `FITQ 1.0`（`.fitq`，推荐）**：直接从上方 HuggingFace 模型中心下载预量化包——所有 `Muse-Glimmer-1.5-30B-FITQ-*` 仓库（原版与无审查版）均同时包含 `model.fitq` 和 `muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf`（`1.49 GB`）：

```bash
hf download karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw --local-dir ./models/muse_glimmer_fitq
```

  *（如需自行从 HuggingFace safetensors 量化，可使用 [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) 或 [`wjsghk7664/fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) `--single-node`。）*
- **方式 B — `FITQ-128`（`.gguf`）**：直接使用内置 GPU 转换脚本从 HuggingFace safetensors 转换：

```bash
python3 tools/fitq128/convert_hf_muse_glimmer_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf

python3 tools/fitq128/convert_hf_dflash_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf
```

### 3. 运行无损推理、基准测试与 OpenAI 服务

> 在 Windows PowerShell 中，请将 `./build-cuda/axd` 替换为 `.\build-cuda\axd.exe`，并将续行符 `\` 替换为 `` ` ``。

```bash
# 1. Single prompt with Official FITQ 1.0 (.fitq) + bundled DFlash-2 (100% lossless T=0.0)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_fitq/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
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
  --drafter ./models/muse_glimmer_fitq/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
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

# 7. Dual-GPU Native Tensor Parallelism (TP=2 + DP=2 DFlash-2, PCIe or NVLink via --tp-link auto)
./build-cuda/axd bench-serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices 0,1 --parallel tp --tp-link auto \
  --prompt-file /path/to/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --ctx 4096 --max-tokens 256 \
  --temp 0.0 --no-relax --reps 3 --verify-parity
  # Optional opt-in INT8 compressed PCIe collective wire (approx +10-18% throughput): AXD_TP2_WIRE_I8=1
```

- 传入 `--model ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf` 即可使用相同的单卡参数运行 `FITQ-128` `.gguf` 后端（多卡运行 GGUF 请使用 `--parallel pp` 或 `--parallel auto`；`--parallel tp` 专用于原生 `FITQ 1.0` `.fitq` 模型）。
- 标准 `sparkDash` EN / KO JSON 测试提示词集位于 [`AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed/tree/main/benchmarks/prompts/qwen4_35b)。

---

<a id="rtx-3090-24gb-sm_86-full-vram-standard-benchmarks"></a>
## RTX 3090 24GB（`sm_86`）全显存标准基准测试

实测环境为满 TDP **RTX 3090 24GB**（`sm_86`，82 SMs，Linux TCC，`GDDR 836–839 GB/s`），采用 **`sparkDash` EN** 与 **`sparkDash-KO`** 标准套件。

- **测试规约**：**3 次取优（Best-of-3）**（`--reps 3`），`--no-relax`（100% 无损），解码使用 `--ctx 8192`，`4K / 16K / 32K` 纯预填充使用 `axd vx-prefill --ctx 32832`。
- **目标模型**：[`karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`27.85B` 稠密，`52L`，`H=6656`，`FFN=19968`，`Eff=4.84 bpw`，活跃显存 `15.70 GiB` — **100% 全显存常驻**）。
  - **量化配方**：`Attn=t5/t6`，`FFN=t4/t5`，`Head=plain8`。
- **投机草稿模型**：`muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf`（`5L`，`B=16`，`1.49 GB` 显存常驻 `VTQ_T4`）。
- **TDP 说明**：`r4.1`–`r6` 及 **`v0.8.2`** 测于原厂 **`350 W`** RTX 3090（`GDDR 836.2–842.2 GB/s`，零降频）；`r8` / `v0.7.1` 解码峰值测于原厂 **`390 W`** 非公版 RTX 3090（`GDDR 838.9 GB/s`）。

### 1. 纯预填充（`axd vx-prefill`，`4K / 16K / 32K`，Best-of-3）

- **`v0.8.2` 原生 Ampere INT4 Tensor Core（`m16n8k64.s4.s4`，默认 `AXD_IMMA4_MODE=2`，自动 `max_batch=4096`）**：`axd kcheck` 实测持续达到 `FITQ 1.0 t4 GU` **`245.0 TOP/s`（`1.45×`）**、`t3p5 GU` **`242.8 TOP/s`（`1.40×`）** 与 `t4 DN` **`188.2 TOP/s`（`1.33×`）**，且零寄存器溢出。
- 在 **原厂 `350 W` RTX 3090** 上，`v0.8.2` 达到 **`3,457.0 / 3,208.0 / 2,944.1 tok/s`**（相比同卡 INT8 `2,401.7 tok/s` 提升 **`+43.9%`**，相比 `390 W r8` 提升 **`+36.8% / +35.0% / +32.4%`**，`32K` 仍保持 **`85.2%`** 吞吐），并在更高 **`4.84 bpw` NVFP4+ 品质**下于 `16K` 超越 `Artiik373/amperite Q4_U`（`2,258 tok/s`）达 **`+42.1%`（`+950 tok/s`）**。

| 提示词长度 | `r6` INT8（`350W`） | `r8` INT8（`390W`） | **`v0.8.2` INT4 TC（`350W`，默认）** | `v0.8.2` 耗时 | 相比 `r8`（`390W`）/ `r6`（`350W`） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`**（`4,096 tok`） | `2,274.4 tok/s` | `2,527.2 tok/s` | **`3,457.0 tok/s`** | `1.18 s`（`1,184.8 ms`） | **`+36.8%`** / **`+52.0%`** |
| **`16K`**（`16,384 tok`） | `2,046.5 tok/s` | `2,375.8 tok/s` | **`3,208.0 tok/s`** *（对比 Amperite `2,258`：**`+42.1%`**）* | `5.11 s`（`5,107.2 ms`） | **`+35.0%`** / **`+56.8%`** |
| **`32K`**（`32,768 tok`） | `1,799.7 tok/s` | `2,223.2 tok/s` | **`2,944.1 tok/s`**（`85.2%` 保持率） | `11.13 s`（`11,130.0 ms`） | **`+32.4%`** / **`+63.6%`** |

### 2. 纯 AR 解码（`M=1`，`--drafter none`，`T=0.0`，100% 无损）

端到端有效 DRAM 屋顶线利用率达 **`85.9%`**（实测 `21.92 ms/tok` vs `18.82 ms` 零开销 DRAM 理论下限；`LM Head 100%`，`VRAM FFN 93.1%`）。

| 提示词（`sparkDash` EN） | `r4.1`（`350W`） | `r6`（`350W`） | **最终 `r8`（`390W`）** | 单 Token 延迟 | 相比 `r6` / `r4.1` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `structured_c1`（`1→200`） | `41.79 tok/s` | `43.57 tok/s` | **`45.62 tok/s`** | `21.92 ms/tok` | **`+4.7%`** / **`+9.2%`** |
| `code_c1`（`binary_search`） | `40.94 tok/s` | `43.04 tok/s` | **`45.55 tok/s`** | `21.95 ms/tok` | **`+5.8%`** / **`+11.3%`** |
| `prose_c1`（`hash-map`） | `41.05 tok/s` | `42.84 tok/s` | **`45.54 tok/s`** | `21.96 ms/tok` | **`+6.3%`** / **`+10.9%`** |

### 3. 无损 `DFlash-2`（`M=16`，`sparkDash` EN 与 `sparkDash-KO`，`T=0.0` 与 `T=0.7`，`20/20 lossless=yes`）

20 组测试的平均单轮耗时从 `33.43 ms`（`r6`）优化至 **`30.95 ms`（`r8`，`+8.0%`）**（`Target M=16`：`28.33 → 26.03 ms`，`DFlash-2`：`5.45 → 5.25 ms`）。

| 套件与提示词 | 类别 | `T=0.0`（`r8`，Best-of-3） | `E[τ]`（`T=0.0`） | `T=0.7`（`r8`，Best-of-3） | `E[τ]`（`T=0.7`） | 无损 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | 结构化 | **`527.56 tok/s`** | `15.94` | **`521.55 tok/s`** | `15.94` | 100% |
| `sparkDash` EN — `code_c1` | 代码 | **`417.03 tok/s`** | `12.14` | **`473.71 tok/s`** | `14.50` | 100% |
| `sparkDash` EN — `prose_c1` | 散文 | **`139.75 tok/s`** | `4.25` | **`157.43 tok/s`** | `4.81` | 100% |
| `sparkDash` EN — `json_c1` | 自由 JSON | **`232.59 tok/s`** | `7.08` | **`288.21 tok/s`** | `9.81` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema | **`233.51 tok/s`** | `7.29` | **`272.24 tok/s`** | `8.50` | 100% |
| `sparkDash-KO` — `structured_c1` | 结构化（KO） | **`525.42 tok/s`** | `15.94` | **`520.30 tok/s`** | `15.94` | 100% |
| `sparkDash-KO` — `code_c1` | 代码（KO） | **`397.73 tok/s`** | `11.59` | **`393.00 tok/s`** | `11.59` | 100% |
| `sparkDash-KO` — `prose_c1` | 散文（KO） | **`107.13 tok/s`** | `3.23` | **`95.99 tok/s`** | `2.93` | 100% |
| `sparkDash-KO` — `json_c1` | 自由 JSON（KO） | **`238.43 tok/s`** | `7.97` | **`333.98 tok/s`** | `10.20` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema（KO） | **`233.95 tok/s`** | `8.23` | **`326.76 tok/s`** | `10.20` | 100% |

> **`v0.8.2` 原厂 `350 W` RTX 3090 回归验证（解码零回退，仅预填充 INT4 门控）：** `Pure AR` **`45.00 / 44.83 / 44.70 tok/s`**（`lossless=yes`）；`DFlash-2` **`20/20 lossless=yes`** — `T=0.0` EN **`509.11`**（`code 465.51`，`prose 132.27`，`json 217.19`，`json_guided 284.37`）· KO **`503.83`**（`code 345.14`，`prose 89.84`，`json 250.48`，`json_guided 292.84`），`T=0.7` EN **`504.92`**（`code 397.72`，`json_guided 330.57`）· KO **`498.30`**（`code 390.26`，`json 352.00`，`json_guided 293.32`）；`bench-serve C=16`（`350 W`）纯 AR **`534.16 / 596.03`**（`16/16`），批处理 `DFlash-2` **`1,282.00 E2E / 1,738.22 dec`**（`T=0.0`，`TTFT 51.5 ms`，**`parity=16/16`**）· **`1,258.12 / 1,690.48`**（`T=0.7`），`code_c16` **`708.50 / 867.53`**。

### 4. 多请求连续批处理（`v0.7.1`，`C=1..16`，Paged Radix KV 与 4-Bit FP4-KV）

<p align="center">
  <img src="docs/bench_sm86_rtx3090_batch.png" alt="AmpereXceed-Dense v0.7.1 RTX 3090 连续批处理与 FP4-KV 基准测试" width="760" />
</p>

- **硬件与显存占用**：满 TDP **`390 W` RTX 3090 24GB**（`sm_86`，Linux TCC，`GDDR 837.5 GB/s`，`15.37–17.77 GiB` 100% 全显存常驻）。
- **测试命令与套件**：在 **`sparkDash` `structured_c16.json` 与 `code_c16.json`** 上运行 `axd bench-serve --max-slots 16 --paged-kv-tokens 16384 --ctx 4096 --max-tokens 256 --no-relax --reps 3`。
- **统计指标**：**端到端聚合吞吐（`E2E`，包含批处理预填充）**与**纯解码吞吐（`pure_dec`，稳态解码窗口）**。

#### 4a. `sparkDash` `structured_c16` 与 `code_c16` — 纯 AR 对比 100% 无损批处理 `DFlash-2`（`INT8 Paged+Radix KV`，`445.8 MiB`）

| 工作负载（`sparkDash`） | 并发数 | 纯 AR（`T=0.0`，E2E / 纯解码） | 批处理 `DFlash-2`（`T=0.0`，E2E / 纯解码） | `E[τ]`（`T=0.0`） | 批处理 `DFlash-2`（`T=0.7`，E2E / 纯解码） | `E[τ]`（`T=0.7`） | 无损 / 一致性 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `43.57 / 44.09 tok/s` | **`437.47 / 520.06 tok/s`** | `15.94` | **`435.99 / 516.82 tok/s`** | `15.94` | 100%（`1/1`） |
| **`structured_c16`** | **`C=4`** | `160.81 / 167.06 tok/s` | **`910.05 / 1,184.99 tok/s`**（`227.5/u`） | `15.94` | **`899.06 / 1,163.86 tok/s`** | `15.94` | 100%（`4/4`） |
| **`structured_c16`** | **`C=8`** | `305.44 / 329.28 tok/s` | **`1,167.77 / 1,654.68 tok/s`**（`146.0/u`） | `15.94` | **`1,149.75 / 1,614.53 tok/s`** | `15.94` | 100%（`8/8`） |
| **`structured_c16`** | **`C=16`** | **`546.67 / 628.60 tok/s`**（**`14.3×`** dec） | **`1,305.26 / 1,929.65 tok/s`**（`81.6/u`） | `15.94` | **`1,277.68 / 1,869.41 tok/s`**（`79.9/u`） | `15.94` | 100%（`16/16`） |
| **`code_c16`** | **`C=1`** | `43.67 / 44.23 tok/s` | **`360.53 / 417.14 tok/s`** | `12.75` | **`306.41 / 459.14 tok/s`** | `14.50` | 100% |
| **`code_c16`** | **`C=4`** | `159.91 / 167.45 tok/s` | **`607.16 / 743.85 tok/s`**（`151.8/u`） | `10.62` | **`526.48 / 650.25 tok/s`** | `10.65` | 100% |
| **`code_c16`** | **`C=8`** | `301.92 / 330.06 tok/s` | **`725.68 / 923.96 tok/s`**（`90.7/u`） | `9.86` | **`685.11 / 878.83 tok/s`** | `9.96` | 100% |
| **`code_c16`** | **`C=16`** | **`487.81 / 573.98 tok/s`**（**`13.0×`** dec） | **`771.63 / 1,031.21 tok/s`**（`48.2/u`） | `9.83` | **`758.69 / 995.16 tok/s`**（`47.4/u`） | `9.56` | 100% |

**Ampere 高并发扩展重构（`v0.7.1`，`C=16` 下 E2E 提升 `+75.6%` / 纯解码提升 `2.6×`）**：

- **`2×4` Warp 分块 `128×128×64` FITQ IMMA + SM 波次 Split-K**：
  - 使用 XOR 交错双缓冲 SMEM `sm.a[2][128][64]` 与 `cp.async` `sm.b[2][128][64]` 替代原有 `8×1` `K=32` 布局。
  - 在单次 `__syncthreads()` 同步内重叠执行 32 条 `mma.sync.m16n8k32`（B 矩阵 SMEM 流量减少 `4×`，同步屏障减半 `2×`，寄存器溢出 `0 B`）。
  - 引入架构通用的 `sms` 波次 Split-K（针对窄 `M` 的 `FFN Down` 在 `K >= 12288` 启用），将 `M=256` 目标模型解码耗时压缩至 **`102.6 ms`**（`attn 24.7 ms`，`vram_ffn 72.5 ms`，`head 3.3 ms`）。
- **批处理预填充 + `max_batch=1024` + 反交错合批（Anti-Stagger Coalescing）**：
  - `k_flash_batch_prefill_m16n8k16_d128_sm86` 将多槽位预填充打包进 1–3 次融合 Tensor Core 轮次中。
  - 使全部 `C=16` 个槽位以 `100%` 同步锁步进入解码阶段（`avg_C=16.00`），将 `C=16` 预填充延迟降低 `~2×`。
- **原生 Ampere `VTQ_T4` `64×64` IMMA + 融合 Plain8 LM-Argmax + 重叠异步 Tap 注入**：
  - 消除标量 `dp4a` 草稿模型瓶颈以及贪心采样步骤中 `202K` 词表 `d_logits` 全局显存流量（`M=64..256` 下 `head = 2.8–3.3 ms`）。
  - 消除目标模型 Tap 输出与 DFlash 提议之间的主机端同步停顿（`C=4` 草稿生成自 `13.5 → 9.8 ms/rnd`）。

#### 4b. 4-Bit `NVFP4-E2M1 + FWHT-32` KV 缓存（`--kv-mode fp4`）+ 零拷贝基数前缀共享

- **测试配置**：在 `code_c16.json` 上使用 `--kv-mode fp4 --paged-kv-tokens 16384 --shared-prefix-repeats 4`。
- **显存节省**：16 槽位总 KV 显存降至 **`243.1 MiB`**（相比 INT8 `445.8 MiB` 减少 **`-45.5%`**，相比朴素 FP16 `3.25 GiB` 减少 **`-92.7%`**）。
- **前缀复用**：`C=16` 下复用 **`4,352`** 个前缀 Token（Paged Radix 命中率 `50.9–58.0%`，相比 `v0.7.0` 在 `C=8` 提升 **`+55.3%`**、在 `C=16` 提升 **`+42.8%`**）。

| 并发数 | `FP4-KV` 纯 AR（`T=0.0`，E2E / 纯解码） | `FP4-KV` 批处理 `DFlash-2`（`T=0.0`，E2E / 纯解码） | `E[τ]`（`DFlash-2`） | 均摊预填充 / 请求 | 复用前缀 Token 数 | Paged Radix 命中率 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1`** | `40.64 / 40.67 tok/s` | **`312.61 / 321.71 tok/s`** | `12.14` | **`26.1 ms`** | `272 tok` | `42.1–58.0%` |
| **`C=8`** | `244.32 / 245.13 tok/s` | **`716.98 / 730.24 tok/s`**（`89.6/u`） | `11.61` | **`6.9 ms`** | `2,176 tok` | `48.8–51.1%` |
| **`C=16`** | `410.94 / 413.36 tok/s` | **`655.04 / 662.86 tok/s`**（`40.9/u`） | `10.23` | **`5.3 ms`** | **`4,352 tok`** | `50.9–52.2%` |

**线上 `axd serve` v0.7.1 商用端到端验证（RTX 3090 24GB 上 `10/10 PASS`）**：

- **持久 HTTP/1.1 Keep-Alive 核心**：验证 `/health`、`/v1/models`、`/tokenize` 与 `/detokenize` 往返编解码、`/slots`（`16` 槽位）以及 `/metrics`（Prometheus）。
- **OpenAI API 覆盖**：验证 `/v1/embeddings`（`batch=2`，`dim=6656`，L2 范数 `1.00000`）与 `/v1/chat/completions`（`n=2`，`logprobs=true`，`top_logprobs=5`）。
  - 同时验证 `/v1/completions` 的多提示词数组与 Token-ID 数组输入。
- **工具调用与 Schema 共存**：验证强制语法约束工具调用与 `response_format` 共存（`{"city":"Seoul","unit":"celsius"}`）。
- **实时负载与断连取消**：**16 客户端并发 Keep-Alive SSE 达到 `383.09 tok/s` 端到端 HTTP SSE 吞吐（相比 `v0.7.0` 提升 `+36.9%`）**。
  - 验证客户端断开即时取消机制（`axd_requests_cancelled_total=1`，`active_slots=0`）。

### 5. 24 GB 全显存布局与最大 KV 缓存容量（`Muse-Glimmer 30B 4.5bpw`）

- **混合 KV 布局**：**39/52 层滑动窗口注意力（`W=2048`）**采用环形缓冲区（固定仅占 `~52 MiB` INT8 / `~29 MiB` FP4）。
  - **13 层全局注意力**：INT8（`6.60 KiB/tok`）或 4-bit `NVFP4+FWHT-32`（`3.66 KiB/tok`）。
- **相比朴素 FP16 的压缩比**：体积缩小高达 **7.7×（INT8）** 或 **13.9×（FP4）**（`1M` 上下文下由 `52.00 GiB → 6.75 GiB` INT8 / **`3.74 GiB` FP4**）。
- **恒定草稿模型显存占用**：`DFlash-2` 全部 5 层均为 SWA（`W=2048`），任意上下文长度下均只占用 **恒定 `1.57 GiB`（`1,605.7 MiB`）**。
- **固定显存基线**：纯 AR 为 **`14.83 GiB`**（权重 `14.45 GiB` + 工作区 `0.38 GiB`，`384 MiB` 含 `IMMA4` + `SplitK` 临时缓冲区）/ 开启 `DFlash-2` 为 **`16.40 GiB`**。
- **可用 KV 显存余量**：Linux（可用 `23.05 GiB`）下为 **`8.24 GiB`**（纯 AR）/ **`6.67 GiB`**（开启 `DFlash-2`）· Windows WDDM（可用 `~22.1 GiB`）下为 **`7.29 GiB` / `5.72 GiB`**。

| 上下文（`ctx`） | **FP4 KV（`--kv-mode fp4`）** | INT8 KV（`axd` 默认） | FP16 SWA KV | 朴素 FP16 KV | 总显存（`DFlash-2` + INT8 / FP4） | 24 GB 全显存适配 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`8K`**（`8,192`） | **`0.06 GiB`** | `0.10 GiB` | `0.20 GiB` | `0.41 GiB` | `16.48 / 16.44 GiB` | 剩余 `+6.6 GiB` |
| **`32K`**（`32,768`） | **`0.14 GiB`** | `0.26 GiB` | `0.50 GiB` | `1.62 GiB` | `16.64 / 16.52 GiB` | 剩余 `+6.5 GiB` |
| **`128K`**（`131,072`） | **`0.49 GiB`** | `0.89 GiB` | `1.72 GiB` | `6.50 GiB` | `17.27 / 16.87 GiB` | 剩余 `+6.2 GiB` |
| **`256K`**（`262,144`） | **`0.96 GiB`** | `1.73 GiB` | `3.35 GiB` | `13.00 GiB` | `18.10 / 17.34 GiB` | 剩余 `+5.7 GiB` |
| **`512K`**（`524,288`） | **`1.89 GiB`** | `3.40 GiB` | `6.60 GiB` | ~~`26.00 GiB`~~ | `19.78 / 18.27 GiB` | **Win 与 Linux 均可** |
| **`1M`**（`1,048,576`） | **`3.74 GiB`** | `6.75 GiB` | `13.10 GiB` | ~~`52.00 GiB`~~ | **`20.12 GiB`（FP4 + DFlash-2!）** | **Win 与 Linux 均支持 1M DFlash-2（FP4）· 1M AR（INT8）** |

- **FP16 KV（`--kv-f16`）**：24 GB 显存在 Linux 上最高可容纳 **`518K`（开启 `DFlash-2`）** / **`641K`（纯 AR）**（Windows 上为 `443K` / `567K`）。
- **4-bit `FP4 KV`**：24 GB 显存在开启 `DFlash-2` 的情况下可轻松容纳 **`1M+` 上下文（Linux `~1.8M` / Windows `~1.5M`）**。

<a id="6-gemma-4-31b-it-fitq_t3p5_t4-full-vram-benchmarks-350-w-stock-tdp-v082"></a>
### 6. Gemma 4 31B IT（`FITQ_T3P5_T4` 全显存基准测试，`350 W` 默认 TDP，`v0.8.2`）

实测环境为原厂 **`350 W` RTX 3090 24GB**（`sm_86`，82 SMs，Linux TCC，`GDDR 836.2–842.2 GB/s`，`23.10 GiB` 可用显存，零温控/功耗降频）。

- **测试规约**：标准 **`sparkDash` EN** 与 **`sparkDash-KO`** 套件（**Best-of-3**，`--reps 3`，`--no-relax` 100% 无损，`--kv-mode int8` 与 `--kv-mode fp4`，解码 `--ctx 8192`，纯预填充 `axd vx-prefill --ctx 32832`）。
- **目标模型**：[`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) — `gemma4_31b_it_fitq_t3p5_t4.gguf`（`30.70B` 稠密，`60L = 50 局部 SWA (D=256) + 10 全局 K==V (D=512)`，共享词表头 Tied Head）。
  - **量化与显存占用**：`Attn=FITQ_T4`，`LocalFFN=FITQ_T3P5`，`GlobalFFN=FITQ_T4`，`Eff=3.84 bpw`，权重 `13.74 GiB` / 磁盘 `13.75 GiB`（**100% 全显存常驻**）。
- **投机草稿模型**：`gemma4_31b_it_dflash_fitq_t4.gguf`（`5L`，`B=16`，磁盘 `756 MiB`，单槽显存预留 `963.7 MiB` / 16 槽 `1,895.4 MiB`，保持精确 INT8 以保留最高 `E[τ]`）。

#### 6a. 纯预填充（`axd vx-prefill`，`INT8` 与 `FP4` KV，`max_batch=4096`）与全显存上下文预算

由 **`v0.8.2` 原生 Ampere `sm_86` INT4 Tensor Core `FITQ-SP8`**（`64×128` + 零溢出 16-LDSM `64×256` + 82-SM `2 CTAs/SM` Split-K：`axd kcheck` 实测 `FITQ_T4 GU` **`158.3 TOP/s` `1.51×`**、`T3P5 GU` **`153.2 TOP/s` `1.47×`**、`T4 DN` **`128.2 TOP/s` `1.51×`**、`T3P5 DF` **`71.5 TOP/s` `1.29×`**）结合 `D=256/512` Tensor Core `FlashPrefill` 驱动：

| 提示词长度（`axd vx-prefill`） | `v0.8.0` INT8 KV | **`v0.8.2` INT8 KV（Best-of-3）** | 相比 `v0.8.0` 提升 | `v0.8.0` FP4 KV | **`v0.8.2` FP4 KV（Best-of-3）** | 相比 `v0.8.0` 提升 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`4K`**（`4,096 tok`） | `1,449.3 tok/s` | **`2,072.5 tok/s`**（`1.98 s`） | **`+43.0%`** | `1,362.9 tok/s` | **`1,892.9 tok/s`**（`2.16 s`） | **`+38.9%`** |
| **`16K`**（`16,384 tok`） | `1,207.0 tok/s` | **`1,610.2 tok/s`**（`10.17 s`） | **`+33.4%`** | `1,092.0 tok/s` | **`1,402.9 tok/s`**（`11.68 s`） | **`+28.5%`** |
| **`32K`**（`32,768 tok`） | `998.5 tok/s` | **`1,251.5 tok/s`**（`26.18 s`） | **`+25.3%`** | `867.2 tok/s` | **`1,062.2 tok/s`**（`30.85 s`） | **`+22.5%`** |

*（`--ctx 32832` KV 说明：`axd plan` 的 512 行 SWA 基线预算为 `1,959.1 MiB` INT8 / `1,068.6 MiB` FP4；运行时自动提升至 `max_batch=4096` 会将 50 层 SWA 环形缓冲区扩展至 4,096 行余量 = `3,320.5 MiB` INT8 / `1,856.1 MiB` FP4，当显存紧张时会自动回缩至 512 行。）*

| 上下文（`ctx`）与 KV 模式（`axd plan`，开启 `DFlash`） | KV 缓存显存 | 相比朴素 FP16 KV 节省 | 总显存（Linux `23.10 GiB`） | 24 GB 全显存适配 |
| :--- | ---: | ---: | ---: | :---: |
| **`8K`**（`8,192`，INT8 KV — 运行时） | `966.5 MiB` | `5.93 GiB`（对比 `6.88 GiB`） | `15.84 GiB`（剩余 `+7.26 GiB`） | **Win 与 Linux 均可** |
| **`8K`**（`8,192`，**FP4 KV** — 运行时） | **`527.2 MiB`** | **`6.36 GiB`**（对比 `6.88 GiB`） | **`15.41 GiB`**（剩余 `+7.69 GiB`） | **Win 与 Linux 均可** |
| **`32K`**（`32,768`，INT8 KV） | `1,956.5 MiB` | `25.59 GiB`（对比 `27.50 GiB`） | `16.70 GiB`（运行时 `~16.81 GiB`） | **Win 与 Linux 均可** |
| **`64K`**（`65,536`，INT8 KV） | `3,276.5 MiB` | `51.80 GiB`（对比 `55.00 GiB`） | `17.98 GiB`（运行时 `~18.09 GiB`） | **Win 与 Linux 均可** |
| **`64K`**（`65,536`，**FP4 KV**） | **`1,787.2 MiB`** | **`53.25 GiB`**（对比 `55.00 GiB`） | **`16.53 GiB`**（运行时 `~16.64 GiB`） | **Win 与 Linux 均可** |
| **`128K`**（`131,072`，**FP4 KV**） | **`3,227.2 MiB`** | **`106.85 GiB`**（对比 `110.00 GiB`） | **`17.94 GiB`**（运行时 `~18.05 GiB`） | **24 GB 下仍余 `+5.0 GiB`！** |

#### 6b. 单流纯 AR（`M=1`）与 100% 无损 `DFlash`（`M=16`，`sparkDash` EN 与 `sparkDash-KO`，`T=0.0` 与 `T=0.7`）

- **校验结果**：全部 **20/20 次 `DFlash` 测试（`10× T=0.0` + `10× T=0.7`）** 及所有纯 AR 测试均以 **`100% lossless=yes`** 通过，刷新原厂 `350 W` 单流纪录（`structured_c1`：EN **`389.48 tok/s`** / KO `T=0.7` **`377.94 tok/s`**；`code_c1`：EN **`277.72 tok/s`**；`json_guided_c1`：EN **`226.63 tok/s`** / KO **`235.18 tok/s`**）。

| 套件与提示词 | 类别 | 纯 AR（`M=1`，`T=0.0`） | `DFlash` `M=16`（`T=0.0`，Best-of-3） | `E[τ]`（`T=0.0`） | 对比 AR | `DFlash` `M=16`（`T=0.7`，Best-of-3） | `E[τ]`（`T=0.7`） | 无损 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | 结构化 | `41.74 tok/s` | **`389.48 tok/s`** | `13.42` | **`9.33×`** | **`384.94 tok/s`** | `13.42` | 100% |
| `sparkDash` EN — `code_c1` | 代码 | `41.28 tok/s` | **`277.72 tok/s`** | `9.44` | **`6.73×`** | **`238.02 tok/s`** | `8.23` | 100% |
| `sparkDash` EN — `prose_c1` | 散文 | `41.32 tok/s` | **`120.21 tok/s`** | `3.70` | **`2.91×`** | **`96.76 tok/s`** | `3.40` | 100% |
| `sparkDash` EN — `json_c1` | 自由 JSON | `40.93 tok/s` *（v0.8.0）* | **`184.59 tok/s`** | `6.22` | **`4.51×`** | **`172.39 tok/s`** | `6.07` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema（`valid`） | `40.93 tok/s` *（v0.8.0）* | **`226.63 tok/s`** | `7.73` | **`5.54×`** | **`214.22 tok/s`** | `7.50` | 100% |
| `sparkDash-KO` — `structured_c1` | 结构化（KO） | `41.07 tok/s` *（v0.8.0）* | **`364.81 tok/s`** | `12.75` | **`8.88×`** | **`377.94 tok/s`** | `13.42` | 100% |
| `sparkDash-KO` — `code_c1` | 代码（KO） | `40.93 tok/s` *（v0.8.0）* | **`244.62 tok/s`** | `8.23` | **`5.98×`** | **`228.85 tok/s`** | `7.97` | 100% |
| `sparkDash-KO` — `prose_c1` | 散文（KO） | — | **`84.34 tok/s`** | `2.60` | **`~2.04×`** | **`60.06 tok/s`** | `2.14` | 100% |
| `sparkDash-KO` — `json_c1` | 自由 JSON（KO） | — | **`209.92 tok/s`** | `7.08` | **`~5.08×`** | **`196.07 tok/s`** | `6.89` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema（KO，`valid`） | — | **`235.18 tok/s`** | `8.23` | **`~5.69×`** | **`210.09 tok/s`** | `7.29` | 100% |

#### 6c. 多请求连续批处理（`axd bench-serve`，`C=1..16`，`INT8` 与 `FP4` Paged Radix KV）

- **测试命令**：`axd bench-serve --max-slots 16 --paged-kv-tokens 8192 --ctx 4096 --max-tokens 256 --no-relax --reps 3 --verify-parity`（**100.0% 静态显存 FFN**，零溢出）。
- **`v0.8.2` 收益**：仅预填充 INT4 Tensor Core 将 `C=16` 平均 TTFT 降低 **`-34.6%`**（`31.2 → 20.4 ms`），将纯 AR `C=16` 提升 **`+5.0%`**（`392.70 → 412.49 tok/s`），将批处理 `DFlash` `structured_c16` `C=16` 推升至 **`811.50 E2E / 864.57 dec`**（`parity=16/16`），并将 `code_c16` `C=8` E2E 提升 **`+8.5%`**（`400.09 → 434.18 tok/s`）。

| 工作负载（`sparkDash`，`INT8 PagedRadix`） | 并发数 | 纯 AR（`T=0.0`，E2E / 纯解码） | 批处理 `DFlash`（`T=0.0`，E2E / 纯解码） | `E[τ]`（`T=0.0`） | 批处理 `DFlash`（`T=0.7`，E2E / 纯解码） | 平均 TTFT（AR / DFlash） | 无损 / `C=1` 一致性 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `37.78 / 37.96 tok/s` | **`321.24 / 345.64 tok/s`** | `12.75` | **`338.70 / 365.64 tok/s`** | `58.2 / 59.0 ms` | 100%（`1/1` / `1/1`） |
| **`structured_c16`** | **`C=4`** | `140.04 / 141.89 tok/s` | **`602.30 / 646.92 tok/s`**（`150.6/u`） | `12.75` | **`600.77 / 646.09 tok/s`** | `30.8 / 30.8 ms` | 100%（`4/4` / `4/4`） |
| **`structured_c16`** | **`C=8`** | `261.61 / 267.45 tok/s` | **`749.08 / 806.12 tok/s`**（`93.6/u`） | `12.67` | **`742.00 / 798.25 tok/s`** | `25.1 / 25.4 ms` | 100%（`8/8` / `8/8`） |
| **`structured_c16`** | **`C=16`** | **`412.49 / 424.85 tok/s`**（**`11.2×`** dec） | **`811.50 / 864.57 tok/s`**（`50.7/u`） | `12.95` | **`796.97 / 848.55 tok/s`**（`49.8/u`） | **`20.4 / 20.4 ms`** | 100%（**`16/16` / `16/16`**） |
| **`code_c16`** | **`C=1`** | `36.66 / 37.06` *（v0.8.0）* | **`250.95 / 267.75 tok/s`** | `9.81` | `202.16 / 218.61` *（v0.8.0）* | `67.6 ms` | 100%（`1/1`） |
| **`code_c16`** | **`C=4`** | `132.77 / 136.67` *（v0.8.0）* | **`366.31 / 391.50 tok/s`**（`91.6/u`） | `8.50` | `306.31 / 329.76` *（v0.8.0）* | `47.4 ms` | 100%（`4/4`） |
| **`code_c16`** | **`C=8`** | `238.65 / 249.85` *（v0.8.0）* | **`434.18 / 462.27 tok/s`**（`54.3/u`） | `8.00` | `376.88 / 406.92` *（v0.8.0）* | **`37.7 ms`** | 100%（`3/8`） |
| **`code_c16`** *（v0.8.0）* | **`C=16`** | `364.96 / 390.98 tok/s`（`10.5×`） | `367.74 / 394.72 tok/s`（`23.0/u`） | `6.73` | `360.86 / 386.83 tok/s`（`22.6/u`） | `48.7 / 49.1 ms` | 100%（`11/16` / `13/16`） |
| **`structured_c16`（`FP4-KV`，v0.8.0）** | **`C=8` / `C=16`** | — | **`538.43 / 576.14`** · **`554.27 / 594.04 tok/s`** | `12.52` / `12.40` | *（单流 FP4：`300.16` struct / `209.82` code）* | `32.8 / 32.4 ms` | 100%（`lossless=yes`） |

- **无损与 `structured_c16` 一致性**：全部运行均通过 `lossless=yes` 验证，且 `structured_c16` 实现 `100%` 精确 `C=1` 一致性（`16/16`）。
- **`code_c16` 说明（`C>=4`）**：少量 Token 分支差异（`C=16` 下 AR `11/16`、批处理 DFlash `13/16`）源自 `M=1` GEMV 与批处理 `M>=4` Tensor Core GEMM 在贪心近并列 Logits 处的 FP32 累加顺序差异。

---

<a id="2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-standard-benchmarks"></a>
## 2× RTX 3090 48GB（`TP=2`，PCIe 4.0 x16 非 NVLink）标准基准测试

实测环境为经校验的消费级双卡 **`2× RTX 3090 48GB`** 节点（`sm_86`，原厂 **`350 W / 350 W`** TDP，Linux TCC，`GDDR 842–843 GB/s`，`PCIe 4.0 x16` `26.3–26.7 GB/s`，**`PHB` 非 P2P 互联 — 无 NVLink**，每卡 `23.07–23.10 GiB` / 总可用显存 `46.15–46.20 GiB`，基准测试前后均零降频），运行 **[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** + `DFlash-2`（`VTQ_T4`），参数 `--devices 0,1 --parallel tp --tp-link auto`（**Best-of-3**，`--reps 3`，`--no-relax` 100% 无损，**`v0.8.1` 与 `v0.8.2`**）。

- **默认 100% 无损集合通信（`Link=PCIe-Host-DMA`，`Wire=3Tier-Host-F16`，`WoMode=replicated+AG1`）**：自动实时验证 P2P 安全性（在非 P2P 机器上干净拒绝强制 `--tp-link p2p`，并在任何探针失败时回滚对等访问），安全回退至支持 CUDA Graph 捕获的三级 `PCIe-Host-DMA`，并在非 NVLink 链路上复制 `Wo`（每卡 `~0.44 GiB`），彻底消除全部 52 次二次 `AllGather(n_embd/2)` 同步（**每步集合通信由 `156 → 104` 次**，将 `attn_comm` 耗时削减 **`-53%`**）。多槽位服务时自动启用 **双 GPU 数据并行 `DFlash-2`（`DP=2`）**，草稿模型零跨卡流量。

### 1. 纯预填充（`axd vx-prefill`，`4K / 16K / 32K`）与非 P2P `TP=2` vs `PP=2` 对决

经验证的 `350 W` `2× RTX 3090`（`PHB` 非 P2P，INT8 KV，Best-of-3）：**`v0.8.2`** 新增原生 INT4 Tensor Core 预填充（`AXD_IMMA4_MODE=2`）+ 自动 `max_batch=4096`，将非 NVLink `2× RTX 3090` 推升至 **`3,866.2 / 3,678.6 / 3,489.8 tok/s`**（相比 `v0.8.1` 提升 **`+10.6%–12.2%`**，相比 `PP=2` 提升 **`+60.2%–64.3%`**，`32K` 保持率 `90.3%`）：

| 提示词长度（`axd vx-prefill`） | `PP=2`（`--parallel pp`，`v0.8.1`） | `v0.8.1` `TP=2`（`replicated+AG1`，INT8 TC） | **`v0.8.2` `TP=2`（INT4 TC + `max_batch=4096`）** | `v0.8.2` 对比 `v0.8.1` | **`v0.8.2 TP=2` 对比 `PP=2`** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`**（`4,096 tok`） | `2,413.8 tok/s`（`1.70 s`） | `3,495.9 tok/s`（`1.17 s`） | **`3,866.2 tok/s`**（`1.06 s`） | **`+10.6%`** | **`+60.2%`** |
| **`16K`**（`16,384 tok`） | `2,269.0 tok/s`（`7.22 s`） | `3,287.5 tok/s`（`4.98 s`） | **`3,678.6 tok/s`**（`4.45 s`） | **`+11.9%`** | **`+62.1%`** |
| **`32K`**（`32,768 tok`） | `2,123.5 tok/s`（`15.43 s`） | `3,111.2 tok/s`（`10.53 s`） | **`3,489.8 tok/s`**（`9.39 s`） | **`+12.2%`** | **`+64.3%`** |

### 2. 纯 AR（`M=1`，`TP=2` vs `PP=2`）与单流无损 `DFlash-2`（`M=16`，EN 与 KO，`20/20 lossless=yes`）

在非 P2P `2× RTX 3090` 上，**`TP=2 Host-DMA (replicated+AG1)` 在全部 `M=1` AR 提示词上全面超越 `PP=2` 达 `+37.5% 至 +42.9%`**（`60.88–62.82` vs `43.88–44.29 tok/s`，Token 精确一致），并将单流 `DFlash-2` 提升至 **`579.16 / 609.14 tok/s`（EN）** 与 **`571.41 / 610.85 tok/s`（KO）**：

| 套件与提示词 | 类别 | 同机 **`PP=2`**（`T=0.0`） | **`2× 3090` `TP=2`（`T=0.0`，Best-of-3）** | `E[τ]`（`T=0.0`） | `TP` 对比 `PP` | **`2× 3090` `TP=2`（`T=0.7`，Best-of-3）** | `E[τ]`（`T=0.7`） | 无损 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1`（AR） | 纯 AR（`M=1`） | `43.95 tok/s` | **`62.82 tok/s`** | `1.00` | **`+42.9%`** | — | — | 100% |
| `sparkDash` EN — `code_c1` / `prose_c1`（AR） | 纯 AR（`M=1`） | `44.16 / 43.88` | **`61.64 / 62.35 tok/s`** | `1.00` | **`+39.6% / +42.1%`** | — | — | 100% |
| `sparkDash-KO` — `structured_c1` / `code_c1`（AR） | 纯 AR（`M=1`） | `43.93 / 44.29` | **`62.00 / 60.88 tok/s`** | `1.00` | **`+41.1% / +37.5%`** | — | — | 100% |
| `sparkDash` EN — `structured_c1` | 结构化（`DFlash-2`） | *（PP 不支持）* | **`579.16 tok/s`** | `15.94` | *仅 TP 支持* | **`609.14 tok/s`** | `15.94` | 100% |
| `sparkDash` EN — `code_c1` | 代码（`DFlash-2`） | *（PP 不支持）* | **`461.41 tok/s`** | `12.14` | *仅 TP 支持* | **`553.58 tok/s`** | `14.50` | 100% |
| `sparkDash` EN — `prose_c1` | 散文（`DFlash-2`） | *（PP 不支持）* | **`161.18 tok/s`** | `3.92` | *仅 TP 支持* | **`148.12 tok/s`** | `3.92` | 100% |
| `sparkDash` EN — `json_c1` | 自由 JSON（`DFlash-2`） | *（PP 不支持）* | **`296.80 tok/s`** | `7.97` | *仅 TP 支持* | **`364.14 tok/s`** | `9.11` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema（`valid`） | *（PP 不支持）* | **`306.64 tok/s`** | `7.97` | *仅 TP 支持* | **`301.15 tok/s`** | `7.97` | 100% |
| `sparkDash-KO` — `structured_c1` | 结构化（KO） | *（PP 不支持）* | **`571.41 tok/s`** | `15.94` | *仅 TP 支持* | **`610.85 tok/s`** | `15.94` | 100% |
| `sparkDash-KO` — `code_c1` | 代码（KO） | *（PP 不支持）* | **`418.57 tok/s`** | `11.09` | *仅 TP 支持* | **`487.25 tok/s`** | `12.14` | 100% |
| `sparkDash-KO` — `prose_c1` | 散文（KO） | *（PP 不支持）* | **`129.30 tok/s`** | `3.19` | *仅 TP 支持* | **`92.95 tok/s`** | `2.43` | 100% |
| `sparkDash-KO` — `json_c1` | 自由 JSON（KO） | *（PP 不支持）* | **`276.11 tok/s`** | `7.29` | *仅 TP 支持* | **`432.71 tok/s`** | `11.09` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema（KO，`valid`） | *（PP 不支持）* | **`294.45 tok/s`** | `7.73` | *仅 TP 支持* | **`361.51 tok/s`** | `9.44` | 100% |

### 3. 多请求连续批处理（`TP=2` vs `PP=2` 纯 AR `C=1..32` 与 `DP=2 DFlash-2` `C=1..16`）

实测于经验证的 `350 W` `2× RTX 3090`，使用 `axd bench-serve --devices 0,1 --ctx 4096 --reps 3 --verify-parity`（纯 AR：`--max-slots 32 --concurrency 1,4,8,16,32 --max-tokens 128`；`DP=2 DFlash-2`：`--max-slots 16 --concurrency 1,4,8,16 --max-tokens 256`，每卡剩余 `13.3–13.6 GiB`）：

| 工作负载（`sparkDash`） | 并发数 | 同机 **`PP=2`** AR（`T=0.0`，E2E / Dec） | **`2× 3090` `TP=2` 纯 AR（`T=0.0`，E2E / Dec）** | `TP` 对比 `PP` AR | **`2× 3090` `DP=2 DFlash-2`（`T=0.0`，E2E / Dec）** | `E[τ]`（`T=0.0`） | **`2× 3090` `DP=2 DFlash-2`（`T=0.7`，E2E / Dec）** | 无损 / 一致性 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `41.81 / 42.83 tok/s` | **`61.43 / 63.35 tok/s`** | **`+46.9% / +47.9%`** | **`510.82 / 604.45 tok/s`** | `15.94` | **`511.13 / 603.09 tok/s`** | 100%（`1/1`） |
| **`structured_c16`** | **`C=4`** | `145.08 / 151.03 tok/s` | **`207.42 / 225.19 tok/s`** | **`+43.0% / +49.1%`** | **`1,083.75 / 1,393.65 tok/s`**（`270.9/u`） | `15.94` | **`1,073.04 / 1,377.40 tok/s`** | 100%（`4/4`） |
| **`structured_c16`** | **`C=8`** | `251.84 / 266.82 tok/s` | **`356.82 / 414.31 tok/s`** | **`+41.7% / +55.3%`** | **`1,411.13 / 1,979.52 tok/s`**（`176.4/u`） | `15.94` | **`1,391.75 / 1,942.79 tok/s`** | 100%（`8/8`） |
| **`structured_c16`** | **`C=16`** | `396.68 / 431.43 tok/s` | **`580.40 / 750.30 tok/s`** | **`+46.3% / +73.9%`** | **`1,590.70 / 2,342.11 tok/s`**（`99.4/u`） | `15.94` | **`1,562.21 / 2,280.61 tok/s`**（`97.6/u`） | 100%（**`16/16`**） |
| **`structured_c16`** | **`C=32`** | `534.99 / 601.80 tok/s`（`TTFT 97.2 ms`） | **`845.62 / 1,262.64 tok/s`**（`TTFT 50.8 ms`） | **`+58.1% / 2.10×`** | — | `1.00` | — | 100%（**`16/16`**） |
| **`code_c16`** | **`C=1` / `C=4`** | — | — | — | **`420.26 / 486.11`** · **`737.32 / 894.02 tok/s`** | `12.75` / `10.74` | — | 100%（`1/1`，`3/4`） |
| **`code_c16`** | **`C=8` / `C=16`** | — | — | — | **`887.97 / 1,125.55`** · **`946.34 / 1,252.81 tok/s`** | `9.90` / `9.73` | — | 100%（`8/8`，`11/16`） |
| *可选 `AXD_TP2_WIRE_I8=1`* | **`C=16`**（`structured_c16`） | — | — | — | *`1,807.21 / 2,491.24 tok/s`*（`v0.8.2`，`113.0/u`，`TTFT 38.6 ms`；`v0.8.1`：`1,733.27 / 2,512.24`） | `15.94` | *（每 128 元素分块缩放 INT8 PCIe 集合通信）* | `16/16`（`opt-in`） |

> **`v0.8.2` `2× RTX 3090` `bench-serve` 更新（所有测试均采用 `--max-tokens 256`，`TTFT -9% ~ -15%`）：**
> - **纯 AR（`structured_c16`，`max_tokens=256`）**：`C=1` `63.91 / 64.74` · `C=4` `220.83 / 229.51` · `C=8` `389.90 / 419.65` · `C=16` `667.57 / 756.00` · **`C=32` `1,032.59 E2E / 1,265.37 dec tok/s`**（`TTFT 46.4 ms`，**`parity=16/16`**）。
> - **批处理 `DP=2 DFlash-2`（`structured_c16`，默认 FP16 通信线）**：`C=1` `523.11 / 603.79` · `C=4` `1,103.06 / 1,381.37` · `C=8` `1,405.77 / 1,920.36` · **`C=16` `1,607.38 E2E / 2,270.57 dec tok/s`**（`100.5/u`，`TTFT 46.1 ms`，**`parity=16/16`**）· `T=0.7` `C=16` **`1,579.44 / 2,215.91`**；单流 `DFlash-2` `20/20 lossless=yes`（`T=0.0` EN `575.75` / KO `568.96`，`T=0.7` `571.92 / 565.54`）。

- **实证非 P2P `--parallel auto` 策略**：由于 `TP=2 Host-DMA (replicated+AG1)` 在 **100% 工作负载**上全面优于 `PP=2`（预填充 `+45%`、`M=1` AR `+41%`、`C=32` 下 E2E `+58%` / 纯解码 `2.10×`、TTFT `-47.7%`，并独占支持 `DFlash-2`），即使没有 P2P/NVLink，`--parallel auto` 也会在对称全显存双卡 FITQ 1.0 组合上自动选用 **`TP=2`**，仅在不对称 GPU（空闲显存比 `<70%`）、全显存溢出、GGUF 格式或 `>2` 张 GPU 时回退至 **`PP`**。
- **默认无损通信线策略**：`TP=2` 默认采用 **`3Tier-F16`**，在所有测试中均达成 `lossless=yes`，并在 `structured_c16` 上取得 **100% 精确 `C=1` 一致性（`16/16`）**（`code_c16` 在 `C>=4` 的细微一致性差异源自 `M=1` GEMV 与批处理 `M>=4` Tensor Core GEMM 在贪心近并列时的 FP32 累加顺序）。`AXD_TP2_WIRE_I8=1`（`blk128` INT8 通信线）严格保持为按需开启选项。

### 4. 单卡显存占用与分片 KV 容量（`axd plan --devices 0,1 --parallel tp`）

将权重、KV 注意力头（`sharded-2x`）与 LM Head 分片至两张 24 GB GPU 后，单卡活跃显存从 `16.41 GiB`（`1× 3090` @ `32K`）降至 **`9.05–9.42 GiB/GPU`**，即便在 **`128K` 上下文**下每张卡仍保有 **`+13.65 至 +14.02 GiB` 空闲显存（总空闲显存 `>27.3 GiB`）**：

| 上下文（`ctx`） | KV 模式（`sharded-2x`） | 单卡 KV 显存 | 相比朴素 FP16 KV 节省 | 单卡总显存（`23.07 GiB`） | 单卡剩余显存余量 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`32K`**（`32,768`，`1× 3090` 参考） | INT8 KV | `265.8 MiB` | `1.37 GiB`（对比 `1.62 GiB`） | `16.41 / 23.07 GiB` | `+6.66 GiB` |
| **`32K`**（`32,768`，`2× 3090` `TP=2`） | INT8 / **FP4** | `132.9` / **`72.5 MiB`** | `1.50` / **`1.55 GiB`** | `9.11` / **`9.05 GiB`** | **`+13.96` / `+14.02 GiB`** |
| **`64K`**（`65,536`，`2× 3090` `TP=2`） | INT8 / **FP4** | `240.2` / **`131.0 MiB`** | `3.02` / **`3.12 GiB`** | `9.21` / **`9.11 GiB`** | **`+13.86` / `+13.96 GiB`** |
| **`128K`**（`131,072`，`2× 3090` `TP=2`） | INT8 / **FP4** | `454.7` / **`248.0 MiB`** | `6.06` / **`6.26 GiB`** | `9.42` / **`9.22 GiB`** | **`+13.65` / `+13.85 GiB`** |

---

<a id="2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-standard-benchmarks"></a>
## 2× RTX A6000 96GB（`TP=2`，NVLink 3.0 `NV4` `93 GB/s`）标准基准测试

实测环境为经校验的 **`2× NVIDIA RTX A6000 96GB NVLink`** 节点（`sm_86` GA102 — 与 `2× RTX 3090 NVLink` 架构及双桥 `NV4` NVLink 3.0 互联完全一致，原厂 **`300 W / 300 W`** TDP，`GDDR6 682 GB/s`，`PCIe 3.0 x16` `11.8–13.2 GB/s`，`NV4` `P2P_BIDIR_BW = 101.9 GB/s`，实时第二阶段探针 **`92.2–93.2 GB/s`**，零温控/功耗降频），运行 **[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** + `DFlash-2`（`VTQ_T4`）（**Best-of-3**，`--reps 3`，`--no-relax` 100% 无损，**`v0.8.1`**）。

- **支持 CUDA Graph 捕获的三级 NVLink-P2P（`Link=NVLink-P2P(93 GB/s)`，`Wire=3Tier-P2P-F16`）**：自动按数据规模切换 `1-CTA Direct-Push`（`<= 16,384` 元素）、`Bounded-CTA <=32 Direct-Push`（`<= 524,288` 元素，零死锁）与 `Graph-Capturable UVA D2D P2P DMA`（`> 524,288` 元素，`cudaMemcpyAsync(D2D)` + 单线程显存标志位）。在 NVLink 上，`WoMode` 自动切换为 **`row-sharded+AG2`**（在 `M=1` AR 上比 `replicated+AG1` 快 `+2.2%`，在 `C=1..32` 服务中全面胜出，同时每卡额外节省 `0.51 GiB` 显存）。

### 1. 同机扩展对比：`1× A6000` vs `2× PCIe 3.0 Host-DMA` vs `2× NVLink-P2P`（预填充与纯 AR `C=1..32`）

| 工作负载（`Muse-Glimmer-30B 4.5bpw`，INT8 KV） | 同机 `1× A6000` | 同机 `2× Host-DMA`（`--tp-link host`） | **`2× NVLink-P2P`（`--tp-link auto`）** | `NVLink` 对比 `Host-DMA` | `NVLink` 对比 `1×` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **纯预填充 `4K`**（`vx-prefill`） | `2,302.2 tok/s` | `2,393.5 tok/s` | **`4,000.8 tok/s`** *（`cta=16`：**`4,073.7`**）* | **`+67.2%`**（`1.67×`） | **`1.74×–1.77×`** |
| **纯预填充 `16K`**（`vx-prefill`） | `2,163.1 tok/s` | `2,323.0 tok/s` | **`3,799.0 tok/s`** *（`cta=16`：**`3,859.9`**）* | **`+63.5%`**（`1.64×`） | **`1.76×–1.78×`** |
| **纯预填充 `32K`**（`vx-prefill`） | `2,012.9 tok/s` | `2,244.2 tok/s` | **`3,570.6 tok/s`** | **`+59.1%`**（`1.59×`） | **`1.77×`** |
| **纯 AR `M=1`**（`structured` / `code` / `prose`） | `37.87 / 37.80 / 37.78` | `53.43 / 52.64 / 53.16` | **`55.34 / 54.51 / 55.12 tok/s`** | **`+3.6%`** | **`1.46×`** |
| **`bench-serve` 纯 AR `C=1`**（E2E / Dec） | `34.89 / 35.65` | `52.60 / 54.45` | **`55.54 / 56.78 tok/s`**（`1/1`） | **`+5.6%`** | **`1.59×`** |
| **`bench-serve` 纯 AR `C=4`**（E2E / Dec） | `129.50 / 138.91` | `180.22 / 200.09` | **`198.19 / 212.02 tok/s`**（`4/4`） | **`+10.0%`** | **`1.53×`** |
| **`bench-serve` 纯 AR `C=8`**（E2E / Dec） | `238.81 / 272.80` | `296.12 / 354.65` | **`359.61 / 409.42 tok/s`**（`8/8`） | **`+21.4%`** | **`1.51×`** |
| **`bench-serve` 纯 AR `C=16`**（E2E / Dec） | `412.11 / 525.31` | `453.20 / 607.92` | **`616.45 / 778.07 tok/s`**（`16/16`） | **`+36.0%`** | **`1.50×`** |
| **`bench-serve` 纯 AR `C=32`**（E2E / Dec） | `628.87 / 934.60` | `633.93 / 989.69`（`TTFT 73.6 ms`） | **`951.31 / 1,404.40 tok/s`**（`TTFT 44.1 ms`，`16/16`） | **`+50.1% / +41.9%`** | **`1.51×`** |

### 2. NVLink 单流与批处理 `DP=2 DFlash-2`（`T=0.0` 与 `T=0.7`，100% 无损，默认 FP16 通信线）

| 套件 / 工作负载（`sparkDash` EN 与 KO） | 并发数 / 模式 | 同机 `Host-DMA`（`T=0.0`，E2E / Dec） | **`2× A6000 NVLink-P2P`（`T=0.0`，Best-of-3）** | `E[τ]`（`T=0.0`） | **`2× A6000 NVLink-P2P`（`T=0.7`，Best-of-3）** | `E[τ]`（`T=0.7`） | `NVLink` 对比 `Host-DMA` / 一致性 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c1`（EN / KO）** | `C=1` 单流 | — | **`583.73`** / **`581.09 tok/s`** | `15.94` | **`625.84`** / **`623.74 tok/s`** | `15.94` | `lossless=yes` |
| **`code_c1`（EN / KO）** | `C=1` 单流 | — | **`466.65`** / **`442.94 tok/s`** | `12.14` / `11.59` | **`567.02`** / **`489.52 tok/s`** | `14.50` / `12.14` | `lossless=yes` |
| **`prose_c1`（EN / KO）** | `C=1` 单流 | — | **`158.85`** / **`121.68 tok/s`** | `4.32` / `3.31` | **`149.23`** / **`92.04 tok/s`** | `3.81` / `2.34` | `lossless=yes` |
| **`json_c1`（EN / KO）** | `C=1` 自由 JSON | — | **`282.19`** / **`287.36 tok/s`** | `7.50` / `7.73` | **`382.55`** / **`426.72 tok/s`** | `9.44` / `10.62` | `lossless=yes` |
| **`json_guided_c1`（EN / KO）** | `C=1` JSON Schema | — | **`285.11`** / **`320.71 tok/s`** | `7.29` / `8.23` | **`310.14`** / **`342.13 tok/s`** | `7.97` / `8.79` | `lossless=yes` |
| **`structured_c16`**（`DP=2 DFlash-2`） | **`C=1`**（E2E / Dec） | `426.00 / 510.47 tok/s` | **`542.54 / 630.62 tok/s`** | `15.94` | **`534.07 / 620.34 tok/s`** | `15.94` | **`+27.4%`**（`1/1`） |
| **`structured_c16`**（`DP=2 DFlash-2`） | **`C=4`**（E2E / Dec） | `868.19 / 1,156.40 tok/s` | **`1,259.14 / 1,610.64 tok/s`**（`314.8/u`） | `15.94` | **`1,225.31 / 1,562.88 tok/s`** | `15.94` | **`+45.0%`**（`4/4`） |
| **`structured_c16`**（`DP=2 DFlash-2`） | **`C=8`**（E2E / Dec） | `1,030.18 / 1,461.41 tok/s` | **`1,655.87 / 2,318.14 tok/s`**（`207.0/u`） | `15.94` | **`1,619.17 / 2,250.22 tok/s`** | `15.94` | **`+60.7%`**（`8/8`） |
| **`structured_c16`**（`DP=2 DFlash-2`） | **`C=16`**（E2E / Dec） | `1,203.65 / 1,825.45 tok/s`（`TTFT 72.2 ms`） | **`1,852.48 / 2,699.60 tok/s`**（`115.8/u`，`TTFT 42.9 ms`） | `15.94` | **`1,813.08 / 2,621.55 tok/s`**（`113.3/u`） | `15.94` | **`+53.9%`**（**`16/16`**） |
| **`code_c16`**（`DP=2 DFlash-2`） | **`C=1` / `C=4`** | — | **`442.25 / 504.26`** · **`872.15 / 1,063.29 tok/s`** | `12.75` / `10.97` | — | — | 100%（`1/1`，`4/4`） |
| **`code_c16`**（`DP=2 DFlash-2`） | **`C=8` / `C=16`** | — | **`1,051.68 / 1,337.01`** · **`1,091.73 / 1,434.14 tok/s`**（`TTFT 50.4 ms`） | `10.30` / `9.75` | — | — | 100%（`7/8`，`11/16`） |

---

<a id="rtx-3060-12gb-sm_86-standard-benchmarks"></a>
## RTX 3060 12GB（`sm_86`）标准基准测试

<p align="center">
  <img src="docs/bench_sm86_rtx3060.png" alt="AmpereXceed-Dense RTX 3060 12GB 基准测试" width="760" />
</p>

实测于本地硬件，使用标准 **`sparkDash` EN** 与 **`sparkDash-KO`** 套件（**Best-of-3**，`--reps 3`，`--no-relax` 100% 无损）。

- **上下文配置**：解码 `--ctx 8192`；`4K / 16K / 32K` 纯预填充 `--ctx 32832`。
- **测试平台**：RTX 3060 12GB（`sm_86`，28 SMs，GDDR6 ~325 GB/s，PCIe 3.0 x16 ~13.16 GB/s，Windows WDDM）+ Threadripper 2970WX（24C/48T，4 NUMA 节点，DDR4）。
- **目标模型**：`Muse-Glimmer-1.5-30B`（`27.85B` 稠密，`52L`，`H=6656`，`FFN=19968`）+ 显存常驻 `DFlash-2`（`5L`，`B=16`，`1.23 GiB`）。
  - **官方 `FITQ 1.0`（`.fitq`）**：`11.09 GiB`（实效 `3.42 bpw`；`Attn=t3p5/t4/t5`，`FFN=t2p5/t3/t3p5`，`Head=plain8`，`Embed=int8row`）。
  - **`FITQ-128`（`.gguf`）**：`12.10 GiB`（实效 `3.73 bpw`；`Attn=FITQ_T4`，`FFN=FITQ_T3P5`）。

### 1. 纯 AR 解码（`M=1`，`--drafter none`，`T=0.0`，100% 无损）

| 配置方案 | 格式与比特率 | FFN 三路分布（`VRAM / DMA / CPU`） | 吞吐量（Best-of-3） | 相比基线加速比 |
| :--- | :--- | :--- | ---: | ---: |
| 基线 `v0.5.0` | `.gguf`（`3.73 bpw`） | 混合卸载（`v0.5.0`） | `5.89 tok/s` | `1.00×` |
| 优化版 `FITQ-128` | `.gguf`（`3.73 bpw`） | `73.9%` / `11.4%` / `14.8%` | `9.16 tok/s` | `1.56×` |
| **官方 `FITQ 1.0`** | **`.fitq`（`3.42 bpw`）** | `88.8%` / `6.4%` / `4.8%` | **`11.39 tok/s`** | **`1.93×`**（对比 `.gguf` `+24.3%`） |
| **官方 `FITQ 1.0`（峰值，`v0.6`）** | **`.fitq`（`3.42 bpw`）** | `91.2%` / `5.1%` / `3.7%` | **`12.72 tok/s`** | **`2.16×`** |
| **官方 `FITQ 1.0`（`v0.8.2`，`code_c1`）** | **`.fitq`（`3.42 bpw`）** | `88.7%` / `8.1%` / `3.2%` | **`14.33 tok/s`** | **`2.43×`**（`lossless=yes`） |

### 2. DFlash-2 投机解码 — `sparkDash` EN（`T=0.0`，`--no-relax`，100% 无损）

- 当 `DFlash-2` 常驻显存（`1.23 GiB`）时，`.fitq`（`3.42 bpw`）仍可将 **`64.8%`** 的 FFN 保留在静态显存中（`28.6%` DMA / `6.6%` CPU，`0.43 GiB` CPU）。
- 相比 `.gguf`（`53.6–56.2%` 显存，`1.33–1.64 GiB` CPU），`.fitq` 在每项负载上均提升 **`+10.1%` 至 `+19.1%`**。

| 提示词（`sparkDash` EN） | 类别 | 基线 `v0.5.0` | 优化版 `.gguf`（`3.73 bpw`） | 官方 `.fitq`（`3.42 bpw`） | 无损 | 对比基线 / `.gguf` |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| `structured_c1`（`1→200`） | 结构化 | `31.32 tok/s` | `67.75`（`E[τ]=15.88`） | **`80.68 tok/s`**（`15.94`） | 100% | **`2.58×`** / **`+19.1%`** |
| `code_c1`（`binary_search`） | 代码 | `28.36 tok/s` | `60.76`（`E[τ]=14.50`） | **`66.87 tok/s`**（`14.17`） | 100% | **`2.36×`** / **`+10.1%`** |
| `prose_c1`（`hash-map`） | 散文 | `9.99 tok/s` | `18.16`（`E[τ]=4.70`） | **`21.63 tok/s`**（`4.40`） | 100% | **`2.17×`** / **`+19.1%`** |
| `json_c1` | 自由 JSON | `17.29 tok/s` | `29.78`（`E[τ]=8.47`） | **`33.39 tok/s`**（`7.50`） | 100% | **`1.93×`** / **`+12.1%`** |
| `json_guided_c1` | JSON Schema | `18.20 tok/s` | `34.41`（`E[τ]=8.47`，valid） | **`40.30 tok/s`**（`8.23`，valid） | 100% | **`2.21×`** / **`+17.1%`** |

### 3. DFlash-2 投机解码 — `sparkDash-KO`（`T=0.0`，`--no-relax`，100% 无损）

| 提示词（`sparkDash-KO`） | 类别 | 优化版 `.gguf`（`3.73 bpw`） | 官方 `.fitq`（`3.42 bpw`） | 无损 | `.fitq` 对比 `.gguf` |
| :--- | :--- | ---: | ---: | :---: | ---: |
| `structured_c1` | 结构化（KO） | `56.85`（`E[τ]=15.94`） | **`78.76 tok/s`**（`15.94`） | 100% | **`+38.5%`** |
| `code_c1` | 代码（KO） | `51.49`（`E[τ]=14.50`） | **`59.43 tok/s`**（`12.75`） | 100% | **`+15.4%`** |
| `prose_c1` | 散文（KO） | `9.28`（`E[τ]=2.68`） | **`14.66 tok/s`**（`2.97`） | 100% | **`+58.0%`** |
| `json_c1` | 自由 JSON（KO） | `23.74`（`E[τ]=8.79`） | **`33.73 tok/s`**（`7.73`） | 100% | **`+42.1%`** |
| `json_guided_c1` | JSON Schema（KO） | `32.30`（`E[τ]=8.50`，valid） | **`51.90 tok/s`**（`10.62`，valid） | 100% | **`+60.7%`** |

### 4. DFlash-2 随机采样（`T=0.7`，无偏多分支 SpecInfer，100% 无损）

| 套件与提示词 | 温度 | 吞吐量（Best-of-3，`.fitq`） | 平均接受长度 `E[τ]` | 分布特性 |
| :--- | :---: | ---: | ---: | :---: |
| `sparkDash` EN — `code_c1` | `T=0.7` | **`68.70 tok/s`** | `14.50` | 100% 无偏 |
| `sparkDash` EN — `prose_c1` | `T=0.7` | **`19.68 tok/s`** | `3.92` | 100% 无偏 |
| `sparkDash-KO` — `code_c1` | `T=0.7` | **`65.92 tok/s`** | `14.50` | 100% 无偏 |
| `sparkDash-KO` — `prose_c1` | `T=0.7` | **`14.27 tok/s`** | `2.77` | 100% 无偏 |

### 5. 层优先超分块纯预填充（`--drafter none`，`4K / 16K / 32K`，`v0.8.2` 原生 INT4 TC）

- 与 TTFT 分离的纯预填充（`--prefill-only`，`--ctx 32832`，Best-of-3，默认 `AXD_IMMA4_MODE=2`）：**`v0.8.2`** 原生 INT4 Tensor Core（`axd kcheck` RTX 3060：FITQ 1.0 `t3p5 GU` `82.5 TOP/s` `1.46×`，FITQ-128 `T4 GU` `59.4 TOP/s` `1.56×`）在 12 GB 显存内将 `.fitq` 预填充速度**翻倍**至 **`1,071.1 / 970.7 / 877.8 tok/s`**（`2.00× / 1.95× / 1.88×`）！
- 同时也将重度卸载的 **`Gemma 4 31B`**（`3.84 bpw`，61.4% FFN 通过 PCIe 3.0 + CPU AVX2 卸载，默认 WDDM 预留余量 `640 MiB`）4K 预填充由 `460.3`（INT8）提升至 **`661.7 tok/s`**（`6.19 s`，**`+43.8%`**，WDDM 虚拟提交安全）。

| 提示词长度（`Muse-Glimmer 30B`） | 基线 `v0.5.0` | `v0.8.1` `.gguf`（`3.73 bpw`，INT8） | `v0.8.1` `.fitq`（`3.42 bpw`，INT8） | **`v0.8.2` `.fitq`（`3.42 bpw`，INT4 TC，`86.7%` 显存）** | 对比 `v0.8.1` `.fitq` 加速 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`**（`4,096 tok`） | `420.6 tok/s` | `598.8 tok/s`（`6.84 s`） | `534.6 tok/s`（`7.66 s`） | **`1,071.1 tok/s`**（`3.82 s`） | **`2.00×`** |
| **`16K`**（`16,384 tok`） | — | `548.1 tok/s`（`29.89 s`） | `498.5 tok/s`（`32.87 s`） | **`970.7 tok/s`**（`16.88 s`） | **`1.95×`** |
| **`32K`**（`32,768 tok`） | — | `500.7 tok/s`（`65.44 s`） | `467.0 tok/s`（`70.17 s`） | **`877.8 tok/s`**（`37.33 s`，`82.0%` 保持率） | **`1.88×`** |
| *`Gemma 4 31B` `4K`（61.4% 卸载）* | — | — | `460.3 tok/s`（INT8 TC） | **`661.7 tok/s`**（`6.19 s`，`38.6%` 显存） | **`+43.8%`** |

---

<a id="core-architecture--ampere-optimizations"></a>
## 核心架构与 Ampere 优化

### 1. 双原生 FITQ 引擎与 Ampere Tensor Core

- **官方 `FITQ 1.0`（`.fitq`）**：
  - 直接加载经 Hessian 校准的容器格式（`t2..t6`、`plain8` LM Head、`int8row` 词嵌入、`exact` 视觉权重）。
  - 在 `lcm(rot_out, rot_in)` 边界上实现位级精确的水平 FFN 切分。
- **`FITQ-128`（`.gguf`）**：免校准 Hadamard-128 网格编码（`FITQ_T2..T5`）、合并访存的 `FITQ-SP8` 超分块，以及内置 GPU 量化器（`axd quantize`）。
- **Ampere `sm_86` / `sm_80` GEMM 与 LM-Head 内核**：
  - `128×128` / `128×64` / `128×16` `cp.async`（`wait_group 1` 流水重叠）+ `ldmatrix.x4` + 融合 `inv_rot128` INT8 IMMA（`m16n8k32.u8.s8`）及波尾 Split-K（`K>=4096`）。
  - **持久化 `R=2..32` 与 `128×128` `R>=33` `plain8` IMMA 融合 LM-Argmax**：`0` 全局 `d_logits` DRAM 流量（在 Gemma 4 `K=5376` 上达到 **92.6% 峰值显存带宽**）。
  - **原生 `VTQ_T4` IMMA**：`k_vtq_qp_imma_sm86`，采用 4 KiB 符号预烘焙 SMEM 查找表。
- **通用多模型零 SMEM Epilogue / Norm / GLU 融合**：
  - 跨越融合层与混合编码 `Q/K/V` 层的零 SMEM `postnorm_res_rmsnorm_rot{256,512}_a8`。
  - 在 Muse-Glimmer 52L 与 Gemma 4 31B 60L（`K=5376`）/ 12B（`K=3840`）上每步消除 103–120+ 次核函数启动与残差 DRAM 读写。
  - **零 SMEM / 零溢出双遍 `GLU+FWHT-512+A8`**，最高支持 `K=32768`（Gemma 4 31B `21504`、Qwen3-32B `25600`、Llama-3.3-70B `28672`）。
  - **通用零 SMEM `SplitKV-Combine+FWHT-{256,512,4096}+A8`**（`D=128/256/512`，`K<=8192`）。
- **Ampere 全速率 Tensor Core FlashAttention（`head_dim=128 / 256 / 512`，KV-INT8 / FP16 / FP4）**：
  - **预填充**：XOR 交错布局 `k_flash_prefill_m16n8k16_d{128,256,512}_sm86`（在 Gemma 4 `D=256/512` 上提速 **`4.5×–7.9×`**）。
  - **解码与连续批处理（`C=1..32`）**：统一 Split-KV 解码/投机解码核 `k_flash_tc_spec_batch_d{256,512}_sm86`（在 Gemma 4 `D=256/512` 上提速 **`3.1×–5.1×`**）。
  - **Gemma 4 与 FP4-KV**：零 SMEM `k_qkv_prep_gemma4_d{256,512_keqv}_fast` 以及寄存器驻留 4-bit FP4-KV（`D=128/256/512`）。

### 2. 极致三路混合卸载与超分块预填充

- **三路并行重叠**：同时执行 `Static VRAM || Depth-2 Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`，配合零 WDDM 刷新的映射 INT8 D2H 与自旋门铃（spin-doorbell）同步。
- **预解包零解码 `u8` AVX2 线程池**：面向 `.fitq` 的 22P 无护航效应工作窃取线程池（`1.0×` 权重读取），以及面向 `.gguf` 的静态 24P NUMA 条带化线程池。
- **物理 NVML WDDM 防护**：直接读取真实物理 `nvml_free`（预留 `320 MiB` 余量），防止 WDDM 触发系统内存换页。
- **超分块预填充（Super-Chunk Prefill）**：以 `4,096`-token 超分块（`micro=256`）均摊 PCIe H2D 传输开销。

### 3. `v0.7.0` 商用推理服务引擎、多 GPU、LoRA、PLE 与系统加固

- **连续批处理与动态分页基数 KV（`v0.7.0`）**：
  - **`ContinuousBatchScheduler`**：支持 `C=1..32` 纯 AR 以及 `C=1..16` **100% 无损批处理 `DFlash-2`**（贪心 + GPU SpecInfer 定理 3.1 `T>0` 采样）。
  - **调度与取消**：分块预填充交错调度（`--prefill-chunk`）与客户端断开即时取消（覆盖排队中及活跃槽位）。
  - **动态分页基数 KV**：`kKvBlockSize=16` 零拷贝基数前缀共享（`--paged-kv-tokens`），支持自动 LRU 淘汰与 SWA 块裁剪。
  - **4-Bit `FP4-KV`（`--kv-mode fp4`）**：`NVFP4-E2M1 + FWHT-32` KV 缓存（显存相比 INT8 降低 `-45.5%`，寄存器驻留 `head_dim=128` 内核）。
- **多 GPU 与运行时 LoRA**：
  - **多 GPU 流水线并行（`--devices 0,1,...`）**：按显存比例分层切分，具备位级精确流式传输（`max_logit_diff=0.00e+00`，`emb_cos=1.0000000`）。
  - **运行时 LoRA（`--lora <adapter.gguf>[:scale]`）**：在 Attention（`Q/K/V/O`）与 FFN（`Gate/Up/Down`）上执行 GPU `launch_lora_add`，兼容 Windows 盘符路径解析与多分片 GGUF。
- **Gemma 4 全栈多模态、原生对话/思考/工具调用与全部 30 种 GGML 编解码器**：
  - **原生 Gemma 4 27L 视觉编码器**：`--mmproj`、`--vision-tokens 70..1120`、`tools/fitq128/convert_hf_gemma4_mmproj.py`。
    - 支持 2D 轴向 RoPE（`head_dim=72`）、3×3 空间池化与无缩放 RMS 投影。
    - **双向图内 SWA FlashPrefill**（`d_vision_block_id`）：保持 `>1K` SWA 窗口边界、多 GPU 流水线跨阶段与分块边界完整性。
  - **官方 Gemma 4 对话模板、深度思考与原生工具调用**：
    - 支持 `<|think|>`、`<|channel>thought\n...<channel|>`、`<|tool>declaration:...<tool|>` 以及递归下降 `<|tool_call>call:...<tool_call|>` 解析。
    - 支持同轮智能体循环 KV 前缀保留、`0%` 泄漏 `Gemma4OutputStreamParser` 以及默认 `max_tokens=4096`（`AXD_DEFAULT_MAX_TOKENS`）。
  - **`M=32` 宽投机树（SpecTree）与 DFlash v1/v2**：
    - 支持多达 32 节点的多分支投机树（`--spec-m 32`）、无损 `T>0` 无偏动态建树器以及 `--spec-m 1` 跳过草稿加载。
    - 同时支持 `DFlash-2`（三线性选择器 + `propose_chained_continuation`）与 `DFlash v1`（`k_dflash1_build_proposal`）。
  - **全部 30 种 GGML GGUF 格式 — 28 种标准 + `MXFP4` + `GGML_NVFP4`（主机端 + Ampere `sm_86`/`sm_80` GPU）**：
    - 支持格式（`axd kcheck` 通过 `30/30` 校验）：`F32, F16, BF16, Q4_0..Q8_1, Q1_0, Q2_0, Q2_K..Q8_K, IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4`。
    - 核心内核：L2 流式每行 Warp GEMV（`M=1..15`）、cuBLAS Tensor Core FP16 条带预填充（`M>=16`）以及无 ODR 冲突预上传 GPU IQ 查找表。
    - 模型与 RoPE：Gemma 4 `E2B`/`E4B` PLE（`ple_dim`）、`rope_freqs.weight`、Gemma 3/4 SWA RoPE 隔离、LayerNorm + GELU + 偏置 + YaRN/LongRoPE。
- **商用 OpenAI HTTP/1.1 服务（`axd serve`）与终端 REPL（`axd chat`）**：
  - **Keep-Alive 与流式输出**：持久 HTTP/1.1 Keep-Alive（含分块传输 Keep-Alive SSE）及并行 `n > 1` 候选生成。
  - **Logprobs 与补全接口**：GPU 端 `logprobs`/`top_logprobs`（`0..20`），以及 `/v1/completions` 的多提示词数组与 Token-ID 数组支持。
  - **服务端点**：`POST /tokenize`、`POST /detokenize`、`GET /slots`、`GET /metrics`（Prometheus）、`POST /v1/embeddings`（单条/批量、L2 归一化、float/base64）。
  - **工具调用与推理内容分离**：强制调用的 JSON Schema 约束工具参数、`tools` + `response_format` 共存、Muse-Glimmer 1.5 `<atem:function_calls>` 解析与 `0%` 泄漏 `reasoning_content` 分离。
  - **远程视觉与交互界面**：支持远程 HTTP/HTTPS 图片 URL（`--allow-remote-images`，WinHTTP / 无 Shell 的 `execvp("curl")`）、内置 Web UI 以及交互式 `axd chat` REPL。
- **平台兼容性与加固**：
  - **CUDA 与 Windows**：兼容 CUDA 12.x/13.x（`cublasLt`/`cublas`、`cudaMemAdvise` v2 ABI）、Windows UTF-8 CLI（`utf8.manifest` + `CommandLineToArgvW`）与 WDDM 单次扣减规划器（`--vram-margin-mb`）。
  - **正确性与分词**：修复 `DFlash-2` 选择器 `__syncthreads()` 竞态、`O(N log N)` BPE + RFC 3629 `StreamDecoder` 以及默认严格无损（`--relax 0.0`）。

### 4. `v0.8.0 / v0.8.1` 原生双 GPU 张量并行（`TP=2`）与 `DP=2` 投机解码
- **`Fitq1Tp2Backend` 与 `DualRankExecutor`**：无锁双工作线程 Rank 执行器（`--devices 0,1 --parallel tp`），集成旋转对齐水平 FFN 切分（`lcm(rot_out, rot_in)`）、`sharded-2x` KV 头分片、链路感知 `WoMode`（在 PCIe/Host-DMA 上使用 **`replicated+AG1`** 将每步集合通信由 `156 → 104` 次缩减，在 NVLink 上使用 **`row-sharded+AG2`** 节省 50% `Wo` 读取与每卡 `0.51 GiB` 显存）以及分布式词表分片 LM Head（精确分布式 Argmax + 在线 LSE `T>0` SpecInfer 采样）。
- **加固的两阶段实时 P2P 安全门控与支持 CUDA Graph 捕获的三级集合通信（`--tp-link auto|p2p|host`）**：
  - **实时两阶段 P2P 探测 + 自动回滚**：校验 `cudaDeviceCanAccessPeer`，执行实时 Stage 1A（`1-CTA`）、Stage 1B（`<=16-CTA` AllReduce 与 AllGather）以及 Stage 2（`8 MiB` 双向 UVA `cudaMemcpyAsync(D2D)` + 位级精确校验 + `>= 6 GB/s` 带宽下限）。任何失败都会干净回滚 `cudaDeviceDisablePeerAccess`，并自动回退至 Host-DMA（`--tp-link auto`）或干净报错退出（`--tp-link p2p`）。
  - **三级直接推送 P2P（`NVLink-P2P` 与 `PCIe-P2P`）**：Tier 1 `1-CTA Direct-Push`（`<= 16K` 元素）、Tier 2 无死锁 `Bounded-CTA`（PCIe `<=16` / NVLink `<=32`，严格 `<= min_sm_count`）以及 Tier 3 **支持 CUDA Graph 捕获的 UVA `cudaMemcpyAsync(D2D)`**（PCIe `> 128K` / NVLink `> 512K`，4 槽对等 RX + 单线程显存标志位，零主机同步，完全兼容 `cudaStreamBeginCapture`！）。
  - **面向非 P2P `PHB`/`NODE`/`SYS` 拓扑的零主机同步 `PCIe-Host-DMA`**：Tier 1 `1-CTA LL128`（`<= 28,672` 元素）、Tier 2 `4-Slot 硬件拷贝引擎 Host-DMA` 与 Tier 3 `全双工双流流水线 DMA`（`Pipe2`/`Pipe4`）。可选按需开启 `AXD_TP2_WIRE_I8=1`（`blk128` INT8 通信线）。
- **双 GPU 数据并行 `DFlash-2`（`DP=2`）与 `PP`（`max_slots=1`）修复**：自动将批处理投机草稿生成 50/50 均分至 GPU `(0, 1)`，直接从本地 Rank Tap 缓冲区读取，草稿模型零跨卡流量；同时在 `Fitq1EngineBackend` 与 `GgufEngineBackend` 之间统一修复 `PipelineEngineBackend`（`--parallel pp`）在 `max_slots=1` 下的批描述符分配与提交路径。

### 5. `v0.8.2` 原生 Ampere `sm_86` / `sm_80` INT4 Tensor Core（`m16n8k64.s4.s4`）预填充引擎

- **双后端 `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` 内核**：
  - **官方 `FITQ 1.0`（`.fitq`）**：零溢出 `64×256×128` + `128×128×128` `s4×s4` Tensor Core 内核、零溢出 `m5_fitq1_pack_i8_to_s4_row_kernel` 以及单指令 `IMAD`（`0x04AB04ABu`）`T3P5` 解包（RTX 3090 达 `245.0 TOP/s` / RTX 3060 达 `82.5 TOP/s`）。
  - **`FITQ-128`（`.gguf`）**：`64×128` 与 16-LDSM 双遍 `64×256`（`FITQ_T3P5` `0 B` 溢出），搭配半 Warp `k_pack_fitq_act128_to_s4`（`REG:30 STACK:0`）、合并 `STG.128` Epilogue 以及并行 `FMUL(as*sc) || I2F -> FFMA`（RTX 3090 达 `158.3 TOP/s` / RTX 3060 达 `59.4 TOP/s`）。
- **82-SM `2 CTAs/SM` 波尾 Split-K 与流归属余量门控临时区**：设置 `wave_sz = 2 * sms` 以消除窄 `N` `W_down` 波尾效应（`FITQ_T4 DN` 提升 `+19.7%` 至 `128.2 TOP/s`），由按 `(device, stream)` 锁定的 IMMA4 + 余量门控 Split-K 临时区（FITQ 1.0 `42 MiB` / FITQ-128 `52 MiB`）支撑，于引擎初始化时预分配，支持流序 `cudaMemsetAsync`、CUDA Graph 捕获安全以及析构时显式释放。
- **严格的仅预填充门控（`AXD_IMMA4_MODE=0|1|2`，默认 `2`）**：`allow_attn_imma4`（`Fitq1EngineBackend` / `Fitq1Tp2Backend`）与 `cur_prefill_imma4` `ScopedFlag`（`HybridEngine`）将 INT4 严格限定于预填充块（`M >= 65`），确保单流/批处理解码、DFlash 校验以及 5 层 DFlash 草稿模型始终运行在精确 INT8 路径（`parity=16/16`，`lossless=yes`）。
- **自动 `max_batch=4096` 全显存提升与 Windows WDDM 提交保护**：在所有模型家族上自动将单槽全显存 `max_batch_` 提升至最高 `4096`（附带 SWA 环形缓冲区余量与显存安全门控），以摊薄 `4K–32K` 预填充权重读取成本；并按 `commit_avail` 钳制 Windows WDDM `unpack_u8_budget`（`dense_planner.cpp` + 双引擎），防止多进程内存压力下的虚拟提交 OOM。

---

<a id="hardware-probe--offload-planner"></a>
## 硬件探测与卸载规划器

```bash
# Measure local Ampere GPU GDDR6/HBM2e, PCIe H2D/D2H, and Per-NUMA AVX2 RAM bandwidth
./build-cuda/axd probe

# Inspect exact 3-Way Hybrid Offload split & roofline estimates for any sm_86 / sm_80 card
./build-cuda/axd plan --preset muse-glimmer-30b --card all-sm86 --ctx 8192
```

---

<a id="license"></a>
## 许可证

MIT 许可证 — 详见 [LICENSE](LICENSE)。
