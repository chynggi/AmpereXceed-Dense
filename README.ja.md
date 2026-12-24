# AmpereXceed-Dense (`axd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/version-v0.8.2-2563EB.svg" alt="Version v0.8.2" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-Ampere%20sm__86%20%7C%20sm__80-76B900.svg" alt="CUDA Ampere sm_86 | sm_80" /></a>
  <a href="#2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-標準ベンチマーク"><img src="https://img.shields.io/badge/2%C3%97%20A6000%20NVLink-1852%20E2E%20%7C%202700%20dec%20(C%3D16)-9333EA.svg" alt="2x A6000 NVLink 1852 E2E | 2700 pure dec C=16" /></a>
  <a href="#2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-標準ベンチマーク"><img src="https://img.shields.io/badge/2%C3%97%20RTX%203090%20TP%3D2-3866%20Prefill%20%7C%201607%20E2E%20(C%3D16)-7C3AED.svg" alt="2x RTX 3090 TP=2 3866 Prefill | 1607 E2E C=16" /></a>
  <a href="#rtx-3090-24gb-sm_86-full-vram-標準ベンチマーク"><img src="https://img.shields.io/badge/RTX%203090%2024GB-3457%20Prefill%20%7C%201305%20E2E%20(C%3D16)-059669.svg" alt="RTX 3090 24GB 3457 Prefill | 1305 E2E C=16" /></a>
  <a href="#rtx-3060-12gb-sm_86-標準ベンチマーク"><img src="https://img.shields.io/badge/RTX%203060%2012GB-1071%20Prefill%20%7C%2080.7%20tok%2Fs-0284C7.svg" alt="RTX 3060 12GB 1071 Prefill | 80.7 tok/s" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**AmpereXceed-Dense (`axd`)** は、**NVIDIA Ampere**（`sm_86` RTX 30 シリーズ / A4000–A6000 および `sm_80` A100 / CMP 170HX）向けのネイティブ C++20/CUDA 推論エンジンです。

**公式 `FITQ 1.0` (`.fitq`)**、**`FITQ-128` / `VTQ-128` (`.gguf`)**、および **全 30 種類の GGML GGUF フォーマット（標準 28 種 + `MXFP4` + `GGML_NVFP4`）**をホストおよび GPU 上でネイティブに実行します。

- **ネイティブ Ampere INT4 Tensor Core プリフィル (`m16n8k64.s4.s4`, `v0.8.2`)**: 公式 `FITQ 1.0` と `FITQ-128` の双方でレジスタスピルゼロの `64×256` / `128×128` INT4 Tensor Core GEMM を実現し、82-SM ウェーブテール Split-K、自動 `max_batch=4096` 昇格、および厳格なプリフィル専用ゲーティング（デフォルト `AXD_IMMA4_MODE=2`）により、デコードおよび `DFlash-2` の `100%` ロスレス・`parity=16/16` を維持します。
- **ネイティブデュアル GPU テンソル並列 (`TP=2` + `DP=2 DFlash-2`)**: **NVLink 3.0 (`NV4`, `93 GB/s` P2P)**、**PCIe P2P (`PIX`/`PHB` ACS オフ)**、および **Non-P2P コンシューマー PCIe 4.0 x16 Host-DMA** に対応する 3 階層 CUDA Graph キャプチャ対応コレクティブ通信を備えた Full-VRAM シャーディングを実装し、実機 2 段階 P2P 安全性検証と自動ロールバックを搭載しています。
- **Full-VRAM ピークルーフライン・サービング**: ゼロコピー Paged Radix KV および 4-Bit FP4-KV を備えた Continuous Batching (`C=1..32`)。
- **ネイティブマルチモーダル & エージェント機能**: Gemma 4 および Muse-Glimmer の Vision、Thinking、Tool Calling にネイティブ対応。
- **高効率 3-Way ハイブリッドオフロード**: `Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU` の 3 経路同時並列実行。

### 主なハイライト

- **24 GB GeForce RTX 3090 (`sm_86`, Full-VRAM, `v0.8.2`)** — NVFP4 クラス超の [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`15.70 GiB` VRAM、`Eff=4.84 bpw`）:
  - **ネイティブ INT4 Tensor Core Pure Prefill（`v0.8.2`、定格 `350 W` TDP、デフォルト `AXD_IMMA4_MODE=2`、自動 `max_batch=4096`）**: **`4K / 16K / 32K`** で **`3,457.0 / 3,208.0 / 2,944.1 tok/s`**（`1.18 s / 5.11 s / 11.13 s`、同一カード INT8 `2,401.7` 比 **`+43.9%`**、`v0.8.1 390 W` `r8` 比 **`+36.8%` / `+35.0%` / `+32.4%`**、`32K` 時点での維持率 `85.2%`、`4.84 bpw` の高品質を維持しつつ `Artiik373/amperite Q4_U` `2,258 tok/s` @ `16K` 比 **`+42.1%` / `+950 tok/s`** 高速）。
  - **シングルストリーム & マルチリクエスト Continuous Batching（`100%` ロスレス `--no-relax`）**:
    - **`v0.8.2`（定格 `350 W` TDP）**: Pure AR **`45.00 tok/s`**、`DFlash-2` **`509.11` (EN) / `503.83 tok/s` (KO)**（`20/20 lossless=yes`）、および **`1,282.00 E2E / 1,738.22 pure dec`**（`C=16`、`TTFT 51.5 ms`、`parity=16/16`）。
    - **`390 W` AIB ピーク（`v0.7.1` / `r8`）**: Pure AR **`45.62 tok/s`**（DRAM ルーフライン比 `85.9%`）、`DFlash-2` **`527.56` (EN) / `525.42 tok/s` (KO)**、**`1,305.26 E2E / 1,929.65 dec`**（`structured_c16` `C=16`、`parity=16/16`）、**`771.63 / 1,031.21`**（`code_c16`）、Pure AR **`546.67 / 628.60`**（`C=16`）、16 クライアント SSE **`383.09 tok/s`**、4-Bit `FP4-KV` `243.1 MiB`（`716.98 tok/s` @ `C=8`）。
- **24 GB GeForce RTX 3090 (`sm_86`, 定格 `350 W` TDP, Full-VRAM, `v0.8.2`)** — [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)（`30.70B` Dense、`60L = 50 SWA + 10 Global K==V`、`13.75 GiB`、`Eff=3.84 bpw` + `DFlash` `756 MiB`）:
  - **ネイティブ INT4 Pure Prefill（`4K / 16K / 32K`）**: INT8 KV **`2,072.5 / 1,610.2 / 1,251.5 tok/s`**（`v0.8.0` 比 **`+43.0%` / `+33.4%` / `+25.3%`**）· FP4 KV **`1,892.9 / 1,402.9 / 1,062.2 tok/s`**（**`+38.9%` / `+28.5%` / `+22.5%`**）。
  - **シングルストリーム（`C=1`、`20/20 lossless=yes`）**: Pure AR **`41.28–41.74 tok/s`**、100% ロスレス `DFlash` 最大 **`389.48 tok/s`（EN `T=0.0`、`384.94` `T=0.7`）** / **`364.81 tok/s`（KO `T=0.0`、`377.94` `T=0.7`）**（EN Code `277.72`、KO Code `244.62`、KO JSON Schema `235.18 tok/s`）。
  - **マルチリクエスト Continuous Batching（`C=16`、`--paged-kv-tokens 8192`）& `128K` FP4-KV**: バッチ `DFlash` **`811.50 E2E / 864.57 pure dec`**（`structured_c16`、`T=0.0`、`mean_ttft 20.4 ms` `v0.8.0` 比 **`-34.6%`**、**`parity=16/16`**）、**`796.97 / 848.55`**（`T=0.7`）、**`434.18 / 462.27`**（`code_c16` `C=8`、`v0.8.0` 比 E2E **`+8.5%`**）、Pure AR `C=16` **`412.49 / 424.85`**（**`+5.0%`**、`16/16`）、**`128K`** FP4-KV Full-VRAM（設計値 `17.94 GiB` / 実測 `~18.05 GiB`、通常の FP16 比 `106.85 GiB` 削減）。
- **2× GeForce RTX 3090 48GB (`sm_86`, `--parallel tp`, PCIe 4.0 x16 `PHB`, NVLink 非搭載, `v0.8.2`)** — [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`WoMode=replicated+AG1` により 1 ステップあたりコレクティブ数を `156 → 104` に削減、空き VRAM `13.2–14.2 GiB/GPU`）:
  - **ネイティブ INT4 Pure Prefill（`4K / 16K / 32K`、デフォルト FP16 ワイヤ）**: **`3,866.2 / 3,678.6 / 3,489.8 tok/s`**（`1.06 s / 4.45 s / 9.39 s`、`v0.8.1` 比 **`+10.6%–12.2%`**、`PP=2` 比 **`+60.2%–64.3%`**、`32K` 時点の維持率 `90.3%`）。
  - **100% ロスレス バッチ `DP=2 DFlash-2`（`C=16`）& Pure AR（`C=32`）**: **`1,607.38 E2E / 2,270.57 dec`**（`T=0.0`、デフォルト `3Tier-F16`、`100.5 tok/s/user`、`TTFT 46.1 ms`、`parity=16/16`）、**`1,579.44 / 2,215.91`**（`T=0.7`）、および Pure AR **`1,032.59 E2E / 1,265.37 dec`**（`C=32`、`--max-tokens 256`、`TTFT 46.4 ms`、`parity=16/16`）。*(オプトイン `AXD_TP2_WIRE_I8=1` 時: **`1,807.21 E2E / 2,491.24 dec`** @ `C=16`、`113.0 tok/s/user`、`TTFT 38.6 ms`、`parity=16/16`、`v0.8.1` 比 **`+4.3%`**。)*
  - **シングルストリーム `DFlash-2`（`T=0.0` / `T=0.7`）**: **`575.75 / 571.92 tok/s` (EN)** · **`568.96 / 565.54 tok/s` (KO)**（`v0.8.1` ピーク: `579.16 / 609.14` EN、`571.41 / 610.85` KO、`lossless=yes`）、**`128K`** FP4-KV 時も **`9.22 / 23.07 GiB` / GPU**（**GPU あたり `+13.85 GiB` の空き余裕**）。
- **2× RTX A6000 96GB NVLink (`sm_86` GA102, `NV4` `93 GB/s` P2P, `v0.8.1`)** — [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`3Tier-P2P-F16`、自動 `WoMode=row-sharded+AG2`）:
  - **100% ロスレス バッチ `DP=2 DFlash-2`（`C=16`、デフォルト FP16 ワイヤ）**: **`1,852.48 tok/s` E2E / `2,699.60 tok/s` pure decode**（`T=0.0`、`115.8 tok/s/user`、`TTFT 42.9 ms`、`parity=16/16`、同一マシン Host-DMA 比 **E2E `+53.9%` / dec `+47.9%`**）、**`1,813.08 / 2,621.55 tok/s`**（`T=0.7`）、および **`1,091.73 / 1,434.14 tok/s`**（`code_c16`）。
  - **Pure AR（`C=32`）& Pure Prefill（`4K / 16K / 32K`）**: **`951.31 / 1,404.40 tok/s`**（`C=32`、`TTFT 44.1 ms`、`parity=16/16`、同一マシン Host-DMA 比 **`+50.1%`**）、**`4,000.8`（`cta=16` 時 `4,073.7`） / `3,799.0` / `3,570.6 tok/s`**（`1× A6000` 比 **`1.74×–1.78×`**、同一マシン Host-DMA 比 **`+67.2%`**）。
  - **シングルストリーム `DFlash-2`（`T=0.0` / `T=0.7`）**: **`583.73 / 625.84 tok/s` (EN)** · **`581.09 / 623.74 tok/s` (KO)**（`lossless=yes`）。
- **12 GB GeForce RTX 3060 (`sm_86`, PCIe 3.0 x16, Windows WDDM, `v0.8.2`)** — **27.85B–30.70B Dense モデル**:
  - **`Muse-Glimmer-1.5-30B` (`3.42 bpw`)**: **`4K / 16K / 32K`** Pure Prefill **`1,071.1 / 970.7 / 877.8 tok/s`**（従来 `534.6 / 498.5 / 467.0` 比 **`2.00× / 1.95× / 1.88×`**）、Pure AR **`14.33 tok/s`**（`code_c1`、従来 `11.39–12.72` から向上）、100% ロスレス `DFlash-2` 最大 **`80.68 tok/s` (EN)** / **`78.76 tok/s` (KO)**。
  - **`Gemma 4 31B`（`3.84 bpw`、FFN の 61.4% を PCIe 3.0 経由でオフロード）**: 4K Pure Prefill **`661.7 tok/s`**（INT8 `460.3` 比 **`+43.8%`**、WDDM コミット安全）。

**目次:** [モデル一覧](#事前量子化済み-fitq-マルチモデルハブoriginaluncensored) · [クイックスタート](#クイックスタート) · [RTX 3090 (Muse-Glimmer)](#rtx-3090-24gb-sm_86-full-vram-標準ベンチマーク) · [RTX 3090 (Gemma 4 31B)](#6-gemma-4-31b-it-fitq_t3p5_t4-full-vram-ベンチマーク-定格-350-w-tdp-v082) · [2× RTX 3090 (Non-P2P TP=2 vs PP=2)](#2-rtx-3090-48gb-tp2-pcie-40-x16-non-nvlink-標準ベンチマーク) · [2× A6000 NVLink (sm_86)](#2-rtx-a6000-96gb-tp2-nvlink-30-nv4-93-gbs-標準ベンチマーク) · [RTX 3060 12GB](#rtx-3060-12gb-sm_86-標準ベンチマーク) · [アーキテクチャ](#コアアーキテクチャと-ampere-最適化) · [プローブ & プランナー](#ハードウェアプローブとオフロードプランナー) · [ライセンス](#ライセンス)

<p align="center">
  <img src="docs/bench_sm86_rtx3090.png" alt="AmpereXceed-Dense v0.8.2 RTX 3090 24GB ネイティブ INT4 Tensor Core ベンチマーク" width="760" />
</p>

---

## 事前量子化済み FITQ マルチモデルハブ（Original・Uncensored）

**Muse-Glimmer-1.5-30B**、**Gemma 4 12B / 31B**、**Qwen3-32B**、**Llama-3.3-70B-Instruct** 向けの事前変換済み **公式 `FITQ 1.0` (`.fitq`)** および **`FITQ-128` (`.gguf`)** バンドルを HuggingFace 上で公開しています。

- **同梱アセット**: `DFlash` / `Companion` 投機的ドラフターおよび `SHA256SUMS.txt` を同梱しており、すべてのモデルファミリーが実機シリコン上で E2E 検証済み（`lossless=yes`）です。
- **`Llama-3.3-70B` 外れ値吸収**: `tools/fitq128/convert_hf_gemma4_fitq.py` の **Constant-RMS Norm 吸収**を採用しています。
  - 量子化前の FP32 丸め誤差範囲内で数学的等価性を保ちつつ、`37.48×` の pre-norm 外れ値を吸収します。

| モデルファミリー | バリアント | HuggingFace リポジトリ | 量子化ティア & ドラフター | 推奨 Ampere GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | 公式 `FITQ 1.0` (Original・4 ティア) | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | `11.08 / 12.77 / 15.70 / 18.63 GiB` + `DFlash-2 VTQ_T4` `1.49 GB` | **1× / 2× RTX 3090 / 2× A6000 NVLink**（`1× 3090`: **`3,457` prefill** · `2× 3090 TP=2`: **`3,866` / `1,607 E2E`** · `NVLink`: **`1,852 / 2,700`** @ `C=16`） |
| **Muse-Glimmer-1.5-30B** | 公式 `FITQ 1.0` (Uncensored・4 ティア) | [`4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) · [`5.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) · [`3.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) · [`16G-32k`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | `16G-32k` `11.08` · `3.5bpw` `12.77` · `4.5bpw` `15.70` · `5.5bpw` `18.63 GiB` + `DFlash-2 VTQ_T4` `1.49 GB` | **1× / 2× RTX 3090 24GB / 16GB / RTX 3060 12GB**（`fitq verify` PASS） |
| **Gemma 4 12B** | 公式 Original | [`karwin7664/AX-Gemma-4-12B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** Full-VRAM + DFlash（`lossless=yes`） |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | `FITQ_T4` `5.73 GiB` · `FITQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | **1× RTX 3060 12GB / 3090 24GB** Full-VRAM + DFlash（`lossless=yes`） |
| **Gemma 4 31B** | 公式 Original | [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** Full-VRAM（**`2,073`** 4K prefill、**`389.5`** EN / **`364.8 tok/s`** KO、**`811.5 E2E`** @ `C=16`、`128K` FP4-KV） |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | `FITQ_T3` `12.05 GiB` · `FITQ_T3P5_T4` `13.75 GiB` + `DFlash` `756 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** 3-Way ハイブリッド |
| **Qwen3-32B** | 公式 Original | [`karwin7664/AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** ハイブリッド |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/AX-Qwen3-32B-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | `FITQ_T3` `12.46` · `FITQ_T3P5_T4` `14.28 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | **1× RTX 3090 24GB** Full-VRAM / **RTX 3060 12GB** ハイブリッド |
| **Llama-3.3-70B** | 公式 Original | [`karwin7664/AX-Llama-3.3-70B-Instruct-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** Full-VRAM / **RTX 3090 24GB** 3-Way ハイブリッド |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | `FITQ_T3` `26.63 GiB` · `FITQ_T3P5_T4` `30.61 GiB` + `Llama-3.2-1B` `615 MiB` | **A6000 48GB / A100 80GB** Full-VRAM / **RTX 3090 24GB** 3-Way ハイブリッド |

#### E2E 検証とバンドル補足

- **Muse-Glimmer Original (`4.5bpw`)**:
  - **1× RTX 3090 24GB**: 4K / 16K / 32K Prefill **`3,457 / 3,208 / 2,944 tok/s`**（`v0.8.2`、`350 W`）、EN **`527.6 tok/s`** / KO **`525.4 tok/s`**（`390 W`、`350 W` 時 `509.1 / 503.8`、`lossless=yes`）、AR **`45.62 tok/s`**（`350 W` 時 `45.00`）、`C=16` 時 **`1,305 E2E / 1,930 dec`**（`350 W` 時 `1,282 / 1,738`）。
  - **2× RTX 3090 48GB（`TP=2`、PCIe 4.0 x16 Non-NVLink、`v0.8.2`）**: 4K / 16K / 32K Prefill **`3,866 / 3,679 / 3,490 tok/s`**、`C=16` 時 **`1,607 E2E / 2,271 dec`**（`DP=2 DFlash-2`、オプトイン I8: **`1,807 / 2,491`**）、`C=32` 時 Pure AR **`1,032.6 / 1,265.4`**（`--max-tokens 256`、`lossless=yes`）。
  - **2× RTX A6000 96GB NVLink（`TP=2`、`sm_86` `NV4` `93 GB/s`、`v0.8.1`）**: `C=16` 時 **`1,852 E2E / 2,700 dec`**（`DP=2 DFlash-2`、`T=0.0`、`parity=16/16`）、4K / 32K Prefill **`4,001 / 3,571 tok/s`**（`cta=16` 時 `4,074`）、`C=32` 時 Pure AR **`951.3 / 1,404.4`**（`lossless=yes`）。
  - ティア別 VRAM サイズ: `16G-32k` `11.08 GiB` · `3.5bpw` `12.77 GiB` · `4.5bpw` `15.70 GiB` · `5.5bpw` `18.63 GiB`。
- **Muse-Glimmer Uncensored**: `OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`（`apache-2.0`、`1,645/1,645` テンソルすべて `fitq verify` PASS）から生成。
  - ティア別ディスクサイズ: `16G-32k` `11.08 GiB`（`13.83 GB`）· `3.5bpw` `12.77 GiB`（`15.63 GB`）· `4.5bpw` `15.70 GiB`（`18.78 GB`）· `5.5bpw` `18.63 GiB`（`21.93 GB`）。
- **Gemma 4 12B（Original・Uncensored）**: RTX 3060 12GB / RTX 3090 24GB 上で Full-VRAM + `DFlash` の E2E 検証済み（`lossless=yes`）。
- **Gemma 4 31B（`FITQ_T3P5_T4`、`350W` RTX 3090 24GB、`v0.8.2`）**:
  - Original: 4K / 16K / 32K Prefill **`2,073 / 1,610 / 1,252 tok/s`**（`INT8 KV`）、EN **`389.5 tok/s`** / KO **`364.8 tok/s`**（`T=0.0`、KO `T=0.7` は `377.9`、`lossless=yes`）、AR **`41.74 tok/s`**、`C=16` 時 **`811.5 E2E / 864.6 dec`**、最大 **`128K`** FP4-KV。
  - Uncensored (Heretic): RTX 3090 24GB で同一の `13.75 GiB` Full-VRAM / `128K` FP4-KV プロファイル、または RTX 3060 12GB で 3-Way ハイブリッド動作（`lossless=yes` 検証済み）。
- **Qwen3-32B（V100 E2E 検証済み）**:
  - Original: `FITQ_T3P5_T4` EN Code **`139.85 tok/s`**、`FITQ_T3` **`110.51 tok/s`**。
  - Uncensored: `FITQ_T3` EN Code **`112.14 tok/s`**（`E[τ]=7.50`）。
- **Llama-3.3-70B（V100 32GB E2E 検証済み）**:
  - Original: `FITQ_T3` EN Code **`37.16 tok/s`**（`E[τ]=5.50`）、KO Prose **`21.46 tok/s`**。
  - Uncensored: `FITQ_T3` EN Code **`28.33 tok/s`**（`E[τ]=4.40`）、KO Prose **`24.42 tok/s`**。

---

## クイックスタート

### 1. ビルドと検証（Windows & Linux）

**CUDA Toolkit 12.x / 13.x**、**CMake 3.24+**、**Ninja**、および **C++20 コンパイラ**（MSVC 2022 または GCC 13+ / Clang 16+）が必要です。

#### Linux (`x86_64`)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# ホスト単体テスト (27/27) & 実機 GPU/CPU カーネルパリティ検証 (0 failures)
./build-cuda/axd-host-tests
./build-cuda/axd kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DAXD_CUDA_ARCH="86-real;80-real" -DAXD_WERROR=ON
cmake --build build-cuda --parallel 8

# ホスト単体テスト (27/27) & 実機 GPU/CPU カーネルパリティ検証 (0 failures)
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

### 2. 重みファイルの準備 (`.fitq` または `.gguf`)

- **方法 A — 公式 `FITQ 1.0` (`.fitq`、推奨)**: 上記の HuggingFace ハブ一覧から事前量子化済みバンドルをダウンロードします。各 `Muse-Glimmer-1.5-30B-FITQ-*` リポジトリ（Original・Uncensored 双方）には `model.fitq` と `muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf`（`1.49 GB`）の両方が含まれています。

```bash
hf download karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw --local-dir ./models/muse_glimmer_fitq
```

  *(あるいは [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) または [`wjsghk7664/fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) の `--single-node` を用いて HuggingFace safetensors からローカル量子化することもできます。)*
- **方法 B — `FITQ-128` (`.gguf`)**: 同梱の GPU コンバータを使い、HuggingFace safetensors から直接変換します。

```bash
python3 tools/fitq128/convert_hf_muse_glimmer_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf

python3 tools/fitq128/convert_hf_dflash_fitq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant ./models/muse_glimmer_1_5_30b_dflash2_fitq_t3p5.gguf
```

### 3. ロスレス推論・ベンチマーク・OpenAI サーバーの実行

> Windows PowerShell では `./build-cuda/axd` を `.\build-cuda\axd.exe` に、行継続の `\` を `` ` `` に置き換えて実行してください。

```bash
# 1. 公式 FITQ 1.0 (.fitq) + 同梱 DFlash-2 による単一プロンプト推論 (100% ロスレス T=0.0)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_fitq/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --prompt "Write an iterative binary search in Python with edge-case tests." \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --device 0

# 2. Pure AR デコード (M=1, ドラフターなし)
./build-cuda/axd run \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter none --prompt-file /path/to/sparkdash/code_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 3. TTFT から分離した Pure Prefill 計測 (4K / 16K / 32K, Best-of-3)
./build-cuda/axd vx-prefill \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter none --ctx 32832 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 4. 商用向け OpenAI HTTP/1.1 Keep-Alive + SSE サーバー
#    (Continuous Batching, Paged Radix KV, FP4-KV, LoRA, マルチ GPU)
./build-cuda/axd serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_fitq/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode int8 \
  --host 127.0.0.1 --port 8080 --ctx 8192 --no-relax --device 0
  # オプション: --kv-mode fp4 | --devices 0,1 | --lora adapter.gguf:0.8
  #            --mmproj gemma4_mmproj.gguf --vision-tokens 280 | --allow-remote-images

# 5. マルチリクエスト Continuous Batching ベンチマーク (sparkDash C=1..16, Best-of-3, ビット完全一致パリティ)
./build-cuda/axd bench-serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --prompt-file /path/to/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --paged-kv-tokens 16384 \
  --ctx 4096 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity --device 0

# 6. 対話型ターミナル REPL (`axd chat`: /reset, /clear, /stats, /temp, /sys 対応)
./build-cuda/axd chat \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 8192 --device 0

# 7. デュアル GPU ネイティブテンソル並列 (TP=2 + DP=2 DFlash-2, --tp-link auto で PCIe / NVLink 自動選択)
./build-cuda/axd bench-serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices 0,1 --parallel tp --tp-link auto \
  --prompt-file /path/to/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --ctx 4096 --max-tokens 256 \
  --temp 0.0 --no-relax --reps 3 --verify-parity
  # オプトインの INT8 圧縮 PCIe コレクティブワイヤ (約 +10-18% スループット向上): AXD_TP2_WIRE_I8=1
```

- `--model ./models/muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf` を指定すると、同じシングル GPU フラグで `FITQ-128` `.gguf` バックエンドを実行できます（マルチ GPU GGUF では `--parallel pp` または `--parallel auto` を使用してください。`--parallel tp` はネイティブ `FITQ 1.0` `.fitq` モデル専用です）。
- 標準の `sparkDash` EN / KO JSON プロンプトは [`AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed/tree/main/benchmarks/prompts/qwen4_35b) で入手できます。

---

## RTX 3090 24GB (`sm_86`) Full-VRAM 標準ベンチマーク

フル TDP の **RTX 3090 24GB**（`sm_86`、82 SM、Linux TCC、`GDDR 836–839 GB/s`）上で、**`sparkDash` EN** および **`sparkDash-KO`** を用いて計測しました。

- **計測プロトコル**: **Best-of-3**（`--reps 3`）、`--no-relax`（100% ロスレス）、デコードは `--ctx 8192`、`4K / 16K / 32K` の Pure Prefill は `axd vx-prefill --ctx 32832` を使用。
- **ターゲットモデル**: [`karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)（`27.85B` Dense、`52L`、`H=6656`、`FFN=19968`、`Eff=4.84 bpw`、実使用 VRAM `15.70 GiB` — **100% Full-VRAM**）。
  - **量子化レシピ**: `Attn=t5/t6`、`FFN=t4/t5`、`Head=plain8`。
- **投機的ドラフター**: `muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf`（`5L`、`B=16`、`1.49 GB` VRAM 常駐 `VTQ_T4`）。
- **TDP 条件の明記**: `r4.1`–`r6` および **`v0.8.2`** は定格 **`350 W`** RTX 3090（`GDDR 836.2–842.2 GB/s`、スロットリングなし）で計測、`r8` / `v0.7.1` のデコードピーク値は定格 **`390 W`** AIB RTX 3090（`GDDR 838.9 GB/s`）で計測しています。

### 1. Pure Prefill (`axd vx-prefill`, `4K / 16K / 32K`, Best-of-3)

- **`v0.8.2` ネイティブ Ampere INT4 Tensor Core（`m16n8k64.s4.s4`、デフォルト `AXD_IMMA4_MODE=2`、自動 `max_batch=4096`）**: `axd kcheck` にてレジスタスピルゼロのまま `FITQ 1.0 t4 GU` **`245.0 TOP/s`（`1.45×`）**、`t3p5 GU` **`242.8 TOP/s`（`1.40×`）**、`t4 DN` **`188.2 TOP/s`（`1.33×`）**を持続達成します。
- **定格 `350 W` RTX 3090** 上で、`v0.8.2` は **`3,457.0 / 3,208.0 / 2,944.1 tok/s`** に到達（同一カード INT8 `2,401.7 tok/s` 比 **`+43.9%`**、`390 W r8` 比 **`+36.8% / +35.0% / +32.4%`**、`32K` 時点で **`85.2%`** のスループットを維持）。より高品質な **`4.84 bpw` NVFP4+ 品質**を保ちながら `Artiik373/amperite Q4_U`（`2,258 tok/s` @ `16K`）を **`+42.1%`（`+950 tok/s`）** 上回ります。

| プロンプト長 | `r6` INT8 (`350W`) | `r8` INT8 (`390W`) | **`v0.8.2` INT4 TC (`350W`, デフォルト)** | `v0.8.2` 所要時間 | `r8` (`390W`) / `r6` (`350W`) 比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `2,274.4 tok/s` | `2,527.2 tok/s` | **`3,457.0 tok/s`** | `1.18 s` (`1,184.8 ms`) | **`+36.8%`** / **`+52.0%`** |
| **`16K`** (`16,384 tok`) | `2,046.5 tok/s` | `2,375.8 tok/s` | **`3,208.0 tok/s`** *(Amperite `2,258` 比: **`+42.1%`**)* | `5.11 s` (`5,107.2 ms`) | **`+35.0%`** / **`+56.8%`** |
| **`32K`** (`32,768 tok`) | `1,799.7 tok/s` | `2,223.2 tok/s` | **`2,944.1 tok/s`** (維持率 `85.2%`) | `11.13 s` (`11,130.0 ms`) | **`+32.4%`** / **`+63.6%`** |

### 2. Pure AR デコード (`M=1`, `--drafter none`, `T=0.0`, 100% ロスレス)

エンドツーエンドで **実効 DRAM ルーフライン使用率 `85.9%`** に達します（実測 `21.92 ms/tok` vs ゼロオーバーヘッド DRAM 下限 `18.82 ms`、`LM Head 100%`、`VRAM FFN 93.1%`）。

| プロンプト (`sparkDash` EN) | `r4.1` (`350W`) | `r6` (`350W`) | **最終 `r8` (`390W`)** | レイテンシ | `r6` / `r4.1` 比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `structured_c1` (`1→200`) | `41.79 tok/s` | `43.57 tok/s` | **`45.62 tok/s`** | `21.92 ms/tok` | **`+4.7%`** / **`+9.2%`** |
| `code_c1` (`binary_search`) | `40.94 tok/s` | `43.04 tok/s` | **`45.55 tok/s`** | `21.95 ms/tok` | **`+5.8%`** / **`+11.3%`** |
| `prose_c1` (`hash-map`) | `41.05 tok/s` | `42.84 tok/s` | **`45.54 tok/s`** | `21.96 ms/tok` | **`+6.3%`** / **`+10.9%`** |

### 3. ロスレス `DFlash-2` (`M=16`, `sparkDash` EN & `sparkDash-KO`, `T=0.0` & `T=0.7`, `20/20 lossless=yes`)

20 ケース平均ラウンド時間は `33.43 ms`（`r6`）から **`30.95 ms`（`r8`、`+8.0%`）** へ短縮されました（`Target M=16`: `28.33 → 26.03 ms`、`DFlash-2`: `5.45 → 5.25 ms`）。

| スイート & プロンプト | カテゴリ | `T=0.0` (`r8`, Best-of-3) | `E[τ]` (`T=0.0`) | `T=0.7` (`r8`, Best-of-3) | `E[τ]` (`T=0.7`) | ロスレス |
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

> **`v0.8.2` 定格 `350 W` RTX 3090 検証（デコード回帰ゼロ、プリフィル専用 INT4 ゲーティング）:** `Pure AR` **`45.00 / 44.83 / 44.70 tok/s`**（`lossless=yes`）、`DFlash-2` **`20/20 lossless=yes`** — `T=0.0` EN **`509.11`**（`code 465.51`、`prose 132.27`、`json 217.19`、`json_guided 284.37`）· KO **`503.83`**（`code 345.14`、`prose 89.84`、`json 250.48`、`json_guided 292.84`）、`T=0.7` EN **`504.92`**（`code 397.72`、`json_guided 330.57`）· KO **`498.30`**（`code 390.26`、`json 352.00`、`json_guided 293.32`）、`bench-serve C=16`（`350 W`）Pure AR **`534.16 / 596.03`**（`16/16`）、バッチ `DFlash-2` **`1,282.00 E2E / 1,738.22 dec`**（`T=0.0`、`TTFT 51.5 ms`、**`parity=16/16`**）· **`1,258.12 / 1,690.48`**（`T=0.7`）、`code_c16` **`708.50 / 867.53`**。

### 4. マルチリクエスト Continuous Batching (`v0.7.1`, `C=1..16`, Paged Radix KV & 4-Bit FP4-KV)

<p align="center">
  <img src="docs/bench_sm86_rtx3090_batch.png" alt="AmpereXceed-Dense v0.7.1 RTX 3090 Continuous Batching & FP4-KV ベンチマーク" width="760" />
</p>

- **ハードウェア & フットプリント**: フル TDP **`390 W` RTX 3090 24GB**（`sm_86`、Linux TCC、`GDDR 837.5 GB/s`、`15.37–17.77 GiB` 100% Full-VRAM）。
- **コマンド & スイート**: **`sparkDash` `structured_c16.json` & `code_c16.json`** に対して `axd bench-serve --max-slots 16 --paged-kv-tokens 16384 --ctx 4096 --max-tokens 256 --no-relax --reps 3` を実行。
- **報告指標**: **エンドツーエンド総スループット（`E2E`、バッチプリフィル込み）** および **Pure Decode（`pure_dec`、定常デコード区間）**。

#### 4a. `sparkDash` `structured_c16` & `code_c16` — Pure AR vs 100% ロスレス バッチ `DFlash-2` (`INT8 Paged+Radix KV`, `445.8 MiB`)

| ワークロード (`sparkDash`) | 同時実行数 | Pure AR (`T=0.0`, E2E / Pure Dec) | バッチ `DFlash-2` (`T=0.0`, E2E / Pure Dec) | `E[τ]` (`T=0.0`) | バッチ `DFlash-2` (`T=0.7`, E2E / Pure Dec) | `E[τ]` (`T=0.7`) | ロスレス / パリティ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `43.57 / 44.09 tok/s` | **`437.47 / 520.06 tok/s`** | `15.94` | **`435.99 / 516.82 tok/s`** | `15.94` | 100% (`1/1`) |
| **`structured_c16`** | **`C=4`** | `160.81 / 167.06 tok/s` | **`910.05 / 1,184.99 tok/s`** (`227.5/u`) | `15.94` | **`899.06 / 1,163.86 tok/s`** | `15.94` | 100% (`4/4`) |
| **`structured_c16`** | **`C=8`** | `305.44 / 329.28 tok/s` | **`1,167.77 / 1,654.68 tok/s`** (`146.0/u`) | `15.94` | **`1,149.75 / 1,614.53 tok/s`** | `15.94` | 100% (`8/8`) |
| **`structured_c16`** | **`C=16`** | **`546.67 / 628.60 tok/s`** (dec **`14.3×`**) | **`1,305.26 / 1,929.65 tok/s`** (`81.6/u`) | `15.94` | **`1,277.68 / 1,869.41 tok/s`** (`79.9/u`) | `15.94` | 100% (`16/16`) |
| **`code_c16`** | **`C=1`** | `43.67 / 44.23 tok/s` | **`360.53 / 417.14 tok/s`** | `12.75` | **`306.41 / 459.14 tok/s`** | `14.50` | 100% |
| **`code_c16`** | **`C=4`** | `159.91 / 167.45 tok/s` | **`607.16 / 743.85 tok/s`** (`151.8/u`) | `10.62` | **`526.48 / 650.25 tok/s`** | `10.65` | 100% |
| **`code_c16`** | **`C=8`** | `301.92 / 330.06 tok/s` | **`725.68 / 923.96 tok/s`** (`90.7/u`) | `9.86` | **`685.11 / 878.83 tok/s`** | `9.96` | 100% |
| **`code_c16`** | **`C=16`** | **`487.81 / 573.98 tok/s`** (dec **`13.0×`**) | **`771.63 / 1,031.21 tok/s`** (`48.2/u`) | `9.83` | **`758.69 / 995.16 tok/s`** (`47.4/u`) | `9.56` | 100% |

**Ampere 高同時実行スケーリング刷新（`v0.7.1`、`C=16` で E2E `+75.6%` / Pure Decode `2.6×`）**:

- **`2×4` ワープタイリング `128×128×64` FITQ IMMA + SM ウェーブ Split-K**:
  - 従来の `8×1` `K=32` を、XOR スウィズル適用ダブルバッファ SMEM `sm.a[2][128][64]` + `cp.async` `sm.b[2][128][64]` に刷新しました。
  - 単一の `__syncthreads()` あたり 32 個の `mma.sync.m16n8k32` をオーバーラップ実行します（B-SMEM トラフィック `4×` 削減、バリア数 `2×` 削減、スピル `0 B`）。
  - アーキテクチャ汎用 `sms` ウェーブ Split-K（細長い `M` の `FFN Down` 向け `K >= 12288`）を追加し、`M=256` ターゲットデコードを **`102.6 ms`**（`attn 24.7 ms`、`vram_ffn 72.5 ms`、`head 3.3 ms`）まで短縮しました。
- **バッチプリフィル + `max_batch=1024` + アンチスタッガー結合**:
  - `k_flash_batch_prefill_m16n8k16_d128_sm86` がマルチスロットプリフィルを 1–3 回の融合 Tensor Core パスに集約します。
  - 全 `C=16` スロットが `100%` 同期ロックステップ（`avg_C=16.00`）でデコードフェーズに入り、`C=16` のプリフィル遅延を約 `2×` 短縮します。
- **ネイティブ Ampere `VTQ_T4` `64×64` IMMA + 融合 Plain8 LM-Argmax + オーバーラップ非同期 Tap 取り込み**:
  - スカラー `dp4a` ドラフターのボトルネックと、Greedy ステップ時の `202K` 語彙 `d_logits` グローバルメモリ転送を排除しました（`M=64..256` で `head = 2.8–3.3 ms`）。
  - ターゲット Tap 出力と DFlash 提案生成の間のホスト同期ストールを解消しました（`C=4` ドラフト `13.5 → 9.8 ms/rnd`）。

#### 4b. 4-Bit `NVFP4-E2M1 + FWHT-32` KV キャッシュ (`--kv-mode fp4`) + ゼロコピー Radix プレフィックス共有

- **設定**: `code_c16.json` に対して `--kv-mode fp4 --paged-kv-tokens 16384 --shared-prefix-repeats 4` を指定。
- **VRAM 削減**: 16 スロット合計の KV VRAM が **`243.1 MiB`** まで低減されます（INT8 `445.8 MiB` 比 **`-45.5%`**、通常の FP16 `3.25 GiB` 比 **`-92.7%`**）。
- **プレフィックス再利用**: `C=16` で **`4,352`** 個のプレフィックストークンを再利用します（Paged Radix ヒット率 `50.9–58.0%`、`v0.7.0` 比で `C=8` 時 **`+55.3%`**、`C=16` 時 **`+42.8%`** 向上）。

| 同時実行数 | `FP4-KV` Pure AR (`T=0.0`, E2E / Pure Dec) | `FP4-KV` バッチ `DFlash-2` (`T=0.0`, E2E / Pure Dec) | `E[τ]` (`DFlash-2`) | 1 リクエストあたり償却プリフィル | 再利用プレフィックストークン数 | Paged Radix ヒット率 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C=1`** | `40.64 / 40.67 tok/s` | **`312.61 / 321.71 tok/s`** | `12.14` | **`26.1 ms`** | `272 tok` | `42.1–58.0%` |
| **`C=8`** | `244.32 / 245.13 tok/s` | **`716.98 / 730.24 tok/s`** (`89.6/u`) | `11.61` | **`6.9 ms`** | `2,176 tok` | `48.8–51.1%` |
| **`C=16`** | `410.94 / 413.36 tok/s` | **`655.04 / 662.86 tok/s`** (`40.9/u`) | `10.23` | **`5.3 ms`** | **`4,352 tok`** | `50.9–52.2%` |

**実稼働 `axd serve` v0.7.1 商用 E2E 検証（RTX 3090 24GB で `10/10 PASS`）**:

- **永続 HTTP/1.1 Keep-Alive コア**: `/health`、`/v1/models`、`/tokenize` & `/detokenize` ラウンドトリップ、`/slots`（`16` スロット）、`/metrics`（Prometheus）。
- **OpenAI API 網羅**: `/v1/embeddings`（`batch=2`、`dim=6656`、L2 ノルム `1.00000`）および `/v1/chat/completions`（`n=2`、`logprobs=true`、`top_logprobs=5`）。
  - 複数プロンプト配列およびトークン ID 配列を用いた `/v1/completions` も検証済みです。
- **Tool Calling & スキーマ共存**: 強制グラマー制約付き Tool Calling と `response_format` の併用（`{"city":"Seoul","unit":"celsius"}`）。
- **実負荷 & キャンセル制御**: **16 クライアント同時 Keep-Alive SSE（エンドツーエンド HTTP SSE `383.09 tok/s`、`v0.7.0` 比 `+36.9%`）**。
  - クライアント切断時の即時キャンセルも検証済みです（`axd_requests_cancelled_total=1`、`active_slots=0`）。

### 5. 24 GB Full-VRAM レイアウトと最大 KV キャッシュ容量 (`Muse-Glimmer 30B 4.5bpw`)

- **ハイブリッド KV レイアウト**: **52 層中 39 層の Sliding-Window Attention (`W=2048`)** リングバッファ（固定 `~52 MiB` INT8 / `~29 MiB` FP4）。
  - **13 層の Global 層**: INT8（`6.60 KiB/tok`）または 4-bit `NVFP4+FWHT-32`（`3.66 KiB/tok`）。
- **通常の FP16 比圧縮率**: 最大 **7.7× (INT8)** または **13.9× (FP4)** 省メモリ（`1M` コンテキストで `52.00 GiB → 6.75 GiB` INT8 / **`3.74 GiB` FP4**）。
- **ドラフター固定フットプリント**: `DFlash-2` の全 5 層は SWA（`W=2048`）であり、コンテキスト長にかかわらず **一定 `1.57 GiB`（`1,605.7 MiB`）** を維持します。
- **固定 VRAM ベース**: Pure AR 時 **`14.83 GiB`**（重み `14.45 GiB` + ワークスペース `0.38 GiB`、`IMMA4` + `SplitK` スクラッチ含む `384 MiB`）/ `DFlash-2` 有効時 **`16.40 GiB`**。
- **KV 用空き VRAM 余裕**: Linux（実効 `23.05 GiB`）で **`8.24 GiB`**（Pure AR）/ **`6.67 GiB`**（`DFlash-2` ON）· Windows WDDM（実効 `~22.1 GiB`）で **`7.29 GiB` / `5.72 GiB`**。

| コンテキスト長 (`ctx`) | **FP4 KV (`--kv-mode fp4`)** | INT8 KV (`axd` デフォルト) | FP16 SWA KV | 通常の FP16 KV | 合計 VRAM (`DFlash-2` + INT8 / FP4) | 24 GB Full-VRAM 収容性 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`) | **`0.06 GiB`** | `0.10 GiB` | `0.20 GiB` | `0.41 GiB` | `16.48 / 16.44 GiB` | 空き `+6.6 GiB` |
| **`32K`** (`32,768`) | **`0.14 GiB`** | `0.26 GiB` | `0.50 GiB` | `1.62 GiB` | `16.64 / 16.52 GiB` | 空き `+6.5 GiB` |
| **`128K`** (`131,072`) | **`0.49 GiB`** | `0.89 GiB` | `1.72 GiB` | `6.50 GiB` | `17.27 / 16.87 GiB` | 空き `+6.2 GiB` |
| **`256K`** (`262,144`) | **`0.96 GiB`** | `1.73 GiB` | `3.35 GiB` | `13.00 GiB` | `18.10 / 17.34 GiB` | 空き `+5.7 GiB` |
| **`512K`** (`524,288`) | **`1.89 GiB`** | `3.40 GiB` | `6.60 GiB` | ~~`26.00 GiB`~~ | `19.78 / 18.27 GiB` | **Win & Linux 可** |
| **`1M`** (`1,048,576`) | **`3.74 GiB`** | `6.75 GiB` | `13.10 GiB` | ~~`52.00 GiB`~~ | **`20.12 GiB` (FP4 + DFlash-2!)** | **Win & Lin で 1M DFlash-2 可 (FP4) · AR 1M (INT8)** |

- **FP16 KV (`--kv-f16`)**: 24 GB VRAM に Linux で最大 **`518K`（`DFlash-2` ON）** / **`641K`（Pure AR）**（Windows では `443K` / `567K`）まで収容できます。
- **4-bit `FP4 KV`**: `DFlash-2` を有効にした状態でも、24 GB VRAM に **`1M+` コンテキスト（Linux 約 `1.8M` / Windows 約 `1.5M`）**を余裕をもって収容できます。

### 6. Gemma 4 31B IT (`FITQ_T3P5_T4` Full-VRAM ベンチマーク, 定格 `350 W` TDP, `v0.8.2`)

定格 **`350 W` RTX 3090 24GB**（`sm_86`、82 SM、Linux TCC、`GDDR 836.2–842.2 GB/s`、使用可能 VRAM `23.10 GiB`、温度・電力スロットリングなし）上で計測しました。

- **計測プロトコル**: 標準 **`sparkDash` EN** および **`sparkDash-KO`**（**Best-of-3**、`--reps 3`、`--no-relax` 100% ロスレス、`--kv-mode int8` & `--kv-mode fp4`、デコードは `--ctx 8192`、Pure Prefill は `axd vx-prefill --ctx 32832`）。
- **ターゲットモデル**: [`karwin7664/AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) — `gemma4_31b_it_fitq_t3p5_t4.gguf`（`30.70B` Dense、`60L = 50 Local SWA (D=256) + 10 Global K==V (D=512)`、Tied Head）。
  - **量子化 & フットプリント**: `Attn=FITQ_T4`、`LocalFFN=FITQ_T3P5`、`GlobalFFN=FITQ_T4`、`Eff=3.84 bpw`、重み `13.74 GiB` / ディスク `13.75 GiB`（**100% Full-VRAM**）。
- **投機的ドラフター**: `gemma4_31b_it_dflash_fitq_t4.gguf`（`5L`、`B=16`、ディスク `756 MiB`、シングルスロット `963.7 MiB` / 16 スロット `1,895.4 MiB` VRAM 確保。最大 `E[τ]` を維持するため正確な INT8 のまま実行）。

#### 6a. Pure Prefill (`axd vx-prefill`, `INT8` & `FP4` KV, `max_batch=4096`) & Full-VRAM コンテキスト収容見積り

**`v0.8.2` ネイティブ Ampere `sm_86` INT4 Tensor Core `FITQ-SP8`**（`64×128` + レジスタスピルゼロ 16-LDSM `64×256` + 82-SM `2 CTAs/SM` Split-K: `axd kcheck` にて `FITQ_T4 GU` **`158.3 TOP/s` `1.51×`**、`T3P5 GU` **`153.2 TOP/s` `1.47×`**、`T4 DN` **`128.2 TOP/s` `1.51×`**、`T3P5 DF` **`71.5 TOP/s` `1.29×`**）と `D=256/512` Tensor Core `FlashPrefill` の組み合わせにより駆動します。

| プロンプト長 (`axd vx-prefill`) | `v0.8.0` INT8 KV | **`v0.8.2` INT8 KV (Best-of-3)** | `v0.8.0` 比向上率 | `v0.8.0` FP4 KV | **`v0.8.2` FP4 KV (Best-of-3)** | `v0.8.0` 比向上率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `1,449.3 tok/s` | **`2,072.5 tok/s`** (`1.98 s`) | **`+43.0%`** | `1,362.9 tok/s` | **`1,892.9 tok/s`** (`2.16 s`) | **`+38.9%`** |
| **`16K`** (`16,384 tok`) | `1,207.0 tok/s` | **`1,610.2 tok/s`** (`10.17 s`) | **`+33.4%`** | `1,092.0 tok/s` | **`1,402.9 tok/s`** (`11.68 s`) | **`+28.5%`** |
| **`32K`** (`32,768 tok`) | `998.5 tok/s` | **`1,251.5 tok/s`** (`26.18 s`) | **`+25.3%`** | `867.2 tok/s` | **`1,062.2 tok/s`** (`30.85 s`) | **`+22.5%`** |

*(`--ctx 32832` での KV 補足: `axd plan` の 512 行 SWA ベースライン見積りは INT8 `1,959.1 MiB` / FP4 `1,068.6 MiB` です。実行時の `max_batch=4096` 自動昇格時には 50 層の SWA リングを 4,096 行余裕へ拡張し、INT8 `3,320.5 MiB` / FP4 `1,856.1 MiB` を確保しますが、VRAM が逼迫した場合は自動的に 512 行へ縮小します。)*

| コンテキスト長 (`ctx`) & KV モード (`axd plan`, `DFlash` ON) | KV キャッシュ VRAM | 通常の FP16 KV 比削減量 | 合計 VRAM (`23.10 GiB` Linux) | 24 GB Full-VRAM 収容性 |
| :--- | ---: | ---: | ---: | :---: |
| **`8K`** (`8,192`, INT8 KV — 実測) | `966.5 MiB` | `5.93 GiB` (`6.88 GiB` 比) | `15.84 GiB` (空き `+7.26 GiB`) | **Win & Linux 可** |
| **`8K`** (`8,192`, **FP4 KV** — 実測) | **`527.2 MiB`** | **`6.36 GiB`** (`6.88 GiB` 比) | **`15.41 GiB`** (空き `+7.69 GiB`) | **Win & Linux 可** |
| **`32K`** (`32,768`, INT8 KV) | `1,956.5 MiB` | `25.59 GiB` (`27.50 GiB` 比) | `16.70 GiB` (実測 `~16.81 GiB`) | **Win & Linux 可** |
| **`64K`** (`65,536`, INT8 KV) | `3,276.5 MiB` | `51.80 GiB` (`55.00 GiB` 比) | `17.98 GiB` (実測 `~18.09 GiB`) | **Win & Linux 可** |
| **`64K`** (`65,536`, **FP4 KV**) | **`1,787.2 MiB`** | **`53.25 GiB`** (`55.00 GiB` 比) | **`16.53 GiB`** (実測 `~16.64 GiB`) | **Win & Linux 可** |
| **`128K`** (`131,072`, **FP4 KV**) | **`3,227.2 MiB`** | **`106.85 GiB`** (`110.00 GiB` 比) | **`17.94 GiB`** (実測 `~18.05 GiB`) | **24 GB で空き +5.0 GiB!** |

#### 6b. シングルストリーム Pure AR (`M=1`) & 100% ロスレス `DFlash` (`M=16`, `sparkDash` EN & `sparkDash-KO`, `T=0.0` & `T=0.7`)

- **検証結果**: **全 20/20 の `DFlash` 実行（`10× T=0.0` + `10× T=0.7`）** および全 Pure AR 実行が **`100% lossless=yes`** で合格し、定格 `350 W` でのシングルストリーム最高記録を更新しました（`structured_c1`: EN **`389.48 tok/s`** / KO `T=0.7` **`377.94 tok/s`**、`code_c1`: EN **`277.72 tok/s`**、`json_guided_c1`: EN **`226.63 tok/s`** / KO **`235.18 tok/s`**）。

| スイート & プロンプト | カテゴリ | Pure AR (`M=1`, `T=0.0`) | `DFlash` `M=16` (`T=0.0`, Best-of-3) | `E[τ]` (`T=0.0`) | AR 比 | `DFlash` `M=16` (`T=0.7`, Best-of-3) | `E[τ]` (`T=0.7`) | ロスレス |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` | Structured | `41.74 tok/s` | **`389.48 tok/s`** | `13.42` | **`9.33×`** | **`384.94 tok/s`** | `13.42` | 100% |
| `sparkDash` EN — `code_c1` | Code | `41.28 tok/s` | **`277.72 tok/s`** | `9.44` | **`6.73×`** | **`238.02 tok/s`** | `8.23` | 100% |
| `sparkDash` EN — `prose_c1` | Prose | `41.32 tok/s` | **`120.21 tok/s`** | `3.70` | **`2.91×`** | **`96.76 tok/s`** | `3.40` | 100% |
| `sparkDash` EN — `json_c1` | Free JSON | `40.93 tok/s` *(v0.8.0)* | **`184.59 tok/s`** | `6.22` | **`4.51×`** | **`172.39 tok/s`** | `6.07` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema (`valid`) | `40.93 tok/s` *(v0.8.0)* | **`226.63 tok/s`** | `7.73` | **`5.54×`** | **`214.22 tok/s`** | `7.50` | 100% |
| `sparkDash-KO` — `structured_c1` | Structured (KO) | `41.07 tok/s` *(v0.8.0)* | **`364.81 tok/s`** | `12.75` | **`8.88×`** | **`377.94 tok/s`** | `13.42` | 100% |
| `sparkDash-KO` — `code_c1` | Code (KO) | `40.93 tok/s` *(v0.8.0)* | **`244.62 tok/s`** | `8.23` | **`5.98×`** | **`228.85 tok/s`** | `7.97` | 100% |
| `sparkDash-KO` — `prose_c1` | Prose (KO) | — | **`84.34 tok/s`** | `2.60` | **`~2.04×`** | **`60.06 tok/s`** | `2.14` | 100% |
| `sparkDash-KO` — `json_c1` | Free JSON (KO) | — | **`209.92 tok/s`** | `7.08` | **`~5.08×`** | **`196.07 tok/s`** | `6.89` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema (KO, `valid`) | — | **`235.18 tok/s`** | `8.23` | **`~5.69×`** | **`210.09 tok/s`** | `7.29` | 100% |

#### 6c. マルチリクエスト Continuous Batching (`axd bench-serve`, `C=1..16`, `INT8` & `FP4` Paged Radix KV)

- **コマンド**: `axd bench-serve --max-slots 16 --paged-kv-tokens 8192 --ctx 4096 --max-tokens 256 --no-relax --reps 3 --verify-parity`（**100.0% Static VRAM FFN**、スピルなし）。
- **`v0.8.2` の向上幅**: プリフィル専用 INT4 Tensor Core により `C=16` 平均 TTFT を **`-34.6%`** 短縮（`31.2 → 20.4 ms`）。Pure AR `C=16` が **`+5.0%`** 向上（`392.70 → 412.49 tok/s`）、バッチ `DFlash` `structured_c16` `C=16` が **`811.50 E2E / 864.57 dec`**（`parity=16/16`）、`code_c16` `C=8` が E2E **`+8.5%`** 向上（`400.09 → 434.18 tok/s`）を達成しました。

| ワークロード (`sparkDash`, `INT8 PagedRadix`) | 同時実行数 | Pure AR (`T=0.0`, E2E / Pure Dec) | バッチ `DFlash` (`T=0.0`, E2E / Pure Dec) | `E[τ]` (`T=0.0`) | バッチ `DFlash` (`T=0.7`, E2E / Pure Dec) | 平均 TTFT (AR / DFlash) | ロスレス / `C=1` パリティ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `37.78 / 37.96 tok/s` | **`321.24 / 345.64 tok/s`** | `12.75` | **`338.70 / 365.64 tok/s`** | `58.2 / 59.0 ms` | 100% (`1/1` / `1/1`) |
| **`structured_c16`** | **`C=4`** | `140.04 / 141.89 tok/s` | **`602.30 / 646.92 tok/s`** (`150.6/u`) | `12.75` | **`600.77 / 646.09 tok/s`** | `30.8 / 30.8 ms` | 100% (`4/4` / `4/4`) |
| **`structured_c16`** | **`C=8`** | `261.61 / 267.45 tok/s` | **`749.08 / 806.12 tok/s`** (`93.6/u`) | `12.67` | **`742.00 / 798.25 tok/s`** | `25.1 / 25.4 ms` | 100% (`8/8` / `8/8`) |
| **`structured_c16`** | **`C=16`** | **`412.49 / 424.85 tok/s`** (dec **`11.2×`**) | **`811.50 / 864.57 tok/s`** (`50.7/u`) | `12.95` | **`796.97 / 848.55 tok/s`** (`49.8/u`) | **`20.4 / 20.4 ms`** | 100% (**`16/16` / `16/16`**) |
| **`code_c16`** | **`C=1`** | `36.66 / 37.06` *(v0.8.0)* | **`250.95 / 267.75 tok/s`** | `9.81` | `202.16 / 218.61` *(v0.8.0)* | `67.6 ms` | 100% (`1/1`) |
| **`code_c16`** | **`C=4`** | `132.77 / 136.67` *(v0.8.0)* | **`366.31 / 391.50 tok/s`** (`91.6/u`) | `8.50` | `306.31 / 329.76` *(v0.8.0)* | `47.4 ms` | 100% (`4/4`) |
| **`code_c16`** | **`C=8`** | `238.65 / 249.85` *(v0.8.0)* | **`434.18 / 462.27 tok/s`** (`54.3/u`) | `8.00` | `376.88 / 406.92` *(v0.8.0)* | **`37.7 ms`** | 100% (`3/8`) |
| **`code_c16`** *(v0.8.0)* | **`C=16`** | `364.96 / 390.98 tok/s` (`10.5×`) | `367.74 / 394.72 tok/s` (`23.0/u`) | `6.73` | `360.86 / 386.83 tok/s` (`22.6/u`) | `48.7 / 49.1 ms` | 100% (`11/16` / `13/16`) |
| **`structured_c16` (`FP4-KV`, v0.8.0)** | **`C=8` / `C=16`** | — | **`538.43 / 576.14`** · **`554.27 / 594.04 tok/s`** | `12.52` / `12.40` | *(シングルストリーム FP4: `300.16` struct / `209.82` code)* | `32.8 / 32.4 ms` | 100% (`lossless=yes`) |

- **ロスレス性 & `structured_c16` パリティ**: 全実行で `lossless=yes` を確認済みであり、`structured_c16` では `C=1` と `100%` 完全一致パリティ（`16/16`）を達成しています。
- **`code_c16` (`C>=4`) に関する補足**: 軽微なトークン分岐差（`C=16` にて AR `11/16`、バッチ DFlash `13/16`）は、`M=1` GEMV とバッチ `M>=4` Tensor Core GEMM の間における FP32 加算順序の差異が、Greedy 選択の僅差タイに影響することによるものです。

---

## 2× RTX 3090 48GB (`TP=2`, PCIe 4.0 x16 Non-NVLink) 標準ベンチマーク

検証済みコンシューマー向けデュアル GPU ノード **`2× RTX 3090 48GB`**（`sm_86`、定格 **`350 W / 350 W`** TDP、Linux TCC、`GDDR 842–843 GB/s`、`PCIe 4.0 x16` `26.3–26.7 GB/s`、**`PHB` Non-P2P インターコネクト — NVLink なし**、使用可能 VRAM `23.07–23.10 GiB/GPU` / 計 `46.15–46.20 GiB`、計測前後ともスロットリングなし）上で **[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** + `DFlash-2` (`VTQ_T4`) を `--devices 0,1 --parallel tp --tp-link auto` で計測しました（**Best-of-3**、`--reps 3`、`--no-relax` 100% ロスレス、**`v0.8.1` & `v0.8.2`**）。

- **デフォルト 100% ロスレス・コレクティブ（`Link=PCIe-Host-DMA`、`Wire=3Tier-Host-F16`、`WoMode=replicated+AG1`）**: 実機 P2P 安全性を自動検証し（Non-P2P 環境での強制 `--tp-link p2p` は安全に拒否し、プローブ失敗時はピアアクセスをロールバック）、3 階層 CUDA Graph キャプチャ対応の `PCIe-Host-DMA` へ安全にフォールバックします。さらに Non-NVLink リンクでは `Wo`（`~0.44 GiB/GPU`）を複製配置することで全 52 層の 2 回目 `AllGather(n_embd/2)` 同期を撤廃し（**1 ステップあたりコレクティブ数を `156 → 104` に削減**、`attn_comm` を **`-53%`** 短縮）、マルチスロットサービング時には GPU 間ドラフター通信ゼロの **デュアル GPU データ並列 `DFlash-2` (`DP=2`)** を自動で有効化します。

### 1. Pure Prefill (`axd vx-prefill`, `4K / 16K / 32K`) & Non-P2P `TP=2` vs `PP=2` 直接比較

検証済み `350 W` `2× RTX 3090`（`PHB` Non-P2P、INT8 KV、Best-of-3）において、**`v0.8.2`** ではネイティブ INT4 Tensor Core プリフィル（`AXD_IMMA4_MODE=2`）と自動 `max_batch=4096` を導入し、NVLink 非搭載の `2× RTX 3090` で **`3,866.2 / 3,678.6 / 3,489.8 tok/s`**（`v0.8.1` 比 **`+10.6%–12.2%`**、`PP=2` 比 **`+60.2%–64.3%`**、`32K` 時点の維持率 `90.3%`）を達成しました。

| プロンプト長 (`axd vx-prefill`) | `PP=2` (`--parallel pp`, `v0.8.1`) | `v0.8.1` `TP=2` (`replicated+AG1`, INT8 TC) | **`v0.8.2` `TP=2` (INT4 TC + `max_batch=4096`)** | `v0.8.2` vs `v0.8.1` | **`v0.8.2 TP=2` vs `PP=2`** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `2,413.8 tok/s` (`1.70 s`) | `3,495.9 tok/s` (`1.17 s`) | **`3,866.2 tok/s`** (`1.06 s`) | **`+10.6%`** | **`+60.2%`** |
| **`16K`** (`16,384 tok`) | `2,269.0 tok/s` (`7.22 s`) | `3,287.5 tok/s` (`4.98 s`) | **`3,678.6 tok/s`** (`4.45 s`) | **`+11.9%`** | **`+62.1%`** |
| **`32K`** (`32,768 tok`) | `2,123.5 tok/s` (`15.43 s`) | `3,111.2 tok/s` (`10.53 s`) | **`3,489.8 tok/s`** (`9.39 s`) | **`+12.2%`** | **`+64.3%`** |

### 2. Pure AR (`M=1`, `TP=2` vs `PP=2`) & シングルストリーム・ロスレス `DFlash-2` (`M=16`, EN & KO, `20/20 lossless=yes`)

Non-P2P の `2× RTX 3090` において、**`TP=2 Host-DMA (replicated+AG1)` は全 `M=1` AR プロンプトで `PP=2` を `+37.5% ～ +42.9%` 上回り**（`60.88–62.82` vs `43.88–44.29 tok/s`、トークン完全一致）、シングルストリーム `DFlash-2` を **`579.16 / 609.14 tok/s` (EN)** および **`571.41 / 610.85 tok/s` (KO)** まで引き上げます。

| スイート & プロンプト | カテゴリ | 同一マシン **`PP=2`** (`T=0.0`) | **`2× 3090` `TP=2` (`T=0.0`, Best-of-3)** | `E[τ]` (`T=0.0`) | `TP` vs `PP` | **`2× 3090` `TP=2` (`T=0.7`, Best-of-3)** | `E[τ]` (`T=0.7`) | ロスレス |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sparkDash` EN — `structured_c1` (AR) | Pure AR (`M=1`) | `43.95 tok/s` | **`62.82 tok/s`** | `1.00` | **`+42.9%`** | — | — | 100% |
| `sparkDash` EN — `code_c1` / `prose_c1` (AR) | Pure AR (`M=1`) | `44.16 / 43.88` | **`61.64 / 62.35 tok/s`** | `1.00` | **`+39.6% / +42.1%`** | — | — | 100% |
| `sparkDash-KO` — `structured_c1` / `code_c1` (AR) | Pure AR (`M=1`) | `43.93 / 44.29` | **`62.00 / 60.88 tok/s`** | `1.00` | **`+41.1% / +37.5%`** | — | — | 100% |
| `sparkDash` EN — `structured_c1` | Structured (`DFlash-2`) | *(PP 非対応)* | **`579.16 tok/s`** | `15.94` | *TP 専用* | **`609.14 tok/s`** | `15.94` | 100% |
| `sparkDash` EN — `code_c1` | Code (`DFlash-2`) | *(PP 非対応)* | **`461.41 tok/s`** | `12.14` | *TP 専用* | **`553.58 tok/s`** | `14.50` | 100% |
| `sparkDash` EN — `prose_c1` | Prose (`DFlash-2`) | *(PP 非対応)* | **`161.18 tok/s`** | `3.92` | *TP 専用* | **`148.12 tok/s`** | `3.92` | 100% |
| `sparkDash` EN — `json_c1` | Free JSON (`DFlash-2`) | *(PP 非対応)* | **`296.80 tok/s`** | `7.97` | *TP 専用* | **`364.14 tok/s`** | `9.11` | 100% |
| `sparkDash` EN — `json_guided_c1` | JSON Schema (`valid`) | *(PP 非対応)* | **`306.64 tok/s`** | `7.97` | *TP 専用* | **`301.15 tok/s`** | `7.97` | 100% |
| `sparkDash-KO` — `structured_c1` | Structured (KO) | *(PP 非対応)* | **`571.41 tok/s`** | `15.94` | *TP 専用* | **`610.85 tok/s`** | `15.94` | 100% |
| `sparkDash-KO` — `code_c1` | Code (KO) | *(PP 非対応)* | **`418.57 tok/s`** | `11.09` | *TP 専用* | **`487.25 tok/s`** | `12.14` | 100% |
| `sparkDash-KO` — `prose_c1` | Prose (KO) | *(PP 非対応)* | **`129.30 tok/s`** | `3.19` | *TP 専用* | **`92.95 tok/s`** | `2.43` | 100% |
| `sparkDash-KO` — `json_c1` | Free JSON (KO) | *(PP 非対応)* | **`276.11 tok/s`** | `7.29` | *TP 専用* | **`432.71 tok/s`** | `11.09` | 100% |
| `sparkDash-KO` — `json_guided_c1` | JSON Schema (KO, `valid`) | *(PP 非対応)* | **`294.45 tok/s`** | `7.73` | *TP 専用* | **`361.51 tok/s`** | `9.44` | 100% |

### 3. マルチリクエスト Continuous Batching (`TP=2` vs `PP=2` Pure AR `C=1..32` & `DP=2 DFlash-2` `C=1..16`)

検証済み `350 W` `2× RTX 3090` 上で `axd bench-serve --devices 0,1 --ctx 4096 --reps 3 --verify-parity` により計測しました（Pure AR: `--max-slots 32 --concurrency 1,4,8,16,32 --max-tokens 128`、`DP=2 DFlash-2`: `--max-slots 16 --concurrency 1,4,8,16 --max-tokens 256`、空き VRAM `13.3–13.6 GiB/GPU`）。

| ワークロード (`sparkDash`) | 同時実行数 | 同一マシン **`PP=2`** AR (`T=0.0`, E2E / Dec) | **`2× 3090` `TP=2` Pure AR (`T=0.0`, E2E / Dec)** | `TP` vs `PP` AR | **`2× 3090` `DP=2 DFlash-2` (`T=0.0`, E2E / Dec)** | `E[τ]` (`T=0.0`) | **`2× 3090` `DP=2 DFlash-2` (`T=0.7`, E2E / Dec)** | ロスレス / パリティ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | **`C=1`** | `41.81 / 42.83 tok/s` | **`61.43 / 63.35 tok/s`** | **`+46.9% / +47.9%`** | **`510.82 / 604.45 tok/s`** | `15.94` | **`511.13 / 603.09 tok/s`** | 100% (`1/1`) |
| **`structured_c16`** | **`C=4`** | `145.08 / 151.03 tok/s` | **`207.42 / 225.19 tok/s`** | **`+43.0% / +49.1%`** | **`1,083.75 / 1,393.65 tok/s`** (`270.9/u`) | `15.94` | **`1,073.04 / 1,377.40 tok/s`** | 100% (`4/4`) |
| **`structured_c16`** | **`C=8`** | `251.84 / 266.82 tok/s` | **`356.82 / 414.31 tok/s`** | **`+41.7% / +55.3%`** | **`1,411.13 / 1,979.52 tok/s`** (`176.4/u`) | `15.94` | **`1,391.75 / 1,942.79 tok/s`** | 100% (`8/8`) |
| **`structured_c16`** | **`C=16`** | `396.68 / 431.43 tok/s` | **`580.40 / 750.30 tok/s`** | **`+46.3% / +73.9%`** | **`1,590.70 / 2,342.11 tok/s`** (`99.4/u`) | `15.94` | **`1,562.21 / 2,280.61 tok/s`** (`97.6/u`) | 100% (**`16/16`**) |
| **`structured_c16`** | **`C=32`** | `534.99 / 601.80 tok/s` (`TTFT 97.2 ms`) | **`845.62 / 1,262.64 tok/s`** (`TTFT 50.8 ms`) | **`+58.1% / 2.10×`** | — | `1.00` | — | 100% (**`16/16`**) |
| **`code_c16`** | **`C=1` / `C=4`** | — | — | — | **`420.26 / 486.11`** · **`737.32 / 894.02 tok/s`** | `12.75` / `10.74` | — | 100% (`1/1`, `3/4`) |
| **`code_c16`** | **`C=8` / `C=16`** | — | — | — | **`887.97 / 1,125.55`** · **`946.34 / 1,252.81 tok/s`** | `9.90` / `9.73` | — | 100% (`8/8`, `11/16`) |
| *オプトイン `AXD_TP2_WIRE_I8=1`* | **`C=16`** (`structured_c16`) | — | — | — | *`1,807.21 / 2,491.24 tok/s`* (`v0.8.2`, `113.0/u`, `TTFT 38.6 ms`; `v0.8.1`: `1,733.27 / 2,512.24`) | `15.94` | *(128 要素ブロック単位スケーリング INT8 PCIe コレクティブ)* | `16/16` (`opt-in`) |

> **`v0.8.2` `2× RTX 3090` `bench-serve` アップデート（全実行 `--max-tokens 256`、`TTFT -9% ~ -15%`）:**
> - **Pure AR（`structured_c16`、`max_tokens=256`）**: `C=1` `63.91 / 64.74` · `C=4` `220.83 / 229.51` · `C=8` `389.90 / 419.65` · `C=16` `667.57 / 756.00` · **`C=32` `1,032.59 E2E / 1,265.37 dec tok/s`**（`TTFT 46.4 ms`、**`parity=16/16`**）。
> - **バッチ `DP=2 DFlash-2`（`structured_c16`、デフォルト FP16 ワイヤ）**: `C=1` `523.11 / 603.79` · `C=4` `1,103.06 / 1,381.37` · `C=8` `1,405.77 / 1,920.36` · **`C=16` `1,607.38 E2E / 2,270.57 dec tok/s`**（`100.5/u`、`TTFT 46.1 ms`、**`parity=16/16`**）· `T=0.7` `C=16` **`1,579.44 / 2,215.91`**、シングルストリーム `DFlash-2` `20/20 lossless=yes`（`T=0.0` EN `575.75` / KO `568.96`、`T=0.7` `571.92 / 565.54`）。

- **実測に基づく Non-P2P `--parallel auto` ポリシー**: `TP=2 Host-DMA (replicated+AG1)` は**全ワークロードの 100%**で `PP=2` を上回るため（プリフィル `+45%`、`M=1` AR `+41%`、`C=32` E2E `+58%` / Pure Decode `2.10×`、TTFT `-47.7%`、さらに `DFlash-2` 独占対応）、`--parallel auto` は対称な Full-VRAM 2-GPU FITQ 1.0 ペアであれば P2P/NVLink 非搭載でも自動的に **`TP=2`** を選択します。**`PP`** へフォールバックするのは非対称 GPU（空き VRAM 比率 `<70%`）、Full-VRAM 超過、GGUF、または 3 GPU 以上（`>2`）の構成のみです。
- **デフォルト・ロスレスワイヤ方針**: `TP=2` はデフォルトで **`3Tier-F16`** を使用し、全実行で `lossless=yes` および **`structured_c16` での 100% 完全一致 `C=1` パリティ（`16/16`）** を達成しています（`code_c16` `C>=4` の軽微なパリティ差は、`M=1` GEMV とバッチ `M>=4` Tensor Core GEMM の FP32 加算順序差による Greedy 僅差タイに起因します）。`AXD_TP2_WIRE_I8=1`（`blk128` INT8 ワイヤ）は厳格にオプトインとしています。

### 4. GPU あたり VRAM 使用量とシャード済み KV 容量 (`axd plan --devices 0,1 --parallel tp`)

重み・KV ヘッド（`sharded-2x`）・LM Head を 24 GB GPU 2 基へシャーディングすることで、GPU あたりの実使用 VRAM は `16.41 GiB`（`1× 3090` @ `32K`）から **`9.05–9.42 GiB/GPU`** まで低下し、**`128K` コンテキスト**でも **GPU あたり `+13.65 ～ +14.02 GiB`（合計 `>27.3 GiB`）の空き VRAM** を確保できます。

| コンテキスト長 (`ctx`) | KV モード (`sharded-2x`) | GPU あたり KV VRAM | 通常の FP16 KV 比削減量 | GPU あたり合計 VRAM (`23.07 GiB`) | GPU あたり空き VRAM 余裕 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`32K`** (`32,768`, `1× 3090` 参考) | INT8 KV | `265.8 MiB` | `1.37 GiB` (`1.62 GiB` 比) | `16.41 / 23.07 GiB` | `+6.66 GiB` |
| **`32K`** (`32,768`, `2× 3090` `TP=2`) | INT8 / **FP4** | `132.9` / **`72.5 MiB`** | `1.50` / **`1.55 GiB`** | `9.11` / **`9.05 GiB`** | **`+13.96` / `+14.02 GiB`** |
| **`64K`** (`65,536`, `2× 3090` `TP=2`) | INT8 / **FP4** | `240.2` / **`131.0 MiB`** | `3.02` / **`3.12 GiB`** | `9.21` / **`9.11 GiB`** | **`+13.86` / `+13.96 GiB`** |
| **`128K`** (`131,072`, `2× 3090` `TP=2`) | INT8 / **FP4** | `454.7` / **`248.0 MiB`** | `6.06` / **`6.26 GiB`** | `9.42` / **`9.22 GiB`** | **`+13.65` / `+13.85 GiB`** |

---

## 2× RTX A6000 96GB (`TP=2`, NVLink 3.0 `NV4` `93 GB/s`) 標準ベンチマーク

検証済み **`2× NVIDIA RTX A6000 96GB NVLink`** ノード（`sm_86` GA102 — `2× RTX 3090 NVLink` と同一アーキテクチャおよび 2 ブリッジ `NV4` NVLink 3.0 インターコネクト、定格 **`300 W / 300 W`** TDP、`GDDR6 682 GB/s`、`PCIe 3.0 x16` `11.8–13.2 GB/s`、`NV4` `P2P_BIDIR_BW = 101.9 GB/s`、実機 Stage-2 プローブ **`92.2–93.2 GB/s`**、温度・電力スロットリングなし）上で **[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** + `DFlash-2` (`VTQ_T4`) を計測しました（**Best-of-3**、`--reps 3`、`--no-relax` 100% ロスレス、**`v0.8.1`**）。

- **3 階層 CUDA Graph キャプチャ対応 NVLink-P2P（`Link=NVLink-P2P(93 GB/s)`、`Wire=3Tier-P2P-F16`）**: 要素数に応じて `1-CTA Direct-Push`（`<= 16,384` 要素）、`Bounded-CTA <=32 Direct-Push`（`<= 524,288` 要素、デッドロックゼロ）、および `Graph-Capturable UVA D2D P2P DMA`（`> 524,288` 要素、`cudaMemcpyAsync(D2D)` + 1 スレッド VRAM フラグ）を自動選択します。NVLink 環境では `WoMode` が自動的に **`row-sharded+AG2`** へ切り替わり、`M=1` AR で `replicated+AG1` を `+2.2%` 上回り、`C=1..32` サービング全体で優位に立ちつつ GPU あたり `0.51 GiB` の VRAM を節約します。

### 1. 同一マシンスケーリング: `1× A6000` vs `2× PCIe 3.0 Host-DMA` vs `2× NVLink-P2P` (Prefill & Pure AR `C=1..32`)

| ワークロード (`Muse-Glimmer-30B 4.5bpw`, INT8 KV) | 同一マシン `1× A6000` | 同一マシン `2× Host-DMA` (`--tp-link host`) | **`2× NVLink-P2P` (`--tp-link auto`)** | `NVLink` vs `Host-DMA` | `NVLink` vs `1×` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure Prefill `4K`** (`vx-prefill`) | `2,302.2 tok/s` | `2,393.5 tok/s` | **`4,000.8 tok/s`** *(`cta=16`: **`4,073.7`**)* | **`+67.2%`** (`1.67×`) | **`1.74×–1.77×`** |
| **Pure Prefill `16K`** (`vx-prefill`) | `2,163.1 tok/s` | `2,323.0 tok/s` | **`3,799.0 tok/s`** *(`cta=16`: **`3,859.9`**)* | **`+63.5%`** (`1.64×`) | **`1.76×–1.78×`** |
| **Pure Prefill `32K`** (`vx-prefill`) | `2,012.9 tok/s` | `2,244.2 tok/s` | **`3,570.6 tok/s`** | **`+59.1%`** (`1.59×`) | **`1.77×`** |
| **Pure AR `M=1`** (`structured` / `code` / `prose`) | `37.87 / 37.80 / 37.78` | `53.43 / 52.64 / 53.16` | **`55.34 / 54.51 / 55.12 tok/s`** | **`+3.6%`** | **`1.46×`** |
| **`bench-serve` Pure AR `C=1`** (E2E / Dec) | `34.89 / 35.65` | `52.60 / 54.45` | **`55.54 / 56.78 tok/s`** (`1/1`) | **`+5.6%`** | **`1.59×`** |
| **`bench-serve` Pure AR `C=4`** (E2E / Dec) | `129.50 / 138.91` | `180.22 / 200.09` | **`198.19 / 212.02 tok/s`** (`4/4`) | **`+10.0%`** | **`1.53×`** |
| **`bench-serve` Pure AR `C=8`** (E2E / Dec) | `238.81 / 272.80` | `296.12 / 354.65` | **`359.61 / 409.42 tok/s`** (`8/8`) | **`+21.4%`** | **`1.51×`** |
| **`bench-serve` Pure AR `C=16`** (E2E / Dec) | `412.11 / 525.31` | `453.20 / 607.92` | **`616.45 / 778.07 tok/s`** (`16/16`) | **`+36.0%`** | **`1.50×`** |
| **`bench-serve` Pure AR `C=32`** (E2E / Dec) | `628.87 / 934.60` | `633.93 / 989.69` (`TTFT 73.6 ms`) | **`951.31 / 1,404.40 tok/s`** (`TTFT 44.1 ms`, `16/16`) | **`+50.1% / +41.9%`** | **`1.51×`** |

### 2. NVLink 上のシングルストリーム & バッチ `DP=2 DFlash-2` (`T=0.0` & `T=0.7`, 100% ロスレス, デフォルト FP16 ワイヤ)

| スイート / ワークロード (`sparkDash` EN & KO) | 同時実行数 / モード | 同一マシン `Host-DMA` (`T=0.0`, E2E / Dec) | **`2× A6000 NVLink-P2P` (`T=0.0`, Best-of-3)** | `E[τ]` (`T=0.0`) | **`2× A6000 NVLink-P2P` (`T=0.7`, Best-of-3)** | `E[τ]` (`T=0.7`) | `NVLink` vs `Host-DMA` / パリティ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`structured_c1` (EN / KO)** | `C=1` シングルストリーム | — | **`583.73`** / **`581.09 tok/s`** | `15.94` | **`625.84`** / **`623.74 tok/s`** | `15.94` | `lossless=yes` |
| **`code_c1` (EN / KO)** | `C=1` シングルストリーム | — | **`466.65`** / **`442.94 tok/s`** | `12.14` / `11.59` | **`567.02`** / **`489.52 tok/s`** | `14.50` / `12.14` | `lossless=yes` |
| **`prose_c1` (EN / KO)** | `C=1` シングルストリーム | — | **`158.85`** / **`121.68 tok/s`** | `4.32` / `3.31` | **`149.23`** / **`92.04 tok/s`** | `3.81` / `2.34` | `lossless=yes` |
| **`json_c1` (EN / KO)** | `C=1` Free JSON | — | **`282.19`** / **`287.36 tok/s`** | `7.50` / `7.73` | **`382.55`** / **`426.72 tok/s`** | `9.44` / `10.62` | `lossless=yes` |
| **`json_guided_c1` (EN / KO)** | `C=1` JSON Schema | — | **`285.11`** / **`320.71 tok/s`** | `7.29` / `8.23` | **`310.14`** / **`342.13 tok/s`** | `7.97` / `8.79` | `lossless=yes` |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=1`** (E2E / Dec) | `426.00 / 510.47 tok/s` | **`542.54 / 630.62 tok/s`** | `15.94` | **`534.07 / 620.34 tok/s`** | `15.94` | **`+27.4%`** (`1/1`) |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=4`** (E2E / Dec) | `868.19 / 1,156.40 tok/s` | **`1,259.14 / 1,610.64 tok/s`** (`314.8/u`) | `15.94` | **`1,225.31 / 1,562.88 tok/s`** | `15.94` | **`+45.0%`** (`4/4`) |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=8`** (E2E / Dec) | `1,030.18 / 1,461.41 tok/s` | **`1,655.87 / 2,318.14 tok/s`** (`207.0/u`) | `15.94` | **`1,619.17 / 2,250.22 tok/s`** | `15.94` | **`+60.7%`** (`8/8`) |
| **`structured_c16`** (`DP=2 DFlash-2`) | **`C=16`** (E2E / Dec) | `1,203.65 / 1,825.45 tok/s` (`TTFT 72.2 ms`) | **`1,852.48 / 2,699.60 tok/s`** (`115.8/u`, `TTFT 42.9 ms`) | `15.94` | **`1,813.08 / 2,621.55 tok/s`** (`113.3/u`) | `15.94` | **`+53.9%`** (**`16/16`**) |
| **`code_c16`** (`DP=2 DFlash-2`) | **`C=1` / `C=4`** | — | **`442.25 / 504.26`** · **`872.15 / 1,063.29 tok/s`** | `12.75` / `10.97` | — | — | 100% (`1/1`, `4/4`) |
| **`code_c16`** (`DP=2 DFlash-2`) | **`C=8` / `C=16`** | — | **`1,051.68 / 1,337.01`** · **`1,091.73 / 1,434.14 tok/s`** (`TTFT 50.4 ms`) | `10.30` / `9.75` | — | — | 100% (`7/8`, `11/16`) |

---

## RTX 3060 12GB (`sm_86`) 標準ベンチマーク

<p align="center">
  <img src="docs/bench_sm86_rtx3060.png" alt="AmpereXceed-Dense RTX 3060 12GB ベンチマーク" width="760" />
</p>

ローカル実機上で標準の **`sparkDash` EN** および **`sparkDash-KO`** スイートを用いて計測しました（**Best-of-3**、`--reps 3`、`--no-relax` 100% ロスレス）。

- **コンテキスト設定**: デコードは `--ctx 8192`、`4K / 16K / 32K` の Pure Prefill は `--ctx 32832`。
- **計測環境**: RTX 3060 12GB（`sm_86`、28 SM、GDDR6 約 325 GB/s、PCIe 3.0 x16 約 13.16 GB/s、Windows WDDM）+ Threadripper 2970WX（24C/48T、4 NUMA ノード、DDR4）。
- **ターゲットモデル**: `Muse-Glimmer-1.5-30B`（`27.85B` Dense、`52L`、`H=6656`、`FFN=19968`）+ VRAM 常駐 `DFlash-2`（`5L`、`B=16`、`1.23 GiB`）。
  - **公式 `FITQ 1.0` (`.fitq`)**: `11.09 GiB`（実効 `3.42 bpw`、`Attn=t3p5/t4/t5`、`FFN=t2p5/t3/t3p5`、`Head=plain8`、`Embed=int8row`）。
  - **`FITQ-128` (`.gguf`)**: `12.10 GiB`（実効 `3.73 bpw`、`Attn=FITQ_T4`、`FFN=FITQ_T3P5`）。

### 1. Pure AR デコード (`M=1`, `--drafter none`, `T=0.0`, 100% ロスレス)

| 構成 | フォーマット & ビット幅 | FFN 3-Way 配置 (`VRAM / DMA / CPU`) | スループット (Best-of-3) | ベースライン比高速化 |
| :--- | :--- | :--- | ---: | ---: |
| ベースライン `v0.5.0` | `.gguf` (`3.73 bpw`) | ハイブリッドオフロード (`v0.5.0`) | `5.89 tok/s` | `1.00×` |
| 最適化済み `FITQ-128` | `.gguf` (`3.73 bpw`) | `73.9%` / `11.4%` / `14.8%` | `9.16 tok/s` | `1.56×` |
| **公式 `FITQ 1.0`** | **`.fitq` (`3.42 bpw`)** | `88.8%` / `6.4%` / `4.8%` | **`11.39 tok/s`** | **`1.93×`** (`.gguf` 比 `+24.3%`) |
| **公式 `FITQ 1.0` (ピーク, `v0.6`)** | **`.fitq` (`3.42 bpw`)** | `91.2%` / `5.1%` / `3.7%` | **`12.72 tok/s`** | **`2.16×`** |
| **公式 `FITQ 1.0` (`v0.8.2`, `code_c1`)** | **`.fitq` (`3.42 bpw`)** | `88.7%` / `8.1%` / `3.2%` | **`14.33 tok/s`** | **`2.43×`** (`lossless=yes`) |

### 2. DFlash-2 投機的デコード — `sparkDash` EN (`T=0.0`, `--no-relax`, 100% ロスレス)

- `DFlash-2`（`1.23 GiB`）を VRAM 常駐させた状態で、`.fitq`（`3.42 bpw`）は FFN の **`64.8%`** を Static VRAM に保持します（DMA `28.6%` / CPU `6.6%`、CPU 使用量 `0.43 GiB`）。
- `.gguf`（VRAM `53.6–56.2%`、CPU `1.33–1.64 GiB`）と比較して、`.fitq` は全ワークロードで **`+10.1%` ～ `+19.1%`** 高速です。

| プロンプト (`sparkDash` EN) | カテゴリ | ベースライン `v0.5.0` | 最適化済み `.gguf` (`3.73 bpw`) | 公式 `.fitq` (`3.42 bpw`) | ロスレス | ベース / `.gguf` 比 |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| `structured_c1` (`1→200`) | Structured | `31.32 tok/s` | `67.75` (`E[τ]=15.88`) | **`80.68 tok/s`** (`15.94`) | 100% | **`2.58×`** / **`+19.1%`** |
| `code_c1` (`binary_search`) | Code | `28.36 tok/s` | `60.76` (`E[τ]=14.50`) | **`66.87 tok/s`** (`14.17`) | 100% | **`2.36×`** / **`+10.1%`** |
| `prose_c1` (`hash-map`) | Prose | `9.99 tok/s` | `18.16` (`E[τ]=4.70`) | **`21.63 tok/s`** (`4.40`) | 100% | **`2.17×`** / **`+19.1%`** |
| `json_c1` | Free JSON | `17.29 tok/s` | `29.78` (`E[τ]=8.47`) | **`33.39 tok/s`** (`7.50`) | 100% | **`1.93×`** / **`+12.1%`** |
| `json_guided_c1` | JSON Schema | `18.20 tok/s` | `34.41` (`E[τ]=8.47`, valid) | **`40.30 tok/s`** (`8.23`, valid) | 100% | **`2.21×`** / **`+17.1%`** |

### 3. DFlash-2 投機的デコード — `sparkDash-KO` (`T=0.0`, `--no-relax`, 100% ロスレス)

| プロンプト (`sparkDash-KO`) | カテゴリ | 最適化済み `.gguf` (`3.73 bpw`) | 公式 `.fitq` (`3.42 bpw`) | ロスレス | `.fitq` vs `.gguf` |
| :--- | :--- | ---: | ---: | :---: | ---: |
| `structured_c1` | Structured (KO) | `56.85` (`E[τ]=15.94`) | **`78.76 tok/s`** (`15.94`) | 100% | **`+38.5%`** |
| `code_c1` | Code (KO) | `51.49` (`E[τ]=14.50`) | **`59.43 tok/s`** (`12.75`) | 100% | **`+15.4%`** |
| `prose_c1` | Prose (KO) | `9.28` (`E[τ]=2.68`) | **`14.66 tok/s`** (`2.97`) | 100% | **`+58.0%`** |
| `json_c1` | Free JSON (KO) | `23.74` (`E[τ]=8.79`) | **`33.73 tok/s`** (`7.73`) | 100% | **`+42.1%`** |
| `json_guided_c1` | JSON Schema (KO) | `32.30` (`E[τ]=8.50`, valid) | **`51.90 tok/s`** (`10.62`, valid) | 100% | **`+60.7%`** |

### 4. DFlash-2 サンプリング (`T=0.7`, 不偏マルチブランチ SpecInfer, 100% ロスレス)

| スイート & プロンプト | 温度 | スループット (Best-of-3, `.fitq`) | 平均受容トークン `E[τ]` | 出力分布 |
| :--- | :---: | ---: | ---: | :---: |
| `sparkDash` EN — `code_c1` | `T=0.7` | **`68.70 tok/s`** | `14.50` | 100% 不偏 |
| `sparkDash` EN — `prose_c1` | `T=0.7` | **`19.68 tok/s`** | `3.92` | 100% 不偏 |
| `sparkDash-KO` — `code_c1` | `T=0.7` | **`65.92 tok/s`** | `14.50` | 100% 不偏 |
| `sparkDash-KO` — `prose_c1` | `T=0.7` | **`14.27 tok/s`** | `2.77` | 100% 不偏 |

### 5. レイヤー優先スーパーチャンク Pure Prefill (`--drafter none`, `4K / 16K / 32K`, `v0.8.2` ネイティブ INT4 TC)

- TTFT から分離した Pure Prefill 計測（`--prefill-only`、`--ctx 32832`、Best-of-3、デフォルト `AXD_IMMA4_MODE=2`）において、**`v0.8.2`** ネイティブ INT4 Tensor Core（`axd kcheck` RTX 3060: FITQ 1.0 `t3p5 GU` `82.5 TOP/s` `1.46×`、FITQ-128 `T4 GU` `59.4 TOP/s` `1.56×`）は 12 GB VRAM 内で `.fitq` プリフィルを **`1,071.1 / 970.7 / 877.8 tok/s`**（`2.00× / 1.95× / 1.88×`）へと**倍増**させます。
- さらに高比率オフロード構成の **`Gemma 4 31B`**（`3.84 bpw`、FFN の 61.4% を PCIe 3.0 + CPU AVX2 へオフロード、デフォルト WDDM マージン `640 MiB`）でも、4K プリフィルを `460.3`（INT8）から **`661.7 tok/s`**（`6.19 s`、**`+43.8%`**、WDDM コミット安全）へ引き上げます。

| プロンプト長 (`Muse-Glimmer 30B`) | ベースライン `v0.5.0` | `v0.8.1` `.gguf` (`3.73 bpw`, INT8) | `v0.8.1` `.fitq` (`3.42 bpw`, INT8) | **`v0.8.2` `.fitq` (`3.42 bpw`, INT4 TC, `86.7%` VRAM)** | `v0.8.1` `.fitq` 比高速化 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`4K`** (`4,096 tok`) | `420.6 tok/s` | `598.8 tok/s` (`6.84 s`) | `534.6 tok/s` (`7.66 s`) | **`1,071.1 tok/s`** (`3.82 s`) | **`2.00×`** |
| **`16K`** (`16,384 tok`) | — | `548.1 tok/s` (`29.89 s`) | `498.5 tok/s` (`32.87 s`) | **`970.7 tok/s`** (`16.88 s`) | **`1.95×`** |
| **`32K`** (`32,768 tok`) | — | `500.7 tok/s` (`65.44 s`) | `467.0 tok/s` (`70.17 s`) | **`877.8 tok/s`** (`37.33 s`, 維持率 `82.0%`) | **`1.88×`** |
| *`Gemma 4 31B` `4K` (61.4% オフロード)* | — | — | `460.3 tok/s` (INT8 TC) | **`661.7 tok/s`** (`6.19 s`, `38.6%` VRAM) | **`+43.8%`** |

---

## コアアーキテクチャと Ampere 最適化

### 1. デュアルネイティブ FITQ エンジン & Ampere Tensor Core

- **公式 `FITQ 1.0` (`.fitq`)**:
  - Hessian キャリブレーション済みコンテナ向けダイレクトローダー（`t2..t6`、`plain8` LM Head、`int8row` Embed、`exact` Vision）。
  - `lcm(rot_out, rot_in)` 境界に沿ったビット完全一致の水平 FFN スライシング。
- **`FITQ-128` (`.gguf`)**: キャリブレーション不要の Hadamard-128 トレリス（`FITQ_T2..T5`）、コアレス化 `FITQ-SP8` スーパータイル、および GPU 量子化ツール（`axd quantize`）。
- **Ampere `sm_86` / `sm_80` GEMM & LM-Head カーネル**:
  - `128×128` / `128×64` / `128×16` `cp.async`（`wait_group 1` オーバーラップ）+ `ldmatrix.x4` + 融合 `inv_rot128` INT8 IMMA（`m16n8k32.u8.s8`）とウェーブテール Split-K（`K>=4096`）。
  - **永続 `R=2..32` & `128×128` `R>=33` `plain8` IMMA 融合 LM-Argmax**: `d_logits` グローバル DRAM 転送 `0`（Gemma 4 `K=5376` で **ピークメモリ帯域の 92.6%** を達成）。
  - **ネイティブ `VTQ_T4` IMMA**: 4 KiB 符号焼き込み SMEM LUT を備えた `k_vtq_qp_imma_sm86`。
- **マルチモデル共通 ゼロ SMEM エピローグ / Norm / GLU 融合**:
  - 融合層および混合コード `Q/K/V` 層を跨ぐ 0-SMEM `postnorm_res_rmsnorm_rot{256,512}_a8`。
  - Muse-Glimmer 52L および Gemma 4 31B 60L（`K=5376`）/ 12B（`K=3840`）において 1 ステップあたり 103–120+ 回のカーネル起動と残差 DRAM パスを削減。
  - **ゼロ SMEM / ゼロスピル 2 パス `GLU+FWHT-512+A8`**: 最大 `K=32768` まで対応（Gemma 4 31B `21504`、Qwen3-32B `25600`、Llama-3.3-70B `28672`）。
  - **汎用ゼロ SMEM `SplitKV-Combine+FWHT-{256,512,4096}+A8`**（`D=128/256/512`、`K<=8192`）。
- **Ampere フルレート Tensor Core FlashAttention（`head_dim=128 / 256 / 512`、KV-INT8 / FP16 / FP4）**:
  - **Prefill**: XOR スウィズル適用 `k_flash_prefill_m16n8k16_d{128,256,512}_sm86`（Gemma 4 `D=256/512` で **`4.5×–7.9×`** 高速化）。
  - **Decode & Continuous Batching（`C=1..32`）**: 統合 Split-KV Decode/SpecDecode `k_flash_tc_spec_batch_d{256,512}_sm86`（Gemma 4 `D=256/512` で **`3.1×–5.1×`** 高速化）。
  - **Gemma 4 & FP4-KV**: ゼロ SMEM `k_qkv_prep_gemma4_d{256,512_keqv}_fast` およびレジスタ固定 4-bit FP4-KV（`D=128/256/512`）。

### 2. 高効率 3-Way ハイブリッドオフロード & スーパーチャンクプリフィル

- **3-Way オーバーラップ**: WDDM フラッシュレスのマップド INT8 D2H + スピンドアベル同期を用いた `Static VRAM || Depth-2 Async PCIe H2D DMA || Multi-NUMA AVX2 CPU` 同時実行。
- **事前展開ゼロデコード `u8` AVX2 プール**: `.fitq` 向け 22P コンボイフリー Work-Stealing プール（重み読み込み `1.0×`）および `.gguf` 向け静的 24P NUMA ストライププール。
- **物理 NVML WDDM ガード**: 真の物理 `nvml_free`（マージン `320 MiB`）を読み取り、WDDM ページングを防止します。
- **スーパーチャンクプリフィル**: `4,096` トークンのスーパーチャンク（`micro=256`）単位で PCIe H2D 転送コストを償却します。

### 3. `v0.7.0` 商用サービングエンジン・マルチ GPU・LoRA・PLE・堅牢化

- **Continuous Batching & 動的 Paged Radix KV (`v0.7.0`)**:
  - **`ContinuousBatchScheduler`**: `C=1..32` Pure AR および `C=1..16` **100% ロスレス バッチ `DFlash-2`**（Greedy + GPU SpecInfer Theorem 3.1 `T>0`）。
  - **スケジューリング & キャンセル**: チャンク化プリフィルインターリービング（`--prefill-chunk`）およびクライアント切断時の即時キャンセル（待機中・実行中スロット双方に対応）。
  - **動的 Paged Radix KV**: 自動 LRU エビクションと SWA ブロックトリミングを備えた `kKvBlockSize=16` ゼロコピー Radix プレフィックス共有（`--paged-kv-tokens`）。
  - **4-Bit `FP4-KV` (`--kv-mode fp4`)**: `NVFP4-E2M1 + FWHT-32` KV キャッシュ（INT8 比 VRAM `-45.5%`、レジスタ固定 `head_dim=128` カーネル）。
- **マルチ GPU & ランタイム LoRA**:
  - **マルチ GPU パイプライン並列 (`--devices 0,1,...`)**: ビット完全一致ストリーミング（`max_logit_diff=0.00e+00`、`emb_cos=1.0000000`）を備えた VRAM 比例レイヤーシャーディング。
  - **ランタイム LoRA (`--lora <adapter.gguf>[:scale]`)**: Attention（`Q/K/V/O`）および FFN（`Gate/Up/Down`）向け GPU `launch_lora_add`、Windows ドライブレター安全な CLI パース、マルチシャード分割 GGUF 対応。
- **Gemma 4 フルマルチモーダル・ネイティブ Chat/Thinking/Tools・全 30 種 GGML コーデック**:
  - **ネイティブ Gemma 4 27L Vision エンコーダ**: `--mmproj`、`--vision-tokens 70..1120`、`tools/fitq128/convert_hf_gemma4_mmproj.py`。
    - 2D 軸方向 RoPE（`head_dim=72`）、3×3 空間プーリング、スケールなし RMS プロジェクション。
    - **画像内双方向 SWA FlashPrefill**（`d_vision_block_id`）: `>1K` SWA ウィンドウ境界、マルチ GPU パイプラインステージ跨ぎ、およびチャンク境界の整合性を維持します。
  - **公式 Gemma 4 チャットテンプレート・Thinking・ネイティブ Tool Calling**:
    - `<|think|>`、`<|channel>thought\n...<channel|>`、`<|tool>declaration:...<tool|>`、および再帰下降 `<|tool_call>call:...<tool_call|>` パースに対応。
    - 同一ターン内エージェントループでの KV プレフィックス保持、リーク率 `0%` の `Gemma4OutputStreamParser`、およびデフォルト `max_tokens=4096`（`AXD_DEFAULT_MAX_TOKENS`）。
  - **`M=32` ワイド SpecTree & DFlash v1/v2**:
    - 最大 32 ノードのマルチブランチ投機ツリー（`--spec-m 32`）、ロスレス `T>0` 不偏動的ツリービルダー、および `--spec-m 1` 時のドラフター読み込みバイパス。
    - `DFlash-2`（トリリニアセレクタ + `propose_chained_continuation`）および `DFlash v1`（`k_dflash1_build_proposal`）の双方に対応。
  - **全 30 種類の GGML GGUF フォーマット — 標準 28 種 + `MXFP4` + `GGML_NVFP4`（ホスト + Ampere `sm_86`/`sm_80` GPU）**:
    - 対応フォーマット（`axd kcheck` で `30/30` 検証済み）: `F32, F16, BF16, Q4_0..Q8_1, Q1_0, Q2_0, Q2_K..Q8_K, IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4`。
    - カーネル: L2 ストリーミング Warp-per-Row GEMV（`M=1..15`）、cuBLAS Tensor Core FP16 ストリッププリフィル（`M>=16`）、ODR 競合のない事前アップロード GPU IQ LUT。
    - モデル & RoPE: Gemma 4 `E2B`/`E4B` PLE（`ple_dim`）、`rope_freqs.weight`、Gemma 3/4 SWA RoPE 分離、LayerNorm + GELU + バイアス + YaRN/LongRoPE。
- **商用 OpenAI HTTP/1.1 サーバー (`axd serve`) & ターミナル REPL (`axd chat`)**:
  - **Keep-Alive & ストリーミング**: 永続 HTTP/1.1 Keep-Alive（チャンク化 Keep-Alive SSE 含む）および並列 `n > 1` 候補生成。
  - **Logprobs & Completions**: GPU `logprobs`/`top_logprobs`（`0..20`）、および `/v1/completions` の複数プロンプト配列・トークン ID 配列対応。
  - **エンドポイント**: `POST /tokenize`、`POST /detokenize`、`GET /slots`、`GET /metrics`（Prometheus）、`POST /v1/embeddings`（単一・バッチ、L2 正規化、float/base64）。
  - **ツール & 推論出力**: JSON Schema 制約付きツール引数生成（強制呼び出し）、`tools` + `response_format` 共存、Muse-Glimmer 1.5 `<atem:function_calls>` およびリーク率 `0%` の `reasoning_content` 分離。
  - **リモート Vision & インタフェース**: リモート HTTP/HTTPS 画像 URL（`--allow-remote-images`、WinHTTP / シェルレス `execvp("curl")`）、組み込み Web UI、対話型 `axd chat` REPL。
- **プラットフォーム互換性 & 堅牢化**:
  - **CUDA & Windows**: CUDA 12.x/13.x（`cublasLt`/`cublas`、`cudaMemAdvise` v2 ABI）、Windows UTF-8 CLI（`utf8.manifest` + `CommandLineToArgvW`）、WDDM 単一控除プランナー（`--vram-margin-mb`）。
  - **正確性 & トークナイズ**: `DFlash-2` セレクタ `__syncthreads()` レース修正、`O(N log N)` BPE + RFC 3629 `StreamDecoder`、および厳格なロスレスデフォルト（`--relax 0.0`）。

### 4. `v0.8.0 / v0.8.1` ネイティブデュアル GPU テンソル並列 (`TP=2`) & `DP=2` 投機的デコード
- **`Fitq1Tp2Backend` & `DualRankExecutor`**: 回転境界整合水平 FFN スライシング（`lcm(rot_out, rot_in)`）、`sharded-2x` KV ヘッド、リンク適応型 `WoMode`（PCIe/Host-DMA でコレクティブを `156 → 104`/step に削減する **`replicated+AG1`** vs NVLink で `Wo` 読み込み 50% と `0.51 GiB/GPU` を節約する **`row-sharded+AG2`**）、および分散語彙シャード LM Head（正確な分散 argmax + オンライン LSE `T>0` SpecInfer サンプリング）を備えたロックフリーデュアルワーカー Rank 実行器（`--devices 0,1 --parallel tp`）。
- **堅牢化 2 段階実機 P2P 安全性ゲート & 3 階層 CUDA Graph キャプチャ対応コレクティブ（`--tp-link auto|p2p|host`）**:
  - **実機 2 段階 P2P プローブ + 自動ロールバック**: `cudaDeviceCanAccessPeer` 確認後、実機 Stage 1A（`1-CTA`）、Stage 1B（`<=16-CTA` AllReduce & AllGather）、Stage 2（`8 MiB` 双方向 UVA `cudaMemcpyAsync(D2D)` + ビット完全一致検証 + `>= 6 GB/s` 下限）を検証します。失敗時は `cudaDeviceDisablePeerAccess` を確実にロールバックし、`--tp-link auto` では Host-DMA へフォールバック、`--tp-link p2p` では安全にエラー終了します。
  - **3 階層 Direct-Push P2P（`NVLink-P2P` & `PCIe-P2P`）**: Tier 1 `1-CTA Direct-Push`（`<= 16K` 要素）、Tier 2 デッドロックフリー `Bounded-CTA`（PCIe `<=16` / NVLink `<=32`、厳格に `<= min_sm_count`）、および Tier 3 **CUDA Graph キャプチャ対応 UVA `cudaMemcpyAsync(D2D)`**（PCIe `> 128K` / NVLink `> 512K`、4 スロットピア RX + 1 スレッド VRAM フラグ、ホスト同期ゼロ、`cudaStreamBeginCapture` 安全）。
  - **Non-P2P `PHB`/`NODE`/`SYS` トポロジ向けゼロホスト同期 `PCIe-Host-DMA`**: Tier 1 `1-CTA LL128`（`<= 28,672` 要素）、Tier 2 `4-Slot Hardware Copy Engine Host-DMA`、および Tier 3 `Full-Duplex 2-Stream Pipelined DMA`（`Pipe2`/`Pipe4`）。オプトイン `AXD_TP2_WIRE_I8=1`（`blk128` INT8 ワイヤ）対応。
- **デュアル GPU データ並列 `DFlash-2` (`DP=2`) & `PP` (`max_slots=1`) 修正**: バッチ投機ドラフト生成を各 GPU のローカル Rank Tap バッファから直接 GPU `(0, 1)` へ 50/50 自動分散し、GPU 間ドラフター通信をゼロにします。併せて `PipelineEngineBackend`（`--parallel pp`）の `max_slots=1` バッチ記述子確保・コミット経路を `Fitq1EngineBackend` と `GgufEngineBackend` の双方で統一修正しました。

### 5. `v0.8.2` ネイティブ Ampere `sm_86` / `sm_80` INT4 Tensor Core (`m16n8k64.s4.s4`) プリフィルエンジン

- **デュアルバックエンド `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` カーネル**:
  - **公式 `FITQ 1.0` (`.fitq`)**: レジスタスピルゼロの `64×256×128` + `128×128×128` `s4×s4` Tensor Core カーネル、スピルゼロ `m5_fitq1_pack_i8_to_s4_row_kernel`、および単一 `IMAD`（`0x04AB04ABu`）による `T3P5` アンパック（RTX 3090 で `245.0 TOP/s` / RTX 3060 で `82.5 TOP/s`）。
  - **`FITQ-128` (`.gguf`)**: `64×128` & 16-LDSM 2 パス `64×256`（`FITQ_T3P5` スピル `0 B`）、ハーフワープ `k_pack_fitq_act128_to_s4`（`REG:30 STACK:0`）、コアレス `STG.128` エピローグ、および並列 `FMUL(as*sc) || I2F -> FFMA`（RTX 3090 で `158.3 TOP/s` / RTX 3060 で `59.4 TOP/s`）。
- **82-SM `2 CTAs/SM` ウェーブテール Split-K & ストリーム所有・空き容量ゲート付きスクラッチ**: `wave_sz = 2 * sms` 設定により細長い `N` の `W_down` ウェーブテールを解消（`FITQ_T4 DN` が `+19.7%` 向上し `128.2 TOP/s`）。エンジン初期化時に `(device, stream)` 単位で事前確保したピン留め IMMA4 + 空き容量ゲート付き Split-K スクラッチ（FITQ 1.0 `42 MiB` / FITQ-128 `52 MiB`）をストリーム順序付き `cudaMemsetAsync`、CUDA Graph キャプチャ安全、および終了時の明示的解放で管理します。
- **厳格なプリフィル専用ゲーティング（`AXD_IMMA4_MODE=0|1|2`、デフォルト `2`）**: `allow_attn_imma4`（`Fitq1EngineBackend` / `Fitq1Tp2Backend`）と `cur_prefill_imma4` `ScopedFlag`（`HybridEngine`）により INT4 の適用をプリフィルチャンク（`M >= 65`）に厳格に限定し、シングル・バッチデコード、DFlash 検証、および 5 層 DFlash ドラフターは正確な INT8 を維持します（`parity=16/16`、`lossless=yes`）。
- **自動 `max_batch=4096` Full-VRAM 昇格 & Windows WDDM コミットガード**: 全モデルファミリーでシングルスロット Full-VRAM の `max_batch_` を最大 `4096` へ自動昇格させ（SWA リング余裕 & VRAM ガード付き）、`4K–32K` プリフィルの重み読み込みコストを償却します。また Windows WDDM では `commit_avail` により `unpack_u8_budget` をクランプし（`dense_planner.cpp` + 両エンジン）、マルチプロセス負荷下での仮想コミット OOM を防止します。

---

## ハードウェアプローブとオフロードプランナー

```bash
# ローカル Ampere GPU の GDDR6/HBM2e、PCIe H2D/D2H、および NUMA ノード別 AVX2 RAM 帯域を計測
./build-cuda/axd probe

# 任意の sm_86 / sm_80 カードに対する正確な 3-Way ハイブリッドオフロード分割とルーフライン見積りを確認
./build-cuda/axd plan --preset muse-glimmer-30b --card all-sm86 --ctx 8192
```

---

## ライセンス

MIT ライセンス — 詳細は [LICENSE](LICENSE) を参照してください。
