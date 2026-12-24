# Changelog

All notable changes to **AmpereXceed-Dense** (NVIDIA Ampere (`sm_80` A100 & `sm_86` RTX 3060/3080/3090)) are documented in this file.

---

## [1.0.0] - 2026-12-24 — Ecosystem Convergence Release (AmpereXceed-Dense · SSOT Sync)

### English

- Lean standalone export from **CUDAXceed v1.0.0 SSOT** (`175` total files, **zero MoE dead weight**, standalone `CMakeLists.txt` v1.0.0 + unified GitHub Actions CI + `audit_ptxas_spills.py` zero-spill gate).
- Preserves all Ampere strengths (**Native INT4 TC prefill**, **82-SM Split-K**, `fitq1_tp2_backend.cu` 3-tier Host-DMA + `DP=2 DFlash-2` + UVA-D2D graphs, auto `max_batch`, WDDM commit guard, unified `vx::KvInvalidatedError`).
- Absorbs cross-repo Dense v1.0.0 upgrades (**TP=2/TP=4 Extreme Collectives**, **Split-K Flash-Decoding**, **Pipeline Parallelism `pp_engine.cu`**, `kv_page_pool`, `gguf_writer`, `lora_adapter`, **Hyper-W3** policies, RAII `ScopedStreamCapture`, and unified 3-language WebUI).
- Verified on Linux GCC 13.3 `-Werror` (**4/4 CTest PASS**, 0 warnings). Pre-release low-VRAM & high-VRAM Vast.ai physical benchmarks are scheduled before tagging `v1.0.0`.

### 한국어

- **CUDAXceed v1.0.0 SSOT**에서 MoE 데드웨이트 없이 경량 독립 추출(`175` 파일, 독립 `CMakeLists.txt` v1.0.0 + 통합 GitHub Actions CI + `audit_ptxas_spills.py` zero-spill 게이트)했습니다.
- 기존 Ampere 강점(**네이티브 INT4 TC 프리필**, **82-SM Split-K**, `fitq1_tp2_backend.cu` 3-tier Host-DMA + `DP=2 DFlash-2` + UVA-D2D 그래프, 자동 `max_batch`, WDDM 커밋 가드, 통합 `vx::KvInvalidatedError`)을 100% 보존했습니다.
- 생태계 통합 Dense v1.0.0 업그레이드(**TP=2/TP=4 Extreme Collectives**, **Split-K Flash-Decoding**, **Pipeline Parallelism `pp_engine.cu`**, `kv_page_pool`, `gguf_writer`, `lora_adapter`, **Hyper-W3** 정책, RAII `ScopedStreamCapture`, 통합 3개국어 WebUI)를 반영했습니다.
- Linux GCC 13.3 `-Werror` **4/4 CTest PASS**(경고 0건)를 통과했으며, 정식 `v1.0.0` 태그·배포 전 저용량/고용량 Vast.ai 실측 벤치마크를 진행할 예정입니다.

---

