# AmpereXceed-Dense (`axd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

**AmpereXceed-Dense (`axd`)**는 **NVIDIA Ampere (`sm_86` GeForce RTX 30시리즈 / A4000–A6000 및 `sm_80` A100 / CMP 170HX)** 전용으로 설계된 네이티브 C++20 / CUDA 추론 엔진입니다. **Muse-Glimmer-1.5-30B** 및 범용 Dense LLM/VLM(`FITQ 1.0` `.fitq` 및 `FITQ-128` `.gguf`)을 저용량 VRAM 환경에서도 **극한 3-Way 하이브리드 오프로딩(`Static VRAM || Async PCIe H2D DMA || Multi-NUMA AVX2 CPU`)**과 풀-VRAM으로 구동합니다.

## 핵심 아키텍처

- **FITQ 1.0 (`.fitq`) + FITQ-128 (`.gguf`) 듀얼 네이티브 지원**:
  - **FITQ 1.0 (`.fitq`)**: Hessian 캘리브레이션 혼합 정밀도(`t2..t6`, `plain8`, `int8row`, `exact` 비전) 컨테이너 직독 및 회전 경계(`lcm(rot_out, rot_in)`) 기반 비트-일치 3-Way FFN 가로 분할.
  - **FITQ-128 (`.gguf`)**: 무캘리브레이션 Hadamard-128 트렐리스(`FITQ_T2..T5`), 코얼레싱 `FITQ-SP` 슈퍼타일 및 `sm_86` 풀레이트 INT8 Tensor Core `mma.m16n8k32` (`IMMA`) 가속.
- **극한 3-Way 오프로딩 파이프라인**:
  - 레이어 내 **Static VRAM || 비동기 PCIe DMA || 멀티-NUMA AVX2** 동시 실행 및 Zero-WDDM-Flush Mapped Spin 동기화.
  - **Layer-First Super-Chunk 오프로드 프리필**로 PCIe 전송량을 대폭 상각하고 `sm_86` INT8 IMMA 연산 뒤에 은닉.
  - VRAM 상주 **`DFlash-2` + 오프로드 특화 와이드 멀티-브랜치 SpecTree**, 자동 도메인 라우터(`to=user`/`to=self`), Adaptive Relax, Token Recycling, Byte-Trie JSON Schema Grammar 및 50레이어 Auto-Tier 비전 인코더 내장.

## 빌드 (Windows / Linux)

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DAXD_CUDA_ARCH="86-real;80-real"
cmake --build build-cuda --parallel 8
.\build-cuda\axd-host-tests.exe
.\build-cuda\axd.exe kcheck --device 0
```

*`RTX 3060 12GB` (`sm_86`) 실측 및 중오프로딩 벤치마크 결과는 `v0.5.0`에 수록 예정입니다.*
