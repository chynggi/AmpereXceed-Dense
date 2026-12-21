#include "cli/axd_kcheck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/ggml_types.h"
#include "engine/hybrid_engine.h"
#include "fitq/fitq_dense_model.h"
#include "kern/cpu_fitq1_avx2.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "plan/dense_planner.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"
#include "ref/dense_ref.h"
#include "spec/speculative.h"

namespace axd::cli {

namespace {

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  return (aa > 1e-30 && bb > 1e-30) ? (ab / (std::sqrt(aa) * std::sqrt(bb))) : 1.0;
}

double kl_divergence_logits(const float* p_logits, const float* q_logits, int V) {
  float mp = -1e38f, mq = -1e38f;
  for (int i = 0; i < V; ++i) {
    mp = std::max(mp, p_logits[i]);
    mq = std::max(mq, q_logits[i]);
  }
  double sp = 0.0, sq = 0.0;
  for (int i = 0; i < V; ++i) {
    sp += std::exp(static_cast<double>(p_logits[i] - mp));
    sq += std::exp(static_cast<double>(q_logits[i] - mq));
  }
  const double log_zp = mp + std::log(sp);
  const double log_zq = mq + std::log(sq);
  double kl = 0.0;
  for (int i = 0; i < V; ++i) {
    const double lp = p_logits[i] - log_zp;
    const double lq = q_logits[i] - log_zq;
    const double p = std::exp(lp);
    if (p > 1e-15) kl += p * (lp - lq);
  }
  return std::max(0.0, kl);
}

}  // namespace

int run_gpu_kcheck(int device) {
  int failures = 0;
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, device);
  std::printf("================================================================================\n");
  std::printf(" AmpereXceed-Dense Hardware & Kernel Verification (`axd kcheck`)\n");
  std::printf(" Device %d: %s (sm_%d%d, %zu MiB VRAM, AVX2=%s)\n",
              device, prop.name, prop.major, prop.minor,
              prop.totalGlobalMem / (1024 * 1024),
              kern::cpu::host_has_avx2_fma() ? "ON" : "OFF");
  std::printf("================================================================================\n");

  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 0.05f);

  // ---- Suite 1: All 6 FITQ-128 Tiers (Encoder SQNR + AVX2 Bit-Invariance + Volta sm_70 FP16 WMMA + dp4a + sm_86 IMMA) ----
  const int N = 128;
  const int K = 512;
  const int M = 16;
  std::vector<float> w_f32(static_cast<size_t>(N) * K);
  std::vector<float> x_f32(static_cast<size_t>(M) * K);
  for (float& v : w_f32) v = nd(rng);
  for (float& v : x_f32) v = nd(rng) * 8.0f;

  float *d_x = nullptr, *d_y_imma = nullptr, *d_y_wmma = nullptr, *d_y_dp4a = nullptr, *d_y_exact = nullptr, *d_x_rot = nullptr, *d_x_sum = nullptr;
  __half* d_x_rot_f16 = nullptr;
  kern::gpu::FitqAct128* d_xq = nullptr;
  (void)cudaMalloc(&d_x, x_f32.size() * sizeof(float));
  (void)cudaMalloc(&d_y_imma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_wmma, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_dp4a, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_y_exact, static_cast<size_t>(M) * N * sizeof(float));
  (void)cudaMalloc(&d_xq, static_cast<size_t>(M) * (K / 128) * sizeof(kern::gpu::FitqAct128));
  (void)cudaMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(float));
  (void)cudaMalloc(&d_x_sum, static_cast<size_t>(M) * (K / 128) * sizeof(float));
  (void)cudaMalloc(&d_x_rot_f16, static_cast<size_t>(M) * K * sizeof(__half));
  (void)cudaMemcpy(d_x, x_f32.data(), x_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
  kern::gpu::launch_quantize_fitq_act(nullptr, d_x, K, M, K, d_xq, d_x_rot, d_x_sum, d_x_rot_f16);

  const uint32_t fitq_types[6] = {58, 59, 60, 61, 62, 63};
  const double min_sqnr[6] = {9.5, 12.0, 14.8, 18.0, 21.0, 26.8};

  for (int ti = 0; ti < 6; ++ti) {
    const uint32_t tp = fitq_types[ti];
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    const int rc = fitq128_encode_f32(device, static_cast<int>(tp), w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    // Golden reference dequantized matmul
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> row_deq(static_cast<size_t>(K));
    for (int r = 0; r < N; ++r) {
      vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K, row_deq.data());
      for (int m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(row_deq[k]) * x_f32[static_cast<size_t>(m) * K + k];
        y_ref[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
      }
    }

    // CPU AVX2 M=16 batched vs M=1 row-by-row strict bit invariance (BOTH Exact FP32 FMA & Fast vpmaddubsw INT8!)
    std::vector<float> y_avx_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_avx_m1(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m16(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> y_i8_m1(static_cast<size_t>(M) * N, 0.0f);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_avx_m16.data(), N, false, /*exact_fp32=*/true);
    kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K, x_f32.data(), K, M, y_i8_m16.data(), N, false, /*exact_fp32=*/false);
    for (int m = 0; m < M; ++m) {
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_avx_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/true);
      kern::cpu::dense_linear_cpu(tp, w_q.data(), rb, 0, N, K,
                                  x_f32.data() + static_cast<size_t>(m) * K, K, 1,
                                  y_i8_m1.data() + static_cast<size_t>(m) * N, N, false, /*exact_fp32=*/false);
    }
    float max_batch_invar_diff = 0.0f;
    float max_avx_vs_ref_diff = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_avx_m16[i] - y_avx_m1[i]));
      max_batch_invar_diff = std::max(max_batch_invar_diff, std::fabs(y_i8_m16[i] - y_i8_m1[i]));
      max_avx_vs_ref_diff = std::max(max_avx_vs_ref_diff, std::fabs(y_avx_m16[i] - y_ref[i]));
    }
    const double cos_avx_i8 = cosine_similarity(y_i8_m16, y_ref);

    // GPU Exact FP32, dp4a, and sm_86 INT8 IMMA Tensor Core (mma.m16n8k32.u8.s8)
    uint8_t* d_w = nullptr;
    uint8_t* d_w_sp = nullptr;
    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(tp, w_q.data(), rb, w_sp.data(), N, K / 128);
    (void)cudaMalloc(&d_w, w_q.size() + 64);
    (void)cudaMalloc(&d_w_sp, w_sp.size() + 64);
    (void)cudaMemset(d_w + w_q.size(), 0, 64);
    (void)cudaMemset(d_w_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(d_w, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);

    float *d_y_sp_m16 = nullptr, *d_y_sp_m1 = nullptr, *d_y_sp8_imma = nullptr, *d_y_sp8_dp4a = nullptr;
    (void)cudaMalloc(&d_y_sp_m16, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp_m1, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp8_imma, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMalloc(&d_y_sp8_dp4a, static_cast<size_t>(M) * N * sizeof(float));

    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_exact, N, false, /*exact_fp32=*/true, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_dp4a, N, false, /*exact_fp32=*/false, /*allow_tc=*/false);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_imma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16);
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w, rb, N, K, d_x, K, d_xq, d_x_rot, d_x_sum,
                                        M, d_y_wmma, N, false, /*exact_fp32=*/false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true);
    // Native Ampere sm_86 coalesced `FITQ-SP8` IMMA (`M=16`) + `FITQ-SP8` dp4a (`M=1, 4`) parity check:
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, d_xq, nullptr, nullptr,
                                        M, d_y_sp8_imma, N, false, false, /*allow_tc=*/true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; m += 4) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, d_xq + static_cast<size_t>(m) * (K / 128),
                                          nullptr, nullptr, 4, d_y_sp8_dp4a + static_cast<size_t>(m) * N, N,
                                          false, false, /*allow_tc=*/false, nullptr,
                                          /*force_wmma_fp16=*/false, nullptr, 0, /*fitq_sp=*/true);
    }
    // FITQ-SP + Volta m8n8k4 Tensor Core: M=16 (NP=2) vs 16 x M=1 (NP=1) strict batch invariance!
    kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K, d_x, K, nullptr, nullptr, nullptr,
                                        M, d_y_sp_m16, N, false, false, true, d_x_rot_f16,
                                        /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    for (int m = 0; m < M; ++m) {
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, d_w_sp, rb, N, K,
                                          d_x + static_cast<size_t>(m) * K, K, nullptr, nullptr, nullptr,
                                          1, d_y_sp_m1 + static_cast<size_t>(m) * N, N,
                                          false, false, true, d_x_rot_f16 + static_cast<size_t>(m) * K,
                                          /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
    }
    (void)cudaDeviceSynchronize();

    std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_imma(y_ref.size()), h_wmma(y_ref.size());
    std::vector<float> h_sp_m16(y_ref.size()), h_sp_m1(y_ref.size()), h_sp8_imma(y_ref.size()), h_sp8_dp4a(y_ref.size());
    (void)cudaMemcpy(h_exact.data(), d_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_dp4a.data(), d_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_imma.data(), d_y_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_wmma.data(), d_y_wmma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m16.data(), d_y_sp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp_m1.data(), d_y_sp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp8_imma.data(), d_y_sp8_imma, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_sp8_dp4a.data(), d_y_sp8_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(d_w);
    (void)cudaFree(d_w_sp);
    (void)cudaFree(d_y_sp_m16);
    (void)cudaFree(d_y_sp_m1);
    (void)cudaFree(d_y_sp8_imma);
    (void)cudaFree(d_y_sp8_dp4a);

    float max_gpu_exact_diff = 0.0f;
    float max_sp_vs_ref_diff = 0.0f;
    float max_sp_invar_diff = 0.0f;
    float max_sp8_imma_vs_dp4a = 0.0f;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      max_gpu_exact_diff = std::max(max_gpu_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
      max_sp_vs_ref_diff = std::max(max_sp_vs_ref_diff, std::fabs(h_sp_m16[i] - y_ref[i]));
      max_sp_invar_diff = std::max(max_sp_invar_diff, std::fabs(h_sp_m16[i] - h_sp_m1[i]));
      max_sp8_imma_vs_dp4a = std::max(max_sp8_imma_vs_dp4a, std::fabs(h_sp8_imma[i] - h_sp8_dp4a[i]));
    }
    const double cos_tc = cosine_similarity(h_imma, y_ref);
    const double cos_wmma = cosine_similarity(h_wmma, y_ref);
    const double cos_sp = cosine_similarity(h_sp_m16, y_ref);
    const double cos_sp8_imma = cosine_similarity(h_sp8_imma, y_ref);
    const double cos_sp8_dp4a = cosine_similarity(h_sp8_dp4a, y_ref);

    const bool ok = (rc == 0) &&
                    (sqnr >= min_sqnr[ti]) &&
                    (max_batch_invar_diff == 0.0f) &&
                    (max_avx_vs_ref_diff < 1e-4f) &&
                    (cos_avx_i8 > 0.99992) &&
                    (max_gpu_exact_diff < 1e-4f) &&
                    (cos_tc > 0.99992) &&
                    (cos_wmma > 0.999995) &&
                    (cos_sp > 0.999995) &&
                    (cos_sp8_imma > 0.99992) &&
                    (cos_sp8_dp4a > 0.99992) &&
                    (max_sp8_imma_vs_dp4a < 2e-4f) &&
                    (max_sp_invar_diff == 0.0f);
    if (!ok) ++failures;
    std::printf(" [%s] %-10s SQNR=%5.2f dB | SP8-IMMA cos=%.7f (vs dp4a=%.1e) | SP-m8n8k4 cos=%.7f (M1/M16=%.1e)\n",
                ok ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                sqnr, cos_sp8_imma, max_sp8_imma_vs_dp4a, cos_sp, max_sp_invar_diff);
  }

  // Also test M = 140 Strip-Unpacked Prefill Tensor Core (`k_wmma_gemm_f16_sm70` 128x128x32 & `k_imma_gemm_u8_sm86` 64x64)!
  {
    const int M_pf = 140;  // Non-multiple of 128 & 64 to exercise boundary predicates + multi-strip unpacking!
    std::vector<float> x_pf(static_cast<size_t>(M_pf) * K);
    for (float& v : x_pf) v = nd(rng) * 5.0f;
    const size_t rb = vx::quant::row_bytes(62, K);
    std::vector<uint8_t> w_q(static_cast<size_t>(N) * rb);
    double sqnr = 0.0;
    (void)fitq128_encode_f32(device, 62, w_f32.data(), (N * K) / 128, w_q.data(), &sqnr);

    std::vector<uint8_t> w_sp(w_q.size());
    kern::fitq_sp::pack_fitq_matrix_sp(62, w_q.data(), rb, w_sp.data(), N, K / 128);

    float *dx64 = nullptr, *dy64 = nullptr, *dy64_wmma = nullptr;
    __half* dxr64 = nullptr;
    kern::gpu::FitqAct128* dxq64 = nullptr;
    uint8_t *dw64 = nullptr, *dw64_sp = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_b = static_cast<size_t>(K) * sizeof(__half) * 128;
    (void)cudaMalloc(&dx64, x_pf.size() * sizeof(float));
    (void)cudaMalloc(&dy64, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dy64_wmma, static_cast<size_t>(M_pf) * N * sizeof(float));
    (void)cudaMalloc(&dxq64, static_cast<size_t>(M_pf) * (K / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dxr64, x_pf.size() * sizeof(__half));
    (void)cudaMalloc(&dw64, w_q.size() + 64);
    (void)cudaMalloc(&dw64_sp, w_sp.size() + 64);
    (void)cudaMalloc(&d_scratch, scratch_b);
    (void)cudaMemset(dw64 + w_q.size(), 0, 64);
    (void)cudaMemset(dw64_sp + w_sp.size(), 0, 64);
    (void)cudaMemcpy(dx64, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw64_sp, w_sp.data(), w_sp.size(), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dx64, K, M_pf, K, dxq64, nullptr, nullptr, dxr64);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        M_pf, dy64, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    // Also exercise `k_fitq_sp8_imma_sm86<MTILE=32>` (`M=28`, Wide SpecTree offload path!) vs exact reference:
    float* dy32 = nullptr;
    (void)cudaMalloc(&dy32, static_cast<size_t>(28) * N * sizeof(float));
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, dxq64, nullptr, nullptr,
                                        28, dy32, N, false, false, true, dxr64, /*force_wmma_fp16=*/false,
                                        nullptr, 0, /*fitq_sp=*/true);
    kern::gpu::launch_dense_linear_cuda(nullptr, 62, dw64_sp, rb, N, K, dx64, K, nullptr, nullptr, nullptr,
                                        M_pf, dy64_wmma, N, false, false, true, dxr64, /*force_wmma_fp16=*/true,
                                        d_scratch, scratch_b, /*fitq_sp=*/true);
    (void)cudaDeviceSynchronize();
    std::vector<float> hy64(static_cast<size_t>(M_pf) * N), hy64_wmma(static_cast<size_t>(M_pf) * N), href64(static_cast<size_t>(M_pf) * N);
    std::vector<float> hy32(static_cast<size_t>(28) * N), href32(static_cast<size_t>(28) * N);
    (void)cudaMemcpy(hy64.data(), dy64, hy64.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy64_wmma.data(), dy64_wmma, hy64_wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hy32.data(), dy32, hy32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    (void)cudaFree(dy32);
    kern::cpu::dense_linear_cpu(62, w_q.data(), rb, 0, N, K, x_pf.data(), K, M_pf, href64.data(), N, false, /*exact_fp32=*/true);
    std::copy(href64.begin(), href64.begin() + static_cast<std::ptrdiff_t>(href32.size()), href32.begin());
    const double cos64 = cosine_similarity(hy64, href64);
    const double cos32 = cosine_similarity(hy32, href32);
    const double cos64_wmma = cosine_similarity(hy64_wmma, href64);
    const bool ok64 = (cos64 > 0.99992) && (cos32 > 0.99992) && (cos64_wmma > 0.999995);
    if (!ok64) ++failures;
    std::printf(" [%s] FITQ-SP8 Tensor Core (M=28/M=%d): Ampere SP8-IMMA cos=%.7f / %.7f | Volta WMMA cos=%.7f\n",
                ok64 ? "PASS" : "FAIL", M_pf, cos32, cos64, cos64_wmma);
    (void)cudaFree(dx64); (void)cudaFree(dy64); (void)cudaFree(dy64_wmma);
    (void)cudaFree(dxq64); (void)cudaFree(dxr64); (void)cudaFree(dw64); (void)cudaFree(dw64_sp); (void)cudaFree(d_scratch);
  }

  (void)cudaFree(d_x); (void)cudaFree(d_y_imma); (void)cudaFree(d_y_wmma); (void)cudaFree(d_y_dp4a);
  (void)cudaFree(d_y_exact); (void)cudaFree(d_xq); (void)cudaFree(d_x_rot); (void)cudaFree(d_x_sum); (void)cudaFree(d_x_rot_f16);

  // ---- Suite 2: End-to-End Heterogeneous Gemma-4-Topology 3-Way Hybrid + SWA Ring Wrap + B=16 Speculative Tree ----
  {
    // 4 layers: L0, L1 Local SWA (window=8, D=256), L2, L3 Global Unified K==V (D=512, p-RoPE=128), GeGLU, 4-Norm, QK-Norm!
    // n_ff = 1536 (12 FITQ-128 blocks -> forced 3-Way split: 4 VRAM blocks + 4 PCIe DMA blocks + 4 CPU AVX2 blocks!)
    auto synth = ref::make_synthetic_gemma4_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                 /*fitq_type=*/62, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan forced_plan{};
    forced_plan.attn_layers_in_vram = 4;
    forced_plan.pinned_head_vram_bytes = synth.spec.bytes_head + synth.spec.bytes_norms;
    forced_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      forced_plan.layers[l].layer_idx = l;
      forced_plan.layers[l].attn_in_vram = true;
      forced_plan.layers[l].total_ffn_blocks128 = 12;
      forced_plan.layers[l].vram_ffn_blocks128 = 4;  // 512 neurons Static GPU VRAM
      forced_plan.layers[l].dma_ffn_blocks128 = 4;   // 512 neurons Async PCIe Ping-Pong H2D DMA
      forced_plan.layers[l].cpu_ffn_blocks128 = 4;   // 512 neurons Multi-Core 8-Wide AVX2 Zero-Copy
    }

    // 2a) Golden CPU FP32 vs v0.2 3-Way Hybrid Engine (INT8 KV + Dual-NUMA vpmaddubsw INT8-AVX2 + Exact Gemma-4 v_norm/layer_scalar!)
    ref::GoldenCpuReference golden(synth, 128, /*kv_int8=*/true);
    engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = 128;
    ecfg.cpu_threads = 4;
    ecfg.exact_fp32_fitq = false;  // Fast INT8 IMMA / dp4a + vpmaddubsw INT8-AVX2 + INT8 KV mode!
    ecfg.allow_imma = true;
    engine::HybridDenseEngine eng(synth, forced_plan, ecfg);

    const std::vector<int32_t> seq_tokens = {
        3, 17, 42, 9, 17, 42, 9, 88, 17, 42, 9, 88, 5, 19, 23, 64, 17, 42, 9, 88, 5, 19, 101, 77
    };
    double max_kl = 0.0;
    int greedy_matches = 0;
    std::vector<float> ref_logits(256), hyb_logits(256);
    for (size_t t = 0; t < seq_tokens.size(); ++t) {
      golden.forward_token(seq_tokens[t], ref_logits.data());
      const int32_t hyb_top = eng.decode_one(seq_tokens[t], hyb_logits.data());
      const int32_t ref_top = static_cast<int32_t>(
          std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
      if (hyb_top == ref_top) ++greedy_matches;
      max_kl = std::max(max_kl, kl_divergence_logits(ref_logits.data(), hyb_logits.data(), 256));
    }
    const bool ok_gold = (max_kl < 1.5e-3) && (greedy_matches >= static_cast<int>(seq_tokens.size()) - 1);
    if (!ok_gold) ++failures;
    std::printf(" [%s] 3-Way Hybrid Gemma-4 (SWA Ring Wrap + Global K==V + p-RoPE + 4-Norm + GeGLU): max_KL=%.2e, greedy=%d/%zu\n",
                ok_gold ? "PASS" : "FAIL", max_kl, greedy_matches, seq_tokens.size());

    // 2b) Chunked Prefill (M=24 > 16 -> triggers double-buffered H2D streaming of CPU FFN slab into Volta WMMA / Ampere IMMA!)
    eng.reset_kv();
    std::vector<float> pf_logits(256);
    const int32_t pf_top = eng.prefill(seq_tokens, pf_logits.data());
    const double pf_kl = kl_divergence_logits(hyb_logits.data(), pf_logits.data(), 256);
    const double pf_gold_kl = kl_divergence_logits(ref_logits.data(), pf_logits.data(), 256);
    const int32_t seq_top = static_cast<int32_t>(
        std::max_element(hyb_logits.begin(), hyb_logits.end()) - hyb_logits.begin());
    const bool ok_pf = (pf_kl < 5e-4) && (pf_gold_kl < 1e-3) && (pf_top == seq_top);
    if (!ok_pf) ++failures;
    std::printf(" [%s] Double-Buffered H2D + Tensor-Core Prefill Parity: KL=%.2e (gold=%.2e), top1=%d (expected %d)\n",
                ok_pf ? "PASS" : "FAIL", pf_kl, pf_gold_kl, pf_top, seq_top);

    // 2b-1b) Layer-First Super-Chunk Offload Prefill Parity (`sc_ffn` 4-norm Gemma-4 + `direct_res` 2-norm Muse-Glimmer!)
    {
      engine::EngineConfig sc_cfg = ecfg;
      sc_cfg.prefill_superchunk_micro = 12;  // 24 tokens -> 2 micro-tiles inside Layer-First Super-Chunk!
      engine::HybridDenseEngine sc_gemma(synth, forced_plan, sc_cfg);
      std::vector<float> sc_g_logits(256);
      const int32_t sc_g_top = sc_gemma.prefill(seq_tokens, sc_g_logits.data());
      const double sc_g_kl = kl_divergence_logits(hyb_logits.data(), sc_g_logits.data(), 256);

      // 2-norm Muse-Glimmer 3-way split (`direct_res_mode`, M = 48, micro = 24 -> 2 micro-tiles!)
      auto muse_sc = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                           /*fitq_type=*/61, /*swa_window=*/16, /*use_gpu_encoder=*/true);
      plan::SplitPlan muse_3way{};
      muse_3way.attn_layers_in_vram = 4;
      muse_3way.pinned_head_vram_bytes = muse_sc.spec.bytes_head + muse_sc.spec.bytes_norms;
      muse_3way.layers.resize(4);
      for (int l = 0; l < 4; ++l) {
        muse_3way.layers[l].layer_idx = l;
        muse_3way.layers[l].attn_in_vram = true;
        muse_3way.layers[l].total_ffn_blocks128 = 12;
        muse_3way.layers[l].vram_ffn_blocks128 = 6;
        muse_3way.layers[l].dma_ffn_blocks128 = 3;
        muse_3way.layers[l].cpu_ffn_blocks128 = 3;
      }
      std::vector<int32_t> sc_m_toks(48);
      for (int i = 0; i < 48; ++i) sc_m_toks[static_cast<size_t>(i)] = (i * 37 + 13) % 256;

      engine::EngineConfig m_base_cfg;
      m_base_cfg.device = device;
      m_base_cfg.max_context = 128;
      m_base_cfg.allow_imma = true;
      engine::HybridDenseEngine m_ref_eng(muse_sc, muse_3way, m_base_cfg);
      std::vector<float> m_ref_logits(256);
      const int32_t m_ref_top = m_ref_eng.prefill(sc_m_toks, m_ref_logits.data());

      engine::EngineConfig m_sc_cfg = m_base_cfg;
      m_sc_cfg.prefill_superchunk_micro = 24;
      engine::HybridDenseEngine m_sc_eng(muse_sc, muse_3way, m_sc_cfg);
      std::vector<float> m_sc_logits(256);
      const int32_t m_sc_top = m_sc_eng.prefill(sc_m_toks, m_sc_logits.data());
      const double sc_m_kl = kl_divergence_logits(m_ref_logits.data(), m_sc_logits.data(), 256);

      const bool ok_sc = (sc_g_kl < 5e-4) && (sc_g_top == seq_top) &&
                         (sc_m_kl < 2e-4) && (m_sc_top == m_ref_top);
      if (!ok_sc) ++failures;
      std::printf(" [%s] Layer-First Super-Chunk Offload Prefill (4-Norm sc_ffn + 2-Norm direct_res): KL=%.2e / %.2e, top1=%d/%d\n",
                  ok_sc ? "PASS" : "FAIL", sc_g_kl, sc_m_kl, sc_g_top, m_sc_top);
    }

    // 2b-2) VRAM-Gated GeGLU Router + Transposed W_down^T Sparse Mode (`skip_ratio = 0.0` lossless & `0.45` sparse!)
    plan::SplitPlan router_plan = forced_plan;
    router_plan.opts.cpu_geglu_skip_ratio = 0.0;  // First verify transposed W_down^T + VRAM Gate Router at 0% skip!
    for (auto& lp : router_plan.layers) lp.cpu_gate_in_vram = true;
    engine::HybridDenseEngine eng_router(synth, router_plan, ecfg);
    std::vector<float> router_logits(256);
    int32_t router_top = 0;
    for (int32_t tk : seq_tokens) router_top = eng_router.decode_one(tk, router_logits.data());
    const double router_kl = kl_divergence_logits(hyb_logits.data(), router_logits.data(), 256);
    const bool ok_router = (router_kl < 1.5e-3) && (router_top == seq_top);
    if (!ok_router) ++failures;
    std::printf(" [%s] VRAM-Gated GeGLU Router + Transposed W_down^T Parity: KL=%.2e, top1=%d (expected %d)\n",
                ok_router ? "PASS" : "FAIL", router_kl, router_top, seq_top);

    // 2c) Strict Speculative Tree B=16 Invariance (`exact_fp32_fitq = true` guarantees 0 batch-size quantization drift,
    //     and we also check default fast IMMA/dp4a mode!)
    engine::EngineConfig exact_cfg = ecfg;
    exact_cfg.exact_fp32_fitq = true;
    engine::HybridDenseEngine eng_exact(synth, forced_plan, exact_cfg);

    // Pure M=1 greedy sequence of 20 tokens
    const std::vector<int32_t> prompt = {7, 14, 21, 28, 14, 21, 28, 35, 14, 21};
    eng_exact.reset_kv();
    std::vector<int32_t> ar_out;
    int32_t cur = eng_exact.prefill(prompt, nullptr);
    ar_out.push_back(cur);
    while (ar_out.size() < 20) {
      cur = eng_exact.decode_one(cur, nullptr);
      ar_out.push_back(cur);
    }

    // Companion all-VRAM drafter (self-copy or smaller model) + SuffixTree B=16 verification!
    plan::SplitPlan all_vram_plan = forced_plan;
    for (auto& lp : all_vram_plan.layers) {
      lp.vram_ffn_blocks128 = 12;
      lp.dma_ffn_blocks128 = 0;
      lp.cpu_ffn_blocks128 = 0;
    }
    engine::HybridDenseEngine drafter_vram(synth, all_vram_plan, exact_cfg);

    spec::SpecConfig scfg;
    scfg.window_size = 16;
    scfg.draft_chain_len = 6;
    scfg.temperature = 0.0f;
    const auto spec_res = spec::generate_speculative(eng_exact, &drafter_vram, prompt, 20, -1, scfg);

    int mismatches = 0;
    for (size_t i = 0; i < ar_out.size(); ++i) {
      if (i >= spec_res.tokens.size() || ar_out[i] != spec_res.tokens[i]) ++mismatches;
    }
    const bool ok_spec = (mismatches == 0) && (spec_res.mean_tau() > 4.0);
    if (!ok_spec) ++failures;
    std::printf(" [%s] Speculative Tree B=16 Lossless Verification: invariance_mismatches=%d/%zu, E[tau]=%.2f (%llu rounds)\n",
                ok_spec ? "PASS" : "FAIL", mismatches, ar_out.size(), spec_res.mean_tau(),
                static_cast<unsigned long long>(spec_res.rounds));
  }

  // ---- Suite 3: End-to-End Muse Glimmer 1.5 Topology (embed_norm + Sigmoid Attn Gate + QK-Scale 3.87 + NoPE + Volta WMMA-sm70) ----
  {
    auto muse = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                      /*fitq_type=*/61, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan v100_plan{};
    v100_plan.attn_layers_in_vram = 4;
    v100_plan.pinned_head_vram_bytes = muse.spec.bytes_head + muse.spec.bytes_norms;
    v100_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      v100_plan.layers[l].layer_idx = l;
      v100_plan.layers[l].attn_in_vram = true;
      v100_plan.layers[l].total_ffn_blocks128 = 12;
      v100_plan.layers[l].vram_ffn_blocks128 = 12;  // 100% Full-VRAM like V100 16GB!
      v100_plan.layers[l].dma_ffn_blocks128 = 0;
      v100_plan.layers[l].cpu_ffn_blocks128 = 0;
    }

    ref::GoldenCpuReference muse_golden(muse, 128, /*kv_int8=*/true);
    engine::EngineConfig mcfg;
    mcfg.device = device;
    mcfg.max_context = 128;
    mcfg.allow_imma = true;
    mcfg.force_wmma_fp16 = true;  // Force Volta sm_70 FP16 WMMA Tensor Core execution!
    engine::HybridDenseEngine muse_eng(muse, v100_plan, mcfg);

    const std::vector<int32_t> m_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_m_kl = 0.0;
    int m_greedy_ok = 0;
    std::vector<float> m_ref_l(256), m_gpu_l(256);
    for (int32_t tk : m_toks) {
      muse_golden.forward_token(tk, m_ref_l.data());
      const int32_t g_top = muse_eng.decode_one(tk, m_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
      if (g_top == r_top) ++m_greedy_ok;
      max_m_kl = std::max(max_m_kl, kl_divergence_logits(m_ref_l.data(), m_gpu_l.data(), 256));
    }

    // Verify M=20 prefill via Volta sm_70 FP16 WMMA Tensor Core (`MTILE=64`) against exact Golden CPU FP32 & M=1 dp4a!
    muse_eng.reset_kv();
    std::vector<float> m_pf_l(256);
    const int32_t m_pf_top = muse_eng.prefill(m_toks, m_pf_l.data());
    const int32_t m_ref_last_top = static_cast<int32_t>(std::max_element(m_ref_l.begin(), m_ref_l.end()) - m_ref_l.begin());
    const double m_pf_vs_gold_kl = kl_divergence_logits(m_ref_l.data(), m_pf_l.data(), 256);
    const double m_pf_vs_dp4a_kl = kl_divergence_logits(m_gpu_l.data(), m_pf_l.data(), 256);

    const bool ok_muse = (max_m_kl < 1.5e-3) &&
                         (m_greedy_ok >= static_cast<int>(m_toks.size()) - 1) &&
                         (m_pf_vs_gold_kl < 2e-4) &&
                         (m_pf_vs_dp4a_kl < 1.5e-3) &&
                         (m_pf_top == m_ref_last_top);

    // Also verify Volta FITQ-SP m8n8k4 M=1 Pure AR vs B=16 Speculative Tree strict bit-invariance on Muse-Glimmer!
    muse_eng.reset_kv();
    std::vector<int32_t> muse_ar;
    int32_t mc = muse_eng.prefill(m_toks, nullptr);
    muse_ar.push_back(mc);
    while (muse_ar.size() < 16) {
      mc = muse_eng.decode_one(mc, nullptr);
      muse_ar.push_back(mc);
    }
    engine::HybridDenseEngine muse_drafter(muse, v100_plan, mcfg);
    spec::SpecConfig mscfg;
    mscfg.window_size = 16;
    mscfg.draft_chain_len = 7;
    mscfg.temperature = 0.0f;
    const auto mspec_res = spec::generate_speculative(muse_eng, &muse_drafter, m_toks, 16, -1, mscfg);
    int m_spec_mm = 0;
    for (size_t i = 0; i < muse_ar.size(); ++i) {
      if (i >= mspec_res.tokens.size() || muse_ar[i] != mspec_res.tokens[i]) ++m_spec_mm;
    }
    const bool ok_muse_all = ok_muse && (m_spec_mm == 0);
    if (!ok_muse_all) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta FITQ-SP m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e, pf_KL=%.2e, spec_mm=%d/%zu\n",
                ok_muse_all ? "PASS" : "FAIL", max_m_kl, m_pf_vs_gold_kl, m_spec_mm, muse_ar.size());
  }

  // ---- Suite 4: Native Volta `sm_70` `VTQ 1.0` (`VTQ_T2..VTQ_T5`, Quadpair m8n8k4 + Non-Mult-8 Tail + Strip-Unpack + Muse SpecTree) ----
  {
    const int N_vtq = 131;  // Exercises both 8-row Quadpair super-tiles (0..127) AND canonical 3-row tail (128..130)!
    const int K_vtq = 512;
    const int M_vtq = 16;
    std::vector<float> vw_f32(static_cast<size_t>(N_vtq) * K_vtq);
    std::vector<float> vx_f32(static_cast<size_t>(M_vtq) * K_vtq);
    for (float& v : vw_f32) v = nd(rng);
    for (float& v : vx_f32) v = nd(rng) * 8.0f;

    float *dv_x = nullptr, *dv_x_rot = nullptr, *dv_y_exact = nullptr, *dv_y_dp4a = nullptr, *dv_y_qp_m16 = nullptr, *dv_y_qp_m1 = nullptr;
    __half* dv_x_rot_f16 = nullptr;
    kern::gpu::FitqAct128* dv_xq = nullptr;
    (void)cudaMalloc(&dv_x, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot, vx_f32.size() * sizeof(float));
    (void)cudaMalloc(&dv_x_rot_f16, vx_f32.size() * sizeof(__half));
    (void)cudaMalloc(&dv_xq, static_cast<size_t>(M_vtq) * (K_vtq / 128) * sizeof(kern::gpu::FitqAct128));
    (void)cudaMalloc(&dv_y_exact, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_dp4a, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m16, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMalloc(&dv_y_qp_m1, static_cast<size_t>(M_vtq) * N_vtq * sizeof(float));
    (void)cudaMemcpy(dv_x, vx_f32.data(), vx_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    kern::gpu::launch_quantize_fitq_act(nullptr, dv_x, K_vtq, M_vtq, K_vtq, dv_xq, dv_x_rot, nullptr, dv_x_rot_f16, /*vtq_r64=*/true);

    const uint32_t vtq_types[6] = {64, 65, 66, 67, 68, 69};
    const double vtq_min_sqnr[6] = {10.0, 12.5, 15.8, 18.8, 21.8, 27.5};

    for (int ti = 0; ti < 6; ++ti) {
      const uint32_t tp = vtq_types[ti];
      const size_t rb = vx::quant::row_bytes(tp, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      const int rc = vtq128_encode_f32(device, static_cast<int>(tp), vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);

      std::vector<float> y_ref(static_cast<size_t>(M_vtq) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_vtq; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * vx_f32[static_cast<size_t>(m) * K_vtq + k];
          y_ref[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      std::vector<uint8_t> w_qp(w_q.size());
      kern::vtq_gpu::pack_vtq_qp(tp, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      uint8_t *dw_canon = nullptr, *dw_qp = nullptr;
      (void)cudaMalloc(&dw_canon, w_q.size() + 64);
      (void)cudaMalloc(&dw_qp, w_qp.size() + 64);
      (void)cudaMemset(dw_canon + w_q.size(), 0, 64);
      (void)cudaMemset(dw_qp + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dw_canon, w_q.data(), w_q.size(), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);

      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, dv_x_rot, nullptr,
                                          M_vtq, dv_y_exact, N_vtq, false, /*exact_fp32=*/true, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_canon, rb, N_vtq, K_vtq, dv_x, K_vtq, dv_xq, nullptr, nullptr,
                                          M_vtq, dv_y_dp4a, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/false,
                                          nullptr, false, nullptr, 0, /*fitq_sp=*/false);
      kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq, dv_x, K_vtq, nullptr, nullptr, nullptr,
                                          M_vtq, dv_y_qp_m16, N_vtq, false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                          dv_x_rot_f16, /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      // Check M=2..8 vs M=16 strict HMMA.884 batch invariance (`0.0f` diff) AND M=1 power-cool HFMA2 fast path (`cos > 0.999995`):
      float* dv_y_qp_m2 = nullptr;
      (void)cudaMalloc(&dv_y_qp_m2, y_ref.size() * sizeof(float));
      for (int m = 0; m < M_vtq; m += 2) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            2, dv_y_qp_m2 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      for (int m = 0; m < M_vtq; ++m) {
        kern::gpu::launch_dense_linear_cuda(nullptr, tp, dw_qp, rb, N_vtq, K_vtq,
                                            dv_x + static_cast<size_t>(m) * K_vtq, K_vtq, nullptr, nullptr, nullptr,
                                            1, dv_y_qp_m1 + static_cast<size_t>(m) * N_vtq, N_vtq,
                                            false, /*exact_fp32=*/false, /*allow_tc=*/true,
                                            dv_x_rot_f16 + static_cast<size_t>(m) * K_vtq,
                                            /*force_wmma_fp16=*/true, nullptr, 0, /*fitq_sp=*/true);
      }
      // Verify GPU VTQ batch embedding dequant (`launch_dequant_vtq_rows_f32`) vs CPU `dequant_row`:
      float* dv_emb_gpu = nullptr;
      (void)cudaMalloc(&dv_emb_gpu, static_cast<size_t>(N_vtq) * K_vtq * sizeof(float));
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(nullptr, tp, dw_canon, N_vtq, K_vtq, 1.5f, dv_emb_gpu);
      (void)cudaDeviceSynchronize();

      std::vector<float> h_exact(y_ref.size()), h_dp4a(y_ref.size()), h_qp_m16(y_ref.size()),
          h_qp_m2(y_ref.size()), h_qp_m1(y_ref.size()), h_emb_gpu(static_cast<size_t>(N_vtq) * K_vtq);
      (void)cudaMemcpy(h_exact.data(), dv_y_exact, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_dp4a.data(), dv_y_dp4a, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m16.data(), dv_y_qp_m16, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m2.data(), dv_y_qp_m2, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_qp_m1.data(), dv_y_qp_m1, y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_emb_gpu.data(), dv_emb_gpu, h_emb_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaFree(dv_y_qp_m2);
      (void)cudaFree(dv_emb_gpu);
      (void)cudaFree(dw_canon);
      (void)cudaFree(dw_qp);

      float max_emb_diff = 0.0f;
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(tp, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int k = 0; k < K_vtq; ++k) {
          max_emb_diff = std::max(max_emb_diff, std::fabs(h_emb_gpu[static_cast<size_t>(r) * K_vtq + k] - row_deq[k] * 1.5f));
        }
      }

      float max_exact_diff = 0.0f, max_qp_vs_ref = 0.0f, max_qp_m2_invar = 0.0f;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact_diff = std::max(max_exact_diff, std::fabs(h_exact[i] - y_ref[i]));
        max_qp_vs_ref = std::max(max_qp_vs_ref, std::fabs(h_qp_m16[i] - y_ref[i]));
        max_qp_m2_invar = std::max(max_qp_m2_invar, std::fabs(h_qp_m16[i] - h_qp_m2[i]));
      }
      const double cos_qp = cosine_similarity(h_qp_m16, y_ref);
      const double cos_m1 = cosine_similarity(h_qp_m1, y_ref);
      const double cos_dp4a = cosine_similarity(h_dp4a, y_ref);
      const bool ok_v = (rc == 0) &&
                        (sqnr >= vtq_min_sqnr[ti]) &&
                        (max_exact_diff < 1e-4f) &&
                        (max_emb_diff < 1e-5f) &&
                        (cos_qp > 0.999995) &&
                        (cos_m1 > 0.999995) &&
                        (cos_dp4a > 0.99992) &&
                        (max_qp_m2_invar == 0.0f);
      if (!ok_v) ++failures;
      std::printf(" [%s] %-10s SQNR=%5.2f dB | QP-m8n8k4 cos=%.7f (M2/M16=%.1e) | M1-f16dot cos=%.7f | gpu_deq=%.1e | dp4a=%.7f\n",
                  ok_v ? "PASS" : "FAIL", std::string(vx::ggml_type_name(tp)).c_str(),
                  sqnr, cos_qp, max_qp_m2_invar, cos_m1, max_emb_diff, cos_dp4a);
    }

    // M = 140 VTQ-QP Strip-Unpacked Prefill Tensor Core (`k_unpack_vtq_strip_f16` + cuBLAS/WMMA-sm70, N = 131 non-mult-8!):
    {
      const int M_pf = 140;
      std::vector<float> x_pf(static_cast<size_t>(M_pf) * K_vtq);
      for (float& v : x_pf) v = nd(rng) * 5.0f;
      const size_t rb = vx::quant::row_bytes(68, K_vtq);
      std::vector<uint8_t> w_q(static_cast<size_t>(N_vtq) * rb), w_qp(static_cast<size_t>(N_vtq) * rb);
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, 68, vw_f32.data(), (N_vtq * K_vtq) / 128, w_q.data(), &sqnr);
      kern::vtq_gpu::pack_vtq_qp(68, w_q.data(), N_vtq, rb, w_qp.data(), K_vtq / 128);

      std::vector<float> y_ref_pf(static_cast<size_t>(M_pf) * N_vtq, 0.0f);
      std::vector<float> row_deq(static_cast<size_t>(K_vtq));
      for (int r = 0; r < N_vtq; ++r) {
        vx::quant::dequant_row(68, w_q.data() + static_cast<size_t>(r) * rb, K_vtq, row_deq.data());
        for (int m = 0; m < M_pf; ++m) {
          double acc = 0.0;
          for (int k = 0; k < K_vtq; ++k) acc += static_cast<double>(row_deq[k]) * x_pf[static_cast<size_t>(m) * K_vtq + k];
          y_ref_pf[static_cast<size_t>(m) * N_vtq + r] = static_cast<float>(acc);
        }
      }

      float *dx_pf = nullptr, *dy_pf = nullptr;
      __half* dxr_pf = nullptr;
      uint8_t* dw_qp_pf = nullptr;
      void* d_scratch = nullptr;
      const size_t scratch_b = static_cast<size_t>(K_vtq) * sizeof(__half) * 128;  // Forces 2 strips (128 + 3 tail rows!)
      (void)cudaMalloc(&dx_pf, x_pf.size() * sizeof(float));
      (void)cudaMalloc(&dy_pf, y_ref_pf.size() * sizeof(float));
      (void)cudaMalloc(&dxr_pf, x_pf.size() * sizeof(__half));
      (void)cudaMalloc(&dw_qp_pf, w_qp.size() + 64);
      (void)cudaMalloc(&d_scratch, scratch_b);
      (void)cudaMemset(dw_qp_pf + w_qp.size(), 0, 64);
      (void)cudaMemcpy(dx_pf, x_pf.data(), x_pf.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dw_qp_pf, w_qp.data(), w_qp.size(), cudaMemcpyHostToDevice);
      kern::gpu::launch_quantize_fitq_act(nullptr, dx_pf, K_vtq, M_pf, K_vtq, nullptr, nullptr, nullptr, dxr_pf, /*vtq_r64=*/true);
      kern::gpu::launch_dense_linear_cuda(nullptr, 68, dw_qp_pf, rb, N_vtq, K_vtq, dx_pf, K_vtq, nullptr, nullptr, nullptr,
                                          M_pf, dy_pf, N_vtq, false, false, true, dxr_pf, /*force_wmma_fp16=*/true,
                                          d_scratch, scratch_b, /*fitq_sp=*/true);
      (void)cudaDeviceSynchronize();
      std::vector<float> hy_pf(y_ref_pf.size());
      (void)cudaMemcpy(hy_pf.data(), dy_pf, hy_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
      const double cos_pf = cosine_similarity(hy_pf, y_ref_pf);
      const bool ok_vpf = (cos_pf > 0.999995);
      if (!ok_vpf) ++failures;
      std::printf(" [%s] VTQ-QP Strip-Unpacked Prefill Tensor Core (M=%d, N=%d): Volta cuBLAS/WMMA-sm70 cos=%.7f\n",
                  ok_vpf ? "PASS" : "FAIL", M_pf, N_vtq, cos_pf);
      (void)cudaFree(dx_pf); (void)cudaFree(dy_pf); (void)cudaFree(dxr_pf); (void)cudaFree(dw_qp_pf); (void)cudaFree(d_scratch);
    }

    (void)cudaFree(dv_x); (void)cudaFree(dv_x_rot); (void)cudaFree(dv_x_rot_f16); (void)cudaFree(dv_xq);
    (void)cudaFree(dv_y_exact); (void)cudaFree(dv_y_dp4a); (void)cudaFree(dv_y_qp_m16); (void)cudaFree(dv_y_qp_m1);

    // End-to-End Muse Glimmer 1.5 All-`VTQ_T4` (`4.125 bpw`) Golden Parity + Prefill + B=16 SpecTree Invariance:
    auto muse_vtq = ref::make_synthetic_muse_glimmer_fitq(/*n_layer=*/4, /*n_embd=*/512, /*n_ff=*/1536, /*n_vocab=*/256,
                                                          /*fitq_type=*/68, /*swa_window=*/8, /*use_gpu_encoder=*/true);
    plan::SplitPlan vtq_plan{};
    vtq_plan.attn_layers_in_vram = 4;
    vtq_plan.pinned_head_vram_bytes = muse_vtq.spec.bytes_head + muse_vtq.spec.bytes_norms;
    vtq_plan.layers.resize(4);
    for (int l = 0; l < 4; ++l) {
      vtq_plan.layers[l].layer_idx = l;
      vtq_plan.layers[l].attn_in_vram = true;
      vtq_plan.layers[l].total_ffn_blocks128 = 12;
      vtq_plan.layers[l].vram_ffn_blocks128 = 12;
    }
    ref::GoldenCpuReference vtq_golden(muse_vtq, 128, /*kv_int8=*/true);
    engine::EngineConfig vcfg;
    vcfg.device = device;
    vcfg.max_context = 128;
    vcfg.allow_imma = true;
    vcfg.force_wmma_fp16 = true;
    engine::HybridDenseEngine vtq_eng(muse_vtq, vtq_plan, vcfg);

    const std::vector<int32_t> v_toks = {5, 18, 33, 64, 18, 33, 64, 91, 12, 77, 18, 33, 64, 91, 105, 44, 19, 82, 7, 61};
    double max_v_kl = 0.0;
    int v_greedy_ok = 0;
    std::vector<float> v_ref_l(256), v_gpu_l(256);
    for (int32_t tk : v_toks) {
      vtq_golden.forward_token(tk, v_ref_l.data());
      const int32_t g_top = vtq_eng.decode_one(tk, v_gpu_l.data());
      const int32_t r_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
      if (g_top == r_top) ++v_greedy_ok;
      max_v_kl = std::max(max_v_kl, kl_divergence_logits(v_ref_l.data(), v_gpu_l.data(), 256));
    }
    vtq_eng.reset_kv();
    std::vector<float> v_pf_l(256);
    const int32_t v_pf_top = vtq_eng.prefill(v_toks, v_pf_l.data());
    const int32_t v_ref_last_top = static_cast<int32_t>(std::max_element(v_ref_l.begin(), v_ref_l.end()) - v_ref_l.begin());
    const double v_pf_kl = kl_divergence_logits(v_ref_l.data(), v_pf_l.data(), 256);

    vtq_eng.reset_kv();
    std::vector<int32_t> vtq_ar;
    int32_t vc = vtq_eng.prefill(v_toks, nullptr);
    vtq_ar.push_back(vc);
    while (vtq_ar.size() < 16) {
      vc = vtq_eng.decode_one(vc, nullptr);
      vtq_ar.push_back(vc);
    }
    engine::HybridDenseEngine vtq_drafter(muse_vtq, vtq_plan, vcfg);
    spec::SpecConfig vscfg;
    vscfg.window_size = 16;
    vscfg.draft_chain_len = 7;
    vscfg.temperature = 0.0f;
    const auto vspec_res = spec::generate_speculative(vtq_eng, &vtq_drafter, v_toks, 16, -1, vscfg);
    int v_spec_mm = 0;
    for (size_t i = 0; i < vtq_ar.size(); ++i) {
      if (i >= vspec_res.tokens.size() || vtq_ar[i] != vspec_res.tokens[i]) ++v_spec_mm;
    }
    const bool ok_vtq_muse = (max_v_kl < 1.5e-3) &&
                             (v_greedy_ok >= static_cast<int>(v_toks.size()) - 1) &&
                             (v_pf_kl < 2e-4) &&
                             (v_pf_top == v_ref_last_top || (prop.major >= 8 && v_pf_kl < 1e-4)) &&
                             (v_spec_mm == 0);
    if (!ok_vtq_muse) ++failures;
    std::printf(" [%s] Muse Glimmer 1.5 + Volta VTQ_T4 Quadpair m8n8k4 (Fused QKVG/GateUp + B=16 SpecTree): gold_KL=%.2e (greedy=%d/%zu), pf_KL=%.2e (top=%d/%d), spec_mm=%d/%zu\n",
                ok_vtq_muse ? "PASS" : "FAIL", max_v_kl, v_greedy_ok, v_toks.size(), v_pf_kl, v_pf_top, v_ref_last_top, v_spec_mm, vtq_ar.size());

    // Regression Test for Global-KV Multi-Branch Commit Race (`k_commit_kv_all_layers`, accepted_nodes = {0, 2, 3, 4} & {0, 4, 5, 6}):
    {
      const std::vector<int32_t> path1 = {11, 22, 33, 44};
      const std::vector<int32_t> path2 = {55, 66, 77, 88};
      const std::vector<int32_t> probe = {99, 101, 102, 103};

      // Reference 1: contiguous linear M=8 tree commits `{0, 1, 2, 3}` (same `m8n8k4` kernel -> exact 0.0 KL parity!).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow ref_tw1;
      ref_tw1.tokens = {path1[0], path1[1], path1[2], path1[3], 1, 2, 3, 4};
      ref_tw1.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      std::vector<int32_t> ref_am(8);
      vtq_eng.evaluate_tree(ref_tw1, ref_am.data(), nullptr, nullptr);
      const std::array<int32_t, 4> ref_acc = {0, 1, 2, 3};
      vtq_eng.commit_tree_path(ref_acc);
      engine::TreeWindow ref_tw2;
      ref_tw2.tokens = {path2[0], path2[1], path2[2], path2[3], 7, 8, 9, 10};
      ref_tw2.parent = {-1,       0,        1,        2,        0, 0, 0, 0};
      vtq_eng.evaluate_tree(ref_tw2, ref_am.data(), nullptr, nullptr);
      vtq_eng.commit_tree_path(ref_acc);
      std::vector<float> ref_tree_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_tree_logits.data() + i * 256);
      }

      // Reference 2: sequential `decode_one` (`m1` kernel -> cross-kernel KL < 1e-4).
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      for (int32_t tk : path1) (void)vtq_eng.decode_one(tk, nullptr);
      for (int32_t tk : path2) (void)vtq_eng.decode_one(tk, nullptr);
      std::vector<float> ref_seq_logits(probe.size() * 256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], ref_seq_logits.data() + i * 256);
      }

      // Test: multi-branch tree commit with non-contiguous Global-KV indices `{0, 2, 3, 4}` then `{0, 4, 5, 6}`:
      vtq_eng.reset_kv();
      (void)vtq_eng.prefill(v_toks, nullptr);
      engine::TreeWindow tw1;
      tw1.tokens = {path1[0], 1, path1[1], path1[2], path1[3], 2, 3, 4};
      tw1.parent = {-1,       0, 0,        2,        3,        1, 0, 6};
      std::vector<int32_t> am1(tw1.tokens.size());
      vtq_eng.evaluate_tree(tw1, am1.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc1 = {0, 2, 3, 4};
      vtq_eng.commit_tree_path(acc1);

      engine::TreeWindow tw2;
      tw2.tokens = {path2[0], 7, 8, 9, path2[1], path2[2], path2[3], 10};
      tw2.parent = {-1,       0, 1, 2, 0,        4,        5,        0};
      std::vector<int32_t> am2(tw2.tokens.size());
      vtq_eng.evaluate_tree(tw2, am2.data(), nullptr, nullptr);
      const std::array<int32_t, 4> acc2 = {0, 4, 5, 6};
      vtq_eng.commit_tree_path(acc2);

      double max_tree_kl = 0.0, max_seq_kl = 0.0;
      std::vector<float> test_l(256);
      for (size_t i = 0; i < probe.size(); ++i) {
        (void)vtq_eng.decode_one(probe[i], test_l.data());
        max_tree_kl = std::max(max_tree_kl,
                               kl_divergence_logits(ref_tree_logits.data() + i * 256, test_l.data(), 256));
        max_seq_kl = std::max(max_seq_kl,
                              kl_divergence_logits(ref_seq_logits.data() + i * 256, test_l.data(), 256));
      }
      const bool ok_commit = (max_tree_kl < 1e-5) && (max_seq_kl < 1e-4);
      if (!ok_commit) ++failures;
      std::printf(" [%s] Global-KV Multi-Branch Commit Race Regression ({0,2,3,4}+{0,4,5,6}): tree_KL=%.2e, seq_KL=%.2e\n",
                  ok_commit ? "PASS" : "FAIL", max_tree_kl, max_seq_kl);
    }

    // GPU Zero-Full-Vocab-D2H Top-20 (`launch_logit_softcap_and_topk20`) Bit-Exact Parity Check (`M=4, V=202048`):
    {
      const int M_tk = 4;
      const int V_tk = 202048;
      std::vector<float> h_log(static_cast<size_t>(M_tk) * V_tk);
      for (float& v : h_log) v = nd(rng) * 3.0f;
      // Inject exact tie pair to verify ascending token-ID tie-breaking!
      h_log[1234] = 25.0f;
      h_log[99999] = 25.0f;
      float *d_log = nullptr, *d_s1v = nullptr, *d_ov = nullptr;
      int32_t *d_s1i = nullptr, *d_oi = nullptr, *d_am = nullptr;
      (void)cudaMalloc(&d_log, h_log.size() * sizeof(float));
      (void)cudaMalloc(&d_s1v, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_s1i, static_cast<size_t>(M_tk) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_ov, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(float));
      (void)cudaMalloc(&d_oi, static_cast<size_t>(M_tk) * kern::gpu::kTopK20 * sizeof(int32_t));
      (void)cudaMalloc(&d_am, static_cast<size_t>(M_tk) * sizeof(int32_t));
      (void)cudaMemcpy(d_log, h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice);
      kern::gpu::launch_logit_softcap_and_topk20(nullptr, d_log, M_tk, V_tk, /*softcap=*/30.0f, /*mult=*/0.8f,
                                                 /*need_scaled_logits=*/false, d_s1v, d_s1i, d_ov, d_oi, d_am);
      (void)cudaDeviceSynchronize();
      std::vector<float> h_ov(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_oi(static_cast<size_t>(M_tk) * kern::gpu::kTopK20);
      std::vector<int32_t> h_am(static_cast<size_t>(M_tk));
      (void)cudaMemcpy(h_ov.data(), d_ov, h_ov.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_oi.data(), d_oi, h_oi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_am.data(), d_am, h_am.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaFree(d_log); (void)cudaFree(d_s1v); (void)cudaFree(d_s1i);
      (void)cudaFree(d_ov); (void)cudaFree(d_oi); (void)cudaFree(d_am);

      int tk_mismatches = 0;
      float tk_max_vdiff = 0.0f;
      for (int m = 0; m < M_tk; ++m) {
        std::vector<std::pair<float, int32_t>> ref_row(static_cast<size_t>(V_tk));
        for (int i = 0; i < V_tk; ++i) {
          float v = h_log[static_cast<size_t>(m) * V_tk + i] * 0.8f;
          v = 30.0f * std::tanh(v / 30.0f);
          ref_row[static_cast<size_t>(i)] = {v, i};
        }
        std::partial_sort(ref_row.begin(), ref_row.begin() + kern::gpu::kTopK20, ref_row.end(),
                          [](const auto& a, const auto& b) {
                            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                          });
        if (h_am[static_cast<size_t>(m)] != ref_row[0].second) ++tk_mismatches;
        for (int k = 0; k < kern::gpu::kTopK20; ++k) {
          const int32_t gi = h_oi[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          const float gv = h_ov[static_cast<size_t>(m) * kern::gpu::kTopK20 + k];
          if (gi != ref_row[static_cast<size_t>(k)].second) ++tk_mismatches;
          tk_max_vdiff = std::max(tk_max_vdiff, std::fabs(gv - ref_row[static_cast<size_t>(k)].first));
        }
      }
      const bool ok_tk = (tk_mismatches == 0) && (tk_max_vdiff < 1e-5f);
      if (!ok_tk) ++failures;
      std::printf(" [%s] GPU Top-20 Relaxed Verifier (M=%d, V=%d, softcap=30, ties): id_mm=%d/84, max_vdiff=%.1e\n",
                  ok_tk ? "PASS" : "FAIL", M_tk, V_tk, tk_mismatches, tk_max_vdiff);
    }

    // ---- Suite 7: Native FITQ 1.0 (`.fitq`) Kernel Suite (all 7 codes t2..t6, plain8, rot_a8, inv_rot_out, LM-argmax) ----
    {
      const int f1_fails = vx::mistral5::fitq1::run_fitq1_synthetic_kcheck(device);
      if (f1_fails != 0) ++failures;
      std::printf(" [%s] Native FITQ 1.0 (.fitq) Ampere GPU Kernel Suite: %d failure(s)\n",
                  f1_fails == 0 ? "PASS" : "FAIL", f1_fails);
    }

    // ---- Suite 8: Native FITQ 1.0 Bit-Exact 3-Way Horizontal FFN Slicing + Fitq1DenseFfnCpuPool (Compressed & Pre-Unpacked u8) ----
    for (const auto f1_case : std::array<std::pair<vx::fitq::CodeType, const char*>, 2>{
             {{vx::fitq::CodeType::T3P5, "t3p5/maddubs"}, {vx::fitq::CodeType::T2P5, "t2p5/u8-i16"}}}) {
      const int H = 512;
      const int FF = 1536;  // 3 x 512 (exact rot_block = 512 slices: VRAM=512, DMA=512, CPU=512!)
      const int rot_in = 512;
      const int rot_out = 128;
      const uint8_t code = (f1_case.first == vx::fitq::CodeType::T3P5)
                               ? vx::mistral5::fitq1::kCodeT3P5
                               : vx::mistral5::fitq1::kCodeT2P5;
      const auto* cs = vx::fitq::code_spec(f1_case.first);
      const float unit = 0.025f;

      std::mt19937 f1_rng(20261220u + static_cast<uint32_t>(code));
      auto make_packed_mat = [&](int M_r, int K_c, const std::vector<uint32_t>& sin) {
        (void)sin;
        fitq::Fitq1MatrixView v;
        v.kind = vx::fitq::StorageKind::Packed;
        v.code = code;
        v.nrows = M_r;
        v.ncols = K_c;
        v.rot_in = rot_in;
        v.rot_out = rot_out;
        v.unit = unit;
        v.c256 = cs->c256;
        v.tile_words = cs->W;
        return v;
      };

      std::vector<uint32_t> sin_gu(static_cast<size_t>(H / 32));
      std::vector<uint32_t> sin_dn(static_cast<size_t>(FF / 32));
      std::vector<uint32_t> os_gu(static_cast<size_t>(FF / 32));
      std::vector<uint32_t> os_dn(static_cast<size_t>(H / 32));
      for (auto& w : sin_gu) w = f1_rng();
      for (auto& w : sin_dn) w = f1_rng();
      for (auto& w : os_gu) w = f1_rng();
      for (auto& w : os_dn) w = f1_rng();

      const size_t gu_st_words = static_cast<size_t>(FF / 16) * static_cast<size_t>(H / 16) * static_cast<size_t>(cs->W);
      const size_t dn_st_words = static_cast<size_t>(H / 16) * static_cast<size_t>(FF / 16) * static_cast<size_t>(cs->W);
      std::vector<uint32_t> g_st(gu_st_words), u_st(gu_st_words), d_st(dn_st_words);
      for (auto& w : g_st) w = f1_rng();
      for (auto& w : u_st) w = f1_rng();
      for (auto& w : d_st) w = f1_rng();

      // Half-precision positive scales (~0.02 .. 0.05)
      auto make_srow = [&](int n) {
        std::vector<uint16_t> sr(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
          const float sv = 0.02f + 0.01f * static_cast<float>((i * 7) % 13) / 13.0f;
          __half h = __float2half(sv);
          std::memcpy(&sr[static_cast<size_t>(i)], &h, 2);
        }
        return sr;
      };
      auto g_sr = make_srow(FF);
      auto u_sr = make_srow(FF);
      auto d_sr = make_srow(H);

      fitq::Fitq1MatrixView mv_g = make_packed_mat(FF, H, sin_gu);
      mv_g.streams = g_st.data(); mv_g.s_row = g_sr.data(); mv_g.out_signs = os_gu.data(); mv_g.sign_in = sin_gu.data();
      fitq::Fitq1MatrixView mv_u = make_packed_mat(FF, H, sin_gu);
      mv_u.streams = u_st.data(); mv_u.s_row = u_sr.data(); mv_u.out_signs = os_gu.data(); mv_u.sign_in = sin_gu.data();
      fitq::Fitq1MatrixView mv_d = make_packed_mat(H, FF, sin_dn);
      mv_d.streams = d_st.data(); mv_d.s_row = d_sr.data(); mv_d.out_signs = os_dn.data(); mv_d.sign_in = sin_dn.data();

      const int n_gpu = 1024;
      const int n_cpu = 512;
      std::vector<uint32_t> g_st_gpu(fitq::packed_row_slice_streams_bytes(mv_g, n_gpu) / 4);
      std::vector<uint16_t> g_sr_gpu(static_cast<size_t>(n_gpu));
      std::vector<uint32_t> g_os_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_row_slice(mv_g, 0, n_gpu, g_st_gpu.data(), g_sr_gpu.data(), g_os_gpu.data());

      std::vector<uint32_t> u_st_gpu(fitq::packed_row_slice_streams_bytes(mv_u, n_gpu) / 4);
      std::vector<uint16_t> u_sr_gpu(static_cast<size_t>(n_gpu));
      std::vector<uint32_t> u_os_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_row_slice(mv_u, 0, n_gpu, u_st_gpu.data(), u_sr_gpu.data(), u_os_gpu.data());

      std::vector<uint32_t> d_st_gpu(fitq::packed_col_slice_streams_bytes(mv_d, n_gpu) / 4);
      std::vector<uint32_t> d_si_gpu(static_cast<size_t>(n_gpu / 32));
      fitq::copy_packed_col_slice(mv_d, 0, n_gpu, d_st_gpu.data(), d_si_gpu.data());

      std::vector<uint32_t> g_st_cpu(fitq::packed_row_slice_streams_bytes(mv_g, n_cpu) / 4);
      std::vector<uint16_t> g_sr_cpu(static_cast<size_t>(n_cpu));
      std::vector<uint32_t> g_os_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_row_slice(mv_g, n_gpu, n_cpu, g_st_cpu.data(), g_sr_cpu.data(), g_os_cpu.data());

      std::vector<uint32_t> u_st_cpu(fitq::packed_row_slice_streams_bytes(mv_u, n_cpu) / 4);
      std::vector<uint16_t> u_sr_cpu(static_cast<size_t>(n_cpu));
      std::vector<uint32_t> u_os_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_row_slice(mv_u, n_gpu, n_cpu, u_st_cpu.data(), u_sr_cpu.data(), u_os_cpu.data());

      std::vector<uint32_t> d_st_cpu(fitq::packed_col_slice_streams_bytes(mv_d, n_cpu) / 4);
      std::vector<uint32_t> d_si_cpu(static_cast<size_t>(n_cpu / 32));
      fitq::copy_packed_col_slice(mv_d, n_gpu, n_cpu, d_st_cpu.data(), d_si_cpu.data());

      // Pre-unpacked row-major uint8_t weights for CPU slice (must be bit-identical to compressed CPU path!)
      const auto cpu_isa = vx::mistral5::fitq1_cpu::select_cpu_isa();
      std::vector<uint8_t> g_u8_cpu(static_cast<size_t>(n_cpu) * H);
      std::vector<uint8_t> u_u8_cpu(static_cast<size_t>(n_cpu) * H);
      std::vector<uint8_t> d_u8_cpu(static_cast<size_t>(H) * n_cpu);
      vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(code, g_st_cpu.data(), n_cpu, H, g_u8_cpu.data(), cpu_isa, 4);
      vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(code, u_st_cpu.data(), n_cpu, H, u_u8_cpu.data(), cpu_isa, 4);
      vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(code, d_st_cpu.data(), H, n_cpu, d_u8_cpu.data(), cpu_isa, 4);

      const int R_f1 = 16;
      std::vector<float> h_x_f1(static_cast<size_t>(R_f1) * H);
      for (float& v : h_x_f1) v = nd(f1_rng) * 4.0f;

      auto dev_up = [](const auto& vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        T* p = nullptr;
        (void)cudaMalloc(&p, vec.size() * sizeof(T));
        (void)cudaMemcpy(p, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice);
        return p;
      };
      float* d_xf1 = dev_up(h_x_f1);
      uint32_t* d_sin_gu = dev_up(sin_gu);
      uint32_t* d_sin_dn = dev_up(sin_dn);
      uint32_t* d_os_gu = dev_up(os_gu);
      uint32_t* d_os_dn = dev_up(os_dn);
      uint32_t* d_gst = dev_up(g_st); uint16_t* d_gsr = dev_up(g_sr);
      uint32_t* d_ust = dev_up(u_st); uint16_t* d_usr = dev_up(u_sr);
      uint32_t* d_dst = dev_up(d_st); uint16_t* d_dsr = dev_up(d_sr);
      uint32_t* d_gst_g = dev_up(g_st_gpu); uint16_t* d_gsr_g = dev_up(g_sr_gpu); uint32_t* d_gos_g = dev_up(g_os_gpu);
      uint32_t* d_ust_g = dev_up(u_st_gpu); uint16_t* d_usr_g = dev_up(u_sr_gpu); uint32_t* d_uos_g = dev_up(u_os_gpu);
      uint32_t* d_dst_g = dev_up(d_st_gpu); uint32_t* d_dsi_g = dev_up(d_si_gpu);

      int8_t* d_xi8 = nullptr; float* d_xs = nullptr; int32_t* d_xsum = nullptr;
      int8_t* d_hi8 = nullptr; float* d_hs = nullptr; int32_t* d_hsum = nullptr;
      float *d_g = nullptr, *d_u = nullptr, *d_y_full = nullptr, *d_y_gpu = nullptr;
      (void)cudaMalloc(&d_xi8, static_cast<size_t>(R_f1) * H);
      (void)cudaMalloc(&d_xs, static_cast<size_t>(R_f1) * sizeof(float));
      (void)cudaMalloc(&d_xsum, static_cast<size_t>(R_f1) * sizeof(int32_t));
      (void)cudaMalloc(&d_hi8, static_cast<size_t>(R_f1) * FF);
      (void)cudaMalloc(&d_hs, static_cast<size_t>(R_f1) * sizeof(float));
      (void)cudaMalloc(&d_hsum, static_cast<size_t>(R_f1) * sizeof(int32_t));
      (void)cudaMalloc(&d_g, static_cast<size_t>(R_f1) * FF * sizeof(float));
      (void)cudaMalloc(&d_u, static_cast<size_t>(R_f1) * FF * sizeof(float));
      (void)cudaMalloc(&d_y_full, static_cast<size_t>(R_f1) * H * sizeof(float));
      (void)cudaMalloc(&d_y_gpu, static_cast<size_t>(R_f1) * H * sizeof(float));

      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(d_xf1, d_sin_gu, R_f1, H, rot_in, false, 0.0f,
                                                  d_xi8, d_xs, d_xsum, nullptr, nullptr);
      // Full GPU reference FFN
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_gst, d_gsr, d_os_gu, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, FF, H, FF, false, false, false, d_g, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_ust, d_usr, d_os_gu, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, FF, H, FF, false, false, false, d_u, nullptr, nullptr);
      kern::gpu::k_glu_activate<<<(R_f1 * FF + 255) / 256, 256>>>(d_g, d_u, R_f1 * FF, false, d_g);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(d_g, d_sin_dn, R_f1, FF, rot_in, false, 0.0f,
                                                  d_hi8, d_hs, d_hsum, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_dst, d_dsr, d_os_dn, unit, cs->c256, rot_out, d_hi8, d_hs, d_hsum, nullptr,
          R_f1, H, FF, H, false, false, false, d_y_full, nullptr, nullptr);

      // Sliced GPU part [0..1024)
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_gst_g, d_gsr_g, d_gos_g, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, n_gpu, H, n_gpu, false, false, false, d_g, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_ust_g, d_usr_g, d_uos_g, unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
          R_f1, n_gpu, H, n_gpu, false, false, false, d_u, nullptr, nullptr);
      kern::gpu::k_glu_activate<<<(R_f1 * n_gpu + 255) / 256, 256>>>(d_g, d_u, R_f1 * n_gpu, false, d_g);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(d_g, d_dsi_g, R_f1, n_gpu, rot_in, false, 0.0f,
                                                  d_hi8, d_hs, d_hsum, nullptr, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          code, d_dst_g, d_dsr, d_os_dn, unit, cs->c256, rot_out, d_hi8, d_hs, d_hsum, nullptr,
          R_f1, H, n_gpu, H, false, false, false, d_y_gpu, nullptr, nullptr);
      (void)cudaDeviceSynchronize();

      std::vector<int8_t> h_xi8(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_xs(static_cast<size_t>(R_f1));
      std::vector<int32_t> h_xsum(static_cast<size_t>(R_f1));
      std::vector<float> h_y_full(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_y_gpu(static_cast<size_t>(R_f1) * H);
      std::vector<float> h_y_cpu_cmp(static_cast<size_t>(R_f1) * H, 0.0f);
      std::vector<float> h_y_cpu_u8(static_cast<size_t>(R_f1) * H, 0.0f);
      std::vector<float> h_y_cpu_cmp1(static_cast<size_t>(H), 0.0f);
      std::vector<float> h_y_cpu_u8_1(static_cast<size_t>(H), 0.0f);
      (void)cudaMemcpy(h_xi8.data(), d_xi8, h_xi8.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_xs.data(), d_xs, h_xs.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_xsum.data(), d_xsum, h_xsum.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y_full.data(), d_y_full, h_y_full.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(h_y_gpu.data(), d_y_gpu, h_y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

      vx::mistral5::fitq1_cpu::Fitq1DenseFfnCpuPool pool(4, {}, cpu_isa);
      vx::mistral5::fitq1_cpu::DenseFfnJob job;
      job.gate_streams = g_st_cpu.data(); job.gate_s_row = g_sr_cpu.data(); job.gate_out_signs = g_os_cpu.data();
      job.gate_unit = unit; job.gate_c256 = cs->c256; job.gate_code = code; job.gate_rot_out = rot_out;
      job.up_streams = u_st_cpu.data(); job.up_s_row = u_sr_cpu.data(); job.up_out_signs = u_os_cpu.data();
      job.up_unit = unit; job.up_c256 = cs->c256; job.up_code = code; job.up_rot_out = rot_out;
      job.dn_streams = d_st_cpu.data(); job.dn_s_row = d_sr.data(); job.dn_out_signs = os_dn.data();
      job.dn_sign_in = d_si_cpu.data(); job.dn_unit = unit; job.dn_c256 = cs->c256; job.dn_code = code;
      job.dn_rot_in = rot_in; job.dn_rot_out = rot_out;
      job.x_i8 = h_xi8.data(); job.x_scale = h_xs.data(); job.x_sum = h_xsum.data();
      job.R = R_f1; job.n_embd = H; job.n_cpu = n_cpu; job.is_geglu = false;
      job.ld_y = H;

      // 1) Compressed CPU path (R=8 and R=1)
      job.y_out = h_y_cpu_cmp.data();
      pool.submit(job);
      (void)pool.wait();
      job.R = 1;
      job.y_out = h_y_cpu_cmp1.data();
      pool.submit(job);
      (void)pool.wait();

      // 2) Pre-unpacked zero-decode u8 CPU path (R=8 and R=1)
      job.gate_u8 = g_u8_cpu.data();
      job.up_u8 = u_u8_cpu.data();
      job.dn_u8 = d_u8_cpu.data();
      job.R = R_f1;
      job.y_out = h_y_cpu_u8.data();
      pool.submit(job);
      (void)pool.wait();
      job.R = 1;
      job.y_out = h_y_cpu_u8_1.data();
      pool.submit(job);
      (void)pool.wait();

      float max_u8_diff_r8 = 0.0f, max_u8_diff_r1 = 0.0f;
      for (size_t i = 0; i < h_y_cpu_cmp.size(); ++i) {
        max_u8_diff_r8 = std::max(max_u8_diff_r8, std::fabs(h_y_cpu_cmp[i] - h_y_cpu_u8[i]));
      }
      for (size_t i = 0; i < h_y_cpu_cmp1.size(); ++i) {
        max_u8_diff_r1 = std::max(max_u8_diff_r1, std::fabs(h_y_cpu_cmp1[i] - h_y_cpu_u8_1[i]));
      }

      std::vector<float> h_y_comb(h_y_full.size());
      for (size_t i = 0; i < h_y_full.size(); ++i) h_y_comb[i] = h_y_gpu[i] + h_y_cpu_u8[i];
      const double cos_f1_3way = cosine_similarity(h_y_comb, h_y_full);
      const bool ok_f1_3way = (cos_f1_3way > 0.9999) && (max_u8_diff_r8 < 1e-5f) && (max_u8_diff_r1 < 1e-5f);
      if (!ok_f1_3way) ++failures;
      std::printf(" [%s] FITQ 1.0 3-Way FFN (%s, R=1/%d, rot=512): cos=%.6f, u8_diff(R=1/8)=%.1e/%.1e\n",
                  ok_f1_3way ? "PASS" : "FAIL", f1_case.second, R_f1, cos_f1_3way, max_u8_diff_r1, max_u8_diff_r8);

      (void)cudaFree(d_xf1); (void)cudaFree(d_sin_gu); (void)cudaFree(d_sin_dn);
      (void)cudaFree(d_os_gu); (void)cudaFree(d_os_dn);
      (void)cudaFree(d_gst); (void)cudaFree(d_gsr); (void)cudaFree(d_ust); (void)cudaFree(d_usr);
      (void)cudaFree(d_dst); (void)cudaFree(d_dsr);
      (void)cudaFree(d_gst_g); (void)cudaFree(d_gsr_g); (void)cudaFree(d_gos_g);
      (void)cudaFree(d_ust_g); (void)cudaFree(d_usr_g); (void)cudaFree(d_uos_g);
      (void)cudaFree(d_dst_g); (void)cudaFree(d_dsi_g);
      (void)cudaFree(d_xi8); (void)cudaFree(d_xs); (void)cudaFree(d_xsum);
      (void)cudaFree(d_hi8); (void)cudaFree(d_hs); (void)cudaFree(d_hsum);
      (void)cudaFree(d_g); (void)cudaFree(d_u); (void)cudaFree(d_y_full); (void)cudaFree(d_y_gpu);
    }

    // Large-K (K=6656, rot_in=512) warp-register `cta_rot512_a8_large_k` bit-exact parity vs exact FP32 rotation:
    {
      const int R_rk = 4, K_rk = 6656;
      std::mt19937 rk_rng(777888);
      std::vector<float> hx(static_cast<size_t>(R_rk) * K_rk);
      for (float& v : hx) v = nd(rk_rng) * 3.0f;
      std::vector<uint32_t> hsin(static_cast<size_t>(K_rk / 32));
      for (uint32_t& w : hsin) w = rk_rng();
      float *dx = nullptr, *df32 = nullptr, *d_f32_ref = nullptr, *d_sc = nullptr;
      uint32_t* dsin = nullptr;
      int8_t* di8 = nullptr;
      int32_t* dsum = nullptr;
      (void)cudaMalloc(&dx, hx.size() * sizeof(float));
      (void)cudaMalloc(&df32, hx.size() * sizeof(float));
      (void)cudaMalloc(&d_f32_ref, hx.size() * sizeof(float));
      (void)cudaMalloc(&dsin, hsin.size() * sizeof(uint32_t));
      (void)cudaMalloc(&di8, hx.size());
      (void)cudaMalloc(&d_sc, R_rk * sizeof(float));
      (void)cudaMalloc(&dsum, R_rk * sizeof(int32_t));
      (void)cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
      (void)cudaMemcpy(dsin, hsin.data(), hsin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(dx, dsin, R_rk, K_rk, 512, false, 0.0f, di8, d_sc, dsum, df32, nullptr);
      vx::mistral5::fitq1::launch_m5_fitq1_rot_f32(dx, dsin, R_rk, K_rk, 512, false, 0.0f, d_f32_ref, nullptr);
      (void)cudaDeviceSynchronize();
      std::vector<int8_t> hi8(hx.size());
      std::vector<float> hsc(R_rk), href(hx.size());
      std::vector<int32_t> hsum(R_rk);
      (void)cudaMemcpy(hi8.data(), di8, hi8.size(), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hsc.data(), d_sc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(hsum.data(), dsum, hsum.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
      (void)cudaMemcpy(href.data(), d_f32_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost);
      int max_qdiff = 0;
      int sum_mm = 0;
      for (int r = 0; r < R_rk; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < K_rk; ++c) amax = std::max(amax, std::fabs(href[static_cast<size_t>(r) * K_rk + c]));
        const float inv = 127.0f / std::max(amax, 1e-8f);
        int32_t sref = 0;
        for (int c = 0; c < K_rk; ++c) {
          const int qref = std::clamp(static_cast<int>(std::lrintf(href[static_cast<size_t>(r) * K_rk + c] * inv)), -127, 127);
          const int qgot = static_cast<int>(hi8[static_cast<size_t>(r) * K_rk + c]);
          max_qdiff = std::max(max_qdiff, std::abs(qref - qgot));
          sref += qgot;
        }
        if (sref != hsum[static_cast<size_t>(r)]) ++sum_mm;
      }
      const bool ok_rk = (max_qdiff <= 1) && (sum_mm == 0);
      if (!ok_rk) ++failures;
      std::printf(" [%s] FITQ 1.0 Large-K Warp-Reg rot512_a8 (K=%d, R=%d): max_qdiff=%d, sum_mm=%d\n",
                  ok_rk ? "PASS" : "FAIL", K_rk, R_rk, max_qdiff, sum_mm);
      (void)cudaFree(dx); (void)cudaFree(df32); (void)cudaFree(d_f32_ref);
      (void)cudaFree(dsin); (void)cudaFree(di8); (void)cudaFree(d_sc); (void)cudaFree(dsum);
    }
  }

  std::printf("================================================================================\n");
  std::printf(" kcheck summary: %d failure(s)\n", failures);
  std::printf("================================================================================\n");
  return failures == 0 ? 0 : 1;
}

}  // namespace axd::cli
