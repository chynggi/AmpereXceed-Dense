#pragma once
// Reference dequantizers and host helpers for AmpereXceed-Dense:
// Supports all 28 standard GGML formats (F32, F16, BF16, Q4_0..Q8_1, Q1_0, Q2_0, Q2_K..Q8_K,
// IQ1_S..IQ4_XS, TQ1_0, TQ2_0), MXFP4, GGML_NVFP4, FITQ_T2..FITQ_T5, and VTQ_T2..VTQ_T5.
#include <cstddef>
#include <cstdint>

namespace vx::quant {

// Convert IEEE-754 binary16 <-> float32 and bfloat16 <-> float32 on host.
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);
uint16_t fp32_to_bf16(float f);

// Returns true if host dequant_row supports `type`.
bool can_dequant_type(uint32_t type);

// Returns true if GPU dense linear projection kernels support `type`.
bool can_gpu_linear_type(uint32_t type);

// Byte stride of one row of `ncols` elements in format `type`. Throws vx::Error if unsupported or misaligned.
size_t row_bytes(uint32_t type, int ncols);

// Dequantizes one contiguous row of `ncols` elements into `dst[0..ncols)`.
void dequant_row(uint32_t type, const uint8_t* src, int ncols, float* dst);

// Quantizes one FP32 row (`ncols` multiple of 32) to Q8_0 (34 bytes per 32 elems).
void quantize_row_q8_0(const float* src, int ncols, uint8_t* dst);

// Lightweight deterministic host FITQ-128 block encoder (greedy coordinate pass) for CPU-only host CTests
// when running without a CUDA device. Production quantization uses CUDA fitq128_encode_f32 (beam + ring 1-opt).
void encode_fitq128_host_test(uint32_t type, const float* src, int ncols, uint8_t* dst);

}  // namespace vx::quant
