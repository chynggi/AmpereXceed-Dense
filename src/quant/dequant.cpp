#include "quant/dequant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/fitq.h"
#include "quant/vtq.h"

namespace vx::quant {

float fp16_to_fp32(uint16_t h) {
  return fitq::f16_to_f32(h);
}

uint16_t fp32_to_fp16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    const uint32_t half_bit = 1u << (shift - 1);
    uint32_t sub = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | sub);
  }
  if (exp >= 31) {
    if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float bf16_to_fp32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

uint16_t fp32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

bool can_dequant_type(uint32_t type) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q4_0:
    case GgmlType::Q4_1:
    case GgmlType::Q5_0:
    case GgmlType::Q5_1:
    case GgmlType::Q8_0:
    case GgmlType::Q2_K:
    case GgmlType::Q3_K:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::IQ4_NL:
    case GgmlType::IQ4_XS:
    case GgmlType::FITQ_T2:
    case GgmlType::FITQ_T2P5:
    case GgmlType::FITQ_T3:
    case GgmlType::FITQ_T3P5:
    case GgmlType::FITQ_T4:
    case GgmlType::FITQ_T5:
    case GgmlType::VTQ_T2:
    case GgmlType::VTQ_T2P5:
    case GgmlType::VTQ_T3:
    case GgmlType::VTQ_T3P5:
    case GgmlType::VTQ_T4:
    case GgmlType::VTQ_T5:
      return true;
    default:
      return false;
  }
}

size_t row_bytes(uint32_t type, int ncols) {
  if (ncols < 0) fail("quant::row_bytes: negative ncols={}", ncols);
  auto ti = ggml_type_info(type);
  if (!ti.has_value()) fail("quant::row_bytes: unknown ggml type {}", type);
  if (static_cast<uint32_t>(ncols) % ti->block_elems != 0) {
    fail("quant::row_bytes: ncols={} is not divisible by block_elems={} for {}",
         ncols, ti->block_elems, ti->name);
  }
  return (static_cast<size_t>(ncols) / ti->block_elems) * ti->block_bytes;
}

void dequant_row(uint32_t type, const uint8_t* src, int ncols, float* dst) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::F32: {
      std::memcpy(dst, src, static_cast<size_t>(ncols) * sizeof(float));
      return;
    }
    case GgmlType::F16: {
      for (int i = 0; i < ncols; ++i) {
        dst[i] = fp16_to_fp32(fitq::rd_u16_le(src + 2 * static_cast<size_t>(i)));
      }
      return;
    }
    case GgmlType::BF16: {
      for (int i = 0; i < ncols; ++i) {
        dst[i] = bf16_to_fp32(fitq::rd_u16_le(src + 2 * static_cast<size_t>(i)));
      }
      return;
    }
    case GgmlType::Q8_0: {
      if (ncols % 32 != 0) fail("dequant_row Q8_0: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) {
          dst[b * 32 + j] = static_cast<float>(qs[j]) * d;
        }
      }
      return;
    }
    case GgmlType::Q4_0: {
      if (ncols % 32 != 0) fail("dequant_row Q4_0: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
          const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
          const int hi = static_cast<int>(qs[j] >> 4) - 8;
          dst[b * 32 + j] = static_cast<float>(lo) * d;
          dst[b * 32 + j + 16] = static_cast<float>(hi) * d;
        }
      }
      return;
    }
    case GgmlType::Q4_1: {
      if (ncols % 32 != 0) fail("dequant_row Q4_1: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 20;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const float m = fp16_to_fp32(fitq::rd_u16_le(blk + 2));
        const uint8_t* qs = blk + 4;
        for (int j = 0; j < 16; ++j) {
          dst[b * 32 + j] = static_cast<float>(qs[j] & 0x0Fu) * d + m;
          dst[b * 32 + j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
        }
      }
      return;
    }
    case GgmlType::Q5_0: {
      if (ncols % 32 != 0) fail("dequant_row Q5_0: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 22;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const uint32_t qh = fitq::rd_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; ++j) {
          const uint32_t xh0 = ((qh >> j) & 1u) << 4;
          const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
          const int lo = static_cast<int>((qs[j] & 0x0Fu) | xh0) - 16;
          const int hi = static_cast<int>((qs[j] >> 4) | xh1) - 16;
          dst[b * 32 + j] = static_cast<float>(lo) * d;
          dst[b * 32 + j + 16] = static_cast<float>(hi) * d;
        }
      }
      return;
    }
    case GgmlType::Q5_1: {
      if (ncols % 32 != 0) fail("dequant_row Q5_1: ncols={} % 32 != 0", ncols);
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 24;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const float m = fp16_to_fp32(fitq::rd_u16_le(blk + 2));
        const uint32_t qh = fitq::rd_u32_le(blk + 4);
        const uint8_t* qs = blk + 8;
        for (int j = 0; j < 16; ++j) {
          const uint32_t xh0 = ((qh >> j) & 1u) << 4;
          const uint32_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
          dst[b * 32 + j] = static_cast<float>((qs[j] & 0x0Fu) | xh0) * d + m;
          dst[b * 32 + j + 16] = static_cast<float>((qs[j] >> 4) | xh1) * d + m;
        }
      }
      return;
    }
    case GgmlType::Q2_K: {
      if (ncols % 256 != 0) fail("dequant_row Q2_K: ncols={} % 256 != 0", ncols);
      const int nb = ncols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 84;
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
        const float dall = fp16_to_fp32(fitq::rd_u16_le(blk + 80));
        const float dmin = fp16_to_fp32(fitq::rd_u16_le(blk + 82));
        float* y = dst + b * 256;
        for (int n = 0; n < 2; ++n) {
          for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            for (int l = 0; l < 32; ++l) {
              const uint8_t s = sc[8 * n + 2 * j + (l >> 4)];
              const uint8_t q = static_cast<uint8_t>((qs[32 * n + l] >> shift) & 3u);
              *y++ = dall * static_cast<float>(s & 0x0Fu) * static_cast<float>(q) -
                     dmin * static_cast<float>(s >> 4);
            }
          }
        }
      }
      return;
    }
    case GgmlType::Q3_K: {
      if (ncols % 256 != 0) fail("dequant_row Q3_K: ncols={} % 256 != 0", ncols);
      const int nb = ncols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 110;
        const uint8_t* hm = blk;
        const uint8_t* qs = blk + 32;
        const uint8_t* sc = blk + 96;
        const float dall = fp16_to_fp32(fitq::rd_u16_le(blk + 108));
        auto unpack_sc = [&](int is) -> int {
          if (is < 4) return static_cast<int>((sc[is] & 0x0Fu) | (((sc[is + 8] >> 0) & 3u) << 4));
          if (is < 8) return static_cast<int>((sc[is] & 0x0Fu) | (((sc[is + 4] >> 2) & 3u) << 4));
          if (is < 12) return static_cast<int>((sc[is - 8] >> 4) | (((sc[is + 0] >> 4) & 3u) << 4));
          return static_cast<int>((sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3u) << 4));
        };
        float* y = dst + b * 256;
        for (int sub = 0; sub < 8; ++sub) {
          const int n = sub >> 2;
          const int shift = 2 * (sub & 3);
          const uint8_t m = static_cast<uint8_t>(1u << sub);
          const float dl0 = dall * static_cast<float>(unpack_sc(2 * sub + 0) - 32);
          const float dl1 = dall * static_cast<float>(unpack_sc(2 * sub + 1) - 32);
          for (int l = 0; l < 32; ++l) {
            const float dl = (l < 16) ? dl0 : dl1;
            const int q = static_cast<int>((qs[32 * n + l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
            *y++ = dl * static_cast<float>(q);
          }
        }
      }
      return;
    }
    case GgmlType::Q4_K: {
      if (ncols % 256 != 0) fail("dequant_row Q4_K: ncols={} % 256 != 0", ncols);
      const int nb = ncols / 256;
      auto scale_min_k4 = [](int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) {
        if (j < 4) {
          d_out = static_cast<uint8_t>(q[j] & 63u);
          m_out = static_cast<uint8_t>(q[j + 4] & 63u);
        } else {
          d_out = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
          m_out = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
      };
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 144;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const float mn = fp16_to_fp32(fitq::rd_u16_le(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        float* y = dst + b * 256;
        for (int is = 0; is < 8; is += 2) {
          uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
          scale_min_k4(is + 0, sc, s0, m0);
          scale_min_k4(is + 1, sc, s1, m1);
          const float d1 = d * static_cast<float>(s0);
          const float m1_f = mn * static_cast<float>(m0);
          const float d2 = d * static_cast<float>(s1);
          const float m2_f = mn * static_cast<float>(m1);
          for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - m1_f;
          for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2_f;
          q += 32;
        }
      }
      return;
    }
    case GgmlType::Q5_K: {
      if (ncols % 256 != 0) fail("dequant_row Q5_K: ncols={} % 256 != 0", ncols);
      const int nb = ncols / 256;
      auto scale_min_k4 = [](int j, const uint8_t* q, uint8_t& d_out, uint8_t& m_out) {
        if (j < 4) {
          d_out = static_cast<uint8_t>(q[j] & 63u);
          m_out = static_cast<uint8_t>(q[j + 4] & 63u);
        } else {
          d_out = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
          m_out = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
      };
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 176;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const float mn = fp16_to_fp32(fitq::rd_u16_le(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        float* y = dst + b * 256;
        uint8_t u1 = 1u, u2 = 2u;
        for (int is = 0; is < 8; is += 2) {
          uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
          scale_min_k4(is + 0, sc, s0, m0);
          scale_min_k4(is + 1, sc, s1, m1);
          const float d1 = d * static_cast<float>(s0);
          const float m1_f = mn * static_cast<float>(m0);
          const float d2 = d * static_cast<float>(s1);
          const float m2_f = mn * static_cast<float>(m1);
          for (int l = 0; l < 32; ++l) {
            const int qv = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
            *y++ = d1 * static_cast<float>(qv) - m1_f;
          }
          for (int l = 0; l < 32; ++l) {
            const int qv = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
            *y++ = d2 * static_cast<float>(qv) - m2_f;
          }
          ql += 32;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
      }
      return;
    }
    case GgmlType::Q6_K: {
      if (ncols % 256 != 0) fail("dequant_row Q6_K: ncols={} % 256 != 0", ncols);
      const int nb = ncols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk + 208));
        float* y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
          }
          y += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return;
    }
    case GgmlType::IQ4_NL: {
      if (ncols % 32 != 0) fail("dequant_row IQ4_NL: ncols={} % 32 != 0", ncols);
      static constexpr int8_t kIq4Nl[16] = {
          -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
      const int nb = ncols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
          dst[b * 32 + j] = d * static_cast<float>(kIq4Nl[qs[j] & 0x0Fu]);
          dst[b * 32 + j + 16] = d * static_cast<float>(kIq4Nl[qs[j] >> 4]);
        }
      }
      return;
    }
    case GgmlType::IQ4_XS: {
      if (ncols % 256 != 0) fail("dequant_row IQ4_XS: ncols={} % 256 != 0", ncols);
      static constexpr int8_t kIq4Nl[16] = {
          -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
      const int nb = ncols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 136;
        const float d = fp16_to_fp32(fitq::rd_u16_le(blk));
        const uint16_t sh = fitq::rd_u16_le(blk + 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        float* y = dst + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
          const int ls = static_cast<int>(((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                          (((sh >> (2 * ib)) & 3u) << 4));
          const float dl = d * static_cast<float>(ls - 32);
          for (int j = 0; j < 16; ++j) {
            y[j] = dl * static_cast<float>(kIq4Nl[qs[j] & 0x0Fu]);
            y[j + 16] = dl * static_cast<float>(kIq4Nl[qs[j] >> 4]);
          }
          y += 32;
          qs += 16;
        }
      }
      return;
    }
    case GgmlType::FITQ_T2: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T2: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t2(src + static_cast<size_t>(b) * 34, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T2P5: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T2P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t2p5(src + static_cast<size_t>(b) * 42, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T3: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T3: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t3(src + static_cast<size_t>(b) * 50, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T3P5: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T3P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t3p5(src + static_cast<size_t>(b) * 58, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T4: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T4: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t4(src + static_cast<size_t>(b) * 66, dst + b * 128);
      }
      return;
    }
    case GgmlType::FITQ_T5: {
      if (ncols % 128 != 0) fail("dequant_row FITQ_T5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        fitq::dequant_block_fitq_t5(src + static_cast<size_t>(b) * 82, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T2: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T2: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t2(src + static_cast<size_t>(b) * 34, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T2P5: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T2P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t2p5(src + static_cast<size_t>(b) * 42, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T3: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T3: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t3(src + static_cast<size_t>(b) * 50, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T3P5: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T3P5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t3p5(src + static_cast<size_t>(b) * 58, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T4: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T4: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t4(src + static_cast<size_t>(b) * 66, dst + b * 128);
      }
      return;
    }
    case GgmlType::VTQ_T5: {
      if (ncols % 128 != 0) fail("dequant_row VTQ_T5: ncols={} % 128 != 0", ncols);
      for (int b = 0; b < ncols / 128; ++b) {
        vtq::dequant_block_vtq_t5(src + static_cast<size_t>(b) * 82, dst + b * 128);
      }
      return;
    }
    default:
      fail("dequant_row: unsupported ggml type {}", type);
  }
}

void quantize_row_q8_0(const float* src, int ncols, uint8_t* dst) {
  if (ncols % 32 != 0) fail("quantize_row_q8_0: ncols={} % 32 != 0", ncols);
  const int nb = ncols / 32;
  for (int b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const uint16_t dh = fp32_to_fp16(d);
    const float df = fp16_to_fp32(dh);
    const float id = (df > 0.0f) ? (1.0f / df) : 0.0f;
    uint8_t* blk = dst + static_cast<size_t>(b) * 34;
    blk[0] = static_cast<uint8_t>(dh & 0xFFu);
    blk[1] = static_cast<uint8_t>(dh >> 8);
    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
    for (int j = 0; j < 32; ++j) {
      int q = static_cast<int>(std::nearbyint(x[j] * id));
      q = std::clamp(q, -127, 127);
      qs[j] = static_cast<int8_t>(q);
    }
  }
}

namespace {

template <int TYPE>
void encode_blk_host_1opt(const float* x128, uint8_t* out_blk) {
  using Tr = fitq::Traits<TYPE>;
  float rot[128];
  std::memcpy(rot, x128, sizeof(rot));
  fitq::rot128_fwd(rot);

  double sq = 0.0;
  for (int i = 0; i < 128; ++i) sq += static_cast<double>(rot[i]) * rot[i];
  const float rms = static_cast<float>(std::sqrt(sq / 128.0));
  float d = rms * Tr::kDefaultUnit;
  if (d < 6.0e-8f) {
    std::memset(out_blk, 0, Tr::kBlockBytes);
    return;
  }

  uint32_t w[Tr::kW128] = {};
  // Seed pseudo-random bits deterministically from input sign pattern, then 3 rounds of bit-flip coordinate descent.
  for (int i = 0; i < Tr::kW128; ++i) {
    uint32_t seed = 0x9E3779B9u ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
    for (int k = 0; k < 4; ++k) {
      uint32_t bits = 0;
      std::memcpy(&bits, &rot[(i * 4 + k) & 127], 4);
      seed ^= bits + 0x9E3779B9u + (seed << 6) + (seed >> 2);
    }
    w[i] = seed;
  }

  auto eval_mse = [&](const uint32_t* cw, float scale) -> double {
    double err = 0.0;
    for (int t = 0; t < 32; ++t) {
      const uint32_t q = Tr::decode_step(cw, t);
      for (int v = 0; v < 4; ++v) {
        const float qf = (static_cast<float>((q >> (8 * v)) & 0xFFu) - Tr::kCentre) * scale;
        const double df = static_cast<double>(rot[4 * t + v]) - qf;
        err += df * df;
      }
    }
    return err;
  };

  // Coarse bits only in coordinate pass; fine bits solved analytically if TYPE >= FITQ_T3P5.
  const int coarse_words = (TYPE == fitq::kFITQ_T3P5) ? 6 :
                           ((TYPE == fitq::kFITQ_T4 || TYPE == fitq::kFITQ_T5) ? 8 : Tr::kW128);
  auto solve_fine = [&]() {
    if constexpr (TYPE == fitq::kFITQ_T3P5 || TYPE == fitq::kFITQ_T4) {
      for (int i = 0; i < 8; ++i) w[coarse_words + i] = 0u;
      for (int t = 0; t < 32; ++t) {
        const uint32_t q0 = Tr::decode_step(w, t);
        uint32_t fpack = 0u;
        for (int v = 0; v < 4; ++v) {
          const float base = static_cast<float>((q0 >> (8 * v)) & 0xFFu) - Tr::kCentre;
          const float target = rot[4 * t + v] / d;
          int fv = static_cast<int>(std::nearbyint((target - base) * 0.25f));
          fv = std::clamp(fv, 0, 3);
          fpack |= static_cast<uint32_t>(fv) << (8 * v);
        }
        // Pack 2-bit fine codes for step t into w[coarse_words + (t >> 2)].
        uint32_t word_bits = 0u;
        for (int v = 0; v < 4; ++v) {
          word_bits |= ((fpack >> (8 * v)) & 3u) << (8 * v + 2 * (t & 3));
        }
        w[coarse_words + (t >> 2)] |= word_bits;
      }
    } else if constexpr (TYPE == fitq::kFITQ_T5) {
      uint32_t* wf = w + 8;
      for (int i = 0; i < 12; ++i) wf[i] = 0u;
      for (int t = 0; t < 32; ++t) {
        const uint32_t q0 = Tr::decode_step(w, t);
        uint32_t fv4 = 0u;
        for (int v = 0; v < 4; ++v) {
          const float base = static_cast<float>((q0 >> (8 * v)) & 0xFFu) - Tr::kCentre;
          const float target = rot[4 * t + v] / d;
          int fv = static_cast<int>(std::nearbyint((target - base) / 7.0f));
          fv = std::clamp(fv, 0, 7);
          fv4 |= static_cast<uint32_t>(fv) << (8 * v);
        }
        const int g = t >> 3;
        const int s = t & 7;
        switch (s) {
          case 0: wf[3 * g + 0] |= fv4 & 0x07070707u; break;
          case 1: wf[3 * g + 0] |= (fv4 & 0x07070707u) << 3; break;
          case 2: wf[3 * g + 1] |= fv4 & 0x07070707u; break;
          case 3: wf[3 * g + 1] |= (fv4 & 0x07070707u) << 3; break;
          case 4: wf[3 * g + 2] |= fv4 & 0x07070707u; break;
          case 5: wf[3 * g + 2] |= (fv4 & 0x07070707u) << 3; break;
          case 6:
            wf[3 * g + 0] |= (fv4 & 0x03030303u) << 6;
            wf[3 * g + 1] |= (fv4 & 0x04040404u) << 4;
            break;
          default:
            wf[3 * g + 1] |= (fv4 & 0x01010101u) << 7;
            wf[3 * g + 2] |= (fv4 & 0x06060606u) << 5;
            break;
        }
      }
    }
  };

  solve_fine();
  double best = eval_mse(w, d);
  for (int round = 0; round < 2; ++round) {
    for (int wi = 0; wi < coarse_words; ++wi) {
      for (int bit = 0; bit < 32; ++bit) {
        w[wi] ^= (1u << bit);
        solve_fine();
        const double cand = eval_mse(w, d);
        if (cand < best) {
          best = cand;
        } else {
          w[wi] ^= (1u << bit);
        }
      }
    }
    solve_fine();
  }

  // Least-squares FP16 scale refit.
  double xy = 0.0, yy = 0.0;
  for (int t = 0; t < 32; ++t) {
    const uint32_t q = Tr::decode_step(w, t);
    for (int v = 0; v < 4; ++v) {
      const double y = static_cast<double>((q >> (8 * v)) & 0xFFu) - Tr::kCentre;
      xy += static_cast<double>(rot[4 * t + v]) * y;
      yy += y * y;
    }
  }
  const float d_opt = (yy > 1e-20 && xy > 0.0) ? static_cast<float>(xy / yy) : d;
  const uint16_t dh = fp32_to_fp16(d_opt);
  out_blk[0] = static_cast<uint8_t>(dh & 0xFFu);
  out_blk[1] = static_cast<uint8_t>(dh >> 8);
  for (int i = 0; i < Tr::kW128; ++i) {
    out_blk[2 + 4 * i + 0] = static_cast<uint8_t>(w[i] & 0xFFu);
    out_blk[2 + 4 * i + 1] = static_cast<uint8_t>((w[i] >> 8) & 0xFFu);
    out_blk[2 + 4 * i + 2] = static_cast<uint8_t>((w[i] >> 16) & 0xFFu);
    out_blk[2 + 4 * i + 3] = static_cast<uint8_t>((w[i] >> 24) & 0xFFu);
  }
}

}  // namespace

void encode_fitq128_host_test(uint32_t type, const float* src, int ncols, uint8_t* dst) {
  if (ncols % 128 != 0) fail("encode_fitq128_host_test: ncols={} % 128 != 0", ncols);
  const int nb = ncols / 128;
  for (int b = 0; b < nb; ++b) {
    switch (type) {
      case fitq::kFITQ_T2: encode_blk_host_1opt<fitq::kFITQ_T2>(src + b * 128, dst + static_cast<size_t>(b) * 34); break;
      case fitq::kFITQ_T2P5: encode_blk_host_1opt<fitq::kFITQ_T2P5>(src + b * 128, dst + static_cast<size_t>(b) * 42); break;
      case fitq::kFITQ_T3: encode_blk_host_1opt<fitq::kFITQ_T3>(src + b * 128, dst + static_cast<size_t>(b) * 50); break;
      case fitq::kFITQ_T3P5: encode_blk_host_1opt<fitq::kFITQ_T3P5>(src + b * 128, dst + static_cast<size_t>(b) * 58); break;
      case fitq::kFITQ_T4: encode_blk_host_1opt<fitq::kFITQ_T4>(src + b * 128, dst + static_cast<size_t>(b) * 66); break;
      case fitq::kFITQ_T5: encode_blk_host_1opt<fitq::kFITQ_T5>(src + b * 128, dst + static_cast<size_t>(b) * 82); break;
      default: fail("encode_fitq128_host_test: unsupported type={}", type);
    }
  }
}

}  // namespace vx::quant
