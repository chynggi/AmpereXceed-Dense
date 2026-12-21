#include "engine/engine_backend.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "fitq/fitq_dense_model.h"
#include "kern/cpu_fitq1_avx2.h"
#include "kern/cpu_fitq_avx2.h"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq1.cuh"
#include "platform/platform.h"

namespace axd::engine {

namespace {

#define AXD_F1_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),    \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

void* cuda_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_F1_CK(cudaMalloc(&p, nbytes + 64));
  AXD_F1_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

template <typename T>
T* upload_dev_array(const T* src, size_t count) {
  if (!src || count == 0) return nullptr;
  T* d = static_cast<T*>(cuda_alloc_padded(count * sizeof(T)));
  AXD_F1_CK(cudaMemcpy(d, src, count * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

float* upload_fp32_vec(const std::vector<float>& v) {
  return upload_dev_array(v.data(), v.size());
}

inline void host_spin_wait_event(cudaEvent_t ev) {
  for (int spin = 0; spin < 500000; ++spin) {
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) return;
    if (st != cudaErrorNotReady) AXD_F1_CK(st);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_F1_CK(cudaEventSynchronize(ev));
}

inline void host_spin_wait_flag(volatile uint32_t* flag, uint32_t expected, cudaStream_t fallback_stream) {
  for (int spin = 0; spin < 20000000; ++spin) {
    if (*flag == expected) {
      std::atomic_thread_fence(std::memory_order_acquire);
      return;
    }
    if ((spin & 4095) == 4095) {
      (void)cudaStreamQuery(fallback_stream);
    }
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
  AXD_F1_CK(cudaStreamSynchronize(fallback_stream));
}

// Single-CTA zero-WDDM-flush copy of pre-rotated A8 activations to mapped host RAM + system-fence spin-doorbell.
static __global__ void __launch_bounds__(256) k_copy_a8_to_mapped_and_ring(
    const int8_t* __restrict__ src_i8,
    const float* __restrict__ src_scale,
    const int32_t* __restrict__ src_sum,
    int R, int K,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int32_t* __restrict__ dst_sum,
    uint32_t* __restrict__ ready_flag,
    uint32_t tag) {
  const int tid = static_cast<int>(threadIdx.x);
  const int n_bytes = R * K;
  const int n_u4 = n_bytes >> 4;
  const uint4* s4 = reinterpret_cast<const uint4*>(src_i8);
  uint4* d4 = reinterpret_cast<uint4*>(dst_i8);
  for (int i = tid; i < n_u4; i += 256) {
    d4[i] = s4[i];
  }
  const int tail = n_u4 << 4;
  for (int i = tail + tid; i < n_bytes; i += 256) {
    dst_i8[i] = src_i8[i];
  }
  for (int r = tid; r < R; r += 256) {
    dst_scale[r] = src_scale[r];
    dst_sum[r] = src_sum[r];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    *ready_flag = tag;
  }
}

struct Fitq1KvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int is_sliding = 0;
};

struct Fitq1TreeCommitPlan32 {
  int32_t src_swa[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int seq_base = 0;
};

template <bool KV_INT8>
static __global__ void __launch_bounds__(256) k_fitq1_commit_kv_all_layers(
    const Fitq1KvCommitDesc* __restrict__ layers,
    Fitq1TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Fitq1KvCommitDesc d = layers[l];

  if constexpr (KV_INT8) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_ks[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
        d.d_vs[static_cast<size_t>(dst_slot) * d.n_head_kv + idx] =
            d.d_vs[static_cast<size_t>(src_slot) * d.n_head_kv + idx];
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const int src_slot = d.is_sliding ? plan.src_swa[step] : plan.src_glob[step];
      const int dst_slot = d.is_sliding ? ((plan.seq_base + step) % d.swa_ring_cap) : (plan.seq_base + step);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = kc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
        vc[static_cast<size_t>(dst_slot) * d.kv_dim + idx] = vc[static_cast<size_t>(src_slot) * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_fitq1_pack_layer_tap_bf16(
    const float* __restrict__ d_x, int n_embd, int M,
    int tap_slot, int num_taps, uint16_t* __restrict__ d_tap_bf16) {
  const int total = M * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int m = idx / n_embd;
    const int c = idx - m * n_embd;
    const uint32_t u = __float_as_uint(d_x[idx]);
    const uint16_t bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                            ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                            : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    const size_t dst_off = (static_cast<size_t>(m) * num_taps + tap_slot) * n_embd + c;
    d_tap_bf16[dst_off] = bf;
  }
}

static __global__ void __launch_bounds__(256) k_fitq1_pack_single_tap_bf16(
    const float* __restrict__ d_x, int n_elems, uint16_t* __restrict__ d_out_bf16) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < n_elems) {
    const uint32_t u = __float_as_uint(d_x[idx]);
    d_out_bf16[idx] = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                          ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                          : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  }
}

struct DevFitq1Mat {
  bool valid = false;
  bool is_plain8 = false;
  uint8_t code = 0;
  int nrows = 0;
  int ncols = 0;
  int rot_in = 1;
  int rot_out = 1;
  float unit = 0.0f;
  int32_t c256 = 0;

  uint32_t* d_streams = nullptr;
  uint8_t* d_u8 = nullptr;
  uint16_t* d_s_row = nullptr;
  uint32_t* d_out_signs = nullptr;
  uint32_t* d_sign_in = nullptr;
  bool owns_sign_in = false;
};

DevFitq1Mat upload_fitq1_mat(const fitq::Fitq1MatrixView& mv, uint32_t* shared_sign_in = nullptr) {
  DevFitq1Mat d;
  if (!mv.valid()) return d;
  d.valid = true;
  d.is_plain8 = mv.is_plain8();
  d.code = mv.code;
  d.nrows = mv.nrows;
  d.ncols = mv.ncols;
  d.rot_in = mv.rot_in;
  d.rot_out = mv.rot_out;
  d.unit = mv.unit;
  d.c256 = mv.c256;
  if (d.is_plain8) {
    d.d_u8 = upload_dev_array(mv.u8, mv.streams_bytes);
  } else {
    d.d_streams = upload_dev_array(mv.streams, mv.streams_bytes / sizeof(uint32_t));
  }
  d.d_s_row = upload_dev_array(mv.s_row, static_cast<size_t>(mv.nrows));
  if (mv.out_signs && mv.rot_out > 1) {
    d.d_out_signs = upload_dev_array(mv.out_signs, static_cast<size_t>((mv.nrows + 31) / 32));
  }
  if (mv.sign_in && mv.rot_in > 1) {
    if (shared_sign_in) {
      d.d_sign_in = shared_sign_in;
      d.owns_sign_in = false;
    } else {
      d.d_sign_in = upload_dev_array(mv.sign_in, static_cast<size_t>((mv.ncols + 31) / 32));
      d.owns_sign_in = true;
    }
  }
  return d;
}

void free_dev_mat(DevFitq1Mat& d) {
  if (d.d_streams) (void)cudaFree(d.d_streams);
  if (d.d_u8) (void)cudaFree(d.d_u8);
  if (d.d_s_row) (void)cudaFree(d.d_s_row);
  if (d.d_out_signs) (void)cudaFree(d.d_out_signs);
  if (d.owns_sign_in && d.d_sign_in) (void)cudaFree(d.d_sign_in);
  d = DevFitq1Mat{};
}

// Contiguous 64B-aligned byte offsets for one horizontal FFN slice (`gate + up + down`) inside a DMA or CPU slab.
struct FfnSlabLayout {
  size_t off_gate_streams = 0;
  size_t off_gate_srow = 0;
  size_t off_gate_osigns = 0;
  size_t off_up_streams = 0;
  size_t off_up_srow = 0;
  size_t off_up_osigns = 0;
  size_t off_dn_streams = 0;
  size_t off_dn_signin = 0;
  size_t total_bytes = 0;

  static FfnSlabLayout compute(const fitq::Fitq1LayerWeights& lw, int n_slice) {
    FfnSlabLayout lo;
    if (n_slice <= 0) return lo;
    const size_t g_st = fitq::packed_row_slice_streams_bytes(lw.ffn_gate, n_slice);
    const size_t g_sr = static_cast<size_t>(n_slice) * sizeof(uint16_t);
    const size_t g_os = (lw.ffn_gate.rot_out > 1 && lw.ffn_gate.out_signs)
                            ? static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t)
                            : 0;
    const size_t u_st = fitq::packed_row_slice_streams_bytes(lw.ffn_up, n_slice);
    const size_t u_sr = static_cast<size_t>(n_slice) * sizeof(uint16_t);
    const size_t u_os = (lw.ffn_up.rot_out > 1 && lw.ffn_up.out_signs)
                            ? static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t)
                            : 0;
    const size_t d_st = fitq::packed_col_slice_streams_bytes(lw.ffn_down, n_slice);
    const size_t d_si = (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in)
                            ? static_cast<size_t>((n_slice + 31) / 32) * sizeof(uint32_t)
                            : 0;

    size_t cur = 0;
    lo.off_gate_streams = cur; cur = align64(cur + g_st);
    lo.off_gate_srow    = cur; cur = align64(cur + g_sr);
    lo.off_gate_osigns  = cur; cur = align64(cur + g_os);
    lo.off_up_streams   = cur; cur = align64(cur + u_st);
    lo.off_up_srow      = cur; cur = align64(cur + u_sr);
    lo.off_up_osigns    = cur; cur = align64(cur + u_os);
    lo.off_dn_streams   = cur; cur = align64(cur + d_st);
    lo.off_dn_signin    = cur; cur = align64(cur + d_si);
    lo.total_bytes = cur;
    return lo;
  }

  void pack_from_layer(const fitq::Fitq1LayerWeights& lw, int r0, int n_slice, uint8_t* dst) const {
    if (n_slice <= 0) return;
    fitq::copy_packed_row_slice(
        lw.ffn_gate, r0, n_slice,
        reinterpret_cast<uint32_t*>(dst + off_gate_streams),
        reinterpret_cast<uint16_t*>(dst + off_gate_srow),
        (lw.ffn_gate.rot_out > 1 && lw.ffn_gate.out_signs)
            ? reinterpret_cast<uint32_t*>(dst + off_gate_osigns)
            : nullptr);
    fitq::copy_packed_row_slice(
        lw.ffn_up, r0, n_slice,
        reinterpret_cast<uint32_t*>(dst + off_up_streams),
        reinterpret_cast<uint16_t*>(dst + off_up_srow),
        (lw.ffn_up.rot_out > 1 && lw.ffn_up.out_signs)
            ? reinterpret_cast<uint32_t*>(dst + off_up_osigns)
            : nullptr);
    fitq::copy_packed_col_slice(
        lw.ffn_down, r0, n_slice,
        reinterpret_cast<uint32_t*>(dst + off_dn_streams),
        (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in)
            ? reinterpret_cast<uint32_t*>(dst + off_dn_signin)
            : nullptr);
  }
};

struct Fitq1LayerRuntime {
  // Norms & biases (VRAM)
  float* d_attn_norm = nullptr;
  float* d_q_norm = nullptr;
  float* d_k_norm = nullptr;
  float* d_post_attn_norm = nullptr;
  float* d_ffn_norm = nullptr;
  float* d_post_ffn_norm = nullptr;
  float* d_layer_scalar = nullptr;
  float* d_bq = nullptr;
  float* d_bk = nullptr;
  float* d_bv = nullptr;

  // Attention weights (VRAM)
  uint32_t* d_sign_in_qkv = nullptr;
  bool qkvg_share_rot = false;
  DevFitq1Mat wq, wk, wv, wgate, wo;

  // KV Cache (VRAM)
  int swa_ring_cap = 0;
  int kv_cap_tokens = 0;
  void* d_k_cache = nullptr;
  void* d_v_cache = nullptr;
  __half* d_k_scale = nullptr;
  __half* d_v_scale = nullptr;

  // FFN metadata (shared across VRAM / DMA / CPU slices!)
  int n_vram = 0;
  int n_dma = 0;
  int n_cpu = 0;
  bool gu_share_rot = false;
  uint32_t* d_ffn_gate_sign_in = nullptr;
  uint32_t* d_ffn_up_sign_in = nullptr;
  int ffn_gate_rot_in = 1;
  int ffn_up_rot_in = 1;

  uint8_t gate_code = 0, up_code = 0, dn_code = 0;
  float gate_unit = 0.0f, up_unit = 0.0f, dn_unit = 0.0f;
  int32_t gate_c256 = 0, up_c256 = 0, dn_c256 = 0;
  int gate_rot_out = 1, up_rot_out = 1, dn_rot_in = 1, dn_rot_out = 1;
  bool gate_has_osigns = false, up_has_osigns = false, dn_has_signin = false;

  // Shared Down row scale & output signs (full n_embd rows in VRAM + Host copy for CPU!)
  uint16_t* d_dn_s_row = nullptr;
  uint32_t* d_dn_out_signs = nullptr;
  std::vector<uint16_t> h_dn_s_row;
  std::vector<uint32_t> h_dn_out_signs;

  // Static VRAM FFN slice [0 .. n_vram)
  uint8_t* d_vram_slab = nullptr;
  FfnSlabLayout vram_lo{};

  // Async PCIe DMA FFN slice [n_vram .. n_vram + n_dma)
  uint8_t* h_dma_slab = nullptr;
  size_t h_dma_alloc_bytes = 0;
  bool h_dma_registered = false;
  bool h_dma_cuda_host = false;
  FfnSlabLayout dma_lo{};

  // Dual-NUMA 24-Core AVX2 CPU + Prefill Streaming FFN slice [n_vram + n_dma .. n_ff)
  uint8_t* h_cpu_slab = nullptr;
  size_t h_cpu_alloc_bytes = 0;
  bool h_cpu_registered = false;
  bool h_cpu_cuda_host = false;
  FfnSlabLayout cpu_lo{};

  // Pre-unpacked row-major uint8_t CPU FFN weights (eliminates 100% of runtime SyAv/split-trellis decode!)
  uint8_t* h_cpu_u8_slab = nullptr;
  size_t h_cpu_u8_alloc_bytes = 0;
  size_t off_u8_gate = 0;
  size_t off_u8_up = 0;
  size_t off_u8_dn = 0;
};

class Fitq1EngineBackend final : public EngineBackend {
 public:
  Fitq1EngineBackend(const fitq::Fitq1DenseWeights& fw,
                     const plan::SplitPlan& sp,
                     const EngineConfig& c)
      : spec_(fw.spec),
        plan_(sp),
        cfg_(c),
        fitq_file_(fw.file),
        embed_rec_(fw.embed_rec) {
    try {
      init(fw);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const fitq::Fitq1DenseWeights& fw) {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    char pci_buf[64] = {};
    if (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), cfg_.device) == cudaSuccess) {
      dev_pci_bus_id_ = pci_buf;
    } else {
      (void)cudaGetLastError();
    }
    if (static_cast<int>(plan_.layers.size()) != spec_.n_layer) {
      vx::fail("Fitq1EngineBackend: split plan layer count {} != model n_layer {}",
               plan_.layers.size(), spec_.n_layer);
    }
    if (plan_.attn_layers_in_vram < spec_.n_layer ||
        plan_.pinned_head_vram_bytes < (spec_.bytes_head + spec_.bytes_norms)) {
      vx::fail("Fitq1EngineBackend: insufficient VRAM to keep output head and all {} attention layers resident "
               "(attn_in_vram={}/{}, head_vram={} MiB < {} MiB). Try smaller --ctx, --drafter none, or higher compression.",
               spec_.n_layer, plan_.attn_layers_in_vram, spec_.n_layer,
               plan_.pinned_head_vram_bytes / (1024 * 1024),
               (spec_.bytes_head + spec_.bytes_norms) / (1024 * 1024));
    }

    if (cfg_.kv_int8_override >= 0) {
      kv_int8_ = (cfg_.kv_int8_override != 0);
    } else {
      kv_int8_ = (!cfg_.exact_fp32_fitq) && plan_.opts.kv_fp8_or_q8;
    }

    AXD_F1_CK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
    AXD_F1_CK(cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking));
    AXD_F1_CK(cudaEventCreateWithFlags(&ev_embd_copied_, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_dma_ready_[i], cudaEventDisableTiming));
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_dma_consumed_[i], cudaEventDisableTiming));
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_pf_cpu_ready_[i], cudaEventDisableTiming));
      AXD_F1_CK(cudaEventCreateWithFlags(&ev_pf_cpu_consumed_[i], cudaEventDisableTiming));
    }

    bool any_cpu_slice = false;
    for (int l = 0; l < spec_.n_layer; ++l) {
      if (plan_.layers[static_cast<size_t>(l)].cpu_neurons() > 0) {
        any_cpu_slice = true;
        break;
      }
    }
    if (any_cpu_slice) {
      const int req_t = (cfg_.cpu_threads > 0) ? cfg_.cpu_threads : 0;
      cpu_pool_ = std::make_unique<vx::mistral5::fitq1_cpu::Fitq1DenseFfnCpuPool>(
          req_t, plan_.hw.active_numa_nodes, vx::mistral5::fitq1_cpu::select_cpu_isa());
    }

    d_output_norm_ = upload_fp32_vec(fw.output_norm);
    head_ = upload_fitq1_mat(fw.head);

    int pci_bus_id = 0;
    (void)cudaDeviceGetAttribute(&pci_bus_id, cudaDevAttrPciBusId, cfg_.device);
    int gpu_numa_node = -1;
    if (!plan_.hw.active_numa_nodes.empty()) {
      if (pci_bus_id >= 0x40 &&
          std::find(plan_.hw.active_numa_nodes.begin(), plan_.hw.active_numa_nodes.end(), 2) !=
              plan_.hw.active_numa_nodes.end()) {
        gpu_numa_node = 2;
      } else {
        gpu_numa_node = plan_.hw.active_numa_nodes.front();
      }
    }

    layers_.resize(static_cast<size_t>(spec_.n_layer));
    size_t max_dma_slab_bytes = 0;
    size_t max_cpu_slab_bytes = 0;
    bool any_unregistered_pf = false;
    int max_ffn_slice = 0;

    // Pre-unpack budget for zero-decode row-major uint8_t CPU FFN weights (requires >= 8 GiB headroom).
    const bool disable_unpack_u8 = []() {
      const char* e = std::getenv("AXD_DISABLE_UNPACK_U8");
      return e && e[0] == '1';
    }();
    uint64_t unpack_u8_budget = 0;
    if (!disable_unpack_u8 && !cfg_.exact_fp32_fitq && cpu_pool_ &&
        cpu_pool_->isa() == vx::mistral5::fitq1_cpu::CpuIsa::Avx2) {
      const auto hm = vx::platform::memory_info();
      const uint64_t avail_ram = (hm.available > 0) ? hm.available : plan_.hw.host_ram_avail_bytes;
      const uint64_t keep_free = 8ull << 30;
      if (avail_ram > keep_free) unpack_u8_budget = avail_ram - keep_free;
    }
    const int unpack_threads = cpu_pool_ ? std::max(1, cpu_pool_->num_threads()) : 0;

    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& lw = fw.layers[static_cast<size_t>(l)];
      const auto& lp = plan_.layers[static_cast<size_t>(l)];
      auto& rt = layers_[static_cast<size_t>(l)];

      max_q_dim_ = std::max(max_q_dim_, ls.q_dim());
      max_kv_dim_ = std::max(max_kv_dim_, ls.kv_dim());
      max_n_ff_ = std::max(max_n_ff_, ls.n_ff);

      rt.d_attn_norm = upload_fp32_vec(lw.attn_norm);
      rt.d_q_norm = upload_fp32_vec(lw.q_norm);
      rt.d_k_norm = upload_fp32_vec(lw.k_norm);
      rt.d_post_attn_norm = upload_fp32_vec(lw.post_attn_norm);
      rt.d_ffn_norm = upload_fp32_vec(lw.ffn_norm);
      rt.d_post_ffn_norm = upload_fp32_vec(lw.post_ffn_norm);
      if (lw.has_layer_scalar) {
        std::vector<float> sv(1, lw.layer_scalar);
        rt.d_layer_scalar = upload_fp32_vec(sv);
      }
      rt.d_bq = upload_fp32_vec(lw.bq);
      rt.d_bk = upload_fp32_vec(lw.bk);
      rt.d_bv = upload_fp32_vec(lw.bv);

      // Attention projections (share `d_sign_in_qkv` across Q/K/V/Gate when identical -> 1 input rotation!).
      if (lw.wq.sign_in && lw.wq.rot_in > 1) {
        rt.d_sign_in_qkv = upload_dev_array(lw.wq.sign_in, static_cast<size_t>((lw.wq.ncols + 31) / 32));
      }
      auto same_q_rot = [&](const fitq::Fitq1MatrixView& m) {
        if (!m.valid()) return true;
        return (m.rot_in == lw.wq.rot_in) && (m.sign_in_name == lw.wq.sign_in_name);
      };
      rt.qkvg_share_rot = same_q_rot(lw.wk) && same_q_rot(lw.wv) && same_q_rot(lw.wgate);
      rt.wq = upload_fitq1_mat(lw.wq, rt.d_sign_in_qkv);
      rt.wk = upload_fitq1_mat(lw.wk, same_q_rot(lw.wk) ? rt.d_sign_in_qkv : nullptr);
      if (lw.wv.valid()) rt.wv = upload_fitq1_mat(lw.wv, same_q_rot(lw.wv) ? rt.d_sign_in_qkv : nullptr);
      if (lw.wgate.valid()) rt.wgate = upload_fitq1_mat(lw.wgate, same_q_rot(lw.wgate) ? rt.d_sign_in_qkv : nullptr);
      rt.wo = upload_fitq1_mat(lw.wo);

      // KV Cache allocation (INT8 + FP16 scales OR FP16)
      rt.swa_ring_cap = ls.is_sliding ? (ls.sliding_window + kPrefillChunkSize) : 0;
      rt.kv_cap_tokens = ls.is_sliding ? (rt.swa_ring_cap + kMaxSpecWindow + 8)
                                       : (cfg_.max_context + kMaxSpecWindow + 8);
      const size_t kv_elems = static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(ls.kv_dim());
      const size_t kv_bytes = kv_elems * (kv_int8_ ? sizeof(int8_t) : sizeof(__half));
      AXD_F1_CK(cudaMalloc(&rt.d_k_cache, kv_bytes));
      AXD_F1_CK(cudaMemset(rt.d_k_cache, 0, kv_bytes));
      if (!ls.k_eq_v) {
        AXD_F1_CK(cudaMalloc(&rt.d_v_cache, kv_bytes));
        AXD_F1_CK(cudaMemset(rt.d_v_cache, 0, kv_bytes));
      } else {
        rt.d_v_cache = rt.d_k_cache;
      }
      if (kv_int8_) {
        const size_t sc_bytes = static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(ls.n_head_kv) * sizeof(__half);
        AXD_F1_CK(cudaMalloc(&rt.d_k_scale, sc_bytes));
        AXD_F1_CK(cudaMemset(rt.d_k_scale, 0, sc_bytes));
        if (!ls.k_eq_v) {
          AXD_F1_CK(cudaMalloc(&rt.d_v_scale, sc_bytes));
          AXD_F1_CK(cudaMemset(rt.d_v_scale, 0, sc_bytes));
        } else {
          rt.d_v_scale = rt.d_k_scale;
        }
      }

      // FFN 3-Way Horizontal Split (aligned to `lw.ffn_rot_align` = 512 on Muse-Glimmer!)
      rt.n_vram = lp.vram_neurons();
      rt.n_dma = lp.dma_neurons();
      rt.n_cpu = lp.cpu_neurons();
      if (rt.n_vram + rt.n_dma + rt.n_cpu != ls.n_ff) {
        vx::fail("Fitq1EngineBackend: layer {} split sum ({}+{}+{}) != n_ff={}",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, ls.n_ff);
      }
      if ((rt.n_vram % lw.ffn_rot_align) != 0 || (rt.n_dma % lw.ffn_rot_align) != 0 ||
          (rt.n_cpu % lw.ffn_rot_align) != 0) {
        vx::fail("Fitq1EngineBackend: layer {} split ({}/{}/{}) not aligned to ffn_rot_align={}",
                 l, rt.n_vram, rt.n_dma, rt.n_cpu, lw.ffn_rot_align);
      }
      if (rt.n_dma > 0 || rt.n_cpu > 0) any_offload_ = true;
      max_ffn_slice = std::max({max_ffn_slice, rt.n_vram, rt.n_dma, rt.n_cpu});

      rt.gate_code = lw.ffn_gate.code;
      rt.up_code = lw.ffn_up.code;
      rt.dn_code = lw.ffn_down.code;
      rt.gate_unit = lw.ffn_gate.unit;
      rt.up_unit = lw.ffn_up.unit;
      rt.dn_unit = lw.ffn_down.unit;
      rt.gate_c256 = lw.ffn_gate.c256;
      rt.up_c256 = lw.ffn_up.c256;
      rt.dn_c256 = lw.ffn_down.c256;
      rt.gate_rot_out = lw.ffn_gate.rot_out;
      rt.up_rot_out = lw.ffn_up.rot_out;
      rt.dn_rot_in = lw.ffn_down.rot_in;
      rt.dn_rot_out = lw.ffn_down.rot_out;
      rt.gate_has_osigns = (lw.ffn_gate.rot_out > 1 && lw.ffn_gate.out_signs != nullptr);
      rt.up_has_osigns = (lw.ffn_up.rot_out > 1 && lw.ffn_up.out_signs != nullptr);
      rt.dn_has_signin = (lw.ffn_down.rot_in > 1 && lw.ffn_down.sign_in != nullptr);

      rt.ffn_gate_rot_in = lw.ffn_gate.rot_in;
      rt.ffn_up_rot_in = lw.ffn_up.rot_in;
      rt.gu_share_rot = (lw.ffn_gate.rot_in == lw.ffn_up.rot_in) &&
                        (lw.ffn_gate.sign_in_name == lw.ffn_up.sign_in_name);
      if (lw.ffn_gate.sign_in && lw.ffn_gate.rot_in > 1) {
        rt.d_ffn_gate_sign_in = upload_dev_array(lw.ffn_gate.sign_in, static_cast<size_t>((spec_.n_embd + 31) / 32));
      }
      if (!rt.gu_share_rot && lw.ffn_up.sign_in && lw.ffn_up.rot_in > 1) {
        rt.d_ffn_up_sign_in = upload_dev_array(lw.ffn_up.sign_in, static_cast<size_t>((spec_.n_embd + 31) / 32));
      }

      rt.d_dn_s_row = upload_dev_array(lw.ffn_down.s_row, static_cast<size_t>(spec_.n_embd));
      rt.h_dn_s_row.assign(lw.ffn_down.s_row, lw.ffn_down.s_row + spec_.n_embd);
      if (lw.ffn_down.out_signs && lw.ffn_down.rot_out > 1) {
        const size_t n_os = static_cast<size_t>((spec_.n_embd + 31) / 32);
        rt.d_dn_out_signs = upload_dev_array(lw.ffn_down.out_signs, n_os);
        rt.h_dn_out_signs.assign(lw.ffn_down.out_signs, lw.ffn_down.out_signs + n_os);
      }

      // 1) Static VRAM FFN slice [0 .. n_vram)
      if (rt.n_vram > 0) {
        rt.vram_lo = FfnSlabLayout::compute(lw, rt.n_vram);
        std::vector<uint8_t> tmp(rt.vram_lo.total_bytes, 0);
        rt.vram_lo.pack_from_layer(lw, 0, rt.n_vram, tmp.data());
        rt.d_vram_slab = static_cast<uint8_t*>(cuda_alloc_padded(rt.vram_lo.total_bytes));
        AXD_F1_CK(cudaMemcpy(rt.d_vram_slab, tmp.data(), rt.vram_lo.total_bytes, cudaMemcpyHostToDevice));
      }

      // 2) Async PCIe DMA FFN slice [n_vram .. n_vram + n_dma)
      if (rt.n_dma > 0) {
        rt.dma_lo = FfnSlabLayout::compute(lw, rt.n_dma);
        rt.h_dma_alloc_bytes = rt.dma_lo.total_bytes + 64;
        rt.h_dma_slab = kern::cpu::alloc_numa_bytes(rt.h_dma_alloc_bytes, gpu_numa_node);
        if (cudaHostRegister(rt.h_dma_slab, rt.h_dma_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_dma_registered = true;
        } else {
          (void)cudaGetLastError();
          kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
          rt.h_dma_slab = nullptr;
          AXD_F1_CK(cudaMallocHost(&rt.h_dma_slab, rt.h_dma_alloc_bytes));
          rt.h_dma_cuda_host = true;
        }
        std::memset(rt.h_dma_slab, 0, rt.h_dma_alloc_bytes);
        rt.dma_lo.pack_from_layer(lw, rt.n_vram, rt.n_dma, rt.h_dma_slab);
        max_dma_slab_bytes = std::max(max_dma_slab_bytes, rt.dma_lo.total_bytes);
      }

      // 3) Dual-NUMA 24-Core AVX2 CPU + Prefill Streaming FFN slice [n_vram + n_dma .. n_ff)
      if (rt.n_cpu > 0) {
        rt.cpu_lo = FfnSlabLayout::compute(lw, rt.n_cpu);
        rt.h_cpu_alloc_bytes = rt.cpu_lo.total_bytes + 64;
        const int cpu_node = (!plan_.hw.active_numa_nodes.empty())
                                 ? plan_.hw.active_numa_nodes[static_cast<size_t>(l) % plan_.hw.active_numa_nodes.size()]
                                 : -1;
        rt.h_cpu_slab = kern::cpu::alloc_numa_bytes(rt.h_cpu_alloc_bytes, cpu_node);
        if (cudaHostRegister(rt.h_cpu_slab, rt.h_cpu_alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
          rt.h_cpu_registered = true;
          ++stats_.pf_pinned_layers;
        } else {
          (void)cudaGetLastError();
          rt.h_cpu_registered = false;
          any_unregistered_pf = true;
        }
        std::memset(rt.h_cpu_slab, 0, rt.h_cpu_alloc_bytes);
        rt.cpu_lo.pack_from_layer(lw, rt.n_vram + rt.n_dma, rt.n_cpu, rt.h_cpu_slab);
        max_cpu_slab_bytes = std::max(max_cpu_slab_bytes, rt.cpu_lo.total_bytes);

        // Pre-unpack compressed FITQ 1.0 tiles into NUMA-local row-major uint8_t for zero-decode AVX2 GEMM!
        const size_t u8_mat_bytes = align64(static_cast<size_t>(rt.n_cpu) * static_cast<size_t>(spec_.n_embd));
        const size_t u8_total = u8_mat_bytes * 3u + 64u;
        if (unpack_u8_budget >= u8_total) {
          rt.h_cpu_u8_slab = kern::cpu::alloc_numa_bytes(u8_total, cpu_node);
          if (rt.h_cpu_u8_slab) {
            rt.h_cpu_u8_alloc_bytes = u8_total;
            rt.off_u8_gate = 0;
            rt.off_u8_up = u8_mat_bytes;
            rt.off_u8_dn = u8_mat_bytes * 2u;
            vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(
                rt.gate_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams),
                rt.n_cpu, spec_.n_embd, rt.h_cpu_u8_slab + rt.off_u8_gate,
                cpu_pool_->isa(), unpack_threads);
            vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(
                rt.up_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams),
                rt.n_cpu, spec_.n_embd, rt.h_cpu_u8_slab + rt.off_u8_up,
                cpu_pool_->isa(), unpack_threads);
            vx::mistral5::fitq1_cpu::unpack_packed_to_u8_mt(
                rt.dn_code, reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams),
                spec_.n_embd, rt.n_cpu, rt.h_cpu_u8_slab + rt.off_u8_dn,
                cpu_pool_->isa(), unpack_threads);
            unpack_u8_budget -= u8_total;
            ++stats_.unpacked_i8_layers;
          }
        }
      }
    }

    if (max_dma_slab_bytes > 0) {
      for (int i = 0; i < 2; ++i) {
        d_dma_pingpong_[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_dma_slab_bytes));
      }
    }
    if (max_cpu_slab_bytes > 0) {
      h_pf_stage_alloc_bytes_ = max_cpu_slab_bytes + 64;
      for (int i = 0; i < 2; ++i) {
        d_pf_cpu_pingpong_[i] = static_cast<uint8_t*>(cuda_alloc_padded(max_cpu_slab_bytes));
        if (any_unregistered_pf) {
          h_pf_cpu_stage_[i] = kern::cpu::alloc_numa_bytes(h_pf_stage_alloc_bytes_, gpu_numa_node);
          if (cudaHostRegister(h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_, cudaHostRegisterDefault) == cudaSuccess) {
            h_pf_stage_registered_[i] = true;
          } else {
            (void)cudaGetLastError();
            kern::cpu::free_numa_bytes(h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_);
            h_pf_cpu_stage_[i] = nullptr;
            AXD_F1_CK(cudaMallocHost(&h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_));
            h_pf_stage_cuda_host_[i] = true;
          }
        }
      }
    }

    // Dynamic `max_batch` sizing using TRUE physical free VRAM (NVML on WDDM -> zero silent PCIe paging!).
    max_batch_ = kPrefillChunkSize;
    {
      const char* mb_env = std::getenv("AXD_MAX_BATCH");
      if (!mb_env || !*mb_env) mb_env = std::getenv("BXD_MAX_BATCH");
      if (!mb_env || !*mb_env) mb_env = std::getenv("VXD_MAX_BATCH");
      if (mb_env && *mb_env) {
        char* endp = nullptr;
        const long parsed = std::strtol(mb_env, &endp, 10);
        if (endp != mb_env && parsed > 0) {
          const int clamped = static_cast<int>(std::clamp<long>(parsed, 64l, 4096l));
          max_batch_ = std::min(max_batch_, std::max(64, (clamped / 64) * 64));
        }
      }
      size_t free_vram_now = 0, total_vram_now = 0;
      if (cudaMemGetInfo(&free_vram_now, &total_vram_now) == cudaSuccess) {
        const uint64_t nvml_free = plan::query_physical_free_vram_bytes(cfg_.device, dev_pci_bus_id_);
        if (nvml_free > 0) free_vram_now = static_cast<size_t>(nvml_free);
        const size_t min_headroom =
            (plan_.hw.is_wddm ? (320ull << 20) : (240ull << 20)) + cfg_.reserved_vram_after_engine;
        const size_t per_tok_bytes =
            (static_cast<size_t>(spec_.n_embd) * 5 +
             static_cast<size_t>(max_q_dim_) * 3 +
             static_cast<size_t>(max_kv_dim_) * 2 +
             static_cast<size_t>(std::max(128, max_ffn_slice)) * 2) * sizeof(float) +
            static_cast<size_t>(std::max({spec_.n_embd, max_q_dim_, max_ffn_slice})) * 2;
        if (plan_.hw.is_wddm && free_vram_now < (1400ull << 20) && max_batch_ > 256) {
          max_batch_ = 256;
        }
        while (max_batch_ > 64 &&
               (free_vram_now <= min_headroom ||
                static_cast<size_t>(max_batch_) * per_tok_bytes > (free_vram_now - min_headroom))) {
          max_batch_ /= 2;
        }
      }
    }

    bool any_attn_gate = false;
    for (int l = 0; l < spec_.n_layer; ++l) {
      if (spec_.layers[static_cast<size_t>(l)].has_attn_gate) any_attn_gate = true;
    }

    const int max_ffn_buf = std::max(128, max_ffn_slice);
    const int max_k_dim = std::max({spec_.n_embd, max_q_dim_, max_ffn_buf});
    const size_t mb = static_cast<size_t>(max_batch_);

    AXD_F1_CK(cudaMalloc(&d_x_, mb * spec_.n_embd * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_x_norm_, mb * spec_.n_embd * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_q_, mb * max_q_dim_ * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_attn_out_, mb * max_q_dim_ * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_k_raw_, mb * max_kv_dim_ * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_v_raw_, mb * max_kv_dim_ * sizeof(float)));
    if (any_attn_gate) {
      AXD_F1_CK(cudaMalloc(&d_attn_gate_, mb * max_q_dim_ * sizeof(float)));
    }
    AXD_F1_CK(cudaMalloc(&d_proj_tmp_, mb * spec_.n_embd * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_gate_buf_, mb * max_ffn_buf * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_up_buf_, mb * max_ffn_buf * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_ffn_accum_, mb * spec_.n_embd * sizeof(float)));

    // FITQ 1.0 A8 activation scratch buffers
    AXD_F1_CK(cudaMalloc(&d_act_i8_, mb * max_k_dim * sizeof(int8_t)));
    AXD_F1_CK(cudaMalloc(&d_act_scale_, mb * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_act_sum_, mb * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_ffn_in_i8_, mb * spec_.n_embd * sizeof(int8_t)));
    AXD_F1_CK(cudaMalloc(&d_ffn_in_scale_, mb * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_ffn_in_sum_, mb * sizeof(int32_t)));
    // `d_rot_f32_tmp_` holds `mb * max(n_embd, max_q_dim)` (for `ffn_down` with K > 4096, `d_up_buf_` is reused!)
    AXD_F1_CK(cudaMalloc(&d_rot_f32_tmp_, mb * std::max(spec_.n_embd, max_q_dim_) * sizeof(float)));
    if (cfg_.exact_fp32_fitq) {
      AXD_F1_CK(cudaMalloc(&d_ffn_in_rot_f32_, mb * spec_.n_embd * sizeof(float)));
    }

    // LM Head, fused argmax, and Top-20 scratch buffers
    AXD_F1_CK(cudaMalloc(&d_logits_, static_cast<size_t>(kMaxSpecWindow) * spec_.n_vocab * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_argmax_, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_lm_max_val_, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_lm_blk_val_, 16ull * 1024ull * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_lm_blk_idx_, 16ull * 1024ull * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_argmax_pval_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_argmax_pidx_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_top20_s1_val_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_top20_s1_idx_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_top20_val_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_F1_CK(cudaMalloc(&d_top20_idx_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_top20_val_pin_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
    AXD_F1_CK(cudaMallocHost(&h_top20_idx_pin_, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
    AXD_F1_CK(cudaMallocHost(&h_argmax_pin_, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));

    // KV commit descriptors
    {
      std::vector<Fitq1KvCommitDesc> h_kvd(static_cast<size_t>(spec_.n_layer));
      for (int l = 0; l < spec_.n_layer; ++l) {
        const auto& ls = spec_.layers[static_cast<size_t>(l)];
        const auto& rt = layers_[static_cast<size_t>(l)];
        h_kvd[static_cast<size_t>(l)] = Fitq1KvCommitDesc{
            rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
            ls.kv_dim(), ls.n_head_kv, rt.swa_ring_cap, ls.is_sliding ? 1 : 0};
      }
      d_kv_commit_descs_ = upload_dev_array(h_kvd.data(), h_kvd.size());
    }

    AXD_F1_CK(cudaMalloc(&d_positions_, mb * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_slots_swa_, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_slots_glob_, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
    AXD_F1_CK(cudaMalloc(&d_tree_mask_, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));

    // Zero-copy mapped pinned host buffers for CPU AVX2 spin-doorbell & FFN output join!
    AXD_F1_CK(cudaHostAlloc(&h_embd_stage_pin_, static_cast<size_t>(kMaxSpecWindow) * spec_.n_embd * sizeof(float),
                            cudaHostAllocDefault));
    if (any_cpu_slice) {
      AXD_F1_CK(cudaHostAlloc(&h_cpu_i8_pin_, static_cast<size_t>(kMaxSpecWindow) * spec_.n_embd * sizeof(int8_t),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_i8_mapped_, h_cpu_i8_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_cpu_scale_pin_, static_cast<size_t>(kMaxSpecWindow) * sizeof(float),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_scale_mapped_, h_cpu_scale_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_cpu_sum_pin_, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_cpu_sum_mapped_, h_cpu_sum_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_y_cpu_pin_, static_cast<size_t>(kMaxSpecWindow) * spec_.n_embd * sizeof(float),
                              cudaHostAllocMapped));
      AXD_F1_CK(cudaHostGetDevicePointer(&d_y_cpu_mapped_, h_y_cpu_pin_, 0));
      AXD_F1_CK(cudaHostAlloc(&h_x_ready_flag_, sizeof(uint32_t), cudaHostAllocMapped));
      *h_x_ready_flag_ = 0u;
      AXD_F1_CK(cudaHostGetDevicePointer(&d_x_ready_flag_, h_x_ready_flag_, 0));
    }

    if (const char* ep = std::getenv("VXD_PROFILE_PREFILL"); ep && ep[0] == '1') {
      pf_prof_enabled_ = true;
      AXD_F1_CK(cudaEventCreate(&pf_ev0_));
      AXD_F1_CK(cudaEventCreate(&pf_ev1_));
    }
    if (const char* ed = std::getenv("VXD_PROFILE_DECODE"); ed && ed[0] == '1') {
      dec_prof_enabled_ = true;
      if (!pf_ev0_) AXD_F1_CK(cudaEventCreate(&pf_ev0_));
      if (!pf_ev1_) AXD_F1_CK(cudaEventCreate(&pf_ev1_));
    }
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(cfg_.device);
    if (compute_stream_) (void)cudaStreamSynchronize(compute_stream_);
    if (dma_stream_) (void)cudaStreamSynchronize(dma_stream_);
    if (cpu_pool_) {
      (void)cpu_pool_->wait();
      cpu_pool_.reset();
    }
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    auto cev = [](cudaEvent_t& ev) { if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; } };
    auto cst = [](cudaStream_t& st) { if (st) { (void)cudaStreamDestroy(st); st = nullptr; } };

    for (auto& rt : layers_) {
      cf(rt.d_attn_norm); cf(rt.d_q_norm); cf(rt.d_k_norm);
      cf(rt.d_post_attn_norm); cf(rt.d_ffn_norm); cf(rt.d_post_ffn_norm);
      cf(rt.d_layer_scalar); cf(rt.d_bq); cf(rt.d_bk); cf(rt.d_bv);
      free_dev_mat(rt.wq); free_dev_mat(rt.wk); free_dev_mat(rt.wv);
      free_dev_mat(rt.wgate); free_dev_mat(rt.wo);
      cf(rt.d_sign_in_qkv);
      if (rt.d_v_cache && rt.d_v_cache != rt.d_k_cache) { cf(rt.d_v_cache); } else { rt.d_v_cache = nullptr; }
      cf(rt.d_k_cache);
      if (rt.d_v_scale && rt.d_v_scale != rt.d_k_scale) { cf(rt.d_v_scale); } else { rt.d_v_scale = nullptr; }
      cf(rt.d_k_scale);
      cf(rt.d_ffn_gate_sign_in); cf(rt.d_ffn_up_sign_in);
      cf(rt.d_dn_s_row); cf(rt.d_dn_out_signs);
      cf(rt.d_vram_slab);
      if (rt.h_dma_cuda_host) {
        chf(rt.h_dma_slab);
      } else {
        if (rt.h_dma_registered && rt.h_dma_slab) (void)cudaHostUnregister(rt.h_dma_slab);
        if (rt.h_dma_slab) kern::cpu::free_numa_bytes(rt.h_dma_slab, rt.h_dma_alloc_bytes);
        rt.h_dma_slab = nullptr;
      }
      if (rt.h_cpu_cuda_host) {
        chf(rt.h_cpu_slab);
      } else {
        if (rt.h_cpu_registered && rt.h_cpu_slab) (void)cudaHostUnregister(rt.h_cpu_slab);
        if (rt.h_cpu_slab) kern::cpu::free_numa_bytes(rt.h_cpu_slab, rt.h_cpu_alloc_bytes);
        rt.h_cpu_slab = nullptr;
      }
      if (rt.h_cpu_u8_slab) {
        kern::cpu::free_numa_bytes(rt.h_cpu_u8_slab, rt.h_cpu_u8_alloc_bytes);
        rt.h_cpu_u8_slab = nullptr;
      }
    }
    layers_.clear();
    cf(d_output_norm_);
    free_dev_mat(head_);
    for (int i = 0; i < 2; ++i) {
      cf(d_dma_pingpong_[i]);
      cf(d_pf_cpu_pingpong_[i]);
      if (h_pf_stage_cuda_host_[i]) {
        chf(h_pf_cpu_stage_[i]);
      } else {
        if (h_pf_stage_registered_[i] && h_pf_cpu_stage_[i]) (void)cudaHostUnregister(h_pf_cpu_stage_[i]);
        if (h_pf_cpu_stage_[i]) kern::cpu::free_numa_bytes(h_pf_cpu_stage_[i], h_pf_stage_alloc_bytes_);
        h_pf_cpu_stage_[i] = nullptr;
      }
      cev(ev_dma_ready_[i]);
      cev(ev_dma_consumed_[i]);
      cev(ev_pf_cpu_ready_[i]);
      cev(ev_pf_cpu_consumed_[i]);
    }
    cev(ev_embd_copied_);
    embd_pin_pending_ = false;
    cf(d_x_); cf(d_x_norm_); cf(d_q_); cf(d_attn_out_); cf(d_k_raw_); cf(d_v_raw_);
    cf(d_attn_gate_); cf(d_proj_tmp_); cf(d_gate_buf_); cf(d_up_buf_); cf(d_ffn_accum_);
    cf(d_act_i8_); cf(d_act_scale_); cf(d_act_sum_);
    cf(d_ffn_in_i8_); cf(d_ffn_in_scale_); cf(d_ffn_in_sum_);
    cf(d_rot_f32_tmp_); cf(d_ffn_in_rot_f32_);
    cf(d_logits_); cf(d_argmax_); cf(d_lm_max_val_); cf(d_lm_blk_val_); cf(d_lm_blk_idx_);
    cf(d_argmax_pval_); cf(d_argmax_pidx_);
    cf(d_top20_s1_val_); cf(d_top20_s1_idx_); cf(d_top20_val_); cf(d_top20_idx_);
    chf(h_top20_val_pin_); chf(h_top20_idx_pin_); chf(h_argmax_pin_);
    cf(d_kv_commit_descs_);
    cf(d_positions_); cf(d_slots_swa_); cf(d_slots_glob_); cf(d_tree_mask_);
    cf(d_tap_bf16_); d_tap_alloc_bytes_ = 0;
    chf(h_embd_stage_pin_);
    chf(h_cpu_i8_pin_); chf(h_cpu_scale_pin_); chf(h_cpu_sum_pin_);
    chf(h_y_cpu_pin_);
    if (h_x_ready_flag_) {
      (void)cudaFreeHost(h_x_ready_flag_);
      h_x_ready_flag_ = nullptr;
      d_x_ready_flag_ = nullptr;
    }
    cev(pf_ev0_);
    cev(pf_ev1_);
    cst(compute_stream_);
    cst(dma_stream_);
  }

  ~Fitq1EngineBackend() override { cleanup(); }

  void reset_kv() override {
    seq_len_ = 0;
    max_seq_since_reset_ = 0;
    last_tree_m_ = 0;
  }

  void truncate_kv(int new_seq_len) override {
    seq_len_ = std::clamp(new_seq_len, 0, seq_len_);
    last_tree_m_ = 0;
  }

  bool can_reuse_kv_prefix(int prefix_len) const override {
    if (prefix_len <= 0 || prefix_len > seq_len_ || prefix_len >= cfg_.max_context) return false;
    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      if (!ls.is_sliding) continue;
      const auto& rt = layers_[static_cast<size_t>(l)];
      const int overwritten_end = std::max(0, max_seq_since_reset_ - rt.swa_ring_cap);
      const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
    return true;
  }

  int seq_len() const override { return seq_len_; }
  int device() const override { return cfg_.device; }
  bool uses_int8_kv() const override { return kv_int8_; }
  const model::DenseModelSpec& spec() const override { return spec_; }
  const plan::SplitPlan& split_plan() const override { return plan_; }
  const EngineStats& stats() const override { return stats_; }

  void prefetch_layer0_dma() override {
    if (layer0_dma_prefetched_) return;
    if (layers_.empty() || layers_[0].n_dma <= 0) return;
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (dma_pp_in_use_[0]) {
      AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_dma_consumed_[0], 0));
    }
    const auto& rt0 = layers_[0];
    AXD_F1_CK(cudaMemcpyAsync(d_dma_pingpong_[0], rt0.h_dma_slab, rt0.dma_lo.total_bytes,
                              cudaMemcpyHostToDevice, dma_stream_));
    AXD_F1_CK(cudaEventRecord(ev_dma_ready_[0], dma_stream_));
    (void)cudaStreamQuery(dma_stream_);
    dma_pp_in_use_[0] = true;
    layer0_dma_prefetched_ = true;
  }

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const bool same = (layer_ids.size() == tap_layer_ids_.size()) &&
                      std::equal(layer_ids.begin(), layer_ids.end(), tap_layer_ids_.begin());
    on_prefill_tap_chunk_ = std::move(on_prefill_chunk);
    if (same && (layer_ids.empty() || d_tap_bf16_ != nullptr)) return;
    tap_layer_ids_.assign(layer_ids.begin(), layer_ids.end());
    if (tap_layer_ids_.empty()) return;
    for (int32_t lid : tap_layer_ids_) {
      if (lid < 0 || lid >= spec_.n_layer) {
        vx::fail("Fitq1EngineBackend::configure_target_taps: layer_id {} out of [0, {})", lid, spec_.n_layer);
      }
    }
    const size_t need = static_cast<size_t>(max_batch_) * tap_layer_ids_.size() *
                        static_cast<size_t>(spec_.n_embd) * sizeof(uint16_t);
    if (need > d_tap_alloc_bytes_) {
      if (d_tap_bf16_) AXD_F1_CK(cudaFree(d_tap_bf16_));
      d_tap_bf16_ = nullptr;
      AXD_F1_CK(cudaMalloc(&d_tap_bf16_, need));
      d_tap_alloc_bytes_ = need;
    }
  }

  const uint16_t* tap_buffer_bf16() const override { return d_tap_bf16_; }
  int tap_concat_dim() const override { return static_cast<int>(tap_layer_ids_.size()) * spec_.n_embd; }

  SharedHeadView shared_output_head() const override {
    SharedHeadView v;
    v.d_weight = head_.is_plain8 ? head_.d_u8 : reinterpret_cast<const uint8_t*>(head_.d_streams);
    v.n_vocab = spec_.n_vocab;
    v.n_embd = spec_.n_embd;
    v.is_fitq1 = true;
    v.fitq1_is_plain8 = head_.is_plain8;
    v.fitq1_code = head_.code;
    v.d_fitq1_s_row = head_.d_s_row;
    v.d_fitq1_sign_in = head_.d_sign_in;
    v.d_fitq1_out_signs = head_.d_out_signs;
    v.fitq1_unit = head_.unit;
    v.fitq1_c256 = head_.c256;
    v.fitq1_rot_in = head_.rot_in;
    v.fitq1_rot_out = head_.rot_out;
    return v;
  }

  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const override {
    if (token_id < 0 || token_id >= spec_.n_vocab) {
      vx::fail("Fitq1EngineBackend::dequant_token_embedding: token_id {} out of [0, {})", token_id, spec_.n_vocab);
    }
    if (embed_rec_->kind == vx::fitq::StorageKind::Int8Row) {
      vx::fitq::decode_int8row_row_f32(*fitq_file_, *embed_rec_, token_id, out_f32);
    } else if (embed_rec_->kind == vx::fitq::StorageKind::PackedRow) {
      vx::fitq::decode_packedrow_row_f32(*fitq_file_, *embed_rec_, token_id, out_f32);
    } else {
      const int d = spec_.n_embd;
      const size_t eb = vx::fitq::exact_dtype_bytes(embed_rec_->dtype);
      const uint8_t* row = fitq_file_->part_data(embed_rec_->data) +
                           static_cast<size_t>(token_id) * static_cast<size_t>(d) * eb;
      if (embed_rec_->dtype == vx::fitq::ExactDtype::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::bf16_bits_to_f32(p[i]);
      } else if (embed_rec_->dtype == vx::fitq::ExactDtype::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::f16_bits_to_f32(p[i]);
      } else {
        std::memcpy(out_f32, row, static_cast<size_t>(d) * sizeof(float));
      }
    }
    if (scale != 1.0f) {
      for (int i = 0; i < spec_.n_embd; ++i) out_f32[i] *= scale;
    }
  }

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (prompt_tokens.empty()) vx::fail("Fitq1EngineBackend::prefill: empty prompt");
    if (static_cast<int64_t>(seq_len_) + static_cast<int64_t>(prompt_tokens.size()) >
        static_cast<int64_t>(cfg_.max_context)) {
      vx::fail("Fitq1EngineBackend::prefill: prompt length {} + seq_len {} exceeds max_context {}",
               prompt_tokens.size(), seq_len_, cfg_.max_context);
    }
    for (const auto& sp : mm_spans) {
      if (sp.num_tokens <= 0) continue;
      if (!sp.embeds_f32) vx::fail("Fitq1EngineBackend::prefill: null multimodal embeds_f32 span");
      if (sp.hidden_size > 0 && sp.hidden_size != spec_.n_embd) {
        vx::fail("Fitq1EngineBackend::prefill: vision hidden_size {} != target n_embd {}",
                 sp.hidden_size, spec_.n_embd);
      }
      const size_t need_elems = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(spec_.n_embd);
      if (sp.num_elems > 0 && sp.num_elems < need_elems) {
        vx::fail("Fitq1EngineBackend::prefill: multimodal embeds buffer too small ({} < {})",
                 sp.num_elems, need_elems);
      }
      if (sp.token_offset < 0 ||
          static_cast<size_t>(sp.token_offset) + static_cast<size_t>(sp.num_tokens) > prompt_tokens.size()) {
        vx::fail("Fitq1EngineBackend::prefill: multimodal span [{}, {}) out of prompt bounds ({})",
                 sp.token_offset, sp.token_offset + sp.num_tokens, prompt_tokens.size());
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const size_t total = prompt_tokens.size();
    const int micro_tile = (cfg_.prefill_superchunk_micro > 0)
                               ? std::min(max_batch_, cfg_.prefill_superchunk_micro)
                               : max_batch_;
    const bool sc_disabled = []() {
      const char* e = std::getenv("AXD_DISABLE_SUPERCHUNK");
      return e && e[0] == '1';
    }();
    bool used_sc = false;
    if (!sc_disabled && any_offload_ && total > static_cast<size_t>(micro_tile)) {
      used_sc = try_prefill_layer_first_superchunk(prompt_tokens, last_logits_out, mm_spans, micro_tile, next_tok);
    }

    const size_t pf_cap = static_cast<size_t>(max_batch_);
    std::vector<MultimodalEmbedSpan> chunk_spans;
    for (size_t off = 0; !used_sc && off < total; off += pf_cap) {
      const int chunk = static_cast<int>(std::min<size_t>(pf_cap, total - off));
      const bool is_last = (off + chunk == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = seq_len_ + i;

      chunk_spans.clear();
      const int c_lo = static_cast<int>(off);
      const int c_hi = c_lo + chunk;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(c_lo, sp.token_offset);
        const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          const size_t rskip = static_cast<size_t>(s_lo - sp.token_offset);
          chunk_spans.push_back(MultimodalEmbedSpan{
              s_lo - c_lo, s_hi - s_lo,
              sp.embeds_f32 + rskip * static_cast<size_t>(spec_.n_embd),
              spec_.n_embd,
              static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(spec_.n_embd)});
        }
      }

      const int chunk_start_pos = seq_len_;
      forward_body(prompt_tokens.data() + off, chunk, seq_len_,
                   pos.data(), nullptr, nullptr, nullptr,
                   /*is_prefill_chunk=*/(chunk > 16),
                   /*last_token_logits_only=*/true,
                   /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                   /*want_top20=*/false,
                   /*skip_lm_head=*/(!is_last),
                   chunk_spans);
      seq_len_ += chunk;
      max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);
      if (on_prefill_tap_chunk_ && d_tap_bf16_ != nullptr) {
        AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        const size_t tap_row_elems = tap_layer_ids_.size() * static_cast<size_t>(spec_.n_embd);
        for (int sub = 0; sub < chunk; sub += kPrefillChunkSize) {
          const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
          on_prefill_tap_chunk_(d_tap_bf16_ + static_cast<size_t>(sub) * tap_row_elems,
                                chunk_start_pos + sub, n_sub);
        }
      }
      if (is_last) {
        AXD_F1_CK(cudaMemcpyAsync(&next_tok, d_argmax_, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream_));
        if (last_logits_out) {
          AXD_F1_CK(cudaMemcpyAsync(last_logits_out, d_logits_,
                                    static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream_));
        }
      }
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    const auto t1 = std::chrono::steady_clock::now();
    stats_.prefill_tokens += total;
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  int32_t decode_one(int32_t token_id, float* logits_out) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    if (seq_len_ >= cfg_.max_context) {
      vx::fail("Fitq1EngineBackend::decode_one: seq_len {} reached max_context {}",
               seq_len_, cfg_.max_context);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t pos = seq_len_;
    forward_body(&token_id, 1, seq_len_, &pos, nullptr, nullptr, nullptr,
                 /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                 /*need_host_logits=*/(logits_out != nullptr),
                 /*want_top20=*/false, /*skip_lm_head=*/false, {});
    AXD_F1_CK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(int32_t),
                              cudaMemcpyDeviceToHost, compute_stream_));
    if (logits_out) {
      AXD_F1_CK(cudaMemcpyAsync(logits_out, d_logits_,
                                static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    const int32_t next_tok = h_argmax_pin_[0];
    seq_len_ += 1;
    max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_tokens += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out) override {
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int M = static_cast<int>(tree.tokens.size());
    if (M <= 0 || M > kMaxSpecWindow) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: M={} out of [1, {}]", M, kMaxSpecWindow);
    }
    if (static_cast<int>(tree.parent.size()) != M) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: parent.size() != tokens.size()");
    }
    if (seq_len_ >= cfg_.max_context) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: seq_len {} reached max_context {}",
               seq_len_, cfg_.max_context);
    }
    if (static_cast<int64_t>(seq_len_) + M >
        static_cast<int64_t>(cfg_.max_context) + kMaxSpecWindow) {
      vx::fail("Fitq1EngineBackend::evaluate_tree: seq_len {} + M {} exceeds KV buffer capacity",
               seq_len_, M);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> depth(static_cast<size_t>(M), 0);
    std::vector<int32_t> pos(static_cast<size_t>(M), 0);
    std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
    last_slots_swa_.resize(static_cast<size_t>(M));
    last_slots_glob_.resize(static_cast<size_t>(M));

    int swa_ring = std::max(1024, kPrefillChunkSize);
    for (int l = 0; l < spec_.n_layer; ++l) {
      if (spec_.layers[static_cast<size_t>(l)].is_sliding && layers_[static_cast<size_t>(l)].swa_ring_cap > 0) {
        swa_ring = layers_[static_cast<size_t>(l)].swa_ring_cap;
        break;
      }
    }
    for (int m = 0; m < M; ++m) {
      if (m == 0) {
        depth[0] = 0;
        mask[0] = 1u;
      } else {
        const int p = tree.parent[static_cast<size_t>(m)];
        if (p < 0 || p >= m) vx::fail("evaluate_tree: invalid parent[{}] = {}", m, p);
        depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
        mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
      }
      pos[static_cast<size_t>(m)] = seq_len_ + depth[static_cast<size_t>(m)];
      last_slots_swa_[static_cast<size_t>(m)] = swa_ring + m;
      last_slots_glob_[static_cast<size_t>(m)] = seq_len_ + m;
    }
    last_tree_m_ = M;

    const bool want_top20 = (top20_out != nullptr);
    forward_body(tree.tokens.data(), M, seq_len_,
                 pos.data(), last_slots_swa_.data(), last_slots_glob_.data(),
                 mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                 /*need_host_logits=*/(logits_out != nullptr), want_top20,
                 /*skip_lm_head=*/false, {});

    if (argmax_per_node) {
      AXD_F1_CK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_,
                                static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (want_top20) {
      const size_t k_cnt = static_cast<size_t>(M) * kern::gpu::kTopK20;
      AXD_F1_CK(cudaMemcpyAsync(h_top20_val_pin_, d_top20_val_,
                                k_cnt * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
      AXD_F1_CK(cudaMemcpyAsync(h_top20_idx_pin_, d_top20_idx_,
                                k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (logits_out) {
      AXD_F1_CK(cudaMemcpyAsync(logits_out, d_logits_,
                                static_cast<size_t>(M) * spec_.n_vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, compute_stream_));
    }
    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    if (argmax_per_node) {
      std::memcpy(argmax_per_node, h_argmax_pin_, static_cast<size_t>(M) * sizeof(int32_t));
    }
    if (want_top20) {
      for (int m = 0; m < M; ++m) {
        std::memcpy(top20_out[m].vals, h_top20_val_pin_ + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(float));
        std::memcpy(top20_out[m].ids, h_top20_idx_pin_ + static_cast<size_t>(m) * Top20Row::kK,
                    Top20Row::kK * sizeof(int32_t));
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_tree_path(std::span<const int32_t> accepted_nodes) override {
    if (accepted_nodes.empty()) return;
    AXD_F1_CK(cudaSetDevice(cfg_.device));
    const int K = static_cast<int>(accepted_nodes.size());
    if (K > kMaxSpecWindow) vx::fail("commit_tree_path: accepted_nodes.size() {} > {}", K, kMaxSpecWindow);
    if (seq_len_ + K > cfg_.max_context) {
      vx::fail("commit_tree_path: seq_len {} + K {} exceeds max_context {}",
               seq_len_, K, cfg_.max_context);
    }
    Fitq1TreeCommitPlan32 cplan{};
    cplan.seq_base = seq_len_;
    for (int step = 0; step < K; ++step) {
      const int node = accepted_nodes[static_cast<size_t>(step)];
      if (node < 0 || node >= last_tree_m_) vx::fail("commit_tree_path: node {} out of range", node);
      cplan.src_swa[step] = last_slots_swa_[static_cast<size_t>(node)];
      cplan.src_glob[step] = last_slots_glob_[static_cast<size_t>(node)];
    }
    const int max_kv_blocks = (max_kv_dim_ + 255) / 256;
    const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                    static_cast<unsigned>(spec_.n_layer));
    if (kv_int8_) {
      k_fitq1_commit_kv_all_layers<true><<<grid, 256, 0, compute_stream_>>>(d_kv_commit_descs_, cplan, K);
    } else {
      k_fitq1_commit_kv_all_layers<false><<<grid, 256, 0, compute_stream_>>>(d_kv_commit_descs_, cplan, K);
    }
    seq_len_ += K;
    max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);
    stats_.decode_tokens += accepted_nodes.size();
  }

 private:
  void stage_embeddings_to_dev(const int32_t* token_ids, int M, float* d_dst) {
    if (embd_pin_pending_ && ev_embd_copied_) {
      host_spin_wait_event(ev_embd_copied_);
      embd_pin_pending_ = false;
    }
    if (M <= kMaxSpecWindow && h_embd_stage_pin_) {
      for (int m = 0; m < M; ++m) {
        dequant_token_embedding(token_ids[m],
                                h_embd_stage_pin_ + static_cast<size_t>(m) * spec_.n_embd,
                                spec_.embd_scale);
      }
      AXD_F1_CK(cudaMemcpyAsync(d_dst, h_embd_stage_pin_,
                                static_cast<size_t>(M) * spec_.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream_));
      AXD_F1_CK(cudaEventRecord(ev_embd_copied_, compute_stream_));
      embd_pin_pending_ = true;
    } else {
      h_embd_dyn_.resize(static_cast<size_t>(M) * spec_.n_embd);
      for (int m = 0; m < M; ++m) {
        dequant_token_embedding(token_ids[m],
                                h_embd_dyn_.data() + static_cast<size_t>(m) * spec_.n_embd,
                                spec_.embd_scale);
      }
      AXD_F1_CK(cudaMemcpyAsync(d_dst, h_embd_dyn_.data(),
                                static_cast<size_t>(M) * spec_.n_embd * sizeof(float),
                                cudaMemcpyHostToDevice, compute_stream_));
    }
    if (spec_.has_embed_norm) {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream_>>>(
          d_dst, spec_.n_embd, nullptr, spec_.n_embd, spec_.rms_eps, false, d_dst, spec_.n_embd);
    }
  }

  void rotate_input(const float* d_in, const uint32_t* d_sign_in, int R, int K, int rot_in,
                    int8_t* dst_i8, float* dst_scale, int32_t* dst_sum, float* dst_f32) {
    if (cfg_.exact_fp32_fitq) {
      vx::mistral5::fitq1::launch_m5_fitq1_rot_f32(
          d_in, d_sign_in, R, K, rot_in, false, 0.0f, dst_f32, compute_stream_);
    } else {
      vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(
          d_in, d_sign_in, R, K, rot_in, false, 0.0f,
          dst_i8, dst_scale, dst_sum, dst_f32, compute_stream_);
    }
  }

  void linear_prerot(const DevFitq1Mat& w, int R,
                     const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                     const float* x_rot_f32,
                     float* y_out, int ld_y, bool add_to_y, float* y_tmp_opt = nullptr) {
    if (w.is_plain8) {
      vx::mistral5::fitq1::launch_m5_fitq1_plain8_linear(
          w.d_u8, w.d_s_row, w.d_out_signs, w.rot_out,
          x_i8, x_scale, x_sum, x_rot_f32,
          R, w.nrows, w.ncols, ld_y, add_to_y, cfg_.exact_fp32_fitq, false,
          y_out, y_tmp_opt, compute_stream_);
    } else {
      vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
          w.code, w.d_streams, w.d_s_row, w.d_out_signs, w.unit, w.c256, w.rot_out,
          x_i8, x_scale, x_sum, x_rot_f32,
          R, w.nrows, w.ncols, ld_y, add_to_y, cfg_.exact_fp32_fitq, false,
          y_out, y_tmp_opt, compute_stream_);
    }
  }

  // Runs one GPU FFN slice (`gate`, `up`, GLU, `down`) from a contiguous device slab (`d_slab`),
  // accumulating `y_tilde` (in `down` rotated output basis, i.e. `rot_out = 1`) into `d_ytilde_out`!
  void run_gpu_ffn_slab(const Fitq1LayerRuntime& rt,
                        const uint8_t* d_slab, const FfnSlabLayout& lo, int n_slice,
                        int M, const float* d_x_norm_for_up_re_rot,
                        const int8_t* d_in_i8, const float* d_in_scale, const int32_t* d_in_sum,
                        const float* d_in_f32,
                        bool acc_init, float* d_ytilde_out) {
    if (n_slice <= 0) return;
    const auto* g_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_gate_streams);
    const auto* g_sr = reinterpret_cast<const uint16_t*>(d_slab + lo.off_gate_srow);
    const auto* g_os = rt.gate_has_osigns ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_gate_osigns) : nullptr;
    const auto* u_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_up_streams);
    const auto* u_sr = reinterpret_cast<const uint16_t*>(d_slab + lo.off_up_srow);
    const auto* u_os = rt.up_has_osigns ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_up_osigns) : nullptr;
    const auto* d_st = reinterpret_cast<const uint32_t*>(d_slab + lo.off_dn_streams);
    const auto* d_si = rt.dn_has_signin ? reinterpret_cast<const uint32_t*>(d_slab + lo.off_dn_signin) : nullptr;

    // 1) Gate [M, n_slice]
    vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
        rt.gate_code, g_st, g_sr, g_os, rt.gate_unit, rt.gate_c256, rt.gate_rot_out,
        d_in_i8, d_in_scale, d_in_sum, d_in_f32,
        M, n_slice, spec_.n_embd, n_slice, /*add_to_y=*/false, cfg_.exact_fp32_fitq, false,
        d_gate_buf_, nullptr, compute_stream_);

    // 2) Up [M, n_slice] (reuses `d_in_*` when `gu_share_rot`, else rotates separately!)
    const int8_t* up_i8 = d_in_i8;
    const float* up_sc = d_in_scale;
    const int32_t* up_sm = d_in_sum;
    const float* up_f32 = d_in_f32;
    if (!rt.gu_share_rot) {
      rotate_input(d_x_norm_for_up_re_rot, rt.d_ffn_up_sign_in, M, spec_.n_embd, rt.ffn_up_rot_in,
                   d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
      up_i8 = d_act_i8_;
      up_sc = d_act_scale_;
      up_sm = d_act_sum_;
      up_f32 = d_rot_f32_tmp_;
    }
    vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
        rt.up_code, u_st, u_sr, u_os, rt.up_unit, rt.up_c256, rt.up_rot_out,
        up_i8, up_sc, up_sm, up_f32,
        M, n_slice, spec_.n_embd, n_slice, /*add_to_y=*/false, cfg_.exact_fp32_fitq, false,
        d_up_buf_, nullptr, compute_stream_);

    // 3) GLU in-place into `d_gate_buf_` -> `d_up_buf_` (`[M, n_slice]`) is now FREE as `f32_tmp` for `rot_a8`!
    const int glu_tot = M * n_slice;
    kern::gpu::k_glu_activate<<<(glu_tot + 255) / 256, 256, 0, compute_stream_>>>(
        d_gate_buf_, d_up_buf_, glu_tot, spec_.act == model::ActKind::GeGLU, d_gate_buf_);

    // 4) Input rotation of GLU hidden state `h` [M, n_slice] for `down_proj` (uses `d_up_buf_` as scratch when `n_slice > 4096`)
    rotate_input(d_gate_buf_, d_si, M, n_slice, rt.dn_rot_in,
                 d_act_i8_, d_act_scale_, d_act_sum_, d_up_buf_);

    // 5) Down projection in rotated output basis (`rot_out = 1`, zero temp buffer!) accumulating into `d_ytilde_out`!
    vx::mistral5::fitq1::launch_m5_fitq1_packed_linear(
        rt.dn_code, d_st, rt.d_dn_s_row, nullptr, rt.dn_unit, rt.dn_c256, /*rot_out=*/1,
        d_act_i8_, d_act_scale_, d_act_sum_, cfg_.exact_fp32_fitq ? d_up_buf_ : nullptr,
        M, spec_.n_embd, n_slice, spec_.n_embd, /*add_to_y=*/acc_init, cfg_.exact_fp32_fitq, false,
        d_ytilde_out, nullptr, compute_stream_);
  }

  void run_lm_head(const float* d_final_in, int logit_rows, bool need_host_logits, bool want_top20) {
    kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, compute_stream_>>>(
        d_final_in, spec_.n_embd, d_output_norm_, spec_.n_embd,
        spec_.rms_eps, spec_.norm_add_unit_offset, d_x_norm_, spec_.n_embd);

    rotate_input(d_x_norm_, head_.d_sign_in, logit_rows, spec_.n_embd, head_.rot_in,
                 d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);

    // Fast fused Plain8 LM Head + 2-Stage Argmax (zero global `d_logits` traffic for tiny R <= 4!).
    // For R >= 8 (M = 8/16/32 SpecTree), Ampere `m5_fitq1_plain8_imma` Tensor Cores are ~5x faster than scalar dp4a!
    // Valid whenever `output_multiplier > 0` because `softcap(mult * x)` is strictly monotonic!
    if (head_.is_plain8 && head_.rot_out == 1 && !need_host_logits && !want_top20 &&
        logit_rows <= 4 && spec_.output_multiplier > 0.0f && (spec_.n_embd & 15) == 0) {
      const bool ok = vx::mistral5::fitq1::launch_m5_fitq1_plain8_lm_argmax(
          head_.d_u8, head_.d_s_row,
          d_act_i8_, d_act_scale_, d_act_sum_,
          cfg_.exact_fp32_fitq ? d_rot_f32_tmp_ : nullptr,
          logit_rows, spec_.n_vocab, 0, spec_.n_embd, cfg_.exact_fp32_fitq,
          d_lm_blk_val_, d_lm_blk_idx_, d_lm_max_val_, d_argmax_, compute_stream_);
      if (ok) return;
    }

    linear_prerot(head_, logit_rows,
                  d_act_i8_, d_act_scale_, d_act_sum_,
                  cfg_.exact_fp32_fitq ? d_rot_f32_tmp_ : nullptr,
                  d_logits_, spec_.n_vocab, /*add_to_y=*/false, nullptr);

    if (want_top20) {
      kern::gpu::launch_logit_softcap_and_topk20(
          compute_stream_, d_logits_, logit_rows, spec_.n_vocab,
          spec_.final_logit_softcap, spec_.output_multiplier, need_host_logits,
          d_top20_s1_val_, d_top20_s1_idx_, d_top20_val_, d_top20_idx_, d_argmax_);
    } else {
      kern::gpu::launch_logit_softcap_and_argmax(
          compute_stream_, d_logits_, logit_rows, spec_.n_vocab,
          spec_.final_logit_softcap, d_argmax_, spec_.output_multiplier,
          need_host_logits, d_argmax_pval_, d_argmax_pidx_);
    }
  }

  void run_attention_sublayer(int l, float* d_xt, int M, int prefix_before,
                              const int32_t* d_pos, const int32_t* d_slots_swa,
                              const int32_t* d_slots_glob, const uint32_t* d_tree_mask) {
    const auto& ls = spec_.layers[static_cast<size_t>(l)];
    const auto& rt = layers_[static_cast<size_t>(l)];

    // 1) Attn RMSNorm + Shared Q/K/V/Gate Input Rotation
    kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream_>>>(
        d_xt, spec_.n_embd, rt.d_attn_norm, spec_.n_embd,
        spec_.rms_eps, spec_.norm_add_unit_offset, d_x_norm_, spec_.n_embd);

    rotate_input(d_x_norm_, rt.wq.d_sign_in, M, spec_.n_embd, rt.wq.rot_in,
                 d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);

    auto proj_attn = [&](const DevFitq1Mat& w, float* y_dst) {
      if (!w.valid) return;
      if (!rt.qkvg_share_rot && &w != &rt.wq) {
        rotate_input(d_x_norm_, w.d_sign_in, M, spec_.n_embd, w.rot_in,
                     d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);
      }
      linear_prerot(w, M, d_act_i8_, d_act_scale_, d_act_sum_,
                    cfg_.exact_fp32_fitq ? d_rot_f32_tmp_ : nullptr,
                    y_dst, w.nrows, false, nullptr);
    };
    proj_attn(rt.wq, d_q_);
    proj_attn(rt.wk, d_k_raw_);
    if (!ls.k_eq_v) proj_attn(rt.wv, d_v_raw_);
    if (ls.has_attn_gate) proj_attn(rt.wgate, d_attn_gate_);

    // 2) QK-Norm + RoPE + KV Cache Write + FlashAttention (`m16n8k16` on prefill!)
    const int32_t* d_layer_slots = ls.is_sliding ? d_slots_swa : d_slots_glob;
    const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
    const int prep_items = M * (ls.n_head + ls.n_head_kv);
    const int prep_grid = std::min(1024, (prep_items + 7) / 8);
    if (kv_int8_) {
      kern::gpu::launch_qkv_prep_and_cache_write<true>(
          compute_stream_, prep_grid, d_q_, d_k_raw_, ls.k_eq_v ? nullptr : d_v_raw_,
          rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
          M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
          ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
          ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
          d_pos, d_layer_slots, rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale);
      kern::gpu::launch_flash_attention<true>(
          compute_stream_, d_q_, rt.d_k_cache, rt.d_v_cache,
          M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
          ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
          d_pos, d_layer_slots, d_tree_mask,
          d_attn_out_, rt.d_k_scale, rt.d_v_scale, nullptr);
    } else {
      kern::gpu::launch_qkv_prep_and_cache_write<false>(
          compute_stream_, prep_grid, d_q_, d_k_raw_, ls.k_eq_v ? nullptr : d_v_raw_,
          rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
          M, ls.n_head, ls.n_head_kv, ls.head_dim, ls.rope_dim,
          ls.rope_base, spec_.rope_neox, ls.rope_proportional, spec_.rms_eps, spec_.norm_add_unit_offset,
          ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
          d_pos, d_layer_slots, rt.d_k_cache, rt.d_v_cache, nullptr, nullptr);
      kern::gpu::launch_flash_attention<false>(
          compute_stream_, d_q_, rt.d_k_cache, rt.d_v_cache,
          M, prefix_before, ls.n_head, ls.n_head_kv, ls.head_dim,
          ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
          d_pos, d_layer_slots, d_tree_mask,
          d_attn_out_, nullptr, nullptr, nullptr);
    }

    // 3) Optional Sigmoid Attention Gate + `o_proj` + Post-Attn RMSNorm & Residual Add
    if (ls.has_attn_gate) {
      const int gtot = M * ls.q_dim();
      kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, compute_stream_>>>(
          d_attn_out_, d_attn_gate_, gtot);
    }
    rotate_input(d_attn_out_, rt.wo.d_sign_in, M, ls.q_dim(), rt.wo.rot_in,
                 d_act_i8_, d_act_scale_, d_act_sum_, d_rot_f32_tmp_);

    const bool fuse_wo_res = !ls.has_post_attn_norm;
    linear_prerot(rt.wo, M, d_act_i8_, d_act_scale_, d_act_sum_,
                  cfg_.exact_fp32_fitq ? d_rot_f32_tmp_ : nullptr,
                  fuse_wo_res ? d_xt : d_proj_tmp_, spec_.n_embd, fuse_wo_res,
                  fuse_wo_res ? d_proj_tmp_ : nullptr);

    if (!fuse_wo_res) {
      kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
          d_xt, spec_.n_embd, d_proj_tmp_, spec_.n_embd, nullptr, 0,
          rt.d_post_attn_norm, nullptr, spec_.n_embd,
          spec_.effective_post_rms_eps(), spec_.norm_add_unit_offset);
    }
  }

  void forward_body(const int32_t* token_ids, int M, int prefix_before,
                    const int32_t* h_positions,
                    const int32_t* h_slots_swa,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits,
                    bool want_top20,
                    bool skip_lm_head,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans) {
    AXD_F1_CK(cudaSetDevice(cfg_.device));

    stage_embeddings_to_dev(token_ids, M, d_x_);
    for (const auto& sp : chunk_mm_spans) {
      if (sp.num_tokens > 0 && sp.embeds_f32 && sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
        AXD_F1_CK(cudaMemcpyAsync(d_x_ + static_cast<size_t>(sp.token_offset) * spec_.n_embd,
                                  sp.embeds_f32,
                                  static_cast<size_t>(sp.num_tokens) * spec_.n_embd * sizeof(float),
                                  cudaMemcpyHostToDevice, compute_stream_));
      }
    }

    AXD_F1_CK(cudaMemcpyAsync(d_positions_, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, compute_stream_));
    if (h_slots_swa) {
      AXD_F1_CK(cudaMemcpyAsync(d_slots_swa_, h_slots_swa, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));
    }
    if (h_slots_glob) {
      AXD_F1_CK(cudaMemcpyAsync(d_slots_glob_, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));
    }
    if (h_tree_mask) {
      AXD_F1_CK(cudaMemcpyAsync(d_tree_mask_, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, compute_stream_));
    }

    // Depth-2 Bubble-Free PCIe DMA Pipeline
    int next_dma_l = 0;
    int next_pf_l = 0;

    auto enqueue_dma_l = [&](int l) {
      if (l < 0 || l >= spec_.n_layer || l < next_dma_l) return;
      next_dma_l = l + 1;
      const auto& rt = layers_[static_cast<size_t>(l)];
      if (rt.n_dma <= 0) return;
      const int pp = l & 1;
      if (l == 0 && layer0_dma_prefetched_) {
        layer0_dma_prefetched_ = false;
        dma_pp_in_use_[pp] = true;
        return;
      }
      if (dma_pp_in_use_[pp]) {
        AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_dma_consumed_[pp], 0));
      }
      AXD_F1_CK(cudaMemcpyAsync(d_dma_pingpong_[pp], rt.h_dma_slab, rt.dma_lo.total_bytes,
                                cudaMemcpyHostToDevice, dma_stream_));
      AXD_F1_CK(cudaEventRecord(ev_dma_ready_[pp], dma_stream_));
      dma_pp_in_use_[pp] = true;
    };

    auto enqueue_pf_l = [&](int l) {
      if (!is_prefill_chunk || l < 0 || l >= spec_.n_layer || l < next_pf_l) return;
      next_pf_l = l + 1;
      const auto& rt = layers_[static_cast<size_t>(l)];
      if (rt.n_cpu <= 0 || !rt.h_cpu_slab) return;
      const int pp = l & 1;
      if (pf_cpu_pp_in_use_[pp]) {
        if (rt.h_cpu_registered) {
          AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_pf_cpu_consumed_[pp], 0));
        } else {
          host_spin_wait_event(ev_pf_cpu_consumed_[pp]);
        }
      }
      if (rt.h_cpu_registered) {
        AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_));
      } else {
        std::memcpy(h_pf_cpu_stage_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes);
        AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], h_pf_cpu_stage_[pp], rt.cpu_lo.total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_));
      }
      AXD_F1_CK(cudaEventRecord(ev_pf_cpu_ready_[pp], dma_stream_));
      pf_cpu_pp_in_use_[pp] = true;
    };

    enqueue_dma_l(0);
    enqueue_dma_l(1);
    enqueue_pf_l(0);
    if (is_prefill_chunk && spec_.n_layer > 1 && layers_[1].h_cpu_registered) enqueue_pf_l(1);
    if (any_offload_) (void)cudaStreamQuery(dma_stream_);

    const float post_eps = spec_.effective_post_rms_eps();
    double step_cpu_ms = 0.0;
    double step_xw_ms = 0.0;
    const bool prof_dec = dec_prof_enabled_ && !is_prefill_chunk && (stats_.decode_steps == 2);
    double dp_attn = 0.0, dp_rot = 0.0, dp_vram = 0.0, dp_dma = 0.0, dp_post = 0.0, dp_head = 0.0;
    auto dp_tic = [&]() {
      if (prof_dec) AXD_F1_CK(cudaEventRecord(pf_ev0_, compute_stream_));
    };
    auto dp_toc = [&](double& acc) {
      if (prof_dec) {
        AXD_F1_CK(cudaEventRecord(pf_ev1_, compute_stream_));
        AXD_F1_CK(cudaEventSynchronize(pf_ev1_));
        float ms = 0.0f;
        AXD_F1_CK(cudaEventElapsedTime(&ms, pf_ev0_, pf_ev1_));
        acc += static_cast<double>(ms);
      }
    };

    for (int l = 0; l < spec_.n_layer; ++l) {
      const auto& ls = spec_.layers[static_cast<size_t>(l)];
      const auto& rt = layers_[static_cast<size_t>(l)];
      const int pp = l & 1;

      enqueue_dma_l(l + 1);
      enqueue_pf_l(l + 1);

      // ---- 1. Attention Sub-Layer ----
      dp_tic();
      run_attention_sublayer(l, d_x_, M, prefix_before, d_positions_,
                             h_slots_swa ? d_slots_swa_ : nullptr,
                             h_slots_glob ? d_slots_glob_ : nullptr,
                             h_tree_mask ? d_tree_mask_ : nullptr);
      dp_toc(dp_attn);

      // ---- 2. FFN Sub-Layer ----
      dp_tic();
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, compute_stream_>>>(
          d_x_, spec_.n_embd, rt.d_ffn_norm, spec_.n_embd,
          spec_.rms_eps, spec_.norm_add_unit_offset, d_x_norm_, spec_.n_embd);

      const bool run_cpu_avx2 = (!is_prefill_chunk && rt.n_cpu > 0 && cpu_pool_ != nullptr);
      // Note: Even in exact_fp32_fitq mode, CPU pool takes A8 (`x_i8/x_scale/x_sum`), so produce A8 when CPU runs!
      if (cfg_.exact_fp32_fitq) {
        vx::mistral5::fitq1::launch_m5_fitq1_rot_f32(
            d_x_norm_, rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
            false, 0.0f, d_ffn_in_rot_f32_, compute_stream_);
      }
      if (!cfg_.exact_fp32_fitq || run_cpu_avx2) {
        vx::mistral5::fitq1::launch_m5_fitq1_rot_a8(
            d_x_norm_, rt.d_ffn_gate_sign_in, M, spec_.n_embd, rt.ffn_gate_rot_in,
            false, 0.0f, d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, d_rot_f32_tmp_, compute_stream_);
      }

      uint32_t expected_tag = 0;
      if (run_cpu_avx2) {
        if (++x_ready_tag_ == 0u) x_ready_tag_ = 1u;
        expected_tag = x_ready_tag_;
        k_copy_a8_to_mapped_and_ring<<<1, 256, 0, compute_stream_>>>(
            d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_, M, spec_.n_embd,
            d_cpu_i8_mapped_, d_cpu_scale_mapped_, d_cpu_sum_mapped_,
            d_x_ready_flag_, expected_tag);
        (void)cudaStreamQuery(compute_stream_);
      }
      dp_toc(dp_rot);

      // GPU Static VRAM FFN slice [0 .. n_vram) -> accumulates `y_tilde` in `d_ffn_accum_`!
      dp_tic();
      bool gpu_acc_init = false;
      if (rt.n_vram > 0) {
        run_gpu_ffn_slab(rt, rt.d_vram_slab, rt.vram_lo, rt.n_vram, M, d_x_norm_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : nullptr,
                         false, d_ffn_accum_);
        gpu_acc_init = true;
      }
      dp_toc(dp_vram);

      // Launch 24-Core AVX2 CPU FFN slice IN PARALLEL with GPU VRAM + Stream-1 PCIe DMA!
      if (run_cpu_avx2) {
        const auto tw0 = std::chrono::steady_clock::now();
        host_spin_wait_flag(h_x_ready_flag_, expected_tag, compute_stream_);
        const auto tw1 = std::chrono::steady_clock::now();
        step_xw_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        vx::mistral5::fitq1_cpu::DenseFfnJob job;
        job.gate_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_streams);
        job.gate_s_row = reinterpret_cast<const uint16_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_srow);
        job.gate_out_signs = rt.gate_has_osigns
                                 ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_gate_osigns)
                                 : nullptr;
        job.gate_unit = rt.gate_unit;
        job.gate_c256 = rt.gate_c256;
        job.gate_code = rt.gate_code;
        job.gate_rot_out = static_cast<uint16_t>(rt.gate_rot_out);

        job.up_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_streams);
        job.up_s_row = reinterpret_cast<const uint16_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_srow);
        job.up_out_signs = rt.up_has_osigns
                               ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_up_osigns)
                               : nullptr;
        job.up_unit = rt.up_unit;
        job.up_c256 = rt.up_c256;
        job.up_code = rt.up_code;
        job.up_rot_out = static_cast<uint16_t>(rt.up_rot_out);

        job.dn_streams = reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_streams);
        job.dn_s_row = rt.h_dn_s_row.data();
        job.dn_out_signs = rt.h_dn_out_signs.empty() ? nullptr : rt.h_dn_out_signs.data();
        job.dn_sign_in = rt.dn_has_signin
                             ? reinterpret_cast<const uint32_t*>(rt.h_cpu_slab + rt.cpu_lo.off_dn_signin)
                             : nullptr;
        job.dn_unit = rt.dn_unit;
        job.dn_c256 = rt.dn_c256;
        job.dn_code = rt.dn_code;
        job.dn_rot_in = static_cast<uint16_t>(rt.dn_rot_in);
        job.dn_rot_out = static_cast<uint16_t>(rt.dn_rot_out);

        job.x_i8 = h_cpu_i8_pin_;
        job.x_scale = h_cpu_scale_pin_;
        job.x_sum = h_cpu_sum_pin_;
        if (rt.h_cpu_u8_slab) {
          job.gate_u8 = rt.h_cpu_u8_slab + rt.off_u8_gate;
          job.up_u8 = rt.h_cpu_u8_slab + rt.off_u8_up;
          job.dn_u8 = rt.h_cpu_u8_slab + rt.off_u8_dn;
        }
        job.R = M;
        job.n_embd = spec_.n_embd;
        job.n_cpu = rt.n_cpu;
        job.is_geglu = (spec_.act == model::ActKind::GeGLU);
        job.y_out = h_y_cpu_pin_;
        job.ld_y = spec_.n_embd;
        cpu_pool_->submit(job);
      }

      // Async PCIe DMA FFN slice [n_vram .. n_vram + n_dma)
      dp_tic();
      if (rt.n_dma > 0) {
        AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_dma_ready_[pp], 0));
        run_gpu_ffn_slab(rt, d_dma_pingpong_[pp], rt.dma_lo, rt.n_dma, M, d_x_norm_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : nullptr,
                         gpu_acc_init, d_ffn_accum_);
        gpu_acc_init = true;
        AXD_F1_CK(cudaEventRecord(ev_dma_consumed_[pp], compute_stream_));
        enqueue_dma_l(l + 2);
      }
      dp_toc(dp_dma);

      // Prefill CPU-slab streaming over PCIe DMA -> GPU IMMA
      if (is_prefill_chunk && rt.n_cpu > 0) {
        AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_pf_cpu_ready_[pp], 0));
        run_gpu_ffn_slab(rt, d_pf_cpu_pingpong_[pp], rt.cpu_lo, rt.n_cpu, M, d_x_norm_,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : nullptr,
                         gpu_acc_init, d_ffn_accum_);
        gpu_acc_init = true;
        AXD_F1_CK(cudaEventRecord(ev_pf_cpu_consumed_[pp], compute_stream_));
        if (l + 2 < spec_.n_layer && layers_[static_cast<size_t>(l + 2)].h_cpu_registered) {
          enqueue_pf_l(l + 2);
        }
      }

      // Single inverse output rotation R_out^-1 on the combined GPU `y_tilde` (`vram + dma [+ pf_cpu]`)!
      dp_tic();
      if (gpu_acc_init && rt.dn_rot_out > 1) {
        vx::mistral5::fitq1::launch_m5_fitq1_inv_rot_out(
            d_ffn_accum_, rt.d_dn_out_signs, M, spec_.n_embd, spec_.n_embd, spec_.n_embd,
            rt.dn_rot_out, /*add_to_y=*/false, d_ffn_accum_, compute_stream_);
      }

      if (any_offload_ && plan_.hw.is_wddm) {
        (void)cudaStreamQuery(dma_stream_);
        (void)cudaStreamQuery(compute_stream_);
      }

      if (run_cpu_avx2) {
        step_cpu_ms += cpu_pool_->wait();
      }

      // Join GPU FFN (`d_ffn_accum_`) + Zero-Copy Mapped CPU FFN (`d_y_cpu_mapped_`) + Post-FFN RMSNorm + Residual!
      const float* p_a = gpu_acc_init ? d_ffn_accum_ : (run_cpu_avx2 ? d_y_cpu_mapped_ : nullptr);
      const float* p_b = (gpu_acc_init && run_cpu_avx2) ? d_y_cpu_mapped_ : nullptr;
      if (p_a) {
        kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, compute_stream_>>>(
            d_x_, spec_.n_embd, p_a, spec_.n_embd, p_b, p_b ? spec_.n_embd : 0,
            ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
            rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
      }
      dp_toc(dp_post);

      // Capture DFlash Target Taps if enabled
      if (d_tap_bf16_ != nullptr && !tap_layer_ids_.empty()) {
        const int num_taps = static_cast<int>(tap_layer_ids_.size());
        for (int ts = 0; ts < num_taps; ++ts) {
          if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
            const int tot_el = M * spec_.n_embd;
            k_fitq1_pack_layer_tap_bf16<<<(tot_el + 255) / 256, 256, 0, compute_stream_>>>(
                d_x_, spec_.n_embd, M, ts, num_taps, d_tap_bf16_);
          }
        }
      }
    }

    if (!is_prefill_chunk) {
      stats_.last_step_cpu_ms = step_cpu_ms;
      stats_.last_step_xwait_ms = step_xw_ms;
    }

    if (!skip_lm_head) {
      dp_tic();
      const int logit_rows = last_token_logits_only ? 1 : M;
      const float* d_final_in = last_token_logits_only
                                    ? (d_x_ + static_cast<size_t>(M - 1) * spec_.n_embd)
                                    : d_x_;
      run_lm_head(d_final_in, logit_rows, need_host_logits, want_top20);
      dp_toc(dp_head);
    }
    if (prof_dec) {
      std::printf("[FITQ1-DECODE-PROF] M=%d | attn=%.1f ms | rot=%.1f ms | vram_ffn=%.1f ms | dma_wait+ffn=%.1f ms | post=%.1f ms | head=%.1f ms | cpu=%.1f ms | xw=%.1f ms\n",
                  M, dp_attn, dp_rot, dp_vram, dp_dma, dp_post, dp_head, step_cpu_ms, step_xw_ms);
    }
  }

  // Layer-First Super-Chunk Offload Prefill for FITQ 1.0 (streams each layer's offload ONCE per 1024..4096 tokens!).
  bool try_prefill_layer_first_superchunk(std::span<const int32_t> prompt_tokens,
                                          float* last_logits_out,
                                          std::span<const MultimodalEmbedSpan> mm_spans,
                                          int micro_tile,
                                          int32_t& out_next_tok) {
    const size_t total = prompt_tokens.size();
    if (total <= static_cast<size_t>(micro_tile)) return false;

    const size_t bytes_per_tok = 2ull * static_cast<size_t>(spec_.n_embd) * sizeof(float) + sizeof(int32_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const uint64_t nvml_free = plan::query_physical_free_vram_bytes(cfg_.device, dev_pci_bus_id_);
    if (nvml_free > 0) free_b = static_cast<size_t>(nvml_free);
    const size_t base_guard = plan_.hw.is_wddm ? (320ull << 20) : (160ull << 20);
    const size_t safety_reserve = std::max<size_t>(base_guard, cfg_.reserved_vram_after_engine + (192ull << 20));
    if (free_b <= safety_reserve) return false;
    const size_t avail_b = free_b - safety_reserve;

    const size_t aligned_total = ((total + static_cast<size_t>(micro_tile) - 1) / static_cast<size_t>(micro_tile)) *
                                 static_cast<size_t>(micro_tile);
    const size_t max_sc = std::min<size_t>(4096ull, aligned_total);
    size_t sc_cap = 0;
    for (size_t cand = max_sc; cand >= static_cast<size_t>(2 * micro_tile); cand -= static_cast<size_t>(micro_tile)) {
      if (cand * bytes_per_tok <= avail_b) {
        sc_cap = cand;
        break;
      }
    }
    if (sc_cap < static_cast<size_t>(2 * micro_tile)) return false;

    struct ScVramGuard {
      float* d_sc_x = nullptr;
      float* d_sc_ffn = nullptr;
      int32_t* d_sc_pos = nullptr;
      ~ScVramGuard() {
        if (d_sc_x) (void)cudaFree(d_sc_x);
        if (d_sc_ffn) (void)cudaFree(d_sc_ffn);
        if (d_sc_pos) (void)cudaFree(d_sc_pos);
      }
    } sc;

    if (cudaMalloc(&sc.d_sc_x, sc_cap * static_cast<size_t>(spec_.n_embd) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sc_ffn, sc_cap * static_cast<size_t>(spec_.n_embd) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.d_sc_pos, sc_cap * sizeof(int32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }

    const bool want_taps = (on_prefill_tap_chunk_ && d_tap_bf16_ != nullptr && !tap_layer_ids_.empty());
    const int num_taps = want_taps ? static_cast<int>(tap_layer_ids_.size()) : 0;
    std::vector<std::vector<uint16_t>> h_sc_taps_slot;
    std::vector<uint16_t> h_tap_interleave;
    if (want_taps) {
      h_sc_taps_slot.resize(static_cast<size_t>(num_taps));
      for (int ts = 0; ts < num_taps; ++ts) {
        h_sc_taps_slot[static_cast<size_t>(ts)].resize(sc_cap * static_cast<size_t>(spec_.n_embd));
      }
      h_tap_interleave.resize(static_cast<size_t>(kPrefillChunkSize) * static_cast<size_t>(num_taps) *
                              static_cast<size_t>(spec_.n_embd));
    }

    if (pf_prof_enabled_) {
      std::printf("[FITQ1-PREFILL-SC] total=%zu sc_cap=%zu micro=%d vram=%.1f MiB\n",
                  total, sc_cap, micro_tile, (sc_cap * bytes_per_tok) / 1048576.0);
    }

    std::vector<int32_t> h_sc_pos(sc_cap);
    const float post_eps = spec_.effective_post_rms_eps();

    for (size_t sc_off = 0; sc_off < total; sc_off += sc_cap) {
      const int S_len = static_cast<int>(std::min<size_t>(sc_cap, total - sc_off));
      const bool is_last_sc = (sc_off + static_cast<size_t>(S_len) == total);
      const int sc_base_pos = seq_len_;
      const int n_tiles = (S_len + micro_tile - 1) / micro_tile;

      for (int i = 0; i < S_len; ++i) h_sc_pos[static_cast<size_t>(i)] = sc_base_pos + i;
      AXD_F1_CK(cudaMemcpyAsync(sc.d_sc_pos, h_sc_pos.data(),
                                static_cast<size_t>(S_len) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, compute_stream_));

      // 1. Stage Embeddings + Multimodal scatter into `sc.d_sc_x`
      for (int t = 0; t < n_tiles; ++t) {
        const int t_off = t * micro_tile;
        const int m_t = std::min(micro_tile, S_len - t_off);
        float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd;
        stage_embeddings_to_dev(prompt_tokens.data() + sc_off + static_cast<size_t>(t_off), m_t, d_xt);
        if (m_t <= kMaxSpecWindow && h_embd_stage_pin_) {
          AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        }
      }
      const int sc_lo = static_cast<int>(sc_off);
      const int sc_hi = sc_lo + S_len;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(sc_lo, sp.token_offset);
        const int s_hi = std::min(sc_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          const size_t rskip = static_cast<size_t>(s_lo - sp.token_offset);
          AXD_F1_CK(cudaMemcpyAsync(
              sc.d_sc_x + static_cast<size_t>(s_lo - sc_lo) * spec_.n_embd,
              sp.embeds_f32 + rskip * static_cast<size_t>(spec_.n_embd),
              static_cast<size_t>(s_hi - s_lo) * spec_.n_embd * sizeof(float),
              cudaMemcpyHostToDevice, compute_stream_));
        }
      }

      // Depth-2 PCIe DMA pipeline for this SuperChunk
      int next_dma_l = 0;
      int next_pf_l = 0;
      auto enqueue_dma_l = [&](int l) {
        if (l < 0 || l >= spec_.n_layer || l < next_dma_l) return;
        next_dma_l = l + 1;
        const auto& rt = layers_[static_cast<size_t>(l)];
        if (rt.n_dma <= 0) return;
        const int pp = l & 1;
        if (l == 0 && layer0_dma_prefetched_) {
          layer0_dma_prefetched_ = false;
          dma_pp_in_use_[pp] = true;
          return;
        }
        if (dma_pp_in_use_[pp]) AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_dma_consumed_[pp], 0));
        AXD_F1_CK(cudaMemcpyAsync(d_dma_pingpong_[pp], rt.h_dma_slab, rt.dma_lo.total_bytes,
                                  cudaMemcpyHostToDevice, dma_stream_));
        AXD_F1_CK(cudaEventRecord(ev_dma_ready_[pp], dma_stream_));
        dma_pp_in_use_[pp] = true;
      };
      auto enqueue_pf_l = [&](int l) {
        if (l < 0 || l >= spec_.n_layer || l < next_pf_l) return;
        next_pf_l = l + 1;
        const auto& rt = layers_[static_cast<size_t>(l)];
        if (rt.n_cpu <= 0 || !rt.h_cpu_slab) return;
        const int pp = l & 1;
        if (pf_cpu_pp_in_use_[pp]) {
          if (rt.h_cpu_registered) AXD_F1_CK(cudaStreamWaitEvent(dma_stream_, ev_pf_cpu_consumed_[pp], 0));
          else host_spin_wait_event(ev_pf_cpu_consumed_[pp]);
        }
        if (rt.h_cpu_registered) {
          AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream_));
        } else {
          std::memcpy(h_pf_cpu_stage_[pp], rt.h_cpu_slab, rt.cpu_lo.total_bytes);
          AXD_F1_CK(cudaMemcpyAsync(d_pf_cpu_pingpong_[pp], h_pf_cpu_stage_[pp], rt.cpu_lo.total_bytes,
                                    cudaMemcpyHostToDevice, dma_stream_));
        }
        AXD_F1_CK(cudaEventRecord(ev_pf_cpu_ready_[pp], dma_stream_));
        pf_cpu_pp_in_use_[pp] = true;
      };

      enqueue_dma_l(0);
      enqueue_dma_l(1);
      enqueue_pf_l(0);
      if (spec_.n_layer > 1 && layers_[1].h_cpu_registered) enqueue_pf_l(1);
      (void)cudaStreamQuery(dma_stream_);

      // 2. Layer-First Super-Chunk Loop
      for (int l = 0; l < spec_.n_layer; ++l) {
        const auto& ls = spec_.layers[static_cast<size_t>(l)];
        const auto& rt = layers_[static_cast<size_t>(l)];
        const int pp = l & 1;
        const bool has_offload_l = (rt.n_dma > 0) || (rt.n_cpu > 0);

        enqueue_dma_l(l + 1);
        enqueue_pf_l(l + 1);

        // Phase A: Attention + Static VRAM FFN across all `n_tiles` (hides 100% of Layer `l` PCIe DMA!)
        for (int t = 0; t < n_tiles; ++t) {
          const int t_off = t * micro_tile;
          const int m_t = std::min(micro_tile, S_len - t_off);
          float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd;
          float* d_ft = sc.d_sc_ffn + static_cast<size_t>(t_off) * spec_.n_embd;
          const int32_t* d_pos_t = sc.d_sc_pos + t_off;

          run_attention_sublayer(l, d_xt, m_t, sc_base_pos + t_off, d_pos_t, nullptr, nullptr, nullptr);

          if (rt.n_vram > 0) {
            kern::gpu::k_rmsnorm_rows<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, rt.d_ffn_norm, spec_.n_embd,
                spec_.rms_eps, spec_.norm_add_unit_offset, d_x_norm_, spec_.n_embd);
            rotate_input(d_x_norm_, rt.d_ffn_gate_sign_in, m_t, spec_.n_embd, rt.ffn_gate_rot_in,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : d_rot_f32_tmp_);
            run_gpu_ffn_slab(rt, rt.d_vram_slab, rt.vram_lo, rt.n_vram, m_t, d_x_norm_,
                             d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                             cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : nullptr,
                             false, d_ft);
          }

          if (!has_offload_l) {
            if (rt.n_vram > 0 && rt.dn_rot_out > 1) {
              vx::mistral5::fitq1::launch_m5_fitq1_inv_rot_out(
                  d_ft, rt.d_dn_out_signs, m_t, spec_.n_embd, spec_.n_embd, spec_.n_embd,
                  rt.dn_rot_out, false, d_ft, compute_stream_);
            }
            if (rt.n_vram == 0) {
              AXD_F1_CK(cudaMemsetAsync(d_ft, 0, static_cast<size_t>(m_t) * spec_.n_embd * sizeof(float), compute_stream_));
            }
            kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, d_ft, spec_.n_embd, nullptr, 0,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
          }
        }

        // Phase B: Streamed DMA + PF-CPU FFN across ALL `n_tiles` (reuses Layer `l` DMA buffer `n_tiles`x!)
        if (has_offload_l) {
          if (rt.n_dma > 0) AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_dma_ready_[pp], 0));
          if (rt.n_cpu > 0) AXD_F1_CK(cudaStreamWaitEvent(compute_stream_, ev_pf_cpu_ready_[pp], 0));

          for (int t = 0; t < n_tiles; ++t) {
            const int t_off = t * micro_tile;
            const int m_t = std::min(micro_tile, S_len - t_off);
            float* d_xt = sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd;
            float* d_ft = sc.d_sc_ffn + static_cast<size_t>(t_off) * spec_.n_embd;

            kern::gpu::k_rmsnorm_rows<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, rt.d_ffn_norm, spec_.n_embd,
                spec_.rms_eps, spec_.norm_add_unit_offset, d_x_norm_, spec_.n_embd);
            rotate_input(d_x_norm_, rt.d_ffn_gate_sign_in, m_t, spec_.n_embd, rt.ffn_gate_rot_in,
                         d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                         cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : d_rot_f32_tmp_);

            bool acc_init = (rt.n_vram > 0);
            if (rt.n_dma > 0) {
              run_gpu_ffn_slab(rt, d_dma_pingpong_[pp], rt.dma_lo, rt.n_dma, m_t, d_x_norm_,
                               d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                               cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : nullptr,
                               acc_init, d_ft);
              acc_init = true;
            }
            if (rt.n_cpu > 0) {
              run_gpu_ffn_slab(rt, d_pf_cpu_pingpong_[pp], rt.cpu_lo, rt.n_cpu, m_t, d_x_norm_,
                               d_ffn_in_i8_, d_ffn_in_scale_, d_ffn_in_sum_,
                               cfg_.exact_fp32_fitq ? d_ffn_in_rot_f32_ : nullptr,
                               acc_init, d_ft);
              acc_init = true;
            }
            if (acc_init && rt.dn_rot_out > 1) {
              vx::mistral5::fitq1::launch_m5_fitq1_inv_rot_out(
                  d_ft, rt.d_dn_out_signs, m_t, spec_.n_embd, spec_.n_embd, spec_.n_embd,
                  rt.dn_rot_out, false, d_ft, compute_stream_);
            }
            kern::gpu::k_sublayer_postnorm_residual<<<m_t, 256, 0, compute_stream_>>>(
                d_xt, spec_.n_embd, d_ft, spec_.n_embd, nullptr, 0,
                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                rt.d_layer_scalar, spec_.n_embd, post_eps, spec_.norm_add_unit_offset);
          }

          if (rt.n_dma > 0) {
            AXD_F1_CK(cudaEventRecord(ev_dma_consumed_[pp], compute_stream_));
            enqueue_dma_l(l + 2);
          }
          if (rt.n_cpu > 0) {
            AXD_F1_CK(cudaEventRecord(ev_pf_cpu_consumed_[pp], compute_stream_));
            if (l + 2 < spec_.n_layer && layers_[static_cast<size_t>(l + 2)].h_cpu_registered) {
              enqueue_pf_l(l + 2);
            }
          }
          if (plan_.hw.is_wddm) {
            (void)cudaStreamQuery(dma_stream_);
            (void)cudaStreamQuery(compute_stream_);
          }
        }

        if (want_taps) {
          for (int ts = 0; ts < num_taps; ++ts) {
            if (tap_layer_ids_[static_cast<size_t>(ts)] == l) {
              for (int t = 0; t < n_tiles; ++t) {
                const int t_off = t * micro_tile;
                const int m_t = std::min(micro_tile, S_len - t_off);
                const int n_el = m_t * spec_.n_embd;
                k_fitq1_pack_single_tap_bf16<<<(n_el + 255) / 256, 256, 0, compute_stream_>>>(
                    sc.d_sc_x + static_cast<size_t>(t_off) * spec_.n_embd, n_el, d_tap_bf16_);
                AXD_F1_CK(cudaMemcpyAsync(
                    h_sc_taps_slot[static_cast<size_t>(ts)].data() + static_cast<size_t>(t_off) * spec_.n_embd,
                    d_tap_bf16_, static_cast<size_t>(n_el) * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, compute_stream_));
              }
            }
          }
        }
      }

      seq_len_ += S_len;
      max_seq_since_reset_ = std::max(max_seq_since_reset_, seq_len_);

      if (want_taps) {
        AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
        const size_t H = static_cast<size_t>(spec_.n_embd);
        const size_t tap_row_elems = static_cast<size_t>(num_taps) * H;
        for (int sub = 0; sub < S_len; sub += kPrefillChunkSize) {
          const int n_sub = std::min(kPrefillChunkSize, S_len - sub);
          for (int m = 0; m < n_sub; ++m) {
            for (int ts = 0; ts < num_taps; ++ts) {
              std::memcpy(h_tap_interleave.data() + (static_cast<size_t>(m) * num_taps + ts) * H,
                          h_sc_taps_slot[static_cast<size_t>(ts)].data() + static_cast<size_t>(sub + m) * H,
                          H * sizeof(uint16_t));
            }
          }
          AXD_F1_CK(cudaMemcpy(d_tap_bf16_, h_tap_interleave.data(),
                               static_cast<size_t>(n_sub) * tap_row_elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice));
          on_prefill_tap_chunk_(d_tap_bf16_, sc_base_pos + sub, n_sub);
        }
      }

      if (is_last_sc) {
        const float* d_final_in = sc.d_sc_x + static_cast<size_t>(S_len - 1) * spec_.n_embd;
        run_lm_head(d_final_in, 1, last_logits_out != nullptr, false);
        AXD_F1_CK(cudaMemcpyAsync(&out_next_tok, d_argmax_, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, compute_stream_));
        if (last_logits_out) {
          AXD_F1_CK(cudaMemcpyAsync(last_logits_out, d_logits_,
                                    static_cast<size_t>(spec_.n_vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, compute_stream_));
        }
      }
    }

    AXD_F1_CK(cudaStreamSynchronize(compute_stream_));
    return true;
  }

  model::DenseModelSpec spec_;
  plan::SplitPlan plan_;
  EngineConfig cfg_;
  EngineStats stats_{};

  std::shared_ptr<vx::fitq::FitqFile> fitq_file_;
  const vx::fitq::TensorRecord* embed_rec_ = nullptr;

  bool kv_int8_ = true;
  bool any_offload_ = false;
  bool layer0_dma_prefetched_ = false;
  int seq_len_ = 0;
  int max_seq_since_reset_ = 0;
  int max_batch_ = kPrefillChunkSize;
  int max_q_dim_ = 0;
  int max_kv_dim_ = 0;
  int max_n_ff_ = 0;

  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t dma_stream_ = nullptr;
  cudaEvent_t ev_embd_copied_ = nullptr;
  bool embd_pin_pending_ = false;
  cudaEvent_t ev_dma_ready_[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_consumed_[2] = {nullptr, nullptr};
  bool dma_pp_in_use_[2] = {false, false};
  cudaEvent_t ev_pf_cpu_ready_[2] = {nullptr, nullptr};
  cudaEvent_t ev_pf_cpu_consumed_[2] = {nullptr, nullptr};
  bool pf_cpu_pp_in_use_[2] = {false, false};
  std::string dev_pci_bus_id_;

  float* d_output_norm_ = nullptr;
  DevFitq1Mat head_;
  std::vector<Fitq1LayerRuntime> layers_;

  uint8_t* d_dma_pingpong_[2] = {nullptr, nullptr};
  uint8_t* d_pf_cpu_pingpong_[2] = {nullptr, nullptr};
  uint8_t* h_pf_cpu_stage_[2] = {nullptr, nullptr};
  size_t h_pf_stage_alloc_bytes_ = 0;
  bool h_pf_stage_registered_[2] = {false, false};
  bool h_pf_stage_cuda_host_[2] = {false, false};

  // GPU activation scratch
  float* d_x_ = nullptr;
  float* d_x_norm_ = nullptr;
  float* d_q_ = nullptr;
  float* d_attn_out_ = nullptr;
  float* d_k_raw_ = nullptr;
  float* d_v_raw_ = nullptr;
  float* d_attn_gate_ = nullptr;
  float* d_proj_tmp_ = nullptr;
  float* d_gate_buf_ = nullptr;
  float* d_up_buf_ = nullptr;
  float* d_ffn_accum_ = nullptr;

  int8_t* d_act_i8_ = nullptr;
  float* d_act_scale_ = nullptr;
  int32_t* d_act_sum_ = nullptr;
  int8_t* d_ffn_in_i8_ = nullptr;
  float* d_ffn_in_scale_ = nullptr;
  int32_t* d_ffn_in_sum_ = nullptr;
  float* d_rot_f32_tmp_ = nullptr;
  float* d_ffn_in_rot_f32_ = nullptr;

  float* d_logits_ = nullptr;
  int32_t* d_argmax_ = nullptr;
  float* d_lm_max_val_ = nullptr;
  float* d_lm_blk_val_ = nullptr;
  int32_t* d_lm_blk_idx_ = nullptr;
  float* d_argmax_pval_ = nullptr;
  int32_t* d_argmax_pidx_ = nullptr;
  float* d_top20_s1_val_ = nullptr;
  int32_t* d_top20_s1_idx_ = nullptr;
  float* d_top20_val_ = nullptr;
  int32_t* d_top20_idx_ = nullptr;
  float* h_top20_val_pin_ = nullptr;
  int32_t* h_top20_idx_pin_ = nullptr;
  int32_t* h_argmax_pin_ = nullptr;

  Fitq1KvCommitDesc* d_kv_commit_descs_ = nullptr;
  int32_t* d_positions_ = nullptr;
  int32_t* d_slots_swa_ = nullptr;
  int32_t* d_slots_glob_ = nullptr;
  uint32_t* d_tree_mask_ = nullptr;

  float* h_embd_stage_pin_ = nullptr;
  std::vector<float> h_embd_dyn_;

  // Zero-copy mapped host buffers for CPU AVX2 spin-doorbell
  int8_t* h_cpu_i8_pin_ = nullptr;
  int8_t* d_cpu_i8_mapped_ = nullptr;
  float* h_cpu_scale_pin_ = nullptr;
  float* d_cpu_scale_mapped_ = nullptr;
  int32_t* h_cpu_sum_pin_ = nullptr;
  int32_t* d_cpu_sum_mapped_ = nullptr;
  float* h_y_cpu_pin_ = nullptr;
  float* d_y_cpu_mapped_ = nullptr;
  uint32_t* h_x_ready_flag_ = nullptr;
  uint32_t* d_x_ready_flag_ = nullptr;
  uint32_t x_ready_tag_ = 0;

  int last_tree_m_ = 0;
  std::vector<int32_t> last_slots_swa_;
  std::vector<int32_t> last_slots_glob_;

  std::vector<int32_t> tap_layer_ids_;
  uint16_t* d_tap_bf16_ = nullptr;
  size_t d_tap_alloc_bytes_ = 0;
  PrefillTapCallback on_prefill_tap_chunk_;

  std::unique_ptr<vx::mistral5::fitq1_cpu::Fitq1DenseFfnCpuPool> cpu_pool_;

  bool pf_prof_enabled_ = false;
  bool dec_prof_enabled_ = false;
  cudaEvent_t pf_ev0_ = nullptr;
  cudaEvent_t pf_ev1_ = nullptr;
};

}  // namespace

std::unique_ptr<EngineBackend> make_fitq1_engine_backend(const fitq::Fitq1DenseWeights& weights,
                                                         const plan::SplitPlan& split_plan,
                                                         const EngineConfig& cfg) {
  return std::make_unique<Fitq1EngineBackend>(weights, split_plan, cfg);
}

}  // namespace axd::engine
