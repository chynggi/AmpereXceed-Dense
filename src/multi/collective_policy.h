#pragma once
// Variable-Topology Collective Dispatch Policy for AmpereXceed-Dense (`sm_80` / `sm_86`).
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under AXD_CUDA=OFF).
//
// Dispatches multi-GPU decode/verify collectives across:
//   - SingleGpu / UnifiedMemory : local bypass (0 P2P alloc, 0 sync)
//   - PipelineHop               : PP stage handoff
//   - HostMailbox               : Block-Scaled Coalesced 128-bit `LL128-F16` (or exact `LL128-F32`) Host-Ring
//                                 (1 KB coalesced PCIe bursts + 1 cacheline flag/512 elems: 4x less PCIe traffic
//                                 & 64x fewer polling threads than LL8-FP32!)
//   - PcieP2P                   : Block-Scaled Coalesced 128-bit `LL128-F16` Direct-Push to Peer VRAM
//                                 (0 host RAM bounce, local VRAM polling, 0 PCIe read-polling traffic!)
//   - NvLinkMesh                : High-CTA Direct-Push `LL128-F16` / `LL16-F16` NVLink collective
#include <algorithm>
#include <cstdint>

#include "multi/exec_topology.h"

namespace axd::multi {

enum class CollectivePath : uint8_t {
  BypassLocal = 0,
  PipelineLink,
  HostRingLl128,
  PcieP2pLl128,
  NvLinkLl128Push,
  BulkRowScaledF16
};

struct CollectivePlan {
  CollectivePath path = CollectivePath::BypassLocal;
  bool use_low_precision_wire = false;  // block-scaled symmetric F16 wire (2x less bandwidth) vs exact FP32
  bool use_direct_push = false;         // direct peer VRAM push (P2P / NVLink) vs mapped host ring
  int cta_cap = 0;
  int peer_count = 0;
};

inline bool allow_symmetric_wire_f16(bool default_or_lossless,
                                     bool require_batch_invariance,
                                     bool verify,
                                     bool env_f16_on = true) noexcept {
  return env_f16_on && default_or_lossless && !require_batch_invariance && !verify;
}

inline int collective_cta_cap_for_topology(const ExecTopologyDesc& topo,
                                           int total_blks,
                                           int max_nvlink_ctas = 480) noexcept {
  if (topo.world < 2 || total_blks <= 0) return 0;
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    const int cap = std::max(1, std::min(16, topo.recommended_p2p_cta_cap()));
    return std::min(total_blks, cap);
  }
  if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    const int sms = topo.effective_collective_sm_count();
    const int sm_scaled = std::max(sms, std::min(max_nvlink_ctas, sms * 6));
    return std::min(total_blks, sm_scaled);
  }
  if (topo.link_kind == CommLinkKind::HostMailbox) {
    const int sms = topo.effective_collective_sm_count();
    return std::min(total_blks, std::min(sms, 32));
  }
  return 0;
}

inline constexpr int64_t kHostMailboxLl128MaxElems = 28672;  // Tier-1 1-CTA LL128 crossover (M=1..4 @ D=6656); above uses Host-DMA
inline constexpr int64_t kP2pLl128F16MaxElems = 2097152;
inline constexpr int64_t kP2pLl128F32MaxElems = 524288;

inline CollectivePlan plan_dense_collective(const ExecTopologyDesc& topo,
                                            int M,
                                            int D,
                                            bool exact_fp32,
                                            bool require_batch_invariance,
                                            bool verify,
                                            bool env_f16_on = true) noexcept {
  CollectivePlan plan{};
  plan.peer_count = std::max(0, topo.world - 1);

  if (topo.world <= 1 || topo.link_kind == CommLinkKind::SingleGpu ||
      topo.link_kind == CommLinkKind::UnifiedMemory) {
    plan.path = CollectivePath::BypassLocal;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PipelineHop) {
    plan.path = CollectivePath::PipelineLink;
    return plan;
  }

  const bool low_prec_ok = allow_symmetric_wire_f16(!exact_fp32, require_batch_invariance, verify, env_f16_on);
  const int64_t total_elems = static_cast<int64_t>(std::max(0, M)) * static_cast<int64_t>(std::max(0, D));
  const int total_blks = static_cast<int>((total_elems + 511) / 512);
  const int64_t ll128_cap = (topo.link_kind == CommLinkKind::HostMailbox)
                                ? kHostMailboxLl128MaxElems
                                : (low_prec_ok ? kP2pLl128F16MaxElems : kP2pLl128F32MaxElems);

  plan.use_low_precision_wire = low_prec_ok;
  if (total_elems <= 0 || total_elems > ll128_cap) {
    plan.path = CollectivePath::BulkRowScaledF16;
    plan.use_direct_push = (topo.link_kind == CommLinkKind::PcieP2P || topo.link_kind == CommLinkKind::NvLinkMesh);
    plan.cta_cap = std::max(1, M);
    return plan;
  }

  if (topo.link_kind == CommLinkKind::HostMailbox) {
    plan.path = CollectivePath::HostRingLl128;
    plan.use_direct_push = false;
    plan.cta_cap = 1;  // Tier-1 single-CTA single-flag LL128 matching Fitq1Tp2Backend
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PcieP2P) {
    plan.path = CollectivePath::PcieP2pLl128;
    plan.use_direct_push = true;
    plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 16);
    return plan;
  }

  plan.path = CollectivePath::NvLinkLl128Push;
  plan.use_direct_push = true;
  plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 480);
  return plan;
}

}  // namespace axd::multi
