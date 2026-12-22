#pragma once
// Variable-Topology Multi-GPU Dispatch Foundation for AmpereXceed-Dense (`sm_80` / `sm_86`).
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under AXD_CUDA=OFF).
//
// Absorbed from the Dense 3-Repo Fleet (`amperexceed-dense-hyper` / `blackwellxceed-dense-hyper` Wave 3B):
// classifies single-GPU, 2x NVLink, 2x PCIe P2P, 2x PCIe Mapped-Host Ring, and pipeline topologies from
// live `vx::probe::PairTopologyInfo` & `GpuInfo` measurements.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "probe/probe.h"

namespace axd::multi {

enum class ParallelMode : uint8_t {
  Single = 0,
  TensorParallel,
  Pipeline,
  Hybrid
};

enum class CommLinkKind : uint8_t {
  SingleGpu = 0,
  NvLinkMesh,
  PcieP2P,
  HostMailbox,
  PipelineHop,
  UnifiedMemory
};

enum class TopologyClass : uint8_t {
  SingleGpuPcie = 0,
  UnifiedMemorySoc,
  DualNvLink,
  DualPcieP2P,
  DualHostMailbox,
  OddMixedMultiGpu,
  QuadNvLinkMesh,
  QuadCrossNumaPcie,
  HybridClique,
  LargeMultiGpuOffload,
  GenericMultiGpu
};

inline constexpr double kNvLinkFastP2pThresholdGbs = 50.0;

inline const char* comm_link_kind_name(CommLinkKind k) noexcept {
  switch (k) {
    case CommLinkKind::SingleGpu: return "single_gpu";
    case CommLinkKind::NvLinkMesh: return "nvlink_mesh";
    case CommLinkKind::PcieP2P: return "pcie_p2p";
    case CommLinkKind::HostMailbox: return "host_mailbox";
    case CommLinkKind::PipelineHop: return "pipeline_hop";
    case CommLinkKind::UnifiedMemory: return "unified_memory";
  }
  return "unknown";
}

inline const char* topology_class_name(TopologyClass c) noexcept {
  switch (c) {
    case TopologyClass::SingleGpuPcie: return "1x_pcie";
    case TopologyClass::UnifiedMemorySoc: return "1x_unified_memory";
    case TopologyClass::DualNvLink: return "2x_nvlink";
    case TopologyClass::DualPcieP2P: return "2x_pcie_p2p";
    case TopologyClass::DualHostMailbox: return "2x_host_mailbox";
    case TopologyClass::OddMixedMultiGpu: return "odd_mixed_multi_gpu";
    case TopologyClass::QuadNvLinkMesh: return "4x_nvlink_mesh";
    case TopologyClass::QuadCrossNumaPcie: return "4x_cross_numa_pcie";
    case TopologyClass::HybridClique: return "hybrid_clique";
    case TopologyClass::LargeMultiGpuOffload: return "large_multi_gpu_offload";
    case TopologyClass::GenericMultiGpu: return "generic_multi_gpu";
  }
  return "unknown";
}

struct ExecTopologyDesc {
  int rank = 0;
  int world = 1;
  int sm_count = 0;
  int min_clique_sm_count = 0;
  int arch_cc = 86;
  int numa_node = -1;
  CommLinkKind link_kind = CommLinkKind::SingleGpu;
  bool is_hybrid_clique = false;
  bool unified_memory = false;
  double min_p2p_gbs = 0.0;
  double h2d_gbs = 0.0;
  double weight_vram_residency = 1.0;

  int effective_collective_sm_count() const noexcept {
    if (min_clique_sm_count > 0) return min_clique_sm_count;
    return (sm_count > 0) ? sm_count : 82;
  }

  bool is_offload() const noexcept {
    if (unified_memory || link_kind == CommLinkKind::UnifiedMemory) return false;
    return std::isfinite(weight_vram_residency) && weight_vram_residency < 0.99;
  }

  bool is_fast_p2p() const noexcept {
    if (world < 2) return false;
    if (link_kind == CommLinkKind::NvLinkMesh) return true;
    return link_kind == CommLinkKind::PcieP2P && min_p2p_gbs >= kNvLinkFastP2pThresholdGbs;
  }

  bool supports_direct_push_ll16() const noexcept {
    return world >= 2 && link_kind == CommLinkKind::NvLinkMesh;
  }

  bool supports_p2p_ll128() const noexcept {
    return world >= 2 &&
           (link_kind == CommLinkKind::PcieP2P || link_kind == CommLinkKind::NvLinkMesh);
  }

  bool supports_dcp(int ctx_len, int kv_heads) const noexcept {
    if (world < 2 || !is_fast_p2p()) return false;
    if (ctx_len >= 8192) return true;
    return kv_heads > 0 && (kv_heads % world) != 0;
  }

  int recommended_p2p_cta_cap() const noexcept {
    if (world < 2) return 0;
    if (link_kind == CommLinkKind::PcieP2P) return 16;
    if (link_kind == CommLinkKind::NvLinkMesh) return (sm_count > 0) ? sm_count : 82;
    return 0;
  }

  int recommended_splitk_partitions(int rows, int kv_heads, int n_tok) const noexcept {
    if (n_tok < 128) return 1;
    const int sms = (sm_count > 0) ? sm_count : 82;
    const int denom = std::max(1, std::max(1, rows) * std::max(1, kv_heads));
    const int max_by_tok = std::max(2, std::min(64, (n_tok + 63) / 64));
    const int target = (sms * 2) / denom;
    return std::clamp(target, 2, max_by_tok);
  }

  double offload_reject_penalty(double miss_cost_ms = 8.0) const noexcept {
    if (unified_memory || link_kind == CommLinkKind::UnifiedMemory) return 0.0;
    const double res = std::isfinite(weight_vram_residency)
                           ? std::clamp(weight_vram_residency, 0.0, 1.0)
                           : 1.0;
    if (res >= 0.99) return 0.0;
    const double bw = (std::isfinite(h2d_gbs) && h2d_gbs > 1.0) ? h2d_gbs : 1.0;
    const double cost = (std::isfinite(miss_cost_ms) && miss_cost_ms > 0.0) ? miss_cost_ms : 8.0;
    return (1.0 - res) * cost / bw;
  }
};

struct TopologyCardSpec {
  int device = 0;
  int sm_count = 0;
  int arch_cc = 86;
  int numa_node = -1;
  bool nvlink = false;
  bool integrated = false;
  double p2p_bw_gbs = 0.0;
  double h2d_gbs = 12.0;
  double weight_vram_residency = 1.0;
};

inline CommLinkKind classify_comm_link(int world,
                                       ParallelMode mode,
                                       double min_p2p_gbs,
                                       bool all_nvlink,
                                       bool p2p_supported,
                                       bool cross_numa = false,
                                       bool acs_or_iommu_blocked = false,
                                       bool unified_memory = false) noexcept {
  if (world <= 1) {
    return unified_memory ? CommLinkKind::UnifiedMemory : CommLinkKind::SingleGpu;
  }
  if (mode == ParallelMode::Pipeline) return CommLinkKind::PipelineHop;
  if (!p2p_supported || acs_or_iommu_blocked) return CommLinkKind::HostMailbox;
  const bool fast_nvlink = (all_nvlink && (min_p2p_gbs <= 0.0 || min_p2p_gbs >= kNvLinkFastP2pThresholdGbs)) ||
                           (min_p2p_gbs >= kNvLinkFastP2pThresholdGbs);
  if (fast_nvlink) return CommLinkKind::NvLinkMesh;
  if (cross_numa && world >= 4 && min_p2p_gbs < 10.0) return CommLinkKind::HostMailbox;
  return CommLinkKind::PcieP2P;
}

inline TopologyClass classify_topology(const ExecTopologyDesc& d, bool cross_numa = false) noexcept {
  if (d.world <= 1 && !d.is_hybrid_clique) {
    return (d.unified_memory || d.link_kind == CommLinkKind::UnifiedMemory)
               ? TopologyClass::UnifiedMemorySoc
               : TopologyClass::SingleGpuPcie;
  }
  if (d.is_hybrid_clique) return TopologyClass::HybridClique;
  if (d.world >= 6) {
    return (d.is_offload() || d.link_kind == CommLinkKind::PipelineHop || d.link_kind == CommLinkKind::HostMailbox)
               ? TopologyClass::LargeMultiGpuOffload
               : TopologyClass::GenericMultiGpu;
  }
  if (d.world == 2) {
    if (d.link_kind == CommLinkKind::NvLinkMesh) return TopologyClass::DualNvLink;
    if (d.link_kind == CommLinkKind::PcieP2P) return TopologyClass::DualPcieP2P;
    if (d.link_kind == CommLinkKind::HostMailbox) return TopologyClass::DualHostMailbox;
    return TopologyClass::GenericMultiGpu;
  }
  if (d.world == 3 || (d.world > 2 && (d.world % 2) == 1)) {
    return TopologyClass::OddMixedMultiGpu;
  }
  if (d.world == 4) {
    if (d.link_kind == CommLinkKind::NvLinkMesh) return TopologyClass::QuadNvLinkMesh;
    if (cross_numa && (d.link_kind == CommLinkKind::PcieP2P || d.link_kind == CommLinkKind::HostMailbox)) {
      return TopologyClass::QuadCrossNumaPcie;
    }
    return TopologyClass::GenericMultiGpu;
  }
  return TopologyClass::GenericMultiGpu;
}

namespace detail {
inline const vx::probe::PairTopologyInfo* find_pair_info(
    const std::vector<vx::probe::PairTopologyInfo>& pairs,
    int dev_a,
    int dev_b) noexcept {
  for (const auto& p : pairs) {
    if ((p.dev_a == dev_a && p.dev_b == dev_b) || (p.dev_a == dev_b && p.dev_b == dev_a)) {
      return &p;
    }
  }
  return nullptr;
}
}  // namespace detail

inline ExecTopologyDesc build_exec_topology_desc(
    const std::vector<TopologyCardSpec>& group_cards,
    const std::vector<vx::probe::PairTopologyInfo>& pairs,
    int rank,
    ParallelMode mode,
    double group_weight_residency = -1.0,
    int aux_pcie_cards = 0,
    bool* out_cross_numa = nullptr) {
  ExecTopologyDesc out{};
  const int world = static_cast<int>(group_cards.size());
  out.world = std::max(1, world);
  out.rank = (world > 0) ? std::clamp(rank, 0, world - 1) : 0;
  if (world <= 0) {
    if (out_cross_numa) *out_cross_numa = false;
    return out;
  }

  const auto& me = group_cards[static_cast<size_t>(out.rank)];
  out.sm_count = me.sm_count;
  int min_sm = 0;
  for (const auto& c : group_cards) {
    if (c.sm_count > 0) {
      min_sm = (min_sm == 0) ? c.sm_count : std::min(min_sm, c.sm_count);
    }
  }
  out.min_clique_sm_count = min_sm > 0 ? min_sm : me.sm_count;
  out.arch_cc = me.arch_cc > 0 ? me.arch_cc : 86;
  out.numa_node = me.numa_node;
  out.unified_memory = me.integrated || (out.arch_cc == 121);
  out.h2d_gbs = std::max(0.0, me.h2d_gbs);
  out.weight_vram_residency = (group_weight_residency >= 0.0 && std::isfinite(group_weight_residency))
                                  ? std::clamp(group_weight_residency, 0.0, 1.0)
                                  : std::clamp(me.weight_vram_residency, 0.0, 1.0);

  std::set<int> numa_nodes;
  for (const auto& c : group_cards) {
    if (c.numa_node >= 0) numa_nodes.insert(c.numa_node);
  }
  bool cross_numa = (numa_nodes.size() >= 2);

  if (world == 1) {
    out.link_kind = out.unified_memory ? CommLinkKind::UnifiedMemory : CommLinkKind::SingleGpu;
    out.is_hybrid_clique = (aux_pcie_cards > 0 && me.nvlink);
    out.min_p2p_gbs = 0.0;
    if (out_cross_numa) *out_cross_numa = false;
    return out;
  }

  bool all_nvlink = true;
  bool any_nvlink = false;
  bool all_p2p_ok = true;
  bool any_acs_blocked = false;
  bool saw_bw = false;
  double min_p2p = 0.0;

  for (int i = 0; i < world; ++i) {
    for (int j = i + 1; j < world; ++j) {
      const auto& ca = group_cards[static_cast<size_t>(i)];
      const auto& cb = group_cards[static_cast<size_t>(j)];
      if (ca.numa_node >= 0 && cb.numa_node >= 0 && ca.numa_node != cb.numa_node) {
        cross_numa = true;
      }
      const auto* pi = detail::find_pair_info(pairs, ca.device, cb.device);
      if (pi) {
        if (pi->topo == vx::probe::PairTopo::Sys) cross_numa = true;
        const bool pair_nv = pi->nvlink_active || (pi->topo == vx::probe::PairTopo::NvLink) ||
                             (pi->p2p_bi_gbs >= kNvLinkFastP2pThresholdGbs);
        if (pair_nv) any_nvlink = true;
        else all_nvlink = false;
        if (!pi->p2p_supported) all_p2p_ok = false;
        if (pi->acs_warning && !pi->p2p_supported) any_acs_blocked = true;
        const double bw = (pi->p2p_bi_gbs > 0.0) ? pi->p2p_bi_gbs : pi->p2p_uni_gbs;
        if (bw > 0.0) {
          min_p2p = saw_bw ? std::min(min_p2p, bw) : bw;
          saw_bw = true;
        }
      } else {
        const bool pair_nv = ca.nvlink && cb.nvlink;
        if (pair_nv) any_nvlink = true;
        else all_nvlink = false;
        const double bw = std::min(ca.p2p_bw_gbs, cb.p2p_bw_gbs);
        if (bw > 0.0) {
          min_p2p = saw_bw ? std::min(min_p2p, bw) : bw;
          saw_bw = true;
        } else if (!pair_nv) {
          all_p2p_ok = false;
        }
      }
    }
  }

  out.min_p2p_gbs = saw_bw ? min_p2p : 0.0;
  out.link_kind = classify_comm_link(world, mode, out.min_p2p_gbs, all_nvlink, all_p2p_ok,
                                     cross_numa, any_acs_blocked, out.unified_memory);
  out.is_hybrid_clique = (aux_pcie_cards > 0 && (all_nvlink || any_nvlink)) ||
                         (any_nvlink && !all_nvlink) ||
                         (mode == ParallelMode::Hybrid && any_nvlink);
  if (out_cross_numa) *out_cross_numa = cross_numa;
  return out;
}

inline TopologyCardSpec make_topology_card_from_gpu_info(const vx::probe::GpuInfo& g,
                                                         bool nvlink = false,
                                                         double p2p_bw_gbs = 0.0,
                                                         double h2d_gbs = 12.0,
                                                         double weight_residency = 1.0) noexcept {
  TopologyCardSpec s{};
  s.device = g.index >= 0 ? g.index : 0;
  s.sm_count = g.sm_count;
  s.arch_cc = g.cc_major * 10 + g.cc_minor;
  s.numa_node = g.numa_node;
  s.nvlink = nvlink;
  s.integrated = g.integrated;
  s.p2p_bw_gbs = p2p_bw_gbs;
  s.h2d_gbs = h2d_gbs;
  s.weight_vram_residency = weight_residency;
  return s;
}

}  // namespace axd::multi
