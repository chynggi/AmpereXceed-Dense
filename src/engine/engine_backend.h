#pragma once
// Internal polymorphic backend interface for `HybridDenseEngine` allowing both:
//   1. `GgufEngineBackend` (`src/engine/hybrid_engine.cu`): FITQ-128 / VTQ-128 / GGML GGUF models
//   2. `Fitq1EngineBackend` (`src/engine/fitq1_engine_backend.cu`): Morrowmake FITQ 1.0 (`.fitq`) containers
#include <cstdint>
#include <memory>
#include <span>

#include "engine/hybrid_engine.h"

namespace axd::engine {

class EngineBackend {
 public:
  virtual ~EngineBackend() = default;

  virtual void reset_kv() = 0;
  virtual void truncate_kv(int new_seq_len) = 0;
  virtual bool can_reuse_kv_prefix(int prefix_len) const = 0;
  virtual int seq_len() const = 0;
  virtual int device() const = 0;
  virtual bool uses_int8_kv() const = 0;
  virtual const model::DenseModelSpec& spec() const = 0;
  virtual const plan::SplitPlan& split_plan() const = 0;
  virtual const EngineStats& stats() const = 0;

  virtual int32_t prefill(std::span<const int32_t> prompt_tokens,
                          float* last_logits_out,
                          std::span<const MultimodalEmbedSpan> mm_spans,
                          bool keep_device_logits) = 0;

  virtual int32_t decode_one(int32_t token_id, float* logits_out, bool keep_device_logits) = 0;

  virtual void evaluate_tree(const TreeWindow& tree,
                             int32_t* argmax_per_node,
                             float* logits_out,
                             Top20Row* top20_out,
                             bool keep_device_logits) = 0;

  virtual void copy_logit_row(int row, float* dst_host) = 0;

  virtual void query_gpu_tree_probs(int M, float temperature, float min_p,
                                    const GpuLogitQuery& q, GpuRowProbStats& out,
                                    const uint64_t* const* row_masks, int mask_words) = 0;

  virtual void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                                       float row_max, double row_Z,
                                       const int32_t* tok_ids, int n_toks, float* probs_out,
                                       const uint64_t* row_mask, int mask_words) = 0;

  virtual int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                          float row_max, double row_Z,
                                          const GpuSparseSub& sub, double u_rand,
                                          const uint64_t* row_mask, int mask_words) = 0;

  virtual void commit_tree_path(std::span<const int32_t> accepted_nodes) = 0;

  virtual void prefetch_layer0_dma() = 0;

  virtual void configure_target_taps(std::span<const int32_t> layer_ids,
                                     PrefillTapCallback on_prefill_chunk) = 0;
  virtual const uint16_t* tap_buffer_bf16() const = 0;
  virtual int tap_concat_dim() const = 0;

  virtual SharedHeadView shared_output_head() const = 0;
  virtual void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const = 0;
};

std::unique_ptr<EngineBackend> make_fitq1_engine_backend(const fitq::Fitq1DenseWeights& weights,
                                                         const plan::SplitPlan& split_plan,
                                                         const EngineConfig& cfg);

}  // namespace axd::engine
