#pragma once
// Native Morrowmake FITQ 1.0 (`.fitq`) Dense Model Binder & Bit-Exact Horizontal FFN Slicer.
// Supports Muse-Glimmer-1.5-30B (`MuseGlimmerForConditionalGeneration`), Llama, Qwen, Mistral, and Gemma 4 `.fitq` files.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "fitq/fitq_file.h"
#include "model/dense_model.h"

namespace axd::fitq {

struct Fitq1MatrixView {
  vx::fitq::StorageKind kind = vx::fitq::StorageKind::Unknown;
  uint8_t code = 0;       // 1..7 matching vx::fitq::CodeType & vx::mistral5::fitq1::CodeId
  int nrows = 0;          // M (output features)
  int ncols = 0;          // K (input features)
  int rot_in = 1;
  int rot_out = 1;
  float unit = 0.0f;
  int32_t c256 = 0;
  int tile_words = 0;     // u32 words per 16x16 tile (for Packed)

  const uint32_t* streams = nullptr;    // [(M/16)*(K/16)*W] (Packed)
  const uint8_t* u8 = nullptr;          // [M*K] (Plain8)
  const uint16_t* s_row = nullptr;      // [M] fp16
  const uint32_t* out_signs = nullptr;  // [ceil(M/32)] u32 (nullptr if rot_out <= 1)
  const uint32_t* sign_in = nullptr;    // [ceil(K/32)] u32 (nullptr if rot_in <= 1)
  std::string sign_in_name;

  uint64_t streams_bytes = 0;
  uint64_t s_row_bytes = 0;
  uint64_t out_signs_bytes = 0;
  uint64_t sign_in_bytes = 0;
  uint64_t total_bytes = 0;

  bool valid() const { return nrows > 0 && ncols > 0 && (streams != nullptr || u8 != nullptr); }
  bool is_packed() const { return kind == vx::fitq::StorageKind::Packed && streams != nullptr; }
  bool is_plain8() const { return kind == vx::fitq::StorageKind::Plain8 && u8 != nullptr; }
};

struct Fitq1LayerWeights {
  std::vector<float> attn_norm;
  std::vector<float> post_attn_norm;
  std::vector<float> ffn_norm;
  std::vector<float> post_ffn_norm;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  std::vector<float> bq;
  std::vector<float> bk;
  std::vector<float> bv;
  float layer_scalar = 1.0f;
  bool has_layer_scalar = false;

  Fitq1MatrixView wq;
  Fitq1MatrixView wk;
  Fitq1MatrixView wv;
  Fitq1MatrixView wgate;
  Fitq1MatrixView wo;

  Fitq1MatrixView ffn_gate;
  Fitq1MatrixView ffn_up;
  Fitq1MatrixView ffn_down;

  int ffn_rot_align = 128;  // lcm(128, gate.rot_out, up.rot_out, down.rot_in)
};

struct Fitq1DenseWeights {
  std::shared_ptr<vx::fitq::FitqFile> file;
  axd::model::DenseModelSpec spec;

  const vx::fitq::TensorRecord* embed_rec = nullptr;
  Fitq1MatrixView head;
  std::vector<float> output_norm;
  std::vector<Fitq1LayerWeights> layers;

  int32_t bos_id = -1;
  int32_t eos_id = -1;
  int32_t pad_id = -1;
  std::filesystem::path tokenizer_json_path;

  // Decodes token embedding row `token_id` into `out_f32[0..n_embd-1]` multiplied by `scale`.
  void decode_embedding_row(int32_t token_id, float* out_f32, float scale = 1.0f) const;
};

// Opens a `.fitq` file (or model folder containing one `.fitq` file + `config.json`) and binds all dense weights.
Fitq1DenseWeights bind_dense_fitq(const std::filesystem::path& path,
                                  const vx::fitq::OpenOptions& open_opts = {});

// Bit-exact horizontal row slice [r0 .. r0 + nrows_slice) of a Packed matrix [M, K] (for ffn_gate / ffn_up).
// Requires r0 % 128 == 0, nrows_slice % 128 == 0, and divisibility by rot_out.
size_t packed_row_slice_streams_bytes(const Fitq1MatrixView& m, int nrows_slice);
void copy_packed_row_slice(const Fitq1MatrixView& m, int r0, int nrows_slice,
                           uint32_t* streams_dst, uint16_t* s_row_dst, uint32_t* out_signs_dst);

// Bit-exact horizontal column slice [c0 .. c0 + ncols_slice) of a Packed matrix [M, K] (for ffn_down).
// Requires c0 % 128 == 0, ncols_slice % 128 == 0, and divisibility by rot_in.
size_t packed_col_slice_streams_bytes(const Fitq1MatrixView& m, int ncols_slice);
void copy_packed_col_slice(const Fitq1MatrixView& m, int c0, int ncols_slice,
                           uint32_t* streams_dst, uint32_t* sign_in_dst);

}  // namespace axd::fitq
