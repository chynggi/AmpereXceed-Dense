#include "fitq/fitq_dense_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <numeric>
#include <set>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "platform/platform.h"

namespace axd::fitq {

namespace {

int lcm_int(int a, int b) {
  a = std::max(1, a);
  b = std::max(1, b);
  return std::lcm(a, b);
}

axd::model::Family detect_family_str(std::string_view s) {
  if (s.find("muse_glimmer") != std::string_view::npos || s.find("MuseGlimmer") != std::string_view::npos ||
      s.find("muse-glimmer") != std::string_view::npos) {
    return axd::model::Family::MuseGlimmer;
  }
  if (s.find("gemma4") != std::string_view::npos || s.find("Gemma4") != std::string_view::npos) {
    return axd::model::Family::Gemma4;
  }
  if (s.find("gemma3") != std::string_view::npos || s.find("Gemma3") != std::string_view::npos) {
    return axd::model::Family::Gemma3;
  }
  if (s.find("gemma2") != std::string_view::npos || s.find("Gemma2") != std::string_view::npos) {
    return axd::model::Family::Gemma2;
  }
  if (s.find("qwen") != std::string_view::npos || s.find("Qwen") != std::string_view::npos) {
    return axd::model::Family::Qwen;
  }
  if (s.find("mistral") != std::string_view::npos || s.find("Mistral") != std::string_view::npos ||
      s.find("ministral") != std::string_view::npos) {
    return axd::model::Family::Mistral;
  }
  if (s.find("llama") != std::string_view::npos || s.find("Llama") != std::string_view::npos) {
    return axd::model::Family::Llama;
  }
  return axd::model::Family::GenericDense;
}

uint32_t code_to_approx_ggml(vx::fitq::CodeType ct) {
  switch (ct) {
    case vx::fitq::CodeType::T2:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
    case vx::fitq::CodeType::T2P5: return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
    case vx::fitq::CodeType::T3:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
    case vx::fitq::CodeType::T3P5: return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
    case vx::fitq::CodeType::T4:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
    case vx::fitq::CodeType::T5:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
    case vx::fitq::CodeType::T6:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
    default:                       return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  }
}

Fitq1MatrixView bind_matrix(const vx::fitq::FitqFile& ff, const vx::fitq::TensorRecord& rec) {
  if (rec.shape.size() != 2) {
    vx::fail("bind_dense_fitq: matrix '{}' must be 2D, got {}D", rec.name, rec.shape.size());
  }
  Fitq1MatrixView v;
  v.kind = rec.kind;
  v.nrows = static_cast<int>(rec.shape[0]);
  v.ncols = static_cast<int>(rec.shape[1]);
  v.rot_in = std::max(1, rec.rot_in);
  v.rot_out = std::max(1, rec.rot_out);
  v.sign_in_name = rec.sign_in;

  if (rec.kind == vx::fitq::StorageKind::Packed) {
    const auto* cs = vx::fitq::code_spec(rec.code);
    if (!cs) vx::fail("bind_dense_fitq: unsupported code on packed matrix '{}'", rec.name);
    if (!rec.has_streams || !rec.has_s_row) {
      vx::fail("bind_dense_fitq: packed matrix '{}' missing streams or s_row", rec.name);
    }
    v.code = static_cast<uint8_t>(rec.code);
    v.unit = rec.unit;
    v.c256 = cs->c256;
    v.tile_words = cs->W;
    v.streams = reinterpret_cast<const uint32_t*>(ff.part_data(rec.streams));
    v.s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.s_row));
    v.streams_bytes = rec.streams.nbytes;
    v.s_row_bytes = rec.s_row.nbytes;
    if (rec.has_out_signs && v.rot_out > 1) {
      v.out_signs = reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs));
      v.out_signs_bytes = rec.out_signs.nbytes;
    }
  } else if (rec.kind == vx::fitq::StorageKind::Plain8) {
    if (!rec.has_u8 || !rec.has_s_row) {
      vx::fail("bind_dense_fitq: plain8 matrix '{}' missing u8 or s_row", rec.name);
    }
    v.u8 = ff.part_data(rec.u8);
    v.s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.s_row));
    v.streams_bytes = rec.u8.nbytes;
    v.s_row_bytes = rec.s_row.nbytes;
    if (rec.has_out_signs && v.rot_out > 1) {
      v.out_signs = reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs));
      v.out_signs_bytes = rec.out_signs.nbytes;
    }
  } else {
    vx::fail("bind_dense_fitq: unsupported matrix storage kind '{}' on '{}'",
             vx::fitq::storage_kind_name(rec.kind), rec.name);
  }

  if (!rec.sign_in.empty() && v.rot_in > 1) {
    const auto& srec = ff.require(rec.sign_in);
    if (srec.kind != vx::fitq::StorageKind::Signs || !srec.has_bits) {
      vx::fail("bind_dense_fitq: sign_in '{}' for '{}' is not a valid signs tensor", rec.sign_in, rec.name);
    }
    v.sign_in = reinterpret_cast<const uint32_t*>(ff.part_data(srec.bits));
    v.sign_in_bytes = srec.bits.nbytes;
  }

  v.total_bytes = v.streams_bytes + v.s_row_bytes + v.out_signs_bytes;
  return v;
}

const vx::fitq::TensorRecord* find_first(const vx::fitq::FitqFile& ff,
                                         const std::string& prefix,
                                         std::initializer_list<std::string_view> names) {
  for (std::string_view n : names) {
    const std::string full = prefix + std::string(n);
    if (const auto* r = ff.find(full)) return r;
  }
  return nullptr;
}

std::vector<float> decode_norm_vec(const vx::fitq::FitqFile& ff, const vx::fitq::TensorRecord* rec, bool add_one) {
  if (!rec) return {};
  std::vector<float> v;
  vx::fitq::decode_exact_f32(ff, *rec, v);
  if (add_one) {
    for (float& x : v) x += 1.0f;
  }
  return v;
}

std::string format_code_hist(const std::map<std::string, int>& hist) {
  std::string s;
  for (const auto& [k, cnt] : hist) {
    if (!s.empty()) s += "/";
    s += k;
  }
  return s.empty() ? "none" : s;
}

}  // namespace

void Fitq1DenseWeights::decode_embedding_row(int32_t token_id, float* out_f32, float scale) const {
  if (!file || !embed_rec) {
    vx::fail("Fitq1DenseWeights::decode_embedding_row: embedding record not bound");
  }
  if (token_id < 0 || token_id >= spec.n_vocab) {
    vx::fail("Fitq1DenseWeights::decode_embedding_row: token_id {} out of [0, {})", token_id, spec.n_vocab);
  }
  if (embed_rec->kind == vx::fitq::StorageKind::Int8Row) {
    vx::fitq::decode_int8row_row_f32(*file, *embed_rec, token_id, out_f32);
  } else if (embed_rec->kind == vx::fitq::StorageKind::PackedRow) {
    vx::fitq::decode_packedrow_row_f32(*file, *embed_rec, token_id, out_f32);
  } else if (embed_rec->kind == vx::fitq::StorageKind::Exact) {
    const int d = spec.n_embd;
    const size_t elem_b = vx::fitq::exact_dtype_bytes(embed_rec->dtype);
    const uint8_t* row = file->part_data(embed_rec->data) + static_cast<size_t>(token_id) * static_cast<size_t>(d) * elem_b;
    if (embed_rec->dtype == vx::fitq::ExactDtype::BF16) {
      const auto* p = reinterpret_cast<const uint16_t*>(row);
      for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::bf16_bits_to_f32(p[i]);
    } else if (embed_rec->dtype == vx::fitq::ExactDtype::F16) {
      const auto* p = reinterpret_cast<const uint16_t*>(row);
      for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::f16_bits_to_f32(p[i]);
    } else if (embed_rec->dtype == vx::fitq::ExactDtype::F32) {
      std::memcpy(out_f32, row, static_cast<size_t>(d) * sizeof(float));
    } else {
      vx::fail("Fitq1DenseWeights::decode_embedding_row: unsupported exact embedding dtype");
    }
  } else {
    vx::fail("Fitq1DenseWeights::decode_embedding_row: unsupported embedding storage kind '{}'",
             vx::fitq::storage_kind_name(embed_rec->kind));
  }
  if (scale != 1.0f) {
    for (int i = 0; i < spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

Fitq1DenseWeights bind_dense_fitq(const std::filesystem::path& path,
                                  const vx::fitq::OpenOptions& open_opts) {
  Fitq1DenseWeights out;
  out.file = std::make_shared<vx::fitq::FitqFile>(vx::fitq::FitqFile::open(path, open_opts));
  const auto& ff = *out.file;

  if (ff.activation_route() != "a8" && !ff.activation_route().empty()) {
    vx::fail("bind_dense_fitq: unsupported activation_route '{}' (expected 'a8')", ff.activation_route());
  }

  // Load companion config.json (preferred) or fall back to meta.model JSON inside container header.
  nlohmann::json root_cfg;
  const std::filesystem::path cfg_path = ff.folder() / "config.json";
  std::set<std::string> verified_srcs;
  if (std::filesystem::exists(cfg_path)) {
    (void)ff.verify_used_source_path(cfg_path, &verified_srcs);
    std::ifstream in(cfg_path, std::ios::binary);
    if (!in) vx::fail("bind_dense_fitq: failed to open '{}'", vx::platform::path_to_utf8(cfg_path));
    in >> root_cfg;
  } else if (!ff.meta_model_json().empty()) {
    root_cfg = nlohmann::json::parse(ff.meta_model_json());
    if (root_cfg.contains("config") && root_cfg["config"].is_object()) {
      root_cfg = root_cfg["config"];
    }
  } else {
    vx::fail("bind_dense_fitq: missing companion config.json and meta.model config for '{}'",
             vx::platform::path_to_utf8(path));
  }

  const nlohmann::json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                                 ? root_cfg["text_config"]
                                 : root_cfg;

  const std::filesystem::path tok_path = ff.folder() / "tokenizer.json";
  if (std::filesystem::exists(tok_path)) {
    (void)ff.verify_used_source_path(tok_path, &verified_srcs);
    out.tokenizer_json_path = tok_path;
  }

  auto& s = out.spec;
  s.is_fitq1_container = true;
  s.name = vx::platform::path_to_utf8(ff.folder().filename());
  if (s.name.empty()) s.name = vx::platform::path_to_utf8(ff.path().stem());
  s.arch_str = tc.value("model_type", root_cfg.value("model_type", ff.model_type()));
  s.family = detect_family_str(s.arch_str);
  if (s.family == axd::model::Family::GenericDense && root_cfg.contains("architectures") &&
      root_cfg["architectures"].is_array() && !root_cfg["architectures"].empty()) {
    s.family = detect_family_str(root_cfg["architectures"][0].get<std::string>());
  }

  const bool is_muse = (s.family == axd::model::Family::MuseGlimmer);
  const bool is_gemma = (s.family == axd::model::Family::Gemma4 || s.family == axd::model::Family::Gemma3 ||
                         s.family == axd::model::Family::Gemma2);

  const std::string act_str = tc.value("hidden_activation", tc.value("hidden_act", is_gemma ? "gelu_pytorch_tanh" : "silu"));
  s.act = (act_str.find("gelu") != std::string::npos) ? axd::model::ActKind::GeGLU : axd::model::ActKind::SwiGLU;

  s.n_layer = tc.value("num_hidden_layers", 0);
  s.n_embd = tc.value("hidden_size", 0);
  s.n_vocab = static_cast<int>(ff.effective_vocab());
  if (s.n_vocab <= 0) s.n_vocab = tc.value("vocab_size", 0);
  s.ctx_train = tc.value("max_position_embeddings", 32768);
  s.rms_eps = tc.value("rms_norm_eps", is_muse ? 1e-5f : 1e-6f);
  s.post_rms_eps = tc.value("post_norm_eps", is_muse ? 1e-8f : 0.0f);
  s.has_embed_norm = is_muse;
  s.norm_add_unit_offset = false;  // Zero-centered norms are pre-baked (+1.0f) directly on load!
  s.rope_neox = (s.family != axd::model::Family::Llama && s.family != axd::model::Family::Mistral);
  s.embd_scale = is_gemma ? std::sqrt(static_cast<float>(s.n_embd)) : 1.0f;
  s.output_multiplier = tc.value("output_multiplier", is_muse ? 0.19611613513818404f : 1.0f);
  s.final_logit_softcap = tc.value("final_logit_softcapping", 0.0f);
  s.tied_lm_head = tc.value("tie_word_embeddings", false);

  auto parse_tok_id = [&](const char* key) -> int32_t {
    if (tc.contains(key)) {
      if (tc[key].is_number_integer()) return tc[key].get<int32_t>();
      if (tc[key].is_array() && !tc[key].empty() && tc[key][0].is_number_integer()) return tc[key][0].get<int32_t>();
    }
    if (root_cfg.contains(key)) {
      if (root_cfg[key].is_number_integer()) return root_cfg[key].get<int32_t>();
      if (root_cfg[key].is_array() && !root_cfg[key].empty() && root_cfg[key][0].is_number_integer()) {
        return root_cfg[key][0].get<int32_t>();
      }
    }
    return -1;
  };
  out.bos_id = parse_tok_id("bos_token_id");
  out.eos_id = parse_tok_id("eos_token_id");
  out.pad_id = parse_tok_id("pad_token_id");

  // Bind embedding, lm_head, and final output_norm.
  const std::string emb_name = !ff.names().embedding.empty() ? ff.names().embedding : "model.embed_tokens.weight";
  out.embed_rec = ff.find(emb_name);
  if (!out.embed_rec) out.embed_rec = ff.find("model.language_model.embed_tokens.weight");
  if (!out.embed_rec) out.embed_rec = ff.find("model.embed_tokens.weight");
  if (!out.embed_rec) vx::fail("bind_dense_fitq: cannot locate embedding tensor '{}'", emb_name);

  const std::string head_name = !ff.names().head.empty() ? ff.names().head : "lm_head.weight";
  const auto* head_rec = ff.find(head_name);
  if (!head_rec) head_rec = ff.find("lm_head.weight");
  if (!head_rec) vx::fail("bind_dense_fitq: cannot locate lm_head tensor '{}'", head_name);
  out.head = bind_matrix(ff, *head_rec);
  s.tied_lm_head = false;  // Separate head tensor materialized in .fitq (e.g. plain8 lm_head.weight + int8row embed_tokens)

  if (s.n_vocab <= 0) s.n_vocab = out.head.nrows;
  if (s.n_embd <= 0) s.n_embd = out.head.ncols;

  std::string layer_prefix = ff.names().layers;
  if (layer_prefix.empty()) {
    layer_prefix = ff.find("model.language_model.layers.0.input_layernorm.weight")
                       ? "model.language_model.layers."
                       : "model.layers.";
  }

  // Final output norm: uncentered on Muse-Glimmer / Llama / Qwen / Mistral; centered (+1) on Gemma2/3/4.
  const std::string norm_prefix = (layer_prefix.find("language_model") != std::string::npos)
                                      ? "model.language_model."
                                      : "model.";
  const auto* out_norm_rec = ff.find(norm_prefix + "norm.weight");
  if (!out_norm_rec) out_norm_rec = ff.find("model.norm.weight");
  if (!out_norm_rec) vx::fail("bind_dense_fitq: missing final norm tensor '{}norm.weight'", norm_prefix);
  out.output_norm = decode_norm_vec(ff, out_norm_rec, /*add_one=*/is_gemma);

  if (s.n_layer <= 0) vx::fail("bind_dense_fitq: invalid num_hidden_layers={}", s.n_layer);
  s.layers.resize(static_cast<size_t>(s.n_layer));
  out.layers.resize(static_cast<size_t>(s.n_layer));
  s.layer_attn_bytes.assign(static_cast<size_t>(s.n_layer), 0);
  s.layer_ffn_bytes.assign(static_cast<size_t>(s.n_layer), 0);

  s.bytes_embd = out.embed_rec->total_part_bytes;
  s.bytes_head = out.head.total_bytes + out.head.sign_in_bytes;
  s.bytes_norms = static_cast<uint64_t>(out.output_norm.size()) * sizeof(float);
  s.embd_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  s.head_type = out.head.is_plain8() ? static_cast<uint32_t>(vx::GgmlType::Q8_0)
                                     : code_to_approx_ggml(static_cast<vx::fitq::CodeType>(out.head.code));

  const int default_n_head = tc.value("num_attention_heads", 32);
  const int default_n_kv = tc.value("num_key_value_heads", 2);
  const int default_head_dim = tc.value("head_dim", s.n_embd / std::max(1, default_n_head));
  const int default_n_ff = tc.value("intermediate_size", 0);
  const int default_swa = tc.value("sliding_window", is_muse ? 2048 : 0);
  const float default_qk_scale = tc.value("qk_scale_factor", is_muse ? 3.87f : 1.0f);
  const float default_attn_softcap = tc.value("attn_logit_softcapping", 0.0f);
  double default_rope_theta = tc.value("rope_theta", is_muse ? 500000.0 : 10000.0);
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    default_rope_theta = tc["rope_parameters"].value("rope_theta", default_rope_theta);
  }

  // Muse-Glimmer & Gemma 2/3/4 use zero-centered (`1 + w`) per-layer RMSNorms in HF checkpoints!
  const bool centered_layer_norms = is_muse || is_gemma;

  std::map<std::string, int> attn_code_hist;
  std::map<std::string, int> ffn_code_hist;

  for (int l = 0; l < s.n_layer; ++l) {
    const std::string lpfx = layer_prefix + std::to_string(l) + ".";
    auto& ls = s.layers[static_cast<size_t>(l)];
    auto& lw = out.layers[static_cast<size_t>(l)];
    ls.layer_idx = l;

    const auto* r_in_norm = find_first(ff, lpfx, {"input_layernorm.weight"});
    const auto* r_pa_norm = find_first(ff, lpfx, {"post_attention_layernorm.weight"});
    const auto* r_ff_norm = find_first(ff, lpfx, {"pre_feedforward_layernorm.weight", "post_attention_layernorm.weight"});
    const auto* r_pf_norm = find_first(ff, lpfx, {"post_feedforward_layernorm.weight"});
    const bool has_explicit_pre_ff = (find_first(ff, lpfx, {"pre_feedforward_layernorm.weight"}) != nullptr);

    if (!r_in_norm || !r_ff_norm) {
      vx::fail("bind_dense_fitq: layer {} missing input_layernorm or ffn norm", l);
    }
    lw.attn_norm = decode_norm_vec(ff, r_in_norm, centered_layer_norms);
    lw.ffn_norm = decode_norm_vec(ff, r_ff_norm, centered_layer_norms);
    if (has_explicit_pre_ff && r_pa_norm) {
      lw.post_attn_norm = decode_norm_vec(ff, r_pa_norm, centered_layer_norms);
      ls.has_post_attn_norm = true;
    }
    if (r_pf_norm) {
      lw.post_ffn_norm = decode_norm_vec(ff, r_pf_norm, centered_layer_norms);
      ls.has_post_ffn_norm = true;
    }

    const auto* r_wq = find_first(ff, lpfx, {"self_attn.q_proj.weight"});
    const auto* r_wk = find_first(ff, lpfx, {"self_attn.k_proj.weight"});
    const auto* r_wv = find_first(ff, lpfx, {"self_attn.v_proj.weight"});
    const auto* r_wg = find_first(ff, lpfx, {"self_attn.gate_proj.weight"});
    const auto* r_wo = find_first(ff, lpfx, {"self_attn.o_proj.weight"});
    const auto* r_fg = find_first(ff, lpfx, {"mlp.gate_proj.weight"});
    const auto* r_fu = find_first(ff, lpfx, {"mlp.up_proj.weight"});
    const auto* r_fd = find_first(ff, lpfx, {"mlp.down_proj.weight"});

    if (!r_wq || !r_wk || !r_wo || !r_fg || !r_fu || !r_fd) {
      vx::fail("bind_dense_fitq: layer {} missing required attention or MLP matrices", l);
    }

    lw.wq = bind_matrix(ff, *r_wq);
    lw.wk = bind_matrix(ff, *r_wk);
    if (r_wv) lw.wv = bind_matrix(ff, *r_wv);
    if (r_wg) lw.wgate = bind_matrix(ff, *r_wg);
    lw.wo = bind_matrix(ff, *r_wo);
    lw.ffn_gate = bind_matrix(ff, *r_fg);
    lw.ffn_up = bind_matrix(ff, *r_fu);
    lw.ffn_down = bind_matrix(ff, *r_fd);

    for (const auto* mv : {&lw.wq, &lw.wk, &lw.wv, &lw.wgate, &lw.wo}) {
      if (mv->valid() && mv->is_packed()) {
        if (const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(mv->code))) {
          attn_code_hist[cs->name]++;
        }
      }
    }
    for (const auto* mv : {&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down}) {
      if (mv->valid() && mv->is_packed()) {
        if (const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(mv->code))) {
          ffn_code_hist[cs->name]++;
        }
      }
    }

    const auto* r_qn = find_first(ff, lpfx, {"self_attn.q_norm.weight"});
    const auto* r_kn = find_first(ff, lpfx, {"self_attn.k_norm.weight"});
    const auto* r_bq = find_first(ff, lpfx, {"self_attn.q_proj.bias"});
    const auto* r_bk = find_first(ff, lpfx, {"self_attn.k_proj.bias"});
    const auto* r_bv = find_first(ff, lpfx, {"self_attn.v_proj.bias"});
    const auto* r_ls = find_first(ff, lpfx, {"layer_scalar"});

    ls.k_eq_v = !lw.wv.valid();
    ls.has_attn_gate = lw.wgate.valid();
    ls.has_v_norm = (s.family == axd::model::Family::Gemma4) || ls.k_eq_v;
    ls.qk_scale_factor = default_qk_scale;
    ls.n_ff = lw.ffn_gate.nrows;
    if (ls.n_ff <= 0) ls.n_ff = default_n_ff;

    if (r_qn) {
      lw.q_norm = decode_norm_vec(ff, r_qn, is_gemma);
      ls.head_dim = static_cast<int>(lw.q_norm.size());
    } else {
      ls.head_dim = default_head_dim;
    }
    if (r_kn) lw.k_norm = decode_norm_vec(ff, r_kn, is_gemma);
    if (r_bq) lw.bq = decode_norm_vec(ff, r_bq, false);
    if (r_bk) lw.bk = decode_norm_vec(ff, r_bk, false);
    if (r_bv) lw.bv = decode_norm_vec(ff, r_bv, false);
    ls.has_qkv_bias = !lw.bq.empty();

    ls.n_head = lw.wq.nrows / std::max(1, ls.head_dim);
    ls.n_head_kv = lw.wk.nrows / std::max(1, ls.head_dim);
    if (ls.n_head <= 0) ls.n_head = default_n_head;
    if (ls.n_head_kv <= 0) ls.n_head_kv = default_n_kv;

    ls.has_qk_norm = (!lw.q_norm.empty() && !lw.k_norm.empty()) || is_muse;
    if (ls.has_qk_norm && lw.q_norm.empty()) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
    }
    if (ls.has_qk_norm && lw.k_norm.empty()) {
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);
    }
    if (r_ls) {
      auto sv = decode_norm_vec(ff, r_ls, false);
      if (!sv.empty()) {
        lw.layer_scalar = sv[0];
        lw.has_layer_scalar = true;
        ls.has_layer_scalar = true;
      }
    }

    // Sliding window & RoPE / NoPE per layer.
    bool is_sliding = false;
    if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
        static_cast<size_t>(l) < tc["layer_types"].size()) {
      const std::string lt_str = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      is_sliding = (lt_str.find("sliding") != std::string::npos);
    } else if (default_swa > 0) {
      if (is_muse) is_sliding = ((l % 4) != 3);
      else if (s.family == axd::model::Family::Gemma4) is_sliding = !ls.k_eq_v && (((l + 1) % 6) != 0);
      else is_sliding = true;
    }
    ls.is_sliding = is_sliding;
    ls.sliding_window = is_sliding ? default_swa : 0;

    double rope_theta_l = default_rope_theta;
    if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array() &&
        static_cast<size_t>(l) < tc["layer_rope_theta"].size()) {
      rope_theta_l = tc["layer_rope_theta"][static_cast<size_t>(l)].get<double>();
    } else if (is_muse && !is_sliding) {
      rope_theta_l = 0.0;
    }
    ls.rope_base = static_cast<float>(rope_theta_l);
    ls.rope_dim = (ls.rope_base <= 0.0f) ? 0 : ls.head_dim;
    ls.rope_proportional = false;

    ls.attn_scale = (s.family == axd::model::Family::Gemma4)
                        ? 1.0f
                        : (1.0f / std::sqrt(static_cast<float>(ls.head_dim)));
    ls.attn_softcap = default_attn_softcap;

    // Bit-exact horizontal FFN slicing alignment: must divide `rot_out` of gate/up AND `rot_in` of down AND 128!
    lw.ffn_rot_align = lcm_int(128, lcm_int(lcm_int(lw.ffn_gate.rot_out, lw.ffn_up.rot_out), lw.ffn_down.rot_in));
    ls.ffn_slice_align_blocks128 = std::max(1, lw.ffn_rot_align / 128);
    if ((ls.n_ff % lw.ffn_rot_align) != 0) {
      vx::fail("bind_dense_fitq: layer {} n_ff={} is not divisible by ffn_rot_align={}", l, ls.n_ff, lw.ffn_rot_align);
    }

    ls.layer_attn_type = code_to_approx_ggml(static_cast<vx::fitq::CodeType>(lw.wq.code));
    ls.layer_ffn_type = code_to_approx_ggml(static_cast<vx::fitq::CodeType>(lw.ffn_gate.code));
    if (l == 0) {
      s.attn_type = ls.layer_attn_type;
      s.ffn_type = ls.layer_ffn_type;
      s.global_ffn_type = ls.layer_ffn_type;
    }
    if (!ls.is_sliding) s.global_ffn_type = ls.layer_ffn_type;

    const uint64_t ab = lw.wq.total_bytes + lw.wk.total_bytes +
                        (lw.wv.valid() ? lw.wv.total_bytes : 0ull) +
                        (lw.wgate.valid() ? lw.wgate.total_bytes : 0ull) +
                        lw.wo.total_bytes + lw.wq.sign_in_bytes + lw.wo.sign_in_bytes +
                        static_cast<uint64_t>(lw.bq.size() + lw.bk.size() + lw.bv.size()) * sizeof(float);
    const uint64_t fb = lw.ffn_gate.total_bytes + lw.ffn_up.total_bytes + lw.ffn_down.total_bytes +
                        lw.ffn_gate.sign_in_bytes + lw.ffn_down.sign_in_bytes;
    s.layer_attn_bytes[static_cast<size_t>(l)] = ab;
    s.layer_ffn_bytes[static_cast<size_t>(l)] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;

    s.bytes_norms += static_cast<uint64_t>(lw.attn_norm.size() + lw.post_attn_norm.size() +
                                           lw.ffn_norm.size() + lw.post_ffn_norm.size() +
                                           lw.q_norm.size() + lw.k_norm.size() +
                                           (lw.has_layer_scalar ? 1 : 0)) *
                     sizeof(float);
  }

  s.fitq1_recipe_summary = std::format("Attn={} | FFN={} | Head={}",
                                       format_code_hist(attn_code_hist),
                                       format_code_hist(ffn_code_hist),
                                       out.head.is_plain8() ? "plain8" : "packed");
  return out;
}

size_t packed_row_slice_streams_bytes(const Fitq1MatrixView& m, int nrows_slice) {
  if (!m.is_packed() || nrows_slice <= 0) return 0;
  return static_cast<size_t>(nrows_slice / 16) * static_cast<size_t>(m.ncols / 16) *
         static_cast<size_t>(m.tile_words) * sizeof(uint32_t);
}

void copy_packed_row_slice(const Fitq1MatrixView& m, int r0, int nrows_slice,
                           uint32_t* streams_dst, uint16_t* s_row_dst, uint32_t* out_signs_dst) {
  if (!m.is_packed() || nrows_slice <= 0) return;
  if ((r0 % 16) != 0 || (nrows_slice % 16) != 0 || r0 < 0 || r0 + nrows_slice > m.nrows) {
    vx::fail("copy_packed_row_slice: invalid slice [{}, {}) for nrows={}", r0, r0 + nrows_slice, m.nrows);
  }
  if (m.rot_out > 1 && ((r0 % m.rot_out) != 0 || (nrows_slice % m.rot_out) != 0 || (r0 % 32) != 0)) {
    vx::fail("copy_packed_row_slice: slice [{}, {}) misaligned with rot_out={}", r0, r0 + nrows_slice, m.rot_out);
  }
  const size_t row_tile_words = static_cast<size_t>(m.ncols / 16) * static_cast<size_t>(m.tile_words);
  const size_t src_word_off = static_cast<size_t>(r0 / 16) * row_tile_words;
  const size_t n_words = static_cast<size_t>(nrows_slice / 16) * row_tile_words;
  if (streams_dst) {
    std::memcpy(streams_dst, m.streams + src_word_off, n_words * sizeof(uint32_t));
  }
  if (s_row_dst && m.s_row) {
    std::memcpy(s_row_dst, m.s_row + r0, static_cast<size_t>(nrows_slice) * sizeof(uint16_t));
  }
  if (out_signs_dst && m.out_signs && m.rot_out > 1) {
    const size_t n_sign_words = static_cast<size_t>((nrows_slice + 31) / 32);
    std::memcpy(out_signs_dst, m.out_signs + (r0 / 32), n_sign_words * sizeof(uint32_t));
  }
}

size_t packed_col_slice_streams_bytes(const Fitq1MatrixView& m, int ncols_slice) {
  if (!m.is_packed() || ncols_slice <= 0) return 0;
  return static_cast<size_t>(m.nrows / 16) * static_cast<size_t>(ncols_slice / 16) *
         static_cast<size_t>(m.tile_words) * sizeof(uint32_t);
}

void copy_packed_col_slice(const Fitq1MatrixView& m, int c0, int ncols_slice,
                           uint32_t* streams_dst, uint32_t* sign_in_dst) {
  if (!m.is_packed() || ncols_slice <= 0) return;
  if ((c0 % 16) != 0 || (ncols_slice % 16) != 0 || c0 < 0 || c0 + ncols_slice > m.ncols) {
    vx::fail("copy_packed_col_slice: invalid slice [{}, {}) for ncols={}", c0, c0 + ncols_slice, m.ncols);
  }
  if (m.rot_in > 1 && ((c0 % m.rot_in) != 0 || (ncols_slice % m.rot_in) != 0 || (c0 % 32) != 0)) {
    vx::fail("copy_packed_col_slice: slice [{}, {}) misaligned with rot_in={}", c0, c0 + ncols_slice, m.rot_in);
  }
  if (streams_dst) {
    const int n_row_tiles = m.nrows / 16;
    const size_t full_k_tiles = static_cast<size_t>(m.ncols / 16);
    const size_t slice_k_tiles = static_cast<size_t>(ncols_slice / 16);
    const size_t c0_tiles = static_cast<size_t>(c0 / 16);
    const size_t W = static_cast<size_t>(m.tile_words);
    for (int rt = 0; rt < n_row_tiles; ++rt) {
      const uint32_t* src_row = m.streams + (static_cast<size_t>(rt) * full_k_tiles + c0_tiles) * W;
      uint32_t* dst_row = streams_dst + static_cast<size_t>(rt) * slice_k_tiles * W;
      std::memcpy(dst_row, src_row, slice_k_tiles * W * sizeof(uint32_t));
    }
  }
  if (sign_in_dst && m.sign_in && m.rot_in > 1) {
    const size_t n_sign_words = static_cast<size_t>((ncols_slice + 31) / 32);
    std::memcpy(sign_in_dst, m.sign_in + (c0 / 32), n_sign_words * sizeof(uint32_t));
  }
}

}  // namespace axd::fitq
