#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/core/raii.hpp"

#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace onion_gguf {

namespace {

int get_int_kv(const gguf_context* ctx, const std::string& key, int fallback) {
    const int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(ctx, idx));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, idx);
        case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(ctx, idx));
        case GGUF_TYPE_INT64:  return static_cast<int>(gguf_get_val_i64(ctx, idx));
        case GGUF_TYPE_UINT16: return static_cast<int>(gguf_get_val_u16(ctx, idx));
        case GGUF_TYPE_INT16:  return static_cast<int>(gguf_get_val_i16(ctx, idx));
        default:               return fallback;
    }
}

float get_float_kv(const gguf_context* ctx, const std::string& key, float fallback) {
    const int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(ctx, idx);
        case GGUF_TYPE_FLOAT64: return static_cast<float>(gguf_get_val_f64(ctx, idx));
        default:                return fallback;
    }
}

int parse_block_index(std::string_view name) noexcept {
    constexpr std::string_view prefix = "blk.";
    if (!name.starts_with(prefix)) {
        return -1;
    }
    name.remove_prefix(prefix.size());
    const size_t dot_pos = name.find('.');
    if (dot_pos == std::string_view::npos || dot_pos == 0) {
        return -1;
    }
    int layer_idx = -1;
    const auto [ptr, ec] = std::from_chars(name.data(), name.data() + dot_pos, layer_idx);
    if (ec != std::errc{} || ptr != name.data() + dot_pos || layer_idx < 0) {
        return -1;
    }
    return layer_idx;
}

bool is_resident_layer_tensor(std::string_view name) noexcept {
    // MoE routers, routing bias tables (Ling exp_probs_b / gpt-oss), and shared experts are kept resident.
    return name.find("ffn_gate_inp") != std::string_view::npos ||
           name.find("exp_probs_b") != std::string_view::npos ||
           name.find("shexp") != std::string_view::npos ||
           name.ends_with("ffn_gate_exps.bias") ||
           name.ends_with("ffn_up_exps.bias") ||
           name.ends_with("ffn_down_exps.bias");
}

bool is_auxiliary_non_block_tensor(std::string_view name) noexcept {
    // Large auxiliary non-block tables (e.g., Qwen4 per_layer_token_embd.weight, 11 GiB)
    // must not be counted as mandatory resident VRAM.
    return name == "per_layer_token_embd.weight" ||
           name.find("per_layer_") != std::string_view::npos;
}

bool is_moe_packed_expert_tensor(std::string_view name) noexcept {
    return name.ends_with("ffn_gate_exps.weight") ||
           name.ends_with("ffn_up_exps.weight") ||
           name.ends_with("ffn_down_exps.weight");
}

}  // namespace

TensorLocation MoeExpertTable::slice_for_expert(const TensorLocation& packed,
                                                int expert_id,
                                                const std::string& slice_name) const {
    if (n_experts <= 0 || expert_id < 0 || expert_id >= n_experts) {
        throw std::out_of_range("MoeExpertTable::slice_for_expert: invalid expert_id");
    }
    const size_t row_bytes = ggml_row_size(packed.type, packed.ne[0]);
    const size_t computed_slice = (row_bytes > 0 && packed.ne[1] > 0)
                                      ? row_bytes * static_cast<size_t>(packed.ne[1])
                                      : 0;
    const size_t slice_bytes = (computed_slice > 0)
                                   ? computed_slice
                                   : (packed.raw_size / static_cast<size_t>(n_experts));
    TensorLocation slice;
    slice.name            = slice_name;
    slice.type            = packed.type;
    slice.ne              = {packed.ne[0], packed.ne[1], 1, 1};
    slice.n_dims          = 2;
    slice.shard_idx       = packed.shard_idx;
    slice.raw_file_offset = packed.raw_file_offset + static_cast<uint64_t>(expert_id) * slice_bytes;
    slice.raw_size        = slice_bytes;
    slice.aligned_offset  = align_down(slice.raw_file_offset, kDirectIoBlockSize);
    slice.head_pad        = static_cast<size_t>(slice.raw_file_offset - slice.aligned_offset);
    slice.aligned_size    = align_up_size(slice.head_pad + slice.raw_size, kDirectIoBlockSize);
    return slice;
}

GgufIndex GgufIndex::load(const std::string& path, size_t vram_alignment) {
    vram_alignment = std::max<size_t>(vram_alignment, kMinVramTensorAlignment);

    gguf_init_params params{
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    gguf_context_ptr ctx(gguf_init_from_file(path.c_str(), params));
    if (!ctx) {
        throw std::runtime_error("GgufIndex::load: failed to open GGUF file: " + path);
    }

    GgufIndex index;
    index.file_path_ = path;
    index.data_offset_ = static_cast<uint64_t>(gguf_get_data_offset(ctx.get()));
    index.hparams_.alignment = gguf_get_alignment(ctx.get());

    // Discover multi-shard GGUF files (*-00001-of-0000N.gguf or split.count metadata)
    {
        uint32_t split_count = 1;
        if (const int64_t sc_id = gguf_find_key(ctx.get(), "split.count"); sc_id >= 0) {
            const auto t = gguf_get_kv_type(ctx.get(), sc_id);
            if (t == GGUF_TYPE_UINT16) split_count = gguf_get_val_u16(ctx.get(), sc_id);
            else if (t == GGUF_TYPE_UINT32) split_count = gguf_get_val_u32(ctx.get(), sc_id);
            else if (t == GGUF_TYPE_INT32) split_count = static_cast<uint32_t>(std::max(1, gguf_get_val_i32(ctx.get(), sc_id)));
        }
        const std::string_view psv(path);
        const size_t of_pos = psv.rfind("-of-");
        const size_t ext_pos = psv.rfind(".gguf");
        if (of_pos != std::string_view::npos && ext_pos != std::string_view::npos &&
            of_pos > 6 && ext_pos > of_pos + 4 && psv[of_pos - 6] == '-') {
            const uint32_t fn_count = static_cast<uint32_t>(std::stoul(std::string(psv.substr(of_pos + 4, ext_pos - (of_pos + 4)))));
            if (fn_count > split_count) split_count = fn_count;
            if (split_count > 1) {
                const std::string_view prefix = psv.substr(0, of_pos - 6);
                for (uint32_t s = 1; s <= split_count; ++s) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf", s, split_count);
                    std::string sp = std::string(prefix) + buf;
                    if (!std::filesystem::exists(sp)) {
                        throw std::runtime_error("GgufIndex::load: missing GGUF shard: " + sp);
                    }
                    index.shard_paths_.push_back(std::move(sp));
                }
            }
        }
        if (index.shard_paths_.empty()) {
            index.shard_paths_.push_back(path);
        }
    }

    if (const int64_t arch_id = gguf_find_key(ctx.get(), "general.architecture");
        arch_id >= 0 && gguf_get_kv_type(ctx.get(), arch_id) == GGUF_TYPE_STRING) {
        index.hparams_.arch = gguf_get_val_str(ctx.get(), arch_id);
    }
    const std::string& arch = index.hparams_.arch;

    index.hparams_.n_layers       = get_int_kv(ctx.get(), arch + ".block_count", 0);
    index.hparams_.n_embd         = get_int_kv(ctx.get(), arch + ".embedding_length", 0);
    index.hparams_.n_ff_exp       = get_int_kv(ctx.get(), arch + ".expert_feed_forward_length", 0);
    index.hparams_.n_ff           = get_int_kv(ctx.get(), arch + ".feed_forward_length", index.hparams_.n_ff_exp);
    index.hparams_.n_head         = get_int_kv(ctx.get(), arch + ".attention.head_count", 0);
    index.hparams_.n_head_kv      = get_int_kv(ctx.get(), arch + ".attention.head_count_kv", index.hparams_.n_head);
    index.hparams_.key_length     = get_int_kv(ctx.get(), arch + ".attention.key_length", 0);
    index.hparams_.value_length   = get_int_kv(ctx.get(), arch + ".attention.value_length", 0);
    index.hparams_.n_experts      = get_int_kv(ctx.get(), arch + ".expert_count", 0);
    index.hparams_.n_experts_used = get_int_kv(ctx.get(), arch + ".expert_used_count", 0);
    index.hparams_.rms_norm_eps   = get_float_kv(ctx.get(), arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    const float default_rope_base = (arch == "qwen2" || arch == "qwen2moe") ? 1000000.0f : 10000.0f;
    index.hparams_.rope_freq_base = get_float_kv(ctx.get(), arch + ".rope.freq_base", default_rope_base);
    index.hparams_.rope_dimension_count = get_int_kv(ctx.get(), arch + ".rope.dimension_count", 0);
    index.hparams_.context_length = get_int_kv(ctx.get(), arch + ".context_length", 4096);

    // GPT-OSS / Alternating SWA + YaRN RoPE + Clamped SwiGLU metadata
    index.hparams_.sliding_window      = get_int_kv(ctx.get(), arch + ".attention.sliding_window", 0);
    index.hparams_.rope_scaling_factor = get_float_kv(ctx.get(), arch + ".rope.scaling.factor", 1.0f);
    index.hparams_.rope_orig_ctx       = get_int_kv(ctx.get(), arch + ".rope.scaling.original_context_length", 0);
    index.hparams_.swiglu_limit        = get_float_kv(ctx.get(), arch + ".expert_swiglu_limit", 7.0f);
    if (const int64_t rst_id = gguf_find_key(ctx.get(), (arch + ".rope.scaling.type").c_str());
        rst_id >= 0 && gguf_get_kv_type(ctx.get(), rst_id) == GGUF_TYPE_STRING) {
        index.hparams_.rope_scaling_type = gguf_get_val_str(ctx.get(), rst_id);
    }

    // Ling (bailingmoe / bailingmoe2 / bailingmoe3) & Granite (granitemoe / granitemoehybrid) metadata
    index.hparams_.n_experts_shared = get_int_kv(ctx.get(), arch + ".expert_shared_count", 0);
    index.hparams_.embedding_scale  = get_float_kv(ctx.get(), arch + ".embedding_scale", 1.0f);
    index.hparams_.residual_scale   = get_float_kv(ctx.get(), arch + ".residual_scale", 1.0f);
    index.hparams_.attention_scale  = get_float_kv(ctx.get(), arch + ".attention.scale", 0.0f);
    index.hparams_.logit_scale      = get_float_kv(ctx.get(), arch + ".logit_scale", 1.0f);

    // Ling 3.0 (bailingmoe3) Hybrid KDA + MLA metadata
    index.hparams_.key_length_mla            = get_int_kv(ctx.get(), arch + ".attention.key_length_mla", 0);
    index.hparams_.value_length_mla          = get_int_kv(ctx.get(), arch + ".attention.value_length_mla", 0);
    index.hparams_.kv_lora_rank              = get_int_kv(ctx.get(), arch + ".attention.kv_lora_rank", 0);
    index.hparams_.q_lora_rank               = get_int_kv(ctx.get(), arch + ".attention.q_lora_rank", 0);
    index.hparams_.kda_head_dim              = get_int_kv(ctx.get(), arch + ".kda.head_dim", 0);
    index.hparams_.kda_gate_lower_bound      = get_float_kv(ctx.get(), arch + ".kda.gate_lower_bound", -5.0f);
    index.hparams_.leading_dense_block_count = get_int_kv(ctx.get(), arch + ".leading_dense_block_count", 0);
    index.hparams_.expert_weights_scale      = get_float_kv(ctx.get(), arch + ".expert_weights_scale", 1.0f);
    index.hparams_.expert_gating_func        = get_int_kv(ctx.get(), arch + ".expert_gating_func", 0);
    if (const int64_t ewn_id = gguf_find_key(ctx.get(), (arch + ".expert_weights_norm").c_str());
        ewn_id >= 0 && gguf_get_kv_type(ctx.get(), ewn_id) == GGUF_TYPE_BOOL) {
        index.hparams_.expert_weights_norm = gguf_get_val_bool(ctx.get(), ewn_id);
    }
    if (const int64_t qkn_id = gguf_find_key(ctx.get(), (arch + ".use_qk_norm").c_str());
        qkn_id >= 0 && gguf_get_kv_type(ctx.get(), qkn_id) == GGUF_TYPE_BOOL) {
        index.hparams_.use_qk_norm = gguf_get_val_bool(ctx.get(), qkn_id);
    }
    if (const int64_t rt_id = gguf_find_key(ctx.get(), (arch + ".rope.type").c_str());
        rt_id >= 0 && gguf_get_kv_type(ctx.get(), rt_id) == GGUF_TYPE_STRING) {
        const std::string rt = gguf_get_val_str(ctx.get(), rt_id);
        index.hparams_.rope_none = (rt == "none" || rt == "NONE");
    } else if (index.hparams_.is_granite() && index.hparams_.rope_freq_base <= 0.0f) {
        index.hparams_.rope_none = true;
    }

    // Hybrid SSM (Gated-DeltaNet) & Hyper-Connections metadata (qwen4exp)
    index.hparams_.ssm_conv_kernel         = get_int_kv(ctx.get(), arch + ".ssm.conv_kernel", 0);
    index.hparams_.ssm_state_size          = get_int_kv(ctx.get(), arch + ".ssm.state_size", 0);
    index.hparams_.ssm_group_count         = get_int_kv(ctx.get(), arch + ".ssm.group_count", 0);
    index.hparams_.ssm_time_step_rank      = get_int_kv(ctx.get(), arch + ".ssm.time_step_rank", 0);
    index.hparams_.ssm_inner_size          = get_int_kv(ctx.get(), arch + ".ssm.inner_size", 0);
    index.hparams_.full_attention_interval = get_int_kv(ctx.get(), arch + ".full_attention_interval", 0);
    index.hparams_.hc_count                = std::max(1, get_int_kv(ctx.get(), arch + ".hyper_connection.count", 1));
    index.hparams_.hc_low_rank             = get_int_kv(ctx.get(), arch + ".hyper_connection.low_rank", 0);
    index.hparams_.nextn_predict_layers    = get_int_kv(ctx.get(), arch + ".nextn_predict_layers", 0);

    if (const int64_t rec_id = gguf_find_key(ctx.get(), (arch + ".attention.recurrent_layers").c_str());
        rec_id >= 0 && gguf_get_kv_type(ctx.get(), rec_id) == GGUF_TYPE_ARRAY) {
        const size_t n_rec = gguf_get_arr_n(ctx.get(), rec_id);
        index.hparams_.recurrent_layers.resize(n_rec, false);
        if (gguf_get_arr_type(ctx.get(), rec_id) == GGUF_TYPE_BOOL) {
            const bool* data = static_cast<const bool*>(gguf_get_arr_data(ctx.get(), rec_id));
            for (size_t r = 0; r < n_rec; ++r) {
                index.hparams_.recurrent_layers[r] = data[r];
            }
        }
    }

    // Per-Layer n-gram Embedding (PLE) metadata (qwen4exp)
    auto get_u64_arr_kv = [&](const std::string& key) -> std::vector<uint64_t> {
        std::vector<uint64_t> out;
        const int64_t kid = gguf_find_key(ctx.get(), key.c_str());
        if (kid < 0 || gguf_get_kv_type(ctx.get(), kid) != GGUF_TYPE_ARRAY) {
            return out;
        }
        const size_t n = gguf_get_arr_n(ctx.get(), kid);
        out.resize(n, 0);
        const void* raw = gguf_get_arr_data(ctx.get(), kid);
        switch (gguf_get_arr_type(ctx.get(), kid)) {
            case GGUF_TYPE_UINT32: {
                const auto* p = static_cast<const uint32_t*>(raw);
                for (size_t i = 0; i < n; ++i) out[i] = p[i];
                break;
            }
            case GGUF_TYPE_INT32: {
                const auto* p = static_cast<const int32_t*>(raw);
                for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(p[i]);
                break;
            }
            case GGUF_TYPE_UINT64: {
                const auto* p = static_cast<const uint64_t*>(raw);
                for (size_t i = 0; i < n; ++i) out[i] = p[i];
                break;
            }
            case GGUF_TYPE_INT64: {
                const auto* p = static_cast<const int64_t*>(raw);
                for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(p[i]);
                break;
            }
            default:
                out.clear();
                break;
        }
        return out;
    };

    index.hparams_.ple_ngram_size      = get_int_kv(ctx.get(), arch + ".ple.ngram_size", 0);
    index.hparams_.ple_heads_per_ngram = get_int_kv(ctx.get(), arch + ".ple.heads_per_ngram", 0);
    index.hparams_.ple_conv_kernel     = get_int_kv(ctx.get(), arch + ".ple.conv_kernel", 0);
    index.hparams_.ple_eos_token_id    = get_int_kv(ctx.get(), arch + ".ple.eos_token_id", -1);
    index.hparams_.ple_head_dim        = get_int_kv(ctx.get(), arch + ".embedding_length_per_layer_input", 0);
    {
        const auto ple_l = get_u64_arr_kv(arch + ".ple.layers");
        index.hparams_.ple_layers.reserve(ple_l.size());
        for (uint64_t v : ple_l) {
            index.hparams_.ple_layers.push_back(static_cast<int>(v));
        }
    }
    index.hparams_.ple_layer_multipliers = get_u64_arr_kv(arch + ".ple.layer_multipliers");
    index.hparams_.ple_head_offsets      = get_u64_arr_kv(arch + ".ple.head_offsets");
    index.hparams_.ple_head_vocab_sizes  = get_u64_arr_kv(arch + ".ple.head_vocab_sizes");

    if (const int64_t tok_id = gguf_find_key(ctx.get(), "tokenizer.ggml.tokens");
        tok_id >= 0 && gguf_get_kv_type(ctx.get(), tok_id) == GGUF_TYPE_ARRAY) {
        index.hparams_.n_vocab = static_cast<int>(gguf_get_arr_n(ctx.get(), tok_id));
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx.get());

    int max_layer_seen = index.hparams_.n_layers - 1;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* tname = gguf_get_tensor_name(ctx.get(), i);
        const int blk = parse_block_index(tname);
        if (blk > max_layer_seen) {
            max_layer_seen = blk;
        }
    }
    if (max_layer_seen >= 0) {
        if (index.hparams_.n_layers == 0) {
            index.hparams_.n_layers = max_layer_seen + 1;
        }
        index.layers_.resize(static_cast<size_t>(max_layer_seen + 1));
        const int active_layers = index.hparams_.active_layer_count();
        for (size_t l = 0; l < index.layers_.size(); ++l) {
            index.layers_[l].layer_idx = static_cast<int>(l);
            index.layers_[l].is_nextn = (static_cast<int>(l) >= active_layers);
            if (l < index.hparams_.recurrent_layers.size()) {
                index.layers_[l].is_recurrent = index.hparams_.recurrent_layers[l];
            } else if (index.hparams_.full_attention_interval > 0 && index.hparams_.ssm_inner_size > 0) {
                index.layers_[l].is_recurrent = ((static_cast<int>(l) + 1) % index.hparams_.full_attention_interval != 0);
            }
            for (int ple_l : index.hparams_.ple_layers) {
                if (ple_l == static_cast<int>(l)) {
                    index.layers_[l].is_ple = true;
                    break;
                }
            }
            if (index.hparams_.sliding_window > 0 && index.hparams_.is_gpt_oss()) {
                // gpt-oss uses alternating SWA pattern (even layers = SWA, odd layers = full attention)
                index.layers_[l].is_swa = (l % 2 == 0);
            }
        }
    }

    for (size_t s = 0; s < index.shard_paths_.size(); ++s) {
        gguf_context_ptr shard_ctx;
        gguf_context* sctx = ctx.get();
        uint64_t shard_data_off = index.data_offset_;
        if (s > 0) {
            shard_ctx.reset(gguf_init_from_file(index.shard_paths_[s].c_str(), params));
            if (!shard_ctx) {
                throw std::runtime_error("GgufIndex::load: failed to open GGUF shard: " + index.shard_paths_[s]);
            }
            sctx = shard_ctx.get();
            shard_data_off = static_cast<uint64_t>(gguf_get_data_offset(sctx));
        }

        const int64_t shard_n_tensors = gguf_get_n_tensors(sctx);
        for (int64_t i = 0; i < shard_n_tensors; ++i) {
            TensorLocation loc;
            loc.name = gguf_get_tensor_name(sctx, i);
            loc.type = gguf_get_tensor_type(sctx, i);

            const int64_t* ne = gguf_get_tensor_ne(sctx, i);
            loc.n_dims = 1;
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                loc.ne[static_cast<size_t>(d)] = ne[d];
                if (ne[d] > 1) {
                    loc.n_dims = d + 1;
                }
            }

            const uint64_t rel_offset = static_cast<uint64_t>(gguf_get_tensor_offset(sctx, i));
            loc.shard_idx       = static_cast<uint32_t>(s);
            loc.raw_file_offset = shard_data_off + rel_offset;
            loc.raw_size        = gguf_get_tensor_size(sctx, i);

        loc.aligned_offset  = align_down(loc.raw_file_offset, kDirectIoBlockSize);
        loc.head_pad        = static_cast<size_t>(loc.raw_file_offset - loc.aligned_offset);
        loc.aligned_size    = align_up_size(loc.head_pad + loc.raw_size, kDirectIoBlockSize);

        if (loc.name == "token_embd.weight") {
            if (index.hparams_.n_embd == 0) {
                index.hparams_.n_embd = static_cast<int>(loc.ne[0]);
            }
            if (index.hparams_.n_vocab == 0) {
                index.hparams_.n_vocab = static_cast<int>(loc.ne[1]);
            }
        }

        const int blk = parse_block_index(loc.name);
        if (blk >= 0 && static_cast<size_t>(blk) < index.layers_.size() &&
            index.layers_[static_cast<size_t>(blk)].is_nextn) {
            // Skip MTP next-N prediction layer tensors from active VRAM/RAM budgets
            index.auxiliary_tensors_.push_back(std::move(loc));
            continue;
        }
        if (blk < 0 && is_auxiliary_non_block_tensor(loc.name)) {
            index.auxiliary_tensors_.push_back(std::move(loc));
        } else if (blk < 0 || is_resident_layer_tensor(loc.name)) {
            index.resident_vram_bytes_ += padded_tensor_vram_bytes(loc.type, loc.ne[0], loc.raw_size, vram_alignment);
            index.resident_tensors_.push_back(std::move(loc));
        } else if (is_moe_packed_expert_tensor(loc.name)) {
            auto& layer = index.layers_[static_cast<size_t>(blk)];
            layer.moe.is_moe = true;
            const int detected_experts =
                index.hparams_.n_experts > 0 ? index.hparams_.n_experts : static_cast<int>(loc.ne[2]);
            layer.moe.n_experts = detected_experts;
            if (index.hparams_.n_experts == 0 && detected_experts > 0) {
                index.hparams_.n_experts = detected_experts;
            }
            const int detected_used =
                index.hparams_.n_experts_used > 0 ? index.hparams_.n_experts_used : 2;
            layer.moe.n_experts_used = std::min(detected_used, std::max(1, detected_experts));
            if (index.hparams_.n_experts_used == 0) {
                index.hparams_.n_experts_used = layer.moe.n_experts_used;
            }
            struct PackedExpertSuffix {
                std::string_view suffix;
                TensorLocation MoeExpertTable::* member;
            };
            static constexpr std::array<PackedExpertSuffix, 3> kPackedSuffixes = {{
                {"ffn_gate_exps.weight", &MoeExpertTable::gate_exps},
                {"ffn_up_exps.weight",   &MoeExpertTable::up_exps},
                {"ffn_down_exps.weight", &MoeExpertTable::down_exps},
            }};
            for (const auto& entry : kPackedSuffixes) {
                if (loc.name.ends_with(entry.suffix)) {
                    layer.moe.*(entry.member) = std::move(loc);
                    break;
                }
            }
        } else {
            auto& layer = index.layers_[static_cast<size_t>(blk)];
            if (!layer.is_nextn) {
                if (loc.name.ends_with("ssm_in.weight") ||
                    loc.name.ends_with("ssm_f_a.weight") ||
                    loc.name.ends_with("ssm_conv1d_q.weight") ||
                    loc.name.ends_with("ssm_q_conv1d.weight") ||
                    loc.name.ends_with("ssm_q_conv.weight")) {
                    layer.is_recurrent = true;
                }
                if (loc.name.ends_with("attn_kv_a_mqa.weight")) {
                    layer.is_mla = true;
                }
            }
            layer.total_aligned_io_bytes += loc.aligned_size;
            layer.total_vram_bytes += padded_tensor_vram_bytes(loc.type, loc.ne[0], loc.raw_size, vram_alignment);
            layer.tensors.push_back(std::move(loc));
        }
        }
    }

    auto by_offset = [](const TensorLocation& a, const TensorLocation& b) {
        return a.aligned_offset < b.aligned_offset;
    };
    std::sort(index.resident_tensors_.begin(), index.resident_tensors_.end(), by_offset);

    for (auto& layer : index.layers_) {
        if (layer.is_nextn) {
            continue;
        }
        std::sort(layer.tensors.begin(), layer.tensors.end(), by_offset);
        index.max_layer_io_bytes_   = std::max(index.max_layer_io_bytes_, layer.total_aligned_io_bytes);
        index.max_layer_vram_bytes_ = std::max(index.max_layer_vram_bytes_, layer.total_vram_bytes);

        if (layer.moe.is_moe && layer.moe.n_experts > 0) {
            const int k = layer.moe.n_experts_used;
            // Worst-case 4096B aligned I/O per expert slice = raw_slice + 2 * 4096
            const size_t gate_slice = layer.moe.gate_exps.raw_size / static_cast<size_t>(layer.moe.n_experts);
            const size_t up_slice   = layer.moe.up_exps.raw_size / static_cast<size_t>(layer.moe.n_experts);
            const size_t down_slice = layer.moe.down_exps.raw_size / static_cast<size_t>(layer.moe.n_experts);

            const size_t io_per_exp =
                align_up_size(gate_slice + kDirectIoBlockSize, kDirectIoBlockSize) +
                align_up_size(up_slice + kDirectIoBlockSize, kDirectIoBlockSize) +
                align_up_size(down_slice + kDirectIoBlockSize, kDirectIoBlockSize);
            const size_t vram_per_exp =
                padded_tensor_vram_bytes(layer.moe.gate_exps.type, layer.moe.gate_exps.ne[0], gate_slice, vram_alignment) +
                padded_tensor_vram_bytes(layer.moe.up_exps.type, layer.moe.up_exps.ne[0], up_slice, vram_alignment) +
                padded_tensor_vram_bytes(layer.moe.down_exps.type, layer.moe.down_exps.ne[0], down_slice, vram_alignment);

            index.max_moe_active_io_bytes_ =
                std::max(index.max_moe_active_io_bytes_, static_cast<size_t>(k) * io_per_exp);
            index.max_moe_active_vram_bytes_ =
                std::max(index.max_moe_active_vram_bytes_, static_cast<size_t>(k) * vram_per_exp);
        }
    }

    return index;
}

}  // namespace onion_gguf
