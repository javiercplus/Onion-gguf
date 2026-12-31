#pragma once

#include "onion_gguf/core/raii.hpp"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

constexpr size_t kMinVramTensorAlignment = 512;

/**
 * Computes the aligned VRAM byte footprint of a tensor, accounting for
 * ggml-cuda MATRIX_ROW_PADDING (512 elements on quantized tensors) and
 * backend alignment (minimum 512 bytes).
 */
[[nodiscard]] inline size_t padded_tensor_vram_bytes(ggml_type type,
                                                     int64_t ne0,
                                                     size_t raw_size,
                                                     size_t alignment) noexcept {
    size_t sz = raw_size;
    constexpr int64_t kCudaMatrixRowPadding = 512;
    if (ggml_is_quantized(type) && ne0 > 0 && (ne0 % kCudaMatrixRowPadding) != 0) {
        sz += ggml_row_size(type, kCudaMatrixRowPadding - (ne0 % kCudaMatrixRowPadding));
    }
    const size_t eff_align = std::max<size_t>(alignment, kMinVramTensorAlignment);
    return align_up_size(sz, eff_align);
}

struct TensorLocation {
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    std::array<int64_t, GGML_MAX_DIMS> ne{1, 1, 1, 1};
    int n_dims = 1;

    uint32_t shard_idx = 0;      // GGUF split shard index (0 for single-file or 00001)
    uint64_t raw_file_offset = 0;  // Exact byte offset in .gguf shard file
    size_t raw_size = 0;           // Exact byte size of tensor payload

    // 4096-byte block-aligned parameters for O_DIRECT + io_uring
    uint64_t aligned_offset = 0;   // align_down(raw_file_offset, 4096)
    size_t head_pad = 0;           // raw_file_offset - aligned_offset
    size_t aligned_size = 0;       // align_up(head_pad + raw_size, 4096)
};

struct MoeExpertTable {
    bool is_moe = false;
    int n_experts = 0;
    int n_experts_used = 0;

    TensorLocation gate_exps;  // blk.%d.ffn_gate_exps.weight [n_embd, n_ff_exp, n_experts]
    TensorLocation up_exps;    // blk.%d.ffn_up_exps.weight   [n_embd, n_ff_exp, n_experts]
    TensorLocation down_exps;  // blk.%d.ffn_down_exps.weight [n_ff_exp, n_embd, n_experts]

    [[nodiscard]] TensorLocation slice_for_expert(const TensorLocation& packed,
                                                  int expert_id,
                                                  const std::string& slice_name) const;
};

struct LayerPlan {
    int layer_idx = -1;
    bool is_recurrent = false;            // True for Gated-DeltaNet / SSM / KDA linear-attention layers
    bool is_mla = false;                  // True for Multi-Head Latent Attention (MLA) layers (e.g. bailingmoe3)
    bool is_nextn = false;                // True for MTP next-N prediction layers (skipped in decode)
    bool is_ple = false;                  // True for Per-Layer n-gram Embedding (PLE) layers
    bool is_swa = false;                  // True for Sliding Window Attention (SWA) layers (e.g. gpt-oss even layers)
    std::vector<TensorLocation> tensors;  // Dense/attention tensors sorted by aligned_offset
    MoeExpertTable moe;
    size_t total_aligned_io_bytes = 0;    // Sum of aligned_size across non-expert tensors
    size_t total_vram_bytes = 0;          // Sum of backend-aligned non-expert tensor sizes
};

struct ModelHyperparams {
    std::string arch = "llama";
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_ff_exp = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int key_length = 0;
    int value_length = 0;
    int n_vocab = 0;
    int n_experts = 0;
    int n_experts_used = 0;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    int rope_dimension_count = 0;
    int context_length = 4096;
    size_t alignment = 32;

    // GPT-OSS / Alternating SWA + YaRN RoPE + Clamped SwiGLU metadata
    int sliding_window = 0;
    std::string rope_scaling_type;
    float rope_scaling_factor = 1.0f;
    int rope_orig_ctx = 0;
    float swiglu_limit = 7.0f;

    // Ling (bailingmoe / bailingmoe2 / bailingmoe3) & Granite (granitemoe / granitemoehybrid) metadata
    int n_experts_shared = 0;
    bool use_qk_norm = false;
    bool rope_none = false;
    float embedding_scale = 1.0f;
    float residual_scale = 1.0f;
    float attention_scale = 0.0f;
    float logit_scale = 1.0f;

    // Ling 3.0 (bailingmoe3) Hybrid KDA + MLA metadata
    int key_length_mla = 0;
    int value_length_mla = 0;
    int kv_lora_rank = 0;
    int q_lora_rank = 0;
    int kda_head_dim = 0;
    float kda_gate_lower_bound = -5.0f;
    int leading_dense_block_count = 0;
    float expert_weights_scale = 1.0f;
    bool expert_weights_norm = true;
    int expert_gating_func = 0;  // 0=auto, 1=softmax, 2=sigmoid

    // Hybrid SSM (Gated-DeltaNet) + Hyper-Connections (qwen4exp)
    int ssm_conv_kernel = 0;
    int ssm_state_size = 0;
    int ssm_group_count = 0;
    int ssm_time_step_rank = 0;
    int ssm_inner_size = 0;
    int full_attention_interval = 0;
    int hc_count = 1;
    int hc_low_rank = 0;
    int nextn_predict_layers = 0;
    std::vector<bool> recurrent_layers;

    // Per-Layer n-gram Embedding (PLE) metadata (qwen4exp)
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = -1;
    int ple_head_dim = 0;
    std::vector<int> ple_layers;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    [[nodiscard]] int ple_n_heads() const noexcept {
        return (ple_ngram_size > 1 && ple_heads_per_ngram > 0)
                   ? (ple_ngram_size - 1) * ple_heads_per_ngram
                   : 0;
    }
    [[nodiscard]] bool has_ple() const noexcept {
        return !ple_layers.empty() && ple_n_heads() > 0 && ple_head_dim > 0;
    }

    [[nodiscard]] int active_layer_count() const noexcept {
        return (nextn_predict_layers > 0 && n_layers > nextn_predict_layers)
                   ? (n_layers - nextn_predict_layers)
                   : n_layers;
    }

    enum class ArchKind {
        Llama = 0,
        Mistral,
        Qwen2,
        Qwen2Moe,
        Qwen3,
        Qwen3Moe,
        Qwen4Exp,
        GptOss,
        BailingMoe,
        BailingMoe2,
        BailingMoe3,
        Granite,
        GraniteHybrid,
        GraniteMoe,
        GraniteMoeHybrid,
        Cohere,
        CommandR,
        Phi3,
        Phi4,
        DeepSeek2,
    };

    struct ArchDescriptor {
        std::string_view name;
        ArchKind kind;
        bool is_qwen2 = false;
        bool is_qwen4exp = false;
        bool is_gpt_oss = false;
        bool is_bailingmoe = false;
        bool is_bailingmoe3 = false;
        bool is_granite = false;
        bool is_mamba2_hybrid = false;
        bool is_cohere = false;
    };

    static constexpr std::array<ArchDescriptor, 20> kArchDescriptors = {{
        {"llama",            ArchKind::Llama,            false, false, false, false, false, false, false, false},
        {"mistral",          ArchKind::Mistral,          false, false, false, false, false, false, false, false},
        {"qwen2",            ArchKind::Qwen2,            true,  false, false, false, false, false, false, false},
        {"qwen2moe",         ArchKind::Qwen2Moe,         true,  false, false, false, false, false, false, false},
        {"qwen3",            ArchKind::Qwen3,            false, false, false, false, false, false, false, false},
        {"qwen3moe",         ArchKind::Qwen3Moe,         false, false, false, false, false, false, false, false},
        {"qwen4exp",         ArchKind::Qwen4Exp,         false, true,  false, false, false, false, false, false},
        {"gpt-oss",          ArchKind::GptOss,           false, false, true,  false, false, false, false, false},
        {"bailingmoe",       ArchKind::BailingMoe,       false, false, false, true,  false, false, false, false},
        {"bailingmoe2",      ArchKind::BailingMoe2,      false, false, false, true,  false, false, false, false},
        {"bailingmoe3",      ArchKind::BailingMoe3,      false, false, false, true,  true,  false, false, false},
        {"granite",          ArchKind::Granite,          false, false, false, false, false, true,  false, false},
        {"granitehybrid",    ArchKind::GraniteHybrid,    false, false, false, false, false, true,  true,  false},
        {"granitemoe",       ArchKind::GraniteMoe,       false, false, false, false, false, true,  false, false},
        {"granitemoehybrid", ArchKind::GraniteMoeHybrid, false, false, false, false, false, true,  true,  false},
        {"cohere",           ArchKind::Cohere,           false, false, false, false, false, false, false, true},
        {"command-r",        ArchKind::CommandR,         false, false, false, false, false, false, false, true},
        {"phi3",             ArchKind::Phi3,             false, false, false, false, false, false, false, false},
        {"phi4",             ArchKind::Phi4,             false, false, false, false, false, false, false, false},
        {"deepseek2",        ArchKind::DeepSeek2,        false, false, false, false, false, false, false, false},
    }};

    [[nodiscard]] static constexpr const ArchDescriptor* find_arch_descriptor(std::string_view name) noexcept {
        for (const auto& d : kArchDescriptors) {
            if (d.name == name) {
                return &d;
            }
        }
        return nullptr;
    }

    [[nodiscard]] bool is_qwen4exp() const noexcept {
        if (hc_count > 1) return true;
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_qwen4exp;
    }
    [[nodiscard]] bool is_gpt_oss() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_gpt_oss;
    }
    [[nodiscard]] bool is_bailingmoe3() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_bailingmoe3;
    }
    [[nodiscard]] bool is_bailingmoe() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_bailingmoe;
    }
    [[nodiscard]] bool is_granite() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_granite;
    }
    [[nodiscard]] bool is_mamba2_hybrid() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_mamba2_hybrid;
    }
    [[nodiscard]] bool is_cohere() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_cohere;
    }
    [[nodiscard]] bool is_qwen2() const noexcept {
        const auto* d = find_arch_descriptor(arch);
        return d != nullptr && d->is_qwen2;
    }
};

class GgufIndex {
public:
    static GgufIndex load(const std::string& path, size_t vram_alignment);

    [[nodiscard]] const std::string& file_path() const noexcept { return file_path_; }
    [[nodiscard]] const std::vector<std::string>& shard_paths() const noexcept { return shard_paths_; }
    [[nodiscard]] size_t shard_count() const noexcept { return shard_paths_.empty() ? 1 : shard_paths_.size(); }
    [[nodiscard]] const ModelHyperparams& hparams() const noexcept { return hparams_; }
    [[nodiscard]] uint64_t data_offset() const noexcept { return data_offset_; }
    [[nodiscard]] const std::vector<TensorLocation>& resident_tensors() const noexcept {
        return resident_tensors_;
    }
    [[nodiscard]] const std::vector<TensorLocation>& auxiliary_tensors() const noexcept {
        return auxiliary_tensors_;
    }
    [[nodiscard]] const TensorLocation* find_auxiliary_tensor(std::string_view name) const noexcept {
        for (const auto& t : auxiliary_tensors_) {
            if (t.name == name) {
                return &t;
            }
        }
        return nullptr;
    }
    [[nodiscard]] const std::vector<LayerPlan>& layers() const noexcept { return layers_; }
    [[nodiscard]] size_t max_layer_io_bytes() const noexcept { return max_layer_io_bytes_; }
    [[nodiscard]] size_t max_layer_vram_bytes() const noexcept { return max_layer_vram_bytes_; }
    [[nodiscard]] size_t resident_vram_bytes() const noexcept { return resident_vram_bytes_; }
    [[nodiscard]] size_t max_moe_active_io_bytes() const noexcept { return max_moe_active_io_bytes_; }
    [[nodiscard]] size_t max_moe_active_vram_bytes() const noexcept { return max_moe_active_vram_bytes_; }

private:
    std::string file_path_;
    std::vector<std::string> shard_paths_;
    ModelHyperparams hparams_;
    uint64_t data_offset_ = 0;
    std::vector<TensorLocation> resident_tensors_;
    std::vector<TensorLocation> auxiliary_tensors_;
    std::vector<LayerPlan> layers_;
    size_t max_layer_io_bytes_ = 0;
    size_t max_layer_vram_bytes_ = 0;
    size_t resident_vram_bytes_ = 0;
    size_t max_moe_active_io_bytes_ = 0;
    size_t max_moe_active_vram_bytes_ = 0;
};

}  // namespace onion_gguf
