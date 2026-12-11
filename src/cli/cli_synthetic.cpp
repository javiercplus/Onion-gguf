#include "onion_gguf/cli/cli_options.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace onion_gguf {

float synth_val(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

void add_synth_2d(ggml_context* ctx,
                  gguf_context* gctx,
                  const std::string& name,
                  int64_t ne0,
                  int64_t ne1,
                  int seed,
                  bool is_norm = false) {
    ggml_tensor* t = (ne1 > 1)
                         ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1)
                         : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1);
    for (size_t i = 0; i < n; ++i) {
        d[i] = is_norm ? 1.0f : synth_val(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void add_synth_3d(ggml_context* ctx,
                  gguf_context* gctx,
                  const std::string& name,
                  int64_t ne0,
                  int64_t ne1,
                  int64_t ne2,
                  int seed) {
    ggml_tensor* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1 * ne2);
    for (size_t i = 0; i < n; ++i) {
        d[i] = synth_val(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void generate_synthetic_model(const std::string& path, bool moe) {
    constexpr int kLayers = 6;
    constexpr int kEmbd = 128;
    constexpr int kFf = 256;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;
    constexpr int kVocab = 64;

    const size_t n_tensors = 3 + static_cast<size_t>(kLayers) * (moe ? 10 : 9);
    const size_t per_layer_floats =
        moe ? (2 * kEmbd + 4 * kEmbd * kEmbd + kEmbd * kExperts +
               3ULL * static_cast<size_t>(kEmbd) * kFf * kExperts)
            : (2 * kEmbd + 4 * kEmbd * kEmbd + 3 * kEmbd * kFf);
    const size_t data_bytes =
        (static_cast<size_t>(kVocab) * kEmbd * 2 + kEmbd + kLayers * per_layer_floats) * sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    if (!ctx || !gctx) {
        throw std::runtime_error("generate_synthetic_model: allocation failed");
    }

    const std::string arch = moe ? "qwen2moe" : "llama";
    gguf_set_val_str(gctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_u32(gctx.get(), (arch + ".block_count").c_str(), kLayers);
    gguf_set_val_u32(gctx.get(), (arch + ".embedding_length").c_str(), kEmbd);
    gguf_set_val_u32(gctx.get(), (arch + ".feed_forward_length").c_str(), kFf);
    gguf_set_val_u32(gctx.get(), (arch + ".attention.head_count").c_str(), 4);
    gguf_set_val_u32(gctx.get(), (arch + ".attention.head_count_kv").c_str(), 4);
    gguf_set_val_f32(gctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (moe) {
        gguf_set_val_u32(gctx.get(), "qwen2moe.expert_count", kExperts);
        gguf_set_val_u32(gctx.get(), "qwen2moe.expert_used_count", kTopK);
    }

    add_synth_2d(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
    add_synth_2d(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 1, 2, true);
    add_synth_2d(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

    int seed = 500;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, 1, seed++, true);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, 1, seed++, true);
        if (moe) {
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", kEmbd, kExperts, seed++);
            add_synth_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", kEmbd, kFf, kExperts, seed++);
            add_synth_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight",   kEmbd, kFf, kExperts, seed++);
            add_synth_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", kFf, kEmbd, kExperts, seed++);
        } else {
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, seed++);
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_up.weight",   kEmbd, kFf, seed++);
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, seed++);
        }
    }

    if (!gguf_write_to_file(gctx.get(), path.c_str(), false)) {
        throw std::runtime_error("gguf_write_to_file failed for " + path);
    }
}

}  // namespace onion_gguf
