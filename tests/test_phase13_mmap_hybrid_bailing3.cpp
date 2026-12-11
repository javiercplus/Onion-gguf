#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/server/http_server.hpp"
#include "onion_gguf/runtime/pipeline.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

size_t count_open_fds() {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}

float det_val(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

ggml_tensor* add_tensor_1d(ggml_context* ctx, gguf_context* gctx, const std::string& name, int64_t ne0, int seed, bool ones = false) {
    ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    for (int64_t i = 0; i < ne0; ++i) d[i] = ones ? 1.0f : det_val(seed, static_cast<size_t>(i));
    gguf_add_tensor(gctx, t);
    return t;
}

ggml_tensor* add_tensor_2d(ggml_context* ctx, gguf_context* gctx, const std::string& name, int64_t ne0, int64_t ne1, int seed) {
    ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1);
    for (size_t i = 0; i < n; ++i) d[i] = det_val(seed, i);
    gguf_add_tensor(gctx, t);
    return t;
}

ggml_tensor* add_tensor_3d(ggml_context* ctx, gguf_context* gctx, const std::string& name, int64_t ne0, int64_t ne1, int64_t ne2, int seed) {
    ggml_tensor* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1 * ne2);
    for (size_t i = 0; i < n; ++i) d[i] = det_val(seed, i);
    gguf_add_tensor(gctx, t);
    return t;
}

void write_synth_moe_gguf(const std::string& path) {
    constexpr int kLayers = 2;
    constexpr int kEmbd = 64;
    constexpr int kFf = 128;
    constexpr int kExperts = 4;
    constexpr int kTopK = 2;
    constexpr int kVocab = 32;

    const size_t data_bytes = 8ULL * 1024ULL * 1024ULL;
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 64 + data_bytes, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2moe");
    gguf_set_val_u32(gctx.get(), "qwen2moe.block_count", kLayers);
    gguf_set_val_u32(gctx.get(), "qwen2moe.embedding_length", kEmbd);
    gguf_set_val_u32(gctx.get(), "qwen2moe.feed_forward_length", kFf);
    gguf_set_val_u32(gctx.get(), "qwen2moe.attention.head_count", 4);
    gguf_set_val_u32(gctx.get(), "qwen2moe.attention.head_count_kv", 4);
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_count", kExperts);
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_used_count", kTopK);
    gguf_set_val_f32(gctx.get(), "qwen2moe.attention.layer_norm_rms_epsilon", 1e-5f);

    add_tensor_2d(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
    add_tensor_1d(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 2, true);
    add_tensor_2d(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

    int seed = 100;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_tensor_1d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kEmbd, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kEmbd, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", kEmbd, kExperts, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", kEmbd, kFf, kExperts, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight", kEmbd, kFf, kExperts, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", kFf, kEmbd, kExperts, seed++);
    }
    if (!gguf_write_to_file(gctx.get(), path.c_str(), false)) {
        throw std::runtime_error("failed to write synth moe gguf");
    }
}

void write_synth_fused_qkv_gguf(const std::string& path_split, const std::string& path_fused) {
    constexpr int kEmbd = 64;
    constexpr int kFf = 128;
    constexpr int kVocab = 16;

    auto build_one = [&](const std::string& path, bool fused) {
        ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 32 + 2ULL * 1024ULL * 1024ULL, nullptr, false}));
        gguf_context_ptr gctx(gguf_init_empty());
        gguf_set_val_str(gctx.get(), "general.architecture", "llama");
        gguf_set_val_u32(gctx.get(), "llama.block_count", 1);
        gguf_set_val_u32(gctx.get(), "llama.embedding_length", kEmbd);
        gguf_set_val_u32(gctx.get(), "llama.feed_forward_length", kFf);
        gguf_set_val_u32(gctx.get(), "llama.attention.head_count", 4);
        gguf_set_val_u32(gctx.get(), "llama.attention.head_count_kv", 2);
        gguf_set_val_f32(gctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

        add_tensor_2d(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
        add_tensor_1d(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 2, true);
        add_tensor_2d(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

        const std::string p = "blk.0.";
        add_tensor_1d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, 10, true);
        const int64_t kv_dim = kEmbd / 2;  // 2 KV heads * 16 head_dim = 32
        if (!fused) {
            add_tensor_2d(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, 11);
            add_tensor_2d(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kv_dim, 12);
            add_tensor_2d(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kv_dim, 13);
        } else {
            ggml_tensor* t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kEmbd, kEmbd + 2 * kv_dim);
            ggml_set_name(t, (p + "attn_qkv.weight").c_str());
            float* d = ggml_get_data_f32(t);
            for (size_t i = 0; i < static_cast<size_t>(kEmbd * kEmbd); ++i) d[i] = det_val(11, i);
            float* dk = d + kEmbd * kEmbd;
            for (size_t i = 0; i < static_cast<size_t>(kEmbd * kv_dim); ++i) dk[i] = det_val(12, i);
            float* dv = dk + kEmbd * kv_dim;
            for (size_t i = 0; i < static_cast<size_t>(kEmbd * kv_dim); ++i) dv[i] = det_val(13, i);
            gguf_add_tensor(gctx.get(), t);
        }
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, 14);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, 15, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, 16);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_up.weight", kEmbd, kFf, 17);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, 18);
        if (!gguf_write_to_file(gctx.get(), path.c_str(), false)) {
            throw std::runtime_error("failed to write qkv test gguf");
        }
    };
    build_one(path_split, false);
    build_one(path_fused, true);
}

void write_synth_bailingmoe3_gguf(const std::string& path) {
    constexpr int kLayers = 2;  // blk.0 = KDA + Dense, blk.1 = MLA + MoE + Shared Expert
    constexpr int kEmbd = 64;
    constexpr int kHead = 4;
    constexpr int kKdaHeadDim = 32;   // d_inner = 128 (multiple of CUDA ssm-conv block size 128)
    constexpr int kConvKernel = 4;
    constexpr int kQkHeadDim = 24;    // 16 nope + 8 rope
    constexpr int kVHeadDim = 16;
    constexpr int kRopeDim = 8;
    constexpr int kKvLoraRank = 16;
    constexpr int kQLoraRank = 24;
    constexpr int kFf = 96;
    constexpr int kExperts = 4;
    constexpr int kTopK = 2;
    constexpr int kVocab = 32;

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 80 + 8ULL * 1024ULL * 1024ULL, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str(gctx.get(), "general.architecture", "bailingmoe3");
    gguf_set_val_u32(gctx.get(), "bailingmoe3.block_count", kLayers);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.embedding_length", kEmbd);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.feed_forward_length", kFf);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.attention.head_count", kHead);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.attention.head_count_kv", 1);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.attention.key_length_mla", kQkHeadDim);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.attention.value_length_mla", kVHeadDim);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.attention.kv_lora_rank", kKvLoraRank);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.attention.q_lora_rank", kQLoraRank);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.rope.dimension_count", kRopeDim);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.ssm.conv_kernel", kConvKernel);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.kda.head_dim", kKdaHeadDim);
    gguf_set_val_f32(gctx.get(), "bailingmoe3.kda.gate_lower_bound", -5.0f);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.leading_dense_block_count", 1);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.expert_count", kExperts);
    gguf_set_val_u32(gctx.get(), "bailingmoe3.expert_used_count", kTopK);
    gguf_set_val_f32(gctx.get(), "bailingmoe3.attention.layer_norm_rms_epsilon", 1e-5f);

    add_tensor_2d(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
    add_tensor_1d(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 2, true);
    add_tensor_2d(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

    int seed = 200;
    // Layer 0: KDA + Dense FFN
    {
        const std::string p = "blk.0.";
        const int d_inner = kHead * kKdaHeadDim;
        add_tensor_1d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, d_inner, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, d_inner, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, d_inner, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ssm_q_conv1d.weight", kConvKernel, d_inner, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ssm_k_conv1d.weight", kConvKernel, d_inner, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ssm_v_conv1d.weight", kConvKernel, d_inner, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ssm_f_a.weight", kEmbd, d_inner, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ssm_dt.bias", d_inner, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ssm_a", kHead, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ssm_beta.weight", kEmbd, kHead, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ssm_g_a.weight", kEmbd, d_inner, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ssm_norm.weight", kKdaHeadDim, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_output.weight", d_inner, kEmbd, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_up.weight", kEmbd, kFf, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, seed++);
    }
    // Layer 1: MLA + MoE + Shared Expert
    {
        const std::string p = "blk.1.";
        add_tensor_1d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_q_a.weight", kEmbd, kQLoraRank, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "attn_q_a_norm.weight", kQLoraRank, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_q_b.weight", kQLoraRank, kHead * kQkHeadDim, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_kv_a_mqa.weight", kEmbd, kKvLoraRank + kRopeDim, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "attn_kv_a_norm.weight", kKvLoraRank, seed++, true);
        add_tensor_3d(ctx.get(), gctx.get(), p + "attn_k_b.weight", kQkHeadDim - kRopeDim, kKvLoraRank, kHead, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "attn_v_b.weight", kKvLoraRank, kVHeadDim, kHead, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_qkv_gate.weight", kEmbd, kHead, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "attn_output.weight", kHead * kVHeadDim, kEmbd, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, seed++, true);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", kEmbd, kExperts, seed++);
        add_tensor_1d(ctx.get(), gctx.get(), p + "exp_probs_b.bias", kExperts, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", kEmbd, kFf, kExperts, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight", kEmbd, kFf, kExperts, seed++);
        add_tensor_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", kFf, kEmbd, kExperts, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate_shexp.weight", kEmbd, kFf, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_up_shexp.weight", kEmbd, kFf, seed++);
        add_tensor_2d(ctx.get(), gctx.get(), p + "ffn_down_shexp.weight", kFf, kEmbd, seed++);
    }
    if (!gguf_write_to_file(gctx.get(), path.c_str(), false)) {
        throw std::runtime_error("failed to write bailingmoe3 gguf");
    }
}

void assert_logits_close(const std::vector<float>& a, const std::vector<float>& b, float tol, const char* label) {
    if (a.size() != b.size() || a.empty()) {
        throw std::runtime_error(std::string(label) + ": size mismatch");
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            throw std::runtime_error(std::string(label) + ": non-finite logit");
        }
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    if (max_diff > tol) {
        throw std::runtime_error(std::string(label) + ": max_diff=" + std::to_string(max_diff) + " > " + std::to_string(tol));
    }
}

}  // namespace

int main() {
    using namespace onion_gguf;
    const std::string moe_path    = "/tmp/onion_test_p13_moe.gguf";
    const std::string split_path  = "/tmp/onion_test_p13_split.gguf";
    const std::string fused_path  = "/tmp/onion_test_p13_fused.gguf";
    const std::string b3_path     = "/tmp/onion_test_p13_bailing3.gguf";

    try {
        write_synth_moe_gguf(moe_path);
        write_synth_fused_qkv_gguf(split_path, fused_path);
        write_synth_bailingmoe3_gguf(b3_path);

        // Warm up GPU driver/runtime FDs (e.g., CUDA /dev/nvidia*) before capturing baseline FD count
        {
            PipelineConfig warmup_cfg;
            warmup_cfg.model_path = split_path;
            warmup_cfg.ctx_size = 16;
            DoubleBufferedPipeline warmup(warmup_cfg);
        }
        const size_t fds_start = count_open_fds();

        // 1. Lazy mmap vs --no-mmap exact logit parity + Hybrid CPU-AVX2 MoE prefill parity
        {
            PipelineConfig cfg_nommap;
            cfg_nommap.model_path = moe_path;
            cfg_nommap.use_mmap = false;
            cfg_nommap.experts_preload = ExpertPreloadPolicy::Ram;
            cfg_nommap.hybrid_prefill_threshold = 0;
            cfg_nommap.ctx_size = 64;

            PipelineConfig cfg_mmap = cfg_nommap;
            cfg_mmap.use_mmap = true;
            cfg_mmap.hybrid_prefill_threshold = 4;

            std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
            std::vector<float> ref_last_logits;
            {
                DoubleBufferedPipeline pipe(cfg_nommap);
                if (pipe.is_mmap_active()) {
                    throw std::runtime_error("Expected mmap OFF when use_mmap=false");
                }
                TelemetryReport rep;
                for (size_t i = 0; i < tokens.size(); ++i) {
                    pipe.run_token_step(tokens[i], static_cast<int32_t>(i), ref_last_logits, rep);
                }
            }
            {
                DoubleBufferedPipeline pipe(cfg_mmap);
                if (!pipe.is_mmap_active() || !pipe.expert_ram_mapped()) {
                    throw std::runtime_error("Expected mmap ON and RAM experts zero-copy mapped");
                }
                std::vector<std::vector<float>> batch_logits;
                TelemetryReport rep;
                pipe.run_token_batch(tokens, 0, batch_logits, rep);
                assert_logits_close(ref_last_logits, batch_logits.back(), 1e-3f, "mmap+hybrid_prefill_vs_nommap");
                if (rep.bytes_transferred_pcie != 0) {
                    throw std::runtime_error("Expected 0 PCIe bytes transferred for RAM-resident experts in hybrid prefill");
                }
            }
            std::cout << "[PASS] Lazy mmap + Hybrid CPU-AVX2 MoE Prefill parity (0 PCIe bytes)\n";
        }

        // 2. Fused attn_qkv.weight parity vs split attn_q/k/v.weight
        {
            PipelineConfig cfg_s;
            cfg_s.model_path = split_path;
            cfg_s.ctx_size = 32;
            PipelineConfig cfg_f = cfg_s;
            cfg_f.model_path = fused_path;

            std::vector<float> ls, lf;
            TelemetryReport rep;
            {
                DoubleBufferedPipeline ps(cfg_s);
                ps.run_token_step(2, 0, ls, rep);
                ps.run_token_step(5, 1, ls, rep);
            }
            {
                DoubleBufferedPipeline pf(cfg_f);
                pf.run_token_step(2, 0, lf, rep);
                pf.run_token_step(5, 1, lf, rep);
            }
            assert_logits_close(ls, lf, 1e-4f, "fused_qkv_vs_split_qkv");
            std::cout << "[PASS] Fused attn_qkv.weight parity vs split Q/K/V\n";
        }

        // 3. Synthetic bailingmoe3 (KDA recurrent + MLA latent attention + MoE + Shared Expert)
        {
            PipelineConfig cfg_b3;
            cfg_b3.model_path = b3_path;
            cfg_b3.ctx_size = 32;
            cfg_b3.use_mmap = true;
            DoubleBufferedPipeline pipe(cfg_b3);
            if (!pipe.index().layers()[0].is_recurrent || !pipe.index().layers()[1].is_mla) {
                throw std::runtime_error("bailingmoe3 layer classification mismatch");
            }
            std::vector<float> logits;
            TelemetryReport rep;
            for (int32_t p = 0; p < 4; ++p) {
                pipe.run_token_step((p + 1) % 32, p, logits, rep);
                for (float v : logits) {
                    if (!std::isfinite(v)) {
                        throw std::runtime_error("bailingmoe3 produced non-finite logit");
                    }
                }
            }
            std::cout << "[PASS] bailingmoe3 (KDA + MLA + MoE + Shared Expert) multi-token forward\n";
        }

        // 4. Verbose AssistantStreamParser state transitions & whitelist check
        {
            AssistantStreamParser parser(std::vector<std::string>{"read_file"}, /*verbose=*/true);
            auto evs = parser.feed("<think>plan</think><tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\"}}</tool_call>");
            auto tail = parser.finish();
            evs.insert(evs.end(), tail.begin(), tail.end());
            if (!parser.has_tool_calls()) {
                throw std::runtime_error("Expected accepted tool call");
            }
            std::cout << "[PASS] Verbose AssistantStreamParser transition & whitelist\n";
        }

        // 5. Multi-slot KV Prefix Snapshot export/import parity + IoUringMadviseQueue zero-FD-leak
        {
            MappedFile mf = MappedFile::open_readonly(split_path);
            IoUringMadviseQueue madv_q(8);
            MadviseRegion reg{const_cast<uint8_t*>(mf.data()), mf.size()};
            madv_q.advise_willneed_batch(std::span<const MadviseRegion>(&reg, 1));

            PipelineConfig cfg;
            cfg.model_path = split_path;
            cfg.ctx_size = 32;
            cfg.kv_offload_mode = KvOffloadMode::Ram;
            DoubleBufferedPipeline pipe(cfg);
            TelemetryReport rep;
            std::vector<float> ref_a, got_a, tmp;

            // Prompt A: [1, 2, 3] -> export snapshot -> compute token 4
            pipe.run_token_step(1, 0, tmp, rep);
            pipe.run_token_step(2, 1, tmp, rep);
            pipe.run_token_step(3, 2, tmp, rep);
            KvSnapshot snap_a = pipe.export_kv_snapshot(3);
            pipe.run_token_step(4, 3, ref_a, rep);

            // Switch to completely different Prompt B: [9, 10, 11]
            pipe.reset_kv_cache();
            pipe.run_token_step(9, 0, tmp, rep);
            pipe.run_token_step(10, 1, tmp, rep);
            pipe.run_token_step(11, 2, tmp, rep);

            // Restore Prompt A snapshot and verify exact logit parity for token 4
            pipe.import_kv_snapshot(snap_a, 3);
            pipe.run_token_step(4, 3, got_a, rep);
            assert_logits_close(ref_a, got_a, 1e-4f, "kv_snapshot_restore_parity");
            std::cout << "[PASS] Multi-slot KV Snapshot restore parity & IoUringMadviseQueue\n";
        }

        // 6. Massive prefill batch (B=64, only_last_logits=true) + GPU/CPU overlap parity
        {
            PipelineConfig cfg;
            cfg.model_path = moe_path;
            cfg.ctx_size = 128;
            cfg.use_mmap = true;
            cfg.experts_preload = ExpertPreloadPolicy::Ram;
            cfg.hybrid_prefill_threshold = 32;
            cfg.prefill_batch_size = 64;

            std::vector<int32_t> tokens(64);
            for (size_t i = 0; i < tokens.size(); ++i) {
                tokens[i] = static_cast<int32_t>((i * 7 + 3) % 32);
            }

            std::vector<float> ref_last;
            {
                PipelineConfig cfg_ref = cfg;
                cfg_ref.hybrid_prefill_threshold = 0;
                DoubleBufferedPipeline p_ref(cfg_ref);
                TelemetryReport rep;
                for (size_t i = 0; i < tokens.size(); ++i) {
                    p_ref.run_token_step(tokens[i], static_cast<int32_t>(i), ref_last, rep);
                }
            }
            {
                DoubleBufferedPipeline p_batch(cfg);
                std::vector<std::vector<float>> batch_logits;
                TelemetryReport rep;
                p_batch.run_token_batch(tokens, 0, batch_logits, rep, /*only_last_logits=*/true);
                if (batch_logits.size() != 1) {
                    throw std::runtime_error("Expected only_last_logits=true to return 1 logit vector");
                }
                assert_logits_close(ref_last, batch_logits[0], 2e-3f, "massive_prefill_b64_parity");
            }
            std::cout << "[PASS] Massive prefill batch (B=64, only_last_logits=true) parity\n";
        }

        // 7. RecurrentState + KV snapshot exact restore parity (enables pinned_slot on KDA/DeltaNet models)
        {
            PipelineConfig cfg_b3;
            cfg_b3.model_path = b3_path;
            cfg_b3.ctx_size = 32;
            cfg_b3.use_mmap = true;
            DoubleBufferedPipeline pipe(cfg_b3);
            TelemetryReport rep;
            std::vector<float> tmp, ref_next, got_next;

            // Prefix [1, 2, 3] -> snapshot KV + RecurrentState -> step token 4
            pipe.run_token_step(1, 0, tmp, rep);
            pipe.run_token_step(2, 1, tmp, rep);
            pipe.run_token_step(3, 2, tmp, rep);
            KvSnapshot snap = pipe.export_kv_snapshot(3);
            if (snap.recurrent_data.empty()) {
                throw std::runtime_error("Expected non-empty recurrent_data in bailingmoe3 snapshot");
            }
            pipe.run_token_step(4, 3, ref_next, rep);

            // Clobber state with unrelated sequence [15, 16, 17]
            pipe.reset_kv_cache();
            pipe.run_token_step(15, 0, tmp, rep);
            pipe.run_token_step(16, 1, tmp, rep);
            pipe.run_token_step(17, 2, tmp, rep);

            // Restore pinned checkpoint [1, 2, 3] and verify exact parity for token 4
            pipe.import_kv_snapshot(snap, 3);
            pipe.run_token_step(4, 3, got_next, rep);
            assert_logits_close(ref_next, got_next, 1e-4f, "recurrent_pinned_snapshot_parity");
            std::cout << "[PASS] RecurrentState + KV pinned snapshot restore parity (bailingmoe3)\n";
        }

        const size_t fds_end = count_open_fds();
        if (fds_end != fds_start) {
            throw std::runtime_error("FD leak detected: before=" + std::to_string(fds_start) +
                                     " after=" + std::to_string(fds_end));
        }
        std::cout << "[PASS] Zero FD leaks (" << fds_start << " -> " << fds_end << ")\n";
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        std::filesystem::remove(moe_path);
        std::filesystem::remove(split_path);
        std::filesystem::remove(fused_path);
        std::filesystem::remove(b3_path);
        return 1;
    }

    std::filesystem::remove(moe_path);
    std::filesystem::remove(split_path);
    std::filesystem::remove(fused_path);
    std::filesystem::remove(b3_path);
    return 0;
}
