#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/runtime/pipeline.hpp"

#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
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

float det_weight(int seed, size_t idx) {
    const uint32_t x = static_cast<uint32_t>(seed * 2654435761u ^ static_cast<uint32_t>(idx * 40503u));
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.08f;
}

void test_harmony_chat_template() {
    assert(onion_gguf::parse_chat_template_name("harmony") == onion_gguf::ChatTemplateFamily::Harmony);
    assert(onion_gguf::parse_chat_template_name("gpt-oss") == onion_gguf::ChatTemplateFamily::Harmony);
    assert(std::string(onion_gguf::chat_template_name(onion_gguf::ChatTemplateFamily::Harmony)) == "harmony");

    const auto from_tmpl = onion_gguf::detect_chat_template(
        "{{ '<|start|>' + message['role'] + '<|channel|>final<|message|>' }}", "llama");
    assert(from_tmpl == onion_gguf::ChatTemplateFamily::Harmony);
    (void)from_tmpl;

    const auto from_arch = onion_gguf::detect_chat_template("", "gpt-oss");
    assert(from_arch == onion_gguf::ChatTemplateFamily::Harmony);
    (void)from_arch;

    const std::vector<onion_gguf::ChatMessage> msgs = {
        {"system", "You are concise."},
        {"user", "Hello"},
    };
    const std::string formatted = onion_gguf::format_chat_messages(
        onion_gguf::ChatTemplateFamily::Harmony, msgs, true);
    const std::string expected =
        "<|start|>system<|message|>You are concise.<|end|>"
        "<|start|>user<|message|>Hello<|end|>"
        "<|start|>assistant<|channel|>final<|message|>";
    assert(formatted == expected);
    (void)expected;
    std::cout << "[PASS] Harmony chat template auto-detection & formatting verified\n";
}

void write_synthetic_gpt_oss_gguf(const std::string& path) {
    constexpr int n_layers   = 4;
    constexpr int n_embd     = 64;
    constexpr int n_ff_exp   = 64;   // multiple of 32 for GGML_TYPE_MXFP4
    constexpr int n_head     = 4;
    constexpr int n_head_kv  = 2;
    constexpr int head_dim   = 32;
    constexpr int n_vocab    = 128;
    constexpr int n_experts  = 8;
    constexpr int top_k      = 2;
    constexpr int swa_window = 2;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "gpt-oss");
    gguf_set_val_u32(gctx.get(), "gpt-oss.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "gpt-oss.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "gpt-oss.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gctx.get(), "gpt-oss.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "gpt-oss.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx.get(), "gpt-oss.attention.key_length", head_dim);
    gguf_set_val_u32(gctx.get(), "gpt-oss.attention.value_length", head_dim);
    gguf_set_val_u32(gctx.get(), "gpt-oss.attention.sliding_window", swa_window);
    gguf_set_val_f32(gctx.get(), "gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gctx.get(), "gpt-oss.rope.freq_base", 150000.0f);
    gguf_set_val_str(gctx.get(), "gpt-oss.rope.scaling.type", "yarn");
    gguf_set_val_f32(gctx.get(), "gpt-oss.rope.scaling.factor", 4.0f);
    gguf_set_val_u32(gctx.get(), "gpt-oss.rope.scaling.original_context_length", 4096);
    gguf_set_val_u32(gctx.get(), "gpt-oss.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "gpt-oss.expert_used_count", top_k);
    gguf_set_val_u32(gctx.get(), "gpt-oss.context_length", 128);
    gguf_set_val_str(gctx.get(), "tokenizer.chat_template",
                     "<|start|>user<|message|>{{ msg }}<|end|><|start|>assistant<|channel|>final<|message|>");

    constexpr size_t mem_size = 32ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 500;
    auto add_1d = [&](const std::string& name, int64_t n0, float fixed_val = 0.0f, bool use_fixed = false) {
        ggml_tensor* t = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0; ++i) {
            d[i] = use_fixed ? fixed_val : det_weight(seed, static_cast<size_t>(i));
        }
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    auto add_2d = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        const int64_t total = n0 * n1;
        for (int64_t i = 0; i < total; ++i) {
            d[i] = det_weight(seed, static_cast<size_t>(i));
        }
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    auto add_3d_mxfp4 = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_MXFP4, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        const int64_t n_rows = n1 * n2;
        std::vector<float> f32_src(static_cast<size_t>(n0 * n_rows));
        for (size_t i = 0; i < f32_src.size(); ++i) {
            f32_src[i] = det_weight(seed, i);
        }
        ++seed;
        const size_t qbytes = ggml_quantize_chunk(GGML_TYPE_MXFP4, f32_src.data(), t->data, 0, n_rows, n0, nullptr);
        assert(qbytes == ggml_nbytes(t));
        (void)qbytes;
        gguf_add_tensor(gctx.get(), t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd, 1.0f, true);
    add_2d("output.weight", n_embd, n_vocab);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f, true);
        add_1d(p + "post_attention_norm.weight", n_embd, 1.0f, true);

        add_2d(p + "attn_q.weight", n_embd, n_head * head_dim);
        add_1d(p + "attn_q.bias", n_head * head_dim);
        add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_k.bias", n_head_kv * head_dim);
        add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_v.bias", n_head_kv * head_dim);
        add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);
        add_1d(p + "attn_output.bias", n_embd);
        add_1d(p + "attn_sinks.weight", n_head, 0.25f, true);

        add_2d(p + "ffn_gate_inp.weight", n_embd, n_experts);
        add_1d(p + "ffn_gate_inp.bias", n_experts);

        // MXFP4 quantized packed experts + per-expert F32 biases
        add_3d_mxfp4(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts);
        add_2d(p + "ffn_gate_exps.bias", n_ff_exp, n_experts);
        add_3d_mxfp4(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_experts);
        add_2d(p + "ffn_up_exps.bias", n_ff_exp, n_experts);
        add_3d_mxfp4(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts);
        add_2d(p + "ffn_down_exps.bias", n_embd, n_experts);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

void run_gpt_oss_backend_test(const std::string& model_path, bool use_gpu) {
    const size_t fds_before = count_open_fds();
    {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path      = model_path;
        cfg.ctx_size        = 32;
        cfg.vram_budget_mb  = 512;
        cfg.ram_budget_mb   = 64;
        cfg.use_gpu         = use_gpu;
        cfg.flash_attn      = true;
        cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Auto;

        onion_gguf::DoubleBufferedPipeline pipe(cfg);
        assert(pipe.index().hparams().is_gpt_oss());
        assert(pipe.expert_total_count() == 32);

        const int32_t tokens[5] = {3, 11, 29, 7, 42};
        std::vector<std::vector<float>> single_logits(5);
        onion_gguf::TelemetryReport rep{};

        // Run 5 tokens (exceeding sliding_window=2 to exercise SWA window slicing + Attention Sinks)
        for (int32_t pos = 0; pos < 5; ++pos) {
            pipe.run_token_step(tokens[pos], pos, single_logits[static_cast<size_t>(pos)], rep);
            assert(rep.layers_executed == 4);
            assert(single_logits[static_cast<size_t>(pos)].size() == 128);
            for (float v : single_logits[static_cast<size_t>(pos)]) {
                assert(std::isfinite(v));
                (void)v;
            }
        }

        // Reset KV cache and verify run_token_batch matches single-token execution
        pipe.reset_kv_cache();
        std::vector<std::vector<float>> batch_logits;
        pipe.run_token_batch(std::span<const int32_t>(tokens, 5), 0, batch_logits, rep);
        assert(batch_logits.size() == 5);

        float max_diff = 0.0f;
        for (size_t b = 0; b < 5; ++b) {
            for (size_t i = 0; i < 128; ++i) {
                max_diff = std::max(max_diff, std::fabs(single_logits[b][i] - batch_logits[b][i]));
            }
        }
        assert(max_diff < 1e-3f);

        std::cout << "[PASS] gpt-oss MXFP4 (" << pipe.backend_name()
                  << "): FlashAttn=" << (pipe.is_flash_attn_active() ? "ON" : "OFF")
                  << ", experts_vram=" << pipe.expert_vram_count() << "/" << pipe.expert_total_count()
                  << ", batch_parity_max_diff=" << max_diff << "\n";
    }
    const size_t fds_after = count_open_fds();
    assert(fds_after == fds_before);
    (void)fds_before;
    (void)fds_after;
}

}  // namespace

int main() {
    test_harmony_chat_template();

    const std::string model_path = "/tmp/onion_gguf_test_gpt_oss.gguf";
    write_synthetic_gpt_oss_gguf(model_path);

    // 1. Metadata, alternating SWA & MXFP4 slice sizing verification
    {
        const auto idx = onion_gguf::GgufIndex::load(model_path, 512);
        const auto& hp = idx.hparams();
        assert(hp.is_gpt_oss());
        assert(hp.sliding_window == 2);
        assert(hp.rope_scaling_type == "yarn");
        assert(std::fabs(hp.rope_scaling_factor - 4.0f) < 1e-5f);
        assert(hp.rope_orig_ctx == 4096);
        assert(idx.layers().size() == 4);
        assert(idx.layers()[0].is_swa);
        assert(!idx.layers()[1].is_swa);
        assert(idx.layers()[2].is_swa);
        assert(!idx.layers()[3].is_swa);
        assert(idx.layers()[0].moe.gate_exps.type == GGML_TYPE_MXFP4);
        const auto s0 = idx.layers()[0].moe.slice_for_expert(idx.layers()[0].moe.gate_exps, 3, "exp.3.gate");
        assert(s0.raw_size == ggml_row_size(GGML_TYPE_MXFP4, 64) * 64);
        (void)hp;
        (void)s0;
        std::cout << "[PASS] gpt-oss GGUF metadata, YaRN RoPE, alternating SWA & MXFP4 sizing verified\n";
    }

    // 2. CPU forward pass + MXFP4 + SWA + Attention Sinks + batch parity + FD audit
    run_gpt_oss_backend_test(model_path, false);

    // 3. GPU (CUDA/Vulkan) forward pass + MXFP4 + SWA + Attention Sinks + batch parity + FD audit
    run_gpt_oss_backend_test(model_path, true);

    std::filesystem::remove(model_path);
    std::cout << "ALL PHASE 10 GPT-OSS TESTS PASSED.\n";
    return 0;
}
