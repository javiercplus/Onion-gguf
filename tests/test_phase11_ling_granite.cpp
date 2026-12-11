#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/runtime/pipeline.hpp"

#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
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
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.05f;
}

void test_granite_and_ling_templates() {
    // Granite 3/4 role-tag template
    assert(onion_gguf::parse_chat_template_name("granite") == onion_gguf::ChatTemplateFamily::Granite);
    assert(onion_gguf::detect_chat_template("<|start_of_role|>user<|end_of_role|>{{ msg }}<|end_of_text|>", "")
           == onion_gguf::ChatTemplateFamily::Granite);
    assert(onion_gguf::detect_chat_template("", "granitemoehybrid") == onion_gguf::ChatTemplateFamily::Granite);

    const std::vector<onion_gguf::ChatMessage> msgs = {
        {"system", "Be brief."},
        {"user", "Hi"},
    };
    const std::string g_fmt = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Granite, msgs, true);
    const std::string g_exp =
        "<|start_of_role|>system<|end_of_role|>Be brief.<|end_of_text|>\n"
        "<|start_of_role|>user<|end_of_role|>Hi<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>";
    assert(g_fmt == g_exp);
    (void)g_exp;

    // Ling role-tag template + ChatML auto-detect
    assert(onion_gguf::parse_chat_template_name("ling") == onion_gguf::ChatTemplateFamily::Ling);
    assert(onion_gguf::detect_chat_template("<role>HUMAN</role>{{ msg }}<|role_end|>", "")
           == onion_gguf::ChatTemplateFamily::Ling);
    assert(onion_gguf::detect_chat_template("", "bailingmoe2") == onion_gguf::ChatTemplateFamily::Ling);
    assert(onion_gguf::detect_chat_template("<|im_start|>user\n{{ msg }}<|im_end|>", "bailingmoe2")
           == onion_gguf::ChatTemplateFamily::ChatML);

    const std::string l_fmt = onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Ling, msgs, true);
    const std::string l_exp =
        "<role>SYSTEM</role>Be brief.\ndetailed thinking on<|role_end|>"
        "<role>HUMAN</role>Hi<|role_end|>"
        "<role>ASSISTANT</role>\n<think>";
    assert(l_fmt == l_exp);
    (void)l_exp;

    std::cout << "[PASS] Granite & Ling chat template auto-detection and formatting verified\n";
}

void write_synthetic_ling_gguf(const std::string& path) {
    constexpr int n_layers  = 2;
    constexpr int n_embd    = 64;
    constexpr int n_ff_exp  = 32;
    constexpr int n_head    = 4;
    constexpr int n_head_kv = 2;
    constexpr int head_dim  = 32;
    constexpr int rope_dims = 16;  // partial RoPE
    constexpr int n_vocab   = 128;
    constexpr int n_experts = 8;
    constexpr int top_k     = 2;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "bailingmoe2");
    gguf_set_val_u32(gctx.get(), "bailingmoe2.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.attention.key_length", head_dim);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.attention.value_length", head_dim);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.rope.dimension_count", rope_dims);
    gguf_set_val_f32(gctx.get(), "bailingmoe2.rope.freq_base", 600000.0f);
    gguf_set_val_f32(gctx.get(), "bailingmoe2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_bool(gctx.get(), "bailingmoe2.use_qk_norm", true);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.expert_used_count", top_k);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.expert_shared_count", 1);
    gguf_set_val_u32(gctx.get(), "bailingmoe2.context_length", 128);

    constexpr size_t mem_size = 16ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 700;
    auto add_1d = [&](const std::string& name, int64_t n0, float fixed_val = 0.0f, bool use_fixed = false) {
        ggml_tensor* t = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0; ++i) d[i] = use_fixed ? fixed_val : det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_2d = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0 * n1; ++i) d[i] = det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_3d = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0 * n1 * n2; ++i) d[i] = det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd, 1.0f, true);
    add_2d("output.weight", n_embd, n_vocab);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f, true);
        add_1d(p + "ffn_norm.weight", n_embd, 1.0f, true);
        add_2d(p + "attn_q.weight", n_embd, n_head * head_dim);
        add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
        add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_q_norm.weight", head_dim, 1.0f, true);
        add_1d(p + "attn_k_norm.weight", head_dim, 1.0f, true);
        add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);

        add_2d(p + "ffn_gate_inp.weight", n_embd, n_experts);
        add_1d(p + "exp_probs_b.bias", n_experts);
        add_3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts);
        add_2d(p + "ffn_gate_shexp.weight", n_embd, n_ff_exp);
        add_2d(p + "ffn_up_shexp.weight", n_embd, n_ff_exp);
        add_2d(p + "ffn_down_shexp.weight", n_ff_exp, n_embd);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

void write_synthetic_granite_hybrid_gguf(const std::string& path) {
    constexpr int n_layers   = 2;  // blk.0 = Mamba-2 SSM + MoE; blk.1 = NoPE GQA + MoE
    constexpr int n_embd     = 64;
    constexpr int n_ff_exp   = 32;
    constexpr int n_head     = 4;
    constexpr int n_head_kv  = 2;
    constexpr int head_dim   = 32;
    constexpr int n_vocab    = 128;
    constexpr int n_experts  = 8;
    constexpr int top_k      = 2;

    // Mamba-2 SSM dims (d_state=64 and conv_ch multiple of 128 for CUDA ssm-conv/ssm-scan kernels)
    constexpr int ssm_conv_k = 4;
    constexpr int ssm_state  = 64;
    constexpr int ssm_groups = 2;
    constexpr int ssm_heads  = 4;
    constexpr int ssm_inner  = 128;  // head_dim_ssm = 128 / 4 = 32
    constexpr int conv_ch    = ssm_inner + 2 * ssm_groups * ssm_state;  // 384 (3 * 128)
    constexpr int ssm_in_dim = ssm_inner + conv_ch + ssm_heads;         // 516

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "granitemoehybrid");
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.attention.key_length", head_dim);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.attention.value_length", head_dim);
    gguf_set_val_f32(gctx.get(), "granitemoehybrid.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gctx.get(), "granitemoehybrid.rope.type", "none");
    gguf_set_val_f32(gctx.get(), "granitemoehybrid.embedding_scale", 12.0f);
    gguf_set_val_f32(gctx.get(), "granitemoehybrid.residual_scale", 0.22f);
    gguf_set_val_f32(gctx.get(), "granitemoehybrid.attention.scale", 0.125f);
    gguf_set_val_f32(gctx.get(), "granitemoehybrid.logit_scale", 8.0f);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.ssm.conv_kernel", ssm_conv_k);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.ssm.state_size", ssm_state);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.ssm.group_count", ssm_groups);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.ssm.time_step_rank", ssm_heads);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.ssm.inner_size", ssm_inner);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.expert_used_count", top_k);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.expert_shared_count", 1);
    gguf_set_val_u32(gctx.get(), "granitemoehybrid.context_length", 128);

    constexpr size_t mem_size = 16ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 900;
    auto add_1d = [&](const std::string& name, int64_t n0, float fixed_val = 0.0f, bool use_fixed = false) {
        ggml_tensor* t = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0; ++i) d[i] = use_fixed ? fixed_val : det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_2d = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0 * n1; ++i) d[i] = det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_3d = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0 * n1 * n2; ++i) d[i] = det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd, 1.0f, true);
    add_2d("output.weight", n_embd, n_vocab);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f, true);
        add_1d(p + "ffn_norm.weight", n_embd, 1.0f, true);
        if (l == 0) {
            // Mamba-2 SSM layer
            add_2d(p + "ssm_in.weight", n_embd, ssm_in_dim);
            add_2d(p + "ssm_conv1d.weight", ssm_conv_k, conv_ch);
            add_1d(p + "ssm_conv1d.bias", conv_ch);
            add_1d(p + "ssm_dt.bias", ssm_heads, 0.1f, true);
            add_1d(p + "ssm_a", ssm_heads, -1.0f, true);
            add_1d(p + "ssm_d", ssm_heads, 1.0f, true);
            add_1d(p + "ssm_norm.weight", ssm_inner, 1.0f, true);
            add_2d(p + "ssm_out.weight", ssm_inner, n_embd);
        } else {
            // NoPE GQA Attention layer
            add_2d(p + "attn_q.weight", n_embd, n_head * head_dim);
            add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
            add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
            add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);
        }

        add_2d(p + "ffn_gate_inp.weight", n_embd, n_experts);
        add_3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts);
        add_2d(p + "ffn_gate_shexp.weight", n_embd, n_ff_exp);
        add_2d(p + "ffn_up_shexp.weight", n_embd, n_ff_exp);
        add_2d(p + "ffn_down_shexp.weight", n_ff_exp, n_embd);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

void verify_model_on_backend(const std::string& label, const std::string& path, bool use_gpu, bool expect_recurrent) {
    const size_t fds_before = count_open_fds();
    {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path      = path;
        cfg.ctx_size        = 32;
        cfg.vram_budget_mb  = 512;
        cfg.ram_budget_mb   = 64;
        cfg.use_gpu         = use_gpu;
        cfg.flash_attn      = true;
        cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Auto;

        onion_gguf::DoubleBufferedPipeline pipe(cfg);
        if (expect_recurrent) {
            assert(pipe.recurrent_state_vram_bytes() > 0);
        }

        const int32_t tokens[4] = {2, 9, 21, 37};
        std::vector<std::vector<float>> single_logits(4);
        onion_gguf::TelemetryReport rep{};
        for (int32_t pos = 0; pos < 4; ++pos) {
            pipe.run_token_step(tokens[pos], pos, single_logits[static_cast<size_t>(pos)], rep);
            assert(rep.layers_executed == 2);
            for (float v : single_logits[static_cast<size_t>(pos)]) {
                assert(std::isfinite(v));
                (void)v;
            }
        }

        // Verify reset_kv_cache() + run_token_batch parity
        pipe.reset_kv_cache();
        std::vector<std::vector<float>> batch_logits;
        pipe.run_token_batch(std::span<const int32_t>(tokens, 4), 0, batch_logits, rep);
        assert(batch_logits.size() == 4);

        float max_diff = 0.0f;
        for (size_t b = 0; b < 4; ++b) {
            for (size_t i = 0; i < 128; ++i) {
                max_diff = std::max(max_diff, std::fabs(single_logits[b][i] - batch_logits[b][i]));
            }
        }
        assert(max_diff < 1e-3f);

        std::cout << "[PASS] " << label << " (" << pipe.backend_name()
                  << "): experts_vram=" << pipe.expert_vram_count() << "/" << pipe.expert_total_count()
                  << ", recurrent_vram=" << pipe.recurrent_state_vram_bytes() << "B"
                  << ", batch_parity_max_diff=" << max_diff << "\n";
    }
    const size_t fds_after = count_open_fds();
    assert(fds_after == fds_before);
    (void)fds_before;
    (void)fds_after;
}

void write_synthetic_granite_moe_gguf(const std::string& path) {
    constexpr int n_layers   = 2;
    constexpr int n_embd     = 64;
    constexpr int n_ff_exp   = 32;
    constexpr int n_head     = 4;
    constexpr int n_head_kv  = 2;
    constexpr int head_dim   = 16;
    constexpr int n_vocab    = 128;
    constexpr int n_experts  = 4;
    constexpr int top_k      = 2;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "granitemoe");
    gguf_set_val_u32(gctx.get(), "granitemoe.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "granitemoe.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "granitemoe.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gctx.get(), "granitemoe.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "granitemoe.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx.get(), "granitemoe.attention.key_length", head_dim);
    gguf_set_val_u32(gctx.get(), "granitemoe.attention.value_length", head_dim);
    gguf_set_val_u32(gctx.get(), "granitemoe.rope.dimension_count", head_dim);
    gguf_set_val_f32(gctx.get(), "granitemoe.rope.freq_base", 10000.0f);
    gguf_set_val_f32(gctx.get(), "granitemoe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gctx.get(), "granitemoe.embedding_scale", 12.0f);
    gguf_set_val_f32(gctx.get(), "granitemoe.residual_scale", 0.22f);
    gguf_set_val_f32(gctx.get(), "granitemoe.attention.scale", 0.015625f);
    gguf_set_val_f32(gctx.get(), "granitemoe.logit_scale", 6.0f);
    gguf_set_val_u32(gctx.get(), "granitemoe.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "granitemoe.expert_used_count", top_k);
    gguf_set_val_u32(gctx.get(), "granitemoe.context_length", 128);

    constexpr size_t mem_size = 8ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 1500;
    auto add_1d = [&](const std::string& name, int64_t n0, float fixed_val = 0.0f, bool use_fixed = false) {
        ggml_tensor* t = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0; ++i) d[i] = use_fixed ? fixed_val : det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_2d = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0 * n1; ++i) d[i] = det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_3d = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < n0 * n1 * n2; ++i) d[i] = det_weight(seed, static_cast<size_t>(i));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd, 1.0f, true);
    add_2d("output.weight", n_embd, n_vocab);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f, true);
        add_2d(p + "attn_q.weight", n_embd, n_head * head_dim);
        add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
        add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
        add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);
        add_1d(p + "ffn_norm.weight", n_embd, 1.0f, true);
        add_2d(p + "ffn_gate_inp.weight", n_embd, n_experts);
        add_3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

void verify_granite_moe_batch_parity(const std::string& path, bool try_cuda, size_t hybrid_threshold) {
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.ctx_size = 64;
    cfg.vram_budget_mb = 64;
    cfg.ram_budget_mb = 64;
    cfg.use_gpu = try_cuda;
    cfg.flash_attn = true;
    cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Auto;
    cfg.hybrid_prefill_threshold = hybrid_threshold;

    onion_gguf::DoubleBufferedPipeline pipe(cfg);
    if (try_cuda && std::string_view(pipe.backend_name()) == "CPU") {
        std::cout << "[SKIP] granitemoe N=16 batch parity on CUDA0: no CUDA device\n";
        return;
    }

    constexpr int N = 16;
    const int32_t tokens[N] = {1, 5, 12, 33, 7, 21, 44, 9, 18, 63, 2, 14, 29, 55, 81, 3};
    std::vector<std::vector<float>> single_logits(N);
    onion_gguf::TelemetryReport rep;
    for (int i = 0; i < N; ++i) {
        pipe.run_token_step(tokens[i], i, single_logits[static_cast<size_t>(i)], rep);
        assert(single_logits[static_cast<size_t>(i)].size() == 128);
    }

    pipe.reset_kv_cache();
    std::vector<std::vector<float>> batch_logits;
    pipe.run_token_batch(std::span<const int32_t>(tokens, N), 0, batch_logits, rep, false);
    assert(batch_logits.size() == N);

    float max_diff = 0.0f;
    for (size_t b = 0; b < N; ++b) {
        for (size_t i = 0; i < 128; ++i) {
            max_diff = std::max(max_diff, std::fabs(single_logits[b][i] - batch_logits[b][i]));
        }
    }
    assert(max_diff < 1e-3f);
    std::cout << "[PASS] granitemoe N=16 batch parity (" << pipe.backend_name()
              << ", hybrid_threshold=" << hybrid_threshold
              << "): max_diff=" << max_diff << "\n";
}

}  // namespace

int main() {
    test_granite_and_ling_templates();

    const std::string ling_path = "/tmp/onion_gguf_test_ling.gguf";
    const std::string granite_path = "/tmp/onion_gguf_test_granite_hybrid.gguf";
    const std::string granite_moe_path = "/tmp/onion_gguf_test_granite_moe.gguf";
    write_synthetic_ling_gguf(ling_path);
    write_synthetic_granite_hybrid_gguf(granite_path);
    write_synthetic_granite_moe_gguf(granite_moe_path);

    // Metadata verification
    {
        const auto lidx = onion_gguf::GgufIndex::load(ling_path, 512);
        assert(lidx.hparams().is_bailingmoe());
        assert(lidx.hparams().use_qk_norm);
        assert(lidx.hparams().rope_dimension_count == 16);
        assert(lidx.hparams().n_experts_shared == 1);

        const auto gidx = onion_gguf::GgufIndex::load(granite_path, 512);
        assert(gidx.hparams().is_granite());
        assert(gidx.hparams().is_mamba2_hybrid());
        assert(gidx.hparams().rope_none);
        assert(std::fabs(gidx.hparams().embedding_scale - 12.0f) < 1e-5f);
        assert(std::fabs(gidx.hparams().residual_scale - 0.22f) < 1e-5f);
        assert(std::fabs(gidx.hparams().attention_scale - 0.125f) < 1e-5f);
        assert(std::fabs(gidx.hparams().logit_scale - 8.0f) < 1e-5f);
        assert(gidx.layers()[0].is_recurrent);
        assert(!gidx.layers()[1].is_recurrent);
        assert(onion_gguf::ModelHyperparams::find_arch_descriptor("cohere")->is_cohere);
        assert(onion_gguf::ModelHyperparams::find_arch_descriptor("command-r")->is_cohere);
        assert(onion_gguf::ModelHyperparams::find_arch_descriptor("phi3") != nullptr);
        assert(onion_gguf::ModelHyperparams::find_arch_descriptor("deepseek2") != nullptr);
        assert(onion_gguf::ModelHyperparams::find_arch_descriptor("granitemoe")->is_granite);
        (void)lidx;
        (void)gidx;
        std::cout << "[PASS] Ling (bailingmoe2) & Granite 4.0 Hybrid (granitemoehybrid) metadata verified\n";
    }

    // Forward pass + 3-tier cache + batch parity + FD audit on CPU & CUDA0
    verify_model_on_backend("bailingmoe2 (Ling)", ling_path, false, false);
    verify_model_on_backend("bailingmoe2 (Ling)", ling_path, true, false);
    verify_model_on_backend("granitemoehybrid (Granite 4.0)", granite_path, false, true);
    verify_model_on_backend("granitemoehybrid (Granite 4.0)", granite_path, true, true);
    verify_granite_moe_batch_parity(granite_moe_path, false, 0);
    verify_granite_moe_batch_parity(granite_moe_path, false, 4);
    verify_granite_moe_batch_parity(granite_moe_path, true, 0);
    verify_granite_moe_batch_parity(granite_moe_path, true, 4);

    std::filesystem::remove(ling_path);
    std::filesystem::remove(granite_path);
    std::filesystem::remove(granite_moe_path);
    std::cout << "ALL PHASE 11 LING & GRANITE TESTS PASSED.\n";
    return 0;
}
