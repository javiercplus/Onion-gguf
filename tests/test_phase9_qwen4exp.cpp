#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/runtime/pipeline.hpp"

#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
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
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.04f;
}

void write_synthetic_qwen4exp_gguf(const std::string& path) {
    constexpr int n_active_layers = 4;  // blk.0,1,2 recurrent; blk.3 full-attn
    constexpr int n_total_layers  = 5;  // blk.4 is nextn (skipped)
    constexpr int n_embd          = 64;
    constexpr int n_vocab         = 128;
    constexpr int hc_count        = 4;
    constexpr int hc_low_rank     = 16;
    constexpr int hc_width        = n_embd * hc_count;  // 256

    // SSM Gated-DeltaNet dims
    constexpr int ssm_conv_k      = 4;
    constexpr int ssm_state_sz    = 16;
    constexpr int ssm_groups      = 2;   // H_k = 2 -> q_dim = k_dim = 32
    constexpr int ssm_dt_rank     = 4;   // H_v = 4 -> v_dim = 64
    constexpr int ssm_inner       = 64;  // S_v * H_v = 64
    constexpr int conv_channels   = 2 * ssm_groups * ssm_state_sz + ssm_inner;  // 128

    // Full-attention dims (gated Q: 2 * n_head * head_dim)
    constexpr int n_head          = 4;
    constexpr int n_head_kv       = 2;
    constexpr int head_dim        = 32;
    constexpr int rope_dims       = 16;

    // MoE + shared expert dims
    constexpr int n_experts       = 8;
    constexpr int top_k           = 2;
    constexpr int exp_ff          = 32;

    // PLE (Per-Layer n-gram Embedding) dims on blk.1
    constexpr int ple_ngram       = 3;   // bigrams + trigrams -> 2 grams
    constexpr int ple_per_gram    = 2;   // 2 heads/gram -> 4 total PLE heads
    constexpr int ple_n_heads     = (ple_ngram - 1) * ple_per_gram;  // 4
    constexpr int ple_head_dim    = 16;  // 4 * 16 = 64 == n_embd
    constexpr int ple_conv_k      = 4;
    constexpr int ple_table_rows  = 256;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen4exp");
    gguf_set_val_u32(gctx.get(), "qwen4exp.block_count", n_total_layers);
    gguf_set_val_u32(gctx.get(), "qwen4exp.nextn_predict_layers", 1);
    gguf_set_val_u32(gctx.get(), "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "qwen4exp.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx.get(), "qwen4exp.attention.key_length", head_dim);
    gguf_set_val_u32(gctx.get(), "qwen4exp.attention.value_length", head_dim);
    gguf_set_val_u32(gctx.get(), "qwen4exp.rope.dimension_count", rope_dims);
    gguf_set_val_f32(gctx.get(), "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gctx.get(), "qwen4exp.rope.freq_base", 1000000.0f);
    gguf_set_val_u32(gctx.get(), "qwen4exp.full_attention_interval", 4);
    gguf_set_val_u32(gctx.get(), "qwen4exp.hyper_connection.count", hc_count);
    gguf_set_val_u32(gctx.get(), "qwen4exp.hyper_connection.low_rank", hc_low_rank);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ssm.conv_kernel", ssm_conv_k);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ssm.state_size", ssm_state_sz);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ssm.group_count", ssm_groups);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ssm.time_step_rank", ssm_dt_rank);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ssm.inner_size", ssm_inner);
    gguf_set_val_u32(gctx.get(), "qwen4exp.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "qwen4exp.expert_used_count", top_k);
    gguf_set_val_u32(gctx.get(), "qwen4exp.expert_feed_forward_length", exp_ff);
    gguf_set_val_u32(gctx.get(), "qwen4exp.expert_shared_feed_forward_length", exp_ff);
    gguf_set_val_u32(gctx.get(), "qwen4exp.context_length", 128);

    const bool rec_flags[n_total_layers] = {true, true, true, false, false};
    gguf_set_arr_data(gctx.get(), "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, rec_flags, n_total_layers);

    // PLE metadata on blk.1
    gguf_set_val_u32(gctx.get(), "qwen4exp.ple.ngram_size", ple_ngram);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ple.heads_per_ngram", ple_per_gram);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ple.conv_kernel", ple_conv_k);
    gguf_set_val_u32(gctx.get(), "qwen4exp.ple.eos_token_id", 0);
    gguf_set_val_u32(gctx.get(), "qwen4exp.embedding_length_per_layer_input", ple_head_dim);
    const uint32_t ple_layers[1] = {1};
    gguf_set_arr_data(gctx.get(), "qwen4exp.ple.layers", GGUF_TYPE_UINT32, ple_layers, 1);
    const uint64_t ple_mults[ple_ngram] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    gguf_set_arr_data(gctx.get(), "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, ple_mults, ple_ngram);
    const uint64_t ple_offsets[ple_n_heads] = {0, 64, 128, 192};
    const uint64_t ple_vocabs[ple_n_heads]  = {64, 64, 64, 64};
    gguf_set_arr_data(gctx.get(), "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, ple_offsets, ple_n_heads);
    gguf_set_arr_data(gctx.get(), "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, ple_vocabs, ple_n_heads);

    constexpr size_t mem_size = 32ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 100;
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

    auto add_3d = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        float* d = static_cast<float*>(t->data);
        const int64_t total = n0 * n1 * n2;
        for (int64_t i = 0; i < total; ++i) {
            d[i] = det_weight(seed, static_cast<size_t>(i));
        }
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    // Non-block resident tensors + auxiliary PLE table (kept off VRAM/RAM, read on-demand via io_uring)
    add_2d("token_embd.weight", n_embd, n_vocab);
    add_2d("output.weight", n_embd, n_vocab);
    add_1d("output_hc_norm.weight", hc_width, 1.0f, true);
    add_2d("output_hc_down.weight", hc_width, hc_low_rank);
    add_2d("output_hc_up.weight", hc_low_rank, hc_width);
    add_2d("per_layer_token_embd.weight", ple_head_dim, ple_table_rows);

    for (int l = 0; l < n_active_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        // Hyper-Connections
        add_1d(p + "hc_attn_norm.weight", hc_width, 1.0f, true);
        add_2d(p + "hc_attn_down_inject.weight", hc_width, hc_low_rank + hc_count);
        add_2d(p + "hc_attn_up.weight", hc_low_rank, hc_width);
        add_1d(p + "hc_ffn_norm.weight", hc_width, 1.0f, true);
        add_2d(p + "hc_ffn_down_inject.weight", hc_width, hc_low_rank + hc_count);
        add_2d(p + "hc_ffn_up.weight", hc_low_rank, hc_width);

        if (rec_flags[l]) {
            // Recurrent Gated-DeltaNet SSM
            add_2d(p + "attn_qkv_gate.weight", n_embd, conv_channels + ssm_inner);
            add_2d(p + "ssm_conv1d.weight", ssm_conv_k, conv_channels);
            add_2d(p + "ssm_beta_alpha.weight", n_embd, 2 * ssm_dt_rank);
            add_1d(p + "ssm_a", ssm_dt_rank, -1.0f, true);
            add_1d(p + "ssm_dt.bias", ssm_dt_rank, 0.1f, true);
            add_1d(p + "ssm_norm.weight", ssm_state_sz, 1.0f, true);
            add_2d(p + "ssm_out.weight", ssm_inner, n_embd);
        } else {
            // Gated Full-Attention
            add_2d(p + "attn_q.weight", n_embd, 2 * n_head * head_dim);
            add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
            add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
            add_1d(p + "attn_q_norm.weight", head_dim, 1.0f, true);
            add_1d(p + "attn_k_norm.weight", head_dim, 1.0f, true);
            add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);
        }

        if (l == 1) {
            // Per-Layer n-gram Embedding (PLE) tensors on blk.1
            add_2d(p + "ple_key.weight", ple_n_heads * ple_head_dim, hc_width);
            add_2d(p + "ple_value.weight", ple_n_heads * ple_head_dim, n_embd);
            add_1d(p + "ple_norm_key.weight", hc_width, 1.0f, true);
            add_1d(p + "ple_norm_query.weight", hc_width, 1.0f, true);
            add_1d(p + "ple_norm_conv.weight", hc_width, 1.0f, true);
            add_2d(p + "ple_conv1d.weight", ple_conv_k, hc_width);
        }

        // MoE router + packed experts + shared expert
        add_2d(p + "ffn_gate_inp.weight", n_embd, n_experts);
        add_3d(p + "ffn_gate_exps.weight", n_embd, exp_ff, n_experts);
        add_3d(p + "ffn_up_exps.weight", n_embd, exp_ff, n_experts);
        add_3d(p + "ffn_down_exps.weight", exp_ff, n_embd, n_experts);
        add_2d(p + "ffn_gate_shexp.weight", n_embd, exp_ff);
        add_2d(p + "ffn_up_shexp.weight", n_embd, exp_ff);
        add_2d(p + "ffn_down_shexp.weight", exp_ff, n_embd);
        add_1d(p + "ffn_gate_inp_shexp.weight", n_embd);
    }

    // Add a dummy nextn MTP tensor on blk.4 to verify it is parsed & skipped cleanly
    add_1d("blk.4.nextn.eh_proj.weight", n_embd);

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

void run_qwen4exp_backend_test(const std::string& model_path, bool use_gpu) {
    const size_t fds_before = count_open_fds();
    {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path      = model_path;
        cfg.ctx_size        = 32;
        cfg.vram_budget_mb  = 512;
        cfg.ram_budget_mb   = 0;
        cfg.use_gpu         = use_gpu;
        cfg.flash_attn      = true;
        cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Auto;

        onion_gguf::DoubleBufferedPipeline pipe(cfg);
        assert(pipe.index().hparams().is_qwen4exp());
        assert(pipe.index().hparams().active_layer_count() == 4);
        assert(pipe.recurrent_state_vram_bytes() > 0);

        const int32_t tokens[4] = {1, 5, 17, 42};
        std::vector<float> logits_pass1;
        onion_gguf::TelemetryReport rep{};

        for (int32_t pos = 0; pos < 4; ++pos) {
            pipe.run_token_step(tokens[pos], pos, logits_pass1, rep);
            assert(rep.layers_executed == 4);
            assert(logits_pass1.size() == 128);
            for (float v : logits_pass1) {
                assert(std::isfinite(v));
                (void)v;
            }
        }

        // Reset KV + recurrent state and verify exact determinism
        pipe.reset_kv_cache();
        std::vector<float> logits_pass2;
        for (int32_t pos = 0; pos < 4; ++pos) {
            pipe.run_token_step(tokens[pos], pos, logits_pass2, rep);
        }

        float max_diff = 0.0f;
        for (size_t i = 0; i < logits_pass1.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(logits_pass1[i] - logits_pass2[i]));
        }
        assert(max_diff < 1e-4f);

        std::cout << "[PASS] qwen4exp (" << pipe.backend_name()
                  << "): active_layers=4, recurrent_vram=" << pipe.recurrent_state_vram_bytes()
                  << "B, reset_max_diff=" << max_diff << "\n";
    }
    const size_t fds_after = count_open_fds();
    assert(fds_after == fds_before);
    (void)fds_before;
    (void)fds_after;
}

}  // namespace

int main() {
    const std::string model_path = "/tmp/onion_gguf_test_qwen4exp.gguf";
    write_synthetic_qwen4exp_gguf(model_path);

    // 1. Metadata & layout verification
    {
        const auto idx = onion_gguf::GgufIndex::load(model_path, 512);
        const auto& hp = idx.hparams();
        (void)hp;
        assert(hp.is_qwen4exp());
        assert(hp.n_layers == 5);
        assert(hp.nextn_predict_layers == 1);
        assert(hp.active_layer_count() == 4);
        assert(hp.hc_count == 4);
        assert(hp.hc_low_rank == 16);
        assert(hp.ssm_conv_kernel == 4);
        assert(hp.ssm_state_size == 16);
        assert(hp.ssm_group_count == 2);
        assert(hp.ssm_time_step_rank == 4);
        assert(hp.ssm_inner_size == 64);
        assert(idx.layers().size() == 5);
        assert(idx.layers()[0].is_recurrent && !idx.layers()[0].is_nextn && !idx.layers()[0].is_ple);
        assert(idx.layers()[1].is_recurrent && !idx.layers()[1].is_nextn && idx.layers()[1].is_ple);
        assert(idx.layers()[2].is_recurrent && !idx.layers()[2].is_nextn && !idx.layers()[2].is_ple);
        assert(!idx.layers()[3].is_recurrent && !idx.layers()[3].is_nextn && !idx.layers()[3].is_ple);
        assert(idx.layers()[4].is_nextn);
        assert(hp.has_ple());
        assert(hp.ple_n_heads() == 4);
        assert(idx.find_auxiliary_tensor("per_layer_token_embd.weight") != nullptr);
        std::cout << "[PASS] qwen4exp GGUF metadata, PLE table indexing & hybrid layer parsing verified\n";
    }

    // 2. CPU forward pass + recurrent state reset + FD leak audit
    run_qwen4exp_backend_test(model_path, false);

    // 3. GPU (CUDA/Vulkan) forward pass + recurrent state reset + FD leak audit
    run_qwen4exp_backend_test(model_path, true);

    std::filesystem::remove(model_path);
    std::cout << "ALL PHASE 9 QWEN4EXP TESTS PASSED.\n";
    return 0;
}
