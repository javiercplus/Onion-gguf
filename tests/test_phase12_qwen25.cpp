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
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.06f;
}

void write_synthetic_qwen25_dense_gguf(const std::string& path) {
    constexpr int n_layers  = 4;
    constexpr int n_embd    = 64;
    constexpr int n_ff      = 128;
    constexpr int n_head    = 4;
    constexpr int n_head_kv = 2;
    constexpr int head_dim  = 16;
    constexpr int n_vocab   = 128;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    // Intentionally omit qwen2.rope.freq_base to verify 1000000.0 default
    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2");
    gguf_set_val_u32(gctx.get(), "qwen2.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "qwen2.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "qwen2.feed_forward_length", n_ff);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gctx.get(), "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(gctx.get(), "qwen2.context_length", 131072);
    gguf_set_val_str(gctx.get(), "qwen2.rope.scaling.type", "yarn");
    gguf_set_val_f32(gctx.get(), "qwen2.rope.scaling.factor", 4.0f);
    gguf_set_val_u32(gctx.get(), "qwen2.rope.scaling.original_context_length", 32768);

    constexpr size_t mem_size = 16ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 1100;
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

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd, 1.0f, true);
    add_2d("output.weight", n_embd, n_vocab);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f, true);
        add_1d(p + "ffn_norm.weight", n_embd, 1.0f, true);
        add_2d(p + "attn_q.weight", n_embd, n_head * head_dim);
        add_1d(p + "attn_q.bias", n_head * head_dim);
        add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_k.bias", n_head_kv * head_dim);
        add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_v.bias", n_head_kv * head_dim);
        add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);
        add_2d(p + "ffn_gate.weight", n_embd, n_ff);
        add_2d(p + "ffn_up.weight", n_embd, n_ff);
        add_2d(p + "ffn_down.weight", n_ff, n_embd);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

void write_synthetic_qwen2moe_gguf(const std::string& path) {
    constexpr int n_layers  = 2;
    constexpr int n_embd    = 64;
    constexpr int n_ff_exp  = 32;
    constexpr int n_head    = 4;
    constexpr int n_head_kv = 2;
    constexpr int head_dim  = 16;
    constexpr int n_vocab   = 128;
    constexpr int n_experts = 8;
    constexpr int top_k     = 2;

    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2moe");
    gguf_set_val_u32(gctx.get(), "qwen2moe.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "qwen2moe.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gctx.get(), "qwen2moe.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "qwen2moe.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gctx.get(), "qwen2moe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_used_count", top_k);
    gguf_set_val_u32(gctx.get(), "qwen2moe.context_length", 128);

    constexpr size_t mem_size = 16ULL * 1024ULL * 1024ULL;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> wctx(
        ggml_init({mem_size, nullptr, false}), &ggml_free);
    assert(wctx != nullptr);

    int seed = 1300;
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
        add_1d(p + "attn_q.bias", n_head * head_dim);
        add_2d(p + "attn_k.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_k.bias", n_head_kv * head_dim);
        add_2d(p + "attn_v.weight", n_embd, n_head_kv * head_dim);
        add_1d(p + "attn_v.bias", n_head_kv * head_dim);
        add_2d(p + "attn_output.weight", n_head * head_dim, n_embd);

        add_2d(p + "ffn_gate_inp.weight", n_embd, n_experts);
        add_3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_experts);
        add_3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts);
        add_2d(p + "ffn_gate_shexp.weight", n_embd, n_ff_exp);
        add_2d(p + "ffn_up_shexp.weight", n_embd, n_ff_exp);
        add_2d(p + "ffn_down_shexp.weight", n_ff_exp, n_embd);
        add_1d(p + "ffn_gate_inp_shexp.weight", n_embd);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok);
    (void)ok;
}

}  // namespace

int main() {
    const std::string dense_path = "/tmp/onion_gguf_test_qwen25_dense.gguf";
    const std::string moe_path   = "/tmp/onion_gguf_test_qwen2moe.gguf";
    write_synthetic_qwen25_dense_gguf(dense_path);
    write_synthetic_qwen2moe_gguf(moe_path);

    // 1. Metadata verification (qwen2 default rope_freq_base=1e6 + YaRN)
    {
        const auto idx = onion_gguf::GgufIndex::load(dense_path, 512);
        assert(idx.hparams().is_qwen2());
        assert(std::fabs(idx.hparams().rope_freq_base - 1000000.0f) < 1e-2f);
        assert(idx.hparams().rope_scaling_type == "yarn");
        assert(std::fabs(idx.hparams().rope_scaling_factor - 4.0f) < 1e-5f);
        assert(idx.hparams().rope_orig_ctx == 32768);
        (void)idx;
        std::cout << "[PASS] Qwen2.5 metadata (rope_freq_base=1e6 default + YaRN) verified\n";
    }

    // 2. Dense 3-tier layer spill parity on CUDA0: VRAM vs Pinned RAM vs io_uring Disk
    {
        const size_t fds_before = count_open_fds();
        std::vector<float> l_vram, l_ram, l_disk;
        {
            onion_gguf::PipelineConfig cfg_vram;
            cfg_vram.model_path     = dense_path;
            cfg_vram.ctx_size       = 32;
            cfg_vram.vram_budget_mb = 512;
            cfg_vram.ram_budget_mb  = 0;
            cfg_vram.weights_tier   = onion_gguf::TierPolicy::Auto;
            cfg_vram.use_gpu        = true;

            onion_gguf::PipelineConfig cfg_ram = cfg_vram;
            cfg_ram.weights_tier  = onion_gguf::TierPolicy::Ram;
            cfg_ram.ram_budget_mb = 64;

            onion_gguf::PipelineConfig cfg_disk = cfg_vram;
            cfg_disk.weights_tier  = onion_gguf::TierPolicy::Disk;
            cfg_disk.ram_budget_mb = 0;

            onion_gguf::DoubleBufferedPipeline p_vram(cfg_vram);
            onion_gguf::DoubleBufferedPipeline p_ram(cfg_ram);
            onion_gguf::DoubleBufferedPipeline p_disk(cfg_disk);

            assert(p_vram.pinned_layers() == 4 && p_vram.ram_layers() == 0);
            assert(p_ram.pinned_layers() == 0 && p_ram.ram_layers() == 4);
            assert(p_disk.pinned_layers() == 0 && p_disk.ram_layers() == 0);

            onion_gguf::TelemetryReport r_vram{}, r_ram{}, r_disk{};
            for (int32_t pos = 0; pos < 3; ++pos) {
                p_vram.run_token_step(5 + pos, pos, l_vram, r_vram);
                p_ram.run_token_step(5 + pos, pos, l_ram, r_ram);
                p_disk.run_token_step(5 + pos, pos, l_disk, r_disk);
            }
            assert(r_vram.bytes_read_nvme == 0);
            assert(r_ram.bytes_read_nvme == 0 && r_ram.bytes_transferred_pcie > 0);
            assert(r_disk.bytes_read_nvme > 0);

            float max_diff_ram = 0.0f;
            float max_diff_disk = 0.0f;
            for (size_t i = 0; i < l_vram.size(); ++i) {
                assert(std::isfinite(l_vram[i]));
                max_diff_ram  = std::max(max_diff_ram, std::fabs(l_vram[i] - l_ram[i]));
                max_diff_disk = std::max(max_diff_disk, std::fabs(l_vram[i] - l_disk[i]));
            }
            assert(max_diff_ram < 1e-4f);
            assert(max_diff_disk < 1e-4f);
            std::cout << "[PASS] Qwen2.5 dense 3-tier spill (" << p_vram.backend_name()
                      << "): VRAM(4) vs RAM(4) diff=" << max_diff_ram
                      << ", Disk(4) diff=" << max_diff_disk << "\n";
        }
        const size_t fds_after = count_open_fds();
        assert(fds_after == fds_before);
        (void)fds_before;
        (void)fds_after;
    }

    // 3. Qwen2.5-MoE (qwen2moe) with QKV biases + gated shared expert on CUDA0
    {
        const size_t fds_before = count_open_fds();
        {
            onion_gguf::PipelineConfig cfg;
            cfg.model_path     = moe_path;
            cfg.ctx_size       = 32;
            cfg.vram_budget_mb = 512;
            cfg.ram_budget_mb  = 64;
            cfg.use_gpu        = true;
            onion_gguf::DoubleBufferedPipeline pipe(cfg);
            std::vector<float> logits;
            onion_gguf::TelemetryReport rep{};
            for (int32_t pos = 0; pos < 3; ++pos) {
                pipe.run_token_step(7 + pos, pos, logits, rep);
                for (float v : logits) {
                    assert(std::isfinite(v));
                    (void)v;
                }
            }
            std::cout << "[PASS] qwen2moe QKV-bias + gated shared expert (" << pipe.backend_name() << ") verified\n";
        }
        const size_t fds_after = count_open_fds();
        assert(fds_after == fds_before);
        (void)fds_before;
        (void)fds_after;
    }

    std::filesystem::remove(dense_path);
    std::filesystem::remove(moe_path);
    std::cout << "ALL PHASE 12 QWEN2.5 TESTS PASSED.\n";
    return 0;
}
