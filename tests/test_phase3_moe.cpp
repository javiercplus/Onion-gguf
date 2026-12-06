#include "gguf_stream/gguf_parser.hpp"
#include "gguf_stream/pipeline.hpp"
#include "gguf_stream/raii.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <string>
#include <vector>

namespace {

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

float deterministic_weight(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

void add_f32_tensor_2d(ggml_context* ctx,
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

    float* data = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1);
    for (size_t i = 0; i < n; ++i) {
        data[i] = is_norm ? 1.0f : deterministic_weight(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void add_f32_tensor_3d(ggml_context* ctx,
                       gguf_context* gctx,
                       const std::string& name,
                       int64_t ne0,
                       int64_t ne1,
                       int64_t ne2,
                       int seed) {
    ggml_tensor* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    float* data = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1 * ne2);
    for (size_t i = 0; i < n; ++i) {
        data[i] = deterministic_weight(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void write_synthetic_qwen_moe_gguf(const std::string& path,
                                   int n_layers,
                                   int n_embd,
                                   int n_ff_exp,
                                   int n_experts,
                                   int n_experts_used,
                                   int n_vocab) {
    // 3 global + per layer (6 dense/norm + 1 router + 3 packed expert 3D tensors)
    const size_t n_tensors = 3 + static_cast<size_t>(n_layers) * 10;
    const size_t data_bytes =
        (static_cast<size_t>(n_vocab) * n_embd * 2 + n_embd +
         static_cast<size_t>(n_layers) *
             (2 * n_embd + 4 * n_embd * n_embd + n_embd * n_experts +
              3ULL * static_cast<size_t>(n_embd) * n_ff_exp * n_experts)) *
        sizeof(float);

    ggml_init_params params{
        /*.mem_size   =*/ ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx(ggml_init(params));
    assert(ctx != nullptr);

    gguf_context_ptr gctx(gguf_init_empty());
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2moe");
    gguf_set_val_u32(gctx.get(), "qwen2moe.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gctx.get(), "qwen2moe.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gctx.get(), "qwen2moe.feed_forward_length", static_cast<uint32_t>(n_ff_exp));
    gguf_set_val_u32(gctx.get(), "qwen2moe.attention.head_count", 4);
    gguf_set_val_u32(gctx.get(), "qwen2moe.attention.head_count_kv", 4);
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_count", static_cast<uint32_t>(n_experts));
    gguf_set_val_u32(gctx.get(), "qwen2moe.expert_used_count", static_cast<uint32_t>(n_experts_used));
    gguf_set_val_f32(gctx.get(), "qwen2moe.attention.layer_norm_rms_epsilon", 1e-5f);

    add_f32_tensor_2d(ctx.get(), gctx.get(), "token_embd.weight", n_embd, n_vocab, 1);
    add_f32_tensor_2d(ctx.get(), gctx.get(), "output_norm.weight", n_embd, 1, 2, true);
    add_f32_tensor_2d(ctx.get(), gctx.get(), "output.weight", n_embd, n_vocab, 3);

    int seed = 200;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_q.weight", n_embd, n_embd, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_k.weight", n_embd, n_embd, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_v.weight", n_embd, n_embd, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_output.weight", n_embd, n_embd, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "ffn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", n_embd, n_experts, seed++);

        add_f32_tensor_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts, seed++);
        add_f32_tensor_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight",   n_embd, n_ff_exp, n_experts, seed++);
        add_f32_tensor_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts, seed++);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok && "gguf_write_to_file failed");
}

size_t count_open_fds() {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}

void test_moe_index(const std::string& path, int n_layers, int n_experts, int top_k) {
    const auto idx = gguf_stream::GgufIndex::load(path, 32);
    assert(idx.hparams().arch == "qwen2moe");
    assert(idx.hparams().n_experts == n_experts);
    assert(idx.hparams().n_experts_used == top_k);
    // 3 global + 4 routers = 7 resident tensors
    assert(idx.resident_tensors().size() == static_cast<size_t>(3 + n_layers));
    assert(idx.layers().size() == static_cast<size_t>(n_layers));

    for (const auto& layer : idx.layers()) {
        assert(layer.moe.is_moe);
        assert(layer.moe.n_experts == n_experts);
        assert(layer.moe.n_experts_used == top_k);
        // Only the 6 non-expert tensors (attn_norm, q, k, v, o, ffn_norm) stay in dense layer.tensors
        assert(layer.tensors.size() == 6);

        for (int e = 0; e < n_experts; ++e) {
            const auto s = layer.moe.slice_for_expert(layer.moe.gate_exps, e, "test");
            assert((s.aligned_offset % gguf_stream::kDirectIoBlockSize) == 0);
            assert((s.aligned_size % gguf_stream::kDirectIoBlockSize) == 0);
            assert(s.head_pad + s.raw_size <= s.aligned_size);
        }
    }
    std::cout << "[PASS] Test 1: Qwen MoE GGUF index & 4096B-aligned expert slices verified.\n";
}

void test_moe_streaming_pipeline(const std::string& path, int n_layers, int n_experts, int top_k) {
    gguf_stream::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.vram_budget_mb = 3500;
    cfg.use_gpu = true;

    gguf_stream::DoubleBufferedPipeline pipeline(cfg);
    std::cout << "[INFO] MoE Pipeline backend: " << pipeline.backend_name()
              << " | VRAM footprint: " << (pipeline.vram_usage_bytes() / 1024) << " KiB\n";

    std::vector<float> first_logits;
    for (int step = 0; step < 3; ++step) {
        std::vector<float> logits;
        gguf_stream::TelemetryReport rep;
        pipeline.run_token_step(step % 8, step, logits, rep);

        assert(logits.size() == 32);
        for (float v : logits) {
            assert(std::isfinite(v));
        }
        if (step == 0) {
            first_logits = logits;
        }

        assert(rep.experts_loaded == static_cast<size_t>(n_layers * top_k));
        assert(rep.experts_skipped == static_cast<size_t>(n_layers * (n_experts - top_k)));
        assert(std::fabs(rep.moe_io_savings_pct - 75.0) < 0.01);

        std::cout << std::fixed << std::setprecision(3)
                  << "  Token " << step
                  << " | NVMe: " << rep.nvme_read_ms << " ms"
                  << " | PCIe: " << rep.pcie_transfer_ms << " ms"
                  << " | Compute: " << rep.gpu_compute_ms << " ms"
                  << " | Wall: " << rep.wall_token_ms << " ms"
                  << " | Experts: " << rep.experts_loaded << "/" << (rep.experts_loaded + rep.experts_skipped)
                  << " (" << rep.moe_io_savings_pct << "% skipped)\n";
    }

    // Verify determinism on token 0
    std::vector<float> repeat_logits;
    gguf_stream::TelemetryReport repeat_rep;
    pipeline.run_token_step(0, 0, repeat_logits, repeat_rep);
    for (size_t i = 0; i < first_logits.size(); ++i) {
        assert(std::fabs(repeat_logits[i] - first_logits[i]) < 1e-5f);
    }

    std::cout << "[PASS] Test 2: MoE sparse expert streaming (75% I/O savings) + determinism verified.\n";
}

void test_moe_leak_audit(const std::string& path) {
    // Check FD balance on GPU path
    {
        const size_t fds_gpu_before = count_open_fds();
        {
            gguf_stream::PipelineConfig cfg;
            cfg.model_path = path;
            cfg.use_gpu = true;
            gguf_stream::DoubleBufferedPipeline p(cfg);
            std::vector<float> logits;
            gguf_stream::TelemetryReport rep;
            p.run_token_step(1, 0, logits, rep);
        }
        const size_t fds_gpu_after = count_open_fds();
        assert(fds_gpu_after == fds_gpu_before && "GPU path FD leak!");
    }

    // Warm up CPU path then verify steady-state FD & heap balance
    {
        gguf_stream::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.use_gpu = false;
        gguf_stream::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        gguf_stream::TelemetryReport rep;
        p.run_token_step(1, 0, logits, rep);
    }

    const struct mallinfo2 mi_before = ::mallinfo2();
    const size_t fds_before = count_open_fds();

    for (int i = 0; i < 4; ++i) {
        gguf_stream::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.use_gpu = false;
        gguf_stream::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        gguf_stream::TelemetryReport rep;
        p.run_token_step(i % 4, i, logits, rep);
    }

    const size_t fds_after = count_open_fds();
    const struct mallinfo2 mi_after = ::mallinfo2();

    assert(fds_after == fds_before && "CPU MoE FD leak!");
    assert(mi_after.uordblks <= mi_before.uordblks && "CPU MoE heap leak!");

    std::cout << "[PASS] Test 3: MoE FD balance (" << fds_before << " -> " << fds_after
              << ") and steady-state heap (" << mi_before.uordblks << " -> "
              << mi_after.uordblks << " bytes) verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/gguf_stream_synth_qwen_moe.gguf";
    TempFileGuard guard{tmp_path};

    constexpr int kLayers = 4;
    constexpr int kEmbd = 64;
    constexpr int kFfExp = 96;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;
    constexpr int kVocab = 32;

    write_synthetic_qwen_moe_gguf(tmp_path, kLayers, kEmbd, kFfExp, kExperts, kTopK, kVocab);

    test_moe_index(tmp_path, kLayers, kExperts, kTopK);
    test_moe_streaming_pipeline(tmp_path, kLayers, kExperts, kTopK);
    test_moe_leak_audit(tmp_path);

    std::cout << "ALL PHASE 3 MOE TESTS PASSED.\n";
    return 0;
}
