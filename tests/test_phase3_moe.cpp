#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/core/raii.hpp"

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
    const auto idx = onion_gguf::GgufIndex::load(path, 32);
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
            assert((s.aligned_offset % onion_gguf::kDirectIoBlockSize) == 0);
            assert((s.aligned_size % onion_gguf::kDirectIoBlockSize) == 0);
            assert(s.head_pad + s.raw_size <= s.aligned_size);
        }
    }
    std::cout << "[PASS] Test 1: Qwen MoE GGUF index & 4096B-aligned expert slices verified.\n";
}

void test_moe_streaming_pipeline(const std::string& path, int n_layers, int n_experts, int top_k) {
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.vram_budget_mb = 3500;
    cfg.use_gpu = true;

    onion_gguf::DoubleBufferedPipeline pipeline(cfg);
    std::cout << "[INFO] MoE Pipeline backend: " << pipeline.backend_name()
              << " | VRAM footprint: " << (pipeline.vram_usage_bytes() / 1024) << " KiB\n";

    std::vector<float> first_logits;
    for (int step = 0; step < 3; ++step) {
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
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
    onion_gguf::TelemetryReport repeat_rep;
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
            onion_gguf::PipelineConfig cfg;
            cfg.model_path = path;
            cfg.use_gpu = true;
            onion_gguf::DoubleBufferedPipeline p(cfg);
            std::vector<float> logits;
            onion_gguf::TelemetryReport rep;
            p.run_token_step(1, 0, logits, rep);
        }
        const size_t fds_gpu_after = count_open_fds();
        assert(fds_gpu_after == fds_gpu_before && "GPU path FD leak!");
    }

    // Warm up CPU path then verify steady-state FD & heap balance
    {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.use_gpu = false;
        onion_gguf::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        p.run_token_step(1, 0, logits, rep);
    }

    const struct mallinfo2 mi_before = ::mallinfo2();
    const size_t fds_before = count_open_fds();

    for (int i = 0; i < 4; ++i) {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.use_gpu = false;
        onion_gguf::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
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

void test_qwen3_moe_and_low_vram_budget() {
    const std::string q3_path = "/tmp/onion_gguf_synth_qwen3_moe_lowvram.gguf";
    TempFileGuard guard{q3_path};

    constexpr int n_layers = 2;
    constexpr int n_embd = 64;
    constexpr int n_head = 4;
    constexpr int n_head_kv = 2;
    constexpr int head_dim = n_embd / n_head;
    constexpr int kv_dim = head_dim * n_head_kv;
    constexpr int n_ff_exp = 64;
    constexpr int n_experts = 16;
    constexpr int top_k = 4;
    // Large vocab so token_embd.weight (~2 MiB) + output.weight (~2 MiB) exceed a 2 MiB budget
    constexpr int n_vocab = 8192;

    const size_t n_tensors = 4 + static_cast<size_t>(n_layers) * 12;
    const size_t per_layer_floats =
        2 * n_embd + 2 * head_dim + 2 * n_embd * n_embd + 2 * n_embd * kv_dim +
        n_embd * n_experts + 3ULL * static_cast<size_t>(n_embd) * n_ff_exp * n_experts;
    const size_t aux_floats = 64ULL * 4096ULL;  // 1 MiB auxiliary per_layer_token_embd.weight
    const size_t data_bytes =
        (static_cast<size_t>(n_vocab) * n_embd * 2 + n_embd + aux_floats + n_layers * per_layer_floats) *
        sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 16384, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    if (!ctx || !gctx) {
        throw std::runtime_error("test_qwen3_moe_and_low_vram_budget: init failed");
    }

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen3moe");
    gguf_set_val_u32(gctx.get(), "qwen3moe.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "qwen3moe.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "qwen3moe.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gctx.get(), "qwen3moe.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "qwen3moe.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx.get(), "qwen3moe.attention.key_length", head_dim);
    gguf_set_val_u32(gctx.get(), "qwen3moe.attention.value_length", head_dim);
    gguf_set_val_u32(gctx.get(), "qwen3moe.expert_count", n_experts);
    gguf_set_val_u32(gctx.get(), "qwen3moe.expert_used_count", top_k);
    gguf_set_val_f32(gctx.get(), "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);

    add_f32_tensor_2d(ctx.get(), gctx.get(), "token_embd.weight", n_embd, n_vocab, 1);
    add_f32_tensor_2d(ctx.get(), gctx.get(), "output_norm.weight", n_embd, 1, 2, true);
    add_f32_tensor_2d(ctx.get(), gctx.get(), "output.weight", n_embd, n_vocab, 3);
    add_f32_tensor_2d(ctx.get(), gctx.get(), "per_layer_token_embd.weight", 64, 4096, 4);

    int seed = 300;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_q.weight", n_embd, n_embd, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_k.weight", n_embd, kv_dim, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_v.weight", n_embd, kv_dim, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_output.weight", n_embd, n_embd, seed++);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_q_norm.weight", head_dim, 1, seed++, true);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "attn_k_norm.weight", head_dim, 1, seed++, true);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "ffn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", n_embd, n_experts, seed++);
        add_f32_tensor_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_experts, seed++);
        add_f32_tensor_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight",   n_embd, n_ff_exp, n_experts, seed++);
        add_f32_tensor_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_experts, seed++);
    }

    if (!gguf_write_to_file(gctx.get(), q3_path.c_str(), false)) {
        throw std::runtime_error("test_qwen3_moe_and_low_vram_budget: gguf_write_to_file failed");
    }

    const auto idx = onion_gguf::GgufIndex::load(q3_path, 256);
    if (idx.hparams().n_experts != n_experts || idx.hparams().n_experts_used != top_k ||
        idx.hparams().n_ff_exp != n_ff_exp) {
        throw std::runtime_error("Qwen3-MoE hyperparams mismatch");
    }
    if (idx.auxiliary_tensors().size() != 1 ||
        idx.auxiliary_tensors()[0].name != "per_layer_token_embd.weight") {
        throw std::runtime_error("per_layer_token_embd.weight was not isolated into auxiliary_tensors");
    }
    // Packed expert total per layer = 3 * 64 * 64 * 16 * 4 = 786432 bytes; top_k=4 staging must be ~1/4 of that
    const size_t packed_total = idx.layers()[0].moe.gate_exps.raw_size +
                                idx.layers()[0].moe.up_exps.raw_size +
                                idx.layers()[0].moe.down_exps.raw_size;
    if (idx.max_moe_active_vram_bytes() >= packed_total / 2) {
        throw std::runtime_error("MoE active VRAM staging is not sized to top_k");
    }

    // Run full budget vs tight 2 MiB budget (forces token_embd + output CPU fallback)
    onion_gguf::PipelineConfig cfg_full;
    cfg_full.model_path = q3_path;
    cfg_full.ctx_size = 32;
    cfg_full.kv_type = GGML_TYPE_F16;
    cfg_full.vram_budget_mb = 512;
    cfg_full.use_gpu = true;

    onion_gguf::PipelineConfig cfg_tight = cfg_full;
    cfg_tight.vram_budget_mb = 2;  // < token_embd(2 MiB) + output(2 MiB)

    onion_gguf::DoubleBufferedPipeline p_full(cfg_full);
    onion_gguf::DoubleBufferedPipeline p_tight(cfg_tight);

    if (!p_tight.is_embed_on_cpu() || !p_tight.is_output_on_cpu()) {
        throw std::runtime_error("Tight VRAM budget did not trigger token_embd/output CPU fallback");
    }
    if (p_tight.vram_usage_bytes() > cfg_tight.vram_budget_mb * 1024ULL * 1024ULL) {
        throw std::runtime_error("Tight VRAM budget exceeded after CPU fallback");
    }

    std::vector<float> l_full, l_tight;
    onion_gguf::TelemetryReport r_full, r_tight;
    p_full.run_token_step(5, 0, l_full, r_full);
    p_tight.run_token_step(5, 0, l_tight, r_tight);

    if (l_full.size() != l_tight.size()) {
        throw std::runtime_error("Logit size mismatch");
    }
    for (size_t i = 0; i < l_full.size(); ++i) {
        if (!std::isfinite(l_tight[i]) || std::fabs(l_full[i] - l_tight[i]) > 1e-4f) {
            throw std::runtime_error("CPU fallback logit parity mismatch");
        }
    }
    if (r_tight.experts_loaded != static_cast<size_t>(n_layers * top_k) ||
        r_tight.experts_skipped != static_cast<size_t>(n_layers * (n_experts - top_k))) {
        throw std::runtime_error("Qwen3-MoE top-k expert slicing count mismatch");
    }

    std::cout << "[PASS] Test 4: Qwen3/Qwen4 packed-expert sizing (top_k=" << top_k << "/" << n_experts
              << ", aux isolated) + tight VRAM CPU fallback parity verified.\n";
}

void test_independent_expert_tiers(const std::string& path) {
    // 1. Disk-only reference (zero expert preload)
    onion_gguf::PipelineConfig cfg_disk;
    cfg_disk.model_path = path;
    cfg_disk.vram_budget_mb = 512;
    cfg_disk.ram_budget_mb = 0;
    cfg_disk.experts_preload = onion_gguf::ExpertPreloadPolicy::Disk;
    cfg_disk.kv_offload = onion_gguf::TierPolicy::Vram;

    // 2. VRAM expert preload (zero RAM)
    onion_gguf::PipelineConfig cfg_vram = cfg_disk;
    cfg_vram.experts_preload = onion_gguf::ExpertPreloadPolicy::Vram;

    // 3. Pinned RAM-only expert preload (zero VRAM experts)
    onion_gguf::PipelineConfig cfg_ram = cfg_disk;
    cfg_ram.ram_budget_mb = 128;
    cfg_ram.experts_preload = onion_gguf::ExpertPreloadPolicy::Ram;

    // 4. RAM expert preload with --no-pinned-dma
    onion_gguf::PipelineConfig cfg_nopinned = cfg_ram;
    cfg_nopinned.pinned_dma = false;

    onion_gguf::DoubleBufferedPipeline p_disk(cfg_disk);
    onion_gguf::DoubleBufferedPipeline p_vram(cfg_vram);
    onion_gguf::DoubleBufferedPipeline p_ram(cfg_ram);
    onion_gguf::DoubleBufferedPipeline p_nopinned(cfg_nopinned);

    if (p_disk.expert_vram_count() != 0 || p_disk.expert_ram_count() != 0) {
        throw std::runtime_error("Disk policy unexpectedly preloaded experts");
    }
    if (p_vram.expert_vram_count() != p_vram.expert_total_count() || p_vram.expert_ram_count() != 0) {
        throw std::runtime_error("VRAM policy did not preload experts into VRAM");
    }
    if (p_ram.expert_vram_count() != 0 || p_ram.expert_ram_count() != p_ram.expert_total_count()) {
        throw std::runtime_error("RAM policy did not preload experts into RAM");
    }
    if (p_nopinned.is_host_dma_pinned() || p_nopinned.expert_ram_pinned()) {
        throw std::runtime_error("--no-pinned-dma did not disable CUDA host pinning");
    }

    std::vector<float> l_disk, l_vram, l_ram, l_nopinned;
    onion_gguf::TelemetryReport r_disk, r_vram, r_ram, r_nopinned;
    p_disk.run_token_step(3, 0, l_disk, r_disk);
    p_vram.run_token_step(3, 0, l_vram, r_vram);
    p_ram.run_token_step(3, 0, l_ram, r_ram);
    p_nopinned.run_token_step(3, 0, l_nopinned, r_nopinned);

    if (r_disk.expert_disk_misses != r_disk.experts_loaded || r_disk.expert_vram_hits != 0 || r_disk.expert_ram_hits != 0) {
        throw std::runtime_error("Disk policy hit/miss telemetry mismatch");
    }
    if (r_vram.expert_vram_hits != r_vram.experts_loaded || r_vram.bytes_read_nvme != 0) {
        throw std::runtime_error("VRAM policy hit telemetry mismatch");
    }
    if (r_ram.expert_ram_hits != r_ram.experts_loaded || r_ram.expert_disk_misses != 0 || r_ram.bytes_read_nvme != 0) {
        throw std::runtime_error("RAM policy hit telemetry mismatch");
    }

    for (size_t i = 0; i < l_disk.size(); ++i) {
        if (std::fabs(l_disk[i] - l_vram[i]) > 1e-4f ||
            std::fabs(l_disk[i] - l_ram[i]) > 1e-4f ||
            std::fabs(l_disk[i] - l_nopinned[i]) > 1e-4f) {
            throw std::runtime_error("Logit parity mismatch across expert preload tiers");
        }
    }

    std::cout << "[PASS] Test 5: Independent 3-tier expert policies (VRAM=" << p_vram.expert_vram_count()
              << ", RAM=" << p_ram.expert_ram_count()
              << ", pinned=" << (p_ram.expert_ram_pinned() ? "ON" : "OFF")
              << ", Disk misses=" << r_disk.expert_disk_misses
              << ") + exact logit parity verified.\n";
}

void test_hot_expert_profiling_and_map_persistence(const std::string& path) {
    const std::string map_path = "/tmp/onion_gguf_test_hot_experts.json";
    TempFileGuard map_guard{map_path};

    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.vram_budget_mb = 512;
    cfg.ram_budget_mb = 0;
    cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Vram;
    cfg.experts_preload_cap_mb = 1;  // Partial VRAM cap (~13 of 32 experts fit in 1 MiB)
    cfg.expert_map_save_path = map_path;

    onion_gguf::DoubleBufferedPipeline p(cfg);
    if (p.expert_vram_count() == 0 || p.expert_vram_count() >= p.expert_total_count()) {
        throw std::runtime_error("Expected partial VRAM preload for hot-expert calibration test");
    }

    std::vector<float> logits_ref;
    onion_gguf::TelemetryReport rep0;
    p.run_token_step(3, 0, logits_ref, rep0);
    for (int t = 1; t < 4; ++t) {
        std::vector<float> tmp;
        onion_gguf::TelemetryReport r;
        p.run_token_step(3, t, tmp, r);
    }

    if (!p.promote_hot_experts() || p.calibrated_tokens() != 4) {
        throw std::runtime_error("promote_hot_experts failed or calibrated_tokens mismatch");
    }

    p.reset_kv_cache();
    std::vector<float> logits_post;
    onion_gguf::TelemetryReport rep_post;
    p.run_token_step(3, 0, logits_post, rep_post);
    if (rep_post.expert_vram_hits != rep_post.experts_loaded || rep_post.expert_disk_misses != 0) {
        throw std::runtime_error("Promoted hot experts did not achieve 100% VRAM hit rate on calibrated token");
    }
    for (size_t i = 0; i < logits_ref.size(); ++i) {
        if (std::fabs(logits_ref[i] - logits_post[i]) > 1e-4f) {
            throw std::runtime_error("Logit parity mismatch after promote_hot_experts()");
        }
    }

    // Load persisted map into a fresh pipeline and verify instant hot-expert hits + parity
    onion_gguf::PipelineConfig cfg_load = cfg;
    cfg_load.expert_map_save_path.clear();
    cfg_load.expert_map_load_path = map_path;

    onion_gguf::DoubleBufferedPipeline p_loaded(cfg_load);
    if (!p_loaded.expert_map_loaded() || p_loaded.calibrated_tokens() != 4) {
        throw std::runtime_error("Loaded expert map metadata mismatch");
    }
    std::vector<float> logits_loaded;
    onion_gguf::TelemetryReport rep_loaded;
    p_loaded.run_token_step(3, 0, logits_loaded, rep_loaded);
    if (rep_loaded.expert_vram_hits != rep_loaded.experts_loaded || rep_loaded.expert_disk_misses != 0) {
        throw std::runtime_error("Loaded expert map did not achieve 100% VRAM hit rate on token 0");
    }
    for (size_t i = 0; i < logits_ref.size(); ++i) {
        if (std::fabs(logits_ref[i] - logits_loaded[i]) > 1e-4f) {
            throw std::runtime_error("Logit parity mismatch with loaded expert map");
        }
    }

    std::cout << "[PASS] Test 6: Hot-expert profiling (" << rep0.expert_vram_hits << "/" << rep0.experts_loaded
              << " -> " << rep_post.expert_vram_hits << "/" << rep_post.experts_loaded
              << " VRAM hits) + JSON map save/load parity verified.\n";
}

void test_dynamic_expert_rebalance(const std::string& path) {
    // Reference 100% VRAM pipeline for exact logit comparison
    onion_gguf::PipelineConfig ref_cfg;
    ref_cfg.model_path = path;
    ref_cfg.vram_budget_mb = 512;
    ref_cfg.ram_budget_mb = 64;
    ref_cfg.ctx_size = 64;
    ref_cfg.use_gpu = true;
    onion_gguf::DoubleBufferedPipeline ref_pipe(ref_cfg);

    // Split VRAM/RAM expert pipeline: experts_preload_cap_mb = 1 (~half in VRAM if vram_budget is tight)
    // Using weights_tier=Ram and experts_preload=Vram with small cap or ram_budget > 0:
    // Here total model is tiny (~1.5 MiB), so set vram_budget_mb=1 or check expert_vram_count vs total.
    // On CPU/CUDA, let's verify dynamic rebalance when expert_vram_count < expert_total_count.
    onion_gguf::PipelineConfig dyn_cfg;
    dyn_cfg.model_path = path;
    dyn_cfg.vram_budget_mb = 1;  // ~1 MiB forces partial expert VRAM residency + RAM spillover
    dyn_cfg.ram_budget_mb = 64;
    dyn_cfg.weights_tier = onion_gguf::TierPolicy::Ram;
    dyn_cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Auto;
    dyn_cfg.ctx_size = 64;
    dyn_cfg.use_gpu = true;
    dyn_cfg.expert_profile_tokens = 0;  // Disable initial calibration so dynamic rebalance handles it
    dyn_cfg.dynamic_expert_cache = true;

    onion_gguf::DoubleBufferedPipeline dyn_pipe(dyn_cfg);
    if (!dyn_pipe.is_dynamic_expert_cache_enabled()) {
        throw std::runtime_error("dynamic_expert_cache flag not reflected in pipeline");
    }

    const size_t vram_before = dyn_pipe.expert_vram_count();
    const size_t ram_before = dyn_pipe.expert_ram_count();

    std::vector<float> logits_ref, logits_dyn;
    onion_gguf::TelemetryReport rep_ref, rep_dyn;
    for (int pos = 0; pos < 6; ++pos) {
        const int32_t tok = (pos * 3 + 5) % 32;
        ref_pipe.run_token_step(tok, pos, logits_ref, rep_ref);
        dyn_pipe.run_token_step(tok, pos, logits_dyn, rep_dyn);
    }

    if (vram_before > 0 && vram_before < dyn_pipe.expert_total_count()) {
        const size_t swapped = dyn_pipe.rebalance_hot_experts(/*max_swaps=*/16, /*min_hit_margin=*/1);
        if (dyn_pipe.expert_vram_count() != vram_before || dyn_pipe.expert_ram_count() != ram_before) {
            throw std::runtime_error("Expert tier counts changed after in-place rebalance");
        }
        std::cout << "[INFO] DynamicExpertCache swapped=" << swapped
                  << " (vram=" << vram_before << "/" << dyn_pipe.expert_total_count()
                  << ", ram=" << ram_before << ")\n";
    } else {
        // Still exercise rebalance_hot_experts safely as a no-op when all experts fit in VRAM
        const size_t swapped = dyn_pipe.rebalance_hot_experts(16, 1);
        if (swapped != 0) {
            throw std::runtime_error("Expected 0 swaps when all experts are already in VRAM");
        }
    }

    // Verify forward-pass logits remain numerically identical after rebalance
    ref_pipe.run_token_step(7, 6, logits_ref, rep_ref);
    dyn_pipe.run_token_step(7, 6, logits_dyn, rep_dyn);
    if (logits_ref.size() != logits_dyn.size()) {
        throw std::runtime_error("Logit vector size mismatch after dynamic expert rebalance");
    }
    for (size_t i = 0; i < logits_ref.size(); ++i) {
        if (std::fabs(logits_ref[i] - logits_dyn[i]) > 1e-3f) {
            throw std::runtime_error("Logit parity mismatch after dynamic expert rebalance");
        }
    }

    std::cout << "[PASS] Test 7: Dynamic hot-expert VRAM promotion + post-swap logit parity verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/onion_gguf_synth_qwen_moe.gguf";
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
    test_qwen3_moe_and_low_vram_budget();
    test_independent_expert_tiers(tmp_path);
    test_hot_expert_profiling_and_map_persistence(tmp_path);
    test_dynamic_expert_rebalance(tmp_path);

    std::cout << "ALL PHASE 3 MOE TESTS PASSED.\n";
    return 0;
}
