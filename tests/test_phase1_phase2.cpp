#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/memory/io_uring_reader.hpp"
#include "onion_gguf/memory/memory_pool.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/core/raii.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <stdexcept>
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

void add_f32_tensor(ggml_context* ctx,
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

void write_synthetic_gguf(const std::string& path, int n_layers, int n_embd, int n_ff, int n_vocab) {
    const size_t n_tensors = 3 + static_cast<size_t>(n_layers) * 9;
    const size_t data_bytes =
        (static_cast<size_t>(n_vocab) * n_embd * 2 + n_embd +
         static_cast<size_t>(n_layers) * (2 * n_embd + 4 * n_embd * n_embd + 3 * n_embd * n_ff)) *
        sizeof(float);

    ggml_init_params params{
        /*.mem_size   =*/ ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 4096,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx(ggml_init(params));
    assert(ctx != nullptr);

    gguf_context_ptr gctx(gguf_init_empty());
    assert(gctx != nullptr);

    gguf_set_val_str(gctx.get(), "general.architecture", "llama");
    gguf_set_val_u32(gctx.get(), "llama.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gctx.get(), "llama.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gctx.get(), "llama.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(gctx.get(), "llama.attention.head_count", 4);
    gguf_set_val_u32(gctx.get(), "llama.attention.head_count_kv", 4);
    gguf_set_val_f32(gctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    add_f32_tensor(ctx.get(), gctx.get(), "token_embd.weight", n_embd, n_vocab, 1);
    add_f32_tensor(ctx.get(), gctx.get(), "output_norm.weight", n_embd, 1, 2, true);
    add_f32_tensor(ctx.get(), gctx.get(), "output.weight", n_embd, n_vocab, 3);

    int seed = 100;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_q.weight", n_embd, n_embd, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_k.weight", n_embd, n_embd, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_v.weight", n_embd, n_embd, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_output.weight", n_embd, n_embd, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_gate.weight", n_embd, n_ff, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_up.weight", n_embd, n_ff, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_down.weight", n_ff, n_embd, seed++);
    }

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    assert(ok && "gguf_write_to_file failed");
}

void test_gguf_parser(const std::string& path, int n_layers) {
    const auto idx = onion_gguf::GgufIndex::load(path, 32);
    assert(idx.hparams().n_layers == n_layers);
    assert(idx.hparams().n_embd == 64);
    assert(idx.hparams().n_ff == 128);
    assert(idx.hparams().n_vocab == 32);
    assert(idx.resident_tensors().size() == 3);
    assert(idx.layers().size() == static_cast<size_t>(n_layers));

    for (const auto& t : idx.resident_tensors()) {
        assert((t.aligned_offset % onion_gguf::kDirectIoBlockSize) == 0);
        assert((t.aligned_size % onion_gguf::kDirectIoBlockSize) == 0);
        assert(t.head_pad + t.raw_size <= t.aligned_size);
    }
    for (const auto& layer : idx.layers()) {
        assert(layer.tensors.size() == 9);
        for (const auto& t : layer.tensors) {
            assert((t.aligned_offset % onion_gguf::kDirectIoBlockSize) == 0);
            assert((t.aligned_size % onion_gguf::kDirectIoBlockSize) == 0);
            assert(t.head_pad + t.raw_size <= t.aligned_size);
        }
    }
    std::cout << "[PASS] Test 1: GgufIndex::load aligned offsets verified.\n";
}

void test_io_uring_and_pool(const std::string& path) {
    const auto idx = onion_gguf::GgufIndex::load(path, 32);
    onion_gguf::IoUringReader reader(path, 32);
    onion_gguf::PinnedHostPool pool(2, idx.max_layer_io_bytes(), false);

    assert(pool.acquire_for_read(0));
    uint8_t* dst = pool.slot_data(0);
    const auto& layer0 = idx.layers().at(0);

    std::vector<onion_gguf::ReadRequest> reqs;
    std::vector<size_t> offsets;
    size_t cursor = 0;
    for (const auto& t : layer0.tensors) {
        reqs.push_back({t.aligned_offset, dst + cursor, t.aligned_size});
        offsets.push_back(cursor);
        cursor += t.aligned_size;
    }
    reader.read_batch(reqs);

    // Verify blk.0.attn_q.weight bit-for-bit against seed 101
    for (size_t i = 0; i < layer0.tensors.size(); ++i) {
        if (layer0.tensors[i].name == "blk.0.attn_q.weight") {
            const float* got = reinterpret_cast<const float*>(dst + offsets[i] + layer0.tensors[i].head_pad);
            const size_t n = layer0.tensors[i].raw_size / sizeof(float);
            for (size_t j = 0; j < n; ++j) {
                const float expected = deterministic_weight(101, j);
                assert(std::memcmp(&got[j], &expected, sizeof(float)) == 0);
            }
        }
    }

    pool.mark_ready_for_dma(0, onion_gguf::PinnedHostPool::SlotMetadata{0, std::move(offsets), 0.0, cursor});
    onion_gguf::PinnedHostPool::SlotMetadata out_meta;
    assert(pool.acquire_for_dma(0, out_meta));
    pool.release_slot(0);

    std::cout << "[PASS] Test 2: IoUringReader + PinnedHostPool bit-exact read verified (io_uring="
              << (reader.is_io_uring_active() ? "ON" : "OFF/pread-fallback")
              << ", O_DIRECT=" << (reader.is_direct_io() ? "ON" : "OFF/fallback") << ").\n";
}

void test_double_buffered_pipeline(const std::string& path) {
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.vram_budget_mb = 3500;
    cfg.use_gpu = true;

    onion_gguf::DoubleBufferedPipeline pipeline(cfg);
    std::cout << "[INFO] Pipeline backend: " << pipeline.backend_name() << "\n";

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
        std::cout << std::fixed << std::setprecision(3)
                  << "  Token " << step
                  << " | NVMe: " << rep.nvme_read_ms << " ms"
                  << " | PCIe: " << rep.pcie_transfer_ms << " ms"
                  << " | Compute: " << rep.gpu_compute_ms << " ms"
                  << " | Wall: " << rep.wall_token_ms << " ms"
                  << " | Speed: " << rep.effective_tokens_per_sec << " tok/s"
                  << " | Overlap: " << rep.overlap_efficiency_pct << "%\n";
    }

    // Verify determinism for token 0
    std::vector<float> repeat_logits;
    onion_gguf::TelemetryReport repeat_rep;
    pipeline.run_token_step(0, 0, repeat_logits, repeat_rep);
    assert(repeat_logits.size() == first_logits.size());
    for (size_t i = 0; i < first_logits.size(); ++i) {
        assert(std::fabs(repeat_logits[i] - first_logits[i]) < 1e-6f);
    }

    std::cout << "[PASS] Test 3: DoubleBufferedPipeline 3-step execution + determinism verified.\n";
}

size_t count_open_fds() {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}

void test_error_paths_and_raii(const std::string& path) {
    const size_t fds_before = count_open_fds();

    bool threw = false;
    try {
        onion_gguf::IoUringReader bad("/nonexistent/path/to/model.gguf", 16);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    assert(count_open_fds() == fds_before);

    // Warm up one cycle so one-time static/glibc/ggml global caches settle,
    // then verify steady-state heap & FD balance across repeated construct/destroy cycles.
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
    const size_t fds_steady_before = count_open_fds();

    for (int i = 0; i < 4; ++i) {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.use_gpu = false;
        onion_gguf::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        p.run_token_step(i % 4, i, logits, rep);
    }

    const size_t fds_steady_after = count_open_fds();
    const struct mallinfo2 mi_after = ::mallinfo2();

    assert(fds_steady_after == fds_steady_before && "FD leak detected!");
    assert(mi_after.uordblks <= mi_before.uordblks && "Heap memory leak detected!");

    std::cout << "[PASS] Test 4: Error paths, FD balance (" << fds_steady_before << " -> "
              << fds_steady_after << "), and steady-state heap (" << mi_before.uordblks
              << " -> " << mi_after.uordblks << " bytes) verified.\n";
}

void test_gqa_and_weight_tied() {
    const std::string gqa_path = "/tmp/onion_gguf_synth_gqa_tied.gguf";
    TempFileGuard guard{gqa_path};

    constexpr int n_layers = 2;
    constexpr int n_embd = 64;
    constexpr int n_ff = 128;
    constexpr int n_vocab = 32;
    constexpr int n_head = 8;
    constexpr int n_head_kv = 2;
    constexpr int kv_dim = (n_embd / n_head) * n_head_kv;  // 16

    const size_t n_tensors = 2 + static_cast<size_t>(n_layers) * 12;
    const size_t data_bytes =
        (static_cast<size_t>(n_vocab) * n_embd + n_embd +
         static_cast<size_t>(n_layers) *
             (2 * n_embd + 2 * n_embd * n_embd + 2 * n_embd * kv_dim + n_embd + 2 * kv_dim + 3 * n_embd * n_ff)) *
        sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 4096, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    assert(ctx && gctx);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2");
    gguf_set_val_u32(gctx.get(), "qwen2.block_count", n_layers);
    gguf_set_val_u32(gctx.get(), "qwen2.embedding_length", n_embd);
    gguf_set_val_u32(gctx.get(), "qwen2.feed_forward_length", n_ff);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gctx.get(), "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);

    // Weight-tied: omit output.weight so compute_logits falls back to token_embd.weight
    add_f32_tensor(ctx.get(), gctx.get(), "token_embd.weight", n_embd, n_vocab, 11);
    add_f32_tensor(ctx.get(), gctx.get(), "output_norm.weight", n_embd, 1, 12, true);

    int seed = 300;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_q.weight", n_embd, n_embd, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_q.bias", n_embd, 1, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_k.weight", n_embd, kv_dim, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_k.bias", kv_dim, 1, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_v.weight", n_embd, kv_dim, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_v.bias", kv_dim, 1, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "attn_output.weight", n_embd, n_embd, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_norm.weight", n_embd, 1, seed++, true);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_gate.weight", n_embd, n_ff, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_up.weight", n_embd, n_ff, seed++);
        add_f32_tensor(ctx.get(), gctx.get(), p + "ffn_down.weight", n_ff, n_embd, seed++);
    }

    const bool ok = gguf_write_to_file(gctx.get(), gqa_path.c_str(), false);
    assert(ok);

    onion_gguf::PipelineConfig cfg;
    cfg.model_path = gqa_path;
    cfg.use_gpu = true;
    onion_gguf::DoubleBufferedPipeline pipeline(cfg);

    std::vector<float> logits;
    onion_gguf::TelemetryReport rep;
    pipeline.run_token_step(3, 0, logits, rep);
    assert(logits.size() == n_vocab);
    for (float v : logits) {
        assert(std::isfinite(v));
    }
    std::cout << "[PASS] Test 5: GQA (n_head=" << n_head << ", n_head_kv=" << n_head_kv
              << ") + QKV bias + weight-tied output embeddings verified.\n";
}

void test_multi_shard_gguf_and_fd_balance() {
    const std::string s1 = "/tmp/onion_gguf_split-00001-of-00002.gguf";
    const std::string s2 = "/tmp/onion_gguf_split-00002-of-00002.gguf";
    TempFileGuard g1{s1};
    TempFileGuard g2{s2};

    auto make_shard = [](const std::string& path, uint16_t split_no, const char* tensor_name, float val) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(gguf_init_empty(), &gguf_free);
        assert(gctx != nullptr);
        gguf_set_val_str(gctx.get(), "general.architecture", "llama");
        gguf_set_val_u32(gctx.get(), "llama.block_count", 1);
        gguf_set_val_u32(gctx.get(), "llama.embedding_length", 16);
        gguf_set_val_u32(gctx.get(), "llama.feed_forward_length", 32);
        gguf_set_val_u32(gctx.get(), "llama.attention.head_count", 2);
        gguf_set_val_u32(gctx.get(), "llama.attention.head_count_kv", 2);
        gguf_set_val_u16(gctx.get(), "split.count", 2);
        gguf_set_val_u16(gctx.get(), "split.no", split_no);

        std::unique_ptr<ggml_context, decltype(&ggml_free)> mctx(
            ggml_init({ggml_tensor_overhead() * 4 + 4096, nullptr, false}), &ggml_free);
        ggml_tensor* t = ggml_new_tensor_1d(mctx.get(), GGML_TYPE_F32, 16);
        ggml_set_name(t, tensor_name);
        float* ptr = static_cast<float*>(t->data);
        for (int i = 0; i < 16; ++i) ptr[i] = val;
        gguf_add_tensor(gctx.get(), t);
        if (!gguf_write_to_file(gctx.get(), path.c_str(), false)) {
            throw std::runtime_error("failed to write shard: " + path);
        }
    };

    make_shard(s1, 0, "token_embd.weight", 1.5f);
    make_shard(s2, 1, "blk.0.attn_norm.weight", 2.5f);

    const size_t fds_before = count_open_fds();
    {
        const auto idx = onion_gguf::GgufIndex::load(s1, 512);
        assert(idx.shard_count() == 2);
        assert(idx.resident_tensors().size() == 1);
        assert(idx.resident_tensors()[0].shard_idx == 0);
        assert(idx.layers().size() == 1);
        assert(idx.layers()[0].tensors.size() == 1);
        assert(idx.layers()[0].tensors[0].shard_idx == 1);

        onion_gguf::IoUringReader reader(idx.shard_paths(), 16);
        onion_gguf::AlignedHostBuffer buf(8192, false);
        const auto& t0 = idx.resident_tensors()[0];
        const auto& t1 = idx.layers()[0].tensors[0];
        onion_gguf::ReadRequest r0{t0.aligned_offset, buf.data(), t0.aligned_size, t0.shard_idx};
        onion_gguf::ReadRequest r1{t1.aligned_offset, buf.data() + 4096, t1.aligned_size, t1.shard_idx};
        std::vector<onion_gguf::ReadRequest> reqs = {r0, r1};
        reader.read_batch(reqs);

        const float* p0 = reinterpret_cast<const float*>(buf.data() + t0.head_pad);
        const float* p1 = reinterpret_cast<const float*>(buf.data() + 4096 + t1.head_pad);
        assert(std::fabs(p0[0] - 1.5f) < 1e-5f);
        assert(std::fabs(p1[0] - 2.5f) < 1e-5f);
    }
    const size_t fds_after = count_open_fds();
    assert(fds_after == fds_before);
    std::cout << "[PASS] Test 6: Multi-shard GGUF discovery, cross-shard I/O, and FD balance verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/onion_gguf_synth_phase1_2.gguf";
    TempFileGuard guard{tmp_path};

    constexpr int kLayers = 4;
    constexpr int kEmbd = 64;
    constexpr int kFf = 128;
    constexpr int kVocab = 32;

    write_synthetic_gguf(tmp_path, kLayers, kEmbd, kFf, kVocab);

    test_gguf_parser(tmp_path, kLayers);
    test_io_uring_and_pool(tmp_path);
    test_double_buffered_pipeline(tmp_path);
    test_error_paths_and_raii(tmp_path);
    test_gqa_and_weight_tied();
    test_multi_shard_gguf_and_fd_balance();

    std::cout << "ALL PHASE 1 & PHASE 2 TESTS PASSED.\n";
    return 0;
}
