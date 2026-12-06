#include "gguf_stream/pipeline.hpp"
#include "gguf_stream/tokenizer.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <malloc.h>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("CHECK failed at line ") + std::to_string(__LINE__) + ": " #cond); \
        }                                                                                          \
    } while (0)

namespace {

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

float det_w(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

void add_f32(ggml_context* ctx,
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
        d[i] = is_norm ? 1.0f : det_w(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void write_test_qwen2_gguf(const std::string& path, int n_layers, int n_embd, int n_ff, int n_vocab) {
    constexpr int n_head = 4;
    constexpr int n_head_kv = 2;
    const int kv_dim = (n_embd / n_head) * n_head_kv;

    const size_t n_tensors = 2 + static_cast<size_t>(n_layers) * 9;
    const size_t data_bytes =
        (static_cast<size_t>(n_vocab) * n_embd + n_embd +
         static_cast<size_t>(n_layers) *
             (2 * n_embd + 2 * n_embd * n_embd + 2 * n_embd * kv_dim + 3 * n_embd * n_ff)) *
        sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    CHECK(ctx && gctx);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2");
    gguf_set_val_u32(gctx.get(), "qwen2.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gctx.get(), "qwen2.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gctx.get(), "qwen2.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count", n_head);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gctx.get(), "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gctx.get(), "qwen2.rope.freq_base", 1000000.0f);

    // Add minimal GGUF BPE vocabulary
    const char* vocab[] = {"<|endoftext|>", "H", "e", "l", "o", "He", "ll", "Hello"};
    const int32_t types[] = {3, 1, 1, 1, 1, 1, 1, 1};
    const char* merges[] = {"H e", "l l"};
    gguf_set_arr_str(gctx.get(), "tokenizer.ggml.tokens", vocab, 8);
    gguf_set_arr_data(gctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 8);
    gguf_set_arr_str(gctx.get(), "tokenizer.ggml.merges", merges, 2);
    gguf_set_val_u32(gctx.get(), "tokenizer.ggml.eos_token_id", 0);

    add_f32(ctx.get(), gctx.get(), "token_embd.weight", n_embd, n_vocab, 1);
    add_f32(ctx.get(), gctx.get(), "output_norm.weight", n_embd, 1, 2, true);

    int seed = 100;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(ctx.get(), gctx.get(), p + "attn_norm.weight", n_embd, 1, seed++, true);
        add_f32(ctx.get(), gctx.get(), p + "attn_q.weight", n_embd, n_embd, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_k.weight", n_embd, kv_dim, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_v.weight", n_embd, kv_dim, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_output.weight", n_embd, n_embd, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_norm.weight", n_embd, 1, seed++, true);
        add_f32(ctx.get(), gctx.get(), p + "ffn_gate.weight", n_embd, n_ff, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_up.weight", n_embd, n_ff, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_down.weight", n_ff, n_embd, seed++);
    }

    CHECK(gguf_write_to_file(gctx.get(), path.c_str(), false));
}

size_t count_open_fds() {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++count;
    }
    return count;
}

void test_vram_pinning_parity(const std::string& path, int n_layers) {
    gguf_stream::PipelineConfig full_pin;
    full_pin.model_path = path;
    full_pin.vram_budget_mb = 3500;
    full_pin.ctx_size = 32;

    gguf_stream::PipelineConfig no_pin;
    no_pin.model_path = path;
    no_pin.vram_budget_mb = 0;  // 0 disables pin budget headroom -> streams all layers
    no_pin.ctx_size = 32;

    gguf_stream::DoubleBufferedPipeline p_pinned(full_pin);
    gguf_stream::DoubleBufferedPipeline p_stream(no_pin);

    CHECK(p_pinned.pinned_layers() == static_cast<size_t>(n_layers));
    CHECK(p_stream.pinned_layers() == 0);

    std::vector<float> l1, l2;
    gguf_stream::TelemetryReport r1, r2;
    p_pinned.run_token_step(2, 0, l1, r1);
    p_stream.run_token_step(2, 0, l2, r2);

    CHECK(r1.bytes_read_nvme == 0);
    CHECK(r2.bytes_read_nvme > 0);
    CHECK(l1.size() == l2.size());
    for (size_t i = 0; i < l1.size(); ++i) {
        CHECK(std::isfinite(l1[i]));
        CHECK(std::fabs(l1[i] - l2[i]) < 1e-4f);
    }
    std::cout << "[PASS] Test 1: Static VRAM pinning parity (pinned=" << p_pinned.pinned_layers()
              << "/" << n_layers << ", 0 NVMe bytes) verified.\n";
}

void test_kv_rope_autoregressive(const std::string& path) {
    gguf_stream::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.vram_budget_mb = 3500;
    cfg.ctx_size = 32;

    gguf_stream::DoubleBufferedPipeline pipeline(cfg);

    std::vector<std::vector<float>> run_a(4);
    for (int pos = 0; pos < 4; ++pos) {
        gguf_stream::TelemetryReport rep;
        pipeline.run_token_step(pos + 1, pos, run_a[static_cast<size_t>(pos)], rep);
        for (float v : run_a[static_cast<size_t>(pos)]) {
            CHECK(std::isfinite(v));
        }
    }

    pipeline.reset_kv_cache();
    for (int pos = 0; pos < 4; ++pos) {
        std::vector<float> logits;
        gguf_stream::TelemetryReport rep;
        pipeline.run_token_step(pos + 1, pos, logits, rep);
        for (size_t i = 0; i < logits.size(); ++i) {
            CHECK(std::fabs(logits[i] - run_a[static_cast<size_t>(pos)][i]) < 1e-5f);
        }
    }
    std::cout << "[PASS] Test 2: Multi-token KV cache + RoPE determinism across pos=0..3 verified.\n";
}

void test_nvme_kv_offload(const std::string& path) {
    gguf_stream::PipelineConfig cfg_vram;
    cfg_vram.model_path = path;
    cfg_vram.ctx_size = 32;
    cfg_vram.kv_offload_nvme = false;

    gguf_stream::PipelineConfig cfg_nvme = cfg_vram;
    cfg_nvme.kv_offload_nvme = true;

    gguf_stream::DoubleBufferedPipeline p_vram(cfg_vram);
    gguf_stream::DoubleBufferedPipeline p_nvme(cfg_nvme);

    CHECK(p_nvme.kv_cache_vram_bytes() < p_vram.kv_cache_vram_bytes());

    for (int pos = 0; pos < 3; ++pos) {
        std::vector<float> lv, ln;
        gguf_stream::TelemetryReport rv, rn;
        p_vram.run_token_step(pos + 1, pos, lv, rv);
        p_nvme.run_token_step(pos + 1, pos, ln, rn);
        CHECK(lv.size() == ln.size());
        for (size_t i = 0; i < lv.size(); ++i) {
            CHECK(std::fabs(lv[i] - ln[i]) < 1e-4f);
        }
    }
    std::cout << "[PASS] Test 3: NVMe KV cache offload round-trip parity verified.\n";
}

void test_q8_0_kv_and_nvme_offload(const std::string& path) {
    gguf_stream::PipelineConfig cfg_f16;
    cfg_f16.model_path = path;
    cfg_f16.ctx_size = 32;
    cfg_f16.kv_type = GGML_TYPE_F16;
    cfg_f16.kv_offload_nvme = false;
    cfg_f16.use_gpu = true;

    gguf_stream::PipelineConfig cfg_q8 = cfg_f16;
    cfg_q8.kv_type = GGML_TYPE_Q8_0;
    cfg_q8.kv_offload_nvme = true;

    gguf_stream::DoubleBufferedPipeline p_f16(cfg_f16);
    gguf_stream::DoubleBufferedPipeline p_q8(cfg_q8);

    for (int pos = 0; pos < 3; ++pos) {
        std::vector<float> lf16, lq8;
        gguf_stream::TelemetryReport rf16, rq8;
        p_f16.run_token_step(pos + 1, pos, lf16, rf16);
        p_q8.run_token_step(pos + 1, pos, lq8, rq8);
        CHECK(lf16.size() == lq8.size());
        for (size_t i = 0; i < lf16.size(); ++i) {
            CHECK(std::isfinite(lq8[i]));
            CHECK(std::fabs(lf16[i] - lq8[i]) < 5e-2f);
        }
    }
    std::cout << "[PASS] Test 3b: Q8_0 KV cache + NVMe offload on " << p_q8.backend_name() << " verified.\n";
}

void test_tokenizer_and_sampler(const std::string& path) {
    const auto tok = gguf_stream::GgufTokenizer::load_from_gguf(path);
    CHECK(tok.vocab_size() == 8);
    CHECK(tok.eos_id() == 0);

    const auto ids = tok.encode("Hello");
    CHECK(!ids.empty());
    CHECK(tok.decode(ids) == "Hello");

    gguf_stream::SamplingConfig greedy_cfg;
    greedy_cfg.greedy = true;
    gguf_stream::Sampler greedy(greedy_cfg);
    CHECK(greedy.sample({0.1f, 0.9f, 0.2f}) == 1);

    gguf_stream::SamplingConfig top_p_cfg;
    top_p_cfg.temp = 0.8f;
    top_p_cfg.top_k = 2;
    top_p_cfg.top_p = 0.9f;
    gguf_stream::Sampler top_p(top_p_cfg);
    const int32_t s = top_p.sample({-100.0f, 5.0f, 4.9f, -100.0f});
    CHECK(s == 1 || s == 2);

    std::cout << "[PASS] Test 4: GGUF BPE tokenizer round-trip & sampler verified.\n";
}

void test_phase5_leak_audit(const std::string& path) {
    // Warm up CPU backend once
    {
        gguf_stream::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.ctx_size = 32;
        cfg.kv_offload_nvme = true;
        cfg.use_gpu = false;
        gguf_stream::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        gguf_stream::TelemetryReport rep;
        p.run_token_step(1, 0, logits, rep);
        p.run_token_step(2, 1, logits, rep);
    }

    const struct mallinfo2 mi_before = ::mallinfo2();
    const size_t fds_before = count_open_fds();

    for (int i = 0; i < 4; ++i) {
        gguf_stream::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.ctx_size = 32;
        cfg.kv_offload_nvme = (i % 2 == 0);
        cfg.use_gpu = false;
        gguf_stream::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        gguf_stream::TelemetryReport rep;
        p.run_token_step(1, 0, logits, rep);
        p.run_token_step(2, 1, logits, rep);
    }

    const size_t fds_after = count_open_fds();
    const struct mallinfo2 mi_after = ::mallinfo2();

    CHECK(fds_after == fds_before);
    CHECK(mi_after.uordblks <= mi_before.uordblks);

    std::cout << "[PASS] Test 5: Phase 5 FD balance (" << fds_before << " -> " << fds_after
              << ") and steady-state heap (" << mi_before.uordblks << " -> "
              << mi_after.uordblks << " bytes) verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/gguf_stream_synth_phase5.gguf";
    TempFileGuard guard{tmp_path};

    constexpr int kLayers = 4;
    constexpr int kEmbd = 128;
    constexpr int kFf = 256;
    constexpr int kVocab = 8;

    write_test_qwen2_gguf(tmp_path, kLayers, kEmbd, kFf, kVocab);

    test_vram_pinning_parity(tmp_path, kLayers);
    test_kv_rope_autoregressive(tmp_path);
    test_nvme_kv_offload(tmp_path);
    test_q8_0_kv_and_nvme_offload(tmp_path);
    test_tokenizer_and_sampler(tmp_path);
    test_phase5_leak_audit(tmp_path);

    std::cout << "ALL PHASE 5 TESTS PASSED.\n";
    return 0;
}
