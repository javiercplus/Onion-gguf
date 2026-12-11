#include "onion_gguf/runtime/sampler.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/gguf/tokenizer.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#if defined(ONION_GGUF_HAS_VULKAN)
#include "ggml-vulkan.h"
#endif

#include <algorithm>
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
    onion_gguf::PipelineConfig full_pin;
    full_pin.model_path = path;
    full_pin.vram_budget_mb = 3500;
    full_pin.ctx_size = 32;

    onion_gguf::PipelineConfig no_pin;
    no_pin.model_path = path;
    no_pin.vram_budget_mb = 0;  // 0 disables pin budget headroom -> streams all layers
    no_pin.ram_budget_mb = 0;   // 0 disables RAM layer spill -> streams directly from disk
    no_pin.ctx_size = 32;

    onion_gguf::DoubleBufferedPipeline p_pinned(full_pin);
    onion_gguf::DoubleBufferedPipeline p_stream(no_pin);

    CHECK(p_pinned.pinned_layers() == static_cast<size_t>(n_layers));
    CHECK(p_stream.pinned_layers() == 0);

    std::vector<float> l1, l2;
    onion_gguf::TelemetryReport r1, r2;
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
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.vram_budget_mb = 3500;
    cfg.ctx_size = 32;

    onion_gguf::DoubleBufferedPipeline pipeline(cfg);

    std::vector<std::vector<float>> run_a(4);
    for (int pos = 0; pos < 4; ++pos) {
        onion_gguf::TelemetryReport rep;
        pipeline.run_token_step(pos + 1, pos, run_a[static_cast<size_t>(pos)], rep);
        for (float v : run_a[static_cast<size_t>(pos)]) {
            CHECK(std::isfinite(v));
        }
    }

    pipeline.reset_kv_cache();
    for (int pos = 0; pos < 4; ++pos) {
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        pipeline.run_token_step(pos + 1, pos, logits, rep);
        for (size_t i = 0; i < logits.size(); ++i) {
            CHECK(std::fabs(logits[i] - run_a[static_cast<size_t>(pos)][i]) < 1e-5f);
        }
    }
    std::cout << "[PASS] Test 2: Multi-token KV cache + RoPE determinism across pos=0..3 verified.\n";
}

void test_nvme_kv_offload(const std::string& path) {
    onion_gguf::PipelineConfig cfg_vram;
    cfg_vram.model_path = path;
    cfg_vram.ctx_size = 32;
    cfg_vram.kv_offload_nvme = false;

    onion_gguf::PipelineConfig cfg_nvme = cfg_vram;
    cfg_nvme.kv_offload_nvme = true;

    onion_gguf::DoubleBufferedPipeline p_vram(cfg_vram);
    onion_gguf::DoubleBufferedPipeline p_nvme(cfg_nvme);

    CHECK(p_nvme.kv_cache_vram_bytes() < p_vram.kv_cache_vram_bytes());

    for (int pos = 0; pos < 3; ++pos) {
        std::vector<float> lv, ln;
        onion_gguf::TelemetryReport rv, rn;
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
    onion_gguf::PipelineConfig cfg_f16;
    cfg_f16.model_path = path;
    cfg_f16.ctx_size = 32;
    cfg_f16.kv_type = GGML_TYPE_F16;
    cfg_f16.kv_offload_nvme = false;
    cfg_f16.use_gpu = true;

    onion_gguf::PipelineConfig cfg_q8 = cfg_f16;
    cfg_q8.kv_type = GGML_TYPE_Q8_0;
    cfg_q8.kv_offload_nvme = true;

    onion_gguf::DoubleBufferedPipeline p_f16(cfg_f16);
    onion_gguf::DoubleBufferedPipeline p_q8(cfg_q8);

    for (int pos = 0; pos < 3; ++pos) {
        std::vector<float> lf16, lq8;
        onion_gguf::TelemetryReport rf16, rq8;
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
    const auto tok = onion_gguf::GgufTokenizer::load_from_gguf(path);
    CHECK(tok.vocab_size() == 8);
    CHECK(tok.eos_id() == 0);

    const auto ids = tok.encode("Hello");
    CHECK(!ids.empty());
    CHECK(tok.decode(ids) == "Hello");

    onion_gguf::SamplingConfig greedy_cfg;
    greedy_cfg.greedy = true;
    onion_gguf::Sampler greedy(greedy_cfg);
    CHECK(greedy.sample({0.1f, 0.9f, 0.2f}) == 1);

    onion_gguf::SamplingConfig top_p_cfg;
    top_p_cfg.temp = 0.8f;
    top_p_cfg.top_k = 2;
    top_p_cfg.top_p = 0.9f;
    onion_gguf::Sampler top_p(top_p_cfg);
    const int32_t s = top_p.sample({-100.0f, 5.0f, 4.9f, -100.0f});
    CHECK(s == 1 || s == 2);

    std::cout << "[PASS] Test 4: GGUF BPE tokenizer round-trip & sampler verified.\n";
}

void test_cuda_backend_and_q8_fast_path() {
    const std::string fa_path = "/tmp/onion_gguf_synth_phase8_hd64.gguf";
    TempFileGuard fa_guard{fa_path};
    // n_embd=256, n_head=4 -> head_dim=64 (exercises CUDA FlashAttention Q8_0/F16 fast-path)
    write_test_qwen2_gguf(fa_path, 2, 256, 512, 8);

    onion_gguf::PipelineConfig cfg_cpu;
    cfg_cpu.model_path = fa_path;
    cfg_cpu.ctx_size = 32;
    cfg_cpu.kv_type = GGML_TYPE_F16;
    cfg_cpu.backend = onion_gguf::BackendPreference::Cpu;

    onion_gguf::PipelineConfig cfg_auto_q8;
    cfg_auto_q8.model_path = fa_path;
    cfg_auto_q8.ctx_size = 32;
    cfg_auto_q8.kv_type = GGML_TYPE_Q8_0;
    cfg_auto_q8.backend = onion_gguf::BackendPreference::Auto;

    onion_gguf::DoubleBufferedPipeline p_cpu(cfg_cpu);
    onion_gguf::DoubleBufferedPipeline p_auto(cfg_auto_q8);

    CHECK(!p_cpu.is_cuda_backend());
    CHECK(!p_cpu.is_host_dma_pinned());
    CHECK(std::string(p_cpu.backend_name()) == "CPU");

#if defined(ONION_GGUF_HAS_CUDA)
    if (p_auto.is_cuda_backend()) {
        CHECK(p_auto.is_q8_kv_fast_path());
        CHECK(p_auto.backend_device_info().find("CUDA") != std::string::npos);
    }
#else
    CHECK(!p_auto.is_cuda_backend());
    CHECK(!p_auto.is_q8_kv_fast_path());
    bool cuda_rejected = false;
    try {
        onion_gguf::PipelineConfig cfg_cuda = cfg_auto_q8;
        cfg_cuda.backend = onion_gguf::BackendPreference::Cuda;
        onion_gguf::DoubleBufferedPipeline p_cuda(cfg_cuda);
    } catch (const std::runtime_error&) {
        cuda_rejected = true;
    }
    CHECK(cuda_rejected);
#endif

    for (int pos = 0; pos < 4; ++pos) {
        std::vector<float> l_cpu, l_auto;
        onion_gguf::TelemetryReport r_cpu, r_auto;
        p_cpu.run_token_step(pos + 1, pos, l_cpu, r_cpu);
        p_auto.run_token_step(pos + 1, pos, l_auto, r_auto);
        CHECK(l_cpu.size() == l_auto.size());
        for (size_t i = 0; i < l_cpu.size(); ++i) {
            CHECK(std::isfinite(l_auto[i]));
            CHECK(std::fabs(l_cpu[i] - l_auto[i]) < 5e-2f);
        }
    }

    std::cout << "[PASS] Test 4b: Backend selection & head_dim=64 Q8_0 KV parity ("
              << p_auto.backend_device_info()
              << ", PinnedDMA=" << (p_auto.is_host_dma_pinned() ? "ON" : "OFF")
              << ", Q8FastPath=" << (p_auto.is_q8_kv_fast_path() ? "ON" : "OFF")
              << ") verified.\n";
}

void test_flash_attn_and_ram_kv_offload() {
    const std::string fa_path = "/tmp/onion_gguf_synth_phase8_fa_ram.gguf";
    TempFileGuard fa_guard{fa_path};
    // n_layers=4, n_embd=256, n_head=4, n_head_kv=2 -> head_dim=64 (FlashAttention supported on CUDA0)
    write_test_qwen2_gguf(fa_path, 4, 256, 512, 8);

    // 1. FlashAttention ON vs OFF parity for F16, Q8_0, and Q4_0
    for (ggml_type kv_t : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        onion_gguf::PipelineConfig cfg_fa;
        cfg_fa.model_path = fa_path;
        cfg_fa.ctx_size = 64;
        cfg_fa.kv_type = kv_t;
        cfg_fa.kv_offload_mode = onion_gguf::KvOffloadMode::Vram;
        cfg_fa.flash_attn = true;

        onion_gguf::PipelineConfig cfg_nofa = cfg_fa;
        cfg_nofa.flash_attn = false;

        onion_gguf::DoubleBufferedPipeline p_fa(cfg_fa);
        onion_gguf::DoubleBufferedPipeline p_nofa(cfg_nofa);

        CHECK(!p_nofa.is_flash_attn_active());
#if defined(ONION_GGUF_HAS_CUDA)
        if (p_fa.is_cuda_backend()) {
            CHECK(p_fa.is_flash_attn_active());
        }
#endif
        for (int pos = 0; pos < 5; ++pos) {
            std::vector<float> l_fa, l_nofa;
            onion_gguf::TelemetryReport r_fa, r_nofa;
            p_fa.run_token_step(pos + 1, pos, l_fa, r_fa);
            p_nofa.run_token_step(pos + 1, pos, l_nofa, r_nofa);
            CHECK(l_fa.size() == l_nofa.size());
            for (size_t i = 0; i < l_fa.size(); ++i) {
                CHECK(std::isfinite(l_fa[i]));
                CHECK(std::fabs(l_fa[i] - l_nofa[i]) < 5e-2f);
            }
        }
    }

    // 2. Pinned Host RAM KV offload vs Full VRAM KV parity (with FlashAttention + Q8_0)
    onion_gguf::PipelineConfig cfg_vram;
    cfg_vram.model_path = fa_path;
    cfg_vram.ctx_size = 64;
    cfg_vram.kv_type = GGML_TYPE_Q8_0;
    cfg_vram.kv_offload_mode = onion_gguf::KvOffloadMode::Vram;
    cfg_vram.flash_attn = true;

    onion_gguf::PipelineConfig cfg_ram = cfg_vram;
    cfg_ram.kv_offload_mode = onion_gguf::KvOffloadMode::Ram;

    onion_gguf::DoubleBufferedPipeline p_vram(cfg_vram);
    onion_gguf::DoubleBufferedPipeline p_ram(cfg_ram);

    CHECK(p_ram.kv_offload_mode() == onion_gguf::KvOffloadMode::Ram);
    CHECK(p_ram.kv_cache_vram_bytes() < p_vram.kv_cache_vram_bytes());
    CHECK(p_ram.kv_cache_ram_bytes() > 0);
#if defined(ONION_GGUF_HAS_CUDA)
    if (p_ram.is_cuda_backend()) {
        CHECK(p_ram.is_kv_ram_pinned());
    }
#endif

    for (int pos = 0; pos < 5; ++pos) {
        std::vector<float> l_vram, l_ram;
        onion_gguf::TelemetryReport r_vram, r_ram;
        p_vram.run_token_step(pos + 1, pos, l_vram, r_vram);
        p_ram.run_token_step(pos + 1, pos, l_ram, r_ram);
        CHECK(l_vram.size() == l_ram.size());
        for (size_t i = 0; i < l_vram.size(); ++i) {
            CHECK(std::isfinite(l_ram[i]));
            CHECK(std::fabs(l_vram[i] - l_ram[i]) < 1e-4f);
        }
    }

    std::cout << "[PASS] Test 4c: FlashAttention (ON=" << (p_ram.is_flash_attn_active() ? "YES" : "NO")
              << ") & pinned RAM KV offload (" << (p_ram.kv_cache_vram_bytes() / 1024) << " KiB VRAM, "
              << (p_ram.kv_cache_ram_bytes() / 1024) << " KiB "
              << (p_ram.is_kv_ram_pinned() ? "pinned " : "") << "RAM) parity verified.\n";
}

void test_phase5_leak_audit(const std::string& path) {
    auto run_pair = [&]() {
        for (int m = 0; m < 2; ++m) {
            onion_gguf::PipelineConfig cfg;
            cfg.model_path = path;
            cfg.ctx_size = 32;
            cfg.kv_offload_nvme = (m == 0);
            cfg.use_gpu = false;
            onion_gguf::DoubleBufferedPipeline p(cfg);
            std::vector<float> logits;
            onion_gguf::TelemetryReport rep;
            p.run_token_step(1, 0, logits, rep);
            p.run_token_step(2, 1, logits, rep);
        }
    };

    // Warm up allocator/arenas across both KV modes
    run_pair();
    run_pair();
    ::malloc_trim(0);

    const size_t fds_before = count_open_fds();
    ::malloc_trim(0);
    const struct mallinfo2 mi_before = ::mallinfo2();

    for (int i = 0; i < 2; ++i) {
        run_pair();
    }
    ::malloc_trim(0);

    const struct mallinfo2 mi_after = ::mallinfo2();
    const size_t fds_after = count_open_fds();

    std::cout << "[INFO] Phase 5 FD balance: " << fds_before << " -> " << fds_after
              << " | Heap uordblks: " << mi_before.uordblks << " -> " << mi_after.uordblks << " bytes\n";

    CHECK(fds_after == fds_before);
    // Allow up to 2 MiB for benign glibc/libgomp/libcuda per-thread arena caching while still catching real leaks
    constexpr size_t kHeapTolerance = 2ULL * 1024ULL * 1024ULL;
    CHECK(mi_after.uordblks <= mi_before.uordblks + kHeapTolerance);

    std::cout << "[PASS] Test 5: Phase 5 FD balance (" << fds_before << " -> " << fds_after
              << ") and steady-state heap (" << mi_before.uordblks << " -> "
              << mi_after.uordblks << " bytes) verified.\n";
}

void test_static_decode_and_kv_auto(const std::string& path) {
    // 1. Static decode graph parity vs dynamic path
    onion_gguf::PipelineConfig cfg_static;
    cfg_static.model_path = path;
    cfg_static.ctx_size = 32;
    cfg_static.vram_budget_mb = 3500;
    cfg_static.kv_type = GGML_TYPE_F16;
    cfg_static.kv_offload_mode = onion_gguf::KvOffloadMode::Vram;
    cfg_static.use_gpu = true;

    onion_gguf::PipelineConfig cfg_dyn = cfg_static;
    cfg_dyn.kv_offload_mode = onion_gguf::KvOffloadMode::Ram;

    onion_gguf::DoubleBufferedPipeline p_static(cfg_static);
    onion_gguf::DoubleBufferedPipeline p_dyn(cfg_dyn);

    CHECK(p_static.is_static_decode_active());
    CHECK(!p_dyn.is_static_decode_active());

    for (int pos = 0; pos < 5; ++pos) {
        std::vector<float> ls, ld;
        onion_gguf::TelemetryReport rs, rd;
        p_static.run_token_step((pos % 4) + 1, pos, ls, rs);
        p_dyn.run_token_step((pos % 4) + 1, pos, ld, rd);
        CHECK(ls.size() == ld.size());
        for (size_t i = 0; i < ls.size(); ++i) {
            CHECK(std::isfinite(ls[i]));
            CHECK(std::fabs(ls[i] - ld[i]) < 1e-3f);
        }
    }

    // Verify rewind/truncate parity on static graph
    p_static.truncate_kv_cache(2);
    p_dyn.truncate_kv_cache(2);
    for (int pos = 2; pos < 4; ++pos) {
        std::vector<float> ls, ld;
        onion_gguf::TelemetryReport rs, rd;
        p_static.run_token_step(pos + 2, pos, ls, rs);
        p_dyn.run_token_step(pos + 2, pos, ld, rd);
        for (size_t i = 0; i < ls.size(); ++i) {
            CHECK(std::fabs(ls[i] - ld[i]) < 1e-3f);
        }
    }

    // Verify GPU greedy argmax behavior: disabled on Vulkan (host AVX2 argmax is faster),
    // enabled on CUDA/CPU when supported, with exact parity vs std::max_element.
    const bool is_vulkan_backend = std::string_view(p_static.backend_name()).starts_with("Vulkan");
    if (is_vulkan_backend) {
        CHECK(!p_static.is_static_argmax_active());
    } else {
        CHECK(p_static.is_static_argmax_active());
        p_static.reset_kv_cache();
        p_dyn.reset_kv_cache();
        for (int pos = 0; pos < 4; ++pos) {
            const int32_t tok_in = (pos % 4) + 1;
            onion_gguf::TelemetryReport rg, rd;
            const int32_t greedy_tok = p_static.run_static_decode_greedy(tok_in, pos, &rg);

            std::vector<float> ld;
            p_dyn.run_token_step(tok_in, pos, ld, rd);
            const int32_t ref_tok = static_cast<int32_t>(
                std::distance(ld.begin(), std::max_element(ld.begin(), ld.end())));
            CHECK(greedy_tok == ref_tok);
        }
    }

    // 2. --kv-type auto resolution logic
    {
        onion_gguf::PipelineConfig cfg_auto;
        cfg_auto.model_path = path;
        cfg_auto.ctx_size = 32;
        cfg_auto.vram_budget_mb = 3500;
        cfg_auto.use_gpu = true;
        onion_gguf::DoubleBufferedPipeline p_auto(cfg_auto);
        CHECK(p_auto.is_kv_type_auto());
        if (std::string_view(p_auto.backend_name()).starts_with("Vulkan") &&
            !p_auto.is_q8_kv_fast_path()) {
            CHECK(p_auto.kv_type() == GGML_TYPE_F16);
        }

        // Tight budget check via resolve_kv_type (without needing to allocate)
        const auto& idx = p_auto.index();
        const size_t ring_bytes = idx.max_layer_vram_bytes();
        ggml_backend_ptr vk_be;
#if defined(ONION_GGUF_HAS_VULKAN)
        if (ggml_backend_vk_get_device_count() > 0) {
            vk_be.reset(ggml_backend_vk_init(0));
        }
#endif
        if (vk_be) {
            onion_gguf::PipelineConfig tight_auto = cfg_auto;
            tight_auto.ctx_size = 4096;
            tight_auto.vram_budget_mb = 4;  // Tight budget: f16 KV (~2 MiB + mandatory) > 4 MiB - headroom
            const ggml_type resolved_tight =
                onion_gguf::DoubleBufferedPipeline::resolve_kv_type(tight_auto, vk_be.get(), idx, ring_bytes);
            CHECK(resolved_tight == GGML_TYPE_Q8_0);

            onion_gguf::PipelineConfig explicit_f16 = tight_auto;
            explicit_f16.kv_type = GGML_TYPE_F16;
            CHECK(onion_gguf::DoubleBufferedPipeline::resolve_kv_type(explicit_f16, vk_be.get(), idx, ring_bytes) ==
                  GGML_TYPE_F16);
        }
    }

    // 3. Static decode FD & heap leak audit
    auto run_static_cycle = [&]() {
        onion_gguf::DoubleBufferedPipeline p(cfg_static);
        CHECK(p.is_static_decode_active());
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        for (int pos = 0; pos < 4; ++pos) {
            p.run_token_step((pos % 4) + 1, pos, logits, rep);
        }
    };
    run_static_cycle();
    ::malloc_trim(0);
    const size_t fds_before = count_open_fds();
    const struct mallinfo2 mi_before = ::mallinfo2();
    for (int i = 0; i < 3; ++i) {
        run_static_cycle();
    }
    ::malloc_trim(0);
    const size_t fds_after = count_open_fds();
    const struct mallinfo2 mi_after = ::mallinfo2();
    CHECK(fds_after == fds_before);
    CHECK(mi_after.uordblks <= mi_before.uordblks + 2ULL * 1024ULL * 1024ULL);

    std::cout << "[PASS] Test 6: Static decode graph parity + kv-type auto + leak audit ("
              << fds_before << " -> " << fds_after << " FDs) verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/onion_gguf_synth_phase5.gguf";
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
    test_cuda_backend_and_q8_fast_path();
    test_flash_attn_and_ram_kv_offload();
    test_phase5_leak_audit(tmp_path);
    test_static_decode_and_kv_auto(tmp_path);

    std::cout << "ALL PHASE 5 TESTS PASSED.\n";
    return 0;
}
