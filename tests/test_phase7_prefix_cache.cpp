#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/server/http_server.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/core/raii.hpp"
#include "onion_gguf/runtime/sampler.hpp"
#include "onion_gguf/gguf/tokenizer.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <arpa/inet.h>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <iostream>
#include <malloc.h>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            throw std::runtime_error(std::string("CHECK failed at line ") +                 \
                                     std::to_string(__LINE__) + ": " + #cond);              \
        }                                                                                   \
    } while (0)

namespace {

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

size_t count_open_fds() {
    DIR* dir = ::opendir("/proc/self/fd");
    if (!dir) {
        throw std::runtime_error("opendir(/proc/self/fd) failed");
    }
    size_t count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] != '.') {
            ++count;
        }
    }
    ::closedir(dir);
    return count;
}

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
    for (int64_t i = 0; i < ne0 * ne1; ++i) {
        d[i] = is_norm ? 1.0f : det_w(seed, static_cast<size_t>(i));
    }
    gguf_add_tensor(gctx, t);
}

void write_test_qwen2_gguf(const std::string& path) {
    constexpr int kLayers = 2;
    constexpr int kEmbd = 128;
    constexpr int kFf = 256;
    constexpr int kVocab = 16;

    const size_t n_tensors = 3 + static_cast<size_t>(kLayers) * 9;
    const size_t per_layer = 2 * kEmbd + 3 * kEmbd * kEmbd + kEmbd * kEmbd + 3 * kEmbd * kFf;
    const size_t data_bytes = (kVocab * kEmbd * 2 + kEmbd + kLayers * per_layer) * sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    CHECK(ctx && gctx);

    gguf_set_val_str(gctx.get(), "general.architecture", "qwen2");
    gguf_set_val_u32(gctx.get(), "qwen2.block_count", kLayers);
    gguf_set_val_u32(gctx.get(), "qwen2.embedding_length", kEmbd);
    gguf_set_val_u32(gctx.get(), "qwen2.feed_forward_length", kFf);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count", 4);
    gguf_set_val_u32(gctx.get(), "qwen2.attention.head_count_kv", 2);
    gguf_set_val_f32(gctx.get(), "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gctx.get(), "qwen2.rope.freq_base", 10000.0f);

    add_f32(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
    add_f32(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 1, 2, true);
    add_f32(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

    int seed = 100;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, 1, seed++, true);
        add_f32(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kEmbd / 2, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kEmbd / 2, seed++);
        add_f32(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, 1, seed++, true);
        add_f32(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_up.weight", kEmbd, kFf, seed++);
        add_f32(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, seed++);
    }

    CHECK(gguf_write_to_file(gctx.get(), path.c_str(), false));
}

std::string http_exchange(uint16_t port, const std::string& raw_req) {
    onion_gguf::UniqueFd sock(::socket(AF_INET, SOCK_STREAM, 0));
    CHECK(sock.valid());

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(sock.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

    size_t sent = 0;
    while (sent < raw_req.size()) {
        const ssize_t n = ::send(sock.get(), raw_req.data() + sent, raw_req.size() - sent, 0);
        CHECK(n > 0);
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(sock.get(), buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    return resp;
}

void test_prefix_hit_parity(const std::string& path, ggml_type kv_type) {
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.ctx_size = 64;
    cfg.kv_type = kv_type;
    cfg.use_gpu = true;

    onion_gguf::DoubleBufferedPipeline p(cfg);

    const std::vector<int32_t> prefix = {1, 2, 3, 4};
    const std::vector<int32_t> full   = {1, 2, 3, 4, 5, 6};

    std::vector<float> logits_cold;
    onion_gguf::TelemetryReport rep;
    for (size_t i = 0; i < full.size(); ++i) {
        p.run_token_step(full[i], static_cast<int32_t>(i), logits_cold, rep);
    }

    // Now simulate warm prefix hit: evaluate prefix [1,2,3,4], then match & resume [5,6]
    p.reset_kv_cache();
    std::vector<float> tmp_logits;
    for (size_t i = 0; i < prefix.size(); ++i) {
        p.run_token_step(prefix[i], static_cast<int32_t>(i), tmp_logits, rep);
    }

    const size_t matched = p.match_kv_prefix(full);
    CHECK(matched == 4);
    p.truncate_kv_cache(matched);

    std::vector<float> logits_warm;
    for (size_t i = matched; i < full.size(); ++i) {
        p.run_token_step(full[i], static_cast<int32_t>(i), logits_warm, rep);
    }

    CHECK(logits_cold.size() == logits_warm.size());
    for (size_t i = 0; i < logits_cold.size(); ++i) {
        CHECK(std::isfinite(logits_warm[i]));
        CHECK(std::fabs(logits_cold[i] - logits_warm[i]) < 1e-4f);
    }
    std::cout << "[PASS] Test 1 (" << ggml_type_name(kv_type) << " on " << p.backend_name()
              << "): Prefix KV cache hit parity (matched=" << matched << "/6) verified.\n";
}

void test_branch_divergence_rewind(const std::string& path) {
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.ctx_size = 64;
    cfg.kv_type = GGML_TYPE_F16;
    cfg.use_gpu = true;

    onion_gguf::DoubleBufferedPipeline p(cfg);

    const std::vector<int32_t> branch_a = {1, 2, 3, 4};
    const std::vector<int32_t> branch_b = {1, 2, 7, 8};

    // Cold reference for branch_b
    std::vector<float> logits_ref;
    onion_gguf::TelemetryReport rep;
    for (size_t i = 0; i < branch_b.size(); ++i) {
        p.run_token_step(branch_b[i], static_cast<int32_t>(i), logits_ref, rep);
    }

    // Run branch_a, then diverge to branch_b
    p.reset_kv_cache();
    std::vector<float> tmp;
    for (size_t i = 0; i < branch_a.size(); ++i) {
        p.run_token_step(branch_a[i], static_cast<int32_t>(i), tmp, rep);
    }
    const size_t matched = p.match_kv_prefix(branch_b);
    CHECK(matched == 2);
    p.truncate_kv_cache(matched);
    CHECK(p.kv_cached_token_count() == 2);

    std::vector<float> logits_div;
    for (size_t i = matched; i < branch_b.size(); ++i) {
        p.run_token_step(branch_b[i], static_cast<int32_t>(i), logits_div, rep);
    }

    for (size_t i = 0; i < logits_ref.size(); ++i) {
        CHECK(std::fabs(logits_ref[i] - logits_div[i]) < 1e-4f);
    }
    std::cout << "[PASS] Test 2: Branch divergence rewind (matched=2/4, zero stale KV) verified.\n";
}

void test_server_prefix_cache_multi_turn(const std::string& path) {
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = path;
    pcfg.ctx_size = 128;
    pcfg.use_gpu = true;

    onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
    onion_gguf::GgufTokenizer tokenizer;

    onion_gguf::ServerConfig scfg;
    scfg.port = 0;
    scfg.prefix_cache = true;

    onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
    server.start();
    const uint16_t port = server.bound_port();

    auto post_chat = [&](const std::string& content) {
        const std::string body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"" + content +
            "\"}],\"max_tokens\":2,\"temperature\":0.0}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        return http_exchange(port, req);
    };

    const std::string r1 = post_chat("Hello");
    CHECK(r1.find("200 OK") != std::string::npos);
    CHECK(r1.find("\"cached_tokens\":0") != std::string::npos);

    const std::string r2 = post_chat("Hello world");
    CHECK(r2.find("200 OK") != std::string::npos);
    CHECK(r2.find("\"prompt_tokens_details\":{\"cached_tokens\":") != std::string::npos);
    CHECK(r2.find("\"cached_tokens\":0") == std::string::npos);

    server.stop();
    std::cout << "[PASS] Test 3: Server LCP prefix caching & usage.prompt_tokens_details.cached_tokens verified.\n";
}

void test_phase7_leak_audit(const std::string& path) {
    auto run_cycle = [&]() {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path = path;
        cfg.ctx_size = 64;
        cfg.kv_type = GGML_TYPE_Q8_0;
        cfg.kv_offload_nvme = true;
        cfg.kv_offload_dir = "/tmp";
        cfg.use_gpu = false;

        onion_gguf::DoubleBufferedPipeline p(cfg);
        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        for (int i = 0; i < 4; ++i) {
            p.run_token_step(i + 1, i, logits, rep);
        }
        const std::vector<int32_t> next = {1, 2, 5, 6};
        const size_t m = p.match_kv_prefix(next);
        CHECK(m == 2);
        p.truncate_kv_cache(m);
        for (size_t i = m; i < next.size(); ++i) {
            p.run_token_step(next[i], static_cast<int32_t>(i), logits, rep);
        }
    };

    run_cycle();
    run_cycle();
    ::malloc_trim(0);

    const size_t fds_before = count_open_fds();
    const struct mallinfo2 mi_before = ::mallinfo2();

    for (int k = 0; k < 3; ++k) {
        run_cycle();
    }
    ::malloc_trim(0);

    const struct mallinfo2 mi_after = ::mallinfo2();
    const size_t fds_after = count_open_fds();

    std::cout << "[INFO] Phase 7 FD balance: " << fds_before << " -> " << fds_after
              << " | Heap uordblks: " << mi_before.uordblks << " -> " << mi_after.uordblks << " bytes\n";

    CHECK(fds_after == fds_before);
    // Allow up to 2 MiB for benign glibc/libgomp/libcuda per-thread arena caching while still catching real leaks
    constexpr size_t kHeapTolerance = 2ULL * 1024ULL * 1024ULL;
    CHECK(mi_after.uordblks <= mi_before.uordblks + kHeapTolerance);

    std::cout << "[PASS] Test 4: Phase 7 FD balance and steady-state heap verified.\n";
}

void test_modern_sampler_and_chat_templates() {
    // 1. Min-p filtering: prob < min_p * max_prob must be zeroed out
    onion_gguf::SamplingConfig minp_cfg;
    minp_cfg.temp = 1.0f;
    minp_cfg.top_k = 0;
    minp_cfg.top_p = 1.0f;
    minp_cfg.min_p = 0.25f;
    minp_cfg.repeat_penalty = 1.0f;
    onion_gguf::Sampler s_minp(minp_cfg);
    // Logits: 5.0 (dominant), 4.5 (e^-0.5 = 0.606 >= 0.25), 1.0 (e^-4 = 0.018 < 0.25 -> filtered!)
    const auto probs = s_minp.compute_probs({5.0f, 4.5f, 1.0f, -2.0f});
    CHECK(probs[0] > 0.0f);
    CHECK(probs[1] > 0.0f);
    CHECK(probs[2] == 0.0f);
    CHECK(probs[3] == 0.0f);

    // 2. Repeat penalty: penalizes previously accepted token so runner-up wins under greedy
    onion_gguf::SamplingConfig rep_cfg;
    rep_cfg.greedy = true;
    rep_cfg.repeat_penalty = 1.5f;
    rep_cfg.repeat_last_n = 8;
    onion_gguf::Sampler s_rep(rep_cfg);
    CHECK(s_rep.sample({3.0f, 2.5f, 0.0f}) == 0);
    // Token 0 now penalized: 3.0 / 1.5 = 2.0 < 2.5 -> token 1 must win!
    CHECK(s_rep.sample({3.0f, 2.5f, 0.0f}) == 1);

    // 3. Seed determinism
    onion_gguf::SamplingConfig seed_cfg;
    seed_cfg.temp = 0.9f;
    seed_cfg.seed = 1337ULL;
    onion_gguf::Sampler sa(seed_cfg);
    onion_gguf::Sampler sb(seed_cfg);
    const std::vector<float> flat = {1.0f, 1.1f, 0.9f, 1.05f, 0.95f};
    for (int i = 0; i < 8; ++i) {
        CHECK(sa.sample(flat) == sb.sample(flat));
    }

    // 4. Chat template auto-detection & formatting across all 5 families
    CHECK(onion_gguf::detect_chat_template("...<|im_start|>user...") == onion_gguf::ChatTemplateFamily::ChatML);
    CHECK(onion_gguf::detect_chat_template("...<|start_header_id|>...") == onion_gguf::ChatTemplateFamily::Llama3);
    CHECK(onion_gguf::detect_chat_template("...<start_of_turn>user...") == onion_gguf::ChatTemplateFamily::Gemma);
    CHECK(onion_gguf::detect_chat_template("...[INST]...") == onion_gguf::ChatTemplateFamily::Mistral);
    CHECK(onion_gguf::detect_chat_template("...<|User|>...") == onion_gguf::ChatTemplateFamily::DeepSeek);

    const std::vector<onion_gguf::ChatMessage> msgs = {{"system", "Be brief."}, {"user", "Hi"}};
    CHECK(onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::ChatML, msgs).find("<|im_start|>assistant\n") != std::string::npos);
    CHECK(onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Llama3, msgs).find("<|start_header_id|>assistant<|end_header_id|>") != std::string::npos);
    CHECK(onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Gemma, msgs).find("<start_of_turn>model\n") != std::string::npos);
    CHECK(onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::Mistral, msgs).find("[INST] Be brief.\n\nHi [/INST]") != std::string::npos);
    CHECK(onion_gguf::format_chat_messages(onion_gguf::ChatTemplateFamily::DeepSeek, msgs).find("<|User|>Hi<|Assistant|>") != std::string::npos);

    std::cout << "[PASS] Test 5: Modern Sampler (min-p, repeat-penalty, seed) & 5 chat templates verified.\n";
}

void test_completions_endpoint_ram_kv_prefix_cache(const std::string& path) {
    onion_gguf::PipelineConfig pcfg;
    pcfg.model_path = path;
    pcfg.ctx_size = 128;
    pcfg.kv_type = GGML_TYPE_Q8_0;
    pcfg.kv_offload = onion_gguf::TierPolicy::Ram;
    pcfg.use_gpu = true;

    onion_gguf::DoubleBufferedPipeline pipeline(pcfg);
    onion_gguf::GgufTokenizer tokenizer;

    onion_gguf::ServerConfig scfg;
    scfg.port = 0;
    scfg.prefix_cache = true;
    onion_gguf::HttpServer server(scfg, pipeline, tokenizer);
    server.start();
    const uint16_t port = server.bound_port();

    auto post_cmpl = [&](const std::string& prompt_text) {
        const std::string body =
            "{\"prompt\":\"" + prompt_text +
            "\",\"max_tokens\":2,\"temperature\":0.7,\"min_p\":0.05,\"repeat_penalty\":1.1,\"seed\":7}";
        const std::string req =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        return http_exchange(port, req);
    };

    const std::string r1 = post_cmpl("System: You are a C++20 expert. Question: What is RAII?");
    CHECK(r1.find("200 OK") != std::string::npos);
    CHECK(r1.find("\"object\":\"text_completion\"") != std::string::npos);
    CHECK(r1.find("\"cached_tokens\":0") != std::string::npos);

    const std::string r2 = post_cmpl("System: You are a C++20 expert. Question: What is io_uring?");
    CHECK(r2.find("200 OK") != std::string::npos);
    CHECK(r2.find("\"cached_tokens\":0") == std::string::npos);  // Must reuse shared prefix > 0

    server.stop();
    std::cout << "[PASS] Test 6: POST /v1/completions + pinned RAM KV prefix reuse on "
              << pipeline.backend_name() << " verified.\n";
}

void test_kv_snapshot_persistence_and_probe(const std::string& path) {
    const size_t fds_before = count_open_fds();
    const std::string kv_dir = "/tmp/onion_gguf_kv_persist_test";
    std::filesystem::remove_all(kv_dir);

    struct DirCleanup {
        std::string dir;
        ~DirCleanup() { std::filesystem::remove_all(dir); }
    } cleanup{kv_dir};

    // 1. Storage speed probe on /tmp
    const double mbps = onion_gguf::probe_storage_read_mbps(kv_dir, 1024ULL * 1024ULL);
    CHECK(mbps > 0.0);

    // 2. Export real KvSnapshot from pipeline and persist to disk
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = path;
    cfg.ctx_size = 64;
    cfg.kv_type = GGML_TYPE_Q8_0;
    cfg.use_gpu = true;

    const std::vector<int32_t> prefix = {1, 2, 3, 4, 5, 6};
    const std::string model_key = "qwen2:4:64:q8_0";
    onion_gguf::KvSnapshot snap_out;
    std::vector<float> logits_ref;
    {
        onion_gguf::DoubleBufferedPipeline p1(cfg);
        std::vector<float> tmp_logits;
        onion_gguf::TelemetryReport rep;
        for (size_t i = 0; i < prefix.size(); ++i) {
            p1.run_token_step(prefix[i], static_cast<int32_t>(i), tmp_logits, rep);
        }
        snap_out = p1.export_kv_snapshot(prefix.size());
        CHECK(snap_out.tokens == prefix);
        p1.run_token_step(7, static_cast<int32_t>(prefix.size()), logits_ref, rep);
    }

    std::string saved_path;
    CHECK(onion_gguf::save_kv_snapshot_file(kv_dir, snap_out, model_key, &saved_path));
    CHECK(!saved_path.empty());

    // 3. Mismatched model_key must fail hash validation cleanly
    onion_gguf::KvSnapshot wrong_snap;
    CHECK(!onion_gguf::load_kv_snapshot_file(kv_dir, "wrong_model_key", wrong_snap));

    // 4. Restore into a fresh pipeline and verify identical next-token logits
    onion_gguf::KvSnapshot snap_in;
    CHECK(onion_gguf::load_kv_snapshot_file(kv_dir, model_key, snap_in));
    CHECK(snap_in.tokens == snap_out.tokens);
    CHECK(snap_in.k_data == snap_out.k_data);
    CHECK(snap_in.v_data == snap_out.v_data);

    {
        onion_gguf::DoubleBufferedPipeline p2(cfg);
        p2.import_kv_snapshot(snap_in, snap_in.tokens.size());
        std::vector<float> logits_restored;
        onion_gguf::TelemetryReport rep;
        p2.run_token_step(7, static_cast<int32_t>(prefix.size()), logits_restored, rep);
        CHECK(logits_restored.size() == logits_ref.size());
        for (size_t i = 0; i < logits_ref.size(); ++i) {
            CHECK(std::fabs(logits_ref[i] - logits_restored[i]) < 1e-4f);
        }
    }

    // 5. Verify ":tools" keyed snapshot coexists cleanly without clobbering base key
    onion_gguf::KvSnapshot tools_snap = snap_out;
    tools_snap.tokens.push_back(99);
    CHECK(onion_gguf::save_kv_snapshot_file(kv_dir, tools_snap, model_key + ":tools"));
    onion_gguf::KvSnapshot tools_loaded;
    CHECK(onion_gguf::load_kv_snapshot_file(kv_dir, model_key + ":tools", tools_loaded));
    CHECK(tools_loaded.tokens.size() == prefix.size() + 1);

    const size_t fds_after = count_open_fds();
    CHECK(fds_after == fds_before);
    std::cout << "[PASS] Test 7: Persistent KV snapshot save/load (probe=" << std::fixed << std::setprecision(1)
              << mbps << " MB/s), prefix-hash validation, and FD balance (" << fds_before << " -> " << fds_after
              << ") verified.\n";
}

}  // namespace

int main() {
    const std::string tmp_path = "/tmp/onion_gguf_synth_phase7.gguf";
    TempFileGuard guard{tmp_path};
    write_test_qwen2_gguf(tmp_path);

    test_prefix_hit_parity(tmp_path, GGML_TYPE_F16);
    test_prefix_hit_parity(tmp_path, GGML_TYPE_Q8_0);
    test_branch_divergence_rewind(tmp_path);
    test_server_prefix_cache_multi_turn(tmp_path);
    test_phase7_leak_audit(tmp_path);
    test_modern_sampler_and_chat_templates();
    test_completions_endpoint_ram_kv_prefix_cache(tmp_path);
    test_kv_snapshot_persistence_and_probe(tmp_path);

    std::cout << "ALL PHASE 7 PREFIX CACHE TESTS PASSED.\n";
    return 0;
}
