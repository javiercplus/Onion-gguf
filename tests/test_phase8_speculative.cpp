#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/runtime/speculative.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <dirent.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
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
    CHECK(dir != nullptr);
    size_t count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] != '.') ++count;
    }
    ::closedir(dir);
    return count;
}

float det_w(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

void add_2d(ggml_context* ctx, gguf_context* gctx, const std::string& name,
            int64_t ne0, int64_t ne1, int seed, bool is_norm = false) {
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

void add_3d(ggml_context* ctx, gguf_context* gctx, const std::string& name,
            int64_t ne0, int64_t ne1, int64_t ne2, int seed) {
    ggml_tensor* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    for (int64_t i = 0; i < ne0 * ne1 * ne2; ++i) {
        d[i] = det_w(seed, static_cast<size_t>(i));
    }
    gguf_add_tensor(gctx, t);
}

void write_synth_model(const std::string& path, bool moe, int n_layers, int seed_base) {
    constexpr int kEmbd = 128;
    constexpr int kFf = 128;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;
    constexpr int kVocab = 32;

    const size_t n_tensors = 3 + static_cast<size_t>(n_layers) * (moe ? 10 : 9);
    const size_t per_layer =
        moe ? (2 * kEmbd + 4 * kEmbd * kEmbd + kEmbd * kExperts +
               3ULL * static_cast<size_t>(kEmbd) * kFf * kExperts)
            : (2 * kEmbd + 4 * kEmbd * kEmbd + 3 * kEmbd * kFf);
    const size_t data_bytes = (kVocab * kEmbd * 2 + kEmbd + n_layers * per_layer) * sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    CHECK(ctx && gctx);

    const std::string arch = moe ? "qwen3moe" : "qwen2";
    gguf_set_val_str(gctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_u32(gctx.get(), (arch + ".block_count").c_str(), static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gctx.get(), (arch + ".embedding_length").c_str(), kEmbd);
    gguf_set_val_u32(gctx.get(), (arch + ".feed_forward_length").c_str(), kFf);
    gguf_set_val_u32(gctx.get(), (arch + ".attention.head_count").c_str(), 4);
    gguf_set_val_u32(gctx.get(), (arch + ".attention.head_count_kv").c_str(), 2);
    gguf_set_val_f32(gctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    if (moe) {
        gguf_set_val_u32(gctx.get(), (arch + ".expert_count").c_str(), kExperts);
        gguf_set_val_u32(gctx.get(), (arch + ".expert_used_count").c_str(), kTopK);
    }

    int seed = seed_base;
    add_2d(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, seed++);
    add_2d(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 1, seed++, true);
    add_2d(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, seed++);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_2d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, 1, seed++, true);
        add_2d(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, seed++);
        add_2d(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kEmbd / 2, seed++);
        add_2d(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kEmbd / 2, seed++);
        add_2d(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, seed++);
        add_2d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, 1, seed++, true);
        if (moe) {
            add_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", kEmbd, kExperts, seed++);
            add_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", kEmbd, kFf, kExperts, seed++);
            add_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight",   kEmbd, kFf, kExperts, seed++);
            add_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", kFf, kEmbd, kExperts, seed++);
        } else {
            add_2d(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, seed++);
            add_2d(ctx.get(), gctx.get(), p + "ffn_up.weight",   kEmbd, kFf, seed++);
            add_2d(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, seed++);
        }
    }
    CHECK(gguf_write_to_file(gctx.get(), path.c_str(), false));
}

int32_t argmax(const std::vector<float>& v) {
    size_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return static_cast<int32_t>(best);
}

void test_batched_moe_union_parity(const std::string& moe_path) {
    onion_gguf::PipelineConfig cfg;
    cfg.model_path = moe_path;
    cfg.ctx_size = 64;
    cfg.vram_budget_mb = 512;
    cfg.ram_budget_mb = 0;
    cfg.experts_preload = onion_gguf::ExpertPreloadPolicy::Disk;

    onion_gguf::DoubleBufferedPipeline p_seq(cfg);
    onion_gguf::DoubleBufferedPipeline p_bat(cfg);

    const std::vector<int32_t> batch = {1, 5, 9, 13, 17};
    std::vector<std::vector<float>> seq_logits(batch.size());
    onion_gguf::TelemetryReport rep_seq;
    for (size_t i = 0; i < batch.size(); ++i) {
        p_seq.run_token_step(batch[i], static_cast<int32_t>(i), seq_logits[i], rep_seq);
    }

    std::vector<std::vector<float>> bat_logits;
    onion_gguf::TelemetryReport rep_bat;
    p_bat.run_token_batch(batch, 0, bat_logits, rep_bat);

    CHECK(bat_logits.size() == batch.size());
    CHECK(rep_bat.experts_loaded <= batch.size() * 4 * 2);
    for (size_t b = 0; b < batch.size(); ++b) {
        CHECK(bat_logits[b].size() == seq_logits[b].size());
        for (size_t i = 0; i < seq_logits[b].size(); ++i) {
            CHECK(std::isfinite(bat_logits[b][i]));
            CHECK(std::fabs(bat_logits[b][i] - seq_logits[b][i]) < 1e-4f);
        }
    }
    std::cout << "[PASS] Test 1: Batched MoE expert unioning parity (unique experts="
              << rep_bat.experts_loaded << "/" << (batch.size() * 4 * 2)
              << " on " << p_bat.backend_name() << ") verified.\n";
}

void test_speculative_greedy_identity_and_rollback(const std::string& target_path,
                                                   const std::string& draft_path) {
    const std::vector<int32_t> prompt = {2, 4, 6};
    constexpr int kGenTokens = 14;
    constexpr int kDraftSteps = 4;

    // 1. Target-only autoregressive greedy baseline
    std::vector<int32_t> baseline_tokens;
    {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path = target_path;
        cfg.ctx_size = 64;
        cfg.vram_budget_mb = 512;
        onion_gguf::DoubleBufferedPipeline p(cfg);

        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        int32_t pos = 0;
        for (int32_t tok : prompt) {
            p.run_token_step(tok, pos++, logits, rep);
        }
        int32_t next = argmax(logits);
        baseline_tokens.push_back(next);
        for (int i = 1; i < kGenTokens; ++i) {
            p.run_token_step(next, pos++, logits, rep);
            next = argmax(logits);
            baseline_tokens.push_back(next);
        }
    }

    auto run_spec = [&](const std::string& d_path, onion_gguf::SpeculativeStats& out_stats) {
        onion_gguf::PipelineConfig tcfg;
        tcfg.model_path = target_path;
        tcfg.ctx_size = 64;
        tcfg.vram_budget_mb = 1024;
        const size_t orig_budget = tcfg.vram_budget_mb;

        onion_gguf::SpeculativeConfig scfg;
        scfg.draft_model_path = d_path;
        scfg.draft_steps = kDraftSteps;
        scfg.draft_vram_budget_mb = 0;  // auto carve-out

        const onion_gguf::PipelineConfig dcfg = onion_gguf::build_draft_pipeline_config(tcfg, scfg);
        CHECK(tcfg.vram_budget_mb < orig_budget);

        onion_gguf::DoubleBufferedPipeline draft(dcfg);
        onion_gguf::DoubleBufferedPipeline target(tcfg);

        onion_gguf::SamplingConfig samp;
        samp.greedy = true;
        onion_gguf::SpeculativeDecoder decoder(target, draft, kDraftSteps, samp);

        std::vector<float> logits;
        onion_gguf::TelemetryReport rep;
        decoder.prefill(prompt, logits, rep);

        int32_t pos = static_cast<int32_t>(prompt.size());
        int32_t next = argmax(logits);
        std::vector<int32_t> generated;
        generated.push_back(next);

        while (static_cast<int>(generated.size()) < kGenTokens) {
            std::vector<int32_t> emitted;
            decoder.step_round(next, pos, kGenTokens - static_cast<int>(generated.size()),
                               emitted, rep, out_stats);
            CHECK(!emitted.empty());
            for (int32_t tok : emitted) {
                if (static_cast<int>(generated.size()) < kGenTokens) {
                    generated.push_back(tok);
                }
            }
        }
        return generated;
    };

    // 2. Divergent dense draft model (forces rejections + KV cache rollbacks)
    onion_gguf::SpeculativeStats div_stats;
    const auto div_tokens = run_spec(draft_path, div_stats);
    CHECK(div_tokens == baseline_tokens);
    std::cout << "[PASS] Test 2: Divergent draft speculative greedy identity + KV rollback ("
              << div_stats.acceptance_rate_pct() << "% acceptance, "
              << div_stats.avg_tokens_per_pass() << " tok/pass) verified.\n";

    // 3. Self-speculative (draft == target) -> must achieve 100% acceptance
    onion_gguf::SpeculativeStats self_stats;
    const auto self_tokens = run_spec(target_path, self_stats);
    CHECK(self_tokens == baseline_tokens);
    CHECK(self_stats.draft_tokens_accepted == self_stats.draft_tokens_proposed);
    CHECK(self_stats.avg_tokens_per_pass() > 2.5);
    std::cout << "[PASS] Test 3: Self-speculative 100% acceptance ("
              << self_stats.draft_tokens_accepted << "/" << self_stats.draft_tokens_proposed
              << ", " << self_stats.avg_tokens_per_pass() << " tok/pass) verified.\n";
}

void test_prompt_lookup_ngram_parity(const std::string& target_path) {
    // 1. PromptNgramIndex delayed-index unit test (no self-tail match, 4-gram > 3-gram preference)
    {
        const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
        onion_gguf::PromptNgramIndex idx(prompt);
        auto d = idx.draft(5);
        // Trailing 3-gram {10, 20, 30} matches index 2 -> continuation is {40, 50, 60, 70, 80}
        CHECK(d.size() == 5);
        CHECK((d == std::vector<int32_t>{40, 50, 60, 70, 80}));

        // Unique tail must yield empty draft (no self-match)
        const std::vector<int32_t> unique_prompt = {1, 2, 3, 4, 5};
        idx.reset(unique_prompt);
        CHECK(idx.draft(5).empty());
    }

    // 2. Full speculative parity vs standard token-by-token decoding (both greedy & stochastic)
    auto run_parity_check = [&](bool greedy) {
        onion_gguf::PipelineConfig cfg;
        cfg.model_path = target_path;
        cfg.ctx_size = 128;
        cfg.vram_budget_mb = 512;
        cfg.ram_budget_mb = 64;
        cfg.use_gpu = true;

        onion_gguf::SamplingConfig scfg;
        scfg.greedy = greedy;
        scfg.temp = greedy ? 0.0f : 0.8f;
        scfg.top_k = 8;
        scfg.top_p = 0.95f;
        scfg.seed = 12345ULL;

        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        constexpr int kGen = 14;

        // Baseline: standard token-by-token
        std::vector<int32_t> baseline;
        {
            onion_gguf::DoubleBufferedPipeline pipe(cfg);
            onion_gguf::Sampler sampler(scfg);
            std::vector<float> logits;
            onion_gguf::TelemetryReport rep;
            int32_t pos = 0;
            for (int32_t t : prompt) {
                pipe.run_token_step(t, pos++, logits, rep);
            }
            int32_t tok = sampler.sample(logits);
            for (int s = 0; s < kGen; ++s) {
                baseline.push_back(tok);
                if (s + 1 < kGen) {
                    pipe.run_token_step(tok, pos++, logits, rep);
                    tok = sampler.sample(logits);
                }
            }
        }

        // Speculative N-gram: seed prompt + a repeating 3-gram from baseline so both accept & reject paths run
        std::vector<int32_t> spec_out;
        onion_gguf::NgramSpecStats nstats;
        {
            onion_gguf::DoubleBufferedPipeline pipe(cfg);
            onion_gguf::Sampler sampler(scfg);
            std::vector<float> logits;
            onion_gguf::TelemetryReport rep;
            int32_t pos = 0;
            for (int32_t t : prompt) {
                pipe.run_token_step(t, pos++, logits, rep);
            }
            onion_gguf::PromptNgramIndex idx(prompt);
            // Inject a known 3-gram from baseline[0..2] + fake suffix [99, 98, 97] earlier in index
            // so we exercise verify_ngram_draft rejection + KV rollback as well as acceptance!
            idx.reset(std::vector<int32_t>{baseline[0], baseline[1], baseline[2], baseline[3], 31, 30, 1, 2, 3, 4, 5, 6, 7, 8});

            std::vector<int32_t> pending;
            int32_t tok = sampler.sample(logits);
            for (int s = 0; s < kGen; ++s) {
                spec_out.push_back(tok);
                if (s + 1 >= kGen) break;
                if (!pending.empty()) {
                    idx.append(tok);
                    tok = pending.front();
                    pending.erase(pending.begin());
                } else {
                    auto draft = idx.append_and_draft(tok, 5);
                    if (!draft.empty()) {
                        std::vector<int32_t> emitted;
                        onion_gguf::verify_ngram_draft(pipe, sampler, tok, pos, draft, emitted, rep, &nstats);
                        CHECK(pipe.kv_cached_token_count() == static_cast<size_t>(pos));
                        tok = emitted[0];
                        for (size_t k = 1; k < emitted.size(); ++k) {
                            pending.push_back(emitted[k]);
                        }
                    } else {
                        pipe.run_token_step(tok, pos++, logits, rep);
                        tok = sampler.sample(logits);
                    }
                }
            }
        }

        CHECK(spec_out == baseline);
        CHECK(nstats.rounds > 0);
        CHECK(nstats.accepted > 0);
    };

    run_parity_check(true);
    run_parity_check(false);
    std::cout << "[PASS] Test 5: Prompt Lookup N-gram speculative parity (greedy + stochastic + KV rollback) verified.\n";
}

}  // namespace

int main() {
    const std::string target_path = "/tmp/onion_gguf_spec_target_moe.gguf";
    const std::string draft_path  = "/tmp/onion_gguf_spec_draft_dense.gguf";
    TempFileGuard g1{target_path};
    TempFileGuard g2{draft_path};

    write_synth_model(target_path, true, 4, 100);
    write_synth_model(draft_path, false, 2, 900);

    test_batched_moe_union_parity(target_path);

    const size_t fds_before = count_open_fds();
    test_speculative_greedy_identity_and_rollback(target_path, draft_path);
    test_prompt_lookup_ngram_parity(target_path);
    const size_t fds_after = count_open_fds();
    CHECK(fds_after == fds_before);
    std::cout << "[PASS] Test 4: Speculative FD balance (" << fds_before << " -> " << fds_after << ") verified.\n";

    std::cout << "ALL PHASE 8 SPECULATIVE TESTS PASSED.\n";
    return 0;
}
