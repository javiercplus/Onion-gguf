#include "onion_gguf/runtime/speculative.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace onion_gguf {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int64_t infer_draft_kv_dim(const GgufIndex& idx) {
    for (const auto& layer : idx.layers()) {
        for (const auto& t : layer.tensors) {
            if (t.name.ends_with(".attn_k.weight")) {
                return t.ne[1];
            }
        }
    }
    const auto& hp = idx.hparams();
    const int64_t n_head = std::max<int64_t>(1, hp.n_head);
    const int64_t n_kv   = hp.n_head_kv > 0 ? hp.n_head_kv : n_head;
    if (hp.key_length > 0) {
        return static_cast<int64_t>(hp.key_length) * n_kv;
    }
    return (std::max<int64_t>(1, hp.n_embd) / n_head) * n_kv;
}

}  // namespace

size_t estimate_draft_vram_mb(const std::string& draft_model_path,
                              size_t ctx_size,
                              ggml_type kv_type) {
    const GgufIndex idx = GgufIndex::load(draft_model_path, kMinVramTensorAlignment);
    size_t layers_vram = 0;
    for (const auto& l : idx.layers()) {
        layers_vram += l.total_vram_bytes;
    }
    const int64_t kv_dim = infer_draft_kv_dim(idx);
    const size_t kv_row = ggml_row_size(kv_type, kv_dim);
    const size_t kv_per_tensor = align_up_size(kv_row * ctx_size + 4096, kMinVramTensorAlignment);
    const size_t kv_bytes = static_cast<size_t>(std::max(1, idx.hparams().n_layers)) * 2ULL * kv_per_tensor;

    const size_t total_bytes =
        idx.resident_vram_bytes() +
        layers_vram +
        2ULL * idx.max_layer_vram_bytes() +
        kv_bytes +
        96ULL * 1024ULL * 1024ULL;  // scratch headroom

    return (total_bytes + (1024ULL * 1024ULL) - 1ULL) / (1024ULL * 1024ULL);
}

PipelineConfig build_draft_pipeline_config(PipelineConfig& target_cfg,
                                           const SpeculativeConfig& spec_cfg) {
    const size_t draft_mb =
        spec_cfg.draft_vram_budget_mb > 0
            ? spec_cfg.draft_vram_budget_mb
            : estimate_draft_vram_mb(spec_cfg.draft_model_path, target_cfg.ctx_size, target_cfg.kv_type);

    if (target_cfg.vram_budget_mb > draft_mb + 256) {
        target_cfg.vram_budget_mb -= draft_mb;
    }

    PipelineConfig dcfg;
    dcfg.model_path = spec_cfg.draft_model_path;
    dcfg.vram_budget_mb = draft_mb;
    dcfg.ram_budget_mb = 0;  // Draft model lives 100% in VRAM
    dcfg.weights_tier = TierPolicy::Vram;
    dcfg.experts_preload = ExpertPreloadPolicy::Vram;
    dcfg.ctx_size = target_cfg.ctx_size;
    dcfg.kv_type = target_cfg.kv_type;
    dcfg.kv_offload = TierPolicy::Vram;
    dcfg.kv_offload_mode = KvOffloadMode::Vram;
    dcfg.use_gpu = target_cfg.use_gpu;
    dcfg.gpu_device = target_cfg.gpu_device;
    dcfg.backend = target_cfg.backend;
    dcfg.flash_attn = target_cfg.flash_attn;
    dcfg.pinned_dma = target_cfg.pinned_dma;
    dcfg.n_threads = target_cfg.n_threads;
    dcfg.expert_profile_tokens = 0;
    return dcfg;
}

SpeculativeDecoder::SpeculativeDecoder(DoubleBufferedPipeline& target,
                                       DoubleBufferedPipeline& draft,
                                       int draft_steps,
                                       const SamplingConfig& sampling_cfg)
    : target_(target)
    , draft_(draft)
    , draft_steps_(std::max(1, draft_steps))
    , sampler_(sampling_cfg)
    , rng_(sampling_cfg.seed) {
    const int t_vocab = target_.index().hparams().n_vocab;
    const int d_vocab = draft_.index().hparams().n_vocab;
    if (t_vocab > 0 && d_vocab > 0 && t_vocab != d_vocab) {
        throw std::invalid_argument(
            "SpeculativeDecoder: draft vocab_size (" + std::to_string(d_vocab) +
            ") does not match target vocab_size (" + std::to_string(t_vocab) + ")");
    }
}

int32_t SpeculativeDecoder::argmax_token(const std::vector<float>& logits) {
    if (logits.empty()) {
        return 0;
    }
    size_t best = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<int32_t>(best);
}

void SpeculativeDecoder::prefill(std::span<const int32_t> prompt_tokens,
                                 std::vector<float>& out_target_logits,
                                 TelemetryReport& out_target_rep) {
    if (prompt_tokens.empty()) {
        return;
    }
    // Prefill draft pipeline
    std::vector<float> draft_logits;
    TelemetryReport draft_rep;
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        draft_.run_token_step(prompt_tokens[i], static_cast<int32_t>(i), draft_logits, draft_rep);
    }

    // Prefill target pipeline using batched expert unioning
    std::vector<std::vector<float>> batch_logits;
    target_.run_token_batch(prompt_tokens, 0, batch_logits, out_target_rep);
    out_target_logits = std::move(batch_logits.back());
}

void SpeculativeDecoder::step_round(int32_t& last_token,
                                    int32_t& cur_pos,
                                    int max_emit,
                                    std::vector<int32_t>& out_emitted,
                                    TelemetryReport& out_target_rep,
                                    SpeculativeStats& stats) {
    out_emitted.clear();
    const size_t ctx_limit = std::min(target_.ctx_size(), draft_.ctx_size());
    const int avail_ctx = static_cast<int>(ctx_limit) - cur_pos - 1;
    if (avail_ctx <= 0 || max_emit <= 0) {
        return;
    }

    // Effective K so batch size K + 1 fits within ctx_size and max_emit
    const int K = std::min({draft_steps_, avail_ctx, std::max(1, max_emit - 1)});
    const bool greedy = sampler_.is_greedy();

    // 1. Draft K tokens on the 100% VRAM-resident draft pipeline
    std::vector<int32_t> draft_tokens(static_cast<size_t>(K));
    std::vector<std::vector<float>> draft_probs;
    if (!greedy) {
        draft_probs.resize(static_cast<size_t>(K));
    }

    const auto d_t0 = Clock::now();
    {
        int32_t d_tok = last_token;
        int32_t d_pos = cur_pos;
        std::vector<float> d_logits;
        TelemetryReport d_rep;
        for (int i = 0; i < K; ++i) {
            draft_.run_token_step(d_tok, d_pos++, d_logits, d_rep);
            if (greedy) {
                d_tok = argmax_token(d_logits);
            } else {
                draft_probs[static_cast<size_t>(i)] = sampler_.compute_probs(d_logits);
                d_tok = sampler_.sample_from_probs(draft_probs[static_cast<size_t>(i)]);
            }
            draft_tokens[static_cast<size_t>(i)] = d_tok;
        }
    }
    const auto d_t1 = Clock::now();
    stats.draft_ms += elapsed_ms(d_t0, d_t1);
    stats.draft_tokens_proposed += static_cast<size_t>(K);

    // 2. Verify [last_token, draft_0, ..., draft_{K-1}] in a single batched target pass
    std::vector<int32_t> verify_batch;
    verify_batch.reserve(static_cast<size_t>(K + 1));
    verify_batch.push_back(last_token);
    for (int i = 0; i < K; ++i) {
        verify_batch.push_back(draft_tokens[static_cast<size_t>(i)]);
    }

    std::vector<std::vector<float>> target_logits;
    const auto v_t0 = Clock::now();
    target_.run_token_batch(verify_batch, cur_pos, target_logits, out_target_rep);
    const auto v_t1 = Clock::now();
    stats.verify_ms += elapsed_ms(v_t0, v_t1);
    ++stats.verification_passes;

    // 3. Exact acceptance / rejection sampling
    int accepted = 0;
    int32_t final_tok = 0;
    bool rejected = false;
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    for (int i = 0; i < K; ++i) {
        const int32_t d_tok = draft_tokens[static_cast<size_t>(i)];
        if (greedy) {
            const int32_t t_tok = argmax_token(target_logits[static_cast<size_t>(i)]);
            if (t_tok == d_tok) {
                out_emitted.push_back(d_tok);
                ++accepted;
            } else {
                final_tok = t_tok;
                rejected = true;
                break;
            }
        } else {
            const std::vector<float> p = sampler_.compute_probs(target_logits[static_cast<size_t>(i)]);
            const std::vector<float>& q = draft_probs[static_cast<size_t>(i)];
            const float px = p[static_cast<size_t>(d_tok)];
            const float qx = std::max(q[static_cast<size_t>(d_tok)], 1e-12f);
            const float accept_prob = std::min(1.0f, px / qx);
            if (u01(rng_) <= accept_prob) {
                out_emitted.push_back(d_tok);
                sampler_.accept(d_tok);
                ++accepted;
            } else {
                // Sample from normalized residual distribution max(0, p - q)
                std::vector<float> res(p.size(), 0.0f);
                float res_sum = 0.0f;
                for (size_t v = 0; v < p.size(); ++v) {
                    const float diff = std::max(0.0f, p[v] - q[v]);
                    res[v] = diff;
                    res_sum += diff;
                }
                if (res_sum > 0.0f) {
                    for (float& v : res) v /= res_sum;
                    final_tok = sampler_.sample_from_probs(res);
                } else {
                    final_tok = sampler_.sample_from_probs(p);
                }
                rejected = true;
                break;
            }
        }
    }

    if (!rejected) {
        // All K draft tokens accepted -> emit bonus token from target_logits[K]
        if (greedy) {
            final_tok = argmax_token(target_logits[static_cast<size_t>(K)]);
        } else {
            final_tok = sampler_.sample_from_probs(sampler_.compute_probs(target_logits[static_cast<size_t>(K)]));
        }
    }
    sampler_.accept(final_tok);
    out_emitted.push_back(final_tok);

    // 4. Exact KV cache rollback & draft/target synchronization
    // Valid KV positions are 0 .. cur_pos + accepted (total count = cur_pos + accepted + 1).
    const size_t new_kv_len = static_cast<size_t>(cur_pos + accepted + 1);
    target_.truncate_kv_cache(new_kv_len);
    if (accepted == K) {
        // Draft had 0 .. cur_pos + K - 1; sync draft_{K-1} at pos = cur_pos + K so both have new_kv_len
        std::vector<float> sync_logits;
        TelemetryReport sync_rep;
        draft_.run_token_step(draft_tokens[static_cast<size_t>(K - 1)], cur_pos + K, sync_logits, sync_rep);
    } else {
        draft_.truncate_kv_cache(new_kv_len);
    }

    stats.draft_tokens_accepted += static_cast<size_t>(accepted);
    stats.total_tokens_emitted += out_emitted.size();
    last_token = final_tok;
    cur_pos = static_cast<int32_t>(new_kv_len);
}

namespace {

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

uint64_t PromptNgramIndex::hash3(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t h = splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(a)));
    h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(b)));
    return splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(c)));
}

uint64_t PromptNgramIndex::hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = hash3(a, b, c);
    return splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(d)));
}

void PromptNgramIndex::reset(std::span<const int32_t> prompt_tokens) {
    tokens_.assign(prompt_tokens.begin(), prompt_tokens.end());
    map3_.clear();
    map4_.clear();
    indexed_end_ = 0;
    if (!tokens_.empty()) {
        // Index all n-grams strictly before the current tail (up to tokens_.size() - 1)
        const size_t limit = tokens_.size() - 1;
        for (size_t end = 2; end < limit; ++end) {
            map3_[hash3(tokens_[end - 2], tokens_[end - 1], tokens_[end])] = end;
            if (end >= 3) {
                map4_[hash4(tokens_[end - 3], tokens_[end - 2], tokens_[end - 1], tokens_[end])] = end;
            }
        }
        indexed_end_ = limit;
    }
}

void PromptNgramIndex::index_tail_delayed() {
    if (tokens_.size() <= 1) {
        return;
    }
    const size_t limit = tokens_.size() - 1;
    while (indexed_end_ < limit) {
        const size_t end = indexed_end_;
        if (end >= 2) {
            map3_[hash3(tokens_[end - 2], tokens_[end - 1], tokens_[end])] = end;
        }
        if (end >= 3) {
            map4_[hash4(tokens_[end - 3], tokens_[end - 2], tokens_[end - 1], tokens_[end])] = end;
        }
        ++indexed_end_;
    }
}

void PromptNgramIndex::append(int32_t tok) {
    tokens_.push_back(tok);
    index_tail_delayed();
}

std::vector<int32_t> PromptNgramIndex::draft(size_t max_draft) const {
    std::vector<int32_t> out;
    if (max_draft == 0 || tokens_.size() < 3) {
        return out;
    }

    const size_t n = tokens_.size();
    size_t match_end = n;

    if (n >= 4) {
        const uint64_t h4 = hash4(tokens_[n - 4], tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]);
        if (const auto it = map4_.find(h4); it != map4_.end()) {
            const size_t e = it->second;
            if (e >= 3 && e + 1 < n &&
                tokens_[e - 3] == tokens_[n - 4] &&
                tokens_[e - 2] == tokens_[n - 3] &&
                tokens_[e - 1] == tokens_[n - 2] &&
                tokens_[e]     == tokens_[n - 1]) {
                match_end = e;
            }
        }
    }

    if (match_end == n) {
        const uint64_t h3 = hash3(tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]);
        if (const auto it = map3_.find(h3); it != map3_.end()) {
            const size_t e = it->second;
            if (e >= 2 && e + 1 < n &&
                tokens_[e - 2] == tokens_[n - 3] &&
                tokens_[e - 1] == tokens_[n - 2] &&
                tokens_[e]     == tokens_[n - 1]) {
                match_end = e;
            }
        }
    }

    if (match_end == n || match_end + 1 >= n) {
        return out;
    }

    const size_t avail = std::min(max_draft, n - (match_end + 1));
    out.reserve(avail);
    for (size_t i = 0; i < avail; ++i) {
        out.push_back(tokens_[match_end + 1 + i]);
    }
    return out;
}

std::vector<int32_t> PromptNgramIndex::append_and_draft(int32_t tok, size_t max_draft) {
    tokens_.push_back(tok);
    index_tail_delayed();
    return draft(max_draft);
}

int verify_ngram_draft(DoubleBufferedPipeline& pipeline,
                       Sampler& sampler,
                       int32_t last_token,
                       int32_t& cur_pos,
                       std::span<const int32_t> draft_tokens,
                       std::vector<int32_t>& out_emitted,
                       TelemetryReport& rep,
                       NgramSpecStats* stats) {
    out_emitted.clear();
    const int avail_ctx = static_cast<int>(pipeline.ctx_size()) - cur_pos - 1;
    const int K = std::min<int>(static_cast<int>(draft_tokens.size()), std::max(0, avail_ctx));
    if (K <= 0) {
        return 0;
    }

    std::vector<int32_t> verify_batch;
    verify_batch.reserve(static_cast<size_t>(K + 1));
    verify_batch.push_back(last_token);
    for (int i = 0; i < K; ++i) {
        verify_batch.push_back(draft_tokens[static_cast<size_t>(i)]);
    }

    const bool has_rec = pipeline.has_recurrent_state();
    std::vector<uint8_t> rec_snap;
    if (has_rec) {
        rec_snap = pipeline.export_recurrent_state();
    }

    std::vector<std::vector<float>> batch_logits;
    pipeline.run_token_batch(verify_batch, cur_pos, batch_logits, rep, /*only_last_logits=*/false);

    int accepted = 0;
    bool rejected = false;
    for (int i = 0; i < K; ++i) {
        const int32_t sampled = sampler.sample(batch_logits[static_cast<size_t>(i)]);
        out_emitted.push_back(sampled);
        if (sampled == draft_tokens[static_cast<size_t>(i)]) {
            ++accepted;
        } else {
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        const int32_t bonus = sampler.sample(batch_logits[static_cast<size_t>(K)]);
        out_emitted.push_back(bonus);
    }

    const size_t new_kv_len = static_cast<size_t>(cur_pos + accepted + 1);
    if (!has_rec) {
        pipeline.truncate_kv_cache(new_kv_len);
    } else if (accepted < K) {
        pipeline.restore_recurrent_checkpoint(static_cast<size_t>(cur_pos), rec_snap);
        std::vector<std::vector<float>> dummy_logits;
        TelemetryReport replay_rep;
        pipeline.run_token_batch(
            std::span<const int32_t>(verify_batch.data(), static_cast<size_t>(accepted + 1)),
            cur_pos,
            dummy_logits,
            replay_rep,
            /*only_last_logits=*/true);
    }

    if (stats) {
        ++stats->rounds;
        stats->proposed += static_cast<size_t>(K);
        stats->accepted += static_cast<size_t>(accepted);
    }
    cur_pos = static_cast<int32_t>(new_kv_len);
    return accepted;
}

}  // namespace onion_gguf
