#include "onion_gguf/speculative.hpp"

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
    , samp_cfg_(sampling_cfg)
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

std::vector<float> SpeculativeDecoder::logits_to_probs(const std::vector<float>& logits) const {
    const size_t n = logits.size();
    std::vector<float> probs(n, 0.0f);
    if (n == 0) {
        return probs;
    }
    if (samp_cfg_.greedy || samp_cfg_.temp <= 0.0f) {
        probs[static_cast<size_t>(argmax_token(logits))] = 1.0f;
        return probs;
    }

    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    const size_t k = (samp_cfg_.top_k > 0 && static_cast<size_t>(samp_cfg_.top_k) < n)
                         ? static_cast<size_t>(samp_cfg_.top_k)
                         : n;
    std::partial_sort(idx.begin(), idx.begin() + static_cast<ptrdiff_t>(k), idx.end(),
                      [&](size_t a, size_t b) { return logits[a] > logits[b]; });

    const float inv_t = 1.0f / samp_cfg_.temp;
    const float max_l = logits[idx[0]];
    float sum = 0.0f;
    for (size_t i = 0; i < k; ++i) {
        const float p = std::exp((logits[idx[i]] - max_l) * inv_t);
        probs[idx[i]] = p;
        sum += p;
    }
    if (sum <= 0.0f) {
        probs[idx[0]] = 1.0f;
        return probs;
    }
    const float inv_sum = 1.0f / sum;
    float cum = 0.0f;
    size_t cutoff = k;
    for (size_t i = 0; i < k; ++i) {
        probs[idx[i]] *= inv_sum;
        cum += probs[idx[i]];
        if (samp_cfg_.top_p > 0.0f && samp_cfg_.top_p < 1.0f && cum >= samp_cfg_.top_p) {
            cutoff = i + 1;
            break;
        }
    }
    float renorm = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        renorm += probs[idx[i]];
    }
    for (size_t i = cutoff; i < k; ++i) {
        probs[idx[i]] = 0.0f;
    }
    if (renorm > 0.0f) {
        for (size_t i = 0; i < cutoff; ++i) {
            probs[idx[i]] /= renorm;
        }
    }
    return probs;
}

int32_t SpeculativeDecoder::sample_from_probs(const std::vector<float>& probs) {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float u = dist(rng_);
    float cum = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (u <= cum) {
            return static_cast<int32_t>(i);
        }
    }
    return static_cast<int32_t>(probs.empty() ? 0 : probs.size() - 1);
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
    const bool greedy = samp_cfg_.greedy || samp_cfg_.temp <= 0.0f;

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
                draft_probs[static_cast<size_t>(i)] = logits_to_probs(d_logits);
                d_tok = sample_from_probs(draft_probs[static_cast<size_t>(i)]);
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
            const std::vector<float> p = logits_to_probs(target_logits[static_cast<size_t>(i)]);
            const std::vector<float>& q = draft_probs[static_cast<size_t>(i)];
            const float px = p[static_cast<size_t>(d_tok)];
            const float qx = std::max(q[static_cast<size_t>(d_tok)], 1e-12f);
            const float accept_prob = std::min(1.0f, px / qx);
            if (u01(rng_) <= accept_prob) {
                out_emitted.push_back(d_tok);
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
                    final_tok = sample_from_probs(res);
                } else {
                    final_tok = sample_from_probs(p);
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
            final_tok = sample_from_probs(logits_to_probs(target_logits[static_cast<size_t>(K)]));
        }
    }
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

}  // namespace onion_gguf
