#pragma once

#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/runtime/sampler.hpp"
#include "onion_gguf/gguf/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace onion_gguf {

struct SpeculativeConfig {
    std::string draft_model_path;
    int draft_steps = 4;               // K speculative tokens per verification pass
    size_t draft_vram_budget_mb = 0;   // 0 = auto carve-out from target --vram-budget
};

struct SpeculativeStats {
    size_t draft_tokens_proposed = 0;
    size_t draft_tokens_accepted = 0;
    size_t verification_passes = 0;
    size_t total_tokens_emitted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;

    [[nodiscard]] double acceptance_rate_pct() const noexcept {
        return draft_tokens_proposed > 0
                   ? (100.0 * static_cast<double>(draft_tokens_accepted) /
                      static_cast<double>(draft_tokens_proposed))
                   : 0.0;
    }

    [[nodiscard]] double avg_tokens_per_pass() const noexcept {
        return verification_passes > 0
                   ? (static_cast<double>(total_tokens_emitted) /
                      static_cast<double>(verification_passes))
                   : 0.0;
    }
};

/**
 * Estimates the exact VRAM (in MiB) required to keep a small dense draft model
 * 100% VRAM-resident (weights + KV cache + ring + scratch headroom).
 */
[[nodiscard]] size_t estimate_draft_vram_mb(const std::string& draft_model_path,
                                            size_t ctx_size,
                                            ggml_type kv_type);

/**
 * Carves out draft_vram_budget_mb from target_cfg.vram_budget_mb (auto-detecting
 * if spec_cfg.draft_vram_budget_mb == 0) and returns a ready-to-construct
 * PipelineConfig for the 100% VRAM-resident draft pipeline.
 */
[[nodiscard]] PipelineConfig build_draft_pipeline_config(PipelineConfig& target_cfg,
                                                         const SpeculativeConfig& spec_cfg);

/**
 * Exact VRAM-resident speculative decoder:
 *   1. Drafts K tokens on the 100% VRAM-pinned draft pipeline.
 *   2. Verifies [last_token, draft_0..draft_{K-1}] in a single batched pass
 *      through the target MoE/dense pipeline (unioning active experts across K+1).
 *   3. Applies exact greedy matching or Leviathan et al. residual rejection
 *      sampling and rolls back both KV caches on the first rejected token.
 */
class SpeculativeDecoder {
public:
    SpeculativeDecoder(DoubleBufferedPipeline& target,
                       DoubleBufferedPipeline& draft,
                       int draft_steps,
                       const SamplingConfig& sampling_cfg);

    // Prefills both draft and target pipelines on prompt_tokens and returns final target logits.
    void prefill(std::span<const int32_t> prompt_tokens,
                 std::vector<float>& out_target_logits,
                 TelemetryReport& out_target_rep);

    // Runs one speculative draft+verify+rollback round starting at cur_pos.
    // Appends 1 .. K+1 verified tokens to out_emitted and advances cur_pos.
    void step_round(int32_t& last_token,
                    int32_t& cur_pos,
                    int max_emit,
                    std::vector<int32_t>& out_emitted,
                    TelemetryReport& out_target_rep,
                    SpeculativeStats& stats);

    [[nodiscard]] int draft_steps() const noexcept { return draft_steps_; }
    [[nodiscard]] size_t draft_vram_bytes() const noexcept { return draft_.vram_usage_bytes(); }

private:
    static int32_t argmax_token(const std::vector<float>& logits);

    DoubleBufferedPipeline& target_;
    DoubleBufferedPipeline& draft_;
    int draft_steps_ = 4;
    Sampler sampler_;
    std::mt19937_64 rng_;
};

/**
 * Zero-VRAM Prompt Lookup N-gram Index (n = 3..4) for IDE code-editing workloads.
 * Maintains a delayed hash index of prior 3-grams and 4-grams across prompt + generated
 * tokens so `append_and_draft()` only matches strictly earlier occurrences.
 */
class PromptNgramIndex {
public:
    PromptNgramIndex() = default;
    explicit PromptNgramIndex(std::span<const int32_t> prompt_tokens) { reset(prompt_tokens); }

    void reset(std::span<const int32_t> prompt_tokens);
    void append(int32_t tok);
    [[nodiscard]] std::vector<int32_t> draft(size_t max_draft) const;
    [[nodiscard]] std::vector<int32_t> append_and_draft(int32_t tok, size_t max_draft);

    [[nodiscard]] size_t size() const noexcept { return tokens_.size(); }

private:
    static uint64_t hash3(int32_t a, int32_t b, int32_t c) noexcept;
    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept;
    void index_tail_delayed();

    std::vector<int32_t> tokens_;
    std::unordered_map<uint64_t, size_t> map3_;
    std::unordered_map<uint64_t, size_t> map4_;
    size_t indexed_end_ = 0;  // Number of prefix tokens whose trailing n-grams are indexed
};

struct NgramSpecStats {
    size_t rounds = 0;
    size_t proposed = 0;
    size_t accepted = 0;
    size_t fallback_steps = 0;

    [[nodiscard]] double acceptance_rate_pct() const noexcept {
        return proposed > 0
                   ? (100.0 * static_cast<double>(accepted) / static_cast<double>(proposed))
                   : 0.0;
    }
};

/**
 * Verifies [last_token, draft_0..draft_{K-1}] in a single batched forward pass,
 * accepts matching tokens sequentially via `sampler` (exact parity with standard
 * sampling), emits 1..K+1 tokens, and rolls back KV / recurrent state on rejection.
 * Returns the number of accepted draft tokens (0..K).
 */
int verify_ngram_draft(DoubleBufferedPipeline& pipeline,
                       Sampler& sampler,
                       int32_t last_token,
                       int32_t& cur_pos,
                       std::span<const int32_t> draft_tokens,
                       std::vector<int32_t>& out_emitted,
                       TelemetryReport& rep,
                       NgramSpecStats* stats = nullptr);

}  // namespace onion_gguf
