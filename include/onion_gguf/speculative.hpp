#pragma once

#include "onion_gguf/pipeline.hpp"
#include "onion_gguf/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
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
    std::vector<float> logits_to_probs(const std::vector<float>& logits) const;
    int32_t sample_from_probs(const std::vector<float>& probs);

    DoubleBufferedPipeline& target_;
    DoubleBufferedPipeline& draft_;
    int draft_steps_ = 4;
    SamplingConfig samp_cfg_;
    std::mt19937 rng_;
};

}  // namespace onion_gguf
