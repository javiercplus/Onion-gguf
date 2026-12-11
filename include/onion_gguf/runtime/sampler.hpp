#pragma once

#include <cstdint>
#include <deque>
#include <random>
#include <vector>

namespace onion_gguf {

struct SamplingConfig {
    float temp = 0.7f;
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.1f;
    int repeat_last_n = 64;
    bool greedy = false;
    uint64_t seed = 42;
};

/**
 * Modern LLM token sampler supporting:
 *   - Repeat penalty over the last `repeat_last_n` tokens
 *   - Temperature scaling & exact greedy argmax (`greedy || temp <= 0`)
 *   - Top-k truncation
 *   - Min-p dynamic filtering (`prob < min_p * max_prob`)
 *   - Top-p (nucleus) truncation
 *   - Deterministic 64-bit Mersenne Twister (`--seed`)
 */
class Sampler {
public:
    explicit Sampler(SamplingConfig cfg) : cfg_(cfg), rng_(cfg.seed) {}

    [[nodiscard]] int32_t sample(const std::vector<float>& logits);
    [[nodiscard]] std::vector<float> compute_probs(const std::vector<float>& logits) const;
    [[nodiscard]] int32_t sample_from_probs(const std::vector<float>& probs);

    void accept(int32_t token_id);
    void reset_history() noexcept { recent_tokens_.clear(); }

    [[nodiscard]] const SamplingConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] bool is_greedy() const noexcept { return cfg_.greedy || cfg_.temp <= 0.0f; }

private:
    SamplingConfig cfg_;
    std::mt19937_64 rng_;
    std::deque<int32_t> recent_tokens_;
};

}  // namespace onion_gguf
