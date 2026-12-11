#include "onion_gguf/runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace onion_gguf {

void Sampler::accept(int32_t token_id) {
    if (cfg_.repeat_last_n <= 0) {
        return;
    }
    recent_tokens_.push_back(token_id);
    while (static_cast<int>(recent_tokens_.size()) > cfg_.repeat_last_n) {
        recent_tokens_.pop_front();
    }
}

std::vector<float> Sampler::compute_probs(const std::vector<float>& logits) const {
    if (logits.empty()) {
        throw std::invalid_argument("Sampler::compute_probs: empty logits");
    }

    const size_t n = logits.size();
    std::vector<float> adjusted = logits;

    // 1. Apply repeat penalty over recent token window
    if (cfg_.repeat_penalty > 1.0f && cfg_.repeat_last_n > 0 && !recent_tokens_.empty()) {
        std::unordered_set<int32_t> seen(recent_tokens_.begin(), recent_tokens_.end());
        for (int32_t tid : seen) {
            if (tid >= 0 && static_cast<size_t>(tid) < n) {
                float& val = adjusted[static_cast<size_t>(tid)];
                val = (val > 0.0f) ? (val / cfg_.repeat_penalty) : (val * cfg_.repeat_penalty);
            }
        }
    }

    std::vector<float> out_probs(n, 0.0f);
    if (is_greedy()) {
        const auto it = std::max_element(adjusted.begin(), adjusted.end());
        out_probs[static_cast<size_t>(std::distance(adjusted.begin(), it))] = 1.0f;
        return out_probs;
    }

    // 2. Top-k candidate selection
    const size_t k = (cfg_.top_k > 0) ? std::min<size_t>(static_cast<size_t>(cfg_.top_k), n) : n;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                      [&](size_t a, size_t b) { return adjusted[a] > adjusted[b]; });

    // 3. Temperature-scaled softmax over top-k
    const float max_logit = adjusted[idx[0]];
    const float inv_t = 1.0f / cfg_.temp;
    std::vector<float> probs(k, 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const float p = std::exp((adjusted[idx[i]] - max_logit) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) {
        out_probs[idx[0]] = 1.0f;
        return out_probs;
    }
    for (float& p : probs) {
        p = static_cast<float>(p / sum);
    }

    // 4. Min-p dynamic filtering (keep tokens with prob >= min_p * max_prob; always keep top-1)
    size_t cutoff = k;
    if (cfg_.min_p > 0.0f && cfg_.min_p < 1.0f) {
        const float threshold = cfg_.min_p * probs[0];
        size_t keep = 1;
        while (keep < cutoff && probs[keep] >= threshold) {
            ++keep;
        }
        cutoff = keep;
    }

    // 5. Top-p nucleus cutoff over surviving candidates
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f && cutoff > 1) {
        double sub_sum = 0.0;
        for (size_t i = 0; i < cutoff; ++i) sub_sum += probs[i];
        if (sub_sum > 0.0) {
            double cum = 0.0;
            for (size_t i = 0; i < cutoff; ++i) {
                cum += probs[i] / sub_sum;
                if (cum >= static_cast<double>(cfg_.top_p)) {
                    cutoff = i + 1;
                    break;
                }
            }
        }
    }

    // 6. Renormalize surviving probabilities into full-vocab distribution
    double final_sum = 0.0;
    for (size_t i = 0; i < cutoff; ++i) {
        final_sum += probs[i];
    }
    if (final_sum <= 0.0) {
        out_probs[idx[0]] = 1.0f;
        return out_probs;
    }
    for (size_t i = 0; i < cutoff; ++i) {
        out_probs[idx[i]] = static_cast<float>(probs[i] / final_sum);
    }
    return out_probs;
}

int32_t Sampler::sample_from_probs(const std::vector<float>& probs) {
    if (probs.empty()) {
        throw std::invalid_argument("Sampler::sample_from_probs: empty probs");
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double u = u01(rng_);
    double cum = 0.0;
    int32_t chosen = static_cast<int32_t>(probs.size() - 1);
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] <= 0.0f) continue;
        cum += probs[i];
        chosen = static_cast<int32_t>(i);
        if (u <= cum) {
            break;
        }
    }
    return chosen;
}

int32_t Sampler::sample(const std::vector<float>& logits) {
    const std::vector<float> probs = compute_probs(logits);
    int32_t tok = 0;
    if (is_greedy()) {
        const auto it = std::max_element(probs.begin(), probs.end());
        tok = static_cast<int32_t>(std::distance(probs.begin(), it));
    } else {
        tok = sample_from_probs(probs);
    }
    accept(tok);
    return tok;
}

}  // namespace onion_gguf
