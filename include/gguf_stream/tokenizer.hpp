#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gguf_stream {

struct SamplingConfig {
    float temp = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    bool greedy = false;
    uint32_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplingConfig cfg) : cfg_(cfg), rng_(cfg.seed) {}

    [[nodiscard]] int32_t sample(const std::vector<float>& logits);

private:
    SamplingConfig cfg_;
    std::mt19937 rng_;
};

/**
 * Pure C++20 GGUF BPE Tokenizer (GPT-2 / Qwen2 byte-level BPE).
 * Loads vocabulary, BPE merge ranks, and special token IDs directly from .gguf metadata.
 */
class GgufTokenizer {
public:
    GgufTokenizer() = default;
    static GgufTokenizer load_from_gguf(const std::string& path);

    [[nodiscard]] bool empty() const noexcept { return id_to_token_.empty(); }
    [[nodiscard]] size_t vocab_size() const noexcept { return id_to_token_.size(); }
    [[nodiscard]] int32_t bos_id() const noexcept { return bos_id_; }
    [[nodiscard]] int32_t eos_id() const noexcept { return eos_id_; }
    [[nodiscard]] int32_t pad_id() const noexcept { return pad_id_; }
    [[nodiscard]] bool add_bos() const noexcept { return add_bos_; }
    [[nodiscard]] bool has_chat_template() const noexcept { return has_chat_template_; }
    [[nodiscard]] bool is_special(int32_t id) const noexcept;
    [[nodiscard]] bool is_stop_token(int32_t id) const noexcept;

    [[nodiscard]] std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    [[nodiscard]] std::string decode_token(int32_t id, bool skip_special = true) const;
    [[nodiscard]] std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

private:
    std::vector<int32_t> encode_bpe_chunk(const std::string& chunk) const;

    std::vector<std::string> id_to_token_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_set<int32_t> stop_token_ids_;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;
    bool add_bos_ = false;
    bool has_chat_template_ = false;
};

}  // namespace gguf_stream
