#include "gguf_stream/tokenizer.hpp"

#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace gguf_stream {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

struct ByteUnicodeTables {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    ByteUnicodeTables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : (256U + extra++);
            const std::string u = codepoint_to_utf8(cp);
            byte_to_utf8[static_cast<size_t>(b)] = u;
            utf8_to_byte.emplace(u, static_cast<uint8_t>(b));
        }
    }
};

const ByteUnicodeTables& byte_tables() {
    static const ByteUnicodeTables tables;
    return tables;
}

std::vector<std::string> split_utf8_chars(const std::string& s) {
    std::vector<std::string> chars;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if ((c & 0x80) == 0) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        len = std::min(len, s.size() - i);
        chars.push_back(s.substr(i, len));
        i += len;
    }
    return chars;
}

int32_t get_i32_kv(const gguf_context* ctx, const char* key, int32_t fallback) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return fallback;
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_UINT32: return static_cast<int32_t>(gguf_get_val_u32(ctx, idx));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, idx);
        case GGUF_TYPE_UINT64: return static_cast<int32_t>(gguf_get_val_u64(ctx, idx));
        case GGUF_TYPE_INT64:  return static_cast<int32_t>(gguf_get_val_i64(ctx, idx));
        default:               return fallback;
    }
}

}  // namespace

int32_t Sampler::sample(const std::vector<float>& logits) {
    if (logits.empty()) {
        throw std::invalid_argument("Sampler::sample: empty logits");
    }
    if (cfg_.greedy || cfg_.temp <= 0.0f) {
        const auto it = std::max_element(logits.begin(), logits.end());
        return static_cast<int32_t>(std::distance(logits.begin(), it));
    }

    const size_t n = logits.size();
    const size_t k = (cfg_.top_k > 0) ? std::min<size_t>(static_cast<size_t>(cfg_.top_k), n) : n;

    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                      [&](int32_t a, int32_t b) {
                          return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
                      });

    const float max_logit = logits[static_cast<size_t>(idx[0])];
    std::vector<float> probs(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const float scaled = (logits[static_cast<size_t>(idx[i])] - max_logit) / cfg_.temp;
        const float p = std::exp(scaled);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) {
        return idx[0];
    }
    for (float& p : probs) {
        p = static_cast<float>(p / sum);
    }

    // Apply top-p nucleus cutoff
    size_t cutoff = k;
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= cfg_.top_p) {
                cutoff = i + 1;
                break;
            }
        }
    }

    std::discrete_distribution<size_t> dist(probs.begin(), probs.begin() + static_cast<std::ptrdiff_t>(cutoff));
    return idx[dist(rng_)];
}

GgufTokenizer GgufTokenizer::load_from_gguf(const std::string& path) {
    gguf_context_ptr ctx(gguf_init_from_file(path.c_str(), {true, nullptr}));
    if (!ctx) {
        throw std::runtime_error("GgufTokenizer: failed to open " + path);
    }

    GgufTokenizer tok;
    const int64_t tokens_key = gguf_find_key(ctx.get(), "tokenizer.ggml.tokens");
    if (tokens_key < 0 || gguf_get_kv_type(ctx.get(), tokens_key) != GGUF_TYPE_ARRAY) {
        return tok;
    }

    const size_t n_vocab = gguf_get_arr_n(ctx.get(), tokens_key);
    tok.id_to_token_.reserve(n_vocab);
    tok.token_to_id_.reserve(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        std::string s = gguf_get_arr_str(ctx.get(), tokens_key, i);
        tok.token_to_id_.emplace(s, static_cast<int32_t>(i));
        tok.id_to_token_.push_back(std::move(s));
    }

    const int64_t types_key = gguf_find_key(ctx.get(), "tokenizer.ggml.token_type");
    if (types_key >= 0 && gguf_get_kv_type(ctx.get(), types_key) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_n(ctx.get(), types_key) == n_vocab) {
        const int32_t* raw = static_cast<const int32_t*>(gguf_get_arr_data(ctx.get(), types_key));
        tok.token_types_.assign(raw, raw + n_vocab);
        for (size_t i = 0; i < n_vocab; ++i) {
            if (tok.token_types_[i] == 3 || tok.token_types_[i] == 4) {
                if (!tok.id_to_token_[i].empty()) {
                    tok.special_tokens_.emplace_back(tok.id_to_token_[i], static_cast<int32_t>(i));
                }
            }
        }
        std::sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    const int64_t merges_key = gguf_find_key(ctx.get(), "tokenizer.ggml.merges");
    if (merges_key >= 0 && gguf_get_kv_type(ctx.get(), merges_key) == GGUF_TYPE_ARRAY) {
        const size_t n_merges = gguf_get_arr_n(ctx.get(), merges_key);
        tok.merge_ranks_.reserve(n_merges);
        for (size_t i = 0; i < n_merges; ++i) {
            tok.merge_ranks_.emplace(gguf_get_arr_str(ctx.get(), merges_key, i), static_cast<int>(i));
        }
    }

    tok.bos_id_ = get_i32_kv(ctx.get(), "tokenizer.ggml.bos_token_id", -1);
    tok.eos_id_ = get_i32_kv(ctx.get(), "tokenizer.ggml.eos_token_id", -1);
    tok.pad_id_ = get_i32_kv(ctx.get(), "tokenizer.ggml.pad_token_id", -1);

    if (const int64_t add_bos_key = gguf_find_key(ctx.get(), "tokenizer.ggml.add_bos_token");
        add_bos_key >= 0 && gguf_get_kv_type(ctx.get(), add_bos_key) == GGUF_TYPE_BOOL) {
        tok.add_bos_ = gguf_get_val_bool(ctx.get(), add_bos_key);
    }

    tok.has_chat_template_ = (gguf_find_key(ctx.get(), "tokenizer.chat_template") >= 0);

    if (tok.eos_id_ >= 0) {
        tok.stop_token_ids_.insert(tok.eos_id_);
    }
    for (const char* stop_str : {"<|im_end|>", "<|eot_id|>", "<|endoftext|>"}) {
        if (const auto it = tok.token_to_id_.find(stop_str); it != tok.token_to_id_.end()) {
            tok.stop_token_ids_.insert(it->second);
        }
    }

    return tok;
}

bool GgufTokenizer::is_stop_token(int32_t id) const noexcept {
    return stop_token_ids_.find(id) != stop_token_ids_.end();
}

bool GgufTokenizer::is_special(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) {
        return false;
    }
    if (id == bos_id_ || id == eos_id_ || id == pad_id_) {
        return true;
    }
    if (static_cast<size_t>(id) < token_types_.size()) {
        const int32_t t = token_types_[static_cast<size_t>(id)];
        return t == 3 || t == 4;
    }
    return false;
}

std::vector<int32_t> GgufTokenizer::encode_bpe_chunk(const std::string& chunk) const {
    if (chunk.empty()) {
        return {};
    }
    const auto& tables = byte_tables();
    std::vector<std::string> word;
    word.reserve(chunk.size());
    for (unsigned char b : chunk) {
        word.push_back(tables.byte_to_utf8[b]);
    }

    while (word.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_pos = word.size();

        for (size_t i = 0; i + 1 < word.size(); ++i) {
            const std::string pair = word[i] + " " + word[i + 1];
            const auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_pos == word.size()) {
            break;
        }
        word[best_pos] += word[best_pos + 1];
        word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(word.size());
    for (const auto& piece : word) {
        if (const auto it = token_to_id_.find(piece); it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte-level fallback
            for (const auto& ch : split_utf8_chars(piece)) {
                if (const auto bit = token_to_id_.find(ch); bit != token_to_id_.end()) {
                    ids.push_back(bit->second);
                }
            }
        }
    }
    return ids;
}

std::vector<int32_t> GgufTokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> result;
    if (add_bos_ && bos_id_ >= 0) {
        result.push_back(bos_id_);
    }
    if (text.empty() || empty()) {
        return result;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        bool matched_special = false;
        if (allow_special) {
            for (const auto& [sp, sid] : special_tokens_) {
                if (text.compare(pos, sp.size(), sp) == 0) {
                    if (pos > plain_start) {
                        auto ids = encode_bpe_chunk(text.substr(plain_start, pos - plain_start));
                        result.insert(result.end(), ids.begin(), ids.end());
                    }
                    result.push_back(sid);
                    pos += sp.size();
                    plain_start = pos;
                    matched_special = true;
                    break;
                }
            }
        }
        if (!matched_special) {
            ++pos;
        }
    }
    if (pos > plain_start) {
        auto ids = encode_bpe_chunk(text.substr(plain_start, pos - plain_start));
        result.insert(result.end(), ids.begin(), ids.end());
    }
    return result;
}

std::string GgufTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) {
        return "";
    }
    if (skip_special && is_special(id)) {
        return "";
    }
    const std::string& piece = id_to_token_[static_cast<size_t>(id)];
    if (is_special(id)) {
        return piece;
    }
    const auto& tables = byte_tables();
    std::string out;
    for (const auto& ch : split_utf8_chars(piece)) {
        if (const auto it = tables.utf8_to_byte.find(ch); it != tables.utf8_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
    }
    return out;
}

std::string GgufTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id, skip_special);
    }
    return out;
}

}  // namespace gguf_stream
