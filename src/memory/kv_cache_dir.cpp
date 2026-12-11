#include "onion_gguf/memory/kv_cache.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>

namespace onion_gguf {

std::string resolve_model_kv_cache_dir(
    const std::string& base_dir,
    const std::string& model_id,
    const std::string& arch,
    int64_t n_vocab,
    int64_t n_layers,
    int64_t n_embd,
    int64_t n_head_kv,
    ggml_type kv_type) {
    if (base_dir.empty()) {
        return {};
    }
    const std::string key = model_id + "|" + arch + "|" +
                            std::to_string(n_vocab) + "|" +
                            std::to_string(n_layers) + "|" +
                            std::to_string(n_embd) + "|" +
                            std::to_string(n_head_kv) + "|" +
                            std::to_string(static_cast<int>(kv_type));
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    char hex_buf[17];
    std::snprintf(hex_buf, sizeof(hex_buf), "%016llx", static_cast<unsigned long long>(h));

    std::string base_name = std::filesystem::path(model_id).filename().string();
    if (base_name.size() > 5 && base_name.ends_with(".gguf")) {
        base_name.resize(base_name.size() - 5);
    }
    std::string slug;
    slug.reserve(std::min<size_t>(base_name.size(), 48));
    for (unsigned char c : base_name) {
        if (slug.size() >= 48) break;
        if (std::isalnum(c)) {
            slug.push_back(static_cast<char>(std::tolower(c)));
        } else if (c == '-' || c == '_') {
            slug.push_back(static_cast<char>(c));
        } else if (!slug.empty() && slug.back() != '-') {
            slug.push_back('-');
        }
    }
    while (!slug.empty() && (slug.back() == '-' || slug.back() == '_')) {
        slug.pop_back();
    }
    if (slug.empty()) {
        slug = "model";
    }

    return (std::filesystem::path(base_dir) / (slug + "-" + hex_buf)).string();
}

size_t clear_kv_snapshot_dir(const std::string& dir, bool recursive) {
    if (dir.empty()) {
        return 0;
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec || !std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    size_t removed = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            continue;
        }
        if (recursive && entry.is_directory(ec) && !ec) {
            removed += clear_kv_snapshot_dir(entry.path().string(), true);
            std::filesystem::remove(entry.path(), ec);  // remove if empty
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.ends_with(".kvsnap") || fname.ends_with(".kv") ||
            fname.find(".kvsnap.tmp.") != std::string::npos) {
            if (std::filesystem::remove(entry.path(), ec) && !ec) {
                ++removed;
            }
        }
    }
    return removed;
}

size_t kv_snapshot_dir_bytes(const std::string& dir) {
    if (dir.empty()) {
        return 0;
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec || !std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    size_t total = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec || !entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.ends_with(".kvsnap") || fname.ends_with(".kv")) {
            const uint64_t sz = entry.file_size(ec);
            if (!ec) {
                total += static_cast<size_t>(sz);
            }
        }
    }
    return total;
}

}  // namespace onion_gguf
