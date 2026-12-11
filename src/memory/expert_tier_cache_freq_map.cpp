#include "onion_gguf/memory/expert_tier_cache.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace onion_gguf {

void ExpertTierCache::save_frequency_map(const std::string& path,
                                         const std::string& arch,
                                         int n_layers,
                                         int n_experts,
                                         size_t calibrated_tokens,
                                         const std::vector<ExpertFreqEntry>& entries) {
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("ExpertTierCache::save_frequency_map: failed to open " + path);
    }
    out << "{\n"
        << "  \"arch\": \"" << arch << "\",\n"
        << "  \"n_layers\": " << n_layers << ",\n"
        << "  \"n_experts\": " << n_experts << ",\n"
        << "  \"calibrated_tokens\": " << calibrated_tokens << ",\n"
        << "  \"frequencies\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        out << "    [" << e.layer_idx << ", " << e.expert_id << ", " << e.count << "]"
            << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    if (!out.good()) {
        throw std::runtime_error("ExpertTierCache::save_frequency_map: write error on " + path);
    }
}

std::vector<std::pair<int, int>> ExpertTierCache::load_frequency_map(const std::string& path,
                                                                     size_t& out_calibrated_tokens) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("ExpertTierCache::load_frequency_map: failed to open " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    out_calibrated_tokens = 0;
    if (const size_t pos = text.find("\"calibrated_tokens\""); pos != std::string::npos) {
        const size_t colon = text.find(':', pos);
        if (colon != std::string::npos) {
            size_t p = colon + 1;
            while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) ++p;
            out_calibrated_tokens = static_cast<size_t>(std::strtoull(text.c_str() + p, nullptr, 10));
        }
    }

    std::vector<ExpertFreqEntry> parsed;
    const size_t fpos = text.find("\"frequencies\"");
    if (fpos != std::string::npos) {
        size_t p = text.find('[', fpos);
        if (p != std::string::npos) {
            ++p;  // enter outer array
            while (p < text.size()) {
                while (p < text.size() && text[p] != '[' && text[p] != ']') ++p;
                if (p >= text.size() || text[p] == ']') break;
                ++p;  // enter [layer, expert, count]
                char* end1 = nullptr;
                long l = std::strtol(text.c_str() + p, &end1, 10);
                if (!end1) break;
                p = static_cast<size_t>(end1 - text.c_str());
                while (p < text.size() && (text[p] == ',' || std::isspace(static_cast<unsigned char>(text[p])))) ++p;
                char* end2 = nullptr;
                long e = std::strtol(text.c_str() + p, &end2, 10);
                if (!end2) break;
                p = static_cast<size_t>(end2 - text.c_str());
                while (p < text.size() && (text[p] == ',' || std::isspace(static_cast<unsigned char>(text[p])))) ++p;
                char* end3 = nullptr;
                unsigned long long c = std::strtoull(text.c_str() + p, &end3, 10);
                if (!end3) break;
                p = static_cast<size_t>(end3 - text.c_str());
                while (p < text.size() && text[p] != ']') ++p;
                if (p < text.size()) ++p;
                parsed.push_back(ExpertFreqEntry{static_cast<int>(l), static_cast<int>(e), static_cast<uint64_t>(c)});
            }
        }
    }

    std::stable_sort(parsed.begin(), parsed.end(), [](const ExpertFreqEntry& a, const ExpertFreqEntry& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });

    std::vector<std::pair<int, int>> order;
    order.reserve(parsed.size());
    for (const auto& entry : parsed) {
        order.emplace_back(entry.layer_idx, entry.expert_id);
    }
    return order;
}

}  // namespace onion_gguf
