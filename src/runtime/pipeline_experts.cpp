#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::save_expert_map(const std::string& path) const {
    std::vector<ExpertFreqEntry> entries;
    for (size_t l = 0; l < expert_freq_.size(); ++l) {
        for (size_t e = 0; e < expert_freq_[l].size; ++e) {
            entries.push_back(ExpertFreqEntry{
                static_cast<int>(l),
                static_cast<int>(e),
                expert_freq_[l].counts[e].load(std::memory_order_relaxed)});
        }
    }
    std::stable_sort(entries.begin(), entries.end(), [](const ExpertFreqEntry& a, const ExpertFreqEntry& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });
    ExpertTierCache::save_frequency_map(
        path, index_.hparams().arch, index_.hparams().n_layers, index_.hparams().n_experts,
        profiled_tokens_, entries);
}

bool DoubleBufferedPipeline::promote_hot_experts() {
    if (expert_total_count_ == 0 || profiled_tokens_ == 0 ||
        (expert_vram_budget_ == 0 && expert_ram_budget_ == 0)) {
        return false;
    }

    std::vector<ExpertFreqEntry> entries;
    entries.reserve(expert_total_count_);
    for (size_t l = 0; l < expert_freq_.size(); ++l) {
        for (size_t e = 0; e < expert_freq_[l].size; ++e) {
            entries.push_back(ExpertFreqEntry{
                static_cast<int>(l),
                static_cast<int>(e),
                expert_freq_[l].counts[e].load(std::memory_order_relaxed)});
        }
    }
    std::stable_sort(entries.begin(), entries.end(), [](const ExpertFreqEntry& a, const ExpertFreqEntry& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });

    std::vector<std::pair<int, int>> priority_order;
    priority_order.reserve(entries.size());
    for (const auto& entry : entries) {
        priority_order.emplace_back(entry.layer_idx, entry.expert_id);
    }

    // Release old VRAM/RAM buffers BEFORE allocating ranked cache so peak memory never doubles
    if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_.get());
    }
    expert_cache_ = ExpertTierCache();

    expert_cache_ = ExpertTierCache(compute_backend_.get(),
                                    index_,
                                    reader_,
                                    expert_vram_budget_,
                                    expert_ram_budget_,
                                    expert_cap_bytes_,
                                    is_cuda_ && allow_pinned_dma_,
                                    priority_order,
                                    mmap_file_.data());

    expert_vram_count_ = expert_cache_.vram_expert_count();
    expert_ram_count_  = expert_cache_.ram_expert_count();
    expert_vram_bytes_ = expert_cache_.vram_bytes();
    expert_ram_bytes_  = expert_cache_.ram_bytes();
    expert_ram_pinned_ = expert_cache_.ram_pinned();
    total_vram_bytes_  = base_vram_bytes_ + vram_cache_.vram_bytes() + expert_cache_.vram_bytes();
    calibrated_tokens_ = profiled_tokens_;

    if (!expert_map_save_path_.empty()) {
        ExpertTierCache::save_frequency_map(
            expert_map_save_path_, index_.hparams().arch,
            index_.hparams().n_layers, index_.hparams().n_experts,
            calibrated_tokens_, entries);
    }
    return true;
}

size_t DoubleBufferedPipeline::rebalance_hot_experts(size_t max_swaps, uint64_t min_hit_margin) {
    if (expert_total_count_ == 0 || expert_vram_count_ == 0 || max_swaps == 0) {
        return 0;
    }
    std::vector<std::vector<uint64_t>> snapshot(expert_freq_.size());
    for (size_t l = 0; l < expert_freq_.size(); ++l) {
        const size_t n = expert_freq_[l].size;
        snapshot[l].resize(n);
        for (size_t e = 0; e < n; ++e) {
            snapshot[l][e] = expert_freq_[l].counts[e].load(std::memory_order_relaxed);
        }
    }
    const auto res = expert_cache_.rebalance_hot_experts(
        compute_backend_.get(),
        index_,
        reader_,
        snapshot,
        mmap_file_.data(),
        is_cuda_ && allow_pinned_dma_,
        max_swaps,
        min_hit_margin);
    if (res.swapped > 0) {
        total_expert_swaps_ += res.swapped;
        if (verbose_) {
            std::cerr << "[DynamicExpertCache] promoted " << res.swapped
                      << " hot experts into VRAM in " << std::fixed << std::setprecision(2)
                      << res.elapsed_ms << " ms (total swaps=" << total_expert_swaps_ << ")\n"
                      << std::flush;
        }
    }
    return res.swapped;
}

}  // namespace onion_gguf
