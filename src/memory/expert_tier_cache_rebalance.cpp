#include "onion_gguf/memory/expert_tier_cache.hpp"
#include "onion_gguf/core/raii.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace onion_gguf {

const ExpertTierCache::VramExpert* ExpertTierCache::find_vram(int layer_idx, int expert_id) const noexcept {
    auto it = vram_map_.find(make_key(layer_idx, expert_id));
    return (it == vram_map_.end()) ? nullptr : &it->second;
}

const ExpertTierCache::RamExpert* ExpertTierCache::find_ram(int layer_idx, int expert_id) const noexcept {
    auto it = ram_map_.find(make_key(layer_idx, expert_id));
    return (it == ram_map_.end()) ? nullptr : &it->second;
}

ExpertTierCache::RebalanceResult ExpertTierCache::rebalance_hot_experts(
    ggml_backend_t backend,
    const GgufIndex& index,
    IoUringReader& reader,
    const std::vector<std::vector<uint64_t>>& hit_counts,
    std::span<const uint8_t* const> mmap_shards,
    bool pin_ram_cuda,
    size_t max_swaps,
    uint64_t min_hit_margin) {
    RebalanceResult res;
    if (!backend || vram_map_.empty() || max_swaps == 0) {
        return res;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& layers = index.layers();

    auto get_hits = [&](int l, int e) -> uint64_t {
        if (l < 0 || static_cast<size_t>(l) >= hit_counts.size()) return 0;
        const auto& row = hit_counts[static_cast<size_t>(l)];
        if (e < 0 || static_cast<size_t>(e) >= row.size()) return 0;
        return row[static_cast<size_t>(e)];
    };

    using ShapeKey = std::tuple<int, int64_t, int64_t, int, int64_t, int64_t, int, int64_t, int64_t>;
    auto shape_of_layer = [&](int l) -> ShapeKey {
        const auto& moe = layers[static_cast<size_t>(l)].moe;
        return ShapeKey{
            static_cast<int>(moe.gate_exps.type), moe.gate_exps.ne[0], moe.gate_exps.ne[1],
            static_cast<int>(moe.up_exps.type),   moe.up_exps.ne[0],   moe.up_exps.ne[1],
            static_cast<int>(moe.down_exps.type), moe.down_exps.ne[0], moe.down_exps.ne[1]};
    };

    struct Candidate {
        int layer_idx = 0;
        int expert_id = 0;
        uint64_t hits = 0;
        ShapeKey shape{};
    };

    std::vector<Candidate> vram_cands;
    vram_cands.reserve(vram_map_.size());
    for (const auto& [key, ve] : vram_map_) {
        (void)ve;
        const int l = static_cast<int>(static_cast<uint32_t>(key >> 32));
        const int e = static_cast<int>(static_cast<uint32_t>(key & 0xFFFFFFFFULL));
        if (l < 0 || static_cast<size_t>(l) >= layers.size() || !layers[static_cast<size_t>(l)].moe.is_moe) {
            continue;
        }
        vram_cands.push_back(Candidate{l, e, get_hits(l, e), shape_of_layer(l)});
    }
    std::stable_sort(vram_cands.begin(), vram_cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.hits != b.hits) return a.hits < b.hits;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });

    std::vector<Candidate> hot_cands;
    for (const auto& layer : layers) {
        if (layer.is_nextn || !layer.moe.is_moe || layer.moe.n_experts <= 0) {
            continue;
        }
        const ShapeKey sk = shape_of_layer(layer.layer_idx);
        for (int e = 0; e < layer.moe.n_experts; ++e) {
            const uint64_t key = make_key(layer.layer_idx, e);
            if (vram_map_.find(key) != vram_map_.end()) {
                continue;
            }
            const uint64_t h = get_hits(layer.layer_idx, e);
            if (h > 0) {
                hot_cands.push_back(Candidate{layer.layer_idx, e, h, sk});
            }
        }
    }
    std::stable_sort(hot_cands.begin(), hot_cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });

    if (vram_cands.empty() || hot_cands.empty()) {
        return res;
    }

    struct SwapPair {
        Candidate hot;
        Candidate cold;
    };
    std::vector<SwapPair> swaps;
    std::vector<bool> vram_used(vram_cands.size(), false);
    for (const auto& hc : hot_cands) {
        if (swaps.size() >= max_swaps) break;
        for (size_t vi = 0; vi < vram_cands.size(); ++vi) {
            if (vram_used[vi]) continue;
            const auto& cc = vram_cands[vi];
            if (hc.shape != cc.shape) continue;
            if (hc.hits >= cc.hits + min_hit_margin) {
                vram_used[vi] = true;
                swaps.push_back(SwapPair{hc, cc});
            }
            break;
        }
    }

    if (swaps.empty()) {
        return res;
    }

    size_t max_slice_io = kDirectIoBlockSize;
    for (const auto& sp : swaps) {
        const auto& moe = layers[static_cast<size_t>(sp.hot.layer_idx)].moe;
        const size_t n_exp = static_cast<size_t>(moe.n_experts);
        const size_t max_one = std::max({
            moe.gate_exps.raw_size / n_exp,
            moe.up_exps.raw_size / n_exp,
            moe.down_exps.raw_size / n_exp});
        max_slice_io = std::max(max_slice_io, align_up_size(max_one + kDirectIoBlockSize, kDirectIoBlockSize));
    }

    ggml_backend_synchronize(backend);
    AlignedHostBuffer staging(max_slice_io, pin_ram_cuda);

    auto read_slice = [&](const TensorLocation& packed, int eid) -> const uint8_t* {
        const size_t n_exp = static_cast<size_t>(packed.ne[2]);
        const size_t raw_sz = packed.raw_size / n_exp;
        const uint64_t raw_off = packed.raw_file_offset + static_cast<uint64_t>(eid) * raw_sz;
        const uint64_t aligned_off = align_down(raw_off, kDirectIoBlockSize);
        const size_t head_pad = static_cast<size_t>(raw_off - aligned_off);
        const size_t aligned_sz = align_up_size(head_pad + raw_sz, kDirectIoBlockSize);
        const ReadRequest req{aligned_off, staging.data(), aligned_sz, packed.shard_idx};
        reader.read_batch(std::span<const ReadRequest>(&req, 1));
        return staging.data() + head_pad;
    };

    for (const auto& sp : swaps) {
        const uint64_t hot_key  = make_key(sp.hot.layer_idx, sp.hot.expert_id);
        const uint64_t cold_key = make_key(sp.cold.layer_idx, sp.cold.expert_id);

        auto vram_it = vram_map_.find(cold_key);
        if (vram_it == vram_map_.end()) {
            continue;
        }
        VramExpert slot = vram_it->second;

        const auto& hot_moe = layers[static_cast<size_t>(sp.hot.layer_idx)].moe;
        const size_t hot_n_exp = static_cast<size_t>(hot_moe.n_experts);
        const size_t gate_sz = hot_moe.gate_exps.raw_size / hot_n_exp;
        const size_t up_sz   = hot_moe.up_exps.raw_size   / hot_n_exp;
        const size_t down_sz = hot_moe.down_exps.raw_size / hot_n_exp;

        auto ram_it = ram_map_.find(hot_key);
        const bool hot_in_ram = (ram_it != ram_map_.end());
        RamExpert hot_ram{};
        if (hot_in_ram) {
            hot_ram = ram_it->second;
        }

        auto swap_tensor = [&](const TensorLocation& packed,
                               int hot_eid,
                               size_t raw_sz,
                               const uint8_t* hot_ram_ptr,
                               ggml_tensor* vram_t) {
            const uint8_t* upload_ptr = nullptr;
            if (hot_ram_ptr != nullptr) {
                std::memcpy(staging.data(), hot_ram_ptr, raw_sz);
                upload_ptr = staging.data();
                if (!ram_mapped_) {
                    // Preserve cold VRAM expert in writable RAM slab before overwriting VRAM slot
                    ggml_backend_tensor_get(vram_t, const_cast<uint8_t*>(hot_ram_ptr), 0, raw_sz);
                }
            } else {
                upload_ptr = read_slice(packed, hot_eid);
            }
            ggml_backend_tensor_set(vram_t, upload_ptr, 0, raw_sz);
        };

        swap_tensor(hot_moe.gate_exps, sp.hot.expert_id, gate_sz, hot_in_ram ? hot_ram.gate : nullptr, slot.gate);
        swap_tensor(hot_moe.up_exps,   sp.hot.expert_id, up_sz,   hot_in_ram ? hot_ram.up   : nullptr, slot.up);
        swap_tensor(hot_moe.down_exps, sp.hot.expert_id, down_sz, hot_in_ram ? hot_ram.down : nullptr, slot.down);

        vram_map_.erase(vram_it);
        vram_map_.emplace(hot_key, slot);

        if (hot_in_ram) {
            ram_map_.erase(ram_it);
            const uint8_t* mmap_base = mmap_shards.empty() ? nullptr : mmap_shards[0];
            auto shard_ptr = [&](uint32_t s) -> const uint8_t* {
                if (s < mmap_shards.size()) return mmap_shards[s];
                return mmap_base;
            };
            if (ram_mapped_ && mmap_base != nullptr) {
                const auto& cold_moe = layers[static_cast<size_t>(sp.cold.layer_idx)].moe;
                const size_t cold_n_exp = static_cast<size_t>(cold_moe.n_experts);
                const size_t cg_sz = cold_moe.gate_exps.raw_size / cold_n_exp;
                const size_t cu_sz = cold_moe.up_exps.raw_size   / cold_n_exp;
                const size_t cd_sz = cold_moe.down_exps.raw_size / cold_n_exp;
                RamExpert cold_ram;
                cold_ram.gate = shard_ptr(cold_moe.gate_exps.shard_idx) + cold_moe.gate_exps.raw_file_offset + static_cast<uint64_t>(sp.cold.expert_id) * cg_sz;
                cold_ram.up   = shard_ptr(cold_moe.up_exps.shard_idx)   + cold_moe.up_exps.raw_file_offset   + static_cast<uint64_t>(sp.cold.expert_id) * cu_sz;
                cold_ram.down = shard_ptr(cold_moe.down_exps.shard_idx) + cold_moe.down_exps.raw_file_offset + static_cast<uint64_t>(sp.cold.expert_id) * cd_sz;
                ram_map_.emplace(cold_key, cold_ram);
            } else {
                ram_map_.emplace(cold_key, hot_ram);
            }
        }

        ++res.swapped;
    }

    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace onion_gguf
