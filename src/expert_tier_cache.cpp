#include "onion_gguf/expert_tier_cache.hpp"
#include "onion_gguf/raii.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>

namespace onion_gguf {

namespace {

constexpr size_t kRamSlabMaxBytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB per pinned slab

struct ExpertRef {
    int layer_idx = 0;
    int expert_id = 0;
    size_t vram_footprint = 0;
    size_t ram_footprint = 0;
};

}  // namespace

ExpertTierCache::ExpertTierCache(ggml_backend_t backend,
                                 const GgufIndex& index,
                                 IoUringReader& reader,
                                 size_t vram_budget_bytes,
                                 size_t ram_budget_bytes,
                                 size_t total_cap_bytes,
                                 bool pin_ram_cuda,
                                 const std::vector<std::pair<int, int>>& priority_order,
                                 const uint8_t* mmap_base) {
    const auto& layers = index.layers();
    for (const auto& layer : layers) {
        if (layer.is_nextn) {
            continue;
        }
        if (layer.moe.is_moe && layer.moe.n_experts > 0) {
            total_experts_ += static_cast<size_t>(layer.moe.n_experts);
        }
    }
    if (total_experts_ == 0 || (vram_budget_bytes == 0 && ram_budget_bytes == 0)) {
        return;
    }

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), kMinVramTensorAlignment);

    // Apply optional total cap across VRAM + RAM tiers
    size_t rem_cap = (total_cap_bytes > 0) ? total_cap_bytes : static_cast<size_t>(-1);
    size_t eff_vram_budget = std::min(vram_budget_bytes, rem_cap);

    std::vector<ExpertRef> vram_plan;
    std::vector<ExpertRef> ram_plan;

    size_t planned_vram = 0;
    size_t planned_ram = 0;
    size_t max_slice_io = kDirectIoBlockSize;

    // Precompute per-layer expert footprints
    std::vector<size_t> layer_exp_vram(layers.size(), 0);
    std::vector<size_t> layer_exp_ram(layers.size(), 0);
    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        if (!layer.moe.is_moe || layer.moe.n_experts <= 0) {
            continue;
        }
        const size_t n_exp = static_cast<size_t>(layer.moe.n_experts);
        const size_t gate_sz = layer.moe.gate_exps.raw_size / n_exp;
        const size_t up_sz   = layer.moe.up_exps.raw_size / n_exp;
        const size_t down_sz = layer.moe.down_exps.raw_size / n_exp;

        layer_exp_vram[l] =
            padded_tensor_vram_bytes(layer.moe.gate_exps.type, layer.moe.gate_exps.ne[0], gate_sz, align) +
            padded_tensor_vram_bytes(layer.moe.up_exps.type, layer.moe.up_exps.ne[0], up_sz, align) +
            padded_tensor_vram_bytes(layer.moe.down_exps.type, layer.moe.down_exps.ne[0], down_sz, align);
        layer_exp_ram[l] =
            align_up_size(gate_sz, 64) +
            align_up_size(up_sz, 64) +
            align_up_size(down_sz, 64);

        const size_t max_one = std::max({gate_sz, up_sz, down_sz});
        max_slice_io = std::max(max_slice_io, align_up_size(max_one + kDirectIoBlockSize, kDirectIoBlockSize));
    }

    // Build ordered candidate list: priority_order first, then remaining experts sequentially
    std::vector<std::pair<int, int>> ordered;
    ordered.reserve(total_experts_);
    std::unordered_set<uint64_t> seen;
    seen.reserve(total_experts_);

    for (const auto& [l, e] : priority_order) {
        if (l < 0 || static_cast<size_t>(l) >= layers.size()) continue;
        const auto& layer = layers[static_cast<size_t>(l)];
        if (!layer.moe.is_moe || e < 0 || e >= layer.moe.n_experts) continue;
        const uint64_t key = make_key(l, e);
        if (seen.insert(key).second) {
            ordered.emplace_back(l, e);
        }
    }
    for (const auto& layer : layers) {
        if (layer.is_nextn || !layer.moe.is_moe || layer.moe.n_experts <= 0) continue;
        for (int e = 0; e < layer.moe.n_experts; ++e) {
            const uint64_t key = make_key(layer.layer_idx, e);
            if (seen.insert(key).second) {
                ordered.emplace_back(layer.layer_idx, e);
            }
        }
    }

    // Pass 1: Greedily assign ordered experts to Tier 1 (VRAM), then Tier 2 (Pinned RAM)
    for (const auto& [l, e] : ordered) {
        const size_t exp_vram = layer_exp_vram[static_cast<size_t>(l)];
        const size_t exp_ram  = layer_exp_ram[static_cast<size_t>(l)];
        if (planned_vram + exp_vram <= eff_vram_budget) {
            vram_plan.push_back(ExpertRef{l, e, exp_vram, exp_ram});
            planned_vram += exp_vram;
        } else {
            const size_t eff_ram_budget =
                (total_cap_bytes > 0)
                    ? std::min<size_t>(ram_budget_bytes,
                                       total_cap_bytes > planned_vram ? (total_cap_bytes - planned_vram) : 0U)
                    : ram_budget_bytes;
            if (planned_ram + exp_ram <= eff_ram_budget) {
                ram_plan.push_back(ExpertRef{l, e, exp_vram, exp_ram});
                planned_ram += exp_ram;
            }
        }
    }

    if (vram_plan.empty() && ram_plan.empty()) {
        return;
    }

    // Reusable 4096B-aligned pinned staging buffer for O_DIRECT VRAM uploads (avoids polluting OS page cache)
    AlignedHostBuffer staging;
    if (!vram_plan.empty() || mmap_base == nullptr) {
        staging = AlignedHostBuffer(max_slice_io, pin_ram_cuda);
    }

    // Helper to read one expert slice via io_uring O_DIRECT into pinned staging
    auto read_slice = [&](const TensorLocation& packed, int eid) -> const uint8_t* {
        const size_t n_exp = static_cast<size_t>(packed.ne[2]);
        const size_t raw_sz = packed.raw_size / n_exp;
        const uint64_t raw_off = packed.raw_file_offset + static_cast<uint64_t>(eid) * raw_sz;
        const uint64_t aligned_off = align_down(raw_off, kDirectIoBlockSize);
        const size_t head_pad = static_cast<size_t>(raw_off - aligned_off);
        const size_t aligned_sz = align_up_size(head_pad + raw_sz, kDirectIoBlockSize);
        const ReadRequest req{aligned_off, staging.data(), aligned_sz};
        reader.read_batch(std::span<const ReadRequest>(&req, 1));
        return staging.data() + head_pad;
    };

    // Pass 2: Materialize Tier 1 (VRAM) experts
    if (!vram_plan.empty()) {
        vram_bytes_ = align_up_size(planned_vram, align);
        vram_buffer_.reset(ggml_backend_alloc_buffer(backend, vram_bytes_));
        if (vram_buffer_) {
            const size_t ctx_size = ggml_tensor_overhead() * (vram_plan.size() * 3ULL + 16ULL);
            meta_ctx_.reset(ggml_init({ctx_size, nullptr, true}));
            if (!meta_ctx_) {
                throw std::runtime_error("ExpertTierCache: ggml_init failed");
            }

            uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(vram_buffer_.get()));
            size_t cursor = 0;

            auto alloc_and_upload = [&](const TensorLocation& packed, int eid, const std::string& name) -> ggml_tensor* {
                const size_t n_exp = static_cast<size_t>(packed.ne[2]);
                const size_t raw_sz = packed.raw_size / n_exp;
                ggml_tensor* t = ggml_new_tensor_2d(meta_ctx_.get(), packed.type, packed.ne[0], packed.ne[1]);
                if (!t) {
                    throw std::runtime_error("ExpertTierCache: ggml_new_tensor_2d failed");
                }
                ggml_set_name(t, name.c_str());
                const size_t alloc_sz = ggml_backend_buffer_get_alloc_size(vram_buffer_.get(), t);
                if (cursor + alloc_sz > vram_bytes_) {
                    throw std::runtime_error("ExpertTierCache: VRAM buffer overflow");
                }
                t->buffer = vram_buffer_.get();
                t->data   = base_ptr + cursor;
                if (ggml_backend_buffer_init_tensor(vram_buffer_.get(), t) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("ExpertTierCache: init_tensor failed");
                }
                const uint8_t* payload = (mmap_base != nullptr)
                                             ? (mmap_base + packed.raw_file_offset + static_cast<uint64_t>(eid) * raw_sz)
                                             : read_slice(packed, eid);
                ggml_backend_tensor_set(t, payload, 0, raw_sz);
                cursor = align_up_size(cursor + alloc_sz, align);
                return t;
            };

            vram_map_.reserve(vram_plan.size());
            for (const auto& ref : vram_plan) {
                const auto& moe = layers[static_cast<size_t>(ref.layer_idx)].moe;
                const std::string p = "vexp." + std::to_string(ref.layer_idx) + "." + std::to_string(ref.expert_id) + ".";
                VramExpert ve;
                ve.gate = alloc_and_upload(moe.gate_exps, ref.expert_id, p + "gate");
                ve.up   = alloc_and_upload(moe.up_exps, ref.expert_id, p + "up");
                ve.down = alloc_and_upload(moe.down_exps, ref.expert_id, p + "down");
                vram_map_.emplace(make_key(ref.layer_idx, ref.expert_id), ve);
            }
            vram_count_ = vram_plan.size();
        } else {
            vram_bytes_ = 0;
        }
    }

    // Pass 3: Materialize Tier 2 (Host RAM) experts — instant zero-copy pointers when mmap_base != nullptr,
    // or 256 MiB pinned slabs when --no-mmap / --pinned is requested.
    if (!ram_plan.empty()) {
        ram_map_.reserve(ram_plan.size());
        if (mmap_base != nullptr) {
            for (const auto& ref : ram_plan) {
                const auto& moe = layers[static_cast<size_t>(ref.layer_idx)].moe;
                const size_t n_exp = static_cast<size_t>(moe.n_experts);
                const size_t gate_sz = moe.gate_exps.raw_size / n_exp;
                const size_t up_sz   = moe.up_exps.raw_size / n_exp;
                const size_t down_sz = moe.down_exps.raw_size / n_exp;

                RamExpert re;
                re.gate = mmap_base + moe.gate_exps.raw_file_offset + static_cast<uint64_t>(ref.expert_id) * gate_sz;
                re.up   = mmap_base + moe.up_exps.raw_file_offset   + static_cast<uint64_t>(ref.expert_id) * up_sz;
                re.down = mmap_base + moe.down_exps.raw_file_offset + static_cast<uint64_t>(ref.expert_id) * down_sz;
                ram_map_.emplace(make_key(ref.layer_idx, ref.expert_id), re);
            }
            ram_count_  = ram_plan.size();
            ram_bytes_  = planned_ram;
            ram_pinned_ = false;
            ram_mapped_ = true;
        } else {
            size_t slab_cursor = 0;
            size_t slab_cap = 0;
            bool all_slabs_pinned = true;

            auto ensure_slab = [&](size_t needed) {
                if (ram_slabs_.empty() || slab_cursor + needed > slab_cap) {
                    const size_t remaining_planned = (planned_ram > ram_bytes_) ? (planned_ram - ram_bytes_) : needed;
                    const size_t alloc_sz = align_up_size(
                        std::max(needed, std::min(remaining_planned, kRamSlabMaxBytes)),
                        kDirectIoBlockSize);
                    AlignedHostBuffer slab(alloc_sz, pin_ram_cuda);
                    if (!slab.is_pinned()) {
                        all_slabs_pinned = false;
                    }
                    slab_cap = slab.capacity();
                    slab_cursor = 0;
                    ram_bytes_ += slab.capacity();
                    ram_slabs_.push_back(std::move(slab));
                }
            };

            for (const auto& ref : ram_plan) {
                const auto& moe = layers[static_cast<size_t>(ref.layer_idx)].moe;
                const size_t n_exp = static_cast<size_t>(moe.n_experts);
                const size_t gate_sz = moe.gate_exps.raw_size / n_exp;
                const size_t up_sz   = moe.up_exps.raw_size / n_exp;
                const size_t down_sz = moe.down_exps.raw_size / n_exp;

                ensure_slab(ref.ram_footprint);
                uint8_t* dst_base = ram_slabs_.back().data() + slab_cursor;

                RamExpert re;
                const size_t g_off = 0;
                const size_t u_off = align_up_size(gate_sz, 64);
                const size_t d_off = u_off + align_up_size(up_sz, 64);

                std::memcpy(dst_base + g_off, read_slice(moe.gate_exps, ref.expert_id), gate_sz);
                std::memcpy(dst_base + u_off, read_slice(moe.up_exps, ref.expert_id), up_sz);
                std::memcpy(dst_base + d_off, read_slice(moe.down_exps, ref.expert_id), down_sz);

                re.gate = dst_base + g_off;
                re.up   = dst_base + u_off;
                re.down = dst_base + d_off;

                ram_map_.emplace(make_key(ref.layer_idx, ref.expert_id), re);
                slab_cursor += ref.ram_footprint;
            }
            ram_count_ = ram_plan.size();
            ram_pinned_ = pin_ram_cuda && !ram_slabs_.empty() && all_slabs_pinned;
        }
    }
}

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
    const uint8_t* mmap_base,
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
        const ReadRequest req{aligned_off, staging.data(), aligned_sz};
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
            if (ram_mapped_ && mmap_base != nullptr) {
                const auto& cold_moe = layers[static_cast<size_t>(sp.cold.layer_idx)].moe;
                const size_t cold_n_exp = static_cast<size_t>(cold_moe.n_experts);
                const size_t cg_sz = cold_moe.gate_exps.raw_size / cold_n_exp;
                const size_t cu_sz = cold_moe.up_exps.raw_size   / cold_n_exp;
                const size_t cd_sz = cold_moe.down_exps.raw_size / cold_n_exp;
                RamExpert cold_ram;
                cold_ram.gate = mmap_base + cold_moe.gate_exps.raw_file_offset + static_cast<uint64_t>(sp.cold.expert_id) * cg_sz;
                cold_ram.up   = mmap_base + cold_moe.up_exps.raw_file_offset   + static_cast<uint64_t>(sp.cold.expert_id) * cu_sz;
                cold_ram.down = mmap_base + cold_moe.down_exps.raw_file_offset + static_cast<uint64_t>(sp.cold.expert_id) * cd_sz;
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
