#include "onion_gguf/memory/expert_tier_cache.hpp"
#include "onion_gguf/core/raii.hpp"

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
                                 std::span<const uint8_t* const> mmap_shards) {
    const uint8_t* mmap_base = mmap_shards.empty() ? nullptr : mmap_shards[0];
    auto shard_ptr = [&](uint32_t s) -> const uint8_t* {
        if (s < mmap_shards.size()) return mmap_shards[s];
        return mmap_base;
    };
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
        const ReadRequest req{aligned_off, staging.data(), aligned_sz, packed.shard_idx};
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
                const uint8_t* payload = (shard_ptr(packed.shard_idx) != nullptr)
                                             ? (shard_ptr(packed.shard_idx) + packed.raw_file_offset + static_cast<uint64_t>(eid) * raw_sz)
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
                re.gate = shard_ptr(moe.gate_exps.shard_idx) + moe.gate_exps.raw_file_offset + static_cast<uint64_t>(ref.expert_id) * gate_sz;
                re.up   = shard_ptr(moe.up_exps.shard_idx)   + moe.up_exps.raw_file_offset   + static_cast<uint64_t>(ref.expert_id) * up_sz;
                re.down = shard_ptr(moe.down_exps.shard_idx) + moe.down_exps.raw_file_offset + static_cast<uint64_t>(ref.expert_id) * down_sz;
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

}  // namespace onion_gguf
