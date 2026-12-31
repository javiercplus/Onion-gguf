#pragma once

#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/memory/io_uring_reader.hpp"
#include "onion_gguf/memory/memory_pool.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onion_gguf {

struct ExpertFreqEntry {
    int layer_idx = 0;
    int expert_id = 0;
    uint64_t count = 0;
};

/**
 * 3-tier MoE expert preload cache:
 *   Tier 1: GPU VRAM (direct ggml_tensor* — 0 disk I/O, 0 PCIe DMA)
 *   Tier 2: Pinned Host RAM (AlignedHostBuffer slabs registered via cudaHostRegister — 0 disk I/O)
 *   Tier 3: Disk fallback (handled on-demand via io_uring readv in DoubleBufferedPipeline)
 *
 * Move-only RAII: owns ggml_backend_buffer_t, ggml_context, and pinned host slabs.
 */
class ExpertTierCache {
public:
    struct VramExpert {
        ggml_tensor* gate = nullptr;
        ggml_tensor* up   = nullptr;
        ggml_tensor* down = nullptr;
    };

    struct RamExpert {
        const uint8_t* gate = nullptr;
        const uint8_t* up   = nullptr;
        const uint8_t* down = nullptr;
    };

    ExpertTierCache() noexcept = default;
    ExpertTierCache(ggml_backend_t backend,
                    const GgufIndex& index,
                    IoUringReader& reader,
                    size_t vram_budget_bytes,
                    size_t ram_budget_bytes,
                    size_t total_cap_bytes,
                    bool pin_ram_cuda,
                    const std::vector<std::pair<int, int>>& priority_order = {},
                    std::span<const uint8_t* const> mmap_shards = {});
    ~ExpertTierCache() = default;

    static void save_frequency_map(const std::string& path,
                                   const std::string& arch,
                                   int n_layers,
                                   int n_experts,
                                   size_t calibrated_tokens,
                                   const std::vector<ExpertFreqEntry>& entries);
    static std::vector<std::pair<int, int>> load_frequency_map(const std::string& path,
                                                               size_t& out_calibrated_tokens);

    ExpertTierCache(const ExpertTierCache&) = delete;
    ExpertTierCache& operator=(const ExpertTierCache&) = delete;

    ExpertTierCache(ExpertTierCache&&) noexcept = default;
    ExpertTierCache& operator=(ExpertTierCache&&) noexcept = default;

    [[nodiscard]] const VramExpert* find_vram(int layer_idx, int expert_id) const noexcept;
    [[nodiscard]] const RamExpert* find_ram(int layer_idx, int expert_id) const noexcept;

    struct RebalanceResult {
        size_t swapped = 0;
        double elapsed_ms = 0.0;
    };

    /**
     * Promotes hot non-VRAM experts into shape-compatible cold VRAM slots in-place
     * (zero VRAM reallocation) using pinned staging + io_uring/RAM copies, and
     * updates vram_map_ / ram_map_ atomically while the pipeline is idle.
     */
    RebalanceResult rebalance_hot_experts(
        ggml_backend_t backend,
        const GgufIndex& index,
        IoUringReader& reader,
        const std::vector<std::vector<uint64_t>>& hit_counts,
        std::span<const uint8_t* const> mmap_shards,
        bool pin_ram_cuda,
        size_t max_swaps = 32,
        uint64_t min_hit_margin = 2);

    [[nodiscard]] size_t total_expert_count() const noexcept { return total_experts_; }
    [[nodiscard]] size_t vram_expert_count() const noexcept { return vram_count_; }
    [[nodiscard]] size_t ram_expert_count() const noexcept { return ram_count_; }
    [[nodiscard]] size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] size_t ram_bytes() const noexcept { return ram_bytes_; }
    [[nodiscard]] bool ram_pinned() const noexcept { return ram_pinned_; }
    [[nodiscard]] bool ram_mapped() const noexcept { return ram_mapped_; }

private:
    static uint64_t make_key(int layer_idx, int expert_id) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
    }

    size_t total_experts_ = 0;
    size_t vram_count_ = 0;
    size_t ram_count_ = 0;
    size_t vram_bytes_ = 0;
    size_t ram_bytes_ = 0;
    bool ram_pinned_ = false;
    bool ram_mapped_ = false;

    ggml_backend_buffer_ptr vram_buffer_;
    ggml_context_ptr meta_ctx_;
    std::unordered_map<uint64_t, VramExpert> vram_map_;

    std::vector<AlignedHostBuffer> ram_slabs_;
    std::unordered_map<uint64_t, RamExpert> ram_map_;
};

}  // namespace onion_gguf
