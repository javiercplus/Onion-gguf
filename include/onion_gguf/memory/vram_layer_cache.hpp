#pragma once

#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/memory/io_uring_reader.hpp"
#include "onion_gguf/memory/memory_pool.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace onion_gguf {

/**
 * Static VRAM Layer Cache for Phase 5.1.
 * Greedily pins complete transformer layers (0 .. K-1) into a single static
 * ggml_backend_buffer_t up to available_vram_bytes, eliminating disk I/O and
 * PCIe transfers for pinned layers. Move-only RAII.
 */
class VramLayerCache {
public:
    VramLayerCache() noexcept = default;
    VramLayerCache(ggml_backend_t backend,
                   const GgufIndex& index,
                   IoUringReader& reader,
                   size_t available_vram_bytes,
                   size_t available_ram_bytes = 0,
                   bool pin_ram = false,
                   std::span<const uint8_t* const> mmap_shards = {});
    ~VramLayerCache() = default;

    VramLayerCache(const VramLayerCache&) = delete;
    VramLayerCache& operator=(const VramLayerCache&) = delete;

    VramLayerCache(VramLayerCache&&) noexcept = default;
    VramLayerCache& operator=(VramLayerCache&&) noexcept = default;

    [[nodiscard]] bool is_pinned(int layer_idx) const noexcept {
        return layer_idx >= 0 && static_cast<size_t>(layer_idx) < pinned_count_;
    }
    [[nodiscard]] bool is_in_ram(int layer_idx) const noexcept {
        return layer_idx >= 0 &&
               static_cast<size_t>(layer_idx) >= pinned_count_ &&
               static_cast<size_t>(layer_idx) < pinned_count_ + ram_count_;
    }

    [[nodiscard]] size_t pinned_layer_count() const noexcept { return pinned_count_; }
    [[nodiscard]] size_t ram_layer_count() const noexcept { return ram_count_; }
    [[nodiscard]] size_t total_layer_count() const noexcept { return layer_tensors_.size(); }
    [[nodiscard]] size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] size_t ram_bytes() const noexcept { return ram_bytes_; }
    [[nodiscard]] bool ram_pinned() const noexcept { return ram_buffer_.is_pinned(); }
    [[nodiscard]] const std::vector<const void*>& ram_tensor_ptrs(int layer_idx) const;

    [[nodiscard]] ggml_tensor* get_tensor(int layer_idx, const std::string& name) const;
    [[nodiscard]] ggml_tensor* try_get_tensor(int layer_idx, const std::string& name) const noexcept;

private:
    size_t pinned_count_ = 0;
    size_t ram_count_ = 0;
    size_t vram_bytes_ = 0;
    size_t ram_bytes_ = 0;
    ggml_backend_buffer_ptr vram_buffer_;
    ggml_context_ptr meta_ctx_;
    AlignedHostBuffer ram_buffer_;
    std::vector<std::unordered_map<std::string, ggml_tensor*>> layer_tensors_;
    std::vector<std::vector<const void*>> ram_layer_ptrs_;
};

}  // namespace onion_gguf
