#pragma once

#include "gguf_stream/gguf_parser.hpp"
#include "gguf_stream/io_uring_reader.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace gguf_stream {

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
                   size_t available_vram_bytes);
    ~VramLayerCache() = default;

    VramLayerCache(const VramLayerCache&) = delete;
    VramLayerCache& operator=(const VramLayerCache&) = delete;

    VramLayerCache(VramLayerCache&&) noexcept = default;
    VramLayerCache& operator=(VramLayerCache&&) noexcept = default;

    [[nodiscard]] bool is_pinned(int layer_idx) const noexcept {
        return layer_idx >= 0 && static_cast<size_t>(layer_idx) < pinned_count_;
    }

    [[nodiscard]] size_t pinned_layer_count() const noexcept { return pinned_count_; }
    [[nodiscard]] size_t total_layer_count() const noexcept { return layer_tensors_.size(); }
    [[nodiscard]] size_t vram_bytes() const noexcept { return vram_bytes_; }

    [[nodiscard]] ggml_tensor* get_tensor(int layer_idx, const std::string& name) const;
    [[nodiscard]] ggml_tensor* try_get_tensor(int layer_idx, const std::string& name) const noexcept;

private:
    size_t pinned_count_ = 0;
    size_t vram_bytes_ = 0;
    ggml_backend_buffer_ptr vram_buffer_;
    ggml_context_ptr meta_ctx_;
    std::vector<std::unordered_map<std::string, ggml_tensor*>> layer_tensors_;
};

}  // namespace gguf_stream
