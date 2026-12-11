#pragma once

#include "onion_gguf/gguf/gguf_parser.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace onion_gguf {

/**
 * 2-slot circular VRAM buffer for overlapped Compute (Layer N) + DMA Transfer (Layer N+1).
 * All ggml_backend_buffer_t, ggml_context, and ggml_backend_event_t resources are RAII-managed.
 */
class VramRingBuffer {
public:
    VramRingBuffer(ggml_backend_t backend, size_t num_slots, size_t slot_vram_bytes);
    ~VramRingBuffer() = default;

    VramRingBuffer(const VramRingBuffer&) = delete;
    VramRingBuffer& operator=(const VramRingBuffer&) = delete;

    VramRingBuffer(VramRingBuffer&&) noexcept = default;
    VramRingBuffer& operator=(VramRingBuffer&&) noexcept = default;

    void bind_layer(size_t slot_idx, const LayerPlan& plan);
    void bind_layer_zero_copy(size_t slot_idx, const LayerPlan& plan, const std::vector<const void*>& src_ptrs);

    void upload_slot_async(size_t slot_idx,
                           ggml_backend_t transfer_backend,
                           const LayerPlan& plan,
                           const uint8_t* host_base,
                           const std::vector<size_t>& host_offsets);

    void wait_dma_done(size_t slot_idx, ggml_backend_t compute_backend);
    void upload_slot_async_ptrs(size_t slot_idx,
                                ggml_backend_t transfer_backend,
                                const LayerPlan& plan,
                                const std::vector<const void*>& src_ptrs);

    void record_compute_done(size_t slot_idx, ggml_backend_t compute_backend);
    void wait_compute_done(size_t slot_idx);

    [[nodiscard]] ggml_tensor* get_tensor(size_t slot_idx, const std::string& name) const;
    [[nodiscard]] ggml_tensor* try_get_tensor(size_t slot_idx, const std::string& name) const noexcept;
    [[nodiscard]] size_t num_slots() const noexcept { return slots_.size(); }
    [[nodiscard]] size_t slot_bytes() const noexcept { return slot_bytes_; }

private:
    struct Slot {
        ggml_backend_buffer_ptr vram_buffer;
        ggml_context_ptr meta_ctx;
        ggml_backend_event_ptr dma_done_event;
        ggml_backend_event_ptr compute_done_event;
        std::unordered_map<std::string, ggml_tensor*> tensors;
    };

    size_t alignment_ = 32;
    size_t slot_bytes_ = 0;
    bool supports_async_ = false;
    bool supports_events_ = false;
    std::vector<Slot> slots_;
};

}  // namespace onion_gguf
