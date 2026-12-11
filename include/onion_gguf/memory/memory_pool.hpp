#pragma once

#include "onion_gguf/core/raii.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace onion_gguf {

enum class SlotState {
    FREE = 0,
    READING_NVME,
    READY_FOR_DMA,
    IN_DMA,
};

/**
 * 4096-byte page-aligned host buffer, optionally page-locked with CUDA.
 * Move-only RAII: unregisters pinned memory (if registered) and frees heap in ~AlignedHostBuffer().
 */
class AlignedHostBuffer {
public:
    AlignedHostBuffer() noexcept = default;
    explicit AlignedHostBuffer(size_t capacity_bytes, bool register_cuda = false);
    ~AlignedHostBuffer();

    AlignedHostBuffer(const AlignedHostBuffer&) = delete;
    AlignedHostBuffer& operator=(const AlignedHostBuffer&) = delete;

    AlignedHostBuffer(AlignedHostBuffer&& other) noexcept;
    AlignedHostBuffer& operator=(AlignedHostBuffer&& other) noexcept;

    [[nodiscard]] uint8_t* data() noexcept { return ptr_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool is_pinned() const noexcept { return cuda_registered_; }

private:
    void release() noexcept;

    uint8_t* ptr_ = nullptr;
    size_t capacity_ = 0;
    bool cuda_registered_ = false;
};

/**
 * Thread-safe double-buffered (N-slot) pool of 4096-byte aligned host buffers.
 * Coordinates producer (io_uring NVMe thread) and consumer (PCIe DMA / compute thread).
 */
class PinnedHostPool {
public:
    struct SlotMetadata {
        int layer_idx = -1;
        std::vector<size_t> tensor_host_offsets;
        double nvme_read_ms = 0.0;
        size_t bytes_read = 0;
    };

    PinnedHostPool(size_t num_slots, size_t slot_capacity_bytes, bool register_cuda = false);
    ~PinnedHostPool() = default;

    PinnedHostPool(const PinnedHostPool&) = delete;
    PinnedHostPool& operator=(const PinnedHostPool&) = delete;

    // Producer (NVMe thread) acquires a FREE slot for READING_NVME. Returns false on shutdown.
    bool acquire_for_read(size_t slot_idx);

    // Producer marks slot READY_FOR_DMA after io_uring completes.
    void mark_ready_for_dma(size_t slot_idx, SlotMetadata meta);

    // Consumer acquires slot when it reaches READY_FOR_DMA and transitions to IN_DMA. Returns false on shutdown.
    bool acquire_for_dma(size_t slot_idx, SlotMetadata& out_meta);

    // Consumer releases slot back to FREE after PCIe DMA finishes.
    void release_slot(size_t slot_idx);

    // Wakes all waiting threads for clean shutdown.
    void shutdown();

    // Resets all slots to FREE before starting a new token step (when idle).
    void reset_all();

    [[nodiscard]] uint8_t* slot_data(size_t slot_idx) noexcept { return slots_[slot_idx].buffer.data(); }
    [[nodiscard]] size_t slot_capacity() const noexcept { return slot_capacity_; }
    [[nodiscard]] size_t num_slots() const noexcept { return slots_.size(); }
    [[nodiscard]] bool all_pinned() const noexcept;

private:
    struct Slot {
        AlignedHostBuffer buffer;
        SlotState state = SlotState::FREE;
        SlotMetadata meta;
    };

    size_t slot_capacity_ = 0;
    std::vector<Slot> slots_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;
};

}  // namespace onion_gguf
