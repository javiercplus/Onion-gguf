#include "onion_gguf/memory/memory_pool.hpp"

#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include <cuda_runtime.h>
#endif

#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace onion_gguf {

AlignedHostBuffer::AlignedHostBuffer(size_t capacity_bytes, bool register_cuda) {
    const size_t aligned_cap = align_up_size(std::max<size_t>(capacity_bytes, kDirectIoBlockSize), kDirectIoBlockSize);
    void* raw = nullptr;
    const int rc = ::posix_memalign(&raw, kDirectIoBlockSize, aligned_cap);
    if (rc != 0 || raw == nullptr) {
        throw std::bad_alloc();
    }
    ptr_ = static_cast<uint8_t*>(raw);
    capacity_ = aligned_cap;

    if (register_cuda) {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
        const cudaError_t err = cudaHostRegister(ptr_, capacity_, cudaHostRegisterDefault);
        if (err == cudaSuccess) {
            cuda_registered_ = true;
        } else {
            // Non-fatal: clear CUDA sticky error and fall back to pageable aligned buffer
            (void)cudaGetLastError();
            cuda_registered_ = false;
        }
#else
        (void)register_cuda;
#endif
    }
}

AlignedHostBuffer::~AlignedHostBuffer() {
    release();
}

AlignedHostBuffer::AlignedHostBuffer(AlignedHostBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr))
    , capacity_(std::exchange(other.capacity_, 0))
    , cuda_registered_(std::exchange(other.cuda_registered_, false)) {}

AlignedHostBuffer& AlignedHostBuffer::operator=(AlignedHostBuffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = std::exchange(other.ptr_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        cuda_registered_ = std::exchange(other.cuda_registered_, false);
    }
    return *this;
}

void AlignedHostBuffer::release() noexcept {
    if (ptr_ != nullptr) {
        if (cuda_registered_) {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
            if (cudaHostUnregister(ptr_) != cudaSuccess) {
                (void)cudaGetLastError();
            }
#endif
            cuda_registered_ = false;
        }
        std::free(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
    }
}

PinnedHostPool::PinnedHostPool(size_t num_slots, size_t slot_capacity_bytes, bool register_cuda)
    : slot_capacity_(align_up_size(std::max<size_t>(slot_capacity_bytes, kDirectIoBlockSize), kDirectIoBlockSize)) {
    slots_.reserve(num_slots);
    for (size_t i = 0; i < num_slots; ++i) {
        Slot slot;
        slot.buffer = AlignedHostBuffer(slot_capacity_, register_cuda);
        slots_.push_back(std::move(slot));
    }
}

bool PinnedHostPool::acquire_for_read(size_t slot_idx) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] {
        return stopping_ || slots_[slot_idx].state == SlotState::FREE;
    });
    if (stopping_) {
        return false;
    }
    slots_[slot_idx].state = SlotState::READING_NVME;
    return true;
}

void PinnedHostPool::mark_ready_for_dma(size_t slot_idx, SlotMetadata meta) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        slots_[slot_idx].meta = std::move(meta);
        slots_[slot_idx].state = SlotState::READY_FOR_DMA;
    }
    cv_.notify_all();
}

bool PinnedHostPool::acquire_for_dma(size_t slot_idx, SlotMetadata& out_meta) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] {
        return stopping_ || slots_[slot_idx].state == SlotState::READY_FOR_DMA;
    });
    if (stopping_) {
        return false;
    }
    slots_[slot_idx].state = SlotState::IN_DMA;
    out_meta = slots_[slot_idx].meta;
    return true;
}

void PinnedHostPool::release_slot(size_t slot_idx) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        slots_[slot_idx].state = SlotState::FREE;
    }
    cv_.notify_all();
}

void PinnedHostPool::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
}

void PinnedHostPool::reset_all() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& s : slots_) {
        s.state = SlotState::FREE;
        s.meta = SlotMetadata{};
    }
}

bool PinnedHostPool::all_pinned() const noexcept {
    if (slots_.empty()) {
        return false;
    }
    for (const auto& s : slots_) {
        if (!s.buffer.is_pinned()) {
            return false;
        }
    }
    return true;
}

}  // namespace onion_gguf
