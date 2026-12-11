#include "onion_gguf/memory/vram_ring_buffer.hpp"
#include "onion_gguf/core/raii.hpp"

#include <stdexcept>

namespace onion_gguf {

VramRingBuffer::VramRingBuffer(ggml_backend_t backend, size_t num_slots, size_t slot_vram_bytes)
    : alignment_(std::max<size_t>(ggml_backend_get_alignment(backend), kMinVramTensorAlignment))
    , slot_bytes_(align_up_size(std::max<size_t>(slot_vram_bytes, 4096), alignment_)) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev != nullptr) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        supports_async_  = props.caps.async;
        supports_events_ = props.caps.events;
    }

    slots_.reserve(num_slots);
    for (size_t i = 0; i < num_slots; ++i) {
        Slot slot;
        slot.vram_buffer.reset(ggml_backend_alloc_buffer(backend, slot_bytes_));
        if (!slot.vram_buffer) {
            throw std::runtime_error("VramRingBuffer: ggml_backend_alloc_buffer failed");
        }
        if (supports_events_ && dev != nullptr) {
            slot.dma_done_event.reset(ggml_backend_event_new(dev));
            slot.compute_done_event.reset(ggml_backend_event_new(dev));
        }
        slots_.push_back(std::move(slot));
    }
}

void VramRingBuffer::bind_layer(size_t slot_idx, const LayerPlan& plan) {
    Slot& slot = slots_.at(slot_idx);
    slot.tensors.clear();

    const size_t n_tensors = plan.tensors.size();
    const size_t ctx_size = ggml_tensor_overhead() * (n_tensors + 8);
    ggml_init_params params{
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    slot.meta_ctx.reset(ggml_init(params));
    if (!slot.meta_ctx) {
        throw std::runtime_error("VramRingBuffer::bind_layer: ggml_init failed");
    }

    uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(slot.vram_buffer.get()));
    size_t cursor = 0;

    for (const auto& tloc : plan.tensors) {
        ggml_tensor* tensor = ggml_new_tensor(slot.meta_ctx.get(), tloc.type, tloc.n_dims, tloc.ne.data());
        if (!tensor) {
            throw std::runtime_error("VramRingBuffer::bind_layer: ggml_new_tensor failed for " + tloc.name);
        }
        ggml_set_name(tensor, tloc.name.c_str());

        const size_t alloc_sz = ggml_backend_buffer_get_alloc_size(slot.vram_buffer.get(), tensor);
        if (cursor + alloc_sz > slot_bytes_) {
            throw std::runtime_error("VramRingBuffer::bind_layer: slot VRAM capacity exceeded");
        }

        tensor->buffer = slot.vram_buffer.get();
        tensor->data   = base_ptr + cursor;
        if (ggml_backend_buffer_init_tensor(slot.vram_buffer.get(), tensor) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("VramRingBuffer::bind_layer: ggml_backend_buffer_init_tensor failed");
        }

        slot.tensors.emplace(tloc.name, tensor);
        cursor = align_up_size(cursor + alloc_sz, alignment_);
    }
}

void VramRingBuffer::bind_layer_zero_copy(size_t slot_idx,
                                          const LayerPlan& plan,
                                          const std::vector<const void*>& src_ptrs) {
    Slot& slot = slots_.at(slot_idx);
    if (src_ptrs.size() != plan.tensors.size()) {
        throw std::invalid_argument("VramRingBuffer::bind_layer_zero_copy: src_ptrs size mismatch");
    }
    slot.tensors.clear();
    slot.meta_ctx.reset();
    if (plan.tensors.empty()) {
        return;
    }

    const size_t meta_size = ggml_tensor_overhead() * (plan.tensors.size() + 4);
    slot.meta_ctx.reset(ggml_init({meta_size, nullptr, true}));
    if (!slot.meta_ctx) {
        throw std::runtime_error("VramRingBuffer::bind_layer_zero_copy: ggml_init failed");
    }

    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& tloc = plan.tensors[i];
        ggml_tensor* tensor = ggml_new_tensor(slot.meta_ctx.get(), tloc.type, tloc.n_dims, tloc.ne.data());
        ggml_set_name(tensor, tloc.name.c_str());
        tensor->buffer = nullptr;
        tensor->data   = const_cast<void*>(src_ptrs[i]);
        slot.tensors.emplace(tloc.name, tensor);
    }
}

void VramRingBuffer::upload_slot_async(size_t slot_idx,
                                     ggml_backend_t transfer_backend,
                                     const LayerPlan& plan,
                                     const uint8_t* host_base,
                                     const std::vector<size_t>& host_offsets) {
    Slot& slot = slots_.at(slot_idx);
    if (host_offsets.size() != plan.tensors.size()) {
        throw std::invalid_argument("VramRingBuffer::upload_slot_async: host_offsets size mismatch");
    }

    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& tloc = plan.tensors[i];
        ggml_tensor* tensor = get_tensor(slot_idx, tloc.name);
        const void* src = host_base + host_offsets[i] + tloc.head_pad;
        if (supports_async_ && transfer_backend != nullptr) {
            ggml_backend_tensor_set_async(transfer_backend, tensor, src, 0, tloc.raw_size);
        } else {
            ggml_backend_tensor_set(tensor, src, 0, tloc.raw_size);
        }
    }

    if (supports_events_ && slot.dma_done_event && transfer_backend != nullptr) {
        ggml_backend_event_record(slot.dma_done_event.get(), transfer_backend);
    }
}

void VramRingBuffer::upload_slot_async_ptrs(size_t slot_idx,
                                            ggml_backend_t transfer_backend,
                                            const LayerPlan& plan,
                                            const std::vector<const void*>& src_ptrs) {
    Slot& slot = slots_.at(slot_idx);
    if (src_ptrs.size() != plan.tensors.size()) {
        throw std::invalid_argument("VramRingBuffer::upload_slot_async_ptrs: src_ptrs size mismatch");
    }

    for (size_t i = 0; i < plan.tensors.size(); ++i) {
        const auto& tloc = plan.tensors[i];
        ggml_tensor* tensor = get_tensor(slot_idx, tloc.name);
        if (supports_async_ && transfer_backend != nullptr) {
            ggml_backend_tensor_set_async(transfer_backend, tensor, src_ptrs[i], 0, tloc.raw_size);
        } else {
            ggml_backend_tensor_set(tensor, src_ptrs[i], 0, tloc.raw_size);
        }
    }

    if (supports_events_ && slot.dma_done_event && transfer_backend != nullptr) {
        ggml_backend_event_record(slot.dma_done_event.get(), transfer_backend);
    }
}

void VramRingBuffer::wait_dma_done(size_t slot_idx, ggml_backend_t compute_backend) {
    Slot& slot = slots_.at(slot_idx);
    if (supports_events_ && slot.dma_done_event && compute_backend != nullptr) {
        ggml_backend_event_wait(compute_backend, slot.dma_done_event.get());
    }
}

void VramRingBuffer::record_compute_done(size_t slot_idx, ggml_backend_t compute_backend) {
    Slot& slot = slots_.at(slot_idx);
    if (supports_events_ && slot.compute_done_event && compute_backend != nullptr) {
        ggml_backend_event_record(slot.compute_done_event.get(), compute_backend);
    }
}

void VramRingBuffer::wait_compute_done(size_t slot_idx) {
    Slot& slot = slots_.at(slot_idx);
    if (supports_events_ && slot.compute_done_event) {
        ggml_backend_event_synchronize(slot.compute_done_event.get());
    }
}

ggml_tensor* VramRingBuffer::get_tensor(size_t slot_idx, const std::string& name) const {
    const Slot& slot = slots_.at(slot_idx);
    auto it = slot.tensors.find(name);
    if (it == slot.tensors.end()) {
        throw std::out_of_range("VramRingBuffer::get_tensor: missing tensor " + name);
    }
    return it->second;
}

ggml_tensor* VramRingBuffer::try_get_tensor(size_t slot_idx, const std::string& name) const noexcept {
    if (slot_idx >= slots_.size()) {
        return nullptr;
    }
    const Slot& slot = slots_[slot_idx];
    auto it = slot.tensors.find(name);
    return (it == slot.tensors.end()) ? nullptr : it->second;
}

}  // namespace onion_gguf
