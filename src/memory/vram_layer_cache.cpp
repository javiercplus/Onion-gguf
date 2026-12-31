#include "onion_gguf/memory/vram_layer_cache.hpp"
#include "onion_gguf/cli/cli_progress.hpp"
#include "onion_gguf/memory/memory_pool.hpp"
#include "onion_gguf/core/raii.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace onion_gguf {

VramLayerCache::VramLayerCache(ggml_backend_t backend,
                               const GgufIndex& index,
                               IoUringReader& reader,
                               size_t available_vram_bytes,
                               size_t available_ram_bytes,
                               bool pin_ram,
                               std::span<const uint8_t* const> mmap_shards) {
    const uint8_t* mmap_base = mmap_shards.empty() ? nullptr : mmap_shards[0];
    auto shard_ptr = [&](uint32_t s) -> const uint8_t* {
        if (s < mmap_shards.size()) return mmap_shards[s];
        return mmap_base;
    };
    const auto& layers = index.layers();
    layer_tensors_.resize(layers.size());
    ram_layer_ptrs_.resize(layers.size());
    if (layers.empty() || (available_vram_bytes == 0 && available_ram_bytes == 0)) {
        return;
    }

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), kMinVramTensorAlignment);

    // Tier 1 (VRAM): greedily pin complete layers 0 .. pinned_count_ - 1
    size_t used_vram = 0;
    size_t total_tensors = 0;
    size_t max_io = kDirectIoBlockSize;

    for (const auto& layer : layers) {
        if (layer.is_nextn) {
            continue;
        }
        size_t layer_bytes = 0;
        for (const auto& t : layer.tensors) {
            layer_bytes += padded_tensor_vram_bytes(t.type, t.ne[0], t.raw_size, align);
            max_io = std::max(max_io, t.aligned_size);
        }
        if (used_vram + layer_bytes > available_vram_bytes) {
            break;
        }
        used_vram += layer_bytes;
        total_tensors += layer.tensors.size();
        ++pinned_count_;
    }

    // Tier 2 (Pinned Host RAM): greedily spill overflow layers pinned_count_ .. pinned_count_ + ram_count_ - 1
    size_t used_ram = 0;
    if (available_ram_bytes > 0) {
        for (size_t l = pinned_count_; l < layers.size(); ++l) {
            const auto& layer = layers[l];
            if (layer.is_nextn) {
                continue;
            }
            size_t layer_raw = 0;
            for (const auto& t : layer.tensors) {
                layer_raw += align_up_size(t.raw_size, 64);
                max_io = std::max(max_io, t.aligned_size);
            }
            if (layer_raw == 0 || used_ram + layer_raw > available_ram_bytes) {
                break;
            }
            used_ram += layer_raw;
            ++ram_count_;
        }
    }

    // Use io_uring O_DIRECT + pinned staging for initial VRAM uploads so VRAM-resident layers
    // do not pollute the OS page cache.
    AlignedHostBuffer staging;
    if (pinned_count_ > 0 || (ram_count_ > 0 && mmap_base == nullptr)) {
        staging = AlignedHostBuffer(max_io, pin_ram);
    }

    if (pinned_count_ > 0 && total_tensors > 0) {
        vram_bytes_ = align_up_size(used_vram, align);
        vram_buffer_.reset(ggml_backend_alloc_buffer(backend, vram_bytes_));
        if (!vram_buffer_) {
            pinned_count_ = 0;
            vram_bytes_ = 0;
        } else {
            const size_t ctx_size = ggml_tensor_overhead() * (total_tensors + 16);
            meta_ctx_.reset(ggml_init({ctx_size, nullptr, true}));
            if (!meta_ctx_) {
                throw std::runtime_error("VramLayerCache: ggml_init failed");
            }

            uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(vram_buffer_.get()));
            size_t cursor = 0;

            for (size_t l = 0; l < pinned_count_; ++l) {
                const auto& layer = layers[l];
                auto& tmap = layer_tensors_[l];
                for (const auto& tloc : layer.tensors) {
                    ggml_tensor* tensor = ggml_new_tensor(meta_ctx_.get(), tloc.type, tloc.n_dims, tloc.ne.data());
                    if (!tensor) {
                        throw std::runtime_error("VramLayerCache: ggml_new_tensor failed for " + tloc.name);
                    }
                    ggml_set_name(tensor, tloc.name.c_str());

                    const size_t alloc_sz = ggml_backend_buffer_get_alloc_size(vram_buffer_.get(), tensor);
                    if (cursor + alloc_sz > vram_bytes_) {
                        throw std::runtime_error("VramLayerCache: static VRAM buffer overflow");
                    }
                    tensor->buffer = vram_buffer_.get();
                    tensor->data   = base_ptr + cursor;
                    if (ggml_backend_buffer_init_tensor(vram_buffer_.get(), tensor) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("VramLayerCache: init_tensor failed for " + tloc.name);
                    }

                    const ReadRequest req{tloc.aligned_offset, staging.data(), tloc.aligned_size, tloc.shard_idx};
                    reader.read_batch(std::span<const ReadRequest>(&req, 1));
                    ggml_backend_tensor_set(tensor, staging.data() + tloc.head_pad, 0, tloc.raw_size);

                    tmap.emplace(tloc.name, tensor);
                    cursor = align_up_size(cursor + alloc_sz, align);
                }
            }
        }
    }

    if (ram_count_ > 0 && used_ram > 0) {
        if (mmap_base != nullptr) {
            // Lazy mmap: zero-copy pointer mapping directly into the mmap region (instant startup)
            ram_bytes_ = used_ram;
            for (size_t l = pinned_count_; l < pinned_count_ + ram_count_; ++l) {
                const auto& layer = layers[l];
                auto& ptrs = ram_layer_ptrs_[l];
                ptrs.reserve(layer.tensors.size());
                for (const auto& tloc : layer.tensors) {
                    ptrs.push_back(shard_ptr(tloc.shard_idx) + tloc.raw_file_offset);
                }
            }
        } else {
            ram_bytes_ = align_up_size(used_ram, kDirectIoBlockSize);
            ram_buffer_ = AlignedHostBuffer(ram_bytes_, pin_ram);
            uint8_t* ram_base = ram_buffer_.data();
            size_t ram_cursor = 0;
            CliProgressBar pbar("Pinned RAM Layers", used_ram, false);

            for (size_t l = pinned_count_; l < pinned_count_ + ram_count_; ++l) {
                const auto& layer = layers[l];
                auto& ptrs = ram_layer_ptrs_[l];
                ptrs.reserve(layer.tensors.size());
                for (const auto& tloc : layer.tensors) {
                    const ReadRequest req{tloc.aligned_offset, staging.data(), tloc.aligned_size, tloc.shard_idx};
                    reader.read_batch(std::span<const ReadRequest>(&req, 1));
                    std::memcpy(ram_base + ram_cursor, staging.data() + tloc.head_pad, tloc.raw_size);
                    ptrs.push_back(ram_base + ram_cursor);
                    ram_cursor += align_up_size(tloc.raw_size, 64);
                    pbar.update(ram_cursor);
                }
            }
            pbar.finish();
        }
    }
}

const std::vector<const void*>& VramLayerCache::ram_tensor_ptrs(int layer_idx) const {
    if (!is_in_ram(layer_idx)) {
        throw std::out_of_range("VramLayerCache::ram_tensor_ptrs: layer is not in RAM tier");
    }
    return ram_layer_ptrs_[static_cast<size_t>(layer_idx)];
}

ggml_tensor* VramLayerCache::get_tensor(int layer_idx, const std::string& name) const {
    if (!is_pinned(layer_idx)) {
        throw std::out_of_range("VramLayerCache::get_tensor: layer is not pinned");
    }
    const auto& tmap = layer_tensors_[static_cast<size_t>(layer_idx)];
    auto it = tmap.find(name);
    if (it == tmap.end()) {
        throw std::out_of_range("VramLayerCache::get_tensor: missing tensor " + name);
    }
    return it->second;
}

ggml_tensor* VramLayerCache::try_get_tensor(int layer_idx, const std::string& name) const noexcept {
    if (!is_pinned(layer_idx)) {
        return nullptr;
    }
    const auto& tmap = layer_tensors_[static_cast<size_t>(layer_idx)];
    auto it = tmap.find(name);
    return (it == tmap.end()) ? nullptr : it->second;
}

}  // namespace onion_gguf
