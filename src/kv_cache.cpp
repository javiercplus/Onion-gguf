#include "gguf_stream/kv_cache.hpp"

#include <algorithm>
#include <stdexcept>

namespace gguf_stream {

size_t KvCache::estimate_vram_bytes(ggml_backend_t backend,
                                    int n_layers,
                                    int64_t kv_dim,
                                    size_t ctx_size,
                                    ggml_type kv_type,
                                    bool offload_nvme) {
    if (n_layers <= 0 || kv_dim <= 0 || ctx_size == 0) {
        return 0;
    }
    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), 32);
    const size_t row_bytes = ggml_row_size(kv_type, kv_dim);
    const size_t per_tensor = align_up_size(row_bytes * ctx_size, align);
    const size_t active_layers = offload_nvme ? 1ULL : static_cast<size_t>(n_layers);
    return active_layers * 2ULL * per_tensor;
}

KvCache::KvCache(ggml_backend_t backend,
                 int n_layers,
                 int64_t kv_dim,
                 size_t ctx_size,
                 ggml_type kv_type,
                 bool offload_nvme)
    : n_layers_(n_layers)
    , kv_dim_(kv_dim)
    , ctx_size_(ctx_size)
    , kv_type_(kv_type)
    , offload_nvme_(offload_nvme) {
    if (n_layers_ <= 0 || kv_dim_ <= 0 || ctx_size_ == 0) {
        return;
    }
    if (kv_type_ != GGML_TYPE_F16 && kv_type_ != GGML_TYPE_Q8_0) {
        throw std::invalid_argument("KvCache: only F16 and Q8_0 are supported");
    }

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), 32);
    row_bytes_ = ggml_row_size(kv_type_, kv_dim_);
    layer_tensor_bytes_ = row_bytes_ * ctx_size_;
    const size_t alloc_per_tensor = align_up_size(layer_tensor_bytes_, align);
    const size_t num_pairs = offload_nvme_ ? 1ULL : static_cast<size_t>(n_layers_);

    vram_bytes_ = num_pairs * 2ULL * alloc_per_tensor;
    vram_buffer_.reset(ggml_backend_alloc_buffer(backend, vram_bytes_));
    if (!vram_buffer_) {
        throw std::runtime_error("KvCache: ggml_backend_alloc_buffer failed");
    }
    ggml_backend_buffer_clear(vram_buffer_.get(), 0);

    const size_t ctx_mem = ggml_tensor_overhead() * (num_pairs * 2ULL + 8ULL);
    meta_ctx_.reset(ggml_init({ctx_mem, nullptr, true}));
    if (!meta_ctx_) {
        throw std::runtime_error("KvCache: ggml_init failed");
    }

    uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(vram_buffer_.get()));
    size_t cursor = 0;

    auto alloc_kv_tensor = [&](const std::string& name) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(meta_ctx_.get(), kv_type_, kv_dim_, static_cast<int64_t>(ctx_size_));
        if (!t) {
            throw std::runtime_error("KvCache: ggml_new_tensor_2d failed");
        }
        ggml_set_name(t, name.c_str());
        const size_t sz = ggml_backend_buffer_get_alloc_size(vram_buffer_.get(), t);
        if (cursor + sz > vram_bytes_) {
            throw std::runtime_error("KvCache: VRAM buffer overflow");
        }
        t->buffer = vram_buffer_.get();
        t->data   = base_ptr + cursor;
        if (ggml_backend_buffer_init_tensor(vram_buffer_.get(), t) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("KvCache: init_tensor failed");
        }
        cursor = align_up_size(cursor + sz, align);
        return t;
    };

    k_caches_.resize(num_pairs);
    v_caches_.resize(num_pairs);
    for (size_t i = 0; i < num_pairs; ++i) {
        k_caches_[i] = alloc_kv_tensor("kv.k." + std::to_string(i));
        v_caches_[i] = alloc_kv_tensor("kv.v." + std::to_string(i));
    }
}

void KvCache::clear() {
    if (vram_buffer_) {
        ggml_backend_buffer_clear(vram_buffer_.get(), 0);
    }
}

void KvCache::prepare_layer_kv(int layer_idx, int32_t pos) {
    (void)layer_idx;
    (void)pos;
}

void KvCache::commit_layer_kv(int layer_idx, int32_t pos) {
    (void)layer_idx;
    (void)pos;
}

ggml_tensor* KvCache::k_tensor(int layer_idx) const {
    if (k_caches_.empty()) {
        return nullptr;
    }
    const size_t idx = offload_nvme_ ? 0ULL : static_cast<size_t>(layer_idx);
    return k_caches_.at(idx);
}

ggml_tensor* KvCache::v_tensor(int layer_idx) const {
    if (v_caches_.empty()) {
        return nullptr;
    }
    const size_t idx = offload_nvme_ ? 0ULL : static_cast<size_t>(layer_idx);
    return v_caches_.at(idx);
}

}  // namespace gguf_stream
