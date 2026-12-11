#include "onion_gguf/memory/kv_cache.hpp"
#include "onion_gguf/memory/io_uring_reader.hpp"

#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace onion_gguf {

namespace {

void pread_all(int fd, void* dst, size_t len, uint64_t offset) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, out + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("KvCache pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("KvCache pread: unexpected EOF");
        }
        done += static_cast<size_t>(n);
    }
}

void pwrite_all(int fd, const void* src, size_t len, uint64_t offset) {
    const uint8_t* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, in + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("KvCache pwrite failed: ") + std::strerror(errno));
        }
        done += static_cast<size_t>(n);
    }
}

}  // namespace

size_t KvCache::estimate_vram_bytes(ggml_backend_t backend,
                                    int n_layers,
                                    int64_t kv_dim,
                                    size_t ctx_size,
                                    ggml_type kv_type,
                                    KvOffloadMode offload_mode) {
    if (n_layers <= 0 || kv_dim <= 0 || ctx_size == 0) {
        return 0;
    }
    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), 512);
    const size_t row_bytes = ggml_row_size(kv_type, kv_dim);
    size_t raw_bytes = row_bytes * ctx_size;
    constexpr int64_t kCudaMatrixRowPadding = 512;
    if (ggml_is_quantized(kv_type) && (kv_dim % kCudaMatrixRowPadding) != 0) {
        raw_bytes += ggml_row_size(kv_type, kCudaMatrixRowPadding - (kv_dim % kCudaMatrixRowPadding));
    }
    const size_t per_tensor = align_up_size(raw_bytes, align);
    const size_t active_layers =
        (offload_mode != KvOffloadMode::Vram) ? 1ULL : static_cast<size_t>(n_layers);
    return active_layers * 2ULL * per_tensor;
}

KvCache::KvCache(ggml_backend_t backend,
                 int n_layers,
                 int64_t kv_dim,
                 size_t ctx_size,
                 ggml_type kv_type,
                 KvOffloadMode offload_mode,
                 std::string offload_dir,
                 bool allow_pinned_dma)
    : n_layers_(n_layers)
    , kv_dim_(kv_dim)
    , ctx_size_(ctx_size)
    , kv_type_(kv_type)
    , offload_mode_(offload_mode) {
    if (n_layers_ <= 0 || kv_dim_ <= 0 || ctx_size_ == 0) {
        return;
    }
    if (kv_type_ != GGML_TYPE_F16 && kv_type_ != GGML_TYPE_Q8_0 && kv_type_ != GGML_TYPE_Q4_0) {
        throw std::invalid_argument("KvCache: only F16, Q8_0, and Q4_0 are supported");
    }

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), 512);
    row_bytes_ = ggml_row_size(kv_type_, kv_dim_);
    layer_tensor_bytes_ = row_bytes_ * ctx_size_;
    layer_aligned_bytes_ = align_up_size(layer_tensor_bytes_, kDirectIoBlockSize);
    const size_t num_pairs =
        (offload_mode_ != KvOffloadMode::Vram) ? 1ULL : static_cast<size_t>(n_layers_);

    const size_t ctx_mem = ggml_tensor_overhead() * (num_pairs * 2ULL + 8ULL);
    meta_ctx_.reset(ggml_init({ctx_mem, nullptr, true}));
    if (!meta_ctx_) {
        throw std::runtime_error("KvCache: ggml_init failed");
    }

    // Create tensor headers first so we query exact backend alloc sizes (including CUDA MATRIX_ROW_PADDING)
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    k_caches_.resize(num_pairs);
    v_caches_.resize(num_pairs);
    size_t total_vram = 0;
    for (size_t i = 0; i < num_pairs; ++i) {
        k_caches_[i] = ggml_new_tensor_2d(meta_ctx_.get(), kv_type_, kv_dim_, static_cast<int64_t>(ctx_size_));
        v_caches_[i] = ggml_new_tensor_2d(meta_ctx_.get(), kv_type_, kv_dim_, static_cast<int64_t>(ctx_size_));
        if (!k_caches_[i] || !v_caches_[i]) {
            throw std::runtime_error("KvCache: ggml_new_tensor_2d failed");
        }
        const std::string kn = "kv.k." + std::to_string(i);
        const std::string vn = "kv.v." + std::to_string(i);
        ggml_set_name(k_caches_[i], kn.c_str());
        ggml_set_name(v_caches_[i], vn.c_str());
        total_vram += align_up_size(ggml_backend_buft_get_alloc_size(buft, k_caches_[i]), align);
        total_vram += align_up_size(ggml_backend_buft_get_alloc_size(buft, v_caches_[i]), align);
    }

    vram_bytes_ = align_up_size(total_vram, align);
    vram_buffer_.reset(ggml_backend_alloc_buffer(backend, vram_bytes_));
    if (!vram_buffer_) {
        throw std::runtime_error("KvCache: ggml_backend_alloc_buffer failed");
    }
    ggml_backend_buffer_clear(vram_buffer_.get(), 0);

    uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(vram_buffer_.get()));
    size_t cursor = 0;

    auto bind_kv_tensor = [&](ggml_tensor* t) {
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
    };

    for (size_t i = 0; i < num_pairs; ++i) {
        bind_kv_tensor(k_caches_[i]);
        bind_kv_tensor(v_caches_[i]);
    }

    bool pin_host = false;
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
    pin_host = allow_pinned_dma && (backend != nullptr && ggml_backend_is_cuda(backend));
#else
    (void)allow_pinned_dma;
#endif

    switch (offload_mode_) {
        case KvOffloadMode::Vram:
            break;
        case KvOffloadMode::Ram: {
            const size_t total_ram = static_cast<size_t>(n_layers_) * 2ULL * layer_aligned_bytes_;
            ram_store_ = AlignedHostBuffer(total_ram, pin_host);
            ram_bytes_ = ram_store_.capacity();
            std::memset(ram_store_.data(), 0, ram_store_.capacity());
            break;
        }
        case KvOffloadMode::Disk: {
            if (offload_dir.empty()) {
                offload_dir = "/tmp";
            }
            while (offload_dir.size() > 1 && offload_dir.back() == '/') {
                offload_dir.pop_back();
            }
            std::string tmpl_str = offload_dir + "/onion_gguf_kv_XXXXXX";
            std::vector<char> tmpl(tmpl_str.begin(), tmpl_str.end());
            tmpl.push_back('\0');
            const int fd = ::mkostemp(tmpl.data(), O_CLOEXEC);
            if (fd < 0) {
                throw std::runtime_error(std::string("KvCache: mkostemp failed in ") + offload_dir + ": " + std::strerror(errno));
            }
            spill_fd_.reset(fd);
            ::unlink(tmpl.data());  // Auto-reclaimed by kernel on close/exit

            const int flags = ::fcntl(spill_fd_.get(), F_GETFL, 0);
            if (flags >= 0 && ::fcntl(spill_fd_.get(), F_SETFL, flags | O_DIRECT) == 0) {
                spill_o_direct_ = true;
            }

            const off_t total_spill = static_cast<off_t>(static_cast<size_t>(n_layers_) * 2ULL * layer_aligned_bytes_);
            if (::ftruncate(spill_fd_.get(), total_spill) != 0) {
                throw std::runtime_error(std::string("KvCache: ftruncate failed: ") + std::strerror(errno));
            }

            bounce_buf_ = AlignedHostBuffer(layer_aligned_bytes_, pin_host);
            std::memset(bounce_buf_.data(), 0, bounce_buf_.capacity());
            break;
        }
    }
}

void KvCache::clear() {
    if (vram_buffer_) {
        ggml_backend_buffer_clear(vram_buffer_.get(), 0);
    }
    cached_tokens_.clear();
}

size_t KvCache::match_prefix(std::span<const int32_t> prompt_tokens) const noexcept {
    if (prompt_tokens.empty()) {
        return 0;
    }
    const size_t limit = std::min(cached_tokens_.size(), prompt_tokens.size());
    size_t p = 0;
    while (p < limit && cached_tokens_[p] == prompt_tokens[p]) {
        ++p;
    }
    // Always evaluate at least 1 token in prefill so fresh logits are produced.
    if (p >= prompt_tokens.size()) {
        p = prompt_tokens.size() - 1;
    }
    return p;
}

void KvCache::truncate_to(size_t new_pos) {
    if (new_pos == 0) {
        clear();
        return;
    }
    if (new_pos < cached_tokens_.size()) {
        cached_tokens_.resize(new_pos);
    }
}

void KvCache::record_token(int32_t token_id, int32_t pos) {
    if (pos < 0) {
        return;
    }
    const size_t upos = static_cast<size_t>(pos);
    if (upos == cached_tokens_.size()) {
        cached_tokens_.push_back(token_id);
    } else if (upos < cached_tokens_.size()) {
        cached_tokens_[upos] = token_id;
        cached_tokens_.resize(upos + 1);
    }
}

KvSnapshot KvCache::export_prefix_snapshot(size_t n_tokens) const {
    KvSnapshot snap;
    const size_t count = std::min({n_tokens, cached_tokens_.size(), ctx_size_});
    if (count == 0 || n_layers_ <= 0 || row_bytes_ == 0) {
        return snap;
    }
    const size_t copy_bytes = count * row_bytes_;
    snap.tokens.assign(cached_tokens_.begin(), cached_tokens_.begin() + static_cast<std::ptrdiff_t>(count));
    snap.k_data.resize(static_cast<size_t>(n_layers_));
    snap.v_data.resize(static_cast<size_t>(n_layers_));

    for (int l = 0; l < n_layers_; ++l) {
        auto& kd = snap.k_data[static_cast<size_t>(l)];
        auto& vd = snap.v_data[static_cast<size_t>(l)];
        kd.resize(copy_bytes);
        vd.resize(copy_bytes);
        switch (offload_mode_) {
            case KvOffloadMode::Vram:
                ggml_backend_tensor_get(k_caches_[static_cast<size_t>(l)], kd.data(), 0, copy_bytes);
                ggml_backend_tensor_get(v_caches_[static_cast<size_t>(l)], vd.data(), 0, copy_bytes);
                break;
            case KvOffloadMode::Ram:
                std::memcpy(kd.data(), ram_layer_ptr(l, 0), copy_bytes);
                std::memcpy(vd.data(), ram_layer_ptr(l, 1), copy_bytes);
                break;
            case KvOffloadMode::Disk: {
                const size_t aligned_read = align_up_size(copy_bytes, kDirectIoBlockSize);
                AlignedHostBuffer tmp(aligned_read, false);
                const uint64_t k_off = static_cast<uint64_t>(l * 2) * layer_aligned_bytes_;
                const uint64_t v_off = static_cast<uint64_t>(l * 2 + 1) * layer_aligned_bytes_;
                pread_all(spill_fd_.get(), tmp.data(), aligned_read, k_off);
                std::memcpy(kd.data(), tmp.data(), copy_bytes);
                pread_all(spill_fd_.get(), tmp.data(), aligned_read, v_off);
                std::memcpy(vd.data(), tmp.data(), copy_bytes);
                break;
            }
        }
    }
    return snap;
}

void KvCache::import_prefix_snapshot(const KvSnapshot& snap, size_t n_tokens) {
    const size_t count = std::min({n_tokens, snap.tokens.size(), ctx_size_});
    if (count == 0 || n_layers_ <= 0 || row_bytes_ == 0 ||
        snap.k_data.size() != static_cast<size_t>(n_layers_) ||
        snap.v_data.size() != static_cast<size_t>(n_layers_)) {
        clear();
        return;
    }
    const size_t copy_bytes = count * row_bytes_;
    for (int l = 0; l < n_layers_; ++l) {
        const auto& kd = snap.k_data[static_cast<size_t>(l)];
        const auto& vd = snap.v_data[static_cast<size_t>(l)];
        if (kd.size() < copy_bytes || vd.size() < copy_bytes) {
            clear();
            return;
        }
        switch (offload_mode_) {
            case KvOffloadMode::Vram:
                ggml_backend_tensor_set(k_caches_[static_cast<size_t>(l)], kd.data(), 0, copy_bytes);
                ggml_backend_tensor_set(v_caches_[static_cast<size_t>(l)], vd.data(), 0, copy_bytes);
                break;
            case KvOffloadMode::Ram:
                std::memcpy(ram_layer_ptr(l, 0), kd.data(), copy_bytes);
                std::memcpy(ram_layer_ptr(l, 1), vd.data(), copy_bytes);
                break;
            case KvOffloadMode::Disk: {
                const size_t aligned_write = align_up_size(copy_bytes, kDirectIoBlockSize);
                AlignedHostBuffer tmp(aligned_write, false);
                std::memset(tmp.data(), 0, aligned_write);
                const uint64_t k_off = static_cast<uint64_t>(l * 2) * layer_aligned_bytes_;
                const uint64_t v_off = static_cast<uint64_t>(l * 2 + 1) * layer_aligned_bytes_;
                std::memcpy(tmp.data(), kd.data(), copy_bytes);
                pwrite_all(spill_fd_.get(), tmp.data(), aligned_write, k_off);
                std::memset(tmp.data(), 0, aligned_write);
                std::memcpy(tmp.data(), vd.data(), copy_bytes);
                pwrite_all(spill_fd_.get(), tmp.data(), aligned_write, v_off);
                break;
            }
        }
    }
    cached_tokens_.assign(snap.tokens.begin(), snap.tokens.begin() + static_cast<std::ptrdiff_t>(count));
}

void KvCache::prepare_layer_kv(int layer_idx, int32_t pos) {
    if (offload_mode_ == KvOffloadMode::Vram || pos <= 0) {
        return;
    }
    const size_t used_bytes = static_cast<size_t>(pos) * row_bytes_;

    if (offload_mode_ == KvOffloadMode::Ram) {
        ggml_backend_tensor_set(k_caches_[0], ram_layer_ptr(layer_idx, 0), 0, used_bytes);
        ggml_backend_tensor_set(v_caches_[0], ram_layer_ptr(layer_idx, 1), 0, used_bytes);
        return;
    }

    const size_t aligned_read = align_up_size(used_bytes, kDirectIoBlockSize);
    const uint64_t k_off = static_cast<uint64_t>(layer_idx * 2) * layer_aligned_bytes_;
    const uint64_t v_off = static_cast<uint64_t>(layer_idx * 2 + 1) * layer_aligned_bytes_;

    pread_all(spill_fd_.get(), bounce_buf_.data(), aligned_read, k_off);
    ggml_backend_tensor_set(k_caches_[0], bounce_buf_.data(), 0, used_bytes);

    pread_all(spill_fd_.get(), bounce_buf_.data(), aligned_read, v_off);
    ggml_backend_tensor_set(v_caches_[0], bounce_buf_.data(), 0, used_bytes);
}

void KvCache::commit_layer_kv(int layer_idx, int32_t pos) {
    if (offload_mode_ == KvOffloadMode::Vram || pos < 0) {
        return;
    }
    const size_t row_off = static_cast<size_t>(pos) * row_bytes_;

    if (offload_mode_ == KvOffloadMode::Ram) {
        ggml_backend_tensor_get(k_caches_[0], ram_layer_ptr(layer_idx, 0) + row_off, row_off, row_bytes_);
        ggml_backend_tensor_get(v_caches_[0], ram_layer_ptr(layer_idx, 1) + row_off, row_off, row_bytes_);
        return;
    }

    const uint64_t blk_start = align_down(row_off, kDirectIoBlockSize);
    const size_t blk_end = align_up_size(row_off + row_bytes_, kDirectIoBlockSize);
    const size_t blk_len = blk_end - static_cast<size_t>(blk_start);
    const size_t in_blk_off = row_off - static_cast<size_t>(blk_start);

    const uint64_t k_off = static_cast<uint64_t>(layer_idx * 2) * layer_aligned_bytes_ + blk_start;
    const uint64_t v_off = static_cast<uint64_t>(layer_idx * 2 + 1) * layer_aligned_bytes_ + blk_start;

    auto flush_tensor = [&](ggml_tensor* t, uint64_t disk_off) {
        if (in_blk_off > 0) {
            pread_all(spill_fd_.get(), bounce_buf_.data(), blk_len, disk_off);
        } else {
            std::memset(bounce_buf_.data(), 0, blk_len);
        }
        ggml_backend_tensor_get(t, bounce_buf_.data() + in_blk_off, row_off, row_bytes_);
        pwrite_all(spill_fd_.get(), bounce_buf_.data(), blk_len, disk_off);
    };

    flush_tensor(k_caches_[0], k_off);
    flush_tensor(v_caches_[0], v_off);
}

ggml_tensor* KvCache::k_tensor(int layer_idx) const {
    if (k_caches_.empty()) {
        return nullptr;
    }
    const size_t idx = (offload_mode_ != KvOffloadMode::Vram) ? 0ULL : static_cast<size_t>(layer_idx);
    return k_caches_.at(idx);
}

ggml_tensor* KvCache::v_tensor(int layer_idx) const {
    if (v_caches_.empty()) {
        return nullptr;
    }
    const size_t idx = (offload_mode_ != KvOffloadMode::Vram) ? 0ULL : static_cast<size_t>(layer_idx);
    return v_caches_.at(idx);
}

}  // namespace onion_gguf
