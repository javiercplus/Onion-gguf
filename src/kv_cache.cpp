#include "onion_gguf/kv_cache.hpp"
#include "onion_gguf/io_uring_reader.hpp"

#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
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

namespace {

constexpr char kKvSnapMagic[8] = {'O', 'G', 'K', 'V', 'S', 'N', '0', '1'};
constexpr uint32_t kKvSnapVersion = 1;

uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string snapshot_file_path(const std::string& dir, std::string_view model_key) {
    const uint64_t mh = fnv1a_64(model_key.data(), model_key.size());
    char hex[32];
    std::snprintf(hex, sizeof(hex), "pinned_%016llx.kvsnap", static_cast<unsigned long long>(mh));
    std::filesystem::path p(dir);
    p /= hex;
    return p.string();
}

}  // namespace

uint64_t compute_kv_snapshot_hash(std::span<const int32_t> tokens,
                                  std::string_view model_key) noexcept {
    uint64_t h = fnv1a_64(model_key.data(), model_key.size());
    if (!tokens.empty()) {
        h = fnv1a_64(tokens.data(), tokens.size() * sizeof(int32_t), h);
    }
    return h;
}

double probe_storage_read_mbps(const std::string& dir, size_t min_free_bytes) {
    if (dir.empty()) {
        return 0.0;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return 0.0;
    }
    const auto sp = std::filesystem::space(dir, ec);
    if (ec || sp.available < min_free_bytes) {
        return 0.0;
    }

    constexpr size_t kProbeBytes = 4ULL * 1024ULL * 1024ULL;
    const std::string probe_path =
        (std::filesystem::path(dir) / (".onion_probe_" + std::to_string(::getpid()) + ".bin")).string();

    struct UnlinkGuard {
        std::string path;
        ~UnlinkGuard() {
            if (!path.empty()) {
                ::unlink(path.c_str());
            }
        }
    } unlink_guard{probe_path};

    try {
        AlignedHostBuffer buf(kProbeBytes, false);
        std::memset(buf.data(), 0x5A, kProbeBytes);
        {
            UniqueFd wfd(::open(probe_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
            if (!wfd) {
                return 0.0;
            }
            pwrite_all(wfd.get(), buf.data(), kProbeBytes, 0);
        }

        // Prefer O_DIRECT read so we measure real storage speed rather than OS page cache;
        // tmpfs (/dev/shm) returns EINVAL on O_DIRECT and falls back to buffered pread (GB/s).
        UniqueFd rfd(::open(probe_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC));
        if (!rfd) {
            rfd.reset(::open(probe_path.c_str(), O_RDONLY | O_CLOEXEC));
        }
        if (!rfd) {
            return 0.0;
        }

        const auto t0 = std::chrono::steady_clock::now();
        pread_all(rfd.get(), buf.data(), kProbeBytes, 0);
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
        const double mb = static_cast<double>(kProbeBytes) / (1024.0 * 1024.0);
        return mb / sec;
    } catch (...) {
        return 0.0;
    }
}

bool save_kv_snapshot_file(const std::string& dir,
                           const KvSnapshot& snap,
                           std::string_view model_key,
                           std::string* out_path) {
    if (dir.empty() || snap.tokens.empty() || snap.k_data.size() != snap.v_data.size()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return false;
    }

    const std::string final_path = snapshot_file_path(dir, model_key);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());

    const uint32_t n_layers = static_cast<uint32_t>(snap.k_data.size());
    const uint32_t n_tokens = static_cast<uint32_t>(snap.tokens.size());
    const uint64_t prefix_hash = compute_kv_snapshot_hash(snap.tokens, model_key);
    const uint64_t recurrent_bytes = static_cast<uint64_t>(snap.recurrent_data.size());

    const size_t fixed_hdr_bytes = 8 + sizeof(uint32_t) * 3 + sizeof(uint64_t) * 2;
    const size_t tokens_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
    const size_t sizes_bytes = static_cast<size_t>(n_layers) * sizeof(uint64_t) * 2;
    const size_t header_aligned = align_up_size(fixed_hdr_bytes + tokens_bytes + sizes_bytes, kDirectIoBlockSize);

    size_t payload_bytes = recurrent_bytes;
    for (size_t l = 0; l < n_layers; ++l) {
        payload_bytes += snap.k_data[l].size() + snap.v_data[l].size();
    }
    const size_t total_aligned = header_aligned + align_up_size(payload_bytes, kDirectIoBlockSize);

    try {
        AlignedHostBuffer out_buf(total_aligned, false);
        std::memset(out_buf.data(), 0, total_aligned);

        uint8_t* p = out_buf.data();
        std::memcpy(p, kKvSnapMagic, 8);
        p += 8;
        auto write_u32 = [&](uint32_t v) {
            std::memcpy(p, &v, sizeof(v));
            p += sizeof(v);
        };
        auto write_u64 = [&](uint64_t v) {
            std::memcpy(p, &v, sizeof(v));
            p += sizeof(v);
        };
        write_u32(kKvSnapVersion);
        write_u32(n_layers);
        write_u32(n_tokens);
        write_u64(prefix_hash);
        write_u64(recurrent_bytes);

        std::memcpy(p, snap.tokens.data(), tokens_bytes);
        p += tokens_bytes;
        for (size_t l = 0; l < n_layers; ++l) {
            write_u64(static_cast<uint64_t>(snap.k_data[l].size()));
        }
        for (size_t l = 0; l < n_layers; ++l) {
            write_u64(static_cast<uint64_t>(snap.v_data[l].size()));
        }

        uint8_t* dst = out_buf.data() + header_aligned;
        for (size_t l = 0; l < n_layers; ++l) {
            if (!snap.k_data[l].empty()) {
                std::memcpy(dst, snap.k_data[l].data(), snap.k_data[l].size());
                dst += snap.k_data[l].size();
            }
            if (!snap.v_data[l].empty()) {
                std::memcpy(dst, snap.v_data[l].data(), snap.v_data[l].size());
                dst += snap.v_data[l].size();
            }
        }
        if (!snap.recurrent_data.empty()) {
            std::memcpy(dst, snap.recurrent_data.data(), snap.recurrent_data.size());
        }

        {
            UniqueFd fd(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
            if (!fd) {
                return false;
            }
            pwrite_all(fd.get(), out_buf.data(), total_aligned, 0);
        }
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }
        if (out_path) {
            *out_path = final_path;
        }
        return true;
    } catch (...) {
        ::unlink(tmp_path.c_str());
        return false;
    }
}

bool load_kv_snapshot_file(const std::string& dir,
                           std::string_view model_key,
                           KvSnapshot& out_snap) {
    if (dir.empty()) {
        return false;
    }
    const std::string path = snapshot_file_path(dir, model_key);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return false;
    }
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < kDirectIoBlockSize || (fsize % kDirectIoBlockSize) != 0) {
        return false;
    }

    try {
        IoUringReader reader(path, 8);
        AlignedHostBuffer file_buf(static_cast<size_t>(fsize), false);
        const ReadRequest req{0, file_buf.data(), static_cast<size_t>(fsize)};
        reader.read_batch(std::span<const ReadRequest>(&req, 1));

        const uint8_t* p = file_buf.data();
        if (std::memcmp(p, kKvSnapMagic, 8) != 0) {
            return false;
        }
        p += 8;
        auto read_u32 = [&]() -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            p += sizeof(v);
            return v;
        };
        auto read_u64 = [&]() -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            p += sizeof(v);
            return v;
        };

        const uint32_t version = read_u32();
        const uint32_t n_layers = read_u32();
        const uint32_t n_tokens = read_u32();
        const uint64_t prefix_hash = read_u64();
        const uint64_t recurrent_bytes = read_u64();

        if (version != kKvSnapVersion || n_tokens == 0) {
            return false;
        }

        const size_t fixed_hdr_bytes = 8 + sizeof(uint32_t) * 3 + sizeof(uint64_t) * 2;
        const size_t tokens_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
        const size_t sizes_bytes = static_cast<size_t>(n_layers) * sizeof(uint64_t) * 2;
        if (fixed_hdr_bytes + tokens_bytes + sizes_bytes > fsize) {
            return false;
        }
        const size_t header_aligned = align_up_size(fixed_hdr_bytes + tokens_bytes + sizes_bytes, kDirectIoBlockSize);

        KvSnapshot snap;
        snap.tokens.resize(n_tokens);
        std::memcpy(snap.tokens.data(), p, tokens_bytes);
        p += tokens_bytes;

        if (compute_kv_snapshot_hash(snap.tokens, model_key) != prefix_hash) {
            return false;
        }

        std::vector<size_t> k_sizes(n_layers);
        std::vector<size_t> v_sizes(n_layers);
        size_t payload_bytes = static_cast<size_t>(recurrent_bytes);
        for (size_t l = 0; l < n_layers; ++l) {
            k_sizes[l] = static_cast<size_t>(read_u64());
            payload_bytes += k_sizes[l];
        }
        for (size_t l = 0; l < n_layers; ++l) {
            v_sizes[l] = static_cast<size_t>(read_u64());
            payload_bytes += v_sizes[l];
        }

        if (header_aligned + payload_bytes > fsize) {
            return false;
        }

        const uint8_t* src = file_buf.data() + header_aligned;
        snap.k_data.resize(n_layers);
        snap.v_data.resize(n_layers);
        for (size_t l = 0; l < n_layers; ++l) {
            if (k_sizes[l] > 0) {
                snap.k_data[l].resize(k_sizes[l]);
                std::memcpy(snap.k_data[l].data(), src, k_sizes[l]);
                src += k_sizes[l];
            }
            if (v_sizes[l] > 0) {
                snap.v_data[l].resize(v_sizes[l]);
                std::memcpy(snap.v_data[l].data(), src, v_sizes[l]);
                src += v_sizes[l];
            }
        }
        if (recurrent_bytes > 0) {
            snap.recurrent_data.resize(static_cast<size_t>(recurrent_bytes));
            std::memcpy(snap.recurrent_data.data(), src, static_cast<size_t>(recurrent_bytes));
        }

        out_snap = std::move(snap);
        return true;
    } catch (...) {
        return false;
    }
}

std::string resolve_model_kv_cache_dir(
    const std::string& base_dir,
    const std::string& model_id,
    const std::string& arch,
    int64_t n_vocab,
    int64_t n_layers,
    int64_t n_embd,
    int64_t n_head_kv,
    ggml_type kv_type) {
    if (base_dir.empty()) {
        return {};
    }
    const std::string key = model_id + "|" + arch + "|" +
                            std::to_string(n_vocab) + "|" +
                            std::to_string(n_layers) + "|" +
                            std::to_string(n_embd) + "|" +
                            std::to_string(n_head_kv) + "|" +
                            std::to_string(static_cast<int>(kv_type));
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    char hex_buf[17];
    std::snprintf(hex_buf, sizeof(hex_buf), "%016llx", static_cast<unsigned long long>(h));

    std::string base_name = std::filesystem::path(model_id).filename().string();
    if (base_name.size() > 5 && base_name.ends_with(".gguf")) {
        base_name.resize(base_name.size() - 5);
    }
    std::string slug;
    slug.reserve(std::min<size_t>(base_name.size(), 48));
    for (unsigned char c : base_name) {
        if (slug.size() >= 48) break;
        if (std::isalnum(c)) {
            slug.push_back(static_cast<char>(std::tolower(c)));
        } else if (c == '-' || c == '_') {
            slug.push_back(static_cast<char>(c));
        } else if (!slug.empty() && slug.back() != '-') {
            slug.push_back('-');
        }
    }
    while (!slug.empty() && (slug.back() == '-' || slug.back() == '_')) {
        slug.pop_back();
    }
    if (slug.empty()) {
        slug = "model";
    }

    return (std::filesystem::path(base_dir) / (slug + "-" + hex_buf)).string();
}

size_t clear_kv_snapshot_dir(const std::string& dir, bool recursive) {
    if (dir.empty()) {
        return 0;
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec || !std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    size_t removed = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            continue;
        }
        if (recursive && entry.is_directory(ec) && !ec) {
            removed += clear_kv_snapshot_dir(entry.path().string(), true);
            std::filesystem::remove(entry.path(), ec);  // remove if empty
            continue;
        }
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.ends_with(".kvsnap") || fname.ends_with(".kv") ||
            fname.find(".kvsnap.tmp.") != std::string::npos) {
            if (std::filesystem::remove(entry.path(), ec) && !ec) {
                ++removed;
            }
        }
    }
    return removed;
}

size_t kv_snapshot_dir_bytes(const std::string& dir) {
    if (dir.empty()) {
        return 0;
    }
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || ec || !std::filesystem::is_directory(dir, ec)) {
        return 0;
    }
    size_t total = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec || !entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.ends_with(".kvsnap") || fname.ends_with(".kv")) {
            const uint64_t sz = entry.file_size(ec);
            if (!ec) {
                total += static_cast<size_t>(sz);
            }
        }
    }
    return total;
}

}  // namespace onion_gguf
