#pragma once

#include "onion_gguf/memory/memory_pool.hpp"
#include "onion_gguf/core/raii.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

enum class KvOffloadMode {
    Vram = 0,
    Ram,
    Disk,
};

struct KvSnapshot {
    std::vector<int32_t> tokens;
    std::vector<std::vector<uint8_t>> k_data;
    std::vector<std::vector<uint8_t>> v_data;
    std::vector<uint8_t> recurrent_data;  // Optional RecurrentState snapshot (exact checkpoint only)

    [[nodiscard]] size_t total_bytes() const noexcept {
        size_t sum = recurrent_data.size();
        for (const auto& k : k_data) sum += k.size();
        for (const auto& v : v_data) sum += v.size();
        return sum;
    }
};

/**
 * Persistent per-layer KV cache (F16 or Q8_0) for autoregressive decoding.
 * Supports full VRAM residency, pinned host RAM offload (PCIe DMA), and
 * O_DIRECT NVMe/disk spill. Move-only RAII.
 */
class KvCache {
public:
    KvCache() noexcept = default;
    KvCache(ggml_backend_t backend,
            int n_layers,
            int64_t kv_dim,
            size_t ctx_size,
            ggml_type kv_type,
            KvOffloadMode offload_mode,
            std::string offload_dir = "/tmp",
            bool allow_pinned_dma = true);
    KvCache(ggml_backend_t backend,
            int n_layers,
            int64_t kv_dim,
            size_t ctx_size,
            ggml_type kv_type,
            bool offload_nvme = false,
            std::string offload_dir = "/tmp")
        : KvCache(backend,
                  n_layers,
                  kv_dim,
                  ctx_size,
                  kv_type,
                  offload_nvme ? KvOffloadMode::Disk : KvOffloadMode::Vram,
                  std::move(offload_dir)) {}
    ~KvCache() = default;

    KvCache(const KvCache&) = delete;
    KvCache& operator=(const KvCache&) = delete;

    KvCache(KvCache&&) noexcept = default;
    KvCache& operator=(KvCache&&) noexcept = default;

    void clear();
    [[nodiscard]] size_t match_prefix(std::span<const int32_t> prompt_tokens) const noexcept;
    void truncate_to(size_t new_pos);
    void record_token(int32_t token_id, int32_t pos);
    [[nodiscard]] const std::vector<int32_t>& cached_tokens() const noexcept { return cached_tokens_; }

    [[nodiscard]] KvSnapshot export_prefix_snapshot(size_t n_tokens) const;
    void import_prefix_snapshot(const KvSnapshot& snap, size_t n_tokens);

    void prepare_layer_kv(int layer_idx, int32_t pos);
    void commit_layer_kv(int layer_idx, int32_t pos);

    [[nodiscard]] ggml_tensor* k_tensor(int layer_idx) const;
    [[nodiscard]] ggml_tensor* v_tensor(int layer_idx) const;

    [[nodiscard]] size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] size_t ram_bytes() const noexcept { return ram_bytes_; }
    [[nodiscard]] size_t ctx_size() const noexcept { return ctx_size_; }
    [[nodiscard]] int64_t kv_dim() const noexcept { return kv_dim_; }
    [[nodiscard]] ggml_type kv_type() const noexcept { return kv_type_; }
    [[nodiscard]] KvOffloadMode offload_mode() const noexcept { return offload_mode_; }
    [[nodiscard]] bool is_offloaded() const noexcept { return offload_mode_ != KvOffloadMode::Vram; }
    [[nodiscard]] bool is_ram_pinned() const noexcept { return ram_store_.is_pinned(); }

    static size_t estimate_vram_bytes(ggml_backend_t backend,
                                      int n_layers,
                                      int64_t kv_dim,
                                      size_t ctx_size,
                                      ggml_type kv_type,
                                      KvOffloadMode offload_mode);
    static size_t estimate_vram_bytes(ggml_backend_t backend,
                                      int n_layers,
                                      int64_t kv_dim,
                                      size_t ctx_size,
                                      ggml_type kv_type,
                                      bool offload_nvme) {
        return estimate_vram_bytes(backend, n_layers, kv_dim, ctx_size, kv_type,
                                   offload_nvme ? KvOffloadMode::Disk : KvOffloadMode::Vram);
    }

private:
    [[nodiscard]] uint8_t* ram_layer_ptr(int layer_idx, int is_v) noexcept {
        const size_t idx = static_cast<size_t>(layer_idx * 2 + is_v);
        return ram_store_.data() + idx * layer_aligned_bytes_;
    }
    [[nodiscard]] const uint8_t* ram_layer_ptr(int layer_idx, int is_v) const noexcept {
        const size_t idx = static_cast<size_t>(layer_idx * 2 + is_v);
        return ram_store_.data() + idx * layer_aligned_bytes_;
    }

    int n_layers_ = 0;
    int64_t kv_dim_ = 0;
    size_t ctx_size_ = 0;
    ggml_type kv_type_ = GGML_TYPE_F16;
    KvOffloadMode offload_mode_ = KvOffloadMode::Vram;
    size_t vram_bytes_ = 0;
    size_t ram_bytes_ = 0;
    size_t row_bytes_ = 0;
    size_t layer_tensor_bytes_ = 0;
    size_t layer_aligned_bytes_ = 0;

    ggml_backend_buffer_ptr vram_buffer_;
    ggml_context_ptr meta_ctx_;
    std::vector<ggml_tensor*> k_caches_;
    std::vector<ggml_tensor*> v_caches_;

    // Used when offload_mode_ == KvOffloadMode::Ram (pinned host RAM DMA)
    AlignedHostBuffer ram_store_;

    // Used when offload_mode_ == KvOffloadMode::Disk (O_DIRECT spill)
    UniqueFd spill_fd_;
    bool spill_o_direct_ = false;
    AlignedHostBuffer bounce_buf_;

    // Phase 7: Longest-common-prefix tracking for prompt KV cache reuse
    std::vector<int32_t> cached_tokens_;
};

/**
 * Probes sequential read speed (MB/s) of `dir` using a temporary 4 MiB aligned
 * file (O_DIRECT when supported, pread fallback on tmpfs/dev/shm). Returns 0.0
 * if `dir` is inaccessible or has less than `min_free_bytes` available.
 */
[[nodiscard]] double probe_storage_read_mbps(
    const std::string& dir,
    size_t min_free_bytes = 64ULL * 1024ULL * 1024ULL);

/**
 * Computes a 64-bit FNV-1a hash over `model_key` and `tokens`.
 */
[[nodiscard]] uint64_t compute_kv_snapshot_hash(
    std::span<const int32_t> tokens,
    std::string_view model_key) noexcept;

/**
 * Atomically serializes `snap` to `<dir>/pinned_<model_hash>.kvsnap` with
 * 4096-byte alignment and prefix-hash validation.
 */
bool save_kv_snapshot_file(const std::string& dir,
                           const KvSnapshot& snap,
                           std::string_view model_key,
                           std::string* out_path = nullptr);

/**
 * Restores a persisted `KvSnapshot` via IoUringReader (io_uring + O_DIRECT with
 * pread fallback) and validates magic, version, and prefix hash.
 */
bool load_kv_snapshot_file(const std::string& dir,
                           std::string_view model_key,
                           KvSnapshot& out_snap);

/**
 * Computes a deterministic per-model subdirectory under `base_dir`:
 * `<base_dir>/<model_slug>-<hash16>` using a 64-bit FNV-1a fingerprint of
 * model identity, architecture, dimensions, and KV cache type.
 */
[[nodiscard]] std::string resolve_model_kv_cache_dir(
    const std::string& base_dir,
    const std::string& model_id,
    const std::string& arch,
    int64_t n_vocab,
    int64_t n_layers,
    int64_t n_embd,
    int64_t n_head_kv,
    ggml_type kv_type);

/**
 * Removes persisted `.kvsnap`, `.kv`, and `.kvsnap.tmp.*` files in `dir`.
 * When `recursive` is true, also clears all model subdirectories and removes
 * empty subdirectories. Returns the number of files removed.
 */
[[nodiscard]] size_t clear_kv_snapshot_dir(const std::string& dir, bool recursive = false);

/**
 * Returns total size in bytes of persisted `.kvsnap` / `.kv` files in `dir`.
 */
[[nodiscard]] size_t kv_snapshot_dir_bytes(const std::string& dir);

}  // namespace onion_gguf
