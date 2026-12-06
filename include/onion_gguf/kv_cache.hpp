#pragma once

#include "onion_gguf/memory_pool.hpp"
#include "onion_gguf/raii.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace onion_gguf {

/**
 * Persistent per-layer KV cache (F16 or Q8_0) for autoregressive decoding.
 * Move-only RAII: owns ggml_backend_buffer_t, ggml_context, and (in Phase 5.4)
 * optional O_DIRECT NVMe spill UniqueFd + bounce buffer.
 */
class KvCache {
public:
    KvCache() noexcept = default;
    KvCache(ggml_backend_t backend,
            int n_layers,
            int64_t kv_dim,
            size_t ctx_size,
            ggml_type kv_type,
            bool offload_nvme = false,
            std::string offload_dir = "/tmp");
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

    void prepare_layer_kv(int layer_idx, int32_t pos);
    void commit_layer_kv(int layer_idx, int32_t pos);

    [[nodiscard]] ggml_tensor* k_tensor(int layer_idx) const;
    [[nodiscard]] ggml_tensor* v_tensor(int layer_idx) const;

    [[nodiscard]] size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] size_t ctx_size() const noexcept { return ctx_size_; }
    [[nodiscard]] int64_t kv_dim() const noexcept { return kv_dim_; }
    [[nodiscard]] ggml_type kv_type() const noexcept { return kv_type_; }
    [[nodiscard]] bool is_offloaded() const noexcept { return offload_nvme_; }

    static size_t estimate_vram_bytes(ggml_backend_t backend,
                                      int n_layers,
                                      int64_t kv_dim,
                                      size_t ctx_size,
                                      ggml_type kv_type,
                                      bool offload_nvme);

private:
    int n_layers_ = 0;
    int64_t kv_dim_ = 0;
    size_t ctx_size_ = 0;
    ggml_type kv_type_ = GGML_TYPE_F16;
    bool offload_nvme_ = false;
    size_t vram_bytes_ = 0;
    size_t row_bytes_ = 0;
    size_t layer_tensor_bytes_ = 0;
    size_t layer_aligned_bytes_ = 0;

    ggml_backend_buffer_ptr vram_buffer_;
    ggml_context_ptr meta_ctx_;
    std::vector<ggml_tensor*> k_caches_;
    std::vector<ggml_tensor*> v_caches_;

    // Used when offload_nvme_ == true (Milestone 5.4)
    UniqueFd spill_fd_;
    bool spill_o_direct_ = false;
    AlignedHostBuffer bounce_buf_;

    // Phase 7: Longest-common-prefix tracking for prompt KV cache reuse
    std::vector<int32_t> cached_tokens_;
};

}  // namespace onion_gguf
