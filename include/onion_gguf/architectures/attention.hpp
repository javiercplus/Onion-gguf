#pragma once

#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/memory/expert_tier_cache.hpp"
#include "onion_gguf/memory/memory_pool.hpp"
#include "onion_gguf/memory/vram_layer_cache.hpp"
#include "onion_gguf/memory/vram_ring_buffer.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace onion_gguf {
namespace detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start, Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

/**
 * Unified view over pinned (VramLayerCache) or streaming (VramRingBuffer) layer weights.
 */
struct LayerTensorView {
    const VramLayerCache& cache;
    const VramRingBuffer& ring;
    int layer_idx;
    size_t vram_slot;
    bool pinned;

    ggml_tensor* get(const std::string& name) const {
        return pinned ? cache.get_tensor(layer_idx, name) : ring.get_tensor(vram_slot, name);
    }

    ggml_tensor* try_get(const std::string& name) const noexcept {
        return pinned ? cache.try_get_tensor(layer_idx, name) : ring.try_get_tensor(vram_slot, name);
    }
};

inline ggml_tensor* find_resident(const std::unordered_map<std::string, ggml_tensor*>& map,
                                  const std::string& name) {
    auto it = map.find(name);
    if (it == map.end()) {
        throw std::runtime_error("DoubleBufferedPipeline: missing resident tensor " + name);
    }
    return it->second;
}

inline ggml_tensor* find_resident_or_null(const std::unordered_map<std::string, ggml_tensor*>& map,
                                          const std::string& name) noexcept {
    auto it = map.find(name);
    return (it == map.end()) ? nullptr : it->second;
}

struct AttentionResult {
    ggml_tensor* attn_out = nullptr;
    ggml_tensor* k_write  = nullptr;
    ggml_tensor* v_write  = nullptr;
};

struct Mamba2Result {
    ggml_tensor* ssm_out    = nullptr;
    ggml_tensor* conv_write = nullptr;
    ggml_tensor* ssm_write  = nullptr;
};

struct KdaResult {
    ggml_tensor* attn_out     = nullptr;
    ggml_tensor* conv_write_q = nullptr;
    ggml_tensor* conv_write_k = nullptr;
    ggml_tensor* conv_write_v = nullptr;
    ggml_tensor* ssm_write    = nullptr;
};

[[nodiscard]] int64_t infer_kv_dim(const GgufIndex& idx);
[[nodiscard]] int infer_rope_mode(const std::string& arch) noexcept;
[[nodiscard]] bool probe_flash_attn_support(ggml_backend_t backend,
                                            const GgufIndex& idx,
                                            ggml_type kv_type) noexcept;

AttentionResult build_gqa_attention(ggml_context* ctx,
                                    ggml_backend_t backend,
                                    const ModelHyperparams& hparams,
                                    const LayerTensorView& weights,
                                    const std::string& prefix,
                                    ggml_tensor* cur,
                                    ggml_tensor* pos_tensor,
                                    int32_t pos,
                                    ggml_tensor* k_cache,
                                    ggml_tensor* v_cache,
                                    bool is_cuda,
                                    bool flash_attn_enabled,
                                    bool is_swa = false,
                                    ggml_tensor* static_kq_mask = nullptr,
                                    size_t static_kv_len = 0);

/**
 * Result of a batched (n_tokens > 1) GQA attention build. When `supported` is
 * false the caller must fall back to the per-token `build_gqa_attention` path
 * (e.g. gated-Q or flash-attention-unsupported layers).
 */
struct GqaBatchResult {
    ggml_tensor* attn_out = nullptr;  // [n_embd, N]
    ggml_tensor* k_write  = nullptr;
    ggml_tensor* v_write  = nullptr;
    ggml_tensor* mask     = nullptr;  // [total_kv, N] F16 input; fill on host after allocr
    int64_t kv_start = 0;
    int64_t total_kv = 0;
    bool supported = false;
};

/**
 * Builds a single FlashAttention graph over `N` query tokens:
 *   cur       : [n_embd, N] F32 input
 *   positions : [N] I32 absolute positions (start_pos .. start_pos+N-1)
 * KV cache rows [start_pos, start_pos+N-1] are written in one `ggml_cpy`. The
 * returned `mask` [total_kv, N] F16 must be filled (0 = attend, -inf = masked)
 * after graph allocation and before compute.
 */
GqaBatchResult build_gqa_attention_batch(ggml_context* ctx,
                                         ggml_backend_t backend,
                                         const ModelHyperparams& hparams,
                                         const LayerTensorView& weights,
                                         const std::string& prefix,
                                         ggml_tensor* cur,
                                         ggml_tensor* positions,
                                         int32_t start_pos,
                                         ggml_tensor* k_cache,
                                         ggml_tensor* v_cache,
                                         bool is_cuda,
                                         bool flash_attn_enabled,
                                         bool is_swa);

/**
 * Fills a `[total_kv, n_tokens]` F16 causal (+ optional sliding-window) mask:
 * 0 for attended KV rows, -inf otherwise. `kv_start` is the absolute KV row that
 * column 0 of the view corresponds to.
 */
void fill_causal_mask(std::vector<ggml_fp16_t>& out,
                      int64_t total_kv,
                      int64_t kv_start,
                      size_t n_tokens,
                      int32_t start_pos,
                      int64_t sliding_window,
                      bool swa);

Mamba2Result build_mamba2_ssm(ggml_context* ctx,
                              const ModelHyperparams& hp,
                              const LayerTensorView& weights,
                              const std::string& prefix,
                              ggml_tensor* cur,
                              ggml_tensor* conv_state,
                              ggml_tensor* ssm_state,
                              ggml_tensor* ids_t);

KdaResult build_bailingmoe3_kda(ggml_context* ctx,
                                const ModelHyperparams& hp,
                                const LayerTensorView& weights,
                                const std::string& prefix,
                                ggml_tensor* cur,
                                ggml_tensor* conv_state,
                                ggml_tensor* ssm_state);

AttentionResult build_bailingmoe3_mla(ggml_context* ctx,
                                      const ModelHyperparams& hp,
                                      const LayerTensorView& weights,
                                      const std::string& prefix,
                                      ggml_tensor* cur,
                                      ggml_tensor* pos_tensor,
                                      int32_t pos,
                                      ggml_tensor* k_cache,
                                      ggml_tensor* v_cache);

/**
 * Hyper-Connections post-injection: h_out[c,:] = h_res[c,:] + (2*sigmoid(inj[c])) * sub_out.
 */
ggml_tensor* build_hc_post(ggml_context* ctx,
                           int64_t n_embd,
                           int64_t hc_count,
                           ggml_tensor* h_res,
                           ggml_tensor* sub_out,
                           ggml_tensor* inj);

/**
 * Decompress-Once L3 scratchpad helper for quantized RAM-resident experts.
 */
ggml_tensor* make_cpu_expert_weight(ggml_context* ctx,
                                    const TensorLocation& loc,
                                    const uint8_t* raw_ptr,
                                    bool decompress_to_l3,
                                    AlignedHostBuffer& l3_buf,
                                    std::vector<float>& row_tmp);

}  // namespace detail
}  // namespace onion_gguf
