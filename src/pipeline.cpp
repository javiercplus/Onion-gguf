#include "onion_gguf/pipeline.hpp"

#include <numeric>
#include "onion_gguf/moe_router.hpp"
#include "onion_gguf/raii.hpp"

#include "ggml-cpu.h"
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include "ggml-cuda.h"
#endif
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
#include "ggml-vulkan.h"
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <set>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace onion_gguf {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// Decompress-Once L3 scratchpad helper: for quantized RAM-resident experts receiving U >= 4 tokens
// in a physical prefill batch, dequantizes the 2D weight matrix once into a 64B-aligned Q8_0 L3
// scratchpad (falling back to F16 if ne0 % QK8_0 != 0) so ggml-cpu runs vectorized AVX2
// ggml_vec_dot_q8_0_q8_0 instead of decoding IQ2_XS/IQ2_XXS codebooks U times.
ggml_tensor* make_cpu_expert_weight(ggml_context* ctx,
                                    const TensorLocation& loc,
                                    const uint8_t* raw_ptr,
                                    bool decompress_to_l3,
                                    AlignedHostBuffer& l3_buf,
                                    std::vector<float>& row_tmp) {
    if (decompress_to_l3 && ggml_is_quantized(loc.type) && loc.type != GGML_TYPE_Q8_0 && loc.n_dims == 2) {
        const auto* traits = ggml_get_type_traits(loc.type);
        if (traits && traits->to_float) {
            const int64_t ne0 = loc.ne[0];
            const int64_t ne1 = loc.ne[1];
            const size_t src_row_bytes = ggml_row_size(loc.type, ne0);
            const auto* q8_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
            const bool use_q8_0 = (q8_cpu && q8_cpu->from_float &&
                                   (ne0 % ggml_blck_size(GGML_TYPE_Q8_0) == 0));
            const ggml_type dst_type = use_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            const size_t dst_row_bytes = ggml_row_size(dst_type, ne0);
            const size_t dst_bytes = dst_row_bytes * static_cast<size_t>(ne1);
            if (l3_buf.capacity() < dst_bytes) {
                l3_buf = AlignedHostBuffer(align_up_size(dst_bytes, kDirectIoBlockSize), false);
            }
            if (row_tmp.size() < static_cast<size_t>(ne0)) {
                row_tmp.resize(static_cast<size_t>(ne0));
            }
            uint8_t* dst_base = l3_buf.data();
            for (int64_t r = 0; r < ne1; ++r) {
                traits->to_float(raw_ptr + static_cast<size_t>(r) * src_row_bytes, row_tmp.data(), ne0);
                if (use_q8_0) {
                    q8_cpu->from_float(row_tmp.data(), dst_base + static_cast<size_t>(r) * dst_row_bytes, ne0);
                } else {
                    ggml_fp32_to_fp16_row(
                        row_tmp.data(),
                        reinterpret_cast<ggml_fp16_t*>(dst_base + static_cast<size_t>(r) * dst_row_bytes),
                        ne0);
                }
            }
            ggml_tensor* t = ggml_new_tensor_2d(ctx, dst_type, ne0, ne1);
            t->data = l3_buf.data();
            return t;
        }
    }
    ggml_tensor* t = ggml_new_tensor(ctx, loc.type, loc.n_dims, loc.ne.data());
    t->data = const_cast<uint8_t*>(raw_ptr);
    return t;
}

ggml_tensor* find_resident(const std::unordered_map<std::string, ggml_tensor*>& map,
                           const std::string& name) {
    auto it = map.find(name);
    if (it == map.end()) {
        throw std::runtime_error("DoubleBufferedPipeline: missing resident tensor " + name);
    }
    return it->second;
}

ggml_tensor* find_resident_or_null(const std::unordered_map<std::string, ggml_tensor*>& map,
                                   const std::string& name) noexcept {
    auto it = map.find(name);
    return (it == map.end()) ? nullptr : it->second;
}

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

int64_t infer_kv_dim(const GgufIndex& idx) {
    // MLA layers (e.g. bailingmoe3) store compressed latent [kv_lora_rank + qk_rope_head_dim] per token.
    for (const auto& layer : idx.layers()) {
        if (layer.is_nextn) continue;
        for (const auto& t : layer.tensors) {
            if (t.name.ends_with(".attn_kv_a_mqa.weight")) {
                return t.ne[1];
            }
        }
    }
    for (const auto& layer : idx.layers()) {
        if (layer.is_nextn || layer.is_recurrent) continue;
        for (const auto& t : layer.tensors) {
            if (t.name.ends_with(".attn_k.weight")) {
                return t.ne[1];
            }
        }
    }
    const int64_t n_embd = std::max<int64_t>(1, idx.hparams().n_embd);
    const int64_t n_head = std::max<int64_t>(1, idx.hparams().n_head);
    const int64_t n_kv   = idx.hparams().n_head_kv > 0 ? idx.hparams().n_head_kv : n_head;
    if (idx.hparams().key_length > 0) {
        return static_cast<int64_t>(idx.hparams().key_length) * n_kv;
    }
    return (n_embd / n_head) * n_kv;
}

int infer_rope_mode(const std::string& arch) noexcept {
    if (arch == "qwen2" || arch == "qwen2moe" || arch == "qwen3" || arch == "qwen3moe" ||
        arch == "qwen4" || arch == "qwen4exp" || arch == "gpt-oss" ||
        arch == "bailingmoe" || arch == "bailingmoe2" || arch == "bailingmoe3") {
        return GGML_ROPE_TYPE_NEOX;
    }
    return GGML_ROPE_TYPE_NORMAL;
}

struct AttentionResult {
    ggml_tensor* attn_out = nullptr;
    ggml_tensor* k_write  = nullptr;
    ggml_tensor* v_write  = nullptr;
};

bool backend_is_cuda(ggml_backend_t backend) noexcept {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
    return backend != nullptr && ggml_backend_is_cuda(backend);
#else
    (void)backend;
    return false;
#endif
}

bool probe_flash_attn_support(ggml_backend_t backend, const GgufIndex& idx, ggml_type kv_type) noexcept {
    if (!backend) {
        return false;
    }
    const auto& hp = idx.hparams();
    const int64_t n_head = std::max<int64_t>(1, hp.n_head);
    const bool has_mla = (hp.kv_lora_rank > 0);
    const int64_t n_head_kv = has_mla ? 1 : (hp.n_head_kv > 0 ? hp.n_head_kv : n_head);
    int64_t dk = 0;
    int64_t dv = 0;
    if (has_mla) {
        const int64_t qk_rope = hp.rope_dimension_count > 0 ? hp.rope_dimension_count : 64;
        dk = static_cast<int64_t>(hp.kv_lora_rank) + qk_rope;
        dv = static_cast<int64_t>(hp.kv_lora_rank);
    } else {
        dk = hp.key_length > 0 ? hp.key_length : (hp.n_embd / n_head);
        dv = hp.value_length > 0 ? hp.value_length : dk;
    }
    if (dk <= 0 || dv <= 0) {
        return false;
    }
    // ggml_flash_attn_ext requires 16-byte aligned row strides on Q (F32 => dk % 4 == 0)
    if ((dk * static_cast<int64_t>(sizeof(float))) % 16 != 0) {
        return false;
    }
    if (ggml_is_quantized(kv_type) &&
        ((dk % ggml_blck_size(kv_type) != 0) || (dv % ggml_blck_size(kv_type) != 0))) {
        return false;
    }
    const size_t ctx_size = ggml_tensor_overhead() * 8;
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        return false;
    }
    ggml_tensor* q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, dk, 1, n_head, 1);
    ggml_tensor* k = ggml_new_tensor_4d(ctx.get(), kv_type, dk, 1, n_head_kv, 1);
    ggml_tensor* v = ggml_new_tensor_4d(ctx.get(), kv_type, dv, 1, n_head_kv, 1);
    if (!q || !k || !v) {
        return false;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
    ggml_tensor* fa = ggml_flash_attn_ext(ctx.get(), q, k, v, nullptr, scale, 0.0f, 0.0f);
    return fa != nullptr && ggml_backend_supports_op(backend, fa);
}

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
                                    size_t static_kv_len = 0) {
    ggml_tensor* wo   = weights.get(prefix + "attn_output.weight");
    ggml_tensor* wq   = weights.try_get(prefix + "attn_q.weight");
    ggml_tensor* wk   = weights.try_get(prefix + "attn_k.weight");
    ggml_tensor* wv   = weights.try_get(prefix + "attn_v.weight");
    ggml_tensor* wqkv = weights.try_get(prefix + "attn_qkv.weight");

    const int64_t n_head    = std::max<int64_t>(1, hparams.n_head);
    const int64_t n_head_kv = hparams.n_head_kv > 0 ? hparams.n_head_kv : n_head;

    ggml_tensor* q = nullptr;
    ggml_tensor* k = nullptr;
    ggml_tensor* v = nullptr;
    bool gated_q   = false;
    int64_t q_dim  = 0;
    int64_t head_dim = 0;
    int64_t kv_dim   = 0;

    if (wq != nullptr && wk != nullptr && wv != nullptr) {
        q = ggml_mul_mat(ctx, wq, cur);
        k = ggml_mul_mat(ctx, wk, cur);
        v = ggml_mul_mat(ctx, wv, cur);
        if (ggml_tensor* bq = weights.try_get(prefix + "attn_q.bias")) {
            q = ggml_add(ctx, q, bq);
        }
        if (ggml_tensor* bk = weights.try_get(prefix + "attn_k.bias")) {
            k = ggml_add(ctx, k, bk);
        }
        if (ggml_tensor* bv = weights.try_get(prefix + "attn_v.bias")) {
            v = ggml_add(ctx, v, bv);
        }
        gated_q = (wq->ne[1] == 2 * wo->ne[0]);
        q_dim = gated_q ? wo->ne[0] : wq->ne[1];
        if (q_dim % n_head != 0 || n_head % n_head_kv != 0) {
            throw std::runtime_error("build_gqa_attention: invalid head configuration");
        }
        head_dim = q_dim / n_head;
        kv_dim   = head_dim * n_head_kv;
        if (wk->ne[1] != kv_dim || wv->ne[1] != kv_dim) {
            throw std::runtime_error("build_gqa_attention: K/V projection dimensions mismatch head_dim * n_head_kv");
        }
    } else if (wqkv != nullptr) {
        ggml_tensor* qkv = ggml_mul_mat(ctx, wqkv, cur);
        if (ggml_tensor* bqkv = weights.try_get(prefix + "attn_qkv.bias")) {
            qkv = ggml_add(ctx, qkv, bqkv);
        }
        q_dim = wo->ne[0];
        if (q_dim % n_head != 0 || n_head % n_head_kv != 0) {
            throw std::runtime_error("build_gqa_attention: invalid fused QKV head configuration");
        }
        head_dim = q_dim / n_head;
        kv_dim   = head_dim * n_head_kv;
        if (wqkv->ne[1] != q_dim + 2 * kv_dim) {
            throw std::runtime_error("build_gqa_attention: fused attn_qkv.weight dimension mismatch");
        }
        q = ggml_cont(ctx, ggml_view_1d(ctx, qkv, q_dim, 0));
        k = ggml_cont(ctx, ggml_view_1d(ctx, qkv, kv_dim, static_cast<size_t>(q_dim) * sizeof(float)));
        v = ggml_cont(ctx, ggml_view_1d(ctx, qkv, kv_dim, static_cast<size_t>(q_dim + kv_dim) * sizeof(float)));
    } else {
        throw std::runtime_error("build_gqa_attention: missing attn_q/k/v or attn_qkv weight for " + prefix);
    }

    ggml_tensor* q_gate = nullptr;
    if (gated_q) {
        // Interleaved per-head layout [2 * head_dim, n_head]: [Q_h, Gate_h]
        ggml_tensor* q_2d = ggml_reshape_2d(ctx, q, 2 * head_dim, n_head);
        q_gate = ggml_reshape_1d(
            ctx,
            ggml_cont(ctx, ggml_view_2d(ctx, q_2d, head_dim, n_head, q_2d->nb[1],
                                        static_cast<size_t>(head_dim) * sizeof(float))),
            q_dim);
        q = ggml_reshape_1d(
            ctx,
            ggml_cont(ctx, ggml_view_2d(ctx, q_2d, head_dim, n_head, q_2d->nb[1], 0)),
            q_dim);
    }

    const int rope_dims = hparams.rope_dimension_count > 0
                              ? hparams.rope_dimension_count
                              : static_cast<int>(head_dim);
    const int rope_mode = infer_rope_mode(hparams.arch);
    const bool is_yarn  = (hparams.rope_scaling_type == "yarn" && hparams.rope_scaling_factor > 1.0f);
    const float freq_scale = is_yarn ? (1.0f / hparams.rope_scaling_factor) : 1.0f;
    const float ext_factor = is_yarn ? 1.0f : 0.0f;
    const float beta_fast  = is_yarn ? 32.0f : 0.0f;
    const float beta_slow  = is_yarn ? 1.0f : 0.0f;
    const int n_ctx_orig = hparams.rope_orig_ctx > 0
                               ? hparams.rope_orig_ctx
                               : (hparams.context_length > 0 ? hparams.context_length : 4096);

    // Reshape for QK-Norm (Qwen3/Qwen4) and RoPE: [head_dim, n_heads, n_tokens(=1)]
    ggml_tensor* q_3d = ggml_reshape_3d(ctx, q, head_dim, n_head, 1);
    ggml_tensor* k_3d = ggml_reshape_3d(ctx, k, head_dim, n_head_kv, 1);

    if (ggml_tensor* q_norm = weights.try_get(prefix + "attn_q_norm.weight")) {
        q_3d = ggml_mul(ctx, ggml_rms_norm(ctx, q_3d, hparams.rms_norm_eps), q_norm);
    }
    if (ggml_tensor* k_norm = weights.try_get(prefix + "attn_k_norm.weight")) {
        k_3d = ggml_mul(ctx, ggml_rms_norm(ctx, k_3d, hparams.rms_norm_eps), k_norm);
    }

    ggml_tensor* q_rope = q_3d;
    ggml_tensor* k_rope = k_3d;
    if (!hparams.rope_none) {
        q_rope = ggml_rope_ext(ctx, q_3d, pos_tensor, nullptr,
                               rope_dims, rope_mode, n_ctx_orig,
                               hparams.rope_freq_base, freq_scale, ext_factor, 1.0f, beta_fast, beta_slow);
        k_rope = ggml_rope_ext(ctx, k_3d, pos_tensor, nullptr,
                               rope_dims, rope_mode, n_ctx_orig,
                               hparams.rope_freq_base, freq_scale, ext_factor, 1.0f, beta_fast, beta_slow);
    }

    ggml_tensor* k_flat = ggml_reshape_1d(ctx, k_rope, kv_dim);

    ggml_tensor* k_write = nullptr;
    ggml_tensor* v_write = nullptr;
    ggml_tensor* k_src_for_view = k_cache;
    ggml_tensor* v_src_for_view = v_cache;
    int64_t kv_start = 0;
    int64_t n_kv = 0;

    if (static_kv_len > 0) {
        ggml_tensor* k_2d = ggml_reshape_2d(ctx, k_flat, kv_dim, 1);
        ggml_tensor* v_2d = ggml_reshape_2d(ctx, v, kv_dim, 1);
        k_write = ggml_set_rows(ctx, k_cache, k_2d, pos_tensor);
        v_write = ggml_set_rows(ctx, v_cache, v_2d, pos_tensor);
        k_src_for_view = k_write;
        v_src_for_view = v_write;
        n_kv = static_cast<int64_t>(static_kv_len);
    } else {
        // Store K and V at row `pos` in persistent KV cache
        const size_t row_offset = static_cast<size_t>(pos) * k_cache->nb[1];
        ggml_tensor* k_dst = ggml_view_1d(ctx, k_cache, kv_dim, row_offset);
        ggml_tensor* v_dst = ggml_view_1d(ctx, v_cache, kv_dim, row_offset);
        k_write = ggml_cpy(ctx, k_flat, k_dst);
        v_write = ggml_cpy(ctx, v, v_dst);

        // Alternating Sliding Window Attention (SWA): restrict KV window to [pos - swa + 1, pos]
        kv_start = (is_swa && hparams.sliding_window > 0 && (pos + 1) > hparams.sliding_window)
                       ? static_cast<int64_t>(pos + 1 - hparams.sliding_window)
                       : 0;
        n_kv = static_cast<int64_t>(pos) + 1 - kv_start;
    }

    const size_t head_bytes = ggml_row_size(k_cache->type, head_dim);
    const size_t kv_base_off = static_cast<size_t>(kv_start) * k_cache->nb[1];
    const float scale = (hparams.attention_scale > 0.0f)
                            ? hparams.attention_scale
                            : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    ggml_tensor* q_perm = ggml_permute(ctx, q_rope, 0, 2, 1, 3);  // [head_dim, 1, n_head]
    ggml_tensor* k_view = ggml_view_3d(ctx, k_src_for_view, head_dim, n_head_kv, n_kv, head_bytes, k_cache->nb[1], kv_base_off);
    ggml_tensor* v_view = ggml_view_3d(ctx, v_src_for_view, head_dim, n_head_kv, n_kv, head_bytes, v_cache->nb[1], kv_base_off);

    ggml_tensor* attn_sinks = weights.try_get(prefix + "attn_sinks.weight");

    ggml_tensor* attn_ctx = nullptr;
    const bool can_try_flash_attn =
        flash_attn_enabled &&
        backend != nullptr &&
        (q_perm->nb[1] % 16 == 0 && q_perm->nb[2] % 16 == 0 && q_perm->nb[3] % 16 == 0) &&
        (k_view->type == GGML_TYPE_F16 || k_view->type == GGML_TYPE_Q8_0 ||
         k_view->type == GGML_TYPE_Q4_0 || k_view->type == GGML_TYPE_F32) &&
        (v_view->type == GGML_TYPE_F16 || v_view->type == GGML_TYPE_Q8_0 ||
         v_view->type == GGML_TYPE_Q4_0 || v_view->type == GGML_TYPE_F32) &&
        (!ggml_is_quantized(k_view->type) || (head_dim % ggml_blck_size(k_view->type) == 0));

    if (can_try_flash_attn) {
        // Fused FlashAttention: handles GQA, Attention Sinks, and native F16/Q8_0 KV
        ggml_tensor* k_perm_fa = ggml_permute(ctx, k_view, 0, 2, 1, 3);  // [head_dim, n_kv, n_head_kv]
        ggml_tensor* v_perm_fa = ggml_permute(ctx, v_view, 0, 2, 1, 3);  // [head_dim, n_kv, n_head_kv]
        ggml_tensor* fa_node   = ggml_flash_attn_ext(ctx, q_perm, k_perm_fa, v_perm_fa, static_kq_mask, scale, 0.0f, 0.0f);
        if (fa_node != nullptr && attn_sinks != nullptr) {
            ggml_flash_attn_ext_set_sinks(fa_node, attn_sinks);
        }
        if (fa_node != nullptr && ggml_backend_supports_op(backend, fa_node)) {
            attn_ctx = fa_node;
        }
    }

    if (attn_ctx == nullptr) {
        // Standard attention fallback (keep K in native Q8_0 on CUDA when head_dim % QK8_0 == 0)
        const bool k_native = (k_view->type == GGML_TYPE_F32 || k_view->type == GGML_TYPE_F16) ||
                              (is_cuda && k_view->type == GGML_TYPE_Q8_0 &&
                               (head_dim % ggml_blck_size(GGML_TYPE_Q8_0) == 0));
        ggml_tensor* k_cast = k_native ? k_view : ggml_cast(ctx, k_view, GGML_TYPE_F32);
        ggml_tensor* k_perm = ggml_permute(ctx, k_cast, 0, 2, 1, 3);  // [head_dim, n_kv, n_head_kv]

        ggml_tensor* kq_raw = ggml_mul_mat(ctx, k_perm, q_perm);      // [n_kv, 1, n_head]
        ggml_tensor* kq = ggml_soft_max_ext(ctx, kq_raw, static_kq_mask, scale, 0.0f);
        if (attn_sinks != nullptr) {
            ggml_soft_max_add_sinks(kq, attn_sinks);
        }

        ggml_tensor* v_cast = (v_view->type == GGML_TYPE_F32 || v_view->type == GGML_TYPE_F16)
                                  ? v_view
                                  : ggml_cast(ctx, v_view, GGML_TYPE_F32);
        ggml_tensor* v_t = ggml_cont(ctx, ggml_permute(ctx, v_cast, 1, 2, 0, 3));  // [n_kv, head_dim, n_head_kv]

        attn_ctx = ggml_mul_mat(ctx, v_t, kq);                        // [head_dim, 1, n_head]
    }

    ggml_tensor* attn_flat = ggml_reshape_1d(ctx, attn_ctx, q_dim);
    if (q_gate != nullptr) {
        attn_flat = ggml_mul(ctx, attn_flat, ggml_sigmoid(ctx, q_gate));
    }
    ggml_tensor* attn_out  = ggml_mul_mat(ctx, wo, attn_flat);
    if (ggml_tensor* bo = weights.try_get(prefix + "attn_output.bias")) {
        attn_out = ggml_add(ctx, attn_out, bo);
    }

    return AttentionResult{attn_out, k_write, v_write};
}

struct Mamba2Result {
    ggml_tensor* ssm_out    = nullptr;
    ggml_tensor* conv_write = nullptr;
    ggml_tensor* ssm_write  = nullptr;
};

Mamba2Result build_mamba2_ssm(ggml_context* ctx,
                              const ModelHyperparams& hp,
                              const LayerTensorView& weights,
                              const std::string& prefix,
                              ggml_tensor* cur,
                              ggml_tensor* conv_state,
                              ggml_tensor* ssm_state,
                              ggml_tensor* ids_t) {
    const int64_t d_inner   = hp.ssm_inner_size;
    const int64_t d_state   = hp.ssm_state_size;
    const int64_t n_group   = hp.ssm_group_count;
    const int64_t n_head    = hp.ssm_time_step_rank;
    const int64_t d_conv    = hp.ssm_conv_kernel;
    const int64_t head_dim  = d_inner / n_head;
    const int64_t conv_ch   = d_inner + 2 * n_group * d_state;
    const float eps         = hp.rms_norm_eps;

    ggml_tensor* w_in      = weights.get(prefix + "ssm_in.weight");
    ggml_tensor* w_conv    = weights.get(prefix + "ssm_conv1d.weight");
    ggml_tensor* w_dt_bias = weights.try_get(prefix + "ssm_dt.bias");
    ggml_tensor* w_a       = weights.get(prefix + "ssm_a");
    ggml_tensor* w_d       = weights.try_get(prefix + "ssm_d");
    ggml_tensor* w_norm    = weights.try_get(prefix + "ssm_norm.weight");
    ggml_tensor* w_out     = weights.get(prefix + "ssm_out.weight");

    ggml_tensor* proj = ggml_mul_mat(ctx, w_in, cur);
    if (ggml_tensor* b_in = weights.try_get(prefix + "ssm_in.bias")) {
        proj = ggml_add(ctx, proj, b_in);
    }

    // Split proj: [z (d_inner), xBC (conv_ch), dt (n_head)]
    ggml_tensor* z      = ggml_cont(ctx, ggml_view_1d(ctx, proj, d_inner, 0));
    ggml_tensor* xbc    = ggml_cont(ctx, ggml_view_1d(ctx, proj, conv_ch, static_cast<size_t>(d_inner) * sizeof(float)));
    ggml_tensor* dt_raw = ggml_cont(ctx, ggml_view_1d(
        ctx, proj, n_head, static_cast<size_t>(d_inner + conv_ch) * sizeof(float)));

    // Causal depthwise conv1d with recurrent conv_state
    ggml_tensor* xbc_3d = ggml_reshape_3d(ctx, xbc, 1, conv_ch, 1);
    ggml_tensor* sx     = ggml_concat(ctx, conv_state, xbc_3d, 0);
    ggml_tensor* new_cs = ggml_view_3d(ctx, sx, d_conv - 1, conv_ch, 1, sx->nb[1], sx->nb[2], sizeof(float));
    ggml_tensor* conv_write = ggml_cpy(ctx, new_cs, conv_state);

    ggml_tensor* conv_out = ggml_reshape_1d(ctx, ggml_ssm_conv(ctx, sx, w_conv), conv_ch);
    if (ggml_tensor* b_conv = weights.try_get(prefix + "ssm_conv1d.bias")) {
        conv_out = ggml_add(ctx, conv_out, b_conv);
    }
    conv_out = ggml_silu(ctx, conv_out);

    ggml_tensor* x_flat = ggml_cont(ctx, ggml_view_1d(ctx, conv_out, d_inner, 0));
    ggml_tensor* B_flat = ggml_cont(ctx, ggml_view_1d(
        ctx, conv_out, n_group * d_state, static_cast<size_t>(d_inner) * sizeof(float)));
    ggml_tensor* C_flat = ggml_cont(ctx, ggml_view_1d(
        ctx, conv_out, n_group * d_state, static_cast<size_t>(d_inner + n_group * d_state) * sizeof(float)));

    ggml_tensor* x_4d = ggml_reshape_4d(ctx, x_flat, head_dim, n_head, 1, 1);
    ggml_tensor* B_4d = ggml_reshape_4d(ctx, B_flat, d_state, n_group, 1, 1);
    ggml_tensor* C_4d = ggml_reshape_4d(ctx, C_flat, d_state, n_group, 1, 1);

    ggml_tensor* dt_1d = w_dt_bias ? ggml_add(ctx, dt_raw, w_dt_bias) : dt_raw;
    ggml_tensor* dt_3d = ggml_reshape_3d(ctx, ggml_softplus(ctx, dt_1d), n_head, 1, 1);
    ggml_tensor* A_2d  = ggml_reshape_2d(ctx, w_a, 1, n_head);

    ggml_tensor* scan = ggml_ssm_scan(ctx, ssm_state, x_4d, dt_3d, A_2d, B_4d, C_4d, ids_t, 1);
    ggml_tensor* y_1d = ggml_cont(ctx, ggml_view_1d(ctx, scan, d_inner, 0));
    ggml_tensor* new_ss = ggml_view_4d(
        ctx, scan, d_state, head_dim, n_head, 1,
        static_cast<size_t>(d_state) * sizeof(float),
        static_cast<size_t>(d_state * head_dim) * sizeof(float),
        static_cast<size_t>(d_state * head_dim * n_head) * sizeof(float),
        static_cast<size_t>(d_inner) * sizeof(float));
    ggml_tensor* ssm_write = ggml_cpy(ctx, new_ss, ssm_state);

    if (w_d != nullptr) {
        ggml_tensor* y_2d = ggml_reshape_2d(ctx, y_1d, head_dim, n_head);
        ggml_tensor* x_2d = ggml_reshape_2d(ctx, x_flat, head_dim, n_head);
        ggml_tensor* d_2d = ggml_reshape_2d(ctx, w_d, 1, n_head);
        y_1d = ggml_reshape_1d(ctx, ggml_add(ctx, y_2d, ggml_mul(ctx, x_2d, d_2d)), d_inner);
    }

    y_1d = ggml_mul(ctx, y_1d, ggml_silu(ctx, z));
    if (w_norm != nullptr) {
        y_1d = ggml_mul(ctx, ggml_rms_norm(ctx, y_1d, eps), w_norm);
    }

    ggml_tensor* out = ggml_mul_mat(ctx, w_out, y_1d);
    if (ggml_tensor* b_out = weights.try_get(prefix + "ssm_out.bias")) {
        out = ggml_add(ctx, out, b_out);
    }
    return Mamba2Result{out, conv_write, ssm_write};
}

struct KdaResult {
    ggml_tensor* attn_out     = nullptr;
    ggml_tensor* conv_write_q = nullptr;
    ggml_tensor* conv_write_k = nullptr;
    ggml_tensor* conv_write_v = nullptr;
    ggml_tensor* ssm_write    = nullptr;
};

KdaResult build_bailingmoe3_kda(ggml_context* ctx,
                                const ModelHyperparams& hp,
                                const LayerTensorView& weights,
                                const std::string& prefix,
                                ggml_tensor* cur,
                                ggml_tensor* conv_state,
                                ggml_tensor* ssm_state) {
    const int64_t n_head   = std::max<int64_t>(1, hp.n_head);
    const int64_t head_dim = hp.kda_head_dim > 0
                                 ? static_cast<int64_t>(hp.kda_head_dim)
                                 : (hp.key_length > 0 ? static_cast<int64_t>(hp.key_length)
                                                      : static_cast<int64_t>(hp.n_embd / n_head));
    const int64_t d_inner  = n_head * head_dim;
    const int64_t d_conv   = hp.ssm_conv_kernel > 1 ? static_cast<int64_t>(hp.ssm_conv_kernel) : 4;
    const float eps        = hp.rms_norm_eps;

    ggml_tensor* wq      = weights.get(prefix + "attn_q.weight");
    ggml_tensor* wk      = weights.get(prefix + "attn_k.weight");
    ggml_tensor* wv      = weights.get(prefix + "attn_v.weight");
    ggml_tensor* wo      = weights.get(prefix + "attn_output.weight");
    ggml_tensor* w_qconv = weights.try_get(prefix + "ssm_conv1d_q.weight");
    if (!w_qconv) w_qconv = weights.try_get(prefix + "ssm_q_conv1d.weight");
    if (!w_qconv) w_qconv = weights.get(prefix + "ssm_q_conv.weight");
    ggml_tensor* w_kconv = weights.try_get(prefix + "ssm_conv1d_k.weight");
    if (!w_kconv) w_kconv = weights.try_get(prefix + "ssm_k_conv1d.weight");
    if (!w_kconv) w_kconv = weights.get(prefix + "ssm_k_conv.weight");
    ggml_tensor* w_vconv = weights.try_get(prefix + "ssm_conv1d_v.weight");
    if (!w_vconv) w_vconv = weights.try_get(prefix + "ssm_v_conv1d.weight");
    if (!w_vconv) w_vconv = weights.get(prefix + "ssm_v_conv.weight");
    ggml_tensor* w_fa    = weights.get(prefix + "ssm_f_a.weight");
    ggml_tensor* w_dtb   = weights.try_get(prefix + "ssm_dt.bias");
    ggml_tensor* w_a     = weights.get(prefix + "ssm_a");
    ggml_tensor* w_beta  = weights.get(prefix + "ssm_beta.weight");
    ggml_tensor* w_ga    = weights.get(prefix + "ssm_g_a.weight");
    ggml_tensor* w_onorm = weights.try_get(prefix + "ssm_norm.weight");
    if (!w_onorm) w_onorm = weights.try_get(prefix + "ssm_o_norm.weight");

    auto run_causal_conv = [&](int slot, ggml_tensor* w_proj, ggml_tensor* w_conv, ggml_tensor*& out_write) -> ggml_tensor* {
        ggml_tensor* p    = ggml_mul_mat(ctx, w_proj, cur);
        ggml_tensor* p_3d = ggml_reshape_3d(ctx, p, 1, d_inner, 1);
        ggml_tensor* cs_slice = ggml_view_3d(
            ctx, conv_state, d_conv - 1, d_inner, 1,
            conv_state->nb[1], conv_state->nb[2],
            static_cast<size_t>(slot * d_inner) * conv_state->nb[1]);
        ggml_tensor* sx = ggml_concat(ctx, cs_slice, p_3d, 0);
        ggml_tensor* new_cs = ggml_view_3d(
            ctx, sx, d_conv - 1, d_inner, 1, sx->nb[1], sx->nb[2], sizeof(float));
        out_write = ggml_cpy(ctx, new_cs, cs_slice);
        ggml_tensor* cw_2d = ggml_reshape_2d(ctx, w_conv, d_conv, d_inner);
        ggml_tensor* c_out = ggml_silu(ctx, ggml_reshape_1d(ctx, ggml_ssm_conv(ctx, sx, cw_2d), d_inner));
        return ggml_reshape_4d(ctx, c_out, head_dim, n_head, 1, 1);
    };

    ggml_tensor* cw_q = nullptr;
    ggml_tensor* cw_k = nullptr;
    ggml_tensor* cw_v = nullptr;
    ggml_tensor* q = run_causal_conv(0, wq, w_qconv, cw_q);
    ggml_tensor* k = run_causal_conv(1, wk, w_kconv, cw_k);
    ggml_tensor* v = run_causal_conv(2, wv, w_vconv, cw_v);

    q = ggml_l2_norm(ctx, q, eps);
    k = ggml_l2_norm(ctx, k, eps);

    ggml_tensor* gate = ggml_mul_mat(ctx, w_fa, cur);
    if (w_dtb != nullptr) {
        gate = ggml_add(ctx, gate, w_dtb);
    }
    gate = ggml_reshape_3d(ctx, gate, head_dim, n_head, 1);
    ggml_tensor* a = ggml_reshape_3d(ctx, w_a, 1, n_head, 1);
    gate = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_mul(ctx, gate, a)), hp.kda_gate_lower_bound);
    gate = ggml_reshape_4d(ctx, gate, head_dim, n_head, 1, 1);

    ggml_tensor* beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, ggml_mul_mat(ctx, w_beta, cur), 1, n_head, 1, 1));

    ggml_tensor* gdn = ggml_gated_delta_net_ext(
        ctx, q, k, v, gate, beta, ssm_state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor* out = ggml_cont(ctx, ggml_view_3d(
        ctx, gdn, head_dim, n_head, 1,
        static_cast<size_t>(head_dim) * sizeof(float),
        static_cast<size_t>(d_inner) * sizeof(float), 0));
    ggml_tensor* new_ss = ggml_view_4d(
        ctx, gdn, head_dim, head_dim, n_head, 1,
        static_cast<size_t>(head_dim) * sizeof(float),
        static_cast<size_t>(head_dim * head_dim) * sizeof(float),
        static_cast<size_t>(head_dim * head_dim * n_head) * sizeof(float),
        static_cast<size_t>(d_inner) * sizeof(float));
    ggml_tensor* ssm_write = ggml_cpy(ctx, new_ss, ssm_state);

    ggml_tensor* out_gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_ga, cur), head_dim, n_head, 1);
    out = ggml_rms_norm(ctx, out, eps);
    if (w_onorm != nullptr) {
        out = ggml_mul(ctx, out, w_onorm);
    }
    out = ggml_mul(ctx, out, ggml_sigmoid(ctx, out_gate));
    ggml_tensor* attn_out = ggml_mul_mat(ctx, wo, ggml_reshape_1d(ctx, out, d_inner));
    return KdaResult{attn_out, cw_q, cw_k, cw_v, ssm_write};
}

AttentionResult build_bailingmoe3_mla(ggml_context* ctx,
                                      const ModelHyperparams& hp,
                                      const LayerTensorView& weights,
                                      const std::string& prefix,
                                      ggml_tensor* cur,
                                      ggml_tensor* pos_tensor,
                                      int32_t pos,
                                      ggml_tensor* k_cache,
                                      ggml_tensor* v_cache) {
    const int64_t n_head           = std::max<int64_t>(1, hp.n_head);
    const int64_t qk_head_dim      = hp.key_length_mla > 0 ? hp.key_length_mla : hp.key_length;
    const int64_t v_head_dim       = hp.value_length_mla > 0 ? hp.value_length_mla : hp.value_length;
    const int64_t qk_rope_head_dim = hp.rope_dimension_count > 0 ? hp.rope_dimension_count : (qk_head_dim / 2);
    const int64_t qk_nope_head_dim = qk_head_dim - qk_rope_head_dim;
    const int64_t kv_lora_rank     = hp.kv_lora_rank;
    const int64_t kv_total_dim     = kv_lora_rank + qk_rope_head_dim;
    const float eps                = hp.rms_norm_eps;
    const float kq_scale           = 1.0f / std::sqrt(static_cast<float>(qk_head_dim));

    ggml_tensor* q_all = nullptr;
    if (ggml_tensor* wq_a = weights.try_get(prefix + "attn_q_a.weight")) {
        q_all = ggml_mul_mat(ctx, wq_a, cur);
        if (ggml_tensor* q_a_norm = weights.try_get(prefix + "attn_q_a_norm.weight")) {
            q_all = ggml_mul(ctx, ggml_rms_norm(ctx, q_all, eps), q_a_norm);
        }
        q_all = ggml_mul_mat(ctx, weights.get(prefix + "attn_q_b.weight"), q_all);
    } else {
        q_all = ggml_mul_mat(ctx, weights.get(prefix + "attn_q.weight"), cur);
    }

    ggml_tensor* q_nope = ggml_view_3d(
        ctx, q_all, qk_nope_head_dim, n_head, 1,
        static_cast<size_t>(qk_head_dim) * sizeof(float),
        static_cast<size_t>(qk_head_dim * n_head) * sizeof(float), 0);
    ggml_tensor* q_pe = ggml_view_3d(
        ctx, q_all, qk_rope_head_dim, n_head, 1,
        static_cast<size_t>(qk_head_dim) * sizeof(float),
        static_cast<size_t>(qk_head_dim * n_head) * sizeof(float),
        static_cast<size_t>(qk_nope_head_dim) * sizeof(float));

    ggml_tensor* kv_all = ggml_mul_mat(ctx, weights.get(prefix + "attn_kv_a_mqa.weight"), cur);
    ggml_tensor* kv_lat = ggml_cont(ctx, ggml_view_1d(ctx, kv_all, kv_lora_rank, 0));
    ggml_tensor* k_pe   = ggml_view_3d(
        ctx, kv_all, qk_rope_head_dim, 1, 1,
        static_cast<size_t>(kv_total_dim) * sizeof(float),
        static_cast<size_t>(kv_total_dim) * sizeof(float),
        static_cast<size_t>(kv_lora_rank) * sizeof(float));

    const int rope_mode  = infer_rope_mode(hp.arch);
    const int n_ctx_orig = hp.rope_orig_ctx > 0 ? hp.rope_orig_ctx : (hp.context_length > 0 ? hp.context_length : 4096);
    q_pe = ggml_rope_ext(ctx, ggml_cont(ctx, q_pe), pos_tensor, nullptr,
                         static_cast<int>(qk_rope_head_dim), rope_mode, n_ctx_orig,
                         hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k_pe = ggml_rope_ext(ctx, ggml_cont(ctx, k_pe), pos_tensor, nullptr,
                         static_cast<int>(qk_rope_head_dim), rope_mode, n_ctx_orig,
                         hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    if (ggml_tensor* kv_a_norm = weights.try_get(prefix + "attn_kv_a_norm.weight")) {
        kv_lat = ggml_mul(ctx, ggml_rms_norm(ctx, kv_lat, eps), kv_a_norm);
    }

    ggml_tensor* wk_b = weights.get(prefix + "attn_k_b.weight");
    q_nope = ggml_cont(ctx, ggml_permute(ctx, q_nope, 0, 2, 1, 3));
    q_nope = ggml_mul_mat(ctx, wk_b, q_nope);
    q_nope = ggml_permute(ctx, q_nope, 0, 2, 1, 3);

    ggml_tensor* q     = ggml_concat(ctx, q_nope, q_pe, 0);
    ggml_tensor* kv_3d = ggml_reshape_3d(ctx, kv_lat, kv_lora_rank, 1, 1);
    ggml_tensor* k_3d  = ggml_concat(ctx, kv_3d, k_pe, 0);
    ggml_tensor* k_flat = ggml_reshape_1d(ctx, k_3d, kv_total_dim);

    const size_t row_offset = static_cast<size_t>(pos) * k_cache->nb[1];
    ggml_tensor* k_write = ggml_cpy(ctx, k_flat, ggml_view_1d(ctx, k_cache, kv_total_dim, row_offset));
    ggml_tensor* v_write = ggml_cpy(ctx, k_flat, ggml_view_1d(ctx, v_cache, kv_total_dim, row_offset));

    const int64_t n_kv = static_cast<int64_t>(pos) + 1;
    ggml_tensor* q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor* k_view = ggml_view_3d(ctx, k_cache, kv_total_dim, 1, n_kv, k_cache->nb[1], k_cache->nb[1], 0);
    ggml_tensor* k_cast = (k_view->type == GGML_TYPE_F32 || k_view->type == GGML_TYPE_F16)
                              ? k_view
                              : ggml_cast(ctx, k_view, GGML_TYPE_F32);
    ggml_tensor* k_perm = ggml_permute(ctx, k_cast, 0, 2, 1, 3);
    ggml_tensor* kq     = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k_perm, q_perm), nullptr, kq_scale, 0.0f);

    ggml_tensor* v_view = ggml_view_3d(ctx, k_cache, kv_lora_rank, 1, n_kv, k_cache->nb[1], k_cache->nb[1], 0);
    ggml_tensor* v_cast = (v_view->type == GGML_TYPE_F32 || v_view->type == GGML_TYPE_F16)
                              ? v_view
                              : ggml_cast(ctx, v_view, GGML_TYPE_F32);
    ggml_tensor* v_t    = ggml_cont(ctx, ggml_permute(ctx, v_cast, 1, 2, 0, 3));
    ggml_tensor* a_lat  = ggml_mul_mat(ctx, v_t, kq);

    ggml_tensor* wv_b   = weights.get(prefix + "attn_v_b.weight");
    ggml_tensor* out    = ggml_mul_mat(ctx, wv_b, a_lat);
    out = ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3));

    ggml_tensor* w_gate = weights.try_get(prefix + "attn_qkv_gate.weight");
    if (!w_gate) w_gate = weights.try_get(prefix + "attn_gate.weight");
    if (w_gate != nullptr) {
        ggml_tensor* g = ggml_sigmoid(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_gate, cur), 1, n_head, 1));
        out = ggml_mul(ctx, out, g);
    }

    ggml_tensor* attn_out = ggml_mul_mat(ctx, weights.get(prefix + "attn_output.weight"),
                                         ggml_reshape_1d(ctx, out, v_head_dim * n_head));
    return AttentionResult{attn_out, k_write, v_write};
}

size_t detect_available_ram_bytes() noexcept {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") {
            return kb * 1024ULL;
        }
    }
    return 0;
}

size_t resolve_ram_budget_bytes_cfg(const PipelineConfig& config) noexcept {
    if (config.ram_budget_mb == 0) {
        return 0;
    }
    if (config.ram_budget_mb > 0) {
        return static_cast<size_t>(config.ram_budget_mb) * 1024ULL * 1024ULL;
    }
    // auto: up to 50% of available host RAM
    return detect_available_ram_bytes() / 2ULL;
}

int count_kv_attention_layers(const GgufIndex& idx) noexcept {
    int count = 0;
    for (const auto& l : idx.layers()) {
        if (!l.is_nextn && !l.is_recurrent) {
            ++count;
        }
    }
    return count > 0 ? count : idx.hparams().active_layer_count();
}

KvOffloadMode resolve_kv_offload_mode(const PipelineConfig& config,
                                      ggml_backend_t backend,
                                      const GgufIndex& idx,
                                      ggml_type resolved_kv_type,
                                      size_t ring_slot_bytes,
                                      size_t ram_budget_bytes) {
    if (config.kv_offload_nvme || config.kv_offload_mode == KvOffloadMode::Disk) {
        return KvOffloadMode::Disk;
    }
    if (config.kv_offload_mode == KvOffloadMode::Ram) {
        return KvOffloadMode::Ram;
    }
    switch (config.kv_offload) {
        case TierPolicy::Disk: return KvOffloadMode::Disk;
        case TierPolicy::Ram:  return KvOffloadMode::Ram;
        case TierPolicy::Vram: return KvOffloadMode::Vram;
        case TierPolicy::Auto: break;
    }
    // TierPolicy::Auto: VRAM if fits in vram_budget, else pinned RAM if fits in ram_budget, else Disk
    const size_t budget_bytes = config.vram_budget_mb * 1024ULL * 1024ULL;
    if (budget_bytes > 0) {
        const size_t kv_vram = KvCache::estimate_vram_bytes(
            backend, count_kv_attention_layers(idx), infer_kv_dim(idx),
            config.ctx_size, resolved_kv_type, KvOffloadMode::Vram);
        const size_t moe_vram = idx.max_moe_active_vram_bytes();
        const size_t min_other = 2 * ring_slot_bytes + moe_vram + idx.resident_vram_bytes();
        if (min_other + kv_vram > budget_bytes) {
            if (ram_budget_bytes == 0 || kv_vram <= ram_budget_bytes) {
                return KvOffloadMode::Ram;
            }
            return KvOffloadMode::Disk;
        }
    }
    return KvOffloadMode::Vram;
}

bool vulkan_device_has_int_dot(int gpu_device) noexcept {
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
    struct VkInstanceGuard {
        VkInstance inst = VK_NULL_HANDLE;
        ~VkInstanceGuard() {
            if (inst != VK_NULL_HANDLE) {
                vkDestroyInstance(inst, nullptr);
            }
        }
    } guard;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "onion-gguf";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    if (vkCreateInstance(&ci, nullptr, &guard.inst) != VK_SUCCESS) {
        return false;
    }

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(guard.inst, &dev_count, nullptr) != VK_SUCCESS ||
        gpu_device < 0 || static_cast<uint32_t>(gpu_device) >= dev_count) {
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    if (vkEnumeratePhysicalDevices(guard.inst, &dev_count, devs.data()) != VK_SUCCESS) {
        return false;
    }

    uint32_t ext_count = 0;
    if (vkEnumerateDeviceExtensionProperties(devs[static_cast<size_t>(gpu_device)], nullptr, &ext_count, nullptr) != VK_SUCCESS) {
        return false;
    }
    std::vector<VkExtensionProperties> exts(ext_count);
    if (vkEnumerateDeviceExtensionProperties(devs[static_cast<size_t>(gpu_device)], nullptr, &ext_count, exts.data()) != VK_SUCCESS) {
        return false;
    }
    bool has_ext = false;
    for (const auto& ext : exts) {
        if (std::strcmp(ext.extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
            has_ext = true;
            break;
        }
    }
    if (!has_ext) {
        return false;
    }

    VkPhysicalDeviceShaderIntegerDotProductProperties idp_props{};
    idp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &idp_props;
    vkGetPhysicalDeviceProperties2(devs[static_cast<size_t>(gpu_device)], &props2);
    return idp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
#else
    (void)gpu_device;
    return false;
#endif
}

}  // namespace

ggml_type DoubleBufferedPipeline::resolve_kv_type(const PipelineConfig& config,
                                                  ggml_backend_t backend,
                                                  const GgufIndex& idx,
                                                  size_t ring_slot_bytes) noexcept {
    if (config.kv_type != GGML_TYPE_COUNT) {
        return config.kv_type;
    }
    const int64_t kv_dim = infer_kv_dim(idx);
    const bool q8_aligned = (kv_dim % ggml_blck_size(GGML_TYPE_Q8_0)) == 0;

    if (backend && std::string_view(ggml_backend_name(backend)).starts_with("Vulkan")) {
        const bool has_int_dot = vulkan_device_has_int_dot(config.gpu_device);
        if (!has_int_dot) {
            const size_t budget_bytes = config.vram_budget_mb * 1024ULL * 1024ULL;
            if (budget_bytes == 0) {
                return GGML_TYPE_F16;
            }
            const size_t f16_kv = KvCache::estimate_vram_bytes(
                backend, count_kv_attention_layers(idx), kv_dim, config.ctx_size, GGML_TYPE_F16, KvOffloadMode::Vram);
            const size_t mandatory = idx.resident_vram_bytes() + 2 * ring_slot_bytes + idx.max_moe_active_vram_bytes();
            const size_t headroom = std::min<size_t>(256ULL * 1024ULL * 1024ULL, budget_bytes / 8);
            if (mandatory + f16_kv + headroom <= budget_bytes || !q8_aligned) {
                return GGML_TYPE_F16;
            }
            return GGML_TYPE_Q8_0;
        }
        return q8_aligned ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    }

    if (backend_is_cuda(backend) && q8_aligned) {
        return GGML_TYPE_Q8_0;
    }
    return GGML_TYPE_F16;
}

int DoubleBufferedPipeline::resolve_cpu_threads(int requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    // Auto-detect physical CPU cores from /proc/cpuinfo to avoid SMT/Hyper-Threading contention
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo) {
        std::set<std::pair<int, int>> phys_cores;
        int cur_phys = -1;
        int cur_core = -1;
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.rfind("physical id", 0) == 0) {
                if (const auto pos = line.find(':'); pos != std::string::npos) {
                    cur_phys = std::atoi(line.c_str() + pos + 1);
                }
            } else if (line.rfind("core id", 0) == 0) {
                if (const auto pos = line.find(':'); pos != std::string::npos) {
                    cur_core = std::atoi(line.c_str() + pos + 1);
                }
            } else if (line.empty()) {
                if (cur_phys >= 0 && cur_core >= 0) {
                    phys_cores.emplace(cur_phys, cur_core);
                }
                cur_phys = -1;
                cur_core = -1;
            }
        }
        if (cur_phys >= 0 && cur_core >= 0) {
            phys_cores.emplace(cur_phys, cur_core);
        }
        if (!phys_cores.empty()) {
            return static_cast<int>(phys_cores.size());
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::max<unsigned>(1u, hw / 2u));
}

ggml_backend_ptr DoubleBufferedPipeline::create_backend(const PipelineConfig& config) {
    const BackendPreference pref =
        config.use_gpu ? config.backend : BackendPreference::Cpu;

    switch (pref) {
        case BackendPreference::Cuda: {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
            if (ggml_backend_cuda_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_cuda_init(config.gpu_device));
                if (ptr) {
                    return ptr;
                }
            }
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend cuda requested, but failed to initialize CUDA device " +
                std::to_string(config.gpu_device));
#else
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend cuda requested, but built without ONION_GGUF_CUDA=ON");
#endif
        }
        case BackendPreference::Vulkan: {
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
            if (ggml_backend_vk_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_vk_init(static_cast<size_t>(config.gpu_device)));
                if (ptr) {
                    return ptr;
                }
            }
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend vulkan requested, but failed to initialize Vulkan device " +
                std::to_string(config.gpu_device));
#else
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend vulkan requested, but built without ONION_GGUF_VULKAN=ON");
#endif
        }
        case BackendPreference::Auto: {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
            if (ggml_backend_cuda_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_cuda_init(config.gpu_device));
                if (ptr) {
                    return ptr;
                }
            }
#endif
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
            if (ggml_backend_vk_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_vk_init(static_cast<size_t>(config.gpu_device)));
                if (ptr) {
                    return ptr;
                }
            }
#endif
            break;
        }
        case BackendPreference::Cpu:
            break;
    }

    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    if (!cpu) {
        throw std::runtime_error("DoubleBufferedPipeline: failed to initialize ggml CPU backend");
    }
    ggml_backend_cpu_set_n_threads(cpu.get(), resolve_cpu_threads(config.n_threads));
    return cpu;
}

std::string DoubleBufferedPipeline::backend_device_info() const {
    const std::string name = backend_name();
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
    if (is_cuda_) {
        char desc[256] = {};
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_cuda_get_device_description(gpu_device_, desc, sizeof(desc));
        ggml_backend_cuda_get_device_memory(gpu_device_, &free_bytes, &total_bytes);
        char buf[384];
        std::snprintf(buf, sizeof(buf), "%s — %s (%.0f / %.0f MiB VRAM free)",
                      name.c_str(), desc,
                      static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        return std::string(buf);
    }
#endif
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
    if (compute_backend_ && ggml_backend_is_vk(compute_backend_.get())) {
        char desc[256] = {};
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_vk_get_device_description(gpu_device_, desc, sizeof(desc));
        ggml_backend_vk_get_device_memory(gpu_device_, &free_bytes, &total_bytes);
        char buf[384];
        std::snprintf(buf, sizeof(buf), "%s — %s (%.0f / %.0f MiB VRAM free)",
                      name.c_str(), desc,
                      static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        return std::string(buf);
    }
#endif
    return name;
}

DoubleBufferedPipeline::DoubleBufferedPipeline(const PipelineConfig& config)
    : compute_backend_(create_backend(config))
    , is_cuda_(backend_is_cuda(compute_backend_.get()))
    , kv_type_auto_(config.kv_type == GGML_TYPE_COUNT)
    , gpu_device_(config.gpu_device)
    , n_threads_(resolve_cpu_threads(config.n_threads))
    , index_(GgufIndex::load(config.model_path,
                             std::max<size_t>(ggml_backend_get_alignment(compute_backend_.get()), kMinVramTensorAlignment)))
    , mmap_file_(config.use_mmap ? MappedFile::open_readonly(config.model_path) : MappedFile())
    , reader_(config.model_path, 64)
    , host_pool_(2, std::max<size_t>(index_.max_layer_io_bytes(), kDirectIoBlockSize), is_cuda_ && config.pinned_dma)
    , vram_ring_(compute_backend_.get(), 2, std::max<size_t>(index_.max_layer_vram_bytes(), 4096))
    , kv_cache_(compute_backend_.get(),
                count_kv_attention_layers(index_),
                infer_kv_dim(index_),
                config.ctx_size,
                resolve_kv_type(config, compute_backend_.get(), index_, vram_ring_.slot_bytes()),
                resolve_kv_offload_mode(
                    config, compute_backend_.get(), index_,
                    resolve_kv_type(config, compute_backend_.get(), index_, vram_ring_.slot_bytes()),
                    vram_ring_.slot_bytes(), resolve_ram_budget_bytes_cfg(config)),
                config.kv_offload_dir,
                config.pinned_dma)
    , recurrent_state_(compute_backend_.get(), index_)
    , moe_host_buf_(index_.max_moe_active_io_bytes() > 0
                        ? AlignedHostBuffer(index_.max_moe_active_io_bytes(), is_cuda_ && config.pinned_dma)
                        : AlignedHostBuffer())
    , ple_host_buf_(index_.hparams().has_ple() && index_.find_auxiliary_tensor("per_layer_token_embd.weight") != nullptr
                        ? AlignedHostBuffer(static_cast<size_t>(index_.hparams().ple_n_heads()) * 2ULL * kDirectIoBlockSize, false)
                        : AlignedHostBuffer())
    , moe_vram_buf_(compute_backend_.get(),
                    index_.max_moe_active_vram_bytes() > 0 ? 1 : 0,
                    index_.max_moe_active_vram_bytes())
    , graph_allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(compute_backend_.get()))) {
    if (!graph_allocr_) {
        throw std::runtime_error("DoubleBufferedPipeline: ggml_gallocr_new failed");
    }

    flash_attn_active_ =
        config.flash_attn && probe_flash_attn_support(compute_backend_.get(), index_, kv_cache_.kv_type());

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(compute_backend_.get()), kMinVramTensorAlignment);
    size_t embd_vram_bytes = 0;
    size_t output_vram_bytes = 0;
    for (const auto& t : index_.resident_tensors()) {
        const size_t sz = padded_tensor_vram_bytes(t.type, t.ne[0], t.raw_size, align);
        if (t.name == "token_embd.weight") {
            embd_vram_bytes += sz;
        } else if (t.name == "output.weight") {
            output_vram_bytes += sz;
        }
    }

    kv_layer_map_.assign(index_.layers().size(), -1);
    {
        int kv_idx = 0;
        for (size_t l = 0; l < index_.layers().size(); ++l) {
            if (!index_.layers()[l].is_nextn && !index_.layers()[l].is_recurrent) {
                kv_layer_map_[l] = kv_idx++;
            }
        }
    }

    const size_t budget_bytes = config.vram_budget_mb * 1024ULL * 1024ULL;
    size_t gpu_resident_bytes = index_.resident_vram_bytes();
    const size_t non_resident_base =
        2 * vram_ring_.slot_bytes() +
        kv_cache_.vram_bytes() +
        recurrent_state_.vram_bytes() +
        (moe_vram_buf_.num_slots() > 0 ? moe_vram_buf_.slot_bytes() : 0);

    size_t base_vram = gpu_resident_bytes + non_resident_base;
    if (budget_bytes > 0 && base_vram > budget_bytes && embd_vram_bytes > 0) {
        embed_on_cpu_ = true;
        gpu_resident_bytes = (gpu_resident_bytes >= embd_vram_bytes)
                                 ? (gpu_resident_bytes - embd_vram_bytes)
                                 : 0;
        base_vram = gpu_resident_bytes + non_resident_base;
    }
    if (budget_bytes > 0 && base_vram > budget_bytes && output_vram_bytes > 0) {
        output_on_cpu_ = true;
        gpu_resident_bytes = (gpu_resident_bytes >= output_vram_bytes)
                                 ? (gpu_resident_bytes - output_vram_bytes)
                                 : 0;
        base_vram = gpu_resident_bytes + non_resident_base;
    }

    if (budget_bytes > 0 && base_vram > budget_bytes) {
        throw std::runtime_error("DoubleBufferedPipeline: required base VRAM (" +
                                 std::to_string(base_vram / (1024 * 1024)) +
                                 " MiB) exceeds --vram-budget (" +
                                 std::to_string(config.vram_budget_mb) + " MiB)");
    }

    if ((embed_on_cpu_ || output_on_cpu_) && !ggml_backend_is_cpu(compute_backend_.get())) {
        cpu_fallback_backend_.reset(ggml_backend_cpu_init());
        if (!cpu_fallback_backend_) {
            throw std::runtime_error("DoubleBufferedPipeline: failed to initialize CPU fallback backend");
        }
        ggml_backend_cpu_set_n_threads(cpu_fallback_backend_.get(), n_threads_);
        cpu_graph_allocr_.reset(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_fallback_backend_.get())));
        if (!cpu_graph_allocr_) {
            throw std::runtime_error("DoubleBufferedPipeline: failed to create CPU fallback gallocr");
        }
    }

    if (ggml_backend_is_cpu(compute_backend_.get()) || cpu_fallback_backend_ != nullptr) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads_);
        tpp.poll = 100;
        cpu_threadpool_.reset(ggml_threadpool_new(&tpp));
        if (cpu_threadpool_) {
            if (ggml_backend_is_cpu(compute_backend_.get())) {
                ggml_backend_cpu_set_threadpool(compute_backend_.get(), cpu_threadpool_.get());
            }
            if (cpu_fallback_backend_ != nullptr) {
                ggml_backend_cpu_set_threadpool(cpu_fallback_backend_.get(), cpu_threadpool_.get());
            }
        }
    }

    resolved_ram_budget_bytes_ = resolve_ram_budget_bytes_cfg(config);

    // Reserve ~64 MiB for MoE compute scratch (or ~256 MiB for dense)
    const size_t max_headroom = (index_.hparams().n_experts > 0) ? (64ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);
    const size_t scratch_headroom = std::min<size_t>(max_headroom, budget_bytes / 8);
    const size_t leftover_vram = (budget_bytes > base_vram + scratch_headroom)
                                     ? (budget_bytes - base_vram - scratch_headroom)
                                     : 0;

    // Non-expert layer 3-tier placement policy (--weights-tier: VRAM -> Pinned RAM -> io_uring Disk)
    const size_t weights_pin_budget =
        (config.weights_tier == TierPolicy::Disk || config.weights_tier == TierPolicy::Ram)
            ? 0
            : leftover_vram;
    const size_t ram_after_kv =
        (resolved_ram_budget_bytes_ > kv_cache_.ram_bytes())
            ? (resolved_ram_budget_bytes_ - kv_cache_.ram_bytes())
            : 0;
    const size_t weights_ram_budget =
        (config.weights_tier == TierPolicy::Disk || config.weights_tier == TierPolicy::Vram)
            ? 0
            : ram_after_kv;
    vram_cache_ = VramLayerCache(compute_backend_.get(), index_, reader_,
                                 weights_pin_budget, weights_ram_budget, is_cuda_ && config.pinned_dma,
                                 mmap_file_.data());

    // 3-tier MoE expert preloading (--experts-preload + --experts-preload-cap)
    const size_t vram_after_weights =
        (leftover_vram > vram_cache_.vram_bytes()) ? (leftover_vram - vram_cache_.vram_bytes()) : 0;
    const size_t ram_after_weights =
        (ram_after_kv > vram_cache_.ram_bytes()) ? (ram_after_kv - vram_cache_.ram_bytes()) : 0;

    size_t exp_vram_budget = 0;
    size_t exp_ram_budget = 0;
    switch (config.experts_preload) {
        case ExpertPreloadPolicy::Auto:
            exp_vram_budget = vram_after_weights;
            exp_ram_budget = ram_after_weights;
            break;
        case ExpertPreloadPolicy::Vram:
            exp_vram_budget = vram_after_weights;
            exp_ram_budget = 0;
            break;
        case ExpertPreloadPolicy::Ram:
            exp_vram_budget = 0;
            exp_ram_budget = ram_after_weights;
            break;
        case ExpertPreloadPolicy::Disk:
        case ExpertPreloadPolicy::None:
            exp_vram_budget = 0;
            exp_ram_budget = 0;
            break;
    }

    const size_t exp_cap_bytes = config.experts_preload_cap_mb * 1024ULL * 1024ULL;
    base_vram_bytes_      = base_vram;
    expert_vram_budget_   = exp_vram_budget;
    expert_ram_budget_    = exp_ram_budget;
    expert_cap_bytes_     = exp_cap_bytes;
    allow_pinned_dma_         = config.pinned_dma;
    hybrid_prefill_threshold_ = config.hybrid_prefill_threshold;
    prefill_batch_size_       = std::max<size_t>(1, config.prefill_batch_size);
    eval_batch_size_          = std::max<size_t>(prefill_batch_size_, config.eval_batch_size);
    kv_checkpoints_           = config.kv_checkpoints;
    verbose_                  = config.verbose;
    expert_map_save_path_     = config.expert_map_save_path;
    dynamic_expert_cache_     = config.dynamic_expert_cache;

    // Initialize lock-free atomic router frequency matrix [layer][expert]
    expert_freq_.resize(index_.layers().size());
    for (size_t l = 0; l < index_.layers().size(); ++l) {
        if (index_.layers()[l].moe.is_moe && index_.layers()[l].moe.n_experts > 0) {
            const size_t n_exp = static_cast<size_t>(index_.layers()[l].moe.n_experts);
            expert_freq_[l].counts = std::make_unique<std::atomic<uint64_t>[]>(n_exp);
            expert_freq_[l].size = n_exp;
            for (size_t e = 0; e < n_exp; ++e) {
                expert_freq_[l].counts[e].store(0ULL, std::memory_order_relaxed);
            }
        }
    }

    std::vector<std::pair<int, int>> initial_priority;
    if (!config.expert_map_load_path.empty()) {
        initial_priority = ExpertTierCache::load_frequency_map(config.expert_map_load_path, calibrated_tokens_);
        expert_map_loaded_ = !initial_priority.empty();
    }

    expert_cache_ = ExpertTierCache(compute_backend_.get(),
                                    index_,
                                    reader_,
                                    exp_vram_budget,
                                    exp_ram_budget,
                                    exp_cap_bytes,
                                    is_cuda_ && config.pinned_dma,
                                    initial_priority,
                                    mmap_file_.data());

    expert_total_count_ = expert_cache_.total_expert_count();
    expert_vram_count_  = expert_cache_.vram_expert_count();
    expert_ram_count_   = expert_cache_.ram_expert_count();
    expert_vram_bytes_  = expert_cache_.vram_bytes();
    expert_ram_bytes_   = expert_cache_.ram_bytes();
    expert_ram_pinned_  = expert_cache_.ram_pinned();

    if (!cpu_fallback_backend_ &&
        hybrid_prefill_threshold_ > 0 &&
        expert_ram_count_ > 0 &&
        !ggml_backend_is_cpu(compute_backend_.get())) {
        cpu_fallback_backend_.reset(ggml_backend_cpu_init());
        if (cpu_fallback_backend_) {
            ggml_backend_cpu_set_n_threads(cpu_fallback_backend_.get(), n_threads_);
            cpu_graph_allocr_.reset(
                ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_fallback_backend_.get())));
            if (!cpu_graph_allocr_) {
                cpu_fallback_backend_.reset();
            }
        }
    }

    total_vram_bytes_ = base_vram + vram_cache_.vram_bytes() + expert_cache_.vram_bytes();

    load_resident_tensors();
    build_static_decode_graph();

    if (mmap_file_.valid() && (expert_cache_.ram_mapped() || vram_cache_.ram_layer_count() > 0)) {
        warmup_thread_ = std::jthread([this](std::stop_token st) {
            mmap_warmup_loop(st);
        });
    }

    io_thread_ = std::jthread([this](std::stop_token st) {
        io_worker_loop(st);
    });
}

DoubleBufferedPipeline::~DoubleBufferedPipeline() {
    if (warmup_thread_.joinable()) {
        warmup_thread_.request_stop();
        warmup_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(io_mtx_);
        io_stop_ = true;
    }
    io_cv_.notify_all();
    host_pool_.shutdown();
    if (io_thread_.joinable()) {
        io_thread_.request_stop();
        io_thread_.join();
    }
    if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_.get());
    }
}

void DoubleBufferedPipeline::mmap_warmup_loop(std::stop_token stoken) {
    if (!mmap_file_.valid() || mmap_file_.size() == 0) {
        return;
    }
    // Prefetch mmap() pages asynchronously via parallel IORING_OP_MADVISE batches (8 x 16 MiB)
    // so host_experts / ram_layers warm up from HDD/SSD without synchronous 4 KB page faults.
    IoUringMadviseQueue madv_queue(16);
    constexpr size_t kChunkBytes = 16ULL * 1024ULL * 1024ULL;
    constexpr size_t kBatchCount = 8;
    const size_t total = mmap_file_.size();
    uint8_t* base = const_cast<uint8_t*>(mmap_file_.data());
    std::vector<MadviseRegion> batch;
    batch.reserve(kBatchCount);

    for (size_t off = 0; off < total && !stoken.stop_requested(); ) {
        batch.clear();
        for (size_t b = 0; b < kBatchCount && off < total && !stoken.stop_requested(); ++b) {
            const size_t len = std::min(kChunkBytes, total - off);
            batch.push_back(MadviseRegion{base + off, len});
            off += len;
        }
        if (!batch.empty()) {
            madv_queue.advise_willneed_batch(batch);
        }
        if (!stoken.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}

void DoubleBufferedPipeline::load_resident_tensors() {
    const auto& residents = index_.resident_tensors();
    if (residents.empty()) {
        return;
    }

    bool has_explicit_output_weight = false;
    for (const auto& t : residents) {
        if (t.name == "output.weight") {
            has_explicit_output_weight = true;
            break;
        }
    }
    const bool logits_on_cpu = output_on_cpu_ || (embed_on_cpu_ && !has_explicit_output_weight);

    std::vector<const TensorLocation*> gpu_list;
    std::vector<const TensorLocation*> cpu_list;
    gpu_list.reserve(residents.size());
    for (const auto& t : residents) {
        const bool is_embd = (t.name == "token_embd.weight");
        const bool is_out  = (t.name == "output.weight");
        const bool is_out_norm = (t.name == "output_norm.weight") ||
                                 (t.name == "output_hc_norm.weight") ||
                                 (t.name == "output_hc_down.weight") ||
                                 (t.name == "output_hc_up.weight");
        if ((is_embd && embed_on_cpu_) || (is_out && output_on_cpu_)) {
            cpu_list.push_back(&t);
        } else if (is_out_norm && logits_on_cpu) {
            cpu_list.push_back(&t);
        } else {
            gpu_list.push_back(&t);
        }
    }

    // Always read VRAM-resident tensors via io_uring O_DIRECT + pinned staging so initial VRAM
    // uploads do not pollute the OS page cache.
    size_t max_io = kDirectIoBlockSize;
    for (const auto& t : residents) {
        max_io = std::max(max_io, t.aligned_size);
    }
    AlignedHostBuffer staging(max_io, is_cuda_ && allow_pinned_dma_);

    auto load_group = [&](ggml_backend_t target_backend,
                          const std::vector<const TensorLocation*>& group,
                          ggml_backend_buffer_ptr& out_buf,
                          ggml_context_ptr& out_ctx,
                          std::unordered_map<std::string, ggml_tensor*>& out_map) {
        if (group.empty()) {
            return;
        }
        const size_t align = std::max<size_t>(ggml_backend_get_alignment(target_backend), kMinVramTensorAlignment);
        size_t total_bytes = 0;
        for (const TensorLocation* t : group) {
            total_bytes += padded_tensor_vram_bytes(t->type, t->ne[0], t->raw_size, align);
        }
        total_bytes = align_up_size(std::max<size_t>(total_bytes, 4096), align);
        out_buf.reset(ggml_backend_alloc_buffer(target_backend, total_bytes));
        if (!out_buf) {
            throw std::runtime_error("DoubleBufferedPipeline: failed to allocate resident buffer");
        }

        ggml_init_params params{
            /*.mem_size   =*/ ggml_tensor_overhead() * (group.size() + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        out_ctx.reset(ggml_init(params));
        if (!out_ctx) {
            throw std::runtime_error("DoubleBufferedPipeline: ggml_init failed for resident tensors");
        }

        uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(out_buf.get()));
        size_t cursor = 0;

        for (const TensorLocation* tloc : group) {
            ggml_tensor* tensor = ggml_new_tensor(out_ctx.get(), tloc->type, tloc->n_dims, tloc->ne.data());
            if (!tensor) {
                throw std::runtime_error("DoubleBufferedPipeline: ggml_new_tensor failed for " + tloc->name);
            }
            ggml_set_name(tensor, tloc->name.c_str());

            const size_t alloc_sz = ggml_backend_buffer_get_alloc_size(out_buf.get(), tensor);
            if (cursor + alloc_sz > total_bytes) {
                throw std::runtime_error("DoubleBufferedPipeline: resident buffer overflow");
            }
            tensor->buffer = out_buf.get();
            tensor->data   = base_ptr + cursor;
            if (ggml_backend_buffer_init_tensor(out_buf.get(), tensor) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("DoubleBufferedPipeline: init_tensor failed for " + tloc->name);
            }

            const ReadRequest req{tloc->aligned_offset, staging.data(), tloc->aligned_size};
            reader_.read_batch(std::span<const ReadRequest>(&req, 1));
            ggml_backend_tensor_set(tensor, staging.data() + tloc->head_pad, 0, tloc->raw_size);

            out_map.emplace(tloc->name, tensor);
            cursor = align_up_size(cursor + alloc_sz, align);
        }
    };

    load_group(compute_backend_.get(), gpu_list, resident_buf_, resident_meta_ctx_, resident_tensors_);
    ggml_backend_t cpu_be = cpu_fallback_backend_ ? cpu_fallback_backend_.get() : compute_backend_.get();
    load_group(cpu_be, cpu_list, cpu_resident_buf_, cpu_resident_meta_ctx_, cpu_resident_tensors_);
}

void DoubleBufferedPipeline::enqueue_prefetch(int layer_idx, size_t host_slot) {
    {
        std::lock_guard<std::mutex> lock(io_mtx_);
        io_queue_.push(IoTask{layer_idx, host_slot});
    }
    io_cv_.notify_one();
}

void DoubleBufferedPipeline::io_worker_loop(std::stop_token stoken) {
    while (!stoken.stop_requested()) {
        IoTask task{};
        {
            std::unique_lock<std::mutex> lock(io_mtx_);
            io_cv_.wait(lock, [&] {
                return io_stop_ || stoken.stop_requested() || !io_queue_.empty();
            });
            if (io_stop_ || stoken.stop_requested()) {
                return;
            }
            task = io_queue_.front();
            io_queue_.pop();
        }

        try {
            if (!host_pool_.acquire_for_read(task.host_slot)) {
                return;
            }
            const LayerPlan& plan = index_.layers().at(static_cast<size_t>(task.layer_idx));
            uint8_t* dst_base = host_pool_.slot_data(task.host_slot);

            std::vector<ReadRequest> reqs;
            reqs.reserve(plan.tensors.size());
            std::vector<size_t> offsets;
            offsets.reserve(plan.tensors.size());

            size_t cursor = 0;
            for (const auto& tloc : plan.tensors) {
                reqs.push_back(ReadRequest{
                    tloc.aligned_offset,
                    dst_base + cursor,
                    tloc.aligned_size,
                });
                offsets.push_back(cursor);
                cursor += tloc.aligned_size;
            }

            const auto t0 = Clock::now();
            reader_.read_batch(reqs);
            const auto t1 = Clock::now();

            PinnedHostPool::SlotMetadata meta;
            meta.layer_idx           = task.layer_idx;
            meta.tensor_host_offsets = std::move(offsets);
            meta.nvme_read_ms        = elapsed_ms(t0, t1);
            meta.bytes_read          = cursor;

            host_pool_.mark_ready_for_dma(task.host_slot, std::move(meta));
        } catch (...) {
            std::lock_guard<std::mutex> lock(io_mtx_);
            io_error_ = std::current_exception();
            host_pool_.shutdown();
            return;
        }
    }
}

void DoubleBufferedPipeline::embed_token(int32_t token_id, std::vector<float>& out_hidden) {
    const auto& map = embed_on_cpu_ ? cpu_resident_tensors_ : resident_tensors_;
    ggml_backend_t be = (embed_on_cpu_ && cpu_fallback_backend_) ? cpu_fallback_backend_.get() : compute_backend_.get();
    ggml_gallocr_t allocr = (embed_on_cpu_ && cpu_graph_allocr_) ? cpu_graph_allocr_.get() : graph_allocr_.get();

    ggml_tensor* embd = find_resident(map, "token_embd.weight");
    const size_t n_embd = static_cast<size_t>(index_.hparams().n_embd);
    out_hidden.resize(n_embd);

    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("embed_token: ggml_init failed");
    }

    ggml_tensor* idx = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    ggml_set_name(idx, "token_idx");
    ggml_set_input(idx);

    ggml_tensor* row = ggml_get_rows(ctx.get(), embd, idx);
    ggml_set_output(row);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, row);

    if (!ggml_gallocr_reserve(allocr, gf) ||
        !ggml_gallocr_alloc_graph(allocr, gf)) {
        throw std::runtime_error("embed_token: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(idx, &token_id, 0, sizeof(token_id));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("embed_token: ggml_backend_graph_compute failed");
    }
    ggml_backend_tensor_get(row, out_hidden.data(), 0, n_embd * sizeof(float));

    const float embd_scale = index_.hparams().embedding_scale;
    if (embd_scale != 1.0f) {
        for (float& v : out_hidden) {
            v *= embd_scale;
        }
    }

    if (index_.hparams().is_qwen4exp()) {
        const size_t hc_count = static_cast<size_t>(std::max(1, index_.hparams().hc_count));
        if (hc_count > 1) {
            out_hidden.resize(n_embd * hc_count);
            for (size_t c = 1; c < hc_count; ++c) {
                std::memcpy(out_hidden.data() + c * n_embd, out_hidden.data(), n_embd * sizeof(float));
            }
        }
    }
}

void DoubleBufferedPipeline::execute_dense_layer(int layer_idx,
                                                 int32_t pos,
                                                 size_t vram_slot,
                                                 bool pinned,
                                                 std::vector<float>& hidden) {
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const LayerTensorView weights{vram_cache_, vram_ring_, layer_idx, vram_slot, pinned};
    ggml_tensor* attn_norm = weights.get(prefix + "attn_norm.weight");
    ggml_tensor* ffn_norm  = weights.get(prefix + "ffn_norm.weight");
    ggml_tensor* w_gate    = weights.get(prefix + "ffn_gate.weight");
    ggml_tensor* w_up      = weights.get(prefix + "ffn_up.weight");
    ggml_tensor* w_down    = weights.get(prefix + "ffn_down.weight");

    const int64_t n_embd   = index_.hparams().n_embd;
    const float eps        = index_.hparams().rms_norm_eps;
    const float res_scale  = index_.hparams().residual_scale;
    const LayerPlan& plan  = index_.layers().at(static_cast<size_t>(layer_idx));
    const bool use_mamba2  = plan.is_recurrent && index_.hparams().is_mamba2_hybrid();
    const bool use_kda     = plan.is_recurrent && index_.hparams().is_bailingmoe3();
    const bool use_mla     = plan.is_mla;

    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));
    if (!use_mamba2 && !use_kda) {
        kv_cache_.prepare_layer_kv(kv_layer, pos);
    }

    const size_t ctx_size = ggml_tensor_overhead() * 192 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("execute_dense_layer: ggml_init failed");
    }

    ggml_tensor* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
    ggml_set_name(x, "hidden_in");
    ggml_set_input(x);

    ggml_tensor* pos_t = nullptr;
    ggml_tensor* ids_t = nullptr;
    if (use_mamba2) {
        ids_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        ggml_set_input(ids_t);
    } else if (!use_kda) {
        pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
        ggml_set_name(pos_t, "pos");
        ggml_set_input(pos_t);
    }

    ggml_tensor* cur = ggml_rms_norm(ctx.get(), x, eps);
    cur = ggml_mul(ctx.get(), cur, attn_norm);

    ggml_tensor* sub_out = nullptr;
    std::vector<ggml_tensor*> state_writes;
    if (use_mamba2) {
        const Mamba2Result m2 = build_mamba2_ssm(
            ctx.get(), index_.hparams(), weights, prefix, cur,
            recurrent_state_.conv_state(layer_idx), recurrent_state_.ssm_state(layer_idx), ids_t);
        sub_out = m2.ssm_out;
        state_writes = {m2.conv_write, m2.ssm_write};
    } else if (use_kda) {
        const KdaResult kda = build_bailingmoe3_kda(
            ctx.get(), index_.hparams(), weights, prefix, cur,
            recurrent_state_.conv_state(layer_idx), recurrent_state_.ssm_state(layer_idx));
        sub_out = kda.attn_out;
        state_writes = {kda.conv_write_q, kda.conv_write_k, kda.conv_write_v, kda.ssm_write};
    } else if (use_mla) {
        const AttentionResult attn = build_bailingmoe3_mla(
            ctx.get(), index_.hparams(), weights, prefix, cur, pos_t, pos,
            kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer));
        sub_out = attn.attn_out;
        state_writes = {attn.k_write, attn.v_write};
    } else {
        const AttentionResult attn = build_gqa_attention(
            ctx.get(), compute_backend_.get(), index_.hparams(), weights, prefix, cur, pos_t, pos,
            kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_, flash_attn_active_, plan.is_swa);
        sub_out = attn.attn_out;
        state_writes = {attn.k_write, attn.v_write};
    }
    if (res_scale != 1.0f) {
        sub_out = ggml_scale(ctx.get(), sub_out, res_scale);
    }
    ggml_tensor* h = ggml_add(ctx.get(), x, sub_out);

    ggml_tensor* ffn_in = ggml_rms_norm(ctx.get(), h, eps);
    ffn_in = ggml_mul(ctx.get(), ffn_in, ffn_norm);

    ggml_tensor* gate = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, ffn_in));
    ggml_tensor* up   = ggml_mul_mat(ctx.get(), w_up, ffn_in);
    ggml_tensor* ffn  = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), gate, up));
    if (res_scale != 1.0f) {
        ffn = ggml_scale(ctx.get(), ffn, res_scale);
    }

    ggml_tensor* out = ggml_add(ctx.get(), h, ffn);
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    for (ggml_tensor* sw : state_writes) {
        if (sw != nullptr) ggml_build_forward_expand(gf, sw);
    }
    ggml_build_forward_expand(gf, out);

    if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
        !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
        throw std::runtime_error("execute_dense_layer: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(x, hidden.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
    if (use_mamba2) {
        const int32_t seq_id = 0;
        ggml_backend_tensor_set(ids_t, &seq_id, 0, sizeof(seq_id));
    } else if (pos_t != nullptr && pos_t->buffer != nullptr) {
        ggml_backend_tensor_set(pos_t, &pos, 0, sizeof(pos));
    }
    if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("execute_dense_layer: ggml_backend_graph_compute failed");
    }
    ggml_backend_tensor_get(out, hidden.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
    if (!use_mamba2 && !use_kda) {
        kv_cache_.commit_layer_kv(kv_layer, pos);
    }
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }
}

void DoubleBufferedPipeline::execute_moe_layer(int layer_idx,
                                               int32_t pos,
                                               size_t vram_slot,
                                               bool pinned,
                                               std::vector<float>& hidden,
                                               TelemetryReport& telemetry) {
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const LayerPlan& plan = index_.layers().at(static_cast<size_t>(layer_idx));
    const LayerTensorView weights{vram_cache_, vram_ring_, layer_idx, vram_slot, pinned};
    ggml_tensor* attn_norm = weights.get(prefix + "attn_norm.weight");
    ggml_tensor* ffn_norm  = weights.try_get(prefix + "ffn_norm.weight");
    if (!ffn_norm) {
        ffn_norm = weights.get(prefix + "post_attention_norm.weight");
    }
    ggml_tensor* router_w    = find_resident(resident_tensors_, prefix + "ffn_gate_inp.weight");
    ggml_tensor* router_b    = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp.bias");
    ggml_tensor* exp_probs_b = find_resident_or_null(resident_tensors_, prefix + "exp_probs_b.bias");

    const int64_t n_embd   = index_.hparams().n_embd;
    const float eps        = index_.hparams().rms_norm_eps;
    const float res_scale  = index_.hparams().residual_scale;
    const bool use_mamba2  = plan.is_recurrent && index_.hparams().is_mamba2_hybrid();
    const bool use_kda     = plan.is_recurrent && index_.hparams().is_bailingmoe3();
    const bool use_mla     = plan.is_mla;

    std::vector<float> h_buf(static_cast<size_t>(n_embd));
    std::vector<float> ffn_in_buf(static_cast<size_t>(n_embd));

    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));
    if (!use_mamba2 && !use_kda) {
        kv_cache_.prepare_layer_kv(kv_layer, pos);
    }

    const bool fuse_router_in_attn = ggml_backend_is_cpu(compute_backend_.get()) && router_w != nullptr;
    std::vector<float> router_scores_buf;

    // Step 1: Attention / Mamba-2 SSM / KDA / MLA sub-block + FFN norm (+ optional fused router)
    const auto gpu_attn_t0 = Clock::now();
    {
        const size_t ctx_size = ggml_tensor_overhead() * 192 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_moe_layer(attn): ggml_init failed");
        }

        ggml_tensor* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_set_input(x);

        ggml_tensor* pos_t = nullptr;
        ggml_tensor* ids_t = nullptr;
        if (use_mamba2) {
            ids_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            ggml_set_input(ids_t);
        } else if (!use_kda) {
            pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            ggml_set_input(pos_t);
        }

        ggml_tensor* cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, eps), attn_norm);
        ggml_tensor* sub_out = nullptr;
        std::vector<ggml_tensor*> state_writes;
        if (use_mamba2) {
            const Mamba2Result m2 = build_mamba2_ssm(
                ctx.get(), index_.hparams(), weights, prefix, cur,
                recurrent_state_.conv_state(layer_idx), recurrent_state_.ssm_state(layer_idx), ids_t);
            sub_out = m2.ssm_out;
            state_writes = {m2.conv_write, m2.ssm_write};
        } else if (use_kda) {
            const KdaResult kda = build_bailingmoe3_kda(
                ctx.get(), index_.hparams(), weights, prefix, cur,
                recurrent_state_.conv_state(layer_idx), recurrent_state_.ssm_state(layer_idx));
            sub_out = kda.attn_out;
            state_writes = {kda.conv_write_q, kda.conv_write_k, kda.conv_write_v, kda.ssm_write};
        } else if (use_mla) {
            const AttentionResult attn = build_bailingmoe3_mla(
                ctx.get(), index_.hparams(), weights, prefix, cur, pos_t, pos,
                kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer));
            sub_out = attn.attn_out;
            state_writes = {attn.k_write, attn.v_write};
        } else {
            const AttentionResult attn = build_gqa_attention(
                ctx.get(), compute_backend_.get(), index_.hparams(), weights, prefix, cur, pos_t, pos,
                kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_, flash_attn_active_, plan.is_swa);
            sub_out = attn.attn_out;
            state_writes = {attn.k_write, attn.v_write};
        }
        if (res_scale != 1.0f) {
            sub_out = ggml_scale(ctx.get(), sub_out, res_scale);
        }
        ggml_tensor* h        = ggml_add(ctx.get(), x, sub_out);
        ggml_tensor* ffn_in   = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), h, eps), ffn_norm);
        ggml_tensor* router_logits = nullptr;
        if (fuse_router_in_attn) {
            router_logits = ggml_mul_mat(ctx.get(), router_w, ffn_in);
            if (router_b != nullptr) {
                router_logits = ggml_add(ctx.get(), router_logits, router_b);
            }
            ggml_set_output(router_logits);
        }
        ggml_set_output(h);
        ggml_set_output(ffn_in);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        for (ggml_tensor* sw : state_writes) {
            if (sw != nullptr) ggml_build_forward_expand(gf, sw);
        }
        ggml_build_forward_expand(gf, h);
        ggml_build_forward_expand(gf, ffn_in);
        if (router_logits != nullptr) {
            ggml_build_forward_expand(gf, router_logits);
        }

        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_moe_layer(attn): ggml_gallocr_alloc_graph failed");
        }
        ggml_backend_tensor_set(x, hidden.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        if (use_mamba2) {
            const int32_t seq_id = 0;
            ggml_backend_tensor_set(ids_t, &seq_id, 0, sizeof(seq_id));
        } else if (pos_t != nullptr && pos_t->buffer != nullptr) {
            ggml_backend_tensor_set(pos_t, &pos, 0, sizeof(pos));
        }
        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_moe_layer(attn): ggml_backend_graph_compute failed");
        }
        ggml_backend_tensor_get(h, h_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        ggml_backend_tensor_get(ffn_in, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        if (router_logits != nullptr) {
            router_scores_buf.resize(static_cast<size_t>(router_w->ne[1]));
            ggml_backend_tensor_get(router_logits, router_scores_buf.data(), 0,
                                    router_scores_buf.size() * sizeof(float));
        }
    }
    if (!use_mamba2 && !use_kda) {
        kv_cache_.commit_layer_kv(kv_layer, pos);
    }

    // Step 2: Evaluate resident router before issuing any disk read
    const bool use_sigmoid_router = index_.hparams().is_bailingmoe();
    ExpertSelection sel;
    if (fuse_router_in_attn && !router_scores_buf.empty()) {
        const int top_k = plan.moe.n_experts_used;
        const size_t n_exps = router_scores_buf.size();
        std::vector<float> select_scores(n_exps);
        if (use_sigmoid_router) {
            for (size_t i = 0; i < n_exps; ++i) {
                router_scores_buf[i] = 1.0f / (1.0f + std::exp(-router_scores_buf[i]));
            }
            select_scores = router_scores_buf;
            if (exp_probs_b != nullptr && exp_probs_b->ne[0] == static_cast<int64_t>(n_exps)) {
                std::vector<float> bias_vals(n_exps, 0.0f);
                ggml_backend_tensor_get(exp_probs_b, bias_vals.data(), 0, n_exps * sizeof(float));
                for (size_t i = 0; i < n_exps; ++i) select_scores[i] += bias_vals[i];
            }
        } else {
            const float max_l = *std::max_element(router_scores_buf.begin(), router_scores_buf.end());
            float sum_e = 0.0f;
            for (float& s : router_scores_buf) { s = std::exp(s - max_l); sum_e += s; }
            const float inv_s = sum_e > 0.0f ? (1.0f / sum_e) : (1.0f / static_cast<float>(n_exps));
            for (float& s : router_scores_buf) s *= inv_s;
            select_scores = router_scores_buf;
        }
        std::vector<int> idx(n_exps);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b) { return select_scores[static_cast<size_t>(a)] > select_scores[static_cast<size_t>(b)]; });
        sel.expert_ids.reserve(static_cast<size_t>(top_k));
        sel.weights.reserve(static_cast<size_t>(top_k));
        float top_sum = 0.0f;
        for (int i = 0; i < top_k; ++i) {
            const int eid = idx[static_cast<size_t>(i)];
            const float w = router_scores_buf[static_cast<size_t>(eid)];
            sel.expert_ids.push_back(eid);
            sel.weights.push_back(w);
            top_sum += w;
        }
        if (top_sum > 0.0f) {
            for (float& w : sel.weights) w /= top_sum;
        }
    } else {
        sel = evaluate_moe_router(
            compute_backend_.get(), graph_allocr_.get(), router_w, ffn_in_buf,
            plan.moe.n_experts_used, router_b, use_sigmoid_router, exp_probs_b);
    }
    if (index_.hparams().expert_weights_scale != 1.0f) {
        for (float& w : sel.weights) {
            w *= index_.hparams().expert_weights_scale;
        }
    }
    const auto gpu_attn_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_attn_t0, gpu_attn_t1);

    // Step 3: Resolve each active top-k expert via 3-tier hierarchy (VRAM -> Pinned RAM -> Disk io_uring)
    LayerPlan dma_plan;
    dma_plan.layer_idx = layer_idx;
    std::vector<ReadvRequest> readv_reqs;
    std::vector<const void*> dma_src_ptrs;
    std::vector<const ExpertTierCache::VramExpert*> vram_hits(sel.expert_ids.size(), nullptr);
    std::vector<const ExpertTierCache::RamExpert*>  ram_hits(sel.expert_ids.size(), nullptr);
    const bool cpu_backend = ggml_backend_is_cpu(compute_backend_.get());
    const bool hybrid_cpu_ram_n1 = !cpu_backend && is_cuda_ && cpu_fallback_backend_ != nullptr &&
                                   mmap_file_.valid() && plan.moe.gate_exps.n_dims == 3 &&
                                   plan.moe.up_exps.n_dims == 3 && plan.moe.down_exps.n_dims == 3;

    size_t host_cursor = 0;
    size_t nvme_bytes_read = 0;
    uint8_t* moe_host_base = moe_host_buf_.data();
    const bool stage_mmap_pinned = expert_cache_.ram_mapped() && moe_host_buf_.is_pinned();

    auto append_disk_slice = [&](const TensorLocation& packed, int eid, const std::string& sname) {
        TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
        if (host_cursor + slice.aligned_size > moe_host_buf_.capacity()) {
            throw std::runtime_error("execute_moe_layer: moe_host_buf_ capacity exceeded");
        }
        ReadvRequest r;
        r.aligned_offset = slice.aligned_offset;
        r.iovs.push_back(iovec{moe_host_base + host_cursor, slice.aligned_size});
        readv_reqs.push_back(std::move(r));
        dma_src_ptrs.push_back(moe_host_base + host_cursor + slice.head_pad);
        host_cursor += slice.aligned_size;
        nvme_bytes_read += slice.aligned_size;
        dma_plan.tensors.push_back(std::move(slice));
    };

    auto append_ram_slice = [&](const TensorLocation& packed, int eid, const std::string& sname, const uint8_t* ram_ptr) {
        TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
        if (stage_mmap_pinned && host_cursor + align_up_size(slice.raw_size, kDirectIoBlockSize) <= moe_host_buf_.capacity()) {
            uint8_t* staged = moe_host_base + host_cursor;
            std::memcpy(staged, ram_ptr, slice.raw_size);
            dma_src_ptrs.push_back(staged);
            host_cursor += align_up_size(slice.raw_size, kDirectIoBlockSize);
        } else {
            dma_src_ptrs.push_back(ram_ptr);
        }
        dma_plan.tensors.push_back(std::move(slice));
    };

    for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
        const int eid = sel.expert_ids[k];
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < expert_freq_.size() &&
            eid >= 0 && static_cast<size_t>(eid) < expert_freq_[static_cast<size_t>(layer_idx)].size) {
            expert_freq_[static_cast<size_t>(layer_idx)].counts[static_cast<size_t>(eid)].fetch_add(1, std::memory_order_relaxed);
        }
        if (const auto* ve = expert_cache_.find_vram(layer_idx, eid)) {
            vram_hits[k] = ve;
            ++telemetry.expert_vram_hits;
        } else if (const auto* re = expert_cache_.find_ram(layer_idx, eid)) {
            if (cpu_backend || hybrid_cpu_ram_n1) {
                ram_hits[k] = re;
            } else {
                const std::string ep = "exp." + std::to_string(eid) + ".";
                append_ram_slice(plan.moe.gate_exps, eid, ep + "gate", re->gate);
                append_ram_slice(plan.moe.up_exps,   eid, ep + "up",   re->up);
                append_ram_slice(plan.moe.down_exps, eid, ep + "down", re->down);
            }
            ++telemetry.expert_ram_hits;
        } else {
            const std::string ep = "exp." + std::to_string(eid) + ".";
            append_disk_slice(plan.moe.gate_exps, eid, ep + "gate");
            append_disk_slice(plan.moe.up_exps,   eid, ep + "up");
            append_disk_slice(plan.moe.down_exps, eid, ep + "down");
            ++telemetry.expert_disk_misses;
        }
    }

    if (!readv_reqs.empty()) {
        const auto io_t0 = Clock::now();
        reader_.readv_batch(readv_reqs);
        const auto io_t1 = Clock::now();
        telemetry.nvme_read_ms += elapsed_ms(io_t0, io_t1);
        telemetry.bytes_read_nvme += nvme_bytes_read;
    }

    // Step 4: Upload only RAM-hit + Disk-miss experts to moe_vram_buf_
    if (!dma_plan.tensors.empty()) {
        moe_vram_buf_.wait_compute_done(0);
        moe_vram_buf_.bind_layer(0, dma_plan);
        const auto dma_t0 = Clock::now();
        ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
        moe_vram_buf_.upload_slot_async_ptrs(0, xfer, dma_plan, dma_src_ptrs);
        const auto dma_t1 = Clock::now();
        telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
        for (const auto& t : dma_plan.tensors) {
            telemetry.bytes_transferred_pcie += t.raw_size;
        }
        moe_vram_buf_.wait_dma_done(0, compute_backend_.get());
    }

    // Step 5: Weighted SwiGLU sum over active top-k experts
    ggml_tensor* gate_exps_b = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_exps.bias");
    ggml_tensor* up_exps_b   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_exps.bias");
    ggml_tensor* down_exps_b = find_resident_or_null(resident_tensors_, prefix + "ffn_down_exps.bias");
    ggml_tensor* gf_out_async = nullptr;
    ggml_context_ptr ffn_ctx;
    const auto gpu_moe_t0 = Clock::now();
    {
        const size_t ctx_size = ggml_tensor_overhead() * (32 + sel.expert_ids.size() * 12) + ggml_graph_overhead();
        ffn_ctx.reset(ggml_init({ctx_size, nullptr, true}));
        auto& ctx = ffn_ctx;
        if (!ctx) {
            throw std::runtime_error("execute_moe_layer(ffn): ggml_init failed");
        }

        ggml_tensor* h_t      = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_tensor* ffn_in_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_set_input(h_t);
        ggml_set_input(ffn_in_t);

        const bool use_oai_swiglu = index_.hparams().is_gpt_oss();
        const float swiglu_limit  = index_.hparams().swiglu_limit;

        ggml_tensor* moe_sum = nullptr;
        bool all_ram_hits = cpu_backend && mmap_file_.valid() && !sel.expert_ids.empty() &&
                            plan.moe.gate_exps.n_dims == 3 && plan.moe.up_exps.n_dims == 3 &&
                            plan.moe.down_exps.n_dims == 3;
        if (all_ram_hits) {
            for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
                if (ram_hits[k] == nullptr) {
                    all_ram_hits = false;
                    break;
                }
            }
        }

        ggml_tensor* fused_ids_t = nullptr;
        ggml_tensor* fused_w_t   = nullptr;
        if (all_ram_hits && !index_.hparams().is_qwen4exp()) {
            const int64_t top_k = static_cast<int64_t>(sel.expert_ids.size());
            auto make_3d_mmap = [&](const TensorLocation& loc) {
                ggml_tensor* t = ggml_new_tensor(ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                t->data = const_cast<uint8_t*>(mmap_file_.data() + loc.raw_file_offset);
                return t;
            };
            ggml_tensor* w_gate_3d = make_3d_mmap(plan.moe.gate_exps);
            ggml_tensor* w_up_3d   = make_3d_mmap(plan.moe.up_exps);
            ggml_tensor* w_down_3d = make_3d_mmap(plan.moe.down_exps);

            ggml_tensor* ffn_in_3d = ggml_reshape_3d(ctx.get(), ffn_in_t, n_embd, 1, 1);
            fused_ids_t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, top_k, 1);
            fused_w_t   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, top_k, 1);
            ggml_set_input(fused_ids_t);
            ggml_set_input(fused_w_t);

            ggml_tensor* g_out = ggml_mul_mat_id(ctx.get(), w_gate_3d, ffn_in_3d, fused_ids_t);
            if (gate_exps_b != nullptr) {
                g_out = ggml_add_id(ctx.get(), g_out, gate_exps_b, fused_ids_t);
            }
            ggml_tensor* u_out = ggml_mul_mat_id(ctx.get(), w_up_3d, ffn_in_3d, fused_ids_t);
            if (up_exps_b != nullptr) {
                u_out = ggml_add_id(ctx.get(), u_out, up_exps_b, fused_ids_t);
            }
            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat_id(ctx.get(), w_down_3d, act, fused_ids_t);
            if (down_exps_b != nullptr) {
                exp_out = ggml_add_id(ctx.get(), exp_out, down_exps_b, fused_ids_t);
            }
            ggml_tensor* weighted = ggml_mul(ctx.get(), exp_out, fused_w_t);  // [n_embd, top_k, 1]
            // Sum over top_k slices
            for (int64_t k = 0; k < top_k; ++k) {
                ggml_tensor* slice = ggml_view_1d(ctx.get(), weighted, n_embd,
                                                  static_cast<size_t>(k) * weighted->nb[1]);
                moe_sum = (moe_sum == nullptr) ? slice : ggml_add(ctx.get(), moe_sum, slice);
            }
        } else {
        for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
            const int eid = sel.expert_ids[k];
            ggml_tensor* w_gate = nullptr;
            ggml_tensor* w_up   = nullptr;
            ggml_tensor* w_down = nullptr;
            if (vram_hits[k] != nullptr) {
                w_gate = vram_hits[k]->gate;
                w_up   = vram_hits[k]->up;
                w_down = vram_hits[k]->down;
            } else if (hybrid_cpu_ram_n1 && ram_hits[k] != nullptr) {
                continue;
            } else if (ram_hits[k] != nullptr) {
                auto make_ram_t = [&](const TensorLocation& packed, const char* sname, const uint8_t* ptr) {
                    const TensorLocation loc = plan.moe.slice_for_expert(packed, sel.expert_ids[k], sname);
                    ggml_tensor* t = ggml_new_tensor(ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                    t->data = const_cast<uint8_t*>(ptr);
                    return t;
                };
                w_gate = make_ram_t(plan.moe.gate_exps, "gate", ram_hits[k]->gate);
                w_up   = make_ram_t(plan.moe.up_exps,   "up",   ram_hits[k]->up);
                w_down = make_ram_t(plan.moe.down_exps, "down", ram_hits[k]->down);
            } else {
                const std::string ep = "exp." + std::to_string(eid) + ".";
                w_gate = moe_vram_buf_.get_tensor(0, ep + "gate");
                w_up   = moe_vram_buf_.get_tensor(0, ep + "up");
                w_down = moe_vram_buf_.get_tensor(0, ep + "down");
            }

            ggml_tensor* g_out = ggml_mul_mat(ctx.get(), w_gate, ffn_in_t);
            if (gate_exps_b != nullptr) {
                ggml_tensor* bg = ggml_view_1d(ctx.get(), gate_exps_b, gate_exps_b->ne[0],
                                               static_cast<size_t>(eid) * gate_exps_b->nb[1]);
                g_out = ggml_add(ctx.get(), g_out, bg);
            }
            ggml_tensor* u_out = ggml_mul_mat(ctx.get(), w_up, ffn_in_t);
            if (up_exps_b != nullptr) {
                ggml_tensor* bu = ggml_view_1d(ctx.get(), up_exps_b, up_exps_b->ne[0],
                                               static_cast<size_t>(eid) * up_exps_b->nb[1]);
                u_out = ggml_add(ctx.get(), u_out, bu);
            }
            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, act);
            if (down_exps_b != nullptr) {
                ggml_tensor* bd = ggml_view_1d(ctx.get(), down_exps_b, down_exps_b->ne[0],
                                               static_cast<size_t>(eid) * down_exps_b->nb[1]);
                exp_out = ggml_add(ctx.get(), exp_out, bd);
            }
            ggml_tensor* scaled  = ggml_scale(ctx.get(), exp_out, sel.weights[k]);
            moe_sum = (moe_sum == nullptr) ? scaled : ggml_add(ctx.get(), moe_sum, scaled);
        }
        }

        // Optional resident shared expert(s) (Ling bailingmoe / Granite MoE)
        ggml_tensor* sh_gate = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_shexp.weight");
        ggml_tensor* sh_up   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_shexp.weight");
        ggml_tensor* sh_down = find_resident_or_null(resident_tensors_, prefix + "ffn_down_shexp.weight");
        ggml_tensor* sh_inp  = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp_shexp.weight");
        if (sh_gate && sh_up && sh_down) {
            ggml_tensor* sg     = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), sh_gate, ffn_in_t));
            ggml_tensor* su     = ggml_mul_mat(ctx.get(), sh_up, ffn_in_t);
            ggml_tensor* sh_out = ggml_mul_mat(ctx.get(), sh_down, ggml_mul(ctx.get(), sg, su));
            if (sh_inp) {
                ggml_tensor* sh_w     = ggml_reshape_2d(ctx.get(), sh_inp, n_embd, 1);
                ggml_tensor* sh_scale = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), sh_w, ffn_in_t));
                sh_out = ggml_mul(ctx.get(), sh_out, sh_scale);
            }
            moe_sum = (moe_sum == nullptr) ? sh_out : ggml_add(ctx.get(), moe_sum, sh_out);
        }

        if (moe_sum == nullptr) {
            hidden = std::move(h_buf);
        } else {
            if (res_scale != 1.0f) {
                moe_sum = ggml_scale(ctx.get(), moe_sum, res_scale);
            }
            ggml_tensor* out = ggml_add(ctx.get(), h_t, moe_sum);
            ggml_set_output(out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);

            if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_moe_layer(ffn): ggml_gallocr_alloc_graph failed");
            }

            ggml_backend_tensor_set(h_t, h_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            ggml_backend_tensor_set(ffn_in_t, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            if (fused_ids_t != nullptr && fused_w_t != nullptr) {
                ggml_backend_tensor_set(fused_ids_t, sel.expert_ids.data(), 0, sel.expert_ids.size() * sizeof(int32_t));
                ggml_backend_tensor_set(fused_w_t, sel.weights.data(), 0, sel.weights.size() * sizeof(float));
            }
            if (hybrid_cpu_ram_n1) {
                if (ggml_backend_graph_compute_async(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("execute_moe_layer(ffn): ggml_backend_graph_compute_async failed");
                }
                gf_out_async = out;
            } else {
                if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("execute_moe_layer(ffn): ggml_backend_graph_compute failed");
                }
                ggml_backend_tensor_get(out, hidden.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            }
        }
    }
    const auto gpu_moe_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_moe_t0, gpu_moe_t1);

    if (hybrid_cpu_ram_n1) {
        std::vector<int32_t> cpu_ids;
        std::vector<float>   cpu_ws;
        for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
            if (ram_hits[k] != nullptr) {
                cpu_ids.push_back(sel.expert_ids[k]);
                cpu_ws.push_back(sel.weights[k]);
            }
        }
        std::vector<float> cpu_out;
        if (!cpu_ids.empty()) {
            const auto cpu_t0 = Clock::now();
            const int64_t n_cpu_exps = static_cast<int64_t>(cpu_ids.size());
            const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer(hybrid-cpu-n1): ggml_init failed");
            }
            auto make_3d_mmap = [&](const TensorLocation& loc) {
                ggml_tensor* t = ggml_new_tensor(ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                t->data = const_cast<uint8_t*>(mmap_file_.data() + loc.raw_file_offset);
                return t;
            };
            ggml_tensor* w_gate_3d = make_3d_mmap(plan.moe.gate_exps);
            ggml_tensor* w_up_3d   = make_3d_mmap(plan.moe.up_exps);
            ggml_tensor* w_down_3d = make_3d_mmap(plan.moe.down_exps);

            ggml_tensor* ffn_in_3d = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, 1, 1);
            ggml_tensor* ids_t     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_cpu_exps, 1);
            ggml_tensor* w_t       = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, n_cpu_exps, 1);
            ggml_set_input(ffn_in_3d);
            ggml_set_input(ids_t);
            ggml_set_input(w_t);

            ggml_tensor* g_out = ggml_mul_mat_id(ctx.get(), w_gate_3d, ffn_in_3d, ids_t);
            ggml_tensor* bg_t  = nullptr;
            if (gate_exps_b != nullptr) {
                bg_t = ggml_new_tensor_2d(ctx.get(), gate_exps_b->type, gate_exps_b->ne[0], n_cpu_exps);
                ggml_set_input(bg_t);
                g_out = ggml_add(ctx.get(), g_out, ggml_reshape_3d(ctx.get(), bg_t, gate_exps_b->ne[0], n_cpu_exps, 1));
            }
            ggml_tensor* u_out = ggml_mul_mat_id(ctx.get(), w_up_3d, ffn_in_3d, ids_t);
            ggml_tensor* bu_t  = nullptr;
            if (up_exps_b != nullptr) {
                bu_t = ggml_new_tensor_2d(ctx.get(), up_exps_b->type, up_exps_b->ne[0], n_cpu_exps);
                ggml_set_input(bu_t);
                u_out = ggml_add(ctx.get(), u_out, ggml_reshape_3d(ctx.get(), bu_t, up_exps_b->ne[0], n_cpu_exps, 1));
            }
            ggml_tensor* act   = index_.hparams().is_gpt_oss()
                                     ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, index_.hparams().swiglu_limit)
                                     : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out  = ggml_mul_mat_id(ctx.get(), w_down_3d, act, ids_t);
            ggml_tensor* bd_t     = nullptr;
            if (down_exps_b != nullptr) {
                bd_t = ggml_new_tensor_2d(ctx.get(), down_exps_b->type, down_exps_b->ne[0], n_cpu_exps);
                ggml_set_input(bd_t);
                exp_out = ggml_add(ctx.get(), exp_out, ggml_reshape_3d(ctx.get(), bd_t, down_exps_b->ne[0], n_cpu_exps, 1));
            }
            ggml_tensor* weighted = ggml_mul(ctx.get(), exp_out, w_t);
            ggml_tensor* cpu_sum  = nullptr;
            for (int64_t k = 0; k < n_cpu_exps; ++k) {
                ggml_tensor* slice = ggml_view_1d(ctx.get(), weighted, n_embd,
                                                  static_cast<size_t>(k) * weighted->nb[1]);
                cpu_sum = (cpu_sum == nullptr) ? slice : ggml_add(ctx.get(), cpu_sum, slice);
            }
            if (res_scale != 1.0f) {
                cpu_sum = ggml_scale(ctx.get(), cpu_sum, res_scale);
            } else if (cpu_sum->view_src != nullptr) {
                cpu_sum = ggml_cont(ctx.get(), cpu_sum);
            }
            ggml_set_output(cpu_sum);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, cpu_sum);
            if (!ggml_gallocr_reserve(cpu_graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(cpu_graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_moe_layer(hybrid-cpu-n1): ggml_gallocr_alloc_graph failed");
            }
            ggml_backend_tensor_set(ffn_in_3d, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            ggml_backend_tensor_set(ids_t, cpu_ids.data(), 0, cpu_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(w_t, cpu_ws.data(), 0, cpu_ws.size() * sizeof(float));
            auto copy_bias_rows = [&](ggml_tensor* src_b, ggml_tensor* dst_b) {
                if (!src_b || !dst_b) return;
                const size_t row_bytes = ggml_row_size(src_b->type, src_b->ne[0]);
                std::vector<uint8_t> tmp(static_cast<size_t>(n_cpu_exps) * row_bytes);
                for (int64_t k = 0; k < n_cpu_exps; ++k) {
                    ggml_backend_tensor_get(src_b, tmp.data() + static_cast<size_t>(k) * row_bytes,
                                            static_cast<size_t>(cpu_ids[static_cast<size_t>(k)]) * src_b->nb[1],
                                            row_bytes);
                }
                ggml_backend_tensor_set(dst_b, tmp.data(), 0, tmp.size());
            };
            copy_bias_rows(gate_exps_b, bg_t);
            copy_bias_rows(up_exps_b,   bu_t);
            copy_bias_rows(down_exps_b, bd_t);
            if (ggml_backend_graph_compute(cpu_fallback_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer(hybrid-cpu-n1): ggml_backend_graph_compute failed");
            }
            cpu_out.resize(static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(cpu_sum, cpu_out.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
        }
        // Synchronize async GPU FFN graph (if it ran) and combine GPU + CPU partials
        if (gf_out_async != nullptr) {
            ggml_backend_synchronize(compute_backend_.get());
            ggml_backend_tensor_get(gf_out_async, hidden.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        }
        if (!cpu_out.empty()) {
            for (int64_t j = 0; j < n_embd; ++j) {
                hidden[static_cast<size_t>(j)] += cpu_out[static_cast<size_t>(j)];
            }
        }
    }

    if (!dma_plan.tensors.empty()) {
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    telemetry.experts_loaded  += sel.expert_ids.size();
    telemetry.experts_skipped += static_cast<size_t>(plan.moe.n_experts) - sel.expert_ids.size();
}

void DoubleBufferedPipeline::execute_moe_layer_batch(int layer_idx,
                                                     int32_t start_pos,
                                                     size_t vram_slot,
                                                     bool pinned,
                                                     std::vector<std::vector<float>>& hiddens,
                                                     TelemetryReport& telemetry) {
    const size_t B = hiddens.size();
    if (B == 0) {
        return;
    }
    if (B == 1 || (index_.layers().at(static_cast<size_t>(layer_idx)).is_recurrent &&
                   index_.hparams().is_mamba2_hybrid())) {
        for (size_t b = 0; b < B; ++b) {
            execute_moe_layer(layer_idx, start_pos + static_cast<int32_t>(b), vram_slot, pinned, hiddens[b], telemetry);
        }
        return;
    }

    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const LayerPlan& plan = index_.layers().at(static_cast<size_t>(layer_idx));
    const LayerTensorView weights{vram_cache_, vram_ring_, layer_idx, vram_slot, pinned};
    ggml_tensor* attn_norm = weights.get(prefix + "attn_norm.weight");
    ggml_tensor* ffn_norm  = weights.try_get(prefix + "ffn_norm.weight");
    if (!ffn_norm) {
        ffn_norm = weights.get(prefix + "post_attention_norm.weight");
    }
    ggml_tensor* router_w    = find_resident(resident_tensors_, prefix + "ffn_gate_inp.weight");
    ggml_tensor* router_b    = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp.bias");
    ggml_tensor* exp_probs_b = find_resident_or_null(resident_tensors_, prefix + "exp_probs_b.bias");

    const int64_t n_embd   = index_.hparams().n_embd;
    const float eps        = index_.hparams().rms_norm_eps;
    const float res_scale  = index_.hparams().residual_scale;
    const bool use_sigmoid = index_.hparams().is_bailingmoe();

    std::vector<std::vector<float>> h_bufs(B, std::vector<float>(static_cast<size_t>(n_embd)));
    std::vector<std::vector<float>> ffn_in_bufs(B, std::vector<float>(static_cast<size_t>(n_embd)));
    std::vector<ExpertSelection> sels(B);

    // Step 1 & 2: Attention / KDA / MLA + FFN norm + Router evaluation for each token b in 0..B-1
    const bool use_mamba2 = plan.is_recurrent && index_.hparams().is_mamba2_hybrid();
    const bool use_kda    = plan.is_recurrent && index_.hparams().is_bailingmoe3();
    const bool use_mla    = plan.is_mla;
    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));
    const auto gpu_attn_t0 = Clock::now();
    for (size_t b = 0; b < B; ++b) {
        const int32_t pos = start_pos + static_cast<int32_t>(b);
        if (!use_mamba2 && !use_kda) {
            kv_cache_.prepare_layer_kv(kv_layer, pos);
        }

        const size_t ctx_size = ggml_tensor_overhead() * 192 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_moe_layer_batch(attn): ggml_init failed");
        }

        ggml_tensor* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_set_input(x);

        ggml_tensor* pos_t = nullptr;
        ggml_tensor* ids_t = nullptr;
        if (use_mamba2) {
            ids_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            ggml_set_input(ids_t);
        } else if (!use_kda) {
            pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            ggml_set_input(pos_t);
        }

        ggml_tensor* cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, eps), attn_norm);
        ggml_tensor* sub_out = nullptr;
        std::vector<ggml_tensor*> state_writes;
        if (use_mamba2) {
            const Mamba2Result m2 = build_mamba2_ssm(
                ctx.get(), index_.hparams(), weights, prefix, cur,
                recurrent_state_.conv_state(layer_idx), recurrent_state_.ssm_state(layer_idx), ids_t);
            sub_out = m2.ssm_out;
            state_writes = {m2.conv_write, m2.ssm_write};
        } else if (use_kda) {
            const KdaResult kda = build_bailingmoe3_kda(
                ctx.get(), index_.hparams(), weights, prefix, cur,
                recurrent_state_.conv_state(layer_idx), recurrent_state_.ssm_state(layer_idx));
            sub_out = kda.attn_out;
            state_writes = {kda.conv_write_q, kda.conv_write_k, kda.conv_write_v, kda.ssm_write};
        } else if (use_mla) {
            const AttentionResult attn = build_bailingmoe3_mla(
                ctx.get(), index_.hparams(), weights, prefix, cur, pos_t, pos,
                kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer));
            sub_out = attn.attn_out;
            state_writes = {attn.k_write, attn.v_write};
        } else {
            const AttentionResult attn = build_gqa_attention(
                ctx.get(), compute_backend_.get(), index_.hparams(), weights, prefix, cur, pos_t, pos,
                kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_, flash_attn_active_, plan.is_swa);
            sub_out = attn.attn_out;
            state_writes = {attn.k_write, attn.v_write};
        }
        ggml_tensor* attn_out_scaled = (res_scale != 1.0f)
                                           ? ggml_scale(ctx.get(), sub_out, res_scale)
                                           : sub_out;
        ggml_tensor* h      = ggml_add(ctx.get(), x, attn_out_scaled);
        ggml_tensor* ffn_in = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), h, eps), ffn_norm);
        ggml_set_output(h);
        ggml_set_output(ffn_in);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        for (ggml_tensor* sw : state_writes) {
            if (sw != nullptr) ggml_build_forward_expand(gf, sw);
        }
        ggml_build_forward_expand(gf, h);
        ggml_build_forward_expand(gf, ffn_in);

        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_moe_layer_batch(attn): ggml_gallocr_alloc_graph failed");
        }
        ggml_backend_tensor_set(x, hiddens[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        if (use_mamba2) {
            const int32_t seq_id = 0;
            ggml_backend_tensor_set(ids_t, &seq_id, 0, sizeof(seq_id));
        } else if (pos_t != nullptr && pos_t->buffer != nullptr) {
            ggml_backend_tensor_set(pos_t, &pos, 0, sizeof(pos));
        }
        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_moe_layer_batch(attn): ggml_backend_graph_compute failed");
        }
        ggml_backend_tensor_get(h, h_bufs[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        ggml_backend_tensor_get(ffn_in, ffn_in_bufs[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        if (!use_mamba2 && !use_kda) {
            kv_cache_.commit_layer_kv(kv_layer, pos);
        }

        sels[b] = evaluate_moe_router(
            compute_backend_.get(), graph_allocr_.get(), router_w, ffn_in_bufs[b],
            plan.moe.n_experts_used, router_b, use_sigmoid, exp_probs_b);
        if (index_.hparams().expert_weights_scale != 1.0f) {
            for (float& w : sels[b].weights) {
                w *= index_.hparams().expert_weights_scale;
            }
        }
    }
    const auto gpu_attn_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_attn_t0, gpu_attn_t1);

    // Step 3: Union active experts across all B tokens so each expert is loaded/transferred AT MOST ONCE
    std::vector<int> vram_union;
    std::vector<int> non_vram_union;
    std::unordered_map<int, std::vector<std::pair<size_t, float>>> expert_users;

    for (size_t b = 0; b < B; ++b) {
        for (size_t k = 0; k < sels[b].expert_ids.size(); ++k) {
            const int eid = sels[b].expert_ids[k];
            if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < expert_freq_.size() &&
                eid >= 0 && static_cast<size_t>(eid) < expert_freq_[static_cast<size_t>(layer_idx)].size) {
                expert_freq_[static_cast<size_t>(layer_idx)].counts[static_cast<size_t>(eid)].fetch_add(1, std::memory_order_relaxed);
            }
            auto& users = expert_users[eid];
            if (users.empty()) {
                if (expert_cache_.find_vram(layer_idx, eid) != nullptr) {
                    vram_union.push_back(eid);
                    ++telemetry.expert_vram_hits;
                } else {
                    non_vram_union.push_back(eid);
                    if (expert_cache_.find_ram(layer_idx, eid) != nullptr) {
                        ++telemetry.expert_ram_hits;
                    } else {
                        ++telemetry.expert_disk_misses;
                    }
                }
            }
            users.emplace_back(b, sels[b].weights[k]);
        }
    }

    // Accumulator initialized to residual h_bufs[b]
    std::vector<std::vector<float>> accum = h_bufs;

    ggml_tensor* gate_exps_b = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_exps.bias");
    ggml_tensor* up_exps_b   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_exps.bias");
    ggml_tensor* down_exps_b = find_resident_or_null(resident_tensors_, prefix + "ffn_down_exps.bias");
    const bool use_oai_swiglu = index_.hparams().is_gpt_oss();
    const float swiglu_limit  = index_.hparams().swiglu_limit;

    auto apply_expert_to_users = [&](int eid,
                                     ggml_tensor* w_gate,
                                     ggml_tensor* w_up,
                                     ggml_tensor* w_down,
                                     const std::vector<std::pair<size_t, float>>& users) {
        const auto t0 = Clock::now();
        for (const auto& [b, weight] : users) {
            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(ffn): ggml_init failed");
            }
            ggml_tensor* ffn_in_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
            ggml_tensor* acc_t    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
            ggml_set_input(ffn_in_t);
            ggml_set_input(acc_t);

            ggml_tensor* g_out = ggml_mul_mat(ctx.get(), w_gate, ffn_in_t);
            if (gate_exps_b != nullptr) {
                ggml_tensor* bg = ggml_view_1d(ctx.get(), gate_exps_b, gate_exps_b->ne[0],
                                               static_cast<size_t>(eid) * gate_exps_b->nb[1]);
                g_out = ggml_add(ctx.get(), g_out, bg);
            }
            ggml_tensor* u_out = ggml_mul_mat(ctx.get(), w_up, ffn_in_t);
            if (up_exps_b != nullptr) {
                ggml_tensor* bu = ggml_view_1d(ctx.get(), up_exps_b, up_exps_b->ne[0],
                                               static_cast<size_t>(eid) * up_exps_b->nb[1]);
                u_out = ggml_add(ctx.get(), u_out, bu);
            }
            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, act);
            if (down_exps_b != nullptr) {
                ggml_tensor* bd = ggml_view_1d(ctx.get(), down_exps_b, down_exps_b->ne[0],
                                               static_cast<size_t>(eid) * down_exps_b->nb[1]);
                exp_out = ggml_add(ctx.get(), exp_out, bd);
            }
            ggml_tensor* out     = ggml_add(ctx.get(), acc_t, ggml_scale(ctx.get(), exp_out, weight * res_scale));
            ggml_set_output(out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);

            if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_moe_layer_batch(ffn): ggml_gallocr_alloc_graph failed");
            }
            ggml_backend_tensor_set(ffn_in_t, ffn_in_bufs[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            ggml_backend_tensor_set(acc_t, accum[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(ffn): ggml_backend_graph_compute failed");
            }
            ggml_backend_tensor_get(out, accum[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        }
        const auto t1 = Clock::now();
        telemetry.gpu_compute_ms += elapsed_ms(t0, t1);
    };

    // Step 4a & 4b: Split RAM vs Disk experts, and overlap GPU (VRAM experts) || CPU (RAM experts + Decompress-Once L3)
    const bool use_hybrid_cpu_moe =
        ggml_backend_is_cpu(compute_backend_.get()) ||
        (hybrid_prefill_threshold_ > 0 &&
         B >= hybrid_prefill_threshold_ &&
         cpu_fallback_backend_ != nullptr);

    std::vector<int> ram_union;
    std::vector<int> stream_union;
    if (use_hybrid_cpu_moe) {
        ram_union.reserve(non_vram_union.size());
        stream_union.reserve(non_vram_union.size());
        for (int eid : non_vram_union) {
            if (expert_cache_.find_ram(layer_idx, eid) != nullptr) {
                ram_union.push_back(eid);
            } else {
                stream_union.push_back(eid);
            }
        }
    } else {
        stream_union = non_vram_union;
    }

    // Predictive mmap prefetch for hot experts of next MoE layer (eliminates minor page faults)
    if (mmap_file_.valid() && B >= 64 && !ram_union.empty()) {
        const size_t next_l = static_cast<size_t>(layer_idx + 1);
        if (next_l < index_.layers().size() && index_.layers()[next_l].moe.is_moe &&
            next_l < expert_freq_.size() && expert_freq_[next_l].size > 0) {
            const auto& next_moe = index_.layers()[next_l].moe;
            const auto& freqs = expert_freq_[next_l];
            std::vector<std::pair<uint64_t, int>> hot;
            hot.reserve(freqs.size);
            for (size_t e = 0; e < freqs.size; ++e) {
                const uint64_t c = freqs.counts[e].load(std::memory_order_relaxed);
                if (c > 0) hot.emplace_back(c, static_cast<int>(e));
            }
            const size_t top_m = std::min<size_t>(16, hot.size());
            if (top_m > 0) {
                std::partial_sort(hot.begin(), hot.begin() + static_cast<std::ptrdiff_t>(top_m), hot.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (size_t i = 0; i < top_m; ++i) {
                    const int he = hot[i].second;
                    if (const auto* re = expert_cache_.find_ram(static_cast<int>(next_l), he)) {
                        const size_t g_sz = next_moe.gate_exps.raw_size / static_cast<size_t>(next_moe.n_experts);
                        const size_t u_sz = next_moe.up_exps.raw_size / static_cast<size_t>(next_moe.n_experts);
                        const size_t d_sz = next_moe.down_exps.raw_size / static_cast<size_t>(next_moe.n_experts);
                        const uint8_t* mbase = mmap_file_.data();
                        if (re->gate >= mbase) mmap_file_.advise_willneed(static_cast<size_t>(re->gate - mbase), g_sz);
                        if (re->up >= mbase)   mmap_file_.advise_willneed(static_cast<size_t>(re->up - mbase), u_sz);
                        if (re->down >= mbase) mmap_file_.advise_willneed(static_cast<size_t>(re->down - mbase), d_sz);
                    }
                }
            }
        }
    }

    const bool can_overlap_gpu_cpu =
        use_hybrid_cpu_moe &&
        cpu_fallback_backend_ != nullptr &&
        !vram_union.empty() &&
        !ram_union.empty() &&
        gate_exps_b == nullptr && up_exps_b == nullptr && down_exps_b == nullptr;

    std::vector<std::vector<float>> accum_cpu;
    if (can_overlap_gpu_cpu) {
        accum_cpu.assign(B, std::vector<float>(static_cast<size_t>(n_embd), 0.0f));
    }

    auto run_cpu_moe_branch = [&]() {
        if (!use_hybrid_cpu_moe || ram_union.empty()) return;
        ggml_backend_t hybrid_be =
            cpu_fallback_backend_ ? cpu_fallback_backend_.get() : compute_backend_.get();
        ggml_gallocr_t hybrid_allocr =
            cpu_graph_allocr_ ? cpu_graph_allocr_.get() : graph_allocr_.get();

        auto& cpu_dst = can_overlap_gpu_cpu ? accum_cpu : accum;
        const auto cpu_t0 = Clock::now();

        if (ggml_backend_is_cpu(hybrid_be) && mmap_file_.valid() &&
            vram_union.empty() && stream_union.empty() &&
            plan.moe.gate_exps.n_dims == 3 && plan.moe.up_exps.n_dims == 3 &&
            plan.moe.down_exps.n_dims == 3) {
            const int64_t top_k = static_cast<int64_t>(sels[0].expert_ids.size());
            const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(fused-cpu): ggml_init failed");
            }
            auto make_3d_mmap = [&](const TensorLocation& loc) {
                ggml_tensor* t = ggml_new_tensor(ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                t->data = const_cast<uint8_t*>(mmap_file_.data() + loc.raw_file_offset);
                return t;
            };
            ggml_tensor* w_gate_3d = make_3d_mmap(plan.moe.gate_exps);
            ggml_tensor* w_up_3d   = make_3d_mmap(plan.moe.up_exps);
            ggml_tensor* w_down_3d = make_3d_mmap(plan.moe.down_exps);

            ggml_tensor* ffn_in_3d = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, 1, static_cast<int64_t>(B));
            ggml_tensor* ids_2d    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, top_k, static_cast<int64_t>(B));
            ggml_set_input(ffn_in_3d);
            ggml_set_input(ids_2d);

            ggml_tensor* g_out = ggml_mul_mat_id(ctx.get(), w_gate_3d, ffn_in_3d, ids_2d);
            if (gate_exps_b != nullptr) {
                g_out = ggml_add_id(ctx.get(), g_out, gate_exps_b, ids_2d);
            }
            ggml_tensor* u_out = ggml_mul_mat_id(ctx.get(), w_up_3d, ffn_in_3d, ids_2d);
            if (up_exps_b != nullptr) {
                u_out = ggml_add_id(ctx.get(), u_out, up_exps_b, ids_2d);
            }
            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat_id(ctx.get(), w_down_3d, act, ids_2d);
            if (down_exps_b != nullptr) {
                exp_out = ggml_add_id(ctx.get(), exp_out, down_exps_b, ids_2d);
            }
            ggml_set_output(exp_out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, exp_out);
            if (!ggml_gallocr_reserve(hybrid_allocr, gf) ||
                !ggml_gallocr_alloc_graph(hybrid_allocr, gf)) {
                throw std::runtime_error("execute_moe_layer_batch(fused-cpu): ggml_gallocr_alloc_graph failed");
            }

            std::vector<float> batch_in(B * static_cast<size_t>(n_embd));
            std::vector<int32_t> batch_ids(B * static_cast<size_t>(top_k));
            for (size_t b = 0; b < B; ++b) {
                std::memcpy(batch_in.data() + b * static_cast<size_t>(n_embd),
                            ffn_in_bufs[b].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
                for (int64_t k = 0; k < top_k; ++k) {
                    batch_ids[b * static_cast<size_t>(top_k) + static_cast<size_t>(k)] =
                        sels[b].expert_ids[static_cast<size_t>(k)];
                }
            }
            ggml_backend_tensor_set(ffn_in_3d, batch_in.data(), 0, batch_in.size() * sizeof(float));
            ggml_backend_tensor_set(ids_2d, batch_ids.data(), 0, batch_ids.size() * sizeof(int32_t));

            if (ggml_backend_graph_compute(hybrid_be, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(fused-cpu): ggml_backend_graph_compute failed");
            }

            std::vector<float> batch_out(B * static_cast<size_t>(top_k) * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(exp_out, batch_out.data(), 0, batch_out.size() * sizeof(float));
            for (size_t b = 0; b < B; ++b) {
                float* dst = cpu_dst[b].data();
                for (int64_t k = 0; k < top_k; ++k) {
                    const float scale = sels[b].weights[static_cast<size_t>(k)] * res_scale;
                    const float* src = batch_out.data() +
                                       (b * static_cast<size_t>(top_k) + static_cast<size_t>(k)) * static_cast<size_t>(n_embd);
                    for (int64_t j = 0; j < n_embd; ++j) {
                        dst[j] += src[j] * scale;
                    }
                }
            }
            telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
            return;
        }

        std::vector<float> batch_in;
        std::vector<float> batch_out;
        std::vector<uint8_t> bg_bytes, bu_bytes, bd_bytes;

        for (int eid : ram_union) {
            const auto* re = expert_cache_.find_ram(layer_idx, eid);
            const auto& users = expert_users[eid];
            const size_t U = users.size();
            if (!re || U == 0) {
                continue;
            }

            const TensorLocation g_loc = plan.moe.slice_for_expert(plan.moe.gate_exps, eid, "gate");
            const TensorLocation u_loc = plan.moe.slice_for_expert(plan.moe.up_exps,   eid, "up");
            const TensorLocation d_loc = plan.moe.slice_for_expert(plan.moe.down_exps, eid, "down");

            const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(hybrid-cpu): ggml_init failed");
            }

            // Decompress-Once into reusable L3 F16 scratchpad when B >= 64 and U >= 4
            const bool decompress_l3 = (B >= 128 && U >= 8);
            ggml_tensor* w_gate = make_cpu_expert_weight(
                ctx.get(), g_loc, re->gate, decompress_l3, moe_l3_gate_, moe_dequant_row_tmp_);
            ggml_tensor* w_up   = make_cpu_expert_weight(
                ctx.get(), u_loc, re->up,   decompress_l3, moe_l3_up_,   moe_dequant_row_tmp_);
            ggml_tensor* w_down = make_cpu_expert_weight(
                ctx.get(), d_loc, re->down, decompress_l3, moe_l3_down_, moe_dequant_row_tmp_);

            ggml_tensor* ffn_in_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
            ggml_set_input(ffn_in_mat);

            ggml_tensor* g_out = ggml_mul_mat(ctx.get(), w_gate, ffn_in_mat);
            ggml_tensor* bg_t = nullptr;
            if (gate_exps_b != nullptr) {
                bg_t = ggml_new_tensor_1d(ctx.get(), gate_exps_b->type, gate_exps_b->ne[0]);
                ggml_set_input(bg_t);
                g_out = ggml_add(ctx.get(), g_out, bg_t);
            }

            ggml_tensor* u_out = ggml_mul_mat(ctx.get(), w_up, ffn_in_mat);
            ggml_tensor* bu_t = nullptr;
            if (up_exps_b != nullptr) {
                bu_t = ggml_new_tensor_1d(ctx.get(), up_exps_b->type, up_exps_b->ne[0]);
                ggml_set_input(bu_t);
                u_out = ggml_add(ctx.get(), u_out, bu_t);
            }

            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, act);
            ggml_tensor* bd_t = nullptr;
            if (down_exps_b != nullptr) {
                bd_t = ggml_new_tensor_1d(ctx.get(), down_exps_b->type, down_exps_b->ne[0]);
                ggml_set_input(bd_t);
                exp_out = ggml_add(ctx.get(), exp_out, bd_t);
            }
            ggml_set_output(exp_out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, exp_out);
            if (!ggml_gallocr_reserve(hybrid_allocr, gf) ||
                !ggml_gallocr_alloc_graph(hybrid_allocr, gf)) {
                throw std::runtime_error("execute_moe_layer_batch(hybrid-cpu): ggml_gallocr_alloc_graph failed");
            }

            batch_in.resize(U * static_cast<size_t>(n_embd));
            for (size_t u = 0; u < U; ++u) {
                std::memcpy(batch_in.data() + u * static_cast<size_t>(n_embd),
                            ffn_in_bufs[users[u].first].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            ggml_backend_tensor_set(ffn_in_mat, batch_in.data(), 0, batch_in.size() * sizeof(float));

            if (bg_t != nullptr) {
                const size_t nbytes = ggml_nbytes(bg_t);
                bg_bytes.resize(nbytes);
                ggml_backend_tensor_get(gate_exps_b, bg_bytes.data(),
                                        static_cast<size_t>(eid) * gate_exps_b->nb[1], nbytes);
                ggml_backend_tensor_set(bg_t, bg_bytes.data(), 0, nbytes);
            }
            if (bu_t != nullptr) {
                const size_t nbytes = ggml_nbytes(bu_t);
                bu_bytes.resize(nbytes);
                ggml_backend_tensor_get(up_exps_b, bu_bytes.data(),
                                        static_cast<size_t>(eid) * up_exps_b->nb[1], nbytes);
                ggml_backend_tensor_set(bu_t, bu_bytes.data(), 0, nbytes);
            }
            if (bd_t != nullptr) {
                const size_t nbytes = ggml_nbytes(bd_t);
                bd_bytes.resize(nbytes);
                ggml_backend_tensor_get(down_exps_b, bd_bytes.data(),
                                        static_cast<size_t>(eid) * down_exps_b->nb[1], nbytes);
                ggml_backend_tensor_set(bd_t, bd_bytes.data(), 0, nbytes);
            }

            if (ggml_backend_graph_compute(hybrid_be, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(hybrid-cpu): ggml_backend_graph_compute failed");
            }

            batch_out.resize(U * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(exp_out, batch_out.data(), 0, batch_out.size() * sizeof(float));
            for (size_t u = 0; u < U; ++u) {
                const size_t b = users[u].first;
                const float scale = users[u].second * res_scale;
                const float* src = batch_out.data() + u * static_cast<size_t>(n_embd);
                float* dst = cpu_dst[b].data();
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += src[j] * scale;
                }
            }
        }
        telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
    };

    if (can_overlap_gpu_cpu) {
        std::future<void> cpu_fut = std::async(std::launch::async, run_cpu_moe_branch);
        for (int eid : vram_union) {
            const auto* ve = expert_cache_.find_vram(layer_idx, eid);
            apply_expert_to_users(eid, ve->gate, ve->up, ve->down, expert_users[eid]);
        }
        cpu_fut.get();
        for (size_t b = 0; b < B; ++b) {
            float* dst = accum[b].data();
            const float* src = accum_cpu[b].data();
            for (int64_t j = 0; j < n_embd; ++j) {
                dst[j] += src[j];
            }
        }
    } else {
        for (int eid : vram_union) {
            const auto* ve = expert_cache_.find_vram(layer_idx, eid);
            apply_expert_to_users(eid, ve->gate, ve->up, ve->down, expert_users[eid]);
        }
        run_cpu_moe_branch();
    }

    // Step 4c: Stream remaining non-VRAM union experts in chunks of top_k (reusing existing moe_host_buf_ & moe_vram_buf_)
    const size_t chunk_max = std::max<size_t>(1, static_cast<size_t>(plan.moe.n_experts_used));
    for (size_t off = 0; off < stream_union.size(); off += chunk_max) {
        const size_t end = std::min(stream_union.size(), off + chunk_max);
        LayerPlan dma_plan;
        dma_plan.layer_idx = layer_idx;
        std::vector<ReadvRequest> readv_reqs;
        std::vector<const void*> dma_src_ptrs;
        size_t host_cursor = 0;
        size_t nvme_bytes_read = 0;
        uint8_t* moe_host_base = moe_host_buf_.data();
        const bool stage_mmap_pinned = expert_cache_.ram_mapped() && moe_host_buf_.is_pinned();

        auto append_disk_slice = [&](const TensorLocation& packed, int eid, const std::string& sname) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
            ReadvRequest r;
            r.aligned_offset = slice.aligned_offset;
            r.iovs.push_back(iovec{moe_host_base + host_cursor, slice.aligned_size});
            readv_reqs.push_back(std::move(r));
            dma_src_ptrs.push_back(moe_host_base + host_cursor + slice.head_pad);
            host_cursor += slice.aligned_size;
            nvme_bytes_read += slice.aligned_size;
            dma_plan.tensors.push_back(std::move(slice));
        };

        auto append_ram_slice = [&](const TensorLocation& packed, int eid, const std::string& sname, const uint8_t* ptr) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
            if (stage_mmap_pinned && host_cursor + align_up_size(slice.raw_size, kDirectIoBlockSize) <= moe_host_buf_.capacity()) {
                uint8_t* staged = moe_host_base + host_cursor;
                std::memcpy(staged, ptr, slice.raw_size);
                dma_src_ptrs.push_back(staged);
                host_cursor += align_up_size(slice.raw_size, kDirectIoBlockSize);
            } else {
                dma_src_ptrs.push_back(ptr);
            }
            dma_plan.tensors.push_back(std::move(slice));
        };

        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            if (const auto* re = expert_cache_.find_ram(layer_idx, eid)) {
                append_ram_slice(plan.moe.gate_exps, eid, ep + "gate", re->gate);
                append_ram_slice(plan.moe.up_exps,   eid, ep + "up",   re->up);
                append_ram_slice(plan.moe.down_exps, eid, ep + "down", re->down);
            } else {
                append_disk_slice(plan.moe.gate_exps, eid, ep + "gate");
                append_disk_slice(plan.moe.up_exps,   eid, ep + "up");
                append_disk_slice(plan.moe.down_exps, eid, ep + "down");
            }
        }

        if (!readv_reqs.empty()) {
            const auto io_t0 = Clock::now();
            reader_.readv_batch(readv_reqs);
            const auto io_t1 = Clock::now();
            telemetry.nvme_read_ms += elapsed_ms(io_t0, io_t1);
            telemetry.bytes_read_nvme += nvme_bytes_read;
        }

        moe_vram_buf_.wait_compute_done(0);
        moe_vram_buf_.bind_layer(0, dma_plan);
        const auto dma_t0 = Clock::now();
        ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
        moe_vram_buf_.upload_slot_async_ptrs(0, xfer, dma_plan, dma_src_ptrs);
        const auto dma_t1 = Clock::now();
        telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
        for (const auto& t : dma_plan.tensors) {
            telemetry.bytes_transferred_pcie += t.raw_size;
        }
        moe_vram_buf_.wait_dma_done(0, compute_backend_.get());

        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            apply_expert_to_users(
                eid,
                moe_vram_buf_.get_tensor(0, ep + "gate"),
                moe_vram_buf_.get_tensor(0, ep + "up"),
                moe_vram_buf_.get_tensor(0, ep + "down"),
                expert_users[eid]);
        }
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }

    // Optional resident shared expert(s) (Ling / Granite MoE)
    ggml_tensor* sh_gate = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_shexp.weight");
    ggml_tensor* sh_up   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_shexp.weight");
    ggml_tensor* sh_down = find_resident_or_null(resident_tensors_, prefix + "ffn_down_shexp.weight");
    ggml_tensor* sh_inp  = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp_shexp.weight");
    if (sh_gate && sh_up && sh_down) {
        const auto sh_t0 = Clock::now();
        for (size_t b = 0; b < B; ++b) {
            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(shexp): ggml_init failed");
            }
            ggml_tensor* ffn_in_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
            ggml_tensor* acc_t    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
            ggml_set_input(ffn_in_t);
            ggml_set_input(acc_t);

            ggml_tensor* sg     = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), sh_gate, ffn_in_t));
            ggml_tensor* su     = ggml_mul_mat(ctx.get(), sh_up, ffn_in_t);
            ggml_tensor* sh_out = ggml_mul_mat(ctx.get(), sh_down, ggml_mul(ctx.get(), sg, su));
            if (sh_inp) {
                ggml_tensor* sh_w     = ggml_reshape_2d(ctx.get(), sh_inp, n_embd, 1);
                ggml_tensor* sh_scale = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), sh_w, ffn_in_t));
                sh_out = ggml_mul(ctx.get(), sh_out, sh_scale);
            }
            if (res_scale != 1.0f) {
                sh_out = ggml_scale(ctx.get(), sh_out, res_scale);
            }
            ggml_tensor* out = ggml_add(ctx.get(), acc_t, sh_out);
            ggml_set_output(out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);
            if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_moe_layer_batch(shexp): ggml_gallocr_alloc_graph failed");
            }
            ggml_backend_tensor_set(ffn_in_t, ffn_in_bufs[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            ggml_backend_tensor_set(acc_t, accum[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(shexp): ggml_backend_graph_compute failed");
            }
            ggml_backend_tensor_get(out, accum[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        }
        telemetry.gpu_compute_ms += elapsed_ms(sh_t0, Clock::now());
    }

    hiddens = std::move(accum);
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    const size_t unique_loaded = vram_union.size() + non_vram_union.size();
    telemetry.experts_loaded  += unique_loaded;
    telemetry.experts_skipped += (static_cast<size_t>(plan.moe.n_experts) > unique_loaded)
                                     ? (static_cast<size_t>(plan.moe.n_experts) - unique_loaded)
                                     : 0;
}

void DoubleBufferedPipeline::fetch_ple_embedding(int32_t token_id,
                                                 int32_t pos,
                                                 std::vector<float>& out_ple_emb,
                                                 TelemetryReport& telemetry) {
    out_ple_emb.clear();
    const auto& hp = index_.hparams();
    if (!hp.has_ple()) {
        return;
    }
    const TensorLocation* ple_loc = index_.find_auxiliary_tensor("per_layer_token_embd.weight");
    if (!ple_loc) {
        return;
    }
    const int n_gram   = hp.ple_ngram_size;
    const int per_gram = hp.ple_heads_per_ngram;
    const int n_heads  = hp.ple_n_heads();
    const int head_dim = hp.ple_head_dim;
    if (n_gram < 2 || per_gram <= 0 || n_heads <= 0 || head_dim <= 0 ||
        hp.ple_layer_multipliers.size() < static_cast<size_t>(n_gram) ||
        hp.ple_head_offsets.size() < static_cast<size_t>(n_heads) ||
        hp.ple_head_vocab_sizes.size() < static_cast<size_t>(n_heads)) {
        return;
    }

    const int32_t eos = hp.ple_eos_token_id;
    const auto& cached = kv_cache_.cached_tokens();
    std::vector<int64_t> ctx_tok(static_cast<size_t>(n_gram), eos >= 0 ? eos : 0);
    ctx_tok[0] = static_cast<int64_t>(token_id);
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int32_t prev_pos = pos - s;
        const int32_t t = (!cut && prev_pos >= 0 && static_cast<size_t>(prev_pos) < cached.size())
                              ? cached[static_cast<size_t>(prev_pos)]
                              : -1;
        cut = cut || t < 0 || (eos >= 0 && t == eos);
        ctx_tok[static_cast<size_t>(s)] = cut ? static_cast<int64_t>(eos >= 0 ? eos : 0) : static_cast<int64_t>(t);
    }

    const size_t row_bytes = ggml_row_size(ple_loc->type, ple_loc->ne[0]);
    std::vector<ReadRequest> reqs;
    reqs.reserve(static_cast<size_t>(n_heads));
    std::vector<size_t> dst_offsets(static_cast<size_t>(n_heads), 0);
    std::vector<size_t> head_pads(static_cast<size_t>(n_heads), 0);

    size_t host_cursor = 0;
    uint8_t* base = ple_host_buf_.data();

    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx_tok[0]) * hp.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx_tok[static_cast<size_t>(j)]) *
                     hp.ple_layer_multipliers[static_cast<size_t>(j)];
        }
        const int h_base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h_i = h_base + g;
            const uint64_t v_sz = hp.ple_head_vocab_sizes[static_cast<size_t>(h_i)];
            const uint64_t h_off = hp.ple_head_offsets[static_cast<size_t>(h_i)];
            const uint64_t row_idx = (v_sz > 0 ? (mixed % v_sz) : 0) + h_off;

            const uint64_t raw_off = ple_loc->raw_file_offset + row_idx * row_bytes;
            const uint64_t aligned_off = align_down(raw_off, kDirectIoBlockSize);
            const size_t h_pad = static_cast<size_t>(raw_off - aligned_off);
            const size_t aligned_sz = align_up_size(h_pad + row_bytes, kDirectIoBlockSize);
            if (host_cursor + aligned_sz > ple_host_buf_.capacity()) {
                throw std::runtime_error("fetch_ple_embedding: ple_host_buf_ capacity exceeded");
            }
            dst_offsets[static_cast<size_t>(h_i)] = host_cursor;
            head_pads[static_cast<size_t>(h_i)]   = h_pad;
            reqs.push_back(ReadRequest{aligned_off, base + host_cursor, aligned_sz});
            host_cursor += aligned_sz;
        }
    }

    const auto io_t0 = Clock::now();
    reader_.read_batch(reqs);
    const auto io_t1 = Clock::now();
    telemetry.nvme_read_ms += elapsed_ms(io_t0, io_t1);
    telemetry.bytes_read_nvme += host_cursor;

    out_ple_emb.resize(static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim));
    const auto* traits = ggml_get_type_traits(ple_loc->type);
    for (int h_i = 0; h_i < n_heads; ++h_i) {
        const uint8_t* src = base + dst_offsets[static_cast<size_t>(h_i)] + head_pads[static_cast<size_t>(h_i)];
        float* dst = out_ple_emb.data() + static_cast<size_t>(h_i) * static_cast<size_t>(head_dim);
        if (ple_loc->type == GGML_TYPE_F32) {
            std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
        } else if (traits && traits->to_float) {
            traits->to_float(src, dst, head_dim);
        } else {
            throw std::runtime_error("fetch_ple_embedding: unsupported PLE quantization type");
        }
    }
}

void DoubleBufferedPipeline::execute_qwen4exp_layer(int layer_idx,
                                                    int32_t pos,
                                                    size_t vram_slot,
                                                    bool pinned,
                                                    const std::vector<float>& ple_emb,
                                                    std::vector<float>& hidden,
                                                    TelemetryReport& telemetry) {
    const auto& hp = index_.hparams();
    const LayerPlan& plan = index_.layers().at(static_cast<size_t>(layer_idx));
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const LayerTensorView weights{vram_cache_, vram_ring_, layer_idx, vram_slot, pinned};

    const int64_t n_embd      = hp.n_embd;
    const int64_t hc_count    = std::max(1, hp.hc_count);
    const int64_t hc_width    = n_embd * hc_count;
    const int64_t hc_low_rank = std::max(1, hp.hc_low_rank);
    const float eps           = hp.rms_norm_eps;

    ggml_tensor* hc_attn_norm = weights.get(prefix + "hc_attn_norm.weight");
    ggml_tensor* hc_attn_di   = weights.get(prefix + "hc_attn_down_inject.weight");
    ggml_tensor* hc_attn_up   = weights.get(prefix + "hc_attn_up.weight");
    ggml_tensor* hc_ffn_norm  = weights.get(prefix + "hc_ffn_norm.weight");
    ggml_tensor* hc_ffn_di    = weights.get(prefix + "hc_ffn_down_inject.weight");
    ggml_tensor* hc_ffn_up    = weights.get(prefix + "hc_ffn_up.weight");
    ggml_tensor* router_w     = find_resident(resident_tensors_, prefix + "ffn_gate_inp.weight");

    struct HcPreOut {
        ggml_tensor* h_mixed = nullptr;
        ggml_tensor* x_in    = nullptr;
        ggml_tensor* inj     = nullptr;
    };

    auto build_hc_pre = [&](ggml_context* ctx,
                            ggml_tensor* h_state,
                            ggml_tensor* w_norm,
                            ggml_tensor* w_di,
                            ggml_tensor* w_up) -> HcPreOut {
        // Grouped per-stream RMSNorm: normalize each [n_embd] stream independently
        ggml_tensor* h_2d    = ggml_reshape_2d(ctx, h_state, n_embd, hc_count);
        ggml_tensor* h_rms   = ggml_reshape_1d(ctx, ggml_rms_norm(ctx, h_2d, eps), hc_width);
        ggml_tensor* h_norm  = ggml_mul(ctx, h_rms, w_norm);

        // Low-rank projection -> [down (hc_low_rank), inject (hc_count)], scaled by 1/hc before split
        ggml_tensor* proj    = ggml_scale(ctx, ggml_mul_mat(ctx, w_di, h_norm), 1.0f / static_cast<float>(hc_count));
        ggml_tensor* down    = ggml_cont(ctx, ggml_view_1d(ctx, proj, hc_low_rank, 0));
        ggml_tensor* inj     = ggml_cont(ctx, ggml_view_1d(
            ctx, proj, hc_count, static_cast<size_t>(hc_low_rank) * sizeof(float)));

        // Low-rank sigmoid gate mixing across the hc_count streams -> single [n_embd] sub-block input
        // Grouped RMSNorm -> down+inject GEMM -> SiLU -> up GEMM -> Sigmoid -> Gated mean over HC streams
        ggml_tensor* gate    = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_up, ggml_silu(ctx, down)));
        ggml_tensor* gated   = ggml_mul(ctx, gate, h_norm);

        ggml_tensor* x_sum = ggml_view_1d(ctx, gated, n_embd, 0);
        for (int64_t c = 1; c < hc_count; ++c) {
            ggml_tensor* sc = ggml_view_1d(ctx, gated, n_embd, static_cast<size_t>(c * n_embd) * sizeof(float));
            x_sum = ggml_add(ctx, x_sum, sc);
        }
        ggml_tensor* x_mean = (hc_count > 1)
                                  ? ggml_scale(ctx, x_sum, 1.0f / static_cast<float>(hc_count))
                                  : x_sum;
        return HcPreOut{h_state, x_mean, inj};
    };

    auto build_hc_post = [&](ggml_context* ctx,
                             ggml_tensor* h_res,
                             ggml_tensor* sub_out,
                             ggml_tensor* inj) -> ggml_tensor* {
        ggml_tensor* h_2d  = ggml_reshape_2d(ctx, h_res, n_embd, hc_count);
        ggml_tensor* y_2d  = ggml_reshape_2d(ctx, sub_out, n_embd, 1);
        ggml_tensor* w_2d  = ggml_reshape_2d(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f), 1, hc_count);
        ggml_tensor* y_rep = ggml_repeat(ctx, y_2d, h_2d);
        ggml_tensor* delta = ggml_mul(ctx, y_rep, w_2d);
        return ggml_reshape_1d(ctx, ggml_add(ctx, h_2d, delta), hc_width);
    };

    std::vector<float> h_ffn_mixed_buf(static_cast<size_t>(hc_width));
    std::vector<float> ffn_in_buf(static_cast<size_t>(n_embd));
    std::vector<float> ffn_inj_buf(static_cast<size_t>(hc_count));

    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));
    if (!plan.is_recurrent) {
        kv_cache_.prepare_layer_kv(kv_layer, pos);
    }

    // Step 1: Optional PLE (blk.1) + Attention or Gated-DeltaNet SSM sub-block + Hyper-Connections
    const auto gpu_attn_t0 = Clock::now();
    {
        const size_t ctx_size = ggml_tensor_overhead() * 288 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_qwen4exp_layer(attn): ggml_init failed");
        }

        ggml_tensor* h_in = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_width);
        ggml_set_input(h_in);

        ggml_tensor* ple_emb_t      = nullptr;
        ggml_tensor* ple_conv_write = nullptr;
        ggml_tensor* h_cur          = h_in;

        if (plan.is_ple && !ple_emb.empty()) {
            ggml_tensor* w_ple_key    = weights.try_get(prefix + "ple_key.weight");
            ggml_tensor* w_ple_val    = weights.try_get(prefix + "ple_value.weight");
            ggml_tensor* w_ple_norm_k = weights.try_get(prefix + "ple_norm_key.weight");
            ggml_tensor* w_ple_norm_q = weights.try_get(prefix + "ple_norm_query.weight");
            ggml_tensor* w_ple_norm_c = weights.try_get(prefix + "ple_norm_conv.weight");
            ggml_tensor* w_ple_conv   = weights.try_get(prefix + "ple_conv1d.weight");
            ggml_tensor* ple_cs       = recurrent_state_.ple_conv_state(layer_idx);
            if (w_ple_key && w_ple_val && w_ple_norm_k && w_ple_norm_q && w_ple_norm_c && w_ple_conv && ple_cs) {
                ple_emb_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, static_cast<int64_t>(ple_emb.size()));
                ggml_set_input(ple_emb_t);

                ggml_tensor* key = ggml_mul_mat(ctx.get(), w_ple_key, ple_emb_t);
                ggml_tensor* val = ggml_mul_mat(ctx.get(), w_ple_val, ple_emb_t);

                auto grouped_ple_norm = [&](ggml_tensor* t_flat, ggml_tensor* w_flat) {
                    ggml_tensor* t2 = ggml_reshape_2d(ctx.get(), t_flat, n_embd, hc_count);
                    ggml_tensor* w2 = ggml_reshape_2d(ctx.get(), w_flat, n_embd, hc_count);
                    return ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), t2, eps), w2);
                };

                ggml_tensor* key_n = grouped_ple_norm(key, w_ple_norm_k);
                ggml_tensor* qry_n = grouped_ple_norm(h_in, w_ple_norm_q);

                // Per-stream dot product -> signed sqrt -> sigmoid gate
                ggml_tensor* s    = ggml_scale(ctx.get(), ggml_sum_rows(ctx.get(), ggml_mul(ctx.get(), key_n, qry_n)),
                                               1.0f / std::sqrt(static_cast<float>(n_embd)));
                ggml_tensor* mag  = ggml_sqrt(ctx.get(), ggml_clamp(ctx.get(), ggml_abs(ctx.get(), s), 1e-6f, INFINITY));
                ggml_tensor* gate = ggml_sigmoid(ctx.get(), ggml_mul(ctx.get(), ggml_sgn(ctx.get(), s), mag));

                ggml_tensor* v_2d  = ggml_repeat(ctx.get(), ggml_reshape_2d(ctx.get(), val, n_embd, 1), key_n);
                ggml_tensor* gated = ggml_mul(ctx.get(), v_2d, gate);
                ggml_tensor* gated_1d = ggml_reshape_1d(ctx.get(), gated, hc_width);

                ggml_tensor* norm_c = ggml_reshape_1d(ctx.get(), grouped_ple_norm(gated_1d, w_ple_norm_c), hc_width);

                // Dilated depthwise causal conv1d (kern = ple_conv_kernel, dil = ple_ngram_size)
                const int64_t kern = hp.ple_conv_kernel;
                const int64_t dil  = hp.ple_ngram_size;
                const int64_t hist = (kern - 1) * dil;

                ggml_tensor* norm_3d = ggml_reshape_3d(ctx.get(), norm_c, 1, hc_width, 1);
                ggml_tensor* padded  = ggml_concat(ctx.get(), ple_cs, norm_3d, 0);  // [hist + 1, hc_width, 1]
                ggml_tensor* new_ple_cs = ggml_view_3d(
                    ctx.get(), padded, hist, hc_width, 1, padded->nb[1], padded->nb[2], sizeof(float));
                ple_conv_write = ggml_cpy(ctx.get(), new_ple_cs, ple_cs);

                // Gather the `kern` dilated taps at offsets 0, dil, 2*dil, ..., (kern-1)*dil
                ggml_tensor* taps = ggml_cont(ctx.get(), ggml_view_3d(
                    ctx.get(), padded, 1, hc_width, 1, padded->nb[1], padded->nb[2], 0));
                for (int64_t k = 1; k < kern; ++k) {
                    ggml_tensor* tk = ggml_cont(ctx.get(), ggml_view_3d(
                        ctx.get(), padded, 1, hc_width, 1, padded->nb[1], padded->nb[2],
                        static_cast<size_t>(k * dil) * sizeof(float)));
                    taps = ggml_concat(ctx.get(), taps, tk, 0);
                }
                ggml_tensor* taps_2d = ggml_reshape_2d(ctx.get(), taps, kern, hc_width);
                ggml_tensor* w_f32   = (w_ple_conv->type == GGML_TYPE_F32)
                                           ? w_ple_conv
                                           : ggml_cast(ctx.get(), w_ple_conv, GGML_TYPE_F32);
                ggml_tensor* conv_out = ggml_silu(
                    ctx.get(), ggml_reshape_1d(ctx.get(), ggml_sum_rows(ctx.get(), ggml_mul(ctx.get(), taps_2d, w_f32)), hc_width));
                h_cur = ggml_add(ctx.get(), h_in, ggml_add(ctx.get(), gated_1d, conv_out));
            }
        }

        ggml_tensor* pos_t = nullptr;
        if (!plan.is_recurrent) {
            pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            ggml_set_input(pos_t);
        }

        const HcPreOut hc_attn = build_hc_pre(ctx.get(), h_cur, hc_attn_norm, hc_attn_di, hc_attn_up);

        ggml_tensor* sub_out    = nullptr;
        ggml_tensor* conv_write = nullptr;
        ggml_tensor* ssm_write  = nullptr;
        ggml_tensor* k_write    = nullptr;
        ggml_tensor* v_write    = nullptr;

        if (plan.is_recurrent) {
            const int64_t s_k    = hp.ssm_state_size;
            const int64_t s_v    = hp.ssm_state_size;
            const int64_t h_k    = hp.ssm_group_count;
            const int64_t h_v    = hp.ssm_time_step_rank;
            const int64_t d_conv = hp.ssm_conv_kernel;
            const int64_t q_dim  = s_k * h_k;
            const int64_t k_dim  = s_k * h_k;
            const int64_t v_dim  = s_v * h_v;
            const int64_t conv_ch = q_dim + k_dim + v_dim;

            ggml_tensor* w_qkv_gate = weights.get(prefix + "attn_qkv_gate.weight");
            ggml_tensor* w_conv     = weights.get(prefix + "ssm_conv1d.weight");
            ggml_tensor* w_ba       = weights.get(prefix + "ssm_beta_alpha.weight");
            ggml_tensor* w_a        = weights.get(prefix + "ssm_a");
            ggml_tensor* w_dt_bias  = weights.get(prefix + "ssm_dt.bias");
            ggml_tensor* w_ssm_norm = weights.get(prefix + "ssm_norm.weight");
            ggml_tensor* w_ssm_out  = weights.get(prefix + "ssm_out.weight");

            ggml_tensor* conv_state = recurrent_state_.conv_state(layer_idx);
            ggml_tensor* ssm_state  = recurrent_state_.ssm_state(layer_idx);

            ggml_tensor* qkv_z = ggml_mul_mat(ctx.get(), w_qkv_gate, hc_attn.x_in);
            ggml_tensor* qkv   = ggml_cont(ctx.get(), ggml_view_1d(ctx.get(), qkv_z, conv_ch, 0));
            ggml_tensor* z_gate = ggml_cont(ctx.get(), ggml_view_1d(
                ctx.get(), qkv_z, v_dim, static_cast<size_t>(conv_ch) * sizeof(float)));

            ggml_tensor* qkv_3d = ggml_reshape_3d(ctx.get(), qkv, 1, conv_ch, 1);
            ggml_tensor* sx     = ggml_concat(ctx.get(), conv_state, qkv_3d, 0);

            ggml_tensor* new_conv_view = ggml_view_3d(
                ctx.get(), sx, d_conv - 1, conv_ch, 1, sx->nb[1], sx->nb[2], sizeof(float));
            conv_write = ggml_cpy(ctx.get(), new_conv_view, conv_state);

            ggml_tensor* conv_out = ggml_silu(
                ctx.get(), ggml_reshape_1d(ctx.get(), ggml_ssm_conv(ctx.get(), sx, w_conv), conv_ch));

            ggml_tensor* q_flat = ggml_cont(ctx.get(), ggml_view_1d(ctx.get(), conv_out, q_dim, 0));
            ggml_tensor* k_flat = ggml_cont(ctx.get(), ggml_view_1d(
                ctx.get(), conv_out, k_dim, static_cast<size_t>(q_dim) * sizeof(float)));
            ggml_tensor* v_flat = ggml_cont(ctx.get(), ggml_view_1d(
                ctx.get(), conv_out, v_dim, static_cast<size_t>(q_dim + k_dim) * sizeof(float)));

            ggml_tensor* q_4d = ggml_l2_norm(ctx.get(), ggml_reshape_4d(ctx.get(), q_flat, s_k, h_k, 1, 1), eps);
            ggml_tensor* k_4d = ggml_l2_norm(ctx.get(), ggml_reshape_4d(ctx.get(), k_flat, s_k, h_k, 1, 1), eps);
            ggml_tensor* v_4d = ggml_reshape_4d(ctx.get(), v_flat, s_v, h_v, 1, 1);

            ggml_tensor* ba = ggml_mul_mat(ctx.get(), w_ba, hc_attn.x_in);
            ggml_tensor* beta_1d = ggml_sigmoid(
                ctx.get(), ggml_cont(ctx.get(), ggml_view_1d(ctx.get(), ba, h_v, 0)));
            ggml_tensor* alpha_1d = ggml_cont(
                ctx.get(), ggml_view_1d(ctx.get(), ba, h_v, static_cast<size_t>(h_v) * sizeof(float)));
            ggml_tensor* g_1d = ggml_mul(
                ctx.get(),
                w_a,
                ggml_softplus(ctx.get(), ggml_add(ctx.get(), alpha_1d, w_dt_bias)));

            ggml_tensor* g_4d    = ggml_reshape_4d(ctx.get(), g_1d, 1, h_v, 1, 1);
            ggml_tensor* beta_4d = ggml_reshape_4d(ctx.get(), beta_1d, 1, h_v, 1, 1);

            ggml_tensor* gdn = ggml_gated_delta_net_ext(
                ctx.get(), q_4d, k_4d, v_4d, g_4d, beta_4d, ssm_state,
                nullptr, nullptr, nullptr, nullptr, false);

            ggml_tensor* y_2d = ggml_cont(
                ctx.get(), ggml_view_2d(ctx.get(), gdn, s_v, h_v, static_cast<size_t>(s_v) * sizeof(float), 0));
            ggml_tensor* new_ssm_view = ggml_view_4d(
                ctx.get(), gdn, s_v, s_v, h_v, 1,
                static_cast<size_t>(s_v) * sizeof(float),
                static_cast<size_t>(s_v * s_v) * sizeof(float),
                static_cast<size_t>(s_v * s_v * h_v) * sizeof(float),
                static_cast<size_t>(v_dim) * sizeof(float));
            ssm_write = ggml_cpy(ctx.get(), new_ssm_view, ssm_state);

            ggml_tensor* y_norm  = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), y_2d, eps), w_ssm_norm);
            // qwen4exp Gated-DeltaNet uses sigmoid output gate (unlike Qwen3.5's SiLU)
            ggml_tensor* y_gated = ggml_mul(
                ctx.get(), ggml_reshape_1d(ctx.get(), y_norm, v_dim), ggml_sigmoid(ctx.get(), z_gate));
            sub_out = ggml_mul_mat(ctx.get(), w_ssm_out, y_gated);
        } else {
            const AttentionResult attn = build_gqa_attention(
                ctx.get(), compute_backend_.get(), hp, weights, prefix, hc_attn.x_in, pos_t, pos,
                kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_, flash_attn_active_);
            sub_out = attn.attn_out;
            k_write = attn.k_write;
            v_write = attn.v_write;
        }

        ggml_tensor* h_mid = build_hc_post(ctx.get(), hc_attn.h_mixed, sub_out, hc_attn.inj);
        const HcPreOut hc_ffn = build_hc_pre(ctx.get(), h_mid, hc_ffn_norm, hc_ffn_di, hc_ffn_up);

        ggml_set_output(hc_ffn.h_mixed);
        ggml_set_output(hc_ffn.x_in);
        ggml_set_output(hc_ffn.inj);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        if (ple_conv_write) ggml_build_forward_expand(gf, ple_conv_write);
        if (conv_write)     ggml_build_forward_expand(gf, conv_write);
        if (ssm_write)      ggml_build_forward_expand(gf, ssm_write);
        if (k_write)        ggml_build_forward_expand(gf, k_write);
        if (v_write)        ggml_build_forward_expand(gf, v_write);
        ggml_build_forward_expand(gf, hc_ffn.h_mixed);
        ggml_build_forward_expand(gf, hc_ffn.x_in);
        ggml_build_forward_expand(gf, hc_ffn.inj);

        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_qwen4exp_layer(attn): ggml_gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(h_in, hidden.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        if (ple_emb_t) {
            ggml_backend_tensor_set(ple_emb_t, ple_emb.data(), 0, ple_emb.size() * sizeof(float));
        }
        if (pos_t) {
            ggml_backend_tensor_set(pos_t, &pos, 0, sizeof(pos));
        }
        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_qwen4exp_layer(attn): ggml_backend_graph_compute failed");
        }

        ggml_backend_tensor_get(hc_ffn.h_mixed, h_ffn_mixed_buf.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        ggml_backend_tensor_get(hc_ffn.x_in, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        ggml_backend_tensor_get(hc_ffn.inj, ffn_inj_buf.data(), 0, static_cast<size_t>(hc_count) * sizeof(float));
    }
    if (!plan.is_recurrent) {
        kv_cache_.commit_layer_kv(kv_layer, pos);
    }

    // Step 2: Evaluate resident MoE router
    const ExpertSelection sel = evaluate_moe_router(
        compute_backend_.get(), graph_allocr_.get(), router_w, ffn_in_buf, plan.moe.n_experts_used);
    const auto gpu_attn_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_attn_t0, gpu_attn_t1);

    // Step 3: Resolve active top-k experts via 3-tier hierarchy (VRAM -> Pinned RAM -> Disk io_uring)
    LayerPlan dma_plan;
    dma_plan.layer_idx = layer_idx;
    std::vector<ReadvRequest> readv_reqs;
    std::vector<const void*> dma_src_ptrs;
    std::vector<const ExpertTierCache::VramExpert*> vram_hits(sel.expert_ids.size(), nullptr);
    std::vector<const ExpertTierCache::RamExpert*>  ram_hits(sel.expert_ids.size(), nullptr);
    const bool cpu_backend = ggml_backend_is_cpu(compute_backend_.get());
    const bool hybrid_cpu_ram_n1 = !cpu_backend && is_cuda_ && cpu_fallback_backend_ != nullptr &&
                                   mmap_file_.valid() && plan.moe.gate_exps.n_dims == 3 &&
                                   plan.moe.up_exps.n_dims == 3 && plan.moe.down_exps.n_dims == 3;

    size_t host_cursor = 0;
    size_t nvme_bytes_read = 0;
    uint8_t* moe_host_base = moe_host_buf_.data();
    const bool stage_mmap_pinned = expert_cache_.ram_mapped() && moe_host_buf_.is_pinned();

    auto append_disk_slice = [&](const TensorLocation& packed, int eid, const std::string& sname) {
        TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
        if (host_cursor + slice.aligned_size > moe_host_buf_.capacity()) {
            throw std::runtime_error("execute_qwen4exp_layer: moe_host_buf_ capacity exceeded");
        }
        ReadvRequest r;
        r.aligned_offset = slice.aligned_offset;
        r.iovs.push_back(iovec{moe_host_base + host_cursor, slice.aligned_size});
        readv_reqs.push_back(std::move(r));
        dma_src_ptrs.push_back(moe_host_base + host_cursor + slice.head_pad);
        host_cursor += slice.aligned_size;
        nvme_bytes_read += slice.aligned_size;
        dma_plan.tensors.push_back(std::move(slice));
    };

    auto append_ram_slice = [&](const TensorLocation& packed, int eid, const std::string& sname, const uint8_t* ram_ptr) {
        TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
        if (stage_mmap_pinned && host_cursor + align_up_size(slice.raw_size, kDirectIoBlockSize) <= moe_host_buf_.capacity()) {
            uint8_t* staged = moe_host_base + host_cursor;
            std::memcpy(staged, ram_ptr, slice.raw_size);
            dma_src_ptrs.push_back(staged);
            host_cursor += align_up_size(slice.raw_size, kDirectIoBlockSize);
        } else {
            dma_src_ptrs.push_back(ram_ptr);
        }
        dma_plan.tensors.push_back(std::move(slice));
    };

    for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
        const int eid = sel.expert_ids[k];
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < expert_freq_.size() &&
            eid >= 0 && static_cast<size_t>(eid) < expert_freq_[static_cast<size_t>(layer_idx)].size) {
            expert_freq_[static_cast<size_t>(layer_idx)].counts[static_cast<size_t>(eid)].fetch_add(1, std::memory_order_relaxed);
        }
        if (const auto* ve = expert_cache_.find_vram(layer_idx, eid)) {
            vram_hits[k] = ve;
            ++telemetry.expert_vram_hits;
        } else if (const auto* re = expert_cache_.find_ram(layer_idx, eid)) {
            if (cpu_backend || hybrid_cpu_ram_n1) {
                ram_hits[k] = re;
            } else {
                const std::string ep = "exp." + std::to_string(eid) + ".";
                append_ram_slice(plan.moe.gate_exps, eid, ep + "gate", re->gate);
                append_ram_slice(plan.moe.up_exps,   eid, ep + "up",   re->up);
                append_ram_slice(plan.moe.down_exps, eid, ep + "down", re->down);
            }
            ++telemetry.expert_ram_hits;
        } else {
            const std::string ep = "exp." + std::to_string(eid) + ".";
            append_disk_slice(plan.moe.gate_exps, eid, ep + "gate");
            append_disk_slice(plan.moe.up_exps,   eid, ep + "up");
            append_disk_slice(plan.moe.down_exps, eid, ep + "down");
            ++telemetry.expert_disk_misses;
        }
    }

    if (!readv_reqs.empty()) {
        const auto io_t0 = Clock::now();
        reader_.readv_batch(readv_reqs);
        const auto io_t1 = Clock::now();
        telemetry.nvme_read_ms += elapsed_ms(io_t0, io_t1);
        telemetry.bytes_read_nvme += nvme_bytes_read;
    }

    // Step 4: Upload RAM-hit + Disk-miss experts to moe_vram_buf_
    if (!dma_plan.tensors.empty()) {
        moe_vram_buf_.wait_compute_done(0);
        moe_vram_buf_.bind_layer(0, dma_plan);
        const auto dma_t0 = Clock::now();
        ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
        moe_vram_buf_.upload_slot_async_ptrs(0, xfer, dma_plan, dma_src_ptrs);
        const auto dma_t1 = Clock::now();
        telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
        for (const auto& t : dma_plan.tensors) {
            telemetry.bytes_transferred_pcie += t.raw_size;
        }
        moe_vram_buf_.wait_dma_done(0, compute_backend_.get());
    }

    // Step 5: Weighted SwiGLU over routed experts + resident shared expert + HC post injection
    const auto gpu_moe_t0 = Clock::now();
    {
        const size_t ctx_size = ggml_tensor_overhead() * (64 + sel.expert_ids.size() * 12) + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_init failed");
        }

        ggml_tensor* h_mix_t  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_width);
        ggml_tensor* ffn_in_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_tensor* inj_t    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_count);
        ggml_set_input(h_mix_t);
        ggml_set_input(ffn_in_t);
        ggml_set_input(inj_t);

        ggml_tensor* moe_sum = nullptr;
        bool all_ram_hits = cpu_backend && mmap_file_.valid() && !sel.expert_ids.empty() &&
                            plan.moe.gate_exps.n_dims == 3 && plan.moe.up_exps.n_dims == 3 &&
                            plan.moe.down_exps.n_dims == 3;
        if (all_ram_hits) {
            for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
                if (ram_hits[k] == nullptr) {
                    all_ram_hits = false;
                    break;
                }
            }
        }

        for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
            ggml_tensor* w_gate = nullptr;
            ggml_tensor* w_up   = nullptr;
            ggml_tensor* w_down = nullptr;
            if (vram_hits[k] != nullptr) {
                w_gate = vram_hits[k]->gate;
                w_up   = vram_hits[k]->up;
                w_down = vram_hits[k]->down;
            } else if (hybrid_cpu_ram_n1 && ram_hits[k] != nullptr) {
                continue;
            } else if (ram_hits[k] != nullptr) {
                auto make_ram_t = [&](const TensorLocation& packed, const char* sname, const uint8_t* ptr) {
                    const TensorLocation loc = plan.moe.slice_for_expert(packed, sel.expert_ids[k], sname);
                    ggml_tensor* t = ggml_new_tensor(ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                    t->data = const_cast<uint8_t*>(ptr);
                    return t;
                };
                w_gate = make_ram_t(plan.moe.gate_exps, "gate", ram_hits[k]->gate);
                w_up   = make_ram_t(plan.moe.up_exps,   "up",   ram_hits[k]->up);
                w_down = make_ram_t(plan.moe.down_exps, "down", ram_hits[k]->down);
            } else {
                const int eid = sel.expert_ids[k];
                const std::string ep = "exp." + std::to_string(eid) + ".";
                w_gate = moe_vram_buf_.get_tensor(0, ep + "gate");
                w_up   = moe_vram_buf_.get_tensor(0, ep + "up");
                w_down = moe_vram_buf_.get_tensor(0, ep + "down");
            }

            ggml_tensor* gate    = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, ffn_in_t));
            ggml_tensor* up      = ggml_mul_mat(ctx.get(), w_up, ffn_in_t);
            ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), gate, up));
            ggml_tensor* scaled  = ggml_scale(ctx.get(), exp_out, sel.weights[k]);
            moe_sum = (moe_sum == nullptr) ? scaled : ggml_add(ctx.get(), moe_sum, scaled);
        }

        // Optional resident shared expert (with optional sigmoid gate)
        ggml_tensor* sh_gate = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_shexp.weight");
        ggml_tensor* sh_up   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_shexp.weight");
        ggml_tensor* sh_down = find_resident_or_null(resident_tensors_, prefix + "ffn_down_shexp.weight");
        ggml_tensor* sh_inp  = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp_shexp.weight");
        if (sh_gate && sh_up && sh_down) {
            ggml_tensor* sg     = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), sh_gate, ffn_in_t));
            ggml_tensor* su     = ggml_mul_mat(ctx.get(), sh_up, ffn_in_t);
            ggml_tensor* sh_out = ggml_mul_mat(ctx.get(), sh_down, ggml_mul(ctx.get(), sg, su));
            if (sh_inp) {
                ggml_tensor* sh_w     = ggml_reshape_2d(ctx.get(), sh_inp, n_embd, 1);
                ggml_tensor* sh_scale = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), sh_w, ffn_in_t));
                sh_out = ggml_mul(ctx.get(), sh_out, sh_scale);
            }
            moe_sum = (moe_sum == nullptr) ? sh_out : ggml_add(ctx.get(), moe_sum, sh_out);
        }

        ggml_tensor* out = (moe_sum != nullptr) ? build_hc_post(ctx.get(), h_mix_t, moe_sum, inj_t) : h_mix_t;
        ggml_set_output(out);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);

        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(h_mix_t, h_ffn_mixed_buf.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        ggml_backend_tensor_set(ffn_in_t, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        ggml_backend_tensor_set(inj_t, ffn_inj_buf.data(), 0, static_cast<size_t>(hc_count) * sizeof(float));
        if (hybrid_cpu_ram_n1) {
            if (ggml_backend_graph_compute_async(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_backend_graph_compute_async failed");
            }
        } else {
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_backend_graph_compute failed");
            }
            ggml_backend_tensor_get(out, hidden.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        }

        if (hybrid_cpu_ram_n1) {
            std::vector<int32_t> cpu_ids;
            std::vector<float>   cpu_ws;
            for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
                if (ram_hits[k] != nullptr) {
                    cpu_ids.push_back(sel.expert_ids[k]);
                    cpu_ws.push_back(sel.weights[k]);
                }
            }
            std::vector<float> cpu_out;
            if (!cpu_ids.empty()) {
                const auto cpu_t0 = Clock::now();
                const int64_t n_cpu_exps = static_cast<int64_t>(cpu_ids.size());
                const size_t cpu_ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
                ggml_context_ptr cpu_ctx(ggml_init({cpu_ctx_size, nullptr, true}));
                if (!cpu_ctx) {
                    throw std::runtime_error("execute_qwen4exp_layer(hybrid-cpu-n1): ggml_init failed");
                }
                auto make_3d_mmap = [&](const TensorLocation& loc) {
                    ggml_tensor* t = ggml_new_tensor(cpu_ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                    t->data = const_cast<uint8_t*>(mmap_file_.data() + loc.raw_file_offset);
                    return t;
                };
                ggml_tensor* w_gate_3d = make_3d_mmap(plan.moe.gate_exps);
                ggml_tensor* w_up_3d   = make_3d_mmap(plan.moe.up_exps);
                ggml_tensor* w_down_3d = make_3d_mmap(plan.moe.down_exps);

                ggml_tensor* ffn_in_3d = ggml_new_tensor_3d(cpu_ctx.get(), GGML_TYPE_F32, n_embd, 1, 1);
                ggml_tensor* ids_t     = ggml_new_tensor_2d(cpu_ctx.get(), GGML_TYPE_I32, n_cpu_exps, 1);
                ggml_tensor* w_t       = ggml_new_tensor_3d(cpu_ctx.get(), GGML_TYPE_F32, 1, n_cpu_exps, 1);
                ggml_set_input(ffn_in_3d);
                ggml_set_input(ids_t);
                ggml_set_input(w_t);

                ggml_tensor* g_out    = ggml_mul_mat_id(cpu_ctx.get(), w_gate_3d, ffn_in_3d, ids_t);
                ggml_tensor* u_out    = ggml_mul_mat_id(cpu_ctx.get(), w_up_3d, ffn_in_3d, ids_t);
                ggml_tensor* act      = ggml_mul(cpu_ctx.get(), ggml_silu(cpu_ctx.get(), g_out), u_out);
                ggml_tensor* exp_out  = ggml_mul_mat_id(cpu_ctx.get(), w_down_3d, act, ids_t);
                ggml_tensor* weighted = ggml_mul(cpu_ctx.get(), exp_out, w_t);
                ggml_tensor* cpu_sum  = nullptr;
                for (int64_t k = 0; k < n_cpu_exps; ++k) {
                    ggml_tensor* slice = ggml_view_1d(cpu_ctx.get(), weighted, n_embd,
                                                      static_cast<size_t>(k) * weighted->nb[1]);
                    cpu_sum = (cpu_sum == nullptr) ? slice : ggml_add(cpu_ctx.get(), cpu_sum, slice);
                }
                if (cpu_sum->view_src != nullptr) {
                    cpu_sum = ggml_cont(cpu_ctx.get(), cpu_sum);
                }
                ggml_set_output(cpu_sum);

                ggml_cgraph* cpu_gf = ggml_new_graph(cpu_ctx.get());
                ggml_build_forward_expand(cpu_gf, cpu_sum);
                if (!ggml_gallocr_reserve(cpu_graph_allocr_.get(), cpu_gf) ||
                    !ggml_gallocr_alloc_graph(cpu_graph_allocr_.get(), cpu_gf)) {
                    throw std::runtime_error("execute_qwen4exp_layer(hybrid-cpu-n1): ggml_gallocr_alloc_graph failed");
                }
                ggml_backend_tensor_set(ffn_in_3d, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
                ggml_backend_tensor_set(ids_t, cpu_ids.data(), 0, cpu_ids.size() * sizeof(int32_t));
                ggml_backend_tensor_set(w_t, cpu_ws.data(), 0, cpu_ws.size() * sizeof(float));
                if (ggml_backend_graph_compute(cpu_fallback_backend_.get(), cpu_gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("execute_qwen4exp_layer(hybrid-cpu-n1): ggml_backend_graph_compute failed");
                }
                cpu_out.resize(static_cast<size_t>(n_embd));
                ggml_backend_tensor_get(cpu_sum, cpu_out.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
                telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
            }
            ggml_backend_synchronize(compute_backend_.get());
            ggml_backend_tensor_get(out, hidden.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
            if (!cpu_out.empty()) {
                for (int64_t c = 0; c < hc_count; ++c) {
                    const float w_inj = 2.0f / (1.0f + std::exp(-ffn_inj_buf[static_cast<size_t>(c)]));
                    float* dst = hidden.data() + static_cast<size_t>(c * n_embd);
                    for (int64_t j = 0; j < n_embd; ++j) {
                        dst[j] += cpu_out[static_cast<size_t>(j)] * w_inj;
                    }
                }
            }
        }
    }
    const auto gpu_moe_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_moe_t0, gpu_moe_t1);

    if (!dma_plan.tensors.empty()) {
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    telemetry.experts_loaded  += sel.expert_ids.size();
    telemetry.experts_skipped += static_cast<size_t>(plan.moe.n_experts) - sel.expert_ids.size();
}

void DoubleBufferedPipeline::execute_qwen4exp_layer_batch(int layer_idx,
                                                          int32_t start_pos,
                                                          size_t vram_slot,
                                                          bool pinned,
                                                          const std::vector<std::vector<float>>& ple_embs,
                                                          std::vector<std::vector<float>>& hiddens,
                                                          TelemetryReport& telemetry) {
    const size_t B = hiddens.size();
    if (B == 0) {
        return;
    }
    if (B == 1) {
        execute_qwen4exp_layer(layer_idx, start_pos, vram_slot, pinned, ple_embs[0], hiddens[0], telemetry);
        return;
    }

    const LayerPlan& plan = index_.layers().at(static_cast<size_t>(layer_idx));
    const auto& hp = index_.hparams();
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const LayerTensorView weights{vram_cache_, vram_ring_, layer_idx, vram_slot, pinned};

    const int64_t n_embd      = hp.n_embd;
    const int64_t hc_count    = std::max<int64_t>(1, hp.hc_count);
    const int64_t hc_width    = n_embd * hc_count;
    const int64_t hc_low_rank = std::max(1, hp.hc_low_rank);
    const float eps           = hp.rms_norm_eps;

    ggml_tensor* hc_attn_norm = weights.get(prefix + "hc_attn_norm.weight");
    ggml_tensor* hc_attn_di   = weights.get(prefix + "hc_attn_down_inject.weight");
    ggml_tensor* hc_attn_up   = weights.get(prefix + "hc_attn_up.weight");
    ggml_tensor* hc_ffn_norm  = weights.get(prefix + "hc_ffn_norm.weight");
    ggml_tensor* hc_ffn_di    = weights.get(prefix + "hc_ffn_down_inject.weight");
    ggml_tensor* hc_ffn_up    = weights.get(prefix + "hc_ffn_up.weight");
    ggml_tensor* router_w     = find_resident(resident_tensors_, prefix + "ffn_gate_inp.weight");

    struct HcPreOut {
        ggml_tensor* h_mixed = nullptr;
        ggml_tensor* x_in    = nullptr;
        ggml_tensor* inj     = nullptr;
    };

    auto build_hc_pre = [&](ggml_context* ctx,
                            ggml_tensor* h_state,
                            ggml_tensor* w_norm,
                            ggml_tensor* w_di,
                            ggml_tensor* w_up) -> HcPreOut {
        ggml_tensor* h_2d   = ggml_reshape_2d(ctx, h_state, n_embd, hc_count);
        ggml_tensor* h_rms  = ggml_reshape_1d(ctx, ggml_rms_norm(ctx, h_2d, eps), hc_width);
        ggml_tensor* h_norm = ggml_mul(ctx, h_rms, w_norm);

        ggml_tensor* proj   = ggml_scale(ctx, ggml_mul_mat(ctx, w_di, h_norm), 1.0f / static_cast<float>(hc_count));
        ggml_tensor* down   = ggml_cont(ctx, ggml_view_1d(ctx, proj, hc_low_rank, 0));
        ggml_tensor* inj    = ggml_cont(ctx, ggml_view_1d(
            ctx, proj, hc_count, static_cast<size_t>(hc_low_rank) * sizeof(float)));

        ggml_tensor* gate   = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_up, ggml_silu(ctx, down)));
        ggml_tensor* gated  = ggml_mul(ctx, gate, h_norm);

        ggml_tensor* x_sum = ggml_view_1d(ctx, gated, n_embd, 0);
        for (int64_t c = 1; c < hc_count; ++c) {
            ggml_tensor* sc = ggml_view_1d(ctx, gated, n_embd, static_cast<size_t>(c * n_embd) * sizeof(float));
            x_sum = ggml_add(ctx, x_sum, sc);
        }
        ggml_tensor* x_mean = (hc_count > 1)
                                  ? ggml_scale(ctx, x_sum, 1.0f / static_cast<float>(hc_count))
                                  : x_sum;
        return HcPreOut{h_state, x_mean, inj};
    };

    auto build_hc_post = [&](ggml_context* ctx,
                             ggml_tensor* h_res,
                             ggml_tensor* sub_out,
                             ggml_tensor* inj) -> ggml_tensor* {
        ggml_tensor* h_2d  = ggml_reshape_2d(ctx, h_res, n_embd, hc_count);
        ggml_tensor* y_2d  = ggml_reshape_2d(ctx, sub_out, n_embd, 1);
        ggml_tensor* w_2d  = ggml_reshape_2d(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f), 1, hc_count);
        ggml_tensor* y_rep = ggml_repeat(ctx, y_2d, h_2d);
        ggml_tensor* delta = ggml_mul(ctx, y_rep, w_2d);
        return ggml_reshape_1d(ctx, ggml_add(ctx, h_2d, delta), hc_width);
    };

    std::vector<std::vector<float>> h_ffn_mixed_bufs(B, std::vector<float>(static_cast<size_t>(hc_width)));
    std::vector<std::vector<float>> ffn_in_bufs(B, std::vector<float>(static_cast<size_t>(n_embd)));
    std::vector<std::vector<float>> ffn_inj_bufs(B, std::vector<float>(static_cast<size_t>(hc_count)));
    std::vector<ExpertSelection> sels(B);

    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));

    // Step 1: PLE + Gated-DeltaNet/GQA + Hyper-Connections + MoE router for each token b in 0..B-1
    const auto gpu_attn_t0 = Clock::now();
    for (size_t b = 0; b < B; ++b) {
        const int32_t pos = start_pos + static_cast<int32_t>(b);
        if (!plan.is_recurrent) {
            kv_cache_.prepare_layer_kv(kv_layer, pos);
        }

        const size_t ctx_size = ggml_tensor_overhead() * 288 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(attn): ggml_init failed");
        }

        ggml_tensor* h_in = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_width);
        ggml_set_input(h_in);

        ggml_tensor* ple_emb_t      = nullptr;
        ggml_tensor* ple_conv_write = nullptr;
        ggml_tensor* h_cur          = h_in;

        if (plan.is_ple && !ple_embs[b].empty()) {
            ggml_tensor* w_ple_key    = weights.try_get(prefix + "ple_key.weight");
            ggml_tensor* w_ple_val    = weights.try_get(prefix + "ple_value.weight");
            ggml_tensor* w_ple_norm_k = weights.try_get(prefix + "ple_norm_key.weight");
            ggml_tensor* w_ple_norm_q = weights.try_get(prefix + "ple_norm_query.weight");
            ggml_tensor* w_ple_norm_c = weights.try_get(prefix + "ple_norm_conv.weight");
            ggml_tensor* w_ple_conv   = weights.try_get(prefix + "ple_conv1d.weight");
            ggml_tensor* ple_cs       = recurrent_state_.ple_conv_state(layer_idx);
            if (w_ple_key && w_ple_val && w_ple_norm_k && w_ple_norm_q && w_ple_norm_c && w_ple_conv && ple_cs) {
                ple_emb_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, static_cast<int64_t>(ple_embs[b].size()));
                ggml_set_input(ple_emb_t);

                ggml_tensor* key = ggml_mul_mat(ctx.get(), w_ple_key, ple_emb_t);
                ggml_tensor* val = ggml_mul_mat(ctx.get(), w_ple_val, ple_emb_t);

                auto grouped_ple_norm = [&](ggml_tensor* t_flat, ggml_tensor* w_flat) {
                    ggml_tensor* t2 = ggml_reshape_2d(ctx.get(), t_flat, n_embd, hc_count);
                    ggml_tensor* w2 = ggml_reshape_2d(ctx.get(), w_flat, n_embd, hc_count);
                    return ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), t2, eps), w2);
                };

                ggml_tensor* key_n = grouped_ple_norm(key, w_ple_norm_k);
                ggml_tensor* qry_n = grouped_ple_norm(h_in, w_ple_norm_q);

                ggml_tensor* s    = ggml_scale(ctx.get(), ggml_sum_rows(ctx.get(), ggml_mul(ctx.get(), key_n, qry_n)),
                                               1.0f / std::sqrt(static_cast<float>(n_embd)));
                ggml_tensor* mag  = ggml_sqrt(ctx.get(), ggml_clamp(ctx.get(), ggml_abs(ctx.get(), s), 1e-6f, INFINITY));
                ggml_tensor* gate = ggml_sigmoid(ctx.get(), ggml_mul(ctx.get(), ggml_sgn(ctx.get(), s), mag));

                ggml_tensor* v_2d  = ggml_repeat(ctx.get(), ggml_reshape_2d(ctx.get(), val, n_embd, 1), key_n);
                ggml_tensor* gated = ggml_mul(ctx.get(), v_2d, gate);
                ggml_tensor* gated_1d = ggml_reshape_1d(ctx.get(), gated, hc_width);

                ggml_tensor* norm_c = ggml_reshape_1d(ctx.get(), grouped_ple_norm(gated_1d, w_ple_norm_c), hc_width);

                const int64_t kern = hp.ple_conv_kernel;
                const int64_t dil  = hp.ple_ngram_size;
                const int64_t hist = (kern - 1) * dil;

                ggml_tensor* norm_3d = ggml_reshape_3d(ctx.get(), norm_c, 1, hc_width, 1);
                ggml_tensor* padded  = ggml_concat(ctx.get(), ple_cs, norm_3d, 0);
                ggml_tensor* new_ple_cs = ggml_view_3d(
                    ctx.get(), padded, hist, hc_width, 1, padded->nb[1], padded->nb[2], sizeof(float));
                ple_conv_write = ggml_cpy(ctx.get(), new_ple_cs, ple_cs);

                ggml_tensor* taps = ggml_cont(ctx.get(), ggml_view_3d(
                    ctx.get(), padded, 1, hc_width, 1, padded->nb[1], padded->nb[2], 0));
                for (int64_t k = 1; k < kern; ++k) {
                    ggml_tensor* tk = ggml_cont(ctx.get(), ggml_view_3d(
                        ctx.get(), padded, 1, hc_width, 1, padded->nb[1], padded->nb[2],
                        static_cast<size_t>(k * dil) * sizeof(float)));
                    taps = ggml_concat(ctx.get(), taps, tk, 0);
                }
                ggml_tensor* taps_2d = ggml_reshape_2d(ctx.get(), taps, kern, hc_width);
                ggml_tensor* w_f32   = (w_ple_conv->type == GGML_TYPE_F32)
                                           ? w_ple_conv
                                           : ggml_cast(ctx.get(), w_ple_conv, GGML_TYPE_F32);
                ggml_tensor* conv_out = ggml_silu(
                    ctx.get(), ggml_reshape_1d(ctx.get(), ggml_sum_rows(ctx.get(), ggml_mul(ctx.get(), taps_2d, w_f32)), hc_width));
                h_cur = ggml_add(ctx.get(), h_in, ggml_add(ctx.get(), gated_1d, conv_out));
            }
        }

        ggml_tensor* pos_t = nullptr;
        if (!plan.is_recurrent) {
            pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
            ggml_set_input(pos_t);
        }

        const HcPreOut hc_attn = build_hc_pre(ctx.get(), h_cur, hc_attn_norm, hc_attn_di, hc_attn_up);

        ggml_tensor* sub_out    = nullptr;
        ggml_tensor* conv_write = nullptr;
        ggml_tensor* ssm_write  = nullptr;
        ggml_tensor* k_write    = nullptr;
        ggml_tensor* v_write    = nullptr;

        if (plan.is_recurrent) {
            const int64_t s_k    = hp.ssm_state_size;
            const int64_t s_v    = hp.ssm_state_size;
            const int64_t h_k    = hp.ssm_group_count;
            const int64_t h_v    = hp.ssm_time_step_rank;
            const int64_t d_conv = hp.ssm_conv_kernel;
            const int64_t q_dim  = s_k * h_k;
            const int64_t k_dim  = s_k * h_k;
            const int64_t v_dim  = s_v * h_v;
            const int64_t conv_ch = q_dim + k_dim + v_dim;

            ggml_tensor* w_qkv_gate = weights.get(prefix + "attn_qkv_gate.weight");
            ggml_tensor* w_conv     = weights.get(prefix + "ssm_conv1d.weight");
            ggml_tensor* w_ba       = weights.get(prefix + "ssm_beta_alpha.weight");
            ggml_tensor* w_a        = weights.get(prefix + "ssm_a");
            ggml_tensor* w_dt_bias  = weights.get(prefix + "ssm_dt.bias");
            ggml_tensor* w_ssm_norm = weights.get(prefix + "ssm_norm.weight");
            ggml_tensor* w_ssm_out  = weights.get(prefix + "ssm_out.weight");

            ggml_tensor* conv_state = recurrent_state_.conv_state(layer_idx);
            ggml_tensor* ssm_state  = recurrent_state_.ssm_state(layer_idx);

            ggml_tensor* qkv_z = ggml_mul_mat(ctx.get(), w_qkv_gate, hc_attn.x_in);
            ggml_tensor* qkv   = ggml_cont(ctx.get(), ggml_view_1d(ctx.get(), qkv_z, conv_ch, 0));
            ggml_tensor* z_gate = ggml_cont(ctx.get(), ggml_view_1d(
                ctx.get(), qkv_z, v_dim, static_cast<size_t>(conv_ch) * sizeof(float)));

            ggml_tensor* qkv_3d = ggml_reshape_3d(ctx.get(), qkv, 1, conv_ch, 1);
            ggml_tensor* sx     = ggml_concat(ctx.get(), conv_state, qkv_3d, 0);

            ggml_tensor* new_conv_view = ggml_view_3d(
                ctx.get(), sx, d_conv - 1, conv_ch, 1, sx->nb[1], sx->nb[2], sizeof(float));
            conv_write = ggml_cpy(ctx.get(), new_conv_view, conv_state);

            ggml_tensor* conv_out = ggml_silu(
                ctx.get(), ggml_reshape_1d(ctx.get(), ggml_ssm_conv(ctx.get(), sx, w_conv), conv_ch));

            ggml_tensor* q_flat = ggml_cont(ctx.get(), ggml_view_1d(ctx.get(), conv_out, q_dim, 0));
            ggml_tensor* k_flat = ggml_cont(ctx.get(), ggml_view_1d(
                ctx.get(), conv_out, k_dim, static_cast<size_t>(q_dim) * sizeof(float)));
            ggml_tensor* v_flat = ggml_cont(ctx.get(), ggml_view_1d(
                ctx.get(), conv_out, v_dim, static_cast<size_t>(q_dim + k_dim) * sizeof(float)));

            ggml_tensor* q_4d = ggml_l2_norm(ctx.get(), ggml_reshape_4d(ctx.get(), q_flat, s_k, h_k, 1, 1), eps);
            ggml_tensor* k_4d = ggml_l2_norm(ctx.get(), ggml_reshape_4d(ctx.get(), k_flat, s_k, h_k, 1, 1), eps);
            ggml_tensor* v_4d = ggml_reshape_4d(ctx.get(), v_flat, s_v, h_v, 1, 1);

            ggml_tensor* ba = ggml_mul_mat(ctx.get(), w_ba, hc_attn.x_in);
            ggml_tensor* beta_1d = ggml_sigmoid(
                ctx.get(), ggml_cont(ctx.get(), ggml_view_1d(ctx.get(), ba, h_v, 0)));
            ggml_tensor* alpha_1d = ggml_cont(
                ctx.get(), ggml_view_1d(ctx.get(), ba, h_v, static_cast<size_t>(h_v) * sizeof(float)));
            ggml_tensor* g_1d = ggml_mul(
                ctx.get(),
                w_a,
                ggml_softplus(ctx.get(), ggml_add(ctx.get(), alpha_1d, w_dt_bias)));

            ggml_tensor* g_4d    = ggml_reshape_4d(ctx.get(), g_1d, 1, h_v, 1, 1);
            ggml_tensor* beta_4d = ggml_reshape_4d(ctx.get(), beta_1d, 1, h_v, 1, 1);

            ggml_tensor* gdn = ggml_gated_delta_net_ext(
                ctx.get(), q_4d, k_4d, v_4d, g_4d, beta_4d, ssm_state,
                nullptr, nullptr, nullptr, nullptr, false);

            ggml_tensor* y_2d = ggml_cont(
                ctx.get(), ggml_view_2d(ctx.get(), gdn, s_v, h_v, static_cast<size_t>(s_v) * sizeof(float), 0));
            ggml_tensor* new_ssm_view = ggml_view_4d(
                ctx.get(), gdn, s_v, s_v, h_v, 1,
                static_cast<size_t>(s_v) * sizeof(float),
                static_cast<size_t>(s_v * s_v) * sizeof(float),
                static_cast<size_t>(s_v * s_v * h_v) * sizeof(float),
                static_cast<size_t>(v_dim) * sizeof(float));
            ssm_write = ggml_cpy(ctx.get(), new_ssm_view, ssm_state);

            ggml_tensor* y_norm  = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), y_2d, eps), w_ssm_norm);
            ggml_tensor* y_gated = ggml_mul(
                ctx.get(), ggml_reshape_1d(ctx.get(), y_norm, v_dim), ggml_sigmoid(ctx.get(), z_gate));
            sub_out = ggml_mul_mat(ctx.get(), w_ssm_out, y_gated);
        } else {
            const AttentionResult attn = build_gqa_attention(
                ctx.get(), compute_backend_.get(), hp, weights, prefix, hc_attn.x_in, pos_t, pos,
                kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_, flash_attn_active_);
            sub_out = attn.attn_out;
            k_write = attn.k_write;
            v_write = attn.v_write;
        }

        ggml_tensor* h_mid = build_hc_post(ctx.get(), hc_attn.h_mixed, sub_out, hc_attn.inj);
        const HcPreOut hc_ffn = build_hc_pre(ctx.get(), h_mid, hc_ffn_norm, hc_ffn_di, hc_ffn_up);

        ggml_set_output(hc_ffn.h_mixed);
        ggml_set_output(hc_ffn.x_in);
        ggml_set_output(hc_ffn.inj);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        if (ple_conv_write) ggml_build_forward_expand(gf, ple_conv_write);
        if (conv_write)     ggml_build_forward_expand(gf, conv_write);
        if (ssm_write)      ggml_build_forward_expand(gf, ssm_write);
        if (k_write)        ggml_build_forward_expand(gf, k_write);
        if (v_write)        ggml_build_forward_expand(gf, v_write);
        ggml_build_forward_expand(gf, hc_ffn.h_mixed);
        ggml_build_forward_expand(gf, hc_ffn.x_in);
        ggml_build_forward_expand(gf, hc_ffn.inj);

        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(attn): ggml_gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(h_in, hiddens[b].data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        if (ple_emb_t) {
            ggml_backend_tensor_set(ple_emb_t, ple_embs[b].data(), 0, ple_embs[b].size() * sizeof(float));
        }
        if (pos_t) {
            ggml_backend_tensor_set(pos_t, &pos, 0, sizeof(pos));
        }
        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(attn): ggml_backend_graph_compute failed");
        }

        ggml_backend_tensor_get(hc_ffn.h_mixed, h_ffn_mixed_bufs[b].data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        ggml_backend_tensor_get(hc_ffn.x_in, ffn_in_bufs[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        ggml_backend_tensor_get(hc_ffn.inj, ffn_inj_bufs[b].data(), 0, static_cast<size_t>(hc_count) * sizeof(float));

        if (!plan.is_recurrent) {
            kv_cache_.commit_layer_kv(kv_layer, pos);
        }

        sels[b] = evaluate_moe_router(
            compute_backend_.get(), graph_allocr_.get(), router_w, ffn_in_bufs[b], plan.moe.n_experts_used);
    }
    telemetry.gpu_compute_ms += elapsed_ms(gpu_attn_t0, Clock::now());

    // Step 2: Union active experts across all B tokens
    std::vector<int> vram_union;
    std::vector<int> ram_union;
    std::vector<int> stream_union;
    std::unordered_map<int, std::vector<std::pair<size_t, float>>> expert_users;

    const bool use_hybrid_cpu_moe =
        ggml_backend_is_cpu(compute_backend_.get()) ||
        (hybrid_prefill_threshold_ > 0 &&
         B >= hybrid_prefill_threshold_ &&
         cpu_fallback_backend_ != nullptr);

    for (size_t b = 0; b < B; ++b) {
        for (size_t k = 0; k < sels[b].expert_ids.size(); ++k) {
            const int eid = sels[b].expert_ids[k];
            if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < expert_freq_.size() &&
                eid >= 0 && static_cast<size_t>(eid) < expert_freq_[static_cast<size_t>(layer_idx)].size) {
                expert_freq_[static_cast<size_t>(layer_idx)].counts[static_cast<size_t>(eid)].fetch_add(1, std::memory_order_relaxed);
            }
            auto& users = expert_users[eid];
            if (users.empty()) {
                if (expert_cache_.find_vram(layer_idx, eid) != nullptr) {
                    vram_union.push_back(eid);
                    ++telemetry.expert_vram_hits;
                } else if (expert_cache_.find_ram(layer_idx, eid) != nullptr) {
                    if (use_hybrid_cpu_moe) {
                        ram_union.push_back(eid);
                    } else {
                        stream_union.push_back(eid);
                    }
                    ++telemetry.expert_ram_hits;
                } else {
                    stream_union.push_back(eid);
                    ++telemetry.expert_disk_misses;
                }
            }
            users.emplace_back(b, sels[b].weights[k]);
        }
    }

    // Predictive mmap prefetch for hot experts of next MoE layer
    if (mmap_file_.valid() && B >= 64 && !ram_union.empty()) {
        const size_t next_l = static_cast<size_t>(layer_idx + 1);
        if (next_l < index_.layers().size() && index_.layers()[next_l].moe.is_moe &&
            next_l < expert_freq_.size() && expert_freq_[next_l].size > 0) {
            const auto& next_moe = index_.layers()[next_l].moe;
            const auto& freqs = expert_freq_[next_l];
            std::vector<std::pair<uint64_t, int>> hot;
            hot.reserve(freqs.size);
            for (size_t e = 0; e < freqs.size; ++e) {
                const uint64_t c = freqs.counts[e].load(std::memory_order_relaxed);
                if (c > 0) hot.emplace_back(c, static_cast<int>(e));
            }
            const size_t top_m = std::min<size_t>(16, hot.size());
            if (top_m > 0) {
                std::partial_sort(hot.begin(), hot.begin() + static_cast<std::ptrdiff_t>(top_m), hot.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (size_t i = 0; i < top_m; ++i) {
                    const int he = hot[i].second;
                    if (const auto* re = expert_cache_.find_ram(static_cast<int>(next_l), he)) {
                        const size_t g_sz = next_moe.gate_exps.raw_size / static_cast<size_t>(next_moe.n_experts);
                        const size_t u_sz = next_moe.up_exps.raw_size / static_cast<size_t>(next_moe.n_experts);
                        const size_t d_sz = next_moe.down_exps.raw_size / static_cast<size_t>(next_moe.n_experts);
                        const uint8_t* mbase = mmap_file_.data();
                        if (re->gate >= mbase) mmap_file_.advise_willneed(static_cast<size_t>(re->gate - mbase), g_sz);
                        if (re->up >= mbase)   mmap_file_.advise_willneed(static_cast<size_t>(re->up - mbase), u_sz);
                        if (re->down >= mbase) mmap_file_.advise_willneed(static_cast<size_t>(re->down - mbase), d_sz);
                    }
                }
            }
        }
    }

    std::vector<std::vector<float>> moe_gpu(B, std::vector<float>(static_cast<size_t>(n_embd), 0.0f));
    std::vector<std::vector<float>> moe_cpu(B, std::vector<float>(static_cast<size_t>(n_embd), 0.0f));

    ggml_tensor* sh_gate = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_shexp.weight");
    ggml_tensor* sh_up   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_shexp.weight");
    ggml_tensor* sh_down = find_resident_or_null(resident_tensors_, prefix + "ffn_down_shexp.weight");
    ggml_tensor* sh_inp  = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp_shexp.weight");

    auto run_gpu_expert_batch = [&](ggml_tensor* w_gate,
                                    ggml_tensor* w_up,
                                    ggml_tensor* w_down,
                                    const std::vector<std::pair<size_t, float>>& users,
                                    std::vector<std::vector<float>>& dst_acc) {
        const size_t U = users.size();
        if (U == 0) return;
        const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) throw std::runtime_error("execute_qwen4exp_layer_batch(gpu-exp): ggml_init failed");

        ggml_tensor* x_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
        ggml_set_input(x_mat);
        ggml_tensor* g = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, x_mat));
        ggml_tensor* u = ggml_mul_mat(ctx.get(), w_up, x_mat);
        ggml_tensor* y = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), g, u));
        ggml_set_output(y);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, y);
        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(gpu-exp): ggml_gallocr_alloc_graph failed");
        }
        std::vector<float> in_buf(U * static_cast<size_t>(n_embd));
        for (size_t u_i = 0; u_i < U; ++u_i) {
            std::memcpy(in_buf.data() + u_i * static_cast<size_t>(n_embd),
                        ffn_in_bufs[users[u_i].first].data(),
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        ggml_backend_tensor_set(x_mat, in_buf.data(), 0, in_buf.size() * sizeof(float));
        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(gpu-exp): ggml_backend_graph_compute failed");
        }
        std::vector<float> out_buf(U * static_cast<size_t>(n_embd));
        ggml_backend_tensor_get(y, out_buf.data(), 0, out_buf.size() * sizeof(float));
        for (size_t u_i = 0; u_i < U; ++u_i) {
            const size_t b = users[u_i].first;
            const float w = users[u_i].second;
            const float* src = out_buf.data() + u_i * static_cast<size_t>(n_embd);
            float* dst = dst_acc[b].data();
            for (int64_t j = 0; j < n_embd; ++j) {
                dst[j] += src[j] * w;
            }
        }
    };

    auto run_gpu_branch = [&]() {
        for (int eid : vram_union) {
            const auto* ve = expert_cache_.find_vram(layer_idx, eid);
            run_gpu_expert_batch(ve->gate, ve->up, ve->down, expert_users[eid], moe_gpu);
        }
        if (sh_gate && sh_up && sh_down) {
            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) throw std::runtime_error("execute_qwen4exp_layer_batch(shexp): ggml_init failed");

            ggml_tensor* x_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(B));
            ggml_set_input(x_mat);
            ggml_tensor* sg = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), sh_gate, x_mat));
            ggml_tensor* su = ggml_mul_mat(ctx.get(), sh_up, x_mat);
            ggml_tensor* sh_out = ggml_mul_mat(ctx.get(), sh_down, ggml_mul(ctx.get(), sg, su));
            if (sh_inp) {
                ggml_tensor* sh_w = ggml_reshape_2d(ctx.get(), sh_inp, n_embd, 1);
                ggml_tensor* sh_scale = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), sh_w, x_mat));
                sh_out = ggml_mul(ctx.get(), sh_out, sh_scale);
            }
            ggml_set_output(sh_out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, sh_out);
            if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(shexp): ggml_gallocr_alloc_graph failed");
            }
            std::vector<float> in_buf(B * static_cast<size_t>(n_embd));
            for (size_t b = 0; b < B; ++b) {
                std::memcpy(in_buf.data() + b * static_cast<size_t>(n_embd),
                            ffn_in_bufs[b].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            ggml_backend_tensor_set(x_mat, in_buf.data(), 0, in_buf.size() * sizeof(float));
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(shexp): ggml_backend_graph_compute failed");
            }
            std::vector<float> out_buf(B * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(sh_out, out_buf.data(), 0, out_buf.size() * sizeof(float));
            for (size_t b = 0; b < B; ++b) {
                const float* src = out_buf.data() + b * static_cast<size_t>(n_embd);
                float* dst = moe_gpu[b].data();
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += src[j];
                }
            }
        }
    };

    const bool can_overlap_gpu_cpu =
        use_hybrid_cpu_moe &&
        cpu_fallback_backend_ != nullptr &&
        !ram_union.empty() &&
        (!vram_union.empty() || (sh_gate && sh_up && sh_down));

    const auto moe_t0 = Clock::now();
    // Run CPU-AVX2 branch in background thread while main thread owns CUDA/Vulkan context for GPU branch!
    auto run_cpu_branch = [&]() {
        if (!use_hybrid_cpu_moe || ram_union.empty()) return;
        ggml_backend_t hybrid_be =
            cpu_fallback_backend_ ? cpu_fallback_backend_.get() : compute_backend_.get();
        ggml_gallocr_t hybrid_allocr =
            cpu_graph_allocr_ ? cpu_graph_allocr_.get() : graph_allocr_.get();

        std::vector<float> batch_in;
        std::vector<float> batch_out;
        for (int eid : ram_union) {
            const auto* re = expert_cache_.find_ram(layer_idx, eid);
            const auto& users = expert_users[eid];
            const size_t U = users.size();
            if (!re || U == 0) continue;

            const TensorLocation g_loc = plan.moe.slice_for_expert(plan.moe.gate_exps, eid, "gate");
            const TensorLocation u_loc = plan.moe.slice_for_expert(plan.moe.up_exps,   eid, "up");
            const TensorLocation d_loc = plan.moe.slice_for_expert(plan.moe.down_exps, eid, "down");

            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) throw std::runtime_error("execute_qwen4exp_layer_batch(hybrid-cpu): ggml_init failed");

            const bool decompress_l3 = (B >= 128 && U >= 8);
            ggml_tensor* w_gate = make_cpu_expert_weight(
                ctx.get(), g_loc, re->gate, decompress_l3, moe_l3_gate_, moe_dequant_row_tmp_);
            ggml_tensor* w_up   = make_cpu_expert_weight(
                ctx.get(), u_loc, re->up,   decompress_l3, moe_l3_up_,   moe_dequant_row_tmp_);
            ggml_tensor* w_down = make_cpu_expert_weight(
                ctx.get(), d_loc, re->down, decompress_l3, moe_l3_down_, moe_dequant_row_tmp_);

            ggml_tensor* x_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
            ggml_set_input(x_mat);
            ggml_tensor* g = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, x_mat));
            ggml_tensor* u = ggml_mul_mat(ctx.get(), w_up, x_mat);
            ggml_tensor* y = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), g, u));
            ggml_set_output(y);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, y);
            if (!ggml_gallocr_reserve(hybrid_allocr, gf) ||
                !ggml_gallocr_alloc_graph(hybrid_allocr, gf)) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(hybrid-cpu): ggml_gallocr_alloc_graph failed");
            }

            batch_in.resize(U * static_cast<size_t>(n_embd));
            for (size_t u_i = 0; u_i < U; ++u_i) {
                std::memcpy(batch_in.data() + u_i * static_cast<size_t>(n_embd),
                            ffn_in_bufs[users[u_i].first].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            ggml_backend_tensor_set(x_mat, batch_in.data(), 0, batch_in.size() * sizeof(float));
            if (ggml_backend_graph_compute(hybrid_be, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(hybrid-cpu): ggml_backend_graph_compute failed");
            }
            batch_out.resize(U * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(y, batch_out.data(), 0, batch_out.size() * sizeof(float));
            for (size_t u_i = 0; u_i < U; ++u_i) {
                const size_t b = users[u_i].first;
                const float w = users[u_i].second;
                const float* src = batch_out.data() + u_i * static_cast<size_t>(n_embd);
                float* dst = moe_cpu[b].data();
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += src[j] * w;
                }
            }
        }
    };

    if (can_overlap_gpu_cpu) {
        std::future<void> cpu_fut = std::async(std::launch::async, run_cpu_branch);
        run_gpu_branch();
        cpu_fut.get();
    } else {
        run_gpu_branch();
        run_cpu_branch();
    }
    telemetry.gpu_compute_ms += elapsed_ms(moe_t0, Clock::now());

    // Stream any remaining non-VRAM / non-hybrid experts in chunks of top_k
    const size_t chunk_max = std::max<size_t>(1, static_cast<size_t>(plan.moe.n_experts_used));
    for (size_t off = 0; off < stream_union.size(); off += chunk_max) {
        const size_t end = std::min(stream_union.size(), off + chunk_max);
        LayerPlan dma_plan;
        dma_plan.layer_idx = layer_idx;
        std::vector<ReadvRequest> readv_reqs;
        std::vector<const void*> dma_src_ptrs;
        size_t host_cursor = 0;
        size_t nvme_bytes_read = 0;
        uint8_t* moe_host_base = moe_host_buf_.data();
        const bool stage_mmap_pinned = expert_cache_.ram_mapped() && moe_host_buf_.is_pinned();

        auto append_disk = [&](const TensorLocation& packed, int eid, const std::string& sname) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
            ReadvRequest r;
            r.aligned_offset = slice.aligned_offset;
            r.iovs.push_back(iovec{moe_host_base + host_cursor, slice.aligned_size});
            readv_reqs.push_back(std::move(r));
            dma_src_ptrs.push_back(moe_host_base + host_cursor + slice.head_pad);
            host_cursor += slice.aligned_size;
            nvme_bytes_read += slice.aligned_size;
            dma_plan.tensors.push_back(std::move(slice));
        };
        auto append_ram = [&](const TensorLocation& packed, int eid, const std::string& sname, const uint8_t* ptr) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
            if (stage_mmap_pinned && host_cursor + align_up_size(slice.raw_size, kDirectIoBlockSize) <= moe_host_buf_.capacity()) {
                uint8_t* staged = moe_host_base + host_cursor;
                std::memcpy(staged, ptr, slice.raw_size);
                dma_src_ptrs.push_back(staged);
                host_cursor += align_up_size(slice.raw_size, kDirectIoBlockSize);
            } else {
                dma_src_ptrs.push_back(ptr);
            }
            dma_plan.tensors.push_back(std::move(slice));
        };

        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            if (const auto* re = expert_cache_.find_ram(layer_idx, eid)) {
                append_ram(plan.moe.gate_exps, eid, ep + "gate", re->gate);
                append_ram(plan.moe.up_exps,   eid, ep + "up",   re->up);
                append_ram(plan.moe.down_exps, eid, ep + "down", re->down);
            } else {
                append_disk(plan.moe.gate_exps, eid, ep + "gate");
                append_disk(plan.moe.up_exps,   eid, ep + "up");
                append_disk(plan.moe.down_exps, eid, ep + "down");
            }
        }
        if (!readv_reqs.empty()) {
            const auto io_t0 = Clock::now();
            reader_.readv_batch(readv_reqs);
            telemetry.nvme_read_ms += elapsed_ms(io_t0, Clock::now());
            telemetry.bytes_read_nvme += nvme_bytes_read;
        }
        moe_vram_buf_.wait_compute_done(0);
        moe_vram_buf_.bind_layer(0, dma_plan);
        const auto dma_t0 = Clock::now();
        ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
        moe_vram_buf_.upload_slot_async_ptrs(0, xfer, dma_plan, dma_src_ptrs);
        telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, Clock::now());
        for (const auto& t : dma_plan.tensors) {
            telemetry.bytes_transferred_pcie += t.raw_size;
        }
        moe_vram_buf_.wait_dma_done(0, compute_backend_.get());
        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            run_gpu_expert_batch(
                moe_vram_buf_.get_tensor(0, ep + "gate"),
                moe_vram_buf_.get_tensor(0, ep + "up"),
                moe_vram_buf_.get_tensor(0, ep + "down"),
                expert_users[eid],
                moe_gpu);
        }
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }

    // Step 4: Apply Hyper-Connections post-injection directly on host (zero CUDA launch overhead)
    // h_out[c, j] = h_ffn_mixed[c, j] + (2 * sigmoid(inj[c])) * (moe_gpu[j] + moe_cpu[j])
    for (size_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < hc_count; ++c) {
            const float w_c = 2.0f / (1.0f + std::exp(-ffn_inj_bufs[b][static_cast<size_t>(c)]));
            const float* mix_row = h_ffn_mixed_bufs[b].data() + static_cast<size_t>(c * n_embd);
            float* out_row       = hiddens[b].data() + static_cast<size_t>(c * n_embd);
            const float* g_row   = moe_gpu[b].data();
            const float* c_row   = moe_cpu[b].data();
            for (int64_t j = 0; j < n_embd; ++j) {
                out_row[j] = mix_row[j] + w_c * (g_row[j] + c_row[j]);
            }
        }
    }

    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    const size_t unique_loaded = vram_union.size() + ram_union.size() + stream_union.size();
    telemetry.experts_loaded  += unique_loaded;
    telemetry.experts_skipped += (static_cast<size_t>(plan.moe.n_experts) > unique_loaded)
                                     ? (static_cast<size_t>(plan.moe.n_experts) - unique_loaded)
                                     : 0;
}

void DoubleBufferedPipeline::compute_logits(const std::vector<float>& hidden,
                                            std::vector<float>& out_logits) {
    const bool use_cpu = output_on_cpu_ ||
                         (embed_on_cpu_ && find_resident_or_null(resident_tensors_, "output.weight") == nullptr);
    const auto& map = use_cpu ? cpu_resident_tensors_ : resident_tensors_;
    ggml_backend_t be = (use_cpu && cpu_fallback_backend_) ? cpu_fallback_backend_.get() : compute_backend_.get();
    ggml_gallocr_t allocr = (use_cpu && cpu_graph_allocr_) ? cpu_graph_allocr_.get() : graph_allocr_.get();

    ggml_tensor* w_out = find_resident_or_null(map, "output.weight");
    if (!w_out) {
        // Weight-tied models (e.g., Qwen2.5-3B) reuse token_embd.weight as the LM head
        w_out = find_resident(map, "token_embd.weight");
    }

    const int64_t n_embd  = index_.hparams().n_embd;
    const int64_t n_vocab = w_out->ne[1];
    const float eps       = index_.hparams().rms_norm_eps;
    out_logits.resize(static_cast<size_t>(n_vocab));

    const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("compute_logits: ggml_init failed");
    }

    ggml_tensor* x   = nullptr;
    ggml_tensor* cur = nullptr;

    if (index_.hparams().is_qwen4exp()) {
        const int64_t hc_count = std::max(1, index_.hparams().hc_count);
        const int64_t hc_width = n_embd * hc_count;
        x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_width);
        ggml_set_input(x);

        ggml_tensor* out_hc_norm = find_resident_or_null(map, "output_hc_norm.weight");
        ggml_tensor* out_hc_down = find_resident_or_null(map, "output_hc_down.weight");
        ggml_tensor* out_hc_up   = find_resident_or_null(map, "output_hc_up.weight");
        if (out_hc_norm && out_hc_down && out_hc_up) {
            ggml_tensor* h_2d   = ggml_reshape_2d(ctx.get(), x, n_embd, hc_count);
            ggml_tensor* h_rms  = ggml_reshape_1d(ctx.get(), ggml_rms_norm(ctx.get(), h_2d, eps), hc_width);
            ggml_tensor* h_norm = ggml_mul(ctx.get(), h_rms, out_hc_norm);
            ggml_tensor* h_down = ggml_silu(
                ctx.get(), ggml_scale(ctx.get(), ggml_mul_mat(ctx.get(), out_hc_down, h_norm),
                                      1.0f / static_cast<float>(hc_count)));
            ggml_tensor* gate   = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), out_hc_up, h_down));
            ggml_tensor* gated  = ggml_mul(ctx.get(), gate, h_norm);

            ggml_tensor* h_sum = ggml_view_1d(ctx.get(), gated, n_embd, 0);
            for (int64_t c = 1; c < hc_count; ++c) {
                ggml_tensor* sc = ggml_view_1d(
                    ctx.get(), gated, n_embd, static_cast<size_t>(c * n_embd) * sizeof(float));
                h_sum = ggml_add(ctx.get(), h_sum, sc);
            }
            cur = (hc_count > 1)
                      ? ggml_scale(ctx.get(), h_sum, 1.0f / static_cast<float>(hc_count))
                      : h_sum;
        } else {
            ggml_tensor* h_sum = ggml_view_1d(ctx.get(), x, n_embd, 0);
            for (int64_t c = 1; c < hc_count; ++c) {
                ggml_tensor* sc = ggml_view_1d(
                    ctx.get(), x, n_embd, static_cast<size_t>(c * n_embd) * sizeof(float));
                h_sum = ggml_add(ctx.get(), h_sum, sc);
            }
            cur = (hc_count > 1)
                      ? ggml_scale(ctx.get(), h_sum, 1.0f / static_cast<float>(hc_count))
                      : h_sum;
        }
        if (ggml_tensor* out_norm = find_resident_or_null(map, "output_norm.weight")) {
            cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), cur, eps), out_norm);
        }
    } else {
        ggml_tensor* out_norm = find_resident(map, "output_norm.weight");
        x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_set_input(x);
        cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, eps), out_norm);
    }

    ggml_tensor* logits = ggml_mul_mat(ctx.get(), w_out, cur);
    const float logit_scale = index_.hparams().logit_scale;
    if (logit_scale > 0.0f && logit_scale != 1.0f) {
        const float factor = index_.hparams().is_cohere() ? logit_scale : (1.0f / logit_scale);
        logits = ggml_scale(ctx.get(), logits, factor);
    }
    ggml_set_output(logits);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, logits);

    if (!ggml_gallocr_reserve(allocr, gf) ||
        !ggml_gallocr_alloc_graph(allocr, gf)) {
        throw std::runtime_error("compute_logits: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(x, hidden.data(), 0, hidden.size() * sizeof(float));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("compute_logits: ggml_backend_graph_compute failed");
    }
    ggml_backend_tensor_get(logits, out_logits.data(), 0, static_cast<size_t>(n_vocab) * sizeof(float));
}

void DoubleBufferedPipeline::build_static_decode_graph() {
    const auto& hp = index_.hparams();
    if (hp.n_experts > 0 || hp.is_qwen4exp() || hp.is_mamba2_hybrid() || hp.has_ple()) {
        return;
    }
    const int n_layers = hp.active_layer_count();
    if (n_layers <= 0) {
        return;
    }
    if (vram_cache_.pinned_layer_count() != static_cast<size_t>(n_layers)) {
        return;
    }
    if (kv_cache_.offload_mode() != KvOffloadMode::Vram) {
        return;
    }
    if (embed_on_cpu_ || output_on_cpu_) {
        return;
    }

    bool any_swa = false;
    for (int l = 0; l < n_layers; ++l) {
        const auto& plan = index_.layers().at(static_cast<size_t>(l));
        if (plan.is_nextn) continue;
        if (plan.moe.is_moe || plan.is_recurrent || plan.is_mla) {
            return;
        }
        if (plan.is_swa) {
            any_swa = true;
        }
    }

    ggml_tensor* embd_w   = find_resident_or_null(resident_tensors_, "token_embd.weight");
    ggml_tensor* out_norm = find_resident_or_null(resident_tensors_, "output_norm.weight");
    if (!embd_w || !out_norm) {
        return;
    }
    ggml_tensor* w_out = find_resident_or_null(resident_tensors_, "output.weight");
    if (!w_out) {
        w_out = embd_w;
    }

    const size_t n_ctx = kv_cache_.ctx_size();
    if (n_ctx == 0) {
        return;
    }

    const size_t max_nodes = static_cast<size_t>(n_layers) * 48 + 64;
    const size_t ctx_size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);

    StaticDecodeGraph sg;
    sg.ctx.reset(ggml_init({ctx_size, nullptr, true}));
    if (!sg.ctx) {
        return;
    }
    sg.graph = ggml_new_graph_custom(sg.ctx.get(), max_nodes, false);
    if (!sg.graph) {
        return;
    }

    sg.tok_id_t = ggml_new_tensor_1d(sg.ctx.get(), GGML_TYPE_I32, 1);
    ggml_set_name(sg.tok_id_t, "static_tok_id");
    ggml_set_input(sg.tok_id_t);

    sg.pos_t = ggml_new_tensor_1d(sg.ctx.get(), GGML_TYPE_I32, 1);
    ggml_set_name(sg.pos_t, "static_pos");
    ggml_set_input(sg.pos_t);

    sg.kq_mask_t = ggml_new_tensor_4d(sg.ctx.get(), GGML_TYPE_F16, static_cast<int64_t>(n_ctx), 1, 1, 1);
    ggml_set_name(sg.kq_mask_t, "static_kq_mask");
    ggml_set_input(sg.kq_mask_t);

    if (any_swa) {
        sg.kq_mask_swa_t = ggml_new_tensor_4d(sg.ctx.get(), GGML_TYPE_F16, static_cast<int64_t>(n_ctx), 1, 1, 1);
        ggml_set_name(sg.kq_mask_swa_t, "static_kq_mask_swa");
        ggml_set_input(sg.kq_mask_swa_t);
    }

    ggml_tensor* hidden = ggml_reshape_1d(sg.ctx.get(), ggml_get_rows(sg.ctx.get(), embd_w, sg.tok_id_t), hp.n_embd);
    if (hp.embedding_scale != 1.0f) {
        hidden = ggml_scale(sg.ctx.get(), hidden, hp.embedding_scale);
    }

    const float eps = hp.rms_norm_eps;
    const float res_scale = hp.residual_scale;

    for (int l = 0; l < n_layers; ++l) {
        const auto& plan = index_.layers().at(static_cast<size_t>(l));
        if (plan.is_nextn) {
            continue;
        }
        const std::string prefix = "blk." + std::to_string(l) + ".";
        const LayerTensorView weights{vram_cache_, vram_ring_, l, 0, /*pinned=*/true};
        ggml_tensor* attn_norm = weights.get(prefix + "attn_norm.weight");
        ggml_tensor* ffn_norm  = weights.get(prefix + "ffn_norm.weight");
        ggml_tensor* w_gate    = weights.get(prefix + "ffn_gate.weight");
        ggml_tensor* w_up      = weights.get(prefix + "ffn_up.weight");
        ggml_tensor* w_down    = weights.get(prefix + "ffn_down.weight");

        const int kv_layer = kv_layer_map_.at(static_cast<size_t>(l));
        ggml_tensor* mask_t = plan.is_swa ? sg.kq_mask_swa_t : sg.kq_mask_t;

        ggml_tensor* cur = ggml_mul(sg.ctx.get(), ggml_rms_norm(sg.ctx.get(), hidden, eps), attn_norm);
        const AttentionResult attn = build_gqa_attention(
            sg.ctx.get(), compute_backend_.get(), hp, weights, prefix, cur, sg.pos_t, 0,
            kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer),
            is_cuda_, flash_attn_active_, plan.is_swa, mask_t, n_ctx);

        ggml_tensor* sub_out = attn.attn_out;
        if (res_scale != 1.0f) {
            sub_out = ggml_scale(sg.ctx.get(), sub_out, res_scale);
        }
        ggml_tensor* h = ggml_add(sg.ctx.get(), hidden, sub_out);

        ggml_tensor* ffn_in = ggml_mul(sg.ctx.get(), ggml_rms_norm(sg.ctx.get(), h, eps), ffn_norm);
        ggml_tensor* gate   = ggml_silu(sg.ctx.get(), ggml_mul_mat(sg.ctx.get(), w_gate, ffn_in));
        ggml_tensor* up     = ggml_mul_mat(sg.ctx.get(), w_up, ffn_in);
        ggml_tensor* ffn    = ggml_mul_mat(sg.ctx.get(), w_down, ggml_mul(sg.ctx.get(), gate, up));
        if (res_scale != 1.0f) {
            ffn = ggml_scale(sg.ctx.get(), ffn, res_scale);
        }
        hidden = ggml_add(sg.ctx.get(), h, ffn);
    }

    ggml_tensor* final_norm = ggml_mul(sg.ctx.get(), ggml_rms_norm(sg.ctx.get(), hidden, eps), out_norm);
    sg.logits_t = ggml_mul_mat(sg.ctx.get(), w_out, final_norm);
    if (hp.logit_scale > 0.0f && hp.logit_scale != 1.0f) {
        const float factor = hp.is_cohere() ? hp.logit_scale : (1.0f / hp.logit_scale);
        sg.logits_t = ggml_scale(sg.ctx.get(), sg.logits_t, factor);
    }
    ggml_set_output(sg.logits_t);
    ggml_build_forward_expand(sg.graph, sg.logits_t);

    const int n_nodes = ggml_graph_n_nodes(sg.graph);
    for (int i = 0; i < n_nodes; ++i) {
        if (!ggml_backend_supports_op(compute_backend_.get(), ggml_graph_node(sg.graph, i))) {
            return;
        }
    }

    bool is_vulkan = compute_backend_ &&
                     std::string_view(ggml_backend_name(compute_backend_.get())).starts_with("Vulkan");
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
    is_vulkan = is_vulkan || (compute_backend_ && ggml_backend_is_vk(compute_backend_.get()));
#endif
    // On Vulkan (e.g. RADV Polaris), a 151k-vocab GGML_OP_ARGMAX reduction + barrier (~1.3 ms/tok)
    // is slower than a 600 KB D2H logits copy + host AVX2 std::max_element (~0.25 ms/tok).
    if (!is_vulkan) {
        if (ggml_tensor* cand_argmax = ggml_argmax(sg.ctx.get(), sg.logits_t);
            cand_argmax != nullptr && ggml_backend_supports_op(compute_backend_.get(), cand_argmax)) {
            sg.argmax_t = cand_argmax;
            ggml_set_name(sg.argmax_t, "static_argmax");
            ggml_set_output(sg.argmax_t);
            ggml_build_forward_expand(sg.graph, sg.argmax_t);
        }
    }

    sg.allocr.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(compute_backend_.get())));
    if (!sg.allocr ||
        !ggml_gallocr_reserve(sg.allocr.get(), sg.graph) ||
        !ggml_gallocr_alloc_graph(sg.allocr.get(), sg.graph)) {
        return;
    }

    sg.mask_host.resize(n_ctx);
    if (any_swa) {
        sg.mask_swa_host.resize(n_ctx);
    }
    sg.active = true;
    static_decode_ = std::move(sg);
}

void DoubleBufferedPipeline::prepare_static_decode_inputs(int32_t token_id, int32_t pos) {
    const size_t n_ctx = kv_cache_.ctx_size();
    const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t neg_inf_f16 = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());

    std::fill_n(static_decode_.mask_host.data(), static_cast<size_t>(pos) + 1, zero_f16);
    if (static_cast<size_t>(pos) + 1 < n_ctx) {
        std::fill(static_decode_.mask_host.begin() + pos + 1, static_decode_.mask_host.end(), neg_inf_f16);
    }
    ggml_backend_tensor_set(static_decode_.kq_mask_t, static_decode_.mask_host.data(), 0,
                            static_decode_.mask_host.size() * sizeof(ggml_fp16_t));

    if (static_decode_.kq_mask_swa_t != nullptr) {
        const int swa = index_.hparams().sliding_window;
        const int32_t swa_start = (swa > 0 && (pos + 1) > swa) ? (pos + 1 - swa) : 0;
        std::fill(static_decode_.mask_swa_host.begin(), static_decode_.mask_swa_host.end(), neg_inf_f16);
        std::fill(static_decode_.mask_swa_host.begin() + swa_start,
                  static_decode_.mask_swa_host.begin() + pos + 1, zero_f16);
        ggml_backend_tensor_set(static_decode_.kq_mask_swa_t, static_decode_.mask_swa_host.data(), 0,
                                static_decode_.mask_swa_host.size() * sizeof(ggml_fp16_t));
    }

    ggml_backend_tensor_set(static_decode_.tok_id_t, &token_id, 0, sizeof(token_id));
    ggml_backend_tensor_set(static_decode_.pos_t, &pos, 0, sizeof(pos));
}

void DoubleBufferedPipeline::run_static_decode_step(int32_t token_id,
                                                    int32_t pos,
                                                    std::vector<float>& out_logits,
                                                    TelemetryReport& telemetry) {
    telemetry = TelemetryReport{};
    const auto wall_start = Clock::now();

    prepare_static_decode_inputs(token_id, pos);

    const auto gpu_t0 = Clock::now();
    if (ggml_backend_graph_compute(compute_backend_.get(), static_decode_.graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("run_static_decode_step: ggml_backend_graph_compute failed");
    }
    const auto gpu_t1 = Clock::now();

    const int64_t n_vocab = static_decode_.logits_t->ne[0];
    out_logits.resize(static_cast<size_t>(n_vocab));
    ggml_backend_tensor_get(static_decode_.logits_t, out_logits.data(), 0,
                            static_cast<size_t>(n_vocab) * sizeof(float));

    kv_cache_.record_token(token_id, pos);
    ++profiled_tokens_;
    if (expert_vram_count_ > 0 && expert_ram_count_ > 0 && (profiled_tokens_ % 32 == 0)) {
        const size_t total_hits = telemetry.expert_vram_hits + telemetry.expert_ram_hits;
        if (total_hits > 0 && (telemetry.expert_vram_hits * 4 < total_hits)) {
            rebalance_hot_experts(8, 2);
        }
    }
    const auto wall_end = Clock::now();

    telemetry.gpu_compute_ms = elapsed_ms(gpu_t0, gpu_t1);
    telemetry.wall_token_ms  = elapsed_ms(wall_start, wall_end);
    telemetry.effective_tokens_per_sec =
        telemetry.wall_token_ms > 0.0 ? (1000.0 / telemetry.wall_token_ms) : 0.0;
    telemetry.layers_executed = static_cast<size_t>(index_.hparams().active_layer_count());
}

int32_t DoubleBufferedPipeline::run_static_decode_greedy(int32_t token_id,
                                                         int32_t pos,
                                                         TelemetryReport* telemetry) {
    if (pos < 0 || static_cast<size_t>(pos) >= kv_cache_.ctx_size()) {
        throw std::out_of_range("DoubleBufferedPipeline::run_static_decode_greedy: pos exceeds ctx_size");
    }
    if (!static_decode_.active || static_decode_.argmax_t == nullptr) {
        std::vector<float> logits;
        TelemetryReport local_rep;
        run_token_step(token_id, pos, logits, local_rep);
        if (telemetry != nullptr) {
            *telemetry = local_rep;
        }
        const auto it = std::max_element(logits.begin(), logits.end());
        return static_cast<int32_t>(std::distance(logits.begin(), it));
    }

    TelemetryReport local_rep;
    const auto wall_start = Clock::now();

    prepare_static_decode_inputs(token_id, pos);

    const auto gpu_t0 = Clock::now();
    if (ggml_backend_graph_compute(compute_backend_.get(), static_decode_.graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("run_static_decode_greedy: ggml_backend_graph_compute failed");
    }
    const auto gpu_t1 = Clock::now();

    int32_t next_tok = 0;
    ggml_backend_tensor_get(static_decode_.argmax_t, &next_tok, 0, sizeof(next_tok));

    kv_cache_.record_token(token_id, pos);
    ++profiled_tokens_;
    const auto wall_end = Clock::now();

    if (telemetry != nullptr) {
        local_rep.gpu_compute_ms = elapsed_ms(gpu_t0, gpu_t1);
        local_rep.wall_token_ms  = elapsed_ms(wall_start, wall_end);
        local_rep.effective_tokens_per_sec =
            local_rep.wall_token_ms > 0.0 ? (1000.0 / local_rep.wall_token_ms) : 0.0;
        local_rep.layers_executed = static_cast<size_t>(index_.hparams().active_layer_count());
        *telemetry = local_rep;
    }
    return next_tok;
}

void DoubleBufferedPipeline::run_token_step(int32_t token_id,
                                            int32_t pos,
                                            std::vector<float>& out_logits,
                                            TelemetryReport& telemetry) {
    if (pos < 0 || static_cast<size_t>(pos) >= kv_cache_.ctx_size()) {
        throw std::out_of_range("DoubleBufferedPipeline::run_token_step: pos exceeds ctx_size");
    }
    if (static_decode_.active) {
        run_static_decode_step(token_id, pos, out_logits, telemetry);
        return;
    }
    telemetry = TelemetryReport{};
    const auto wall_start = Clock::now();

    host_pool_.reset_all();
    std::vector<float> hidden;
    embed_token(token_id, hidden);

    std::vector<float> ple_emb;
    if (index_.hparams().has_ple()) {
        fetch_ple_embedding(token_id, pos, ple_emb, telemetry);
    }

    const int n_layers = index_.hparams().active_layer_count();
    const int first_disk_layer = static_cast<int>(vram_cache_.pinned_layer_count() + vram_cache_.ram_layer_count());
    if (first_disk_layer < n_layers) {
        enqueue_prefetch(first_disk_layer, static_cast<size_t>(first_disk_layer % 2));
    }

    for (int L = 0; L < n_layers; ++L) {
        const bool pinned = vram_cache_.is_pinned(L);
        const bool in_ram = vram_cache_.is_in_ram(L);
        const size_t cur_slot = static_cast<size_t>(L % 2);
        const LayerPlan& plan = index_.layers().at(static_cast<size_t>(L));
        if (plan.is_nextn) {
            continue;
        }

        if (!pinned && in_ram) {
            vram_ring_.wait_compute_done(cur_slot);
            if (ggml_backend_is_cpu(compute_backend_.get())) {
                vram_ring_.bind_layer_zero_copy(cur_slot, plan, vram_cache_.ram_tensor_ptrs(L));
            } else {
                vram_ring_.bind_layer(cur_slot, plan);

                const auto& ram_ptrs = vram_cache_.ram_tensor_ptrs(L);
                std::vector<const void*> staged_ptrs;
                const std::vector<const void*>* src_ptrs = &ram_ptrs;
                if (mmap_file_.valid() && host_pool_.all_pinned()) {
                    uint8_t* dst_base = host_pool_.slot_data(cur_slot);
                    size_t cursor = 0;
                    staged_ptrs.reserve(plan.tensors.size());
                    for (size_t ti = 0; ti < plan.tensors.size(); ++ti) {
                        const size_t sz = plan.tensors[ti].raw_size;
                        std::memcpy(dst_base + cursor, ram_ptrs[ti], sz);
                        staged_ptrs.push_back(dst_base + cursor);
                        cursor = align_up_size(cursor + sz, 64);
                    }
                    src_ptrs = &staged_ptrs;
                }

                const auto dma_t0 = Clock::now();
                ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
                vram_ring_.upload_slot_async_ptrs(cur_slot, xfer, plan, *src_ptrs);
                const auto dma_t1 = Clock::now();

                telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
                telemetry.bytes_transferred_pcie += plan.total_vram_bytes;
                vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
            }
        } else if (!pinned) {
            if (L + 1 < n_layers) {
                enqueue_prefetch(L + 1, static_cast<size_t>((L + 1) % 2));
            }

            PinnedHostPool::SlotMetadata meta;
            if (!host_pool_.acquire_for_dma(cur_slot, meta)) {
                std::lock_guard<std::mutex> lock(io_mtx_);
                if (io_error_) {
                    std::rethrow_exception(io_error_);
                }
                throw std::runtime_error("DoubleBufferedPipeline: aborted while waiting for host slot");
            }

            telemetry.nvme_read_ms += meta.nvme_read_ms;
            telemetry.bytes_read_nvme += meta.bytes_read;

            vram_ring_.wait_compute_done(cur_slot);
            vram_ring_.bind_layer(cur_slot, plan);

            const auto dma_t0 = Clock::now();
            ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
            vram_ring_.upload_slot_async(cur_slot, xfer, plan, host_pool_.slot_data(cur_slot), meta.tensor_host_offsets);
            const auto dma_t1 = Clock::now();

            telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
            telemetry.bytes_transferred_pcie += plan.total_vram_bytes;

            host_pool_.release_slot(cur_slot);
            vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
        }

        if (index_.hparams().is_qwen4exp()) {
            execute_qwen4exp_layer(L, pos, cur_slot, pinned, ple_emb, hidden, telemetry);
        } else if (plan.moe.is_moe) {
            execute_moe_layer(L, pos, cur_slot, pinned, hidden, telemetry);
        } else {
            const auto gpu_t0 = Clock::now();
            execute_dense_layer(L, pos, cur_slot, pinned, hidden);
            const auto gpu_t1 = Clock::now();
            telemetry.gpu_compute_ms += elapsed_ms(gpu_t0, gpu_t1);
        }
        ++telemetry.layers_executed;
    }

    compute_logits(hidden, out_logits);
    kv_cache_.record_token(token_id, pos);
    ++profiled_tokens_;
    if (expert_vram_count_ > 0 && expert_ram_count_ > 0 && (profiled_tokens_ % 32 == 0)) {
        const size_t total_hits = telemetry.expert_vram_hits + telemetry.expert_ram_hits;
        if (total_hits > 0 && (telemetry.expert_vram_hits * 4 < total_hits)) {
            rebalance_hot_experts(8, 2);
        }
    }
    const auto wall_end = Clock::now();

    telemetry.wall_token_ms = elapsed_ms(wall_start, wall_end);
    telemetry.effective_tokens_per_sec =
        telemetry.wall_token_ms > 0.0 ? (1000.0 / telemetry.wall_token_ms) : 0.0;

    const double sum_stages = telemetry.nvme_read_ms + telemetry.pcie_transfer_ms + telemetry.gpu_compute_ms;
    if (sum_stages > 0.0) {
        const double saved = std::max(0.0, sum_stages - telemetry.wall_token_ms);
        telemetry.overlap_efficiency_pct = (saved / sum_stages) * 100.0;
    }

    const size_t total_exps = telemetry.experts_loaded + telemetry.experts_skipped;
    if (total_exps > 0) {
        telemetry.moe_io_savings_pct =
            (static_cast<double>(telemetry.experts_skipped) / static_cast<double>(total_exps)) * 100.0;
    }
}

void DoubleBufferedPipeline::run_token_batch(std::span<const int32_t> token_ids,
                                             int32_t start_pos,
                                             std::vector<std::vector<float>>& out_logits,
                                             TelemetryReport& telemetry,
                                             bool only_last_logits) {
    const size_t B = token_ids.size();
    if (B == 0) {
        out_logits.clear();
        telemetry = TelemetryReport{};
        return;
    }
    if (start_pos < 0 || static_cast<size_t>(start_pos) + B > kv_cache_.ctx_size()) {
        throw std::out_of_range("DoubleBufferedPipeline::run_token_batch: batch exceeds ctx_size");
    }
    if (B == 1) {
        out_logits.resize(1);
        run_token_step(token_ids[0], start_pos, out_logits[0], telemetry);
        return;
    }

    telemetry = TelemetryReport{};
    const auto wall_start = Clock::now();

    host_pool_.reset_all();
    std::vector<std::vector<float>> hiddens(B);
    std::vector<std::vector<float>> ple_embs(B);
    for (size_t b = 0; b < B; ++b) {
        embed_token(token_ids[b], hiddens[b]);
        if (index_.hparams().has_ple()) {
            fetch_ple_embedding(token_ids[b], start_pos + static_cast<int32_t>(b), ple_embs[b], telemetry);
            kv_cache_.record_token(token_ids[b], start_pos + static_cast<int32_t>(b));
        }
    }

    const int n_layers = index_.hparams().active_layer_count();
    const int first_disk_layer = static_cast<int>(vram_cache_.pinned_layer_count() + vram_cache_.ram_layer_count());
    if (first_disk_layer < n_layers) {
        enqueue_prefetch(first_disk_layer, static_cast<size_t>(first_disk_layer % 2));
    }

    for (int L = 0; L < n_layers; ++L) {
        const bool pinned = vram_cache_.is_pinned(L);
        const bool in_ram = vram_cache_.is_in_ram(L);
        const size_t cur_slot = static_cast<size_t>(L % 2);
        const LayerPlan& plan = index_.layers().at(static_cast<size_t>(L));
        if (plan.is_nextn) {
            continue;
        }

        if (!pinned && in_ram) {
            vram_ring_.wait_compute_done(cur_slot);
            if (ggml_backend_is_cpu(compute_backend_.get())) {
                vram_ring_.bind_layer_zero_copy(cur_slot, plan, vram_cache_.ram_tensor_ptrs(L));
            } else {
                vram_ring_.bind_layer(cur_slot, plan);

                const auto& ram_ptrs = vram_cache_.ram_tensor_ptrs(L);
                std::vector<const void*> staged_ptrs;
                const std::vector<const void*>* src_ptrs = &ram_ptrs;
                if (mmap_file_.valid() && host_pool_.all_pinned()) {
                    uint8_t* dst_base = host_pool_.slot_data(cur_slot);
                    size_t cursor = 0;
                    staged_ptrs.reserve(plan.tensors.size());
                    for (size_t ti = 0; ti < plan.tensors.size(); ++ti) {
                        const size_t sz = plan.tensors[ti].raw_size;
                        std::memcpy(dst_base + cursor, ram_ptrs[ti], sz);
                        staged_ptrs.push_back(dst_base + cursor);
                        cursor = align_up_size(cursor + sz, 64);
                    }
                    src_ptrs = &staged_ptrs;
                }

                const auto dma_t0 = Clock::now();
                ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
                vram_ring_.upload_slot_async_ptrs(cur_slot, xfer, plan, *src_ptrs);
                const auto dma_t1 = Clock::now();

                telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
                telemetry.bytes_transferred_pcie += plan.total_vram_bytes;
                vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
            }
        } else if (!pinned) {
            if (L + 1 < n_layers) {
                enqueue_prefetch(L + 1, static_cast<size_t>((L + 1) % 2));
            }
            PinnedHostPool::SlotMetadata meta;
            if (!host_pool_.acquire_for_dma(cur_slot, meta)) {
                std::lock_guard<std::mutex> lock(io_mtx_);
                if (io_error_) {
                    std::rethrow_exception(io_error_);
                }
                throw std::runtime_error("DoubleBufferedPipeline::run_token_batch: aborted waiting for host slot");
            }
            telemetry.nvme_read_ms += meta.nvme_read_ms;
            telemetry.bytes_read_nvme += meta.bytes_read;

            vram_ring_.wait_compute_done(cur_slot);
            vram_ring_.bind_layer(cur_slot, plan);

            const auto dma_t0 = Clock::now();
            ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
            vram_ring_.upload_slot_async(cur_slot, xfer, plan, host_pool_.slot_data(cur_slot), meta.tensor_host_offsets);
            const auto dma_t1 = Clock::now();

            telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
            telemetry.bytes_transferred_pcie += plan.total_vram_bytes;

            host_pool_.release_slot(cur_slot);
            vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
        }

        if (index_.hparams().is_qwen4exp()) {
            execute_qwen4exp_layer_batch(L, start_pos, cur_slot, pinned, ple_embs, hiddens, telemetry);
        } else if (plan.moe.is_moe) {
            execute_moe_layer_batch(L, start_pos, cur_slot, pinned, hiddens, telemetry);
        } else {
            const auto gpu_t0 = Clock::now();
            for (size_t b = 0; b < B; ++b) {
                execute_dense_layer(L, start_pos + static_cast<int32_t>(b), cur_slot, pinned, hiddens[b]);
            }
            const auto gpu_t1 = Clock::now();
            telemetry.gpu_compute_ms += elapsed_ms(gpu_t0, gpu_t1);
        }
        ++telemetry.layers_executed;
    }

    if (only_last_logits) {
        out_logits.resize(1);
        compute_logits(hiddens.back(), out_logits[0]);
        for (size_t b = 0; b < B; ++b) {
            kv_cache_.record_token(token_ids[b], start_pos + static_cast<int32_t>(b));
            ++profiled_tokens_;
        }
    } else {
        out_logits.resize(B);
        for (size_t b = 0; b < B; ++b) {
            compute_logits(hiddens[b], out_logits[b]);
            kv_cache_.record_token(token_ids[b], start_pos + static_cast<int32_t>(b));
            ++profiled_tokens_;
        }
    }

    const auto wall_end = Clock::now();
    telemetry.wall_token_ms = elapsed_ms(wall_start, wall_end);
    telemetry.effective_tokens_per_sec =
        telemetry.wall_token_ms > 0.0 ? (1000.0 * static_cast<double>(B) / telemetry.wall_token_ms) : 0.0;

    const size_t total_exps = telemetry.experts_loaded + telemetry.experts_skipped;
    if (total_exps > 0) {
        telemetry.moe_io_savings_pct =
            (static_cast<double>(telemetry.experts_skipped) / static_cast<double>(total_exps)) * 100.0;
    }
}

void DoubleBufferedPipeline::save_expert_map(const std::string& path) const {
    std::vector<ExpertFreqEntry> entries;
    for (size_t l = 0; l < expert_freq_.size(); ++l) {
        for (size_t e = 0; e < expert_freq_[l].size; ++e) {
            entries.push_back(ExpertFreqEntry{
                static_cast<int>(l),
                static_cast<int>(e),
                expert_freq_[l].counts[e].load(std::memory_order_relaxed)});
        }
    }
    std::stable_sort(entries.begin(), entries.end(), [](const ExpertFreqEntry& a, const ExpertFreqEntry& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });
    ExpertTierCache::save_frequency_map(
        path, index_.hparams().arch, index_.hparams().n_layers, index_.hparams().n_experts,
        profiled_tokens_, entries);
}

bool DoubleBufferedPipeline::promote_hot_experts() {
    if (expert_total_count_ == 0 || profiled_tokens_ == 0 ||
        (expert_vram_budget_ == 0 && expert_ram_budget_ == 0)) {
        return false;
    }

    std::vector<ExpertFreqEntry> entries;
    entries.reserve(expert_total_count_);
    for (size_t l = 0; l < expert_freq_.size(); ++l) {
        for (size_t e = 0; e < expert_freq_[l].size; ++e) {
            entries.push_back(ExpertFreqEntry{
                static_cast<int>(l),
                static_cast<int>(e),
                expert_freq_[l].counts[e].load(std::memory_order_relaxed)});
        }
    }
    std::stable_sort(entries.begin(), entries.end(), [](const ExpertFreqEntry& a, const ExpertFreqEntry& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        return a.expert_id < b.expert_id;
    });

    std::vector<std::pair<int, int>> priority_order;
    priority_order.reserve(entries.size());
    for (const auto& entry : entries) {
        priority_order.emplace_back(entry.layer_idx, entry.expert_id);
    }

    // Release old VRAM/RAM buffers BEFORE allocating ranked cache so peak memory never doubles
    if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_.get());
    }
    expert_cache_ = ExpertTierCache();

    expert_cache_ = ExpertTierCache(compute_backend_.get(),
                                    index_,
                                    reader_,
                                    expert_vram_budget_,
                                    expert_ram_budget_,
                                    expert_cap_bytes_,
                                    is_cuda_ && allow_pinned_dma_,
                                    priority_order,
                                    mmap_file_.data());

    expert_vram_count_ = expert_cache_.vram_expert_count();
    expert_ram_count_  = expert_cache_.ram_expert_count();
    expert_vram_bytes_ = expert_cache_.vram_bytes();
    expert_ram_bytes_  = expert_cache_.ram_bytes();
    expert_ram_pinned_ = expert_cache_.ram_pinned();
    total_vram_bytes_  = base_vram_bytes_ + vram_cache_.vram_bytes() + expert_cache_.vram_bytes();
    calibrated_tokens_ = profiled_tokens_;

    if (!expert_map_save_path_.empty()) {
        ExpertTierCache::save_frequency_map(
            expert_map_save_path_, index_.hparams().arch,
            index_.hparams().n_layers, index_.hparams().n_experts,
            calibrated_tokens_, entries);
    }
    return true;
}

size_t DoubleBufferedPipeline::rebalance_hot_experts(size_t max_swaps, uint64_t min_hit_margin) {
    if (expert_total_count_ == 0 || expert_vram_count_ == 0 || max_swaps == 0) {
        return 0;
    }
    std::vector<std::vector<uint64_t>> snapshot(expert_freq_.size());
    for (size_t l = 0; l < expert_freq_.size(); ++l) {
        const size_t n = expert_freq_[l].size;
        snapshot[l].resize(n);
        for (size_t e = 0; e < n; ++e) {
            snapshot[l][e] = expert_freq_[l].counts[e].load(std::memory_order_relaxed);
        }
    }
    const auto res = expert_cache_.rebalance_hot_experts(
        compute_backend_.get(),
        index_,
        reader_,
        snapshot,
        mmap_file_.data(),
        is_cuda_ && allow_pinned_dma_,
        max_swaps,
        min_hit_margin);
    if (res.swapped > 0) {
        total_expert_swaps_ += res.swapped;
        if (verbose_) {
            std::cerr << "[DynamicExpertCache] promoted " << res.swapped
                      << " hot experts into VRAM in " << std::fixed << std::setprecision(2)
                      << res.elapsed_ms << " ms (total swaps=" << total_expert_swaps_ << ")\n"
                      << std::flush;
        }
    }
    return res.swapped;
}

}  // namespace onion_gguf
