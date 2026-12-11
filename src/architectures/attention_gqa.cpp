#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include "ggml-cuda.h"
#endif

namespace onion_gguf {
namespace detail {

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
                                    bool is_swa,
                                    ggml_tensor* static_kq_mask,
                                    size_t static_kv_len) {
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

}  // namespace detail
}  // namespace onion_gguf
