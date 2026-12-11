#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace onion_gguf {
namespace detail {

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
                                         bool is_swa) {
    (void)is_cuda;
    GqaBatchResult res;
    if (ctx == nullptr || cur == nullptr || positions == nullptr ||
        k_cache == nullptr || v_cache == nullptr || backend == nullptr || !flash_attn_enabled) {
        return res;
    }

    const int64_t N = cur->ne[1];
    if (N <= 0) {
        return res;
    }

    ggml_tensor* wo = weights.get(prefix + "attn_output.weight");
    ggml_tensor* wq = weights.try_get(prefix + "attn_q.weight");
    ggml_tensor* wk = weights.try_get(prefix + "attn_k.weight");
    ggml_tensor* wv = weights.try_get(prefix + "attn_v.weight");
    ggml_tensor* wqkv = weights.try_get(prefix + "attn_qkv.weight");

    const int64_t n_head = std::max<int64_t>(1, hparams.n_head);
    const int64_t n_head_kv = hparams.n_head_kv > 0 ? hparams.n_head_kv : n_head;

    ggml_tensor* q = nullptr;
    ggml_tensor* k = nullptr;
    ggml_tensor* v = nullptr;
    int64_t q_dim = 0;

    if (wq != nullptr && wk != nullptr && wv != nullptr) {
        // Gated-Q layers (attn_q out = 2 * head_dim * n_head) are not batched here.
        if (wq->ne[1] != wo->ne[0]) {
            return res;
        }
        q = ggml_mul_mat(ctx, wq, cur);
        k = ggml_mul_mat(ctx, wk, cur);
        v = ggml_mul_mat(ctx, wv, cur);
        if (ggml_tensor* bq = weights.try_get(prefix + "attn_q.bias")) q = ggml_add(ctx, q, bq);
        if (ggml_tensor* bk = weights.try_get(prefix + "attn_k.bias")) k = ggml_add(ctx, k, bk);
        if (ggml_tensor* bv = weights.try_get(prefix + "attn_v.bias")) v = ggml_add(ctx, v, bv);
        q_dim = wq->ne[1];
    } else if (wqkv != nullptr) {
        ggml_tensor* qkv = ggml_mul_mat(ctx, wqkv, cur);
        if (ggml_tensor* bqkv = weights.try_get(prefix + "attn_qkv.bias")) {
            qkv = ggml_add(ctx, qkv, bqkv);
        }
        q_dim = wo->ne[0];
        if (q_dim % n_head != 0 || n_head % n_head_kv != 0) {
            return res;
        }
        const int64_t head_dim = q_dim / n_head;
        const int64_t kv_dim = head_dim * n_head_kv;
        if (wqkv->ne[1] != q_dim + 2 * kv_dim) {
            return res;
        }
        const size_t nb1 = qkv->nb[1];
        q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, q_dim, N, nb1, 0));
        k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, N, nb1,
                                        static_cast<size_t>(q_dim) * sizeof(float)));
        v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, N, nb1,
                                        static_cast<size_t>(q_dim + kv_dim) * sizeof(float)));
    } else {
        return res;
    }

    if (q_dim % n_head != 0 || n_head % n_head_kv != 0) {
        return res;
    }
    const int64_t head_dim = q_dim / n_head;
    const int64_t kv_dim = head_dim * n_head_kv;

    // QK-norm (Qwen3/Qwen4) then RoPE, both batched over N tokens.
    ggml_tensor* q3 = ggml_reshape_3d(ctx, q, head_dim, n_head, N);
    ggml_tensor* k3 = ggml_reshape_3d(ctx, k, head_dim, n_head_kv, N);
    if (ggml_tensor* q_norm = weights.try_get(prefix + "attn_q_norm.weight")) {
        q3 = ggml_mul(ctx, ggml_rms_norm(ctx, q3, hparams.rms_norm_eps), q_norm);
    }
    if (ggml_tensor* k_norm = weights.try_get(prefix + "attn_k_norm.weight")) {
        k3 = ggml_mul(ctx, ggml_rms_norm(ctx, k3, hparams.rms_norm_eps), k_norm);
    }

    if (!hparams.rope_none) {
        const int rope_dims = hparams.rope_dimension_count > 0
                                  ? hparams.rope_dimension_count
                                  : static_cast<int>(head_dim);
        const int rope_mode = infer_rope_mode(hparams.arch);
        const bool is_yarn = (hparams.rope_scaling_type == "yarn" && hparams.rope_scaling_factor > 1.0f);
        const float freq_scale = is_yarn ? (1.0f / hparams.rope_scaling_factor) : 1.0f;
        const float ext_factor = is_yarn ? 1.0f : 0.0f;
        const float beta_fast = is_yarn ? 32.0f : 0.0f;
        const float beta_slow = is_yarn ? 1.0f : 0.0f;
        const int n_ctx_orig = hparams.rope_orig_ctx > 0
                                   ? hparams.rope_orig_ctx
                                   : (hparams.context_length > 0 ? hparams.context_length : 4096);
        q3 = ggml_rope_ext(ctx, q3, positions, nullptr, rope_dims, rope_mode, n_ctx_orig,
                           hparams.rope_freq_base, freq_scale, ext_factor, 1.0f, beta_fast, beta_slow);
        k3 = ggml_rope_ext(ctx, k3, positions, nullptr, rope_dims, rope_mode, n_ctx_orig,
                           hparams.rope_freq_base, freq_scale, ext_factor, 1.0f, beta_fast, beta_slow);
    }

    // Write the N new K/V rows into the persistent cache in one strided copy.
    ggml_tensor* k_flat = ggml_reshape_2d(ctx, k3, kv_dim, N);
    ggml_tensor* v_flat = ggml_reshape_2d(ctx, v, kv_dim, N);
    const size_t row_off = static_cast<size_t>(start_pos) * k_cache->nb[1];
    ggml_tensor* k_dst = ggml_view_2d(ctx, k_cache, kv_dim, N, k_cache->nb[1], row_off);
    ggml_tensor* v_dst = ggml_view_2d(ctx, v_cache, kv_dim, N, v_cache->nb[1], row_off);
    res.k_write = ggml_cpy(ctx, k_flat, k_dst);
    res.v_write = ggml_cpy(ctx, v_flat, v_dst);

    // KV window: full causal, or sliding-window (earliest row needed by token 0).
    int64_t kv_start = 0;
    if (is_swa && hparams.sliding_window > 0) {
        kv_start = std::max<int64_t>(0, static_cast<int64_t>(start_pos) -
                                            hparams.sliding_window + 1);
    }
    const int64_t total_kv = static_cast<int64_t>(start_pos) + N - kv_start;

    const size_t head_bytes = ggml_row_size(k_cache->type, head_dim);
    const size_t kv_base_off = static_cast<size_t>(kv_start) * k_cache->nb[1];
    const float scale = (hparams.attention_scale > 0.0f)
                            ? hparams.attention_scale
                            : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    ggml_tensor* q_perm = ggml_permute(ctx, q3, 0, 2, 1, 3);  // [head_dim, N, n_head]
    ggml_tensor* k_view = ggml_view_3d(ctx, k_cache, head_dim, n_head_kv, total_kv,
                                       head_bytes, k_cache->nb[1], kv_base_off);
    ggml_tensor* v_view = ggml_view_3d(ctx, v_cache, head_dim, n_head_kv, total_kv,
                                       head_bytes, v_cache->nb[1], kv_base_off);
    ggml_tensor* k_perm = ggml_permute(ctx, k_view, 0, 2, 1, 3);  // [head_dim, total_kv, n_head_kv]
    ggml_tensor* v_perm = ggml_permute(ctx, v_view, 0, 2, 1, 3);

    ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, total_kv, N);
    ggml_set_input(mask);

    ggml_tensor* fa = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm, mask, scale, 0.0f, 0.0f);
    if (fa == nullptr || !ggml_backend_supports_op(backend, fa)) {
        return res;
    }
    if (ggml_tensor* sinks = weights.try_get(prefix + "attn_sinks.weight")) {
        ggml_flash_attn_ext_set_sinks(fa, sinks);
    }

    ggml_tensor* attn_flat = ggml_reshape_2d(ctx, fa, q_dim, N);  // [q_dim, N]
    ggml_tensor* attn_out = ggml_mul_mat(ctx, wo, attn_flat);
    if (ggml_tensor* bo = weights.try_get(prefix + "attn_output.bias")) {
        attn_out = ggml_add(ctx, attn_out, bo);
    }

    res.attn_out = attn_out;
    res.mask = mask;
    res.kv_start = kv_start;
    res.total_kv = total_kv;
    res.supported = true;
    return res;
}

void fill_causal_mask(std::vector<ggml_fp16_t>& out,
                      int64_t total_kv,
                      int64_t kv_start,
                      size_t n_tokens,
                      int32_t start_pos,
                      int64_t sliding_window,
                      bool swa) {
    out.assign(static_cast<size_t>(total_kv) * n_tokens, ggml_fp32_to_fp16(-INFINITY));
    const bool use_window = swa && sliding_window > 0;
    for (size_t i = 0; i < n_tokens; ++i) {
        const int64_t pos_i = static_cast<int64_t>(start_pos) + static_cast<int64_t>(i);
        const int64_t lo = use_window ? std::max<int64_t>(0, pos_i - sliding_window + 1) : 0;
        for (int64_t j = 0; j < total_kv; ++j) {
            const int64_t j_glob = kv_start + j;
            if (j_glob <= pos_i && j_glob >= lo) {
                out[static_cast<size_t>(i) * static_cast<size_t>(total_kv) + static_cast<size_t>(j)] =
                    ggml_fp32_to_fp16(0.0f);
            }
        }
    }
}

}  // namespace detail
}  // namespace onion_gguf
