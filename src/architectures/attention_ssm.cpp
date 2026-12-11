#include "onion_gguf/architectures/attention.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace onion_gguf {
namespace detail {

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

}  // namespace detail
}  // namespace onion_gguf
