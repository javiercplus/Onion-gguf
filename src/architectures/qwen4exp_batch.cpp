#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/architectures/moe_router.hpp"
#include "onion_gguf/runtime/pipeline_support.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onion_gguf {

using namespace detail;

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

    const bool tier2_stream = (tier2_compute_ == Tier2ComputePolicy::GpuStream);
    const bool tier2_cpu    = (tier2_compute_ == Tier2ComputePolicy::Cpu);
    const bool use_hybrid_cpu_moe =
        !tier2_stream &&
        (ggml_backend_is_cpu(compute_backend_.get()) || tier2_cpu ||
         (hybrid_prefill_threshold_ > 0 &&
          B >= hybrid_prefill_threshold_ &&
          cpu_fallback_backend_ != nullptr));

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

    qwen4exp_batch_experts(prefix, plan, layer_idx, B, n_embd, hc_count, h_ffn_mixed_bufs, ffn_in_bufs,
                           ffn_inj_bufs, vram_union, ram_union, stream_union, expert_users,
                           use_hybrid_cpu_moe, pinned, vram_slot, hiddens, telemetry);

}

}  // namespace onion_gguf
