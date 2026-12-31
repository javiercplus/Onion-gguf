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
#include <vector>

namespace onion_gguf {

using namespace detail;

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

        ggml_tensor* h_mid = build_hc_post(ctx.get(), n_embd, hc_count, hc_attn.h_mixed, sub_out, hc_attn.inj);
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
    const bool hybrid_cpu_ram_n1 = tier2_compute_ != Tier2ComputePolicy::GpuStream &&
                                   !cpu_backend && is_cuda_ && cpu_fallback_backend_ != nullptr &&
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
        r.shard_idx = slice.shard_idx;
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
    qwen4exp_ffn_forward(prefix, plan, n_embd, hc_count, hc_width, h_ffn_mixed_buf, ffn_in_buf,
                         ffn_inj_buf, sel, vram_hits, ram_hits, hybrid_cpu_ram_n1, cpu_backend,
                         hidden, telemetry);

    if (!dma_plan.tensors.empty()) {
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    telemetry.experts_loaded  += sel.expert_ids.size();
    telemetry.experts_skipped += static_cast<size_t>(plan.moe.n_experts) - sel.expert_ids.size();

}

}  // namespace onion_gguf
