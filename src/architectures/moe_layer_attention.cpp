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
#include <future>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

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
            throw std::runtime_error("execute_moe_layer: moe_host_buf_ capacity exceeded");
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
    moe_ffn_forward(prefix, plan, n_embd, res_scale, sel, h_buf, ffn_in_buf,
                    vram_hits, ram_hits, hybrid_cpu_ram_n1, cpu_backend, hidden, telemetry);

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
