#include "onion_gguf/runtime/pipeline.hpp"

#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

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

void DoubleBufferedPipeline::execute_dense_layer_batch(int layer_idx,
                                                       int32_t start_pos,
                                                       size_t vram_slot,
                                                       bool pinned,
                                                       std::vector<std::vector<float>>& hiddens,
                                                       TelemetryReport& telemetry) {
    const size_t B = hiddens.size();
    const LayerPlan& plan = index_.layers().at(static_cast<size_t>(layer_idx));
    const bool use_mamba2 = plan.is_recurrent && index_.hparams().is_mamba2_hybrid();
    const bool use_kda    = plan.is_recurrent && index_.hparams().is_bailingmoe3();
    const bool use_mla    = plan.is_mla;
    if (B <= 1 || use_mamba2 || use_kda || use_mla || kv_cache_.is_offloaded()) {
        for (size_t b = 0; b < B; ++b) {
            execute_dense_layer(layer_idx, start_pos + static_cast<int32_t>(b), vram_slot, pinned, hiddens[b]);
        }
        return;
    }

    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const LayerTensorView weights{vram_cache_, vram_ring_, layer_idx, vram_slot, pinned};
    ggml_tensor* attn_norm = weights.get(prefix + "attn_norm.weight");
    ggml_tensor* ffn_norm  = weights.get(prefix + "ffn_norm.weight");
    ggml_tensor* w_gate    = weights.get(prefix + "ffn_gate.weight");
    ggml_tensor* w_up      = weights.get(prefix + "ffn_up.weight");
    ggml_tensor* w_down    = weights.get(prefix + "ffn_down.weight");

    const int64_t n_embd  = index_.hparams().n_embd;
    const float eps       = index_.hparams().rms_norm_eps;
    const float res_scale = index_.hparams().residual_scale;
    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));

    const auto gpu_t0 = Clock::now();
    const size_t ctx_size = ggml_tensor_overhead() * 256 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("execute_dense_layer_batch: ggml_init failed");
    }

    ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(B));
    ggml_set_input(x);
    ggml_tensor* pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, static_cast<int64_t>(B));
    ggml_set_input(pos_t);

    ggml_tensor* cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, eps), attn_norm);
    GqaBatchResult ar = build_gqa_attention_batch(
        ctx.get(), compute_backend_.get(), index_.hparams(), weights, prefix, cur, pos_t, start_pos,
        kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_, flash_attn_active_, plan.is_swa);
    if (!ar.supported) {
        // Layer needs a code path not batched here (gated-Q / unsupported flash attn).
        for (size_t b = 0; b < B; ++b) {
            execute_dense_layer(layer_idx, start_pos + static_cast<int32_t>(b), vram_slot, pinned, hiddens[b]);
        }
        return;
    }

    ggml_tensor* attn_out = (res_scale != 1.0f) ? ggml_scale(ctx.get(), ar.attn_out, res_scale) : ar.attn_out;
    ggml_tensor* h = ggml_add(ctx.get(), x, attn_out);
    ggml_tensor* ffn_in = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), h, eps), ffn_norm);
    ggml_tensor* gate = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, ffn_in));
    ggml_tensor* up   = ggml_mul_mat(ctx.get(), w_up, ffn_in);
    ggml_tensor* ffn  = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), gate, up));
    if (res_scale != 1.0f) {
        ffn = ggml_scale(ctx.get(), ffn, res_scale);
    }
    ggml_tensor* out = ggml_add(ctx.get(), h, ffn);
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    if (ar.k_write) ggml_build_forward_expand(gf, ar.k_write);
    if (ar.v_write) ggml_build_forward_expand(gf, ar.v_write);
    ggml_build_forward_expand(gf, out);

    if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
        !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
        for (size_t b = 0; b < B; ++b) {
            execute_dense_layer(layer_idx, start_pos + static_cast<int32_t>(b), vram_slot, pinned, hiddens[b]);
        }
        return;
    }

    std::vector<float> xmat(static_cast<size_t>(n_embd) * B);
    for (size_t b = 0; b < B; ++b) {
        std::memcpy(xmat.data() + b * static_cast<size_t>(n_embd), hiddens[b].data(),
                    static_cast<size_t>(n_embd) * sizeof(float));
    }
    ggml_backend_tensor_set(x, xmat.data(), 0, xmat.size() * sizeof(float));
    if (pos_t->buffer != nullptr) {
        std::vector<int32_t> posv(B);
        for (size_t b = 0; b < B; ++b) {
            posv[b] = start_pos + static_cast<int32_t>(b);
        }
        ggml_backend_tensor_set(pos_t, posv.data(), 0, posv.size() * sizeof(int32_t));
    }
    if (ar.mask != nullptr) {
        std::vector<ggml_fp16_t> maskv;
        fill_causal_mask(maskv, ar.total_kv, ar.kv_start, B, start_pos,
                         index_.hparams().sliding_window, plan.is_swa);
        ggml_backend_tensor_set(ar.mask, maskv.data(), 0, maskv.size() * sizeof(ggml_fp16_t));
    }

    if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("execute_dense_layer_batch: ggml_backend_graph_compute failed");
    }
    std::vector<float> outmat(static_cast<size_t>(n_embd) * B);
    ggml_backend_tensor_get(out, outmat.data(), 0, outmat.size() * sizeof(float));
    for (size_t b = 0; b < B; ++b) {
        std::memcpy(hiddens[b].data(), outmat.data() + b * static_cast<size_t>(n_embd),
                    static_cast<size_t>(n_embd) * sizeof(float));
    }
    const auto gpu_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_t0, gpu_t1);
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }
}

}  // namespace onion_gguf
