#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
#include "ggml-vulkan.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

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

}  // namespace onion_gguf
