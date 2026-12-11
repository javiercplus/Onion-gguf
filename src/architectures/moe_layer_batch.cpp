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
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onion_gguf {

using namespace detail;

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
    const LayerPlan& plan = index_.layers().at(static_cast<size_t>(layer_idx));
    if (B == 1 || (plan.is_recurrent && index_.hparams().is_mamba2_hybrid())) {
        for (size_t b = 0; b < B; ++b) {
            execute_moe_layer(layer_idx, start_pos + static_cast<int32_t>(b), vram_slot, pinned,
                              hiddens[b], telemetry);
        }
        return;
    }

    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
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

    const bool use_mamba2 = plan.is_recurrent && index_.hparams().is_mamba2_hybrid();
    const bool use_kda    = plan.is_recurrent && index_.hparams().is_bailingmoe3();
    const bool use_mla    = plan.is_mla;
    const int kv_layer = kv_layer_map_.at(static_cast<size_t>(layer_idx));

    std::vector<std::vector<float>> h_bufs(B, std::vector<float>(static_cast<size_t>(n_embd)));
    std::vector<std::vector<float>> ffn_in_bufs(B, std::vector<float>(static_cast<size_t>(n_embd)));
    std::vector<ExpertSelection> sels(B);

    const auto gpu_attn_t0 = Clock::now();

    // --- Fast path: one batched FlashAttention + router graph for all B tokens. ---
    bool batched_done = false;
    const bool batch_eligible = !use_mamba2 && !use_kda && !use_mla && !kv_cache_.is_offloaded();
    if (batch_eligible) {
        const size_t ctx_size = ggml_tensor_overhead() * 256 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (ctx) {
            ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd,
                                                static_cast<int64_t>(B));
            ggml_set_input(x);
            ggml_tensor* pos_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32,
                                                    static_cast<int64_t>(B));
            ggml_set_input(pos_t);

            ggml_tensor* cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, eps), attn_norm);
            GqaBatchResult ar = build_gqa_attention_batch(
                ctx.get(), compute_backend_.get(), index_.hparams(), weights, prefix, cur, pos_t,
                start_pos, kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer),
                is_cuda_, flash_attn_active_, plan.is_swa);

            if (ar.supported) {
                ggml_tensor* attn_out = ar.attn_out;
                if (res_scale != 1.0f) {
                    attn_out = ggml_scale(ctx.get(), attn_out, res_scale);
                }
                ggml_tensor* h = ggml_add(ctx.get(), x, attn_out);  // [n_embd, B]
                ggml_tensor* ffn_in = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), h, eps), ffn_norm);
                ggml_set_output(h);
                ggml_set_output(ffn_in);

                ggml_cgraph* gf = ggml_new_graph(ctx.get());
                if (ar.k_write) ggml_build_forward_expand(gf, ar.k_write);
                if (ar.v_write) ggml_build_forward_expand(gf, ar.v_write);
                ggml_build_forward_expand(gf, h);
                ggml_build_forward_expand(gf, ffn_in);

                if (ggml_gallocr_reserve(graph_allocr_.get(), gf) &&
                    ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                    auto require_buf = [](ggml_tensor* t, const char* n) {
                        if (t == nullptr || t->buffer == nullptr) {
                            throw std::runtime_error(std::string("batch attn: tensor buffer not set: ") + n);
                        }
                    };
                    require_buf(x, "x");
                    require_buf(ar.mask, "mask");
                    require_buf(h, "h");
                    require_buf(ffn_in, "ffn_in");
                    std::vector<float> xmat(static_cast<size_t>(n_embd) * B);
                    for (size_t b = 0; b < B; ++b) {
                        std::memcpy(xmat.data() + b * static_cast<size_t>(n_embd), hiddens[b].data(),
                                    static_cast<size_t>(n_embd) * sizeof(float));
                    }
                    ggml_backend_tensor_set(x, xmat.data(), 0, xmat.size() * sizeof(float));

                    std::vector<int32_t> posv(B);
                    for (size_t b = 0; b < B; ++b) {
                        posv[b] = start_pos + static_cast<int32_t>(b);
                    }
                    if (pos_t->buffer != nullptr) {
                        ggml_backend_tensor_set(pos_t, posv.data(), 0, posv.size() * sizeof(int32_t));
                    }

                    if (ar.mask != nullptr) {
                        std::vector<ggml_fp16_t> maskv;
                        fill_causal_mask(maskv, ar.total_kv, ar.kv_start, B, start_pos,
                                         index_.hparams().sliding_window, plan.is_swa);
                        ggml_backend_tensor_set(ar.mask, maskv.data(), 0,
                                                maskv.size() * sizeof(ggml_fp16_t));
                    }

                    if (ggml_backend_graph_compute(compute_backend_.get(), gf) == GGML_STATUS_SUCCESS) {
                        std::vector<float> hmat(static_cast<size_t>(n_embd) * B);
                        std::vector<float> fmat(static_cast<size_t>(n_embd) * B);
                        ggml_backend_tensor_get(h, hmat.data(), 0, hmat.size() * sizeof(float));
                        ggml_backend_tensor_get(ffn_in, fmat.data(), 0, fmat.size() * sizeof(float));
                        for (size_t b = 0; b < B; ++b) {
                            std::memcpy(h_bufs[b].data(), hmat.data() + b * static_cast<size_t>(n_embd),
                                        static_cast<size_t>(n_embd) * sizeof(float));
                            std::memcpy(ffn_in_bufs[b].data(), fmat.data() + b * static_cast<size_t>(n_embd),
                                        static_cast<size_t>(n_embd) * sizeof(float));
                        }
                        sels = evaluate_moe_router_batch(
                            compute_backend_.get(), graph_allocr_.get(), router_w, fmat.data(), B,
                            plan.moe.n_experts_used, router_b, use_sigmoid, exp_probs_b);
                        if (index_.hparams().expert_weights_scale != 1.0f) {
                            for (auto& sel : sels) {
                                for (float& w : sel.weights) {
                                    w *= index_.hparams().expert_weights_scale;
                                }
                            }
                        }
                        batched_done = true;
                    }
                }
            }
        }
    }

    if (!batched_done) {
        // --- Fallback: per-token attention + router. ---
        const size_t ctx_size = ggml_tensor_overhead() * 192 + ggml_graph_overhead();
        for (size_t b = 0; b < B; ++b) {
            const int32_t pos = start_pos + static_cast<int32_t>(b);
            if (!use_mamba2 && !use_kda) {
                kv_cache_.prepare_layer_kv(kv_layer, pos);
            }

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
                    kv_cache_.k_tensor(kv_layer), kv_cache_.v_tensor(kv_layer), is_cuda_,
                    flash_attn_active_, plan.is_swa);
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

    moe_batch_experts(prefix, plan, layer_idx, B, n_embd, res_scale, sels, h_bufs, ffn_in_bufs,
                      vram_union, non_vram_union, expert_users, pinned, vram_slot, hiddens, telemetry);
}

}  // namespace onion_gguf
