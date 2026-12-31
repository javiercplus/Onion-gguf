#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/architectures/moe_router.hpp"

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

void DoubleBufferedPipeline::moe_ffn_forward(const std::string& prefix,
                                             const LayerPlan& plan,
                                             int64_t n_embd,
                                             float res_scale,
                                             const ExpertSelection& sel,
                                             const std::vector<float>& h_buf,
                                             const std::vector<float>& ffn_in_buf,
                                             const std::vector<const ExpertTierCache::VramExpert*>& vram_hits,
                                             const std::vector<const ExpertTierCache::RamExpert*>& ram_hits,
                                             bool hybrid_cpu_ram_n1,
                                             bool cpu_backend,
                                             std::vector<float>& hidden,
                                             TelemetryReport& telemetry) {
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
        bool all_ram_hits = fuse_moe_decode_ && cpu_backend && mmap_file_.valid() && !sel.expert_ids.empty() &&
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
                t->data = const_cast<uint8_t*>(mmap_data_for_shard(loc.shard_idx) + loc.raw_file_offset);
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
                t->data = const_cast<uint8_t*>(mmap_data_for_shard(loc.shard_idx) + loc.raw_file_offset);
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

}

}  // namespace onion_gguf
