#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/architectures/moe_router.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::qwen4exp_ffn_forward(
    const std::string& prefix,
    const LayerPlan& plan,
    int64_t n_embd,
    int64_t hc_count,
    int64_t hc_width,
    const std::vector<float>& h_ffn_mixed_buf,
    const std::vector<float>& ffn_in_buf,
    const std::vector<float>& ffn_inj_buf,
    const ExpertSelection& sel,
    const std::vector<const ExpertTierCache::VramExpert*>& vram_hits,
    const std::vector<const ExpertTierCache::RamExpert*>& ram_hits,
    bool hybrid_cpu_ram_n1,
    bool cpu_backend,
    std::vector<float>& hidden,
    TelemetryReport& telemetry) {
    // Step 5: Weighted SwiGLU over routed experts + resident shared expert + HC post injection
    const auto gpu_moe_t0 = Clock::now();
    {
        const size_t ctx_size = ggml_tensor_overhead() * (64 + sel.expert_ids.size() * 12) + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_init failed");
        }

        ggml_tensor* h_mix_t  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_width);
        ggml_tensor* ffn_in_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_tensor* inj_t    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_count);
        ggml_set_input(h_mix_t);
        ggml_set_input(ffn_in_t);
        ggml_set_input(inj_t);

        ggml_tensor* moe_sum = nullptr;
        bool all_ram_hits = cpu_backend && mmap_file_.valid() && !sel.expert_ids.empty() &&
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

        for (size_t k = 0; k < sel.expert_ids.size(); ++k) {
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
                const int eid = sel.expert_ids[k];
                const std::string ep = "exp." + std::to_string(eid) + ".";
                w_gate = moe_vram_buf_.get_tensor(0, ep + "gate");
                w_up   = moe_vram_buf_.get_tensor(0, ep + "up");
                w_down = moe_vram_buf_.get_tensor(0, ep + "down");
            }

            ggml_tensor* gate    = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, ffn_in_t));
            ggml_tensor* up      = ggml_mul_mat(ctx.get(), w_up, ffn_in_t);
            ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), gate, up));
            ggml_tensor* scaled  = ggml_scale(ctx.get(), exp_out, sel.weights[k]);
            moe_sum = (moe_sum == nullptr) ? scaled : ggml_add(ctx.get(), moe_sum, scaled);
        }

        // Optional resident shared expert (with optional sigmoid gate)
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

        ggml_tensor* out = (moe_sum != nullptr) ? build_hc_post(ctx.get(), n_embd, hc_count, h_mix_t, moe_sum, inj_t) : h_mix_t;
        ggml_set_output(out);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);

        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_gallocr_alloc_graph failed");
        }

        ggml_backend_tensor_set(h_mix_t, h_ffn_mixed_buf.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        ggml_backend_tensor_set(ffn_in_t, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        ggml_backend_tensor_set(inj_t, ffn_inj_buf.data(), 0, static_cast<size_t>(hc_count) * sizeof(float));
        if (hybrid_cpu_ram_n1) {
            if (ggml_backend_graph_compute_async(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_backend_graph_compute_async failed");
            }
        } else {
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer(ffn): ggml_backend_graph_compute failed");
            }
            ggml_backend_tensor_get(out, hidden.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
        }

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
                const size_t cpu_ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
                ggml_context_ptr cpu_ctx(ggml_init({cpu_ctx_size, nullptr, true}));
                if (!cpu_ctx) {
                    throw std::runtime_error("execute_qwen4exp_layer(hybrid-cpu-n1): ggml_init failed");
                }
                auto make_3d_mmap = [&](const TensorLocation& loc) {
                    ggml_tensor* t = ggml_new_tensor(cpu_ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                    t->data = const_cast<uint8_t*>(mmap_data_for_shard(loc.shard_idx) + loc.raw_file_offset);
                    return t;
                };
                ggml_tensor* w_gate_3d = make_3d_mmap(plan.moe.gate_exps);
                ggml_tensor* w_up_3d   = make_3d_mmap(plan.moe.up_exps);
                ggml_tensor* w_down_3d = make_3d_mmap(plan.moe.down_exps);

                ggml_tensor* ffn_in_3d = ggml_new_tensor_3d(cpu_ctx.get(), GGML_TYPE_F32, n_embd, 1, 1);
                ggml_tensor* ids_t     = ggml_new_tensor_2d(cpu_ctx.get(), GGML_TYPE_I32, n_cpu_exps, 1);
                ggml_tensor* w_t       = ggml_new_tensor_3d(cpu_ctx.get(), GGML_TYPE_F32, 1, n_cpu_exps, 1);
                ggml_set_input(ffn_in_3d);
                ggml_set_input(ids_t);
                ggml_set_input(w_t);

                ggml_tensor* g_out    = ggml_mul_mat_id(cpu_ctx.get(), w_gate_3d, ffn_in_3d, ids_t);
                ggml_tensor* u_out    = ggml_mul_mat_id(cpu_ctx.get(), w_up_3d, ffn_in_3d, ids_t);
                ggml_tensor* act      = ggml_mul(cpu_ctx.get(), ggml_silu(cpu_ctx.get(), g_out), u_out);
                ggml_tensor* exp_out  = ggml_mul_mat_id(cpu_ctx.get(), w_down_3d, act, ids_t);
                ggml_tensor* weighted = ggml_mul(cpu_ctx.get(), exp_out, w_t);
                ggml_tensor* cpu_sum  = nullptr;
                for (int64_t k = 0; k < n_cpu_exps; ++k) {
                    ggml_tensor* slice = ggml_view_1d(cpu_ctx.get(), weighted, n_embd,
                                                      static_cast<size_t>(k) * weighted->nb[1]);
                    cpu_sum = (cpu_sum == nullptr) ? slice : ggml_add(cpu_ctx.get(), cpu_sum, slice);
                }
                if (cpu_sum->view_src != nullptr) {
                    cpu_sum = ggml_cont(cpu_ctx.get(), cpu_sum);
                }
                ggml_set_output(cpu_sum);

                ggml_cgraph* cpu_gf = ggml_new_graph(cpu_ctx.get());
                ggml_build_forward_expand(cpu_gf, cpu_sum);
                if (!ggml_gallocr_reserve(cpu_graph_allocr_.get(), cpu_gf) ||
                    !ggml_gallocr_alloc_graph(cpu_graph_allocr_.get(), cpu_gf)) {
                    throw std::runtime_error("execute_qwen4exp_layer(hybrid-cpu-n1): ggml_gallocr_alloc_graph failed");
                }
                ggml_backend_tensor_set(ffn_in_3d, ffn_in_buf.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
                ggml_backend_tensor_set(ids_t, cpu_ids.data(), 0, cpu_ids.size() * sizeof(int32_t));
                ggml_backend_tensor_set(w_t, cpu_ws.data(), 0, cpu_ws.size() * sizeof(float));
                if (ggml_backend_graph_compute(cpu_fallback_backend_.get(), cpu_gf) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("execute_qwen4exp_layer(hybrid-cpu-n1): ggml_backend_graph_compute failed");
                }
                cpu_out.resize(static_cast<size_t>(n_embd));
                ggml_backend_tensor_get(cpu_sum, cpu_out.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
                telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
            }
            ggml_backend_synchronize(compute_backend_.get());
            ggml_backend_tensor_get(out, hidden.data(), 0, static_cast<size_t>(hc_width) * sizeof(float));
            if (!cpu_out.empty()) {
                for (int64_t c = 0; c < hc_count; ++c) {
                    const float w_inj = 2.0f / (1.0f + std::exp(-ffn_inj_buf[static_cast<size_t>(c)]));
                    float* dst = hidden.data() + static_cast<size_t>(c * n_embd);
                    for (int64_t j = 0; j < n_embd; ++j) {
                        dst[j] += cpu_out[static_cast<size_t>(j)] * w_inj;
                    }
                }
            }
        }
    }
    const auto gpu_moe_t1 = Clock::now();
    telemetry.gpu_compute_ms += elapsed_ms(gpu_moe_t0, gpu_moe_t1);

}

}  // namespace onion_gguf
