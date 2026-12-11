#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/architectures/moe_router.hpp"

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

void DoubleBufferedPipeline::moe_batch_experts(
    const std::string& prefix, const LayerPlan& plan, int layer_idx, size_t B,
    int64_t n_embd, float res_scale, const std::vector<ExpertSelection>& sels,
    const std::vector<std::vector<float>>& h_bufs,
    const std::vector<std::vector<float>>& ffn_in_bufs,
    const std::vector<int>& vram_union, const std::vector<int>& non_vram_union,
    std::unordered_map<int, std::vector<std::pair<size_t, float>>>& expert_users,
    bool pinned, size_t vram_slot, std::vector<std::vector<float>>& hiddens,
    TelemetryReport& telemetry) {
    // Accumulator initialized to residual h_bufs[b]
    std::vector<std::vector<float>> accum = h_bufs;

    ggml_tensor* gate_exps_b = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_exps.bias");
    ggml_tensor* up_exps_b   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_exps.bias");
    ggml_tensor* down_exps_b = find_resident_or_null(resident_tensors_, prefix + "ffn_down_exps.bias");
    const bool use_oai_swiglu = index_.hparams().is_gpt_oss();
    const float swiglu_limit  = index_.hparams().swiglu_limit;

    auto apply_expert_to_users = [&](int eid,
                                     ggml_tensor* w_gate,
                                     ggml_tensor* w_up,
                                     ggml_tensor* w_down,
                                     const std::vector<std::pair<size_t, float>>& users) {
        const auto t0 = Clock::now();
        const size_t U = users.size();
        if (U == 0) {
            return;
        }
        const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("execute_moe_layer_batch(ffn): ggml_init failed");
        }
        ggml_tensor* ffn_in_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
        ggml_tensor* acc_mat    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
        ggml_tensor* w_mat      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, static_cast<int64_t>(U));
        ggml_set_input(ffn_in_mat);
        ggml_set_input(acc_mat);
        ggml_set_input(w_mat);

        ggml_tensor* g_out = ggml_mul_mat(ctx.get(), w_gate, ffn_in_mat);
        if (gate_exps_b != nullptr) {
            ggml_tensor* bg = ggml_view_1d(ctx.get(), gate_exps_b, gate_exps_b->ne[0],
                                           static_cast<size_t>(eid) * gate_exps_b->nb[1]);
            g_out = ggml_add(ctx.get(), g_out, ggml_reshape_2d(ctx.get(), bg, gate_exps_b->ne[0], 1));
        }
        ggml_tensor* u_out = ggml_mul_mat(ctx.get(), w_up, ffn_in_mat);
        if (up_exps_b != nullptr) {
            ggml_tensor* bu = ggml_view_1d(ctx.get(), up_exps_b, up_exps_b->ne[0],
                                           static_cast<size_t>(eid) * up_exps_b->nb[1]);
            u_out = ggml_add(ctx.get(), u_out, ggml_reshape_2d(ctx.get(), bu, up_exps_b->ne[0], 1));
        }
        ggml_tensor* act = use_oai_swiglu
                               ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                               : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
        ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, act);
        if (down_exps_b != nullptr) {
            ggml_tensor* bd = ggml_view_1d(ctx.get(), down_exps_b, down_exps_b->ne[0],
                                           static_cast<size_t>(eid) * down_exps_b->nb[1]);
            exp_out = ggml_add(ctx.get(), exp_out, ggml_reshape_2d(ctx.get(), bd, down_exps_b->ne[0], 1));
        }
        ggml_tensor* scaled = ggml_mul(ctx.get(), exp_out, w_mat);
        if (res_scale != 1.0f) {
            scaled = ggml_scale(ctx.get(), scaled, res_scale);
        }
        ggml_tensor* out = ggml_add(ctx.get(), acc_mat, scaled);
        ggml_set_output(out);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_moe_layer_batch(ffn): ggml_gallocr_alloc_graph failed");
        }

        std::vector<float> in_flat(U * static_cast<size_t>(n_embd));
        std::vector<float> acc_flat(U * static_cast<size_t>(n_embd));
        std::vector<float> w_flat(U);
        for (size_t u = 0; u < U; ++u) {
            const size_t b = users[u].first;
            std::memcpy(in_flat.data() + u * static_cast<size_t>(n_embd),
                        ffn_in_bufs[b].data(), static_cast<size_t>(n_embd) * sizeof(float));
            std::memcpy(acc_flat.data() + u * static_cast<size_t>(n_embd),
                        accum[b].data(), static_cast<size_t>(n_embd) * sizeof(float));
            w_flat[u] = users[u].second;
        }
        ggml_backend_tensor_set(ffn_in_mat, in_flat.data(), 0, in_flat.size() * sizeof(float));
        ggml_backend_tensor_set(acc_mat, acc_flat.data(), 0, acc_flat.size() * sizeof(float));
        ggml_backend_tensor_set(w_mat, w_flat.data(), 0, w_flat.size() * sizeof(float));

        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_moe_layer_batch(ffn): ggml_backend_graph_compute failed");
        }

        std::vector<float> out_flat(U * static_cast<size_t>(n_embd));
        ggml_backend_tensor_get(out, out_flat.data(), 0, out_flat.size() * sizeof(float));
        for (size_t u = 0; u < U; ++u) {
            const size_t b = users[u].first;
            std::memcpy(accum[b].data(), out_flat.data() + u * static_cast<size_t>(n_embd),
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        const auto t1 = Clock::now();
        telemetry.gpu_compute_ms += elapsed_ms(t0, t1);
    };

    // Step 4a & 4b: Split RAM vs Disk experts, and overlap GPU (VRAM experts) || CPU (RAM experts + Decompress-Once L3)
    const bool use_hybrid_cpu_moe =
        ggml_backend_is_cpu(compute_backend_.get()) ||
        (hybrid_prefill_threshold_ > 0 &&
         B >= hybrid_prefill_threshold_ &&
         cpu_fallback_backend_ != nullptr);

    std::vector<int> ram_union;
    std::vector<int> stream_union;
    if (use_hybrid_cpu_moe) {
        ram_union.reserve(non_vram_union.size());
        stream_union.reserve(non_vram_union.size());
        for (int eid : non_vram_union) {
            if (expert_cache_.find_ram(layer_idx, eid) != nullptr) {
                ram_union.push_back(eid);
            } else {
                stream_union.push_back(eid);
            }
        }
    } else {
        stream_union = non_vram_union;
    }

    // Predictive mmap prefetch for hot experts of next MoE layer (eliminates minor page faults)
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

    const bool can_overlap_gpu_cpu =
        use_hybrid_cpu_moe &&
        cpu_fallback_backend_ != nullptr &&
        !vram_union.empty() &&
        !ram_union.empty() &&
        gate_exps_b == nullptr && up_exps_b == nullptr && down_exps_b == nullptr;

    std::vector<std::vector<float>> accum_cpu;
    if (can_overlap_gpu_cpu) {
        accum_cpu.assign(B, std::vector<float>(static_cast<size_t>(n_embd), 0.0f));
    }

    auto run_cpu_moe_branch = [&]() {
        if (!use_hybrid_cpu_moe || ram_union.empty()) return;
        ggml_backend_t hybrid_be =
            cpu_fallback_backend_ ? cpu_fallback_backend_.get() : compute_backend_.get();
        ggml_gallocr_t hybrid_allocr =
            cpu_graph_allocr_ ? cpu_graph_allocr_.get() : graph_allocr_.get();

        auto& cpu_dst = can_overlap_gpu_cpu ? accum_cpu : accum;
        const auto cpu_t0 = Clock::now();

        if (ggml_backend_is_cpu(hybrid_be) && mmap_file_.valid() &&
            vram_union.empty() && stream_union.empty() &&
            plan.moe.gate_exps.n_dims == 3 && plan.moe.up_exps.n_dims == 3 &&
            plan.moe.down_exps.n_dims == 3) {
            const int64_t top_k = static_cast<int64_t>(sels[0].expert_ids.size());
            const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(fused-cpu): ggml_init failed");
            }
            auto make_3d_mmap = [&](const TensorLocation& loc) {
                ggml_tensor* t = ggml_new_tensor(ctx.get(), loc.type, loc.n_dims, loc.ne.data());
                t->data = const_cast<uint8_t*>(mmap_file_.data() + loc.raw_file_offset);
                return t;
            };
            ggml_tensor* w_gate_3d = make_3d_mmap(plan.moe.gate_exps);
            ggml_tensor* w_up_3d   = make_3d_mmap(plan.moe.up_exps);
            ggml_tensor* w_down_3d = make_3d_mmap(plan.moe.down_exps);

            ggml_tensor* ffn_in_3d = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, 1, static_cast<int64_t>(B));
            ggml_tensor* ids_2d    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, top_k, static_cast<int64_t>(B));
            ggml_set_input(ffn_in_3d);
            ggml_set_input(ids_2d);

            ggml_tensor* g_out = ggml_mul_mat_id(ctx.get(), w_gate_3d, ffn_in_3d, ids_2d);
            if (gate_exps_b != nullptr) {
                g_out = ggml_add_id(ctx.get(), g_out, gate_exps_b, ids_2d);
            }
            ggml_tensor* u_out = ggml_mul_mat_id(ctx.get(), w_up_3d, ffn_in_3d, ids_2d);
            if (up_exps_b != nullptr) {
                u_out = ggml_add_id(ctx.get(), u_out, up_exps_b, ids_2d);
            }
            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat_id(ctx.get(), w_down_3d, act, ids_2d);
            if (down_exps_b != nullptr) {
                exp_out = ggml_add_id(ctx.get(), exp_out, down_exps_b, ids_2d);
            }
            ggml_set_output(exp_out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, exp_out);
            if (!ggml_gallocr_reserve(hybrid_allocr, gf) ||
                !ggml_gallocr_alloc_graph(hybrid_allocr, gf)) {
                throw std::runtime_error("execute_moe_layer_batch(fused-cpu): ggml_gallocr_alloc_graph failed");
            }

            std::vector<float> batch_in(B * static_cast<size_t>(n_embd));
            std::vector<int32_t> batch_ids(B * static_cast<size_t>(top_k));
            for (size_t b = 0; b < B; ++b) {
                std::memcpy(batch_in.data() + b * static_cast<size_t>(n_embd),
                            ffn_in_bufs[b].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
                for (int64_t k = 0; k < top_k; ++k) {
                    batch_ids[b * static_cast<size_t>(top_k) + static_cast<size_t>(k)] =
                        sels[b].expert_ids[static_cast<size_t>(k)];
                }
            }
            ggml_backend_tensor_set(ffn_in_3d, batch_in.data(), 0, batch_in.size() * sizeof(float));
            ggml_backend_tensor_set(ids_2d, batch_ids.data(), 0, batch_ids.size() * sizeof(int32_t));

            if (ggml_backend_graph_compute(hybrid_be, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(fused-cpu): ggml_backend_graph_compute failed");
            }

            std::vector<float> batch_out(B * static_cast<size_t>(top_k) * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(exp_out, batch_out.data(), 0, batch_out.size() * sizeof(float));
            for (size_t b = 0; b < B; ++b) {
                float* dst = cpu_dst[b].data();
                for (int64_t k = 0; k < top_k; ++k) {
                    const float scale = sels[b].weights[static_cast<size_t>(k)] * res_scale;
                    const float* src = batch_out.data() +
                                       (b * static_cast<size_t>(top_k) + static_cast<size_t>(k)) * static_cast<size_t>(n_embd);
                    for (int64_t j = 0; j < n_embd; ++j) {
                        dst[j] += src[j] * scale;
                    }
                }
            }
            telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
            return;
        }

        std::vector<float> batch_in;
        std::vector<float> batch_out;
        std::vector<uint8_t> bg_bytes, bu_bytes, bd_bytes;

        for (int eid : ram_union) {
            const auto* re = expert_cache_.find_ram(layer_idx, eid);
            const auto& users = expert_users[eid];
            const size_t U = users.size();
            if (!re || U == 0) {
                continue;
            }

            const TensorLocation g_loc = plan.moe.slice_for_expert(plan.moe.gate_exps, eid, "gate");
            const TensorLocation u_loc = plan.moe.slice_for_expert(plan.moe.up_exps,   eid, "up");
            const TensorLocation d_loc = plan.moe.slice_for_expert(plan.moe.down_exps, eid, "down");

            const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(hybrid-cpu): ggml_init failed");
            }

            // Decompress-Once into reusable L3 F16 scratchpad when B >= 64 and U >= 4
            const bool decompress_l3 = (B >= 128 && U >= 8);
            ggml_tensor* w_gate = make_cpu_expert_weight(
                ctx.get(), g_loc, re->gate, decompress_l3, moe_l3_gate_, moe_dequant_row_tmp_);
            ggml_tensor* w_up   = make_cpu_expert_weight(
                ctx.get(), u_loc, re->up,   decompress_l3, moe_l3_up_,   moe_dequant_row_tmp_);
            ggml_tensor* w_down = make_cpu_expert_weight(
                ctx.get(), d_loc, re->down, decompress_l3, moe_l3_down_, moe_dequant_row_tmp_);

            ggml_tensor* ffn_in_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
            ggml_set_input(ffn_in_mat);

            ggml_tensor* g_out = ggml_mul_mat(ctx.get(), w_gate, ffn_in_mat);
            ggml_tensor* bg_t = nullptr;
            if (gate_exps_b != nullptr) {
                bg_t = ggml_new_tensor_1d(ctx.get(), gate_exps_b->type, gate_exps_b->ne[0]);
                ggml_set_input(bg_t);
                g_out = ggml_add(ctx.get(), g_out, bg_t);
            }

            ggml_tensor* u_out = ggml_mul_mat(ctx.get(), w_up, ffn_in_mat);
            ggml_tensor* bu_t = nullptr;
            if (up_exps_b != nullptr) {
                bu_t = ggml_new_tensor_1d(ctx.get(), up_exps_b->type, up_exps_b->ne[0]);
                ggml_set_input(bu_t);
                u_out = ggml_add(ctx.get(), u_out, bu_t);
            }

            ggml_tensor* act = use_oai_swiglu
                                   ? ggml_swiglu_oai(ctx.get(), g_out, u_out, 1.702f, swiglu_limit)
                                   : ggml_mul(ctx.get(), ggml_silu(ctx.get(), g_out), u_out);
            ggml_tensor* exp_out = ggml_mul_mat(ctx.get(), w_down, act);
            ggml_tensor* bd_t = nullptr;
            if (down_exps_b != nullptr) {
                bd_t = ggml_new_tensor_1d(ctx.get(), down_exps_b->type, down_exps_b->ne[0]);
                ggml_set_input(bd_t);
                exp_out = ggml_add(ctx.get(), exp_out, bd_t);
            }
            ggml_set_output(exp_out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, exp_out);
            if (!ggml_gallocr_reserve(hybrid_allocr, gf) ||
                !ggml_gallocr_alloc_graph(hybrid_allocr, gf)) {
                throw std::runtime_error("execute_moe_layer_batch(hybrid-cpu): ggml_gallocr_alloc_graph failed");
            }

            batch_in.resize(U * static_cast<size_t>(n_embd));
            for (size_t u = 0; u < U; ++u) {
                std::memcpy(batch_in.data() + u * static_cast<size_t>(n_embd),
                            ffn_in_bufs[users[u].first].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            ggml_backend_tensor_set(ffn_in_mat, batch_in.data(), 0, batch_in.size() * sizeof(float));

            if (bg_t != nullptr) {
                const size_t nbytes = ggml_nbytes(bg_t);
                bg_bytes.resize(nbytes);
                ggml_backend_tensor_get(gate_exps_b, bg_bytes.data(),
                                        static_cast<size_t>(eid) * gate_exps_b->nb[1], nbytes);
                ggml_backend_tensor_set(bg_t, bg_bytes.data(), 0, nbytes);
            }
            if (bu_t != nullptr) {
                const size_t nbytes = ggml_nbytes(bu_t);
                bu_bytes.resize(nbytes);
                ggml_backend_tensor_get(up_exps_b, bu_bytes.data(),
                                        static_cast<size_t>(eid) * up_exps_b->nb[1], nbytes);
                ggml_backend_tensor_set(bu_t, bu_bytes.data(), 0, nbytes);
            }
            if (bd_t != nullptr) {
                const size_t nbytes = ggml_nbytes(bd_t);
                bd_bytes.resize(nbytes);
                ggml_backend_tensor_get(down_exps_b, bd_bytes.data(),
                                        static_cast<size_t>(eid) * down_exps_b->nb[1], nbytes);
                ggml_backend_tensor_set(bd_t, bd_bytes.data(), 0, nbytes);
            }

            if (ggml_backend_graph_compute(hybrid_be, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(hybrid-cpu): ggml_backend_graph_compute failed");
            }

            batch_out.resize(U * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(exp_out, batch_out.data(), 0, batch_out.size() * sizeof(float));
            for (size_t u = 0; u < U; ++u) {
                const size_t b = users[u].first;
                const float scale = users[u].second * res_scale;
                const float* src = batch_out.data() + u * static_cast<size_t>(n_embd);
                float* dst = cpu_dst[b].data();
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += src[j] * scale;
                }
            }
        }
        telemetry.gpu_compute_ms += elapsed_ms(cpu_t0, Clock::now());
    };

    if (can_overlap_gpu_cpu) {
        std::future<void> cpu_fut = std::async(std::launch::async, run_cpu_moe_branch);
        for (int eid : vram_union) {
            const auto* ve = expert_cache_.find_vram(layer_idx, eid);
            apply_expert_to_users(eid, ve->gate, ve->up, ve->down, expert_users[eid]);
        }
        cpu_fut.get();
        for (size_t b = 0; b < B; ++b) {
            float* dst = accum[b].data();
            const float* src = accum_cpu[b].data();
            for (int64_t j = 0; j < n_embd; ++j) {
                dst[j] += src[j];
            }
        }
    } else {
        for (int eid : vram_union) {
            const auto* ve = expert_cache_.find_vram(layer_idx, eid);
            apply_expert_to_users(eid, ve->gate, ve->up, ve->down, expert_users[eid]);
        }
        run_cpu_moe_branch();
    }

    // Step 4c: Stream remaining non-VRAM union experts in chunks of top_k (reusing existing moe_host_buf_ & moe_vram_buf_)
    const size_t chunk_max = std::max<size_t>(1, static_cast<size_t>(plan.moe.n_experts_used));
    for (size_t off = 0; off < stream_union.size(); off += chunk_max) {
        const size_t end = std::min(stream_union.size(), off + chunk_max);
        LayerPlan dma_plan;
        dma_plan.layer_idx = layer_idx;
        std::vector<ReadvRequest> readv_reqs;
        std::vector<const void*> dma_src_ptrs;
        size_t host_cursor = 0;
        size_t nvme_bytes_read = 0;
        uint8_t* moe_host_base = moe_host_buf_.data();
        const bool stage_mmap_pinned = expert_cache_.ram_mapped() && moe_host_buf_.is_pinned();

        auto append_disk_slice = [&](const TensorLocation& packed, int eid, const std::string& sname) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
            ReadvRequest r;
            r.aligned_offset = slice.aligned_offset;
            r.iovs.push_back(iovec{moe_host_base + host_cursor, slice.aligned_size});
            readv_reqs.push_back(std::move(r));
            dma_src_ptrs.push_back(moe_host_base + host_cursor + slice.head_pad);
            host_cursor += slice.aligned_size;
            nvme_bytes_read += slice.aligned_size;
            dma_plan.tensors.push_back(std::move(slice));
        };

        auto append_ram_slice = [&](const TensorLocation& packed, int eid, const std::string& sname, const uint8_t* ptr) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
            if (stage_mmap_pinned && host_cursor + align_up_size(slice.raw_size, kDirectIoBlockSize) <= moe_host_buf_.capacity()) {
                uint8_t* staged = moe_host_base + host_cursor;
                std::memcpy(staged, ptr, slice.raw_size);
                dma_src_ptrs.push_back(staged);
                host_cursor += align_up_size(slice.raw_size, kDirectIoBlockSize);
            } else {
                dma_src_ptrs.push_back(ptr);
            }
            dma_plan.tensors.push_back(std::move(slice));
        };

        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            if (const auto* re = expert_cache_.find_ram(layer_idx, eid)) {
                append_ram_slice(plan.moe.gate_exps, eid, ep + "gate", re->gate);
                append_ram_slice(plan.moe.up_exps,   eid, ep + "up",   re->up);
                append_ram_slice(plan.moe.down_exps, eid, ep + "down", re->down);
            } else {
                append_disk_slice(plan.moe.gate_exps, eid, ep + "gate");
                append_disk_slice(plan.moe.up_exps,   eid, ep + "up");
                append_disk_slice(plan.moe.down_exps, eid, ep + "down");
            }
        }

        if (!readv_reqs.empty()) {
            const auto io_t0 = Clock::now();
            reader_.readv_batch(readv_reqs);
            const auto io_t1 = Clock::now();
            telemetry.nvme_read_ms += elapsed_ms(io_t0, io_t1);
            telemetry.bytes_read_nvme += nvme_bytes_read;
        }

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

        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            apply_expert_to_users(
                eid,
                moe_vram_buf_.get_tensor(0, ep + "gate"),
                moe_vram_buf_.get_tensor(0, ep + "up"),
                moe_vram_buf_.get_tensor(0, ep + "down"),
                expert_users[eid]);
        }
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }
    moe_apply_shared_expert_batch(prefix, B, n_embd, res_scale, ffn_in_bufs, accum, telemetry);

    hiddens = std::move(accum);
    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    const size_t unique_loaded = vram_union.size() + non_vram_union.size();
    telemetry.experts_loaded  += unique_loaded;
    telemetry.experts_skipped += (static_cast<size_t>(plan.moe.n_experts) > unique_loaded)
                                     ? (static_cast<size_t>(plan.moe.n_experts) - unique_loaded)
                                     : 0;

}

}  // namespace onion_gguf
