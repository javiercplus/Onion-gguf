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

void DoubleBufferedPipeline::qwen4exp_batch_experts(
    const std::string& prefix,
    const LayerPlan& plan,
    int layer_idx,
    size_t B,
    int64_t n_embd,
    int64_t hc_count,
    const std::vector<std::vector<float>>& h_ffn_mixed_bufs,
    const std::vector<std::vector<float>>& ffn_in_bufs,
    const std::vector<std::vector<float>>& ffn_inj_bufs,
    const std::vector<int>& vram_union,
    const std::vector<int>& ram_union,
    const std::vector<int>& stream_union,
    std::unordered_map<int, std::vector<std::pair<size_t, float>>>& expert_users,
    bool use_hybrid_cpu_moe,
    bool pinned,
    size_t vram_slot,
    std::vector<std::vector<float>>& hiddens,
    TelemetryReport& telemetry) {
    std::vector<std::vector<float>> moe_gpu(B, std::vector<float>(static_cast<size_t>(n_embd), 0.0f));
    std::vector<std::vector<float>> moe_cpu(B, std::vector<float>(static_cast<size_t>(n_embd), 0.0f));

    ggml_tensor* sh_gate = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_shexp.weight");
    ggml_tensor* sh_up   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_shexp.weight");
    ggml_tensor* sh_down = find_resident_or_null(resident_tensors_, prefix + "ffn_down_shexp.weight");
    ggml_tensor* sh_inp  = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp_shexp.weight");

    auto run_gpu_expert_batch = [&](ggml_tensor* w_gate,
                                    ggml_tensor* w_up,
                                    ggml_tensor* w_down,
                                    const std::vector<std::pair<size_t, float>>& users,
                                    std::vector<std::vector<float>>& dst_acc) {
        const size_t U = users.size();
        if (U == 0) return;
        const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
        if (!ctx) throw std::runtime_error("execute_qwen4exp_layer_batch(gpu-exp): ggml_init failed");

        ggml_tensor* x_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
        ggml_set_input(x_mat);
        ggml_tensor* g = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, x_mat));
        ggml_tensor* u = ggml_mul_mat(ctx.get(), w_up, x_mat);
        ggml_tensor* y = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), g, u));
        ggml_set_output(y);

        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, y);
        if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
            !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(gpu-exp): ggml_gallocr_alloc_graph failed");
        }
        std::vector<float> in_buf(U * static_cast<size_t>(n_embd));
        for (size_t u_i = 0; u_i < U; ++u_i) {
            std::memcpy(in_buf.data() + u_i * static_cast<size_t>(n_embd),
                        ffn_in_bufs[users[u_i].first].data(),
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        ggml_backend_tensor_set(x_mat, in_buf.data(), 0, in_buf.size() * sizeof(float));
        if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("execute_qwen4exp_layer_batch(gpu-exp): ggml_backend_graph_compute failed");
        }
        std::vector<float> out_buf(U * static_cast<size_t>(n_embd));
        ggml_backend_tensor_get(y, out_buf.data(), 0, out_buf.size() * sizeof(float));
        for (size_t u_i = 0; u_i < U; ++u_i) {
            const size_t b = users[u_i].first;
            const float w = users[u_i].second;
            const float* src = out_buf.data() + u_i * static_cast<size_t>(n_embd);
            float* dst = dst_acc[b].data();
            for (int64_t j = 0; j < n_embd; ++j) {
                dst[j] += src[j] * w;
            }
        }
    };

    auto run_gpu_branch = [&]() {
        for (int eid : vram_union) {
            const auto* ve = expert_cache_.find_vram(layer_idx, eid);
            run_gpu_expert_batch(ve->gate, ve->up, ve->down, expert_users[eid], moe_gpu);
        }
        if (sh_gate && sh_up && sh_down) {
            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) throw std::runtime_error("execute_qwen4exp_layer_batch(shexp): ggml_init failed");

            ggml_tensor* x_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(B));
            ggml_set_input(x_mat);
            ggml_tensor* sg = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), sh_gate, x_mat));
            ggml_tensor* su = ggml_mul_mat(ctx.get(), sh_up, x_mat);
            ggml_tensor* sh_out = ggml_mul_mat(ctx.get(), sh_down, ggml_mul(ctx.get(), sg, su));
            if (sh_inp) {
                ggml_tensor* sh_w = ggml_reshape_2d(ctx.get(), sh_inp, n_embd, 1);
                ggml_tensor* sh_scale = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), sh_w, x_mat));
                sh_out = ggml_mul(ctx.get(), sh_out, sh_scale);
            }
            ggml_set_output(sh_out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, sh_out);
            if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(shexp): ggml_gallocr_alloc_graph failed");
            }
            std::vector<float> in_buf(B * static_cast<size_t>(n_embd));
            for (size_t b = 0; b < B; ++b) {
                std::memcpy(in_buf.data() + b * static_cast<size_t>(n_embd),
                            ffn_in_bufs[b].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            ggml_backend_tensor_set(x_mat, in_buf.data(), 0, in_buf.size() * sizeof(float));
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(shexp): ggml_backend_graph_compute failed");
            }
            std::vector<float> out_buf(B * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(sh_out, out_buf.data(), 0, out_buf.size() * sizeof(float));
            for (size_t b = 0; b < B; ++b) {
                const float* src = out_buf.data() + b * static_cast<size_t>(n_embd);
                float* dst = moe_gpu[b].data();
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += src[j];
                }
            }
        }
    };

    const bool can_overlap_gpu_cpu =
        use_hybrid_cpu_moe &&
        cpu_fallback_backend_ != nullptr &&
        !ram_union.empty() &&
        (!vram_union.empty() || (sh_gate && sh_up && sh_down));

    const auto moe_t0 = Clock::now();
    // Run CPU-AVX2 branch in background thread while main thread owns CUDA/Vulkan context for GPU branch!
    auto run_cpu_branch = [&]() {
        if (!use_hybrid_cpu_moe || ram_union.empty()) return;
        ggml_backend_t hybrid_be =
            cpu_fallback_backend_ ? cpu_fallback_backend_.get() : compute_backend_.get();
        ggml_gallocr_t hybrid_allocr =
            cpu_graph_allocr_ ? cpu_graph_allocr_.get() : graph_allocr_.get();

        std::vector<float> batch_in;
        std::vector<float> batch_out;
        for (int eid : ram_union) {
            const auto* re = expert_cache_.find_ram(layer_idx, eid);
            const auto& users = expert_users[eid];
            const size_t U = users.size();
            if (!re || U == 0) continue;

            const TensorLocation g_loc = plan.moe.slice_for_expert(plan.moe.gate_exps, eid, "gate");
            const TensorLocation u_loc = plan.moe.slice_for_expert(plan.moe.up_exps,   eid, "up");
            const TensorLocation d_loc = plan.moe.slice_for_expert(plan.moe.down_exps, eid, "down");

            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) throw std::runtime_error("execute_qwen4exp_layer_batch(hybrid-cpu): ggml_init failed");

            const bool decompress_l3 = (B >= 128 && U >= 8);
            ggml_tensor* w_gate = make_cpu_expert_weight(
                ctx.get(), g_loc, re->gate, decompress_l3, moe_l3_gate_, moe_dequant_row_tmp_);
            ggml_tensor* w_up   = make_cpu_expert_weight(
                ctx.get(), u_loc, re->up,   decompress_l3, moe_l3_up_,   moe_dequant_row_tmp_);
            ggml_tensor* w_down = make_cpu_expert_weight(
                ctx.get(), d_loc, re->down, decompress_l3, moe_l3_down_, moe_dequant_row_tmp_);

            ggml_tensor* x_mat = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, static_cast<int64_t>(U));
            ggml_set_input(x_mat);
            ggml_tensor* g = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), w_gate, x_mat));
            ggml_tensor* u = ggml_mul_mat(ctx.get(), w_up, x_mat);
            ggml_tensor* y = ggml_mul_mat(ctx.get(), w_down, ggml_mul(ctx.get(), g, u));
            ggml_set_output(y);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, y);
            if (!ggml_gallocr_reserve(hybrid_allocr, gf) ||
                !ggml_gallocr_alloc_graph(hybrid_allocr, gf)) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(hybrid-cpu): ggml_gallocr_alloc_graph failed");
            }

            batch_in.resize(U * static_cast<size_t>(n_embd));
            for (size_t u_i = 0; u_i < U; ++u_i) {
                std::memcpy(batch_in.data() + u_i * static_cast<size_t>(n_embd),
                            ffn_in_bufs[users[u_i].first].data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            ggml_backend_tensor_set(x_mat, batch_in.data(), 0, batch_in.size() * sizeof(float));
            if (ggml_backend_graph_compute(hybrid_be, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_qwen4exp_layer_batch(hybrid-cpu): ggml_backend_graph_compute failed");
            }
            batch_out.resize(U * static_cast<size_t>(n_embd));
            ggml_backend_tensor_get(y, batch_out.data(), 0, batch_out.size() * sizeof(float));
            for (size_t u_i = 0; u_i < U; ++u_i) {
                const size_t b = users[u_i].first;
                const float w = users[u_i].second;
                const float* src = batch_out.data() + u_i * static_cast<size_t>(n_embd);
                float* dst = moe_cpu[b].data();
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] += src[j] * w;
                }
            }
        }
    };

    if (can_overlap_gpu_cpu) {
        std::future<void> cpu_fut = std::async(std::launch::async, run_cpu_branch);
        run_gpu_branch();
        cpu_fut.get();
    } else {
        run_gpu_branch();
        run_cpu_branch();
    }
    telemetry.gpu_compute_ms += elapsed_ms(moe_t0, Clock::now());

    // Stream any remaining non-VRAM / non-hybrid experts in chunks of top_k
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

        auto append_disk = [&](const TensorLocation& packed, int eid, const std::string& sname) {
            TensorLocation slice = plan.moe.slice_for_expert(packed, eid, sname);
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
        auto append_ram = [&](const TensorLocation& packed, int eid, const std::string& sname, const uint8_t* ptr) {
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
                append_ram(plan.moe.gate_exps, eid, ep + "gate", re->gate);
                append_ram(plan.moe.up_exps,   eid, ep + "up",   re->up);
                append_ram(plan.moe.down_exps, eid, ep + "down", re->down);
            } else {
                append_disk(plan.moe.gate_exps, eid, ep + "gate");
                append_disk(plan.moe.up_exps,   eid, ep + "up");
                append_disk(plan.moe.down_exps, eid, ep + "down");
            }
        }
        if (!readv_reqs.empty()) {
            const auto io_t0 = Clock::now();
            reader_.readv_batch(readv_reqs);
            telemetry.nvme_read_ms += elapsed_ms(io_t0, Clock::now());
            telemetry.bytes_read_nvme += nvme_bytes_read;
        }
        moe_vram_buf_.wait_compute_done(0);
        moe_vram_buf_.bind_layer(0, dma_plan);
        const auto dma_t0 = Clock::now();
        ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
        moe_vram_buf_.upload_slot_async_ptrs(0, xfer, dma_plan, dma_src_ptrs);
        telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, Clock::now());
        for (const auto& t : dma_plan.tensors) {
            telemetry.bytes_transferred_pcie += t.raw_size;
        }
        moe_vram_buf_.wait_dma_done(0, compute_backend_.get());
        for (size_t i = off; i < end; ++i) {
            const int eid = stream_union[i];
            const std::string ep = "exp." + std::to_string(eid) + ".";
            run_gpu_expert_batch(
                moe_vram_buf_.get_tensor(0, ep + "gate"),
                moe_vram_buf_.get_tensor(0, ep + "up"),
                moe_vram_buf_.get_tensor(0, ep + "down"),
                expert_users[eid],
                moe_gpu);
        }
        moe_vram_buf_.record_compute_done(0, compute_backend_.get());
    }

    // Step 4: Apply Hyper-Connections post-injection directly on host (zero CUDA launch overhead)
    // h_out[c, j] = h_ffn_mixed[c, j] + (2 * sigmoid(inj[c])) * (moe_gpu[j] + moe_cpu[j])
    for (size_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < hc_count; ++c) {
            const float w_c = 2.0f / (1.0f + std::exp(-ffn_inj_bufs[b][static_cast<size_t>(c)]));
            const float* mix_row = h_ffn_mixed_bufs[b].data() + static_cast<size_t>(c * n_embd);
            float* out_row       = hiddens[b].data() + static_cast<size_t>(c * n_embd);
            const float* g_row   = moe_gpu[b].data();
            const float* c_row   = moe_cpu[b].data();
            for (int64_t j = 0; j < n_embd; ++j) {
                out_row[j] = mix_row[j] + w_c * (g_row[j] + c_row[j]);
            }
        }
    }

    if (!pinned) {
        vram_ring_.record_compute_done(vram_slot, compute_backend_.get());
    }

    const size_t unique_loaded = vram_union.size() + ram_union.size() + stream_union.size();
    telemetry.experts_loaded  += unique_loaded;
    telemetry.experts_skipped += (static_cast<size_t>(plan.moe.n_experts) > unique_loaded)
                                     ? (static_cast<size_t>(plan.moe.n_experts) - unique_loaded)
                                     : 0;

}

}  // namespace onion_gguf
