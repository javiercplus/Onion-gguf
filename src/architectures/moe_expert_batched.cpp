#include "onion_gguf/runtime/pipeline.hpp"

#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::moe_apply_expert_batched(
    int eid,
    ggml_tensor* w_gate,
    ggml_tensor* w_up,
    ggml_tensor* w_down,
    const std::vector<std::pair<size_t, float>>& users,
    int64_t n_embd,
    float res_scale,
    ggml_tensor* gate_exps_b,
    ggml_tensor* up_exps_b,
    ggml_tensor* down_exps_b,
    bool use_oai_swiglu,
    float swiglu_limit,
    const std::vector<std::vector<float>>& ffn_in_bufs,
    std::vector<std::vector<float>>& accum,
    TelemetryReport& telemetry) {
    const size_t U = users.size();
    if (U == 0) {
        return;
    }
    const auto t0 = Clock::now();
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
    telemetry.gpu_compute_ms += elapsed_ms(t0, Clock::now());
}

}  // namespace onion_gguf
