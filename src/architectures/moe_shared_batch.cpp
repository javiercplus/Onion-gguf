#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"

#include "ggml.h"

#include <chrono>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::moe_apply_shared_expert_batch(
    const std::string& prefix,
    size_t B,
    int64_t n_embd,
    float res_scale,
    const std::vector<std::vector<float>>& ffn_in_bufs,
    std::vector<std::vector<float>>& accum,
    TelemetryReport& telemetry) {
    // Optional resident shared expert(s) (Ling / Granite MoE)
    ggml_tensor* sh_gate = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_shexp.weight");
    ggml_tensor* sh_up   = find_resident_or_null(resident_tensors_, prefix + "ffn_up_shexp.weight");
    ggml_tensor* sh_down = find_resident_or_null(resident_tensors_, prefix + "ffn_down_shexp.weight");
    ggml_tensor* sh_inp  = find_resident_or_null(resident_tensors_, prefix + "ffn_gate_inp_shexp.weight");
    if (sh_gate && sh_up && sh_down) {
        const auto sh_t0 = Clock::now();
        for (size_t b = 0; b < B; ++b) {
            const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
            ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("execute_moe_layer_batch(shexp): ggml_init failed");
            }
            ggml_tensor* ffn_in_t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
            ggml_tensor* acc_t    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
            ggml_set_input(ffn_in_t);
            ggml_set_input(acc_t);

            ggml_tensor* sg     = ggml_silu(ctx.get(), ggml_mul_mat(ctx.get(), sh_gate, ffn_in_t));
            ggml_tensor* su     = ggml_mul_mat(ctx.get(), sh_up, ffn_in_t);
            ggml_tensor* sh_out = ggml_mul_mat(ctx.get(), sh_down, ggml_mul(ctx.get(), sg, su));
            if (sh_inp) {
                ggml_tensor* sh_w     = ggml_reshape_2d(ctx.get(), sh_inp, n_embd, 1);
                ggml_tensor* sh_scale = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), sh_w, ffn_in_t));
                sh_out = ggml_mul(ctx.get(), sh_out, sh_scale);
            }
            if (res_scale != 1.0f) {
                sh_out = ggml_scale(ctx.get(), sh_out, res_scale);
            }
            ggml_tensor* out = ggml_add(ctx.get(), acc_t, sh_out);
            ggml_set_output(out);

            ggml_cgraph* gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);
            if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
                !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
                throw std::runtime_error("execute_moe_layer_batch(shexp): ggml_gallocr_alloc_graph failed");
            }
            ggml_backend_tensor_set(ffn_in_t, ffn_in_bufs[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            ggml_backend_tensor_set(acc_t, accum[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
            if (ggml_backend_graph_compute(compute_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("execute_moe_layer_batch(shexp): ggml_backend_graph_compute failed");
            }
            ggml_backend_tensor_get(out, accum[b].data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
        }
        telemetry.gpu_compute_ms += elapsed_ms(sh_t0, Clock::now());
    }

}

}  // namespace onion_gguf
