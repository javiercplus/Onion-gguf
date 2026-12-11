#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::compute_logits(const std::vector<float>& hidden,
                                            std::vector<float>& out_logits) {
    const bool use_cpu = output_on_cpu_ ||
                         (embed_on_cpu_ && find_resident_or_null(resident_tensors_, "output.weight") == nullptr);
    const auto& map = use_cpu ? cpu_resident_tensors_ : resident_tensors_;
    ggml_backend_t be = (use_cpu && cpu_fallback_backend_) ? cpu_fallback_backend_.get() : compute_backend_.get();
    ggml_gallocr_t allocr = (use_cpu && cpu_graph_allocr_) ? cpu_graph_allocr_.get() : graph_allocr_.get();

    ggml_tensor* w_out = find_resident_or_null(map, "output.weight");
    if (!w_out) {
        // Weight-tied models (e.g., Qwen2.5-3B) reuse token_embd.weight as the LM head
        w_out = find_resident(map, "token_embd.weight");
    }

    const int64_t n_embd  = index_.hparams().n_embd;
    const int64_t n_vocab = w_out->ne[1];
    const float eps       = index_.hparams().rms_norm_eps;
    out_logits.resize(static_cast<size_t>(n_vocab));

    const size_t ctx_size = ggml_tensor_overhead() * 48 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("compute_logits: ggml_init failed");
    }

    ggml_tensor* x   = nullptr;
    ggml_tensor* cur = nullptr;

    if (index_.hparams().is_qwen4exp()) {
        const int64_t hc_count = std::max(1, index_.hparams().hc_count);
        const int64_t hc_width = n_embd * hc_count;
        x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hc_width);
        ggml_set_input(x);

        ggml_tensor* out_hc_norm = find_resident_or_null(map, "output_hc_norm.weight");
        ggml_tensor* out_hc_down = find_resident_or_null(map, "output_hc_down.weight");
        ggml_tensor* out_hc_up   = find_resident_or_null(map, "output_hc_up.weight");
        if (out_hc_norm && out_hc_down && out_hc_up) {
            ggml_tensor* h_2d   = ggml_reshape_2d(ctx.get(), x, n_embd, hc_count);
            ggml_tensor* h_rms  = ggml_reshape_1d(ctx.get(), ggml_rms_norm(ctx.get(), h_2d, eps), hc_width);
            ggml_tensor* h_norm = ggml_mul(ctx.get(), h_rms, out_hc_norm);
            ggml_tensor* h_down = ggml_silu(
                ctx.get(), ggml_scale(ctx.get(), ggml_mul_mat(ctx.get(), out_hc_down, h_norm),
                                      1.0f / static_cast<float>(hc_count)));
            ggml_tensor* gate   = ggml_sigmoid(ctx.get(), ggml_mul_mat(ctx.get(), out_hc_up, h_down));
            ggml_tensor* gated  = ggml_mul(ctx.get(), gate, h_norm);

            ggml_tensor* h_sum = ggml_view_1d(ctx.get(), gated, n_embd, 0);
            for (int64_t c = 1; c < hc_count; ++c) {
                ggml_tensor* sc = ggml_view_1d(
                    ctx.get(), gated, n_embd, static_cast<size_t>(c * n_embd) * sizeof(float));
                h_sum = ggml_add(ctx.get(), h_sum, sc);
            }
            cur = (hc_count > 1)
                      ? ggml_scale(ctx.get(), h_sum, 1.0f / static_cast<float>(hc_count))
                      : h_sum;
        } else {
            ggml_tensor* h_sum = ggml_view_1d(ctx.get(), x, n_embd, 0);
            for (int64_t c = 1; c < hc_count; ++c) {
                ggml_tensor* sc = ggml_view_1d(
                    ctx.get(), x, n_embd, static_cast<size_t>(c * n_embd) * sizeof(float));
                h_sum = ggml_add(ctx.get(), h_sum, sc);
            }
            cur = (hc_count > 1)
                      ? ggml_scale(ctx.get(), h_sum, 1.0f / static_cast<float>(hc_count))
                      : h_sum;
        }
        if (ggml_tensor* out_norm = find_resident_or_null(map, "output_norm.weight")) {
            cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), cur, eps), out_norm);
        }
    } else {
        ggml_tensor* out_norm = find_resident(map, "output_norm.weight");
        x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        ggml_set_input(x);
        cur = ggml_mul(ctx.get(), ggml_rms_norm(ctx.get(), x, eps), out_norm);
    }

    ggml_tensor* logits = ggml_mul_mat(ctx.get(), w_out, cur);
    const float logit_scale = index_.hparams().logit_scale;
    if (logit_scale > 0.0f && logit_scale != 1.0f) {
        const float factor = index_.hparams().is_cohere() ? logit_scale : (1.0f / logit_scale);
        logits = ggml_scale(ctx.get(), logits, factor);
    }
    ggml_set_output(logits);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, logits);

    if (!ggml_gallocr_reserve(allocr, gf) ||
        !ggml_gallocr_alloc_graph(allocr, gf)) {
        throw std::runtime_error("compute_logits: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(x, hidden.data(), 0, hidden.size() * sizeof(float));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("compute_logits: ggml_backend_graph_compute failed");
    }
    ggml_backend_tensor_get(logits, out_logits.data(), 0, static_cast<size_t>(n_vocab) * sizeof(float));
}

}  // namespace onion_gguf
