#include "onion_gguf/moe_router.hpp"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace onion_gguf {

ExpertSelection evaluate_moe_router(ggml_backend_t backend,
                                    ggml_gallocr_t allocr,
                                    ggml_tensor* router_weight,
                                    const std::vector<float>& ffn_in,
                                    int top_k,
                                    ggml_tensor* router_bias) {
    if (!router_weight) {
        throw std::invalid_argument("evaluate_moe_router: null router_weight");
    }
    const int64_t n_embd = router_weight->ne[0];
    const int64_t n_experts = router_weight->ne[1];
    if (static_cast<int64_t>(ffn_in.size()) != n_embd) {
        throw std::invalid_argument("evaluate_moe_router: ffn_in dimension mismatch");
    }
    if (top_k <= 0 || top_k > n_experts) {
        throw std::invalid_argument("evaluate_moe_router: invalid top_k");
    }

    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("evaluate_moe_router: ggml_init failed");
    }

    ggml_tensor* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
    ggml_set_input(x);

    ggml_tensor* logits = ggml_mul_mat(ctx.get(), router_weight, x);
    if (router_bias != nullptr) {
        logits = ggml_add(ctx.get(), logits, router_bias);
    }
    ggml_set_output(logits);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, logits);

    if (!ggml_gallocr_reserve(allocr, gf) || !ggml_gallocr_alloc_graph(allocr, gf)) {
        throw std::runtime_error("evaluate_moe_router: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(x, ffn_in.data(), 0, static_cast<size_t>(n_embd) * sizeof(float));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("evaluate_moe_router: ggml_backend_graph_compute failed");
    }

    std::vector<float> scores(static_cast<size_t>(n_experts));
    ggml_backend_tensor_get(logits, scores.data(), 0, static_cast<size_t>(n_experts) * sizeof(float));

    // Numerically stable softmax over expert logits
    const float max_logit = *std::max_element(scores.begin(), scores.end());
    float sum_exp = 0.0f;
    for (float& s : scores) {
        s = std::exp(s - max_logit);
        sum_exp += s;
    }
    const float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : (1.0f / static_cast<float>(n_experts));
    for (float& s : scores) {
        s *= inv_sum;
    }

    std::vector<int> indices(static_cast<size_t>(n_experts));
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                      [&](int a, int b) {
                          return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
                      });

    ExpertSelection sel;
    sel.expert_ids.reserve(static_cast<size_t>(top_k));
    sel.weights.reserve(static_cast<size_t>(top_k));

    float top_sum = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        const int eid = indices[static_cast<size_t>(i)];
        const float w = scores[static_cast<size_t>(eid)];
        sel.expert_ids.push_back(eid);
        sel.weights.push_back(w);
        top_sum += w;
    }
    if (top_sum > 0.0f) {
        for (float& w : sel.weights) {
            w /= top_sum;
        }
    }
    return sel;
}

}  // namespace onion_gguf
