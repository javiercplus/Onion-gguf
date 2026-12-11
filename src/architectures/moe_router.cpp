#include "onion_gguf/architectures/moe_router.hpp"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace onion_gguf {

namespace {

ExpertSelection finish_selection(const std::vector<float>& weights,
                                 const std::vector<float>& select_scores,
                                 int top_k);

// Converts raw router logits (size n_experts) into normalized selection scores
// and picks the top-k experts. Shared by the single-token and batched paths.
ExpertSelection select_top_k(std::vector<float> logits,
                             int top_k,
                             bool use_sigmoid_gating,
                             const std::vector<float>* exp_probs_bias_vals) {
    const size_t n_experts = logits.size();
    if (use_sigmoid_gating) {
        // Ling (bailingmoe / bailingmoe2): sigmoid(logits) for weights,
        // sigmoid(logits) + exp_probs_b for top-k selection.
        for (float& s : logits) {
            s = 1.0f / (1.0f + std::exp(-s));
        }
        std::vector<float> select_scores = logits;
        if (exp_probs_bias_vals != nullptr && exp_probs_bias_vals->size() == n_experts) {
            for (size_t i = 0; i < select_scores.size(); ++i) {
                select_scores[i] += (*exp_probs_bias_vals)[i];
            }
        }
        return finish_selection(logits, select_scores, top_k);
    }
    // Numerically stable softmax over expert logits.
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    float sum_exp = 0.0f;
    for (float& s : logits) {
        s = std::exp(s - max_logit);
        sum_exp += s;
    }
    const float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp)
                                         : (1.0f / static_cast<float>(n_experts));
    for (float& s : logits) {
        s *= inv_sum;
    }
    return finish_selection(logits, logits, top_k);
}

ExpertSelection finish_selection(const std::vector<float>& weights,
                                 const std::vector<float>& select_scores,
                                 int top_k) {
    const size_t n_experts = select_scores.size();
    std::vector<int> indices(n_experts);
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(indices.begin(), indices.begin() + top_k, indices.end(),
                      [&](int a, int b) {
                          return select_scores[static_cast<size_t>(a)] >
                                 select_scores[static_cast<size_t>(b)];
                      });

    ExpertSelection sel;
    sel.expert_ids.reserve(static_cast<size_t>(top_k));
    sel.weights.reserve(static_cast<size_t>(top_k));
    float top_sum = 0.0f;
    for (int i = 0; i < top_k; ++i) {
        const int eid = indices[static_cast<size_t>(i)];
        const float w = weights[static_cast<size_t>(eid)];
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

}  // namespace

ExpertSelection evaluate_moe_router(ggml_backend_t backend,
                                    ggml_gallocr_t allocr,
                                    ggml_tensor* router_weight,
                                    const std::vector<float>& ffn_in,
                                    int top_k,
                                    ggml_tensor* router_bias,
                                    bool use_sigmoid_gating,
                                    ggml_tensor* exp_probs_bias) {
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

    std::vector<float> bias_vals;
    if (exp_probs_bias != nullptr && exp_probs_bias->ne[0] == n_experts) {
        bias_vals.resize(static_cast<size_t>(n_experts));
        ggml_backend_tensor_get(exp_probs_bias, bias_vals.data(), 0,
                                static_cast<size_t>(n_experts) * sizeof(float));
    }
    return select_top_k(std::move(scores), top_k, use_sigmoid_gating,
                        bias_vals.empty() ? nullptr : &bias_vals);
}

std::vector<ExpertSelection> evaluate_moe_router_batch(ggml_backend_t backend,
                                                       ggml_gallocr_t allocr,
                                                       ggml_tensor* router_weight,
                                                       const float* ffn_in_mat,
                                                       size_t n_tokens,
                                                       int top_k,
                                                       ggml_tensor* router_bias,
                                                       bool use_sigmoid_gating,
                                                       ggml_tensor* exp_probs_bias) {
    if (!router_weight) {
        throw std::invalid_argument("evaluate_moe_router_batch: null router_weight");
    }
    const int64_t n_embd = router_weight->ne[0];
    const int64_t n_experts = router_weight->ne[1];
    if (top_k <= 0 || top_k > n_experts) {
        throw std::invalid_argument("evaluate_moe_router_batch: invalid top_k");
    }
    std::vector<ExpertSelection> out(n_tokens);
    if (n_tokens == 0) {
        return out;
    }
    const int64_t N = static_cast<int64_t>(n_tokens);

    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("evaluate_moe_router_batch: ggml_init failed");
    }

    ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, N);
    ggml_set_input(x);

    ggml_tensor* logits = ggml_mul_mat(ctx.get(), router_weight, x);  // [n_experts, N]
    if (router_bias != nullptr) {
        logits = ggml_add(ctx.get(), logits, router_bias);
    }
    ggml_set_output(logits);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, logits);

    if (!ggml_gallocr_reserve(allocr, gf) || !ggml_gallocr_alloc_graph(allocr, gf)) {
        throw std::runtime_error("evaluate_moe_router_batch: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(x, ffn_in_mat, 0,
                            static_cast<size_t>(n_embd) * static_cast<size_t>(N) * sizeof(float));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("evaluate_moe_router_batch: ggml_backend_graph_compute failed");
    }

    std::vector<float> mat(static_cast<size_t>(n_experts) * n_tokens);
    ggml_backend_tensor_get(logits, mat.data(), 0, mat.size() * sizeof(float));

    std::vector<float> bias_vals;
    if (exp_probs_bias != nullptr && exp_probs_bias->ne[0] == n_experts) {
        bias_vals.resize(static_cast<size_t>(n_experts));
        ggml_backend_tensor_get(exp_probs_bias, bias_vals.data(), 0,
                                static_cast<size_t>(n_experts) * sizeof(float));
    }

    // Column t holds the router logits for token t (tensor layout [n_experts, N]).
    std::vector<float> col(static_cast<size_t>(n_experts));
    for (size_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_experts; ++e) {
            col[static_cast<size_t>(e)] = mat[static_cast<size_t>(t) * static_cast<size_t>(n_experts) +
                                             static_cast<size_t>(e)];
        }
        out[t] = select_top_k(std::move(col), top_k, use_sigmoid_gating,
                              bias_vals.empty() ? nullptr : &bias_vals);
        col.resize(static_cast<size_t>(n_experts));
    }
    return out;
}

}  // namespace onion_gguf
