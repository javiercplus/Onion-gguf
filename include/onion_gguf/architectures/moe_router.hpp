#pragma once

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <vector>

namespace onion_gguf {

struct ExpertSelection {
    std::vector<int> expert_ids;  // Selected top-k expert indices (descending score)
    std::vector<float> weights;   // Renormalized routing weights summing to 1.0
};

/**
 * Evaluates a resident MoE router tensor (blk.%d.ffn_gate_inp.weight, shape [n_embd, n_experts])
 * against the normalized FFN input vector, computes softmax probabilities, and returns the
 * top-k active experts and renormalized weights.
 */
ExpertSelection evaluate_moe_router(ggml_backend_t backend,
                                    ggml_gallocr_t allocr,
                                    ggml_tensor* router_weight,
                                    const std::vector<float>& ffn_in,
                                    int top_k,
                                    ggml_tensor* router_bias = nullptr,
                                    bool use_sigmoid_gating = false,
                                    ggml_tensor* exp_probs_bias = nullptr);

}  // namespace onion_gguf
