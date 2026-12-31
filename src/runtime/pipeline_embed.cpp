#include "onion_gguf/runtime/pipeline.hpp"

#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::embed_token(int32_t token_id, std::vector<float>& out_hidden) {
    const auto& map = embed_on_cpu_ ? cpu_resident_tensors_ : resident_tensors_;
    ggml_backend_t be = (embed_on_cpu_ && cpu_fallback_backend_) ? cpu_fallback_backend_.get() : compute_backend_.get();
    ggml_gallocr_t allocr = (embed_on_cpu_ && cpu_graph_allocr_) ? cpu_graph_allocr_.get() : graph_allocr_.get();

    ggml_tensor* embd = find_resident(map, "token_embd.weight");
    const size_t n_embd = static_cast<size_t>(index_.hparams().n_embd);
    out_hidden.resize(n_embd);

    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("embed_token: ggml_init failed");
    }

    ggml_tensor* idx = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    ggml_set_name(idx, "token_idx");
    ggml_set_input(idx);

    ggml_tensor* row = ggml_get_rows(ctx.get(), embd, idx);
    ggml_set_output(row);

    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, row);

    if (!ggml_gallocr_reserve(allocr, gf) ||
        !ggml_gallocr_alloc_graph(allocr, gf)) {
        throw std::runtime_error("embed_token: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(idx, &token_id, 0, sizeof(token_id));
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("embed_token: ggml_backend_graph_compute failed");
    }
    ggml_backend_tensor_get(row, out_hidden.data(), 0, n_embd * sizeof(float));

    const float embd_scale = index_.hparams().embedding_scale;
    if (embd_scale != 1.0f) {
        for (float& v : out_hidden) {
            v *= embd_scale;
        }
    }

    if (index_.hparams().is_qwen4exp()) {
        const size_t hc_count = static_cast<size_t>(std::max(1, index_.hparams().hc_count));
        if (hc_count > 1) {
            out_hidden.resize(n_embd * hc_count);
            for (size_t c = 1; c < hc_count; ++c) {
                std::memcpy(out_hidden.data() + c * n_embd, out_hidden.data(), n_embd * sizeof(float));
            }
        }
    }
}

void DoubleBufferedPipeline::prepare_external_embedding(std::span<const float> ext_embd,
                                                          std::vector<float>& out_hidden) const {
    const size_t n_embd = static_cast<size_t>(index_.hparams().n_embd);
    if (ext_embd.size() != n_embd) {
        throw std::invalid_argument("prepare_external_embedding: size mismatch with n_embd");
    }
    out_hidden.assign(ext_embd.begin(), ext_embd.end());

    const float embd_scale = index_.hparams().embedding_scale;
    if (embd_scale != 1.0f) {
        for (float& v : out_hidden) {
            v *= embd_scale;
        }
    }

    if (index_.hparams().is_qwen4exp()) {
        const size_t hc_count = static_cast<size_t>(std::max(1, index_.hparams().hc_count));
        if (hc_count > 1) {
            out_hidden.resize(n_embd * hc_count);
            for (size_t c = 1; c < hc_count; ++c) {
                std::memcpy(out_hidden.data() + c * n_embd, out_hidden.data(), n_embd * sizeof(float));
            }
        }
    }
}

}  // namespace onion_gguf
