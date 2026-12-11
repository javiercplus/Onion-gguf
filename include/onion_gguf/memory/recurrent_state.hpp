#pragma once

#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/core/raii.hpp"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <vector>

namespace onion_gguf {

/**
 * Persistent per-layer recurrent state for hybrid linear-attention models
 * (e.g., qwen4exp Gated-DeltaNet SSM layers).
 * Owns conv_state [d_conv - 1, conv_channels, 1] and ssm_state [S_v, S_v, H_v, 1]
 * in a single 512B-aligned ggml_backend_buffer_t (move-only RAII).
 */
class RecurrentState {
public:
    RecurrentState() noexcept = default;
    RecurrentState(ggml_backend_t backend, const GgufIndex& index);
    ~RecurrentState() = default;

    RecurrentState(const RecurrentState&) = delete;
    RecurrentState& operator=(const RecurrentState&) = delete;

    RecurrentState(RecurrentState&&) noexcept = default;
    RecurrentState& operator=(RecurrentState&&) noexcept = default;

    void clear();

    [[nodiscard]] std::vector<uint8_t> export_snapshot() const;
    void import_snapshot(const std::vector<uint8_t>& snap);

    [[nodiscard]] ggml_tensor* conv_state(int layer_idx) const;
    [[nodiscard]] ggml_tensor* ssm_state(int layer_idx) const;
    [[nodiscard]] ggml_tensor* ple_conv_state(int layer_idx) const;
    [[nodiscard]] size_t vram_bytes() const noexcept { return vram_bytes_; }
    [[nodiscard]] size_t recurrent_layer_count() const noexcept { return recurrent_count_; }

private:
    size_t vram_bytes_ = 0;
    size_t recurrent_count_ = 0;
    ggml_backend_buffer_ptr vram_buffer_;
    ggml_context_ptr meta_ctx_;
    std::vector<ggml_tensor*> conv_states_;
    std::vector<ggml_tensor*> ssm_states_;
    std::vector<ggml_tensor*> ple_conv_states_;
};

}  // namespace onion_gguf
