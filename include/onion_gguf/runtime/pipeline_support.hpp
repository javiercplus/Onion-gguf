#pragma once

#include "onion_gguf/architectures/moe_router.hpp"
#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/memory/kv_cache.hpp"
#include "onion_gguf/runtime/pipeline.hpp"

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

namespace onion_gguf {
namespace detail {

[[nodiscard]] bool backend_is_cuda(ggml_backend_t backend) noexcept;
[[nodiscard]] int count_kv_attention_layers(const GgufIndex& idx) noexcept;

[[nodiscard]] KvOffloadMode resolve_kv_offload_mode(const PipelineConfig& config,
                                                    ggml_backend_t backend,
                                                    const GgufIndex& idx,
                                                    ggml_type resolved_kv_type,
                                                    size_t ring_slot_bytes,
                                                    size_t ram_budget_bytes);

}  // namespace detail
}  // namespace onion_gguf
