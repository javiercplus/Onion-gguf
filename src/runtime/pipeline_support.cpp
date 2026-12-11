#include "onion_gguf/runtime/pipeline_support.hpp"

#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/memory/kv_cache.hpp"

#include <cstddef>

namespace onion_gguf {
namespace detail {

int count_kv_attention_layers(const GgufIndex& idx) noexcept {
    int count = 0;
    for (const auto& l : idx.layers()) {
        if (!l.is_nextn && !l.is_recurrent) {
            ++count;
        }
    }
    return count > 0 ? count : idx.hparams().active_layer_count();
}

KvOffloadMode resolve_kv_offload_mode(const PipelineConfig& config,
                                      ggml_backend_t backend,
                                      const GgufIndex& idx,
                                      ggml_type resolved_kv_type,
                                      size_t ring_slot_bytes,
                                      size_t ram_budget_bytes) {
    if (config.kv_offload_nvme || config.kv_offload_mode == KvOffloadMode::Disk) {
        return KvOffloadMode::Disk;
    }
    if (config.kv_offload_mode == KvOffloadMode::Ram) {
        return KvOffloadMode::Ram;
    }
    switch (config.kv_offload) {
        case TierPolicy::Disk: return KvOffloadMode::Disk;
        case TierPolicy::Ram:  return KvOffloadMode::Ram;
        case TierPolicy::Vram: return KvOffloadMode::Vram;
        case TierPolicy::Auto: break;
    }
    // TierPolicy::Auto: VRAM if fits in vram_budget, else pinned RAM if fits in ram_budget, else Disk
    const size_t budget_bytes = config.vram_budget_mb * 1024ULL * 1024ULL;
    if (budget_bytes > 0) {
        const size_t kv_vram = KvCache::estimate_vram_bytes(
            backend, count_kv_attention_layers(idx), infer_kv_dim(idx),
            config.ctx_size, resolved_kv_type, KvOffloadMode::Vram);
        const size_t moe_vram = idx.max_moe_active_vram_bytes();
        const size_t min_other = 2 * ring_slot_bytes + moe_vram + idx.resident_vram_bytes();
        if (min_other + kv_vram > budget_bytes) {
            if (ram_budget_bytes == 0 || kv_vram <= ram_budget_bytes) {
                return KvOffloadMode::Ram;
            }
            return KvOffloadMode::Disk;
        }
    }
    return KvOffloadMode::Vram;
}

}  // namespace detail
}  // namespace onion_gguf
