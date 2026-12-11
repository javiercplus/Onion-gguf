#pragma once

#include <cstddef>

namespace onion_gguf {

/** Per-step performance counters shared across pipeline stages. */
struct TelemetryReport {
    double nvme_read_ms = 0.0;
    double pcie_transfer_ms = 0.0;
    double gpu_compute_ms = 0.0;
    double wall_token_ms = 0.0;
    double effective_tokens_per_sec = 0.0;
    double overlap_efficiency_pct = 0.0;
    size_t layers_executed = 0;
    size_t bytes_read_nvme = 0;
    size_t bytes_transferred_pcie = 0;

    // MoE sparse streaming metrics
    size_t experts_loaded = 0;
    size_t experts_skipped = 0;
    double moe_io_savings_pct = 0.0;

    // 3-tier MoE expert hit/miss breakdown
    size_t expert_vram_hits = 0;
    size_t expert_ram_hits = 0;
    size_t expert_disk_misses = 0;
};

}  // namespace onion_gguf
