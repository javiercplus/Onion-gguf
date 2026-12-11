#pragma once

#include <cstddef>

namespace onion_gguf {

/**
 * Runtime hardware snapshot used to derive default execution parameters.
 * All values are best-effort; callers keep their configured overrides.
 */
struct HardwareProbe {
    int physical_cores = 1;       // physical cores (SMT siblings excluded)
    int logical_cores = 1;        // hardware_concurrency()
    size_t available_ram_bytes = 0;  // /proc/meminfo MemAvailable
    size_t total_ram_bytes = 0;      // /proc/meminfo MemTotal
    size_t cuda_free_bytes = 0;      // free VRAM on the selected device (0 if no CUDA)
    size_t cuda_total_bytes = 0;     // total VRAM on the selected device
    int cuda_device_count = 0;
};

/** Physical core count parsed from /proc/cpuinfo (fallback: hw/2). */
[[nodiscard]] int detect_physical_cores() noexcept;

/** MemAvailable from /proc/meminfo, 0 if unavailable. */
[[nodiscard]] size_t detect_available_ram_bytes() noexcept;

/** Full snapshot; queries the CUDA runtime only when built with CUDA. */
[[nodiscard]] HardwareProbe probe_hardware(int gpu_device = 0) noexcept;

}  // namespace onion_gguf
