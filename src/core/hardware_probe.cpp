#include "onion_gguf/core/hardware_probe.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <utility>

#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include <cuda_runtime.h>
#endif

namespace onion_gguf {

namespace {

struct MemInfo {
    size_t total = 0;
    size_t available = 0;
};

MemInfo read_meminfo() noexcept {
    MemInfo mi;
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemTotal:") {
            mi.total = kb * 1024ULL;
        } else if (key == "MemAvailable:") {
            mi.available = kb * 1024ULL;
        }
    }
    return mi;
}

}  // namespace

int detect_physical_cores() noexcept {
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo) {
        std::set<std::pair<int, int>> phys_cores;
        int cur_phys = -1;
        int cur_core = -1;
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.rfind("physical id", 0) == 0) {
                if (const auto pos = line.find(':'); pos != std::string::npos) {
                    cur_phys = std::atoi(line.c_str() + pos + 1);
                }
            } else if (line.rfind("core id", 0) == 0) {
                if (const auto pos = line.find(':'); pos != std::string::npos) {
                    cur_core = std::atoi(line.c_str() + pos + 1);
                }
            } else if (line.empty()) {
                if (cur_phys >= 0 && cur_core >= 0) {
                    phys_cores.emplace(cur_phys, cur_core);
                }
                cur_phys = -1;
                cur_core = -1;
            }
        }
        if (cur_phys >= 0 && cur_core >= 0) {
            phys_cores.emplace(cur_phys, cur_core);
        }
        if (!phys_cores.empty()) {
            return static_cast<int>(phys_cores.size());
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::max<unsigned>(1u, hw / 2u));
}

size_t detect_available_ram_bytes() noexcept {
    return read_meminfo().available;
}

HardwareProbe probe_hardware(int gpu_device) noexcept {
    HardwareProbe probe;
    probe.physical_cores = detect_physical_cores();
    probe.logical_cores = static_cast<int>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    const MemInfo mi = read_meminfo();
    probe.total_ram_bytes = mi.total;
    probe.available_ram_bytes = mi.available;

#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
    if (cudaGetDeviceCount(&probe.cuda_device_count) == cudaSuccess &&
        probe.cuda_device_count > 0 && gpu_device >= 0 && gpu_device < probe.cuda_device_count) {
        size_t free_b = 0;
        size_t total_b = 0;
        if (cudaSetDevice(gpu_device) == cudaSuccess &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            probe.cuda_free_bytes = free_b;
            probe.cuda_total_bytes = total_b;
        }
    }
#else
    (void)gpu_device;
#endif
    return probe;
}

}  // namespace onion_gguf
