#include "onion_gguf/runtime/pipeline.hpp"

#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/runtime/pipeline_support.hpp"

#include "ggml-cpu.h"
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
#include "ggml-cuda.h"
#endif
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
#include "ggml-vulkan.h"
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

namespace onion_gguf {

using namespace detail;

bool vulkan_device_has_int_dot(int gpu_device) noexcept {
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
    struct VkInstanceGuard {
        VkInstance inst = VK_NULL_HANDLE;
        ~VkInstanceGuard() {
            if (inst != VK_NULL_HANDLE) {
                vkDestroyInstance(inst, nullptr);
            }
        }
    } guard;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "onion-gguf";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    if (vkCreateInstance(&ci, nullptr, &guard.inst) != VK_SUCCESS) {
        return false;
    }

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(guard.inst, &dev_count, nullptr) != VK_SUCCESS ||
        gpu_device < 0 || static_cast<uint32_t>(gpu_device) >= dev_count) {
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    if (vkEnumeratePhysicalDevices(guard.inst, &dev_count, devs.data()) != VK_SUCCESS) {
        return false;
    }

    uint32_t ext_count = 0;
    if (vkEnumerateDeviceExtensionProperties(devs[static_cast<size_t>(gpu_device)], nullptr, &ext_count, nullptr) != VK_SUCCESS) {
        return false;
    }
    std::vector<VkExtensionProperties> exts(ext_count);
    if (vkEnumerateDeviceExtensionProperties(devs[static_cast<size_t>(gpu_device)], nullptr, &ext_count, exts.data()) != VK_SUCCESS) {
        return false;
    }
    bool has_ext = false;
    for (const auto& ext : exts) {
        if (std::strcmp(ext.extensionName, "VK_KHR_shader_integer_dot_product") == 0) {
            has_ext = true;
            break;
        }
    }
    if (!has_ext) {
        return false;
    }

    VkPhysicalDeviceShaderIntegerDotProductProperties idp_props{};
    idp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &idp_props;
    vkGetPhysicalDeviceProperties2(devs[static_cast<size_t>(gpu_device)], &props2);
    return idp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
#else
    (void)gpu_device;
    return false;
#endif
}
ggml_type DoubleBufferedPipeline::resolve_kv_type(const PipelineConfig& config,
                                                  ggml_backend_t backend,
                                                  const GgufIndex& idx,
                                                  size_t ring_slot_bytes) noexcept {
    if (config.kv_type != GGML_TYPE_COUNT) {
        return config.kv_type;
    }
    const int64_t kv_dim = infer_kv_dim(idx);
    const bool q8_aligned = (kv_dim % ggml_blck_size(GGML_TYPE_Q8_0)) == 0;

    if (backend && std::string_view(ggml_backend_name(backend)).starts_with("Vulkan")) {
        const bool has_int_dot = vulkan_device_has_int_dot(config.gpu_device);
        if (!has_int_dot) {
            const size_t budget_bytes = config.vram_budget_mb * 1024ULL * 1024ULL;
            if (budget_bytes == 0) {
                return GGML_TYPE_F16;
            }
            const size_t f16_kv = KvCache::estimate_vram_bytes(
                backend, count_kv_attention_layers(idx), kv_dim, config.ctx_size, GGML_TYPE_F16, KvOffloadMode::Vram);
            const size_t mandatory = idx.resident_vram_bytes() + 2 * ring_slot_bytes + idx.max_moe_active_vram_bytes();
            const size_t headroom = std::min<size_t>(256ULL * 1024ULL * 1024ULL, budget_bytes / 8);
            if (mandatory + f16_kv + headroom <= budget_bytes || !q8_aligned) {
                return GGML_TYPE_F16;
            }
            return GGML_TYPE_Q8_0;
        }
        return q8_aligned ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    }

    if (backend_is_cuda(backend) && q8_aligned) {
        return GGML_TYPE_Q8_0;
    }
    return GGML_TYPE_F16;
}

int DoubleBufferedPipeline::resolve_cpu_threads(int requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    // Auto-detect physical CPU cores from /proc/cpuinfo to avoid SMT/Hyper-Threading contention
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

ggml_backend_ptr DoubleBufferedPipeline::create_backend(const PipelineConfig& config) {
    const BackendPreference pref =
        config.use_gpu ? config.backend : BackendPreference::Cpu;

    switch (pref) {
        case BackendPreference::Cuda: {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
            if (ggml_backend_cuda_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_cuda_init(config.gpu_device));
                if (ptr) {
                    return ptr;
                }
            }
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend cuda requested, but failed to initialize CUDA device " +
                std::to_string(config.gpu_device));
#else
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend cuda requested, but built without ONION_GGUF_CUDA=ON");
#endif
        }
        case BackendPreference::Vulkan: {
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
            if (ggml_backend_vk_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_vk_init(static_cast<size_t>(config.gpu_device)));
                if (ptr) {
                    return ptr;
                }
            }
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend vulkan requested, but failed to initialize Vulkan device " +
                std::to_string(config.gpu_device));
#else
            throw std::runtime_error(
                "DoubleBufferedPipeline: --backend vulkan requested, but built without ONION_GGUF_VULKAN=ON");
#endif
        }
        case BackendPreference::Auto: {
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
            if (ggml_backend_cuda_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_cuda_init(config.gpu_device));
                if (ptr) {
                    return ptr;
                }
            }
#endif
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
            if (ggml_backend_vk_get_device_count() > 0) {
                ggml_backend_ptr ptr(ggml_backend_vk_init(static_cast<size_t>(config.gpu_device)));
                if (ptr) {
                    return ptr;
                }
            }
#endif
            break;
        }
        case BackendPreference::Cpu:
            break;
    }

    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    if (!cpu) {
        throw std::runtime_error("DoubleBufferedPipeline: failed to initialize ggml CPU backend");
    }
    ggml_backend_cpu_set_n_threads(cpu.get(), resolve_cpu_threads(config.n_threads));
    return cpu;
}

std::string DoubleBufferedPipeline::backend_device_info() const {
    const std::string name = backend_name();
#if defined(ONION_GGUF_HAS_CUDA) || defined(ONION_GGUF_USE_CUDA)
    if (is_cuda_) {
        char desc[256] = {};
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_cuda_get_device_description(gpu_device_, desc, sizeof(desc));
        ggml_backend_cuda_get_device_memory(gpu_device_, &free_bytes, &total_bytes);
        char buf[384];
        std::snprintf(buf, sizeof(buf), "%s — %s (%.0f / %.0f MiB VRAM free)",
                      name.c_str(), desc,
                      static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        return std::string(buf);
    }
#endif
#if defined(ONION_GGUF_HAS_VULKAN) || defined(ONION_GGUF_USE_VULKAN)
    if (compute_backend_ && ggml_backend_is_vk(compute_backend_.get())) {
        char desc[256] = {};
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_vk_get_device_description(gpu_device_, desc, sizeof(desc));
        ggml_backend_vk_get_device_memory(gpu_device_, &free_bytes, &total_bytes);
        char buf[384];
        std::snprintf(buf, sizeof(buf), "%s — %s (%.0f / %.0f MiB VRAM free)",
                      name.c_str(), desc,
                      static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        return std::string(buf);
    }
#endif
    return name;
}

}  // namespace onion_gguf
