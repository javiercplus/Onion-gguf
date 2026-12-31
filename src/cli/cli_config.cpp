#include "onion_gguf/cli/cli_options.hpp"

#include "onion_gguf/core/hardware_probe.hpp"
#include "onion_gguf/server/http_json.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace onion_gguf {

namespace {

bool parse_tier(std::string_view s, TierPolicy& out) {
    if (s == "auto") { out = TierPolicy::Auto; return true; }
    if (s == "vram") { out = TierPolicy::Vram; return true; }
    if (s == "ram")  { out = TierPolicy::Ram;  return true; }
    if (s == "disk") { out = TierPolicy::Disk; return true; }
    return false;
}

bool parse_preload(std::string_view s, ExpertPreloadPolicy& out) {
    if (s == "auto") { out = ExpertPreloadPolicy::Auto; return true; }
    if (s == "vram") { out = ExpertPreloadPolicy::Vram; return true; }
    if (s == "ram")  { out = ExpertPreloadPolicy::Ram;  return true; }
    if (s == "disk") { out = ExpertPreloadPolicy::Disk; return true; }
    if (s == "none") { out = ExpertPreloadPolicy::None; return true; }
    return false;
}

bool parse_tier2(std::string_view s, Tier2ComputePolicy& out) {
    if (s == "auto") { out = Tier2ComputePolicy::Auto; return true; }
    if (s == "cpu") { out = Tier2ComputePolicy::Cpu; return true; }
    if (s == "gpu-stream" || s == "stream") { out = Tier2ComputePolicy::GpuStream; return true; }
    return false;
}

bool parse_kv_type(std::string_view s, ggml_type& out) {
    if (s == "auto") { out = GGML_TYPE_COUNT; return true; }
    if (s == "f16") { out = GGML_TYPE_F16; return true; }
    if (s == "q8_0") { out = GGML_TYPE_Q8_0; return true; }
    if (s == "q4_0") { out = GGML_TYPE_Q4_0; return true; }
    return false;
}

}  // namespace

bool apply_config_file(CliOptions& opts, const std::string& path, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open config file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    detail::JsonValue root;
    try {
        root = detail::JsonParser(oss.str()).parse();
    } catch (const std::exception& ex) {
        if (err) *err = std::string("invalid config JSON: ") + ex.what();
        return false;
    }
    if (!root.is_object()) {
        if (err) *err = "config root must be a JSON object";
        return false;
    }
    auto& cfg = opts.cfg;
    for (const auto& [key, val] : root.as_object()) {
        if (key == "mmproj" && val.is_string()) {
            cfg.mmproj_path = val.as_string();
        } else if (key == "mmproj_tier" && val.is_string()) {
            opts.mmproj_tier = val.as_string();
        } else if (key == "threads" && val.is_number()) {
            cfg.n_threads = val.as_int(0);
        } else if (key == "vram_budget_mb" && val.is_number()) {
            cfg.vram_budget_mb = static_cast<size_t>(val.as_number());
            opts.vram_budget_explicit = true;
        } else if (key == "ram_budget_mb" && val.is_number()) {
            cfg.ram_budget_mb = static_cast<int64_t>(val.as_number());
        } else if (key == "vram_headroom_mb" && val.is_number()) {
            cfg.vram_headroom_mb = static_cast<size_t>(val.as_number());
        } else if (key == "ram_headroom_mb" && val.is_number()) {
            cfg.ram_headroom_mb = static_cast<size_t>(val.as_number());
        } else if (key == "batch_size" && val.is_number()) {
            cfg.prefill_batch_size = static_cast<size_t>(val.as_number());
            cfg.eval_batch_size = std::max(cfg.prefill_batch_size, cfg.eval_batch_size);
        } else if (key == "hybrid_prefill_threshold" && val.is_number()) {
            cfg.hybrid_prefill_threshold = static_cast<size_t>(val.as_number());
        } else if (key == "nvme_ring_mb" && val.is_number()) {
            cfg.nvme_ring_mb = static_cast<size_t>(val.as_number());
        } else if (key == "ctx_size" && val.is_number()) {
            cfg.ctx_size = static_cast<size_t>(val.as_number());
        } else if (key == "gpu_device" && val.is_number()) {
            cfg.gpu_device = val.as_int(0);
        } else if (key == "fuse_moe_decode" && val.is_bool()) {
            cfg.fuse_moe_decode = val.as_bool(true);
        } else if (key == "use_mmap" && val.is_bool()) {
            cfg.use_mmap = val.as_bool(true);
        } else if (key == "pinned_dma" && val.is_bool()) {
            cfg.pinned_dma = val.as_bool(true);
        } else if (key == "flash_attn" && val.is_bool()) {
            cfg.flash_attn = val.as_bool(true);
        } else if (key == "tier_policy" && val.is_string()) {
            parse_tier(val.as_string(), cfg.weights_tier);
        } else if (key == "experts_preload" && val.is_string()) {
            parse_preload(val.as_string(), cfg.experts_preload);
        } else if (key == "tier2_compute" && val.is_string()) {
            parse_tier2(val.as_string(), cfg.tier2_compute);
        } else if (key == "kv_type" && val.is_string()) {
            parse_kv_type(val.as_string(), cfg.kv_type);
        }
    }
    return true;
}

void apply_auto_hardware_defaults(CliOptions& opts) {
    auto& cfg = opts.cfg;
    const bool gpu = cfg.use_gpu && cfg.backend != BackendPreference::Cpu;
    const HardwareProbe probe = probe_hardware(gpu ? cfg.gpu_device : -1);

    if (cfg.n_threads <= 0) {
        cfg.n_threads = probe.physical_cores;
    }
    if (gpu && !opts.vram_budget_explicit) {
        if (probe.cuda_free_bytes > 0) {
            const size_t head = cfg.vram_headroom_mb * 1024ULL * 1024ULL;
            const size_t usable = probe.cuda_free_bytes > head ? probe.cuda_free_bytes - head : 0;
            cfg.vram_budget_mb = usable / (1024ULL * 1024ULL);
        }
    }
    if (cfg.ram_budget_mb == -1) {
        const size_t head = cfg.ram_headroom_mb * 1024ULL * 1024ULL;
        if (probe.available_ram_bytes > head) {
            cfg.ram_budget_mb = static_cast<int64_t>((probe.available_ram_bytes - head) / (1024ULL * 1024ULL));
        } else {
            cfg.ram_budget_mb = 0;
        }
    }
}

}  // namespace onion_gguf
