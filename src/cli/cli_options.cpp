#include "onion_gguf/cli/cli_options.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onion_gguf {

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*sig*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}
void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  -m, --model <path>       Path to .gguf model file\n"
              << "  --mmproj <path>          Path to multimodal projector .gguf (e.g. Qwen-VL)\n"
              << "  --mmproj-tier <mode>     Projector tier: auto|vram|ram|on-demand (default: on-demand)\n"
              << "  --image <path>           Attach image file for CLI prompt (repeatable)\n"
              << "  -p, --prompt <text>      Input prompt (default: \"Hello onion-gguf\")\n"
              << "  --serve                  Start OpenAI-compatible HTTP/1.1 + SSE server\n"
              << "  --profile <name>         Preset profile: ide|agentic (Q4_0 RAM KV, batch=512, spec-ngram, dyn-experts, max_concurrent=1; later flags override)\n"
              << "  --host <addr>            Server bind address (default: 127.0.0.1)\n"
              << "  --port <port>            Server listen port (default: 8080)\n"
              << "  --api-key <key>          Optional Bearer token required on /v1/*\n"
              << "  --cors-origin <origin>   CORS Access-Control-Allow-Origin (default: *)\n"
              << "  --no-prefix-cache        Disable longest-common-prefix KV caching in server\n"
              << "  --unified-kv             Share a single unified KV cache pool in RAM (default: ON)\n"
              << "  --no-unified-kv          Disable unified KV cache pool\n"
              << "  --max-concurrent, --parallel <N> Concurrent inference slots 1..16 (default: 2)\n"
              << "  --max-queue-size <N>     Max FIFO waiting requests before HTTP 429 (default: 32)\n"
              << "  --queue-timeout-ms <ms>  Max FIFO queue wait time before HTTP 503 (default: 60000)\n"
              << "  --kv-slots <N>           Multi-slot RAM KV prefix cache slots in server (default: 2; 0/1=single)\n"
              << "  --kv-checkpoints <N>     Context checkpoint stride in tokens (default: 32; 0=off)\n"
              << "  --kv-cache-dir <path>    Persist pinned KV snapshots (auto=/dev/shm/onion-gguf-kv, none=off)\n"
              << "  --clear-cache            Clear persisted KV snapshots in --kv-cache-dir on startup (or standalone if no model)\n"
              << "  --clear-cache-only       Clear persisted KV snapshots in --kv-cache-dir and exit 0\n"
              << "  --speculative-ngram      Enable zero-VRAM Prompt Lookup N-gram speculative decoding\n"
              << "  --no-speculative-ngram   Disable N-gram speculative decoding\n"
              << "  --draft-max <N>          Max N-gram candidate tokens per speculative pass (default: 5)\n"
              << "  --dynamic-expert-cache   Promote hot RAM/disk experts into VRAM between idle turns\n"
              << "  --no-dynamic-expert-cache Disable idle-turn dynamic expert promotion\n"
              << "  --reasoning-format <fmt> Reasoning output format: deepseek|none (default: deepseek)\n"
              << "  --vram-budget <MB>       Max VRAM budget in MiB (default: 3500)\n"
              << "  --ram-budget <MB|auto>   Max host RAM preload budget in MiB (default: auto=50% free; 0=off)\n"
              << "  --weights-tier <mode>    Non-expert layer tier: auto|vram|ram|disk (default: auto)\n"
              << "  --experts-preload <mode> MoE expert preload: auto|vram|ram|disk|none (default: auto)\n"
              << "  --experts-preload-cap <MB> Optional cap on total expert preload memory in MiB\n"
              << "  --expert-profile-tokens <N> Calibrate hot experts over N tokens (default: 128; 0=off)\n"
              << "  --expert-map-save <path> Save calibrated hot-expert frequency map (JSON)\n"
              << "  --expert-map-load <path> Load pre-calibrated hot-expert map at startup\n"
              << "  --draft-model <path>     Small dense GGUF for VRAM-resident speculative decoding\n"
              << "  --draft-steps <K>        Speculative tokens drafted per target pass (default: 4)\n"
              << "  --draft-vram-budget <MB|auto> VRAM carved out for draft model (default: auto)\n"
              << "  --ctx-size <N>           KV cache context length (default: 4096)\n"
              << "  --kv-type <auto|f16|q8_0|q4_0> KV cache quantization type (default: auto)\n"
              << "  --kv-offload <mode>      KV cache tier: auto|vram|ram|disk (default: auto)\n"
              << "  --kv-offload-ram         Alias for --kv-offload ram (pinned host RAM PCIe DMA)\n"
              << "  --kv-offload-disk        Alias for --kv-offload disk (O_DIRECT disk spill)\n"
              << "  --kv-offload-dir <path>  Directory for disk KV offload (default: /tmp)\n"
              << "  -fa, --flash-attn        Enable fused FlashAttention (default: auto/ON)\n"
              << "  --no-flash-attn          Disable fused FlashAttention (use standard matmul)\n"
              << "  --pinned-dma             Enable CUDA page-locked host DMA (default: ON)\n"
              << "  --no-pinned-dma          Disable CUDA page-locked host DMA\n"
              << "  --mmap                   Lazy mmap() weight loading for instant startup (default: ON)\n"
              << "  --no-mmap                Disable mmap(); preload via io_uring O_DIRECT\n"
              << "  --pinned                 Disable mmap() and preload into pinned host RAM (NVMe fast path)\n"
              << "  --hybrid-prefill-threshold <N> Run RAM-resident MoE experts on CPU-AVX2 for batches >= N (default: 32; 0=off)\n"
              << "  --prefill-batch-size <N> Physical prefill batch size (default: 512)\n"
              << "  --eval-batch-size <N>    Logical evaluation batch size (default: 2048)\n"
              << "  -v, --verbose            Print real-time request, prefill, parser state, and turn metrics to stderr\n"
              << "  --log-tokens             Stream live AI thinking/content/tool_calls to stderr (default: ON with -v)\n"
              << "  --no-log-tokens          Disable live AI token streaming on stderr even when -v is set\n"
              << "  -n, --n-predict <N>      Max tokens to generate (default: 64)\n"
              << "  --temp <float>           Sampling temperature (default: 0.7)\n"
              << "  --top-k <int>            Top-k sampling (default: 40)\n"
              << "  --top-p <float>          Top-p nucleus sampling (default: 0.95)\n"
              << "  --min-p <float>          Min-p dynamic probability threshold (default: 0.05)\n"
              << "  --repeat-penalty <float> Repeat penalty over recent tokens (default: 1.1)\n"
              << "  --repeat-last-n <int>    Window size for repeat penalty (default: 64)\n"
              << "  --seed <uint64>          RNG seed for sampling (default: 42)\n"
              << "  --greedy                 Force greedy argmax decoding (temp=0)\n"
              << "  --chat, -i               Interactive multi-turn chat in terminal (or wrap -p with chat template)\n"
              << "  --system <text>          Optional system prompt for --chat / -i mode\n"
              << "  --no-chat                Disable auto chat template even if chat_template exists\n"
              << "  --no-think               Disable thinking/reasoning mode (e.g. Ling detailed thinking off)\n"
              << "  --chat-template <name>   Chat template: auto|chatml|llama3|mistral|deepseek|harmony|granite|ling (or file path)\n"
              << "  --chat-template-file <p> Load external chat template file (.jinja / .txt)\n"
              << "  --gpu-device <idx>       GPU device index (default: 0)\n"
              << "  -t, --threads <N>        CPU thread cap (default: 0 = auto physical cores)\n"
              << "  --backend <mode>         Backend selection: auto|cuda|vulkan|cpu (default: auto)\n"
              << "  --cpu                    Force CPU backend (alias for --backend cpu)\n"
              << "  --benchmark              Print detailed benchmark summary\n"
              << "  --synthetic-moe          Generate & benchmark a synthetic Qwen MoE GGUF\n"
              << "  --synthetic-dense        Generate & benchmark a synthetic dense GGUF\n"
              << "  --agent                  Agentic chat: native tool calling loop (implies --chat)" << "\n"
              << "  --mcp-config <file>      Attach MCP servers from JSON ({mcpServers:{name:{command,args}}})\n"
              << "  --auto-approve           Skip [y/N/a] approval for bash/write_file/edit_file\n"
              << "  --workspace <dir>        File-tool root (default '.'); --max-agent-steps <N> default 12;"
              << " --tool-timeout-ms <ms> default 30000\n"
              << "  -h, --help               Show this help\n";
}
template <typename T>
T parse_enum(std::string_view value,
             std::span<const std::pair<std::string_view, T>> table,
             std::string_view flag_name,
             std::string_view expected_desc = {}) {
    for (const auto& [name, val] : table) {
        if (value == name) {
            return val;
        }
    }
    std::string msg = "Unsupported ";
    msg += flag_name;
    msg += ": ";
    msg += value;
    if (!expected_desc.empty()) {
        msg += " (expected ";
        msg += expected_desc;
        msg += ")";
    }
    throw std::invalid_argument(msg);
}

using FlagHandler = std::function<void(std::string_view)>;
using FlagTable = std::unordered_map<std::string_view, FlagHandler>;

void bind_flag(FlagTable& table,
               std::initializer_list<std::string_view> names,
               FlagHandler fn) {
    for (std::string_view name : names) {
        table.emplace(name, fn);
    }
}
std::optional<CliOptions> parse_cli_args(int argc, char** argv) {
    CliOptions opts;
    if (argc > 0 && argv[0] != nullptr) {
        const std::string prog = std::filesystem::path(argv[0]).filename().string();
        if (prog == "onion-gguf-server") {
            opts.serve_mode = true;
        }
    }

    for (int k = 1; k + 1 < argc; ++k) {
        if (std::string_view(argv[k]) == "--config") {
            std::string cfg_err;
            if (!apply_config_file(opts, argv[k + 1], &cfg_err)) {
                throw std::invalid_argument(cfg_err);
            }
        }
    }

    int i = 1;
    auto next_arg = [&](std::string_view flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument(std::string("Missing value for ") + std::string(flag));
        }
        return argv[++i];
    };

    static constexpr std::array<std::pair<std::string_view, onion_gguf::TierPolicy>, 4> kTierTable = {{
        {"auto", onion_gguf::TierPolicy::Auto},
        {"vram", onion_gguf::TierPolicy::Vram},
        {"ram",  onion_gguf::TierPolicy::Ram},
        {"disk", onion_gguf::TierPolicy::Disk},
    }};
    static constexpr std::array<std::pair<std::string_view, onion_gguf::ExpertPreloadPolicy>, 5> kExpertTable = {{
        {"auto", onion_gguf::ExpertPreloadPolicy::Auto},
        {"vram", onion_gguf::ExpertPreloadPolicy::Vram},
        {"ram",  onion_gguf::ExpertPreloadPolicy::Ram},
        {"disk", onion_gguf::ExpertPreloadPolicy::Disk},
        {"none", onion_gguf::ExpertPreloadPolicy::None},
    }};
    static constexpr std::array<std::pair<std::string_view, ggml_type>, 4> kKvTypeTable = {{
        {"auto", GGML_TYPE_COUNT},
        {"f16",  GGML_TYPE_F16},
        {"q8_0", GGML_TYPE_Q8_0},
        {"q4_0", GGML_TYPE_Q4_0},
    }};
    static constexpr std::array<std::pair<std::string_view, onion_gguf::ReasoningFormat>, 2> kReasoningTable = {{
        {"deepseek", onion_gguf::ReasoningFormat::DeepSeek},
        {"none",     onion_gguf::ReasoningFormat::None},
    }};
    static constexpr std::array<std::pair<std::string_view, onion_gguf::BackendPreference>, 4> kBackendTable = {{
        {"auto",   onion_gguf::BackendPreference::Auto},
        {"cuda",   onion_gguf::BackendPreference::Cuda},
        {"vulkan", onion_gguf::BackendPreference::Vulkan},
        {"cpu",    onion_gguf::BackendPreference::Cpu},
    }};
    static constexpr std::array<std::pair<std::string_view, onion_gguf::Tier2ComputePolicy>, 3> kTier2Table = {{
        {"auto",       onion_gguf::Tier2ComputePolicy::Auto},
        {"cpu",        onion_gguf::Tier2ComputePolicy::Cpu},
        {"gpu-stream", onion_gguf::Tier2ComputePolicy::GpuStream},
    }};

    bool help_requested = false;
    FlagTable table;

    bind_flag(table, {"-m", "--model"}, [&](std::string_view f) { opts.cfg.model_path = next_arg(f); });
    bind_flag(table, {"--mmproj"}, [&](std::string_view f) { opts.cfg.mmproj_path = next_arg(f); });
    bind_flag(table, {"--mmproj-tier"}, [&](std::string_view f) {
        const std::string tier = next_arg(f);
        if (tier != "auto" && tier != "vram" && tier != "ram" && tier != "on-demand") {
            throw std::invalid_argument("Invalid --mmproj-tier: " + tier);
        }
        opts.mmproj_tier = tier;
    });
    bind_flag(table, {"--image"}, [&](std::string_view f) { opts.image_paths.push_back(next_arg(f)); });
    bind_flag(table, {"-p", "--prompt"}, [&](std::string_view f) {
        opts.prompt = next_arg(f);
        opts.prompt_explicit = true;
    });
    bind_flag(table, {"--serve"}, [&](std::string_view) { opts.serve_mode = true; });
    bind_flag(table, {"--profile"}, [&](std::string_view f) {
        const std::string prof = next_arg(f);
        if (prof != "ide" && prof != "agentic") {
            throw std::invalid_argument("Unsupported --profile: " + prof + " (expected ide|agentic)");
        }
        opts.cfg.kv_offload = onion_gguf::TierPolicy::Ram;
        opts.cfg.kv_offload_mode = onion_gguf::KvOffloadMode::Ram;
        opts.cfg.kv_type = GGML_TYPE_Q4_0;
        opts.cfg.prefill_batch_size = 512;
        opts.cfg.eval_batch_size = 2048;
        opts.cfg.kv_checkpoints = 32;
        opts.srv_cfg.kv_checkpoints = 32;
        opts.srv_cfg.kv_cache_dir = "/dev/shm/onion-gguf-kv";
        opts.srv_cfg.speculative_ngram = true;
        opts.srv_cfg.draft_max = 5;
        opts.cfg.dynamic_expert_cache = true;
        opts.srv_cfg.reasoning_format = onion_gguf::ReasoningFormat::DeepSeek;
        opts.srv_cfg.max_concurrent = 1;
        opts.serve_mode = true;
    });
    bind_flag(table, {"--host"}, [&](std::string_view f) { opts.srv_cfg.host = next_arg(f); });
    bind_flag(table, {"--port"}, [&](std::string_view f) {
        const int p = std::stoi(next_arg(f));
        if (p < 0 || p > 65535) {
            throw std::invalid_argument("Invalid --port value");
        }
        opts.srv_cfg.port = static_cast<uint16_t>(p);
        opts.port_explicit = true;
    });
    bind_flag(table, {"--api-key"}, [&](std::string_view f) { opts.srv_cfg.api_key = next_arg(f); });
    bind_flag(table, {"--cors-origin"}, [&](std::string_view f) { opts.srv_cfg.cors_origin = next_arg(f); });
    bind_flag(table, {"--no-prefix-cache"}, [&](std::string_view) { opts.srv_cfg.prefix_cache = false; });
    bind_flag(table, {"--unified-kv"}, [&](std::string_view) { opts.srv_cfg.unified_kv = true; });
    bind_flag(table, {"--no-unified-kv"}, [&](std::string_view) { opts.srv_cfg.unified_kv = false; });
    bind_flag(table, {"--max-concurrent", "--parallel"}, [&](std::string_view f) {
        const size_t mc = std::stoull(next_arg(f));
        if (mc < 1 || mc > 16) {
            throw std::invalid_argument("--max-concurrent/--parallel must be between 1 and 16");
        }
        opts.srv_cfg.max_concurrent = mc;
    });
    bind_flag(table, {"--max-queue-size"}, [&](std::string_view f) {
        opts.srv_cfg.max_queue_size = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--queue-timeout-ms"}, [&](std::string_view f) {
        opts.srv_cfg.queue_timeout_ms = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--kv-slots"}, [&](std::string_view f) {
        opts.srv_cfg.kv_slots = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--kv-checkpoints"}, [&](std::string_view f) {
        const size_t cp = std::stoull(next_arg(f));
        opts.cfg.kv_checkpoints = cp;
        opts.srv_cfg.kv_checkpoints = cp;
    });
    bind_flag(table, {"--kv-cache-dir"}, [&](std::string_view f) { opts.srv_cfg.kv_cache_dir = next_arg(f); });
    bind_flag(table, {"--clear-cache"}, [&](std::string_view) {
        opts.srv_cfg.clear_cache_on_start = true;
        opts.clear_cache_flag = true;
    });
    bind_flag(table, {"--clear-cache-only"}, [&](std::string_view) {
        opts.srv_cfg.clear_cache_on_start = true;
        opts.clear_cache_only = true;
    });
    bind_flag(table, {"--speculative-ngram"}, [&](std::string_view) { opts.srv_cfg.speculative_ngram = true; });
    bind_flag(table, {"--no-speculative-ngram"}, [&](std::string_view) { opts.srv_cfg.speculative_ngram = false; });
    bind_flag(table, {"--draft-max"}, [&](std::string_view f) {
        const int dm = std::stoi(next_arg(f));
        if (dm < 1 || dm > 16) {
            throw std::invalid_argument("--draft-max must be between 1 and 16");
        }
        opts.srv_cfg.draft_max = dm;
    });
    bind_flag(table, {"--dynamic-expert-cache"}, [&](std::string_view) { opts.cfg.dynamic_expert_cache = true; });
    bind_flag(table, {"--no-dynamic-expert-cache"}, [&](std::string_view) { opts.cfg.dynamic_expert_cache = false; });
    bind_flag(table, {"--reasoning-format"}, [&](std::string_view f) {
        opts.srv_cfg.reasoning_format = parse_enum<onion_gguf::ReasoningFormat>(
            next_arg(f), kReasoningTable, "--reasoning-format", "deepseek|none");
    });
    bind_flag(table, {"--vram-budget"}, [&](std::string_view f) {
        opts.vram_budget_explicit = true;
        opts.cfg.vram_budget_mb = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--ram-budget"}, [&](std::string_view f) {
        const std::string rb = next_arg(f);
        if (rb == "auto") {
            opts.cfg.ram_budget_mb = -1;
            return;
        }
        const long long v = std::stoll(rb);
        if (v < 0) {
            throw std::invalid_argument("--ram-budget must be >= 0 or 'auto'");
        }
        opts.cfg.ram_budget_mb = static_cast<int64_t>(v);
    });
    bind_flag(table, {"--weights-tier"}, [&](std::string_view f) {
        opts.cfg.weights_tier = parse_enum<onion_gguf::TierPolicy>(next_arg(f), kTierTable, "--weights-tier");
    });
    bind_flag(table, {"--experts-preload"}, [&](std::string_view f) {
        opts.cfg.experts_preload = parse_enum<onion_gguf::ExpertPreloadPolicy>(
            next_arg(f), kExpertTable, "--experts-preload");
    });
    bind_flag(table, {"--experts-preload-cap"}, [&](std::string_view f) {
        opts.cfg.experts_preload_cap_mb = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--expert-profile-tokens"}, [&](std::string_view f) {
        opts.cfg.expert_profile_tokens = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--expert-map-save"}, [&](std::string_view f) { opts.cfg.expert_map_save_path = next_arg(f); });
    bind_flag(table, {"--expert-map-load"}, [&](std::string_view f) { opts.cfg.expert_map_load_path = next_arg(f); });
    bind_flag(table, {"--draft-model"}, [&](std::string_view f) { opts.spec_cfg.draft_model_path = next_arg(f); });
    bind_flag(table, {"--draft-steps"}, [&](std::string_view f) {
        opts.spec_cfg.draft_steps = std::max(1, std::stoi(next_arg(f)));
    });
    bind_flag(table, {"--draft-vram-budget"}, [&](std::string_view f) {
        const std::string db = next_arg(f);
        opts.spec_cfg.draft_vram_budget_mb = (db == "auto") ? 0 : std::stoull(db);
    });
    bind_flag(table, {"--ctx-size"}, [&](std::string_view f) { opts.cfg.ctx_size = std::stoull(next_arg(f)); });
    bind_flag(table, {"--kv-type"}, [&](std::string_view f) {
        opts.cfg.kv_type = parse_enum<ggml_type>(next_arg(f), kKvTypeTable, "--kv-type");
    });
    bind_flag(table, {"--kv-offload"}, [&](std::string_view f) {
        const auto tier = parse_enum<onion_gguf::TierPolicy>(next_arg(f), kTierTable, "--kv-offload");
        opts.cfg.kv_offload = tier;
        opts.cfg.kv_offload_nvme = (tier == onion_gguf::TierPolicy::Disk);
        switch (tier) {
            case onion_gguf::TierPolicy::Ram:  opts.cfg.kv_offload_mode = onion_gguf::KvOffloadMode::Ram; break;
            case onion_gguf::TierPolicy::Disk: opts.cfg.kv_offload_mode = onion_gguf::KvOffloadMode::Disk; break;
            case onion_gguf::TierPolicy::Auto:
            case onion_gguf::TierPolicy::Vram: opts.cfg.kv_offload_mode = onion_gguf::KvOffloadMode::Vram; break;
        }
    });
    bind_flag(table, {"--kv-offload-ram"}, [&](std::string_view) {
        opts.cfg.kv_offload = onion_gguf::TierPolicy::Ram;
        opts.cfg.kv_offload_mode = onion_gguf::KvOffloadMode::Ram;
        opts.cfg.kv_offload_nvme = false;
    });
    bind_flag(table, {"--kv-offload-disk", "--kv-offload-nvme"}, [&](std::string_view) {
        opts.cfg.kv_offload = onion_gguf::TierPolicy::Disk;
        opts.cfg.kv_offload_mode = onion_gguf::KvOffloadMode::Disk;
        opts.cfg.kv_offload_nvme = true;
    });
    bind_flag(table, {"--kv-offload-dir"}, [&](std::string_view f) { opts.cfg.kv_offload_dir = next_arg(f); });
    bind_flag(table, {"-fa", "--flash-attn"}, [&](std::string_view) { opts.cfg.flash_attn = true; });
    bind_flag(table, {"--no-flash-attn"}, [&](std::string_view) { opts.cfg.flash_attn = false; });
    bind_flag(table, {"--pinned-dma"}, [&](std::string_view) { opts.cfg.pinned_dma = true; });
    bind_flag(table, {"--no-pinned-dma"}, [&](std::string_view) { opts.cfg.pinned_dma = false; });
    bind_flag(table, {"--mmap"}, [&](std::string_view) { opts.cfg.use_mmap = true; });
    bind_flag(table, {"--no-mmap"}, [&](std::string_view) { opts.cfg.use_mmap = false; });
    bind_flag(table, {"--pinned"}, [&](std::string_view) {
        opts.cfg.use_mmap = false;
        opts.cfg.pinned_dma = true;
    });
    bind_flag(table, {"--hybrid-prefill-threshold"}, [&](std::string_view f) {
        opts.cfg.hybrid_prefill_threshold = std::stoull(next_arg(f));
    });
    bind_flag(table, {"--prefill-batch-size"}, [&](std::string_view f) {
        opts.cfg.prefill_batch_size = std::max<size_t>(1, std::stoull(next_arg(f)));
    });
    bind_flag(table, {"--eval-batch-size"}, [&](std::string_view f) {
        opts.cfg.eval_batch_size = std::max<size_t>(1, std::stoull(next_arg(f)));
    });
    bind_flag(table, {"--vram-headroom-mb"}, [&](std::string_view f) { opts.cfg.vram_headroom_mb = std::stoull(next_arg(f)); });
    bind_flag(table, {"--ram-headroom-mb"}, [&](std::string_view f) { opts.cfg.ram_headroom_mb = std::stoull(next_arg(f)); });
    bind_flag(table, {"--batch-size"}, [&](std::string_view f) {
        const size_t b = std::max<size_t>(1, std::stoull(next_arg(f)));
        opts.cfg.prefill_batch_size = b;
        opts.cfg.eval_batch_size = std::max(b, opts.cfg.eval_batch_size);
    });
    bind_flag(table, {"--tier-policy"}, [&](std::string_view f) {
        opts.cfg.weights_tier = parse_enum<onion_gguf::TierPolicy>(next_arg(f), kTierTable, "--tier-policy");
    });
    bind_flag(table, {"--nvme-ring-mb"}, [&](std::string_view f) { opts.cfg.nvme_ring_mb = std::stoull(next_arg(f)); });
    bind_flag(table, {"--tier2-compute"}, [&](std::string_view f) {
        opts.cfg.tier2_compute = parse_enum<onion_gguf::Tier2ComputePolicy>(
            next_arg(f), kTier2Table, "--tier2-compute", "auto|cpu|gpu-stream");
    });
    bind_flag(table, {"--fuse-moe-decode"}, [&](std::string_view) { opts.cfg.fuse_moe_decode = true; });
    bind_flag(table, {"--no-fuse-moe-decode"}, [&](std::string_view) { opts.cfg.fuse_moe_decode = false; });
    bind_flag(table, {"--config"}, [&](std::string_view) { (void)next_arg("--config"); });
    bind_flag(table, {"-v", "--verbose"}, [&](std::string_view) {
        opts.cfg.verbose = true;
        opts.srv_cfg.verbose = true;
    });
    bind_flag(table, {"--log-tokens"}, [&](std::string_view) {
        opts.log_tokens_explicit = true;
        opts.log_tokens_val = true;
    });
    bind_flag(table, {"--no-log-tokens"}, [&](std::string_view) {
        opts.log_tokens_explicit = true;
        opts.log_tokens_val = false;
    });
    bind_flag(table, {"-n", "--n-predict"}, [&](std::string_view f) { opts.n_predict = std::stoi(next_arg(f)); });
    bind_flag(table, {"--temp"}, [&](std::string_view f) { opts.samp_cfg.temp = std::stof(next_arg(f)); });
    bind_flag(table, {"--top-k"}, [&](std::string_view f) { opts.samp_cfg.top_k = std::stoi(next_arg(f)); });
    bind_flag(table, {"--top-p"}, [&](std::string_view f) {
        opts.samp_cfg.top_p = std::stof(next_arg(f));
        opts.top_p_explicit = true;
    });
    bind_flag(table, {"--min-p"}, [&](std::string_view f) { opts.samp_cfg.min_p = std::stof(next_arg(f)); });
    bind_flag(table, {"--repeat-penalty"}, [&](std::string_view f) {
        opts.samp_cfg.repeat_penalty = std::stof(next_arg(f));
    });
    bind_flag(table, {"--repeat-last-n"}, [&](std::string_view f) {
        opts.samp_cfg.repeat_last_n = std::stoi(next_arg(f));
    });
    bind_flag(table, {"--seed"}, [&](std::string_view f) { opts.samp_cfg.seed = std::stoull(next_arg(f)); });
    bind_flag(table, {"--greedy"}, [&](std::string_view) { opts.samp_cfg.greedy = true; });
    bind_flag(table, {"--chat"}, [&](std::string_view) {
        opts.chat_flag = true;
        opts.serve_mode = false;
    });
    bind_flag(table, {"-i", "--interactive"}, [&](std::string_view) {
        opts.interactive_flag = true;
        opts.chat_flag = true;
        opts.serve_mode = false;
    });
    bind_flag(table, {"--system"}, [&](std::string_view f) { opts.system_prompt = next_arg(f); });
    bind_flag(table, {"--no-chat"}, [&](std::string_view) { opts.no_chat_flag = true; });
    bind_flag(table, {"--no-think"}, [&](std::string_view) { opts.no_think = true; });
    bind_flag(table, {"-q", "--quiet"}, [&](std::string_view) {
        opts.quiet = true;
        opts.cfg.quiet = true;
    });
    bind_flag(table, {"--chat-template"}, [&](std::string_view f) {
        const std::string val = next_arg(f);
        std::error_code ec;
        if (std::filesystem::is_regular_file(val, ec) ||
            val.find('/') != std::string::npos ||
            val.ends_with(".jinja") || val.ends_with(".txt")) {
            opts.chat_template_file = val;
            opts.srv_cfg.custom_chat_template = onion_gguf::load_chat_template_file(val);
        } else {
            opts.srv_cfg.chat_template = onion_gguf::parse_chat_template_name(val);
        }
    });
    bind_flag(table, {"--chat-template-file"}, [&](std::string_view f) {
        opts.chat_template_file = next_arg(f);
        opts.srv_cfg.custom_chat_template = onion_gguf::load_chat_template_file(opts.chat_template_file);
    });
    bind_flag(table, {"--gpu-device"}, [&](std::string_view f) { opts.cfg.gpu_device = std::stoi(next_arg(f)); });
    bind_flag(table, {"-t", "--threads"}, [&](std::string_view f) {
        const int t = std::stoi(next_arg(f));
        if (t < 0) {
            throw std::invalid_argument("--threads must be >= 0 (0 = auto)");
        }
        opts.cfg.n_threads = t;
    });
    bind_flag(table, {"--backend"}, [&](std::string_view f) {
        const auto pref = parse_enum<onion_gguf::BackendPreference>(
            next_arg(f), kBackendTable, "--backend", "auto|cuda|vulkan|cpu");
        opts.cfg.backend = pref;
        opts.cfg.use_gpu = (pref != onion_gguf::BackendPreference::Cpu);
    });
    bind_flag(table, {"--cpu"}, [&](std::string_view) {
        opts.cfg.backend = onion_gguf::BackendPreference::Cpu;
        opts.cfg.use_gpu = false;
    });
    bind_flag(table, {"--benchmark"}, [&](std::string_view) { opts.benchmark = true; });
    bind_flag(table, {"--synthetic-moe"}, [&](std::string_view) { opts.synth_moe = true; });
    bind_flag(table, {"--synthetic-dense"}, [&](std::string_view) { opts.synth_dense = true; });
    bind_flag(table, {"--agent"}, [&](std::string_view) { opts.agent_flag = true; opts.chat_flag = true; opts.serve_mode = false; });
    bind_flag(table, {"--mcp-config"}, [&](std::string_view f) { opts.mcp_config = next_arg(f); });
    bind_flag(table, {"--auto-approve"}, [&](std::string_view) { opts.auto_approve = true; });
    bind_flag(table, {"--workspace"}, [&](std::string_view f) { opts.workspace = next_arg(f); });
    bind_flag(table, {"--max-agent-steps"}, [&](std::string_view f) { opts.max_agent_steps = std::max(1, std::stoi(next_arg(f))); });
    bind_flag(table, {"--tool-timeout-ms"}, [&](std::string_view f) { opts.tool_timeout_ms = std::max(1, std::stoi(next_arg(f))); });
    bind_flag(table, {"-h", "--help"}, [&](std::string_view) {
        print_usage(argv[0]);
        help_requested = true;
    });

    for (; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto it = table.find(arg);
        if (it == table.end()) {
            throw std::invalid_argument("Unknown argument: " + std::string(arg));
        }
        it->second(arg);
        if (help_requested) {
            return std::nullopt;
        }
    }
    apply_auto_hardware_defaults(opts);
    if (opts.cfg.backend == onion_gguf::BackendPreference::Cpu && !opts.vram_budget_explicit) {
        opts.cfg.vram_budget_mb = 0;
    }
    return opts;
}

}  // namespace onion_gguf
