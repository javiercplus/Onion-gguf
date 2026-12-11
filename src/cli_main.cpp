#include "onion_gguf/chat_template.hpp"
#include "onion_gguf/http_server.hpp"
#include "onion_gguf/pipeline.hpp"
#include "onion_gguf/speculative.hpp"
#include "onion_gguf/tokenizer.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct TempFileGuard {
    std::string path;
    bool active = false;
    ~TempFileGuard() {
        if (active && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

float synth_val(int seed, size_t idx) {
    const uint32_t h = static_cast<uint32_t>(seed) * 2654435761U + static_cast<uint32_t>(idx) * 2246822519U;
    return (static_cast<float>(h % 2000U) - 1000.0f) * 1e-4f;
}

void add_synth_2d(ggml_context* ctx,
                  gguf_context* gctx,
                  const std::string& name,
                  int64_t ne0,
                  int64_t ne1,
                  int seed,
                  bool is_norm = false) {
    ggml_tensor* t = (ne1 > 1)
                         ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1)
                         : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1);
    for (size_t i = 0; i < n; ++i) {
        d[i] = is_norm ? 1.0f : synth_val(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void add_synth_3d(ggml_context* ctx,
                  gguf_context* gctx,
                  const std::string& name,
                  int64_t ne0,
                  int64_t ne1,
                  int64_t ne2,
                  int seed) {
    ggml_tensor* t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    float* d = ggml_get_data_f32(t);
    const size_t n = static_cast<size_t>(ne0 * ne1 * ne2);
    for (size_t i = 0; i < n; ++i) {
        d[i] = synth_val(seed, i);
    }
    gguf_add_tensor(gctx, t);
}

void generate_synthetic_model(const std::string& path, bool moe) {
    constexpr int kLayers = 6;
    constexpr int kEmbd = 128;
    constexpr int kFf = 256;
    constexpr int kExperts = 8;
    constexpr int kTopK = 2;
    constexpr int kVocab = 64;

    const size_t n_tensors = 3 + static_cast<size_t>(kLayers) * (moe ? 10 : 9);
    const size_t per_layer_floats =
        moe ? (2 * kEmbd + 4 * kEmbd * kEmbd + kEmbd * kExperts +
               3ULL * static_cast<size_t>(kEmbd) * kFf * kExperts)
            : (2 * kEmbd + 4 * kEmbd * kEmbd + 3 * kEmbd * kFf);
    const size_t data_bytes =
        (static_cast<size_t>(kVocab) * kEmbd * 2 + kEmbd + kLayers * per_layer_floats) * sizeof(float);

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * (n_tensors + 16) + data_bytes + 8192, nullptr, false}));
    gguf_context_ptr gctx(gguf_init_empty());
    if (!ctx || !gctx) {
        throw std::runtime_error("generate_synthetic_model: allocation failed");
    }

    const std::string arch = moe ? "qwen2moe" : "llama";
    gguf_set_val_str(gctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_u32(gctx.get(), (arch + ".block_count").c_str(), kLayers);
    gguf_set_val_u32(gctx.get(), (arch + ".embedding_length").c_str(), kEmbd);
    gguf_set_val_u32(gctx.get(), (arch + ".feed_forward_length").c_str(), kFf);
    gguf_set_val_u32(gctx.get(), (arch + ".attention.head_count").c_str(), 4);
    gguf_set_val_u32(gctx.get(), (arch + ".attention.head_count_kv").c_str(), 4);
    gguf_set_val_f32(gctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (moe) {
        gguf_set_val_u32(gctx.get(), "qwen2moe.expert_count", kExperts);
        gguf_set_val_u32(gctx.get(), "qwen2moe.expert_used_count", kTopK);
    }

    add_synth_2d(ctx.get(), gctx.get(), "token_embd.weight", kEmbd, kVocab, 1);
    add_synth_2d(ctx.get(), gctx.get(), "output_norm.weight", kEmbd, 1, 2, true);
    add_synth_2d(ctx.get(), gctx.get(), "output.weight", kEmbd, kVocab, 3);

    int seed = 500;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_norm.weight", kEmbd, 1, seed++, true);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_q.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_k.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_v.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "attn_output.weight", kEmbd, kEmbd, seed++);
        add_synth_2d(ctx.get(), gctx.get(), p + "ffn_norm.weight", kEmbd, 1, seed++, true);
        if (moe) {
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_gate_inp.weight", kEmbd, kExperts, seed++);
            add_synth_3d(ctx.get(), gctx.get(), p + "ffn_gate_exps.weight", kEmbd, kFf, kExperts, seed++);
            add_synth_3d(ctx.get(), gctx.get(), p + "ffn_up_exps.weight",   kEmbd, kFf, kExperts, seed++);
            add_synth_3d(ctx.get(), gctx.get(), p + "ffn_down_exps.weight", kFf, kEmbd, kExperts, seed++);
        } else {
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_gate.weight", kEmbd, kFf, seed++);
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_up.weight",   kEmbd, kFf, seed++);
            add_synth_2d(ctx.get(), gctx.get(), p + "ffn_down.weight", kFf, kEmbd, seed++);
        }
    }

    if (!gguf_write_to_file(gctx.get(), path.c_str(), false)) {
        throw std::runtime_error("gguf_write_to_file failed for " + path);
    }
}

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*sig*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  -m, --model <path>       Path to .gguf model file\n"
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
              << "  -h, --help               Show this help\n";
}

struct CliOptions {
    bool vram_budget_explicit = false;
    std::string chat_template_file;
    onion_gguf::PipelineConfig cfg;
    onion_gguf::SpeculativeConfig spec_cfg;
    onion_gguf::SamplingConfig samp_cfg;
    onion_gguf::ServerConfig srv_cfg;
    std::string prompt = "Hello onion-gguf";
    std::string system_prompt;
    int n_predict = 64;
    bool serve_mode = false;
    bool top_p_explicit = false;
    bool no_think = false;
    bool clear_cache_flag = false;
    bool clear_cache_only = false;
    bool log_tokens_explicit = false;
    bool log_tokens_val = false;
    bool benchmark = false;
    bool synth_moe = false;
    bool synth_dense = false;
    bool chat_flag = false;
    bool interactive_flag = false;
    bool no_chat_flag = false;
    bool prompt_explicit = false;
    bool port_explicit = false;
};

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

    bool help_requested = false;
    FlagTable table;

    bind_flag(table, {"-m", "--model"}, [&](std::string_view f) { opts.cfg.model_path = next_arg(f); });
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
    if (opts.cfg.backend == onion_gguf::BackendPreference::Cpu && !opts.vram_budget_explicit) {
        opts.cfg.vram_budget_mb = 0;
    }
    return opts;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto opts_opt = parse_cli_args(argc, argv);
        if (!opts_opt) {
            return 0;
        }
        CliOptions& opts = *opts_opt;
        auto& cfg = opts.cfg;
        auto& spec_cfg = opts.spec_cfg;
        auto& samp_cfg = opts.samp_cfg;
        auto& srv_cfg = opts.srv_cfg;
        const std::string& prompt = opts.prompt;
        const std::string& system_prompt = opts.system_prompt;
        const int n_predict = opts.n_predict;
        bool serve_mode = opts.serve_mode;
        const bool clear_cache_flag = opts.clear_cache_flag;
        const bool clear_cache_only = opts.clear_cache_only;
        const bool log_tokens_explicit = opts.log_tokens_explicit;
        const bool log_tokens_val = opts.log_tokens_val;
        const bool benchmark = opts.benchmark;
        const bool synth_moe = opts.synth_moe;
        const bool synth_dense = opts.synth_dense;
        const bool chat_flag = opts.chat_flag;
        const bool interactive_flag = opts.interactive_flag;
        const bool no_chat_flag = opts.no_chat_flag;
        const bool prompt_explicit = opts.prompt_explicit;
        const bool port_explicit = opts.port_explicit;

        if (clear_cache_only || (clear_cache_flag && cfg.model_path.empty() && !synth_moe && !synth_dense)) {
            std::string target_dir = srv_cfg.kv_cache_dir;
            if (target_dir == "auto") {
                target_dir = "/dev/shm/onion-gguf-kv";
            }
            if (target_dir == "none" || target_dir.empty()) {
                std::cout << "KV cache dir disabled; nothing to clear.\n";
                return 0;
            }
            const size_t removed = onion_gguf::clear_kv_snapshot_dir(target_dir, true);
            std::cout << "Cleared " << removed << " persisted KV snapshot file(s) from " << target_dir << "\n";
            return 0;
        }

        if (port_explicit && !prompt_explicit && !chat_flag && !interactive_flag) {
            serve_mode = true;
        }
        const bool run_interactive_chat = !serve_mode && (interactive_flag || (chat_flag && !prompt_explicit));

        TempFileGuard synth_guard;
        if (synth_moe || synth_dense) {
            cfg.model_path = synth_moe ? "/tmp/onion_gguf_cli_moe.gguf" : "/tmp/onion_gguf_cli_dense.gguf";
            synth_guard.path = cfg.model_path;
            synth_guard.active = true;
            generate_synthetic_model(cfg.model_path, synth_moe);
        }

        if (cfg.model_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }

        std::unique_ptr<onion_gguf::DoubleBufferedPipeline> draft_pipeline;
        if (!spec_cfg.draft_model_path.empty()) {
            const onion_gguf::PipelineConfig draft_cfg =
                onion_gguf::build_draft_pipeline_config(cfg, spec_cfg);
            draft_pipeline = std::make_unique<onion_gguf::DoubleBufferedPipeline>(draft_cfg);
        }

        onion_gguf::DoubleBufferedPipeline pipeline(cfg);
        std::unique_ptr<onion_gguf::SpeculativeDecoder> spec_decoder;
        if (draft_pipeline) {
            spec_decoder = std::make_unique<onion_gguf::SpeculativeDecoder>(
                pipeline, *draft_pipeline, spec_cfg.draft_steps, samp_cfg);
        }
        onion_gguf::GgufTokenizer tokenizer = onion_gguf::GgufTokenizer::load_from_gguf(cfg.model_path);
        onion_gguf::Sampler sampler(samp_cfg);

        const auto& hp = pipeline.index().hparams();

        const onion_gguf::ChatTemplateFamily active_chat_tmpl =
            (srv_cfg.chat_template == onion_gguf::ChatTemplateFamily::Auto)
                ? onion_gguf::detect_chat_template(tokenizer.chat_template(), hp.arch)
                : srv_cfg.chat_template;
        const std::string chat_tmpl_desc = !opts.chat_template_file.empty()
            ? ("file (" + opts.chat_template_file + ")")
            : ((srv_cfg.chat_template == onion_gguf::ChatTemplateFamily::Auto && tokenizer.has_chat_template())
                ? (std::string("gguf-embedded (") + onion_gguf::chat_template_name(active_chat_tmpl) + ")")
                : (std::string("builtin (") + onion_gguf::chat_template_name(active_chat_tmpl) + ")"));

        const auto kv_mode = pipeline.kv_offload_mode();
        const char* kv_mode_str =
            kv_mode == onion_gguf::KvOffloadMode::Ram ? "RAM" :
            (kv_mode == onion_gguf::KvOffloadMode::Disk ? "Disk" : "VRAM");

        std::cout << "=== onion-gguf-cli ===\n"
                  << "Model      : " << cfg.model_path << "\n"
                  << "Arch       : " << hp.arch << " (layers=" << hp.n_layers
                  << ", embd=" << hp.n_embd << ", ff=" << hp.n_ff
                  << ", experts=" << hp.n_experts << ", top_k=" << hp.n_experts_used << ")\n"
                  << "Backend    : " << pipeline.backend_device_info() << "\n"
                  << "Threads    : " << pipeline.n_threads() << " CPU threads\n"
                  << "ChatTmpl   : " << chat_tmpl_desc << "\n"
                  << "FlashAttn  : " << (pipeline.is_flash_attn_active() ? "ON" : "OFF") << "\n";
        if (spec_decoder) {
            std::cout << "Speculative  : "
                      << std::filesystem::path(spec_cfg.draft_model_path).filename().string()
                      << " (" << std::fixed << std::setprecision(1)
                      << (static_cast<double>(spec_decoder->draft_vram_bytes()) / (1024.0 * 1024.0))
                      << " MiB VRAM, K=" << spec_decoder->draft_steps() << ")\n";
        }
        std::cout << "Loader     : " << (pipeline.is_mmap_active() ? "mmap (lazy + MADV_WILLNEED)" : "io_uring O_DIRECT")
                  << " | PinnedDMA=" << (pipeline.is_host_dma_pinned() ? "ON" : "OFF")
                  << " (I/O=" << (pipeline.is_io_uring_active() ? "io_uring" : "pread-fallback")
                  << ", O_DIRECT=" << (pipeline.is_direct_io() ? "ON" : "OFF") << ")\n"
                  << "Weights    : " << pipeline.pinned_layers() << " / " << hp.n_layers << " non-expert layers in VRAM"
                  << (pipeline.is_static_decode_active() ? " [Static Graph: ON]" : "")
                  << "\n";
        if (pipeline.expert_total_count() > 0) {
            const size_t disk_exps = pipeline.expert_total_count() -
                                     pipeline.expert_vram_count() - pipeline.expert_ram_count();
            const char* ram_tag = pipeline.expert_ram_mapped()
                                      ? " mmap RAM ("
                                      : (pipeline.expert_ram_pinned() ? " pinned RAM (" : " RAM (");
            std::cout << "Experts    : "
                      << pipeline.expert_vram_count() << " VRAM ("
                      << std::fixed << std::setprecision(1)
                      << (static_cast<double>(pipeline.expert_vram_bytes()) / (1024.0 * 1024.0)) << " MiB), "
                      << pipeline.expert_ram_count() << ram_tag
                      << (static_cast<double>(pipeline.expert_ram_bytes()) / (1024.0 * 1024.0)) << " MiB), "
                      << disk_exps << " Disk / " << pipeline.expert_total_count() << " total"
                      << (pipeline.hybrid_prefill_threshold() > 0 && pipeline.expert_ram_count() > 0
                              ? (" [hybrid-prefill >= " + std::to_string(pipeline.hybrid_prefill_threshold()) +
                                 ", batch=" + std::to_string(pipeline.prefill_batch_size()) + "]")
                              : std::string(""))
                      << (pipeline.expert_map_loaded()
                              ? (" [map loaded: " + std::to_string(pipeline.calibrated_tokens()) + " tok]")
                              : std::string(""))
                      << "\n";
        }
        std::cout << "KV Cache   : ctx=" << pipeline.ctx_size()
                  << ", type=" << ggml_type_name(pipeline.kv_type())
                  << (pipeline.is_kv_type_auto() ? " (auto)" : "")
                  << (pipeline.is_q8_kv_fast_path() ? " (native CUDA)" : "")
                  << ", offload=" << kv_mode_str
                  << " (" << std::fixed << std::setprecision(2)
                  << (static_cast<double>(pipeline.kv_cache_vram_bytes()) / (1024.0 * 1024.0)) << " MiB VRAM"
                  << (kv_mode == onion_gguf::KvOffloadMode::Ram
                          ? (", " + std::to_string(static_cast<size_t>(
                                        pipeline.kv_cache_ram_bytes() / (1024ULL * 1024ULL))) +
                             " MiB " + (pipeline.is_kv_ram_pinned() ? "pinned " : "") + "RAM")
                          : std::string(""))
                  << ")\n"
                  << "Budgets    : VRAM "
                  << ((cfg.backend == onion_gguf::BackendPreference::Cpu || std::string_view(pipeline.backend_name()) == "CPU")
                          ? 0.0
                          : (static_cast<double>(pipeline.vram_usage_bytes()) / (1024.0 * 1024.0)))
                  << " / " << cfg.vram_budget_mb << " MiB"
                  << " | RAM "
                  << (static_cast<double>(pipeline.expert_ram_bytes() + pipeline.kv_cache_ram_bytes() +
                                          ((cfg.backend == onion_gguf::BackendPreference::Cpu || std::string_view(pipeline.backend_name()) == "CPU")
                                               ? pipeline.vram_usage_bytes()
                                               : 0)) /
                      (1024.0 * 1024.0))
                  << " / " << (pipeline.resolved_ram_budget_bytes() / (1024ULL * 1024ULL)) << " MiB"
                  << ((pipeline.is_embed_on_cpu() || pipeline.is_output_on_cpu())
                          ? std::string(" [CPU fallback: ") +
                                (pipeline.is_embed_on_cpu() ? "token_embd" : "") +
                                ((pipeline.is_embed_on_cpu() && pipeline.is_output_on_cpu()) ? ", " : "") +
                                (pipeline.is_output_on_cpu() ? "output" : "") + "]"
                          : std::string(""))
                  << "\n";

        if (serve_mode) {
            srv_cfg.log_tokens = log_tokens_explicit ? log_tokens_val : srv_cfg.verbose;
            srv_cfg.model_id = std::filesystem::path(cfg.model_path).filename().string();
            g_shutdown_requested.store(false, std::memory_order_release);
            std::signal(SIGINT, handle_signal);
            std::signal(SIGTERM, handle_signal);

            onion_gguf::HttpServer server(srv_cfg, pipeline, tokenizer);
            server.start();
            std::cout << "Server     : http://" << srv_cfg.host << ":" << server.bound_port()
                      << " (model_id=" << srv_cfg.model_id
                      << ", unified_kv=" << (srv_cfg.unified_kv ? "ON" : "OFF")
                      << ", max_concurrent=" << srv_cfg.max_concurrent
                      << ", max_queue=" << srv_cfg.max_queue_size
                      << ", kv_slots=" << srv_cfg.kv_slots
                      << ", checkpoints=" << srv_cfg.kv_checkpoints
                      << ", kv_cache_dir=" << srv_cfg.kv_cache_dir
                      << ", spec_ngram=" << (srv_cfg.speculative_ngram ? ("ON(max=" + std::to_string(srv_cfg.draft_max) + ")") : "OFF")
                      << ", dyn_experts=" << (cfg.dynamic_expert_cache ? "ON" : "OFF")
                      << ", reasoning=" << (srv_cfg.reasoning_format == onion_gguf::ReasoningFormat::DeepSeek ? "deepseek" : "none")
                      << ", log_tokens=" << (srv_cfg.log_tokens ? "ON" : "OFF")
                      << ")\n"
                      << "Endpoints  : GET /health, GET /v1/models, GET /v1/cache/stats, POST /v1/cache/clear, POST /v1/chat/completions, POST /v1/completions\n"
                      << "Press Ctrl+C (SIGINT/SIGTERM) to stop.\n"
                      << std::flush;
            while (!g_shutdown_requested.load(std::memory_order_acquire) && server.is_running()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::cout << "\nShutting down onion-gguf server...\n";
            server.stop();
            return 0;
        }

        if (run_interactive_chat) {
            if (!samp_cfg.greedy && !opts.top_p_explicit) {
                samp_cfg.top_p = 0.9f;
            }
            std::cout << "Interactive Chat Mode (ChatTmpl=" << onion_gguf::chat_template_name(active_chat_tmpl)
                      << ", commands: /clear, /stats, /exit)\n" << std::flush;
            std::vector<onion_gguf::ChatMessage> history;
            if (!system_prompt.empty()) {
                history.push_back(onion_gguf::ChatMessage{"system", system_prompt});
            }
            std::vector<int32_t> cached_tokens;
            double last_tps = 0.0;
            int total_turns = 0;
            std::string user_line;

            while (true) {
                std::cout << "\n> " << std::flush;
                if (!std::getline(std::cin, user_line)) {
                    break;
                }
                if (user_line.empty()) {
                    continue;
                }
                if (user_line == "/exit" || user_line == "/quit") {
                    break;
                }
                if (user_line == "/clear") {
                    history.clear();
                    if (!system_prompt.empty()) {
                        history.push_back(onion_gguf::ChatMessage{"system", system_prompt});
                    }
                    pipeline.reset_kv_cache();
                    cached_tokens.clear();
                    std::cout << "[Context & KV cache cleared]\n" << std::flush;
                    continue;
                }
                if (user_line == "/stats") {
                    std::cout << "[Stats] turns=" << total_turns
                              << " | kv_cached=" << pipeline.kv_cached_token_count() << "/" << pipeline.ctx_size()
                              << " | last_decode=" << std::fixed << std::setprecision(2) << last_tps << " tok/s\n"
                              << std::flush;
                    continue;
                }

                history.push_back(onion_gguf::ChatMessage{"user", user_line});
                onion_gguf::JinjaRenderOptions jinja_opts;
                jinja_opts.add_generation_prompt = true;
                jinja_opts.enable_thinking = !opts.no_think;
                const std::string formatted = onion_gguf::resolve_and_format_chat_messages(
                    srv_cfg.chat_template,
                    srv_cfg.custom_chat_template,
                    tokenizer.chat_template(),
                    hp.arch,
                    history,
                    {},
                    "auto",
                    jinja_opts);
                std::vector<int32_t> prompt_ids;
                if (!tokenizer.empty()) {
                    prompt_ids = tokenizer.encode(formatted, /*allow_special=*/true);
                    if (prompt_ids.empty()) {
                        prompt_ids.push_back(tokenizer.bos_id() >= 0 ? tokenizer.bos_id() : 0);
                    }
                } else {
                    const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(hp.n_vocab));
                    for (unsigned char ch : formatted) {
                        prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
                    }
                    if (prompt_ids.empty()) prompt_ids.push_back(1);
                }

                if (prompt_ids.size() >= pipeline.ctx_size()) {
                    std::cout << "[Context full (" << prompt_ids.size() << "/" << pipeline.ctx_size()
                              << "); use /clear to reset]\n" << std::flush;
                    history.pop_back();
                    continue;
                }

                size_t lcp = 0;
                const size_t lim = std::min(cached_tokens.size(), prompt_ids.size());
                while (lcp < lim && cached_tokens[lcp] == prompt_ids[lcp]) {
                    ++lcp;
                }
                if (lcp >= prompt_ids.size() && !prompt_ids.empty()) {
                    lcp = prompt_ids.size() - 1;
                }
                size_t reused = std::min(lcp, pipeline.match_kv_prefix(prompt_ids));
                if (pipeline.has_recurrent_state() && reused < cached_tokens.size()) {
                    reused = 0;
                }
                if (reused > 0) {
                    pipeline.truncate_kv_cache(reused);
                } else {
                    pipeline.reset_kv_cache();
                }
                cached_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + static_cast<std::ptrdiff_t>(reused));

                std::vector<float> logits;
                onion_gguf::TelemetryReport rep;
                int32_t pos = static_cast<int32_t>(reused);
                const size_t new_prompt_toks = prompt_ids.size() - reused;
                const auto pre_t0 = std::chrono::steady_clock::now();

                const bool use_batch_pre =
                    pipeline.hybrid_prefill_threshold() > 0 &&
                    new_prompt_toks >= pipeline.hybrid_prefill_threshold() &&
                    pipeline.expert_total_count() > 0;
                if (use_batch_pre) {
                    const size_t chunk_sz = std::max<size_t>(1, pipeline.prefill_batch_size());
                    std::vector<std::vector<float>> batch_logits;
                    for (size_t i = reused; i < prompt_ids.size(); ) {
                        const size_t chunk = std::min(chunk_sz, prompt_ids.size() - i);
                        pipeline.run_token_batch(
                            std::span<const int32_t>(prompt_ids.data() + i, chunk),
                            pos, batch_logits, rep, /*only_last_logits=*/true);
                        pos += static_cast<int32_t>(chunk);
                        cached_tokens.insert(
                            cached_tokens.end(),
                            prompt_ids.begin() + static_cast<std::ptrdiff_t>(i),
                            prompt_ids.begin() + static_cast<std::ptrdiff_t>(i + chunk));
                        if (i + chunk == prompt_ids.size() && !batch_logits.empty()) {
                            logits = std::move(batch_logits.back());
                        }
                        i += chunk;
                    }
                } else {
                    for (size_t i = reused; i < prompt_ids.size(); ++i) {
                        pipeline.run_token_step(prompt_ids[i], pos++, logits, rep);
                        cached_tokens.push_back(prompt_ids[i]);
                    }
                }
                const double pre_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - pre_t0).count();

                onion_gguf::Sampler turn_sampler(samp_cfg);
                const size_t rp_window = samp_cfg.repeat_last_n > 0
                                             ? std::min(prompt_ids.size(), static_cast<size_t>(samp_cfg.repeat_last_n))
                                             : 0;
                for (size_t i = prompt_ids.size() - rp_window; i < prompt_ids.size(); ++i) {
                    turn_sampler.accept(prompt_ids[i]);
                }
                const bool use_gpu_greedy = turn_sampler.is_greedy() && pipeline.is_static_argmax_active();
                int32_t next_tok = turn_sampler.sample(logits);
                onion_gguf::AssistantStreamParser stream_parser(/*tools_active=*/false, cfg.verbose, srv_cfg.reasoning_format);
                stream_parser.set_initial_reasoning(std::string_view(formatted).ends_with("<think>"));
                bool in_reasoning = false;
                std::string assistant_reply;
                int gen_count = 0;
                const int gen_limit = std::min(n_predict, static_cast<int>(pipeline.ctx_size() - prompt_ids.size()));
                const auto dec_t0 = std::chrono::steady_clock::now();

                auto emit_chat_events = [&](const std::vector<onion_gguf::StreamDeltaEvent>& evs) {
                    for (const auto& ev : evs) {
                        if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::ReasoningContent) {
                            if (!in_reasoning) {
                                std::cout << "\033[2m[thinking] ";
                                in_reasoning = true;
                            }
                            std::cout << ev.text << std::flush;
                        } else if (ev.kind == onion_gguf::StreamDeltaEvent::Kind::Content) {
                            if (in_reasoning) {
                                std::cout << " [/thinking]\033[0m\n\n---\n\n";
                                in_reasoning = false;
                            } else if (stream_parser.consume_reasoning_closed()) {
                                std::cout << "\n\n---\n\n";
                            }
                            std::cout << ev.text << std::flush;
                            assistant_reply += ev.text;
                        }
                    }
                };

                for (int step = 0; step < gen_limit; ++step) {
                    if (!tokenizer.empty() && tokenizer.is_stop_token(next_tok)) {
                        break;
                    }
                    std::string piece;
                    if (tokenizer.empty()) {
                        piece = "<tok" + std::to_string(next_tok) + ">";
                    } else {
                        const std::string raw_piece = tokenizer.decode_token(next_tok, /*skip_special=*/false);
                        piece = (raw_piece == "<think>" || raw_piece == "</think>")
                                    ? raw_piece
                                    : tokenizer.decode_token(next_tok, /*skip_special=*/true);
                    }
                    emit_chat_events(stream_parser.feed(piece));
                    ++gen_count;

                    if (step + 1 < gen_limit && pos < static_cast<int32_t>(pipeline.ctx_size())) {
                        cached_tokens.push_back(next_tok);
                        if (use_gpu_greedy) {
                            next_tok = pipeline.run_static_decode_greedy(next_tok, pos++, &rep);
                            turn_sampler.accept(next_tok);
                        } else {
                            pipeline.run_token_step(next_tok, pos++, logits, rep);
                            next_tok = turn_sampler.sample(logits);
                        }
                    }
                }
                emit_chat_events(stream_parser.finish());
                if (in_reasoning) {
                    std::cout << " [/thinking]\033[0m";
                }
                const double dec_sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - dec_t0).count();
                last_tps = (gen_count > 0 && dec_sec > 0.0) ? (static_cast<double>(gen_count) / dec_sec) : 0.0;
                ++total_turns;
                history.push_back(onion_gguf::ChatMessage{"assistant", assistant_reply});

                std::cout << "\n[Turn " << total_turns << ": prompt=+" << new_prompt_toks
                          << " cached=" << reused << " (" << std::fixed << std::setprecision(1) << pre_ms << " ms)"
                          << " | gen=" << gen_count << " tok | " << std::setprecision(2) << last_tps << " tok/s]\n"
                          << std::flush;
            }
            return 0;
        }

        std::cout << "Prompt     : \"" << prompt << "\"\n\n";

        double sum_nvme = 0.0, sum_pcie = 0.0, sum_gpu = 0.0, sum_wall = 0.0;
        size_t sum_loaded = 0, sum_skipped = 0;
        size_t sum_vram_hits = 0, sum_ram_hits = 0, sum_disk_misses = 0;
        int steps_run = 0;
        onion_gguf::SpeculativeStats spec_stats;

        std::vector<float> logits;
        int32_t pos = 0;
        int32_t next_tok = 0;

        if (!tokenizer.empty()) {
            const bool use_chat = chat_flag || (!no_chat_flag && tokenizer.has_chat_template());
            const std::string effective_prompt =
                use_chat ? onion_gguf::format_chat_messages(
                               active_chat_tmpl,
                               {onion_gguf::ChatMessage{"user", prompt}},
                               {},
                               "auto",
                               true,
                               !opts.no_think)
                         : prompt;
            std::vector<int32_t> prompt_ids = tokenizer.encode(effective_prompt, true);
            if (prompt_ids.empty()) {
                prompt_ids.push_back(tokenizer.bos_id() >= 0 ? tokenizer.bos_id() : 0);
            }
            std::cout << "[Prefill " << prompt_ids.size() << " prompt tokens"
                      << (use_chat ? ", ChatML=ON" : "")
                      << (spec_decoder ? ", Speculative=ON" : "") << "]\n";
            if (spec_decoder) {
                onion_gguf::TelemetryReport pre_rep;
                spec_decoder->prefill(prompt_ids, logits, pre_rep);
                pos = static_cast<int32_t>(prompt_ids.size());
                sum_nvme += pre_rep.nvme_read_ms;
                sum_pcie += pre_rep.pcie_transfer_ms;
                sum_gpu  += pre_rep.gpu_compute_ms;
                sum_wall += pre_rep.wall_token_ms;
                sum_loaded  += pre_rep.experts_loaded;
                sum_skipped += pre_rep.experts_skipped;
                sum_vram_hits   += pre_rep.expert_vram_hits;
                sum_ram_hits    += pre_rep.expert_ram_hits;
                sum_disk_misses += pre_rep.expert_disk_misses;
                steps_run += static_cast<int>(prompt_ids.size());

                if (!pipeline.expert_map_loaded() && cfg.expert_profile_tokens > 0 &&
                    pipeline.expert_total_count() > 0 &&
                    (pipeline.expert_vram_count() > 0 || pipeline.expert_ram_count() > 0)) {
                    pipeline.promote_hot_experts();
                }

                next_tok = sampler.sample(logits);
                if (!use_chat) {
                    std::cout << prompt;
                }
                int generated = 0;
                bool stopped = false;
                if (generated < n_predict && !tokenizer.is_stop_token(next_tok)) {
                    std::cout << tokenizer.decode_token(next_tok, true) << std::flush;
                    ++generated;
                } else {
                    stopped = true;
                }

                while (!stopped && generated < n_predict && static_cast<size_t>(pos) + 1 < pipeline.ctx_size()) {
                    std::vector<int32_t> emitted;
                    onion_gguf::TelemetryReport rep;
                    spec_decoder->step_round(next_tok, pos, n_predict - generated, emitted, rep, spec_stats);
                    sum_nvme += rep.nvme_read_ms;
                    sum_pcie += rep.pcie_transfer_ms;
                    sum_gpu  += rep.gpu_compute_ms;
                    sum_wall += rep.wall_token_ms;
                    sum_loaded  += rep.experts_loaded;
                    sum_skipped += rep.experts_skipped;
                    sum_vram_hits   += rep.expert_vram_hits;
                    sum_ram_hits    += rep.expert_ram_hits;
                    sum_disk_misses += rep.expert_disk_misses;
                    steps_run += static_cast<int>(emitted.size());

                    for (int32_t tok : emitted) {
                        if (tokenizer.is_stop_token(tok) || generated >= n_predict) {
                            stopped = true;
                            break;
                        }
                        std::cout << tokenizer.decode_token(tok, true) << std::flush;
                        ++generated;
                    }
                    if (emitted.empty()) {
                        break;
                    }
                }
                if (!cfg.expert_map_save_path.empty() && pipeline.expert_total_count() > 0) {
                    pipeline.save_expert_map(cfg.expert_map_save_path);
                }
                std::cout << "\n";
            } else {
            const bool use_batch_prefill =
                pipeline.hybrid_prefill_threshold() > 0 &&
                prompt_ids.size() >= pipeline.hybrid_prefill_threshold() &&
                pipeline.expert_total_count() > 0;
            if (use_batch_prefill) {
                const size_t chunk_sz = std::max<size_t>(1, pipeline.prefill_batch_size());
                std::vector<std::vector<float>> batch_logits;
                const auto pre_t0 = std::chrono::steady_clock::now();
                size_t next_mark = 512;
                for (size_t i = 0; i < prompt_ids.size(); ) {
                    const size_t chunk = std::min(chunk_sz, prompt_ids.size() - i);
                    onion_gguf::TelemetryReport rep;
                    pipeline.run_token_batch(
                        std::span<const int32_t>(prompt_ids.data() + i, chunk),
                        pos, batch_logits, rep, /*only_last_logits=*/true);
                    pos += static_cast<int32_t>(chunk);
                    sum_nvme += rep.nvme_read_ms;
                    sum_pcie += rep.pcie_transfer_ms;
                    sum_gpu  += rep.gpu_compute_ms;
                    sum_wall += rep.wall_token_ms;
                    sum_loaded  += rep.experts_loaded;
                    sum_skipped += rep.experts_skipped;
                    sum_vram_hits   += rep.expert_vram_hits;
                    sum_ram_hits    += rep.expert_ram_hits;
                    sum_disk_misses += rep.expert_disk_misses;
                    steps_run += static_cast<int>(chunk);
                    if (i + chunk == prompt_ids.size() && !batch_logits.empty()) {
                        logits = std::move(batch_logits.back());
                    }
                    i += chunk;
                    if (cfg.verbose && i >= next_mark && i < prompt_ids.size()) {
                        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - pre_t0).count();
                        const double tps = sec > 0.0 ? static_cast<double>(i) / sec : 0.0;
                        std::cerr << "[Prefill] " << i << " / " << prompt_ids.size()
                                  << " tokens (" << std::fixed << std::setprecision(1) << tps << " tok/s)...\n" << std::flush;
                        while (next_mark <= i) next_mark += 512;
                    }
                }
            } else {
                for (size_t i = 0; i < prompt_ids.size(); ++i) {
                    onion_gguf::TelemetryReport rep;
                    pipeline.run_token_step(prompt_ids[i], pos++, logits, rep);
                    sum_nvme += rep.nvme_read_ms;
                    sum_pcie += rep.pcie_transfer_ms;
                    sum_gpu  += rep.gpu_compute_ms;
                    sum_wall += rep.wall_token_ms;
                    sum_loaded  += rep.experts_loaded;
                    sum_skipped += rep.experts_skipped;
                    sum_vram_hits   += rep.expert_vram_hits;
                    sum_ram_hits    += rep.expert_ram_hits;
                    sum_disk_misses += rep.expert_disk_misses;
                    ++steps_run;
                }
            }
            if (!pipeline.expert_map_loaded() && cfg.expert_profile_tokens > 0 &&
                pipeline.expert_total_count() > 0 &&
                (pipeline.expert_vram_count() > 0 || pipeline.expert_ram_count() > 0)) {
                pipeline.promote_hot_experts();
            }
            next_tok = sampler.sample(logits);
            const bool use_gpu_greedy = sampler.is_greedy() && pipeline.is_static_argmax_active();
            onion_gguf::PromptNgramIndex ngram_idx;
            if (srv_cfg.speculative_ngram) {
                ngram_idx.reset(prompt_ids);
            }
            onion_gguf::NgramSpecStats ngram_stats;
            std::deque<int32_t> pending_spec_tokens;
            if (!use_chat) {
                std::cout << prompt;
            }
            for (int step = 0; step < n_predict; ++step) {
                if (tokenizer.is_stop_token(next_tok)) {
                    break;
                }
                std::cout << tokenizer.decode_token(next_tok, true) << std::flush;
                if (step + 1 >= n_predict || static_cast<size_t>(pos) >= pipeline.ctx_size()) {
                    break;
                }
                onion_gguf::TelemetryReport rep;
                if (!pending_spec_tokens.empty()) {
                    if (srv_cfg.speculative_ngram) {
                        ngram_idx.append(next_tok);
                    }
                    next_tok = pending_spec_tokens.front();
                    pending_spec_tokens.pop_front();
                    ++steps_run;
                } else {
                    std::vector<int32_t> draft;
                    if (srv_cfg.speculative_ngram && srv_cfg.draft_max > 0) {
                        const size_t max_d = std::min<size_t>(
                            static_cast<size_t>(srv_cfg.draft_max),
                            static_cast<size_t>(n_predict - (step + 1)));
                        draft = ngram_idx.append_and_draft(next_tok, max_d);
                    }
                    if (!draft.empty()) {
                        std::vector<int32_t> emitted;
                        onion_gguf::verify_ngram_draft(
                            pipeline, sampler, next_tok, pos, draft, emitted, rep, &ngram_stats);
                        sum_nvme += rep.nvme_read_ms;
                        sum_pcie += rep.pcie_transfer_ms;
                        sum_gpu  += rep.gpu_compute_ms;
                        sum_wall += rep.wall_token_ms;
                        sum_loaded  += rep.experts_loaded;
                        sum_skipped += rep.experts_skipped;
                        sum_vram_hits   += rep.expert_vram_hits;
                        sum_ram_hits    += rep.expert_ram_hits;
                        sum_disk_misses += rep.expert_disk_misses;
                        ++steps_run;
                        if (!emitted.empty()) {
                            next_tok = emitted[0];
                            for (size_t k = 1; k < emitted.size(); ++k) {
                                pending_spec_tokens.push_back(emitted[k]);
                            }
                        }
                    } else {
                        if (use_gpu_greedy) {
                            next_tok = pipeline.run_static_decode_greedy(next_tok, pos++, &rep);
                            sampler.accept(next_tok);
                        } else {
                            pipeline.run_token_step(next_tok, pos++, logits, rep);
                        }
                        sum_nvme += rep.nvme_read_ms;
                        sum_pcie += rep.pcie_transfer_ms;
                        sum_gpu  += rep.gpu_compute_ms;
                        sum_wall += rep.wall_token_ms;
                        sum_loaded  += rep.experts_loaded;
                        sum_skipped += rep.experts_skipped;
                        sum_vram_hits   += rep.expert_vram_hits;
                        sum_ram_hits    += rep.expert_ram_hits;
                        sum_disk_misses += rep.expert_disk_misses;
                        ++steps_run;
                        if (!pipeline.expert_map_loaded() && cfg.expert_profile_tokens > 0 &&
                            pipeline.profiled_tokens() == cfg.expert_profile_tokens &&
                            pipeline.expert_total_count() > 0 &&
                            (pipeline.expert_vram_count() > 0 || pipeline.expert_ram_count() > 0)) {
                            pipeline.promote_hot_experts();
                        }
                        if (!use_gpu_greedy) {
                            next_tok = sampler.sample(logits);
                        }
                    }
                }
            }
            if (!cfg.expert_map_save_path.empty() && pipeline.expert_total_count() > 0) {
                pipeline.save_expert_map(cfg.expert_map_save_path);
            }
            std::cout << "\n";
            }
        } else {
            // Synthetic model without GGUF vocabulary
            int32_t cur_tok = static_cast<int32_t>(prompt.empty() ? 0 : static_cast<unsigned char>(prompt[0]) % std::max(1, hp.n_vocab));
            const bool use_gpu_greedy = sampler.is_greedy() && pipeline.is_static_argmax_active();
            for (int step = 0; step < n_predict; ++step) {
                onion_gguf::TelemetryReport rep;
                if (use_gpu_greedy) {
                    cur_tok = pipeline.run_static_decode_greedy(cur_tok, pos++, &rep);
                    sampler.accept(cur_tok);
                } else {
                    pipeline.run_token_step(cur_tok, pos++, logits, rep);
                    cur_tok = sampler.sample(logits);
                }
                sum_nvme += rep.nvme_read_ms;
                sum_pcie += rep.pcie_transfer_ms;
                sum_gpu  += rep.gpu_compute_ms;
                sum_wall += rep.wall_token_ms;
                sum_loaded  += rep.experts_loaded;
                sum_skipped += rep.experts_skipped;
                sum_vram_hits   += rep.expert_vram_hits;
                sum_ram_hits    += rep.expert_ram_hits;
                sum_disk_misses += rep.expert_disk_misses;
                ++steps_run;

                std::cout << std::fixed << std::setprecision(3)
                          << "  [Token " << step << " -> id=" << cur_tok << "]"
                          << " NVMe=" << rep.nvme_read_ms << "ms"
                          << " PCIe=" << rep.pcie_transfer_ms << "ms"
                          << " Compute=" << rep.gpu_compute_ms << "ms"
                          << " Wall=" << rep.wall_token_ms << "ms"
                          << " (" << rep.effective_tokens_per_sec << " tok/s)\n";
            }
        }

        if (benchmark && steps_run > 0) {
            const double avg_wall = sum_wall / steps_run;
            std::cout << "\n=== Benchmark Summary (" << steps_run << " token steps) ===\n"
                      << std::fixed << std::setprecision(3)
                      << "  Avg Disk Read   : " << (sum_nvme / steps_run) << " ms/tok\n"
                      << "  Avg PCIe DMA    : " << (sum_pcie / steps_run) << " ms/tok\n"
                      << "  Avg GPU Compute : " << (sum_gpu / steps_run) << " ms/tok\n"
                      << "  Avg Wall Time   : " << avg_wall << " ms/tok\n"
                      << "  Throughput      : " << (avg_wall > 0.0 ? 1000.0 / avg_wall : 0.0) << " tok/s\n";
            if (sum_loaded + sum_skipped > 0) {
                const double savings = (static_cast<double>(sum_skipped) /
                                        static_cast<double>(sum_loaded + sum_skipped)) * 100.0;
                std::cout << "  MoE I/O Savings : " << savings << "% (" << sum_loaded << " loaded, "
                          << sum_skipped << " skipped)\n";
                const size_t tier_total = sum_vram_hits + sum_ram_hits + sum_disk_misses;
                if (tier_total > 0) {
                    const double vp = 100.0 * static_cast<double>(sum_vram_hits) / static_cast<double>(tier_total);
                    const double rp = 100.0 * static_cast<double>(sum_ram_hits) / static_cast<double>(tier_total);
                    const double dp = 100.0 * static_cast<double>(sum_disk_misses) / static_cast<double>(tier_total);
                    std::cout << std::fixed << std::setprecision(1)
                              << "  Expert Tiers    : VRAM hits=" << sum_vram_hits << " (" << vp << "%)"
                              << " | RAM DMA hits=" << sum_ram_hits << " (" << rp << "%)"
                              << " | Disk I/O misses=" << sum_disk_misses << " (" << dp << "%)\n";
                    if (pipeline.calibrated_tokens() > 0) {
                        std::cout << "  Expert Profile  : calibrated on " << pipeline.calibrated_tokens()
                                  << " tokens -> VRAM hit rate " << vp << "%\n";
                    }
                }
            }
            if (spec_decoder && spec_stats.verification_passes > 0) {
                std::cout << std::fixed << std::setprecision(1)
                          << "  Speculative     : " << spec_stats.acceptance_rate_pct()
                          << "% acceptance (" << spec_stats.draft_tokens_accepted << "/"
                          << spec_stats.draft_tokens_proposed << " tokens, "
                          << std::setprecision(2) << spec_stats.avg_tokens_per_pass()
                          << " tok/pass, draft=" << spec_stats.draft_ms
                          << "ms, verify=" << spec_stats.verify_ms << "ms)\n";
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
