#include "gguf_stream/pipeline.hpp"

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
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

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  -m, --model <path>       Path to .gguf model file\n"
              << "  -p, --prompt <text>      Input prompt (default: \"Hello gguf-stream\")\n"
              << "  --vram-budget <MB>       Max VRAM budget in MiB (default: 3500)\n"
              << "  -n, --n-predict <N>      Number of token steps to run (default: 8)\n"
              << "  --gpu-device <idx>       GPU device index (default: 0)\n"
              << "  --cpu                    Force CPU backend\n"
              << "  --benchmark              Print detailed benchmark summary\n"
              << "  --synthetic-moe          Generate & benchmark a synthetic Qwen MoE GGUF\n"
              << "  --synthetic-dense        Generate & benchmark a synthetic dense GGUF\n"
              << "  -h, --help               Show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        gguf_stream::PipelineConfig cfg;
        std::string prompt = "Hello gguf-stream";
        int n_predict = 8;
        bool benchmark = false;
        bool synth_moe = false;
        bool synth_dense = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next_arg = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string("Missing value for ") + flag);
                }
                return argv[++i];
            };

            if (arg == "-m" || arg == "--model") {
                cfg.model_path = next_arg(arg.c_str());
            } else if (arg == "-p" || arg == "--prompt") {
                prompt = next_arg(arg.c_str());
            } else if (arg == "--vram-budget") {
                cfg.vram_budget_mb = std::stoull(next_arg("--vram-budget"));
            } else if (arg == "-n" || arg == "--n-predict") {
                n_predict = std::stoi(next_arg("-n"));
            } else if (arg == "--gpu-device") {
                cfg.gpu_device = std::stoi(next_arg("--gpu-device"));
            } else if (arg == "--cpu") {
                cfg.use_gpu = false;
            } else if (arg == "--benchmark") {
                benchmark = true;
            } else if (arg == "--synthetic-moe") {
                synth_moe = true;
            } else if (arg == "--synthetic-dense") {
                synth_dense = true;
            } else if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }

        TempFileGuard synth_guard;
        if (synth_moe || synth_dense) {
            cfg.model_path = synth_moe ? "/tmp/gguf_stream_cli_moe.gguf" : "/tmp/gguf_stream_cli_dense.gguf";
            synth_guard.path = cfg.model_path;
            synth_guard.active = true;
            generate_synthetic_model(cfg.model_path, synth_moe);
        }

        if (cfg.model_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }

        gguf_stream::DoubleBufferedPipeline pipeline(cfg);
        const auto& hp = pipeline.index().hparams();

        std::cout << "=== gguf-stream-cli ===\n"
                  << "Model      : " << cfg.model_path << "\n"
                  << "Arch       : " << hp.arch << " (layers=" << hp.n_layers
                  << ", embd=" << hp.n_embd << ", ff=" << hp.n_ff
                  << ", experts=" << hp.n_experts << ", top_k=" << hp.n_experts_used << ")\n"
                  << "Backend    : " << pipeline.backend_name() << "\n"
                  << "I/O Engine : " << (pipeline.is_io_uring_active() ? "io_uring" : "pread-fallback")
                  << " (O_DIRECT=" << (pipeline.is_direct_io() ? "ON" : "OFF") << ")\n"
                  << "Pinned     : " << pipeline.pinned_layers() << " / " << hp.n_layers << " layers in VRAM\n"
                  << "VRAM Usage : " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(pipeline.vram_usage_bytes()) / (1024.0 * 1024.0))
                  << " MiB / " << cfg.vram_budget_mb << " MiB budget\n"
                  << "Prompt     : \"" << prompt << "\"\n\n";

        double sum_nvme = 0.0, sum_pcie = 0.0, sum_gpu = 0.0, sum_wall = 0.0;
        size_t sum_loaded = 0, sum_skipped = 0;

        int32_t cur_tok = static_cast<int32_t>(prompt.empty() ? 0 : static_cast<unsigned char>(prompt[0]) % std::max(1, hp.n_vocab));
        std::vector<float> logits;

        for (int step = 0; step < n_predict; ++step) {
            gguf_stream::TelemetryReport rep;
            pipeline.run_token_step(cur_tok, step, logits, rep);

            const auto best_it = std::max_element(logits.begin(), logits.end());
            cur_tok = static_cast<int32_t>(std::distance(logits.begin(), best_it));

            sum_nvme += rep.nvme_read_ms;
            sum_pcie += rep.pcie_transfer_ms;
            sum_gpu  += rep.gpu_compute_ms;
            sum_wall += rep.wall_token_ms;
            sum_loaded  += rep.experts_loaded;
            sum_skipped += rep.experts_skipped;

            std::cout << std::fixed << std::setprecision(3)
                      << "  [Token " << step << " -> id=" << cur_tok << "]"
                      << " NVMe=" << rep.nvme_read_ms << "ms"
                      << " PCIe=" << rep.pcie_transfer_ms << "ms"
                      << " Compute=" << rep.gpu_compute_ms << "ms"
                      << " Wall=" << rep.wall_token_ms << "ms"
                      << " (" << rep.effective_tokens_per_sec << " tok/s)";
            if (rep.experts_loaded + rep.experts_skipped > 0) {
                std::cout << " MoE=" << rep.experts_loaded << "/" << (rep.experts_loaded + rep.experts_skipped)
                          << " (" << rep.moe_io_savings_pct << "% skipped)";
            }
            std::cout << "\n";
        }

        if (benchmark && n_predict > 0) {
            const double avg_wall = sum_wall / n_predict;
            std::cout << "\n=== Benchmark Summary (" << n_predict << " tokens) ===\n"
                      << std::fixed << std::setprecision(3)
                      << "  Avg NVMe Read   : " << (sum_nvme / n_predict) << " ms/tok\n"
                      << "  Avg PCIe DMA    : " << (sum_pcie / n_predict) << " ms/tok\n"
                      << "  Avg GPU Compute : " << (sum_gpu / n_predict) << " ms/tok\n"
                      << "  Avg Wall Time   : " << avg_wall << " ms/tok\n"
                      << "  Throughput      : " << (avg_wall > 0.0 ? 1000.0 / avg_wall : 0.0) << " tok/s\n";
            if (sum_loaded + sum_skipped > 0) {
                const double savings = (static_cast<double>(sum_skipped) /
                                        static_cast<double>(sum_loaded + sum_skipped)) * 100.0;
                std::cout << "  MoE I/O Savings : " << savings << "% (" << sum_loaded << " loaded, "
                          << sum_skipped << " skipped)\n";
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
