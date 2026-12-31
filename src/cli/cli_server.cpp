#include "onion_gguf/cli/cli_options.hpp"
#include "onion_gguf/vision/mmproj_loader.hpp"
#include "onion_gguf/vision/vision_encoder.hpp"

#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
#include <thread>

namespace onion_gguf {

int run_server(DoubleBufferedPipeline& pipeline, const GgufTokenizer& tokenizer, CliOptions& opts) {
    auto& srv_cfg = opts.srv_cfg;
    const auto& cfg = opts.cfg;
    const bool log_tokens_explicit = opts.log_tokens_explicit;
    const bool log_tokens_val = opts.log_tokens_val;

            srv_cfg.log_tokens = log_tokens_explicit ? log_tokens_val : srv_cfg.verbose;
            srv_cfg.model_id = std::filesystem::path(cfg.model_path).filename().string();
            g_shutdown_requested.store(false, std::memory_order_release);
            std::signal(SIGINT, handle_signal);
            std::signal(SIGTERM, handle_signal);

            std::unique_ptr<onion_gguf::VisionEncoder> vision;
            if (!cfg.mmproj_path.empty()) {
                auto mmproj = onion_gguf::MmprojModel::load(cfg.mmproj_path);
                vision = std::make_unique<onion_gguf::VisionEncoder>(
                    std::move(mmproj), pipeline.n_threads(), pipeline.cpu_threadpool());
            }

            onion_gguf::HttpServer server(srv_cfg, pipeline, tokenizer, vision.get());
            server.start();
            std::cout << "Server     : http://" << srv_cfg.host << ":" << server.bound_port()
                      << " (model_id=" << srv_cfg.model_id
                      << ", mmproj=" << (vision ? "ON" : "OFF")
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

}  // namespace onion_gguf
