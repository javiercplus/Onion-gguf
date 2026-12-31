#pragma once

#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/runtime/sampler.hpp"
#include "onion_gguf/runtime/speculative.hpp"
#include "onion_gguf/server/http_server.hpp"

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace onion_gguf {

extern std::atomic<bool> g_shutdown_requested;

void handle_signal(int /*sig*/);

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

struct CliOptions {
    bool vram_budget_explicit = false;
    std::string chat_template_file;
    std::string mmproj_tier = "on-demand";
    std::vector<std::string> image_paths;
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
    bool quiet = false;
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
    // Agentic mode (--agent / tool calling / MCP)
    bool agent_flag = false;
    bool auto_approve = false;
    std::string mcp_config;
    std::string workspace = ".";
    int max_agent_steps = 12;
    int tool_timeout_ms = 30000;
};

std::optional<CliOptions> parse_cli_args(int argc, char** argv);
bool apply_config_file(CliOptions& opts, const std::string& path, std::string* err = nullptr);
void apply_auto_hardware_defaults(CliOptions& opts);
void print_usage(const char* argv0);
void generate_synthetic_model(const std::string& path, bool moe);

int run_server(DoubleBufferedPipeline& pipeline, const GgufTokenizer& tokenizer, CliOptions& opts);
int run_interactive_chat(DoubleBufferedPipeline& pipeline,
                         const GgufTokenizer& tokenizer,
                         SamplingConfig samp_cfg,
                         ChatTemplateFamily active_chat_tmpl,
                         const CliOptions& opts);
int run_agent(DoubleBufferedPipeline& pipeline,
              const GgufTokenizer& tokenizer,
              SamplingConfig samp_cfg,
              ChatTemplateFamily active_chat_tmpl,
              const CliOptions& opts);
int run_generate(DoubleBufferedPipeline& pipeline,
                 GgufTokenizer& tokenizer,
                 Sampler& sampler,
                 SpeculativeDecoder* spec_decoder,
                 ChatTemplateFamily active_chat_tmpl,
                 const CliOptions& opts);

}  // namespace onion_gguf
