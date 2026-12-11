#include "onion_gguf/cli/cli_options.hpp"

#include "ggml-cpp.h"
#include "ggml.h"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

using namespace onion_gguf;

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
        bool serve_mode = opts.serve_mode;
        const bool clear_cache_flag = opts.clear_cache_flag;
        const bool clear_cache_only = opts.clear_cache_only;
        const bool synth_moe = opts.synth_moe;
        const bool synth_dense = opts.synth_dense;
        const bool chat_flag = opts.chat_flag;
        const bool interactive_flag = opts.interactive_flag;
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
            return run_server(pipeline, tokenizer, opts);
        }
        if (opts.agent_flag) {
            return onion_gguf::run_agent(pipeline, tokenizer, samp_cfg, active_chat_tmpl, opts);
        }
        if (run_interactive_chat) {
            return onion_gguf::run_interactive_chat(pipeline, tokenizer, samp_cfg, active_chat_tmpl, opts);
        }
        return run_generate(pipeline, tokenizer, sampler, spec_decoder.get(), active_chat_tmpl, opts);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
