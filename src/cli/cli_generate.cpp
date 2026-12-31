#include "onion_gguf/cli/cli_options.hpp"
#include "onion_gguf/cli/cli_progress.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace onion_gguf {

int run_generate(DoubleBufferedPipeline& pipeline,
                 GgufTokenizer& tokenizer,
                 Sampler& sampler,
                 SpeculativeDecoder* spec_decoder,
                 ChatTemplateFamily active_chat_tmpl,
                 const CliOptions& opts) {
    const auto& cfg = opts.cfg;
    const auto& srv_cfg = opts.srv_cfg;
    const std::string& prompt = opts.prompt;
    const int n_predict = opts.n_predict;
    const bool chat_flag = opts.chat_flag;
    const bool no_chat_flag = opts.no_chat_flag;
    const bool benchmark = opts.benchmark;
    const auto& hp = pipeline.index().hparams();

        std::cout << "Prompt     : \"" << prompt << "\"\n\n";

        double sum_nvme = 0.0, sum_pcie = 0.0, sum_gpu = 0.0, sum_wall = 0.0;
        size_t sum_loaded = 0, sum_skipped = 0;
        size_t sum_vram_hits = 0, sum_ram_hits = 0, sum_disk_misses = 0;
        int steps_run = 0;
        onion_gguf::SpeculativeStats spec_stats;

        std::vector<float> logits;
        int32_t pos = 0;
        int32_t next_tok = 0;
        double bench_pp_ms = 0.0;
        size_t bench_pp_tokens = 0;
        double bench_tg_ms = 0.0;
        size_t bench_tg_tokens = 0;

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
            const auto bench_pf0 = std::chrono::steady_clock::now();
            CliPrefillSpinner prefill_spinner("Prefill", opts.quiet || cfg.verbose);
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
            const auto bench_pf1 = std::chrono::steady_clock::now();
            prefill_spinner.stop();
            bench_pp_ms = std::chrono::duration<double, std::milli>(bench_pf1 - bench_pf0).count();
            bench_pp_tokens = prompt_ids.size();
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
            const auto bench_dc0 = std::chrono::steady_clock::now();
            size_t bench_gen = 0;
            for (int step = 0; step < n_predict; ++step) {
                if (tokenizer.is_stop_token(next_tok)) {
                    break;
                }
                std::cout << tokenizer.decode_token(next_tok, true) << std::flush;
                ++bench_gen;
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
            const auto bench_dc1 = std::chrono::steady_clock::now();
            bench_tg_ms = std::chrono::duration<double, std::milli>(bench_dc1 - bench_dc0).count();
            bench_tg_tokens = bench_gen;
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

        if (benchmark && bench_pp_tokens > 0) {
            const double pp = bench_pp_ms > 0.0 ? (1000.0 * static_cast<double>(bench_pp_tokens) / bench_pp_ms) : 0.0;
            const double tg = bench_tg_ms > 0.0 ? (1000.0 * static_cast<double>(bench_tg_tokens) / bench_tg_ms) : 0.0;
            std::cout << "[Bench] pp_tokens=" << bench_pp_tokens
                      << " pp_ms=" << std::fixed << std::setprecision(2) << bench_pp_ms
                      << " pp_tok_s=" << std::setprecision(2) << pp
                      << " tg_tokens=" << bench_tg_tokens
                      << " tg_ms=" << std::setprecision(2) << bench_tg_ms
                      << " tg_tok_s=" << std::setprecision(2) << tg << "\n";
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

}

}  // namespace onion_gguf
