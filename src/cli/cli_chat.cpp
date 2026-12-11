#include "onion_gguf/cli/cli_options.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace onion_gguf {

int run_interactive_chat(DoubleBufferedPipeline& pipeline,
                         const GgufTokenizer& tokenizer,
                         SamplingConfig samp_cfg,
                         ChatTemplateFamily active_chat_tmpl,
                         const CliOptions& opts) {
    const auto& cfg = opts.cfg;
    const auto& srv_cfg = opts.srv_cfg;
    const int n_predict = opts.n_predict;
    const auto& hp = pipeline.index().hparams();
    const std::string& system_prompt = opts.system_prompt;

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

}  // namespace onion_gguf
