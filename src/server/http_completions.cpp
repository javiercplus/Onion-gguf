#include "onion_gguf/server/http_server.hpp"

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace onion_gguf {

using namespace detail;

void HttpServer::handle_completions(int fd, const HttpRequest& req, uint64_t req_id) {
    JsonValue root;
    try {
        root = JsonParser(req.body).parse();
    } catch (const std::exception& ex) {
        send_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!root.is_object()) {
        send_error(fd, 400, "Bad Request", "Request body must be a JSON object");
        return;
    }
    const auto& obj = root.as_object();
    auto p_it = obj.find("prompt");
    if (p_it == obj.end() || !p_it->second.is_string()) {
        send_error(fd, 400, "Bad Request", "Missing string 'prompt' field");
        return;
    }
    const std::string& raw_prompt = p_it->second.as_string();

    SamplingConfig samp_cfg;
    int max_tokens = 4096;
    bool stream = false;
    std::vector<std::string> stop_seqs;

    if (auto it = obj.find("max_tokens"); it != obj.end() && it->second.is_number()) {
        max_tokens = std::max(1, it->second.as_int(4096));
    }
    if (auto it = obj.find("max_completion_tokens"); it != obj.end() && it->second.is_number()) {
        max_tokens = std::max(1, it->second.as_int(4096));
    }
    if (auto it = obj.find("temperature"); it != obj.end() && it->second.is_number()) {
        samp_cfg.temp = static_cast<float>(it->second.as_number(0.7));
        if (samp_cfg.temp <= 0.0f) samp_cfg.greedy = true;
    }
    if (auto it = obj.find("top_k"); it != obj.end() && it->second.is_number()) {
        samp_cfg.top_k = std::max(1, it->second.as_int(40));
    }
    if (auto it = obj.find("top_p"); it != obj.end() && it->second.is_number()) {
        samp_cfg.top_p = static_cast<float>(it->second.as_number(0.95));
    }
    if (auto it = obj.find("min_p"); it != obj.end() && it->second.is_number()) {
        samp_cfg.min_p = static_cast<float>(it->second.as_number(0.05));
    }
    if (auto it = obj.find("repeat_penalty"); it != obj.end() && it->second.is_number()) {
        samp_cfg.repeat_penalty = static_cast<float>(it->second.as_number(1.1));
    }
    if (auto it = obj.find("repeat_last_n"); it != obj.end() && it->second.is_number()) {
        samp_cfg.repeat_last_n = std::max(0, it->second.as_int(64));
    }
    if (auto it = obj.find("seed"); it != obj.end() && it->second.is_number()) {
        samp_cfg.seed = static_cast<uint64_t>(std::max(0.0, it->second.as_number(42.0)));
    }
    if (auto it = obj.find("stream"); it != obj.end() && it->second.is_bool()) {
        stream = it->second.as_bool(false);
    }
    if (auto it = obj.find("stop"); it != obj.end()) {
        if (it->second.is_string() && !it->second.as_string().empty()) {
            stop_seqs.push_back(it->second.as_string());
        } else if (it->second.is_array()) {
            for (const auto& s : it->second.as_array()) {
                if (s.is_string() && !s.as_string().empty()) stop_seqs.push_back(s.as_string());
            }
        }
    }

    std::vector<int32_t> prompt_ids;
    if (!tokenizer_.empty()) {
        prompt_ids = tokenizer_.encode(raw_prompt, true);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(tokenizer_.bos_id() >= 0 ? tokenizer_.bos_id() : 0);
        }
    } else {
        const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
        for (unsigned char ch : raw_prompt) {
            prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
        }
        if (prompt_ids.empty()) prompt_ids.push_back(1);
    }

    if (prompt_ids.size() >= pipeline_.ctx_size()) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds model context window");
        return;
    }

    const int remaining_ctx = static_cast<int>(pipeline_.ctx_size() - prompt_ids.size());
    const int gen_limit = std::min(max_tokens, remaining_ctx);
    const std::string cmpl_id = next_completion_id();
    const int64_t created_ts = unix_timestamp_now();

    std::lock_guard<std::mutex> lock(inference_mtx_);
    size_t cached_prefix = prepare_prefix_cache(prompt_ids);
    const size_t eval_tokens = prompt_ids.size() - cached_prefix;
    std::cout << "Prefix Cache: reused " << cached_prefix << "/" << prompt_ids.size()
              << " prompt tokens (prefilled " << eval_tokens << " tokens)\n" << std::flush;
    size_t pin_target_pos = 0;

    const auto req_t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[HTTP] id=" << req_id << " " << req.method << " " << req.path
                  << " | stream=" << (stream ? "true" : "false")
                  << " | prompt_tokens=" << prompt_ids.size()
                  << " | cached=" << cached_prefix
                  << " | tools=0"
                  << " | user_preview=\"" << make_user_preview(raw_prompt, 80) << "\"\n" << std::flush;
    }

    bool client_alive = true;
    if (stream) {
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n" +
            cors_headers() +
            "Connection: close\r\n\r\n";
        client_alive = send_all(fd, sse_hdr);
    }

    std::vector<float> logits;
    TelemetryReport rep;
    int32_t pos = static_cast<int32_t>(cached_prefix);
    const auto prefill_t0 = std::chrono::steady_clock::now();
    size_t prefilled_so_far = 0;
    size_t next_progress_mark = 512;

    const bool use_batch_prefill =
        pipeline_.hybrid_prefill_threshold() > 0 &&
        eval_tokens >= pipeline_.hybrid_prefill_threshold() &&
        pipeline_.expert_total_count() > 0;

    if (use_batch_prefill) {
        const size_t prefill_chunk = std::max<size_t>(1, pipeline_.prefill_batch_size());
        std::vector<std::vector<float>> batch_logits;
        size_t i = cached_prefix;
        while (i < prompt_ids.size() && client_alive) {
            if (!running_.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
                client_alive = false;
                if (cfg_.verbose) {
                    std::cerr << "[Abort] client disconnected during prefill; preserved "
                              << cached_prompt_tokens_.size() << " cached tokens\n" << std::flush;
                }
                break;
            }
            size_t chunk = std::min(prefill_chunk, prompt_ids.size() - i);
            if (pin_target_pos > i && pin_target_pos < i + chunk) {
                chunk = pin_target_pos - i;
            }
            pipeline_.run_token_batch(
                std::span<const int32_t>(prompt_ids.data() + i, chunk),
                pos,
                batch_logits,
                rep,
                /*only_last_logits=*/true);
            pos += static_cast<int32_t>(chunk);
            if (cfg_.prefix_cache) {
                cached_prompt_tokens_.insert(
                    cached_prompt_tokens_.end(),
                    prompt_ids.begin() + static_cast<std::ptrdiff_t>(i),
                    prompt_ids.begin() + static_cast<std::ptrdiff_t>(i + chunk));
            }
            if (i + chunk == prompt_ids.size() && !batch_logits.empty()) {
                logits = std::move(batch_logits.back());
            }
            i += chunk;
            prefilled_so_far += chunk;
            if (cfg_.kv_checkpoints > 0 &&
                (context_checkpoints_.empty() || i >= context_checkpoints_.back().pos + cfg_.kv_checkpoints)) {
                record_context_checkpoint(i);
            }
            if (cfg_.verbose && prefilled_so_far >= next_progress_mark && prefilled_so_far < eval_tokens) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_t0).count();
                const double tps = sec > 0.0 ? static_cast<double>(prefilled_so_far) / sec : 0.0;
                std::cerr << "[Prefill] " << prefilled_so_far << " / " << eval_tokens
                          << " tokens (" << std::fixed << std::setprecision(1) << tps << " tok/s)...\n" << std::flush;
                while (next_progress_mark <= prefilled_so_far) {
                    next_progress_mark += 512;
                }
            }
        }
    } else {
        for (size_t i = cached_prefix; i < prompt_ids.size() && client_alive; ++i) {
            if (!running_.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
                client_alive = false;
                if (cfg_.verbose) {
                    std::cerr << "[Abort] client disconnected during prefill; preserved "
                              << cached_prompt_tokens_.size() << " cached tokens\n" << std::flush;
                }
                break;
            }
            pipeline_.run_token_step(prompt_ids[i], pos++, logits, rep);
            if (cfg_.prefix_cache) {
                cached_prompt_tokens_.push_back(prompt_ids[i]);
            }
            ++prefilled_so_far;
            if (cfg_.kv_checkpoints > 0 && ((i + 1) % cfg_.kv_checkpoints == 0)) {
                record_context_checkpoint(i + 1);
            }
            if (cfg_.verbose && prefilled_so_far >= next_progress_mark && prefilled_so_far < eval_tokens) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_t0).count();
                const double tps = sec > 0.0 ? static_cast<double>(prefilled_so_far) / sec : 0.0;
                std::cerr << "[Prefill] " << prefilled_so_far << " / " << eval_tokens
                          << " tokens (" << std::fixed << std::setprecision(1) << tps << " tok/s)...\n" << std::flush;
                next_progress_mark += 512;
            }
        }
    }

    const auto ttft_t1 = std::chrono::steady_clock::now();
    const double ttft_ms = std::chrono::duration<double, std::milli>(ttft_t1 - req_t0).count();

    Sampler sampler(samp_cfg);
    const bool use_gpu_greedy = sampler.is_greedy() && pipeline_.is_static_argmax_active();
    const bool use_ngram_spec = cfg_.speculative_ngram && cfg_.draft_max > 0;
    PromptNgramIndex ngram_idx;
    if (use_ngram_spec) {
        ngram_idx.reset(prompt_ids);
    }
    NgramSpecStats ngram_stats;
    std::deque<int32_t> pending_spec_tokens;
    int32_t next_tok = client_alive ? sampler.sample(logits) : 0;
    std::string generated_text;
    std::string finish_reason = "length";
    int completion_tokens = 0;
    const auto decode_t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < gen_limit && client_alive; ++step) {
        if (!running_.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
            client_alive = false;
            if (cfg_.verbose) {
                std::cerr << "[Abort] client disconnected during decode; preserved "
                          << cached_prompt_tokens_.size() << " cached tokens\n" << std::flush;
            }
            break;
        }
        if (!tokenizer_.empty() && tokenizer_.is_stop_token(next_tok)) {
            finish_reason = "stop";
            break;
        }
        const std::string piece = !tokenizer_.empty()
                                      ? tokenizer_.decode_token(next_tok, true)
                                      : ("<tok" + std::to_string(next_tok) + ">");
        generated_text += piece;
        ++completion_tokens;

        bool hit_stop_seq = false;
        for (const auto& s : stop_seqs) {
            const size_t found = generated_text.find(s);
            if (found != std::string::npos) {
                generated_text.resize(found);
                finish_reason = "stop";
                hit_stop_seq = true;
                break;
            }
        }
        if (hit_stop_seq) break;

        if (stream && !piece.empty()) {
            const std::string chunk =
                "data: {\"id\":\"" + cmpl_id +
                "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":\"" + json_escape(cfg_.model_id) +
                "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(piece) +
                "\",\"finish_reason\":null}]}\n\n";
            client_alive = send_all(fd, chunk);
            if (!client_alive) break;
        }
        if (step + 1 < gen_limit && pos < static_cast<int32_t>(pipeline_.ctx_size())) {
            if (!pending_spec_tokens.empty()) {
                if (use_ngram_spec) {
                    ngram_idx.append(next_tok);
                }
                next_tok = pending_spec_tokens.front();
                pending_spec_tokens.pop_front();
            } else {
                std::vector<int32_t> draft;
                if (use_ngram_spec) {
                    const size_t max_d = std::min<size_t>(
                        static_cast<size_t>(cfg_.draft_max),
                        static_cast<size_t>(gen_limit - (step + 1)));
                    draft = ngram_idx.append_and_draft(next_tok, max_d);
                }
                if (!draft.empty()) {
                    std::vector<int32_t> emitted;
                    const int accepted = verify_ngram_draft(
                        pipeline_, sampler, next_tok, pos, draft, emitted, rep, &ngram_stats);
                    if (cfg_.prefix_cache) {
                        cached_prompt_tokens_.push_back(next_tok);
                        for (int k = 0; k < accepted; ++k) {
                            cached_prompt_tokens_.push_back(draft[static_cast<size_t>(k)]);
                        }
                    }
                    if (!emitted.empty()) {
                        next_tok = emitted[0];
                        for (size_t k = 1; k < emitted.size(); ++k) {
                            pending_spec_tokens.push_back(emitted[k]);
                        }
                    }
                } else {
                    if (use_ngram_spec) {
                        ++ngram_stats.fallback_steps;
                    }
                    if (cfg_.prefix_cache) {
                        cached_prompt_tokens_.push_back(next_tok);
                    }
                    if (use_gpu_greedy) {
                        next_tok = pipeline_.run_static_decode_greedy(next_tok, pos++, &rep);
                        sampler.accept(next_tok);
                    } else {
                        pipeline_.run_token_step(next_tok, pos++, logits, rep);
                        next_tok = sampler.sample(logits);
                    }
                }
            }
        }
    }

    auto log_turn_done = [&]() {
        if (!cfg_.verbose) return;
        const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_t0).count();
        const double dec_tps = (completion_tokens > 0 && dec_sec > 0.0)
                                   ? static_cast<double>(completion_tokens) / dec_sec
                                   : 0.0;
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[Done] id=" << req_id
                  << " | prompt_tokens=" << prompt_ids.size()
                  << " | cached_tokens=" << cached_prefix
                  << " | completion_tokens=" << completion_tokens
                  << " | TTFT=" << std::fixed << std::setprecision(1) << ttft_ms << " ms"
                  << " | decode=" << std::fixed << std::setprecision(2) << dec_tps << " tok/s";
        if (use_ngram_spec) {
            std::cerr << " | SpecNgram=" << ngram_stats.accepted << "/" << ngram_stats.proposed
                      << " (" << std::fixed << std::setprecision(1) << ngram_stats.acceptance_rate_pct() << "%)";
        }
        std::cerr << "\n" << std::flush;
    };

    const double pred_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - decode_t0).count();
    const std::string timings_json = format_timings_json(
        eval_tokens, ttft_ms, completion_tokens, pred_ms, cached_prefix);

    if (stream) {
        if (client_alive) {
            const int prompt_tokens = static_cast<int>(prompt_ids.size());
            const int total_tokens = prompt_tokens + completion_tokens;
            const std::string fin =
                "data: {\"id\":\"" + cmpl_id +
                "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":\"" + json_escape(cfg_.model_id) +
                "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" +
                finish_reason + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
                ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                ",\"total_tokens\":" + std::to_string(total_tokens) +
                "},\"timings\":" + timings_json + "}\n\ndata: [DONE]\n\n";
            send_all(fd, fin);
        }
        log_turn_done();
        return;
    }
    log_turn_done();

    const int prompt_tokens = static_cast<int>(prompt_ids.size());
    const int total_tokens = prompt_tokens + completion_tokens;
    const std::string json =
        "{\"id\":\"" + cmpl_id +
        "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
        ",\"model\":\"" + json_escape(cfg_.model_id) +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(generated_text) +
        "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(total_tokens) +
        "},\"timings\":" + timings_json + "}";
    send_json_response(fd, 200, "OK", json);
}

}  // namespace onion_gguf
