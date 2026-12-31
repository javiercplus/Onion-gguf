#include "onion_gguf/server/http_server.hpp"

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onion_gguf {

using namespace detail;

void HttpServer::handle_chat_completions(int fd, const HttpRequest& req, uint64_t req_id) {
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
    ChatCompletionRequest creq;
    std::string parse_err;
    if (!parse_chat_request(root, creq, parse_err)) {
        send_error(fd, 400, "Bad Request", parse_err);
        return;
    }

    const auto& messages = creq.messages;
    const auto& tools = creq.tools;
    const bool tools_active = creq.tools_active;
    const auto& allowed_tool_names = creq.allowed_tool_names;
    const auto& formatted_prompt = creq.formatted_prompt;
    const auto& prompt_ids = creq.prompt_ids;
    const auto& stop_seqs = creq.stop_seqs;
    const bool stream = creq.stream;
    SamplingConfig samp_cfg = creq.samp_cfg;

    if (prompt_ids.size() >= pipeline_.ctx_size()) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds model context window");
        return;
    }

    const int remaining_ctx = static_cast<int>(pipeline_.ctx_size() - prompt_ids.size());
    const int gen_limit = std::min(creq.max_tokens, remaining_ctx);
    const std::string cmpl_id = next_completion_id();
    const int64_t created_ts = unix_timestamp_now();

    std::lock_guard<std::mutex> lock(inference_mtx_);
    const size_t static_prefix_len = compute_static_prefix_len(creq);

    size_t cached_prefix = prepare_prefix_cache(prompt_ids);
    const size_t eval_tokens = prompt_ids.size() - cached_prefix;
    std::cout << "Prefix Cache: reused " << cached_prefix << "/" << prompt_ids.size()
              << " prompt tokens (prefilled " << eval_tokens << " tokens)\n" << std::flush;

    // Determine whether we should anchor pinned_slot_ (Slot 0) when crossing static_prefix_len.
    // Prioritize tool-bearing prompts (Zed agent main loop) and never overwrite a tool-bearing
    // Pinned Slot #0 with auxiliary tool-less requests (title generation / simple chat).
    size_t pin_target_pos = 0;
    if (cfg_.prefix_cache && static_prefix_len >= 16 && cached_prefix < static_prefix_len) {
        const bool already_pinned =
            pinned_slot_.tokens.size() == static_prefix_len &&
            pinned_has_tools_ == tools_active &&
            std::equal(pinned_slot_.tokens.begin(), pinned_slot_.tokens.end(), prompt_ids.begin());
        if (!already_pinned) {
            bool should_pin = false;
            if (pinned_slot_.tokens.empty()) {
                should_pin = true;
            } else if (!pinned_has_tools_) {
                should_pin = tools_active ||
                             (static_prefix_len >= 2048 && pinned_slot_.tokens.size() < 2048);
            } else {
                should_pin = tools_active;
            }
            if (should_pin) {
                pin_target_pos = static_prefix_len;
            }
        }
    }

    std::string last_user_msg;
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role == "user" && !it->content.empty()) {
            last_user_msg = it->content;
            break;
        }
    }
    const std::string user_preview = make_user_preview(last_user_msg, 80);

    const auto req_t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[HTTP] id=" << req_id << " " << req.method << " " << req.path
                  << " | stream=" << (stream ? "true" : "false")
                  << " | prompt_tokens=" << prompt_ids.size()
                  << " | cached=" << cached_prefix
                  << " | tools=" << tools.size()
                  << " | user_preview=\"" << user_preview << "\"\n" << std::flush;
    }

    auto emit_sse_chunk = [&](std::string_view delta_json,
                              const char* finish_reason,
                              const std::string* usage_json = nullptr) -> bool {
        std::string payload = "data: {\"id\":\"" + cmpl_id +
                              "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                              std::to_string(created_ts) + ",\"model\":\"" +
                              json_escape(cfg_.model_id) + "\",\"choices\":[{\"index\":0,\"delta\":" +
                              std::string(delta_json) + ",\"finish_reason\":";
        if (finish_reason != nullptr) {
            payload += "\"";
            payload += finish_reason;
            payload += "\"";
        } else {
            payload += "null";
        }
        payload += "}]";
        if (usage_json != nullptr) {
            payload += ",\"usage\":";
            payload += *usage_json;
        }
        payload += "}\n\n";
        return send_all(fd, payload);
    };

    bool client_alive = true;
    if (stream) {
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n" +
            cors_headers() +
            "Connection: close\r\n\r\n";
        client_alive = send_all(fd, sse_hdr) && emit_sse_chunk("{\"role\":\"assistant\"}", nullptr);
    }

    std::vector<float> logits;
    TelemetryReport rep;
    int32_t pos = static_cast<int32_t>(cached_prefix);
    client_alive = run_prefill(fd, creq, cached_prefix, pin_target_pos, tools_active, pos, logits, rep);

    if (cfg_.verbose && client_alive && !logits.empty()) {
        size_t non_finite = 0;
        std::array<std::pair<float, int32_t>, 5> top5{};
        for (auto& p : top5) p = {-1e30f, -1};
        for (size_t i = 0; i < logits.size(); ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) {
                ++non_finite;
                continue;
            }
            if (v > top5[4].first) {
                top5[4] = {v, static_cast<int32_t>(i)};
                for (int j = 4; j > 0 && top5[j].first > top5[j - 1].first; --j) {
                    std::swap(top5[j], top5[j - 1]);
                }
            }
        }
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[Prefill Top-5] non_finite=" << non_finite;
        for (int r = 0; r < 5 && top5[r].second >= 0; ++r) {
            const std::string piece = !tokenizer_.empty() ? tokenizer_.decode({top5[r].second}) : "";
            std::cerr << " | #" << (r + 1) << " id=" << top5[r].second
                      << " logit=" << top5[r].first << " text=\"" << piece << "\"";
        }
        std::cerr << "\n" << std::flush;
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
    const bool prompt_starts_think = std::string_view(formatted_prompt).ends_with("<think>");
    AssistantStreamParser stream_parser(allowed_tool_names, cfg_.verbose, cfg_.reasoning_format);
    stream_parser.set_initial_reasoning(prompt_starts_think);
    const auto decode_t0 = std::chrono::steady_clock::now();

    enum class LogState { None, Think, Out };
    LogState log_state = LogState::None;
    auto close_log_line = [&]() {
        if (log_state == LogState::Think) {
            std::cerr << "\033[0m\n" << std::flush;
        } else if (log_state == LogState::Out) {
            std::cerr << "\n" << std::flush;
        }
        log_state = LogState::None;
    };

    auto log_stream_events = [&](const std::vector<StreamDeltaEvent>& evs) {
        if (!cfg_.log_tokens || evs.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lck(log_mtx_);
        for (const auto& ev : evs) {
            switch (ev.kind) {
                case StreamDeltaEvent::Kind::ReasoningContent:
                    if (log_state != LogState::Think) {
                        close_log_line();
                        std::cerr << "\033[90m[AI Think id=" << req_id << "] ";
                        log_state = LogState::Think;
                    }
                    std::cerr << ev.text << std::flush;
                    break;
                case StreamDeltaEvent::Kind::Content:
                    if (log_state != LogState::Out) {
                        close_log_line();
                        std::cerr << "[AI Out id=" << req_id << "] ";
                        log_state = LogState::Out;
                    }
                    std::cerr << ev.text << std::flush;
                    break;
                case StreamDeltaEvent::Kind::ToolCall:
                    close_log_line();
                    std::cerr << "\033[36m[AI Tool id=" << req_id << "] "
                              << ev.tool_call.name << "(" << ev.tool_call.arguments << ")\033[0m\n"
                              << std::flush;
                    break;
            }
        }
    };

    auto emit_stream_events = [&](const std::vector<StreamDeltaEvent>& evs) -> bool {
        log_stream_events(evs);
        for (const auto& ev : evs) {
            std::string delta_json;
            switch (ev.kind) {
                case StreamDeltaEvent::Kind::Content:
                    delta_json = "{\"content\":\"" + json_escape(ev.text) + "\"}";
                    break;
                case StreamDeltaEvent::Kind::ReasoningContent:
                    delta_json = "{\"reasoning_content\":\"" + json_escape(ev.text) + "\"}";
                    break;
                case StreamDeltaEvent::Kind::ToolCall:
                    delta_json = "{\"tool_calls\":[{\"index\":" + std::to_string(ev.tool_index) +
                                 ",\"id\":\"" + json_escape(ev.tool_call.id) +
                                 "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                 json_escape(ev.tool_call.name) + "\",\"arguments\":\"" +
                                 json_escape(ev.tool_call.arguments) + "\"}}]}";
                    break;
            }
            if (!emit_sse_chunk(delta_json, nullptr)) {
                return false;
            }
        }
        return true;
    };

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

        const std::string piece = decode_chat_piece(tokenizer_, next_tok);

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
        if (hit_stop_seq) {
            break;
        }

        if (!piece.empty()) {
            if (stream) {
                client_alive = emit_stream_events(stream_parser.feed(piece));
                if (!client_alive) {
                    break;
                }
            } else if (cfg_.log_tokens) {
                log_stream_events(stream_parser.feed(piece));
            }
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
        if (cfg_.log_tokens) {
            std::lock_guard<std::mutex> lck(log_mtx_);
            close_log_line();
        }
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

    if (stream) {
        if (client_alive) {
            client_alive = emit_stream_events(stream_parser.finish());
            if (stream_parser.has_tool_calls()) {
                finish_reason = "tool_calls";
            }
            const double pred_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - decode_t0).count();
            const std::string timings_json = format_timings_json(
                eval_tokens, ttft_ms, completion_tokens, pred_ms, cached_prefix);
            const int prompt_tokens = static_cast<int>(prompt_ids.size());
            const int total_tokens = prompt_tokens + completion_tokens;
            const std::string usage_json =
                "{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
                ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                ",\"total_tokens\":" + std::to_string(total_tokens) +
                "},\"timings\":" + timings_json;
            if (client_alive && emit_sse_chunk("{}", finish_reason.c_str(), &usage_json)) {
                send_all(fd, "data: [DONE]\n\n");
            }
        }
        log_turn_done();
        return;
    }

    if (!stream && cfg_.log_tokens) {
        log_stream_events(stream_parser.finish());
    }
    AssistantStreamParser non_stream_parser(allowed_tool_names, cfg_.verbose, cfg_.reasoning_format);
    non_stream_parser.set_initial_reasoning(prompt_starts_think);
    const ParsedAssistantOutput parsed = parse_assistant_output_stream(generated_text, non_stream_parser, cfg_.reasoning_format);
    if (!parsed.tool_calls.empty()) {
        finish_reason = "tool_calls";
    }
    log_turn_done();

    std::string message_json = "{\"role\":\"assistant\"";
    if (!parsed.tool_calls.empty() && parsed.content.empty()) {
        message_json += ",\"content\":null";
    } else {
        message_json += ",\"content\":\"" + json_escape(parsed.content) + "\"";
    }
    if (parsed.has_reasoning) {
        message_json += ",\"reasoning_content\":\"" + json_escape(parsed.reasoning_content) + "\"";
    }
    if (!parsed.tool_calls.empty()) {
        message_json += ",\"tool_calls\":" + format_tool_calls_json(parsed.tool_calls);
    }
    message_json += "}";

    const double pred_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - decode_t0).count();
    const std::string timings_json = format_timings_json(
        eval_tokens, ttft_ms, completion_tokens, pred_ms, cached_prefix);
    const int prompt_tokens = static_cast<int>(prompt_ids.size());
    const int total_tokens = prompt_tokens + completion_tokens;
    const std::string json =
        "{\"id\":\"" + cmpl_id +
        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts) +
        ",\"model\":\"" + json_escape(cfg_.model_id) +
        "\",\"choices\":[{\"index\":0,\"message\":" + message_json +
        ",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(total_tokens) +
        "},\"timings\":" + timings_json + "}";
    send_json_response(fd, 200, "OK", json);

}

}  // namespace onion_gguf
