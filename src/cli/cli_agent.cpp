#include "onion_gguf/cli/cli_options.hpp"
#include "onion_gguf/tools/mcp_client.hpp"
#include "onion_gguf/tools/tool_call_parser.hpp"
#include "onion_gguf/tools/tool_registry.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace onion_gguf {

namespace {

std::string default_agent_system_prompt() {
    return "You are an autonomous coding agent operating inside a workspace. "
           "Use the available tools to inspect files, search the code, edit code and run commands. "
           "Call tools when you need information or need to make changes. "
           "When the task is fully complete, reply with a final answer and no tool calls.";
}

bool prompt_approval(const std::string& tool_name, const std::string& args, bool& always) {
    std::cout << "\n[approve] " << tool_name << "  " << (args.size() > 200 ? args.substr(0, 200) + "..." : args)
              << "\n          execute? [y/N/a(lways)] " << std::flush;
    std::string ans;
    if (!std::getline(std::cin, ans)) return false;
    if (ans == "a" || ans == "always" || ans == "A") {
        always = true;
        return true;
    }
    return ans == "y" || ans == "Y" || ans == "yes";
}

std::string decode_piece(const GgufTokenizer& tokenizer, int32_t id) {
    if (tokenizer.empty()) {
        return "<tok" + std::to_string(id) + ">";
    }
    const std::string raw = tokenizer.decode_token(id, /*skip_special=*/false);
    if (raw == "<think>" || raw == "</think>" || raw == "<tool_call>" || raw == "</tool_call>") {
        return raw;
    }
    return tokenizer.decode_token(id, /*skip_special=*/true);
}

}  // namespace

int run_agent(DoubleBufferedPipeline& pipeline,
              const GgufTokenizer& tokenizer,
              SamplingConfig samp_cfg,
              ChatTemplateFamily active_chat_tmpl,
              const CliOptions& opts) {
    const auto& cfg = opts.cfg;
    const auto& srv_cfg = opts.srv_cfg;
    const auto& hp = pipeline.index().hparams();
    const int n_predict = opts.n_predict;

    ToolRegistry registry;
    register_builtin_tools(registry, opts.workspace, opts.tool_timeout_ms);
    if (!opts.mcp_config.empty()) {
        std::string err;
        const size_t n = load_mcp_servers(opts.mcp_config, registry, &err);
        if (n > 0) {
            std::cout << "[mcp] attached " << n << " server(s)\n";
        } else if (!err.empty()) {
            std::cerr << "[mcp] " << err << "\n";
        }
    }
    const std::vector<ToolFunctionDef> tool_defs = registry.definitions();
    const std::vector<std::string> allowed_tools = registry.names();

    std::cout << "Agent Mode (ChatTmpl=" << chat_template_name(active_chat_tmpl)
              << ", workspace=" << opts.workspace << ", tools=" << allowed_tools.size()
              << ", max_steps=" << opts.max_agent_steps
              << (opts.auto_approve ? ", auto-approve" : ", approval required")
              << ")\n[agent tools] ";
    for (size_t i = 0; i < allowed_tools.size(); ++i) {
        std::cout << (i ? ", " : "") << allowed_tools[i];
    }
    std::cout << "\n" << std::flush;

    if (!samp_cfg.greedy && !opts.top_p_explicit) {
        samp_cfg.top_p = 0.9f;
    }

    std::vector<ChatMessage> history;
    history.push_back(ChatMessage{"system", opts.system_prompt.empty() ? default_agent_system_prompt()
                                                                      : opts.system_prompt});
    std::vector<int32_t> cached_tokens;
    bool always_approve = opts.auto_approve;
    int total_steps = 0;

    auto generate = [&](std::vector<ToolCall>& out_calls) -> std::string {
        out_calls.clear();
        JinjaRenderOptions jinja_opts;
        jinja_opts.add_generation_prompt = true;
        jinja_opts.enable_thinking = !opts.no_think;
        const std::string formatted = resolve_and_format_chat_messages(
            srv_cfg.chat_template, srv_cfg.custom_chat_template, tokenizer.chat_template(), hp.arch,
            history, tool_defs, "auto", jinja_opts);

        std::vector<int32_t> prompt_ids;
        if (!tokenizer.empty()) {
            prompt_ids = tokenizer.encode(formatted, /*allow_special=*/true);
            if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.bos_id() >= 0 ? tokenizer.bos_id() : 0);
        } else {
            const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(hp.n_vocab));
            for (unsigned char ch : formatted) prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
            if (prompt_ids.empty()) prompt_ids.push_back(1);
        }
        if (prompt_ids.size() >= pipeline.ctx_size()) {
            std::cout << "[context full (" << prompt_ids.size() << "/" << pipeline.ctx_size()
                      << "); clearing KV]\n";
            return {};
        }

        size_t lcp = 0;
        const size_t lim = std::min(cached_tokens.size(), prompt_ids.size());
        while (lcp < lim && cached_tokens[lcp] == prompt_ids[lcp]) ++lcp;
        if (lcp >= prompt_ids.size() && !prompt_ids.empty()) lcp = prompt_ids.size() - 1;
        size_t reused = std::min(lcp, pipeline.match_kv_prefix(prompt_ids));
        if (pipeline.has_recurrent_state() && reused < cached_tokens.size()) reused = 0;
        if (reused > 0) pipeline.truncate_kv_cache(reused);
        else pipeline.reset_kv_cache();
        cached_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + static_cast<std::ptrdiff_t>(reused));

        std::vector<float> logits;
        TelemetryReport rep;
        int32_t pos = static_cast<int32_t>(reused);
        const size_t new_prompt_toks = prompt_ids.size() - reused;
        const bool use_batch_pre = pipeline.hybrid_prefill_threshold() > 0 &&
                                   new_prompt_toks >= pipeline.hybrid_prefill_threshold() &&
                                   pipeline.expert_total_count() > 0;
        if (use_batch_pre) {
            const size_t chunk_sz = std::max<size_t>(1, pipeline.prefill_batch_size());
            for (size_t i = reused; i < prompt_ids.size();) {
                const size_t chunk = std::min(chunk_sz, prompt_ids.size() - i);
                std::vector<std::vector<float>> batch_logits;
                pipeline.run_token_batch(std::span<const int32_t>(prompt_ids.data() + i, chunk), pos,
                                         batch_logits, rep, /*only_last_logits=*/true);
                pos += static_cast<int32_t>(chunk);
                cached_tokens.insert(cached_tokens.end(), prompt_ids.begin() + static_cast<std::ptrdiff_t>(i),
                                     prompt_ids.begin() + static_cast<std::ptrdiff_t>(i + chunk));
                if (i + chunk == prompt_ids.size() && !batch_logits.empty()) logits = std::move(batch_logits.back());
                i += chunk;
            }
        } else {
            for (size_t i = reused; i < prompt_ids.size(); ++i) {
                pipeline.run_token_step(prompt_ids[i], pos++, logits, rep);
                cached_tokens.push_back(prompt_ids[i]);
            }
        }

        Sampler turn_sampler(samp_cfg);
        const size_t rp_window = samp_cfg.repeat_last_n > 0
                                     ? std::min(prompt_ids.size(), static_cast<size_t>(samp_cfg.repeat_last_n))
                                     : 0;
        for (size_t i = prompt_ids.size() - rp_window; i < prompt_ids.size(); ++i) turn_sampler.accept(prompt_ids[i]);
        const bool use_gpu_greedy = turn_sampler.is_greedy() && pipeline.is_static_argmax_active();
        int32_t next_tok = turn_sampler.sample(logits);

        AssistantStreamParser parser(allowed_tools, cfg.verbose, srv_cfg.reasoning_format);
        parser.set_initial_reasoning(std::string_view(formatted).ends_with("<think>"));
        bool in_reasoning = false;
        std::string assistant_reply;
        int gen_count = 0;
        const int gen_limit = std::min(n_predict, static_cast<int>(pipeline.ctx_size() - prompt_ids.size()));

        auto emit = [&](const std::vector<StreamDeltaEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.kind == StreamDeltaEvent::Kind::ReasoningContent) {
                    if (!in_reasoning) {
                        std::cout << "\033[2m[thinking] ";
                        in_reasoning = true;
                    }
                    std::cout << ev.text << std::flush;
                } else if (ev.kind == StreamDeltaEvent::Kind::Content) {
                    if (in_reasoning) {
                        std::cout << " [/thinking]\033[0m\n\n";
                        in_reasoning = false;
                    }
                    std::cout << ev.text << std::flush;
                    assistant_reply += ev.text;
                } else if (ev.kind == StreamDeltaEvent::Kind::ToolCall) {
                    std::cout << "\n\033[36m[tool_call] " << ev.tool_call.name << "(" << ev.tool_call.arguments
                              << ")\033[0m\n" << std::flush;
                    out_calls.push_back(ev.tool_call);
                }
            }
        };

        for (int step = 0; step < gen_limit; ++step) {
            if (!tokenizer.empty() && tokenizer.is_stop_token(next_tok)) break;
            emit(parser.feed(decode_piece(tokenizer, next_tok)));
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
        emit(parser.finish());
        if (in_reasoning) std::cout << " [/thinking]\033[0m";
        std::cout << "\n[step: prompt=+" << new_prompt_toks << " cached=" << reused << " | gen=" << gen_count
                  << " tok]\n" << std::flush;
        return assistant_reply;
    };

    auto run_task = [&](const std::string& user_input) {
        history.push_back(ChatMessage{"user", user_input});
        for (int step = 0; step < opts.max_agent_steps; ++step) {
            std::vector<ToolCall> calls;
            std::string reply = generate(calls);
            ChatMessage assistant;
            assistant.role = "assistant";
            assistant.content = reply;
            assistant.tool_calls = calls;
            history.push_back(std::move(assistant));
            ++total_steps;

            if (calls.empty()) {
                std::cout << "\n[final answer after " << (step + 1) << " step(s)]\n" << std::flush;
                return;
            }
            for (const auto& call : calls) {
                bool run = true;
                if (registry.is_side_effect(call.name) && !always_approve) {
                    run = prompt_approval(call.name, call.arguments, always_approve);
                }
                std::string obs;
                if (!run) {
                    obs = "User denied execution of this tool call.";
                } else {
                    const ToolResult r = registry.call(call.name, call.arguments);
                    obs = r.content;
                }
                std::cout << "\033[2m[tool result " << call.name << "]: "
                          << (obs.size() > 300 ? obs.substr(0, 300) + "..." : obs) << "\033[0m\n" << std::flush;
                ChatMessage tool_msg;
                tool_msg.role = "tool";
                tool_msg.content = obs;
                tool_msg.tool_call_id = call.id;
                tool_msg.name = call.name;
                history.push_back(std::move(tool_msg));
            }
        }
        std::cout << "\n[max-agent-steps (" << opts.max_agent_steps << ") reached; stopping]\n" << std::flush;
    };

    std::string pending = opts.prompt_explicit ? opts.prompt : std::string();
    const bool interactive = opts.interactive_flag || !opts.prompt_explicit;
    while (true) {
        std::string user_line;
        if (!pending.empty()) {
            user_line.swap(pending);
            std::cout << "\n> " << user_line << "\n" << std::flush;
        } else {
            std::cout << "\n> " << std::flush;
            if (!std::getline(std::cin, user_line)) break;
            if (user_line == "/exit" || user_line == "/quit") break;
            if (user_line == "/clear") {
                history.resize(1);
                pipeline.reset_kv_cache();
                cached_tokens.clear();
                std::cout << "[context & KV cache cleared]\n";
                continue;
            }
            if (user_line.empty()) continue;
        }
        run_task(user_line);
        if (!interactive) break;
    }
    return 0;
}

}  // namespace onion_gguf
