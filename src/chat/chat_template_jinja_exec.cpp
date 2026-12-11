#include "onion_gguf/chat/chat_template.hpp"

#include "chat_template_internal.hpp"
#include "chat_template_jinja.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

bool exec_jinja_block(const std::vector<JTok>& toks,
                      size_t& idx,
                      JinjaEval& ev,
                      std::string& out,
                      bool stop_on_branch,
                      std::string* stop_tag,
                      std::string* err) {
    while (idx < toks.size()) {
        const JTok& tk = toks[idx];
        if (tk.type == JTok::Lit) {
            out += tk.text;
            ++idx;
        } else if (tk.type == JTok::Var) {
            JVal v;
            if (!ev.eval_expr(tk.text, v)) return false;
            out += v.to_str();
            ++idx;
        } else {
            std::string_view st = tk.text;
            if (stop_on_branch &&
                (st.starts_with("elif ") || st == "else" || st == "endif" || st == "endfor")) {
                if (stop_tag) *stop_tag = std::string(st);
                return true;
            }
            if (st.starts_with("if ")) {
                ++idx;
                bool matched = false;
                JVal cond;
                if (!ev.eval_expr(st.substr(3), cond)) return false;
                matched = cond.truthy();

                std::string branch_tag;
                if (matched) {
                    if (!exec_jinja_block(toks, idx, ev, out, true, &branch_tag, err)) return false;
                } else {
                    std::string dummy;
                    if (!exec_jinja_block(toks, idx, ev, dummy, true, &branch_tag, err)) return false;
                }
                while (branch_tag != "endif") {
                    if (idx >= toks.size()) {
                        if (err) *err = "unclosed {% if %}";
                        return false;
                    }
                    ++idx;
                    if (branch_tag.starts_with("elif ")) {
                        bool take = false;
                        if (!matched) {
                            JVal c2;
                            if (!ev.eval_expr(std::string_view(branch_tag).substr(5), c2)) return false;
                            take = c2.truthy();
                            if (take) matched = true;
                        }
                        if (take) {
                            if (!exec_jinja_block(toks, idx, ev, out, true, &branch_tag, err)) return false;
                        } else {
                            std::string dummy;
                            if (!exec_jinja_block(toks, idx, ev, dummy, true, &branch_tag, err)) return false;
                        }
                    } else if (branch_tag == "else") {
                        if (!matched) {
                            matched = true;
                            if (!exec_jinja_block(toks, idx, ev, out, true, &branch_tag, err)) return false;
                        } else {
                            std::string dummy;
                            if (!exec_jinja_block(toks, idx, ev, dummy, true, &branch_tag, err)) return false;
                        }
                    } else {
                        if (err) *err = "unexpected tag in {% if %}: " + branch_tag;
                        return false;
                    }
                }
                ++idx;  // consume endif
            } else if (st.starts_with("for ")) {
                size_t in_pos = st.find(" in ");
                if (in_pos == std::string_view::npos) {
                    if (err) *err = "malformed {% for %}";
                    return false;
                }
                std::string var_name(st.substr(4, in_pos - 4));
                while (!var_name.empty() && std::isspace(static_cast<unsigned char>(var_name.back()))) var_name.pop_back();
                JVal iter;
                if (!ev.eval_expr(st.substr(in_pos + 4), iter)) return false;
                ++idx;
                const size_t body_start = idx;
                std::string dummy;
                std::string end_tag;
                if (!exec_jinja_block(toks, idx, ev, dummy, true, &end_tag, err) || end_tag != "endfor") {
                    if (err) *err = "unclosed {% for %}";
                    return false;
                }
                const size_t after_endfor = idx + 1;

                auto run_item = [&](const JVal& item, size_t i, size_t len) -> bool {
                    auto prev_var = ev.vars.find(var_name);
                    bool had_prev = (prev_var != ev.vars.end());
                    JVal saved = had_prev ? prev_var->second : JVal::make_none();
                    ev.vars[var_name] = item;
                    JVal lv;
                    lv.kind = JKind::LoopObj;
                    lv.loop_idx = i;
                    lv.loop_len = len;
                    ev.vars["loop"] = lv;
                    size_t loop_idx = body_start;
                    std::string tag;
                    bool ok = exec_jinja_block(toks, loop_idx, ev, out, true, &tag, err);
                    if (had_prev) ev.vars[var_name] = saved;
                    else ev.vars.erase(var_name);
                    return ok;
                };

                if (iter.kind == JKind::MessagesList && iter.msgs) {
                    for (size_t i = 0; i < iter.msgs->size(); ++i) {
                        JVal item;
                        item.kind = JKind::MsgObj;
                        item.msg = &(*iter.msgs)[i];
                        if (!run_item(item, i, iter.msgs->size())) return false;
                    }
                } else if (iter.kind == JKind::ToolsList && iter.tools) {
                    for (size_t i = 0; i < iter.tools->size(); ++i) {
                        JVal item;
                        item.kind = JKind::ToolObj;
                        item.tool = &(*iter.tools)[i];
                        if (!run_item(item, i, iter.tools->size())) return false;
                    }
                } else if (iter.kind == JKind::ToolCallsList && iter.tcs) {
                    for (size_t i = 0; i < iter.tcs->size(); ++i) {
                        JVal item;
                        item.kind = JKind::ToolCallObj;
                        item.tc = &(*iter.tcs)[i];
                        if (!run_item(item, i, iter.tcs->size())) return false;
                    }
                }
                idx = after_endfor;
            } else if (st.starts_with("set ")) {
                size_t eq = st.find('=');
                if (eq == std::string_view::npos) {
                    if (err) *err = "malformed {% set %}";
                    return false;
                }
                std::string name(st.substr(4, eq - 4));
                while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back()))) name.pop_back();
                JVal val;
                if (!ev.eval_expr(st.substr(eq + 1), val)) return false;
                ev.vars[name] = val;
                ++idx;
            } else {
                if (err) *err = "unsupported Jinja tag: " + std::string(st);
                return false;
            }
        }
    }
    return true;
}
bool render_jinja_chat_template(
    std::string_view tmpl,
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools,
    std::string_view tool_choice,
    const JinjaRenderOptions& opts,
    std::string& out_prompt,
    std::string* out_error) {
    out_prompt.clear();
    std::vector<JTok> toks;
    if (!tokenize_jinja(tmpl, toks, out_error)) {
        return false;
    }

    JinjaEval ev;
    ev.err = out_error;
    ev.vars["bos_token"] = JVal::make_str(opts.bos_token);
    ev.vars["eos_token"] = JVal::make_str(opts.eos_token);
    ev.vars["add_generation_prompt"] = JVal::make_bool(opts.add_generation_prompt);

    std::string sys_prompt = "You are a helpful assistant.";
    for (const auto& m : messages) {
        if (m.role == "system" && !m.content.empty()) {
            sys_prompt = m.content;
            break;
        }
    }
    ev.vars["system_prompt"] = JVal::make_str(sys_prompt);

    JVal msgs_val;
    msgs_val.kind = JKind::MessagesList;
    msgs_val.msgs = &messages;
    ev.vars["messages"] = msgs_val;

    if (!tools.empty() && tool_choice != "none") {
        JVal tools_val;
        tools_val.kind = JKind::ToolsList;
        tools_val.tools = &tools;
        ev.vars["tools"] = tools_val;
    } else {
        ev.vars["tools"] = JVal::make_none();
    }

    size_t idx = 0;
    return exec_jinja_block(toks, idx, ev, out_prompt, false, nullptr, out_error);
}

std::string resolve_and_format_chat_messages(
    ChatTemplateFamily explicit_family,
    std::string_view custom_template,
    std::string_view gguf_template,
    std::string_view arch,
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools,
    std::string_view tool_choice,
    const JinjaRenderOptions& opts,
    std::string* out_fallback_warning) {
    // Tier 1: Explicit external template file
    if (!custom_template.empty()) {
        std::string rendered;
        if (render_jinja_chat_template(custom_template, messages, tools, tool_choice, opts, rendered)) {
            return rendered;
        }
        return render_custom_chat_template(
            custom_template, messages, tools, tool_choice, opts.add_generation_prompt);
    }

    // Tier 2: Embedded GGUF tokenizer.chat_template when in Auto mode
    if (explicit_family == ChatTemplateFamily::Auto && !gguf_template.empty()) {
        std::string rendered;
        std::string err;
        if (render_jinja_chat_template(gguf_template, messages, tools, tool_choice, opts, rendered, &err)) {
            return rendered;
        }
        if (out_fallback_warning) {
            *out_fallback_warning =
                "GGUF embedded tokenizer.chat_template fallback to builtin (" + err + ")";
        }
    }

    // Tier 3: Builtin native family formatter with full tool-calling support
    const ChatTemplateFamily family =
        (explicit_family == ChatTemplateFamily::Auto)
            ? detect_chat_template(gguf_template, arch)
            : explicit_family;
    return format_chat_messages(family, messages, tools, tool_choice, opts.add_generation_prompt, opts.enable_thinking);
}

}  // namespace onion_gguf
