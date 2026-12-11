#include "onion_gguf/chat/chat_template.hpp"

#include "chat_template_internal.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

namespace {

void replace_all_str(std::string& s, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool find_tag_block(std::string_view text,
                    std::string_view open_a,
                    std::string_view open_b,
                    std::string_view close_a,
                    std::string_view close_b,
                    size_t& out_start,
                    size_t& out_body_start,
                    size_t& out_body_end,
                    size_t& out_end) {
    size_t p1 = text.find(open_a);
    size_t p2 = text.find(open_b);
    size_t p = std::min(p1, p2);
    if (p == std::string_view::npos) return false;
    size_t open_len = (p == p1) ? open_a.size() : open_b.size();

    size_t c1 = text.find(close_a, p + open_len);
    size_t c2 = text.find(close_b, p + open_len);
    size_t c = std::min(c1, c2);
    if (c == std::string_view::npos) return false;
    size_t close_len = (c == c1) ? close_a.size() : close_b.size();

    out_start = p;
    out_body_start = p + open_len;
    out_body_end = c;
    out_end = c + close_len;
    return true;
}

}  // namespace

std::string render_custom_chat_template(
    std::string_view tmpl,
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools,
    std::string_view tool_choice,
    bool add_generation_prompt) {
    const std::string tools_block = build_tools_system_block(tools, tool_choice);
    std::string system_prompt = "You are a helpful assistant.";
    for (const auto& m : messages) {
        if (m.role == "system" && !m.content.empty()) {
            system_prompt = m.content;
            break;
        }
    }

    std::string rendered(tmpl);

    // Process {% if tools %}...{% endif %} blocks
    for (;;) {
        size_t s = 0, bs = 0, be = 0, e = 0;
        if (!find_tag_block(rendered, "{% if tools %}", "{%- if tools -%}",
                            "{% endif %}", "{%- endif -%}", s, bs, be, e)) {
            break;
        }
        std::string inner = tools_block.empty() ? std::string{} : rendered.substr(bs, be - bs);
        rendered.replace(s, e - s, inner);
    }

    // Process {% for message in messages %}...{% endfor %} blocks
    bool had_messages_loop = false;
    for (;;) {
        size_t s = 0, bs = 0, be = 0, e = 0;
        if (!find_tag_block(rendered, "{% for message in messages %}", "{%- for message in messages -%}",
                            "{% endfor %}", "{%- endfor -%}", s, bs, be, e)) {
            break;
        }
        had_messages_loop = true;
        const std::string body_tmpl = rendered.substr(bs, be - bs);
        std::string expanded;
        for (const auto& m : messages) {
            std::string item = body_tmpl;
            std::string role = m.role;
            std::string content = m.content;
            if (m.role == "tool") {
                role = "user";
                content = format_tool_response_content(m);
            } else if (m.role == "assistant") {
                content = format_assistant_content(m, /*qwen_xml=*/true);
            }
            replace_all_str(item, "{{ message.role }}", role);
            replace_all_str(item, "{{message.role}}", role);
            replace_all_str(item, "{{ message.content }}", content);
            replace_all_str(item, "{{message.content}}", content);
            expanded += item;
        }
        rendered.replace(s, e - s, expanded);
    }

    const bool had_messages_var =
        (rendered.find("{{ messages }}") != std::string::npos ||
         rendered.find("{{messages}}") != std::string::npos);

    replace_all_str(rendered, "{{ system_prompt }}", system_prompt);
    replace_all_str(rendered, "{{system_prompt}}", system_prompt);
    replace_all_str(rendered, "{{ tools }}", tools_block);
    replace_all_str(rendered, "{{tools}}", tools_block);

    if (had_messages_var) {
        const std::string chatml_msgs = format_chat_messages(
            ChatTemplateFamily::ChatML, messages, tools, tool_choice, add_generation_prompt);
        replace_all_str(rendered, "{{ messages }}", chatml_msgs);
        replace_all_str(rendered, "{{messages}}", chatml_msgs);
    } else if (!had_messages_loop) {
        if (!rendered.empty() && rendered.back() != '\n') {
            rendered.push_back('\n');
        }
        rendered += format_chat_messages(
            ChatTemplateFamily::ChatML, messages, tools, tool_choice, add_generation_prompt);
    }

    return rendered;
}

}  // namespace onion_gguf
