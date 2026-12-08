#include "onion_gguf/chat_template.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace onion_gguf {

namespace {

std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string build_tools_system_block(const std::vector<ToolFunctionDef>& tools,
                                     std::string_view tool_choice) {
    if (tools.empty() || tool_choice == "none") {
        return {};
    }
    std::string out =
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n";
    for (const auto& t : tools) {
        out += "{\"type\":\"function\",\"function\":{\"name\":\"";
        out += json_escape_str(t.name);
        out += "\"";
        if (!t.description.empty()) {
            out += ",\"description\":\"";
            out += json_escape_str(t.description);
            out += "\"";
        }
        out += ",\"parameters\":";
        out += t.parameters_json.empty() ? "{}" : t.parameters_json;
        out += "}}\n";
    }
    out +=
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>\n\n"
        "Tools are optional. For normal conversation, explanations, or writing code snippets directly in chat, "
        "respond directly in plain text or Markdown without calling any tool. "
        "Only emit <tool_call> when an external tool from <tools> is strictly required and matches one of the declared function names.";

    if (tool_choice == "required") {
        out += "\n\nYou MUST call at least one tool in your response using <tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>.";
    } else if (!tool_choice.empty() && tool_choice != "auto") {
        out += "\n\nYou MUST call the function \"";
        out += tool_choice;
        out += "\" using <tool_call>{\"name\":\"";
        out += tool_choice;
        out += "\",\"arguments\":{...}}</tool_call>.";
    }
    return out;
}

// Extracts top-level JSON object key/value pairs for Qwen XML <parameter=k>v</parameter> serialization.
// Returns false if `json` is not a valid flat/nested JSON object.
bool try_split_json_object_params(std::string_view json,
                                  std::vector<std::pair<std::string, std::string>>& out_params) {
    out_params.clear();
    size_t p = 0;
    auto skip_ws = [&]() {
        while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    };
    auto parse_str = [&](std::string& out) -> bool {
        if (p >= json.size() || json[p] != '"') return false;
        ++p;
        out.clear();
        while (p < json.size()) {
            const char c = json[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= json.size()) return false;
                const char e = json[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    };

    skip_ws();
    if (p >= json.size() || json[p] != '{') return false;
    ++p;
    skip_ws();
    if (p < json.size() && json[p] == '}') {
        ++p;
        skip_ws();
        return p == json.size();
    }
    while (p < json.size()) {
        skip_ws();
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (p >= json.size() || json[p] != ':') return false;
        ++p;
        skip_ws();
        if (p >= json.size()) return false;
        std::string val;
        if (json[p] == '"') {
            if (!parse_str(val)) return false;
        } else {
            const size_t val_start = p;
            int depth = 0;
            bool in_str = false;
            bool esc = false;
            while (p < json.size()) {
                const char c = json[p];
                if (esc) {
                    esc = false;
                } else if (in_str) {
                    if (c == '\\') esc = true;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{' || c == '[') ++depth;
                    else if (c == '}' || c == ']') {
                        if (depth == 0) break;
                        --depth;
                    } else if (c == ',' && depth == 0) {
                        break;
                    }
                }
                ++p;
            }
            val = std::string(json.substr(val_start, p - val_start));
            while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) {
                val.pop_back();
            }
            if (val.empty()) return false;
        }
        out_params.emplace_back(std::move(key), std::move(val));
        skip_ws();
        if (p < json.size() && json[p] == ',') {
            ++p;
            continue;
        }
        if (p < json.size() && json[p] == '}') {
            ++p;
            skip_ws();
            return p == json.size();
        }
        return false;
    }
    return false;
}

std::string format_assistant_content(const ChatMessage& m, bool qwen_xml = false) {
    std::string out = m.content;
    for (const auto& tc : m.tool_calls) {
        if (!out.empty()) {
            out += "\n";
        }
        if (qwen_xml) {
            std::vector<std::pair<std::string, std::string>> params;
            const std::string_view args_sv = tc.arguments.empty() ? std::string_view("{}") : std::string_view(tc.arguments);
            if (try_split_json_object_params(args_sv, params)) {
                out += "<tool_call>\n<function=";
                out += tc.name;
                out += ">\n";
                for (const auto& [k, v] : params) {
                    out += "<parameter=";
                    out += k;
                    out += ">\n";
                    out += v;
                    out += "\n</parameter>\n";
                }
                out += "</function>\n</tool_call>";
                continue;
            }
        }
        out += "<tool_call>\n{\"name\":\"";
        out += json_escape_str(tc.name);
        out += "\",\"arguments\":";
        out += tc.arguments.empty() ? "{}" : tc.arguments;
        out += "}\n</tool_call>";
    }
    return out;
}

std::string format_tool_response_content(const ChatMessage& m) {
    std::string out = "<tool_response>\n";
    out += m.content;
    out += "\n</tool_response>";
    return out;
}

constexpr std::array<std::pair<std::string_view, ChatTemplateFamily>, 14> kChatTemplateAliases = {{
    {"auto",     ChatTemplateFamily::Auto},
    {"chatml",   ChatTemplateFamily::ChatML},
    {"llama3",   ChatTemplateFamily::Llama3},
    {"llama-3",  ChatTemplateFamily::Llama3},
    {"gemma",    ChatTemplateFamily::Gemma},
    {"gemma2",   ChatTemplateFamily::Gemma},
    {"gemma3",   ChatTemplateFamily::Gemma},
    {"mistral",  ChatTemplateFamily::Mistral},
    {"mixtral",  ChatTemplateFamily::Mistral},
    {"deepseek", ChatTemplateFamily::DeepSeek},
    {"harmony",  ChatTemplateFamily::Harmony},
    {"gpt-oss",  ChatTemplateFamily::Harmony},
    {"granite",  ChatTemplateFamily::Granite},
    {"ling",     ChatTemplateFamily::Ling},
}};

constexpr std::array<std::pair<ChatTemplateFamily, const char*>, 9> kChatTemplateCanonicalNames = {{
    {ChatTemplateFamily::Auto,     "auto"},
    {ChatTemplateFamily::ChatML,   "chatml"},
    {ChatTemplateFamily::Llama3,   "llama3"},
    {ChatTemplateFamily::Gemma,    "gemma"},
    {ChatTemplateFamily::Mistral,  "mistral"},
    {ChatTemplateFamily::DeepSeek, "deepseek"},
    {ChatTemplateFamily::Harmony,  "harmony"},
    {ChatTemplateFamily::Granite,  "granite"},
    {ChatTemplateFamily::Ling,     "ling"},
}};

constexpr std::array<std::pair<std::string_view, ChatTemplateFamily>, 11> kTemplateDetectRules = {{
    {"<|start|>",               ChatTemplateFamily::Harmony},
    {"<|channel|>",             ChatTemplateFamily::Harmony},
    {"<|start_of_role|>",       ChatTemplateFamily::Granite},
    {"<role>HUMAN</role>",      ChatTemplateFamily::Ling},
    {"<role>ASSISTANT</role>",  ChatTemplateFamily::Ling},
    {"<|im_start|>",            ChatTemplateFamily::ChatML},
    {"<|start_header_id|>",     ChatTemplateFamily::Llama3},
    {"<start_of_turn>",         ChatTemplateFamily::Gemma},
    {"[INST]",                  ChatTemplateFamily::Mistral},
    {"<|User|>",                ChatTemplateFamily::DeepSeek},
    {"<｜User｜>",              ChatTemplateFamily::DeepSeek},
}};

constexpr std::array<std::pair<std::string_view, ChatTemplateFamily>, 7> kArchDetectRules = {{
    {"gpt-oss",  ChatTemplateFamily::Harmony},
    {"granite",  ChatTemplateFamily::Granite},
    {"bailing",  ChatTemplateFamily::Ling},
    {"gemma",    ChatTemplateFamily::Gemma},
    {"deepseek", ChatTemplateFamily::DeepSeek},
    {"mistral",  ChatTemplateFamily::Mistral},
    {"mixtral",  ChatTemplateFamily::Mistral},
}};

}  // namespace

ChatTemplateFamily parse_chat_template_name(std::string_view name) {
    const std::string low = to_lower_copy(name);
    if (low == "bailing") {
        return ChatTemplateFamily::Ling;
    }
    for (const auto& [alias, fam] : kChatTemplateAliases) {
        if (low == alias) {
            return fam;
        }
    }
    throw std::invalid_argument("Unsupported --chat-template: " + std::string(name) +
                                " (expected auto|chatml|llama3|gemma|mistral|deepseek|harmony|granite|ling)");
}

const char* chat_template_name(ChatTemplateFamily family) noexcept {
    for (const auto& [fam, label] : kChatTemplateCanonicalNames) {
        if (fam == family) {
            return label;
        }
    }
    return "chatml";
}

ChatTemplateFamily detect_chat_template(std::string_view gguf_template,
                                        std::string_view arch) noexcept {
    if (!gguf_template.empty()) {
        for (const auto& [needle, fam] : kTemplateDetectRules) {
            if (gguf_template.find(needle) != std::string_view::npos) {
                return fam;
            }
        }
    }

    const std::string a = to_lower_copy(arch);
    for (const auto& [needle, fam] : kArchDetectRules) {
        if (a.find(needle) != std::string::npos) {
            return fam;
        }
    }
    return ChatTemplateFamily::ChatML;
}

std::string format_chat_messages(ChatTemplateFamily family,
                                 const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt) {
    return format_chat_messages(family, messages, {}, "auto", add_generation_prompt);
}

std::string format_chat_messages(ChatTemplateFamily family,
                                 const std::vector<ChatMessage>& messages,
                                 const std::vector<ToolFunctionDef>& tools,
                                 std::string_view tool_choice,
                                 bool add_generation_prompt) {
    if (family == ChatTemplateFamily::Auto) {
        family = ChatTemplateFamily::ChatML;
    }

    const std::string tools_block = build_tools_system_block(tools, tool_choice);
    std::vector<ChatMessage> effective;
    effective.reserve(messages.size() + (tools_block.empty() ? 0 : 1));
    if (!tools_block.empty()) {
        if (!messages.empty() && messages.front().role == "system") {
            ChatMessage sys = messages.front();
            if (!sys.content.empty()) {
                sys.content += "\n\n";
            }
            sys.content += tools_block;
            effective.push_back(std::move(sys));
            for (size_t i = 1; i < messages.size(); ++i) {
                effective.push_back(messages[i]);
            }
        } else {
            effective.push_back(ChatMessage{"system", "You are a helpful assistant.\n\n" + tools_block});
            for (const auto& m : messages) {
                effective.push_back(m);
            }
        }
    } else {
        effective = messages;
    }

    std::string out;
    switch (family) {
        case ChatTemplateFamily::ChatML:
        case ChatTemplateFamily::Auto: {
            for (const auto& m : effective) {
                if (m.role == "tool") {
                    out += "<|im_start|>user\n";
                    out += format_tool_response_content(m);
                    out += "<|im_end|>\n";
                } else if (m.role == "assistant") {
                    out += "<|im_start|>assistant\n";
                    out += format_assistant_content(m, /*qwen_xml=*/true);
                    out += "<|im_end|>\n";
                } else {
                    out += "<|im_start|>";
                    out += m.role;
                    out += "\n";
                    out += m.content;
                    out += "<|im_end|>\n";
                }
            }
            if (add_generation_prompt) {
                out += "<|im_start|>assistant\n";
            }
            break;
        }

        case ChatTemplateFamily::Llama3: {
            for (const auto& m : effective) {
                if (m.role == "tool") {
                    out += "<|start_header_id|>ipython<|end_header_id|>\n\n";
                    out += format_tool_response_content(m);
                    out += "<|eot_id|>";
                } else if (m.role == "assistant") {
                    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
                    out += format_assistant_content(m);
                    out += "<|eot_id|>";
                } else {
                    out += "<|start_header_id|>";
                    out += m.role;
                    out += "<|end_header_id|>\n\n";
                    out += m.content;
                    out += "<|eot_id|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            break;
        }

        case ChatTemplateFamily::Gemma: {
            std::string pending_sys;
            for (const auto& m : effective) {
                if (m.role == "system") {
                    if (!pending_sys.empty()) pending_sys += "\n";
                    pending_sys += m.content;
                    continue;
                }
                const std::string role = (m.role == "assistant") ? "model" : "user";
                out += "<start_of_turn>";
                out += role;
                out += "\n";
                if (role == "user" && !pending_sys.empty()) {
                    out += pending_sys;
                    out += "\n\n";
                    pending_sys.clear();
                }
                if (m.role == "assistant") {
                    out += format_assistant_content(m);
                } else if (m.role == "tool") {
                    out += format_tool_response_content(m);
                } else {
                    out += m.content;
                }
                out += "<end_of_turn>\n";
            }
            if (!pending_sys.empty()) {
                out += "<start_of_turn>user\n" + pending_sys + "<end_of_turn>\n";
            }
            if (add_generation_prompt) {
                out += "<start_of_turn>model\n";
            }
            break;
        }

        case ChatTemplateFamily::Mistral: {
            std::string pending_sys;
            for (const auto& m : effective) {
                if (m.role == "system") {
                    if (!pending_sys.empty()) pending_sys += "\n";
                    pending_sys += m.content;
                } else if (m.role == "user" || m.role == "tool") {
                    out += "[INST] ";
                    if (!pending_sys.empty()) {
                        out += pending_sys + "\n\n";
                        pending_sys.clear();
                    }
                    out += (m.role == "tool") ? format_tool_response_content(m) : m.content;
                    out += " [/INST]";
                } else {
                    out += format_assistant_content(m);
                    out += "</s>";
                }
            }
            break;
        }

        case ChatTemplateFamily::DeepSeek: {
            for (const auto& m : effective) {
                if (m.role == "system") {
                    out += m.content;
                    out += "\n\n";
                } else if (m.role == "user" || m.role == "tool") {
                    out += "<|User|>";
                    out += (m.role == "tool") ? format_tool_response_content(m) : m.content;
                } else {
                    out += "<|Assistant|>";
                    out += format_assistant_content(m);
                    out += "<|end_of_sentence|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|Assistant|>";
            }
            break;
        }

        case ChatTemplateFamily::Harmony: {
            for (const auto& m : effective) {
                out += "<|start|>";
                out += m.role;
                out += "<|message|>";
                if (m.role == "assistant") {
                    out += format_assistant_content(m);
                } else if (m.role == "tool") {
                    out += format_tool_response_content(m);
                } else {
                    out += m.content;
                }
                out += "<|end|>";
            }
            if (add_generation_prompt) {
                out += "<|start|>assistant<|channel|>final<|message|>";
            }
            break;
        }

        case ChatTemplateFamily::Granite: {
            for (const auto& m : effective) {
                if (m.role == "tool") {
                    out += "<|start_of_role|>tool_response<|end_of_role|>";
                    out += m.content;
                    out += "<|end_of_text|>\n";
                } else if (m.role == "assistant") {
                    out += "<|start_of_role|>assistant<|end_of_role|>";
                    out += format_assistant_content(m);
                    out += "<|end_of_text|>\n";
                } else {
                    out += "<|start_of_role|>";
                    out += m.role;
                    out += "<|end_of_role|>";
                    out += m.content;
                    out += "<|end_of_text|>\n";
                }
            }
            if (add_generation_prompt) {
                out += "<|start_of_role|>assistant<|end_of_role|>";
            }
            break;
        }

        case ChatTemplateFamily::Ling: {
            for (const auto& m : effective) {
                if (m.role == "system") {
                    out += "<role>SYSTEM</role>";
                    out += m.content;
                } else if (m.role == "assistant") {
                    out += "<role>ASSISTANT</role>";
                    out += format_assistant_content(m);
                } else if (m.role == "tool") {
                    out += "<role>HUMAN</role>";
                    out += format_tool_response_content(m);
                } else {
                    out += "<role>HUMAN</role>";
                    out += m.content;
                }
                out += "<|role_end|>";
            }
            if (add_generation_prompt) {
                out += "<role>ASSISTANT</role>";
            }
            break;
        }
    }
    return out;
}

std::string load_chat_template_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open chat template file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    if (content.empty()) {
        throw std::runtime_error("Chat template file is empty: " + path);
    }
    return content;
}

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
