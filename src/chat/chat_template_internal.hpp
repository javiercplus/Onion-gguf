#pragma once

#include "onion_gguf/chat/chat_template.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onion_gguf {
namespace detail {

inline std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

inline std::string json_escape_str(std::string_view s) {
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

inline std::string build_tools_system_block(const std::vector<ToolFunctionDef>& tools,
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
inline bool try_split_json_object_params(std::string_view json,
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

inline std::string strip_think_blocks(std::string s) {
    const size_t end_think = s.rfind("</think>");
    if (end_think != std::string::npos) {
        s = s.substr(end_think + 8);
        while (!s.empty() && s.front() == '\n') {
            s.erase(s.begin());
        }
    }
    return s;
}

inline std::string format_assistant_content(const ChatMessage& m, bool qwen_xml = false) {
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

inline std::string format_tool_response_content(const ChatMessage& m) {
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

}  // namespace detail
}  // namespace onion_gguf
