#include "onion_gguf/chat_template.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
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

std::string strip_think_blocks(std::string s) {
    const size_t end_think = s.rfind("</think>");
    if (end_think != std::string::npos) {
        s = s.substr(end_think + 8);
        while (!s.empty() && s.front() == '\n') {
            s.erase(s.begin());
        }
    }
    return s;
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
                                 bool add_generation_prompt,
                                 bool enable_thinking) {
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
                    out += strip_think_blocks(format_assistant_content(m, /*qwen_xml=*/true));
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
                out += enable_thinking ? "<|im_start|>assistant\n"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n";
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
                    if (!m.tool_calls.empty()) {
                        if (!m.content.empty()) out += m.content + "\n";
                        for (const auto& tc : m.tool_calls) {
                            out += "<function=" + tc.name + ">" +
                                   (tc.arguments.empty() ? "{}" : tc.arguments) + "</function>";
                        }
                    } else {
                        out += m.content;
                    }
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
                    out += strip_think_blocks(format_assistant_content(m));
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
            if (!tools.empty() && tool_choice != "none") {
                out += "[AVAILABLE_TOOLS] [";
                for (size_t i = 0; i < tools.size(); ++i) {
                    if (i > 0) out += ",";
                    out += "{\"type\":\"function\",\"function\":{\"name\":\"" +
                           json_escape_str(tools[i].name) + "\"";
                    if (!tools[i].description.empty()) {
                        out += ",\"description\":\"" + json_escape_str(tools[i].description) + "\"";
                    }
                    out += ",\"parameters\":" +
                           (tools[i].parameters_json.empty() ? "{}" : tools[i].parameters_json) + "}}";
                }
                out += "] [/AVAILABLE_TOOLS]";
            }
            std::string pending_sys;
            for (const auto& m : messages) {
                if (m.role == "system") {
                    if (!pending_sys.empty()) pending_sys += "\n";
                    pending_sys += m.content;
                } else if (m.role == "tool") {
                    out += "[TOOL_RESULTS] " + m.content + " [/TOOL_RESULTS]";
                } else if (m.role == "user") {
                    out += "[INST] ";
                    if (!pending_sys.empty()) {
                        out += pending_sys + "\n\n";
                        pending_sys.clear();
                    }
                    out += m.content;
                    out += " [/INST]";
                } else {
                    if (!m.tool_calls.empty()) {
                        out += "[TOOL_CALLS] [";
                        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                            if (i > 0) out += ",";
                            out += "{\"name\":\"" + json_escape_str(m.tool_calls[i].name) +
                                   "\",\"arguments\":" +
                                   (m.tool_calls[i].arguments.empty() ? "{}" : m.tool_calls[i].arguments) + "}";
                        }
                        out += "]";
                    } else {
                        out += m.content;
                    }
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
                    out += strip_think_blocks(format_assistant_content(m));
                    out += "<|end_of_sentence|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|Assistant|>";
            }
            break;
        }

        case ChatTemplateFamily::Harmony: {
            if (!tools_block.empty()) {
                out += "<|start|>developer<|message|>" + tools_block + "<|end|>";
            }
            for (const auto& m : messages) {
                if (m.role == "assistant" && !m.tool_calls.empty()) {
                    for (const auto& tc : m.tool_calls) {
                        out += "<|start|>assistant<|channel|>commentary to=functions." + tc.name +
                               " <|constrain|>json<|message|>" +
                               (tc.arguments.empty() ? "{}" : tc.arguments) + "<|call|>";
                    }
                } else if (m.role == "tool") {
                    const std::string fn = m.name.empty() ? "tool" : m.name;
                    out += "<|start|>functions." + fn + " to=assistant<|message|>" + m.content + "<|end|>";
                } else {
                    out += "<|start|>" + m.role + "<|message|>" + m.content + "<|end|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|start|>assistant<|channel|>final<|message|>";
            }
            break;
        }

        case ChatTemplateFamily::Granite: {
            if (!tools.empty() && tool_choice != "none") {
                out += "<|start_of_role|>available_tools<|end_of_role|>[";
                for (size_t i = 0; i < tools.size(); ++i) {
                    if (i > 0) out += ",";
                    out += "{\"type\":\"function\",\"function\":{\"name\":\"" +
                           json_escape_str(tools[i].name) + "\"";
                    if (!tools[i].description.empty()) {
                        out += ",\"description\":\"" + json_escape_str(tools[i].description) + "\"";
                    }
                    out += ",\"parameters\":" +
                           (tools[i].parameters_json.empty() ? "{}" : tools[i].parameters_json) + "}}";
                }
                out += "]<|end_of_text|>\n";
            }
            for (const auto& m : messages) {
                if (m.role == "tool") {
                    out += "<|start_of_role|>tool_response<|end_of_role|>";
                    out += m.content;
                    out += "<|end_of_text|>\n";
                } else if (m.role == "assistant") {
                    out += "<|start_of_role|>assistant<|end_of_role|>";
                    if (!m.tool_calls.empty()) {
                        out += "<|tool_call|>[";
                        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                            if (i > 0) out += ",";
                            out += "{\"name\":\"" + json_escape_str(m.tool_calls[i].name) +
                                   "\",\"arguments\":" +
                                   (m.tool_calls[i].arguments.empty() ? "{}" : m.tool_calls[i].arguments) + "}";
                        }
                        out += "]";
                    } else {
                        out += m.content;
                    }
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
            const char* think_opt = enable_thinking ? "detailed thinking on" : "detailed thinking off";
            size_t start_idx = 0;
            out += "<role>SYSTEM</role>";
            if (!effective.empty() && effective[0].role == "system") {
                const std::string& sys = effective[0].content;
                if (sys.find("detailed thinking on") != std::string::npos ||
                    sys.find("detailed thinking off") != std::string::npos) {
                    out += sys;
                } else {
                    out += sys;
                    out += "\n";
                    out += think_opt;
                }
                start_idx = 1;
            } else {
                out += think_opt;
            }
            out += "<|role_end|>";

            for (size_t i = start_idx; i < effective.size(); ++i) {
                const auto& m = effective[i];
                if (m.role == "system") {
                    out += "<role>SYSTEM</role>";
                    out += m.content;
                } else if (m.role == "assistant") {
                    out += "<role>ASSISTANT</role>\n<think></think>";
                    out += strip_think_blocks(format_assistant_content(m));
                } else if (m.role == "tool") {
                    out += "<role>OBSERVATION</role>\n<tool_response>\n";
                    out += m.content;
                    out += "\n</tool_response>";
                } else {
                    out += "<role>HUMAN</role>";
                    out += m.content;
                }
                out += "<|role_end|>";
            }
            if (add_generation_prompt) {
                out += enable_thinking ? "<role>ASSISTANT</role>\n<think>"
                                       : "<role>ASSISTANT</role>\n<think></think>";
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

namespace {

enum class JKind { None, Bool, Int, Str, ToolsList, MessagesList, ToolCallsList, ToolObj, MsgObj, ToolCallObj, LoopObj };

struct JVal {
    JKind kind = JKind::None;
    bool b = false;
    int64_t i = 0;
    std::string s;
    const std::vector<ToolFunctionDef>* tools = nullptr;
    const std::vector<ChatMessage>* msgs = nullptr;
    const std::vector<ToolCall>* tcs = nullptr;
    const ToolFunctionDef* tool = nullptr;
    const ChatMessage* msg = nullptr;
    const ToolCall* tc = nullptr;
    size_t loop_idx = 0;
    size_t loop_len = 0;

    static JVal make_none() { return JVal{}; }
    static JVal make_bool(bool v) { JVal x; x.kind = JKind::Bool; x.b = v; return x; }
    static JVal make_int(int64_t v) { JVal x; x.kind = JKind::Int; x.i = v; return x; }
    static JVal make_str(std::string v) { JVal x; x.kind = JKind::Str; x.s = std::move(v); return x; }

    bool truthy() const {
        switch (kind) {
            case JKind::None: return false;
            case JKind::Bool: return b;
            case JKind::Int:  return i != 0;
            case JKind::Str:  return !s.empty();
            case JKind::ToolsList: return tools && !tools->empty();
            case JKind::MessagesList: return msgs && !msgs->empty();
            case JKind::ToolCallsList: return tcs && !tcs->empty();
            default: return true;
        }
    }

    std::string to_str() const {
        switch (kind) {
            case JKind::None: return "";
            case JKind::Bool: return b ? "true" : "false";
            case JKind::Int:  return std::to_string(i);
            case JKind::Str:  return s;
            case JKind::ToolObj: {
                if (!tool) return "{}";
                std::string out = "{\"type\":\"function\",\"function\":{\"name\":\"";
                out += json_escape_str(tool->name);
                out += "\"";
                if (!tool->description.empty()) {
                    out += ",\"description\":\"";
                    out += json_escape_str(tool->description);
                    out += "\"";
                }
                out += ",\"parameters\":";
                out += tool->parameters_json.empty() ? "{}" : tool->parameters_json;
                out += "}}";
                return out;
            }
            case JKind::ToolCallObj: {
                if (!tc) return "{}";
                std::string out = "{\"name\":\"";
                out += json_escape_str(tc->name);
                out += "\",\"arguments\":";
                out += tc->arguments.empty() ? "{}" : tc->arguments;
                out += "}";
                return out;
            }
            default: return "";
        }
    }

    std::string to_json() const {
        switch (kind) {
            case JKind::None: return "null";
            case JKind::Bool: return b ? "true" : "false";
            case JKind::Int:  return std::to_string(i);
            case JKind::Str:  return "\"" + json_escape_str(s) + "\"";
            case JKind::ToolObj:
            case JKind::ToolCallObj: return to_str();
            default: return to_str();
        }
    }
};

struct JTok {
    enum Type { Lit, Var, Stmt } type;
    std::string text;
};

bool tokenize_jinja(std::string_view tmpl, std::vector<JTok>& out, std::string* err) {
    out.clear();
    size_t pos = 0;
    auto trim_prev_lit = [&]() {
        if (!out.empty() && out.back().type == JTok::Lit) {
            while (!out.back().text.empty() &&
                   std::isspace(static_cast<unsigned char>(out.back().text.back()))) {
                out.back().text.pop_back();
            }
        }
    };
    bool trim_next = false;
    while (pos < tmpl.size()) {
        size_t p_var = tmpl.find("{{", pos);
        size_t p_stmt = tmpl.find("{%", pos);
        size_t p_cmt = tmpl.find("{#", pos);
        size_t p = std::min({p_var, p_stmt, p_cmt});
        if (p == std::string_view::npos) {
            std::string lit(tmpl.substr(pos));
            if (trim_next) {
                size_t first = 0;
                while (first < lit.size() && std::isspace(static_cast<unsigned char>(lit[first]))) ++first;
                lit.erase(0, first);
                trim_next = false;
            }
            if (!lit.empty()) out.push_back({JTok::Lit, std::move(lit)});
            break;
        }
        if (p > pos) {
            std::string lit(tmpl.substr(pos, p - pos));
            if (trim_next) {
                size_t first = 0;
                while (first < lit.size() && std::isspace(static_cast<unsigned char>(lit[first]))) ++first;
                lit.erase(0, first);
                trim_next = false;
            }
            if (!lit.empty()) out.push_back({JTok::Lit, std::move(lit)});
        } else {
            trim_next = false;
        }

        if (p == p_cmt) {
            size_t end = tmpl.find("#}", p + 2);
            if (end == std::string_view::npos) {
                if (err) *err = "unclosed Jinja comment {#";
                return false;
            }
            pos = end + 2;
            continue;
        }

        const bool is_var = (p == p_var);
        const std::string_view close_tag = is_var ? "}}" : "%}";
        size_t end = tmpl.find(close_tag, p + 2);
        if (end == std::string_view::npos) {
            if (err) *err = is_var ? "unclosed Jinja {{ ... }}" : "unclosed Jinja {% ... %}";
            return false;
        }
        std::string_view inner = tmpl.substr(p + 2, end - (p + 2));
        if (!inner.empty() && inner.front() == '-') {
            trim_prev_lit();
            inner.remove_prefix(1);
        }
        if (!inner.empty() && inner.back() == '-') {
            trim_next = true;
            inner.remove_suffix(1);
        }
        while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.front()))) inner.remove_prefix(1);
        while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.back()))) inner.remove_suffix(1);
        out.push_back({is_var ? JTok::Var : JTok::Stmt, std::string(inner)});
        pos = end + 2;
    }
    return true;
}

class JinjaEval {
public:
    std::unordered_map<std::string, JVal> vars;
    std::string* err = nullptr;

    bool eval_expr(std::string_view expr, JVal& out) {
        size_t p = 0;
        return parse_or(expr, p, out) && skip_ws(expr, p, true);
    }

private:
    static bool skip_ws(std::string_view s, size_t& p, bool check_eof = false) {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        return !check_eof || p == s.size();
    }

    static bool match_kw(std::string_view s, size_t& p, std::string_view kw) {
        skip_ws(s, p);
        if (s.substr(p).starts_with(kw)) {
            const size_t after = p + kw.size();
            if (after == s.size() || (!std::isalnum(static_cast<unsigned char>(s[after])) && s[after] != '_')) {
                p = after;
                return true;
            }
        }
        return false;
    }

    bool parse_or(std::string_view s, size_t& p, JVal& out) {
        if (!parse_and(s, p, out)) return false;
        while (match_kw(s, p, "or")) {
            JVal rhs;
            if (!parse_and(s, p, rhs)) return false;
            out = JVal::make_bool(out.truthy() || rhs.truthy());
        }
        return true;
    }

    bool parse_and(std::string_view s, size_t& p, JVal& out) {
        if (!parse_not(s, p, out)) return false;
        while (match_kw(s, p, "and")) {
            JVal rhs;
            if (!parse_not(s, p, rhs)) return false;
            out = JVal::make_bool(out.truthy() && rhs.truthy());
        }
        return true;
    }

    bool parse_not(std::string_view s, size_t& p, JVal& out) {
        if (match_kw(s, p, "not")) {
            JVal v;
            if (!parse_not(s, p, v)) return false;
            out = JVal::make_bool(!v.truthy());
            return true;
        }
        return parse_cmp(s, p, out);
    }

    bool parse_cmp(std::string_view s, size_t& p, JVal& out) {
        if (!parse_concat(s, p, out)) return false;
        skip_ws(s, p);
        if (s.substr(p).starts_with("==")) {
            p += 2;
            JVal rhs;
            if (!parse_concat(s, p, rhs)) return false;
            out = JVal::make_bool((out.to_str() == rhs.to_str() && out.kind == rhs.kind) ||
                                 (out.kind == JKind::Str && rhs.kind == JKind::Str && out.s == rhs.s));
        } else if (s.substr(p).starts_with("!=")) {
            p += 2;
            JVal rhs;
            if (!parse_concat(s, p, rhs)) return false;
            out = JVal::make_bool(out.to_str() != rhs.to_str());
        } else if (match_kw(s, p, "is")) {
            const bool neg = match_kw(s, p, "not");
            if (match_kw(s, p, "defined")) {
                out = JVal::make_bool(neg ? (out.kind == JKind::None) : (out.kind != JKind::None));
            } else if (match_kw(s, p, "none") || match_kw(s, p, "None")) {
                out = JVal::make_bool(neg ? (out.kind != JKind::None) : (out.kind == JKind::None));
            } else {
                if (err) *err = "unsupported 'is' test in Jinja";
                return false;
            }
        } else if (match_kw(s, p, "in")) {
            JVal rhs;
            if (!parse_concat(s, p, rhs)) return false;
            out = JVal::make_bool(rhs.to_str().find(out.to_str()) != std::string::npos);
        }
        return true;
    }

    bool parse_concat(std::string_view s, size_t& p, JVal& out) {
        if (!parse_filter(s, p, out)) return false;
        for (;;) {
            skip_ws(s, p);
            if (p < s.size() && (s[p] == '+' || s[p] == '~')) {
                ++p;
                JVal rhs;
                if (!parse_filter(s, p, rhs)) return false;
                out = JVal::make_str(out.to_str() + rhs.to_str());
            } else {
                break;
            }
        }
        return true;
    }

    bool parse_filter(std::string_view s, size_t& p, JVal& out) {
        if (!parse_primary(s, p, out)) return false;
        for (;;) {
            skip_ws(s, p);
            if (p < s.size() && s[p] == '|') {
                ++p;
                skip_ws(s, p);
                size_t id_start = p;
                while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
                std::string_view flt = s.substr(id_start, p - id_start);
                if (flt == "tojson") {
                    out = JVal::make_str(out.to_json());
                } else if (flt == "trim") {
                    std::string t = out.to_str();
                    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
                    while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
                    out = JVal::make_str(std::move(t));
                } else {
                    if (err) *err = "unsupported Jinja filter: " + std::string(flt);
                    return false;
                }
            } else {
                break;
            }
        }
        return true;
    }

    bool parse_primary(std::string_view s, size_t& p, JVal& out) {
        skip_ws(s, p);
        if (p >= s.size()) {
            if (err) *err = "unexpected end of Jinja expression";
            return false;
        }
        if (s[p] == '(') {
            ++p;
            if (!parse_or(s, p, out)) return false;
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ')') {
                if (err) *err = "missing ')' in Jinja expression";
                return false;
            }
            ++p;
            return true;
        }
        if (s[p] == '\'' || s[p] == '"') {
            const char q = s[p++];
            std::string val;
            while (p < s.size() && s[p] != q) {
                if (s[p] == '\\' && p + 1 < s.size()) {
                    ++p;
                    switch (s[p]) {
                        case 'n': val.push_back('\n'); break;
                        case 't': val.push_back('\t'); break;
                        case 'r': val.push_back('\r'); break;
                        default: val.push_back(s[p]); break;
                    }
                    ++p;
                } else {
                    val.push_back(s[p++]);
                }
            }
            if (p >= s.size()) {
                if (err) *err = "unterminated string literal in Jinja";
                return false;
            }
            ++p;
            out = JVal::make_str(std::move(val));
            return true;
        }

        size_t id_start = p;
        while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
        if (p == id_start) {
            if (err) *err = "unexpected token in Jinja expression";
            return false;
        }
        std::string_view ident = s.substr(id_start, p - id_start);
        if (ident == "true" || ident == "True") {
            out = JVal::make_bool(true);
        } else if (ident == "false" || ident == "False") {
            out = JVal::make_bool(false);
        } else if (ident == "none" || ident == "None") {
            out = JVal::make_none();
        } else {
            auto it = vars.find(std::string(ident));
            out = (it != vars.end()) ? it->second : JVal::make_none();
        }

        // Attribute / subscript chain: .attr or ['key']
        for (;;) {
            skip_ws(s, p);
            if (p < s.size() && s[p] == '.') {
                ++p;
                size_t a_start = p;
                while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
                std::string_view attr = s.substr(a_start, p - a_start);
                if (!resolve_attr(out, attr, out)) return false;
            } else if (p < s.size() && s[p] == '[') {
                ++p;
                JVal key;
                if (!parse_or(s, p, key)) return false;
                skip_ws(s, p);
                if (p >= s.size() || s[p] != ']') {
                    if (err) *err = "missing ']' in Jinja subscript";
                    return false;
                }
                ++p;
                if (!resolve_attr(out, key.to_str(), out)) return false;
            } else {
                break;
            }
        }
        return true;
    }

    bool resolve_attr(const JVal& obj, std::string_view attr, JVal& out) {
        if (obj.kind == JKind::MsgObj && obj.msg) {
            if (attr == "role") { out = JVal::make_str(obj.msg->role); return true; }
            if (attr == "content") { out = JVal::make_str(obj.msg->content); return true; }
            if (attr == "tool_calls") {
                JVal v;
                v.kind = JKind::ToolCallsList;
                v.tcs = &obj.msg->tool_calls;
                out = v;
                return true;
            }
            if (attr == "tool_call_id") { out = JVal::make_str(obj.msg->tool_call_id); return true; }
            if (attr == "name") { out = JVal::make_str(obj.msg->name); return true; }
            out = JVal::make_none();
            return true;
        }
        if (obj.kind == JKind::ToolObj && obj.tool) {
            if (attr == "function") { out = obj; return true; }
            if (attr == "type") { out = JVal::make_str("function"); return true; }
            if (attr == "name") { out = JVal::make_str(obj.tool->name); return true; }
            if (attr == "description") { out = JVal::make_str(obj.tool->description); return true; }
            if (attr == "parameters") { out = JVal::make_str(obj.tool->parameters_json); return true; }
            out = JVal::make_none();
            return true;
        }
        if (obj.kind == JKind::ToolCallObj && obj.tc) {
            if (attr == "function") { out = obj; return true; }
            if (attr == "id") { out = JVal::make_str(obj.tc->id); return true; }
            if (attr == "name") { out = JVal::make_str(obj.tc->name); return true; }
            if (attr == "arguments") { out = JVal::make_str(obj.tc->arguments); return true; }
            out = JVal::make_none();
            return true;
        }
        if (obj.kind == JKind::LoopObj) {
            if (attr == "first") { out = JVal::make_bool(obj.loop_idx == 0); return true; }
            if (attr == "last") { out = JVal::make_bool(obj.loop_idx + 1 >= obj.loop_len); return true; }
            if (attr == "index0") { out = JVal::make_int(static_cast<int64_t>(obj.loop_idx)); return true; }
            if (attr == "index") { out = JVal::make_int(static_cast<int64_t>(obj.loop_idx + 1)); return true; }
        }
        out = JVal::make_none();
        return true;
    }
};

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

}  // namespace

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
