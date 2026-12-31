#pragma once

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/gguf/tokenizer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {
namespace detail {

inline std::string_view strip_outer_newlines(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == '\n' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

inline std::string serialize_xml_param_value(std::string_view raw_val) {
    const std::string_view val = strip_outer_newlines(raw_val);
    const std::string trimmed = trim_ascii(val);
    if (trimmed == "true" || trimmed == "false" || trimmed == "null") {
        return trimmed;
    }
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        try {
            const JsonValue parsed = JsonParser(trimmed).parse();
            return json_stringify(parsed);
        } catch (...) {
        }
    }
    if (is_valid_json_number(trimmed)) {
        return trimmed;
    }
    return "\"" + json_escape(val) + "\"";
}

inline bool try_parse_qwen_xml_tool_call(std::string_view trimmed, ToolCall& out) {
    constexpr std::string_view kFnOpen = "<function=";
    constexpr std::string_view kFnClose = "</function>";
    constexpr std::string_view kParamOpen = "<parameter=";
    constexpr std::string_view kParamClose = "</parameter>";

    const size_t fn_pos = trimmed.find(kFnOpen);
    if (fn_pos == std::string_view::npos) {
        return false;
    }
    const size_t fn_name_start = fn_pos + kFnOpen.size();
    const size_t fn_gt = trimmed.find('>', fn_name_start);
    if (fn_gt == std::string_view::npos) {
        return false;
    }
    const std::string func_name = trim_ascii(trimmed.substr(fn_name_start, fn_gt - fn_name_start));
    if (func_name.empty()) {
        return false;
    }

    size_t body_end = trimmed.find(kFnClose, fn_gt + 1);
    if (body_end == std::string_view::npos) {
        body_end = trimmed.size();
    }
    const std::string_view body = trimmed.substr(fn_gt + 1, body_end - (fn_gt + 1));

    std::string args_json = "{";
    bool first_param = true;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t p_pos = body.find(kParamOpen, pos);
        if (p_pos == std::string_view::npos) {
            break;
        }
        const size_t p_name_start = p_pos + kParamOpen.size();
        const size_t p_gt = body.find('>', p_name_start);
        if (p_gt == std::string_view::npos) {
            break;
        }
        const std::string key = trim_ascii(body.substr(p_name_start, p_gt - p_name_start));
        const size_t val_start = p_gt + 1;
        const size_t p_end = body.find(kParamClose, val_start);
        if (p_end == std::string_view::npos) {
            break;
        }
        const std::string_view raw_val = body.substr(val_start, p_end - val_start);
        if (!key.empty()) {
            if (!first_param) args_json += ",";
            first_param = false;
            args_json += "\"" + json_escape(key) + "\":" + serialize_xml_param_value(raw_val);
        }
        pos = p_end + kParamClose.size();
    }
    args_json += "}";

    out.id = next_tool_call_id();
    out.name = func_name;
    out.arguments = std::move(args_json);
    return true;
}

inline bool try_parse_harmony_tool_call(std::string_view text, ToolCall& out) {
    const size_t to_pos = text.find("to=");
    if (to_pos == std::string_view::npos) {
        return false;
    }
    size_t name_start = to_pos + 3;
    if (text.substr(name_start).starts_with("functions.")) {
        name_start += 10;
    }
    size_t name_end = name_start;
    while (name_end < text.size() &&
           !std::isspace(static_cast<unsigned char>(text[name_end])) &&
           text[name_end] != '<') {
        ++name_end;
    }
    const std::string func_name = trim_ascii(text.substr(name_start, name_end - name_start));
    if (func_name.empty()) {
        return false;
    }

    constexpr std::string_view kMsgTag = "<|message|>";
    const size_t msg_pos = text.find(kMsgTag, name_end);
    if (msg_pos == std::string_view::npos) {
        return false;
    }
    std::string_view payload = text.substr(msg_pos + kMsgTag.size());
    for (const std::string_view stop : {"<|call|>", "<|end|>"}) {
        if (const size_t sp = payload.find(stop); sp != std::string_view::npos) {
            payload = payload.substr(0, sp);
        }
    }
    const std::string args_trimmed = trim_ascii(payload);
    std::string args_json = "{}";
    if (!args_trimmed.empty()) {
        try {
            const JsonValue parsed = JsonParser(args_trimmed).parse();
            args_json = json_stringify(parsed);
        } catch (...) {
            args_json = args_trimmed;
        }
    }

    out.id = next_tool_call_id();
    out.name = func_name;
    out.arguments = std::move(args_json);
    return true;
}

inline bool try_parse_json_tool_call(std::string_view trimmed, ToolCall& out) {
    try {
        const JsonValue val = JsonParser(trimmed).parse();
        if (!val.is_object()) return false;
        const auto& obj = val.as_object();
        const JsonObject* fn_obj = &obj;
        std::string func_name;
        if (auto fc_it = obj.find("function_call"); fc_it != obj.end()) {
            if (fc_it->second.is_object()) {
                fn_obj = &fc_it->second.as_object();
            } else if (fc_it->second.is_string() && !fc_it->second.as_string().empty()) {
                func_name = fc_it->second.as_string();
            }
        }
        if (func_name.empty()) {
            auto name_it = fn_obj->find("name");
            if (name_it == fn_obj->end() || !name_it->second.is_string() ||
                name_it->second.as_string().empty()) {
                return false;
            }
            func_name = name_it->second.as_string();
        }
        out.id = next_tool_call_id();
        out.name = std::move(func_name);
        auto args_it = fn_obj->find("arguments");
        if (args_it == fn_obj->end()) {
            args_it = fn_obj->find("parameters");
        }
        if (args_it == fn_obj->end() || args_it->second.is_null()) {
            out.arguments = "{}";
        } else if (args_it->second.is_string()) {
            out.arguments = args_it->second.as_string();
        } else {
            out.arguments = json_stringify(args_it->second);
        }
        return true;
    } catch (...) {
        return false;
    }
}

inline bool try_parse_ling_xml_tool_call(std::string_view trimmed, ToolCall& out) {
    constexpr std::string_view kKeyOpen = "<arg_key>";
    constexpr std::string_view kKeyClose = "</arg_key>";
    constexpr std::string_view kValOpen = "<arg_value>";
    constexpr std::string_view kValClose = "</arg_value>";

    const size_t first_key = trimmed.find(kKeyOpen);
    if (first_key == std::string_view::npos) {
        return false;
    }
    const std::string func_name = trim_ascii(trimmed.substr(0, first_key));
    if (func_name.empty()) {
        return false;
    }

    std::string args_json = "{";
    bool first_param = true;
    size_t pos = first_key;
    while (pos < trimmed.size()) {
        const size_t k_pos = trimmed.find(kKeyOpen, pos);
        if (k_pos == std::string_view::npos) break;
        const size_t k_start = k_pos + kKeyOpen.size();
        const size_t k_end = trimmed.find(kKeyClose, k_start);
        if (k_end == std::string_view::npos) break;
        const std::string key = trim_ascii(trimmed.substr(k_start, k_end - k_start));

        const size_t v_pos = trimmed.find(kValOpen, k_end + kKeyClose.size());
        if (v_pos == std::string_view::npos) break;
        const size_t v_start = v_pos + kValOpen.size();
        const size_t v_end = trimmed.find(kValClose, v_start);
        if (v_end == std::string_view::npos) break;
        const std::string_view raw_val = trimmed.substr(v_start, v_end - v_start);
        if (!key.empty()) {
            if (!first_param) args_json += ",";
            first_param = false;
            args_json += "\"" + json_escape(key) + "\":" + serialize_xml_param_value(raw_val);
        }
        pos = v_end + kValClose.size();
    }
    args_json += "}";

    out.id = next_tool_call_id();
    out.name = func_name;
    out.arguments = std::move(args_json);
    return true;
}

using ToolCallExtractor = bool (*)(std::string_view, ToolCall&);
constexpr std::array<ToolCallExtractor, 4> kToolCallExtractors = {
    try_parse_qwen_xml_tool_call,
    try_parse_ling_xml_tool_call,
    try_parse_harmony_tool_call,
    try_parse_json_tool_call,
};

inline bool try_parse_tool_call(std::string_view inner, ToolCall& out) {
    const std::string trimmed = trim_ascii(inner);
    if (trimmed.empty()) return false;
    for (ToolCallExtractor extract : kToolCallExtractors) {
        if (extract(trimmed, out)) {
            return true;
        }
    }
    return false;
}

inline std::string format_tool_calls_json(const std::vector<ToolCall>& calls) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out += ",";
        const std::string id = calls[i].id.empty() ? next_tool_call_id() : calls[i].id;
        out += "{\"id\":\"" + json_escape(id) +
               "\",\"type\":\"function\",\"function\":{\"name\":\"" +
               json_escape(calls[i].name) + "\",\"arguments\":\"" +
               json_escape(calls[i].arguments.empty() ? "{}" : calls[i].arguments) + "\"}}";
    }
    out += "]";
    return out;
}

inline bool is_strict_prefix(std::string_view prefix, std::string_view full) noexcept {
    return prefix.size() < full.size() && full.substr(0, prefix.size()) == prefix;
}

inline std::string decode_chat_piece(const GgufTokenizer& tok, int32_t id) {
    if (tok.empty()) {
        return "<tok" + std::to_string(id) + ">";
    }
    const std::string raw = tok.decode_token(id, /*skip_special=*/false);
    // Preserve structural reasoning & tool-call markers even when GGUF marks them special tokens.
    if (raw == "<think>" || raw == "</think>" ||
        raw == "<tool_call>" || raw == "</tool_call>" ||
        raw == "<function=" || raw == "</function>" ||
        raw == "<parameter=" || raw == "</parameter>" ||
        raw == "<|channel|>" || raw == "<|message|>" ||
        raw == "<|end|>" || raw == "<|start|>" ||
        raw == "<|call|>" || raw == "<|constrain|>" ||
        raw == "analysis" || raw == "final" || raw == "commentary") {
        return raw;
    }
    return tok.decode_token(id, /*skip_special=*/true);
}

inline std::string make_user_preview(std::string_view text, size_t max_chars = 80) {
    std::string out;
    out.reserve(std::min(text.size(), max_chars));
    bool last_ws = false;
    for (unsigned char c : text) {
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!out.empty() && !last_ws) {
                out.push_back(' ');
                last_ws = true;
            }
        } else if (c >= 0x20) {
            out.push_back(static_cast<char>(c));
            last_ws = false;
        }
        if (out.size() >= max_chars) {
            break;
        }
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    if (text.size() > max_chars && out.size() >= 3) {
        out.resize(max_chars - 3);
        out += "...";
    }
    return out;
}

inline size_t find_balanced_json_end(std::string_view s) noexcept {
    int depth = 0;
    bool in_string = false;
    bool escape = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
        } else {
            if (c == '"') {
                in_string = true;
            } else if (c == '{') {
                ++depth;
            } else if (c == '}') {
                --depth;
                if (depth == 0) {
                    return i;
                }
            }
        }
    }
    return std::string_view::npos;
}

inline std::string format_timings_json(size_t prompt_n,
                                       double prompt_ms,
                                       int predicted_n,
                                       double predicted_ms,
                                       size_t cache_n) {
    const double prompt_tps = (prompt_n > 0 && prompt_ms > 0.0)
                                  ? (static_cast<double>(prompt_n) * 1000.0 / prompt_ms)
                                  : 0.0;
    const double pred_tps = (predicted_n > 0 && predicted_ms > 0.0)
                                ? (static_cast<double>(predicted_n) * 1000.0 / predicted_ms)
                                : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"prompt_n\":%zu,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                  "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
                  "\"cache_n\":%zu}",
                  prompt_n, prompt_ms, prompt_tps,
                  predicted_n, predicted_ms, pred_tps, cache_n);
    return std::string(buf);
}

}  // namespace detail
}  // namespace onion_gguf
