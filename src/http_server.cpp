#include "onion_gguf/http_server.hpp"

#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <netdb.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include <variant>
#include <vector>

namespace onion_gguf {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string trim_ascii(std::string_view s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return std::string(s.substr(start, end - start));
}

std::string json_escape(std::string_view s) {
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

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::unordered_map<std::string, JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data); }

    bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(data) : def; }
    double as_number(double def = 0.0) const { return is_number() ? std::get<double>(data) : def; }
    int as_int(int def = 0) const { return is_number() ? static_cast<int>(std::get<double>(data)) : def; }
    const std::string& as_string() const { return std::get<std::string>(data); }
    const JsonArray& as_array() const { return std::get<JsonArray>(data); }
    const JsonObject& as_object() const { return std::get<JsonObject>(data); }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON");
        }
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }
        return s_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't') {
            expect("true");
            return JsonValue{true};
        }
        if (c == 'f') {
            expect("false");
            return JsonValue{false};
        }
        if (c == 'n') {
            expect("null");
            return JsonValue{nullptr};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error("Invalid JSON value");
    }

    void expect(std::string_view kw) {
        if (s_.substr(pos_, kw.size()) != kw) {
            throw std::runtime_error("Unexpected token in JSON");
        }
        pos_ += kw.size();
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::string parse_string() {
        if (get() != '"') {
            throw std::runtime_error("Expected '\"'");
        }
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            throw std::runtime_error("Incomplete \\u escape");
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = get();
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else throw std::runtime_error("Invalid hex in \\u escape");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        const std::string num_str(s_.substr(start, pos_ - start));
        try {
            size_t idx = 0;
            double v = std::stod(num_str, &idx);
            if (idx != num_str.size()) {
                throw std::runtime_error("Invalid number");
            }
            return JsonValue{v};
        } catch (...) {
            throw std::runtime_error("Invalid number in JSON: " + num_str);
        }
    }

    JsonValue parse_array() {
        get();  // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue{std::move(arr)};
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return JsonValue{std::move(arr)};
    }

    JsonValue parse_object() {
        get();  // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue{std::move(obj)};
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') {
                throw std::runtime_error("Expected ':' in JSON object");
            }
            obj[std::move(key)] = parse_value();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return JsonValue{std::move(obj)};
    }

    std::string_view s_;
    size_t pos_ = 0;
};

int64_t unix_timestamp_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string next_completion_id() {
    static std::atomic<uint64_t> counter{1};
    return "chatcmpl-onion-" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
}

std::string next_tool_call_id() {
    static std::atomic<uint64_t> counter{1};
    const uint64_t n = counter.fetch_add(1, std::memory_order_relaxed);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "call_%08llx", static_cast<unsigned long long>(n));
    return std::string(buf);
}

std::string json_stringify(const JsonValue& v) {
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_number()) {
        const double d = v.as_number();
        if (!std::isfinite(d)) return "null";
        if (std::floor(d) == d && std::fabs(d) < 9e15) {
            return std::to_string(static_cast<long long>(d));
        }
        std::ostringstream oss;
        oss << d;
        return oss.str();
    }
    if (v.is_string()) {
        return "\"" + json_escape(v.as_string()) + "\"";
    }
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out += ",";
            out += json_stringify(arr[i]);
        }
        out += "]";
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& [k, val] : v.as_object()) {
            if (!first) out += ",";
            first = false;
            out += "\"" + json_escape(k) + "\":" + json_stringify(val);
        }
        out += "}";
        return out;
    }
    return "null";
}

bool is_valid_json_number(std::string_view s) noexcept {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
        if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
    } else if (std::isdigit(static_cast<unsigned char>(s[i]))) {
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    return i == s.size();
}

std::string_view strip_outer_newlines(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == '\n' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

std::string serialize_xml_param_value(std::string_view raw_val) {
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

bool try_parse_qwen_xml_tool_call(std::string_view trimmed, ToolCall& out) {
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

bool try_parse_harmony_tool_call(std::string_view text, ToolCall& out) {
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

bool try_parse_json_tool_call(std::string_view trimmed, ToolCall& out) {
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

using ToolCallExtractor = bool (*)(std::string_view, ToolCall&);
constexpr std::array<ToolCallExtractor, 3> kToolCallExtractors = {
    try_parse_qwen_xml_tool_call,
    try_parse_harmony_tool_call,
    try_parse_json_tool_call,
};

bool try_parse_tool_call(std::string_view inner, ToolCall& out) {
    const std::string trimmed = trim_ascii(inner);
    if (trimmed.empty()) return false;
    for (ToolCallExtractor extract : kToolCallExtractors) {
        if (extract(trimmed, out)) {
            return true;
        }
    }
    return false;
}

std::string format_tool_calls_json(const std::vector<ToolCall>& calls) {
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

bool is_strict_prefix(std::string_view prefix, std::string_view full) noexcept {
    return prefix.size() < full.size() && full.substr(0, prefix.size()) == prefix;
}

std::string decode_chat_piece(const GgufTokenizer& tok, int32_t id) {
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

std::string make_user_preview(std::string_view text, size_t max_chars = 80) {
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

size_t find_balanced_json_end(std::string_view s) noexcept {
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

}  // namespace

AssistantStreamParser::AssistantStreamParser(std::vector<std::string> allowed_tools,
                                             bool verbose,
                                             ReasoningFormat reasoning_format)
    : tools_active_(!allowed_tools.empty())
    , verbose_(verbose)
    , reasoning_format_(reasoning_format) {
    for (auto& name : allowed_tools) {
        if (!name.empty()) {
            allowed_tools_.insert(std::move(name));
        }
    }
}

bool AssistantStreamParser::is_allowed_tool_name(std::string_view name) const {
    if (name.empty() || to_lower_ascii(name) == "none") {
        return false;
    }
    if (allowed_tools_.empty()) {
        return true;
    }
    return allowed_tools_.find(std::string(name)) != allowed_tools_.end();
}

std::vector<StreamDeltaEvent> AssistantStreamParser::feed(std::string_view chunk) {
    constexpr std::string_view kThinkOpen = "<think>";
    constexpr std::string_view kThinkClose = "</think>";
    constexpr std::string_view kToolOpen = "<tool_call>";
    constexpr std::string_view kToolClose = "</tool_call>";

    constexpr std::string_view kHarmonyOpenMarkers[] = {
        "<|start|>assistant<|channel|>analysis<|message|>",
        "<|channel|>analysis<|message|>",
        "<|channel|>analysis",
    };
    constexpr std::string_view kHarmonyFinalMarkers[] = {
        "<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|end|><|start|>assistant<|channel|>final",
        "<|start|>assistant<|channel|>final<|message|>",
        "<|channel|>final<|message|>",
        "<|channel|>final",
    };
    constexpr std::string_view kHarmonyCommentaryMarkers[] = {
        "<|end|><|start|>assistant<|channel|>commentary ",
        "<|start|>assistant<|channel|>commentary ",
        "<|channel|>commentary ",
    };
    constexpr std::string_view kHarmonyAllPrefixes[] = {
        "<|start|>assistant<|channel|>analysis<|message|>",
        "<|channel|>analysis<|message|>",
        "<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|start|>assistant<|channel|>final<|message|>",
        "<|channel|>final<|message|>",
        "<|end|><|start|>assistant<|channel|>commentary ",
        "<|start|>assistant<|channel|>commentary ",
        "<|channel|>commentary ",
    };

    const bool parse_reasoning = (reasoning_format_ == ReasoningFormat::DeepSeek);

    std::vector<StreamDeltaEvent> events;
    buf_.append(chunk);

    auto emit_text = [&](StreamDeltaEvent::Kind kind, std::string_view txt) {
        if (txt.empty()) return;
        if (!events.empty() && events.back().kind == kind) {
            events.back().text.append(txt);
        } else {
            StreamDeltaEvent ev;
            ev.kind = kind;
            ev.text.assign(txt);
            events.push_back(std::move(ev));
        }
    };

    while (!buf_.empty()) {
        if (mode_ == Mode::Content) {
            if (trim_next_content_ws_) {
                size_t k = 0;
                while (k < buf_.size() && (buf_[k] == '\n' || buf_[k] == '\r')) {
                    ++k;
                }
                if (k > 0) {
                    buf_.erase(0, k);
                }
                if (!buf_.empty()) {
                    trim_next_content_ws_ = false;
                } else {
                    break;
                }
            }

            const size_t trigger = tools_active_
                                       ? buf_.find_first_of("<{`")
                                       : buf_.find('<');
            if (trigger == std::string::npos) {
                emit_text(StreamDeltaEvent::Kind::Content, buf_);
                buf_.clear();
                break;
            }
            if (trigger > 0) {
                emit_text(StreamDeltaEvent::Kind::Content, std::string_view(buf_).substr(0, trigger));
                buf_.erase(0, trigger);
            }
            if (buf_[0] == '<') {
                if (parse_reasoning && buf_.starts_with(kThinkOpen)) {
                    buf_.erase(0, kThinkOpen.size());
                    mode_ = Mode::Reasoning;
                    if (verbose_) {
                        std::cerr << "[State -> REASONING]\n" << std::flush;
                    }
                    continue;
                }
                if (parse_reasoning && buf_.starts_with(kThinkClose)) {
                    buf_.erase(0, kThinkClose.size());
                    trim_next_content_ws_ = true;
                    reasoning_closed_ = true;
                    continue;
                }
                if (parse_reasoning) {
                    bool matched_harmony_open = false;
                    bool wait_harmony_message = false;
                    for (const auto marker : kHarmonyOpenMarkers) {
                        if (buf_.starts_with(marker)) {
                            if (marker == "<|channel|>analysis") {
                                const std::string_view rem = std::string_view(buf_).substr(marker.size());
                                if (rem.empty() || is_strict_prefix(rem, "<|message|>")) {
                                    wait_harmony_message = true;
                                    break;
                                }
                            }
                            buf_.erase(0, marker.size());
                            mode_ = Mode::Reasoning;
                            if (verbose_) {
                                std::cerr << "[State -> REASONING (harmony)]\n" << std::flush;
                            }
                            matched_harmony_open = true;
                            break;
                        }
                    }
                    if (wait_harmony_message) {
                        break;
                    }
                    if (matched_harmony_open) {
                        continue;
                    }
                    bool matched_harmony_final = false;
                    for (const auto marker : kHarmonyFinalMarkers) {
                        if (buf_.starts_with(marker)) {
                            if (marker == "<|channel|>final" || marker == "<|end|><|start|>assistant<|channel|>final") {
                                const std::string_view rem = std::string_view(buf_).substr(marker.size());
                                if (rem.empty() || is_strict_prefix(rem, "<|message|>")) {
                                    wait_harmony_message = true;
                                    break;
                                }
                            }
                            buf_.erase(0, marker.size());
                            matched_harmony_final = true;
                            break;
                        }
                    }
                    if (wait_harmony_message) {
                        break;
                    }
                    if (matched_harmony_final) {
                        continue;
                    }
                }
                bool matched_harmony_commentary = false;
                for (const auto marker : kHarmonyCommentaryMarkers) {
                    if (buf_.starts_with(marker)) {
                        buf_.erase(0, marker.size());
                        mode_ = Mode::HarmonyToolCall;
                        matched_harmony_commentary = true;
                        break;
                    }
                }
                if (matched_harmony_commentary) {
                    continue;
                }
                if (buf_.starts_with(kToolOpen)) {
                    buf_.erase(0, kToolOpen.size());
                    mode_ = Mode::ToolCall;
                    continue;
                }
                bool wait_prefix = is_strict_prefix(buf_, kToolOpen);
                if (parse_reasoning && !wait_prefix) {
                    if (is_strict_prefix(buf_, kThinkOpen) || is_strict_prefix(buf_, kThinkClose)) {
                        wait_prefix = true;
                    } else {
                        for (const auto marker : kHarmonyAllPrefixes) {
                            if (is_strict_prefix(buf_, marker)) {
                                wait_prefix = true;
                                break;
                            }
                        }
                    }
                }
                if (wait_prefix) {
                    break;
                }
                emit_text(StreamDeltaEvent::Kind::Content, "<");
                buf_.erase(0, 1);
            } else if (buf_[0] == '{') {
                // Quick check: if first non-ws char after '{' is not '"' or '}', it's not a JSON object.
                size_t p = 1;
                while (p < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[p]))) {
                    ++p;
                }
                if (p == buf_.size()) {
                    break;
                }
                if (buf_[p] != '"' && buf_[p] != '}') {
                    emit_text(StreamDeltaEvent::Kind::Content, "{");
                    buf_.erase(0, 1);
                    continue;
                }
                const size_t end_idx = find_balanced_json_end(buf_);
                if (end_idx == std::string_view::npos) {
                    break;
                }
                const std::string json_str = buf_.substr(0, end_idx + 1);
                buf_.erase(0, end_idx + 1);
                ToolCall tc;
                if (try_parse_tool_call(json_str, tc)) {
                    if (is_allowed_tool_name(tc.name)) {
                        if (verbose_) {
                            std::cerr << "[Tool Call] accepted: " << tc.name << "\n" << std::flush;
                        }
                        StreamDeltaEvent ev;
                        ev.kind = StreamDeltaEvent::Kind::ToolCall;
                        ev.tool_index = tool_call_count_++;
                        ev.tool_call = std::move(tc);
                        events.push_back(std::move(ev));
                    } else {
                        if (verbose_) {
                            std::cerr << "[Tool Call] rejected (not in whitelist): " << tc.name << "\n" << std::flush;
                        }
                        if (to_lower_ascii(tc.name) != "none") {
                            emit_text(StreamDeltaEvent::Kind::Content, json_str);
                        }
                    }
                    trim_next_content_ws_ = true;
                } else {
                    emit_text(StreamDeltaEvent::Kind::Content, json_str);
                }
            } else {  // buf_[0] == '`'
                constexpr std::string_view kFence = "```";
                if (is_strict_prefix(buf_, kFence)) {
                    break;
                }
                if (!buf_.starts_with(kFence)) {
                    emit_text(StreamDeltaEvent::Kind::Content, "`");
                    buf_.erase(0, 1);
                    continue;
                }
                const size_t nl_pos = buf_.find('\n', kFence.size());
                if (nl_pos == std::string::npos) {
                    if (buf_.size() < 16) {
                        break;
                    }
                    emit_text(StreamDeltaEvent::Kind::Content, kFence);
                    buf_.erase(0, kFence.size());
                    continue;
                }
                const std::string lang = to_lower_ascii(trim_ascii(
                    std::string_view(buf_).substr(kFence.size(), nl_pos - kFence.size())));
                if (!lang.empty() && lang != "json") {
                    emit_text(StreamDeltaEvent::Kind::Content, std::string_view(buf_).substr(0, nl_pos + 1));
                    buf_.erase(0, nl_pos + 1);
                    continue;
                }
                size_t body_start = nl_pos + 1;
                while (body_start < buf_.size() &&
                       std::isspace(static_cast<unsigned char>(buf_[body_start]))) {
                    ++body_start;
                }
                if (body_start == buf_.size()) {
                    break;
                }
                if (buf_[body_start] != '{') {
                    emit_text(StreamDeltaEvent::Kind::Content, std::string_view(buf_).substr(0, body_start));
                    buf_.erase(0, body_start);
                    continue;
                }
                const size_t close_pos = buf_.find(kFence, body_start);
                if (close_pos == std::string::npos) {
                    break;
                }
                const std::string inner = buf_.substr(nl_pos + 1, close_pos - (nl_pos + 1));
                const std::string full_block = buf_.substr(0, close_pos + kFence.size());
                buf_.erase(0, close_pos + kFence.size());
                ToolCall tc;
                if (try_parse_tool_call(inner, tc)) {
                    if (is_allowed_tool_name(tc.name)) {
                        if (verbose_) {
                            std::cerr << "[Tool Call] accepted: " << tc.name << "\n" << std::flush;
                        }
                        StreamDeltaEvent ev;
                        ev.kind = StreamDeltaEvent::Kind::ToolCall;
                        ev.tool_index = tool_call_count_++;
                        ev.tool_call = std::move(tc);
                        events.push_back(std::move(ev));
                    } else {
                        if (verbose_) {
                            std::cerr << "[Tool Call] rejected (not in whitelist): " << tc.name << "\n" << std::flush;
                        }
                        if (to_lower_ascii(tc.name) != "none") {
                            emit_text(StreamDeltaEvent::Kind::Content, full_block);
                        }
                    }
                    trim_next_content_ws_ = true;
                } else {
                    emit_text(StreamDeltaEvent::Kind::Content, full_block);
                }
            }
        } else if (mode_ == Mode::Reasoning) {
            const size_t lt = buf_.find('<');
            if (lt == std::string::npos) {
                emit_text(StreamDeltaEvent::Kind::ReasoningContent, buf_);
                buf_.clear();
                break;
            }
            if (lt > 0) {
                emit_text(StreamDeltaEvent::Kind::ReasoningContent, std::string_view(buf_).substr(0, lt));
                buf_.erase(0, lt);
            }
            if (buf_.starts_with(kThinkClose)) {
                buf_.erase(0, kThinkClose.size());
                mode_ = Mode::Content;
                trim_next_content_ws_ = true;
                if (verbose_) {
                    std::cerr << "[State -> CONTENT]\n" << std::flush;
                }
                continue;
            }
            bool matched_harmony_close = false;
            bool wait_harmony_close_msg = false;
            for (const auto marker : kHarmonyFinalMarkers) {
                if (buf_.starts_with(marker)) {
                    if (marker == "<|channel|>final" || marker == "<|end|><|start|>assistant<|channel|>final") {
                        const std::string_view rem = std::string_view(buf_).substr(marker.size());
                        if (rem.empty() || is_strict_prefix(rem, "<|message|>")) {
                            wait_harmony_close_msg = true;
                            break;
                        }
                    }
                    buf_.erase(0, marker.size());
                    mode_ = Mode::Content;
                    trim_next_content_ws_ = true;
                    if (verbose_) {
                        std::cerr << "[State -> CONTENT (harmony)]\n" << std::flush;
                    }
                    matched_harmony_close = true;
                    break;
                }
            }
            if (wait_harmony_close_msg) {
                break;
            }
            if (matched_harmony_close) {
                continue;
            }
            bool matched_harmony_commentary = false;
            for (const auto marker : kHarmonyCommentaryMarkers) {
                if (buf_.starts_with(marker)) {
                    buf_.erase(0, marker.size());
                    mode_ = Mode::HarmonyToolCall;
                    matched_harmony_commentary = true;
                    break;
                }
            }
            if (matched_harmony_commentary) {
                continue;
            }
            bool wait_close_prefix = is_strict_prefix(buf_, kThinkClose);
            if (!wait_close_prefix) {
                for (const auto marker : kHarmonyAllPrefixes) {
                    if (is_strict_prefix(buf_, marker)) {
                        wait_close_prefix = true;
                        break;
                    }
                }
            }
            if (wait_close_prefix) {
                break;
            }
            emit_text(StreamDeltaEvent::Kind::ReasoningContent, "<");
            buf_.erase(0, 1);
        } else if (mode_ == Mode::HarmonyToolCall) {
            constexpr std::string_view kCallEnd = "<|call|>";
            constexpr std::string_view kEndTok = "<|end|>";
            size_t close_pos = buf_.find(kCallEnd);
            size_t close_len = kCallEnd.size();
            if (close_pos == std::string::npos) {
                close_pos = buf_.find(kEndTok);
                close_len = kEndTok.size();
            }
            if (close_pos == std::string::npos) {
                break;
            }
            const std::string inner = buf_.substr(0, close_pos);
            buf_.erase(0, close_pos + close_len);
            mode_ = Mode::Content;
            trim_next_content_ws_ = true;

            ToolCall tc;
            if (try_parse_harmony_tool_call(inner, tc)) {
                if (is_allowed_tool_name(tc.name)) {
                    if (verbose_) {
                        std::cerr << "[Tool Call] accepted (harmony): " << tc.name << "\n" << std::flush;
                    }
                    StreamDeltaEvent ev;
                    ev.kind = StreamDeltaEvent::Kind::ToolCall;
                    ev.tool_index = tool_call_count_++;
                    ev.tool_call = std::move(tc);
                    events.push_back(std::move(ev));
                }
            } else {
                emit_text(StreamDeltaEvent::Kind::Content, inner);
            }
        } else {  // Mode::ToolCall
            const size_t close_pos = buf_.find(kToolClose);
            if (close_pos == std::string::npos) {
                break;
            }
            const std::string inner = buf_.substr(0, close_pos);
            buf_.erase(0, close_pos + kToolClose.size());
            mode_ = Mode::Content;
            trim_next_content_ws_ = true;

            ToolCall tc;
            if (try_parse_tool_call(inner, tc)) {
                if (is_allowed_tool_name(tc.name)) {
                    if (verbose_) {
                        std::cerr << "[Tool Call] accepted: " << tc.name << "\n" << std::flush;
                    }
                    StreamDeltaEvent ev;
                    ev.kind = StreamDeltaEvent::Kind::ToolCall;
                    ev.tool_index = tool_call_count_++;
                    ev.tool_call = std::move(tc);
                    events.push_back(std::move(ev));
                } else {
                    if (verbose_) {
                        std::cerr << "[Tool Call] rejected (not in whitelist): " << tc.name << "\n" << std::flush;
                    }
                    if (to_lower_ascii(tc.name) != "none") {
                        emit_text(StreamDeltaEvent::Kind::Content,
                                  std::string(kToolOpen) + inner + std::string(kToolClose));
                    }
                }
            } else {
                emit_text(StreamDeltaEvent::Kind::Content,
                          std::string(kToolOpen) + inner + std::string(kToolClose));
            }
        }
    }

    return events;
}

std::vector<StreamDeltaEvent> AssistantStreamParser::finish() {
    std::vector<StreamDeltaEvent> events;
    if (buf_.empty()) {
        return events;
    }
    if (mode_ == Mode::Reasoning) {
        StreamDeltaEvent ev;
        ev.kind = StreamDeltaEvent::Kind::ReasoningContent;
        ev.text = std::move(buf_);
        events.push_back(std::move(ev));
    } else if (mode_ == Mode::HarmonyToolCall) {
        ToolCall tc;
        if (try_parse_harmony_tool_call(buf_, tc) && is_allowed_tool_name(tc.name)) {
            StreamDeltaEvent ev;
            ev.kind = StreamDeltaEvent::Kind::ToolCall;
            ev.tool_index = tool_call_count_++;
            ev.tool_call = std::move(tc);
            events.push_back(std::move(ev));
        } else {
            StreamDeltaEvent ev;
            ev.kind = StreamDeltaEvent::Kind::Content;
            ev.text = std::move(buf_);
            events.push_back(std::move(ev));
        }
    } else if (mode_ == Mode::ToolCall) {
        ToolCall tc;
        if (try_parse_tool_call(buf_, tc)) {
            if (is_allowed_tool_name(tc.name)) {
                if (verbose_) {
                    std::cerr << "[Tool Call] accepted: " << tc.name << "\n" << std::flush;
                }
                StreamDeltaEvent ev;
                ev.kind = StreamDeltaEvent::Kind::ToolCall;
                ev.tool_index = tool_call_count_++;
                ev.tool_call = std::move(tc);
                events.push_back(std::move(ev));
            } else {
                if (verbose_) {
                    std::cerr << "[Tool Call] rejected (not in whitelist): " << tc.name << "\n" << std::flush;
                }
                if (to_lower_ascii(tc.name) != "none") {
                    StreamDeltaEvent ev;
                    ev.kind = StreamDeltaEvent::Kind::Content;
                    ev.text = "<tool_call>" + buf_;
                    events.push_back(std::move(ev));
                }
            }
        } else {
            StreamDeltaEvent ev;
            ev.kind = StreamDeltaEvent::Kind::Content;
            ev.text = "<tool_call>" + buf_;
            events.push_back(std::move(ev));
        }
    } else {
        StreamDeltaEvent ev;
        ev.kind = StreamDeltaEvent::Kind::Content;
        ev.text = std::move(buf_);
        events.push_back(std::move(ev));
    }
    buf_.clear();
    return events;
}

namespace {

ParsedAssistantOutput parse_assistant_output_impl(std::string_view raw,
                                                AssistantStreamParser& parser,
                                                ReasoningFormat reasoning_format) {
    ParsedAssistantOutput out;

    auto evs = parser.feed(raw);
    auto tail = parser.finish();
    evs.insert(evs.end(), std::make_move_iterator(tail.begin()), std::make_move_iterator(tail.end()));

    for (const auto& ev : evs) {
        switch (ev.kind) {
            case StreamDeltaEvent::Kind::Content:
                out.content += ev.text;
                break;
            case StreamDeltaEvent::Kind::ReasoningContent:
                out.reasoning_content += ev.text;
                out.has_reasoning = true;
                break;
            case StreamDeltaEvent::Kind::ToolCall:
                out.tool_calls.push_back(ev.tool_call);
                break;
        }
    }
    if (reasoning_format == ReasoningFormat::DeepSeek &&
        (raw.find("<think>") != std::string_view::npos ||
         raw.find("<|channel|>analysis") != std::string_view::npos)) {
        out.has_reasoning = true;
    }

    if (out.has_reasoning || !out.tool_calls.empty()) {
        out.content = trim_ascii(out.content);
    }
    if (!out.has_reasoning && reasoning_format == ReasoningFormat::DeepSeek) {
        constexpr std::string_view kClose = "</think>";
        const size_t close_pos = raw.find(kClose);
        if (close_pos != std::string_view::npos && raw.substr(0, close_pos).find("<think>") == std::string_view::npos) {
            out.has_reasoning = true;
            out.reasoning_content.assign(raw.substr(0, close_pos));
            std::string_view after = raw.substr(close_pos + kClose.size());
            while (!after.empty() && (after.front() == '\n' || after.front() == '\r')) {
                after.remove_prefix(1);
            }
            out.content.assign(after);
        }
    }
    return out;
}

}  // namespace

ParsedAssistantOutput parse_assistant_output(std::string_view raw,
                                             bool tools_active,
                                             ReasoningFormat reasoning_format) {
    AssistantStreamParser parser(tools_active, false, reasoning_format);
    return parse_assistant_output_impl(raw, parser, reasoning_format);
}

ParsedAssistantOutput parse_assistant_output(std::string_view raw,
                                             const std::vector<std::string>& allowed_tools,
                                             ReasoningFormat reasoning_format) {
    AssistantStreamParser parser(allowed_tools, false, reasoning_format);
    return parse_assistant_output_impl(raw, parser, reasoning_format);
}

HttpServer::HttpServer(ServerConfig cfg, DoubleBufferedPipeline& pipeline, const GgufTokenizer& tokenizer)
    : cfg_(std::move(cfg))
    , pipeline_(pipeline)
    , tokenizer_(tokenizer) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::RequestScheduler::configure(size_t max_concurrent, size_t max_queue_size) {
    std::lock_guard<std::mutex> lock(mtx_);
    max_concurrent_ = std::clamp<size_t>(max_concurrent, 1, 16);
    max_queue_size_ = max_queue_size;
    stopped_ = false;
    active_ = 0;
    queue_.clear();
}

bool HttpServer::RequestScheduler::try_enqueue(QueuedRequest&& item, size_t& out_active, size_t& out_queued) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (stopped_) {
        out_active = active_;
        out_queued = queue_.size();
        return false;
    }
    if (queue_.size() >= max_queue_size_) {
        out_active = active_;
        out_queued = queue_.size();
        return false;
    }
    queue_.push_back(std::move(item));
    out_active = active_;
    out_queued = queue_.size();
    cv_.notify_one();
    return true;
}

bool HttpServer::RequestScheduler::dequeue(std::stop_token stoken, QueuedRequest& out_item) {
    std::unique_lock<std::mutex> lock(mtx_);
    cv_.wait(lock, [&] {
        return stopped_ || stoken.stop_requested() || (!queue_.empty() && active_ < max_concurrent_);
    });
    if (stopped_ || stoken.stop_requested() || queue_.empty()) {
        return false;
    }
    out_item = std::move(queue_.front());
    queue_.pop_front();
    ++active_;
    return true;
}

void HttpServer::RequestScheduler::release_slot() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (active_ > 0) {
        --active_;
    }
    cv_.notify_one();
}

void HttpServer::RequestScheduler::shutdown() {
    std::lock_guard<std::mutex> lock(mtx_);
    stopped_ = true;
    queue_.clear();
    cv_.notify_all();
}

void HttpServer::RequestScheduler::reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    stopped_ = false;
    queue_.clear();
    active_ = 0;
}

size_t HttpServer::RequestScheduler::active_count() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_;
}

size_t HttpServer::RequestScheduler::queued_count() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return queue_.size();
}

bool HttpServer::is_client_disconnected(int fd) noexcept {
    if (fd < 0) {
        return true;
    }
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDHUP | POLLERR | POLLHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc < 0) {
        return errno != EINTR;
    }
    if (rc == 0) {
        return false;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) {
        return true;
    }
    if (pfd.revents & POLLIN) {
        char peek_byte = 0;
        const ssize_t n = ::recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) {
            return true;
        }
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return true;
        }
    }
    return false;
}

void HttpServer::start() {
    if (running_.load(std::memory_order_acquire)) {
        return;
    }

    UniqueFd wakeup(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
    if (!wakeup) {
        throw std::runtime_error("HttpServer: eventfd() failed: " + std::string(std::strerror(errno)));
    }

    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    const std::string port_str = std::to_string(cfg_.port);
    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(cfg_.host.empty() ? nullptr : cfg_.host.c_str(),
                                  port_str.c_str(), &hints, &res);
    if (gai != 0 || res == nullptr) {
        throw std::runtime_error("HttpServer: getaddrinfo() failed: " + std::string(::gai_strerror(gai)));
    }

    UniqueFd listen_fd;
    int last_errno = 0;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        UniqueFd fd(::socket(p->ai_family, p->ai_socktype | SOCK_CLOEXEC, p->ai_protocol));
        if (!fd) {
            last_errno = errno;
            continue;
        }
        int opt = 1;
        ::setsockopt(fd.get(), SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (::bind(fd.get(), p->ai_addr, p->ai_addrlen) == 0) {
            listen_fd = std::move(fd);
            break;
        }
        last_errno = errno;
    }
    ::freeaddrinfo(res);

    if (!listen_fd) {
        throw std::runtime_error("HttpServer: bind() failed on " + cfg_.host + ":" + port_str +
                                 ": " + std::string(std::strerror(last_errno)));
    }

    if (::listen(listen_fd.get(), cfg_.backlog) != 0) {
        throw std::runtime_error("HttpServer: listen() failed: " + std::string(std::strerror(errno)));
    }

    struct sockaddr_storage addr {};
    socklen_t addrlen = sizeof(addr);
    if (::getsockname(listen_fd.get(), reinterpret_cast<struct sockaddr*>(&addr), &addrlen) == 0) {
        if (addr.ss_family == AF_INET) {
            bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in*>(&addr)->sin_port);
        } else if (addr.ss_family == AF_INET6) {
            bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in6*>(&addr)->sin6_port);
        }
    }

    listen_fd_ = std::move(listen_fd);
    wakeup_fd_ = std::move(wakeup);

    active_kv_cache_dir_.clear();
    kv_cache_dir_mbps_ = 0.0;
    kv_model_key_ = pipeline_.index().hparams().arch + ":" +
                    std::to_string(pipeline_.index().hparams().n_layers) + ":" +
                    std::to_string(pipeline_.ctx_size()) + ":" +
                    std::to_string(static_cast<int>(pipeline_.kv_type()));

    if (cfg_.prefix_cache && cfg_.kv_cache_dir != "none" && !cfg_.kv_cache_dir.empty()) {
        std::string candidate_dir;
        if (cfg_.kv_cache_dir == "auto") {
            std::error_code ec;
            if (std::filesystem::exists("/dev/shm", ec) && !ec) {
                candidate_dir = "/dev/shm/onion-gguf-kv";
            }
        } else {
            candidate_dir = cfg_.kv_cache_dir;
        }
        if (!candidate_dir.empty()) {
            const double mbps = probe_storage_read_mbps(candidate_dir);
            if (mbps >= 80.0) {
                const auto& hp = pipeline_.index().hparams();
                active_kv_cache_dir_ = resolve_model_kv_cache_dir(
                    candidate_dir, cfg_.model_id, hp.arch,
                    hp.n_vocab, hp.n_layers, hp.n_embd, hp.n_head_kv, pipeline_.kv_type());
                std::error_code dir_ec;
                std::filesystem::create_directories(active_kv_cache_dir_, dir_ec);
                kv_cache_dir_mbps_ = mbps;
                if (cfg_.clear_cache_on_start) {
                    const size_t cleared = clear_kv_snapshot_dir(active_kv_cache_dir_);
                    if (cfg_.verbose) {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[KV Cache Dir] --clear-cache removed " << cleared
                                  << " persisted file(s) from " << active_kv_cache_dir_ << "\n" << std::flush;
                    }
                }
                KvSnapshot loaded;
                if (load_kv_snapshot_file(active_kv_cache_dir_, kv_model_key_ + ":tools", loaded)) {
                    pinned_slot_ = std::move(loaded);
                    pinned_has_tools_ = true;
                    if (cfg_.verbose) {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[KV Cache Dir] restored Pinned Slot #0 (tools, " << pinned_slot_.tokens.size()
                                  << " tokens) from " << active_kv_cache_dir_
                                  << " (" << std::fixed << std::setprecision(1) << mbps << " MB/s)\n" << std::flush;
                    }
                } else if (load_kv_snapshot_file(active_kv_cache_dir_, kv_model_key_, loaded)) {
                    pinned_slot_ = std::move(loaded);
                    pinned_has_tools_ = false;
                    if (cfg_.verbose) {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[KV Cache Dir] restored Pinned Slot #0 (" << pinned_slot_.tokens.size()
                                  << " tokens) from " << active_kv_cache_dir_
                                  << " (" << std::fixed << std::setprecision(1) << mbps << " MB/s)\n" << std::flush;
                    }
                } else if (cfg_.verbose) {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[KV Cache Dir] enabled: " << active_kv_cache_dir_
                              << " (" << std::fixed << std::setprecision(1) << mbps << " MB/s)\n" << std::flush;
                }
            } else if (cfg_.verbose) {
                std::cerr << "[KV Cache Dir] disabled (" << candidate_dir << " read speed "
                          << std::fixed << std::setprecision(1) << mbps
                          << " MB/s < 80.0 MB/s threshold)\n" << std::flush;
            }
        }
    }

    const size_t n_workers = std::clamp<size_t>(cfg_.max_concurrent, 1, 16);
    scheduler_.configure(n_workers, cfg_.max_queue_size);
    running_.store(true, std::memory_order_release);

    worker_threads_.clear();
    worker_threads_.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        worker_threads_.emplace_back([this](std::stop_token stoken) {
            worker_loop(stoken);
        });
    }

    accept_thread_ = std::jthread([this](std::stop_token stoken) {
        accept_loop(stoken);
    });
}

void HttpServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        scheduler_.shutdown();
        if (accept_thread_.joinable()) {
            accept_thread_.request_stop();
            accept_thread_.join();
        }
        for (auto& wt : worker_threads_) {
            if (wt.joinable()) {
                wt.request_stop();
                wt.join();
            }
        }
        worker_threads_.clear();
        listen_fd_.reset();
        wakeup_fd_.reset();
        return;
    }

    if (accept_thread_.joinable()) {
        accept_thread_.request_stop();
    }
    if (wakeup_fd_.valid()) {
        const uint64_t val = 1;
        const ssize_t ignored = ::write(wakeup_fd_.get(), &val, sizeof(val));
        (void)ignored;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    scheduler_.shutdown();
    for (auto& wt : worker_threads_) {
        if (wt.joinable()) {
            wt.request_stop();
            wt.join();
        }
    }
    worker_threads_.clear();
    listen_fd_.reset();
    wakeup_fd_.reset();
}

void HttpServer::worker_loop(std::stop_token stoken) {
    while (!stoken.stop_requested() && running_.load(std::memory_order_acquire)) {
        QueuedRequest item;
        if (!scheduler_.dequeue(stoken, item)) {
            break;
        }
        {
            struct SlotGuard {
                RequestScheduler& sched;
                ~SlotGuard() { sched.release_slot(); }
            } slot_guard{scheduler_};

            if (cfg_.queue_timeout_ms > 0) {
                const auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - item.enqueued_at).count();
                if (static_cast<size_t>(std::max<int64_t>(0, waited_ms)) > cfg_.queue_timeout_ms) {
                    {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[HTTP] id=" << item.req_id << " " << item.req.method << " " << item.req.path
                                  << " | status=503 (queue timeout " << waited_ms << " ms)\n" << std::flush;
                    }
                    send_error_with_type(item.client_fd.get(), 503, "Service Unavailable",
                                         "Request timed out waiting in queue", "timeout_error");
                    continue;
                }
            }
            if (is_client_disconnected(item.client_fd.get())) {
                {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[HTTP] id=" << item.req_id << " " << item.req.method << " " << item.req.path
                              << " | status=aborted (client disconnected while queued)\n" << std::flush;
                }
                continue;
            }

            if (item.req.path == "/v1/chat/completions") {
                handle_chat_completions(item.client_fd.get(), item.req, item.req_id);
            } else if (item.req.path == "/v1/completions") {
                handle_completions(item.client_fd.get(), item.req, item.req_id);
            }
        }

        // Between turns (when completely idle), promote hot RAM/disk experts into cold VRAM slots.
        if (pipeline_.is_dynamic_expert_cache_enabled() &&
            scheduler_.active_count() == 0 &&
            scheduler_.queued_count() == 0) {
            std::unique_lock<std::mutex> lock(inference_mtx_, std::try_to_lock);
            if (lock.owns_lock() &&
                scheduler_.active_count() == 0 &&
                scheduler_.queued_count() == 0) {
                pipeline_.rebalance_hot_experts(32, 2);
            }
        }
    }
}

void HttpServer::accept_loop(std::stop_token stoken) {
    while (!stoken.stop_requested() && running_.load(std::memory_order_acquire)) {
        struct pollfd fds[2] {};
        fds[0].fd = listen_fd_.get();
        fds[0].events = POLLIN;
        fds[1].fd = wakeup_fd_.get();
        fds[1].events = POLLIN;

        const int rc = ::poll(fds, 2, 250);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (rc == 0) {
            continue;
        }
        if (fds[1].revents & POLLIN) {
            break;
        }
        if (fds[0].revents & POLLIN) {
            struct sockaddr_storage client_addr {};
            socklen_t client_len = sizeof(client_addr);
            UniqueFd client_fd(::accept4(listen_fd_.get(),
                                         reinterpret_cast<struct sockaddr*>(&client_addr),
                                         &client_len,
                                         SOCK_CLOEXEC));
            if (!client_fd) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                    continue;
                }
                break;
            }
            handle_connection(std::move(client_fd));
        }
    }
}

bool HttpServer::read_http_request(int fd, HttpRequest& req) {
    struct timeval tv {};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (raw.size() < kMaxHeaderBytes) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end != std::string::npos) {
            break;
        }
    }
    if (header_end == std::string::npos) {
        return false;
    }

    const std::string header_block = raw.substr(0, header_end);
    std::istringstream iss(header_block);
    std::string request_line;
    if (!std::getline(iss, request_line)) {
        return false;
    }
    if (!request_line.empty() && request_line.back() == '\r') {
        request_line.pop_back();
    }

    std::istringstream rl_iss(request_line);
    std::string version;
    if (!(rl_iss >> req.method >> req.path >> version)) {
        return false;
    }
    const size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) {
        req.path.resize(qpos);
    }

    std::string line;
    size_t content_length = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = to_lower_ascii(trim_ascii(std::string_view(line).substr(0, colon)));
        const std::string val = trim_ascii(std::string_view(line).substr(colon + 1));
        req.headers[key] = val;
        if (key == "content-length") {
            try {
                content_length = static_cast<size_t>(std::stoull(val));
            } catch (...) {
                return false;
            }
        }
    }

    if (content_length > kMaxBodyBytes) {
        return false;
    }

    const size_t body_start = header_end + 4;
    req.body = raw.substr(body_start);
    while (req.body.size() < content_length) {
        const size_t remaining = content_length - req.body.size();
        const size_t to_read = remaining < sizeof(buf) ? remaining : sizeof(buf);
        const ssize_t n = ::recv(fd, buf, to_read, 0);
        if (n <= 0) {
            return false;
        }
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }

    return true;
}

bool HttpServer::check_auth(const HttpRequest& req) const {
    if (cfg_.api_key.empty()) {
        return true;
    }
    if (req.path.rfind("/v1/", 0) != 0) {
        return true;
    }
    auto it = req.headers.find("authorization");
    if (it == req.headers.end()) {
        return false;
    }
    const std::string expected = "Bearer " + cfg_.api_key;
    return it->second == expected;
}

void HttpServer::enqueue_inference_request(UniqueFd client_fd, HttpRequest req) {
    const uint64_t rid = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    const int raw_fd = client_fd.get();
    const std::string req_method = req.method;
    const std::string req_path = req.path;
    QueuedRequest item{std::move(client_fd), std::move(req), rid, std::chrono::steady_clock::now()};
    size_t active_now = 0;
    size_t queued_now = 0;
    if (!scheduler_.try_enqueue(std::move(item), active_now, queued_now)) {
        {
            std::lock_guard<std::mutex> lck(log_mtx_);
            std::cerr << "[HTTP] id=" << rid << " " << req_method << " " << req_path
                      << " | status=429 (queue full: active=" << active_now
                      << "/" << scheduler_.max_concurrent() << ", queued=" << queued_now
                      << "/" << scheduler_.max_queue_size() << ")\n" << std::flush;
        }
        send_error_with_type(raw_fd, 429, "Too Many Requests", "Server queue full", "rate_limit_error");
        return;
    }
    if (cfg_.verbose) {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[Queue] enqueued id=" << rid
                  << " | active=" << active_now << "/" << scheduler_.max_concurrent()
                  << " | queued=" << queued_now << "/" << scheduler_.max_queue_size() << "\n"
                  << std::flush;
    }
}

void HttpServer::handle_connection(UniqueFd client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd.get(), req)) {
        send_error(client_fd.get(), 400, "Bad Request", "Malformed HTTP request");
        return;
    }

    if (req.method == "OPTIONS") {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n" +
            cors_headers() +
            "Connection: close\r\n"
            "Content-Length: 0\r\n\r\n";
        send_all(client_fd.get(), resp);
        return;
    }

    if (!check_auth(req)) {
        send_error(client_fd.get(), 401, "Unauthorized", "Invalid or missing API key");
        return;
    }

    struct RouteEntry {
        std::string_view method;
        std::string_view path;
        void (*dispatch)(HttpServer&, UniqueFd, HttpRequest);
    };
    static constexpr std::array<RouteEntry, 6> kRoutes = {{
        {"GET",  "/health",              [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_health(fd.get()); }},
        {"GET",  "/v1/models",           [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_models(fd.get()); }},
        {"GET",  "/v1/cache/stats",      [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_cache_stats(fd.get()); }},
        {"POST", "/v1/cache/clear",      [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_cache_clear(fd.get()); }},
        {"POST", "/v1/chat/completions", [](HttpServer& s, UniqueFd fd, HttpRequest r) { s.enqueue_inference_request(std::move(fd), std::move(r)); }},
        {"POST", "/v1/completions",      [](HttpServer& s, UniqueFd fd, HttpRequest r) { s.enqueue_inference_request(std::move(fd), std::move(r)); }},
    }};

    for (const auto& route : kRoutes) {
        if (req.method == route.method && req.path == route.path) {
            route.dispatch(*this, std::move(client_fd), std::move(req));
            return;
        }
    }
    send_error(client_fd.get(), 404, "Not Found", "Unknown endpoint: " + req.path);
}

void HttpServer::handle_health(int fd) {
    const std::string json =
        std::string("{\"status\":\"ok\",\"backend\":\"") +
        json_escape(pipeline_.backend_name()) +
        "\",\"pinned_layers\":" + std::to_string(pipeline_.pinned_layers()) +
        ",\"total_layers\":" + std::to_string(pipeline_.index().hparams().n_layers) +
        ",\"active_requests\":" + std::to_string(scheduler_.active_count()) +
        ",\"max_concurrent\":" + std::to_string(scheduler_.max_concurrent()) +
        ",\"queued_requests\":" + std::to_string(scheduler_.queued_count()) +
        ",\"max_queue_size\":" + std::to_string(scheduler_.max_queue_size()) +
        ",\"unified_kv\":" + (cfg_.unified_kv ? "true" : "false") +
        ",\"kv_checkpoints\":" + std::to_string(cfg_.kv_checkpoints) + "}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::handle_models(int fd) {
    const std::string json =
        std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") +
        json_escape(cfg_.model_id) +
        "\",\"object\":\"model\",\"owned_by\":\"onion-gguf\"}]}";
    send_json_response(fd, 200, "OK", json);
}

size_t HttpServer::pinned_slot_token_count() const {
    return pinned_slot_.tokens.size();
}

bool HttpServer::pinned_slot_has_tools() const {
    return pinned_has_tools_;
}

void HttpServer::handle_cache_stats(int fd) {
    std::lock_guard<std::mutex> lock(inference_mtx_);
    const size_t active_tokens = std::min(cached_prompt_tokens_.size(), pipeline_.kv_cached_token_count());
    const size_t dir_bytes = active_kv_cache_dir_.empty() ? 0 : kv_snapshot_dir_bytes(active_kv_cache_dir_);

    std::ostringstream oss;
    oss << "{"
        << "\"active_tokens\":" << active_tokens
        << ",\"kv_cached_tokens\":" << pipeline_.kv_cached_token_count()
        << ",\"ctx_size\":" << pipeline_.ctx_size()
        << ",\"pinned_slot\":{\"tokens\":" << pinned_slot_.tokens.size()
        << ",\"has_tools\":" << (pinned_has_tools_ ? "true" : "false")
        << ",\"bytes\":" << pinned_slot_.total_bytes() << "}"
        << ",\"prefix_slots\":[";
    for (size_t i = 0; i < prefix_slots_.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"index\":" << i
            << ",\"tokens\":" << prefix_slots_[i].tokens.size()
            << ",\"bytes\":" << prefix_slots_[i].total_bytes() << "}";
    }
    oss << "]"
        << ",\"context_checkpoints\":" << context_checkpoints_.size()
        << ",\"kv_cache_dir\":{\"path\":\"" << json_escape(active_kv_cache_dir_) << "\""
        << ",\"bytes\":" << dir_bytes
        << ",\"read_mbps\":" << std::fixed << std::setprecision(1) << kv_cache_dir_mbps_ << "}"
        << ",\"dynamic_expert_cache\":{\"enabled\":"
        << (pipeline_.is_dynamic_expert_cache_enabled() ? "true" : "false")
        << ",\"vram_experts\":" << pipeline_.expert_vram_count()
        << ",\"ram_experts\":" << pipeline_.expert_ram_count()
        << ",\"total_experts\":" << pipeline_.expert_total_count()
        << ",\"total_swaps\":" << pipeline_.total_expert_swaps() << "}"
        << "}";
    send_json_response(fd, 200, "OK", oss.str());
}

void HttpServer::handle_cache_clear(int fd) {
    if (scheduler_.active_count() > 0 || scheduler_.queued_count() > 0) {
        send_error_with_type(fd, 409, "Conflict", "Cannot clear cache while requests are active or queued",
                             "conflict_error");
        return;
    }
    std::unique_lock<std::mutex> lock(inference_mtx_, std::try_to_lock);
    if (!lock.owns_lock() || scheduler_.active_count() > 0 || scheduler_.queued_count() > 0) {
        send_error_with_type(fd, 409, "Conflict", "Cannot clear cache while inference is in progress",
                             "conflict_error");
        return;
    }

    pipeline_.reset_kv_cache();
    cached_prompt_tokens_.clear();
    context_checkpoints_.clear();
    prefix_slots_.clear();
    pinned_slot_ = KvSnapshot{};
    pinned_has_tools_ = false;
    const size_t files_removed = active_kv_cache_dir_.empty() ? 0 : clear_kv_snapshot_dir(active_kv_cache_dir_);

    {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[Cache] cleared in-memory KV/prefix slots + " << files_removed
                  << " persisted file(s)\n" << std::flush;
    }
    const std::string json =
        std::string("{\"status\":\"cleared\",\"files_removed\":") + std::to_string(files_removed) + "}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::record_context_checkpoint(size_t pos) {
    if (!cfg_.prefix_cache || cfg_.kv_checkpoints == 0 || pos == 0 || !pipeline_.has_recurrent_state()) {
        return;
    }
    if (!context_checkpoints_.empty() && context_checkpoints_.back().pos == pos) {
        return;
    }
    // Thin older checkpoints if > 64 stored to bound RAM usage cleanly
    if (context_checkpoints_.size() >= 64) {
        std::vector<ContextCheckpoint> thinned;
        thinned.reserve(33);
        for (size_t i = 0; i < context_checkpoints_.size(); i += 2) {
            thinned.push_back(std::move(context_checkpoints_[i]));
        }
        context_checkpoints_ = std::move(thinned);
    }
    ContextCheckpoint cp;
    cp.pos = pos;
    cp.recurrent_data = pipeline_.export_recurrent_state();
    if (!cp.recurrent_data.empty()) {
        context_checkpoints_.push_back(std::move(cp));
    }
}

void HttpServer::save_active_prefix_slot() {
    const size_t eff_slots = cfg_.unified_kv ? std::max(cfg_.kv_slots, cfg_.max_concurrent) : cfg_.kv_slots;
    if (!cfg_.prefix_cache || eff_slots <= 1 || !pipeline_.supports_kv_snapshot()) {
        return;
    }
    const size_t active_len = std::min(cached_prompt_tokens_.size(), pipeline_.kv_cached_token_count());
    if (active_len == 0) {
        return;
    }
    // Avoid duplicating an already-saved identical token sequence
    for (auto it = prefix_slots_.begin(); it != prefix_slots_.end(); ++it) {
        if (it->tokens.size() == active_len &&
            std::equal(it->tokens.begin(), it->tokens.end(), cached_prompt_tokens_.begin())) {
            KvSnapshot existing = std::move(*it);
            prefix_slots_.erase(it);
            prefix_slots_.push_back(std::move(existing));
            return;
        }
    }
    KvSnapshot snap = pipeline_.export_kv_snapshot(active_len);
    if (snap.tokens.empty()) {
        return;
    }
    const size_t max_stored = eff_slots - 1;
    while (prefix_slots_.size() >= max_stored && !prefix_slots_.empty()) {
        prefix_slots_.erase(prefix_slots_.begin());
    }
    prefix_slots_.push_back(std::move(snap));
}

size_t HttpServer::prepare_prefix_cache(const std::vector<int32_t>& prompt_ids) {
    if (!cfg_.prefix_cache) {
        cached_prompt_tokens_.clear();
        prefix_slots_.clear();
        pipeline_.reset_kv_cache();
        return 0;
    }

    auto compute_lcp = [](const std::vector<int32_t>& cached, const std::vector<int32_t>& prompt) -> size_t {
        const size_t limit = std::min(cached.size(), prompt.size());
        size_t n = 0;
        while (n < limit && cached[n] == prompt[n]) {
            ++n;
        }
        if (n >= prompt.size() && !prompt.empty()) {
            n = prompt.size() - 1;
        }
        return n;
    };

    const bool has_recurrent = pipeline_.has_recurrent_state();
    // For recurrent (SSM/KDA/DeltaNet) models, a snapshot can only be restored at its exact checkpoint length.
    auto usable_lcp = [&](const KvSnapshot& snap) -> size_t {
        if (snap.tokens.empty()) return 0;
        const size_t lcp = compute_lcp(snap.tokens, prompt_ids);
        if (has_recurrent) {
            return (!snap.recurrent_data.empty() && lcp == snap.tokens.size()) ? lcp : 0;
        }
        return lcp;
    };

    size_t active_lcp = std::min(
        compute_lcp(cached_prompt_tokens_, prompt_ids),
        pipeline_.match_kv_prefix(prompt_ids));

    // For recurrent models (qwen4exp / bailingmoe3), rewind to the latest Context Checkpoint <= active_lcp
    size_t checkpoint_idx = context_checkpoints_.size();
    size_t checkpoint_pos = 0;
    if (has_recurrent && active_lcp < cached_prompt_tokens_.size()) {
        for (size_t i = context_checkpoints_.size(); i > 0; --i) {
            if (context_checkpoints_[i - 1].pos <= active_lcp) {
                checkpoint_idx = i - 1;
                checkpoint_pos = context_checkpoints_[i - 1].pos;
                break;
            }
        }
        active_lcp = checkpoint_pos;
    }

    // Check pinned_slot_ (Slot 0: IDE system+tools prefix, immune to LRU eviction)
    const size_t pinned_lcp = usable_lcp(pinned_slot_);

    size_t best_slot_idx = prefix_slots_.size();
    size_t best_slot_lcp = std::max(active_lcp, pinned_lcp);
    bool use_pinned_slot = (pinned_lcp > active_lcp);

    const size_t eff_slots = cfg_.unified_kv ? std::max(cfg_.kv_slots, cfg_.max_concurrent) : cfg_.kv_slots;
    if (eff_slots > 1 && pipeline_.supports_kv_snapshot()) {
        for (size_t s = 0; s < prefix_slots_.size(); ++s) {
            const size_t lcp = usable_lcp(prefix_slots_[s]);
            if (lcp > best_slot_lcp) {
                best_slot_lcp = lcp;
                best_slot_idx = s;
                use_pinned_slot = false;
            }
        }
    }

    if (use_pinned_slot && pinned_lcp > 0) {
        save_active_prefix_slot();
        pipeline_.import_kv_snapshot(pinned_slot_, pinned_lcp);
        context_checkpoints_.clear();
        cached_prompt_tokens_.assign(
            prompt_ids.begin(),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(pinned_lcp));
        record_context_checkpoint(pinned_lcp);
        if (cfg_.verbose) {
            std::cerr << "[Prefix Cache] restored PINNED Slot #0 (system+tools): reused "
                      << pinned_lcp << "/" << prompt_ids.size() << " tokens\n" << std::flush;
        }
        return pinned_lcp;
    }

    if (best_slot_idx < prefix_slots_.size() && best_slot_lcp > 0) {
        KvSnapshot winner = std::move(prefix_slots_[best_slot_idx]);
        prefix_slots_.erase(prefix_slots_.begin() + static_cast<std::ptrdiff_t>(best_slot_idx));
        save_active_prefix_slot();
        pipeline_.import_kv_snapshot(winner, best_slot_lcp);
        context_checkpoints_.clear();
        cached_prompt_tokens_.assign(
            prompt_ids.begin(),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(best_slot_lcp));
        record_context_checkpoint(best_slot_lcp);
        if (winner.tokens.size() > best_slot_lcp) {
            const size_t max_stored = eff_slots > 1 ? (eff_slots - 1) : 0;
            while (prefix_slots_.size() >= max_stored && !prefix_slots_.empty()) {
                prefix_slots_.erase(prefix_slots_.begin());
            }
            if (max_stored > 0) {
                prefix_slots_.push_back(std::move(winner));
            }
        }
        if (cfg_.verbose) {
            std::cerr << "[Prefix Cache] restored RAM slot: reused " << best_slot_lcp
                      << "/" << prompt_ids.size() << " tokens\n" << std::flush;
        }
        return best_slot_lcp;
    }

    // Save current active prefix to a RAM slot before truncating/resetting when context diverges
    if (eff_slots > 1 && pipeline_.supports_kv_snapshot() &&
        !cached_prompt_tokens_.empty() && active_lcp < cached_prompt_tokens_.size()) {
        save_active_prefix_slot();
    }

    if (has_recurrent && checkpoint_idx < context_checkpoints_.size() && checkpoint_pos > 0) {
        pipeline_.restore_recurrent_checkpoint(checkpoint_pos, context_checkpoints_[checkpoint_idx].recurrent_data);
        context_checkpoints_.resize(checkpoint_idx + 1);
        cached_prompt_tokens_.assign(
            prompt_ids.begin(),
            prompt_ids.begin() + static_cast<std::ptrdiff_t>(checkpoint_pos));
        if (cfg_.verbose) {
            std::cerr << "[Context Checkpoint] rewound to pos=" << checkpoint_pos
                      << " (reused " << checkpoint_pos << "/" << prompt_ids.size()
                      << " tokens, stride=" << cfg_.kv_checkpoints << ")\n" << std::flush;
        }
        return checkpoint_pos;
    }

    if (active_lcp > 0) {
        pipeline_.truncate_kv_cache(active_lcp);
        while (!context_checkpoints_.empty() && context_checkpoints_.back().pos > active_lcp) {
            context_checkpoints_.pop_back();
        }
    } else {
        pipeline_.reset_kv_cache();
        context_checkpoints_.clear();
    }
    cached_prompt_tokens_.assign(
        prompt_ids.begin(),
        prompt_ids.begin() + static_cast<std::ptrdiff_t>(active_lcp));
    return active_lcp;
}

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
    const auto& obj = root.as_object();

    auto msg_it = obj.find("messages");
    if (msg_it == obj.end() || !msg_it->second.is_array() || msg_it->second.as_array().empty()) {
        send_error(fd, 400, "Bad Request", "Missing or empty 'messages' array");
        return;
    }

    std::vector<ChatMessage> messages;
    messages.reserve(msg_it->second.as_array().size());
    for (const auto& m : msg_it->second.as_array()) {
        if (!m.is_object()) {
            send_error(fd, 400, "Bad Request", "Each message must be an object");
            return;
        }
        const auto& mobj = m.as_object();
        auto r_it = mobj.find("role");
        if (r_it == mobj.end() || !r_it->second.is_string()) {
            send_error(fd, 400, "Bad Request", "Each message requires string 'role'");
            return;
        }
        ChatMessage cm;
        cm.role = r_it->second.as_string();

        auto c_it = mobj.find("content");
        if (c_it != mobj.end()) {
            if (c_it->second.is_string()) {
                cm.content = c_it->second.as_string();
            } else if (c_it->second.is_array()) {
                for (const auto& part : c_it->second.as_array()) {
                    if (part.is_string()) {
                        cm.content += part.as_string();
                    } else if (part.is_object()) {
                        const auto& pobj = part.as_object();
                        if (auto txt_it = pobj.find("text"); txt_it != pobj.end() && txt_it->second.is_string()) {
                            cm.content += txt_it->second.as_string();
                        }
                    }
                }
            } else if (!c_it->second.is_null()) {
                send_error(fd, 400, "Bad Request", "Message 'content' must be a string, array, or null");
                return;
            }
        }
        if (auto tc_id_it = mobj.find("tool_call_id");
            tc_id_it != mobj.end() && tc_id_it->second.is_string()) {
            cm.tool_call_id = tc_id_it->second.as_string();
        }
        if (auto name_it = mobj.find("name");
            name_it != mobj.end() && name_it->second.is_string()) {
            cm.name = name_it->second.as_string();
        }
        if (auto tcs_it = mobj.find("tool_calls");
            tcs_it != mobj.end() && tcs_it->second.is_array()) {
            for (const auto& tc_val : tcs_it->second.as_array()) {
                if (!tc_val.is_object()) continue;
                const auto& tc_obj = tc_val.as_object();
                auto fn_it = tc_obj.find("function");
                if (fn_it == tc_obj.end() || !fn_it->second.is_object()) continue;
                const auto& fn_obj = fn_it->second.as_object();
                auto fn_name_it = fn_obj.find("name");
                if (fn_name_it == fn_obj.end() || !fn_name_it->second.is_string()) continue;
                ToolCall tc;
                if (auto id_it = tc_obj.find("id"); id_it != tc_obj.end() && id_it->second.is_string()) {
                    tc.id = id_it->second.as_string();
                }
                tc.name = fn_name_it->second.as_string();
                if (auto args_it = fn_obj.find("arguments"); args_it != fn_obj.end()) {
                    tc.arguments = args_it->second.is_string()
                                       ? args_it->second.as_string()
                                       : json_stringify(args_it->second);
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        if (c_it == mobj.end() && cm.tool_calls.empty() && cm.role != "tool") {
            send_error(fd, 400, "Bad Request", "Each message requires 'content' or 'tool_calls'");
            return;
        }
        messages.push_back(std::move(cm));
    }

    std::vector<ToolFunctionDef> tools;
    if (auto tools_it = obj.find("tools"); tools_it != obj.end() && tools_it->second.is_array()) {
        for (const auto& t_val : tools_it->second.as_array()) {
            if (!t_val.is_object()) continue;
            const auto& t_obj = t_val.as_object();
            auto fn_it = t_obj.find("function");
            const JsonObject* fn_obj = nullptr;
            if (fn_it != t_obj.end() && fn_it->second.is_object()) {
                fn_obj = &fn_it->second.as_object();
            } else if (t_obj.find("name") != t_obj.end()) {
                fn_obj = &t_obj;
            }
            if (!fn_obj) continue;
            auto name_it = fn_obj->find("name");
            if (name_it == fn_obj->end() || !name_it->second.is_string()) continue;
            ToolFunctionDef def;
            def.name = name_it->second.as_string();
            if (auto desc_it = fn_obj->find("description");
                desc_it != fn_obj->end() && desc_it->second.is_string()) {
                def.description = desc_it->second.as_string();
            }
            if (auto params_it = fn_obj->find("parameters"); params_it != fn_obj->end()) {
                def.parameters_json = params_it->second.is_string()
                                          ? params_it->second.as_string()
                                          : json_stringify(params_it->second);
            }
            tools.push_back(std::move(def));
        }
    }

    std::string tool_choice = "auto";
    if (auto tc_it = obj.find("tool_choice"); tc_it != obj.end()) {
        if (tc_it->second.is_string()) {
            tool_choice = tc_it->second.as_string();
        } else if (tc_it->second.is_object()) {
            const auto& tc_obj = tc_it->second.as_object();
            if (auto fn_it = tc_obj.find("function"); fn_it != tc_obj.end() && fn_it->second.is_object()) {
                const auto& fn_obj = fn_it->second.as_object();
                if (auto n_it = fn_obj.find("name"); n_it != fn_obj.end() && n_it->second.is_string()) {
                    tool_choice = n_it->second.as_string();
                }
            }
        }
    }

    const bool tools_active = !tools.empty() && tool_choice != "none";
    std::vector<std::string> allowed_tool_names;
    if (tools_active) {
        allowed_tool_names.reserve(tools.size());
        for (const auto& t : tools) {
            if (!t.name.empty()) {
                allowed_tool_names.push_back(t.name);
            }
        }
    }
    JinjaRenderOptions jinja_opts;
    jinja_opts.add_generation_prompt = true;
    std::string fallback_warn;
    const std::string formatted_prompt = resolve_and_format_chat_messages(
        cfg_.chat_template,
        cfg_.custom_chat_template,
        tokenizer_.chat_template(),
        pipeline_.index().hparams().arch,
        messages,
        tools,
        tool_choice,
        jinja_opts,
        &fallback_warn);
    if (!fallback_warn.empty() && cfg_.verbose) {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[ChatTmpl] " << fallback_warn << "\n" << std::flush;
    }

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
        if (samp_cfg.temp <= 0.0f) {
            samp_cfg.greedy = true;
        }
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
                if (s.is_string() && !s.as_string().empty()) {
                    stop_seqs.push_back(s.as_string());
                }
            }
        }
    }

    std::vector<int32_t> prompt_ids;
    if (!tokenizer_.empty()) {
        prompt_ids = tokenizer_.encode(formatted_prompt, /*allow_special=*/true);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(tokenizer_.bos_id() >= 0 ? tokenizer_.bos_id() : 0);
        }
    } else {
        const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
        for (unsigned char ch : formatted_prompt) {
            prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
        }
        if (prompt_ids.empty()) {
            prompt_ids.push_back(1);
        }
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
    // Detect static IDE prefix boundary (leading system messages + tool definitions) for pinned_slot_ (Slot 0)
    size_t static_prefix_len = 0;
    if (cfg_.prefix_cache && !messages.empty()) {
        std::vector<ChatMessage> sys_only;
        for (const auto& m : messages) {
            if (m.role == "system") {
                sys_only.push_back(m);
            } else {
                break;
            }
        }
        if (!sys_only.empty() || tools_active) {
            JinjaRenderOptions static_opts;
            static_opts.add_generation_prompt = false;
            const std::string static_str = resolve_and_format_chat_messages(
                cfg_.chat_template,
                cfg_.custom_chat_template,
                tokenizer_.chat_template(),
                pipeline_.index().hparams().arch,
                sys_only,
                tools,
                tool_choice,
                static_opts);
            std::vector<int32_t> static_ids;
            if (!tokenizer_.empty()) {
                static_ids = tokenizer_.encode(static_str, /*allow_special=*/true);
            } else {
                const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
                for (unsigned char ch : static_str) {
                    static_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
                }
            }
            const size_t lim = std::min(static_ids.size(), prompt_ids.size());
            while (static_prefix_len < lim && static_ids[static_prefix_len] == prompt_ids[static_prefix_len]) {
                ++static_prefix_len;
            }
            if (static_prefix_len >= prompt_ids.size()) {
                static_prefix_len = prompt_ids.empty() ? 0 : (prompt_ids.size() - 1);
            }
        }
    }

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
            if (pin_target_pos > 0 && i == pin_target_pos) {
                pinned_slot_ = pipeline_.export_kv_snapshot(pin_target_pos);
                pinned_has_tools_ = tools_active;
                if (!active_kv_cache_dir_.empty()) {
                    const std::string& persist_key = tools_active ? (kv_model_key_ + ":tools") : kv_model_key_;
                    save_kv_snapshot_file(active_kv_cache_dir_, pinned_slot_, persist_key);
                }
                if (cfg_.verbose) {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[Pinned Slot #0] anchored "
                              << (tools_active ? "system+tools" : "system") << " prefix ("
                              << pin_target_pos << " tokens, " << std::fixed << std::setprecision(1)
                              << (static_cast<double>(pinned_slot_.total_bytes()) / (1024.0 * 1024.0))
                              << " MiB)\n" << std::flush;
                }
                pin_target_pos = 0;
            }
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
            if (pin_target_pos > 0 && (i + 1) == pin_target_pos) {
                pinned_slot_ = pipeline_.export_kv_snapshot(pin_target_pos);
                pinned_has_tools_ = tools_active;
                if (!active_kv_cache_dir_.empty()) {
                    const std::string& persist_key = tools_active ? (kv_model_key_ + ":tools") : kv_model_key_;
                    save_kv_snapshot_file(active_kv_cache_dir_, pinned_slot_, persist_key);
                }
                if (cfg_.verbose) {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[Pinned Slot #0] anchored "
                              << (tools_active ? "system+tools" : "system") << " prefix ("
                              << pin_target_pos << " tokens, " << std::fixed << std::setprecision(1)
                              << (static_cast<double>(pinned_slot_.total_bytes()) / (1024.0 * 1024.0))
                              << " MiB)\n" << std::flush;
                }
                pin_target_pos = 0;
            }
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
            const int prompt_tokens = static_cast<int>(prompt_ids.size());
            const int total_tokens = prompt_tokens + completion_tokens;
            const std::string usage_json =
                "{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
                ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                ",\"total_tokens\":" + std::to_string(total_tokens) + "}";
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
    const ParsedAssistantOutput parsed = parse_assistant_output_impl(generated_text, non_stream_parser, cfg_.reasoning_format);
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
        ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";
    send_json_response(fd, 200, "OK", json);
}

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
                ",\"total_tokens\":" + std::to_string(total_tokens) + "}}\n\ndata: [DONE]\n\n";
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
        ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";
    send_json_response(fd, 200, "OK", json);
}

bool HttpServer::send_all(int fd, std::string_view data) noexcept {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string HttpServer::cors_headers() const {
    return "Access-Control-Allow-Origin: " + cfg_.cors_origin + "\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Cache-Control\r\n"
           "Access-Control-Max-Age: 86400\r\n";
}

void HttpServer::send_json_response(int fd,
                                    int status_code,
                                    std::string_view status_text,
                                    std::string_view json_body) const {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << cors_headers()
        << "Connection: close\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n"
        << json_body;
    send_all(fd, oss.str());
}

void HttpServer::send_error(int fd,
                            int status_code,
                            std::string_view status_text,
                            std::string_view message) const {
    send_error_with_type(fd, status_code, status_text, message, "invalid_request_error");
}

void HttpServer::send_error_with_type(int fd,
                                      int status_code,
                                      std::string_view status_text,
                                      std::string_view message,
                                      std::string_view err_type) const {
    const std::string body =
        std::string("{\"error\":{\"message\":\"") + json_escape(message) +
        "\",\"type\":\"" + json_escape(err_type) + "\"}}";
    send_json_response(fd, status_code, status_text, body);
}

}  // namespace onion_gguf
