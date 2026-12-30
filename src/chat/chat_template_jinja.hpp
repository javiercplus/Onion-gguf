#pragma once

#include "chat_template_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace onion_gguf {
namespace detail {

enum class JKind {
    None,
    Bool,
    Int,
    Str,
    RawJson,
    ToolsList,
    MessagesList,
    ToolCallsList,
    ToolObj,
    MsgObj,
    ToolCallObj,
    LoopObj
};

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
    static JVal make_json(std::string v) { JVal x; x.kind = JKind::RawJson; x.s = std::move(v); return x; }

    bool truthy() const {
        switch (kind) {
            case JKind::None: return false;
            case JKind::Bool: return b;
            case JKind::Int:  return i != 0;
            case JKind::Str:
            case JKind::RawJson: return !s.empty();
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
            case JKind::Str:
            case JKind::RawJson: return s;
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
            case JKind::RawJson: {
                size_t p = 0;
                while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
                if (p < s.size() && (s[p] == '{' || s[p] == '[')) {
                    return s;
                }
                return "\"" + json_escape_str(s) + "\"";
            }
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

bool tokenize_jinja(std::string_view tmpl, std::vector<JTok>& out, std::string* err);

class JinjaEval {
public:
    std::unordered_map<std::string, JVal> vars;
    std::string* err = nullptr;

    bool eval_expr(std::string_view expr, JVal& out);

private:
    static bool skip_ws(std::string_view s, size_t& p, bool check_eof = false);
    static bool match_kw(std::string_view s, size_t& p, std::string_view kw);
    static bool jval_equals(const JVal& a, const JVal& b);

    bool parse_or(std::string_view s, size_t& p, JVal& out);
    bool parse_and(std::string_view s, size_t& p, JVal& out);
    bool parse_not(std::string_view s, size_t& p, JVal& out);
    bool parse_cmp(std::string_view s, size_t& p, JVal& out);
    bool parse_add(std::string_view s, size_t& p, JVal& out);
    bool parse_filter(std::string_view s, size_t& p, JVal& out);
    bool parse_unary(std::string_view s, size_t& p, JVal& out);
    bool parse_primary(std::string_view s, size_t& p, JVal& out);
    bool resolve_subscript(const JVal& obj, const JVal& key, JVal& out);
    bool resolve_attr(const JVal& obj, std::string_view attr, JVal& out);
};

}  // namespace detail
}  // namespace onion_gguf
