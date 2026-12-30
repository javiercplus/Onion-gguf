#pragma once

#include "chat_template_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace onion_gguf {
namespace detail {

enum class JKind {
    None,
    Bool,
    Int,
    Str,
    RawJson,
    List,
    Dict,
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
    std::shared_ptr<std::vector<JVal>> list;
    std::shared_ptr<std::vector<std::pair<std::string, JVal>>> dict;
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
    static JVal make_list(std::vector<JVal> v = {}) {
        JVal x;
        x.kind = JKind::List;
        x.list = std::make_shared<std::vector<JVal>>(std::move(v));
        return x;
    }
    static JVal make_dict(std::vector<std::pair<std::string, JVal>> v = {}) {
        JVal x;
        x.kind = JKind::Dict;
        x.dict = std::make_shared<std::vector<std::pair<std::string, JVal>>>(std::move(v));
        return x;
    }

    bool truthy() const {
        switch (kind) {
            case JKind::None: return false;
            case JKind::Bool: return b;
            case JKind::Int:  return i != 0;
            case JKind::Str:
            case JKind::RawJson: return !s.empty();
            case JKind::List: return list && !list->empty();
            case JKind::Dict: return dict && !dict->empty();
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
            case JKind::List: {
                std::string out = "[";
                if (list) {
                    for (size_t idx = 0; idx < list->size(); ++idx) {
                        if (idx > 0) out += ", ";
                        out += (*list)[idx].to_json();
                    }
                }
                out += "]";
                return out;
            }
            case JKind::Dict: {
                std::string out = "{";
                if (dict) {
                    for (size_t idx = 0; idx < dict->size(); ++idx) {
                        if (idx > 0) out += ", ";
                        out += "\"" + json_escape_str((*dict)[idx].first) + "\": " + (*dict)[idx].second.to_json();
                    }
                }
                out += "}";
                return out;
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

struct JMacro {
    std::vector<std::string> params;
    std::vector<std::string> defaults;
    size_t body_start = 0;
    size_t body_end = 0;
};

bool tokenize_jinja(std::string_view tmpl, std::vector<JTok>& out, std::string* err);

class JinjaEval {
public:
    std::unordered_map<std::string, JVal> vars;
    std::unordered_map<std::string, JMacro> macros;
    const std::vector<JTok>* toks = nullptr;
    std::string* err = nullptr;

    bool eval_expr(std::string_view expr, JVal& out);

private:
    static bool skip_ws(std::string_view s, size_t& p, bool check_eof = false);
    static bool match_kw(std::string_view s, size_t& p, std::string_view kw);
    static bool jval_equals(const JVal& a, const JVal& b);

    bool parse_ternary(std::string_view s, size_t& p, JVal& out);
    bool parse_or(std::string_view s, size_t& p, JVal& out);
    bool parse_and(std::string_view s, size_t& p, JVal& out);
    bool parse_not(std::string_view s, size_t& p, JVal& out);
    bool parse_cmp(std::string_view s, size_t& p, JVal& out);
    bool parse_add(std::string_view s, size_t& p, JVal& out);
    bool parse_filter(std::string_view s, size_t& p, JVal& out);
    bool parse_unary(std::string_view s, size_t& p, JVal& out);
    bool parse_primary(std::string_view s, size_t& p, JVal& out);
    bool parse_call_args(std::string_view s,
                         size_t& p,
                         std::vector<JVal>& pos_args,
                         std::vector<std::pair<std::string, JVal>>& kw_args);
    bool call_builtin_or_macro(std::string_view name,
                               const std::vector<JVal>& pos_args,
                               const std::vector<std::pair<std::string, JVal>>& kw_args,
                               JVal& out);
    bool call_method(const JVal& obj,
                     std::string_view method,
                     const std::vector<JVal>& pos_args,
                     JVal& out);
    bool resolve_slice(const JVal& obj,
                       bool has_start, int64_t start,
                       bool has_end, int64_t end,
                       bool has_step, int64_t step,
                       JVal& out);
    bool resolve_subscript(const JVal& obj, const JVal& key, JVal& out);
    bool resolve_attr(const JVal& obj, std::string_view attr, JVal& out);
};

}  // namespace detail
}  // namespace onion_gguf
