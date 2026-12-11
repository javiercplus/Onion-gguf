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

inline bool tokenize_jinja(std::string_view tmpl, std::vector<JTok>& out, std::string* err) {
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

}  // namespace detail
}  // namespace onion_gguf
