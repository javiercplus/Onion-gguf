#include "chat_template_jinja.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {
namespace detail {

namespace {

template <typename Vec, typename MakeObj>
JVal index_list(const Vec* vec, int64_t idx, MakeObj&& make_obj) {
    if (!vec || vec->empty()) return JVal::make_none();
    const int64_t len = static_cast<int64_t>(vec->size());
    const int64_t norm = (idx < 0) ? (len + idx) : idx;
    if (norm < 0 || norm >= len) return JVal::make_none();
    return make_obj(&(*vec)[static_cast<size_t>(norm)]);
}

bool has_member(const JVal& obj, std::string_view key) {
    if (obj.kind == JKind::MsgObj && obj.msg) {
        if (key == "role" || key == "content") return true;
        if (key == "tool_calls") return !obj.msg->tool_calls.empty();
        if (key == "tool_call_id") return !obj.msg->tool_call_id.empty();
        if (key == "name") return !obj.msg->name.empty();
        return false;
    }
    if (obj.kind == JKind::ToolObj && obj.tool) {
        if (key == "function" || key == "type" || key == "name" || key == "parameters") return true;
        if (key == "description") return !obj.tool->description.empty();
        return false;
    }
    if (obj.kind == JKind::ToolCallObj && obj.tc) {
        if (key == "function" || key == "name" || key == "arguments") return true;
        if (key == "id") return !obj.tc->id.empty();
        return false;
    }
    return false;
}

}  // namespace

bool JinjaEval::eval_expr(std::string_view expr, JVal& out) {
    size_t p = 0;
    return parse_or(expr, p, out) && skip_ws(expr, p, true);
}

bool JinjaEval::skip_ws(std::string_view s, size_t& p, bool check_eof) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return !check_eof || p == s.size();
}

bool JinjaEval::match_kw(std::string_view s, size_t& p, std::string_view kw) {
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

bool JinjaEval::jval_equals(const JVal& a, const JVal& b) {
    if (a.kind == JKind::None && b.kind == JKind::None) return true;
    if (a.kind == JKind::Bool && b.kind == JKind::Bool) return a.b == b.b;
    if (a.kind == JKind::Int && b.kind == JKind::Int) return a.i == b.i;
    const bool a_str = (a.kind == JKind::Str || a.kind == JKind::RawJson);
    const bool b_str = (b.kind == JKind::Str || b.kind == JKind::RawJson);
    if (a_str && b_str) return a.s == b.s;
    return false;
}

bool JinjaEval::parse_or(std::string_view s, size_t& p, JVal& out) {
    if (!parse_and(s, p, out)) return false;
    while (match_kw(s, p, "or")) {
        JVal rhs;
        if (!parse_and(s, p, rhs)) return false;
        out = JVal::make_bool(out.truthy() || rhs.truthy());
    }
    return true;
}

bool JinjaEval::parse_and(std::string_view s, size_t& p, JVal& out) {
    if (!parse_not(s, p, out)) return false;
    while (match_kw(s, p, "and")) {
        JVal rhs;
        if (!parse_not(s, p, rhs)) return false;
        out = JVal::make_bool(out.truthy() && rhs.truthy());
    }
    return true;
}

bool JinjaEval::parse_not(std::string_view s, size_t& p, JVal& out) {
    if (match_kw(s, p, "not")) {
        JVal v;
        if (!parse_not(s, p, v)) return false;
        out = JVal::make_bool(!v.truthy());
        return true;
    }
    return parse_cmp(s, p, out);
}

bool JinjaEval::parse_cmp(std::string_view s, size_t& p, JVal& out) {
    if (!parse_add(s, p, out)) return false;
    skip_ws(s, p);
    const std::string_view rem = s.substr(p);
    if (rem.starts_with("==")) {
        p += 2;
        JVal rhs;
        if (!parse_add(s, p, rhs)) return false;
        out = JVal::make_bool(jval_equals(out, rhs));
    } else if (rem.starts_with("!=")) {
        p += 2;
        JVal rhs;
        if (!parse_add(s, p, rhs)) return false;
        out = JVal::make_bool(!jval_equals(out, rhs));
    } else if (rem.starts_with("<=") || rem.starts_with(">=")) {
        const bool is_le = (rem[0] == '<');
        p += 2;
        JVal rhs;
        if (!parse_add(s, p, rhs)) return false;
        if (out.kind == JKind::Int && rhs.kind == JKind::Int) {
            out = JVal::make_bool(is_le ? (out.i <= rhs.i) : (out.i >= rhs.i));
        } else {
            out = JVal::make_bool(is_le ? (out.to_str() <= rhs.to_str()) : (out.to_str() >= rhs.to_str()));
        }
    } else if (!rem.empty() && (rem[0] == '<' || rem[0] == '>')) {
        const bool is_lt = (rem[0] == '<');
        ++p;
        JVal rhs;
        if (!parse_add(s, p, rhs)) return false;
        if (out.kind == JKind::Int && rhs.kind == JKind::Int) {
            out = JVal::make_bool(is_lt ? (out.i < rhs.i) : (out.i > rhs.i));
        } else {
            out = JVal::make_bool(is_lt ? (out.to_str() < rhs.to_str()) : (out.to_str() > rhs.to_str()));
        }
    } else if (match_kw(s, p, "is")) {
        const bool neg = match_kw(s, p, "not");
        if (match_kw(s, p, "defined")) {
            out = JVal::make_bool(neg ? (out.kind == JKind::None) : (out.kind != JKind::None));
        } else if (match_kw(s, p, "none") || match_kw(s, p, "None")) {
            out = JVal::make_bool(neg ? (out.kind != JKind::None) : (out.kind == JKind::None));
        } else if (match_kw(s, p, "true") || match_kw(s, p, "True")) {
            const bool is_t = (out.kind == JKind::Bool && out.b);
            out = JVal::make_bool(neg ? !is_t : is_t);
        } else if (match_kw(s, p, "false") || match_kw(s, p, "False")) {
            const bool is_f = (out.kind == JKind::Bool && !out.b);
            out = JVal::make_bool(neg ? !is_f : is_f);
        } else {
            if (err) *err = "unsupported 'is' test in Jinja";
            return false;
        }
    } else {
        const size_t saved_p = p;
        const bool neg = match_kw(s, p, "not");
        if (match_kw(s, p, "in")) {
            JVal rhs;
            if (!parse_add(s, p, rhs)) return false;
            bool found = false;
            if (rhs.kind == JKind::MsgObj || rhs.kind == JKind::ToolObj || rhs.kind == JKind::ToolCallObj) {
                found = has_member(rhs, out.to_str());
            } else {
                found = (rhs.to_str().find(out.to_str()) != std::string::npos);
            }
            out = JVal::make_bool(neg ? !found : found);
        } else {
            p = saved_p;
        }
    }
    return true;
}

bool JinjaEval::parse_add(std::string_view s, size_t& p, JVal& out) {
    if (!parse_filter(s, p, out)) return false;
    for (;;) {
        skip_ws(s, p);
        if (p < s.size() && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
            const char op = s[p++];
            JVal rhs;
            if (!parse_filter(s, p, rhs)) return false;
            if (op == '~') {
                out = JVal::make_str(out.to_str() + rhs.to_str());
            } else if (op == '+') {
                if (out.kind == JKind::Int && rhs.kind == JKind::Int) {
                    out = JVal::make_int(out.i + rhs.i);
                } else {
                    out = JVal::make_str(out.to_str() + rhs.to_str());
                }
            } else {
                if (out.kind == JKind::Int && rhs.kind == JKind::Int) {
                    out = JVal::make_int(out.i - rhs.i);
                } else {
                    if (err) *err = "unsupported '-' operands in Jinja";
                    return false;
                }
            }
        } else {
            break;
        }
    }
    return true;
}

bool JinjaEval::parse_filter(std::string_view s, size_t& p, JVal& out) {
    if (!parse_unary(s, p, out)) return false;
    for (;;) {
        skip_ws(s, p);
        if (p < s.size() && s[p] == '|') {
            ++p;
            skip_ws(s, p);
            const size_t id_start = p;
            while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
            const std::string_view flt = s.substr(id_start, p - id_start);
            if (flt == "tojson") {
                out = JVal::make_str(out.to_json());
            } else if (flt == "trim") {
                std::string t = out.to_str();
                while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
                while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
                out = JVal::make_str(std::move(t));
            } else if (flt == "length") {
                int64_t len = 0;
                if (out.kind == JKind::MessagesList && out.msgs) len = static_cast<int64_t>(out.msgs->size());
                else if (out.kind == JKind::ToolsList && out.tools) len = static_cast<int64_t>(out.tools->size());
                else if (out.kind == JKind::ToolCallsList && out.tcs) len = static_cast<int64_t>(out.tcs->size());
                else if (out.kind == JKind::Str || out.kind == JKind::RawJson) len = static_cast<int64_t>(out.s.size());
                out = JVal::make_int(len);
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

bool JinjaEval::parse_unary(std::string_view s, size_t& p, JVal& out) {
    skip_ws(s, p);
    if (p < s.size() && (s[p] == '-' || s[p] == '+')) {
        const char op = s[p++];
        JVal val;
        if (!parse_unary(s, p, val)) return false;
        if (val.kind != JKind::Int) {
            if (err) *err = "unary +/- requires integer in Jinja";
            return false;
        }
        out = JVal::make_int(op == '-' ? -val.i : val.i);
        return true;
    }
    return parse_primary(s, p, out);
}

bool JinjaEval::parse_primary(std::string_view s, size_t& p, JVal& out) {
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
    } else if (s[p] == '\'' || s[p] == '"') {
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
    } else if (std::isdigit(static_cast<unsigned char>(s[p]))) {
        int64_t val = 0;
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
            val = val * 10 + (s[p++] - '0');
        }
        out = JVal::make_int(val);
    } else {
        const size_t id_start = p;
        while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
        if (p == id_start) {
            if (err) *err = "unexpected token in Jinja expression";
            return false;
        }
        const std::string_view ident = s.substr(id_start, p - id_start);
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
    }

    // Attribute / subscript chain: .attr or ['key'] or [index]
    for (;;) {
        skip_ws(s, p);
        if (p < s.size() && s[p] == '.') {
            ++p;
            const size_t a_start = p;
            while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
            const std::string_view attr = s.substr(a_start, p - a_start);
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
            if (!resolve_subscript(out, key, out)) return false;
        } else {
            break;
        }
    }
    return true;
}

bool JinjaEval::resolve_subscript(const JVal& obj, const JVal& key, JVal& out) {
    if (key.kind == JKind::Int) {
        if (obj.kind == JKind::MessagesList) {
            out = index_list(obj.msgs, key.i, [](const ChatMessage* m) {
                JVal v; v.kind = JKind::MsgObj; v.msg = m; return v;
            });
            return true;
        }
        if (obj.kind == JKind::ToolsList) {
            out = index_list(obj.tools, key.i, [](const ToolFunctionDef* t) {
                JVal v; v.kind = JKind::ToolObj; v.tool = t; return v;
            });
            return true;
        }
        if (obj.kind == JKind::ToolCallsList) {
            out = index_list(obj.tcs, key.i, [](const ToolCall* tc) {
                JVal v; v.kind = JKind::ToolCallObj; v.tc = tc; return v;
            });
            return true;
        }
        if (obj.kind == JKind::Str) {
            const int64_t len = static_cast<int64_t>(obj.s.size());
            const int64_t norm = (key.i < 0) ? (len + key.i) : key.i;
            out = (norm >= 0 && norm < len)
                      ? JVal::make_str(std::string(1, obj.s[static_cast<size_t>(norm)]))
                      : JVal::make_none();
            return true;
        }
        out = JVal::make_none();
        return true;
    }
    return resolve_attr(obj, key.to_str(), out);
}

bool JinjaEval::resolve_attr(const JVal& obj, std::string_view attr, JVal& out) {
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
        if (attr == "parameters") {
            out = JVal::make_json(obj.tool->parameters_json.empty() ? std::string("{}") : obj.tool->parameters_json);
            return true;
        }
        out = JVal::make_none();
        return true;
    }
    if (obj.kind == JKind::ToolCallObj && obj.tc) {
        if (attr == "function") { out = obj; return true; }
        if (attr == "id") { out = JVal::make_str(obj.tc->id); return true; }
        if (attr == "name") { out = JVal::make_str(obj.tc->name); return true; }
        if (attr == "arguments") {
            out = JVal::make_json(obj.tc->arguments.empty() ? std::string("{}") : obj.tc->arguments);
            return true;
        }
        out = JVal::make_none();
        return true;
    }
    if (obj.kind == JKind::LoopObj) {
        if (attr == "first") { out = JVal::make_bool(obj.loop_idx == 0); return true; }
        if (attr == "last") { out = JVal::make_bool(obj.loop_idx + 1 >= obj.loop_len); return true; }
        if (attr == "index0") { out = JVal::make_int(static_cast<int64_t>(obj.loop_idx)); return true; }
        if (attr == "index") { out = JVal::make_int(static_cast<int64_t>(obj.loop_idx + 1)); return true; }
        if (attr == "length") { out = JVal::make_int(static_cast<int64_t>(obj.loop_len)); return true; }
    }
    out = JVal::make_none();
    return true;
}

}  // namespace detail
}  // namespace onion_gguf
