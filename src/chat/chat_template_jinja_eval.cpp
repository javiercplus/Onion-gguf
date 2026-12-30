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
    return parse_ternary(expr, p, out) && skip_ws(expr, p, true);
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

bool JinjaEval::parse_ternary(std::string_view s, size_t& p, JVal& out) {
    if (!parse_or(s, p, out)) return false;
    const size_t saved = p;
    if (match_kw(s, p, "if")) {
        JVal cond;
        if (!parse_or(s, p, cond)) return false;
        if (!match_kw(s, p, "else")) {
            if (err) *err = "expected 'else' in Jinja ternary expression";
            return false;
        }
        JVal alt;
        if (!parse_ternary(s, p, alt)) return false;
        out = cond.truthy() ? out : alt;
        return true;
    }
    p = saved;
    return true;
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
        bool res = false;
        if (match_kw(s, p, "defined")) {
            res = (out.kind != JKind::None);
        } else if (match_kw(s, p, "undefined")) {
            res = (out.kind == JKind::None);
        } else if (match_kw(s, p, "none") || match_kw(s, p, "None")) {
            res = (out.kind == JKind::None);
        } else if (match_kw(s, p, "true") || match_kw(s, p, "True")) {
            res = (out.kind == JKind::Bool && out.b);
        } else if (match_kw(s, p, "false") || match_kw(s, p, "False")) {
            res = (out.kind == JKind::Bool && !out.b);
        } else if (match_kw(s, p, "string")) {
            res = (out.kind == JKind::Str || out.kind == JKind::RawJson);
        } else if (match_kw(s, p, "mapping")) {
            if (out.kind == JKind::Dict || out.kind == JKind::MsgObj ||
                out.kind == JKind::ToolObj || out.kind == JKind::ToolCallObj) {
                res = true;
            } else if (out.kind == JKind::RawJson) {
                size_t k = 0;
                while (k < out.s.size() && std::isspace(static_cast<unsigned char>(out.s[k]))) ++k;
                res = (k < out.s.size() && out.s[k] == '{');
            }
        } else if (match_kw(s, p, "iterable") || match_kw(s, p, "sequence")) {
            res = (out.kind == JKind::List || out.kind == JKind::MessagesList ||
                   out.kind == JKind::ToolsList || out.kind == JKind::ToolCallsList ||
                   out.kind == JKind::Dict || out.kind == JKind::Str || out.kind == JKind::RawJson);
        } else {
            if (err) *err = "unsupported 'is' test in Jinja";
            return false;
        }
        out = JVal::make_bool(neg ? !res : res);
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
            std::vector<JVal> f_pos;
            std::vector<std::pair<std::string, JVal>> f_kw;
            skip_ws(s, p);
            if (p < s.size() && s[p] == '(') {
                if (!parse_call_args(s, p, f_pos, f_kw)) return false;
            }
            if (flt == "tojson") {
                out = JVal::make_str(out.to_json());
            } else if (flt == "trim") {
                std::string t = out.to_str();
                while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
                while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
                out = JVal::make_str(std::move(t));
            } else if (flt == "string") {
                out = JVal::make_str(out.to_str());
            } else if (flt == "lower") {
                out = JVal::make_str(to_lower_copy(out.to_str()));
            } else if (flt == "upper") {
                std::string u = out.to_str();
                std::transform(u.begin(), u.end(), u.begin(),
                               [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
                out = JVal::make_str(std::move(u));
            } else if (flt == "join") {
                const std::string sep = f_pos.empty() ? "" : f_pos[0].to_str();
                std::string res;
                if (out.kind == JKind::List && out.list) {
                    for (size_t i = 0; i < out.list->size(); ++i) {
                        if (i > 0) res += sep;
                        res += (*out.list)[i].to_str();
                    }
                } else {
                    res = out.to_str();
                }
                out = JVal::make_str(std::move(res));
            } else if (flt == "length") {
                int64_t len = 0;
                if (out.kind == JKind::MessagesList && out.msgs) len = static_cast<int64_t>(out.msgs->size());
                else if (out.kind == JKind::ToolsList && out.tools) len = static_cast<int64_t>(out.tools->size());
                else if (out.kind == JKind::ToolCallsList && out.tcs) len = static_cast<int64_t>(out.tcs->size());
                else if (out.kind == JKind::List && out.list) len = static_cast<int64_t>(out.list->size());
                else if (out.kind == JKind::Dict && out.dict) len = static_cast<int64_t>(out.dict->size());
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
        skip_ws(s, p);
        if (p < s.size() && s[p] == '(') {
            std::vector<JVal> pos_args;
            std::vector<std::pair<std::string, JVal>> kw_args;
            if (!parse_call_args(s, p, pos_args, kw_args)) return false;
            if (!call_builtin_or_macro(ident, pos_args, kw_args, out)) return false;
        } else if (ident == "true" || ident == "True") {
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

    // Attribute / method / subscript / slice chain
    for (;;) {
        skip_ws(s, p);
        if (p < s.size() && s[p] == '.') {
            ++p;
            const size_t a_start = p;
            while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
            const std::string_view attr = s.substr(a_start, p - a_start);
            skip_ws(s, p);
            if (p < s.size() && s[p] == '(') {
                std::vector<JVal> pos_args;
                std::vector<std::pair<std::string, JVal>> kw_args;
                if (!parse_call_args(s, p, pos_args, kw_args)) return false;
                if (!call_method(out, attr, pos_args, out)) return false;
            } else {
                if (!resolve_attr(out, attr, out)) return false;
            }
        } else if (p < s.size() && s[p] == '[') {
            ++p;
            skip_ws(s, p);
            bool has_start = false, has_end = false, has_step = false;
            int64_t start_v = 0, end_v = 0, step_v = 1;
            JVal first_key;
            if (p < s.size() && s[p] != ':') {
                if (!parse_ternary(s, p, first_key)) return false;
                has_start = true;
                start_v = first_key.i;
                skip_ws(s, p);
            }
            if (p < s.size() && s[p] == ':') {
                ++p;
                skip_ws(s, p);
                if (p < s.size() && s[p] != ':' && s[p] != ']') {
                    JVal ev;
                    if (!parse_ternary(s, p, ev)) return false;
                    has_end = true;
                    end_v = ev.i;
                    skip_ws(s, p);
                }
                if (p < s.size() && s[p] == ':') {
                    ++p;
                    skip_ws(s, p);
                    if (p < s.size() && s[p] != ']') {
                        JVal sv;
                        if (!parse_ternary(s, p, sv)) return false;
                        has_step = true;
                        step_v = sv.i;
                        skip_ws(s, p);
                    }
                }
                if (p >= s.size() || s[p] != ']') {
                    if (err) *err = "missing ']' in Jinja slice";
                    return false;
                }
                ++p;
                if (!resolve_slice(out, has_start, start_v, has_end, end_v, has_step, step_v, out)) return false;
            } else {
                if (p >= s.size() || s[p] != ']') {
                    if (err) *err = "missing ']' in Jinja subscript";
                    return false;
                }
                ++p;
                if (!resolve_subscript(out, first_key, out)) return false;
            }
        } else {
            break;
        }
    }
    return true;
}

bool JinjaEval::parse_call_args(std::string_view s,
                                size_t& p,
                                std::vector<JVal>& pos_args,
                                std::vector<std::pair<std::string, JVal>>& kw_args) {
    if (p >= s.size() || s[p] != '(') return false;
    ++p;
    for (;;) {
        skip_ws(s, p);
        if (p < s.size() && s[p] == ')') {
            ++p;
            return true;
        }
        const size_t saved = p;
        size_t id_start = p;
        while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
        const std::string_view maybe_kw = s.substr(id_start, p - id_start);
        skip_ws(s, p);
        if (!maybe_kw.empty() && p < s.size() && s[p] == '=' && (p + 1 >= s.size() || s[p + 1] != '=')) {
            ++p;
            JVal val;
            if (!parse_ternary(s, p, val)) return false;
            kw_args.emplace_back(std::string(maybe_kw), std::move(val));
        } else {
            p = saved;
            JVal val;
            if (!parse_ternary(s, p, val)) return false;
            pos_args.push_back(std::move(val));
        }
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') {
            ++p;
            continue;
        }
        if (p < s.size() && s[p] == ')') {
            ++p;
            return true;
        }
        if (err) *err = "malformed call arguments in Jinja";
        return false;
    }
}

}  // namespace detail
}  // namespace onion_gguf
