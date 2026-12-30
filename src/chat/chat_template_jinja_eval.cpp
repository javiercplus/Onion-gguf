#include "chat_template_jinja.hpp"
#include "onion_gguf/server/http_json.hpp"

#include <algorithm>
#include <array>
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
    if (obj.kind == JKind::Dict && obj.dict) {
        for (const auto& [k, _] : *obj.dict) {
            if (k == key) return true;
        }
        return false;
    }
    if (obj.kind == JKind::RawJson) {
        try {
            const JsonValue parsed = JsonParser(obj.s).parse();
            if (parsed.is_object()) {
                return parsed.as_object().find(std::string(key)) != parsed.as_object().end();
            }
        } catch (...) {
        }
        return false;
    }
    return false;
}

struct JinjaIsTestEntry {
    std::string_view name;
    bool (*fn)(const JVal&);
};

bool is_test_mapping(const JVal& v) {
    if (v.kind == JKind::Dict || v.kind == JKind::MsgObj ||
        v.kind == JKind::ToolObj || v.kind == JKind::ToolCallObj) {
        return true;
    }
    if (v.kind == JKind::RawJson) {
        size_t k = 0;
        while (k < v.s.size() && std::isspace(static_cast<unsigned char>(v.s[k]))) ++k;
        return k < v.s.size() && v.s[k] == '{';
    }
    return false;
}

constexpr std::array<JinjaIsTestEntry, 12> kJinjaIsTests = {{
    {"defined",   [](const JVal& v) { return v.kind != JKind::None; }},
    {"undefined", [](const JVal& v) { return v.kind == JKind::None; }},
    {"none",      [](const JVal& v) { return v.kind == JKind::None; }},
    {"None",      [](const JVal& v) { return v.kind == JKind::None; }},
    {"true",      [](const JVal& v) { return v.kind == JKind::Bool && v.b; }},
    {"True",      [](const JVal& v) { return v.kind == JKind::Bool && v.b; }},
    {"false",     [](const JVal& v) { return v.kind == JKind::Bool && !v.b; }},
    {"False",     [](const JVal& v) { return v.kind == JKind::Bool && !v.b; }},
    {"string",    [](const JVal& v) { return v.kind == JKind::Str || v.kind == JKind::RawJson; }},
    {"mapping",   is_test_mapping},
    {"iterable",  [](const JVal& v) {
        return v.kind == JKind::List || v.kind == JKind::MessagesList ||
               v.kind == JKind::ToolsList || v.kind == JKind::ToolCallsList ||
               v.kind == JKind::Dict || v.kind == JKind::Str || v.kind == JKind::RawJson;
    }},
    {"sequence",  [](const JVal& v) {
        return v.kind == JKind::List || v.kind == JKind::MessagesList ||
               v.kind == JKind::ToolsList || v.kind == JKind::ToolCallsList ||
               v.kind == JKind::Str || v.kind == JKind::RawJson;
    }},
}};

struct JinjaFilterEntry {
    std::string_view name;
    JVal (*fn)(const JVal&, const std::vector<JVal>&);
};

constexpr std::array<JinjaFilterEntry, 7> kJinjaFilters = {{
    {"tojson", [](const JVal& v, const std::vector<JVal>&) { return JVal::make_str(v.to_json()); }},
    {"trim",   [](const JVal& v, const std::vector<JVal>&) {
        std::string t = v.to_str();
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
        return JVal::make_str(std::move(t));
    }},
    {"string", [](const JVal& v, const std::vector<JVal>&) { return JVal::make_str(v.to_str()); }},
    {"lower",  [](const JVal& v, const std::vector<JVal>&) { return JVal::make_str(to_lower_copy(v.to_str())); }},
    {"upper",  [](const JVal& v, const std::vector<JVal>&) {
        std::string u = v.to_str();
        std::transform(u.begin(), u.end(), u.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return JVal::make_str(std::move(u));
    }},
    {"join",   [](const JVal& v, const std::vector<JVal>& args) {
        const std::string sep = args.empty() ? "" : args[0].to_str();
        if (v.kind != JKind::List || !v.list) return JVal::make_str(v.to_str());
        std::string res;
        for (size_t i = 0; i < v.list->size(); ++i) {
            if (i > 0) res += sep;
            res += (*v.list)[i].to_str();
        }
        return JVal::make_str(std::move(res));
    }},
    {"length", [](const JVal& v, const std::vector<JVal>&) {
        int64_t len = 0;
        if (v.kind == JKind::MessagesList && v.msgs) len = static_cast<int64_t>(v.msgs->size());
        else if (v.kind == JKind::ToolsList && v.tools) len = static_cast<int64_t>(v.tools->size());
        else if (v.kind == JKind::ToolCallsList && v.tcs) len = static_cast<int64_t>(v.tcs->size());
        else if (v.kind == JKind::List && v.list) len = static_cast<int64_t>(v.list->size());
        else if (v.kind == JKind::Dict && v.dict) len = static_cast<int64_t>(v.dict->size());
        else if (v.kind == JKind::Str || v.kind == JKind::RawJson) len = static_cast<int64_t>(v.s.size());
        return JVal::make_int(len);
    }},
}};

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
        bool matched = false;
        bool res = false;
        for (const auto& entry : kJinjaIsTests) {
            if (match_kw(s, p, entry.name)) {
                res = entry.fn(out);
                matched = true;
                break;
            }
        }
        if (!matched) {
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
            if (rhs.kind == JKind::List && rhs.list) {
                for (const auto& elem : *rhs.list) {
                    if (jval_equals(out, elem)) {
                        found = true;
                        break;
                    }
                }
            } else if (rhs.kind == JKind::Dict || rhs.kind == JKind::RawJson ||
                       rhs.kind == JKind::MsgObj || rhs.kind == JKind::ToolObj ||
                       rhs.kind == JKind::ToolCallObj) {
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
            bool handled = false;
            for (const auto& entry : kJinjaFilters) {
                if (entry.name == flt) {
                    out = entry.fn(out, f_pos);
                    handled = true;
                    break;
                }
            }
            if (!handled) {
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
