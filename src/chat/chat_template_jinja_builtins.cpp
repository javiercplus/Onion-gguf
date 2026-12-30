#include "chat_template_jinja.hpp"
#include "onion_gguf/server/http_json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <ctime>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onion_gguf {

bool exec_jinja_block(const std::vector<detail::JTok>& toks,
                      size_t& idx,
                      detail::JinjaEval& ev,
                      std::string& out,
                      bool stop_on_branch,
                      std::string* stop_tag,
                      std::string* err);

namespace detail {

namespace {

JVal json_to_jval(const JsonValue& jv) {
    if (jv.is_null()) return JVal::make_none();
    if (jv.is_bool()) return JVal::make_bool(jv.as_bool());
    if (jv.is_number()) return JVal::make_int(static_cast<int64_t>(jv.as_number()));
    if (jv.is_string()) return JVal::make_str(jv.as_string());
    if (jv.is_array()) {
        std::vector<JVal> items;
        items.reserve(jv.as_array().size());
        for (const auto& elem : jv.as_array()) {
            items.push_back(json_to_jval(elem));
        }
        return JVal::make_list(std::move(items));
    }
    if (jv.is_object()) return JVal::make_json(json_stringify(jv));
    return JVal::make_none();
}

std::string strip_chars(std::string_view s, std::string_view chars, bool left, bool right) {
    size_t start = 0;
    size_t end = s.size();
    auto is_match = [&](char c) {
        if (chars.empty()) return std::isspace(static_cast<unsigned char>(c)) != 0;
        return chars.find(c) != std::string_view::npos;
    };
    if (left) {
        while (start < end && is_match(s[start])) ++start;
    }
    if (right) {
        while (end > start && is_match(s[end - 1])) --end;
    }
    return std::string(s.substr(start, end - start));
}

template <typename Vec, typename MakeItem>
JVal slice_vec(const Vec& vec,
               bool has_start, int64_t start,
               bool has_end, int64_t end,
               bool has_step, int64_t step,
               MakeItem&& make_item) {
    const int64_t len = static_cast<int64_t>(vec.size());
    const int64_t st = has_step ? step : 1;
    if (st == 0) return JVal::make_list();
    auto norm_idx = [&](int64_t idx) {
        if (idx < 0) idx += len;
        if (st > 0) return std::clamp<int64_t>(idx, 0, len);
        return std::clamp<int64_t>(idx, -1, len - 1);
    };
    int64_t i0 = has_start ? norm_idx(start) : (st > 0 ? 0 : len - 1);
    int64_t i1 = has_end ? norm_idx(end) : (st > 0 ? len : -1);
    std::vector<JVal> out;
    if (st > 0) {
        for (int64_t i = i0; i < i1; i += st) {
            out.push_back(make_item(vec[static_cast<size_t>(i)]));
        }
    } else {
        for (int64_t i = i0; i > i1; i += st) {
            out.push_back(make_item(vec[static_cast<size_t>(i)]));
        }
    }
    return JVal::make_list(std::move(out));
}

struct JinjaStrMethodEntry {
    std::string_view name;
    JVal (*fn)(const std::string&, const std::vector<JVal>&);
};

JVal str_method_split(const std::string& s, const std::vector<JVal>& pos_args) {
    const std::string sep = pos_args.empty() ? "" : pos_args[0].to_str();
    std::vector<JVal> parts;
    if (sep.empty()) {
        size_t p = 0;
        while (p < s.size()) {
            while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
            if (p >= s.size()) break;
            size_t q = p;
            while (q < s.size() && !std::isspace(static_cast<unsigned char>(s[q]))) ++q;
            parts.push_back(JVal::make_str(s.substr(p, q - p)));
            p = q;
        }
    } else {
        size_t p = 0;
        for (;;) {
            const size_t hit = s.find(sep, p);
            if (hit == std::string::npos) {
                parts.push_back(JVal::make_str(s.substr(p)));
                break;
            }
            parts.push_back(JVal::make_str(s.substr(p, hit - p)));
            p = hit + sep.size();
        }
    }
    return JVal::make_list(std::move(parts));
}

constexpr std::array<JinjaStrMethodEntry, 8> kJinjaStrMethods = {{
    {"startswith", [](const std::string& s, const std::vector<JVal>& a) {
        return JVal::make_bool(std::string_view(s).starts_with(a.empty() ? "" : a[0].to_str()));
    }},
    {"endswith",   [](const std::string& s, const std::vector<JVal>& a) {
        return JVal::make_bool(std::string_view(s).ends_with(a.empty() ? "" : a[0].to_str()));
    }},
    {"strip",      [](const std::string& s, const std::vector<JVal>& a) {
        return JVal::make_str(strip_chars(s, a.empty() ? "" : a[0].to_str(), true, true));
    }},
    {"lstrip",     [](const std::string& s, const std::vector<JVal>& a) {
        return JVal::make_str(strip_chars(s, a.empty() ? "" : a[0].to_str(), true, false));
    }},
    {"rstrip",     [](const std::string& s, const std::vector<JVal>& a) {
        return JVal::make_str(strip_chars(s, a.empty() ? "" : a[0].to_str(), false, true));
    }},
    {"lower",      [](const std::string& s, const std::vector<JVal>&) {
        return JVal::make_str(to_lower_copy(s));
    }},
    {"upper",      [](const std::string& s, const std::vector<JVal>&) {
        std::string u = s;
        std::transform(u.begin(), u.end(), u.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return JVal::make_str(std::move(u));
    }},
    {"split",      str_method_split},
}};

}  // namespace

bool JinjaEval::call_builtin_or_macro(std::string_view name,
                                      const std::vector<JVal>& pos_args,
                                      const std::vector<std::pair<std::string, JVal>>& kw_args,
                                      JVal& out) {
    if (name == "namespace") {
        std::vector<std::pair<std::string, JVal>> entries;
        for (const auto& [k, v] : kw_args) {
            entries.emplace_back(k, v);
        }
        out = JVal::make_dict(std::move(entries));
        return true;
    }
    if (name == "strftime_now") {
        const std::string fmt = pos_args.empty() ? "%Y-%m-%d" : pos_args[0].to_str();
        const std::time_t now = std::time(nullptr);
        std::tm tm_buf{};
        localtime_r(&now, &tm_buf);
        char buf[128];
        const size_t n = std::strftime(buf, sizeof(buf), fmt.c_str(), &tm_buf);
        out = JVal::make_str(std::string(buf, n));
        return true;
    }
    if (name == "raise_exception") {
        if (err) *err = pos_args.empty() ? "Jinja raise_exception" : pos_args[0].to_str();
        return false;
    }
    auto mit = macros.find(std::string(name));
    if (mit != macros.end() && toks != nullptr) {
        const JMacro& m = mit->second;
        std::vector<std::pair<std::string, std::pair<bool, JVal>>> saved;
        saved.reserve(m.params.size());
        for (size_t i = 0; i < m.params.size(); ++i) {
            const std::string& pname = m.params[i];
            auto vit = vars.find(pname);
            saved.push_back({pname, {vit != vars.end(), vit != vars.end() ? vit->second : JVal::make_none()}});
            JVal arg_val = JVal::make_none();
            bool bound = false;
            if (i < pos_args.size()) {
                arg_val = pos_args[i];
                bound = true;
            } else {
                for (const auto& [kw, kv] : kw_args) {
                    if (kw == pname) {
                        arg_val = kv;
                        bound = true;
                        break;
                    }
                }
            }
            if (!bound && i < m.defaults.size() && !m.defaults[i].empty()) {
                if (!eval_expr(m.defaults[i], arg_val)) return false;
            }
            vars[pname] = std::move(arg_val);
        }
        size_t idx = m.body_start;
        std::string rendered;
        std::string stop_tag;
        const bool ok = exec_jinja_block(*toks, idx, *this, rendered, true, &stop_tag, err);
        for (const auto& [pname, prev] : saved) {
            if (prev.first) vars[pname] = prev.second;
            else vars.erase(pname);
        }
        if (!ok) return false;
        out = JVal::make_str(std::move(rendered));
        return true;
    }
    if (err) *err = "unknown Jinja function/macro: " + std::string(name);
    return false;
}

bool JinjaEval::call_method(const JVal& obj,
                            std::string_view method,
                            const std::vector<JVal>& pos_args,
                            JVal& out) {
    if (obj.kind == JKind::Str || obj.kind == JKind::RawJson) {
        for (const auto& entry : kJinjaStrMethods) {
            if (entry.name == method) {
                out = entry.fn(obj.s, pos_args);
                return true;
            }
        }
    }
    if (method == "items") {
        std::vector<JVal> pairs;
        if (obj.kind == JKind::Dict && obj.dict) {
            for (const auto& [k, v] : *obj.dict) {
                pairs.push_back(JVal::make_list({JVal::make_str(k), v}));
            }
        } else if (obj.kind == JKind::RawJson) {
            try {
                const JsonValue parsed = JsonParser(obj.s).parse();
                if (parsed.is_object()) {
                    for (const auto& [k, v] : parsed.as_object()) {
                        pairs.push_back(JVal::make_list({JVal::make_str(k), json_to_jval(v)}));
                    }
                }
            } catch (...) {
            }
        }
        out = JVal::make_list(std::move(pairs));
        return true;
    }
    if (err) *err = "unsupported Jinja method: " + std::string(method);
    return false;
}

bool JinjaEval::resolve_slice(const JVal& obj,
                              bool has_start, int64_t start,
                              bool has_end, int64_t end,
                              bool has_step, int64_t step,
                              JVal& out) {
    if (obj.kind == JKind::MessagesList && obj.msgs) {
        out = slice_vec(*obj.msgs, has_start, start, has_end, end, has_step, step, [](const ChatMessage& m) {
            JVal v; v.kind = JKind::MsgObj; v.msg = &m; return v;
        });
        return true;
    }
    if (obj.kind == JKind::ToolsList && obj.tools) {
        out = slice_vec(*obj.tools, has_start, start, has_end, end, has_step, step, [](const ToolFunctionDef& t) {
            JVal v; v.kind = JKind::ToolObj; v.tool = &t; return v;
        });
        return true;
    }
    if (obj.kind == JKind::ToolCallsList && obj.tcs) {
        out = slice_vec(*obj.tcs, has_start, start, has_end, end, has_step, step, [](const ToolCall& tc) {
            JVal v; v.kind = JKind::ToolCallObj; v.tc = &tc; return v;
        });
        return true;
    }
    if (obj.kind == JKind::List && obj.list) {
        out = slice_vec(*obj.list, has_start, start, has_end, end, has_step, step, [](const JVal& v) { return v; });
        return true;
    }
    if (obj.kind == JKind::Str || obj.kind == JKind::RawJson) {
        const JVal chars = slice_vec(obj.s, has_start, start, has_end, end, has_step, step, [](char c) {
            return JVal::make_str(std::string(1, c));
        });
        std::string res;
        if (chars.list) {
            for (const auto& ch : *chars.list) res += ch.s;
        }
        out = JVal::make_str(std::move(res));
        return true;
    }
    out = JVal::make_none();
    return true;
}

bool JinjaEval::resolve_subscript(const JVal& obj, const JVal& key, JVal& out) {
    if (key.kind == JKind::Int) {
        auto idx_vec = [&](const auto* vec, auto make_obj) -> JVal {
            if (!vec || vec->empty()) return JVal::make_none();
            const int64_t len = static_cast<int64_t>(vec->size());
            const int64_t norm = (key.i < 0) ? (len + key.i) : key.i;
            if (norm < 0 || norm >= len) return JVal::make_none();
            return make_obj(&(*vec)[static_cast<size_t>(norm)]);
        };
        if (obj.kind == JKind::MessagesList) {
            out = idx_vec(obj.msgs, [](const ChatMessage* m) { JVal v; v.kind = JKind::MsgObj; v.msg = m; return v; });
            return true;
        }
        if (obj.kind == JKind::ToolsList) {
            out = idx_vec(obj.tools, [](const ToolFunctionDef* t) { JVal v; v.kind = JKind::ToolObj; v.tool = t; return v; });
            return true;
        }
        if (obj.kind == JKind::ToolCallsList) {
            out = idx_vec(obj.tcs, [](const ToolCall* tc) { JVal v; v.kind = JKind::ToolCallObj; v.tc = tc; return v; });
            return true;
        }
        if (obj.kind == JKind::List) {
            out = idx_vec(obj.list.get(), [](const JVal* item) { return *item; });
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
            JVal v; v.kind = JKind::ToolCallsList; v.tcs = &obj.msg->tool_calls; out = v; return true;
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
    if (obj.kind == JKind::RawJson) {
        try {
            const JsonValue parsed = JsonParser(obj.s).parse();
            if (parsed.is_object()) {
                const auto& jobj = parsed.as_object();
                auto it = jobj.find(std::string(attr));
                if (it != jobj.end()) {
                    out = json_to_jval(it->second);
                    return true;
                }
            }
        } catch (...) {
        }
        out = JVal::make_none();
        return true;
    }
    if (obj.kind == JKind::Dict && obj.dict) {
        for (const auto& [k, v] : *obj.dict) {
            if (k == attr) { out = v; return true; }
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
