#include "onion_gguf/tools/tool_registry.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <regex>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace onion_gguf {

namespace fs = std::filesystem;

namespace {

std::string arg_str(const detail::JsonObject& o, const std::string& k, const std::string& def = "") {
    auto it = o.find(k);
    if (it == o.end() || !it->second.is_string()) return def;
    return it->second.as_string();
}

long arg_int(const detail::JsonObject& o, const std::string& k, long def) {
    auto it = o.find(k);
    if (it == o.end()) return def;
    if (it->second.is_number()) return static_cast<long>(it->second.as_number());
    if (it->second.is_string()) {
        try {
            return std::stol(it->second.as_string());
        } catch (...) {
        }
    }
    return def;
}

std::string require_str(const detail::JsonObject& o, const std::string& k) {
    auto it = o.find(k);
    if (it == o.end() || !it->second.is_string()) {
        throw std::runtime_error("missing required string argument '" + k + "'");
    }
    return it->second.as_string();
}

// Resolves `rel` against `root` and rejects anything that escapes it.
fs::path resolve_confined(const fs::path& root, const std::string& rel, bool for_write) {
    std::error_code ec;
    fs::path croot = fs::weakly_canonical(root, ec);
    if (ec) croot = fs::absolute(root, ec).lexically_normal();

    fs::path p(rel);
    fs::path abs = p.is_absolute() ? p : (croot / p);
    fs::path canon;
    if (for_write) {
        fs::path parent = fs::weakly_canonical(abs.parent_path(), ec);
        if (ec) parent = abs.parent_path().lexically_normal();
        canon = (parent / abs.filename()).lexically_normal();
    } else {
        canon = fs::weakly_canonical(abs, ec);
        if (ec) canon = abs.lexically_normal();
    }

    fs::path rp = canon.lexically_relative(croot);
    if (rp.empty() || (!rp.empty() && *rp.begin() == "..")) {
        throw std::runtime_error("path escapes workspace: " + rel);
    }
    return canon;
}

std::string read_file_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open for reading: " + p.string());
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

ToolResult run_shell(const std::string& command, int timeout_ms) {
    int pfd[2];
    if (pipe(pfd) != 0) {
        return ToolResult{false, std::string("bash: pipe() failed: ") + std::strerror(errno)};
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return ToolResult{false, "bash: fork() failed"};
    }
    if (pid == 0) {
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        execl("/bin/sh", "sh", "-c", command.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pfd[1]);

    std::string out;
    char buf[4096];
    bool timed_out = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   deadline - std::chrono::steady_clock::now())
                                   .count();
        if (remaining <= 0) {
            timed_out = true;
            break;
        }
        struct pollfd pfd_in { pfd[0], POLLIN, 0 };
        const int pr = poll(&pfd_in, 1, static_cast<int>(remaining));
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            timed_out = true;
            break;
        }
        const ssize_t n = read(pfd[0], buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    close(pfd[0]);

    int status = 0;
    if (timed_out) {
        kill(pid, SIGKILL);
    }
    waitpid(pid, &status, 0);

    int code = 0;
    if (WIFEXITED(status)) {
        code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        code = 128 + WTERMSIG(status);
    }
    if (out.size() > 200000) {
        out = out.substr(0, 200000) + "\n...[output truncated]";
    }
    out += "\n[exit code: " + std::to_string(code) + (timed_out ? ", TIMEOUT" : "") + "]";
    return ToolResult{!timed_out && code == 0, out};
}

bool looks_binary(const std::string& data) {
    const size_t n = std::min<size_t>(data.size(), 4096);
    for (size_t i = 0; i < n; ++i) {
        if (data[i] == '\0') return true;
    }
    return false;
}

bool skip_dir_name(const std::string& name) {
    return name == ".git" || name == "build" || name == "build-cpu" || name == "build-cuda" ||
           name == "node_modules" || name == "__pycache__" || name == "third_party" ||
           name == ".cache" || name == "graphify-out";
}

}  // namespace

void ToolRegistry::add(ToolDef def) {
    names_.push_back(def.name);
    tools_.push_back(std::move(def));
}

bool ToolRegistry::has(std::string_view name) const {
    for (const auto& t : tools_) {
        if (t.name == name) return true;
    }
    return false;
}

bool ToolRegistry::is_side_effect(std::string_view name) const {
    for (const auto& t : tools_) {
        if (t.name == name) return t.side_effect;
    }
    return false;
}

std::vector<ToolFunctionDef> ToolRegistry::definitions() const {
    std::vector<ToolFunctionDef> out;
    out.reserve(tools_.size());
    for (const auto& t : tools_) {
        detail::JsonObject props;
        detail::JsonArray required;
        for (const auto& p : t.params) {
            detail::JsonObject spec;
            spec["type"] = detail::JsonValue{p.type};
            if (!p.description.empty()) spec["description"] = detail::JsonValue{p.description};
            props[p.name] = detail::JsonValue{spec};
            if (p.required) required.push_back(detail::JsonValue{p.name});
        }
        detail::JsonObject schema;
        schema["type"] = detail::JsonValue{std::string("object")};
        schema["properties"] = detail::JsonValue{props};
        schema["required"] = detail::JsonValue{required};
        out.push_back(ToolFunctionDef{t.name, t.description,
                                      t.parameters_json.empty()
                                          ? detail::json_stringify(detail::JsonValue{schema})
                                          : t.parameters_json});
    }
    return out;
}

ToolResult ToolRegistry::call(std::string_view name, std::string_view args_json) const {
    const ToolDef* def = nullptr;
    for (const auto& t : tools_) {
        if (t.name == name) {
            def = &t;
            break;
        }
    }
    if (def == nullptr || !def->handler) {
        return ToolResult{false, "unknown tool: " + std::string(name)};
    }
    detail::JsonObject args;
    const std::string trimmed = detail::trim_ascii(args_json);
    if (!trimmed.empty()) {
        try {
            detail::JsonValue v = detail::JsonParser(trimmed).parse();
            if (v.is_object()) args = v.as_object();
        } catch (const std::exception& e) {
            return ToolResult{false, std::string("invalid arguments JSON: ") + e.what()};
        }
    }
    try {
        return def->handler(args);
    } catch (const std::exception& e) {
        return ToolResult{false, std::string(e.what())};
    }
}

void register_builtin_tools(ToolRegistry& registry, const std::string& workspace, int timeout_ms) {
    fs::path root = workspace.empty() ? fs::current_path() : fs::path(workspace);
    std::error_code ec;
    if (!fs::exists(root, ec)) {
        fs::create_directories(root, ec);
    }
    const int timeout = timeout_ms > 0 ? timeout_ms : 30000;

    registry.add(ToolDef{
        "read_file",
        "Read a UTF-8 text file from the workspace. Returns the raw contents. "
        "`offset` (0-based line) and `limit` (line count, 0 = to end) select a window.",
        {{"path", "string", "Path relative to the workspace root", true},
         {"offset", "integer", "First line to return (0-based, default 0)", false},
         {"limit", "integer", "Number of lines to return (0 = to end)", false}},
        false,
        [root](const detail::JsonObject& a) -> ToolResult {
            const fs::path p = resolve_confined(root, require_str(a, "path"), false);
            const std::string data = read_file_text(p);
            const long offset = std::max<long>(0, arg_int(a, "offset", 0));
            const long limit = std::max<long>(0, arg_int(a, "limit", 0));
            if (offset == 0 && limit == 0) {
                return ToolResult{true, data};
            }
            std::string out;
            long line = 0;
            size_t start = 0;
            while (start <= data.size()) {
                const size_t nl = data.find('\n', start);
                const size_t end = (nl == std::string::npos) ? data.size() : nl;
                if (line >= offset) {
                    if (limit > 0 && line >= offset + limit) break;
                    out.append(data, start, end - start);
                    if (nl != std::string::npos) out.push_back('\n');
                }
                if (nl == std::string::npos) break;
                start = nl + 1;
                ++line;
            }
            return ToolResult{true, out};
        }});

    registry.add(ToolDef{
        "write_file",
        "Create or overwrite a file in the workspace with the given content.",
        {{"path", "string", "Path relative to the workspace root", true},
         {"content", "string", "Full file contents to write", true}},
        true,
        [root](const detail::JsonObject& a) -> ToolResult {
            const fs::path p = resolve_confined(root, require_str(a, "path"), true);
            const std::string content = require_str(a, "content");
            std::error_code ec;
            if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            if (!f) return ToolResult{false, "write_file: cannot open for writing: " + p.string()};
            f.write(content.data(), static_cast<std::streamsize>(content.size()));
            return ToolResult{true, "wrote " + std::to_string(content.size()) + " bytes to " + p.string()};
        }});

    registry.add(ToolDef{
        "edit_file",
        "Exact string replacement: replaces the first occurrence of `old_string` "
        "with `new_string` in a workspace file.",
        {{"path", "string", "Path relative to the workspace root", true},
         {"old_string", "string", "Exact text to find", true},
         {"new_string", "string", "Replacement text", true}},
        true,
        [root](const detail::JsonObject& a) -> ToolResult {
            const fs::path p = resolve_confined(root, require_str(a, "path"), false);
            const std::string old_s = require_str(a, "old_string");
            const std::string new_s = arg_str(a, "new_string");
            if (old_s.empty()) return ToolResult{false, "edit_file: old_string must be non-empty"};
            std::string data = read_file_text(p);
            const size_t pos = data.find(old_s);
            if (pos == std::string::npos) {
                return ToolResult{false, "edit_file: old_string not found in " + p.string()};
            }
            data.replace(pos, old_s.size(), new_s);
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            if (!f) return ToolResult{false, "edit_file: cannot open for writing: " + p.string()};
            f.write(data.data(), static_cast<std::streamsize>(data.size()));
            return ToolResult{true, "edited " + p.string() + " (1 replacement)"};
        }});

    registry.add(ToolDef{
        "list_dir",
        "List directory entries in the workspace (directories suffixed with '/').",
        {{"path", "string", "Directory relative to the workspace root (default '.')", false}},
        false,
        [root](const detail::JsonObject& a) -> ToolResult {
            const std::string rel = arg_str(a, "path", ".");
            const fs::path p = resolve_confined(root, rel, false);
            std::vector<std::string> entries;
            std::error_code ec;
            for (const auto& e : fs::directory_iterator(p, ec)) {
                std::string name = e.path().filename().string();
                if (e.is_directory()) name += "/";
                entries.push_back(name);
            }
            if (ec) return ToolResult{false, "list_dir: " + ec.message()};
            std::sort(entries.begin(), entries.end());
            std::string out;
            for (const auto& e : entries) out += e + "\n";
            return ToolResult{true, out};
        }});

    registry.add(ToolDef{
        "grep_search",
        "Recursively search text files in the workspace for a regular expression. "
        "Returns `path:line: text` matches (capped at 200).",
        {{"pattern", "string", "ECMAScript regular expression", true},
         {"path", "string", "Subdirectory to search (default '.')", false}},
        false,
        [root](const detail::JsonObject& a) -> ToolResult {
            const std::string pattern = require_str(a, "pattern");
            const fs::path base = resolve_confined(root, arg_str(a, "path", "."), false);
            std::regex re;
            try {
                re = std::regex(pattern, std::regex::ECMAScript);
            } catch (const std::exception& e) {
                return ToolResult{false, std::string("grep_search: bad regex: ") + e.what()};
            }
            std::string out;
            int matches = 0;
            std::error_code ec;
            for (auto it = fs::recursive_directory_iterator(
                     base, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) break;
                if (matches >= 200) break;
                const fs::path& ep = it->path();
                if (it->is_directory()) {
                    if (skip_dir_name(ep.filename().string())) it.disable_recursion_pending();
                    continue;
                }
                if (!it->is_regular_file()) continue;
                const std::string ext = ep.extension().string();
                if (ext == ".gguf" || ext == ".bin" || ext == ".o" || ext == ".a" || ext == ".so") continue;
                std::ifstream f(ep, std::ios::binary);
                if (!f) continue;
                std::stringstream ss;
                ss << f.rdbuf();
                const std::string data = ss.str();
                if (looks_binary(data)) continue;
                std::istringstream lines(data);
                std::string line;
                long lineno = 0;
                const fs::path relp = fs::relative(ep, root, ec);
                while (std::getline(lines, line) && matches < 200) {
                    ++lineno;
                    if (std::regex_search(line, re)) {
                        out += (ec ? ep.string() : relp.string()) + ":" + std::to_string(lineno) + ": " + line + "\n";
                        ++matches;
                    }
                }
            }
            if (matches == 0) return ToolResult{true, "no matches"};
            return ToolResult{true, out};
        }});

    registry.add(ToolDef{
        "bash",
        "Run a shell command (via /bin/sh -c) with a timeout. Returns combined "
        "stdout+stderr and the exit code.",
        {{"command", "string", "Shell command to execute", true}},
        true,
        [timeout](const detail::JsonObject& a) -> ToolResult {
            const std::string command = require_str(a, "command");
            const long t = arg_int(a, "timeout_ms", timeout);
            return run_shell(command, static_cast<int>(t > 0 ? t : timeout));
        }});
}

std::string tool_definitions_json(const ToolRegistry& registry) {
    std::string out = "[";
    const auto defs = registry.definitions();
    for (size_t i = 0; i < defs.size(); ++i) {
        if (i > 0) out += ",";
        out += "{\"type\":\"function\",\"function\":{\"name\":\"" + detail::json_escape(defs[i].name) +
               "\",\"description\":\"" + detail::json_escape(defs[i].description) +
               "\",\"parameters\":" + defs[i].parameters_json + "}}";
    }
    out += "]";
    return out;
}

}  // namespace onion_gguf
