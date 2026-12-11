#include "onion_gguf/tools/mcp_client.hpp"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace onion_gguf {

namespace {

std::string mcp_result_text(const detail::JsonValue& result) {
    if (!result.is_object()) return detail::json_stringify(result);
    const auto& obj = result.as_object();
    auto it = obj.find("content");
    if (it != obj.end() && it->second.is_array()) {
        std::string out;
        for (const auto& c : it->second.as_array()) {
            if (c.is_object()) {
                const auto& co = c.as_object();
                auto t = co.find("text");
                if (t != co.end() && t->second.is_string()) {
                    if (!out.empty()) out += "\n";
                    out += t->second.as_string();
                }
            }
        }
        if (!out.empty()) return out;
    }
    return detail::json_stringify(result);
}

}  // namespace

McpClient::McpClient(McpServerSpec spec) : spec_(std::move(spec)) {
    int in_pipe[2];
    int out_pipe[2];
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
        throw std::runtime_error("McpClient: pipe() failed for '" + spec_.name + "'");
    }
    const pid_t pid = fork();
    if (pid < 0) {
        throw std::runtime_error("McpClient: fork() failed for '" + spec_.name + "'");
    }
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        close(in_pipe[0]);
        close(in_pipe[1]);
        close(out_pipe[0]);
        close(out_pipe[1]);
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(spec_.command.c_str()));
        for (const auto& a : spec_.args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        execvp(spec_.command.c_str(), argv.data());
        _exit(127);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    write_fd_ = in_pipe[1];
    read_fd_ = out_pipe[0];
    pid_ = pid;
}

McpClient::~McpClient() {
    if (write_fd_ >= 0) close(write_fd_);
    if (read_fd_ >= 0) close(read_fd_);
    if (pid_ > 0) {
        kill(static_cast<pid_t>(pid_), SIGTERM);
        int status = 0;
        waitpid(static_cast<pid_t>(pid_), &status, 0);
    }
}

void McpClient::write_all(std::string_view data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = write(write_fd_, data.data() + off, data.size() - off);
        if (n <= 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("McpClient: write to '" + spec_.name + "' failed");
        }
        off += static_cast<size_t>(n);
    }
}

std::string McpClient::read_line() {
    while (true) {
        const size_t nl = read_buf_.find('\n');
        if (nl != std::string::npos) {
            std::string line = read_buf_.substr(0, nl);
            read_buf_.erase(0, nl + 1);
            return line;
        }
        char buf[4096];
        const ssize_t n = read(read_fd_, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            return {};
        }
        if (n == 0) return {};
        read_buf_.append(buf, static_cast<size_t>(n));
    }
}

void McpClient::notify(std::string_view method, std::string_view params_json) {
    std::string msg = "{\"jsonrpc\":\"2.0\",\"method\":\"" + std::string(method) + "\"";
    if (!params_json.empty()) msg += ",\"params\":" + std::string(params_json);
    msg += "}\n";
    write_all(msg);
}

detail::JsonValue McpClient::request(std::string_view method, std::string_view params_json) {
    const long long id = next_id_++;
    std::string msg = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) + ",\"method\":\"" +
                      std::string(method) + "\",\"params\":" + std::string(params_json) + "}\n";
    write_all(msg);

    while (true) {
        const std::string line = read_line();
        if (line.empty()) {
            throw std::runtime_error("McpClient: '" + spec_.name + "' closed the pipe");
        }
        detail::JsonValue v;
        try {
            v = detail::JsonParser(line).parse();
        } catch (...) {
            continue;  // ignore non-JSON / log noise on stdout
        }
        if (!v.is_object()) continue;
        const auto& obj = v.as_object();
        auto id_it = obj.find("id");
        if (id_it == obj.end() || !id_it->second.is_number()) continue;  // notification
        if (static_cast<long long>(id_it->second.as_number()) != id) continue;
        auto err_it = obj.find("error");
        if (err_it != obj.end() && !err_it->second.is_null()) {
            throw std::runtime_error("McpClient '" + spec_.name + "' error: " +
                                     detail::json_stringify(err_it->second));
        }
        auto res_it = obj.find("result");
        return (res_it == obj.end()) ? detail::JsonValue{nullptr} : res_it->second;
    }
}

detail::JsonValue McpClient::call_tool(std::string_view name, std::string_view args_json) {
    std::string params = "{\"name\":\"" + detail::json_escape(name) + "\",\"arguments\":" +
                         (args_json.empty() ? std::string("{}") : std::string(args_json)) + "}";
    return request("tools/call", params);
}

void McpClient::initialize() {
    const std::string params =
        "{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},"
        "\"clientInfo\":{\"name\":\"onion-gguf\",\"version\":\"1.0\"}}";
    request("initialize", params);
    notify("notifications/initialized", "");
}

void McpClient::register_tools(ToolRegistry& registry) {
    const detail::JsonValue result = request("tools/list", "{}");
    if (!result.is_object()) return;
    const auto& obj = result.as_object();
    auto tools_it = obj.find("tools");
    if (tools_it == obj.end() || !tools_it->second.is_array()) return;

    auto self = shared_from_this();
    for (const auto& tool : tools_it->second.as_array()) {
        if (!tool.is_object()) continue;
        const auto& to = tool.as_object();
        auto name_it = to.find("name");
        if (name_it == to.end() || !name_it->second.is_string()) continue;
        const std::string tname = name_it->second.as_string();

        ToolDef def;
        def.name = tname;
        def.side_effect = true;  // unknown MCP tools require approval by default
        def.description = spec_.name + ": " + tname;
        auto desc_it = to.find("description");
        if (desc_it != to.end() && desc_it->second.is_string()) {
            def.description = desc_it->second.as_string();
        }
        std::string schema = "{\"type\":\"object\",\"properties\":{}}";
        auto schema_it = to.find("inputSchema");
        if (schema_it != to.end()) {
            schema = detail::json_stringify(schema_it->second);
        }
        def.parameters_json = schema;
        def.handler = [self, tname](const detail::JsonObject& args) -> ToolResult {
            const std::string args_json = detail::json_stringify(detail::JsonValue{args});
            try {
                const detail::JsonValue res = self->call_tool(tname, args_json);
                bool is_error = false;
                if (res.is_object()) {
                    auto e = res.as_object().find("isError");
                    if (e != res.as_object().end()) is_error = e->second.as_bool(false);
                }
                return ToolResult{!is_error, mcp_result_text(res)};
            } catch (const std::exception& ex) {
                return ToolResult{false, std::string("MCP tool error: ") + ex.what()};
            }
        };
        // Preserve the raw input schema through a single passthrough pseudo-param
        // is not needed; store schema via a custom definition below.
        def.params.clear();
        registry.add(std::move(def));
    }
}

size_t load_mcp_servers(const std::string& config_path, ToolRegistry& registry, std::string* err) {
    std::ifstream f(config_path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open MCP config: " + config_path;
        return 0;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    detail::JsonValue root;
    try {
        root = detail::JsonParser(ss.str()).parse();
    } catch (const std::exception& e) {
        if (err) *err = std::string("invalid MCP config JSON: ") + e.what();
        return 0;
    }
    if (!root.is_object()) {
        if (err) *err = "MCP config root must be an object";
        return 0;
    }
    auto servers_it = root.as_object().find("mcpServers");
    if (servers_it == root.as_object().end() || !servers_it->second.is_object()) {
        if (err) *err = "MCP config missing 'mcpServers' object";
        return 0;
    }

    size_t attached = 0;
    for (const auto& [name, spec_val] : servers_it->second.as_object()) {
        if (!spec_val.is_object()) continue;
        const auto& so = spec_val.as_object();
        McpServerSpec spec;
        spec.name = name;
        auto cmd_it = so.find("command");
        if (cmd_it == so.end() || !cmd_it->second.is_string()) continue;
        spec.command = cmd_it->second.as_string();
        auto args_it = so.find("args");
        if (args_it != so.end() && args_it->second.is_array()) {
            for (const auto& a : args_it->second.as_array()) {
                if (a.is_string()) spec.args.push_back(a.as_string());
            }
        }
        try {
            auto client = std::make_shared<McpClient>(std::move(spec));
            client->initialize();
            client->register_tools(registry);
            ++attached;  // client kept alive by handler lambdas holding shared_ptr
        } catch (const std::exception& e) {
            if (err) *err = std::string("MCP server '") + name + "' failed: " + e.what();
        }
    }
    return attached;
}

}  // namespace onion_gguf
