#pragma once

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/tools/tool_registry.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

struct McpServerSpec {
    std::string name;
    std::string command;
    std::vector<std::string> args;
};

/**
 * Minimal MCP client speaking JSON-RPC 2.0 over POSIX pipes
 * (fork + execvp + pipe). Supports `initialize`, `tools/list`, and
 * `tools/call`. Move-only (owns the child process and pipe fds).
 */
class McpClient : public std::enable_shared_from_this<McpClient> {
public:
    explicit McpClient(McpServerSpec spec);
    ~McpClient();

    McpClient(const McpClient&) = delete;
    McpClient& operator=(const McpClient&) = delete;

    void initialize();

    /** Calls `tools/list` and registers each tool into `registry`. */
    void register_tools(ToolRegistry& registry);

private:
    detail::JsonValue request(std::string_view method, std::string_view params_json);
    void notify(std::string_view method, std::string_view params_json);
    detail::JsonValue call_tool(std::string_view name, std::string_view args_json);

    std::string read_line();
    void write_all(std::string_view data);

    McpServerSpec spec_;
    int write_fd_ = -1;
    int read_fd_ = -1;
    long long pid_ = -1;
    long long next_id_ = 1;
    std::string read_buf_;
};

/**
 * Loads `{"mcpServers": {"name": {"command": "...", "args": [...]}}}` from
 * `config_path`, spawns each server, initializes it, and registers its tools
 * into `registry`. Returns the number of servers attached; on parse/spawn
 * failure returns 0 and (if `err` is non-null) fills `*err` with the reason.
 */
size_t load_mcp_servers(const std::string& config_path, ToolRegistry& registry, std::string* err);

}  // namespace onion_gguf
