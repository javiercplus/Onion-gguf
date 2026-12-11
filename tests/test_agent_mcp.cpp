// MCP client integration: spawn the example stdio server, handshake, list tools, call.
#include "onion_gguf/tools/mcp_client.hpp"
#include "onion_gguf/tools/tool_registry.hpp"

#include <cassert>
#include <iostream>
#include <memory>
#include <string>

#ifndef ONION_SOURCE_DIR
#define ONION_SOURCE_DIR "."
#endif

using namespace onion_gguf;

int main() {
    const std::string server_path = std::string(ONION_SOURCE_DIR) + "/examples/mcp_echo_time_server.py";

    ToolRegistry registry;
    try {
        McpServerSpec spec{"echo-time", "python3", {server_path}};
        auto client = std::make_shared<McpClient>(spec);
        client->initialize();  // JSON-RPC initialize handshake + initialized notification
        client->register_tools(registry);  // tools/list -> register into registry
    } catch (const std::exception& e) {
        std::cout << "[SKIP] could not start python3 MCP server: " << e.what() << "\n";
        return 0;  // do not fail the suite on machines without python3
    }

    assert(registry.has("get_current_time"));
    assert(registry.has("get_system_info"));

    // tools/call get_current_time -> ISO 8601 text
    const ToolResult t = registry.call("get_current_time", "{}");
    assert(t.ok);
    assert(!t.content.empty());
    assert(t.content.find('T') != std::string::npos);
    std::cout << "[PASS] get_current_time -> " << t.content << "\n";

    // tools/call get_system_info -> platform / python summary
    const ToolResult s = registry.call("get_system_info", "{}");
    assert(s.ok);
    assert(s.content.find("platform=") != std::string::npos);
    assert(s.content.find("python=") != std::string::npos);
    std::cout << "[PASS] get_system_info -> " << s.content << "\n";

    // Invalid JSON arguments must be rejected cleanly (no crash)
    const ToolResult bad = registry.call("get_current_time", "{not valid json");
    assert(!bad.ok);

    // Unknown tool must be rejected cleanly
    const ToolResult missing = registry.call("does_not_exist", "{}");
    assert(!missing.ok);

    std::cout << "ALL MCP CLIENT INTEGRATION TESTS PASSED.\n";
    return 0;
}
