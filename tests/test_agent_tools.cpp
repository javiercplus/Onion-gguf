// Phase Agent: native tool-call parsing + built-in coding tools + mock multi-turn.
#include "onion_gguf/tools/tool_call_parser.hpp"
#include "onion_gguf/tools/tool_registry.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace onion_gguf;

namespace {

const ToolCall* find_call(const std::vector<ToolCall>& calls, const std::string& name) {
    for (const auto& c : calls) {
        if (c.name == name) return &c;
    }
    return nullptr;
}

void test_tool_call_parsing() {
    // ChatML / Qwen3 / Qwen4: JSON inside <tool_call>
    {
        const std::string raw =
            "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"main.cpp\",\"limit\":5}}</tool_call>";
        const ParsedTurn t = parse_agent_turn(raw, {"read_file"});
        assert(t.has_tool_calls());
        assert(t.tool_calls.size() == 1);
        assert(t.tool_calls[0].name == "read_file");
        assert(t.tool_calls[0].arguments.find("main.cpp") != std::string::npos);
        assert(t.tool_calls[0].arguments.find("5") != std::string::npos);
    }
    // Ling / Bailing V3: XML <function=..><parameter=..>
    {
        const std::string raw =
            "<tool_call><function=list_dir><parameter=path>src</parameter></function></tool_call>";
        const ParsedTurn t = parse_agent_turn(raw, {"list_dir"});
        assert(t.has_tool_calls());
        assert(t.tool_calls[0].name == "list_dir");
        assert(t.tool_calls[0].arguments.find("src") != std::string::npos);
    }
    // Harmony (gpt-oss): to=functions.NAME<|message|>{...}<|call|>
    {
        const std::string raw = "to=functions.bash<|message|>{\"command\":\"ls -la\"}<|call|>";
        const ParsedTurn t = parse_agent_turn(raw, {"bash"});
        assert(t.has_tool_calls());
        assert(t.tool_calls[0].name == "bash");
        assert(t.tool_calls[0].arguments.find("ls -la") != std::string::npos);
    }
    // <think> reasoning separation from the tool call
    {
        const std::string raw =
            "<think>I should list the directory first.</think>"
            "<tool_call>{\"name\":\"list_dir\",\"arguments\":{}}</tool_call>";
        const ParsedTurn t = parse_agent_turn(raw, {"list_dir"});
        assert(t.has_tool_calls());
        assert(t.has_reasoning);
        assert(t.reasoning.find("list the directory") != std::string::npos);
        assert(t.content.find("<think>") == std::string::npos);
        assert(t.content.find("<tool_call>") == std::string::npos);
    }
    // Plain JSON object form
    {
        const ParsedTurn t = parse_agent_turn("{\"name\":\"read_file\",\"arguments\":{\"path\":\"x\"}}", {"read_file"});
        assert(t.has_tool_calls());
        assert(t.tool_calls[0].name == "read_file");
    }
    std::cout << "[PASS] tool_call parsing (ChatML/Qwen, Ling/Bailing, Harmony, think-split, JSON)\n";
}

void test_builtin_tools(const fs::path& ws) {
    ToolRegistry registry;
    register_builtin_tools(registry, ws.string(), 5000);
    assert(registry.has("read_file"));
    assert(registry.has("write_file"));
    assert(registry.has("edit_file"));
    assert(registry.has("list_dir"));
    assert(registry.has("grep_search"));
    assert(registry.has("bash"));
    assert(registry.is_side_effect("bash"));
    assert(registry.is_side_effect("write_file"));
    assert(!registry.is_side_effect("read_file"));

    // write_file + read_file with offset/limit
    ToolResult w = registry.call("write_file",
                                 "{\"path\":\"notes.txt\",\"content\":\"line0\\nline1\\nline2\\nline3\\n\"}");
    assert(w.ok);
    ToolResult r = registry.call("read_file", "{\"path\":\"notes.txt\"}");
    assert(r.ok && r.content.find("line2") != std::string::npos);
    ToolResult window = registry.call("read_file", "{\"path\":\"notes.txt\",\"offset\":1,\"limit\":2}");
    assert(window.ok);
    assert(window.content.find("line1") != std::string::npos);
    assert(window.content.find("line0") == std::string::npos);
    assert(window.content.find("line3") == std::string::npos);

    // edit_file exact replacement
    ToolResult e = registry.call(
        "edit_file", "{\"path\":\"notes.txt\",\"old_string\":\"line1\",\"new_string\":\"LINE_ONE\"}");
    assert(e.ok);
    ToolResult r2 = registry.call("read_file", "{\"path\":\"notes.txt\"}");
    assert(r2.content.find("LINE_ONE") != std::string::npos);
    assert(r2.content.find("line1") == std::string::npos);

    // edit_file missing old_string -> honest failure
    ToolResult e2 = registry.call(
        "edit_file", "{\"path\":\"notes.txt\",\"old_string\":\"does-not-exist\",\"new_string\":\"x\"}");
    assert(!e2.ok);

    // list_dir sees the file
    ToolResult ld = registry.call("list_dir", "{\"path\":\".\"}");
    assert(ld.ok && ld.content.find("notes.txt") != std::string::npos);

    // grep_search finds a pattern
    ToolResult g = registry.call("grep_search", "{\"pattern\":\"LINE_ONE\",\"path\":\".\"}");
    assert(g.ok && g.content.find("notes.txt") != std::string::npos);

    // bash capture + exit code
    ToolResult b = registry.call("bash", "{\"command\":\"echo onion_agent_ok\"}");
    assert(b.content.find("onion_agent_ok") != std::string::npos);
    assert(b.content.find("exit code: 0") != std::string::npos);

    // Workspace confinement: escaping paths must fail
    ToolResult esc = registry.call("read_file", "{\"path\":\"../../etc/passwd\"}");
    assert(!esc.ok);
    ToolResult escw = registry.call("write_file", "{\"path\":\"../escape.txt\",\"content\":\"x\"}");
    assert(!escw.ok);

    // definitions() produces parseable JSON with each tool name
    const std::string defs = tool_definitions_json(registry);
    assert(defs.find("\"read_file\"") != std::string::npos);
    assert(defs.find("\"bash\"") != std::string::npos);
    std::cout << "[PASS] built-in tools (read/write/edit/list/grep/bash + confinement)\n";
}

void test_mock_multi_turn() {
    // Mock an agent loop step: model emits a tool call, we execute it, feed the
    // observation back, then the model emits a second call. Verifies that the
    // registry dispatches repeatedly and call ids are stable/pass-through.
    ToolRegistry registry;
    registry.add(ToolDef{
        "get_counter", "Returns an incrementing counter", {}, false,
        [n = 0](const detail::JsonObject&) mutable -> ToolResult {
            return ToolResult{true, "counter=" + std::to_string(++n)};
        }});

    const ParsedTurn t1 = parse_agent_turn(
        "<tool_call>{\"name\":\"get_counter\",\"arguments\":{}}</tool_call>", registry.names());
    assert(t1.has_tool_calls());
    const ToolResult r1 = registry.call(t1.tool_calls[0].name, t1.tool_calls[0].arguments);
    assert(r1.ok && r1.content == "counter=1");

    const ParsedTurn t2 = parse_agent_turn(
        "<tool_call>{\"name\":\"get_counter\",\"arguments\":{}}</tool_call>", registry.names());
    const ToolResult r2 = registry.call(t2.tool_calls[0].name, t2.tool_calls[0].arguments);
    assert(r2.ok && r2.content == "counter=2");
    assert(!t1.tool_calls[0].id.empty());
    assert(t1.tool_calls[0].id != t2.tool_calls[0].id);
    std::cout << "[PASS] mock multi-turn agent flow (tool dispatch + ids)\n";
}

}  // namespace

int main() {
    test_tool_call_parsing();

    const fs::path ws = fs::temp_directory_path() / "onion_agent_tools_test";
    std::error_code ec;
    fs::remove_all(ws, ec);
    fs::create_directories(ws, ec);
    test_builtin_tools(ws);
    fs::remove_all(ws, ec);

    test_mock_multi_turn();
    std::cout << "ALL AGENT TOOL TESTS PASSED.\n";
    return 0;
}
