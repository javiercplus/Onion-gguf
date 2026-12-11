#pragma once

#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/server/http_json.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

struct ToolParam {
    std::string name;
    std::string type;  // "string" | "integer" | "number" | "boolean"
    std::string description;
    bool required = true;
};

struct ToolResult {
    bool ok = true;
    std::string content;  // observation text fed back to the model
};

struct ToolDef {
    std::string name;
    std::string description;
    std::vector<ToolParam> params;
    bool side_effect = false;      // needs user approval unless --auto-approve
    std::function<ToolResult(const detail::JsonObject& args)> handler;
    std::string parameters_json;   // optional explicit JSON schema; overrides generated
};

/**
 * Registry of callable tools with an OpenAI-compatible `ToolFunctionDef` view.
 * The built-in coding tools are confined to a workspace root directory.
 */
class ToolRegistry {
public:
    void add(ToolDef def);

    [[nodiscard]] bool has(std::string_view name) const;
    [[nodiscard]] bool empty() const noexcept { return tools_.empty(); }
    [[nodiscard]] const std::vector<std::string>& names() const noexcept { return names_; }
    [[nodiscard]] bool is_side_effect(std::string_view name) const;
    [[nodiscard]] std::vector<ToolFunctionDef> definitions() const;

    /** Parses `args_json` (object) and dispatches to the tool handler. */
    ToolResult call(std::string_view name, std::string_view args_json) const;

    [[nodiscard]] const std::vector<ToolDef>& tools() const noexcept { return tools_; }

private:
    std::vector<ToolDef> tools_;
    std::vector<std::string> names_;
};

/**
 * Registers the built-in coding tools (read_file, write_file, edit_file,
 * list_dir, grep_search, bash), confined to `workspace`. `timeout_ms` bounds
 * each `bash` invocation. Empty `workspace` means the current directory.
 */
void register_builtin_tools(ToolRegistry& registry, const std::string& workspace, int timeout_ms);

/** Serializes a ToolRegistry to an OpenAI `tools` JSON array (for debugging). */
[[nodiscard]] std::string tool_definitions_json(const ToolRegistry& registry);

}  // namespace onion_gguf
