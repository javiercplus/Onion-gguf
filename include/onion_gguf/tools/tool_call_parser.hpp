#pragma once

#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/server/http_server.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

/**
 * A single parsed assistant turn: `content` has the `<think>`/`<tool_call>`
 * blocks stripped, `reasoning` holds the reasoning text, and `tool_calls`
 * holds every recognised call.
 */
struct ParsedTurn {
    std::string content;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    bool has_reasoning = false;

    [[nodiscard]] bool has_tool_calls() const noexcept { return !tool_calls.empty(); }
};

/**
 * Parses an assistant response, separating `<think>…</think>` reasoning from
 * native tool calls in every supported format:
 *   - ChatML / Qwen3 / Qwen4:  `<tool_call>{"name":…, "arguments":{…}}</tool_call>`
 *   - Ling / Bailing V3:       `<tool_call><function=NAME><parameter=K>V</parameter>…`
 *   - Harmony (gpt-oss):       `to=functions.NAME<|message|>{…}`
 * and plain JSON `{"name":…,"arguments":…}`.
 */
[[nodiscard]] ParsedTurn parse_agent_turn(std::string_view raw,
                                          const std::vector<std::string>& allowed_tools,
                                          ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek);

}  // namespace onion_gguf
