#include "onion_gguf/tools/tool_call_parser.hpp"

namespace onion_gguf {

ParsedTurn parse_agent_turn(std::string_view raw,
                            const std::vector<std::string>& allowed_tools,
                            ReasoningFormat reasoning_format) {
    ParsedAssistantOutput parsed = parse_assistant_output(raw, allowed_tools, reasoning_format);
    ParsedTurn turn;
    turn.content = std::move(parsed.content);
    turn.reasoning = std::move(parsed.reasoning_content);
    turn.has_reasoning = parsed.has_reasoning;
    turn.tool_calls = std::move(parsed.tool_calls);
    return turn;
}

}  // namespace onion_gguf
