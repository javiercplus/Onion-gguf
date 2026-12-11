#include "onion_gguf/server/http_server.hpp"
#include <iostream>

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

AssistantStreamParser::AssistantStreamParser(std::vector<std::string> allowed_tools,
                                             bool verbose,
                                             ReasoningFormat reasoning_format)
    : tools_active_(!allowed_tools.empty())
    , verbose_(verbose)
    , reasoning_format_(reasoning_format) {
    for (auto& name : allowed_tools) {
        if (!name.empty()) {
            allowed_tools_.insert(std::move(name));
        }
    }
}

bool AssistantStreamParser::is_allowed_tool_name(std::string_view name) const {
    if (name.empty() || to_lower_ascii(name) == "none") {
        return false;
    }
    if (allowed_tools_.empty()) {
        return true;
    }
    return allowed_tools_.find(std::string(name)) != allowed_tools_.end();
}
std::vector<StreamDeltaEvent> AssistantStreamParser::finish() {
    std::vector<StreamDeltaEvent> events;
    if (buf_.empty()) {
        return events;
    }
    if (mode_ == Mode::Reasoning) {
        StreamDeltaEvent ev;
        ev.kind = StreamDeltaEvent::Kind::ReasoningContent;
        ev.text = std::move(buf_);
        events.push_back(std::move(ev));
    } else if (mode_ == Mode::HarmonyToolCall) {
        ToolCall tc;
        if (try_parse_harmony_tool_call(buf_, tc) && is_allowed_tool_name(tc.name)) {
            StreamDeltaEvent ev;
            ev.kind = StreamDeltaEvent::Kind::ToolCall;
            ev.tool_index = tool_call_count_++;
            ev.tool_call = std::move(tc);
            events.push_back(std::move(ev));
        } else {
            StreamDeltaEvent ev;
            ev.kind = StreamDeltaEvent::Kind::Content;
            ev.text = std::move(buf_);
            events.push_back(std::move(ev));
        }
    } else if (mode_ == Mode::ToolCall) {
        ToolCall tc;
        if (try_parse_tool_call(buf_, tc)) {
            if (is_allowed_tool_name(tc.name)) {
                if (verbose_) {
                    std::cerr << "[Tool Call] accepted: " << tc.name << "\n" << std::flush;
                }
                StreamDeltaEvent ev;
                ev.kind = StreamDeltaEvent::Kind::ToolCall;
                ev.tool_index = tool_call_count_++;
                ev.tool_call = std::move(tc);
                events.push_back(std::move(ev));
            } else {
                if (verbose_) {
                    std::cerr << "[Tool Call] rejected (not in whitelist): " << tc.name << "\n" << std::flush;
                }
                if (to_lower_ascii(tc.name) != "none") {
                    StreamDeltaEvent ev;
                    ev.kind = StreamDeltaEvent::Kind::Content;
                    ev.text = "<tool_call>" + buf_;
                    events.push_back(std::move(ev));
                }
            }
        } else {
            StreamDeltaEvent ev;
            ev.kind = StreamDeltaEvent::Kind::Content;
            ev.text = "<tool_call>" + buf_;
            events.push_back(std::move(ev));
        }
    } else {
        StreamDeltaEvent ev;
        ev.kind = StreamDeltaEvent::Kind::Content;
        ev.text = std::move(buf_);
        events.push_back(std::move(ev));
    }
    buf_.clear();
    return events;
}

namespace {

ParsedAssistantOutput parse_assistant_output_impl(std::string_view raw,
                                                AssistantStreamParser& parser,
                                                ReasoningFormat reasoning_format) {
    ParsedAssistantOutput out;

    auto evs = parser.feed(raw);
    auto tail = parser.finish();
    evs.insert(evs.end(), std::make_move_iterator(tail.begin()), std::make_move_iterator(tail.end()));

    for (const auto& ev : evs) {
        switch (ev.kind) {
            case StreamDeltaEvent::Kind::Content:
                out.content += ev.text;
                break;
            case StreamDeltaEvent::Kind::ReasoningContent:
                out.reasoning_content += ev.text;
                out.has_reasoning = true;
                break;
            case StreamDeltaEvent::Kind::ToolCall:
                out.tool_calls.push_back(ev.tool_call);
                break;
        }
    }
    if (reasoning_format == ReasoningFormat::DeepSeek &&
        (raw.find("<think>") != std::string_view::npos ||
         raw.find("<|channel|>analysis") != std::string_view::npos)) {
        out.has_reasoning = true;
    }

    if (out.has_reasoning || !out.tool_calls.empty()) {
        out.content = trim_ascii(out.content);
    }
    if (!out.has_reasoning && reasoning_format == ReasoningFormat::DeepSeek) {
        constexpr std::string_view kClose = "</think>";
        const size_t close_pos = raw.find(kClose);
        if (close_pos != std::string_view::npos && raw.substr(0, close_pos).find("<think>") == std::string_view::npos) {
            out.has_reasoning = true;
            out.reasoning_content.assign(raw.substr(0, close_pos));
            std::string_view after = raw.substr(close_pos + kClose.size());
            while (!after.empty() && (after.front() == '\n' || after.front() == '\r')) {
                after.remove_prefix(1);
            }
            out.content.assign(after);
        }
    }
    return out;
}

}  // namespace

ParsedAssistantOutput parse_assistant_output(std::string_view raw,
                                             bool tools_active,
                                             ReasoningFormat reasoning_format) {
    AssistantStreamParser parser(tools_active, false, reasoning_format);
    return parse_assistant_output_impl(raw, parser, reasoning_format);
}

ParsedAssistantOutput parse_assistant_output(std::string_view raw,
                                             const std::vector<std::string>& allowed_tools,
                                             ReasoningFormat reasoning_format) {
    AssistantStreamParser parser(allowed_tools, false, reasoning_format);
    return parse_assistant_output_impl(raw, parser, reasoning_format);
}


ParsedAssistantOutput parse_assistant_output_stream(std::string_view raw,
                                                   AssistantStreamParser& parser,
                                                   ReasoningFormat reasoning_format) {
    return parse_assistant_output_impl(raw, parser, reasoning_format);
}

}  // namespace onion_gguf
