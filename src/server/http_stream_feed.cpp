#include "onion_gguf/server/http_server.hpp"
#include <iostream>

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"

#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

std::vector<StreamDeltaEvent> AssistantStreamParser::feed(std::string_view chunk) {
    constexpr std::string_view kThinkOpen = "<think>";
    constexpr std::string_view kThinkClose = "</think>";
    constexpr std::string_view kToolOpen = "<tool_call>";
    constexpr std::string_view kToolClose = "</tool_call>";

    constexpr std::string_view kHarmonyOpenMarkers[] = {
        "<|start|>assistant<|channel|>analysis<|message|>",
        "<|channel|>analysis<|message|>",
        "<|channel|>analysis",
    };
    constexpr std::string_view kHarmonyFinalMarkers[] = {
        "<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|end|><|start|>assistant<|channel|>final",
        "<|start|>assistant<|channel|>final<|message|>",
        "<|channel|>final<|message|>",
        "<|channel|>final",
    };
    constexpr std::string_view kHarmonyCommentaryMarkers[] = {
        "<|end|><|start|>assistant<|channel|>commentary ",
        "<|start|>assistant<|channel|>commentary ",
        "<|channel|>commentary ",
    };
    constexpr std::string_view kHarmonyAllPrefixes[] = {
        "<|start|>assistant<|channel|>analysis<|message|>",
        "<|channel|>analysis<|message|>",
        "<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|start|>assistant<|channel|>final<|message|>",
        "<|channel|>final<|message|>",
        "<|end|><|start|>assistant<|channel|>commentary ",
        "<|start|>assistant<|channel|>commentary ",
        "<|channel|>commentary ",
    };

    const bool parse_reasoning = (reasoning_format_ == ReasoningFormat::DeepSeek);

    std::vector<StreamDeltaEvent> events;
    buf_.append(chunk);

    auto emit_text = [&](StreamDeltaEvent::Kind kind, std::string_view txt) {
        if (txt.empty()) return;
        if (!events.empty() && events.back().kind == kind) {
            events.back().text.append(txt);
        } else {
            StreamDeltaEvent ev;
            ev.kind = kind;
            ev.text.assign(txt);
            events.push_back(std::move(ev));
        }
    };

    while (!buf_.empty()) {
        if (mode_ == Mode::Content) {
            if (trim_next_content_ws_) {
                size_t k = 0;
                while (k < buf_.size() && (buf_[k] == '\n' || buf_[k] == '\r')) {
                    ++k;
                }
                if (k > 0) {
                    buf_.erase(0, k);
                }
                if (!buf_.empty()) {
                    trim_next_content_ws_ = false;
                } else {
                    break;
                }
            }

            const size_t trigger = tools_active_
                                       ? buf_.find_first_of("<{`")
                                       : buf_.find('<');
            if (trigger == std::string::npos) {
                emit_text(StreamDeltaEvent::Kind::Content, buf_);
                buf_.clear();
                break;
            }
            if (trigger > 0) {
                emit_text(StreamDeltaEvent::Kind::Content, std::string_view(buf_).substr(0, trigger));
                buf_.erase(0, trigger);
            }
            if (buf_[0] == '<') {
                if (parse_reasoning && buf_.starts_with(kThinkOpen)) {
                    buf_.erase(0, kThinkOpen.size());
                    mode_ = Mode::Reasoning;
                    if (verbose_) {
                        std::cerr << "[State -> REASONING]\n" << std::flush;
                    }
                    continue;
                }
                if (parse_reasoning && buf_.starts_with(kThinkClose)) {
                    buf_.erase(0, kThinkClose.size());
                    trim_next_content_ws_ = true;
                    reasoning_closed_ = true;
                    continue;
                }
                if (parse_reasoning) {
                    bool matched_harmony_open = false;
                    bool wait_harmony_message = false;
                    for (const auto marker : kHarmonyOpenMarkers) {
                        if (buf_.starts_with(marker)) {
                            if (marker == "<|channel|>analysis") {
                                const std::string_view rem = std::string_view(buf_).substr(marker.size());
                                if (rem.empty() || is_strict_prefix(rem, "<|message|>")) {
                                    wait_harmony_message = true;
                                    break;
                                }
                            }
                            buf_.erase(0, marker.size());
                            mode_ = Mode::Reasoning;
                            if (verbose_) {
                                std::cerr << "[State -> REASONING (harmony)]\n" << std::flush;
                            }
                            matched_harmony_open = true;
                            break;
                        }
                    }
                    if (wait_harmony_message) {
                        break;
                    }
                    if (matched_harmony_open) {
                        continue;
                    }
                    bool matched_harmony_final = false;
                    for (const auto marker : kHarmonyFinalMarkers) {
                        if (buf_.starts_with(marker)) {
                            if (marker == "<|channel|>final" || marker == "<|end|><|start|>assistant<|channel|>final") {
                                const std::string_view rem = std::string_view(buf_).substr(marker.size());
                                if (rem.empty() || is_strict_prefix(rem, "<|message|>")) {
                                    wait_harmony_message = true;
                                    break;
                                }
                            }
                            buf_.erase(0, marker.size());
                            matched_harmony_final = true;
                            break;
                        }
                    }
                    if (wait_harmony_message) {
                        break;
                    }
                    if (matched_harmony_final) {
                        continue;
                    }
                }
                bool matched_harmony_commentary = false;
                for (const auto marker : kHarmonyCommentaryMarkers) {
                    if (buf_.starts_with(marker)) {
                        buf_.erase(0, marker.size());
                        mode_ = Mode::HarmonyToolCall;
                        matched_harmony_commentary = true;
                        break;
                    }
                }
                if (matched_harmony_commentary) {
                    continue;
                }
                if (buf_.starts_with(kToolOpen)) {
                    buf_.erase(0, kToolOpen.size());
                    mode_ = Mode::ToolCall;
                    continue;
                }
                bool wait_prefix = is_strict_prefix(buf_, kToolOpen);
                if (parse_reasoning && !wait_prefix) {
                    if (is_strict_prefix(buf_, kThinkOpen) || is_strict_prefix(buf_, kThinkClose)) {
                        wait_prefix = true;
                    } else {
                        for (const auto marker : kHarmonyAllPrefixes) {
                            if (is_strict_prefix(buf_, marker)) {
                                wait_prefix = true;
                                break;
                            }
                        }
                    }
                }
                if (wait_prefix) {
                    break;
                }
                emit_text(StreamDeltaEvent::Kind::Content, "<");
                buf_.erase(0, 1);
            } else if (buf_[0] == '{') {
                // Quick check: if first non-ws char after '{' is not '"' or '}', it's not a JSON object.
                size_t p = 1;
                while (p < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[p]))) {
                    ++p;
                }
                if (p == buf_.size()) {
                    break;
                }
                if (buf_[p] != '"' && buf_[p] != '}') {
                    emit_text(StreamDeltaEvent::Kind::Content, "{");
                    buf_.erase(0, 1);
                    continue;
                }
                const size_t end_idx = find_balanced_json_end(buf_);
                if (end_idx == std::string_view::npos) {
                    break;
                }
                const std::string json_str = buf_.substr(0, end_idx + 1);
                buf_.erase(0, end_idx + 1);
                ToolCall tc;
                if (try_parse_tool_call(json_str, tc)) {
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
                            emit_text(StreamDeltaEvent::Kind::Content, json_str);
                        }
                    }
                    trim_next_content_ws_ = true;
                } else {
                    emit_text(StreamDeltaEvent::Kind::Content, json_str);
                }
            } else {  // buf_[0] == '`'
                constexpr std::string_view kFence = "```";
                if (is_strict_prefix(buf_, kFence)) {
                    break;
                }
                if (!buf_.starts_with(kFence)) {
                    emit_text(StreamDeltaEvent::Kind::Content, "`");
                    buf_.erase(0, 1);
                    continue;
                }
                const size_t nl_pos = buf_.find('\n', kFence.size());
                if (nl_pos == std::string::npos) {
                    if (buf_.size() < 16) {
                        break;
                    }
                    emit_text(StreamDeltaEvent::Kind::Content, kFence);
                    buf_.erase(0, kFence.size());
                    continue;
                }
                const std::string lang = to_lower_ascii(trim_ascii(
                    std::string_view(buf_).substr(kFence.size(), nl_pos - kFence.size())));
                if (!lang.empty() && lang != "json") {
                    emit_text(StreamDeltaEvent::Kind::Content, std::string_view(buf_).substr(0, nl_pos + 1));
                    buf_.erase(0, nl_pos + 1);
                    continue;
                }
                size_t body_start = nl_pos + 1;
                while (body_start < buf_.size() &&
                       std::isspace(static_cast<unsigned char>(buf_[body_start]))) {
                    ++body_start;
                }
                if (body_start == buf_.size()) {
                    break;
                }
                if (buf_[body_start] != '{') {
                    emit_text(StreamDeltaEvent::Kind::Content, std::string_view(buf_).substr(0, body_start));
                    buf_.erase(0, body_start);
                    continue;
                }
                const size_t close_pos = buf_.find(kFence, body_start);
                if (close_pos == std::string::npos) {
                    break;
                }
                const std::string inner = buf_.substr(nl_pos + 1, close_pos - (nl_pos + 1));
                const std::string full_block = buf_.substr(0, close_pos + kFence.size());
                buf_.erase(0, close_pos + kFence.size());
                ToolCall tc;
                if (try_parse_tool_call(inner, tc)) {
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
                            emit_text(StreamDeltaEvent::Kind::Content, full_block);
                        }
                    }
                    trim_next_content_ws_ = true;
                } else {
                    emit_text(StreamDeltaEvent::Kind::Content, full_block);
                }
            }
        } else if (mode_ == Mode::Reasoning) {
            const size_t lt = buf_.find('<');
            if (lt == std::string::npos) {
                emit_text(StreamDeltaEvent::Kind::ReasoningContent, buf_);
                buf_.clear();
                break;
            }
            if (lt > 0) {
                emit_text(StreamDeltaEvent::Kind::ReasoningContent, std::string_view(buf_).substr(0, lt));
                buf_.erase(0, lt);
            }
            if (buf_.starts_with(kThinkClose)) {
                buf_.erase(0, kThinkClose.size());
                mode_ = Mode::Content;
                trim_next_content_ws_ = true;
                if (verbose_) {
                    std::cerr << "[State -> CONTENT]\n" << std::flush;
                }
                continue;
            }
            bool matched_harmony_close = false;
            bool wait_harmony_close_msg = false;
            for (const auto marker : kHarmonyFinalMarkers) {
                if (buf_.starts_with(marker)) {
                    if (marker == "<|channel|>final" || marker == "<|end|><|start|>assistant<|channel|>final") {
                        const std::string_view rem = std::string_view(buf_).substr(marker.size());
                        if (rem.empty() || is_strict_prefix(rem, "<|message|>")) {
                            wait_harmony_close_msg = true;
                            break;
                        }
                    }
                    buf_.erase(0, marker.size());
                    mode_ = Mode::Content;
                    trim_next_content_ws_ = true;
                    if (verbose_) {
                        std::cerr << "[State -> CONTENT (harmony)]\n" << std::flush;
                    }
                    matched_harmony_close = true;
                    break;
                }
            }
            if (wait_harmony_close_msg) {
                break;
            }
            if (matched_harmony_close) {
                continue;
            }
            bool matched_harmony_commentary = false;
            for (const auto marker : kHarmonyCommentaryMarkers) {
                if (buf_.starts_with(marker)) {
                    buf_.erase(0, marker.size());
                    mode_ = Mode::HarmonyToolCall;
                    matched_harmony_commentary = true;
                    break;
                }
            }
            if (matched_harmony_commentary) {
                continue;
            }
            bool wait_close_prefix = is_strict_prefix(buf_, kThinkClose);
            if (!wait_close_prefix) {
                for (const auto marker : kHarmonyAllPrefixes) {
                    if (is_strict_prefix(buf_, marker)) {
                        wait_close_prefix = true;
                        break;
                    }
                }
            }
            if (wait_close_prefix) {
                break;
            }
            emit_text(StreamDeltaEvent::Kind::ReasoningContent, "<");
            buf_.erase(0, 1);
        } else if (mode_ == Mode::HarmonyToolCall) {
            constexpr std::string_view kCallEnd = "<|call|>";
            constexpr std::string_view kEndTok = "<|end|>";
            size_t close_pos = buf_.find(kCallEnd);
            size_t close_len = kCallEnd.size();
            if (close_pos == std::string::npos) {
                close_pos = buf_.find(kEndTok);
                close_len = kEndTok.size();
            }
            if (close_pos == std::string::npos) {
                break;
            }
            const std::string inner = buf_.substr(0, close_pos);
            buf_.erase(0, close_pos + close_len);
            mode_ = Mode::Content;
            trim_next_content_ws_ = true;

            ToolCall tc;
            if (try_parse_harmony_tool_call(inner, tc)) {
                if (is_allowed_tool_name(tc.name)) {
                    if (verbose_) {
                        std::cerr << "[Tool Call] accepted (harmony): " << tc.name << "\n" << std::flush;
                    }
                    StreamDeltaEvent ev;
                    ev.kind = StreamDeltaEvent::Kind::ToolCall;
                    ev.tool_index = tool_call_count_++;
                    ev.tool_call = std::move(tc);
                    events.push_back(std::move(ev));
                }
            } else {
                emit_text(StreamDeltaEvent::Kind::Content, inner);
            }
        } else {  // Mode::ToolCall
            const size_t close_pos = buf_.find(kToolClose);
            if (close_pos == std::string::npos) {
                break;
            }
            const std::string inner = buf_.substr(0, close_pos);
            buf_.erase(0, close_pos + kToolClose.size());
            mode_ = Mode::Content;
            trim_next_content_ws_ = true;

            ToolCall tc;
            if (try_parse_tool_call(inner, tc)) {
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
                        emit_text(StreamDeltaEvent::Kind::Content,
                                  std::string(kToolOpen) + inner + std::string(kToolClose));
                    }
                }
            } else {
                emit_text(StreamDeltaEvent::Kind::Content,
                          std::string(kToolOpen) + inner + std::string(kToolClose));
            }
        }
    }

    return events;
}

}  // namespace onion_gguf
