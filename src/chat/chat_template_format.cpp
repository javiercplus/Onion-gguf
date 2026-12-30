#include "onion_gguf/chat/chat_template.hpp"

#include "chat_template_internal.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

std::string format_chat_messages(ChatTemplateFamily family,
                                 const std::vector<ChatMessage>& messages,
                                 const std::vector<ToolFunctionDef>& tools,
                                 std::string_view tool_choice,
                                 bool add_generation_prompt,
                                 bool enable_thinking) {
    if (family == ChatTemplateFamily::Auto) {
        family = ChatTemplateFamily::ChatML;
    }

    const std::string tools_block = build_tools_system_block(tools, tool_choice);
    std::vector<ChatMessage> effective;
    effective.reserve(messages.size() + (tools_block.empty() ? 0 : 1));
    if (!tools_block.empty()) {
        if (!messages.empty() && messages.front().role == "system") {
            ChatMessage sys = messages.front();
            if (!sys.content.empty()) {
                sys.content += "\n\n";
            }
            sys.content += tools_block;
            effective.push_back(std::move(sys));
            for (size_t i = 1; i < messages.size(); ++i) {
                effective.push_back(messages[i]);
            }
        } else {
            effective.push_back(ChatMessage{"system", "You are a helpful assistant.\n\n" + tools_block});
            for (const auto& m : messages) {
                effective.push_back(m);
            }
        }
    } else {
        effective = messages;
    }

    std::string out;
    switch (family) {
        case ChatTemplateFamily::ChatML:
        case ChatTemplateFamily::Auto: {
            for (const auto& m : effective) {
                if (m.role == "tool") {
                    out += "<|im_start|>user\n";
                    out += format_tool_response_content(m);
                    out += "<|im_end|>\n";
                } else if (m.role == "assistant") {
                    out += "<|im_start|>assistant\n";
                    out += strip_think_blocks(format_assistant_content(m, /*qwen_xml=*/true));
                    out += "<|im_end|>\n";
                } else {
                    out += "<|im_start|>";
                    out += m.role;
                    out += "\n";
                    out += m.content;
                    out += "<|im_end|>\n";
                }
            }
            if (add_generation_prompt) {
                out += enable_thinking ? "<|im_start|>assistant\n"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n";
            }
            break;
        }

        case ChatTemplateFamily::Llama3: {
            for (const auto& m : effective) {
                if (m.role == "tool") {
                    out += "<|start_header_id|>ipython<|end_header_id|>\n\n";
                    out += format_tool_response_content(m);
                    out += "<|eot_id|>";
                } else if (m.role == "assistant") {
                    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
                    if (!m.tool_calls.empty()) {
                        if (!m.content.empty()) out += m.content + "\n";
                        for (const auto& tc : m.tool_calls) {
                            out += "<function=" + tc.name + ">" +
                                   (tc.arguments.empty() ? "{}" : tc.arguments) + "</function>";
                        }
                    } else {
                        out += m.content;
                    }
                    out += "<|eot_id|>";
                } else {
                    out += "<|start_header_id|>";
                    out += m.role;
                    out += "<|end_header_id|>\n\n";
                    out += m.content;
                    out += "<|eot_id|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            break;
        }

        case ChatTemplateFamily::Gemma: {
            std::string pending_sys;
            for (const auto& m : effective) {
                if (m.role == "system") {
                    if (!pending_sys.empty()) pending_sys += "\n";
                    pending_sys += m.content;
                    continue;
                }
                const std::string role = (m.role == "assistant") ? "model" : "user";
                out += "<start_of_turn>";
                out += role;
                out += "\n";
                if (role == "user" && !pending_sys.empty()) {
                    out += pending_sys;
                    out += "\n\n";
                    pending_sys.clear();
                }
                if (m.role == "assistant") {
                    out += strip_think_blocks(format_assistant_content(m));
                } else if (m.role == "tool") {
                    out += format_tool_response_content(m);
                } else {
                    out += m.content;
                }
                out += "<end_of_turn>\n";
            }
            if (!pending_sys.empty()) {
                out += "<start_of_turn>user\n" + pending_sys + "<end_of_turn>\n";
            }
            if (add_generation_prompt) {
                out += "<start_of_turn>model\n";
            }
            break;
        }

        case ChatTemplateFamily::Mistral: {
            if (!tools.empty() && tool_choice != "none") {
                out += "[AVAILABLE_TOOLS] [";
                for (size_t i = 0; i < tools.size(); ++i) {
                    if (i > 0) out += ",";
                    out += "{\"type\":\"function\",\"function\":{\"name\":\"" +
                           json_escape_str(tools[i].name) + "\"";
                    if (!tools[i].description.empty()) {
                        out += ",\"description\":\"" + json_escape_str(tools[i].description) + "\"";
                    }
                    out += ",\"parameters\":" +
                           (tools[i].parameters_json.empty() ? "{}" : tools[i].parameters_json) + "}}";
                }
                out += "] [/AVAILABLE_TOOLS]";
            }
            std::string pending_sys;
            for (const auto& m : messages) {
                if (m.role == "system") {
                    if (!pending_sys.empty()) pending_sys += "\n";
                    pending_sys += m.content;
                } else if (m.role == "tool") {
                    out += "[TOOL_RESULTS] " + m.content + " [/TOOL_RESULTS]";
                } else if (m.role == "user") {
                    out += "[INST] ";
                    if (!pending_sys.empty()) {
                        out += pending_sys + "\n\n";
                        pending_sys.clear();
                    }
                    out += m.content;
                    out += " [/INST]";
                } else {
                    if (!m.tool_calls.empty()) {
                        out += "[TOOL_CALLS] [";
                        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                            if (i > 0) out += ",";
                            out += "{\"name\":\"" + json_escape_str(m.tool_calls[i].name) +
                                   "\",\"arguments\":" +
                                   (m.tool_calls[i].arguments.empty() ? "{}" : m.tool_calls[i].arguments) + "}";
                        }
                        out += "]";
                    } else {
                        out += m.content;
                    }
                    out += "</s>";
                }
            }
            break;
        }

        case ChatTemplateFamily::DeepSeek: {
            for (const auto& m : effective) {
                if (m.role == "system") {
                    out += m.content;
                    out += "\n\n";
                } else if (m.role == "user" || m.role == "tool") {
                    out += "<|User|>";
                    out += (m.role == "tool") ? format_tool_response_content(m) : m.content;
                } else {
                    out += "<|Assistant|>";
                    out += strip_think_blocks(format_assistant_content(m));
                    out += "<|end_of_sentence|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|Assistant|>";
            }
            break;
        }

        case ChatTemplateFamily::Harmony: {
            if (!tools_block.empty()) {
                out += "<|start|>developer<|message|>" + tools_block + "<|end|>";
            }
            for (const auto& m : messages) {
                if (m.role == "assistant" && !m.tool_calls.empty()) {
                    for (const auto& tc : m.tool_calls) {
                        out += "<|start|>assistant<|channel|>commentary to=functions." + tc.name +
                               " <|constrain|>json<|message|>" +
                               (tc.arguments.empty() ? "{}" : tc.arguments) + "<|call|>";
                    }
                } else if (m.role == "tool") {
                    const std::string fn = m.name.empty() ? "tool" : m.name;
                    out += "<|start|>functions." + fn + " to=assistant<|message|>" + m.content + "<|end|>";
                } else {
                    out += "<|start|>" + m.role + "<|message|>" + m.content + "<|end|>";
                }
            }
            if (add_generation_prompt) {
                out += tools_block.empty()
                           ? "<|start|>assistant<|channel|>final<|message|>"
                           : "<|start|>assistant";
            }
            break;
        }

        case ChatTemplateFamily::Granite: {
            if (!tools.empty() && tool_choice != "none") {
                out += "<|start_of_role|>available_tools<|end_of_role|>[";
                for (size_t i = 0; i < tools.size(); ++i) {
                    if (i > 0) out += ",";
                    out += "{\"type\":\"function\",\"function\":{\"name\":\"" +
                           json_escape_str(tools[i].name) + "\"";
                    if (!tools[i].description.empty()) {
                        out += ",\"description\":\"" + json_escape_str(tools[i].description) + "\"";
                    }
                    out += ",\"parameters\":" +
                           (tools[i].parameters_json.empty() ? "{}" : tools[i].parameters_json) + "}}";
                }
                out += "]<|end_of_text|>\n";
            }
            for (const auto& m : messages) {
                if (m.role == "tool") {
                    out += "<|start_of_role|>tool_response<|end_of_role|>";
                    out += m.content;
                    out += "<|end_of_text|>\n";
                } else if (m.role == "assistant") {
                    out += "<|start_of_role|>assistant<|end_of_role|>";
                    if (!m.tool_calls.empty()) {
                        out += "<|tool_call|>[";
                        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                            if (i > 0) out += ",";
                            out += "{\"name\":\"" + json_escape_str(m.tool_calls[i].name) +
                                   "\",\"arguments\":" +
                                   (m.tool_calls[i].arguments.empty() ? "{}" : m.tool_calls[i].arguments) + "}";
                        }
                        out += "]";
                    } else {
                        out += m.content;
                    }
                    out += "<|end_of_text|>\n";
                } else {
                    out += "<|start_of_role|>";
                    out += m.role;
                    out += "<|end_of_role|>";
                    out += m.content;
                    out += "<|end_of_text|>\n";
                }
            }
            if (add_generation_prompt) {
                out += "<|start_of_role|>assistant<|end_of_role|>";
            }
            break;
        }

        case ChatTemplateFamily::Ling: {
            const char* think_opt = enable_thinking ? "detailed thinking on" : "detailed thinking off";
            size_t start_idx = 0;
            out += "<role>SYSTEM</role>";
            if (!effective.empty() && effective[0].role == "system") {
                const std::string& sys = effective[0].content;
                if (sys.find("detailed thinking on") != std::string::npos ||
                    sys.find("detailed thinking off") != std::string::npos) {
                    out += sys;
                } else {
                    out += sys;
                    out += "\n";
                    out += think_opt;
                }
                start_idx = 1;
            } else {
                out += think_opt;
            }
            out += "<|role_end|>";

            for (size_t i = start_idx; i < effective.size(); ++i) {
                const auto& m = effective[i];
                if (m.role == "system") {
                    out += "<role>SYSTEM</role>";
                    out += m.content;
                } else if (m.role == "assistant") {
                    out += "<role>ASSISTANT</role>\n<think></think>";
                    out += strip_think_blocks(format_assistant_content(m));
                } else if (m.role == "tool") {
                    out += "<role>OBSERVATION</role>\n<tool_response>\n";
                    out += m.content;
                    out += "\n</tool_response>";
                } else {
                    out += "<role>HUMAN</role>";
                    out += m.content;
                }
                out += "<|role_end|>";
            }
            if (add_generation_prompt) {
                out += enable_thinking ? "<role>ASSISTANT</role>\n<think>"
                                       : "<role>ASSISTANT</role>\n<think></think>";
            }
            break;
        }
    }
    return out;
}

}  // namespace onion_gguf
