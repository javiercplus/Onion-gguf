#include "onion_gguf/chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace onion_gguf {

namespace {

std::string to_lower_copy(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

}  // namespace

ChatTemplateFamily parse_chat_template_name(std::string_view name) {
    const std::string low = to_lower_copy(name);
    if (low == "auto") return ChatTemplateFamily::Auto;
    if (low == "chatml") return ChatTemplateFamily::ChatML;
    if (low == "llama3" || low == "llama-3") return ChatTemplateFamily::Llama3;
    if (low == "gemma" || low == "gemma2" || low == "gemma3") return ChatTemplateFamily::Gemma;
    if (low == "mistral" || low == "mixtral") return ChatTemplateFamily::Mistral;
    if (low == "deepseek") return ChatTemplateFamily::DeepSeek;
    if (low == "harmony" || low == "gpt-oss") return ChatTemplateFamily::Harmony;
    if (low == "granite") return ChatTemplateFamily::Granite;
    if (low == "ling" || low == "bailing") return ChatTemplateFamily::Ling;
    throw std::invalid_argument("Unsupported --chat-template: " + std::string(name) +
                                " (expected auto|chatml|llama3|gemma|mistral|deepseek|harmony|granite|ling)");
}

const char* chat_template_name(ChatTemplateFamily family) noexcept {
    switch (family) {
        case ChatTemplateFamily::Auto:     return "auto";
        case ChatTemplateFamily::ChatML:   return "chatml";
        case ChatTemplateFamily::Llama3:   return "llama3";
        case ChatTemplateFamily::Gemma:    return "gemma";
        case ChatTemplateFamily::Mistral:  return "mistral";
        case ChatTemplateFamily::DeepSeek: return "deepseek";
        case ChatTemplateFamily::Harmony:  return "harmony";
        case ChatTemplateFamily::Granite:  return "granite";
        case ChatTemplateFamily::Ling:     return "ling";
    }
    return "chatml";
}

ChatTemplateFamily detect_chat_template(std::string_view gguf_template,
                                        std::string_view arch) noexcept {
    if (!gguf_template.empty()) {
        if (gguf_template.find("<|start|>") != std::string_view::npos ||
            gguf_template.find("<|channel|>") != std::string_view::npos) {
            return ChatTemplateFamily::Harmony;
        }
        if (gguf_template.find("<|start_of_role|>") != std::string_view::npos) {
            return ChatTemplateFamily::Granite;
        }
        if (gguf_template.find("<role>HUMAN</role>") != std::string_view::npos ||
            gguf_template.find("<role>ASSISTANT</role>") != std::string_view::npos) {
            return ChatTemplateFamily::Ling;
        }
        if (gguf_template.find("<|im_start|>") != std::string_view::npos) {
            return ChatTemplateFamily::ChatML;
        }
        if (gguf_template.find("<|start_header_id|>") != std::string_view::npos) {
            return ChatTemplateFamily::Llama3;
        }
        if (gguf_template.find("<start_of_turn>") != std::string_view::npos) {
            return ChatTemplateFamily::Gemma;
        }
        if (gguf_template.find("[INST]") != std::string_view::npos) {
            return ChatTemplateFamily::Mistral;
        }
        if (gguf_template.find("<|User|>") != std::string_view::npos ||
            gguf_template.find("<｜User｜>") != std::string_view::npos) {
            return ChatTemplateFamily::DeepSeek;
        }
    }

    const std::string a = to_lower_copy(arch);
    if (a.find("gpt-oss") != std::string::npos) {
        return ChatTemplateFamily::Harmony;
    }
    if (a.find("granite") != std::string::npos) {
        return ChatTemplateFamily::Granite;
    }
    if (a.find("bailing") != std::string::npos) {
        return ChatTemplateFamily::Ling;
    }
    if (a.find("gemma") != std::string::npos) {
        return ChatTemplateFamily::Gemma;
    }
    if (a.find("deepseek") != std::string::npos) {
        return ChatTemplateFamily::DeepSeek;
    }
    if (a.find("mistral") != std::string::npos || a.find("mixtral") != std::string::npos) {
        return ChatTemplateFamily::Mistral;
    }
    return ChatTemplateFamily::ChatML;
}

std::string format_chat_messages(ChatTemplateFamily family,
                                 const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt) {
    if (family == ChatTemplateFamily::Auto) {
        family = ChatTemplateFamily::ChatML;
    }

    std::string out;
    switch (family) {
        case ChatTemplateFamily::ChatML:
        case ChatTemplateFamily::Auto: {
            for (const auto& m : messages) {
                out += "<|im_start|>";
                out += m.role;
                out += "\n";
                out += m.content;
                out += "<|im_end|>\n";
            }
            if (add_generation_prompt) {
                out += "<|im_start|>assistant\n";
            }
            break;
        }

        case ChatTemplateFamily::Llama3: {
            for (const auto& m : messages) {
                out += "<|start_header_id|>";
                out += m.role;
                out += "<|end_header_id|>\n\n";
                out += m.content;
                out += "<|eot_id|>";
            }
            if (add_generation_prompt) {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            break;
        }

        case ChatTemplateFamily::Gemma: {
            std::string pending_sys;
            for (const auto& m : messages) {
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
                out += m.content;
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
            std::string pending_sys;
            for (const auto& m : messages) {
                if (m.role == "system") {
                    if (!pending_sys.empty()) pending_sys += "\n";
                    pending_sys += m.content;
                } else if (m.role == "user") {
                    out += "[INST] ";
                    if (!pending_sys.empty()) {
                        out += pending_sys + "\n\n";
                        pending_sys.clear();
                    }
                    out += m.content;
                    out += " [/INST]";
                } else {
                    out += m.content;
                    out += "</s>";
                }
            }
            break;
        }

        case ChatTemplateFamily::DeepSeek: {
            for (const auto& m : messages) {
                if (m.role == "system") {
                    out += m.content;
                    out += "\n\n";
                } else if (m.role == "user") {
                    out += "<|User|>";
                    out += m.content;
                } else {
                    out += "<|Assistant|>";
                    out += m.content;
                    out += "<|end_of_sentence|>";
                }
            }
            if (add_generation_prompt) {
                out += "<|Assistant|>";
            }
            break;
        }

        case ChatTemplateFamily::Harmony: {
            for (const auto& m : messages) {
                out += "<|start|>";
                out += m.role;
                out += "<|message|>";
                out += m.content;
                out += "<|end|>";
            }
            if (add_generation_prompt) {
                out += "<|start|>assistant<|channel|>final<|message|>";
            }
            break;
        }

        case ChatTemplateFamily::Granite: {
            for (const auto& m : messages) {
                out += "<|start_of_role|>";
                out += m.role;
                out += "<|end_of_role|>";
                out += m.content;
                out += "<|end_of_text|>\n";
            }
            if (add_generation_prompt) {
                out += "<|start_of_role|>assistant<|end_of_role|>";
            }
            break;
        }

        case ChatTemplateFamily::Ling: {
            for (const auto& m : messages) {
                if (m.role == "system") {
                    out += "<role>SYSTEM</role>";
                } else if (m.role == "assistant") {
                    out += "<role>ASSISTANT</role>";
                } else {
                    out += "<role>HUMAN</role>";
                }
                out += m.content;
                out += "<|role_end|>";
            }
            if (add_generation_prompt) {
                out += "<role>ASSISTANT</role>";
            }
            break;
        }
    }
    return out;
}

}  // namespace onion_gguf
