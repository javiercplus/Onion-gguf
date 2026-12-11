#include <fstream>
#include <sstream>
#include "onion_gguf/chat/chat_template.hpp"

#include "chat_template_internal.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

using namespace detail;

ChatTemplateFamily parse_chat_template_name(std::string_view name) {
    const std::string low = to_lower_copy(name);
    if (low == "bailing") {
        return ChatTemplateFamily::Ling;
    }
    for (const auto& [alias, fam] : kChatTemplateAliases) {
        if (low == alias) {
            return fam;
        }
    }
    throw std::invalid_argument("Unsupported --chat-template: " + std::string(name) +
                                " (expected auto|chatml|llama3|gemma|mistral|deepseek|harmony|granite|ling)");
}

const char* chat_template_name(ChatTemplateFamily family) noexcept {
    for (const auto& [fam, label] : kChatTemplateCanonicalNames) {
        if (fam == family) {
            return label;
        }
    }
    return "chatml";
}

ChatTemplateFamily detect_chat_template(std::string_view gguf_template,
                                        std::string_view arch) noexcept {
    if (!gguf_template.empty()) {
        for (const auto& [needle, fam] : kTemplateDetectRules) {
            if (gguf_template.find(needle) != std::string_view::npos) {
                return fam;
            }
        }
    }

    const std::string a = to_lower_copy(arch);
    for (const auto& [needle, fam] : kArchDetectRules) {
        if (a.find(needle) != std::string::npos) {
            return fam;
        }
    }
    return ChatTemplateFamily::ChatML;
}

std::string format_chat_messages(ChatTemplateFamily family,
                                 const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt) {
    return format_chat_messages(family, messages, {}, "auto", add_generation_prompt);
}

std::string load_chat_template_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open chat template file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    if (content.empty()) {
        throw std::runtime_error("Chat template file is empty: " + path);
    }
    return content;
}

}  // namespace onion_gguf
