#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace onion_gguf {

enum class ChatTemplateFamily {
    Auto = 0,
    ChatML,
    Llama3,
    Gemma,
    Mistral,
    DeepSeek,
    Harmony,
    Granite,
    Ling,
};

struct ChatMessage {
    std::string role;
    std::string content;
};

[[nodiscard]] ChatTemplateFamily parse_chat_template_name(std::string_view name);
[[nodiscard]] const char* chat_template_name(ChatTemplateFamily family) noexcept;

/**
 * Auto-detects the chat template family from GGUF `tokenizer.chat_template`
 * metadata (falling back to model architecture string and finally ChatML).
 */
[[nodiscard]] ChatTemplateFamily detect_chat_template(std::string_view gguf_template,
                                                      std::string_view arch = "") noexcept;

/**
 * Formats a sequence of role/content messages using the specified template family.
 */
[[nodiscard]] std::string format_chat_messages(ChatTemplateFamily family,
                                               const std::vector<ChatMessage>& messages,
                                               bool add_generation_prompt = true);

}  // namespace onion_gguf
