#pragma once

#include <cstdint>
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

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // JSON-encoded arguments string
};

struct ToolFunctionDef {
    std::string name;
    std::string description;
    std::string parameters_json;  // JSON schema string (e.g. "{\"type\":\"object\",...}")
};

struct ImageAttachment {
    std::vector<uint8_t> bytes;
    uint64_t hash = 0;
    std::string media_type;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
    std::string name;
    std::vector<ImageAttachment> images;

    ChatMessage() = default;
    ChatMessage(std::string r, std::string c) : role(std::move(r)), content(std::move(c)) {}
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

/**
 * Formats messages with optional OpenAI-style function tool definitions and tool_choice.
 */
[[nodiscard]] std::string format_chat_messages(ChatTemplateFamily family,
                                               const std::vector<ChatMessage>& messages,
                                               const std::vector<ToolFunctionDef>& tools,
                                               std::string_view tool_choice = "auto",
                                               bool add_generation_prompt = true,
                                               bool enable_thinking = true);

/**
 * Loads an external chat template file from disk. Throws std::runtime_error
 * if the file cannot be opened or is empty.
 */
[[nodiscard]] std::string load_chat_template_file(const std::string& path);

/**
 * Renders an external chat template supporting {{ system_prompt }}, {{ tools }},
 * {{ messages }}, {% if tools %}...{% endif %}, and {% for message in messages %}
 * with {{ message.role }} and {{ message.content }}.
 */
[[nodiscard]] std::string render_custom_chat_template(
    std::string_view tmpl,
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools = {},
    std::string_view tool_choice = "auto",
    bool add_generation_prompt = true);

struct JinjaRenderOptions {
    std::string bos_token;
    std::string eos_token;
    bool add_generation_prompt = true;
    bool enable_thinking = true;
};

/**
 * Lightweight C++20 Jinja2 renderer for GGUF `tokenizer.chat_template` and external
 * `.jinja` files. Returns `true` on success and writes the rendered prompt to `out_prompt`.
 * Returns `false` (with reason in `out_error` if non-null) on unsupported Jinja constructs
 * so callers can cleanly fall back to the native family formatter.
 */
[[nodiscard]] bool render_jinja_chat_template(
    std::string_view tmpl,
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools,
    std::string_view tool_choice,
    const JinjaRenderOptions& opts,
    std::string& out_prompt,
    std::string* out_error = nullptr);

/**
 * 3-tier chat template resolution:
 *   Tier 1: `custom_template` (--chat-template-file) or `explicit_family` (!= Auto)
 *   Tier 2: `gguf_template` (embedded `tokenizer.chat_template` in GGUF) via Jinja2
 *   Tier 3: Native family fallback (`detect_chat_template(gguf_template, arch)`)
 */
[[nodiscard]] std::string resolve_and_format_chat_messages(
    ChatTemplateFamily explicit_family,
    std::string_view custom_template,
    std::string_view gguf_template,
    std::string_view arch,
    const std::vector<ChatMessage>& messages,
    const std::vector<ToolFunctionDef>& tools,
    std::string_view tool_choice,
    const JinjaRenderOptions& opts,
    std::string* out_fallback_warning = nullptr);

}  // namespace onion_gguf
