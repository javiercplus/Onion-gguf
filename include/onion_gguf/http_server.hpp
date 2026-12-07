#pragma once

#include "onion_gguf/chat_template.hpp"
#include "onion_gguf/pipeline.hpp"
#include "onion_gguf/raii.hpp"
#include "onion_gguf/tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace onion_gguf {

struct ParsedAssistantOutput {
    std::string content;
    std::string reasoning_content;
    bool has_reasoning = false;
    std::vector<ToolCall> tool_calls;
};

/**
 * Extracts `<think>...</think>` blocks into `reasoning_content` and `<tool_call>...</tool_call>`
 * JSON blocks into `tool_calls`, leaving clean assistant prose in `content`.
 */
[[nodiscard]] ParsedAssistantOutput parse_assistant_output(std::string_view raw,
                                                           bool tools_active = false);
[[nodiscard]] ParsedAssistantOutput parse_assistant_output(
    std::string_view raw,
    const std::vector<std::string>& allowed_tools);

struct StreamDeltaEvent {
    enum class Kind {
        Content,
        ReasoningContent,
        ToolCall,
    };
    Kind kind = Kind::Content;
    std::string text;
    int tool_index = 0;
    ToolCall tool_call;
};

/**
 * Stateful streaming parser that detects `<think>`/`</think>` and `<tool_call>`/`</tool_call>`
 * across arbitrary token chunk boundaries without leaking raw XML tags.
 */
class AssistantStreamParser {
public:
    explicit AssistantStreamParser(bool tools_active = false, bool verbose = false) noexcept
        : tools_active_(tools_active), verbose_(verbose) {}
    explicit AssistantStreamParser(std::vector<std::string> allowed_tools, bool verbose = false);

    std::vector<StreamDeltaEvent> feed(std::string_view chunk);
    std::vector<StreamDeltaEvent> finish();

    [[nodiscard]] bool has_tool_calls() const noexcept { return tool_call_count_ > 0; }

private:
    [[nodiscard]] bool is_allowed_tool_name(std::string_view name) const;

    enum class Mode { Content, Reasoning, ToolCall };
    bool tools_active_ = false;
    bool verbose_ = false;
    std::unordered_set<std::string> allowed_tools_;
    Mode mode_ = Mode::Content;
    std::string buf_;
    int tool_call_count_ = 0;
    bool trim_next_content_ws_ = false;
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string api_key;
    std::string model_id = "onion-gguf";
    std::string cors_origin = "*";
    bool prefix_cache = true;
    bool unified_kv = true;     // Unified KV cache pool in RAM (LM Studio parity)
    size_t max_concurrent = 2;  // Logical concurrent sequence slots sharing unified KV pool
    size_t kv_slots = 2;        // Multi-slot RAM prefix cache (LRU); 0/1 = single active slot
    size_t kv_checkpoints = 32; // Context checkpoint stride in tokens (0 disables)
    bool verbose = false;
    ChatTemplateFamily chat_template = ChatTemplateFamily::Auto;
    int backlog = 16;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

/**
 * Zero-dependency POSIX HTTP/1.1 + Server-Sent Events (SSE) server.
 * Owns the listening socket and wakeup eventfd via UniqueFd RAII, and
 * serializes inference requests against a single DoubleBufferedPipeline.
 */
class HttpServer {
public:
    HttpServer(ServerConfig cfg, DoubleBufferedPipeline& pipeline, const GgufTokenizer& tokenizer);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void start();
    void stop();

    [[nodiscard]] bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
    [[nodiscard]] const ServerConfig& config() const noexcept { return cfg_; }

private:
    void accept_loop(std::stop_token stoken);
    void handle_connection(UniqueFd client_fd);

    bool read_http_request(int fd, HttpRequest& req);
    bool check_auth(const HttpRequest& req) const;

    void handle_health(int fd);
    void handle_models(int fd);
    void handle_chat_completions(int fd, const HttpRequest& req);
    void handle_completions(int fd, const HttpRequest& req);

    size_t prepare_prefix_cache(const std::vector<int32_t>& prompt_ids);
    void save_active_prefix_slot();
    void record_context_checkpoint(size_t pos);

    struct ContextCheckpoint {
        size_t pos = 0;
        std::vector<uint8_t> recurrent_data;
    };

    [[nodiscard]] std::string cors_headers() const;
    static bool send_all(int fd, std::string_view data) noexcept;
    void send_json_response(int fd, int status_code, std::string_view status_text, std::string_view json_body) const;
    void send_error(int fd, int status_code, std::string_view status_text, std::string_view message) const;

    ServerConfig cfg_;
    DoubleBufferedPipeline& pipeline_;
    const GgufTokenizer& tokenizer_;

    UniqueFd listen_fd_;
    UniqueFd wakeup_fd_;
    uint16_t bound_port_ = 0;

    std::atomic<bool> running_{false};
    std::mutex inference_mtx_;
    std::vector<int32_t> cached_prompt_tokens_;
    KvSnapshot pinned_slot_;              // Slot 0: auto-anchored IDE system+tools prefix (immune to LRU eviction)
    std::vector<ContextCheckpoint> context_checkpoints_;
    std::vector<KvSnapshot> prefix_slots_;
    std::jthread accept_thread_;
};

}  // namespace onion_gguf
