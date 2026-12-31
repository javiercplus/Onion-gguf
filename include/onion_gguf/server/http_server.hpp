#pragma once

#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/core/raii.hpp"
#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/runtime/speculative.hpp"
#include "onion_gguf/gguf/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace onion_gguf {

class VisionEncoder;

enum class ReasoningFormat {
    DeepSeek = 0,
    None,
};

struct ParsedAssistantOutput {
    std::string content;
    std::string reasoning_content;
    bool has_reasoning = false;
    std::vector<ToolCall> tool_calls;
};


/**
 * Extracts `<think>...</think>` and Harmony `analysis`/`final` blocks into
 * `reasoning_content` (when `reasoning_format == ReasoningFormat::DeepSeek`) and
 * `<tool_call>...</tool_call>` JSON blocks into `tool_calls`, leaving clean assistant prose in `content`.
 */
[[nodiscard]] ParsedAssistantOutput parse_assistant_output(
    std::string_view raw,
    bool tools_active = false,
    ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek);
[[nodiscard]] ParsedAssistantOutput parse_assistant_output(
    std::string_view raw,
    const std::vector<std::string>& allowed_tools,
    ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek);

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
    explicit AssistantStreamParser(bool tools_active = false,
                                   bool verbose = false,
                                   ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek) noexcept
        : tools_active_(tools_active), verbose_(verbose), reasoning_format_(reasoning_format) {}
    explicit AssistantStreamParser(std::vector<std::string> allowed_tools,
                                   bool verbose = false,
                                   ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek);

    std::vector<StreamDeltaEvent> feed(std::string_view chunk);
    std::vector<StreamDeltaEvent> finish();

    void set_initial_reasoning(bool enabled = true) noexcept {
        if (enabled && reasoning_format_ == ReasoningFormat::DeepSeek) {
            mode_ = Mode::Reasoning;
        }
    }

    [[nodiscard]] bool has_tool_calls() const noexcept { return tool_call_count_ > 0; }
    [[nodiscard]] bool consume_reasoning_closed() noexcept {
        const bool v = reasoning_closed_;
        reasoning_closed_ = false;
        return v;
    }

private:
    [[nodiscard]] bool is_allowed_tool_name(std::string_view name) const;

    enum class Mode { Content, Reasoning, ToolCall, HarmonyToolCall };
    bool tools_active_ = false;
    bool verbose_ = false;
    ReasoningFormat reasoning_format_ = ReasoningFormat::DeepSeek;
    std::unordered_set<std::string> allowed_tools_;
    Mode mode_ = Mode::Content;
    std::string buf_;
    int tool_call_count_ = 0;
    bool trim_next_content_ws_ = false;
    bool reasoning_closed_ = false;
};

[[nodiscard]] ParsedAssistantOutput parse_assistant_output_stream(
    std::string_view raw,
    AssistantStreamParser& parser,
    ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek);



/**
 * Parsed and tokenized /v1/chat/completions payload, produced by
 * HttpServer::parse_chat_request() and consumed by the SSE/decode loop.
 */
struct ChatCompletionRequest {
    std::vector<ChatMessage> messages;
    std::vector<ToolFunctionDef> tools;
    std::vector<std::string> allowed_tool_names;
    std::string tool_choice = "auto";
    std::string formatted_prompt;
    std::vector<int32_t> prompt_ids;
    std::unordered_map<size_t, std::vector<float>> visual_embeddings;
    SamplingConfig samp_cfg;
    int max_tokens = 4096;
    bool stream = false;
    bool tools_active = false;
    bool enable_thinking = true;
    std::vector<std::string> stop_seqs;
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string api_key;
    std::string model_id = "onion-gguf";
    std::string cors_origin = "*";
    bool prefix_cache = true;
    bool unified_kv = true;      // Unified KV cache pool in RAM (LM Studio parity)
    size_t max_concurrent = 2;   // Concurrent inference slots (1..16)
    size_t max_queue_size = 32;  // Max FIFO waiting requests before HTTP 429
    size_t queue_timeout_ms = 60000;  // Max wait time in FIFO queue before HTTP 503
    size_t kv_slots = 2;         // Multi-slot RAM prefix cache (LRU); 0/1 = single active slot
    size_t kv_checkpoints = 32;  // Context checkpoint stride in tokens (0 disables)
    std::string kv_cache_dir = "auto";  // Persistent KV snapshot dir ("auto" = /dev/shm/onion-gguf-kv if fast, "none" = off)
    bool clear_cache_on_start = false;  // Clear persisted KV snapshots in kv_cache_dir on server start
    bool speculative_ngram = false;     // Zero-VRAM Prompt Lookup N-gram speculative decoding
    int draft_max = 5;                  // Max N-gram draft tokens per speculative pass
    ReasoningFormat reasoning_format = ReasoningFormat::DeepSeek;
    bool verbose = false;
    bool log_tokens = false;
    ChatTemplateFamily chat_template = ChatTemplateFamily::Auto;
    std::string custom_chat_template;  // Optional external template loaded via --chat-template-file
    int backlog = 64;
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
    HttpServer(ServerConfig cfg,
               DoubleBufferedPipeline& pipeline,
               const GgufTokenizer& tokenizer,
               const VisionEncoder* vision = nullptr);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void start();
    void stop();

    [[nodiscard]] bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
    [[nodiscard]] const ServerConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] size_t pinned_slot_token_count() const;
    [[nodiscard]] bool pinned_slot_has_tools() const;

private:
    void accept_loop(std::stop_token stoken);
    void worker_loop(std::stop_token stoken);
    void handle_connection(UniqueFd client_fd);

    bool read_http_request(int fd, HttpRequest& req);
    bool check_auth(const HttpRequest& req) const;
    [[nodiscard]] static bool is_client_disconnected(int fd) noexcept;

    void handle_health(int fd);
    void handle_models(int fd);
    void handle_cache_stats(int fd);
    void handle_cache_clear(int fd);
    void enqueue_inference_request(UniqueFd client_fd, HttpRequest req);
    void handle_chat_completions(int fd, const HttpRequest& req, uint64_t req_id);
    bool parse_chat_request(const detail::JsonValue& root, ChatCompletionRequest& out, std::string& err) const;
    size_t compute_static_prefix_len(const ChatCompletionRequest& req) const;
    bool run_prefill(int fd, const ChatCompletionRequest& creq, size_t cached_prefix, size_t& pin_target_pos, bool tools_active, int32_t& pos, std::vector<float>& logits, TelemetryReport& rep);
    void handle_completions(int fd, const HttpRequest& req, uint64_t req_id);

    size_t prepare_prefix_cache(const std::vector<int32_t>& prompt_ids);
    void save_active_prefix_slot();
    void record_context_checkpoint(size_t pos);

    struct ContextCheckpoint {
        size_t pos = 0;
        std::vector<uint8_t> recurrent_data;
    };

    struct QueuedRequest {
        UniqueFd client_fd;
        HttpRequest req;
        uint64_t req_id = 0;
        std::chrono::steady_clock::time_point enqueued_at;
    };

    class RequestScheduler {
    public:
        void configure(size_t max_concurrent, size_t max_queue_size);
        bool try_enqueue(QueuedRequest&& item, size_t& out_active, size_t& out_queued);
        bool dequeue(std::stop_token stoken, QueuedRequest& out_item);
        void release_slot();
        void shutdown();
        void reset();

        [[nodiscard]] size_t active_count() const;
        [[nodiscard]] size_t queued_count() const;
        [[nodiscard]] size_t max_concurrent() const noexcept { return max_concurrent_; }
        [[nodiscard]] size_t max_queue_size() const noexcept { return max_queue_size_; }

    private:
        mutable std::mutex mtx_;
        std::condition_variable cv_;
        std::deque<QueuedRequest> queue_;
        size_t active_ = 0;
        size_t max_concurrent_ = 2;
        size_t max_queue_size_ = 32;
        bool stopped_ = false;
    };

    [[nodiscard]] std::string cors_headers() const;
    static bool send_all(int fd, std::string_view data) noexcept;
    void send_json_response(int fd, int status_code, std::string_view status_text, std::string_view json_body) const;
    void send_error(int fd, int status_code, std::string_view status_text, std::string_view message) const;
    void send_error_with_type(int fd,
                              int status_code,
                              std::string_view status_text,
                              std::string_view message,
                              std::string_view err_type) const;

    ServerConfig cfg_;
    DoubleBufferedPipeline& pipeline_;
    const GgufTokenizer& tokenizer_;
    const VisionEncoder* vision_ = nullptr;

    UniqueFd listen_fd_;
    UniqueFd wakeup_fd_;
    uint16_t bound_port_ = 0;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_req_id_{1};
    RequestScheduler scheduler_;
    std::mutex inference_mtx_;
    mutable std::mutex log_mtx_;
    std::vector<int32_t> cached_prompt_tokens_;
    KvSnapshot pinned_slot_;              // Slot 0: auto-anchored IDE system+tools prefix (immune to LRU eviction)
    bool pinned_has_tools_ = false;
    std::string active_kv_cache_dir_;
    double kv_cache_dir_mbps_ = 0.0;
    std::string kv_model_key_;
    std::vector<ContextCheckpoint> context_checkpoints_;
    std::vector<KvSnapshot> prefix_slots_;
    std::vector<std::jthread> worker_threads_;
    std::jthread accept_thread_;
};

}  // namespace onion_gguf
