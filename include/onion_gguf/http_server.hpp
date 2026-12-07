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

namespace onion_gguf {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string api_key;
    std::string model_id = "onion-gguf";
    std::string cors_origin = "*";
    bool prefix_cache = true;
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
    std::jthread accept_thread_;
};

}  // namespace onion_gguf
