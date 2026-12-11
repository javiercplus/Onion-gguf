#include "onion_gguf/server/http_server.hpp"
#include <iostream>

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace onion_gguf {

using namespace detail;

void HttpServer::RequestScheduler::configure(size_t max_concurrent, size_t max_queue_size) {
    std::lock_guard<std::mutex> lock(mtx_);
    max_concurrent_ = std::clamp<size_t>(max_concurrent, 1, 16);
    max_queue_size_ = max_queue_size;
    stopped_ = false;
    active_ = 0;
    queue_.clear();
}

bool HttpServer::RequestScheduler::try_enqueue(QueuedRequest&& item, size_t& out_active, size_t& out_queued) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (stopped_) {
        out_active = active_;
        out_queued = queue_.size();
        return false;
    }
    if (queue_.size() >= max_queue_size_) {
        out_active = active_;
        out_queued = queue_.size();
        return false;
    }
    queue_.push_back(std::move(item));
    out_active = active_;
    out_queued = queue_.size();
    cv_.notify_one();
    return true;
}

bool HttpServer::RequestScheduler::dequeue(std::stop_token stoken, QueuedRequest& out_item) {
    std::unique_lock<std::mutex> lock(mtx_);
    cv_.wait(lock, [&] {
        return stopped_ || stoken.stop_requested() || (!queue_.empty() && active_ < max_concurrent_);
    });
    if (stopped_ || stoken.stop_requested() || queue_.empty()) {
        return false;
    }
    out_item = std::move(queue_.front());
    queue_.pop_front();
    ++active_;
    return true;
}

void HttpServer::RequestScheduler::release_slot() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (active_ > 0) {
        --active_;
    }
    cv_.notify_one();
}

void HttpServer::RequestScheduler::shutdown() {
    std::lock_guard<std::mutex> lock(mtx_);
    stopped_ = true;
    queue_.clear();
    cv_.notify_all();
}

void HttpServer::RequestScheduler::reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    stopped_ = false;
    queue_.clear();
    active_ = 0;
}

size_t HttpServer::RequestScheduler::active_count() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_;
}

size_t HttpServer::RequestScheduler::queued_count() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return queue_.size();
}
bool HttpServer::read_http_request(int fd, HttpRequest& req) {
    struct timeval tv {};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (raw.size() < kMaxHeaderBytes) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end != std::string::npos) {
            break;
        }
    }
    if (header_end == std::string::npos) {
        return false;
    }

    const std::string header_block = raw.substr(0, header_end);
    std::istringstream iss(header_block);
    std::string request_line;
    if (!std::getline(iss, request_line)) {
        return false;
    }
    if (!request_line.empty() && request_line.back() == '\r') {
        request_line.pop_back();
    }

    std::istringstream rl_iss(request_line);
    std::string version;
    if (!(rl_iss >> req.method >> req.path >> version)) {
        return false;
    }
    const size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) {
        req.path.resize(qpos);
    }

    std::string line;
    size_t content_length = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = to_lower_ascii(trim_ascii(std::string_view(line).substr(0, colon)));
        const std::string val = trim_ascii(std::string_view(line).substr(colon + 1));
        req.headers[key] = val;
        if (key == "content-length") {
            try {
                content_length = static_cast<size_t>(std::stoull(val));
            } catch (...) {
                return false;
            }
        }
    }

    if (content_length > kMaxBodyBytes) {
        return false;
    }

    const size_t body_start = header_end + 4;
    req.body = raw.substr(body_start);
    while (req.body.size() < content_length) {
        const size_t remaining = content_length - req.body.size();
        const size_t to_read = remaining < sizeof(buf) ? remaining : sizeof(buf);
        const ssize_t n = ::recv(fd, buf, to_read, 0);
        if (n <= 0) {
            return false;
        }
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }

    return true;
}
bool HttpServer::check_auth(const HttpRequest& req) const {
    if (cfg_.api_key.empty()) {
        return true;
    }
    if (req.path.rfind("/v1/", 0) != 0) {
        return true;
    }
    auto it = req.headers.find("authorization");
    if (it == req.headers.end()) {
        return false;
    }
    const std::string expected = "Bearer " + cfg_.api_key;
    return it->second == expected;
}
void HttpServer::enqueue_inference_request(UniqueFd client_fd, HttpRequest req) {
    const uint64_t rid = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    const int raw_fd = client_fd.get();
    const std::string req_method = req.method;
    const std::string req_path = req.path;
    QueuedRequest item{std::move(client_fd), std::move(req), rid, std::chrono::steady_clock::now()};
    size_t active_now = 0;
    size_t queued_now = 0;
    if (!scheduler_.try_enqueue(std::move(item), active_now, queued_now)) {
        {
            std::lock_guard<std::mutex> lck(log_mtx_);
            std::cerr << "[HTTP] id=" << rid << " " << req_method << " " << req_path
                      << " | status=429 (queue full: active=" << active_now
                      << "/" << scheduler_.max_concurrent() << ", queued=" << queued_now
                      << "/" << scheduler_.max_queue_size() << ")\n" << std::flush;
        }
        send_error_with_type(raw_fd, 429, "Too Many Requests", "Server queue full", "rate_limit_error");
        return;
    }
    if (cfg_.verbose) {
        std::lock_guard<std::mutex> lck(log_mtx_);
        std::cerr << "[Queue] enqueued id=" << rid
                  << " | active=" << active_now << "/" << scheduler_.max_concurrent()
                  << " | queued=" << queued_now << "/" << scheduler_.max_queue_size() << "\n"
                  << std::flush;
    }
}
void HttpServer::handle_connection(UniqueFd client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd.get(), req)) {
        send_error(client_fd.get(), 400, "Bad Request", "Malformed HTTP request");
        return;
    }

    if (req.method == "OPTIONS") {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n" +
            cors_headers() +
            "Connection: close\r\n"
            "Content-Length: 0\r\n\r\n";
        send_all(client_fd.get(), resp);
        return;
    }

    if (!check_auth(req)) {
        send_error(client_fd.get(), 401, "Unauthorized", "Invalid or missing API key");
        return;
    }

    struct RouteEntry {
        std::string_view method;
        std::string_view path;
        void (*dispatch)(HttpServer&, UniqueFd, HttpRequest);
    };
    static constexpr std::array<RouteEntry, 6> kRoutes = {{
        {"GET",  "/health",              [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_health(fd.get()); }},
        {"GET",  "/v1/models",           [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_models(fd.get()); }},
        {"GET",  "/v1/cache/stats",      [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_cache_stats(fd.get()); }},
        {"POST", "/v1/cache/clear",      [](HttpServer& s, UniqueFd fd, HttpRequest) { s.handle_cache_clear(fd.get()); }},
        {"POST", "/v1/chat/completions", [](HttpServer& s, UniqueFd fd, HttpRequest r) { s.enqueue_inference_request(std::move(fd), std::move(r)); }},
        {"POST", "/v1/completions",      [](HttpServer& s, UniqueFd fd, HttpRequest r) { s.enqueue_inference_request(std::move(fd), std::move(r)); }},
    }};

    for (const auto& route : kRoutes) {
        if (req.method == route.method && req.path == route.path) {
            route.dispatch(*this, std::move(client_fd), std::move(req));
            return;
        }
    }
    send_error(client_fd.get(), 404, "Not Found", "Unknown endpoint: " + req.path);
}
bool HttpServer::send_all(int fd, std::string_view data) noexcept {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string HttpServer::cors_headers() const {
    return "Access-Control-Allow-Origin: " + cfg_.cors_origin + "\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Cache-Control\r\n"
           "Access-Control-Max-Age: 86400\r\n";
}

void HttpServer::send_json_response(int fd,
                                    int status_code,
                                    std::string_view status_text,
                                    std::string_view json_body) const {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << cors_headers()
        << "Connection: close\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n"
        << json_body;
    send_all(fd, oss.str());
}

void HttpServer::send_error(int fd,
                            int status_code,
                            std::string_view status_text,
                            std::string_view message) const {
    send_error_with_type(fd, status_code, status_text, message, "invalid_request_error");
}

void HttpServer::send_error_with_type(int fd,
                                      int status_code,
                                      std::string_view status_text,
                                      std::string_view message,
                                      std::string_view err_type) const {
    const std::string body =
        std::string("{\"error\":{\"message\":\"") + json_escape(message) +
        "\",\"type\":\"" + json_escape(err_type) + "\"}}";
    send_json_response(fd, status_code, status_text, body);
}

}  // namespace onion_gguf
