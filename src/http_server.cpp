#include "onion_gguf/http_server.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

namespace onion_gguf {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string trim_ascii(std::string_view s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return std::string(s.substr(start, end - start));
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

}  // namespace

HttpServer::HttpServer(ServerConfig cfg, DoubleBufferedPipeline& pipeline, const GgufTokenizer& tokenizer)
    : cfg_(std::move(cfg))
    , pipeline_(pipeline)
    , tokenizer_(tokenizer) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::start() {
    if (running_.load(std::memory_order_acquire)) {
        return;
    }

    UniqueFd wakeup(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
    if (!wakeup) {
        throw std::runtime_error("HttpServer: eventfd() failed: " + std::string(std::strerror(errno)));
    }

    struct addrinfo hints {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    const std::string port_str = std::to_string(cfg_.port);
    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(cfg_.host.empty() ? nullptr : cfg_.host.c_str(),
                                  port_str.c_str(), &hints, &res);
    if (gai != 0 || res == nullptr) {
        throw std::runtime_error("HttpServer: getaddrinfo() failed: " + std::string(::gai_strerror(gai)));
    }

    UniqueFd listen_fd;
    int last_errno = 0;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        UniqueFd fd(::socket(p->ai_family, p->ai_socktype | SOCK_CLOEXEC, p->ai_protocol));
        if (!fd) {
            last_errno = errno;
            continue;
        }
        int opt = 1;
        ::setsockopt(fd.get(), SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (::bind(fd.get(), p->ai_addr, p->ai_addrlen) == 0) {
            listen_fd = std::move(fd);
            break;
        }
        last_errno = errno;
    }
    ::freeaddrinfo(res);

    if (!listen_fd) {
        throw std::runtime_error("HttpServer: bind() failed on " + cfg_.host + ":" + port_str +
                                 ": " + std::string(std::strerror(last_errno)));
    }

    if (::listen(listen_fd.get(), cfg_.backlog) != 0) {
        throw std::runtime_error("HttpServer: listen() failed: " + std::string(std::strerror(errno)));
    }

    struct sockaddr_storage addr {};
    socklen_t addrlen = sizeof(addr);
    if (::getsockname(listen_fd.get(), reinterpret_cast<struct sockaddr*>(&addr), &addrlen) == 0) {
        if (addr.ss_family == AF_INET) {
            bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in*>(&addr)->sin_port);
        } else if (addr.ss_family == AF_INET6) {
            bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in6*>(&addr)->sin6_port);
        }
    }

    listen_fd_ = std::move(listen_fd);
    wakeup_fd_ = std::move(wakeup);
    running_.store(true, std::memory_order_release);

    accept_thread_ = std::jthread([this](std::stop_token stoken) {
        accept_loop(stoken);
    });
}

void HttpServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        if (accept_thread_.joinable()) {
            accept_thread_.request_stop();
            accept_thread_.join();
        }
        listen_fd_.reset();
        wakeup_fd_.reset();
        return;
    }

    if (accept_thread_.joinable()) {
        accept_thread_.request_stop();
    }
    if (wakeup_fd_.valid()) {
        const uint64_t val = 1;
        const ssize_t ignored = ::write(wakeup_fd_.get(), &val, sizeof(val));
        (void)ignored;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    listen_fd_.reset();
    wakeup_fd_.reset();
}

void HttpServer::accept_loop(std::stop_token stoken) {
    while (!stoken.stop_requested() && running_.load(std::memory_order_acquire)) {
        struct pollfd fds[2] {};
        fds[0].fd = listen_fd_.get();
        fds[0].events = POLLIN;
        fds[1].fd = wakeup_fd_.get();
        fds[1].events = POLLIN;

        const int rc = ::poll(fds, 2, 250);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (rc == 0) {
            continue;
        }
        if (fds[1].revents & POLLIN) {
            break;
        }
        if (fds[0].revents & POLLIN) {
            struct sockaddr_storage client_addr {};
            socklen_t client_len = sizeof(client_addr);
            UniqueFd client_fd(::accept4(listen_fd_.get(),
                                         reinterpret_cast<struct sockaddr*>(&client_addr),
                                         &client_len,
                                         SOCK_CLOEXEC));
            if (!client_fd) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                    continue;
                }
                break;
            }
            handle_connection(std::move(client_fd));
        }
    }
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

void HttpServer::handle_connection(UniqueFd client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd.get(), req)) {
        send_error(client_fd.get(), 400, "Bad Request", "Malformed HTTP request");
        return;
    }

    if (req.method == "OPTIONS") {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n"
            "Content-Length: 0\r\n\r\n";
        send_all(client_fd.get(), resp);
        return;
    }

    if (!check_auth(req)) {
        send_error(client_fd.get(), 401, "Unauthorized", "Invalid or missing API key");
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        handle_health(client_fd.get());
    } else if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(client_fd.get());
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(client_fd.get(), req);
    } else {
        send_error(client_fd.get(), 404, "Not Found", "Unknown endpoint: " + req.path);
    }
}

void HttpServer::handle_health(int fd) {
    const std::string json =
        std::string("{\"status\":\"ok\",\"backend\":\"") +
        json_escape(pipeline_.backend_name()) +
        "\",\"pinned_layers\":" + std::to_string(pipeline_.pinned_layers()) +
        ",\"total_layers\":" + std::to_string(pipeline_.index().hparams().n_layers) + "}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::handle_models(int fd) {
    const std::string json =
        std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") +
        json_escape(cfg_.model_id) +
        "\",\"object\":\"model\",\"owned_by\":\"onion-gguf\"}]}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::handle_chat_completions(int fd, const HttpRequest& /*req*/) {
    send_error(fd, 501, "Not Implemented", "/v1/chat/completions not yet implemented");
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

void HttpServer::send_json_response(int fd, int status_code, std::string_view status_text, std::string_view json_body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: close\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n"
        << json_body;
    send_all(fd, oss.str());
}

void HttpServer::send_error(int fd, int status_code, std::string_view status_text, std::string_view message) {
    const std::string body =
        std::string("{\"error\":{\"message\":\"") + json_escape(message) +
        "\",\"type\":\"invalid_request_error\"}}";
    send_json_response(fd, status_code, status_text, body);
}

}  // namespace onion_gguf
