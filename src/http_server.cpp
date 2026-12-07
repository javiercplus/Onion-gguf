#include "onion_gguf/http_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <netdb.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include <variant>
#include <vector>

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

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::unordered_map<std::string, JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data); }

    bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(data) : def; }
    double as_number(double def = 0.0) const { return is_number() ? std::get<double>(data) : def; }
    int as_int(int def = 0) const { return is_number() ? static_cast<int>(std::get<double>(data)) : def; }
    const std::string& as_string() const { return std::get<std::string>(data); }
    const JsonArray& as_array() const { return std::get<JsonArray>(data); }
    const JsonObject& as_object() const { return std::get<JsonObject>(data); }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON");
        }
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }
        return s_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonValue{parse_string()};
        if (c == 't') {
            expect("true");
            return JsonValue{true};
        }
        if (c == 'f') {
            expect("false");
            return JsonValue{false};
        }
        if (c == 'n') {
            expect("null");
            return JsonValue{nullptr};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error("Invalid JSON value");
    }

    void expect(std::string_view kw) {
        if (s_.substr(pos_, kw.size()) != kw) {
            throw std::runtime_error("Unexpected token in JSON");
        }
        pos_ += kw.size();
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::string parse_string() {
        if (get() != '"') {
            throw std::runtime_error("Expected '\"'");
        }
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            throw std::runtime_error("Incomplete \\u escape");
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = get();
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else throw std::runtime_error("Invalid hex in \\u escape");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        const std::string num_str(s_.substr(start, pos_ - start));
        try {
            size_t idx = 0;
            double v = std::stod(num_str, &idx);
            if (idx != num_str.size()) {
                throw std::runtime_error("Invalid number");
            }
            return JsonValue{v};
        } catch (...) {
            throw std::runtime_error("Invalid number in JSON: " + num_str);
        }
    }

    JsonValue parse_array() {
        get();  // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue{std::move(arr)};
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return JsonValue{std::move(arr)};
    }

    JsonValue parse_object() {
        get();  // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue{std::move(obj)};
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') {
                throw std::runtime_error("Expected ':' in JSON object");
            }
            obj[std::move(key)] = parse_value();
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return JsonValue{std::move(obj)};
    }

    std::string_view s_;
    size_t pos_ = 0;
};

int64_t unix_timestamp_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string next_completion_id() {
    static std::atomic<uint64_t> counter{1};
    return "chatcmpl-onion-" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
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

    if (req.method == "GET" && req.path == "/health") {
        handle_health(client_fd.get());
    } else if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(client_fd.get());
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(client_fd.get(), req);
    } else if (req.method == "POST" && req.path == "/v1/completions") {
        handle_completions(client_fd.get(), req);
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

void HttpServer::handle_chat_completions(int fd, const HttpRequest& req) {
    JsonValue root;
    try {
        root = JsonParser(req.body).parse();
    } catch (const std::exception& ex) {
        send_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + ex.what());
        return;
    }

    if (!root.is_object()) {
        send_error(fd, 400, "Bad Request", "Request body must be a JSON object");
        return;
    }
    const auto& obj = root.as_object();

    auto msg_it = obj.find("messages");
    if (msg_it == obj.end() || !msg_it->second.is_array() || msg_it->second.as_array().empty()) {
        send_error(fd, 400, "Bad Request", "Missing or empty 'messages' array");
        return;
    }

    std::vector<ChatMessage> messages;
    messages.reserve(msg_it->second.as_array().size());
    for (const auto& m : msg_it->second.as_array()) {
        if (!m.is_object()) {
            send_error(fd, 400, "Bad Request", "Each message must be an object");
            return;
        }
        const auto& mobj = m.as_object();
        auto r_it = mobj.find("role");
        auto c_it = mobj.find("content");
        if (r_it == mobj.end() || !r_it->second.is_string() ||
            c_it == mobj.end() || !c_it->second.is_string()) {
            send_error(fd, 400, "Bad Request", "Each message requires string 'role' and 'content'");
            return;
        }
        messages.push_back(ChatMessage{r_it->second.as_string(), c_it->second.as_string()});
    }
    const ChatTemplateFamily active_tmpl =
        (cfg_.chat_template == ChatTemplateFamily::Auto)
            ? detect_chat_template(tokenizer_.chat_template(), pipeline_.index().hparams().arch)
            : cfg_.chat_template;
    const std::string formatted_prompt = format_chat_messages(active_tmpl, messages, true);

    SamplingConfig samp_cfg;
    int max_tokens = 256;
    bool stream = false;
    std::vector<std::string> stop_seqs;

    if (auto it = obj.find("max_tokens"); it != obj.end() && it->second.is_number()) {
        max_tokens = std::max(1, it->second.as_int(256));
    }
    if (auto it = obj.find("temperature"); it != obj.end() && it->second.is_number()) {
        samp_cfg.temp = static_cast<float>(it->second.as_number(0.7));
        if (samp_cfg.temp <= 0.0f) {
            samp_cfg.greedy = true;
        }
    }
    if (auto it = obj.find("top_k"); it != obj.end() && it->second.is_number()) {
        samp_cfg.top_k = std::max(1, it->second.as_int(40));
    }
    if (auto it = obj.find("top_p"); it != obj.end() && it->second.is_number()) {
        samp_cfg.top_p = static_cast<float>(it->second.as_number(0.95));
    }
    if (auto it = obj.find("min_p"); it != obj.end() && it->second.is_number()) {
        samp_cfg.min_p = static_cast<float>(it->second.as_number(0.05));
    }
    if (auto it = obj.find("repeat_penalty"); it != obj.end() && it->second.is_number()) {
        samp_cfg.repeat_penalty = static_cast<float>(it->second.as_number(1.1));
    }
    if (auto it = obj.find("repeat_last_n"); it != obj.end() && it->second.is_number()) {
        samp_cfg.repeat_last_n = std::max(0, it->second.as_int(64));
    }
    if (auto it = obj.find("seed"); it != obj.end() && it->second.is_number()) {
        samp_cfg.seed = static_cast<uint64_t>(std::max(0.0, it->second.as_number(42.0)));
    }
    if (auto it = obj.find("stream"); it != obj.end() && it->second.is_bool()) {
        stream = it->second.as_bool(false);
    }
    if (auto it = obj.find("stop"); it != obj.end()) {
        if (it->second.is_string() && !it->second.as_string().empty()) {
            stop_seqs.push_back(it->second.as_string());
        } else if (it->second.is_array()) {
            for (const auto& s : it->second.as_array()) {
                if (s.is_string() && !s.as_string().empty()) {
                    stop_seqs.push_back(s.as_string());
                }
            }
        }
    }

    std::vector<int32_t> prompt_ids;
    if (!tokenizer_.empty()) {
        prompt_ids = tokenizer_.encode(formatted_prompt, /*allow_special=*/true);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(tokenizer_.bos_id() >= 0 ? tokenizer_.bos_id() : 0);
        }
    } else {
        const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
        for (unsigned char ch : formatted_prompt) {
            prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
        }
        if (prompt_ids.empty()) {
            prompt_ids.push_back(1);
        }
    }

    if (prompt_ids.size() >= pipeline_.ctx_size()) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds model context window");
        return;
    }

    const int remaining_ctx = static_cast<int>(pipeline_.ctx_size() - prompt_ids.size());
    const int gen_limit = std::min(max_tokens, remaining_ctx);
    const std::string cmpl_id = next_completion_id();
    const int64_t created_ts = unix_timestamp_now();

    std::lock_guard<std::mutex> lock(inference_mtx_);
    size_t cached_prefix = 0;
    if (cfg_.prefix_cache) {
        cached_prefix = pipeline_.match_kv_prefix(prompt_ids);
        if (cached_prefix > 0) {
            pipeline_.truncate_kv_cache(cached_prefix);
        } else {
            pipeline_.reset_kv_cache();
        }
    } else {
        pipeline_.reset_kv_cache();
    }
    const size_t eval_tokens = prompt_ids.size() - cached_prefix;
    std::cout << "Prefix Cache: reused " << cached_prefix << "/" << prompt_ids.size()
              << " prompt tokens (prefilled " << eval_tokens << " tokens)\n" << std::flush;

    auto emit_sse_chunk = [&](std::string_view delta_json, const char* finish_reason) -> bool {
        std::string payload = "data: {\"id\":\"" + cmpl_id +
                              "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                              std::to_string(created_ts) + ",\"model\":\"" +
                              json_escape(cfg_.model_id) + "\",\"choices\":[{\"index\":0,\"delta\":" +
                              std::string(delta_json) + ",\"finish_reason\":";
        if (finish_reason != nullptr) {
            payload += "\"";
            payload += finish_reason;
            payload += "\"";
        } else {
            payload += "null";
        }
        payload += "}]}\n\n";
        return send_all(fd, payload);
    };

    bool client_alive = true;
    if (stream) {
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n" +
            cors_headers() +
            "Connection: close\r\n\r\n";
        client_alive = send_all(fd, sse_hdr) && emit_sse_chunk("{\"role\":\"assistant\"}", nullptr);
    }

    std::vector<float> logits;
    TelemetryReport rep;
    int32_t pos = static_cast<int32_t>(cached_prefix);

    for (size_t i = cached_prefix; i < prompt_ids.size() && client_alive; ++i) {
        if (!running_.load(std::memory_order_acquire)) {
            client_alive = false;
            break;
        }
        pipeline_.run_token_step(prompt_ids[i], pos++, logits, rep);
    }

    Sampler sampler(samp_cfg);
    const bool use_gpu_greedy = sampler.is_greedy() && pipeline_.is_static_argmax_active();
    int32_t next_tok = client_alive ? sampler.sample(logits) : 0;
    std::string generated_text;
    std::string finish_reason = "length";
    int completion_tokens = 0;

    for (int step = 0; step < gen_limit && client_alive; ++step) {
        if (!running_.load(std::memory_order_acquire)) {
            client_alive = false;
            break;
        }
        if (!tokenizer_.empty() && tokenizer_.is_stop_token(next_tok)) {
            finish_reason = "stop";
            break;
        }

        std::string piece;
        if (!tokenizer_.empty()) {
            piece = tokenizer_.decode_token(next_tok, /*skip_special=*/true);
        } else {
            piece = "<tok" + std::to_string(next_tok) + ">";
        }

        generated_text += piece;
        ++completion_tokens;

        bool hit_stop_seq = false;
        for (const auto& s : stop_seqs) {
            const size_t found = generated_text.find(s);
            if (found != std::string::npos) {
                generated_text.resize(found);
                finish_reason = "stop";
                hit_stop_seq = true;
                break;
            }
        }
        if (hit_stop_seq) {
            break;
        }

        if (stream && !piece.empty()) {
            client_alive = emit_sse_chunk("{\"content\":\"" + json_escape(piece) + "\"}", nullptr);
            if (!client_alive) {
                break;
            }
        }

        if (step + 1 < gen_limit && pos < static_cast<int32_t>(pipeline_.ctx_size())) {
            if (use_gpu_greedy) {
                next_tok = pipeline_.run_static_decode_greedy(next_tok, pos++, &rep);
                sampler.accept(next_tok);
            } else {
                pipeline_.run_token_step(next_tok, pos++, logits, rep);
                next_tok = sampler.sample(logits);
            }
        }
    }

    if (stream) {
        if (client_alive) {
            if (emit_sse_chunk("{}", finish_reason.c_str())) {
                send_all(fd, "data: [DONE]\n\n");
            }
        }
        return;
    }

    const int prompt_tokens = static_cast<int>(prompt_ids.size());
    const int total_tokens = prompt_tokens + completion_tokens;
    const std::string json =
        "{\"id\":\"" + cmpl_id +
        "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created_ts) +
        ",\"model\":\"" + json_escape(cfg_.model_id) +
        "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
        json_escape(generated_text) + "\"},\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";
    send_json_response(fd, 200, "OK", json);
}

void HttpServer::handle_completions(int fd, const HttpRequest& req) {
    JsonValue root;
    try {
        root = JsonParser(req.body).parse();
    } catch (const std::exception& ex) {
        send_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!root.is_object()) {
        send_error(fd, 400, "Bad Request", "Request body must be a JSON object");
        return;
    }
    const auto& obj = root.as_object();
    auto p_it = obj.find("prompt");
    if (p_it == obj.end() || !p_it->second.is_string()) {
        send_error(fd, 400, "Bad Request", "Missing string 'prompt' field");
        return;
    }
    const std::string& raw_prompt = p_it->second.as_string();

    SamplingConfig samp_cfg;
    int max_tokens = 256;
    bool stream = false;
    std::vector<std::string> stop_seqs;

    if (auto it = obj.find("max_tokens"); it != obj.end() && it->second.is_number()) {
        max_tokens = std::max(1, it->second.as_int(256));
    }
    if (auto it = obj.find("temperature"); it != obj.end() && it->second.is_number()) {
        samp_cfg.temp = static_cast<float>(it->second.as_number(0.7));
        if (samp_cfg.temp <= 0.0f) samp_cfg.greedy = true;
    }
    if (auto it = obj.find("top_k"); it != obj.end() && it->second.is_number()) {
        samp_cfg.top_k = std::max(1, it->second.as_int(40));
    }
    if (auto it = obj.find("top_p"); it != obj.end() && it->second.is_number()) {
        samp_cfg.top_p = static_cast<float>(it->second.as_number(0.95));
    }
    if (auto it = obj.find("min_p"); it != obj.end() && it->second.is_number()) {
        samp_cfg.min_p = static_cast<float>(it->second.as_number(0.05));
    }
    if (auto it = obj.find("repeat_penalty"); it != obj.end() && it->second.is_number()) {
        samp_cfg.repeat_penalty = static_cast<float>(it->second.as_number(1.1));
    }
    if (auto it = obj.find("repeat_last_n"); it != obj.end() && it->second.is_number()) {
        samp_cfg.repeat_last_n = std::max(0, it->second.as_int(64));
    }
    if (auto it = obj.find("seed"); it != obj.end() && it->second.is_number()) {
        samp_cfg.seed = static_cast<uint64_t>(std::max(0.0, it->second.as_number(42.0)));
    }
    if (auto it = obj.find("stream"); it != obj.end() && it->second.is_bool()) {
        stream = it->second.as_bool(false);
    }
    if (auto it = obj.find("stop"); it != obj.end()) {
        if (it->second.is_string() && !it->second.as_string().empty()) {
            stop_seqs.push_back(it->second.as_string());
        } else if (it->second.is_array()) {
            for (const auto& s : it->second.as_array()) {
                if (s.is_string() && !s.as_string().empty()) stop_seqs.push_back(s.as_string());
            }
        }
    }

    std::vector<int32_t> prompt_ids;
    if (!tokenizer_.empty()) {
        prompt_ids = tokenizer_.encode(raw_prompt, true);
        if (prompt_ids.empty()) {
            prompt_ids.push_back(tokenizer_.bos_id() >= 0 ? tokenizer_.bos_id() : 0);
        }
    } else {
        const size_t vocab_sz = std::max<size_t>(1, static_cast<size_t>(pipeline_.index().hparams().n_vocab));
        for (unsigned char ch : raw_prompt) {
            prompt_ids.push_back(static_cast<int32_t>(ch % vocab_sz));
        }
        if (prompt_ids.empty()) prompt_ids.push_back(1);
    }

    if (prompt_ids.size() >= pipeline_.ctx_size()) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds model context window");
        return;
    }

    const int remaining_ctx = static_cast<int>(pipeline_.ctx_size() - prompt_ids.size());
    const int gen_limit = std::min(max_tokens, remaining_ctx);
    const std::string cmpl_id = next_completion_id();
    const int64_t created_ts = unix_timestamp_now();

    std::lock_guard<std::mutex> lock(inference_mtx_);
    size_t cached_prefix = 0;
    if (cfg_.prefix_cache) {
        cached_prefix = pipeline_.match_kv_prefix(prompt_ids);
        if (cached_prefix > 0) {
            pipeline_.truncate_kv_cache(cached_prefix);
        } else {
            pipeline_.reset_kv_cache();
        }
    } else {
        pipeline_.reset_kv_cache();
    }
    const size_t eval_tokens = prompt_ids.size() - cached_prefix;
    std::cout << "Prefix Cache: reused " << cached_prefix << "/" << prompt_ids.size()
              << " prompt tokens (prefilled " << eval_tokens << " tokens)\n" << std::flush;

    bool client_alive = true;
    if (stream) {
        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n" +
            cors_headers() +
            "Connection: close\r\n\r\n";
        client_alive = send_all(fd, sse_hdr);
    }

    std::vector<float> logits;
    TelemetryReport rep;
    int32_t pos = static_cast<int32_t>(cached_prefix);
    for (size_t i = cached_prefix; i < prompt_ids.size() && client_alive; ++i) {
        if (!running_.load(std::memory_order_acquire)) {
            client_alive = false;
            break;
        }
        pipeline_.run_token_step(prompt_ids[i], pos++, logits, rep);
    }

    Sampler sampler(samp_cfg);
    const bool use_gpu_greedy = sampler.is_greedy() && pipeline_.is_static_argmax_active();
    int32_t next_tok = client_alive ? sampler.sample(logits) : 0;
    std::string generated_text;
    std::string finish_reason = "length";
    int completion_tokens = 0;

    for (int step = 0; step < gen_limit && client_alive; ++step) {
        if (!running_.load(std::memory_order_acquire)) {
            client_alive = false;
            break;
        }
        if (!tokenizer_.empty() && tokenizer_.is_stop_token(next_tok)) {
            finish_reason = "stop";
            break;
        }
        const std::string piece = !tokenizer_.empty()
                                      ? tokenizer_.decode_token(next_tok, true)
                                      : ("<tok" + std::to_string(next_tok) + ">");
        generated_text += piece;
        ++completion_tokens;

        bool hit_stop_seq = false;
        for (const auto& s : stop_seqs) {
            const size_t found = generated_text.find(s);
            if (found != std::string::npos) {
                generated_text.resize(found);
                finish_reason = "stop";
                hit_stop_seq = true;
                break;
            }
        }
        if (hit_stop_seq) break;

        if (stream && !piece.empty()) {
            const std::string chunk =
                "data: {\"id\":\"" + cmpl_id +
                "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":\"" + json_escape(cfg_.model_id) +
                "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(piece) +
                "\",\"finish_reason\":null}]}\n\n";
            client_alive = send_all(fd, chunk);
            if (!client_alive) break;
        }
        if (step + 1 < gen_limit && pos < static_cast<int32_t>(pipeline_.ctx_size())) {
            if (use_gpu_greedy) {
                next_tok = pipeline_.run_static_decode_greedy(next_tok, pos++, &rep);
                sampler.accept(next_tok);
            } else {
                pipeline_.run_token_step(next_tok, pos++, logits, rep);
                next_tok = sampler.sample(logits);
            }
        }
    }

    if (stream) {
        if (client_alive) {
            const std::string fin =
                "data: {\"id\":\"" + cmpl_id +
                "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
                ",\"model\":\"" + json_escape(cfg_.model_id) +
                "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" +
                finish_reason + "\"}]}\n\ndata: [DONE]\n\n";
            send_all(fd, fin);
        }
        return;
    }

    const int prompt_tokens = static_cast<int>(prompt_ids.size());
    const int total_tokens = prompt_tokens + completion_tokens;
    const std::string json =
        "{\"id\":\"" + cmpl_id +
        "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created_ts) +
        ",\"model\":\"" + json_escape(cfg_.model_id) +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(generated_text) +
        "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_prefix) + "}" +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";
    send_json_response(fd, 200, "OK", json);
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
    const std::string body =
        std::string("{\"error\":{\"message\":\"") + json_escape(message) +
        "\",\"type\":\"invalid_request_error\"}}";
    send_json_response(fd, status_code, status_text, body);
}

}  // namespace onion_gguf
