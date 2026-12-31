#include "onion_gguf/server/http_server.hpp"

#include "onion_gguf/server/http_json.hpp"
#include "onion_gguf/server/http_tool_parse.hpp"
#include "onion_gguf/memory/kv_cache.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <netdb.h>
#include <poll.h>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace onion_gguf {

using namespace detail;

HttpServer::HttpServer(ServerConfig cfg,
                       DoubleBufferedPipeline& pipeline,
                       const GgufTokenizer& tokenizer,
                       const VisionEncoder* vision)
    : cfg_(std::move(cfg))
    , pipeline_(pipeline)
    , tokenizer_(tokenizer)
    , vision_(vision) {}

HttpServer::~HttpServer() {
    stop();
}
bool HttpServer::is_client_disconnected(int fd) noexcept {
    if (fd < 0) {
        return true;
    }
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDHUP | POLLERR | POLLHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc < 0) {
        return errno != EINTR;
    }
    if (rc == 0) {
        return false;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) {
        return true;
    }
    if (pfd.revents & POLLIN) {
        char peek_byte = 0;
        const ssize_t n = ::recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) {
            return true;
        }
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return true;
        }
    }
    return false;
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

    active_kv_cache_dir_.clear();
    kv_cache_dir_mbps_ = 0.0;
    kv_model_key_ = pipeline_.index().hparams().arch + ":" +
                    std::to_string(pipeline_.index().hparams().n_layers) + ":" +
                    std::to_string(pipeline_.ctx_size()) + ":" +
                    std::to_string(static_cast<int>(pipeline_.kv_type()));

    if (cfg_.prefix_cache && cfg_.kv_cache_dir != "none" && !cfg_.kv_cache_dir.empty()) {
        std::string candidate_dir;
        if (cfg_.kv_cache_dir == "auto") {
            std::error_code ec;
            if (std::filesystem::exists("/dev/shm", ec) && !ec) {
                candidate_dir = "/dev/shm/onion-gguf-kv";
            }
        } else {
            candidate_dir = cfg_.kv_cache_dir;
        }
        if (!candidate_dir.empty()) {
            const double mbps = probe_storage_read_mbps(candidate_dir);
            if (mbps >= 80.0) {
                const auto& hp = pipeline_.index().hparams();
                active_kv_cache_dir_ = resolve_model_kv_cache_dir(
                    candidate_dir, cfg_.model_id, hp.arch,
                    hp.n_vocab, hp.n_layers, hp.n_embd, hp.n_head_kv, pipeline_.kv_type());
                std::error_code dir_ec;
                std::filesystem::create_directories(active_kv_cache_dir_, dir_ec);
                kv_cache_dir_mbps_ = mbps;
                if (cfg_.clear_cache_on_start) {
                    const size_t cleared = clear_kv_snapshot_dir(active_kv_cache_dir_);
                    if (cfg_.verbose) {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[KV Cache Dir] --clear-cache removed " << cleared
                                  << " persisted file(s) from " << active_kv_cache_dir_ << "\n" << std::flush;
                    }
                }
                KvSnapshot loaded;
                if (load_kv_snapshot_file(active_kv_cache_dir_, kv_model_key_ + ":tools", loaded)) {
                    pinned_slot_ = std::move(loaded);
                    pinned_has_tools_ = true;
                    if (cfg_.verbose) {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[KV Cache Dir] restored Pinned Slot #0 (tools, " << pinned_slot_.tokens.size()
                                  << " tokens) from " << active_kv_cache_dir_
                                  << " (" << std::fixed << std::setprecision(1) << mbps << " MB/s)\n" << std::flush;
                    }
                } else if (load_kv_snapshot_file(active_kv_cache_dir_, kv_model_key_, loaded)) {
                    pinned_slot_ = std::move(loaded);
                    pinned_has_tools_ = false;
                    if (cfg_.verbose) {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[KV Cache Dir] restored Pinned Slot #0 (" << pinned_slot_.tokens.size()
                                  << " tokens) from " << active_kv_cache_dir_
                                  << " (" << std::fixed << std::setprecision(1) << mbps << " MB/s)\n" << std::flush;
                    }
                } else if (cfg_.verbose) {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[KV Cache Dir] enabled: " << active_kv_cache_dir_
                              << " (" << std::fixed << std::setprecision(1) << mbps << " MB/s)\n" << std::flush;
                }
            } else if (cfg_.verbose) {
                std::cerr << "[KV Cache Dir] disabled (" << candidate_dir << " read speed "
                          << std::fixed << std::setprecision(1) << mbps
                          << " MB/s < 80.0 MB/s threshold)\n" << std::flush;
            }
        }
    }

    const size_t n_workers = std::clamp<size_t>(cfg_.max_concurrent, 1, 16);
    scheduler_.configure(n_workers, cfg_.max_queue_size);
    running_.store(true, std::memory_order_release);

    worker_threads_.clear();
    worker_threads_.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        worker_threads_.emplace_back([this](std::stop_token stoken) {
            worker_loop(stoken);
        });
    }

    accept_thread_ = std::jthread([this](std::stop_token stoken) {
        accept_loop(stoken);
    });
}
void HttpServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        scheduler_.shutdown();
        if (accept_thread_.joinable()) {
            accept_thread_.request_stop();
            accept_thread_.join();
        }
        for (auto& wt : worker_threads_) {
            if (wt.joinable()) {
                wt.request_stop();
                wt.join();
            }
        }
        worker_threads_.clear();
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
    scheduler_.shutdown();
    for (auto& wt : worker_threads_) {
        if (wt.joinable()) {
            wt.request_stop();
            wt.join();
        }
    }
    worker_threads_.clear();
    listen_fd_.reset();
    wakeup_fd_.reset();
}
void HttpServer::worker_loop(std::stop_token stoken) {
    while (!stoken.stop_requested() && running_.load(std::memory_order_acquire)) {
        QueuedRequest item;
        if (!scheduler_.dequeue(stoken, item)) {
            break;
        }
        {
            struct SlotGuard {
                RequestScheduler& sched;
                ~SlotGuard() { sched.release_slot(); }
            } slot_guard{scheduler_};

            if (cfg_.queue_timeout_ms > 0) {
                const auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - item.enqueued_at).count();
                if (static_cast<size_t>(std::max<int64_t>(0, waited_ms)) > cfg_.queue_timeout_ms) {
                    {
                        std::lock_guard<std::mutex> lck(log_mtx_);
                        std::cerr << "[HTTP] id=" << item.req_id << " " << item.req.method << " " << item.req.path
                                  << " | status=503 (queue timeout " << waited_ms << " ms)\n" << std::flush;
                    }
                    send_error_with_type(item.client_fd.get(), 503, "Service Unavailable",
                                         "Request timed out waiting in queue", "timeout_error");
                    continue;
                }
            }
            if (is_client_disconnected(item.client_fd.get())) {
                {
                    std::lock_guard<std::mutex> lck(log_mtx_);
                    std::cerr << "[HTTP] id=" << item.req_id << " " << item.req.method << " " << item.req.path
                              << " | status=aborted (client disconnected while queued)\n" << std::flush;
                }
                continue;
            }

            if (item.req.path == "/v1/chat/completions") {
                handle_chat_completions(item.client_fd.get(), item.req, item.req_id);
            } else if (item.req.path == "/v1/completions") {
                handle_completions(item.client_fd.get(), item.req, item.req_id);
            }
        }

        // Between turns (when completely idle), promote hot RAM/disk experts into cold VRAM slots.
        if (pipeline_.is_dynamic_expert_cache_enabled() &&
            scheduler_.active_count() == 0 &&
            scheduler_.queued_count() == 0) {
            std::unique_lock<std::mutex> lock(inference_mtx_, std::try_to_lock);
            if (lock.owns_lock() &&
                scheduler_.active_count() == 0 &&
                scheduler_.queued_count() == 0) {
                pipeline_.rebalance_hot_experts(32, 2);
            }
        }
    }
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

}  // namespace onion_gguf
