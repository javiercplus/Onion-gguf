#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>

namespace onion_gguf {

class CliProgressBar {
public:
    CliProgressBar(std::string label, size_t total_bytes, bool quiet)
        : label_(std::move(label)),
          total_bytes_(total_bytes),
          enabled_(!quiet && ::isatty(STDERR_FILENO) != 0 && total_bytes > 0) {}

    void update(size_t done_bytes) {
        if (!enabled_) return;
        const size_t clamped = done_bytes > total_bytes_ ? total_bytes_ : done_bytes;
        const int pct = static_cast<int>((clamped * 100ULL) / total_bytes_);
        if (pct == last_pct_ && clamped < total_bytes_) return;
        last_pct_ = pct;
        const double done_mb = static_cast<double>(clamped) / (1024.0 * 1024.0);
        const double tot_mb  = static_cast<double>(total_bytes_) / (1024.0 * 1024.0);
        std::fprintf(stderr, "\r[%s] %.1f / %.1f MiB (%d%%)\033[K",
                     label_.c_str(), done_mb, tot_mb, pct);
        std::fflush(stderr);
    }

    void finish() {
        if (!enabled_ || finished_) return;
        finished_ = true;
        update(total_bytes_);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }

    ~CliProgressBar() {
        if (enabled_ && !finished_ && last_pct_ >= 0) {
            std::fprintf(stderr, "\r\033[K");
            std::fflush(stderr);
        }
    }

private:
    std::string label_;
    size_t total_bytes_ = 0;
    bool enabled_ = false;
    bool finished_ = false;
    int last_pct_ = -1;
};

class CliPrefillSpinner {
public:
    explicit CliPrefillSpinner(std::string label, bool quiet)
        : label_(std::move(label)),
          enabled_(!quiet && ::isatty(STDERR_FILENO) != 0) {
        if (!enabled_) return;
        t0_ = std::chrono::steady_clock::now();
        thread_ = std::jthread([this](std::stop_token st) {
            static constexpr const char kFrames[] = "|/-\\";
            size_t f = 0;
            while (!st.stop_requested()) {
                const double sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0_).count();
                std::fprintf(stderr, "\r[%s] %c %.1fs\033[K",
                             label_.c_str(), kFrames[f++ % 4], sec);
                std::fflush(stderr);
                std::this_thread::sleep_for(std::chrono::milliseconds(120));
            }
        });
    }

    void stop() {
        if (!enabled_ || stopped_) return;
        stopped_ = true;
        if (thread_.joinable()) {
            thread_.request_stop();
            thread_.join();
        }
        std::fprintf(stderr, "\r\033[K");
        std::fflush(stderr);
    }

    ~CliPrefillSpinner() { stop(); }

private:
    std::string label_;
    bool enabled_ = false;
    bool stopped_ = false;
    std::chrono::steady_clock::time_point t0_{};
    std::jthread thread_;
};

}  // namespace onion_gguf
