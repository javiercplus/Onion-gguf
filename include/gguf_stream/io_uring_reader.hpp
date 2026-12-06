#pragma once

#include "gguf_stream/raii.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <sys/uio.h>

#include <vector>

namespace gguf_stream {

struct ReadRequest {
    uint64_t aligned_offset = 0;  // Must be multiple of 4096
    void*    aligned_dst    = nullptr;  // Must be 4096-byte aligned
    size_t   aligned_len    = 0;  // Must be multiple of 4096
};

struct ReadvRequest {
    uint64_t aligned_offset = 0;
    std::vector<iovec> iovs;
};

/**
 * Asynchronous direct-I/O reader backed by Linux io_uring + O_DIRECT.
 * Supports both liburing (when available) and direct Linux io_uring syscalls.
 * Move-only RAII: owns the file descriptor and io_uring ring mappings.
 */
class IoUringReader {
public:
    explicit IoUringReader(const std::string& file_path, unsigned queue_depth = 64);
    ~IoUringReader();

    IoUringReader(const IoUringReader&) = delete;
    IoUringReader& operator=(const IoUringReader&) = delete;

    IoUringReader(IoUringReader&&) noexcept;
    IoUringReader& operator=(IoUringReader&&) noexcept;

    void read_batch(std::span<const ReadRequest> requests);
    void readv_scatter(uint64_t aligned_offset, std::span<const iovec> iovs);
    void readv_batch(std::span<const ReadvRequest> requests);

    [[nodiscard]] bool is_direct_io() const noexcept { return o_direct_active_; }
    [[nodiscard]] bool is_io_uring_active() const noexcept { return io_uring_active_; }
    [[nodiscard]] int fd() const noexcept { return fd_.get(); }

private:
    struct RingImpl;

    UniqueFd fd_;
    uint64_t file_size_ = 0;
    bool o_direct_active_ = false;
    bool io_uring_active_ = false;
    unsigned queue_depth_ = 64;
    std::unique_ptr<RingImpl> ring_;
};

}  // namespace gguf_stream
