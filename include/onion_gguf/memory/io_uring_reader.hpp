#pragma once

#include "onion_gguf/core/raii.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <sys/uio.h>

#include <vector>

namespace onion_gguf {

struct ReadRequest {
    uint64_t aligned_offset = 0;  // Must be multiple of 4096
    void*    aligned_dst    = nullptr;  // Must be 4096-byte aligned
    size_t   aligned_len    = 0;  // Must be multiple of 4096
    uint32_t shard_idx      = 0;
};

struct ReadvRequest {
    uint64_t aligned_offset = 0;
    std::vector<iovec> iovs;
    uint32_t shard_idx      = 0;
};

struct MadviseRegion {
    void*  addr = nullptr;
    size_t len  = 0;
};

/**
 * Asynchronous direct-I/O reader backed by Linux io_uring + O_DIRECT.
 * Supports both liburing (when available) and direct Linux io_uring syscalls.
 * Move-only RAII: owns the file descriptor and io_uring ring mappings.
 */
class IoUringReader {
public:
    explicit IoUringReader(const std::string& file_path, unsigned queue_depth = 64);
    explicit IoUringReader(std::span<const std::string> shard_paths, unsigned queue_depth = 64);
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
    [[nodiscard]] int fd_for_shard(uint32_t shard_idx) const noexcept {
        if (shard_idx == 0) return fd_.get();
        const size_t idx = static_cast<size_t>(shard_idx - 1);
        return (idx < extra_fds_.size()) ? extra_fds_[idx].get() : fd_.get();
    }

private:
    friend class IoUringMadviseQueue;
    struct RingImpl;

    UniqueFd fd_;
    std::vector<UniqueFd> extra_fds_;
    uint64_t file_size_ = 0;
    bool o_direct_active_ = false;
    bool io_uring_active_ = false;
    unsigned queue_depth_ = 64;
    std::unique_ptr<RingImpl> ring_;
};

/**
 * Dedicated RAII io_uring queue for parallel IORING_OP_MADVISE (MADV_WILLNEED)
 * page-cache prefetching over lazy mmap() regions, with automatic ::madvise fallback.
 */
class IoUringMadviseQueue {
public:
    explicit IoUringMadviseQueue(unsigned queue_depth = 16);
    ~IoUringMadviseQueue();

    IoUringMadviseQueue(const IoUringMadviseQueue&) = delete;
    IoUringMadviseQueue& operator=(const IoUringMadviseQueue&) = delete;

    IoUringMadviseQueue(IoUringMadviseQueue&&) noexcept;
    IoUringMadviseQueue& operator=(IoUringMadviseQueue&&) noexcept;

    void advise_willneed_batch(std::span<const MadviseRegion> regions) noexcept;
    [[nodiscard]] bool is_io_uring_active() const noexcept { return io_uring_active_; }

private:
    struct Impl;
    bool io_uring_active_ = false;
    std::unique_ptr<Impl> impl_;
};

}  // namespace onion_gguf
