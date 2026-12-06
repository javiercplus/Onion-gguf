#pragma once

#include <cstddef>
#include <cstdint>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>

namespace gguf_stream {

constexpr size_t kDirectIoBlockSize = 4096;

[[nodiscard]] constexpr uint64_t align_down(uint64_t value, size_t alignment) noexcept {
    return value & ~(static_cast<uint64_t>(alignment) - 1ULL);
}

[[nodiscard]] constexpr uint64_t align_up(uint64_t value, size_t alignment) noexcept {
    const uint64_t mask = static_cast<uint64_t>(alignment) - 1ULL;
    return (value + mask) & ~mask;
}

[[nodiscard]] constexpr size_t align_up_size(size_t value, size_t alignment) noexcept {
    const size_t mask = alignment - 1U;
    return (value + mask) & ~mask;
}

/**
 * Move-only RAII wrapper for POSIX file descriptors.
 * Guarantees deterministic close() on scope exit or exception unwind.
 */
class UniqueFd {
public:
    UniqueFd() noexcept = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) {}

    ~UniqueFd() {
        reset();
    }

    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;

    UniqueFd(UniqueFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = std::exchange(other.fd_, -1);
        }
        return *this;
    }

    void reset(int new_fd = -1) noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = new_fd;
    }

    [[nodiscard]] int get() const noexcept { return fd_; }
    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
    explicit operator bool() const noexcept { return valid(); }

private:
    int fd_ = -1;
};

/**
 * Move-only RAII wrapper for mmap() regions (used by raw io_uring ring mappings).
 */
class MmapRegion {
public:
    MmapRegion() noexcept = default;
    MmapRegion(void* ptr, size_t length) noexcept : ptr_(ptr), length_(length) {}

    ~MmapRegion() {
        reset();
    }

    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;

    MmapRegion(MmapRegion&& other) noexcept
        : ptr_(std::exchange(other.ptr_, MAP_FAILED))
        , length_(std::exchange(other.length_, 0)) {}

    MmapRegion& operator=(MmapRegion&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, MAP_FAILED);
            length_ = std::exchange(other.length_, 0);
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_ != MAP_FAILED && ptr_ != nullptr && length_ > 0) {
            ::munmap(ptr_, length_);
        }
        ptr_ = MAP_FAILED;
        length_ = 0;
    }

    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return length_; }
    [[nodiscard]] bool valid() const noexcept { return ptr_ != MAP_FAILED && ptr_ != nullptr; }

private:
    void* ptr_ = MAP_FAILED;
    size_t length_ = 0;
};

}  // namespace gguf_stream
