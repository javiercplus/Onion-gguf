#pragma once

#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace onion_gguf {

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

/**
 * Move-only RAII read-only memory-mapped file (open + mmap PROT_READ|MAP_PRIVATE).
 * Guarantees deterministic munmap() + close() with zero FD or address-space leaks.
 */
class MappedFile {
public:
    MappedFile() noexcept = default;

    static MappedFile open_readonly(const std::string& path) {
        UniqueFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
        if (!fd) {
            throw std::runtime_error("MappedFile: open failed for " + path);
        }
        struct stat st{};
        if (::fstat(fd.get(), &st) != 0 || st.st_size <= 0) {
            throw std::runtime_error("MappedFile: fstat failed or empty file: " + path);
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd.get(), 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error("MappedFile: mmap failed for " + path);
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void)::madvise(addr, sz, MADV_HUGEPAGE);
#endif
        MappedFile out;
        out.fd_ = std::move(fd);
        out.region_ = MmapRegion(addr, sz);
        return out;
    }

    ~MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&&) noexcept = default;
    MappedFile& operator=(MappedFile&&) noexcept = default;

    void reset() noexcept {
        region_.reset();
        fd_.reset();
    }

    void advise_willneed(size_t offset, size_t len) const noexcept {
        if (!valid() || offset >= size() || len == 0) {
            return;
        }
        const size_t clamped = (offset + len > size()) ? (size() - offset) : len;
        const size_t aligned_off = static_cast<size_t>(align_down(offset, kDirectIoBlockSize));
        const size_t aligned_len = clamped + (offset - aligned_off);
        ::madvise(static_cast<uint8_t*>(region_.data()) + aligned_off, aligned_len, MADV_WILLNEED);
    }

    [[nodiscard]] const uint8_t* data() const noexcept {
        return valid() ? static_cast<const uint8_t*>(region_.data()) : nullptr;
    }
    [[nodiscard]] size_t size() const noexcept { return region_.size(); }
    [[nodiscard]] bool valid() const noexcept { return region_.valid(); }
    explicit operator bool() const noexcept { return valid(); }

private:
    UniqueFd fd_;
    MmapRegion region_;
};

}  // namespace onion_gguf
