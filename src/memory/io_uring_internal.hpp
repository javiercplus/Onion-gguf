#pragma once

#include "onion_gguf/memory/io_uring_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

#if ONION_GGUF_HAVE_LIBURING
#include <liburing.h>
#else
#include <linux/io_uring.h>
#endif

namespace onion_gguf {
namespace detail {

class IoUringUnavailable : public std::runtime_error {
public:
    explicit IoUringUnavailable(const std::string& msg) : std::runtime_error(msg) {}
};

inline void pread_exact(int fd, void* dst, size_t len, uint64_t offset, uint64_t file_size) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len && (offset + done) < file_size) {
        const ssize_t n = ::pread(fd, out + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("pread fallback failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            if (offset + done >= file_size) {
                break;
            }
            throw std::runtime_error("pread fallback: unexpected EOF before file_size");
        }
        done += static_cast<size_t>(n);
    }
}

inline void preadv_exact(int fd, std::span<const iovec> iovs, uint64_t offset, uint64_t file_size) {
    if (offset >= file_size) {
        return;
    }
    const ssize_t n = ::preadv(fd, iovs.data(), static_cast<int>(iovs.size()), static_cast<off_t>(offset));
    if (n < 0) {
        throw std::runtime_error(std::string("preadv fallback failed: ") + std::strerror(errno));
    }
}

inline void validate_readv_request(const ReadvRequest& req) {
    if ((req.aligned_offset % kDirectIoBlockSize) != 0) {
        throw std::invalid_argument("IoUringReader: readv aligned_offset is not 4096-byte aligned");
    }
    for (const auto& iov : req.iovs) {
        if ((reinterpret_cast<uintptr_t>(iov.iov_base) % kDirectIoBlockSize) != 0) {
            throw std::invalid_argument("IoUringReader: iov_base is not 4096-byte aligned");
        }
        if ((iov.iov_len % kDirectIoBlockSize) != 0) {
            throw std::invalid_argument("IoUringReader: iov_len is not 4096-byte aligned");
        }
    }
}

inline void validate_request(const ReadRequest& req) {
    if (req.aligned_len == 0) {
        return;
    }
    if ((req.aligned_offset % kDirectIoBlockSize) != 0) {
        throw std::invalid_argument("IoUringReader: aligned_offset is not 4096-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(req.aligned_dst) % kDirectIoBlockSize) != 0) {
        throw std::invalid_argument("IoUringReader: aligned_dst is not 4096-byte aligned");
    }
    if ((req.aligned_len % kDirectIoBlockSize) != 0) {
        throw std::invalid_argument("IoUringReader: aligned_len is not 4096-byte aligned");
    }
}

#if !ONION_GGUF_HAVE_LIBURING
inline int sys_io_uring_setup(unsigned entries, io_uring_params* params) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, params));
}

inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return static_cast<int>(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}
#endif

}  // namespace detail
}  // namespace onion_gguf
