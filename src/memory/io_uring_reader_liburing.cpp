#include "io_uring_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

namespace onion_gguf {

using namespace detail;

#if ONION_GGUF_HAVE_LIBURING

struct IoUringReader::RingImpl {
    io_uring ring{};
    bool initialized = false;

    explicit RingImpl(unsigned depth) {
        const int rc = ::io_uring_queue_init(depth, &ring, 0);
        if (rc < 0) {
            if (-rc == ENOSYS || -rc == EPERM) {
                throw IoUringUnavailable(std::string("io_uring unavailable: ") + std::strerror(-rc));
            }
            throw std::runtime_error(std::string("io_uring_queue_init failed: ") + std::strerror(-rc));
        }
        initialized = true;
    }

    ~RingImpl() {
        if (initialized) {
            ::io_uring_queue_exit(&ring);
            initialized = false;
        }
    }

    template <typename Fn>
    void submit_reads(Fn&& fd_fn, std::span<const ReadRequest> reqs) {
        size_t idx = 0;
        while (idx < reqs.size()) {
            const size_t chunk = std::min<size_t>(reqs.size() - idx, ring.sq.ring_entries);
            for (size_t i = 0; i < chunk; ++i) {
                const auto& r = reqs[idx + i];
                io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
                if (!sqe) {
                    throw std::runtime_error("io_uring_get_sqe returned null");
                }
                ::io_uring_prep_read(sqe, fd_fn(r.shard_idx), r.aligned_dst, static_cast<unsigned>(r.aligned_len), r.aligned_offset);
                sqe->user_data = static_cast<uint64_t>(idx + i);
            }

            const int submitted = ::io_uring_submit_and_wait(&ring, static_cast<unsigned>(chunk));
            if (submitted < 0) {
                throw std::runtime_error(std::string("io_uring_submit_and_wait failed: ") + std::strerror(-submitted));
            }

            for (size_t i = 0; i < chunk; ++i) {
                io_uring_cqe* cqe = nullptr;
                const int wc = ::io_uring_wait_cqe(&ring, &cqe);
                if (wc < 0) {
                    throw std::runtime_error(std::string("io_uring_wait_cqe failed: ") + std::strerror(-wc));
                }
                const int32_t res = cqe->res;
                ::io_uring_cqe_seen(&ring, cqe);
                if (res < 0) {
                    throw std::runtime_error(std::string("io_uring read error: ") + std::strerror(-res));
                }
            }
            idx += chunk;
        }
    }

    template <typename Fn>
    void submit_readv_batch(Fn&& fd_fn, std::span<const ReadvRequest> reqs) {
        size_t idx = 0;
        while (idx < reqs.size()) {
            const size_t chunk = std::min<size_t>(reqs.size() - idx, ring.sq.ring_entries);
            for (size_t i = 0; i < chunk; ++i) {
                const auto& r = reqs[idx + i];
                io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
                if (!sqe) {
                    throw std::runtime_error("io_uring_get_sqe returned null for readv_batch");
                }
                ::io_uring_prep_readv(sqe, fd_fn(r.shard_idx), r.iovs.data(), static_cast<unsigned>(r.iovs.size()), r.aligned_offset);
                sqe->user_data = static_cast<uint64_t>(idx + i);
            }
            const int submitted = ::io_uring_submit_and_wait(&ring, static_cast<unsigned>(chunk));
            if (submitted < 0) {
                throw std::runtime_error(std::string("io_uring_submit_and_wait(readv_batch) failed: ") +
                                         std::strerror(-submitted));
            }
            for (size_t i = 0; i < chunk; ++i) {
                io_uring_cqe* cqe = nullptr;
                const int wc = ::io_uring_wait_cqe(&ring, &cqe);
                if (wc < 0) {
                    throw std::runtime_error(std::string("io_uring_wait_cqe(readv_batch) failed: ") +
                                             std::strerror(-wc));
                }
                const int32_t res = cqe->res;
                ::io_uring_cqe_seen(&ring, cqe);
                if (res < 0) {
                    throw std::runtime_error(std::string("io_uring readv_batch error: ") + std::strerror(-res));
                }
            }
            idx += chunk;
        }
    }

    void submit_readv(int fd, uint64_t offset, std::span<const iovec> iovs) {
        io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
        if (!sqe) {
            throw std::runtime_error("io_uring_get_sqe returned null for readv");
        }
        ::io_uring_prep_readv(sqe, fd, iovs.data(), static_cast<unsigned>(iovs.size()), offset);
        const int submitted = ::io_uring_submit_and_wait(&ring, 1);
        if (submitted < 0) {
            throw std::runtime_error(std::string("io_uring_submit_and_wait(readv) failed: ") + std::strerror(-submitted));
        }
        io_uring_cqe* cqe = nullptr;
        const int wc = ::io_uring_wait_cqe(&ring, &cqe);
        if (wc < 0) {
            throw std::runtime_error(std::string("io_uring_wait_cqe(readv) failed: ") + std::strerror(-wc));
        }
        const int32_t res = cqe->res;
        ::io_uring_cqe_seen(&ring, cqe);
        if (res < 0) {
            throw std::runtime_error(std::string("io_uring readv error: ") + std::strerror(-res));
        }
    }

    void submit_madvise_batch(std::span<const MadviseRegion> regions) noexcept {
        size_t idx = 0;
        while (idx < regions.size()) {
            const size_t chunk = std::min<size_t>(regions.size() - idx, ring.sq.ring_entries);
            unsigned queued = 0;
            for (size_t i = 0; i < chunk; ++i) {
                const auto& r = regions[idx + i];
                if (!r.addr || r.len == 0) continue;
                io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
                if (!sqe) break;
                ::io_uring_prep_madvise(sqe, r.addr, static_cast<off_t>(r.len), MADV_WILLNEED);
                sqe->user_data = static_cast<uint64_t>(idx + i);
                ++queued;
            }
            if (queued > 0) {
                const int submitted = ::io_uring_submit_and_wait(&ring, queued);
                if (submitted < 0) {
                    for (size_t i = 0; i < chunk; ++i) {
                        const auto& r = regions[idx + i];
                        if (r.addr && r.len > 0) {
                            (void)::madvise(r.addr, r.len, MADV_WILLNEED);
                        }
                    }
                    idx += chunk;
                    continue;
                }
                for (unsigned i = 0; i < queued; ++i) {
                    io_uring_cqe* cqe = nullptr;
                    if (::io_uring_wait_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
                        const int32_t res = cqe->res;
                        const uint64_t ud = cqe->user_data;
                        ::io_uring_cqe_seen(&ring, cqe);
                        if (res < 0 && ud < regions.size()) {
                            const auto& r = regions[static_cast<size_t>(ud)];
                            if (r.addr && r.len > 0) {
                                (void)::madvise(r.addr, r.len, MADV_WILLNEED);
                            }
                        }
                    }
                }
            }
            idx += chunk;
        }
    }
};
IoUringReader::IoUringReader(const std::string& file_path, unsigned queue_depth)
    : queue_depth_(queue_depth) {
    int fd = ::open(file_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) {
        o_direct_active_ = true;
    } else if (errno == EINVAL) {
        // Fallback for filesystems that do not support O_DIRECT (e.g. tmpfs)
        fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
        o_direct_active_ = false;
    }
    if (fd < 0) {
        throw std::runtime_error("IoUringReader: failed to open " + file_path + ": " + std::strerror(errno));
    }
    fd_.reset(fd);
    struct stat st{};
    if (::fstat(fd_.get(), &st) != 0) {
        throw std::runtime_error("IoUringReader: fstat failed: " + std::string(std::strerror(errno)));
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    try {
        ring_ = std::make_unique<RingImpl>(queue_depth_);
        io_uring_active_ = true;
    } catch (const IoUringUnavailable&) {
        ring_.reset();
        io_uring_active_ = false;
    }
}

IoUringReader::IoUringReader(std::span<const std::string> shard_paths, unsigned queue_depth)
    : IoUringReader(shard_paths.empty() ? std::string{} : shard_paths[0], queue_depth) {
    for (size_t i = 1; i < shard_paths.size(); ++i) {
        const int flags = o_direct_active_ ? (O_RDONLY | O_DIRECT) : O_RDONLY;
        int sfd = ::open(shard_paths[i].c_str(), flags);
        if (sfd < 0 && o_direct_active_) {
            sfd = ::open(shard_paths[i].c_str(), O_RDONLY);
        }
        if (sfd < 0) {
            throw std::system_error(errno, std::generic_category(), "open shard failed: " + shard_paths[i]);
        }
        extra_fds_.emplace_back(sfd);
    }
}

IoUringReader::~IoUringReader() = default;
IoUringReader::IoUringReader(IoUringReader&&) noexcept = default;
IoUringReader& IoUringReader::operator=(IoUringReader&&) noexcept = default;

void IoUringReader::read_batch(std::span<const ReadRequest> requests) {
    std::vector<ReadRequest> non_empty;
    non_empty.reserve(requests.size());
    for (const auto& req : requests) {
        validate_request(req);
        if (req.aligned_len > 0) {
            non_empty.push_back(req);
        }
    }
    if (non_empty.empty()) {
        return;
    }
    if (ring_) {
        ring_->submit_reads([this](uint32_t s) { return fd_for_shard(s); }, non_empty);
    } else {
        for (const auto& r : non_empty) {
            pread_exact(fd_for_shard(r.shard_idx), r.aligned_dst, r.aligned_len, r.aligned_offset,
                        r.shard_idx == 0 ? file_size_ : 0);
        }
    }
}

void IoUringReader::readv_scatter(uint64_t aligned_offset, std::span<const iovec> iovs) {
    if ((aligned_offset % kDirectIoBlockSize) != 0) {
        throw std::invalid_argument("IoUringReader::readv_scatter: offset not 4096-byte aligned");
    }
    if (iovs.empty()) {
        return;
    }
    if (ring_) {
        ring_->submit_readv(fd_.get(), aligned_offset, iovs);
    } else {
        preadv_exact(fd_.get(), iovs, aligned_offset, file_size_);
    }
}

void IoUringReader::readv_batch(std::span<const ReadvRequest> requests) {
    std::vector<ReadvRequest> non_empty;
    non_empty.reserve(requests.size());
    for (const auto& req : requests) {
        validate_readv_request(req);
        if (!req.iovs.empty()) {
            non_empty.push_back(req);
        }
    }
    if (non_empty.empty()) {
        return;
    }
    if (ring_) {
        ring_->submit_readv_batch([this](uint32_t s) { return fd_for_shard(s); }, non_empty);
    } else {
        for (const auto& req : non_empty) {
            preadv_exact(fd_for_shard(req.shard_idx), req.iovs, req.aligned_offset,
                         req.shard_idx == 0 ? file_size_ : 0);
        }
    }
}

struct IoUringMadviseQueue::Impl {
    IoUringReader::RingImpl ring;
    explicit Impl(unsigned depth) : ring(depth) {}
};

IoUringMadviseQueue::IoUringMadviseQueue(unsigned queue_depth) {
    try {
        impl_ = std::make_unique<Impl>(std::max(1u, queue_depth));
        io_uring_active_ = true;
    } catch (...) {
        impl_.reset();
        io_uring_active_ = false;
    }
}

IoUringMadviseQueue::~IoUringMadviseQueue() = default;
IoUringMadviseQueue::IoUringMadviseQueue(IoUringMadviseQueue&&) noexcept = default;
IoUringMadviseQueue& IoUringMadviseQueue::operator=(IoUringMadviseQueue&&) noexcept = default;

void IoUringMadviseQueue::advise_willneed_batch(std::span<const MadviseRegion> regions) noexcept {
    if (regions.empty()) {
        return;
    }
    if (impl_) {
        impl_->ring.submit_madvise_batch(regions);
    } else {
        for (const auto& r : regions) {
            if (r.addr && r.len > 0) {
                (void)::madvise(r.addr, r.len, MADV_WILLNEED);
            }
        }
    }
}

#endif

}  // namespace onion_gguf
