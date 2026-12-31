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

#if !ONION_GGUF_HAVE_LIBURING

struct IoUringReader::RingImpl {
    UniqueFd ring_fd;
    MmapRegion sq_ring_mmap;
    MmapRegion cq_ring_mmap;
    MmapRegion sqes_mmap;

    unsigned* sq_head = nullptr;
    unsigned* sq_tail = nullptr;
    unsigned* sq_ring_mask = nullptr;
    unsigned* sq_ring_entries = nullptr;
    unsigned* sq_flags = nullptr;
    unsigned* sq_array = nullptr;
    io_uring_sqe* sqes = nullptr;

    unsigned* cq_head = nullptr;
    unsigned* cq_tail = nullptr;
    unsigned* cq_ring_mask = nullptr;
    io_uring_cqe* cqes = nullptr;

    unsigned depth = 0;

    explicit RingImpl(unsigned queue_depth) : depth(queue_depth) {
        io_uring_params params{};
        const int fd = sys_io_uring_setup(queue_depth, &params);
        if (fd < 0) {
            if (errno == ENOSYS || errno == EPERM) {
                throw IoUringUnavailable(std::string("io_uring_setup unavailable: ") + std::strerror(errno));
            }
            throw std::runtime_error(std::string("io_uring_setup failed: ") + std::strerror(errno));
        }
        ring_fd.reset(fd);

        const size_t sq_ring_sz = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        const size_t cq_ring_sz = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        const size_t map_sz = single_mmap ? std::max(sq_ring_sz, cq_ring_sz) : sq_ring_sz;

        void* sq_ptr = ::mmap(nullptr, map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                              ring_fd.get(), IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap SQ ring failed: ") + std::strerror(errno));
        }
        sq_ring_mmap = MmapRegion(sq_ptr, map_sz);

        void* cq_ptr = sq_ptr;
        if (!single_mmap) {
            cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            ring_fd.get(), IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                throw std::runtime_error(std::string("mmap CQ ring failed: ") + std::strerror(errno));
            }
            cq_ring_mmap = MmapRegion(cq_ptr, cq_ring_sz);
        }

        const size_t sqes_sz = params.sq_entries * sizeof(io_uring_sqe);
        void* sqes_ptr = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                                ring_fd.get(), IORING_OFF_SQES);
        if (sqes_ptr == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap SQEs failed: ") + std::strerror(errno));
        }
        sqes_mmap = MmapRegion(sqes_ptr, sqes_sz);
        sqes = static_cast<io_uring_sqe*>(sqes_ptr);

        auto* sq_base = static_cast<uint8_t*>(sq_ptr);
        sq_head         = reinterpret_cast<unsigned*>(sq_base + params.sq_off.head);
        sq_tail         = reinterpret_cast<unsigned*>(sq_base + params.sq_off.tail);
        sq_ring_mask    = reinterpret_cast<unsigned*>(sq_base + params.sq_off.ring_mask);
        sq_ring_entries = reinterpret_cast<unsigned*>(sq_base + params.sq_off.ring_entries);
        sq_flags        = reinterpret_cast<unsigned*>(sq_base + params.sq_off.flags);
        sq_array        = reinterpret_cast<unsigned*>(sq_base + params.sq_off.array);

        auto* cq_base = static_cast<uint8_t*>(cq_ptr);
        cq_head      = reinterpret_cast<unsigned*>(cq_base + params.cq_off.head);
        cq_tail      = reinterpret_cast<unsigned*>(cq_base + params.cq_off.tail);
        cq_ring_mask = reinterpret_cast<unsigned*>(cq_base + params.cq_off.ring_mask);
        cqes         = reinterpret_cast<io_uring_cqe*>(cq_base + params.cq_off.cqes);
    }

    void submit_and_wait_n(unsigned count) {
        while (true) {
            const int ret = sys_io_uring_enter(ring_fd.get(), count, count, IORING_ENTER_GETEVENTS);
            if (ret < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(std::string("io_uring_enter failed: ") + std::strerror(errno));
            }
            break;
        }
    }

    void reap_n(unsigned count) {
        unsigned reaped = 0;
        while (reaped < count) {
            unsigned head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            if (head == tail) {
                submit_and_wait_n(0);
                continue;
            }
            while (head != tail && reaped < count) {
                const io_uring_cqe& cqe = cqes[head & *cq_ring_mask];
                const int32_t res = cqe.res;
                ++head;
                ++reaped;
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
                if (res < 0) {
                    throw std::runtime_error(std::string("io_uring CQE error: ") + std::strerror(-res));
                }
            }
        }
    }

    template <typename Fn>
    void submit_reads(Fn&& fd_fn, std::span<const ReadRequest> reqs) {
        const unsigned ring_cap = *sq_ring_entries;
        size_t idx = 0;
        while (idx < reqs.size()) {
            const unsigned batch = static_cast<unsigned>(std::min<size_t>(reqs.size() - idx, ring_cap));
            unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
            for (unsigned i = 0; i < batch; ++i) {
                const auto& r = reqs[idx + i];
                const unsigned slot = tail & *sq_ring_mask;
                io_uring_sqe& sqe = sqes[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_READ;
                sqe.fd        = fd_fn(r.shard_idx);
                sqe.off       = r.aligned_offset;
                sqe.addr      = reinterpret_cast<uint64_t>(r.aligned_dst);
                sqe.len       = static_cast<unsigned>(r.aligned_len);
                sqe.user_data = static_cast<uint64_t>(idx + i);
                sq_array[slot] = slot;
                ++tail;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            submit_and_wait_n(batch);
            reap_n(batch);
            idx += batch;
        }
    }

    template <typename Fn>
    void submit_readv_batch(Fn&& fd_fn, std::span<const ReadvRequest> reqs) {
        const unsigned ring_cap = *sq_ring_entries;
        size_t idx = 0;
        while (idx < reqs.size()) {
            const unsigned batch = static_cast<unsigned>(std::min<size_t>(reqs.size() - idx, ring_cap));
            unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
            for (unsigned i = 0; i < batch; ++i) {
                const auto& r = reqs[idx + i];
                const unsigned slot = tail & *sq_ring_mask;
                io_uring_sqe& sqe = sqes[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_READV;
                sqe.fd        = fd_fn(r.shard_idx);
                sqe.off       = r.aligned_offset;
                sqe.addr      = reinterpret_cast<uint64_t>(r.iovs.data());
                sqe.len       = static_cast<unsigned>(r.iovs.size());
                sqe.user_data = static_cast<uint64_t>(idx + i);
                sq_array[slot] = slot;
                ++tail;
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            submit_and_wait_n(batch);
            reap_n(batch);
            idx += batch;
        }
    }

    void submit_readv(int fd, uint64_t offset, std::span<const iovec> iovs) {
        unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const unsigned slot = tail & *sq_ring_mask;
        io_uring_sqe& sqe = sqes[slot];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode    = IORING_OP_READV;
        sqe.fd        = fd;
        sqe.off       = offset;
        sqe.addr      = reinterpret_cast<uint64_t>(iovs.data());
        sqe.len       = static_cast<unsigned>(iovs.size());
        sqe.user_data = 0;
        sq_array[slot] = slot;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        submit_and_wait_n(1);
        reap_n(1);
    }

    void submit_madvise_batch(std::span<const MadviseRegion> regions) noexcept {
        const unsigned ring_cap = *sq_ring_entries;
        size_t idx = 0;
        while (idx < regions.size()) {
            const unsigned chunk = static_cast<unsigned>(std::min<size_t>(regions.size() - idx, ring_cap));
            unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
            unsigned queued = 0;
            for (unsigned i = 0; i < chunk; ++i) {
                const auto& r = regions[idx + i];
                if (!r.addr || r.len == 0) continue;
                const unsigned slot = tail & *sq_ring_mask;
                io_uring_sqe& sqe = sqes[slot];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode         = IORING_OP_MADVISE;
                sqe.fd             = -1;
                sqe.addr           = reinterpret_cast<uint64_t>(r.addr);
                sqe.len            = static_cast<unsigned>(r.len);
                sqe.fadvise_advice = MADV_WILLNEED;
                sqe.user_data      = static_cast<uint64_t>(idx + i);
                sq_array[slot]     = slot;
                ++tail;
                ++queued;
            }
            if (queued > 0) {
                __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                int ret = 0;
                do {
                    ret = sys_io_uring_enter(ring_fd.get(), queued, queued, IORING_ENTER_GETEVENTS);
                } while (ret < 0 && errno == EINTR);
                if (ret < 0) {
                    for (unsigned i = 0; i < chunk; ++i) {
                        const auto& r = regions[idx + i];
                        if (r.addr && r.len > 0) {
                            (void)::madvise(r.addr, r.len, MADV_WILLNEED);
                        }
                    }
                    idx += chunk;
                    continue;
                }
                unsigned reaped = 0;
                while (reaped < queued) {
                    unsigned head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
                    const unsigned ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                    if (head == ctail) {
                        sys_io_uring_enter(ring_fd.get(), 0, 1, IORING_ENTER_GETEVENTS);
                        continue;
                    }
                    while (head != ctail && reaped < queued) {
                        const io_uring_cqe& cqe = cqes[head & *cq_ring_mask];
                        const int32_t res = cqe.res;
                        const uint64_t ud = cqe.user_data;
                        ++head;
                        ++reaped;
                        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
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
