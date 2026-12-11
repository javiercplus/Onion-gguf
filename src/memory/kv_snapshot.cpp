#include "onion_gguf/memory/kv_cache.hpp"
#include "onion_gguf/memory/io_uring_reader.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace onion_gguf {

namespace {

void pread_all(int fd, void* dst, size_t len, uint64_t offset) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, out + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("KvCache pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("KvCache pread: unexpected EOF");
        }
        done += static_cast<size_t>(n);
    }
}

void pwrite_all(int fd, const void* src, size_t len, uint64_t offset) {
    const uint8_t* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, in + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("KvCache pwrite failed: ") + std::strerror(errno));
        }
        done += static_cast<size_t>(n);
    }
}

}  // namespace
namespace {

constexpr char kKvSnapMagic[8] = {'O', 'G', 'K', 'V', 'S', 'N', '0', '1'};
constexpr uint32_t kKvSnapVersion = 1;

uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string snapshot_file_path(const std::string& dir, std::string_view model_key) {
    const uint64_t mh = fnv1a_64(model_key.data(), model_key.size());
    char hex[32];
    std::snprintf(hex, sizeof(hex), "pinned_%016llx.kvsnap", static_cast<unsigned long long>(mh));
    std::filesystem::path p(dir);
    p /= hex;
    return p.string();
}

}  // namespace

uint64_t compute_kv_snapshot_hash(std::span<const int32_t> tokens,
                                  std::string_view model_key) noexcept {
    uint64_t h = fnv1a_64(model_key.data(), model_key.size());
    if (!tokens.empty()) {
        h = fnv1a_64(tokens.data(), tokens.size() * sizeof(int32_t), h);
    }
    return h;
}

double probe_storage_read_mbps(const std::string& dir, size_t min_free_bytes) {
    if (dir.empty()) {
        return 0.0;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return 0.0;
    }
    const auto sp = std::filesystem::space(dir, ec);
    if (ec || sp.available < min_free_bytes) {
        return 0.0;
    }

    constexpr size_t kProbeBytes = 4ULL * 1024ULL * 1024ULL;
    const std::string probe_path =
        (std::filesystem::path(dir) / (".onion_probe_" + std::to_string(::getpid()) + ".bin")).string();

    struct UnlinkGuard {
        std::string path;
        ~UnlinkGuard() {
            if (!path.empty()) {
                ::unlink(path.c_str());
            }
        }
    } unlink_guard{probe_path};

    try {
        AlignedHostBuffer buf(kProbeBytes, false);
        std::memset(buf.data(), 0x5A, kProbeBytes);
        {
            UniqueFd wfd(::open(probe_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
            if (!wfd) {
                return 0.0;
            }
            pwrite_all(wfd.get(), buf.data(), kProbeBytes, 0);
        }

        // Prefer O_DIRECT read so we measure real storage speed rather than OS page cache;
        // tmpfs (/dev/shm) returns EINVAL on O_DIRECT and falls back to buffered pread (GB/s).
        UniqueFd rfd(::open(probe_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC));
        if (!rfd) {
            rfd.reset(::open(probe_path.c_str(), O_RDONLY | O_CLOEXEC));
        }
        if (!rfd) {
            return 0.0;
        }

        const auto t0 = std::chrono::steady_clock::now();
        pread_all(rfd.get(), buf.data(), kProbeBytes, 0);
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
        const double mb = static_cast<double>(kProbeBytes) / (1024.0 * 1024.0);
        return mb / sec;
    } catch (...) {
        return 0.0;
    }
}

bool save_kv_snapshot_file(const std::string& dir,
                           const KvSnapshot& snap,
                           std::string_view model_key,
                           std::string* out_path) {
    if (dir.empty() || snap.tokens.empty() || snap.k_data.size() != snap.v_data.size()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return false;
    }

    const std::string final_path = snapshot_file_path(dir, model_key);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid());

    const uint32_t n_layers = static_cast<uint32_t>(snap.k_data.size());
    const uint32_t n_tokens = static_cast<uint32_t>(snap.tokens.size());
    const uint64_t prefix_hash = compute_kv_snapshot_hash(snap.tokens, model_key);
    const uint64_t recurrent_bytes = static_cast<uint64_t>(snap.recurrent_data.size());

    const size_t fixed_hdr_bytes = 8 + sizeof(uint32_t) * 3 + sizeof(uint64_t) * 2;
    const size_t tokens_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
    const size_t sizes_bytes = static_cast<size_t>(n_layers) * sizeof(uint64_t) * 2;
    const size_t header_aligned = align_up_size(fixed_hdr_bytes + tokens_bytes + sizes_bytes, kDirectIoBlockSize);

    size_t payload_bytes = recurrent_bytes;
    for (size_t l = 0; l < n_layers; ++l) {
        payload_bytes += snap.k_data[l].size() + snap.v_data[l].size();
    }
    const size_t total_aligned = header_aligned + align_up_size(payload_bytes, kDirectIoBlockSize);

    try {
        AlignedHostBuffer out_buf(total_aligned, false);
        std::memset(out_buf.data(), 0, total_aligned);

        uint8_t* p = out_buf.data();
        std::memcpy(p, kKvSnapMagic, 8);
        p += 8;
        auto write_u32 = [&](uint32_t v) {
            std::memcpy(p, &v, sizeof(v));
            p += sizeof(v);
        };
        auto write_u64 = [&](uint64_t v) {
            std::memcpy(p, &v, sizeof(v));
            p += sizeof(v);
        };
        write_u32(kKvSnapVersion);
        write_u32(n_layers);
        write_u32(n_tokens);
        write_u64(prefix_hash);
        write_u64(recurrent_bytes);

        std::memcpy(p, snap.tokens.data(), tokens_bytes);
        p += tokens_bytes;
        for (size_t l = 0; l < n_layers; ++l) {
            write_u64(static_cast<uint64_t>(snap.k_data[l].size()));
        }
        for (size_t l = 0; l < n_layers; ++l) {
            write_u64(static_cast<uint64_t>(snap.v_data[l].size()));
        }

        uint8_t* dst = out_buf.data() + header_aligned;
        for (size_t l = 0; l < n_layers; ++l) {
            if (!snap.k_data[l].empty()) {
                std::memcpy(dst, snap.k_data[l].data(), snap.k_data[l].size());
                dst += snap.k_data[l].size();
            }
            if (!snap.v_data[l].empty()) {
                std::memcpy(dst, snap.v_data[l].data(), snap.v_data[l].size());
                dst += snap.v_data[l].size();
            }
        }
        if (!snap.recurrent_data.empty()) {
            std::memcpy(dst, snap.recurrent_data.data(), snap.recurrent_data.size());
        }

        {
            UniqueFd fd(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
            if (!fd) {
                return false;
            }
            pwrite_all(fd.get(), out_buf.data(), total_aligned, 0);
        }
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }
        if (out_path) {
            *out_path = final_path;
        }
        return true;
    } catch (...) {
        ::unlink(tmp_path.c_str());
        return false;
    }
}

bool load_kv_snapshot_file(const std::string& dir,
                           std::string_view model_key,
                           KvSnapshot& out_snap) {
    if (dir.empty()) {
        return false;
    }
    const std::string path = snapshot_file_path(dir, model_key);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        return false;
    }
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < kDirectIoBlockSize || (fsize % kDirectIoBlockSize) != 0) {
        return false;
    }

    try {
        IoUringReader reader(path, 8);
        AlignedHostBuffer file_buf(static_cast<size_t>(fsize), false);
        const ReadRequest req{0, file_buf.data(), static_cast<size_t>(fsize)};
        reader.read_batch(std::span<const ReadRequest>(&req, 1));

        const uint8_t* p = file_buf.data();
        if (std::memcmp(p, kKvSnapMagic, 8) != 0) {
            return false;
        }
        p += 8;
        auto read_u32 = [&]() -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            p += sizeof(v);
            return v;
        };
        auto read_u64 = [&]() -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            p += sizeof(v);
            return v;
        };

        const uint32_t version = read_u32();
        const uint32_t n_layers = read_u32();
        const uint32_t n_tokens = read_u32();
        const uint64_t prefix_hash = read_u64();
        const uint64_t recurrent_bytes = read_u64();

        if (version != kKvSnapVersion || n_tokens == 0) {
            return false;
        }

        const size_t fixed_hdr_bytes = 8 + sizeof(uint32_t) * 3 + sizeof(uint64_t) * 2;
        const size_t tokens_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
        const size_t sizes_bytes = static_cast<size_t>(n_layers) * sizeof(uint64_t) * 2;
        if (fixed_hdr_bytes + tokens_bytes + sizes_bytes > fsize) {
            return false;
        }
        const size_t header_aligned = align_up_size(fixed_hdr_bytes + tokens_bytes + sizes_bytes, kDirectIoBlockSize);

        KvSnapshot snap;
        snap.tokens.resize(n_tokens);
        std::memcpy(snap.tokens.data(), p, tokens_bytes);
        p += tokens_bytes;

        if (compute_kv_snapshot_hash(snap.tokens, model_key) != prefix_hash) {
            return false;
        }

        std::vector<size_t> k_sizes(n_layers);
        std::vector<size_t> v_sizes(n_layers);
        size_t payload_bytes = static_cast<size_t>(recurrent_bytes);
        for (size_t l = 0; l < n_layers; ++l) {
            k_sizes[l] = static_cast<size_t>(read_u64());
            payload_bytes += k_sizes[l];
        }
        for (size_t l = 0; l < n_layers; ++l) {
            v_sizes[l] = static_cast<size_t>(read_u64());
            payload_bytes += v_sizes[l];
        }

        if (header_aligned + payload_bytes > fsize) {
            return false;
        }

        const uint8_t* src = file_buf.data() + header_aligned;
        snap.k_data.resize(n_layers);
        snap.v_data.resize(n_layers);
        for (size_t l = 0; l < n_layers; ++l) {
            if (k_sizes[l] > 0) {
                snap.k_data[l].resize(k_sizes[l]);
                std::memcpy(snap.k_data[l].data(), src, k_sizes[l]);
                src += k_sizes[l];
            }
            if (v_sizes[l] > 0) {
                snap.v_data[l].resize(v_sizes[l]);
                std::memcpy(snap.v_data[l].data(), src, v_sizes[l]);
                src += v_sizes[l];
            }
        }
        if (recurrent_bytes > 0) {
            snap.recurrent_data.resize(static_cast<size_t>(recurrent_bytes));
            std::memcpy(snap.recurrent_data.data(), src, static_cast<size_t>(recurrent_bytes));
        }

        out_snap = std::move(snap);
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace onion_gguf
