#include "onion_gguf/vision/image_preprocess.hpp"

#include "onion_gguf/core/raii.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace onion_gguf {

namespace {

constexpr std::array<int8_t, 256> make_b64_table() noexcept {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('/')] = 63;
    return t;
}

constexpr auto kB64Table = make_b64_table();

int round_to_factor(double value, int factor) {
    return std::max(factor, static_cast<int>(std::llround(value / factor)) * factor);
}

int floor_to_factor(double value, int factor) {
    return std::max(factor, static_cast<int>(std::floor(value / factor)) * factor);
}

int ceil_to_factor(double value, int factor) {
    return std::max(factor, static_cast<int>(std::ceil(value / factor)) * factor);
}

}  // namespace

std::vector<uint8_t> decode_base64(std::string_view input) {
    if (input.starts_with("data:")) {
        const size_t marker = input.find(";base64,");
        if (marker == std::string_view::npos) {
            throw std::runtime_error("decode_base64: data URI missing ';base64,'");
        }
        input.remove_prefix(marker + 8);
    }

    std::vector<uint8_t> out;
    out.reserve((input.size() / 4) * 3 + 3);

    uint32_t buf = 0;
    int bits = 0;
    bool seen_pad = false;

    for (unsigned char c : input) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        }
        if (c == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) {
            throw std::runtime_error("decode_base64: unexpected character after padding");
        }
        const int8_t val = kB64Table[c];
        if (val < 0) {
            throw std::runtime_error("decode_base64: invalid base64 character");
        }
        buf = (buf << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFU));
        }
    }

    return out;
}

DecodedImage decode_image_bytes(std::span<const uint8_t> bytes) {
    if (bytes.empty() || bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("decode_image_bytes: empty or oversized buffer");
    }

    int w = 0;
    int h = 0;
    int comp = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> raw(
        stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3),
        &stbi_image_free);
    if (!raw || w <= 0 || h <= 0) {
        throw std::runtime_error(std::string("decode_image_bytes: failed: ") +
                                 (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    }

    DecodedImage img;
    img.width = w;
    img.height = h;
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
    img.rgb.resize(nbytes);
    std::memcpy(img.rgb.data(), raw.get(), nbytes);
    return img;
}

DecodedImage decode_image_file(const std::string& path) {
    UniqueFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (!fd) {
        throw std::runtime_error("decode_image_file: failed to open " + path);
    }
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0 || st.st_size <= 0) {
        throw std::runtime_error("decode_image_file: fstat failed or empty file: " + path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
    size_t off = 0;
    while (off < buf.size()) {
        const ssize_t n = ::read(fd.get(), buf.data() + off, buf.size() - off);
        if (n <= 0) {
            throw std::runtime_error("decode_image_file: read failed for " + path);
        }
        off += static_cast<size_t>(n);
    }
    return decode_image_bytes(buf);
}

std::pair<int, int> compute_qwen_vl_smart_resize(
    int height,
    int width,
    int factor,
    int min_pixels,
    int max_pixels) {
    if (height <= 0 || width <= 0 || factor <= 0) {
        throw std::invalid_argument("compute_qwen_vl_smart_resize: invalid dimensions");
    }

    int h_bar = round_to_factor(static_cast<double>(height), factor);
    int w_bar = round_to_factor(static_cast<double>(width), factor);

    const int64_t pixels = static_cast<int64_t>(h_bar) * w_bar;
    if (pixels > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h_bar = floor_to_factor(static_cast<double>(height) / beta, factor);
        w_bar = floor_to_factor(static_cast<double>(width) / beta, factor);
    } else if (pixels < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h_bar = ceil_to_factor(static_cast<double>(height) * beta, factor);
        w_bar = ceil_to_factor(static_cast<double>(width) * beta, factor);
    }
    return {h_bar, w_bar};
}

PreprocessedImage preprocess_qwen_vl_image(
    const DecodedImage& img,
    const VisionHyperparams& hp,
    int min_pixels,
    int max_pixels) {
    if (img.width <= 0 || img.height <= 0 ||
        img.rgb.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 3ULL) {
        throw std::invalid_argument("preprocess_qwen_vl_image: invalid DecodedImage");
    }

    const int patch_size = std::max(1, hp.patch_size);
    const int merge_size = std::max(1, hp.spatial_merge_size);
    const int factor = patch_size * merge_size;

    const auto [dst_h, dst_w] = compute_qwen_vl_smart_resize(img.height, img.width, factor, min_pixels, max_pixels);

    PreprocessedImage out;
    out.grid_t = 1;
    out.grid_h = dst_h / patch_size;
    out.grid_w = dst_w / patch_size;
    out.resized_h = dst_h;
    out.resized_w = dst_w;
    out.patch_size = patch_size;
    out.spatial_merge_size = merge_size;

    const size_t plane = static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w);
    out.chw_data.resize(3ULL * plane);

    const float scale_y = static_cast<float>(img.height) / static_cast<float>(dst_h);
    const float scale_x = static_cast<float>(img.width) / static_cast<float>(dst_w);

    for (int y = 0; y < dst_h; ++y) {
        const float sy = std::clamp((static_cast<float>(y) + 0.5f) * scale_y - 0.5f,
                                    0.0f, static_cast<float>(img.height - 1));
        const int y0 = static_cast<int>(std::floor(sy));
        const int y1 = std::min(y0 + 1, img.height - 1);
        const float wy = sy - static_cast<float>(y0);

        for (int x = 0; x < dst_w; ++x) {
            const float sx = std::clamp((static_cast<float>(x) + 0.5f) * scale_x - 0.5f,
                                        0.0f, static_cast<float>(img.width - 1));
            const int x0 = static_cast<int>(std::floor(sx));
            const int x1 = std::min(x0 + 1, img.width - 1);
            const float wx = sx - static_cast<float>(x0);

            const size_t i00 = (static_cast<size_t>(y0) * img.width + x0) * 3ULL;
            const size_t i01 = (static_cast<size_t>(y0) * img.width + x1) * 3ULL;
            const size_t i10 = (static_cast<size_t>(y1) * img.width + x0) * 3ULL;
            const size_t i11 = (static_cast<size_t>(y1) * img.width + x1) * 3ULL;
            const size_t dst_idx = static_cast<size_t>(y) * dst_w + x;

            for (int c = 0; c < 3; ++c) {
                const float v00 = static_cast<float>(img.rgb[i00 + c]);
                const float v01 = static_cast<float>(img.rgb[i01 + c]);
                const float v10 = static_cast<float>(img.rgb[i10 + c]);
                const float v11 = static_cast<float>(img.rgb[i11 + c]);
                const float top = v00 + (v01 - v00) * wx;
                const float bot = v10 + (v11 - v10) * wx;
                const float val = (top + (bot - top) * wy) / 255.0f;
                out.chw_data[static_cast<size_t>(c) * plane + dst_idx] =
                    (val - hp.image_mean[c]) / hp.image_std[c];
            }
        }
    }

    return out;
}

uint64_t hash_image_bytes(std::span<const uint8_t> bytes) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : bytes) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
}

}  // namespace onion_gguf
