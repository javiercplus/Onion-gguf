#pragma once

#include "onion_gguf/vision/mmproj_loader.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onion_gguf {

struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // tightly packed RGB (width * height * 3)
};

struct PreprocessedImage {
    int grid_t = 1;
    int grid_h = 0;
    int grid_w = 0;
    int resized_h = 0;
    int resized_w = 0;
    int patch_size = 14;
    int spatial_merge_size = 2;
    std::vector<float> chw_data;  // [3, resized_h, resized_w]

    [[nodiscard]] int num_patches() const noexcept {
        return grid_t * grid_h * grid_w;
    }

    [[nodiscard]] int num_merged_tokens() const noexcept {
        const int m = spatial_merge_size > 0 ? spatial_merge_size : 1;
        return grid_t * (grid_h / m) * (grid_w / m);
    }
};

[[nodiscard]] std::vector<uint8_t> decode_base64(std::string_view input);

[[nodiscard]] DecodedImage decode_image_bytes(std::span<const uint8_t> bytes);

[[nodiscard]] DecodedImage decode_image_file(const std::string& path);

[[nodiscard]] std::pair<int, int> compute_qwen_vl_smart_resize(
    int height,
    int width,
    int factor = 28,
    int min_pixels = 56 * 56,
    int max_pixels = 1280 * 28 * 28);

[[nodiscard]] PreprocessedImage preprocess_qwen_vl_image(
    const DecodedImage& img,
    const VisionHyperparams& hp,
    int min_pixels = 56 * 56,
    int max_pixels = 1280 * 28 * 28);

[[nodiscard]] uint64_t hash_image_bytes(std::span<const uint8_t> bytes) noexcept;

}  // namespace onion_gguf
