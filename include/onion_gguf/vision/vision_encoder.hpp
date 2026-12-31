#pragma once

#include "onion_gguf/vision/image_preprocess.hpp"
#include "onion_gguf/vision/mmproj_loader.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <vector>

namespace onion_gguf {

struct VisionEncodeResult {
    std::vector<float> embeddings;  // n_tokens * embd_dim contiguous floats
    int n_tokens = 0;
    int embd_dim = 0;
    int grid_t = 1;
    int merged_h = 0;
    int merged_w = 0;
};

/**
 * Qwen-VL ViT + spatial merger encoder running on-demand on CPU
 * (reusing an optional shared ggml_threadpool_t) with 0 bytes of VRAM.
 */
class VisionEncoder {
public:
    explicit VisionEncoder(MmprojModel model,
                           int n_threads = 0,
                           ggml_threadpool_t shared_threadpool = nullptr);
    ~VisionEncoder() = default;

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;
    VisionEncoder(VisionEncoder&&) noexcept = default;
    VisionEncoder& operator=(VisionEncoder&&) noexcept = default;

    [[nodiscard]] VisionEncodeResult encode(const PreprocessedImage& img) const;

    [[nodiscard]] const MmprojModel& model() const noexcept { return model_; }
    [[nodiscard]] size_t vram_bytes() const noexcept { return 0; }

private:
    MmprojModel model_;
    ggml_backend_ptr cpu_backend_;
    ggml_gallocr_ptr graph_allocr_;
};

}  // namespace onion_gguf
