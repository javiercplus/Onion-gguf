#pragma once

#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/vision/image_preprocess.hpp"
#include "onion_gguf/vision/vision_encoder.hpp"

#include <cstdint>
#include <memory>

namespace onion_gguf {

/**
 * Deterministic negative token ID for a visual patch, guaranteed < 0 so it never
 * collides with real vocabulary IDs (>= 0) in KvCache::match_prefix().
 */
[[nodiscard]] int32_t make_synthetic_visual_token_id(uint64_t image_hash, int32_t patch_idx) noexcept;

/**
 * Coordinates the main LLM DoubleBufferedPipeline alongside an optional
 * on-demand CPU VisionEncoder (--mmproj), preserving strict VRAM budgets.
 */
class ModelBundle {
public:
    explicit ModelBundle(const PipelineConfig& config);
    ~ModelBundle() = default;

    ModelBundle(const ModelBundle&) = delete;
    ModelBundle& operator=(const ModelBundle&) = delete;

    [[nodiscard]] DoubleBufferedPipeline& pipeline() noexcept { return pipeline_; }
    [[nodiscard]] const DoubleBufferedPipeline& pipeline() const noexcept { return pipeline_; }

    [[nodiscard]] bool has_vision() const noexcept { return vision_ != nullptr; }
    [[nodiscard]] const VisionEncoder& vision() const;

    [[nodiscard]] VisionEncodeResult encode_image(const DecodedImage& img) const;

private:
    DoubleBufferedPipeline pipeline_;
    std::unique_ptr<VisionEncoder> vision_;
};

}  // namespace onion_gguf
