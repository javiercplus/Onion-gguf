#include "onion_gguf/runtime/model_bundle.hpp"

#include "onion_gguf/vision/mmproj_loader.hpp"

#include <stdexcept>

namespace onion_gguf {

int32_t make_synthetic_visual_token_id(uint64_t image_hash, int32_t patch_idx) noexcept {
    uint64_t x = image_hash + (static_cast<uint64_t>(static_cast<uint32_t>(patch_idx)) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    const uint32_t low = static_cast<uint32_t>(x & 0x7FFFFFFFULL) | 1U;
    return -static_cast<int32_t>(low);
}

ModelBundle::ModelBundle(const PipelineConfig& config)
    : pipeline_(config) {
    if (!config.mmproj_path.empty()) {
        MmprojModel mmproj = MmprojModel::load(config.mmproj_path);
        vision_ = std::make_unique<VisionEncoder>(
            std::move(mmproj), pipeline_.n_threads(), pipeline_.cpu_threadpool());
    }
}

const VisionEncoder& ModelBundle::vision() const {
    if (!vision_) {
        throw std::runtime_error("ModelBundle::vision: no --mmproj loaded");
    }
    return *vision_;
}

VisionEncodeResult ModelBundle::encode_image(const DecodedImage& img) const {
    const VisionEncoder& enc = vision();
    const PreprocessedImage prep = preprocess_qwen_vl_image(img, enc.model().hparams());
    return enc.encode(prep);
}

}  // namespace onion_gguf
