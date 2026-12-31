#pragma once

#include "onion_gguf/core/raii.hpp"

#include "ggml-cpp.h"
#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace onion_gguf {

enum class VisionProjType {
    Unknown = 0,
    Qwen2VL,
    Qwen25VL,
    Qwen3VL,
    Qwen4VL,
};

struct VisionHyperparams {
    VisionProjType proj_type = VisionProjType::Unknown;
    std::string projector_type_str;
    int32_t image_size = 0;
    int32_t patch_size = 14;
    int32_t spatial_merge_size = 2;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    int32_t n_heads = 0;
    int32_t n_layers = 0;
    int32_t projection_dim = 0;
    float eps = 1e-6f;
    std::array<float, 3> image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
    std::array<float, 3> image_std  = {0.26862954f, 0.26130258f, 0.27577711f};

    [[nodiscard]] bool is_qwen_vl() const noexcept {
        return proj_type == VisionProjType::Qwen2VL ||
               proj_type == VisionProjType::Qwen25VL ||
               proj_type == VisionProjType::Qwen3VL ||
               proj_type == VisionProjType::Qwen4VL;
    }
};

struct MmprojTensorInfo {
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    int32_t n_dims = 1;
    uint64_t file_offset = 0;
    size_t raw_size = 0;
};

/**
 * RAII loader for multimodal projector GGUF files (e.g. mmproj-Qwen4-35B-A3B-F16.gguf).
 * Maps weights read-only via MappedFile (UniqueFd + MmapRegion) so on-demand CPU
 * execution consumes 0 bytes of VRAM and guarantees zero FD/heap leaks.
 */
class MmprojModel {
public:
    MmprojModel() noexcept = default;
    ~MmprojModel() = default;

    MmprojModel(const MmprojModel&) = delete;
    MmprojModel& operator=(const MmprojModel&) = delete;
    MmprojModel(MmprojModel&&) noexcept = default;
    MmprojModel& operator=(MmprojModel&&) noexcept = default;

    [[nodiscard]] static MmprojModel load(const std::string& path);

    [[nodiscard]] bool valid() const noexcept { return mapped_file_.valid() && meta_ctx_ != nullptr; }
    [[nodiscard]] const VisionHyperparams& hparams() const noexcept { return hparams_; }
    [[nodiscard]] const std::vector<MmprojTensorInfo>& tensor_infos() const noexcept { return tensor_infos_; }
    [[nodiscard]] size_t total_tensor_bytes() const noexcept { return total_tensor_bytes_; }
    [[nodiscard]] size_t mapped_size() const noexcept { return mapped_file_.size(); }

    [[nodiscard]] ggml_tensor* find_tensor(std::string_view name) const noexcept;

private:
    VisionHyperparams hparams_;
    MappedFile mapped_file_;
    ggml_context_ptr meta_ctx_;
    std::unordered_map<std::string, ggml_tensor*> tensors_;
    std::vector<MmprojTensorInfo> tensor_infos_;
    size_t total_tensor_bytes_ = 0;
};

}  // namespace onion_gguf
