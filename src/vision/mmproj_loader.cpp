#include "onion_gguf/vision/mmproj_loader.hpp"

#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace onion_gguf {

namespace {

int32_t get_i32_kv(const gguf_context* ctx, const char* key, int32_t fallback) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return fallback;
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_UINT32: return static_cast<int32_t>(gguf_get_val_u32(ctx, idx));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, idx);
        case GGUF_TYPE_UINT64: return static_cast<int32_t>(gguf_get_val_u64(ctx, idx));
        case GGUF_TYPE_INT64:  return static_cast<int32_t>(gguf_get_val_i64(ctx, idx));
        case GGUF_TYPE_UINT16: return static_cast<int32_t>(gguf_get_val_u16(ctx, idx));
        case GGUF_TYPE_INT16:  return static_cast<int32_t>(gguf_get_val_i16(ctx, idx));
        default:               return fallback;
    }
}

float get_f32_kv(const gguf_context* ctx, const char* key, float fallback) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) return fallback;
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(ctx, idx);
        case GGUF_TYPE_FLOAT64: return static_cast<float>(gguf_get_val_f64(ctx, idx));
        default:                return fallback;
    }
}

std::string get_str_kv(const gguf_context* ctx, const char* key, const char* fallback = "") {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_STRING) {
        return fallback;
    }
    const char* s = gguf_get_val_str(ctx, idx);
    return s ? std::string(s) : std::string(fallback);
}

void get_f32_array3_kv(const gguf_context* ctx, const char* key, std::array<float, 3>& out) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0 || gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) return;
    if (gguf_get_arr_type(ctx, idx) != GGUF_TYPE_FLOAT32) return;
    if (gguf_get_arr_n(ctx, idx) < 3) return;
    const auto* data = static_cast<const float*>(gguf_get_arr_data(ctx, idx));
    if (!data) return;
    out = {data[0], data[1], data[2]};
}

VisionProjType parse_proj_type(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (s.find("qwen4") != std::string::npos) return VisionProjType::Qwen4VL;
    if (s.find("qwen3") != std::string::npos) return VisionProjType::Qwen3VL;
    if (s.find("qwen2.5") != std::string::npos || s.find("qwen25") != std::string::npos) {
        return VisionProjType::Qwen25VL;
    }
    if (s.find("qwen2") != std::string::npos || s.find("qwen_vl") != std::string::npos) {
        return VisionProjType::Qwen2VL;
    }
    return VisionProjType::Unknown;
}

}  // namespace

MmprojModel MmprojModel::load(const std::string& path) {
    ggml_context* raw_meta = nullptr;
    gguf_init_params params{
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &raw_meta,
    };
    gguf_context_ptr gctx(gguf_init_from_file(path.c_str(), params));
    ggml_context_ptr meta_ctx(raw_meta);
    if (!gctx || !meta_ctx) {
        throw std::runtime_error("MmprojModel::load: failed to parse GGUF file: " + path);
    }

    MmprojModel model;
    model.mapped_file_ = MappedFile::open_readonly(path);
    model.meta_ctx_ = std::move(meta_ctx);

    VisionHyperparams& hp = model.hparams_;
    hp.projector_type_str = get_str_kv(gctx.get(), "clip.projector_type", "");
    hp.proj_type          = parse_proj_type(hp.projector_type_str);
    hp.image_size         = get_i32_kv(gctx.get(), "clip.vision.image_size", 0);
    hp.patch_size         = get_i32_kv(gctx.get(), "clip.vision.patch_size", 14);
    hp.spatial_merge_size = get_i32_kv(gctx.get(), "clip.vision.spatial_merge_size", 2);
    hp.n_embd             = get_i32_kv(gctx.get(), "clip.vision.embedding_length", 0);
    hp.n_ff               = get_i32_kv(gctx.get(), "clip.vision.feed_forward_length", 0);
    hp.n_heads            = get_i32_kv(gctx.get(), "clip.vision.attention.head_count", 0);
    hp.n_layers           = get_i32_kv(gctx.get(), "clip.vision.block_count", 0);
    hp.projection_dim     = get_i32_kv(gctx.get(), "clip.vision.projection_dim", 0);
    hp.eps                = get_f32_kv(gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    get_f32_array3_kv(gctx.get(), "clip.vision.image_mean", hp.image_mean);
    get_f32_array3_kv(gctx.get(), "clip.vision.image_std", hp.image_std);

    const uint64_t data_offset = static_cast<uint64_t>(gguf_get_data_offset(gctx.get()));
    const int64_t n_tensors = gguf_get_n_tensors(gctx.get());
    model.tensor_infos_.reserve(static_cast<size_t>(n_tensors));
    model.tensors_.reserve(static_cast<size_t>(n_tensors));

    const uint8_t* base_ptr = model.mapped_file_.data();
    const size_t file_size = model.mapped_file_.size();

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* tname = gguf_get_tensor_name(gctx.get(), i);
        if (!tname) continue;

        ggml_tensor* t = ggml_get_tensor(model.meta_ctx_.get(), tname);
        if (!t) {
            throw std::runtime_error(std::string("MmprojModel::load: missing tensor in ggml_context: ") + tname);
        }

        const uint64_t rel_off = static_cast<uint64_t>(gguf_get_tensor_offset(gctx.get(), i));
        const uint64_t abs_off = data_offset + rel_off;
        const size_t nbytes = ggml_nbytes(t);
        if (abs_off > file_size || nbytes > file_size - abs_off) {
            throw std::runtime_error(std::string("MmprojModel::load: tensor out of file bounds: ") + tname);
        }

        t->data = const_cast<uint8_t*>(base_ptr + abs_off);

        MmprojTensorInfo info;
        info.name        = tname;
        info.type        = t->type;
        info.ne          = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
        info.n_dims      = ggml_n_dims(t);
        info.file_offset = abs_off;
        info.raw_size    = nbytes;

        model.total_tensor_bytes_ += nbytes;
        model.tensors_.emplace(info.name, t);
        model.tensor_infos_.push_back(std::move(info));
    }

    return model;
}

ggml_tensor* MmprojModel::find_tensor(std::string_view name) const noexcept {
    const auto it = tensors_.find(std::string(name));
    return (it != tensors_.end()) ? it->second : nullptr;
}

}  // namespace onion_gguf
