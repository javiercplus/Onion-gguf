#include "onion_gguf/chat/chat_template.hpp"
#include "onion_gguf/memory/kv_cache.hpp"
#include "onion_gguf/runtime/model_bundle.hpp"
#include "onion_gguf/vision/image_preprocess.hpp"
#include "onion_gguf/vision/mmproj_loader.hpp"
#include "onion_gguf/vision/vision_encoder.hpp"

#include "ggml-cpp.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <malloc.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n",                   \
                         __FILE__, __LINE__, #expr);                              \
            std::abort();                                                         \
        }                                                                         \
    } while (0)

namespace {

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) {
            ::unlink(path.c_str());
        }
    }
};

size_t count_open_fds() {
    DIR* dir = ::opendir("/proc/self/fd");
    if (!dir) return 0;
    size_t count = 0;
    while (::readdir(dir) != nullptr) {
        ++count;
    }
    ::closedir(dir);
    return count;
}

std::string write_synthetic_qwen4_mmproj() {
    char tmpl[] = "/tmp/onion_mmproj_test_XXXXXX";
    int fd = ::mkstemp(tmpl);
    if (fd < 0) throw std::runtime_error("mkstemp failed");
    ::close(fd);
    std::string path(tmpl);

    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str(gctx.get(), "general.architecture", "clip");
    gguf_set_val_str(gctx.get(), "clip.projector_type", "qwen4vl");
    gguf_set_val_u32(gctx.get(), "clip.vision.image_size", 448);
    gguf_set_val_u32(gctx.get(), "clip.vision.patch_size", 14);
    gguf_set_val_u32(gctx.get(), "clip.vision.spatial_merge_size", 2);
    gguf_set_val_u32(gctx.get(), "clip.vision.embedding_length", 16);
    gguf_set_val_u32(gctx.get(), "clip.vision.feed_forward_length", 32);
    gguf_set_val_u32(gctx.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(gctx.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32(gctx.get(), "clip.vision.projection_dim", 24);
    gguf_set_val_f32(gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.25f, 0.25f, 0.25f};
    gguf_set_arr_data(gctx.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);

    const size_t mem_sz = 1024 * 1024;
    ggml_context_ptr ctx(ggml_init({mem_sz, nullptr, false}));
    CHECK(ctx != nullptr);

    ggml_tensor* patch_w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 8);
    ggml_set_name(patch_w, "v.patch_embd.weight");
    auto* pdata = static_cast<float*>(patch_w->data);
    for (int i = 0; i < 16 * 8; ++i) pdata[i] = static_cast<float>(i) * 0.25f;
    gguf_add_tensor(gctx.get(), patch_w);

    ggml_tensor* mm_w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 24);
    ggml_set_name(mm_w, "mm.0.weight");
    auto* mdata = static_cast<float*>(mm_w->data);
    for (int i = 0; i < 16 * 24; ++i) mdata[i] = static_cast<float>(i) * 0.125f;
    gguf_add_tensor(gctx.get(), mm_w);

    const bool ok = gguf_write_to_file(gctx.get(), path.c_str(), false);
    CHECK(ok);
    return path;
}

std::vector<uint8_t> make_solid_bmp_4x4(uint8_t r, uint8_t g, uint8_t b) {
    // 4x4 24-bit uncompressed BMP: row size = 4*3 = 12 (already 4-byte aligned)
    const uint32_t pixel_bytes = 4 * 4 * 3;
    const uint32_t file_size = 54 + pixel_bytes;
    std::vector<uint8_t> bmp(file_size, 0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    bmp[2] = static_cast<uint8_t>(file_size & 0xFF);
    bmp[3] = static_cast<uint8_t>((file_size >> 8) & 0xFF);
    bmp[10] = 54;  // pixel data offset
    bmp[14] = 40;  // DIB header size
    bmp[18] = 4;   // width
    bmp[22] = 4;   // height
    bmp[26] = 1;   // planes
    bmp[28] = 24;  // bpp
    for (size_t i = 54; i < file_size; i += 3) {
        bmp[i + 0] = b;
        bmp[i + 1] = g;
        bmp[i + 2] = r;
    }
    return bmp;
}

void test_mmproj_loader_and_zero_leaks() {
    TempFileGuard guard{write_synthetic_qwen4_mmproj()};

    const size_t fds_before = count_open_fds();

    {
        onion_gguf::MmprojModel model = onion_gguf::MmprojModel::load(guard.path);
        CHECK(model.valid());
        const auto& hp = model.hparams();
        CHECK(hp.proj_type == onion_gguf::VisionProjType::Qwen4VL);
        CHECK(hp.is_qwen_vl());
        CHECK(hp.image_size == 448);
        CHECK(hp.patch_size == 14);
        CHECK(hp.spatial_merge_size == 2);
        CHECK(hp.n_embd == 16);
        CHECK(hp.n_ff == 32);
        CHECK(hp.n_heads == 2);
        CHECK(hp.n_layers == 1);
        CHECK(hp.projection_dim == 24);
        CHECK(std::fabs(hp.image_mean[0] - 0.5f) < 1e-6f);
        CHECK(std::fabs(hp.image_std[0] - 0.25f) < 1e-6f);

        CHECK(model.tensor_infos().size() == 2);
        ggml_tensor* patch_w = model.find_tensor("v.patch_embd.weight");
        CHECK(patch_w != nullptr);
        CHECK(patch_w->ne[0] == 16 && patch_w->ne[1] == 8);
        const auto* pdata = static_cast<const float*>(patch_w->data);
        CHECK(std::fabs(pdata[0] - 0.0f) < 1e-6f);
        CHECK(std::fabs(pdata[7] - 1.75f) < 1e-6f);

        ggml_tensor* mm_w = model.find_tensor("mm.0.weight");
        CHECK(mm_w != nullptr);
        CHECK(model.find_tensor("nonexistent.weight") == nullptr);
    }

    const size_t fds_after = count_open_fds();
    CHECK(fds_after == fds_before);

    for (int i = 0; i < 3; ++i) {
        auto m = onion_gguf::MmprojModel::load(guard.path);
        CHECK(m.valid());
    }
    const size_t heap_before = mallinfo2().uordblks;
    for (int i = 0; i < 10; ++i) {
        auto m = onion_gguf::MmprojModel::load(guard.path);
        CHECK(m.valid());
    }
    const size_t heap_after = mallinfo2().uordblks;
    CHECK(heap_after <= heap_before + 4096);
    CHECK(count_open_fds() == fds_before);

    std::printf("test_phase14_multimodal (Phase 1 mmproj_loader): PASSED\n");
}

void test_image_preprocess() {
    // 1. Base64 decode (raw + data URI + invalid)
    const auto b1 = onion_gguf::decode_base64("SGVsbG8=");
    CHECK(b1.size() == 5 && b1[0] == 'H' && b1[4] == 'o');

    const auto b2 = onion_gguf::decode_base64("data:image/png;base64,SGVs\nbG8=");
    CHECK(b2 == b1);

    bool threw = false;
    try {
        (void)onion_gguf::decode_base64("SGVs*G8=");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 2. Smart resize
    const auto [h1, w1] = onion_gguf::compute_qwen_vl_smart_resize(56, 84, 28, 56 * 56, 1280 * 28 * 28);
    CHECK(h1 == 56 && w1 == 84);

    const auto [h2, w2] = onion_gguf::compute_qwen_vl_smart_resize(10, 10, 28, 56 * 56, 1280 * 28 * 28);
    CHECK(h2 % 28 == 0 && w2 % 28 == 0 && h2 * w2 >= 56 * 56);

    const auto [h3, w3] = onion_gguf::compute_qwen_vl_smart_resize(4000, 4000, 28, 56 * 56, 280 * 280);
    CHECK(h3 % 28 == 0 && w3 % 28 == 0 && h3 * w3 <= 280 * 280);

    // 3. Decode synthetic 4x4 BMP + preprocess
    const auto bmp = make_solid_bmp_4x4(255, 0, 128);
    const size_t fds_before = count_open_fds();
    const auto decoded = onion_gguf::decode_image_bytes(bmp);
    CHECK(decoded.width == 4 && decoded.height == 4);
    CHECK(decoded.rgb.size() == 4 * 4 * 3);
    CHECK(decoded.rgb[0] == 255 && decoded.rgb[1] == 0 && decoded.rgb[2] == 128);

    onion_gguf::VisionHyperparams hp;
    hp.patch_size = 14;
    hp.spatial_merge_size = 2;
    hp.image_mean = {0.5f, 0.5f, 0.5f};
    hp.image_std  = {0.5f, 0.5f, 0.5f};

    const auto prep = onion_gguf::preprocess_qwen_vl_image(decoded, hp, 56 * 56, 1280 * 28 * 28);
    CHECK(prep.resized_h == 56 && prep.resized_w == 56);
    CHECK(prep.grid_h == 4 && prep.grid_w == 4);
    CHECK(prep.num_patches() == 16);
    CHECK(prep.num_merged_tokens() == 4);
    CHECK(prep.chw_data.size() == 3ULL * 56 * 56);
    // R=255 -> (1.0 - 0.5)/0.5 = 1.0, G=0 -> (0.0 - 0.5)/0.5 = -1.0
    CHECK(std::fabs(prep.chw_data[0] - 1.0f) < 1e-4f);
    CHECK(std::fabs(prep.chw_data[56 * 56] - (-1.0f)) < 1e-4f);

    // 4. Hash determinism
    const uint64_t h_a = onion_gguf::hash_image_bytes(bmp);
    const uint64_t h_b = onion_gguf::hash_image_bytes(bmp);
    auto bmp2 = bmp;
    bmp2.back() ^= 0x01;
    const uint64_t h_c = onion_gguf::hash_image_bytes(bmp2);
    CHECK(h_a == h_b && h_a != h_c);

    // 5. Steady-state heap & FD check
    for (int i = 0; i < 3; ++i) {
        auto d = onion_gguf::decode_image_bytes(bmp);
        auto p = onion_gguf::preprocess_qwen_vl_image(d, hp);
        CHECK(p.num_merged_tokens() == 4);
    }
    const size_t heap_before = mallinfo2().uordblks;
    for (int i = 0; i < 10; ++i) {
        auto d = onion_gguf::decode_image_bytes(bmp);
        auto p = onion_gguf::preprocess_qwen_vl_image(d, hp);
        CHECK(p.num_merged_tokens() == 4);
    }
    const size_t heap_after = mallinfo2().uordblks;
    CHECK(heap_after <= heap_before + 4096);
    CHECK(count_open_fds() == fds_before);

    std::printf("test_phase14_multimodal (Phase 2 image_preprocess): PASSED\n");
}

}  // namespace

std::string write_synthetic_qwen4_full_vit_mmproj() {
    char tmpl[] = "/tmp/onion_vit_test_XXXXXX";
    int fd = ::mkstemp(tmpl);
    if (fd < 0) throw std::runtime_error("mkstemp failed");
    ::close(fd);
    std::string path(tmpl);

    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str(gctx.get(), "general.architecture", "clip");
    gguf_set_val_str(gctx.get(), "clip.projector_type", "qwen4vl");
    gguf_set_val_u32(gctx.get(), "clip.vision.image_size", 8);
    gguf_set_val_u32(gctx.get(), "clip.vision.patch_size", 4);
    gguf_set_val_u32(gctx.get(), "clip.vision.spatial_merge_size", 2);
    gguf_set_val_u32(gctx.get(), "clip.vision.embedding_length", 8);
    gguf_set_val_u32(gctx.get(), "clip.vision.feed_forward_length", 16);
    gguf_set_val_u32(gctx.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(gctx.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32(gctx.get(), "clip.vision.projection_dim", 12);
    gguf_set_val_f32(gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);

    const size_t mem_sz = 2 * 1024 * 1024;
    ggml_context_ptr ctx(ggml_init({mem_sz, nullptr, false}));
    CHECK(ctx != nullptr);

    auto add_2d = [&](const char* name, int64_t ne0, int64_t ne1, float scale) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        auto* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < ne0 * ne1; ++i) {
            d[i] = std::sin(static_cast<float>(i + 1) * 0.13f) * scale;
        }
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_1d = [&](const char* name, int64_t ne0, float val) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        auto* d = static_cast<float*>(t->data);
        for (int64_t i = 0; i < ne0; ++i) d[i] = val;
        gguf_add_tensor(gctx.get(), t);
    };

    // patch_dim = 3 * 4 * 4 = 48, n_embd = 8, n_ff = 16, merge = 2 (merged_dim = 32), proj = 12
    add_2d("v.patch_embd.weight", 48, 8, 0.1f);
    add_1d("v.blk.0.ln1.weight", 8, 1.0f);
    add_2d("v.blk.0.attn_qkv.weight", 8, 24, 0.1f);
    add_2d("v.blk.0.attn_out.weight", 8, 8, 0.1f);
    add_1d("v.blk.0.ln2.weight", 8, 1.0f);
    add_2d("v.blk.0.ffn_gate.weight", 8, 16, 0.1f);
    add_2d("v.blk.0.ffn_up.weight", 8, 16, 0.1f);
    add_2d("v.blk.0.ffn_down.weight", 16, 8, 0.1f);
    add_1d("v.post_ln.weight", 8, 1.0f);
    add_2d("mm.0.weight", 32, 32, 0.1f);
    add_2d("mm.2.weight", 32, 12, 0.1f);

    CHECK(gguf_write_to_file(gctx.get(), path.c_str(), false));
    return path;
}

void test_vision_encoder_qwen_vl() {
    TempFileGuard guard{write_synthetic_qwen4_full_vit_mmproj()};
    const size_t fds_before = count_open_fds();

    {
        auto model = onion_gguf::MmprojModel::load(guard.path);
        onion_gguf::VisionEncoder encoder(std::move(model), 2);
        CHECK(encoder.vram_bytes() == 0);
        const size_t fds_loaded = count_open_fds();
        CHECK(fds_loaded == fds_before + 1);

        onion_gguf::PreprocessedImage img;
        img.grid_t = 1;
        img.grid_h = 2;
        img.grid_w = 2;
        img.resized_h = 8;
        img.resized_w = 8;
        img.patch_size = 4;
        img.spatial_merge_size = 2;
        img.chw_data.assign(3 * 8 * 8, 0.25f);
        for (size_t i = 0; i < img.chw_data.size(); ++i) {
            img.chw_data[i] = static_cast<float>(i % 7) * 0.1f - 0.3f;
        }

        const auto res = encoder.encode(img);
        CHECK(res.n_tokens == 1);
        CHECK(res.embd_dim == 12);
        CHECK(res.embeddings.size() == 12);

        bool any_nonzero = false;
        for (float v : res.embeddings) {
            CHECK(std::isfinite(v));
            if (std::fabs(v) > 1e-6f) any_nonzero = true;
        }
        CHECK(any_nonzero);

        // Steady-state heap & FD check across repeated encode() calls
        for (int i = 0; i < 3; ++i) {
            auto r = encoder.encode(img);
            CHECK(r.n_tokens == 1);
        }
        const size_t heap_before = mallinfo2().uordblks;
        for (int i = 0; i < 8; ++i) {
            auto r = encoder.encode(img);
            CHECK(r.n_tokens == 1);
        }
        const size_t heap_after = mallinfo2().uordblks;
        CHECK(heap_after <= heap_before + 4096);
        CHECK(count_open_fds() == fds_loaded);
    }

    CHECK(count_open_fds() == fds_before);

    std::printf("test_phase14_multimodal (Phase 3 vision_encoder): PASSED\n");
}

void test_synthetic_visual_ids_and_prefix_cache() {
    const uint64_t h1 = 0x123456789ABCDEF0ULL;
    const uint64_t h2 = 0x0FEDCBA987654321ULL;

    const int32_t v0 = onion_gguf::make_synthetic_visual_token_id(h1, 0);
    const int32_t v1 = onion_gguf::make_synthetic_visual_token_id(h1, 1);
    const int32_t v0_repeat = onion_gguf::make_synthetic_visual_token_id(h1, 0);
    const int32_t v0_other = onion_gguf::make_synthetic_visual_token_id(h2, 0);

    CHECK(v0 < 0 && v1 < 0 && v0_other < 0);
    CHECK(v0 == v0_repeat);
    CHECK(v0 != v1);
    CHECK(v0 != v0_other);

    // Verify KvCache::match_prefix works with mixed positive text IDs + negative visual IDs
    ggml_backend_ptr cpu_be(ggml_backend_cpu_init());
    CHECK(cpu_be != nullptr);
    onion_gguf::KvCache kv(cpu_be.get(), 1, 8, 16, GGML_TYPE_F16);

    const std::vector<int32_t> prompt_a = {10, 20, v0, v1, 30, 40};
    for (size_t i = 0; i < prompt_a.size(); ++i) {
        kv.record_token(prompt_a[i], static_cast<int32_t>(i));
    }

    // Same image + new follow-up text -> hits all 6 cached tokens
    const std::vector<int32_t> prompt_followup = {10, 20, v0, v1, 30, 40, 50};
    CHECK(kv.match_prefix(prompt_followup) == 6);

    // Different image at position 2 -> hits only the 2 text prefix tokens
    const std::vector<int32_t> prompt_new_img = {10, 20, v0_other, v1, 30, 40};
    CHECK(kv.match_prefix(prompt_new_img) == 2);

    std::printf("test_phase14_multimodal (Phase 4 model_bundle & prefix cache): PASSED\n");
}

void test_multimodal_chat_message_and_base64_attachment() {
    onion_gguf::ChatMessage msg("user", "Describe this image:");
    const auto bmp = make_solid_bmp_4x4(10, 20, 30);
    onion_gguf::ImageAttachment att;
    att.bytes = bmp;
    att.hash = onion_gguf::hash_image_bytes(att.bytes);
    att.media_type = "image/bmp";
    msg.images.push_back(std::move(att));

    CHECK(msg.images.size() == 1);
    CHECK(msg.images[0].bytes.size() == bmp.size());
    CHECK(msg.images[0].hash != 0);
    CHECK(msg.images[0].media_type == "image/bmp");

    std::printf("test_phase14_multimodal (Phase 5 chat_message & attachment): PASSED\n");
}

int main() {
    test_mmproj_loader_and_zero_leaks();
    test_image_preprocess();
    test_vision_encoder_qwen_vl();
    test_synthetic_visual_ids_and_prefix_cache();
    test_multimodal_chat_message_and_base64_attachment();
    return 0;
}
