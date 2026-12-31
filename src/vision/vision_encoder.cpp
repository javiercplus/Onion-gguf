#include "onion_gguf/vision/vision_encoder.hpp"

#include "onion_gguf/core/hardware_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace onion_gguf {

namespace {

ggml_tensor* add_bias_if_present(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias) {
    if (!bias) return x;
    return ggml_add(ctx, x, bias);
}

ggml_tensor* apply_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    ggml_tensor* cur = b ? ggml_norm(ctx, x, eps) : ggml_rms_norm(ctx, x, eps);
    if (w) cur = ggml_mul(ctx, cur, w);
    if (b) cur = ggml_add(ctx, cur, b);
    return cur;
}

std::vector<float> pack_qwen_vl_patches(const PreprocessedImage& img) {
    const int p = img.patch_size;
    const int m = std::max(1, img.spatial_merge_size);
    const int mh_count = img.grid_h / m;
    const int mw_count = img.grid_w / m;
    const int n_patches = img.num_patches();
    const int patch_dim = 3 * p * p;
    const size_t plane = static_cast<size_t>(img.resized_h) * static_cast<size_t>(img.resized_w);

    std::vector<float> packed(static_cast<size_t>(n_patches) * patch_dim, 0.0f);
    size_t dst_patch = 0;

    for (int mh = 0; mh < mh_count; ++mh) {
        for (int mw = 0; mw < mw_count; ++mw) {
            for (int dh = 0; dh < m; ++dh) {
                for (int dw = 0; dw < m; ++dw) {
                    const int gy = mh * m + dh;
                    const int gx = mw * m + dw;
                    float* dst = packed.data() + dst_patch * patch_dim;
                    size_t idx = 0;
                    for (int c = 0; c < 3; ++c) {
                        const float* ch = img.chw_data.data() + static_cast<size_t>(c) * plane;
                        for (int py = 0; py < p; ++py) {
                            const int y = gy * p + py;
                            const float* row = ch + static_cast<size_t>(y) * img.resized_w + gx * p;
                            for (int px = 0; px < p; ++px) {
                                dst[idx++] = row[px];
                            }
                        }
                    }
                    ++dst_patch;
                }
            }
        }
    }
    return packed;
}

std::vector<int32_t> build_qwen_vl_positions_2d(const PreprocessedImage& img) {
    const int m = std::max(1, img.spatial_merge_size);
    const int mh_count = img.grid_h / m;
    const int mw_count = img.grid_w / m;
    const int n_patches = img.num_patches();

    std::vector<int32_t> pos(static_cast<size_t>(4) * n_patches, 0);
    int p = 0;
    for (int mh = 0; mh < mh_count; ++mh) {
        for (int mw = 0; mw < mw_count; ++mw) {
            for (int dh = 0; dh < m; ++dh) {
                for (int dw = 0; dw < m; ++dw) {
                    const int32_t gy = mh * m + dh;
                    const int32_t gx = mw * m + dw;
                    pos[static_cast<size_t>(0) * n_patches + p] = gy;
                    pos[static_cast<size_t>(1) * n_patches + p] = gx;
                    pos[static_cast<size_t>(2) * n_patches + p] = gy;
                    pos[static_cast<size_t>(3) * n_patches + p] = gx;
                    ++p;
                }
            }
        }
    }
    return pos;
}

}  // namespace

VisionEncoder::VisionEncoder(MmprojModel model, int n_threads, ggml_threadpool_t shared_threadpool)
    : model_(std::move(model))
    , cpu_backend_(ggml_backend_cpu_init()) {
    if (!model_.valid()) {
        throw std::invalid_argument("VisionEncoder: invalid MmprojModel");
    }
    if (!cpu_backend_) {
        throw std::runtime_error("VisionEncoder: ggml_backend_cpu_init failed");
    }
    if (shared_threadpool) {
        ggml_backend_cpu_set_threadpool(cpu_backend_.get(), shared_threadpool);
    } else {
        const int threads = n_threads > 0 ? n_threads : static_cast<int>(std::max<size_t>(1, detect_physical_cores()));
        ggml_backend_cpu_set_n_threads(cpu_backend_.get(), threads);
    }
    graph_allocr_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_backend_.get())));
    if (!graph_allocr_) {
        throw std::runtime_error("VisionEncoder: ggml_gallocr_new failed");
    }
}

VisionEncodeResult VisionEncoder::encode(const PreprocessedImage& img) const {
    const VisionHyperparams& hp = model_.hparams();
    if (!hp.is_qwen_vl()) {
        throw std::runtime_error("VisionEncoder: only Qwen-VL projector types are supported");
    }
    if (hp.n_embd <= 0 || hp.n_heads <= 0 || hp.n_layers <= 0 || hp.projection_dim <= 0) {
        throw std::runtime_error("VisionEncoder: invalid VisionHyperparams");
    }

    const int n_patches = img.num_patches();
    const int merge = std::max(1, hp.spatial_merge_size);
    const int n_merged = img.num_merged_tokens();
    const int patch_dim = 3 * img.patch_size * img.patch_size;
    const int head_dim = hp.n_embd / hp.n_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const std::vector<float> packed_patches = pack_qwen_vl_patches(img);
    const std::vector<int32_t> pos_2d = build_qwen_vl_positions_2d(img);

    const size_t max_nodes = std::max<size_t>(4096, static_cast<size_t>(hp.n_layers) * 96 + 256);
    const size_t ctx_size = ggml_tensor_overhead() * max_nodes +
                            ggml_graph_overhead_custom(max_nodes, false) +
                            2ULL * 1024ULL * 1024ULL;
    ggml_context_ptr ctx(ggml_init({ctx_size, nullptr, true}));
    if (!ctx) {
        throw std::runtime_error("VisionEncoder::encode: ggml_init failed");
    }

    ggml_tensor* patches_in = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, patch_dim, n_patches);
    ggml_set_name(patches_in, "patches_in");
    ggml_set_input(patches_in);

    ggml_tensor* pos_in = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4 * n_patches);
    ggml_set_name(pos_in, "pos_in");
    ggml_set_input(pos_in);

    ggml_tensor* patch_w0 = model_.find_tensor("v.patch_embd.weight");
    if (!patch_w0) {
        throw std::runtime_error("VisionEncoder::encode: missing v.patch_embd.weight");
    }
    ggml_tensor* w0_2d = ggml_reshape_2d(ctx.get(), patch_w0, patch_dim, hp.n_embd);
    ggml_tensor* cur = ggml_mul_mat(ctx.get(), w0_2d, patches_in);

    if (ggml_tensor* patch_w1 = model_.find_tensor("v.patch_embd.weight.1")) {
        ggml_tensor* w1_2d = ggml_reshape_2d(ctx.get(), patch_w1, patch_dim, hp.n_embd);
        cur = ggml_add(ctx.get(), cur, ggml_mul_mat(ctx.get(), w1_2d, patches_in));
    }
    cur = add_bias_if_present(ctx.get(), cur, model_.find_tensor("v.patch_embd.bias"));

    if (ggml_tensor* pos_embd = model_.find_tensor("v.position_embd.weight")) {
        if (pos_embd->ne[0] == hp.n_embd && pos_embd->ne[1] == n_patches) {
            cur = ggml_add(ctx.get(), cur, pos_embd);
        }
    }

    char name_buf[128];
    auto find_blk = [&](int l, const char* suffix) -> ggml_tensor* {
        std::snprintf(name_buf, sizeof(name_buf), "v.blk.%d.%s", l, suffix);
        return model_.find_tensor(name_buf);
    };

    for (int l = 0; l < hp.n_layers; ++l) {
        ggml_tensor* residual = cur;
        ggml_tensor* norm1 = apply_norm(ctx.get(), cur, find_blk(l, "ln1.weight"), find_blk(l, "ln1.bias"), hp.eps);

        ggml_tensor* q_cur = nullptr;
        ggml_tensor* k_cur = nullptr;
        ggml_tensor* v_cur = nullptr;

        if (ggml_tensor* qkv_w = find_blk(l, "attn_qkv.weight")) {
            ggml_tensor* qkv = ggml_mul_mat(ctx.get(), qkv_w, norm1);
            qkv = add_bias_if_present(ctx.get(), qkv, find_blk(l, "attn_qkv.bias"));
            const size_t stride = qkv->nb[1];
            const size_t embd_bytes = static_cast<size_t>(hp.n_embd) * ggml_element_size(qkv);
            q_cur = ggml_view_2d(ctx.get(), qkv, hp.n_embd, n_patches, stride, 0);
            k_cur = ggml_view_2d(ctx.get(), qkv, hp.n_embd, n_patches, stride, embd_bytes);
            v_cur = ggml_view_2d(ctx.get(), qkv, hp.n_embd, n_patches, stride, 2ULL * embd_bytes);
        } else {
            ggml_tensor* qw = find_blk(l, "attn_q.weight");
            ggml_tensor* kw = find_blk(l, "attn_k.weight");
            ggml_tensor* vw = find_blk(l, "attn_v.weight");
            if (!qw || !kw || !vw) {
                throw std::runtime_error("VisionEncoder::encode: missing attention QKV weights");
            }
            q_cur = add_bias_if_present(ctx.get(), ggml_mul_mat(ctx.get(), qw, norm1), find_blk(l, "attn_q.bias"));
            k_cur = add_bias_if_present(ctx.get(), ggml_mul_mat(ctx.get(), kw, norm1), find_blk(l, "attn_k.bias"));
            v_cur = add_bias_if_present(ctx.get(), ggml_mul_mat(ctx.get(), vw, norm1), find_blk(l, "attn_v.bias"));
        }

        ggml_tensor* q_3d = ggml_reshape_3d(ctx.get(), ggml_cont(ctx.get(), q_cur), head_dim, hp.n_heads, n_patches);
        ggml_tensor* k_3d = ggml_reshape_3d(ctx.get(), ggml_cont(ctx.get(), k_cur), head_dim, hp.n_heads, n_patches);
        if (head_dim >= 4 && (head_dim % 4) == 0) {
            int sections[GGML_MROPE_SECTIONS] = {head_dim / 4, head_dim / 4, 0, 0};
            q_3d = ggml_rope_multi(ctx.get(), q_3d, pos_in, nullptr, head_dim / 2, sections,
                                   GGML_ROPE_TYPE_VISION, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k_3d = ggml_rope_multi(ctx.get(), k_3d, pos_in, nullptr, head_dim / 2, sections,
                                   GGML_ROPE_TYPE_VISION, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        }
        ggml_tensor* q = ggml_permute(ctx.get(), q_3d, 0, 2, 1, 3);
        ggml_tensor* k = ggml_permute(ctx.get(), k_3d, 0, 2, 1, 3);
        ggml_tensor* v = ggml_permute(ctx.get(),
            ggml_reshape_3d(ctx.get(), ggml_cont(ctx.get(), v_cur), head_dim, hp.n_heads, n_patches), 1, 2, 0, 3);

        ggml_tensor* kq = ggml_mul_mat(ctx.get(), k, q);
        kq = ggml_scale(ctx.get(), kq, scale);
        kq = ggml_soft_max(ctx.get(), kq);

        ggml_tensor* attn = ggml_mul_mat(ctx.get(), ggml_cont(ctx.get(), v), kq);
        attn = ggml_reshape_2d(ctx.get(), ggml_cont(ctx.get(), ggml_permute(ctx.get(), attn, 0, 2, 1, 3)),
                               hp.n_embd, n_patches);

        ggml_tensor* attn_out_w = find_blk(l, "attn_out.weight");
        if (!attn_out_w) {
            throw std::runtime_error("VisionEncoder::encode: missing attn_out.weight");
        }
        ggml_tensor* attn_out = add_bias_if_present(
            ctx.get(), ggml_mul_mat(ctx.get(), attn_out_w, attn), find_blk(l, "attn_out.bias"));
        cur = ggml_add(ctx.get(), residual, attn_out);

        ggml_tensor* ffn_res = cur;
        ggml_tensor* norm2 = apply_norm(ctx.get(), cur, find_blk(l, "ln2.weight"), find_blk(l, "ln2.bias"), hp.eps);
        ggml_tensor* ffn_up_w = find_blk(l, "ffn_up.weight");
        ggml_tensor* ffn_down_w = find_blk(l, "ffn_down.weight");
        if (!ffn_up_w || !ffn_down_w) {
            throw std::runtime_error("VisionEncoder::encode: missing ffn_up/ffn_down weights");
        }
        ggml_tensor* ffn_up = add_bias_if_present(
            ctx.get(), ggml_mul_mat(ctx.get(), ffn_up_w, norm2), find_blk(l, "ffn_up.bias"));

        ggml_tensor* ffn_act = nullptr;
        if (ggml_tensor* gate_w = find_blk(l, "ffn_gate.weight")) {
            ggml_tensor* ffn_gate = add_bias_if_present(
                ctx.get(), ggml_mul_mat(ctx.get(), gate_w, norm2), find_blk(l, "ffn_gate.bias"));
            ffn_act = ggml_mul(ctx.get(), ggml_silu(ctx.get(), ffn_gate), ffn_up);
        } else {
            ffn_act = ggml_gelu(ctx.get(), ffn_up);
        }

        ggml_tensor* ffn_down = add_bias_if_present(
            ctx.get(), ggml_mul_mat(ctx.get(), ffn_down_w, ffn_act), find_blk(l, "ffn_down.bias"));
        cur = ggml_add(ctx.get(), ffn_res, ffn_down);
    }

    if (ggml_tensor* post_w = model_.find_tensor("v.post_ln.weight")) {
        cur = apply_norm(ctx.get(), cur, post_w, model_.find_tensor("v.post_ln.bias"), hp.eps);
    }

    // Spatial merger: group M*M adjacent patches into 1 visual token
    cur = ggml_reshape_2d(ctx.get(), ggml_cont(ctx.get(), cur), hp.n_embd * merge * merge, n_merged);

    if (ggml_tensor* mm0_w = model_.find_tensor("mm.0.weight")) {
        cur = add_bias_if_present(ctx.get(), ggml_mul_mat(ctx.get(), mm0_w, cur), model_.find_tensor("mm.0.bias"));
        cur = ggml_gelu(ctx.get(), cur);
    }
    if (ggml_tensor* mm2_w = model_.find_tensor("mm.2.weight")) {
        cur = add_bias_if_present(ctx.get(), ggml_mul_mat(ctx.get(), mm2_w, cur), model_.find_tensor("mm.2.bias"));
    }
    if (!cur) {
        throw std::runtime_error("VisionEncoder::encode: null output tensor");
    }
    ggml_set_output(cur);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx.get(), max_nodes, false);
    if (!gf) {
        throw std::runtime_error("VisionEncoder::encode: ggml_new_graph_custom failed");
    }
    ggml_build_forward_expand(gf, cur);

    if (!ggml_gallocr_reserve(graph_allocr_.get(), gf) ||
        !ggml_gallocr_alloc_graph(graph_allocr_.get(), gf)) {
        throw std::runtime_error("VisionEncoder::encode: ggml_gallocr_alloc_graph failed");
    }

    ggml_backend_tensor_set(patches_in, packed_patches.data(), 0, packed_patches.size() * sizeof(float));
    ggml_backend_tensor_set(pos_in, pos_2d.data(), 0, pos_2d.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(cpu_backend_.get(), gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("VisionEncoder::encode: ggml_backend_graph_compute failed");
    }

    VisionEncodeResult res;
    res.n_tokens = n_merged;
    res.embd_dim = static_cast<int>(cur->ne[0]);
    res.grid_t = img.grid_t;
    res.merged_h = img.grid_h / merge;
    res.merged_w = img.grid_w / merge;
    res.embeddings.resize(static_cast<size_t>(res.n_tokens) * res.embd_dim);
    ggml_backend_tensor_get(cur, res.embeddings.data(), 0, res.embeddings.size() * sizeof(float));
    return res;
}

}  // namespace onion_gguf
