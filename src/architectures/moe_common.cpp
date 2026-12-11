#include "onion_gguf/architectures/attention.hpp"
#include "ggml-cpu.h"

#include "ggml.h"

#include <cstdint>
#include <vector>

namespace onion_gguf {
namespace detail {

ggml_tensor* make_cpu_expert_weight(ggml_context* ctx,
                                    const TensorLocation& loc,
                                    const uint8_t* raw_ptr,
                                    bool decompress_to_l3,
                                    AlignedHostBuffer& l3_buf,
                                    std::vector<float>& row_tmp) {
    if (decompress_to_l3 && ggml_is_quantized(loc.type) && loc.type != GGML_TYPE_Q8_0 && loc.n_dims == 2) {
        const auto* traits = ggml_get_type_traits(loc.type);
        if (traits && traits->to_float) {
            const int64_t ne0 = loc.ne[0];
            const int64_t ne1 = loc.ne[1];
            const size_t src_row_bytes = ggml_row_size(loc.type, ne0);
            const auto* q8_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
            const bool use_q8_0 = (q8_cpu && q8_cpu->from_float &&
                                   (ne0 % ggml_blck_size(GGML_TYPE_Q8_0) == 0));
            const ggml_type dst_type = use_q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            const size_t dst_row_bytes = ggml_row_size(dst_type, ne0);
            const size_t dst_bytes = dst_row_bytes * static_cast<size_t>(ne1);
            if (l3_buf.capacity() < dst_bytes) {
                l3_buf = AlignedHostBuffer(align_up_size(dst_bytes, kDirectIoBlockSize), false);
            }
            if (row_tmp.size() < static_cast<size_t>(ne0)) {
                row_tmp.resize(static_cast<size_t>(ne0));
            }
            uint8_t* dst_base = l3_buf.data();
            for (int64_t r = 0; r < ne1; ++r) {
                traits->to_float(raw_ptr + static_cast<size_t>(r) * src_row_bytes, row_tmp.data(), ne0);
                if (use_q8_0) {
                    q8_cpu->from_float(row_tmp.data(), dst_base + static_cast<size_t>(r) * dst_row_bytes, ne0);
                } else {
                    ggml_fp32_to_fp16_row(
                        row_tmp.data(),
                        reinterpret_cast<ggml_fp16_t*>(dst_base + static_cast<size_t>(r) * dst_row_bytes),
                        ne0);
                }
            }
            ggml_tensor* t = ggml_new_tensor_2d(ctx, dst_type, ne0, ne1);
            t->data = l3_buf.data();
            return t;
        }
    }
    ggml_tensor* t = ggml_new_tensor(ctx, loc.type, loc.n_dims, loc.ne.data());
    t->data = const_cast<uint8_t*>(raw_ptr);
    return t;
}

ggml_tensor* build_hc_post(ggml_context* ctx,
                           int64_t n_embd,
                           int64_t hc_count,
                           ggml_tensor* h_res,
                           ggml_tensor* sub_out,
                           ggml_tensor* inj) {
    const int64_t hc_width = n_embd * hc_count;
    ggml_tensor* h_2d  = ggml_reshape_2d(ctx, h_res, n_embd, hc_count);
    ggml_tensor* y_2d  = ggml_reshape_2d(ctx, sub_out, n_embd, 1);
    ggml_tensor* w_2d  = ggml_reshape_2d(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, inj), 2.0f), 1, hc_count);
    ggml_tensor* y_rep = ggml_repeat(ctx, y_2d, h_2d);
    ggml_tensor* delta = ggml_mul(ctx, y_rep, w_2d);
    return ggml_reshape_1d(ctx, ggml_add(ctx, h_2d, delta), hc_width);
}

}  // namespace detail
}  // namespace onion_gguf
