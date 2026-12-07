#include "onion_gguf/recurrent_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace onion_gguf {

RecurrentState::RecurrentState(ggml_backend_t backend, const GgufIndex& index) {
    const auto& hp = index.hparams();
    const auto& layers = index.layers();
    conv_states_.assign(layers.size(), nullptr);
    ssm_states_.assign(layers.size(), nullptr);

    if (hp.ssm_state_size <= 0 || hp.ssm_time_step_rank <= 0 || hp.ssm_conv_kernel <= 1) {
        return;
    }

    for (const auto& l : layers) {
        if (l.is_recurrent && !l.is_nextn) {
            ++recurrent_count_;
        }
    }
    if (recurrent_count_ == 0) {
        return;
    }

    const int64_t d_conv_hist = static_cast<int64_t>(hp.ssm_conv_kernel - 1);
    const int64_t conv_channels =
        2LL * static_cast<int64_t>(hp.ssm_group_count) * static_cast<int64_t>(hp.ssm_state_size) +
        static_cast<int64_t>(hp.ssm_inner_size);
    const int64_t s_v = static_cast<int64_t>(hp.ssm_state_size);
    const int64_t h_v = static_cast<int64_t>(hp.ssm_time_step_rank);

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), kMinVramTensorAlignment);
    const size_t ctx_mem = ggml_tensor_overhead() * (recurrent_count_ * 2ULL + 16ULL);
    meta_ctx_.reset(ggml_init({ctx_mem, nullptr, true}));
    if (!meta_ctx_) {
        throw std::runtime_error("RecurrentState: ggml_init failed");
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    size_t total = 0;

    for (size_t l = 0; l < layers.size(); ++l) {
        if (!layers[l].is_recurrent || layers[l].is_nextn) {
            continue;
        }
        ggml_tensor* cs = ggml_new_tensor_3d(meta_ctx_.get(), GGML_TYPE_F32, d_conv_hist, conv_channels, 1);
        ggml_tensor* ss = ggml_new_tensor_4d(meta_ctx_.get(), GGML_TYPE_F32, s_v, s_v, h_v, 1);
        if (!cs || !ss) {
            throw std::runtime_error("RecurrentState: tensor creation failed");
        }
        const std::string cn = "ssm.conv." + std::to_string(l);
        const std::string sn = "ssm.state." + std::to_string(l);
        ggml_set_name(cs, cn.c_str());
        ggml_set_name(ss, sn.c_str());

        conv_states_[l] = cs;
        ssm_states_[l]  = ss;
        total += align_up_size(ggml_backend_buft_get_alloc_size(buft, cs), align);
        total += align_up_size(ggml_backend_buft_get_alloc_size(buft, ss), align);
    }

    vram_bytes_ = align_up_size(total, align);
    vram_buffer_.reset(ggml_backend_alloc_buffer(backend, vram_bytes_));
    if (!vram_buffer_) {
        throw std::runtime_error("RecurrentState: ggml_backend_alloc_buffer failed");
    }
    ggml_backend_buffer_clear(vram_buffer_.get(), 0);

    uint8_t* base = static_cast<uint8_t*>(ggml_backend_buffer_get_base(vram_buffer_.get()));
    size_t cursor = 0;

    auto bind = [&](ggml_tensor* t) {
        const size_t sz = ggml_backend_buffer_get_alloc_size(vram_buffer_.get(), t);
        if (cursor + sz > vram_bytes_) {
            throw std::runtime_error("RecurrentState: VRAM buffer overflow");
        }
        t->buffer = vram_buffer_.get();
        t->data   = base + cursor;
        if (ggml_backend_buffer_init_tensor(vram_buffer_.get(), t) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("RecurrentState: init_tensor failed");
        }
        cursor = align_up_size(cursor + sz, align);
    };

    for (size_t l = 0; l < layers.size(); ++l) {
        if (conv_states_[l] != nullptr) {
            bind(conv_states_[l]);
            bind(ssm_states_[l]);
        }
    }
}

void RecurrentState::clear() {
    if (vram_buffer_) {
        ggml_backend_buffer_clear(vram_buffer_.get(), 0);
    }
}

ggml_tensor* RecurrentState::conv_state(int layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= conv_states_.size()) {
        return nullptr;
    }
    return conv_states_[static_cast<size_t>(layer_idx)];
}

ggml_tensor* RecurrentState::ssm_state(int layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= ssm_states_.size()) {
        return nullptr;
    }
    return ssm_states_[static_cast<size_t>(layer_idx)];
}

}  // namespace onion_gguf
