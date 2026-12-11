#include "onion_gguf/memory/recurrent_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace onion_gguf {

RecurrentState::RecurrentState(ggml_backend_t backend, const GgufIndex& index) {
    const auto& hp = index.hparams();
    const auto& layers = index.layers();
    conv_states_.assign(layers.size(), nullptr);
    ssm_states_.assign(layers.size(), nullptr);
    ple_conv_states_.assign(layers.size(), nullptr);

    size_t ple_count = 0;
    const int64_t ple_hist = (hp.ple_conv_kernel > 1 && hp.ple_ngram_size > 0)
                                 ? static_cast<int64_t>(hp.ple_conv_kernel - 1) * static_cast<int64_t>(hp.ple_ngram_size)
                                 : 0;
    const int64_t hc_width = static_cast<int64_t>(hp.n_embd) * static_cast<int64_t>(std::max(1, hp.hc_count));

    const bool is_kda = hp.is_bailingmoe3();
    const int64_t kda_head_dim =
        hp.kda_head_dim > 0
            ? static_cast<int64_t>(hp.kda_head_dim)
            : (hp.key_length > 0 ? static_cast<int64_t>(hp.key_length)
                                 : (hp.n_head > 0 ? static_cast<int64_t>(hp.n_embd / hp.n_head) : 0));
    const int64_t kda_d_inner = static_cast<int64_t>(hp.n_head) * kda_head_dim;
    const bool has_kda = is_kda && kda_head_dim > 0 && hp.n_head > 0;
    const bool has_ssm = has_kda || (hp.ssm_state_size > 0 && hp.ssm_time_step_rank > 0 && hp.ssm_conv_kernel > 1);
    for (const auto& l : layers) {
        if (l.is_nextn) {
            continue;
        }
        if (has_ssm && l.is_recurrent) {
            ++recurrent_count_;
        }
        if (ple_hist > 0 && l.is_ple) {
            ++ple_count;
        }
    }
    if (recurrent_count_ == 0 && ple_count == 0) {
        return;
    }

    const int64_t conv_kernel = hp.ssm_conv_kernel > 1 ? static_cast<int64_t>(hp.ssm_conv_kernel) : 4;
    const int64_t d_conv_hist = std::max<int64_t>(1, conv_kernel - 1);
    const int64_t conv_channels =
        has_kda
            ? (3LL * kda_d_inner)
            : (2LL * static_cast<int64_t>(hp.ssm_group_count) * static_cast<int64_t>(hp.ssm_state_size) +
               static_cast<int64_t>(hp.ssm_inner_size));
    const int64_t s_v = has_kda ? kda_head_dim : static_cast<int64_t>(hp.ssm_state_size);
    const int64_t h_v = has_kda ? static_cast<int64_t>(hp.n_head) : static_cast<int64_t>(hp.ssm_time_step_rank);
    // Mamba-2 (granitemoehybrid): ssm_state is [d_state, head_dim, n_head, 1]; Gated-DeltaNet/KDA: [s_v, s_v, h_v, 1]
    const int64_t s_dim1 = (!has_kda && hp.is_mamba2_hybrid() && h_v > 0 && hp.ssm_inner_size > 0)
                               ? (static_cast<int64_t>(hp.ssm_inner_size) / h_v)
                               : s_v;

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(backend), kMinVramTensorAlignment);
    const size_t ctx_mem = ggml_tensor_overhead() * (recurrent_count_ * 2ULL + ple_count + 16ULL);
    meta_ctx_.reset(ggml_init({ctx_mem, nullptr, true}));
    if (!meta_ctx_) {
        throw std::runtime_error("RecurrentState: ggml_init failed");
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    size_t total = 0;

    for (size_t l = 0; l < layers.size(); ++l) {
        if (layers[l].is_nextn) {
            continue;
        }
        if (has_ssm && layers[l].is_recurrent) {
            ggml_tensor* cs = ggml_new_tensor_3d(meta_ctx_.get(), GGML_TYPE_F32, d_conv_hist, conv_channels, 1);
            ggml_tensor* ss = ggml_new_tensor_4d(meta_ctx_.get(), GGML_TYPE_F32, s_v, s_dim1, h_v, 1);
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
        if (ple_hist > 0 && layers[l].is_ple) {
            ggml_tensor* ps = ggml_new_tensor_3d(meta_ctx_.get(), GGML_TYPE_F32, ple_hist, hc_width, 1);
            if (!ps) {
                throw std::runtime_error("RecurrentState: PLE conv state creation failed");
            }
            const std::string pn = "ple.conv." + std::to_string(l);
            ggml_set_name(ps, pn.c_str());
            ple_conv_states_[l] = ps;
            total += align_up_size(ggml_backend_buft_get_alloc_size(buft, ps), align);
        }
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
        if (ple_conv_states_[l] != nullptr) {
            bind(ple_conv_states_[l]);
        }
    }
}

void RecurrentState::clear() {
    if (vram_buffer_) {
        ggml_backend_buffer_clear(vram_buffer_.get(), 0);
    }
}

std::vector<uint8_t> RecurrentState::export_snapshot() const {
    if (!vram_buffer_ || vram_bytes_ == 0) {
        return {};
    }
    size_t total = 0;
    auto add_sz = [&](const std::vector<ggml_tensor*>& vec) {
        for (ggml_tensor* t : vec) {
            if (t) total += ggml_nbytes(t);
        }
    };
    add_sz(conv_states_);
    add_sz(ssm_states_);
    add_sz(ple_conv_states_);

    std::vector<uint8_t> out(total);
    size_t off = 0;
    auto copy_out = [&](const std::vector<ggml_tensor*>& vec) {
        for (ggml_tensor* t : vec) {
            if (!t) continue;
            const size_t n = ggml_nbytes(t);
            ggml_backend_tensor_get(t, out.data() + off, 0, n);
            off += n;
        }
    };
    copy_out(conv_states_);
    copy_out(ssm_states_);
    copy_out(ple_conv_states_);
    return out;
}

void RecurrentState::import_snapshot(const std::vector<uint8_t>& snap) {
    if (!vram_buffer_ || vram_bytes_ == 0) {
        return;
    }
    size_t expected = 0;
    auto add_sz = [&](const std::vector<ggml_tensor*>& vec) {
        for (ggml_tensor* t : vec) {
            if (t) expected += ggml_nbytes(t);
        }
    };
    add_sz(conv_states_);
    add_sz(ssm_states_);
    add_sz(ple_conv_states_);
    if (snap.size() != expected) {
        clear();
        return;
    }
    size_t off = 0;
    auto copy_in = [&](const std::vector<ggml_tensor*>& vec) {
        for (ggml_tensor* t : vec) {
            if (!t) continue;
            const size_t n = ggml_nbytes(t);
            ggml_backend_tensor_set(t, snap.data() + off, 0, n);
            off += n;
        }
    };
    copy_in(conv_states_);
    copy_in(ssm_states_);
    copy_in(ple_conv_states_);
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

ggml_tensor* RecurrentState::ple_conv_state(int layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= ple_conv_states_.size()) {
        return nullptr;
    }
    return ple_conv_states_[static_cast<size_t>(layer_idx)];
}

}  // namespace onion_gguf
