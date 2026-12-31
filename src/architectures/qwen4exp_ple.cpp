#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::fetch_ple_embedding(int32_t token_id,
                                                 int32_t pos,
                                                 std::vector<float>& out_ple_emb,
                                                 TelemetryReport& telemetry) {
    out_ple_emb.clear();
    const auto& hp = index_.hparams();
    if (!hp.has_ple()) {
        return;
    }
    const TensorLocation* ple_loc = index_.find_auxiliary_tensor("per_layer_token_embd.weight");
    if (!ple_loc) {
        return;
    }
    const int n_gram   = hp.ple_ngram_size;
    const int per_gram = hp.ple_heads_per_ngram;
    const int n_heads  = hp.ple_n_heads();
    const int head_dim = hp.ple_head_dim;
    if (n_gram < 2 || per_gram <= 0 || n_heads <= 0 || head_dim <= 0 ||
        hp.ple_layer_multipliers.size() < static_cast<size_t>(n_gram) ||
        hp.ple_head_offsets.size() < static_cast<size_t>(n_heads) ||
        hp.ple_head_vocab_sizes.size() < static_cast<size_t>(n_heads)) {
        return;
    }

    const int32_t eos = hp.ple_eos_token_id;
    const auto& cached = kv_cache_.cached_tokens();
    std::vector<int64_t> ctx_tok(static_cast<size_t>(n_gram), eos >= 0 ? eos : 0);
    ctx_tok[0] = static_cast<int64_t>(token_id);
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int32_t prev_pos = pos - s;
        const int32_t t = (!cut && prev_pos >= 0 && static_cast<size_t>(prev_pos) < cached.size())
                              ? cached[static_cast<size_t>(prev_pos)]
                              : -1;
        cut = cut || t < 0 || (eos >= 0 && t == eos);
        ctx_tok[static_cast<size_t>(s)] = cut ? static_cast<int64_t>(eos >= 0 ? eos : 0) : static_cast<int64_t>(t);
    }

    const size_t row_bytes = ggml_row_size(ple_loc->type, ple_loc->ne[0]);
    std::vector<ReadRequest> reqs;
    reqs.reserve(static_cast<size_t>(n_heads));
    std::vector<size_t> dst_offsets(static_cast<size_t>(n_heads), 0);
    std::vector<size_t> head_pads(static_cast<size_t>(n_heads), 0);

    size_t host_cursor = 0;
    uint8_t* base = ple_host_buf_.data();

    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx_tok[0]) * hp.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx_tok[static_cast<size_t>(j)]) *
                     hp.ple_layer_multipliers[static_cast<size_t>(j)];
        }
        const int h_base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h_i = h_base + g;
            const uint64_t v_sz = hp.ple_head_vocab_sizes[static_cast<size_t>(h_i)];
            const uint64_t h_off = hp.ple_head_offsets[static_cast<size_t>(h_i)];
            const uint64_t row_idx = (v_sz > 0 ? (mixed % v_sz) : 0) + h_off;

            const uint64_t raw_off = ple_loc->raw_file_offset + row_idx * row_bytes;
            const uint64_t aligned_off = align_down(raw_off, kDirectIoBlockSize);
            const size_t h_pad = static_cast<size_t>(raw_off - aligned_off);
            const size_t aligned_sz = align_up_size(h_pad + row_bytes, kDirectIoBlockSize);
            if (host_cursor + aligned_sz > ple_host_buf_.capacity()) {
                throw std::runtime_error("fetch_ple_embedding: ple_host_buf_ capacity exceeded");
            }
            dst_offsets[static_cast<size_t>(h_i)] = host_cursor;
            head_pads[static_cast<size_t>(h_i)]   = h_pad;
            reqs.push_back(ReadRequest{aligned_off, base + host_cursor, aligned_sz, ple_loc->shard_idx});
            host_cursor += aligned_sz;
        }
    }

    const auto io_t0 = Clock::now();
    reader_.read_batch(reqs);
    const auto io_t1 = Clock::now();
    telemetry.nvme_read_ms += elapsed_ms(io_t0, io_t1);
    telemetry.bytes_read_nvme += host_cursor;

    out_ple_emb.resize(static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim));
    const auto* traits = ggml_get_type_traits(ple_loc->type);
    for (int h_i = 0; h_i < n_heads; ++h_i) {
        const uint8_t* src = base + dst_offsets[static_cast<size_t>(h_i)] + head_pads[static_cast<size_t>(h_i)];
        float* dst = out_ple_emb.data() + static_cast<size_t>(h_i) * static_cast<size_t>(head_dim);
        if (ple_loc->type == GGML_TYPE_F32) {
            std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
        } else if (traits && traits->to_float) {
            traits->to_float(src, dst, head_dim);
        } else {
            throw std::runtime_error("fetch_ple_embedding: unsupported PLE quantization type");
        }
    }
}

}  // namespace onion_gguf
