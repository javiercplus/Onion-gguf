#include "onion_gguf/runtime/pipeline.hpp"
#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::run_token_step(int32_t token_id,
                                            int32_t pos,
                                            std::vector<float>& out_logits,
                                            TelemetryReport& telemetry) {
    run_embedding_step(token_id, {}, pos, out_logits, telemetry);
}

void DoubleBufferedPipeline::run_embedding_step(int32_t token_id,
                                                std::span<const float> external_embd,
                                                int32_t pos,
                                                std::vector<float>& out_logits,
                                                TelemetryReport& telemetry) {
    if (pos < 0 || static_cast<size_t>(pos) >= kv_cache_.ctx_size()) {
        throw std::out_of_range("DoubleBufferedPipeline::run_embedding_step: pos exceeds ctx_size");
    }
    if (external_embd.empty() && static_decode_.active) {
        run_static_decode_step(token_id, pos, out_logits, telemetry);
        return;
    }
    telemetry = TelemetryReport{};
    const auto wall_start = Clock::now();

    host_pool_.reset_all();
    std::vector<float> hidden;
    if (!external_embd.empty()) {
        prepare_external_embedding(external_embd, hidden);
    } else {
        embed_token(token_id, hidden);
    }

    std::vector<float> ple_emb;
    if (index_.hparams().has_ple() && token_id >= 0) {
        fetch_ple_embedding(token_id, pos, ple_emb, telemetry);
    }

    const int n_layers = index_.hparams().active_layer_count();
    const int first_disk_layer = static_cast<int>(vram_cache_.pinned_layer_count() + vram_cache_.ram_layer_count());
    if (first_disk_layer < n_layers) {
        enqueue_prefetch(first_disk_layer, static_cast<size_t>(first_disk_layer % 2));
    }

    for (int L = 0; L < n_layers; ++L) {
        const bool pinned = vram_cache_.is_pinned(L);
        const bool in_ram = vram_cache_.is_in_ram(L);
        const size_t cur_slot = static_cast<size_t>(L % 2);
        const LayerPlan& plan = index_.layers().at(static_cast<size_t>(L));
        if (plan.is_nextn) {
            continue;
        }

        if (!pinned && in_ram) {
            vram_ring_.wait_compute_done(cur_slot);
            if (ggml_backend_is_cpu(compute_backend_.get())) {
                vram_ring_.bind_layer_zero_copy(cur_slot, plan, vram_cache_.ram_tensor_ptrs(L));
            } else {
                vram_ring_.bind_layer(cur_slot, plan);

                const auto& ram_ptrs = vram_cache_.ram_tensor_ptrs(L);
                std::vector<const void*> staged_ptrs;
                const std::vector<const void*>* src_ptrs = &ram_ptrs;
                if (mmap_file_.valid() && host_pool_.all_pinned()) {
                    uint8_t* dst_base = host_pool_.slot_data(cur_slot);
                    size_t cursor = 0;
                    staged_ptrs.reserve(plan.tensors.size());
                    for (size_t ti = 0; ti < plan.tensors.size(); ++ti) {
                        const size_t sz = plan.tensors[ti].raw_size;
                        std::memcpy(dst_base + cursor, ram_ptrs[ti], sz);
                        staged_ptrs.push_back(dst_base + cursor);
                        cursor = align_up_size(cursor + sz, 64);
                    }
                    src_ptrs = &staged_ptrs;
                }

                const auto dma_t0 = Clock::now();
                ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
                vram_ring_.upload_slot_async_ptrs(cur_slot, xfer, plan, *src_ptrs);
                const auto dma_t1 = Clock::now();

                telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
                telemetry.bytes_transferred_pcie += plan.total_vram_bytes;
                vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
            }
        } else if (!pinned) {
            if (L + 1 < n_layers) {
                enqueue_prefetch(L + 1, static_cast<size_t>((L + 1) % 2));
            }

            PinnedHostPool::SlotMetadata meta;
            if (!host_pool_.acquire_for_dma(cur_slot, meta)) {
                std::lock_guard<std::mutex> lock(io_mtx_);
                if (io_error_) {
                    std::rethrow_exception(io_error_);
                }
                throw std::runtime_error("DoubleBufferedPipeline: aborted while waiting for host slot");
            }

            telemetry.nvme_read_ms += meta.nvme_read_ms;
            telemetry.bytes_read_nvme += meta.bytes_read;

            vram_ring_.wait_compute_done(cur_slot);
            vram_ring_.bind_layer(cur_slot, plan);

            const auto dma_t0 = Clock::now();
            ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
            vram_ring_.upload_slot_async(cur_slot, xfer, plan, host_pool_.slot_data(cur_slot), meta.tensor_host_offsets);
            const auto dma_t1 = Clock::now();

            telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
            telemetry.bytes_transferred_pcie += plan.total_vram_bytes;

            host_pool_.release_slot(cur_slot);
            vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
        }

        if (index_.hparams().is_qwen4exp()) {
            execute_qwen4exp_layer(L, pos, cur_slot, pinned, ple_emb, hidden, telemetry);
        } else if (plan.moe.is_moe) {
            execute_moe_layer(L, pos, cur_slot, pinned, hidden, telemetry);
        } else {
            const auto gpu_t0 = Clock::now();
            execute_dense_layer(L, pos, cur_slot, pinned, hidden);
            const auto gpu_t1 = Clock::now();
            telemetry.gpu_compute_ms += elapsed_ms(gpu_t0, gpu_t1);
        }
        ++telemetry.layers_executed;
    }

    compute_logits(hidden, out_logits);
    kv_cache_.record_token(token_id, pos);
    ++profiled_tokens_;
    if (expert_vram_count_ > 0 && expert_ram_count_ > 0 && (profiled_tokens_ % 32 == 0)) {
        const size_t total_hits = telemetry.expert_vram_hits + telemetry.expert_ram_hits;
        if (total_hits > 0 && (telemetry.expert_vram_hits * 4 < total_hits)) {
            rebalance_hot_experts(8, 2);
        }
    }
    const auto wall_end = Clock::now();

    telemetry.wall_token_ms = elapsed_ms(wall_start, wall_end);
    telemetry.effective_tokens_per_sec =
        telemetry.wall_token_ms > 0.0 ? (1000.0 / telemetry.wall_token_ms) : 0.0;

    const double sum_stages = telemetry.nvme_read_ms + telemetry.pcie_transfer_ms + telemetry.gpu_compute_ms;
    if (sum_stages > 0.0) {
        const double saved = std::max(0.0, sum_stages - telemetry.wall_token_ms);
        telemetry.overlap_efficiency_pct = (saved / sum_stages) * 100.0;
    }

    const size_t total_exps = telemetry.experts_loaded + telemetry.experts_skipped;
    if (total_exps > 0) {
        telemetry.moe_io_savings_pct =
            (static_cast<double>(telemetry.experts_skipped) / static_cast<double>(total_exps)) * 100.0;
    }
}

void DoubleBufferedPipeline::run_token_batch(std::span<const int32_t> token_ids,
                                             int32_t start_pos,
                                             std::vector<std::vector<float>>& out_logits,
                                             TelemetryReport& telemetry,
                                             bool only_last_logits) {
    static const std::unordered_map<size_t, std::vector<float>> kEmptyVisual;
    run_embedding_batch(token_ids, kEmptyVisual, 0, start_pos, out_logits, telemetry, only_last_logits);
}

void DoubleBufferedPipeline::run_embedding_batch(
    std::span<const int32_t> token_ids,
    const std::unordered_map<size_t, std::vector<float>>& visual_embeddings,
    size_t batch_offset,
    int32_t start_pos,
    std::vector<std::vector<float>>& out_logits,
    TelemetryReport& telemetry,
    bool only_last_logits) {
    const size_t B = token_ids.size();
    if (B == 0) {
        out_logits.clear();
        telemetry = TelemetryReport{};
        return;
    }
    if (start_pos < 0 || static_cast<size_t>(start_pos) + B > kv_cache_.ctx_size()) {
        throw std::out_of_range("DoubleBufferedPipeline::run_embedding_batch: batch exceeds ctx_size");
    }
    if (B == 1) {
        out_logits.resize(1);
        auto vit = visual_embeddings.find(batch_offset);
        if (vit != visual_embeddings.end()) {
            run_embedding_step(token_ids[0], vit->second, start_pos, out_logits[0], telemetry);
        } else {
            run_token_step(token_ids[0], start_pos, out_logits[0], telemetry);
        }
        return;
    }

    telemetry = TelemetryReport{};
    const auto wall_start = Clock::now();

    host_pool_.reset_all();
    std::vector<std::vector<float>> hiddens(B);
    std::vector<std::vector<float>> ple_embs(B);
    const size_t ple_dim = index_.hparams().has_ple()
                               ? static_cast<size_t>(index_.hparams().ple_n_heads()) *
                                     static_cast<size_t>(index_.hparams().ple_head_dim)
                               : 0;
    for (size_t b = 0; b < B; ++b) {
        auto vit = visual_embeddings.find(batch_offset + b);
        if (vit != visual_embeddings.end()) {
            prepare_external_embedding(vit->second, hiddens[b]);
        } else {
            embed_token(token_ids[b], hiddens[b]);
        }
        if (index_.hparams().has_ple()) {
            if (token_ids[b] >= 0) {
                fetch_ple_embedding(token_ids[b], start_pos + static_cast<int32_t>(b), ple_embs[b], telemetry);
            } else {
                ple_embs[b].assign(ple_dim, 0.0f);
            }
            kv_cache_.record_token(token_ids[b], start_pos + static_cast<int32_t>(b));
        }
    }

    const int n_layers = index_.hparams().active_layer_count();
    const int first_disk_layer = static_cast<int>(vram_cache_.pinned_layer_count() + vram_cache_.ram_layer_count());
    if (first_disk_layer < n_layers) {
        enqueue_prefetch(first_disk_layer, static_cast<size_t>(first_disk_layer % 2));
    }

    for (int L = 0; L < n_layers; ++L) {
        const bool pinned = vram_cache_.is_pinned(L);
        const bool in_ram = vram_cache_.is_in_ram(L);
        const size_t cur_slot = static_cast<size_t>(L % 2);
        const LayerPlan& plan = index_.layers().at(static_cast<size_t>(L));
        if (plan.is_nextn) {
            continue;
        }

        if (!pinned && in_ram) {
            vram_ring_.wait_compute_done(cur_slot);
            if (ggml_backend_is_cpu(compute_backend_.get())) {
                vram_ring_.bind_layer_zero_copy(cur_slot, plan, vram_cache_.ram_tensor_ptrs(L));
            } else {
                vram_ring_.bind_layer(cur_slot, plan);

                const auto& ram_ptrs = vram_cache_.ram_tensor_ptrs(L);
                std::vector<const void*> staged_ptrs;
                const std::vector<const void*>* src_ptrs = &ram_ptrs;
                if (mmap_file_.valid() && host_pool_.all_pinned()) {
                    uint8_t* dst_base = host_pool_.slot_data(cur_slot);
                    size_t cursor = 0;
                    staged_ptrs.reserve(plan.tensors.size());
                    for (size_t ti = 0; ti < plan.tensors.size(); ++ti) {
                        const size_t sz = plan.tensors[ti].raw_size;
                        std::memcpy(dst_base + cursor, ram_ptrs[ti], sz);
                        staged_ptrs.push_back(dst_base + cursor);
                        cursor = align_up_size(cursor + sz, 64);
                    }
                    src_ptrs = &staged_ptrs;
                }

                const auto dma_t0 = Clock::now();
                ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
                vram_ring_.upload_slot_async_ptrs(cur_slot, xfer, plan, *src_ptrs);
                const auto dma_t1 = Clock::now();

                telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
                telemetry.bytes_transferred_pcie += plan.total_vram_bytes;
                vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
            }
        } else if (!pinned) {
            if (L + 1 < n_layers) {
                enqueue_prefetch(L + 1, static_cast<size_t>((L + 1) % 2));
            }
            PinnedHostPool::SlotMetadata meta;
            if (!host_pool_.acquire_for_dma(cur_slot, meta)) {
                std::lock_guard<std::mutex> lock(io_mtx_);
                if (io_error_) {
                    std::rethrow_exception(io_error_);
                }
                throw std::runtime_error("DoubleBufferedPipeline::run_token_batch: aborted waiting for host slot");
            }
            telemetry.nvme_read_ms += meta.nvme_read_ms;
            telemetry.bytes_read_nvme += meta.bytes_read;

            vram_ring_.wait_compute_done(cur_slot);
            vram_ring_.bind_layer(cur_slot, plan);

            const auto dma_t0 = Clock::now();
            ggml_backend_t xfer = transfer_backend_ ? transfer_backend_.get() : compute_backend_.get();
            vram_ring_.upload_slot_async(cur_slot, xfer, plan, host_pool_.slot_data(cur_slot), meta.tensor_host_offsets);
            const auto dma_t1 = Clock::now();

            telemetry.pcie_transfer_ms += elapsed_ms(dma_t0, dma_t1);
            telemetry.bytes_transferred_pcie += plan.total_vram_bytes;

            host_pool_.release_slot(cur_slot);
            vram_ring_.wait_dma_done(cur_slot, compute_backend_.get());
        }

        if (index_.hparams().is_qwen4exp()) {
            execute_qwen4exp_layer_batch(L, start_pos, cur_slot, pinned, ple_embs, hiddens, telemetry);
        } else if (plan.moe.is_moe) {
            execute_moe_layer_batch(L, start_pos, cur_slot, pinned, hiddens, telemetry);
        } else {
            execute_dense_layer_batch(L, start_pos, cur_slot, pinned, hiddens, telemetry);
        }
        ++telemetry.layers_executed;
    }

    if (only_last_logits) {
        out_logits.resize(1);
        compute_logits(hiddens.back(), out_logits[0]);
        for (size_t b = 0; b < B; ++b) {
            kv_cache_.record_token(token_ids[b], start_pos + static_cast<int32_t>(b));
            ++profiled_tokens_;
        }
    } else {
        out_logits.resize(B);
        for (size_t b = 0; b < B; ++b) {
            compute_logits(hiddens[b], out_logits[b]);
            kv_cache_.record_token(token_ids[b], start_pos + static_cast<int32_t>(b));
            ++profiled_tokens_;
        }
    }

    const auto wall_end = Clock::now();
    telemetry.wall_token_ms = elapsed_ms(wall_start, wall_end);
    telemetry.effective_tokens_per_sec =
        telemetry.wall_token_ms > 0.0 ? (1000.0 * static_cast<double>(B) / telemetry.wall_token_ms) : 0.0;

    const size_t total_exps = telemetry.experts_loaded + telemetry.experts_skipped;
    if (total_exps > 0) {
        telemetry.moe_io_savings_pct =
            (static_cast<double>(telemetry.experts_skipped) / static_cast<double>(total_exps)) * 100.0;
    }
}

}  // namespace onion_gguf
