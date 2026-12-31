#include "onion_gguf/runtime/pipeline.hpp"

#include "onion_gguf/architectures/attention.hpp"

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace onion_gguf {

using namespace detail;

void DoubleBufferedPipeline::mmap_warmup_loop(std::stop_token stoken) {
    if (!mmap_file_.valid() || mmap_file_.size() == 0) {
        return;
    }
    // Prefetch mmap() pages asynchronously via parallel IORING_OP_MADVISE batches (8 x 16 MiB)
    // so host_experts / ram_layers warm up from HDD/SSD without synchronous 4 KB page faults.
    IoUringMadviseQueue madv_queue(16);
    constexpr size_t kChunkBytes = 16ULL * 1024ULL * 1024ULL;
    constexpr size_t kBatchCount = 8;
    const size_t total = mmap_file_.size();
    uint8_t* base = const_cast<uint8_t*>(mmap_file_.data());
    std::vector<MadviseRegion> batch;
    batch.reserve(kBatchCount);

    for (size_t off = 0; off < total && !stoken.stop_requested(); ) {
        batch.clear();
        for (size_t b = 0; b < kBatchCount && off < total && !stoken.stop_requested(); ++b) {
            const size_t len = std::min(kChunkBytes, total - off);
            batch.push_back(MadviseRegion{base + off, len});
            off += len;
        }
        if (!batch.empty()) {
            madv_queue.advise_willneed_batch(batch);
        }
        if (!stoken.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}

void DoubleBufferedPipeline::load_resident_tensors() {
    const auto& residents = index_.resident_tensors();
    if (residents.empty()) {
        return;
    }

    bool has_explicit_output_weight = false;
    for (const auto& t : residents) {
        if (t.name == "output.weight") {
            has_explicit_output_weight = true;
            break;
        }
    }
    const bool logits_on_cpu = output_on_cpu_ || (embed_on_cpu_ && !has_explicit_output_weight);

    std::vector<const TensorLocation*> gpu_list;
    std::vector<const TensorLocation*> cpu_list;
    gpu_list.reserve(residents.size());
    for (const auto& t : residents) {
        const bool is_embd = (t.name == "token_embd.weight");
        const bool is_out  = (t.name == "output.weight");
        const bool is_out_norm = (t.name == "output_norm.weight") ||
                                 (t.name == "output_hc_norm.weight") ||
                                 (t.name == "output_hc_down.weight") ||
                                 (t.name == "output_hc_up.weight");
        if ((is_embd && embed_on_cpu_) || (is_out && output_on_cpu_)) {
            cpu_list.push_back(&t);
        } else if (is_out_norm && logits_on_cpu) {
            cpu_list.push_back(&t);
        } else {
            gpu_list.push_back(&t);
        }
    }

    // Always read VRAM-resident tensors via io_uring O_DIRECT + pinned staging so initial VRAM
    // uploads do not pollute the OS page cache.
    size_t max_io = kDirectIoBlockSize;
    for (const auto& t : residents) {
        max_io = std::max(max_io, t.aligned_size);
    }
    AlignedHostBuffer staging(max_io, is_cuda_ && allow_pinned_dma_);

    auto load_group = [&](ggml_backend_t target_backend,
                          const std::vector<const TensorLocation*>& group,
                          ggml_backend_buffer_ptr& out_buf,
                          ggml_context_ptr& out_ctx,
                          std::unordered_map<std::string, ggml_tensor*>& out_map) {
        if (group.empty()) {
            return;
        }
        const size_t align = std::max<size_t>(ggml_backend_get_alignment(target_backend), kMinVramTensorAlignment);
        size_t total_bytes = 0;
        for (const TensorLocation* t : group) {
            total_bytes += padded_tensor_vram_bytes(t->type, t->ne[0], t->raw_size, align);
        }
        total_bytes = align_up_size(std::max<size_t>(total_bytes, 4096), align);
        out_buf.reset(ggml_backend_alloc_buffer(target_backend, total_bytes));
        if (!out_buf) {
            throw std::runtime_error("DoubleBufferedPipeline: failed to allocate resident buffer");
        }

        ggml_init_params params{
            /*.mem_size   =*/ ggml_tensor_overhead() * (group.size() + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        out_ctx.reset(ggml_init(params));
        if (!out_ctx) {
            throw std::runtime_error("DoubleBufferedPipeline: ggml_init failed for resident tensors");
        }

        uint8_t* base_ptr = static_cast<uint8_t*>(ggml_backend_buffer_get_base(out_buf.get()));
        size_t cursor = 0;

        for (const TensorLocation* tloc : group) {
            ggml_tensor* tensor = ggml_new_tensor(out_ctx.get(), tloc->type, tloc->n_dims, tloc->ne.data());
            if (!tensor) {
                throw std::runtime_error("DoubleBufferedPipeline: ggml_new_tensor failed for " + tloc->name);
            }
            ggml_set_name(tensor, tloc->name.c_str());

            const size_t alloc_sz = ggml_backend_buffer_get_alloc_size(out_buf.get(), tensor);
            if (cursor + alloc_sz > total_bytes) {
                throw std::runtime_error("DoubleBufferedPipeline: resident buffer overflow");
            }
            tensor->buffer = out_buf.get();
            tensor->data   = base_ptr + cursor;
            if (ggml_backend_buffer_init_tensor(out_buf.get(), tensor) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("DoubleBufferedPipeline: init_tensor failed for " + tloc->name);
            }

            const ReadRequest req{tloc->aligned_offset, staging.data(), tloc->aligned_size, tloc->shard_idx};
            reader_.read_batch(std::span<const ReadRequest>(&req, 1));
            ggml_backend_tensor_set(tensor, staging.data() + tloc->head_pad, 0, tloc->raw_size);

            out_map.emplace(tloc->name, tensor);
            cursor = align_up_size(cursor + alloc_sz, align);
        }
    };

    load_group(compute_backend_.get(), gpu_list, resident_buf_, resident_meta_ctx_, resident_tensors_);
    ggml_backend_t cpu_be = cpu_fallback_backend_ ? cpu_fallback_backend_.get() : compute_backend_.get();
    load_group(cpu_be, cpu_list, cpu_resident_buf_, cpu_resident_meta_ctx_, cpu_resident_tensors_);
}

void DoubleBufferedPipeline::enqueue_prefetch(int layer_idx, size_t host_slot) {
    {
        std::lock_guard<std::mutex> lock(io_mtx_);
        io_queue_.push(IoTask{layer_idx, host_slot});
    }
    io_cv_.notify_one();
}

void DoubleBufferedPipeline::io_worker_loop(std::stop_token stoken) {
    while (!stoken.stop_requested()) {
        IoTask task{};
        {
            std::unique_lock<std::mutex> lock(io_mtx_);
            io_cv_.wait(lock, [&] {
                return io_stop_ || stoken.stop_requested() || !io_queue_.empty();
            });
            if (io_stop_ || stoken.stop_requested()) {
                return;
            }
            task = io_queue_.front();
            io_queue_.pop();
        }

        try {
            if (!host_pool_.acquire_for_read(task.host_slot)) {
                return;
            }
            const LayerPlan& plan = index_.layers().at(static_cast<size_t>(task.layer_idx));
            uint8_t* dst_base = host_pool_.slot_data(task.host_slot);

            std::vector<ReadRequest> reqs;
            reqs.reserve(plan.tensors.size());
            std::vector<size_t> offsets;
            offsets.reserve(plan.tensors.size());

            size_t cursor = 0;
            for (const auto& tloc : plan.tensors) {
                reqs.push_back(ReadRequest{
                    tloc.aligned_offset,
                    dst_base + cursor,
                    tloc.aligned_size,
                    tloc.shard_idx,
                });
                offsets.push_back(cursor);
                cursor += tloc.aligned_size;
            }

            const auto t0 = Clock::now();
            reader_.read_batch(reqs);
            const auto t1 = Clock::now();

            PinnedHostPool::SlotMetadata meta;
            meta.layer_idx           = task.layer_idx;
            meta.tensor_host_offsets = std::move(offsets);
            meta.nvme_read_ms        = elapsed_ms(t0, t1);
            meta.bytes_read          = cursor;

            host_pool_.mark_ready_for_dma(task.host_slot, std::move(meta));
        } catch (...) {
            std::lock_guard<std::mutex> lock(io_mtx_);
            io_error_ = std::current_exception();
            host_pool_.shutdown();
            return;
        }
    }
}

}  // namespace onion_gguf
