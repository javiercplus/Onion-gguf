#pragma once

#include "onion_gguf/gguf_parser.hpp"
#include "onion_gguf/io_uring_reader.hpp"
#include "onion_gguf/kv_cache.hpp"
#include "onion_gguf/memory_pool.hpp"
#include "onion_gguf/vram_layer_cache.hpp"
#include "onion_gguf/vram_ring_buffer.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace onion_gguf {

struct TelemetryReport {
    double nvme_read_ms = 0.0;
    double pcie_transfer_ms = 0.0;
    double gpu_compute_ms = 0.0;
    double wall_token_ms = 0.0;
    double effective_tokens_per_sec = 0.0;
    double overlap_efficiency_pct = 0.0;
    size_t layers_executed = 0;
    size_t bytes_read_nvme = 0;
    size_t bytes_transferred_pcie = 0;

    // Phase 3: MoE sparse streaming metrics
    size_t experts_loaded = 0;
    size_t experts_skipped = 0;
    double moe_io_savings_pct = 0.0;
};

enum class BackendPreference {
    Auto = 0,
    Cuda,
    Vulkan,
    Cpu,
};

struct PipelineConfig {
    std::string model_path;
    size_t vram_budget_mb = 3500;
    size_t ctx_size = 4096;
    ggml_type kv_type = GGML_TYPE_F16;
    KvOffloadMode kv_offload_mode = KvOffloadMode::Vram;
    bool kv_offload_nvme = false;
    std::string kv_offload_dir = "/tmp";
    bool use_gpu = true;
    int gpu_device = 0;
    BackendPreference backend = BackendPreference::Auto;
    bool flash_attn = true;
};

/**
 * Asynchronous Double-Buffered Inference Pipeline (Dense + MoE Sparse Expert Streaming).
 * Overlaps NVMe io_uring reads + PCIe DMA uploads for Layer[i+1]
 * with ggml compute graph execution for Layer[i], and streams only top-k
 * active experts per MoE layer after evaluating the resident router.
 */
class DoubleBufferedPipeline {
public:
    explicit DoubleBufferedPipeline(const PipelineConfig& config);
    ~DoubleBufferedPipeline();

    DoubleBufferedPipeline(const DoubleBufferedPipeline&) = delete;
    DoubleBufferedPipeline& operator=(const DoubleBufferedPipeline&) = delete;

    void run_token_step(int32_t token_id,
                        int32_t pos,
                        std::vector<float>& out_logits,
                        TelemetryReport& telemetry);

    void reset_kv_cache() { kv_cache_.clear(); }
    [[nodiscard]] size_t match_kv_prefix(std::span<const int32_t> prompt_tokens) const noexcept {
        return kv_cache_.match_prefix(prompt_tokens);
    }
    void truncate_kv_cache(size_t new_pos) { kv_cache_.truncate_to(new_pos); }
    [[nodiscard]] size_t kv_cached_token_count() const noexcept {
        return kv_cache_.cached_tokens().size();
    }

    [[nodiscard]] const GgufIndex& index() const noexcept { return index_; }
    [[nodiscard]] const char* backend_name() const noexcept {
        return ggml_backend_name(compute_backend_.get());
    }
    [[nodiscard]] std::string backend_device_info() const;
    [[nodiscard]] bool is_cuda_backend() const noexcept { return is_cuda_; }
    [[nodiscard]] bool is_host_dma_pinned() const noexcept { return host_pool_.all_pinned(); }
    [[nodiscard]] bool is_q8_kv_fast_path() const noexcept {
        return is_cuda_ && kv_cache_.kv_type() == GGML_TYPE_Q8_0;
    }
    [[nodiscard]] bool is_flash_attn_active() const noexcept { return flash_attn_active_; }
    [[nodiscard]] bool is_io_uring_active() const noexcept { return reader_.is_io_uring_active(); }
    [[nodiscard]] bool is_direct_io() const noexcept { return reader_.is_direct_io(); }
    [[nodiscard]] size_t vram_usage_bytes() const noexcept { return total_vram_bytes_; }
    [[nodiscard]] size_t pinned_layers() const noexcept { return vram_cache_.pinned_layer_count(); }
    [[nodiscard]] size_t kv_cache_vram_bytes() const noexcept { return kv_cache_.vram_bytes(); }
    [[nodiscard]] size_t kv_cache_ram_bytes() const noexcept { return kv_cache_.ram_bytes(); }
    [[nodiscard]] KvOffloadMode kv_offload_mode() const noexcept { return kv_cache_.offload_mode(); }
    [[nodiscard]] bool is_kv_ram_pinned() const noexcept { return kv_cache_.is_ram_pinned(); }
    [[nodiscard]] size_t ctx_size() const noexcept { return kv_cache_.ctx_size(); }
    [[nodiscard]] bool is_embed_on_cpu() const noexcept { return embed_on_cpu_; }
    [[nodiscard]] bool is_output_on_cpu() const noexcept { return output_on_cpu_; }

private:
    struct IoTask {
        int layer_idx = -1;
        size_t host_slot = 0;
    };

    static ggml_backend_ptr create_backend(const PipelineConfig& config);
    void load_resident_tensors();
    void enqueue_prefetch(int layer_idx, size_t host_slot);
    void io_worker_loop(std::stop_token stoken);

    void embed_token(int32_t token_id, std::vector<float>& out_hidden);
    void execute_dense_layer(int layer_idx, int32_t pos, size_t vram_slot, bool pinned, std::vector<float>& hidden);
    void execute_moe_layer(int layer_idx,
                           int32_t pos,
                           size_t vram_slot,
                           bool pinned,
                           std::vector<float>& hidden,
                           TelemetryReport& telemetry);
    void compute_logits(const std::vector<float>& hidden, std::vector<float>& out_logits);

    ggml_backend_ptr compute_backend_;
    ggml_backend_ptr transfer_backend_;
    bool is_cuda_ = false;
    bool flash_attn_active_ = false;
    int gpu_device_ = 0;
    GgufIndex index_;
    IoUringReader reader_;
    PinnedHostPool host_pool_;
    VramRingBuffer vram_ring_;
    KvCache kv_cache_;
    VramLayerCache vram_cache_;

    // Phase 3: Dedicated MoE active-expert staging (allocated only if model has MoE layers)
    AlignedHostBuffer moe_host_buf_;
    VramRingBuffer moe_vram_buf_;
    size_t total_vram_bytes_ = 0;

    ggml_context_ptr resident_meta_ctx_;
    ggml_backend_buffer_ptr resident_buf_;
    std::unordered_map<std::string, ggml_tensor*> resident_tensors_;

    // Optional host/CPU fallback for large embedding / lm_head tensors under tight --vram-budget
    bool embed_on_cpu_ = false;
    bool output_on_cpu_ = false;
    ggml_backend_ptr cpu_fallback_backend_;
    ggml_gallocr_ptr cpu_graph_allocr_;
    ggml_context_ptr cpu_resident_meta_ctx_;
    ggml_backend_buffer_ptr cpu_resident_buf_;
    std::unordered_map<std::string, ggml_tensor*> cpu_resident_tensors_;

    ggml_gallocr_ptr graph_allocr_;

    std::mutex io_mtx_;
    std::condition_variable io_cv_;
    std::queue<IoTask> io_queue_;
    bool io_stop_ = false;
    std::exception_ptr io_error_;
    std::jthread io_thread_;
};

}  // namespace onion_gguf
