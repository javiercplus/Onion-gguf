#pragma once

#include "onion_gguf/memory/expert_tier_cache.hpp"
#include "onion_gguf/architectures/moe_router.hpp"
#include "onion_gguf/core/telemetry.hpp"
#include "onion_gguf/gguf/gguf_parser.hpp"
#include "onion_gguf/memory/io_uring_reader.hpp"
#include "onion_gguf/memory/kv_cache.hpp"
#include "onion_gguf/memory/memory_pool.hpp"
#include "onion_gguf/memory/recurrent_state.hpp"
#include "onion_gguf/memory/vram_layer_cache.hpp"
#include "onion_gguf/memory/vram_ring_buffer.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace onion_gguf {


enum class BackendPreference {
    Auto = 0,
    Cuda,
    Vulkan,
    Cpu,
};

enum class TierPolicy {
    Auto = 0,
    Vram,
    Ram,
    Disk,
};

enum class ExpertPreloadPolicy {
    Auto = 0,
    Vram,
    Ram,
    Disk,
    None,
};

enum class Tier2ComputePolicy { Auto = 0, Cpu, GpuStream };

struct PipelineConfig {
    std::string model_path;
    std::string mmproj_path;
    size_t vram_budget_mb = 3500;
    int64_t ram_budget_mb = -1;  // -1 = auto (up to 50% of MemAvailable), 0 = disabled
    TierPolicy weights_tier = TierPolicy::Auto;
    ExpertPreloadPolicy experts_preload = ExpertPreloadPolicy::Auto;
    size_t experts_preload_cap_mb = 0;  // 0 = uncapped within VRAM/RAM budgets
    size_t ctx_size = 4096;
    ggml_type kv_type = GGML_TYPE_COUNT;  // GGML_TYPE_COUNT = auto hardware-aware selection
    TierPolicy kv_offload = TierPolicy::Auto;
    KvOffloadMode kv_offload_mode = KvOffloadMode::Vram;  // Legacy/explicit override
    bool kv_offload_nvme = false;                         // Legacy alias for Disk
    std::string kv_offload_dir = "/tmp";
    bool use_gpu = true;
    int gpu_device = 0;
    BackendPreference backend = BackendPreference::Auto;
    bool flash_attn = true;
    bool pinned_dma = true;
    bool use_mmap = true;
    size_t hybrid_prefill_threshold = 32;  // >= N tokens runs RAM-resident MoE experts on CPU-AVX2
    size_t prefill_batch_size = 512;       // Physical prefill batch size (LM Studio parity: 512)
    size_t eval_batch_size = 2048;         // Logical evaluation batch size (LM Studio parity: 2048)
    size_t kv_checkpoints = 32;            // Context checkpoint stride in tokens (0 disables)
    size_t vram_headroom_mb = 250;         // safety margin for auto VRAM budget
    size_t ram_headroom_mb = 2048;         // safety margin for auto RAM budget
    size_t nvme_ring_mb = 0;               // NVMe staging ring size hint (0 = auto)
    Tier2ComputePolicy tier2_compute = Tier2ComputePolicy::Auto;
    bool fuse_moe_decode = true;
    bool verbose = false;
    bool quiet = false;
    int n_threads = 0;                   // 0 = auto-detect physical CPU cores (fallback: hw_concurrency / 2)
    size_t expert_profile_tokens = 128;  // 0 disables live hot-expert calibration
    std::string expert_map_load_path;
    std::string expert_map_save_path;
    bool dynamic_expert_cache = false;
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

    void run_embedding_step(int32_t token_id,
                            std::span<const float> external_embd,
                            int32_t pos,
                            std::vector<float>& out_logits,
                            TelemetryReport& telemetry);

    /**
     * Zero-D2H-logit greedy decode step on StaticDecodeGraph:
     * runs compute graph on GPU and reads back only the 4-byte argmax token ID.
     */
    [[nodiscard]] int32_t run_static_decode_greedy(int32_t token_id,
                                                   int32_t pos,
                                                   TelemetryReport* telemetry = nullptr);

    /**
     * Batched forward pass for speculative verification (n_tokens = K + 1).
     * Reuses each layer's non-expert weights once across the batch and unions
     * active MoE experts across all tokens in the batch so each expert tensor
     * is read from disk / transferred over PCIe at most once per layer.
     */
    void run_token_batch(std::span<const int32_t> token_ids,
                         int32_t start_pos,
                         std::vector<std::vector<float>>& out_logits,
                         TelemetryReport& telemetry,
                         bool only_last_logits = false);

    void run_embedding_batch(std::span<const int32_t> token_ids,
                             const std::unordered_map<size_t, std::vector<float>>& visual_embeddings,
                             size_t batch_offset,
                             int32_t start_pos,
                             std::vector<std::vector<float>>& out_logits,
                             TelemetryReport& telemetry,
                             bool only_last_logits = false);

    void reset_kv_cache() {
        kv_cache_.clear();
        recurrent_state_.clear();
    }
    [[nodiscard]] size_t match_kv_prefix(std::span<const int32_t> prompt_tokens) const noexcept {
        return kv_cache_.match_prefix(prompt_tokens);
    }
    void truncate_kv_cache(size_t new_pos) { kv_cache_.truncate_to(new_pos); }
    [[nodiscard]] size_t kv_cached_token_count() const noexcept {
        return kv_cache_.cached_tokens().size();
    }
    [[nodiscard]] bool has_recurrent_state() const noexcept {
        return recurrent_state_.vram_bytes() > 0;
    }
    [[nodiscard]] std::vector<uint8_t> export_recurrent_state() const {
        return recurrent_state_.export_snapshot();
    }
    void restore_recurrent_checkpoint(size_t pos, const std::vector<uint8_t>& rec_data) {
        kv_cache_.truncate_to(pos);
        if (recurrent_state_.vram_bytes() > 0) {
            recurrent_state_.import_snapshot(rec_data);
        }
    }
    [[nodiscard]] bool supports_kv_snapshot() const noexcept {
        return true;
    }
    [[nodiscard]] KvSnapshot export_kv_snapshot(size_t n_tokens) const {
        KvSnapshot snap = kv_cache_.export_prefix_snapshot(n_tokens);
        if (recurrent_state_.vram_bytes() > 0 && n_tokens == kv_cache_.cached_tokens().size()) {
            snap.recurrent_data = recurrent_state_.export_snapshot();
        }
        return snap;
    }
    void import_kv_snapshot(const KvSnapshot& snap, size_t n_tokens) {
        kv_cache_.import_prefix_snapshot(snap, n_tokens);
        if (recurrent_state_.vram_bytes() > 0) {
            if (!snap.recurrent_data.empty() && n_tokens == snap.tokens.size()) {
                recurrent_state_.import_snapshot(snap.recurrent_data);
            } else {
                recurrent_state_.clear();
            }
        }
    }

    [[nodiscard]] const GgufIndex& index() const noexcept { return index_; }
    [[nodiscard]] const char* backend_name() const noexcept {
        return ggml_backend_name(compute_backend_.get());
    }
    [[nodiscard]] std::string backend_device_info() const;
    [[nodiscard]] bool is_cuda_backend() const noexcept { return is_cuda_; }
    [[nodiscard]] bool is_host_dma_pinned() const noexcept { return host_pool_.all_pinned(); }
    [[nodiscard]] bool is_q8_kv_fast_path() const noexcept {
        return is_cuda_ && (kv_cache_.kv_type() == GGML_TYPE_Q8_0 || kv_cache_.kv_type() == GGML_TYPE_Q4_0);
    }
    [[nodiscard]] bool is_flash_attn_active() const noexcept { return flash_attn_active_; }
    [[nodiscard]] int n_threads() const noexcept { return n_threads_; }
    [[nodiscard]] ggml_threadpool_t cpu_threadpool() const noexcept { return cpu_threadpool_.get(); }
    [[nodiscard]] static int resolve_cpu_threads(int requested) noexcept;
    [[nodiscard]] bool is_io_uring_active() const noexcept { return reader_.is_io_uring_active(); }
    [[nodiscard]] bool is_direct_io() const noexcept { return reader_.is_direct_io(); }
    [[nodiscard]] bool is_mmap_active() const noexcept { return mmap_file_.valid(); }
    [[nodiscard]] bool expert_ram_mapped() const noexcept { return expert_cache_.ram_mapped(); }
    [[nodiscard]] size_t hybrid_prefill_threshold() const noexcept { return hybrid_prefill_threshold_; }
    [[nodiscard]] size_t prefill_batch_size() const noexcept { return prefill_batch_size_; }
    [[nodiscard]] size_t eval_batch_size() const noexcept { return eval_batch_size_; }
    [[nodiscard]] size_t kv_checkpoints() const noexcept { return kv_checkpoints_; }
    [[nodiscard]] bool is_verbose() const noexcept { return verbose_; }
    [[nodiscard]] size_t vram_usage_bytes() const noexcept { return total_vram_bytes_; }
    [[nodiscard]] size_t pinned_layers() const noexcept { return vram_cache_.pinned_layer_count(); }
    [[nodiscard]] size_t ram_layers() const noexcept { return vram_cache_.ram_layer_count(); }
    [[nodiscard]] size_t ram_layers_bytes() const noexcept { return vram_cache_.ram_bytes(); }
    [[nodiscard]] size_t kv_cache_vram_bytes() const noexcept { return kv_cache_.vram_bytes(); }
    [[nodiscard]] ggml_type kv_type() const noexcept { return kv_cache_.kv_type(); }
    [[nodiscard]] bool is_kv_type_auto() const noexcept { return kv_type_auto_; }
    [[nodiscard]] bool is_static_decode_active() const noexcept { return static_decode_.active; }
    [[nodiscard]] bool is_static_argmax_active() const noexcept {
        return static_decode_.active && static_decode_.argmax_t != nullptr;
    }
    [[nodiscard]] static ggml_type resolve_kv_type(const PipelineConfig& config,
                                                   ggml_backend_t backend,
                                                   const GgufIndex& idx,
                                                   size_t ring_slot_bytes) noexcept;
    [[nodiscard]] size_t recurrent_state_vram_bytes() const noexcept { return recurrent_state_.vram_bytes(); }
    [[nodiscard]] size_t kv_cache_ram_bytes() const noexcept { return kv_cache_.ram_bytes(); }
    [[nodiscard]] KvOffloadMode kv_offload_mode() const noexcept { return kv_cache_.offload_mode(); }
    [[nodiscard]] bool is_kv_ram_pinned() const noexcept { return kv_cache_.is_ram_pinned(); }
    [[nodiscard]] size_t ctx_size() const noexcept { return kv_cache_.ctx_size(); }
    [[nodiscard]] bool is_embed_on_cpu() const noexcept { return embed_on_cpu_; }
    [[nodiscard]] bool is_output_on_cpu() const noexcept { return output_on_cpu_; }
    [[nodiscard]] size_t resolved_ram_budget_bytes() const noexcept { return resolved_ram_budget_bytes_; }
    [[nodiscard]] size_t expert_vram_count() const noexcept { return expert_vram_count_; }
    [[nodiscard]] size_t expert_ram_count() const noexcept { return expert_ram_count_; }
    [[nodiscard]] size_t expert_total_count() const noexcept { return expert_total_count_; }
    [[nodiscard]] size_t expert_vram_bytes() const noexcept { return expert_vram_bytes_; }
    [[nodiscard]] size_t expert_ram_bytes() const noexcept { return expert_ram_bytes_; }
    [[nodiscard]] bool expert_ram_pinned() const noexcept { return expert_ram_pinned_; }
    [[nodiscard]] size_t profiled_tokens() const noexcept { return profiled_tokens_; }
    [[nodiscard]] size_t calibrated_tokens() const noexcept { return calibrated_tokens_; }
    [[nodiscard]] bool expert_map_loaded() const noexcept { return expert_map_loaded_; }

    // Re-populates ExpertTierCache VRAM/RAM slots in descending order of observed router activations.
    bool promote_hot_experts();
    // Swaps hot non-VRAM experts into cold VRAM slots in-place during idle gaps (zero VRAM realloc).
    size_t rebalance_hot_experts(size_t max_swaps = 32, uint64_t min_hit_margin = 2);
    [[nodiscard]] bool is_dynamic_expert_cache_enabled() const noexcept { return dynamic_expert_cache_; }
    [[nodiscard]] size_t total_expert_swaps() const noexcept { return total_expert_swaps_; }
    void save_expert_map(const std::string& path) const;

private:
    struct IoTask {
        int layer_idx = -1;
        size_t host_slot = 0;
    };

    static ggml_backend_ptr create_backend(const PipelineConfig& config);
    void load_resident_tensors();
    void enqueue_prefetch(int layer_idx, size_t host_slot);
    void io_worker_loop(std::stop_token stoken);
    void mmap_warmup_loop(std::stop_token stoken);

    void embed_token(int32_t token_id, std::vector<float>& out_hidden);
    void prepare_external_embedding(std::span<const float> ext_embd, std::vector<float>& out_hidden) const;
    void execute_dense_layer(int layer_idx, int32_t pos, size_t vram_slot, bool pinned, std::vector<float>& hidden);
    void execute_dense_layer_batch(int layer_idx, int32_t start_pos, size_t vram_slot, bool pinned,
                                   std::vector<std::vector<float>>& hiddens, TelemetryReport& telemetry);
    void execute_moe_layer(int layer_idx, int32_t pos, size_t vram_slot, bool pinned,
                           std::vector<float>& hidden, TelemetryReport& telemetry);
    void execute_moe_layer_batch(int layer_idx, int32_t start_pos, size_t vram_slot, bool pinned,
                                 std::vector<std::vector<float>>& hiddens, TelemetryReport& telemetry);
    void execute_qwen4exp_layer(int layer_idx, int32_t pos, size_t vram_slot, bool pinned,
                                const std::vector<float>& ple_emb, std::vector<float>& hidden,
                                TelemetryReport& telemetry);
    void execute_qwen4exp_layer_batch(int layer_idx, int32_t start_pos, size_t vram_slot, bool pinned,
                                      const std::vector<std::vector<float>>& ple_embs,
                                      std::vector<std::vector<float>>& hiddens, TelemetryReport& telemetry);
    void moe_apply_expert_batched(int eid,
                                  ggml_tensor* w_gate,
                                  ggml_tensor* w_up,
                                  ggml_tensor* w_down,
                                  const std::vector<std::pair<size_t, float>>& users,
                                  int64_t n_embd,
                                  float res_scale,
                                  ggml_tensor* gate_exps_b,
                                  ggml_tensor* up_exps_b,
                                  ggml_tensor* down_exps_b,
                                  bool use_oai_swiglu,
                                  float swiglu_limit,
                                  const std::vector<std::vector<float>>& ffn_in_bufs,
                                  std::vector<std::vector<float>>& accum,
                                  TelemetryReport& telemetry);

    void moe_ffn_forward(const std::string& prefix,
                         const LayerPlan& plan,
                         int64_t n_embd,
                         float res_scale,
                         const ExpertSelection& sel,
                         const std::vector<float>& h_buf,
                         const std::vector<float>& ffn_in_buf,
                         const std::vector<const ExpertTierCache::VramExpert*>& vram_hits,
                         const std::vector<const ExpertTierCache::RamExpert*>& ram_hits,
                         bool hybrid_cpu_ram_n1,
                         bool cpu_backend,
                         std::vector<float>& hidden,
                         TelemetryReport& telemetry);

    void moe_batch_experts(const std::string& prefix,
                           const LayerPlan& plan,
                           int layer_idx,
                           size_t B,
                           int64_t n_embd,
                           float res_scale,
                           const std::vector<ExpertSelection>& sels,
                           const std::vector<std::vector<float>>& h_bufs,
                           const std::vector<std::vector<float>>& ffn_in_bufs,
                           const std::vector<int>& vram_union,
                           const std::vector<int>& non_vram_union,
                           std::unordered_map<int, std::vector<std::pair<size_t, float>>>& expert_users,
                           bool pinned,
                           size_t vram_slot,
                           std::vector<std::vector<float>>& hiddens,
                           TelemetryReport& telemetry);

    void moe_apply_shared_expert_batch(const std::string& prefix,
                                       size_t B,
                                       int64_t n_embd,
                                       float res_scale,
                                       const std::vector<std::vector<float>>& ffn_in_bufs,
                                       std::vector<std::vector<float>>& accum,
                                       TelemetryReport& telemetry);

    void qwen4exp_ffn_forward(const std::string& prefix,
                              const LayerPlan& plan,
                              int64_t n_embd,
                              int64_t hc_count,
                              int64_t hc_width,
                              const std::vector<float>& h_ffn_mixed_buf,
                              const std::vector<float>& ffn_in_buf,
                              const std::vector<float>& ffn_inj_buf,
                              const ExpertSelection& sel,
                              const std::vector<const ExpertTierCache::VramExpert*>& vram_hits,
                              const std::vector<const ExpertTierCache::RamExpert*>& ram_hits,
                              bool hybrid_cpu_ram_n1,
                              bool cpu_backend,
                              std::vector<float>& hidden,
                              TelemetryReport& telemetry);

    void qwen4exp_batch_experts(const std::string& prefix,
                                const LayerPlan& plan,
                                int layer_idx,
                                size_t B,
                                int64_t n_embd,
                                int64_t hc_count,
                                const std::vector<std::vector<float>>& h_ffn_mixed_bufs,
                                const std::vector<std::vector<float>>& ffn_in_bufs,
                                const std::vector<std::vector<float>>& ffn_inj_bufs,
                                const std::vector<int>& vram_union,
                                const std::vector<int>& ram_union,
                                const std::vector<int>& stream_union,
                                std::unordered_map<int, std::vector<std::pair<size_t, float>>>& expert_users,
                                bool use_hybrid_cpu_moe,
                                bool pinned,
                                size_t vram_slot,
                                std::vector<std::vector<float>>& hiddens,
                                TelemetryReport& telemetry);

    void fetch_ple_embedding(int32_t token_id,
                             int32_t pos,
                             std::vector<float>& out_ple_emb,
                             TelemetryReport& telemetry);
    void compute_logits(const std::vector<float>& hidden, std::vector<float>& out_logits);

    ggml_backend_ptr compute_backend_;
    ggml_backend_ptr transfer_backend_;
    bool is_cuda_ = false;
    bool kv_type_auto_ = false;
    bool flash_attn_active_ = false;
    int gpu_device_ = 0;
    int n_threads_ = 1;
    GgufIndex index_;
    MappedFile mmap_file_;
    std::vector<MappedFile> extra_mmaps_;

    [[nodiscard]] const uint8_t* mmap_data_for_shard(uint32_t shard_idx) const noexcept {
        if (shard_idx == 0) return mmap_file_.data();
        const size_t idx = static_cast<size_t>(shard_idx - 1);
        return (idx < extra_mmaps_.size()) ? extra_mmaps_[idx].data() : mmap_file_.data();
    }
    [[nodiscard]] std::vector<const uint8_t*> mmap_shard_ptrs() const {
        std::vector<const uint8_t*> ptrs;
        ptrs.reserve(1 + extra_mmaps_.size());
        ptrs.push_back(mmap_file_.data());
        for (const auto& mf : extra_mmaps_) ptrs.push_back(mf.data());
        return ptrs;
    }
    IoUringReader reader_;
    PinnedHostPool host_pool_;
    VramRingBuffer vram_ring_;
    KvCache kv_cache_;
    RecurrentState recurrent_state_;
    std::vector<int> kv_layer_map_;
    VramLayerCache vram_cache_;
    ExpertTierCache expert_cache_;

    // Phase 3: Dedicated MoE active-expert staging (allocated only if model has MoE layers)
    AlignedHostBuffer moe_host_buf_;
    AlignedHostBuffer ple_host_buf_;
    VramRingBuffer moe_vram_buf_;
    size_t total_vram_bytes_ = 0;
    size_t resolved_ram_budget_bytes_ = 0;
    size_t expert_vram_count_ = 0;
    size_t expert_ram_count_ = 0;
    size_t expert_total_count_ = 0;
    size_t expert_vram_bytes_ = 0;
    size_t expert_ram_bytes_ = 0;
    bool expert_ram_pinned_ = false;
    size_t base_vram_bytes_ = 0;
    size_t expert_vram_budget_ = 0;
    size_t expert_ram_budget_ = 0;
    size_t expert_cap_bytes_ = 0;
    bool allow_pinned_dma_ = true;
    size_t hybrid_prefill_threshold_ = 32;
    size_t prefill_batch_size_ = 512;
    size_t eval_batch_size_ = 2048;
    size_t kv_checkpoints_ = 32;
    Tier2ComputePolicy tier2_compute_ = Tier2ComputePolicy::Auto;
    size_t nvme_ring_mb_ = 0;
    bool fuse_moe_decode_ = true;
    bool verbose_ = false;

    // Reusable 64B-aligned L3 scratchpad for Decompress-Once batch MoE weights (F16)
    AlignedHostBuffer moe_l3_gate_;
    AlignedHostBuffer moe_l3_up_;
    AlignedHostBuffer moe_l3_down_;
    std::vector<float> moe_dequant_row_tmp_;
    struct AtomicFreqRow {
        std::unique_ptr<std::atomic<uint64_t>[]> counts;
        size_t size = 0;
    };
    std::string expert_map_save_path_;
    std::vector<AtomicFreqRow> expert_freq_;
    bool dynamic_expert_cache_ = false;
    size_t total_expert_swaps_ = 0;
    size_t profiled_tokens_ = 0;
    size_t calibrated_tokens_ = 0;
    bool expert_map_loaded_ = false;

    ggml_context_ptr resident_meta_ctx_;
    ggml_backend_buffer_ptr resident_buf_;
    std::unordered_map<std::string, ggml_tensor*> resident_tensors_;

    // Optional host/CPU fallback for large embedding / lm_head tensors under tight --vram-budget
    bool embed_on_cpu_ = false;
    bool output_on_cpu_ = false;
    ggml_backend_ptr cpu_fallback_backend_;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> cpu_threadpool_{nullptr, &ggml_threadpool_free};
    ggml_gallocr_ptr cpu_graph_allocr_;
    ggml_context_ptr cpu_resident_meta_ctx_;
    ggml_backend_buffer_ptr cpu_resident_buf_;
    std::unordered_map<std::string, ggml_tensor*> cpu_resident_tensors_;

    struct StaticDecodeGraph {
        bool active = false;
        ggml_context_ptr ctx;
        ggml_gallocr_ptr allocr;
        ggml_cgraph* graph = nullptr;

        ggml_tensor* tok_id_t = nullptr;
        ggml_tensor* pos_t = nullptr;
        ggml_tensor* kq_mask_t = nullptr;
        ggml_tensor* kq_mask_swa_t = nullptr;
        ggml_tensor* logits_t = nullptr;
        ggml_tensor* argmax_t = nullptr;

        std::vector<ggml_fp16_t> mask_host;
        std::vector<ggml_fp16_t> mask_swa_host;
    };

    void build_static_decode_graph();
    void prepare_static_decode_inputs(int32_t token_id, int32_t pos);
    void run_static_decode_step(int32_t token_id,
                                int32_t pos,
                                std::vector<float>& out_logits,
                                TelemetryReport& telemetry);

    ggml_gallocr_ptr graph_allocr_;
    StaticDecodeGraph static_decode_;

    std::mutex io_mtx_;
    std::condition_variable io_cv_;
    std::queue<IoTask> io_queue_;
    bool io_stop_ = false;
    std::exception_ptr io_error_;
    std::jthread warmup_thread_;
    std::jthread io_thread_;
};

}  // namespace onion_gguf
