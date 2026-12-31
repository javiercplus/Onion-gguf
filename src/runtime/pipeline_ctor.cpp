#include "onion_gguf/runtime/pipeline.hpp"

#include "onion_gguf/architectures/attention.hpp"
#include "onion_gguf/core/hardware_probe.hpp"
#include "onion_gguf/runtime/pipeline_support.hpp"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>

namespace onion_gguf {

using namespace detail;

namespace {

size_t resolve_ram_budget_bytes_cfg(const PipelineConfig& config) noexcept {
    if (config.ram_budget_mb == 0) {
        return 0;
    }
    if (config.ram_budget_mb > 0) {
        return static_cast<size_t>(config.ram_budget_mb) * 1024ULL * 1024ULL;
    }
    const size_t available = detect_available_ram_bytes();
    const size_t headroom = config.ram_headroom_mb * 1024ULL * 1024ULL;
    return available > headroom ? (available - headroom) : (available / 2ULL);
}

}  // namespace

DoubleBufferedPipeline::DoubleBufferedPipeline(const PipelineConfig& config)
    : compute_backend_(create_backend(config))
    , is_cuda_(backend_is_cuda(compute_backend_.get()))
    , kv_type_auto_(config.kv_type == GGML_TYPE_COUNT)
    , gpu_device_(config.gpu_device)
    , n_threads_(resolve_cpu_threads(config.n_threads))
    , index_(GgufIndex::load(config.model_path,
                             std::max<size_t>(ggml_backend_get_alignment(compute_backend_.get()), kMinVramTensorAlignment)))
    , mmap_file_(config.use_mmap ? MappedFile::open_readonly(config.model_path) : MappedFile())
    , reader_(index_.shard_paths(), 64)
    , host_pool_(2, std::max<size_t>({index_.max_layer_io_bytes(), kDirectIoBlockSize,
                                    config.nvme_ring_mb > 0
                                        ? (config.nvme_ring_mb * 1024ULL * 1024ULL / 2ULL)
                                        : 0}),
                 is_cuda_ && config.pinned_dma)
    , vram_ring_(compute_backend_.get(), 2, std::max<size_t>(index_.max_layer_vram_bytes(), 4096))
    , kv_cache_(compute_backend_.get(),
                count_kv_attention_layers(index_),
                infer_kv_dim(index_),
                config.ctx_size,
                resolve_kv_type(config, compute_backend_.get(), index_, vram_ring_.slot_bytes()),
                resolve_kv_offload_mode(
                    config, compute_backend_.get(), index_,
                    resolve_kv_type(config, compute_backend_.get(), index_, vram_ring_.slot_bytes()),
                    vram_ring_.slot_bytes(), resolve_ram_budget_bytes_cfg(config)),
                config.kv_offload_dir,
                config.pinned_dma)
    , recurrent_state_(compute_backend_.get(), index_)
    , moe_host_buf_(index_.max_moe_active_io_bytes() > 0
                        ? AlignedHostBuffer(index_.max_moe_active_io_bytes(), is_cuda_ && config.pinned_dma)
                        : AlignedHostBuffer())
    , ple_host_buf_(index_.hparams().has_ple() && index_.find_auxiliary_tensor("per_layer_token_embd.weight") != nullptr
                        ? AlignedHostBuffer(static_cast<size_t>(index_.hparams().ple_n_heads()) * 2ULL * kDirectIoBlockSize, false)
                        : AlignedHostBuffer())
    , moe_vram_buf_(compute_backend_.get(),
                    index_.max_moe_active_vram_bytes() > 0 ? 1 : 0,
                    index_.max_moe_active_vram_bytes())
    , graph_allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(compute_backend_.get()))) {
    if (!graph_allocr_) {
        throw std::runtime_error("DoubleBufferedPipeline: ggml_gallocr_new failed");
    }
    if (config.use_mmap && index_.shard_count() > 1) {
        const auto& sp = index_.shard_paths();
        extra_mmaps_.reserve(sp.size() - 1);
        for (size_t s = 1; s < sp.size(); ++s) {
            extra_mmaps_.push_back(MappedFile::open_readonly(sp[s]));
        }
    }

    flash_attn_active_ =
        config.flash_attn && probe_flash_attn_support(compute_backend_.get(), index_, kv_cache_.kv_type());

    const size_t align = std::max<size_t>(ggml_backend_get_alignment(compute_backend_.get()), kMinVramTensorAlignment);
    size_t embd_vram_bytes = 0;
    size_t output_vram_bytes = 0;
    for (const auto& t : index_.resident_tensors()) {
        const size_t sz = padded_tensor_vram_bytes(t.type, t.ne[0], t.raw_size, align);
        if (t.name == "token_embd.weight") {
            embd_vram_bytes += sz;
        } else if (t.name == "output.weight") {
            output_vram_bytes += sz;
        }
    }

    kv_layer_map_.assign(index_.layers().size(), -1);
    {
        int kv_idx = 0;
        for (size_t l = 0; l < index_.layers().size(); ++l) {
            if (!index_.layers()[l].is_nextn && !index_.layers()[l].is_recurrent) {
                kv_layer_map_[l] = kv_idx++;
            }
        }
    }

    const size_t budget_bytes = config.vram_budget_mb * 1024ULL * 1024ULL;
    size_t gpu_resident_bytes = index_.resident_vram_bytes();
    const size_t non_resident_base =
        2 * vram_ring_.slot_bytes() +
        kv_cache_.vram_bytes() +
        recurrent_state_.vram_bytes() +
        (moe_vram_buf_.num_slots() > 0 ? moe_vram_buf_.slot_bytes() : 0);

    size_t base_vram = gpu_resident_bytes + non_resident_base;
    if (budget_bytes > 0 && base_vram > budget_bytes && embd_vram_bytes > 0) {
        embed_on_cpu_ = true;
        gpu_resident_bytes = (gpu_resident_bytes >= embd_vram_bytes)
                                 ? (gpu_resident_bytes - embd_vram_bytes)
                                 : 0;
        base_vram = gpu_resident_bytes + non_resident_base;
    }
    if (budget_bytes > 0 && base_vram > budget_bytes && output_vram_bytes > 0) {
        output_on_cpu_ = true;
        gpu_resident_bytes = (gpu_resident_bytes >= output_vram_bytes)
                                 ? (gpu_resident_bytes - output_vram_bytes)
                                 : 0;
        base_vram = gpu_resident_bytes + non_resident_base;
    }

    if (budget_bytes > 0 && base_vram > budget_bytes) {
        throw std::runtime_error("DoubleBufferedPipeline: required base VRAM (" +
                                 std::to_string(base_vram / (1024 * 1024)) +
                                 " MiB) exceeds --vram-budget (" +
                                 std::to_string(config.vram_budget_mb) + " MiB)");
    }

    if ((embed_on_cpu_ || output_on_cpu_) && !ggml_backend_is_cpu(compute_backend_.get())) {
        cpu_fallback_backend_.reset(ggml_backend_cpu_init());
        if (!cpu_fallback_backend_) {
            throw std::runtime_error("DoubleBufferedPipeline: failed to initialize CPU fallback backend");
        }
        ggml_backend_cpu_set_n_threads(cpu_fallback_backend_.get(), n_threads_);
        cpu_graph_allocr_.reset(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_fallback_backend_.get())));
        if (!cpu_graph_allocr_) {
            throw std::runtime_error("DoubleBufferedPipeline: failed to create CPU fallback gallocr");
        }
    }

    if (ggml_backend_is_cpu(compute_backend_.get()) || cpu_fallback_backend_ != nullptr) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads_);
        tpp.poll = 100;
        cpu_threadpool_.reset(ggml_threadpool_new(&tpp));
        if (cpu_threadpool_) {
            if (ggml_backend_is_cpu(compute_backend_.get())) {
                ggml_backend_cpu_set_threadpool(compute_backend_.get(), cpu_threadpool_.get());
            }
            if (cpu_fallback_backend_ != nullptr) {
                ggml_backend_cpu_set_threadpool(cpu_fallback_backend_.get(), cpu_threadpool_.get());
            }
        }
    }

    resolved_ram_budget_bytes_ = resolve_ram_budget_bytes_cfg(config);

    // Reserve ~64 MiB for MoE compute scratch (or ~256 MiB for dense)
    const size_t max_headroom = (index_.hparams().n_experts > 0) ? (64ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);
    const size_t scratch_headroom = std::min<size_t>(max_headroom, budget_bytes / 8);
    const size_t leftover_vram = (budget_bytes > base_vram + scratch_headroom)
                                     ? (budget_bytes - base_vram - scratch_headroom)
                                     : 0;

    // Non-expert layer 3-tier placement policy (--weights-tier: VRAM -> Pinned RAM -> io_uring Disk)
    const size_t weights_pin_budget =
        (config.weights_tier == TierPolicy::Disk || config.weights_tier == TierPolicy::Ram)
            ? 0
            : leftover_vram;
    const size_t ram_after_kv =
        (resolved_ram_budget_bytes_ > kv_cache_.ram_bytes())
            ? (resolved_ram_budget_bytes_ - kv_cache_.ram_bytes())
            : 0;
    const size_t weights_ram_budget =
        (config.weights_tier == TierPolicy::Disk || config.weights_tier == TierPolicy::Vram)
            ? 0
            : ram_after_kv;
    vram_cache_ = VramLayerCache(compute_backend_.get(), index_, reader_,
                                 weights_pin_budget, weights_ram_budget, is_cuda_ && config.pinned_dma,
                                 mmap_shard_ptrs());

    // 3-tier MoE expert preloading (--experts-preload + --experts-preload-cap)
    const size_t vram_after_weights =
        (leftover_vram > vram_cache_.vram_bytes()) ? (leftover_vram - vram_cache_.vram_bytes()) : 0;
    const size_t ram_after_weights =
        (ram_after_kv > vram_cache_.ram_bytes()) ? (ram_after_kv - vram_cache_.ram_bytes()) : 0;

    size_t exp_vram_budget = 0;
    size_t exp_ram_budget = 0;
    switch (config.experts_preload) {
        case ExpertPreloadPolicy::Auto:
            exp_vram_budget = vram_after_weights;
            exp_ram_budget = ram_after_weights;
            break;
        case ExpertPreloadPolicy::Vram:
            exp_vram_budget = vram_after_weights;
            exp_ram_budget = 0;
            break;
        case ExpertPreloadPolicy::Ram:
            exp_vram_budget = 0;
            exp_ram_budget = ram_after_weights;
            break;
        case ExpertPreloadPolicy::Disk:
        case ExpertPreloadPolicy::None:
            exp_vram_budget = 0;
            exp_ram_budget = 0;
            break;
    }

    const size_t exp_cap_bytes = config.experts_preload_cap_mb * 1024ULL * 1024ULL;
    base_vram_bytes_      = base_vram;
    expert_vram_budget_   = exp_vram_budget;
    expert_ram_budget_    = exp_ram_budget;
    expert_cap_bytes_     = exp_cap_bytes;
    allow_pinned_dma_         = config.pinned_dma;
    hybrid_prefill_threshold_ = config.hybrid_prefill_threshold;
    prefill_batch_size_       = std::max<size_t>(1, config.prefill_batch_size);
    eval_batch_size_          = std::max<size_t>(prefill_batch_size_, config.eval_batch_size);
    kv_checkpoints_           = config.kv_checkpoints;
    verbose_                  = config.verbose;
    tier2_compute_            = config.tier2_compute;
    nvme_ring_mb_             = config.nvme_ring_mb;
    fuse_moe_decode_          = config.fuse_moe_decode;
    expert_map_save_path_     = config.expert_map_save_path;
    dynamic_expert_cache_     = config.dynamic_expert_cache;

    // Initialize lock-free atomic router frequency matrix [layer][expert]
    expert_freq_.resize(index_.layers().size());
    for (size_t l = 0; l < index_.layers().size(); ++l) {
        if (index_.layers()[l].moe.is_moe && index_.layers()[l].moe.n_experts > 0) {
            const size_t n_exp = static_cast<size_t>(index_.layers()[l].moe.n_experts);
            expert_freq_[l].counts = std::make_unique<std::atomic<uint64_t>[]>(n_exp);
            expert_freq_[l].size = n_exp;
            for (size_t e = 0; e < n_exp; ++e) {
                expert_freq_[l].counts[e].store(0ULL, std::memory_order_relaxed);
            }
        }
    }

    std::vector<std::pair<int, int>> initial_priority;
    if (!config.expert_map_load_path.empty()) {
        initial_priority = ExpertTierCache::load_frequency_map(config.expert_map_load_path, calibrated_tokens_);
        expert_map_loaded_ = !initial_priority.empty();
    }

    expert_cache_ = ExpertTierCache(compute_backend_.get(),
                                    index_,
                                    reader_,
                                    exp_vram_budget,
                                    exp_ram_budget,
                                    exp_cap_bytes,
                                    is_cuda_ && config.pinned_dma,
                                    initial_priority,
                                    mmap_shard_ptrs());

    expert_total_count_ = expert_cache_.total_expert_count();
    expert_vram_count_  = expert_cache_.vram_expert_count();
    expert_ram_count_   = expert_cache_.ram_expert_count();
    expert_vram_bytes_  = expert_cache_.vram_bytes();
    expert_ram_bytes_   = expert_cache_.ram_bytes();
    expert_ram_pinned_  = expert_cache_.ram_pinned();

    if (!cpu_fallback_backend_ &&
        (hybrid_prefill_threshold_ > 0 || tier2_compute_ == Tier2ComputePolicy::Cpu) &&
        expert_ram_count_ > 0 &&
        !ggml_backend_is_cpu(compute_backend_.get())) {
        cpu_fallback_backend_.reset(ggml_backend_cpu_init());
        if (cpu_fallback_backend_) {
            ggml_backend_cpu_set_n_threads(cpu_fallback_backend_.get(), n_threads_);
            cpu_graph_allocr_.reset(
                ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_fallback_backend_.get())));
            if (!cpu_graph_allocr_) {
                cpu_fallback_backend_.reset();
            }
        }
    }

    total_vram_bytes_ = base_vram + vram_cache_.vram_bytes() + expert_cache_.vram_bytes();

    load_resident_tensors();
    build_static_decode_graph();

    if (mmap_file_.valid() && (expert_cache_.ram_mapped() || vram_cache_.ram_layer_count() > 0)) {
        warmup_thread_ = std::jthread([this](std::stop_token st) {
            mmap_warmup_loop(st);
        });
    }

    io_thread_ = std::jthread([this](std::stop_token st) {
        io_worker_loop(st);
    });
}

DoubleBufferedPipeline::~DoubleBufferedPipeline() {
    if (warmup_thread_.joinable()) {
        warmup_thread_.request_stop();
        warmup_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(io_mtx_);
        io_stop_ = true;
    }
    io_cv_.notify_all();
    host_pool_.shutdown();
    if (io_thread_.joinable()) {
        io_thread_.request_stop();
        io_thread_.join();
    }
    if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_.get());
    }
}

}  // namespace onion_gguf
