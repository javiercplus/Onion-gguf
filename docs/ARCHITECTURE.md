# onion-gguf Architecture & Memory Safety Audit

## 1. Component Dependency Graph

```mermaid
flowchart TD
    CLI["onion-gguf-cli / onion-gguf-server (src/cli_main.cpp)"] --> SRV["HttpServer + RequestScheduler + /v1/cache/* (http_server.hpp)"]
    CLI --> PIPE["DoubleBufferedPipeline (pipeline.hpp)"]
    CLI --> SPEC["SpeculativeDecoder + PromptNgramIndex (speculative.hpp)"]
    CLI --> TOK["GgufTokenizer, Sampler & ChatTemplate (tokenizer/sampler/chat_template.hpp)"]
    SRV --> PIPE
    SRV --> TOK
    SRV --> SPEC
    SPEC --> PIPE

    PIPE --> PARSER["GgufIndex / MoeExpertTable (gguf_parser.hpp)"]
    PIPE --> IO["IoUringReader + Zero-VRAM PLE Lookup (io_uring_reader.hpp)"]
    PIPE --> POOL["PinnedHostPool / AlignedHostBuffer (memory_pool.hpp)"]
    PIPE --> RING["VramRingBuffer (vram_ring_buffer.hpp)"]
    PIPE --> CACHE["VramLayerCache 3-Tier (vram_layer_cache.hpp)"]
    PIPE --> EXPCACHE["ExpertTierCache + Hot-Expert Profiling (expert_tier_cache.hpp)"]
    PIPE --> KV["KvCache + LCP Prefix Reuse (kv_cache.hpp)"]
    PIPE --> REC["RecurrentState: Gated-DeltaNet & Mamba-2 (recurrent_state.hpp)"]
    PIPE --> MOE["evaluate_moe_router (moe_router.hpp)"]

    PARSER --> RAII["UniqueFd / MmapRegion / align_* (raii.hpp)"]
    IO --> RAII
    POOL --> RAII
    KV --> RAII
```

## 2. Double-Buffered Compute + Transfer Synchronization

```mermaid
flowchart LR
    subgraph Storage["NVMe (.gguf, O_DIRECT)"]
        DISK["4096B-aligned layer slices (blk.K..N-1)"]
    end

    subgraph IO["io_uring Prefetch Thread (std::jthread)"]
        URING["IoUringReader::read_batch"]
    end

    subgraph Host["PinnedHostPool (2 slots)"]
        H0["Slot 0: FREE -> READING_NVME -> READY_FOR_DMA -> IN_DMA"]
        H1["Slot 1: FREE -> READING_NVME -> READY_FOR_DMA -> IN_DMA"]
    end

    subgraph VRAM["VRAM Budget"]
        RES["Resident Buffer (token_embd, output_norm, output, routers)"]
        PIN["VramLayerCache (Pinned Layers 0..K-1)"]
        R0["VramRingBuffer Slot 0 (Layer L)"]
        R1["VramRingBuffer Slot 1 (Layer L+1)"]
        KVC["KvCache (F16 / Q8_0 or 1-layer NVMe staging)"]
    end

    subgraph GPU["ggml Compute Stream (Vulkan / CUDA / CPU)"]
        ATTN["GQA + ggml_rope_ext + KV update"]
        FFN["SwiGLU Dense / Top-K MoE"]
    end

    DISK -->|"O_DIRECT / io_uring"| URING
    URING --> H0
    URING --> H1
    H0 -->|"upload_slot_async"| R0
    H1 -->|"upload_slot_async"| R1
    PIN -->|"0 I/O, 0 PCIe"| ATTN
    R0 -->|"wait dma_done_event"| ATTN
    R1 -->|"wait dma_done_event"| ATTN
    RES --> ATTN
    KVC --> ATTN
    ATTN --> FFN
```

## 3. MoE Sparse Expert Streaming Flow

### Hybrid CUDA + CPU Zero-Copy MoE Decode (`N = 1`)

```mermaid
flowchart LR
    ATTN["GPU Attention + Router"] --> SPLIT{"Expert Tier?"}
    SPLIT -->|Hot in VRAM| GPU["CUDA Async: ggml_backend_graph_compute_async"]
    SPLIT -->|Cold in mmap RAM| CPU["CPU Zero-Copy: ggml_mul_mat_id + threadpool(poll=100)"]
    GPU --> MERGE["Sync + Add Partials (~11 KB float[n_embd])"]
    CPU --> MERGE
    MERGE -->|Every 32 tokens if VRAM hits < 25%| PROMO["rebalance_hot_experts(8, 2)"]
```

```mermaid
sequenceDiagram
    participant GPU as Compute Stream
    participant Router as Resident ffn_gate_inp
    participant NVMe as IoUringReader (readv_batch)
    participant VRAM as moe_vram_buf_ (1 slot)

    GPU->>Router: ggml_mul_mat(router_w, ffn_in) + softmax
    Router-->>GPU: top-k expert_ids + renormalized weights
    GPU->>NVMe: readv_batch(only 3 * top_k expert slices)
    NVMe-->>VRAM: upload_slot_async(active_plan)
    GPU->>VRAM: Weighted SwiGLU sum over active experts
```

## 4. NVMe KV Cache Offloading (`--kv-offload-nvme`)

- **Storage:** Opens an immediately unlinked temporary spill file via `mkostemp` + `unlink` (wrapped in `UniqueFd`), pre-sized to `n_layers * 2 * align_up(layer_kv_bytes, 4096)`.
- **Per-Layer Staging:** Allocates only 1 VRAM KV pair (`staging_k`, `staging_v`) + 1 4096B-aligned `AlignedHostBuffer` bounce buffer.
- **Load / Commit:** `prepare_layer_kv(L, pos)` reads `0 .. pos-1` from disk into VRAM staging before attention; `commit_layer_kv(L, pos)` preserves prior rows in the 4096B block and flushes row `pos` back to disk after attention.
- **Q8_0 Vulkan Compatibility:** Quantized `Q8_0` KV views are cast to `F32` (`pipeline_cpy_quant_f32`) right before attention `ggml_mul_mat`, keeping persistent VRAM/NVMe storage compact in `Q8_0`.

## 5. RAII Resource & Memory Safety Audit

| Resource | RAII Owner | Cleanup Guarantee |
| :--- | :--- | :--- |
| `.gguf`, `io_uring`, and KV spill FDs | `UniqueFd` | Move-only; `::close(fd_)` in `~UniqueFd()`. |
| `io_uring` SQ/CQ/SQE rings | `MmapRegion` | Move-only; `::munmap()` once (`IORING_FEAT_SINGLE_MMAP`-aware). |
| 4096B-aligned / CUDA-pinned host buffers | `AlignedHostBuffer` | Unregisters CUDA host buffer (if pinned) before `std::free()`. |
| Resident, pinned, ring, and KV VRAM buffers | `ggml_backend_buffer_ptr`, `ggml_context_ptr`, `ggml_backend_event_ptr` | Deterministic RAII destruction via `ggml-cpp.h` smart pointers. |
| Per-step compute graphs & scratch | Scope-local `ggml_context_ptr` + `ggml_gallocr_ptr` | Graph metadata freed at scope exit; scratch reused. |
| Background prefetch worker | `DoubleBufferedPipeline::io_thread_` | Declared last; stopped, woken, and joined in `~DoubleBufferedPipeline()`. |
| HTTP/1.1 + SSE server sockets & loop | `HttpServer` (`UniqueFd`, `std::jthread`) | `listen_fd_`, `wakeup_fd_`, and per-client `UniqueFd` closed deterministically; `accept_thread_` joined in `stop()`. |
