# Graph Report - onion-gguf  (2026-12-06)

## Corpus Check
- 23 files (`include/onion_gguf/*.hpp`, `src/*.cpp`, `tests/*.cpp`) · ~16,868 words
- Excludes `build/`, `third_party/`, `.git/`, `docs/`, `graphify-out/`, and `*.gguf` via `.graphifyignore`.
- Verdict: corpus is large enough that graph structure adds value.

## Architectural Overview & Subsystems

See [ARCHITECTURE.md](ARCHITECTURE.md) for Mermaid component, synchronization, MoE, and RAII diagrams.

1. **RAII Ownership Hierarchy:**
   - `UniqueFd` (`include/onion_gguf/raii.hpp`): Move-only POSIX file descriptor wrapper for `.gguf`, `io_uring`, and KV spill FDs.
   - `MmapRegion` (`include/onion_gguf/raii.hpp`): Move-only `::mmap`/`::munmap` wrapper for `io_uring` SQ/CQ/SQE rings (`IORING_FEAT_SINGLE_MMAP`-aware).
   - `AlignedHostBuffer` (`include/onion_gguf/memory_pool.hpp`): 4096-byte aligned host buffer with optional `cudaHostRegister` pinning and deterministic `std::free()`.
   - `VramRingBuffer` (`include/onion_gguf/vram_ring_buffer.hpp`): 2-slot double-buffered VRAM ring with `ggml_backend_buffer_ptr`, `ggml_context_ptr`, and `ggml_backend_event_ptr` (`dma_done_event`, `compute_done_event`).
   - `VramLayerCache` (`include/onion_gguf/vram_layer_cache.hpp`): Static VRAM budget pinning for layers `0 .. K-1` (zero disk I/O, zero PCIe DMA).
   - `KvCache` (`include/onion_gguf/kv_cache.hpp`): Persistent `F16`/`Q8_0` KV cache with optional `O_DIRECT` NVMe spill (`UniqueFd` + `AlignedHostBuffer` bounce buffer + 1-layer VRAM staging).
2. **Thread Synchronization (`DoubleBufferedPipeline`):**
   - **Prefetch Thread (`io_worker_loop()`):** Acquires a `FREE` slot from `PinnedHostPool`, issues 4096B-aligned `IoUringReader::read_batch` (`O_DIRECT` + `io_uring`, or `pread` fallback), and marks the slot `READY_FOR_DMA`.
   - **PCIe DMA Transfer:** Main thread acquires `READY_FOR_DMA` host slot, waits on `compute_done_event` for the target `VramRingBuffer` slot, calls `upload_slot_async()`, and records `dma_done_event`.
   - **GPU Compute Stream (`ggml`):** Waits on `dma_done_event` before executing attention (`GQA` + `ggml_rope_ext`) and FFN (dense SwiGLU or sparse MoE), then records `compute_done_event`.
3. **MoE Sparse Expert `readv` Streaming & NVMe KV Offloading:**
   - **MoE:** Evaluates resident `ffn_gate_inp` via `evaluate_moe_router()`, resolves active expert slices with `MoeExpertTable::slice_for_expert()`, and streams only `top-k` experts via `IoUringReader::readv_batch()` / `readv_scatter()`.
   - **NVMe KV Offload (`--kv-offload-nvme`):** `KvCache::prepare_layer_kv(L, pos)` loads `0..pos-1` from the unlinked spill FD into staging VRAM; `KvCache::commit_layer_kv(L, pos)` flushes row `pos` back to disk with 4096B block preservation.

## Summary
- 638 nodes · 1143 edges · 37 communities (32 shown, 5 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 77 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `653960fa`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- VramRingBuffer
- GgufIndex
- test_phase1_phase2.cpp
- pipeline.hpp
- DoubleBufferedPipeline
- pipeline.cpp
- KvCache
- VramLayerCache
- GgufTokenizer
- IoUringReader::RingImpl
- PinnedHostPool
- AlignedHostBuffer
- IoUringReader
- test_phase5_generation.cpp
- io_uring_reader.cpp
- gguf_parser.cpp
- tokenizer.cpp
- kv_cache.cpp
- TelemetryReport
- Sampler
- Slot
- PipelineConfig
- DoubleBufferedPipeline::run_token_step
- MmapRegion
- IoUringReader::readv_scatter
- evaluate_moe_router
- Slot
- string
- SlotMetadata
- ReadvRequest
- IoUringReader::read_batch
- UniqueFd
- ByteUnicodeTables
- IoTask
- GgufTokenizer::encode
- KvCache::k_tensor

## God Nodes (most connected - your core abstractions)
1. `DoubleBufferedPipeline` - 70 edges
2. `KvCache` - 45 edges
3. `GgufTokenizer` - 35 edges
4. `PinnedHostPool` - 33 edges
5. `VramRingBuffer` - 32 edges
6. `IoUringReader::RingImpl` - 31 edges
7. `IoUringReader` - 27 edges
8. `VramLayerCache` - 25 edges
9. `GgufIndex` - 22 edges
10. `TensorLocation` - 19 edges

## Surprising Connections (you probably didn't know these)
- `DoubleBufferedPipeline::execute_moe_layer()` --references--> `MoeExpertTable`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/gguf_parser.hpp
- `DoubleBufferedPipeline::execute_moe_layer()` --references--> `IoUringReader`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/io_uring_reader.hpp
- `DoubleBufferedPipeline::io_worker_loop()` --references--> `IoUringReader`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/io_uring_reader.hpp
- `DoubleBufferedPipeline::load_resident_tensors()` --references--> `IoUringReader`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/io_uring_reader.hpp
- `test_io_uring_and_pool()` --references--> `IoUringReader`  [INFERRED]
  tests/test_phase1_phase2.cpp → include/onion_gguf/io_uring_reader.hpp

## Import Cycles
- None detected.

## Communities (37 total, 5 thin omitted)

### Community 0 - "VramRingBuffer"
Cohesion: 0.06
Nodes (26): LayerPlan, layer_idx, moe, tensors, total_aligned_io_bytes, total_vram_bytes, MoeExpertTable, down_exps (+18 more)

### Community 1 - "GgufIndex"
Cohesion: 0.05
Nodes (28): GgufIndex, ModelHyperparams, alignment, arch, context_length, n_embd, n_experts, n_experts_used (+20 more)

### Community 2 - "test_phase1_phase2.cpp"
Cohesion: 0.10
Nodes (23): add_f32_tensor(), count_open_fds(), deterministic_weight(), main(), TempFileGuard, path, test_double_buffered_pipeline(), test_error_paths_and_raii() (+15 more)

### Community 3 - "pipeline.hpp"
Cohesion: 0.13
Nodes (7): add_synth_2d(), add_synth_3d(), generate_synthetic_model(), synth_val(), TempFileGuard, active, path

### Community 4 - "DoubleBufferedPipeline"
Cohesion: 0.05
Nodes (21): DoubleBufferedPipeline, compute_backend_, graph_allocr_, host_pool_, io_cv_, io_error_, io_mtx_, io_queue_ (+13 more)

### Community 5 - "pipeline.cpp"
Cohesion: 0.10
Nodes (20): AttentionResult, attn_out, k_write, v_write, build_gqa_attention(), Clock, DoubleBufferedPipeline::compute_logits(), DoubleBufferedPipeline::DoubleBufferedPipeline() (+12 more)

### Community 6 - "KvCache"
Cohesion: 0.06
Nodes (13): KvCache, bounce_buf_, k_caches_, layer_aligned_bytes_, layer_tensor_bytes_, meta_ctx_, n_layers_, offload_nvme_ (+5 more)

### Community 7 - "VramLayerCache"
Cohesion: 0.09
Nodes (8): VramLayerCache, layer_tensors_, meta_ctx_, pinned_count_, vram_buffer_, VramLayerCache::get_tensor(), VramLayerCache::try_get_tensor(), VramLayerCache::VramLayerCache()

### Community 8 - "GgufTokenizer"
Cohesion: 0.09
Nodes (9): GgufTokenizer, id_to_token_, merge_ranks_, special_tokens_, stop_token_ids_, token_to_id_, token_types_, main() (+1 more)

### Community 9 - "IoUringReader::RingImpl"
Cohesion: 0.09
Nodes (19): IoUringReader::RingImpl, cq_head, cq_ring_mask, cq_ring_mmap, cq_tail, cqes, depth, initialized (+11 more)

### Community 10 - "PinnedHostPool"
Cohesion: 0.10
Nodes (6): PinnedHostPool, cv_, mutex_, slots_, stopping_, DoubleBufferedPipeline::io_worker_loop()

### Community 11 - "AlignedHostBuffer"
Cohesion: 0.14
Nodes (11): AlignedHostBuffer, cuda_registered_, ptr_, AlignedHostBuffer::AlignedHostBuffer(), AlignedHostBuffer::operator=(), AlignedHostBuffer::release(), PinnedHostPool::acquire_for_read(), PinnedHostPool::PinnedHostPool() (+3 more)

### Community 12 - "IoUringReader"
Cohesion: 0.11
Nodes (6): IoUringReader, file_size_, io_uring_active_, o_direct_active_, queue_depth_, ring_

### Community 13 - "test_phase5_generation.cpp"
Cohesion: 0.23
Nodes (13): add_f32(), count_open_fds(), det_w(), main(), TempFileGuard, path, test_kv_rope_autoregressive(), test_nvme_kv_offload() (+5 more)

### Community 14 - "io_uring_reader.cpp"
Cohesion: 0.13
Nodes (3): IoUringReader::IoUringReader(), IoUringUnavailable, sys_io_uring_setup()

### Community 15 - "gguf_parser.cpp"
Cohesion: 0.27
Nodes (8): align_down(), get_float_kv(), get_int_kv(), GgufIndex::load(), is_moe_packed_expert_tensor(), is_resident_layer_tensor(), MoeExpertTable::slice_for_expert(), parse_block_index()

### Community 16 - "tokenizer.cpp"
Cohesion: 0.19
Nodes (4): get_i32_kv(), GgufTokenizer::is_special(), GgufTokenizer::is_stop_token(), GgufTokenizer::load_from_gguf()

### Community 17 - "kv_cache.cpp"
Cohesion: 0.31
Nodes (8): align_up_size(), KvCache::clear(), KvCache::commit_layer_kv(), KvCache::estimate_vram_bytes(), KvCache::KvCache(), KvCache::prepare_layer_kv(), pread_all(), pwrite_all()

### Community 18 - "TelemetryReport"
Cohesion: 0.15
Nodes (13): TelemetryReport, bytes_read_nvme, bytes_transferred_pcie, effective_tokens_per_sec, experts_loaded, experts_skipped, gpu_compute_ms, layers_executed (+5 more)

### Community 19 - "Sampler"
Cohesion: 0.17
Nodes (10): Sampler, cfg_, rng_, SamplingConfig, greedy, seed, temp, top_k (+2 more)

### Community 20 - "Slot"
Cohesion: 0.17
Nodes (6): Slot, compute_done_event, dma_done_event, meta_ctx, tensors, vram_buffer

### Community 21 - "PipelineConfig"
Cohesion: 0.17
Nodes (9): PipelineConfig, ctx_size, gpu_device, kv_offload_nvme, kv_type, model_path, use_gpu, vram_budget_mb (+1 more)

### Community 23 - "MmapRegion"
Cohesion: 0.24
Nodes (3): MmapRegion, length_, ptr_

### Community 24 - "IoUringReader::readv_scatter"
Cohesion: 0.40
Nodes (3): IoUringReader::readv_scatter(), preadv_exact(), sys_io_uring_enter()

### Community 25 - "evaluate_moe_router"
Cohesion: 0.22
Nodes (4): ExpertSelection, expert_ids, weights, evaluate_moe_router()

### Community 26 - "Slot"
Cohesion: 0.22
Nodes (9): Slot, buffer, meta, state, SlotState, FREE, IN_DMA, READING_NVME (+1 more)

### Community 27 - "string"
Cohesion: 0.36
Nodes (5): byte_tables(), GgufTokenizer::decode(), GgufTokenizer::decode_token(), GgufTokenizer::encode_bpe_chunk(), split_utf8_chars()

### Community 28 - "SlotMetadata"
Cohesion: 0.25
Nodes (7): SlotMetadata, bytes_read, layer_idx, nvme_read_ms, tensor_host_offsets, PinnedHostPool::acquire_for_dma(), PinnedHostPool::mark_ready_for_dma()

### Community 29 - "ReadvRequest"
Cohesion: 0.33
Nodes (5): ReadvRequest, aligned_offset, iovs, IoUringReader::readv_batch(), validate_readv_request()

### Community 30 - "IoUringReader::read_batch"
Cohesion: 0.33
Nodes (7): ReadRequest, aligned_dst, aligned_len, aligned_offset, IoUringReader::read_batch(), pread_exact(), validate_request()

### Community 32 - "ByteUnicodeTables"
Cohesion: 0.29
Nodes (4): ByteUnicodeTables, byte_to_utf8, utf8_to_byte, codepoint_to_utf8()

### Community 34 - "IoTask"
Cohesion: 0.67
Nodes (3): IoTask, host_slot, layer_idx

## Knowledge Gaps
- **176 isolated node(s):** `name`, `type`, `ne`, `n_dims`, `raw_file_offset` (+171 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 344 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DoubleBufferedPipeline` connect `DoubleBufferedPipeline` to `VramRingBuffer`, `GgufIndex`, `IoTask`, `pipeline.hpp`, `pipeline.cpp`, `KvCache`, `VramLayerCache`, `PinnedHostPool`, `AlignedHostBuffer`, `IoUringReader`, `PipelineConfig`, `DoubleBufferedPipeline::run_token_step`?**
  _High betweenness centrality (0.262) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `KvCache` (e.g. with `.reset_kv_cache()` and `DoubleBufferedPipeline::execute_dense_layer()`) actually correct?**
  _`KvCache` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `name`, `type`, `ne` to the rest of the system?**
  _176 weakly-connected nodes found - possible missing edges._
- **Should `VramRingBuffer` be split into smaller, more focused modules?**
  _Cohesion score 0.05858585858585859 - nodes in this community are weakly interconnected._
- **Why does `KvCache` connect `KvCache` to `pipeline.hpp`, `KvCache::k_tensor`, `DoubleBufferedPipeline`, `pipeline.cpp`, `AlignedHostBuffer`, `kv_cache.cpp`, `DoubleBufferedPipeline::run_token_step`, `UniqueFd`?**
  _High betweenness centrality (0.125) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `PinnedHostPool` (e.g. with `DoubleBufferedPipeline::io_worker_loop()` and `DoubleBufferedPipeline::run_token_step()`) actually correct?**
  _`PinnedHostPool` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Should `GgufIndex` be split into smaller, more focused modules?**
  _Cohesion score 0.05391120507399577 - nodes in this community are weakly interconnected._