# Graph Report - gguf-stream  (2026-12-06)

## Corpus Check
- 27 files · ~23,007 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 3)

## Summary
- 799 nodes · 1548 edges · 50 communities (41 shown, 9 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 105 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `5b120b2c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- VramRingBuffer
- ModelHyperparams
- string
- test_phase6_server.cpp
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
- JsonValue
- gguf_parser.cpp
- tokenizer.cpp
- kv_cache.cpp
- TelemetryReport
- Sampler
- HttpServer
- PipelineConfig
- DoubleBufferedPipeline::run_token_step
- MmapRegion
- http_server.cpp
- evaluate_moe_router
- Slot
- string
- SlotMetadata
- TensorLocation
- GgufIndex
- .get
- ByteUnicodeTables
- memory_pool.cpp
- IoTask
- main
- KvCache::k_tensor
- pipeline.cpp
- ServerConfig
- add_synth_2d
- HttpServer::handle_chat_completions
- MoeExpertTable
- HttpRequest
- LayerPlan
- AttentionResult
- HttpServer::accept_loop
- KvCache::match_prefix

## God Nodes (most connected - your core abstractions)
1. `DoubleBufferedPipeline` - 76 edges
2. `KvCache` - 55 edges
3. `HttpServer` - 45 edges
4. `GgufTokenizer` - 38 edges
5. `PinnedHostPool` - 33 edges
6. `VramRingBuffer` - 32 edges
7. `IoUringReader::RingImpl` - 31 edges
8. `IoUringReader` - 27 edges
9. `VramLayerCache` - 25 edges
10. `JsonValue` - 24 edges

## Surprising Connections (you probably didn't know these)
- `DoubleBufferedPipeline::execute_dense_layer()` --references--> `KvCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/kv_cache.hpp
- `DoubleBufferedPipeline::execute_moe_layer()` --references--> `KvCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/kv_cache.hpp
- `DoubleBufferedPipeline::run_token_step()` --references--> `KvCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/kv_cache.hpp
- `HttpServer::handle_chat_completions()` --references--> `DoubleBufferedPipeline`  [INFERRED]
  src/http_server.cpp → include/onion_gguf/pipeline.hpp
- `main()` --references--> `GgufTokenizer`  [INFERRED]
  src/cli_main.cpp → include/onion_gguf/tokenizer.hpp

## Import Cycles
- None detected.

## Communities (50 total, 9 thin omitted)

### Community 0 - "VramRingBuffer"
Cohesion: 0.06
Nodes (18): VramRingBuffer, alignment_, Slot, compute_done_event, dma_done_event, meta_ctx, tensors, vram_buffer (+10 more)

### Community 1 - "ModelHyperparams"
Cohesion: 0.13
Nodes (15): ModelHyperparams, alignment, arch, context_length, n_embd, n_experts, n_experts_used, n_ff (+7 more)

### Community 2 - "string"
Cohesion: 0.21
Nodes (11): add_f32_tensor_2d(), add_f32_tensor_3d(), count_open_fds(), deterministic_weight(), main(), TempFileGuard, path, test_moe_index() (+3 more)

### Community 3 - "test_phase6_server.cpp"
Cohesion: 0.08
Nodes (12): add_f32(), count_open_fds(), det_w(), http_exchange(), main(), TempFileGuard, path, test_branch_divergence_rewind() (+4 more)

### Community 4 - "DoubleBufferedPipeline"
Cohesion: 0.05
Nodes (21): DoubleBufferedPipeline, compute_backend_, graph_allocr_, host_pool_, io_cv_, io_error_, io_mtx_, io_queue_ (+13 more)

### Community 5 - "pipeline.cpp"
Cohesion: 0.21
Nodes (12): build_gqa_attention(), DoubleBufferedPipeline::compute_logits(), DoubleBufferedPipeline::embed_token(), DoubleBufferedPipeline::execute_dense_layer(), DoubleBufferedPipeline::execute_moe_layer(), find_resident(), find_resident_or_null(), infer_rope_mode() (+4 more)

### Community 6 - "KvCache"
Cohesion: 0.06
Nodes (14): KvCache, bounce_buf_, k_caches_, layer_aligned_bytes_, layer_tensor_bytes_, meta_ctx_, n_layers_, offload_nvme_ (+6 more)

### Community 7 - "VramLayerCache"
Cohesion: 0.10
Nodes (7): VramLayerCache, layer_tensors_, meta_ctx_, pinned_count_, vram_buffer_, VramLayerCache::get_tensor(), VramLayerCache::try_get_tensor()

### Community 8 - "GgufTokenizer"
Cohesion: 0.10
Nodes (7): GgufTokenizer, id_to_token_, merge_ranks_, special_tokens_, stop_token_ids_, token_to_id_, token_types_

### Community 9 - "IoUringReader::RingImpl"
Cohesion: 0.05
Nodes (36): ReadRequest, aligned_dst, aligned_len, aligned_offset, ReadvRequest, aligned_offset, iovs, IoUringReader::IoUringReader() (+28 more)

### Community 10 - "PinnedHostPool"
Cohesion: 0.11
Nodes (5): PinnedHostPool, cv_, mutex_, slots_, stopping_

### Community 11 - "AlignedHostBuffer"
Cohesion: 0.22
Nodes (6): AlignedHostBuffer, cuda_registered_, ptr_, AlignedHostBuffer::AlignedHostBuffer(), AlignedHostBuffer::operator=(), AlignedHostBuffer::release()

### Community 12 - "IoUringReader"
Cohesion: 0.07
Nodes (19): IoUringReader, file_size_, io_uring_active_, o_direct_active_, queue_depth_, ring_, VramLayerCache::VramLayerCache(), add_f32_tensor() (+11 more)

### Community 13 - "test_phase5_generation.cpp"
Cohesion: 0.23
Nodes (13): add_f32(), count_open_fds(), det_w(), main(), TempFileGuard, path, test_kv_rope_autoregressive(), test_nvme_kv_offload() (+5 more)

### Community 14 - "JsonValue"
Cohesion: 0.14
Nodes (7): JsonArray, JsonObject, JsonParser, pos_, s_, JsonValue, data

### Community 15 - "gguf_parser.cpp"
Cohesion: 0.25
Nodes (8): align_down(), get_float_kv(), get_int_kv(), GgufIndex::load(), is_moe_packed_expert_tensor(), is_resident_layer_tensor(), MoeExpertTable::slice_for_expert(), parse_block_index()

### Community 16 - "tokenizer.cpp"
Cohesion: 0.25
Nodes (4): get_i32_kv(), GgufTokenizer::is_special(), GgufTokenizer::is_stop_token(), GgufTokenizer::load_from_gguf()

### Community 17 - "kv_cache.cpp"
Cohesion: 0.21
Nodes (9): align_up_size(), KvCache::clear(), KvCache::commit_layer_kv(), KvCache::estimate_vram_bytes(), KvCache::KvCache(), KvCache::prepare_layer_kv(), KvCache::record_token(), pread_all() (+1 more)

### Community 18 - "TelemetryReport"
Cohesion: 0.15
Nodes (13): TelemetryReport, bytes_read_nvme, bytes_transferred_pcie, effective_tokens_per_sec, experts_loaded, experts_skipped, gpu_compute_ms, layers_executed (+5 more)

### Community 19 - "Sampler"
Cohesion: 0.17
Nodes (10): Sampler, cfg_, rng_, SamplingConfig, greedy, seed, temp, top_k (+2 more)

### Community 20 - "HttpServer"
Cohesion: 0.11
Nodes (10): HttpServer, accept_thread_, cfg_, inference_mtx_, listen_fd_, running_, wakeup_fd_, HttpServer::handle_connection() (+2 more)

### Community 21 - "PipelineConfig"
Cohesion: 0.12
Nodes (11): PipelineConfig, ctx_size, gpu_device, kv_offload_dir, kv_offload_nvme, kv_type, model_path, use_gpu (+3 more)

### Community 23 - "MmapRegion"
Cohesion: 0.24
Nodes (3): MmapRegion, length_, ptr_

### Community 24 - "http_server.cpp"
Cohesion: 0.17
Nodes (6): HttpServer::cors_headers(), HttpServer::read_http_request(), HttpServer::send_all(), next_completion_id(), to_lower_ascii(), trim_ascii()

### Community 25 - "evaluate_moe_router"
Cohesion: 0.22
Nodes (4): ExpertSelection, expert_ids, weights, evaluate_moe_router()

### Community 26 - "Slot"
Cohesion: 0.22
Nodes (9): Slot, buffer, meta, state, SlotState, FREE, IN_DMA, READING_NVME (+1 more)

### Community 27 - "string"
Cohesion: 0.29
Nodes (6): byte_tables(), GgufTokenizer::decode(), GgufTokenizer::decode_token(), GgufTokenizer::encode(), GgufTokenizer::encode_bpe_chunk(), split_utf8_chars()

### Community 28 - "SlotMetadata"
Cohesion: 0.25
Nodes (7): SlotMetadata, bytes_read, layer_idx, nvme_read_ms, tensor_host_offsets, PinnedHostPool::acquire_for_dma(), PinnedHostPool::mark_ready_for_dma()

### Community 29 - "TensorLocation"
Cohesion: 0.15
Nodes (10): TensorLocation, aligned_offset, aligned_size, head_pad, n_dims, name, ne, raw_file_offset (+2 more)

### Community 31 - ".get"
Cohesion: 0.11
Nodes (17): UniqueFd, fd_, HttpServer::stop(), sys_io_uring_setup(), add_f32(), connect_localhost(), count_open_fds(), det_w() (+9 more)

### Community 32 - "ByteUnicodeTables"
Cohesion: 0.29
Nodes (4): ByteUnicodeTables, byte_to_utf8, utf8_to_byte, codepoint_to_utf8()

### Community 33 - "memory_pool.cpp"
Cohesion: 0.22
Nodes (5): PinnedHostPool::acquire_for_read(), PinnedHostPool::PinnedHostPool(), PinnedHostPool::release_slot(), PinnedHostPool::reset_all(), PinnedHostPool::shutdown()

### Community 34 - "IoTask"
Cohesion: 0.67
Nodes (3): IoTask, host_slot, layer_idx

### Community 37 - "pipeline.cpp"
Cohesion: 0.22
Nodes (5): Clock, DoubleBufferedPipeline::enqueue_prefetch(), DoubleBufferedPipeline::io_worker_loop(), elapsed_ms(), infer_kv_dim()

### Community 38 - "ServerConfig"
Cohesion: 0.18
Nodes (9): ServerConfig, api_key, backlog, cors_origin, host, model_id, port, prefix_cache (+1 more)

### Community 39 - "add_synth_2d"
Cohesion: 0.27
Nodes (7): add_synth_2d(), add_synth_3d(), generate_synthetic_model(), synth_val(), TempFileGuard, active, path

### Community 40 - "HttpServer::handle_chat_completions"
Cohesion: 0.29
Nodes (6): HttpServer::handle_chat_completions(), HttpServer::handle_health(), HttpServer::handle_models(), HttpServer::send_error(), json_escape(), unix_timestamp_now()

### Community 41 - "MoeExpertTable"
Cohesion: 0.25
Nodes (7): MoeExpertTable, down_exps, gate_exps, is_moe, n_experts, n_experts_used, up_exps

### Community 42 - "HttpRequest"
Cohesion: 0.25
Nodes (6): HttpRequest, body, headers, method, path, HttpServer::check_auth()

### Community 43 - "LayerPlan"
Cohesion: 0.29
Nodes (7): LayerPlan, layer_idx, moe, tensors, total_aligned_io_bytes, total_vram_bytes, VramRingBuffer::bind_layer()

### Community 44 - "AttentionResult"
Cohesion: 0.50
Nodes (4): AttentionResult, attn_out, k_write, v_write

## Knowledge Gaps
- **199 isolated node(s):** `host`, `port`, `api_key`, `model_id`, `cors_origin` (+194 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 393 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DoubleBufferedPipeline` connect `DoubleBufferedPipeline` to `VramRingBuffer`, `test_phase6_server.cpp`, `pipeline.cpp`, `KvCache`, `VramLayerCache`, `PinnedHostPool`, `AlignedHostBuffer`, `IoUringReader`, `HttpServer`, `PipelineConfig`, `DoubleBufferedPipeline::run_token_step`, `GgufIndex`, `IoTask`, `pipeline.cpp`, `ServerConfig`, `HttpServer::handle_chat_completions`, `.cached_tokens`, `.vram_bytes`, `.match_kv_prefix`?**
  _High betweenness centrality (0.289) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `KvCache` (e.g. with `.match_kv_prefix()` and `.reset_kv_cache()`) actually correct?**
  _`KvCache` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `host`, `port`, `api_key` to the rest of the system?**
  _199 weakly-connected nodes found - possible missing edges._
- **Should `VramRingBuffer` be split into smaller, more focused modules?**
  _Cohesion score 0.06155632984901278 - nodes in this community are weakly interconnected._
- **Why does `KvCache` connect `KvCache` to `test_phase6_server.cpp`, `KvCache::k_tensor`, `DoubleBufferedPipeline`, `pipeline.cpp`, `AlignedHostBuffer`, `.cached_tokens`, `.vram_bytes`, `.match_kv_prefix`, `kv_cache.cpp`, `KvCache::match_prefix`, `DoubleBufferedPipeline::run_token_step`, `.get`?**
  _High betweenness centrality (0.114) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `GgufTokenizer` (e.g. with `main()` and `HttpServer::handle_chat_completions()`) actually correct?**
  _`GgufTokenizer` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `ModelHyperparams` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._