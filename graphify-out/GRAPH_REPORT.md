# Graph Report - gguf-stream  (2026-12-08)

## Corpus Check
- 47 files · ~87,396 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 4)

## Summary
- 1795 nodes · 3790 edges · 100 communities (84 shown, 16 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 408 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `77f88be2`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- VramRingBuffer
- ModelHyperparams
- string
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
- kv_cache.cpp
- TelemetryReport
- with
- HttpServer
- PipelineConfig
- DoubleBufferedPipeline::run_token_batch
- MappedFile
- http_server.cpp
- evaluate_moe_router
- Slot
- RecurrentState
- SlotMetadata
- TensorLocation
- GgufIndex
- test_phase6_server.cpp
- chat_template.cpp
- memory_pool.cpp
- IoTask
- main
- RequestScheduler
- DoubleBufferedPipeline::execute_moe_layer_batch
- ServerConfig
- add_synth_2d
- HttpServer::handle_chat_completions
- AssistantStreamParser
- HttpRequest
- LayerPlan
- SpeculativeStats
- test_phase8_speculative.cpp
- KvSnapshot
- ExpertTierCache
- CliOptions
- ParsedAssistantOutput
- JVal
- io_uring_reader.cpp
- StaticDecodeGraph
- ChatMessage
- Sampler
- PromptNgramIndex
- test_phase1_phase2.cpp
- steps
- ArchKind
- span
- string_view
- SpeculativeDecoder
- ChatTemplateFamily
- Slot
- align_up_size
- SamplingConfig
- JKind
- KvOffloadMode
- test_phase11_ling_granite.cpp
- IoUringMadviseQueue
- ArchDescriptor
- speculative.cpp
- vram_ring_buffer.cpp
- ExpertTierCache::ExpertTierCache
- test_phase10_gpt_oss.cpp
- .restore_recurrent_checkpoint
- .make_key
- DoubleBufferedPipeline::promote_hot_experts
- HttpServer::handle_cache_stats
- IoUringReader::read_batch
- contact_links
- ExpertTierCache::save_frequency_map
- MadviseRegion
- SpeculativeConfig
- VramExpert
- AtomicFreqRow
- DoubleBufferedPipeline::DoubleBufferedPipeline
- ExpertRef
- IoUringMadviseQueue::Impl
- Type
- TempFileGuard
- VramRingBuffer::get_tensor
- DoubleBufferedPipeline::create_backend

## God Nodes (most connected - your core abstractions)
1. `DoubleBufferedPipeline` - 194 edges
2. `HttpServer` - 87 edges
3. `ModelHyperparams` - 82 edges
4. `KvCache` - 74 edges
5. `ExpertTierCache` - 45 edges
6. `HttpServer::handle_chat_completions()` - 43 edges
7. `PipelineConfig` - 42 edges
8. `GgufTokenizer` - 42 edges
9. `RecurrentState` - 40 edges
10. `VramRingBuffer` - 38 edges

## Surprising Connections (you probably didn't know these)
- `DoubleBufferedPipeline::execute_moe_layer()` --references--> `ExpertTierCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/expert_tier_cache.hpp
- `DoubleBufferedPipeline::execute_moe_layer_batch()` --references--> `ExpertTierCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/expert_tier_cache.hpp
- `DoubleBufferedPipeline::execute_qwen4exp_layer()` --references--> `ExpertTierCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/expert_tier_cache.hpp
- `DoubleBufferedPipeline::execute_qwen4exp_layer_batch()` --references--> `ExpertTierCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/expert_tier_cache.hpp
- `DoubleBufferedPipeline::rebalance_hot_experts()` --references--> `ExpertTierCache`  [INFERRED]
  src/pipeline.cpp → include/onion_gguf/expert_tier_cache.hpp

## Import Cycles
- None detected.

## Communities (100 total, 16 thin omitted)

### Community 0 - "VramRingBuffer"
Cohesion: 0.11
Nodes (5): VramRingBuffer, alignment_, slots_, supports_async_, supports_events_

### Community 1 - "ModelHyperparams"
Cohesion: 0.03
Nodes (60): ModelHyperparams, alignment, arch, attention_scale, context_length, embedding_scale, expert_gating_func, expert_weights_norm (+52 more)

### Community 2 - "string"
Cohesion: 0.24
Nodes (15): add_f32_tensor_2d(), add_f32_tensor_3d(), count_open_fds(), deterministic_weight(), main(), TempFileGuard, path, test_dynamic_expert_rebalance() (+7 more)

### Community 4 - "DoubleBufferedPipeline"
Cohesion: 0.02
Nodes (54): DoubleBufferedPipeline, allow_pinned_dma_, base_vram_bytes_, compute_backend_, cpu_fallback_backend_, cpu_graph_allocr_, cpu_resident_buf_, cpu_resident_meta_ctx_ (+46 more)

### Community 5 - "pipeline.cpp"
Cohesion: 0.10
Nodes (29): AttentionResult, attn_out, k_write, v_write, build_bailingmoe3_kda(), build_bailingmoe3_mla(), build_gqa_attention(), build_mamba2_ssm() (+21 more)

### Community 6 - "KvCache"
Cohesion: 0.06
Nodes (15): KvCache, bounce_buf_, k_caches_, layer_aligned_bytes_, layer_tensor_bytes_, meta_ctx_, n_layers_, ram_store_ (+7 more)

### Community 7 - "VramLayerCache"
Cohesion: 0.07
Nodes (11): VramLayerCache, layer_tensors_, meta_ctx_, pinned_count_, ram_buffer_, ram_count_, ram_layer_ptrs_, vram_buffer_ (+3 more)

### Community 8 - "GgufTokenizer"
Cohesion: 0.06
Nodes (23): GgufTokenizer, chat_template_raw_, id_to_token_, merge_ranks_, special_tokens_, stop_token_ids_, token_to_id_, token_types_ (+15 more)

### Community 9 - "IoUringReader::RingImpl"
Cohesion: 0.09
Nodes (19): IoUringReader::RingImpl, cq_head, cq_ring_mask, cq_ring_mmap, cq_tail, cqes, depth, initialized (+11 more)

### Community 10 - "PinnedHostPool"
Cohesion: 0.10
Nodes (5): PinnedHostPool, cv_, mutex_, slots_, stopping_

### Community 11 - "AlignedHostBuffer"
Cohesion: 0.28
Nodes (6): AlignedHostBuffer, cuda_registered_, ptr_, AlignedHostBuffer::AlignedHostBuffer(), AlignedHostBuffer::operator=(), AlignedHostBuffer::release()

### Community 12 - "IoUringReader"
Cohesion: 0.12
Nodes (6): IoUringReader, file_size_, io_uring_active_, o_direct_active_, queue_depth_, ring_

### Community 13 - "test_phase5_generation.cpp"
Cohesion: 0.19
Nodes (16): add_f32(), count_open_fds(), det_w(), main(), TempFileGuard, path, test_cuda_backend_and_q8_fast_path(), test_flash_attn_and_ram_kv_offload() (+8 more)

### Community 14 - "JsonValue"
Cohesion: 0.14
Nodes (7): JsonArray, JsonObject, JsonParser, pos_, s_, JsonValue, data

### Community 15 - "gguf_parser.cpp"
Cohesion: 0.27
Nodes (9): align_down(), get_float_kv(), get_int_kv(), GgufIndex::load(), is_auxiliary_non_block_tensor(), is_moe_packed_expert_tensor(), is_resident_layer_tensor(), MoeExpertTable::slice_for_expert() (+1 more)

### Community 17 - "kv_cache.cpp"
Cohesion: 0.25
Nodes (11): clear_kv_snapshot_dir(), compute_kv_snapshot_hash(), fnv1a_64(), kv_snapshot_dir_bytes(), KvCache::clear(), KvCache::match_prefix(), KvCache::record_token(), load_kv_snapshot_file() (+3 more)

### Community 18 - "TelemetryReport"
Cohesion: 0.11
Nodes (18): TelemetryReport, bytes_read_nvme, bytes_transferred_pcie, effective_tokens_per_sec, expert_disk_misses, expert_ram_hits, expert_vram_hits, experts_loaded (+10 more)

### Community 19 - "with"
Cohesion: 0.05
Nodes (45): name, runs-on, steps, strategy, RELEASE_TAG, backend, cmake_flags, run_tests (+37 more)

### Community 20 - "HttpServer"
Cohesion: 0.05
Nodes (23): HttpServer, accept_thread_, active_kv_cache_dir_, cached_prompt_tokens_, cfg_, context_checkpoints_, inference_mtx_, kv_cache_dir_mbps_ (+15 more)

### Community 21 - "PipelineConfig"
Cohesion: 0.04
Nodes (45): BackendPreference, Auto, Cpu, Cuda, Vulkan, ExpertPreloadPolicy, Auto, Disk (+37 more)

### Community 22 - "DoubleBufferedPipeline::run_token_batch"
Cohesion: 0.13
Nodes (5): DoubleBufferedPipeline::build_static_decode_graph(), DoubleBufferedPipeline::io_worker_loop(), DoubleBufferedPipeline::prepare_static_decode_inputs(), DoubleBufferedPipeline::run_token_batch(), DoubleBufferedPipeline::run_token_step()

### Community 23 - "MappedFile"
Cohesion: 0.10
Nodes (16): MappedFile, fd_, region_, MmapRegion, length_, ptr_, add_tensor_1d(), add_tensor_2d() (+8 more)

### Community 24 - "http_server.cpp"
Cohesion: 0.12
Nodes (25): AssistantStreamParser::feed(), AssistantStreamParser::is_allowed_tool_name(), find_balanced_json_end(), format_tool_calls_json(), HttpServer::cors_headers(), HttpServer::is_client_disconnected(), HttpServer::pinned_slot_has_tools(), HttpServer::pinned_slot_token_count() (+17 more)

### Community 25 - "evaluate_moe_router"
Cohesion: 0.22
Nodes (4): ExpertSelection, expert_ids, weights, evaluate_moe_router()

### Community 26 - "Slot"
Cohesion: 0.22
Nodes (9): Slot, buffer, meta, state, SlotState, FREE, IN_DMA, READING_NVME (+1 more)

### Community 27 - "RecurrentState"
Cohesion: 0.09
Nodes (13): RecurrentState, conv_states_, meta_ctx_, ple_conv_states_, recurrent_count_, ssm_states_, vram_buffer_, RecurrentState::clear() (+5 more)

### Community 28 - "SlotMetadata"
Cohesion: 0.25
Nodes (7): SlotMetadata, bytes_read, layer_idx, nvme_read_ms, tensor_host_offsets, PinnedHostPool::acquire_for_dma(), PinnedHostPool::mark_ready_for_dma()

### Community 29 - "TensorLocation"
Cohesion: 0.08
Nodes (19): MoeExpertTable, down_exps, gate_exps, is_moe, n_experts, n_experts_used, up_exps, padded_tensor_vram_bytes() (+11 more)

### Community 30 - "GgufIndex"
Cohesion: 0.14
Nodes (12): GgufIndex, backend_is_cuda(), count_kv_attention_layers(), DoubleBufferedPipeline::resolve_kv_type(), infer_kv_dim(), probe_flash_attn_support(), resolve_kv_offload_mode(), vulkan_device_has_int_dot() (+4 more)

### Community 31 - "test_phase6_server.cpp"
Cohesion: 0.07
Nodes (42): UniqueFd, fd_, HttpServer::stop(), add_f32(), connect_localhost(), count_open_fds(), det_w(), http_exchange() (+34 more)

### Community 32 - "chat_template.cpp"
Cohesion: 0.18
Nodes (20): ToolFunctionDef, description, name, parameters_json, build_tools_system_block(), exec_jinja_block(), find_tag_block(), format_assistant_content() (+12 more)

### Community 33 - "memory_pool.cpp"
Cohesion: 0.22
Nodes (6): PinnedHostPool::acquire_for_read(), PinnedHostPool::all_pinned(), PinnedHostPool::PinnedHostPool(), PinnedHostPool::release_slot(), PinnedHostPool::reset_all(), PinnedHostPool::shutdown()

### Community 34 - "IoTask"
Cohesion: 0.67
Nodes (3): IoTask, host_slot, layer_idx

### Community 35 - "main"
Cohesion: 0.14
Nodes (7): bind_flag(), FlagHandler, FlagTable, main(), parse_cli_args(), parse_enum(), print_usage()

### Community 36 - "RequestScheduler"
Cohesion: 0.10
Nodes (11): RequestScheduler, active_, cv_, mtx_, queue_, stopped_, HttpServer::enqueue_inference_request(), HttpServer::handle_cache_clear() (+3 more)

### Community 37 - "DoubleBufferedPipeline::execute_moe_layer_batch"
Cohesion: 0.18
Nodes (13): DoubleBufferedPipeline::compute_logits(), DoubleBufferedPipeline::embed_token(), DoubleBufferedPipeline::execute_moe_layer(), DoubleBufferedPipeline::execute_moe_layer_batch(), DoubleBufferedPipeline::execute_qwen4exp_layer(), DoubleBufferedPipeline::execute_qwen4exp_layer_batch(), DoubleBufferedPipeline::fetch_ple_embedding(), DoubleBufferedPipeline::mmap_warmup_loop() (+5 more)

### Community 38 - "ServerConfig"
Cohesion: 0.08
Nodes (23): ServerConfig, api_key, backlog, chat_template, clear_cache_on_start, cors_origin, custom_chat_template, draft_max (+15 more)

### Community 39 - "add_synth_2d"
Cohesion: 0.52
Nodes (4): add_synth_2d(), add_synth_3d(), generate_synthetic_model(), synth_val()

### Community 40 - "HttpServer::handle_chat_completions"
Cohesion: 0.13
Nodes (13): NgramSpecStats, accepted, fallback_steps, proposed, rounds, decode_chat_piece(), HttpServer::handle_chat_completions(), HttpServer::handle_completions() (+5 more)

### Community 41 - "AssistantStreamParser"
Cohesion: 0.10
Nodes (20): AssistantStreamParser, allowed_tools_, buf_, Mode, Content, HarmonyToolCall, Reasoning, ToolCall (+12 more)

### Community 42 - "HttpRequest"
Cohesion: 0.12
Nodes (13): HttpRequest, body, headers, method, path, QueuedRequest, client_fd, enqueued_at (+5 more)

### Community 43 - "LayerPlan"
Cohesion: 0.17
Nodes (12): LayerPlan, is_mla, is_nextn, is_ple, is_recurrent, is_swa, layer_idx, moe (+4 more)

### Community 44 - "SpeculativeStats"
Cohesion: 0.10
Nodes (19): SpeculativeStats, draft_ms, draft_tokens_accepted, draft_tokens_proposed, total_tokens_emitted, verification_passes, verify_ms, add_2d() (+11 more)

### Community 45 - "test_phase8_speculative.cpp"
Cohesion: 0.18
Nodes (10): count_open_fds(), det_weight(), main(), write_synthetic_qwen25_dense_gguf(), write_synthetic_qwen2moe_gguf(), count_open_fds(), det_weight(), main() (+2 more)

### Community 46 - "KvSnapshot"
Cohesion: 0.20
Nodes (6): KvSnapshot, k_data, recurrent_data, tokens, v_data, HttpServer::save_active_prefix_slot()

### Community 49 - "ExpertTierCache"
Cohesion: 0.09
Nodes (9): ExpertTierCache, meta_ctx_, ram_count_, ram_map_, ram_slabs_, total_experts_, vram_buffer_, vram_count_ (+1 more)

### Community 50 - "CliOptions"
Cohesion: 0.09
Nodes (22): CliOptions, benchmark, cfg, chat_flag, chat_template_file, clear_cache_flag, clear_cache_only, interactive_flag (+14 more)

### Community 51 - "ParsedAssistantOutput"
Cohesion: 0.11
Nodes (16): ContextCheckpoint, pos, recurrent_data, ParsedAssistantOutput, content, has_reasoning, reasoning_content, tool_calls (+8 more)

### Community 52 - "JVal"
Cohesion: 0.11
Nodes (13): JVal, b, i, kind, loop_idx, loop_len, msg, msgs (+5 more)

### Community 53 - "io_uring_reader.cpp"
Cohesion: 0.12
Nodes (3): IoUringReader::IoUringReader(), IoUringUnavailable, sys_io_uring_setup()

### Community 54 - "StaticDecodeGraph"
Cohesion: 0.11
Nodes (13): StaticDecodeGraph, active, allocr, argmax_t, ctx, graph, kq_mask_swa_t, kq_mask_t (+5 more)

### Community 55 - "ChatMessage"
Cohesion: 0.13
Nodes (14): ChatMessage, content, name, role, tool_call_id, tool_calls, JinjaRenderOptions, add_generation_prompt (+6 more)

### Community 56 - "Sampler"
Cohesion: 0.17
Nodes (8): Sampler, cfg_, recent_tokens_, rng_, Sampler::accept(), Sampler::compute_probs(), Sampler::sample(), Sampler::sample_from_probs()

### Community 57 - "PromptNgramIndex"
Cohesion: 0.15
Nodes (7): PromptNgramIndex, indexed_end_, map3_, map4_, tokens_, PromptNgramIndex::append(), PromptNgramIndex::append_and_draft()

### Community 58 - "test_phase1_phase2.cpp"
Cohesion: 0.24
Nodes (12): add_f32_tensor(), count_open_fds(), deterministic_weight(), main(), TempFileGuard, path, test_double_buffered_pipeline(), test_error_paths_and_raii() (+4 more)

### Community 59 - "steps"
Cohesion: 0.12
Nodes (15): runs-on, steps, jobs, build-and-test, name, on, pull_request, push (+7 more)

### Community 60 - "ArchKind"
Cohesion: 0.12
Nodes (16): ArchKind, BailingMoe, BailingMoe2, BailingMoe3, GptOss, Granite, GraniteHybrid, GraniteMoe (+8 more)

### Community 61 - "span"
Cohesion: 0.23
Nodes (7): ReadvRequest, aligned_offset, iovs, IoUringReader::readv_batch(), IoUringReader::readv_scatter(), preadv_exact(), validate_readv_request()

### Community 62 - "string_view"
Cohesion: 0.37
Nodes (3): JinjaEval, err, vars

### Community 63 - "SpeculativeDecoder"
Cohesion: 0.16
Nodes (7): SpeculativeDecoder, rng_, sampler_, elapsed_ms(), SpeculativeDecoder::argmax_token(), SpeculativeDecoder::prefill(), SpeculativeDecoder::step_round()

### Community 64 - "ChatTemplateFamily"
Cohesion: 0.15
Nodes (14): ChatTemplateFamily, Auto, ChatML, DeepSeek, Gemma, Granite, Harmony, Ling (+6 more)

### Community 65 - "Slot"
Cohesion: 0.17
Nodes (6): Slot, compute_done_event, dma_done_event, meta_ctx, tensors, vram_buffer

### Community 66 - "align_up_size"
Cohesion: 0.32
Nodes (9): align_up_size(), HttpServer::start(), KvCache::commit_layer_kv(), KvCache::export_prefix_snapshot(), KvCache::import_prefix_snapshot(), KvCache::prepare_layer_kv(), KvCache::truncate_to(), pread_all() (+1 more)

### Community 67 - "SamplingConfig"
Cohesion: 0.17
Nodes (10): SamplingConfig, greedy, min_p, repeat_last_n, repeat_penalty, seed, temp, top_k (+2 more)

### Community 68 - "JKind"
Cohesion: 0.17
Nodes (12): JKind, Bool, Int, LoopObj, MessagesList, MsgObj, None, Str (+4 more)

### Community 70 - "KvOffloadMode"
Cohesion: 0.24
Nodes (7): KvOffloadMode, Disk, Ram, Vram, KvCache::estimate_vram_bytes(), KvCache::KvCache(), resolve_model_kv_cache_dir()

### Community 71 - "test_phase11_ling_granite.cpp"
Cohesion: 0.44
Nodes (9): count_open_fds(), det_weight(), main(), test_granite_and_ling_templates(), verify_granite_moe_batch_parity(), verify_model_on_backend(), write_synthetic_granite_hybrid_gguf(), write_synthetic_granite_moe_gguf() (+1 more)

### Community 72 - "IoUringMadviseQueue"
Cohesion: 0.20
Nodes (4): IoUringMadviseQueue, impl_, io_uring_active_, IoUringMadviseQueue::IoUringMadviseQueue()

### Community 73 - "ArchDescriptor"
Cohesion: 0.20
Nodes (10): ArchDescriptor, is_bailingmoe, is_bailingmoe3, is_gpt_oss, is_granite, is_mamba2_hybrid, is_qwen2, is_qwen4exp (+2 more)

### Community 74 - "speculative.cpp"
Cohesion: 0.36
Nodes (7): Clock, PromptNgramIndex::draft(), PromptNgramIndex::hash3(), PromptNgramIndex::hash4(), PromptNgramIndex::index_tail_delayed(), PromptNgramIndex::reset(), splitmix64()

### Community 75 - "vram_ring_buffer.cpp"
Cohesion: 0.33
Nodes (6): VramRingBuffer::record_compute_done(), VramRingBuffer::upload_slot_async(), VramRingBuffer::upload_slot_async_ptrs(), VramRingBuffer::VramRingBuffer(), VramRingBuffer::wait_compute_done(), VramRingBuffer::wait_dma_done()

### Community 76 - "ExpertTierCache::ExpertTierCache"
Cohesion: 0.28
Nodes (6): RebalanceResult, elapsed_ms, swapped, ExpertTierCache::ExpertTierCache(), ExpertTierCache::load_frequency_map(), ExpertTierCache::rebalance_hot_experts()

### Community 77 - "test_phase10_gpt_oss.cpp"
Cohesion: 0.39
Nodes (6): count_open_fds(), det_weight(), main(), run_gpt_oss_backend_test(), test_harmony_chat_template(), write_synthetic_gpt_oss_gguf()

### Community 81 - ".make_key"
Cohesion: 0.29
Nodes (6): RamExpert, down, gate, up, ExpertTierCache::find_ram(), ExpertTierCache::find_vram()

### Community 84 - "IoUringReader::read_batch"
Cohesion: 0.33
Nodes (7): ReadRequest, aligned_dst, aligned_len, aligned_offset, IoUringReader::read_batch(), pread_exact(), validate_request()

### Community 85 - "contact_links"
Cohesion: 0.33
Nodes (5): blank_issues_enabled, contact_links, about, name, url

### Community 86 - "ExpertTierCache::save_frequency_map"
Cohesion: 0.33
Nodes (5): ExpertFreqEntry, count, expert_id, layer_idx, ExpertTierCache::save_frequency_map()

### Community 87 - "MadviseRegion"
Cohesion: 0.33
Nodes (5): MadviseRegion, addr, len, IoUringMadviseQueue::advise_willneed_batch(), sys_io_uring_enter()

### Community 88 - "SpeculativeConfig"
Cohesion: 0.33
Nodes (5): SpeculativeConfig, draft_model_path, draft_steps, draft_vram_budget_mb, build_draft_pipeline_config()

### Community 89 - "VramExpert"
Cohesion: 0.40
Nodes (4): VramExpert, down, gate, up

### Community 90 - "AtomicFreqRow"
Cohesion: 0.40
Nodes (3): AtomicFreqRow, counts, size

### Community 92 - "ExpertRef"
Cohesion: 0.40
Nodes (5): ExpertRef, expert_id, layer_idx, ram_footprint, vram_footprint

### Community 94 - "Type"
Cohesion: 0.50
Nodes (4): Type, Lit, Stmt, Var

### Community 95 - "TempFileGuard"
Cohesion: 0.50
Nodes (3): TempFileGuard, active, path

## Knowledge Gaps
- **567 isolated node(s):** `Auto`, `ChatML`, `Llama3`, `Gemma`, `Mistral` (+562 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 897 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **16 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DoubleBufferedPipeline` connect `DoubleBufferedPipeline` to `VramRingBuffer`, `pipeline.hpp`, `pipeline.cpp`, `KvCache`, `VramLayerCache`, `PinnedHostPool`, `AlignedHostBuffer`, `IoUringReader`, `TelemetryReport`, `HttpServer`, `PipelineConfig`, `DoubleBufferedPipeline::run_token_batch`, `MappedFile`, `RecurrentState`, `TensorLocation`, `GgufIndex`, `IoTask`, `main`, `RequestScheduler`, `DoubleBufferedPipeline::execute_moe_layer_batch`, `HttpServer::handle_chat_completions`, `KvSnapshot`, `.vram_bytes`, `.match_kv_prefix`, `ExpertTierCache`, `StaticDecodeGraph`, `SpeculativeDecoder`, `SamplingConfig`, `KvOffloadMode`, `.estimate_vram_bytes`, `.restore_recurrent_checkpoint`, `DoubleBufferedPipeline::promote_hot_experts`, `HttpServer::handle_cache_stats`, `AtomicFreqRow`, `DoubleBufferedPipeline::DoubleBufferedPipeline`, `DoubleBufferedPipeline::create_backend`, `.is_ram_pinned`, `.ram_bytes`?**
  _High betweenness centrality (0.295) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `DoubleBufferedPipeline` (e.g. with `HttpServer::handle_chat_completions()` and `HttpServer::handle_completions()`) actually correct?**
  _`DoubleBufferedPipeline` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Auto`, `ChatML`, `Llama3` to the rest of the system?**
  _567 weakly-connected nodes found - possible missing edges._
- **Should `VramRingBuffer` be split into smaller, more focused modules?**
  _Cohesion score 0.1111111111111111 - nodes in this community are weakly interconnected._
- **Why does `ModelHyperparams` connect `ModelHyperparams` to `pipeline.hpp`, `pipeline.cpp`, `ArchDescriptor`, `.find_arch_descriptor`, `gguf_parser.cpp`, `ArchKind`, `TensorLocation`, `GgufIndex`?**
  _High betweenness centrality (0.115) - this node is a cross-community bridge._
- **Are the 16 inferred relationships involving `KvCache` (e.g. with `.export_kv_snapshot()` and `.import_kv_snapshot()`) actually correct?**
  _`KvCache` has 16 INFERRED edges - model-reasoned connections that need verification._
- **Should `ModelHyperparams` be split into smaller, more focused modules?**
  _Cohesion score 0.03278688524590164 - nodes in this community are weakly interconnected._