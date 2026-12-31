# Graph Report - gguf-stream  (2026-12-11)

## Corpus Check
- 115 files · ~103,624 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 4)

## Summary
- 2203 nodes · 5033 edges · 111 communities (97 shown, 14 thin omitted)
- Extraction: 86% EXTRACTED · 14% INFERRED · 0% AMBIGUOUS · INFERRED: 712 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `333fb998`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- ModelHyperparams
- DoubleBufferedPipeline::moe_batch_experts
- string
- HttpServer
- DoubleBufferedPipeline
- VramLayerCache
- DoubleBufferedPipeline::execute_moe_layer
- GgufTokenizer
- GgufIndex
- IoUringReader::RingImpl
- RequestScheduler
- JVal
- PipelineConfig
- test_phase5_generation.cpp
- JsonValue
- gguf_parser.cpp
- align_up_size
- run_agent
- KvCache
- with
- CliOptions
- TelemetryReport
- RecurrentState
- test_phase13_mmap_hybrid_bailing3.cpp
- ToolRegistry
- ExpertSelection
- http_endpoints.cpp
- http_tool_parse.hpp
- AssistantStreamParser
- TensorLocation
- ToolFunctionDef
- test_phase6_server.cpp
- ServerConfig
- memory_pool.cpp
- ExpertTierCache
- main
- McpClient
- ArchKind
- PinnedHostPool
- tool_registry.cpp
- PromptNgramIndex
- ChatMessage
- http_scheduler.cpp
- ParsedTurn
- SpeculativeStats
- vector
- IoUringReader::RingImpl
- SpeculativeDecoder
- Sampler
- JsonParser
- ChatCompletionRequest
- ChatTemplateFamily
- ParsedAssistantOutput
- StaticDecodeGraph
- HttpServer::start
- cli_config.cpp
- resolve_and_format_chat_messages
- IoUringReader
- steps
- ReadvRequest
- mcp_client.cpp
- JKind
- kv_snapshot.cpp
- ArchDescriptor
- VramRingBuffer
- ExpertTierCache::save_frequency_map
- SamplingConfig
- speculative.cpp
- probe_hardware
- span
- mcp_echo_time_server.py
- IoUringMadviseQueue
- ReadRequest
- AlignedHostBuffer
- Slot
- GqaBatchResult
- HardwareProbe
- .get
- SlotMetadata
- JTok
- RamExpert
- DoubleBufferedPipeline::promote_hot_experts
- McpServerSpec
- contact_links
- add_synth_2d
- KdaResult
- KvSnapshot
- ExpertPreloadPolicy
- SpeculativeConfig
- TempFileGuard
- VramExpert
- BackendPreference
- AtomicFreqRow
- TierPolicy
- Mode
- ToolParam
- ExpertRef
- IoUringUnavailable
- IoUringMadviseQueue::Impl
- IoUringMadviseQueue::Impl
- find_call
- RebalanceResult
- IoTask
- KvCache::k_tensor
- KvCache::match_prefix

## God Nodes (most connected - your core abstractions)
1. `DoubleBufferedPipeline` - 220 edges
2. `HttpServer` - 93 edges
3. `ModelHyperparams` - 84 edges
4. `KvCache` - 75 edges
5. `GgufTokenizer` - 49 edges
6. `PipelineConfig` - 48 edges
7. `ExpertTierCache` - 47 edges
8. `VramRingBuffer` - 45 edges
9. `CliOptions` - 43 edges
10. `RecurrentState` - 40 edges

## Surprising Connections (you probably didn't know these)
- `DoubleBufferedPipeline::execute_qwen4exp_layer_batch()` --calls--> `find_resident()`  [INFERRED]
  src/architectures/qwen4exp_batch.cpp → include/onion_gguf/architectures/attention.hpp
- `DoubleBufferedPipeline::execute_qwen4exp_layer()` --calls--> `find_resident()`  [INFERRED]
  src/architectures/qwen4exp_deltanet.cpp → include/onion_gguf/architectures/attention.hpp
- `DoubleBufferedPipeline::embed_token()` --calls--> `find_resident()`  [INFERRED]
  src/runtime/pipeline_embed.cpp → include/onion_gguf/architectures/attention.hpp
- `DoubleBufferedPipeline::moe_batch_experts()` --calls--> `find_resident_or_null()`  [INFERRED]
  src/architectures/moe_layer_batch_experts.cpp → include/onion_gguf/architectures/attention.hpp
- `DoubleBufferedPipeline::moe_ffn_forward()` --calls--> `find_resident_or_null()`  [INFERRED]
  src/architectures/moe_layer_ffn.cpp → include/onion_gguf/architectures/attention.hpp

## Import Cycles
- None detected.

## Communities (111 total, 14 thin omitted)

### Community 0 - "ModelHyperparams"
Cohesion: 0.03
Nodes (60): ModelHyperparams, alignment, arch, attention_scale, context_length, embedding_scale, expert_gating_func, expert_weights_norm (+52 more)

### Community 1 - "DoubleBufferedPipeline::moe_batch_experts"
Cohesion: 0.06
Nodes (26): LayerPlan, is_mla, is_nextn, is_ple, is_recurrent, is_swa, layer_idx, moe (+18 more)

### Community 2 - "string"
Cohesion: 0.22
Nodes (15): add_f32_tensor_2d(), add_f32_tensor_3d(), count_open_fds(), deterministic_weight(), main(), TempFileGuard, path, test_dynamic_expert_rebalance() (+7 more)

### Community 3 - "HttpServer"
Cohesion: 0.05
Nodes (26): next_completion_id(), unix_timestamp_now(), HttpServer, accept_thread_, active_kv_cache_dir_, cached_prompt_tokens_, cfg_, context_checkpoints_ (+18 more)

### Community 4 - "DoubleBufferedPipeline"
Cohesion: 0.02
Nodes (60): DoubleBufferedPipeline, allow_pinned_dma_, base_vram_bytes_, compute_backend_, cpu_fallback_backend_, cpu_graph_allocr_, cpu_resident_buf_, cpu_resident_meta_ctx_ (+52 more)

### Community 5 - "VramLayerCache"
Cohesion: 0.05
Nodes (14): VramLayerCache, layer_tensors_, meta_ctx_, pinned_count_, ram_buffer_, ram_count_, ram_layer_ptrs_, vram_buffer_ (+6 more)

### Community 6 - "DoubleBufferedPipeline::execute_moe_layer"
Cohesion: 0.08
Nodes (26): AttentionResult, attn_out, k_write, v_write, find_resident(), find_resident_or_null(), LayerTensorView, layer_idx (+18 more)

### Community 7 - "GgufTokenizer"
Cohesion: 0.06
Nodes (24): GgufTokenizer, chat_template_raw_, id_to_token_, is_spm_, merge_ranks_, special_tokens_, stop_token_ids_, token_to_id_ (+16 more)

### Community 8 - "GgufIndex"
Cohesion: 0.09
Nodes (13): GgufIndex, backend_is_cuda(), infer_kv_dim(), probe_flash_attn_support(), RecurrentState::RecurrentState(), DoubleBufferedPipeline::resolve_kv_type(), vulkan_device_has_int_dot(), DoubleBufferedPipeline::embed_token() (+5 more)

### Community 9 - "IoUringReader::RingImpl"
Cohesion: 0.09
Nodes (18): sys_io_uring_setup(), IoUringReader::RingImpl, cq_head, cq_ring_mask, cq_ring_mmap, cq_tail, cqes, depth (+10 more)

### Community 10 - "RequestScheduler"
Cohesion: 0.08
Nodes (16): json_escape(), RequestScheduler, active_, cv_, mtx_, queue_, stopped_, HttpServer::handle_cache_clear() (+8 more)

### Community 11 - "JVal"
Cohesion: 0.15
Nodes (16): JinjaEval, err, vars, JVal, b, i, kind, loop_idx (+8 more)

### Community 12 - "PipelineConfig"
Cohesion: 0.06
Nodes (34): PipelineConfig, backend, ctx_size, dynamic_expert_cache, eval_batch_size, expert_map_load_path, expert_map_save_path, expert_profile_tokens (+26 more)

### Community 13 - "test_phase5_generation.cpp"
Cohesion: 0.21
Nodes (16): add_f32(), count_open_fds(), det_w(), main(), TempFileGuard, path, test_cuda_backend_and_q8_fast_path(), test_flash_attn_and_ram_kv_offload() (+8 more)

### Community 14 - "JsonValue"
Cohesion: 0.23
Nodes (4): json_stringify(), JsonArray, JsonValue, data

### Community 15 - "gguf_parser.cpp"
Cohesion: 0.31
Nodes (7): get_float_kv(), get_int_kv(), GgufIndex::load(), is_auxiliary_non_block_tensor(), is_moe_packed_expert_tensor(), is_resident_layer_tensor(), parse_block_index()

### Community 16 - "align_up_size"
Cohesion: 0.09
Nodes (16): align_down(), align_up_size(), padded_tensor_vram_bytes(), KvOffloadMode, Disk, Ram, Vram, DoubleBufferedPipeline::fetch_ple_embedding() (+8 more)

### Community 17 - "run_agent"
Cohesion: 0.14
Nodes (10): decode_piece(), default_agent_system_prompt(), prompt_approval(), run_agent(), run_interactive_chat(), run_generate(), HttpServer::compute_static_prefix_len(), HttpServer::parse_chat_request() (+2 more)

### Community 18 - "KvCache"
Cohesion: 0.06
Nodes (16): KvCache, bounce_buf_, k_caches_, layer_aligned_bytes_, layer_tensor_bytes_, meta_ctx_, n_layers_, ram_store_ (+8 more)

### Community 19 - "with"
Cohesion: 0.05
Nodes (45): name, runs-on, steps, strategy, RELEASE_TAG, backend, cmake_flags, run_tests (+37 more)

### Community 20 - "CliOptions"
Cohesion: 0.06
Nodes (31): CliOptions, agent_flag, auto_approve, benchmark, cfg, chat_flag, chat_template_file, clear_cache_flag (+23 more)

### Community 21 - "TelemetryReport"
Cohesion: 0.07
Nodes (21): TelemetryReport, bytes_read_nvme, bytes_transferred_pcie, effective_tokens_per_sec, expert_disk_misses, expert_ram_hits, expert_vram_hits, experts_loaded (+13 more)

### Community 22 - "RecurrentState"
Cohesion: 0.09
Nodes (13): RecurrentState, conv_states_, meta_ctx_, ple_conv_states_, recurrent_count_, ssm_states_, vram_buffer_, RecurrentState::clear() (+5 more)

### Community 23 - "test_phase13_mmap_hybrid_bailing3.cpp"
Cohesion: 0.10
Nodes (17): MappedFile, fd_, region_, MmapRegion, length_, ptr_, DoubleBufferedPipeline::mmap_warmup_loop(), add_tensor_1d() (+9 more)

### Community 24 - "ToolRegistry"
Cohesion: 0.10
Nodes (15): ToolDef, description, handler, name, parameters_json, params, side_effect, ToolRegistry (+7 more)

### Community 25 - "ExpertSelection"
Cohesion: 0.30
Nodes (7): ExpertSelection, expert_ids, weights, evaluate_moe_router(), evaluate_moe_router_batch(), finish_selection(), select_top_k()

### Community 26 - "http_endpoints.cpp"
Cohesion: 0.10
Nodes (11): NgramSpecStats, accepted, fallback_steps, proposed, rounds, verify_ngram_draft(), HttpServer::pinned_slot_has_tools(), HttpServer::pinned_slot_token_count() (+3 more)

### Community 27 - "http_tool_parse.hpp"
Cohesion: 0.17
Nodes (18): is_valid_json_number(), next_tool_call_id(), to_lower_ascii(), trim_ascii(), decode_chat_piece(), find_balanced_json_end(), format_tool_calls_json(), is_strict_prefix() (+10 more)

### Community 28 - "AssistantStreamParser"
Cohesion: 0.12
Nodes (17): AssistantStreamParser, allowed_tools_, buf_, reasoning_closed_, reasoning_format_, tool_call_count_, tools_active_, trim_next_content_ws_ (+9 more)

### Community 29 - "TensorLocation"
Cohesion: 0.14
Nodes (10): TensorLocation, aligned_offset, aligned_size, head_pad, n_dims, name, ne, raw_file_offset (+2 more)

### Community 30 - "ToolFunctionDef"
Cohesion: 0.14
Nodes (14): ToolFunctionDef, description, name, parameters_json, find_tag_block(), render_custom_chat_template(), replace_all_str(), format_chat_messages() (+6 more)

### Community 31 - "test_phase6_server.cpp"
Cohesion: 0.06
Nodes (45): UniqueFd, fd_, HttpServer::is_client_disconnected(), HttpServer::stop(), add_f32(), connect_localhost(), count_open_fds(), det_w() (+37 more)

### Community 32 - "ServerConfig"
Cohesion: 0.08
Nodes (23): ServerConfig, api_key, backlog, chat_template, clear_cache_on_start, cors_origin, custom_chat_template, draft_max (+15 more)

### Community 33 - "memory_pool.cpp"
Cohesion: 0.25
Nodes (6): PinnedHostPool::acquire_for_read(), PinnedHostPool::all_pinned(), PinnedHostPool::PinnedHostPool(), PinnedHostPool::release_slot(), PinnedHostPool::reset_all(), PinnedHostPool::shutdown()

### Community 34 - "ExpertTierCache"
Cohesion: 0.09
Nodes (10): ExpertTierCache, meta_ctx_, ram_count_, ram_map_, ram_slabs_, total_experts_, vram_buffer_, vram_count_ (+2 more)

### Community 35 - "main"
Cohesion: 0.25
Nodes (4): main(), parse_cli_args(), parse_enum(), print_usage()

### Community 36 - "McpClient"
Cohesion: 0.12
Nodes (11): McpClient, next_id_, pid_, read_buf_, read_fd_, spec_, write_fd_, McpClient::call_tool() (+3 more)

### Community 37 - "ArchKind"
Cohesion: 0.10
Nodes (21): ArchKind, BailingMoe, BailingMoe2, BailingMoe3, Cohere, CommandR, DeepSeek2, GptOss (+13 more)

### Community 38 - "PinnedHostPool"
Cohesion: 0.10
Nodes (5): PinnedHostPool, cv_, mutex_, slots_, stopping_

### Community 39 - "tool_registry.cpp"
Cohesion: 0.23
Nodes (13): JsonObject, arg_int(), arg_str(), looks_binary(), read_file_text(), register_builtin_tools(), require_str(), resolve_confined() (+5 more)

### Community 40 - "PromptNgramIndex"
Cohesion: 0.16
Nodes (8): PromptNgramIndex, indexed_end_, map3_, map4_, tokens_, PromptNgramIndex::draft(), PromptNgramIndex::index_tail_delayed(), PromptNgramIndex::reset()

### Community 41 - "ChatMessage"
Cohesion: 0.13
Nodes (12): ChatMessage, content, name, role, tool_call_id, tool_calls, ToolCall, arguments (+4 more)

### Community 42 - "http_scheduler.cpp"
Cohesion: 0.09
Nodes (15): HttpRequest, body, headers, method, path, QueuedRequest, client_fd, enqueued_at (+7 more)

### Community 43 - "ParsedTurn"
Cohesion: 0.14
Nodes (9): ParsedTurn, content, has_reasoning, reasoning, tool_calls, parse_agent_turn(), main(), test_mock_multi_turn() (+1 more)

### Community 44 - "SpeculativeStats"
Cohesion: 0.10
Nodes (19): SpeculativeStats, draft_ms, draft_tokens_accepted, draft_tokens_proposed, total_tokens_emitted, verification_passes, verify_ms, add_2d() (+11 more)

### Community 45 - "vector"
Cohesion: 0.05
Nodes (31): Clock, elapsed_ms(), bind_flag(), FlagHandler, FlagTable, run_server(), count_open_fds(), det_weight() (+23 more)

### Community 46 - "IoUringReader::RingImpl"
Cohesion: 0.16
Nodes (9): MadviseRegion, addr, len, IoUringMadviseQueue::advise_willneed_batch(), IoUringReader::readv_scatter(), IoUringReader::RingImpl, initialized, ring (+1 more)

### Community 47 - "SpeculativeDecoder"
Cohesion: 0.15
Nodes (6): SpeculativeDecoder, rng_, sampler_, SpeculativeDecoder::argmax_token(), SpeculativeDecoder::prefill(), SpeculativeDecoder::step_round()

### Community 48 - "Sampler"
Cohesion: 0.17
Nodes (8): Sampler, cfg_, recent_tokens_, rng_, Sampler::accept(), Sampler::compute_probs(), Sampler::sample(), Sampler::sample_from_probs()

### Community 49 - "JsonParser"
Cohesion: 0.30
Nodes (3): JsonParser, pos_, s_

### Community 50 - "ChatCompletionRequest"
Cohesion: 0.12
Nodes (15): ChatCompletionRequest, allowed_tool_names, formatted_prompt, max_tokens, messages, prompt_ids, samp_cfg, stop_seqs (+7 more)

### Community 51 - "ChatTemplateFamily"
Cohesion: 0.15
Nodes (14): ChatTemplateFamily, Auto, ChatML, DeepSeek, Gemma, Granite, Harmony, Ling (+6 more)

### Community 52 - "ParsedAssistantOutput"
Cohesion: 0.14
Nodes (13): ParsedAssistantOutput, content, has_reasoning, reasoning_content, tool_calls, StreamDeltaEvent, Kind, Content (+5 more)

### Community 54 - "StaticDecodeGraph"
Cohesion: 0.11
Nodes (13): StaticDecodeGraph, active, allocr, argmax_t, ctx, graph, kq_mask_swa_t, kq_mask_t (+5 more)

### Community 55 - "HttpServer::start"
Cohesion: 0.18
Nodes (4): clear_kv_snapshot_dir(), kv_snapshot_dir_bytes(), resolve_model_kv_cache_dir(), HttpServer::start()

### Community 56 - "cli_config.cpp"
Cohesion: 0.24
Nodes (9): Tier2ComputePolicy, Auto, Cpu, GpuStream, apply_config_file(), parse_kv_type(), parse_preload(), parse_tier() (+1 more)

### Community 57 - "resolve_and_format_chat_messages"
Cohesion: 0.27
Nodes (8): JinjaRenderOptions, add_generation_prompt, bos_token, enable_thinking, eos_token, exec_jinja_block(), render_jinja_chat_template(), resolve_and_format_chat_messages()

### Community 58 - "IoUringReader"
Cohesion: 0.07
Nodes (20): IoUringReader, file_size_, io_uring_active_, o_direct_active_, queue_depth_, ring_, IoUringReader::IoUringReader(), IoUringReader::IoUringReader() (+12 more)

### Community 59 - "steps"
Cohesion: 0.12
Nodes (15): runs-on, steps, jobs, build-and-test, name, on, pull_request, push (+7 more)

### Community 60 - "ReadvRequest"
Cohesion: 0.23
Nodes (7): ReadvRequest, aligned_offset, iovs, preadv_exact(), validate_readv_request(), IoUringReader::readv_batch(), IoUringReader::readv_batch()

### Community 61 - "mcp_client.cpp"
Cohesion: 0.32
Nodes (6): load_mcp_servers(), mcp_result_text(), McpClient::read_line(), McpClient::register_tools(), McpClient::request(), ToolRegistry::call()

### Community 62 - "JKind"
Cohesion: 0.17
Nodes (12): JKind, Bool, Int, LoopObj, MessagesList, MsgObj, None, Str (+4 more)

### Community 63 - "kv_snapshot.cpp"
Cohesion: 0.39
Nodes (8): compute_kv_snapshot_hash(), fnv1a_64(), load_kv_snapshot_file(), pread_all(), probe_storage_read_mbps(), pwrite_all(), save_kv_snapshot_file(), snapshot_file_path()

### Community 64 - "ArchDescriptor"
Cohesion: 0.18
Nodes (11): ArchDescriptor, is_bailingmoe, is_bailingmoe3, is_cohere, is_gpt_oss, is_granite, is_mamba2_hybrid, is_qwen2 (+3 more)

### Community 65 - "VramRingBuffer"
Cohesion: 0.06
Nodes (21): VramRingBuffer, alignment_, Slot, compute_done_event, dma_done_event, meta_ctx, tensors, vram_buffer (+13 more)

### Community 66 - "ExpertTierCache::save_frequency_map"
Cohesion: 0.20
Nodes (7): ExpertFreqEntry, count, expert_id, layer_idx, ExpertTierCache::load_frequency_map(), ExpertTierCache::save_frequency_map(), DoubleBufferedPipeline::save_expert_map()

### Community 67 - "SamplingConfig"
Cohesion: 0.18
Nodes (9): SamplingConfig, greedy, min_p, repeat_last_n, repeat_penalty, seed, temp, top_k (+1 more)

### Community 68 - "speculative.cpp"
Cohesion: 0.27
Nodes (7): Clock, PromptNgramIndex::append(), PromptNgramIndex::append_and_draft(), PromptNgramIndex::hash3(), PromptNgramIndex::hash4(), SpeculativeDecoder::SpeculativeDecoder(), splitmix64()

### Community 69 - "probe_hardware"
Cohesion: 0.20
Nodes (10): apply_auto_hardware_defaults(), detect_available_ram_bytes(), detect_physical_cores(), MemInfo, available, total, probe_hardware(), read_meminfo() (+2 more)

### Community 71 - "mcp_echo_time_server.py"
Cohesion: 0.33
Nodes (3): handle(), main(), run_tool()

### Community 72 - "IoUringMadviseQueue"
Cohesion: 0.20
Nodes (5): IoUringMadviseQueue, impl_, io_uring_active_, IoUringMadviseQueue::IoUringMadviseQueue(), IoUringMadviseQueue::IoUringMadviseQueue()

### Community 74 - "ReadRequest"
Cohesion: 0.33
Nodes (8): ReadRequest, aligned_dst, aligned_len, aligned_offset, pread_exact(), validate_request(), IoUringReader::read_batch(), IoUringReader::read_batch()

### Community 75 - "AlignedHostBuffer"
Cohesion: 0.28
Nodes (6): AlignedHostBuffer, cuda_registered_, ptr_, AlignedHostBuffer::AlignedHostBuffer(), AlignedHostBuffer::operator=(), AlignedHostBuffer::release()

### Community 76 - "Slot"
Cohesion: 0.22
Nodes (9): Slot, buffer, meta, state, SlotState, FREE, IN_DMA, READING_NVME (+1 more)

### Community 77 - "GqaBatchResult"
Cohesion: 0.25
Nodes (8): GqaBatchResult, attn_out, k_write, kv_start, mask, supported, total_kv, v_write

### Community 78 - "HardwareProbe"
Cohesion: 0.25
Nodes (8): HardwareProbe, available_ram_bytes, cuda_device_count, cuda_free_bytes, cuda_total_bytes, logical_cores, physical_cores, total_ram_bytes

### Community 79 - ".get"
Cohesion: 0.46
Nodes (6): KvCache::commit_layer_kv(), KvCache::export_prefix_snapshot(), KvCache::import_prefix_snapshot(), KvCache::prepare_layer_kv(), pread_all(), pwrite_all()

### Community 80 - "SlotMetadata"
Cohesion: 0.25
Nodes (7): SlotMetadata, bytes_read, layer_idx, nvme_read_ms, tensor_host_offsets, PinnedHostPool::acquire_for_dma(), PinnedHostPool::mark_ready_for_dma()

### Community 81 - "JTok"
Cohesion: 0.25
Nodes (7): JTok, text, Type, Lit, Stmt, Var, tokenize_jinja()

### Community 82 - "RamExpert"
Cohesion: 0.29
Nodes (6): RamExpert, down, gate, up, ExpertTierCache::find_ram(), ExpertTierCache::find_vram()

### Community 84 - "McpServerSpec"
Cohesion: 0.29
Nodes (5): McpServerSpec, args, command, name, McpClient::McpClient()

### Community 85 - "contact_links"
Cohesion: 0.33
Nodes (5): blank_issues_enabled, contact_links, about, name, url

### Community 86 - "add_synth_2d"
Cohesion: 0.52
Nodes (4): add_synth_2d(), add_synth_3d(), generate_synthetic_model(), synth_val()

### Community 87 - "KdaResult"
Cohesion: 0.33
Nodes (6): KdaResult, attn_out, conv_write_k, conv_write_q, conv_write_v, ssm_write

### Community 88 - "KvSnapshot"
Cohesion: 0.33
Nodes (5): KvSnapshot, k_data, recurrent_data, tokens, v_data

### Community 89 - "ExpertPreloadPolicy"
Cohesion: 0.33
Nodes (6): ExpertPreloadPolicy, Auto, Disk, None, Ram, Vram

### Community 90 - "SpeculativeConfig"
Cohesion: 0.33
Nodes (5): SpeculativeConfig, draft_model_path, draft_steps, draft_vram_budget_mb, build_draft_pipeline_config()

### Community 91 - "TempFileGuard"
Cohesion: 0.40
Nodes (3): TempFileGuard, active, path

### Community 92 - "VramExpert"
Cohesion: 0.40
Nodes (4): VramExpert, down, gate, up

### Community 93 - "BackendPreference"
Cohesion: 0.40
Nodes (5): BackendPreference, Auto, Cpu, Cuda, Vulkan

### Community 94 - "AtomicFreqRow"
Cohesion: 0.40
Nodes (3): AtomicFreqRow, counts, size

### Community 95 - "TierPolicy"
Cohesion: 0.40
Nodes (5): TierPolicy, Auto, Disk, Ram, Vram

### Community 96 - "Mode"
Cohesion: 0.40
Nodes (5): Mode, Content, HarmonyToolCall, Reasoning, ToolCall

### Community 97 - "ToolParam"
Cohesion: 0.40
Nodes (5): ToolParam, description, name, required, type

### Community 98 - "ExpertRef"
Cohesion: 0.40
Nodes (5): ExpertRef, expert_id, layer_idx, ram_footprint, vram_footprint

### Community 104 - "RebalanceResult"
Cohesion: 0.67
Nodes (3): RebalanceResult, elapsed_ms, swapped

### Community 105 - "IoTask"
Cohesion: 0.67
Nodes (3): IoTask, host_slot, layer_idx

## Knowledge Gaps
- **650 isolated node(s):** `layer_idx`, `vram_slot`, `pinned`, `attn_out`, `k_write` (+645 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1058 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DoubleBufferedPipeline` connect `DoubleBufferedPipeline` to `DoubleBufferedPipeline::moe_batch_experts`, `HttpServer`, `VramLayerCache`, `DoubleBufferedPipeline::execute_moe_layer`, `GgufIndex`, `RequestScheduler`, `PipelineConfig`, `align_up_size`, `run_agent`, `KvCache`, `TelemetryReport`, `RecurrentState`, `test_phase13_mmap_hybrid_bailing3.cpp`, `http_endpoints.cpp`, `ExpertTierCache`, `PinnedHostPool`, `vector`, `SpeculativeDecoder`, `StaticDecodeGraph`, `HttpServer::start`, `cli_config.cpp`, `IoUringReader`, `VramRingBuffer`, `ExpertTierCache::save_frequency_map`, `speculative.cpp`, `probe_hardware`, `AlignedHostBuffer`, `DoubleBufferedPipeline::promote_hot_experts`, `AtomicFreqRow`, `IoTask`, `.is_ram_pinned`, `.ram_bytes`, `.vram_bytes`?**
  _High betweenness centrality (0.265) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `DoubleBufferedPipeline` (e.g. with `SpeculativeDecoder::prefill()` and `SpeculativeDecoder::step_round()`) actually correct?**
  _`DoubleBufferedPipeline` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `layer_idx`, `vram_slot`, `pinned` to the rest of the system?**
  _650 weakly-connected nodes found - possible missing edges._
- **Should `ModelHyperparams` be split into smaller, more focused modules?**
  _Cohesion score 0.03278688524590164 - nodes in this community are weakly interconnected._
- **Why does `HttpServer` connect `HttpServer` to `ServerConfig`, `DoubleBufferedPipeline`, `GgufTokenizer`, `RequestScheduler`, `http_scheduler.cpp`, `vector`, `run_agent`, `ChatCompletionRequest`, `ParsedAssistantOutput`, `HttpServer::start`, `KvSnapshot`, `http_endpoints.cpp`, `test_phase6_server.cpp`?**
  _High betweenness centrality (0.108) - this node is a cross-community bridge._
- **Are the 17 inferred relationships involving `KvCache` (e.g. with `.export_kv_snapshot()` and `.import_kv_snapshot()`) actually correct?**
  _`KvCache` has 17 INFERRED edges - model-reasoned connections that need verification._
- **Should `DoubleBufferedPipeline::moe_batch_experts` be split into smaller, more focused modules?**
  _Cohesion score 0.05656108597285068 - nodes in this community are weakly interconnected._


## Multimodal Extension (Phase 14 — `--mmproj` / Qwen-VL)

- **`vision/` layer** (`core -> gguf -> memory -> vision -> architectures -> runtime -> chat -> server/cli`):
  - `include/onion_gguf/vision/mmproj_loader.hpp` + `src/vision/mmproj_loader.cpp`: `MmprojModel` (RAII `MappedFile` + `ggml_context_ptr`, `0 B` VRAM) parses `clip.projector_type` (`Qwen2VL`, `Qwen25VL`, `Qwen3VL`, `Qwen4VL`) and `clip.vision.*` hyperparameters.
  - `include/onion_gguf/vision/image_preprocess.hpp` + `src/vision/image_preprocess.cpp`: `decode_base64`, `decode_image_bytes` / `decode_image_file` (`stb_image.h` with `UniqueFd`), `compute_qwen_vl_smart_resize`, `preprocess_qwen_vl_image` (CHW normalization), and `hash_image_bytes` (FNV-1a 64-bit).
  - `include/onion_gguf/vision/vision_encoder.hpp` + `src/vision/vision_encoder.cpp`: `VisionEncoder` executes the Qwen-VL ViT + spatial merger (`M x M`) + projector MLP (`mm.0`/`mm.2`) on-demand on CPU (sharing `cpu_threadpool_`, `0 B` VRAM).
- **`runtime/` integration**:
  - `include/onion_gguf/runtime/model_bundle.hpp` + `src/runtime/model_bundle.cpp`: `ModelBundle` coordinates `DoubleBufferedPipeline` + `std::unique_ptr<VisionEncoder>`; `make_synthetic_visual_token_id()` generates deterministic negative token IDs (`splitmix64`) for `KvCache::match_prefix()`.
  - `DoubleBufferedPipeline::run_embedding_step()` + `prepare_external_embedding()` (`pipeline_decode.cpp` / `pipeline_embed.cpp`) inject visual embeddings with `embedding_scale` and `qwen4exp` `hc_count` replication.
- **CLI & HTTP OpenAI**:
  - `CliOptions` / `cli_options.cpp` / `cli_config.cpp` / `cli_server.cpp`: `--mmproj <path>`, `--mmproj-tier auto|vram|ram|on-demand` (default `on-demand`), `--image <path>`, and `--config` keys `"mmproj"` / `"mmproj_tier"`.
  - `ChatMessage::images` (`ImageAttachment`) + `HttpServer::parse_chat_request()` (`http_chat_parse.cpp`) + `HttpServer::run_prefill()` (`http_chat_prefill.cpp`): parses `image_url` (`data:image/...;base64,...`, rejecting remote HTTP URLs), encodes via `VisionEncoder`, and injects embeddings + negative synthetic IDs into prefill and LCP prefix cache.
- **Verification**: `tests/test_phase14_multimodal.cpp` (`phase14_multimodal`) covers `MmprojModel`, `image_preprocess`, `VisionEncoder`, `KvCache::match_prefix` with negative visual IDs, `ImageAttachment`, `/proc/self/fd` balance, and `mallinfo2().uordblks` steady-state heap stability.
