# Changelog

All notable changes to **onion-gguf** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-12-11

The "modular + agentic" release. The engine was reorganized into a strict,
acyclic layered architecture (no source file exceeds 500 lines), the compute
pipeline gained batched prefill and dynamic 3-tier hardware autoconfiguration,
and a full agentic terminal mode with native tool calling and an MCP `stdio`
client was added.

Diff base: [`v0.1.6`](https://github.com/javiercplus/Onion-gguf/compare/v0.1.6...v0.2.0).

### Added

- **Agentic mode (`--agent`).** An autonomous multi-step coding loop with native
  tool calling, KV-cache reuse across tool steps, and an interactive approval
  prompt `[y/N/a(lways)]` for side-effecting tools.
  - Built-in tools: `read_file` (with `offset`/`limit`), `write_file`,
    `edit_file` (exact `old_string` → `new_string`), `list_dir`,
    `grep_search`, and `bash` (timeout + `stdout`/`stderr`/exit-code capture).
  - File tools are confined to `--workspace` (escaping paths are rejected).
- **Multi-format native tool-call parser.** Recognizes ChatML/Qwen3/Qwen4 JSON,
  Ling/Bailing V3 `<function=…><parameter=…>`, Harmony (gpt-oss)
  `to=functions.NAME<|message|>…`, and plain JSON, while separating
  `<think>…</think>` reasoning from the call.
- **MCP client (`--mcp-config`) over POSIX `stdio`.** JSON-RPC 2.0 via
  `fork`/`execvp`/`pipe`: `initialize` → `notifications/initialized` →
  `tools/list` (dynamic registration) → `tools/call`.
  - Self-contained example server `examples/mcp_echo_time_server.py`
    (`get_current_time`, `get_system_info`) and `examples/mcp-config.json`.
- **Dynamic 3-tier hardware autoconfiguration.**
  - Runtime probe of physical cores (ignoring hyperthreads), free device VRAM
    (`cudaMemGetInfo` minus `--vram-headroom-mb`), and `MemAvailable` minus
    `--ram-headroom-mb`.
  - Every parameter is overridable via CLI flag or `--config <file.json>`.
  - **Tier 2 (RAM-resident compute):** cold MoE experts execute directly on CPU
    AVX2 (`ggml_mul_mat_id`) in parallel with the CUDA subgraph
    (`--tier2-compute auto|cpu|gpu-stream`), avoiding PCIe round-trips.
  - **Tier 3 (NVMe):** `io_uring`/`O_DIRECT` streaming into a configurable ring
    (`--nvme-ring-mb`) for weights exceeding `vram + ram`.
- **Batched prefill.** A single per-layer graph over all `N` prompt tokens:
  batched QKV projection + RoPE + QK-norm, one strided KV-cache write,
  causal (and sliding-window) `ggml_flash_attn_ext`, and a batched MoE router
  `[n_experts, N]` with host-side top-k. Recurrent (Mamba2/DeltaNet/KDA), MLA,
  gated-Q and offloaded-KV layers fall back to the per-token path.
- **qwen4exp architecture.** Hybrid DeltaNet + full-attention + MoE layers, PLE
  embeddings, hyper-connections, and separated reasoning output.
- `--fuse-moe-decode` / `--no-fuse-moe-decode` to control the fused
  `ggml_mul_mat_id` decode path.
- CLI flags: `--agent`, `--mcp-config`, `--auto-approve`, `--workspace`,
  `--max-agent-steps`, `--tool-timeout-ms`, `--tier2-compute`, `--tier-policy`,
  `--nvme-ring-mb`, `--vram-headroom-mb`, `--ram-headroom-mb`, `--batch-size`,
  `--config`.

### Changed

- **Modular architecture.** Public headers and sources organized into cohesive,
  dependency-ordered layers: `core/` → `gguf/` → `memory/` →
  `architectures/` → `runtime/` → `chat/` → `server/` / `cli/`, plus a new
  `tools/` module. Every `.hpp`/`.cpp` is ≤ 500 lines.
- **Batched GPU expert FFN** across all user tokens of an expert per graph
  (previously one graph per expert/token).
- Hardware defaults are now auto-detected rather than hard-coded; CLI and config
  file override them.
- Reasoning (`<think>`) output is separated from assistant content in the
  streaming and non-streaming paths.

### Fixed

- **gpt-oss crash** on the all-RAM fused `ggml_mul_mat_id` path for models with
  per-expert biases; the fused path is now restricted to bias-free layers, with
  a correct per-expert batched fallback.
- Bailing V3 (Ling) chat-template formatting and `bailingmoe3` inference.
- SentencePiece `U+2581` spaces and `<0xHH>` byte tokens decode correctly;
  special/control tokens match atomically before BPE.
- Correct RoPE ordering (`NORMAL`) for Granite/GraniteMoE models.
- Multi-turn KV-cache token positions synchronized with default chat sampling.

### Performance

Measured on a Quadro T2000 (4 GB), `pp ≈ 500` prompt tokens, `tg = 128`,
`ctx=4096`, `threads=6`, `kv=q8_0`, greedy (see
[`docs/PERF_BENCHMARK.md`](docs/PERF_BENCHMARK.md)):

| Model | Arch | Prefill before → after (tok/s) | Decode after (tok/s) |
|---|---|---:|---:|
| granite-3.1-3b | granitemoe | 69 → **157** (2.3×) | 43.2 |
| Qwen3-30B-A3B | qwen3moe | 3.7 → **54.8** (~15×) | 10.8 |
| Qwen4-35B-A3B | qwen4exp | 1.1 → **5.1** (~4.5×) | 4.4 |
| SmolLM2-135M | dense | 190 → **214** | 220.9 |
| gpt-oss-20b | gpt-oss | 14 → **16.6** | 10.4 |

- Hybrid CUDA + CPU `N=1` decode overlaps the CUDA subgraph with RAM-expert CPU
  compute; `StaticDecodeGraph` sustains ~465–467 tok/s on the synthetic dense
  benchmark.

### Documentation

- `docs/PERF_BENCHMARK.md`: full "Inicial vs Paso A vs 3-Tier Final vs
  llama.cpp" comparison.
- `docs/AGENT_MODE.md`: `--agent`, MCP configuration, tool formats, and
  KV-cache reuse.
- README: new **Agent Mode (`--agent` + MCP)** section.

### Tests

- `ctest` grew from 11 to **13** suites (`build-cpu` and `build-cuda`, 100%
  passing):
  - `agent_tools` — tool-call parsing (ChatML/Qwen, Ling/Bailing, Harmony,
    think-split), built-in tool execution, workspace confinement, mock
    multi-turn flow.
  - `agent_mcp` — spawns the example `stdio` MCP server, runs the JSON-RPC
    handshake, registers its tools, and validates `tools/call`.
  - `phase11_ling_granite` now asserts batched-prefill parity against the
    per-token path (`max_diff < 1e-7`).

[0.2.0]: https://github.com/javiercplus/Onion-gguf/compare/v0.1.6...v0.2.0
