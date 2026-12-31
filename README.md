<img width="128" height="128" alt="Onion-GGUF" src="https://github.com/user-attachments/assets/e26456e4-b163-4f6d-9572-480951b14d53" />



# onion-gguf


<a href="https://dl.javierc.online/wtfpl-babe/WTFPL-BABE.txt">
  <img src="https://dl.javierc.online/wtfpl-babe/wtfpl-babe-badge.png" alt="License: WTFPL-BABE" height="28">
</a>

C++20 LLM inference engine over `ggml` + Linux `io_uring` (`O_DIRECT`) + **CUDA (`sm_75`+) / Vulkan**, designed to run large dense and MoE models on modest GPUs and tiered storage.

## Key Capabilities

- **3-Tier Memory Hierarchy:** **VRAM** (`512B`-aligned resident skeleton + hot MoE experts, `64 MiB` MoE scratch headroom) ↔ **`mmap` (`MADV_HUGEPAGE`) / Pinned Host RAM** (`cudaHostRegister` 256 MiB slabs + `--kv-offload ram`) ↔ **NVMe/SSD** (`io_uring` `O_DIRECT` `readv` sparse `top-k` expert streaming + zero-VRAM 11 GiB PLE lookup).
- **Zero-Copy Hybrid MoE & `StaticDecodeGraph`:**
  - **Hybrid CUDA + RAM (`N=1`):** Hot VRAM experts run asynchronously on CUDA (`ggml_backend_graph_compute_async`) **in parallel** with cold RAM experts executed zero-copy on CPU (`ggml_mul_mat_id` + `ggml_threadpool` `poll=100`), transferring only `float[n_embd]` (~11 KB) over PCIe + automatic hot-expert promotion every 32 tokens.
  - **Dense VRAM (`StaticDecodeGraph`):** Single persistent CUDA graph (~470 tok/s steady-state).
  - **Pure CPU Zero-Copy (`--backend cpu`):** Auto `vram_budget=0` + `bind_layer_zero_copy` + fused attention/router + `ggml_mul_mat_id` (`0.000 ms` DMA).
- **Fused FlashAttention & Quantized KV:** Native `F16` / `Q8_0` / `Q4_0` KV caches with GQA, QK-Norm, NEOX/YaRN RoPE, Attention Sinks, and Longest-Common-Prefix (LCP) reuse.
- **Supported Architectures:** `qwen2`/`qwen2moe`, `qwen3`/`qwen3moe`, `qwen4exp` (Gated-DeltaNet + Hyper-Connections + zero-VRAM PLE), `gpt-oss` (`MXFP4` + Harmony), `bailingmoe`/`bailingmoe2`/`bailingmoe3` (Ling 3.0 KDA + MLA), `granite`/`granitehybrid`/`granitemoe`/`granitemoehybrid` (Mamba-2), `cohere`/`command-r`, `phi3`/`phi4`, `deepseek2`, and `llama`/`mistral` *(Gemma excluded)*.
- **Native Multi-Shard GGUF & CLI UX:** Directly loads split GGUFs (`*-00001-of-0000N.gguf` / `split.count`) across `mmap`, `io_uring` `O_DIRECT`, and `qwen4exp` PLE without merging, plus TTY `stderr` progress bars (`--pinned`) and prefill spinners (`-q`/`--quiet` to silence).
- **OpenAI Server & IDE Preset (`--profile ide`):** Drop-in `/v1/chat/completions` & `/v1/completions` for **Zed**, Open WebUI, Cline, and Roo Code — `max_concurrent=1` (FIFO queue), `reasoning_content` (`deepseek`/`none`) + per-request `reasoning_effort: "none"`, `llama.cpp`-style `timings` JSON metrics, JSON + Qwen XML + Harmony `tool_calls`, N-gram speculative decoding, dynamic hot-expert VRAM promotion, and `/v1/cache/{stats,clear}`.

## Architecture

```mermaid
flowchart LR
    DISK["Tier 3: NVMe/SSD (io_uring O_DIRECT, 4096B)"] -->|readv_batch| RAM["Tier 2: mmap (MADV_HUGEPAGE) / Pinned RAM"]
    RAM -->|N=1 Zero-Copy CPU ggml_mul_mat_id| CPU["CPU Threadpool (poll=100)"]
    RAM -->|Async PCIe DMA / Hot-Expert Promotion| VRAM["Tier 1: GPU VRAM (Skeleton, KV, Hot Experts)"]
    VRAM -->|ggml_backend_graph_compute_async| MERGE["Combine Partials (~11 KB float[n_embd])"]
    CPU --> MERGE
    MERGE --> SRV["CLI / OpenAI Server (--profile ide, Jinja2, Tool Calls)"]
```

## Benchmarks

> Historical throughput snapshots from specific hardware/configurations. For a reproducible prefill/decode comparison against `llama.cpp`, see [docs/PERF_BENCHMARK.md](docs/PERF_BENCHMARK.md).


### `NVIDIA MOBILE Quadro T2000 (4 GB VRAM, sm_75)` — Large MoE & Hybrid Models (`--vram-budget 3200`, `FlashAttn=ON`, `q8_0`)

| Engine / Model Profile | Storage / Tiers | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AirLLM** *(PyTorch baseline)* | Disk streaming | — | — | — | `~0.02–0.05 tok/s` |
| **LM Studio / `llama.cpp`** *(35B MoE ref)* | VRAM + CPU RAM | — | — | — | `3.83 tok/s` |
| **`onion-gguf` Vulkan0 + HDD** (`Qwen3-30B-A3B`) | HDD (`/dev/sda1`) | `12033.29 ms` | `833.29 ms` | `650.85 ms` | `0.073 tok/s` |
| **`onion-gguf` CUDA0 + NVMe Zero-RAM** (`Qwen3-30B-A3B`, `--ram-budget 0`) | `502` VRAM / `0` RAM / `5642` NVMe | `840.50 ms` | `3.18 ms` | `128.01 ms` | **1.021 tok/s** |
| **`onion-gguf` CUDA0 + 32k RAM KV** (`Qwen3-30B-A3B`, `--ctx-size 32768`) | `34 MiB` KV VRAM + `1632 MiB` RAM | `918.43 ms` | `3.55 ms` | `137.23 ms` | **0.936 tok/s** |
| **`onion-gguf` CUDA0 + Pinned RAM Turbo** (`Qwen3-30B-A3B-Q4_K_M`) | `502` VRAM / `5642` RAM / `0` Disk | **`0.000 ms`** | **`2.50 ms`** | **`125.90 ms`** | **7.444 tok/s** *(1.94×)* |
| **`onion-gguf` CUDA0 + Zero-VRAM PLE** (`Qwen4-35B-A3B-AD-IQ2_XS`) | `592` VRAM / `9648` RAM / **0 MiB PLE** | **`0.389 ms`** | **`1.68 ms`** | **`73.49 ms`** | **12.384 tok/s** *(**3.23×**)* |
| **LM Studio / `llama.cpp`** (`gpt-oss-20b-MXFP4`, CPU 4 threads) | `100%` RAM | — | — | — | `7.63 tok/s` |
| **`onion-gguf` CPU Zero-Copy** (`gpt-oss-20b-MXFP4`, `--backend cpu -t 4`) | `0` VRAM / `768` `mmap` RAM | `0.000 ms` | **`0.000 ms`** | `~100 ms` | **7.30–7.98 tok/s** |
| **`onion-gguf` Hybrid CUDA0 + RAM** (`gpt-oss-20b-MXFP4`, `--vram-budget 3500 --kv-type q4_0 -t 4`) | `112` VRAM (`24.3%` hits) / `656` `mmap` RAM | `0.000 ms` | **`0.000 ms`** | `~85.4 ms` | **11.709 tok/s** *(**1.53×**)* |

### `AMD Radeon RX 580 (8 GB VRAM, Vulkan0)` — `Qwen2.5-Coder-3B-Instruct-Q4_K_M`

| Configuration | Pinned Layers | KV Cache | VRAM Usage | Latency / tok | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **100% VRAM Pinning (`Static Graph: ON`, `--greedy`)** | `36 / 36` | `ctx=4096 f16 (auto)` (VRAM) | `2072.92 MiB` | `20.660 ms` | **48.402 tok/s** |
| **100% VRAM + 32k KV Offload SSD** | `36 / 36` | `ctx=32768 q8_0` (SSD) | `1945.90 MiB` | `97.666 ms` | **10.239 tok/s** |
| **Hybrid SATA SSD Streaming** | `10 / 36` | `ctx=4096 f16` (VRAM) | `929.24 MiB` | `4568.956 ms` | **0.219 tok/s** |
| **Hybrid Mechanical HDD Streaming** | `10 / 36` | `ctx=4096 f16` (VRAM) | `929.24 MiB` | `15418.840 ms` | **0.065 tok/s** |

## Build

Requires Linux >= 6.1, C++20, `CMake` >= 3.20, `Ninja`, and `CUDA` (`nvcc`) / `Vulkan` + `glslc` (optional `liburing`).

```bash
# CUDA (Turing sm_75 default; set -DCMAKE_CUDA_ARCHITECTURES=86|89 for Ampere/Ada)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=ON -DONION_GGUF_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j && ctest --test-dir build-cuda --output-on-failure

# Vulkan (AMD / Intel / NVIDIA)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j && ctest --test-dir build --output-on-failure

# CPU-Only
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=OFF -DONION_GGUF_VULKAN=OFF
cmake --build build-cpu -j && ctest --test-dir build-cpu --output-on-failure
```

## Quick Start

```bash
# 1. Interactive Hybrid GPU + RAM Chat (recommended for 20B–35B MoE on 4 GB VRAM)
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --vram-budget 3500 --kv-type q4_0 --threads 4 --ctx-size 8192 --chat -n 512

# 2. Pure CPU Zero-Copy Chat (no dedicated GPU)
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --backend cpu --threads 4 --ctx-size 8192 --chat -n 512

# 3. NVMe Streaming (io_uring + O_DIRECT) when model exceeds available RAM
./build-cuda/onion-gguf-cli \
  -m ../modelo-moe-grande.gguf \
  --vram-budget 3500 --ram-budget 8192 --threads 4 --chat

# 4. Tier Profiling & Benchmark (--benchmark)
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --vram-budget 3500 --kv-type q4_0 --threads 4 --greedy --benchmark -n 96 \
  -p "<|start|>user<|message|>Write a Python binary search function with explanation.<|end|><|start|>assistant<|channel|>final<|message|>"

# 5. IDE / Zed OpenAI Server Preset (--profile ide)
./build-cuda/onion-gguf-cli --profile ide -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf --vram-budget 3500 --port 8080 -v
```

## Agent Mode (`--agent` + MCP)

Autonomous coding agent with **native tool calling** (`read_file`, `write_file`, `edit_file`, `list_dir`, `grep_search`, `bash`) and an optional **MCP stdio client**, reusing the KV cache across tool steps.

```bash
# Built-in tools, auto-approved, confined to the current workspace
./build-cuda/onion-gguf-cli -m model.gguf --agent --auto-approve --workspace . \
  -p "Read docs/PERF_BENCHMARK.md and summarize the benchmark table."

# Attach an external MCP server (example: get_current_time / get_system_info)
./build-cuda/onion-gguf-cli -m model.gguf --agent \
  --mcp-config examples/mcp-config.json --auto-approve --no-think \
  -p "Call get_current_time and get_system_info, then summarize."
```

See **[docs/AGENT_MODE.md](docs/AGENT_MODE.md)** for flag reference, tool formats (ChatML/Qwen, Ling/Bailing, Harmony), MCP configuration, and KV-cache reuse details.

## Documentation & Credits

- **[MANUAL.md](MANUAL.md)** / **[MANUAL_ES.md](MANUAL_ES.md)** — Full CLI reference, server endpoints, `curl` examples, and architecture comparison.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[graphify-out/GRAPH_REPORT.md](graphify-out/GRAPH_REPORT.md)** — Mermaid diagrams, synchronization, and RAII audit.
- **[docs/PERF_BENCHMARK.md](docs/PERF_BENCHMARK.md)** — onion-gguf vs llama.cpp prefill/decode benchmark (Inicial vs Paso A vs 3-Tier Final) on a 4 GB GPU.
- **[docs/AGENT_MODE.md](docs/AGENT_MODE.md)** — `--agent`, MCP `stdio` configuration, native tool-call formats, and KV-cache reuse.
- **[CHANGELOG.md](CHANGELOG.md)** — release notes and versioned changes.
- **Credits:** [ggml](https://github.com/ggml-org/ggml) & [llama.cpp](https://github.com/ggml-org/llama.cpp) (compute graph/kernels/GGUF); [AirLLM](https://github.com/lyogavin/airllm) (layer-streaming inspiration).
- **License:** [WTFPL-BABE](LICENSE).
