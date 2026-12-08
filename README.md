# onion-gguf

<a href="https://dl.javierc.online/wtfpl-babe/WTFPL-BABE.txt">
  <img src="https://dl.javierc.online/wtfpl-babe/wtfpl-babe-badge.png" alt="License: WTFPL-BABE" height="28">
</a>

C++20 LLM inference engine over `ggml` + Linux `io_uring` (`O_DIRECT`) + **CUDA (`sm_75`+) / Vulkan**, designed to run large dense and MoE models on modest GPUs and tiered storage.

## Key Capabilities

- **3-Tier Memory Hierarchy:** **VRAM** (`512B`-aligned resident skeleton + hot MoE experts) → **Pinned Host RAM** (`cudaHostRegister` 256 MiB slabs + `--kv-offload ram`) → **NVMe/SSD** (`io_uring` `O_DIRECT` `readv` sparse `top-k` expert streaming + zero-VRAM 11 GiB PLE table lookup).
- **Fused FlashAttention & Quantized KV:** Native `F16` / `Q8_0` / `Q4_0` KV caches with GQA, QK-Norm, NEOX/YaRN RoPE, Attention Sinks, and Longest-Common-Prefix (LCP) reuse.
- **Supported Architectures:** `qwen2`/`qwen2moe`, `qwen3`/`qwen3moe`, `qwen4exp` (Gated-DeltaNet + Hyper-Connections + zero-VRAM PLE), `gpt-oss` (`MXFP4` + Harmony), `bailingmoe`/`bailingmoe2`, `granitemoe`/`granitemoehybrid` (Mamba-2), and `llama`/`mistral` *(Gemma excluded)*.
- **OpenAI Server & IDE Preset (`--profile ide`):** Drop-in `/v1/chat/completions` & `/v1/completions` for **Zed**, Open WebUI, Cline, and Roo Code — `max_concurrent=1` (FIFO queue), `reasoning_content` (`deepseek`/`none`), JSON + Qwen XML + Harmony `tool_calls`, N-gram speculative decoding, dynamic hot-expert VRAM promotion, and `/v1/cache/{stats,clear}`.

## Architecture

```mermaid
flowchart LR
    DISK["Tier 3: NVMe/SSD (io_uring O_DIRECT, 4096B + Zero-VRAM PLE)"] -->|readv_batch| RAM["Tier 2: Pinned Host RAM (Experts + Q4_0/Q8_0 KV)"]
    RAM -->|Async PCIe DMA| VRAM["Tier 1: GPU VRAM (Skeleton, RecurrentState, Hot Experts, FlashAttention)"]
    DISK -->|Cold miss / PLE| VRAM
    VRAM --> SRV["OpenAI Server (--profile ide: LCP KV, N-gram Spec, Tool Calls)"]
```

## Benchmarks

### `NVIDIA Quadro T2000 (4 GB VRAM, sm_75)` — Large MoE & Hybrid Models (`--vram-budget 3200`, `FlashAttn=ON`, `q8_0`)

| Engine / Model Profile | Storage / Tiers | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AirLLM** *(PyTorch baseline)* | Disk streaming | — | — | — | `~0.02–0.05 tok/s` |
| **LM Studio / `llama.cpp`** *(35B MoE ref)* | VRAM + CPU RAM | — | — | — | `3.83 tok/s` |
| **`onion-gguf` Vulkan0 + HDD** (`Qwen3-30B-A3B`) | HDD (`/dev/sda1`) | `12033.29 ms` | `833.29 ms` | `650.85 ms` | `0.073 tok/s` |
| **`onion-gguf` CUDA0 + NVMe Zero-RAM** (`Qwen3-30B-A3B`, `--ram-budget 0`) | `502` VRAM / `0` RAM / `5642` NVMe | `840.50 ms` | `3.18 ms` | `128.01 ms` | **1.021 tok/s** |
| **`onion-gguf` CUDA0 + 32k RAM KV** (`Qwen3-30B-A3B`, `--ctx-size 32768`) | `34 MiB` KV VRAM + `1632 MiB` RAM | `918.43 ms` | `3.55 ms` | `137.23 ms` | **0.936 tok/s** |
| **`onion-gguf` CUDA0 + Pinned RAM Turbo** (`Qwen3-30B-A3B-Q4_K_M`) | `502` VRAM / `5642` RAM / `0` Disk | **`0.000 ms`** | **`2.50 ms`** | **`125.90 ms`** | **7.444 tok/s** *(1.94×)* |
| **`onion-gguf` CUDA0 + Zero-VRAM PLE** (`Qwen4-35B-A3B-AD-IQ2_XS`) | `592` VRAM / `9648` RAM / **0 MiB PLE** | **`0.389 ms`** | **`1.68 ms`** | **`73.49 ms`** | **12.384 tok/s** *(**3.23×**)* |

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
# 1. IDE / Zed Server Preset (Q4_0 RAM KV, batch=512, N-gram spec, dyn-experts, max_concurrent=1)
./build-cuda/onion-gguf-cli --profile ide -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf --vram-budget 3500 --port 8080 -v

# 2. Qwen4-35B-A3B Hybrid + Zero-VRAM PLE (12.384 tok/s on 4 GB Quadro T2000)
./build-cuda/onion-gguf-cli -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf -p "Define io_uring:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark

# 3. 32k Long-Context on 4 GB VRAM (pinned RAM KV DMA)
./build-cuda/onion-gguf-cli -m Qwen3-30B-A3B-Q4_K_M.gguf -p "Summarize:" \
  --vram-budget 3200 --ctx-size 32768 --kv-offload ram --kv-type q8_0 --flash-attn --chat -n 64 --benchmark

# 4. Cache Management (CLI & HTTP)
./build-cuda/onion-gguf-cli --clear-cache-only
curl -s http://127.0.0.1:8080/v1/cache/stats
curl -s -X POST http://127.0.0.1:8080/v1/cache/clear
```

## Documentation & Credits

- **[MANUAL.md](MANUAL.md)** / **[MANUAL_ES.md](MANUAL_ES.md)** — Full CLI reference, server endpoints, `curl` examples, and architecture comparison.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[graphify-out/GRAPH_REPORT.md](graphify-out/GRAPH_REPORT.md)** — Mermaid diagrams, synchronization, and RAII audit.
- **Credits:** [ggml](https://github.com/ggml-org/ggml) & [llama.cpp](https://github.com/ggml-org/llama.cpp) (compute graph/kernels/GGUF); [AirLLM](https://github.com/lyogavin/airllm) (layer-streaming inspiration).
- **License:** [WTFPL-BABE](LICENSE).
