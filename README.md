# onion-gguf

[![License: WTFPL v2](https://img.shields.io/badge/License-WTFPL%20v2-brightgreen.svg)](LICENSE)

> **[github.com/javiercplus/onion-gguf](https://github.com/javiercplus/onion-gguf)**

Zero-copy C++20 LLM inference engine over `ggml` + Linux `io_uring` (`O_DIRECT`) + **CUDA / Vulkan**, built to run large dense and MoE models on modest GPUs and tiered storage by peeling and streaming layers like an onion.

## Highlights

- **CUDA & Vulkan Backends (`--backend auto|cuda|vulkan|cpu`):** Auto-prioritizes `CUDA0` (Turing `sm_75`+ FP16 Tensor Cores, `cudaHostRegister` zero-copy PCIe DMA, native `Q8_0` FlashAttention KV fast-path), falling back seamlessly to `Vulkan0` and CPU.
- **Async `io_uring` + `O_DIRECT` Streaming:** Double-buffered PCIe DMA (`PinnedHostPool` + 2-slot `VramRingBuffer`) overlaps disk reads for `Layer[i+1]` with GPU compute for `Layer[i]`.
- **Static VRAM Layer Pinning (`VramLayerCache`):** Greedily pins layers `0..K-1` inside `--vram-budget` (zero disk I/O, zero PCIe transfer) and streams `K..N-1`.
- **Sparse MoE Expert Streaming:** Evaluates resident routers (`ffn_gate_inp`) first and dispatches scattered `io_uring_prep_readv` reads only for active `top-k` experts.
- **`F16`/`Q8_0` KV Cache + Prefix Reuse & Disk Offload:** Supports GQA, NEOX RoPE (`ggml_rope_ext`), Longest-Common-Prefix (LCP) KV caching, and optional `--kv-offload-disk`.
- **Zero-Dependency OpenAI Server:** Built-in HTTP/1.1 + SSE server (`onion-gguf-server`) with full CORS preflight and pure C++20 GGUF BPE tokenization.

## Benchmarks

### `NVIDIA Quadro T2000 (4 GB VRAM, sm_75)` — `Qwen3-30B-A3B-Q4_K_M` (18 GB MoE, `93.75%` I/O savings, `io_uring O_DIRECT=ON`)

| Configuration (`--vram-budget 3200`, `ctx=8192 q8_0` Disk KV) | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **Vulkan0 + HDD (`/dev/sda1`)** | `12033.289 ms` | `833.292 ms` | `650.846 ms` | **0.073 tok/s** |
| **CUDA0 (`PinnedDMA=ON`) + HDD** | `14172.437 ms` | `8.714 ms` | `193.373 ms` | **0.069 tok/s** |
| **CUDA0 (`PinnedDMA=ON`) + NVMe** | `1023.359 ms` | `3.876 ms` | `170.435 ms` | **0.810 tok/s** |

### `AMD Radeon RX 580` — `Qwen2.5-Coder-3B-Instruct-Q4_K_M` (`Vulkan0`, `io_uring O_DIRECT=ON`)

| Configuration | Pinned Layers | KV Cache | VRAM Usage | Latency / tok | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **100% VRAM Pinning** | `36 / 36` | `ctx=4096 f16` (VRAM) | `2072.90 MiB` | `31.963 ms` | **31.286 tok/s** |
| **100% VRAM + 32k KV Offload SSD** | `36 / 36` | `ctx=32768 q8_0` (SSD) | `1945.90 MiB` | `97.666 ms` | **10.239 tok/s** |
| **Hybrid SATA SSD Streaming** | `10 / 36` | `ctx=4096 f16` (VRAM) | `929.24 MiB` | `4568.956 ms` | **0.219 tok/s** |
| **Hybrid Mechanical HDD Streaming** | `10 / 36` | `ctx=4096 f16` (VRAM) | `929.24 MiB` | `15418.840 ms` | **0.065 tok/s** |

## Dependencies & Quick Build

Requires Linux >= 6.1, C++20, `CMake` >= 3.20, `Ninja`, `Vulkan` + `glslc` and/or **CUDA Toolkit (`nvcc`)**, and `ggml` (`third_party/ggml` or `../llama.cpp/ggml`, optional `liburing`).

**Vulkan Build (AMD / Intel / NVIDIA):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

**CUDA Build (NVIDIA Turing `sm_75` default, override via `-DCMAKE_CUDA_ARCHITECTURES`):**
```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=ON -DONION_GGUF_VULKAN=OFF
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

## Quick Start

**CLI Generation (4 GB NVIDIA GPU, e.g. Quadro T2000):**
```bash
./build-cuda/onion-gguf-cli -m model-3b-q4_k_m.gguf -p "Write a C++20 prime check:" \
  --vram-budget 3200 --kv-type q8_0 --chat -n 64 --greedy --benchmark
```

**Hybrid Streaming for 7B+ Models on 4 GB VRAM:**
```bash
./build-cuda/onion-gguf-cli -m model-7b-q4_k_m.gguf -p "Explain io_uring:" \
  --vram-budget 3200 --kv-type q8_0 --kv-offload-disk --chat -n 64 --greedy --benchmark
```

**OpenAI-Compatible HTTP/SSE Server:**
```bash
./build/onion-gguf-server -m model.gguf --vram-budget 6500 --host 0.0.0.0 --port 8080 --cors-origin "*"
```

## Documentation

- **[MANUAL.md](MANUAL.md)** — Complete User & API Manual (English): all CLI flags, HTTP/SSE endpoints, `curl` examples, LAN WebUI setup, and KV prefix caching internals.
- **[MANUAL_ES.md](MANUAL_ES.md)** — Manual de Usuario y API Completo (Español).
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Mermaid architecture diagrams, double-buffering sync, MoE flow, and RAII memory audit.
- **[graphify-out/GRAPH_REPORT.md](graphify-out/GRAPH_REPORT.md)** — Architectural knowledge graph report.

## Inspirations & Credits

- **[ggml](https://github.com/ggml-org/ggml) & [llama.cpp](https://github.com/ggml-org/llama.cpp) (Georgi Gerganov & contributors):** Tensor compute graph, Vulkan/CUDA/CPU backends, quantized kernels, and the GGUF binary format.
- **[AirLLM](https://github.com/lyogavin/airllm):** Architectural inspiration for layer-by-layer streaming on VRAM-constrained GPUs (re-engineered in clean-room C++20 with `io_uring` `O_DIRECT` and double-buffered PCIe DMA).

## License

`onion-gguf` is released under the **WTFPL v2** — see [LICENSE](LICENSE) for full terms and upstream third-party notices (`ggml`/`llama.cpp` MIT, `AirLLM` Apache-2.0 inspiration).
