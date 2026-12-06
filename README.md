# onion-gguf

> **[github.com/javiercplus/onion-gguf](https://github.com/javiercplus/onion-gguf)**

High-performance C++20 LLM inference and layer-streaming engine for Linux (`io_uring` + `O_DIRECT`, PCIe double buffering, Vulkan/CUDA via `ggml`), designed to run large dense and MoE GGUF models on low-VRAM GPUs (4 GB–8 GB) by peeling and streaming layers like an onion.

## Key Capabilities

1. **Single-File `.gguf` Block-Aligned Streaming:** Parses `.gguf` tensor offsets once and aligns all reads to 4096-byte blocks (`O_DIRECT` + `io_uring`, with automatic `pread`/`preadv` fallback in seccomp-restricted environments).
2. **Static VRAM Budget Pinning (`VramLayerCache`):** Greedily pins layers `0 .. K-1` inside `--vram-budget` for zero disk I/O and zero PCIe transfers; seamlessly streams layers `K .. N-1` through a 2-slot `VramRingBuffer` + `PinnedHostPool`.
3. **MoE Sparse Expert Streaming (`ffn_gate_inp` + `io_uring_prep_readv`):** Evaluates resident MoE routers before issuing disk reads, fetching only the `top-k` active expert slices (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`).
4. **Persistent KV Cache (`F16` / `Q8_0`) + RoPE (`ggml_rope_ext`) + Prefix Reuse:** Supports GQA, Qwen2/Qwen2MoE NEOX RoPE, Longest-Common-Prefix (LCP) KV cache reuse in `--serve` mode, and optional `O_DIRECT` disk KV cache offloading (`--kv-offload-disk`, `--kv-offload-dir`).
5. **Pure C++20 GGUF BPE Tokenizer & ChatML CLI:** Built-in GPT-2/Qwen2 byte-level BPE tokenizer, `--chat` (ChatML) formatting with clean stop-token handling (`<|im_end|>`, `<|eot_id|>`, `<|endoftext|>`), and `--temp`, `--top-k`, `--top-p`, `--greedy` sampling.

## Build & Test (Linux, CMake + Ninja)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j
ctest --test-dir build --output-on-failure -V
```

Optional flags:
- `-DONION_GGUF_CUDA=ON` — enable `ggml` CUDA backend & `cudaHostRegister` pinned host buffers
- `-DONION_GGUF_SANITIZERS=ON` — enable `-fsanitize=address,undefined`

## Usage (`onion-gguf-cli`)

```bash
./build/onion-gguf-cli \
  -m /path/to/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Write a C++20 function to check if a number is prime:" \
  --vram-budget 6500 --chat -n 64 --greedy --benchmark
```

Low-VRAM `Q8_0` KV cache + disk offload mode:

```bash
./build/onion-gguf-cli \
  -m /path/to/model.gguf \
  -p "Count from 1 to 10:" \
  --vram-budget 3500 --kv-type q8_0 --kv-offload-disk --kv-offload-dir /tmp --chat -n 32 --greedy
```

## OpenAI-Compatible HTTP Server Mode (`--serve` / `onion-gguf-server`)

Load the model, pin static VRAM layers, and initialize `io_uring` **once** at startup:

```bash
./build/onion-gguf-cli --serve \
  -m /path/to/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  --vram-budget 6500 --host 127.0.0.1 --port 8080 --cors-origin "*"
```

Endpoints:
- `GET /health` — backend status, pinned layer count, and total layers
- `GET /v1/models` — OpenAI-compatible model list
- `POST /v1/chat/completions` — ChatML multi-turn completions (`stream: true` SSE and non-streaming JSON, optional `--api-key` Bearer auth, full CORS preflight)

### Prefix KV Caching (Prompt Caching)
In `--serve` mode, `onion-gguf` automatically retains the Longest Common Prefix (LCP) of prior turns in `KvCache` (both VRAM and `--kv-offload-disk`), exposing `usage.prompt_tokens_details.cached_tokens` in JSON responses and rewinding cleanly on conversation branch edits (`--no-prefix-cache` disables this). On multi-turn conversations, only the new turn tokens are prefilled—reducing Time-To-First-Token (TTFT) proportionally to the cached prefix length (e.g., `408/420` tokens skipped -> ~`35x` fewer prefill steps).

## Verified Hardware Results (`AMD Radeon RX 580`, `Vulkan0`, `io_uring` + `O_DIRECT=ON`)

| Configuration | Pinned Layers | KV Cache VRAM | Total VRAM | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen2.5-Coder-3B-Q4_K_M` (0 layers pinned, streaming) | `0 / 36` | — | `337.52 MiB` | `0.161 tok/s` (`96%` PCIe+GPU overlapped behind NVMe) |
| `Qwen2.5-Coder-3B-Q4_K_M` (`--vram-budget 6500`, `f16` KV) | `36 / 36` | `144.00 MiB` | `2072.90 MiB` | `31.919 tok/s` (`0.000 ms` NVMe/PCIe) |
| `Qwen2.5-Coder-3B-Q4_K_M` (`--kv-type q8_0 --kv-offload-disk`) | `36 / 36` | `2.12 MiB` (staging) | `1931.03 MiB` | Clean ChatML / `Count from 1 to 10` |
| Synthetic Qwen MoE (`8 experts`, `top-k=2`, `Vulkan0`) | `0 / 4` (streamed) | `4.54 MiB` | `4.54 MiB` | `75.0%` MoE I/O skipped (`8/32` experts) |

## Benchmarks

| Escenario (Qwen2.5-Coder-3B-Q4_K_M, RX 580) | Capas en VRAM | Lectura Disco / tok | PCIe DMA / tok | Cómputo GPU / tok | Wall Time / tok | Rendimiento |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 100% VRAM Pinning (`--vram-budget 6500`) | 36 / 36 | 0.000 ms | 0.000 ms | 29.721 ms | 31.963 ms | 31.286 tok/s |
| Híbrido SSD SATA (`--vram-budget 1100`) | 10 / 36 | 4,522.07 ms | 778.65 ms | 100.59 ms | 4,568.96 ms | 0.219 tok/s |
| Híbrido HDD Mecánico (`--vram-budget 1100`) | 10 / 36 | 15,373.46 ms | 797.47 ms | 94.94 ms | 15,418.84 ms | 0.065 tok/s |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for Mermaid component, synchronization, MoE, and RAII ownership diagrams, and [docs/GRAPH_REPORT.md](docs/GRAPH_REPORT.md) for the `graphify` architectural knowledge graph report.
