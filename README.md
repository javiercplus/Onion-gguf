# onion-gguf

<a href="https://dl.javierc.online/wtfpl-babe/WTFPL-BABE.txt">
  <img src="https://dl.javierc.online/wtfpl-babe/wtfpl-babe-badge.png" alt="License: WTFPL-BABE" height="28">
</a>


C++20 LLM inference engine over `ggml` + Linux `io_uring` (`O_DIRECT`) + **CUDA / Vulkan**, built to run large dense and MoE models on modest GPUs and tiered storage by peeling and streaming layers like an onion.

## Highlights

- **3-Tier Memory & I/O Hierarchy:**
  - **Tier 1 — GPU VRAM (`512B`-aligned + CUDA `MATRIX_ROW_PADDING`):** Resident embeddings/routers, static non-expert layers (`VramLayerCache`), and hot MoE experts (`ExpertTierCache` VRAM tier) with zero disk I/O and zero PCIe transfer.
  - **Tier 2 — Pinned Host RAM (`cudaHostRegister` 256 MiB slabs):** Preloads overflow MoE experts and large KV caches (`--kv-offload ram`) in page-locked host RAM for `~2.5 ms/tok` async PCIe DMA without touching disk.
  - **Tier 3 — Scattered `io_uring` `O_DIRECT` `readv` Disk Streaming:** Evaluates resident MoE routers first and streams only active `top-k` expert byte ranges directly from NVMe/SSD/HDD (`93.75%` MoE I/O savings on 128-expert models).
- **Fused FlashAttention (`ggml_flash_attn_ext`) & Native Quantized KV (`F16`/`Q8_0`/`Q4_0`):** Handles GQA (`n_head != n_head_kv`), Qwen3/Qwen4 QK-Norm, NEOX RoPE (`ggml_rope_ext`), and Longest-Common-Prefix (LCP) KV cache reuse natively without upcasting quantized KV views.
- **Granular Per-Component Tier Policies:** Independently tune `--vram-budget`, `--ram-budget`, `--weights-tier`, `--experts-preload`, `--experts-preload-cap`, `--kv-offload`, `--flash-attn`, and `--pinned-dma` for any GPU/RAM/NVMe hardware profile.
- **CUDA, Vulkan & CPU Backends (`--backend auto|cuda|vulkan|cpu`):** Auto-prioritizes `CUDA0` (Turing `sm_75`+ FP16 Tensor Cores), falling back seamlessly to `Vulkan0` and CPU.
- **Supported Model Architectures (Dense, MoE & Hybrid SSM):**
  - **Qwen2.5 (`qwen2` / `qwen2moe`):** Dense (`0.5B`–`72B`, Coder/Math) with QKV biases, YaRN RoPE, and 3-tier dense layer spill (`VRAM -> Pinned RAM -> io_uring Disk`), plus `qwen2moe` gated shared experts.
  - **Qwen3 (`qwen3` / `qwen3moe`):** QK-Norm, GQA, NEOX RoPE, and 128-expert sparse streaming (`Qwen3-30B-A3B`).
  - **Qwen4 (`qwen4exp`):** Hybrid Gated-DeltaNet SSM + Gated Full-Attention + 4-stream `GatedResidual` Hyper-Connections + 256-expert MoE + **zero-VRAM on-demand `io_uring` lookup** for the 11 GiB `per_layer_token_embd` PLE table (`Qwen4-35B-A3B`).
  - **OpenAI `gpt-oss` (`gpt-oss-20b` / `gpt-oss-120b`):** Native `GGML_TYPE_MXFP4` experts, clamped SwiGLU (`ggml_swiglu_oai`), per-expert biases, Attention Sinks (`ggml_flash_attn_ext_set_sinks`), alternating SWA, YaRN RoPE, and Harmony chat template.
  - **InclusionAI Ling (`bailingmoe` / `bailingmoe2`):** QK-Norm, partial RoPE, sigmoid routing with `exp_probs_b` bias, and resident shared experts.
  - **IBM Granite (`granitemoe` / `granitemoehybrid`):** Scaled embeddings/residuals/attention/logits, NoPE, and Mamba-2 SSM (`ggml_ssm_conv` + `ggml_ssm_scan`) hybrid MoE.
  - **Llama & Mistral (`llama` / `mistral`):** Dense GQA transformers with 3-tier layer spill. *(Note: Gemma architectures are intentionally excluded.)*
- **Modern Sampler, Auto Chat Templates, Hot-Expert Profiling & Speculative Decoding:** Full `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed`, automatic GGUF `tokenizer.chat_template` detection (`chatml`, `llama3`, `mistral`, `deepseek`, `harmony`, `granite`, `ling`), `--expert-profile-tokens` / `--expert-map-{save,load}`, and VRAM-resident `--draft-model` speculative decoding.
- **Zero-Dependency OpenAI Server:** Built-in HTTP/1.1 + SSE server (`onion-gguf-server`) with Longest-Common-Prefix (LCP) KV cache reuse, full CORS preflight, and pure C++20 GGUF BPE tokenization.

## Architecture

```mermaid
flowchart LR
    subgraph Storage["Tier 3: NVMe / SSD (io_uring O_DIRECT, 4096B aligned)"]
        GGUF[".gguf Weights & Cold MoE Experts"]
        PLE["11 GiB qwen4exp PLE Table (0 MiB Resident)"]
    end

    subgraph RAM["Tier 2: Pinned Host RAM (cudaHostRegister 256 MiB Slabs)"]
        EXP_RAM["Overflow MoE Experts & Dense Layer Spill"]
        KV_RAM["Large Context KV Cache (32k-128k)"]
    end

    subgraph VRAM["Tier 1: GPU VRAM (CUDA sm_75+ / Vulkan, 512B Aligned)"]
        SKEL["Dense Skeleton + RecurrentState (Gated-DeltaNet / Mamba-2 + Hyper-Connections)"]
        EXP_VRAM["Sparse MoE Expert Cache (Hot-Expert Profiling + K+1 Batched Unioning + MXFP4)"]
        FA["Fused FlashAttention (GQA, QK-Norm, Attention Sinks, SWA, Native Q8_0 KV)"]
    end

    subgraph Server["CLI & OpenAI Server Layer (-t/--threads CPU Cap)"]
        API["/v1/chat/completions & /v1/completions (LCP KV Prefix Cache + Reasoning + Tool Calls + min-p)"]
        DRAFT["VRAM-Resident Speculative Draft Model (K+1 Verify)"]
    end

    GGUF -->|"io_uring readv_batch"| EXP_RAM
    GGUF -->|"Cold miss stream"| EXP_VRAM
    PLE -->|"Zero-VRAM 16-head O_DIRECT lookup (0.389 ms/tok)"| SKEL
    EXP_RAM -->|"Async PCIe DMA (~1.68 ms/tok)"| EXP_VRAM
    KV_RAM -->|"1-layer DMA staging"| FA
    SKEL --> FA
    FA --> EXP_VRAM
    EXP_VRAM --> API
    DRAFT -->|"Draft K tokens"| API
```

## Benchmarks

### `NVIDIA Quadro T2000 (4 GB VRAM, sm_75)` — Large MoE & Hybrid Models (`--vram-budget 3200`, `FlashAttn=ON`, `q8_0`)

| Engine / Model Profile | Storage / Tiers | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AirLLM** *(PyTorch layer-by-layer baseline)* | Disk streaming | — | — | — | `~0.02–0.05 tok/s` |
| **LM Studio / `llama.cpp`** *(35B MoE partial CPU/GPU offload reference)* | VRAM + CPU RAM | — | — | — | `3.83 tok/s` |
| **`onion-gguf` Vulkan0 + HDD** (`Qwen3-30B-A3B-Q4_K_M`) | HDD (`/dev/sda1`) | `12033.29 ms` | `833.29 ms` | `650.85 ms` | `0.073 tok/s` |
| **`onion-gguf` CUDA0 + NVMe Zero-RAM** (`Qwen3-30B-A3B`, `--ram-budget 0`) | `502` VRAM / `0` RAM / `5642` NVMe | `840.50 ms` | `3.18 ms` | `128.01 ms` | **1.021 tok/s** |
| **`onion-gguf` CUDA0 + 32k RAM KV** (`Qwen3-30B-A3B`, `--ctx-size 32768 --kv-offload ram`) | `34.00 MiB` KV VRAM + `1632 MiB` pinned RAM | `918.43 ms` | `3.55 ms` | `137.23 ms` | **0.936 tok/s** |
| **`onion-gguf` CUDA0 + Pinned RAM Turbo** (`Qwen3-30B-A3B-Q4_K_M`, 18 GB) | `502` VRAM / `5642` pinned RAM / `0` Disk | **`0.000 ms`** | **`2.50 ms`** | **`125.90 ms`** | **7.444 tok/s** *(1.94× vs LM Studio)* |
| **`onion-gguf` CUDA0 + Zero-VRAM PLE** (`Qwen4-35B-A3B-AD-IQ2_XS`, 256 experts + 11 GiB PLE on disk) | `592` VRAM (`2943 MiB`) / `9648` pinned RAM (`8938 MiB`) / **0 MiB PLE** | **`0.389 ms`** *(PLE `io_uring`)* | **`1.68 ms`** | **`73.49 ms`** | **12.384 tok/s** *(**3.23× vs LM Studio**)* |

```mermaid
xychart-beta
    title "Quadro T2000 (4 GB VRAM) — Large MoE Throughput (tok/s)"
    x-axis ["Vulkan+HDD", "NVMe 0-RAM", "LM Studio", "Qwen3-30B Turbo", "Qwen4-35B PLE"]
    y-axis "Tokens / sec" 0 --> 14
    bar [0.073, 1.021, 3.83, 7.444, 12.384]
```

### `AMD Radeon RX 580` (`RADV POLARIS10`, 8 GB VRAM) — `Qwen2.5-Coder-3B-Instruct-Q4_K_M` (`Vulkan0`, `io_uring O_DIRECT=ON`)

| Configuration | Pinned Layers | KV Cache | VRAM Usage | Latency / tok | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **100% VRAM Pinning (`Static Graph: ON`, `--greedy`)** | `36 / 36` | `ctx=4096 f16 (auto)` (VRAM) | `2072.92 MiB` | `20.660 ms` *(`19.390 ms` GPU)* | **48.402 tok/s** |
| **100% VRAM + 32k KV Offload SSD** | `36 / 36` | `ctx=32768 q8_0` (SSD) | `1945.90 MiB` | `97.666 ms` | **10.239 tok/s** |
| **Hybrid SATA SSD Streaming** | `10 / 36` | `ctx=4096 f16` (VRAM) | `929.24 MiB` | `4568.956 ms` | **0.219 tok/s** |
| **Hybrid Mechanical HDD Streaming** | `10 / 36` | `ctx=4096 f16` (VRAM) | `929.24 MiB` | `15418.840 ms` | **0.065 tok/s** |

### OpenAI-Compatible Server (`reasoning_content`, `tools` / `tool_calls`, & IDE Profile)
- **`POST /v1/chat/completions`** & **`POST /v1/completions`** natively support **OpenAI Reasoning (`reasoning_content`)** (`--reasoning-format deepseek|none`, `<think>...</think>` and Harmony `analysis`/`final`), **OpenAI Function Tool Calling** (JSON `<tool_call>`, Qwen XML `<function=...><parameter=...>`, and Harmony `commentary to=functions.*`, multi-tool indexing, `role: "tool"`), `max_completion_tokens` (default `4096`), and SSE `usage` reporting — drop-in compatible with **Zed**, **Open WebUI**, **Cline**, **Roo Code**, and **OpenCode**.
- **IDE Acceleration Stack (`--profile ide`):** Combines `Q4_0` RAM KV cache (`--kv-offload ram`), `eval=2048`/`batch=512` prefill, 32-token `Context Checkpoints`, `/dev/shm/onion-gguf-kv` snapshot persistence (`>= 80 MB/s` probed), zero-VRAM **Prompt Lookup N-gram Speculative Decoding** (`--speculative-ngram --draft-max 5`), **Dynamic Hot-Expert VRAM Promotion** (`--dynamic-expert-cache`), FIFO `RequestScheduler` (`--max-concurrent`, `429`/`503`), and live cache control (`GET /v1/cache/stats`, `POST /v1/cache/clear`, `--clear-cache`).

## Dependencies & Quick Build

Requires Linux >= 6.1, C++20, `CMake` >= 3.20, `Ninja`, `Vulkan` + `glslc` and/or **CUDA Toolkit (`nvcc`)**, and `ggml` (`third_party/ggml` or `../llama.cpp/ggml`, optional `liburing`).

**Vulkan Build (AMD / Intel / NVIDIA):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

**CUDA Build (NVIDIA Turing `sm_75` default; override `-DCMAKE_CUDA_ARCHITECTURES` for Ampere `86` / Ada `89`):**
```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONION_GGUF_CUDA=ON -DONION_GGUF_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```
> *Tip for GCC 14/15 hosts:* If `nvcc` rejects the system GCC version, pass `-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++-13`.

**CPU-Only Build:**
```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=OFF -DONION_GGUF_VULKAN=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

## Quick Start — Hardware Profile Recipes

**1. Qwen4-35B-A3B Hybrid + Zero-VRAM PLE Profile (4 GB Quadro T2000, `12.384 tok/s`, 3.23× vs LM Studio):**
```bash
./build-cuda/onion-gguf-cli -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  -p "Define io_uring in one clear sentence:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark
```

**2. Low-VRAM + High-RAM Turbo Profile (4 GB Quadro T2000 + 32–46 GB RAM, `7.444 tok/s` on 30B MoE):**
```bash
./build-cuda/onion-gguf-cli -m Qwen3-30B-A3B-Q4_K_M.gguf -p "Explain Linux io_uring:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark
```

**3. Long-Context 32k–64k Profile on 4 GB VRAM (`34 MiB` KV VRAM staging + pinned RAM DMA):**
```bash
./build-cuda/onion-gguf-cli -m Qwen3-30B-A3B-Q4_K_M.gguf -p "Summarize this document:" \
  --vram-budget 3200 --ctx-size 32768 --kv-offload ram --kv-type q8_0 --flash-attn --chat -n 64 --benchmark
```

**4. Zero-RAM / Pure NVMe Streaming Profile (8–16 GB RAM systems, `1.021 tok/s` on 30B MoE):**
```bash
./build-cuda/onion-gguf-cli -m Qwen3-30B-A3B-Q4_K_M.gguf -p "Explain Linux io_uring:" \
  --vram-budget 3200 --ram-budget 0 --experts-preload vram \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark
```

**OpenAI-Compatible HTTP/SSE Server (IDE / Zed Preset Profile):**
```bash
# One-flag IDE preset (Q4_0 RAM KV, batch=512/eval=2048, checkpoints=32, /dev/shm KV persistence,
# N-gram speculative decoding, dynamic expert cache, DeepSeek reasoning separation, port 8080)
./build-cuda/onion-gguf-cli --profile ide -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  --vram-budget 3500 --port 8080 -v

# Clear persisted KV snapshots from /dev/shm/onion-gguf-kv (standalone or on startup)
./build-cuda/onion-gguf-cli --clear-cache-only
curl -s http://127.0.0.1:8080/v1/cache/stats
curl -s -X POST http://127.0.0.1:8080/v1/cache/clear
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

`onion-gguf` is released under the **WTFPL-BABE** — see [LICENSE](LICENSE) for full terms and upstream third-party notices (`ggml`/`llama.cpp` MIT, `AirLLM` Apache-2.0 inspiration).
