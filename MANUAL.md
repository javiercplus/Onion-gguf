# onion-gguf User & API Manual

Complete reference for building, running, tuning, and serving **onion-gguf**.  
Español: [MANUAL_ES.md](MANUAL_ES.md) · Overview: [README.md](README.md) · Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · License: [LICENSE](LICENSE)

---

## 1. Building from Source

**Requirements:**
- Linux kernel >= 6.1 (for native `io_uring` + `O_DIRECT`; automatic `pread`/`preadv` fallback if `io_uring` is restricted)
- C++20 compiler (`g++` >= 11 or `clang++` >= 14)
- `cmake` >= 3.20 and `ninja`
- `Vulkan` SDK + `glslc` (auto-detected) and/or CUDA Toolkit
- Optional: `liburing-dev` (if absent, `onion-gguf` uses raw `<linux/io_uring.h>` syscalls directly)

**Vulkan build (AMD / Intel / NVIDIA):**
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j
```

**NVIDIA CUDA build (defaults to Turing `sm_75`, overrideable via `-DCMAKE_CUDA_ARCHITECTURES`):**
```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONION_GGUF_CUDA=ON -DONION_GGUF_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j
```
> *Note for GCC 14/15 hosts:* If `nvcc` reports an unsupported host GCC version, pass `-DCMAKE_CUDA_HOST_COMPILER=/path/to/g++-13`.

**CPU-only build:**
```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_CUDA=OFF -DONION_GGUF_VULKAN=OFF
cmake --build build-cpu -j
```

### CMake Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `ONION_GGUF_VULKAN` | `ON` (if Vulkan + `glslc` found) | Enable `ggml` Vulkan GPU backend |
| `ONION_GGUF_CUDA` | `OFF` | Enable `ggml-cuda` backend, `CUDA::cudart` `cudaHostRegister` pinned DMA, and native `Q8_0` KV FlashAttention |
| `CMAKE_CUDA_ARCHITECTURES` | `75` (when `ONION_GGUF_CUDA=ON`) | Target CUDA SM architecture (e.g., `75` for Quadro T2000 / GTX 16xx / RTX 20xx, `86` for RTX 30xx, `89` for RTX 40xx) |
| `ONION_GGUF_SANITIZERS` | `OFF` | Enable `-fsanitize=address,undefined` for host leak/UB checks |

---

## 2. CLI Reference (`onion-gguf-cli`)

`onion-gguf-server` is installed as a symlink to `onion-gguf-cli` and defaults to `--serve` mode.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m, --model <path>` | *(required)* | Path to `.gguf` model file (or first shard `*-00001-of-0000N.gguf`) |
| `--mmproj <path>` | *(none)* | Path to multimodal vision projector `.gguf` (e.g., Qwen-VL) |
| `--mmproj-tier <mode>` | `on-demand` | Vision projector tier: `auto`, `vram`, `ram`, or `on-demand` |
| `-p, --prompt <text>` | `"Hello onion-gguf"` | Input prompt for CLI generation |
| `-n, --n-predict <N>` | `64` | Maximum tokens to generate |
| `--vram-budget <MB>` | `auto` | Hard GPU VRAM cap in MiB. When unset, auto-detected as free VRAM − `--vram-headroom-mb` (nominal `3500`) |
| `--ram-budget <MB\|auto>` | `auto` | Hard host RAM preload cap in MiB (`0` disables RAM preloading; `auto` = `MemAvailable` − `--ram-headroom-mb`, default 2048 MiB) |
| `--weights-tier <mode>` | `auto` | Non-expert layer placement (`attn`/`norm`/`router`/`embd`): `auto`, `vram`, `ram`, or `disk` |
| `--experts-preload <mode>` | `auto` | MoE expert preload tier: `auto` (VRAM → pinned RAM → Disk), `vram`, `ram`, `disk`, or `none` |
| `--experts-preload-cap <MB>` | `0` *(uncapped)* | Optional explicit cap on total preloaded expert memory across tiers |
| `--ctx-size <N>` | `4096` | KV cache context window length (tested up to `32768+`) |
| `--kv-type <auto\|f16\|q8_0\|q4_0>` | `auto` | KV cache storage format (`auto` picks `f16` on Vulkan without `int_dot` when budget allows, else `q8_0`; native `q8_0`/`q4_0` on CUDA) |
| `--kv-offload <mode>` | `auto` | Unified KV cache placement: `auto` (VRAM → pinned RAM → Disk), `vram`, `ram`, or `disk` |
| `--kv-offload-ram` | `off` | Alias for `--kv-offload ram` (`cudaHostRegister` pinned host RAM + 1-layer VRAM staging) |
| `--kv-offload-disk` | `off` | Alias for `--kv-offload disk` (`O_DIRECT` disk spill; `--kv-offload-nvme` accepted as alias) |
| `--kv-offload-dir <path>` | `/tmp` | Mount directory for disk KV offload (e.g., `/mnt/nvme/tmp`) |
| `-fa, --flash-attn` | `ON` *(auto)* | Enable fused FlashAttention (`ggml_flash_attn_ext`) with native GQA & quantized KV |
| `--no-flash-attn` | `off` | Disable FlashAttention (force standard `ggml_mul_mat` + `ggml_soft_max_ext`) |
| `--pinned-dma` / `--no-pinned-dma` | `ON` | Enable or disable `cudaHostRegister` page-locked host DMA buffers |
| `--temp <float>` | `0.7` | Sampling temperature |
| `--top-k <int>` | `40` | Top-k sampling cutoff |
| `--top-p <float>` | `0.95` | Top-p nucleus sampling threshold |
| `--min-p <float>` | `0.05` | Min-p dynamic probability floor (`prob < min_p * max_prob` filtered) |
| `--repeat-penalty <float>` | `1.1` | Repetition penalty over recent tokens (`1.0` disables) |
| `--repeat-last-n <int>` | `64` | Rolling window length for repetition penalty |
| `--seed <uint64>` | `0` *(random)* | Explicit PRNG seed for reproducible sampling |
| `--greedy` | `off` | Force deterministic greedy argmax decoding (`temp=0`) |
| `--chat` | `auto` | Format prompt with auto-detected chat template |
| `--chat-template <name>` | `auto` | Override template: `auto`, `chatml`, `llama3`, `mistral`, `deepseek`, `harmony`, `granite`, `ling` |
| `--no-chat` | `off` | Disable auto chat template formatting |
| `--expert-profile-tokens <N>` | `128` | Tokens to profile before promoting hottest MoE experts into VRAM (`0` disables) |
| `--expert-map-save <path>` | *(none)* | Persist profiled hot-expert frequency map to disk |
| `--expert-map-load <path>` | *(none)* | Load pre-calibrated hot-expert map at startup |
| `--draft-model <path>` | *(none)* | Optional VRAM-resident small dense GGUF for speculative decoding |
| `--draft-steps <K>` | `4` | Number of draft tokens verified in parallel per round |
| `--draft-vram-budget <MB>` | `auto` | VRAM carve-out for the speculative draft model |
| `--gpu-device <idx>` | `0` | GPU device index |
| `-t, --threads <N>` | `0` *(auto)* | CPU thread cap (`0` = auto-detect physical cores to avoid SMT contention) |
| `--backend <mode>` | `auto` | Backend selection: `auto` (`CUDA0` → `Vulkan0` → `CPU`), `cuda`, `vulkan`, or `cpu` |
| `--cpu` | `off` | Force `ggml` CPU backend (alias for `--backend cpu`) |
| `--benchmark` | `off` | Print per-token and aggregate NVMe/PCIe/GPU telemetry |
| `--synthetic-moe` | `off` | Generate and benchmark a synthetic Qwen MoE GGUF |
| `--synthetic-dense` | `off` | Generate and benchmark a synthetic dense GGUF |
| `--serve` | `off` | Start OpenAI-compatible HTTP/1.1 + SSE server |
| `--profile <name>` | *(none)* | Preset profile: `ide` \| `agentic` (`Q4_0` RAM KV, `batch=512`, `spec-ngram`, `dyn-experts`, `max_concurrent=1`; later flags override) |
| `--host <addr>` | `127.0.0.1` | Server bind address |
| `--port <port>` | `8080` | Server listen port |
| `--api-key <key>` | *(none)* | Require `Authorization: Bearer <key>` on `/v1/*` |
| `--cors-origin <origin>` | `*` | `Access-Control-Allow-Origin` header value |
| `--no-prefix-cache` | `off` | Disable longest-common-prefix (LCP) KV cache reuse in server mode |
| `--unified-kv` / `--no-unified-kv` | `on` | Share a unified RAM KV pool across concurrent slots |
| `--max-concurrent`, `--parallel <N>` | `1` | Concurrent inference slots (`1..16`) |
| `--max-queue-size <N>` | `32` | Max FIFO waiting requests before HTTP `429 Too Many Requests` |
| `--queue-timeout-ms <ms>` | `60000` | Max FIFO queue wait time before HTTP `503 Service Unavailable` |
| `--kv-slots <N>` | `2` | Multi-slot RAM KV prefix cache slots (`0`/`1` = single active slot) |
| `--kv-checkpoints <N>` | `32` | Context checkpoint stride in tokens (`0` disables) |
| `--kv-cache-dir <path>` | `auto` | Persist pinned KV snapshots in `<path>/<model>-<hash16>` (`auto` = `/dev/shm/onion-gguf-kv` if `>= 80 MB/s`, `none` = off) |
| `--clear-cache` | `off` | Clear persisted KV snapshots for the active model on startup (or entire `--kv-cache-dir` if no model) |
| `--clear-cache-only` | `off` | Clear all persisted KV snapshots (including model subdirectories) in `--kv-cache-dir` and exit `0` |
| `--speculative-ngram` / `--no-speculative-ngram` | `off` | Enable zero-VRAM Prompt Lookup N-gram speculative decoding (`n=3..4`) |
| `--draft-max <N>` | `5` | Max N-gram candidate tokens per speculative pass (`1..16`) |
| `--dynamic-expert-cache` / `--no-dynamic-expert-cache` | `off` | Promote hot RAM/disk MoE experts into cold VRAM slots between idle turns |
| `--reasoning-format <fmt>` | `deepseek` | Reasoning output format: `deepseek` (`reasoning_content`) or `none` (raw in `content`) |
| `--prefill-batch-size <N>` | `512` | Physical prefill batch size |
| `--eval-batch-size <N>` | `2048` | Logical evaluation batch size |
| `--vram-headroom-mb <MB>` | `250` | VRAM headroom reserved below the auto-detected free VRAM |
| `--ram-headroom-mb <MB>` | `2048` | RAM headroom reserved below `MemAvailable` for the auto RAM budget |
| `--tier-policy <mode>` | `auto` | Alias of `--weights-tier` (`auto`/`vram`/`ram`/`disk`) |
| `--tier2-compute <mode>` | `auto` | Tier-2 (RAM-resident) expert compute: `auto`/`cpu` (AVX2, no PCIe) or `gpu-stream` |
| `--nvme-ring-mb <MB>` | `0` | NVMe `io_uring` staging-ring size for Tier-3 disk experts |
| `--batch-size <N>` | `512` | Sets the prefill batch size (and raises eval batch to match) |
| `--fuse-moe-decode` / `--no-fuse-moe-decode` | `on` | Fused `ggml_mul_mat_id` decode path (disable to force the per-expert loop) |
| `--hybrid-prefill-threshold <N>` | `32` | Batches ≥ N run RAM-resident MoE experts on CPU-AVX2 (`0` = off) |
| `--config <file.json>` | *(none)* | Load defaults from a JSON config file (CLI flags override) |
| `--system <text>` | *(none)* | System prompt for `--chat` / `-i` / `--agent` |
| `--no-think` | `off` | Disable thinking / reasoning mode |
| `--chat-template-file <path>` | *(none)* | Load an external `.jinja` / `.txt` chat template |
| `--mmap` / `--no-mmap` / `--pinned` | `mmap` | Weight loader: lazy `mmap` (default), `io_uring` O_DIRECT (`--no-mmap`), or pinned host (`--pinned`) |
| `--agent` | `off` | Agentic mode: native tool-calling loop (implies `--chat`) |
| `--mcp-config <file>` | *(none)* | Attach MCP servers from JSON (`{"mcpServers": {...}}`) |
| `--auto-approve` | `off` | Skip `[y/N/a]` approval for `bash` / `write_file` / `edit_file` |
| `--workspace <dir>` | `.` | Root directory the file tools are confined to |
| `--max-agent-steps <N>` | `12` | Maximum agent steps per task |
| `--tool-timeout-ms <ms>` | `30000` | Timeout for each `bash` tool call |
| `-v, --verbose` | `off` | Print real-time HTTP, prefill, parser state, and turn metrics to `stderr` |
| `-q, --quiet` | `off` | Silence interactive `stderr` progress bars (`--pinned`) and prefill spinners (which auto-enable only when `stderr` is a TTY and never pollute `stdout`) |
| `--log-tokens` / `--no-log-tokens` | `auto` | Stream live `[AI Think]`, `[AI Out]`, and `[AI Tool]` to `stderr` (ON by default with `-v`) |
| `--chat`, `-i` | `off` | Interactive multi-turn terminal chat (`/clear`, `/stats`, `/exit`) |
| `-h, --help` | — | Show CLI usage |

---

## 3. CLI Usage Examples

### Native Multi-Shard GGUF (`*-00001-of-0000N.gguf`)
Split GGUF models load natively without `llama-gguf-split --merge` or duplicating ~23–24 GB on disk:
- Always pass the **first shard** (`*-00001-of-0000N.gguf`) to `-m`.
- Keep all shards (`00001..0000N`) in the **same directory** with their original filenames.
- `onion-gguf` auto-detects the split via the filename pattern and `split.count` / `split.no` GGUF header metadata, dispatching per-tensor reads (`mmap`, `io_uring` `O_DIRECT`, and `qwen4exp` PLE table) directly to the matching shard.

```bash
./onion-gguf-cli \
  -m /models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  --kv-type q8_0 --ctx-size 8192 --pinned --chat -n 512
```

> **Interactive `stderr` progress:** When `stderr` is a TTY (and `-q`/`--quiet` is not set), `--pinned` preloading prints a single-line `\r` progress bar (MiB and `%`) and prefill displays a lightweight elapsed-time spinner that clears (`\r\033[K`) before the first token—keeping `stdout` clean for piping.

### Hybrid GPU + RAM Interactive Chat (`gpt-oss-20b-MXFP4`, `11.709 tok/s` on 4 GB VRAM)
```bash
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --vram-budget 3500 --kv-type q4_0 --threads 4 --ctx-size 8192 --chat -n 512
```

### Pure CPU Zero-Copy Chat (`0.000 ms` DMA, `7.30–7.98 tok/s`)
```bash
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --backend cpu --threads 4 --ctx-size 8192 --chat -n 512
```

### NVMe Streaming (`io_uring` + `O_DIRECT`)
```bash
./build-cuda/onion-gguf-cli \
  -m ../modelo-moe-grande.gguf \
  --vram-budget 3500 --ram-budget 8192 --threads 4 --chat
```

### Tier Profiling & Benchmark (`--benchmark`)
```bash
./build-cuda/onion-gguf-cli \
  -m ../gpt-oss-20b-MXFP4.gguf \
  --vram-budget 3500 --kv-type q4_0 --threads 4 --greedy --benchmark -n 96 \
  -p "<|start|>user<|message|>Write a Python binary search function with explanation.<|end|><|start|>assistant<|channel|>final<|message|>"
```

### Full VRAM Pinning (Low Latency)
```bash
./build/onion-gguf-cli \
  -m /path/to/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Write a C++20 function to check if a number is prime:" \
  --vram-budget 6500 --chat -n 64 --greedy --benchmark
```

### Long-Context `Q8_0` KV Cache with Disk Offload
```bash
./build/onion-gguf-cli \
  -m /path/to/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Count from 1 to 10:" \
  --vram-budget 6500 --ctx-size 32768 --kv-type q8_0 \
  --kv-offload-disk --kv-offload-dir /tmp --chat -n 32 --greedy --benchmark
```

### 4 GB NVIDIA GPU Tuning & Hardware Profile Recipes (Quadro T2000 / Turing `sm_75`)
Leave ~800 MiB headroom for the display compositor and CUDA scratch buffers (`--vram-budget 3200`), and choose the profile matching your host RAM and storage:
```bash
# 1. Qwen4-35B-A3B Hybrid Gated-DeltaNet + Zero-VRAM PLE (4 GB VRAM -> 12.384 tok/s, 3.23x vs LM Studio):
./build-cuda/onion-gguf-cli \
  -m /path/to/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  -p "Define io_uring in one clear sentence:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark

# 2. Low-VRAM + High-RAM Turbo Profile (4 GB VRAM + 32–46 GB RAM -> 7.444 tok/s on 30B MoE):
./build-cuda/onion-gguf-cli \
  -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Explain Linux io_uring:" \
  --vram-budget 3200 --ram-budget 20000 --experts-preload auto \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark

# 2. Long-Context 32k–64k Profile on 4 GB VRAM (34 MiB KV VRAM + pinned RAM DMA):
./build-cuda/onion-gguf-cli \
  -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Summarize this document:" \
  --vram-budget 3200 --ctx-size 32768 --kv-offload ram --kv-type q8_0 --flash-attn --chat -n 64 --benchmark

# 3. Zero-RAM / Pure NVMe Streaming Profile (8–16 GB RAM systems -> 1.021 tok/s on 30B MoE):
./build-cuda/onion-gguf-cli \
  -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  -p "Explain Linux io_uring:" \
  --vram-budget 3200 --ram-budget 0 --experts-preload vram \
  --kv-offload vram --kv-type q8_0 --flash-attn --chat -n 64 --greedy --benchmark
```

**Measured on NVIDIA Quadro T2000 (4 GB VRAM, `sm_75`) — Large MoE & Hybrid Models (`--vram-budget 3200`, `FlashAttn=ON`, `q8_0`):**

| Engine / Profile | Avg Disk Read | Avg PCIe DMA | Avg GPU Compute | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **AirLLM** *(PyTorch layer-by-layer baseline)* | — | — | — | `~0.02–0.05 tok/s` |
| **LM Studio / `llama.cpp`** *(35B MoE partial offload ref)* | — | — | — | `3.83 tok/s` |
| **`onion-gguf` Vulkan0 + HDD** (`Qwen3-30B-A3B-Q4_K_M`) | `12033.29 ms` | `833.29 ms` | `650.85 ms` | `0.073 tok/s` |
| **`onion-gguf` CUDA0 + NVMe Zero-RAM** (`Qwen3-30B-A3B`, `--ram-budget 0`) | `840.50 ms` | `3.18 ms` | `128.01 ms` | **1.021 tok/s** |
| **`onion-gguf` CUDA0 + 32k RAM KV** (`Qwen3-30B-A3B`, `--ctx-size 32768 --kv-offload ram`) | `918.43 ms` | `3.55 ms` | `137.23 ms` | **0.936 tok/s** |
| **`onion-gguf` CUDA0 + Pinned RAM Turbo** (`Qwen3-30B-A3B-Q4_K_M`, 18 GB) | **`0.000 ms`** | **`2.50 ms`** | **`125.90 ms`** | **7.444 tok/s** *(1.94× vs LM Studio)* |
| **`onion-gguf` CUDA0 + Zero-VRAM PLE** (`Qwen4-35B-A3B-AD-IQ2_XS`, 256 experts + 11 GiB PLE on disk) | **`0.389 ms`** *(PLE `io_uring`)* | **`1.68 ms`** | **`73.49 ms`** | **12.384 tok/s** *(**3.23× vs LM Studio**)* |

**Measured on AMD Radeon RX 580 (`RADV POLARIS10`, 8 GB VRAM) — `Qwen2.5-Coder-3B-Instruct-Q4_K_M` (`--vram-budget 6000 --kv-offload vram --greedy`, `[Static Graph: ON]`, `KV Cache: f16 (auto)`):**
- **Throughput:** **48.402 tok/s** (`Avg GPU Compute: 19.390 ms/tok`, `Avg Wall Time: 20.660 ms/tok`)

### Hybrid Layer Streaming (4 GB VRAM Simulation)
```bash
./build/onion-gguf-cli \
  -m /path/to/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  -p "Hello" --vram-budget 1100 -n 16 --greedy --benchmark
```

---

## 4. OpenAI-Compatible HTTP/1.1 + SSE Server

Start the server once to pin static layers and keep `io_uring` warm across requests (or use `--profile ide` for Zed/agentic coding):

```bash
# Quick IDE / Zed preset (max_concurrent=1 serializes auxiliary title requests to avoid DDR4 contention)
./build-cuda/onion-gguf-cli --profile ide \
  -m /path/to/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  --vram-budget 3500 --port 8080 -v

# Manual server configuration
./build/onion-gguf-server \
  -m /path/to/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  --vram-budget 6500 --host 0.0.0.0 --port 8080 \
  --cors-origin "*" --ctx-size 8192 --kv-type f16
```

### Endpoints

| Method & Path | Auth | Description |
| :--- | :--- | :--- |
| `OPTIONS *` | Bypassed | Immediate `204 No Content` CORS preflight (`Access-Control-Max-Age: 86400`) |
| `GET /health` | Optional | Returns backend, pinned layers, `active_requests`, `max_concurrent`, `queued_requests`, `max_queue_size`, `unified_kv`, `kv_checkpoints` |
| `GET /v1/models` | Optional | Returns OpenAI-format model list |
| `GET /v1/cache/stats` | Optional | Returns cached tokens per slot, `Pinned Slot #0` status (`tokens`, `has_tools`), checkpoint count, `--kv-cache-dir` bytes/speed, and `DynamicExpertCache` stats |
| `POST /v1/cache/clear` | Optional | Clears in-memory KV/prefix/checkpoints/pinned slots and persisted `--kv-cache-dir` files (`409 Conflict` if requests are active/queued) |
| `POST /v1/chat/completions` | Optional | Multi-turn completions with `reasoning_content`, JSON/Qwen-XML/Harmony `tool_calls`, `max_completion_tokens` (default `4096`), and SSE `usage` |
| `POST /v1/completions` | Optional | Legacy text completions (JSON or SSE with `usage`) |

### `curl` Examples

**Non-streaming completion:**
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "onion-gguf",
    "messages": [{"role": "user", "content": "Count from 1 to 5:"}],
    "max_tokens": 32,
    "temperature": 0.0
  }'
```

**Streaming SSE completion:**
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "onion-gguf",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true,
    "max_tokens": 64
  }'
```

### Connecting Open WebUI, Cline, Roo Code, OpenCode, or Local LAN WebUIs
1. Launch with `--host 0.0.0.0 --port 8080 --cors-origin "*"` (or restrict `--cors-origin http://localhost:5173`).
2. Set the OpenAI API Base URL in your client to `http://<server-ip>:8080/v1` and model name to `onion-gguf`.
3. Every response—including `OPTIONS` (`204`), `200`, `401`, `404`, `429`, `500`, and `text/event-stream`—includes full CORS headers (`Access-Control-Allow-Methods: GET, POST, OPTIONS`, `Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept, Cache-Control`).
4. **Reasoning (`reasoning_content`) & Tool Calling (`tools` / `tool_calls`):** `<think>...</think>` blocks are automatically extracted into `reasoning_content` (and `delta.reasoning_content` in SSE), while OpenAI `tools`, `tool_choice`, `role: "tool"` messages, and `<tool_call>...</tool_call>` responses map natively to `tool_calls` with `finish_reason: "tool_calls"`.
5. **Per-Request `reasoning_effort`:** Passing `"reasoning_effort": "none"` (or `"off"`) in `/v1/chat/completions` disables thinking **for that request only** without mutating server config—preventing short `max_tokens` budgets from being consumed inside `reasoning_content` with an empty `content`:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"onion-gguf","messages":[{"role":"user","content":"Reply OK"}],"reasoning_effort":"none","max_tokens":16}'
```
6. **`timings` Object:** Both `/v1/chat/completions` and `/v1/completions` include a `llama.cpp`-style `timings` object alongside `usage` in non-streaming responses and final SSE chunks for easy benchmarking without `-v` logs:
```json
"timings": {
  "prompt_n": 24, "prompt_ms": 48.20, "prompt_per_second": 497.93,
  "predicted_n": 16, "predicted_ms": 340.50, "predicted_per_second": 46.99,
  "cache_n": 18
}
```

---

## 5. KV Cache, RoPE & Prefix Reuse Internals

- **Static Layer Pinning (`VramLayerCache`):** Layers `0..K-1` are loaded once into a dedicated `ggml_backend_buffer_t`. Layers `K..N-1` stream asynchronously through a 2-slot `PinnedHostPool` and 2-slot `VramRingBuffer`.
- **Disk KV Offload (`--kv-offload-disk`):** Opens an immediately unlinked temporary file (`mkostemp` + `unlink`) in `--kv-offload-dir` with `O_DIRECT`, keeping only a 1-layer staging pair in VRAM (`2.12 MiB` for `Qwen2.5-3B` at `ctx=4096 q8_0`).
- **Longest-Common-Prefix (LCP) Reuse:** `KvCache` tracks `cached_tokens_` across requests. On multi-turn chats, `match_prefix()` retains `0..P-1` (always evaluating at least 1 token for fresh logits), `truncate_to(P)` rewinds cleanly on edited messages, and `usage.prompt_tokens_details.cached_tokens` reports the reused token count.

---

## 6. Supported Model Architectures & Tested Models

> **Note:** `gemma` / `gemma2` / `gemma3` architectures are **explicitly excluded**.

| GGUF `general.architecture` | Model Families / Tested Models | Key Kernel & Forward-Graph Features | Auto-Detected `--chat` Template |
| :--- | :--- | :--- | :--- |
| **`qwen2` / `qwen2moe`** | Qwen2.5 Dense (`0.5B`–`72B`, Coder, Math), Qwen2.5-MoE (`Qwen2.5-Coder-3B-Instruct-Q4_K_M`) | GQA, QKV biases (`attn_{q,k,v}.bias`), NEOX RoPE (`freq_base=1e6`), YaRN RoPE scaling, dense 3-tier layer spill (`VRAM → Pinned RAM → io_uring Disk`), gated shared experts (`qwen2moe`) | `chatml` (`<\|im_start\|>...<\|im_end\|>`) |
| **`qwen3` / `qwen3moe`** | Qwen3 Dense & MoE (`Qwen3-30B-A3B-Q4_K_M`, 128 experts, `top_k=8`) | Per-head QK-Norm (`attn_{q,k}_norm`), GQA, NEOX RoPE, FlashAttention (`ggml_flash_attn_ext`), 3-tier `ExpertTierCache`, hot-expert profiling | `chatml` (`<\|im_start\|>...<\|im_end\|>`) |
| **`qwen4exp`** | Qwen4 Hybrid (`Qwen4-35B-A3B-Uncensored-AD-IQ2_XS`, 256 experts + 11 GiB PLE) | Hybrid Gated-DeltaNet SSM (`ggml_ssm_conv` + `ggml_gated_delta_net_ext`, sigmoid output gate) + Gated Full-Attention + 4-stream `GatedResidual` Hyper-Connections + **zero-VRAM on-demand `io_uring` PLE lookup** on `blk.1` | `chatml` (`<\|im_start\|>...<\|im_end\|>`) |
| **`gpt-oss`** | OpenAI `gpt-oss-20b` (32 experts), `gpt-oss-120b` (128 experts) | Native `GGML_TYPE_MXFP4` experts, clamped SwiGLU (`ggml_swiglu_oai`), router & per-expert biases, Attention Sinks (`ggml_flash_attn_ext_set_sinks`), alternating SWA (`window=128`), YaRN RoPE | `harmony` (`<\|start\|>role<\|message\|>...<\|end\|>`) |
| **`bailingmoe` / `bailingmoe2`** | InclusionAI Ling (`Ling-Lite`, `Ling-Plus`, `Ling-2.0`, 64/256 experts) | Per-head QK-Norm, partial NEOX RoPE (`rope.dimension_count`), sigmoid router gating with `exp_probs_b` bias, resident shared experts (`ffn_*_shexp`) | `ling` (`<role>HUMAN</role>...<\|role_end\|>`) or `chatml` |
| **`bailingmoe3`** | Ling 3.0 (`Ling-3.0-tiny`, hybrid KDA + MLA) | Gated KDA recurrent layer + Multi-Head Latent Attention (compressed KV), sigmoid router, resident shared experts | `ling` / `chatml` |
| **`granitemoe` / `granitemoehybrid`** | IBM Granite 3.x MoE & Granite 4.0 Hybrid | `embedding_scale`, `residual_scale`, `attention.scale`, `1 / logit_scale`, NoPE (`rope.type=none`), Mamba-2 SSM (`ggml_ssm_conv` + `ggml_ssm_scan`) hybrid MoE + shared experts | `granite` (`<\|start_of_role\|>...<\|end_of_role\|>...<\|end_of_text\|>`) |
| **`llama` / `mistral`** | Llama 3.x, Mistral / Mixtral dense GQA models | Standard/NEOX RoPE, GQA, FlashAttention, dense 3-tier layer spill (`VRAM → Pinned RAM → io_uring Disk`) | `llama3` (`<\|start_header_id\|>`) / `mistral` (`[INST]`) |
| **`granite` / `granitehybrid`** | IBM Granite dense & hybrid | `embedding_scale`, `residual_scale`, NoPE/NEOX RoPE, Mamba-2 SSM hybrid dense | `granite` |
| **`cohere` / `command-r`** | Cohere Command-R | Multiplicative `logit_scale`, GQA, NEOX RoPE | `chatml` |
| **`phi3` / `phi4`** | Phi-3 / Phi-4 dense | GQA, partial/NEOX RoPE, fused QKV | `chatml` |
| **`deepseek2`** | DeepSeek-V2 style | MLA (compressed KV), NEOX RoPE | `chatml` |

---

## 7. Running the Test & Leak Audit Suite

```bash
ctest --test-dir build-cuda --output-on-failure -V
```

All 13 suites (`phase1_phase2`, `phase3_moe`, `phase5_generation`, `phase6_server`, `phase7_prefix_cache`, `phase8_speculative`, `phase9_qwen4exp`, `phase10_gpt_oss`, `phase11_ling_granite`, `phase12_qwen25`, `phase13_mmap_hybrid_bailing3`, `agent_tools`, `agent_mcp`) verify functional correctness plus `/proc/self/fd` file-descriptor balance and `mallinfo2()` steady-state heap balance (`0` leaks).
