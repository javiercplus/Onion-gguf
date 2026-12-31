# Performance benchmark: onion-gguf vs llama.cpp (LM Studio)

## Environment

- HP ZBook 15 G6, Intel Core i7-9850H (6 cores / 12 threads), 47.5 GiB RAM.
- NVIDIA Quadro T2000, 4096 MiB VRAM, driver 610.57.04.
- onion-gguf: `build-cuda`, `-DCMAKE_CUDA_ARCHITECTURES=75`, run with
  `LD_LIBRARY_PATH=$HOME/.local/cuda-env/lib64:$HOME/.local/cuda-env/lib`.
- llama.cpp: LM Studio backend `llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.86.0`
  (`llama-server`, CUDA 11 vendor runtime), `--fit on --fit-target 256`.
- No `llama-bench` is shipped by LM Studio; `pp`/`tg` are taken from the
  server's `timings.prompt_per_second` / `timings.predicted_per_second`.

## Method

- Same prompt (~500 tokens), `ctx=4096`, `threads=6`, `kv=q8_0`, `n_predict=128`,
  greedy decoding (`temperature=0`).
- onion: `--vram-budget 3550 --ram-budget 36000 --kv-type q8_0 --greedy`,
  measured by the `[Bench] pp=… tg=…` line in the CLI.
- Harness: `.bench/bench.py` (not versioned, machine-specific paths).
- **Warm-cache protocol:** the 12–24 GB models are measured after warming the
  OS page cache (2–3 consecutive runs, take the best warm run). Cold first runs
  after a different large model are dominated by page-faulted mmap experts and
  are 3–5x slower; they are discarded.

## Results (tok/s) — Inicial vs Paso A vs 3-Tier Final vs llama.cpp

"Inicial" = original per-token implementation. "Paso A" = batched GPU expert
apply + gpt-oss fix. "Final" = **Etapa 1 (3-tier autoconfig)** +
**Etapa 2 (batched prefill FlashAttention + batched MoE router)**.

| Model | Arch | Size | llama pp | Inicial pp | Paso A pp | **Final pp** | llama tg | Final tg | onion VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M Q8_0 | dense | 145 MB | 1620.8 | 192.1 | 190.4 | **214.3** | 223.6 | **220.9** | 192 / 0 MiB |
| granite-3.1-3b Q4_K_M | granitemoe | 2.0 GB | 319.7 | 29.0 | 69.1 | **157.5** | 93.2 | **43.2** | 2077 / 0 MiB |
| Ling-3.0-tiny IQ2_XXS | bailingmoe | 2.2 GB | 308.4 | 53.3 | 52.8 | **58.6** | 63.2 | **37.7** | 2175 / 0 MiB |
| gpt-oss-20b MXFP4 | gpt-oss | 12.1 GB | 76.2 | 3.68\* | 14.0 | **16.6** | 13.5 | **10.4** | 3485 / 8257 MiB |
| Qwen3-30B-A3B Q4_K_M | qwen3moe | 18.6 GB | 81.5 | — | 3.72 | **54.75** | 14.9 | **10.76** | 3484 / 14531 MiB |
| Qwen4-35B-A3B IQ2_XS | qwen4exp | 24.2 GB | 47.4 | — | 1.14 | **5.09** | 10.1 | **4.35** | 3485 / 8372 MiB |

\* before the gpt-oss fix, the default hybrid threshold crashed; the "inicial"
number was measured with `--hybrid-prefill-threshold 0` (PCIe streaming).

## What changed

### Paso A (commit `f8e262a`)
- Batched GPU expert apply: all user tokens of an expert run in one graph.
  granite pp 29.0 → 69.1.
- Restricted the all-RAM fused `mul_mat_id` CPU path to bias-free layers (it
  segfaulted on gpt-oss per-expert biases). gpt-oss pp 3.68 → 14.0.

### Etapa 1 — 3-tier autoconfig (commit `a08fcd7`)
- Runtime hardware autoconfig (`core/hardware_probe`): physical cores (not
  hyperthreads), free `cudaMemGetInfo` VRAM minus `--vram-headroom-mb`, and
  `MemAvailable` minus `--ram-headroom-mb`. All overridable by CLI flag or
  `--config <file.json>`.
- Tier 2 = RAM-resident AVX2 compute (`--tier2-compute auto|cpu|gpu-stream`),
  Tier 3 = NVMe `io_uring`/`O_DIRECT` ring (`--nvme-ring-mb`).
- Verified Tier 3 disk spill: forcing `--ram-budget 512` on gpt-oss moves 615
  experts to disk and runs without OOM.

### Etapa 2 — batched prefill (commit `82a3f5f`)
- `execute_moe_layer_batch` and the new `execute_dense_layer_batch` now build a
  **single graph per layer for all N prompt tokens**:
  - batched QKV projection + batched RoPE + QK-norm,
  - one strided `ggml_cpy` writes all N K/V rows to the KV cache,
  - `ggml_flash_attn_ext` with a causal (+sliding-window) F16 mask,
  - batched router `[n_experts, N]` with host-side top-k per row.
- Recurrent (Mamba2/DeltaNet/KDA), MLA, gated-Q, offloaded-KV and
  flash-unsupported layers fall back to the per-token path (no regression).
- granite pp 69.1 → 157.5 (2.3x), Qwen3 pp 3.72 → 54.75, Qwen4 pp 1.14 → 5.09,
  SmolLM2 pp 190.4 → 214.3. Batch parity vs per-token `max_diff < 1e-7`
  (`test_phase11_ling_granite`).

### Etapa 3 — decode `mul_mat_id` control
- `--fuse-moe-decode` / `--no-fuse-moe-decode` is now wired into the fused
  `ggml_mul_mat_id` decode path (default on; disabling falls back to the
  per-expert loop). Decode already runs all top_k experts of a layer inside a
  single graph, so launch overhead was not the decode bottleneck.

## Verdict

onion-gguf **does not beat** llama.cpp on prefill or decode for any of the six
local models on this 4 GB GPU, but the prefill gap closed dramatically:
granite 69 → 157 tok/s (2.3x), Qwen3 3.7 → 54.8 tok/s (14.7x), Qwen4
1.1 → 5.1 tok/s. It also uses far less VRAM than llama.cpp for the small models
(SmolLM2 192 vs 387 MiB) because it streams weights instead of mapping all of
them.

## Remaining bottlenecks

1. **Decoder is single-token and CUDA-launch bound.** llama.cpp keeps the model
   resident in the OS page cache and uses one fused `mul_mat_id` per layer with
   weights already on the GPU; onion either streams experts through small graphs
   (large models) or only offloads a subset to the 4 GB GPU.
2. **VRAM expert layout is interleaved (gate/up/down per expert, align-padded),
   not a contiguous `[n_embd, n_ff, n_experts]` block.** A fully fused VRAM
   `mul_mat_id` decode would require re-laying-out `ExpertTierCache` VRAM storage
   into per-tensor 3D blocks — deferred as a larger refactor.
3. **12–24 GB models exceed `vram + ram` compute locality.** Closing the
   remaining gap needs a "resident-in-RAM compute" mode (weights live in RAM,
   MoE GEMMs on CPU AVX2, GPU only for what fits) — converging on llama.cpp's
   execution model.

## RTX 3060 12 GB — Qwen4-35B-A3B-Uncensored AD-IQ2_XS (2026-12-31)

### Environment

- MSI Linux desktop: Intel Core i7-7700 (4 cores / 8 threads), 15.1 GiB RAM, Ubuntu Linux
  x86_64, kernel 7.0.0-48-generic, ADATA SU630 SATA SSD on `/`.
- NVIDIA GeForce RTX 3060, 12,288 MiB VRAM, driver 580.196.07, compute capability 8.6.
- onion-gguf commit `55295ec`, `build-cuda`, CUDA 12.4 `nvcc`,
  `-DONION_GGUF_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, host compiler `g++-13`.
- Model: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` **AD-IQ2_XS**, two shards
  (12.7 GB + 11.5 GB) merged with `llama-gguf-split --merge` to one 23 GB GGUF
  (`Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf`). onion-gguf does not load the split
  shards directly.

### Command and method

```bash
./build-cuda/onion-gguf-cli --serve \
  -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf \
  --host 0.0.0.0 --port 8087 \
  --vram-budget 11000 --ram-budget auto --experts-preload auto \
  --ctx-size 16384 --kv-offload vram --kv-type q8_0 --flash-attn -v
```

- Same synthetic prompt sizes as a same-day RTX 3060 comparison: short (~35–36 prompt
  tokens, cap 32/64), medium (~3,340 prompt tokens, cap 64), long (~13,705 prompt tokens,
  asks for the hidden code, cap 32). Non-streaming `/v1/chat/completions`,
  `temperature=0`, a fresh nonce per request. onion's response has no `timings` field;
  TTFT and decode come from the verbose server log (`[Done] ... TTFT=... decode=... tok/s`).
- Loaded layout: 40/41 dense layers in VRAM, 9,215 experts VRAM (8,471 MiB) + 1,025 mmap
  RAM (1,049 MiB), 0 disk experts, KV q8_0 in VRAM (170 MiB), VRAM 10,936 / 11,000 MiB,
  RAM 1,049 MiB. The first request after load includes startup overhead.
- `--profile ide` (Q4_0 RAM KV, N-gram speculative, dynamic expert cache) on the same
  model gave 3.64 s cold / 1.04 s warm short TTFT and 20.6 / 22.9 tok/s decode, slower
  than the q8_0 VRAM configuration above.

### Results

| Request | Prompt tokens | TTFT | Effective prefill tok/s | Generated tokens | Decode tok/s | Wall s |
|---|---:|---:|---:|---:|---:|---:|
| short, cap 32 (first request) | 36 | 4,101.1 ms | 8.8 | 32 | 26.0 | 5.35 |
| short, cap 64 (warm) | 35 | 962.1 ms | 36.4 | 64 | 28.2 | 3.28 |
| medium, cap 64 | 3,340 | 99,843.5 ms | 33.5 | 64 | 26.9 | 103.54 |
| long, cap 32 | 13,707 | 455,059.6 ms | 30.1 | 32 | 22.4 | 485.56 |

Effective prefill is prompt tokens divided by TTFT. The server ignored
`reasoning_effort="none"`, so at the 32/64-token caps the visible `content` was empty and
tokens went to `reasoning_content`. A separate repeat of the same long prompt with a
256-token cap hit the prefix cache (13,312 tokens): 256 tokens finished, 15.3 s TTFT,
22.1 tok/s decode, and the exact hidden code (`GIZLI-KOD-2o6u7ly3`) was returned in
`content`.

Same machine, updated Strata 0.1.100 shortcut (Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 131K
context, MTP on) measured warm 84–1,752 tok/s prefill, 45–82 tok/s decode and 285–290
tok/s long-prompt prefill; the two engines used different quantizations.
