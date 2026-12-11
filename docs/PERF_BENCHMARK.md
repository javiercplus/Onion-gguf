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
  measured by the new `[Bench] pp=… tg=…` line in the CLI.
- Harness: `.bench/bench.py` (not versioned, machine-specific paths).

## Results (tok/s)

| Model | Arch | Size | llama pp | onion pp (before) | onion pp (after) | llama tg | onion tg (before) | onion tg (after) | llama VRAM / RSS | onion VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M Q8_0 | dense | 145 MB | 1620.8 | 192.1 | 190.4 | 223.6 | 198.6 | 198.8 | 387 / 308 MiB | 192 / 0 MiB |
| granite-3.1-3b Q4_K_M | granitemoe | 2.0 GB | 319.7 | 29.0 | **69.1** | 93.2 | 38.7 | 39.5 | 2307 / 376 MiB | 2077 / 0 MiB |
| Ling-3.0-tiny IQ2_XXS | bailingmoe | 2.2 GB | 308.4 | 53.3 | 52.8 | 63.2 | 34.2 | 34.2 | 2337 / 429 MiB | 2175 / 0 MiB |
| gpt-oss-20b MXFP4 | gpt-oss | 12.1 GB | 76.2 | 3.68\* | **14.0** | 13.5 | 3.17\* | **10.4** | 3447 / 11367 MiB | 3485 / 8257 MiB |
| Qwen3-30B-A3B Q4_K_M | qwen3moe | 18.6 GB | 81.5 | — | 3.72 | 14.9 | — | 9.25 | 3337 / 17877 MiB | 3484 / 14531 MiB |
| Qwen4-35B-A3B IQ2_XS | qwen4exp | 24.2 GB | 47.4 | — | 1.14 | 10.1 | — | 2.18 | 3451 / 6420 MiB | 3485 / 8372 MiB |

\* before the fix, gpt-oss crashed with the default hybrid threshold; the
"before" number was obtained with `--hybrid-prefill-threshold 0` (PCIe streaming).

## What changed (Paso A)

- `apply_expert_to_users` now applies **all user tokens of an expert in a single
  batched GPU graph** (`mul_mat` with `[n_embd, U]`) instead of one graph per
  (expert, token). granite pp 29.0 → 69.1 (+2.4x).
- The all-RAM fused `ggml_mul_mat_id` CPU path segfaulted for models with
  per-expert biases (gpt-oss). It is now restricted to bias-free layers; the
  per-expert batched CPU path is used otherwise. gpt-oss pp 3.68 → 14.0
  (+3.8x), tg 3.17 → 10.4 (+3.3x), no crash.
- `ctest` 11/11 in `build-cpu` and `build-cuda`.

## Verdict

onion-gguf does **not** beat llama.cpp on prefill or decode for any of the six
local models on this 4 GB GPU. It uses somewhat less VRAM for the small models
(e.g. SmolLM2 192 vs 387 MiB, granite 2077 vs 2307 MiB) because it streams
weights instead of mapping everything.

## Remaining bottlenecks (Pasos B and C, not implemented)

1. **Prefill attention is per-token.** `execute_moe_layer_batch` builds and
   runs one attention graph per token per layer, and the router is also
   evaluated per token. llama.cpp processes the whole prompt with batched
   FlashAttention + `mul_mat_id`. This dominates the 20–40x pp gap.
2. **Decode MoE is not fused.** Decode launches `top_k` graphs per layer
   instead of one `ggml_mul_mat_id` over selected experts.
3. **Architecture mismatch for models that do not fit.** llama.cpp keeps the
   model in the OS page cache and computes MoE on CPU AVX2 + the GPU subset;
   onion streams experts through small graphs. On a 4 GB GPU this is the
   dominant cost for 12–24 GB models.

Even a correct batched-attention + fused-decode implementation is unlikely to
close the 20–40x gap for the 18–24 GB models; closing it requires a
"resident-in-RAM compute" mode (weights live in RAM, MoE GEMMs on CPU AVX2,
GPU only for what fits), i.e. converging on llama.cpp's execution model.
