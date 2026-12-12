# AGENTS.md — onion-gguf AI Assistant Guide

## Architecture & Knowledge Graph
Before scanning the entire codebase, read the `graphify`-generated architectural report and Mermaid diagrams:
- [docs/GRAPH_REPORT.md](docs/GRAPH_REPORT.md) — Knowledge graph communities, god nodes, RAII hierarchy, thread synchronization, MoE `readv` streaming, and NVMe KV offload summary.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Mermaid component, double-buffered synchronization, MoE sequence, and RAII ownership diagrams.

To refresh the knowledge graph after code changes (excludes `build/`, `third_party/`, `.git/`, `docs/`, and `*.gguf` via `.graphifyignore`):
```bash
graphify update .
cp graphify-out/GRAPH_REPORT.md docs/GRAPH_REPORT.md
```

## Build & Test Commands
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONION_GGUF_VULKAN=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Sanitizer build (ASan + LSan + UBSan):
```bash
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DONION_GGUF_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

## Strict Zero-Leak & Safety Rules
1. **Zero FD Leaks:** Every POSIX file descriptor (`.gguf`, `io_uring`, NVMe KV spill files) MUST be owned by `onion_gguf::UniqueFd`. `test_phase1_phase2` and `test_phase5_generation` assert exact `/proc/self/fd` balance (`fds_after == fds_before`).
2. **Zero Steady-State Heap Leaks:** All `4096B`-aligned host buffers (`AlignedHostBuffer`), `mmap` rings (`MmapRegion`), and `ggml` contexts/buffers/events (`ggml_context_ptr`, `ggml_backend_buffer_ptr`, `ggml_backend_event_ptr`) MUST use RAII. Steady-state `mallinfo2().uordblks` must not grow across repeated pipeline runs.
3. **4096-Byte Alignment for `O_DIRECT`:** All `IoUringReader` offsets, lengths, and destination pointers must be 4096-byte aligned; preserve automatic `pread`/`preadv` fallback for seccomp-restricted environments.
4. **Thread Lifecycle:** `DoubleBufferedPipeline::io_thread_` (`std::jthread`) must remain declared last in `DoubleBufferedPipeline` and be cleanly stopped, woken, and joined in `~DoubleBufferedPipeline()`.
5. **Namespace & Modules:** Public headers live under `include/onion_gguf/` in `namespace onion_gguf`, organized in acyclic layers (`core` → `gguf` → `memory` → `architectures` → `runtime` → `chat` → `server`/`cli`, plus `tools`); keep every `.hpp`/`.cpp` ≤ 500 lines.
