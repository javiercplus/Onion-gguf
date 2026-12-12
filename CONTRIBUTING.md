# Contributing Guide 

Thank you for your interest in contributing to **Onion-gguf**. This project maintains a low-level, hardware-focused architecture (`VRAM -> Pinned RAM -> io_uring O_DIRECT`) with lean code and zero unnecessary abstractions. To keep the codebase maintainable and easy to review, **all Pull Requests (PRs) must strictly follow these rules**.

---

## 1. Strict Pull Request Rules

1. **No AI Slop (No LLM-written PR descriptions or unreviewed AI code dumps):**
   - PRs with descriptions written by an AI (bloated bullet lists, generic corporate summaries, or filler prose) will be closed immediately.
   - Write the PR description in your own words: state **what real problem it solves**, **why it is needed**, and **how you tested it on real hardware**.
   - If you use coding assistants, you are 100% responsible for understanding, cleaning, and verifying every single line before opening a PR. Massive unreviewed code dumps will be rejected without review.

2. **Small, focused, and atomic changes only:**
   - **One PR = One concrete goal** (a targeted bug fix, support for a specific tensor/operator, an isolated performance optimization, or a small documentation fix).
   - **No massive refactors** or oversized PRs touching dozens of files or rewriting entire subsystems without prior discussion in an Issue.
   - If a feature is large, break it down into small, independent, self-contained PRs that can be reviewed and verified one at a time.

3. **Respect project scope:**
   - Do not add support for intentionally excluded model families (such as `gemma`) or introduce heavy external dependencies.

---

## 2. Technical Requirements Before Submitting

Before opening a PR, verify locally:

- **Clean build with zero warnings:**
  ```bash
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build build --parallel

```

* **All test suites pass (`13/13`):**
```bash
ctest --test-dir build --output-on-failure

```


* **Zero memory or file descriptor (`FD`) leaks:** If your change touches `io_uring`, `ggml` backend buffers, KV cache, or pinned host RAM, add or update a test in `tests/` verifying exact `/proc/self/fd` balance and heap stability.
* **Clear, concise commits:** Use short, descriptive commit messages (e.g., `fix(io_uring): align read buffer offset to 4096 bytes`, `feat(arch): add missing bias tensor in qwen2moe`).

---

## 3. PR Description Template

Keep your PR description brief and technical:

### What changed
- Direct 2–3 line explanation of the concrete change.

### How it was tested
- Exact command run, backend used (CPU / Vulkan / CUDA), and `ctest` or benchmark output.

