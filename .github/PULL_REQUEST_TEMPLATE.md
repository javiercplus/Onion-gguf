## What changed
<!-- Write a brief, human-written description (2–4 sentences) explaining what problem this PR solves and what was modified. PRs with AI-generated filler descriptions or unreviewed massive refactors will be closed. -->


## Scope Check
- [ ] This PR is small, focused, and addresses a single concrete goal (bug fix, targeted operator/tensor support, isolated optimization, or docs).
- [ ] I wrote this description myself and personally reviewed/tested every changed line.
- [ ] No excluded model families (such as `gemma`) or heavy external dependencies were added.

## How it was tested
<!-- Paste the exact command(s) run, backend tested (CPU / Vulkan / CUDA), and ctest / benchmark output. -->
- [ ] `cmake --build build --parallel` succeeded with zero warnings.
- [ ] `ctest --test-dir build --output-on-failure` passed all test suites (`10/10`).
- [ ] Verified zero memory or file descriptor (`/proc/self/fd`) leaks.

```text
# Paste your test/benchmark output here
