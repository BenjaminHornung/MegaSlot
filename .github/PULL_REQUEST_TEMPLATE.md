## Summary

<!-- Describe what this PR changes and why. -->

## Scope
- [ ] Architecture / GPU kernels / quantization / LoRA
- [ ] KV cache / `PrefixRingCache` / PHOTON / continuous batching / speculative decoding
- [ ] Server / API / CLI / Web UI
- [ ] Build / portability / docs / tests only

---

## Verification & Tests

- **Hardware / Env:** <!-- e.g. RTX 3090 (CUDA 12.x) or RX 7900 XTX (ROCm 10.x) -->
- **Model & Flags:** <!-- exact model quant + nefon-serve flags -->
- **CTest results:** <!-- command run + pass/fail count -->
- [ ] Added or updated unit / kernel parity tests in `nefon/tests/` for new functionality

---

## Mandatory Quality Checks (Required for Architecture / Kernel / Cache / Engine Changes)

> See [CONTRIBUTING.md](CONTRIBUTING.md) for details. Required whenever a PR changes inference math, kernels, KV/prefix cache, attention, MoE/GDN/EXL3, speculative verify, batching, LoRA, or engine architecture. Check `N/A` only for pure build/docs/non-inference PRs.

- [ ] **KL Divergence Check** (`D_KL(P_baseline || P_pr)` vs `main` or `=0` toggle — report mean KL, max KL, top-1 agreement across short + long ctx):
  - Result: `...`
- [ ] **Copy-Context Check** (verbatim context copy / multi-needle recall across short + long ctx, both cold and warm/switched cache turns if applicable):
  - Result: `...`
- [ ] **Tool-Call Check** (live end-to-end tool calling via `/v1/chat/completions` or `/v1/messages`, valid JSON args + multi-turn follow-up, e.g. `nefon/tests/test_photon_prefix_e2e.py`):
  - Result: `...`
- [ ] **Cross-Backend Safety:** HIP/CUDA-specific paths are properly guarded, runtime opt-out toggles (`=0`) are provided for new fusions, and static `__shared__` stays `<= 48 KiB` on CUDA paths.

---

## Benchmarks (if applicable)

| Workload | Before | After | Delta |
|---|---:|---:|---:|
| | | | |
