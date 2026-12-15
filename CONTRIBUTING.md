# Contributing to `nefon`

Thank you for contributing to `nefon`! To keep inference speed, numerical fidelity, and multi-backend reliability high, please follow the guidelines below when opening a Pull Request.

---

## 1. Build & Automated Tests

- Run the CTest suite (`ctest --output-on-failure -LE model` plus relevant GPU tests) and report the exact command, hardware, and pass/fail results in your PR description.
- Every new feature, CLI option, loader, cache layout, or fused GPU kernel must include automated unit / parity tests in `nefon/tests/` (registered in `nefon/CMakeLists.txt`).
- Keep backend-specific code properly isolated:
  - Guard AMD/ROCm-only paths under `#if defined(__HIP_PLATFORM_AMD__)` (and WMMA paths under `NEFON_HIP_HAS_WMMA` / `NEFON_HIP_WMMA_GFX11` / `NEFON_HIP_WMMA_GFX12`).
  - Provide runtime opt-out environment toggles (`=0` -> baseline) for new kernel fusions.
  - Keep static `__shared__` memory `<= 48 KiB` on any kernel compiled by `nvcc` (unless dynamic shared memory is configured explicitly).

---

## 2. Mandatory Quality Checks for Architecture, Kernel, Cache, or Engine Changes

Any PR that modifies **model architecture, GPU kernels (QSA, GDN, MoE, EXL3, WHT, RMSNorm, quantization), KV cache / `PrefixRingCache` / PHOTON / disk spill, speculative decoding / verify, continuous batching, LoRA, or inference engine paths** must run and report all **three** end-to-end quality checks below. Silent numerical drift or subtle formatting/cache corruption is very hard to trace once merged, so benchmark numbers alone are not sufficient:

### A. KL Divergence Check (Logit Parity)
- Measure next-token logit divergence **`D_KL(P_baseline || P_pr)`** (mean KL, max KL, and top-1 token agreement) against unpatched `main` (or the PR's `=0` fallback toggle) over both short and long contexts (prefill + decode/verify).
- For lossless/bit-exact optimizations, KL should stay near zero (FP16 rounding noise only). For intentional approximation changes (quantization, compression, adapters), report the exact KL delta so reviewers can evaluate the tradeoff.

### B. Copy-Context Check (Verbatim Context Fidelity)
- Run a verbatim copy / exact-span recall test (copying structured text, identifiers, code snippets, or multi-needle spans verbatim from the prompt across short and long contexts).
- If the PR touches `PrefixRingCache`, KVarN, PHOTON, tail snapshots, or batching, test both **cold prefill** and **warm/switched/resumed turns** to verify zero cache corruption or off-by-one drift.

### C. Tool-Call Check (Structured Function Calling)
- Run end-to-end tool-calling checks via `/v1/chat/completions` (OpenAI) or `/v1/messages` (Anthropic), verifying:
  - Proper tool selection and `finish_reason == "tool_calls"` (or Anthropic `tool_use`),
  - Valid, schema-compliant JSON arguments (no broken delimiters, truncated tags, or malformed JSON),
  - Correct multi-turn follow-up after injecting tool results (on both cold and warm-cached turns).
- You can use `nefon/tests/test_photon_prefix_e2e.py` (which exercises multi-turn tool calling and paired cold/warm recall) or an equivalent live tool-call harness and paste the pass summary in the PR description.

---

## 3. Benchmarking & Hardware Reports

- Always report exact GPU model, VRAM, backend/driver/ROCm/CUDA version, model quant, and full `nefon-serve` CLI flags alongside speedups.
- Pure build/portability/docs PRs that do not alter inference math, kernels, or caching do not require the 3 quality checks in Section 2, but still must pass CTest.
