// ============================================================================
// W4D-2: K3 GDP-Left-Fold — host-side launcher definition
// ============================================================================
// Sole TU that launches k3_gdp_vgpr_fold_kernel (repo invariant: no raw
// __global__ launches across translation units). Graph-safe: stream param,
// no sync, zero heap. Opt-in via NEFON_GDP_VGPR_FOLD=1 (default off).
// Non-HIP builds compile a clean stub that returns false.
//
// Offline ISA verification (no GPU execution):
//   CLANG=/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/llvm/bin/clang
//   $CLANG -x hip --offload-arch=gfx1100 -O3 --cuda-device-only \
//     -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off \
//     -I nefon/include -S nefon/csrc/nemochonk/nemochonk_gdp_vgpr_fold.cu -o /tmp/k3.s
//   Result: 145 VGPR, 25 SGPR, 0/0 spills, 0 LDS, 0 v_dual, 4x v_permlanex16.
// ============================================================================

#include "nemochonk_gdp_vgpr_fold.cuh"

namespace hf {
namespace nemochonk {

bool launch_gdp_vgpr_fold(
    float* state,
    const float* k,
    const float* v,
    const float* q,
    const float* bg,
    float* out,
    int mc, int m,
    GdpVgprFoldStream_t stream) {
    if (state == nullptr || k == nullptr || v == nullptr || q == nullptr ||
        bg == nullptr || out == nullptr) {
        return false;
    }
    if (mc < 0 || m < 0 || mc + m <= 0) {
        return false;
    }
    if (!gdp_vgpr_fold_enabled()) {
        return false;  // opt-in toggle off (default): caller uses fallback path
    }
#if defined(__HIP_PLATFORM_AMD__)
    // 96 WGs (24 heads x 4 col-groups), 1 Wave32 each, 0 LDS, stream-ordered.
    k3_gdp_vgpr_fold_kernel<<<kGdpVgprFoldNumGroups, kGdpVgprFoldWaveSize, 0, stream>>>(
        state, k, v, q, bg, out,
        static_cast<uint32_t>(mc), static_cast<uint32_t>(m));
    return true;
#else
    // CUDA / CPU fallback: this kernel is HIP-only (gfx1100-tuned). Return
    // false so the caller falls back to the existing GDP recurrence path.
    (void)state; (void)k; (void)v; (void)q; (void)bg; (void)out;
    (void)mc; (void)m; (void)stream;
    return false;
#endif
}

}  // namespace nemochonk
}  // namespace hf
