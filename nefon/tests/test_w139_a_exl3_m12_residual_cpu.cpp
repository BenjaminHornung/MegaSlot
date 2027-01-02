#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "nemochonk_w139_a_exl3_m12_residual.hpp"
#include "settings_registry.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w139a {

static void rotate(float* a) {
    for (int d = 1; d < 128; d *= 2)
        for (int i = 0; i < 128; ++i) if (!(i & d)) {
            const float x = a[i], y = a[i + d];
            a[i] = x + y;
            a[i + d] = x - y;
        }
}

// One output-column GEMV model (same scalar arithmetic as W137-C parity test).
// Reference: direct staged-buffer dot in baseline grid order (no window slicing).
static std::vector<float> gemv_reference(const std::vector<float>& x, const std::vector<float>& weights,
                                         int m, int k, int baseline_grid) {
    std::vector<float> staged = x;
    for (int i = 0; i < m * k; i += 128) rotate(staged.data() + i);
    auto dot = [&](const float* a, int start, int count) {
        float s = 0;
        for (int i = 0; i < count; ++i) s += a[i] * weights[start + i];
        return s;
    };
    std::vector<float> out(static_cast<size_t>(m), 0.0f);
    for (int r = 0; r < m; ++r) {
        float ref = 0;
        for (int i = 0; i < k; i += k / baseline_grid)
            ref += dot(staged.data() + static_cast<size_t>(r) * static_cast<size_t>(k) + i,
                       i, k / baseline_grid);
        out[static_cast<size_t>(r)] = ref;
    }
    return out;
}

// Fused plan schedule: windowed WHT + split-K + row-tiling + reverse completion.
// Asserts internal 0-ULP parity against staged reference (same as W137-C).
static std::vector<float> gemv_fused_plan(const std::vector<float>& x, const std::vector<float>& weights,
                                          int m, int k, int grid, int row_groups, int slice) {
    std::vector<float> staged = x;
    for (int i = 0; i < m * k; i += 128) rotate(staged.data() + i);
    auto dot = [&](const float* a, int start, int count) {
        float s = 0;
        for (int i = 0; i < count; ++i) s += a[i] * weights[start + i];
        return s;
    };
    const int rows = (m + row_groups - 1) / row_groups;
    const int width = k / grid;
    std::vector<float> lds(static_cast<size_t>(rows) * static_cast<size_t>(slice));
    std::vector<float> tmp(static_cast<size_t>(m) * static_cast<size_t>(grid));
    std::vector<float> out(static_cast<size_t>(m), 0.0f);
    for (int first = 0; first < m; first += rows) {
        const int count = std::min(rows, m - first);
        // Reverse completion must leave the reduction order unchanged.
        for (int s = grid - 1; s >= 0; --s) {
            const int start = s * width;
            const int block = start & ~127;
            assert(block + slice <= k && start + width <= block + slice);
            for (int r = 0; r < count; ++r) {
                float* row = lds.data() + static_cast<size_t>(r) * static_cast<size_t>(slice);
                std::copy_n(x.data() + static_cast<size_t>(first + r) * static_cast<size_t>(k) + block,
                            slice, row);
                for (int i = 0; i < slice; i += 128) rotate(row + i);
                tmp[static_cast<size_t>(first) * static_cast<size_t>(grid) +
                    static_cast<size_t>(s) * static_cast<size_t>(count) + static_cast<size_t>(r)] =
                    dot(row + start - block, start, width);
            }
        }
        for (int r = 0; r < count; ++r) {
            float ref = 0;
            for (int i = 0; i < k; i += k / grid)
                ref += dot(staged.data() + static_cast<size_t>(first + r) * static_cast<size_t>(k) + i,
                           i, k / grid);
            float got = 0;
            for (int s = 0; s < grid; ++s)
                got += tmp[static_cast<size_t>(first) * static_cast<size_t>(grid) +
                           static_cast<size_t>(s) * static_cast<size_t>(count) + static_cast<size_t>(r)];
            // Schedule parity invariant (0 ULP) - same as W137-C.
            assert(std::bit_cast<std::uint32_t>(ref) == std::bit_cast<std::uint32_t>(got));
            out[static_cast<size_t>(first + r)] = got;
        }
    }
    return out;
}

static std::vector<float> apply_residual(const std::vector<float>& gemv,
                                         const std::vector<float>& residual,
                                         bool add_to_y) {
    std::vector<float> y = gemv;
    if (add_to_y) {
        assert(y.size() == residual.size());
        for (size_t i = 0; i < y.size(); ++i) y[i] += residual[i]; // exact same op as add_f32_inplace_kernel
    }
    return y;
}

static void check_registry() {
    std::set<std::string_view> names;
    constexpr std::string_view w137 = "NEFON_B4_EXL3_SINGLE_M12_FUSED";
    constexpr std::string_view w139 = "NEFON_B4_EXL3_SINGLE_M12_RESIDUAL_FUSED";
    for (const auto& spec : settings::registry()) {
        assert(names.insert(spec.name).second);
        if (w137 == spec.name)
            assert(spec.type == settings::Type::Bool && std::string_view(spec.default_value) == "0");
        if (w139 == spec.name)
            assert(spec.type == settings::Type::Bool && std::string_view(spec.default_value) == "0");
    }
    assert(names.count(w137) == 1);
    assert(names.count(w139) == 1);
}

static void check_dispatch_logic() {
    // Exhaustive over the decision axes (pure CPU, mirrors nemochonk_quant.cu).
    for (int band_i = 0; band_i < 2; ++band_i)
    for (int w137_i = 0; w137_i < 2; ++w137_i)
    for (int limited_i = 0; limited_i < 2; ++limited_i)
    for (int add_i = 0; add_i < 2; ++add_i)
    for (int stop_i = 0; stop_i < 2; ++stop_i)
    for (int rf_i = 0; rf_i < 2; ++rf_i) {
        const bool band = band_i != 0;
        const bool w137_on = w137_i != 0;
        const bool limited = limited_i != 0;
        const bool add_to_y = add_i != 0;
        const bool has_stop = stop_i != 0;
        const bool residual_fused = rf_i != 0;
        const Dispatch d = classify(band, w137_on, limited, add_to_y, has_stop, residual_fused);
        if (!band || !w137_on) {
            assert(d == Dispatch::kNotBand);
        } else if (limited) {
            assert(d == Dispatch::kFallbackLimited);
        } else if (add_to_y && !residual_fused) {
            assert(d == Dispatch::kFallbackAddToY);
        } else if (has_stop && !residual_fused) {
            assert(d == Dispatch::kFallbackEarlyStop);
        } else {
            assert(d == Dispatch::kTryPath);
        }

        // Gate-off safety: with residual_fused=false, d_early_stop/add_to_y must never
        // take the try path (bit-identical fallback to legacy).
        if (!residual_fused && w137_on && band && !limited && (add_to_y || has_stop)) {
            assert(d == Dispatch::kFallbackAddToY || d == Dispatch::kFallbackEarlyStop);
        }
        // Gate-on closure: with residual_fused=true, only limited blocks the try path
        // (plus the non-band/w137-off cases).
        if (residual_fused && w137_on && band && !limited) {
            assert(d == Dispatch::kTryPath);
        }
    }
}

static void check_plan_diagnose_and_parity() {
    constexpr int shapes[][4] = {{3072,1536,8,256}, {3072,4096,8,512}, {4096,3072,8,384},
                                 {3072,4096,8,512}, {12288,3072,2,1536}, {3072,12288,8,1536}};
    for (const int (&sh)[4] : shapes) { const int n=sh[0], k=sh[1], g=sh[2], slice=sh[3]; for (int m = 1; m <= 16; ++m) {
        const size_t budget = sizeof(float) * static_cast<size_t>(m) * static_cast<size_t>(n) * static_cast<size_t>(g);
        for (int b = 0; b <= 8; ++b) {
            const auto p = hf::nemochonk::w137c::solve(m,n,k,b,328,32768,budget,true,true);
            const auto dr = hf::nemochonk::w137c::diagnose(m,n,k,b,328,32768,budget,true,true);
            // diagnose() must agree with solve() on accept/reject.
            assert((p.grid != 0) == (dr == hf::nemochonk::w137c::PlanReject::kNone));
            const bool expect_accept = (m >= 9 && m <= 12 && b >= 2 && b <= 6);
            assert(bool(p.grid) == expect_accept);
            if (!p.grid) {
                // Forensic reason is stable for the known rejection classes.
                if (!(m >= 9 && m <= 12)) assert(dr == hf::nemochonk::w137c::PlanReject::kMBand);
                else if (b < 2 || b > 6) assert(dr == hf::nemochonk::w137c::PlanReject::kBits);
                continue;
            }
            assert(p.grid == g && p.slice == slice && p.lds <= 32256);
            assert(p.row_groups == (slice == 1536 && m >= 11 ? 2 : 1));
            // Scratch/alignment/active gates.
            assert(!hf::nemochonk::w137c::solve(m,n,k,b,328,32768,budget-1,true,true).grid);
            assert(hf::nemochonk::w137c::diagnose(m,n,k,b,328,32768,budget-1,true,true) == hf::nemochonk::w137c::PlanReject::kDivScratch);
            assert(!hf::nemochonk::w137c::solve(m,n,k,b,328,32768,budget,false,true).grid);
            assert(hf::nemochonk::w137c::diagnose(m,n,k,b,328,32768,budget,false,true) == hf::nemochonk::w137c::PlanReject::kNotAligned);
            assert(!hf::nemochonk::w137c::solve(m,n,k,b,328,32768,budget,true,false).grid);
            assert(hf::nemochonk::w137c::diagnose(m,n,k,b,328,32768,budget,true,false) == hf::nemochonk::w137c::PlanReject::kNotActive);
            assert(!hf::nemochonk::w137c::solve(m,n,k,b,328,1,budget,true,true).grid);
            assert(hf::nemochonk::w137c::diagnose(m,n,k,b,328,1,budget,true,true) == hf::nemochonk::w137c::PlanReject::kLds);

            // Numerical parity model vs legacy gemv + residual_add for d_early_stop/add_to_y combos.
            // d_early_stop non-null but not triggered => identical arithmetic (early-exit not taken).
            for (int add_i = 0; add_i < 2; ++add_i)
            for (int stop_i = 0; stop_i < 2; ++stop_i) {
                const bool add_to_y = add_i != 0;
                const bool has_early_stop = stop_i != 0;
                (void)has_early_stop; // kernel early-exit not taken in this model (value==0)

                // Deterministic inputs.
                std::vector<float> x(static_cast<size_t>(m) * static_cast<size_t>(k));
                std::vector<float> weights(static_cast<size_t>(k));
                std::vector<float> residual(static_cast<size_t>(m), 0.0f);
                unsigned seed = 139u * static_cast<unsigned>(m) + 17u * static_cast<unsigned>(b) + (add_to_y ? 3u : 0u);
                auto sample = [&]() {
                    seed = 1664525u * seed + 1013904223u;
                    return (static_cast<int>(seed >> 16) - 32768) / 32768.0f;
                };
                for (float& a : x) a = sample();
                for (float& a : weights) a = sample();
                for (float& a : residual) a = sample();

                // "Legacy" baseline grid schedule + add (reference).
                const auto legacy_gemv = gemv_reference(x, weights, m, k, g);
                const auto legacy_out = apply_residual(legacy_gemv, residual, add_to_y);

                // "Fused" W137-C plan schedule + same add (fused-wrapper for add_to_y).
                const auto fused_gemv = gemv_fused_plan(x, weights, m, k, p.grid, p.row_groups, p.slice);
                const auto fused_out = apply_residual(fused_gemv, residual, add_to_y);

                assert(legacy_out.size() == fused_out.size());
                for (size_t i = 0; i < legacy_out.size(); ++i) {
                    // 0-ULP parity: same scalar arithmetic + same reduction order.
                    assert(std::bit_cast<std::uint32_t>(legacy_out[i]) == std::bit_cast<std::uint32_t>(fused_out[i]));
                }
            }
        }
    }
}
}

static void check_reject_reasons() {
    // Shape/guard rejection reasons (diagnose() forensic).
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,4,328,32256,1<<24,true,false) == hf::nemochonk::w137c::PlanReject::kNotActive);
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,4,328,32256,1<<24,false,true) == hf::nemochonk::w137c::PlanReject::kNotAligned);
    assert(hf::nemochonk::w137c::diagnose(8,3072,1536,4,328,32256,1<<24,true,true) == hf::nemochonk::w137c::PlanReject::kMBand);
    assert(hf::nemochonk::w137c::diagnose(13,3072,1536,4,328,32256,1<<24,true,true) == hf::nemochonk::w137c::PlanReject::kMBand);
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,1,328,32256,1<<24,true,true) == hf::nemochonk::w137c::PlanReject::kBits);
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,7,328,32256,1<<24,true,true) == hf::nemochonk::w137c::PlanReject::kBits);
    assert(hf::nemochonk::w137c::diagnose(12,3071,1536,4,328,32256,1<<24,true,true) == hf::nemochonk::w137c::PlanReject::kShape);
    // Unsupported K/N shapes.
    for (int k : {-128,0,1535,1537,1600,2048})
        assert(hf::nemochonk::w137c::diagnose(12,3072,k,4,328,32256,1<<24,true,true) == hf::nemochonk::w137c::PlanReject::kShape);
    // Grid/scratch/lds.
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,4,328,32256,0,true,true) == hf::nemochonk::w137c::PlanReject::kDivScratch);
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,4,328,1,(1u<<24),true,true) == hf::nemochonk::w137c::PlanReject::kLds);
    // Target too small to split -> grid==1.
    assert(hf::nemochonk::w137c::diagnose(12,3072,1536,4,1,32256,(1u<<24),true,true) == hf::nemochonk::w137c::PlanReject::kGrid);

    // The 6 Core v7.5-S shapes are all accepted for M=9..12, bpw=2..6 (sanity).
    constexpr int shapes[][2] = {{3072,1536}, {3072,4096}, {4096,3072}, {3072,4096}, {12288,3072}, {3072,12288}};
    for (const int (&sh)[2] : shapes) { const int n=sh[0], k=sh[1]; for (int m = 9; m <= 12; ++m) for (int b = 2; b <= 6; ++b) {
        const int g = (n == 12288 || k == 12288) ? ((n == 12288 && k == 3072) ? 2 : 8) : 8;
        (void)g;
        const size_t budget = sizeof(float) * static_cast<size_t>(m) * static_cast<size_t>(n) * 16u; // generous
        assert(hf::nemochonk::w137c::diagnose(m,n,k,b,328,32768,budget,true,true) == hf::nemochonk::w137c::PlanReject::kNone);
    }}
}

static void check_fallback_counter_struct() {
    // Counter struct is present and default-zero-constructible (static storage in real use).
    w137c::FallbackReasons r;
    assert(r.limited.load(std::memory_order_relaxed) == 0);
    assert(r.add_to_y.load(std::memory_order_relaxed) == 0);
    assert(r.d_early_stop.load(std::memory_order_relaxed) == 0);
    assert(r.not_ready.load(std::memory_order_relaxed) == 0);
    assert(r.no_plan.load(std::memory_order_relaxed) == 0);
    // record_fallback increments reason + total.
    auto before_total = w137c::b4_exl3_single_m12_fallbacks.load(std::memory_order_relaxed);
    auto before_lim = w137c::b4_exl3_single_m12_fallback_reasons.limited.load(std::memory_order_relaxed);
    w137c::record_fallback(w137c::b4_exl3_single_m12_fallback_reasons.limited);
    assert(w137c::b4_exl3_single_m12_fallback_reasons.limited.load(std::memory_order_relaxed) == before_lim + 1);
    assert(w137c::b4_exl3_single_m12_fallbacks.load(std::memory_order_relaxed) == before_total + 1);
    // restore (keep global state clean for any other test in same process)
    w137c::b4_exl3_single_m12_fallback_reasons.limited.fetch_sub(1, std::memory_order_relaxed);
    w137c::b4_exl3_single_m12_fallbacks.fetch_sub(1, std::memory_order_relaxed);
}

int run() {
    check_registry();
    check_dispatch_logic();
    check_plan_diagnose_and_parity();
    check_reject_reasons();
    check_fallback_counter_struct();
    std::printf("PASS W139-A: registry unique (W137-C+W139-A default=0), dispatch exhaustive (M1..16 x6 shapes x bpw2..6 x add_to_y x d_early_stop x limited x gates), diagnose==solve, 0-ULP gemv+residual parity, fallback reasons\n");
    return 0;
}
} // namespace hf::nemochonk::w139a

int main() { return hf::nemochonk::w139a::run(); }
