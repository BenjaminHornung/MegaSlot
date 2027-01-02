#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "settings_registry.hpp"
#include <bit>
#include <cassert>
#include <cstdio>
#include <set>
#include <string_view>
#include <vector>

namespace hf::nemochonk::w137c {

// Model one output column per row. Use the same scalar arithmetic in both
// schedules to isolate WHT boundary, scratch indexing and sum-order errors.
static void rotate(float* a) {
    for (int d = 1; d < 128; d *= 2)
        for (int i = 0; i < 128; ++i) if (!(i & d)) {
            const float x = a[i], y = a[i + d];
            a[i] = x + y;
            a[i + d] = x - y;
        }
}

static void parity(int m, int k, int baseline_grid, Plan p) {
    std::vector<float> x(m * k), weights(k), tmp(m * p.grid), staged;
    unsigned seed = 137;
    auto sample = [&] {
        seed = 1664525u * seed + 1013904223u;
        return (int(seed >> 16) - 32768) / 32768.f;
    };
    for (float& a : x) a = sample();
    for (float& a : weights) a = sample();
    staged = x;
    for (int i = 0; i < m * k; i += 128) rotate(staged.data() + i);
    auto dot = [&](const float* a, int start, int count) {
        float s = 0;
        for (int i = 0; i < count; ++i) s += a[i] * weights[start + i];
        return s;
    };
    const int rows = (m + p.row_groups - 1) / p.row_groups;
    const int width = k / p.grid;
    std::vector<float> lds(p.lds / sizeof(std::uint16_t));
    for (int first = 0; first < m; first += rows) {
        const int count = std::min(rows, m - first);
        // Reverse completion must leave the reduction order unchanged.
        for (int s = p.grid - 1; s >= 0; --s) {
            const int start = s * width, block = start & ~127;
            assert(block + p.slice <= k && start + width <= block + p.slice);
            for (int r = 0; r < count; ++r) {
                float* row = lds.data() + r * p.slice;
                std::copy_n(x.data() + (first + r) * k + block, p.slice, row);
                for (int i = 0; i < p.slice; i += 128) rotate(row + i);
                tmp[first * p.grid + s * count + r] = dot(row + start - block, start, width);
            }
        }
        for (int r = 0; r < count; ++r) {
            float ref = 0, got = 0;
            for (int i = 0; i < k; i += k / baseline_grid)
                ref += dot(staged.data() + (first + r) * k + i, i, k / baseline_grid);
            for (int s = 0; s < p.grid; ++s) got += tmp[first * p.grid + s * count + r];
            assert(std::bit_cast<unsigned>(ref) == std::bit_cast<unsigned>(got));
        }
    }
}

int run() {
    std::set<std::string_view> names;
    constexpr std::string_view flag = "NEFON_B4_EXL3_SINGLE_M12_FUSED";
    for (const auto& spec : settings::registry()) {
        assert(names.insert(spec.name).second);
        if (flag == spec.name)
            assert(spec.type == settings::Type::Bool && std::string_view(spec.default_value) == "0");
    }
    assert(names.count(flag) == 1);
    constexpr int shapes[][4] = {{3072,1536,8,256}, {3072,4096,8,512}, {4096,3072,8,384},
                                 {3072,4096,8,512}, {12288,3072,2,1536}, {3072,12288,8,1536}};
    for (const int (&sh)[4] : shapes) { const int n=sh[0], k=sh[1], g=sh[2], slice=sh[3]; for (int m = 1; m <= 16; ++m) {
        const size_t budget = sizeof(float) * m * n * g;
        for (int b = 0; b <= 8; ++b) {
            const Plan p = solve(m,n,k,b,328,32768,budget,true,true);
            assert(bool(p.grid) == (m >= 9 && m <= 12 && b >= 2 && b <= 6));
            if (!p.grid) continue;
            assert(p.grid == g && p.slice == slice && p.lds <= 32256);
            assert(p.row_groups == (slice == 1536 && m >= 11 ? 2 : 1));
            assert(!solve(m,n,k,b,328,32768,budget-1,true,true).grid);
            assert(!solve(m,n,k,b,328,32768,budget,false,true).grid);
            assert(!solve(m,n,k,b,328,32768,budget,true,false).grid);
            assert(!solve(m,n,k,b,328,1,budget,true,true).grid);
            if (b == 5) parity(m,k,g,p);
        }
    }}
    for (int k : {-128,0,1535,1537,1600,2048})
        assert(!solve(12,3072,k,4,328,32256,1<<24,true,true).grid);
    assert(!solve(12,3071,1536,4,328,32256,1<<24,true,true).grid);
    assert(!solve(12,12288,3072,5,192,32256,1<<24,true,true).grid);
    assert(!solve(12,3072,1536,15,328,32256,1<<24,true,true).grid);
    std::printf("PASS W137-C: %zu settings, 0 duplicates, 6 shapes, M=1..16, scalar schedule parity 0 ULP\n", names.size());
    return 0;
}
} // namespace hf::nemochonk::w137c

int main() { return hf::nemochonk::w137c::run(); }
