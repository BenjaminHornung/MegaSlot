#pragma once

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>

namespace hf::nemochonk::w138d {
inline constexpr char key[] = "NEFON_B4_V4_MICRO_LAUNCH_COLLAPSE";
inline std::atomic<bool> enabled{false};
inline std::atomic<uint64_t> dispatches{}, launches_saved{}, ctas_before{}, ctas_after{};

constexpr bool eligible(int b, int m, int k, bool batch_ghost, bool compact, bool skip) {
    return b == 4 && m >= 1 && m <= 12 && k >= 2 && batch_ghost && !compact && !skip;
}

constexpr int threads(int m) { return m >= 8 ? 64 : 32; }
constexpr int blocks(int m) { return m * 768 / threads(m); }

// Matches nemochonk_engine.cu launch_nemochonk_copy_f32 grid:
// grid = max(1, min(64, ((n >> 2) + 255) / 256)) for n>0.
constexpr int copy_f32_blocks(int n) {
    if (n <= 0) return 0;
    const int g = ((n >> 2) + 255) / 256;
    return g < 1 ? 1 : (g > 64 ? 64 : g);
}

// FP32 reentry snapshot-destination fusion (m=2/m=3 micro passes):
// legacy = copy_f32(streams->P) + S1(P,P_out=null) + S2(P,P) = 1 copy + 2 kernels.
// collapsed = S1(streams,P_out=P) + S2(P,P) = 2 kernels (copy removed; S1 already accepts P_out).
constexpr int reentry_copy_elems(int m) { return m * 3072; }
constexpr int reentry_before_ctas(int m) { return copy_f32_blocks(reentry_copy_elems(m)) + 2 * m; }
constexpr int reentry_after_ctas(int m) { return 2 * m; }
constexpr int reentry_launches_saved() { return 1; }

// CPU model of the affected S1 loop, one 3072-column stream. The following
// projections and S2 use the original device specializations unchanged.
inline float snapshot_sum(const float* src, float* snapshot) {
    float lanes[256]{}, partial[32]{};
    for (int i = 0; i < 3072; ++i) {
        const float x = src[i];
        if (snapshot) snapshot[i] = x;
        lanes[i % 256] = std::fma(x, x, lanes[i % 256]);
    }
    auto reduce = [](float* p) {
        for (int d = 16; d; d /= 2)
            for (int j = 0; j < d; ++j) p[j] += p[j + d];
        return p[0];
    };
    for (int w = 0; w < 8; ++w) partial[w] = reduce(lanes + 32 * w);
    return reduce(partial);
}

inline void record(int before, int after, bool saved) {
    dispatches.fetch_add(1, std::memory_order_relaxed);
    if (saved) launches_saved.fetch_add(1, std::memory_order_relaxed);
    ctas_before.fetch_add(before, std::memory_order_relaxed);
    ctas_after.fetch_add(after, std::memory_order_relaxed);
}

// Binary32 to binary16, nearest even. Quiet NaNs and retain the high payload.
constexpr uint16_t half_bits(float x) {
    const auto u = std::bit_cast<uint32_t>(x);
    const unsigned sign = (u >> 16) & 0x8000;
    const unsigned e = (u >> 23) & 255;
    const unsigned f = u & 0x7fffff;
    if (e == 255 && f) return sign | 0x7e00 | (f >> 13);
    if (e > 142) return sign | 0x7c00;
    if (e < 102) return sign;
    const unsigned shift = e < 113 ? 126 - e : 13;
    const unsigned mant = e < 113 ? f | 0x800000 : f;
    const unsigned base = e < 113 ? 0 : (e - 112) << 10;
    const unsigned bias = (1u << (shift - 1)) - 1 + ((mant >> shift) & 1);
    return sign | (base + ((mant + bias) >> shift));
}
} // namespace hf::nemochonk::w138d
