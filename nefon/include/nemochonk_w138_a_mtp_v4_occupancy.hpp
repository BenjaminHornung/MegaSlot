#pragma once
#include "env_compat.hpp"
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::w138a {
inline constexpr char key[] = "NEFON_B4_MTP_V4_OCCUPANCY_FUSE";
inline bool enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool on = [] {
        const char* s = hf::env::get(key);
        return s && std::strcmp(s, "1") == 0;
    }();
    return on;
#else
    return false;
#endif
}

inline constexpr bool draft(bool on, int batch, int k, int rows, int width) {
    return on && batch == 4 && k == 2 && rows == 4 && width == 3072;
}
inline constexpr bool micro(bool on, const int32_t* offsets, int rows,
                            bool replay, bool stop, bool direct) {
    return on && offsets && offsets[3] >= 3 && offsets[3] < rows && offsets[4] == 0 &&
           rows >= 9 && rows <= 12 && replay && !stop && direct;
}
inline bool direct_small_n() {
    static const bool direct = [] {
        const char* s = hf::env::get("NEFON_BF16_DIRECT_SMALL_N");
        return !s || !*s || !std::strchr("0nNfF", *s);
    }();
    return direct;
}

// Host submissions including capture. Graph replays do not re-enter the launcher.
inline std::atomic<uint64_t> dispatches{}, launches_saved{}, ctas_before{}, ctas_after{};
inline void record(int saved, int before, int after) {
    dispatches.fetch_add(1, std::memory_order_relaxed);
    launches_saved.fetch_add(saved, std::memory_order_relaxed);
    ctas_before.fetch_add(before, std::memory_order_relaxed);
    ctas_after.fetch_add(after, std::memory_order_relaxed);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr size_t embedding_index(int token, int vocab, int column) {
    return size_t(token >= 0 && token < vocab ? token : 0) * 3072 + column;
}

inline float unpack(uint16_t h, bool bf16) {
    if (bf16) return std::bit_cast<float>(uint32_t(h) << 16);
    const unsigned e = (h >> 10) & 31, f = h & 1023;
    const unsigned sign = unsigned(h & 0x8000) << 16;
    if (!e) return std::copysign(std::ldexp(float(f), -24), std::bit_cast<float>(sign));
    return std::bit_cast<float>(sign | ((e == 31 ? 255u : e + 112) << 23) | (f << 13));
}

// Float4 RMS tree. Only lane zero of each down-shuffle reduction survives.
inline float inverse_rms(const float* row, float eps) {
    float sums[256]{}, partial[32]{};
    for (int t = 0; t < 256; ++t)
        for (int i = 4*t; i < 3072; i += 1024)
            for (int j = 3; j >= 0; --j)
                sums[t] = std::fma(row[i+j], row[i+j], sums[t]);
    auto reduce = [](float* x) {
        for (int d = 16; d; d /= 2)
            for (int i = 0; i < d; ++i) x[i] += x[i+d];
        return x[0];
    };
    for (int w = 0; w < 8; ++w) partial[w] = reduce(sums + 32*w);
    return 1.0f / std::sqrt(reduce(partial) / 3072.0f + eps);
}
} // namespace hf::nemochonk::w138a
