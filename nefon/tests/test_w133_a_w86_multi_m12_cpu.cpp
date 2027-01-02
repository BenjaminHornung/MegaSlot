// Wave-133-A: CPU-only ASan/UBSan gate for the wide W86 multi-output optimizer.
// The reduction tests use the same FP16 dot2 chain and chunk-4 order as the
// production kernel; no GPU or :4481 traffic is required.
#include "exl3_dot2_m16_bounds.hpp"
#include "settings_registry.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string_view>
#include <vector>

namespace {

std::uint64_t g_checks = 0;
std::uint64_t g_fails = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fails;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            std::abort();                                                       \
        }                                                                       \
    } while (0)

// Portable IEEE-754 binary16 helpers, identical to test_w86_exl3_multi_cpu.cpp.
float f16_to_f32(std::uint16_t h) {
    std::uint32_t s = static_cast<std::uint32_t>(h >> 15) << 31;
    std::uint32_t e = (h >> 10) & 0x1Fu;
    std::uint32_t m = h & 0x3FFu;
    std::uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float dot2_f16_acc(std::uint32_t a, std::uint32_t b, float c) {
    const float a0 = f16_to_f32(static_cast<std::uint16_t>(a & 0xFFFFu));
    const float a1 = f16_to_f32(static_cast<std::uint16_t>(a >> 16));
    const float b0 = f16_to_f32(static_cast<std::uint16_t>(b & 0xFFFFu));
    const float b1 = f16_to_f32(static_cast<std::uint16_t>(b >> 16));
    return std::fmaf(a0, b0, std::fmaf(a1, b1, c));
}

struct Row {
    std::uint32_t b0;
    std::uint32_t b1;
};
struct U4 {
    std::uint32_t x, y, z, w;
};

// Baseline W64-CliffB reduction: load a chunk of four rows, then accumulate
// rows in ascending order.  The W86 path below uses the same chunk-4 schedule.
void baseline_chunk4(int cap, const std::vector<Row>& rows,
                     std::uint32_t a0, std::uint32_t a1,
                     std::uint32_t a2, std::uint32_t a3,
                     float* rd0, float* rd2) {
    for (int r = 0; r < cap; r += 4) {
        std::array<std::uint32_t, 4> b0{};
        std::array<std::uint32_t, 4> b1{};
        for (int i = 0; i < 4; ++i) {
            b0[i] = rows[r + i].b0;
            b1[i] = rows[r + i].b1;
        }
        for (int i = 0; i < 4; ++i) {
            rd0[r + i] = dot2_f16_acc(a0, b0[i], dot2_f16_acc(a2, b1[i], rd0[r + i]));
            rd2[r + i] = dot2_f16_acc(a1, b0[i], dot2_f16_acc(a3, b1[i], rd2[r + i]));
        }
    }
}

// Wide W86 reduction: two row-pair uint4 loads per chunk, followed by the
// baseline ascending row order.  This is the production mapping in
// moe_trellis_verify_multi.cu (wide_w86_offset / W86_STRIDE_U32).
void w86_chunk4(int cap, const std::vector<Row>& rows,
                std::uint32_t a0, std::uint32_t a1,
                std::uint32_t a2, std::uint32_t a3,
                float* rd0, float* rd2) {
    for (int r = 0; r < cap; r += 4) {
        const U4 v01{rows[r].b0, rows[r].b1, rows[r + 1].b0, rows[r + 1].b1};
        const U4 v23{rows[r + 2].b0, rows[r + 2].b1, rows[r + 3].b0, rows[r + 3].b1};
        const std::uint32_t b0[4] = {v01.x, v01.z, v23.x, v23.z};
        const std::uint32_t b1[4] = {v01.y, v01.w, v23.y, v23.w};
        for (int i = 0; i < 4; ++i) {
            rd0[r + i] = dot2_f16_acc(a0, b0[i], dot2_f16_acc(a2, b1[i], rd0[r + i]));
            rd2[r + i] = dot2_f16_acc(a1, b0[i], dot2_f16_acc(a3, b1[i], rd2[r + i]));
        }
    }
}

void test_reduction_parity() {
    std::mt19937 rng(0x133A);
    for (int cap : {8, 12, 16}) {
        for (int iter = 0; iter < 128; ++iter) {
            std::vector<Row> rows(cap);
            for (auto& row : rows) {
                row.b0 = rng();
                row.b1 = rng();
            }
            const std::uint32_t a0 = rng(), a1 = rng(), a2 = rng(), a3 = rng();
            std::array<float, 16> base0{}, base2{}, wide0{}, wide2{};
            baseline_chunk4(cap, rows, a0, a1, a2, a3, base0.data(), base2.data());
            w86_chunk4(cap, rows, a0, a1, a2, a3, wide0.data(), wide2.data());
            for (int r = 0; r < cap; ++r) {
                CHECK(std::bit_cast<std::uint32_t>(base0[r]) == std::bit_cast<std::uint32_t>(wide0[r]), "W86 d0 differs from baseline chunk-4 reduction");
                CHECK(std::bit_cast<std::uint32_t>(base2[r]) == std::bit_cast<std::uint32_t>(wide2[r]), "W86 d2 differs from baseline chunk-4 reduction");
            }
        }
    }
    std::printf("[PASS] wide W86 chunk-4 reduction is bit-exact for MCAP=8/12/16\n");
}

constexpr int swiz_m(int m) { return m == 3 ? 4 : (m == 5 ? 6 : m); }
constexpr std::size_t w86_bytes(int m, int slice_k) {
    return static_cast<std::size_t>(slice_k >> 4) *
           static_cast<std::size_t>(4 * swiz_m(m) * 2 + 4) * sizeof(std::uint32_t);
}

void test_lds_budget() {
    static_assert(hf::exl3_dot2_m16::kWideSplitKDynamicBytes == 32256u,
                  "wide W86 dynamic LDS gate must be 32,256 B");
    for (int cap : {8, 12, 16}) {
        CHECK(w86_bytes(cap, 512) <= 32256u, "MCAP wide W86 exceeds LDS at slice_K=512");
    }
    CHECK(w86_bytes(8, 1024) <= 32256u, "MCAP=8 W86 exceeds LDS at slice_K=1024");
    CHECK(w86_bytes(12, 1024) <= 32256u, "MCAP=12 W86 exceeds LDS at slice_K=1024");
    // MCAP=16 is admitted only when the actual slice fits; 1024 is the
    // first 128-K multiple that exceeds the 32,256 B dynamic gate.
    CHECK(w86_bytes(16, 1024) > 32256u, "MCAP=16 LDS gate must reject slice_K=1024");
    std::printf("[PASS] wide W86 LDS gate: 32,256 B; MCAP=8/12 fit at 1024, MCAP=16 at 512\n");
}

void test_dispatch_and_registry() {
    for (int m = 1; m <= 16; ++m) {
        for (int mode = 0; mode <= 2; ++mode) {
            CHECK(hf::exl3_dot2_m16::wide_w86_mcap(m, mode, false) == 0,
                  "flag OFF must select legacy dispatch");
            const int cap = hf::exl3_dot2_m16::wide_w86_mcap(m, mode, true);
            if (mode <= 0 || m < 7) {
                CHECK(cap == 0, "wide W86 must be disabled outside M=7..16");
            } else {
                const int expected = m <= 8 ? 8 : (m <= 12 ? 12 : 16);
                CHECK(cap == expected, "wide W86 MCAP selection mismatch");
            }
        }
    }
    for (int m = 17; m <= 32; ++m) {
        CHECK(hf::exl3_dot2_m16::wide_w86_mcap(m, 1, true) == 0,
              "wide W86 must fail closed above M=16");
    }

    std::set<std::string_view> names;
    bool found = false;
    for (const auto& s : hf::settings::registry()) {
        CHECK(names.insert(s.name).second, "duplicate setting name");
        if (std::string_view(s.name) == std::string_view("NEFON_EXL3_MULTI_W86_OPT_M12")) {
            found = true;
            CHECK(std::string_view(s.default_value) == std::string_view("0"), "new W86 flag must default to 0");
        }
    }
    CHECK(found, "NEFON_EXL3_MULTI_W86_OPT_M12 is not registered");
    std::printf("[PASS] flag OFF == legacy; flag ON selects MCAP=8/12/16 for M=7..16; registry unique/default 0\n");
}

} // namespace

int main() {
    test_dispatch_and_registry();
    test_reduction_parity();
    test_lds_budget();
    std::printf("=== W133-A W86 multi-M12 CPU suite: %llu checks, %llu failures ===\n",
                static_cast<unsigned long long>(g_checks),
                static_cast<unsigned long long>(g_fails));
    return g_fails == 0 ? 0 : 1;
}
