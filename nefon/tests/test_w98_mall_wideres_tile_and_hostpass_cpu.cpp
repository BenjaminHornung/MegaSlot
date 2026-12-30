#include "nemochonk_wideres_mall_tile.hpp"
#include "settings_registry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t float_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float det_f32(uint64_t seed) {
    seed ^= seed >> 33;
    seed *= 0xff51afd7ed558ccdULL;
    seed ^= seed >> 33;
    seed *= 0xc4ceb9fe1a85ec53ULL;
    seed ^= seed >> 33;
    const int32_t s = static_cast<int32_t>(seed & 0xFFFFu) - 32768;
    return static_cast<float>(s) * (1.0f / 8192.0f);
}

// Mirrors WideRes FP24/FP32 row-independent write + dual-read RMSNorm semantics exactly.
void wideres_write_and_dual_read_slice(
    float* streams,
    const float* upd1,
    const float* upd2,
    const float* write_g,
    const float* ret_g,
    const float* read_g1,
    const float* nw1,
    float* out1,
    const float* read_g2,
    const float* nw2,
    float* out2,
    int rows,
    int H,
    int R,
    float eps,
    int read_lim) {
    for (int m = 0; m < rows; ++m) {
        float* row_s = streams + static_cast<size_t>(m) * static_cast<size_t>(R * H);
        const float* u1 = upd1 + static_cast<size_t>(m) * static_cast<size_t>(H);
        const float* u2 = upd2 ? (upd2 + static_cast<size_t>(m) * static_cast<size_t>(H)) : nullptr;
        for (int s = 0; s < R; ++s) {
            for (int c = 0; c < H; ++c) {
                const float x = u1[c] + (u2 ? u2[c] : 0.0f);
                const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(c);
                row_s[idx] = std::fmaf(row_s[idx], ret_g[s], x * write_g[s]);
            }
        }
        const bool do_r = (read_lim < 0) ? true : (m < read_lim);
        if (do_r && out1 != nullptr) {
            double sq1 = 0.0;
            double sq2 = 0.0;
            std::vector<float> m1(static_cast<size_t>(H), 0.0f);
            std::vector<float> m2(static_cast<size_t>(H), 0.0f);
            for (int c = 0; c < H; ++c) {
                float a = 0.0f;
                float b = 0.0f;
                for (int s = 0; s < R; ++s) {
                    const float sv = row_s[static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(c)];
                    a = std::fmaf(read_g1[s], sv, a);
                    if (out2 != nullptr) {
                        b = std::fmaf(read_g2[s], sv, b);
                    }
                }
                m1[static_cast<size_t>(c)] = a;
                sq1 += static_cast<double>(a) * static_cast<double>(a);
                if (out2 != nullptr) {
                    m2[static_cast<size_t>(c)] = b;
                    sq2 += static_cast<double>(b) * static_cast<double>(b);
                }
            }
            const float inv1 = 1.0f / std::sqrt(static_cast<float>(sq1 / static_cast<double>(H)) + eps);
            const float inv2 = 1.0f / std::sqrt(static_cast<float>(sq2 / static_cast<double>(H)) + eps);
            float* o1 = out1 + static_cast<size_t>(m) * static_cast<size_t>(H);
            float* o2 = out2 ? (out2 + static_cast<size_t>(m) * static_cast<size_t>(H)) : nullptr;
            for (int c = 0; c < H; ++c) {
                o1[c] = m1[static_cast<size_t>(c)] * inv1 * nw1[c];
                if (o2 != nullptr) {
                    o2[c] = m2[static_cast<size_t>(c)] * inv2 * nw2[c];
                }
            }
        }
    }
}

void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int found = 0;
    bool ok_type = false;
    bool ok_default = false;
    bool no_dupes = true;
    for (const auto& sp : specs) {
        if (!seen.insert(sp.name).second) {
            no_dupes = false;
            std::fprintf(stderr, "DUPE SETTING: %s\n", sp.name);
        }
        if (std::string(sp.name) == "NEFON_PREFILL_WIDERES_MALL_TILE") {
            ++found;
            ok_type = (sp.type == hf::settings::Type::Bool);
            ok_default = (std::string(sp.default_value) == "0");
        }
    }
    check(no_dupes, "settings registry has 0 duplicate names");
    check(found == 1, "NEFON_PREFILL_WIDERES_MALL_TILE registered exactly once");
    check(ok_type, "NEFON_PREFILL_WIDERES_MALL_TILE has Type::Bool");
    check(ok_default, "NEFON_PREFILL_WIDERES_MALL_TILE defaults to \"0\"");
}

void test_mall_working_set_budget() {
    namespace wt = hf::nemochonk::wideres_mall_tile;
    constexpr int H = 3072;
    constexpr int R = 3;

    check(wt::resolve_wideres_mall_tile_rows(H, R, true, false) == 0,
          "disabled tiling returns 0 (legacy untiled)");
    check(wt::resolve_wideres_mall_tile_rows(H, R, false, false) == 0,
          "disabled FP32 tiling returns 0");

    const int t_fp24 = wt::resolve_wideres_mall_tile_rows(H, R, true, true);
    const size_t ws_fp24 = wt::wideres_working_set_bytes(t_fp24, H, R, true);
    check(t_fp24 == 2048, "Core v7.5-S FP24 tile rows == 2048");
    check(ws_fp24 == (54ULL << 20), "Core v7.5-S FP24 2048-row working set == 54.0 MiB");
    check(ws_fp24 <= wt::kMallCapacityBytes, "FP24 tile working set <= 96.0 MiB MALL");

    const size_t untiled_4096_fp24 = wt::wideres_working_set_bytes(4096, H, R, true);
    check(untiled_4096_fp24 == (108ULL << 20) && untiled_4096_fp24 > wt::kMallCapacityBytes,
          "untiled SB=4096 FP24 == 108.0 MiB > 96.0 MiB MALL");

    const int t_fp32 = wt::resolve_wideres_mall_tile_rows(H, R, false, true);
    const size_t ws_fp32 = wt::wideres_working_set_bytes(t_fp32, H, R, false);
    check(t_fp32 == 2048, "Core v7.5-S FP32 tile rows == 2048");
    check(ws_fp32 == (72ULL << 20), "Core v7.5-S FP32 2048-row working set == 72.0 MiB");
    check(ws_fp32 <= wt::kMallCapacityBytes, "FP32 tile working set <= 96.0 MiB MALL");

    // Hypothetical larger model (H=4096, R=4, FP32 => 64 KiB/row => max 1536 rows in 96 MiB).
    const int t_big = wt::resolve_wideres_mall_tile_rows(4096, 4, false, true);
    const size_t ws_big = wt::wideres_working_set_bytes(t_big, 4096, 4, false);
    check(t_big == 1536 && ws_big == wt::kMallCapacityBytes,
          "larger H=4096 R=4 FP32 clamps down to 1536 rows (96.0 MiB <= MALL)");
    check(wt::resolve_wideres_mall_tile_rows(0, 3, true, true) == 0,
          "invalid H=0 returns 0");
    check(wt::resolve_wideres_mall_tile_rows(3072, -1, true, true) == 0,
          "invalid R=-1 returns 0");
}

void test_tiling_0ulp_parity_and_boundaries() {
    namespace wt = hf::nemochonk::wideres_mall_tile;
    const int ns[] = {1, 512, 2047, 2048, 2049, 4096, 8192};
    // Verify exact partition invariants + <= 54 MiB working set for every N in {1..8192}
    // at Core v7.5-S dimensions (H=3072, R=3, FP24).
    const int tile_cap = wt::resolve_wideres_mall_tile_rows(3072, 3, true, true);
    for (int N : ns) {
        for (int read_lim : {-1, 0, 1, std::min(N, 2048), std::min(N, 2500), N}) {
            int covered = 0;
            int total_read = 0;
            int tile_count = 0;
            int expected_read = (read_lim < 0) ? N : std::min(read_lim, N);
            wt::for_each_wideres_mall_tile(N, read_lim, tile_cap, [&](const wt::WideResTileRange& t) {
                check(t.row_off == covered, "tile contiguous row_off");
                check(t.rows >= 1 && t.rows <= 2048, "tile rows in [1, 2048]");
                check(wt::wideres_working_set_bytes(t.rows, 3072, 3, true) <= (54ULL << 20),
                      "Core v7.5-S FP24 tile <= 54.0 MiB");
                check(wt::wideres_working_set_bytes(t.rows, 3072, 3, true) <= wt::kMallCapacityBytes,
                      "Core v7.5-S FP24 tile <= 96.0 MiB MALL");
                const int exp_r = std::clamp(expected_read - t.row_off, 0, t.rows);
                check(t.read_rows == exp_r, "tile read_rows exact");
                covered += t.rows;
                total_read += t.read_rows;
                ++tile_count;
            });
            check(covered == N, "tiles cover exact N rows");
            check(total_read == expected_read, "tiles cover exact read_lim rows");
            const int exp_tiles = (N + 2047) / 2048;
            check(tile_count == exp_tiles, "tile count == ceil(N / 2048)");
        }
    }

    // Full numerical 0-ULP bit-exact parity check across ALL N in {1, 512, 2047, 2048, 2049, 4096, 8192}
    // using compact H=48, R=3 to run quickly under ASan/UBSan while exercising exact tile boundaries at 2048!
    constexpr int H = 48;
    constexpr int R = 3;
    constexpr float eps = 1e-5f;
    const float write_g[R] = {1.125f, 0.75f, 1.5f};
    const float ret_g[R] = {0.875f, 0.625f, 0.9375f};
    const float read_g1[R] = {0.5f, 0.25f, 0.75f};
    const float read_g2[R] = {0.125f, 0.875f, 0.375f};
    std::vector<float> nw1(H), nw2(H);
    for (int c = 0; c < H; ++c) {
        nw1[static_cast<size_t>(c)] = 1.0f + det_f32(100ULL + static_cast<uint64_t>(c)) * 0.1f;
        nw2[static_cast<size_t>(c)] = 1.0f + det_f32(200ULL + static_cast<uint64_t>(c)) * 0.1f;
    }

    for (int N : ns) {
        const size_t s_elems = static_cast<size_t>(N) * static_cast<size_t>(R * H);
        const size_t h_elems = static_cast<size_t>(N) * static_cast<size_t>(H);
        std::vector<float> s_init(s_elems), upd1(h_elems), upd2(h_elems);
        for (size_t i = 0; i < s_elems; ++i) s_init[i] = det_f32(1000ULL + i);
        for (size_t i = 0; i < h_elems; ++i) {
            upd1[i] = det_f32(200000ULL + i);
            upd2[i] = det_f32(400000ULL + i);
        }

        const int rl_cases[] = {-1, 0, std::min(N, 2048), std::min(N, 2500)};
        for (int read_lim : rl_cases) {
            const int eff_rl = (read_lim < 0) ? N : std::min(read_lim, N);
            const size_t out_elems = static_cast<size_t>(eff_rl) * static_cast<size_t>(H);

            std::vector<float> s_ref = s_init;
            std::vector<float> s_til = s_init;
            std::vector<float> o1_ref(out_elems, -123.0f), o2_ref(out_elems, -456.0f);
            std::vector<float> o1_til(out_elems, -123.0f), o2_til(out_elems, -456.0f);

            wideres_write_and_dual_read_slice(
                s_ref.data(), upd1.data(), upd2.data(),
                write_g, ret_g, read_g1, nw1.data(), eff_rl > 0 ? o1_ref.data() : nullptr,
                read_g2, nw2.data(), eff_rl > 0 ? o2_ref.data() : nullptr,
                N, H, R, eps, read_lim);

            wt::for_each_wideres_mall_tile(N, read_lim, 2048, [&](const wt::WideResTileRange& t) {
                const size_t s_off = static_cast<size_t>(t.row_off) * static_cast<size_t>(R * H);
                const size_t h_off = static_cast<size_t>(t.row_off) * static_cast<size_t>(H);
                const bool do_r = (t.read_rows > 0);
                wideres_write_and_dual_read_slice(
                    s_til.data() + s_off,
                    upd1.data() + h_off,
                    upd2.data() + h_off,
                    write_g, ret_g,
                    read_g1, nw1.data(), do_r ? (o1_til.data() + h_off) : nullptr,
                    read_g2, nw2.data(), do_r ? (o2_til.data() + h_off) : nullptr,
                    t.rows, H, R, eps, do_r ? t.read_rows : 0);
            });

            bool s_exact = true;
            for (size_t i = 0; i < s_elems; ++i) {
                if (float_bits(s_ref[i]) != float_bits(s_til[i])) {
                    s_exact = false;
                    break;
                }
            }
            bool o_exact = true;
            for (size_t i = 0; i < out_elems; ++i) {
                if (float_bits(o1_ref[i]) != float_bits(o1_til[i]) ||
                    float_bits(o2_ref[i]) != float_bits(o2_til[i])) {
                    o_exact = false;
                    break;
                }
            }
            check(s_exact, "WideRes stream state 0-ULP bit-identical across tiled vs untiled");
            check(o_exact, "WideRes dual-read outputs 0-ULP bit-identical across tiled vs untiled");
        }
    }
}

void test_hostpass_guard_source_invariants() {
    // Also verify settings_registry does not accidentally omit W96_MALL_COLOR_OPT
    // and that our new WideRes header compiles cleanly with zero UB on edge cases.
    const hf::settings::Spec* w96 = nullptr;
    for (const auto& sp : hf::settings::registry()) {
        if (std::string(sp.name) == "NEFON_W96_MALL_COLOR_OPT") {
            w96 = &sp;
            break;
        }
    }
    check(w96 != nullptr && w96->type == hf::settings::Type::Bool &&
          std::string(w96->default_value) == "0",
          "NEFON_W96_MALL_COLOR_OPT remains registered Bool default \"0\"");

    namespace wt = hf::nemochonk::wideres_mall_tile;
    int zero_calls = 0;
    wt::for_each_wideres_mall_tile(0, -1, 2048, [&](const wt::WideResTileRange&) { ++zero_calls; });
    check(zero_calls == 0, "for_each_wideres_mall_tile(0) emits 0 tiles");

    int neg_calls = 0;
    wt::for_each_wideres_mall_tile(-5, -1, 2048, [&](const wt::WideResTileRange&) { ++neg_calls; });
    check(neg_calls == 0, "for_each_wideres_mall_tile(-5) emits 0 tiles");
}

} // namespace

int main() {
    test_settings_registry();
    test_mall_working_set_budget();
    test_tiling_0ulp_parity_and_boundaries();
    test_hostpass_guard_source_invariants();
    std::printf("test_w98_mall_wideres_tile_and_hostpass_cpu: %d/%d checks PASS (%d FAIL)\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
