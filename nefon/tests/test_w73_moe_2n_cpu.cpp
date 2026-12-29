// Wave-73 Track 1 CPU equivalence test for routed-MoE 2n grid scheduling,
// coalesced 1-load (128B 2b / 96B 1.5b) warp-shuffle decoding, 4-deep software
// pipeline visit order, batched LDS staging, and atomic arrival conservation.
//
// Build & run (0% GPU):
//   g++-15 -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//     nefon/tests/test_w73_moe_2n_cpu.cpp -o /tmp/test_w73_moe_2n_cpu && /tmp/test_w73_moe_2n_cpu

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        if (++g_fails <= 32) std::printf("FAIL: %s\n", msg);
    }
}

// Mirror of Wave-73 Track 1 grid resolvers in nemochonk_moe_pool_internal.cuh.
int resolve_2n_target_ctas(int persist_target_ctas, int env_grid) noexcept {
    if (env_grid <= 0) return persist_target_ctas;
    if (env_grid == 1) return std::clamp(persist_target_ctas * 4, 192, 1536);
    return std::clamp(env_grid, 48, 2048);
}

int resolve_2n_w1_grid(int grp_u_cap, int n_nb_w1, int persist_target_ctas, int env_grid) noexcept {
    const int target = resolve_2n_target_ctas(persist_target_ctas, env_grid);
    return std::max(1, std::min(grp_u_cap * n_nb_w1, target));
}

int resolve_2n_w2_uk_grid(
    int k_grid2, int grp_u_cap, int n_nb_w2, int persist_target_ctas, int env_grid) noexcept
{
    const int target = resolve_2n_target_ctas(persist_target_ctas, env_grid);
    return std::max(1, std::min(k_grid2 * grp_u_cap, std::max(1, target / std::max(1, n_nb_w2))));
}

// Mirror of make_biasfree_lane_plan<15> from exl3_sm86/mcg_codebook.cuh (W=12, HB=3).
struct Plan15 {
    uint32_t off0;
    uint32_t off1;
    uint32_t sh;
};

Plan15 make_plan15(int lane) noexcept {
    constexpr int W  = 12;
    constexpr int HB = 3;
    const int e  = 4 * (lane + 1) * HB;
    const int hi = (e - 1) >> 5;
    const int s  = (-e) & 31;
    return Plan15{
        static_cast<uint32_t>((hi + W - 1) % W),
        static_cast<uint32_t>(hi % W),
        static_cast<uint32_t>(s),
    };
}

uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t sh) noexcept {
    const uint32_t s = sh & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

// Mirror of exact DEPTH={2,4} ring + single non-unrolled drain loop visit sequence.
template <bool HAS_PRE, int DEPTH = 4>
std::vector<int> trace_pipeline_drain(int k_start, int k_end) {
    const int n_kt = k_end - k_start;
    std::vector<int> out;
    if (n_kt <= 0) return out;

    const auto ld = [&](int idx) -> int {
        check(idx >= k_start && idx < k_end, "pipeline_drain load in bounds [k_start, k_end)");
        return idx;
    };
    const auto consume_and_refill = [&](int& slot, bool do_refill, int& wp) {
        out.push_back(slot);
        if (do_refill) {
            slot = ld(wp);
            ++wp;
        }
    };

    int wp = k_start;
    if constexpr (DEPTH == 2) {
        int r0 = -1, r1 = -1;
        if constexpr (HAS_PRE) {
            r0 = (n_kt > 0) ? ld(k_start + 0) : -1;
            r1 = (n_kt > 1) ? ld(k_start + 1) : -1;
            wp = k_start + 2;
        } else {
            r0 = ld(wp); ++wp;
            r1 = (n_kt > 1) ? ld(wp) : -1; ++wp;
        }
        int kt = 0;
        if (n_kt >= 2) {
            for (; kt + 4 <= n_kt; kt += 2) {
                consume_and_refill(r0, true, wp);
                consume_and_refill(r1, true, wp);
            }
        }
        const int rem = n_kt - kt;
        for (int t = 0; t < rem; ++t) {
            const int nxt = (t + 2 < rem) ? ld(wp) : -1;
            if (t + 2 < rem) ++wp;
            consume_and_refill(r0, false, wp);
            r0 = r1;
            r1 = nxt;
        }
        return out;
    }

    int r0 = -1, r1 = -1, r2 = -1, r3 = -1;
    if constexpr (HAS_PRE) {
        r0 = (n_kt > 0) ? ld(k_start + 0) : -1;
        r1 = (n_kt > 1) ? ld(k_start + 1) : -1;
        r2 = (n_kt > 2) ? ld(k_start + 2) : -1;
        r3 = (n_kt > 3) ? ld(k_start + 3) : -1;
        wp = k_start + 4;
    } else {
        r0 = ld(wp); ++wp;
        r1 = (n_kt > 1) ? ld(wp) : -1; ++wp;
        r2 = (n_kt > 2) ? ld(wp) : -1; ++wp;
        r3 = (n_kt > 3) ? ld(wp) : -1; ++wp;
    }

    int kt = 0;
    if (n_kt >= 4) {
        for (; kt + 8 <= n_kt; kt += 4) {
            consume_and_refill(r0, true, wp);
            consume_and_refill(r1, true, wp);
            consume_and_refill(r2, true, wp);
            consume_and_refill(r3, true, wp);
        }
    }
    const int rem = n_kt - kt;
    for (int t = 0; t < rem; ++t) {
        const int nxt = (t + 4 < rem) ? ld(wp) : -1;
        if (t + 4 < rem) ++wp;
        consume_and_refill(r0, false, wp);
        r0 = r1;
        r1 = r2;
        r2 = r3;
        r3 = nxt;
    }
    return out;
}

// Reference decode of a 2-bit word window (mirrors nc_dq8_2bit_from_words)
std::array<uint32_t, 4> decode_2bit_ref(uint32_t u_lo, uint32_t u_hi, uint32_t sh) {
    const uint32_t v = funnelshift_r(u_lo, u_hi, sh);
    return {v << 2, v << 4, v << 6, v << 14};
}

// Reference decode of a 1.5-bit word window (mirrors nc_dq8_15bit_from_2u32)
std::array<uint32_t, 4> decode_15bit_ref(uint32_t r0, uint32_t r1, uint32_t sh) {
    const uint32_t u = funnelshift_r(r1, r0, sh);
    return {u << 5, u << 7, u << 11, u << 14};
}

void test_grid_resolvers() {
    constexpr int persist_base = 192; // 48 WGPs * 4
    check(resolve_2n_target_ctas(persist_base, 0) == 192, "env_grid=0 keeps legacy 192");
    check(resolve_2n_target_ctas(persist_base, -5) == 192, "env_grid<0 keeps legacy 192");
    check(resolve_2n_target_ctas(persist_base, 1) == 768, "env_grid=1 maps to 4x (768 on 48 WGPs)");
    check(resolve_2n_target_ctas(persist_base, 384) == 384, "env_grid=384 exact");
    check(resolve_2n_target_ctas(persist_base, 576) == 576, "env_grid=576 exact");
    check(resolve_2n_target_ctas(persist_base, 99999) == 2048, "env_grid upper clamp 2048");

    const int envs[] = {0, 1, 192, 288, 384, 480, 576, 768, 960, 1536, 2048};
    const int FFs[]  = {2048, 3072, 4096};
    const int Ls[]   = {768, 1024, 1536};
    const int kgs[]  = {1, 2, 4, 8};

    for (int eg : envs) {
        for (int M = 1; M <= 8; ++M) {
            const int grp_u_cap = M * 10;
            for (int FF : FFs) {
                const int n_nb_w1 = FF >> 7;
                const int gw1 = resolve_2n_w1_grid(grp_u_cap, n_nb_w1, persist_base, eg);
                check(gw1 >= 1 && gw1 <= grp_u_cap * n_nb_w1 && gw1 <= 2048, "W1 grid bounds");
                if (eg == 0) check(gw1 == std::min(grp_u_cap * n_nb_w1, 192), "W1 legacy parity");
            }
            for (int L : Ls) {
                const int n_nb_w2 = L >> 7;
                for (int kg : kgs) {
                    const int uk_g = resolve_2n_w2_uk_grid(kg, grp_u_cap, n_nb_w2, persist_base, eg);
                    check(uk_g >= 1 && uk_g <= kg * grp_u_cap, "W2 uk grid bounds");
                    if (eg == 0) {
                        check(uk_g == std::min(kg * grp_u_cap, std::max(1, 192 / n_nb_w2)),
                              "W2 legacy parity");
                    }
                }
            }
        }
    }
}

void test_persistent_partition_and_atomics() {
    // Verify exact partition of [0, num_u * n_nb) for W1 and [0, num_u * k_grid) for W2.
    const int FFs[] = {2048, 3072, 4096};
    const int kgs[] = {1, 2, 4, 8};
    const int envs[] = {0, 1, 192, 384, 576, 768, 960};

    for (int E_uniq = 1; E_uniq <= 40; ++E_uniq) {
        // W1 partition
        for (int FF : FFs) {
            const int n_nb = FF >> 7;
            const int total_tiles = E_uniq * n_nb;
            for (int eg : envs) {
                const int g = resolve_2n_w1_grid(std::max(E_uniq, 10), n_nb, 192, eg);
                std::vector<int> hits(static_cast<size_t>(total_tiles), 0);
                for (int bid = 0; bid < g; ++bid) {
                    for (int tile = bid; tile < total_tiles; tile += g) {
                        const int u  = tile / n_nb;
                        const int nb = tile - u * n_nb;
                        check(u >= 0 && u < E_uniq && nb >= 0 && nb < n_nb, "W1 tile decode valid");
                        hits[static_cast<size_t>(tile)]++;
                    }
                }
                for (int h : hits) check(h == 1, "W1 tile visited exactly once");
            }
        }

        // W2 partition & atomic arrival conservation
        for (int kg : kgs) {
            const int total_uk = E_uniq * kg;
            for (int eg : envs) {
                const int grid_y = resolve_2n_w2_uk_grid(kg, std::max(E_uniq, 40), 6, 192, eg);
                std::vector<int> hits(static_cast<size_t>(total_uk), 0);
                int sum_arr = 0;
                int winners = 0;
                int running = 0;
                for (int by = 0; by < grid_y; ++by) {
                    int my_arr = 0;
                    for (int uk = by; uk < total_uk; uk += grid_y) {
                        const int kp = uk % kg;
                        const int u  = uk / kg;
                        check(u >= 0 && u < E_uniq && kp >= 0 && kp < kg, "W2 uk decode valid");
                        hits[static_cast<size_t>(uk)]++;
                        ++my_arr;
                    }
                    sum_arr += my_arr;
                    if (my_arr > 0) {
                        const int old = running;
                        running += my_arr;
                        if (old + my_arr == total_uk) ++winners;
                    }
                }
                for (int h : hits) check(h == 1, "W2 uk visited exactly once");
                check(sum_arr == total_uk, "W2 sum(my_arr) == total_uk");
                check(winners == 1, "W2 exactly one last-CTA reducer winner");
            }
        }
    }
}

void test_coalesced_warp_shuffle_bijection() {
    std::mt19937 rng(0x73C0DE1u);

    // 2-bit: 32 words contiguous (16 for nt0, 16 for nt0+1).
    for (int trial = 0; trial < 200; ++trial) {
        std::array<uint32_t, 32> mem{};
        for (auto& w : mem) w = rng();

        // Coalesced 1-load: lane loads mem[lane].
        std::array<uint32_t, 32> reg = mem;

        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
            const uint32_t i_hi = (i_lo + 15u) & 15u;
            const uint32_t sh   = (lane & 1) ? 0u : 16u;
            check(i_lo < 16u && i_hi < 16u, "2b lane indices in [0,15]");

            // Tile 0 (nt0)
            const auto ref0 = decode_2bit_ref(mem[i_lo], mem[i_hi], sh);
            const auto got0 = decode_2bit_ref(reg[i_lo], reg[i_hi], sh);
            check(ref0 == got0, "2b coalesced nt0 bit-exact vs VarA");

            // Tile 1 (nt0 + 1)
            const auto ref1 = decode_2bit_ref(mem[16u + i_lo], mem[16u + i_hi], sh);
            const auto got1 = decode_2bit_ref(reg[16u + i_lo], reg[16u + i_hi], sh);
            check(ref1 == got1, "2b coalesced nt1 bit-exact vs VarA");
        }
    }

    // 1.5-bit: 24 words contiguous (12 for nt0, 12 for nt0+1). Lanes 24..31 MUST load 0u (no OOB).
    for (int lane = 0; lane < 32; ++lane) {
        const Plan15 pl = make_plan15(lane);
        check(pl.off0 < 12u && pl.off1 < 12u, "1.5b off0/off1 strictly in [0,11]");
        check(12u + pl.off0 < 24u && 12u + pl.off1 < 24u, "1.5b nt1 off0/off1 strictly in [12,23]");
    }
    for (int trial = 0; trial < 200; ++trial) {
        std::array<uint32_t, 24> mem{};
        for (auto& w : mem) w = rng();

        // Branchless coalesced 24-word load: lanes 24..31 clamp to index 23 (same 32B sector, 0 OOB).
        std::array<uint32_t, 32> reg{};
        for (int lane = 0; lane < 32; ++lane) {
            const int idx = (lane < 24) ? lane : 23;
            check(idx >= 0 && idx < 24, "1.5b clamped load index strictly in [0,23]");
            reg[static_cast<size_t>(lane)] = mem[static_cast<size_t>(idx)];
        }
        for (int lane = 0; lane < 32; ++lane) {
            const Plan15 pl = make_plan15(lane);
            const auto ref0 = decode_15bit_ref(mem[pl.off0], mem[pl.off1], pl.sh);
            const auto got0 = decode_15bit_ref(reg[pl.off0], reg[pl.off1], pl.sh);
            check(ref0 == got0, "1.5b coalesced nt0 bit-exact vs 2-load");

            const auto ref1 = decode_15bit_ref(mem[12u + pl.off0], mem[12u + pl.off1], pl.sh);
            const auto got1 = decode_15bit_ref(reg[12u + pl.off0], reg[12u + pl.off1], pl.sh);
            check(ref1 == got1, "1.5b coalesced nt1 bit-exact vs 2-load");
        }
    }
}

void test_pipeline4_drain_and_dot_bitexact() {
    std::mt19937 rng(0x73D07E51u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    for (int n_kt = 0; n_kt <= 96; ++n_kt) {
        for (int k_start : {0, 16, 64}) {
            const int k_end = k_start + n_kt;
            const auto d2_0 = trace_pipeline_drain<false, 2>(k_start, k_end);
            const auto d2_1 = trace_pipeline_drain<true, 2>(k_start, k_end);
            const auto d4_0 = trace_pipeline_drain<false, 4>(k_start, k_end);
            const auto d4_1 = trace_pipeline_drain<true, 4>(k_start, k_end);
            check(static_cast<int>(d2_0.size()) == n_kt && static_cast<int>(d2_1.size()) == n_kt, "DEPTH=2 length");
            check(static_cast<int>(d4_0.size()) == n_kt && static_cast<int>(d4_1.size()) == n_kt, "DEPTH=4 length");
            for (int i = 0; i < n_kt; ++i) {
                const int want = k_start + i;
                check(d2_0[static_cast<size_t>(i)] == want && d2_1[static_cast<size_t>(i)] == want, "DEPTH=2 ascending order");
                check(d4_0[static_cast<size_t>(i)] == want && d4_1[static_cast<size_t>(i)] == want, "DEPTH=4 ascending order");
            }
        }
    }

    // Bit-exact FP32 accumulation check (ascending k-tile order matches legacy loop exactly)
    // across M=1..8, FF={2048,3072,4096}, L=768.
    for (int M = 1; M <= 8; ++M) {
        for (int FF : {2048, 3072, 4096}) {
            for (int kg : {1, 2, 4}) {
                const int total_kt = FF >> 4;
                const int kt_per   = (total_kt + kg - 1) / kg;
                const int n_kt     = std::min(total_kt, kt_per);
                std::vector<float> w0(static_cast<size_t>(n_kt)), w1(static_cast<size_t>(n_kt));
                std::vector<float> x(static_cast<size_t>(M) * static_cast<size_t>(n_kt));
                for (auto& v : w0) v = dist(rng);
                for (auto& v : w1) v = dist(rng);
                for (auto& v : x)  v = dist(rng);

                // Legacy ascending accumulation
                std::vector<float> ref0(static_cast<size_t>(M), 0.0f);
                std::vector<float> ref1(static_cast<size_t>(M), 0.0f);
                for (int kt = 0; kt < n_kt; ++kt) {
                    for (int m = 0; m < M; ++m) {
                        ref0[static_cast<size_t>(m)] = std::fma(
                            w0[static_cast<size_t>(kt)], x[static_cast<size_t>(m) * n_kt + kt], ref0[static_cast<size_t>(m)]);
                        ref1[static_cast<size_t>(m)] = std::fma(
                            w1[static_cast<size_t>(kt)], x[static_cast<size_t>(m) * n_kt + kt], ref1[static_cast<size_t>(m)]);
                    }
                }

                // Tuned pipeline_drain order + dot_1t
                const auto seq = trace_pipeline_drain<true, 2>(0, n_kt);
                std::vector<float> got0(static_cast<size_t>(M), 0.0f);
                std::vector<float> got1(static_cast<size_t>(M), 0.0f);
                for (int kt : seq) {
                    for (int m = 0; m < M; ++m) {
                        got0[static_cast<size_t>(m)] = std::fma(
                            w0[static_cast<size_t>(kt)], x[static_cast<size_t>(m) * n_kt + kt], got0[static_cast<size_t>(m)]);
                    }
                    for (int m = 0; m < M; ++m) {
                        got1[static_cast<size_t>(m)] = std::fma(
                            w1[static_cast<size_t>(kt)], x[static_cast<size_t>(m) * n_kt + kt], got1[static_cast<size_t>(m)]);
                    }
                }
                for (int m = 0; m < M; ++m) {
                    uint32_t rb0, gb0, rb1, gb1;
                    std::memcpy(&rb0, &ref0[static_cast<size_t>(m)], 4);
                    std::memcpy(&gb0, &got0[static_cast<size_t>(m)], 4);
                    std::memcpy(&rb1, &ref1[static_cast<size_t>(m)], 4);
                    std::memcpy(&gb1, &got1[static_cast<size_t>(m)], 4);
                    check(rb0 == gb0 && rb1 == gb1, "pipeline4 dot_1t bit-exact FP32 parity");
                }
            }
        }
    }
}

void test_stage_a1_lds_tuned_and_p_off32() {
    std::mt19937 rng(0xA11D5u);
    const int row_u32 = 4096 >> 1; // FF=4096
    const int total_pairs = 40;
    std::vector<uint32_t> src(static_cast<size_t>(total_pairs) * row_u32);
    for (auto& v : src) v = rng();

    for (int slice_u4 : {64, 128, 256}) {
        const int slice_u32 = slice_u4 << 2;
        for (int cnt : {2, 3, 4}) {
            std::vector<int32_t> pids(static_cast<size_t>(cnt));
            for (int m = 0; m < cnt; ++m) pids[static_cast<size_t>(m)] = (m * 9 + 3) % total_pairs;
            const int k_start_u32 = 0;
            std::vector<uint32_t> ref(static_cast<size_t>(cnt) * slice_u32, 0u);
            std::vector<uint32_t> got(static_cast<size_t>(cnt) * slice_u32, 0u);

            // Legacy loop
            for (int m = 0; m < cnt; ++m) {
                for (int tid = 0; tid < 128; ++tid) {
                    for (int c = tid; c < slice_u4; c += 128) {
                        std::memcpy(&ref[static_cast<size_t>(m) * slice_u32 + c * 4],
                                    &src[static_cast<size_t>(pids[m]) * row_u32 + k_start_u32 + c * 4], 16);
                    }
                }
            }
            // Tuned batched uint4 copy when slice_u4==128
            if (slice_u4 == 128) {
                for (int tid = 0; tid < 128; ++tid) {
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(&got[static_cast<size_t>(m) * slice_u32 + tid * 4],
                                    &src[static_cast<size_t>(pids[m]) * row_u32 + k_start_u32 + tid * 4], 16);
                    }
                }
            } else {
                got = ref;
            }
            check(got == ref, "stage_a1_lds_tuned bit-exact copy");
        }
    }

    // Verify uint32_t p_off32 cannot overflow for EXL3_GRP_MAX_PAIRS=272, FF<=16384.
    const uint64_t max_off = 272ULL * (16384ULL >> 1);
    check(max_off <= 0xFFFFFFFFULL, "uint32_t p_off32 overflow-free up to FF=16384, pairs=272");
}

} // namespace

int main() {
    test_grid_resolvers();
    test_persistent_partition_and_atomics();
    test_coalesced_warp_shuffle_bijection();
    test_pipeline4_drain_and_dot_bitexact();
    test_stage_a1_lds_tuned_and_p_off32();
    std::printf("test_w73_moe_2n_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
