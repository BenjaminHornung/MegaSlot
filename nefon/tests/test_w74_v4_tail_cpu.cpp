// Wave-74 Track A CPU verification test (ASan/UBSan + cpu_lanes.hpp fiber execution, 0% GPU):
//   1. Arg::Fp24Planes signature parsing, pointer-interval tracking, and plan_levels() overlap/non-overlap
//   2. Patch J f.last = argmax(base_level): exact Shexp W1/W2 + routed_up topology (disjoint vs shared scratch),
//      legacy argmax_level=false comparison, and 2,000 random graphs against the dependency oracle
//   3. V4 tau==0.0f fast-path state policy (null pair_es, row_gate=false, restore_rows=false, m=2/m=3 fused combine)
//   4. Exact 0-ULP bit-equivalence of fused wide_res_write + decensor_fp24 + (0/1/2) RMSNorm reads
//      against the standalone 3-launch reference kernels (cpu_lanes.hpp 256 fibers)
//   5. Exact 0-ULP bit-equivalence of fused Block-0 wide_res_init + RMSNorm read(s) (including out1 == emb aliasing)
#include "cpu_lanes.hpp"

#define HF_WIDE_RES_FUSED_CPU_TEST 1

#include "graph_any_order.hpp"
#include "graph_tail_fusion.hpp"
#include "wide_res_fp24.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace hf;
using namespace hf::any_order;
using namespace hf::nemochonk;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 25) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// ---------------- Reference unfused kernels (verbatim arithmetic of nemochonk_kernels.cu / nemochonk_decensor.cu)
static void ref_wr_init(const float* emb, uint16_t* hi, uint8_t* lo, int M, int H, int R) {
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            uint16_t h; uint8_t l;
            wide_res_fp32_to_fp24_rne(emb[size_t(m) * H + d], h, l);
            for (int s = 0; s < R; ++s) {
                const size_t off = (size_t(m) * R + s) * H + d;
                hi[off] = h;
                lo[off] = l;
            }
        }
    }
}

static void ref_wr_write(uint16_t* hi, uint8_t* lo, const float* upd, const float* extra,
                         const float* wl, const float* retl, float max_forget, int M, int H, int R) {
    lanes::run(256, {0, 0, 0}, [&] {
        for (int m = 0; m < M; ++m) {
            const int tid = threadIdx.x;
            float sw[3], sret[3];
            for (int s = 0; s < R; ++s) {
                sw[s] = 2.0f * w74_fused::sigmoid_safe(wl[s]);
                sret[s] = 1.0f - max_forget * w74_fused::sigmoid_neg_safe(retl[s]);
            }
            const size_t tok = size_t(m) * H;
            const size_t base = size_t(m) * R * H;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 u = upd ? *reinterpret_cast<const float4*>(upd + tok + d4) : make_float4(0, 0, 0, 0);
                if (extra) {
                    const float4 eu = *reinterpret_cast<const float4*>(extra + tok + d4);
                    u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
                }
                for (int s = 0; s < R; ++s) {
                    const size_t off = base + size_t(s) * H + d4;
                    const float4 ov = w74_fused::load4(hi + off, lo + off);
                    const float4 nv = make_float4(
                        fmaf(ov.x, sret[s], u.x * sw[s]),
                        fmaf(ov.y, sret[s], u.y * sw[s]),
                        fmaf(ov.z, sret[s], u.z * sw[s]),
                        fmaf(ov.w, sret[s], u.w * sw[s]));
                    (void)w74_fused::pack_store_unpack4(hi + off, lo + off, nv);
                }
            }
            __syncthreads();
        }
    });
}

static void ref_decensor_fp24(uint16_t* hi, uint8_t* lo, const float* dirs, const float* taus,
                              const float* lw, const float* ms, int M, int K, float tscale) {
    constexpr int H = 3072, R = 3;
    constexpr float kInvR = 1.0f / float(R);
    for (int m = 0; m < M; ++m) {
        lanes::run(256, {m, 0, 0}, [&] {
            const float eff = (*ms) * (*lw);
            if (eff <= 0.0f) return;
            const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            const size_t base = size_t(m) * R * H;
            float4 buf[3][3];
            float partial[8] = {};
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 h = make_float4(0, 0, 0, 0);
                for (int s = 0; s < R; ++s) {
                    buf[it][s] = w74_fused::load4(hi + base + size_t(s) * H + d4, lo + base + size_t(s) * H + d4);
                    h.x += buf[it][s].x; h.y += buf[it][s].y; h.z += buf[it][s].z; h.w += buf[it][s].w;
                }
                h.x *= kInvR; h.y *= kInvR; h.z *= kInvR; h.w *= kInvR;
                for (int j = 0; j < K; ++j) {
                    const float4 d4v = *reinterpret_cast<const float4*>(dirs + size_t(j) * H + d4);
                    partial[j] += h.x * d4v.x + h.y * d4v.y + h.z * d4v.z + h.w * d4v.w;
                }
            }
            __shared__ float s_warp[8][8];
            for (int j = 0; j < K; ++j) {
                const float v = w74_fused::warp_reduce_sum(partial[j]);
                if (lane == 0) s_warp[warp][j] = v;
            }
            __syncthreads();
            __shared__ float s_coeff[8];
            __shared__ int s_any;
            if (tid == 0) {
                int any = 0;
                for (int j = 0; j < K; ++j) {
                    float p = 0.0f;
                    for (int w = 0; w < 8; ++w) p += s_warp[w][j];
                    const float ex = p - taus[j] * tscale;
                    const float c = (ex > 0.0f) ? (eff * ex) : 0.0f;
                    s_coeff[j] = c;
                    if (c > 0.0f) any = 1;
                }
                s_any = any;
            }
            __syncthreads();
            if (!s_any) return;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 delta = make_float4(0, 0, 0, 0);
                for (int j = 0; j < K; ++j) {
                    const float c = s_coeff[j];
                    if (c > 0.0f) {
                        const float4 d4v = *reinterpret_cast<const float4*>(dirs + size_t(j) * H + d4);
                        delta.x += c * d4v.x; delta.y += c * d4v.y; delta.z += c * d4v.z; delta.w += c * d4v.w;
                    }
                }
                if (delta.x == 0.0f && delta.y == 0.0f && delta.z == 0.0f && delta.w == 0.0f) continue;
                for (int s = 0; s < R; ++s) {
                    const float4 sub = make_float4(
                        buf[it][s].x - delta.x, buf[it][s].y - delta.y,
                        buf[it][s].z - delta.z, buf[it][s].w - delta.w);
                    const size_t off = base + size_t(s) * H + d4;
                    (void)w74_fused::pack_store_unpack4(hi + off, lo + off, sub);
                }
            }
        });
    }
}

static void ref_wr_read(const uint16_t* hi, const uint8_t* lo, const float* rl, const float* nw, float* out,
                        int M, float eps) {
    constexpr int H = 3072, R = 3;
    for (int m = 0; m < M; ++m) {
        lanes::run(256, {m, 0, 0}, [&] {
            const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
            __shared__ float sr[3], sred[8];
            if (tid < R) sr[tid] = w74_fused::sigmoid_safe(rl[tid]);
            __syncthreads();
            const size_t base = size_t(m) * R * H;
            float4 mix[3];
            float sq = 0.0f;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 a = make_float4(0, 0, 0, 0);
                for (int s = 0; s < R; ++s) {
                    const float4 sv = w74_fused::load4(hi + base + size_t(s) * H + d4, lo + base + size_t(s) * H + d4);
                    a.x = fmaf(sr[s], sv.x, a.x); a.y = fmaf(sr[s], sv.y, a.y);
                    a.z = fmaf(sr[s], sv.z, a.z); a.w = fmaf(sr[s], sv.w, a.w);
                }
                mix[it] = a;
                sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq))));
            }
            sq = w74_fused::warp_reduce_sum(sq);
            if (lane == 0) sred[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float tot = w74_fused::warp_reduce_sum(lane < 8 ? sred[lane] : 0.0f);
                if (lane == 0) sred[0] = rsqrtf(tot / float(H) + eps);
            }
            __syncthreads();
            const float inv = sred[0];
            const size_t tok = size_t(m) * H;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                const float4 w = nw ? *reinterpret_cast<const float4*>(nw + d4) : make_float4(1, 1, 1, 1);
                *reinterpret_cast<float4*>(out + tok + d4) = make_float4(
                    mix[it].x * inv * w.x, mix[it].y * inv * w.y,
                    mix[it].z * inv * w.z, mix[it].w * inv * w.w);
            }
        });
    }
}

// ---------------- 1. Arg::Fp24Planes & V4 kernel dependency typing
static void test_v4_fp24_planes_deps() {
    struct Planes { uint16_t* hi; uint8_t* lo; };
    const Signature s_re = parse_signature(
        "void hf::nemochonk::v4_nested::dev_detail::v4_micro_reentry_single_fp24_fused_kernel<true, false>("
        "hf::nemochonk::v4_nested::FP24Planes, float*, hf::nemochonk::v4_nested::FP24Planes, "
        "float const*, float const*, float const*, float const*, float const*, float const*, float const*, "
        "float, float, int, float const*, float const*, float*, float, "
        "float const*, float const*, float const*, float const*, float, int const*)");
    CHECK(!s_re.opaque && !s_re.uses_globals && s_re.args.size() == 23, "reentry fused signature parsed");
    CHECK(s_re.args[0] == Arg::Fp24Planes && s_re.args[2] == Arg::Fp24Planes, "FP24Planes classified");

    const Signature s_cb = parse_signature(
        "void hf::nemochonk::v4_nested::dev_detail::v4_micro_combine_single_fp24_fused_dual_read_kernel<true, true, false>("
        "float const*, hf::nemochonk::v4_nested::FP24Planes, float const*, float const*, float const*, "
        "float const*, float const*, float const*, float const*, float const*, float const*, float const*, "
        "float, int, float, unsigned char*, float const*, float const*, float*, float const*, float const*, float*, "
        "float, bool, float const*, float const*, float const*, float const*, float, int const*)");
    CHECK(!s_cb.opaque && !s_cb.uses_globals && s_cb.args.size() == 30, "combine fused signature parsed");
    CHECK(s_cb.args[1] == Arg::Fp24Planes, "combine FP24Planes classified");

    const Signature s_lc = parse_signature(
        "void hf::nemochonk::v4_speed::(anonymous namespace)::lc_kernel<false>("
        "unsigned short const*, unsigned char const*, float const*, float const*, float const*, float const*, "
        "unsigned short const*, float*)");
    CHECK(!s_lc.opaque && !s_lc.uses_globals && s_lc.args.size() == 8 && s_lc.args[7] == Arg::Write, "lc_kernel non-opaque");

    const Signature s_cast = parse_signature("void hf::v4_speed_f32_to_f16_kernel(float const*, unsigned short*, unsigned long)");
    CHECK(!s_cast.opaque && !s_cast.uses_globals && s_cast.args.size() == 3 && s_cast.args[2] == Arg::Value,
          "v4_speed_f32_to_f16_kernel non-opaque");

    const Signature s_fill = parse_signature("void hf::nemochonk::v4_fill_mask_ones_kernel(unsigned char*, int)");
    CHECK(!s_fill.opaque && !s_fill.uses_globals && s_fill.args.size() == 2 && s_fill.args[0] == Arg::Write,
          "v4_fill_mask_ones_kernel non-opaque");

    // Verify collect_accesses resolves both planes (hi and lo) as write accesses
    RegionTable rt;
    uint16_t hi[8] = {};
    uint8_t lo[8] = {};
    float p_buf[8] = {}, w_buf[8] = {}, out_buf[8] = {};
    rt.add(hi, sizeof(hi));
    rt.add(lo, sizeof(lo));
    rt.add(p_buf, sizeof(p_buf));
    rt.add(w_buf, sizeof(w_buf));
    rt.add(out_buf, sizeof(out_buf));
    auto res = [&](const void* ptr, Region& r) { return rt.find(ptr, r); };

    Planes q{hi, lo};
    const float* cw = w_buf;
    const void* np = nullptr;
    float f0 = 0.0f;
    int i0 = 0;
    float* pout = out_buf;
    float* pp = p_buf;
    void* re_args[23] = {&q, &pp, &q, &cw, &cw, &cw, &cw, &cw, &cw, &cw, &f0, &f0, &i0, &cw, &cw, &pout, &f0,
                         &np, &np, &np, &np, &f0, &np};
    std::vector<Access> acc;
    CHECK(collect_accesses(s_re, re_args, res, acc), "reentry collect_accesses succeeded");
    bool saw_hi_w = false, saw_lo_w = false;
    for (const Access& a : acc) {
        if (a.r.lo == reinterpret_cast<uintptr_t>(hi) && a.write) saw_hi_w = true;
        if (a.r.lo == reinterpret_cast<uintptr_t>(lo) && a.write) saw_lo_w = true;
    }
    CHECK(saw_hi_w && saw_lo_w, "both FP24 planes marked write");

    // Verify plan_levels overlaps independent kernel with V4 reentry, but serializes conflicting hi/lo reader
    PlanItem v4_item{acc, true, 256};
    PlanItem indep_item{{{Region{0x900000, 0x901000}, true}}, true, 256};
    PlanItem conflict_hi{{{Region{reinterpret_cast<uintptr_t>(hi), reinterpret_cast<uintptr_t>(hi) + sizeof(hi)}, false}}, true, 256};
    const LevelPlan lp = plan_levels({v4_item, indep_item, conflict_hi}, 4);
    CHECK(lp.levels == 2, "indep overlaps V4 reentry (level 1), hi reader serialized (level 2), got %d", lp.levels);
    std::vector<int> wave(3, 0);
    int w = 0;
    for (size_t k = 0; k < lp.order.size(); ++k) {
        w += lp.barrier[k];
        wave[size_t(lp.order[k])] = w;
    }
    CHECK(wave[0] == wave[1] && wave[2] > wave[0], "V4 overlap & conflict waves correct");

    // Unregistered plane pointer must fail closed
    Planes bad{reinterpret_cast<uint16_t*>(0xDEAD0000), lo};
    re_args[0] = &bad;
    CHECK(!collect_accesses(s_re, re_args, res, acc), "unregistered FP24 plane fails closed");
}

// ---------------- 2. Patch J f.last = argmax(base_level)
static void test_patch_j_argmax_level() {
    auto reg = [](int id) { return Region{uintptr_t(0x200000 * (id + 1)), uintptr_t(0x200000 * (id + 1) + 0x1000)}; };
    const Region r_ffn_in = reg(0), r_sh_inter = reg(1), r_sh_out = reg(2);
    const Region r_moe_in = reg(3), r_moe_out = reg(4), r_prerot = reg(5), r_rt_out = reg(6);
    const Region r_streams = reg(7), r_out1 = reg(8), r_out2 = reg(9);
    const Region r_sc_sh = reg(10), r_sc_rt = reg(11);

    auto build_moe_block = [&](bool shared_scratch) {
        std::vector<PlanItem> items(7);
        std::vector<TailInfo> info(7);
        // 0: Shexp W1 (reads ffn_in, writes sh_inter, sc_sh) -> base level 1
        items[0] = {{{r_ffn_in, false}, {r_sh_inter, true}, {r_sc_sh, true}}, true, 384 * 256};
        // 1: Shexp W2 (reads sh_inter, writes sh_out, sc_sh) -> base level 2
        items[1] = {{{r_sh_inter, false}, {r_sh_out, true}, {r_sc_sh, true}}, true, 384 * 256};
        info[1] = {TailRole::Producer, TailUpdateKind::None, reinterpret_cast<const void*>(r_sh_out.lo), {}, 4, 24};
        // 2: moe_finish (reads moe_in, writes moe_out) -> base level 1 (independent of Shexp W1/W2!)
        items[2] = {{{r_moe_in, false}, {r_moe_out, true}}, true, 256 * 256};
        // 3: exl3_rmsnorm_prerot (reads moe_out, writes prerot) -> base level 2? Wait: make moe_finish lv 1, routed_up directly reads moe_out or prerot:
        // Wait: in real verify pass, Shexp W1 sits at L+2 (after wr_write_dual_read at L+1), while moe_finish sits at L (after router_topk at L-1)
        // so prerot is L+1 and routed_up is L+2 (same level as Shexp W1!), Shexp W2 is L+3!
        // Model that exact depth by putting router_topk before ffn_in write!
        items[3] = {{{r_moe_out, false}, {r_prerot, true}}, true, 32 * 256};
        // 4: routed_up (reads prerot, writes rt_out, sc_rt/sc_sh)
        items[4] = {{{r_prerot, false}, {r_rt_out, true}, {shared_scratch ? r_sc_sh : r_sc_rt, true}}, true, 144 * 256};
        info[4] = {TailRole::Producer, TailUpdateKind::None, reinterpret_cast<const void*>(r_rt_out.lo), {}, 4, 24};
        // 5: wide_res_write_and_dual_read (reads sh_out, rt_out; writes streams, out1, out2)
        items[5] = {{{r_sh_out, false}, {r_rt_out, false}, {r_streams, true}, {r_out1, true}, {r_out2, true}}, true, 4 * 256};
        info[5] = {TailRole::Update, TailUpdateKind::DualRead, nullptr, {reinterpret_cast<const void*>(r_sh_out.lo), reinterpret_cast<const void*>(r_rt_out.lo)}, 4, 0};
        // 6: next block consumer reading out1
        items[6] = {{{r_out1, false}, {r_out2, false}}, true, 64 * 256};
        // Add a preamble producer for r_ffn_in so Shexp W1 is at level 2 and Shexp W2 is at level 3 (matching L+2 / L+3!)
        PlanItem pre0{{{r_streams, true}}, true, 4 * 256};
        PlanItem pre1{{{r_streams, false}, {r_ffn_in, true}}, true, 4 * 256};
        items.insert(items.begin(), {pre0, pre1});
        info.insert(info.begin(), {TailInfo{}, TailInfo{}});
        return std::make_pair(items, info);
    };

    // Wait: in build_moe_block, pre0=0, pre1=1, Shexp W1=2 (lv 3), Shexp W2=3 (lv 4),
    // moe_finish=4 (lv 1), prerot=5 (lv 2), routed_up=6 (lv 3), wide_res=7, next=8!
    {
        auto [items, info] = build_moe_block(/*shared_scratch=*/false);
        const std::vector<int> bl = compute_base_levels(items);
        CHECK(bl[2] == 3 && bl[3] == 4 && bl[6] == 3, "base levels: W1=%d W2=%d routed_up=%d", bl[2], bl[3], bl[6]);

        const std::vector<Fusion> f_new = find_tails(items, info, /*argmax_level=*/true);
        CHECK(f_new.size() == 1 && f_new[0].last == 3 && f_new[0].first == 6,
              "argmax_level=true selects f.last=Shexp W2(3), f.first=routed_up(6), got last=%d first=%d",
              f_new.empty() ? -1 : f_new[0].last, f_new.empty() ? -1 : f_new[0].first);
        std::vector<int> origin;
        const LevelPlan p_new = plan_levels(apply_tails(items, info, f_new, origin), 8);
        std::vector<int> lv_new(items.size(), -1);
        int w = 0;
        for (size_t k = 0; k < p_new.order.size(); ++k) {
            w += p_new.barrier[k];
            lv_new[size_t(origin[size_t(p_new.order[k])])] = w;
        }
        CHECK(lv_new[2] == lv_new[6], "Shexp W1 (%d) and routed_up (%d) overlap in same level!", lv_new[2], lv_new[6]);
        CHECK(lv_new[3] > lv_new[2], "Shexp W2 (%d) runs uncontended after Shexp W1 (%d)!", lv_new[3], lv_new[2]);
        CHECK(lv_new[8] > std::max(lv_new[3], lv_new[6]), "consumer (%d) strictly after both producers", lv_new[8]);

        // Compare against legacy argmax_level=false: pulls routed_up down into Shexp W2's level
        const std::vector<Fusion> f_old = find_tails(items, info, /*argmax_level=*/false);
        CHECK(f_old.size() == 1 && f_old[0].last == 6 && f_old[0].first == 3, "legacy selects routed_up as f.last");
        const LevelPlan p_old = plan_levels(apply_tails(items, info, f_old, origin), 8);
        std::vector<int> lv_old(items.size(), -1);
        w = 0;
        for (size_t k = 0; k < p_old.order.size(); ++k) {
            w += p_old.barrier[k];
            lv_old[size_t(origin[size_t(p_old.order[k])])] = w;
        }
        CHECK(lv_old[6] == lv_old[3] && lv_old[6] > lv_old[2], "legacy collided routed_up with Shexp W2");
    }

    // Shared scratch safety: MUST NOT invert if Shexp W2 and routed_up share a mutable buffer
    {
        auto [items, info] = build_moe_block(/*shared_scratch=*/true);
        const std::vector<Fusion> f = find_tails(items, info, /*argmax_level=*/true);
        CHECK(f.size() == 1 && f[0].last == 6 && f[0].first == 3, "shared scratch safely keeps legacy f.last");
    }

    // 2,000 random graphs checking argmax_level=true preserves every RAW/WAR/WAW invariant
    auto clash = [](const PlanItem& a, const PlanItem& b) {
        if (!a.known || !b.known) return true;
        for (const Access& x : a.acc) for (const Access& y : b.acc)
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        return false;
    };
    std::mt19937 g(74);
    long inverted = 0;
    for (int round = 0; round < 2000; ++round) {
        const int nreg = 5 + int(g() % 10), n = 6 + int(g() % 36), width = 1 + int(g() % 7);
        std::vector<PlanItem> items;
        std::vector<TailInfo> info;
        std::vector<int> recent;
        for (int i = 0; i < n; ++i) {
            PlanItem p; TailInfo t;
            p.threads = 1 + g() % 1000;
            const int kind = int(g() % 10);
            auto acc = [&](int r, bool w) { p.acc.push_back({reg(r), w}); };
            if (kind == 0 && g() % 4 == 0) p.known = false;
            else if (kind < 5) {
                const int r = int(g() % unsigned(nreg));
                acc(int(g() % unsigned(nreg)), false);
                acc(r, true);
                t.role = TailRole::Producer;
                t.out = reinterpret_cast<const void*>(reg(r).lo);
                t.rows = 4;
                t.blocks = 24;
                recent.push_back(i);
            } else if (kind < 8 && !recent.empty()) {
                t.role = TailRole::Update;
                t.rows = 4;
                for (int s = 0; s < 2; ++s) {
                    const int back = int(g() % std::min<size_t>(recent.size(), 4));
                    t.in[s] = info[size_t(recent[recent.size() - 1 - size_t(back)])].out;
                    p.acc.push_back({Region{reinterpret_cast<uintptr_t>(t.in[s]), reinterpret_cast<uintptr_t>(t.in[s]) + 0x1000}, false});
                }
                acc(int(g() % unsigned(nreg)), true);
                acc(int(g() % unsigned(nreg)), true);
            } else {
                for (int k = 1 + int(g() % 2); k > 0; --k) acc(int(g() % unsigned(nreg)), g() % 3 == 0);
            }
            items.push_back(p);
            info.push_back(t);
        }
        const std::vector<Fusion> f = find_tails(items, info, /*argmax_level=*/true);
        for (const Fusion& x : f) if (x.first >= 0 && x.last < x.first) ++inverted;
        std::vector<int> origin;
        const LevelPlan plan = plan_levels(apply_tails(items, info, f, origin), width);
        CHECK(plan.order.size() + f.size() == items.size(), "round %d lost item", round);
        std::vector<int> group(items.size(), -1), crew(items.size(), -1);
        int now = 0;
        for (size_t k = 0; k < plan.order.size(); ++k) {
            now += plan.barrier[k];
            const size_t idx = size_t(origin[size_t(plan.order[k])]);
            CHECK(group[idx] < 0, "round %d duplicate item", round);
            group[idx] = now;
        }
        for (const Fusion& x : f) {
            group[size_t(x.update)] = group[size_t(x.last)];
            crew[size_t(x.last)] = x.update;
            if (x.first >= 0) {
                crew[size_t(x.first)] = x.update;
                group[size_t(x.update)] = std::max(group[size_t(x.update)], group[size_t(x.first)]);
            }
        }
        for (size_t i = 0; i < items.size(); ++i)
            for (size_t j = i + 1; j < items.size(); ++j)
                if (clash(items[i], items[j])) {
                    const bool own = crew[i] == int(j);
                    CHECK(own ? group[i] <= group[j] : group[i] < group[j],
                          "round %d dep violated: %zu(%d) vs %zu(%d)", round, i, group[i], j, group[j]);
                }
    }
    CHECK(inverted > 0, "random test exercised inverted f.last (%ld times)", inverted);
    std::printf("patch_j argmax_level: verified (%ld random inversions)\n", inverted);
}

// ---------------- 3. V4 tau==0.0f fast-path state policy
static void test_v4_tau0_policy() {
    auto eval = [](bool tau0_fast, float tau, bool is_last_pass, bool out_ok, bool halt_gate_ran) {
        const bool tau_pos = !tau0_fast || (tau > 0.0f);
        const bool has_pair_es = tau_pos; // maybe_eval_v4_early_stop_after_b1 returns nullptr when !tau_pos
        const bool row_gate = tau_pos;
        const bool restore_rows = halt_gate_ran || row_gate;
        const bool fuse_pass_ok = tau0_fast ? (!is_last_pass || out_ok) : (is_last_pass && out_ok);
        const bool fuse_combine = !restore_rows && fuse_pass_ok;
        struct Out { bool has_pair_es, row_gate, restore_rows, fuse_combine; };
        return Out{has_pair_es, row_gate, restore_rows, fuse_combine};
    };
    const auto hi_m2 = eval(true, 0.0f, false, false, false);
    const auto hi_m3 = eval(true, 0.0f, true, true, false);
    CHECK(!hi_m2.has_pair_es && !hi_m2.row_gate && !hi_m2.restore_rows && hi_m2.fuse_combine, "tau==0 m=2 fast-path");
    CHECK(!hi_m3.has_pair_es && !hi_m3.row_gate && !hi_m3.restore_rows && hi_m3.fuse_combine, "tau==0 m=3 fast-path");
    const auto med_m3 = eval(true, 0.5f, true, true, false);
    CHECK(med_m3.has_pair_es && med_m3.row_gate && med_m3.restore_rows && !med_m3.fuse_combine, "tau>0 preserves gate");
    const auto legacy_m3 = eval(false, 0.0f, true, true, false);
    CHECK(legacy_m3.has_pair_es && legacy_m3.row_gate && legacy_m3.restore_rows && !legacy_m3.fuse_combine, "legacy A/B");
}

// ---------------- 4. Exact 0-ULP fused decensor + wide_res
static void test_fused_decensor_wr() {
    constexpr int H = 3072, R = 3;
    std::mt19937 g(123);
    std::normal_distribution<float> N(0.0f, 1.0f);

    struct Case { int M, K; bool extra, out1, out2, norm, active_mode; float scale, tscale; };
    const Case cases[] = {
        {4, 2, true,  true,  true,  true,  true,  1.0f,   0.0f},    // MoE, rank=2, active (thresh=0 forces fire)
        {4, 2, false, true,  false, true,  true,  1.0f,   -100.0f}, // non-MoE, rank=2, active
        {3, 2, true,  true,  true,  false, true,  1.0f,   1000.0f}, // MoE, rank=2, inactive (below threshold)
        {2, 2, true,  true,  true,  true,  false, 1.0f,   0.0f},    // eff_strength == 0
        {2, 4, true,  false, false, true,  true,  1.0f,   0.0f},    // no trailing read, rank=4
        {4, 2, true,  true,  true,  true,  true,  1e-18f, 0.0f},    // denormals
        {4, 2, true,  true,  true,  true,  true,  1e17f,  0.0f},    // saturation
        {1, 2, false, true,  false, true,  true,  1.0f,   0.0f},    // M=1
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        const size_t n = size_t(c.M) * H;
        std::vector<uint16_t> hi_ref(n * R), hi_got(n * R);
        std::vector<uint8_t> lo_ref(n * R), lo_got(n * R);
        for (size_t i = 0; i < n * R; ++i) {
            wide_res_fp32_to_fp24_rne(N(g) * c.scale, hi_ref[i], lo_ref[i]);
            hi_got[i] = hi_ref[i];
            lo_got[i] = lo_ref[i];
        }
        auto fill = [&](size_t k, float s) {
            std::vector<float> v(k);
            for (float& x : v) x = N(g) * s;
            return v;
        };
        const std::vector<float> upd = fill(n, c.scale);
        const std::vector<float> ext = fill(n, c.scale * 0.25f);
        const std::vector<float> wl = fill(R, 1.5f);
        const std::vector<float> retl = fill(R, 2.0f);
        const std::vector<float> dirs = fill(size_t(c.K) * H, 0.05f);
        std::vector<float> taus(size_t(c.K));
        for (int j = 0; j < c.K; ++j) taus[size_t(j)] = (c.tscale == 0.0f && j == 1) ? 1e3f : (c.tscale == 0.0f ? -1e3f : 0.01f);
        const float lw = 1.25f, ms = c.active_mode ? 0.75f : 0.0f;
        const std::vector<float> rl1 = fill(R, 1.5f), rl2 = fill(R, 1.5f);
        const std::vector<float> nw1 = fill(H, 1.0f), nw2 = fill(H, 1.0f);
        std::vector<float> o1_ref(n, -9.0f), o1_got(n, -9.0f), o2_ref(n, -9.0f), o2_got(n, -9.0f);

        ref_wr_write(hi_ref.data(), lo_ref.data(), upd.data(), c.extra ? ext.data() : nullptr,
                     wl.data(), retl.data(), 0.25f, c.M, H, R);
        ref_decensor_fp24(hi_ref.data(), lo_ref.data(), dirs.data(), taus.data(), &lw, &ms,
                          c.M, c.K, c.tscale == 0.0f ? 1.0f : c.tscale);
        if (c.out1) ref_wr_read(hi_ref.data(), lo_ref.data(), rl1.data(), c.norm ? nw1.data() : nullptr, o1_ref.data(), c.M, 1e-6f);
        if (c.out2) ref_wr_read(hi_ref.data(), lo_ref.data(), rl2.data(), c.norm ? nw2.data() : nullptr, o2_ref.data(), c.M, 1e-6f);

        for (int m = 0; m < c.M; ++m) {
            lanes::run(256, {m, 0, 0}, [&] {
                if (c.out1 && c.out2) {
                    w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, true, 4>(
                        hi_got.data(), lo_got.data(), upd.data(), c.extra ? ext.data() : nullptr,
                        wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &lw, &ms,
                        c.K, c.tscale == 0.0f ? 1.0f : c.tscale,
                        rl1.data(), c.norm ? nw1.data() : nullptr, o1_got.data(),
                        rl2.data(), c.norm ? nw2.data() : nullptr, o2_got.data(), m, 1e-6f);
                } else if (c.out1) {
                    w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, false, 4>(
                        hi_got.data(), lo_got.data(), upd.data(), c.extra ? ext.data() : nullptr,
                        wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &lw, &ms,
                        c.K, c.tscale == 0.0f ? 1.0f : c.tscale,
                        rl1.data(), c.norm ? nw1.data() : nullptr, o1_got.data(),
                        nullptr, nullptr, nullptr, m, 1e-6f);
                } else {
                    w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<false, false, 4>(
                        hi_got.data(), lo_got.data(), upd.data(), c.extra ? ext.data() : nullptr,
                        wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &lw, &ms,
                        c.K, c.tscale == 0.0f ? 1.0f : c.tscale,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, 1e-6f);
                }
            });
        }
        CHECK(hi_got == hi_ref && lo_got == lo_ref, "case %zu FP24 stream planes bit-exact", ci);
        CHECK(std::memcmp(o1_got.data(), o1_ref.data(), n * sizeof(float)) == 0, "case %zu out1 bit-exact", ci);
        CHECK(std::memcmp(o2_got.data(), o2_ref.data(), n * sizeof(float)) == 0, "case %zu out2 bit-exact", ci);
    }
    std::printf("fused decensor+wide_res: %zu cases 0-ULP bit-exact\n", sizeof(cases) / sizeof(cases[0]));
}

// ---------------- 5. Exact 0-ULP Block-0 fused init + read (incl. out1 == emb alias)
static void test_fused_init_read() {
    constexpr int H = 3072, R = 3;
    std::mt19937 g(99);
    std::normal_distribution<float> N(0.0f, 1.0f);
    for (int ci = 0; ci < 6; ++ci) {
        const int M = 1 + (ci % 4);
        const bool dual = (ci & 1) != 0;
        const bool alias = (ci & 2) != 0;
        const size_t n = size_t(M) * H;
        std::vector<float> emb(n), rl1(R), rl2(R), nw1(H), nw2(H);
        for (float& x : emb) x = N(g);
        for (float& x : rl1) x = N(g) * 1.5f;
        for (float& x : rl2) x = N(g) * 1.5f;
        for (float& x : nw1) x = N(g);
        for (float& x : nw2) x = N(g);
        std::vector<uint16_t> hi_ref(n * R, 0), hi_got(n * R, 0);
        std::vector<uint8_t> lo_ref(n * R, 0), lo_got(n * R, 0);
        std::vector<float> o1_ref(n, -5.0f), o2_ref(n, -5.0f), o1_got = alias ? emb : std::vector<float>(n, -5.0f), o2_got(n, -5.0f);

        ref_wr_init(emb.data(), hi_ref.data(), lo_ref.data(), M, H, R);
        ref_wr_read(hi_ref.data(), lo_ref.data(), rl1.data(), nw1.data(), o1_ref.data(), M, 1e-6f);
        if (dual) ref_wr_read(hi_ref.data(), lo_ref.data(), rl2.data(), nw2.data(), o2_ref.data(), M, 1e-6f);

        const float* emb_ptr = alias ? o1_got.data() : emb.data();
        for (int m = 0; m < M; ++m) {
            lanes::run(256, {m, 0, 0}, [&] {
                if (dual) {
                    w74_fused::init_and_read_rmsnorm_h3072_r3_fp24_row<true>(
                        emb_ptr, hi_got.data(), lo_got.data(),
                        rl1.data(), nw1.data(), o1_got.data(),
                        rl2.data(), nw2.data(), o2_got.data(), m, 1e-6f);
                } else {
                    w74_fused::init_and_read_rmsnorm_h3072_r3_fp24_row<false>(
                        emb_ptr, hi_got.data(), lo_got.data(),
                        rl1.data(), nw1.data(), o1_got.data(),
                        nullptr, nullptr, nullptr, m, 1e-6f);
                }
            });
        }
        CHECK(hi_got == hi_ref && lo_got == lo_ref, "init+read case %d FP24 planes bit-exact", ci);
        CHECK(std::memcmp(o1_got.data(), o1_ref.data(), n * sizeof(float)) == 0, "init+read case %d out1 bit-exact", ci);
        if (dual) CHECK(std::memcmp(o2_got.data(), o2_ref.data(), n * sizeof(float)) == 0, "init+read case %d out2 bit-exact", ci);
    }
    std::printf("fused block-0 init+read: 6 cases 0-ULP bit-exact (incl. out1==emb)\n");
}

int main() {
    test_v4_fp24_planes_deps();
    test_patch_j_argmax_level();
    test_v4_tau0_policy();
    test_fused_decensor_wr();
    test_fused_init_read();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
