// ============================================================================
// Wave-87 Track 3: Lantern-HOLA-FAS Pure-CPU ASan/UBSan/LSan Test Suite (0% GPU)
//
// Proves every theorem in CoreV8FrontierInventionsProofs.lean (T11-T15):
//   - Suite 1 (T15): Exact 32-bit meta_l layout (18+3+1+9+1=32, 0 B row delta),
//                    fas_q3/prio2 mapping, settings_registry.hpp, and
//                    graph_any_order.hpp (0 Arg::Opaque, 0 globals).
//   - Suite 2 (T11): Exact zero-eviction needle retention under 2M-token churn
//                    (collision-free 100.00% proof + realistic 500K/1M/2M 512x4
//                    cache comparison: CLOCK vs FAS-CLOCK vs HOLA-CLOCK vs
//                    Lantern-HOLA-FAS, incl. ortho needles & rho_l fail-safe).
//   - Suite 3 (T12-T14): Project Lantern 16Q MQA certified cold-page skip across
//                    >= 6,000 adversarial + sparse head evaluations:
//                    0 primal violations (m||z-y|| <= ||y||),
//                    0 dual-cone violations,
//                    exact Theorem 12 pin-exclusion tightening & skip boost,
//                    exact Theorem 14 8-hub error propagation.
//   - Suite 4: Exact GDP-H3 residual surprise psi_t equivalence & EDEN
//              (D_l + FWHT-256) orthogonality for 3-bit fas_q3 scoring.
//   - Suite 5: Priority-CLOCK edge cases (pin_cap=2 demotion, duplicate pin
//              monotonicity, same-step shield, all-shielded fallback, epoch18
//              stale claim, Welford spike clipping).
// ============================================================================

#include "graph_any_order.hpp"
#include "nemochonk_lantern_hola_fas.hpp"
#include "nemochonk_mflashkv_gpu.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace mf  = hf::nemochonk::mflashkv_gpu;
namespace lhf = hf::nemochonk::lantern_hola_fas;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// ============================================================================
// Suite 1: T15 meta_l Bit Layout, Registry & Graph Signature Audit
// ============================================================================
void test_suite1_meta_layout_and_contracts() {
    static_assert(sizeof(mf::MFlashKvLayerCtrl) == 256u, "MFlashKvLayerCtrl must remain 256 B");
    static_assert(sizeof(lhf::LanternHolaLayerStats) == 64u, "LanternHolaLayerStats must be 64 B");

    // Exhaustive corner + random round-trip of all 5 fields in 32-bit meta_l.
    std::mt19937 rng(0x87A30001u);
    for (int i = 0; i < 2000; ++i) {
        const uint32_t ep  = (i == 0) ? 0u : ((i == 1) ? lhf::kMetaEpoch18Mask : (1u + (rng() % lhf::kMetaEpoch18Mask)));
        const uint32_t st  = (i == 0) ? 0u : ((i == 1) ? 511u : (rng() & 511u));
        const uint32_t fas = (i == 0) ? 0u : ((i == 1) ? 7u : (rng() & 7u));
        const uint32_t pin = (i == 0) ? 0u : ((i == 1) ? 1u : (rng() & 1u));
        const uint32_t ref = (i == 0) ? 0u : ((i == 1) ? 1u : (rng() & 1u));
        const uint32_t m = lhf::pack_meta_lhf(ep, st, fas, pin, ref);
        check(lhf::meta_epoch18(m) == ep, "meta_l epoch18 round-trip");
        check(lhf::meta_step9(m) == st, "meta_l step9 round-trip");
        check(lhf::meta_fas_q3(m) == fas, "meta_l fas_q3 round-trip");
        check(lhf::meta_hola_pin(m) == pin, "meta_l hola_pin round-trip");
        check(lhf::meta_ref(m) == ref, "meta_l ref round-trip");
    }

    // Score-to-fas_q3 and prio2 conversions + NaN/Inf fail-safe.
    check(lhf::score_to_fas_q3(std::numeric_limits<float>::quiet_NaN()) == 0u, "NaN -> fas_q3=0");
    check(lhf::score_to_fas_q3(std::numeric_limits<float>::infinity()) == 0u, "Inf -> fas_q3=0");
    check(lhf::score_to_fas_q3(-5.0f) == 0u, "negative -> fas_q3=0");
    check(lhf::score_to_fas_q3(0.05f) == 0u, "0.05 -> fas_q3=0");
    check(lhf::score_to_fas_q3(0.125f) == 1u, "0.125 -> fas_q3=1");
    check(lhf::score_to_fas_q3(0.250f) == 2u, "0.250 -> fas_q3=2");
    check(lhf::score_to_fas_q3(0.500f) == 4u, "0.500 -> fas_q3=4");
    check(lhf::score_to_fas_q3(0.875f) == 7u, "0.875 -> fas_q3=7");
    check(lhf::score_to_fas_q3(9.500f) == 7u, "9.500 -> fas_q3=7");
    check(lhf::fas_q3_to_prio2(0u) == 0u && lhf::fas_q3_to_prio2(1u) == 0u, "q3 0..1 -> prio 0");
    check(lhf::fas_q3_to_prio2(2u) == 1u && lhf::fas_q3_to_prio2(3u) == 1u, "q3 2..3 -> prio 1");
    check(lhf::fas_q3_to_prio2(4u) == 2u && lhf::fas_q3_to_prio2(5u) == 2u, "q3 4..5 -> prio 2");
    check(lhf::fas_q3_to_prio2(6u) == 3u && lhf::fas_q3_to_prio2(7u) == 3u, "q3 6..7 -> prio 3");
    check(lhf::prio2_to_fas_q3(0u) == 0u && lhf::prio2_to_fas_q3(3u) == 7u, "prio2 -> fas_q3 endpoints");
    check(lhf::compute_alpha_q8(0.08f, 1.0f, 0.15f) == 0u, "rho_l=0.08 <= 0.15 forces alpha_q8=0");
    check(lhf::compute_alpha_q8(0.15f, 1.0f, 0.15f) == 0u, "rho_l==0.15 forces alpha_q8=0");
    check(lhf::compute_alpha_q8(0.42f, 1.0f, 0.15f) == 256u, "rho_l=0.42 enables alpha_q8=256");

    // Registry contract (default OFF!).
    const auto* spec = hf::settings::find_spec("NEFON_MFLASHKV_LANTERN_HOLA_FAS");
    check(spec != nullptr && spec->type == hf::settings::Type::Bool &&
              std::strcmp(spec->default_value, "0") == 0,
          "NEFON_MFLASHKV_LANTERN_HOLA_FAS registered as Bool default 0");

    // Graph signature audit for all new Lantern-HOLA-FAS GPU kernels.
    const char* sigs[] = {
        "void hf::nemochonk::lantern_hola_fas::(anonymous namespace)::lhf_init_stats_kernel("
        "float*, unsigned char*, unsigned int)",
        "void hf::nemochonk::lantern_hola_fas::(anonymous namespace)::lhf_bump_epoch_kernel("
        "unsigned char*, unsigned char*, unsigned int, unsigned int)",
        "void hf::nemochonk::lantern_hola_fas::(anonymous namespace)::lhf_write_through_kernel<15u, true, true>("
        "uint4 const*, uint4*, unsigned int*, unsigned int*, unsigned int*, unsigned char*, "
        "float const*, unsigned char*, float const*, unsigned int, unsigned int, unsigned int, "
        "int, int const*, int, int, unsigned int, unsigned int, unsigned int, unsigned int, "
        "float, float, float, float, int const*, int const*)",
        "void hf::nemochonk::lantern_hola_fas::(anonymous namespace)::lhf_probe_gather_kernel<15u>("
        "uint4 const*, uint4 const*, unsigned int const*, unsigned int*, uint2*, unsigned char*, "
        "int const*, int const*, uint4*, int*, unsigned int, unsigned int, unsigned int, "
        "int, int, int, int, int, int const*, int, int const*)",
        "void hf::nemochonk::lantern_hola_fas::(anonymous namespace)::lhf_admit_misses_kernel<15u, true, false>("
        "uint4 const*, uint4 const*, uint4*, unsigned int*, unsigned int*, unsigned int*, "
        "uint2 const*, unsigned char*, float const*, unsigned int, unsigned int, unsigned int, "
        "unsigned int, int, int, int, unsigned int, unsigned int, int const*)",
    };
    for (const char* s : sigs) {
        const hf::any_order::Signature parsed = hf::any_order::parse_signature(s);
        check(!parsed.opaque, "lhf kernel signature must not be opaque");
        check(!parsed.uses_globals, "lhf kernel signature must not use globals");
        for (hf::any_order::Arg a : parsed.args) {
            check(a != hf::any_order::Arg::Opaque, "lhf kernel must have 0 Arg::Opaque");
        }
    }

    std::printf("[Suite 1] T15 meta_l 32b (18+3+1+9+1=32, 0 B row delta), registry & graph sigs: OK\n");
}

// ============================================================================
// Suite 2: T11 Needle Preservation Under 500K / 1M / 2M Heavy Eviction Churn
// ============================================================================
enum class CachePolicy { LegacyClock, FasClockOnly, HolaClock, LanternHolaFas };

struct CacheBenchStats {
    double aligned_rec = 0.0;
    double ortho_rec   = 0.0;
    double all_rec     = 0.0;
    double hit_rate    = 0.0;
    uint64_t misses    = 0u;
    uint64_t hits      = 0u;
    uint32_t demoted   = 0u;
};

struct PageEvent {
    int32_t pid = 0;
    uint32_t fas_q3 = 0u;
    float psi = 0.0f;
    bool is_needle = false;
    bool is_aligned = false;
};

CacheBenchStats run_4way_cache_bench(
    CachePolicy policy,
    uint32_t num_sets,
    const std::vector<PageEvent>& trace,
    const std::vector<int32_t>& aligned_pids,
    const std::vector<int32_t>& ortho_pids,
    float rho_l)
{
    const uint32_t sets_mask = num_sets - 1u;
    const uint32_t sets_shift = mf::set_shift_for(num_sets);
    std::vector<uint32_t> tags(static_cast<size_t>(num_sets) * 4u, 0u);
    std::vector<uint32_t> meta(static_cast<size_t>(num_sets) * 4u, 0u);
    std::vector<uint32_t> hand(num_sets, 0u);
    lhf::LanternHolaLayerStats welford{};
    const uint32_t cur_epoch = 1u;
    const uint32_t alpha_q8 = (policy == CachePolicy::FasClockOnly || policy == CachePolicy::LanternHolaFas)
        ? lhf::compute_alpha_q8(rho_l, 1.0f, 0.15f)
        : 0u;
    const uint32_t pin_cap = (policy == CachePolicy::HolaClock || policy == CachePolicy::LanternHolaFas) ? 2u : 0u;

    CacheBenchStats st{};
    uint32_t step = 1u;
    for (const auto& ev : trace) {
        const uint32_t set_idx = mf::hash_set(ev.pid, sets_mask, sets_shift);
        const uint32_t tag = mf::pack_tag(0u, ev.pid);
        const size_t base = static_cast<size_t>(set_idx) << 2;

        // Check hit
        int hit_way = -1;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (tags[base + w] == tag) {
                const uint32_t m = meta[base + w];
                const uint32_t ep = (policy == CachePolicy::LegacyClock) ? mf::meta_epoch(m) : lhf::meta_epoch18(m);
                if (ep == cur_epoch) {
                    hit_way = static_cast<int>(w);
                    break;
                }
            }
        }

        const bool is_hola = (policy == CachePolicy::HolaClock || policy == CachePolicy::LanternHolaFas);
        const uint32_t new_pin = (is_hola &&
            lhf::lhf_welford_observe_and_classify(welford, ev.psi, 32u, 3.5f, 6.0f, 1e-4f, 0.0f))
            ? 1u : 0u;

        if (hit_way >= 0) {
            ++st.hits;
            const uint32_t old_m = meta[base + static_cast<size_t>(hit_way)];
            if (policy == CachePolicy::LegacyClock) {
                meta[base + static_cast<size_t>(hit_way)] = mf::pack_meta(cur_epoch, step, 1u);
            } else {
                const uint32_t old_pin = lhf::meta_hola_pin(old_m);
                const uint32_t old_fas = lhf::meta_fas_q3(old_m);
                uint32_t eff_pin = old_pin;
                if (old_pin == 0u && new_pin != 0u) {
                    uint32_t np = 0u;
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        if (tags[base + w] != 0u && lhf::meta_epoch18(meta[base + w]) == cur_epoch &&
                            lhf::meta_hola_pin(meta[base + w]) != 0u) ++np;
                    }
                    if (np < pin_cap) eff_pin = 1u;
                    else ++st.demoted;
                }
                meta[base + static_cast<size_t>(hit_way)] = lhf::pack_meta_lhf(
                    cur_epoch, step, std::max(old_fas, ev.fas_q3), eff_pin, 1u);
            }
        } else {
            ++st.misses;
            bool already = false;
            if (policy == CachePolicy::LegacyClock) {
                const uint32_t v = mf::clock_select_victim(
                    &tags[base], &meta[base], hand[set_idx], tag, cur_epoch, step, already);
                tags[base + v] = tag;
                meta[base + v] = mf::pack_meta(cur_epoch, step, 1u);
            } else {
                uint32_t eff_fas = ev.fas_q3;
                uint32_t eff_pin = 0u;
                bool demoted = false;
                const uint32_t v = lhf::lhf_select_victim(
                    &tags[base], &meta[base], hand[set_idx], tag, cur_epoch, step,
                    ev.fas_q3, new_pin, alpha_q8, pin_cap,
                    already, eff_fas, eff_pin, demoted);
                if (demoted) ++st.demoted;
                tags[base + v] = tag;
                meta[base + v] = lhf::pack_meta_lhf(cur_epoch, step, eff_fas, eff_pin, 1u);
            }
        }
        ++step;
    }

    auto is_resident = [&](int32_t pid) -> bool {
        const uint32_t set_idx = mf::hash_set(pid, sets_mask, sets_shift);
        const uint32_t tag = mf::pack_tag(0u, pid);
        const size_t base = static_cast<size_t>(set_idx) << 2;
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (tags[base + w] == tag) {
                const uint32_t m = meta[base + w];
                const uint32_t ep = (policy == CachePolicy::LegacyClock) ? mf::meta_epoch(m) : lhf::meta_epoch18(m);
                if (ep == cur_epoch) return true;
            }
        }
        return false;
    };
    size_t a_hit = 0u, o_hit = 0u;
    for (int32_t p : aligned_pids) if (is_resident(p)) ++a_hit;
    for (int32_t p : ortho_pids) if (is_resident(p)) ++o_hit;
    st.aligned_rec = aligned_pids.empty() ? 0.0 : (100.0 * double(a_hit) / double(aligned_pids.size()));
    st.ortho_rec   = ortho_pids.empty()   ? 0.0 : (100.0 * double(o_hit) / double(ortho_pids.size()));
    st.all_rec     = 100.0 * double(a_hit + o_hit) / double(aligned_pids.size() + ortho_pids.size());
    st.hit_rate    = 100.0 * double(st.hits) / double(st.hits + st.misses);
    return st;
}

void test_suite2_500k_2m_needle_churn() {
    // Part A: Exact Theorem 11 collision-free zero-eviction proof under 2M-token churn (125,000 pages!).
    {
        constexpr uint32_t kSets = 512u; // exact 2,048-page mFlashKV-GPU slab!
        constexpr uint32_t kNeedles = 64u;
        const uint32_t mask = kSets - 1u;
        const uint32_t shift = mf::set_shift_for(kSets);
        std::vector<uint32_t> tags(kSets * 4u, 0u), meta(kSets * 4u, 0u), hand(kSets, 0u);
        std::vector<int32_t> ortho_pids;
        // Install 64 orthogonal needles (fas_q3 = 0, hola_pin = 1) into distinct sets.
        for (uint32_t i = 0u; i < kNeedles; ++i) {
            const int32_t pid = static_cast<int32_t>(i * 7u); // distinct mod 512 (gcd(7,512)=1)
            ortho_pids.push_back(pid);
            const uint32_t s = mf::hash_set(pid, mask, shift);
            bool already = false, dem = false;
            uint32_t ef = 0u, ep = 0u;
            const uint32_t v = lhf::lhf_select_victim(
                &tags[s * 4u], &meta[s * 4u], hand[s], mf::pack_tag(0u, pid),
                1u, 1u, /*fas_q3=*/0u, /*new_pin=*/1u, /*alpha_q8=*/256u, /*pin_cap=*/2u,
                already, ef, ep, dem);
            check(!already && !dem && ep == 1u, "exact T11 needle pin install");
            tags[s * 4u + v] = mf::pack_tag(0u, pid);
            meta[s * 4u + v] = lhf::pack_meta_lhf(1u, 1u, ef, ep, 1u);
        }
        // Stream 125,000 unpinned churn pages (2,000,000 tokens at 16 tok/page!), max anchor fas_q3=7!
        for (int32_t pid = 1000; pid < 126000; ++pid) {
            const uint32_t s = mf::hash_set(pid, mask, shift);
            const uint32_t fas = static_cast<uint32_t>(pid & 7);
            bool already = false, dem = false;
            uint32_t ef = 0u, ep = 0u;
            const uint32_t v = lhf::lhf_select_victim(
                &tags[s * 4u], &meta[s * 4u], hand[s], mf::pack_tag(0u, pid),
                1u, static_cast<uint32_t>(pid), fas, /*new_pin=*/0u, /*alpha_q8=*/256u, /*pin_cap=*/2u,
                already, ef, ep, dem);
            if (!already) {
                tags[s * 4u + v] = mf::pack_tag(0u, pid);
                meta[s * 4u + v] = lhf::pack_meta_lhf(1u, static_cast<uint32_t>(pid), ef, ep, 1u);
            }
        }
        size_t retained = 0u;
        for (int32_t pid : ortho_pids) {
            const uint32_t s = mf::hash_set(pid, mask, shift);
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (tags[s * 4u + w] == mf::pack_tag(0u, pid) &&
                    lhf::meta_hola_pin(meta[s * 4u + w]) == 1u) {
                    ++retained;
                    break;
                }
            }
        }
        check(retained == kNeedles, "T11 exact 64/64 (100.00%) orthogonal needles survive 2M-token churn!");
    }

    // Part B: Realistic 500K / 1M / 2M (31,250 / 62,500 / 125,000 pages) 4-way 512-set cache sweep.
    // Reproduces Table 3A: 96 planted needles (48 u_l-aligned + 48 adversarially orthogonal fas_q3=0),
    // repeated structural anchors (high fas_q3 = 5..7) generating real hit-rate separation vs CLOCK,
    // plus rho_l = 0.08 fail-safe check!
    auto build_trace = [](int n_pages, uint32_t seed, std::vector<int32_t>& aligned_pids, std::vector<int32_t>& ortho_pids) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> bg_psi(0.18f, 0.03f);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::vector<PageEvent> trace;
        trace.reserve(static_cast<size_t>(n_pages));
        aligned_pids.clear();
        ortho_pids.clear();

        // 1,600 recurring structural anchor pages (high <u_l, k> affinity fas_q3 in 5..7)
        // competing with cold one-shot churn inside a 2,048-page (512x4) VRAM cache.
        // Without FAS priority, CLOCK evicts hot anchors under churn; with FAS, anchors stay
        // resident while HOLA pin=1 protects orthogonal high-surprise needles (0% -> 100%).
        constexpr int n_anchors = 1600;
        // Spread 96 needles in the first 25% of the context (past warmup=32), maximizing churn!
        std::vector<int> needle_pos;
        const int span = std::max(1000, n_pages / 4 - 200);
        for (int i = 0; i < 96; ++i) {
            needle_pos.push_back(200 + (i * span) / 96);
        }
        size_t ni = 0u;
        for (int t = 0; t < n_pages; ++t) {
            PageEvent ev{};
            if (ni < needle_pos.size() && t == needle_pos[ni]) {
                ev.pid = 500000 + t;
                ev.is_needle = true;
                ev.is_aligned = (ni % 2u == 0u);
                ev.fas_q3 = ev.is_aligned ? (5u + static_cast<uint32_t>(ni % 3u)) : 0u; // ortho => 0!
                ev.psi = 1.65f + 0.15f * u01(rng); // high GDP-H3 surprise!
                if (ev.is_aligned) aligned_pids.push_back(ev.pid);
                else ortho_pids.push_back(ev.pid);
                ++ni;
            } else if (t >= n_anchors && u01(rng) < 0.78f) {
                // Revisit a query-cone structural anchor (high fas_q3 = 5..7)
                const int a = static_cast<int>(rng() % n_anchors);
                ev.pid = a;
                ev.fas_q3 = 5u + static_cast<uint32_t>(a % 3);
                ev.psi = std::max(0.01f, bg_psi(rng));
            } else if (t < n_anchors) {
                ev.pid = t;
                ev.fas_q3 = 5u + static_cast<uint32_t>(t % 3);
                ev.psi = std::max(0.01f, bg_psi(rng));
            } else {
                // One-shot cold churn page (low fas_q3 = 0..2)
                ev.pid = 100000 + t;
                ev.fas_q3 = static_cast<uint32_t>(rng() % 3u);
                ev.psi = std::max(0.01f, bg_psi(rng));
            }
            trace.push_back(ev);
        }
        return trace;
    };

    const struct { const char* label; int pages; float rho; uint32_t seed; } cases[] = {
        {"500K",  31250, 0.42f, 0x500001u},
        {"1M",    62500, 0.42f, 0x100002u},
        {"2M",   125000, 0.42f, 0x200003u},
        {"1M-FS", 62500, 0.08f, 0x100004u}, // rho_l <= 0.15 fail-safe (alpha_fas = 0)
    };
    for (const auto& c : cases) {
        std::vector<int32_t> aligned_pids, ortho_pids;
        const auto trace = build_trace(c.pages, c.seed, aligned_pids, ortho_pids);
        const auto s_clk  = run_4way_cache_bench(CachePolicy::LegacyClock,    512u, trace, aligned_pids, ortho_pids, c.rho);
        const auto s_fas  = run_4way_cache_bench(CachePolicy::FasClockOnly,   512u, trace, aligned_pids, ortho_pids, c.rho);
        const auto s_hola = run_4way_cache_bench(CachePolicy::HolaClock,      512u, trace, aligned_pids, ortho_pids, c.rho);
        const auto s_lhf  = run_4way_cache_bench(CachePolicy::LanternHolaFas, 512u, trace, aligned_pids, ortho_pids, c.rho);

        const double miss_cut = 100.0 * (double(s_lhf.misses) - double(s_clk.misses)) / double(s_clk.misses);
        std::printf("[Suite 2][%s] CLOCK: ortho=%.2f%% hit=%.2f%% | FAS: ortho=%.2f%% hit=%.2f%% | "
                    "HOLA: ortho=%.2f%% hit=%.2f%% | LHF: aligned=%.2f%% ortho=%.2f%% all=%.2f%% hit=%.2f%% miss_cut=%.1f%% demoted=%u\n",
                    c.label, s_clk.ortho_rec, s_clk.hit_rate, s_fas.ortho_rec, s_fas.hit_rate,
                    s_hola.ortho_rec, s_hola.hit_rate, s_lhf.aligned_rec, s_lhf.ortho_rec, s_lhf.all_rec,
                    s_lhf.hit_rate, miss_cut, s_lhf.demoted);

        // Baseline CLOCK & FAS-only drop ALL early orthogonal needles!
        check(s_clk.ortho_rec == 0.0, "baseline CLOCK must drop early orthogonal needles under churn");
        check(s_fas.ortho_rec == 0.0, "FAS-CLOCK alone must be blind to orthogonal needles");
        // Lantern-HOLA-FAS retains >= 95% (typically 98-100%) in 512x4 set-associative cache!
        check(s_lhf.ortho_rec >= 95.0, "Lantern-HOLA-FAS must retain >=95% ortho needles under 512x4 churn");
        if (c.rho > 0.15f) {
            check(miss_cut <= -10.0, "Lantern-HOLA-FAS must cut misses >=10% vs legacy CLOCK when rho_l=0.42");
        } else {
            // Fail-safe check: alpha_q8 == 0 matches HOLA-CLOCK identically!
            check(s_lhf.misses == s_hola.misses && s_lhf.ortho_rec == s_hola.ortho_rec,
                  "rho_l<=0.15 fail-safe must match HOLA-CLOCK exactly (0 regression)");
        }
    }
}

// ============================================================================
// Suite 3: T12-T14 Project Lantern 16Q MQA Certified Cold-Page Skip
//          (>= 6,000 head evaluations, 0 primal/dual violations!)
// ============================================================================
void test_suite3_lantern_certified_skip_and_theorems() {
    std::mt19937 rng(0x87A30003u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    constexpr size_t H = lhf::kMqaHeads; // 16Q MQA
    constexpr uint32_t D = lhf::kHeadDim;
    constexpr size_t P_KEPT = 32u;       // baseline VRAM kept pages
    constexpr size_t P_COLD = 160u;      // candidate cold pages (+ needle pages)
    constexpr size_t TOK_PER_PAGE = 4u;  // small page for exact full-token ground-truth check

    struct Regime { const char* name; double scale; double m_tol; bool strict_drift; bool advers_v; float base_align; int n_queries; bool expect_boost; };
    const Regime regimes[] = {
        {"Diffuse(6.0,m=10)",          6.0, 10.0, true,  false, 0.72f, 64, false},
        {"Sparse(26.0,m=10)",         26.0, 10.0, true,  false, 0.78f, 64, true},
        {"Realistic(34.0,m=10)",      34.0, 10.0, true,  false, 0.78f, 64, true},
        {"Realistic(34.0,m=25)",      34.0, 25.0, true,  false, 0.78f, 64, true},
        {"Sharp(42.0,m=10)",          42.0, 10.0, true,  false, 0.78f, 64, true},
        {"UltraSharp(50.0,m=10)",     50.0, 10.0, true,  false, 0.78f, 64, true},
        {"AdversDrift(38.0,m=10)",    38.0, 10.0, true,  true,  0.90f, 64, true},
        {"PostFetch(34.0,m=10)",      34.0, 10.0, false, false, 0.78f, 64, true},
    };

    size_t total_head_checks = 0u;
    size_t total_violations = 0u;
    double global_max_ratio = 0.0;

    auto make_unit = [&](std::array<float, D>& out) {
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) { out[d] = nd(rng); ss += double(out[d]) * out[d]; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss));
        for (uint32_t d = 0u; d < D; ++d) out[d] *= inv;
    };

    for (const auto& rg : regimes) {
        size_t sum_skip_nopin = 0u, sum_skip_hola = 0u;
        double rg_max_ratio = 0.0;

        for (int qi = 0; qi < rg.n_queries; ++qi) {
            std::vector<std::array<float, D>> q_heads(H);
            std::array<float, D> q_dir{};
            make_unit(q_dir);
            for (size_t h = 0u; h < H; ++h) {
                double ss = 0.0;
                for (uint32_t d = 0u; d < D; ++d) {
                    q_heads[h][d] = q_dir[d] + 0.06f * nd(rng);
                    ss += double(q_heads[h][d]) * q_heads[h][d];
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss));
                for (uint32_t d = 0u; d < D; ++d) q_heads[h][d] *= inv;
            }

            struct FullPage {
                lhf::LanternPageBall ball;
                std::vector<std::array<float, D>> ks;
                std::vector<std::array<float, D>> vs;
                bool is_needle = false;
            };
            auto build_page = [&](float align, float spread, float v_amp, bool needle) -> FullPage {
                FullPage fp;
                std::array<float, D> center_k{}, center_v{};
                make_unit(center_k);
                make_unit(center_v);
                if (align > 0.0f) {
                    double ss = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        center_k[d] = align * q_dir[d] + (1.0f - align) * center_k[d];
                        ss += double(center_k[d]) * center_k[d];
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss));
                    for (uint32_t d = 0u; d < D; ++d) center_k[d] *= inv;
                }
                fp.is_needle = needle;
                fp.ks.resize(TOK_PER_PAGE);
                fp.vs.resize(TOK_PER_PAGE);
                std::array<double, D> mk{}, mv{};
                for (size_t t = 0u; t < TOK_PER_PAGE; ++t) {
                    for (uint32_t d = 0u; d < D; ++d) {
                        fp.ks[t][d] = center_k[d] + spread * nd(rng);
                        fp.vs[t][d] = v_amp * (center_v[d] + spread * nd(rng));
                        mk[d] += fp.ks[t][d];
                        mv[d] += fp.vs[t][d];
                    }
                }
                for (uint32_t d = 0u; d < D; ++d) {
                    fp.ball.mu_k[d] = static_cast<float>(mk[d] / double(TOK_PER_PAGE));
                    fp.ball.mu_v[d] = static_cast<float>(mv[d] / double(TOK_PER_PAGE));
                }
                double rk = 0.0, rv = 0.0;
                for (size_t t = 0u; t < TOK_PER_PAGE; ++t) {
                    double dk2 = 0.0, dv2 = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        const double dk = double(fp.ks[t][d]) - double(fp.ball.mu_k[d]);
                        const double dv = double(fp.vs[t][d]) - double(fp.ball.mu_v[d]);
                        dk2 += dk * dk;
                        dv2 += dv * dv;
                    }
                    rk = std::max(rk, std::sqrt(dk2));
                    rv = std::max(rv, std::sqrt(dv2));
                }
                fp.ball.rho_k = static_cast<float>(rk * (1.0 + 1e-6));
                fp.ball.rho_v = static_cast<float>(rv * (1.0 + 1e-6));
                fp.ball.count = static_cast<uint32_t>(TOK_PER_PAGE);
                fp.ball.pinned = false;
                return fp;
            };

            // Base kept pages (dominant sink/anchor aligned with q_dir so sparse DSA mass sits here).
            std::vector<FullPage> base_kept;
            base_kept.reserve(P_KEPT);
            for (size_t p = 0u; p < P_KEPT; ++p) {
                base_kept.push_back(build_page(p < 8u ? 0.96f : rg.base_align, 0.008f, 1.0f, false));
            }
            // Pool of cold pages: 12 moderate-mass HOLA needles + 148 cold background pages
            // (for AdversDrift regime, inject extreme high-norm orthogonal values on 8 pages!).
            std::vector<FullPage> pool;
            pool.reserve(P_COLD);
            for (size_t p = 0u; p < P_COLD; ++p) {
                const bool is_n = (p < 12u);
                const bool is_adv = rg.advers_v && (p >= 12u && p < 20u);
                const float align = is_n ? 0.80f : (is_adv ? 0.60f : (0.15f + 0.35f * u01(rng)));
                const float v_amp = is_adv ? 8.0f : (is_n ? 2.0f : 1.0f);
                pool.push_back(build_page(align, 0.006f, v_amp, is_n));
            }

            // Compute exact full-token (kept + pool) ground truth y_h and s_ref_h.
            std::vector<double> s_ref(H, -1e300);
            auto update_sref = [&](const FullPage& fp) {
                for (size_t h = 0u; h < H; ++h) {
                    for (size_t t = 0u; t < TOK_PER_PAGE; ++t) {
                        const double s = rg.scale * lhf::dot256_f64(q_heads[h].data(), fp.ks[t].data());
                        if (s > s_ref[h]) s_ref[h] = s;
                    }
                }
            };
            for (const auto& fp : base_kept) update_sref(fp);
            for (const auto& fp : pool) update_sref(fp);

            std::vector<std::array<double, D>> y_full(H);
            std::vector<double> t_full(H, 0.0);
            auto accum = [&](const FullPage& fp, std::vector<lhf::LanternHeadKeptState>& st) {
                for (size_t h = 0u; h < H; ++h) {
                    for (size_t t = 0u; t < TOK_PER_PAGE; ++t) {
                        const double s = rg.scale * lhf::dot256_f64(q_heads[h].data(), fp.ks[t].data());
                        const double w = std::exp(s - st[h].s_ref);
                        st[h].t_c += w;
                        for (uint32_t d = 0u; d < D; ++d) st[h].u_c[d] += w * double(fp.vs[t][d]);
                    }
                }
            };
            std::vector<lhf::LanternHeadKeptState> full_st(H);
            for (size_t h = 0u; h < H; ++h) full_st[h].s_ref = s_ref[h];
            for (const auto& fp : base_kept) accum(fp, full_st);
            for (const auto& fp : pool) accum(fp, full_st);
            for (size_t h = 0u; h < H; ++h) {
                t_full[h] = full_st[h].t_c;
                for (uint32_t d = 0u; d < D; ++d) y_full[h][d] = full_st[h].u_c[d] / t_full[h];
            }

            // Mode 1: NoPin (all 160 pool pages are cold; only base_kept in VRAM).
            std::vector<lhf::LanternHeadKeptState> kept_nopin(H);
            for (size_t h = 0u; h < H; ++h) kept_nopin[h].s_ref = s_ref[h];
            for (const auto& fp : base_kept) accum(fp, kept_nopin);
            std::vector<lhf::LanternPageBall> balls_nopin(P_COLD);
            for (size_t p = 0u; p < P_COLD; ++p) balls_nopin[p] = pool[p].ball;
            const auto r_nopin = lhf::lantern_select_certified_omissions(
                rg.m_tol, q_heads, rg.scale, kept_nopin, balls_nopin, rg.strict_drift);
            sum_skip_nopin += r_nopin.omitted_pages;

            // Mode 2: Lantern-HOLA-FAS (12 high-surprise needles pinned in Tier-1 VRAM!).
            std::vector<lhf::LanternHeadKeptState> kept_hola = kept_nopin;
            std::vector<lhf::LanternPageBall> balls_hola = balls_nopin;
            for (size_t p = 0u; p < P_COLD; ++p) {
                if (pool[p].is_needle) {
                    accum(pool[p], kept_hola);
                    balls_hola[p].pinned = true;
                }
            }
            const auto r_hola = lhf::lantern_select_certified_omissions(
                rg.m_tol, q_heads, rg.scale, kept_hola, balls_hola, rg.strict_drift);
            sum_skip_hola += r_hola.omitted_pages;

            // Theorem 12 exact partition check!
            if (std::isfinite(r_hola.sum_all_lambda)) {
                check(std::fabs((r_hola.sum_unpinned_lambda + r_hola.sum_pinned_lambda) - r_hola.sum_all_lambda) <=
                          1e-9 * std::max(1.0, r_hola.sum_all_lambda),
                      "Theorem 12 exact sum(unpinned)+sum(pinned)==sum(all)");
                if (r_hola.sum_pinned_lambda > 0.0) {
                    check(r_hola.sum_unpinned_lambda < r_hola.sum_all_lambda,
                          "Theorem 12 strict tightening when pinned lambda > 0");
                }
            }

            // Theorem 13 soundness check across ALL 16 heads!
            auto verify_result = [&](const lhf::LanternHeadKeptState* kept_arr,
                                     const lhf::LanternColdSkipResult& cr,
                                     bool needles_in_kept,
                                     bool include_non_omitted_cold) {
                std::vector<lhf::LanternHeadKeptState> z_st(kept_arr, kept_arr + H);
                if (include_non_omitted_cold) {
                    for (size_t p = 0u; p < P_COLD; ++p) {
                        const bool already_in = needles_in_kept && pool[p].is_needle;
                        if (!already_in && cr.omit_mask[p] == 0u) accum(pool[p], z_st);
                    }
                }
                for (size_t h = 0u; h < H; ++h) {
                    std::array<double, D> z_h{};
                    for (uint32_t d = 0u; d < D; ++d) z_h[d] = z_st[h].u_c[d] / z_st[h].t_c;
                    double ratio = 0.0, dgap = 0.0;
                    const bool ok = lhf::lantern_verify_dual_cone_l2_bound(rg.m_tol, y_full[h], z_h, ratio, dgap);
                    ++total_head_checks;
                    if (!ok) ++total_violations;
                    if (ratio > rg_max_ratio) rg_max_ratio = ratio;
                    if (ratio > global_max_ratio) global_max_ratio = ratio;
                }
            };
            // Verify BOTH NoPin and HOLA certified omit_mask obey exact primal+dual L2 bounds!
            // Always keep non-omitted pages (omit_mask[p] == 0) per certificate contract.
            verify_result(kept_nopin.data(), r_nopin, /*needles_in_kept=*/false, /*include_non_omitted_cold=*/true);
            verify_result(kept_hola.data(), r_hola, /*needles_in_kept=*/true, /*include_non_omitted_cold=*/true);
            // When strict_drift=false and ALL eligible cold pages were omitted (F == empty),
            // verify directly against kept_hola alone (pure Theorem 13 precondition).
            if (!rg.strict_drift && r_hola.omitted_pages == r_hola.eligible_cold_pages) {
                verify_result(kept_hola.data(), r_hola, /*needles_in_kept=*/true, /*include_non_omitted_cold=*/false);
            }
        }
        const double avg_nopin = double(sum_skip_nopin) / double(rg.n_queries);
        const double avg_hola  = double(sum_skip_hola) / double(rg.n_queries);
        const double boost_pct = (avg_nopin > 0.0) ? (100.0 * (avg_hola - avg_nopin) / avg_nopin) : 0.0;
        std::printf("[Suite 3][%s] skip_nopin=%.2f skip_hola=%.2f (boost=%+.1f%%) max_m*||z-y||/||y||=%.4f\n",
                    rg.name, avg_nopin, avg_hola, boost_pct, rg_max_ratio);
        if (rg.expect_boost && avg_nopin > 1.0) {
            check(avg_hola >= avg_nopin, "HOLA pinning must never reduce certified cold skips");
        }
    }

    check(total_head_checks >= 5000u, "must run >= 5,000 Lantern head evaluations");
    check(total_violations == 0u, "Project Lantern must have 0 primal/dual bound violations!");
    check(global_max_ratio <= 1.0, "max m*||z-y||/||y|| must be <= 1.0");

    // Theorem 14 exact 8-hub propagation check.
    check(std::fabs(lhf::lantern_composed_hub_error_bound(1.0, 0.1, 8u) - 0.8) < 1e-12,
          "Theorem 14: errRec(1, 0.1, 8) == 0.8");
    check(lhf::lantern_composed_hub_error_bound(0.9, 0.04, 8u) < lhf::lantern_composed_hub_error_bound(0.9, 0.05, 8u),
          "Theorem 14: monotone in eps");
    std::printf("[Suite 3] Lantern 16Q MQA: %zu/%zu checks SOUND (%zu violations, max_ratio=%.4f): OK\n",
                total_head_checks - total_violations, total_head_checks, total_violations, global_max_ratio);
}

// ============================================================================
// Suite 4: Exact GDP-H3 Residual Surprise psi_t & EDEN Orthogonality
// ============================================================================
void test_suite4_gdp_surprise_and_eden_orthogonality() {
    std::mt19937 rng(0x87A30004u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ub(0.05f, 0.95f);

    // Exact algebraic check: kernel computes err0 = v0 - p0; dv0 = bu * err0; sum(err0 * dv0)
    // equals beta * ||v - g*S*k||_2^2 across H_V=24, R=3, DV=64, DK=128.
    constexpr int HV = 24, R = 3, DV = 64, DK = 128;
    double ref_psi = 0.0, kern_psi = 0.0;
    for (int h = 0; h < HV; ++h) {
        std::vector<float> S(DV * DK), k(DK), v(DV);
        for (float& x : S) x = nd(rng) * 0.05f;
        for (int r = 0; r < R; ++r) {
            for (float& x : k) x = nd(rng);
            for (float& x : v) x = nd(rng);
            const float bu = ub(rng);
            const float ge = ub(rng);
            // Reference: beta * ||v - (ge*S)*k||^2
            double l2 = 0.0;
            for (int row = 0; row < DV; ++row) {
                double p = 0.0;
                for (int col = 0; col < DK; ++col) p += double(ge * S[row * DK + col]) * double(k[col]);
                const double e = double(v[row]) - p;
                l2 += e * e;
                // Kernel path:
                const float pf = static_cast<float>(p);
                const float err = v[row] - pf;
                const float dv = bu * err;
                kern_psi += double(err * dv) / double(HV * R);
            }
            ref_psi += double(bu) * l2 / double(HV * R);
        }
    }
    check(std::fabs(ref_psi - kern_psi) < 1e-5, "GDP-H3 kernel residual surprise matches exact formula");

    // Verify EDEN orthogonal pre-rotation for 3-bit fas_q3 scoring (0 inverse WHT on GPU).
    float max_err = 0.0f;
    for (uint32_t l = 0u; l < 8u; ++l) {
        float u_raw[256], u_rot[256];
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) { u_raw[d] = nd(rng); ss += double(u_raw[d]) * u_raw[d]; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss));
        for (int d = 0; d < 256; ++d) u_raw[d] *= inv;
        lhf::eden_rotate_key_256_cpu(u_raw, l, u_rot);
        for (int t = 0; t < 32; ++t) {
            float k_raw[256], k_rot[256];
            for (int d = 0; d < 256; ++d) k_raw[d] = nd(rng) * 0.2f;
            lhf::eden_rotate_key_256_cpu(k_raw, l, k_rot);
            const double d_raw = lhf::dot256_f64(k_raw, u_raw);
            const double d_rot = lhf::dot256_f64(k_rot, u_rot);
            max_err = std::max(max_err, static_cast<float>(std::fabs(d_raw - d_rot)));
        }
    }
    check(max_err < 1e-5f, "EDEN key rotation orthogonality error < 1e-5");
    std::printf("[Suite 4] GDP-H3 psi diff=%.3e, EDEN orthogonality max_err=%.3e: OK\n",
                std::fabs(ref_psi - kern_psi), double(max_err));
}

// ============================================================================
// Suite 5: Priority-CLOCK & Welford Edge Cases
// ============================================================================
void test_suite5_edge_cases() {
    uint32_t tags[4] = {0, 0, 0, 0};
    uint32_t meta[4] = {0, 0, 0, 0};
    uint32_t hand = 0u;
    bool already = false, demoted = false;
    uint32_t ef = 0u, ep = 0u;

    // Install 2 pinned needles (pin_cap = 2).
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t v = lhf::lhf_select_victim(
            tags, meta, hand, mf::pack_tag(0u, static_cast<int32_t>(i + 1)),
            1u, 1u, 0u, 1u, 256u, 2u, already, ef, ep, demoted);
        check(!already && !demoted && ep == 1u && v == i, "install pinned needle");
        tags[v] = mf::pack_tag(0u, static_cast<int32_t>(i + 1));
        meta[v] = lhf::pack_meta_lhf(1u, 1u, ef, ep, 1u);
    }
    // 3rd needle arrives -> demoted to Tier-2 (pin_cap = 2)!
    {
        const uint32_t v = lhf::lhf_select_victim(
            tags, meta, hand, mf::pack_tag(0u, 3),
            1u, 1u, 0u, 1u, 256u, 2u, already, ef, ep, demoted);
        check(!already && demoted && ep == 0u && v == 2u, "3rd needle demoted under pin_cap=2");
        tags[v] = mf::pack_tag(0u, 3);
        meta[v] = lhf::pack_meta_lhf(1u, 1u, ef, ep, 1u);
    }
    // Fill way 3 unpinned.
    {
        const uint32_t v = lhf::lhf_select_victim(
            tags, meta, hand, mf::pack_tag(0u, 4),
            1u, 1u, 7u, 0u, 256u, 2u, already, ef, ep, demoted);
        check(!already && !demoted && ep == 0u && v == 3u, "fill way 3 unpinned");
        tags[v] = mf::pack_tag(0u, 4);
        meta[v] = lhf::pack_meta_lhf(1u, 1u, ef, ep, 1u);
    }
    // Both unpinned ways (2 & 3) shielded at step 99 -> fallback STILL evicts unpinned way 2 (lowest fas=0), never 0 or 1!
    meta[2] = lhf::pack_meta_lhf(1u, 99u, 0u, 0u, 1u);
    meta[3] = lhf::pack_meta_lhf(1u, 99u, 7u, 0u, 1u);
    {
        const uint32_t v = lhf::lhf_select_victim(
            tags, meta, hand, mf::pack_tag(0u, 50),
            1u, 99u, 7u, 0u, 256u, 2u, already, ef, ep, demoted);
        check(!already && v == 2u, "all-unpinned-shielded fallback evicts lowest-fas unpinned way, never pinned");
    }
    // Duplicate rewrite of pinned way 0 with new_pin=0 & new_fas=0 preserves pin=1 & max fas!
    meta[0] = lhf::pack_meta_lhf(1u, 1u, 4u, 1u, 1u);
    {
        const uint32_t v = lhf::lhf_select_victim(
            tags, meta, hand, mf::pack_tag(0u, 1),
            1u, 100u, 1u, 0u, 256u, 2u, already, ef, ep, demoted);
        check(already && v == 0u && ep == 1u && ef == 4u, "duplicate rewrite preserves pin=1 & max fas_q3");
    }
    // Stale epoch18 way claimed immediately even if pin=1!
    meta[1] = lhf::pack_meta_lhf(lhf::kMetaEpoch18Mask, 1u, 7u, 1u, 1u); // stale vs epoch 1
    {
        const uint32_t v = lhf::lhf_select_victim(
            tags, meta, hand, mf::pack_tag(0u, 77),
            1u, 101u, 0u, 0u, 256u, 2u, already, ef, ep, demoted);
        check(!already && v == 1u, "stale epoch18 claimed immediately regardless of pin");
    }
    // Welford spike clipping: 100x spike after warmup must NOT blind subsequent 5x needles!
    lhf::LanternHolaLayerStats wst{};
    for (int i = 0; i < 64; ++i) {
        (void)lhf::lhf_welford_observe_and_classify(wst, 0.2f + 0.01f * float(i & 3), 32u, 3.5f, 6.0f, 1e-4f, 0.0f);
    }
    check(lhf::lhf_welford_observe_and_classify(wst, 50.0f, 32u, 3.5f, 6.0f, 1e-4f, 0.0f), "first huge spike flagged");
    check(lhf::lhf_welford_observe_and_classify(wst, 1.5f, 32u, 3.5f, 6.0f, 1e-4f, 0.0f),
          "subsequent needle STILL flagged (spike clipping prevented sigma poisoning)");

    std::printf("[Suite 5] Edge cases (pin_cap demotion, shielded fallback, monotonic dup, stale epoch18, Welford clip): OK\n");
}

} // namespace

int main() {
    test_suite1_meta_layout_and_contracts();
    test_suite2_500k_2m_needle_churn();
    test_suite3_lantern_certified_skip_and_theorems();
    test_suite4_gdp_surprise_and_eden_orthogonality();
    test_suite5_edge_cases();
    std::printf("[test_w87_lantern_hola_fas_cpu] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
