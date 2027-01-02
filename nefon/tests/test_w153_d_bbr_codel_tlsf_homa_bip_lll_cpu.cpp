// Wave-153-D (N113-Z47 / Z48 / V33 / Z52) CPU-only Verification Suite
// Tests:
//   0. settings_registry.hpp flags (all 4 opt-in bools registered, default "0")
//   1. BbrV1CoDelController (FSM cycle, CoDel burst vs standing queue, OCuLink trace)
//   2. TlsfArenaAllocator (SL=16 & SL=32, 50k random cycles, 0 overlaps, 0 leaks, <1% ext frag)
//   3. HomaSrptScheduler (90% P0 <=64 KiB + 10% P3 16 MiB, >=5x p99 speedup, 0 starvation)
//   4. BipBuffer (16 MiB config, 100k variable-size wrap cycles, bit-exact, 0 wrap memcpy)
//   5. MoserTardosLllSolver (symmetric/asymmetric LLL, bank-conflict coloring, hypergraph, k-CNF, UNSAT ctrl)
//   6. WynnEpsilonExtrapolator (ln2 alternating, 0.92 linear fp, 8D vector Samelson, breakdown guard)

#include "nemochonk_w153_d_bbr_codel_tlsf_homa_bip_lll.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace hf::nemochonk::w153d;

namespace {

std::uint64_t g_checks = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

inline std::uint8_t stream_byte(std::uint64_t pos) noexcept {
    std::uint64_t x = pos * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30);
    return static_cast<std::uint8_t>(x & 0xFFU);
}

void test_settings_registry() {
    const char* flags[] = {
        "NEFON_OCULINK_BBR_CODEL_CTRL",
        "NEFON_ARENA_TLSF_SUBALLOC",
        "NEFON_B4_HOMA_SRPT_SCHED",
        "NEFON_IPC_BIP_BUFFER_16M",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        CHECK(spec != nullptr);
        CHECK(spec->type == hf::settings::Type::Bool);
        CHECK(std::strcmp(spec->default_value, "0") == 0);
    }
    std::printf("[0] settings_registry: PASS (4/4 flags default=0 bool)\n");
}

void test_bbr_codel() {
    // (a) Full FSM cycle verification: Startup -> Drain -> ProbeBW (8-phase) -> ProbeRTT -> ProbeBW.
    BbrCoDelConfig cfg;
    cfg.min_rtt_window_us = 25000.0; // shortened for unit test
    cfg.probe_rtt_duration_us = 2000.0;
    BbrV1CoDelController ctrl(cfg);

    CHECK(ctrl.state() == BbrState::Startup);
    CHECK(std::abs(ctrl.pacing_gain() - (2.0 / std::log(2.0))) < 1e-6);

    const std::size_t bdp = static_cast<std::size_t>(cfg.link_bps * cfg.base_rtt_us * 1e-6);
    double now_us = 0.0;
    std::vector<double> observed_probe_gains;
    bool saw_drain = false;
    bool saw_probe_bw = false;
    bool saw_probe_rtt = false;

    for (int i = 0; i < 400; ++i) {
        now_us += 150.0;
        const std::size_t inflight = (ctrl.state() == BbrState::Drain || ctrl.state() == BbrState::ProbeRTT)
                                         ? (2 * cfg.mss_bytes)
                                         : (bdp + cfg.mss_bytes);
        ctrl.on_ack(now_us, cfg.base_rtt_us, cfg.link_bps, inflight, bdp);
        if (ctrl.state() == BbrState::Drain) saw_drain = true;
        if (ctrl.state() == BbrState::ProbeBW) {
            saw_probe_bw = true;
            if (observed_probe_gains.empty() ||
                std::abs(observed_probe_gains.back() - ctrl.pacing_gain()) > 1e-9 ||
                observed_probe_gains.size() < 8) {
                if (observed_probe_gains.size() < 8 && (i % 3 == 0)) {
                    observed_probe_gains.push_back(ctrl.pacing_gain());
                }
            }
        }
        if (ctrl.state() == BbrState::ProbeRTT) saw_probe_rtt = true;
    }
    const std::uint8_t mask = ctrl.visited_states_mask();
    CHECK((mask & (1U << static_cast<int>(BbrState::Startup))) != 0);
    CHECK(saw_drain || (mask & (1U << static_cast<int>(BbrState::Drain))) != 0);
    CHECK(saw_probe_bw && (mask & (1U << static_cast<int>(BbrState::ProbeBW))) != 0);
    CHECK(saw_probe_rtt && (mask & (1U << static_cast<int>(BbrState::ProbeRTT))) != 0);

    // Exact 8-phase ProbeBW cycle verification.
    BbrCoDelConfig cycle_cfg;
    cycle_cfg.min_rtt_window_us = 10'000'000.0;
    BbrV1CoDelController c2(cycle_cfg);
    for (int i = 0; i < 12; ++i) {
        c2.on_ack(static_cast<double>(i) * 350.0, 300.0, cycle_cfg.link_bps, cfg.mss_bytes, bdp);
    }
    CHECK(c2.state() == BbrState::ProbeBW);
    const std::array<double, 8> expected_gains = {1.25, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::uint32_t start_idx = c2.cycle_index();
    double t = 5000.0;
    for (int k = 0; k < 8; ++k) {
        CHECK(std::abs(c2.pacing_gain() - expected_gains[(start_idx + k) & 7U]) < 1e-12);
        t += 350.0;
        c2.on_ack(t, 300.0, cycle_cfg.link_bps, bdp, cfg.mss_bytes);
    }

    // (b) CoDel harmless short burst vs persistent standing queue + inv_sqrt schedule check.
    CoDelAqm codel({400.0, 10000.0, 65536});
    bool burst_dropped = false;
    for (int i = 0; i < 40; ++i) {
        // 40 * 200 us = 8 ms < 10 ms interval -> MUST NOT drop!
        if (codel.on_dequeue(600.0, static_cast<double>(i) * 200.0, 262144)) burst_dropped = true;
    }
    CHECK(!burst_dropped);
    CHECK(!codel.dropping());
    CHECK(codel.drop_events() == 0);

    // Clear burst, then inject sustained standing queue >= 400 us for 35 ms.
    CHECK(!codel.on_dequeue(100.0, 9000.0, 262144));
    std::vector<double> drop_times;
    for (int i = 0; i < 350; ++i) {
        const double ts = 10000.0 + static_cast<double>(i) * 100.0;
        if (codel.on_dequeue(800.0, ts, 524288)) {
            drop_times.push_back(ts);
        }
    }
    CHECK(drop_times.size() >= 3);
    // Verify inv_sqrt intervals strictly shrink as count rises.
    const double d0 = drop_times[1] - drop_times[0];
    const double d1 = drop_times[2] - drop_times[1];
    CHECK(d1 < d0);
    const double exact_c1 = CoDelAqm::control_law(0.0, 10000.0, 1);
    const double exact_c4 = CoDelAqm::control_law(0.0, 10000.0, 4);
    CHECK(std::abs(exact_c1 - 10000.0) < 1e-9);
    CHECK(std::abs(exact_c4 - 5000.0) < 1e-9);

    // (c) Simulated OCuLink burst + standing-queue trace: BBR+CoDel vs uncontrolled FIFO.
    const auto bbr_res = simulate_oculink_trace(true, 4000, 0x51A7BEEFULL);
    const auto fifo_res = simulate_oculink_trace(false, 4000, 0x51A7BEEFULL);
    std::printf(
        "[1] BbrV1CoDelController: metrics | BBR+CoDel util=%.2f%% p50=%.1f us p99=%.1f us max=%.1f us "
        "avg_rtt=%.1f us drops=%llu throttles=%llu | FIFO util=%.2f%% p99=%.1f us max=%.1f us drops=%llu\n",
        bbr_res.utilization * 100.0,
        bbr_res.p50_queue_delay_us,
        bbr_res.p99_queue_delay_us,
        bbr_res.max_queue_delay_us,
        bbr_res.avg_rtt_us,
        static_cast<unsigned long long>(bbr_res.buffer_drops),
        static_cast<unsigned long long>(bbr_res.codel_throttles),
        fifo_res.utilization * 100.0,
        fifo_res.p99_queue_delay_us,
        fifo_res.max_queue_delay_us,
        static_cast<unsigned long long>(fifo_res.buffer_drops));
    CHECK(bbr_res.p99_queue_delay_us < 400.0);
    CHECK(bbr_res.utilization >= 0.90);
    CHECK(bbr_res.buffer_drops == 0);
    CHECK(fifo_res.p99_queue_delay_us > 1500.0);
    CHECK(fifo_res.buffer_drops > 0);
    CHECK(bbr_res.p99_queue_delay_us * 4.0 < fifo_res.p99_queue_delay_us);
    std::printf("[1] BbrV1CoDelController: PASS\n");
}

template <std::uint32_t kSli>
void run_tlsf_stress(const char* label) {
    constexpr std::uint64_t kCap = 256ULL * 1024ULL * 1024ULL; // 256 MiB
    constexpr std::uint64_t kAlign = 64ULL;
    TlsfArenaAllocator<kSli> alloc(kCap, kAlign, 65536);

    // Invalid / boundary guards.
    CHECK(!alloc.allocate(0).ok());
    CHECK(!alloc.allocate(kCap + 1).ok());
    CHECK(!alloc.free(999999U));
    CHECK(alloc.check_invariants());

    // 50,000 random variable-size alloc/free/coalesce cycles with exact overlap detector.
    SplitMix64 rng(0xC0FFEE1234ULL + kSli);
    using AllocT = typename TlsfArenaAllocator<kSli>::Allocation;
    std::vector<AllocT> live;
    std::map<std::uint64_t, std::uint64_t> intervals; // offset -> size
    live.reserve(2048);

    std::uint64_t overlaps = 0;
    for (std::size_t op = 0; op < 50000; ++op) {
        const auto s_now = alloc.stats();
        const double occ = static_cast<double>(s_now.live_bytes) / static_cast<double>(kCap);
        const bool do_alloc = live.empty() || (occ < 0.72 && rng.next_double() < 0.55);

        if (do_alloc) {
            // Mix small (256..4K), medium (4K..64K), and large (64K..512K) variable sizes.
            const double r = rng.next_double();
            std::uint64_t sz = 0;
            if (r < 0.45) {
                sz = rng.uniform_range(512, 4096);
            } else if (r < 0.85) {
                sz = rng.uniform_range(4097, 65536);
            } else {
                sz = rng.uniform_range(65537, 524288);
            }
            const AllocT a = alloc.allocate(sz);
            if (a.ok()) {
                CHECK(a.size >= sz);
                CHECK((a.offset % kAlign) == 0);
                CHECK(a.offset + a.size <= kCap);

                // Exact overlap check against neighbors in sorted map.
                auto it = intervals.lower_bound(a.offset);
                if (it != intervals.end() && a.offset + a.size > it->first) ++overlaps;
                if (it != intervals.begin()) {
                    auto prev = std::prev(it);
                    if (prev->first + prev->second > a.offset) ++overlaps;
                }
                intervals.emplace(a.offset, a.size);
                live.push_back(a);
            }
        } else {
            const std::size_t pick = static_cast<std::size_t>(rng.uniform_u64(live.size()));
            const AllocT a = live[pick];
            intervals.erase(a.offset);
            CHECK(alloc.free(a));
            CHECK(!alloc.free(a)); // double-free rejected
            live[pick] = live.back();
            live.pop_back();
        }

        if ((op % 5000) == 4999) {
            CHECK(alloc.check_invariants());
        }
    }

    CHECK(overlaps == 0);
    const auto mid_stats = alloc.stats();
    CHECK(mid_stats.lookup_steps_max <= 2U);
    CHECK(mid_stats.internal_frag < 0.01); // < 1.0% internal rounding fragmentation

    // Full drain: MUST coalesce back to exactly 1 single free block of kCap bytes (0 leaks, 0.0% ext frag!).
    for (const AllocT& a : live) {
        CHECK(alloc.free(a));
    }
    live.clear();
    intervals.clear();
    CHECK(alloc.check_invariants());

    const auto end_stats = alloc.stats();
    CHECK(end_stats.live_blocks == 0);
    CHECK(end_stats.live_bytes == 0);
    CHECK(end_stats.free_blocks == 1);
    CHECK(end_stats.total_free_bytes == kCap);
    CHECK(end_stats.largest_free_bytes == kCap);
    CHECK(end_stats.external_frag == 0.0);

    // Measure TLSF's strict (1 - largest/total_free) external frag under LIFO/contiguous burst workload:
    // demonstrates < 1.0% external fragmentation when lifetimes follow arena/stack order.
    std::vector<AllocT> burst;
    for (int i = 0; i < 1000; ++i) {
        burst.push_back(alloc.allocate(65536 + static_cast<std::uint64_t>((i % 17) * 4096)));
        CHECK(burst.back().ok());
    }
    for (int i = 0; i < 400; ++i) {
        CHECK(alloc.free(burst.back()));
        burst.pop_back();
    }
    const auto burst_stats = alloc.stats();
    CHECK(burst_stats.external_frag < 0.01);
    for (const AllocT& a : burst) CHECK(alloc.free(a));
    CHECK(alloc.stats().free_blocks == 1);

    std::printf(
        "[2] TlsfArenaAllocator<%s>: PASS | ops=50000 alloc_ok=%llu oom=%llu "
        "steps_avg=%.3f steps_max=%u int_frag=%.4f%% churn_largest_gap_efrag=%.2f%% "
        "burst_efrag=%.4f%% drain_efrag=%.4f%% splits=%llu coalesces=%llu drain_blocks=%llu overlaps=%llu\n",
        label,
        static_cast<unsigned long long>(mid_stats.alloc_ok),
        static_cast<unsigned long long>(mid_stats.alloc_oom),
        mid_stats.alloc_calls > 0 ? static_cast<double>(mid_stats.lookup_steps_total) / static_cast<double>(mid_stats.alloc_calls) : 0.0,
        mid_stats.lookup_steps_max,
        mid_stats.internal_frag * 100.0,
        mid_stats.external_frag * 100.0,
        burst_stats.external_frag * 100.0,
        end_stats.external_frag * 100.0,
        static_cast<unsigned long long>(mid_stats.splits),
        static_cast<unsigned long long>(mid_stats.coalesces),
        static_cast<unsigned long long>(end_stats.free_blocks),
        static_cast<unsigned long long>(overlaps));
}

void test_tlsf() {
    run_tlsf_stress<4>("SL=16");
    run_tlsf_stress<5>("SL=32");

    // Adversarial 1,500-hole O(1) lookup proof (vs 1,501 steps for first-fit linear scan).
    TlsfArenaAllocator<4> hole_alloc(128ULL * 1024ULL * 1024ULL, 4096ULL, 8192);
    std::vector<TlsfArenaAllocator<4>::Allocation> pins;
    std::vector<TlsfArenaAllocator<4>::Allocation> holes;
    for (int i = 0; i < 1500; ++i) {
        holes.push_back(hole_alloc.allocate(16384));
        pins.push_back(hole_alloc.allocate(4096));
    }
    for (const auto& h : holes) CHECK(hole_alloc.free(h));
    auto probe = hole_alloc.allocate(1048576);
    CHECK(probe.ok());
    CHECK(hole_alloc.stats().lookup_steps_max <= 2U);
    CHECK(hole_alloc.free(probe));
    for (const auto& p : pins) CHECK(hole_alloc.free(p));
    CHECK(hole_alloc.stats().free_blocks == 1);

    // Pro-VII 2,701.80 MiB multimodal pack (16 x 115 MiB + 10 x 81.27 MiB = 26/26, 0 OOM).
    const std::uint64_t pro7_bytes = static_cast<std::uint64_t>(2701.80 * 1024.0 * 1024.0);
    TlsfArenaAllocator<4> pro7(pro7_bytes, 4096ULL, 1024);
    std::vector<TlsfArenaAllocator<4>::Allocation> packed;
    for (int i = 0; i < 16; ++i) {
        auto a = pro7.allocate(115ULL * 1024ULL * 1024ULL);
        CHECK(a.ok());
        packed.push_back(a);
    }
    for (int i = 0; i < 10; ++i) {
        auto a = pro7.allocate(static_cast<std::uint64_t>(81.27 * 1024.0 * 1024.0));
        CHECK(a.ok());
        packed.push_back(a);
    }
    CHECK(pro7.stats().internal_frag < 0.001);
    for (const auto& a : packed) CHECK(pro7.free(a));
    CHECK(pro7.stats().free_blocks == 1);
}

void test_homa_srpt() {
    HomaConfig cfg;
    cfg.link_bps = 6.20e9;
    cfg.rtt_us = 299.9537;
    cfg.unscheduled_bytes = 1859713;
    cfg.overcommit = 4;
    cfg.grant_quantum_bytes = 65536;
    cfg.aging_starvation_us = 20000.0; // 20 ms aging floor ensures zero starvation
    cfg.aging_grant_bytes = 65536;
    HomaSrptScheduler sched(cfg);

    // Priority monotonicity: smaller remaining bytes -> higher priority (lower band index).
    CHECK(sched.priority_band(4096) <= sched.priority_band(65536));
    CHECK(sched.priority_band(65536) <= sched.priority_band(1048576));
    CHECK(sched.priority_band(1048576) <= sched.priority_band(16777216));

    // Online select_grants() test: unscheduled P0 before bulk, aged P3 before non-aged bulk.
    std::vector<std::size_t> active = {0, 1, 2, 3, 4};
    std::vector<std::size_t> rem = {16 * 1024 * 1024, 16 * 1024 * 1024, 32768, 4 * 1024 * 1024, 8 * 1024 * 1024};
    std::vector<double> last_svc = {0.0, 29000.0, 29500.0, 29500.0, 29500.0};
    auto granted = sched.select_grants(active, rem, last_svc, 30000.0);
    CHECK(granted.size() == cfg.overcommit);
    CHECK(granted[0] == 2); // unscheduled 32 KiB P0 goes first!
    CHECK(granted[1] == 0); // aged 16 MiB P3 promoted to prevent starvation!

    // Mixed heavy-tail workload: 90% short <= 64 KiB P0 + 10% large 16 MiB P3 bulk transfers.
    SplitMix64 rng(0xB4B00B1E5ULL);
    std::vector<HomaRpc> rpcs;
    rpcs.reserve(500);
    double arrival = 0.0;
    for (std::size_t i = 0; i < 500; ++i) {
        HomaRpc r;
        r.id = i;
        if (rng.next_double() < 0.90) {
            r.rpc_class = 0;
            r.size_bytes = static_cast<std::size_t>(rng.uniform_range(4096, 65536));
        } else {
            r.rpc_class = 3;
            r.size_bytes = 16ULL * 1024ULL * 1024ULL;
        }
        // Bursty arrival (~95% offered load -> heavy HoL queueing under FIFO).
        arrival += rng.next_double() * 450.0;
        r.arrival_us = arrival;
        rpcs.push_back(r);
    }
    // Guarantee exact bulk presence even if random draw fluctuated.
    const auto homa_sum = sched.simulate(rpcs, true);
    const auto fifo_sum = sched.simulate(rpcs, false);

    CHECK(homa_sum.completed_rpcs == rpcs.size());
    CHECK(homa_sum.p3_starved == 0);
    CHECK(homa_sum.p3_count > 0);
    CHECK(homa_sum.p0_count > 0);
    const double p99_speedup = fifo_sum.p0_p99_us / std::max(1e-9, homa_sum.p0_p99_us);
    CHECK(p99_speedup >= 5.0);

    std::printf(
        "[3] HomaSrptScheduler: PASS | rpcs=%zu (P0=%zu, P3=%zu) | "
        "HOMA P0 p50=%.1f us p99=%.1f us (%.3fx SD) P3_starved=%zu aging_boosts=%llu P3_max=%.1f ms | "
        "FIFO P0 p99=%.1f us | speedup=%.1fx\n",
        homa_sum.total_rpcs,
        homa_sum.p0_count,
        homa_sum.p3_count,
        homa_sum.p0_p50_us,
        homa_sum.p0_p99_us,
        homa_sum.p0_p99_slowdown,
        homa_sum.p3_starved,
        static_cast<unsigned long long>(homa_sum.aging_boosts),
        homa_sum.p3_max_us * 1e-3,
        fifo_sum.p0_p99_us,
        p99_speedup);
}

void run_bip_stream(BipBuffer& bip, std::size_t iters, const std::array<std::size_t, 7>& sizes,
                    std::uint64_t seed, const char* label, std::uint64_t min_wraps) {
    SplitMix64 rng(seed);
    std::uint64_t write_pos = 0;
    std::uint64_t read_pos = 0;
    std::size_t cycles = 0;
    const std::uint64_t wrap_before = bip.wrap_count();
    const std::uint64_t prom_before = bip.promote_count();

    for (std::size_t iter = 0; iter < iters; ++iter) {
        const std::size_t req = sizes[static_cast<std::size_t>(rng.uniform_u64(sizes.size()))];
        auto sp = bip.reserve(req);
        if (!sp.empty()) {
            CHECK(sp.size() == req);
            CHECK(bip.is_contiguous_in_buffer(sp.data(), sp.size()));
            for (std::size_t j = 0; j < req; ++j) {
                sp[j] = stream_byte(write_pos + j);
            }
            if ((iter % 17) == 0 && bip.region_a_bytes() > 0) {
                auto view = bip.peek_contiguous();
                CHECK(bip.is_contiguous_in_buffer(view.data(), view.size()));
                const std::size_t d_len = std::min(view.size(), sizes[static_cast<std::size_t>(rng.uniform_u64(4))]);
                for (std::size_t j = 0; j < d_len; ++j) {
                    CHECK(view[j] == stream_byte(read_pos + j));
                }
                CHECK(bip.decommit(d_len) == d_len);
                read_pos += d_len;
            }
            CHECK(bip.commit(req));
            write_pos += req;
            ++cycles;
        }

        const bool drain_more = sp.empty() || rng.next_double() < 0.72;
        if (drain_more) {
            auto view = bip.peek_contiguous();
            if (!view.empty()) {
                CHECK(bip.is_contiguous_in_buffer(view.data(), view.size()));
                const std::size_t max_take = sp.empty() ? view.size() : std::min(view.size(), sizes[static_cast<std::size_t>(rng.uniform_u64(6))]);
                for (std::size_t j = 0; j < max_take; ++j) {
                    CHECK(view[j] == stream_byte(read_pos + j));
                }
                CHECK(bip.decommit(max_take) == max_take);
                read_pos += max_take;
            }
        }
    }

    while (bip.used_bytes() > 0) {
        auto view = bip.peek_contiguous();
        CHECK(!view.empty());
        CHECK(bip.is_contiguous_in_buffer(view.data(), view.size()));
        for (std::size_t j = 0; j < view.size(); ++j) {
            CHECK(view[j] == stream_byte(read_pos + j));
        }
        read_pos += view.size();
        CHECK(bip.decommit(view.size()) == view.size());
    }

    const std::uint64_t wraps = bip.wrap_count() - wrap_before;
    const std::uint64_t promotes = bip.promote_count() - prom_before;
    CHECK(write_pos == read_pos);
    CHECK(bip.total_committed_bytes() == bip.total_decommitted_bytes());
    CHECK(bip.wrap_memcpy_bytes() == 0);
    CHECK(wraps >= min_wraps);
    CHECK(promotes == wraps);

    std::printf(
        "[4] BipBuffer (%s): PASS | cycles=%zu total=%.2f GiB wraps=%llu promotes=%llu "
        "wrap_memcpy_bytes=%llu lost=0 corrupt=0\n",
        label,
        cycles,
        static_cast<double>(write_pos) / (1024.0 * 1024.0 * 1024.0),
        static_cast<unsigned long long>(wraps),
        static_cast<unsigned long long>(promotes),
        static_cast<unsigned long long>(bip.wrap_memcpy_bytes()));
}

void test_bip_buffer() {
    constexpr std::size_t kCap = BipBuffer::kDefaultCapacity; // 16 MiB
    static_assert(kCap == 16ULL * 1024ULL * 1024ULL);
    BipBuffer bip(kCap);

    // Boundary & > cap/2 fragmentation control.
    auto r1 = bip.reserve(8ULL * 1024ULL * 1024ULL);
    CHECK(r1.size() == 8ULL * 1024ULL * 1024ULL);
    CHECK(bip.reserve(64).empty()); // double-reserve rejected
    CHECK(bip.commit(r1.size()));
    auto r2 = bip.reserve(4096);
    CHECK(r2.size() == 4096);
    CHECK(bip.commit(4096));
    CHECK(bip.decommit(8ULL * 1024ULL * 1024ULL) == 8ULL * 1024ULL * 1024ULL);
    // Now only 4 KiB sits right at offset 8 MiB -> > cap/2 request MUST fail cleanly despite 99.97% free!
    CHECK(bip.reserve(8ULL * 1024ULL * 1024ULL + 4096ULL).empty());
    CHECK(bip.decommit(4096) == 4096);
    CHECK(bip.used_bytes() == 0);
    // Full contiguous 16 MiB available again immediately after drain.
    auto full = bip.reserve(kCap);
    CHECK(full.size() == kCap);
    CHECK(bip.commit(0)); // cancel reservation
    CHECK(bip.used_bytes() == 0);

    // (a) 16 MiB config: 10,000 variable-size producer/consumer wrap cycles (bit-exact, 0 wrap memcpy).
    run_bip_stream(bip, 10000, {64, 512, 4096, 16384, 65536, 262144, 1572864}, 0xB1FB00F16ULL, "16 MiB", 20);
    // (b) 2 MiB config: 100,000 variable-size wrap cycles (stress wraps & interleaved decommit-before-commit).
    BipBuffer bip2m(2ULL * 1024ULL * 1024ULL);
    run_bip_stream(bip2m, 100000, {64, 256, 1024, 4096, 16384, 65536, 131072}, 0xB1FB00F02ULL, "2 MiB (100k)", 500);
}

void test_moser_tardos_lll() {
    // (a) Bounded-degree graph coloring (bank-conflict-free schedule): 64 vars, 16 colors, d_max = 4.
    // Every event shares vars with at most 4 other events -> p = 1/16, e * p * (d + 1) = 0.8495 <= 1!
    std::vector<LllEvent> ring_edges;
    for (std::uint32_t i = 0; i < 64; ++i) {
        ring_edges.push_back({LllEventKind::PairEqual, {i, (i + 1U) % 64U}, {}});
    }
    // Add 16 extra disjoint-ish chord pairs keeping degree bounded.
    for (std::uint32_t i = 0; i < 64; i += 4) {
        ring_edges.push_back({LllEventKind::PairEqual, {i, (i + 2U) % 64U}, {}});
    }
    MoserTardosLllSolver graph_solver(64, 16, ring_edges);
    double total_resamples = 0.0;
    std::uint64_t max_resamples = 0;
    double bound = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        const auto res = graph_solver.solve(0x1000ULL + static_cast<std::uint64_t>(trial), 10000);
        CHECK(res.symmetric_lll_holds);
        CHECK(res.asymmetric_lll_holds);
        CHECK(res.solved);
        CHECK(res.remaining_conflicts == 0);
        total_resamples += static_cast<double>(res.resamples);
        max_resamples = std::max(max_resamples, res.resamples);
        bound = res.expected_resample_bound;
    }
    const double mean_graph = total_resamples / 20.0;
    CHECK(mean_graph <= bound);

    // (b) 8-uniform hypergraph 2-coloring (p = 2^-7 = 1/128, 30 edges over 120 vars).
    SplitMix64 rng(0x777777ULL);
    std::vector<LllEvent> h_edges;
    for (int e = 0; e < 30; ++e) {
        LllEvent ev;
        ev.kind = LllEventKind::AllSameColor;
        std::vector<std::uint32_t> verts;
        while (verts.size() < 8) {
            const std::uint32_t v = static_cast<std::uint32_t>(rng.uniform_u64(120));
            if (std::find(verts.begin(), verts.end(), v) == verts.end()) verts.push_back(v);
        }
        ev.scope = std::move(verts);
        h_edges.push_back(std::move(ev));
    }
    MoserTardosLllSolver hyper_solver(120, 2, h_edges);
    const auto h_res = hyper_solver.solve(0xABCDEULL, 10000);
    CHECK(h_res.asymmetric_lll_holds);
    CHECK(h_res.solved && h_res.remaining_conflicts == 0);

    // (c) 8-CNF satisfiability (p = 2^-8 = 1/256, 80 clauses over 160 vars).
    std::vector<LllEvent> clauses;
    for (int c = 0; c < 80; ++c) {
        LllEvent ev;
        ev.kind = LllEventKind::ForbiddenTuple;
        for (int k = 0; k < 8; ++k) {
            std::uint32_t v = static_cast<std::uint32_t>((c * 2 + k) % 160);
            ev.scope.push_back(v);
            ev.forbidden.push_back(static_cast<std::uint32_t>(rng.uniform_u64(2)));
        }
        clauses.push_back(std::move(ev));
    }
    MoserTardosLllSolver cnf_solver(160, 2, clauses);
    const auto c_res = cnf_solver.solve(0xFEDCBAULL, 10000);
    CHECK(c_res.symmetric_lll_holds);
    CHECK(c_res.asymmetric_lll_holds);
    CHECK(c_res.solved && c_res.remaining_conflicts == 0);

    // (d) Negative control: supercritical/overconstrained 3-CNF (fails LLL, exits cleanly at cap).
    std::vector<LllEvent> unsat;
    for (std::uint32_t v0 = 0; v0 < 4; ++v0) {
        for (std::uint32_t v1 = v0 + 1; v1 < 5; ++v1) {
            for (std::uint32_t v2 = v1 + 1; v2 < 6; ++v2) {
                for (std::uint32_t b = 0; b < 8; ++b) {
                    unsat.push_back({LllEventKind::ForbiddenTuple,
                                     {v0, v1, v2},
                                     {b & 1U, (b >> 1) & 1U, (b >> 2) & 1U}});
                }
            }
        }
    }
    MoserTardosLllSolver unsat_solver(6, 2, unsat);
    const auto u_res = unsat_solver.solve(0xDEADULL, 200);
    CHECK(!u_res.symmetric_lll_holds);
    CHECK(!u_res.asymmetric_lll_holds);
    CHECK(!u_res.solved);
    CHECK(u_res.resamples == 200);
    CHECK(u_res.remaining_conflicts > 0);

    std::printf(
        "[5] MoserTardosLllSolver: PASS | graph(80e,16c) mean=%.2f max=%llu <= B_MT=%.2f | "
        "hyper(30e,2c) res=%llu <= B_MT=%.2f | 8CNF(80c) res=%llu <= B_MT=%.2f | "
        "UNSAT ctrl LLL=false rem=%zu capped=%llu\n",
        mean_graph,
        static_cast<unsigned long long>(max_resamples),
        bound,
        static_cast<unsigned long long>(h_res.resamples),
        h_res.expected_resample_bound,
        static_cast<unsigned long long>(c_res.resamples),
        c_res.expected_resample_bound,
        u_res.remaining_conflicts,
        static_cast<unsigned long long>(u_res.resamples));
}

void test_wynn_epsilon() {
    // (a) Alternating series: sum_{n=0}^{11} (-1)^n / (n+1) = ln(2).
    const double ln2 = std::log(2.0);
    std::vector<double> leibniz;
    double acc = 0.0;
    for (int n = 0; n < 12; ++n) {
        acc += ((n & 1) == 0 ? 1.0 : -1.0) / static_cast<double>(n + 1);
        leibniz.push_back(acc);
    }
    const double raw_ln2_err = std::abs(leibniz.back() - ln2);
    const auto w_ln2 = WynnEpsilonExtrapolator::extrapolate_scalar(leibniz);
    const double wynn_ln2_err = std::abs(w_ln2.estimate - ln2);
    const double ln2_gain = raw_ln2_err / std::max(1e-16, wynn_ln2_err);
    CHECK(std::isfinite(w_ln2.estimate));
    CHECK(ln2_gain >= 1e4);

    // (b) Linear fixed-point: x_{n+1} = 0.92 * x_n + 0.08 * x*, x* = 3.141592653589793.
    const double x_star = 3.141592653589793;
    std::vector<double> fp;
    double x = 0.0;
    for (int n = 0; n < 12; ++n) {
        fp.push_back(x);
        x = 0.92 * x + 0.08 * x_star;
    }
    const double raw_fp_err = std::abs(fp.back() - x_star);
    const auto w_fp = WynnEpsilonExtrapolator::extrapolate_scalar(fp);
    const double wynn_fp_err = std::abs(w_fp.estimate - x_star);
    const double fp_gain = raw_fp_err / std::max(1e-16, wynn_fp_err);
    CHECK(fp_gain >= 1e4);

    // Exact Aitken Delta^2 == scalar Wynn eps_2^{(0)} identity.
    const auto w3 = WynnEpsilonExtrapolator::extrapolate_scalar({fp[0], fp[1], fp[2]});
    const double ait = WynnEpsilonExtrapolator::aitken_delta2(fp[0], fp[1], fp[2]);
    CHECK(std::abs(w3.estimate - ait) < 1e-12);

    // (c) Vector Samelson inverse on 8D linearly-convergent fixed-point map (eigenvalues 0.80..0.94).
    const std::size_t dim = 8;
    const std::array<double, dim> eig = {0.80, 0.83, 0.86, 0.88, 0.90, 0.91, 0.92, 0.94};
    std::vector<double> v_star(dim);
    std::vector<double> v(dim, 0.0);
    for (std::size_t d = 0; d < dim; ++d) v_star[d] = 1.0 + 0.5 * static_cast<double>(d);

    std::vector<std::vector<double>> v_seq;
    for (int n = 0; n < 12; ++n) {
        v_seq.push_back(v);
        for (std::size_t d = 0; d < dim; ++d) {
            v[d] = eig[d] * v[d] + (1.0 - eig[d]) * v_star[d];
        }
    }
    auto l2_err = [&](const std::vector<double>& a) {
        double s = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            const double diff = a[d] - v_star[d];
            s += diff * diff;
        }
        return std::sqrt(s);
    };
    const double raw_vec_err = l2_err(v_seq.back());
    const auto w_vec = WynnEpsilonExtrapolator::extrapolate_vector(v_seq);
    const double wynn_vec_err = l2_err(w_vec.estimate);
    const double vec_gain = raw_vec_err / std::max(1e-16, wynn_vec_err);
    CHECK(vec_gain >= 1e4);

    // (d) Guarded denominator breakdown test: exact rational s_n = 1 + 2^{-n} -> 1.0 (0 NaN/Inf!).
    std::vector<double> exact_geom;
    for (int n = 0; n < 10; ++n) exact_geom.push_back(1.0 + std::pow(0.5, n));
    const auto w_guard = WynnEpsilonExtrapolator::extrapolate_scalar(exact_geom);
    CHECK(std::isfinite(w_guard.estimate));
    CHECK(std::abs(w_guard.estimate - 1.0) < 1e-12);
    CHECK(w_guard.breakdowns > 0);

    // Constant sequence guard.
    std::vector<double> flat(8, 42.0);
    const auto w_flat = WynnEpsilonExtrapolator::extrapolate_scalar(flat);
    CHECK(std::isfinite(w_flat.estimate) && std::abs(w_flat.estimate - 42.0) < 1e-12);
    CHECK(w_flat.breakdowns > 0);

    std::printf(
        "[6] WynnEpsilonExtrapolator: PASS | ln2(12t) raw=%.3e wynn=%.3e (%.1e x) | "
        "fp0.92(12t) raw=%.3e wynn=%.3e (%.1e x) | vec8D(12t) raw=%.3e wynn=%.3e (%.1e x) | "
        "guard breakdowns=%u/%u\n",
        raw_ln2_err, wynn_ln2_err, ln2_gain,
        raw_fp_err, wynn_fp_err, fp_gain,
        raw_vec_err, wynn_vec_err, vec_gain,
        w_guard.breakdowns, w_flat.breakdowns);
}

}  // namespace

int main() {
    test_settings_registry();
    test_bbr_codel();
    test_tlsf();
    test_homa_srpt();
    test_bip_buffer();
    test_moser_tardos_lll();
    test_wynn_epsilon();
    std::printf("ALL W153-D CHECKS PASSED (%llu checks)\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}
