// Native-Linux pack / B: CPU test of the KV mirror (include/nemochonk_kv_scratch_mirror.hpp).
//   1. layout: exact optimum against brute force, segments disjoint, aligned and inside their spans
//   2. protocol: random decode / prefill / truncate / restore / save sequences on real byte arrays. Every read must
//      see the logical KV, and after leave() the host copy must equal it.
#include "nemochonk_kv_scratch_mirror.hpp"

#include <cstdio>
#include <cstring>
#include <random>

using hf::nemochonk::KvScratchMirror;
static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (g_fail++ < 10) { std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static void test_layout() {
    std::mt19937 rng(1);
    constexpr size_t RB = 256;
    for (int t = 0; t < 3000; ++t) {
        std::vector<KvScratchMirror::Span> sp(1 + rng() % 4);
        uintptr_t at = 1 << 20;
        for (auto& s : sp) { s = {reinterpret_cast<uint8_t*>(at), size_t(rng() % 4000) * 1024}; at += s.bytes + 4096; }
        const int n = 1 + int(rng() % 10), got = KvScratchMirror::plan_rows(sp, n, RB);
        int want = 0;
        for (int r = 256; r <= 16384; r += 256) {
            int fit = 0;
            for (auto& s : sp) fit += int(s.bytes / (size_t(r) * RB));
            if (fit >= n) want = r;
        }
        CHECK(got == want, "layout trial %d: %d rows, optimum %d", t, got, want);
        KvScratchMirror m;
        if (!m.init(sp, n, RB, 256)) { CHECK(want == 0, "init refused %d rows", want); continue; }
        for (int q = 0; q < n; ++q) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(m.layer(q)), hi = lo + size_t(m.rows()) * RB;
            bool inside = false;
            for (auto& s : sp) { const uintptr_t b = reinterpret_cast<uintptr_t>(s.base); inside |= lo >= b && hi <= b + s.bytes; }
            CHECK(inside && (lo & 255) == 0, "segment %d outside its span", q);
            for (int p = 0; p < q; ++p) {
                const uintptr_t o = reinterpret_cast<uintptr_t>(m.layer(p));
                CHECK(hi <= o || o + size_t(m.rows()) * RB <= lo, "segments %d and %d overlap", p, q);
            }
        }
    }
    // Real numbers: M_wide 8192, FP24 residual of 3 x 3072, chunk 2048 -> 108 MiB + 54 MiB of idle tail.
    const std::vector<KvScratchMirror::Span> real = {{reinterpret_cast<uint8_t*>(uintptr_t(1) << 30), 108ull << 20},
                                                     {reinterpret_cast<uint8_t*>(uintptr_t(2) << 30), 54ull << 20}};
    CHECK(KvScratchMirror::plan_rows(real, 8, RB) == 73728, "real layout");
    auto more = real;
    more.push_back({reinterpret_cast<uint8_t*>(uintptr_t(3) << 30), 448ull << 20}); // NEFON_KV_SCRATCH_MIRROR_EXTRA_MIB=448
    CHECK(KvScratchMirror::plan_rows(more, 8, RB) == 262144, "real layout with 448 MiB on top");
}

static void test_protocol() {
    std::mt19937 rng(2);
    constexpr int L = 3, CAP = 1024, HOST = 2048;
    long enters = 0, leaves = 0, reads = 0;
    for (int trial = 0; trial < 400; ++trial) {
        std::vector<uint32_t> host(L * HOST, 0), vram(L * CAP, 0), truth(HOST, 0); // one stamp per row
        KvScratchMirror m;
        CHECK(m.init({{reinterpret_cast<uint8_t*>(vram.data()), vram.size() * 4}}, L, 4, 256) && m.rows() == CAP, "init");
        auto v = [&](int q) { return reinterpret_cast<uint32_t*>(m.layer(q)); };
        int cur = 0;
        uint32_t stamp = 1;
        auto leave = [&](bool lost) {
            if (m.active()) {
                const auto d = m.leave();
                ++leaves;
                for (int q = 0; q < L; ++q) for (int r = d.lo; r < d.hi; ++r) host[size_t(q * HOST + r)] = v(q)[r];
            }
            if (lost) { m.invalidate(); std::fill(vram.begin(), vram.end(), 0xDEADu); }
        };
        for (int op = 0; op < 200; ++op) {
            const int k = int(rng() % 12);
            if (k < 8) {                                             // forward pass: decode, small chunk or super-batch
                const int M = k < 6 ? 1 + int(rng() % 5) : 1 + int(rng() % 300);
                if (cur + M > HOST) { cur = int(rng() % 200); continue; }
                const bool wide = k == 7;
                if (wide || !m.fits(cur, M)) leave(wide);
                else {
                    const auto up = m.enter(cur);
                    ++enters;
                    for (int q = 0; q < L; ++q) for (int r = up.lo; r < up.hi; ++r) v(q)[r] = host[size_t(q * HOST + r)];
                }
                if (!wide) m.note_write(cur, M);
                for (int r = cur; r < cur + M; ++r) {
                    truth[size_t(r)] = ++stamp;
                    for (int q = 0; q < L; ++q) (m.active() ? v(q)[r] : host[size_t(q * HOST + r)]) = stamp + uint32_t(q);
                }
                for (int q = 0; q < L; ++q) for (int r = 0; r < cur + M; ++r)  // the attention kernel reads everything
                    CHECK((m.active() ? v(q)[r] : host[size_t(q * HOST + r)]) == truth[size_t(r)] + uint32_t(q), "trial %d op %d row %d stale", trial, op, r);
                ++reads;
                cur += (k < 6) ? 1 + int(rng() % unsigned(M)) : M;    // a verify pass may reject its tail
            } else if (k == 8) { cur = cur ? int(rng() % unsigned(cur)) : 0; // truncate
            } else if (k == 9) {                                      // snapshot reads the host copy
                leave(false);
                for (int q = 0; q < L; ++q) for (int r = 0; r < cur; ++r)
                    CHECK(host[size_t(q * HOST + r)] == truth[size_t(r)] + uint32_t(q), "trial %d snapshot row %d", trial, r);
            } else if (k == 10) {                                     // restore rewrites host rows
                leave(true);
                cur = int(rng() % 900);
                for (int r = 0; r < cur; ++r) { truth[size_t(r)] = ++stamp; for (int q = 0; q < L; ++q) host[size_t(q * HOST + r)] = stamp + uint32_t(q); }
            } else { m.invalidate(); cur = 0; }                       // reset_sequence
        }
    }
    std::printf("protocol: %ld passes, %ld enters, %ld leaves\n", reads, enters, leaves);
}

static void test_solo_b4_eligibility_and_handoff() {
    // 1. eligible_for_init truth table
    CHECK(KvScratchMirror::eligible_for_init(
              /*host=*/true, /*slab=*/false, /*B=*/1, /*w49a=*/false, /*hot=*/false,
              /*solo_b4=*/false, /*audit=*/false, /*cpu_mqa=*/false, /*L=*/8, /*m_wide=*/8192, /*keep=*/2048),
          "solo B=1 init eligible");
    CHECK(KvScratchMirror::eligible_for_init(
              true, false, 4, true, true, true, false, false, 8, 8192, 2048),
          "W49A B=4 hot-tier solo mirror eligible");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, false, 4, true, true, false, false, false, 8, 8192, 2048),
          "W49A B=4 rejected when SOLO_B4=0");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, false, 4, true, false, true, false, false, 8, 8192, 2048),
          "W49A B=4 rejected without hot tier");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, false, 4, false, true, true, false, false, 8, 8192, 2048),
          "B=4 rejected without w49a_batch_decode");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, true, 4, true, true, true, false, false, 8, 8192, 2048),
          "B=4 slab mode rejected");
    CHECK(!KvScratchMirror::eligible_for_init(
              false, false, 4, true, true, true, false, false, 8, 8192, 2048),
          "non-host KV rejected");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, false, 4, true, true, true, false, false, 8, 2048, 2048),
          "no tail when m_wide <= keep");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, false, 4, true, true, true, true, false, 8, 8192, 2048),
          "audit mode rejected");
    CHECK(!KvScratchMirror::eligible_for_init(
              true, false, 4, true, true, true, false, true, 8, 8192, 2048),
          "explicit cpu_mqa rejected");

    // 2. eligible_for_step truth table
    CHECK(KvScratchMirror::eligible_for_step(
              /*en=*/true, /*fits=*/true, /*m=*/4, /*keep=*/2048, /*h=*/true, /*d=*/true,
              /*off0=*/true, /*guest=*/false, /*p8m=*/false, /*cmqa=*/false,
              /*slab=*/false, /*other=*/false, /*ring=*/0, /*pkt_null=*/true),
          "solo step eligible");
    CHECK(!KvScratchMirror::eligible_for_step(
              true, true, 4, 2048, true, true, true, false, false, false, false, true, 0, true),
          "other batch slot blocks mirror");
    CHECK(!KvScratchMirror::eligible_for_step(
              true, true, 4, 2048, true, true, false, false, false, false, false, false, 0, true),
          "nonzero kv_row_offset blocks mirror");
    CHECK(!KvScratchMirror::eligible_for_step(
              true, true, 4, 2048, true, true, true, false, false, false, false, false, 1, true),
          "nonzero gdp_ring_slot blocks mirror");
    CHECK(!KvScratchMirror::eligible_for_step(
              true, true, 4, 2048, true, true, true, false, false, false, false, false, 0, false),
          "non-null d_batch_pkt blocks mirror");
    CHECK(!KvScratchMirror::eligible_for_step(
              true, true, 2049, 2048, true, true, true, false, false, false, false, false, 0, true),
          "M > keep blocks mirror");
    CHECK(!KvScratchMirror::eligible_for_step(
              true, true, 4, 2048, true, true, true, false, true, false, false, false, 0, true),
          "pageable_8m_active blocks mirror");

    // 3. Real Core-v7 FP24 geometry check: M_wide=8192, keep=2048, 8 DSA layers, 256 B/row -> 73,728 >= 65,536
    const std::vector<KvScratchMirror::Span> fp24_tail = {
        {reinterpret_cast<uint8_t*>(uintptr_t(1) << 30), 108ull << 20},
        {reinterpret_cast<uint8_t*>(uintptr_t(2) << 30), 54ull << 20},
    };
    const int cap = KvScratchMirror::plan_rows(fp24_tail, 8, 256);
    CHECK(cap == 73728 && cap >= 65536, "FP24 tail covers entire 65536-row hot tier at 0 B extra VRAM (got %d)", cap);

    // 4. Solo -> B=4 batch -> Solo handoff on real byte arrays
    constexpr int L = 8, CAP = 1024, SLOT_STRIDE = 1024;
    std::vector<uint32_t> host(L * 2 * SLOT_STRIDE, 0), vram(L * CAP, 0);
    KvScratchMirror m;
    CHECK(m.init({{reinterpret_cast<uint8_t*>(vram.data()), vram.size() * 4}}, L, 4, 256), "handoff init");
    auto v = [&](int q) { return reinterpret_cast<uint32_t*>(m.layer(q)); };
    // Solo prefill 300 rows at pos 0 + decode 10 verify steps (all in VRAM mirror, 0 D2H)
    auto up = m.enter(0);
    CHECK(up.empty(), "fresh solo prefill needs 0 H2D");
    m.note_write(0, 300);
    for (int r = 0; r < 300; ++r)
        for (int q = 0; q < L; ++q) v(q)[r] = uint32_t(1000 + r * 17 + q);
    for (int step = 0; step < 10; ++step) {
        const int pos = 300 + step;
        CHECK(m.enter(pos).empty(), "warm solo decode needs 0 H2D");
        m.note_write(pos, 4);
        for (int r = pos; r < pos + 4; ++r)
            for (int q = 0; q < L; ++q) v(q)[r] = uint32_t(1000 + r * 17 + q);
    }
    // B=4 batch arrives: release(scratch_lost=true) flushes slot 0 dirty rows back to host
    auto down = m.leave();
    CHECK(down.lo == 0 && down.hi == 313, "flush dirty range [0, 313), got [%d, %d)", down.lo, down.hi);
    for (int q = 0; q < L; ++q)
        for (int r = down.lo; r < down.hi; ++r)
            host[size_t(q * 2 * SLOT_STRIDE + r)] = v(q)[r];
    m.invalidate();
    std::fill(vram.begin(), vram.end(), 0xBEEFu); // batch overwrites idle prefill scratch
    // Batch modifies slot 0 row 310..315 and slot 1 row 0..63
    for (int q = 0; q < L; ++q) {
        for (int r = 310; r < 316; ++r) host[size_t(q * 2 * SLOT_STRIDE + r)] = uint32_t(5000 + r * 19 + q);
        for (int r = 0; r < 64; ++r) host[size_t(q * 2 * SLOT_STRIDE + SLOT_STRIDE + r)] = uint32_t(9000 + r + q);
    }
    // Solo resumes at pos 316: pulls fresh [0, 316) from host into VRAM mirror
    up = m.enter(316);
    CHECK(up.lo == 0 && up.hi == 316, "resume solo pulls [0, 316), got [%d, %d)", up.lo, up.hi);
    for (int q = 0; q < L; ++q)
        for (int r = up.lo; r < up.hi; ++r) v(q)[r] = host[size_t(q * 2 * SLOT_STRIDE + r)];
    for (int q = 0; q < L; ++q) {
        CHECK(v(q)[0] == uint32_t(1000 + q), "row 0 preserved");
        CHECK(v(q)[312] == uint32_t(5000 + 312 * 19 + q), "batch-updated row 312 visible");
        CHECK(host[size_t(q * 2 * SLOT_STRIDE + SLOT_STRIDE + 42)] == uint32_t(9000 + 42 + q), "slot 1 untouched");
    }
    std::printf("solo_b4_handoff: OK (cap=%d)\n", cap);
}

int main() {
    test_layout();
    test_protocol();
    test_solo_b4_eligibility_and_handoff();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
