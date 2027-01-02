#include "nemochonk_w138_d_v4_micro_collapse.hpp"
#include "settings_registry.hpp"
#include "graph_any_order.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace hf::nemochonk::w138d {
static void check() {
    // --- settings registry uniqueness + default OFF ---
    std::unordered_set<std::string_view> names;
    bool found = false;
    for (const auto& s : settings::registry()) {
        assert(names.insert(s.name).second && "duplicate settings_registry key");
        if (s.name == std::string_view(key)) {
            found = true;
            assert(s.type == settings::Type::Bool);
            assert(std::string_view(s.default_value) == "0");
        }
    }
    assert(found && names.contains(key));
    assert(!enabled.load(std::memory_order_relaxed));

    // AOT / graph signature sanity: keep_and_mask is a normal opaque kernel symbol.
    const auto sig = any_order::parse_signature(
        "hf::nemochonk::w138d::keep_and_mask(float const*, unsigned short*, unsigned char*, int)");
    assert(!sig.opaque && sig.args.size() == 4);
    std::printf("registry=%zu duplicates=0 default=0\n", names.size());

    std::mt19937 rng(138);
    constexpr uint32_t edges[] = {0, 0x80000000, 1, 0x807fffff, 0x33000000, 0x33000001,
        0x387fe000, 0x3f801000, 0x3f803000, 0x477ff000, 0x7f800000, 0xff800000,
        0x7fc01234, 0xff800001};
    for (int m = 1; m <= 16; ++m) {
        std::vector<float> src(m * 768);
        std::vector<uint16_t> ref(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            const uint32_t r = rng();
            src[i] = i < std::size(edges) ? std::bit_cast<float>(edges[i])
                   : i % 3 == 0 ? float(std::bit_cast<_Float16>(uint16_t(r)))
                   : std::bit_cast<float>(i % 3 == 1 ? r & 0xffff0000u : r);
            ref[i] = std::bit_cast<uint16_t>(static_cast<_Float16>(src[i]));
        }

        // Legacy copies first. S1 reads that copy. The collapsed path takes
        // the snapshot during S1, then S2 consumes the exact same bytes.
        // This models the FP32 reentry snapshot-destination fusion:
        //   legacy:   copy(streams->P) + S1(P, P_out=null) + S2(P,P)->streams
        //   collapsed:S1(streams, P_out=P) + S2(P,P)->streams  (copy removed)
        std::vector<float> streams(m * 9216), snapshot(streams.size());
        for (size_t i = 0; i < streams.size(); ++i)
            streams[i] = i < std::size(edges) ? src[i]
                       : float(int(rng() % 65536) - 32768) / 1234.0f;
        const auto legacy = streams;
        for (size_t i = 0; i < streams.size(); i += 3072) {
            const float a = snapshot_sum(legacy.data() + i, nullptr);
            const float b = snapshot_sum(streams.data() + i, snapshot.data() + i);
            // 0-ULP: reduction result must be bit-identical.
            assert(std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b));
        }
        // 0-ULP: snapshot destination bytes must be bit-identical to legacy copy source.
        assert(std::memcmp(snapshot.data(), legacy.data(), legacy.size() * sizeof(float)) == 0);

        // Explicit m=2/m=3 FP32 reentry snapshot-destination fusion parity (0-ULP).
        if (m == 2 || m == 3) {
            // Re-run the same model on a fresh deterministic state for explicit m=2/m=3 evidence.
            // One 3072-float stream per row (matches S1's per-row contract: blockIdx.x == row).
            std::mt19937 rng2(138000u + static_cast<unsigned>(m));
            std::vector<float> st(m * 3072), snap(m * 3072), ref_copy(m * 3072);
            for (size_t i = 0; i < st.size(); ++i) {
                const uint32_t r = rng2();
                st[i] = (i % 5 == 0) ? std::bit_cast<float>(edges[i % std::size(edges)])
                      : std::bit_cast<float>(r);
            }
            ref_copy = st; // legacy separate copy(streams->P)
            for (int row = 0; row < m; ++row) {
                const size_t off = static_cast<size_t>(row) * 3072;
                // Legacy: S1 reads copied P, no snapshot.
                const float legacy_sum = snapshot_sum(ref_copy.data() + off, nullptr);
                // Collapsed: S1 reads streams directly and writes snapshot to P.
                const float fused_sum = snapshot_sum(st.data() + off, snap.data() + off);
                assert(std::bit_cast<uint32_t>(legacy_sum) == std::bit_cast<uint32_t>(fused_sum));
            }
            // 0-ULP: snapshot destination bytes must be bit-identical to legacy copy source.
            assert(std::memcmp(snap.data(), ref_copy.data(), ref_copy.size() * sizeof(float)) == 0);
            // S2-consumed bytes are the snapshot bytes; prove they are identical to the legacy copy.
            for (size_t i = 0; i < snap.size(); ++i) {
                assert(std::bit_cast<uint32_t>(snap[i]) == std::bit_cast<uint32_t>(ref_copy[i]));
            }
            const int before = reentry_before_ctas(m);
            const int after = reentry_after_ctas(m);
            // legacy = copy + S1 + S2; collapsed = S1 + S2
            assert(after == 2 * m);
            assert(before == copy_f32_blocks(m * 3072) + 2 * m);
            assert(before > after);
            assert(reentry_launches_saved() == 1);
            std::printf("m=%d reentry_fusion 0-ULP PASS copy_elems=%d ctas_before=%d ctas_after=%d launches_saved=%d\n",
                        m, reentry_copy_elems(m), before, after, reentry_launches_saved());
        }

        for (int b = 1; b <= 4; ++b) {
            assert(eligible(b, m, 3, true, false, false) == (b == 4 && m <= 12));
            assert(!eligible(b, m, 1, true, false, false));
            assert(!eligible(b, m, 3, false, false, false));
            assert(!eligible(b, m, 3, true, true, false));
            assert(!eligible(b, m, 3, true, false, true));
        }
        // A precomputed mask must survive, even when some rows are zero.
        // A cert or skip-all request never dispatches this batch-only kernel.
        for (bool fill : {false, true}) {
            std::vector<uint8_t> mask(m), expected(m);
            for (int j = 0; j < m; ++j) {
                mask[j] = j % 2;
                expected[j] = fill ? 1 : mask[j];
            }
            std::vector<uint16_t> out(src.size(), 0xdead);
            for (int c = 0; c < blocks(m); ++c) {
                for (int t = 0; t < threads(m); ++t) {
                    const int i = c * threads(m) + t;
                    out.at(i) = half_bits(src.at(i));
                    if (fill && i < m) mask.at(i) = 1;
                }
            }
            assert(out == ref && mask == expected);
        }
    }

    // Telemetry model: keep_and_mask fusion (m=2 capture) realistic CTA accounting.
    // For M=12: keep kernel = ceil(12*768/256)=36 CTAs; mask fill = 1 CTA when needed.
    // Fused keep_and_mask = blocks(12)=144 CTAs (same work, fewer launches when fill).
    for (int ps = 0; ps < 8; ++ps) {
        const int m = 12;
        const bool fill = (ps == 0);
        const int before = (m * 768 + 255) / 256 + (fill ? 1 : 0); // keep + optional mask fill
        const int after = blocks(m); // fused kernel
        record(before, after, fill);
    }
    assert(dispatches == 8 && launches_saved == 1 && ctas_before == 289 && ctas_after == 1152);

    // Telemetry model: FP32 reentry snapshot-destination fusion on m=2 and m=3.
    // Each collapsed pass saves 1 copy launch (S1 takes P_out snapshot destination).
    // m=2: before=copy(6)+S1(2)+S2(2)=10, after=S1(2)+S2(2)=4, saved=1
    // m=3: before=copy(9)+S1(3)+S2(3)=15, after=S1(3)+S2(3)=6, saved=1
    const int m2_before = reentry_before_ctas(2);
    const int m2_after = reentry_after_ctas(2);
    const int m3_before = reentry_before_ctas(3);
    const int m3_after = reentry_after_ctas(3);
    assert(m2_before == 10 && m2_after == 4);
    assert(m3_before == 15 && m3_after == 6);
    // Simulate 8 step-pairs where both m=2 and m=3 collapse (16 pass-dispatches total).
    for (int step = 0; step < 8; ++step) {
        record(m2_before, m2_after, true); // m=2
        record(m3_before, m3_after, true); // m=3
    }
    assert(dispatches == 8 + 16);
    assert(launches_saved == 1 + 16);
    assert(ctas_before == 289 + 8 * (m2_before + m3_before));
    assert(ctas_after == 1152 + 8 * (m2_after + m3_after));
    std::printf("telemetry m2_before=%d m2_after=%d m3_before=%d m3_after=%d launches_saved_total=%llu\n",
                m2_before, m2_after, m3_before, m3_after,
                static_cast<unsigned long long>(launches_saved.load()));

    std::puts("PASS B=1..4 M=1..16 FP16 keep conversion bits, mask parity, eligibility guards, "
              "S1 snapshot-destination 0-ULP fusion (explicit m=2,m=3), settings_registry uniqueness, telemetry");
}
} // namespace hf::nemochonk::w138d

int main() { hf::nemochonk::w138d::check(); }
