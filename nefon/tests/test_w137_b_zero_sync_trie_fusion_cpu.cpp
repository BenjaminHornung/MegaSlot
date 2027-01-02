// Wave-137-B: Device-Side 3-Way Draft Fusion inside Zero-Sync (CPU-only, 0% GPU).
//
// Verifies bit-exact parity between the unified device/host decision helper
// (w135c::decide_trie_fusion + pack_verify_draft_slot_live merge logic) and the
// legacy host W134-E + W135-D cascade (SpecSplice > SymbolTrie [mtp_prob_max gate]
// > FastMTP, incl. TriePlusMtp partial pad, NaN/Inf p0 fail-closed, phase
// transitions <think>/</think> on trie tokens).
//
// Also verifies settings registry uniqueness for NEFON_B4_ZERO_SYNC_TRIE_FUSION.

#include "nemochonk_w134_c_zero_sync_draft_verify.hpp"
#include "nemochonk_w134_e_threeway_draft_fusion.hpp"
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"
#include "settings_registry.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        ++g_fail; \
    } \
} while (0)

struct MockCtrl {
    int32_t n_emit[8] = {};
    int32_t want_k[8] = {};
    int32_t slot_ids[8] = {};
    int32_t out_draft_ids[8][4] = {};
    float out_draft_probs[8][4] = {};
};

struct MockPkt {
    int32_t token_ids[64] = {};
    int32_t verify_draft_ids[64] = {};
    int32_t row_off[8] = {};
    int32_t slot_dk[8] = {};
    int32_t slot_ids[8] = {};
    float decensor_mode_s[64] = {};
    uint8_t lora_phase[64] = {};
    const hf::nemochonk::w132a::RuntimeLoRASlotDesc* row_tables[64] = {};
};

[[maybe_unused]] static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Legacy W134-E + W135-D cascade oracle for ONE slot (post-select splice_k).
// splice_k_post: merged splice count (0 = splice did not win, >=2 = won). This is the
// value fuse_step receives (post-select).
// mtp_n_emit/want_k: MTP ctrl values.
// p0_raw: raw out_draft_probs[b][0] (same as device reads / hc D2H).
// trie_k_barriered/trie_ids_barriered: precomputed trie candidate after barrier (server pre-draft).
// mtp_prob_max: W135-D gate threshold.
struct LegacyOutcome {
    int32_t ids[4] = {};
    int dk_eff = 0;              // effective dk after resolve_effective_dk
    int k_pub = 0;               // published draft_k (splice k or mtp k)
    int trie_use = 0;            // trie tokens used at front
    bool mtp_highconf_skip = false;
    bool splice_used = false;
};

static LegacyOutcome legacy_cascade_one(
    int K, int vocab,
    int splice_k_post,
    const int32_t splice_ids[4],
    int32_t mtp_n_emit, int32_t mtp_want_k,
    const int32_t mtp_ids[4],
    float p0_raw,
    bool trie_fusion_enabled,
    int trie_k_barriered,
    const int32_t trie_ids_barriered[4],
    float mtp_prob_max)
{
    LegacyOutcome o{};
    const int k_mtp = hf::nemochonk::w134c::clamp_n_emit(mtp_n_emit, mtp_want_k);
    if (splice_k_post >= 2 && splice_k_post <= K) {
        for (int j = 0; j < splice_k_post; ++j) o.ids[j] = splice_ids[j];
        o.k_pub = splice_k_post;
        o.splice_used = true;
        o.dk_eff = hf::nemochonk::w134c::resolve_effective_dk(o.ids, splice_k_post, K, vocab);
        return o;
    }
    // MTP base
    for (int j = 0; j < K && j < 4; ++j) o.ids[j] = mtp_ids[j];
    o.k_pub = k_mtp;
    // W134-E/W135-D trie fusion (only when splice did not fire and MTP produced >=1 draft)
    if (trie_fusion_enabled && trie_k_barriered >= 1 && k_mtp >= 1) {
        // Legacy gate: isfinite(p0) && p0 >= mtp_prob_max => highconf skip.
        if (std::isfinite(p0_raw) && p0_raw >= mtp_prob_max) {
            o.mtp_highconf_skip = true;
        } else {
            const int k = std::min(trie_k_barriered, k_mtp);
            if (k > 0) {
                for (int j = 0; j < k && j < 4; ++j) o.ids[j] = trie_ids_barriered[j];
                o.trie_use = k;
            }
        }
    }
    o.dk_eff = hf::nemochonk::w134c::resolve_effective_dk(o.ids, mtp_n_emit, K, vocab);
    return o;
}

struct NewOutcome {
    int32_t ids[4] = {};
    int dk_eff = 0;
    int trie_use = 0;
    bool mtp_highconf_skip = false;
    bool splice_used = false;
};

static NewOutcome new_helper_one(
    int K, int vocab,
    int k_sp_merge,
    const int32_t splice_ids[4],
    int32_t mtp_n_emit, int32_t mtp_want_k,
    const int32_t mtp_ids[4],
    float p0_raw,
    bool trie_fusion_enabled,
    int trie_k_barriered,
    const int32_t trie_ids_barriered[4],
    float mtp_prob_max)
{
    NewOutcome o{};
    const int k_mtp = hf::nemochonk::w134c::clamp_n_emit(mtp_n_emit, mtp_want_k);
    if (k_sp_merge >= 2 && k_sp_merge <= K) {
        for (int j = 0; j < k_sp_merge; ++j) o.ids[j] = splice_ids[j];
        o.splice_used = true;
        o.dk_eff = hf::nemochonk::w134c::resolve_effective_dk(o.ids, k_sp_merge, K, vocab);
        return o;
    }
    for (int j = 0; j < K && j < 4; ++j) o.ids[j] = mtp_ids[j];
    if (trie_fusion_enabled) {
        const auto pick = hf::nemochonk::w135c::decide_trie_fusion(
            true, static_cast<int32_t>(trie_k_barriered), p0_raw, k_mtp, mtp_prob_max);
        if (pick.mtp_highconf_skip) {
            o.mtp_highconf_skip = true;
        } else if (pick.use_trie) {
            o.trie_use = static_cast<int>(pick.trie_use);
            for (int j = 0; j < o.trie_use && j < 4; ++j) o.ids[j] = trie_ids_barriered[j];
        }
    }
    o.dk_eff = hf::nemochonk::w134c::resolve_effective_dk(o.ids, mtp_n_emit, K, vocab);
    return o;
}

static void test_settings_registry_unique() {
    // Registry uniqueness is enforced by the registry itself; just ensure the new key exists once.
    const auto& reg = hf::settings::registry();
    int count = 0;
    const hf::settings::Spec* spec = nullptr;
    for (const auto& s : reg) {
        if (std::string(s.name) == "NEFON_B4_ZERO_SYNC_TRIE_FUSION") {
            ++count;
            spec = &s;
        }
    }
    CHECK(count == 1, "NEFON_B4_ZERO_SYNC_TRIE_FUSION must appear exactly once in registry");
    if (spec) {
        CHECK(spec->type == hf::settings::Type::Bool, "W137-B setting must be Bool");
        CHECK(std::string(spec->default_value) == "0", "W137-B setting default must be 0");
        CHECK(!spec->reserved, "W137-B setting must not be reserved");
    }
}

static int32_t rand_tok(std::mt19937& rng, int vocab, bool allow_special) {
    std::uniform_int_distribution<int> d(0, 99);
    int r = d(rng);
    if (allow_special) {
        if (r < 2) return -1; // invalid
        if (r < 4) return static_cast<int32_t>(vocab + 5); // oob
        if (r < 8) return 11;  // <think>
        if (r < 12) return 12; // </think>
        if (r < 14) return 16; // eos
    }
    std::uniform_int_distribution<int> tv(0, vocab - 1);
    return static_cast<int32_t>(tv(rng));
}

static void test_random_parity_20k() {
    std::mt19937 rng(137042);
    std::uniform_int_distribution<int> bdist(1, 4);
    std::uniform_int_distribution<int> kdist(1, 4);
    std::uniform_int_distribution<int> vocabdist(32, 256);
    std::uniform_int_distribution<int> boold(0, 1);
    std::uniform_real_distribution<float> p01(0.0f, 1.0f);

    int checked = 0;
    for (int iter = 0; iter < 20000; ++iter) {
        const int B = bdist(rng);
        const int K = kdist(rng);
        const int vocab = vocabdist(rng);
        const float mtp_prob_max = 0.75f; // default live value
        (void)B;

        for (int b = 0; b < B; ++b) {
            const bool splice_wins = (K >= 2) && (boold(rng) == 1) && (boold(rng) == 0); // ~25% when possible
            const int splice_k_post = splice_wins ? std::uniform_int_distribution<int>(2, K)(rng) : 0;
            int32_t splice_ids[4] = {-1,-1,-1,-1};
            for (int j = 0; j < 4; ++j) splice_ids[j] = rand_tok(rng, vocab, false);

            const int want_k = K;
            const int n_emit = std::uniform_int_distribution<int>(0, K + 1)(rng);
            int32_t mtp_ids[4] = {-1,-1,-1,-1};
            for (int j = 0; j < 4; ++j) mtp_ids[j] = rand_tok(rng, vocab, true);

            // p0 distribution: include NaN/Inf/normal/high/low.
            float p0_raw = 0.0f;
            const int pcase = std::uniform_int_distribution<int>(0, 9)(rng);
            if (pcase == 0) p0_raw = std::numeric_limits<float>::quiet_NaN();
            else if (pcase == 1) p0_raw = std::numeric_limits<float>::infinity();
            else if (pcase == 2) p0_raw = -std::numeric_limits<float>::infinity();
            else if (pcase == 3) p0_raw = mtp_prob_max;
            else if (pcase == 4) p0_raw = std::nextafter(mtp_prob_max, 0.0f);
            else if (pcase == 5) p0_raw = std::nextafter(mtp_prob_max, 2.0f);
            else p0_raw = p01(rng);

            // Trie candidate (already barrier-truncated by server pre-draft in real flow).
            // We model both "no candidate" and "candidate present".
            const bool trie_fusion_enabled = (boold(rng) == 1);
            int trie_k_barriered = 0;
            int32_t trie_ids_barriered[4] = {-1,-1,-1,-1};
            if (trie_fusion_enabled && !splice_wins) {
                // Simulate raw trie output + phase barrier (legacy server path).
                int32_t raw[4] = {-1,-1,-1,-1};
                const int k_raw = std::uniform_int_distribution<int>(0, K)(rng);
                for (int j = 0; j < k_raw; ++j) raw[j] = rand_tok(rng, vocab, true);
                // Barrier: truncate before <think>(11), </think>(12), eos(16) or stop.
                int k_ok = k_raw;
                for (int j = 0; j < k_raw; ++j) {
                    const int64_t tid = static_cast<int64_t>(raw[j]);
                    if (tid == 11 || tid == 12 || tid == 16) { k_ok = j; break; }
                }
                trie_k_barriered = k_ok;
                for (int j = 0; j < k_ok; ++j) trie_ids_barriered[j] = raw[j];
            }

            const LegacyOutcome lo = legacy_cascade_one(
                K, vocab, splice_k_post, splice_ids,
                static_cast<int32_t>(n_emit), static_cast<int32_t>(want_k), mtp_ids,
                p0_raw, trie_fusion_enabled, trie_k_barriered, trie_ids_barriered, mtp_prob_max);
            const NewOutcome no = new_helper_one(
                K, vocab, splice_k_post, splice_ids,
                static_cast<int32_t>(n_emit), static_cast<int32_t>(want_k), mtp_ids,
                p0_raw, trie_fusion_enabled, trie_k_barriered, trie_ids_barriered, mtp_prob_max);

            CHECK(lo.dk_eff == no.dk_eff, "dk_eff mismatch");
            CHECK(lo.trie_use == no.trie_use, "trie_use mismatch");
            CHECK(lo.mtp_highconf_skip == no.mtp_highconf_skip, "mtp_highconf_skip mismatch");
            CHECK(lo.splice_used == no.splice_used, "splice_used mismatch");
            for (int j = 0; j < 4; ++j) {
                CHECK(lo.ids[j] == no.ids[j], "draft id mismatch");
            }
            // Also verify dk_eff is consistent with published/merged count rules.
            if (lo.splice_used) {
                CHECK(lo.k_pub == splice_k_post, "splice k_pub mismatch");
            } else {
                CHECK(lo.k_pub == hf::nemochonk::w134c::clamp_n_emit(static_cast<int32_t>(n_emit), static_cast<int32_t>(want_k)),
                      "mtp k_pub mismatch");
            }
            ++checked;
        }
    }
    std::fprintf(stderr, "W137-B random parity checks: %d slot-trials\n", checked);
    CHECK(checked >= 20000, "expected >= 20000 slot-trials");
}

static void test_pack_verify_draft_slot_live_parity() {
    // End-to-end parity: pack_verify_draft_slot_live (the actual shared device/host helper)
    // vs the legacy cascade oracle, including trie front overwrite and MTP padding.
    std::mt19937 rng(13704299);
    std::uniform_int_distribution<int> kdist(1, 4);
    std::uniform_int_distribution<int> vocabdist(32, 256);
    std::uniform_int_distribution<int> boold(0, 1);
    std::uniform_real_distribution<float> p01(0.0f, 1.0f);

    int checked = 0;
    for (int iter = 0; iter < 5000; ++iter) {
        const int K = kdist(rng);
        const int vocab = vocabdist(rng);
        const int B = 1;
        const int b = 0;
        const float mtp_prob_max = 0.75f;

        MockCtrl dc{};
        MockPkt pkt{};
        dc.want_k[b] = K;
        dc.n_emit[b] = std::uniform_int_distribution<int>(0, K + 1)(rng);
        dc.slot_ids[b] = 7;
        pkt.slot_ids[b] = 7;
        pkt.row_off[b] = 0;
        pkt.slot_dk[b] = K; // host requested fixed layout

        for (int j = 0; j < 4; ++j) {
            dc.out_draft_ids[b][j] = rand_tok(rng, vocab, true);
            dc.out_draft_probs[b][j] = p01(rng);
        }
        // choose p0
        const int pcase = std::uniform_int_distribution<int>(0, 7)(rng);
        if (pcase == 0) dc.out_draft_probs[b][0] = std::numeric_limits<float>::quiet_NaN();
        else if (pcase == 1) dc.out_draft_probs[b][0] = std::numeric_limits<float>::infinity();
        else if (pcase == 2) dc.out_draft_probs[b][0] = -std::numeric_limits<float>::infinity();
        else if (pcase == 3) dc.out_draft_probs[b][0] = mtp_prob_max;

        // Splice
        const bool splice_wins = (K >= 2) && ((iter % 5) == 0);
        const int k_sp = splice_wins ? std::uniform_int_distribution<int>(2, K)(rng) : 0;
        int32_t splice_ids[4] = {-1,-1,-1,-1};
        for (int j = 0; j < 4; ++j) splice_ids[j] = rand_tok(rng, vocab, false);

        // Trie candidate (barrier-truncated).
        int trie_k_barriered = 0;
        int32_t trie_ids_barriered[4] = {-1,-1,-1,-1};
        const bool trie_fusion_enabled = (iter % 3) != 0;
        if (trie_fusion_enabled && !splice_wins) {
            const int k_raw = std::uniform_int_distribution<int>(0, K)(rng);
            int32_t raw[4] = {-1,-1,-1,-1};
            for (int j = 0; j < k_raw; ++j) raw[j] = rand_tok(rng, vocab, true);
            int k_ok = k_raw;
            for (int j = 0; j < k_raw; ++j) {
                const int64_t tid = static_cast<int64_t>(raw[j]);
                if (tid == 11 || tid == 12 || tid == 16) { k_ok = j; break; }
            }
            trie_k_barriered = k_ok;
            for (int j = 0; j < k_ok; ++j) trie_ids_barriered[j] = raw[j];
        }

        // Legacy oracle.
        const LegacyOutcome lo = legacy_cascade_one(
            K, vocab, k_sp, splice_ids,
            dc.n_emit[b], dc.want_k[b], dc.out_draft_ids[b],
            dc.out_draft_probs[b][0], trie_fusion_enabled,
            trie_k_barriered, trie_ids_barriered, mtp_prob_max);

        // New helper path via pack_verify_draft_slot_live.
        hf::nemochonk::w135c::LivePhaseArgs a{};
        a.splice = (k_sp >= 2); // splice armed (as engine would)
        a.sp.valid = true;
        a.sp.B = B;
        a.sp.keep_shape = false;
        a.sp.slot_ids[b] = 7;
        for (int j = 0; j < 4; ++j) a.sp.suffix_ids[b][j] = splice_ids[j];
        a.sp.suffix_k[b] = static_cast<int32_t>(k_sp);
        a.sp.trie_fusion = trie_fusion_enabled;
        a.sp.trie_mtp_prob_max = mtp_prob_max;
        a.sp.trie_k[b] = static_cast<int32_t>(trie_k_barriered);
        for (int j = 0; j < trie_k_barriered; ++j) a.sp.trie_ids[b][j] = trie_ids_barriered[j];

        hf::nemochonk::w135c::pack_verify_draft_slot_live(pkt, dc, b, K, vocab, a, k_sp);

        // Compare.
        CHECK(pkt.slot_dk[b] == lo.dk_eff, "pack_verify_draft_slot_live dk_eff mismatch");
        for (int j = 0; j < lo.dk_eff && j < 4; ++j) {
            CHECK(pkt.verify_draft_ids[pkt.row_off[b] + j] == lo.ids[j], "packed verify_draft_ids mismatch");
            CHECK(pkt.token_ids[pkt.row_off[b] + j + 1] == lo.ids[j], "packed token_ids mismatch");
        }

        // Also verify the decision helper alone.
        const NewOutcome no = new_helper_one(
            K, vocab, k_sp, splice_ids,
            dc.n_emit[b], dc.want_k[b], dc.out_draft_ids[b],
            dc.out_draft_probs[b][0], trie_fusion_enabled,
            trie_k_barriered, trie_ids_barriered, mtp_prob_max);
        CHECK(no.dk_eff == lo.dk_eff, "helper dk_eff mismatch");
        CHECK(no.trie_use == lo.trie_use, "helper trie_use mismatch");
        CHECK(no.mtp_highconf_skip == lo.mtp_highconf_skip, "helper mtp_highconf_skip mismatch");

        ++checked;
    }
    std::fprintf(stderr, "W137-B pack_verify_draft_slot_live parity checks: %d\n", checked);
}

static void test_nan_inf_fail_closed() {
    // Explicit NaN/Inf p0 cases: must NOT trigger highconf skip (isfinite is false).
    const int32_t mtp_ids[4] = {10, 20, 30, 40};
    const int32_t trie_ids[4] = {1, 2, 3, 4};
    const float bads[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::signaling_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (float p0 : bads) {
        auto pick = hf::nemochonk::w135c::decide_trie_fusion(true, 2, p0, 4, 0.75f);
        CHECK(!pick.mtp_highconf_skip, "NaN/Inf p0 must not trigger mtp_highconf_skip");
        CHECK(pick.use_trie, "NaN/Inf p0 must allow trie (fail-closed to not-skipping-trie gate)");
        CHECK(pick.trie_use == 2, "trie_use should be min(trie_k,k_mtp)");

        const NewOutcome no = new_helper_one(4, 1000, 0, mtp_ids, 4, 4, mtp_ids, p0, true, 2, trie_ids, 0.75f);
        CHECK(!no.mtp_highconf_skip, "NaN/Inf outcome mtp_highconf_skip must be false");
        CHECK(no.trie_use == 2, "NaN/Inf outcome trie_use mismatch");
        CHECK(no.ids[0] == 1 && no.ids[1] == 2 && no.ids[2] == 30 && no.ids[3] == 40,
              "NaN/Inf should use trie front + MTP padding");
    }
    // Finite high-conf should skip.
    auto pick_hi = hf::nemochonk::w135c::decide_trie_fusion(true, 2, 0.75f, 4, 0.75f);
    CHECK(pick_hi.mtp_highconf_skip, "p0==mtp_prob_max must trigger highconf skip");
    CHECK(!pick_hi.use_trie, "highconf skip must not use trie");
    auto pick_lo = hf::nemochonk::w135c::decide_trie_fusion(true, 2, 0.7499f, 4, 0.75f);
    CHECK(!pick_lo.mtp_highconf_skip, "p0 below threshold must not skip");
    CHECK(pick_lo.use_trie, "p0 below threshold must use trie");
}

static void test_phase_barrier_on_trie_tokens() {
    // The server applies apply_speculative_phase_barrier before publishing trie candidates.
    // Verify barrier truncates before <think>(11) / </think>(12) / eos(16).
    // The helper receives the already-truncated candidate; parity must hold.
    const int32_t mtp_ids[4] = {100, 101, 102, 103};
    const int32_t raw[] = {5, 11, 7, 8}; // contains <think> at pos 1 -> barrier truncates to 1
    int32_t truncated[4] = {};
    const int k_raw = 4;
    int k_ok = k_raw;
    for (int j = 0; j < k_raw; ++j) {
        const int64_t tid = static_cast<int64_t>(raw[j]);
        if (tid == 11 || tid == 12 || tid == 16) { k_ok = j; break; }
    }
    for (int j = 0; j < k_ok; ++j) truncated[j] = raw[j];
    CHECK(k_ok == 1, "barrier should truncate before <think>");

    const NewOutcome no = new_helper_one(4, 1000, 0, mtp_ids, 4, 4, mtp_ids, 0.1f, true, k_ok, truncated, 0.75f);
    CHECK(no.trie_use == 1, "barrier-truncated trie should use 1 token");
    CHECK(no.ids[0] == 5 && no.ids[1] == 101 && no.ids[2] == 102 && no.ids[3] == 103,
          "trie front + MTP padding after barrier");

    // </think> case
    const int32_t raw2[] = {9, 12, 50, 51};
    int k_ok2 = 4;
    for (int j = 0; j < 4; ++j) { int64_t tid = raw2[j]; if (tid == 11 || tid == 12 || tid == 16) { k_ok2 = j; break; } }
    int32_t trunc2[4] = {};
    for (int j = 0; j < k_ok2; ++j) trunc2[j] = raw2[j];
    CHECK(k_ok2 == 1, "barrier should truncate before </think>");
    const NewOutcome no2 = new_helper_one(4, 1000, 0, mtp_ids, 4, 4, mtp_ids, 0.1f, true, k_ok2, trunc2, 0.75f);
    CHECK(no2.ids[0] == 9 && no2.ids[1] == 101, "think-close barrier parity");
}

} // namespace

int main() {
    test_settings_registry_unique();
    test_nan_inf_fail_closed();
    test_phase_barrier_on_trie_tokens();
    test_random_parity_20k();
    test_pack_verify_draft_slot_live_parity();
    if (g_fail == 0) {
        std::fprintf(stderr, "PASS: test_w137_b_zero_sync_trie_fusion_cpu (all checks passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: %d checks failed\n", g_fail);
    return 1;
}
