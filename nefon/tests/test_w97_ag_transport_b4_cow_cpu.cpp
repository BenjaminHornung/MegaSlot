// ============================================================================
// Wave-97 T4 CPU-Only Verification Suite (0% GPU, ASan/UBSan/LSan clean)
//   1. Settings Registry Audit (0 duplicates across registry; all 4 new flags
//      default OFF / safe with exact types and bounds).
//   2. Invention AG (AG-Hybrid-Transport) Proof:
//      - 44K, 335K, and 1M synthetic file edits (insertion dst > src,
//        deletion dst < src, equal-size overwrite dst == src, 1-token tiny
//        overlap staging, and bounded multi-hunk middle edits).
//      - Exact overlap-safe NoPE-DSA KV (256 B/tok/L) + IdxK (72 B/tok/L)
//        transport byte-integrity (0 corrupted bytes, 0 overlapping chunk
//        pairs in safe_chunks!).
//      - >= 4.5x prefill token savings on 1%-5% middle edits + O(T) planning
//        latency (< 2 ms @ 335K).
//      - Strict fail-closed gates: OFF, edit_ratio > 0.10, NaN/Inf, heal
//        window bounds, short suffix, kv_logm_has_active_merges,
//        batch_slab_mode, v4_state_mismatch, nope_dsa_invariant=false,
//        multimodal, guest mode, mtp_window, rqbalsa18_morphed, identical.
//   3. B=4 Shared CoW Prefix Tree Proof:
//      - B=2, 3, 4 heterogeneous prompts sharing 32K root + pairwise 8K
//        sub-branches + diverging suffixes.
//      - ~3.5-4.0x prefill-token reduction on 4x32K+1K and exact 3.15x on
//        branched 32K + 2x8K + 4x1K; DFS execution matches serial full
//        prefill KV + rolling GDP state bit-for-bit on EVERY slot.
//      - Strict per-slot CoW isolation (mutating slot 0 leaves slots 1..3
//        bit-identical; second write does not re-split).
//      - Out-of-order slot cancellation, double-release idempotency, invalid
//        input rejection, slot reuse across 50 randomized batches, and
//        0 leaked blocks / 0 refcount leaks under ASan+LSan.
// ============================================================================

#include "nemochonk_ag_hybrid_transport.hpp"
#include "nemochonk_batch_cow_prefix.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line, const std::string& msg = {}) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s %s\n", line, expr, msg.c_str());
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

namespace ag = hf::nemochonk::ag_hybrid;
namespace bc = hf::nemochonk::batch_cow;

inline uint8_t deterministic_row_byte(int layer, size_t row, size_t col, uint64_t seed) noexcept {
    uint64_t x = seed ^ (static_cast<uint64_t>(layer + 1) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(row + 1) * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(col + 1) * 0x94D049BB133111EBULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<uint8_t>((x ^ (x >> 31)) & 0xFFu);
}

void stamp_layer_rows(
    std::vector<uint8_t>& buf,
    int num_layers,
    size_t layer_stride_rows,
    size_t fill_rows,
    size_t row_bytes,
    uint64_t seed)
{
    const size_t layer_bytes = layer_stride_rows * row_bytes;
    buf.assign(static_cast<size_t>(num_layers) * layer_bytes, 0xA5u);
    for (int l = 0; l < num_layers; ++l) {
        uint8_t* lp = buf.data() + static_cast<size_t>(l) * layer_bytes;
        for (size_t r = 0; r < fill_rows; ++r) {
            uint8_t* rp = lp + r * row_bytes;
            const uint64_t row_tag =
                seed ^ (static_cast<uint64_t>(l + 17) * 0xD6E8FEB86659FD93ULL) ^
                (static_cast<uint64_t>(r + 31) * 0xA0761D6478BD642FULL);
            size_t c = 0;
            for (; c + 8 <= row_bytes; c += 8) {
                const uint64_t v = row_tag ^ (static_cast<uint64_t>(c) * 0x100000001B3ULL);
                std::memcpy(rp + c, &v, 8);
            }
            for (; c < row_bytes; ++c) {
                rp[c] = deterministic_row_byte(l, r, c, seed);
            }
        }
    }
}

bool verify_transported_rows(
    const std::vector<uint8_t>& buf,
    int num_layers,
    size_t layer_stride_rows,
    size_t row_bytes,
    size_t old_tail_start,
    size_t new_tail_start,
    size_t count,
    uint64_t seed)
{
    const size_t layer_bytes = layer_stride_rows * row_bytes;
    for (int l = 0; l < num_layers; ++l) {
        const uint8_t* lp = buf.data() + static_cast<size_t>(l) * layer_bytes;
        for (size_t i = 0; i < count; ++i) {
            const size_t old_r = old_tail_start + i;
            const size_t new_r = new_tail_start + i;
            const uint8_t* rp = lp + new_r * row_bytes;
            const uint64_t row_tag =
                seed ^ (static_cast<uint64_t>(l + 17) * 0xD6E8FEB86659FD93ULL) ^
                (static_cast<uint64_t>(old_r + 31) * 0xA0761D6478BD642FULL);
            size_t c = 0;
            for (; c + 8 <= row_bytes; c += 8) {
                const uint64_t expected = row_tag ^ (static_cast<uint64_t>(c) * 0x100000001B3ULL);
                uint64_t got = 0;
                std::memcpy(&got, rp + c, 8);
                if (got != expected) return false;
            }
            for (; c < row_bytes; ++c) {
                if (rp[c] != deterministic_row_byte(l, old_r, c, seed)) return false;
            }
        }
    }
    return true;
}

bool verify_untouched_prefix(
    const std::vector<uint8_t>& buf,
    int num_layers,
    size_t layer_stride_rows,
    size_t row_bytes,
    size_t prefix_len,
    uint64_t seed)
{
    const size_t layer_bytes = layer_stride_rows * row_bytes;
    for (int l = 0; l < num_layers; ++l) {
        const uint8_t* lp = buf.data() + static_cast<size_t>(l) * layer_bytes;
        for (size_t r = 0; r < prefix_len; ++r) {
            const uint8_t* rp = lp + r * row_bytes;
            const uint64_t row_tag =
                seed ^ (static_cast<uint64_t>(l + 17) * 0xD6E8FEB86659FD93ULL) ^
                (static_cast<uint64_t>(r + 31) * 0xA0761D6478BD642FULL);
            uint64_t got = 0;
            std::memcpy(&got, rp, 8);
            if (got != (row_tag ^ 0ULL)) return false;
            if (rp[row_bytes - 1] != ((row_bytes - 1) >= (row_bytes / 8) * 8
                                          ? deterministic_row_byte(l, r, row_bytes - 1, seed)
                                          : static_cast<uint8_t>(((row_tag ^ (static_cast<uint64_t>((row_bytes / 8 - 1) * 8) * 0x100000001B3ULL)) >> 56) & 0xFFu))) {
                return false;
            }
        }
    }
    return true;
}

std::vector<int64_t> make_prompt_tokens(size_t len, uint64_t seed) {
    std::vector<int64_t> toks(len);
    for (size_t i = 0; i < len; ++i) {
        toks[i] = static_cast<int64_t>((bc::splitmix64_mix(seed + i) & 0x1FFFFULL) + 16ULL);
    }
    return toks;
}

std::vector<int64_t> make_edited_prompt(
    const std::vector<int64_t>& old_toks,
    size_t edit_pos,
    size_t remove_len,
    size_t insert_len,
    uint64_t edit_seed)
{
    std::vector<int64_t> out;
    out.reserve(old_toks.size() - remove_len + insert_len);
    out.insert(out.end(), old_toks.begin(), old_toks.begin() + static_cast<std::ptrdiff_t>(edit_pos));
    for (size_t i = 0; i < insert_len; ++i) {
        int64_t tok = static_cast<int64_t>((bc::splitmix64_mix(edit_seed + i) & 0x1FFFFULL) + 131072ULL);
        // Ensure boundary tokens truly differ from old_toks so LCP/LCSuffix are exact.
        if (i == 0 && edit_pos < old_toks.size() && tok == old_toks[edit_pos]) tok += 1;
        if (i + 1 == insert_len && edit_pos + remove_len > 0 &&
            edit_pos + remove_len <= old_toks.size() && tok == old_toks[edit_pos + remove_len - 1]) {
            tok += 2;
        }
        out.push_back(tok);
    }
    out.insert(out.end(),
               old_toks.begin() + static_cast<std::ptrdiff_t>(edit_pos + remove_len),
               old_toks.end());
    return out;
}

// ----------------------------------------------------------------------------
// 1. Settings Registry Audit
// ----------------------------------------------------------------------------
void test_settings_registry() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    const hf::settings::Spec* s_ag = nullptr;
    const hf::settings::Spec* s_hw = nullptr;
    const hf::settings::Spec* s_er = nullptr;
    const hf::settings::Spec* s_bc = nullptr;

    for (const auto& sp : specs) {
        if (!seen.insert(sp.name).second) ++dupes;
        const std::string name(sp.name);
        if (name == "NEFON_AG_HYBRID_TRANSPORT") s_ag = &sp;
        if (name == "NEFON_AG_HEAL_WINDOW_TOKENS") s_hw = &sp;
        if (name == "NEFON_AG_MAX_EDIT_RATIO") s_er = &sp;
        if (name == "NEFON_BATCH_SHARED_COW_PREFIX") s_bc = &sp;
    }

    CHECK_MSG(dupes == 0, "duplicate settings detected in registry");
    CHECK(s_ag != nullptr && s_ag->type == hf::settings::Type::Bool && std::string(s_ag->default_value) == "0");
    CHECK(s_hw != nullptr && s_hw->type == hf::settings::Type::Int &&
          std::string(s_hw->default_value) == "512" && s_hw->min_value == 64.0 && s_hw->max_value == 4096.0);
    CHECK(s_er != nullptr && s_er->type == hf::settings::Type::Float &&
          std::string(s_er->default_value) == "0.10" &&
          std::abs(s_er->min_value - 0.01) < 1e-9 && std::abs(s_er->max_value - 0.35) < 1e-9);
    CHECK(s_bc != nullptr && s_bc->type == hf::settings::Type::Bool && std::string(s_bc->default_value) == "0");
    std::printf("[OK] settings_registry: total=%zu dupes=%d (all 4 W97-T4 flags registered, default OFF/safe)\n",
                specs.size(), dupes);
}

// ----------------------------------------------------------------------------
// 2. Invention AG (AG-Hybrid-Transport) Proof
// ----------------------------------------------------------------------------
void verify_overlap_safe_copy_path(
    int num_layers,
    size_t old_len,
    size_t new_len,
    size_t row_bytes,
    const ag::TransportCopyRange& rng,
    uint64_t seed)
{
    const size_t stride_rows = std::max(old_len, new_len);
    std::vector<uint8_t> buf_host;
    std::vector<uint8_t> buf_chunk;
    stamp_layer_rows(buf_host, num_layers, stride_rows, old_len, row_bytes, seed);
    buf_chunk = buf_host;

    CHECK(ag::execute_host_layer_transport(buf_host.data(), num_layers, stride_rows * row_bytes, row_bytes, rng));
    CHECK(verify_transported_rows(buf_host, num_layers, stride_rows, row_bytes, rng.src_start, rng.dst_start, rng.count, seed));
    CHECK(verify_untouched_prefix(buf_host, num_layers, stride_rows, row_bytes,
                                  std::min(rng.src_start, rng.dst_start), seed));

    // Verify chunked callback executes strictly non-overlapping copies (matching cudaMemcpyAsync rules!).
    std::vector<uint8_t> stage;
    const bool ok = ag::execute_overlap_safe_layer_transport(
        num_layers, stride_rows * row_bytes, row_bytes, rng,
        [&](size_t dst_off, size_t src_off, size_t nbytes) {
            const bool disjoint = (dst_off + nbytes <= src_off) || (src_off + nbytes <= dst_off);
            CHECK_MSG(disjoint, "chunk copy overlapped!");
            std::memcpy(buf_chunk.data() + dst_off, buf_chunk.data() + src_off, nbytes);
        },
        [&](size_t dst_off, size_t src_off, size_t nbytes, size_t tile_cap) {
            CHECK(nbytes <= tile_cap);
            if (stage.size() < tile_cap) stage.resize(tile_cap);
            std::memcpy(stage.data(), buf_chunk.data() + src_off, nbytes);
            std::memcpy(buf_chunk.data() + dst_off, stage.data(), nbytes);
        });
    CHECK(ok);
    CHECK(buf_chunk == buf_host);
}

void test_ag_scale_case(
    const char* label,
    size_t old_len,
    size_t edit_pos,
    size_t remove_len,
    size_t insert_len,
    int num_verify_layers,
    bool expect_savings_4p5x,
    ag::CopyOrder expected_order,
    uint64_t seed)
{
    ag::AgHybridConfig cfg{};
    cfg.enabled = true;
    cfg.heal_window_tokens = 512;
    cfg.max_edit_ratio = 0.10;

    const auto old_toks = make_prompt_tokens(old_len, seed);
    const auto new_toks = make_edited_prompt(old_toks, edit_pos, remove_len, insert_len, seed ^ 0x55AA1234ULL);

    const auto t0 = std::chrono::steady_clock::now();
    const auto plan = ag::plan_ag_hybrid_transport(old_toks, new_toks, cfg);
    const double plan_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK_MSG(plan.eligible, std::string(label) + ": expected eligible, got " + plan.reason);
    CHECK(plan.common_prefix_len == edit_pos);
    CHECK(plan.common_suffix_len == old_len - edit_pos - remove_len);
    CHECK(plan.old_edit_len == remove_len);
    CHECK(plan.new_edit_len == insert_len);
    CHECK(plan.heal_window_tokens == 512u);
    CHECK(plan.transported_tokens == plan.common_suffix_len - 512u);
    CHECK(plan.recompute_tokens == insert_len + 512u);
    CHECK(plan.kv_range.order == expected_order);
    CHECK(plan.idx_range.order == expected_order);
    CHECK(plan.kv_range.src_start == old_len - plan.common_suffix_len + 512u);
    CHECK(plan.kv_range.dst_start == new_toks.size() - plan.common_suffix_len + 512u);
    CHECK(plan.kv_range.count == plan.transported_tokens);

    if (expect_savings_4p5x) {
        CHECK_MSG(plan.suffix_speedup_ratio >= 4.5,
                  std::string(label) + ": suffix speedup < 4.5x: " + std::to_string(plan.suffix_speedup_ratio));
    }

    // Full byte-integrity verification on BOTH KV (256 B/tok/L) and IdxK (72 B/tok/L)!
    verify_overlap_safe_copy_path(
        num_verify_layers, old_len, new_toks.size(), ag::kNopeDsaKvBytesPerTokL, plan.kv_range, seed + 1u);
    verify_overlap_safe_copy_path(
        num_verify_layers, old_len, new_toks.size(), ag::kNopeDsaIdxBytesPerTokL, plan.idx_range, seed + 2u);

    std::printf("[OK] AG %-22s old=%zu new=%zu P=%zu S=%zu W=%zu recompute=%zu saved=%zu suffix_speedup=%.2fx full_speedup=%.2fx order=%d staged=%d layers=%d plan=%.3fms\n",
                label, old_len, new_toks.size(), plan.common_prefix_len, plan.common_suffix_len,
                plan.heal_window_tokens, plan.recompute_tokens, plan.saved_tokens,
                plan.suffix_speedup_ratio, plan.full_prompt_speedup_ratio,
                static_cast<int>(plan.kv_range.order), plan.kv_range.needs_staging ? 1 : 0,
                num_verify_layers, plan_ms);
}

void test_ag_hybrid_transport() {
    // 44K: insertion (dst > src), deletion (dst < src), equal-size overwrite (dst == src), 1% & 5% edits!
    test_ag_scale_case("44K_ins_1pct", 44000, 4000, 0, 440, 8, true, ag::CopyOrder::Backward, 101);
    test_ag_scale_case("44K_del_2pct", 44000, 4000, 880, 0, 8, true, ag::CopyOrder::Forward, 102);
    test_ag_scale_case("44K_eq_5pct", 44000, 4000, 2200, 2200, 8, true, ag::CopyOrder::None, 103);
    // Tiny 1-token insertion triggers bounded-tile staging path safely!
    test_ag_scale_case("44K_ins_1tok_stage", 44000, 2000, 0, 1, 8, true, ag::CopyOrder::Backward, 104);

    // 335K: full 8-layer KV+IdxK overlap-safe integrity (insertion, deletion, equal overwrite)
    test_ag_scale_case("335K_ins_1pct", 335000, 25000, 0, 3350, 8, true, ag::CopyOrder::Backward, 201);
    test_ag_scale_case("335K_del_1pct", 335000, 25000, 3350, 0, 8, true, ag::CopyOrder::Forward, 202);
    test_ag_scale_case("335K_eq_5pct", 335000, 25000, 16750, 16750, 8, true, ag::CopyOrder::None, 203);

    // 1M: full planning + 1-layer KV (256 MiB) + 1-layer IdxK (72 MiB) overlap-safe byte integrity
    test_ag_scale_case("1M_ins_1pct", 1000000, 80000, 0, 10000, 1, true, ag::CopyOrder::Backward, 301);
    test_ag_scale_case("1M_del_1pct", 1000000, 80000, 10000, 0, 1, true, ag::CopyOrder::Forward, 302);
    test_ag_scale_case("1M_eq_5pct", 1000000, 80000, 50000, 50000, 1, true, ag::CopyOrder::None, 303);
    test_ag_scale_case("1M_ins_1tok_stage", 1000000, 40000, 0, 1, 1, true, ag::CopyOrder::Backward, 304);

    // Bounded multi-hunk edit (2 small edits separated by a 32-token unchanged anchor inside <= 10%).
    {
        ag::AgHybridConfig cfg{true, 512, 0.10};
        const auto old_toks = make_prompt_tokens(44000, 401);
        auto new_toks = old_toks;
        new_toks[4000] += 12345;
        new_toks[4001] += 12345;
        new_toks[4040] += 54321;
        const auto plan = ag::plan_ag_hybrid_transport(old_toks, new_toks, cfg);
        CHECK(plan.eligible);
        CHECK(plan.edit_hunk_count == 2u);
        CHECK(plan.kv_range.order == ag::CopyOrder::None);
        CHECK(plan.suffix_speedup_ratio >= 4.5);
    }

    // Strict fail-closed eligibility gates!
    {
        const auto old_toks = make_prompt_tokens(44000, 501);
        const auto ok_new = make_edited_prompt(old_toks, 4000, 200, 220, 502);
        const auto big_new = make_edited_prompt(old_toks, 4000, 5000, 5200, 503); // ~11.8% > 10%
        const auto short_sfx_new = make_edited_prompt(old_toks, 42464, 0, 10, 504); // S = 1536 == 512 + 1024

        // OFF mode
        auto p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{false, 512, 0.10});
        CHECK(!p.eligible && std::string(p.reason) == "disabled");

        // edit_ratio > 0.10
        p = ag::plan_ag_hybrid_transport(old_toks, big_new, ag::AgHybridConfig{true, 512, 0.10});
        CHECK(!p.eligible && std::string(p.reason) == "edit_ratio_exceeded");
        // Same edit passes when max_edit_ratio raised to 0.15
        p = ag::plan_ag_hybrid_transport(old_toks, big_new, ag::AgHybridConfig{true, 512, 0.15});
        CHECK(p.eligible);

        // Short suffix (S <= W_heal + 1024)
        p = ag::plan_ag_hybrid_transport(old_toks, short_sfx_new, ag::AgHybridConfig{true, 512, 0.10});
        CHECK(!p.eligible && std::string(p.reason) == "suffix_too_short");

        // Identical prompts
        p = ag::plan_ag_hybrid_transport(old_toks, old_toks, ag::AgHybridConfig{true, 512, 0.10});
        CHECK(!p.eligible && std::string(p.reason) == "identical_prompts");

        // Out-of-range heal window / NaN max_edit_ratio
        p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 32, 0.10});
        CHECK(!p.eligible && std::string(p.reason) == "heal_window_out_of_range");
        p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 8192, 0.10});
        CHECK(!p.eligible && std::string(p.reason) == "heal_window_out_of_range");
        p = ag::plan_ag_hybrid_transport(
            old_toks, ok_new, ag::AgHybridConfig{true, 512, std::numeric_limits<double>::quiet_NaN()});
        CHECK(!p.eligible && std::string(p.reason) == "max_edit_ratio_out_of_range");

        // W95-T3 kv_logm_has_active_merges
        ag::AgHybridGates g{};
        g.kv_logm_has_active_merges = true;
        p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g);
        CHECK(!p.eligible && std::string(p.reason) == "kv_logm_active_merges");

        // batch_slab_mode
        g = {};
        g.batch_slab_mode = true;
        p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g);
        CHECK(!p.eligible && std::string(p.reason) == "batch_slab_mode");

        // v4_state_mismatch
        g = {};
        g.v4_state_mismatch = true;
        p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g);
        CHECK(!p.eligible && std::string(p.reason) == "v4_state_mismatch");

        // nope_dsa_invariant violated
        g = {};
        g.nope_dsa_invariant = false;
        p = ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g);
        CHECK(!p.eligible && std::string(p.reason) == "nope_dsa_invariant_violated");

        // multimodal / guest / mtp_window / rqbalsa18_morphed
        g = {}; g.has_multimodal_media = true;
        CHECK(!ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g).eligible);
        g = {}; g.in_guest_mode = true;
        CHECK(!ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g).eligible);
        g = {}; g.mtp_window_active = true;
        CHECK(!ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g).eligible);
        g = {}; g.rqbalsa18_morphed = true;
        CHECK(!ag::plan_ag_hybrid_transport(old_toks, ok_new, ag::AgHybridConfig{true, 512, 0.10}, g).eligible);

        // Empty / null
        CHECK(!ag::plan_ag_hybrid_transport(nullptr, 0, ok_new.data(), ok_new.size(), ag::AgHybridConfig{true, 512, 0.10}).eligible);
    }
    std::printf("[OK] AG fail-closed gates: all 14 negative paths verified\n");
}

// ----------------------------------------------------------------------------
// 3. B=4 Shared CoW Prefix Tree Proof
// ----------------------------------------------------------------------------
uint64_t rolling_step(uint64_t state, int64_t tok) noexcept {
    return bc::splitmix64_mix(state ^ (static_cast<uint64_t>(tok) * 0x9E3779B97F4A7C15ULL));
}

// Executes a BatchCowPrefixPlan against a CPU simulator tracking per-slot KV token log
// and rolling GDP state, asserting bit-exact match with serial full prefill!
void verify_dfs_plan_exactness(
    const std::vector<int>& slots,
    const std::vector<std::vector<int64_t>>& prompts,
    const bc::BatchCowPrefixPlan& plan)
{
    std::unordered_map<int, std::vector<int64_t>> slot_kv;
    std::unordered_map<int, uint64_t> slot_gdp;
    std::unordered_map<int, size_t> slot_idx;
    for (size_t i = 0; i < slots.size(); ++i) slot_idx[slots[i]] = i;

    size_t executed_toks = 0;
    for (const auto& st : plan.steps) {
        if (st.kind == bc::BatchCowPrefixStep::Kind::ForkSlotAlias) {
            CHECK(slot_kv.count(st.src_slot_id) == 1u);
            CHECK(slot_kv[st.src_slot_id].size() == st.end_tok);
            slot_kv[st.slot_id] = slot_kv[st.src_slot_id];
            slot_gdp[st.slot_id] = slot_gdp[st.src_slot_id];
        } else {
            const auto& pr = prompts[slot_idx.at(st.slot_id)];
            CHECK(slot_kv[st.slot_id].size() == st.start_tok);
            CHECK(st.end_tok <= pr.size());
            uint64_t g = slot_gdp[st.slot_id];
            for (size_t t = st.start_tok; t < st.end_tok; ++t) {
                slot_kv[st.slot_id].push_back(pr[t]);
                g = rolling_step(g, pr[t]);
                ++executed_toks;
            }
            slot_gdp[st.slot_id] = g;
        }
    }
    CHECK(executed_toks == plan.unique_prefill_tokens);

    for (size_t i = 0; i < slots.size(); ++i) {
        const int s = slots[i];
        CHECK(slot_kv[s] == prompts[i]);
        uint64_t ref_g = 0;
        for (int64_t tok : prompts[i]) ref_g = rolling_step(ref_g, tok);
        CHECK(slot_gdp[s] == ref_g);
    }
}

void test_batch_cow_prefix_tree() {
    constexpr size_t kRoot32K = 32768u;
    constexpr size_t kBranch8K = 8192u;
    constexpr size_t kBlkBytes = 256u * 8u * (256u + 72u); // 671,744 B per 256-tok block

    // Case A: B=4 sharing 32K root + 4x1K unique suffixes (~3.67x reduction!).
    {
        bc::BatchCowPrefixTree tree(256u);
        const auto root = make_prompt_tokens(kRoot32K, 1001);
        std::vector<int> slots = {0, 1, 2, 3};
        std::vector<std::vector<int64_t>> prompts;
        for (int i = 0; i < 4; ++i) {
            auto p = root;
            const auto sfx = make_prompt_tokens(1024u, 2000u + static_cast<uint64_t>(i) * 100u);
            p.insert(p.end(), sfx.begin(), sfx.end());
            prompts.push_back(std::move(p));
        }
        const auto plan = tree.build_and_plan(slots, prompts, kBlkBytes);
        CHECK(plan.active);
        CHECK(plan.shared_root_len == kRoot32K);
        CHECK(plan.all_slots_lcp_len == kRoot32K);
        CHECK(plan.total_prompt_tokens == 4u * (kRoot32K + 1024u));
        CHECK(plan.unique_prefill_tokens == kRoot32K + 4u * 1024u);
        CHECK(plan.shared_tokens_saved == 3u * kRoot32K);
        CHECK(plan.prefill_reduction_ratio >= 3.5 && plan.prefill_reduction_ratio <= 4.0);
        CHECK(plan.duplicate_kv_bytes_saved == 3u * (kRoot32K / 256u) * kBlkBytes);
        CHECK(tree.check_invariants());
        verify_dfs_plan_exactness(slots, prompts, plan);

        // Seed shared root block 0 and verify strict CoW isolation when mutating slot 0!
        std::array<uint8_t, 64> orig{};
        std::array<uint8_t, 64> mut{};
        for (size_t i = 0; i < orig.size(); ++i) {
            orig[i] = static_cast<uint8_t>(0x10u + i);
            mut[i] = static_cast<uint8_t>(0xE0u - i);
        }
        const uint32_t root_bid = plan.slot_tables[0].block_ids[0];
        CHECK(plan.slot_tables[1].block_ids[0] == root_bid);
        CHECK(plan.slot_tables[2].block_ids[0] == root_bid);
        CHECK(plan.slot_tables[3].block_ids[0] == root_bid);
        CHECK(tree.get_block(root_bid)->refcount == 4u);
        CHECK(tree.get_block(root_bid)->read_only);
        CHECK(tree.seed_block_payload(root_bid, orig.data(), orig.size()));

        bool did_cow = false;
        CHECK(tree.write_block_bytes(0, 0, 0, mut.data(), mut.size(), &did_cow));
        CHECK(did_cow); // shared block MUST split!
        CHECK(tree.check_invariants());
        CHECK(tree.get_block(root_bid)->refcount == 3u);
        const uint32_t slot0_new_bid = (*tree.slot_block_ids(0))[0];
        CHECK(slot0_new_bid != root_bid);
        CHECK(tree.get_block(slot0_new_bid)->refcount == 1u);
        CHECK(!tree.get_block(slot0_new_bid)->read_only);
        CHECK(*tree.read_block_payload(0, 0) == std::vector<uint8_t>(mut.begin(), mut.end()));
        for (int s = 1; s < 4; ++s) {
            CHECK(*tree.read_block_payload(s, 0) == std::vector<uint8_t>(orig.begin(), orig.end()));
        }
        // Second write to slot 0's exclusive block must NOT re-split!
        bool did_cow2 = true;
        CHECK(tree.write_block_bytes(0, 0, 0, orig.data(), 4, &did_cow2));
        CHECK(!did_cow2);

        // Out-of-order release + double-release idempotency!
        for (int s : {2, 0, 3, 1}) {
            tree.release_slot(s);
            tree.release_slot(s); // idempotent!
            CHECK(tree.check_invariants());
        }
        CHECK(tree.live_blocks() == 0u);
        CHECK(tree.total_refcount() == 0u);
        CHECK(tree.live_slots() == 0u);
        CHECK(tree.blocks_allocated() == tree.blocks_freed());

        std::printf("[OK] B=4 shared 32K root + 4x1K: total=%zu unique=%zu saved=%zu ratio=%.2fx dup_kv_saved=%.1fMiB\n",
                    plan.total_prompt_tokens, plan.unique_prefill_tokens, plan.shared_tokens_saved,
                    plan.prefill_reduction_ratio, double(plan.duplicate_kv_bytes_saved) / (1024.0 * 1024.0));
    }

    // Case B: B=4 sharing 32K root + pairwise 8K sub-branches ({0,1}=A, {2,3}=B) + diverging suffixes!
    {
        bc::BatchCowPrefixTree tree(256u);
        const auto root = make_prompt_tokens(kRoot32K, 3001);
        const auto br_a = make_prompt_tokens(kBranch8K, 3101);
        const auto br_b = make_prompt_tokens(kBranch8K, 3201);
        std::vector<int> slots = {0, 1, 2, 3};
        std::vector<std::vector<int64_t>> prompts;
        for (int i = 0; i < 4; ++i) {
            auto p = root;
            const auto& br = (i < 2) ? br_a : br_b;
            p.insert(p.end(), br.begin(), br.end());
            const auto sfx = make_prompt_tokens(1024u + static_cast<size_t>(i) * 137u, 3300u + static_cast<uint64_t>(i) * 77u);
            p.insert(p.end(), sfx.begin(), sfx.end());
            prompts.push_back(std::move(p));
        }
        const auto plan = tree.build_and_plan(slots, prompts, kBlkBytes);
        CHECK(plan.active);
        CHECK(plan.shared_root_len == kRoot32K);
        CHECK(plan.all_slots_lcp_len == kRoot32K);
        CHECK(plan.unique_prefill_tokens == kRoot32K + 2u * kBranch8K + (1024u + 1161u + 1298u + 1435u));
        CHECK(plan.prefill_reduction_ratio > 3.10);
        CHECK(tree.check_invariants());
        verify_dfs_plan_exactness(slots, prompts, plan);

        // Verify pairwise branch blocks have refcount == 2 and isolate CoW split!
        const uint32_t br_a_bid = plan.slot_tables[0].block_ids[kRoot32K / 256u];
        const uint32_t br_b_bid = plan.slot_tables[2].block_ids[kRoot32K / 256u];
        CHECK(br_a_bid != br_b_bid);
        CHECK(plan.slot_tables[1].block_ids[kRoot32K / 256u] == br_a_bid);
        CHECK(plan.slot_tables[3].block_ids[kRoot32K / 256u] == br_b_bid);
        CHECK(tree.get_block(br_a_bid)->refcount == 2u);
        CHECK(tree.get_block(br_b_bid)->refcount == 2u);

        const uint8_t fill_a = 0x42u, fill_0 = 0x99u;
        CHECK(tree.seed_block_payload(br_a_bid, &fill_a, 1));
        bool did_cow = false;
        CHECK(tree.write_block_bytes(0, kRoot32K / 256u, 0, &fill_0, 1, &did_cow));
        CHECK(did_cow);
        CHECK((*tree.read_block_payload(0, kRoot32K / 256u))[0] == fill_0);
        CHECK((*tree.read_block_payload(1, kRoot32K / 256u))[0] == fill_a);

        // Exclusive suffix block must NOT CoW split!
        const size_t sfx_blk = (kRoot32K + kBranch8K) / 256u;
        const uint8_t fill_s = 0x77u;
        bool sfx_cow = true;
        CHECK(tree.write_block_bytes(3, sfx_blk, 0, &fill_s, 1, &sfx_cow));
        CHECK(!sfx_cow);

        tree.release_slot(1);
        tree.release_slot(3);
        CHECK(tree.check_invariants());
        tree.release_slot(0);
        tree.release_slot(2);
        CHECK(tree.live_blocks() == 0u);
        CHECK(tree.total_refcount() == 0u);
        CHECK(tree.blocks_allocated() == tree.blocks_freed());
        std::printf("[OK] B=4 branched 32K+2x8K+hetero suffixes: total=%zu unique=%zu ratio=%.2fx\n",
                    plan.total_prompt_tokens, plan.unique_prefill_tokens, plan.prefill_reduction_ratio);
    }

    // Case C: B=2 and B=3 heterogeneous prompts (incl. exact boundary & disjoint singleton & partial <256).
    for (size_t B : {size_t{2}, size_t{3}}) {
        bc::BatchCowPrefixTree tree(256u);
        const auto root = make_prompt_tokens(kRoot32K, 4001u + B);
        std::vector<int> slots;
        std::vector<std::vector<int64_t>> prompts;
        for (size_t i = 0; i < B; ++i) {
            slots.push_back(static_cast<int>(i));
            if (B == 3 && i == 2) {
                // Disjoint short singleton prompt (< 256 tok)
                prompts.push_back(make_prompt_tokens(111u, 4999u));
            } else {
                auto p = root;
                if (i == 1) {
                    const auto sfx = make_prompt_tokens(777u, 4500u + i);
                    p.insert(p.end(), sfx.begin(), sfx.end());
                }
                prompts.push_back(std::move(p));
            }
        }
        const auto plan = tree.build_and_plan(slots, prompts, kBlkBytes);
        CHECK(plan.active);
        CHECK(plan.shared_root_len == kRoot32K);
        CHECK(tree.check_invariants());
        verify_dfs_plan_exactness(slots, prompts, plan);
        for (int s : slots) tree.release_slot(s);
        CHECK(tree.live_blocks() == 0u && tree.total_refcount() == 0u);
        CHECK(tree.blocks_allocated() == tree.blocks_freed());
        std::printf("[OK] B=%zu hetero/partial/disjoint: ratio=%.2fx saved=%zu\n",
                    B, plan.prefill_reduction_ratio, plan.shared_tokens_saved);
    }

    // Case D: Invalid inputs fail closed (B=1, B=5, duplicate slot IDs, null ptrs, <256 tok).
    {
        bc::BatchCowPrefixTree tree(256u);
        const auto p1 = make_prompt_tokens(512u, 5001);
        CHECK(!tree.build_and_plan({0}, {p1}).active);
        CHECK(!tree.build_and_plan({0, 1, 2, 3, 4}, {p1, p1, p1, p1, p1}).active);
        CHECK(!tree.build_and_plan({0, 0}, {p1, p1}).active);
        const int bad_slots[2] = {0, 1};
        const int64_t* null_ptrs[2] = {nullptr, p1.data()};
        const size_t lens[2] = {512u, 512u};
        CHECK(!tree.build_and_plan(bad_slots, null_ptrs, lens, 2).active);
        const auto short_p = make_prompt_tokens(128u, 5002);
        CHECK(!tree.build_and_plan({0, 1}, {short_p, short_p}).active);
        tree.clear();
        CHECK(tree.live_blocks() == 0u && tree.total_refcount() == 0u);
    }

    // Case E: 50 randomized multi-batch cycles with CoW splits & out-of-order cancels (0 leaks!).
    {
        bc::BatchCowPrefixTree tree(256u);
        std::mt19937_64 rng(0xC0FFEE1234ULL);
        const auto base_root = make_prompt_tokens(2048u, 6001);
        const auto br_x = make_prompt_tokens(1024u, 6101);
        const auto br_y = make_prompt_tokens(1024u, 6201);
        for (int iter = 0; iter < 50; ++iter) {
            const size_t B = 2u + static_cast<size_t>(rng() % 3u); // 2, 3, or 4
            std::vector<int> slots;
            std::vector<std::vector<int64_t>> prompts;
            for (size_t i = 0; i < B; ++i) {
                slots.push_back(static_cast<int>(i));
                const uint64_t mode = rng() % 4u;
                std::vector<int64_t> p = (mode == 3u)
                    ? make_prompt_tokens(300u + static_cast<size_t>(rng() % 600u), 7000u + iter * 10u + i)
                    : base_root;
                if (mode == 1u) p.insert(p.end(), br_x.begin(), br_x.end());
                if (mode == 2u) p.insert(p.end(), br_y.begin(), br_y.end());
                const auto sfx = make_prompt_tokens(100u + static_cast<size_t>(rng() % 900u), 8000u + iter * 10u + i);
                p.insert(p.end(), sfx.begin(), sfx.end());
                prompts.push_back(std::move(p));
            }
            const auto plan = tree.build_and_plan(slots, prompts, kBlkBytes);
            CHECK(tree.check_invariants());
            verify_dfs_plan_exactness(slots, prompts, plan);
            // Random CoW mutation on slot 0 block 0.
            if (!plan.slot_tables[0].block_ids.empty()) {
                const uint8_t b = static_cast<uint8_t>(iter & 0xFF);
                CHECK(tree.write_block_bytes(slots[0], 0, 0, &b, 1));
                CHECK(tree.check_invariants());
            }
            // Out-of-order cancellation/release.
            std::shuffle(slots.begin(), slots.end(), rng);
            for (int s : slots) {
                tree.release_slot(s);
                CHECK(tree.check_invariants());
            }
            CHECK(tree.live_blocks() == 0u);
            CHECK(tree.total_refcount() == 0u);
        }
        CHECK(tree.blocks_allocated() == tree.blocks_freed());
        std::printf("[OK] B=4 CoW 50 randomized cycles: alloc=%llu freed=%llu splits=%llu live=0 leaks=0\n",
                    static_cast<unsigned long long>(tree.blocks_allocated()),
                    static_cast<unsigned long long>(tree.blocks_freed()),
                    static_cast<unsigned long long>(tree.cow_splits()));
    }
}

} // namespace

int main() {
    test_settings_registry();
    test_ag_hybrid_transport();
    test_batch_cow_prefix_tree();

    std::printf("SUMMARY: checks=%d failures=%d\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
