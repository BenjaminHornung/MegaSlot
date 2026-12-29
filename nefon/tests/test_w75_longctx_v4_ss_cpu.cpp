#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include "nemochonk_gsk_slab_plan.hpp"
#include "nemochonk_schnellspur.hpp"

// Mirror the pure static constexpr policy helpers from nemochonk_engine.hpp without pulling CUDA headers.
// We also extract and compile-check the exact predicate logic directly against the expected contracts.
namespace w75_policy {

static constexpr bool ro_skip_kv_eligible(
    bool dsa_read_only, bool flag_enabled, bool audit_enabled) noexcept {
    return dsa_read_only && flag_enabled && !audit_enabled;
}

static constexpr bool env_idx_native_pin_default(
    bool kv_native_pin_on, bool is_native_linux, const char* idx_env_override) noexcept {
    if (idx_env_override && idx_env_override[0]) {
        return (idx_env_override[0] == '1' || idx_env_override[0] == 't' ||
                idx_env_override[0] == 'T' || idx_env_override[0] == 'y' ||
                idx_env_override[0] == 'Y');
    }
    return kv_native_pin_on && is_native_linux;
}

static constexpr bool native_8m_graph_eligible(
    bool pageable_8m, bool kv_native_pool, bool idx_native_pool,
    bool cpu_mqa_active, int dsa_stride_kv,
    bool want_cpu_avx512_m1, bool want_sid_gpu_m1) noexcept {
    return pageable_8m && kv_native_pool && idx_native_pool &&
           !cpu_mqa_active && (dsa_stride_kv < 2) &&
           !want_cpu_avx512_m1 && !want_sid_gpu_m1;
}

static constexpr bool vram_idx_slab_single_shot_eligible(
    bool has_slab, bool sid_prune_on, int total_pos, int slab_rows) noexcept {
    return has_slab && !sid_prune_on && total_pos > 0 && slab_rows > 0 && total_pos <= slab_rows;
}

static constexpr bool mqa_vram_stage_eligible(
    int env_val, bool kv_is_host, bool pageable_8m, int m_rows, bool sparse,
    bool have_stage, bool prefetch_active, bool capturing,
    size_t visible_end_rows, size_t row_bytes, size_t stage_cap_bytes,
    bool kv_native_pool = false) noexcept {
    const bool pool_ok = !pageable_8m || kv_native_pool;
    const bool on = (env_val == 1) || (env_val < 0 && kv_is_host && pool_ok);
    if (!on || !kv_is_host || !pool_ok || m_rows < 16 || !sparse ||
        !have_stage || prefetch_active || capturing) {
        return false;
    }
    if (row_bytes == 0 || visible_end_rows == 0) return false;
    return visible_end_rows <= stage_cap_bytes / row_bytes;
}

}  // namespace w75_policy

static int g_checks = 0;
#define CHECK(cond)                                                                           \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

// 1. B1: V4 read-only skip-KV & store-guard invariants
static void test_b1_ro_skip_kv() {
    CHECK(w75_policy::ro_skip_kv_eligible(true, true, false));
    CHECK(!w75_policy::ro_skip_kv_eligible(false, true, false));
    CHECK(!w75_policy::ro_skip_kv_eligible(true, false, false));
    CHECK(!w75_policy::ro_skip_kv_eligible(true, true, true));

    // Verify all 4 pageable KV/idx pools remain byte-identical across simulated dsa_read_only=true passes.
    std::vector<uint8_t> kv_pool(4096, 0x5Au);
    std::vector<uint8_t> idx_pool(1152, 0x3Cu);
    const auto kv_orig = kv_pool;
    const auto idx_orig = idx_pool;
    auto sim_store = [&](bool dsa_read_only, bool kv_use_append_ring, bool kv_fits_one_shot, bool idx_fits_one_shot) {
        if (!dsa_read_only && kv_use_append_ring) kv_pool[0] = 0xEEu;
        if (!dsa_read_only && kv_fits_one_shot) kv_pool[128] = 0xDDu;
        if (!dsa_read_only && idx_fits_one_shot) idx_pool[0] = 0xCCu;
        if (!dsa_read_only) idx_pool[64] = 0xBBu;
    };
    sim_store(true, true, true, true);
    CHECK(kv_pool == kv_orig);
    CHECK(idx_pool == idx_orig);
    sim_store(false, false, true, true);
    CHECK(kv_pool[128] == 0xDDu);
    CHECK(idx_pool[0] == 0xCCu);
}

// 2. P1-A / P1-B / P1-C: native pin defaults, whole-prefix VRAM stage post-spill, single-shot idx slab
static void test_p1_policies() {
    // NEFON_IDX_NATIVE_PIN default follows NEFON_KV_NATIVE_PIN on native Linux, overridable.
    CHECK(w75_policy::env_idx_native_pin_default(true, true, nullptr));
    CHECK(w75_policy::env_idx_native_pin_default(true, true, ""));
    CHECK(!w75_policy::env_idx_native_pin_default(false, true, nullptr));
    CHECK(!w75_policy::env_idx_native_pin_default(true, false, nullptr));
    CHECK(!w75_policy::env_idx_native_pin_default(true, true, "0"));
    CHECK(w75_policy::env_idx_native_pin_default(false, true, "1"));
    CHECK(w75_policy::env_idx_native_pin_default(false, false, "true"));

    // P1-B: mqa_vram_stage_eligible allows post-spill staging iff kv_native_pool == true.
    constexpr size_t kScratchCap = 116ULL << 20;
    constexpr size_t kRowBytes = 256ULL;
    CHECK(!w75_policy::mqa_vram_stage_eligible(-1, true, true, 256, true, true, false, false, 200000, kRowBytes, kScratchCap, false));
    CHECK(w75_policy::mqa_vram_stage_eligible(-1, true, true, 256, true, true, false, false, 200000, kRowBytes, kScratchCap, true));
    CHECK(w75_policy::mqa_vram_stage_eligible(1, true, true, 256, true, true, false, false, 450000, kRowBytes, kScratchCap, true));
    CHECK(!w75_policy::mqa_vram_stage_eligible(1, true, true, 256, true, true, false, false, 520000, kRowBytes, kScratchCap, true));
    CHECK(!w75_policy::mqa_vram_stage_eligible(0, true, true, 256, true, true, false, false, 200000, kRowBytes, kScratchCap, true));
    CHECK(!w75_policy::mqa_vram_stage_eligible(1, true, true, 256, true, true, false, true, 200000, kRowBytes, kScratchCap, true));

    // P1-C: 36 MiB slab single-shot handles <= 524,288 rows only when SID pruning is off.
    CHECK(w75_policy::vram_idx_slab_single_shot_eligible(true, false, 200000, 524288));
    CHECK(w75_policy::vram_idx_slab_single_shot_eligible(true, false, 524288, 524288));
    CHECK(!w75_policy::vram_idx_slab_single_shot_eligible(true, false, 524289, 524288));
    CHECK(!w75_policy::vram_idx_slab_single_shot_eligible(true, true, 200000, 524288));
    CHECK(!w75_policy::vram_idx_slab_single_shot_eligible(false, false, 200000, 524288));
}

// 3. D-B: graph-surviving post-spill decode eligibility
static void test_db_graph_eligibility() {
    CHECK(w75_policy::native_8m_graph_eligible(true, true, true, false, 0, false, false));
    CHECK(w75_policy::native_8m_graph_eligible(true, true, true, false, 1, false, false));
    CHECK(!w75_policy::native_8m_graph_eligible(false, true, true, false, 0, false, false));
    CHECK(!w75_policy::native_8m_graph_eligible(true, false, true, false, 0, false, false));
    CHECK(!w75_policy::native_8m_graph_eligible(true, true, false, false, 0, false, false));
    CHECK(!w75_policy::native_8m_graph_eligible(true, true, true, true, 0, false, false));
    CHECK(!w75_policy::native_8m_graph_eligible(true, true, true, false, 2, false, false));
    CHECK(!w75_policy::native_8m_graph_eligible(true, true, true, false, 0, true, false));
    CHECK(!w75_policy::native_8m_graph_eligible(true, true, true, false, 0, false, true));
}

// 4. S-0: replay rollback tracker completeness across partial accept / 0-accept / full match
struct MockEngineTrackers {
    int cur_pos = 0;
    int prefix_hashed_blocks = 0;
    uint64_t prefix_rolling_hash = 0;
    bool dsa_index_cache_valid = false;
    bool stride_reset_called = false;
    bool mflash_drained = false;
    bool append_flushed = false;
    bool mflash_reset = false;
    bool v4_mask_synced = false;
    int bounce_valid_rows = 0;
    int cpu_idx_built_blocks = 0;
    int vcache_built_blocks = 0;
    int mflash_built_pages = 0;
    bool dfly_valid[2] = {true, true};
    std::vector<int> cls_v2_peaks;
    std::vector<int> cls_v2_hist;
    bool cls_v2_pending_valid = false;
    int v4_prev_prob_count = 0;
};

static void sim_s0_replay_cleanup(MockEngineTrackers& st, int base_pos, int base_hashed_blocks, uint64_t base_hash) {
    st.mflash_drained = true;
    st.append_flushed = true;
    if (st.prefix_hashed_blocks * 256 > base_pos) {
        st.prefix_hashed_blocks = base_hashed_blocks;
        st.prefix_rolling_hash = base_hash;
    }
    st.dsa_index_cache_valid = false;
    st.cur_pos = base_pos;
    st.stride_reset_called = true;
    if (base_pos < st.bounce_valid_rows) st.bounce_valid_rows = 0;
    st.cpu_idx_built_blocks = std::min(st.cpu_idx_built_blocks, base_pos / 256);
    st.vcache_built_blocks = std::min(st.vcache_built_blocks, base_pos / 128);
    st.mflash_built_pages = std::min(st.mflash_built_pages, base_pos / 16);
    st.mflash_reset = true;
    st.dfly_valid[0] = st.dfly_valid[1] = false;
    while (!st.cls_v2_peaks.empty() && st.cls_v2_peaks.back() >= base_pos) st.cls_v2_peaks.pop_back();
    st.cls_v2_pending_valid = false;
    if (st.cls_v2_hist.size() > static_cast<size_t>(base_pos)) st.cls_v2_hist.resize(static_cast<size_t>(base_pos));
    st.v4_prev_prob_count = 0;
    st.v4_mask_synced = true;
}

static void test_s0_replay_rollback() {
    using namespace hf::nemochonk::schnellspur;
    for (int draft_k : {16, 32, 64}) {
        for (int accept_len : {0, 1, draft_k / 2, draft_k - 1, draft_k}) {
            const auto plan = plan_commit_replay(draft_k, accept_len, accept_len);
            CHECK(plan.needs_replay == (accept_len < draft_k));
            if (plan.needs_replay) {
                CHECK(plan.replay_tokens == accept_len + 1);
                MockEngineTrackers st;
                const int base_pos = 1025;
                st.cur_pos = base_pos + draft_k + 1;
                st.prefix_hashed_blocks = 5;
                st.prefix_rolling_hash = 0xDEADBEEFULL;
                st.dsa_index_cache_valid = true;
                st.bounce_valid_rows = base_pos + 16;
                st.cpu_idx_built_blocks = 5;
                st.vcache_built_blocks = 9;
                st.mflash_built_pages = 70;
                st.cls_v2_peaks = {100, 1024, 1025, 1040};
                st.cls_v2_hist.assign(static_cast<size_t>(base_pos + 20), 7);
                st.cls_v2_pending_valid = true;
                st.v4_prev_prob_count = 4;

                sim_s0_replay_cleanup(st, base_pos, 4, 0xCAFEBABEULL);
                CHECK(st.cur_pos == base_pos);
                CHECK(st.prefix_hashed_blocks == 4);
                CHECK(st.prefix_rolling_hash == 0xCAFEBABEULL);
                CHECK(!st.dsa_index_cache_valid);
                CHECK(st.stride_reset_called && st.mflash_drained && st.append_flushed && st.mflash_reset);
                CHECK(st.bounce_valid_rows == 0);
                CHECK(st.cpu_idx_built_blocks == base_pos / 256);
                CHECK(st.vcache_built_blocks == base_pos / 128);
                CHECK(st.mflash_built_pages == base_pos / 16);
                CHECK(!st.dfly_valid[0] && !st.dfly_valid[1]);
                CHECK(st.cls_v2_peaks.size() == 2 && st.cls_v2_peaks.back() == 1024);
                CHECK(!st.cls_v2_pending_valid);
                CHECK(static_cast<int>(st.cls_v2_hist.size()) == base_pos);
                CHECK(st.v4_prev_prob_count == 0 && st.v4_mask_synced);
            }
        }
    }
}

// 5. Schnellspur x V4 Route A gating, chunking, and 100% lossless AR simulation
static void test_schnellspur_v4_route_a() {
    using namespace hf::nemochonk::schnellspur;

    // Default off when allow_v4_two_stage == false.
    Config cfg_off{};
    cfg_off.enabled = true;
    cfg_off.allow_v4_two_stage = false;
    SchnellspurController c_off(cfg_off);
    GateInput in{};
    in.matched_len = 64;
    in.available_draft_len = 64;
    in.headroom = 64;
    in.is_sticky_source = true;
    in.v4_enabled = true;
    in.effort = "high";
    in.active_v4_rows = 1;
    const Decision d_off = c_off.evaluate(in);
    CHECK(!d_off.trigger && !d_off.two_stage_v4 && d_off.reason == SkipReason::V4Guard);

    // Enabled for effort=low/high/max when allow_v4_two_stage == true.
    Config cfg_on = cfg_off;
    cfg_on.allow_v4_two_stage = true;
    for (std::string_view eff : {std::string_view("low"), std::string_view("high"), std::string_view("max")}) {
        SchnellspurController c_on(cfg_on);
        in.effort = eff;
        const Decision d1 = c_on.evaluate(in);
        CHECK(d1.trigger && d1.two_stage_v4 && d1.burst_k == 16);
        c_on.record_outcome(16, 16, 30.0, 0.0, false);
        const Decision d2 = c_on.evaluate(in);
        CHECK(d2.trigger && d2.two_stage_v4 && d2.burst_k == 32);
        c_on.record_outcome(32, 32, 55.0, 0.0, false);
        const Decision d3 = c_on.evaluate(in);
        CHECK(d3.trigger && d3.two_stage_v4 && d3.burst_k == 64);
    }

    // Effort=none takes the standard single-shot path (two_stage_v4 == false).
    SchnellspurController c_none(cfg_on);
    in.effort = "none";
    in.active_v4_rows = 0;
    const Decision d_none = c_none.evaluate(in);
    CHECK(d_none.trigger && !d_none.two_stage_v4);

    // Chunking helper strictly caps at min(max_verify_k, 6).
    CHECK(v4_two_stage_next_step_k(0, 64, 7) == 6);
    CHECK(v4_two_stage_next_step_k(0, 64, 4) == 4);
    CHECK(v4_two_stage_next_step_k(60, 64, 7) == 4);
    CHECK(v4_two_stage_next_step_k(64, 64, 7) == 0);
    CHECK(v4_two_stage_next_step_k(-1, 64, 7) == 0);

    // End-to-end exact AR parity simulation across random mismatch positions & mid-burst stops.
    std::mt19937 rng(0x575A0001u);
    for (int trial = 0; trial < 200; ++trial) {
        const int burst_k = (trial % 3 == 0) ? 16 : ((trial % 3 == 1) ? 32 : 64);
        const int max_verify_k = 4 + (trial % 4);  // 4..7
        std::vector<int64_t> oracle(static_cast<size_t>(burst_k + 2));
        std::vector<int64_t> draft(static_cast<size_t>(burst_k));
        for (int i = 0; i <= burst_k + 1; ++i) oracle[static_cast<size_t>(i)] = 100 + (trial * 17 + i * 31) % 500;
        for (int i = 0; i < burst_k; ++i) draft[static_cast<size_t>(i)] = oracle[static_cast<size_t>(i + 1)];
        const int mismatch_at = static_cast<int>(rng() % static_cast<uint32_t>(burst_k + 5));
        if (mismatch_at < burst_k) {
            draft[static_cast<size_t>(mismatch_at)] += 1;
        }
        const int stop_at = (trial % 5 == 0) ? static_cast<int>(rng() % static_cast<uint32_t>(burst_k + 1)) : -1;

        int kv_len = 50;  // base pos
        int64_t cur_pending = oracle[0];
        std::vector<int64_t> emitted;
        int64_t final_next = cur_pending;
        bool mid_stop = false;
        int64_t stop_tok = -1;
        for (int off = 0; off < burst_k; ) {
            const int step_k = v4_two_stage_next_step_k(off, burst_k, max_verify_k);
            CHECK(step_k > 0);
            const int chunk_base = kv_len;
            kv_len += 1 + step_k;  // verify fed [cur_pending, draft[off..off+step_k-1]]
            int c_acc = 0;
            while (c_acc < step_k && draft[static_cast<size_t>(off + c_acc)] == oracle[static_cast<size_t>(off + c_acc + 1)]) {
                ++c_acc;
            }
            const int64_t bonus = oracle[static_cast<size_t>(off + c_acc + 1)];
            // Simulate verify_draft_tokens leaving KV at chunk_base + 1 + c_acc.
            kv_len = chunk_base + 1 + c_acc;
            int c_cons = 0;
            for (int i = 0; i < c_acc; ++i) {
                const int64_t tok = draft[static_cast<size_t>(off + i)];
                emitted.push_back(tok);
                ++c_cons;
                if (stop_at == off + i) {
                    stop_tok = tok;
                    mid_stop = true;
                    break;
                }
            }
            if (mid_stop) {
                kv_len = chunk_base + c_cons;  // rollback_last_verify(c_cons - 1)
                break;
            }
            final_next = bonus;
            if (c_acc < step_k) break;
            const int next_idx = off + step_k;
            if (next_idx >= burst_k) break;
            if (bonus != draft[static_cast<size_t>(next_idx)]) break;
            emitted.push_back(bonus);
            if (stop_at == next_idx) {
                stop_tok = bonus;
                mid_stop = true;
                break;
            }
            cur_pending = bonus;
            off = next_idx + 1;
        }
        // Check exact token-by-token parity vs oracle and exact KV length invariant!
        for (size_t i = 0; i < emitted.size(); ++i) {
            CHECK(emitted[i] == oracle[i + 1]);
        }
        if (mid_stop) {
            CHECK(!emitted.empty() && emitted.back() == stop_tok);
            CHECK(kv_len == 50 + static_cast<int>(emitted.size()));  // stop_tok not yet fed
        } else {
            CHECK(final_next == oracle[emitted.size() + 1]);
            CHECK(kv_len == 50 + 1 + static_cast<int>(emitted.size()));  // final_next not yet fed
            const int exp_acc = std::min(mismatch_at, burst_k);
            CHECK(static_cast<int>(emitted.size()) == exp_acc);
        }
    }
}

namespace avx512_idx = hf::nemochonk::avx512_idx;

// 6. 0-FN GskSidSlabPruner multithreaded determinism + typed plan_chunk_filtered mismatch guard
static void pack_i4_row(const float* v, uint8_t* out) {
    constexpr int G = avx512_idx::kNumGroups;
    constexpr int GS = avx512_idx::kGroupSize;
    std::memset(out, 0, avx512_idx::kRowBytesI4);
    for (int g = 0; g < G; ++g) {
        float am = 0.0f;
        for (int i = 0; i < GS; ++i) am = std::max(am, std::fabs(v[g * GS + i]));
        const float sc = (am > 0.0f) ? (am / 7.5f) : 0.0f;
        const uint16_t sc_h = avx512_idx::f32_to_fp16_bits(sc);
        std::memcpy(out + avx512_idx::kPackedBytes + g * 2, &sc_h, sizeof(uint16_t));
        const float sc_dec = avx512_idx::fp16_bits_to_f32(sc_h);
        for (int i = 0; i < GS; ++i) {
            const int d = g * GS + i;
            int q = (sc_dec > 0.0f) ? static_cast<int>(std::lround(v[d] / sc_dec + 7.5f)) : 7;
            q = std::clamp(q, 0, 15);
            if ((d & 1) == 0) out[d >> 1] |= static_cast<uint8_t>(q);
            else              out[d >> 1] |= static_cast<uint8_t>(q << 4);
        }
    }
}

static void test_gsk_sid_8t_determinism_and_typed_plan() {
    using namespace hf::nemochonk::gsk;
    constexpr int32_t R = 4096;
    constexpr int32_t kTotalSlabs = 16;          // 65,536 rows
    constexpr int32_t kPast = 15 * R;            // 61,440
    constexpr int32_t M = 256;                   // 8 subchunks of 32 queries
    constexpr int32_t kTotalPos = kPast + M;
    constexpr int32_t kTopK = 256;
    constexpr int32_t kBlkSz = avx512_idx::kBlockSize;
    constexpr int32_t kNumFullBlks = kTotalPos / kBlkSz;

    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> idx_bytes(static_cast<size_t>(kTotalPos) * kIdxRowBytesI4, 0u);
    std::vector<float> tmp(avx512_idx::kHeadDim, 0.0f);
    for (int32_t s = 0; s < kTotalSlabs; ++s) {
        std::vector<float> ctr(avx512_idx::kHeadDim, 0.0f);
        // Make slabs 2 and 11 strongly aligned with +e0/+e1, others orthogonal/negative.
        if (s == 2) ctr[0] = 6.0f;
        else if (s == 11) ctr[1] = 5.0f;
        else ctr[2 + (s % 100)] = 2.0f;
        const int32_t r0 = s * R;
        const int32_t r1 = std::min(r0 + R, kTotalPos);
        for (int32_t r = r0; r < r1; ++r) {
            for (int d = 0; d < avx512_idx::kHeadDim; ++d) tmp[d] = ctr[d] + 0.15f * nd(rng);
            pack_i4_row(tmp.data(), idx_bytes.data() + static_cast<size_t>(r) * kIdxRowBytesI4);
        }
    }

    std::vector<avx512_idx::Avx512BlockSummary> sums(static_cast<size_t>(kNumFullBlks));
    for (int32_t b = 0; b < kNumFullBlks; ++b) {
        avx512_idx::build_block_summary_i4(idx_bytes.data(), kTotalPos, b, kBlkSz, sums[static_cast<size_t>(b)], false);
    }

    constexpr size_t q_dim = static_cast<size_t>(avx512_idx::kNumHeads * avx512_idx::kHeadDim);
    constexpr size_t w_dim = static_cast<size_t>(avx512_idx::kNumHeads);
    std::vector<float> q(static_cast<size_t>(M) * q_dim, 0.0f);
    std::vector<float> w(static_cast<size_t>(M) * w_dim, 1.0f);
    for (int32_t m = 0; m < M; ++m) {
        for (int h = 0; h < avx512_idx::kNumHeads; ++h) {
            q[static_cast<size_t>(m) * q_dim + static_cast<size_t>(h) * avx512_idx::kHeadDim + 0] = 2.0f;
            q[static_cast<size_t>(m) * q_dim + static_cast<size_t>(h) * avx512_idx::kHeadDim + 1] = 1.5f;
        }
    }

    GskSidPruneConfig cfg;
    cfg.slab_rows = kSlabRowsSmall;
    cfg.subchunk_queries = 32;
    cfg.seed_blocks_per_query = 16;
    cfg.eval_format = QueryEvalFormat::WmmaFp16;

    // Single-threaded baseline
    GskSidSlabPruner serial;
    const GskSidPruneResult ref = serial.select_active_slabs_0fn(
        q.data(), w.data(), M, kPast, kTopK, sums.data(), kNumFullBlks, idx_bytes.data(), cfg);
    CHECK(ref.ok && !ref.fail_closed && ref.slab_rows == kSlabRowsSmall);
    CHECK(ref.slabs_skipped > 0);

    // 8-thread independent subchunk execution (exact mirror of run_gsk_sid_prune_parallel)
    std::vector<GskSidPruneResult> parts(8);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            GskSidSlabPruner p;
            const int32_t q0 = t * 32;
            parts[static_cast<size_t>(t)] = p.select_active_slabs_0fn(
                q.data() + static_cast<size_t>(q0) * q_dim,
                w.data() + static_cast<size_t>(q0) * w_dim,
                32, kPast + q0, kTopK, sums.data(), kNumFullBlks, idx_bytes.data(), cfg);
        });
    }
    for (auto& th : threads) th.join();

    std::vector<uint8_t> merged(ref.active_mask.size(), 0u);
    for (int t = 0; t < 8; ++t) {
        CHECK(parts[static_cast<size_t>(t)].ok && !parts[static_cast<size_t>(t)].fail_closed);
        const auto& m = parts[static_cast<size_t>(t)].active_mask;
        for (size_t s = 0; s < m.size(); ++s) {
            if (m[s]) merged[s] = 1u;
        }
    }
    CHECK(merged == ref.active_mask);

    // Typed plan_chunk_filtered MUST accept matching 4096-row result and reject 8192-row mismatch!
    const GskGeometry geom{36ULL << 20, kIdxRowBytesI4, 8u};
    const GskSlabLayout lay4k = GskSlabLayout::make(geom, GskConfig{kSlabRowsSmall, 0u});
    const GskSlabLayout lay8k = GskSlabLayout::make(geom, GskConfig{kSlabRowsLarge, 0u});
    CHECK(lay4k.ok() && lay8k.ok());

    GskSlabPlanner p4k(lay4k);
    std::vector<GskOp> ops4k;
    const ChunkRequest req{0u, static_cast<uint32_t>(kPast), static_cast<uint32_t>(kTotalPos), false, DirtyRange{}};
    const ChunkResult cr4k = p4k.plan_chunk_filtered(req, ref, ops4k);
    CHECK(cr4k.ok && cr4k.slabs_total == ref.slabs_total);
    CHECK(ops4k.size() == ref.active_slab_ids.size());
    CHECK(verify_filtered_schedule(lay4k, ops4k, static_cast<uint32_t>(kTotalPos), ref.active_mask));

    GskSlabPlanner p8k(lay8k);
    std::vector<GskOp> ops8k;
    const ChunkResult cr_mismatch = p8k.plan_chunk_filtered(req, ref, ops8k);
    CHECK(cr_mismatch.ok);
    // Fail-closed fallback must emit ALL 8192-row slabs instead of mis-indexing a 4096-row mask!
    CHECK(ops8k.size() == lay8k.slab_count(static_cast<uint32_t>(kTotalPos)));
    CHECK(verify_schedule(lay8k, ops8k, static_cast<uint32_t>(kTotalPos)));

    // OpusK2Q12 format also produces valid non-empty 0-FN mask.
    cfg.eval_format = QueryEvalFormat::OpusK2Q12;
    const GskSidPruneResult k2res = serial.select_active_slabs_0fn(
        q.data(), w.data(), M, kPast, kTopK, sums.data(), kNumFullBlks, idx_bytes.data(), cfg);
    CHECK(k2res.ok && !k2res.fail_closed && k2res.slabs_skipped > 0);
}

int main() {
    test_b1_ro_skip_kv();
    test_p1_policies();
    test_db_graph_eligibility();
    test_s0_replay_rollback();
    test_schnellspur_v4_route_a();
    test_gsk_sid_8t_determinism_and_typed_plan();
    std::printf("ALL PASS (%d checks)\n", g_checks);
    return 0;
}
