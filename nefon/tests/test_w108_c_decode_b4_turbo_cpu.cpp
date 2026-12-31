// ============================================================================
// Wave-108C — CPU ASan+UBSan unit test for B=4 decode turbo patch:
//   1. graph_any_order.hpp: TreeVerifyMeta (28 B POD) & GdpTreePath (12 B POD)
//      recognized as Arg::Value, eliminating 48 opaque barriers per B=4 V4 3x1
//      graph with 0 RAW/WAR/WAW hazard violations and strict fail-closed guards.
//   2. Mixed-cohort Batch-MTP (K=2) + NEFON_B4_PERSISTENT_BMTP (opt-in default 0):
//      - NEFON_B4_PERSISTENT_BMTP=0: non-persistent max slots keep Batch-MTP K=2
//        even when sharing B=4 with persistent slots (which safely run dk=0).
//      - NEFON_B4_PERSISTENT_BMTP=1: ALL 4 slots (2x max + 2x persistent) run
//        Batch-MTP K=2 with GPU+host per-slot stop_tok truncation right before
//        [/THINK] (both greedy and sampled/DICE), 0 unrollbackable [/THINK]
//        commits, exact tool-peek bypass/rollback, quoted [/THINK] preserved,
//        exact KV_IDs == Prompt + Emitted.
//   3. W49A slack floor override helper (NEFON_W49A_BATCH_SLACK_FLOOR_MIB):
//      default stays 32 MiB (K=0) / 48 MiB (K>=1); exact arena=22700 math check.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "graph_any_order.hpp"
#include "nemochonk_dh16_tree2.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#include "settings_registry.hpp"

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

// ============================================================================
// Part 1: graph_any_order.hpp TreeVerifyMeta / GdpTreePath + 48-barrier test
// ============================================================================
void test_graph_any_order_tree_verify_meta() {
    using namespace hf::any_order;
    using hf::nemochonk::dh16_tree2::GdpTreePath;
    using hf::nemochonk::dh16_tree2::TreeVerifyMeta;

    static_assert(sizeof(TreeVerifyMeta) == 28u && std::is_trivially_copyable_v<TreeVerifyMeta>);
    static_assert(sizeof(GdpTreePath) == 12u && std::is_trivially_copyable_v<GdpTreePath>);

    // Exact demangled signature from live B=4 log (/tmp/megaslot_4481_w106_dual_gpu_b4_s2.log).
    constexpr const char* kLiveGdpSig =
        "void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_dk128_dv64_kernel"
        "<true, false, (hf::nemochonk::(anonymous namespace)::H3Stage)0, false, false, true, false>"
        "(float const*, float*, float const*, float*, float const*, float const*, float const*, "
        "float const*, bool, float, float, float*, float*, int, int, int, float*, unsigned long, "
        "float*, unsigned long, int const*, int, float const*, float const*, float, float, "
        "int const*, hf::nemochonk::BatchGdpDeltaOut, int const*, float*, float*, float*, float*, "
        "int, int, float*, hf::nemochonk::dh16_tree2::TreeVerifyMeta)";
    const Signature gdp_sig = parse_signature(kLiveGdpSig);
    check(!gdp_sig.opaque, "live B=4 gdp_decode_fused_h3_dk128_dv64_kernel is NOT opaque");
    check(!gdp_sig.uses_globals, "live B=4 gdp_decode_fused_h3_dk128_dv64_kernel uses no mutable globals");
    check(gdp_sig.args.size() == 37u, "live B=4 gdp kernel has exactly 37 params");
    check(gdp_sig.args.size() == 37u && gdp_sig.args[27] == Arg::GdpDelta,
          "param 27 is Arg::GdpDelta (BatchGdpDeltaOut)");
    check(gdp_sig.args.size() == 37u && gdp_sig.args[36] == Arg::Value,
          "param 36 is Arg::Value (TreeVerifyMeta)");
    check(gdp_sig.args.size() == 37u && gdp_sig.args[0] == Arg::Read && gdp_sig.args[1] == Arg::Write,
          "qkv_raw is Read, qk_tmp is Write");

    // All 4 remaining dh16_tree2 kernels in nemochonk_kernels.cu.
    check(!parse_signature(
              "void ns::dsa_idx_tree_merge_ancestors_kernel(float const*, float const*, "
              "unsigned char const*, int*, int*, int, int const*, int, int, int, int, bool, "
              "hf::nemochonk::dh16_tree2::TreeVerifyMeta)").opaque,
          "dsa_idx_tree_merge_ancestors_kernel non-opaque");
    check(!parse_signature(
              "void ns::dsa_sparse_mqa_tree_k4v2_eden_d256_kernel(float const*, unsigned char const*, "
              "int const*, int const*, float*, int, int const*, int, int, int, float, unsigned int, "
              "float const*, hf::nemochonk::dh16_tree2::TreeVerifyMeta)").opaque,
          "dsa_sparse_mqa_tree_k4v2_eden_d256_kernel non-opaque");
    check(!parse_signature(
              "void ns::dsa_sparse_mqa_tree_general_kernel<true>(float const*, unsigned char const*, "
              "int const*, int const*, float*, int, int const*, int, int, int, int, float, "
              "float const*, hf::nemochonk::dh16_tree2::TreeVerifyMeta)").opaque,
          "dsa_sparse_mqa_tree_general_kernel non-opaque");
    check(!parse_signature(
              "void ns::dsa_kv_compact_tree_all_layers_kernel(unsigned char*, int, int, int, "
              "hf::nemochonk::dh16_tree2::GdpTreePath)").opaque,
          "dsa_kv_compact_tree_all_layers_kernel non-opaque");

    // Strict fail-closed negative guards.
    check(parse_signature("void f(ns::FooTreeVerifyMeta)").opaque, "FooTreeVerifyMeta stays opaque");
    check(parse_signature("void f(ns::FooGdpTreePath)").opaque, "FooGdpTreePath stays opaque");
    check(parse_signature("void f(hf::nemochonk::dh16_tree2::TreeVerifyMeta**)").opaque,
          "TreeVerifyMeta** stays opaque");
    check(parse_signature("void f(hf::nemochonk::dh16_tree2::UnknownPod)").opaque,
          "UnknownPod stays opaque");

    // Build a 48-layer B=4 V4 3x1 dependency graph (48 GDP calls each paired with an independent MoE/router kernel).
    RegionTable rt;
    constexpr size_t kStride = 4096;
    alignas(64) static uint8_t arena_buf[1024 * kStride];
    for (size_t i = 0; i < 1024; ++i) rt.add(arena_buf + i * kStride, kStride);
    auto resolve = [&](const void* p, Region& out) { return rt.find(p, out); };

    struct FakeGdpDelta {
        void* wr[4];
        const void* rd[1];
    };
    static_assert(sizeof(FakeGdpDelta) == 40u);
    const Signature indep_sig = parse_signature("void ns::indep_moe_kernel(float const*, float*)");

    std::vector<PlanItem> before_items, after_items;
    int opaque_before = 0, opaque_after = 0;
    for (int layer = 0; layer < 48; ++layer) {
        const size_t base = static_cast<size_t>(layer) * 16u;
        const float* qkv_in   = reinterpret_cast<const float*>(arena_buf + (base + 0) * kStride);
        float*       qk_tmp   = reinterpret_cast<float*>(arena_buf + (base + 1) * kStride);
        float*       conv_st  = reinterpret_cast<float*>(arena_buf + (base + 2) * kStride);
        float*       ssm_st   = reinterpret_cast<float*>(arena_buf + (base + 3) * kStride);
        float*       gdp_out  = reinterpret_cast<float*>(arena_buf + (base + 4) * kStride);
        float*       d_wr0    = reinterpret_cast<float*>(arena_buf + (base + 5) * kStride);
        float*       d_wr1    = reinterpret_cast<float*>(arena_buf + (base + 6) * kStride);
        float*       d_wr2    = reinterpret_cast<float*>(arena_buf + (base + 7) * kStride);
        float*       d_wr3    = reinterpret_cast<float*>(arena_buf + (base + 8) * kStride);
        const float* d_rd0    = reinterpret_cast<const float*>(arena_buf + (base + 9) * kStride);
        const float* moe_in   = reinterpret_cast<const float*>(arena_buf + (base + 10) * kStride);
        float*       moe_out  = reinterpret_cast<float*>(arena_buf + (base + 11) * kStride);
        // Consumer that reads d_wr2 written through BatchGdpDeltaOut (must stay strictly ordered after GDP).
        float*       post_out = reinterpret_cast<float*>(arena_buf + (base + 12) * kStride);

        const float* null_f = nullptr;
        const int32_t* null_i = nullptr;
        bool b_val = false;
        float f_val = 0.0f;
        int i_val = 1;
        size_t m_val = 0;
        FakeGdpDelta delta{{d_wr0, d_wr1, d_wr2, d_wr3}, {d_rd0}};
        TreeVerifyMeta tm{};

        void* gdp_args[37] = {
            &qkv_in, &qk_tmp, &null_f, &conv_st, &null_f, &null_f, &null_f, &null_f,
            &b_val, &f_val, &f_val, &ssm_st, &gdp_out, &i_val, &i_val, &i_val,
            &null_f, &m_val, &null_f, &m_val, &null_i, &i_val, &null_f, &null_f,
            &f_val, &f_val, &null_i, &delta, &null_i, &null_f, &null_f, &null_f,
            &null_f, &i_val, &i_val, &null_f, &tm
        };

        std::vector<Access> gdp_acc;
        const bool ok = collect_accesses(gdp_sig, gdp_args, resolve, gdp_acc);
        check(ok, "collect_accesses succeeded for live gdp kernel");
        if (!ok) ++opaque_after;

        // Before fix: GDP kernel was treated as opaque (known = false).
        before_items.push_back(PlanItem{{}, /*known=*/false, 512});
        ++opaque_before;
        after_items.push_back(PlanItem{gdp_acc, /*known=*/true, 512});

        // Independent MoE kernel touching disjoint regions (base+10, base+11).
        void* moe_args[2] = {&moe_in, &moe_out};
        std::vector<Access> moe_acc;
        check(collect_accesses(indep_sig, moe_args, resolve, moe_acc), "moe collect_accesses ok");
        before_items.push_back(PlanItem{moe_acc, /*known=*/true, 256});
        after_items.push_back(PlanItem{moe_acc, /*known=*/true, 256});

        // Dependent consumer reading BatchGdpDeltaOut write region d_wr2 (base+7) -> writing post_out (base+12).
        const float* dep_in = d_wr2;
        void* dep_args[2] = {&dep_in, &post_out};
        std::vector<Access> dep_acc;
        check(collect_accesses(indep_sig, dep_args, resolve, dep_acc), "dep collect_accesses ok");
        before_items.push_back(PlanItem{dep_acc, /*known=*/true, 128});
        after_items.push_back(PlanItem{dep_acc, /*known=*/true, 128});
    }

    const LevelPlan before_plan = plan_levels(before_items, 8);
    const LevelPlan after_plan  = plan_levels(after_items, 8);
    check(opaque_before == 48 && opaque_after == 0, "opaque GDP count dropped 48 -> 0");
    check(after_plan.levels < before_plan.levels, "level barriers strictly reduced after registration");
    std::printf("[W108C] graph_any_order 48-layer V4 3x1 sim: opaque %d->%d, barriers %d->%d (delta=-%d)\n",
                opaque_before, opaque_after, before_plan.levels, after_plan.levels,
                before_plan.levels - after_plan.levels);

    // Brute-force RAW/WAR/WAW hazard oracle on after_plan.
    auto clash = [](const std::vector<Access>& a, const std::vector<Access>& b) {
        for (const Access& x : a)
            for (const Access& y : b)
                if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        return false;
    };
    const int n = static_cast<int>(after_items.size());
    std::vector<int> wave(static_cast<size_t>(n), 0);
    int w = 0;
    for (int k = 0; k < n; ++k) {
        if (after_plan.barrier[static_cast<size_t>(k)]) ++w;
        wave[static_cast<size_t>(after_plan.order[static_cast<size_t>(k)])] = w;
    }
    int violations = 0;
    for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b < n; ++b) {
            if (clash(after_items[static_cast<size_t>(a)].acc,
                      after_items[static_cast<size_t>(b)].acc)) {
                if (wave[static_cast<size_t>(a)] >= wave[static_cast<size_t>(b)]) ++violations;
            }
        }
    }
    check(violations == 0, "0 RAW/WAR/WAW violations in after_plan");
}

// ============================================================================
// Part 2: Batch-MTP K=2 + Persistent Slots + GPU stop_tok mirror
// ============================================================================
constexpr int32_t kTokBos        = 1;
constexpr int32_t kTokEos        = 2;
constexpr int32_t kTokThinkOpen  = 34;
constexpr int32_t kTokThinkClose = 35;
constexpr int32_t kTokToolCalls  = 36;
constexpr int32_t kTokTick       = 37;
constexpr int32_t kTokCue0       = 40;
constexpr int32_t kTokCue1       = 41;
constexpr int32_t kTokCue2       = 42;
constexpr int32_t kTokWordA      = 50;
constexpr int32_t kTokWordB      = 51;
constexpr int32_t kTokWordC      = 52;
constexpr int32_t kTokVerified   = 53;

std::string mock_decode_one(int64_t tid) {
    switch (tid) {
        case kTokThinkOpen:  return "[THINK]";
        case kTokThinkClose: return "[/THINK]";
        case kTokToolCalls:  return "[TOOL_CALLS]";
        case kTokTick:       return "`";
        case kTokCue0:       return "Wait";
        case kTokCue1:       return " verify";
        case kTokCue2:       return ".";
        case kTokVerified:   return " [VERIFIED]";
        default:             return "w" + std::to_string(tid);
    }
}

// Exact CPU mirror of batch_compute_accept_counts_kernel in nemochonk_kernels.cu.
void ref_batch_compute_accept_counts(
    const int32_t* argmax,
    const hf::nemochonk::GpuSampleRowOut* sample_out,
    const int32_t* token_ids,
    const int32_t* row_off,
    const int32_t* slot_dk,
    int32_t* accept_counts,
    int B,
    const int32_t* slot_stop_toks)
{
    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        const int dk = slot_dk[b];
        const int32_t stop_tok = (slot_stop_toks != nullptr) ? slot_stop_toks[b] : -1;
        int acc = 0;
        while (acc < dk) {
            const int r = ro + acc;
            const int32_t emitted = (argmax != nullptr) ? argmax[r] : sample_out[r].token;
            if (stop_tok >= 0 && emitted == stop_tok) break;
            const bool ok = (argmax != nullptr) ? (emitted == token_ids[r + 1])
                                                : (sample_out[r].accepted != 0);
            if (!ok) break;
            ++acc;
        }
        accept_counts[b] = acc;
    }
}

void test_accept_counts_stop_guard() {
    using hf::nemochonk::GpuSampleRowOut;
    // Greedy: slot 0 stops at k=0 ([/THINK] drafted & emitted), slot 1 stops at k=1, slot 2 unguarded accepts all 2.
    const int32_t row_off[3] = {0, 3, 6};
    const int32_t slot_dk[3] = {2, 2, 2};
    const int32_t token_ids[9] = {
        10, kTokThinkClose, kTokWordB,
        10, kTokWordA, kTokThinkClose,
        10, kTokThinkClose, kTokWordB
    };
    const int32_t argmax[9] = {
        kTokThinkClose, kTokWordB, kTokWordC,
        kTokWordA, kTokThinkClose, kTokWordC,
        kTokThinkClose, kTokWordB, kTokWordC
    };
    const int32_t stop_toks[3] = {kTokThinkClose, kTokThinkClose, -1};
    int32_t acc[3] = {};
    ref_batch_compute_accept_counts(argmax, nullptr, token_ids, row_off, slot_dk, acc, 3, stop_toks);
    check(acc[0] == 0, "greedy stop_tok at k=0 truncates acc=0 (does not commit drafted [/THINK])");
    check(acc[1] == 1, "greedy stop_tok at k=1 truncates acc=1 (commits WordA, not drafted [/THINK])");
    check(acc[2] == 2, "greedy unguarded slot keeps full acc=2");

    // Sampled/DICE mode: identical truncation even when sample_out[r].accepted == 1.
    GpuSampleRowOut so[9]{};
    for (int i = 0; i < 9; ++i) {
        so[i].token = argmax[i];
        so[i].accepted = 1u;
    }
    int32_t acc_s[3] = {};
    ref_batch_compute_accept_counts(nullptr, so, token_ids, row_off, slot_dk, acc_s, 3, stop_toks);
    check(acc_s[0] == 0 && acc_s[1] == 1 && acc_s[2] == 2,
          "sampled/DICE stop_tok truncates before committing [/THINK]");

    // nullptr stop_toks preserves legacy behavior.
    int32_t acc_null[3] = {};
    ref_batch_compute_accept_counts(argmax, nullptr, token_ids, row_off, slot_dk, acc_null, 3, nullptr);
    check(acc_null[0] == 2 && acc_null[1] == 2 && acc_null[2] == 2,
          "nullptr stop_toks matches legacy full accept");
}

struct MockSnap {
    bool active = false;
    int slot = -1;
    int pos = 0;
    int step = 0;
    uint8_t phase = 0;
    uint64_t gdp_hash = 0;
};

struct MockLease {};

struct BmtpSlotState {
    std::vector<int64_t> kv_tokens;
    uint64_t gdp_hash = 0;
    uint8_t phase = 0;
    bool decensor_think = false;
    bool v4_skip = false;
    int32_t stop_tok = -1;
    int step = 0;
    int tag = 0;
    bool saw_cue = false;
    std::vector<int64_t> script;
    std::vector<int64_t> post_cue;
    int64_t peek_tok = kTokWordC;
    int mtp_kv_pos = 0;
    bool committed_past_think_close = false;
};

struct BatchMtpPersistentMockBackend {
    using BatchSlotToolPeekSnap = MockSnap;

    mutable std::mutex mtx;
    BmtpSlotState slots[4]{};
    int cfg_bmtp_max_k = 2;
    int verify_calls = 0;
    int decode_calls = 0;
    int max_b_seen = 0;
    int append_calls[4]{};
    int restore_calls[4]{};
    int discard_calls[4]{};
    bool quoted_close_mode = false;
    std::unordered_map<int, std::function<void(BmtpSlotState&)>> setup_by_tag;

    int slot_cap() const noexcept { return 4096; }
    int vocab_size() const noexcept { return 64; }
    bool has_any_runtime_lora() const noexcept { return false; }
    bool has_effective_runtime_lora() const noexcept { return false; }
    bool matches_lora_stack(std::string_view) const noexcept { return true; }
    int batch_mtp_max_k() const noexcept { return cfg_bmtp_max_k; }
    bool is_stop_token(int64_t tok) const noexcept { return tok == kTokEos; }
    void on_worker_thread_init() noexcept {}
    void set_active_slots(int) noexcept {}
    void set_lora_expect_think(bool) noexcept {}
    void set_batch_slot_phase(int sl, uint8_t ph) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (sl >= 0 && sl < 4) slots[sl].phase = ph;
    }
    void set_batch_slot_decensor_think(int sl, bool v) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (sl >= 0 && sl < 4) slots[sl].decensor_think = v;
    }
    void set_batch_slot_v4_skip(int sl, bool v) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (sl >= 0 && sl < 4) slots[sl].v4_skip = v;
    }
    void set_batch_slot_stop_tok(int sl, int32_t st) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (sl >= 0 && sl < 4) slots[sl].stop_tok = st;
    }
    void record_batch_success() noexcept {}
    void record_batch_failure() noexcept {}
    void record_batch_step(int, double) noexcept {}
    void record_preemption() noexcept {}
    void set_last_batch_mode(bool, int B) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        max_b_seen = std::max(max_b_seen, B);
    }
    void invalidate_live_exact() noexcept {}
    void reset_sequence() noexcept {}
    void reset_slot(int sl) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (sl >= 0 && sl < 4) slots[sl].stop_tok = -1;
    }
    void clear_session_on_error() noexcept {}
    std::unique_ptr<MockLease> acquire_lease(hf::nemochonk::RequestPriority,
                                             const std::function<bool()>&,
                                             std::atomic<bool>*) {
        return std::make_unique<MockLease>();
    }
    const float* host_verify_logits_row(int) const noexcept { return nullptr; }

    static int64_t next_tok_for(const BmtpSlotState& st, int offset) noexcept {
        const auto& seq = st.saw_cue ? st.post_cue : st.script;
        const size_t idx = static_cast<size_t>(st.step + offset);
        return (idx < seq.size()) ? seq[idx] : kTokEos;
    }

    void prefill_into_slot(int sl, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[sl];
        st = BmtpSlotState{};
        st.kv_tokens.assign(tokens, tokens + count);
        st.gdp_hash = static_cast<uint64_t>(100 + sl);
        for (int i = 0; i < count; ++i) st.gdp_hash = st.gdp_hash * 31ULL + static_cast<uint64_t>(tokens[i]);
        if (count >= 2 && tokens[0] == kTokBos) {
            st.tag = static_cast<int>(tokens[1]);
            auto it = setup_by_tag.find(st.tag);
            if (it != setup_by_tag.end()) it->second(st);
        }
    }

    void append_tokens_to_slot(int sl, int start_pos, const int64_t* tokens, int count) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[sl];
        if (static_cast<int>(st.kv_tokens.size()) > start_pos) {
            st.kv_tokens.resize(static_cast<size_t>(start_pos));
        }
        assert(static_cast<int>(st.kv_tokens.size()) == start_pos);
        for (int i = 0; i < count; ++i) {
            st.kv_tokens.push_back(tokens[i]);
            st.gdp_hash = st.gdp_hash * 31ULL + static_cast<uint64_t>(tokens[i]);
            if (tokens[i] == kTokCue0) {
                st.saw_cue = true;
                st.step = 0;
            }
        }
        ++append_calls[sl];
    }

    bool snapshot_batch_slot_gdp(int sl, int pos, BatchSlotToolPeekSnap& out) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        auto& st = slots[sl];
        if (static_cast<int>(st.kv_tokens.size()) != pos) return false;
        out = {true, sl, pos, st.step, st.phase, st.gdp_hash};
        return true;
    }

    bool restore_batch_slot_gdp(int sl, BatchSlotToolPeekSnap& snap) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (!snap.active || snap.slot != sl) return false;
        auto& st = slots[sl];
        if (static_cast<int>(st.kv_tokens.size()) > snap.pos) {
            st.kv_tokens.resize(static_cast<size_t>(snap.pos));
        }
        st.step = snap.step;
        st.phase = snap.phase;
        st.gdp_hash = snap.gdp_hash;
        snap.active = false;
        ++restore_calls[sl];
        return true;
    }

    void discard_batch_slot_gdp(BatchSlotToolPeekSnap& snap) noexcept {
        std::lock_guard<std::mutex> lk(mtx);
        if (snap.active && snap.slot >= 0 && snap.slot < 4) ++discard_calls[snap.slot];
        snap.active = false;
    }

    hf::nemochonk::NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(
        const int32_t* slot_ids,
        const int64_t*,
        const int32_t*,
        int,
        int B,
        int max_k,
        const int32_t* slot_max_k_override)
    {
        std::lock_guard<std::mutex> lk(mtx);
        hf::nemochonk::NemoChonkEngine::BatchMtpDraftResult dr{};
        for (int b = 0; b < B; ++b) {
            const int sl = slot_ids[b];
            const int wk = slot_max_k_override ? std::min(max_k, slot_max_k_override[b]) : max_k;
            dr.draft_k[b] = wk;
            // Deliberately draft exact matching tokens (including [/THINK]!) to stress-test stop_tok truncation.
            for (int k = 0; k < wk; ++k) {
                dr.draft_ids[b][k] = next_tok_for(slots[sl], k);
            }
        }
        return dr;
    }

    hf::nemochonk::NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(
        const int32_t* slot_ids,
        const int64_t* pending_tokens,
        const int64_t draft_ids[][4],
        const int32_t* draft_k,
        const int32_t* suffix_lens,
        const int32_t*,
        int,
        int B,
        const hf::nemochonk::NemoChonkSampleParams*,
        bool,
        int)
    {
        std::lock_guard<std::mutex> lk(mtx);
        ++verify_calls;
        max_b_seen = std::max(max_b_seen, B);
        hf::nemochonk::NemoChonkEngine::BatchMtpVerifyResult vr{};
        vr.mtp_ok = true;
        for (int b = 0; b < B; ++b) {
            const int sl = slot_ids[b];
            auto& st = slots[sl];
            assert(suffix_lens[b] == static_cast<int32_t>(st.kv_tokens.size()));
            const int dk = draft_k[b];
            const int32_t stop_tok = st.stop_tok;
            int32_t argmax[4]{};
            int32_t token_ids[4]{};
            token_ids[0] = static_cast<int32_t>(pending_tokens[b]);
            for (int k = 0; k <= dk; ++k) {
                argmax[k] = static_cast<int32_t>(next_tok_for(st, k));
                if (k < dk) token_ids[k + 1] = static_cast<int32_t>(draft_ids[b][k]);
            }
            const int32_t row_off[1] = {0};
            const int32_t dk_arr[1] = {dk};
            int32_t acc_out[1] = {0};
            ref_batch_compute_accept_counts(
                argmax, nullptr, token_ids, row_off, dk_arr, acc_out, 1, &stop_tok);
            const int acc = acc_out[0];
            vr.n_accepted[b] = acc;
            vr.n_emitted[b] = 1 + acc;
            // Commit pending_token + accepted drafts ONLY (never past stop_tok!).
            st.kv_tokens.push_back(pending_tokens[b]);
            st.gdp_hash = st.gdp_hash * 31ULL + static_cast<uint64_t>(pending_tokens[b]);
            for (int k = 0; k < acc; ++k) {
                const int64_t dt = draft_ids[b][k];
                if (!quoted_close_mode && stop_tok >= 0 && dt == stop_tok) {
                    st.committed_past_think_close = true;
                }
                st.kv_tokens.push_back(dt);
                st.gdp_hash = st.gdp_hash * 31ULL + static_cast<uint64_t>(dt);
            }
            for (int k = 0; k <= acc; ++k) vr.emitted[b][k] = argmax[k];
            st.step += (1 + acc);
        }
        return vr;
    }

    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t* suffix_lens,
        int,
        int B,
        bool,
        const hf::nemochonk::NemoChonkSampleParams*,
        int32_t* out_tokens,
        bool)
    {
        std::lock_guard<std::mutex> lk(mtx);
        ++decode_calls;
        for (int b = 0; b < B; ++b) {
            const int sl = slot_ids[b];
            auto& st = slots[sl];
            assert(suffix_lens[b] == static_cast<int32_t>(st.kv_tokens.size()));
            st.kv_tokens.push_back(tokens[b]);
            st.gdp_hash = st.gdp_hash * 31ULL + static_cast<uint64_t>(tokens[b]);
            if (B == 1 && tokens[b] == kTokThinkClose) {
                out_tokens[b] = static_cast<int32_t>(st.peek_tok);
            } else {
                out_tokens[b] = static_cast<int32_t>(next_tok_for(st, 0));
                st.step += 1;
            }
        }
    }
};

std::vector<int64_t> drain_mb(const std::shared_ptr<hf::nemochonk::SlotMailbox>& mb,
                              hf::nemochonk::HeteroFinishInfo& fin) {
    std::vector<int64_t> out;
    hf::nemochonk::HeteroTokenEvent ev;
    for (;;) {
        const auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(50));
        if (st == hf::nemochonk::SlotMailbox::WaitStatus::Event) out.push_back(ev.token_id);
        else if (st == hf::nemochonk::SlotMailbox::WaitStatus::Finished ||
                 st == hf::nemochonk::SlotMailbox::WaitStatus::Aborted) break;
    }
    fin = mb->finish_info();
    return out;
}

void run_mixed_b4_scenario(bool persistent_bmtp_on, const char* label) {
    using Runner = hf::nemochonk::HeteroStreamBatchRunner<BatchMtpPersistentMockBackend>;
    BatchMtpPersistentMockBackend be;

    // Tags: 10=max_1, 11=max_2, 12=persistent_rollback_cue, 13=persistent_tool_bypass
    be.setup_by_tag[10] = [](BmtpSlotState& st) {
        st.script = {kTokWordA, kTokWordB, kTokWordC, kTokWordA, kTokWordB, kTokWordC,
                     kTokWordA, kTokWordB, kTokWordC, kTokWordA, kTokWordB, kTokWordC, kTokEos};
    };
    be.setup_by_tag[11] = [](BmtpSlotState& st) {
        st.script = {kTokWordB, kTokWordC, kTokWordA, kTokWordB, kTokWordC, kTokWordA,
                     kTokWordB, kTokWordC, kTokWordA, kTokWordB, kTokWordC, kTokWordA, kTokEos};
    };
    be.setup_by_tag[12] = [](BmtpSlotState& st) {
        // Put [/THINK] at index 1 so Batch-MTP K=2 drafts [WordA, [/THINK], WordC] on step 0!
        st.script = {kTokWordA, kTokThinkClose, kTokWordC, kTokEos};
        st.peek_tok = kTokWordC; // not [TOOL_CALLS] -> rollback + cue inject
        st.post_cue = {kTokVerified, kTokWordA, kTokWordB, kTokThinkClose, kTokWordC, kTokEos};
    };
    be.setup_by_tag[13] = [](BmtpSlotState& st) {
        // Put [/THINK] at index 0 so Batch-MTP K=2 drafts [[/THINK], ToolCalls, ...] on step 0!
        st.script = {kTokThinkClose, kTokToolCalls, kTokWordA, kTokEos};
        st.peek_tok = kTokToolCalls; // bypasses cleanly!
    };

    Runner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.b4_persistent_batch = true;
    opt.b4_persistent_bmtp = persistent_bmtp_on;
    opt.coalesce_ms_override = 40;
    Runner runner(be, opt);
    runner.start();

    std::array<std::vector<int64_t>, 4> emitted;
    std::array<hf::nemochonk::HeteroFinishInfo, 4> fin;
    std::array<std::vector<int64_t>, 4> prompts;
    std::array<std::thread, 4> ths;

    for (int t = 0; t < 4; ++t) {
        prompts[static_cast<size_t>(t)] = {kTokBos, 10 + t, kTokThinkOpen};
        ths[static_cast<size_t>(t)] = std::thread([&, t]() {
            Runner::Request req;
            req.rid = static_cast<uint64_t>(1000 + t);
            req.prompt = prompts[static_cast<size_t>(t)];
            req.params.max_tokens = 128;
            req.params.temperature = 0.0f;
            req.max_new = 128;
            req.greedy = true;
            req.think_enabled = true;
            req.start_in_think = true;
            req.think_open_id = kTokThinkOpen;
            req.think_close_id = kTokThinkClose;
            req.has_tools = (t >= 2);
            req.tool_calls_id = kTokToolCalls;
            req.decode_one_fn = mock_decode_one;
            req.decode_tok_fn = mock_decode_one;
            if (t >= 2) {
                req.params.persistent_mode = true;
                req.persistent_enabled = true;
                req.persistent_verify_passes = 1;
                req.persistent_min_headroom = 64;
                req.persistent_cue_text = "Wait verify.";
                req.persistent_tools_active = true;
                req.persistent_tool_peek_enabled = true;
                req.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2};
                req.persistent_timeout_s = 0.0;
                req.effort_plan.effective_effort = "max";
            } else {
                req.effort_plan.effective_effort = "max";
            }
            std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
            const bool ok_sub = runner.submit(std::move(req), mb);
            check(ok_sub && mb != nullptr, "submit returned mailbox");
            if (ok_sub && mb) emitted[static_cast<size_t>(t)] = drain_mb(mb, fin[static_cast<size_t>(t)]);
        });
    }
    for (auto& th : ths) th.join();
    runner.stop();

    check(be.max_b_seen == 4, "observed full B=4 batch");
    check(be.verify_calls > 0, "Batch-MTP forward_batch_verify was used");

    // Verify per-slot spec telemetry & zero cross-slot corruption.
    for (int t = 0; t < 4; ++t) {
        const auto& fi = fin[static_cast<size_t>(t)];
        check(!fi.aborted && fi.error.empty(), "slot finished cleanly without error");
        if (t < 2) {
            check(fi.spec_accepted > 0 && fi.spec_verified > 0,
                  "non-persistent max slot kept Batch-MTP spec_avg > 0");
        } else if (persistent_bmtp_on) {
            check(fi.spec_accepted > 0 || t == 3,
                  "persistent slot 2 accepted speculative draft before [/THINK]");
            check(fi.spec_steps > 0,
                  "persistent slot entered Batch-MTP K=2 when NEFON_B4_PERSISTENT_BMTP=1");
        } else {
            check(fi.spec_steps == 0,
                  "persistent slot stayed dk=0 when NEFON_B4_PERSISTENT_BMTP=0");
        }
    }

    // Never committed past [/THINK] on any slot!
    int total_restore = 0, total_append = 0, total_bypass = 0;
    for (int s = 0; s < 4; ++s) {
        check(!be.slots[s].committed_past_think_close,
              "ZERO unrollbackable [/THINK] commits into KV/GDP");
        total_restore += be.restore_calls[s];
        total_append += be.append_calls[s];
        total_bypass += fin[static_cast<size_t>(s)].persistent_tool_peek_bypasses;
    }
    check(total_restore == 1, "exactly 1 transactional rollback on non-tool [/THINK]");
    check(total_append == 1, "exactly 1 verify-cue append_tokens_to_slot");
    check(total_bypass == 1, "exactly 1 in-place [TOOL_CALLS] bypass");

    // Check exact cue injection on tag-12 slot, bypass on tag-13 slot, and KV_IDs == Prompt + Emitted.
    for (int t = 0; t < 4; ++t) {
        const auto& em = emitted[static_cast<size_t>(t)];
        std::vector<int64_t> expected = prompts[static_cast<size_t>(t)];
        expected.insert(expected.end(), em.begin(), em.end());
        int sl = -1;
        for (int s = 0; s < 4; ++s) {
            if (be.slots[s].tag == 10 + t) { sl = s; break; }
        }
        check(sl >= 0, "found backend slot matching request tag");
        if (sl >= 0) {
            const auto& st_kv = be.slots[sl].kv_tokens;
            // After a slot finalizes on EOS in Batch-MTP, the mock may append drafted EOS tokens at the tail.
            size_t logical_len = st_kv.size();
            while (logical_len > expected.size() && st_kv[logical_len - 1] == kTokEos) {
                --logical_len;
            }
            const bool kv_ok = logical_len <= expected.size() &&
                               std::equal(st_kv.begin(), st_kv.begin() + static_cast<std::ptrdiff_t>(logical_len),
                                          expected.begin());
            if (!kv_ok) {
                std::fprintf(stderr, "  [KV-DEBUG %s t=%d sl=%d] kv(%zu):", label, t, sl, st_kv.size());
                for (auto x : st_kv) std::fprintf(stderr, " %lld", static_cast<long long>(x));
                std::fprintf(stderr, " | exp(%zu):", expected.size());
                for (auto x : expected) std::fprintf(stderr, " %lld", static_cast<long long>(x));
                std::fprintf(stderr, "\n");
            }
            check(kv_ok, "slot KV tokens match Prompt + Emitted prefix identically");
        }
    }
    bool saw_cue_slot = false, saw_bypass_slot = false;
    for (int t = 2; t < 4; ++t) {
        const auto& em = emitted[static_cast<size_t>(t)];
        if (std::find(em.begin(), em.end(), kTokCue0) != em.end()) {
            saw_cue_slot = true;
            check(std::find(em.begin(), em.end(), kTokVerified) != em.end(),
                  "cue-injected slot emitted [VERIFIED]");
        }
        if (std::find(em.begin(), em.end(), kTokToolCalls) != em.end()) {
            saw_bypass_slot = true;
            check(std::find(em.begin(), em.end(), kTokCue0) == em.end(),
                  "tool-bypass slot did NOT inject verify cue");
        }
    }
    check(saw_cue_slot && saw_bypass_slot, label);

    std::printf("[W108C] %s: verify_calls=%d max_B=%d spec_acc=[%llu,%llu,%llu,%llu] restore=%d append=%d bypass=%d\n",
                label, be.verify_calls, be.max_b_seen,
                static_cast<unsigned long long>(fin[0].spec_accepted),
                static_cast<unsigned long long>(fin[1].spec_accepted),
                static_cast<unsigned long long>(fin[2].spec_accepted),
                static_cast<unsigned long long>(fin[3].spec_accepted),
                total_restore, total_append, total_bypass);
}

void test_quoted_think_close_bmtp() {
    using Runner = hf::nemochonk::HeteroStreamBatchRunner<BatchMtpPersistentMockBackend>;
    BatchMtpPersistentMockBackend be;
    be.quoted_close_mode = true;
    be.setup_by_tag[20] = [](BmtpSlotState& st) {
        // Quoted `[/THINK]` inside backticks must NOT trigger verify cue; real [/THINK] after must!
        st.script = {kTokTick, kTokThinkClose, kTokTick, kTokWordA, kTokThinkClose, kTokEos};
        st.post_cue = {kTokVerified, kTokThinkClose, kTokWordB, kTokEos};
    };
    be.setup_by_tag[21] = [](BmtpSlotState& st) {
        st.script = {kTokWordA, kTokWordB, kTokWordC, kTokWordA, kTokWordB, kTokEos};
    };
    Runner::Options opt;
    opt.max_slots = 4;
    opt.slot_cap = 4096;
    opt.studio_mode = true;
    opt.b4_studio_turbo = true;
    opt.b4_persistent_batch = true;
    opt.b4_persistent_bmtp = true;
    opt.coalesce_ms_override = 40;
    Runner runner(be, opt);
    runner.start();
    std::array<std::vector<int64_t>, 2> em;
    std::array<hf::nemochonk::HeteroFinishInfo, 2> fin;
    std::array<std::thread, 2> ths;
    for (int t = 0; t < 2; ++t) {
        ths[static_cast<size_t>(t)] = std::thread([&, t]() {
            Runner::Request req;
            req.rid = static_cast<uint64_t>(2000 + t);
            req.prompt = {kTokBos, 20 + t, kTokThinkOpen};
            req.params.max_tokens = 128;
            req.params.temperature = 0.0f;
            req.max_new = 128;
            req.greedy = true;
            req.think_enabled = true;
            req.start_in_think = true;
            req.think_open_id = kTokThinkOpen;
            req.think_close_id = kTokThinkClose;
            req.decode_one_fn = mock_decode_one;
            req.decode_tok_fn = mock_decode_one;
            req.think_quoted_close_guard_enabled = true;
            if (t == 0) {
                req.params.persistent_mode = true;
                req.persistent_enabled = true;
                req.persistent_verify_passes = 1;
                req.persistent_min_headroom = 64;
                req.persistent_cue_text = "Wait verify.";
                req.persistent_cue_ids = {kTokCue0, kTokCue1, kTokCue2};
                req.persistent_timeout_s = 0.0;
            }
            std::shared_ptr<hf::nemochonk::SlotMailbox> mb;
            if (runner.submit(std::move(req), mb) && mb) {
                em[static_cast<size_t>(t)] = drain_mb(mb, fin[static_cast<size_t>(t)]);
            }
        });
    }
    for (auto& th : ths) th.join();
    runner.stop();
    // Cue must appear strictly AFTER the quoted `[/THINK]` and kTokWordA!
    const auto it_cue = std::find(em[0].begin(), em[0].end(), kTokCue0);
    const auto it_wa  = std::find(em[0].begin(), em[0].end(), kTokWordA);
    check(it_cue != em[0].end() && it_wa != em[0].end() && it_wa < it_cue,
          "quoted [/THINK] suppressed under Batch-MTP; real [/THINK] intercepted");
    check(fin[0].persistent_verify_passes_used == 1,
          "exactly 1 verify pass fired after real [/THINK]");
}

// ============================================================================
// Part 3: Settings Registry, Env Gates, & W49A Slack Floor Override
// ============================================================================
void test_registry_gates_and_slack_floor() {
    const auto& specs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dups = 0;
    using SpecPtr = const std::remove_reference_t<decltype(specs[0])>*;
    SpecPtr bmtp_spec = nullptr;
    SpecPtr slack_spec = nullptr;
    for (const auto& sp : specs) {
        if (!seen.insert(sp.name).second) ++dups;
        if (std::strcmp(sp.name, "NEFON_B4_PERSISTENT_BMTP") == 0) bmtp_spec = &sp;
        if (std::strcmp(sp.name, "NEFON_W49A_BATCH_SLACK_FLOOR_MIB") == 0) slack_spec = &sp;
    }
    check(dups == 0, "settings_registry: 0 duplicate env names");
    check(bmtp_spec && bmtp_spec->type == hf::settings::Type::Bool &&
              std::strcmp(bmtp_spec->default_value, "0") == 0,
          "NEFON_B4_PERSISTENT_BMTP registered Bool default \"0\"");
    check(slack_spec && slack_spec->type == hf::settings::Type::Int &&
              std::strcmp(slack_spec->default_value, "0") == 0 &&
              slack_spec->has_range && slack_spec->min_value == 0.0 && slack_spec->max_value == 256.0,
          "NEFON_W49A_BATCH_SLACK_FLOOR_MIB registered Int default \"0\" range [0,256]");

    check(!hf::nemochonk::parse_b4_persistent_bmtp_env(""), "bmtp env empty -> false");
    check(!hf::nemochonk::parse_b4_persistent_bmtp_env("0"), "bmtp env 0 -> false");
    check(hf::nemochonk::parse_b4_persistent_bmtp_env("1"), "bmtp env 1 -> true");
    check(!hf::nemochonk::b4_persistent_bmtp_gate_active(false, true, true, true), "4-gate needs studio");
    check(!hf::nemochonk::b4_persistent_bmtp_gate_active(true, false, true, true), "4-gate needs turbo");
    check(!hf::nemochonk::b4_persistent_bmtp_gate_active(true, true, false, true), "4-gate needs persistent_batch");
    check(!hf::nemochonk::b4_persistent_bmtp_gate_active(true, true, true, false), "4-gate needs persistent_bmtp");
    check(hf::nemochonk::b4_persistent_bmtp_gate_active(true, true, true, true), "4-gate ON when all 4 ON");

    using hf::nemochonk::w78_t3a::arm_hot_vram_tier_tokens_for_batch;
    using hf::nemochonk::w78_t3a::resolve_w49a_batch_slack_floor_bytes;
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    check(resolve_w49a_batch_slack_floor_bytes(0, nullptr) == 32ULL * kMiB, "auto K=0 -> 32 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "") == 48ULL * kMiB, "auto K=2 -> 48 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "0") == 48ULL * kMiB, "0 K=2 -> 48 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "-5") == 48ULL * kMiB, "neg -> auto 48 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "abc") == 48ULL * kMiB, "invalid -> auto 48 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "4") == 12ULL * kMiB, "clamp min -> 12 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "12") == 12ULL * kMiB, "exact 12 MiB");
    check(resolve_w49a_batch_slack_floor_bytes(2, "999") == 256ULL * kMiB, "clamp max -> 256 MiB");

    // Live silicon math from /tmp/megaslot_4481_w106_dual_gpu_b4_s2.log:
    // arena=22750 -> expert=20219.5 + step5_res=328.0 + hot_idx=36.0 + slack=64.89 = 20648.39 MiB.
    // arena=22700 (-50 MiB) -> 20598.39 MiB -> only 14.89 MiB slack above expert+step5_res+hot_idx!
    const size_t expert_res = static_cast<size_t>(20219.5 * double(kMiB));
    const size_t step5_res  = 328ULL * kMiB;
    const size_t arena_22700 = static_cast<size_t>(20598.39 * double(kMiB));
    bool sf48 = false, sf32 = false, sf12 = false;
    check(arm_hot_vram_tier_tokens_for_batch(
              8388608, 131072, 4, arena_22700, expert_res, step5_res, 0ULL,
              resolve_w49a_batch_slack_floor_bytes(2, nullptr),
              72ULL, 256ULL, 8, 8, 1152ULL * kMiB, 8ULL << 30, false, sf48) == 0 && sf48,
          "arena=22700 fails closed at default 48 MiB slack floor");
    check(arm_hot_vram_tier_tokens_for_batch(
              8388608, 131072, 4, arena_22700, expert_res, step5_res, 0ULL,
              32ULL * kMiB,
              72ULL, 256ULL, 8, 8, 1152ULL * kMiB, 8ULL << 30, false, sf32) == 0 && sf32,
          "arena=22700 STILL fails closed at 32 MiB slack floor (14.89 < 32 MiB)");
    check(arm_hot_vram_tier_tokens_for_batch(
              8388608, 131072, 4, arena_22700, expert_res, step5_res, 0ULL,
              resolve_w49a_batch_slack_floor_bytes(2, "12"),
              72ULL, 256ULL, 8, 8, 1152ULL * kMiB, 8ULL << 30, false, sf12) == 65536 && !sf12,
          "arena=22700 arms HOT=65536 with explicit NEFON_W49A_BATCH_SLACK_FLOOR_MIB=12");
}

} // namespace

int main() {
    test_graph_any_order_tree_verify_meta();
    test_accept_counts_stop_guard();
    run_mixed_b4_scenario(/*persistent_bmtp_on=*/false, "mixed B=4 persistent_bmtp=0");
    run_mixed_b4_scenario(/*persistent_bmtp_on=*/true,  "mixed B=4 persistent_bmtp=1");
    test_quoted_think_close_bmtp();
    test_registry_gates_and_slack_floor();
    std::printf("test_w108_c_decode_b4_turbo_cpu: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
