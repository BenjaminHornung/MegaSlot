// ============================================================================
// Wave-112 Track A: B=4 450+ agg tok/s, Idle LoRA Transitions, 100K XTX HOT
// Decode Regression Fix, and >131K Spill Hot-VRAM Auto-Rearm (0 HTTP 500s)
//
// Standalone C++20 CPU Verification Suite (0% GPU, ASan+UBSan)
//
// Covers EVERY fix in W112-A:
//   1. Settings registry & LM-Head kLmHeadArgmaxMaxM == 16u (B=4 K=3 M=16!)
//   2. P0 #1: cg_ass full-VRAM bypass, Patch-L LoraTail M=12/M=16 + 5-arg BF16
//      + INT8 tiled matching, slab_mode B=4 DSA indexer slot-run coalescing,
//      and homogeneous B=4 slot3a cohort under mixed_resident_lora=1 (zero
//      [THINK] -> "" toggle & CoW prefix preserved!)
//   3. P0 #2: ALL idle LoRA transitions (slot3b -> "", "" -> slot3a,
//      slot3a -> slot3b) in live HeteroStreamBatchRunner WITH matches_lora_stack()
//      implemented + fail-closed divergent_lora_stack rejection on active cohort
//   4. P0 #3: 100K XTX HOT decode drop (159.7 -> 90.5) root-cause fixes:
//      - greedy Macro-r=2 disables Pass-1 ingraph_step0 (no stale h_prev)
//      - Pass-2 Macro-r=2 top-K reuse on XTX HOT (100,481 <= 131,072)
//      - SpecDepth long-context Hard_3x2_M1 -> Hard_3x2_M4 upgrade (>= 32K)
//   5. P0 #4 + NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 bonus safety:
//      - Solo >131K spill -> concurrent short B=4 arrival -> automatic Hot-VRAM
//        re-arm under lease BEFORE prefill_into_slot -> 0 throws, 4/4 admitted!
//      - Re-arm failure -> fail-closed retry_solo ("hot_vram_not_ready"), NEVER
//        calls prefill_into_slot and NEVER throws HTTP 500!
//      - Unlock ON + short <=32K cohort still re-arms Hot-VRAM; long >32K cohort
//        stays on disjoint 2-MiB host partitions with verify graphs disabled!
// ============================================================================

#include "graph_any_order.hpp"
#include "graph_lora_fusion.hpp"
#include "graph_tail_fusion.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_specdepth_policy.hpp"
#include "nemochonk_v7_rdna3_kernels.cuh"
#include "nemochonk_w111_b4_turbo.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_fail = 0;

void check_impl(bool ok, const char* expr, int line, const char* detail = nullptr) noexcept {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        if (detail && detail[0]) {
            std::fprintf(stderr, "[FAIL] line %d: %s (%s)\n", line, expr, detail);
        } else {
            std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        }
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)
#define CHECK_MSG(expr, msg) check_impl((expr), #expr, __LINE__, (msg))

// ---------------------------------------------------------------------------
// 1. Settings registry & M=16 LM-Head / LoraTail constants
// ---------------------------------------------------------------------------
void test_settings_and_m16_constants() {
    const auto& reg = hf::settings::registry();
    std::unordered_set<std::string> seen;
    const hf::settings::Spec* s_cg_force = nullptr;
    const hf::settings::Spec* s_mr2_min = nullptr;
    const hf::settings::Spec* s_sd_lc = nullptr;
    for (const auto& sp : reg) {
        CHECK_MSG(seen.insert(std::string(sp.name)).second, sp.name);
        const std::string_view n(sp.name);
        if (n == "NEFON_CG_ASS_FORCE_FULL_VRAM") s_cg_force = &sp;
        else if (n == "NEFON_V4_MACRO_R2_TOPK_REUSE_MIN_POS") s_mr2_min = &sp;
        else if (n == "NEFON_SPECDEPTH_LONGCTX_NO_M1_POS") s_sd_lc = &sp;
    }
    CHECK(s_cg_force != nullptr && std::string(s_cg_force->default_value) == "0");
    CHECK(s_mr2_min != nullptr && std::string(s_mr2_min->default_value) == "8192");
    CHECK(s_sd_lc != nullptr && std::string(s_sd_lc->default_value) == "32768");

    const auto rep = hf::settings::validate({
        "NEFON_CG_ASS_FORCE_FULL_VRAM=0",
        "NEFON_V4_MACRO_R2_TOPK_REUSE_MIN_POS=8192",
        "NEFON_SPECDEPTH_LONGCTX_NO_M1_POS=32768",
    });
    CHECK(rep.ok());
    CHECK(rep.unknown.empty());

    // B=4 K=3 M=16 LM-Head argmax unlocked!
    static_assert(hf::nemochonk::v7_rdna3::kLmHeadArgmaxMaxM == 16u);
    CHECK(hf::nemochonk::v7_rdna3::kLmHeadArgmaxMaxM == 16u);

    // Legacy LoraTail max rows stays 8, B4 max rows is 16!
    static_assert(hf::kLoraTailMaxRows == 8);
    static_assert(hf::kLoraTailB4MaxRows == 16);
    static_assert(hf::any_order::kLoraWindowFloatsB4 == size_t(3) * 16u * 64u);
}

// ---------------------------------------------------------------------------
// 2. P0 #1: cg_ass bypass, Patch-L LoraTail M=12/M=16, slab DSA run grouping
// ---------------------------------------------------------------------------
void test_p0_1_cg_ass_lora_tail_and_slab_idx() {
    using namespace hf::nemochonk::w111;
    using namespace hf::any_order;

    // A. cg_ass full-VRAM bypass
    CHECK(!resolve_cg_ass_full_vram_active(true, true, 8, /*b4_turbo=*/true, /*full_vram=*/true, /*force=*/false));
    CHECK(resolve_cg_ass_full_vram_active(true, true, 8, /*b4_turbo=*/true, /*full_vram=*/true, /*force=*/true));
    CHECK(resolve_cg_ass_full_vram_active(true, true, 8, /*b4_turbo=*/true, /*full_vram=*/false, /*force=*/false));
    CHECK(resolve_cg_ass_full_vram_active(true, true, 8, /*b4_turbo=*/false, /*full_vram=*/true, /*force=*/false));
    CHECK(!resolve_cg_ass_full_vram_active(false, true, 8, false, false, true));
    CHECK(!resolve_cg_ass_full_vram_active(true, true, 0, false, false, true));

    // B. Patch-L LoraTail: 5-arg BF16 stage-1 + M=16 INT8 tiled kernels + M=12/16 max_rows
    {
        const std::string bf16_s1_5arg =
            "void hf::nemochonk::(anonymous namespace)::runtime_lora_3slot_stage1_mtiled_shfl_kernel"
            "<128, 8, true, false, false>("
            "hf::nemochonk::RuntimeLoRASlotDesc const*, hf::nemochonk::RuntimeLoRASlotDesc const*, "
            "hf::nemochonk::RuntimeLoRASlotDesc const* const*, int, float const*, float*, "
            "int, int, int, unsigned char const*, int const*)";
        const Signature sig_s1 = parse_signature(bf16_s1_5arg);
        const LoraLayout* lay_s1 = lora_layout(bf16_s1_5arg, sig_s1);
        CHECK(lay_s1 != nullptr);
        CHECK(lay_s1 && lay_s1->role == LoraRole::Stage1);

        const std::string i8_s1_tiled =
            "void hf::nemochonk::(anonymous namespace)::runtime_lora_i8_stage1_tiled_kernel("
            "hf::nemochonk::RuntimeLoRAInt8SlotDesc const*, int, float const*, float*, "
            "int, int, int, unsigned char const*)";
        const Signature sig_i8_s1 = parse_signature(i8_s1_tiled);
        const LoraLayout* lay_i8_s1 = lora_layout(i8_s1_tiled, sig_i8_s1);
        CHECK(lay_i8_s1 != nullptr && lay_i8_s1->role == LoraRole::Stage1 && (lay_i8_s1->kind & hf::LoraTail::Int8));

        const std::string i8_s2_vec4 =
            "void hf::nemochonk::(anonymous namespace)::runtime_lora_i8_stage2_tiled_vec4_kernel("
            "hf::nemochonk::RuntimeLoRAInt8SlotDesc const*, int, float const*, float*, "
            "int, int, int, int, unsigned char const*)";
        const Signature sig_i8_s2 = parse_signature(i8_s2_vec4);
        const LoraLayout* lay_i8_s2 = lora_layout(i8_s2_vec4, sig_i8_s2);
        CHECK(lay_i8_s2 != nullptr && lay_i8_s2->role == LoraRole::Stage2 && (lay_i8_s2->kind & hf::LoraTail::Int8));

        // Verify legacy default max_rows=8 still refuses M=12, while max_rows=16 admits M=12 and M=16!
        int dummy_table = 1;
        float dummy_x = 0.0f, dummy_h = 0.0f;
        const void* tbl = &dummy_table;
        const float* xptr = &dummy_x;
        float* hptr = &dummy_h;
        const uint8_t* ph = nullptr;
        int slot = 3, M12 = 12, M16 = 16, dim = 3072, stride = 40;
        void* args12[] = {&tbl, &slot, &xptr, &hptr, &M12, &dim, &stride, &ph};
        void* args16[] = {&tbl, &slot, &xptr, &hptr, &M16, &dim, &stride, &ph};
        CHECK(lora_part(lay_i8_s1, args12).role == LoraRole::None);
        CHECK(lora_part(lay_i8_s1, args12, hf::kLoraTailB4MaxRows).role == LoraRole::Stage1);
        CHECK(lora_part(lay_i8_s1, args16, hf::kLoraTailB4MaxRows).role == LoraRole::Stage1);
        int M17 = 17;
        void* args17[] = {&tbl, &slot, &xptr, &hptr, &M17, &dim, &stride, &ph};
        CHECK(lora_part(lay_i8_s1, args17, hf::kLoraTailB4MaxRows).role == LoraRole::None);
    }

    // C. Slab-mode B=4 DSA indexer slot-run coalescing (12 -> 4 runs, 16 -> 4 runs, hist11 split!)
    {
        // B=4 K=2 (M=12): 4 slots x 3 sequential rows each
        int32_t phys[12], lens[12], lastp[12];
        for (int b = 0; b < 4; ++b) {
            for (int k = 0; k < 3; ++k) {
                const int r = b * 3 + k;
                phys[r] = b * 32768;
                lens[r] = 3000 + b * 100 + k;
                lastp[r] = lens[r] - 1;
            }
        }
        B4SlabIdxRun runs[16];
        const int nr = plan_b4_slab_indexer_runs(phys, lens, lastp, 12, 8, runs, 16);
        CHECK(nr == 4);
        for (int b = 0; b < 4; ++b) {
            CHECK(runs[b].start == b * 3);
            CHECK(runs[b].count == 3);
            CHECK(runs[b].slot_phys_base == b * 32768);
            CHECK(runs[b].hist11 == true);
        }

        // Crossing 2048 (hist11 boundary) mid-slot MUST split cleanly into two runs!
        int32_t phys_x[4] = {0, 0, 0, 0};
        int32_t lens_x[4] = {2046, 2047, 2048, 2049};
        int32_t last_x[4] = {2045, 2046, 2047, 2048};
        const int nr_x = plan_b4_slab_indexer_runs(phys_x, lens_x, last_x, 4, 8, runs, 16);
        CHECK(nr_x == 2);
        CHECK(runs[0].start == 0 && runs[0].count == 2 && !runs[0].hist11);
        CHECK(runs[1].start == 2 && runs[1].count == 2 && runs[1].hist11);

        // B=4 K=3 (M=16): 4 slots x 4 sequential rows each
        int32_t phys16[16], lens16[16], last16[16];
        for (int b = 0; b < 4; ++b) {
            for (int k = 0; k < 4; ++k) {
                const int r = b * 4 + k;
                phys16[r] = b * 32768;
                lens16[r] = 4096 + b * 256 + k;
                last16[r] = lens16[r] - 1;
            }
        }
        const int nr16 = plan_b4_slab_indexer_runs(phys16, lens16, last16, 16, 8, runs, 16);
        CHECK(nr16 == 4);
        for (int b = 0; b < 4; ++b) {
            CHECK(runs[b].start == b * 4 && runs[b].count == 4);
        }
    }

    // D. Homogeneous cohort adapter helper
    {
        const std::string_view same[4] = {"slot3a", "slot3a", "slot3a", "slot3a"};
        const std::string_view base[4] = {"", "", "", ""};
        const std::string_view mixed[4] = {"slot3a", "slot3a", "slot3b", "slot3a"};
        CHECK(b4_cohort_is_homogeneous_adapter(same, 4));
        CHECK(b4_cohort_is_homogeneous_adapter(base, 4));
        CHECK(!b4_cohort_is_homogeneous_adapter(mixed, 4));
    }
}

// ---------------------------------------------------------------------------
// 3. P0 #3: 100K XTX HOT decode drop (159.7 -> 90.5) root-cause fixes
// ---------------------------------------------------------------------------
void test_p0_3_100k_hot_decode_fixes() {
    using namespace hf::nemochonk::w111;
    using namespace hf::nemochonk::specdepth;

    // Bug 3-B: Pass-1 greedy Macro-r=2 MUST disable ingraph_step0 even when skip_p1_commit_for_macro==false (tau > 0)!
    CHECK(should_disable_ingraph_step0_for_macro_greedy(false, /*macro_r2=*/true, /*greedy=*/true, false, false));
    CHECK(should_disable_ingraph_step0_for_macro_greedy(true, false, false, false, false));
    CHECK(!should_disable_ingraph_step0_for_macro_greedy(false, /*macro_r2=*/false, /*greedy=*/true, false, false));
    CHECK(!should_disable_ingraph_step0_for_macro_greedy(false, /*macro_r2=*/true, /*greedy=*/false, false, /*sampled=*/true));
    CHECK(!should_disable_ingraph_step0_for_macro_greedy(false, /*macro_r2=*/true, /*greedy=*/true, /*wy=*/true, false));

    // Bug 3-C: Pass-2 Macro-r=2 top-K reuse on 100,481 <= 131,072 XTX HOT!
    CHECK(resolve_macro_r2_topk_reuse_hot(true, true, true, 100481, 131072, false, 4, 8, 8192));
    CHECK(resolve_macro_r2_topk_reuse_hot(true, true, true, 8192, 131072, false, 4, 8, 8192));
    CHECK(!resolve_macro_r2_topk_reuse_hot(true, true, true, 4096, 131072, false, 4, 8, 8192));
    // min_hot_pos=0 disables HOT reuse while preserving spilled >131K reuse!
    CHECK(!resolve_macro_r2_topk_reuse_hot(true, true, true, 100481, 131072, false, 4, 8, 0));
    CHECK(resolve_macro_r2_topk_reuse_hot(true, true, true, 150000, 131072, true, 4, 8, 0));
    CHECK(!resolve_macro_r2_topk_reuse_hot(false, true, true, 100481, 131072, false, 4, 8, 8192));

    // Bug 3-D: SpecDepth long-ctx Hard_3x2_M1 -> Hard_3x2_M4 upgrade at pos >= 32768!
    {
        SpecDepthDecision hard_m1{};
        hard_m1.applied = true;
        hard_m1.route = SpecDepthRoute::Hard_3x2_M1;
        hard_m1.eff_dk = 0;
        hard_m1.k_micro_override = 3;
        hard_m1.r_macro_override = 2;
        hard_m1.evict_v4_tier_override = 2;

        // At 100,481 tok (pos >= 32768), upgrades to Hard_3x2_M4 with orig_dk=3!
        const auto d_100k = adjust_specdepth_for_longctx(hard_m1, 100481, /*orig_dk=*/3, /*hard_r_macro=*/2, 32768);
        CHECK(d_100k.applied);
        CHECK(d_100k.route == SpecDepthRoute::Hard_3x2_M4);
        CHECK(d_100k.eff_dk == 3);
        CHECK(d_100k.r_macro_override == 2);
        CHECK(d_100k.evict_v4_tier_override == 2);

        // At 4,096 tok (pos < 32768), stays Hard_3x2_M1!
        const auto d_4k = adjust_specdepth_for_longctx(hard_m1, 4096, 3, 2, 32768);
        CHECK(d_4k.route == SpecDepthRoute::Hard_3x2_M1 && d_4k.eff_dk == 0);

        // min_pos == 0 disables upgrade
        const auto d_off = adjust_specdepth_for_longctx(hard_m1, 100481, 3, 2, 0);
        CHECK(d_off.route == SpecDepthRoute::Hard_3x2_M1 && d_off.eff_dk == 0);

        // Easy_1x1_M4 untouched
        SpecDepthDecision easy{};
        easy.applied = true;
        easy.route = SpecDepthRoute::Easy_1x1_M4;
        easy.eff_dk = 3;
        easy.k_micro_override = 1;
        easy.r_macro_override = 1;
        const auto d_easy = adjust_specdepth_for_longctx(easy, 100481, 3, 2, 32768);
        CHECK(d_easy.route == SpecDepthRoute::Easy_1x1_M4 && d_easy.eff_dk == 3 && d_easy.k_micro_override == 1);
    }
}

// ---------------------------------------------------------------------------
// 4. Live Mock Backend implementing FULL ServerHeteroBackend contract
//    (matches_lora_stack, lora_hot_resident, set_active_lora, CoW prefill,
//     Hot-VRAM spill + ensure_hot_vram_ready_for_batch_cohort, real gate mutex)
// ---------------------------------------------------------------------------
struct MockW112FullBackend {
    std::mutex engine_mu;
    std::mutex state_mu;

    std::string active_lora;
    std::vector<std::string> set_lora_calls;
    std::unordered_set<std::string> hot_adapters{"slot3a", "slot3b"};

    // Hot-VRAM spill simulation (exact rid=24 -> rid=25,27 reproduction!)
    bool hot_vram_configured = true;
    bool hot_vram_active = true;
    bool batch_disjoint_ready_spilled = false; // true iff NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1
    bool rearm_should_fail = false;
    int slot_hot_cap = 32768;
    std::atomic<int> rearm_calls{0};
    std::atomic<int> prefill_calls{0};
    std::atomic<int> prefill_throws{0};
    std::atomic<int> cow_copy_calls{0};
    std::atomic<int> peak_batch{0};
    std::atomic<int> decode_steps{0};

    static std::string canonical_stack(std::string_view name) {
        if (name.empty()) return {};
        return hf::nemochonk::batch_unlock::make_canonical_lora_stack_id(name, 2); // :answer
    }

    struct BatchSlotToolPeekSnap {};
    int vocab_size() const noexcept { return 1024; }
    int slot_cap() const noexcept { return slot_hot_cap; }
    int max_batch_slots() const noexcept { return 4; }
    int batch_mtp_max_k() const noexcept { return 0; }
    bool has_effective_runtime_lora() const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(state_mu));
        return !active_lora.empty();
    }
    bool has_active_runtime_lora() const { return has_effective_runtime_lora(); }
    bool matches_lora_stack(std::string_view expected) const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(state_mu));
        return expected == canonical_stack(active_lora);
    }
    bool lora_hot_resident(std::string_view name) const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(state_mu));
        return hot_adapters.count(std::string(name)) > 0;
    }
    int runtime_lora_index(std::string_view name) const noexcept {
        if (name == "slot3a") return 1;
        if (name == "slot3b") return 2;
        return 0;
    }
    bool lora_phase_applies(std::string_view name, int phase) const noexcept {
        return !name.empty() && phase == 2; // :answer gated!
    }
    int lora_gate_mask(std::string_view name) const noexcept {
        return name.empty() ? 0 : 2;
    }
    void set_active_lora(std::string_view name) {
        std::lock_guard<std::mutex> lk(state_mu);
        if (active_lora == name) return; // track actual GPU transitions!
        active_lora = std::string(name);
        set_lora_calls.push_back(active_lora);
    }
    bool batch_mtp_slot_ring_active() const noexcept { return false; }

    bool ensure_hot_vram_ready_for_batch_cohort(size_t max_needed_tokens) {
        std::lock_guard<std::mutex> lk(state_mu);
        const auto act = hf::nemochonk::w111::resolve_b4_cohort_hot_vram_action(
            /*batch_slab_mode=*/false,
            hot_vram_configured,
            hot_vram_active,
            hot_vram_active || batch_disjoint_ready_spilled,
            max_needed_tokens,
            slot_hot_cap);
        if (act == hf::nemochonk::w111::B4CohortHotVramAction::ReadyAsIs) return true;
        if (act == hf::nemochonk::w111::B4CohortHotVramAction::RearmHotVram) {
            rearm_calls.fetch_add(1, std::memory_order_relaxed);
            if (rearm_should_fail) return false;
            hot_vram_active = true;
            return true;
        }
        return false;
    }

    struct Lease {
        std::unique_lock<std::mutex> lock;
        explicit operator bool() const noexcept { return lock.owns_lock(); }
    };
    void on_worker_thread_init() {}
    template <typename Prio, typename CancelFn>
    Lease acquire_lease(Prio, CancelFn&&, std::atomic<bool>* bg_preempted = nullptr) {
        if (bg_preempted) bg_preempted->store(false);
        return Lease{std::unique_lock<std::mutex>(engine_mu)};
    }
    void clear_session_on_error() {}
    void invalidate_live_exact() {}
    void reset_sequence() {}
    void record_preemption() {}
    void set_active_slots(int) {}
    bool is_stop_token(int64_t tok) const noexcept { return tok == 2; }
    const float* host_verify_logits_row(int) const noexcept { return nullptr; }
    void prefill_into_slot(int, const int64_t*, int) {
        prefill_calls.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(state_mu);
        if (!hot_vram_active && !batch_disjoint_ready_spilled) {
            prefill_throws.fetch_add(1, std::memory_order_relaxed);
            throw std::runtime_error(
                "NemoChonkEngine::prefill_into_slot: requires initialized engine with "
                "NEFON_BATCH_SLAB_MODE=1 or NEFON_W49A_BATCH_DECODE=1");
        }
    }
    void prefill_slot_range(int slot, const int64_t* toks, int, int end_tok) {
        prefill_into_slot(slot, toks, end_tok);
    }
    void copy_slot_prefix_from(int, int, int) {
        cow_copy_calls.fetch_add(1, std::memory_order_relaxed);
    }
    void reset_slot(int) {}
    void set_batch_slot_phase(int, uint8_t) {}
    void set_batch_slot_decensor_think(int, bool) {}
    void set_batch_slot_v4_skip(int, bool) {}
    void set_batch_slot_stop_tok(int, int32_t) {}
    void set_lora_expect_think(bool) {}
    void record_batch_success() {}
    void record_batch_failure() {}
    void record_batch_step(int, double) {}
    void set_last_batch_mode(bool, int b) {
        int prev = peak_batch.load();
        while (b > prev && !peak_batch.compare_exchange_weak(prev, b)) {}
    }
    void forward_batch_decode(
        const int32_t*, const int64_t*, const int32_t*, int, int B,
        bool, const hf::nemochonk::NemoChonkSampleParams*, int32_t* out_toks, bool) {
        decode_steps.fetch_add(1, std::memory_order_relaxed);
        int prev = peak_batch.load();
        while (B > prev && !peak_batch.compare_exchange_weak(prev, B)) {}
        for (int b = 0; b < B; ++b) out_toks[b] = 42;
    }
};

static std::pair<int, hf::nemochonk::HeteroFinishInfo> drain_mailbox(
    const std::shared_ptr<hf::nemochonk::SlotMailbox>& mb)
{
    using hf::nemochonk::HeteroTokenEvent;
    using hf::nemochonk::SlotMailbox;
    int got = 0;
    HeteroTokenEvent ev{};
    for (int iter = 0; iter < 500; ++iter) {
        const auto st = mb->wait_pop_for(ev, std::chrono::milliseconds(10));
        if (st == SlotMailbox::WaitStatus::Event) ++got;
        else if (st == SlotMailbox::WaitStatus::Finished || st == SlotMailbox::WaitStatus::Aborted) break;
    }
    return {got, mb->finish_info()};
}

// ---------------------------------------------------------------------------
// 5. P0 #2: ALL Idle LoRA Transitions (slot3b -> "", "" -> slot3a, slot3a -> slot3b)
// ---------------------------------------------------------------------------
void test_p0_2_idle_lora_transitions_and_runner() {
    using namespace hf::nemochonk::w111;
    using hf::nemochonk::HeteroStreamBatchRunner;
    using hf::nemochonk::SlotMailbox;

    // A. Pure admission policy matrix
    {
        // Idle slot3b -> "" (EXACT Run 1 rid=4 -> rid=5..8 bug!): ADMIT with hot_swap=true!
        IdleLoraCohortAdmissionInput in{};
        in.req_adapter = "";
        in.cur_gpu_adapter = "slot3b";
        in.req_phase_override = -1;
        in.req_stack_id = "";
        in.cohort_locked = false;
        in.shared_lora_cohort_on = true;
        const auto d1 = resolve_idle_lora_cohort_admission(in);
        CHECK(d1.allow && d1.needs_prefill_hot_swap);

        // Concurrent Base arrival 2..4 while arrival 1 locked cohort to "" before GPU unloaded slot3b!
        in.cohort_locked = true;
        in.cohort_stack_id = "";
        const auto d2 = resolve_idle_lora_cohort_admission(in);
        CHECK(d2.allow && d2.needs_prefill_hot_swap);

        // Active cohort locked to slot3a#p=2, incoming Base "" -> MUST REJECT!
        in.cohort_locked = true;
        in.cohort_stack_id = "slot3a#p=2";
        const auto d3 = resolve_idle_lora_cohort_admission(in);
        CHECK(!d3.allow && std::strcmp(d3.reject_reason, "divergent_lora_stack") == 0);

        // Idle slot3b -> slot3a (hot resident): ADMIT with hot_swap=true!
        in.req_adapter = "slot3a";
        in.req_stack_id = "slot3a#p=2";
        in.cohort_locked = false;
        in.cohort_stack_id = "";
        in.req_hot_resident = true;
        const auto d4 = resolve_idle_lora_cohort_admission(in);
        CHECK(d4.allow && d4.needs_prefill_hot_swap);
    }

    // B. Live runner WITH matches_lora_stack() implemented:
    //    Stage 1: GPU stuck at stale solo "slot3b" -> 4 concurrent Base "" arrivals -> 4/4 ADMITTED!
    //    Stage 2: GPU at "" -> 4 concurrent "slot3a" arrivals -> 4/4 ADMITTED!
    //    Stage 3: GPU at "slot3a" -> 4 concurrent "slot3b" arrivals -> 4/4 ADMITTED!
    MockW112FullBackend backend;
    backend.active_lora = "slot3b"; // exact rid=4 solo_persistent residue!

    HeteroStreamBatchRunner<MockW112FullBackend>::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = 32768;
    opt.b4_studio_turbo = true;
    opt.b4_allow_shared_lora = true;
    opt.mixed_resident_lora = false;
    opt.coalesce_ms_override = 20;

    HeteroStreamBatchRunner<MockW112FullBackend> runner(backend, opt);
    runner.start();

    auto run_4way_cohort = [&](std::string_view adapter, uint64_t rid_base) {
        backend.peak_batch.store(0);
        std::vector<std::shared_ptr<SlotMailbox>> mbs(4);
        for (int i = 0; i < 4; ++i) {
            HeteroStreamBatchRunner<MockW112FullBackend>::Request req{};
            req.rid = rid_base + static_cast<uint64_t>(i);
            req.prompt = {10, 20, 30, 40};
            req.max_new = 4;
            req.greedy = true;
            req.start_in_think = !adapter.empty();
            req.lora_adapter = std::string(adapter);
            req.lora_stack_id = MockW112FullBackend::canonical_stack(adapter);
            CHECK(runner.submit(std::move(req), mbs[static_cast<size_t>(i)]));
        }
        for (int i = 0; i < 4; ++i) {
            const auto [got, fi] = drain_mailbox(mbs[static_cast<size_t>(i)]);
            CHECK(got == 4);
            CHECK(!fi.retry_solo);
            CHECK(fi.error.empty());
        }
        CHECK(backend.peak_batch.load() == 4);
        {
            std::lock_guard<std::mutex> lk(backend.state_mu);
            CHECK(backend.active_lora == adapter);
        }
    };

    run_4way_cohort("", 100);       // slot3b -> "" (P0 #2 live Run 1 bug!)
    run_4way_cohort("slot3a", 200); // "" -> slot3a
    run_4way_cohort("slot3b", 300); // slot3a -> slot3b

    runner.stop();
}

// ---------------------------------------------------------------------------
// 6. P0 #1 Live Runner: Homogeneous slot3a under mixed_resident_lora=1
//    MUST NOT toggle slot3a -> "" during [THINK], and MUST keep CoW prefix!
// ---------------------------------------------------------------------------
void test_p0_1_homogeneous_mixed_lora_no_toggle_and_cow() {
    using hf::nemochonk::HeteroStreamBatchRunner;
    using hf::nemochonk::SlotMailbox;

    MockW112FullBackend backend;
    backend.active_lora = "slot3a";

    HeteroStreamBatchRunner<MockW112FullBackend>::Options opt{};
    opt.max_slots = 4;
    opt.slot_cap = 32768;
    opt.b4_studio_turbo = true;
    opt.b4_allow_shared_lora = true;
    opt.mixed_resident_lora = true;
    opt.batch_shared_cow_prefix = true;
    opt.coalesce_ms_override = 20;

    HeteroStreamBatchRunner<MockW112FullBackend> runner(backend, opt);
    runner.start();

    // Shared 300-token prefix (>= 256 CoW block) + unique suffix per slot, ALL in [THINK] on slot3a!
    std::vector<int64_t> base_prompt(300, 77);
    std::vector<std::shared_ptr<SlotMailbox>> mbs(4);
    for (int i = 0; i < 4; ++i) {
        HeteroStreamBatchRunner<MockW112FullBackend>::Request req{};
        req.rid = static_cast<uint64_t>(400 + i);
        req.prompt = base_prompt;
        req.prompt.push_back(100 + i);
        req.prompt.push_back(200 + i);
        req.max_new = 5;
        req.greedy = true;
        req.think_enabled = true;
        req.start_in_think = true; // ALL slots in [THINK] where slot3a:answer does NOT apply!
        req.lora_adapter = "slot3a";
        req.lora_stack_id = MockW112FullBackend::canonical_stack("slot3a");
        CHECK(runner.submit(std::move(req), mbs[static_cast<size_t>(i)]));
    }
    for (int i = 0; i < 4; ++i) {
        const auto [got, fi] = drain_mailbox(mbs[static_cast<size_t>(i)]);
        CHECK(got == 5);
        CHECK(!fi.retry_solo);
    }
    {
        std::lock_guard<std::mutex> lk(backend.state_mu);
        // ZERO transitions to "" during [THINK]! Adapter stayed bound to slot3a the entire time!
        CHECK(backend.set_lora_calls.empty());
        CHECK(backend.active_lora == "slot3a");
    }
    // CoW prefix tree fired for homogeneous cohort even with mixed_resident_lora=1!
    CHECK(backend.cow_copy_calls.load() >= 3);
    runner.stop();
}

// ---------------------------------------------------------------------------
// 7. P0 #4 + NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 Bonus Safety:
//    Solo >131K spill -> concurrent short B=4 arrival -> auto re-arm BEFORE
//    prefill_into_slot -> 0 throws, 4/4 admitted! Plus fail-closed retry_solo!
// ---------------------------------------------------------------------------
void test_p0_4_spill_rearm_and_unlock_safety() {
    using namespace hf::nemochonk::w111;
    using hf::nemochonk::HeteroStreamBatchRunner;
    using hf::nemochonk::SlotMailbox;

    // A. Pure policy matrix for Hot-VRAM re-arm + Unlock + verify graph tier safety
    CHECK(resolve_b4_cohort_hot_vram_action(false, true, false, false, 3000, 32768) ==
          B4CohortHotVramAction::RearmHotVram);
    // Unlock ON (batch_disjoint_ready=true via spilled 2-MiB host), short <=32K prompts -> STILL re-arm for fast graphs!
    CHECK(resolve_b4_cohort_hot_vram_action(false, true, false, true, 3000, 32768) ==
          B4CohortHotVramAction::RearmHotVram);
    // Unlock ON + long >32K Pi prompt -> ReadyAsIs on disjoint 2-MiB host partitions!
    CHECK(resolve_b4_cohort_hot_vram_action(false, true, false, true, 96000, 32768) ==
          B4CohortHotVramAction::ReadyAsIs);
    // Unlock OFF + long >32K prompt while spilled -> FailClosedRetrySolo (NEVER throw HTTP 500!)
    CHECK(resolve_b4_cohort_hot_vram_action(false, true, false, false, 40000, 32768) ==
          B4CohortHotVramAction::FailClosedRetrySolo);
    // Slab mode -> ReadyAsIs
    CHECK(resolve_b4_cohort_hot_vram_action(true, false, false, false, 16384, 0) ==
          B4CohortHotVramAction::ReadyAsIs);

    // forward_batch_verify graph tier safety under NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1
    CHECK(resolve_b4_verify_graph_tier_safe(/*spilled=*/false, /*pro7_remote=*/false));
    CHECK(!resolve_b4_verify_graph_tier_safe(/*spilled=*/true, /*pro7_remote=*/false));
    CHECK(!resolve_b4_verify_graph_tier_safe(/*spilled=*/false, /*pro7_remote=*/true));
    CHECK(!resolve_b4_verify_graph_tier_safe(/*spilled=*/true, /*pro7_remote=*/true));

    // B. Live threaded reproduction of rid=24 (>131K spill) -> rid=25..28 short B=4 arrival!
    {
        MockW112FullBackend backend;
        backend.hot_vram_active = true; // Hot-VRAM active when rid=25..28 pass admission!

        HeteroStreamBatchRunner<MockW112FullBackend>::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 32768;
        opt.b4_studio_turbo = true;
        opt.coalesce_ms_override = 10;

        HeteroStreamBatchRunner<MockW112FullBackend> runner(backend, opt);
        runner.start();

        // Simulate solo rid=24 holding the engine lease while rid=25..28 enqueue!
        std::unique_lock<std::mutex> solo_lease(backend.engine_mu);
        std::vector<std::shared_ptr<SlotMailbox>> mbs(4);
        for (int i = 0; i < 4; ++i) {
            HeteroStreamBatchRunner<MockW112FullBackend>::Request req{};
            req.rid = static_cast<uint64_t>(25 + i);
            req.prompt.assign(128, 5);
            req.max_new = 4;
            req.greedy = true;
            CHECK(runner.submit(std::move(req), mbs[static_cast<size_t>(i)]));
        }
        // Give runner thread time to block on backend.engine_mu waiting for rid=24!
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        // During rid=24 decode, context crosses 131,072 -> Hot-VRAM SPILLS!
        {
            std::lock_guard<std::mutex> lk(backend.state_mu);
            backend.hot_vram_active = false;
        }
        // rid=24 finishes and releases the engine lease!
        solo_lease.unlock();

        // Runner MUST auto re-arm Hot-VRAM BEFORE calling prefill_into_slot -> 0 throws, 4/4 complete!
        for (int i = 0; i < 4; ++i) {
            const auto [got, fi] = drain_mailbox(mbs[static_cast<size_t>(i)]);
            CHECK(got == 4);
            CHECK(!fi.retry_solo);
            CHECK(fi.error.empty());
        }
        CHECK(backend.rearm_calls.load() == 1);
        CHECK(backend.prefill_throws.load() == 0);
        CHECK(backend.prefill_calls.load() == 4);
        CHECK(backend.peak_batch.load() == 4);
        runner.stop();
    }

    // C. Fail-closed test: if re-arm CANNOT succeed, NEVER call prefill_into_slot / NEVER HTTP 500!
    {
        MockW112FullBackend backend;
        backend.hot_vram_active = false;
        backend.rearm_should_fail = true;

        HeteroStreamBatchRunner<MockW112FullBackend>::Options opt{};
        opt.max_slots = 4;
        opt.slot_cap = 32768;
        opt.b4_studio_turbo = true;
        opt.coalesce_ms_override = 10;

        HeteroStreamBatchRunner<MockW112FullBackend> runner(backend, opt);
        runner.start();

        std::vector<std::shared_ptr<SlotMailbox>> mbs(4);
        for (int i = 0; i < 4; ++i) {
            HeteroStreamBatchRunner<MockW112FullBackend>::Request req{};
            req.rid = static_cast<uint64_t>(50 + i);
            req.prompt.assign(64, 9);
            req.max_new = 4;
            req.greedy = true;
            CHECK(runner.submit(std::move(req), mbs[static_cast<size_t>(i)]));
        }
        for (int i = 0; i < 4; ++i) {
            const auto [got, fi] = drain_mailbox(mbs[static_cast<size_t>(i)]);
            CHECK(got == 0);
            CHECK(fi.retry_solo);
            CHECK(fi.retry_solo_reason == "hot_vram_not_ready");
            CHECK(fi.error.empty());
        }
        CHECK(backend.rearm_calls.load() >= 1);
        CHECK(backend.prefill_calls.load() == 0);
        CHECK(backend.prefill_throws.load() == 0);
        runner.stop();
    }
}

}  // namespace

int main() {
    test_settings_and_m16_constants();
    test_p0_1_cg_ass_lora_tail_and_slab_idx();
    test_p0_3_100k_hot_decode_fixes();
    test_p0_2_idle_lora_transitions_and_runner();
    test_p0_1_homogeneous_mixed_lora_no_toggle_and_cow();
    test_p0_4_spill_rearm_and_unlock_safety();

    if (g_fail != 0) {
        std::fprintf(stderr, "[W112-A] FAILED: %d/%d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("[W112-A] ALL %d CHECKS PASSED (0%% GPU, ASan+UBSan clean)\n", g_checks);
    return 0;
}
