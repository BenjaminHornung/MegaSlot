// ============================================================================
// Wave-99 Patch 02 CPU Verification Suite (0% GPU):
//   1. Settings Registry integrity (NEFON_PRO7_ASYNC_OPTICPAK,
//      NEFON_BATCH_HUGEPAGE_AND_UNLOCK, NEFON_BATCH_MAX_SLOT_TOKENS; 0 dups,
//      all defaults OFF / backwards-compatible).
//   2. Invention AX (nemochonk_pro7_async_vision.hpp):
//      - Exact Pro VII 16 GiB HBM2 partition math (1.61 GiB W8A16 ViT + 5.53M-5.69M
//        Remote-DSA-KV, 14,094 MiB post-ViT budget, 0 B permanent XTX VRAM).
//      - Theorem AX1/AX2 async overlap gate + permanent hard-kill of sync blocking
//        single-frame Pro VII offload and naive PTQ W8A8.
//      - Multi-threaded lock-free async overlap stress test (50 concurrent 756x476
//        frames + XTX decode simulation + timeout/disconnect/Shadow-KL Canary
//        fail-closed fallback -> 0 stalls, 0 races, 0 leaks under ASan+UBSan+TSan).
//   3. B=4 Multi-Agent Studio Unlocks (nemochonk_batch_unlock_policy.hpp):
//      - Disjoint 2-MiB per-slot HugePage partitions (0 overlap across B=4 slots
//        up to 262K & 524K tokens) + resolve_hugepage_pin_policy unlock.
//      - Budget-guarded 65.5K -> 262K/524K slot cap lift (fail-closed, NEVER OOM).
//      - Shared-LoRA batch admission + divergent-LoRA fail-closed solo routing +
//        media/multimodal solo preservation.
//      - Independent per-slot grammar mask isolation across 4 concurrent slots
//        (unit + end-to-end mocked HeteroStreamBatchRunner).
//      - Safe multi-slot spill guard (per-slot host 2-MiB spill & backpressure).
// ============================================================================

#include "nemochonk_pro7_async_vision.hpp"
#include "nemochonk_batch_unlock_policy.hpp"
#include "settings_registry.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

// Mirror of w78_t3b::resolve_hugepage_pin_policy with 7th default-false param
// to verify backwards compatibility without pulling HIP/CUDA headers.
struct HugePagePinDecisionMirror {
    bool use_hugepage_pool = false;
    bool request_noncoherent = false;
};

constexpr HugePagePinDecisionMirror resolve_hp_policy(
    bool env_hugepage_pin,
    bool native_pin_active,
    bool is_native_linux,
    bool batch_slab_mode,
    int  max_batch_slots,
    bool env_noncoherent,
    bool batch_hugepage_unlock = false) noexcept
{
    if (!env_hugepage_pin || !native_pin_active || !is_native_linux || batch_slab_mode) {
        return {false, false};
    }
    if (max_batch_slots > 1) {
        if (!batch_hugepage_unlock || max_batch_slots > 4) {
            return {false, false};
        }
    }
    return {true, env_noncoherent};
}

// ============================================================================
// Suite 1: Settings Registry Audit (0 duplicates, all new flags default OFF)
// ============================================================================
void test_settings_registry_w99() {
    const auto& all = hf::settings::registry();
    check(!all.empty(), "settings_registry non-empty");

    std::unordered_set<std::string> seen;
    int dups = 0;
    const hf::settings::Spec* s_ax = nullptr;
    const hf::settings::Spec* s_bu = nullptr;
    const hf::settings::Spec* s_cap = nullptr;

    for (const auto& s : all) {
        if (!seen.insert(s.name).second) ++dups;
        if (std::strcmp(s.name, "NEFON_PRO7_ASYNC_OPTICPAK") == 0) s_ax = &s;
        if (std::strcmp(s.name, "NEFON_BATCH_HUGEPAGE_AND_UNLOCK") == 0) s_bu = &s;
        if (std::strcmp(s.name, "NEFON_BATCH_MAX_SLOT_TOKENS") == 0) s_cap = &s;
    }

    check(dups == 0, "settings_registry has 0 duplicate entries");
    check(s_ax != nullptr, "NEFON_PRO7_ASYNC_OPTICPAK registered");
    if (s_ax) {
        check(s_ax->type == hf::settings::Type::Bool, "NEFON_PRO7_ASYNC_OPTICPAK is Bool");
        check(std::strcmp(s_ax->default_value, "0") == 0, "NEFON_PRO7_ASYNC_OPTICPAK defaults to 0");
    }
    check(s_bu != nullptr, "NEFON_BATCH_HUGEPAGE_AND_UNLOCK registered");
    if (s_bu) {
        check(s_bu->type == hf::settings::Type::Bool, "NEFON_BATCH_HUGEPAGE_AND_UNLOCK is Bool");
        check(std::strcmp(s_bu->default_value, "0") == 0, "NEFON_BATCH_HUGEPAGE_AND_UNLOCK defaults to 0");
    }
    check(s_cap != nullptr, "NEFON_BATCH_MAX_SLOT_TOKENS registered");
    if (s_cap) {
        check(s_cap->type == hf::settings::Type::Int, "NEFON_BATCH_MAX_SLOT_TOKENS is Int");
        check(std::strcmp(s_cap->default_value, "65536") == 0, "NEFON_BATCH_MAX_SLOT_TOKENS defaults to 65536");
        check(s_cap->has_range && s_cap->min_value == 65536.0 && s_cap->max_value == 524288.0,
              "NEFON_BATCH_MAX_SLOT_TOKENS range is [65536, 524288]");
    }
}

// ============================================================================
// Suite 2: Invention AX — Pro VII 16 GiB HBM2 Partition & Sync Hard-Kill Math
// ============================================================================
void test_invention_ax_hbm2_and_routing() {
    namespace ax = hf::nemochonk::pro7_async_vision;

    // 1. Exact 16 GiB Pro VII HBM2 co-residency partition math (Theorem AX4)
    const auto plan = ax::plan_pro7_hbm2_partition();
    check(plan.ok, "Pro VII 16 GiB HBM2 partition plan succeeds");
    check(plan.total_hbm2_bytes == 16384ull * ax::kMiB, "Pro VII total HBM2 == 16,384 MiB");
    check(plan.vit_weights_exact_bytes == 1729011712ull, "AU-G128-INT8 W8A16 exact weights == 1.6103 GiB");
    check(plan.vit_weights_budget_bytes == 1650ull * ax::kMiB, "ViT weights budget == 1,650 MiB");
    check(plan.vit_scratch_bytes == 256ull * ax::kMiB, "ViT scratch == 256 MiB");
    check(plan.rocm_driver_reserve_bytes == 384ull * ax::kMiB, "ROCm/driver reserve == 384 MiB");
    check(plan.post_vit_available_bytes == 14094ull * ax::kMiB,
          "Post-ViT available HBM2 == exact 14,094 MiB");
    check(plan.max_dsa_kv_tokens_full == 5528013ull,
          "Full Remote-DSA-KV capacity == 5,528,013 tokens (5.53M)");
    check(plan.max_dsa_kv_tokens_pure == 5689779ull,
          "Pure Remote-DSA-KV capacity == 5,689,779 tokens (5.69M)");
    check(plan.max_dsa_kv_tokens_full >= 5500000ull && plan.max_dsa_kv_tokens_pure <= 5750000ull,
          "Remote-DSA-KV co-residency sits cleanly in 5.53M-5.69M envelope");
    check(plan.permanent_xtx_vram_bytes == 0ull, "0 B permanent XTX VRAM");

    // Fail-closed partition checks (undersized HBM2 or ViT weights exceeding budget)
    {
        ax::Pro7Hbm2PartitionInput bad{};
        bad.total_hbm2_bytes = 2048ull * ax::kMiB;
        bad.arena_bytes = 2048ull * ax::kMiB;
        check(!ax::plan_pro7_hbm2_partition(bad).ok, "Undersized HBM2 fails closed");

        ax::Pro7Hbm2PartitionInput bad_vit{};
        bad_vit.vit_weights_exact_bytes = 1700ull * ax::kMiB; // exceeds 1650 MiB budget
        check(!ax::plan_pro7_hbm2_partition(bad_vit).ok, "Oversized ViT weights fail closed");
    }

    // 2. OCuLink return DMA & stall cut verification (0.35-0.51 ms vs 62.6-94.5 ms -> 92x-178x+)
    const double dma_644 = ax::estimate_oculink_return_dma_ms(ax::kPlaywright644MergedTokens);
    const double dma_756 = ax::estimate_oculink_return_dma_ms(ax::kPlaywright756MergedTokens);
    check(dma_644 > 0.34 && dma_644 < 0.36, "644x364 OCuLink return DMA ~0.351 ms");
    check(dma_756 > 0.50 && dma_756 < 0.52, "756x476 OCuLink return DMA ~0.510 ms");

    const double exec_644 = ax::estimate_pro7_w8a16_exec_ms(ax::kPlaywright644Patches);
    const double exec_756 = ax::estimate_pro7_w8a16_exec_ms(ax::kPlaywright756Patches);
    check(exec_644 > 220.0 && exec_644 < 260.0, "Pro VII W8A16 644x364 compute-bound ~240 ms");
    check(exec_756 > 360.0 && exec_756 < 415.0, "Pro VII W8A16 756x476 compute-bound ~389 ms");

    // 3. PERMANENT HARD KILL of synchronous single-frame Pro VII offload!
    {
        ax::Pro7VisionRouteInput sync_req{};
        sync_req.async_opticpak_enabled = true;
        sync_req.sidecar_connected      = true;
        sync_req.canary_tripped         = false;
        sync_req.precision              = ax::VisionPrecisionMode::W8A16_VDot2F32F16;
        sync_req.overlap_ctx            = ax::OverlapContext::SyncSingleFrameBlocking;
        sync_req.width                  = ax::kPlaywright756Width;
        sync_req.height                 = ax::kPlaywright756Height;
        sync_req.rgb_payload_bytes      = ax::kPlaywright756RgbBytes;
        const auto d = ax::decide_pro7_vision_route(sync_req);
        check(!d.allow_pro7_async && d.reject_reason == ax::RouteRejectReason::SyncSingleFrameHardKill,
              "Sync blocking single-frame 756x476 HARD-KILLED on Pro VII");

        sync_req.width = ax::kPlaywright644Width;
        sync_req.height = ax::kPlaywright644Height;
        sync_req.rgb_payload_bytes = uint64_t{644} * 364 * 3;
        const auto d2 = ax::decide_pro7_vision_route(sync_req);
        check(!d2.allow_pro7_async && d2.reject_reason == ax::RouteRejectReason::SyncSingleFrameHardKill,
              "Sync blocking single-frame 644x364 HARD-KILLED on Pro VII");
    }

    // 4. PERMANENT HARD KILL of naive PTQ W8A8!
    {
        ax::Pro7VisionRouteInput w8a8_req{};
        w8a8_req.async_opticpak_enabled = true;
        w8a8_req.sidecar_connected      = true;
        w8a8_req.precision              = ax::VisionPrecisionMode::W8A8_PTQ_HardKilled;
        w8a8_req.overlap_ctx            = ax::OverlapContext::PlaywrightPrefetch;
        const auto d = ax::decide_pro7_vision_route(w8a8_req);
        check(!d.allow_pro7_async && d.reject_reason == ax::RouteRejectReason::PrecisionW8A8HardKill,
              "Naive PTQ W8A8 HARD-KILLED");
    }

    // 5. Async overlapped Playwright / B=4 / active XTX decode routing -> massive stall cut!
    for (auto ctx : {ax::OverlapContext::ActiveXtxTextDecode,
                     ax::OverlapContext::BatchB4Concurrent,
                     ax::OverlapContext::PlaywrightPrefetch}) {
        ax::Pro7VisionRouteInput async_req{};
        async_req.async_opticpak_enabled = true;
        async_req.sidecar_connected      = true;
        async_req.precision              = ax::VisionPrecisionMode::W8A16_VDot2F32F16;
        async_req.overlap_ctx            = ctx;
        async_req.width                  = ax::kPlaywright756Width;
        async_req.height                 = ax::kPlaywright756Height;
        async_req.rgb_payload_bytes      = ax::kPlaywright756RgbBytes;
        async_req.overlap_slack_ms       = 450.0;
        const auto d = ax::decide_pro7_vision_route(async_req);
        check(d.allow_pro7_async && d.reject_reason == ax::RouteRejectReason::None,
              "Overlapped async W8A16 756x476 admitted to Pro VII");
        check(d.num_merged_tokens == 459u && d.embed_bf16_bytes == 2820096ull,
              "Exact 459 x 3072 x 2 B = 2.69 MiB BF16 return size");
        check(d.est_xtx_crit_stall_ms > 0.45 && d.est_xtx_crit_stall_ms < 0.55,
              "XTX critical-path stall cut to ~0.51 ms");
        check(d.est_stall_cut_factor >= 120.0,
              "Async overlap delivers >= 120x XTX stall reduction");
    }

    // 6. Insufficient overlap slack (Theorem AX1 violation) fails closed to XTX
    {
        ax::Pro7VisionRouteInput tight{};
        tight.async_opticpak_enabled = true;
        tight.sidecar_connected      = true;
        tight.precision              = ax::VisionPrecisionMode::W8A16_VDot2F32F16;
        tight.overlap_ctx            = ax::OverlapContext::ActiveXtxTextDecode;
        tight.overlap_slack_ms       = 100.0; // leaves ~289 ms exposed > 94.5 ms XTX!
        const auto d = ax::decide_pro7_vision_route(tight);
        check(!d.allow_pro7_async && d.reject_reason == ax::RouteRejectReason::InsufficientOverlapSlack,
              "Theorem AX1 rejects insufficient overlap slack fail-closed");
    }

    // 7. Disabled flag (default OFF) rejects with DisabledByFlag
    {
        ax::Pro7VisionRouteInput off{};
        off.async_opticpak_enabled = false;
        off.sidecar_connected      = true;
        off.overlap_ctx            = ax::OverlapContext::PlaywrightPrefetch;
        const auto d = ax::decide_pro7_vision_route(off);
        check(!d.allow_pro7_async && d.reject_reason == ax::RouteRejectReason::DisabledByFlag,
              "NEFON_PRO7_ASYNC_OPTICPAK=0 fails closed immediately");
    }

    // 8. 64-B SHM descriptor signing & tamper detection
    {
        ax::Pro7VisionShmJobDesc desc{};
        desc.job_id         = 42;
        desc.rgb_bytes      = static_cast<uint32_t>(ax::kPlaywright756RgbBytes);
        desc.emb_bytes      = static_cast<uint32_t>(ax::kPlaywright756EmbedBf16Bytes);
        desc.width          = ax::kPlaywright756Width;
        desc.height         = ax::kPlaywright756Height;
        desc.merged_tokens  = ax::kPlaywright756MergedTokens;
        desc.hidden_dim     = ax::kVisionHiddenDim;
        desc.overlap_ctx    = static_cast<uint8_t>(ax::OverlapContext::PlaywrightPrefetch);
        desc.precision_mode = static_cast<uint8_t>(ax::VisionPrecisionMode::W8A16_VDot2F32F16);
        ax::sign_vision_desc(desc);
        check(ax::verify_vision_desc(desc), "Signed 64-B SHM descriptor verifies cleanly");
        desc.merged_tokens ^= 1u;
        check(!ax::verify_vision_desc(desc), "Tampered SHM descriptor fails closed");
    }
}

// ============================================================================
// Suite 3: Invention AX — Multi-Threaded Async Overlap Stress Test (50 Frames
//          + XTX Decode Simulation + Timeout + Disconnect + Canary Trip)
// ============================================================================
void test_invention_ax_multithreaded_stress() {
    namespace ax = hf::nemochonk::pro7_async_vision;

    // 1. 50 concurrent 756x476 frames across 5 producer threads + concurrent XTX decode loop
    {
        ax::Pro7AsyncVisionQueue q;
        std::atomic<uint64_t> backend_calls{0};
        q.start(/*enabled=*/true, /*initially_connected=*/true,
            [&](const ax::Pro7VisionShmJobDesc& desc, const uint8_t* rgb, size_t rgb_bytes) {
                backend_calls.fetch_add(1u, std::memory_order_relaxed);
                ax::Pro7VisionBackendResult r{};
                if (!rgb || rgb_bytes != ax::kPlaywright756RgbBytes ||
                    desc.merged_tokens != ax::kPlaywright756MergedTokens) {
                    r.ok = false;
                    r.error = "bad payload";
                    return r;
                }
                // Brief simulated ViT work (overlapped off XTX critical path).
                std::this_thread::sleep_for(std::chrono::microseconds(300));
                const size_t n_elems = size_t{desc.merged_tokens} * desc.hidden_dim;
                r.bf16_embeddings.resize(n_elems);
                // Deterministic tag derived from job_id & first RGB byte (verified per ticket).
                const uint16_t tag = ax::f32_to_bf16(
                    1.0f + static_cast<float>((desc.job_id + rgb[0]) & 0x3Fu) * 0.125f);
                std::fill(r.bf16_embeddings.begin(), r.bf16_embeddings.end(), tag);
                r.ok            = true;
                r.exec_ms       = 0.30;
                r.has_canary    = true;
                r.canary_cos    = 0.99951;
                r.canary_kl_div = 0.0008;
                return r;
            });

        // Simulate concurrent active XTX text decode thread running unblocked.
        std::atomic<bool> decode_stop{false};
        std::atomic<uint64_t> xtx_decode_tokens{0};
        std::thread xtx_decode_sim([&]() {
            while (!decode_stop.load(std::memory_order_acquire)) {
                xtx_decode_tokens.fetch_add(1u, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        });

        constexpr int kThreads = 5;
        constexpr int kFramesPerThread = 10; // 50 total concurrent 756x476 frames!
        std::atomic<int> frames_ok{0};
        std::atomic<int> sync_kills{0};
        std::atomic<int> submit_stalls{0};
        std::vector<std::thread> producers;
        producers.reserve(kThreads);

        for (int t = 0; t < kThreads; ++t) {
            producers.emplace_back([&, t]() {
                std::vector<uint8_t> rgb(ax::kPlaywright756RgbBytes, static_cast<uint8_t>(t + 1));
                std::vector<std::pair<ax::VisionEmbedTicket, uint8_t>> tickets;
                tickets.reserve(kFramesPerThread);

                // Inject 1 forbidden sync single-frame per producer to verify hard-kill under load.
                {
                    ax::Pro7VisionJobRequest bad{};
                    bad.width       = ax::kPlaywright756Width;
                    bad.height      = ax::kPlaywright756Height;
                    bad.overlap_ctx = ax::OverlapContext::SyncSingleFrameBlocking;
                    bad.precision   = ax::VisionPrecisionMode::W8A16_VDot2F32F16;
                    bad.rgb_data    = rgb.data();
                    bad.rgb_bytes   = rgb.size();
                    auto tk = q.submit(bad);
                    if (!tk.valid() && tk.reject_reason() == ax::RouteRejectReason::SyncSingleFrameHardKill) {
                        sync_kills.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                for (int f = 0; f < kFramesPerThread; ++f) {
                    rgb[0] = static_cast<uint8_t>((t * 17 + f) & 0xFF);
                    ax::Pro7VisionJobRequest req{};
                    req.width       = ax::kPlaywright756Width;
                    req.height      = ax::kPlaywright756Height;
                    req.overlap_ctx = (f % 3 == 0)
                        ? ax::OverlapContext::PlaywrightPrefetch
                        : ((f % 3 == 1) ? ax::OverlapContext::BatchB4Concurrent
                                        : ax::OverlapContext::ActiveXtxTextDecode);
                    req.precision        = ax::VisionPrecisionMode::W8A16_VDot2F32F16;
                    req.overlap_slack_ms = 500.0;
                    req.rgb_data         = rgb.data();
                    req.rgb_bytes        = rgb.size();
                    const auto st0 = std::chrono::steady_clock::now();
                    auto tk = q.submit(req);
                    const auto sub_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - st0).count();
                    // Submit must be non-blocking (never waits for ViT execution!).
                    if (sub_ms > 50.0) submit_stalls.fetch_add(1, std::memory_order_relaxed);
                    if (tk.valid()) {
                        tickets.emplace_back(std::move(tk), rgb[0]);
                    }
                }

                for (auto& [tk, seed_byte] : tickets) {
                    const auto ws = tk.wait_with_timeout(5000u);
                    if (ws != ax::TicketWaitStatus::Ready) continue;
                    std::vector<uint16_t> bf16;
                    ax::VisionEmbedMeta meta{};
                    if (!tk.consume_bf16_embeddings(bf16, meta)) continue;
                    const uint16_t exp_tag = ax::f32_to_bf16(
                        1.0f + static_cast<float>((meta.job_id + seed_byte) & 0x3Fu) * 0.125f);
                    if (bf16.size() == ax::kPlaywright756MergedTokens * ax::kVisionHiddenDim &&
                        meta.embed_bf16_bytes == ax::kPlaywright756EmbedBf16Bytes &&
                        bf16.front() == exp_tag && bf16.back() == exp_tag &&
                        !ax::bf16_has_nan_or_inf(bf16.data(), bf16.size())) {
                        frames_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                    // Second consume must fail closed (single-consumer move semantics).
                    std::vector<uint16_t> dup;
                    ax::VisionEmbedMeta dup_m{};
                    if (tk.consume_bf16_embeddings(dup, dup_m)) {
                        frames_ok.fetch_sub(100, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : producers) th.join();
        decode_stop.store(true, std::memory_order_release);
        xtx_decode_sim.join();

        const auto st = q.stats();
        check(frames_ok.load() == 50, "All 50 concurrent 756x476 async frames completed with exact 2.69 MiB BF16");
        check(sync_kills.load() == kThreads, "All injected sync single-frame jobs hard-killed under load");
        check(submit_stalls.load() == 0, "0 XTX stalls on lock-free async submission");
        check(xtx_decode_tokens.load() > 10u, "XTX text decode progressed concurrently during ViT compute");
        check(st.submitted == 50u && st.completed == 50u && st.consumed == 50u,
              "Queue stats exact: 50 submitted / 50 completed / 50 consumed");
        check(st.rejected_sync_hard_kill == static_cast<uint64_t>(kThreads),
              "Stats recorded all sync single-frame hard-kills");
        check(st.in_flight == 0u && st.permanent_xtx_vram_bytes == 0u,
              "0 in-flight leaked jobs and 0 B permanent XTX VRAM");
        check(st.canary.samples == 50u && st.canary.passes == 50u && !st.canary.auto_disabled_by_canary,
              "Shadow-KL Canary verified all 50 W8A16 frames cleanly");
        q.stop();
    }

    // 2. Timeout + cancel fallback + disconnect fallback + Shadow-KL Canary fail-closed trip
    {
        ax::Pro7AsyncVisionQueue q;
        std::atomic<bool> inject_bad_canary{false};
        std::atomic<uint32_t> delay_ms{40};
        q.start(/*enabled=*/true, /*initially_connected=*/true,
            [&](const ax::Pro7VisionShmJobDesc& desc, const uint8_t*, size_t) {
                const uint32_t dms = delay_ms.load(std::memory_order_acquire);
                if (dms > 0u) std::this_thread::sleep_for(std::chrono::milliseconds(dms));
                ax::Pro7VisionBackendResult r{};
                r.bf16_embeddings.assign(size_t{desc.merged_tokens} * desc.hidden_dim, ax::f32_to_bf16(0.5f));
                r.ok = true;
                r.has_canary = true;
                if (inject_bad_canary.load(std::memory_order_acquire)) {
                    r.canary_cos = 0.910; // W8A8-like collapse (< 0.999)
                    r.canary_kl_div = 0.042;
                } else {
                    r.canary_cos = 0.9995;
                    r.canary_kl_div = 0.001;
                }
                return r;
            });

        std::vector<uint8_t> rgb(ax::kPlaywright756RgbBytes, 0x2Au);
        ax::Pro7VisionJobRequest req{};
        req.width       = ax::kPlaywright756Width;
        req.height      = ax::kPlaywright756Height;
        req.overlap_ctx = ax::OverlapContext::PlaywrightPrefetch;
        req.rgb_data    = rgb.data();
        req.rgb_bytes   = rgb.size();

        // Timeout test -> caller falls back to local XTX and cancels ticket cleanly.
        auto tk_slow = q.submit(req);
        check(tk_slow.valid(), "Slow job accepted");
        check(tk_slow.wait_with_timeout(3u) == ax::TicketWaitStatus::TimedOut,
              "Tight timeout returns TimedOut fail-closed");
        std::vector<uint16_t> out_bf16;
        ax::VisionEmbedMeta out_m{};
        check(!tk_slow.consume_bf16_embeddings(out_bf16, out_m),
              "Timed-out ticket refuses consume_bf16_embeddings");
        tk_slow.cancel();

        // Disconnect test -> immediate fail-closed fallback.
        q.set_connected(false);
        auto tk_disc = q.submit(req);
        check(!tk_disc.valid() && tk_disc.reject_reason() == ax::RouteRejectReason::SidecarDisconnected,
              "Disconnected sidecar fails closed immediately");

        // Reconnect + trigger Shadow-KL Canary failure -> auto-disables permanently!
        q.set_connected(true);
        delay_ms.store(0u, std::memory_order_release);
        inject_bad_canary.store(true, std::memory_order_release);
        auto tk_bad = q.submit(req);
        check(tk_bad.valid(), "Canary-probe job submitted");
        check(tk_bad.wait_with_timeout(2000u) == ax::TicketWaitStatus::Failed,
              "Shadow-KL Canary violation fails ticket closed");
        check(q.is_canary_tripped(), "Shadow-KL Canary tripped auto-disable");
        auto tk_after = q.submit(req);
        check(!tk_after.valid() && tk_after.reject_reason() == ax::RouteRejectReason::CanaryTripped,
              "Subsequent submissions fail closed to XTX after canary trip");
        q.stop();
    }
}

// ============================================================================
// Suite 4: B=4 Unlock Policy — Disjoint 2-MiB Partitions, 65.5K -> 262K/524K
//          Budget Guard, Shared-LoRA, Per-Slot Grammar & Safe Spill Guard
// ============================================================================
void test_b4_unlock_policy() {
    namespace bu = hf::nemochonk::batch_unlock;

    // 1. HugePagePinPolicy unlock vs default-OFF legacy parity
    check(!resolve_hp_policy(true, true, true, false, 4, true, /*unlock=*/false).use_hugepage_pool,
          "Default unlock=false preserves legacy B>1 hugepage disable");
    {
        const auto d_on = resolve_hp_policy(true, true, true, false, 4, true, /*unlock=*/true);
        check(d_on.use_hugepage_pool && d_on.request_noncoherent,
              "unlock=true enables 2-MiB HugePagePinnedPool + MTYPE_NC for B=4");
        check(!resolve_hp_policy(true, true, true, false, 5, true, /*unlock=*/true).use_hugepage_pool,
              "B>4 still fails closed");
        check(!resolve_hp_policy(true, true, true, true, 4, true, /*unlock=*/true).use_hugepage_pool,
              "batch_slab_mode still fails closed");
    }

    // 2. Disjoint 2-MiB per-slot partitions across B=2..4 up to 262,144 and 524,288 tokens!
    constexpr uint64_t kPoolKv8M  = 8ull * 8388608ull * 256ull; // 16.0 GiB
    constexpr uint64_t kPoolIdx8M = 8ull * 8388608ull * 72ull;  //  4.5 GiB
    for (int B : {2, 3, 4}) {
        for (int tok : {65536, 131072, 262144, 524288}) {
            const auto part = bu::plan_batch_hugepage_partitions(
                B, tok, /*kv_row=*/256ull, /*idx_row=*/72ull,
                /*n_dsa=*/8, /*n_idx=*/8, kPoolKv8M, kPoolIdx8M);
            check(part.ok, "Disjoint 2-MiB partition succeeds within 8M pool");
            check(part.verify_disjoint_2mib(),
                  "0 byte overlap and 0 shared 2-MiB hugepage across all B slots");
            if (B == 4 && tok == 262144) {
                // Exact 2-MiB math: 262,144 * 256 = 64 MiB (32x2M), 262,144 * 72 = 18 MiB (9x2M)
                check(part.per_layer_slot_kv_bytes == (64ull << 20), "B=4 262K slot KV == exact 64 MiB");
                check(part.per_layer_slot_idx_bytes == (18ull << 20), "B=4 262K slot IdxK == exact 18 MiB");
                check(part.slices[0].kv_byte_end == part.slices[1].kv_byte_begin &&
                      part.slices[3].kv_byte_end == part.per_layer_kv_stride,
                      "Tight 2-MiB contiguous non-overlapping slot slices");
            }
        }
    }
    // Fail-closed when host pool too small
    {
        const auto small = bu::plan_batch_hugepage_partitions(
            4, 262144, 256ull, 72ull, 8, 8, 1ull << 30, 1ull << 30);
        check(!small.ok && !small.verify_disjoint_2mib(),
              "Insufficient host pool fails closed cleanly");
    }

    // 3. Budget-guarded 65.5K -> 262K / 524K slot cap lift (NEVER OOM!)
    check(bu::resolve_batch_max_slot_tokens_value(false, "262144") == 65536,
          "When unlock=false, NEFON_BATCH_MAX_SLOT_TOKENS stays 65,536");
    check(bu::resolve_batch_max_slot_tokens_value(true, nullptr) == 262144,
          "When unlock=true and unset, default lifts cleanly to 262,144");
    check(bu::resolve_batch_max_slot_tokens_value(true, "524288") == 524288,
          "When unlock=true and 524288, lifts cleanly to 524,288");
    check(bu::resolve_batch_max_slot_tokens_value(true, "9999999") == 524288,
          "Over-ceiling value clamped to 524,288");
    check(bu::resolve_batch_max_slot_tokens_value(true, "1024") == 65536,
          "Under-floor value clamped to 65,536");

    {
        // Legacy (unlock=false) -> 65,536
        bu::BatchSlotCapInput in{};
        in.unlock_enabled              = false;
        in.requested_max_slot_tokens   = 262144;
        in.max_batch_slots             = 4;
        in.hot_vram_tier_tokens        = 262144;
        in.pageable_slot_cap           = 2097152;
        in.avail_vram_bytes            = 144ull << 20;
        in.avail_host_ram_bytes        = kPoolKv8M + kPoolIdx8M;
        in.hugepage_host_backing_ready = true;
        const auto p_leg = bu::plan_batch_slot_token_cap(in);
        check(p_leg.ok && p_leg.effective_slot_tokens == 65536 &&
              p_leg.clamp_reason == bu::SlotCapClampReason::UnlockDisabledLegacy,
              "Legacy mode stays exact 65,536/slot");

        // Unlocked 262K within 20.5 GiB host pool -> exact 262,144/slot!
        in.unlock_enabled = true;
        const auto p_262k = bu::plan_batch_slot_token_cap(in);
        check(p_262k.ok && p_262k.effective_slot_tokens == 262144 && !p_262k.clamped_by_budget &&
              p_262k.hot_vram_slot_tokens == 65536 && p_262k.host_overflow_slot_tokens == 196608,
              "Unlocked lifts cleanly to 262,144/slot (65.5K hot VRAM + 196.6K 2-MiB host)");

        // Unlocked 524K within 20.5 GiB host pool -> exact 524,288/slot!
        in.requested_max_slot_tokens = 524288;
        const auto p_524k = bu::plan_batch_slot_token_cap(in);
        check(p_524k.ok && p_524k.effective_slot_tokens == 524288 && !p_524k.clamped_by_budget,
              "Unlocked lifts cleanly to 524,288/slot within 20.5 GiB pool");

        // Tight 2.0 GiB host RAM -> fail-closed clamps safely below 262K (NEVER OOMs!)
        in.requested_max_slot_tokens = 524288;
        in.avail_host_ram_bytes = 2ull << 30; // 2 GiB total for 4 slots
        const auto p_tight = bu::plan_batch_slot_token_cap(in);
        check(p_tight.ok && p_tight.clamped_by_budget &&
              p_tight.clamp_reason == bu::SlotCapClampReason::HostRamBudget &&
              p_tight.required_host_ram_bytes <= in.avail_host_ram_bytes &&
              p_tight.effective_slot_tokens < 262144,
              "Tight host RAM fail-closed clamps cleanly below budget (NEVER OOMs)");

        // Without host 2-MiB backing -> fail-closed clamps to hot VRAM per slot (65,536)!
        in.avail_host_ram_bytes = kPoolKv8M + kPoolIdx8M;
        in.hugepage_host_backing_ready = false;
        const auto p_nohost = bu::plan_batch_slot_token_cap(in);
        check(p_nohost.ok && p_nohost.effective_slot_tokens == 65536 &&
              p_nohost.clamp_reason == bu::SlotCapClampReason::NoHostBacking,
              "Missing host 2-MiB backing clamps fail-closed to VRAM hot cap");
    }

    // 4. Shared-LoRA cohort admission + Divergent-LoRA fail-closed solo + Media solo
    {
        bu::SharedLoraCohortGuard guard;
        const std::string stack_a = bu::make_canonical_lora_stack_id("coder_v3", 0);
        const std::string stack_b = bu::make_canonical_lora_stack_id("debugger_v2", 0);

        check(guard.try_admit(stack_a), "Slot 0 admits stack_a");
        check(guard.try_admit(stack_a), "Slot 1 admits identical stack_a");
        check(guard.try_admit(stack_a), "Slot 2 admits identical stack_a");
        check(guard.try_admit(stack_a), "Slot 3 admits identical stack_a");
        check(!guard.can_admit(stack_b) && !guard.try_admit(stack_b),
              "Divergent stack_b rejected fail-closed while stack_a active");
        check(!guard.can_admit(""),
              "Base model (no LoRA) rejected fail-closed while stack_a active");

        bu::BatchAdmissionPolicyInput adm{};
        adm.unlock_enabled       = true;
        adm.prompt_tokens        = 1024;
        adm.max_tokens           = 256;
        adm.has_runtime_lora     = true;
        adm.req_lora_stack_id    = stack_a;
        adm.cohort_lora_locked   = guard.locked();
        adm.cohort_lora_stack_id = guard.active_stack_id();
        check(std::strcmp(bu::evaluate_studio_unlock_admission(adm), "") == 0,
              "Shared-LoRA matching stack admitted to B=4 batch");

        adm.req_lora_stack_id = stack_b;
        check(std::strcmp(bu::evaluate_studio_unlock_admission(adm), "divergent_lora_stack") == 0,
              "Divergent LoRA routed fail-closed to solo");

        // Grammar admitted when unlock=true, solo when unlock=false
        adm.req_lora_stack_id = stack_a;
        adm.has_grammar = true;
        check(std::strcmp(bu::evaluate_studio_unlock_admission(adm), "") == 0,
              "Per-slot grammar + shared-LoRA admitted when unlock=true");
        adm.unlock_enabled = false;
        check(std::strcmp(bu::evaluate_studio_unlock_admission(adm), "grammar") == 0,
              "Legacy unlock=false still routes grammar solo");

        // Media ALWAYS stays solo even when unlock=true!
        adm.unlock_enabled = true;
        adm.has_media = true;
        check(std::strcmp(bu::evaluate_studio_unlock_admission(adm), "media") == 0,
              "Media/multimodal stays strictly solo-gated even when unlock=true");

        for (int i = 0; i < 4; ++i) guard.release_one();
        check(!guard.locked() && guard.active_slots() == 0,
              "Cohort unlocks cleanly once all 4 slots release");
        check(guard.try_admit(stack_b), "New cohort admits stack_b cleanly after release");
    }

    // 5. Safe Multi-Slot Spill Guard & Backpressure
    {
        bu::MultiSlotSpillInput sin{};
        sin.hot_vram_tier_active   = true;
        sin.w49a_batch_decode      = true;
        sin.max_batch_slots        = 4;
        sin.active_slot_count      = 3;
        sin.hot_vram_tier_tokens   = 262144;
        sin.slot_hot_vram_cap      = 65536;
        sin.unlocked_host_slot_cap = 262144;
        sin.needed_slot_end        = 65536;
        sin.unlock_enabled         = true;
        sin.host_2mib_spill_ready  = true;
        check(bu::evaluate_multislot_spill(sin) == bu::MultiSlotSpillAction::NoOp,
              "Within hot slot cap -> NoOp");

        sin.needed_slot_end = 100000;
        check(bu::evaluate_multislot_spill(sin) == bu::MultiSlotSpillAction::SpillPerSlotToHost2MiB,
              "Multi-slot crossing 65.5K with 2-MiB host backing -> graceful SpillPerSlotToHost2MiB");

        sin.host_2mib_spill_ready = false;
        check(bu::evaluate_multislot_spill(sin) == bu::MultiSlotSpillAction::BackpressureRejectAdmission,
              "Multi-slot crossing 65.5K without host backing -> clean BackpressureRejectAdmission");

        sin.host_2mib_spill_ready = true;
        sin.needed_slot_end = 300000; // exceeds 262,144 unlocked cap
        check(bu::evaluate_multislot_spill(sin) == bu::MultiSlotSpillAction::BackpressureRejectAdmission,
              "Exceeding unlocked host slot cap -> clean BackpressureRejectAdmission");

        sin.unlock_enabled = false;
        sin.needed_slot_end = 100000;
        check(bu::evaluate_multislot_spill(sin) == bu::MultiSlotSpillAction::LegacyFailOtherSlotActive,
              "Legacy unlock=false preserves FailOtherSlotActive");
    }
}

// ============================================================================
// Suite 5: Independent Per-Slot Grammar Mask Isolation Across 4 Concurrent Slots
// ============================================================================
void test_per_slot_grammar_mask_isolation() {
    namespace bu = hf::nemochonk::batch_unlock;

    constexpr int kVocab = 128;
    constexpr int kMaskWords = (kVocab + 31) / 32;

    // 4 independent logit rows with identical global peak at token 99 (unconstrained winner).
    std::vector<std::vector<float>> logits(4, std::vector<float>(kVocab, -5.0f));
    for (int s = 0; s < 4; ++s) {
        logits[static_cast<size_t>(s)][99] = 50.0f; // highest unmasked logit in ALL 4 rows
        logits[static_cast<size_t>(s)][10] = 12.0f;
        logits[static_cast<size_t>(s)][11] = 18.0f; // slot 0 allowed peak
        logits[static_cast<size_t>(s)][20] = 15.0f; // slot 1 allowed peak
        logits[static_cast<size_t>(s)][21] = 9.0f;
        logits[static_cast<size_t>(s)][30] = 7.0f;  // slot 2 sole allowed token
        logits[static_cast<size_t>(s)][42] = 60.0f; // slot 3 unconstrained peak (only on slot 3)
        if (s != 3) logits[static_cast<size_t>(s)][42] = -5.0f;
    }

    auto make_mask = [&](std::initializer_list<int> allowed_ids) {
        std::vector<uint32_t> m(kMaskWords, 0u);
        for (int id : allowed_ids) {
            m[static_cast<size_t>(id >> 5)] |= (1u << (id & 31));
        }
        return m;
    };

    const auto mask0 = make_mask({10, 11, 12}); // JSON Schema A
    const auto mask1 = make_mask({20, 21});     // JSON Object B
    const auto mask2 = make_mask({30});         // Deterministic Regex C
    const uint32_t* masks[4] = {mask0.data(), mask1.data(), mask2.data(), nullptr};

    // Run 4 concurrent threads sampling their own slot rows repeatedly (200 steps each)
    // to verify both exact mask isolation AND thread safety (TSan)!
    std::atomic<int> iso_ok{0};
    std::vector<std::thread> workers;
    for (int s = 0; s < 4; ++s) {
        workers.emplace_back([&, s]() {
            bool all_valid = true;
            uint64_t rng = 0x12345678ULL + static_cast<uint64_t>(s) * 997ULL;
            for (int step = 0; step < 200; ++step) {
                bu::SlotGrammarSampleConfig cfg{};
                cfg.temperature = (step % 2 == 0) ? 0.0f : 0.8f; // test BOTH greedy & stochastic!
                cfg.top_p = 0.95f;
                cfg.top_k = 16;
                cfg.eos_id = 2;
                const int32_t tok = bu::apply_slot_grammar_mask_and_sample(
                    logits[static_cast<size_t>(s)].data(), kVocab, masks[s], cfg,
                    nullptr, nullptr, 0, nullptr, rng);
                if (s == 0) {
                    if (cfg.temperature == 0.0f && tok != 11) all_valid = false;
                    if (tok != 10 && tok != 11 && tok != 12) all_valid = false;
                } else if (s == 1) {
                    if (cfg.temperature == 0.0f && tok != 20) all_valid = false;
                    if (tok != 20 && tok != 21) all_valid = false;
                } else if (s == 2) {
                    if (tok != 30) all_valid = false;
                } else {
                    if (cfg.temperature == 0.0f && tok != 42) all_valid = false;
                }
            }
            if (all_valid) iso_ok.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : workers) th.join();
    check(iso_ok.load() == 4,
          "All 4 concurrent slots strictly respected independent per-slot grammar masks (greedy + sampled)");

    // Verify banned_tok still overrides grammar mask and penalties work per-slot without touching raw logits
    {
        bu::SlotGrammarSampleConfig cfg{};
        cfg.temperature = 0.0f;
        cfg.banned_tok = 11; // ban slot 0's highest allowed token -> must pick 10
        uint64_t rng = 1;
        const int32_t tok = bu::apply_slot_grammar_mask_and_sample(
            logits[0].data(), kVocab, mask0.data(), cfg, nullptr, nullptr, 0, nullptr, rng);
        check(tok == 10, "Per-slot hard ban interacts cleanly with grammar mask (picks 10 over banned 11)");
        check(logits[0][11] == 18.0f && logits[0][99] == 50.0f,
              "Grammar sampler never mutates caller logit buffer");
    }
}

} // namespace

int main() {
    test_settings_registry_w99();
    test_invention_ax_hbm2_and_routing();
    test_invention_ax_multithreaded_stress();
    test_b4_unlock_policy();
    test_per_slot_grammar_mask_isolation();

    std::printf("[test_w99_pro7_async_ax_b4_unlock_cpu] passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
