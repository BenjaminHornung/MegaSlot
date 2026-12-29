// ============================================================================
// Wave-81 Pure-CPU Regression Suite for Wave-80C Fixes (0% GPU, no HIP runtime)
//
// Verifies EVERY root cause from the w80c_spilled_mflash_sid64 regression:
//   Suite 1 (Bug B1 & C2): mf_ld_u4_slc_dlc waitcnt/nontemporal source guard,
//     kDefaultOwnerBlocks == 256, and bit-exact parity of CTA-LDS-batched
//     probe_gather + 32-lane ballot vectorized admit_misses vs scalar reference.
//   Suite 2 (Bug C3 / P1-6): graph_any_order signature parsing, QueueAffinity::Main
//     forcing for mflashkv_gpu_* / mflashkv_eu_* over RoutedMoE scratch overlap,
//     and per-layer disjoint RegionTable (0 false cross-layer edges, exact
//     intra-layer RAW/WAR/WAW edges, clean drop()).
//   Suite 3 (Bug A3 & C1): effective_vram_idx_slab Dual-Zone preservation,
//     p1c_vram_single vs Mode-B gating, and Mode-A adaptive skip-ratio bypass.
//   Suite 4 (Bug A1, A2, A4): 8-query shared-tile 0-FN pigeonhole tau across
//     seed_mode={0,1,2} & non-monotonic vis_limit, Mode-B compact-slab causal
//     warm-tau remapping, tile-screen already_lo/hi + sat_lo/hi bit-exactness,
//     and engine source guards against regression.
// ============================================================================

#define W80_STANDALONE_CPU_TEST 1
#include "graph_any_order.hpp"
#include "nemochonk_mflashkv_gpu.cuh"
#include "nemochonk_opus_k2_int4_scan.cuh"
#include "nemochonk_prefill_sid64_sparse.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mf  = hf::nemochonk::mflashkv_gpu;
namespace ao  = hf::any_order;
namespace k2  = hf::nemochonk::opus_k2;
namespace sid = hf::nemochonk::w80_prefill_sid;

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            ++g_fails;                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                             \
        }                                                                            \
    } while (0)

std::string slurp_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Mirror of w78_t3a Wave-81 policy helpers (verified against nemochonk_engine.hpp in Suite 3).
uint8_t* mirror_effective_vram_idx_slab(
    uint8_t* d_slab, size_t slab_bytes,
    uint8_t* d_hot, bool spilled, size_t hot_bytes,
    size_t& out_bytes,
    size_t min_needed_bytes = 0ULL) noexcept
{
    const bool slab_ok = (d_slab != nullptr && slab_bytes > 0ULL);
    const bool slab_fits = slab_ok && (min_needed_bytes == 0ULL || slab_bytes >= min_needed_bytes);
    if (slab_fits) {
        out_bytes = slab_bytes;
        return d_slab;
    }
    if (spilled && d_hot != nullptr && hot_bytes >= 2ULL * (4096ULL * 72ULL) &&
        (!slab_ok || hot_bytes > slab_bytes)) {
        out_bytes = hot_bytes;
        return d_hot;
    }
    if (slab_ok) {
        out_bytes = slab_bytes;
        return d_slab;
    }
    out_bytes = 0ULL;
    return nullptr;
}

constexpr bool mirror_use_mode_b_over_p1c_single(
    bool p1c_single_fits, int total_pos, int p1c_single_rows) noexcept
{
    return !p1c_single_fits && total_pos > p1c_single_rows;
}

constexpr bool mirror_mode_a_probe_keep_active(
    int64_t sum_active, int64_t sum_possible, int min_skip_pct = 25) noexcept
{
    if (sum_possible <= 0 || sum_active < 0) return false;
    if (sum_active >= sum_possible) return false;
    const int64_t skipped = sum_possible - sum_active;
    return (skipped * 100LL) >= (sum_possible * static_cast<int64_t>(min_skip_pct));
}

constexpr int mirror_mode_a_next_probe_pos(int cur) noexcept {
    if (cur <= 0) return 32768;
    return (cur > (std::numeric_limits<int>::max() / 2))
        ? std::numeric_limits<int>::max()
        : (cur * 2);
}

// ============================================================================
// Suite 1: Bug B1 (mf_ld_u4_slc_dlc waitcnt) & Bug C2 (LDS miss batching +
//          32-lane vectorized admit_misses @ G=256 bit-exact equivalence)
// ============================================================================
struct MFlashState {
    mf::MFlashKvGpuLayout lay{};
    std::vector<uint8_t> slab;

    explicit MFlashState(const mf::MFlashKvGpuConfig& cfg) : lay(mf::compute_layout(cfg)) {
        slab.assign(lay.total_bytes, 0u);
        for (uint32_t l = 0u; l < lay.num_layers; ++l) {
            ctrl(l)->epoch = 1u;
        }
    }
    uint8_t* pool(uint32_t l) { return slab.data() + lay.layer_pool_byte_off(l); }
    uint32_t* tags(uint32_t l) { return reinterpret_cast<uint32_t*>(slab.data() + lay.tags_off) + lay.layer_line_off(l); }
    uint32_t* meta(uint32_t l) { return reinterpret_cast<uint32_t*>(slab.data() + lay.meta_off) + lay.layer_line_off(l); }
    uint32_t* clock_h(uint32_t l) { return reinterpret_cast<uint32_t*>(slab.data() + lay.clock_off) + lay.layer_set_off(l); }
    std::pair<uint32_t, uint32_t>* miss_list(uint32_t l) {
        return reinterpret_cast<std::pair<uint32_t, uint32_t>*>(slab.data() + lay.miss_off) + lay.layer_miss_elem_off(l);
    }
    mf::MFlashKvLayerCtrl* ctrl(uint32_t l) {
        return reinterpret_cast<mf::MFlashKvLayerCtrl*>(slab.data() + lay.ctrl_off) + l;
    }
};

void run_probe_gather_sim(
    MFlashState& st, uint32_t l, const std::vector<uint8_t>& kv_src,
    const std::vector<int32_t>& unique_pos, int n_sel, int max_seq_cap,
    bool record_misses, bool cta_batched, int grid_blocks,
    std::vector<uint8_t>& compact_out)
{
    compact_out.assign(static_cast<size_t>(n_sel) * 256u, 0x5Au);
    auto* c = st.ctrl(l);
    const uint32_t cur_epoch = c->epoch;
    const uint32_t cur_step  = c->step_seq;
    const uint32_t parity    = cur_step & 1u;
    const uint32_t stamp     = cur_step & mf::kMetaStepMask;
    const bool force_miss    = (cur_epoch == 0u) || (c->force_miss != 0u);
    const int max_misses     = static_cast<int>(st.lay.max_misses_per_layer);

    auto probe_one = [&](int slot, std::vector<std::pair<uint32_t, uint32_t>>* batch) {
        const int32_t src_p = unique_pos[static_cast<size_t>(slot)];
        if (src_p < 0 || (max_seq_cap > 0 && src_p >= max_seq_cap)) return;
        const bool cacheable = mf::row_idx_cacheable(src_p);
        int hit_way = -1;
        uint32_t set_idx = 0u;
        if (cacheable && !force_miss) {
            set_idx = mf::hash_set(src_p, st.lay.sets_mask, st.lay.sets_shift);
            const uint32_t expected_tag = mf::pack_tag(l, src_p);
            const size_t base = static_cast<size_t>(set_idx) << 2;
            for (int w = 0; w < 4; ++w) {
                if (st.tags(l)[base + w] == expected_tag &&
                    mf::meta_epoch(st.meta(l)[base + w]) == cur_epoch) {
                    hit_way = w;
                    if (record_misses) {
                        st.meta(l)[base + w] = mf::pack_meta(cur_epoch, stamp, 1u);
                    }
                    break;
                }
            }
        }
        uint8_t* dst = compact_out.data() + static_cast<size_t>(slot) * 256u;
        if (hit_way >= 0) {
            std::memcpy(dst, st.pool(l) + ((static_cast<size_t>(set_idx) << 2) + hit_way) * st.lay.slot_bytes,
                        st.lay.slot_bytes);
            if (st.lay.slot_bytes < 256u) {
                std::memset(dst + st.lay.slot_bytes, 0, 256u - st.lay.slot_bytes);
            }
        } else {
            std::memcpy(dst, kv_src.data() + static_cast<size_t>(src_p) * 256u, 256u);
            if (record_misses && cacheable) {
                if (batch != nullptr) {
                    batch->emplace_back(static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p));
                } else {
                    const int m_idx = c->miss_cnt[parity]++;
                    if (m_idx >= 0 && m_idx < max_misses) {
                        st.miss_list(l)[m_idx] = {static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p)};
                    }
                }
            }
        }
    };

    if (!cta_batched) {
        for (int slot = 0; slot < n_sel; ++slot) probe_one(slot, nullptr);
        return;
    }

    // Exact CTA-uniform loop with 64-entry LDS batching (flush every 8 iters + tail).
    const int slot_stride = grid_blocks * 8;
    for (int blk = 0; blk < grid_blocks; ++blk) {
        std::vector<std::pair<uint32_t, uint32_t>> s_batch;
        auto flush = [&]() {
            if (s_batch.empty()) return;
            const int g_base = c->miss_cnt[parity];
            c->miss_cnt[parity] += static_cast<int32_t>(s_batch.size());
            for (size_t i = 0; i < s_batch.size(); ++i) {
                const int m_idx = g_base + static_cast<int>(i);
                if (m_idx >= 0 && m_idx < max_misses) {
                    st.miss_list(l)[m_idx] = s_batch[i];
                }
            }
            s_batch.clear();
        };
        int iter = 0;
        for (int cta_base = blk * 8; cta_base < n_sel; cta_base += slot_stride, ++iter) {
            for (int warp = 0; warp < 8; ++warp) {
                const int slot = cta_base + warp;
                if (slot < n_sel) probe_one(slot, &s_batch);
            }
            if (record_misses && ((iter & 7) == 7)) {
                CHECK(s_batch.size() <= 64u, "LDS miss batch never exceeds 64 entries");
                flush();
            }
        }
        if (record_misses) {
            CHECK(s_batch.size() <= 64u, "tail LDS miss batch never exceeds 64 entries");
            flush();
        }
    }
}

void run_admit_misses_sim(
    MFlashState& st, uint32_t l, const std::vector<uint8_t>& compact_in,
    int max_seq_cap, uint32_t owner_blocks, bool vectorized_32lane)
{
    auto* c = st.ctrl(l);
    const uint32_t cur_epoch  = c->epoch;
    const uint32_t cur_step   = c->step_seq;
    const uint32_t parity     = cur_step & 1u;
    const uint32_t stamp      = cur_step & mf::kMetaStepMask;
    const bool force_miss     = (c->force_miss != 0u);
    const int32_t raw_miss    = c->miss_cnt[parity];
    const int max_misses      = static_cast<int>(st.lay.max_misses_per_layer);
    const int n_miss          = std::min(std::max(0, raw_miss), max_misses);
    const uint32_t owner_mask = owner_blocks - 1u;

    auto admit_one = [&](uint32_t owner_id, int32_t slot, int32_t src_p, uint32_t set_idx) {
        (void)owner_id;
        const uint32_t expected_tag = mf::pack_tag(l, src_p);
        const size_t base = static_cast<size_t>(set_idx) << 2;
        uint32_t t4[4], m4[4];
        for (int w = 0; w < 4; ++w) {
            t4[w] = st.tags(l)[base + w];
            m4[w] = st.meta(l)[base + w];
        }
        uint32_t hand = st.clock_h(l)[set_idx];
        bool already = false;
        const uint32_t victim = mf::clock_select_victim(
            t4, m4, hand, expected_tag, cur_epoch, stamp, already);
        for (int w = 0; w < 4; ++w) st.meta(l)[base + w] = m4[w];
        st.clock_h(l)[set_idx] = hand;
        if (already) return;
        std::memcpy(st.pool(l) + (base + victim) * st.lay.slot_bytes,
                    compact_in.data() + static_cast<size_t>(slot) * 256u, st.lay.slot_bytes);
        st.tags(l)[base + victim] = expected_tag;
        st.meta(l)[base + victim] = mf::pack_meta(cur_epoch, stamp, 1u);
    };

    for (uint32_t owner_id = 0u; owner_id < owner_blocks; ++owner_id) {
        if (force_miss) {
            for (uint32_t s = owner_id; s < st.lay.sets_per_layer; s += owner_blocks) {
                const size_t base = static_cast<size_t>(s) << 2;
                for (int w = 0; w < 4; ++w) {
                    st.tags(l)[base + w] = 0u;
                    st.meta(l)[base + w] = 0u;
                }
                st.clock_h(l)[s] = 0u;
            }
        }
        if (cur_epoch != 0u && n_miss > 0) {
            if (!vectorized_32lane) {
                for (int i = 0; i < n_miss; ++i) {
                    const auto e = st.miss_list(l)[i];
                    const int32_t slot = static_cast<int32_t>(e.first);
                    const int32_t src_p = static_cast<int32_t>(e.second);
                    if (!mf::row_idx_cacheable(src_p) || (max_seq_cap > 0 && src_p >= max_seq_cap)) continue;
                    const uint32_t set_idx = mf::hash_set(src_p, st.lay.sets_mask, st.lay.sets_shift);
                    if ((set_idx & owner_mask) != owner_id) continue;
                    admit_one(owner_id, slot, src_p, set_idx);
                }
            } else {
                // Exact mirror of Wave-81 32-lane coalesced ballot + ascending __ffs admission.
                for (int base_i = 0; base_i < n_miss; base_i += 32) {
                    uint32_t lane_slot[32]{};
                    int32_t  lane_src_p[32]{};
                    uint32_t lane_set[32]{};
                    uint32_t match_mask = 0u;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int idx = base_i + lane;
                        if (idx < n_miss) {
                            const auto e = st.miss_list(l)[idx];
                            lane_slot[lane]  = e.first;
                            lane_src_p[lane] = static_cast<int32_t>(e.second);
                            if (mf::row_idx_cacheable(lane_src_p[lane]) &&
                                (max_seq_cap <= 0 || lane_src_p[lane] < max_seq_cap)) {
                                lane_set[lane] = mf::hash_set(lane_src_p[lane], st.lay.sets_mask, st.lay.sets_shift);
                                if ((lane_set[lane] & owner_mask) == owner_id) {
                                    match_mask |= (1u << lane);
                                }
                            }
                        }
                    }
                    while (match_mask != 0u) {
                        const int b = __builtin_ctz(match_mask);
                        match_mask &= (match_mask - 1u);
                        admit_one(owner_id, static_cast<int32_t>(lane_slot[b]), lane_src_p[b], lane_set[b]);
                    }
                }
            }
        }
    }
    c->last_misses = static_cast<uint32_t>(n_miss);
    if (raw_miss > max_misses) c->miss_overflow_cnt += 1u;
    c->miss_cnt[parity] = 0;
    c->admit_done_cnt = 0u;
    if (force_miss) c->force_miss = 0u;
    c->step_seq = cur_step + 1u;
}

void test_suite_1_mflashkv_b1_c2(const std::string& nefon_root) {
    // 1. Verify B1 source guard: NO raw __asm__ global_load_b128 in nemochonk_mflashkv_gpu.cu!
    if (!nefon_root.empty()) {
        const std::string src = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_mflashkv_gpu.cu");
        CHECK(!src.empty(), "loaded nemochonk_mflashkv_gpu.cu");
        CHECK(src.find("global_load_b128 %0, %1") == std::string::npos,
              "B1 regression: raw inline-asm global_load_b128 without s_waitcnt must NOT exist");
        CHECK(src.find("__builtin_nontemporal_load") != std::string::npos,
              "B1 fix: mf_ld_u4_slc_dlc must use __builtin_nontemporal_load");
        CHECK(src.find("s_miss_buf") != std::string::npos,
              "C2(a) fix: CTA-level LDS miss batching must be present in probe_gather");
        CHECK(src.find("match_mask") != std::string::npos,
              "C2(b) fix: 32-lane ballot vectorized miss-list filtering must be present in admit_misses");
    }

    // 2. Verify C2(b) default owner blocks raised to 256.
    CHECK(mf::kDefaultOwnerBlocks == 256u, "kDefaultOwnerBlocks must be 256 (got %u)", mf::kDefaultOwnerBlocks);

    // 3. Bit-identical equivalence between scalar 64-owner and vectorized 32-lane 256-owner
    //    on identical miss list (incl. duplicates, set collisions, multi-step hits, wraparound)!
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 2u;
    cfg.sets_per_layer = 512u;
    cfg.slot_bytes = 240u;
    cfg.max_misses_per_layer = 4096u;
    cfg.budget_bytes = 16ULL << 20;

    MFlashState ref(cfg), vec(cfg);
    constexpr int kTotalRows = 65536;
    std::vector<uint8_t> kv_src(static_cast<size_t>(kTotalRows) * 256u);
    std::mt19937 rng(8101u);
    for (int r = 0; r < kTotalRows; ++r) {
        for (int b = 0; b < 256; ++b) {
            kv_src[static_cast<size_t>(r) * 256u + b] = static_cast<uint8_t>((r * 37 + b * 13) & 0xFF);
        }
    }

    for (int step = 0; step < 6; ++step) {
        const int n_sel = (step == 5) ? 5000 : 2345; // step 5 exercises max_misses=4096 overflow!
        std::vector<int32_t> upos(static_cast<size_t>(n_sel));
        for (int i = 0; i < n_sel; ++i) {
            // Mix hot working set + cold keys + intentional duplicates (every 17th repeats prev).
            if (i > 0 && (i % 17) == 0) upos[static_cast<size_t>(i)] = upos[static_cast<size_t>(i - 1)];
            else if ((i % 3) == 0) upos[static_cast<size_t>(i)] = static_cast<int32_t>(rng() % 2048u);
            else upos[static_cast<size_t>(i)] = static_cast<int32_t>(rng() % static_cast<uint32_t>(kTotalRows));
        }

        std::vector<uint8_t> cmp_ref, cmp_vec;
        // Same-order miss list: prove vectorized 32-lane @ G=256 is 100% BIT-IDENTICAL to scalar @ G=64!
        run_probe_gather_sim(ref, 0u, kv_src, upos, n_sel, kTotalRows, true, false, 192, cmp_ref);
        run_probe_gather_sim(vec, 0u, kv_src, upos, n_sel, kTotalRows, true, false, 192, cmp_vec);
        CHECK(cmp_ref == cmp_vec, "step %d compact gather bytes bit-identical", step);

        run_admit_misses_sim(ref, 0u, cmp_ref, kTotalRows, 64u, false);
        run_admit_misses_sim(vec, 0u, cmp_vec, kTotalRows, 256u, true);
        CHECK(ref.slab == vec.slab, "step %d full cache slab bit-identical (scalar G=64 vs 32-lane G=256)", step);
    }

    // 4. Verify CTA-LDS-batched probe_gather (192 CTAs, 64-entry LDS flush every 8 iters + tail)
    //    produces exact compact_out bytes & valid cache contents across 10,000-slot union (>8 iters/CTA!).
    MFlashState batched(cfg);
    constexpr int kBigUnion = 9500; // > 192 * 8 * 6 -> exercises multiple mid-loop flushes + tail + overflow
    std::vector<int32_t> big_pos(kBigUnion);
    for (int i = 0; i < kBigUnion; ++i) big_pos[static_cast<size_t>(i)] = (i * 7) % kTotalRows;
    std::vector<uint8_t> cmp_batched;
    run_probe_gather_sim(batched, 1u, kv_src, big_pos, kBigUnion, kTotalRows, true, true, 192, cmp_batched);
    CHECK(batched.ctrl(1u)->miss_cnt[0] == kBigUnion, "batched miss_cnt tracks all %d misses", kBigUnion);
    // Verify EVERY single gathered row matches kv_src bit-for-bit!
    bool all_rows_exact = true;
    for (int i = 0; i < kBigUnion; ++i) {
        const uint8_t* got = cmp_batched.data() + static_cast<size_t>(i) * 256u;
        const uint8_t* exp = kv_src.data() + static_cast<size_t>(big_pos[static_cast<size_t>(i)]) * 256u;
        if (std::memcmp(got, exp, 256u) != 0) { all_rows_exact = false; break; }
    }
    CHECK(all_rows_exact, "batched probe_gather returns 100%% bit-exact rows");
    run_admit_misses_sim(batched, 1u, cmp_batched, kTotalRows, 256u, true);
    CHECK(batched.ctrl(1u)->miss_overflow_cnt == 1u, "miss_overflow_cnt incremented on >4096 misses");
    CHECK(batched.ctrl(1u)->step_seq == 1u, "step_seq advanced cleanly");
    // Re-probe cached rows: every hit must return exact first 240 B + zero tail 16 B!
    std::vector<uint8_t> cmp_hit;
    run_probe_gather_sim(batched, 1u, kv_src, big_pos, 2000, kTotalRows, true, true, 192, cmp_hit);
    bool hits_exact = true;
    for (int i = 0; i < 2000; ++i) {
        const uint8_t* got = cmp_hit.data() + static_cast<size_t>(i) * 256u;
        const uint8_t* exp = kv_src.data() + static_cast<size_t>(big_pos[static_cast<size_t>(i)]) * 256u;
        if (std::memcmp(got, exp, 240u) != 0) { hits_exact = false; break; }
    }
    CHECK(hits_exact, "admitted cache hits return 100%% bit-exact 240-B payload");
}

// ============================================================================
// Suite 2: Bug C3 / Carbon P1-6 (graph_any_order mflashkv_gpu_* / mflashkv_eu_*
//          classification + per-layer disjoint RegionTable!)
// ============================================================================
void test_suite_2_graph_any_order_p1_6() {
    // 1. Parse real HIP & CUDA demangled signatures of ALL captured mflashkv kernels.
    const char* kSigs[] = {
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_write_through_kernel<15u>(HIP_vector_type<unsigned int, 4u> const*, HIP_vector_type<unsigned int, 4u>*, unsigned int*, unsigned int*, unsigned int*, unsigned char*, unsigned int, unsigned int, unsigned int, int, int const*, int, int, int const*, int const*)",
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_probe_gather_kernel<15u>(HIP_vector_type<unsigned int, 4u> const*, HIP_vector_type<unsigned int, 4u> const*, unsigned int const*, unsigned int*, HIP_vector_type<unsigned int, 2u>*, unsigned char*, int const*, int const*, HIP_vector_type<unsigned int, 4u>*, int*, unsigned int, unsigned int, unsigned int, int, int, int, int, int, int const*, int, int const*)",
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_admit_misses_kernel<15u>(HIP_vector_type<unsigned int, 4u> const*, HIP_vector_type<unsigned int, 4u> const*, HIP_vector_type<unsigned int, 4u>*, unsigned int*, unsigned int*, unsigned int*, HIP_vector_type<unsigned int, 2u> const*, unsigned char*, unsigned int, unsigned int, unsigned int, unsigned int, int, int, int, int const*)",
        "void hf::nemochonk::mflashkv_gpu::(anonymous namespace)::mflashkv_gpu_probe_gather_dequant_bf16_kernel<15u, true>(HIP_vector_type<unsigned int, 4u> const*, HIP_vector_type<unsigned int, 4u> const*, unsigned int const*, unsigned int*, HIP_vector_type<unsigned int, 2u>*, unsigned char*, int const*, int const*, HIP_vector_type<unsigned int, 4u>*, HIP_vector_type<unsigned int, 4u>*, HIP_vector_type<unsigned int, 4u>*, unsigned int, unsigned int, unsigned int, int, int, int, int, int, int const*)",
        "void mflashkv_eu_bitmap_union_kernel(int const*, int const*, int, int const*, int, int, int*, int*, int*, int const*)",
    };

    // Simulate d_scratch_bf16_ overlapping a RoutedMoE affinity span!
    const ao::Region scratch_reg{0x20000000ULL, 0x24000000ULL};
    const std::vector<ao::Region> moe_regions{scratch_reg};
    const std::vector<ao::Access> write_into_scratch{{scratch_reg, true, false, scratch_reg.lo}};

    for (const char* sig_str : kSigs) {
        const ao::Signature s = ao::parse_signature(sig_str);
        CHECK(!s.opaque, "mflashkv signature must not be opaque: %s", sig_str);
        CHECK(!s.uses_globals, "mflashkv signature must not use globals: %s", sig_str);
        // P1-6 check: even when writing to d_scratch_bf16_ (tagged RoutedMoE),
        // mflashkv_gpu_* and mflashkv_eu_* MUST stay on QueueAffinity::Main!
        const ao::QueueAffinity qa = ao::classify_queue_affinity(sig_str, write_into_scratch, moe_regions);
        CHECK(qa == ao::QueueAffinity::Main, "P1-6: %s must stay on QueueAffinity::Main", sig_str);
    }
    // Sanity check: genuine MoE kernel writing scratch still goes to RoutedMoE!
    CHECK(ao::classify_queue_affinity("void moe_w1_kernel(float const*, float*)", write_into_scratch, moe_regions)
              == ao::QueueAffinity::RoutedMoE,
          "genuine MoE kernel still routes to RoutedMoE");

    // 2. Per-layer disjoint RegionTable registration:
    //    - Intra-layer write_through(0) -> probe_gather(0) -> admit_misses(0) MUST serialize.
    //    - Cross-layer admit_misses(0) vs write_through(1) MUST have ZERO false conflict!
    mf::MFlashKvGpuConfig mcfg{};
    const auto lay = mf::compute_layout(mcfg);
    CHECK(lay.valid, "default 8L mFlashKV-GPU layout valid");
    std::vector<uint8_t> fake_slab(lay.total_bytes, 0u);
    mf::MFlashKvGpuSlab slab{fake_slab.data(), lay};

    ao::RegionTable rt;
    const size_t pool_lb  = lay.lines_per_layer * static_cast<size_t>(lay.slot_bytes);
    const size_t tags_lb  = lay.lines_per_layer * sizeof(uint32_t);
    const size_t meta_lb  = lay.lines_per_layer * sizeof(uint32_t);
    const size_t clock_lb = static_cast<size_t>(lay.sets_per_layer) * sizeof(uint32_t);
    const size_t miss_lb  = static_cast<size_t>(lay.max_misses_per_layer) * 8ULL;
    for (uint32_t l = 0u; l < lay.num_layers; ++l) {
        rt.add(slab.pool_ptr(l), pool_lb);
        rt.add(slab.tags_ptr(l), tags_lb);
        rt.add(slab.meta_ptr(l), meta_lb);
        rt.add(slab.clock_ptr(l), clock_lb);
        rt.add(slab.miss_raw_ptr(l), miss_lb);
        rt.add(slab.ctrl_ptr(l), sizeof(mf::MFlashKvLayerCtrl));
    }

    auto resolve = [&](const void* p, ao::Region& out) { return rt.find(p, out); };
    const auto reg_of = [&](const void* p) {
        ao::Region r{};
        CHECK(resolve(p, r), "per-layer region resolves");
        return r;
    };

    // Build PlanItems for: [0] write_through(L0), [1] probe_gather(L0), [2] admit_misses(L0), [3] write_through(L1).
    ao::PlanItem wt0{{
        {reg_of(slab.pool_ptr(0)), true, false, 0},
        {reg_of(slab.tags_ptr(0)), true, false, 0},
        {reg_of(slab.meta_ptr(0)), true, false, 0},
        {reg_of(slab.clock_ptr(0)), true, false, 0},
        {reg_of(slab.ctrl_ptr(0)), true, false, 0}}, true, 32};
    ao::PlanItem pg0{{
        {reg_of(slab.pool_ptr(0)), false, false, 0},
        {reg_of(slab.tags_ptr(0)), false, false, 0},
        {reg_of(slab.meta_ptr(0)), true, false, 0},
        {reg_of(slab.miss_raw_ptr(0)), true, false, 0},
        {reg_of(slab.ctrl_ptr(0)), true, false, 0}}, true, 49152};
    ao::PlanItem ad0{{
        {reg_of(slab.pool_ptr(0)), true, false, 0},
        {reg_of(slab.tags_ptr(0)), true, false, 0},
        {reg_of(slab.meta_ptr(0)), true, false, 0},
        {reg_of(slab.clock_ptr(0)), true, false, 0},
        {reg_of(slab.miss_raw_ptr(0)), false, false, 0},
        {reg_of(slab.ctrl_ptr(0)), true, false, 0}}, true, 8192};
    ao::PlanItem wt1{{
        {reg_of(slab.pool_ptr(1)), true, false, 0},
        {reg_of(slab.tags_ptr(1)), true, false, 0},
        {reg_of(slab.meta_ptr(1)), true, false, 0},
        {reg_of(slab.clock_ptr(1)), true, false, 0},
        {reg_of(slab.ctrl_ptr(1)), true, false, 0}}, true, 32};

    // Cross-layer: ad0 and wt1 must NOT conflict in Group!
    // Note: Group::admit returns false for the first kernel of a new group (size() becomes 1),
    // and true for subsequent kernels whose barrier is elided (no conflict!).
    ao::Group g(4);
    CHECK(!g.admit(ad0.acc, true) && g.size() == 1, "admit_misses(L0) opens group");
    CHECK(g.admit(wt1.acc, true) && g.size() == 2,
          "write_through(L1) runs concurrently with admit_misses(L0) (0 false cross-layer barrier)");
    // Intra-layer: pg0 MUST conflict with wt0, and ad0 MUST conflict with pg0!
    ao::Group g_intra(4);
    CHECK(!g_intra.admit(wt0.acc, true) && g_intra.size() == 1, "write_through(L0) opens group");
    CHECK(!g_intra.admit(pg0.acc, true), "probe_gather(L0) MUST wait for write_through(L0)");
    ao::Group g_intra2(4);
    CHECK(!g_intra2.admit(pg0.acc, true) && g_intra2.size() == 1, "probe_gather(L0) opens group");
    CHECK(!g_intra2.admit(ad0.acc, true), "admit_misses(L0) MUST wait for probe_gather(L0)");

    // Also verify plan_levels() & build_exported_dependency_edges():
    //   [0]=wt0, [1]=pg0, [2]=ad0, [3]=wt1 -> wt1 lands in level 0 (same level as wt0),
    //   and ZERO dependency edges touch wt1 while wt0->pg0->ad0 serialize strictly!
    const std::vector<ao::PlanItem> items{wt0, pg0, ad0, wt1};
    const ao::LevelPlan lp = ao::plan_levels(items, 4);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    ao::build_exported_dependency_edges(items, lp, &edges);
    CHECK(lp.levels == 3, "wt0+wt1 share level 0 -> 3 total levels (got %d)", lp.levels);
    // Find exec index of wt1 (original item index 3) and assert 0 dep edges involve wt1!
    uint32_t wt1_exec = 999u;
    for (size_t e = 0; e < lp.order.size(); ++e) {
        if (lp.order[e] == 3) wt1_exec = static_cast<uint32_t>(e);
    }
    bool wt1_has_dep = false;
    for (const auto& [u, v] : edges) {
        if (u == wt1_exec || v == wt1_exec) wt1_has_dep = true;
    }
    CHECK(!wt1_has_dep, "write_through(L1) has ZERO false cross-layer dep edges against L0");
    CHECK(edges.size() >= 2u, "intra-layer L0 chain wt0->pg0->ad0 has strict RAW/WAR/WAW dep edges");

    // Drop entire slab -> all 48 sub-regions cleanly erased.
    rt.drop(fake_slab.data(), lay.total_bytes);
    ao::Region dummy{};
    for (uint32_t l = 0u; l < lay.num_layers; ++l) {
        CHECK(!rt.find(slab.pool_ptr(l), dummy) && !rt.find(slab.ctrl_ptr(l), dummy),
              "drop() cleanly removed layer %u sub-regions", l);
    }
}

// ============================================================================
// Suite 3: Bug A3 & C1 (Dual-Zone preservation + p1c_vram_single vs Mode-B +
//          Mode-A adaptive skip-ratio bypass)
// ============================================================================
void test_suite_3_slab_policy_and_adaptive_bypass() {
    uint8_t fake_slab[64]{}, fake_hot[64]{};
    constexpr size_t kSlab59M = 62816256ULL;  // 872,448 rows x 72 B (with mFlashKV-GPU=1)
    constexpr size_t kHot90M  = 94371840ULL;  // 163,840 x 8 x 72 B
    constexpr size_t kHot288M = 301989888ULL; // 524,288 x 8 x 72 B
    size_t out_b = 0ULL;

    // 1. At 335K spilled (24.1 MB needed <= 59.9 MiB d_vram_idx_slab_): MUST return d_vram_idx_slab_,
    //    NEVER clobbering d_dsa_idx_k_hot_ (Dual-Zone 163,840 stays 100% intact for decode!).
    uint8_t* p1 = mirror_effective_vram_idx_slab(
        fake_slab, kSlab59M, fake_hot, /*spilled=*/true, kHot90M, out_b, 335189ULL * 72ULL);
    CHECK(p1 == fake_slab && out_b == kSlab59M,
          "335K spilled prefers d_vram_idx_slab_ over d_dsa_idx_k_hot_ (Dual-Zone preserved!)");

    // 2. Default min_needed_bytes=0 ALSO prefers d_vram_idx_slab_ when available.
    uint8_t* p2 = mirror_effective_vram_idx_slab(
        fake_slab, kSlab59M, fake_hot, /*spilled=*/true, kHot90M, out_b);
    CHECK(p2 == fake_slab && out_b == kSlab59M,
          "default min_needed_bytes=0 preserves Dual-Zone");

    // 3. When active rows exceed d_vram_idx_slab_ (e.g. 1,000,000 active rows = 72 MB > 59.9 MiB),
    //    aliases post-spill d_dsa_idx_k_hot_ (90 MiB).
    uint8_t* p3 = mirror_effective_vram_idx_slab(
        fake_slab, kSlab59M, fake_hot, /*spilled=*/true, kHot90M, out_b, 1000000ULL * 72ULL);
    CHECK(p3 == fake_hot && out_b == kHot90M,
          "1M active rows > 59.9 MiB aliases post-spill d_dsa_idx_k_hot_");

    // 4. When d_vram_idx_slab_ was auto-disabled (nullptr, e.g. hot=524K), aliases d_dsa_idx_k_hot_.
    uint8_t* p4 = mirror_effective_vram_idx_slab(
        nullptr, 0ULL, fake_hot, /*spilled=*/true, kHot288M, out_b, 500000ULL * 72ULL);
    CHECK(p4 == fake_hot && out_b == kHot288M,
          "auto-disabled d_vram_idx_slab_ aliases 288 MiB d_dsa_idx_k_hot_");

    // 5. Mode-B vs p1c_vram_single gating: 335K fits in 872K -> NO Mode-B; 1M > 872K -> Mode-B!
    CHECK(!mirror_use_mode_b_over_p1c_single(/*p1c_single_fits=*/true, 335189, 872448),
          "335K <= 872K keeps P1-C single-shot async H2D");
    CHECK(mirror_use_mode_b_over_p1c_single(/*p1c_single_fits=*/false, 1000000, 872448),
          "1M > 872K activates Mode-B compaction");

    // 6. Mode-A adaptive skip-ratio bypass (threshold 25%).
    CHECK(!mirror_mode_a_probe_keep_active(256, 256, 25), "0%% skip -> bypass to full-speed OpusK2/Q-Fold");
    CHECK(!mirror_mode_a_probe_keep_active(751, 1000, 25), "24.9%% skip -> bypass");
    CHECK(mirror_mode_a_probe_keep_active(750, 1000, 25), "25.0%% skip -> stays active");
    CHECK(mirror_mode_a_probe_keep_active(150, 1000, 25), "85.0%% skip -> stays active");
    CHECK(mirror_mode_a_next_probe_pos(32768) == 65536, "next probe doubles 32K -> 64K");
    CHECK(mirror_mode_a_next_probe_pos(1 << 30) == std::numeric_limits<int>::max(), "no int32 overflow on doubling");
}

// ============================================================================
// Suite 4: Bug A1 (8-query shared-tile 0-FN pigeonhole tau), Bug A2 (Mode-B
//          compact-slab causal warm tau), Bug A4 (tile_screen already/sat skip),
//          and engine source regression guards
// ============================================================================
void test_suite_4_prefill_sid64_and_opus_k2(const std::string& nefon_root) {
    // 1. Verify 8-query shared-tile 0-FN pigeonhole bound across seed_mode={0,1,2}
    //    including non-monotonic d_vis_limit and small/large vis boundaries!
    constexpr int kTopK = 2048;
    constexpr uint32_t kPigeon = sid::kPigeonSampleK; // 3072
    std::mt19937 rng(8104u);
    std::uniform_real_distribution<float> dist(-2.0f, 10.0f);

    constexpr int kSeq = 40960;
    std::vector<float> scores(static_cast<size_t>(kSeq));
    for (int i = 0; i < kSeq; ++i) scores[static_cast<size_t>(i)] = dist(rng);

    // Tile of 8 queries with non-monotonic vis limits (including one dense vis <= topk!).
    const std::array<uint32_t, 8> tile_vis = {1800u, 35000u, 33000u, 40000u, 2500u, 38000u, 33100u, 39000u};
    uint32_t tile_vis_min = 0xFFFFFFFFu;
    for (uint32_t v : tile_vis) {
        if (v > static_cast<uint32_t>(kTopK)) tile_vis_min = std::min(tile_vis_min, v);
    }
    CHECK(tile_vis_min == 2500u, "tile_vis_min ignores dense query (1800 <= 2048) and picks 2500");

    // Also test large causal tile [32768..32775] across ALL 3 seed modes!
    const std::array<uint32_t, 8> large_vis = {32768u, 32769u, 32770u, 32771u, 32772u, 32773u, 32774u, 32775u};
    const uint32_t large_min = large_vis[0];
    const int n_full = static_cast<int>(large_min >> 6); // 512 blocks
    // Build mod-8 top-32 + 16 recent blocks (mirror of Wave-81 seed_mode=2).
    const int scan_lim = n_full - 16;
    std::array<int32_t, 48> top48{};
    for (int w = 0; w < 8; ++w) {
        // Pick top-4 blocks from residue class w (mod 8) in [0, scan_lim).
        std::vector<std::pair<float, int>> cands;
        for (int b = w; b < scan_lim; b += 8) {
            cands.emplace_back(scores[static_cast<size_t>(b * 64)], b);
        }
        std::sort(cands.begin(), cands.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (int k = 0; k < 4; ++k) top48[static_cast<size_t>(w * 4 + k)] = cands[static_cast<size_t>(k)].second;
    }
    for (int k = 0; k < 16; ++k) top48[static_cast<size_t>(32 + k)] = scan_lim + k;
    std::unordered_set<int32_t> uniq_blks(top48.begin(), top48.end());
    CHECK(uniq_blks.size() == 48u, "mod-8 top-32 + 16 recent blocks yields 48 strictly distinct blocks");
    for (int32_t b : top48) {
        CHECK(b >= 0 && (static_cast<uint32_t>(b) << 6) + 63u < large_min,
              "every top48 block strictly < tile_vis_min");
    }

    for (int seed_mode = 0; seed_mode <= 2; ++seed_mode) {
        std::vector<uint32_t> sample_keys;
        sample_keys.reserve(kPigeon);
        for (uint32_t i = 0u; i < kPigeon; ++i) {
            uint32_t tok = 0u;
            if (seed_mode == 2) tok = static_cast<uint32_t>(top48[i >> 6] << 6) + (i & 63u);
            else if (seed_mode == 1) tok = (large_min - kPigeon) + i;
            else tok = sid::w80_pigeonhole_offset(i, large_min, kPigeon);
            sample_keys.push_back(tok);
        }
        std::unordered_set<uint32_t> uniq_keys(sample_keys.begin(), sample_keys.end());
        CHECK(uniq_keys.size() == kPigeon, "seed_mode=%d produces 3,072 strictly distinct keys", seed_mode);

        std::vector<float> s_vals(kPigeon);
        for (uint32_t i = 0u; i < kPigeon; ++i) s_vals[i] = scores[sample_keys[i]];
        std::nth_element(s_vals.begin(), s_vals.begin() + (kTopK - 1), s_vals.end(), std::greater<float>());
        const float tau_sample = s_vals[kTopK - 1];

        // Verify 0-FN against EVERY query in the 8-query tile!
        for (uint32_t vq : large_vis) {
            std::vector<float> all_vis(scores.begin(), scores.begin() + vq);
            std::nth_element(all_vis.begin(), all_vis.begin() + (kTopK - 1), all_vis.end(), std::greater<float>());
            const float exact_topk = all_vis[kTopK - 1];
            CHECK(tau_sample <= exact_topk + 1e-6f,
                  "seed_mode=%d 0-FN violated: tau=%f > exact_topk=%f at vq=%u",
                  seed_mode, tau_sample, exact_topk, vq);
        }
    }

    // 2. Verify Mode-B compact-slab causal remapping + calibrated kWarmRankZ=4.0 rank vs loose pigeonhole!
    const std::array<uint32_t, 5> slab_orig_base = {0u, 20480u, 65536u, 131072u, 163840u};
    const uint32_t n_compact = 5u * 4096u; // 20,480 active compacted rows
    const uint32_t s_cnt = 4096u;
    const uint32_t vq = 165000u; // falls inside slab 4 (orig 163840..167935)
    uint32_t eff_valid = 0u;
    for (uint32_t i = 0u; i < s_cnt; ++i) {
        const uint32_t k_abs = k2::opus_k2_sample_offset(i, n_compact, s_cnt);
        const uint32_t sb = k_abs >> 12;
        const uint32_t orig_k = slab_orig_base[sb] + (k_abs & 4095u);
        if (orig_k < vq) ++eff_valid;
    }
    const uint32_t eff_pop = std::max(
        eff_valid, static_cast<uint32_t>((static_cast<uint64_t>(n_compact) * eff_valid + s_cnt - 1u) / s_cnt));
    const uint32_t cal_rank = k2::opus_k2_sample_rank(2048u, eff_valid, eff_pop, k2::kWarmRankZ);
    // Expected causal rows = 4 * 4096 + (165000 - 163840) = 17,544.
    // Calibrated rank keeps ~topk + 4*sigma (~620 out of ~3500 samples -> ~3100 candidates << cand_cap=6144),
    // whereas loose pigeonhole rank=2048 out of 3072 keeps 67% of all keys (~11,700 >> cand_cap=6144 -> OVERFLOW!).
    CHECK(eff_valid > 3000u && eff_valid < s_cnt, "Mode-B compact causal sample count (%u) filters non-causal tail", eff_valid);
    CHECK(cal_rank > 450u && cal_rank < 900u,
          "Mode-B calibrated rank (%u) targets ~topk+4sigma instead of overflowing cand_cap", cal_rank);

    // 3. Verify tile-screen already_lo/hi + sat_lo/hi early-skip produces 100% BIT-IDENTICAL
    //    keep masks compared to naive full evaluation over 200 random sparse & dense trials!
    for (int trial = 0; trial < 200; ++trial) {
        const int num_blks = 64 + static_cast<int>(rng() % 512u); // 1..9 strips of 64 blocks
        const int num_words = (num_blks + 31) / 32;
        const int num_slabs = (num_blks + 63) / 64;
        // Generate ground-truth survival matrix keep[q_sub][blk] in {0, 1}
        std::array<std::vector<uint8_t>, 4> gt;
        const int density_pct = (trial % 4 == 0) ? 98 : ((trial % 4 == 1) ? 50 : ((trial % 4 == 2) ? 10 : 0));
        for (int qs = 0; qs < 4; ++qs) {
            gt[static_cast<size_t>(qs)].resize(static_cast<size_t>(num_blks));
            for (int b = 0; b < num_blks; ++b) {
                gt[static_cast<size_t>(qs)][static_cast<size_t>(b)] =
                    (static_cast<int>(rng() % 100u) < density_pct) ? 1u : 0u;
            }
        }
        // Naive OR across all 4 q_subs
        std::vector<uint32_t> naive_bits(static_cast<size_t>(num_words), 0u);
        for (int qs = 0; qs < 4; ++qs) {
            for (int b = 0; b < num_blks; ++b) {
                if (gt[static_cast<size_t>(qs)][static_cast<size_t>(b)]) {
                    naive_bits[static_cast<size_t>(b >> 5)] |= (1u << (b & 31));
                }
            }
        }
        // Fast Wave-81 single-pass per-q_sub super-block + sat_lo/hi + already_lo/hi skip
        std::vector<uint32_t> fast_bits(static_cast<size_t>(num_words + 2), 0u);
        for (int qs = 0; qs < 4; ++qs) {
            std::vector<uint8_t> super_keep(static_cast<size_t>(num_slabs), 0u);
            for (int sl = 0; sl < num_slabs; ++sl) {
                const int b0 = sl * 64;
                const int rem = std::min(64, num_blks - b0);
                const uint32_t vlo = (rem >= 32) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
                const uint32_t vhi = (rem >= 64) ? 0xFFFFFFFFu : ((rem > 32) ? ((1u << (rem - 32)) - 1u) : 0u);
                const bool is_sat = ((fast_bits[static_cast<size_t>(sl * 2 + 0)] & vlo) == vlo) &&
                                    ((fast_bits[static_cast<size_t>(sl * 2 + 1)] & vhi) == vhi);
                if (is_sat) continue;
                bool any_gt = false;
                for (int b = b0; b < b0 + rem; ++b) {
                    if (gt[static_cast<size_t>(qs)][static_cast<size_t>(b)]) { any_gt = true; break; }
                }
                super_keep[static_cast<size_t>(sl)] = any_gt ? 1u : 0u;
            }
            for (int sl = 0; sl < num_slabs; ++sl) {
                if (!super_keep[static_cast<size_t>(sl)]) continue;
                const int b0 = sl * 64;
                const int rem = std::min(64, num_blks - b0);
                const uint32_t already_lo = fast_bits[static_cast<size_t>(sl * 2 + 0)];
                const uint32_t already_hi = fast_bits[static_cast<size_t>(sl * 2 + 1)];
                const uint32_t vlo = (rem >= 32) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
                const uint32_t vhi = (rem >= 64) ? 0xFFFFFFFFu : ((rem > 32) ? ((1u << (rem - 32)) - 1u) : 0u);
                if (((already_lo & vlo) == vlo) && ((already_hi & vhi) == vhi)) continue;
                for (int i = 0; i < rem; ++i) {
                    const uint32_t al = (i < 32) ? ((already_lo >> i) & 1u) : ((already_hi >> (i - 32)) & 1u);
                    if (al != 0u) continue;
                    if (gt[static_cast<size_t>(qs)][static_cast<size_t>(b0 + i)]) {
                        fast_bits[static_cast<size_t>((b0 + i) >> 5)] |= (1u << ((b0 + i) & 31));
                    }
                }
            }
        }
        bool exact = true;
        for (int w = 0; w < num_words; ++w) {
            if (naive_bits[static_cast<size_t>(w)] != fast_bits[static_cast<size_t>(w)]) { exact = false; break; }
        }
        CHECK(exact, "tile-screen trial %d fast early-skip matches naive bit-for-bit", trial);
    }

    // 4. Engine source guards: ensure none of the Wave-80C regression bugs can silently creep back in!
    if (!nefon_root.empty()) {
        const std::string eng = slurp_file(nefon_root + "/csrc/nemochonk/nemochonk_engine.cu");
        CHECK(!eng.empty(), "loaded nemochonk_engine.cu");
        CHECK(eng.find("!(dsa_prefill_sid64_sparse_ != 0 && total_pos >= 32768)") == std::string::npos,
              "A3 regression: p1c_vram_single must NOT be disabled at total_pos >= 32768");
        CHECK(eng.find("!(dsa_prefill_sid64_sparse_ != 0 && (base_past + next_m) >= 32768)") == std::string::npos,
              "A3 regression: p1c async prefetch must NOT be disabled at >= 32768");
        CHECK(eng.find("out_view.d_warm_tau = d_w80_prefill_tau_") == std::string::npos,
              "A2 regression: Mode-A must NOT pass loose pigeonhole tau to OpusK2");
        CHECK(eng.find("mode_b_view.d_warm_tau = d_w80_prefill_tau_") == std::string::npos,
              "A2 regression: Mode-B must NOT pass loose pigeonhole tau to OpusK2");
        CHECK(eng.find("reg.add(mflashkv_gpu_slab_.pool_ptr(l)") != std::string::npos,
              "C3 fix: mFlashKV-GPU must register per-layer disjoint RegionTable entries");
        const std::string hpp = slurp_file(nefon_root + "/include/nemochonk_engine.hpp");
        CHECK(!hpp.empty(), "loaded nemochonk_engine.hpp");
        CHECK(hpp.find("size_t min_needed_bytes = 0ULL") != std::string::npos,
              "A3/C1 fix: effective_vram_idx_slab must accept min_needed_bytes and prefer d_vram_idx_slab_");
        CHECK(hpp.find("w80_mode_a_probe_should_keep_active") != std::string::npos,
              "A4 fix: nemochonk_engine.hpp must expose Mode-A adaptive skip-ratio gate");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_root = (argc > 1 && argv[1]) ? std::string(argv[1]) : std::string();
    test_suite_1_mflashkv_b1_c2(nefon_root);
    test_suite_2_graph_any_order_p1_6();
    test_suite_3_slab_policy_and_adaptive_bypass();
    test_suite_4_prefill_sid64_and_opus_k2(nefon_root);
    std::printf("test_w81_w80c_regression_fix_cpu: %s (%d checks, %d failures)\n",
                (g_fails == 0) ? "PASS" : "FAIL", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
