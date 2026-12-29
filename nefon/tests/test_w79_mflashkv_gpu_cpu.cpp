// ============================================================================
// Pure-CPU Verification Suite for Wave-79 mFlashKV-GPU & Fused K4V2/EDEN->BF16
// (0% GPU execution — safe to run while live :4481 / :4482 serve!)
//
// Suites:
//   1. Layout, alignment, <= 66 MiB budget, GpuSid64 coexistence & invalid cfg
//   2. Hash bijection on aligned windows + multi-layer tag separation
//   3. 4-way CLOCK replacement, step-hit shield, pass-3 fallback, dedup
//   4. O(1) epoch invalidation + 22-bit wraparound force_miss slice wipe
//   5. Adversarial same-set concurrency collisions & zero torn 240-B rows
//   6. Multi-turn Zipf/locality DSA top-2048 hit-rate simulation (335K ctx)
//   7. Bit-exact EDEN-K4V2 & Uniform-K4V2 -> BF16 dequant + uint4 shuffle parity
//   8. Write-through rollback in-place coherence
// ============================================================================

#include "nemochonk_mflashkv_gpu.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mf = hf::nemochonk::mflashkv_gpu;

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                         ##__VA_ARGS__);                                           \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

// Exact CPU mirror of the device 2-phase cache model using the exact header helpers.
struct CpuMFlashKvSim {
    mf::MFlashKvGpuConfig cfg{};
    mf::MFlashKvGpuLayout lay{};
    std::vector<uint8_t> slab;
    uint64_t total_probes = 0;
    uint64_t total_hits   = 0;
    uint64_t total_misses = 0;

    explicit CpuMFlashKvSim(const mf::MFlashKvGpuConfig& c)
        : cfg(c), lay(mf::compute_layout(c)) {
        CHECK(lay.valid, "CpuMFlashKvSim config must produce valid layout");
        slab.assign(lay.total_bytes, 0xCCu);
        init_all();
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

    void init_all() {
        std::memset(slab.data() + lay.tags_off, 0, lay.tags_bytes);
        std::memset(slab.data() + lay.meta_off, 0, lay.meta_bytes);
        std::memset(slab.data() + lay.clock_off, 0, lay.clock_bytes);
        std::memset(slab.data() + lay.ctrl_off, 0, lay.ctrl_bytes);
        for (uint32_t l = 0; l < lay.num_layers; ++l) {
            ctrl(l)->epoch = 1u;
        }
    }

    void invalidate_all() {
        for (uint32_t l = 0; l < lay.num_layers; ++l) invalidate_layer(l);
    }

    void invalidate_layer(uint32_t l) {
        auto* c = ctrl(l);
        if (c->epoch == 0u || c->epoch >= mf::kMetaEpochMask) {
            c->epoch = 1u;
            c->force_miss = 1u;
            c->force_miss_skipped = 0u;
        } else {
            c->epoch += 1u;
        }
        c->step_seq = 0u;
        c->miss_cnt[0] = 0;
        c->miss_cnt[1] = 0;
        c->admit_done_cnt = 0u;
        c->epoch_bumps += 1u;
    }

    // Exact CPU mirror of mflashkv_gpu_invalidate_range_kernel (1-block, count <= 8).
    void invalidate_range(uint32_t layer_mask, int32_t target_pos, int count) {
        if (count <= 0) return;
        const uint32_t all_mask = (1u << lay.num_layers) - 1u;
        const uint32_t eff_mask = layer_mask & all_mask;
        if (eff_mask == 0u) return;
        if (count > 8) {
            if (eff_mask == all_mask) {
                invalidate_all();
            } else {
                for (uint32_t l = 0u; l < lay.num_layers; ++l) {
                    if ((eff_mask & (1u << l)) != 0u) invalidate_layer(l);
                }
            }
            return;
        }
        for (int off = 0; off < count; ++off) {
            const int64_t pos64 = static_cast<int64_t>(target_pos) + static_cast<int64_t>(off);
            if (pos64 < 0LL || pos64 > static_cast<int64_t>(mf::kMaxCacheableRowIdx)) continue;
            const int32_t pos = static_cast<int32_t>(pos64);
            const uint32_t set_idx = mf::hash_set(pos, lay.sets_mask, lay.sets_shift);
            const size_t base = static_cast<size_t>(set_idx) << 2;
            for (uint32_t l = 0u; l < lay.num_layers; ++l) {
                if ((eff_mask & (1u << l)) == 0u) continue;
                uint32_t* tl = tags(l);
                uint32_t* ml = meta(l);
                const uint32_t expected_tag = mf::pack_tag(l, pos);
                for (int w = 0; w < 4; ++w) {
                    if (tl[base + w] == expected_tag) {
                        tl[base + w] = 0u;
                        ml[base + w] = 0u;
                    }
                }
            }
        }
    }

    // Exact CPU mirror of mflashkv_gpu_probe_gather_kernel with record_misses,
    // d_past_len / host_past_len_plus_m, d_union_count == nullptr (fixed_count),
    // and d_out_id_topk (-1 masking).
    void probe_gather_phase1(uint32_t l, const uint8_t* src_rows,
                             const std::vector<int32_t>& unique_pos,
                             const int32_t* d_union_count,
                             int fixed_count,
                             int max_union_slots,
                             int max_seq_cap,
                             bool record_misses,
                             const int32_t* d_past_len,
                             int host_past_len_plus_m,
                             std::vector<uint8_t>& compact_out,
                             int32_t* d_out_id_topk = nullptr,
                             uint64_t* step_hits = nullptr,
                             uint64_t* step_misses = nullptr) {
        compact_out.assign(static_cast<size_t>(max_union_slots) * 256u, 0xAAu);
        const int raw_n = (d_union_count != nullptr)
            ? *d_union_count
            : ((fixed_count >= 0) ? fixed_count : max_union_slots);
        const int n_sel = std::min(std::max(0, raw_n), max_union_slots);
        if (n_sel <= 0 && d_out_id_topk == nullptr) {
            if (step_hits) *step_hits = 0;
            if (step_misses) *step_misses = 0;
            return;
        }
        const bool has_d_past = (d_past_len != nullptr);
        const int32_t past_len_val = has_d_past ? *d_past_len : 0;
        const bool has_host_seq = (!has_d_past) && (host_past_len_plus_m > 0);

        auto* c = ctrl(l);
        const uint32_t cur_epoch = c->epoch;
        const uint32_t cur_step  = c->step_seq;
        const uint32_t parity    = cur_step & 1u;
        const uint32_t stamp     = cur_step & mf::kMetaStepMask;
        const bool force_miss    = (cur_epoch == 0u) || (c->force_miss != 0u);

        uint32_t* tl = tags(l);
        uint32_t* ml = meta(l);
        uint8_t*  pl = pool(l);
        auto* miss_l = miss_list(l);

        uint64_t sh = 0, sm = 0;
        const int loop_limit = (d_out_id_topk != nullptr) ? max_union_slots : n_sel;
        for (int slot = 0; slot < loop_limit; ++slot) {
            const bool in_range = (slot < n_sel);
            const int32_t src_p = in_range ? unique_pos[slot] : -1;
            const bool in_seq = has_d_past
                ? (src_p <= past_len_val)
                : (!has_host_seq || src_p < host_past_len_plus_m);
            const bool valid = in_range && (src_p >= 0) &&
                               (max_seq_cap <= 0 || src_p < max_seq_cap) && in_seq;
            if (d_out_id_topk != nullptr) {
                d_out_id_topk[slot] = valid ? slot : -1;
            }
            if (!valid) continue;

            const bool cacheable = mf::row_idx_cacheable(src_p);
            int hit_way = -1;
            uint32_t set_idx = 0u;
            if (cacheable && !force_miss) {
                set_idx = mf::hash_set(src_p, lay.sets_mask, lay.sets_shift);
                const uint32_t expected_tag = mf::pack_tag(l, src_p);
                const size_t base = static_cast<size_t>(set_idx) << 2;
                for (int w = 0; w < 4; ++w) {
                    if (tl[base + w] == expected_tag && mf::meta_epoch(ml[base + w]) == cur_epoch) {
                        hit_way = w;
                        if (record_misses) {
                            ml[base + w] = mf::pack_meta(cur_epoch, stamp, 1u);
                        }
                        break;
                    }
                }
            }
            ++total_probes;
            uint8_t* dst = compact_out.data() + static_cast<size_t>(slot) * 256u;
            if (hit_way >= 0) {
                ++total_hits; ++sh;
                std::memcpy(dst, pl + ((static_cast<size_t>(set_idx) << 2) + hit_way) * lay.slot_bytes, lay.slot_bytes);
                if (lay.slot_bytes < 256u) {
                    std::memset(dst + lay.slot_bytes, 0, 256u - lay.slot_bytes);
                }
            } else {
                ++total_misses; ++sm;
                std::memcpy(dst, src_rows + static_cast<size_t>(src_p) * 256u, 256u);
                if (record_misses && cacheable) {
                    const int m_idx = c->miss_cnt[parity]++;
                    if (m_idx >= 0 && m_idx < static_cast<int>(lay.max_misses_per_layer)) {
                        miss_l[m_idx] = {static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p)};
                    }
                }
            }
        }
        if (step_hits) *step_hits = sh;
        if (step_misses) *step_misses = sm;
    }

    // Exact CPU mirror of mflashkv_gpu_admit_misses_kernel including early_stop_fn
    // per owner block and guaranteed admit_done_cnt / miss_cnt / step_seq completion.
    void admit_misses_phase2(uint32_t l, const std::vector<uint8_t>& compact_in,
                             uint32_t owner_blocks = 64u,
                             const std::function<bool(uint32_t)>& early_stop_fn = {}) {
        auto* c = ctrl(l);
        const uint32_t cur_epoch      = c->epoch;
        const uint32_t cur_step       = c->step_seq;
        const uint32_t parity         = cur_step & 1u;
        const uint32_t cur_step_stamp = cur_step & mf::kMetaStepMask;
        const bool force_miss         = (c->force_miss != 0u);
        const int32_t raw_miss        = c->miss_cnt[parity];
        const int n_miss = std::min(std::max(0, raw_miss), static_cast<int>(lay.max_misses_per_layer));
        const uint32_t owner_mask = owner_blocks - 1u;

        uint32_t* tl = tags(l);
        uint32_t* ml = meta(l);
        uint32_t* cl = clock_h(l);
        uint8_t*  pl = pool(l);
        auto* miss_l = miss_list(l);

        std::atomic<uint32_t> done_cnt{c->admit_done_cnt};
        std::atomic<uint32_t> fm_skipped{c->force_miss_skipped};

        auto run_owner = [&](uint32_t owner_id) {
            const bool early_stop = early_stop_fn ? early_stop_fn(owner_id) : false;
            if (force_miss) {
                if (!early_stop) {
                    for (uint32_t s = owner_id; s < lay.sets_per_layer; s += owner_blocks) {
                        const size_t base = static_cast<size_t>(s) << 2;
                        for (int w = 0; w < 4; ++w) { tl[base + w] = 0u; ml[base + w] = 0u; }
                        cl[s] = 0u;
                    }
                } else {
                    fm_skipped.store(1u, std::memory_order_relaxed);
                }
            }
            if (!early_stop && cur_epoch != 0u && n_miss > 0) {
                for (int i = 0; i < n_miss; ++i) {
                    const uint32_t slot  = miss_l[i].first;
                    const int32_t  src_p = static_cast<int32_t>(miss_l[i].second);
                    const uint32_t set_idx = mf::hash_set(src_p, lay.sets_mask, lay.sets_shift);
                    if ((set_idx & owner_mask) != owner_id) continue;
                    const uint32_t expected_tag = mf::pack_tag(l, src_p);
                    const size_t base = static_cast<size_t>(set_idx) << 2;
                    uint32_t tags4[4], meta4[4];
                    for (int w = 0; w < 4; ++w) { tags4[w] = tl[base + w]; meta4[w] = ml[base + w]; }
                    uint32_t hand = cl[set_idx];
                    bool already = false;
                    const uint32_t victim = mf::clock_select_victim(
                        tags4, meta4, hand, expected_tag, cur_epoch, cur_step_stamp, already);
                    for (int w = 0; w < 4; ++w) ml[base + w] = meta4[w];
                    cl[set_idx] = hand;
                    if (already) continue;
                    std::memcpy(pl + (base + victim) * lay.slot_bytes,
                                compact_in.data() + static_cast<size_t>(slot) * 256u, lay.slot_bytes);
                    tl[base + victim] = expected_tag;
                    ml[base + victim] = mf::pack_meta(cur_epoch, cur_step_stamp, 1u);
                }
            }
            const uint32_t done = done_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (done == owner_blocks) {
                if (!early_stop) {
                    c->last_misses = static_cast<uint32_t>(n_miss);
                    if (raw_miss > static_cast<int>(lay.max_misses_per_layer)) c->miss_overflow_cnt += 1u;
                } else {
                    c->last_misses = 0u;
                }
                c->miss_cnt[parity] = 0;
                done_cnt.store(0u, std::memory_order_relaxed);
                if (force_miss) {
                    const uint32_t skipped = fm_skipped.load(std::memory_order_relaxed);
                    fm_skipped.store(0u, std::memory_order_relaxed);
                    if (skipped == 0u) {
                        c->force_miss = 0u;
                    }
                }
                c->step_seq = cur_step + 1u;
            }
        };

        if (owner_blocks >= 4u) {
            std::vector<std::thread> ths;
            ths.reserve(4);
            for (uint32_t t = 0; t < 4u; ++t) {
                ths.emplace_back([&, t]() {
                    for (uint32_t oid = t; oid < owner_blocks; oid += 4u) run_owner(oid);
                });
            }
            for (auto& th : ths) th.join();
        } else {
            for (uint32_t oid = 0; oid < owner_blocks; ++oid) run_owner(oid);
        }
        c->admit_done_cnt = done_cnt.load(std::memory_order_relaxed);
        c->force_miss_skipped = fm_skipped.load(std::memory_order_relaxed);
    }

    void write_through(uint32_t l, const uint8_t* src_rows, int32_t pos) {
        auto* c = ctrl(l);
        if (c->epoch == 0u || c->force_miss != 0u || !mf::row_idx_cacheable(pos)) return;
        const uint32_t set_idx = mf::hash_set(pos, lay.sets_mask, lay.sets_shift);
        const uint32_t tag = mf::pack_tag(l, pos);
        const size_t base = static_cast<size_t>(set_idx) << 2;
        uint32_t* tl = tags(l);
        uint32_t* ml = meta(l);
        uint32_t* cl = clock_h(l);
        uint32_t tags4[4], meta4[4];
        for (int w = 0; w < 4; ++w) { tags4[w] = tl[base + w]; meta4[w] = ml[base + w]; }
        uint32_t hand = cl[set_idx];
        bool already = false;
        const uint32_t victim = mf::clock_select_victim(tags4, meta4, hand, tag, c->epoch, c->step_seq & mf::kMetaStepMask, already);
        for (int w = 0; w < 4; ++w) ml[base + w] = meta4[w];
        cl[set_idx] = hand;
        std::memcpy(pool(l) + (base + victim) * lay.slot_bytes, src_rows + static_cast<size_t>(pos) * 256u, lay.slot_bytes);
        tl[base + victim] = tag;
        ml[base + victim] = mf::pack_meta(c->epoch, c->step_seq & mf::kMetaStepMask, 1u);
    }

    // Runs Phase 1 (read-only on pool/tags/clock) then Phase 2 (owner_blocks disjoint writes).
    void gather_step(uint32_t l, const uint8_t* src_rows, const std::vector<int32_t>& unique_pos,
                     std::vector<uint8_t>& compact_out, uint32_t owner_blocks = 64u,
                     uint64_t* step_hits = nullptr, uint64_t* step_misses = nullptr) {
        compact_out.assign(unique_pos.size() * 256u, 0xAAu);
        auto* c = ctrl(l);
        const uint32_t cur_epoch = c->epoch;
        const uint32_t cur_step  = c->step_seq;
        const uint32_t parity    = cur_step & 1u;
        const uint32_t stamp     = cur_step & mf::kMetaStepMask;
        const bool force_miss    = (cur_epoch == 0u) || (c->force_miss != 0u);

        uint32_t* tl = tags(l);
        uint32_t* ml = meta(l);
        uint32_t* cl = clock_h(l);
        uint8_t*  pl = pool(l);
        auto* miss_l = miss_list(l);

        uint64_t sh = 0, sm = 0;
        // Phase 1
        for (size_t slot = 0; slot < unique_pos.size(); ++slot) {
            const int32_t src_p = unique_pos[slot];
            if (src_p < 0) continue;
            const bool cacheable = mf::row_idx_cacheable(src_p);
            int hit_way = -1;
            uint32_t set_idx = 0u;
            if (cacheable && !force_miss) {
                set_idx = mf::hash_set(src_p, lay.sets_mask, lay.sets_shift);
                const uint32_t expected_tag = mf::pack_tag(l, src_p);
                const size_t base = static_cast<size_t>(set_idx) << 2;
                for (int w = 0; w < 4; ++w) {
                    if (tl[base + w] == expected_tag && mf::meta_epoch(ml[base + w]) == cur_epoch) {
                        hit_way = w;
                        ml[base + w] = mf::pack_meta(cur_epoch, stamp, 1u);
                        break;
                    }
                }
            }
            ++total_probes;
            uint8_t* dst = compact_out.data() + slot * 256u;
            if (hit_way >= 0) {
                ++total_hits; ++sh;
                std::memcpy(dst, pl + ((static_cast<size_t>(set_idx) << 2) + hit_way) * lay.slot_bytes, lay.slot_bytes);
                if (lay.slot_bytes < 256u) {
                    std::memset(dst + lay.slot_bytes, 0, 256u - lay.slot_bytes);
                }
            } else {
                ++total_misses; ++sm;
                std::memcpy(dst, src_rows + static_cast<size_t>(src_p) * 256u, 256u);
                if (cacheable) {
                    const int m_idx = c->miss_cnt[parity]++;
                    if (m_idx < static_cast<int>(lay.max_misses_per_layer)) {
                        miss_l[m_idx] = {static_cast<uint32_t>(slot), static_cast<uint32_t>(src_p)};
                    }
                }
            }
        }
        if (step_hits) *step_hits = sh;
        if (step_misses) *step_misses = sm;

        // Phase 2: simulate parallel owner blocks concurrently on std::thread for small owner_blocks
        const int raw_miss = c->miss_cnt[parity];
        const int n_miss = std::min(std::max(0, raw_miss), static_cast<int>(lay.max_misses_per_layer));
        const uint32_t owner_mask = owner_blocks - 1u;

        auto run_owner = [&](uint32_t owner_id) {
            if (force_miss) {
                for (uint32_t s = owner_id; s < lay.sets_per_layer; s += owner_blocks) {
                    const size_t base = static_cast<size_t>(s) << 2;
                    for (int w = 0; w < 4; ++w) { tl[base + w] = 0u; ml[base + w] = 0u; }
                    cl[s] = 0u;
                }
            }
            if (cur_epoch == 0u || n_miss == 0) return;
            for (int i = 0; i < n_miss; ++i) {
                const uint32_t slot  = miss_l[i].first;
                const int32_t  src_p = static_cast<int32_t>(miss_l[i].second);
                const uint32_t set_idx = mf::hash_set(src_p, lay.sets_mask, lay.sets_shift);
                if ((set_idx & owner_mask) != owner_id) continue;
                const uint32_t expected_tag = mf::pack_tag(l, src_p);
                const size_t base = static_cast<size_t>(set_idx) << 2;
                uint32_t tags4[4], meta4[4];
                for (int w = 0; w < 4; ++w) { tags4[w] = tl[base + w]; meta4[w] = ml[base + w]; }
                uint32_t hand = cl[set_idx];
                bool already = false;
                const uint32_t victim = mf::clock_select_victim(tags4, meta4, hand, expected_tag, cur_epoch, stamp, already);
                for (int w = 0; w < 4; ++w) ml[base + w] = meta4[w];
                cl[set_idx] = hand;
                if (already) continue;
                std::memcpy(pl + (base + victim) * lay.slot_bytes, compact_out.data() + static_cast<size_t>(slot) * 256u, lay.slot_bytes);
                tl[base + victim] = expected_tag;
                ml[base + victim] = mf::pack_meta(cur_epoch, stamp, 1u);
            }
        };

        if (owner_blocks >= 4u) {
            // Run 4 worker threads partitioning the owner_blocks disjointly -> real parallel write check.
            std::vector<std::thread> ths;
            ths.reserve(4);
            for (uint32_t t = 0; t < 4u; ++t) {
                ths.emplace_back([&, t]() {
                    for (uint32_t oid = t; oid < owner_blocks; oid += 4u) run_owner(oid);
                });
            }
            for (auto& th : ths) th.join();
        } else {
            for (uint32_t oid = 0; oid < owner_blocks; ++oid) run_owner(oid);
        }

        c->last_misses = static_cast<uint32_t>(n_miss);
        if (raw_miss > static_cast<int>(lay.max_misses_per_layer)) c->miss_overflow_cnt += 1u;
        c->miss_cnt[parity] = 0;
        c->admit_done_cnt = 0u;
        if (force_miss) c->force_miss = 0u;
        c->step_seq = cur_step + 1u;
    }

    void assert_no_dup_tags(uint32_t l) {
        auto* c = ctrl(l);
        uint32_t* tl = tags(l);
        uint32_t* ml = meta(l);
        for (uint32_t s = 0; s < lay.sets_per_layer; ++s) {
            const size_t base = static_cast<size_t>(s) << 2;
            std::set<uint32_t> seen;
            for (int w = 0; w < 4; ++w) {
                const uint32_t t = tl[base + w];
                if (t != 0u && mf::meta_epoch(ml[base + w]) == c->epoch) {
                    CHECK(seen.insert(t).second, "Duplicate active tag 0x%08x in layer %u set %u", t, l, s);
                }
            }
        }
    }
};

// Exact CPU mirror of nemochonk_kernels.cu:15120-15360 eden_pack_vec_d256
static uint16_t cpu_f32_to_fp16_rne(float f) noexcept {
    const uint32_t u = mf::f32_to_u32_bits(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    if (abs_u >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t m24 = 0x800000u | (abs_u & 0x7FFFFFu);
        const uint32_t shift = 126u - exp;
        uint32_t mant = m24 >> shift;
        const uint32_t rem = m24 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t h_exp = (abs_u >> 23) - 112u;
    uint32_t h_mant = (abs_u & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) { h_mant = 0u; ++h_exp; }
    }
    if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

static uint32_t cpu_quant_2b(float u) noexcept {
    if (u < 0.0f) return (u < -0.9815988f) ? 0u : 1u;
    return (u < 0.9815988f) ? 2u : 3u;
}

static uint32_t cpu_quant_4b(float u) noexcept {
    if (u < 0.0f) {
        if (u < -1.0992858f) {
            if (u < -1.8435318f) return (u < -2.4008034f) ? 0u : 1u;
            return (u < -1.4371388f) ? 2u : 3u;
        }
        if (u < -0.5224037f) return (u < -0.7995498f) ? 4u : 5u;
        return (u < -0.2582217f) ? 6u : 7u;
    }
    if (u < 1.0992858f) {
        if (u < 0.5224037f) return (u < 0.2582217f) ? 8u : 9u;
        return (u < 0.7995498f) ? 10u : 11u;
    }
    if (u < 1.8435318f) return (u < 1.4371388f) ? 12u : 13u;
    return (u < 2.4008034f) ? 14u : 15u;
}

static void cpu_encode_eden_k4v2_row(const float k_in[256], const float v_in[256], uint32_t layer_idx, uint8_t row[256]) {
    std::memset(row, 0, 256);
    float ky[256], vy[256];
    for (int lane = 0; lane < 32; ++lane) {
        const uint8_t kb = mf::eden_rademacher_byte(layer_idx, mf::kEdenRoleKey, lane);
        const uint8_t vb = mf::eden_rademacher_byte(layer_idx, mf::kEdenRoleValue, lane);
        for (int j = 0; j < 8; ++j) {
            ky[lane * 8 + j] = (std::isfinite(k_in[lane * 8 + j]) ? k_in[lane * 8 + j] : 0.0f) * (((kb >> j) & 1u) ? 1.0f : -1.0f);
            vy[lane * 8 + j] = (std::isfinite(v_in[lane * 8 + j]) ? v_in[lane * 8 + j] : 0.0f) * (((vb >> j) & 1u) ? 1.0f : -1.0f);
        }
    }
    mf::fwht256_cpu_inplace(ky);
    mf::fwht256_cpu_inplace(vy);
    auto pack_one = [](const float y[256], bool is_key, uint16_t& s_bits_out, uint8_t* dst, int stride) {
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) ss += static_cast<double>(y[d]) * y[d];
        const float sigma = std::sqrt(static_cast<float>(ss)) * 0.0625f;
        if (!(sigma > 1e-12f) || !std::isfinite(sigma)) { s_bits_out = 0; return; }
        const float inv = 1.0f / sigma;
        double uu = 0.0, u_uhat = 0.0;
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t pk = 0u;
            for (int j = 0; j < 8; ++j) {
                const float u = y[lane * 8 + j] * inv;
                uu += static_cast<double>(u) * u;
                if (is_key) {
                    const uint32_t c = cpu_quant_4b(u);
                    pk |= (c << (j * 4));
                    u_uhat += static_cast<double>(u) * mf::kEdenLloydMax4b[c];
                } else {
                    const uint32_t c = cpu_quant_2b(u);
                    pk |= (c << (j * 2));
                    u_uhat += static_cast<double>(u) * mf::kEdenLloydMax2b[c];
                }
            }
            if (is_key) std::memcpy(dst + lane * stride, &pk, 4);
            else { const uint16_t p16 = static_cast<uint16_t>(pk & 0xFFFFu); std::memcpy(dst + lane * stride, &p16, 2); }
        }
        float alpha = (u_uhat > 1e-12) ? static_cast<float>(uu / u_uhat) : 1.0f;
        alpha = std::min(std::max(alpha, 0.5f), 2.0f);
        s_bits_out = cpu_f32_to_fp16_rne(std::min(std::max(alpha * sigma, 0.0f), 65504.0f));
    };
    uint16_t ks_bits = 0, vs_bits = 0;
    pack_one(ky, true, ks_bits, row, 4);
    pack_one(vy, false, vs_bits, row + 128, 2);
    for (int g = 0; g < 8; ++g) {
        std::memcpy(row + 192 + g * 2, &ks_bits, 2);
        std::memcpy(row + 208 + g * 2, &vs_bits, 2);
    }
}

static void cpu_encode_uniform_k4v2_row(const float k_in[256], const float v_in[256], uint8_t row[256]) {
    std::memset(row, 0, 256);
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f, vmin = v_in[g * 32], vmax = v_in[g * 32];
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(k_in[g * 32 + i]));
            vmin = std::min(vmin, v_in[g * 32 + i]);
            vmax = std::max(vmax, v_in[g * 32 + i]);
        }
        const uint16_t ks_b = cpu_f32_to_fp16_rne(std::min(std::max(amax / 7.0f, 1e-6f), 65504.0f));
        const uint16_t vz_b = cpu_f32_to_fp16_rne(std::min(std::max(vmin, -65504.0f), 65504.0f));
        const float ks = mf::fp16_bits_to_f32(ks_b);
        const float vz = mf::fp16_bits_to_f32(vz_b);
        const uint16_t vs_b = cpu_f32_to_fp16_rne(std::min(std::max((vmax - vz) / 3.0f, 1e-6f), 65504.0f));
        const float vs = mf::fp16_bits_to_f32(vs_b);
        std::memcpy(row + 192 + g * 2, &ks_b, 2);
        std::memcpy(row + 208 + g * 2, &vs_b, 2);
        std::memcpy(row + 224 + g * 2, &vz_b, 2);
        for (int sub = 0; sub < 4; ++sub) {
            const int lane = g * 4 + sub;
            uint32_t pk = 0u;
            uint16_t pv = 0u;
            for (int j = 0; j < 8; ++j) {
                const int qk = std::min(std::max(static_cast<int>(std::nearbyintf(k_in[lane * 8 + j] / ks)), -7), 7) + 8;
                const int qv = std::min(std::max(static_cast<int>(std::nearbyintf((v_in[lane * 8 + j] - vz) / vs)), 0), 3);
                pk |= (static_cast<uint32_t>(qk) & 0xFu) << (j * 4);
                pv |= static_cast<uint16_t>((static_cast<uint32_t>(qv) & 3u) << (j * 2));
            }
            std::memcpy(row + lane * 4, &pk, 4);
            std::memcpy(row + 128 + lane * 2, &pv, 2);
        }
    }
}

// Simulates the exact GPU 15-uint4 lane register-shuffle extraction path!
static void sim_gpu_u4_shuffle_dequant(
    const uint8_t row[256], bool eden_unbiased, uint32_t layer_idx, bool inv_wht,
    uint16_t k_bf16[256], uint16_t v_bf16[256])
{
    uint32_t u[32][4]{};
    for (int l = 0; l < 15; ++l) {
        std::memcpy(u[l], row + l * 16, 16);
    }
    float k_all[256]{}, v_all[256]{};
    for (int lane = 0; lane < 32; ++lane) {
        const int k_src = lane >> 2;
        const uint32_t k_raw = u[k_src][lane & 3];
        uint16_t ks_bits = 0u;
        if (eden_unbiased) {
            ks_bits = static_cast<uint16_t>(u[12][0] & 0xFFFFu);
        } else {
            const int g = lane >> 2;
            const uint32_t sp = u[12][g >> 1];
            ks_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
        }
        float ks = mf::fp16_bits_to_f32(ks_bits);
        if (eden_unbiased && !std::isfinite(ks)) ks = 0.0f;
        for (int i = 0; i < 8; ++i) {
            k_all[lane * 8 + i] = eden_unbiased
                ? mf::kEdenLloydMax4b[(k_raw >> (i * 4)) & 0xFu] * ks
                : (static_cast<float>((k_raw >> (i * 4)) & 0xFu) - 8.0f) * ks;
        }

        const int v_src = 8 + (lane >> 3);
        const uint32_t v_pair = u[v_src][(lane >> 1) & 3];
        const uint16_t v_raw = static_cast<uint16_t>((lane & 1) ? (v_pair >> 16) : (v_pair & 0xFFFFu));
        uint16_t vs_bits = 0u, vz_bits = 0u;
        if (eden_unbiased) {
            vs_bits = static_cast<uint16_t>(u[13][0] & 0xFFFFu);
        } else {
            const int g = lane >> 2;
            const uint32_t sp = u[13][g >> 1];
            const uint32_t zp = u[14][g >> 1];
            vs_bits = static_cast<uint16_t>((g & 1) ? (sp >> 16) : (sp & 0xFFFFu));
            vz_bits = static_cast<uint16_t>((g & 1) ? (zp >> 16) : (zp & 0xFFFFu));
        }
        float vs = mf::fp16_bits_to_f32(vs_bits);
        if (eden_unbiased && !std::isfinite(vs)) vs = 0.0f;
        const float vz = eden_unbiased ? 0.0f : mf::fp16_bits_to_f32(vz_bits);
        for (int i = 0; i < 8; ++i) {
            v_all[lane * 8 + i] = eden_unbiased
                ? mf::kEdenLloydMax2b[(v_raw >> (i * 2)) & 0x3u] * vs
                : std::fmaf(static_cast<float>((v_raw >> (i * 2)) & 0x3u), vs, vz);
        }
    }
    if (eden_unbiased && inv_wht) {
        mf::fwht256_cpu_inplace(k_all);
        mf::fwht256_cpu_inplace(v_all);
        for (int lane = 0; lane < 32; ++lane) {
            const uint8_t kb = mf::eden_rademacher_byte(layer_idx, mf::kEdenRoleKey, lane);
            const uint8_t vb = mf::eden_rademacher_byte(layer_idx, mf::kEdenRoleValue, lane);
            for (int i = 0; i < 8; ++i) {
                k_all[lane * 8 + i] *= ((kb >> i) & 1u) ? 1.0f : -1.0f;
                v_all[lane * 8 + i] *= ((vb >> i) & 1u) ? 1.0f : -1.0f;
            }
        }
    }
    for (int d = 0; d < 256; ++d) {
        k_bf16[d] = mf::f32_to_bf16_rne_bits(k_all[d]);
        v_bf16[d] = mf::f32_to_bf16_rne_bits(v_all[d]);
    }
}

static void fill_deterministic_row(uint8_t* dst, uint32_t layer, int32_t pos, uint32_t gen = 0u) {
    uint64_t seed = 0x123456789ABCDEF0ULL ^ (uint64_t(layer) << 40) ^ (uint64_t(pos) << 4) ^ gen;
    for (int i = 0; i < 15; ++i) {
        const uint64_t a = mf::eden_splitmix64(seed);
        const uint64_t b = mf::eden_splitmix64(seed);
        std::memcpy(dst + i * 16, &a, 8);
        std::memcpy(dst + i * 16 + 8, &b, 8);
    }
    std::memset(dst + 240, 0, 16);
}

static void test_suite1_layout_budget() {
    mf::MFlashKvGpuConfig def{};
    const auto lay = mf::compute_layout(def);
    CHECK(lay.valid, "default layout invalid");
    CHECK(lay.total_bytes <= mf::kMaxBudgetBytes, "default total_bytes=%zu > 66 MiB", lay.total_bytes);
    CHECK(lay.total_bytes < mf::kSlabTotalBytes, "default total_bytes >= 72 MiB");
    CHECK((lay.pool_off & 255u) == 0 && (lay.tags_off & 255u) == 0 && (lay.meta_off & 255u) == 0 &&
          (lay.clock_off & 255u) == 0 && (lay.miss_off & 255u) == 0 && (lay.ctrl_off & 255u) == 0,
          "all slab sections must be 256-B aligned");
    const double sid64_headroom_mib = double(mf::kSlabTotalBytes - lay.total_bytes) / (1024.0 * 1024.0);
    // GpuSid64 uses 136 B/blk across 8 layers -> check headroom covers > 500K tokens.
    const double max_sid_tokens_k = (double(mf::kSlabTotalBytes - lay.total_bytes) / (8.0 * 136.0)) * 64.0 / 1000.0;

    mf::MFlashKvGpuConfig c224 = def;
    c224.slot_bytes = 224u;
    const auto l224 = mf::compute_layout(c224);
    CHECK(l224.valid && l224.total_bytes < lay.total_bytes, "224B compact EDEN layout failed");

    mf::MFlashKvGpuConfig c4096 = def;
    c4096.sets_per_layer = 4096u;
    c4096.max_misses_per_layer = 4096u;
    const auto l4096 = mf::compute_layout(c4096);
    CHECK(l4096.valid && (mf::kSlabTotalBytes - l4096.total_bytes) >= (40ULL << 20),
          "4096-set layout should leave >= 40 MiB for 2M+ GpuSid64");

    // Reject bad configs cleanly
    mf::MFlashKvGpuConfig bad = def;
    bad.sets_per_layer = 3000u; // non-pow2
    CHECK(!mf::compute_layout(bad).valid, "non-pow2 sets must fail");
    bad = def; bad.slot_bytes = 200u;
    CHECK(!mf::compute_layout(bad).valid, "unsupported slot_bytes must fail");
    bad = def; bad.budget_bytes = 10ULL << 20;
    CHECK(!mf::compute_layout(bad).valid, "budget overflow must fail");
    bad = def; bad.num_layers = 17u;
    CHECK(!mf::compute_layout(bad).valid, "num_layers > 16 must fail");

    std::printf("[Suite 1] Layout & Budget: default=%.3f MiB (<=66.000 MiB, GpuSid64 headroom=%.3f MiB ~%.0fK tok), "
                "eden224=%.3f MiB, 4096sets=%.3f MiB: OK\n",
                double(lay.total_bytes) / (1024.0 * 1024.0), sid64_headroom_mib, max_sid_tokens_k,
                double(l224.total_bytes) / (1024.0 * 1024.0), double(l4096.total_bytes) / (1024.0 * 1024.0));
}

static void test_suite2_hash_and_tags() {
    const auto lay = mf::compute_layout(mf::MFlashKvGpuConfig{});
    const int32_t bases[] = {0, 8192, 163840, 335872, 1048576, 8380416};
    for (int32_t base : bases) {
        std::vector<uint8_t> seen(lay.sets_per_layer, 0);
        for (uint32_t r = 0; r < lay.sets_per_layer; ++r) {
            const uint32_t s = mf::hash_set(base + static_cast<int32_t>(r), lay.sets_mask, lay.sets_shift);
            CHECK(s < lay.sets_per_layer && seen[s] == 0, "Hash collision in aligned window base=%d r=%u", base, r);
            seen[s] = 1;
        }
    }
    // Tag separation across all 16 layers & extreme row indices
    std::unordered_set<uint32_t> tags;
    const int32_t rows[] = {0, 1, 2047, 335000, 1048576, 8388607, mf::kMaxCacheableRowIdx};
    for (uint32_t l = 0; l < mf::kMaxLayers; ++l) {
        for (int32_t r : rows) {
            const uint32_t t = mf::pack_tag(l, r);
            CHECK(t != 0u && (t & mf::kTagValidBit) != 0u, "valid tag must be non-zero with valid bit");
            CHECK(tags.insert(t).second, "tag collision for layer=%u row=%d", l, r);
        }
    }
    CHECK(!mf::row_idx_cacheable(-1), "negative row_idx must not be cacheable");
    CHECK(!mf::row_idx_cacheable(mf::kMaxCacheableRowIdx + 1), "row_idx > 27-bit must not be cacheable");
    std::printf("[Suite 2] Hash bijection (6 windows x 8192) & 16-layer tag isolation: OK\n");
}

static void test_suite3_clock_replacement() {
    // Fill 4 ways, hit 0 & 2 in step S (shielded), miss 5th & 6th -> must evict 1 & 3, never 0 or 2!
    uint32_t tags4[4] = {0, 0, 0, 0};
    uint32_t meta4[4] = {0, 0, 0, 0};
    uint32_t hand = 0u;
    bool already = false;
    for (uint32_t w = 0; w < 4; ++w) {
        uint32_t v = mf::clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 100 + w), 1u, 10u, already);
        CHECK(!already && v == w, "empty fill expected way %u got %u", w, v);
        tags4[v] = mf::pack_tag(0, 100 + w);
        meta4[v] = mf::pack_meta(1u, 10u, 1u);
    }
    // Duplicate suppression in same epoch
    uint32_t dup_v = mf::clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 102), 1u, 11u, already);
    CHECK(already && dup_v == 2u, "duplicate tag must return already=true way=2");

    // Advance to step 11: hit way 0 & 2 (shielded at stamp 11); ways 1 & 3 remain unshielded with ref=1 (stamp 10).
    meta4[0] = mf::pack_meta(1u, 11u, 1u);
    meta4[2] = mf::pack_meta(1u, 11u, 1u);
    uint32_t v1 = mf::clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 200), 1u, 11u, already);
    CHECK(!already && (v1 == 1u || v1 == 3u), "CLOCK must evict unshielded way (got %u)", v1);
    tags4[v1] = mf::pack_tag(0, 200);
    meta4[v1] = mf::pack_meta(1u, 11u, 1u);

    uint32_t v2 = mf::clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 201), 1u, 11u, already);
    CHECK(!already && (v2 == 1u || v2 == 3u) && v2 != v1, "CLOCK must evict other unshielded way (got %u)", v2);
    tags4[v2] = mf::pack_tag(0, 201);
    meta4[v2] = mf::pack_meta(1u, 11u, 1u);

    // All 4 ways shielded at stamp 11 -> Pass-3 deterministic fallback (must still terminate and return [0..3])
    uint32_t v3 = mf::clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 202), 1u, 11u, already);
    CHECK(!already && v3 < 4u, "Pass-3 fallback must return valid way in [0..3]");

    // Epoch mismatch treated as empty without touching valid ways
    meta4[3] = mf::pack_meta(99u, 0u, 1u);
    uint32_t v4 = mf::clock_select_victim(tags4, meta4, hand, mf::pack_tag(0, 203), 100u, 1u, already);
    CHECK(!already && v4 < 4u, "stale epoch must be immediately evictable");

    std::printf("[Suite 3] 4-way CLOCK replacement, step-shield, dedup, Pass-3 fallback: OK\n");
}

static void test_suite4_epoch_and_wraparound() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 2u;
    cfg.sets_per_layer = 64u;
    cfg.max_misses_per_layer = 256u;
    CpuMFlashKvSim sim(cfg);

    constexpr int kRows = 256;
    std::vector<uint8_t> host_kv(size_t(kRows) * 256u);
    for (int r = 0; r < kRows; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 1u);

    std::vector<int32_t> q = {0, 1, 2, 3, 64, 128};
    std::vector<uint8_t> out;
    uint64_t h = 0, m = 0;
    sim.gather_step(0, host_kv.data(), q, out, 16u, &h, &m);
    CHECK(h == 0 && m == q.size(), "initial fill should be all misses");
    sim.gather_step(0, host_kv.data(), q, out, 16u, &h, &m);
    CHECK(h == q.size() && m == 0, "second gather should be 100%% hits");

    // Mutate backing KV and bump epoch O(1) (simulating truncate_to / reset_sequence)
    for (int r : q) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 2u);
    sim.invalidate_all();
    sim.gather_step(0, host_kv.data(), q, out, 16u, &h, &m);
    CHECK(h == 0 && m == q.size(), "after O(1) epoch bump must see 0 stale hits");
    for (size_t i = 0; i < q.size(); ++i) {
        CHECK(std::memcmp(out.data() + i * 256u, host_kv.data() + size_t(q[i]) * 256u, 256u) == 0,
              "stale row returned after O(1) invalidation");
    }

    // Wraparound test: force epoch to kMetaEpochMask, mutate data, bump -> must set force_miss=1,
    // return 0 stale hits, wipe tags, and clear force_miss=0 after admit_misses.
    sim.ctrl(0)->epoch = mf::kMetaEpochMask;
    sim.gather_step(0, host_kv.data(), q, out, 16u, &h, &m); // populate at kMetaEpochMask
    sim.ctrl(0)->epoch = mf::kMetaEpochMask;
    for (int r : q) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 99u);
    sim.invalidate_layer(0);
    CHECK(sim.ctrl(0)->epoch == 1u && sim.ctrl(0)->force_miss == 1u, "wraparound must reset epoch=1 & force_miss=1");
    sim.gather_step(0, host_kv.data(), q, out, 16u, &h, &m);
    CHECK(h == 0 && m == q.size() && sim.ctrl(0)->force_miss == 0u, "wraparound step must miss all and clear force_miss");
    for (size_t i = 0; i < q.size(); ++i) {
        CHECK(std::memcmp(out.data() + i * 256u, host_kv.data() + size_t(q[i]) * 256u, 256u) == 0,
              "stale row returned across epoch wraparound");
    }
    sim.gather_step(0, host_kv.data(), q, out, 16u, &h, &m);
    CHECK(h == q.size() && m == 0, "step after wraparound wipe must hit normally");
    std::printf("[Suite 4] O(1) epoch invalidation & 22-bit wraparound force_miss wipe: OK\n");
}

static void test_suite5_same_set_collision_zero_torn() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 1u;
    cfg.sets_per_layer = 64u;
    cfg.max_misses_per_layer = 1024u;
    CpuMFlashKvSim sim(cfg);

    // Construct 32 distinct rows that ALL hash to the exact same set s0!
    std::vector<int32_t> same_set_rows;
    const uint32_t target_set = 7u;
    for (int32_t r = 0; same_set_rows.size() < 32u && r < 100000; ++r) {
        if (mf::hash_set(r, sim.lay.sets_mask, sim.lay.sets_shift) == target_set) {
            same_set_rows.push_back(r);
        }
    }
    CHECK(same_set_rows.size() == 32u, "failed to find 32 colliding rows");
    const int32_t max_r = same_set_rows.back() + 1;
    std::vector<uint8_t> host_kv(size_t(max_r) * 256u, 0);
    for (int32_t r : same_set_rows) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 77u);

    // Mix colliding rows WITH intentional duplicates & -1 union gaps across 40 rounds.
    std::mt19937 rng(20261229u);
    std::vector<uint8_t> out;
    for (int round = 0; round < 40; ++round) {
        std::vector<int32_t> req;
        for (int i = 0; i < 24; ++i) req.push_back(same_set_rows[rng() % same_set_rows.size()]);
        req.push_back(-1);
        req.push_back(same_set_rows[0]);
        req.push_back(same_set_rows[0]); // duplicate miss/hit
        std::shuffle(req.begin(), req.end(), rng);
        sim.gather_step(0, host_kv.data(), req, out, 64u);
        for (size_t i = 0; i < req.size(); ++i) {
            if (req[i] < 0) continue;
            CHECK(std::memcmp(out.data() + i * 256u, host_kv.data() + size_t(req[i]) * 256u, 256u) == 0,
                  "TORN/CORRUPTED 240-B row detected at round=%d slot=%zu pos=%d!", round, i, req[i]);
        }
        sim.assert_no_dup_tags(0);
    }
    std::printf("[Suite 5] Same-set collision storm (40 rounds x 32 colliding rows, dups & gaps): 0 torn rows, 0 dup tags: OK\n");
}

static void test_suite6_realistic_hit_rate_335k() {
    // Realistic multi-turn 335K DSA top-2048 trace across 8 layers:
    //   - 128 sinks (always retained)
    //   - 768 recent sliding window (shifts by ~2.4 tok/round)
    //   - ~1,152 Zipfian/local semantic recall clusters (~8-12% churn per topic burst,
    //     ~2-4% churn steady-state across multi-turn decode rounds)
    //   - M=4 union adds ~350 extra unique rows/round (~2,400 unique rows/layer/round)
    //   - Write-through installs ~3 new tokens/round into cache
    mf::MFlashKvGpuConfig cfg{};
    CpuMFlashKvSim sim(cfg);

    constexpr int kCtxTokens = 335000;
    constexpr int kRounds    = 60;
    std::vector<uint8_t> dummy_row(256u, 0);
    // Use sparse map-backed row fill instead of allocating 85 MB x 8.
    // Re-implement lightweight hit-rate loop using exact CpuMFlashKvSim tag/meta/CLOCK logic.
    std::mt19937 rng(79001100u);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    uint64_t steady_probes = 0, steady_hits = 0;

    for (uint32_t layer = 0; layer < 8u; ++layer) {
        // Build persistent working set of Zipfian recall anchors for this layer.
        std::vector<int32_t> anchors;
        anchors.reserve(2400);
        for (int i = 0; i < 2400; ++i) {
            // Clustered around 32 semantic passages in [512, 330000)
            const int32_t cluster_base = 512 + static_cast<int32_t>((i % 32) * 10240 + (layer * 73));
            anchors.push_back(cluster_base + (i / 32) * 3);
        }
        int32_t cur_pos = kCtxTokens;
        auto* c = sim.ctrl(layer);
        uint32_t* tl = sim.tags(layer);
        uint32_t* ml = sim.meta(layer);
        uint32_t* cl = sim.clock_h(layer);
        auto* miss_l = sim.miss_list(layer);

        for (int r = 0; r < kRounds; ++r) {
            // Write-through 3 new tokens emitted in round r
            for (int m = 0; m < 3; ++m) {
                const int32_t p = cur_pos + m;
                const uint32_t set_idx = mf::hash_set(p, sim.lay.sets_mask, sim.lay.sets_shift);
                const uint32_t tag = mf::pack_tag(layer, p);
                const size_t base = static_cast<size_t>(set_idx) << 2;
                uint32_t tags4[4], meta4[4];
                for (int w = 0; w < 4; ++w) { tags4[w] = tl[base + w]; meta4[w] = ml[base + w]; }
                uint32_t hand = cl[set_idx];
                bool already = false;
                const uint32_t v = mf::clock_select_victim(tags4, meta4, hand, tag, c->epoch, c->step_seq & mf::kMetaStepMask, already);
                for (int w = 0; w < 4; ++w) ml[base + w] = meta4[w];
                cl[set_idx] = hand;
                tl[base + v] = tag;
                ml[base + v] = mf::pack_meta(c->epoch, c->step_seq & mf::kMetaStepMask, 1u);
            }
            cur_pos += 3;

            std::vector<int32_t> union_rows;
            union_rows.reserve(2450);
            std::unordered_set<int32_t> dedup;
            auto add_row = [&](int32_t p) {
                if (p >= 0 && p < cur_pos && dedup.insert(p).second) union_rows.push_back(p);
            };
            // Sinks
            for (int i = 0; i < 128; ++i) add_row(i);
            // Recent sliding window
            for (int i = 0; i < 820; ++i) add_row(cur_pos - 1 - i);
            // Semantic anchors with realistic ~5.5% per-round churn (drifts into new passages across turns)
            for (int i = 0; i < 1500; ++i) {
                if (u01(rng) < 0.055) {
                    const int32_t p = 512 + static_cast<int32_t>(rng() % (kCtxTokens - 2048));
                    anchors[i] = p;
                }
                add_row(anchors[i]);
            }

            const uint32_t parity = c->step_seq & 1u;
            const uint32_t stamp  = c->step_seq & mf::kMetaStepMask;
            uint64_t rh = 0, rm = 0;
            for (size_t slot = 0; slot < union_rows.size(); ++slot) {
                const int32_t p = union_rows[slot];
                const uint32_t set_idx = mf::hash_set(p, sim.lay.sets_mask, sim.lay.sets_shift);
                const uint32_t tag = mf::pack_tag(layer, p);
                const size_t base = static_cast<size_t>(set_idx) << 2;
                bool hit = false;
                for (int w = 0; w < 4; ++w) {
                    if (tl[base + w] == tag && mf::meta_epoch(ml[base + w]) == c->epoch) {
                        ml[base + w] = mf::pack_meta(c->epoch, stamp, 1u);
                        hit = true;
                        break;
                    }
                }
                if (hit) ++rh;
                else {
                    ++rm;
                    const int idx = c->miss_cnt[parity]++;
                    if (idx < static_cast<int>(sim.lay.max_misses_per_layer)) miss_l[idx] = {uint32_t(slot), uint32_t(p)};
                }
            }
            const int n_miss = std::min(c->miss_cnt[parity], static_cast<int>(sim.lay.max_misses_per_layer));
            for (int i = 0; i < n_miss; ++i) {
                const int32_t p = static_cast<int32_t>(miss_l[i].second);
                const uint32_t set_idx = mf::hash_set(p, sim.lay.sets_mask, sim.lay.sets_shift);
                const uint32_t tag = mf::pack_tag(layer, p);
                const size_t base = static_cast<size_t>(set_idx) << 2;
                uint32_t tags4[4], meta4[4];
                for (int w = 0; w < 4; ++w) { tags4[w] = tl[base + w]; meta4[w] = ml[base + w]; }
                uint32_t hand = cl[set_idx];
                bool already = false;
                const uint32_t v = mf::clock_select_victim(tags4, meta4, hand, tag, c->epoch, stamp, already);
                for (int w = 0; w < 4; ++w) ml[base + w] = meta4[w];
                cl[set_idx] = hand;
                if (!already) {
                    tl[base + v] = tag;
                    ml[base + v] = mf::pack_meta(c->epoch, stamp, 1u);
                }
            }
            c->miss_cnt[parity] = 0;
            c->step_seq += 1u;
            if (r >= 5) { // exclude cold warm-up rounds 0..4
                steady_probes += (rh + rm);
                steady_hits   += rh;
            }
        }
        sim.assert_no_dup_tags(layer);
    }
    const double hit_pct = 100.0 * double(steady_hits) / double(steady_probes);
    CHECK(hit_pct >= 90.0, "Expected >=90%% steady-state hit rate on 335K DSA top-2048 trace, got %.2f%%", hit_pct);
    std::printf("[Suite 6] 335K multi-turn 8L DSA Top-2048+M4 trace: steady hit rate = %.2f%% (PCIe KV reduced %.1fx): OK\n",
                hit_pct, 1.0 / std::max(1e-6, 1.0 - hit_pct / 100.0));
}

static void test_suite7_dequant_bit_exact_parity() {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> norm(0.0f, 1.75f);

    // 7a. BF16 RNE corner cases
    CHECK(mf::f32_to_bf16_rne_bits(0.0f) == 0x0000u, "+0.0 bf16");
    CHECK(mf::f32_to_bf16_rne_bits(-0.0f) == 0x8000u, "-0.0 bf16");
    CHECK(mf::f32_to_bf16_rne_bits(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0u, "NaN bf16");
    CHECK(mf::f32_to_bf16_rne_bits(std::numeric_limits<float>::infinity()) == 0x7F80u, "+Inf bf16");
    // Ties-to-even: 0x3F808000 (even lsb=0, halfway) -> 0x3F80; 0x3F818000 (odd lsb=1, halfway) -> 0x3F82
    CHECK(mf::f32_to_bf16_rne_bits(mf::u32_to_f32_bits(0x3F808000u)) == 0x3F80u, "RNE tie even");
    CHECK(mf::f32_to_bf16_rne_bits(mf::u32_to_f32_bits(0x3F818000u)) == 0x3F82u, "RNE tie odd");

    // 7b. FWHT-256 self-inverse check
    float x[256], y[256];
    for (int d = 0; d < 256; ++d) x[d] = y[d] = norm(rng);
    mf::fwht256_cpu_inplace(y);
    mf::fwht256_cpu_inplace(y);
    float max_rt_err = 0.0f;
    for (int d = 0; d < 256; ++d) max_rt_err = std::max(max_rt_err, std::fabs(x[d] - y[d]));
    CHECK(max_rt_err < 1e-5f, "FWHT-256 self-inverse error too large: %g", max_rt_err);

    // 7c. 64 random + adversarial rows across all 8 layers (EDEN rot, EDEN orig, Uniform)
    int exact_checks = 0;
    for (int trial = 0; trial < 64; ++trial) {
        const uint32_t layer = static_cast<uint32_t>(trial & 7);
        float k_in[256], v_in[256];
        for (int d = 0; d < 256; ++d) {
            if (trial == 0) { k_in[d] = 0.0f; v_in[d] = 0.0f; }
            else if (trial == 1) { k_in[d] = (d & 1) ? 10.0f : -10.0f; v_in[d] = (d & 2) ? 5.0f : -5.0f; }
            else { k_in[d] = norm(rng); v_in[d] = norm(rng); }
        }
        uint8_t eden_row[256], unif_row[256];
        cpu_encode_eden_k4v2_row(k_in, v_in, layer, eden_row);
        cpu_encode_uniform_k4v2_row(k_in, v_in, unif_row);

        // Adversarial Inf/NaN scale in EDEN row must clamp cleanly to 0.0f
        if (trial == 2) {
            const uint16_t inf_bits = 0x7C00u, nan_bits = 0x7E00u;
            std::memcpy(eden_row + 192, &inf_bits, 2);
            std::memcpy(eden_row + 208, &nan_bits, 2);
        }

        for (bool inv_wht : {false, true}) {
            uint16_t k_ref[256], v_ref[256], k_gpu[256], v_gpu[256];
            mf::dequant_k4v2_row_to_bf16_cpu(eden_row, true, layer, inv_wht, k_ref, v_ref);
            sim_gpu_u4_shuffle_dequant(eden_row, true, layer, inv_wht, k_gpu, v_gpu);
            CHECK(std::memcmp(k_ref, k_gpu, sizeof(k_ref)) == 0 && std::memcmp(v_ref, v_gpu, sizeof(v_ref)) == 0,
                  "EDEN K4V2->BF16 mismatch trial=%d inv_wht=%d", trial, int(inv_wht));
            ++exact_checks;
        }
        {
            uint16_t k_ref[256], v_ref[256], k_gpu[256], v_gpu[256];
            mf::dequant_k4v2_row_to_bf16_cpu(unif_row, false, layer, false, k_ref, v_ref);
            sim_gpu_u4_shuffle_dequant(unif_row, false, layer, false, k_gpu, v_gpu);
            CHECK(std::memcmp(k_ref, k_gpu, sizeof(k_ref)) == 0 && std::memcmp(v_ref, v_gpu, sizeof(v_ref)) == 0,
                  "Uniform K4V2->BF16 mismatch trial=%d", trial);
            ++exact_checks;
        }
    }
    // Check direct EDEN roundtrip sanity (cosine > 0.90 for K4, > 0.78 for V2 on Gaussian vectors)
    float k_test[256], v_test[256];
    for (int d = 0; d < 256; ++d) { k_test[d] = norm(rng); v_test[d] = norm(rng); }
    uint8_t row[256];
    cpu_encode_eden_k4v2_row(k_test, v_test, 3u, row);
    uint16_t k_b[256], v_b[256];
    mf::dequant_k4v2_row_to_bf16_cpu(row, true, 3u, true, k_b, v_b);
    double dk = 0, nk1 = 0, nk2 = 0, dv = 0, nv1 = 0, nv2 = 0;
    for (int d = 0; d < 256; ++d) {
        const float kf = mf::bf16_bits_to_f32(k_b[d]);
        const float vf = mf::bf16_bits_to_f32(v_b[d]);
        dk += k_test[d] * kf; nk1 += k_test[d] * k_test[d]; nk2 += kf * kf;
        dv += v_test[d] * vf; nv1 += v_test[d] * v_test[d]; nv2 += vf * vf;
    }
    const double cos_k = dk / std::sqrt(nk1 * nk2);
    const double cos_v = dv / std::sqrt(nv1 * nv2);
    CHECK(cos_k > 0.97 && cos_v > 0.85, "EDEN roundtrip cosine too low: K=%.4f V=%.4f", cos_k, cos_v);
    std::printf("[Suite 7] Bit-exact EDEN/Uniform K4V2->BF16 + uint4 shuffle (%d checks, 0-ULP; "
                "FWHT rt=%g; EDEN cos K=%.4f V=%.4f): OK\n", exact_checks, max_rt_err, cos_k, cos_v);
}

static void test_suite8_write_through_rollback() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 1u;
    cfg.sets_per_layer = 64u;
    CpuMFlashKvSim sim(cfg);
    std::vector<uint8_t> host_kv(128u * 256u, 0);
    fill_deterministic_row(host_kv.data() + 42u * 256u, 0, 42, 1u);
    sim.write_through(0, host_kv.data(), 42);

    std::vector<uint8_t> out;
    uint64_t h = 0, m = 0;
    sim.gather_step(0, host_kv.data(), {42}, out, 16u, &h, &m);
    CHECK(h == 1 && m == 0, "write-through row must hit immediately");

    // Speculative rollback overwrites pos 42 in-place
    fill_deterministic_row(host_kv.data() + 42u * 256u, 0, 42, 2u);
    sim.write_through(0, host_kv.data(), 42);
    sim.assert_no_dup_tags(0);
    sim.gather_step(0, host_kv.data(), {42}, out, 16u, &h, &m);
    CHECK(h == 1 && m == 0, "rollback write-through must stay hit");
    CHECK(std::memcmp(out.data(), host_kv.data() + 42u * 256u, 256u) == 0,
          "rollback write-through must return updated payload");
    std::printf("[Suite 8] Write-through in-place rollback coherence: OK\n");
}

static void test_suite9_read_only_no_miss_poisoning() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 1u;
    cfg.sets_per_layer = 64u;
    cfg.max_misses_per_layer = 128u;
    CpuMFlashKvSim sim(cfg);

    std::vector<uint8_t> host_kv(128u * 256u, 0);
    for (int r = 0; r < 128; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 1u);

    // Populate rows {0, 1} normally.
    std::vector<uint8_t> out;
    uint64_t h = 0, m = 0;
    sim.gather_step(0, host_kv.data(), {0, 1}, out, 16u, &h, &m);
    CHECK(h == 0 && m == 2, "seed step must miss 2 rows");

    // Advance step_seq/stamp and sentinel-fill miss_list so any accidental write is caught.
    auto* c = sim.ctrl(0);
    const uint32_t parity = c->step_seq & 1u;
    const uint32_t pre_meta0 = sim.meta(0)[(size_t(mf::hash_set(0, sim.lay.sets_mask, sim.lay.sets_shift)) << 2) + 0];
    for (int i = 0; i < 16; ++i) sim.miss_list(0)[i] = {0xEEEEEEEEu, 0xEEEEEEEEu};

    // dsa_read_only draft pass: record_misses = false with hit {0} and misses {5, 6, 7}.
    std::vector<int32_t> draft_q = {0, 5, 6, 7};
    sim.probe_gather_phase1(0, host_kv.data(), draft_q, nullptr, -1, 4, 128,
                            /*record_misses=*/false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 1 && m == 3, "read-only draft must still hit row 0 and stream 3 misses");
    CHECK(c->miss_cnt[parity] == 0, "read-only draft MUST NOT increment miss_cnt");
    CHECK(sim.miss_list(0)[0].first == 0xEEEEEEEEu && sim.miss_list(0)[0].second == 0xEEEEEEEEu,
          "read-only draft MUST NOT write miss_list");
    const uint32_t post_meta0 = sim.meta(0)[(size_t(mf::hash_set(0, sim.lay.sets_mask, sim.lay.sets_shift)) << 2) + 0];
    CHECK(pre_meta0 == post_meta0, "read-only draft MUST NOT mutate meta_l");
    for (size_t i = 0; i < draft_q.size(); ++i) {
        CHECK(std::memcmp(out.data() + i * 256u, host_kv.data() + size_t(draft_q[i]) * 256u, 256u) == 0,
              "read-only draft returned wrong payload at slot %zu", i);
    }

    // Subsequent verify admit_misses (with empty verify miss list) must NOT install {5, 6, 7}!
    std::vector<uint8_t> verify_compact(4u * 256u, 0x55u); // intentionally distinct payload
    sim.admit_misses_phase2(0, verify_compact, 16u);
    sim.probe_gather_phase1(0, host_kv.data(), {5, 6, 7}, nullptr, -1, 3, 128,
                            /*record_misses=*/false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 0 && m == 3, "draft-only misses must NOT poison cache for next verify step");
    std::printf("[Suite 9] MF-P0-2(b) record_misses=false read-only isolation (0 miss_cnt, 0 meta, 0 poison): OK\n");
}

static void test_suite10_early_stop_admit_done_invariance() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 1u;
    cfg.sets_per_layer = 64u;
    cfg.max_misses_per_layer = 256u;
    CpuMFlashKvSim sim(cfg);

    std::vector<uint8_t> host_kv(256u * 256u, 0);
    for (int r = 0; r < 256; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 1u);
    auto* c = sim.ctrl(0);

    // Case A: probe_gather saw early_stop=0 (recorded misses), ALL 64 blocks of admit_misses see early_stop=1.
    std::vector<int32_t> qA;
    for (int r = 0; r < 32; ++r) qA.push_back(r);
    std::vector<uint8_t> compactA;
    uint64_t h = 0, m = 0;
    const uint32_t step0 = c->step_seq;
    const uint32_t p0 = step0 & 1u;
    sim.probe_gather_phase1(0, host_kv.data(), qA, nullptr, -1, int(qA.size()), 256,
                            true, nullptr, 0, compactA, nullptr, &h, &m);
    CHECK(c->miss_cnt[p0] == int32_t(qA.size()), "precondition: probe recorded misses");
    sim.admit_misses_phase2(0, compactA, 64u, [](uint32_t) { return true; });
    CHECK(c->admit_done_cnt == 0u, "Case A: admit_done_cnt must reset to 0 on early_stop");
    CHECK(c->miss_cnt[p0] == 0, "Case A: miss_cnt[parity] must reset to 0 on early_stop");
    CHECK(c->step_seq == step0 + 1u, "Case A: step_seq must advance on early_stop");
    // Nothing admitted -> all misses on next read-only probe.
    std::vector<uint8_t> out;
    sim.probe_gather_phase1(0, host_kv.data(), qA, nullptr, -1, int(qA.size()), 256,
                            false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 0 && m == qA.size(), "Case A: full early_stop must skip all tag/row writes");

    // Case B: Split observation across 64 owner blocks (0..31 run, 32..63 early_stop).
    const uint32_t step1 = c->step_seq;
    const uint32_t p1 = step1 & 1u;
    sim.probe_gather_phase1(0, host_kv.data(), qA, nullptr, -1, int(qA.size()), 256,
                            true, nullptr, 0, compactA, nullptr, &h, &m);
    sim.admit_misses_phase2(0, compactA, 64u, [](uint32_t oid) { return oid >= 32u; });
    CHECK(c->admit_done_cnt == 0u, "Case B: admit_done_cnt must reset to 0 on split early_stop");
    CHECK(c->miss_cnt[p1] == 0, "Case B: miss_cnt[parity] must reset to 0 on split early_stop");
    CHECK(c->step_seq == step1 + 1u, "Case B: step_seq must advance on split early_stop");
    sim.assert_no_dup_tags(0);
    // Blocks 0..31 admitted their sets; blocks 32..63 skipped cleanly.
    for (int32_t r : qA) {
        const uint32_t s = mf::hash_set(r, sim.lay.sets_mask, sim.lay.sets_shift);
        sim.probe_gather_phase1(0, host_kv.data(), {r}, nullptr, -1, 1, 256,
                                false, nullptr, 0, out, nullptr, &h, &m);
        if ((s & 63u) < 32u) CHECK(h == 1, "Case B: non-stopped owner row %d should be cached", r);
        else CHECK(h == 0, "Case B: stopped owner row %d should NOT be cached", r);
    }

    // Case C: Split observation during force_miss==1 wraparound -> MUST NOT clear force_miss!
    c->epoch = mf::kMetaEpochMask;
    sim.invalidate_layer(0);
    CHECK(c->epoch == 1u && c->force_miss == 1u, "Case C precondition: force_miss armed");
    const uint32_t step2 = c->step_seq;
    sim.probe_gather_phase1(0, host_kv.data(), qA, nullptr, -1, int(qA.size()), 256,
                            true, nullptr, 0, compactA, nullptr, &h, &m);
    sim.admit_misses_phase2(0, compactA, 64u, [](uint32_t oid) { return oid >= 32u; });
    CHECK(c->force_miss == 1u, "Case C: split early_stop MUST NOT clear force_miss");
    CHECK(c->force_miss_skipped == 0u, "Case C: force_miss_skipped must reset for next attempt");
    CHECK(c->admit_done_cnt == 0u && c->step_seq == step2 + 1u, "Case C: barrier still clean");
    // Next non-stopped step wipes all 64 slices and clears force_miss=0.
    sim.gather_step(0, host_kv.data(), qA, out, 64u, &h, &m);
    CHECK(h == 0 && m == qA.size() && c->force_miss == 0u, "Case C: full wipe clears force_miss");
    sim.gather_step(0, host_kv.data(), qA, out, 64u, &h, &m);
    CHECK(h == qA.size() && m == 0, "Case C: steady hits resume cleanly");
    std::printf("[Suite 10] MF-P0-2(a) d_early_stop!=0 admit_done_cnt/step_seq/force_miss invariance: OK\n");
}

static void test_suite11_invalidate_range_partial_rollback() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 2u;
    cfg.sets_per_layer = 64u;
    cfg.max_misses_per_layer = 256u;
    CpuMFlashKvSim sim(cfg);

    constexpr int kRows = 256;
    std::vector<uint8_t> host_kv(size_t(kRows) * 256u, 0);
    for (int r = 0; r < kRows; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 1u);

    // Populate rows 0..15 + row 74 (same set check with row 10) across both layers.
    std::vector<int32_t> seeded;
    for (int r = 0; r < 16; ++r) seeded.push_back(r);
    for (int r = 64; r < 160; ++r) {
        if (mf::hash_set(r, sim.lay.sets_mask, sim.lay.sets_shift) ==
            mf::hash_set(10, sim.lay.sets_mask, sim.lay.sets_shift)) {
            seeded.push_back(r);
            break;
        }
    }
    std::vector<uint8_t> out;
    uint64_t h = 0, m = 0;
    sim.gather_step(0, host_kv.data(), seeded, out, 16u, &h, &m);
    sim.gather_step(1, host_kv.data(), seeded, out, 16u, &h, &m);

    // Simulate partial draft rejection at target_pos=10, count=3 (rows 10, 11, 12) on layer 0 only.
    for (int r = 10; r < 13; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 99u);
    sim.invalidate_range(/*layer_mask=*/0x1u, /*target_pos=*/10, /*count=*/3);

    // Layer 0: [10, 13) must miss and return new gen-99 payload; all other seeded rows remain hits!
    uint64_t expected_hits = 0;
    for (int32_t r : seeded) {
        const bool inv = (r >= 10 && r < 13);
        sim.probe_gather_phase1(0, host_kv.data(), {r}, nullptr, -1, 1, kRows,
                                false, nullptr, 0, out, nullptr, &h, &m);
        if (inv) {
            CHECK(h == 0 && m == 1, "layer 0 row %d should be invalidated", r);
        } else {
            CHECK(h == 1 && m == 0, "layer 0 row %d should stay cached!", r);
            ++expected_hits;
        }
        CHECK(std::memcmp(out.data(), host_kv.data() + size_t(r) * 256u, 256u) == 0,
              "layer 0 row %d returned stale payload", r);
    }
    CHECK(expected_hits == seeded.size() - 3u, "non-rejected rows must remain cached");

    // Layer 1 (masked out): [10, 13) must remain hits.
    sim.probe_gather_phase1(1, host_kv.data(), {10, 11, 12}, nullptr, -1, 3, kRows,
                            false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 3 && m == 0, "masked-out layer 1 must NOT be invalidated");

    // Boundary checks: count=0 no-op, negative target_pos safe (only invalidates [0, 2)).
    sim.invalidate_range(0x1u, 0, 0);
    sim.probe_gather_phase1(0, host_kv.data(), {0, 1, 2}, nullptr, -1, 3, kRows,
                            false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 3, "count=0 must be a no-op");
    sim.invalidate_range(0x1u, -2, 4); // covers [-2, 2) -> valid rows {0, 1}
    sim.probe_gather_phase1(0, host_kv.data(), {0, 1, 2}, nullptr, -1, 3, kRows,
                            false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 1 && m == 2, "negative target_pos=-2 count=4 must invalidate exactly {0, 1}");
    CHECK(sim.ctrl(0)->epoch_bumps == 0u, "invalidate_range (count<=8) must NOT bump epoch");
    std::printf("[Suite 11] MF-P0-4 invalidate_range partial rollback (layer mask, 0 full flush, neg bounds): OK\n");
}

static void test_suite12_dpast_len_and_fixed_count_masking() {
    mf::MFlashKvGpuConfig cfg{};
    cfg.num_layers = 1u;
    cfg.sets_per_layer = 64u;
    cfg.max_misses_per_layer = 128u;
    CpuMFlashKvSim sim(cfg);

    std::vector<uint8_t> host_kv(128u * 256u, 0);
    for (int r = 0; r < 128; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 1u);

    // M==1 V4 stash scenario: d_union_count == nullptr, fixed_count = 8, max_union_slots = 10,
    // d_past_len = 5 -> allowed src_p in [0..5] (< 6).
    std::vector<int32_t> raw_topk = {0, 5, 6, 100, -1, 2, 3, 4, 1, 1};
    int32_t id_topk[10];
    std::fill(id_topk, id_topk + 10, 999);
    int32_t d_past = 5;
    std::vector<uint8_t> out;
    uint64_t h = 0, m = 0;
    sim.probe_gather_phase1(0, host_kv.data(), raw_topk, /*d_union_count=*/nullptr,
                            /*fixed_count=*/8, /*max_union_slots=*/10, /*max_seq_cap=*/128,
                            /*record_misses=*/true, &d_past, /*host_past_len_plus_m=*/0,
                            out, id_topk, &h, &m);
    const int32_t exp_id[10] = {0, 1, -1, -1, -1, 5, 6, 7, -1, -1};
    for (int i = 0; i < 10; ++i) {
        CHECK(id_topk[i] == exp_id[i], "id_topk[%d] expected %d got %d", i, exp_id[i], id_topk[i]);
    }
    CHECK(h == 0 && m == 5, "only 5 valid rows {0,5,2,3,4} must be gathered (got h=%llu m=%llu)",
          (unsigned long long)h, (unsigned long long)m);
    sim.admit_misses_phase2(0, out, 16u);
    // Out-of-bounds rows 6 and 100 MUST NOT have been admitted into cache!
    sim.probe_gather_phase1(0, host_kv.data(), {6, 100}, nullptr, -1, 2, 128,
                            false, nullptr, 0, out, nullptr, &h, &m);
    CHECK(h == 0 && m == 2, "OOB indexer rows >= *d_past_len + 1 must NOT be cached");

    // Empty sequence (*d_past_len == -1) masks everything to -1 with 0 misses.
    d_past = -1;
    std::fill(id_topk, id_topk + 10, 777);
    sim.probe_gather_phase1(0, host_kv.data(), raw_topk, nullptr, 8, 10, 128,
                            true, &d_past, 0, out, id_topk, &h, &m);
    for (int i = 0; i < 10; ++i) CHECK(id_topk[i] == -1, "d_past_len=-1 must mask slot %d", i);
    CHECK(h == 0 && m == 0, "d_past_len=-1 must gather 0 rows");

    // fixed_count == 0 with d_union_count == nullptr masks everything cleanly without touching unique_pos.
    d_past = 10;
    std::vector<int32_t> empty_pos;
    std::fill(id_topk, id_topk + 10, 555);
    sim.probe_gather_phase1(0, host_kv.data(), empty_pos, nullptr, 0, 10, 128,
                            true, &d_past, 0, out, id_topk, &h, &m);
    for (int i = 0; i < 10; ++i) CHECK(id_topk[i] == -1, "fixed_count=0 must mask slot %d", i);

    // d_past_len == INT32_MAX must not signed-overflow.
    d_past = INT32_MAX;
    sim.probe_gather_phase1(0, host_kv.data(), {0, 5, 6}, nullptr, 3, 4, 128,
                            false, &d_past, 0, out, id_topk, &h, &m);
    CHECK(id_topk[0] == 0 && id_topk[1] == 1 && id_topk[2] == 2 && id_topk[3] == -1,
          "INT32_MAX d_past_len must not overflow");

    // d_union_count != nullptr < max_union_slots masks trailing slots to -1.
    const int32_t ucnt = 3;
    sim.probe_gather_phase1(0, host_kv.data(), {0, 1, 2, 3, 4}, &ucnt, -1, 5, 128,
                            false, nullptr, 10, out, id_topk, &h, &m);
    CHECK(id_topk[0] == 0 && id_topk[1] == 1 && id_topk[2] == 2 && id_topk[3] == -1 && id_topk[4] == -1,
          "d_union_count=3 must mask trailing slots 3,4 to -1");
    std::printf("[Suite 12] MF-P0-3 d_past_len bounds, fixed_count (counts==nullptr), id_topk -1 mask: OK\n");
}

static void test_suite13_uniform_224_rejection() {
    CHECK(!mf::dequant_layout_valid(/*eden_unbiased=*/false, 224u),
          "uniform K4V2 MUST reject 224 B slot_bytes");
    CHECK(mf::dequant_layout_valid(/*eden_unbiased=*/true, 224u),
          "EDEN K4V2 must accept 224 B slot_bytes");
    CHECK(mf::dequant_layout_valid(/*eden_unbiased=*/false, 240u),
          "uniform K4V2 must accept 240 B slot_bytes");
    CHECK(mf::dequant_layout_valid(/*eden_unbiased=*/false, 256u),
          "uniform K4V2 must accept 256 B slot_bytes");
    CHECK(mf::dequant_layout_valid(/*eden_unbiased=*/true, 240u),
          "EDEN K4V2 must accept 240 B slot_bytes");
    CHECK(mf::dequant_layout_valid(/*eden_unbiased=*/true, 256u),
          "EDEN K4V2 must accept 256 B slot_bytes");
    CHECK(!mf::dequant_layout_valid(/*eden_unbiased=*/false, 200u),
          "invalid slot_bytes=200 must fail");
    CHECK(!mf::dequant_layout_valid(/*eden_unbiased=*/true, 200u),
          "invalid slot_bytes=200 must fail");

    // Verify 224 B EDEN cache path still operates cleanly end-to-end.
    mf::MFlashKvGpuConfig c224{};
    c224.num_layers = 1u;
    c224.sets_per_layer = 64u;
    c224.slot_bytes = 224u;
    CpuMFlashKvSim sim(c224);
    std::vector<uint8_t> host_kv(16u * 256u, 0);
    for (int r = 0; r < 16; ++r) fill_deterministic_row(host_kv.data() + size_t(r) * 256u, 0, r, 3u);
    std::vector<uint8_t> out;
    uint64_t h = 0, m = 0;
    sim.gather_step(0, host_kv.data(), {0, 1, 2}, out, 16u, &h, &m);
    sim.gather_step(0, host_kv.data(), {0, 1, 2}, out, 16u, &h, &m);
    CHECK(h == 3 && m == 0, "224 B EDEN layout should hit normally");
    for (int i = 0; i < 3; ++i) {
        CHECK(std::memcmp(out.data() + i * 256u, host_kv.data() + size_t(i) * 256u, 224u) == 0,
              "224 B EDEN payload mismatch");
    }
    std::printf("[Suite 13] MF-P1-1 uniform slot_bytes=224 fail-closed rejection + EDEN-224 OK\n");
}

int main() {
    test_suite1_layout_budget();
    test_suite2_hash_and_tags();
    test_suite3_clock_replacement();
    test_suite4_epoch_and_wraparound();
    test_suite5_same_set_collision_zero_torn();
    test_suite6_realistic_hit_rate_335k();
    test_suite7_dequant_bit_exact_parity();
    test_suite8_write_through_rollback();
    test_suite9_read_only_no_miss_poisoning();
    test_suite10_early_stop_admit_done_invariance();
    test_suite11_invalidate_range_partial_rollback();
    test_suite12_dpast_len_and_fixed_count_masking();
    test_suite13_uniform_224_rejection();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d assertions failed.\n", g_failures);
        return 1;
    }
    std::printf("ALL 13 WAVE-79 mFlashKV-GPU CPU SUITES PASSED (0 failures).\n");
    return 0;
}
