#pragma once

// Wave-138-C: per-field capture churn diff-histogram for b4_spill_graph verify
// keys, plus fail-closed safe packet-driven key collapse helpers.
//
// Pure C++20 header (no HIP/CUDA runtime dependency). All counters are fixed-size
// atomics; the unique-value trackers use fixed-capacity linear-probing tables
// guarded by a spinlock (capture-miss path only, single engine stream).
//
// Namespace rule: everything lives in hf::nemochonk::w138c (never top-level
// nemochonk::*).

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hf::nemochonk::w138c {

inline constexpr int kW138CChurnUniqueCap = 128; // power of 2, fixed size

// Fixed-capacity unique-value tracker for u64 values. Not thread-safe by itself;
// callers must hold the owning spinlock when recording misses (capture path is
// single-stream in practice, but we keep the API explicit).
struct UniqueU64Set {
    std::array<uint64_t, kW138CChurnUniqueCap> slots{};
    std::array<uint8_t, kW138CChurnUniqueCap> used{}; // 0 empty, 1 used
    uint32_t count = 0;
    bool saturated = false;

    static constexpr uint32_t mask() noexcept { return kW138CChurnUniqueCap - 1u; }
    static constexpr uint64_t hash(uint64_t v) noexcept {
        // SplitMix64 mixer for good distribution of small integers / bit patterns.
        v ^= v >> 30;
        v *= 0xbf58476d1ce4e5b9ULL;
        v ^= v >> 27;
        v *= 0x94d049bb133111ebULL;
        v ^= v >> 31;
        return v;
    }

    void reset() noexcept {
        slots.fill(0);
        used.fill(0);
        count = 0;
        saturated = false;
    }

    // Returns true if v was newly inserted.
    bool insert(uint64_t v) noexcept {
        if (saturated) {
            // Still probe to see if it's already known; don't insert new ones.
            uint32_t idx = static_cast<uint32_t>(hash(v)) & mask();
            for (int i = 0; i < kW138CChurnUniqueCap; ++i) {
                const uint32_t p = (idx + static_cast<uint32_t>(i)) & mask();
                if (!used[p]) return false;
                if (slots[p] == v) return false;
            }
            return false;
        }
        uint32_t idx = static_cast<uint32_t>(hash(v)) & mask();
        for (int i = 0; i < kW138CChurnUniqueCap; ++i) {
            const uint32_t p = (idx + static_cast<uint32_t>(i)) & mask();
            if (!used[p]) {
                used[p] = 1;
                slots[p] = v;
                ++count;
                return true;
            }
            if (slots[p] == v) return false;
        }
        saturated = true;
        return false;
    }

    [[nodiscard]] bool contains(uint64_t v) const noexcept {
        uint32_t idx = static_cast<uint32_t>(hash(v)) & mask();
        for (int i = 0; i < kW138CChurnUniqueCap; ++i) {
            const uint32_t p = (idx + static_cast<uint32_t>(i)) & mask();
            if (!used[p]) return false;
            if (slots[p] == v) return true;
        }
        return false;
    }
};

struct FieldChurn {
    std::atomic<uint64_t> diff{0};    // times this field differed vs previous miss key
    std::atomic<uint64_t> unique{0};  // distinct values seen on miss captures
};

// Snapshot of the key fields we track. Pure data, no engine types.
struct B4GraphKeyChurnSnapshot {
    int      M = 0;
    uint32_t slot_dk_packed = 0;
    uint64_t sample_hash = 0;
    uint64_t slot_perm_key = 0;
    int      active_len_bucket = 0;
    uint32_t active_slot_mask = 0;
    uint32_t b4_hard_mask = 0;
    uint32_t router_root_row_mask = 0;
    bool     lora_active = false;
    int      lora_variant = 0;
    uint64_t adapter_hash = 0;
    uint32_t graph_gen = 0;
    bool     vram_idx_pool = false;
    int32_t  banned_tok = -1;
    int32_t  banned_tok2 = -1;
    bool     pkt_row_bans = false;
    uint64_t other_hash = 0;
};

struct B4GraphKeyChurnStats {
    std::atomic<uint64_t> total_miss_captures{0};
    FieldChurn M;
    FieldChurn slot_dk_packed;
    FieldChurn sample;
    FieldChurn slot_perm_key;
    FieldChurn active_len_bucket;
    FieldChurn active_slot_mask;
    FieldChurn b4_hard_mask;
    FieldChurn router_root_row_mask;
    FieldChurn lora_active;
    FieldChurn lora_variant;
    FieldChurn adapter_hash;
    FieldChurn graph_gen;
    FieldChurn vram_idx_pool;
    FieldChurn bans;
    FieldChurn other;

    // Last-seen snapshot (guarded by lock_). Only updated on miss captures.
    std::atomic_flag lock_ = ATOMIC_FLAG_INIT;
    bool has_last_ = false;
    B4GraphKeyChurnSnapshot last_{};

    // Fixed-size unique trackers (guarded by lock_).
    UniqueU64Set uniq_M{};
    UniqueU64Set uniq_slot_dk_packed{};
    UniqueU64Set uniq_sample{};
    UniqueU64Set uniq_slot_perm_key{};
    UniqueU64Set uniq_active_len_bucket{};
    UniqueU64Set uniq_active_slot_mask{};
    UniqueU64Set uniq_b4_hard_mask{};
    UniqueU64Set uniq_router_root_row_mask{};
    UniqueU64Set uniq_lora_active{};
    UniqueU64Set uniq_lora_variant{};
    UniqueU64Set uniq_adapter_hash{};
    UniqueU64Set uniq_graph_gen{};
    UniqueU64Set uniq_vram_idx_pool{};
    UniqueU64Set uniq_bans{};
    UniqueU64Set uniq_other{};

    void lock() noexcept {
        while (lock_.test_and_set(std::memory_order_acquire)) {
            // spin
        }
    }
    void unlock() noexcept { lock_.clear(std::memory_order_release); }

    static uint64_t bans_hash(int32_t a, int32_t b, bool pkt_row_bans) noexcept {
        // Pack into a stable u64.
        const uint64_t ua = static_cast<uint64_t>(static_cast<uint32_t>(a));
        const uint64_t ub = static_cast<uint64_t>(static_cast<uint32_t>(b));
        return (ua << 33) ^ (ub << 1) ^ (pkt_row_bans ? 1u : 0u);
    }

    void reset() noexcept {
        lock();
        total_miss_captures.store(0, std::memory_order_relaxed);
        auto reset_field = [](FieldChurn& f) {
            f.diff.store(0, std::memory_order_relaxed);
            f.unique.store(0, std::memory_order_relaxed);
        };
        reset_field(M); reset_field(slot_dk_packed); reset_field(sample); reset_field(slot_perm_key);
        reset_field(active_len_bucket); reset_field(active_slot_mask); reset_field(b4_hard_mask);
        reset_field(router_root_row_mask); reset_field(lora_active); reset_field(lora_variant);
        reset_field(adapter_hash); reset_field(graph_gen); reset_field(vram_idx_pool);
        reset_field(bans); reset_field(other);
        has_last_ = false;
        last_ = B4GraphKeyChurnSnapshot{};
        uniq_M.reset(); uniq_slot_dk_packed.reset(); uniq_sample.reset(); uniq_slot_perm_key.reset();
        uniq_active_len_bucket.reset(); uniq_active_slot_mask.reset(); uniq_b4_hard_mask.reset();
        uniq_router_root_row_mask.reset(); uniq_lora_active.reset(); uniq_lora_variant.reset();
        uniq_adapter_hash.reset(); uniq_graph_gen.reset(); uniq_vram_idx_pool.reset();
        uniq_bans.reset(); uniq_other.reset();
        unlock();
    }

    // Record one miss-capture. Compares against the previous miss-capture snapshot
    // (if any), bumps diff counters for changed fields, and tracks unique values.
    // Called ONLY on cache-miss capture (never on hit).
    void record_miss_capture(const B4GraphKeyChurnSnapshot& cur) noexcept {
        lock();
        total_miss_captures.fetch_add(1, std::memory_order_relaxed);

        auto bump_unique = [](FieldChurn& f, UniqueU64Set& s, uint64_t v) {
            if (s.insert(v)) f.unique.store(static_cast<uint64_t>(s.count), std::memory_order_relaxed);
        };

        bump_unique(M, uniq_M, static_cast<uint64_t>(static_cast<int64_t>(cur.M)));
        bump_unique(slot_dk_packed, uniq_slot_dk_packed, static_cast<uint64_t>(cur.slot_dk_packed));
        bump_unique(sample, uniq_sample, cur.sample_hash);
        bump_unique(slot_perm_key, uniq_slot_perm_key, cur.slot_perm_key);
        bump_unique(active_len_bucket, uniq_active_len_bucket, static_cast<uint64_t>(static_cast<int64_t>(cur.active_len_bucket)));
        bump_unique(active_slot_mask, uniq_active_slot_mask, static_cast<uint64_t>(cur.active_slot_mask));
        bump_unique(b4_hard_mask, uniq_b4_hard_mask, static_cast<uint64_t>(cur.b4_hard_mask));
        bump_unique(router_root_row_mask, uniq_router_root_row_mask, static_cast<uint64_t>(cur.router_root_row_mask));
        bump_unique(lora_active, uniq_lora_active, cur.lora_active ? 1u : 0u);
        bump_unique(lora_variant, uniq_lora_variant, static_cast<uint64_t>(static_cast<int64_t>(cur.lora_variant)));
        bump_unique(adapter_hash, uniq_adapter_hash, cur.adapter_hash);
        bump_unique(graph_gen, uniq_graph_gen, static_cast<uint64_t>(cur.graph_gen));
        bump_unique(vram_idx_pool, uniq_vram_idx_pool, cur.vram_idx_pool ? 1u : 0u);
        bump_unique(bans, uniq_bans, bans_hash(cur.banned_tok, cur.banned_tok2, cur.pkt_row_bans));
        bump_unique(other, uniq_other, cur.other_hash);

        if (has_last_) {
            if (cur.M != last_.M) M.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.slot_dk_packed != last_.slot_dk_packed) slot_dk_packed.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.sample_hash != last_.sample_hash) sample.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.slot_perm_key != last_.slot_perm_key) slot_perm_key.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.active_len_bucket != last_.active_len_bucket) active_len_bucket.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.active_slot_mask != last_.active_slot_mask) active_slot_mask.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.b4_hard_mask != last_.b4_hard_mask) b4_hard_mask.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.router_root_row_mask != last_.router_root_row_mask) router_root_row_mask.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.lora_active != last_.lora_active) lora_active.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.lora_variant != last_.lora_variant) lora_variant.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.adapter_hash != last_.adapter_hash) adapter_hash.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.graph_gen != last_.graph_gen) graph_gen.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.vram_idx_pool != last_.vram_idx_pool) vram_idx_pool.diff.fetch_add(1, std::memory_order_relaxed);
            if (cur.banned_tok != last_.banned_tok || cur.banned_tok2 != last_.banned_tok2 || cur.pkt_row_bans != last_.pkt_row_bans) {
                bans.diff.fetch_add(1, std::memory_order_relaxed);
            }
            if (cur.other_hash != last_.other_hash) other.diff.fetch_add(1, std::memory_order_relaxed);
        }
        last_ = cur;
        has_last_ = true;
        unlock();
    }
};

// ---------------------------------------------------------------------------
// Part 2: safe packet-driven key-collapse decision (default OFF)
// ---------------------------------------------------------------------------

struct W138CPktCollapseInput {
    bool flag_enabled = false;       // NEFON_B4_VERIFY_KEY_PKT_COLLAPSE
    bool pkt_sampler_active = false; // b4_pkt_sampler_used / sample_mode==3
};

struct W138CPktCollapseResult {
    bool collapse_sample = false;      // canonicalize key.sample[] to zero
    bool collapse_b4_hard_mask = false; // canonicalize key.b4_hard_mask to 0

    [[nodiscard]] bool any() const noexcept { return collapse_sample || collapse_b4_hard_mask; }
};

// Fail-closed safe collapse decision. Only fields provably NOT baked as host
// scalars / grid dims / control-flow branches inside the verify capture lambda
// (emit_trunk_and_head, emit_mtp_kv, emit_select, emit_gdp_commit, emit_last_hidden,
// launch_batch_compute_accept_counts) are collapsed.
[[nodiscard]] inline W138CPktCollapseResult resolve_pkt_collapse(const W138CPktCollapseInput& in) noexcept {
    W138CPktCollapseResult r{};
    if (!in.flag_enabled) return r;

    // sample[]: safe to canonicalize to zero when pkt_sampler_active.
    // [C] engine.cu:40777-4084 fills key.sample[] only when (sampled && !b4_pkt_sampler_used);
    // when b4_pkt_sampler_used is true, sample[] stays zero-initialized.
    // [C] engine.cu:40533-40538 pkt sampler path calls launch_nemochonk_gpu_sample_verify_pkt
    // with d_b4_row_sample_params_ (device pointer) only -- no temperature/top_p/min_p/top_k
    // host scalars baked. sample_mode (key) already distinguishes greedy vs sampling.
    r.collapse_sample = in.pkt_sampler_active;

    // b4_hard_mask: NOT safe to collapse (fail-closed). Live W138-C hang (ac22eaa, 4x38K
    // Spilled B=4, NEFON_B4_VERIFY_KEY_PKT_COLLAPSE=1): b4_spill_graph_key_pkt_collapsed=2
    // collapsed b4_hard_mask to 0, first graph hit (b4_spill_graph_hits=1) replayed a graph
    // captured for a different M_hard and trapped with `amdgpu: sq_intr: error, type 2`.
    //
    // Exact host-scalar anchors [C] (nemochonk_engine.cu, ac22eaa):
    //   - L41005: key.b4_hard_mask = (step_v4_active && b4_compact_step_active_)
    //             ? b4_compact_step_mask_ : 0u;
    //   - L39974: b4_compact_step_mask_ = w125b::b4_compaction_graph_key_mask(plan, d_b4_hard_rows_!=nullptr);
    //     In packet-driven mode (d_b4_hard_rows_ != nullptr) this IS M_hard (rows_hard), not a slot bitmask.
    //   - L53149: M = st.M_hard; (host scalar baked into V4 m=2..k kernel launches / grid dims)
    //   - L39154: st.M_hard = M_hard; (b4_compact_step_rows_)
    //   - L39203: const int n = st.M_hard; (b4_pair_compaction_gather: gather kernel n arg, host-baked)
    //   - L39289: const int n = st.M_hard; (b4_pair_compaction_exit: scatter kernel n arg, host-baked)
    //   - L39140: v4_m2_stash_m_ = M_hard; (host stash scalar)
    //   - L40374-40383: compaction build uploads d_b4_hard_rows_ and validates n_hard == b4_compact_step_rows_;
    //     launch_b4_compaction_build (L39149 / kernels.cu:38317) writes row_map[0..n_actual-1] only.
    //   - kernels.cu b4_rows_gather_bytes_kernel / b4_rows_scatter_bytes_kernel / gather_rows_f32_kernel:
    //     check row_map[r] < 0 but NOT upper bound; stale row_map entries beyond n_actual are OOB.
    //
    // Therefore different M_hard => different baked host scalars (M/n grid/count args) => graph replay with
    // mismatched M_hard reads stale row_map entries => OOB global memory => sq_intr.
    // In legacy baked mode (d_b4_hard_rows_==nullptr) the mask encodes per-slot distribution and
    // b4_compaction_baked_kernel bakes hard_rows by value (kernel arg) => also unsafe to collapse.
    // Verdict: NEVER collapse b4_hard_mask.
    r.collapse_b4_hard_mask = false;

    // NOT collapsed (fail-closed):
    // - active_len_bucket: baked as capture-time scan/grid upper bound when
    //   b4_active_len_grid_ && w51_stream_is_capturing(stream_) at engine.cu:47629-47650
    //   (feeds b4_grid.scan_len -> indexer kernel / box64 pruned scan). Collapsing
    //   would under-scan on replay.
    // - router_root_row_mask: baked as host scalar to launch_nemochonk_router_topk
    //   (..., router_root_mask) and moe_pool_.begin_route_and_plan_async
    //   (..., router_root_mask) at engine.cu:51431-51459.
    // - slot_dk_packed: baked as rows=1+slot_dk[b] host scalar in per-slot sampler
    //   launches when sample_mode==1 at engine.cu:40542-40561; already 0 for modes 0/2/3.
    // - b4_hard_mask / M_hard: baked host scalar / grid count for compacted V4 passes (see above).
    return r;
}


[[nodiscard]] inline uint64_t w138c_hash_u64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

[[nodiscard]] inline uint64_t w138c_hash_mix(uint64_t h, uint64_t v) noexcept {
    // boost-style hash_combine with splitmix mixer
    return h ^ (w138c_hash_u64(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

struct W138COtherKeyFields {
    bool     prefix_only = false;
    int      sample_mode = 0;
    int      dsa_regime = -1;
    int      prefix_k = 0;
    int      max_suf_append = 0;
    bool     all_mtp_fit = false;
    bool     do_lp = false;
    bool     mask_reserved = false;
    bool     slab_mode = false;
    bool     exact_suffix_merge = false;
    int      eff_lp_k = 0;
    bool     has_decensor = false;
    bool     wide_res_fp24 = false;
    int      v4_k_micro = 0;
    bool     dice_active = false;
    bool     cg_ass_active = false;
    bool     nowait_in_graph = false;
    bool     nowait_per_row = false;
    bool     tier_spilled = false;
    int      phys_stride = 0;
    bool     v4_base = false;
    bool     gdp_commit = false;
};

[[nodiscard]] inline uint64_t hash_other_key_fields(const W138COtherKeyFields& f) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.prefix_only));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.sample_mode)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.dsa_regime)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.prefix_k)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.max_suf_append)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.all_mtp_fit));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.do_lp));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.mask_reserved));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.slab_mode));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.exact_suffix_merge));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.eff_lp_k)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.has_decensor));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.wide_res_fp24));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.v4_k_micro)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.dice_active));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.cg_ass_active));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.nowait_in_graph));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.nowait_per_row));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.tier_spilled));
    h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<int64_t>(f.phys_stride)));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.v4_base));
    h = w138c_hash_mix(h, static_cast<uint64_t>(f.gdp_commit));
    return h;
}

struct W138CSampleKey {
    float temperature = 0.0f;
    float top_p = 0.0f;
    float min_p = 0.0f;
    int   top_k = 0;
};

[[nodiscard]] inline uint64_t hash_sample_keys(const W138CSampleKey* s, int n) noexcept {
    uint64_t h = 0x6a09e667f3bcc909ULL;
    if (!s || n <= 0) return h;
    for (int i = 0; i < n; ++i) {
        uint32_t t = 0, p = 0, m = 0;
        static_assert(sizeof(float) == sizeof(uint32_t));
        __builtin_memcpy(&t, &s[i].temperature, 4);
        __builtin_memcpy(&p, &s[i].top_p, 4);
        __builtin_memcpy(&m, &s[i].min_p, 4);
        h = w138c_hash_mix(h, static_cast<uint64_t>(t));
        h = w138c_hash_mix(h, static_cast<uint64_t>(p));
        h = w138c_hash_mix(h, static_cast<uint64_t>(m));
        h = w138c_hash_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(s[i].top_k)));
    }
    return h;
}

} // namespace hf::nemochonk::w138c
