#pragma once
// ============================================================================
// Native-Linux pack / J: finds the residual updates that can become the tail of the projection in front of them.
// Pure C++ on the list of captured kernels, used by csrc/runtime/graph_any_order.cu when it sorts a graph into levels.
// What a tail is and why nobody waits: include/wide_res_tail.hpp.
//
// The pass changes the graph only if all of this holds:
//   - kernel names, template arguments and parameter lists are exactly the ones written down below
//   - the update reads the complete result of a projection (same address, same rows, all 24 column blocks), and the second
//     summand comes from a projection of the same kind or from a kernel that is finished before
//   - nothing between the projection and the update touches a buffer of the update
//   - either no early-stop flag, or producer(s) and update share the identical d_early_stop pointer with no intervening writer
// Otherwise the update stays a kernel of its own.
// ============================================================================
#include "graph_any_order.hpp"
#include "wide_res_tail.hpp"

namespace hf::any_order {

enum class TailRole : uint8_t { None, Producer, Update };
enum class TailUpdateKind : uint8_t { None, DualRead, WriteOnly, Decensor };

// Parameter positions, checked against the kinds in kProducerKinds / kUpdateKinds / kWriteOnlyKinds / kDecensorKinds.
struct ProducerArgs { static constexpr int partials = 5, y_f32 = 6, M = 10, N = 12, k_grid = 13, d_early_stop = 14, tail = 16, lora = 17; };
struct UpdateArgs {
    static constexpr int hi = 0, lo = 1, update = 2, extra = 3, write_logit = 4, retention_logit = 5, max_forget = 6, read1 = 7, norm1 = 8,
                         out1 = 9, read2 = 10, norm2 = 11, out2 = 12, M = 13, H = 14, num_res = 15, eps = 16, d_early_stop = 17;
};
struct WriteOnlyArgs {
    static constexpr int hi = 0, lo = 1, update = 2, extra = 3, write_logit = 4, retention_logit = 5, max_forget = 6,
                         M = 7, H = 8, num_res = 9, d_early_stop = 10;
};
struct DecensorArgs {
    static constexpr int hi = 0, lo = 1, update = 2, extra = 3, write_logit = 4, retention_logit = 5, max_forget = 6,
                         dec_dirs = 7, dec_taus = 8, dec_layer_w = 9, dec_mode_s = 10, K = 11, threshold_scale = 12,
                         read1 = 13, norm1 = 14, out1 = 15, read2 = 16, norm2 = 17, out2 = 18, M = 19, eps = 20, d_early_stop = 21,
                         dec_mode_stride = 22;
};
inline constexpr std::string_view kProducerKinds = "RRRRRWWWRVVVVVRVTT"; // R const pointer, W pointer, V value, T WideResTail / LoraTail
inline constexpr std::string_view kUpdateKinds = "WWRRRRVRRWRRWVVVVR";
inline constexpr std::string_view kWriteOnlyKinds = "WWRRRRVVVVR";
inline constexpr std::string_view kDecensorKinds = "WWRRRRVRRRRVVRRWRRWVVRV";        // 23 args (Wave-83 Track 1 trailing int decensor_mode_stride)
inline constexpr std::string_view kDecensorKindsLegacy = "WWRRRRVRRRRVVRRWRRWVVR";  // 22 args (pre-W83 signature compat)

inline bool has_kinds(const Signature& s, std::string_view want) noexcept {
    if (s.opaque || s.args.size() != want.size()) return false;
    for (size_t i = 0; i < want.size(); ++i) {
        const char c = s.args[i] == Arg::Read ? 'R' : s.args[i] == Arg::Write ? 'W' : s.args[i] == Arg::Value ? 'V' : s.args[i] == Arg::Tail ? 'T' : '?';
        if (c != want[i]) return false;
    }
    return true;
}
struct ProducerCaps {
    bool has_tail = false;
    bool has_lora = false;
};

struct TailMatch {
    TailRole role = TailRole::None;
    TailUpdateKind update_kind = TailUpdateKind::None;
    bool has_out1 = false;
    bool has_out2 = false;
    bool has_mode_stride = false;
};

inline ProducerCaps tail_producer_caps(std::string_view dem, const Signature& s) {
    // exl3_splitk_f32_lds_kernel<K_BITS, NW_CTA, OUT_FP32, M_EQ_1, NT, FUSED_REDUCE, FFN_RELU2_ROT, PREROT_IN, HIP_M_CAP, HAS_TAIL, HAS_LORA>
    constexpr std::string_view name = "exl3_splitk_f32_lds_kernel<";
    const size_t at = dem.find(name);
    if (at == std::string_view::npos || !has_kinds(s, kProducerKinds)) return {};
    std::vector<std::string_view> t;
    size_t b = at + name.size();
    for (size_t i = b; i < dem.size(); ++i) {
        if (dem[i] != ',' && dem[i] != '>') continue;
        std::string_view p = dem.substr(b, i - b);
        while (!p.empty() && p.front() == ' ') p.remove_prefix(1);
        t.push_back(p);
        b = i + 1;
        if (dem[i] == '>') break;
    }
    if (!(t.size() >= 7 && t[1] == "8" && t[2] == "true" && t[5] == "true" && t[6] == "false")) return {};
    ProducerCaps caps;
    caps.has_tail = (t.size() < 10) || (t[9] == "true");
    caps.has_lora = (t.size() < 11) || (t[10] == "true");
    return caps;
}

inline TailMatch tail_match_ex(std::string_view dem, const Signature& s, bool w82_gaps, bool tail_decensor) {
    // Wave-106 Track 7: include W94 3-arg LDS_BAR siblings (<3, false, false>, <3, false, true>)
    // and wide_res_write_and_dual_read_h3072_r3_fp24_w94_kernel (all share identical 18-arg UpdateArgs
    // ABI and 0-ULP arithmetic with wide_res_rows::run). Pre-W94 2-arg form kept for compat.
    if (dem.find("wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel<3, false>(") != std::string_view::npos ||
        dem.find("wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel<3, false, false>(") != std::string_view::npos ||
        dem.find("wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel<3, false, true>(") != std::string_view::npos ||
        dem.find("wide_res_write_and_dual_read_h3072_r3_fp24_kernel(") != std::string_view::npos ||
        dem.find("wide_res_write_and_dual_read_h3072_r3_fp24_w94_kernel(") != std::string_view::npos) {
        return has_kinds(s, kUpdateKinds) ? TailMatch{TailRole::Update, TailUpdateKind::DualRead, true, true} : TailMatch{};
    }
    if (w82_gaps) {
        // Wave-82 Patch-J G2: V4 write-only residual update.
        if (dem.find("wide_res_write_f4_fp24_kernel<3, false>(") != std::string_view::npos) {
            return has_kinds(s, kWriteOnlyKinds) ? TailMatch{TailRole::Update, TailUpdateKind::WriteOnly, false, false} : TailMatch{};
        }
    }
    if (tail_decensor) {
        // Wave-82 Patch-J G1 / Wave-83 Track 4A+1: Decensor-hotspot fused residual update (<true,true>, <true,false>, <false,false>).
        const bool is_dec_23 = has_kinds(s, kDecensorKinds);
        const bool is_dec_22 = !is_dec_23 && has_kinds(s, kDecensorKindsLegacy);
        if (is_dec_23 || is_dec_22) {
            if (dem.find("wide_res_write_decensor_and_dual_read_h3072_r3_fp24_kernel<true, true>(") != std::string_view::npos) {
                return TailMatch{TailRole::Update, TailUpdateKind::Decensor, true, true, is_dec_23};
            }
            if (dem.find("wide_res_write_decensor_and_dual_read_h3072_r3_fp24_kernel<true, false>(") != std::string_view::npos) {
                return TailMatch{TailRole::Update, TailUpdateKind::Decensor, true, false, is_dec_23};
            }
            if (dem.find("wide_res_write_decensor_and_dual_read_h3072_r3_fp24_kernel<false, false>(") != std::string_view::npos) {
                return TailMatch{TailRole::Update, TailUpdateKind::Decensor, false, false, is_dec_23};
            }
        }
    }
    // W80A P0-1: separate HAS_TAIL (Patch J) and HAS_LORA (Patch L) capabilities so slim (false,false)
    // kernels are rejected, (false,true) N=4096/12288 LoRA projections fuse Patch L only, and
    // (true,false) V4 early-stop N=3072 projections fuse Patch J only.
    const ProducerCaps caps = tail_producer_caps(dem, s);
    return (caps.has_tail || caps.has_lora) ? TailMatch{TailRole::Producer, TailUpdateKind::None, false, false} : TailMatch{};
}

inline TailMatch tail_match(std::string_view dem, const Signature& s, bool w82_gaps = false) {
    return tail_match_ex(dem, s, w82_gaps, w82_gaps);
}

inline TailRole tail_role(std::string_view dem, const Signature& s, bool w82_gaps = false) {
    return tail_match(dem, s, w82_gaps).role;
}

struct TailInfo {
    TailRole role = TailRole::None;
    TailUpdateKind update_kind = TailUpdateKind::None;
    const void* out = nullptr;         // producer: its result
    const void* in[2] = {};            // update: the two summands, the second one may be nullptr
    int rows = 0, blocks = 0;          // producer: 128-column blocks of the result
    const void* early_stop = nullptr;  // W80: non-null allowed only when producer(s) and update share the exact same pointer
    bool has_tail = true;              // W80A P0-1: producer compiled with HAS_TAIL=true
    bool has_lora = true;              // W80A P0-1: producer compiled with HAS_LORA=true
};
inline bool tail_early_stop_compatible(const void* p0_es, const void* p1_es, bool has_p1, const void* upd_es) noexcept {
    return p0_es == upd_es && (!has_p1 || p1_es == upd_es);
}
inline TailInfo tail_info(TailRole role, void* const* args,
                          TailUpdateKind update_kind = TailUpdateKind::DualRead,
                          bool dec_has_out1 = true, bool dec_has_out2 = true) {
    const auto ptr = [&](int i) { return *static_cast<const void* const*>(args[i]); };
    const auto num = [&](int i) { return *static_cast<const int*>(args[i]); };
    TailInfo t;
    if (role == TailRole::Producer) {
        using A = ProducerArgs;
        if (!ptr(A::y_f32) || num(A::N) < 128 || num(A::N) % 128 != 0 || num(A::M) < 1) return t;
        t.out = ptr(A::y_f32);
        t.rows = num(A::M);
        t.blocks = num(A::N) >> 7;
        t.early_stop = ptr(A::d_early_stop);
        t.role = role;
    } else if (role == TailRole::Update) {
        if (update_kind == TailUpdateKind::WriteOnly) {
            using A = WriteOnlyArgs;
            if (num(A::H) != kWideResTailH || num(A::num_res) != kWideResTailStreams || num(A::M) < 1 ||
                !ptr(A::hi) || !ptr(A::lo) || !ptr(A::update) || !ptr(A::write_logit) || !ptr(A::retention_logit)) return t;
            t.in[0] = ptr(A::update);
            t.in[1] = ptr(A::extra);
            t.rows = num(A::M);
            t.early_stop = ptr(A::d_early_stop);
            t.role = role;
            t.update_kind = update_kind;
        } else if (update_kind == TailUpdateKind::Decensor) {
            using A = DecensorArgs;
            const int K = num(A::K);
            if (num(A::M) < 1 || K < 1 || K > 4 ||
                !ptr(A::hi) || !ptr(A::lo) || !ptr(A::update) || !ptr(A::write_logit) || !ptr(A::retention_logit) ||
                !ptr(A::dec_dirs) || !ptr(A::dec_taus) || !ptr(A::dec_layer_w) || !ptr(A::dec_mode_s)) return t;
            if (dec_has_out1 && (!ptr(A::read1) || !ptr(A::out1))) return t;
            if (!dec_has_out1 && (ptr(A::out1) || ptr(A::out2))) return t;
            if (dec_has_out2 && (!dec_has_out1 || !ptr(A::read2) || !ptr(A::out2))) return t;
            t.in[0] = ptr(A::update);
            t.in[1] = ptr(A::extra);
            t.rows = num(A::M);
            t.early_stop = ptr(A::d_early_stop);
            t.role = role;
            t.update_kind = update_kind;
        } else {
            using A = UpdateArgs;
            if (num(A::H) != kWideResTailH || num(A::num_res) != kWideResTailStreams || num(A::M) < 1 || !ptr(A::update) ||
                !ptr(A::write_logit) || !ptr(A::retention_logit) || !ptr(A::read1) || !ptr(A::out1)) return t;
            t.in[0] = ptr(A::update);
            t.in[1] = ptr(A::extra);
            t.rows = num(A::M);
            t.early_stop = ptr(A::d_early_stop);
            t.role = role;
            t.update_kind = TailUpdateKind::DualRead;
        }
    }
    return t;
}
inline WideResTail make_tail(void* const* a, uint32_t* arrivals, int total) {
    using A = UpdateArgs;
    WideResTail t;
    const auto get = [&](auto& field, int i) { std::memcpy(&field, a[i], sizeof(field)); };
    get(t.streams_hi, A::hi); get(t.streams_lo, A::lo); get(t.out1, A::out1); get(t.out2, A::out2);
    get(t.update, A::update); get(t.extra_update, A::extra); get(t.write_logit, A::write_logit); get(t.retention_logit, A::retention_logit);
    get(t.read_logit1, A::read1); get(t.norm_w1, A::norm1); get(t.read_logit2, A::read2); get(t.norm_w2, A::norm2);
    get(t.max_forget, A::max_forget); get(t.eps, A::eps); get(t.rows, A::M); get(t.H, A::H);
    t.arrivals = arrivals;
    t.total = total;
    return t;
}
inline WideResTail make_tail_write_only(void* const* a, uint32_t* arrivals, int total) {
    using A = WriteOnlyArgs;
    WideResTail t;
    const auto get = [&](auto& field, int i) { std::memcpy(&field, a[i], sizeof(field)); };
    get(t.streams_hi, A::hi); get(t.streams_lo, A::lo);
    get(t.update, A::update); get(t.extra_update, A::extra); get(t.write_logit, A::write_logit); get(t.retention_logit, A::retention_logit);
    get(t.max_forget, A::max_forget); get(t.rows, A::M); get(t.H, A::H);
    t.arrivals = arrivals;
    t.total = total;
    return t;
}
inline WideResDecensorDesc tail_decensor_desc(void* const* a) {
    using A = DecensorArgs;
    WideResDecensorDesc d;
    const auto get = [&](auto& field, int i) { std::memcpy(&field, a[i], sizeof(field)); };
    get(d.dirs, A::dec_dirs); get(d.taus, A::dec_taus); get(d.layer_w, A::dec_layer_w); get(d.mode_s, A::dec_mode_s);
    get(d.K, A::K); get(d.threshold_scale, A::threshold_scale);
    return d;
}
inline WideResTail make_tail_decensor(void* const* a, uint32_t* arrivals, int total, bool has_mode_stride = false) {
    using A = DecensorArgs;
    WideResTail t;
    const auto get = [&](auto& field, int i) { std::memcpy(&field, a[i], sizeof(field)); };
    get(t.streams_hi, A::hi); get(t.streams_lo, A::lo); get(t.out1, A::out1); get(t.out2, A::out2);
    get(t.update, A::update); get(t.extra_update, A::extra); get(t.write_logit, A::write_logit); get(t.retention_logit, A::retention_logit);
    get(t.read_logit1, A::read1); get(t.norm_w1, A::norm1); get(t.read_logit2, A::read2); get(t.norm_w2, A::norm2);
    get(t.max_forget, A::max_forget); get(t.eps, A::eps); get(t.rows, A::M);
    int mode_stride = 0;
    if (has_mode_stride) get(mode_stride, A::dec_mode_stride);
    t.H = (mode_stride != 0) ? kWideResTailHDecensorStrided : kWideResTailHDecensor;
    t.arrivals = arrivals;
    t.total = total;
    return t;
}

struct Fusion {
    int update = -1; // item that disappears
    int last = -1;   // the later producer: takes over the buffers of the update in the analysis
    int first = -1;  // the earlier producer, -1 = there is none or it is an ordinary kernel
    int total = 0;   // column blocks to count
};
inline bool overlap(const PlanItem& a, const PlanItem& b) noexcept {
    for (const Access& x : a.acc)
        for (const Access& y : b.acc)
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
    return false;
}
// Unconstrained baseline dependency depth (matches plan_levels() without soft edges) so find_tails() can choose
// f.last = argmax(base_level) instead of mechanically pulling a shallower producer down into the deeper producer's level.
inline std::vector<int> compute_base_levels(const std::vector<PlanItem>& items) {
    struct Slot { Region r; int write = 0, read = 0; };
    std::vector<Slot> slots;
    std::vector<int> level(items.size(), 0);
    int floor = 0, top = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const PlanItem& it = items[i];
        int lv = floor + 1;
        if (!it.known) {
            lv = top + 1;
            floor = lv;
        } else {
            for (const Access& a : it.acc)
                for (const Slot& s : slots)
                    if (a.r.lo < s.r.hi && s.r.lo < a.r.hi)
                        lv = std::max(lv, a.write ? 1 + std::max(s.write, s.read) : 1 + s.write);
            for (const Access& a : it.acc) {
                Slot* own = nullptr;
                for (Slot& s : slots) if (s.r.lo == a.r.lo && s.r.hi == a.r.hi) { own = &s; break; }
                if (!own) { slots.push_back(Slot{a.r, 0, 0}); own = &slots.back(); }
                int& at = a.write ? own->write : own->read;
                at = std::max(at, lv);
            }
        }
        level[i] = lv;
        top = std::max(top, lv);
    }
    return level;
}
inline std::vector<Fusion> find_tails(const std::vector<PlanItem>& items, const std::vector<TailInfo>& info,
                                      bool argmax_level = true) {
    std::vector<Fusion> out;
    std::vector<uint8_t> used(items.size(), 0);
    const std::vector<int> base_levels = argmax_level ? compute_base_levels(items) : std::vector<int>{};
    for (size_t t = 0; t < items.size(); ++t) {
        if (info[t].role != TailRole::Update || !items[t].known) continue;
        int p[2] = {-1, -1};
        for (int k = 0; k < 2; ++k) {
            if (!info[t].in[k]) continue;
            for (size_t j = t; j-- > 0;) {
                if (!items[j].known) break; // nothing moves across a copy or an unknown kernel
                if (info[j].role == TailRole::Producer && info[j].has_tail && info[j].out == info[t].in[k]) {
                    if (info[j].rows == info[t].rows && info[j].blocks * 128 == kWideResTailH && !used[j]) p[k] = static_cast<int>(j);
                    break;
                }
            }
        }
        if (p[0] >= 0 && p[0] == p[1]) continue;
        Fusion f;
        f.update = static_cast<int>(t);
        const int hi_idx = std::max(p[0], p[1]);
        const int lo_idx = std::min(p[0], p[1]);
        f.last = hi_idx;
        f.first = lo_idx;
        if (f.last < 0) continue;
        // W80: Allow Patch-J fusion when producer(s) and update share the exact same d_early_stop pointer
        // (recovering 32 V4 fusions: 54 -> 86); fail closed on any mismatch.
        const void* p0_es = info[static_cast<size_t>(f.last)].early_stop;
        const void* p1_es = (f.first >= 0) ? info[static_cast<size_t>(f.first)].early_stop : nullptr;
        if (!tail_early_stop_compatible(p0_es, p1_es, f.first >= 0, info[t].early_stop)) continue;
        // W74: if the earlier producer (e.g. Shexp W2) is strictly deeper than the later producer (e.g. routed_up),
        // promote the deeper one to f.last whenever it does not conflict with intermediate kernels (incl. hi_idx) so
        // routed_up is NOT pulled down out of Shexp W1's level into Shexp W2's level. Ties break to std::max.
        if (argmax_level && lo_idx >= 0 &&
            base_levels[static_cast<size_t>(lo_idx)] > base_levels[static_cast<size_t>(hi_idx)] &&
            !overlap(items[static_cast<size_t>(lo_idx)], items[static_cast<size_t>(hi_idx)])) {
            bool inv_free = true;
            for (size_t q = static_cast<size_t>(lo_idx) + 1; q < t && inv_free; ++q) {
                if (!items[q].known || overlap(items[q], items[static_cast<size_t>(lo_idx)])) inv_free = false;
                else if (static_cast<int>(q) != hi_idx && overlap(items[q], items[t])) inv_free = false;
            }
            if (inv_free) {
                f.last = lo_idx;
                f.first = hi_idx;
            }
        }
        bool free_way = true; // between f.last and the update (skipping f.first when inverted; checked above)
        for (size_t q = static_cast<size_t>(f.last) + 1; q < t && free_way; ++q) {
            if (!items[q].known) { free_way = false; break; }
            if (static_cast<int>(q) != f.first && overlap(items[q], items[t])) free_way = false;
        }
        if (free_way && info[t].early_stop != nullptr) {
            // Ensure no kernel between the earliest fused producer and the update can mutate *d_early_stop.
            const uintptr_t es_addr = reinterpret_cast<uintptr_t>(info[t].early_stop);
            const size_t lo_q = static_cast<size_t>(f.first >= 0 ? std::min(f.first, f.last) : f.last) + 1;
            for (size_t q = lo_q; q < t && free_way; ++q) {
                if (!items[q].known) { free_way = false; break; }
                for (const Access& x : items[q].acc) {
                    if (x.write && es_addr >= x.r.lo && es_addr < x.r.hi) { free_way = false; break; }
                }
            }
        }
        if (!free_way) continue;
        f.total = info[static_cast<size_t>(f.last)].blocks + (f.first >= 0 ? info[static_cast<size_t>(f.first)].blocks : 0);
        used[static_cast<size_t>(f.last)] = 1;
        if (f.first >= 0) used[static_cast<size_t>(f.first)] = 1;
        out.push_back(f);
    }
    // Cross-fusion safety: an inverted fusion relocates f.last forward to f.update. If another fusion g sits in
    // (f.last, f.update) and carries an attached g.update that clashes with f.last (or f.update when g.update != f.first),
    // revert f to legacy (hi_idx, lo_idx), whose free_way on (hi_idx, t) is a strict subset of inv_free.
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < out.size(); ++i) {
            Fusion& f = out[i];
            if (!(f.first >= 0 && f.last < f.first)) continue;
            bool bad = false;
            for (size_t j = 0; j < out.size() && !bad; ++j) {
                if (i == j) continue;
                const Fusion& g = out[j];
                const int g_slot = (g.first >= 0 && g.last < g.first) ? g.update : g.last;
                if (f.last < g_slot && g_slot < f.update) {
                    if (overlap(items[static_cast<size_t>(g.update)], items[static_cast<size_t>(f.last)])) bad = true;
                    else if (g.update != f.first &&
                             overlap(items[static_cast<size_t>(g.update)], items[static_cast<size_t>(f.update)])) bad = true;
                }
            }
            if (bad) {
                std::swap(f.last, f.first);
                changed = true;
            }
        }
    }
    return out;
}
// The list without the fused updates. origin[i] = index of new item i in `items`.
inline std::vector<PlanItem> apply_tails(const std::vector<PlanItem>& items, const std::vector<TailInfo>& info,
                                         const std::vector<Fusion>& fusions, std::vector<int>& origin) {
    std::vector<int> drop(items.size(), 0), place(items.size(), -1), move_to(items.size(), -1);
    for (const Fusion& f : fusions) {
        if (f.first >= 0 && f.last < f.first) {
            // Relocate inverted f.last to f.update's slot (strictly after f.first) so plan_levels() visits f.first
            // before f.last and records f.first as s.writer for soft edges.
            drop[static_cast<size_t>(f.last)] = 1;
            move_to[static_cast<size_t>(f.update)] = f.last;
        } else {
            drop[static_cast<size_t>(f.update)] = 1;
        }
    }
    std::vector<PlanItem> out;
    out.reserve(items.size() - fusions.size());
    origin.clear();
    origin.reserve(items.size() - fusions.size());
    for (size_t i = 0; i < items.size(); ++i) {
        if (drop[i]) continue;
        const int src = move_to[i] >= 0 ? move_to[i] : static_cast<int>(i);
        place[static_cast<size_t>(src)] = static_cast<int>(out.size());
        out.push_back(items[static_cast<size_t>(src)]);
        origin.push_back(src);
    }
    for (const Fusion& f : fusions) {
        PlanItem& l = out[static_cast<size_t>(place[static_cast<size_t>(f.last)])];
        const uintptr_t partner = f.first >= 0 ? reinterpret_cast<uintptr_t>(info[static_cast<size_t>(f.first)].out) : 0;
        for (Access a : items[static_cast<size_t>(f.update)].acc) {
            // The result of the earlier producer: the counter makes sure that it is complete when the tail runs.
            a.soft = !a.write && partner >= a.r.lo && partner < a.r.hi;
            l.acc.push_back(a);
        }
        if (f.first >= 0) l.soft = place[static_cast<size_t>(f.first)];
    }
    for (PlanItem& it : out)
        if (it.soft_lora >= 0) it.soft_lora = place[static_cast<size_t>(it.soft_lora)];
    return out;
}

} // namespace hf::any_order
