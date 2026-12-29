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
//   - no early-stop flag, which could make one of the kernels leave without counting
// Otherwise the update stays a kernel of its own.
// ============================================================================
#include "graph_any_order.hpp"
#include "wide_res_tail.hpp"

namespace hf::any_order {

enum class TailRole : uint8_t { None, Producer, Update };

// Parameter positions, checked against the kinds in kProducerKinds / kUpdateKinds.
struct ProducerArgs { static constexpr int y_f32 = 6, M = 10, N = 12, d_early_stop = 14, tail = 16; };
struct UpdateArgs {
    static constexpr int hi = 0, lo = 1, update = 2, extra = 3, write_logit = 4, retention_logit = 5, max_forget = 6, read1 = 7, norm1 = 8,
                         out1 = 9, read2 = 10, norm2 = 11, out2 = 12, M = 13, H = 14, num_res = 15, eps = 16, d_early_stop = 17;
};
inline constexpr std::string_view kProducerKinds = "RRRRRWWWRVVVVVRVT"; // R const pointer, W pointer, V value, T WideResTail
inline constexpr std::string_view kUpdateKinds = "WWRRRRVRRWRRWVVVVR";

inline bool has_kinds(const Signature& s, std::string_view want) noexcept {
    if (s.opaque || s.args.size() != want.size()) return false;
    for (size_t i = 0; i < want.size(); ++i) {
        const char c = s.args[i] == Arg::Read ? 'R' : s.args[i] == Arg::Write ? 'W' : s.args[i] == Arg::Value ? 'V' : s.args[i] == Arg::Tail ? 'T' : '?';
        if (c != want[i]) return false;
    }
    return true;
}
inline TailRole tail_role(std::string_view dem, const Signature& s) {
    if (dem.find("wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel<3, false>(") != std::string_view::npos ||
        dem.find("wide_res_write_and_dual_read_h3072_r3_fp24_kernel(") != std::string_view::npos)
        return has_kinds(s, kUpdateKinds) ? TailRole::Update : TailRole::None;
    // exl3_splitk_f32_lds_kernel<K_BITS, NW_CTA, OUT_FP32, M_EQ_1, NT, FUSED_REDUCE, FFN_RELU2_ROT, ..>
    constexpr std::string_view name = "exl3_splitk_f32_lds_kernel<";
    const size_t at = dem.find(name);
    if (at == std::string_view::npos || !has_kinds(s, kProducerKinds)) return TailRole::None;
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
    return (t.size() >= 7 && t[1] == "8" && t[2] == "true" && t[5] == "true" && t[6] == "false") ? TailRole::Producer : TailRole::None;
}

struct TailInfo {
    TailRole role = TailRole::None;
    const void* out = nullptr;         // producer: its result
    const void* in[2] = {};            // update: the two summands, the second one may be nullptr
    int rows = 0, blocks = 0;          // producer: 128-column blocks of the result
};
inline TailInfo tail_info(TailRole role, void* const* args) {
    const auto ptr = [&](int i) { return *static_cast<const void* const*>(args[i]); };
    const auto num = [&](int i) { return *static_cast<const int*>(args[i]); };
    TailInfo t;
    if (role == TailRole::Producer) {
        using A = ProducerArgs;
        if (ptr(A::d_early_stop) || !ptr(A::y_f32) || num(A::N) != kWideResTailH || num(A::M) < 1) return t;
        t.out = ptr(A::y_f32);
        t.rows = num(A::M);
        t.blocks = num(A::N) >> 7;
        t.role = role;
    } else if (role == TailRole::Update) {
        using A = UpdateArgs;
        if (ptr(A::d_early_stop) || num(A::H) != kWideResTailH || num(A::num_res) != kWideResTailStreams || num(A::M) < 1 || !ptr(A::update) ||
            !ptr(A::write_logit) || !ptr(A::retention_logit) || !ptr(A::read1) || !ptr(A::out1)) return t;
        t.in[0] = ptr(A::update);
        t.in[1] = ptr(A::extra);
        t.rows = num(A::M);
        t.role = role;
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
inline std::vector<Fusion> find_tails(const std::vector<PlanItem>& items, const std::vector<TailInfo>& info) {
    std::vector<Fusion> out;
    std::vector<uint8_t> used(items.size(), 0);
    for (size_t t = 0; t < items.size(); ++t) {
        if (info[t].role != TailRole::Update || !items[t].known) continue;
        int p[2] = {-1, -1};
        for (int k = 0; k < 2; ++k) {
            if (!info[t].in[k]) continue;
            for (size_t j = t; j-- > 0;) {
                if (!items[j].known) break; // nothing moves across a copy or an unknown kernel
                if (info[j].role == TailRole::Producer && info[j].out == info[t].in[k]) {
                    if (info[j].rows == info[t].rows && !used[j]) p[k] = static_cast<int>(j);
                    break;
                }
            }
        }
        if (p[0] >= 0 && p[0] == p[1]) continue;
        Fusion f;
        f.update = static_cast<int>(t);
        f.last = std::max(p[0], p[1]);
        f.first = std::min(p[0], p[1]);
        if (f.last < 0) continue;
        bool free_way = true; // between the later producer and the update
        for (size_t q = static_cast<size_t>(f.last) + 1; q < t && free_way; ++q) free_way = items[q].known && !overlap(items[q], items[t]);
        if (!free_way) continue;
        f.total = info[static_cast<size_t>(f.last)].blocks + (f.first >= 0 ? info[static_cast<size_t>(f.first)].blocks : 0);
        used[static_cast<size_t>(f.last)] = 1;
        if (f.first >= 0) used[static_cast<size_t>(f.first)] = 1;
        out.push_back(f);
    }
    return out;
}
// The list without the fused updates. origin[i] = index of new item i in `items`.
inline std::vector<PlanItem> apply_tails(const std::vector<PlanItem>& items, const std::vector<TailInfo>& info,
                                         const std::vector<Fusion>& fusions, std::vector<int>& origin) {
    std::vector<int> drop(items.size(), 0), place(items.size(), -1);
    for (const Fusion& f : fusions) drop[static_cast<size_t>(f.update)] = 1;
    std::vector<PlanItem> out;
    origin.clear();
    for (size_t i = 0; i < items.size(); ++i) {
        if (drop[i]) continue;
        place[i] = static_cast<int>(out.size());
        out.push_back(items[i]);
        origin.push_back(static_cast<int>(i));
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
    return out;
}

} // namespace hf::any_order
