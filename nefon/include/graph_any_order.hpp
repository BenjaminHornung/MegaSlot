#pragma once
// ============================================================================
// Native-Linux pack / A: barrier elision for captured decode graphs (NEFON_GRAPH_ANY_ORDER=1)
//
// HIP gives every kernel of a stream the AQL barrier bit, so each kernel waits until the one before it
// has drained. Many neighbours in the verify pass do not touch each other's buffers (router top-k and the
// GDP projections, shared-expert w2 and the MoE grouping, ...). hipExtLaunchKernel(.., hipExtAnyOrderLaunch)
// clears the barrier bit, and hipGraph keeps that flag when the launch is captured.
//
// This header is pure C++: signature parsing, buffer regions and the group rule. The HIP side (link-time
// wrappers of hipLaunchKernel & co.) is csrc/runtime/graph_any_order.cu.
//
// Rule: a kernel joins the open group (no barrier) only if it conflicts with no kernel in it. Two kernels
// conflict if they share a buffer region and at least one of them writes it. Reads and writes come from the
// const-ness of the pointer parameters. Everything the analysis cannot see keeps its barrier (fail closed):
// unknown struct parameters, pointers outside known allocations, kernels that talk through __device__ globals.
//
// Only for captures with small M (decode, verify, MTP). Prefill workspaces run across the border of
// d_shared_big_ and d_scratch_bf16_, so regions would not be a safe unit there.
// ============================================================================
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace hf::any_order {

struct Region { uintptr_t lo = 0, hi = 0; };
struct Access {
    Region r;
    bool write = false;
    bool soft = false; // read of a result whose producer may still run, see PlanItem::soft
    uintptr_t at = 0;  // the pointer itself
};

// ---------------------------------------------------------------- kernel signatures
enum class Arg : uint8_t { Value, Read, Write, Exl3Multi, GdpDelta, GroupPlan, Fp8Multi, Tail, Fp24Planes, W363Fp8, Opaque };

struct Signature {
    std::vector<Arg> args;
    bool opaque = false;       // cannot be analysed -> always a barrier
    bool uses_globals = false; // reads or writes a mutable __device__ variable
    int bank_arg = -1;         // position of the `done_bank` argument, see kBankUsers
};

// Kernels that exchange data through __device__ globals instead of arguments.
// tests/test_graph_any_order_cpu.cpp fails if a source file adds one that is missing here.
inline constexpr std::string_view kGlobalUsers[] = {
    "split_h_k1", "split_h_k2",               // g_wr_split_sq1/2 (nemochonk_kernels.cu)
    "draft_head_16k_",                         // g_dh16_part_*     (nemochonk_v7_rdna3_kernels.cu)
    "pb64_score_active_pages_",                // launch counter    (nemochonk_page_balsa64.cu)
    "moe_router_top8_m1_hip_fused",            // g_moe_router_m1_done
    "gdn_conv1d_silu_register_sweep", "qsa_",  // Qwen4 path
};

// Kernels that count their finished workgroups in g_exl3_splitk_done[done_bank]. Two that overlap in one bank would mix
// their counts, and an epilogue would run too early. So inside a group the wrapper gives every kernel but the first a bank
// of its own. The first keeps the bank the engine chose: 0, or 1 on the aux stream.
inline constexpr std::string_view kBankUsers[] = {
    "exl3_splitk_f32_lds_kernel", "exl3_rmsnorm_splitk_f32_lds_kernel", "exl3_multi_splitk_f32_lds_kernel"};
inline constexpr int kCounterBanks = 8;                 // moe_trellis_verify_internal.cuh checks the array against it
inline constexpr int kMaxGroup = kCounterBanks - 1;
inline constexpr int bank_for(int position) noexcept { return position + 1; } // position 1, 2, ... inside the group

inline bool is_scalar_type(std::string_view t) noexcept {
    static constexpr std::string_view k[] = {
        "int", "unsigned int", "float", "bool", "unsigned long", "long", "unsigned short", "short",
        "unsigned char", "signed char", "char", "double", "unsigned long long", "long long", "half", "__half"};
    return std::find(std::begin(k), std::end(k), t) != std::end(k);
}

inline Arg classify_param(std::string_view t) noexcept {
    while (!t.empty() && t.front() == ' ') t.remove_prefix(1);
    while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
    if (t.find('*') != std::string_view::npos) {
        // "float const*" reads, "float*" writes. A pointer to pointers hides buffers behind one level.
        // The LoRA slot tables hold pointers too, but only to adapter weights, which no kernel of a graph writes.
        constexpr std::string_view slot = "RuntimeLoRASlotDesc const*";
        if (const size_t p = t.find(slot); p != std::string_view::npos && t.substr(p + slot.size()) == " const*") return Arg::Read;
        if (t.find('*') != t.rfind('*')) return Arg::Opaque;
        return t.find(" const*") != std::string_view::npos ? Arg::Read : Arg::Write;
    }
    if (is_scalar_type(t)) return Arg::Value;
    if (t.size() >= 19 && t.substr(t.size() - 19) == "Exl3MultiKernelArgs") return Arg::Exl3Multi;
    if (t.size() >= 16 && t.substr(t.size() - 16) == "BatchGdpDeltaOut") return Arg::GdpDelta;
    if (t.size() >= 17 && t.substr(t.size() - 17) == "Exl3GroupPlanView") return Arg::GroupPlan;
    if (t.size() >= 14 && t.substr(t.size() - 14) == "Fp8MultiM1Args") return Arg::Fp8Multi;
    if (t.size() >= 11 && t.substr(t.size() - 11) == "WideResTail") return Arg::Tail; // empty until the graph pass fills it in
    if (t.size() >= 8 && t.substr(t.size() - 8) == "LoraTail") return Arg::Tail;
    if (t.size() >= 10 && t.substr(t.size() - 10) == "FP24Planes") return Arg::Fp24Planes; // { uint16_t* hi; uint8_t* lo; }
    if (t.size() >= 11 && t.substr(t.size() - 11) == "W363Fp8Args") return Arg::W363Fp8; // W363Fp8Proj p[8]; int count; float clamp_scale;
    return Arg::Opaque;
}

// `dem` is a demangled kernel, e.g. "void ns::f<4, true>(float const*, int, float*)".
inline Signature parse_signature(std::string_view dem) {
    Signature s;
    const size_t end = dem.rfind(')');
    if (end == std::string_view::npos) { s.opaque = true; return s; }
    int depth = 0;
    size_t open = std::string_view::npos;
    for (size_t i = end + 1; i-- > 0;) {
        if (dem[i] == ')') ++depth;
        else if (dem[i] == '(' && --depth == 0) { open = i; break; }
    }
    if (open == std::string_view::npos) { s.opaque = true; return s; }
    for (std::string_view g : kGlobalUsers)
        if (dem.substr(0, open).find(g) != std::string_view::npos) s.uses_globals = true;
    const std::string_view params = dem.substr(open + 1, end - open - 1);
    int angle = 0;
    size_t b = 0;
    for (size_t i = 0; i <= params.size(); ++i) {
        if (i == params.size() || (params[i] == ',' && angle == 0)) {
            const std::string_view p = params.substr(b, i - b);
            if (!p.empty() && p != "void") {
                s.args.push_back(classify_param(p));
                if (s.args.back() == Arg::Opaque) s.opaque = true;
            }
            b = i + 1;
        } else if (params[i] == '<' || params[i] == '(') ++angle;
        else if (params[i] == '>' || params[i] == ')') --angle;
    }
    for (std::string_view g : kBankUsers) {
        if (dem.substr(0, open).find(g) == std::string_view::npos) continue;
        // the signature ends with (.., const int32_t* d_early_stop, int done_bank), then WideResTail and LoraTail if it has them
        size_t n = s.args.size();
        std::string_view head = params;
        while (n > 0 && s.args[n - 1] == Arg::Tail) { --n; head = head.substr(0, head.rfind(',')); }
        const bool as_expected = n >= 2 && s.args[n - 1] == Arg::Value && s.args[n - 2] == Arg::Read &&
                                 head.substr(head.rfind(',') + 1).find("int") != std::string_view::npos;
        if (as_expected) s.bank_arg = static_cast<int>(n) - 1;
        else s.uses_globals = true;
    }
    return s;
}

// ---------------------------------------------------------------- buffer regions
// Sub-allocations of the static arena. A pointer anywhere inside one stands for the whole sub-allocation.
class RegionTable {
public:
    void add(const void* p, size_t n) {
        if (!p || !n) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
        v_.insert(std::upper_bound(v_.begin(), v_.end(), lo,
                                   [](uintptr_t a, const Region& r) { return a < r.lo; }), Region{lo, lo + n});
    }
    void drop(const void* p, size_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + n;
        std::erase_if(v_, [&](const Region& r) { return r.lo >= lo && r.hi <= hi; });
    }
    // Cuts the region around `at` in two. Only valid if no kernel that starts below `at` reaches beyond it.
    bool split(const void* at) {
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t a = reinterpret_cast<uintptr_t>(at);
        for (size_t i = 0; i < v_.size(); ++i) {
            if (a <= v_[i].lo || a >= v_[i].hi) continue;
            const Region hi{a, v_[i].hi};
            v_[i].hi = a;
            v_.insert(std::upper_bound(v_.begin(), v_.end(), a, [](uintptr_t x, const Region& r) { return x < r.lo; }), hi);
            return true;
        }
        return false;
    }
    bool find(const void* p, Region& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        auto it = std::upper_bound(v_.begin(), v_.end(), a, [](uintptr_t x, const Region& r) { return x < r.lo; });
        if (it == v_.begin()) return false;
        --it;
        if (a >= it->hi) return false;
        out = *it;
        return true;
    }
    static RegionTable& arena() { static RegionTable t; return t; }
private:
    mutable std::mutex mu_;
    std::vector<Region> v_;
};

// Byte offsets inside Exl3MultiKernelArgs / BatchGdpDeltaOut / Exl3GroupPlanView / Fp8MultiM1Args. static_asserts sit next to the
// structs.
inline constexpr size_t kExl3MultiReads = 12, kExl3MultiWritesOff = 96, kExl3MultiWrites = 8;
inline constexpr size_t kExl3MultiGdnOff = 264, kExl3MultiGdnReads = 2, kExl3MultiGdnWrites = 3;
inline constexpr size_t kGdpDeltaWrites = 4, kGdpDeltaReads = 1;
inline constexpr size_t kGroupPlanReads = 7; // Exl3GroupPlanView: nothing but const pointers
inline constexpr size_t kFp8MultiProj = 48, kFp8MultiReads = 3, kFp8MultiMax = 8; // {weights, scales, x, y, 4 ints} per projection, then their number
// Byte offsets inside W363Fp8Proj / W363Fp8Args (static_asserts sit next to the structs in nemochonk_kernels.cu).
inline constexpr size_t kW363Fp8MultiMax = 8;
inline constexpr size_t kW363Fp8ProjBytes = 48;
inline constexpr size_t kW363Fp8ProjYOff = 24;
inline constexpr size_t kW363Fp8CountOff = kW363Fp8MultiMax * kW363Fp8ProjBytes; // 384
inline constexpr size_t kW363Fp8ArgsBytes = kW363Fp8CountOff + 8;                  // 392

// Resolve = bool(const void* ptr, Region& out). Returns false if some buffer cannot be placed.
template <typename Resolve>
bool collect_accesses(const Signature& s, void* const* args, Resolve&& resolve, std::vector<Access>& out,
                      bool allow_w363 = true) {
    out.clear();
    if (s.opaque) return false;
    auto add = [&](const void* p, bool w) {
        if (!p) return true;
        Region r;
        if (!resolve(p, r)) return false;
        out.push_back({r, w, false, reinterpret_cast<uintptr_t>(p)});
        return true;
    };
    auto add_n = [&](const void* base, size_t off, size_t n, bool w) {
        for (size_t i = 0; i < n; ++i) {
            const void* p;
            std::memcpy(&p, static_cast<const char*>(base) + off + i * sizeof(void*), sizeof(p));
            if (!add(p, w)) return false;
        }
        return true;
    };
    for (size_t i = 0; i < s.args.size(); ++i) {
        bool ok = true;
        switch (s.args[i]) {
            case Arg::Value: break;
            case Arg::Read:  ok = add(*static_cast<void* const*>(args[i]), false); break;
            case Arg::Write: ok = add(*static_cast<void* const*>(args[i]), true); break;
            case Arg::Exl3Multi:
                ok = add_n(args[i], 0, kExl3MultiReads, false) &&
                     add_n(args[i], kExl3MultiWritesOff, kExl3MultiWrites, true) &&
                     add_n(args[i], kExl3MultiGdnOff, kExl3MultiGdnReads, false) &&
                     add_n(args[i], kExl3MultiGdnOff + 8 * kExl3MultiGdnReads, kExl3MultiGdnWrites, true);
                break;
            case Arg::GdpDelta:
                ok = add_n(args[i], 0, kGdpDeltaWrites, true) && add_n(args[i], 8 * kGdpDeltaWrites, kGdpDeltaReads, false);
                break;
            case Arg::GroupPlan: ok = add_n(args[i], 0, kGroupPlanReads, false); break;
            case Arg::Fp8Multi: {
                int n;
                std::memcpy(&n, static_cast<const char*>(args[i]) + kFp8MultiProj * kFp8MultiMax, sizeof(n));
                ok = n >= 0 && n <= static_cast<int>(kFp8MultiMax);
                for (int k = 0; ok && k < n; ++k)
                    ok = add_n(args[i], kFp8MultiProj * static_cast<size_t>(k), kFp8MultiReads, false) &&
                         add_n(args[i], kFp8MultiProj * static_cast<size_t>(k) + 8 * kFp8MultiReads, 1, true);
                break;
            }
            case Arg::Tail: {
                const void* used;
                std::memcpy(&used, args[i], sizeof(used));
                ok = used == nullptr; // a kernel that already carries a tail is not analysed again
                break;
            }
            case Arg::Fp24Planes:
                // Conservative: both split planes ({hi, lo}) treated as write accesses so no reader/writer reorders across them.
                ok = add_n(args[i], 0, 2, true);
                break;
            case Arg::W363Fp8: {
                if (!allow_w363 || !args[i]) { ok = false; break; }
                int count = 0;
                std::memcpy(&count, static_cast<const char*>(args[i]) + kW363Fp8CountOff, sizeof(int));
                if (count < 0 || count > static_cast<int>(kW363Fp8MultiMax)) { ok = false; break; }
                for (int j = 0; j < count && ok; ++j) {
                    const size_t base = static_cast<size_t>(j) * kW363Fp8ProjBytes;
                    ok = add_n(args[i], base + 0, 3, false) &&            // W, ue8m0, x (Read)
                         add_n(args[i], base + kW363Fp8ProjYOff, 1, true); // y (Write)
                }
                break;
            }
            case Arg::Opaque: ok = false; break;
        }
        if (!ok) return false;
    }
    if (s.uses_globals) out.push_back({Region{1, 2}, true}); // pseudo region shared by all of them
    return true;
}

// ---------------------------------------------------------------- the group rule
class Group {
public:
    explicit Group(int max_size = 4) : max_(std::max(1, max_size)) {}
    // Returns true if the kernel may run without a barrier. `known` = collect_accesses() succeeded.
    bool admit(const std::vector<Access>& a, bool known) {
        if (known && size_ > 0 && size_ < max_ && !conflicts(a)) {
            acc_.insert(acc_.end(), a.begin(), a.end());
            ++size_;
            return true;
        }
        acc_ = a;
        size_ = known ? 1 : 0; // an unknown kernel runs alone: the next one needs a barrier as well
        return false;
    }
    void close() { acc_.clear(); size_ = 0; }
    int size() const noexcept { return size_; }
private:
    bool conflicts(const std::vector<Access>& a) const noexcept {
        for (const Access& x : a)
            for (const Access& y : acc_)
                if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        return false;
    }
    std::vector<Access> acc_;
    int size_ = 0, max_;
};

// ---------------------------------------------------------------- level order (NEFON_GRAPH_LEVEL_ORDER=1)
// The group rule keeps the launch order, so a kernel can only join its neighbours. But the MoE branch and the mixer branch
// of a block are independent as a whole, and in launch order one waits for the other. plan_levels() sorts a captured list
// into dependency levels: a level holds kernels that do not touch each other's buffers, and only its first kernel carries
// the barrier bit. Conflicting kernels never change their relative order.
struct PlanItem {
    std::vector<Access> acc;
    bool known = true;       // false: runs alone, and nothing moves across it (copies, opaque kernels)
    uint64_t threads = 0;    // small kernels start first inside a level, a large one would fill the queue ahead of them
    int soft = -1;           // the item behind the accesses marked soft. It may run beside this one, but not after it
                             // (graph_tail_fusion.hpp)
    int soft_lora = -1;      // the same for LoRA stage 1 (graph_lora_fusion.hpp)
    bool light = false;      // tiny kernel, does not count for the width of a level
};
struct LevelPlan {
    std::vector<int> order;       // indices into the captured list
    std::vector<uint8_t> barrier; // parallel to order: 1 = waits for everything before it
    int levels = 0;               // number of barriers, the one of the very first kernel included
};
inline LevelPlan plan_levels(const std::vector<PlanItem>& items, int max_width = 8) {
    struct Slot { Region r; int write = 0, read = 0, writer = -1; }; // last level that wrote / read the region, last writer
    const int n = static_cast<int>(items.size());
    std::vector<Slot> slots;
    std::vector<int> level(static_cast<size_t>(n), 0);
    int floor = 0, top = 0; // nothing may be placed at or below floor
    for (int i = 0; i < n; ++i) {
        const PlanItem& it = items[static_cast<size_t>(i)];
        int lv = floor + 1;
        if (!it.known) {
            lv = top + 1;
            floor = lv;
        } else {
            for (const Access& a : it.acc)
                for (const Slot& s : slots)
                    if (a.r.lo < s.r.hi && s.r.lo < a.r.hi) {
                        const int gap = (a.soft && s.writer >= 0 && (s.writer == it.soft || s.writer == it.soft_lora)) ? 0 : 1;
                        lv = std::max(lv, a.write ? 1 + std::max(s.write, s.read) : gap + s.write);
                    }
            for (const Access& a : it.acc) {
                Slot* own = nullptr;
                for (Slot& s : slots) if (s.r.lo == a.r.lo && s.r.hi == a.r.hi) { own = &s; break; }
                if (!own) { slots.push_back(Slot{a.r, 0, 0}); own = &slots.back(); }
                int& at = a.write ? own->write : own->read;
                at = std::max(at, lv);
                if (a.write) own->writer = i;
            }
        }
        level[static_cast<size_t>(i)] = lv;
        top = std::max(top, lv);
    }
    LevelPlan p;
    p.order.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p.order[static_cast<size_t>(i)] = i;
    std::stable_sort(p.order.begin(), p.order.end(), [&](int a, int b) {
        const size_t x = static_cast<size_t>(a), y = static_cast<size_t>(b);
        return level[x] != level[y] ? level[x] < level[y] : items[x].threads < items[y].threads;
    });
    p.barrier.assign(static_cast<size_t>(n), 0);
    int width = 0; // kernels since the last barrier, tiny ones not counted
    for (int k = 0; k < n; ++k) {
        const size_t i = static_cast<size_t>(p.order[static_cast<size_t>(k)]);
        const bool first = k == 0 || level[i] != level[static_cast<size_t>(p.order[static_cast<size_t>(k - 1)])];
        const bool wait = first || (!items[i].light && width >= std::max(1, max_width));
        if (wait) width = 0;
        p.barrier[static_cast<size_t>(k)] = wait;
        p.levels += wait;
        width += !items[i].light;
    }
    return p;
}

// ---------------------------------------------------------------- engine side
// Put one right after cudaStreamBeginCapture() of a decode graph. No-op unless NEFON_GRAPH_ANY_ORDER=1 or
// NEFON_GRAPH_LEVEL_ORDER=1, and the wrappers are linked in.
class Scope {
public:
    explicit Scope(void* stream);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    void* stream_ = nullptr;
};

struct Stats { uint64_t kernels = 0, elided = 0, fences = 0, unknown = 0, reordered_graphs = 0, kept_graphs = 0, fused_tails = 0, fused_loras = 0; };
Stats stats() noexcept;
bool level_order_enabled() noexcept; // NEFON_GRAPH_LEVEL_ORDER=1 and the wrappers are linked in
bool lora_tail_enabled() noexcept;   // NEFON_GRAPH_LORA_TAIL=1 on top of NEFON_GRAPH_TAIL_FUSION=1

} // namespace hf::any_order
