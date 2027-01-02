#pragma once
// ============================================================================
// Native-Linux pack / L: finds projection, LoRA stage 1 and LoRA stage 2 in a captured graph (NEFON_GRAPH_LORA_TAIL=1).
// Pure C++ on the list of captured kernels, used by csrc/runtime/graph_any_order.cu. What happens to them: include/lora_tail.hpp.
//
// The new order is  stage 1, projection (with stage 2 as its tail),  both without a barrier between them. A triple is only replaced if
//   - kernel names, template arguments and parameter lists are exactly the ones written down below
//   - stage 1 and stage 2 use the same slot tables, target, rows and buffer, and stage 2 adds to the complete result of the projection
//   - stage 1 does not touch what the projection or a kernel in between writes, nothing in between touches a buffer of stage 2
//   - no early-stop flag, which could make a kernel leave without counting
//   - what stage 2 writes early does not lie on partial sums that other column blocks still need. If it does, the partial sums move
//     behind it. If there is no room for that, or if something lies there that a later kernel still reads, the kernels stay as they are
// Pairs that are not replaced get their own buffer for the result of stage 1, so that independent targets do not wait for each other.
// ============================================================================
#include <utility>

#include "graph_tail_fusion.hpp"
#include "lora_tail.hpp"

namespace hf::any_order {

enum class LoraRole : uint8_t { None, Stage1, Stage2 };

// One kernel of a LoRA target, arguments in readable form.
struct LoraPart {
    LoraRole role = LoraRole::None;
    int kind = 0;                                // LoraTail::Kind
    const void* table[3] = {};
    const float* x = nullptr;                    // stage 1
    float* h = nullptr;
    float* y = nullptr;                          // stage 2
    const void* w2_suh = nullptr;
    void* rotated = nullptr;
    const uint8_t* phase = nullptr;
    int slot = -1, M = 0, dim = 0, stride = 0;   // dim: inputs of stage 1, outputs of stage 2
    float clamp = 0.0f;
    int h_arg = -1;                              // position of h in the parameter list
};

// Which argument is what. Checked against `kinds` (R const pointer, W pointer, V value).
struct LoraLayout {
    std::string_view name;      // of the kernel
    std::string_view targs;     // required template arguments, '*' = any, empty = no template
    std::string_view kinds;
    LoraRole role;
    int kind;
    int slot, x, h, y, suh, rotated, M, dim, stride, y_stride, clamp, phase, early_stop; // -1 = has none
};
inline constexpr LoraLayout kLoraLayouts[] = {
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "128,*,true", "RRRVRWVVVRR", LoraRole::Stage1, 0,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "128,*,true,false", "RRRVRWVVVRR", LoraRole::Stage1, 0,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "128,*,true,false,false", "RRRVRWVVVRR", LoraRole::Stage1, 0,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "128,*,true,false,false,false", "RRRVRWVVVRR", LoraRole::Stage1, 0,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "256,1,true", "RRRVRWVVVRR", LoraRole::Stage1, LoraTail::Wide,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "256,1,true,false", "RRRVRWVVVRR", LoraRole::Stage1, LoraTail::Wide,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "256,1,true,false,false", "RRRVRWVVVRR", LoraRole::Stage1, LoraTail::Wide,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage1_mtiled_shfl_kernel", "256,1,true,false,false,false", "RRRVRWVVVRR", LoraRole::Stage1, LoraTail::Wide,
     3, 4, 5, -1, -1, -1, 6, 7, 8, -1, -1, 9, 10},
    {"runtime_lora_3slot_stage2_mtiled_bt_kernel", "*,64,false", "RRRVRWVVVVVRR", LoraRole::Stage2, 0,
     3, -1, 4, 5, -1, -1, 6, 7, 8, 9, -1, 11, 12},
    {"runtime_lora_3slot_stage2_mtiled_bt_kernel", "*,64,false,false", "RRRVRWVVVVVRR", LoraRole::Stage2, 0,
     3, -1, 4, 5, -1, -1, 6, 7, 8, 9, -1, 11, 12},
    {"runtime_lora_3slot_stage2_decode_relu2_wht128_kernel", "true,64", "RRRVRWRWVVVVR", LoraRole::Stage2, LoraTail::Relu2Wht | LoraTail::KeepAct,
     3, -1, 4, 5, 6, 7, 8, 9, 10, -1, 11, 12, -1},
    {"runtime_lora_3slot_stage2_decode_relu2_wht128_kernel", "false,64", "RRRVRWRWVVVVR", LoraRole::Stage2, LoraTail::Relu2Wht,
     3, -1, 4, 5, 6, 7, 8, 9, 10, -1, 11, 12, -1},
    {"runtime_lora_i8_stage1_kernel", "", "RVRWVVVR", LoraRole::Stage1, LoraTail::Int8,
     1, 2, 3, -1, -1, -1, 4, 5, 6, -1, -1, 7, -1},
    {"runtime_lora_i8_stage1_tiled_kernel", "", "RVRWVVVR", LoraRole::Stage1, LoraTail::Int8,
     1, 2, 3, -1, -1, -1, 4, 5, 6, -1, -1, 7, -1},
    {"runtime_lora_i8_stage2_kernel", "64", "RVRWVVVVR", LoraRole::Stage2, LoraTail::Int8,
     1, -1, 2, 3, -1, -1, 4, 5, 6, 7, -1, 8, -1},
    {"runtime_lora_i8_stage2_tiled_vec4_kernel", "", "RVRWVVVVR", LoraRole::Stage2, LoraTail::Int8,
     1, -1, 2, 3, -1, -1, 4, 5, 6, 7, -1, 8, -1},
    {"runtime_lora_i8_stage2_tiled_kernel", "", "RVRWVVVVR", LoraRole::Stage2, LoraTail::Int8,
     1, -1, 2, 3, -1, -1, 4, 5, 6, 7, -1, 8, -1},
    {"runtime_lora_i8_stage2_relu2_wht128_kernel", "", "RVRWRWVVVVR", LoraRole::Stage2, LoraTail::Int8 | LoraTail::Relu2Wht | LoraTail::KeepAct,
     1, -1, 2, 3, 4, 5, 6, 7, 8, -1, 9, 10, -1},
};

// The kernel name must end right behind `name`, with the wanted template arguments.
inline bool lora_name_fits(std::string_view dem, const LoraLayout& l) {
    const size_t at = dem.find(l.name);
    if (at == std::string_view::npos || (at > 0 && dem[at - 1] != ':' && dem[at - 1] != ' ')) return false;
    size_t p = at + l.name.size();
    if (l.targs.empty()) return p < dem.size() && dem[p] == '(';
    if (p >= dem.size() || dem[p] != '<') return false;
    ++p;
    std::string_view want = l.targs;
    while (true) {
        const size_t e = dem.find_first_of(",>", p), w = std::min(want.find(','), want.size());
        if (e == std::string_view::npos) return false;
        std::string_view have = dem.substr(p, e - p);
        while (!have.empty() && have.front() == ' ') have.remove_prefix(1);
        if (want.substr(0, w) != "*" && want.substr(0, w) != have) return false;
        const bool last_want = w == want.size(), last_have = dem[e] == '>';
        if (last_want != last_have) return false;
        if (last_want) return true;
        want.remove_prefix(w + 1);
        p = e + 1;
    }
}
inline const LoraLayout* lora_layout(std::string_view dem, const Signature& s) {
    for (const LoraLayout& l : kLoraLayouts)
        if (lora_name_fits(dem, l) && has_kinds(s, l.kinds)) return &l;
    return nullptr;
}
inline LoraPart lora_part(const LoraLayout* l, void* const* args, int max_rows = kLoraTailMaxRows) {
    LoraPart p;
    if (l == nullptr) return p;
    const auto ptr = [&](int i) { return i < 0 ? nullptr : *static_cast<void* const*>(args[i]); };
    const auto num = [&](int i) { return i < 0 ? 0 : *static_cast<const int*>(args[i]); };
    if (ptr(l->early_stop) != nullptr) return p;
    p.kind = l->kind;
    p.table[0] = ptr(0);
    if ((p.kind & LoraTail::Int8) == 0) { p.table[1] = ptr(1); p.table[2] = ptr(2); }
    p.x = static_cast<const float*>(ptr(l->x));
    p.h = static_cast<float*>(ptr(l->h));
    p.y = static_cast<float*>(ptr(l->y));
    p.w2_suh = ptr(l->suh);
    p.rotated = ptr(l->rotated);
    p.phase = static_cast<const uint8_t*>(ptr(l->phase));
    p.slot = num(l->slot);
    p.M = num(l->M);
    p.dim = num(l->dim);
    p.stride = num(l->stride);
    if (l->clamp >= 0) std::memcpy(&p.clamp, args[l->clamp], sizeof(float));
    p.h_arg = l->h;
    const int y_stride = num(l->y_stride);
    const int row_cap = std::clamp(max_rows, 1, kLoraTailB4MaxRows);
    const bool ok = p.slot >= 0 && p.M >= 1 && p.M <= row_cap && p.stride >= 1 && p.stride <= kLoraTailMaxStride && p.dim >= 1 && p.h &&
                    (p.table[0] || p.table[1] || p.table[2]) && (y_stride == 0 || y_stride == p.dim) && ((p.kind & LoraTail::Wide) == 0 || p.M == 1);
    if (ok) p.role = l->role;
    return p;
}

struct LoraFusion {
    int projection = -1, stage1 = -1, stage2 = -1; // projection = -1: only the buffer of stage 1 changes
    int window = 0;                                // which counters and which buffer for stage 1
    float* partials = nullptr;                     // new place for the partial sums of the projection, nullptr = as before
};
inline constexpr int kLoraWindows = 32;
inline constexpr size_t kLoraWindowFloats = size_t(3) * kLoraTailMaxRows * kLoraTailMaxStride;
inline constexpr size_t kLoraWindowFloatsB4 = size_t(3) * kLoraTailB4MaxRows * kLoraTailMaxStride;

inline bool touches(const PlanItem& a, const PlanItem& b, uintptr_t except_lo, uintptr_t except_hi) noexcept { // conflict outside [except)
    for (const Access& x : a.acc)
        for (const Access& y : b.acc)
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi && !(x.r.lo <= except_lo && except_hi <= x.r.hi)) return true;
    return false;
}

// Is there data in front of item `p` that somebody behind it still reads, and that may reach into [lo, hi) of region `r`? Sizes are not
// known, so everything that starts below `hi` counts.
inline bool still_needed(const std::vector<PlanItem>& items, size_t p, const Region& r, uintptr_t hi) {
    for (size_t j = p + 1; j < items.size(); ++j) {
        if (!items[j].known && items[j].acc.empty()) return true;
        for (const Access& x : items[j].acc) {
            // Wave-106 Track 9: match by pointer address in [r.lo, hi) so narrowed non-base reads are never skipped.
            if (x.write || x.at < r.lo || x.at >= hi) continue;
            bool newer = false;
            for (size_t k = j; k-- > p && !newer;)
                for (const Access& w : items[k].acc) newer = newer || (w.write && w.at == x.at);
            if (!newer) return true;
        }
    }
    return false;
}

// `args` = parameter lists, to read the partial sums of a projection. `region` = bounds of the allocation around a pointer.
template <typename Args, typename Resolve>
std::vector<LoraFusion> find_lora(const std::vector<PlanItem>& items, const std::vector<TailInfo>& info, const std::vector<LoraPart>& part,
                                  Args&& args, Resolve&& region) {
    std::vector<LoraFusion> out;
    std::vector<uint8_t> used(items.size(), 0);
    std::vector<int> busy_to(kLoraWindows, -1); // the last stage 2 that used this window
    int window = 0;
    for (size_t s2 = 0; s2 < items.size(); ++s2) {
        const LoraPart& b = part[s2];
        if (b.role != LoraRole::Stage2 || !items[s2].known) continue;
        // stage 1: the last kernel that wrote h
        int s1 = -1;
        const uintptr_t h = reinterpret_cast<uintptr_t>(b.h);
        for (size_t j = s2; j-- > 0 && s1 < 0;) {
            if (!items[j].known) break;
            for (const Access& a : items[j].acc)
                if (a.write && h >= a.r.lo && h < a.r.hi) s1 = static_cast<int>(j);
        }
        if (s1 < 0 || used[size_t(s1)]) continue;
        const LoraPart& a = part[size_t(s1)];
        const bool pair = a.role == LoraRole::Stage1 && a.h == b.h && a.M == b.M && a.stride == b.stride && a.slot == b.slot && a.phase == b.phase &&
                          ((a.kind ^ b.kind) & LoraTail::Int8) == 0 && std::equal(a.table, a.table + 3, b.table) && a.x != nullptr && b.y != nullptr;
        if (!pair) continue;
        // h gets another place. That is only safe if one argument of each kernel points into its region, and if nobody reads h before
        // the next kernel overwrites it.
        const uintptr_t h_end = h + size_t(3) * size_t(b.M) * size_t(b.stride) * sizeof(float);
        const auto uses = [&](size_t i) {
            int n = 0;
            for (const Access& x : items[i].acc) n += h >= x.r.lo && h < x.r.hi;
            return n;
        };
        bool mine = uses(size_t(s1)) == 1 && uses(s2) == 1;
        for (size_t j = size_t(s1) + 1; j < s2; ++j) mine = mine && uses(j) == 0;
        for (size_t j = s2 + 1; j < items.size() && mine; ++j) {
            if (!items[j].known && items[j].acc.empty()) mine = false; // may read anything
            bool again = false;
            for (const Access& x : items[j].acc) {
                if (h < x.r.lo || h >= x.r.hi) continue;
                if (x.write) again = again || x.at == h;
                else mine = mine && x.at >= h_end; // the size of a read is not known, so everything below the end counts
            }
            if (again) break;
        }
        if (!mine || s1 <= busy_to[size_t(window)]) continue;
        used[size_t(s1)] = 1;
        LoraFusion f;
        f.stage1 = s1;
        f.stage2 = static_cast<int>(s2);
        f.window = window;
        const int free_from = std::exchange(busy_to[size_t(window)], f.stage2);
        window = (window + 1) % kLoraWindows;

        // the projection: the last kernel in front of stage 2 that writes y
        int p = -1;
        const uintptr_t y = reinterpret_cast<uintptr_t>(b.y);
        for (size_t j = s2; j-- > 0 && p < 0;) {
            if (!items[j].known) break;
            for (const Access& x : items[j].acc)
                if (x.write && y >= x.r.lo && y < x.r.hi) p = static_cast<int>(j);
        }
        const bool relu2 = (b.kind & LoraTail::Relu2Wht) != 0;
        bool ok = p > free_from && !used[size_t(p)] && info[size_t(p)].role == TailRole::Producer && info[size_t(p)].has_lora && !info[size_t(p)].early_stop &&
                  info[size_t(p)].out == b.y && info[size_t(p)].rows == b.M &&
                  info[size_t(p)].blocks * 128 == b.dim && info[size_t(p)].blocks <= kLoraTailMaxBlocks && y % 16 == 0 &&
                  (!relu2 || (b.w2_suh && b.rotated && reinterpret_cast<uintptr_t>(b.rotated) % 8 == 0 && reinterpret_cast<uintptr_t>(b.w2_suh) % 8 == 0));
        if (ok) {
            Region hr{0, 0};
            for (const Access& x : items[size_t(s1)].acc)
                if (x.write && h >= x.r.lo && h < x.r.hi) hr = x.r;
            // stage 1 moves in front of the projection, stage 2 to it
            for (int q = p; q < static_cast<int>(s2) && ok; ++q) {
                if (q == s1) continue;
                ok = items[size_t(q)].known && (q > s1 || !touches(items[size_t(s1)], items[size_t(q)], hr.lo, hr.hi)) &&
                     (q == p || !touches(items[s2], items[size_t(q)], hr.lo, hr.hi));
            }
            // stage 2 writes `rotated` while the projection still reads its input and its weights
            if (ok && relu2)
                for (const Access& x : items[size_t(p)].acc)
                    ok = ok && (x.write || reinterpret_cast<uintptr_t>(b.rotated) < x.r.lo || reinterpret_cast<uintptr_t>(b.rotated) >= x.r.hi);
        }
        if (ok && relu2) {
            using A = ProducerArgs;
            void* const* pa = args(p);
            const auto num = [&](int i) { return static_cast<size_t>(*static_cast<const int*>(pa[i])); };
            const uintptr_t part_lo = reinterpret_cast<uintptr_t>(*static_cast<void* const*>(pa[A::partials]));
            const uintptr_t part_n = num(A::k_grid) * num(A::M) * num(A::N) * sizeof(float);
            const uintptr_t rot_lo = reinterpret_cast<uintptr_t>(b.rotated), rot_n = static_cast<uintptr_t>(b.M) * b.dim * sizeof(uint16_t);
            if (part_lo < rot_lo + rot_n && rot_lo < part_lo + part_n) {
                const uintptr_t to = (rot_lo + rot_n + 255u) & ~uintptr_t(255u);
                Region r;
                // The input of the projection cannot lie there, it would be in the same buffer as `rotated`.
                ok = region(b.rotated, r) && to + part_n <= r.hi && part_lo >= r.lo && part_lo < r.hi &&
                     !still_needed(items, static_cast<size_t>(p), r, to + part_n);
                f.partials = reinterpret_cast<float*>(to);
            }
        }
        if (ok) { f.projection = p; used[size_t(p)] = 1; }
        else f.partials = nullptr;
        out.push_back(f);
    }
    return out;
}

// The new list. origin[i] = index of new item i in `items`. `window` returns the region of a stage-1 buffer.
template <typename Window>
std::vector<PlanItem> apply_lora(const std::vector<PlanItem>& items, const std::vector<LoraPart>& part, const std::vector<LoraFusion>& fusions,
                                 std::vector<int>& origin, Window&& window) {
    std::vector<int> role(items.size(), 0), of(items.size(), -1); // 1 stage 1, 2 stage 2, 3 projection
    for (size_t k = 0; k < fusions.size(); ++k) {
        const LoraFusion& f = fusions[k];
        role[size_t(f.stage1)] = 1; of[size_t(f.stage1)] = static_cast<int>(k);
        role[size_t(f.stage2)] = 2; of[size_t(f.stage2)] = static_cast<int>(k);
        if (f.projection >= 0) { role[size_t(f.projection)] = 3; of[size_t(f.projection)] = static_cast<int>(k); }
    }
    const auto moved = [&](PlanItem it, size_t i, const LoraFusion& f) { // same kernel, other buffer for h
        const uintptr_t h = reinterpret_cast<uintptr_t>(part[i].h);
        for (Access& a : it.acc) if (h >= a.r.lo && h < a.r.hi) a.r = window(f.window);
        return it;
    };
    std::vector<PlanItem> out;
    origin.clear();
    const auto push = [&](PlanItem it, size_t i) { out.push_back(std::move(it)); origin.push_back(static_cast<int>(i)); return static_cast<int>(out.size()) - 1; };
    for (size_t i = 0; i < items.size(); ++i) {
        if (role[i] == 0) { push(items[i], i); continue; }
        const LoraFusion& f = fusions[size_t(of[i])];
        if (f.projection < 0) { push(moved(items[i], i, f), i); continue; }
        if (role[i] != 3) continue; // stage 1 goes in front of the projection, stage 2 into it
        PlanItem first = moved(items[size_t(f.stage1)], size_t(f.stage1), f);
        first.threads = 0; // small, and its results are wanted early: first in its level
        first.light = true;
        const int s1 = push(std::move(first), size_t(f.stage1));
        PlanItem p = items[i];
        const PlanItem tail = moved(items[size_t(f.stage2)], size_t(f.stage2), f);
        const Region hr = window(f.window);
        for (Access a : tail.acc) {
            a.soft = !a.write && a.r.lo == hr.lo; // the counters make sure that stage 1 is complete when the tail runs
            p.acc.push_back(a);
        }
        p.soft_lora = s1;
        push(std::move(p), i);
    }
    return out;
}

inline LoraTail make_lora(const LoraPart& s1, const LoraPart& s2, uint32_t* arrivals, uint32_t* groups_done, float* h) {
    LoraTail t;
    t.arrivals = arrivals;
    t.groups_done = groups_done;
    for (int i = 0; i < 3; ++i) t.table[i] = s1.table[i];
    t.x = s1.x;
    t.h = h;
    t.y = s2.y;
    t.w2_suh = s2.w2_suh;
    t.rotated = s2.rotated;
    t.phase = s1.phase;
    t.clamp = s2.clamp;
    t.slot = s1.slot;
    t.M = s1.M;
    t.in_dim = s1.dim;
    t.out_dim = s2.dim;
    t.stride = s1.stride;
    t.kind = s1.kind | s2.kind;
    t.groups = lora_stage1_groups(t.kind, t.stride);
    return t;
}

} // namespace hf::any_order
