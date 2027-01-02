// Native-Linux pack / A: HIP side of include/graph_any_order.hpp.
//
// The linker redirects hipLaunchKernel & co. to the __wrap_ functions below (-Wl,--wrap=..., see CMakeLists).
// Outside an any_order::Scope they are plain forwards.
//
// One ROCm detail decides correctness: a copy, a memset, an event or the end of the graph waits only for the
// LAST packet in the queue. If that packet had no barrier bit, an earlier kernel could still be running. So
// before each of these the wrapper launches an empty kernel WITH barrier if the last kernel had none.
//
// NEFON_GRAPH_LEVEL_ORDER=1 goes one step further. When the capture ends, the recorded kernels are sorted into dependency
// levels (plan_levels) and captured a second time in that order. The arguments come from the first graph's nodes, which
// own a copy of them. Anything unusual (event, host function, unknown node) keeps the first graph.
#include "graph_any_order.hpp"
#include "nemochonk_w111_b4_turbo.hpp"

#if defined(NEFON_USE_HIP) && defined(__HIP_PLATFORM_AMD__)

#include <cuda_runtime.h>
#include <cxxabi.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>

#include "env_compat.hpp"
#include "graph_lora_fusion.hpp"
#include "graph_tail_fusion.hpp"
#include "lora_rows.cuh"

__global__ void nefon_any_order_fence_kernel() {}
// Native-Linux pack / J: one counter per fused residual update, zero between uses. Two updates never overlap, both write the
// streams, so 64 are plenty.
__device__ uint32_t g_tail_arrivals[64] = {};
// Wave-82 Patch-J G1: immutable 40-byte decensor descriptors paired with their arrival counter (zero-ABI route).
// Content-addressed by exact (dirs, taus, layer_w, mode_s, K, threshold_scale) tuple so different graphs never alias.
__device__ hf::WideResTailSlot g_tail_dec_slots[64] = {};

// Native-Linux pack / L: one window per LoRA target, used in turn. Counters are zero between uses, [kLoraTailMaxBlocks] counts the
// workgroups of stage 1. Sized for B=4 M<=16 (384 KiB static BSS).
__device__ uint32_t g_lora_counters[hf::any_order::kLoraWindows][128] = {};
__device__ float g_lora_h[hf::any_order::kLoraWindows][hf::any_order::kLoraWindowFloatsB4];
static_assert(hf::kLoraTailMaxBlocks < 128);

// Stage 1 with all its loads issued at once, and the part of stage 2 that is left when the projection was faster.
enum : int {
    kS1Bf16Wide, kS1Bf16Rows1, kS1Bf16Rows4, kS1Bf16Rows8, kS1Bf16Rows16,
    kS1Int8Rows1, kS1Int8Rows4, kS1Int8Rows8, kS1Int8Rows16
};
template <int V>
__global__ __launch_bounds__(256) void nefon_lora_stage1_kernel(hf::LoraTail lora, hf::WideResTail next) {
    const int group = blockIdx.x;
    if constexpr (V == kS1Bf16Wide) hf::lora_rows::stage1_bf16<true, 1, 4>(lora, group);
    else if constexpr (V == kS1Bf16Rows1) hf::lora_rows::stage1_bf16<false, 1, 4>(lora, group);
    else if constexpr (V == kS1Bf16Rows4) hf::lora_rows::stage1_bf16<false, 4, 2>(lora, group);
    else if constexpr (V == kS1Bf16Rows8) hf::lora_rows::stage1_bf16<false, 8, 1>(lora, group);
    else if constexpr (V == kS1Bf16Rows16) {
        for (int mb = 0; mb < lora.M; mb += 8) {
            hf::lora_rows::stage1_bf16<false, 8, 1>(lora, group, mb);
            if (mb + 8 < lora.M) __syncthreads();
        }
    } else if constexpr (V == kS1Int8Rows1) hf::lora_rows::stage1_int8<1, 3>(lora, group);
    else if constexpr (V == kS1Int8Rows4) hf::lora_rows::stage1_int8<4, 3>(lora, group);
    else if constexpr (V == kS1Int8Rows8) hf::lora_rows::stage1_int8<8, 1>(lora, group);
    else {
        for (int mb = 0; mb < lora.M; mb += 8) {
            hf::lora_rows::stage1_int8<8, 1>(lora, group, mb);
            if (mb + 8 < lora.M) __syncthreads();
        }
    }
    hf::lora_rows::finish_stage1<(V >= kS1Int8Rows1) ? 1 : 0>(lora, 0, next, sizeof(hf::LoraTail));
}

extern "C" {
hipError_t __real_hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
hipError_t __real_hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t __real_hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
hipError_t __real_hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int);
hipError_t __real_hipLaunchHostFunc(hipStream_t, hipHostFn_t, void*);
hipError_t __real_hipStreamEndCapture(hipStream_t, hipGraph_t*);
}
static_assert(sizeof(hipKernelNodeParams) >= sizeof(void*) * 4, "hipKernelNodeParams layout");

namespace hf::any_order {
namespace {

struct Recorded {
    enum Kind : uint8_t { Kernel, Fence, Copy, Set } kind = Kernel;
    const void* fn = nullptr;       // kernel
    dim3 grid{}, block{};
    size_t bytes = 0;               // dynamic LDS of a kernel, or size of a copy / memset
    void* dst = nullptr;            // copy, memset
    const void* src = nullptr;
    int arg = 0;                    // copy kind or memset value, or the counter bank the engine chose for a kernel
    TailRole role = TailRole::None; // kernel
    TailUpdateKind update_kind = TailUpdateKind::None; // Wave-82 Patch-J G1/G2
    bool has_out1 = false;
    bool has_out2 = false;
    bool has_mode_stride = false;
    ProducerCaps caps{};            // W80A P0-1: compiled HAS_TAIL / HAS_LORA flags
    const LoraLayout* lora = nullptr;
    uint8_t queue_tag = 0u;         // Wave-92 T3: thread-local ScopedQueueTag captured at launch time
};
// What a kernel gets instead of its own arguments. nullptr = no change.
struct Change {
    const void* fn = nullptr;       // optional replacement kernel (Wave-82 Patch-J G1 decensor variant)
    WideResTail* tail = nullptr;    // projection
    LoraTail* lora = nullptr;       // projection, or a stage-1 kernel that is replaced
    float* partials = nullptr;      // projection
    float* h = nullptr;             // LoRA kernel that stays, at h_arg
    int h_arg = -1;
};
// Argument list with another counter bank and the changes above. Points into `args`, so use it before those go away.
struct BankArgs {
    std::vector<void*> v;
    int bank = 0;
    float *partials = nullptr, *h = nullptr;
    void** with(const Signature& s, void** args, int b, const Change& c = {}) {
        if (s.bank_arg < 0 && !c.h) return args;
        v.assign(args, args + s.args.size());
        if (s.bank_arg >= 0) {
            bank = b;
            v[static_cast<size_t>(s.bank_arg)] = &bank;
        }
        if (c.tail) v[ProducerArgs::tail] = c.tail;
        if (c.lora) v[ProducerArgs::lora] = c.lora;
        if (c.partials) { partials = c.partials; v[ProducerArgs::partials] = &partials; }
        if (c.h) { h = c.h; v[static_cast<size_t>(c.h_arg)] = &h; }
        return v.data();
    }
};
const void* stage1_kernel(const LoraTail& t) {
#define NEFON_S1(V) reinterpret_cast<const void*>(&nefon_lora_stage1_kernel<V>)
    if (t.kind & LoraTail::Int8) {
        return t.M == 1 ? NEFON_S1(kS1Int8Rows1)
             : t.M <= 4 ? NEFON_S1(kS1Int8Rows4)
             : t.M <= 8 ? NEFON_S1(kS1Int8Rows8)
                        : NEFON_S1(kS1Int8Rows16);
    }
    if (t.kind & LoraTail::Wide) return NEFON_S1(kS1Bf16Wide);
    return t.M == 1 ? NEFON_S1(kS1Bf16Rows1)
         : t.M <= 4 ? NEFON_S1(kS1Bf16Rows4)
         : t.M <= 8 ? NEFON_S1(kS1Bf16Rows8)
                    : NEFON_S1(kS1Bf16Rows16);
#undef NEFON_S1
}
struct Capture {
    hipStream_t stream = nullptr;
    Group group;
    std::vector<Access> acc;
    bool last_elided = false;
    bool sortable = false;          // level order requested and nothing seen that forbids it
    std::vector<Recorded> rec;
    std::vector<PlanItem> items;    // one per entry of rec that is not a fence
    int unknown = 0;                // kernels whose buffers the parameter list does not tell. Nothing moves across them
    const void* unknown_fn = nullptr;
    ExportedGraphPlan* export_out = nullptr; // opt-in Frontier-1 AQL bridge sink (nullptr = zero overhead)
    KernargSnapshotFn snapshot_fn;
};

std::atomic<int> g_active{0};
std::mutex g_mu;
std::unordered_map<hipStream_t, std::unique_ptr<Capture>> g_caps;
struct Known {
    Signature sig;
    TailRole role = TailRole::None;
    TailUpdateKind update_kind = TailUpdateKind::None;
    bool has_out1 = false;
    bool has_out2 = false;
    bool has_mode_stride = false;
    ProducerCaps caps{};
    const LoraLayout* lora = nullptr;
    std::string mangled;
    std::string demangled;
};
std::unordered_map<const void*, Known> g_sigs;
std::unordered_map<const void*, const void*> g_decensor_variants;
WideResDecensorDesc g_dec_slot_host[64] = {};
size_t g_dec_slot_count = 0;
Stats g_stats;
thread_local bool t_bypass = false;
thread_local uint8_t t_queue_tag = 0u;

bool env_on(const char* name) {
    const char* e = hf::env::get(name);
    return e && e[0] && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
}
bool level_order() {
    static const bool on = env_on("NEFON_GRAPH_LEVEL_ORDER");
    return on;
}
bool tail_fusion() {
    static const bool on = level_order() && env_on("NEFON_GRAPH_TAIL_FUSION");
    return on;
}
bool tail_fusion_w82_gaps() {
    static const bool on = tail_fusion() && env_on("NEFON_GRAPH_TAIL_FUSION_W82_GAPS");
    return on;
}
bool tail_decensor() {
    static const bool on = tail_fusion() && (env_on("NEFON_GRAPH_TAIL_DECENSOR") || env_on("NEFON_GRAPH_TAIL_FUSION_W82_GAPS"));
    return on;
}
// Caller holds g_mu. Returns slot in [0, 63], or -1 if table is full or device copy fails (caller fails closed).
int resolve_decensor_slot_locked(WideResTailSlot* dev_slots, const WideResDecensorDesc& desc) {
    for (size_t i = 0; i < g_dec_slot_count; ++i) {
        const WideResDecensorDesc& e = g_dec_slot_host[i];
        if (e.dirs == desc.dirs && e.taus == desc.taus && e.layer_w == desc.layer_w &&
            e.mode_s == desc.mode_s && e.K == desc.K &&
            std::memcmp(&e.threshold_scale, &desc.threshold_scale, sizeof(float)) == 0) {
            return static_cast<int>(i);
        }
    }
    if (g_dec_slot_count >= 64) return -1;
    const size_t slot = g_dec_slot_count;
    void* dst = reinterpret_cast<char*>(dev_slots + slot) + offsetof(WideResTailSlot, dec);
    if (hipMemcpy(dst, &desc, sizeof(desc), hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    g_dec_slot_host[slot] = desc;
    ++g_dec_slot_count;
    return static_cast<int>(slot);
}
bool lora_tail() {
    static const bool on = tail_fusion() && env_on("NEFON_GRAPH_LORA_TAIL");
    return on;
}
bool tail_fusion_argmax_level() {
    static const bool on = []() {
        const char* e = hf::env::get("NEFON_TAIL_FUSION_ARGMAX_LEVEL");
        if (!e || !e[0]) return true;
        return !(e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F');
    }();
    return on;
}
int max_group() {
    static const int v = []() {
        const char* e = hf::env::get("NEFON_GRAPH_ANY_ORDER_MAX");
        return (e && e[0]) ? std::clamp(std::atoi(e), 1, kMaxGroup) : 4;
    }();
    return v;
}
bool enabled() {
    static const bool on = env_on("NEFON_GRAPH_ANY_ORDER") || level_order();
    return on;
}
bool w363_known() {
    static const bool on = []() {
        const char* e = hf::env::get("NEFON_GRAPH_W363_KNOWN");
        if (!e || !e[0]) return true;
        return !(e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F');
    }();
    return on;
}
bool mtp_known() {
    static const bool on = env_on("NEFON_GRAPH_MTP_KNOWN");
    return on;
}
bool trunk_scratch_narrow() {
    static const bool on = env_on("NEFON_GRAPH_TRUNK_SCRATCH_NARROW");
    return on;
}

const Known& known_kernel(const void* fn, hipStream_t s) {
    auto it = g_sigs.find(fn);
    if (it != g_sigs.end()) return it->second;
    Known k;
    k.sig.opaque = true;
    if (const char* name = hipKernelNameRefByPtr(fn, s); name && name[0]) {
        k.mangled = name;
        int st = 0;
        char* dem = abi::__cxa_demangle(name, nullptr, nullptr, &st);
        if (st == 0 && dem) {
            k.demangled = dem;
            k.sig = parse_signature(dem);
            const TailMatch tm = tail_match_ex(dem, k.sig, tail_fusion_w82_gaps(), tail_decensor());
            k.role = tm.role;
            k.update_kind = tm.update_kind;
            k.has_out1 = tm.has_out1;
            k.has_out2 = tm.has_out2;
            k.has_mode_stride = tm.has_mode_stride;
            k.caps = tail_producer_caps(dem, k.sig);
            k.lora = lora_layout(dem, k.sig);
        }
        std::free(dem);
    }
    return g_sigs.emplace(fn, std::move(k)).first->second;
}
const Signature& signature_of(const void* fn, hipStream_t s) { return known_kernel(fn, s).sig; }

bool resolve(const void* p, Region& out) {
    if (RegionTable::arena().find(p, out)) return true;
    hipDeviceptr_t base{};
    size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, reinterpret_cast<hipDeviceptr_t>(const_cast<void*>(p))) != hipSuccess ||
        size == 0) {
        (void)hipGetLastError();
        return false;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    out = Region{lo, lo + size};
    return true;
}

// Call with g_mu held.
void fence_locked(Capture& c) {
    if (c.last_elided) {
        t_bypass = true;
        nefon_any_order_fence_kernel<<<1, 1, 0, c.stream>>>();
        t_bypass = false;
        c.last_elided = false;
        ++g_stats.fences;
        if (c.sortable) c.rec.push_back(Recorded{Recorded::Fence});
    }
    c.group.close();
}
// `what` describes a copy or memset that can be captured again. nullptr: the graph keeps its launch order.
void before_other_command(hipStream_t s, const Recorded* what = nullptr) {
    if (g_active.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_caps.find(s);
    if (it == g_caps.end()) return;
    fence_locked(*it->second);
    if (!it->second->sortable) return;
    if (!what) { it->second->sortable = false; return; }
    it->second->rec.push_back(*what);
    PlanItem item{{}, /*known=*/false, 0}; // nothing moves across it, the buffers only say what is still needed
    for (const auto& [p, write] : {std::pair<const void*, bool>{what->src, false}, {what->dst, true}})
        if (Region r; p && resolve(p, r)) item.acc.push_back({r, write, false, reinterpret_cast<uintptr_t>(p)});
    it->second->items.push_back(std::move(item));
}

// Captures the kernels of `g` again in level order. Returns nullptr if anything does not fit: the caller keeps `g`.
hipGraph_t sorted_copy(const Capture& c, hipGraph_t g, int width, LevelPlan& plan, size_t& fused, size_t& loras_fused) {
    size_t n = 0;
    // Wave-111C: lower threshold from 4 -> 2 so 2- and 3-kernel segmented V4/Pro7 graphs
    // (e.g. 16x m=2,3 Pre-Pro7 routed_down + router_gate + dsa_wq, Mid-MoE, Post-Pro7-Light)
    // still get NEFON_GRAPH_LEVEL_ORDER parallel scheduling & NEFON_GRAPH_TAIL_FUSION.
    if (c.items.size() < 2 || hipGraphGetNodes(g, nullptr, &n) != hipSuccess || n != c.rec.size()) return nullptr;
    std::vector<hipGraphNode_t> nodes(n);
    if (hipGraphGetNodes(g, nodes.data(), &n) != hipSuccess || n != c.rec.size()) return nullptr;
    struct Item { const Recorded* r; hipKernelNodeParams p; };
    std::vector<Item> list;
    list.reserve(c.items.size());
    for (size_t i = 0; i < n; ++i) { // a captured single-stream graph is a chain: node i is the i-th recorded command
        const Recorded& r = c.rec[i];
        hipGraphNodeType t{};
        hipGraphNode_t before[2] = {};
        size_t deps = 2;
        if (hipGraphNodeGetType(nodes[i], &t) != hipSuccess || hipGraphNodeGetDependencies(nodes[i], before, &deps) != hipSuccess) return nullptr;
        if (i == 0 ? deps != 0 : (deps != 1 || before[0] != nodes[i - 1])) return nullptr;
        const bool kernel = r.kind == Recorded::Kernel || r.kind == Recorded::Fence;
        if (kernel != (t == hipGraphNodeTypeKernel)) return nullptr;
        if (r.kind == Recorded::Fence) continue;
        Item it{&r, {}};
        if (kernel) {
            if (hipGraphKernelNodeGetParams(nodes[i], &it.p) != hipSuccess || it.p.kernelParams == nullptr) return nullptr;
            const auto same = [](const dim3& a, const dim3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
            if (it.p.func != r.fn || !same(it.p.gridDim, r.grid) || !same(it.p.blockDim, r.block)) return nullptr;
        }
        list.push_back(it);
    }
    if (list.size() != c.items.size()) return nullptr;

    std::vector<Change> change(list.size());
    std::vector<uint8_t> stage1(list.size(), 0);      // replaced by nefon_lora_stage1_kernel
    std::vector<int> stage1_of(list.size(), -1);      // projection -> its stage 1
    std::vector<TailInfo> info(list.size());
    if (tail_fusion() || lora_tail())
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i].r->role != TailRole::None) {
                info[i] = tail_info(list[i].r->role, list[i].p.kernelParams,
                                    list[i].r->update_kind, list[i].r->has_out1, list[i].r->has_out2);
                if (info[i].role == TailRole::Producer) {
                    const bool single_z = tail_producer_grid_safe(list[i].r->grid.z);
                    info[i].has_tail = list[i].r->caps.has_tail && single_z;
                    info[i].has_lora = list[i].r->caps.has_lora && single_z;
                }
            }
    std::vector<PlanItem> work = c.items;
    std::vector<int> at(list.size());                 // work[i] is list[at[i]]
    for (size_t i = 0; i < at.size(); ++i) at[i] = static_cast<int>(i);
    std::vector<LoraTail> loras;                      // reserved below, kernels point into both while they are captured
    std::vector<WideResTail> tails;
    fused = loras_fused = 0;

    // LoRA stage 2 as the tail of the projection, stage 1 beside it.
    uint32_t* lora_counters = nullptr;
    float* lora_h = nullptr;
    if (lora_tail() && hipGetSymbolAddress(reinterpret_cast<void**>(&lora_counters), HIP_SYMBOL(g_lora_counters)) == hipSuccess && lora_counters &&
        hipGetSymbolAddress(reinterpret_cast<void**>(&lora_h), HIP_SYMBOL(g_lora_h)) == hipSuccess && lora_h) {
        const bool b4_lora_m16 = hf::nemochonk::w111::b4_m16_splitk_enabled();
        const int lora_max_rows = b4_lora_m16 ? hf::kLoraTailB4MaxRows : hf::kLoraTailMaxRows;
        const size_t lora_win_floats = b4_lora_m16 ? kLoraWindowFloatsB4 : kLoraWindowFloats;
        std::vector<LoraPart> part(list.size());
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i].r->lora) part[i] = lora_part(list[i].r->lora, list[i].p.kernelParams, lora_max_rows);
        const auto args_of = [&](int i) -> void* const* { return list[static_cast<size_t>(i)].p.kernelParams; };
        const std::vector<LoraFusion> fusions = find_lora(work, info, part, args_of, resolve);
        const auto h_of = [&](int w) { return lora_h + static_cast<size_t>(w) * lora_win_floats; };
        loras.reserve(fusions.size());
        for (const LoraFusion& f : fusions) {
            const size_t a = static_cast<size_t>(f.stage1), b = static_cast<size_t>(f.stage2);
            if (f.projection < 0) {
                change[a].h = change[b].h = h_of(f.window);
                change[a].h_arg = part[a].h_arg;
                change[b].h_arg = part[b].h_arg;
                continue;
            }
            const size_t p = static_cast<size_t>(f.projection);
            uint32_t* const counters = lora_counters + static_cast<size_t>(f.window) * 128;
            LoraTail made = make_lora(part[a], part[b], counters, counters + kLoraTailMaxBlocks, h_of(f.window));
            // W89-T4 P2 guard: never fuse a zero-row or zero-group stage1 kernel.
            if (made.M < 1 || made.groups < 1) continue;
            made.kind |= static_cast<const LoraTail*>(args_of(f.projection)[ProducerArgs::lora])->kind & LoraTail::InOrder;
            loras.push_back(made);
            change[p].lora = change[a].lora = &loras.back();
            change[p].partials = f.partials;
            stage1[a] = 1;
            stage1_of[p] = f.stage1;
        }
        loras_fused = loras.size();
        const auto window = [&](int w) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(h_of(w));
            return Region{lo, lo + lora_win_floats * sizeof(float)};
        };
        work = apply_lora(work, part, fusions, at, window);
    }
    // Residual updates that become the tail of the projection in front of them.
    uint32_t* counters = nullptr;
    std::vector<int> order_of;                        // final item -> index into work
    std::vector<PlanItem> final_items;
    LevelPlan raw_plan;
    if (tail_fusion() && hipGetSymbolAddress(reinterpret_cast<void**>(&counters), HIP_SYMBOL(g_tail_arrivals)) == hipSuccess && counters) {
        WideResTailSlot* dec_slots = nullptr;
        const bool want_dec = tail_decensor();
        const bool have_dec_slots =
            want_dec && hipGetSymbolAddress(reinterpret_cast<void**>(&dec_slots), HIP_SYMBOL(g_tail_dec_slots)) == hipSuccess && dec_slots;
        std::vector<TailInfo> winfo(work.size());
        std::vector<int> dec_slot_of(work.size(), -1);
        for (size_t i = 0; i < work.size(); ++i) {
            if (stage1[static_cast<size_t>(at[i])]) continue;
            const TailInfo& ti = info[static_cast<size_t>(at[i])];
            if (ti.role == TailRole::Update && ti.update_kind == TailUpdateKind::Decensor) {
                if (!have_dec_slots) continue;
                const int slot = resolve_decensor_slot_locked(
                    dec_slots, tail_decensor_desc(list[static_cast<size_t>(at[i])].p.kernelParams));
                if (slot < 0) continue; // fail closed: leave standalone
                dec_slot_of[i] = slot;
            }
            winfo[i] = ti;
        }
        const std::vector<Fusion> raw_fusions = find_tails(work, winfo, tail_fusion_argmax_level());
        std::vector<Fusion> fusions;
        fusions.reserve(raw_fusions.size());
        tails.reserve(raw_fusions.size());
        size_t plain_idx = 0;
        for (const Fusion& f : raw_fusions) {
            const size_t wi = static_cast<size_t>(f.update);
            void* const* uparams = list[static_cast<size_t>(at[wi])].p.kernelParams;
            const TailUpdateKind ukind = winfo[wi].update_kind;
            if (ukind == TailUpdateKind::Decensor) {
                // Only swap to the dedicated HAS_DECENSOR=true variant if EVERY producer in this fusion has one.
                bool all_have_dec = true;
                for (int k : {f.last, f.first}) {
                    if (k < 0) continue;
                    const size_t p = static_cast<size_t>(at[static_cast<size_t>(k)]);
                    if (g_decensor_variants.find(list[p].r->fn) == g_decensor_variants.end()) {
                        all_have_dec = false;
                        break;
                    }
                }
                if (!all_have_dec) continue; // fail closed: leave standalone
                tails.push_back(make_tail_decensor(
                    uparams, &dec_slots[dec_slot_of[wi]].arrivals, f.total,
                    list[static_cast<size_t>(at[wi])].r->has_mode_stride));
            } else if (ukind == TailUpdateKind::WriteOnly) {
                tails.push_back(make_tail_write_only(uparams, counters + (plain_idx++ % 64), f.total));
            } else {
                tails.push_back(make_tail(uparams, counters + (plain_idx++ % 64), f.total));
            }
            fusions.push_back(f);
            for (int k : {f.last, f.first}) {
                if (k < 0) continue;
                const size_t p = static_cast<size_t>(at[static_cast<size_t>(k)]);
                if (ukind == TailUpdateKind::Decensor) change[p].fn = g_decensor_variants.at(list[p].r->fn);
                change[p].tail = &tails.back();
                if (stage1_of[p] >= 0) change[static_cast<size_t>(stage1_of[p])].tail = &tails.back();
            }
        }
        fused = fusions.size();
        final_items = apply_tails(work, winfo, fusions, order_of);
        raw_plan = plan_levels(final_items, width);
        plan = raw_plan;
        for (int& i : plan.order) i = at[static_cast<size_t>(order_of[static_cast<size_t>(i)])];
    } else {
        final_items = std::move(work);
        raw_plan = plan_levels(final_items, width);
        plan = raw_plan;
        for (int& i : plan.order) i = at[static_cast<size_t>(i)];
    }

    // Opt-in Frontier-1 AQL bridge export state (zero allocations when c.export_out == nullptr).
    ExportedGraphPlan exported_tmp;
    std::vector<int> final_to_exec;
    std::vector<Region> moe_regions;
    bool all_packed = true;
    if (c.export_out != nullptr) {
        exported_tmp.sorted = true;
        exported_tmp.fused_tails = fused;
        exported_tmp.fused_loras = loras_fused;
        exported_tmp.level_barriers = raw_plan.levels;
        exported_tmp.nodes.reserve(plan.order.size());
        build_exported_dependency_edges(final_items, raw_plan, &exported_tmp.dep_edges);
        final_to_exec.assign(final_items.size(), -1);
        for (size_t k = 0; k < raw_plan.order.size(); ++k) {
            const int fi = raw_plan.order[k];
            if (fi >= 0 && static_cast<size_t>(fi) < final_to_exec.size()) {
                final_to_exec[static_cast<size_t>(fi)] = static_cast<int>(k);
            }
        }
        moe_regions = RegionTable::arena().affinity_regions(QueueAffinity::RoutedMoE);
    }

    if (hipStreamBeginCapture(c.stream, hipStreamCaptureModeRelaxed) != hipSuccess) { (void)hipGetLastError(); return nullptr; }
    bool ok = true, open = false; // open: the last kernel had no barrier
    uint32_t bank_mask = 0u;      // bitset of counter banks live in the current open wave
    BankArgs ba;
    const auto fence = [&]() {
        if (!open) return;
        t_bypass = true;
        nefon_any_order_fence_kernel<<<1, 1, 0, c.stream>>>();
        t_bypass = false;
        ok = ok && hipPeekAtLastError() == hipSuccess;
        open = false;
    };
    for (size_t k = 0; ok && k < plan.order.size(); ++k) {
        const size_t i = static_cast<size_t>(plan.order[k]);
        const size_t fi = static_cast<size_t>(raw_plan.order[k]);
        const Item& it = list[i];
        const Recorded& r = *it.r;
        if (r.kind == Recorded::Kernel) {
            open = plan.barrier[k] == 0;
            if (!open) bank_mask = 0u;
            const auto launch = [&](const void* fn, const dim3& grid, const dim3& block, void** args, size_t lds) {
                return (open ? hipExtLaunchKernel(fn, grid, block, args, lds, c.stream, nullptr, nullptr, hipExtAnyOrderLaunch)
                             : __real_hipLaunchKernel(fn, grid, block, args, lds, c.stream)) == hipSuccess;
            };
            const auto export_kernel = [&](const void* fn, const dim3& grid, const dim3& block,
                                           void* const* live_args, size_t lds, int bank_used, bool is_s1,
                                           uint8_t eff_barrier) {
                if (c.export_out == nullptr) return;
                const Known& kn = known_kernel(fn, c.stream);
                const PlanItem& pi = final_items[fi];
                ExportedGraphNode node;
                node.kind = ExportedGraphNode::Kind::Kernel;
                node.host_fn = fn;
                node.mangled_name = kn.mangled;
                node.demangled_name = kn.demangled;
                node.grid_x = grid.x; node.grid_y = grid.y; node.grid_z = grid.z;
                node.block_x = block.x; node.block_y = block.y; node.block_z = block.z;
                node.dynamic_lds_bytes = static_cast<uint32_t>(lds);
                node.original_index = static_cast<uint32_t>(i);
                node.level_order_index = static_cast<uint32_t>(k);
                node.level_barrier = eff_barrier;
                node.known_accesses = pi.known;
                node.uses_globals = kn.sig.uses_globals;
                node.is_lora_stage1 = is_s1;
                node.has_fused_tail = (change[i].tail != nullptr);
                node.bank_arg_index = is_s1 ? -1 : kn.sig.bank_arg;
                node.assigned_bank = bank_used;
                node.soft_partner_exec_idx = (pi.soft >= 0 && static_cast<size_t>(pi.soft) < final_to_exec.size())
                                                 ? final_to_exec[static_cast<size_t>(pi.soft)]
                                                 : -1;
                node.soft_lora_exec_idx = (pi.soft_lora >= 0 && static_cast<size_t>(pi.soft_lora) < final_to_exec.size())
                                              ? final_to_exec[static_cast<size_t>(pi.soft_lora)]
                                              : -1;
                node.accesses = pi.acc;
                node.queue_hint = (r.queue_tag == static_cast<uint8_t>(QueueAffinity::MtpTail))
                                      ? QueueAffinity::MtpTail
                                      : (pi.known ? classify_queue_affinity(kn.demangled, pi.acc, moe_regions)
                                                  : QueueAffinity::Main);
                if (!pi.known) exported_tmp.has_unknown_kernels = true;
                if (c.snapshot_fn) {
                    node.kernarg_packed = c.snapshot_fn(node, live_args);
                    if (!node.kernarg_packed) all_packed = false;
                } else {
                    all_packed = false;
                }
                exported_tmp.nodes.push_back(std::move(node));
            };
            if (stage1[i]) {
                LoraTail lora = *change[i].lora;
                WideResTail next = change[i].tail ? *change[i].tail : WideResTail{};
                void* args[] = {&lora, &next};
                const void* s1_fn = stage1_kernel(lora);
                const dim3 s1_grid(static_cast<unsigned>(lora.groups));
                const dim3 s1_block(256);
                export_kernel(s1_fn, s1_grid, s1_block, args, 0, 0, true, open ? 0u : 1u);
                ok = launch(s1_fn, s1_grid, s1_block, args, 0);
            } else {
                const Signature& sig = signature_of(r.fn, c.stream);
                int chosen_bank = r.arg;
                uint8_t eff_barrier = open ? 0u : 1u;
                if (sig.bank_arg >= 0) {
                    chosen_bank = assign_wave_bank(bank_mask, r.arg);
                    if (chosen_bank < 0) {
                        fence();
                        bank_mask = 0u;
                        eff_barrier = 1u;
                        chosen_bank = assign_wave_bank(bank_mask, r.arg);
                    }
                }
                const void* eff_fn = change[i].fn ? change[i].fn : r.fn;
                void** args = ba.with(sig, it.p.kernelParams, chosen_bank, change[i]);
                export_kernel(eff_fn, r.grid, r.block, args, r.bytes, chosen_bank, false, eff_barrier);
                ok = launch(eff_fn, r.grid, r.block, args, r.bytes);
            }
        } else {
            if (c.export_out != nullptr) {
                ExportedGraphNode node;
                node.kind = (r.kind == Recorded::Copy) ? ExportedGraphNode::Kind::Memcpy : ExportedGraphNode::Kind::Memset;
                node.original_index = static_cast<uint32_t>(i);
                node.level_order_index = static_cast<uint32_t>(k);
                node.level_barrier = 1;
                node.known_accesses = false;
                node.accesses = final_items[fi].acc;
                exported_tmp.has_non_kernel_commands = true;
                all_packed = false;
                exported_tmp.nodes.push_back(std::move(node));
            }
            fence();
            ok = ok && (r.kind == Recorded::Copy
                            ? __real_hipMemcpyAsync(r.dst, r.src, r.bytes, static_cast<hipMemcpyKind>(r.arg), c.stream)
                            : __real_hipMemsetAsync(r.dst, r.arg, r.bytes, c.stream)) == hipSuccess;
        }
    }
    fence();
    hipGraph_t out = nullptr;
    if (__real_hipStreamEndCapture(c.stream, &out) != hipSuccess) { (void)hipGetLastError(); return nullptr; }
    if (!ok) {
        (void)hipGetLastError();
        (void)hipGraphDestroy(out);
        return nullptr;
    }
    if (c.export_out != nullptr) {
        exported_tmp.valid = true;
        exported_tmp.all_kernargs_packed = all_packed && !exported_tmp.has_non_kernel_commands && !exported_tmp.nodes.empty();
        *c.export_out = std::move(exported_tmp);
    }
    return out;
}

} // namespace

Scope::Scope(void* stream) : Scope(stream, nullptr, {}) {}
Scope::Scope(void* stream, ExportedGraphPlan* export_out, KernargSnapshotFn snapshot_fn) {
    if (export_out != nullptr) *export_out = ExportedGraphPlan{};
    if (!enabled() || !stream) {
        if (export_out != nullptr) {
            export_out->fallback_reason = "NEFON_GRAPH_ANY_ORDER/NEFON_GRAPH_LEVEL_ORDER disabled or null stream";
        }
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    std::lock_guard<std::mutex> lk(g_mu);
    auto c = std::make_unique<Capture>();
    c->stream = s;
    c->group = Group(max_group());
    c->sortable = level_order();
    c->export_out = export_out;
    c->snapshot_fn = std::move(snapshot_fn);
    if (!g_caps.emplace(s, std::move(c)).second) {
        if (export_out != nullptr) {
            export_out->fallback_reason = "nested any_order::Scope active on stream";
        }
        return; // nested scope: the outer one stays in charge
    }
    stream_ = stream;
    g_active.fetch_add(1, std::memory_order_release);
}
Scope::~Scope() {
    if (!stream_) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_caps.erase(static_cast<hipStream_t>(stream_)) != 0) g_active.fetch_sub(1, std::memory_order_release);
}
ScopedQueueTag::ScopedQueueTag(QueueAffinity tag) noexcept {
    if (tag == QueueAffinity::Main) return;
    prev_ = t_queue_tag;
    t_queue_tag = static_cast<uint8_t>(tag);
    active_ = true;
}
ScopedQueueTag::~ScopedQueueTag() noexcept {
    if (active_) t_queue_tag = prev_;
}
Stats stats() noexcept {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_stats;
}
bool level_order_enabled() noexcept { return level_order(); }
bool lora_tail_enabled() noexcept { return lora_tail(); }
bool trunk_scratch_narrow_enabled() noexcept { return trunk_scratch_narrow(); }
void register_decensor_tail_kernel(const void* base_fn, const void* dec_fn) noexcept {
    if (!base_fn || !dec_fn) return;
    std::lock_guard<std::mutex> lk(g_mu);
    g_decensor_variants[base_fn] = dec_fn;
}

void preload_synthesized_kernels() noexcept {
    // hipFuncGetAttributes makes HIP load this TU's code object into the HSA executable table; the attribute values
    // are discarded. Every stage-1 variant <0..8> is touched so the call stays complete if the fatbin is ever split.
    hipFuncAttributes attr{};
    [&]<int... V>(std::integer_sequence<int, V...>) {
        (..., static_cast<void>(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(&nefon_lora_stage1_kernel<V>))));
    }(std::make_integer_sequence<int, 9>{});
}

} // namespace hf::any_order

using namespace hf::any_order;

extern "C" {

hipError_t __wrap_hipLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args, size_t sh, hipStream_t s) {
    if (g_active.load(std::memory_order_acquire) == 0 || t_bypass)
        return __real_hipLaunchKernel(fn, grid, block, args, sh, s);
    bool elide = false;
    BankArgs ba;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_caps.find(s);
        if (it != g_caps.end()) {
            Capture& c = *it->second;
            const Known& kernel = known_kernel(fn, s);
            const Signature& sig = kernel.sig;
            const int max_narrow_m = hf::nemochonk::w111::b4_m16_splitk_enabled() ? hf::nemochonk::w111::kB4TurboMaxM : 8;
            const bool known = collect_accesses(sig, args, resolve, c.acc, w363_known(), kernel.demangled, mtp_known(), trunk_scratch_narrow(), max_narrow_m);
            const int own_bank = sig.bank_arg >= 0 ? *static_cast<const int*>(args[sig.bank_arg]) : 0;
            elide = c.group.admit(c.acc, known);
            int chosen_bank = own_bank;
            if (sig.bank_arg >= 0) {
                chosen_bank = c.group.claim_bank(own_bank);
                if (chosen_bank < 0) {
                    c.group.close();
                    (void)c.group.admit(c.acc, known);
                    elide = false;
                    chosen_bank = c.group.claim_bank(own_bank);
                }
                if (elide || chosen_bank != own_bank) args = ba.with(sig, args, chosen_bank);
            }
            c.last_elided = elide;
            ++g_stats.kernels;
            g_stats.elided += elide ? 1 : 0;
            g_stats.unknown += known ? 0 : 1;
            if (!known) { ++c.unknown; c.unknown_fn = fn; }
            if (c.sortable) {
                c.rec.push_back(Recorded{Recorded::Kernel, fn, grid, block, sh, nullptr, nullptr, chosen_bank,
                                         kernel.role, kernel.update_kind, kernel.has_out1, kernel.has_out2,
                                         kernel.has_mode_stride, kernel.caps, kernel.lora, t_queue_tag});
                c.items.push_back(PlanItem{known ? c.acc : std::vector<Access>{}, known,
                                           uint64_t(grid.x) * grid.y * grid.z * block.x * block.y * block.z});
            }
        }
    }
    return elide ? hipExtLaunchKernel(fn, grid, block, args, sh, s, nullptr, nullptr, hipExtAnyOrderLaunch)
                 : __real_hipLaunchKernel(fn, grid, block, args, sh, s);
}
hipError_t __wrap_hipMemcpyAsync(void* d, const void* src, size_t n, hipMemcpyKind k, hipStream_t s) {
    const Recorded r{Recorded::Copy, nullptr, {}, {}, n, d, src, static_cast<int>(k)};
    before_other_command(s, &r);
    return __real_hipMemcpyAsync(d, src, n, k, s);
}
hipError_t __wrap_hipMemsetAsync(void* d, int v, size_t n, hipStream_t s) {
    const Recorded r{Recorded::Set, nullptr, {}, {}, n, d, nullptr, v};
    before_other_command(s, &r);
    return __real_hipMemsetAsync(d, v, n, s);
}
hipError_t __wrap_hipEventRecord(hipEvent_t e, hipStream_t s) {
    before_other_command(s);
    return __real_hipEventRecord(e, s);
}
hipError_t __wrap_hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned int f) {
    before_other_command(s);
    return __real_hipStreamWaitEvent(s, e, f);
}
hipError_t __wrap_hipLaunchHostFunc(hipStream_t s, hipHostFn_t f, void* u) {
    before_other_command(s);
    return __real_hipLaunchHostFunc(s, f, u);
}
hipError_t __wrap_hipStreamEndCapture(hipStream_t s, hipGraph_t* g) {
    if (g_active.load(std::memory_order_acquire) == 0) return __real_hipStreamEndCapture(s, g);
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_caps.find(s);
    if (it != g_caps.end()) fence_locked(*it->second);
    const hipError_t e = __real_hipStreamEndCapture(s, g);
    if (e != hipSuccess || it == g_caps.end() || !level_order()) return e;
    Capture& c = *it->second;
    LevelPlan plan;
    size_t fused = 0, loras = 0;
    hipGraph_t sorted = c.sortable ? sorted_copy(c, *g, max_group(), plan, fused, loras) : nullptr;
    if (sorted) {
        (void)hipGraphDestroy(*g);
        *g = sorted;
        ++g_stats.reordered_graphs;
        g_stats.fused_tails += fused;
        g_stats.fused_loras += loras;
    } else {
        ++g_stats.kept_graphs;
        if (c.export_out != nullptr && !c.export_out->valid && c.export_out->fallback_reason.empty()) {
            c.export_out->fallback_reason = c.sortable ? "sorted_copy failed; original hipGraph kept"
                                                       : "graph contains non-sortable command (event/hostFunc)";
        }
    }
    if (g_stats.reordered_graphs + g_stats.kept_graphs <= 24) {
        std::fprintf(stderr, "[nemochonk] NEFON_GRAPH_LEVEL_ORDER: %zu commands, %s, %d barriers, %zu residual updates and %zu LoRA targets fused\n",
                     c.items.size(), sorted ? "sorted into levels" : "launch order kept", sorted ? plan.levels : -1, fused, loras);
        if (c.unknown > 0) {
            const char* name = hipKernelNameRefByPtr(c.unknown_fn, s);
            std::fprintf(stderr, "[nemochonk] NEFON_GRAPH_LEVEL_ORDER: %d kernels with unknown buffers run alone, for example %s\n", c.unknown, name ? name : "?");
        }
    }
    c.rec.clear();
    c.items.clear();
    return e;
}

} // extern "C"

#else // CUDA or CPU-only build: the analysis never runs

namespace hf::any_order {
Scope::Scope(void*) {}
Scope::Scope(void*, ExportedGraphPlan* export_out, KernargSnapshotFn) {
    if (export_out != nullptr) {
        *export_out = ExportedGraphPlan{};
        export_out->fallback_reason = "CPU-only build without HIP any_order wrappers";
    }
}
Scope::~Scope() = default;
ScopedQueueTag::ScopedQueueTag(QueueAffinity) noexcept {}
ScopedQueueTag::~ScopedQueueTag() noexcept {}
Stats stats() noexcept { return {}; }
bool level_order_enabled() noexcept { return false; }
bool lora_tail_enabled() noexcept { return false; }
bool trunk_scratch_narrow_enabled() noexcept { return false; }
} // namespace hf::any_order

#endif
