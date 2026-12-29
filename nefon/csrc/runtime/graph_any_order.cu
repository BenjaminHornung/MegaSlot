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

#if defined(NEFON_USE_HIP) && defined(__HIP_PLATFORM_AMD__)

#include <cuda_runtime.h>
#include <cxxabi.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>

#include "env_compat.hpp"
#include "graph_tail_fusion.hpp"

__global__ void nefon_any_order_fence_kernel() {}
// Native-Linux pack / J: one counter per fused residual update, zero between uses. Two updates never overlap, both write the
// streams, so 64 are plenty.
__device__ uint32_t g_tail_arrivals[64] = {};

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
};
// Argument list with another counter bank. Points into `args`, so use it before those go away.
struct BankArgs {
    std::vector<void*> v;
    int bank = 0;
    void** with(const Signature& s, void** args, int b, WideResTail* tail = nullptr) {
        if (s.bank_arg < 0) return args;
        v.assign(args, args + s.args.size());
        bank = b;
        v[static_cast<size_t>(s.bank_arg)] = &bank;
        if (tail) v[ProducerArgs::tail] = tail;
        return v.data();
    }
};
struct Capture {
    hipStream_t stream = nullptr;
    Group group;
    std::vector<Access> acc;
    bool last_elided = false;
    bool sortable = false;          // level order requested and nothing seen that forbids it
    std::vector<Recorded> rec;
    std::vector<PlanItem> items;    // one per entry of rec that is not a fence
};

std::atomic<int> g_active{0};
std::mutex g_mu;
std::unordered_map<hipStream_t, std::unique_ptr<Capture>> g_caps;
struct Known { Signature sig; TailRole role = TailRole::None; };
std::unordered_map<const void*, Known> g_sigs;
Stats g_stats;
thread_local bool t_bypass = false;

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

const Known& known_kernel(const void* fn, hipStream_t s) {
    auto it = g_sigs.find(fn);
    if (it != g_sigs.end()) return it->second;
    Known k;
    k.sig.opaque = true;
    if (const char* name = hipKernelNameRefByPtr(fn, s); name && name[0]) {
        int st = 0;
        char* dem = abi::__cxa_demangle(name, nullptr, nullptr, &st);
        if (st == 0 && dem) {
            k.sig = parse_signature(dem);
            k.role = tail_role(dem, k.sig);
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
    it->second->items.push_back(PlanItem{{}, /*known=*/false, 0});
}

// Captures the kernels of `g` again in level order. Returns nullptr if anything does not fit: the caller keeps `g`.
hipGraph_t sorted_copy(const Capture& c, hipGraph_t g, int width, LevelPlan& plan, size_t& fused) {
    size_t n = 0;
    if (c.items.size() < 4 || hipGraphGetNodes(g, nullptr, &n) != hipSuccess || n != c.rec.size()) return nullptr;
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
    // Residual updates that become the tail of the projection in front of them.
    std::vector<int> origin;
    std::vector<WideResTail> tails;                   // reserved below, kernels point into it while they are captured
    std::vector<WideResTail*> tail_of(list.size(), nullptr);
    uint32_t* counters = nullptr;
    fused = 0;
    if (tail_fusion() && hipGetSymbolAddress(reinterpret_cast<void**>(&counters), HIP_SYMBOL(g_tail_arrivals)) == hipSuccess && counters) {
        std::vector<TailInfo> info(list.size());
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i].r->role != TailRole::None) info[i] = tail_info(list[i].r->role, list[i].p.kernelParams);
        const std::vector<Fusion> fusions = find_tails(c.items, info, tail_fusion_argmax_level());
        tails.reserve(fusions.size());
        for (const Fusion& f : fusions) {
            tails.push_back(make_tail(list[static_cast<size_t>(f.update)].p.kernelParams, counters + tails.size() % 64, f.total));
            tail_of[static_cast<size_t>(f.last)] = &tails.back();
            if (f.first >= 0) tail_of[static_cast<size_t>(f.first)] = &tails.back();
        }
        fused = fusions.size();
        plan = plan_levels(apply_tails(c.items, info, fusions, origin), width);
        for (int& i : plan.order) i = origin[static_cast<size_t>(i)];
    } else {
        plan = plan_levels(c.items, width);
    }
    if (hipStreamBeginCapture(c.stream, hipStreamCaptureModeRelaxed) != hipSuccess) { (void)hipGetLastError(); return nullptr; }
    bool ok = true, open = false; // open: the last kernel had no barrier
    int pos = 0;                  // position inside the level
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
        const Item& it = list[static_cast<size_t>(plan.order[k])];
        const Recorded& r = *it.r;
        if (r.kind == Recorded::Kernel) {
            open = plan.barrier[k] == 0;
            pos = open ? pos + 1 : 0;
            void** args = ba.with(signature_of(r.fn, c.stream), it.p.kernelParams, open ? bank_for(pos) : r.arg,
                                  tail_of[static_cast<size_t>(plan.order[k])]);
            ok = (open ? hipExtLaunchKernel(r.fn, r.grid, r.block, args, r.bytes, c.stream, nullptr, nullptr, hipExtAnyOrderLaunch)
                       : __real_hipLaunchKernel(r.fn, r.grid, r.block, args, r.bytes, c.stream)) == hipSuccess;
        } else {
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
    return out;
}

} // namespace

Scope::Scope(void* stream) {
    if (!enabled() || !stream) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    std::lock_guard<std::mutex> lk(g_mu);
    auto c = std::make_unique<Capture>();
    c->stream = s;
    c->group = Group(max_group());
    c->sortable = level_order();
    if (!g_caps.emplace(s, std::move(c)).second) return; // nested scope: the outer one stays in charge
    stream_ = stream;
    g_active.fetch_add(1, std::memory_order_release);
}
Scope::~Scope() {
    if (!stream_) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_caps.erase(static_cast<hipStream_t>(stream_)) != 0) g_active.fetch_sub(1, std::memory_order_release);
}
Stats stats() noexcept {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_stats;
}
bool level_order_enabled() noexcept { return level_order(); }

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
            const bool known = collect_accesses(sig, args, resolve, c.acc, w363_known());
            const int own_bank = sig.bank_arg >= 0 ? *static_cast<const int*>(args[sig.bank_arg]) : 0;
            elide = c.group.admit(c.acc, known);
            if (elide) args = ba.with(sig, args, bank_for(c.group.size() - 1));
            c.last_elided = elide;
            ++g_stats.kernels;
            g_stats.elided += elide ? 1 : 0;
            g_stats.unknown += known ? 0 : 1;
            if (c.sortable) {
                c.rec.push_back(Recorded{Recorded::Kernel, fn, grid, block, sh, nullptr, nullptr, own_bank, kernel.role});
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
    size_t fused = 0;
    hipGraph_t sorted = c.sortable ? sorted_copy(c, *g, max_group(), plan, fused) : nullptr;
    if (sorted) {
        (void)hipGraphDestroy(*g);
        *g = sorted;
        ++g_stats.reordered_graphs;
        g_stats.fused_tails += fused;
    } else ++g_stats.kept_graphs;
    if (g_stats.reordered_graphs + g_stats.kept_graphs <= 24)
        std::fprintf(stderr, "[nemochonk] NEFON_GRAPH_LEVEL_ORDER: %zu commands, %s, %d barriers, %zu residual updates fused\n", c.items.size(),
                     sorted ? "sorted into levels" : "launch order kept", sorted ? plan.levels : -1, fused);
    c.rec.clear();
    c.items.clear();
    return e;
}

} // extern "C"

#else // CUDA or CPU-only build: the analysis never runs

namespace hf::any_order {
Scope::Scope(void*) {}
Scope::~Scope() = default;
Stats stats() noexcept { return {}; }
bool level_order_enabled() noexcept { return false; }
} // namespace hf::any_order

#endif
