// Native-Linux pack / A: HIP side of include/graph_any_order.hpp.
//
// The linker redirects hipLaunchKernel & co. to the __wrap_ functions below (-Wl,--wrap=..., see CMakeLists).
// Outside an any_order::Scope they are plain forwards.
//
// One ROCm detail decides correctness: a copy, a memset, an event or the end of the graph waits only for the
// LAST packet in the queue. If that packet had no barrier bit, an earlier kernel could still be running. So
// before each of these the wrapper launches an empty kernel WITH barrier if the last kernel had none.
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

__global__ void nefon_any_order_fence_kernel() {}

extern "C" {
hipError_t __real_hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
hipError_t __real_hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t __real_hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
hipError_t __real_hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int);
hipError_t __real_hipLaunchHostFunc(hipStream_t, hipHostFn_t, void*);
hipError_t __real_hipStreamEndCapture(hipStream_t, hipGraph_t*);
}

namespace hf::any_order {
namespace {

// Argument list with another counter bank. Points into `args`, so use it before those go away.
struct BankArgs {
    std::vector<void*> v;
    int bank = 0;
    void** with(const Signature& s, void** args, int b) {
        if (s.bank_arg < 0) return args;
        v.assign(args, args + s.args.size());
        bank = b;
        v[static_cast<size_t>(s.bank_arg)] = &bank;
        return v.data();
    }
};
struct Capture {
    hipStream_t stream = nullptr;
    Group group;
    std::vector<Access> acc;
    bool last_elided = false;
};

std::atomic<int> g_active{0};
std::mutex g_mu;
std::unordered_map<hipStream_t, std::unique_ptr<Capture>> g_caps;
std::unordered_map<const void*, Signature> g_sigs;
Stats g_stats;
thread_local bool t_bypass = false;

int max_group() {
    static const int v = []() {
        const char* e = hf::env::get("NEFON_GRAPH_ANY_ORDER_MAX");
        return (e && e[0]) ? std::clamp(std::atoi(e), 1, kMaxGroup) : 4;
    }();
    return v;
}
bool enabled() {
    static const bool on = []() {
        const char* e = hf::env::get("NEFON_GRAPH_ANY_ORDER");
        return e && e[0] && (e[0] == '1' || e[0] == 'y' || e[0] == 'Y' || e[0] == 't' || e[0] == 'T');
    }();
    return on;
}

const Signature& signature_of(const void* fn, hipStream_t s) {
    auto it = g_sigs.find(fn);
    if (it != g_sigs.end()) return it->second;
    Signature sig;
    sig.opaque = true;
    if (const char* name = hipKernelNameRefByPtr(fn, s); name && name[0]) {
        int st = 0;
        char* dem = abi::__cxa_demangle(name, nullptr, nullptr, &st);
        if (st == 0 && dem) sig = parse_signature(dem);
        std::free(dem);
    }
    return g_sigs.emplace(fn, std::move(sig)).first->second;
}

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
    }
    c.group.close();
}
void before_other_command(hipStream_t s) {
    if (g_active.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (auto it = g_caps.find(s); it != g_caps.end()) fence_locked(*it->second);
}

} // namespace

Scope::Scope(void* stream) {
    if (!enabled() || !stream) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    std::lock_guard<std::mutex> lk(g_mu);
    auto c = std::make_unique<Capture>();
    c->stream = s;
    c->group = Group(max_group());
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
            const Signature& sig = signature_of(fn, s);
            const bool known = collect_accesses(sig, args, resolve, c.acc);
            elide = c.group.admit(c.acc, known);
            if (elide) args = ba.with(sig, args, bank_for(c.group.size() - 1));
            c.last_elided = elide;
            ++g_stats.kernels;
            g_stats.elided += elide ? 1 : 0;
            g_stats.unknown += known ? 0 : 1;
        }
    }
    return elide ? hipExtLaunchKernel(fn, grid, block, args, sh, s, nullptr, nullptr, hipExtAnyOrderLaunch)
                 : __real_hipLaunchKernel(fn, grid, block, args, sh, s);
}
hipError_t __wrap_hipMemcpyAsync(void* d, const void* src, size_t n, hipMemcpyKind k, hipStream_t s) {
    before_other_command(s);
    return __real_hipMemcpyAsync(d, src, n, k, s);
}
hipError_t __wrap_hipMemsetAsync(void* d, int v, size_t n, hipStream_t s) {
    before_other_command(s);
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
    before_other_command(s);
    return __real_hipStreamEndCapture(s, g);
}

} // extern "C"

#else // CUDA or CPU-only build: the analysis never runs

namespace hf::any_order {
Scope::Scope(void*) {}
Scope::~Scope() = default;
Stats stats() noexcept { return {}; }
} // namespace hf::any_order

#endif
