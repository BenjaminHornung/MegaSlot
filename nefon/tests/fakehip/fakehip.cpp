// Fake HIP runtime: runs the real engine without a GPU. Memory calls really copy (page-wise, sparse),
// kernels do not run but are logged with grid, block and which pointer arguments point to host memory.
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cxxabi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <atomic>
#include <functional>
#include "fakehip.h"

namespace fh {
std::recursive_mutex& mu_() {
    static auto* m = new std::recursive_mutex;
    return *m;
}
#define mu mu_()
struct Alloc {
    size_t size;
    bool host;
    bool reg;
};
std::map<uintptr_t, Alloc>& allocs_() {
    static auto* m = new std::map<uintptr_t, Alloc>;
    return *m;
}
#define allocs allocs_()
size_t dev_used = 0, host_used = 0;
struct KInfo {
    std::string mangled, name, dem;
    std::vector<char> ptr;
};  // ptr[i]: 'p' pointer, 'v' value
std::unordered_map<const void*, KInfo>& kernels_() {
    static auto* m = new std::unordered_map<const void*, KInfo>;
    return *m;
}
#define kernels kernels_()
struct GraphImpl {
    std::vector<Op> ops;
    std::shared_ptr<const std::vector<Op>> original;
};
struct StreamImpl {
    bool cap = false;
    GraphImpl* g = nullptr;
    GraphImpl* last = nullptr; // captured before, neither instantiated nor destroyed yet
    int id = 0;
};
StreamImpl null_stream;
std::vector<Op> log_ops;
bool logging = false;
std::function<void(const Op&, void**)> on_launch;
std::function<void(const Op&)> on_exec;  // called when a kernel would run (eager launch or graph replay)
std::function<void()> on_sync;
std::function<void(const void*, const void*, size_t)> on_copy;
std::vector<std::string>& watch() {
    static auto* v = new std::vector<std::string>;
    return *v;
}
int next_stream = 1;
thread_local struct {
    dim3 g{1, 1, 1}, b{1, 1, 1};
    size_t sh = 0;
    hipStream_t s = nullptr;
} cfg;
inline StreamImpl* S(hipStream_t s) { return s ? reinterpret_cast<StreamImpl*>(s) : &null_stream; }
const Alloc* find(const void* p, uintptr_t* base = nullptr) {
    auto it = allocs.upper_bound(reinterpret_cast<uintptr_t>(p));
    if (it == allocs.begin()) return nullptr;
    --it;
    if (reinterpret_cast<uintptr_t>(p) >= it->first + it->second.size) return nullptr;
    if (base) *base = it->first;
    return &it->second;
}
bool is_host(const void* p) {
    std::lock_guard<std::recursive_mutex> l(mu);
    auto* a = find(p);
    return a && a->host;
}
bool is_dev(const void* p) {
    std::lock_guard<std::recursive_mutex> l(mu);
    auto* a = find(p);
    return a && !a->host;
}
static bool zero(const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    while (n && (reinterpret_cast<uintptr_t>(c) & 7)) {
        if (*c) return false;
        ++c;
        --n;
    }
    const uint64_t* q = reinterpret_cast<const uint64_t*>(c);
    size_t k = n / 8;
    for (size_t i = 0; i < k; ++i)
        if (q[i]) return false;
    c = reinterpret_cast<const char*>(q + k);
    for (size_t i = 0; i < n % 8; ++i)
        if (c[i]) return false;
    return true;
}
void copy(void* d, const void* s, size_t n) {  // skip pages that are equal, so sparse memory stays sparse
    if (on_copy) on_copy(d, s, n);
    char* dd = static_cast<char*>(d);
    const char* ss = static_cast<const char*>(s);
    while (n) {
        size_t k = std::min<size_t>(n, 4096 - (reinterpret_cast<uintptr_t>(dd) & 4095));
        if (std::memcmp(dd, ss, k) != 0) std::memcpy(dd, ss, k);
        dd += k;
        ss += k;
        n -= k;
    }
}
void fill(void* d, int v, size_t n) {
    char* dd = static_cast<char*>(d);
    while (n) {
        size_t k = std::min<size_t>(n, 4096 - (reinterpret_cast<uintptr_t>(dd) & 4095));
        if (v != 0 || !zero(dd, k)) std::memset(dd, v, k);
        dd += k;
        n -= k;
    }
}
static std::vector<char> parse_args(const std::string& dem) {
    int depth = 0;
    size_t end = dem.rfind(')');
    if (end == std::string::npos) return {};
    size_t i = end;
    for (;; --i) {
        if (dem[i] == ')') ++depth;
        else if (dem[i] == '(') {
            if (--depth == 0) break;
        }
        if (i == 0) return {};
    }
    std::vector<char> r;
    std::string cur;
    int t = 0;
    for (size_t j = i + 1; j <= end; ++j) {
        char c = dem[j];
        if ((c == ',' && t == 0) || j == end) {
            if (!cur.empty())
                r.push_back(cur.find("Exl3MultiKernelArgs") != std::string::npos ? 'm'
                            : cur.find("BatchGdpDeltaOut") != std::string::npos  ? 'b'
                            : cur.find("Exl3GroupPlanView") != std::string::npos ? 'g'
                            : cur.find("Fp8MultiM1Args") != std::string::npos    ? 'f'
                            : cur.find("WideResTail") != std::string::npos       ? 't'
                            : cur.find("LoraTail") != std::string::npos          ? 'l'
                            : cur.find('*') == std::string::npos
                                ? 'v'
                                : (cur.find(" const*") != std::string::npos ? 'c' : 'w'));
            cur.clear();
            continue;
        }
        if (c == '<' || c == '(') ++t;
        if (c == '>' || c == ')') --t;
        cur += c;
    }
    if (r.size() == 1 && dem.substr(i + 1, end - i - 1) == "void") r.clear();
    return r;
}
static std::string shorten(const std::string& dem) {
    int depth = 0;
    size_t end = dem.rfind(')');
    if (end == std::string::npos) return dem;
    size_t i = end;
    for (;; --i) {
        if (dem[i] == ')') ++depth;
        else if (dem[i] == '(') {
            if (--depth == 0) break;
        }
        if (i == 0) break;
    }
    std::string s = dem.substr(0, i);
    if (s.rfind("void ", 0) == 0) s = s.substr(5);
    // drop namespaces before the last top-level name
    size_t lt = s.find('<'), ns = s.rfind("::", lt == std::string::npos ? std::string::npos : lt);
    if (ns != std::string::npos) s = s.substr(ns + 2);
    return s;
}
void push(hipStream_t st, Op&& o) {
    std::lock_guard<std::recursive_mutex> l(mu);
    auto* s = S(st);
    o.stream = s->id;
    if (s->cap && s->g) {
        o.captured = true;
        s->g->ops.push_back(o);
        return;
    }
    if (logging) log_ops.push_back(std::move(o));
}
void start() {
    std::lock_guard<std::recursive_mutex> l(mu);
    log_ops.clear();
    logging = true;
}
std::vector<Op> stop() {
    std::lock_guard<std::recursive_mutex> l(mu);
    logging = false;
    return std::move(log_ops);
}
}  // namespace fh
using namespace fh;

static void xfer(hipStream_t st, void* d, const void* s, size_t n, bool sync) {
    const bool sh = !is_dev(s), dh = !is_dev(d);
    Op o;
    o.kind = sh && dh ? Op::H2H : sh ? Op::H2D : dh ? Op::D2H : Op::D2D;
    o.bytes = n;
    o.blocking = sync;
    o.dst = d;
    o.src = s;
    o.name = o.kind == Op::H2D   ? "memcpy H2D"
             : o.kind == Op::D2H ? "memcpy D2H"
             : o.kind == Op::D2D ? "memcpy D2D"
                                 : "memcpy H2H";
    if (S(st)->cap) {
        push(st, std::move(o));
        return;
    }
    push(st, std::move(o));
    copy(d, s, n);
}
static void* map_mem(size_t n, bool host) {
    if (!n) n = 1;
    n = (n + 4095) & ~size_t(4095);
    void* p = mmap(nullptr, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    std::lock_guard<std::recursive_mutex> l(mu);
    allocs[reinterpret_cast<uintptr_t>(p)] = {n, host, false};
    (host ? host_used : dev_used) += n;
    return p;
}
static hipError_t unmap_mem(void* p) {
    if (!p) return hipSuccess;
    std::lock_guard<std::recursive_mutex> l(mu);
    auto it = allocs.find(reinterpret_cast<uintptr_t>(p));
    if (it == allocs.end()) return hipErrorInvalidValue;
    (it->second.host ? host_used : dev_used) -= it->second.size;
    munmap(p, it->second.size + (2 << 20));
    allocs.erase(it);
    return hipSuccess;
}
static const size_t kTotal = []() {
    const char* e = getenv("FAKE_VRAM_MIB");
    return size_t(e ? atoll(e) : 24516) << 20;
}();
static const size_t kPinCap = []() {
    const char* e = getenv("FAKE_PIN_MIB");
    return size_t(e ? atoll(e) : 9500) << 20;
}();

extern "C" {
char __hip_fatbin[16] = {0};
void** __hipRegisterFatBinary(const void*) {
    static void* h;
    return &h;
}
void __hipUnregisterFatBinary(void**) {}
void __hipRegisterFunction(void**, const void* host, char* devname, const char*, unsigned int, uint3*, dim3*, dim3*,
                           dim3*, int*) {
    KInfo k;
    k.mangled = devname;
    int st = 0;
    char* d = abi::__cxa_demangle(devname, nullptr, nullptr, &st);
    std::string dem = d ? d : devname;
    free(d);
    k.name = shorten(dem);
    k.ptr = parse_args(dem);
    k.dem = dem;
    kernels[host] = std::move(k);
}
void __hipRegisterVar(void**, void*, char*, char*, int, size_t, int, int) {}
void __hipRegisterManagedVar(void*, void**, void*, const char*, size_t, unsigned) {}
hipError_t __hipPushCallConfiguration(dim3 g, dim3 b, size_t sh, hipStream_t s) {
    cfg.g = g;
    cfg.b = b;
    cfg.sh = sh;
    cfg.s = s;
    return hipSuccess;
}
hipError_t __hipPopCallConfiguration(dim3* g, dim3* b, size_t* sh, hipStream_t* s) {
    *g = cfg.g;
    *b = cfg.b;
    *sh = cfg.sh;
    *s = cfg.s;
    return hipSuccess;
}
}
static hipError_t launch_impl(const void* f, dim3 g, dim3 b, void** args, hipStream_t st, bool any) {
    Op o;
    o.any_order = any;
    o.kind = Op::Kernel;
    o.func = f;
    o.grid[0] = g.x;
    o.grid[1] = g.y;
    o.grid[2] = g.z;
    o.block[0] = b.x;
    o.block[1] = b.y;
    o.block[2] = b.z;
    auto it = kernels.find(f);
    if (it != kernels.end()) {
        o.name = it->second.name;
        o.nargs = int(it->second.ptr.size());
        auto add = [&](const void* p, bool w) {
            if (p) o.args.push_back({p, w});
        };
        for (size_t i = 0; i < it->second.ptr.size() && i < 64; ++i)
            if (it->second.ptr[i] == 'm') {
                void* const* q = static_cast<void* const*>(args[i]);
                for (int k = 0; k < 20; ++k) add(q[k], k >= 12);
                q = reinterpret_cast<void* const*>(static_cast<char*>(args[i]) + 264);
                for (int k = 0; k < 5; ++k) add(q[k], k >= 2);
            } else if (it->second.ptr[i] == 'b') {
                void* const* q = static_cast<void* const*>(args[i]);
                for (int k = 0; k < 5; ++k) add(q[k], k < 4);
            } else if (it->second.ptr[i] == 't') { // residual update that runs as the tail of this kernel (WideResTail)
                void* const* q = static_cast<void* const*>(args[i]);
                if (q[0]) {
                    for (int k = 1; k < 13; ++k)
                        if (q[k]) o.tail_args.push_back({q[k], k < 5});
                    const int* v = reinterpret_cast<const int*>(static_cast<const char*>(args[i]) + 104);
                    o.tail_counter = q[0];
                    o.tail_total = v[2]; // max_forget, eps, total, rows, H
                }
            } else if (it->second.ptr[i] == 'l') { // LoRA stage 2 that runs as the tail of this kernel (LoraTail)
                struct { void *arrivals, *done, *table[3], *x, *h, *y, *suh, *rotated, *phase; float clamp; int slot, M, in, out, stride, groups, kind; } t;
                static_assert(sizeof(t) == 120);
                std::memcpy(&t, args[i], sizeof(t));
                const bool stage1 = o.name.find("nefon_lora_stage1_kernel") != std::string::npos;
                if (t.arrivals && (stage1 || o.name.find("exl3_splitk_f32_lds_kernel") != std::string::npos)) {
                    if (stage1) {
                        for (void* q : t.table) add(q, false);
                        add(t.x, false);
                        add(t.h, true);
                        add(t.phase, false);
                    }
                    for (auto [q, w] : {std::pair<void*, bool>{t.table[0], false}, {t.table[1], false}, {t.table[2], false}, {t.h, false}, {t.y, true},
                                        {t.suh, false}, {t.rotated, true}, {t.phase, false}})
                        if (q) o.lora_args.push_back({q, w});
                    // L<counters>:<1 stage 1, 0 projection>:slot:kind:M:in:out:stride:groups:<partial sums>:<bytes>
                    const void* part = stage1 ? nullptr : *static_cast<void**>(args[5]);
                    const long bytes = stage1 ? 0 : 4L * *static_cast<int*>(args[10]) * *static_cast<int*>(args[12]) * *static_cast<int*>(args[13]);
                    char b[256];
                    std::snprintf(b, sizeof(b), "L%p:%d:%d:%d:%d:%d:%d:%d:%d:%p:%ld", t.arrivals, stage1, t.slot, t.kind, t.M, t.in, t.out, t.stride, t.groups, part, bytes);
                    o.lora = b;
                }
            } else if (it->second.ptr[i] == 'f') { // Fp8MultiM1Args
                const char* q = static_cast<const char*>(args[i]);
                int n;
                std::memcpy(&n, q + 384, 4);
                for (int k = 0; k < n; ++k) {
                    void* t[4];
                    std::memcpy(t, q + 48 * k, 32);
                    for (int j = 0; j < 4; ++j) if (t[j]) add(t[j], j == 3);
                }
            } else if (it->second.ptr[i] == 'g') {
                void* const* q = static_cast<void* const*>(args[i]);
                for (int k = 0; k < 7; ++k) add(q[k], false);
            } else if (it->second.ptr[i] != 'v') {
                const void* p = *static_cast<void**>(args[i]);
                if (p) o.args.push_back({p, it->second.ptr[i] == 'w'});
                if (p && is_host(p)) { o.host_args |= uint64_t(1) << i; }
            }
    } else o.name = "?";
    static std::map<const void*, long> seq_of; // first argument stored in a graph node -> first launch
    static long seq = 0;
    if (auto q = seq_of.find(o.nargs > 0 ? args[0] : nullptr); q != seq_of.end()) o.seq = q->second;
    else o.seq = ++seq;
    // Kernels that count finished workgroups in g_exl3_splitk_done[done_bank], the last argument in front of the tails.
    if (o.nargs > 0 && (o.name.find("exl3_splitk_f32_lds_kernel") != std::string::npos ||
                        o.name.find("exl3_rmsnorm_splitk_f32_lds_kernel") != std::string::npos ||
                        o.name.find("exl3_multi_splitk_f32_lds_kernel") != std::string::npos)) {
        const auto& kp = it->second.ptr;
        size_t at = kp.size() - 1;
        while (at > 0 && (kp[at] == 't' || kp[at] == 'l')) --at;
        if (kp[at] == 'v') o.bank = *static_cast<const int*>(args[at]);
    }
    if (on_launch) on_launch(o, args);
    for (auto& w : watch())
        if (o.name.find(w) != std::string::npos) {
            auto& kp = kernels[f].ptr;
            for (size_t i = 0; i < kp.size(); ++i) {
                uint64_t v = 0;
                std::memcpy(&v, args[i], kp[i] == 'v' ? 4 : 8);
                o.raw.push_back(v);
            }
            break;
        }
    if (on_exec && !o.raw.empty() && !S(st)->cap) on_exec(o);
    if (S(st)->cap && it != kernels.end()) {
        o.copy = std::make_shared<ArgCopy>();
        const auto& kp = it->second.ptr; // m: Exl3MultiKernelArgs, b: BatchGdpDeltaOut, r/w: pointer, v: other value
        o.copy->bytes.reserve(kp.size());
        for (size_t i = 0; i < kp.size(); ++i) {
            const char* a = static_cast<const char*>(args[i]);
            o.copy->bytes.emplace_back(a, a + (kp[i] == 'm' ? 304 : kp[i] == 'f' ? 392 : kp[i] == 'g' ? 56 : kp[i] == 't' ? 128 : kp[i] == 'l' ? 120 : kp[i] == 'b' ? 40 : kp[i] == 'v' ? 4 : 8));
            o.copy->bytes.back().resize(512);
            o.copy->ptr.push_back(o.copy->bytes.back().data());
        }
        o.copy->ptr.push_back(nullptr);
        if (!kp.empty()) seq_of[o.copy->ptr[0]] = o.seq;
    }
    push(st, std::move(o));
    return hipSuccess;
}
hipError_t hipMalloc(void** p, size_t n) {
    std::lock_guard<std::recursive_mutex> l(mu);
    if (dev_used + n > kTotal) {
        *p = nullptr;
        return hipErrorOutOfMemory;
    }
    *p = map_mem(n, false);
    return *p ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipFree(void* p) { return unmap_mem(p); }
hipError_t hipHostMalloc(void** p, size_t n, unsigned) {
    std::lock_guard<std::recursive_mutex> l(mu);
    if (host_used + n > kPinCap) {
        *p = nullptr;
        return hipErrorOutOfMemory;
    }
    *p = map_mem(n, true);
    return *p ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipMallocHost(void** p, size_t n) { return hipHostMalloc(p, n, 0); }
hipError_t hipHostAlloc(void** p, size_t n, unsigned f) { return hipHostMalloc(p, n, f); }
hipError_t hipHostFree(void* p) { return unmap_mem(p); }
hipError_t hipFreeHost(void* p) { return unmap_mem(p); }
hipError_t hipHostRegister(void* p, size_t n, unsigned) {
    std::lock_guard<std::recursive_mutex> l(mu);
    if (host_used + n > kPinCap) return hipErrorOutOfMemory;
    allocs[reinterpret_cast<uintptr_t>(p)] = {n, true, true};
    host_used += n;
    return hipSuccess;
}
hipError_t hipHostUnregister(void* p) {
    std::lock_guard<std::recursive_mutex> l(mu);
    auto it = allocs.find(reinterpret_cast<uintptr_t>(p));
    if (it == allocs.end()) return hipErrorHostMemoryNotRegistered;
    host_used -= it->second.size;
    allocs.erase(it);
    return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void** d, void* h, unsigned) {
    *d = h;
    return hipSuccess;
}
hipError_t hipHostGetFlags(unsigned* f, void*) {
    *f = 0;
    return hipSuccess;
}
hipError_t hipMemGetInfo(size_t* f, size_t* t) {
    std::lock_guard<std::recursive_mutex> l(mu);
    *t = kTotal;
    *f = kTotal > dev_used ? kTotal - dev_used : 0;
    return hipSuccess;
}
hipError_t hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) {
    xfer(nullptr, d, s, n, true);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind, hipStream_t st) {
    xfer(st, d, s, n, false);
    return hipSuccess;
}
hipError_t hipMemset(void* d, int v, size_t n) {
    Op o;
    o.kind = Op::Memset;
    o.name = "memset";
    o.bytes = n;
    push(nullptr, std::move(o));
    fill(d, v, n);
    return hipSuccess;
}
hipError_t hipMemsetAsync(void* d, int v, size_t n, hipStream_t st) {
    Op o;
    o.kind = Op::Memset;
    o.name = "memset";
    o.bytes = n;
    const bool c = S(st)->cap;
    push(st, std::move(o));
    if (!c) fill(d, v, n);
    return hipSuccess;
}
hipError_t hipStreamCreate(hipStream_t* s) {
    auto* p = new StreamImpl;
    p->id = next_stream++;
    *s = reinterpret_cast<hipStream_t>(p);
    return hipSuccess;
}
hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { return hipStreamCreate(s); }
hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned, int) { return hipStreamCreate(s); }
hipError_t hipStreamDestroy(hipStream_t s) {
    delete S(s);
    return hipSuccess;
}
hipError_t hipStreamQuery(hipStream_t) { return hipSuccess; }
static void sync_op(const char* n, hipStream_t s) {
    Op o;
    o.kind = Op::Sync;
    o.name = n;
    push(s, std::move(o));
    if (on_sync) on_sync();
}
hipError_t hipStreamSynchronize(hipStream_t s) {
    sync_op("hipStreamSynchronize", s);
    return hipSuccess;
}
hipError_t hipDeviceSynchronize() {
    sync_op("hipDeviceSynchronize", nullptr);
    return hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t, unsigned) {
    Op o;
    o.kind = Op::Wait;
    o.name = "hipStreamWaitEvent";
    push(s, std::move(o));
    return hipSuccess;
}
hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode) {
    auto* p = S(s);
    p->cap = true;
    p->g = new GraphImpl;
    return hipSuccess;
}
static std::unordered_map<GraphImpl*, StreamImpl*> last_of;
static void not_last(GraphImpl* g) {
    if (auto it = last_of.find(g); it != last_of.end()) {
        if (it->second->last == g) it->second->last = nullptr;
        last_of.erase(it);
    }
}
hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t* g) {
    auto* p = S(s);
    p->cap = false;
    if (p->last) p->g->original = std::make_shared<const std::vector<Op>>(p->last->ops); // captured a second time
    p->last = p->g;
    last_of[p->g] = p;
    *g = reinterpret_cast<hipGraph_t>(p->g);
    p->g = nullptr;
    return hipSuccess;
}
hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus* st) {
    *st = S(s)->cap ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
    return hipSuccess;
}
hipError_t hipStreamGetCaptureInfo(hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id) {
    if (id) *id = 0;
    return hipStreamIsCapturing(s, st);
}
hipError_t hipGraphInstantiate(hipGraphExec_t* e, hipGraph_t g, hipGraphNode_t*, char*, size_t) {
    not_last(reinterpret_cast<GraphImpl*>(g));
    auto* x = new GraphImpl(*reinterpret_cast<GraphImpl*>(g));
    *e = reinterpret_cast<hipGraphExec_t>(x);
    return hipSuccess;
}
hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* e, hipGraph_t g, unsigned long long) {
    return hipGraphInstantiate(e, g, nullptr, nullptr, 0);
}
hipError_t hipGraphDestroy(hipGraph_t g) {
    not_last(reinterpret_cast<GraphImpl*>(g));
    delete reinterpret_cast<GraphImpl*>(g);
    return hipSuccess;
}
hipError_t hipGraphExecDestroy(hipGraphExec_t g) {
    delete reinterpret_cast<GraphImpl*>(g);
    return hipSuccess;
}
hipError_t hipGraphUpload(hipGraphExec_t, hipStream_t) { return hipSuccess; }
hipError_t hipGraphLaunch(hipGraphExec_t e, hipStream_t s) {
    std::lock_guard<std::recursive_mutex> l(mu);
    auto* g = reinterpret_cast<GraphImpl*>(e);
    Op o;
    o.kind = Op::Graph;
    o.name = "hipGraphLaunch";
    o.bytes = g->ops.size();
    o.original = g->original;
    push(s, std::move(o));
    for (Op n : g->ops) {
        n.in_graph = true;
        if (on_exec && !n.raw.empty()) on_exec(n);
        if (logging && !S(s)->cap) log_ops.push_back(n);
        if (n.kind != Op::Kernel && n.dst && n.src) copy(n.dst, n.src, n.bytes);
    }
    return hipSuccess;
}
static std::map<hipGraphNode_t, hipGraphNode_t> chain_before; // a captured stream is a chain
hipError_t hipGraphGetNodes(hipGraph_t g, hipGraphNode_t* n, size_t* c) {
    auto* p = reinterpret_cast<GraphImpl*>(g);
    if (n)
        for (size_t i = 0; i < *c && i < p->ops.size(); ++i) {
            n[i] = reinterpret_cast<hipGraphNode_t>(&p->ops[i]);
            chain_before[n[i]] = i ? n[i - 1] : nullptr;
        }
    else *c = p->ops.size();
    return hipSuccess;
}
hipError_t hipGraphNodeGetType(hipGraphNode_t n, hipGraphNodeType* t) {
    auto* o = reinterpret_cast<Op*>(n);
    *t = o->kind == Op::Kernel   ? hipGraphNodeTypeKernel
         : o->kind == Op::Memset ? hipGraphNodeTypeMemset
                                 : hipGraphNodeTypeMemcpy;
    return hipSuccess;
}
hipError_t hipGraphNodeGetDependencies(hipGraphNode_t n, hipGraphNode_t* d, size_t* c) {
    const auto it = chain_before.find(n);
    if (it == chain_before.end()) return hipErrorInvalidValue;
    const size_t have = it->second ? 1 : 0;
    if (d) for (size_t i = 0; i < *c; ++i) d[i] = i < have ? it->second : nullptr;
    *c = have;
    return hipSuccess;
}
hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t n, hipKernelNodeParams* p) {
    auto* o = reinterpret_cast<Op*>(n);
    std::memset(p, 0, sizeof(*p));
    p->func = const_cast<void*>(o->func);
    p->gridDim = dim3(o->grid[0], o->grid[1], o->grid[2]);
    p->blockDim = dim3(o->block[0], o->block[1], o->block[2]);
    if (o->copy) p->kernelParams = o->copy->ptr.data();
    return hipSuccess;
}
const char* hipKernelNameRefByPtr(const void* f, hipStream_t) {
    auto it = kernels.find(f);
    return it == kernels.end() ? "?" : it->second.mangled.c_str();
}
hipError_t hipEventCreate(hipEvent_t* e) {
    *e = reinterpret_cast<hipEvent_t>(new int(0));
    return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { return hipEventCreate(e); }
hipError_t hipEventDestroy(hipEvent_t e) {
    delete reinterpret_cast<int*>(e);
    return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t, hipStream_t s) {
    Op o;
    o.kind = Op::Record;
    o.name = "hipEventRecord";
    push(s, std::move(o));
    return hipSuccess;
}
hipError_t hipEventQuery(hipEvent_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) {
    sync_op("hipEventSynchronize", nullptr);
    return hipSuccess;
}
hipError_t hipEventElapsedTime(float* ms, hipEvent_t, hipEvent_t) {
    *ms = 0.01f;
    return hipSuccess;
}
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipGetDevice(int* d) {
    *d = 0;
    return hipSuccess;
}
hipError_t hipGetDeviceCount(int* n) {
    *n = 1;
    return hipSuccess;
}
hipError_t hipDeviceSetLimit(hipLimit_t, size_t) { return hipSuccess; }
hipError_t hipDeviceGet(hipDevice_t* d, int o) {
    *d = o;
    return hipSuccess;
}
hipError_t hipDeviceGetPCIBusId(char* b, int n, int) {
    std::snprintf(b, size_t(n), "0000:03:00.0");
    return hipSuccess;
}
hipError_t hipDeviceGetStreamPriorityRange(int* a, int* b) {
    *a = 1;
    *b = -1;
    return hipSuccess;
}
hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t a, int) {
    switch (a) {
        case hipDeviceAttributeMultiprocessorCount: *v = 96; break;
        case hipDeviceAttributeMaxSharedMemoryPerBlock: *v = 65536; break;
        case hipDeviceAttributeComputeCapabilityMajor: *v = 11; break;
        case hipDeviceAttributeIntegrated: *v = 0; break;
        default: *v = 0;
    }
    return hipSuccess;
}
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* p, int) {
    std::memset(p, 0, sizeof(*p));
    std::strcpy(p->name, "AMD Radeon RX 7900 XTX");
    std::strcpy(p->gcnArchName, "gfx1100");
    p->totalGlobalMem = kTotal;
    p->sharedMemPerBlock = 65536;
    p->multiProcessorCount = 96;
    p->major = 11;
    p->minor = 0;
    p->integrated = 0;
    p->warpSize = 32;
    p->clockRate = 2500000;
    p->memoryClockRate = 1250000;
    p->memoryBusWidth = 384;
    p->canMapHostMemory = 1;
    p->maxThreadsPerBlock = 1024;
    p->isLargeBar = 1;
    p->pciBusID = 3;
    return hipSuccess;
}
const char* hipGetErrorString(hipError_t e) {
    static thread_local char b[32];
    std::snprintf(b, 32, "hipError %d", int(e));
    return b;
}
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipPeekAtLastError() { return hipSuccess; }
hipError_t hipPointerGetAttributes(hipPointerAttribute_t* a, const void* p) {
    std::memset(a, 0, sizeof(*a));
    if (is_host(p)) a->type = hipMemoryTypeHost;
    else if (is_dev(p)) a->type = hipMemoryTypeDevice;
    else return hipErrorInvalidValue;
    return hipSuccess;
}
hipError_t hipLaunchHostFunc(hipStream_t, hipHostFn_t f, void* u) {
    f(u);
    return hipSuccess;
}

extern "C" {
hipError_t hipGetSymbolAddress(void** p, const void* s) {
    *p = const_cast<void*>(s);
    return hipSuccess;
}
hipError_t hipMemcpyToSymbol(const void* s, const void* src, size_t n, size_t off, hipMemcpyKind) {
    std::memcpy((char*)const_cast<void*>(s) + off, src, n);
    return hipSuccess;
}
hipError_t hipMemcpyToSymbolAsync(const void* s, const void* src, size_t n, size_t off, hipMemcpyKind, hipStream_t) {
    std::memcpy((char*)const_cast<void*>(s) + off, src, n);
    return hipSuccess;
}
hipError_t hipMemcpyFromSymbol(void* d, const void* s, size_t n, size_t off, hipMemcpyKind) {
    std::memcpy(d, (const char*)s + off, n);
    return hipSuccess;
}
hipError_t hipFuncSetAttribute(const void*, hipFuncAttribute, int) { return hipSuccess; }
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* n, const void*, int, size_t) {
    *n = 2;
    return hipSuccess;
}
}
extern "C" hipError_t hipLaunchCooperativeKernel(const void* f, dim3 g, dim3 b, void** a, unsigned int s,
                                                 hipStream_t st) {
    return launch_impl(f, g, b, a, st, false);
}
namespace fh {
std::vector<Region>& regions() {
    static auto* v = new std::vector<Region>;
    return *v;
}
}  // namespace fh
extern "C" void fh_note_region(const char* tag, void* p, size_t n) { fh::regions().push_back({tag, p, n}); }
namespace fh {
uintptr_t alloc_base(const void* p) {
    std::lock_guard<std::recursive_mutex> l(mu);
    uintptr_t b = 0;
    auto* a = find(p, &b);
    return a ? b : 0;
}
}  // namespace fh

namespace fh {
std::string demangled(const void* f) {
    auto it = kernels.find(f);
    return it == kernels.end() ? "" : it->second.dem;
}
}  // namespace fh

extern "C" hipError_t hipLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t, hipStream_t st) {
    return launch_impl(f, g, b, args, st, false);
}
extern "C" hipError_t hipExtLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t, hipStream_t st, hipEvent_t,
                                         hipEvent_t, int fl) {
    return launch_impl(f, g, b, args, st, (fl & 1) != 0);
}
extern "C" hipError_t hipMemGetAddressRange(hipDeviceptr_t* base, size_t* size, hipDeviceptr_t p) {
    std::lock_guard<std::recursive_mutex> l(mu);
    uintptr_t b = 0;
    auto* a = find(p, &b);
    if (!a) return hipErrorNotFound;
    *base = reinterpret_cast<hipDeviceptr_t>(b);
    *size = a->size;
    return hipSuccess;
}
