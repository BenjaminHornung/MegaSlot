#pragma once

// Zero-link-dependency dynamic hipBLASLt wrapper (ROCm 10.3 / 7.2 compatible).
//
// Targets gfx1100 Tensile HH_HH (FP16 A/B/C/D, FP32 compute/accum) + optional
// fused ScaleAlphaVec (SAV, fp32 row-vector alpha for EXL3 mode=1-H128 svh).
//
// Design guarantees:
//   - Zero CMake link dependency: loads libhipblaslt.so via dlopen(RTLD_LAZY | RTLD_LOCAL).
//   - Exact C ABI verified against ROCm 10.3 (hipblaslt 1.5.1) & ROCm 7.2.0 headers.
//   - Clean no-op returning false on CUDA, Windows, or when libhipblaslt.so is absent.
//   - Thread-safe per-stream hipblasLtHandle_t cache (hipBLASLt handles are not
//     safe for concurrent use across distinct HIP streams).
//   - Lock-free thread-local open-addressed LRU cache (128 live entries, 256 hash
//     slots, zero tombstones) caching matmul/layout descriptors + heuristic algo
//     so steady-state dispatch executes ZERO descriptor creates/destroys, ZERO
//     heuristic queries, and ZERO global mutex locks.
//   - Caller-provided workspace preferred (<= 32 MiB, 16B+ aligned); no hidden
//     VRAM allocations unless explicitly requested.

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace hf {
namespace hipblaslt {

// Exact ABI constants verified against:
//   /home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/include/
//     - hip/library_types.h
//     - hipblas-common/hipblas-common.h
//     - hipblaslt/hipblaslt.h (version 1.5.1)
// and /opt/rocm-7.2.0/include/hipblaslt/hipblaslt.h (version 1.2.70200).
inline constexpr int32_t STATUS_SUCCESS = 0;

inline constexpr int32_t OP_N = 111; // HIPBLAS_OP_N
inline constexpr int32_t OP_T = 112; // HIPBLAS_OP_T

inline constexpr int32_t DATA_R_32F  = 0;  // HIP_R_32F
inline constexpr int32_t DATA_R_16F  = 2;  // HIP_R_16F
inline constexpr int32_t DATA_R_16BF = 14; // HIP_R_16BF

inline constexpr int32_t COMPUTE_32F = 2; // HIPBLAS_COMPUTE_32F

inline constexpr size_t MAX_DEFAULT_WORKSPACE_BYTES = 32ULL << 20;

namespace detail {

struct AlgoCacheKey {
    int32_t opA = OP_N;
    int32_t opB = OP_N;
    int32_t out_type = DATA_R_16F;
    int32_t batch = 1;
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t lda = 0;
    int64_t ldb = 0;
    int64_t ldc = 0;
    int64_t ldd = 0;
    int64_t strideA = 0;
    int64_t strideB = 0;
    int64_t strideC = 0;
    int64_t strideD = 0;
    uint8_t has_sav = 0;
    uint8_t c_is_d = 1;
    size_t  max_ws_bytes = 0;

    bool operator==(const AlgoCacheKey& o) const noexcept {
        return opA == o.opA && opB == o.opB && out_type == o.out_type &&
               batch == o.batch && m == o.m && n == o.n && k == o.k &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc && ldd == o.ldd &&
               strideA == o.strideA && strideB == o.strideB &&
               strideC == o.strideC && strideD == o.strideD &&
               has_sav == o.has_sav && c_is_d == o.c_is_d &&
               max_ws_bytes == o.max_ws_bytes;
    }
};

struct AlgoCacheKeyHash {
    size_t operator()(const AlgoCacheKey& x) const noexcept {
        auto mix = [](size_t h, uint64_t v) noexcept -> size_t {
            v += 0x9e3779b97f4a7c15ULL;
            v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
            v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
            v = v ^ (v >> 31);
            return h ^ (static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        };
        size_t h = 0;
        h = mix(h, static_cast<uint64_t>(x.opA));
        h = mix(h, static_cast<uint64_t>(x.opB));
        h = mix(h, static_cast<uint64_t>(x.out_type));
        h = mix(h, static_cast<uint64_t>(x.batch));
        h = mix(h, static_cast<uint64_t>(x.m));
        h = mix(h, static_cast<uint64_t>(x.n));
        h = mix(h, static_cast<uint64_t>(x.k));
        h = mix(h, static_cast<uint64_t>(x.lda));
        h = mix(h, static_cast<uint64_t>(x.ldb));
        h = mix(h, static_cast<uint64_t>(x.ldc));
        h = mix(h, static_cast<uint64_t>(x.ldd));
        h = mix(h, static_cast<uint64_t>(x.strideA));
        h = mix(h, static_cast<uint64_t>(x.strideB));
        h = mix(h, static_cast<uint64_t>(x.strideC));
        h = mix(h, static_cast<uint64_t>(x.strideD));
        h = mix(h, static_cast<uint64_t>(x.has_sav) | (static_cast<uint64_t>(x.c_is_d) << 1));
        h = mix(h, static_cast<uint64_t>(x.max_ws_bytes));
        return h;
    }
};

// Fixed-capacity, allocation-free, open-addressed LRU cache with Knuth
// backward-shift deletion (zero tombstones, load factor <= 0.50).
// Intended for thread_local ownership: zero mutex locks on hot path and clean
// destroy_fn teardown on LRU eviction, explicit erase, and thread exit.
template <typename Key, typename Value, typename Hash, typename DestroyFn,
          size_t MaxEntries = 128, size_t TableSize = 256>
class OpenAddressedLruCache {
    static_assert((TableSize & (TableSize - 1)) == 0, "TableSize must be a power of 2");
    static_assert(MaxEntries > 0 && MaxEntries < TableSize, "MaxEntries must be in (0, TableSize)");
    static_assert(MaxEntries <= 32767, "MaxEntries must fit in int16_t slot indices");

    static constexpr size_t kTableMask = TableSize - 1;
    static constexpr int16_t kEmpty = -1;
    static constexpr int16_t kNullNode = -1;

    struct Node {
        Key key{};
        Value value{};
        uint16_t slot = 0;
        int16_t prev = kNullNode;
        int16_t next = kNullNode;
        bool occupied = false;
    };

    std::array<int16_t, TableSize> slots_{};
    std::array<Node, MaxEntries> nodes_{};
    int16_t head_ = kNullNode;
    int16_t tail_ = kNullNode;
    int16_t free_head_ = 0;
    size_t size_ = 0;
    Hash hash_{};
    DestroyFn destroy_{};

    void unlink_lru(int16_t idx) noexcept {
        Node& nd = nodes_[idx];
        if (nd.prev != kNullNode) {
            nodes_[nd.prev].next = nd.next;
        } else {
            head_ = nd.next;
        }
        if (nd.next != kNullNode) {
            nodes_[nd.next].prev = nd.prev;
        } else {
            tail_ = nd.prev;
        }
        nd.prev = kNullNode;
        nd.next = kNullNode;
    }

    void push_front_lru(int16_t idx) noexcept {
        Node& nd = nodes_[idx];
        nd.prev = kNullNode;
        nd.next = head_;
        if (head_ != kNullNode) {
            nodes_[head_].prev = idx;
        } else {
            tail_ = idx;
        }
        head_ = idx;
    }

    void promote(int16_t idx) noexcept {
        if (idx == head_) return;
        unlink_lru(idx);
        push_front_lru(idx);
    }

    void erase_slot(size_t pos) noexcept {
        size_t hole = pos;
        size_t cur = (hole + 1) & kTableMask;
        while (slots_[cur] != kEmpty) {
            const int16_t node_idx = slots_[cur];
            const size_t ideal = hash_(nodes_[node_idx].key) & kTableMask;
            const size_t d_ideal = (cur - ideal) & kTableMask;
            const size_t d_hole  = (cur - hole) & kTableMask;
            if (d_ideal >= d_hole) {
                slots_[hole] = node_idx;
                nodes_[node_idx].slot = static_cast<uint16_t>(hole);
                hole = cur;
            }
            cur = (cur + 1) & kTableMask;
        }
        slots_[hole] = kEmpty;
    }

    int16_t find_slot_index(const Key& key, size_t& out_slot) const noexcept {
        size_t pos = hash_(key) & kTableMask;
        while (slots_[pos] != kEmpty) {
            const int16_t idx = slots_[pos];
            if (nodes_[idx].key == key) {
                out_slot = pos;
                return idx;
            }
            pos = (pos + 1) & kTableMask;
        }
        out_slot = pos;
        return kNullNode;
    }

public:
    explicit OpenAddressedLruCache(DestroyFn destroy_fn = DestroyFn{}) noexcept
        : destroy_(std::move(destroy_fn)) {
        slots_.fill(kEmpty);
        for (size_t i = 0; i < MaxEntries; ++i) {
            nodes_[i].next = (i + 1 < MaxEntries) ? static_cast<int16_t>(i + 1) : kNullNode;
        }
    }

    OpenAddressedLruCache(const OpenAddressedLruCache&) = delete;
    OpenAddressedLruCache& operator=(const OpenAddressedLruCache&) = delete;

    ~OpenAddressedLruCache() noexcept {
        clear();
    }

    size_t size() const noexcept { return size_; }

    Value* find(const Key& key) noexcept {
        size_t pos = 0;
        const int16_t idx = find_slot_index(key, pos);
        if (idx == kNullNode) return nullptr;
        promote(idx);
        return &nodes_[idx].value;
    }

    // Inserts or replaces key, promoting to MRU. Evicts LRU (invoking destroy_)
    // when size() == MaxEntries. Returns pointer to stored Value.
    Value* insert(const Key& key, Value val) noexcept {
        size_t pos = 0;
        int16_t idx = find_slot_index(key, pos);
        if (idx != kNullNode) {
            destroy_(nodes_[idx].value);
            nodes_[idx].value = std::move(val);
            promote(idx);
            return &nodes_[idx].value;
        }
        if (size_ == MaxEntries) {
            const int16_t evict = tail_;
            unlink_lru(evict);
            erase_slot(nodes_[evict].slot);
            destroy_(nodes_[evict].value);
            nodes_[evict].occupied = false;
            nodes_[evict].next = free_head_;
            free_head_ = evict;
            --size_;
            // Re-probe because erase_slot may have shifted keys across pos.
            (void)find_slot_index(key, pos);
        }
        idx = free_head_;
        free_head_ = nodes_[idx].next;
        nodes_[idx].key = key;
        nodes_[idx].value = std::move(val);
        nodes_[idx].slot = static_cast<uint16_t>(pos);
        nodes_[idx].occupied = true;
        slots_[pos] = idx;
        push_front_lru(idx);
        ++size_;
        return &nodes_[idx].value;
    }

    bool erase(const Key& key) noexcept {
        size_t pos = 0;
        const int16_t idx = find_slot_index(key, pos);
        if (idx == kNullNode) return false;
        unlink_lru(idx);
        erase_slot(pos);
        destroy_(nodes_[idx].value);
        nodes_[idx].occupied = false;
        nodes_[idx].next = free_head_;
        free_head_ = idx;
        --size_;
        return true;
    }

    void clear() noexcept {
        for (size_t i = 0; i < MaxEntries; ++i) {
            if (nodes_[i].occupied) {
                destroy_(nodes_[i].value);
                nodes_[i].occupied = false;
            }
            nodes_[i].prev = kNullNode;
            nodes_[i].next = (i + 1 < MaxEntries) ? static_cast<int16_t>(i + 1) : kNullNode;
        }
        slots_.fill(kEmpty);
        head_ = kNullNode;
        tail_ = kNullNode;
        free_head_ = 0;
        size_ = 0;
    }
};

} // namespace detail

} // namespace hipblaslt
} // namespace hf

#if defined(__HIP_PLATFORM_AMD__) && !defined(_WIN32)

#include <dlfcn.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace hf {
namespace hipblaslt {
namespace detail {

// Opaque descriptor storage matching hipblaslt.h (1.5.1 & 1.2.70200).
struct MatmulDescOpaque { uint64_t data[4]; };
struct MatrixLayoutOpaque { uint64_t data[4]; };
struct MatmulPreferenceOpaque { uint64_t data[5]; };

using Handle = void*;
using MatmulDesc = MatmulDescOpaque*;
using MatrixLayout = MatrixLayoutOpaque*;
using MatmulPreference = MatmulPreferenceOpaque*;
using Stream = void*;

struct MatmulAlgo {
    uint8_t data[16] = {0};
    size_t max_workspace_bytes = 0;
};

struct HeuristicResult {
    MatmulAlgo algo{};
    size_t workspaceSize = 0;
    int32_t state = STATUS_SUCCESS;
    float wavesCount = 1.0f;
    int32_t reserved[4] = {0, 0, 0, 0};
};

static_assert(sizeof(MatmulDescOpaque) == 32, "hipblasLtMatmulDescOpaque_t ABI mismatch");
static_assert(sizeof(MatrixLayoutOpaque) == 32, "hipblasLtMatrixLayoutOpaque_t ABI mismatch");
static_assert(sizeof(MatmulPreferenceOpaque) == 40, "hipblasLtMatmulPreferenceOpaque_t ABI mismatch");
static_assert(sizeof(MatmulAlgo) == 24, "hipblasLtMatmulAlgo_t ABI mismatch");
static_assert(sizeof(HeuristicResult) == 56, "hipblasLtMatmulHeuristicResult_t ABI mismatch");

// hipblasLtEpilogue_t
inline constexpr uint32_t EPILOGUE_DEFAULT = 1u;

// hipblasLtPointerMode_t
inline constexpr int32_t POINTER_MODE_HOST = 0;
inline constexpr int32_t POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST = 4;

// hipblasLtMatmulMatrixScale_t
inline constexpr int32_t MATMUL_MATRIX_SCALE_OUTER_VEC_32F = 3;

// hipblasLtMatmulDescAttributes_t
inline constexpr int32_t MATMUL_DESC_TRANSA          = 0;  // int32_t
inline constexpr int32_t MATMUL_DESC_TRANSB          = 1;  // int32_t
inline constexpr int32_t MATMUL_DESC_EPILOGUE        = 2;  // uint32_t
inline constexpr int32_t MATMUL_DESC_A_SCALE_POINTER = 5;  // const void*
inline constexpr int32_t MATMUL_DESC_POINTER_MODE    = 13; // int32_t
inline constexpr int32_t MATMUL_DESC_A_SCALE_MODE    = 31; // int32_t

// hipblasLtMatrixLayoutAttribute_t
inline constexpr int32_t MATRIX_LAYOUT_BATCH_COUNT          = 0; // int32_t
inline constexpr int32_t MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 1; // int64_t
inline constexpr int32_t MATRIX_LAYOUT_ORDER                = 3; // int32_t
inline constexpr int32_t MATRIX_LAYOUT_BATCH_MODE           = 7; // int32_t

// hipblasLtOrder_t / hipblasLtBatchMode_t
inline constexpr int32_t ORDER_COL          = 0;
inline constexpr int32_t BATCH_MODE_STRIDED = 0;

// hipblasLtMatmulPreferenceAttributes_t
inline constexpr int32_t MATMUL_PREF_MAX_WORKSPACE_BYTES = 1; // uint64_t

using FnGetVersion      = int32_t (*)(Handle, int*);
using FnGetArchName     = int32_t (*)(char**);
using FnCreate          = int32_t (*)(Handle*);
using FnDestroy         = int32_t (*)(const Handle);
using FnLayoutCreate    = int32_t (*)(MatrixLayout*, int32_t, uint64_t, uint64_t, int64_t);
using FnLayoutDestroy   = int32_t (*)(const MatrixLayout);
using FnLayoutSetAttr   = int32_t (*)(MatrixLayout, int32_t, const void*, size_t);
using FnDescCreate      = int32_t (*)(MatmulDesc*, int32_t, int32_t);
using FnDescDestroy     = int32_t (*)(const MatmulDesc);
using FnDescSetAttr     = int32_t (*)(MatmulDesc, int32_t, const void*, size_t);
using FnPrefCreate      = int32_t (*)(MatmulPreference*);
using FnPrefDestroy     = int32_t (*)(const MatmulPreference);
using FnPrefSetAttr     = int32_t (*)(MatmulPreference, int32_t, const void*, size_t);
using FnGetHeuristic    = int32_t (*)(Handle, MatmulDesc, MatrixLayout, MatrixLayout, MatrixLayout,
                                      MatrixLayout, MatmulPreference, int, HeuristicResult[], int*);
using FnMatmul          = int32_t (*)(Handle, MatmulDesc, const void*, const void*, MatrixLayout,
                                      const void*, MatrixLayout, const void*, const void*, MatrixLayout,
                                      void*, MatrixLayout, const MatmulAlgo*, void*, size_t, Stream);

struct ApiTable {
    void* lib = nullptr;
    bool loaded = false;
    bool ok = false;
    const char* loaded_path = nullptr;
    int version = 0;

    FnGetVersion   get_version = nullptr;
    FnGetArchName  get_arch_name = nullptr;
    FnCreate       create = nullptr;
    FnDestroy      destroy = nullptr;
    FnLayoutCreate layout_create = nullptr;
    FnLayoutDestroy layout_destroy = nullptr;
    FnLayoutSetAttr layout_set_attr = nullptr;
    FnDescCreate   desc_create = nullptr;
    FnDescDestroy  desc_destroy = nullptr;
    FnDescSetAttr  desc_set_attr = nullptr;
    FnPrefCreate   pref_create = nullptr;
    FnPrefDestroy  pref_destroy = nullptr;
    FnPrefSetAttr  pref_set_attr = nullptr;
    FnGetHeuristic get_heuristic = nullptr;
    FnMatmul       matmul = nullptr;
};

template <typename Fn>
inline bool resolve_sym(void* lib, const char* name, Fn& out) noexcept {
    void* sym = dlsym(lib, name);
    if (!sym) return false;
    std::memcpy(&out, &sym, sizeof(out));
    return true;
}

inline ApiTable& get_api_table() noexcept {
    static ApiTable api;
    static std::once_flag once;
    std::call_once(once, []() noexcept {
        api.loaded = true;
        const char* env_disable = std::getenv("NEFON_DISABLE_HIPBLASLT");
        if (env_disable && std::atoi(env_disable) != 0) return;

        const char* env_lib = std::getenv("NEFON_HIPBLASLT_LIB");
        const char* candidates[6] = {
            (env_lib && env_lib[0] != '\0') ? env_lib : nullptr,
            "libhipblaslt.so",
            "libhipblaslt.so.0",
            "libhipblaslt.so.1",
            "/home/hornung/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3/lib/libhipblaslt.so",
            "/opt/rocm/lib/libhipblaslt.so",
        };
        for (const char* path : candidates) {
            if (!path) continue;
            void* handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!handle) continue;
            ApiTable cand{};
            cand.lib = handle;
            cand.loaded = true;
            cand.loaded_path = path;
            const bool resolved =
                resolve_sym(handle, "hipblasLtCreate", cand.create) &&
                resolve_sym(handle, "hipblasLtDestroy", cand.destroy) &&
                resolve_sym(handle, "hipblasLtMatrixLayoutCreate", cand.layout_create) &&
                resolve_sym(handle, "hipblasLtMatrixLayoutDestroy", cand.layout_destroy) &&
                resolve_sym(handle, "hipblasLtMatrixLayoutSetAttribute", cand.layout_set_attr) &&
                resolve_sym(handle, "hipblasLtMatmulDescCreate", cand.desc_create) &&
                resolve_sym(handle, "hipblasLtMatmulDescDestroy", cand.desc_destroy) &&
                resolve_sym(handle, "hipblasLtMatmulDescSetAttribute", cand.desc_set_attr) &&
                resolve_sym(handle, "hipblasLtMatmulPreferenceCreate", cand.pref_create) &&
                resolve_sym(handle, "hipblasLtMatmulPreferenceDestroy", cand.pref_destroy) &&
                resolve_sym(handle, "hipblasLtMatmulPreferenceSetAttribute", cand.pref_set_attr) &&
                resolve_sym(handle, "hipblasLtMatmulAlgoGetHeuristic", cand.get_heuristic) &&
                resolve_sym(handle, "hipblasLtMatmul", cand.matmul);
            if (resolved) {
                // Optional informational symbols.
                (void)resolve_sym(handle, "hipblasLtGetVersion", cand.get_version);
                (void)resolve_sym(handle, "hipblasLtGetArchName", cand.get_arch_name);
                cand.ok = true;
                api = cand;
                return;
            }
            // Keep trying remaining candidate libraries if this one lacks symbols.
            dlclose(handle);
        }
    });
    return api;
}

// sav_mode:
//   0 = no SAV (host scalar alpha)
//   1 = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST (alpha = svh_f32 device vec, host beta)
//   2 = HIPBLASLT_MATMUL_DESC_A_SCALE_MODE = OUTER_VEC_32F (A_SCALE_POINTER = svh_f32, host alpha/beta)
struct CachedAlgo {
    bool valid = false;
    uint8_t sav_mode = 0;
    MatmulAlgo algo{};
    size_t workspace_size = 0;
};

struct CachedEntry {
    ApiTable* api = nullptr;
    MatmulDesc mdesc = nullptr;
    MatrixLayout Adesc = nullptr;
    MatrixLayout Bdesc = nullptr;
    MatrixLayout Cdesc = nullptr;
    MatrixLayout Ddesc = nullptr;
    const float* last_svh_f32 = nullptr;
    CachedAlgo algo{};
};

inline std::atomic<bool>& process_exiting() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}

struct CachedEntryDestroy {
    void operator()(CachedEntry& e) const noexcept {
        if (e.api && !process_exiting().load(std::memory_order_acquire)) {
            if (e.mdesc) e.api->desc_destroy(e.mdesc);
            if (e.Cdesc && e.Cdesc != e.Ddesc) e.api->layout_destroy(e.Cdesc);
            if (e.Ddesc) e.api->layout_destroy(e.Ddesc);
            if (e.Bdesc) e.api->layout_destroy(e.Bdesc);
            if (e.Adesc) e.api->layout_destroy(e.Adesc);
        }
        e = CachedEntry{};
    }
};

using ThreadDescCache = OpenAddressedLruCache<
    AlgoCacheKey, CachedEntry, AlgoCacheKeyHash, CachedEntryDestroy, 128, 256>;

inline ThreadDescCache& get_thread_desc_cache() noexcept {
    thread_local ThreadDescCache cache;
    // Register exit guard AFTER the first thread_local cache is created so
    // LIFO atexit marks process_exiting() before main's ~ThreadDescCache runs.
    static std::once_flag atexit_once;
    std::call_once(atexit_once, []() noexcept {
        std::atexit([]() noexcept {
            process_exiting().store(true, std::memory_order_release);
        });
    });
    return cache;
}

struct State {
    std::mutex mtx;
    std::unordered_map<void*, Handle> stream_handles;
    std::unordered_map<AlgoCacheKey, CachedAlgo, AlgoCacheKeyHash> algo_cache;
    // Intentionally leak handles/library at process exit to avoid static
    // destruction ordering issues with ROCm/HSA teardown.
};

inline State& get_state() noexcept {
    static State st;
    return st;
}

inline Handle get_handle_locked(ApiTable& api, State& st, Stream stream) noexcept {
    auto it = st.stream_handles.find(stream);
    if (it != st.stream_handles.end()) return it->second;
    Handle h = nullptr;
    if (api.create(&h) != STATUS_SUCCESS || h == nullptr) return nullptr;
    if (api.version == 0 && api.get_version) {
        int v = 0;
        if (api.get_version(h, &v) == STATUS_SUCCESS) api.version = v;
    }
    st.stream_handles.emplace(stream, h);
    return h;
}

// Lock-free thread-local fast-path for stream -> Handle lookup.
inline Handle get_handle_tls(ApiTable& api, Stream stream) noexcept {
    struct Slot {
        Stream stream = nullptr;
        Handle handle = nullptr;
        bool valid = false;
    };
    thread_local Slot tls[8]{};
    thread_local size_t rr = 0;
    for (int i = 0; i < 8; ++i) {
        if (tls[i].valid && tls[i].stream == stream) return tls[i].handle;
    }
    Handle h = nullptr;
    {
        State& st = get_state();
        std::lock_guard<std::mutex> lock(st.mtx);
        h = get_handle_locked(api, st, stream);
    }
    if (h) {
        tls[rr & 7] = Slot{stream, h, true};
        ++rr;
    }
    return h;
}

inline bool configure_layout(
    ApiTable& api,
    MatrixLayout* out,
    int32_t dtype,
    uint64_t rows,
    uint64_t cols,
    int64_t ld,
    int32_t batch_count,
    int64_t stride_batch
) noexcept {
    if (api.layout_create(out, dtype, rows, cols, ld) != STATUS_SUCCESS) return false;
    const int32_t order = ORDER_COL;
    if (api.layout_set_attr(*out, MATRIX_LAYOUT_ORDER, &order, sizeof(order)) != STATUS_SUCCESS) {
        api.layout_destroy(*out);
        *out = nullptr;
        return false;
    }
    if (batch_count > 1) {
        const int32_t bmode = BATCH_MODE_STRIDED;
        if (api.layout_set_attr(*out, MATRIX_LAYOUT_BATCH_MODE, &bmode, sizeof(bmode)) != STATUS_SUCCESS ||
            api.layout_set_attr(*out, MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)) != STATUS_SUCCESS ||
            api.layout_set_attr(*out, MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_batch, sizeof(stride_batch)) != STATUS_SUCCESS) {
            api.layout_destroy(*out);
            *out = nullptr;
            return false;
        }
    }
    return true;
}

inline bool configure_desc(
    ApiTable& api,
    MatmulDesc* out,
    int32_t opA,
    int32_t opB,
    uint8_t sav_mode,
    const float* svh_f32
) noexcept {
    if (api.desc_create(out, COMPUTE_32F, DATA_R_32F) != STATUS_SUCCESS) return false;
    const uint32_t epilogue = EPILOGUE_DEFAULT;
    if (api.desc_set_attr(*out, MATMUL_DESC_TRANSA, &opA, sizeof(opA)) != STATUS_SUCCESS ||
        api.desc_set_attr(*out, MATMUL_DESC_TRANSB, &opB, sizeof(opB)) != STATUS_SUCCESS ||
        api.desc_set_attr(*out, MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) != STATUS_SUCCESS) {
        api.desc_destroy(*out);
        *out = nullptr;
        return false;
    }
    if (sav_mode == 1) {
        const int32_t pmode = POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
        if (api.desc_set_attr(*out, MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != STATUS_SUCCESS) {
            api.desc_destroy(*out);
            *out = nullptr;
            return false;
        }
    } else if (sav_mode == 2) {
        const int32_t pmode = POINTER_MODE_HOST;
        const int32_t smode = MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        const void* sptr = static_cast<const void*>(svh_f32);
        if (api.desc_set_attr(*out, MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != STATUS_SUCCESS ||
            api.desc_set_attr(*out, MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) != STATUS_SUCCESS ||
            api.desc_set_attr(*out, MATMUL_DESC_A_SCALE_POINTER, &sptr, sizeof(sptr)) != STATUS_SUCCESS) {
            api.desc_destroy(*out);
            *out = nullptr;
            return false;
        }
    } else {
        const int32_t pmode = POINTER_MODE_HOST;
        if (api.desc_set_attr(*out, MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != STATUS_SUCCESS) {
            api.desc_destroy(*out);
            *out = nullptr;
            return false;
        }
    }
    return true;
}

inline int32_t normalize_op(int32_t op) noexcept {
    if (op == OP_N || op == OP_T) return op;
    if (op == 0) return OP_N;
    if (op == 1) return OP_T;
    return op;
}

inline bool matmul_impl(
    int32_t opA_in,
    int32_t opB_in,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* A,
    int64_t lda,
    int64_t strideA,
    const void* B,
    int64_t ldb,
    int64_t strideB,
    const void* C,
    int64_t ldc,
    int64_t strideC,
    void* D,
    int64_t ldd,
    int64_t strideD,
    int32_t batch_count,
    int32_t out_type,
    const float* svh_f32,
    float alpha_scalar,
    float beta_scalar,
    void* workspace,
    size_t workspace_bytes,
    void* stream
) noexcept {
    ApiTable& api = get_api_table();
    if (!api.ok) return false;
    if (!A || !B || !D || m <= 0 || n <= 0 || k <= 0 || batch_count <= 0) return false;
    if (svh_f32 && beta_scalar != 0.0f && batch_count <= 0) return false;

    // Require 16B alignment on workspace pointer if provided.
    void* eff_ws = workspace;
    size_t eff_ws_bytes = std::min(workspace_bytes, MAX_DEFAULT_WORKSPACE_BYTES);
    if (eff_ws == nullptr || (reinterpret_cast<uintptr_t>(eff_ws) & 15ULL) != 0ULL) {
        eff_ws = nullptr;
        eff_ws_bytes = 0;
    }

    const int32_t opA = normalize_op(opA_in);
    const int32_t opB = normalize_op(opB_in);
    if ((opA != OP_N && opA != OP_T) || (opB != OP_N && opB != OP_T)) return false;

    const bool c_is_d = (C == nullptr || C == D);
    const void* eff_C = c_is_d ? D : C;
    const int64_t eff_ldc = c_is_d ? ldd : ldc;
    const int64_t eff_strideC = c_is_d ? strideD : strideC;

    const uint64_t a_rows = static_cast<uint64_t>((opA == OP_N) ? m : k);
    const uint64_t a_cols = static_cast<uint64_t>((opA == OP_N) ? k : m);
    const uint64_t b_rows = static_cast<uint64_t>((opB == OP_N) ? k : n);
    const uint64_t b_cols = static_cast<uint64_t>((opB == OP_N) ? n : k);

    const bool has_sav = (svh_f32 != nullptr);

    // Build cache key; bucket workspace ceiling so minor scratch jitter hits cache.
    const size_t ws_bucket = (eff_ws_bytes == 0) ? 0ULL
                           : (eff_ws_bytes >= (32ULL << 20)) ? (32ULL << 20)
                           : (eff_ws_bytes >= (16ULL << 20)) ? (16ULL << 20)
                           : (eff_ws_bytes >= (8ULL << 20))  ? (8ULL << 20)
                           : (eff_ws_bytes >= (4ULL << 20))  ? (4ULL << 20)
                           : (eff_ws_bytes >= (1ULL << 20))  ? (1ULL << 20)
                           : 0ULL;

    AlgoCacheKey key{};
    key.opA = opA;
    key.opB = opB;
    key.out_type = out_type;
    key.batch = batch_count;
    key.m = m;
    key.n = n;
    key.k = k;
    key.lda = lda;
    key.ldb = ldb;
    key.ldc = eff_ldc;
    key.ldd = ldd;
    key.strideA = strideA;
    key.strideB = strideB;
    key.strideC = eff_strideC;
    key.strideD = strideD;
    key.has_sav = has_sav ? 1 : 0;
    key.c_is_d = c_is_d ? 1 : 0;
    key.max_ws_bytes = ws_bucket;

    Handle handle = get_handle_tls(api, stream);
    if (!handle) return false;

    ThreadDescCache& desc_cache = get_thread_desc_cache();
    CachedEntry* entry = desc_cache.find(key);

    if (entry == nullptr) {
        // Cache miss: build layouts + fetch/query algorithm, then store in TLS LRU cache.
        CachedEntry cand{};
        cand.api = &api;
        if (!configure_layout(api, &cand.Adesc, DATA_R_16F, a_rows, a_cols, lda, batch_count, strideA) ||
            !configure_layout(api, &cand.Bdesc, DATA_R_16F, b_rows, b_cols, ldb, batch_count, strideB) ||
            !configure_layout(api, &cand.Ddesc, out_type, static_cast<uint64_t>(m), static_cast<uint64_t>(n),
                              ldd, batch_count, strideD)) {
            CachedEntryDestroy{}(cand);
            return false;
        }
        if (c_is_d) {
            cand.Cdesc = cand.Ddesc;
        } else if (!configure_layout(api, &cand.Cdesc, out_type, static_cast<uint64_t>(m),
                                     static_cast<uint64_t>(n), eff_ldc, batch_count, eff_strideC)) {
            CachedEntryDestroy{}(cand);
            return false;
        }

        // First consult shared process-wide heuristic cache under lock so a
        // new thread avoids re-running hipblasLtMatmulAlgoGetHeuristic.
        bool found_algo = false;
        CachedAlgo shared_algo{};
        {
            State& st = get_state();
            std::lock_guard<std::mutex> lock(st.mtx);
            auto it = st.algo_cache.find(key);
            if (it != st.algo_cache.end()) {
                shared_algo = it->second;
                found_algo = true;
            }
        }

        if (found_algo) {
            cand.algo = shared_algo;
            if (cand.algo.valid) {
                if (!configure_desc(api, &cand.mdesc, opA, opB, cand.algo.sav_mode, svh_f32)) {
                    CachedEntryDestroy{}(cand);
                    return false;
                }
                cand.last_svh_f32 = (cand.algo.sav_mode == 2) ? svh_f32 : nullptr;
            }
        } else {
            MatmulPreference pref = nullptr;
            if (api.pref_create(&pref) != STATUS_SUCCESS || !pref) {
                CachedEntryDestroy{}(cand);
                return false;
            }
            const uint64_t max_ws = static_cast<uint64_t>(ws_bucket);
            if (api.pref_set_attr(pref, MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != STATUS_SUCCESS) {
                api.pref_destroy(pref);
                CachedEntryDestroy{}(cand);
                return false;
            }

            const uint8_t try_modes[2] = {
                static_cast<uint8_t>(has_sav ? 1 : 0),
                static_cast<uint8_t>(has_sav ? 2 : 0),
            };
            const int num_try = has_sav ? 2 : 1;

            for (int ti = 0; ti < num_try; ++ti) {
                const uint8_t sm = try_modes[ti];
                MatmulDesc cand_desc = nullptr;
                if (!configure_desc(api, &cand_desc, opA, opB, sm, svh_f32)) continue;
                constexpr int kMaxResults = 8;
                HeuristicResult results[kMaxResults]{};
                int returned = 0;
                const int32_t hst = api.get_heuristic(
                    handle, cand_desc, cand.Adesc, cand.Bdesc, cand.Cdesc, cand.Ddesc,
                    pref, kMaxResults, results, &returned);
                if (hst == STATUS_SUCCESS && returned > 0) {
                    for (int r = 0; r < returned; ++r) {
                        if (results[r].state == STATUS_SUCCESS &&
                            results[r].workspaceSize <= eff_ws_bytes) {
                            cand.algo.valid = true;
                            cand.algo.sav_mode = sm;
                            cand.algo.algo = results[r].algo;
                            cand.algo.workspace_size = results[r].workspaceSize;
                            cand.mdesc = cand_desc;
                            cand.last_svh_f32 = (sm == 2) ? svh_f32 : nullptr;
                            cand_desc = nullptr;
                            break;
                        }
                    }
                }
                if (cand_desc) api.desc_destroy(cand_desc);
                if (cand.algo.valid) break;
            }
            api.pref_destroy(pref);
            {
                State& st = get_state();
                std::lock_guard<std::mutex> lock(st.mtx);
                st.algo_cache.emplace(key, cand.algo);
            }
        }

        if (!cand.algo.valid) {
            // Destroy unused layout descriptors before caching negative sentinel.
            CachedEntryDestroy{}(cand);
            cand.api = &api;
            cand.algo.valid = false;
            desc_cache.insert(key, cand);
            return false;
        }
        entry = desc_cache.insert(key, cand);
    }

    if (!entry->algo.valid || entry->algo.workspace_size > eff_ws_bytes) {
        return false;
    }

    // For sav_mode==2 (OUTER_VEC_32F), update A_SCALE_POINTER only if it changed.
    if (entry->algo.sav_mode == 2 && entry->last_svh_f32 != svh_f32) {
        const void* sptr = static_cast<const void*>(svh_f32);
        if (api.desc_set_attr(entry->mdesc, MATMUL_DESC_A_SCALE_POINTER, &sptr, sizeof(sptr)) != STATUS_SUCCESS) {
            desc_cache.erase(key);
            return false;
        }
        entry->last_svh_f32 = svh_f32;
    }

    const float one_f32 = 1.0f;
    const void* alpha_ptr = (entry->algo.sav_mode == 1)
        ? static_cast<const void*>(svh_f32)
        : ((entry->algo.sav_mode == 2) ? static_cast<const void*>(&one_f32)
                                       : static_cast<const void*>(&alpha_scalar));
    const void* beta_ptr = static_cast<const void*>(&beta_scalar);

    const int32_t st_mm = api.matmul(
        handle, entry->mdesc,
        alpha_ptr,
        A, entry->Adesc,
        B, entry->Bdesc,
        beta_ptr,
        eff_C, entry->Cdesc,
        D, entry->Ddesc,
        &entry->algo.algo,
        (entry->algo.workspace_size > 0) ? eff_ws : nullptr,
        entry->algo.workspace_size,
        stream);

    if (st_mm != STATUS_SUCCESS) {
        // Evict stale descriptor entry on error so callers can cleanly fall back
        // and subsequent calls re-query heuristic.
        desc_cache.erase(key);
        return false;
    }
    return true;
}

} // namespace detail

inline bool available() noexcept {
    return detail::get_api_table().ok;
}

inline int loaded_version() noexcept {
    return detail::get_api_table().version;
}

inline const char* loaded_path() noexcept {
    return detail::get_api_table().loaded_path;
}

inline bool strided_batched_hh(
    int32_t opA,
    int32_t opB,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* A,
    int64_t lda,
    int64_t strideA,
    const void* B,
    int64_t ldb,
    int64_t strideB,
    void* D,
    int64_t ldd,
    int64_t strideD,
    int32_t batch_count,
    const float* svh_f32 = nullptr,
    void* workspace = nullptr,
    size_t workspace_bytes = 0,
    void* stream = nullptr,
    float alpha_scalar = 1.0f,
    float beta_scalar = 0.0f,
    const void* C = nullptr,
    int64_t ldc = 0,
    int64_t strideC = 0
) noexcept {
    return detail::matmul_impl(
        opA, opB, m, n, k,
        A, lda, strideA,
        B, ldb, strideB,
        C, ldc, strideC,
        D, ldd, strideD,
        batch_count, DATA_R_16F,
        svh_f32, alpha_scalar, beta_scalar,
        workspace, workspace_bytes, stream);
}

inline bool gemm_hh_sav(
    int32_t opA,
    int32_t opB,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* A,
    int64_t lda,
    const void* B,
    int64_t ldb,
    void* D,
    int64_t ldd,
    const float* svh_f32 = nullptr,
    void* workspace = nullptr,
    size_t workspace_bytes = 0,
    void* stream = nullptr,
    float alpha_scalar = 1.0f,
    float beta_scalar = 0.0f,
    const void* C = nullptr,
    int64_t ldc = 0
) noexcept {
    return detail::matmul_impl(
        opA, opB, m, n, k,
        A, lda, 0,
        B, ldb, 0,
        C, ldc, 0,
        D, ldd, 0,
        1, DATA_R_16F,
        svh_f32, alpha_scalar, beta_scalar,
        workspace, workspace_bytes, stream);
}

// Optional FP32-output (HS_HPA) path when caller prefers fused FP32 output over
// HH_HH + coalesced f16_to_f32.
inline bool gemm_hs_sav(
    int32_t opA,
    int32_t opB,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* A,
    int64_t lda,
    const void* B,
    int64_t ldb,
    void* D_f32,
    int64_t ldd,
    const float* svh_f32 = nullptr,
    void* workspace = nullptr,
    size_t workspace_bytes = 0,
    void* stream = nullptr,
    float alpha_scalar = 1.0f,
    float beta_scalar = 0.0f,
    const void* C_f32 = nullptr,
    int64_t ldc = 0
) noexcept {
    return detail::matmul_impl(
        opA, opB, m, n, k,
        A, lda, 0,
        B, ldb, 0,
        C_f32, ldc, 0,
        D_f32, ldd, 0,
        1, DATA_R_32F,
        svh_f32, alpha_scalar, beta_scalar,
        workspace, workspace_bytes, stream);
}

} // namespace hipblaslt
} // namespace hf

#else

namespace hf {
namespace hipblaslt {

inline bool available() noexcept { return false; }
inline int loaded_version() noexcept { return 0; }
inline const char* loaded_path() noexcept { return nullptr; }

inline bool strided_batched_hh(
    int32_t, int32_t, int64_t, int64_t, int64_t,
    const void*, int64_t, int64_t,
    const void*, int64_t, int64_t,
    void*, int64_t, int64_t,
    int32_t,
    const float* = nullptr,
    void* = nullptr,
    size_t = 0,
    void* = nullptr,
    float = 1.0f,
    float = 0.0f,
    const void* = nullptr,
    int64_t = 0,
    int64_t = 0
) noexcept { return false; }

inline bool gemm_hh_sav(
    int32_t, int32_t, int64_t, int64_t, int64_t,
    const void*, int64_t,
    const void*, int64_t,
    void*, int64_t,
    const float* = nullptr,
    void* = nullptr,
    size_t = 0,
    void* = nullptr,
    float = 1.0f,
    float = 0.0f,
    const void* = nullptr,
    int64_t = 0
) noexcept { return false; }

inline bool gemm_hs_sav(
    int32_t, int32_t, int64_t, int64_t, int64_t,
    const void*, int64_t,
    const void*, int64_t,
    void*, int64_t,
    const float* = nullptr,
    void* = nullptr,
    size_t = 0,
    void* = nullptr,
    float = 1.0f,
    float = 0.0f,
    const void* = nullptr,
    int64_t = 0
) noexcept { return false; }

} // namespace hipblaslt
} // namespace hf

#endif
