// Standalone Day-1 Pop!_OS Micro-Benchmark: Retained AQL Queue Replay vs hipLaunch / hipGraphLaunch
// Blueprint: w66_pm4_aql_replay_popos_blueprint.md §4-§5
//
// Compiles offline or natively on ROCm 10.3 Linux with the exact blueprint command:
//   "$ROCM/bin/hipcc" -O3 --offload-arch=gfx1100
//     -I"$ROCM/include" -L"$ROCM/lib" -lhsa-runtime64
//     nefon/tools/pm4_aql_replay_bench.cpp -o /tmp/pm4_aql_replay_bench
//
// Variants:
//   V0: hipModuleLaunchKernel loop (N nodes, default stream)
//   V1: hipGraphLaunch (N nodes captured with multi-stream fork/join matching DAG concurrency)
//   V2: Tier-1 Direct hsa_queue_t AQL (pre-baked packets, persistent kernarg slab, SYSTEM fences, 1 doorbell)
//   V3: Tier-2 Direct hsa_queue_t AQL Coalesced (AGENT fences on internal edges, BARRIER header bit,
//       SYSTEM acquire on packet [0]/root wave, BARRIER=1 & SYSTEM release on final packet [N-1])
//
// Offline self-test (0% GPU):
//   /tmp/pm4_aql_replay_bench --selftest-hsaco /path/to/kernel.elf

#include <hip/hip_runtime.h>

#if defined(__linux__)
#include <dlfcn.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if !defined(__linux__)
int main() {
    std::fprintf(stderr, "pm4_aql_replay_bench requires native Linux with amdkfd and ROCm 10.3.\n");
    return 2;
}
#else

static_assert(sizeof(hsa_kernel_dispatch_packet_t) == 64,
              "hsa_kernel_dispatch_packet_t must be 64 bytes");

namespace {

constexpr uint64_t kWaitTimeoutNs = 2'000'000'000ULL; // Mandatory 2s guard against CP hangs
constexpr uint32_t kMinRingCapacity = 4096u;
constexpr uint32_t kFlagRoot = 1u << 0;
constexpr uint32_t kFlagFaninWriter = 1u << 1;
constexpr uint32_t kFlagFaninConsumer = 1u << 2;
constexpr uint32_t kFlagFinal = 1u << 3;

const char* kBenchKernelSrc = R"HIP(
extern "C" __global__ void bench_dag_node(
    unsigned long long* state,
    unsigned long long* fanin,
    unsigned long long* step_counter,
    unsigned long long* out_checksum,
    unsigned long long delay_ticks,
    unsigned int node_id,
    unsigned int prev_idx,
    unsigned int fanin_idx,
    unsigned int flags,
    unsigned long long step_salt)
{
    unsigned long long val = 0ULL;
    if ((flags & 1u) != 0u) {
        unsigned long long s = step_salt;
        if (s == 0ULL) {
            s = *step_counter + 1ULL;
            *step_counter = s;
        }
        val = s ^ 0x9e3779b97f4a7c15ULL ^ static_cast<unsigned long long>(node_id);
    } else if ((flags & 4u) != 0u) {
        unsigned long long sum = fanin[fanin_idx];
        fanin[fanin_idx] = 0ULL;
        val = (state[prev_idx] ^ sum) ^ static_cast<unsigned long long>(node_id);
    } else {
        val = state[prev_idx] ^ static_cast<unsigned long long>(node_id);
    }

    // splitmix64 finalizer
    val += 0x9e3779b97f4a7c15ULL;
    val = (val ^ (val >> 30)) * 0xbf58476d1ce4e5b9ULL;
    val = (val ^ (val >> 27)) * 0x94d049bb133111ebULL;
    val = val ^ (val >> 31);

    if (delay_ticks > 0ULL) {
        const unsigned long long t0 = __builtin_readsteadycounter();
        while ((__builtin_readsteadycounter() - t0) < delay_ticks) {
            __builtin_amdgcn_s_sleep(1);
        }
    }

    state[node_id] = val;
    if ((flags & 2u) != 0u) {
        __atomic_fetch_add(&fanin[fanin_idx], val, __ATOMIC_RELAXED);
    }
    if ((flags & 8u) != 0u) {
        *out_checksum = val;
    }
}
)HIP";

inline uint64_t mix64_cpu(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint16_t make_header(hsa_packet_type_t type,
                               bool barrier,
                               hsa_fence_scope_t acq,
                               hsa_fence_scope_t rel) noexcept {
    return static_cast<uint16_t>(
        (static_cast<uint16_t>(type) << HSA_PACKET_HEADER_TYPE) |
        (barrier ? (1u << HSA_PACKET_HEADER_BARRIER) : 0u) |
        (static_cast<uint16_t>(acq) << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (static_cast<uint16_t>(rel) << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

constexpr uint16_t make_setup(uint16_t dims) noexcept {
    return static_cast<uint16_t>(dims << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
}

uint32_t next_pow2(uint32_t x) noexcept {
    if (x == 0u) return 1u;
    uint32_t v = x - 1u;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

size_t align_up(size_t v, size_t a) noexcept {
    if (a == 0u) return v;
    const size_t r = v % a;
    return r == 0u ? v : v + (a - r);
}

bool is_pow2_u32(uint32_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

uint64_t ns_to_hsa_ticks(uint64_t ns, uint64_t freq_hz) noexcept {
    if (ns == 0u || freq_hz == 0u) return 0u;
    const __uint128_t prod = static_cast<__uint128_t>(ns) * static_cast<__uint128_t>(freq_hz);
    const __uint128_t ticks = prod / static_cast<__uint128_t>(1'000'000'000ULL);
    if (ticks == 0u) return 1u;
    if (ticks > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ticks);
}

struct PciBdf {
    uint32_t domain = 0;
    uint32_t bus = 0;
    uint32_t device = 0;
    uint32_t function = 0;
    bool valid = false;
};

bool parse_pci_bus_id(const char* s, PciBdf* out) noexcept {
    if (!s || !out) return false;
    unsigned int dom = 0, bus = 0, dev = 0, func = 0;
    char extra = '\0';
    if (std::sscanf(s, "%x:%x:%x.%x%c", &dom, &bus, &dev, &func, &extra) != 4) return false;
    if (bus > 0xFFu || dev > 0x1Fu || func > 0x7u) return false;
    *out = PciBdf{dom, bus, dev, func, true};
    return true;
}

uint32_t pack_hsa_bdfid(const PciBdf& b) noexcept {
    return ((b.bus & 0xFFu) << 8) | ((b.device & 0x1Fu) << 3) | (b.function & 0x7u);
}

struct alignas(8) BenchKernarg {
    uint64_t state_ptr = 0;
    uint64_t fanin_ptr = 0;
    uint64_t step_ptr = 0;
    uint64_t out_checksum_ptr = 0;
    uint64_t delay_ticks = 0;
    uint32_t node_id = 0;
    uint32_t prev_idx = 0;
    uint32_t fanin_idx = 0;
    uint32_t flags = 0;
    uint64_t step_salt = 0;
};
static_assert(sizeof(BenchKernarg) == 64, "BenchKernarg must match natural 64-byte kernel ABI");

// ============================================================================
// Minimal bounds-checked ELF64 .note (NT_AMDGPU_METADATA) MsgPack decoder (COV5)
// ============================================================================
struct MsgMember;

struct MsgVal {
    enum Kind { Nil, Bool, UInt, Int, Float, Str, Array, Map } kind = Nil;
    bool b = false;
    uint64_t u = 0;
    int64_t i = 0;
    std::string s;
    std::vector<MsgVal> arr;
    std::vector<MsgMember> map;

    MsgVal() = default;
    ~MsgVal();
    MsgVal(const MsgVal&);
    MsgVal(MsgVal&&) noexcept;
    MsgVal& operator=(const MsgVal&);
    MsgVal& operator=(MsgVal&&) noexcept;

    const MsgVal* find(const char* key) const;
    bool as_u64(uint64_t* out) const {
        if (kind == UInt) { *out = u; return true; }
        if (kind == Int && i >= 0) { *out = static_cast<uint64_t>(i); return true; }
        return false;
    }
};

struct MsgMember {
    std::string first;
    MsgVal second;
    MsgMember() = default;
    MsgMember(std::string k, MsgVal v) : first(std::move(k)), second(std::move(v)) {}
};

inline MsgVal::~MsgVal() = default;
inline MsgVal::MsgVal(const MsgVal&) = default;
inline MsgVal::MsgVal(MsgVal&&) noexcept = default;
inline MsgVal& MsgVal::operator=(const MsgVal&) = default;
inline MsgVal& MsgVal::operator=(MsgVal&&) noexcept = default;

inline const MsgVal* MsgVal::find(const char* key) const {
    if (kind != Map) return nullptr;
    for (const auto& kv : map) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

struct MsgReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool read_bytes(void* dst, size_t n) {
        if (n > size - pos) return false;
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
    bool read_u8(uint8_t* out) { return read_bytes(out, 1); }
    bool read_be16(uint16_t* out) {
        uint8_t b[2]; if (!read_bytes(b, 2)) return false;
        *out = static_cast<uint16_t>((uint16_t(b[0]) << 8) | b[1]); return true;
    }
    bool read_be32(uint32_t* out) {
        uint8_t b[4]; if (!read_bytes(b, 4)) return false;
        *out = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | b[3]; return true;
    }
    bool read_be64(uint64_t* out) {
        uint8_t b[8]; if (!read_bytes(b, 8)) return false;
        *out = (uint64_t(b[0]) << 56) | (uint64_t(b[1]) << 48) | (uint64_t(b[2]) << 40) | (uint64_t(b[3]) << 32) |
               (uint64_t(b[4]) << 24) | (uint64_t(b[5]) << 16) | (uint64_t(b[6]) << 8) | uint64_t(b[7]);
        return true;
    }
    bool read_str(size_t n, std::string* out) {
        if (n > size - pos) return false;
        out->assign(reinterpret_cast<const char*>(data + pos), n);
        pos += n;
        return true;
    }
    bool decode(MsgVal* out, int depth = 0) {
        if (depth > 32) return false;
        uint8_t tag = 0;
        if (!read_u8(&tag)) return false;
        if (tag <= 0x7Fu) { out->kind = MsgVal::UInt; out->u = tag; return true; }
        if (tag >= 0xE0u) { out->kind = MsgVal::Int; out->i = static_cast<int8_t>(tag); return true; }
        if (tag >= 0xA0u && tag <= 0xBFu) { out->kind = MsgVal::Str; return read_str(tag & 0x1Fu, &out->s); }
        if (tag >= 0x90u && tag <= 0x9Fu) {
            out->kind = MsgVal::Array;
            const size_t cnt = tag & 0x0Fu;
            out->arr.resize(cnt);
            for (size_t k = 0; k < cnt; ++k) if (!decode(&out->arr[k], depth + 1)) return false;
            return true;
        }
        if (tag >= 0x80u && tag <= 0x8Fu) {
            out->kind = MsgVal::Map;
            const size_t cnt = tag & 0x0Fu;
            out->map.reserve(cnt);
            for (size_t k = 0; k < cnt; ++k) {
                MsgVal kv, vv;
                if (!decode(&kv, depth + 1) || kv.kind != MsgVal::Str || !decode(&vv, depth + 1)) return false;
                out->map.emplace_back(std::move(kv.s), std::move(vv));
            }
            return true;
        }
        switch (tag) {
            case 0xC0u: out->kind = MsgVal::Nil; return true;
            case 0xC2u: out->kind = MsgVal::Bool; out->b = false; return true;
            case 0xC3u: out->kind = MsgVal::Bool; out->b = true; return true;
            case 0xC4u: { uint8_t n = 0; if (!read_u8(&n) || n > size - pos) return false; pos += n; out->kind = MsgVal::Nil; return true; }
            case 0xC5u: { uint16_t n = 0; if (!read_be16(&n) || n > size - pos) return false; pos += n; out->kind = MsgVal::Nil; return true; }
            case 0xC6u: { uint32_t n = 0; if (!read_be32(&n) || n > size - pos) return false; pos += n; out->kind = MsgVal::Nil; return true; }
            case 0xCAu: { uint32_t skip = 0; if (!read_be32(&skip)) return false; out->kind = MsgVal::Float; return true; }
            case 0xCBu: { uint64_t skip = 0; if (!read_be64(&skip)) return false; out->kind = MsgVal::Float; return true; }
            case 0xCCu: { uint8_t v = 0; if (!read_u8(&v)) return false; out->kind = MsgVal::UInt; out->u = v; return true; }
            case 0xCDu: { uint16_t v = 0; if (!read_be16(&v)) return false; out->kind = MsgVal::UInt; out->u = v; return true; }
            case 0xCEu: { uint32_t v = 0; if (!read_be32(&v)) return false; out->kind = MsgVal::UInt; out->u = v; return true; }
            case 0xCFu: { uint64_t v = 0; if (!read_be64(&v)) return false; out->kind = MsgVal::UInt; out->u = v; return true; }
            case 0xD0u: { uint8_t v = 0; if (!read_u8(&v)) return false; out->kind = MsgVal::Int; out->i = static_cast<int8_t>(v); return true; }
            case 0xD1u: { uint16_t v = 0; if (!read_be16(&v)) return false; out->kind = MsgVal::Int; out->i = static_cast<int16_t>(v); return true; }
            case 0xD2u: { uint32_t v = 0; if (!read_be32(&v)) return false; out->kind = MsgVal::Int; out->i = static_cast<int32_t>(v); return true; }
            case 0xD3u: { uint64_t v = 0; if (!read_be64(&v)) return false; out->kind = MsgVal::Int; out->i = static_cast<int64_t>(v); return true; }
            case 0xD9u: { uint8_t n = 0; if (!read_u8(&n)) return false; out->kind = MsgVal::Str; return read_str(n, &out->s); }
            case 0xDAu: { uint16_t n = 0; if (!read_be16(&n)) return false; out->kind = MsgVal::Str; return read_str(n, &out->s); }
            case 0xDBu: { uint32_t n = 0; if (!read_be32(&n)) return false; out->kind = MsgVal::Str; return read_str(n, &out->s); }
            case 0xDCu: {
                uint16_t cnt = 0; if (!read_be16(&cnt)) return false;
                out->kind = MsgVal::Array; out->arr.resize(cnt);
                for (size_t k = 0; k < cnt; ++k) if (!decode(&out->arr[k], depth + 1)) return false;
                return true;
            }
            case 0xDDu: {
                uint32_t cnt = 0; if (!read_be32(&cnt) || cnt > 100000u) return false;
                out->kind = MsgVal::Array; out->arr.resize(cnt);
                for (size_t k = 0; k < cnt; ++k) if (!decode(&out->arr[k], depth + 1)) return false;
                return true;
            }
            case 0xDEu: {
                uint16_t cnt = 0; if (!read_be16(&cnt)) return false;
                out->kind = MsgVal::Map; out->map.reserve(cnt);
                for (size_t k = 0; k < cnt; ++k) {
                    MsgVal kv, vv;
                    if (!decode(&kv, depth + 1) || kv.kind != MsgVal::Str || !decode(&vv, depth + 1)) return false;
                    out->map.emplace_back(std::move(kv.s), std::move(vv));
                }
                return true;
            }
            case 0xDFu: {
                uint32_t cnt = 0; if (!read_be32(&cnt) || cnt > 100000u) return false;
                out->kind = MsgVal::Map; out->map.reserve(cnt);
                for (size_t k = 0; k < cnt; ++k) {
                    MsgVal kv, vv;
                    if (!decode(&kv, depth + 1) || kv.kind != MsgVal::Str || !decode(&vv, depth + 1)) return false;
                    out->map.emplace_back(std::move(kv.s), std::move(vv));
                }
                return true;
            }
            default: return false;
        }
    }
};

struct KernelArgMeta {
    uint32_t offset = 0;
    uint32_t size = 0;
    std::string value_kind;
};

struct KernelAbiMeta {
    std::string symbol;
    uint32_t kernarg_segment_size = 0;
    uint32_t kernarg_segment_align = 0;
    std::vector<KernelArgMeta> args;
};

template <typename T>
bool read_le(const char* buf, size_t len, size_t off, T* out) {
    if (off > len || sizeof(T) > len - off) return false;
    std::memcpy(out, buf + off, sizeof(T));
    return true;
}

bool scan_elf_note_slice(const char* buf, size_t len, size_t off, size_t sz,
                         const uint8_t** note_data, size_t* note_sz) {
    if (off > len || sz > len - off) return false;
    size_t cur = off;
    const size_t end = off + sz;
    while (cur + 12u <= end) {
        uint32_t namesz = 0, descsz = 0, type = 0;
        if (!read_le(buf, len, cur, &namesz) ||
            !read_le(buf, len, cur + 4u, &descsz) ||
            !read_le(buf, len, cur + 8u, &type)) return false;
        const size_t name_off = cur + 12u;
        const size_t name_padded = align_up(namesz, 4u);
        if (name_padded > end - name_off) return false;
        const size_t desc_off = name_off + name_padded;
        const size_t desc_padded = align_up(descsz, 4u);
        if (desc_padded > end - desc_off) return false;
        if (type == 32u /* NT_AMDGPU_METADATA */ && namesz == 7u &&
            std::memcmp(buf + name_off, "AMDGPU\0", 7u) == 0) {
            *note_data = reinterpret_cast<const uint8_t*>(buf + desc_off);
            *note_sz = descsz;
            return true;
        }
        cur = desc_off + desc_padded;
    }
    return false;
}

bool is_supported_hidden_kind(const std::string& k) {
    return k == "hidden_block_count_x" || k == "hidden_block_count_y" || k == "hidden_block_count_z" ||
           k == "hidden_group_size_x" || k == "hidden_group_size_y" || k == "hidden_group_size_z" ||
           k == "hidden_remainder_x" || k == "hidden_remainder_y" || k == "hidden_remainder_z" ||
           k == "hidden_grid_dims" || k == "hidden_none";
}

bool parse_amdgpu_kernel_abi(const char* hsaco, size_t hsaco_sz,
                             const std::string& target_name,
                             KernelAbiMeta* out, std::string* err) {
    if (hsaco_sz < 64u || hsaco[0] != '\x7f' || hsaco[1] != 'E' || hsaco[2] != 'L' || hsaco[3] != 'F') {
        *err = "HSACO is not an ELF64 image";
        return false;
    }
    if (static_cast<uint8_t>(hsaco[4]) != 2u || static_cast<uint8_t>(hsaco[5]) != 1u) {
        *err = "HSACO must be little-endian ELF64";
        return false;
    }
    uint64_t e_phoff = 0, e_shoff = 0;
    uint16_t e_phentsize = 0, e_phnum = 0, e_shentsize = 0, e_shnum = 0;
    if (!read_le(hsaco, hsaco_sz, 32u, &e_phoff) ||
        !read_le(hsaco, hsaco_sz, 40u, &e_shoff) ||
        !read_le(hsaco, hsaco_sz, 54u, &e_phentsize) ||
        !read_le(hsaco, hsaco_sz, 56u, &e_phnum) ||
        !read_le(hsaco, hsaco_sz, 58u, &e_shentsize) ||
        !read_le(hsaco, hsaco_sz, 60u, &e_shnum)) {
        *err = "truncated ELF64 header";
        return false;
    }

    const uint8_t* meta_ptr = nullptr;
    size_t meta_sz = 0;

    // Scan section headers for SHT_NOTE (7)
    if (e_shoff != 0 && e_shentsize >= 64u) {
        for (uint16_t i = 0; i < e_shnum && !meta_ptr; ++i) {
            const size_t sh = static_cast<size_t>(e_shoff) + static_cast<size_t>(i) * e_shentsize;
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            if (!read_le(hsaco, hsaco_sz, sh + 4u, &sh_type) ||
                !read_le(hsaco, hsaco_sz, sh + 24u, &sh_off) ||
                !read_le(hsaco, hsaco_sz, sh + 32u, &sh_sz)) break;
            if (sh_type == 7u /* SHT_NOTE */) {
                scan_elf_note_slice(hsaco, hsaco_sz, static_cast<size_t>(sh_off),
                                    static_cast<size_t>(sh_sz), &meta_ptr, &meta_sz);
            }
        }
    }
    // Fallback: scan program headers for PT_NOTE (4)
    if (!meta_ptr && e_phoff != 0 && e_phentsize >= 56u) {
        for (uint16_t i = 0; i < e_phnum && !meta_ptr; ++i) {
            const size_t ph = static_cast<size_t>(e_phoff) + static_cast<size_t>(i) * e_phentsize;
            uint32_t p_type = 0;
            uint64_t p_off = 0, p_filesz = 0;
            if (!read_le(hsaco, hsaco_sz, ph, &p_type) ||
                !read_le(hsaco, hsaco_sz, ph + 8u, &p_off) ||
                !read_le(hsaco, hsaco_sz, ph + 32u, &p_filesz)) break;
            if (p_type == 4u /* PT_NOTE */) {
                scan_elf_note_slice(hsaco, hsaco_sz, static_cast<size_t>(p_off),
                                    static_cast<size_t>(p_filesz), &meta_ptr, &meta_sz);
            }
        }
    }
    if (!meta_ptr || meta_sz == 0) {
        *err = "NT_AMDGPU_METADATA note not found in HSACO ELF";
        return false;
    }

    MsgReader r{meta_ptr, meta_sz, 0};
    MsgVal root;
    if (!r.decode(&root) || root.kind != MsgVal::Map) {
        *err = "failed to decode AMDGPU MsgPack metadata";
        return false;
    }
    const MsgVal* kernels = root.find("amdhsa.kernels");
    if (!kernels || kernels->kind != MsgVal::Array || kernels->arr.empty()) {
        *err = "amdhsa.kernels missing or empty in MsgPack metadata";
        return false;
    }

    const MsgVal* chosen = nullptr;
    for (const auto& k : kernels->arr) {
        const MsgVal* nm = k.find(".name");
        const MsgVal* sym = k.find(".symbol");
        if ((nm && nm->kind == MsgVal::Str && nm->s == target_name) ||
            (sym && sym->kind == MsgVal::Str && (sym->s == target_name || sym->s == target_name + ".kd"))) {
            chosen = &k;
            break;
        }
    }
    if (!chosen) {
        *err = "target kernel '" + target_name + "' not found in amdhsa.kernels";
        return false;
    }

    uint64_t ksize = 0, kalign = 0;
    const MsgVal* v_sym = chosen->find(".symbol");
    const MsgVal* v_size = chosen->find(".kernarg_segment_size");
    const MsgVal* v_align = chosen->find(".kernarg_segment_align");
    if (!v_sym || v_sym->kind != MsgVal::Str || !v_size || !v_size->as_u64(&ksize) ||
        !v_align || !v_align->as_u64(&kalign) || kalign == 0 || kalign > (1u << 20) ||
        !is_pow2_u32(static_cast<uint32_t>(kalign)) || ksize > (1u << 24)) {
        *err = "invalid .symbol/.kernarg_segment_size/.kernarg_segment_align in metadata";
        return false;
    }

    out->symbol = v_sym->s;
    out->kernarg_segment_size = static_cast<uint32_t>(ksize);
    out->kernarg_segment_align = static_cast<uint32_t>(kalign);
    out->args.clear();

    const MsgVal* v_args = chosen->find(".args");
    if (!v_args || v_args->kind != MsgVal::Array) {
        *err = ".args missing in kernel metadata";
        return false;
    }
    for (const auto& a : v_args->arr) {
        uint64_t off = 0, sz = 0;
        const MsgVal* v_off = a.find(".offset");
        const MsgVal* v_sz = a.find(".size");
        const MsgVal* v_kind = a.find(".value_kind");
        if (!v_off || !v_off->as_u64(&off) || !v_sz || !v_sz->as_u64(&sz) ||
            !v_kind || v_kind->kind != MsgVal::Str) {
            *err = "malformed entry in kernel .args metadata";
            return false;
        }
        if (off > out->kernarg_segment_size || sz > out->kernarg_segment_size - off) {
            *err = "kernel arg offset/size exceeds .kernarg_segment_size";
            return false;
        }
        if (v_kind->s.rfind("hidden_", 0) == 0 && !is_supported_hidden_kind(v_kind->s)) {
            *err = "unsupported COV5 hidden argument kind: " + v_kind->s;
            return false;
        }
        out->args.push_back(KernelArgMeta{static_cast<uint32_t>(off), static_cast<uint32_t>(sz), v_kind->s});
    }
    return true;
}

bool populate_hidden_args(uint8_t* slot, const KernelAbiMeta& abi,
                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                          uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
                          uint16_t dims, std::string* err) {
    auto write_val = [&](const KernelArgMeta& a, uint64_t val) -> bool {
        if (a.size == 2u) {
            const uint16_t v = static_cast<uint16_t>(val);
            std::memcpy(slot + a.offset, &v, 2u);
        } else if (a.size == 4u) {
            const uint32_t v = static_cast<uint32_t>(val);
            std::memcpy(slot + a.offset, &v, 4u);
        } else if (a.size == 8u) {
            std::memcpy(slot + a.offset, &val, 8u);
        } else {
            *err = "unexpected hidden arg size " + std::to_string(a.size) + " for " + a.value_kind;
            return false;
        }
        return true;
    };

    for (const auto& a : abi.args) {
        if (a.value_kind.rfind("hidden_", 0) != 0) continue;
        if (a.value_kind == "hidden_none") continue;
        if (a.value_kind == "hidden_block_count_x") { if (!write_val(a, grid_x / wg_x)) return false; }
        else if (a.value_kind == "hidden_block_count_y") { if (!write_val(a, grid_y / wg_y)) return false; }
        else if (a.value_kind == "hidden_block_count_z") { if (!write_val(a, grid_z / wg_z)) return false; }
        else if (a.value_kind == "hidden_group_size_x") { if (!write_val(a, wg_x)) return false; }
        else if (a.value_kind == "hidden_group_size_y") { if (!write_val(a, wg_y)) return false; }
        else if (a.value_kind == "hidden_group_size_z") { if (!write_val(a, wg_z)) return false; }
        else if (a.value_kind == "hidden_remainder_x") { if (!write_val(a, grid_x % wg_x)) return false; }
        else if (a.value_kind == "hidden_remainder_y") { if (!write_val(a, grid_y % wg_y)) return false; }
        else if (a.value_kind == "hidden_remainder_z") { if (!write_val(a, grid_z % wg_z)) return false; }
        else if (a.value_kind == "hidden_grid_dims") { if (!write_val(a, dims)) return false; }
        else {
            *err = "unsupported hidden arg kind: " + a.value_kind;
            return false;
        }
    }
    return true;
}

bool validate_explicit_abi(const KernelAbiMeta& abi, std::string* err) {
    static constexpr uint32_t kExpOff[10] = {0, 8, 16, 24, 32, 40, 44, 48, 52, 56};
    static constexpr uint32_t kExpSz[10] = {8, 8, 8, 8, 8, 4, 4, 4, 4, 8};
    size_t exp_idx = 0;
    for (const auto& a : abi.args) {
        if (a.value_kind.rfind("hidden_", 0) == 0) continue;
        if (exp_idx >= 10u) {
            *err = "HSACO declares more than 10 explicit arguments";
            return false;
        }
        if (a.offset != kExpOff[exp_idx] || a.size != kExpSz[exp_idx]) {
            *err = "explicit arg " + std::to_string(exp_idx) + " ABI mismatch (got off=" +
                   std::to_string(a.offset) + " sz=" + std::to_string(a.size) + ")";
            return false;
        }
        ++exp_idx;
    }
    if (exp_idx != 10u) {
        *err = "HSACO declares " + std::to_string(exp_idx) + " explicit arguments (expected 10)";
        return false;
    }
    return true;
}

// ============================================================================
// Realistic MoE/GDP verify DAG topology + multi-stream fork/join wave metadata
// ============================================================================
struct DagNode {
    uint32_t node_id = 0;
    uint32_t prev_idx = 0;
    uint32_t fanin_idx = 0;
    uint32_t flags = 0;
    std::vector<uint32_t> preds;
    std::vector<uint32_t> succs;
};

struct ParallelWave {
    uint32_t fork_node = 0;
    uint32_t merge_node = 0;
    std::vector<uint32_t> branches;
};

struct DagTopology {
    std::vector<DagNode> nodes;
    std::vector<ParallelWave> waves;
    uint32_t fanin_count = 0;
    uint32_t critical_path_stages = 0;
};

DagTopology build_verify_dag(uint32_t num_nodes) {
    DagTopology topo{};
    topo.nodes.resize(num_nodes);
    for (uint32_t i = 0; i < num_nodes; ++i) topo.nodes[i].node_id = i;
    if (num_nodes == 0) return topo;

    auto add_edge = [&](uint32_t u, uint32_t v) {
        topo.nodes[u].succs.push_back(v);
        topo.nodes[v].preds.push_back(u);
    };

    topo.nodes[0].flags |= kFlagRoot;
    uint32_t cur = 1;
    uint32_t prev_trunk = 0;

    while (cur < num_nodes) {
        const uint32_t rem = num_nodes - cur;
        if (rem >= 5) {
            const uint32_t fork = prev_trunk;
            const uint32_t b0 = cur, b1 = cur + 1, b2 = cur + 2, merge = cur + 3;
            const uint32_t fidx = topo.fanin_count++;
            for (uint32_t b : {b0, b1, b2}) {
                topo.nodes[b].prev_idx = fork;
                topo.nodes[b].fanin_idx = fidx;
                topo.nodes[b].flags |= kFlagFaninWriter;
                add_edge(fork, b);
                add_edge(b, merge);
            }
            topo.nodes[merge].prev_idx = fork;
            topo.nodes[merge].fanin_idx = fidx;
            topo.nodes[merge].flags |= kFlagFaninConsumer;
            add_edge(fork, merge);
            topo.waves.push_back(ParallelWave{fork, merge, {b0, b1, b2}});

            prev_trunk = merge;
            cur += 4;

            const uint32_t serial_mid = std::min<uint32_t>(4u, num_nodes - cur);
            for (uint32_t s = 0; s < serial_mid; ++s) {
                topo.nodes[cur].prev_idx = prev_trunk;
                add_edge(prev_trunk, cur);
                prev_trunk = cur++;
            }
            if (num_nodes - cur >= 4) {
                const uint32_t fork2 = prev_trunk;
                const uint32_t p0 = cur, p1 = cur + 1, merge2 = cur + 2;
                const uint32_t fidx2 = topo.fanin_count++;
                for (uint32_t p : {p0, p1}) {
                    topo.nodes[p].prev_idx = fork2;
                    topo.nodes[p].fanin_idx = fidx2;
                    topo.nodes[p].flags |= kFlagFaninWriter;
                    add_edge(fork2, p);
                    add_edge(p, merge2);
                }
                topo.nodes[merge2].prev_idx = fork2;
                topo.nodes[merge2].fanin_idx = fidx2;
                topo.nodes[merge2].flags |= kFlagFaninConsumer;
                add_edge(fork2, merge2);
                topo.waves.push_back(ParallelWave{fork2, merge2, {p0, p1}});
                prev_trunk = merge2;
                cur += 3;
            }
            const uint32_t block_tail = std::min<uint32_t>(21u, num_nodes - cur);
            for (uint32_t s = 0; s < block_tail; ++s) {
                topo.nodes[cur].prev_idx = prev_trunk;
                add_edge(prev_trunk, cur);
                prev_trunk = cur++;
            }
        } else {
            topo.nodes[cur].prev_idx = prev_trunk;
            add_edge(prev_trunk, cur);
            prev_trunk = cur++;
        }
    }

    topo.nodes[num_nodes - 1].flags |= kFlagFinal;

    // Longest-path DP for critical-path stage count (nodes already in topo order 0..N-1).
    std::vector<uint32_t> dist(num_nodes, 1u);
    uint32_t max_dist = 1u;
    for (uint32_t i = 0; i < num_nodes; ++i) {
        for (uint32_t p : topo.nodes[i].preds) {
            dist[i] = std::max(dist[i], dist[p] + 1u);
        }
        max_dist = std::max(max_dist, dist[i]);
    }
    topo.critical_path_stages = max_dist;
    return topo;
}

uint64_t golden_checksum(const DagTopology& topo, uint64_t step_num) {
    const size_t n = topo.nodes.size();
    std::vector<uint64_t> state(n, 0ULL);
    std::vector<uint64_t> fanin(std::max<uint32_t>(1u, topo.fanin_count), 0ULL);
    uint64_t out = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        const auto& nd = topo.nodes[i];
        uint64_t v = 0ULL;
        if ((nd.flags & kFlagRoot) != 0u) {
            v = mix64_cpu(step_num ^ 0x9e3779b97f4a7c15ULL ^ nd.node_id);
        } else if ((nd.flags & kFlagFaninConsumer) != 0u) {
            const uint64_t sum = fanin[nd.fanin_idx];
            fanin[nd.fanin_idx] = 0ULL;
            v = mix64_cpu((state[nd.prev_idx] ^ sum) ^ nd.node_id);
        } else {
            v = mix64_cpu(state[nd.prev_idx] ^ nd.node_id);
        }
        state[i] = v;
        if ((nd.flags & kFlagFaninWriter) != 0u) fanin[nd.fanin_idx] += v;
        if ((nd.flags & kFlagFinal) != 0u) out = v;
    }
    return out;
}

// Dynamic loader for libhiprtc.so so compilation needs only -lhsa-runtime64.
bool compile_kernel_hsaco_via_dlopen(const std::string& arch,
                                     std::vector<char>* out_hsaco,
                                     std::string* err) {
    std::vector<std::string> candidates = {"libhiprtc.so", "libhiprtc.so.7"};
    if (const char* rocm = std::getenv("ROCM_PATH"); rocm && *rocm) {
        candidates.push_back(std::string(rocm) + "/lib/libhiprtc.so");
    }
    void* lib = nullptr;
    for (const auto& c : candidates) {
        lib = ::dlopen(c.c_str(), RTLD_LAZY);
        if (lib != nullptr) break;
    }
    if (!lib) {
        *err = std::string("dlopen(libhiprtc.so) failed: ") + ::dlerror();
        return false;
    }

    using HiprtcProgram = void*;
    using CreateFn = int (*)(HiprtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
    using CompileFn = int (*)(HiprtcProgram, int, const char* const*);
    using GetCodeSizeFn = int (*)(HiprtcProgram, size_t*);
    using GetCodeFn = int (*)(HiprtcProgram, char*);
    using GetLogSizeFn = int (*)(HiprtcProgram, size_t*);
    using GetLogFn = int (*)(HiprtcProgram, char*);
    using DestroyFn = int (*)(HiprtcProgram*);

    auto pCreate = reinterpret_cast<CreateFn>(::dlsym(lib, "hiprtcCreateProgram"));
    auto pCompile = reinterpret_cast<CompileFn>(::dlsym(lib, "hiprtcCompileProgram"));
    auto pGetCodeSize = reinterpret_cast<GetCodeSizeFn>(::dlsym(lib, "hiprtcGetCodeSize"));
    auto pGetCode = reinterpret_cast<GetCodeFn>(::dlsym(lib, "hiprtcGetCode"));
    auto pGetLogSize = reinterpret_cast<GetLogSizeFn>(::dlsym(lib, "hiprtcGetProgramLogSize"));
    auto pGetLog = reinterpret_cast<GetLogFn>(::dlsym(lib, "hiprtcGetProgramLog"));
    auto pDestroy = reinterpret_cast<DestroyFn>(::dlsym(lib, "hiprtcDestroyProgram"));

    if (!pCreate || !pCompile || !pGetCodeSize || !pGetCode || !pGetLogSize || !pGetLog || !pDestroy) {
        *err = "missing hiprtc symbol in libhiprtc.so";
        return false;
    }

    HiprtcProgram prog = nullptr;
    if (pCreate(&prog, kBenchKernelSrc, "pm4_aql_bench.hip", 0, nullptr, nullptr) != 0) {
        *err = "hiprtcCreateProgram failed";
        return false;
    }
    const std::string arch_flag = "--gpu-architecture=" + arch;
    const char* opts[] = {arch_flag.c_str(), "-O3"};
    if (pCompile(prog, 2, opts) != 0) {
        size_t log_sz = 0;
        pGetLogSize(prog, &log_sz);
        std::string log(log_sz, '\0');
        if (log_sz > 0) pGetLog(prog, log.data());
        pDestroy(&prog);
        *err = "hiprtcCompileProgram failed: " + log;
        return false;
    }
    size_t code_sz = 0;
    if (pGetCodeSize(prog, &code_sz) != 0 || code_sz == 0) {
        pDestroy(&prog);
        *err = "hiprtcGetCodeSize failed";
        return false;
    }
    out_hsaco->resize(code_sz);
    if (pGetCode(prog, out_hsaco->data()) != 0) {
        pDestroy(&prog);
        *err = "hiprtcGetCode failed";
        return false;
    }
    pDestroy(&prog);
    return true;
}

struct Stats {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double us_per_node_p50 = 0.0;
    uint32_t checksum_errors = 0;
    bool ran = false;
    bool timed_out = false;
};

Stats summarize(std::vector<double>& samples_ms, uint32_t nodes, uint32_t errs, bool timed_out) {
    Stats st{};
    st.ran = true;
    st.checksum_errors = errs;
    st.timed_out = timed_out;
    if (samples_ms.empty()) return st;
    std::sort(samples_ms.begin(), samples_ms.end());
    auto pct = [&](double q) {
        const size_t idx = std::min(samples_ms.size() - 1,
                                    static_cast<size_t>(std::llround(q * (samples_ms.size() - 1))));
        return samples_ms[idx];
    };
    st.p50_ms = pct(0.50);
    st.p95_ms = pct(0.95);
    st.p99_ms = pct(0.99);
    st.us_per_node_p50 = (st.p50_ms * 1000.0) / static_cast<double>(nodes);
    return st;
}

void print_row(const char* name, double payload_us, uint32_t cp_stages, uint32_t nodes, const Stats& s) {
    if (!s.ran) return;
    if (payload_us > 0.0) {
        const double ideal_ms = (static_cast<double>(cp_stages) * payload_us) / 1000.0;
        const double net_ms = s.p50_ms - ideal_ms;
        const double net_us_node = (net_ms * 1000.0) / static_cast<double>(nodes);
        std::printf("  %-15s pay=%4.1fus | p50=%7.4f ms (net=%+7.4f ms, %+5.3f us/nd) | p95=%7.4f | p99=%7.4f | errs=%u%s\n",
                    name, payload_us, s.p50_ms, net_ms, net_us_node, s.p95_ms, s.p99_ms,
                    s.checksum_errors, s.timed_out ? " [TIMEOUT]" : "");
    } else {
        std::printf("  %-15s pay=%4.1fus | p50=%7.4f ms (%5.3f us/node) | p95=%7.4f ms | p99=%7.4f ms | errs=%u%s\n",
                    name, payload_us, s.p50_ms, s.us_per_node_p50, s.p95_ms, s.p99_ms,
                    s.checksum_errors, s.timed_out ? " [TIMEOUT]" : "");
    }
}

bool check_hip(hipError_t rc, const char* what) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(rc));
        return false;
    }
    return true;
}

struct HsaCtx {
    PciBdf target_pci{};
    hsa_agent_t gpu{};
    hsa_agent_t cpu{};
    hsa_amd_memory_pool_t kernarg_pool{};
    hsa_executable_t executable{};
    hsa_code_object_reader_t reader{};
    hsa_queue_t* queue = nullptr;
    hsa_signal_t done_sig{};
    void* kernarg_slab = nullptr;
    size_t kernarg_slab_bytes = 0;
    size_t entry_stride = 64u;
    uint64_t timestamp_freq_hz = 0;
    uint64_t kernel_object = 0;
    uint32_t private_seg = 0;
    uint32_t group_seg = 0;
    uint32_t symbol_kernarg_size = 0;
    uint32_t symbol_kernarg_align = 0;
    KernelAbiMeta abi{};
    bool found_gpu = false;
    bool found_cpu = false;
    bool found_pool = false;
    bool poisoned = false;
    bool awaiting_completion = false;
    bool hsa_up = false;

    void destroy() noexcept {
        // P0 teardown order: inactivate & destroy queue FIRST before freeing signal/slab/code.
        bool queue_ok = true;
        if (queue) {
            (void)hsa_queue_inactivate(queue);
            const hsa_status_t dst = hsa_queue_destroy(queue);
            queue_ok = (dst == HSA_STATUS_SUCCESS);
            queue = nullptr;
        }
        if (queue_ok) {
            if (done_sig.handle) { hsa_signal_destroy(done_sig); done_sig.handle = 0; }
            if (kernarg_slab) { hsa_amd_memory_pool_free(kernarg_slab); kernarg_slab = nullptr; }
            if (executable.handle) { hsa_executable_destroy(executable); executable.handle = 0; }
            if (reader.handle) { hsa_code_object_reader_destroy(reader); reader.handle = 0; }
            if (hsa_up) { hsa_shut_down(); hsa_up = false; }
        } else {
            std::fprintf(stderr, "WARNING: hsa_queue_destroy failed; leaking resources to prevent UAF\n");
            done_sig.handle = 0;
            kernarg_slab = nullptr;
            executable.handle = 0;
            reader.handle = 0;
            hsa_up = false;
        }
        awaiting_completion = false;
    }
    ~HsaCtx() { destroy(); }
};

hsa_status_t find_agents_cb(hsa_agent_t a, void* data) {
    auto* ctx = static_cast<HsaCtx*>(data);
    hsa_device_type_t t{};
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if (t == HSA_DEVICE_TYPE_GPU && !ctx->found_gpu) {
        uint32_t domain = 0, bdfid = 0;
        const bool got_dom =
            (hsa_agent_get_info(a, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain) ==
             HSA_STATUS_SUCCESS);
        const bool got_bdf =
            (hsa_agent_get_info(a, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdfid) ==
             HSA_STATUS_SUCCESS);
        if (ctx->target_pci.valid) {
            if (!got_dom || !got_bdf) return HSA_STATUS_SUCCESS;
            if (domain != ctx->target_pci.domain || bdfid != pack_hsa_bdfid(ctx->target_pci)) {
                return HSA_STATUS_SUCCESS;
            }
        }
        ctx->gpu = a;
        ctx->found_gpu = true;
    }
    if (t == HSA_DEVICE_TYPE_CPU && !ctx->found_cpu) {
        ctx->cpu = a;
        ctx->found_cpu = true;
    }
    return HSA_STATUS_SUCCESS;
}

hsa_status_t find_kernarg_pool_cb(hsa_amd_memory_pool_t pool, void* data) {
    auto* ctx = static_cast<HsaCtx*>(data);
    if (ctx->found_pool) return HSA_STATUS_SUCCESS;
    hsa_amd_segment_t seg{};
    uint32_t flags = 0;
    bool alloc_ok = false;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS ||
        seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_ok) !=
            HSA_STATUS_SUCCESS || !alloc_ok) return HSA_STATUS_SUCCESS;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0u) {
        ctx->kernarg_pool = pool;
        ctx->found_pool = true;
    }
    return HSA_STATUS_SUCCESS;
}

bool wait_hsa_signal_deadline(HsaCtx& ctx, uint64_t timeout_ns, uint64_t step_num, uint64_t end_write_idx) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            const hsa_signal_value_t poll = hsa_signal_wait_scacquire(
                ctx.done_sig, HSA_SIGNAL_CONDITION_EQ, 0, 0u, HSA_WAIT_STATE_BLOCKED);
            if (poll == 0) {
                ctx.awaiting_completion = false;
                return true;
            }
            ctx.poisoned = true;
            if (ctx.queue) (void)hsa_queue_inactivate(ctx.queue);
            std::fprintf(stderr,
                         "TIMEOUT waiting on AQL signal at step=%llu (read_idx=%llu write_idx=%llu); queue POISONED\n",
                         static_cast<unsigned long long>(step_num),
                         static_cast<unsigned long long>(hsa_queue_load_read_index_scacquire(ctx.queue)),
                         static_cast<unsigned long long>(end_write_idx));
            return false;
        }
        const uint64_t rem_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count());
        const uint64_t ticks = ns_to_hsa_ticks(rem_ns, ctx.timestamp_freq_hz);
        const hsa_signal_value_t got = hsa_signal_wait_scacquire(
            ctx.done_sig, HSA_SIGNAL_CONDITION_EQ, 0, ticks, HSA_WAIT_STATE_BLOCKED);
        if (got == 0) {
            ctx.awaiting_completion = false;
            return true;
        }
    }
}

bool init_hsa_ctx(HsaCtx* ctx, const std::vector<char>& hsaco, uint32_t num_nodes,
                  const PciBdf& target_pci, std::string* err) {
    ctx->target_pci = target_pci;
    if (!parse_amdgpu_kernel_abi(hsaco.data(), hsaco.size(), "bench_dag_node", &ctx->abi, err) ||
        !validate_explicit_abi(ctx->abi, err)) {
        return false;
    }
    if (hsa_init() != HSA_STATUS_SUCCESS) { *err = "hsa_init failed"; return false; }
    ctx->hsa_up = true;

    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ctx->timestamp_freq_hz) != HSA_STATUS_SUCCESS ||
        ctx->timestamp_freq_hz == 0u) {
        *err = "failed to query HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY";
        return false;
    }
    if (hsa_iterate_agents(find_agents_cb, ctx) != HSA_STATUS_SUCCESS || !ctx->found_gpu || !ctx->found_cpu) {
        *err = "failed to find HSA GPU agent matching active HIP PCI BDF";
        return false;
    }
    if (hsa_amd_agent_iterate_memory_pools(ctx->cpu, find_kernarg_pool_cb, ctx) != HSA_STATUS_SUCCESS ||
        !ctx->found_pool) {
        *err = "failed to find HSA KERNARG_INIT memory pool";
        return false;
    }
    if (hsa_code_object_reader_create_from_memory(hsaco.data(), hsaco.size(), &ctx->reader) != HSA_STATUS_SUCCESS) {
        *err = "hsa_code_object_reader_create_from_memory failed";
        return false;
    }
    if (hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                  nullptr, &ctx->executable) != HSA_STATUS_SUCCESS) {
        *err = "hsa_executable_create_alt failed";
        return false;
    }
    if (hsa_executable_load_agent_code_object(ctx->executable, ctx->gpu, ctx->reader, nullptr, nullptr) !=
        HSA_STATUS_SUCCESS) {
        *err = "hsa_executable_load_agent_code_object failed";
        return false;
    }
    if (hsa_executable_freeze(ctx->executable, nullptr) != HSA_STATUS_SUCCESS) {
        *err = "hsa_executable_freeze failed";
        return false;
    }
    hsa_executable_symbol_t sym{};
    if (hsa_executable_get_symbol_by_name(ctx->executable, ctx->abi.symbol.c_str(), &ctx->gpu, &sym) !=
        HSA_STATUS_SUCCESS) {
        *err = "failed to look up symbol '" + ctx->abi.symbol + "' in HSA executable";
        return false;
    }
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ctx->kernel_object) !=
            HSA_STATUS_SUCCESS ||
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &ctx->private_seg) !=
            HSA_STATUS_SUCCESS ||
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &ctx->group_seg) !=
            HSA_STATUS_SUCCESS ||
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                                       &ctx->symbol_kernarg_size) != HSA_STATUS_SUCCESS ||
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT,
                                       &ctx->symbol_kernarg_align) != HSA_STATUS_SUCCESS) {
        *err = "hsa_executable_symbol_get_info failed";
        return false;
    }

    const size_t req_align = std::max<size_t>({64u, ctx->abi.kernarg_segment_align, ctx->symbol_kernarg_align});
    if (!is_pow2_u32(static_cast<uint32_t>(req_align))) {
        *err = "kernarg segment alignment is not power of 2";
        return false;
    }
    const size_t req_size = std::max<size_t>({sizeof(BenchKernarg),
                                              ctx->abi.kernarg_segment_size,
                                              ctx->symbol_kernarg_size});
    ctx->entry_stride = align_up(req_size, req_align);

    uint32_t q_min = 0, q_max = 0;
    hsa_agent_get_info(ctx->gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &q_min);
    hsa_agent_get_info(ctx->gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &q_max);
    const uint32_t want_cap = std::max(kMinRingCapacity, next_pow2(num_nodes * 2u));
    const uint32_t q_cap = next_pow2(std::max(want_cap, q_min));
    if (q_cap == 0 || q_cap > q_max) {
        *err = "AQL ring capacity exceeds GPU queue max size";
        return false;
    }
    if (hsa_queue_create(ctx->gpu, q_cap, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                         std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                         &ctx->queue) != HSA_STATUS_SUCCESS || !ctx->queue) {
        *err = "hsa_queue_create failed";
        return false;
    }
    ctx->kernarg_slab_bytes = ctx->entry_stride * static_cast<size_t>(num_nodes);
    if (hsa_amd_memory_pool_allocate(ctx->kernarg_pool, ctx->kernarg_slab_bytes, 0, &ctx->kernarg_slab) !=
            HSA_STATUS_SUCCESS || !ctx->kernarg_slab) {
        *err = "hsa_amd_memory_pool_allocate failed";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(ctx->kernarg_slab) % req_align) != 0u) {
        *err = "allocated kernarg slab does not satisfy kernel .kernarg_segment_align";
        return false;
    }
    if (hsa_amd_agents_allow_access(1, &ctx->gpu, nullptr, ctx->kernarg_slab) != HSA_STATUS_SUCCESS) {
        *err = "hsa_amd_agents_allow_access failed";
        return false;
    }
    std::memset(ctx->kernarg_slab, 0, ctx->kernarg_slab_bytes);
    if (hsa_signal_create(1, 0, nullptr, &ctx->done_sig) != HSA_STATUS_SUCCESS) {
        *err = "hsa_signal_create failed";
        return false;
    }
    return true;
}

std::vector<hsa_kernel_dispatch_packet_t> build_aql_packets(const DagTopology& topo,
                                                            const HsaCtx& ctx,
                                                            bool coalesced_tier2) {
    const uint32_t n = static_cast<uint32_t>(topo.nodes.size());
    std::vector<hsa_kernel_dispatch_packet_t> pkts(n);
    uint32_t wave_start = 0u;

    for (uint32_t i = 0; i < n; ++i) {
        const auto& nd = topo.nodes[i];
        bool barrier = false;
        hsa_fence_scope_t acq = HSA_FENCE_SCOPE_SYSTEM;
        hsa_fence_scope_t rel = HSA_FENCE_SCOPE_SYSTEM;

        if (!coalesced_tier2) {
            barrier = (i > 0u);
        } else {
            bool need_bar = false;
            for (uint32_t p : nd.preds) {
                if (p >= wave_start) { need_bar = true; break; }
            }
            // P0 fix: final packet [N-1] ALWAYS sets BARRIER=1 when N > 1.
            if (i == (n - 1u) && n > 1u) need_bar = true;
            if (i > 0u && need_bar) {
                barrier = true;
                wave_start = i;
            }
            // P1 fix: packet [0] and root wave NEVER use NONE acquire.
            acq = (i == 0u || nd.preds.empty()) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            if (i == n - 1u) {
                rel = HSA_FENCE_SCOPE_SYSTEM;
            } else {
                rel = nd.succs.empty() ? HSA_FENCE_SCOPE_NONE : HSA_FENCE_SCOPE_AGENT;
            }
        }

        hsa_kernel_dispatch_packet_t p{};
        p.header = make_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, acq, rel);
        p.setup = make_setup(1);
        p.workgroup_size_x = 1;
        p.workgroup_size_y = 1;
        p.workgroup_size_z = 1;
        p.grid_size_x = 1;
        p.grid_size_y = 1;
        p.grid_size_z = 1;
        p.private_segment_size = ctx.private_seg;
        p.group_segment_size = ctx.group_seg;
        p.kernel_object = ctx.kernel_object;
        p.kernarg_address = static_cast<uint8_t*>(ctx.kernarg_slab) + (static_cast<size_t>(i) * ctx.entry_stride);
        p.completion_signal.handle = (i == n - 1u) ? ctx.done_sig.handle : 0ULL;
        pkts[i] = p;
    }
    return pkts;
}

Stats run_aql_variant(const DagTopology& topo,
                      HsaCtx& ctx,
                      const std::vector<hsa_kernel_dispatch_packet_t>& pkts,
                      uint64_t* d_state,
                      uint64_t* d_fanin,
                      uint64_t* d_step,
                      uint64_t* d_out_checksum,
                      volatile uint64_t* h_out_checksum,
                      uint64_t delay_ticks,
                      uint32_t warmup,
                      uint32_t iters) {
    if (ctx.poisoned || ctx.awaiting_completion) {
        Stats st{};
        st.ran = true;
        st.timed_out = true;
        return st;
    }

    const uint32_t n = static_cast<uint32_t>(topo.nodes.size());
    auto* slab = static_cast<uint8_t*>(ctx.kernarg_slab);
    std::memset(slab, 0, ctx.kernarg_slab_bytes);
    std::string abi_err;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& nd = topo.nodes[i];
        uint8_t* slot = slab + (static_cast<size_t>(i) * ctx.entry_stride);
        BenchKernarg ka{};
        ka.state_ptr = reinterpret_cast<uint64_t>(d_state);
        ka.fanin_ptr = reinterpret_cast<uint64_t>(d_fanin);
        ka.step_ptr = reinterpret_cast<uint64_t>(d_step);
        ka.out_checksum_ptr = reinterpret_cast<uint64_t>(d_out_checksum);
        ka.delay_ticks = delay_ticks;
        ka.node_id = nd.node_id;
        ka.prev_idx = nd.prev_idx;
        ka.fanin_idx = nd.fanin_idx;
        ka.flags = nd.flags;
        ka.step_salt = 0ULL;
        std::memcpy(slot, &ka, sizeof(ka));
        if (!populate_hidden_args(slot, ctx.abi, 1, 1, 1, 1, 1, 1, 1, &abi_err)) {
            std::fprintf(stderr, "Failed populating COV5 hidden args: %s\n", abi_err.c_str());
            ctx.poisoned = true;
            Stats st{}; st.ran = true; st.timed_out = true; return st;
        }
    }
    (void)hipMemset(d_fanin, 0, std::max<uint32_t>(1u, topo.fanin_count) * sizeof(uint64_t));
    (void)hipMemset(d_step, 0, sizeof(uint64_t));
    (void)hipDeviceSynchronize();

    auto* ring_base = static_cast<uint8_t*>(ctx.queue->base_address);
    const uint64_t mask = static_cast<uint64_t>(ctx.queue->size - 1u);
    const uint32_t total = warmup + iters;
    std::vector<double> samples_ms;
    samples_ms.reserve(iters);
    uint32_t errs = 0;
    bool timed_out = false;

    for (uint32_t t = 0; t < total; ++t) {
        if (ctx.poisoned || ctx.awaiting_completion) { timed_out = true; break; }
        const uint64_t step_num = static_cast<uint64_t>(t + 1u);
        hsa_signal_store_relaxed(ctx.done_sig, 1);

        const auto t0 = std::chrono::steady_clock::now();
        std::memcpy(slab + offsetof(BenchKernarg, step_salt), &step_num, sizeof(step_num));

        const uint64_t write_idx = hsa_queue_load_write_index_relaxed(ctx.queue);
        const uint64_t read_idx = hsa_queue_load_read_index_scacquire(ctx.queue);
        if (ctx.queue->size - (write_idx - read_idx) < n) {
            std::fprintf(stderr, "AQL ring full at iter=%u (w=%llu r=%llu cap=%u)\n",
                         t, static_cast<unsigned long long>(write_idx),
                         static_cast<unsigned long long>(read_idx), ctx.queue->size);
            timed_out = true;
            break;
        }

        for (uint32_t i = 1; i < n; ++i) {
            std::memcpy(ring_base + (((write_idx + i) & mask) * 64u), &pkts[i], 64u);
        }
        uint8_t* slot0 = ring_base + ((write_idx & mask) * 64u);
        std::memcpy(slot0 + 4u, reinterpret_cast<const uint8_t*>(&pkts[0]) + 4u, 60u);
        const uint32_t full_hdr0 = static_cast<uint32_t>(pkts[0].header) |
                                   (static_cast<uint32_t>(pkts[0].setup) << 16);
        __atomic_store_n(reinterpret_cast<uint32_t*>(slot0), full_hdr0, __ATOMIC_RELEASE);

        hsa_queue_store_write_index_screlease(ctx.queue, write_idx + n);
        hsa_signal_store_screlease(ctx.queue->doorbell_signal,
                                   static_cast<hsa_signal_value_t>(write_idx + n - 1u));
        ctx.awaiting_completion = true;

        const bool ok = wait_hsa_signal_deadline(ctx, kWaitTimeoutNs, step_num, write_idx + n);
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            timed_out = true;
            break;
        }

        const uint64_t expected = golden_checksum(topo, step_num);
        const uint64_t actual = *h_out_checksum;
        if (actual != expected) {
            if (errs < 5) {
                std::fprintf(stderr, "CHECKSUM MISMATCH iter=%u got=0x%016llx want=0x%016llx\n",
                             t, static_cast<unsigned long long>(actual),
                             static_cast<unsigned long long>(expected));
            }
            ++errs;
        }
        if (t >= warmup) {
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    return summarize(samples_ms, n, errs, timed_out);
}

Stats run_hip_variant(const DagTopology& topo,
                      hipFunction_t fn,
                      hipStream_t stream,
                      bool use_graph,
                      uint64_t* d_state,
                      uint64_t* d_fanin,
                      uint64_t* d_step,
                      uint64_t* d_out_checksum,
                      volatile uint64_t* h_out_checksum,
                      uint64_t delay_ticks,
                      uint32_t warmup,
                      uint32_t iters) {
    const uint32_t n = static_cast<uint32_t>(topo.nodes.size());
    std::vector<BenchKernarg> args(n);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& nd = topo.nodes[i];
        args[i] = BenchKernarg{
            reinterpret_cast<uint64_t>(d_state),
            reinterpret_cast<uint64_t>(d_fanin),
            reinterpret_cast<uint64_t>(d_step),
            reinterpret_cast<uint64_t>(d_out_checksum),
            delay_ticks, nd.node_id, nd.prev_idx, nd.fanin_idx, nd.flags, 0ULL,
        };
    }

    auto launch_node = [&](uint32_t idx, hipStream_t st) {
        size_t sz = sizeof(BenchKernarg);
        void* extra[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &args[idx],
            HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz,
            HIP_LAUNCH_PARAM_END,
        };
        (void)hipModuleLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, st, nullptr, extra);
    };

    (void)hipMemset(d_fanin, 0, std::max<uint32_t>(1u, topo.fanin_count) * sizeof(uint64_t));
    (void)hipMemset(d_step, 0, sizeof(uint64_t));
    (void)hipDeviceSynchronize();

    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    if (use_graph) {
        // P2 fix: capture V1 with multi-stream fork/join matching DAG parallel branch waves!
        std::vector<hipStream_t> workers(3, nullptr);
        std::vector<hipEvent_t> fork_ev(std::max<size_t>(1u, topo.waves.size()), nullptr);
        std::vector<hipEvent_t> done_ev(topo.waves.size() * 3u, nullptr);
        for (auto& ws : workers) {
            if (!check_hip(hipStreamCreateWithFlags(&ws, hipStreamNonBlocking), "hipStreamCreate(worker)")) return {};
        }
        for (auto& e : fork_ev) {
            if (!check_hip(hipEventCreateWithFlags(&e, hipEventDisableTiming), "hipEventCreate(fork)")) return {};
        }
        for (auto& e : done_ev) {
            if (!check_hip(hipEventCreateWithFlags(&e, hipEventDisableTiming), "hipEventCreate(done)")) return {};
        }

        std::vector<uint8_t> in_wave_branch(n, 0u);
        std::vector<int> wave_at_fork(n, -1);
        for (size_t wi = 0; wi < topo.waves.size(); ++wi) {
            const auto& w = topo.waves[wi];
            wave_at_fork[w.fork_node] = static_cast<int>(wi);
            for (uint32_t b : w.branches) in_wave_branch[b] = 1u;
        }

        if (!check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "hipStreamBeginCapture")) {
            return {};
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (in_wave_branch[i]) continue;
            launch_node(i, stream);
            const int wi = wave_at_fork[i];
            if (wi >= 0) {
                const auto& w = topo.waves[static_cast<size_t>(wi)];
                (void)hipEventRecord(fork_ev[static_cast<size_t>(wi)], stream);
                for (size_t bi = 0; bi < w.branches.size(); ++bi) {
                    hipStream_t ws = (bi == 0u) ? stream : workers[bi - 1u];
                    if (bi > 0u) (void)hipStreamWaitEvent(ws, fork_ev[static_cast<size_t>(wi)], 0);
                    launch_node(w.branches[bi], ws);
                    if (bi > 0u) {
                        const size_t eid = static_cast<size_t>(wi) * 3u + (bi - 1u);
                        (void)hipEventRecord(done_ev[eid], ws);
                        (void)hipStreamWaitEvent(stream, done_ev[eid], 0);
                    }
                }
            }
        }
        if (!check_hip(hipStreamEndCapture(stream, &graph), "hipStreamEndCapture") ||
            !check_hip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hipGraphInstantiate")) {
            if (graph) (void)hipGraphDestroy(graph);
            for (auto& e : done_ev) if (e) (void)hipEventDestroy(e);
            for (auto& e : fork_ev) if (e) (void)hipEventDestroy(e);
            for (auto& ws : workers) if (ws) (void)hipStreamDestroy(ws);
            return {};
        }
        for (auto& e : done_ev) if (e) (void)hipEventDestroy(e);
        for (auto& e : fork_ev) if (e) (void)hipEventDestroy(e);
        for (auto& ws : workers) if (ws) (void)hipStreamDestroy(ws);
    }

    const uint32_t total = warmup + iters;
    std::vector<double> samples_ms;
    samples_ms.reserve(iters);
    uint32_t errs = 0;

    for (uint32_t t = 0; t < total; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_graph) {
            (void)hipGraphLaunch(exec, stream);
        } else {
            for (uint32_t i = 0; i < n; ++i) launch_node(i, stream);
        }
        (void)hipStreamSynchronize(stream);
        const auto t1 = std::chrono::steady_clock::now();

        const uint64_t step_num = static_cast<uint64_t>(t + 1u);
        const uint64_t expected = golden_checksum(topo, step_num);
        const uint64_t actual = *h_out_checksum;
        if (actual != expected) {
            if (errs < 5) {
                std::fprintf(stderr, "CHECKSUM MISMATCH (%s) iter=%u got=0x%016llx want=0x%016llx\n",
                             use_graph ? "V1" : "V0", t,
                             static_cast<unsigned long long>(actual),
                             static_cast<unsigned long long>(expected));
            }
            ++errs;
        }
        if (t >= warmup) {
            samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    if (exec) (void)hipGraphExecDestroy(exec);
    if (graph) (void)hipGraphDestroy(graph);
    return summarize(samples_ms, n, errs, false);
}

std::vector<double> parse_payloads(const std::string& csv) {
    std::vector<double> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::strtod(tok.c_str(), nullptr));
    }
    return out;
}

bool check_native_amdkfd(std::string* reason) {
    struct stat st{};
    if (::stat("/dev/dxg", &st) == 0) {
        *reason = "WSL2 detected (/dev/dxg present); direct amdkfd AQL replay requires native Linux Pop!_OS";
        return false;
    }
    if (::stat("/dev/kfd", &st) != 0) {
        *reason = "/dev/kfd missing";
        return false;
    }
    if (::access("/dev/kfd", R_OK | W_OK) != 0) {
        *reason = "/dev/kfd not R/W accessible (add user to render,video groups)";
        return false;
    }
    return true;
}

int run_hsaco_selftest(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "selftest-hsaco: cannot open %s\n", path);
        return 1;
    }
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<char> buf(sz);
    ifs.read(buf.data(), static_cast<std::streamsize>(sz));
    KernelAbiMeta meta{};
    std::string err;
    if (!parse_amdgpu_kernel_abi(buf.data(), buf.size(), "bench_dag_node", &meta, &err) ||
        !validate_explicit_abi(meta, &err)) {
        std::fprintf(stderr, "selftest-hsaco FAIL: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> dummy_slot(std::max<size_t>(64u, meta.kernarg_segment_size), 0u);
    if (!populate_hidden_args(dummy_slot.data(), meta, 1, 1, 1, 1, 1, 1, 1, &err)) {
        std::fprintf(stderr, "selftest-hsaco populate_hidden_args FAIL: %s\n", err.c_str());
        return 1;
    }
    std::printf("selftest-hsaco PASS: symbol=%s kernarg_size=%u kernarg_align=%u args=%zu\n",
                meta.symbol.c_str(), meta.kernarg_segment_size, meta.kernarg_segment_align, meta.args.size());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    uint32_t num_nodes = 919;
    uint32_t warmup = 100;
    uint32_t iters = 1000;
    std::string payloads_csv = "0,1,3";
    std::string variants_csv = "v0,v1,v2,v3";
    double realtime_mhz = 0.0; // 0 = auto-query hipDeviceAttributeWallClockRate, fallback 100 MHz
    int device_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--selftest-hsaco") return run_hsaco_selftest(next());
        else if (a == "--nodes") num_nodes = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--warmup") warmup = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--iters") iters = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
        else if (a == "--payload-us") payloads_csv = next();
        else if (a == "--variants") variants_csv = next();
        else if (a == "--realtime-mhz") realtime_mhz = std::strtod(next(), nullptr);
        else if (a == "--device") device_id = std::atoi(next());
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--nodes 919] [--warmup 100] [--iters 1000] [--payload-us 0,1,3] "
                        "[--variants v0,v1,v2,v3] [--realtime-mhz 100] [--device 0] "
                        "[--selftest-hsaco <elf>]\n", argv[0]);
            return 0;
        }
    }

    if (num_nodes == 0 || iters == 0) {
        std::fprintf(stderr, "Invalid --nodes or --iters (must be > 0)\n");
        return 1;
    }

    const bool run_v0 = variants_csv.find("v0") != std::string::npos;
    const bool run_v1 = variants_csv.find("v1") != std::string::npos;
    const bool run_v2 = variants_csv.find("v2") != std::string::npos;
    const bool run_v3 = variants_csv.find("v3") != std::string::npos;

    std::string kfd_reason;
    const bool has_amdkfd = check_native_amdkfd(&kfd_reason);
    if ((run_v2 || run_v3) && !has_amdkfd) {
        std::fprintf(stderr, "WARNING: %s (disabling V2/V3)\n", kfd_reason.c_str());
    }

    if (!check_hip(hipSetDevice(device_id), "hipSetDevice")) return 1;
    hipDeviceProp_t prop{};
    if (!check_hip(hipGetDeviceProperties(&prop, device_id), "hipGetDeviceProperties")) return 1;
    char pci_str[64] = {};
    if (!check_hip(hipDeviceGetPCIBusId(pci_str, sizeof(pci_str), device_id), "hipDeviceGetPCIBusId")) return 1;
    PciBdf target_pci{};
    if (!parse_pci_bus_id(pci_str, &target_pci)) {
        std::fprintf(stderr, "Failed to parse HIP PCI bus id '%s'\n", pci_str);
        return 1;
    }

    std::string arch(prop.gcnArchName);
    if (const auto colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);

    if (realtime_mhz <= 0.0) {
        int wall_khz = 0;
        if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, device_id) == hipSuccess &&
            wall_khz > 0) {
            realtime_mhz = static_cast<double>(wall_khz) / 1000.0;
        } else {
            realtime_mhz = 100.0;
        }
    }

    const DagTopology topo = build_verify_dag(num_nodes);
    std::printf("pm4_aql_replay_bench | device=%d (%s, %s, pci=%s) | nodes=%u waves=%zu cp_stages=%u "
                "warmup=%u iters=%u realtime_mhz=%.2f\n",
                device_id, prop.name, arch.c_str(), pci_str, num_nodes, topo.waves.size(),
                topo.critical_path_stages, warmup, iters, realtime_mhz);

    std::vector<char> hsaco;
    std::string err;
    if (!compile_kernel_hsaco_via_dlopen(arch, &hsaco, &err)) {
        std::fprintf(stderr, "Failed to compile benchmark kernel HSACO: %s\n", err.c_str());
        return 1;
    }

    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    if (!check_hip(hipModuleLoadData(&mod, hsaco.data()), "hipModuleLoadData") ||
        !check_hip(hipModuleGetFunction(&fn, mod, "bench_dag_node"), "hipModuleGetFunction")) {
        return 1;
    }

    uint64_t* d_state = nullptr;
    uint64_t* d_fanin = nullptr;
    uint64_t* d_step = nullptr;
    uint64_t* h_checksum = nullptr;
    uint64_t* d_checksum = nullptr;
    hipStream_t stream = nullptr;

    if (!check_hip(hipMalloc(&d_state, num_nodes * sizeof(uint64_t)), "hipMalloc(d_state)") ||
        !check_hip(hipMalloc(&d_fanin, std::max<uint32_t>(1u, topo.fanin_count) * sizeof(uint64_t)), "hipMalloc(d_fanin)") ||
        !check_hip(hipMalloc(&d_step, sizeof(uint64_t)), "hipMalloc(d_step)") ||
        !check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_checksum), sizeof(uint64_t), hipHostMallocMapped), "hipHostMalloc") ||
        !check_hip(hipHostGetDevicePointer(reinterpret_cast<void**>(&d_checksum), h_checksum, 0), "hipHostGetDevicePointer") ||
        !check_hip(hipStreamCreate(&stream), "hipStreamCreate")) {
        return 1;
    }
    *h_checksum = 0ULL;

    HsaCtx hsa{};
    bool hsa_ready = false;
    if ((run_v2 || run_v3) && has_amdkfd) {
        if (!init_hsa_ctx(&hsa, hsaco, num_nodes, target_pci, &err)) {
            std::fprintf(stderr, "HSA init failed: %s\n", err.c_str());
            hsa.destroy();
            (void)hipStreamDestroy(stream);
            (void)hipHostFree(h_checksum);
            (void)hipFree(d_step);
            (void)hipFree(d_fanin);
            (void)hipFree(d_state);
            (void)hipModuleUnload(mod);
            return 1;
        }
        hsa_ready = true;
    }

    const auto v2_pkts = hsa_ready ? build_aql_packets(topo, hsa, false) : std::vector<hsa_kernel_dispatch_packet_t>{};
    const auto v3_pkts = hsa_ready ? build_aql_packets(topo, hsa, true) : std::vector<hsa_kernel_dispatch_packet_t>{};

    bool any_error = false;
    bool g1_seen_0 = false, g1_pass_0 = false;

    for (double payload_us : parse_payloads(payloads_csv)) {
        const uint64_t delay_ticks = static_cast<uint64_t>(std::llround(std::max(0.0, payload_us) * realtime_mhz));
        std::printf("\n=== Payload %.1f us (delay_ticks=%llu, critical_path_stages=%u) ===\n",
                    payload_us, static_cast<unsigned long long>(delay_ticks), topo.critical_path_stages);

        Stats s0{}, s1{}, s2{}, s3{};
        if (run_v0) s0 = run_hip_variant(topo, fn, stream, false, d_state, d_fanin, d_step, d_checksum, h_checksum, delay_ticks, warmup, iters);
        if (run_v1) s1 = run_hip_variant(topo, fn, stream, true, d_state, d_fanin, d_step, d_checksum, h_checksum, delay_ticks, warmup, iters);
        if (run_v2 && hsa_ready && !hsa.poisoned) s2 = run_aql_variant(topo, hsa, v2_pkts, d_state, d_fanin, d_step, d_checksum, h_checksum, delay_ticks, warmup, iters);
        if (run_v3 && hsa_ready && !hsa.poisoned) s3 = run_aql_variant(topo, hsa, v3_pkts, d_state, d_fanin, d_step, d_checksum, h_checksum, delay_ticks, warmup, iters);

        print_row("V0 hipLaunch", payload_us, topo.critical_path_stages, num_nodes, s0);
        print_row("V1 hipGraph", payload_us, topo.critical_path_stages, num_nodes, s1);
        print_row("V2 AQL Tier-1", payload_us, topo.critical_path_stages, num_nodes, s2);
        print_row("V3 AQL Tier-2", payload_us, topo.critical_path_stages, num_nodes, s3);

        for (const Stats* sp : {&s0, &s1, &s2, &s3}) {
            if (sp->ran && (sp->checksum_errors > 0 || sp->timed_out)) any_error = true;
        }

        // P2 fix: score G1 strictly on 0 us pure dispatch payload AND validate V1 > 0.
        if (std::fabs(payload_us) < 1e-6 && s1.ran && s3.ran && !s3.timed_out && s1.p50_ms > 0.0) {
            const double saved_ms = s1.p50_ms - s3.p50_ms;
            const bool pass = (s3.us_per_node_p50 <= 0.85) && (saved_ms >= 1.50) && (s3.checksum_errors == 0);
            std::printf("  G1(0us pure dispatch): V3=%.3f us/node (<=0.85), V1-V3=%+.4f ms (>=1.50), errs=%u -> %s\n",
                        s3.us_per_node_p50, saved_ms, s3.checksum_errors, pass ? "GO" : "NO-GO/PIVOT");
            g1_seen_0 = true;
            g1_pass_0 = pass;
        }
        if (hsa.poisoned) {
            std::fprintf(stderr, "Aborting remaining payloads because HSA queue is poisoned.\n");
            break;
        }
    }

    if (g1_seen_0) {
        std::printf("\nOVERALL G1 VERDICT (0us pure dispatch): %s\n", g1_pass_0 ? "GO" : "NO-GO / PIVOT");
    }

    // P0 teardown order: quiesce/destroy HSA queue FIRST before freeing any device/host buffers!
    hsa.destroy();
    (void)hipStreamDestroy(stream);
    (void)hipHostFree(h_checksum);
    (void)hipFree(d_step);
    (void)hipFree(d_fanin);
    (void)hipFree(d_state);
    (void)hipModuleUnload(mod);
    return any_error ? 1 : 0;
}
#endif
