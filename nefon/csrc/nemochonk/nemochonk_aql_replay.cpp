#include "nemochonk_aql_replay.hpp"
#include "nemochonk_w152_b_aql2_turbo_and_op20_client.hpp" // Wave-152-B: turbo spin cfg + kernarg flush decision table

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(NEFON_HAS_HSA_RUNTIME)
#include <dlfcn.h>
#endif
#endif

namespace hf {
namespace nemochonk {
namespace aql_replay {
namespace {

// VRAM is mapped write-combined. A plain release store does not order such writes, sfence does. The ring itself is in
// VRAM with HSA_ALLOCATE_QUEUE_DEV_MEM=1.
void write_combining_fence() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

bool checked_align_up_u32(uint32_t v, uint32_t align, uint32_t* out) noexcept {
    uint64_t aligned = 0;
    if (!checked_align_up_u64(static_cast<uint64_t>(v), static_cast<uint64_t>(align), &aligned)) {
        return false;
    }
    if (aligned > std::numeric_limits<uint32_t>::max()) return false;
    *out = static_cast<uint32_t>(aligned);
    return true;
}

constexpr bool is_pow2_u32(uint32_t x) noexcept {
    return x != 0u && (x & (x - 1u)) == 0u;
}

constexpr bool is_valid_slot_size(uint32_t sz) noexcept {
    return sz == 1u || sz == 2u || sz == 4u || sz == 8u;
}

constexpr uint8_t fence_rank(AqlFenceScope scope) noexcept {
    return static_cast<uint8_t>(scope);
}

constexpr AqlFenceScope max_fence(AqlFenceScope a, AqlFenceScope b) noexcept {
    return fence_rank(a) >= fence_rank(b) ? a : b;
}

void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

uint64_t pack_edge_key(uint32_t u, uint32_t v) noexcept {
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
}

bool nodes_have_buffer_hazard(const AqlNodeSpec& earlier, const AqlNodeSpec& later) noexcept {
    if (earlier.buffer_accesses.empty() || later.buffer_accesses.empty()) return false;
    for (const auto& a : earlier.buffer_accesses) {
        for (const auto& b : later.buffer_accesses) {
            if (a.buffer_id == b.buffer_id && (a.is_write || b.is_write)) {
                return true; // RAW, WAW, or WAR
            }
        }
    }
    return false;
}

bool nodes_have_raw_or_waw(const AqlNodeSpec& earlier, const AqlNodeSpec& later) noexcept {
    if (earlier.buffer_accesses.empty() || later.buffer_accesses.empty()) return false;
    for (const auto& a : earlier.buffer_accesses) {
        if (!a.is_write) continue;
        for (const auto& b : later.buffer_accesses) {
            if (a.buffer_id == b.buffer_id) {
                return true; // RAW or WAW requires producer release + consumer acquire
            }
        }
    }
    return false;
}

bool can_patch_single_queue_done_bank(const AqlNodeSpec& node) noexcept {
    return node.done_bank_kernarg_offset != std::numeric_limits<uint32_t>::max() &&
           (node.done_bank_kernarg_offset % sizeof(int32_t)) == 0u &&
           node.done_bank_kernarg_offset <= node.kernarg_size &&
           (node.kernarg_size - node.done_bank_kernarg_offset) >= sizeof(int32_t);
}

bool validate_node_spec(const AqlNodeSpec& node, uint32_t index, std::string* err) {
    if (node.kernel_object == 0u) {
        set_err(err, "node " + std::to_string(index) + ": kernel_object must be non-zero");
        return false;
    }
    if (node.dimensions < 1 || node.dimensions > 3) {
        set_err(err, "node " + std::to_string(index) + ": dimensions must be in [1, 3]");
        return false;
    }
    if (node.workgroup_size_x == 0 || node.workgroup_size_y == 0 || node.workgroup_size_z == 0) {
        set_err(err, "node " + std::to_string(index) + ": workgroup size must be > 0");
        return false;
    }
    if (node.grid_size_x == 0 || node.grid_size_y == 0 || node.grid_size_z == 0) {
        set_err(err, "node " + std::to_string(index) + ": grid size must be > 0");
        return false;
    }
    if (node.grid_size_x < node.workgroup_size_x ||
        node.grid_size_y < node.workgroup_size_y ||
        node.grid_size_z < node.workgroup_size_z) {
        set_err(err, "node " + std::to_string(index) + ": grid size must be >= workgroup size");
        return false;
    }
    if (node.dimensions == 1 && (node.workgroup_size_y != 1 || node.workgroup_size_z != 1 ||
                                 node.grid_size_y != 1 || node.grid_size_z != 1)) {
        set_err(err, "node " + std::to_string(index) + ": 1D dispatch requires Y=Z=1");
        return false;
    }
    if (node.dimensions == 2 && (node.workgroup_size_z != 1 || node.grid_size_z != 1)) {
        set_err(err, "node " + std::to_string(index) + ": 2D dispatch requires Z=1");
        return false;
    }
    uint32_t aligned_stride = 0;
    if (!checked_align_up_u32(node.kernarg_size, kKernargAlignment, &aligned_stride)) {
        set_err(err, "node " + std::to_string(index) + ": kernarg_size overflows 64-byte alignment");
        return false;
    }
    const uint32_t stride = std::max(kKernargAlignment, aligned_stride);
    if (node.kernarg_size > stride || node.initial_kernarg.size() > node.kernarg_size ||
        node.initial_kernarg.size() > stride) {
        set_err(err, "node " + std::to_string(index) + ": initial_kernarg exceeds kernarg_size/stride");
        return false;
    }

    // Validate patch slots: valid size, bounds, natural alignment, and zero pairwise overlap.
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    ranges.reserve(node.patch_slots.size());
    for (size_t s = 0; s < node.patch_slots.size(); ++s) {
        const auto& slot = node.patch_slots[s];
        if (!is_valid_slot_size(slot.size)) {
            set_err(err, "node " + std::to_string(index) + ": patch slot " + std::to_string(s) +
                             " size must be 1, 2, 4, or 8");
            return false;
        }
        if ((slot.offset % slot.size) != 0u) {
            set_err(err, "node " + std::to_string(index) + ": patch slot " + std::to_string(s) +
                             " offset is not naturally aligned");
            return false;
        }
        if (slot.offset > node.kernarg_size || slot.size > (node.kernarg_size - slot.offset)) {
            set_err(err, "node " + std::to_string(index) + ": patch slot " + std::to_string(s) +
                             " exceeds kernarg_size");
            return false;
        }
        ranges.emplace_back(slot.offset, slot.offset + slot.size);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            set_err(err, "node " + std::to_string(index) + ": overlapping kernarg patch slots");
            return false;
        }
    }
    return true;
}

bool has_barrier_between(const std::vector<AqlPacketTemplate>& packets,
                         uint32_t prod_pos,
                         uint32_t cons_pos) noexcept {
    if (prod_pos >= cons_pos || cons_pos >= packets.size()) return false;
    for (uint32_t p = prod_pos + 1; p <= cons_pos; ++p) {
        if (header_barrier(packets[p].header)) return true;
    }
    return false;
}

// Position of the last packet <= pos that has both the barrier bit and an acquire fence, -1 = none. Such a packet starts
// after everything before it has completed, and its fence covers every packet behind it.
std::vector<int64_t> last_acquiring_barrier(const std::vector<AqlPacketTemplate>& packets) {
    std::vector<int64_t> out(packets.size(), -1);
    int64_t last = -1;
    for (size_t i = 0; i < packets.size(); ++i) {
        if (header_barrier(packets[i].header) && header_acquire(packets[i].header) != AqlFenceScope::None)
            last = static_cast<int64_t>(i);
        out[i] = last;
    }
    return out;
}

// Orderings that are not explicit edges: buffer hazards in input order, and serializing nodes against all others.
void add_implied_edges(const DependencyDag& dag, bool hazards, std::vector<AqlEdge>* edges) {
    std::unordered_map<uint64_t, uint32_t> writer;                // last writer of a buffer
    std::unordered_map<uint64_t, std::vector<uint32_t>> readers;  // readers since that write
    uint32_t since_serial = 0u;                                   // first node after the last serializing one
    for (uint32_t v = 0; v < dag.nodes.size(); ++v) {
        const auto& node = dag.nodes[v];
        if (node.serialize) {
            for (uint32_t u = since_serial > 0u ? since_serial - 1u : 0u; u < v; ++u) edges->push_back({u, v});
            since_serial = v + 1u;
        } else if (since_serial > 0u) {
            edges->push_back({since_serial - 1u, v});
        }
        if (!hazards) continue;
        for (const auto& a : node.buffer_accesses) {
            if (const auto w = writer.find(a.buffer_id); w != writer.end() && w->second != v) edges->push_back({w->second, v});
            if (a.is_write)
                for (uint32_t r : readers[a.buffer_id])
                    if (r != v) edges->push_back({r, v});
        }
        for (const auto& a : node.buffer_accesses) {
            if (a.is_write) {
                writer[a.buffer_id] = v;
                readers[a.buffer_id].clear();
            }
        }
        for (const auto& a : node.buffer_accesses)
            if (!a.is_write) readers[a.buffer_id].push_back(v);
    }
}

void tally_fence_stats(const AqlPacketTemplate& pkt, AqlCompileStats* stats) noexcept {
    if (header_barrier(pkt.header)) {
        ++stats->barrier_bit_count;
    } else {
        ++stats->disjoint_no_barrier_count;
    }
    switch (header_acquire(pkt.header)) {
        case AqlFenceScope::None: ++stats->acquire_none_count; break;
        case AqlFenceScope::Agent: ++stats->acquire_agent_count; break;
        case AqlFenceScope::System: ++stats->acquire_system_count; break;
    }
    switch (header_release(pkt.header)) {
        case AqlFenceScope::None: ++stats->release_none_count; break;
        case AqlFenceScope::Agent: ++stats->release_agent_count; break;
        case AqlFenceScope::System: ++stats->release_system_count; break;
    }
}

} // namespace

bool checked_align_up_u64(uint64_t value, uint64_t align, uint64_t* out) noexcept {
    if (out == nullptr || align == 0u) return false;
    const uint64_t rem = value % align;
    if (rem == 0u) {
        *out = value;
        return true;
    }
    const uint64_t add = align - rem;
    if (value > std::numeric_limits<uint64_t>::max() - add) return false;
    *out = value + add;
    return true;
}

uint64_t ns_to_hsa_ticks(uint64_t ns, uint64_t timestamp_freq_hz) noexcept {
    if (ns == 0u || timestamp_freq_hz == 0u) return 0u;
#if defined(__SIZEOF_INT128__)
    const __uint128_t prod = static_cast<__uint128_t>(ns) * static_cast<__uint128_t>(timestamp_freq_hz);
    const __uint128_t ticks = prod / static_cast<__uint128_t>(1'000'000'000ULL);
    if (ticks == 0u) return 1u;
    if (ticks > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ticks);
#else
    const long double ticks =
        (static_cast<long double>(ns) * static_cast<long double>(timestamp_freq_hz)) / 1.0e9L;
    if (ticks < 1.0L) return 1u;
    if (ticks >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(ticks);
#endif
}

bool parse_pci_bus_id(const char* bus_id_str, PciBdf* out) noexcept {
    if (bus_id_str == nullptr || out == nullptr) return false;
    unsigned int dom = 0, bus = 0, dev = 0, func = 0;
    char trailing = '\0';
    if (std::sscanf(bus_id_str, "%x:%x:%x.%x%c", &dom, &bus, &dev, &func, &trailing) != 4) {
        return false;
    }
    if (bus > 0xFFu || dev > 0x1Fu || func > 0x7u) return false;
    out->domain = dom;
    out->bus = bus;
    out->device = dev;
    out->function = func;
    out->valid = true;
    return true;
}

uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x == 0u) return 1u;
    if (x > (1u << 31)) return 0u;
    uint32_t v = x - 1u;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

uint32_t compute_required_ring_capacity(uint32_t node_count) noexcept {
    if (node_count == 0u || node_count > (1u << 29)) return 0u;
    const uint32_t doubled = node_count * 2u;
    const uint32_t cap = next_pow2_u32(doubled);
    if (cap == 0u) return 0u;
    return std::max(kMinRecommendedRingCapacity, cap);
}

uint32_t compute_required_ring_capacity_with_min(uint32_t node_count,
                                                 uint32_t min_ring_capacity) noexcept {
    if (node_count == 0u || node_count > (1u << 29)) return 0u;
    if (min_ring_capacity > (1u << 30)) return 0u;
    const uint32_t eff_min = next_pow2_u32(std::max(kMinRecommendedRingCapacity, min_ring_capacity));
    const uint32_t doubled = node_count * 2u;
    const uint32_t cap = next_pow2_u32(doubled);
    if (eff_min == 0u || cap == 0u) return 0u;
    return std::max(eff_min, cap);
}

ReplaySupport evaluate_amdkfd_replay_support(const ReplayEnvProbe& probe) noexcept {
    ReplaySupport out{};
    out.probe = probe;
    if (!probe.is_linux) {
        out.supported = false;
        out.reason = "non-Linux platform (Windows/macOS lacks amdkfd user queues)";
        return out;
    }
    if (probe.has_dev_dxg) {
        out.supported = false;
        out.reason = "WSL2 detected (/dev/dxg present); direct amdkfd AQL replay disabled";
        return out;
    }
    if (!probe.has_dev_kfd) {
        out.supported = false;
        out.reason = "/dev/kfd not found";
        return out;
    }
    if (!probe.kfd_rw_accessible) {
        out.supported = false;
        out.reason = "/dev/kfd is not read/write accessible (check render/video group)";
        return out;
    }
    out.supported = true;
    out.reason = "native Linux amdkfd queue replay available";
    return out;
}

ReplaySupport detect_amdkfd_replay_support() noexcept {
    ReplayEnvProbe probe{};
#if defined(__linux__)
    probe.is_linux = true;
    struct stat st{};
    if (::stat("/dev/dxg", &st) == 0) {
        probe.has_dev_dxg = true;
    }
    if (::stat("/dev/kfd", &st) == 0) {
        probe.has_dev_kfd = true;
        probe.kfd_rw_accessible = (::access("/dev/kfd", R_OK | W_OK) == 0);
    }
#endif
    return evaluate_amdkfd_replay_support(probe);
}

AqlReplayMode parse_aql_replay_mode_env(const char* env_value, std::string* warning) noexcept {
    if (env_value == nullptr) return AqlReplayMode::Off;
    std::string s(env_value);
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    if (s.empty() || s == "0") return AqlReplayMode::Off;
    if (s == "1") return AqlReplayMode::Tier1System;
    if (s == "2") return AqlReplayMode::Tier2Coalesced;
    if (s == "3") return AqlReplayMode::Tier3DualQueue;
    if (warning != nullptr) {
        *warning = "invalid NEFON_AQL_REPLAY='" + s + "', falling back to 0 (hipGraphLaunch)";
    }
    return AqlReplayMode::Off;
}

AqlPacketTemplate encode_barrier_and_packet(const AqlBarrierAndPacket& pkt) noexcept {
    return std::bit_cast<AqlPacketTemplate>(pkt);
}

AqlBarrierAndPacket decode_barrier_and_packet(const AqlPacketTemplate& pkt) noexcept {
    return std::bit_cast<AqlBarrierAndPacket>(pkt);
}

AqlPacketTemplate make_barrier_and_template(bool barrier,
                                            AqlFenceScope acquire,
                                            AqlFenceScope release,
                                            const uint64_t dep_signals[5],
                                            uint64_t completion_signal) noexcept {
    AqlBarrierAndPacket bp{};
    bp.header = make_aql_header(AqlPacketType::BarrierAnd, barrier, acquire, release);
    bp.reserved0 = 0u;
    bp.reserved1 = 0u;
    for (int i = 0; i < 5; ++i) {
        bp.dep_signal[i] = (dep_signals != nullptr) ? dep_signals[i] : 0u;
    }
    bp.reserved2 = 0u;
    bp.completion_signal = completion_signal;
    return encode_barrier_and_packet(bp);
}

AqlReplayMode resolve_effective_mode(AqlReplayMode requested, const ReplaySupport& support) noexcept {
    if (!support.supported) return AqlReplayMode::Off;
    return requested;
}

bool KernargSlabLayout::validate(std::string* err) const {
    if ((total_bytes % kKernargAlignment) != 0u) {
        set_err(err, "kernarg slab total_bytes is not 64-byte aligned");
        return false;
    }
    uint64_t cursor = 0u;
    std::vector<uint8_t> seen(entries.size(), 0u);
    if (node_to_exec_index.size() != entries.size() ||
        slots_by_exec_index.size() != entries.size()) {
        set_err(err, "kernarg slab metadata size mismatch");
        return false;
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (e.node_index >= entries.size()) {
            set_err(err, "kernarg slab entry node_index out of range");
            return false;
        }
        if (seen[e.node_index]) {
            set_err(err, "kernarg slab duplicate node_index");
            return false;
        }
        seen[e.node_index] = 1u;
        if (node_to_exec_index[e.node_index] != i) {
            set_err(err, "kernarg slab node_to_exec_index mismatch");
            return false;
        }
        if ((e.offset % kKernargAlignment) != 0u) {
            set_err(err, "kernarg slab entry offset is not 64-byte aligned");
            return false;
        }
        uint32_t aligned_size = 0;
        if (!checked_align_up_u32(e.size, kKernargAlignment, &aligned_size)) {
            set_err(err, "kernarg slab entry size overflows 64-byte alignment");
            return false;
        }
        const uint32_t min_stride = std::max(kKernargAlignment, aligned_size);
        if (e.size > e.stride || e.stride < min_stride || (e.stride % kKernargAlignment) != 0u) {
            set_err(err, "kernarg slab entry stride invalid");
            return false;
        }
        if (static_cast<uint64_t>(e.offset) < cursor) {
            set_err(err, "kernarg slab entries overlap");
            return false;
        }
        const uint64_t end = static_cast<uint64_t>(e.offset) + static_cast<uint64_t>(e.stride);
        if (end > static_cast<uint64_t>(total_bytes)) {
            set_err(err, "kernarg slab entry exceeds total_bytes");
            return false;
        }
        cursor = end;
        for (const auto& slot : slots_by_exec_index[i]) {
            if (!is_valid_slot_size(slot.size) || (slot.offset % slot.size) != 0u ||
                slot.offset > e.size || slot.size > (e.size - slot.offset)) {
                set_err(err, "kernarg slab patch slot invalid for entry " + std::to_string(i));
                return false;
            }
        }
    }
    return true;
}

bool AqlReplayPlan::init_slab_defaults(void* slab_base,
                                       size_t slab_bytes,
                                       const DependencyDag& dag,
                                       std::string* err) const {
    if (slab_base == nullptr || slab_bytes < slab.total_bytes) {
        set_err(err, "slab buffer null or smaller than slab.total_bytes");
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(slab_base) % kKernargAlignment) != 0u) {
        set_err(err, "slab buffer is not 64-byte aligned");
        return false;
    }
    if (exec_order.size() != dag.nodes.size() || slab.entries.size() != dag.nodes.size()) {
        set_err(err, "plan/dag node count mismatch in init_slab_defaults");
        return false;
    }
    auto* bytes = static_cast<uint8_t*>(slab_base);
    std::memset(bytes, 0, slab.total_bytes);
    for (size_t i = 0; i < slab.entries.size(); ++i) {
        const auto& e = slab.entries[i];
        const auto& node = dag.nodes[e.node_index];
        if (e.size > e.stride || node.initial_kernarg.size() > e.size ||
            node.initial_kernarg.size() > e.stride) {
            set_err(err, "initial_kernarg exceeds slab entry size/stride");
            return false;
        }
        if (static_cast<uint64_t>(e.offset) + static_cast<uint64_t>(e.size) > slab_bytes) {
            set_err(err, "slab entry exceeds provided slab_bytes");
            return false;
        }
        if (!node.initial_kernarg.empty()) {
            std::memcpy(bytes + e.offset, node.initial_kernarg.data(), node.initial_kernarg.size());
        }
        if (e.node_index < remapped_done_bank.size()) {
            const int32_t assigned = remapped_done_bank[e.node_index];
            if (assigned >= 0 && node.done_bank_kernarg_offset != std::numeric_limits<uint32_t>::max()) {
                if ((node.done_bank_kernarg_offset % sizeof(int32_t)) != 0u ||
                    node.done_bank_kernarg_offset > e.size ||
                    (e.size - node.done_bank_kernarg_offset) < sizeof(int32_t)) {
                    set_err(err, "init_slab_defaults: done_bank_kernarg_offset invalid or out of bounds");
                    return false;
                }
                std::memcpy(bytes + e.offset + node.done_bank_kernarg_offset, &assigned, sizeof(int32_t));
            }
        }
    }
    return true;
}

bool AqlReplayPlan::bind_kernarg_slab(uint64_t gpu_slab_base_addr, std::string* err) {
    if (gpu_slab_base_addr == 0u) {
        set_err(err, "gpu_slab_base_addr must be non-zero");
        return false;
    }
    if ((gpu_slab_base_addr % kKernargAlignment) != 0u) {
        set_err(err, "gpu_slab_base_addr must be 64-byte aligned");
        return false;
    }
    size_t slab_idx = 0u;
    for (size_t i = 0; i < packets.size(); ++i) {
        const AqlPacketType pt = header_type(packets[i].header);
        if (pt == AqlPacketType::KernelDispatch) {
            if (slab_idx >= slab.entries.size()) {
                set_err(err, "packet/slab entry count mismatch");
                return false;
            }
            packets[i].kernarg_address = gpu_slab_base_addr + static_cast<uint64_t>(slab.entries[slab_idx].offset);
            ++slab_idx;
        }
    }
    if (slab_idx != slab.entries.size()) {
        set_err(err, "packet/slab entry count mismatch");
        return false;
    }
    return true;
}

void AqlReplayPlan::bind_completion_signal(uint64_t signal_handle) noexcept {
    for (auto& pkt : packets) {
        pkt.completion_signal = 0u;
    }
    if (!packets.empty()) {
        packets.back().completion_signal = signal_handle;
    }
}

bool AqlReplayPlan::patch_dynamic_args(void* slab_base,
                                       size_t slab_bytes,
                                       uint32_t exec_index,
                                       KernargSlotTag tag,
                                       const void* data,
                                       uint32_t byte_size,
                                       uint32_t user_id,
                                       std::string* err) const {
    if (slab_base == nullptr || data == nullptr) {
        set_err(err, "patch_dynamic_args: null pointer");
        return false;
    }
    if (slab_bytes < slab.total_bytes) {
        set_err(err, "patch_dynamic_args: slab_bytes < slab.total_bytes");
        return false;
    }
    if (exec_index >= slab.entries.size() || exec_index >= slab.slots_by_exec_index.size()) {
        set_err(err, "patch_dynamic_args: exec_index out of range");
        return false;
    }
    const auto& entry = slab.entries[exec_index];
    const auto& slots = slab.slots_by_exec_index[exec_index];
    for (const auto& slot : slots) {
        if (slot.tag != tag) continue;
        if (tag == KernargSlotTag::Custom && slot.user_id != user_id) continue;
        if (slot.size != byte_size) {
            set_err(err, "patch_dynamic_args: byte_size mismatch for slot");
            return false;
        }
        const uint64_t dst_off = static_cast<uint64_t>(entry.offset) + static_cast<uint64_t>(slot.offset);
        if (dst_off > slab_bytes || static_cast<uint64_t>(byte_size) > (slab_bytes - dst_off)) {
            set_err(err, "patch_dynamic_args: write out of slab bounds");
            return false;
        }
        std::memcpy(static_cast<uint8_t*>(slab_base) + dst_off, data, byte_size);
        return true;
    }
    set_err(err, "patch_dynamic_args: matching slot not found");
    return false;
}

bool AqlReplayPlan::patch_dynamic_arg_by_node(void* slab_base,
                                              size_t slab_bytes,
                                              uint32_t node_index,
                                              KernargSlotTag tag,
                                              const void* data,
                                              uint32_t byte_size,
                                              uint32_t user_id,
                                              std::string* err) const {
    if (node_index >= slab.node_to_exec_index.size()) {
        set_err(err, "patch_dynamic_arg_by_node: node_index out of range");
        return false;
    }
    return patch_dynamic_args(
        slab_base, slab_bytes, slab.node_to_exec_index[node_index], tag, data, byte_size, user_id, err);
}

bool compile_aql_template(const DependencyDag& dag,
                          AqlReplayMode mode,
                          AqlReplayPlan* out_plan,
                          std::string* err,
                          const AqlCompileOptions& options) {
    if (out_plan == nullptr) {
        set_err(err, "compile_aql_template: out_plan is null");
        return false;
    }
    if (mode == AqlReplayMode::Off || mode == AqlReplayMode::Tier3DualQueue) {
        set_err(err, mode == AqlReplayMode::Off
                         ? "compile_aql_template: AqlReplayMode::Off does not compile an AQL plan"
                         : "compile_aql_template: use compile_dual_queue_aql_template for Tier3DualQueue");
        return false;
    }
    if (dag.nodes.empty()) {
        set_err(err, "compile_aql_template: DAG has no nodes");
        return false;
    }
    if (dag.nodes.size() > std::numeric_limits<uint32_t>::max() - 1u) {
        set_err(err, "compile_aql_template: node count exceeds uint32_t");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    const uint32_t total_pkts = n + (options.append_completion_barrier ? 1u : 0u);
    const uint32_t ring_cap = compute_required_ring_capacity_with_min(total_pkts, options.min_ring_capacity);
    if (ring_cap == 0u) {
        set_err(err, "compile_aql_template: node count or min_ring_capacity invalid/overflow");
        return false;
    }

    for (uint32_t i = 0; i < n; ++i) {
        if (!validate_node_spec(dag.nodes[i], i, err)) return false;
    }

    // Deduplicate edges and validate bounds / self-loops.
    std::vector<std::vector<uint32_t>> adj(n);
    std::vector<uint32_t> indeg(n, 0u);
    std::unordered_set<uint64_t> seen_edges;
    seen_edges.reserve(dag.edges.size() * 2u + 1u);

    // Tier-1 runs the nodes one by one, so only Tier-2 needs the implied orderings.
    std::vector<AqlEdge> order_edges = dag.edges;
    if (mode == AqlReplayMode::Tier2Coalesced) add_implied_edges(dag, options.level_schedule, &order_edges);

    for (size_t e_idx = 0; e_idx < order_edges.size(); ++e_idx) {
        const auto& e = order_edges[e_idx];
        if (e.producer >= n || e.consumer >= n) {
            set_err(err, "edge " + std::to_string(e_idx) + ": node index out of range");
            return false;
        }
        if (e.producer == e.consumer) {
            set_err(err, "edge " + std::to_string(e_idx) + ": self-loop on node " + std::to_string(e.producer));
            return false;
        }
        const uint64_t key = pack_edge_key(e.producer, e.consumer);
        if (seen_edges.insert(key).second) {
            adj[e.producer].push_back(e.consumer);
            ++indeg[e.consumer];
        }
    }

    // Deterministic Kahn topological sort using a min-heap (preserves input order among ready nodes).
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t i = 0; i < n; ++i) {
        if (indeg[i] == 0u) ready.push(i);
    }

    std::vector<uint32_t> exec_order;
    std::vector<uint32_t> depth(n, 0u);
    exec_order.reserve(n);
    while (!ready.empty()) {
        const uint32_t u = ready.top();
        ready.pop();
        exec_order.push_back(u);
        for (uint32_t v : adj[u]) {
            depth[v] = std::max(depth[v], depth[u] + 1u);
            if (--indeg[v] == 0u) ready.push(v);
        }
    }

    if (exec_order.size() != n) {
        set_err(err, "compile_aql_template: cycle detected in dependency DAG");
        return false;
    }
    if (mode == AqlReplayMode::Tier2Coalesced && options.level_schedule) {
        std::sort(exec_order.begin(), exec_order.end(),
                  [&](uint32_t a, uint32_t b) { return depth[a] != depth[b] ? depth[a] < depth[b] : a < b; });
    }

    std::vector<uint32_t> node_to_exec(n, 0u);
    for (uint32_t pos = 0; pos < n; ++pos) {
        node_to_exec[exec_order[pos]] = pos;
    }

    // Compute per-packet barrier bit, acquire/release fences, and Wave-81 8-bank done_bank remap.
    const uint32_t max_banks = std::clamp<uint32_t>(options.max_banks_per_wave, 1u, 8u);
    std::vector<uint8_t> barriers(n, 0u);
    std::vector<AqlFenceScope> acquires(n, AqlFenceScope::None);
    std::vector<AqlFenceScope> releases(n, AqlFenceScope::None);
    std::vector<int32_t> remapped_done_bank(n, -1);
    uint32_t implicit_hazard_count = 0u;
    uint32_t bank_overflow_splits = 0u;
    uint32_t fixed_bank_collision_splits = 0u;
    uint32_t remapped_bank_count = 0u;
    uint32_t max_banks_in_wave = 0u;

    if (mode == AqlReplayMode::Tier1System) {
        for (uint32_t pos = 0; pos < n; ++pos) {
            const uint32_t u = exec_order[pos];
            const auto& node = dag.nodes[u];
            barriers[pos] = (pos > 0u) ? 1u : 0u;
            acquires[pos] = AqlFenceScope::System;
            releases[pos] = AqlFenceScope::System;
            if (node.done_bank >= 0) {
                const bool can_remap = options.allow_bank_remap && can_patch_single_queue_done_bank(node);
                if (static_cast<uint32_t>(node.done_bank) >= max_banks) {
                    if (can_remap) {
                        remapped_done_bank[u] = 0;
                        ++remapped_bank_count;
                    } else if (options.fail_closed_on_unremappable_bank) {
                        set_err(err, "compile_aql_template: unremappable node " + std::to_string(u) +
                                         " has done_bank=" + std::to_string(node.done_bank) +
                                         " >= max_banks=" + std::to_string(max_banks));
                        return false;
                    } else {
                        remapped_done_bank[u] = node.done_bank;
                    }
                } else {
                    remapped_done_bank[u] = node.done_bank;
                }
                max_banks_in_wave = std::max<uint32_t>(max_banks_in_wave, 1u);
            }
        }
    } else {
        // Tier-2 Coalesced:
        // - Packet [0], root-wave nodes (no explicit/implicit producer), and nodes with
        //   requires_system_acquire or reads_host_updated_inputs ALWAYS acquire at SYSTEM scope.
        // - Final packet [N-1] (when N > 1) ALWAYS sets BARRIER=1 so slow parallel branches finish
        //   before completion_signal fires (prevents premature kernarg reuse / UAF).
        // - Final packet [N-1] and host_visible_output nodes ALWAYS release at SYSTEM scope.
        // - Wave-81 P0 fix: tracks g_exl3_splitk_done banks [0..max_banks-1] per BARRIER=0 wave,
        //   remapping colliding split-K nodes across 8 banks (splitting wave if > max_banks or fixed collision).
        std::vector<uint8_t> has_explicit_in(n, 0u);
        std::vector<uint8_t> has_explicit_out(n, 0u);
        for (const auto& e : dag.edges) {
            has_explicit_out[e.producer] = 1u;
            has_explicit_in[e.consumer] = 1u;
        }

        std::unordered_map<uint64_t, uint32_t> last_writer_pos;
        std::unordered_map<uint64_t, uint32_t> last_reader_pos;
        uint32_t wave_start_pos = 0u;
        uint32_t bank_count_in_wave = 0u;
        uint32_t wave_bank_mask = 0u;

        std::vector<std::vector<uint32_t>> preds_by_pos(n);
        for (uint64_t key : seen_edges) {
            const uint32_t u = static_cast<uint32_t>(key >> 32);
            const uint32_t v = static_cast<uint32_t>(key & 0xFFFFFFFFu);
            preds_by_pos[node_to_exec[v]].push_back(node_to_exec[u]);
        }

        int64_t last_serialize_pos = -1;
        for (uint32_t pos = 0; pos < n; ++pos) {
            if (dag.nodes[exec_order[pos]].serialize) {
                last_serialize_pos = static_cast<int64_t>(pos);
            }
        }
        const bool allow_rel_elide =
            options.elide_gfx11_intra_agent_release && options.append_completion_barrier;
        const auto can_elide_rel_at = [&](uint32_t p_pos) noexcept -> bool {
            if (!allow_rel_elide || static_cast<int64_t>(p_pos) <= last_serialize_pos) return false;
            const auto& p_nd = dag.nodes[exec_order[p_pos]];
            return !p_nd.serialize && !p_nd.host_visible_output;
        };

        for (uint32_t pos = 0; pos < n; ++pos) {
            const uint32_t u = exec_order[pos];
            const auto& node = dag.nodes[u];

            bool need_barrier = false;
            bool has_implicit_raw_waw = false;
            bool need_agent_acquire = (has_explicit_in[u] != 0u);

            for (uint32_t p_pos : preds_by_pos[pos]) {
                if (!can_elide_rel_at(p_pos)) {
                    releases[p_pos] = max_fence(releases[p_pos], AqlFenceScope::Agent);
                }
                if (p_pos >= wave_start_pos) {
                    need_barrier = true;
                }
            }

            for (const auto& acc : node.buffer_accesses) {
                auto wit = last_writer_pos.find(acc.buffer_id);
                if (wit != last_writer_pos.end()) {
                    const uint32_t p_pos = wit->second;
                    if (!can_elide_rel_at(p_pos)) {
                        releases[p_pos] = max_fence(releases[p_pos], AqlFenceScope::Agent);
                    }
                    need_agent_acquire = true;
                    has_implicit_raw_waw = true;
                    if (p_pos >= wave_start_pos) {
                        need_barrier = true;
                    }
                    if (!has_explicit_in[u]) {
                        ++implicit_hazard_count;
                    }
                }
                if (acc.is_write) {
                    auto rit = last_reader_pos.find(acc.buffer_id);
                    if (rit != last_reader_pos.end()) {
                        const uint32_t r_pos = rit->second;
                        if (r_pos >= wave_start_pos) {
                            need_barrier = true;
                        }
                        if (!has_explicit_in[u]) {
                            ++implicit_hazard_count;
                        }
                    }
                }
            }

            // Wave-81 P0 done_bank wave-width / collision check.
            const bool uses_bank = (node.done_bank >= 0);
            const bool can_remap = uses_bank && options.allow_bank_remap && can_patch_single_queue_done_bank(node);
            bool split_for_bank_overflow = false;
            bool split_for_fixed_collision = false;

            if (uses_bank && !need_barrier) {
                if (bank_count_in_wave >= max_banks) {
                    need_barrier = true;
                    split_for_bank_overflow = true;
                } else if (!can_remap) {
                    if (options.fail_closed_on_unremappable_bank &&
                        static_cast<uint32_t>(node.done_bank) >= max_banks) {
                        set_err(err, "compile_aql_template: unremappable node " + std::to_string(u) +
                                         " has done_bank=" + std::to_string(node.done_bank) +
                                         " >= max_banks=" + std::to_string(max_banks));
                        return false;
                    }
                    if (static_cast<uint32_t>(node.done_bank) < max_banks &&
                        ((wave_bank_mask >> static_cast<uint32_t>(node.done_bank)) & 1u) != 0u) {
                        need_barrier = true;
                        split_for_fixed_collision = true;
                    }
                }
            }

            // P0-(a) fix: when NOT appending a dedicated completion barrier packet, final packet [N-1]
            // ALWAYS sets BARRIER=1 when N > 1 so no slower parallel branch can remain in flight past
            // completion_signal release. When append_completion_barrier=true, the trailing BARRIER_AND
            // packet drains the entire final wave so parallel leaves stay concurrent!
            if (!options.append_completion_barrier && pos == (n - 1u) && n > 1u) {
                need_barrier = true;
            }

            if (pos > 0u && need_barrier) {
                barriers[pos] = 1u;
                wave_start_pos = pos;
                bank_count_in_wave = 0u;
                wave_bank_mask = 0u;
                if (split_for_bank_overflow) ++bank_overflow_splits;
                if (split_for_fixed_collision) ++fixed_bank_collision_splits;
            } else {
                barriers[pos] = 0u;
            }

            if (uses_bank) {
                int32_t assigned = -1;
                if (can_remap) {
                    const uint32_t free_bit = static_cast<uint32_t>(std::countr_zero(~wave_bank_mask));
                    if (free_bit >= max_banks) {
                        set_err(err, "compile_aql_template: internal done_bank allocator overflow");
                        return false;
                    }
                    assigned = static_cast<int32_t>(free_bit);
                    if (assigned != node.done_bank) ++remapped_bank_count;
                } else {
                    if (static_cast<uint32_t>(node.done_bank) >= max_banks) {
                        set_err(err, "compile_aql_template: unremappable node " + std::to_string(u) +
                                         " has done_bank=" + std::to_string(node.done_bank) +
                                         " outside [0.." + std::to_string(max_banks - 1u) + "]");
                        return false;
                    }
                    assigned = node.done_bank;
                }
                wave_bank_mask |= (1u << static_cast<uint32_t>(assigned));
                ++bank_count_in_wave;
                max_banks_in_wave = std::max(max_banks_in_wave, bank_count_in_wave);
                remapped_done_bank[u] = assigned;
            }

            // P1 fix: never emit NONE acquire on packet [0], root wave nodes (unless deduplicated under
            // Wave-85 dedup_post_barrier_system_acquire, since packet [0]'s SYSTEM acquire completes before CP MEC
            // dispatches any subsequent packet [1..N-1]), or explicit host-updated consumers.
            const bool is_root_wave = (has_explicit_in[u] == 0u && !has_implicit_raw_waw);
            const bool root_needs_sys =
                is_root_wave && (!options.dedup_post_barrier_system_acquire || !options.one_acquire_per_wave);
            if (pos == 0u || root_needs_sys || node.requires_system_acquire || node.reads_host_updated_inputs) {
                acquires[pos] = AqlFenceScope::System;
            } else if (need_agent_acquire) {
                acquires[pos] = max_fence(acquires[pos], AqlFenceScope::Agent);
            } else {
                acquires[pos] = AqlFenceScope::None;
            }

            const bool writes_any = std::any_of(node.buffer_accesses.begin(), node.buffer_accesses.end(),
                                                [](const AqlBufferAccess& a) { return a.is_write; });
            if ((!options.append_completion_barrier && pos == (n - 1u)) || node.host_visible_output) {
                releases[pos] = AqlFenceScope::System;
            } else if (node.serialize ||
                       (!can_elide_rel_at(pos) &&
                        (has_explicit_out[u] != 0u || (options.append_completion_barrier && writes_any)))) {
                releases[pos] = max_fence(releases[pos], AqlFenceScope::Agent);
            }

            for (const auto& acc : node.buffer_accesses) {
                if (acc.is_write) {
                    last_writer_pos[acc.buffer_id] = pos;
                } else {
                    last_reader_pos[acc.buffer_id] = pos;
                }
            }
        }
    }

    if (mode == AqlReplayMode::Tier2Coalesced && options.one_acquire_per_wave) {
        for (uint32_t pos = 0u, opener = 0u; pos < n; ++pos) {
            if (pos == 0u || barriers[pos] != 0u) {
                opener = pos;
            } else if (acquires[pos] == AqlFenceScope::Agent && opener > 0u) {
                acquires[opener] = max_fence(acquires[opener], AqlFenceScope::Agent);
                acquires[pos] = AqlFenceScope::None;
            }
        }
    }

    // Build 64-byte aligned persistent kernarg slab layout + AQL packet templates (checked u64 math).
    AqlReplayPlan plan{};
    plan.mode = mode;
    plan.options = options;
    plan.options.max_banks_per_wave = max_banks;
    plan.exec_order = std::move(exec_order);
    plan.remapped_done_bank = std::move(remapped_done_bank);
    plan.required_ring_capacity = ring_cap;
    plan.packets.resize(n);
    plan.slab.entries.resize(n);
    plan.slab.slots_by_exec_index.resize(n);
    plan.slab.node_to_exec_index = std::move(node_to_exec);

    uint64_t slab_cursor = 0u;
    for (uint32_t pos = 0; pos < n; ++pos) {
        const uint32_t u = plan.exec_order[pos];
        const auto& node = dag.nodes[u];

        uint64_t aligned_sz = 0u;
        if (!checked_align_up_u64(static_cast<uint64_t>(node.kernarg_size), kKernargAlignment, &aligned_sz) ||
            aligned_sz > std::numeric_limits<uint32_t>::max()) {
            set_err(err, "compile_aql_template: kernarg stride overflow");
            return false;
        }
        const uint64_t stride64 = std::max<uint64_t>(kKernargAlignment, aligned_sz);
        if (node.kernarg_size > stride64 || node.initial_kernarg.size() > stride64) {
            set_err(err, "compile_aql_template: kernarg size exceeds aligned stride");
            return false;
        }
        if (slab_cursor > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - stride64) {
            set_err(err, "compile_aql_template: kernarg slab size overflow");
            return false;
        }
        plan.slab.entries[pos] = KernargSlabEntry{
            u,
            static_cast<uint32_t>(slab_cursor),
            node.kernarg_size,
            static_cast<uint32_t>(stride64),
        };
        plan.slab.slots_by_exec_index[pos] = node.patch_slots;
        slab_cursor += stride64;

        AqlPacketTemplate pkt{};
        pkt.header = make_aql_header(AqlPacketType::KernelDispatch,
                                     barriers[pos] != 0u,
                                     acquires[pos],
                                     releases[pos]);
        pkt.setup = make_aql_setup(node.dimensions);
        pkt.workgroup_size_x = node.workgroup_size_x;
        pkt.workgroup_size_y = node.workgroup_size_y;
        pkt.workgroup_size_z = node.workgroup_size_z;
        pkt.reserved0 = 0u;
        pkt.grid_size_x = node.grid_size_x;
        pkt.grid_size_y = node.grid_size_y;
        pkt.grid_size_z = node.grid_size_z;
        pkt.private_segment_size = node.private_segment_size;
        pkt.group_segment_size = node.group_segment_size;
        pkt.kernel_object = node.kernel_object;
        pkt.kernarg_address = 0u;
        pkt.reserved2 = 0u;
        pkt.completion_signal = 0u;
        plan.packets[pos] = pkt;

        tally_fence_stats(pkt, &plan.stats);
    }

    if (options.append_completion_barrier) {
        // Dedicated trailing BARRIER_AND completion packet (Astra P0-(a)):
        // BARRIER=1 drains ALL prior dispatches (including parallel leaves), ACQUIRE=AGENT + RELEASE=SYSTEM
        // flushes GL2 to host-visible system memory before completion_signal fires.
        const AqlPacketTemplate tail_barrier = make_barrier_and_template(
            /*barrier=*/true, AqlFenceScope::Agent, AqlFenceScope::System, nullptr, 0u);
        plan.packets.push_back(tail_barrier);
        tally_fence_stats(tail_barrier, &plan.stats);
        plan.stats.standalone_barrier_packets = 1u;
    } else {
        plan.stats.standalone_barrier_packets = 0u;
    }

    plan.slab.total_bytes = static_cast<uint32_t>(slab_cursor);
    plan.stats.node_count = n;
    plan.stats.edge_count = static_cast<uint32_t>(seen_edges.size());
    plan.stats.implicit_hazard_edges = implicit_hazard_count;
    plan.stats.bank_overflow_splits = bank_overflow_splits;
    plan.stats.fixed_bank_collision_splits = fixed_bank_collision_splits;
    plan.stats.remapped_bank_count = remapped_bank_count;
    plan.stats.max_banks_in_wave = max_banks_in_wave;
    plan.stats.required_ring_capacity = ring_cap;
    plan.stats.kernarg_slab_bytes = static_cast<uint32_t>(slab_cursor);

    if (!validate_aql_plan(dag, plan, err)) return false;

    *out_plan = std::move(plan);
    return true;
}

bool validate_aql_plan(const DependencyDag& dag,
                       const AqlReplayPlan& plan,
                       std::string* err) {
    if (plan.mode == AqlReplayMode::Off || plan.mode == AqlReplayMode::Tier3DualQueue) {
        set_err(err, "validate_aql_plan: invalid single-queue mode");
        return false;
    }
    const size_t n_sz = dag.nodes.size();
    if (n_sz == 0u || n_sz > std::numeric_limits<uint32_t>::max() - 1u) {
        set_err(err, "validate_aql_plan: invalid node count");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(n_sz);
    const bool has_tail_barrier = plan.options.append_completion_barrier;
    const size_t expected_pkts = static_cast<size_t>(n) + (has_tail_barrier ? 1u : 0u);
    if (plan.packets.size() != expected_pkts || plan.exec_order.size() != n) {
        set_err(err, "validate_aql_plan: packet/exec_order size mismatch");
        return false;
    }
    const uint32_t min_cap =
        compute_required_ring_capacity_with_min(static_cast<uint32_t>(expected_pkts), plan.options.min_ring_capacity);
    if (min_cap == 0u || !is_pow2_u32(plan.required_ring_capacity) || plan.required_ring_capacity < min_cap) {
        set_err(err, "validate_aql_plan: ring capacity insufficient or not power of 2");
        return false;
    }
    if (!plan.slab.validate(err)) return false;

    // Track explicit incoming edges & implicit writers so root wave can be audited.
    std::vector<uint8_t> has_explicit_in(n, 0u);
    for (const auto& e : dag.edges) {
        if (e.producer >= n || e.consumer >= n) {
            set_err(err, "validate_aql_plan: edge endpoint out of range");
            return false;
        }
        has_explicit_in[e.consumer] = 1u;
    }

    // Verify exec_order is a valid permutation and slab entries match node sizes.
    std::vector<uint32_t> pos_of(n, n);
    for (uint32_t pos = 0; pos < n; ++pos) {
        const uint32_t u = plan.exec_order[pos];
        if (u >= n || pos_of[u] != n) {
            set_err(err, "validate_aql_plan: exec_order is not a valid permutation");
            return false;
        }
        pos_of[u] = pos;
        const auto& se = plan.slab.entries[pos];
        const auto& nd = dag.nodes[u];
        if (se.node_index != u) {
            set_err(err, "validate_aql_plan: slab entry order disagrees with exec_order");
            return false;
        }
        if (nd.kernarg_size > se.stride || nd.initial_kernarg.size() > se.stride) {
            set_err(err, "validate_aql_plan: node kernarg size exceeds slab stride");
            return false;
        }
    }

    std::vector<uint8_t> has_implicit_raw_waw(n, 0u);
    for (uint32_t p_pos = 0; p_pos < n; ++p_pos) {
        const auto& prod = dag.nodes[plan.exec_order[p_pos]];
        if (prod.buffer_accesses.empty()) continue;
        for (uint32_t c_pos = p_pos + 1; c_pos < n; ++c_pos) {
            const uint32_t cu = plan.exec_order[c_pos];
            const auto& cons = dag.nodes[cu];
            if (nodes_have_raw_or_waw(prod, cons)) {
                has_implicit_raw_waw[cu] = 1u;
            }
        }
    }

    // Validate individual packets, Tier-1/completion/root/host-io invariants, AND Wave-81 P0 done_bank uniqueness.
    const uint32_t max_banks = std::clamp<uint32_t>(plan.options.max_banks_per_wave, 1u, 8u);
    if (plan.options.elide_gfx11_intra_agent_release && !has_tail_barrier) {
        set_err(err, "validate_aql_plan: elide_gfx11_intra_agent_release requires append_completion_barrier=true");
        return false;
    }
    if (!plan.remapped_done_bank.empty() && plan.remapped_done_bank.size() != n) {
        set_err(err, "validate_aql_plan: remapped_done_bank size mismatch");
        return false;
    }
    uint32_t wave_bank_mask = 0u;
    for (uint32_t pos = 0; pos < n; ++pos) {
        const auto& pkt = plan.packets[pos];
        const uint32_t u = plan.exec_order[pos];
        const auto& node = dag.nodes[u];
        if (header_type(pkt.header) != AqlPacketType::KernelDispatch) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) + " is not KernelDispatch");
            return false;
        }
        if (pos == 0u || header_barrier(pkt.header)) {
            wave_bank_mask = 0u;
        }
        if (node.done_bank >= 0) {
            const int32_t bk = (!plan.remapped_done_bank.empty()) ? plan.remapped_done_bank[u] : node.done_bank;
            if (bk < 0 || static_cast<uint32_t>(bk) >= max_banks || static_cast<uint32_t>(bk) >= 8u) {
                set_err(err, "validate_aql_plan: done_bank out of range [0.." + std::to_string(max_banks - 1u) +
                                 "] on node " + std::to_string(u) + " (bank=" + std::to_string(bk) + ")");
                return false;
            }
            const uint32_t bit = 1u << static_cast<uint32_t>(bk);
            if ((wave_bank_mask & bit) != 0u) {
                set_err(err, "validate_aql_plan: P0 done_bank collision in BARRIER=0 wave on bank " +
                                 std::to_string(bk) + " (node " + std::to_string(u) +
                                 ", pos " + std::to_string(pos) + ")");
                return false;
            }
            if (!can_patch_single_queue_done_bank(node) && bk != node.done_bank) {
                set_err(err, "validate_aql_plan: done_bank remapped without valid kernarg patch offset on node " +
                                 std::to_string(u));
                return false;
            }
            wave_bank_mask |= bit;
        } else if (!plan.remapped_done_bank.empty() && plan.remapped_done_bank[u] != -1) {
            set_err(err, "validate_aql_plan: unexpected remapped_done_bank on non-splitk node " + std::to_string(u));
            return false;
        }
        if (pkt.reserved0 != 0u || pkt.reserved2 != 0u) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) + " reserved field non-zero");
            return false;
        }
        if (pkt.workgroup_size_x == 0 || pkt.workgroup_size_y == 0 || pkt.workgroup_size_z == 0 ||
            pkt.grid_size_x == 0 || pkt.grid_size_y == 0 || pkt.grid_size_z == 0) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) + " has zero dispatch dim");
            return false;
        }
        if (pkt.kernel_object != node.kernel_object) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) + " kernel_object mismatch");
            return false;
        }
        const AqlFenceScope acq = header_acquire(pkt.header);
        const AqlFenceScope rel = header_release(pkt.header);
        if (plan.mode == AqlReplayMode::Tier1System) {
            if (acq != AqlFenceScope::System || rel != AqlFenceScope::System) {
                set_err(err, "validate_aql_plan: Tier1 packet " + std::to_string(pos) + " must use SYSTEM fences");
                return false;
            }
            if (header_barrier(pkt.header) != (pos > 0u)) {
                set_err(err, "validate_aql_plan: Tier1 packet " + std::to_string(pos) + " barrier mismatch");
                return false;
            }
        }
        // P0-(a) fix: when no trailing completion BARRIER_AND packet is appended, final packet [N-1]
        // must set BARRIER=1 whenever N > 1 and release with SYSTEM fence.
        if (!has_tail_barrier && pos == (n - 1u) && n > 1u && !header_barrier(pkt.header)) {
            set_err(err, "validate_aql_plan: final completion packet [N-1] must set BARRIER=1 when N > 1");
            return false;
        }
        if (((!has_tail_barrier && pos == n - 1u) || node.host_visible_output) && rel != AqlFenceScope::System) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) +
                             " must release with SYSTEM fence");
            return false;
        }
        if (has_tail_barrier && !plan.options.elide_gfx11_intra_agent_release) {
            const bool writes_any = std::any_of(node.buffer_accesses.begin(), node.buffer_accesses.end(),
                                                [](const AqlBufferAccess& a) { return a.is_write; });
            if (writes_any && rel == AqlFenceScope::None) {
                set_err(err, "validate_aql_plan: writer packet " + std::to_string(pos) +
                                 " must release >= AGENT before trailing completion barrier");
                return false;
            }
        }
        // P1 fix: packet [0], root nodes (unless dedup_post_barrier_system_acquire && one_acquire_per_wave,
        // where packet [0]'s SYSTEM acquire covers the entire single-submit batch), and explicit host-updated
        // consumers must acquire with SYSTEM scope.
        const bool is_root_wave = (has_explicit_in[u] == 0u && has_implicit_raw_waw[u] == 0u);
        const bool must_sys_acq =
            pos == 0u ||
            (is_root_wave && (!plan.options.dedup_post_barrier_system_acquire || !plan.options.one_acquire_per_wave)) ||
            node.requires_system_acquire ||
            node.reads_host_updated_inputs;
        if (must_sys_acq && acq != AqlFenceScope::System) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) +
                             " (root/host-updated) must acquire with SYSTEM fence");
            return false;
        }
    }

    if (has_tail_barrier) {
        const AqlBarrierAndPacket tail = decode_barrier_and_packet(plan.packets[n]);
        if (header_type(tail.header) != AqlPacketType::BarrierAnd || !header_barrier(tail.header) ||
            header_release(tail.header) != AqlFenceScope::System || tail.reserved0 != 0u ||
            tail.reserved1 != 0u || tail.reserved2 != 0u) {
            set_err(err, "validate_aql_plan: trailing completion packet must be BARRIER_AND with BARRIER=1 and SYSTEM release");
            return false;
        }
    }

    // With one acquire per wave a consumer may use NONE if a packet between it and the producer has the barrier bit and acquires.
    const std::vector<int64_t> covered = last_acquiring_barrier(plan.packets);
    const auto acquires_after = [&](uint32_t p_pos, uint32_t c_pos) {
        return header_acquire(plan.packets[c_pos].header) != AqlFenceScope::None ||
               (plan.options.one_acquire_per_wave && covered[c_pos] > static_cast<int64_t>(p_pos));
    };

    // A serializing node may touch anything: it runs alone, sees everything before it, and everything behind it sees its writes.
    if (plan.mode == AqlReplayMode::Tier2Coalesced) {
        const auto fenced = [&](uint32_t pos) {
            return header_barrier(plan.packets[pos].header) && header_acquire(plan.packets[pos].header) != AqlFenceScope::None;
        };
        for (uint32_t pos = 0, unreleased = 0; pos < n; ++pos) {  // unreleased = packets since the last serializing node without release
            const bool released = header_release(plan.packets[pos].header) != AqlFenceScope::None;
            if (!dag.nodes[plan.exec_order[pos]].serialize) {
                unreleased += released ? 0u : 1u;
                continue;
            }
            if ((pos > 0u && !fenced(pos)) || unreleased != 0u || !released || (pos + 1u < n && !fenced(pos + 1u))) {
                set_err(err, "validate_aql_plan: node " + std::to_string(plan.exec_order[pos]) + " must run alone between two fences");
                return false;
            }
        }
    }

    // Verify every explicit DAG edge respects topo order, barrier ordering, and >= AGENT fences.
    for (const auto& e : dag.edges) {
        const uint32_t p_pos = pos_of[e.producer];
        const uint32_t c_pos = pos_of[e.consumer];
        if (p_pos >= c_pos) {
            set_err(err, "validate_aql_plan: edge violates topological order (" +
                             std::to_string(e.producer) + " -> " + std::to_string(e.consumer) + ")");
            return false;
        }
        if (!has_barrier_between(plan.packets, p_pos, c_pos)) {
            set_err(err, "validate_aql_plan: missing barrier across edge (" +
                             std::to_string(e.producer) + " -> " + std::to_string(e.consumer) + ")");
            return false;
        }
        if (!plan.options.elide_gfx11_intra_agent_release &&
            header_release(plan.packets[p_pos].header) == AqlFenceScope::None) {
            set_err(err, "validate_aql_plan: illegal NONE release fence on producer node " +
                             std::to_string(e.producer));
            return false;
        }
        if (!acquires_after(p_pos, c_pos)) {
            set_err(err, "validate_aql_plan: illegal NONE acquire fence on consumer node " +
                             std::to_string(e.consumer));
            return false;
        }
    }

    // Verify implicit buffer hazards across packets that carry buffer_accesses metadata.
    for (uint32_t p_pos = 0; p_pos < n; ++p_pos) {
        const auto& prod = dag.nodes[plan.exec_order[p_pos]];
        if (prod.buffer_accesses.empty()) continue;
        for (uint32_t c_pos = p_pos + 1; c_pos < n; ++c_pos) {
            const auto& cons = dag.nodes[plan.exec_order[c_pos]];
            if (!nodes_have_buffer_hazard(prod, cons)) continue;
            if (!has_barrier_between(plan.packets, p_pos, c_pos)) {
                set_err(err, "validate_aql_plan: missing barrier across implicit buffer hazard (" +
                                 std::to_string(plan.exec_order[p_pos]) + " -> " +
                                 std::to_string(plan.exec_order[c_pos]) + ")");
                return false;
            }
            if (nodes_have_raw_or_waw(prod, cons)) {
                if (!plan.options.elide_gfx11_intra_agent_release &&
                    header_release(plan.packets[p_pos].header) == AqlFenceScope::None) {
                    set_err(err, "validate_aql_plan: illegal NONE release on buffer producer " +
                                     std::to_string(plan.exec_order[p_pos]));
                    return false;
                }
                if (!acquires_after(p_pos, c_pos)) {
                    set_err(err, "validate_aql_plan: illegal NONE acquire on buffer consumer " +
                                     std::to_string(plan.exec_order[c_pos]));
                    return false;
                }
            }
        }
    }

    return true;
}

EmitResult AqlRingEmitter::emit_batch(const RingView& ring, const AqlReplayPlan& plan) noexcept {
    EmitResult res{};
    if (ring.base_address == nullptr || !ring.load_read_index || !ring.load_write_index ||
        !ring.store_write_index_release || !ring.ring_doorbell_release) {
        res.error = "RingView incomplete";
        return res;
    }
    if ((reinterpret_cast<uintptr_t>(ring.base_address) % 64u) != 0u) {
        res.error = "RingView base_address not 64-byte aligned";
        return res;
    }
    if (!is_pow2_u32(ring.capacity) || ring.capacity < plan.required_ring_capacity) {
        res.error = "RingView capacity invalid or smaller than required_ring_capacity";
        return res;
    }
    if (plan.packets.empty()) {
        res.error = "plan has no packets";
        return res;
    }
    const uint64_t n = static_cast<uint64_t>(plan.packets.size());
    if (n > ring.capacity) {
        res.error = "packet batch exceeds ring capacity";
        return res;
    }

    const uint64_t write_idx = ring.load_write_index();
    bool space_ok = false;
    if (ring.cached_read_index != nullptr) {
        const uint64_t cached_r = *ring.cached_read_index;
        if (write_idx >= cached_r) {
            const uint64_t est_in_flight = write_idx - cached_r;
            if (est_in_flight <= ring.capacity && (ring.capacity - est_in_flight) >= n) {
                space_ok = true;
            }
        }
    }
    if (!space_ok) {
        const uint64_t read_idx = ring.load_read_index();
        if (ring.cached_read_index != nullptr) {
            *ring.cached_read_index = read_idx;
        }
        const uint64_t in_flight = write_idx - read_idx;
        if (in_flight > ring.capacity || (ring.capacity - in_flight) < n) {
            res.error = "AQL ring full (backpressure triggered to avoid overwrite)";
            return res;
        }
    }

    const uint64_t mask = static_cast<uint64_t>(ring.capacity - 1u);

    // Classic HSA batching: write packets [1..N-1] completely FIRST while packet [0] stays INVALID.
    for (uint64_t i = 1; i < n; ++i) {
        uint8_t* dst = ring.base_address + (((write_idx + i) & mask) * 64u);
        std::memcpy(dst, &plan.packets[i], 64u);
    }

    // Write packet [0] payload bytes [4..63] before publishing full_header [0..3].
    uint8_t* slot0 = ring.base_address + ((write_idx & mask) * 64u);
    const uint8_t* src0 = reinterpret_cast<const uint8_t*>(&plan.packets[0]);
    std::memcpy(slot0 + 4u, src0 + 4u, 60u);

    // Release-publish packet [0] header+setup word LAST so MEC never observes torn packets [1..N-1].
    // store_write_index_release + ring_doorbell_release (screlease) order slot0_hdr before doorbell MMIO.
    write_combining_fence();
    const uint32_t full_header0 = plan.packets[0].packed_full_header();
    std::atomic_ref<uint32_t> slot0_hdr(*reinterpret_cast<uint32_t*>(slot0));
    slot0_hdr.store(full_header0, std::memory_order_release);

    const uint64_t end_dispatch_id = write_idx + n;
    const uint64_t doorbell_val = end_dispatch_id - 1u;
    ring.store_write_index_release(end_dispatch_id);
    ring.ring_doorbell_release(doorbell_val);

    res.ok = true;
    res.base_dispatch_id = write_idx;
    res.end_dispatch_id = end_dispatch_id;
    res.doorbell_value = doorbell_val;
    res.packets_emitted = static_cast<uint32_t>(n);
    res.doorbell_rings = 1u;
    res.error = "";
    return res;
}

// ============================================================================
// Astra P0-(b): QueueLifecycleGuard (monotonic deadline, poison, safe teardown)
// ============================================================================
bool QueueLifecycleGuard::can_reset_signal(std::string* err) const noexcept {
    if (poisoned_) {
        set_err(err, "cannot reset signal: queue is poisoned after timeout");
        return false;
    }
    if (awaiting_completion_) {
        set_err(err, "cannot reset signal while prior GPU work is still pending");
        return false;
    }
    return true;
}

bool QueueLifecycleGuard::can_submit(std::string* err) const noexcept {
    if (poisoned_) {
        set_err(err, "queue poisoned after timeout; refusing further submissions");
        return false;
    }
    if (awaiting_completion_) {
        set_err(err, "prior batch has not completed; refusing to overwrite kernarg/signal");
        return false;
    }
    return true;
}

bool QueueLifecycleGuard::wait_until_deadline(uint64_t timeout_ns,
                                              uint64_t timestamp_freq_hz,
                                              int64_t expected,
                                              const std::function<uint64_t()>& now_ticks_fn,
                                              const std::function<int64_t(uint64_t wait_ticks)>& wait_fn,
                                              const std::function<void()>& on_timeout_inactivate,
                                              std::string* err) noexcept {
    if (poisoned_) {
        set_err(err, "queue is poisoned after prior timeout");
        return false;
    }
    if (!now_ticks_fn || !wait_fn) {
        set_err(err, "wait_until_deadline: missing clock or wait callback");
        return false;
    }
    const uint64_t effective_ns = normalize_wait_timeout_ns(timeout_ns);
    const uint64_t freq = timestamp_freq_hz == 0u ? 1'000'000'000ULL : timestamp_freq_hz;
    const uint64_t budget_ticks = ns_to_hsa_ticks(effective_ns, freq);
    const uint64_t start_ticks = now_ticks_fn();

    for (;;) {
        const uint64_t now_ticks = now_ticks_fn();
        const uint64_t elapsed = (now_ticks >= start_ticks) ? (now_ticks - start_ticks) : 0u;
        if (elapsed >= budget_ticks) {
            const int64_t poll = wait_fn(0u);
            if (poll == expected) {
                awaiting_completion_ = false;
                return true;
            }
            poisoned_ = true;
            if (on_timeout_inactivate) on_timeout_inactivate();
            set_err(err, "HSA completion signal timeout (queue poisoned; got=" + std::to_string(poll) +
                             ", expected=" + std::to_string(expected) + ")");
            return false;
        }
        const uint64_t rem_ticks = budget_ticks - elapsed;
        const int64_t got = wait_fn(rem_ticks);
        if (got == expected) {
            awaiting_completion_ = false;
            return true;
        }
    }
}

bool QueueLifecycleGuard::prepare_safe_teardown(uint64_t drain_timeout_ns,
                                                const std::function<bool(uint64_t timeout_ns)>& drain_fn,
                                                const std::function<bool()>& inactivate_and_destroy_queues_fn,
                                                const std::function<bool()>& queues_quiesced_fn) noexcept {
    if (!poisoned_ && awaiting_completion_) {
        if (!drain_fn || !drain_fn(drain_timeout_ns)) {
            poisoned_ = true;
        }
    }
    const bool was_poisoned = poisoned_;
    const bool destroyed_ok = inactivate_and_destroy_queues_fn ? inactivate_and_destroy_queues_fn() : false;
    const bool quiesced_ok = queues_quiesced_fn ? queues_quiesced_fn() : !was_poisoned;
    const bool safe_to_free = destroyed_ok && (!was_poisoned || quiesced_ok);
    awaiting_completion_ = false;
    poisoned_ = false;
    return safe_to_free;
}

// ============================================================================
// AMDGPU Code Object V5 (COV5) ELF64 + MsgPack Parser & Kernarg Packer
// ============================================================================
namespace {

bool read_le16(const uint8_t* buf, size_t len, size_t off, uint16_t* out) noexcept {
    if (off > len || len - off < 2u) return false;
    *out = static_cast<uint16_t>(buf[off]) | (static_cast<uint16_t>(buf[off + 1u]) << 8);
    return true;
}

bool read_le32(const uint8_t* buf, size_t len, size_t off, uint32_t* out) noexcept {
    if (off > len || len - off < 4u) return false;
    *out = static_cast<uint32_t>(buf[off]) |
           (static_cast<uint32_t>(buf[off + 1u]) << 8) |
           (static_cast<uint32_t>(buf[off + 2u]) << 16) |
           (static_cast<uint32_t>(buf[off + 3u]) << 24);
    return true;
}

bool read_le64(const uint8_t* buf, size_t len, size_t off, uint64_t* out) noexcept {
    if (off > len || len - off < 8u) return false;
    uint64_t v = 0u;
    for (size_t i = 0; i < 8u; ++i) {
        v |= (static_cast<uint64_t>(buf[off + i]) << (8u * i));
    }
    *out = v;
    return true;
}

bool read_be16(const uint8_t* buf, size_t len, size_t off, uint16_t* out) noexcept {
    if (off > len || len - off < 2u) return false;
    *out = (static_cast<uint16_t>(buf[off]) << 8) | static_cast<uint16_t>(buf[off + 1u]);
    return true;
}

bool read_be32(const uint8_t* buf, size_t len, size_t off, uint32_t* out) noexcept {
    if (off > len || len - off < 4u) return false;
    *out = (static_cast<uint32_t>(buf[off]) << 24) |
           (static_cast<uint32_t>(buf[off + 1u]) << 16) |
           (static_cast<uint32_t>(buf[off + 2u]) << 8) |
           static_cast<uint32_t>(buf[off + 3u]);
    return true;
}

bool read_be64(const uint8_t* buf, size_t len, size_t off, uint64_t* out) noexcept {
    if (off > len || len - off < 8u) return false;
    uint64_t v = 0u;
    for (size_t i = 0; i < 8u; ++i) {
        v = (v << 8) | static_cast<uint64_t>(buf[off + i]);
    }
    *out = v;
    return true;
}

// Bounds-checked, recursion-capped streaming MsgPack reader tailored for NT_AMDGPU_METADATA.
class MsgPackCursor {
public:
    MsgPackCursor(const uint8_t* data, size_t size) noexcept : data_(data), size_(size) {}

    bool read_byte(uint8_t* out) noexcept {
        if (pos_ >= size_) return false;
        *out = data_[pos_++];
        return true;
    }

    bool read_str(std::string* out) {
        uint8_t tag = 0;
        if (!read_byte(&tag)) return false;
        uint32_t slen = 0;
        if ((tag & 0xE0u) == 0xA0u) {
            slen = tag & 0x1Fu;
        } else if (tag == 0xD9u) {
            uint8_t b = 0;
            if (!read_byte(&b)) return false;
            slen = b;
        } else if (tag == 0xDAu) {
            uint16_t s = 0;
            if (!read_be16(data_, size_, pos_, &s)) return false;
            pos_ += 2u;
            slen = s;
        } else if (tag == 0xDBu) {
            if (!read_be32(data_, size_, pos_, &slen)) return false;
            pos_ += 4u;
        } else {
            return false;
        }
        if (slen > size_ - pos_) return false;
        out->assign(reinterpret_cast<const char*>(data_ + pos_), slen);
        pos_ += slen;
        return true;
    }

    bool read_uint(uint64_t* out) noexcept {
        uint8_t tag = 0;
        if (!read_byte(&tag)) return false;
        if (tag <= 0x7Fu) {
            *out = tag;
            return true;
        }
        if (tag == 0xCCu) {
            uint8_t v = 0;
            if (!read_byte(&v)) return false;
            *out = v;
            return true;
        }
        if (tag == 0xCDu) {
            uint16_t v = 0;
            if (!read_be16(data_, size_, pos_, &v)) return false;
            pos_ += 2u;
            *out = v;
            return true;
        }
        if (tag == 0xCEu) {
            uint32_t v = 0;
            if (!read_be32(data_, size_, pos_, &v)) return false;
            pos_ += 4u;
            *out = v;
            return true;
        }
        if (tag == 0xCFu) {
            uint64_t v = 0;
            if (!read_be64(data_, size_, pos_, &v)) return false;
            pos_ += 8u;
            *out = v;
            return true;
        }
        if (tag == 0xD0u) {
            uint8_t raw = 0;
            if (!read_byte(&raw)) return false;
            const int8_t sv = static_cast<int8_t>(raw);
            if (sv < 0) return false;
            *out = static_cast<uint64_t>(sv);
            return true;
        }
        if (tag == 0xD1u) {
            uint16_t raw = 0;
            if (!read_be16(data_, size_, pos_, &raw)) return false;
            pos_ += 2u;
            const int16_t sv = static_cast<int16_t>(raw);
            if (sv < 0) return false;
            *out = static_cast<uint64_t>(sv);
            return true;
        }
        if (tag == 0xD2u) {
            uint32_t raw = 0;
            if (!read_be32(data_, size_, pos_, &raw)) return false;
            pos_ += 4u;
            const int32_t sv = static_cast<int32_t>(raw);
            if (sv < 0) return false;
            *out = static_cast<uint64_t>(sv);
            return true;
        }
        if (tag == 0xD3u) {
            uint64_t raw = 0;
            if (!read_be64(data_, size_, pos_, &raw)) return false;
            pos_ += 8u;
            const int64_t sv = static_cast<int64_t>(raw);
            if (sv < 0) return false;
            *out = static_cast<uint64_t>(sv);
            return true;
        }
        return false;
    }

    bool read_bool(bool* out) noexcept {
        uint8_t tag = 0;
        if (!read_byte(&tag)) return false;
        if (tag == 0xC2u) { *out = false; return true; }
        if (tag == 0xC3u) { *out = true; return true; }
        return false;
    }

    bool read_map_len(uint32_t* out) noexcept {
        uint8_t tag = 0;
        if (!read_byte(&tag)) return false;
        if ((tag & 0xF0u) == 0x80u) {
            *out = tag & 0x0Fu;
            return true;
        }
        if (tag == 0xDEu) {
            uint16_t v = 0;
            if (!read_be16(data_, size_, pos_, &v)) return false;
            pos_ += 2u;
            *out = v;
            return true;
        }
        if (tag == 0xDFu) {
            if (!read_be32(data_, size_, pos_, out)) return false;
            pos_ += 4u;
            return true;
        }
        return false;
    }

    bool read_array_len(uint32_t* out) noexcept {
        uint8_t tag = 0;
        if (!read_byte(&tag)) return false;
        if ((tag & 0xF0u) == 0x90u) {
            *out = tag & 0x0Fu;
            return true;
        }
        if (tag == 0xDCu) {
            uint16_t v = 0;
            if (!read_be16(data_, size_, pos_, &v)) return false;
            pos_ += 2u;
            *out = v;
            return true;
        }
        if (tag == 0xDDu) {
            if (!read_be32(data_, size_, pos_, out)) return false;
            pos_ += 4u;
            return true;
        }
        return false;
    }

    bool skip_value(int depth = 0) noexcept {
        if (depth > 16) return false;
        uint8_t tag = 0;
        if (!read_byte(&tag)) return false;
        if (tag <= 0x7Fu || tag >= 0xE0u || tag == 0xC0u || tag == 0xC2u || tag == 0xC3u) {
            return true;
        }
        if ((tag & 0xE0u) == 0xA0u) {
            const uint32_t n = tag & 0x1Fu;
            if (n > size_ - pos_) return false;
            pos_ += n;
            return true;
        }
        if ((tag & 0xF0u) == 0x90u) {
            const uint32_t n = tag & 0x0Fu;
            for (uint32_t i = 0; i < n; ++i) {
                if (!skip_value(depth + 1)) return false;
            }
            return true;
        }
        if ((tag & 0xF0u) == 0x80u) {
            const uint32_t n = tag & 0x0Fu;
            for (uint32_t i = 0; i < n; ++i) {
                if (!skip_value(depth + 1) || !skip_value(depth + 1)) return false;
            }
            return true;
        }
        switch (tag) {
            case 0xCCu: case 0xD0u: return skip_bytes(1u);
            case 0xCDu: case 0xD1u: case 0xD4u: return skip_bytes(2u);
            case 0xD5u: return skip_bytes(3u);
            case 0xCAu: case 0xCEu: case 0xD2u: return skip_bytes(4u);
            case 0xD6u: return skip_bytes(5u);
            case 0xCBu: case 0xCFu: case 0xD3u: return skip_bytes(8u);
            case 0xD7u: return skip_bytes(9u);
            case 0xD8u: return skip_bytes(17u);
            case 0xC4u: case 0xD9u: {
                uint8_t n = 0;
                return read_byte(&n) && skip_bytes(n);
            }
            case 0xC5u: case 0xDAu: {
                uint16_t n = 0;
                if (!read_be16(data_, size_, pos_, &n)) return false;
                pos_ += 2u;
                return skip_bytes(n);
            }
            case 0xC6u: case 0xDBu: {
                uint32_t n = 0;
                if (!read_be32(data_, size_, pos_, &n)) return false;
                pos_ += 4u;
                return skip_bytes(n);
            }
            case 0xC7u: {
                uint8_t n = 0;
                return read_byte(&n) && skip_bytes(static_cast<size_t>(n) + 1u);
            }
            case 0xC8u: {
                uint16_t n = 0;
                if (!read_be16(data_, size_, pos_, &n)) return false;
                pos_ += 2u;
                return skip_bytes(static_cast<size_t>(n) + 1u);
            }
            case 0xC9u: {
                uint32_t n = 0;
                if (!read_be32(data_, size_, pos_, &n)) return false;
                pos_ += 4u;
                return skip_bytes(static_cast<size_t>(n) + 1u);
            }
            case 0xDCu: {
                uint16_t n = 0;
                if (!read_be16(data_, size_, pos_, &n)) return false;
                pos_ += 2u;
                for (uint32_t i = 0; i < n; ++i) if (!skip_value(depth + 1)) return false;
                return true;
            }
            case 0xDDu: {
                uint32_t n = 0;
                if (!read_be32(data_, size_, pos_, &n)) return false;
                pos_ += 4u;
                for (uint32_t i = 0; i < n; ++i) if (!skip_value(depth + 1)) return false;
                return true;
            }
            case 0xDEu: {
                uint16_t n = 0;
                if (!read_be16(data_, size_, pos_, &n)) return false;
                pos_ += 2u;
                for (uint32_t i = 0; i < n; ++i) {
                    if (!skip_value(depth + 1) || !skip_value(depth + 1)) return false;
                }
                return true;
            }
            case 0xDFu: {
                uint32_t n = 0;
                if (!read_be32(data_, size_, pos_, &n)) return false;
                pos_ += 4u;
                for (uint32_t i = 0; i < n; ++i) {
                    if (!skip_value(depth + 1) || !skip_value(depth + 1)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }

private:
    bool skip_bytes(size_t n) noexcept {
        if (n > size_ - pos_) return false;
        pos_ += n;
        return true;
    }
    const uint8_t* data_ = nullptr;
    size_t size_ = 0u;
    size_t pos_ = 0u;
};

bool is_supported_cov5_hidden_kind(Cov5ValueKind kind) noexcept {
    switch (kind) {
        case Cov5ValueKind::HiddenBlockCountX:
        case Cov5ValueKind::HiddenBlockCountY:
        case Cov5ValueKind::HiddenBlockCountZ:
        case Cov5ValueKind::HiddenGroupSizeX:
        case Cov5ValueKind::HiddenGroupSizeY:
        case Cov5ValueKind::HiddenGroupSizeZ:
        case Cov5ValueKind::HiddenRemainderX:
        case Cov5ValueKind::HiddenRemainderY:
        case Cov5ValueKind::HiddenRemainderZ:
        case Cov5ValueKind::HiddenGlobalOffsetX:
        case Cov5ValueKind::HiddenGlobalOffsetY:
        case Cov5ValueKind::HiddenGlobalOffsetZ:
        case Cov5ValueKind::HiddenGridDims:
        case Cov5ValueKind::HiddenDynamicLdsSize:
        case Cov5ValueKind::HiddenNone:
            return true;
        default:
            return false;
    }
}

bool decode_cov5_msgpack_note(const uint8_t* payload,
                              size_t payload_size,
                              const std::unordered_map<std::string, uint64_t>& sym_vaddrs,
                              std::vector<Cov5KernelMetadata>* out_kernels,
                              std::string* err) {
    MsgPackCursor cur(payload, payload_size);
    uint32_t root_entries = 0;
    if (!cur.read_map_len(&root_entries)) {
        set_err(err, "COV5 metadata note is not a valid MsgPack map");
        return false;
    }
    uint32_t ver_major = 0, ver_minor = 0;
    std::vector<Cov5KernelMetadata> note_kernels;
    for (uint32_t r = 0; r < root_entries; ++r) {
        std::string rkey;
        if (!cur.read_str(&rkey)) {
            set_err(err, "COV5 metadata root map key unreadable");
            return false;
        }
        if (rkey == "amdhsa.version") {
            uint32_t alen = 0;
            if (!cur.read_array_len(&alen)) return false;
            for (uint32_t i = 0; i < alen; ++i) {
                uint64_t v = 0;
                if (!cur.read_uint(&v)) return false;
                if (i == 0u) ver_major = static_cast<uint32_t>(v);
                else if (i == 1u) ver_minor = static_cast<uint32_t>(v);
            }
        } else if (rkey == "amdhsa.kernels") {
            uint32_t kcount = 0;
            if (!cur.read_array_len(&kcount)) {
                set_err(err, "COV5 amdhsa.kernels is not an array");
                return false;
            }
            note_kernels.reserve(note_kernels.size() + kcount);
            for (uint32_t ki = 0; ki < kcount; ++ki) {
                uint32_t kfields = 0;
                if (!cur.read_map_len(&kfields)) {
                    set_err(err, "COV5 kernel entry is not a map");
                    return false;
                }
                Cov5KernelMetadata km{};
                for (uint32_t f = 0; f < kfields; ++f) {
                    std::string fkey;
                    if (!cur.read_str(&fkey)) {
                        set_err(err, "COV5 kernel map key unreadable");
                        return false;
                    }
                    if (fkey == ".name") {
                        if (!cur.read_str(&km.name)) return false;
                    } else if (fkey == ".symbol") {
                        if (!cur.read_str(&km.symbol)) return false;
                    } else if (fkey == ".kernarg_segment_size") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.kernarg_segment_size = static_cast<uint32_t>(v);
                    } else if (fkey == ".kernarg_segment_align") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.kernarg_segment_align = static_cast<uint32_t>(v);
                    } else if (fkey == ".group_segment_fixed_size") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.group_segment_fixed_size = static_cast<uint32_t>(v);
                    } else if (fkey == ".private_segment_fixed_size") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.private_segment_fixed_size = static_cast<uint32_t>(v);
                    } else if (fkey == ".max_flat_workgroup_size") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.max_flat_workgroup_size = static_cast<uint32_t>(v);
                    } else if (fkey == ".wavefront_size") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.wavefront_size = static_cast<uint32_t>(v);
                    } else if (fkey == ".sgpr_count") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.sgpr_count = static_cast<uint32_t>(v);
                    } else if (fkey == ".vgpr_count") {
                        uint64_t v = 0;
                        if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                        km.vgpr_count = static_cast<uint32_t>(v);
                    } else if (fkey == ".uses_dynamic_stack") {
                        if (!cur.read_bool(&km.uses_dynamic_stack)) return false;
                    } else if (fkey == ".args") {
                        uint32_t acount = 0;
                        if (!cur.read_array_len(&acount)) return false;
                        for (uint32_t ai = 0; ai < acount; ++ai) {
                            uint32_t afields = 0;
                            if (!cur.read_map_len(&afields)) return false;
                            Cov5KernelArg arg{};
                            for (uint32_t af = 0; af < afields; ++af) {
                                std::string akey;
                                if (!cur.read_str(&akey)) return false;
                                if (akey == ".offset") {
                                    uint64_t v = 0;
                                    if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                                    arg.offset = static_cast<uint32_t>(v);
                                } else if (akey == ".size") {
                                    uint64_t v = 0;
                                    if (!cur.read_uint(&v) || v > std::numeric_limits<uint32_t>::max()) return false;
                                    arg.size = static_cast<uint32_t>(v);
                                } else if (akey == ".value_kind") {
                                    if (!cur.read_str(&arg.raw_kind)) return false;
                                    arg.kind = parse_cov5_value_kind(arg.raw_kind);
                                } else {
                                    if (!cur.skip_value()) return false;
                                }
                            }
                            if (arg.is_hidden() || (arg.kind == Cov5ValueKind::Unknown &&
                                                    arg.raw_kind.rfind("hidden_", 0) == 0)) {
                                km.has_hidden_args = true;
                                if (arg.kind == Cov5ValueKind::HiddenDynamicLdsSize) {
                                    km.has_dynamic_lds_arg = true;
                                }
                                if (!is_supported_cov5_hidden_kind(arg.kind)) {
                                    km.has_unsupported_hidden_args = true;
                                }
                                km.hidden_args.push_back(std::move(arg));
                            } else {
                                km.explicit_args.push_back(std::move(arg));
                            }
                        }
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                }
                std::stable_sort(km.explicit_args.begin(), km.explicit_args.end(),
                                 [](const Cov5KernelArg& a, const Cov5KernelArg& b) { return a.offset < b.offset; });
                if (!km.symbol.empty()) {
                    if (auto sit = sym_vaddrs.find(km.symbol); sit != sym_vaddrs.end()) {
                        km.symbol_vaddr = sit->second;
                    }
                }
                note_kernels.push_back(std::move(km));
            }
        } else {
            if (!cur.skip_value()) return false;
        }
    }
    for (auto& km : note_kernels) {
        km.version_major = ver_major;
        km.version_minor = ver_minor;
        out_kernels->push_back(std::move(km));
    }
    return true;
}

void parse_elf64_symbol_table(const uint8_t* elf,
                              size_t len,
                              uint64_t shoff,
                              uint16_t shentsize,
                              uint16_t shnum,
                              std::unordered_map<std::string, uint64_t>* out_syms) {
    if (shoff == 0u || shentsize < 64u || shnum == 0u) return;
    if (shoff > len || static_cast<uint64_t>(shnum) * shentsize > len - shoff) return;
    for (uint16_t i = 0; i < shnum; ++i) {
        const size_t base = static_cast<size_t>(shoff) + static_cast<size_t>(i) * shentsize;
        uint32_t sh_type = 0, sh_link = 0;
        uint64_t sym_off = 0, sym_sz = 0, sym_entsz = 0;
        if (!read_le32(elf, len, base + 4u, &sh_type) ||
            !read_le64(elf, len, base + 24u, &sym_off) ||
            !read_le64(elf, len, base + 32u, &sym_sz) ||
            !read_le32(elf, len, base + 40u, &sh_link) ||
            !read_le64(elf, len, base + 56u, &sym_entsz)) {
            continue;
        }
        // SHT_SYMTAB (2) or SHT_DYNSYM (11)
        if ((sh_type != 2u && sh_type != 11u) || sym_entsz < 24u || sh_link >= shnum) continue;
        if (sym_off > len || sym_sz > len - sym_off) continue;
        const size_t str_sh = static_cast<size_t>(shoff) + static_cast<size_t>(sh_link) * shentsize;
        uint64_t str_off = 0, str_sz = 0;
        if (!read_le64(elf, len, str_sh + 24u, &str_off) ||
            !read_le64(elf, len, str_sh + 32u, &str_sz)) {
            continue;
        }
        if (str_off > len || str_sz > len - str_off) continue;
        const uint64_t count = sym_sz / sym_entsz;
        for (uint64_t s = 0; s < count; ++s) {
            const size_t se = static_cast<size_t>(sym_off + s * sym_entsz);
            uint32_t st_name = 0;
            uint64_t st_value = 0;
            if (!read_le32(elf, len, se + 0u, &st_name) ||
                !read_le64(elf, len, se + 8u, &st_value)) {
                continue;
            }
            if (st_name == 0u || st_name >= str_sz) continue;
            const char* name_ptr = reinterpret_cast<const char*>(elf + str_off + st_name);
            const size_t max_n = static_cast<size_t>(str_sz - st_name);
            const void* nul = std::memchr(name_ptr, '\0', max_n);
            if (!nul) continue;
            const size_t nlen = static_cast<size_t>(static_cast<const char*>(nul) - name_ptr);
            if (nlen >= 3u && std::memcmp(name_ptr + nlen - 3u, ".kd", 3u) == 0) {
                (*out_syms)[std::string(name_ptr, nlen)] = st_value;
            }
        }
    }
}

} // namespace

Cov5ValueKind parse_cov5_value_kind(std::string_view k) noexcept {
    if (k == "by_value") return Cov5ValueKind::ByValue;
    if (k == "global_buffer") return Cov5ValueKind::GlobalBuffer;
    if (k == "dynamic_shared_pointer") return Cov5ValueKind::DynamicSharedPointer;
    if (k == "sampler") return Cov5ValueKind::Sampler;
    if (k == "image") return Cov5ValueKind::Image;
    if (k == "pipe") return Cov5ValueKind::Pipe;
    if (k == "queue") return Cov5ValueKind::Queue;
    if (k == "hidden_block_count_x") return Cov5ValueKind::HiddenBlockCountX;
    if (k == "hidden_block_count_y") return Cov5ValueKind::HiddenBlockCountY;
    if (k == "hidden_block_count_z") return Cov5ValueKind::HiddenBlockCountZ;
    if (k == "hidden_group_size_x") return Cov5ValueKind::HiddenGroupSizeX;
    if (k == "hidden_group_size_y") return Cov5ValueKind::HiddenGroupSizeY;
    if (k == "hidden_group_size_z") return Cov5ValueKind::HiddenGroupSizeZ;
    if (k == "hidden_remainder_x") return Cov5ValueKind::HiddenRemainderX;
    if (k == "hidden_remainder_y") return Cov5ValueKind::HiddenRemainderY;
    if (k == "hidden_remainder_z") return Cov5ValueKind::HiddenRemainderZ;
    if (k == "hidden_global_offset_x") return Cov5ValueKind::HiddenGlobalOffsetX;
    if (k == "hidden_global_offset_y") return Cov5ValueKind::HiddenGlobalOffsetY;
    if (k == "hidden_global_offset_z") return Cov5ValueKind::HiddenGlobalOffsetZ;
    if (k == "hidden_grid_dims") return Cov5ValueKind::HiddenGridDims;
    if (k == "hidden_dynamic_lds_size") return Cov5ValueKind::HiddenDynamicLdsSize;
    if (k == "hidden_printf_buffer") return Cov5ValueKind::HiddenPrintfBuffer;
    if (k == "hidden_hostcall_buffer") return Cov5ValueKind::HiddenHostcallBuffer;
    if (k == "hidden_multigrid_sync_arg") return Cov5ValueKind::HiddenMultigridSyncArg;
    if (k == "hidden_heap_v1") return Cov5ValueKind::HiddenHeapV1;
    if (k == "hidden_default_queue") return Cov5ValueKind::HiddenDefaultQueue;
    if (k == "hidden_completion_action") return Cov5ValueKind::HiddenCompletionAction;
    if (k == "hidden_private_base") return Cov5ValueKind::HiddenPrivateBase;
    if (k == "hidden_shared_base") return Cov5ValueKind::HiddenSharedBase;
    if (k == "hidden_queue_ptr") return Cov5ValueKind::HiddenQueuePtr;
    if (k == "hidden_none") return Cov5ValueKind::HiddenNone;
    return Cov5ValueKind::Unknown;
}

uint32_t expected_cov5_hidden_arg_size(Cov5ValueKind kind) noexcept {
    switch (kind) {
        case Cov5ValueKind::HiddenBlockCountX:
        case Cov5ValueKind::HiddenBlockCountY:
        case Cov5ValueKind::HiddenBlockCountZ:
        case Cov5ValueKind::HiddenDynamicLdsSize:
        case Cov5ValueKind::HiddenPrivateBase:
        case Cov5ValueKind::HiddenSharedBase:
            return 4u;
        case Cov5ValueKind::HiddenGroupSizeX:
        case Cov5ValueKind::HiddenGroupSizeY:
        case Cov5ValueKind::HiddenGroupSizeZ:
        case Cov5ValueKind::HiddenRemainderX:
        case Cov5ValueKind::HiddenRemainderY:
        case Cov5ValueKind::HiddenRemainderZ:
        case Cov5ValueKind::HiddenGridDims:
            return 2u;
        case Cov5ValueKind::HiddenGlobalOffsetX:
        case Cov5ValueKind::HiddenGlobalOffsetY:
        case Cov5ValueKind::HiddenGlobalOffsetZ:
        case Cov5ValueKind::HiddenPrintfBuffer:
        case Cov5ValueKind::HiddenHostcallBuffer:
        case Cov5ValueKind::HiddenMultigridSyncArg:
        case Cov5ValueKind::HiddenHeapV1:
        case Cov5ValueKind::HiddenDefaultQueue:
        case Cov5ValueKind::HiddenCompletionAction:
        case Cov5ValueKind::HiddenQueuePtr:
            return 8u;
        default:
            return 0u;
    }
}

bool parse_amdgpu_cov5_elf(const uint8_t* elf,
                           size_t len,
                           std::vector<Cov5KernelMetadata>* out_kernels,
                           std::string* err) {
    if (elf == nullptr || out_kernels == nullptr || len < 64u) {
        set_err(err, "parse_amdgpu_cov5_elf: null or truncated ELF");
        return false;
    }
    if (elf[0] != 0x7Fu || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') {
        set_err(err, "parse_amdgpu_cov5_elf: invalid ELF magic");
        return false;
    }
    if (elf[4] != 2u || elf[5] != 1u) {
        set_err(err, "parse_amdgpu_cov5_elf: expected 64-bit little-endian ELF");
        return false;
    }
    uint16_t e_machine = 0, e_phentsize = 0, e_phnum = 0, e_shentsize = 0, e_shnum = 0;
    uint64_t e_phoff = 0, e_shoff = 0;
    if (!read_le16(elf, len, 18u, &e_machine) ||
        !read_le64(elf, len, 32u, &e_phoff) ||
        !read_le64(elf, len, 40u, &e_shoff) ||
        !read_le16(elf, len, 54u, &e_phentsize) ||
        !read_le16(elf, len, 56u, &e_phnum) ||
        !read_le16(elf, len, 58u, &e_shentsize) ||
        !read_le16(elf, len, 60u, &e_shnum)) {
        set_err(err, "parse_amdgpu_cov5_elf: truncated ELF header");
        return false;
    }
    if (e_machine != 224u) { // EM_AMDGPU == 224
        set_err(err, "parse_amdgpu_cov5_elf: ELF e_machine is not EM_AMDGPU (224)");
        return false;
    }

    std::unordered_map<std::string, uint64_t> sym_vaddrs;
    parse_elf64_symbol_table(elf, len, e_shoff, e_shentsize, e_shnum, &sym_vaddrs);

    std::vector<std::pair<uint64_t, uint64_t>> note_ranges;
    if (e_phnum > 0u && e_phentsize >= 56u && e_phoff <= len &&
        static_cast<uint64_t>(e_phnum) * e_phentsize <= len - e_phoff) {
        for (uint16_t i = 0; i < e_phnum; ++i) {
            const size_t base = static_cast<size_t>(e_phoff) + static_cast<size_t>(i) * e_phentsize;
            uint32_t p_type = 0;
            uint64_t p_offset = 0, p_filesz = 0;
            if (!read_le32(elf, len, base + 0u, &p_type) ||
                !read_le64(elf, len, base + 8u, &p_offset) ||
                !read_le64(elf, len, base + 32u, &p_filesz)) {
                continue;
            }
            if (p_type == 4u && p_filesz > 0u && p_offset <= len && p_filesz <= len - p_offset) { // PT_NOTE
                note_ranges.emplace_back(p_offset, p_filesz);
            }
        }
    }
    if (note_ranges.empty() && e_shnum > 0u && e_shentsize >= 64u && e_shoff <= len &&
        static_cast<uint64_t>(e_shnum) * e_shentsize <= len - e_shoff) {
        for (uint16_t i = 0; i < e_shnum; ++i) {
            const size_t base = static_cast<size_t>(e_shoff) + static_cast<size_t>(i) * e_shentsize;
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            if (!read_le32(elf, len, base + 4u, &sh_type) ||
                !read_le64(elf, len, base + 24u, &sh_off) ||
                !read_le64(elf, len, base + 32u, &sh_sz)) {
                continue;
            }
            if (sh_type == 7u && sh_sz > 0u && sh_off <= len && sh_sz <= len - sh_off) { // SHT_NOTE
                note_ranges.emplace_back(sh_off, sh_sz);
            }
        }
    }

    size_t decoded_notes = 0u;
    for (const auto& [off, sz] : note_ranges) {
        size_t pos = static_cast<size_t>(off);
        const size_t end = pos + static_cast<size_t>(sz);
        while (pos + 12u <= end) {
            uint32_t namesz = 0, descsz = 0, ntype = 0;
            if (!read_le32(elf, len, pos + 0u, &namesz) ||
                !read_le32(elf, len, pos + 4u, &descsz) ||
                !read_le32(elf, len, pos + 8u, &ntype)) {
                break;
            }
            const uint64_t name_padded = (static_cast<uint64_t>(namesz) + 3u) & ~3ULL;
            const uint64_t desc_padded = (static_cast<uint64_t>(descsz) + 3u) & ~3ULL;
            const size_t name_pos = pos + 12u;
            if (name_padded > end - name_pos) break;
            const size_t desc_pos = name_pos + static_cast<size_t>(name_padded);
            if (desc_padded > end - desc_pos) break;

            const bool is_amdgpu_owner =
                (namesz == 7u && std::memcmp(elf + name_pos, "AMDGPU\0", 7u) == 0) ||
                (namesz == 6u && std::memcmp(elf + name_pos, "AMDGPU", 6u) == 0);
            if (is_amdgpu_owner && ntype == 32u && descsz > 0u) { // NT_AMDGPU_METADATA == 32
                if (!decode_cov5_msgpack_note(elf + desc_pos, descsz, sym_vaddrs, out_kernels, err)) {
                    return false;
                }
                ++decoded_notes;
            }
            pos = desc_pos + static_cast<size_t>(desc_padded);
        }
    }
    if (decoded_notes == 0u) {
        set_err(err, "parse_amdgpu_cov5_elf: no NT_AMDGPU_METADATA note found");
        return false;
    }
    return true;
}

bool extract_gfx_elf_from_hip_object(const uint8_t* obj,
                                     size_t len,
                                     std::string_view target_substr,
                                     std::vector<uint8_t>* out_elf,
                                     std::string* err) {
    if (obj == nullptr || out_elf == nullptr || len < 64u) {
        set_err(err, "extract_gfx_elf_from_hip_object: null or truncated object");
        return false;
    }
    if (obj[0] != 0x7Fu || obj[1] != 'E' || obj[2] != 'L' || obj[3] != 'F' || obj[4] != 2u || obj[5] != 1u) {
        set_err(err, "extract_gfx_elf_from_hip_object: invalid ELF64 little-endian object");
        return false;
    }
    uint64_t e_shoff = 0;
    uint16_t e_shentsize = 0, e_shnum = 0, e_shstrndx = 0;
    if (!read_le64(obj, len, 40u, &e_shoff) ||
        !read_le16(obj, len, 58u, &e_shentsize) ||
        !read_le16(obj, len, 60u, &e_shnum) ||
        !read_le16(obj, len, 62u, &e_shstrndx)) {
        set_err(err, "extract_gfx_elf_from_hip_object: truncated ELF section header table");
        return false;
    }
    if (e_shentsize < 64u || e_shnum == 0u || e_shstrndx >= e_shnum ||
        e_shoff > len || static_cast<uint64_t>(e_shnum) * e_shentsize > len - e_shoff) {
        set_err(err, "extract_gfx_elf_from_hip_object: invalid section table bounds");
        return false;
    }
    const size_t shstr_base = static_cast<size_t>(e_shoff) + static_cast<size_t>(e_shstrndx) * e_shentsize;
    uint64_t shstr_off = 0, shstr_sz = 0;
    if (!read_le64(obj, len, shstr_base + 24u, &shstr_off) ||
        !read_le64(obj, len, shstr_base + 32u, &shstr_sz) ||
        shstr_off > len || shstr_sz > len - shstr_off) {
        set_err(err, "extract_gfx_elf_from_hip_object: invalid shstrtab");
        return false;
    }

    uint64_t fb_off = 0, fb_sz = 0;
    bool found_fb = false;
    for (uint16_t i = 0; i < e_shnum; ++i) {
        const size_t base = static_cast<size_t>(e_shoff) + static_cast<size_t>(i) * e_shentsize;
        uint32_t sh_name = 0;
        if (!read_le32(obj, len, base + 0u, &sh_name) || sh_name >= shstr_sz) continue;
        const char* nm = reinterpret_cast<const char*>(obj + shstr_off + sh_name);
        const size_t max_n = static_cast<size_t>(shstr_sz - sh_name);
        const void* nul = std::memchr(nm, '\0', max_n);
        if (!nul) continue;
        const std::string_view sv(nm, static_cast<size_t>(static_cast<const char*>(nul) - nm));
        if (sv == ".hip_fatbin") {
            if (!read_le64(obj, len, base + 24u, &fb_off) || !read_le64(obj, len, base + 32u, &fb_sz)) {
                set_err(err, "extract_gfx_elf_from_hip_object: unreadable .hip_fatbin header");
                return false;
            }
            found_fb = true;
            break;
        }
    }
    if (!found_fb || fb_off > len || fb_sz > len - fb_off || fb_sz < 32u) {
        set_err(err, "extract_gfx_elf_from_hip_object: .hip_fatbin section not found or truncated");
        return false;
    }
    const uint8_t* fb = obj + fb_off;
    constexpr char kMagic[25] = "__CLANG_OFFLOAD_BUNDLE__";
    if (std::memcmp(fb, kMagic, 24u) != 0) {
        set_err(err, "extract_gfx_elf_from_hip_object: unsupported .hip_fatbin magic (expected __CLANG_OFFLOAD_BUNDLE__)");
        return false;
    }
    uint64_t num_bundles = 0;
    if (!read_le64(fb, static_cast<size_t>(fb_sz), 24u, &num_bundles) || num_bundles > 1024u) {
        set_err(err, "extract_gfx_elf_from_hip_object: invalid bundle count");
        return false;
    }
    size_t pos = 32u;
    for (uint64_t b = 0; b < num_bundles; ++b) {
        uint64_t b_off = 0, b_sz = 0, t_len = 0;
        if (!read_le64(fb, static_cast<size_t>(fb_sz), pos + 0u, &b_off) ||
            !read_le64(fb, static_cast<size_t>(fb_sz), pos + 8u, &b_sz) ||
            !read_le64(fb, static_cast<size_t>(fb_sz), pos + 16u, &t_len)) {
            set_err(err, "extract_gfx_elf_from_hip_object: truncated bundle descriptor");
            return false;
        }
        pos += 24u;
        if (t_len > fb_sz - pos) {
            set_err(err, "extract_gfx_elf_from_hip_object: truncated bundle triple");
            return false;
        }
        const std::string_view triple(reinterpret_cast<const char*>(fb + pos), static_cast<size_t>(t_len));
        pos += static_cast<size_t>(t_len);
        if (b_sz > 0u && triple.find(target_substr) != std::string_view::npos) {
            if (b_off > fb_sz || b_sz > fb_sz - b_off) {
                set_err(err, "extract_gfx_elf_from_hip_object: bundle slice out of bounds");
                return false;
            }
            out_elf->assign(fb + b_off, fb + b_off + b_sz);
            return true;
        }
    }
    set_err(err, "extract_gfx_elf_from_hip_object: no offload bundle matching target");
    return false;
}

bool pack_cov5_kernarg(const Cov5KernelMetadata& meta,
                       const Cov5DispatchDims& dims,
                       void* const* explicit_params,
                       size_t explicit_param_count,
                       Cov5PackedKernel* out,
                       std::string* err,
                       const Cov5PackOptions& opts) {
    if (out == nullptr) {
        set_err(err, "pack_cov5_kernarg: out is null");
        return false;
    }
    if (meta.uses_dynamic_stack) {
        set_err(err, "pack_cov5_kernarg: kernel '" + meta.name + "' uses dynamic callstack (fail closed)");
        return false;
    }
    if (meta.private_segment_fixed_size > opts.max_private_segment_bytes) {
        set_err(err, "pack_cov5_kernarg: kernel '" + meta.name + "' private_segment_fixed_size exceeds threshold");
        return false;
    }
    if (dims.dynamic_lds_bytes > 0u && !opts.allow_dynamic_lds) {
        set_err(err, "pack_cov5_kernarg: kernel '" + meta.name + "' uses dynamic LDS while disallowed");
        return false;
    }
    const uint64_t total_lds = static_cast<uint64_t>(meta.group_segment_fixed_size) +
                               static_cast<uint64_t>(dims.dynamic_lds_bytes);
    if (total_lds > opts.max_group_segment_bytes) {
        set_err(err, "pack_cov5_kernarg: kernel '" + meta.name + "' group_segment_size exceeds limit");
        return false;
    }
    if (dims.dimensions < 1u || dims.dimensions > 3u ||
        dims.grid_blocks_x == 0u || dims.grid_blocks_y == 0u || dims.grid_blocks_z == 0u ||
        dims.block_size_x == 0u || dims.block_size_y == 0u || dims.block_size_z == 0u) {
        set_err(err, "pack_cov5_kernarg: invalid dispatch dimensions");
        return false;
    }
    const uint64_t gx = static_cast<uint64_t>(dims.grid_blocks_x) * static_cast<uint64_t>(dims.block_size_x);
    const uint64_t gy = static_cast<uint64_t>(dims.grid_blocks_y) * static_cast<uint64_t>(dims.block_size_y);
    const uint64_t gz = static_cast<uint64_t>(dims.grid_blocks_z) * static_cast<uint64_t>(dims.block_size_z);
    if (gx > std::numeric_limits<uint32_t>::max() ||
        gy > std::numeric_limits<uint32_t>::max() ||
        gz > std::numeric_limits<uint32_t>::max()) {
        set_err(err, "pack_cov5_kernarg: grid_size * workgroup_size overflows uint32_t");
        return false;
    }
    if (explicit_param_count != meta.explicit_args.size()) {
        set_err(err, "pack_cov5_kernarg: explicit parameter count mismatch for '" + meta.name + "' (got " +
                         std::to_string(explicit_param_count) + ", expected " +
                         std::to_string(meta.explicit_args.size()) + ")");
        return false;
    }

    std::vector<uint8_t> buf(meta.kernarg_segment_size, 0u);
    for (size_t i = 0; i < meta.explicit_args.size(); ++i) {
        const auto& arg = meta.explicit_args[i];
        if (arg.kind != Cov5ValueKind::ByValue && arg.kind != Cov5ValueKind::GlobalBuffer) {
            set_err(err, "pack_cov5_kernarg: unsupported explicit value_kind '" + arg.raw_kind + "' in '" + meta.name + "'");
            return false;
        }
        if (explicit_params == nullptr || explicit_params[i] == nullptr) {
            set_err(err, "pack_cov5_kernarg: null explicit param pointer at index " + std::to_string(i));
            return false;
        }
        if (arg.offset > buf.size() || arg.size > buf.size() - arg.offset) {
            set_err(err, "pack_cov5_kernarg: explicit arg exceeds kernarg_segment_size");
            return false;
        }
        if (arg.size > 0u) {
            std::memcpy(buf.data() + arg.offset, explicit_params[i], arg.size);
        }
    }

    for (const auto& h : meta.hidden_args) {
        if (h.offset > buf.size() || h.size > buf.size() - h.offset) {
            set_err(err, "pack_cov5_kernarg: hidden arg exceeds kernarg_segment_size");
            return false;
        }
        if (h.kind == Cov5ValueKind::HiddenNone) {
            continue;
        }
        const uint32_t expected_sz = expected_cov5_hidden_arg_size(h.kind);
        if (expected_sz == 0u || h.size != expected_sz) {
            set_err(err, "pack_cov5_kernarg: unsupported or mismatched COV5 hidden arg '" + h.raw_kind +
                             "' (size=" + std::to_string(h.size) + ", expected=" + std::to_string(expected_sz) + ")");
            return false;
        }
        uint8_t* dst = buf.data() + h.offset;
        switch (h.kind) {
            case Cov5ValueKind::HiddenBlockCountX: {
                const uint32_t v = dims.grid_blocks_x;
                std::memcpy(dst, &v, 4u);
                break;
            }
            case Cov5ValueKind::HiddenBlockCountY: {
                const uint32_t v = dims.grid_blocks_y;
                std::memcpy(dst, &v, 4u);
                break;
            }
            case Cov5ValueKind::HiddenBlockCountZ: {
                const uint32_t v = dims.grid_blocks_z;
                std::memcpy(dst, &v, 4u);
                break;
            }
            case Cov5ValueKind::HiddenGroupSizeX: {
                const uint16_t v = dims.block_size_x;
                std::memcpy(dst, &v, 2u);
                break;
            }
            case Cov5ValueKind::HiddenGroupSizeY: {
                const uint16_t v = dims.block_size_y;
                std::memcpy(dst, &v, 2u);
                break;
            }
            case Cov5ValueKind::HiddenGroupSizeZ: {
                const uint16_t v = dims.block_size_z;
                std::memcpy(dst, &v, 2u);
                break;
            }
            case Cov5ValueKind::HiddenRemainderX:
            case Cov5ValueKind::HiddenRemainderY:
            case Cov5ValueKind::HiddenRemainderZ: {
                const uint16_t zero = 0u; // Uniform HIP grids always have grid_size % workgroup_size == 0.
                std::memcpy(dst, &zero, 2u);
                break;
            }
            case Cov5ValueKind::HiddenGlobalOffsetX: {
                const uint64_t v = dims.global_offset_x;
                std::memcpy(dst, &v, 8u);
                break;
            }
            case Cov5ValueKind::HiddenGlobalOffsetY: {
                const uint64_t v = dims.global_offset_y;
                std::memcpy(dst, &v, 8u);
                break;
            }
            case Cov5ValueKind::HiddenGlobalOffsetZ: {
                const uint64_t v = dims.global_offset_z;
                std::memcpy(dst, &v, 8u);
                break;
            }
            case Cov5ValueKind::HiddenGridDims: {
                const uint16_t v = dims.dimensions;
                std::memcpy(dst, &v, 2u);
                break;
            }
            case Cov5ValueKind::HiddenDynamicLdsSize: {
                const uint32_t v = dims.dynamic_lds_bytes;
                std::memcpy(dst, &v, 4u);
                break;
            }
            case Cov5ValueKind::HiddenPrivateBase: {
                if (!opts.has_private_base) {
                    set_err(err, "pack_cov5_kernarg: hidden_private_base required but not provided (fail closed)");
                    return false;
                }
                std::memcpy(dst, &opts.private_base, 4u);
                break;
            }
            case Cov5ValueKind::HiddenSharedBase: {
                if (!opts.has_shared_base) {
                    set_err(err, "pack_cov5_kernarg: hidden_shared_base required but not provided (fail closed)");
                    return false;
                }
                std::memcpy(dst, &opts.shared_base, 4u);
                break;
            }
            case Cov5ValueKind::HiddenQueuePtr: {
                if (!opts.has_queue_ptr) {
                    set_err(err, "pack_cov5_kernarg: hidden_queue_ptr required but not provided (fail closed)");
                    return false;
                }
                std::memcpy(dst, &opts.queue_ptr, 8u);
                break;
            }
            case Cov5ValueKind::HiddenHostcallBuffer:
            case Cov5ValueKind::HiddenPrintfBuffer:
            case Cov5ValueKind::HiddenMultigridSyncArg:
            case Cov5ValueKind::HiddenHeapV1:
            case Cov5ValueKind::HiddenDefaultQueue:
            case Cov5ValueKind::HiddenCompletionAction:
            case Cov5ValueKind::Unknown:
            default:
                set_err(err, "pack_cov5_kernarg: unsupported hidden arg '" + h.raw_kind + "' in '" + meta.name + "' (fail closed)");
                return false;
        }
    }

    out->kernarg_bytes = std::move(buf);
    out->total_group_segment_size = static_cast<uint32_t>(total_lds);
    out->private_segment_size = meta.private_segment_fixed_size;
    out->grid_size_x = static_cast<uint32_t>(gx);
    out->grid_size_y = static_cast<uint32_t>(gy);
    out->grid_size_z = static_cast<uint32_t>(gz);
    return true;
}

// ============================================================================
// Patch-H ExportedGraphPlan -> DependencyDag Bridge
// ============================================================================
bool build_dag_from_exported_plan(const hf::any_order::ExportedGraphPlan& exported,
                                  DependencyDag* out_dag,
                                  std::string* err) {
    if (out_dag == nullptr) {
        set_err(err, "build_dag_from_exported_plan: out_dag is null");
        return false;
    }
    if (!exported.valid || exported.nodes.empty()) {
        set_err(err, exported.fallback_reason.empty()
                         ? "build_dag_from_exported_plan: ExportedGraphPlan is invalid or empty"
                         : exported.fallback_reason);
        return false;
    }
    if (exported.has_non_kernel_commands) {
        set_err(err, "build_dag_from_exported_plan: graph contains non-kernel commands (memcpy/memset); fail closed");
        return false;
    }
    if (!exported.all_kernargs_packed) {
        set_err(err, "build_dag_from_exported_plan: not all kernels had COV5 kernargs packed; fail closed");
        return false;
    }

    // Collect all regions and union any overlapping intervals into shared buffer IDs so no partial
    // region overlap can ever miss a hazard.
    std::vector<hf::any_order::Region> regions;
    for (const auto& nd : exported.nodes) {
        for (const auto& a : nd.accesses) {
            if (a.r.lo < a.r.hi) regions.push_back(a.r);
        }
    }
    std::sort(regions.begin(), regions.end(), [](const hf::any_order::Region& a, const hf::any_order::Region& b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    });
    std::vector<hf::any_order::Region> merged;
    for (const auto& r : regions) {
        if (merged.empty() || r.lo >= merged.back().hi) {
            merged.push_back(r);
        } else {
            merged.back().hi = std::max(merged.back().hi, r.hi);
        }
    }
    const auto region_to_id = [&](const hf::any_order::Region& r) -> uint64_t {
        auto it = std::upper_bound(merged.begin(), merged.end(), r.lo,
                                   [](uintptr_t x, const hf::any_order::Region& m) { return x < m.lo; });
        if (it == merged.begin()) return 0u;
        --it;
        return static_cast<uint64_t>(std::distance(merged.begin(), it)) + 1u;
    };

    DependencyDag dag{};
    dag.nodes.reserve(exported.nodes.size());
    for (size_t i = 0; i < exported.nodes.size(); ++i) {
        const auto& en = exported.nodes[i];
        if (en.kind != hf::any_order::ExportedGraphNode::Kind::Kernel) {
            set_err(err, "build_dag_from_exported_plan: non-kernel node at index " + std::to_string(i));
            return false;
        }
        if (!en.kernarg_packed || en.kernel_object == 0u) {
            set_err(err, "build_dag_from_exported_plan: unpacked kernel or zero kernel_object at index " +
                             std::to_string(i) + (en.pack_error.empty() ? "" : (": " + en.pack_error)));
            return false;
        }
        if (en.block_x == 0u || en.block_y == 0u || en.block_z == 0u ||
            en.block_x > 65535u || en.block_y > 65535u || en.block_z > 65535u ||
            en.grid_x == 0u || en.grid_y == 0u || en.grid_z == 0u) {
            set_err(err, "build_dag_from_exported_plan: invalid grid/block dims at index " + std::to_string(i));
            return false;
        }
        const uint64_t gx = static_cast<uint64_t>(en.grid_x) * static_cast<uint64_t>(en.block_x);
        const uint64_t gy = static_cast<uint64_t>(en.grid_y) * static_cast<uint64_t>(en.block_y);
        const uint64_t gz = static_cast<uint64_t>(en.grid_z) * static_cast<uint64_t>(en.block_z);
        if (gx > std::numeric_limits<uint32_t>::max() ||
            gy > std::numeric_limits<uint32_t>::max() ||
            gz > std::numeric_limits<uint32_t>::max()) {
            set_err(err, "build_dag_from_exported_plan: grid_size overflow at index " + std::to_string(i));
            return false;
        }

        AqlNodeSpec nd{};
        nd.node_id = static_cast<uint32_t>(i);
        nd.kernel_object = en.kernel_object;
        nd.dimensions = 3u;
        nd.workgroup_size_x = static_cast<uint16_t>(en.block_x);
        nd.workgroup_size_y = static_cast<uint16_t>(en.block_y);
        nd.workgroup_size_z = static_cast<uint16_t>(en.block_z);
        nd.grid_size_x = static_cast<uint32_t>(gx);
        nd.grid_size_y = static_cast<uint32_t>(gy);
        nd.grid_size_z = static_cast<uint32_t>(gz);
        nd.private_segment_size = en.private_segment_size;
        nd.group_segment_size = en.group_segment_size;
        nd.kernarg_size = en.kernarg_size;
        nd.initial_kernarg = en.packed_kernarg;
        nd.serialize = (!en.known_accesses || en.uses_globals);
        if (en.queue_hint == hf::any_order::QueueAffinity::MtpTail) {
            nd.queue_hint = 2u; // preserved even when serialize=true so coarse_tail_mode fails closed
        } else if (!nd.serialize && en.queue_hint == hf::any_order::QueueAffinity::RoutedMoE) {
            nd.queue_hint = 1u;
        } else {
            nd.queue_hint = 0u;
        }
        nd.done_bank = (en.bank_arg_index >= 0) ? en.assigned_bank : -1;
        nd.done_bank_kernarg_offset = en.bank_arg_byte_offset;
        nd.soft_tail_partner = en.soft_partner_exec_idx;
        if (i + 1u == exported.nodes.size()) {
            nd.host_visible_output = true;
        }
        for (const auto& acc : en.accesses) {
            if (acc.r.lo >= acc.r.hi) continue;
            if (acc.soft && !acc.write && (en.soft_partner_exec_idx >= 0 || en.soft_lora_exec_idx >= 0)) {
                continue; // coordinated by hardware atomic arrival counters
            }
            const uint64_t bid = region_to_id(acc.r);
            if (bid != 0u) nd.buffer_accesses.push_back({bid, acc.write});
        }
        dag.nodes.push_back(std::move(nd));
    }
    dag.edges.reserve(exported.dep_edges.size());
    for (const auto& [u, v] : exported.dep_edges) {
        dag.edges.push_back({u, v});
    }
    *out_dag = std::move(dag);
    return true;
}

// ============================================================================
// Frontier-1: 2-Queue Fork/Join HSA AQL DAG Compiler, Auditor & Emitter
// ============================================================================
namespace {

bool is_soft_partner_pair(const DependencyDag& dag, uint32_t u, uint32_t v) noexcept {
    return dag.nodes[u].soft_tail_partner == static_cast<int32_t>(v) ||
           dag.nodes[v].soft_tail_partner == static_cast<int32_t>(u);
}

// Builds complete canonical dependency edge list for 2-queue scheduling & auditing:
// explicit edges + implied RAW/WAR/WAW buffer hazards (excluding Patch-J atomic partner pairs)
// + serializing walls + Patch-J post-tail consumer propagation from BOTH dual-producer partners.
bool build_dual_queue_dep_graph(const DependencyDag& dag,
                                std::vector<std::vector<uint32_t>>* adj_out,
                                std::vector<std::vector<uint32_t>>* preds_out,
                                std::vector<uint8_t>* has_raw_waw_in_out,
                                std::vector<uint8_t>* has_data_out_out,
                                std::unordered_set<uint64_t>* raw_waw_edges_out,
                                std::string* err) {
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    std::vector<std::vector<uint32_t>> adj(n), preds(n);
    std::vector<uint8_t> has_raw_waw_in(n, 0u);
    std::vector<uint8_t> has_data_out(n, 0u);
    std::unordered_set<uint64_t> seen;
    std::unordered_set<uint64_t> raw_waw_edges;
    seen.reserve(dag.edges.size() * 4u + n * 2u + 1u);

    const auto add_dep = [&](uint32_t u, uint32_t v, bool is_data) -> bool {
        if (u >= n || v >= n) {
            set_err(err, "dual_queue: edge endpoint out of range");
            return false;
        }
        if (u == v) {
            set_err(err, "dual_queue: self-loop on node " + std::to_string(u));
            return false;
        }
        const uint64_t key = pack_edge_key(u, v);
        if (is_data) {
            raw_waw_edges.insert(key);
            has_raw_waw_in[v] = 1u;
            has_data_out[u] = 1u;
        }
        if (seen.insert(key).second) {
            adj[u].push_back(v);
            preds[v].push_back(u);
        }
        return true;
    };

    for (const auto& e : dag.edges) {
        if (!add_dep(e.producer, e.consumer, true)) return false;
    }

    // Implied hazards in input order + serialize walls.
    std::unordered_map<uint64_t, uint32_t> last_writer;
    std::unordered_map<uint64_t, std::vector<uint32_t>> readers_since_write;
    uint32_t since_serial = 0u;
    for (uint32_t v = 0; v < n; ++v) {
        const auto& node = dag.nodes[v];
        if (node.serialize) {
            const uint32_t start = since_serial > 0u ? since_serial - 1u : 0u;
            for (uint32_t u = start; u < v; ++u) {
                if (!add_dep(u, v, true)) return false;
            }
            since_serial = v + 1u;
        } else if (since_serial > 0u) {
            if (!add_dep(since_serial - 1u, v, true)) return false;
        }
        for (const auto& a : node.buffer_accesses) {
            if (auto wit = last_writer.find(a.buffer_id); wit != last_writer.end() && wit->second != v) {
                if (!is_soft_partner_pair(dag, wit->second, v)) {
                    if (!add_dep(wit->second, v, true)) return false;
                }
            }
            if (a.is_write) {
                for (uint32_t r : readers_since_write[a.buffer_id]) {
                    if (r != v && !is_soft_partner_pair(dag, r, v)) {
                        if (!add_dep(r, v, false)) return false; // WAR needs ordering, not data fence
                    }
                }
            }
        }
        for (const auto& a : node.buffer_accesses) {
            if (a.is_write) {
                last_writer[a.buffer_id] = v;
                readers_since_write[a.buffer_id].clear();
            }
        }
        for (const auto& a : node.buffer_accesses) {
            if (!a.is_write) readers_since_write[a.buffer_id].push_back(v);
        }
    }

    // Patch-J atomic dual-producer propagation: if (a, b) are soft_tail_partner peers and consumer c
    // depends on b (e.g. next block reading WideResTail outputs), c MUST wait on BOTH a and b!
    std::vector<std::pair<uint32_t, uint32_t>> extra_tail_edges;
    for (uint32_t u = 0; u < n; ++u) {
        const int32_t p = dag.nodes[u].soft_tail_partner;
        if (p < 0) continue;
        if (static_cast<uint32_t>(p) >= n || static_cast<uint32_t>(p) == u) {
            set_err(err, "dual_queue: invalid soft_tail_partner on node " + std::to_string(u));
            return false;
        }
        const uint32_t pu = static_cast<uint32_t>(p);
        for (uint32_t c : adj[u]) {
            if (c != pu) extra_tail_edges.emplace_back(pu, c);
        }
    }
    for (const auto& [u, v] : extra_tail_edges) {
        if (!add_dep(u, v, true)) return false;
    }

    *adj_out = std::move(adj);
    *preds_out = std::move(preds);
    *has_raw_waw_in_out = std::move(has_raw_waw_in);
    *has_data_out_out = std::move(has_data_out);
    *raw_waw_edges_out = std::move(raw_waw_edges);
    return true;
}

void upgrade_packet_release(AqlPacketTemplate& pkt, AqlFenceScope min_rel) noexcept {
    const AqlFenceScope cur = header_release(pkt.header);
    if (fence_rank(min_rel) <= fence_rank(cur)) return;
    pkt.header = make_aql_header(header_type(pkt.header), header_barrier(pkt.header),
                                 header_acquire(pkt.header), min_rel);
}

void upgrade_packet_acquire(AqlPacketTemplate& pkt, AqlFenceScope min_acq) noexcept {
    const AqlFenceScope cur = header_acquire(pkt.header);
    if (fence_rank(min_acq) <= fence_rank(cur)) return;
    pkt.header = make_aql_header(header_type(pkt.header), header_barrier(pkt.header),
                                 min_acq, header_release(pkt.header));
}

} // namespace

bool AqlDualQueuePlan::init_slab_defaults(void* slab_base,
                                          size_t slab_bytes,
                                          const DependencyDag& dag,
                                          std::string* err) const {
    if (slab_base == nullptr || slab_bytes < slab.total_bytes) {
        set_err(err, "dual_plan init_slab_defaults: slab buffer null or too small");
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(slab_base) % kKernargAlignment) != 0u) {
        set_err(err, "dual_plan init_slab_defaults: slab buffer not 64-byte aligned");
        return false;
    }
    if (slab.entries.size() != dag.nodes.size() || remapped_done_bank.size() != dag.nodes.size()) {
        set_err(err, "dual_plan init_slab_defaults: plan/dag size mismatch");
        return false;
    }
    auto* bytes = static_cast<uint8_t*>(slab_base);
    std::memset(bytes, 0, slab.total_bytes);
    for (size_t i = 0; i < slab.entries.size(); ++i) {
        const auto& e = slab.entries[i];
        const auto& node = dag.nodes[e.node_index];
        if (e.size > e.stride || node.initial_kernarg.size() > e.size ||
            static_cast<uint64_t>(e.offset) + static_cast<uint64_t>(e.size) > slab_bytes) {
            set_err(err, "dual_plan init_slab_defaults: slab entry bounds invalid");
            return false;
        }
        if (!node.initial_kernarg.empty()) {
            std::memcpy(bytes + e.offset, node.initial_kernarg.data(), node.initial_kernarg.size());
        }
        const int32_t bank = remapped_done_bank[e.node_index];
        if (bank >= 0 && node.done_bank_kernarg_offset != std::numeric_limits<uint32_t>::max()) {
            if (node.done_bank_kernarg_offset > e.size || e.size - node.done_bank_kernarg_offset < sizeof(int32_t)) {
                set_err(err, "dual_plan init_slab_defaults: done_bank_kernarg_offset out of bounds");
                return false;
            }
            std::memcpy(bytes + e.offset + node.done_bank_kernarg_offset, &bank, sizeof(int32_t));
        }
    }
    return true;
}

bool AqlDualQueuePlan::bind_kernarg_slab(uint64_t gpu_slab_base_addr, std::string* err) {
    if (gpu_slab_base_addr == 0u || (gpu_slab_base_addr % kKernargAlignment) != 0u) {
        set_err(err, "dual_plan bind_kernarg_slab: gpu_slab_base_addr null or not 64-byte aligned");
        return false;
    }
    const auto bind_vec = [&](std::vector<AqlPacketTemplate>& pkts,
                              const std::vector<AqlDualQueuePacketMeta>& metas) -> bool {
        if (pkts.size() != metas.size()) {
            set_err(err, "dual_plan bind_kernarg_slab: packet/meta size mismatch");
            return false;
        }
        for (size_t i = 0; i < pkts.size(); ++i) {
            if (metas[i].is_barrier_and) continue;
            const uint32_t si = metas[i].exec_slab_index;
            if (si >= slab.entries.size()) {
                set_err(err, "dual_plan bind_kernarg_slab: exec_slab_index out of range");
                return false;
            }
            pkts[i].kernarg_address = gpu_slab_base_addr + static_cast<uint64_t>(slab.entries[si].offset);
        }
        return true;
    };
    return bind_vec(q0_packets, q0_meta) && bind_vec(q1_packets, q1_meta);
}

bool AqlDualQueuePlan::bind_signals(const uint64_t* sync_signal_handles,
                                    size_t sync_signal_count,
                                    uint64_t master_completion_handle,
                                    std::string* err) {
    if (sync_signal_count < total_sync_signals) {
        set_err(err, "dual_plan bind_signals: insufficient sync_signal_handles");
        return false;
    }
    if (total_sync_signals > 0u && sync_signal_handles == nullptr) {
        set_err(err, "dual_plan bind_signals: sync_signal_handles is null");
        return false;
    }
    const auto resolve_sig = [&](int32_t id, uint64_t* out_h) -> bool {
        if (id == -1) { *out_h = 0u; return true; }
        if (id == kMasterCompletionSignalId) { *out_h = master_completion_handle; return true; }
        if (id < 0 || static_cast<size_t>(id) >= total_sync_signals) {
            set_err(err, "dual_plan bind_signals: invalid symbolic signal id");
            return false;
        }
        *out_h = sync_signal_handles[static_cast<size_t>(id)];
        return true;
    };
    const auto bind_vec = [&](std::vector<AqlPacketTemplate>& pkts,
                              const std::vector<AqlDualQueuePacketMeta>& metas) -> bool {
        if (pkts.size() != metas.size()) {
            set_err(err, "dual_plan bind_signals: packet/meta size mismatch");
            return false;
        }
        for (size_t i = 0; i < pkts.size(); ++i) {
            const auto& m = metas[i];
            uint64_t out_h = 0u;
            if (!resolve_sig(m.signal_out_id, &out_h)) return false;
            if (m.is_barrier_and) {
                AqlBarrierAndPacket bp = decode_barrier_and_packet(pkts[i]);
                for (int s = 0; s < 5; ++s) {
                    if (!resolve_sig(m.dep_signal_ids[s], &bp.dep_signal[s])) return false;
                }
                bp.completion_signal = out_h;
                pkts[i] = encode_barrier_and_packet(bp);
            } else {
                pkts[i].completion_signal = out_h;
            }
        }
        return true;
    };
    return bind_vec(q0_packets, q0_meta) && bind_vec(q1_packets, q1_meta);
}

bool AqlDualQueuePlan::patch_dynamic_arg_by_node(void* slab_base,
                                                 size_t slab_bytes,
                                                 uint32_t node_index,
                                                 KernargSlotTag tag,
                                                 const void* data,
                                                 uint32_t byte_size,
                                                 uint32_t user_id,
                                                 std::string* err) const {
    if (slab_base == nullptr || data == nullptr) {
        set_err(err, "dual_plan patch_dynamic_arg_by_node: null pointer");
        return false;
    }
    if (slab_bytes < slab.total_bytes || node_index >= slab.node_to_exec_index.size()) {
        set_err(err, "dual_plan patch_dynamic_arg_by_node: invalid slab or node_index");
        return false;
    }
    const uint32_t exec_idx = slab.node_to_exec_index[node_index];
    const auto& entry = slab.entries[exec_idx];
    for (const auto& slot : slab.slots_by_exec_index[exec_idx]) {
        if (slot.tag != tag) continue;
        if (tag == KernargSlotTag::Custom && slot.user_id != user_id) continue;
        if (slot.size != byte_size) {
            set_err(err, "dual_plan patch_dynamic_arg_by_node: byte_size mismatch");
            return false;
        }
        const uint64_t dst_off = static_cast<uint64_t>(entry.offset) + static_cast<uint64_t>(slot.offset);
        if (dst_off > slab_bytes || static_cast<uint64_t>(byte_size) > (slab_bytes - dst_off)) {
            set_err(err, "dual_plan patch_dynamic_arg_by_node: write out of slab bounds");
            return false;
        }
        std::memcpy(static_cast<uint8_t*>(slab_base) + dst_off, data, byte_size);
        return true;
    }
    set_err(err, "dual_plan patch_dynamic_arg_by_node: matching slot not found");
    return false;
}

bool compile_dual_queue_aql_template(const DependencyDag& dag,
                                     AqlDualQueuePlan* out_plan,
                                     std::string* err,
                                     const AqlDualQueueCompileOptions& options) {
    if (out_plan == nullptr) {
        set_err(err, "compile_dual_queue_aql_template: out_plan is null");
        return false;
    }
    if (dag.nodes.empty()) {
        set_err(err, "compile_dual_queue_aql_template: DAG has no nodes");
        return false;
    }
    if (dag.nodes.size() > std::numeric_limits<uint32_t>::max() - 16u) {
        set_err(err, "compile_dual_queue_aql_template: node count too large");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    for (uint32_t i = 0; i < n; ++i) {
        if (!validate_node_spec(dag.nodes[i], i, err)) return false;
    }

    std::vector<std::vector<uint32_t>> adj, preds;
    std::vector<uint8_t> has_raw_waw_in, has_data_out;
    std::unordered_set<uint64_t> raw_waw_edges;
    if (!build_dual_queue_dep_graph(dag, &adj, &preds, &has_raw_waw_in, &has_data_out, &raw_waw_edges, err)) {
        return false;
    }

    // Kahn topological sort + longest-path depth for deadlock-free global topo_rank.
    std::vector<uint32_t> indeg(n, 0u);
    for (uint32_t v = 0; v < n; ++v) indeg[v] = static_cast<uint32_t>(preds[v].size());
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t i = 0; i < n; ++i) {
        if (indeg[i] == 0u) ready.push(i);
    }
    std::vector<uint32_t> topo_order;
    std::vector<uint32_t> depth(n, 0u);
    topo_order.reserve(n);
    while (!ready.empty()) {
        const uint32_t u = ready.top();
        ready.pop();
        topo_order.push_back(u);
        for (uint32_t v : adj[u]) {
            depth[v] = std::max(depth[v], depth[u] + 1u);
            if (--indeg[v] == 0u) ready.push(v);
        }
    }
    if (topo_order.size() != n) {
        set_err(err, "compile_dual_queue_aql_template: cycle detected in dependency DAG");
        return false;
    }
    std::sort(topo_order.begin(), topo_order.end(), [&](uint32_t a, uint32_t b) {
        return depth[a] != depth[b] ? depth[a] < depth[b] : a < b;
    });

    // Queue assignment (serializing nodes ALWAYS run on Queue 0; coarse_tail_mode keeps all trunk/RoutedMoE
    // nodes on Q0 and offloads ONLY queue_hint==2 MtpTail nodes to Q1 with strictly 1 fork + 1 join).
    std::vector<uint8_t> q_of(n, 0u);
    uint32_t demoted_count = 0u;
    uint32_t q1_assigned = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const auto& nd = dag.nodes[i];
        const bool want_q1 = options.coarse_tail_mode ? (nd.queue_hint == 2u) : (nd.queue_hint == 1u);
        if (want_q1 && nd.serialize && options.coarse_tail_mode) {
            set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode MtpTail node " +
                             std::to_string(i) + " is serialized/unknown (fail closed)");
            return false;
        }
        if (want_q1 && !nd.serialize) {
            // Check bank remapping safety upfront if node uses g_exl3_splitk_done.
            if (nd.done_bank >= 0 && (nd.done_bank < kDualQueueAuxBankMin || nd.done_bank > kDualQueueAuxBankMax)) {
                const bool can_remap = options.allow_bank_remap &&
                                       nd.done_bank_kernarg_offset != std::numeric_limits<uint32_t>::max() &&
                                       nd.done_bank_kernarg_offset <= nd.kernarg_size &&
                                       (nd.kernarg_size - nd.done_bank_kernarg_offset) >= sizeof(int32_t);
                if (!can_remap) {
                    if (options.fail_closed_on_unremappable_bank) {
                        set_err(err, "compile_dual_queue_aql_template: Queue-1 node " + std::to_string(i) +
                                         " uses done_bank=" + std::to_string(nd.done_bank) +
                                         " outside [4..7] without kernarg patch offset (fail closed)");
                        return false;
                    }
                    q_of[i] = 0u;
                    ++demoted_count;
                    continue;
                }
            }
            q_of[i] = 1u;
            ++q1_assigned;
        } else {
            q_of[i] = 0u;
            if (want_q1 && nd.serialize) ++demoted_count;
        }
    }

    // Wave-92 T3: Coarse 1-fork / 1-join normalization.
    // Proves a unique dominating fork_anchor on Q0, forbids Q1->Q0->Q1 bounces, gates every Q1 node
    // behind fork_anchor (so root Q1 ops never race ahead of trunk serialize walls or spawn a 2nd fork),
    // and orders every post-join Q0 consumer strictly after all Q1 nodes (so a single Q1 tail BARRIER_AND
    // satisfies every Q1->Q0 join edge).
    int64_t coarse_fork_anchor = -1;
    std::vector<uint8_t> coarse_post_join_q0(n, 0u);
    std::vector<uint32_t> q1_nodes_list;
    if (options.coarse_tail_mode) {
        if (q1_assigned == 0u) {
            set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode has no MtpTail nodes for Q1");
            return false;
        }
        // Build bitset reachability over base dependency graph (in topo_order reverse).
        const size_t rwords = (static_cast<size_t>(n) + 63u) / 64u;
        std::vector<uint64_t> reach(static_cast<size_t>(n) * rwords, 0u);
        const auto can_reach_base = [&](uint32_t s, uint32_t d) -> bool {
            return (reach[static_cast<size_t>(s) * rwords + (d >> 6)] & (1ULL << (d & 63u))) != 0u;
        };
        for (size_t idx = n; idx-- > 0;) {
            const uint32_t u = topo_order[idx];
            uint64_t* ru = reach.data() + static_cast<size_t>(u) * rwords;
            for (uint32_t v : adj[u]) {
                ru[v >> 6] |= (1ULL << (v & 63u));
                const uint64_t* rv = reach.data() + static_cast<size_t>(v) * rwords;
                for (size_t w = 0; w < rwords; ++w) ru[w] |= rv[w];
            }
        }
        std::vector<uint32_t> fork_preds;
        std::vector<uint32_t> join_cons;
        for (uint32_t u = 0; u < n; ++u) {
            if (q_of[u] == 1u) {
                q1_nodes_list.push_back(u);
                continue;
            }
            bool feeds_q1 = false;
            bool consumes_q1 = false;
            for (uint32_t v : adj[u]) {
                if (q_of[v] == 1u) { feeds_q1 = true; break; }
            }
            for (uint32_t p : preds[u]) {
                if (q_of[p] == 1u) { consumes_q1 = true; break; }
            }
            if (feeds_q1) fork_preds.push_back(u);
            if (consumes_q1) {
                join_cons.push_back(u);
                coarse_post_join_q0[u] = 1u;
            }
            if (feeds_q1 && consumes_q1) {
                set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode Q1->Q0->Q1 bounce at node " +
                                 std::to_string(u));
                return false;
            }
        }
        // Also forbid any transitive Q1 -> x (Q0) -> Q1 bounce.
        for (uint32_t x = 0; x < n; ++x) {
            if (q_of[x] == 1u) continue;
            bool from_q1 = false, to_q1 = false;
            for (uint32_t v : q1_nodes_list) {
                if (can_reach_base(v, x)) from_q1 = true;
                if (can_reach_base(x, v)) to_q1 = true;
                if (from_q1 && to_q1) {
                    set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode transitive Q1->Q0->Q1 bounce at node " +
                                     std::to_string(x));
                    return false;
                }
            }
        }
        if (fork_preds.empty()) {
            set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode missing Q0->Q1 fork anchor");
            return false;
        }
        uint32_t best_anchor = fork_preds[0];
        for (uint32_t u : fork_preds) {
            if (depth[u] > depth[best_anchor] || (depth[u] == depth[best_anchor] && u > best_anchor)) {
                best_anchor = u;
            }
        }
        for (uint32_t u : fork_preds) {
            if (u != best_anchor && !can_reach_base(u, best_anchor)) {
                set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode requires a single dominating fork anchor (node " +
                                 std::to_string(u) + " does not reach " + std::to_string(best_anchor) + ")");
                return false;
            }
        }
        for (uint32_t v : q1_nodes_list) {
            if (can_reach_base(v, best_anchor)) {
                set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode Q1 node precedes fork anchor");
                return false;
            }
        }
        coarse_fork_anchor = static_cast<int64_t>(best_anchor);

        // Add ordering-only normalization edges so:
        // (1) fork_anchor precedes every Q1 node (single fork signal),
        // (2) every Q1 node precedes every post-join Q0 consumer (single join signal via q1_tail_meta).
        std::unordered_set<uint64_t> edge_set;
        edge_set.reserve(dag.edges.size() * 4u + n * 4u + 1u);
        for (uint32_t u = 0; u < n; ++u) {
            for (uint32_t v : adj[u]) edge_set.insert(pack_edge_key(u, v));
        }
        const auto add_order_edge = [&](uint32_t u, uint32_t v) {
            if (u == v) return;
            if (edge_set.insert(pack_edge_key(u, v)).second) {
                adj[u].push_back(v);
                preds[v].push_back(u);
            }
        };
        for (uint32_t v : q1_nodes_list) {
            if (!can_reach_base(best_anchor, v)) {
                add_order_edge(best_anchor, v);
            }
        }
        for (uint32_t w : join_cons) {
            for (uint32_t v : q1_nodes_list) {
                if (!can_reach_base(v, w)) {
                    add_order_edge(v, w);
                }
            }
        }
        // Recompute Kahn topo_order and depth with normalization edges.
        indeg.assign(n, 0u);
        for (uint32_t v = 0; v < n; ++v) indeg[v] = static_cast<uint32_t>(preds[v].size());
        std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready2;
        for (uint32_t i = 0; i < n; ++i) {
            if (indeg[i] == 0u) ready2.push(i);
        }
        topo_order.clear();
        depth.assign(n, 0u);
        while (!ready2.empty()) {
            const uint32_t u = ready2.top();
            ready2.pop();
            topo_order.push_back(u);
            for (uint32_t v : adj[u]) {
                depth[v] = std::max(depth[v], depth[u] + 1u);
                if (--indeg[v] == 0u) ready2.push(v);
            }
        }
        if (topo_order.size() != n) {
            set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode normalization introduced a cycle");
            return false;
        }
        std::sort(topo_order.begin(), topo_order.end(), [&](uint32_t a, uint32_t b) {
            return depth[a] != depth[b] ? depth[a] < depth[b] : a < b;
        });
    }

    // Build shared 64-byte aligned kernarg slab layout in global topo_order.
    AqlDualQueuePlan plan{};
    plan.mode = AqlReplayMode::Tier3DualQueue;
    plan.options = options;
    plan.node_queue = q_of;
    plan.remapped_done_bank.assign(n, -1);
    plan.slab.entries.resize(n);
    plan.slab.slots_by_exec_index.resize(n);
    plan.slab.node_to_exec_index.assign(n, 0u);

    uint64_t slab_cursor = 0u;
    for (uint32_t pos = 0; pos < n; ++pos) {
        const uint32_t u = topo_order[pos];
        const auto& nd = dag.nodes[u];
        plan.slab.node_to_exec_index[u] = pos;
        uint64_t aligned_sz = 0u;
        if (!checked_align_up_u64(static_cast<uint64_t>(nd.kernarg_size), kKernargAlignment, &aligned_sz) ||
            aligned_sz > std::numeric_limits<uint32_t>::max()) {
            set_err(err, "compile_dual_queue_aql_template: kernarg stride overflow");
            return false;
        }
        const uint64_t stride64 = std::max<uint64_t>(kKernargAlignment, aligned_sz);
        if (slab_cursor > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - stride64) {
            set_err(err, "compile_dual_queue_aql_template: kernarg slab size overflow");
            return false;
        }
        plan.slab.entries[pos] = KernargSlabEntry{
            u, static_cast<uint32_t>(slab_cursor), nd.kernarg_size, static_cast<uint32_t>(stride64)};
        plan.slab.slots_by_exec_index[pos] = nd.patch_slots;
        slab_cursor += stride64;
    }
    plan.slab.total_bytes = static_cast<uint32_t>(slab_cursor);

    // Forward global-topo emission into Queue 0 & Queue 1 with minimal fork/join sync signals.
    std::vector<AqlPacketTemplate> q_pkts[2];
    std::vector<AqlDualQueuePacketMeta> q_metas[2];
    std::vector<uint32_t> pkt_idx_of(n, 0u);
    std::vector<uint32_t> wave_of(n, 0u);
    std::vector<int32_t> signal_of_node(n, -1);
    std::vector<uint8_t> synced_from_other[2];
    synced_from_other[0].assign(n, 0u);
    synced_from_other[1].assign(n, 0u);
    std::vector<uint32_t> emitted_on_queue[2];

    uint32_t current_wave[2] = {0u, 0u};
    uint32_t bank_count_in_wave[2] = {0u, 0u};
    uint32_t kernel_count[2] = {0u, 0u};
    size_t wave_opener_pkt[2] = {0u, 0u};
    bool has_wave_opener[2] = {false, false};
    uint32_t next_sig = 0u;
    uint32_t fork_signals = 0u, join_signals = 0u, remapped_banks = 0u;
    bool q1_tail_emitted = false;
    int32_t sig_q1_done = -1;
    const uint32_t max_banks = std::clamp<uint32_t>(options.max_bank_width_per_queue, 1u, 4u);
    int64_t last_serialize_rank = -1;
    for (uint32_t r = 0; r < n; ++r) {
        if (dag.nodes[topo_order[r]].serialize) {
            last_serialize_rank = static_cast<int64_t>(r);
        }
    }

    for (uint32_t rank = 0; rank < n; ++rank) {
        const uint32_t u = topo_order[rank];
        const auto& nd = dag.nodes[u];
        const uint8_t q = q_of[u];
        const uint8_t other = 1u - q;

        // 1. Collect unsynced cross-queue predecessors on `other`.
        bool after_barrier_and = false;
        if (options.coarse_tail_mode && q == 0u && coarse_post_join_q0[u] != 0u && !q1_tail_emitted) {
            if (next_sig >= options.max_sync_signals) {
                set_err(err, "compile_dual_queue_aql_template: exceeded max_sync_signals for coarse Q1 join");
                return false;
            }
            sig_q1_done = static_cast<int32_t>(next_sig++);
            ++join_signals;
            AqlDualQueuePacketMeta q1_tail_meta{};
            q1_tail_meta.is_barrier_and = true;
            q1_tail_meta.signal_out_id = sig_q1_done;
            q_pkts[1].push_back(make_barrier_and_template(
                /*barrier=*/true, AqlFenceScope::None, AqlFenceScope::Agent, nullptr, 0u));
            q_metas[1].push_back(q1_tail_meta);
            q1_tail_emitted = true;
            for (uint32_t x : q1_nodes_list) {
                synced_from_other[0][x] = 1u;
            }
            AqlDualQueuePacketMeta bm{};
            bm.is_barrier_and = true;
            bm.signal_out_id = -1;
            bm.dep_signal_ids[0] = sig_q1_done;
            q_pkts[0].push_back(make_barrier_and_template(
                /*barrier=*/true, AqlFenceScope::None, AqlFenceScope::None, nullptr, 0u));
            q_metas[0].push_back(bm);
            after_barrier_and = true;
        }
        std::vector<uint32_t> cross_preds;
        for (uint32_t p : preds[u]) {
            if (q_of[p] == other && synced_from_other[q][p] == 0u) {
                cross_preds.push_back(p);
            }
        }
        // Reduce to wave frontier on `other`: if p2 has wave_of[p2] > wave_of[p1], p2 strictly
        // follows a barrier after p1 on `other`, so waiting on p2 guarantees p1 completed!
        std::vector<uint32_t> frontier;
        if (!cross_preds.empty()) {
            if (options.coarse_tail_mode && q == 1u && coarse_fork_anchor >= 0) {
                const uint32_t fa = static_cast<uint32_t>(coarse_fork_anchor);
                if (std::find(cross_preds.begin(), cross_preds.end(), fa) != cross_preds.end()) {
                    frontier.push_back(fa);
                }
            }
            if (frontier.empty()) {
                uint32_t max_w = 0u;
                for (uint32_t p : cross_preds) max_w = std::max(max_w, wave_of[p]);
                for (uint32_t p : cross_preds) {
                    if (wave_of[p] == max_w) {
                        if (std::find(frontier.begin(), frontier.end(), p) == frontier.end()) {
                            frontier.push_back(p);
                        }
                    }
                }
            }
        }

        // Allocate/reuse signals for frontier producers on `other` and emit BARRIER_AND on `q`.
        if (!frontier.empty()) {
            std::vector<int32_t> wait_sigs;
            wait_sigs.reserve(frontier.size());
            uint32_t covered_strict_wave = 0u;
            for (uint32_t p : frontier) {
                if (signal_of_node[p] < 0) {
                    if (next_sig >= options.max_sync_signals) {
                        set_err(err, "compile_dual_queue_aql_template: exceeded max_sync_signals (" +
                                         std::to_string(options.max_sync_signals) + ")");
                        return false;
                    }
                    const int32_t sid = static_cast<int32_t>(next_sig++);
                    signal_of_node[p] = sid;
                    q_metas[other][pkt_idx_of[p]].signal_out_id = sid;
                    upgrade_packet_release(q_pkts[other][pkt_idx_of[p]], AqlFenceScope::Agent);
                    if (q == 1u) ++fork_signals;
                    else ++join_signals;
                }
                wait_sigs.push_back(signal_of_node[p]);
                synced_from_other[q][p] = 1u;
                covered_strict_wave = std::max(covered_strict_wave, wave_of[p]);
            }
            for (uint32_t x : emitted_on_queue[other]) {
                if (wave_of[x] < covered_strict_wave) synced_from_other[q][x] = 1u;
            }
            // Emit BARRIER_AND chunks (up to 5 dep_signals per HSA barrier_and packet).
            for (size_t off = 0; off < wait_sigs.size(); off += 5u) {
                AqlDualQueuePacketMeta bm{};
                bm.is_barrier_and = true;
                bm.signal_out_id = -1;
                for (size_t s = 0; s < 5u && (off + s) < wait_sigs.size(); ++s) {
                    bm.dep_signal_ids[s] = wait_sigs[off + s];
                }
                const AqlPacketTemplate bp = make_barrier_and_template(
                    /*barrier=*/true, AqlFenceScope::None, AqlFenceScope::None, nullptr, 0u);
                q_pkts[q].push_back(bp);
                q_metas[q].push_back(bm);
            }
            after_barrier_and = true;
        }

        // 2. Check intra-queue dependencies & release fences.
        bool need_intra_barrier = false;
        for (uint32_t p : preds[u]) {
            if (raw_waw_edges.count(pack_edge_key(p, u)) != 0u) {
                const uint32_t p_rank = plan.slab.node_to_exec_index[p];
                const bool can_elide_intra_rel =
                    options.elide_gfx11_intra_agent_release &&
                    q_of[p] == q &&
                    static_cast<int64_t>(p_rank) > last_serialize_rank &&
                    !dag.nodes[p].serialize &&
                    !dag.nodes[p].host_visible_output;
                if (!can_elide_intra_rel) {
                    upgrade_packet_release(q_pkts[q_of[p]][pkt_idx_of[p]], AqlFenceScope::Agent);
                }
            }
            if (q_of[p] == q && wave_of[p] == current_wave[q]) {
                need_intra_barrier = true;
            }
        }
        if (nd.done_bank >= 0 && bank_count_in_wave[q] >= max_banks) {
            need_intra_barrier = true;
        }

        // 3. Open new wave or stay in current wave on queue `q`.
        // Note: immediately after a BARRIER_AND packet, the next KernelDispatch MUST set BARRIER=1
        // per HSA spec §2.9.10 so it strictly waits for the BARRIER_AND packet to finish!
        bool pkt_barrier = false;
        if (after_barrier_and) {
            pkt_barrier = true;
            if (kernel_count[q] > 0u) ++current_wave[q];
            bank_count_in_wave[q] = 0u;
            wave_opener_pkt[q] = q_pkts[q].size();
            has_wave_opener[q] = true;
        } else if (kernel_count[q] > 0u && need_intra_barrier) {
            pkt_barrier = true;
            ++current_wave[q];
            bank_count_in_wave[q] = 0u;
            wave_opener_pkt[q] = q_pkts[q].size();
            has_wave_opener[q] = true;
        } else if (kernel_count[q] == 0u) {
            pkt_barrier = false;
            current_wave[q] = 0u;
            bank_count_in_wave[q] = 0u;
            wave_opener_pkt[q] = q_pkts[q].size();
            has_wave_opener[q] = true;
        }

        // 4. Disjoint counter bank assignment (Q0 -> {0..3}, Q1 -> {4..7}).
        if (nd.done_bank >= 0) {
            const int32_t base_bank = (q == 0u) ? kDualQueueMainBankMin : kDualQueueAuxBankMin;
            const int32_t assigned = base_bank + static_cast<int32_t>(bank_count_in_wave[q]++);
            if (assigned != nd.done_bank) {
                const bool can_remap = options.allow_bank_remap &&
                                       nd.done_bank_kernarg_offset != std::numeric_limits<uint32_t>::max() &&
                                       nd.done_bank_kernarg_offset <= nd.kernarg_size &&
                                       (nd.kernarg_size - nd.done_bank_kernarg_offset) >= sizeof(int32_t);
                if (!can_remap) {
                    set_err(err, "compile_dual_queue_aql_template: cannot remap done_bank for node " +
                                     std::to_string(u) + " from " + std::to_string(nd.done_bank) +
                                     " to " + std::to_string(assigned));
                    return false;
                }
                ++remapped_banks;
            }
            plan.remapped_done_bank[u] = assigned;
        }

        // 5. Acquire & Release fences.
        const bool is_first_kernel_on_q = (kernel_count[q] == 0u);
        const bool is_root_node = preds[u].empty();
        const bool root_needs_sys =
            is_root_node && (!options.dedup_post_barrier_system_acquire || !options.one_acquire_per_wave);
        AqlFenceScope acq = AqlFenceScope::None;
        if (is_first_kernel_on_q || root_needs_sys || nd.requires_system_acquire || nd.reads_host_updated_inputs) {
            acq = AqlFenceScope::System;
        } else if (has_raw_waw_in[u] != 0u || after_barrier_and) {
            acq = AqlFenceScope::Agent;
        }

        if (options.one_acquire_per_wave && !pkt_barrier && acq == AqlFenceScope::Agent &&
            has_wave_opener[q] && wave_opener_pkt[q] < q_pkts[q].size() &&
            header_barrier(q_pkts[q][wave_opener_pkt[q]].header)) {
            upgrade_packet_acquire(q_pkts[q][wave_opener_pkt[q]], AqlFenceScope::Agent);
            acq = AqlFenceScope::None;
        }

        const bool writes_any = std::any_of(nd.buffer_accesses.begin(), nd.buffer_accesses.end(),
                                            [](const AqlBufferAccess& a) { return a.is_write; });
        const bool can_elide_this_rel =
            options.elide_gfx11_intra_agent_release &&
            static_cast<int64_t>(rank) > last_serialize_rank &&
            !nd.serialize &&
            !nd.host_visible_output;
        AqlFenceScope rel = AqlFenceScope::None;
        if (nd.host_visible_output) {
            rel = AqlFenceScope::System;
        } else if (nd.serialize ||
                   (!can_elide_this_rel && (has_data_out[u] != 0u || writes_any || !adj[u].empty()))) {
            rel = AqlFenceScope::Agent;
        }

        AqlPacketTemplate pkt{};
        pkt.header = make_aql_header(AqlPacketType::KernelDispatch, pkt_barrier, acq, rel);
        pkt.setup = make_aql_setup(nd.dimensions);
        pkt.workgroup_size_x = nd.workgroup_size_x;
        pkt.workgroup_size_y = nd.workgroup_size_y;
        pkt.workgroup_size_z = nd.workgroup_size_z;
        pkt.reserved0 = 0u;
        pkt.grid_size_x = nd.grid_size_x;
        pkt.grid_size_y = nd.grid_size_y;
        pkt.grid_size_z = nd.grid_size_z;
        pkt.private_segment_size = nd.private_segment_size;
        pkt.group_segment_size = nd.group_segment_size;
        pkt.kernel_object = nd.kernel_object;
        pkt.kernarg_address = 0u;
        pkt.reserved2 = 0u;
        pkt.completion_signal = 0u;

        AqlDualQueuePacketMeta meta{};
        meta.is_barrier_and = false;
        meta.node_index = u;
        meta.exec_slab_index = plan.slab.node_to_exec_index[u];
        meta.signal_out_id = -1;

        pkt_idx_of[u] = static_cast<uint32_t>(q_pkts[q].size());
        wave_of[u] = current_wave[q];
        q_pkts[q].push_back(pkt);
        q_metas[q].push_back(meta);
        emitted_on_queue[q].push_back(u);
        ++kernel_count[q];
    }

    // 6. Append Q1 completion BARRIER_AND (if Q1 non-empty and not already joined) and Q0 master SYSTEM completion BARRIER_AND.
    const bool q0_already_joined_q1 = q1_tail_emitted;
    if (!q_pkts[1].empty() && !q1_tail_emitted) {
        if (next_sig >= options.max_sync_signals) {
            set_err(err, "compile_dual_queue_aql_template: exceeded max_sync_signals for Q1 completion");
            return false;
        }
        sig_q1_done = static_cast<int32_t>(next_sig++);
        ++join_signals;
        AqlDualQueuePacketMeta q1_tail_meta{};
        q1_tail_meta.is_barrier_and = true;
        q1_tail_meta.signal_out_id = sig_q1_done;
        q_pkts[1].push_back(make_barrier_and_template(
            /*barrier=*/true, AqlFenceScope::None, AqlFenceScope::Agent, nullptr, 0u));
        q_metas[1].push_back(q1_tail_meta);
        q1_tail_emitted = true;
    }

    AqlDualQueuePacketMeta q0_tail_meta{};
    q0_tail_meta.is_barrier_and = true;
    q0_tail_meta.signal_out_id = kMasterCompletionSignalId;
    if (sig_q1_done >= 0 && !q0_already_joined_q1) {
        q0_tail_meta.dep_signal_ids[0] = sig_q1_done;
    }
    q_pkts[0].push_back(make_barrier_and_template(
        /*barrier=*/true, AqlFenceScope::Agent, AqlFenceScope::System, nullptr, 0u));
    q_metas[0].push_back(q0_tail_meta);

    if (options.coarse_tail_mode) {
        if (fork_signals != 1u || join_signals != 1u || next_sig != 2u) {
            set_err(err, "compile_dual_queue_aql_template: coarse_tail_mode expected exactly 1 fork + 1 join (2 signals), got fork=" +
                             std::to_string(fork_signals) + " join=" + std::to_string(join_signals) +
                             " total=" + std::to_string(next_sig));
            return false;
        }
    }
    if (options.max_cross_queue_signals > 0u && next_sig > options.max_cross_queue_signals) {
        set_err(err, "compile_dual_queue_aql_template: exceeded max_cross_queue_signals (" +
                         std::to_string(next_sig) + " > " + std::to_string(options.max_cross_queue_signals) + ")");
        return false;
    }

    const uint32_t eff_min_ring =
        (options.min_ring_capacity > (1u << 30))
            ? 0u
            : next_pow2_u32(std::max(kMinRecommendedRingCapacity, options.min_ring_capacity));
    const uint32_t cap0 =
        compute_required_ring_capacity_with_min(static_cast<uint32_t>(q_pkts[0].size()), options.min_ring_capacity);
    const uint32_t cap1 = q_pkts[1].empty()
                              ? eff_min_ring
                              : compute_required_ring_capacity_with_min(static_cast<uint32_t>(q_pkts[1].size()),
                                                                        options.min_ring_capacity);
    if (eff_min_ring == 0u || cap0 == 0u || cap1 == 0u) {
        set_err(err, "compile_dual_queue_aql_template: ring capacity overflow");
        return false;
    }

    plan.q0_packets = std::move(q_pkts[0]);
    plan.q1_packets = std::move(q_pkts[1]);
    plan.q0_meta = std::move(q_metas[0]);
    plan.q1_meta = std::move(q_metas[1]);
    plan.total_sync_signals = next_sig;
    plan.required_ring_capacity_q0 = cap0;
    plan.required_ring_capacity_q1 = cap1;

    plan.stats.total_nodes = n;
    plan.stats.q0_kernel_count = kernel_count[0];
    plan.stats.q1_kernel_count = kernel_count[1];
    plan.stats.fork_signal_count = fork_signals;
    plan.stats.join_signal_count = join_signals;
    plan.stats.total_sync_signals = next_sig;
    plan.stats.remapped_bank_count = remapped_banks;
    plan.stats.demoted_to_q0_count = demoted_count;
    plan.stats.required_ring_capacity_q0 = cap0;
    plan.stats.required_ring_capacity_q1 = cap1;
    plan.stats.kernarg_slab_bytes = plan.slab.total_bytes;
    const auto tally_dual_pkt = [&](const AqlPacketTemplate& p) {
        switch (header_acquire(p.header)) {
            case AqlFenceScope::None:   ++plan.stats.acquire_none_count; break;
            case AqlFenceScope::Agent:  ++plan.stats.acquire_agent_count; break;
            case AqlFenceScope::System: ++plan.stats.acquire_system_count; break;
        }
        switch (header_release(p.header)) {
            case AqlFenceScope::None:   ++plan.stats.release_none_count; break;
            case AqlFenceScope::Agent:  ++plan.stats.release_agent_count; break;
            case AqlFenceScope::System: ++plan.stats.release_system_count; break;
        }
    };
    for (size_t i = 0; i < plan.q0_packets.size(); ++i) {
        if (plan.q0_meta[i].is_barrier_and) ++plan.stats.q0_barrier_and_count;
        if (header_barrier(plan.q0_packets[i].header)) ++plan.stats.q0_barrier_bit_count;
        tally_dual_pkt(plan.q0_packets[i]);
    }
    for (size_t i = 0; i < plan.q1_packets.size(); ++i) {
        if (plan.q1_meta[i].is_barrier_and) ++plan.stats.q1_barrier_and_count;
        if (header_barrier(plan.q1_packets[i].header)) ++plan.stats.q1_barrier_bit_count;
        tally_dual_pkt(plan.q1_packets[i]);
    }

    if (!validate_dual_queue_plan(dag, plan, err)) return false;

    *out_plan = std::move(plan);
    return true;
}

bool validate_dual_queue_plan(const DependencyDag& dag,
                              const AqlDualQueuePlan& plan,
                              std::string* err) {
    if (plan.mode != AqlReplayMode::Tier3DualQueue) {
        set_err(err, "validate_dual_queue_plan: mode must be Tier3DualQueue");
        return false;
    }
    if (dag.nodes.empty()) {
        set_err(err, "validate_dual_queue_plan: DAG is empty");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    if (plan.q0_packets.empty() || plan.q0_packets.size() != plan.q0_meta.size() ||
        plan.q1_packets.size() != plan.q1_meta.size() ||
        plan.node_queue.size() != n || plan.remapped_done_bank.size() != n) {
        set_err(err, "validate_dual_queue_plan: plan vector size mismatch");
        return false;
    }
    if (!plan.slab.validate(err)) return false;
    const uint32_t req_cap0 =
        compute_required_ring_capacity_with_min(static_cast<uint32_t>(plan.q0_packets.size()),
                                                plan.options.min_ring_capacity);
    if (req_cap0 == 0u || !is_pow2_u32(plan.required_ring_capacity_q0) ||
        plan.required_ring_capacity_q0 < req_cap0) {
        set_err(err, "validate_dual_queue_plan: Q0 ring capacity invalid");
        return false;
    }
    const uint32_t req_cap1 =
        plan.q1_packets.empty()
            ? ((plan.options.min_ring_capacity > (1u << 30))
                   ? 0u
                   : next_pow2_u32(std::max(kMinRecommendedRingCapacity, plan.options.min_ring_capacity)))
            : compute_required_ring_capacity_with_min(static_cast<uint32_t>(plan.q1_packets.size()),
                                                      plan.options.min_ring_capacity);
    if (req_cap1 == 0u || !is_pow2_u32(plan.required_ring_capacity_q1) ||
        plan.required_ring_capacity_q1 < req_cap1) {
        set_err(err, "validate_dual_queue_plan: Q1 ring capacity invalid");
        return false;
    }

    const size_t m0 = plan.q0_packets.size();
    const size_t m1 = plan.q1_packets.size();
    const size_t total_v = m0 + m1;
    const auto vid_of = [&](uint8_t q, size_t idx) -> size_t { return q == 0u ? idx : (m0 + idx); };
    const auto pkt_at = [&](size_t vid) -> const AqlPacketTemplate& {
        return vid < m0 ? plan.q0_packets[vid] : plan.q1_packets[vid - m0];
    };

    // 1. Audit bijection of DAG nodes, packet integrity, signal producers, and disjoint counter banks.
    std::vector<size_t> node_vid(n, total_v);
    std::vector<size_t> sig_producer(plan.total_sync_signals, total_v);
    bool found_master_signal = false;

    const auto audit_queue = [&](uint8_t q,
                                 const std::vector<AqlPacketTemplate>& pkts,
                                 const std::vector<AqlDualQueuePacketMeta>& metas) -> bool {
        uint8_t banks_in_wave_mask = 0u;
        bool seen_kernel = false;
        for (size_t i = 0; i < pkts.size(); ++i) {
            const auto& pkt = pkts[i];
            const auto& m = metas[i];
            const size_t vid = vid_of(q, i);
            if (header_barrier(pkt.header)) {
                banks_in_wave_mask = 0u;
            }
            if (m.signal_out_id == kMasterCompletionSignalId) {
                if (q != 0u || i + 1u != pkts.size() || !m.is_barrier_and || found_master_signal) {
                    set_err(err, "validate_dual_queue_plan: master completion signal misplaced");
                    return false;
                }
                found_master_signal = true;
            } else if (m.signal_out_id >= 0) {
                if (static_cast<uint32_t>(m.signal_out_id) >= plan.total_sync_signals ||
                    sig_producer[static_cast<size_t>(m.signal_out_id)] != total_v) {
                    set_err(err, "validate_dual_queue_plan: invalid or duplicate sync signal producer");
                    return false;
                }
                sig_producer[static_cast<size_t>(m.signal_out_id)] = vid;
                if (header_release(pkt.header) == AqlFenceScope::None) {
                    set_err(err, "validate_dual_queue_plan: signal producer lacks >= AGENT release fence");
                    return false;
                }
            }
            if (m.is_barrier_and) {
                const AqlBarrierAndPacket bp = decode_barrier_and_packet(pkt);
                if (header_type(bp.header) != AqlPacketType::BarrierAnd || !header_barrier(bp.header) ||
                    bp.reserved0 != 0u || bp.reserved1 != 0u || bp.reserved2 != 0u) {
                    set_err(err, "validate_dual_queue_plan: malformed BARRIER_AND packet");
                    return false;
                }
            } else {
                if (header_type(pkt.header) != AqlPacketType::KernelDispatch ||
                    pkt.reserved0 != 0u || pkt.reserved2 != 0u) {
                    set_err(err, "validate_dual_queue_plan: malformed KernelDispatch packet");
                    return false;
                }
                if (i > 0u && metas[i - 1u].is_barrier_and && !header_barrier(pkt.header)) {
                    set_err(err, "validate_dual_queue_plan: KernelDispatch after BARRIER_AND must set BARRIER=1");
                    return false;
                }
                if (m.node_index >= n || node_vid[m.node_index] != total_v) {
                    set_err(err, "validate_dual_queue_plan: duplicate or OOB node_index");
                    return false;
                }
                if (plan.node_queue[m.node_index] != q) {
                    set_err(err, "validate_dual_queue_plan: node_queue disagrees with packet placement");
                    return false;
                }
                const auto& nd = dag.nodes[m.node_index];
                if (pkt.kernel_object != nd.kernel_object) {
                    set_err(err, "validate_dual_queue_plan: kernel_object mismatch");
                    return false;
                }
                if (!seen_kernel && header_acquire(pkt.header) != AqlFenceScope::System) {
                    set_err(err, "validate_dual_queue_plan: first kernel on each queue must acquire SYSTEM");
                    return false;
                }
                seen_kernel = true;
                if ((nd.requires_system_acquire || nd.reads_host_updated_inputs) &&
                    header_acquire(pkt.header) != AqlFenceScope::System) {
                    set_err(err, "validate_dual_queue_plan: host-input kernel lacks SYSTEM acquire");
                    return false;
                }
                if (nd.host_visible_output && header_release(pkt.header) != AqlFenceScope::System) {
                    set_err(err, "validate_dual_queue_plan: host_visible_output kernel lacks SYSTEM release");
                    return false;
                }
                if (nd.done_bank >= 0) {
                    const int32_t bk = plan.remapped_done_bank[m.node_index];
                    const int32_t lo = (q == 0u) ? kDualQueueMainBankMin : kDualQueueAuxBankMin;
                    const int32_t hi = (q == 0u) ? kDualQueueMainBankMax : kDualQueueAuxBankMax;
                    if (bk < lo || bk > hi) {
                        set_err(err, "validate_dual_queue_plan: done_bank violates disjoint Q0/Q1 partitioning");
                        return false;
                    }
                    const uint8_t bit = static_cast<uint8_t>(1u << bk);
                    if ((banks_in_wave_mask & bit) != 0u) {
                        set_err(err, "validate_dual_queue_plan: concurrent same-queue kernels share done_bank");
                        return false;
                    }
                    banks_in_wave_mask |= bit;
                }
                node_vid[m.node_index] = vid;
            }
        }
        return true;
    };

    if (!audit_queue(0u, plan.q0_packets, plan.q0_meta) ||
        !audit_queue(1u, plan.q1_packets, plan.q1_meta)) {
        return false;
    }
    if (!found_master_signal) {
        set_err(err, "validate_dual_queue_plan: missing master completion BARRIER_AND on Q0");
        return false;
    }
    if (header_release(plan.q0_packets.back().header) != AqlFenceScope::System) {
        set_err(err, "validate_dual_queue_plan: master completion BARRIER_AND lacks SYSTEM release");
        return false;
    }
    for (uint32_t u = 0; u < n; ++u) {
        if (node_vid[u] == total_v) {
            set_err(err, "validate_dual_queue_plan: DAG node " + std::to_string(u) + " missing from plan");
            return false;
        }
    }

    // 2. Build combined 2-queue hardware happens-before graph H and prove acyclicity (zero deadlocks!).
    std::vector<std::vector<size_t>> h_adj(total_v);
    std::vector<uint32_t> h_indeg(total_v, 0u);
    const auto add_h_edge = [&](size_t a, size_t b) {
        h_adj[a].push_back(b);
        ++h_indeg[b];
    };
    const auto add_queue_edges = [&](uint8_t q, const std::vector<AqlPacketTemplate>& pkts) {
        // In HSA AQL in-order packet fetch, a packet with BARRIER=1 stalls dispatch of BOTH itself
        // AND every subsequent BARRIER=0 packet in the new wave until every packet in the previous
        // wave has completed. Thus every packet in wave W-1 happens-before every packet in wave W.
        size_t prev_wave_start = 0u;
        size_t curr_wave_start = 0u;
        bool has_prev_wave = false;
        for (size_t i = 0; i < pkts.size(); ++i) {
            if (i > 0u && header_barrier(pkts[i].header)) {
                prev_wave_start = curr_wave_start;
                curr_wave_start = i;
                has_prev_wave = true;
            }
            if (has_prev_wave) {
                for (size_t j = prev_wave_start; j < curr_wave_start; ++j) {
                    add_h_edge(vid_of(q, j), vid_of(q, i));
                }
            }
        }
    };
    add_queue_edges(0u, plan.q0_packets);
    add_queue_edges(1u, plan.q1_packets);

    const auto add_signal_edges = [&](uint8_t q, const std::vector<AqlDualQueuePacketMeta>& metas) -> bool {
        for (size_t i = 0; i < metas.size(); ++i) {
            if (!metas[i].is_barrier_and) continue;
            for (int s = 0; s < 5; ++s) {
                const int32_t sid = metas[i].dep_signal_ids[s];
                if (sid == -1) continue;
                if (sid < 0 || static_cast<uint32_t>(sid) >= plan.total_sync_signals ||
                    sig_producer[static_cast<size_t>(sid)] == total_v) {
                    set_err(err, "validate_dual_queue_plan: BARRIER_AND awaits undefined signal");
                    return false;
                }
                add_h_edge(sig_producer[static_cast<size_t>(sid)], vid_of(q, i));
            }
        }
        return true;
    };
    if (!add_signal_edges(0u, plan.q0_meta) || !add_signal_edges(1u, plan.q1_meta)) return false;

    std::queue<size_t> q_topo;
    for (size_t v = 0; v < total_v; ++v) {
        if (h_indeg[v] == 0u) q_topo.push(v);
    }
    std::vector<size_t> h_order;
    h_order.reserve(total_v);
    while (!q_topo.empty()) {
        const size_t cur = q_topo.front();
        q_topo.pop();
        h_order.push_back(cur);
        for (size_t nxt : h_adj[cur]) {
            if (--h_indeg[nxt] == 0u) q_topo.push(nxt);
        }
    }
    if (h_order.size() != total_v) {
        set_err(err, "validate_dual_queue_plan: DEADLOCK cycle detected in combined 2-queue hardware graph");
        return false;
    }

    // 3. Exact bitset reachability over H (reverse topo propagation).
    const size_t words = (total_v + 63u) / 64u;
    std::vector<uint64_t> reach(total_v * words, 0u);
    const auto set_bit = [&](size_t src, size_t dst) {
        reach[src * words + (dst >> 6)] |= (1ULL << (dst & 63u));
    };
    const auto can_reach = [&](size_t src, size_t dst) -> bool {
        return (reach[src * words + (dst >> 6)] & (1ULL << (dst & 63u))) != 0u;
    };
    for (size_t idx = total_v; idx-- > 0;) {
        const size_t u = h_order[idx];
        uint64_t* ru = reach.data() + u * words;
        for (size_t v : h_adj[u]) {
            set_bit(u, v);
            const uint64_t* rv = reach.data() + v * words;
            for (size_t w = 0; w < words; ++w) ru[w] |= rv[w];
        }
    }

    // 4. Verify master completion BARRIER_AND reaches EVERY packet on BOTH Q0 and Q1!
    const size_t master_vid = m0 - 1u;
    for (size_t v = 0; v < total_v; ++v) {
        if (v == master_vid) continue;
        if (!can_reach(v, master_vid)) {
            set_err(err, "validate_dual_queue_plan: packet " + std::to_string(v) +
                             " does not happen-before master completion barrier");
            return false;
        }
    }

    // 5. Verify EVERY canonical dependency edge (explicit, implicit RAW/WAR/WAW, serialize, Patch-J join).
    std::vector<std::vector<uint32_t>> adj, preds;
    std::vector<uint8_t> has_raw_waw_in, has_data_out;
    std::unordered_set<uint64_t> raw_waw_edges;
    if (!build_dual_queue_dep_graph(dag, &adj, &preds, &has_raw_waw_in, &has_data_out, &raw_waw_edges, err)) {
        return false;
    }
    const auto last_acq_barrier_vid = [&](uint8_t q, size_t local_idx) -> size_t {
        const auto& pkts = (q == 0u) ? plan.q0_packets : plan.q1_packets;
        for (size_t k = local_idx + 1u; k-- > 0;) {
            if (header_barrier(pkts[k].header) && header_acquire(pkts[k].header) != AqlFenceScope::None) {
                return vid_of(q, k);
            }
        }
        return total_v;
    };

    for (uint32_t u = 0; u < n; ++u) {
        const size_t vu = node_vid[u];
        for (uint32_t v : adj[u]) {
            const size_t vv = node_vid[v];
            if (!can_reach(vu, vv)) {
                set_err(err, "validate_dual_queue_plan: missing happens-before across dependency (" +
                                 std::to_string(u) + " -> " + std::to_string(v) + ")");
                return false;
            }
            if (raw_waw_edges.count(pack_edge_key(u, v)) != 0u) {
                const bool cross_q = (plan.node_queue[u] != plan.node_queue[v]);
                if ((!plan.options.elide_gfx11_intra_agent_release || cross_q || dag.nodes[u].serialize) &&
                    header_release(pkt_at(vu).header) == AqlFenceScope::None) {
                    set_err(err, "validate_dual_queue_plan: producer " + std::to_string(u) +
                                     " lacks >= AGENT release fence");
                    return false;
                }
                bool has_acq = (header_acquire(pkt_at(vv).header) != AqlFenceScope::None);
                if (!has_acq && plan.options.one_acquire_per_wave) {
                    const uint8_t qv = plan.node_queue[v];
                    const size_t local_v = (qv == 0u) ? vv : (vv - m0);
                    const size_t opener = last_acq_barrier_vid(qv, local_v);
                    if (opener < total_v && can_reach(vu, opener)) {
                        has_acq = true;
                    }
                }
                if (!has_acq) {
                    set_err(err, "validate_dual_queue_plan: consumer " + std::to_string(v) +
                                     " lacks >= AGENT acquire fence after producer " + std::to_string(u));
                    return false;
                }
            }
        }
    }

    return true;
}

bool verify_aql3_tail_plan_disjoint_and_coarse(const DependencyDag& dag,
                                               const AqlDualQueuePlan& plan,
                                               std::string* err) {
    if (!validate_dual_queue_plan(dag, plan, err)) return false;
    if (plan.stats.q1_kernel_count == 0u) {
        set_err(err, "verify_aql3_tail_plan_disjoint_and_coarse: Q1 has zero kernels");
        return false;
    }
    if (plan.stats.fork_signal_count != 1u ||
        plan.stats.join_signal_count != 1u ||
        plan.stats.total_sync_signals != 2u) {
        set_err(err, "verify_aql3_tail_plan_disjoint_and_coarse: expected exactly 1 fork + 1 join (2 signals), got fork=" +
                         std::to_string(plan.stats.fork_signal_count) + " join=" +
                         std::to_string(plan.stats.join_signal_count) + " total=" +
                         std::to_string(plan.stats.total_sync_signals));
        return false;
    }
    // Reconstruct exact combined hardware happens-before graph H and verify ZERO RAW/WAW/WAR buffer
    // hazard overlap between ANY Q1 kernel and ANY Q0 kernel not ordered before/after it.
    const size_t m0 = plan.q0_packets.size();
    const size_t m1 = plan.q1_packets.size();
    const size_t total_v = m0 + m1;
    const auto vid_of = [&](uint8_t q, size_t idx) -> size_t { return q == 0u ? idx : (m0 + idx); };
    std::vector<size_t> sig_producer(plan.total_sync_signals, total_v);
    for (size_t i = 0; i < m0; ++i) {
        if (plan.q0_meta[i].signal_out_id >= 0) sig_producer[static_cast<size_t>(plan.q0_meta[i].signal_out_id)] = vid_of(0u, i);
    }
    for (size_t i = 0; i < m1; ++i) {
        if (plan.q1_meta[i].signal_out_id >= 0) sig_producer[static_cast<size_t>(plan.q1_meta[i].signal_out_id)] = vid_of(1u, i);
    }
    std::vector<std::vector<size_t>> h_adj(total_v);
    std::vector<uint32_t> h_indeg(total_v, 0u);
    const auto add_h = [&](size_t a, size_t b) { h_adj[a].push_back(b); ++h_indeg[b]; };
    const auto add_q = [&](uint8_t q, const std::vector<AqlPacketTemplate>& pkts) {
        size_t prev_s = 0u, curr_s = 0u;
        bool has_prev = false;
        for (size_t i = 0; i < pkts.size(); ++i) {
            if (i > 0u && header_barrier(pkts[i].header)) {
                prev_s = curr_s;
                curr_s = i;
                has_prev = true;
            }
            if (has_prev) {
                for (size_t j = prev_s; j < curr_s; ++j) add_h(vid_of(q, j), vid_of(q, i));
            }
        }
    };
    add_q(0u, plan.q0_packets);
    add_q(1u, plan.q1_packets);
    for (size_t i = 0; i < m0; ++i) {
        if (!plan.q0_meta[i].is_barrier_and) continue;
        for (int s = 0; s < 5; ++s) {
            const int32_t sid = plan.q0_meta[i].dep_signal_ids[s];
            if (sid >= 0) add_h(sig_producer[static_cast<size_t>(sid)], vid_of(0u, i));
        }
    }
    for (size_t i = 0; i < m1; ++i) {
        if (!plan.q1_meta[i].is_barrier_and) continue;
        for (int s = 0; s < 5; ++s) {
            const int32_t sid = plan.q1_meta[i].dep_signal_ids[s];
            if (sid >= 0) add_h(sig_producer[static_cast<size_t>(sid)], vid_of(1u, i));
        }
    }
    std::queue<size_t> q_t;
    for (size_t v = 0; v < total_v; ++v) if (h_indeg[v] == 0u) q_t.push(v);
    std::vector<size_t> ord;
    ord.reserve(total_v);
    while (!q_t.empty()) {
        const size_t c = q_t.front(); q_t.pop();
        ord.push_back(c);
        for (size_t nx : h_adj[c]) if (--h_indeg[nx] == 0u) q_t.push(nx);
    }
    if (ord.size() != total_v) {
        set_err(err, "verify_aql3_tail_plan_disjoint_and_coarse: cycle in hardware graph");
        return false;
    }
    const size_t words = (total_v + 63u) / 64u;
    std::vector<uint64_t> reach(total_v * words, 0u);
    for (size_t idx = total_v; idx-- > 0;) {
        const size_t u = ord[idx];
        uint64_t* ru = reach.data() + u * words;
        for (size_t v : h_adj[u]) {
            ru[v >> 6] |= (1ULL << (v & 63u));
            const uint64_t* rv = reach.data() + v * words;
            for (size_t w = 0; w < words; ++w) ru[w] |= rv[w];
        }
    }
    const auto ordered = [&](size_t a, size_t b) -> bool {
        return ((reach[a * words + (b >> 6)] & (1ULL << (b & 63u))) != 0u) ||
               ((reach[b * words + (a >> 6)] & (1ULL << (a & 63u))) != 0u);
    };
    for (size_t i0 = 0; i0 < m0; ++i0) {
        if (plan.q0_meta[i0].is_barrier_and) continue;
        const uint32_t n0 = plan.q0_meta[i0].node_index;
        const size_t v0 = vid_of(0u, i0);
        for (size_t i1 = 0; i1 < m1; ++i1) {
            if (plan.q1_meta[i1].is_barrier_and) continue;
            const uint32_t n1 = plan.q1_meta[i1].node_index;
            const size_t v1 = vid_of(1u, i1);
            if (ordered(v0, v1)) continue;
            if (dag.nodes[n0].serialize || dag.nodes[n1].serialize ||
                nodes_have_buffer_hazard(dag.nodes[n0], dag.nodes[n1])) {
                set_err(err, "verify_aql3_tail_plan_disjoint_and_coarse: concurrent hazard between Q0 node " +
                                 std::to_string(n0) + " and Q1 node " + std::to_string(n1));
                return false;
            }
        }
    }
    return true;
}

namespace {

// Every check emit_packet_vector() makes before it writes a byte, without side effects. Returns nullptr when the batch
// fits. The dual emitter runs it on BOTH rings before touching either one: Q1 goes out first and parks on a fork
// BARRIER_AND, so a Q0 that then failed on ring space would strand it (timeout -> poison). The emitter re-reads the
// indices afterwards, which is safe: only this thread advances write_index, and read_index can only free more space.
const char* preflight_packet_vector(const RingView& ring,
                                    const std::vector<AqlPacketTemplate>& packets,
                                    uint32_t required_cap,
                                    uint64_t* out_write_idx = nullptr) noexcept {
    if (packets.empty()) return nullptr;
    if (ring.base_address == nullptr || !ring.load_read_index || !ring.load_write_index ||
        !ring.store_write_index_release || !ring.ring_doorbell_release) {
        return "RingView incomplete";
    }
    if ((reinterpret_cast<uintptr_t>(ring.base_address) % 64u) != 0u) {
        return "RingView base_address not 64-byte aligned";
    }
    if (!is_pow2_u32(ring.capacity) || ring.capacity < required_cap) {
        return "RingView capacity invalid or smaller than required";
    }
    const uint64_t n = static_cast<uint64_t>(packets.size());
    if (n > ring.capacity) return "packet batch exceeds ring capacity";
    const uint64_t write_idx = ring.load_write_index();
    if (out_write_idx != nullptr) *out_write_idx = write_idx;
    if (ring.cached_read_index != nullptr) {
        const uint64_t cached_r = *ring.cached_read_index;
        if (write_idx >= cached_r) {
            const uint64_t est_in_flight = write_idx - cached_r;
            if (est_in_flight <= ring.capacity && (ring.capacity - est_in_flight) >= n) {
                return nullptr;
            }
        }
    }
    const uint64_t read_idx = ring.load_read_index();
    if (ring.cached_read_index != nullptr) {
        *ring.cached_read_index = read_idx;
    }
    const uint64_t in_flight = write_idx - read_idx;
    if (in_flight > ring.capacity || (ring.capacity - in_flight) < n) {
        return "AQL ring full (backpressure triggered to avoid overwrite)";
    }
    return nullptr;
}

EmitResult emit_packet_vector_preflighted(const RingView& ring,
                                          const std::vector<AqlPacketTemplate>& packets,
                                          uint64_t write_idx) noexcept {
    EmitResult res{};
    if (packets.empty()) {
        res.ok = true;
        return res;
    }
    const uint64_t n = static_cast<uint64_t>(packets.size());
    const uint64_t mask = static_cast<uint64_t>(ring.capacity - 1u);
    for (uint64_t i = 1; i < n; ++i) {
        uint8_t* dst = ring.base_address + (((write_idx + i) & mask) * 64u);
        std::memcpy(dst, &packets[static_cast<size_t>(i)], 64u);
    }
    uint8_t* slot0 = ring.base_address + ((write_idx & mask) * 64u);
    const uint8_t* src0 = reinterpret_cast<const uint8_t*>(&packets[0]);
    std::memcpy(slot0 + 4u, src0 + 4u, 60u);
    write_combining_fence();
    const uint32_t full_header0 = packets[0].packed_full_header();
    std::atomic_ref<uint32_t> slot0_hdr(*reinterpret_cast<uint32_t*>(slot0));
    slot0_hdr.store(full_header0, std::memory_order_release);

    const uint64_t end_dispatch_id = write_idx + n;
    const uint64_t doorbell_val = end_dispatch_id - 1u;
    ring.store_write_index_release(end_dispatch_id);
    ring.ring_doorbell_release(doorbell_val);

    res.ok = true;
    res.base_dispatch_id = write_idx;
    res.end_dispatch_id = end_dispatch_id;
    res.doorbell_value = doorbell_val;
    res.packets_emitted = static_cast<uint32_t>(n);
    res.doorbell_rings = 1u;
    res.error = "";
    return res;
}

} // namespace

DualEmitResult AqlDualRingEmitter::emit_dual_batch(const RingView& q0_ring,
                                                   const RingView& q1_ring,
                                                   const AqlDualQueuePlan& plan) noexcept {
    DualEmitResult out{};
    if (plan.q0_packets.empty()) {
        out.error = "dual plan has no Q0 packets";
        return out;
    }
    // Pre-flight BOTH rings before the first byte (same checks as emit_packet_vector, nothing written yet), so a
    // Q0 ring-full can never leave an already-emitted Q1 waiting on a fork BARRIER_AND that nobody will signal.
    uint64_t w1 = 0u, w0 = 0u;
    if (const char* e = preflight_packet_vector(q1_ring, plan.q1_packets, plan.required_ring_capacity_q1, &w1)) {
        out.error = e;
        return out;
    }
    if (const char* e = preflight_packet_vector(q0_ring, plan.q0_packets, plan.required_ring_capacity_q0, &w0)) {
        out.error = e;
        return out;
    }
    // Emit Q1 FIRST so Q1 enters its fork BARRIER_AND immediately with zero wakeup latency when Q0 signals!
    if (!plan.q1_packets.empty()) {
        out.q1 = emit_packet_vector_preflighted(q1_ring, plan.q1_packets, w1);
        if (!out.q1.ok) {
            out.error = out.q1.error;
            return out;
        }
    } else {
        out.q1.ok = true;
    }
    out.q0 = emit_packet_vector_preflighted(q0_ring, plan.q0_packets, w0);
    if (!out.q0.ok) {
        out.error = out.q0.error;
        return out;
    }
    out.ok = true;
    return out;
}

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
namespace {

bool env_flag_set_nonzero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

uint64_t query_hsa_timestamp_ticks() noexcept {
    uint64_t ts = 0u;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &ts) == HSA_STATUS_SUCCESS) {
        return ts;
    }
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void flush_vram_kernarg_slab(void* slab, size_t bytes) noexcept {
    if (slab == nullptr || bytes == 0u) return;
    // The doorbell can overtake WC writes still in flight to VRAM. Read-back + sfence forces them out
    // (same sequence as GraphKernelArgManager::ReadBackOrFlush in ROCm CLR).
    auto* last = static_cast<volatile uint8_t*>(slab) + (bytes - 1u);
    const uint8_t keep = *last;
    write_combining_fence();
    *last = keep;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)*last;
}

struct AgentSearchState {
    const PciBdf* target_pci = nullptr;
    bool found_gpu = false;
    hsa_agent_t gpu{};
    PciBdf matched_pci{};
    bool found_cpu = false;
    hsa_agent_t cpu{};
    bool found_kernarg = false;
    hsa_amd_memory_pool_t kernarg_pool{};
};

hsa_status_t find_agents_cb(hsa_agent_t agent, void* data) {
    auto* st = static_cast<AgentSearchState*>(data);
    hsa_device_type_t dev_type{};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (dev_type == HSA_DEVICE_TYPE_GPU && !st->found_gpu) {
        uint32_t domain = 0;
        uint32_t bdfid = 0;
        const bool got_dom =
            (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain) ==
             HSA_STATUS_SUCCESS);
        const bool got_bdf =
            (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdfid) ==
             HSA_STATUS_SUCCESS);
        if (st->target_pci != nullptr && st->target_pci->valid) {
            if (!got_dom || !got_bdf) return HSA_STATUS_SUCCESS;
            if (domain != st->target_pci->domain || bdfid != pack_hsa_bdfid(*st->target_pci)) {
                return HSA_STATUS_SUCCESS;
            }
        }
        st->gpu = agent;
        st->found_gpu = true;
        if (got_dom && got_bdf) {
            st->matched_pci = PciBdf{domain, (bdfid >> 8) & 0xFFu, (bdfid >> 3) & 0x1Fu, bdfid & 0x7u, true};
        }
    } else if (dev_type == HSA_DEVICE_TYPE_CPU && !st->found_cpu) {
        st->cpu = agent;
        st->found_cpu = true;
    }
    return HSA_STATUS_SUCCESS;
}

// First CPU-accessible coarse-grained VRAM pool the runtime may allocate from (W94-T4 S1-F1).
struct VramPoolSearch {
    hsa_agent_t cpu{};
    hsa_amd_memory_pool_t pool{};
};

hsa_status_t find_vram_pool_cb(hsa_amd_memory_pool_t pool, void* data) {
    auto* st = static_cast<VramPoolSearch*>(data);
    hsa_amd_segment_t seg{};
    uint32_t flags = 0;
    bool alloc_ok = false;
    hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
    if (st->pool.handle == 0u &&
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) == HSA_STATUS_SUCCESS &&
        seg == HSA_AMD_SEGMENT_GLOBAL &&
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) == HSA_STATUS_SUCCESS &&
        (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) != 0u &&
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_ok) == HSA_STATUS_SUCCESS &&
        alloc_ok &&
        hsa_amd_agent_memory_pool_get_info(st->cpu, pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access) ==
            HSA_STATUS_SUCCESS &&
        access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
        st->pool = pool;
    }
    return HSA_STATUS_SUCCESS;
}

// W94-T4 S1-F2: fence_opt >= 2 (intra-agent release elision) relies on gfx11* write-through GL0v/GL1.
bool target_gpu_is_gfx11(const PciBdf* target_pci) noexcept {
    if (hsa_init() != HSA_STATUS_SUCCESS) return false;
    AgentSearchState search{};
    search.target_pci = target_pci;
    bool gfx11 = false;
    if (hsa_iterate_agents(find_agents_cb, &search) == HSA_STATUS_SUCCESS && search.found_gpu) {
        char name[64] = {};
        if (hsa_agent_get_info(search.gpu, HSA_AGENT_INFO_NAME, name) == HSA_STATUS_SUCCESS) {
            gfx11 = (std::strncmp(name, "gfx11", 5) == 0);
        }
    }
    hsa_shut_down();
    return gfx11;
}

hsa_status_t find_kernarg_pool_cb(hsa_amd_memory_pool_t pool, void* data) {
    auto* st = static_cast<AgentSearchState*>(data);
    if (st->found_kernarg) return HSA_STATUS_SUCCESS;
    hsa_amd_segment_t seg{};
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS ||
        seg != HSA_AMD_SEGMENT_GLOBAL) {
        return HSA_STATUS_SUCCESS;
    }
    uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    bool alloc_ok = false;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_ok) !=
            HSA_STATUS_SUCCESS ||
        !alloc_ok) {
        return HSA_STATUS_SUCCESS;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0u) {
        st->kernarg_pool = pool;
        st->found_kernarg = true;
    }
    return HSA_STATUS_SUCCESS;
}

bool read_file_slice(int fd, uint64_t offset, size_t size, std::vector<uint8_t>* out) {
    if (fd < 0 || size == 0u) return false;
    out->resize(size);
    size_t done = 0u;
    while (done < size) {
        const ssize_t r = ::pread(fd, out->data() + done, size - done,
                                  static_cast<off_t>(offset + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool parse_file_uri_range(const std::string& uri, std::string* path_out, uint64_t* off_out, uint64_t* sz_out) {
    constexpr std::string_view kPrefix = "file://";
    if (uri.rfind(kPrefix, 0) != 0) return false;
    const size_t qpos = uri.find_first_of("#?", kPrefix.size());
    *path_out = uri.substr(kPrefix.size(), qpos == std::string::npos ? std::string::npos : (qpos - kPrefix.size()));
    *off_out = 0u;
    *sz_out = 0u;
    if (qpos != std::string::npos) {
        const std::string query = uri.substr(qpos + 1u);
        const auto extract_num = [&](const char* key, uint64_t* dst) {
            const size_t p = query.find(key);
            if (p == std::string::npos) return;
            const char* s = query.c_str() + p + std::strlen(key);
            char* end = nullptr;
            const unsigned long long v = std::strtoull(s, &end, 0);
            if (end != s) *dst = static_cast<uint64_t>(v);
        };
        extract_num("offset=", off_out);
        extract_num("size=", sz_out);
    }
    return !path_out->empty();
}

} // namespace

// ============================================================================
// Dynamic dlopen/dlsym hsa_ven_amd_loader_1_03_pfn_t Code-Object Catalog
// ============================================================================
struct HsaCodeObjectCatalog::LoaderApi {
    void* dl_handle = nullptr;
    bool owns_handle = false;
    hsa_status_t (*get_ext_table)(uint16_t, uint16_t, size_t, void*) = nullptr;
    hsa_status_t (*iter_agent_syms)(hsa_executable_t,
                                    hsa_agent_t,
                                    hsa_status_t (*)(hsa_executable_t, hsa_agent_t, hsa_executable_symbol_t, void*),
                                    void*) = nullptr;
    hsa_status_t (*sym_get_info)(hsa_executable_symbol_t, hsa_executable_symbol_info_t, void*) = nullptr;
    hsa_ven_amd_loader_1_03_pfn_t loader{};

    ~LoaderApi() {
        if (owns_handle && dl_handle != nullptr) {
            ::dlclose(dl_handle);
        }
    }
};

HsaCodeObjectCatalog::HsaCodeObjectCatalog() = default;
HsaCodeObjectCatalog::~HsaCodeObjectCatalog() = default;

HsaCodeObjectCatalog& HsaCodeObjectCatalog::shared() {
    static HsaCodeObjectCatalog instance;
    return instance;
}

bool HsaCodeObjectCatalog::is_ready() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ready_;
}

size_t HsaCodeObjectCatalog::indexed_kernel_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return by_name_.size();
}

bool HsaCodeObjectCatalog::init(hsa_agent_t gpu_agent, std::string* err) {
    std::lock_guard<std::mutex> lock(mu_);
    return init_locked(gpu_agent, err);
}

bool HsaCodeObjectCatalog::ensure_initialized(hsa_agent_t gpu_agent, std::string* err) {
    if (gpu_agent.handle == 0u) {
        set_err(err, "HsaCodeObjectCatalog::ensure_initialized: null gpu_agent");
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (ready_ && gpu_agent_.handle == gpu_agent.handle) {
        return true;
    }
    return init_locked(gpu_agent, err);
}

bool HsaCodeObjectCatalog::init_locked(hsa_agent_t gpu_agent, std::string* err) {
    clear_locked();
    gpu_agent_ = gpu_agent;
    if (gpu_agent_.handle == 0u) {
        set_err(err, "HsaCodeObjectCatalog::init: null gpu_agent");
        return false;
    }

    auto api = std::make_unique<LoaderApi>();
    void* h = ::dlopen(nullptr, RTLD_LAZY);
    if (h != nullptr) {
        api->get_ext_table = reinterpret_cast<decltype(api->get_ext_table)>(
            ::dlsym(h, "hsa_system_get_major_extension_table"));
    }
    if (api->get_ext_table == nullptr) {
        void* h2 = ::dlopen("libhsa-runtime64.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (h2 == nullptr) h2 = ::dlopen("libhsa-runtime64.so.1", RTLD_LAZY);
        if (h2 == nullptr) h2 = ::dlopen("libhsa-runtime64.so", RTLD_LAZY);
        if (h2 != nullptr) {
            api->dl_handle = h2;
            api->owns_handle = true;
            api->get_ext_table = reinterpret_cast<decltype(api->get_ext_table)>(
                ::dlsym(h2, "hsa_system_get_major_extension_table"));
            h = h2;
        }
    }
    if (h == nullptr || api->get_ext_table == nullptr) {
        clear_locked();
        set_err(err, "HsaCodeObjectCatalog::init: failed to dynamically resolve hsa_system_get_major_extension_table");
        return false;
    }
    api->iter_agent_syms = reinterpret_cast<decltype(api->iter_agent_syms)>(
        ::dlsym(h, "hsa_executable_iterate_agent_symbols"));
    api->sym_get_info = reinterpret_cast<decltype(api->sym_get_info)>(
        ::dlsym(h, "hsa_executable_symbol_get_info"));
    if (api->iter_agent_syms == nullptr || api->sym_get_info == nullptr) {
        clear_locked();
        set_err(err, "HsaCodeObjectCatalog::init: failed to resolve HSA executable symbol APIs");
        return false;
    }

    std::memset(&api->loader, 0, sizeof(api->loader));
    if (api->get_ext_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(hsa_ven_amd_loader_1_03_pfn_t), &api->loader) !=
        HSA_STATUS_SUCCESS) {
        clear_locked();
        set_err(err, "HsaCodeObjectCatalog::init: hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER 1.03) failed");
        return false;
    }
    if (api->loader.hsa_ven_amd_loader_iterate_executables == nullptr ||
        api->loader.hsa_ven_amd_loader_executable_iterate_loaded_code_objects == nullptr ||
        api->loader.hsa_ven_amd_loader_loaded_code_object_get_info == nullptr) {
        clear_locked();
        set_err(err, "HsaCodeObjectCatalog::init: hsa_ven_amd_loader_1_03_pfn_t incomplete");
        return false;
    }
    api_ = std::move(api);
    if (!refresh_locked(err)) {
        clear_locked();
        return false;
    }
    ready_ = true;
    return true;
}

bool HsaCodeObjectCatalog::refresh(std::string* err) {
    std::lock_guard<std::mutex> lock(mu_);
    return refresh_locked(err);
}

bool HsaCodeObjectCatalog::refresh_locked(std::string* err) {
    if (!api_) {
        set_err(err, "HsaCodeObjectCatalog::refresh: loader API not initialized");
        return false;
    }
    struct ScanCtx {
        LoaderApi* api = nullptr;
        hsa_agent_t gpu{};
        std::unordered_map<std::string, Cov5KernelMetadata>* by_name = nullptr;

        static hsa_status_t lco_cb(hsa_executable_t, hsa_loaded_code_object_t lco, void* data) {
            auto* c = static_cast<ScanCtx*>(data);
            auto get_info = c->api->loader.hsa_ven_amd_loader_loaded_code_object_get_info;
            uint32_t kind = 0;
            if (get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_KIND, &kind) != HSA_STATUS_SUCCESS ||
                kind != HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_KIND_AGENT) {
                return HSA_STATUS_SUCCESS;
            }
            hsa_agent_t ag{};
            if (get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_AGENT, &ag) != HSA_STATUS_SUCCESS ||
                ag.handle != c->gpu.handle) {
                return HSA_STATUS_SUCCESS;
            }
            int64_t load_delta = 0;
            (void)get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_DELTA, &load_delta);

            uint32_t stype = 0;
            if (get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_TYPE, &stype) !=
                HSA_STATUS_SUCCESS) {
                return HSA_STATUS_SUCCESS;
            }
            std::vector<Cov5KernelMetadata> parsed;
            if (stype == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_MEMORY) {
                uint64_t base = 0, sz = 0;
                if (get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_BASE, &base) ==
                        HSA_STATUS_SUCCESS &&
                    get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_CODE_OBJECT_STORAGE_MEMORY_SIZE, &sz) ==
                        HSA_STATUS_SUCCESS &&
                    base != 0u && sz >= 64u) {
                    (void)parse_amdgpu_cov5_elf(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(base)),
                                                static_cast<size_t>(sz), &parsed, nullptr);
                }
            } else if (stype == HSA_VEN_AMD_LOADER_CODE_OBJECT_STORAGE_TYPE_FILE) {
                uint32_t uri_len = 0;
                std::vector<uint8_t> file_buf;
                if (get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_URI_LENGTH, &uri_len) == HSA_STATUS_SUCCESS &&
                    uri_len > 0u && uri_len < 4096u) {
                    std::string uri(uri_len + 1u, '\0');
                    if (get_info(lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_URI, uri.data()) == HSA_STATUS_SUCCESS) {
                        uri.resize(uri_len);
                        std::string fpath;
                        uint64_t foff = 0, fsz = 0;
                        if (parse_file_uri_range(uri, &fpath, &foff, &fsz)) {
                            const int fd = ::open(fpath.c_str(), O_RDONLY);
                            if (fd >= 0) {
                                if (fsz == 0u) {
                                    struct stat st{};
                                    if (::fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) > foff) {
                                        fsz = static_cast<uint64_t>(st.st_size) - foff;
                                    }
                                }
                                if (fsz >= 64u && read_file_slice(fd, foff, static_cast<size_t>(fsz), &file_buf)) {
                                    (void)parse_amdgpu_cov5_elf(file_buf.data(), file_buf.size(), &parsed, nullptr);
                                }
                                ::close(fd);
                            }
                        }
                    }
                }
            }
            for (auto& km : parsed) {
                if (km.symbol_vaddr != 0u && km.kernel_object == 0u) {
                    km.kernel_object = static_cast<uint64_t>(static_cast<int64_t>(km.symbol_vaddr) + load_delta);
                }
                if (!km.name.empty()) {
                    (*c->by_name)[km.name] = km;
                }
            }
            return HSA_STATUS_SUCCESS;
        }

        static hsa_status_t sym_cb(hsa_executable_t, hsa_agent_t, hsa_executable_symbol_t sym, void* data) {
            auto* c = static_cast<ScanCtx*>(data);
            hsa_symbol_kind_t skind{};
            if (c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &skind) != HSA_STATUS_SUCCESS ||
                skind != HSA_SYMBOL_KIND_KERNEL) {
                return HSA_STATUS_SUCCESS;
            }
            uint32_t nlen = 0;
            if (c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &nlen) != HSA_STATUS_SUCCESS ||
                nlen == 0u || nlen > 16384u) {
                return HSA_STATUS_SUCCESS;
            }
            std::string sname(nlen + 1u, '\0');
            if (c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME, sname.data()) != HSA_STATUS_SUCCESS) {
                return HSA_STATUS_SUCCESS;
            }
            sname.resize(nlen);
            std::string lookup = sname;
            if (lookup.size() > 3u && lookup.compare(lookup.size() - 3u, 3u, ".kd") == 0) {
                lookup.resize(lookup.size() - 3u);
            }
            uint64_t kobj = 0u;
            uint32_t ka_sz = 0u, ka_al = 0u, grp_sz = 0u, priv_sz = 0u;
            bool dyn_stack = false;
            if (c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj) != HSA_STATUS_SUCCESS ||
                kobj == 0u) {
                return HSA_STATUS_SUCCESS;
            }
            (void)c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ka_sz);
            (void)c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT, &ka_al);
            (void)c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &grp_sz);
            (void)c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &priv_sz);
            (void)c->api->sym_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_DYNAMIC_CALLSTACK, &dyn_stack);

            auto it = c->by_name->find(lookup);
            if (it != c->by_name->end()) {
                it->second.kernel_object = kobj;
                if (ka_sz > 0u && it->second.kernarg_segment_size == 0u) it->second.kernarg_segment_size = ka_sz;
                if (ka_al > 0u) it->second.kernarg_segment_align = ka_al;
                if (grp_sz > 0u) it->second.group_segment_fixed_size = grp_sz;
                if (priv_sz > 0u) it->second.private_segment_fixed_size = priv_sz;
                it->second.uses_dynamic_stack = it->second.uses_dynamic_stack || dyn_stack;
            }
            return HSA_STATUS_SUCCESS;
        }

        static hsa_status_t exec_cb(hsa_executable_t exec, void* data) {
            auto* c = static_cast<ScanCtx*>(data);
            (void)c->api->loader.hsa_ven_amd_loader_executable_iterate_loaded_code_objects(exec, &ScanCtx::lco_cb, c);
            (void)c->api->iter_agent_syms(exec, c->gpu, &ScanCtx::sym_cb, c);
            return HSA_STATUS_SUCCESS;
        }
    };
    ScanCtx ctx{api_.get(), gpu_agent_, &by_name_};

    // nefon_lora_stage1_kernel is synthesized in graph_any_order.cu and HIP loads that code object lazily. Load it
    // now, before the scan, so the very first LoRA-Tail capture finds it (audit F3: a miss here disables the kind).
    hf::any_order::preload_synthesized_kernels();
    if (api_->loader.hsa_ven_amd_loader_iterate_executables(&ScanCtx::exec_cb, &ctx) != HSA_STATUS_SUCCESS) {
        set_err(err, "HsaCodeObjectCatalog::refresh: hsa_ven_amd_loader_iterate_executables failed");
        return false;
    }
    return true;
}

void HsaCodeObjectCatalog::clear() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    clear_locked();
}

void HsaCodeObjectCatalog::clear_locked() noexcept {
    // Swap with an empty map releases the bucket arrays as well; clear() alone would keep them. api_.reset() runs
    // ~LoaderApi, which dlclose()s the handle only when init() opened one.
    std::unordered_map<std::string, Cov5KernelMetadata>().swap(by_name_);
    std::unordered_map<const void*, std::string>().swap(fn_to_name_);
    api_.reset();
    ready_ = false;
    gpu_agent_ = hsa_agent_t{};
}

bool HsaCodeObjectCatalog::query_host_address(const void* device_address,
                                              const void** host_address) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!api_ || api_->loader.hsa_ven_amd_loader_query_host_address == nullptr ||
        device_address == nullptr || host_address == nullptr) {
        return false;
    }
    return api_->loader.hsa_ven_amd_loader_query_host_address(device_address, host_address) == HSA_STATUS_SUCCESS;
}

bool HsaCodeObjectCatalog::resolve_kernel(const void* hip_fn,
                                          std::string_view mangled_name,
                                          Cov5KernelMetadata* out,
                                          std::string* err) {
    if (out == nullptr) {
        set_err(err, "HsaCodeObjectCatalog::resolve_kernel: catalog not ready or out is null");
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (!ready_) {
        set_err(err, "HsaCodeObjectCatalog::resolve_kernel: catalog not ready or out is null");
        return false;
    }
    std::string key(mangled_name);
    if (key.empty() && hip_fn != nullptr) {
        if (auto fit = fn_to_name_.find(hip_fn); fit != fn_to_name_.end()) {
            key = fit->second;
        }
    }
    if (key.empty()) {
        set_err(err, "HsaCodeObjectCatalog::resolve_kernel: empty mangled_name");
        return false;
    }
    auto it = by_name_.find(key);
    if (it == by_name_.end() || it->second.kernel_object == 0u) {
        (void)refresh_locked(nullptr);
        it = by_name_.find(key);
    }
    if (it == by_name_.end() || it->second.kernel_object == 0u) {
        set_err(err, "HsaCodeObjectCatalog::resolve_kernel: kernel '" + key + "' not found in loaded code objects");
        return false;
    }
    if (hip_fn != nullptr) fn_to_name_[hip_fn] = key;
    *out = it->second;
    return true;
}

hf::any_order::KernargSnapshotFn HsaCodeObjectCatalog::make_snapshot_fn(const Cov5PackOptions& opts) {
    return [this, opts](hf::any_order::ExportedGraphNode& node, void* const* kernel_params) -> bool {
        Cov5KernelMetadata meta{};
        std::string err;
        if (!resolve_kernel(node.host_fn, node.mangled_name, &meta, &err)) {
            node.pack_error = std::move(err);
            return false;
        }
        if (node.block_x > 65535u || node.block_y > 65535u || node.block_z > 65535u) {
            node.pack_error = "block dimensions exceed uint16_t";
            return false;
        }
        Cov5DispatchDims dims{};
        dims.dimensions = 3u;
        dims.grid_blocks_x = node.grid_x;
        dims.grid_blocks_y = node.grid_y;
        dims.grid_blocks_z = node.grid_z;
        dims.block_size_x = static_cast<uint16_t>(node.block_x);
        dims.block_size_y = static_cast<uint16_t>(node.block_y);
        dims.block_size_z = static_cast<uint16_t>(node.block_z);
        dims.dynamic_lds_bytes = node.dynamic_lds_bytes;

        Cov5PackedKernel packed{};
        if (!pack_cov5_kernarg(meta, dims, kernel_params, meta.explicit_args.size(), &packed, &err, opts)) {
            node.pack_error = std::move(err);
            return false;
        }
        node.kernel_object = meta.kernel_object;
        node.kernarg_size = meta.kernarg_segment_size;
        node.group_segment_size = packed.total_group_segment_size;
        node.private_segment_size = packed.private_segment_size;
        node.packed_kernarg = std::move(packed.kernarg_bytes);
        if (node.bank_arg_index >= 0 &&
            static_cast<size_t>(node.bank_arg_index) < meta.explicit_args.size() &&
            meta.explicit_args[static_cast<size_t>(node.bank_arg_index)].size == sizeof(int32_t)) {
            node.bank_arg_byte_offset = meta.explicit_args[static_cast<size_t>(node.bank_arg_index)].offset;
        } else {
            node.bank_arg_byte_offset = std::numeric_limits<uint32_t>::max();
        }
        return true;
    };
}

// ============================================================================
// Wave-81 Track 2: Process-Wide SharedReplayQueuePool Singleton (opt-in)
// ============================================================================
struct HsaReplayQueue::PooledLeaseHolder {
    aql2_w81::SharedReplayQueuePool::QueueLease lease;
    explicit PooledLeaseHolder(aql2_w81::SharedReplayQueuePool::QueueLease&& l) noexcept
        : lease(std::move(l)) {}
};

namespace {

aql2_w81::SharedReplayQueuePool& shared_replay_queue_pool() {
    static aql2_w81::SharedReplayQueuePool pool = []() {
        aql2_w81::SharedQueuePoolOps ops{};
        ops.create_queue = [](const aql2_w81::SharedQueueKey& key,
                              uint32_t ring_capacity,
                              aql2_w81::SharedQueueBackend* out,
                              std::string* err) -> bool {
            if (out == nullptr) {
                set_err(err, "shared_replay_queue_pool: out is null");
                return false;
            }
            const auto support = detect_amdkfd_replay_support();
            if (!support.supported) {
                set_err(err, support.reason);
                return false;
            }
            if (env_flag_set_nonzero("HSA_ALLOCATE_QUEUE_DEV_MEM")) {
                set_err(err, "HSA_ALLOCATE_QUEUE_DEV_MEM is set; HOST ring required on gfx1100");
                return false;
            }
            if (hsa_init() != HSA_STATUS_SUCCESS) {
                set_err(err, "shared_replay_queue_pool: hsa_init failed");
                return false;
            }
            uint64_t freq_hz = 0u;
            if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq_hz) != HSA_STATUS_SUCCESS ||
                freq_hz == 0u) {
                hsa_shut_down();
                set_err(err, "shared_replay_queue_pool: failed to query HSA timestamp frequency");
                return false;
            }
            PciBdf bdf{key.domain, key.bus, key.device, key.function, true};
            AgentSearchState search{};
            search.target_pci = &bdf;
            if (hsa_iterate_agents(find_agents_cb, &search) != HSA_STATUS_SUCCESS || !search.found_gpu) {
                hsa_shut_down();
                set_err(err, "shared_replay_queue_pool: failed to find GPU agent matching PCI BDF");
                return false;
            }
            uint32_t q_min = 0, q_max = 0;
            if (hsa_agent_get_info(search.gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &q_min) != HSA_STATUS_SUCCESS ||
                hsa_agent_get_info(search.gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &q_max) != HSA_STATUS_SUCCESS) {
                hsa_shut_down();
                set_err(err, "shared_replay_queue_pool: failed to query queue size limits");
                return false;
            }
            const uint32_t q_size = next_pow2_u32(std::max(ring_capacity, q_min));
            if (q_size == 0u || q_size > q_max) {
                hsa_shut_down();
                set_err(err, "shared_replay_queue_pool: requested ring capacity exceeds GPU limit");
                return false;
            }
            hsa_queue_t* q = nullptr;
            if (hsa_queue_create(search.gpu, q_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                                 std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                                 &q) != HSA_STATUS_SUCCESS ||
                q == nullptr) {
                hsa_shut_down();
                set_err(err, "shared_replay_queue_pool: hsa_queue_create failed");
                return false;
            }
            hsa_signal_t sig{};
            if (hsa_signal_create(1, 0, nullptr, &sig) != HSA_STATUS_SUCCESS) {
                (void)hsa_queue_inactivate(q);
                (void)hsa_queue_destroy(q);
                hsa_shut_down();
                set_err(err, "shared_replay_queue_pool: hsa_signal_create failed");
                return false;
            }
            out->handle = static_cast<void*>(q);
            out->signal_handle = sig.handle;
            out->capacity = q->size;
            out->timestamp_freq_hz = freq_hz;
            return true;
        };
        ops.inactivate_queue = [](aql2_w81::SharedQueueBackend& b) {
            if (b.handle != nullptr) {
                (void)hsa_queue_inactivate(static_cast<hsa_queue_t*>(b.handle));
            }
        };
        ops.is_quiesced = [](aql2_w81::SharedQueueBackend& b) -> bool {
            if (b.poisoned || b.awaiting_completion) return false;
            if (b.handle == nullptr) return true;
            auto* q = static_cast<hsa_queue_t*>(b.handle);
            const uint64_t r = hsa_queue_load_read_index_scacquire(q);
            const uint64_t w = hsa_queue_load_write_index_relaxed(q);
            return r == w;
        };
        ops.destroy_queue = [](aql2_w81::SharedQueueBackend& b) {
            if (b.handle != nullptr) {
                (void)hsa_queue_destroy(static_cast<hsa_queue_t*>(b.handle));
                b.handle = nullptr;
            }
            if (b.signal_handle != 0u) {
                hsa_signal_t sig{b.signal_handle};
                (void)hsa_signal_destroy(sig);
                b.signal_handle = 0u;
            }
            hsa_shut_down();
        };
        return aql2_w81::SharedReplayQueuePool(std::move(ops), /*max_idle_per_key=*/4u);
    }();
    return pool;
}

} // namespace

// ============================================================================
// HsaReplayQueue (1-Queue HOST ring + optional VRAM kernargs, Astra P0 hardened)
// ============================================================================
aql2_w81::SharedQueuePoolStats HsaReplayQueue::shared_queue_pool_stats() {
    return shared_replay_queue_pool().stats();
}

HsaReplayQueue::~HsaReplayQueue() {
    destroy();
}

bool HsaReplayQueue::init(uint32_t min_ring_capacity,
                          size_t kernarg_slab_bytes,
                          std::string* err,
                          const PciBdf* target_pci,
                          const ReplayQueueOptions& options) {
    destroy();
    const auto support = detect_amdkfd_replay_support();
    if (!support.supported) {
        set_err(err, support.reason);
        return false;
    }
    if (options.enforce_host_ring_only && env_flag_set_nonzero("HSA_ALLOCATE_QUEUE_DEV_MEM")) {
        set_err(err, "HSA_ALLOCATE_QUEUE_DEV_MEM is set; VRAM AQL rings regress 20x on gfx1100 (unset it to use HOST ring)");
        return false;
    }

    const hsa_status_t init_st = hsa_init();
    if (init_st != HSA_STATUS_SUCCESS) {
        set_err(err, "hsa_init failed");
        return false;
    }
    hsa_initialized_by_us_ = true;

    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &timestamp_freq_hz_) != HSA_STATUS_SUCCESS ||
        timestamp_freq_hz_ == 0u) {
        set_err(err, "failed to query HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY");
        destroy();
        return false;
    }

    AgentSearchState search{};
    search.target_pci = target_pci;
    if (hsa_iterate_agents(find_agents_cb, &search) != HSA_STATUS_SUCCESS || !search.found_gpu || !search.found_cpu) {
        set_err(err, (target_pci && target_pci->valid)
                         ? "failed to find HSA GPU agent matching target PCI BDF"
                         : "failed to locate HSA GPU/CPU agents");
        destroy();
        return false;
    }
    gpu_agent_ = search.gpu;
    matched_pci_ = search.matched_pci;
    if (!matched_pci_.valid && target_pci != nullptr && target_pci->valid) {
        matched_pci_ = *target_pci;
    }

    if (hsa_amd_agent_iterate_memory_pools(search.cpu, find_kernarg_pool_cb, &search) != HSA_STATUS_SUCCESS ||
        !search.found_kernarg) {
        set_err(err, "failed to locate HSA KERNARG_INIT memory pool");
        destroy();
        return false;
    }
    kernarg_pool_ = search.kernarg_pool;

    uint32_t q_min = 0, q_max = 0;
    if (hsa_agent_get_info(gpu_agent_, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &q_min) != HSA_STATUS_SUCCESS ||
        hsa_agent_get_info(gpu_agent_, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &q_max) != HSA_STATUS_SUCCESS) {
        set_err(err, "failed to query GPU queue size limits");
        destroy();
        return false;
    }
    const uint32_t q_size = next_pow2_u32(std::max(min_ring_capacity, q_min));
    if (q_size == 0u || q_size > q_max) {
        set_err(err, "requested AQL ring capacity exceeds agent queue max size");
        destroy();
        return false;
    }
    min_ring_capacity_ = q_size;
    use_shared_queue_pool_ = options.use_shared_queue_pool && matched_pci_.valid;
    skip_clean_kernarg_flush_ = options.skip_clean_kernarg_flush;
    use_adaptive_wait_ = options.use_adaptive_wait;
    last_pooled_queue_uid_ = 0u;

    if (!use_shared_queue_pool_) {
        if (hsa_queue_create(gpu_agent_, q_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                             std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                             &queue_) != HSA_STATUS_SUCCESS ||
            queue_ == nullptr) {
            set_err(err, "hsa_queue_create failed");
            destroy();
            return false;
        }
    }

    uint64_t alloc_bytes = 0u;
    if (!checked_align_up_u64(std::max<uint64_t>(64u, static_cast<uint64_t>(kernarg_slab_bytes)),
                              64u, &alloc_bytes)) {
        set_err(err, "kernarg_slab_bytes alignment overflow");
        destroy();
        return false;
    }
    if (options.kernargs_in_vram) {
        VramPoolSearch vsearch{};
        vsearch.cpu = search.cpu;
        if (hsa_amd_agent_iterate_memory_pools(gpu_agent_, find_vram_pool_cb, &vsearch) == HSA_STATUS_SUCCESS &&
            vsearch.pool.handle != 0u) {
            void* vram_slab = nullptr;
            const hsa_status_t vst =
                hsa_amd_memory_pool_allocate(vsearch.pool, static_cast<size_t>(alloc_bytes), 0, &vram_slab);
            if (vst == HSA_STATUS_SUCCESS && vram_slab != nullptr) {
                const hsa_agent_t vram_users[2] = {gpu_agent_, search.cpu};
                if (hsa_amd_agents_allow_access(2u, vram_users, nullptr, vram_slab) == HSA_STATUS_SUCCESS) {
                    kernarg_pool_ = vsearch.pool;
                    kernarg_slab_ = vram_slab;
                    kernargs_in_vram_ = true;
                } else {
                    (void)hsa_amd_memory_pool_free(vram_slab);
                    std::fprintf(stderr,
                                 "[aql_replay][WARN] VRAM kernarg allow_access failed (%zu B); falling back to host KERNARG_INIT pool\n",
                                 static_cast<size_t>(alloc_bytes));
                }
            } else {
                std::fprintf(stderr,
                             "[aql_replay][WARN] VRAM kernarg pool allocate failed (status=%d, %zu B); falling back to host KERNARG_INIT pool\n",
                             static_cast<int>(vst), static_cast<size_t>(alloc_bytes));
            }
        }
    }
    if (kernarg_slab_ == nullptr) {
        kernarg_pool_ = search.kernarg_pool;
        kernargs_in_vram_ = false;
        if (hsa_amd_memory_pool_allocate(kernarg_pool_, static_cast<size_t>(alloc_bytes), 0, &kernarg_slab_) !=
                HSA_STATUS_SUCCESS ||
            kernarg_slab_ == nullptr) {
            set_err(err, "hsa_amd_memory_pool_allocate(kernarg) failed");
            destroy();
            return false;
        }
        const hsa_agent_t users[1] = {gpu_agent_};
        if (hsa_amd_agents_allow_access(1u, users, nullptr, kernarg_slab_) != HSA_STATUS_SUCCESS) {
            set_err(err, "hsa_amd_agents_allow_access(kernarg) failed");
            destroy();
            return false;
        }
    }
    std::memset(kernarg_slab_, 0, static_cast<size_t>(alloc_bytes));
    kernarg_slab_bytes_ = static_cast<size_t>(alloc_bytes);
    kernarg_flush_.mark_dirty();

    if (!use_shared_queue_pool_) {
        if (hsa_signal_create(1, 0, nullptr, &completion_signal_) != HSA_STATUS_SUCCESS) {
            set_err(err, "hsa_signal_create failed");
            destroy();
            return false;
        }
    }
    lifecycle_.reset_for_init();
    return true;
}

void HsaReplayQueue::destroy() noexcept {
    // Wave-151-A: drain any deferred async submission BEFORE tearing down queue/signal/slab.
    if (async_pending_ && !lifecycle_.is_poisoned()) {
        (void)wait_pending_completion_ex(pending_kind_, pending_timeout_ns_, nullptr);
    }
    if (pending_lease_) {
        if (pending_lease_->lease && (lifecycle_.is_poisoned() || pool_quarantined_ || async_pending_)) {
            pending_lease_->lease.mark_poisoned();
            pool_quarantined_ = true;
        }
        pending_lease_.reset();
    }
    async_pending_ = false;

    // Astra P0-(b) / W81-03a: drain/quiesce/destroy queue FIRST; refuse to free signal/kernarg slab
    // (or shut down HSA) if poisoned/unquiesced — including in shared-pool mode where queue_ == nullptr!
    bool q_quiesced = false;
    bool leaked_this_destroy = false;
    const bool safe_to_free = lifecycle_.prepare_safe_teardown(
        kDefaultWaitTimeoutNs,
        [this](uint64_t timeout_ns) {
            if (use_shared_queue_pool_) return false;
            return wait_completion(timeout_ns, 0, nullptr);
        },
        [this, &q_quiesced]() {
            if (use_shared_queue_pool_) {
                const bool pool_unquiesced =
                    pool_quarantined_ ||
                    (active_pooled_queue_uid_ != 0u &&
                     shared_replay_queue_pool().is_uid_quarantined(active_pooled_queue_uid_));
                q_quiesced = evaluate_teardown_quiesce(
                    /*is_shared_pool=*/true,
                    lifecycle_.is_poisoned(),
                    lifecycle_.is_awaiting_completion(),
                    pool_unquiesced,
                    /*hw_queue_present=*/false,
                    /*hw_read_eq_write=*/false,
                    /*completion_sig_done=*/false);
                return q_quiesced;
            }
            if (queue_ == nullptr) {
                q_quiesced = evaluate_teardown_quiesce(
                    /*is_shared_pool=*/false,
                    lifecycle_.is_poisoned(),
                    lifecycle_.is_awaiting_completion(),
                    /*pool_quarantined=*/false,
                    /*hw_queue_present=*/false,
                    /*hw_read_eq_write=*/false,
                    /*completion_sig_done=*/false);
                return q_quiesced;
            }
            const bool was_poisoned = lifecycle_.is_poisoned();
            (void)hsa_queue_inactivate(queue_);
            const uint64_t r = hsa_queue_load_read_index_scacquire(queue_);
            const uint64_t w = hsa_queue_load_write_index_relaxed(queue_);
            const bool sig_done = (completion_signal_.handle != 0) &&
                                  (hsa_signal_load_scacquire(completion_signal_) == 0);
            q_quiesced = evaluate_teardown_quiesce(
                /*is_shared_pool=*/false,
                was_poisoned,
                lifecycle_.is_awaiting_completion(),
                /*pool_quarantined=*/false,
                /*hw_queue_present=*/true,
                /*hw_read_eq_write=*/(r == w),
                /*completion_sig_done=*/sig_done);
            if (was_poisoned && !q_quiesced) {
                // Keep queue inactivated and leaked rather than destroying a live GPU queue.
                queue_ = nullptr;
                return false;
            }
            const hsa_status_t dst = hsa_queue_destroy(queue_);
            queue_ = nullptr;
            return dst == HSA_STATUS_SUCCESS;
        },
        [&q_quiesced]() { return q_quiesced; });

    if (safe_to_free) {
        if (completion_signal_.handle != 0) {
            hsa_signal_destroy(completion_signal_);
            completion_signal_.handle = 0;
        }
        if (kernarg_slab_ != nullptr) {
            hsa_amd_memory_pool_free(kernarg_slab_);
            kernarg_slab_ = nullptr;
            kernarg_slab_bytes_ = 0;
        }
        pool_quarantined_ = false;
        active_pooled_queue_uid_ = 0u;
    } else {
        leaked_this_destroy = true;
        unquiesced_leaked_ = true;
        if (use_shared_queue_pool_) {
            pool_quarantined_ = true;
        }
        std::fprintf(stderr,
                     "[aql_replay] WARNING: queue/pool did not cleanly quiesce/destroy; quarantining signal/kernarg slab to prevent UAF\n");
        completion_signal_.handle = 0;
        kernarg_slab_ = nullptr;
        kernarg_slab_bytes_ = 0;
    }
    kernargs_in_vram_ = false;
    use_shared_queue_pool_ = false;
    skip_clean_kernarg_flush_ = false;
    use_adaptive_wait_ = false;
    last_pooled_queue_uid_ = 0u;
    cached_read_index_ = 0u;
    timestamp_freq_hz_ = 0;
    matched_pci_ = PciBdf{};
    if (hsa_initialized_by_us_ && safe_to_free && !leaked_this_destroy) {
        hsa_shut_down();
        hsa_initialized_by_us_ = false;
    }
}

bool HsaReplayQueue::reset_completion_signal(hsa_signal_value_t value, std::string* err) noexcept {
    if (!lifecycle_.can_reset_signal(err)) return false;
    if (completion_signal_.handle == 0) {
        set_err(err, "completion signal not initialized");
        return false;
    }
    // Safe: lifecycle_.can_reset_signal() guarantees no prior batch or waiter is active on this signal.
    hsa_signal_silent_store_relaxed(completion_signal_, value);
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

// Wave-152-B: single-sourced submit-side PCIe BAR kernarg flush. Zero dirty args => zero flushes
// (W85 flush_if_dirty fast path); the legacy opt-out keeps its unconditional read-back as a debug
// escape hatch. See w152b::should_flush_kernarg_slab for the decision table proven by the CPU test.
void HsaReplayQueue::flush_kernarg_slab_for_submit() noexcept {
    if (!kernargs_in_vram_) return;
    if (skip_clean_kernarg_flush_) {
        kernarg_flush_.flush_if_dirty([this]() {
            flush_vram_kernarg_slab(kernarg_slab_, kernarg_slab_bytes_);
        });
    } else {
        flush_vram_kernarg_slab(kernarg_slab_, kernarg_slab_bytes_);
    }
}

EmitResult HsaReplayQueue::emit_batch(const AqlReplayPlan& plan) noexcept {
    EmitResult res{};
    if (queue_ == nullptr) {
        res.error = "HsaReplayQueue not initialized";
        return res;
    }
    std::string gate_err;
    if (!lifecycle_.can_submit(&gate_err)) {
        res.error = lifecycle_.is_poisoned()
                        ? "HsaReplayQueue poisoned after timeout; refusing further submissions"
                        : "prior batch has not completed; refusing to overwrite kernarg/signal";
        return res;
    }
    flush_kernarg_slab_for_submit(); // Wave-152-B: single-sourced (zero dirty args => zero PCIe BAR flushes)
    RingView view{};
    view.base_address = static_cast<uint8_t*>(queue_->base_address);
    view.capacity = queue_->size;
    view.load_read_index = [q = queue_]() { return hsa_queue_load_read_index_scacquire(q); };
    view.load_write_index = [q = queue_]() { return hsa_queue_load_write_index_relaxed(q); };
    view.store_write_index_release = [q = queue_](uint64_t v) { hsa_queue_store_write_index_screlease(q, v); };
    view.ring_doorbell_release = [q = queue_](uint64_t v) {
        hsa_signal_store_screlease(q->doorbell_signal, static_cast<hsa_signal_value_t>(v));
    };
    view.cached_read_index = &cached_read_index_;
    res = AqlRingEmitter::emit_batch(view, plan);
    if (res.ok) {
        lifecycle_.mark_submitted();
    }
    return res;
}

bool HsaReplayQueue::wait_completion(uint64_t timeout_ns,
                                     hsa_signal_value_t expected,
                                     std::string* err) noexcept {
    if (completion_signal_.handle == 0) {
        set_err(err, "completion signal not initialized");
        return false;
    }
    return lifecycle_.wait_until_deadline(
        timeout_ns,
        timestamp_freq_hz_,
        static_cast<int64_t>(expected),
        []() { return query_hsa_timestamp_ticks(); },
        [this, expected](uint64_t wait_ticks) {
            return static_cast<int64_t>(hsa_signal_wait_scacquire(
                completion_signal_, HSA_SIGNAL_CONDITION_EQ, expected, wait_ticks, HSA_WAIT_STATE_BLOCKED));
        },
        [this]() {
            if (queue_ != nullptr) (void)hsa_queue_inactivate(queue_);
        },
        err);
}

bool HsaReplayQueue::wait_completion_adaptive(aql2_w81::GraphKind kind,
                                              uint64_t timeout_ns,
                                              hsa_signal_value_t expected,
                                              std::string* err) noexcept {
    if (completion_signal_.handle == 0) {
        set_err(err, "completion signal not initialized");
        return false;
    }
    if (expected != 0) {
        return wait_completion(timeout_ns, expected, err);
    }
    // Wave-151-A: avoid 7 ms /dev/kfd BLOCKED sleep on BatchDecode when NEFON_B4_AQL2_ASYNC_SUBMIT=1.
    if (kind == aql2_w81::GraphKind::BatchDecode && w151a::aql2_async_submit_enabled()) {
        const bool ok = w151a::wait_batch_decode_no_blocked_sleep(
            timeout_ns,
            timestamp_freq_hz_,
            []() noexcept { return query_hsa_timestamp_ticks(); },
            [this](uint64_t spin_ticks) noexcept {
                return static_cast<int64_t>(hsa_signal_wait_scacquire(
                    completion_signal_, HSA_SIGNAL_CONDITION_LT, 1, spin_ticks, HSA_WAIT_STATE_ACTIVE));
            },
            [](uint64_t sleep_ns) noexcept { w151a::default_micro_yield_ns(sleep_ns); },
            [this]() noexcept {
                lifecycle_.mark_poisoned();
                if (queue_ != nullptr) (void)hsa_queue_inactivate(queue_);
            },
            nullptr,
            w152b::resolve_batch_decode_wait_config()); // Wave-152-B: NEFON_B4_AQL2_TURBO_SPIN_US (400 us pure spin)
        if (ok) {
            lifecycle_.mark_completed();
        } else {
            lifecycle_.mark_poisoned();
            set_err(err, "HSA BatchDecode async completion signal timeout (queue poisoned)");
        }
        return ok;
    }
    const bool ok = adaptive_wait_.wait_lt_one(
        kind,
        timeout_ns,
        timestamp_freq_hz_,
        []() { return query_hsa_timestamp_ticks(); },
        [this](uint64_t wait_ticks, aql2_w81::WaitState st) {
            const hsa_wait_state_t hsa_st =
                (st == aql2_w81::WaitState::Active) ? HSA_WAIT_STATE_ACTIVE : HSA_WAIT_STATE_BLOCKED;
            return static_cast<int64_t>(hsa_signal_wait_scacquire(
                completion_signal_, HSA_SIGNAL_CONDITION_LT, 1, wait_ticks, hsa_st));
        },
        [this]() {
            lifecycle_.mark_poisoned();
            if (queue_ != nullptr) (void)hsa_queue_inactivate(queue_);
        },
        err);
    if (ok) {
        lifecycle_.mark_completed();
    } else {
        lifecycle_.mark_poisoned();
    }
    return ok;
}

ReplayOutcome HsaReplayQueue::replay_sync_pooled_ex(AqlReplayPlan& plan,
                                                       aql2_w81::GraphKind kind,
                                                       uint64_t timeout_ns,
                                                       std::string* err) noexcept {
    if (!use_shared_queue_pool_ || kernarg_slab_ == nullptr || !matched_pci_.valid) {
        set_err(err, "replay_sync_pooled: pooled mode not initialized");
        return ReplayOutcome::NotSubmitted;
    }
    if (lifecycle_.is_poisoned() || pool_quarantined_) {
        set_err(err, "replay_sync_pooled: session/pool poisoned from prior unquiesced submit");
        return ReplayOutcome::SubmittedUnknown;
    }
    const aql2_w81::SharedQueueKey key{
        matched_pci_.domain, matched_pci_.bus, matched_pci_.device, matched_pci_.function};
    auto lease = shared_replay_queue_pool().acquire(key, std::max(min_ring_capacity_, plan.required_ring_capacity), err);
    if (!lease) {
        return ReplayOutcome::NotSubmitted;
    }
    auto* q = static_cast<hsa_queue_t*>(lease->handle);
    hsa_signal_t sig{lease->signal_handle};
    if (q == nullptr || sig.handle == 0u) {
        lease.mark_poisoned();
        set_err(err, "replay_sync_pooled: invalid leased queue or signal");
        return ReplayOutcome::NotSubmitted;
    }
    if (lease->queue_uid != last_pooled_queue_uid_) {
        plan.bind_completion_signal(sig.handle);
        last_pooled_queue_uid_ = lease->queue_uid;
    }
    hsa_signal_silent_store_relaxed(sig, 1);
    std::atomic_thread_fence(std::memory_order_release);

    flush_kernarg_slab_for_submit(); // Wave-152-B: single-sourced (zero dirty args => zero PCIe BAR flushes)

    RingView view{};
    view.base_address = static_cast<uint8_t*>(q->base_address);
    view.capacity = q->size;
    view.load_read_index = [q]() { return hsa_queue_load_read_index_scacquire(q); };
    view.load_write_index = [q]() { return hsa_queue_load_write_index_relaxed(q); };
    view.store_write_index_release = [q](uint64_t v) { hsa_queue_store_write_index_screlease(q, v); };
    view.ring_doorbell_release = [q](uint64_t v) {
        hsa_signal_store_screlease(q->doorbell_signal, static_cast<hsa_signal_value_t>(v));
    };
    view.cached_read_index = &lease->cached_read_index;
    const EmitResult er = AqlRingEmitter::emit_batch(view, plan);
    if (!er.ok) {
        const ReplayOutcome fail_kind = classify_emit_failure(er.packets_emitted, er.doorbell_rings);
        set_err(err, er.error);
        if (fail_kind == ReplayOutcome::SubmittedUnknown) {
            active_pooled_queue_uid_ = lease->queue_uid;
            pool_quarantined_ = true;
            lease.mark_poisoned();
            lifecycle_.mark_submitted();
            lifecycle_.mark_poisoned();
        }
        return fail_kind;
    }
    active_pooled_queue_uid_ = lease->queue_uid;
    lease.mark_submitted();
    lifecycle_.mark_submitted();

    bool wait_ok = false;
    const uint64_t freq_hz = (lease->timestamp_freq_hz != 0u) ? lease->timestamp_freq_hz : timestamp_freq_hz_;
    if (use_adaptive_wait_) {
        wait_ok = adaptive_wait_.wait_lt_one(
            kind,
            timeout_ns,
            freq_hz,
            []() { return query_hsa_timestamp_ticks(); },
            [sig](uint64_t wait_ticks, aql2_w81::WaitState st) {
                const hsa_wait_state_t hsa_st =
                    (st == aql2_w81::WaitState::Active) ? HSA_WAIT_STATE_ACTIVE : HSA_WAIT_STATE_BLOCKED;
                return static_cast<int64_t>(hsa_signal_wait_scacquire(
                    sig, HSA_SIGNAL_CONDITION_LT, 1, wait_ticks, hsa_st));
            },
            [q, &lease, this]() {
                pool_quarantined_ = true;
                lease.mark_poisoned();
                lifecycle_.mark_poisoned();
                (void)hsa_queue_inactivate(q);
            },
            err);
    } else {
        QueueLifecycleGuard step_guard{};
        step_guard.mark_submitted();
        wait_ok = step_guard.wait_until_deadline(
            timeout_ns,
            freq_hz,
            0,
            []() { return query_hsa_timestamp_ticks(); },
            [sig](uint64_t wait_ticks) {
                return static_cast<int64_t>(hsa_signal_wait_scacquire(
                    sig, HSA_SIGNAL_CONDITION_EQ, 0, wait_ticks, HSA_WAIT_STATE_BLOCKED));
            },
            [q, &lease, this]() {
                pool_quarantined_ = true;
                lease.mark_poisoned();
                lifecycle_.mark_poisoned();
                (void)hsa_queue_inactivate(q);
            },
            err);
    }
    if (wait_ok) {
        active_pooled_queue_uid_ = 0u;
        lease.mark_completed();
        lifecycle_.mark_completed();
        return ReplayOutcome::Completed;
    }
    pool_quarantined_ = true;
    lease.mark_poisoned();
    lifecycle_.mark_poisoned();
    return ReplayOutcome::SubmittedUnknown;
}

bool HsaReplayQueue::replay_sync_pooled(AqlReplayPlan& plan,
                                        aql2_w81::GraphKind kind,
                                        uint64_t timeout_ns,
                                        std::string* err) noexcept {
    return replay_sync_pooled_ex(plan, kind, timeout_ns, err) == ReplayOutcome::Completed;
}

ReplayOutcome HsaReplayQueue::submit_async_ex(AqlReplayPlan& plan,
                                              aql2_w81::GraphKind kind,
                                              uint64_t timeout_ns,
                                              std::string* err) noexcept {
    // 1-step pipelining: drain any prior in-flight step before overwriting ring/signal.
    if (async_pending_) {
        const ReplayOutcome prev = wait_pending_completion_ex(pending_kind_, pending_timeout_ns_, err);
        if (prev != ReplayOutcome::Completed) {
            return ReplayOutcome::SubmittedUnknown;
        }
    }
    if (use_shared_queue_pool_) {
        if (kernarg_slab_ == nullptr || !matched_pci_.valid) {
            set_err(err, "submit_async_ex: pooled mode not initialized");
            return ReplayOutcome::NotSubmitted;
        }
        if (lifecycle_.is_poisoned() || pool_quarantined_) {
            set_err(err, "submit_async_ex: session/pool poisoned from prior unquiesced submit");
            return ReplayOutcome::SubmittedUnknown;
        }
        const aql2_w81::SharedQueueKey key{
            matched_pci_.domain, matched_pci_.bus, matched_pci_.device, matched_pci_.function};
        auto lease = shared_replay_queue_pool().acquire(
            key, std::max(min_ring_capacity_, plan.required_ring_capacity), err);
        if (!lease) {
            return ReplayOutcome::NotSubmitted;
        }
        auto* q = static_cast<hsa_queue_t*>(lease->handle);
        hsa_signal_t sig{lease->signal_handle};
        if (q == nullptr || sig.handle == 0u) {
            lease.mark_poisoned();
            set_err(err, "submit_async_ex: invalid leased queue or signal");
            return ReplayOutcome::NotSubmitted;
        }
        if (lease->queue_uid != last_pooled_queue_uid_) {
            plan.bind_completion_signal(sig.handle);
            last_pooled_queue_uid_ = lease->queue_uid;
        }
        hsa_signal_silent_store_relaxed(sig, 1);
        std::atomic_thread_fence(std::memory_order_release);

        flush_kernarg_slab_for_submit(); // Wave-152-B: single-sourced (zero dirty args => zero PCIe BAR flushes)

        RingView view{};
        view.base_address = static_cast<uint8_t*>(q->base_address);
        view.capacity = q->size;
        view.load_read_index = [q]() { return hsa_queue_load_read_index_scacquire(q); };
        view.load_write_index = [q]() { return hsa_queue_load_write_index_relaxed(q); };
        view.store_write_index_release = [q](uint64_t v) { hsa_queue_store_write_index_screlease(q, v); };
        view.ring_doorbell_release = [q](uint64_t v) {
            hsa_signal_store_screlease(q->doorbell_signal, static_cast<hsa_signal_value_t>(v));
        };
        view.cached_read_index = &lease->cached_read_index;
        const EmitResult er = AqlRingEmitter::emit_batch(view, plan);
        if (!er.ok) {
            const ReplayOutcome fail_kind = classify_emit_failure(er.packets_emitted, er.doorbell_rings);
            set_err(err, er.error);
            if (fail_kind == ReplayOutcome::SubmittedUnknown) {
                active_pooled_queue_uid_ = lease->queue_uid;
                pool_quarantined_ = true;
                lease.mark_poisoned();
                lifecycle_.mark_submitted();
                lifecycle_.mark_poisoned();
            }
            return fail_kind;
        }
        active_pooled_queue_uid_ = lease->queue_uid;
        lease.mark_submitted();
        lifecycle_.mark_submitted();
        pending_lease_ = std::make_unique<PooledLeaseHolder>(std::move(lease));
        pending_kind_ = kind;
        pending_timeout_ns_ = timeout_ns;
        async_pending_ = true;
        return ReplayOutcome::Completed;
    }

    if (lifecycle_.is_poisoned()) {
        set_err(err, "submit_async_ex: replay queue poisoned after prior unquiesced submit");
        return ReplayOutcome::SubmittedUnknown;
    }
    if (!reset_completion_signal(1, err)) {
        return lifecycle_.is_poisoned() ? ReplayOutcome::SubmittedUnknown : ReplayOutcome::NotSubmitted;
    }
    const auto res = emit_batch(plan);
    if (!res.ok) {
        set_err(err, res.error);
        const ReplayOutcome fail_kind = classify_emit_failure(res.packets_emitted, res.doorbell_rings);
        if (fail_kind == ReplayOutcome::SubmittedUnknown) {
            lifecycle_.mark_poisoned();
        }
        return fail_kind;
    }
    pending_kind_ = kind;
    pending_timeout_ns_ = timeout_ns;
    async_pending_ = true;
    return ReplayOutcome::Completed;
}

ReplayOutcome HsaReplayQueue::wait_pending_completion_ex(aql2_w81::GraphKind kind,
                                                         uint64_t timeout_ns,
                                                         std::string* err) noexcept {
    if (!async_pending_) {
        return lifecycle_.is_poisoned() ? ReplayOutcome::SubmittedUnknown : ReplayOutcome::Completed;
    }
    const uint64_t eff_timeout_ns = (timeout_ns == 0u) ? pending_timeout_ns_ : timeout_ns;
    const bool use_no_blocked_sleep =
        (kind == aql2_w81::GraphKind::BatchDecode) && w151a::aql2_async_submit_enabled();

    if (pending_lease_ && pending_lease_->lease) {
        auto& lease = pending_lease_->lease;
        auto* q = static_cast<hsa_queue_t*>(lease->handle);
        hsa_signal_t sig{lease->signal_handle};
        const uint64_t freq_hz = (lease->timestamp_freq_hz != 0u) ? lease->timestamp_freq_hz : timestamp_freq_hz_;
        bool wait_ok = false;
        if (use_no_blocked_sleep) {
            wait_ok = w151a::wait_batch_decode_no_blocked_sleep(
                eff_timeout_ns,
                freq_hz,
                []() noexcept { return query_hsa_timestamp_ticks(); },
                [sig](uint64_t spin_ticks) noexcept {
                    return static_cast<int64_t>(hsa_signal_wait_scacquire(
                        sig, HSA_SIGNAL_CONDITION_LT, 1, spin_ticks, HSA_WAIT_STATE_ACTIVE));
                },
                [](uint64_t sleep_ns) noexcept { w151a::default_micro_yield_ns(sleep_ns); },
                [q, &lease, this]() noexcept {
                    pool_quarantined_ = true;
                    lease.mark_poisoned();
                    lifecycle_.mark_poisoned();
                    if (q != nullptr) (void)hsa_queue_inactivate(q);
                },
                nullptr,
                w152b::resolve_batch_decode_wait_config()); // Wave-152-B: NEFON_B4_AQL2_TURBO_SPIN_US (400 us pure spin)
            if (!wait_ok) {
                set_err(err, "HSA BatchDecode pooled async completion timeout (queue poisoned)");
            }
        } else if (use_adaptive_wait_) {
            wait_ok = adaptive_wait_.wait_lt_one(
                kind,
                eff_timeout_ns,
                freq_hz,
                []() { return query_hsa_timestamp_ticks(); },
                [sig](uint64_t wait_ticks, aql2_w81::WaitState st) {
                    const hsa_wait_state_t hsa_st =
                        (st == aql2_w81::WaitState::Active) ? HSA_WAIT_STATE_ACTIVE : HSA_WAIT_STATE_BLOCKED;
                    return static_cast<int64_t>(hsa_signal_wait_scacquire(
                        sig, HSA_SIGNAL_CONDITION_LT, 1, wait_ticks, hsa_st));
                },
                [q, &lease, this]() {
                    pool_quarantined_ = true;
                    lease.mark_poisoned();
                    lifecycle_.mark_poisoned();
                    if (q != nullptr) (void)hsa_queue_inactivate(q);
                },
                err);
        } else {
            QueueLifecycleGuard step_guard{};
            step_guard.mark_submitted();
            wait_ok = step_guard.wait_until_deadline(
                eff_timeout_ns,
                freq_hz,
                0,
                []() { return query_hsa_timestamp_ticks(); },
                [sig](uint64_t wait_ticks) {
                    return static_cast<int64_t>(hsa_signal_wait_scacquire(
                        sig, HSA_SIGNAL_CONDITION_EQ, 0, wait_ticks, HSA_WAIT_STATE_BLOCKED));
                },
                [q, &lease, this]() {
                    pool_quarantined_ = true;
                    lease.mark_poisoned();
                    lifecycle_.mark_poisoned();
                    if (q != nullptr) (void)hsa_queue_inactivate(q);
                },
                err);
        }
        async_pending_ = false;
        if (wait_ok) {
            active_pooled_queue_uid_ = 0u;
            lease.mark_completed();
            lifecycle_.mark_completed();
            pending_lease_.reset();
            return ReplayOutcome::Completed;
        }
        pool_quarantined_ = true;
        lease.mark_poisoned();
        lifecycle_.mark_poisoned();
        pending_lease_.reset();
        return ReplayOutcome::SubmittedUnknown;
    }

    bool wait_ok = false;
    if (use_no_blocked_sleep) {
        if (completion_signal_.handle == 0) {
            async_pending_ = false;
            lifecycle_.mark_poisoned();
            set_err(err, "completion signal not initialized during async wait");
            return ReplayOutcome::SubmittedUnknown;
        }
        wait_ok = w151a::wait_batch_decode_no_blocked_sleep(
            eff_timeout_ns,
            timestamp_freq_hz_,
            []() noexcept { return query_hsa_timestamp_ticks(); },
            [this](uint64_t spin_ticks) noexcept {
                return static_cast<int64_t>(hsa_signal_wait_scacquire(
                    completion_signal_, HSA_SIGNAL_CONDITION_LT, 1, spin_ticks, HSA_WAIT_STATE_ACTIVE));
            },
            [](uint64_t sleep_ns) noexcept { w151a::default_micro_yield_ns(sleep_ns); },
            [this]() noexcept {
                lifecycle_.mark_poisoned();
                if (queue_ != nullptr) (void)hsa_queue_inactivate(queue_);
            },
            nullptr,
            w152b::resolve_batch_decode_wait_config()); // Wave-152-B: NEFON_B4_AQL2_TURBO_SPIN_US (400 us pure spin)
        if (wait_ok) {
            lifecycle_.mark_completed();
        } else {
            lifecycle_.mark_poisoned();
            set_err(err, "HSA BatchDecode async completion timeout (queue poisoned)");
        }
    } else {
        wait_ok = use_adaptive_wait_
                      ? wait_completion_adaptive(kind, eff_timeout_ns, 0, err)
                      : wait_completion(eff_timeout_ns, 0, err);
    }
    async_pending_ = false;
    return wait_ok ? ReplayOutcome::Completed : ReplayOutcome::SubmittedUnknown;
}

// ============================================================================
// HsaDualReplayQueue (2 HOST-ring queues + 1 shared VRAM kernarg slab)
// ============================================================================
HsaDualReplayQueue::~HsaDualReplayQueue() {
    destroy();
}

bool HsaDualReplayQueue::init(uint32_t min_ring_capacity_q0,
                              uint32_t min_ring_capacity_q1,
                              size_t kernarg_slab_bytes,
                              uint32_t sync_signal_count,
                              std::string* err,
                              const PciBdf* target_pci,
                              const ReplayQueueOptions& options) {
    destroy();
    const auto support = detect_amdkfd_replay_support();
    if (!support.supported) {
        set_err(err, support.reason);
        return false;
    }
    if (options.enforce_host_ring_only && env_flag_set_nonzero("HSA_ALLOCATE_QUEUE_DEV_MEM")) {
        set_err(err, "HSA_ALLOCATE_QUEUE_DEV_MEM is set; 2-queue AQL requires HOST rings on gfx1100");
        return false;
    }
    if (hsa_init() != HSA_STATUS_SUCCESS) {
        set_err(err, "hsa_init failed");
        return false;
    }
    hsa_initialized_by_us_ = true;

    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &timestamp_freq_hz_) != HSA_STATUS_SUCCESS ||
        timestamp_freq_hz_ == 0u) {
        set_err(err, "failed to query HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY");
        destroy();
        return false;
    }
    AgentSearchState search{};
    search.target_pci = target_pci;
    if (hsa_iterate_agents(find_agents_cb, &search) != HSA_STATUS_SUCCESS || !search.found_gpu || !search.found_cpu) {
        set_err(err, "failed to locate HSA GPU/CPU agents for 2-queue replay");
        destroy();
        return false;
    }
    gpu_agent_ = search.gpu;
    matched_pci_ = search.matched_pci;
    if (hsa_amd_agent_iterate_memory_pools(search.cpu, find_kernarg_pool_cb, &search) != HSA_STATUS_SUCCESS ||
        !search.found_kernarg) {
        set_err(err, "failed to locate HSA KERNARG_INIT memory pool");
        destroy();
        return false;
    }
    kernarg_pool_ = search.kernarg_pool;

    uint32_t q_min = 0, q_max = 0;
    if (hsa_agent_get_info(gpu_agent_, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &q_min) != HSA_STATUS_SUCCESS ||
        hsa_agent_get_info(gpu_agent_, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &q_max) != HSA_STATUS_SUCCESS) {
        set_err(err, "failed to query GPU queue size limits");
        destroy();
        return false;
    }
    const uint32_t sz0 = next_pow2_u32(std::max(min_ring_capacity_q0, q_min));
    const uint32_t sz1 = next_pow2_u32(std::max(min_ring_capacity_q1, q_min));
    if (sz0 == 0u || sz0 > q_max || sz1 == 0u || sz1 > q_max) {
        set_err(err, "requested 2-queue ring capacity exceeds agent limits");
        destroy();
        return false;
    }

    if (hsa_queue_create(gpu_agent_, sz0, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                         std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                         &q_main_) != HSA_STATUS_SUCCESS ||
        q_main_ == nullptr ||
        hsa_queue_create(gpu_agent_, sz1, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                         std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                         &q_aux_) != HSA_STATUS_SUCCESS ||
        q_aux_ == nullptr) {
        set_err(err, "hsa_queue_create failed for 2-queue pair");
        destroy();
        return false;
    }

    uint64_t alloc_bytes = 0u;
    if (!checked_align_up_u64(std::max<uint64_t>(64u, static_cast<uint64_t>(kernarg_slab_bytes)), 64u, &alloc_bytes)) {
        set_err(err, "kernarg_slab_bytes alignment overflow");
        destroy();
        return false;
    }
    if (options.kernargs_in_vram) {
        VramPoolSearch vsearch{};
        vsearch.cpu = search.cpu;
        if (hsa_amd_agent_iterate_memory_pools(gpu_agent_, find_vram_pool_cb, &vsearch) == HSA_STATUS_SUCCESS &&
            vsearch.pool.handle != 0u) {
            void* vram_slab = nullptr;
            const hsa_status_t vst =
                hsa_amd_memory_pool_allocate(vsearch.pool, static_cast<size_t>(alloc_bytes), 0, &vram_slab);
            if (vst == HSA_STATUS_SUCCESS && vram_slab != nullptr) {
                const hsa_agent_t vram_users[2] = {gpu_agent_, search.cpu};
                if (hsa_amd_agents_allow_access(2u, vram_users, nullptr, vram_slab) == HSA_STATUS_SUCCESS) {
                    kernarg_pool_ = vsearch.pool;
                    kernarg_slab_ = vram_slab;
                    kernargs_in_vram_ = true;
                } else {
                    (void)hsa_amd_memory_pool_free(vram_slab);
                    std::fprintf(stderr,
                                 "[aql_replay][WARN] VRAM shared kernarg allow_access failed (%zu B); falling back to host KERNARG_INIT pool\n",
                                 static_cast<size_t>(alloc_bytes));
                }
            } else {
                std::fprintf(stderr,
                             "[aql_replay][WARN] VRAM shared kernarg pool allocate failed (status=%d, %zu B); falling back to host KERNARG_INIT pool\n",
                             static_cast<int>(vst), static_cast<size_t>(alloc_bytes));
            }
        }
    }
    if (kernarg_slab_ == nullptr) {
        kernarg_pool_ = search.kernarg_pool;
        kernargs_in_vram_ = false;
        if (hsa_amd_memory_pool_allocate(kernarg_pool_, static_cast<size_t>(alloc_bytes), 0, &kernarg_slab_) !=
                HSA_STATUS_SUCCESS ||
            kernarg_slab_ == nullptr) {
            set_err(err, "hsa_amd_memory_pool_allocate(shared kernarg slab) failed");
            destroy();
            return false;
        }
        const hsa_agent_t users[1] = {gpu_agent_};
        if (hsa_amd_agents_allow_access(1u, users, nullptr, kernarg_slab_) != HSA_STATUS_SUCCESS) {
            set_err(err, "hsa_amd_agents_allow_access(shared kernarg slab) failed");
            destroy();
            return false;
        }
    }
    std::memset(kernarg_slab_, 0, static_cast<size_t>(alloc_bytes));
    kernarg_slab_bytes_ = static_cast<size_t>(alloc_bytes);
    skip_clean_kernarg_flush_ = options.skip_clean_kernarg_flush;
    use_adaptive_wait_ = options.use_adaptive_wait;
    cached_read_index_main_ = 0u;
    cached_read_index_aux_ = 0u;
    kernarg_flush_.mark_dirty();

    sync_signals_.reserve(sync_signal_count);
    sync_handles_.reserve(sync_signal_count);
    for (uint32_t i = 0; i < sync_signal_count; ++i) {
        hsa_signal_t sig{};
        if (hsa_signal_create(1, 0, nullptr, &sig) != HSA_STATUS_SUCCESS) {
            set_err(err, "hsa_signal_create(sync) failed");
            destroy();
            return false;
        }
        sync_signals_.push_back(sig);
        sync_handles_.push_back(sig.handle);
    }
    if (hsa_signal_create(1, 0, nullptr, &master_signal_) != HSA_STATUS_SUCCESS) {
        set_err(err, "hsa_signal_create(master) failed");
        destroy();
        return false;
    }
    lifecycle_.reset_for_init();
    return true;
}

void HsaDualReplayQueue::destroy() noexcept {
    // Wave-151-A: drain any deferred async submission BEFORE tearing down queues/signals/slab.
    if (async_pending_ && !lifecycle_.is_poisoned()) {
        (void)wait_pending_completion_ex(pending_kind_, pending_timeout_ns_, nullptr);
    }
    async_pending_ = false;

    bool q_quiesced = false;
    const bool safe_to_free = lifecycle_.prepare_safe_teardown(
        kDefaultWaitTimeoutNs,
        [this](uint64_t timeout_ns) { return wait_completion(timeout_ns, 0, nullptr); },
        [this, &q_quiesced]() {
            const bool was_poisoned = lifecycle_.is_poisoned();
            const bool any_hw = (q_aux_ != nullptr || q_main_ != nullptr);
            if (!any_hw) {
                q_quiesced = evaluate_teardown_quiesce(
                    /*is_shared_pool=*/false,
                    was_poisoned,
                    lifecycle_.is_awaiting_completion(),
                    /*pool_quarantined=*/false,
                    /*hw_queue_present=*/false,
                    /*hw_read_eq_write=*/false,
                    /*completion_sig_done=*/false);
                return q_quiesced;
            }
            bool all_eq = true;
            auto check_and_inactivate = [&](hsa_queue_t* q) {
                if (q == nullptr) return;
                (void)hsa_queue_inactivate(q);
                const uint64_t r = hsa_queue_load_read_index_scacquire(q);
                const uint64_t w = hsa_queue_load_write_index_relaxed(q);
                all_eq = all_eq && (r == w);
            };
            check_and_inactivate(q_aux_);
            check_and_inactivate(q_main_);
            const bool sig_done = (master_signal_.handle != 0) &&
                                  (hsa_signal_load_scacquire(master_signal_) == 0);
            q_quiesced = evaluate_teardown_quiesce(
                /*is_shared_pool=*/false,
                was_poisoned,
                lifecycle_.is_awaiting_completion(),
                /*pool_quarantined=*/false,
                /*hw_queue_present=*/true,
                /*hw_read_eq_write=*/all_eq,
                /*completion_sig_done=*/sig_done);
            if (was_poisoned && !q_quiesced) {
                q_aux_ = nullptr;
                q_main_ = nullptr;
                return false;
            }
            bool ok = true;
            auto destroy_q = [&](hsa_queue_t*& q) {
                if (q == nullptr) return;
                if (hsa_queue_destroy(q) != HSA_STATUS_SUCCESS) ok = false;
                q = nullptr;
            };
            destroy_q(q_aux_);
            destroy_q(q_main_);
            return ok;
        },
        [&q_quiesced]() { return q_quiesced; });

    if (safe_to_free) {
        for (auto& sig : sync_signals_) {
            if (sig.handle != 0) {
                hsa_signal_destroy(sig);
                sig.handle = 0;
            }
        }
        if (master_signal_.handle != 0) {
            hsa_signal_destroy(master_signal_);
            master_signal_.handle = 0;
        }
        if (kernarg_slab_ != nullptr) {
            hsa_amd_memory_pool_free(kernarg_slab_);
            kernarg_slab_ = nullptr;
            kernarg_slab_bytes_ = 0;
        }
    } else {
        unquiesced_leaked_ = true;
        std::fprintf(stderr,
                     "[aql_replay] WARNING: 2-queue pair did not cleanly quiesce/destroy; quarantining signals/slab to prevent UAF\n");
        master_signal_.handle = 0;
        kernarg_slab_ = nullptr;
        kernarg_slab_bytes_ = 0;
    }
    sync_signals_.clear();
    sync_handles_.clear();
    kernargs_in_vram_ = false;
    skip_clean_kernarg_flush_ = false;
    use_adaptive_wait_ = false;
    cached_read_index_main_ = 0u;
    cached_read_index_aux_ = 0u;
    timestamp_freq_hz_ = 0;
    matched_pci_ = PciBdf{};
    if (hsa_initialized_by_us_ && safe_to_free) {
        hsa_shut_down();
        hsa_initialized_by_us_ = false;
    }
}

bool HsaDualReplayQueue::reset_signals(std::string* err) noexcept {
    if (!lifecycle_.can_reset_signal(err)) return false;
    if (master_signal_.handle == 0) {
        set_err(err, "2-queue master signal not initialized");
        return false;
    }
    // Safe: lifecycle_.can_reset_signal() guarantees no prior dual batch is in flight and no waiter
    // is blocked on sync_signals_ or master_signal_. Silent relaxed stores skip per-signal waiter
    // checks across up to 1024 sync signals; one release fence orders all resets before emit_dual_batch().
    for (auto sig : sync_signals_) {
        hsa_signal_silent_store_relaxed(sig, 1);
    }
    hsa_signal_silent_store_relaxed(master_signal_, 1);
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

// Wave-152-B: see HsaReplayQueue::flush_kernarg_slab_for_submit (identical decision table, shared slab).
void HsaDualReplayQueue::flush_kernarg_slab_for_submit() noexcept {
    if (!kernargs_in_vram_) return;
    if (skip_clean_kernarg_flush_) {
        kernarg_flush_.flush_if_dirty([this]() {
            flush_vram_kernarg_slab(kernarg_slab_, kernarg_slab_bytes_);
        });
    } else {
        flush_vram_kernarg_slab(kernarg_slab_, kernarg_slab_bytes_);
    }
}

DualEmitResult HsaDualReplayQueue::emit_dual_batch(const AqlDualQueuePlan& plan) noexcept {
    DualEmitResult res{};
    if (q_main_ == nullptr || q_aux_ == nullptr) {
        res.error = "HsaDualReplayQueue not initialized";
        return res;
    }
    std::string gate_err;
    if (!lifecycle_.can_submit(&gate_err)) {
        res.error = lifecycle_.is_poisoned()
                        ? "HsaDualReplayQueue poisoned after timeout"
                        : "prior dual batch has not completed";
        return res;
    }
    flush_kernarg_slab_for_submit(); // Wave-152-B: single-sourced (zero dirty args => zero PCIe BAR flushes)
    const auto make_view = [](hsa_queue_t* q, uint64_t* cached_r) {
        RingView v{};
        v.base_address = static_cast<uint8_t*>(q->base_address);
        v.capacity = q->size;
        v.load_read_index = [q]() { return hsa_queue_load_read_index_scacquire(q); };
        v.load_write_index = [q]() { return hsa_queue_load_write_index_relaxed(q); };
        v.store_write_index_release = [q](uint64_t x) { hsa_queue_store_write_index_screlease(q, x); };
        v.ring_doorbell_release = [q](uint64_t x) {
            hsa_signal_store_screlease(q->doorbell_signal, static_cast<hsa_signal_value_t>(x));
        };
        v.cached_read_index = cached_r;
        return v;
    };
    res = AqlDualRingEmitter::emit_dual_batch(
        make_view(q_main_, &cached_read_index_main_),
        make_view(q_aux_, &cached_read_index_aux_),
        plan);
    if (res.ok) {
        lifecycle_.mark_submitted();
    }
    return res;
}

bool HsaDualReplayQueue::wait_completion(uint64_t timeout_ns,
                                         hsa_signal_value_t expected,
                                         std::string* err) noexcept {
    if (master_signal_.handle == 0) {
        set_err(err, "2-queue master signal not initialized");
        return false;
    }
    return lifecycle_.wait_until_deadline(
        timeout_ns,
        timestamp_freq_hz_,
        static_cast<int64_t>(expected),
        []() { return query_hsa_timestamp_ticks(); },
        [this, expected](uint64_t wait_ticks) {
            return static_cast<int64_t>(hsa_signal_wait_scacquire(
                master_signal_, HSA_SIGNAL_CONDITION_EQ, expected, wait_ticks, HSA_WAIT_STATE_BLOCKED));
        },
        [this]() {
            if (q_aux_ != nullptr) (void)hsa_queue_inactivate(q_aux_);
            if (q_main_ != nullptr) (void)hsa_queue_inactivate(q_main_);
        },
        err);
}

bool HsaDualReplayQueue::wait_completion_adaptive(aql2_w81::GraphKind kind,
                                                  uint64_t timeout_ns,
                                                  hsa_signal_value_t expected,
                                                  std::string* err) noexcept {
    if (master_signal_.handle == 0) {
        set_err(err, "2-queue master signal not initialized");
        return false;
    }
    if (expected != 0) {
        return wait_completion(timeout_ns, expected, err);
    }
    // Wave-151-A: avoid 7 ms /dev/kfd BLOCKED sleep on BatchDecode when NEFON_B4_AQL2_ASYNC_SUBMIT=1.
    if (kind == aql2_w81::GraphKind::BatchDecode && w151a::aql2_async_submit_enabled()) {
        const bool ok = w151a::wait_batch_decode_no_blocked_sleep(
            timeout_ns,
            timestamp_freq_hz_,
            []() noexcept { return query_hsa_timestamp_ticks(); },
            [this](uint64_t spin_ticks) noexcept {
                return static_cast<int64_t>(hsa_signal_wait_scacquire(
                    master_signal_, HSA_SIGNAL_CONDITION_LT, 1, spin_ticks, HSA_WAIT_STATE_ACTIVE));
            },
            [](uint64_t sleep_ns) noexcept { w151a::default_micro_yield_ns(sleep_ns); },
            [this]() noexcept {
                lifecycle_.mark_poisoned();
                if (q_aux_ != nullptr) (void)hsa_queue_inactivate(q_aux_);
                if (q_main_ != nullptr) (void)hsa_queue_inactivate(q_main_);
            },
            nullptr,
            w152b::resolve_batch_decode_wait_config()); // Wave-152-B: NEFON_B4_AQL2_TURBO_SPIN_US (400 us pure spin)
        if (ok) {
            lifecycle_.mark_completed();
        } else {
            lifecycle_.mark_poisoned();
            set_err(err, "HSA dual-queue BatchDecode async completion signal timeout (poisoned)");
        }
        return ok;
    }
    const bool ok = adaptive_wait_.wait_lt_one(
        kind,
        timeout_ns,
        timestamp_freq_hz_,
        []() { return query_hsa_timestamp_ticks(); },
        [this](uint64_t wait_ticks, aql2_w81::WaitState st) {
            const hsa_wait_state_t hsa_st =
                (st == aql2_w81::WaitState::Active) ? HSA_WAIT_STATE_ACTIVE : HSA_WAIT_STATE_BLOCKED;
            return static_cast<int64_t>(hsa_signal_wait_scacquire(
                master_signal_, HSA_SIGNAL_CONDITION_LT, 1, wait_ticks, hsa_st));
        },
        [this]() {
            lifecycle_.mark_poisoned();
            if (q_aux_ != nullptr) (void)hsa_queue_inactivate(q_aux_);
            if (q_main_ != nullptr) (void)hsa_queue_inactivate(q_main_);
        },
        err);
    if (ok) {
        lifecycle_.mark_completed();
    } else {
        lifecycle_.mark_poisoned();
    }
    return ok;
}

ReplayOutcome HsaDualReplayQueue::submit_async_ex(const AqlDualQueuePlan& plan,
                                                  aql2_w81::GraphKind kind,
                                                  uint64_t timeout_ns,
                                                  std::string* err) noexcept {
    if (async_pending_) {
        const ReplayOutcome prev = wait_pending_completion_ex(pending_kind_, pending_timeout_ns_, err);
        if (prev != ReplayOutcome::Completed) {
            return ReplayOutcome::SubmittedUnknown;
        }
    }
    if (lifecycle_.is_poisoned()) {
        set_err(err, "dual replay queue poisoned after prior unquiesced submit");
        return ReplayOutcome::SubmittedUnknown;
    }
    if (!reset_signals(err)) {
        return lifecycle_.is_poisoned() ? ReplayOutcome::SubmittedUnknown : ReplayOutcome::NotSubmitted;
    }
    const auto res = emit_dual_batch(plan);
    if (!res.ok) {
        set_err(err, res.error);
        const ReplayOutcome fail_kind = classify_emit_failure(
            res.q0.packets_emitted + res.q1.packets_emitted,
            res.q0.doorbell_rings + res.q1.doorbell_rings);
        if (fail_kind == ReplayOutcome::SubmittedUnknown) {
            lifecycle_.mark_poisoned();
        }
        return fail_kind;
    }
    pending_kind_ = kind;
    pending_timeout_ns_ = timeout_ns;
    async_pending_ = true;
    return ReplayOutcome::Completed;
}

ReplayOutcome HsaDualReplayQueue::wait_pending_completion_ex(aql2_w81::GraphKind kind,
                                                             uint64_t timeout_ns,
                                                             std::string* err) noexcept {
    if (!async_pending_) {
        return lifecycle_.is_poisoned() ? ReplayOutcome::SubmittedUnknown : ReplayOutcome::Completed;
    }
    const uint64_t eff_timeout_ns = (timeout_ns == 0u) ? pending_timeout_ns_ : timeout_ns;
    bool ok = false;
    if (kind == aql2_w81::GraphKind::BatchDecode && w151a::aql2_async_submit_enabled()) {
        if (master_signal_.handle == 0) {
            async_pending_ = false;
            lifecycle_.mark_poisoned();
            set_err(err, "2-queue master signal not initialized during async wait");
            return ReplayOutcome::SubmittedUnknown;
        }
        ok = w151a::wait_batch_decode_no_blocked_sleep(
            eff_timeout_ns,
            timestamp_freq_hz_,
            []() noexcept { return query_hsa_timestamp_ticks(); },
            [this](uint64_t spin_ticks) noexcept {
                return static_cast<int64_t>(hsa_signal_wait_scacquire(
                    master_signal_, HSA_SIGNAL_CONDITION_LT, 1, spin_ticks, HSA_WAIT_STATE_ACTIVE));
            },
            [](uint64_t sleep_ns) noexcept { w151a::default_micro_yield_ns(sleep_ns); },
            [this]() noexcept {
                lifecycle_.mark_poisoned();
                if (q_aux_ != nullptr) (void)hsa_queue_inactivate(q_aux_);
                if (q_main_ != nullptr) (void)hsa_queue_inactivate(q_main_);
            },
            nullptr,
            w152b::resolve_batch_decode_wait_config()); // Wave-152-B: NEFON_B4_AQL2_TURBO_SPIN_US (400 us pure spin)
        if (ok) {
            lifecycle_.mark_completed();
        } else {
            lifecycle_.mark_poisoned();
            set_err(err, "HSA dual-queue BatchDecode async completion timeout (poisoned)");
        }
    } else {
        ok = use_adaptive_wait_
                 ? wait_completion_adaptive(kind, eff_timeout_ns, 0, err)
                 : wait_completion(eff_timeout_ns, 0, err);
    }
    async_pending_ = false;
    return ok ? ReplayOutcome::Completed : ReplayOutcome::SubmittedUnknown;
}

// ============================================================================
// AqlReplaySession (Unified 1-call facade for Wave-77B nemochonk_engine.cu)
// ============================================================================
bool AqlReplaySession::init_catalog(hsa_agent_t gpu_agent, std::string* err) {
    return HsaCodeObjectCatalog::shared().ensure_initialized(gpu_agent, err);
}

bool AqlReplaySession::init_catalog_for_pci(const PciBdf* target_pci, std::string* err) {
    const auto support = detect_amdkfd_replay_support();
    if (!support.supported) {
        set_err(err, support.reason);
        return false;
    }
    if (hsa_init() != HSA_STATUS_SUCCESS) {
        set_err(err, "hsa_init failed while initializing code object catalog");
        return false;
    }
    AgentSearchState search{};
    search.target_pci = target_pci;
    const bool found =
        (hsa_iterate_agents(find_agents_cb, &search) == HSA_STATUS_SUCCESS) && search.found_gpu;
    if (!found) {
        hsa_shut_down();
        set_err(err, "failed to locate HSA GPU agent for code object catalog");
        return false;
    }
    // Reuse the process-wide shared catalog (~13.4 MiB flat) across all session builds instead of
    // rescanning all 8,905+ HSA symbols on every graph capture.
    const bool ok = HsaCodeObjectCatalog::shared().ensure_initialized(search.gpu, err);
    hsa_shut_down();
    return ok;
}

hf::any_order::KernargSnapshotFn AqlReplaySession::make_snapshot_fn(const Cov5PackOptions& opts) {
    return HsaCodeObjectCatalog::shared().make_snapshot_fn(opts);
}

bool AqlReplaySession::build_from_exported_plan(const hf::any_order::ExportedGraphPlan& exported,
                                                AqlReplayMode mode,
                                                const PciBdf* target_pci,
                                                std::string* err,
                                                const ReplayQueueOptions& queue_opts) {
    destroy();
    const auto support = detect_amdkfd_replay_support();
    const AqlReplayMode eff = resolve_effective_mode(mode, support);
    if (eff == AqlReplayMode::Off) {
        set_err(err, support.supported ? "AqlReplayMode::Off requested" : support.reason);
        return false;
    }

    DependencyDag dag{};
    if (!build_dag_from_exported_plan(exported, &dag, err)) {
        return false;
    }

    uint8_t eff_fence_opt = queue_opts.fence_opt_level;
    if (eff_fence_opt >= 2u && !target_gpu_is_gfx11(target_pci)) {
        std::fprintf(stderr,
                     "[aql_replay][WARN] fence_opt=%u requested on non-gfx11 GPU; clamping to 1\n",
                     static_cast<unsigned>(eff_fence_opt));
        eff_fence_opt = 1u;
    }

    if (eff == AqlReplayMode::Tier3DualQueue) {
        AqlDualQueueCompileOptions opts{};
        opts.one_acquire_per_wave = true;
        opts.allow_bank_remap = true;
        opts.fail_closed_on_unremappable_bank = true;
        opts.dedup_post_barrier_system_acquire = (eff_fence_opt >= 1u);
        opts.elide_gfx11_intra_agent_release = (eff_fence_opt >= 2u);
        opts.coarse_tail_mode = queue_opts.coarse_tail_mode;
        opts.min_ring_capacity = queue_opts.min_ring_capacity;
        if (queue_opts.coarse_tail_mode) {
            opts.max_cross_queue_signals = 2u;
        }
        AqlDualQueuePlan plan{};
        if (!compile_dual_queue_aql_template(dag, &plan, err, opts)) return false;
        if (opts.coarse_tail_mode && !verify_aql3_tail_plan_disjoint_and_coarse(dag, plan, err)) return false;
        if (!dual_queue_.init(plan.required_ring_capacity_q0, plan.required_ring_capacity_q1,
                              plan.slab.total_bytes, plan.total_sync_signals, err, target_pci, queue_opts)) {
            return false;
        }
        if (!plan.init_slab_defaults(dual_queue_.kernarg_slab(), dual_queue_.kernarg_slab_bytes(), dag, err) ||
            !plan.bind_kernarg_slab(reinterpret_cast<uint64_t>(dual_queue_.kernarg_slab()), err) ||
            !plan.bind_signals(dual_queue_.sync_signal_handles().data(), dual_queue_.sync_signal_handles().size(),
                               dual_queue_.master_completion_handle(), err)) {
            dual_queue_.destroy();
            return false;
        }
        dual_queue_.mark_kernarg_slab_dirty();
        dual_plan_ = std::move(plan);
        mode_ = AqlReplayMode::Tier3DualQueue;
        return true;
    }

    AqlCompileOptions opts{};
    opts.level_schedule = false; // ExportedGraphPlan is already level-sorted by graph_any_order!
    opts.one_acquire_per_wave = (eff == AqlReplayMode::Tier2Coalesced);
    opts.append_completion_barrier = true; // Astra P0-(a) dedicated SYSTEM completion barrier
    // Wave-81 P0 fix: automatically enforce 8-bank done_bank wave remapping for NEFON_AQL_REPLAY=2!
    opts.max_banks_per_wave = 8u;
    opts.allow_bank_remap = true;
    opts.fail_closed_on_unremappable_bank = true;
    opts.min_ring_capacity = queue_opts.min_ring_capacity;
    if (eff == AqlReplayMode::Tier2Coalesced) {
        opts.dedup_post_barrier_system_acquire = (eff_fence_opt >= 1u);
        opts.elide_gfx11_intra_agent_release = (eff_fence_opt >= 2u);
    }
    AqlReplayPlan plan{};
    if (!compile_aql_template(dag, eff, &plan, err, opts)) return false;
    if (!single_queue_.init(plan.required_ring_capacity, plan.slab.total_bytes, err, target_pci, queue_opts)) {
        return false;
    }
    if (!plan.init_slab_defaults(single_queue_.kernarg_slab(), single_queue_.kernarg_slab_bytes(), dag, err) ||
        !plan.bind_kernarg_slab(reinterpret_cast<uint64_t>(single_queue_.kernarg_slab()), err)) {
        single_queue_.destroy();
        return false;
    }
    single_queue_.mark_kernarg_slab_dirty();
    if (!single_queue_.uses_shared_queue_pool()) {
        plan.bind_completion_signal(single_queue_.completion_signal().handle);
    }
    single_plan_ = std::move(plan);
    mode_ = eff;
    return true;
}

bool AqlReplaySession::tls_drain_hook(void* ctx,
                                      w151a::DrainReason reason,
                                      char* err_buf,
                                      size_t err_cap) noexcept {
    auto* self = static_cast<AqlReplaySession*>(ctx);
    if (self == nullptr) return true;
    std::string err;
    const ReplayOutcome oc = self->wait_pending_internal(self->last_async_timeout_ns_, &err, reason);
    if (oc != ReplayOutcome::Completed && err_buf != nullptr && err_cap > 0u) {
        const size_t n = std::min(err.size(), err_cap - 1u);
        std::memcpy(err_buf, err.data(), n);
        err_buf[n] = '\0';
    }
    return oc == ReplayOutcome::Completed;
}

ReplayOutcome AqlReplaySession::wait_pending_internal(uint64_t timeout_ns,
                                                      std::string* err,
                                                      w151a::DrainReason reason) noexcept {
    const uint64_t eff_timeout_ns = (timeout_ns == 0u) ? last_async_timeout_ns_ : timeout_ns;
    const auto oc = async_fsm_.drain_if_pending(
        reason,
        [this, eff_timeout_ns, err]() noexcept -> bool {
            if (mode_ == AqlReplayMode::Tier3DualQueue) {
                return dual_queue_.wait_pending_completion_ex(last_async_kind_, eff_timeout_ns, err) ==
                       ReplayOutcome::Completed;
            }
            if (mode_ == AqlReplayMode::Tier1System || mode_ == AqlReplayMode::Tier2Coalesced) {
                return single_queue_.wait_pending_completion_ex(last_async_kind_, eff_timeout_ns, err) ==
                       ReplayOutcome::Completed;
            }
            return true;
        });
    if (drain_hook_registered_) {
        w151a::unregister_pending_drain(this);
        drain_hook_registered_ = false;
    }
    return static_cast<ReplayOutcome>(oc);
}

ReplayOutcome AqlReplaySession::replay_wait_pending_ex(uint64_t timeout_ns,
                                                       std::string* err,
                                                       w151a::DrainReason reason) noexcept {
    return wait_pending_internal(timeout_ns, err, reason);
}

ReplayOutcome AqlReplaySession::replay_submit_ex(aql2_w81::GraphKind kind,
                                                 uint64_t timeout_ns,
                                                 std::string* err) noexcept {
    if (mode_ == AqlReplayMode::Off) {
        set_err(err, "AqlReplaySession not built");
        return ReplayOutcome::NotSubmitted;
    }
    const uint64_t eff_timeout_ns = (timeout_ns == 0u) ? kDefaultWaitTimeoutNs : timeout_ns;
    const auto oc = async_fsm_.submit_pipelined(
        [this, err]() noexcept -> bool {
            if (mode_ == AqlReplayMode::Tier3DualQueue) {
                return dual_queue_.wait_pending_completion_ex(last_async_kind_, last_async_timeout_ns_, err) ==
                       ReplayOutcome::Completed;
            }
            return single_queue_.wait_pending_completion_ex(last_async_kind_, last_async_timeout_ns_, err) ==
                   ReplayOutcome::Completed;
        },
        [this, kind, eff_timeout_ns, err]() noexcept -> w151a::AsyncStepOutcome {
            const ReplayOutcome emit_oc =
                (mode_ == AqlReplayMode::Tier3DualQueue)
                    ? dual_queue_.submit_async_ex(dual_plan_, kind, eff_timeout_ns, err)
                    : single_queue_.submit_async_ex(single_plan_, kind, eff_timeout_ns, err);
            return static_cast<w151a::AsyncStepOutcome>(emit_oc);
        });
    if (oc == w151a::AsyncStepOutcome::Completed) {
        last_async_kind_ = kind;
        last_async_timeout_ns_ = eff_timeout_ns;
        if (w151a::register_pending_drain(this, &AqlReplaySession::tls_drain_hook)) {
            drain_hook_registered_ = true;
        }
        return ReplayOutcome::Completed;
    }
    if (drain_hook_registered_) {
        w151a::unregister_pending_drain(this);
        drain_hook_registered_ = false;
    }
    return static_cast<ReplayOutcome>(oc);
}

ReplayOutcome AqlReplaySession::replay_sync_ex(aql2_w81::GraphKind kind,
                                               uint64_t timeout_ns,
                                               std::string* err) noexcept {
    // Wave-151-A: when NEFON_B4_AQL2_ASYNC_SUBMIT=1, BatchDecode uses 1-step pipelined
    // non-blocking submit; current work drains deterministically at D2H/H2D/teardown barriers
    // using bounded active spin + 50 us micro-yield (ZERO 7 ms /dev/kfd BLOCKED sleep).
    if (w151a::aql2_async_submit_enabled() && kind == aql2_w81::GraphKind::BatchDecode) {
        return replay_submit_ex(kind, timeout_ns, err);
    }
    if (has_pending_async()) {
        const ReplayOutcome prev = replay_wait_pending_ex(timeout_ns, err, w151a::DrainReason::PipelinePrev);
        if (prev != ReplayOutcome::Completed) {
            return ReplayOutcome::SubmittedUnknown;
        }
    }
    if (mode_ == AqlReplayMode::Tier3DualQueue) {
        if (dual_queue_.is_poisoned()) {
            set_err(err, "dual replay queue poisoned after prior unquiesced submit");
            return ReplayOutcome::SubmittedUnknown;
        }
        if (!dual_queue_.reset_signals(err)) {
            return dual_queue_.is_poisoned() ? ReplayOutcome::SubmittedUnknown : ReplayOutcome::NotSubmitted;
        }
        const auto res = dual_queue_.emit_dual_batch(dual_plan_);
        if (!res.ok) {
            set_err(err, res.error);
            const ReplayOutcome fail_kind = classify_emit_failure(
                res.q0.packets_emitted + res.q1.packets_emitted,
                res.q0.doorbell_rings + res.q1.doorbell_rings);
            if (fail_kind == ReplayOutcome::SubmittedUnknown) {
                dual_queue_.mark_poisoned();
            }
            return fail_kind;
        }
        const bool ok = dual_queue_.uses_adaptive_wait()
                            ? dual_queue_.wait_completion_adaptive(kind, timeout_ns, 0, err)
                            : dual_queue_.wait_completion(timeout_ns, 0, err);
        return ok ? ReplayOutcome::Completed : ReplayOutcome::SubmittedUnknown;
    }
    if (mode_ == AqlReplayMode::Tier1System || mode_ == AqlReplayMode::Tier2Coalesced) {
        if (single_queue_.uses_shared_queue_pool()) {
            return single_queue_.replay_sync_pooled_ex(single_plan_, kind, timeout_ns, err);
        }
        if (single_queue_.is_poisoned()) {
            set_err(err, "replay queue poisoned after prior unquiesced submit");
            return ReplayOutcome::SubmittedUnknown;
        }
        if (!single_queue_.reset_completion_signal(1, err)) {
            return single_queue_.is_poisoned() ? ReplayOutcome::SubmittedUnknown : ReplayOutcome::NotSubmitted;
        }
        const auto res = single_queue_.emit_batch(single_plan_);
        if (!res.ok) {
            set_err(err, res.error);
            const ReplayOutcome fail_kind = classify_emit_failure(res.packets_emitted, res.doorbell_rings);
            if (fail_kind == ReplayOutcome::SubmittedUnknown) {
                single_queue_.mark_poisoned();
            }
            return fail_kind;
        }
        const bool ok = single_queue_.uses_adaptive_wait()
                            ? single_queue_.wait_completion_adaptive(kind, timeout_ns, 0, err)
                            : single_queue_.wait_completion(timeout_ns, 0, err);
        return ok ? ReplayOutcome::Completed : ReplayOutcome::SubmittedUnknown;
    }
    set_err(err, "AqlReplaySession not built");
    return ReplayOutcome::NotSubmitted;
}

bool AqlReplaySession::replay_sync(uint64_t timeout_ns, std::string* err) noexcept {
    return replay_sync_ex(aql2_w81::GraphKind::Verify, timeout_ns, err) == ReplayOutcome::Completed;
}

bool AqlReplaySession::replay_sync(aql2_w81::GraphKind kind, uint64_t timeout_ns, std::string* err) noexcept {
    return replay_sync_ex(kind, timeout_ns, err) == ReplayOutcome::Completed;
}

bool AqlReplaySession::is_ready() const noexcept {
    if (mode_ == AqlReplayMode::Tier3DualQueue) return dual_queue_.is_ready();
    if (mode_ == AqlReplayMode::Tier1System || mode_ == AqlReplayMode::Tier2Coalesced) return single_queue_.is_ready();
    return false;
}

bool AqlReplaySession::kernargs_in_vram() const noexcept {
    if (mode_ == AqlReplayMode::Tier3DualQueue) return dual_queue_.kernargs_in_vram();
    if (mode_ == AqlReplayMode::Tier1System || mode_ == AqlReplayMode::Tier2Coalesced) return single_queue_.kernargs_in_vram();
    return false;
}

AqlReplaySession::AqlReplaySession() = default;
AqlReplaySession::~AqlReplaySession() {
    destroy();
}

void AqlReplaySession::destroy() noexcept {
    if (has_pending_async()) {
        (void)wait_pending_internal(last_async_timeout_ns_, nullptr, w151a::DrainReason::Teardown);
    } else if (drain_hook_registered_) {
        w151a::unregister_pending_drain(this);
        drain_hook_registered_ = false;
    }
    single_queue_.destroy();
    dual_queue_.destroy();
    single_plan_ = AqlReplayPlan{};
    dual_plan_ = AqlDualQueuePlan{};
    async_fsm_.reset_for_init();
    mode_ = AqlReplayMode::Off;
}
#endif

} // namespace aql_replay
} // namespace nemochonk
} // namespace hf
