#include "nemochonk_aql_replay.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>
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

bool validate_node_spec(const AqlNodeSpec& node, uint32_t index, std::string* err) {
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
    if (warning != nullptr) {
        *warning = "invalid NEFON_AQL_REPLAY='" + s + "', falling back to 0 (hipGraphLaunch)";
    }
    return AqlReplayMode::Off;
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
    if (packets.size() != slab.entries.size()) {
        set_err(err, "packet/slab entry count mismatch");
        return false;
    }
    for (size_t i = 0; i < packets.size(); ++i) {
        packets[i].kernarg_address = gpu_slab_base_addr + static_cast<uint64_t>(slab.entries[i].offset);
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
    if (mode == AqlReplayMode::Off) {
        set_err(err, "compile_aql_template: AqlReplayMode::Off does not compile an AQL plan");
        return false;
    }
    if (dag.nodes.empty()) {
        set_err(err, "compile_aql_template: DAG has no nodes");
        return false;
    }
    if (dag.nodes.size() > std::numeric_limits<uint32_t>::max()) {
        set_err(err, "compile_aql_template: node count exceeds uint32_t");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(dag.nodes.size());
    const uint32_t ring_cap = compute_required_ring_capacity(n);
    if (ring_cap == 0u) {
        set_err(err, "compile_aql_template: node count too large for ring capacity");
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

    // Compute per-packet barrier bit & acquire/release fences.
    std::vector<uint8_t> barriers(n, 0u);
    std::vector<AqlFenceScope> acquires(n, AqlFenceScope::None);
    std::vector<AqlFenceScope> releases(n, AqlFenceScope::None);
    uint32_t implicit_hazard_count = 0u;

    if (mode == AqlReplayMode::Tier1System) {
        for (uint32_t pos = 0; pos < n; ++pos) {
            barriers[pos] = (pos > 0u) ? 1u : 0u;
            acquires[pos] = AqlFenceScope::System;
            releases[pos] = AqlFenceScope::System;
        }
    } else {
        // Tier-2 Coalesced:
        // - Packet [0], root-wave nodes (no explicit/implicit producer), and nodes with
        //   requires_system_acquire or reads_host_updated_inputs ALWAYS acquire at SYSTEM scope.
        // - Final packet [N-1] (when N > 1) ALWAYS sets BARRIER=1 so slow parallel branches finish
        //   before completion_signal fires (prevents premature kernarg reuse / UAF).
        // - Final packet [N-1] and host_visible_output nodes ALWAYS release at SYSTEM scope.
        std::vector<uint8_t> has_explicit_in(n, 0u);
        std::vector<uint8_t> has_explicit_out(n, 0u);
        for (const auto& e : dag.edges) {
            has_explicit_out[e.producer] = 1u;
            has_explicit_in[e.consumer] = 1u;
        }

        std::unordered_map<uint64_t, uint32_t> last_writer_pos;
        std::unordered_map<uint64_t, uint32_t> last_reader_pos;
        uint32_t wave_start_pos = 0u;

        std::vector<std::vector<uint32_t>> preds_by_pos(n);
        for (uint64_t key : seen_edges) {
            const uint32_t u = static_cast<uint32_t>(key >> 32);
            const uint32_t v = static_cast<uint32_t>(key & 0xFFFFFFFFu);
            preds_by_pos[node_to_exec[v]].push_back(node_to_exec[u]);
        }

        for (uint32_t pos = 0; pos < n; ++pos) {
            const uint32_t u = exec_order[pos];
            const auto& node = dag.nodes[u];

            bool need_barrier = false;
            bool has_implicit_raw_waw = false;
            bool need_agent_acquire = (has_explicit_in[u] != 0u);

            for (uint32_t p_pos : preds_by_pos[pos]) {
                releases[p_pos] = max_fence(releases[p_pos], AqlFenceScope::Agent);
                if (p_pos >= wave_start_pos) {
                    need_barrier = true;
                }
            }

            for (const auto& acc : node.buffer_accesses) {
                auto wit = last_writer_pos.find(acc.buffer_id);
                if (wit != last_writer_pos.end()) {
                    const uint32_t p_pos = wit->second;
                    releases[p_pos] = max_fence(releases[p_pos], AqlFenceScope::Agent);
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

            // P0 fix: final packet [N-1] ALWAYS sets BARRIER=1 when N > 1 so no slower parallel
            // branch can remain in flight past completion_signal release.
            if (pos == (n - 1u) && n > 1u) {
                need_barrier = true;
            }

            if (pos > 0u && need_barrier) {
                barriers[pos] = 1u;
                wave_start_pos = pos;
            } else {
                barriers[pos] = 0u;
            }

            // P1 fix: never emit NONE acquire on packet [0], root wave nodes, or host-updated consumers.
            const bool is_root_wave = (has_explicit_in[u] == 0u && !has_implicit_raw_waw);
            if (pos == 0u || is_root_wave || node.requires_system_acquire || node.reads_host_updated_inputs) {
                acquires[pos] = AqlFenceScope::System;
            } else if (need_agent_acquire) {
                acquires[pos] = max_fence(acquires[pos], AqlFenceScope::Agent);
            } else {
                acquires[pos] = AqlFenceScope::None;
            }

            if (pos == (n - 1u) || node.host_visible_output) {
                releases[pos] = AqlFenceScope::System;
            } else if (has_explicit_out[u] != 0u) {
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
    plan.exec_order = std::move(exec_order);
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

    plan.slab.total_bytes = static_cast<uint32_t>(slab_cursor);
    plan.stats.node_count = n;
    plan.stats.edge_count = static_cast<uint32_t>(seen_edges.size());
    plan.stats.standalone_barrier_packets = 0u;
    plan.stats.implicit_hazard_edges = implicit_hazard_count;
    plan.stats.required_ring_capacity = ring_cap;
    plan.stats.kernarg_slab_bytes = static_cast<uint32_t>(slab_cursor);

    if (!validate_aql_plan(dag, plan, err)) return false;

    *out_plan = std::move(plan);
    return true;
}

bool validate_aql_plan(const DependencyDag& dag,
                       const AqlReplayPlan& plan,
                       std::string* err) {
    if (plan.mode == AqlReplayMode::Off) {
        set_err(err, "validate_aql_plan: mode is Off");
        return false;
    }
    const size_t n_sz = dag.nodes.size();
    if (n_sz == 0u || n_sz > std::numeric_limits<uint32_t>::max()) {
        set_err(err, "validate_aql_plan: invalid node count");
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(n_sz);
    if (plan.packets.size() != n || plan.exec_order.size() != n) {
        set_err(err, "validate_aql_plan: packet/exec_order size mismatch");
        return false;
    }
    const uint32_t min_cap = compute_required_ring_capacity(n);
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

    // Validate individual packets and Tier-1/completion/root/host-io invariants.
    for (uint32_t pos = 0; pos < n; ++pos) {
        const auto& pkt = plan.packets[pos];
        const uint32_t u = plan.exec_order[pos];
        const auto& node = dag.nodes[u];
        if (header_type(pkt.header) != AqlPacketType::KernelDispatch) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) + " is not KernelDispatch");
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
        // P0 fix: final packet [N-1] must set BARRIER=1 whenever N > 1.
        if (pos == (n - 1u) && n > 1u && !header_barrier(pkt.header)) {
            set_err(err, "validate_aql_plan: final completion packet [N-1] must set BARRIER=1 when N > 1");
            return false;
        }
        if ((pos == n - 1u || node.host_visible_output) && rel != AqlFenceScope::System) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) +
                             " must release with SYSTEM fence");
            return false;
        }
        // P1 fix: packet [0], root wave nodes, and host-updated consumers must acquire with SYSTEM scope.
        const bool is_root_wave = (has_explicit_in[u] == 0u && has_implicit_raw_waw[u] == 0u);
        if ((pos == 0u || is_root_wave || node.requires_system_acquire || node.reads_host_updated_inputs) &&
            acq != AqlFenceScope::System) {
            set_err(err, "validate_aql_plan: packet " + std::to_string(pos) +
                             " (root/host-updated) must acquire with SYSTEM fence");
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
        if (header_release(plan.packets[p_pos].header) == AqlFenceScope::None) {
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
                if (header_release(plan.packets[p_pos].header) == AqlFenceScope::None) {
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

    const uint64_t read_idx = ring.load_read_index();
    const uint64_t write_idx = ring.load_write_index();
    const uint64_t in_flight = write_idx - read_idx;
    if (in_flight > ring.capacity || (ring.capacity - in_flight) < n) {
        res.error = "AQL ring full (backpressure triggered to avoid overwrite)";
        return res;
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
    write_combining_fence();
    const uint32_t full_header0 = plan.packets[0].packed_full_header();
    std::atomic_ref<uint32_t> slot0_hdr(*reinterpret_cast<uint32_t*>(slot0));
    slot0_hdr.store(full_header0, std::memory_order_release);
    write_combining_fence();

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

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
namespace {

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

// First coarse-grained VRAM pool the runtime may allocate from.
hsa_status_t find_vram_pool_cb(hsa_amd_memory_pool_t pool, void* data) {
    auto* out = static_cast<hsa_amd_memory_pool_t*>(data);
    hsa_amd_segment_t seg{};
    uint32_t flags = 0;
    bool alloc_ok = false;
    if (out->handle == 0u &&
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) == HSA_STATUS_SUCCESS &&
        seg == HSA_AMD_SEGMENT_GLOBAL &&
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) == HSA_STATUS_SUCCESS &&
        (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) != 0u &&
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_ok) == HSA_STATUS_SUCCESS &&
        alloc_ok) {
        *out = pool;
    }
    return HSA_STATUS_SUCCESS;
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

} // namespace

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
    uint32_t q_size = next_pow2_u32(std::max(min_ring_capacity, q_min));
    if (q_size == 0u || q_size > q_max) {
        set_err(err, "requested AQL ring capacity exceeds agent queue max size");
        destroy();
        return false;
    }

    if (hsa_queue_create(gpu_agent_, q_size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr,
                         std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
                         &queue_) != HSA_STATUS_SUCCESS ||
        queue_ == nullptr) {
        set_err(err, "hsa_queue_create failed");
        destroy();
        return false;
    }

    uint64_t alloc_bytes = 0u;
    if (!checked_align_up_u64(std::max<uint64_t>(64u, static_cast<uint64_t>(kernarg_slab_bytes)),
                              64u, &alloc_bytes)) {
        set_err(err, "kernarg_slab_bytes alignment overflow");
        destroy();
        return false;
    }
    if (options.kernargs_in_vram) {
        hsa_amd_memory_pool_t vram{};
        hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
        if (hsa_amd_agent_iterate_memory_pools(gpu_agent_, find_vram_pool_cb, &vram) == HSA_STATUS_SUCCESS && vram.handle != 0u &&
            hsa_amd_agent_memory_pool_get_info(search.cpu, vram, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access) ==
                HSA_STATUS_SUCCESS &&
            access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
            kernarg_pool_ = vram;
            kernargs_in_vram_ = true;
        }
    }
    if (hsa_amd_memory_pool_allocate(kernarg_pool_, static_cast<size_t>(alloc_bytes), 0, &kernarg_slab_) !=
            HSA_STATUS_SUCCESS ||
        kernarg_slab_ == nullptr) {
        set_err(err, "hsa_amd_memory_pool_allocate(kernarg) failed");
        destroy();
        return false;
    }
    const hsa_agent_t users[2] = {gpu_agent_, search.cpu};
    if (hsa_amd_agents_allow_access(kernargs_in_vram_ ? 2u : 1u, users, nullptr, kernarg_slab_) != HSA_STATUS_SUCCESS) {
        set_err(err, "hsa_amd_agents_allow_access(kernarg) failed");
        destroy();
        return false;
    }
    std::memset(kernarg_slab_, 0, static_cast<size_t>(alloc_bytes));
    kernarg_slab_bytes_ = static_cast<size_t>(alloc_bytes);

    if (hsa_signal_create(1, 0, nullptr, &completion_signal_) != HSA_STATUS_SUCCESS) {
        set_err(err, "hsa_signal_create failed");
        destroy();
        return false;
    }
    poisoned_ = false;
    awaiting_completion_ = false;
    return true;
}

void HsaReplayQueue::destroy() noexcept {
    // P0 teardown order: quiesce/destroy queue FIRST before destroying signal or freeing kernarg slab.
    bool queue_destroyed_ok = true;
    if (queue_ != nullptr) {
        (void)hsa_queue_inactivate(queue_);
        const hsa_status_t dst = hsa_queue_destroy(queue_);
        queue_destroyed_ok = (dst == HSA_STATUS_SUCCESS);
        queue_ = nullptr;
    }
    if (queue_destroyed_ok) {
        if (completion_signal_.handle != 0) {
            hsa_signal_destroy(completion_signal_);
            completion_signal_.handle = 0;
        }
        if (kernarg_slab_ != nullptr) {
            hsa_amd_memory_pool_free(kernarg_slab_);
            kernarg_slab_ = nullptr;
            kernarg_slab_bytes_ = 0;
        }
    } else {
        std::fprintf(stderr,
                     "[aql_replay] WARNING: hsa_queue_destroy failed; leaking signal/kernarg slab to prevent UAF\n");
        completion_signal_.handle = 0;
        kernarg_slab_ = nullptr;
        kernarg_slab_bytes_ = 0;
    }
    awaiting_completion_ = false;
    poisoned_ = false;
    kernargs_in_vram_ = false;
    timestamp_freq_hz_ = 0;
    matched_pci_ = PciBdf{};
    if (hsa_initialized_by_us_ && queue_destroyed_ok) {
        hsa_shut_down();
        hsa_initialized_by_us_ = false;
    }
}

bool HsaReplayQueue::reset_completion_signal(hsa_signal_value_t value, std::string* err) noexcept {
    if (poisoned_) {
        set_err(err, "cannot reset completion signal: queue is poisoned after timeout");
        return false;
    }
    if (awaiting_completion_) {
        set_err(err, "cannot reset completion signal while prior GPU work is still pending");
        return false;
    }
    if (completion_signal_.handle == 0) {
        set_err(err, "completion signal not initialized");
        return false;
    }
    hsa_signal_store_relaxed(completion_signal_, value);
    return true;
}

EmitResult HsaReplayQueue::emit_batch(const AqlReplayPlan& plan) noexcept {
    EmitResult res{};
    if (queue_ == nullptr) {
        res.error = "HsaReplayQueue not initialized";
        return res;
    }
    if (poisoned_) {
        res.error = "HsaReplayQueue poisoned after timeout; refusing further submissions";
        return res;
    }
    if (awaiting_completion_) {
        res.error = "prior batch has not completed; refusing to overwrite kernarg/signal";
        return res;
    }
    if (kernargs_in_vram_) {
        // The doorbell can overtake argument writes that are still on their way to VRAM. Reading the last byte back forces
        // them out (same sequence as GraphKernelArgManager::ReadBackOrFlush in CLR).
        auto* last = static_cast<volatile uint8_t*>(kernarg_slab_) + (kernarg_slab_bytes_ - 1u);
        const uint8_t keep = *last;
        write_combining_fence();
        *last = keep;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        (void)*last;
    }
    RingView view{};
    view.base_address = static_cast<uint8_t*>(queue_->base_address);
    view.capacity = queue_->size;
    view.load_read_index = [q = queue_]() { return hsa_queue_load_read_index_scacquire(q); };
    view.load_write_index = [q = queue_]() { return hsa_queue_load_write_index_relaxed(q); };
    view.store_write_index_release = [q = queue_](uint64_t v) { hsa_queue_store_write_index_screlease(q, v); };
    view.ring_doorbell_release = [q = queue_](uint64_t v) {
        hsa_signal_store_screlease(q->doorbell_signal, static_cast<hsa_signal_value_t>(v));
    };
    res = AqlRingEmitter::emit_batch(view, plan);
    if (res.ok) {
        awaiting_completion_ = true;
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
    if (poisoned_) {
        set_err(err, "HsaReplayQueue is poisoned after prior timeout");
        return false;
    }
    const uint64_t effective_timeout_ns = normalize_wait_timeout_ns(timeout_ns);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::nanoseconds(effective_timeout_ns);

    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            const hsa_signal_value_t poll = hsa_signal_wait_scacquire(
                completion_signal_, HSA_SIGNAL_CONDITION_EQ, expected, 0u, HSA_WAIT_STATE_BLOCKED);
            if (poll == expected) {
                awaiting_completion_ = false;
                return true;
            }
            poisoned_ = true;
            if (queue_ != nullptr) {
                (void)hsa_queue_inactivate(queue_);
            }
            set_err(err, "HSA completion signal timeout (queue poisoned; got=" + std::to_string(poll) +
                             ", expected=" + std::to_string(expected) + ")");
            return false;
        }
        const uint64_t rem_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count());
        const uint64_t wait_ticks = ns_to_hsa_ticks(rem_ns, timestamp_freq_hz_);
        const hsa_signal_value_t got = hsa_signal_wait_scacquire(
            completion_signal_, HSA_SIGNAL_CONDITION_EQ, expected, wait_ticks, HSA_WAIT_STATE_BLOCKED);
        if (got == expected) {
            awaiting_completion_ = false;
            return true;
        }
        // Otherwise spurious wakeup or short tick wait — loop until real steady_clock deadline expires.
    }
}
#endif

} // namespace aql_replay
} // namespace nemochonk
} // namespace hf
