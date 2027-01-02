#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "graph_any_order.hpp"
#include "nemochonk_aql2_bridge.hpp"

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
#include <mutex>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>
#endif

namespace hf {
namespace nemochonk {
namespace aql_replay {

// Feature-flag modes mapped to NEFON_AQL_REPLAY=0|1|2|3.
enum class AqlReplayMode : uint8_t {
    Off = 0,            // Fallback to hipGraphLaunch
    Tier1System = 1,    // 1-Queue: pre-baked hsa_queue_t AQL ring, SYSTEM fences, single doorbell
    Tier2Coalesced = 2, // 1-Queue: AGENT/NONE fences + BARRIER bit + one_acquire_per_wave, HOST ring + VRAM kernargs
    Tier3DualQueue = 3, // 2-Queue: Fork/Join HSA AQL DAG (Q0=Mixer+Shexp, Q1=RoutedMoE/LC-DMoE)
};

// Refinements for Tier-2. The defaults change nothing.
struct AqlCompileOptions {
    // Order the nodes by dependency depth instead of keeping the input order. The order is taken from the explicit
    // edges plus the buffer_accesses hazards in input order. One barrier per level, as few as the longest chain allows.
    bool level_schedule = false;
    // Only the packet that opens a wave (barrier bit) acquires; the rest of the wave uses NONE. An acquire fence
    // covers every dispatch of the agent that has not entered its active phase yet, so it covers the whole wave.
    bool one_acquire_per_wave = false;
    // Astra P0-(a) option: append a dedicated trailing BARRIER_AND packet (BARRIER=1, RELEASE=SYSTEM, completion_signal)
    // instead of forcing BARRIER=1 on the final KernelDispatch packet. Lets parallel leaves in the last wave overlap
    // while guaranteeing completion_signal NEVER fires before every prior dispatch finishes and flushes to SYSTEM scope.
    bool append_completion_barrier = false;
    // Wave-81 P0 done_bank 8-bank wave remap (eliminates w79b_aql2 sha16 drift when >=5 split-K kernels coalesce).
    uint32_t max_banks_per_wave = 8u;              // matches hf::any_order::kCounterBanks (was effectively 4 via plan_levels)
    bool allow_bank_remap = true;                  // remap colliding done_bank across [0..max_banks_per_wave-1]
    bool fail_closed_on_unremappable_bank = true;  // reject unremappable done_bank >= max_banks_per_wave
    // Wave-85 opt-in fence optimizations (both default false = conservative Tier-2 fences):
    // - dedup_post_barrier_system_acquire: in-degree-0 nodes scheduled in waves > 0 (strictly after wave 0's
    //   SYSTEM acquire + BARRIER=1) omit redundant SYSTEM acquire unless requires_system_acquire / reads_host_updated_inputs.
    // - elide_gfx11_intra_agent_release: on gfx1100 (where GL0v/GL1 hold zero dirty lines and wave EOP CS_PARTIAL_FLUSH
    //   drains all stores into coherent shared GL2), elides per-packet RELEASE=AGENT on intermediate non-serializing,
    //   non-host_visible_output dispatches when append_completion_barrier=true, relying on wave-opener BARRIER=1 + ACQUIRE=AGENT
    //   (GL0_INV/GL1_INV) and trailing BARRIER_AND RELEASE=SYSTEM.
    bool dedup_post_barrier_system_acquire = false;
    bool elide_gfx11_intra_agent_release = false;
    // Wave-143-E: configurable minimum power-of-two ring capacity (default 4096 = legacy-identical;
    // B=4 M=12 graphs select 8192 / 16384 / 32768 via NEFON_B4_AQL2_RING_SIZE).
    uint32_t min_ring_capacity = 4096u;
};

// HSA AQL packet type codes (mirrors hsa_packet_type_t in <hsa/hsa.h>).
enum class AqlPacketType : uint8_t {
    VendorSpecific = 0,
    Invalid = 1,
    KernelDispatch = 2,
    BarrierAnd = 3,
    AgentDispatch = 4,
    BarrierOr = 5,
};

// HSA AQL memory fence scope codes (mirrors hsa_fence_scope_t in <hsa/hsa.h>).
enum class AqlFenceScope : uint8_t {
    None = 0,
    Agent = 1,
    System = 2,
};

// HSA AQL header bit positions and masks (mirrors hsa_packet_header_t).
inline constexpr uint16_t kHeaderTypeShift = 0;
inline constexpr uint16_t kHeaderTypeMask = 0x00FFu;
inline constexpr uint16_t kHeaderBarrierShift = 8;
inline constexpr uint16_t kHeaderBarrierMask = 0x0100u;
inline constexpr uint16_t kHeaderAcquireShift = 9;
inline constexpr uint16_t kHeaderAcquireMask = 0x0600u;
inline constexpr uint16_t kHeaderReleaseShift = 11;
inline constexpr uint16_t kHeaderReleaseMask = 0x1800u;
inline constexpr uint16_t kSetupDimensionsShift = 0;
inline constexpr uint16_t kSetupDimensionsMask = 0x0003u;

inline constexpr uint64_t kDefaultWaitTimeoutNs = 2'000'000'000ULL;
inline constexpr uint32_t kMinRecommendedRingCapacity = 4096u;
inline constexpr uint32_t kDefaultB4RingCapacity = 8192u;
inline constexpr uint32_t kMaxConfiguredRingCapacity = 32768u;
inline constexpr uint32_t kKernargAlignment = 64u;

constexpr uint16_t make_aql_header(AqlPacketType type,
                                   bool barrier,
                                   AqlFenceScope acquire,
                                   AqlFenceScope release) noexcept {
    return static_cast<uint16_t>(
        (static_cast<uint16_t>(type) << kHeaderTypeShift) |
        (barrier ? kHeaderBarrierMask : 0u) |
        (static_cast<uint16_t>(acquire) << kHeaderAcquireShift) |
        (static_cast<uint16_t>(release) << kHeaderReleaseShift));
}

constexpr uint16_t make_invalid_header() noexcept {
    return make_aql_header(AqlPacketType::Invalid, false, AqlFenceScope::None, AqlFenceScope::None);
}

constexpr uint16_t make_vendor_nop_header() noexcept {
    return make_aql_header(AqlPacketType::VendorSpecific, false, AqlFenceScope::None, AqlFenceScope::None);
}

constexpr AqlPacketType header_type(uint16_t header) noexcept {
    return static_cast<AqlPacketType>((header & kHeaderTypeMask) >> kHeaderTypeShift);
}

constexpr bool header_barrier(uint16_t header) noexcept {
    return (header & kHeaderBarrierMask) != 0u;
}

constexpr AqlFenceScope header_acquire(uint16_t header) noexcept {
    return static_cast<AqlFenceScope>((header & kHeaderAcquireMask) >> kHeaderAcquireShift);
}

constexpr AqlFenceScope header_release(uint16_t header) noexcept {
    return static_cast<AqlFenceScope>((header & kHeaderReleaseMask) >> kHeaderReleaseShift);
}

constexpr uint16_t make_aql_setup(uint16_t dimensions) noexcept {
    return static_cast<uint16_t>((dimensions << kSetupDimensionsShift) & kSetupDimensionsMask);
}

// Exact 64-byte HSA AQL hsa_kernel_dispatch_packet_t layout (little-endian 64-bit).
struct alignas(64) AqlPacketTemplate {
    uint16_t header = make_invalid_header();
    uint16_t setup = make_aql_setup(1);
    uint16_t workgroup_size_x = 1;
    uint16_t workgroup_size_y = 1;
    uint16_t workgroup_size_z = 1;
    uint16_t reserved0 = 0;
    uint32_t grid_size_x = 1;
    uint32_t grid_size_y = 1;
    uint32_t grid_size_z = 1;
    uint32_t private_segment_size = 0;
    uint32_t group_segment_size = 0;
    uint64_t kernel_object = 0;
    uint64_t kernarg_address = 0;
    uint64_t reserved2 = 0;
    uint64_t completion_signal = 0;

    uint32_t packed_full_header() const noexcept {
        return static_cast<uint32_t>(header) | (static_cast<uint32_t>(setup) << 16);
    }
};

static_assert(sizeof(AqlPacketTemplate) == 64, "AqlPacketTemplate must be exactly 64 bytes");
static_assert(alignof(AqlPacketTemplate) == 64, "AqlPacketTemplate must be 64-byte aligned");
static_assert(offsetof(AqlPacketTemplate, header) == 0);
static_assert(offsetof(AqlPacketTemplate, setup) == 2);
static_assert(offsetof(AqlPacketTemplate, workgroup_size_x) == 4);
static_assert(offsetof(AqlPacketTemplate, workgroup_size_y) == 6);
static_assert(offsetof(AqlPacketTemplate, workgroup_size_z) == 8);
static_assert(offsetof(AqlPacketTemplate, reserved0) == 10);
static_assert(offsetof(AqlPacketTemplate, grid_size_x) == 12);
static_assert(offsetof(AqlPacketTemplate, grid_size_y) == 16);
static_assert(offsetof(AqlPacketTemplate, grid_size_z) == 20);
static_assert(offsetof(AqlPacketTemplate, private_segment_size) == 24);
static_assert(offsetof(AqlPacketTemplate, group_segment_size) == 28);
static_assert(offsetof(AqlPacketTemplate, kernel_object) == 32);
static_assert(offsetof(AqlPacketTemplate, kernarg_address) == 40);
static_assert(offsetof(AqlPacketTemplate, reserved2) == 48);
static_assert(offsetof(AqlPacketTemplate, completion_signal) == 56);

// Exact 64-byte HSA AQL hsa_barrier_and_packet_t layout (little-endian 64-bit).
struct alignas(64) AqlBarrierAndPacket {
    uint16_t header = make_invalid_header();
    uint16_t reserved0 = 0;
    uint32_t reserved1 = 0;
    uint64_t dep_signal[5] = {0, 0, 0, 0, 0};
    uint64_t reserved2 = 0;
    uint64_t completion_signal = 0;
};

static_assert(sizeof(AqlBarrierAndPacket) == 64, "AqlBarrierAndPacket must be exactly 64 bytes");
static_assert(alignof(AqlBarrierAndPacket) == 64, "AqlBarrierAndPacket must be 64-byte aligned");
static_assert(offsetof(AqlBarrierAndPacket, header) == 0);
static_assert(offsetof(AqlBarrierAndPacket, reserved0) == 2);
static_assert(offsetof(AqlBarrierAndPacket, reserved1) == 4);
static_assert(offsetof(AqlBarrierAndPacket, dep_signal) == 8);
static_assert(offsetof(AqlBarrierAndPacket, reserved2) == 48);
static_assert(offsetof(AqlBarrierAndPacket, completion_signal) == 56);

AqlPacketTemplate encode_barrier_and_packet(const AqlBarrierAndPacket& pkt) noexcept;
AqlBarrierAndPacket decode_barrier_and_packet(const AqlPacketTemplate& pkt) noexcept;
AqlPacketTemplate make_barrier_and_template(bool barrier,
                                            AqlFenceScope acquire,
                                            AqlFenceScope release,
                                            const uint64_t dep_signals[5] = nullptr,
                                            uint64_t completion_signal = 0u) noexcept;

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
static_assert(sizeof(AqlBarrierAndPacket) == sizeof(hsa_barrier_and_packet_t));
static_assert(offsetof(AqlBarrierAndPacket, header) == offsetof(hsa_barrier_and_packet_t, header));
static_assert(offsetof(AqlBarrierAndPacket, reserved0) == offsetof(hsa_barrier_and_packet_t, reserved0));
static_assert(offsetof(AqlBarrierAndPacket, reserved1) == offsetof(hsa_barrier_and_packet_t, reserved1));
static_assert(offsetof(AqlBarrierAndPacket, dep_signal) == offsetof(hsa_barrier_and_packet_t, dep_signal));
static_assert(offsetof(AqlBarrierAndPacket, reserved2) == offsetof(hsa_barrier_and_packet_t, reserved2));
static_assert(offsetof(AqlBarrierAndPacket, completion_signal) == offsetof(hsa_barrier_and_packet_t, completion_signal));
static_assert(sizeof(AqlPacketTemplate) == sizeof(hsa_kernel_dispatch_packet_t));
static_assert(offsetof(AqlPacketTemplate, header) == offsetof(hsa_kernel_dispatch_packet_t, header));
static_assert(offsetof(AqlPacketTemplate, setup) == offsetof(hsa_kernel_dispatch_packet_t, setup));
static_assert(offsetof(AqlPacketTemplate, workgroup_size_x) == offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_x));
static_assert(offsetof(AqlPacketTemplate, workgroup_size_y) == offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_y));
static_assert(offsetof(AqlPacketTemplate, workgroup_size_z) == offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_z));
static_assert(offsetof(AqlPacketTemplate, reserved0) == offsetof(hsa_kernel_dispatch_packet_t, reserved0));
static_assert(offsetof(AqlPacketTemplate, grid_size_x) == offsetof(hsa_kernel_dispatch_packet_t, grid_size_x));
static_assert(offsetof(AqlPacketTemplate, grid_size_y) == offsetof(hsa_kernel_dispatch_packet_t, grid_size_y));
static_assert(offsetof(AqlPacketTemplate, grid_size_z) == offsetof(hsa_kernel_dispatch_packet_t, grid_size_z));
static_assert(offsetof(AqlPacketTemplate, private_segment_size) == offsetof(hsa_kernel_dispatch_packet_t, private_segment_size));
static_assert(offsetof(AqlPacketTemplate, group_segment_size) == offsetof(hsa_kernel_dispatch_packet_t, group_segment_size));
static_assert(offsetof(AqlPacketTemplate, kernel_object) == offsetof(hsa_kernel_dispatch_packet_t, kernel_object));
static_assert(offsetof(AqlPacketTemplate, kernarg_address) == offsetof(hsa_kernel_dispatch_packet_t, kernarg_address));
static_assert(offsetof(AqlPacketTemplate, reserved2) == offsetof(hsa_kernel_dispatch_packet_t, reserved2));
static_assert(offsetof(AqlPacketTemplate, completion_signal) == offsetof(hsa_kernel_dispatch_packet_t, completion_signal));
static_assert(static_cast<uint16_t>(AqlPacketType::VendorSpecific) == HSA_PACKET_TYPE_VENDOR_SPECIFIC);
static_assert(static_cast<uint16_t>(AqlPacketType::Invalid) == HSA_PACKET_TYPE_INVALID);
static_assert(static_cast<uint16_t>(AqlPacketType::KernelDispatch) == HSA_PACKET_TYPE_KERNEL_DISPATCH);
static_assert(static_cast<uint16_t>(AqlPacketType::BarrierAnd) == HSA_PACKET_TYPE_BARRIER_AND);
static_assert(static_cast<uint16_t>(AqlFenceScope::None) == HSA_FENCE_SCOPE_NONE);
static_assert(static_cast<uint16_t>(AqlFenceScope::Agent) == HSA_FENCE_SCOPE_AGENT);
static_assert(static_cast<uint16_t>(AqlFenceScope::System) == HSA_FENCE_SCOPE_SYSTEM);
static_assert(kHeaderTypeShift == HSA_PACKET_HEADER_TYPE);
static_assert(kHeaderBarrierShift == HSA_PACKET_HEADER_BARRIER);
static_assert(kHeaderAcquireShift == HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
static_assert(kHeaderReleaseShift == HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
static_assert(kSetupDimensionsShift == HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
#endif

// PCI Domain/Bus/Device/Function tuple for exact HIP-to-HSA GPU agent matching.
struct PciBdf {
    uint32_t domain = 0;
    uint32_t bus = 0;
    uint32_t device = 0;
    uint32_t function = 0;
    bool valid = false;
};

// Parses PCI bus ID string (e.g., "0000:03:00.0") into PciBdf.
bool parse_pci_bus_id(const char* bus_id_str, PciBdf* out) noexcept;

// Packs bus/device/function into HSA_AMD_AGENT_INFO_BDFID layout: (bus<<8)|(dev<<3)|func.
constexpr uint32_t pack_hsa_bdfid(const PciBdf& bdf) noexcept {
    return ((bdf.bus & 0xFFu) << 8) | ((bdf.device & 0x1Fu) << 3) | (bdf.function & 0x7u);
}

// Injectable probe state for deterministic fail-closed unit testing.
struct ReplayEnvProbe {
    bool is_linux = false;
    bool has_dev_kfd = false;
    bool has_dev_dxg = false;
    bool kfd_rw_accessible = false;
};

struct ReplaySupport {
    bool supported = false;
    const char* reason = "unprobed";
    ReplayEnvProbe probe{};
};

// Pure policy evaluation: returns supported=true ONLY on native Linux with R/W /dev/kfd and NO /dev/dxg.
ReplaySupport evaluate_amdkfd_replay_support(const ReplayEnvProbe& probe) noexcept;

// Live runtime probe: strict fail-closed fallback to hipGraphLaunch on Windows, WSL2, or missing /dev/kfd.
ReplaySupport detect_amdkfd_replay_support() noexcept;

// Parses NEFON_AQL_REPLAY env value ("0"|"1"|"2"); invalid values safely return Off.
AqlReplayMode parse_aql_replay_mode_env(const char* env_value, std::string* warning = nullptr) noexcept;

// Resolves final active mode; forces Off when support.supported == false.
AqlReplayMode resolve_effective_mode(AqlReplayMode requested, const ReplaySupport& support) noexcept;

// Semantic tag for dynamic per-step kernarg patching inside the persistent slab.
enum class KernargSlotTag : uint8_t {
    KvPos = 0,
    RowMaskPtr = 1,
    DraftIdsPtr = 2,
    RingSlot = 3,
    StepIdx = 4,
    Custom = 5,
};

struct KernargPatchSlot {
    uint32_t offset = 0;
    uint32_t size = 0; // Must be 1, 2, 4, or 8 bytes; offset must be naturally aligned.
    KernargSlotTag tag = KernargSlotTag::Custom;
    uint32_t user_id = 0; // Disambiguates multiple Custom slots on the same node.
};

// Optional fine-grained buffer access metadata for hazard checks on nodes without explicit DAG edges.
// List everything that kernels share, __device__ variables included. They do not appear in the kernel arguments: a split-K
// projection writes g_exl3_splitk_done[done_bank], so two of them with the same bank must not run at the same time.
struct AqlBufferAccess {
    uint64_t buffer_id = 0;
    bool is_write = false;
};

struct AqlNodeSpec {
    uint32_t node_id = 0;
    uint64_t kernel_object = 0;
    uint16_t dimensions = 1; // 1..3
    uint16_t workgroup_size_x = 1;
    uint16_t workgroup_size_y = 1;
    uint16_t workgroup_size_z = 1;
    uint32_t grid_size_x = 1;
    uint32_t grid_size_y = 1;
    uint32_t grid_size_z = 1;
    uint32_t private_segment_size = 0;
    uint32_t group_segment_size = 0;
    uint32_t kernarg_size = 0;
    std::vector<uint8_t> initial_kernarg;
    std::vector<KernargPatchSlot> patch_slots;
    std::vector<AqlBufferAccess> buffer_accesses;
    bool host_visible_output = false;       // Forces SYSTEM release even in Tier-2
    bool requires_system_acquire = false;   // Forces SYSTEM acquire even in Tier-2
    bool reads_host_updated_inputs = false; // Forces SYSTEM acquire even in Tier-2 (root wave defaults SYSTEM)
    bool serialize = false;                 // Buffers unknown: ordered against every other node (fail closed)
    // Frontier-1 2-Queue DAG metadata (defaults preserve 100% single-queue compatibility).
    uint8_t queue_hint = 0;                                             // 0 = Main (Q0), 1 = RoutedMoE (Q1), 2 = MtpTail (Q1 in coarse_tail_mode only)
    int32_t done_bank = -1;                                             // >= 0 if node uses g_exl3_splitk_done[done_bank]
    uint32_t done_bank_kernarg_offset = std::numeric_limits<uint32_t>::max(); // byte offset of int32 done_bank in kernarg
    int32_t soft_tail_partner = -1;                                     // node index of Patch-J atomic partner (-1 = none)
};

// Directed producer -> consumer dependency using indices into DependencyDag::nodes [0..N-1].
struct AqlEdge {
    uint32_t producer = 0;
    uint32_t consumer = 0;
};

struct DependencyDag {
    std::vector<AqlNodeSpec> nodes;
    std::vector<AqlEdge> edges;
};

struct KernargSlabEntry {
    uint32_t node_index = 0;
    uint32_t offset = 0; // 64-byte aligned offset from slab base
    uint32_t size = 0;   // Exact requested kernarg_size
    uint32_t stride = 0; // Checked 64-byte aligned stride (0 -> 64 to keep distinct addresses)
};

struct KernargSlabLayout {
    uint32_t total_bytes = 0;
    std::vector<KernargSlabEntry> entries; // Indexed by execution order [0..N-1]
    std::vector<std::vector<KernargPatchSlot>> slots_by_exec_index;
    std::vector<uint32_t> node_to_exec_index;

    bool validate(std::string* err = nullptr) const;
};

struct AqlCompileStats {
    uint32_t node_count = 0;
    uint32_t edge_count = 0;
    uint32_t barrier_bit_count = 0;
    uint32_t standalone_barrier_packets = 0;
    uint32_t acquire_none_count = 0;
    uint32_t acquire_agent_count = 0;
    uint32_t acquire_system_count = 0;
    uint32_t release_none_count = 0;
    uint32_t release_agent_count = 0;
    uint32_t release_system_count = 0;
    uint32_t disjoint_no_barrier_count = 0;
    uint32_t implicit_hazard_edges = 0;
    uint32_t bank_overflow_splits = 0;
    uint32_t fixed_bank_collision_splits = 0;
    uint32_t remapped_bank_count = 0;
    uint32_t max_banks_in_wave = 0;
    uint32_t required_ring_capacity = 0;
    uint32_t kernarg_slab_bytes = 0;
};

// Returns smallest power of 2 >= x (returns 0 on overflow).
uint32_t next_pow2_u32(uint32_t x) noexcept;

// Returns max(4096, next_pow2(2 * node_count)), or 0 on invalid/overflowing node_count.
uint32_t compute_required_ring_capacity(uint32_t node_count) noexcept;

// Returns max(next_pow2(max(4096, min_ring_capacity)), next_pow2(2 * node_count)), or 0 on invalid/overflow.
// With min_ring_capacity == 4096 this is identical to compute_required_ring_capacity(node_count).
uint32_t compute_required_ring_capacity_with_min(uint32_t node_count,
                                                 uint32_t min_ring_capacity) noexcept;

// Checked 64-bit alignment helper rejecting overflow.
bool checked_align_up_u64(uint64_t value, uint64_t align, uint64_t* out) noexcept;

// Converts remaining nanoseconds into HSA system timestamp ticks without overflow.
uint64_t ns_to_hsa_ticks(uint64_t ns, uint64_t timestamp_freq_hz) noexcept;

struct AqlReplayPlan {
    AqlReplayMode mode = AqlReplayMode::Off;
    AqlCompileOptions options;
    std::vector<AqlPacketTemplate> packets; // Execution order [0..N-1]
    std::vector<uint32_t> exec_order;       // exec_index -> DependencyDag::nodes index
    std::vector<int32_t> remapped_done_bank;// DAG node index -> -1 if unused, else [0..max_banks_per_wave-1]
    KernargSlabLayout slab;
    uint32_t required_ring_capacity = 0;
    AqlCompileStats stats;

    // Copies initial kernarg payloads into a 64-byte aligned host/WC slab buffer and zero-pads slots.
    bool init_slab_defaults(void* slab_base,
                            size_t slab_bytes,
                            const DependencyDag& dag,
                            std::string* err = nullptr) const;

    // Binds GPU-visible slab base address into packet kernarg_address fields.
    bool bind_kernarg_slab(uint64_t gpu_slab_base_addr, std::string* err = nullptr);

    // Sets completion_signal on the final packet only and clears all intermediate completion signals.
    void bind_completion_signal(uint64_t signal_handle) noexcept;

    // Patches a dynamic argument slot in-place inside the persistent kernarg slab.
    bool patch_dynamic_args(void* slab_base,
                            size_t slab_bytes,
                            uint32_t exec_index,
                            KernargSlotTag tag,
                            const void* data,
                            uint32_t byte_size,
                            uint32_t user_id = 0,
                            std::string* err = nullptr) const;

    bool patch_dynamic_arg_by_node(void* slab_base,
                                   size_t slab_bytes,
                                   uint32_t node_index,
                                   KernargSlotTag tag,
                                   const void* data,
                                   uint32_t byte_size,
                                   uint32_t user_id = 0,
                                   std::string* err = nullptr) const;
};

// Compiles a DependencyDag into a topologically sorted, fence-checked AQL replay template.
// Rejects Off mode, empty DAGs, cycles, invalid node/slot dimensions, alignment overflows,
// and overlapping kernarg patch slots.
bool compile_aql_template(const DependencyDag& dag,
                          AqlReplayMode mode,
                          AqlReplayPlan* out_plan,
                          std::string* err = nullptr,
                          const AqlCompileOptions& options = {});

// Independent safety auditor: verifies topo order, 64B slab invariants, ring capacity,
// final completion BARRIER=1 (when N > 1), SYSTEM acquire on packet [0]/root wave/host-updated nodes,
// SYSTEM release on final/host_visible_output nodes, and zero illegal fence/barrier elisions.
bool validate_aql_plan(const DependencyDag& dag,
                       const AqlReplayPlan& plan,
                       std::string* err = nullptr);

struct EmitResult {
    bool ok = false;
    uint64_t base_dispatch_id = 0;
    uint64_t end_dispatch_id = 0;
    uint64_t doorbell_value = 0;
    uint32_t packets_emitted = 0;
    uint32_t doorbell_rings = 0;
    const char* error = "";
};

// Astra W81-03a: 3-state replay outcome distinguishing safe pre-submit failures (where
// hipGraphLaunch fallback is legal) from post-submit timeouts / unknown GPU state (where
// launching a second graph on live GPU state would cause double execution, KV corruption, or UAF).
enum class ReplayOutcome : uint8_t {
    NotSubmitted = 0,     // Safe: zero packets rung on the GPU queue; hipGraphLaunch fallback allowed
    Completed = 1,        // Success: completion signal observed with SYSTEM scope
    SubmittedUnknown = 2, // UNSAFE: packets may still be in flight; quarantine & abort (NO fallback!)
};

inline constexpr bool replay_allows_hip_fallback(ReplayOutcome outcome) noexcept {
    return outcome == ReplayOutcome::NotSubmitted;
}

// Pure-C++ classification of an emit failure using actual ring-emission counters.
inline constexpr ReplayOutcome classify_emit_failure(uint32_t packets_emitted,
                                                     uint32_t doorbell_rings) noexcept {
    return (packets_emitted == 0u && doorbell_rings == 0u)
               ? ReplayOutcome::NotSubmitted
               : ReplayOutcome::SubmittedUnknown;
}

// Pure-C++ teardown quiesce predicate shared by HsaReplayQueue::destroy() and
// HsaDualReplayQueue::destroy() so shared-pool mode NEVER defaults q_quiesced = true when
// queue_ == nullptr and a poisoned/unquiesced lease or lifecycle exists.
inline constexpr bool evaluate_teardown_quiesce(bool is_shared_pool,
                                                bool lifecycle_poisoned,
                                                bool lifecycle_awaiting,
                                                bool pool_quarantined,
                                                bool hw_queue_present,
                                                bool hw_read_eq_write,
                                                bool completion_sig_done) noexcept {
    if (is_shared_pool) {
        return !lifecycle_poisoned && !lifecycle_awaiting && !pool_quarantined;
    }
    if (!hw_queue_present) {
        return !lifecycle_poisoned && !lifecycle_awaiting;
    }
    return hw_read_eq_write && (!lifecycle_poisoned || completion_sig_done);
}

// Abstraction over an HSA user-mode queue ring so emission ordering & wraparound can be tested on CPU.
struct RingView {
    uint8_t* base_address = nullptr; // Must be 64-byte aligned, length capacity * 64 bytes
    uint32_t capacity = 0;           // Must be a power of 2
    std::function<uint64_t()> load_read_index;
    std::function<uint64_t()> load_write_index;
    std::function<void(uint64_t)> store_write_index_release;
    std::function<void(uint64_t)> ring_doorbell_release;
    uint64_t* cached_read_index = nullptr; // Optional monotonic read_dispatch_id cache (skips scacquire load when free >= n)
};

// Emits packets [1..N-1] completely first, writes packet [0] body, publishes packet [0] header
// with std::memory_order_release LAST, advances write_dispatch_id ONCE, and rings doorbell ONCE.
class AqlRingEmitter {
public:
    static EmitResult emit_batch(const RingView& ring, const AqlReplayPlan& plan) noexcept;
};

// Defaults zero timeout requests to kDefaultWaitTimeoutNs (2s guard).
constexpr uint64_t normalize_wait_timeout_ns(uint64_t requested_ns) noexcept {
    return requested_ns == 0 ? kDefaultWaitTimeoutNs : requested_ns;
}

// ============================================================================
// Astra P0-(b) Testable Queue Lifecycle & Monotonic Timestamp Deadline Guard
// ============================================================================
// Encapsulates submission gating, signal-reset race prevention, monotonic HSA
// timestamp retry loops, poisoning on timeout, and safe quiesce-before-free
// teardown (refusing to free kernarg/signal memory if GPU fails to quiesce).
class QueueLifecycleGuard {
public:
    bool can_reset_signal(std::string* err = nullptr) const noexcept;
    bool can_submit(std::string* err = nullptr) const noexcept;
    void mark_submitted() noexcept { awaiting_completion_ = true; }
    void mark_completed() noexcept { awaiting_completion_ = false; }
    void mark_poisoned() noexcept { poisoned_ = true; }
    void reset_for_init() noexcept {
        poisoned_ = false;
        awaiting_completion_ = false;
    }

    bool is_poisoned() const noexcept { return poisoned_; }
    bool is_awaiting_completion() const noexcept { return awaiting_completion_; }

    // Retries `wait_fn(remaining_ticks)` against monotonic HSA timestamp `now_ticks_fn()` until
    // `expected` is observed or the monotonic deadline expires. On timeout, poisons the queue and
    // invokes `on_timeout_inactivate()`.
    bool wait_until_deadline(uint64_t timeout_ns,
                             uint64_t timestamp_freq_hz,
                             int64_t expected,
                             const std::function<uint64_t()>& now_ticks_fn,
                             const std::function<int64_t(uint64_t wait_ticks)>& wait_fn,
                             const std::function<void()>& on_timeout_inactivate,
                             std::string* err = nullptr) noexcept;

    // Safe teardown policy: returns true ONLY when it is memory-safe to destroy signals and free
    // kernarg/ring slabs (no live GPU queue can still read them). If work is pending and not poisoned,
    // attempts a bounded drain first; if poisoned or drain/destroy fails, returns false (leak safely
    // rather than UAF a hung GPU).
    bool prepare_safe_teardown(uint64_t drain_timeout_ns,
                               const std::function<bool(uint64_t timeout_ns)>& drain_fn,
                               const std::function<bool()>& inactivate_and_destroy_queues_fn,
                               const std::function<bool()>& queues_quiesced_fn) noexcept;

private:
    bool poisoned_ = false;
    bool awaiting_completion_ = false;
};

// ============================================================================
// AMDGPU Code Object V5 (COV5) Metadata Parser, Offload Unbundler & Packer
// ============================================================================
enum class Cov5ValueKind : uint8_t {
    ByValue = 0,
    GlobalBuffer = 1,
    DynamicSharedPointer = 2,
    Sampler = 3,
    Image = 4,
    Pipe = 5,
    Queue = 6,
    HiddenBlockCountX = 10,
    HiddenBlockCountY = 11,
    HiddenBlockCountZ = 12,
    HiddenGroupSizeX = 13,
    HiddenGroupSizeY = 14,
    HiddenGroupSizeZ = 15,
    HiddenRemainderX = 16,
    HiddenRemainderY = 17,
    HiddenRemainderZ = 18,
    HiddenGlobalOffsetX = 19,
    HiddenGlobalOffsetY = 20,
    HiddenGlobalOffsetZ = 21,
    HiddenGridDims = 22,
    HiddenDynamicLdsSize = 23,
    HiddenPrintfBuffer = 24,
    HiddenHostcallBuffer = 25,
    HiddenMultigridSyncArg = 26,
    HiddenHeapV1 = 27,
    HiddenDefaultQueue = 28,
    HiddenCompletionAction = 29,
    HiddenPrivateBase = 30,
    HiddenSharedBase = 31,
    HiddenQueuePtr = 32,
    HiddenNone = 33,
    Unknown = 255,
};

constexpr bool cov5_value_kind_is_hidden(Cov5ValueKind kind) noexcept {
    const uint8_t v = static_cast<uint8_t>(kind);
    return v >= 10u && v <= 33u;
}

Cov5ValueKind parse_cov5_value_kind(std::string_view kind_str) noexcept;
uint32_t expected_cov5_hidden_arg_size(Cov5ValueKind kind) noexcept;

struct Cov5KernelArg {
    uint32_t offset = 0;
    uint32_t size = 0;
    Cov5ValueKind kind = Cov5ValueKind::Unknown;
    std::string raw_kind;

    bool is_hidden() const noexcept { return cov5_value_kind_is_hidden(kind); }
};

struct Cov5KernelMetadata {
    std::string name;   // `.name` (mangled C++ kernel name)
    std::string symbol; // `.symbol` (usually name + ".kd")
    uint64_t kernel_object = 0;
    uint64_t symbol_vaddr = 0; // ELF symbol st_value of `.symbol` if found
    uint32_t kernarg_segment_size = 0;
    uint32_t kernarg_segment_align = 8;
    uint32_t group_segment_fixed_size = 0;
    uint32_t private_segment_fixed_size = 0;
    uint32_t max_flat_workgroup_size = 1024;
    uint32_t wavefront_size = 32;
    uint32_t sgpr_count = 0;
    uint32_t vgpr_count = 0;
    uint32_t version_major = 0;
    uint32_t version_minor = 0;
    bool uses_dynamic_stack = false;
    bool has_hidden_args = false;
    bool has_dynamic_lds_arg = false;
    bool has_unsupported_hidden_args = false;
    std::vector<Cov5KernelArg> explicit_args;
    std::vector<Cov5KernelArg> hidden_args;
};

// Parses ALL NT_AMDGPU_METADATA (type 32, owner "AMDGPU") MsgPack notes inside an AMDGPU ELF64 code object.
bool parse_amdgpu_cov5_elf(const uint8_t* elf_bytes,
                           size_t elf_size,
                           std::vector<Cov5KernelMetadata>* out_kernels,
                           std::string* err = nullptr);

// Unpacks a host HIP `.cu.o` ELF64's `.hip_fatbin` (`__CLANG_OFFLOAD_BUNDLE__`) for `target_substr` (e.g. "gfx1100").
bool extract_gfx_elf_from_hip_object(const uint8_t* obj_bytes,
                                     size_t obj_size,
                                     std::string_view target_substr,
                                     std::vector<uint8_t>* out_elf,
                                     std::string* err = nullptr);

struct Cov5PackOptions {
    uint32_t max_private_segment_bytes = 65536u;
    uint32_t max_group_segment_bytes = 65536u;
    bool allow_dynamic_lds = true;
    bool has_private_base = false;
    uint32_t private_base = 0;
    bool has_shared_base = false;
    uint32_t shared_base = 0;
    bool has_queue_ptr = false;
    uint64_t queue_ptr = 0;
};

struct Cov5DispatchDims {
    uint16_t dimensions = 3; // HIP dim3 uses 3 dimensions
    uint32_t grid_blocks_x = 1;
    uint32_t grid_blocks_y = 1;
    uint32_t grid_blocks_z = 1;
    uint16_t block_size_x = 1;
    uint16_t block_size_y = 1;
    uint16_t block_size_z = 1;
    uint32_t dynamic_lds_bytes = 0;
    uint64_t global_offset_x = 0;
    uint64_t global_offset_y = 0;
    uint64_t global_offset_z = 0;
};

struct Cov5PackedKernel {
    std::vector<uint8_t> kernarg_bytes;
    uint32_t total_group_segment_size = 0;
    uint32_t private_segment_size = 0;
    uint32_t grid_size_x = 1;
    uint32_t grid_size_y = 1;
    uint32_t grid_size_z = 1;
};

// Packs explicit kernel arguments (from hipLaunchKernel's void** params) AND all COV5 hidden arguments
// at their exact ELF `.note` metadata offsets & widths. Fails closed on unsupported hidden args,
// dynamic callstack, private scratch > threshold, LDS overflow, or explicit parameter mismatch.
bool pack_cov5_kernarg(const Cov5KernelMetadata& meta,
                       const Cov5DispatchDims& dims,
                       void* const* explicit_params,
                       size_t explicit_param_count,
                       Cov5PackedKernel* out,
                       std::string* err = nullptr,
                       const Cov5PackOptions& opts = {});

// ============================================================================
// Patch-H ExportedGraphPlan -> DependencyDag Bridge (pure C++, fail-closed)
// ============================================================================
bool build_dag_from_exported_plan(const hf::any_order::ExportedGraphPlan& exported,
                                  DependencyDag* out_dag,
                                  std::string* err = nullptr);

// ============================================================================
// Frontier-1: 2-Queue Fork/Join HSA AQL DAG Compiler, Validator & Ring Emitter
// ============================================================================
inline constexpr int32_t kDualQueueMainBankMin = 0;
inline constexpr int32_t kDualQueueMainBankMax = 3; // Queue 0 exclusively uses banks {0,1,2,3}
inline constexpr int32_t kDualQueueAuxBankMin = 4;
inline constexpr int32_t kDualQueueAuxBankMax = 7;  // Queue 1 exclusively uses banks {4,5,6,7}
inline constexpr int32_t kMasterCompletionSignalId = -2;

struct AqlDualQueueCompileOptions {
    bool one_acquire_per_wave = true;
    bool allow_bank_remap = true;
    bool fail_closed_on_unremappable_bank = true;
    uint32_t max_sync_signals = 1024u;
    uint32_t max_bank_width_per_queue = 4u; // strictly <= 4 banks per queue
    bool dedup_post_barrier_system_acquire = false;
    bool elide_gfx11_intra_agent_release = false;
    // Wave-92 T3: coarse 1-fork / 1-join tail overlap (keeps ALL trunk/RoutedMoE nodes on Q0;
    // offloads ONLY queue_hint==2 MtpTail nodes to Q1 with strictly 1 fork + 1 join signal).
    bool coarse_tail_mode = false;
    uint32_t max_cross_queue_signals = 0u; // 0 = unrestricted; coarse tail sets 2u
    // Wave-143-E: configurable minimum power-of-two ring capacity (default 4096 = legacy-identical).
    uint32_t min_ring_capacity = kMinRecommendedRingCapacity;
};

// Wave-92 T3: Pure-C++ eligibility gate shared by nemochonk_engine.cu and CPU/ASan tests.
// Fails closed to single-queue AQL-2 / hipGraph whenever replay_mode < 2 or any aliasing/incompatible
// mode (return_logits, dola, dfly21, rwf, audit, non-M654/non-disjoint scratch) is active.
struct Aql3TailOverlapInput {
    bool flag_enabled = false;
    AqlReplayMode replay_mode = AqlReplayMode::Off;
    bool level_order_enabled = false;
    bool v_mtp_spec = false;
    bool skip_p1_lmhead = false;
    bool defer_p1_mtp = false;
    bool skip_p1_commit_for_macro = false;
    bool has_verify_hiddens = false;
    bool return_logits = false;
    bool caller_needs_logits = false;
    bool dola_active = false;
    bool dfly21_active = false;
    bool rwf_verify_active = false;
    bool audit_enabled = false;
    bool lm_head_supported = false;        // M654/M854/M854_int8sym OR (w_output_.is_exl3 && M <= 8)
    bool has_disjoint_mtp_scratch = false; // d_moe_branch_scratch_ != nullptr && M <= 8 && EXL3 MTP linears
    int M = 0;
};

struct Aql3TailOverlapDecision {
    bool enable_overlap = false;
    const char* reason = "disabled";
};

constexpr Aql3TailOverlapDecision evaluate_aql3_tail_overlap_eligibility(
    const Aql3TailOverlapInput& in) noexcept {
    if (!in.flag_enabled) return {false, "NEFON_AQL3_LMHEAD_MTP_OVERLAP=0"};
    if (in.replay_mode != AqlReplayMode::Tier2Coalesced &&
        in.replay_mode != AqlReplayMode::Tier3DualQueue) {
        return {false, "requires NEFON_AQL_REPLAY >= 2"};
    }
    if (!in.level_order_enabled) return {false, "requires NEFON_GRAPH_LEVEL_ORDER=1"};
    if (!in.v_mtp_spec) return {false, "no speculative MTP tail in verify_whole"};
    if (in.skip_p1_lmhead || in.defer_p1_mtp || in.skip_p1_commit_for_macro) {
        return {false, "macro r2 skipped lm_head or MTP tail"};
    }
    if (!in.has_verify_hiddens) return {false, "d_verify_hiddens_ unavailable for fork copy"};
    if (in.return_logits || in.caller_needs_logits) return {false, "return_logits/caller_needs_logits active"};
    if (in.dola_active) return {false, "dola_active incompatible"};
    if (in.dfly21_active) return {false, "dfly21_active incompatible"};
    if (in.rwf_verify_active) return {false, "rwf_verify_active incompatible"};
    if (in.audit_enabled) return {false, "audit dumper enabled"};
    if (!in.lm_head_supported) return {false, "lm_head backend not supported for disjoint overlap"};
    if (!in.has_disjoint_mtp_scratch) return {false, "disjoint MTP scratch (d_moe_branch_scratch_) unavailable"};
    if (in.M < 1 || in.M > 8) return {false, "M out of [1,8] overlap range"};
    return {true, "ok"};
}

struct AqlDualQueueStats {
    uint32_t total_nodes = 0;
    uint32_t q0_kernel_count = 0;
    uint32_t q1_kernel_count = 0;
    uint32_t q0_barrier_and_count = 0;
    uint32_t q1_barrier_and_count = 0;
    uint32_t q0_barrier_bit_count = 0;
    uint32_t q1_barrier_bit_count = 0;
    uint32_t fork_signal_count = 0;
    uint32_t join_signal_count = 0;
    uint32_t total_sync_signals = 0;
    uint32_t remapped_bank_count = 0;
    uint32_t demoted_to_q0_count = 0;
    uint32_t required_ring_capacity_q0 = 0;
    uint32_t required_ring_capacity_q1 = 0;
    uint32_t kernarg_slab_bytes = 0;
    uint32_t acquire_none_count = 0;
    uint32_t acquire_agent_count = 0;
    uint32_t acquire_system_count = 0;
    uint32_t release_none_count = 0;
    uint32_t release_agent_count = 0;
    uint32_t release_system_count = 0;
};

struct AqlDualQueuePacketMeta {
    bool is_barrier_and = false;
    uint32_t node_index = std::numeric_limits<uint32_t>::max();      // DAG node index for KernelDispatch
    uint32_t exec_slab_index = std::numeric_limits<uint32_t>::max(); // index in shared KernargSlabLayout
    int32_t signal_out_id = -1;                                      // >=0 sync signal, -2 master completion, -1 none
    int32_t dep_signal_ids[5] = {-1, -1, -1, -1, -1};                // >=0 sync signals awaited by BarrierAnd
};

struct AqlDualQueuePlan {
    AqlReplayMode mode = AqlReplayMode::Tier3DualQueue;
    AqlDualQueueCompileOptions options;
    std::vector<AqlPacketTemplate> q0_packets;
    std::vector<AqlPacketTemplate> q1_packets;
    std::vector<AqlDualQueuePacketMeta> q0_meta;
    std::vector<AqlDualQueuePacketMeta> q1_meta;
    std::vector<uint8_t> node_queue;        // 0 = Q0, 1 = Q1 (indexed by DAG node index)
    std::vector<int32_t> remapped_done_bank;// -1 if unused, else [0..3] (Q0) or [4..7] (Q1)
    KernargSlabLayout slab;                 // Single shared 64B-aligned kernarg slab across Q0 & Q1
    uint32_t total_sync_signals = 0;
    uint32_t required_ring_capacity_q0 = 0;
    uint32_t required_ring_capacity_q1 = 0;
    AqlDualQueueStats stats;

    // Copies initial kernargs into shared 64B-aligned slab AND applies remapped Q0/Q1 counter banks.
    bool init_slab_defaults(void* slab_base,
                            size_t slab_bytes,
                            const DependencyDag& dag,
                            std::string* err = nullptr) const;

    // Binds shared GPU slab base address into all KernelDispatch packets on both Q0 and Q1.
    bool bind_kernarg_slab(uint64_t gpu_slab_base_addr, std::string* err = nullptr);

    // Binds symbolic fork/join/q1_done sync signals AND master completion signal into packet handles.
    bool bind_signals(const uint64_t* sync_signal_handles,
                      size_t sync_signal_count,
                      uint64_t master_completion_handle,
                      std::string* err = nullptr);

    bool patch_dynamic_arg_by_node(void* slab_base,
                                   size_t slab_bytes,
                                   uint32_t node_index,
                                   KernargSlotTag tag,
                                   const void* data,
                                   uint32_t byte_size,
                                   uint32_t user_id = 0,
                                   std::string* err = nullptr) const;
};

// Compiles a DependencyDag into a deadlock-free, race-free 2-Queue Fork/Join HSA AQL DAG plan:
// - Queue 0 (Main): Mixer + Shared Expert + Wide-Res + Post-Join + Master SYSTEM Completion Barrier.
// - Queue 1 (Aux):  Routed MoE / LC-DMoE branch synchronized via fine-grained fork/join signals.
// - Enforces strict disjoint g_exl3_splitk_done bank partitioning (Q0: {0..3}, Q1: {4..7}).
bool compile_dual_queue_aql_template(const DependencyDag& dag,
                                     AqlDualQueuePlan* out_plan,
                                     std::string* err = nullptr,
                                     const AqlDualQueueCompileOptions& options = {});

// Independent 2-queue safety auditor: verifies bijection of nodes, disjoint banks, combined 2-queue
// hardware graph acyclicity (zero deadlocks), happens-before & fence visibility for every explicit edge,
// implicit RAW/WAR/WAW hazard, Patch-J post-tail consumer, and final Q0/Q1 SYSTEM completion barrier.
bool validate_dual_queue_plan(const DependencyDag& dag,
                              const AqlDualQueuePlan& plan,
                              std::string* err = nullptr);

// Wave-92 T3 auditor: verifies validate_dual_queue_plan() PLUS strictly 1 fork + 1 join
// (total_sync_signals == 2), non-empty Q1, and ZERO RAW/WAW/WAR buffer hazard overlap
// between ANY Q1 kernel and ANY Q0 kernel that can execute concurrently with Q1.
bool verify_aql3_tail_plan_disjoint_and_coarse(const DependencyDag& dag,
                                               const AqlDualQueuePlan& plan,
                                               std::string* err = nullptr);

struct DualEmitResult {
    bool ok = false;
    EmitResult q0{};
    EmitResult q1{};
    const char* error = "";
};

class AqlDualRingEmitter {
public:
    // Pre-flights BOTH rings (ring space, alignment, capacity, in-flight bound) before writing anything, then emits
    // Q1 (aux) first so it immediately awaits fork signals, then Q0 (main). On any pre-flight failure nothing is
    // written to either ring, so a Q0 that lacks space can never strand Q1 on a fork BARRIER_AND.
    static DualEmitResult emit_dual_batch(const RingView& q0_ring,
                                          const RingView& q1_ring,
                                          const AqlDualQueuePlan& plan) noexcept;
};

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
struct ReplayQueueOptions {
    // Kernel arguments in VRAM. hipGraph does this whenever the CPU can reach all of VRAM (large BAR); with the slab in
    // host memory every kernel start waits for a PCIe read instead (+2.5..2.7 us/node on gfx1100!). Falls back to host
    // memory automatically without a CPU-accessible coarse-grained VRAM pool.
    bool kernargs_in_vram = true;
    // RDNA3 gfx1100 hardware invariant: AQL ring MUST stay in host memory (VRAM ring regresses 20x).
    bool enforce_host_ring_only = true;
    // Wave-81/85 runtime options:
    bool use_shared_queue_pool = false;    // NEFON_AQL_SHARED_QUEUE_POOL=1
    bool skip_clean_kernarg_flush = true;  // Dirty-flagged VRAM PCIe BAR flush skip on immutable replays
    bool use_adaptive_wait = false;        // NEFON_AQL_ADAPTIVE_WAIT=1
    uint8_t fence_opt_level = 0u;          // NEFON_AQL_FENCE_OPT (0=conservative, 1=sys-acq dedup, 2=gfx11 GL2 rel elide)
    bool coarse_tail_mode = false;         // Wave-92 T3: NEFON_AQL3_LMHEAD_MTP_OVERLAP coarse 1-fork/1-join tail overlap
    uint32_t min_ring_capacity = kMinRecommendedRingCapacity; // Wave-143-E: NEFON_B4_AQL2_RING_SIZE (4096..32768, pow2)

    static constexpr ReplayQueueOptions recommended_rdna3() noexcept {
        ReplayQueueOptions o{};
        o.kernargs_in_vram = true;
        o.enforce_host_ring_only = true;
        o.skip_clean_kernarg_flush = true;
        return o;
    }
};

// Dynamic dlopen/dlsym bridge to hsa_ven_amd_loader_1_03_pfn_t + ELF .note COV5 metadata introspection.
class HsaCodeObjectCatalog {
public:
    HsaCodeObjectCatalog();
    ~HsaCodeObjectCatalog();

    HsaCodeObjectCatalog(const HsaCodeObjectCatalog&) = delete;
    HsaCodeObjectCatalog& operator=(const HsaCodeObjectCatalog&) = delete;

    // Process-wide shared catalog singleton (13.4 MiB flat across all AqlReplaySession builds;
    // initialized once per GPU agent and refreshed only on lookup miss).
    static HsaCodeObjectCatalog& shared();

    // Initializes dynamic loader table and indexes all loaded agent code objects for `gpu_agent`.
    bool init(hsa_agent_t gpu_agent, std::string* err = nullptr);
    // Thread-safe fast path: skips rescanning when already initialized for `gpu_agent`.
    bool ensure_initialized(hsa_agent_t gpu_agent, std::string* err = nullptr);
    bool refresh(std::string* err = nullptr);
    bool is_ready() const noexcept;
    // Releases the code-object index (ELF metadata of every loaded kernel) and the loader handle; the catalog is
    // not ready afterwards. AqlReplaySession keeps shared() resident across builds; direct callers can still clear().
    void clear() noexcept;
    size_t indexed_kernel_count() const noexcept;

    // Resolves a HIP kernel function pointer + mangled name to its COV5 metadata + live kernel_object.
    bool resolve_kernel(const void* hip_fn,
                        std::string_view mangled_name,
                        Cov5KernelMetadata* out,
                        std::string* err = nullptr);

    // Queries equivalent host-readable pointer for a device code-object address via hsa_ven_amd_loader.
    bool query_host_address(const void* device_address, const void** host_address) const noexcept;

    // Produces a KernargSnapshotFn callback ready for hf::any_order::Scope(stream, &exported, fn).
    hf::any_order::KernargSnapshotFn make_snapshot_fn(const Cov5PackOptions& opts = {});

private:
    bool init_locked(hsa_agent_t gpu_agent, std::string* err);
    bool refresh_locked(std::string* err);
    void clear_locked() noexcept;

    struct LoaderApi;
    mutable std::mutex mu_;
    std::unique_ptr<LoaderApi> api_;
    hsa_agent_t gpu_agent_{};
    bool ready_ = false;
    std::unordered_map<std::string, Cov5KernelMetadata> by_name_;
    std::unordered_map<const void*, std::string> fn_to_name_;
};

// RAII wrapper for a real amdkfd HSA user-mode queue + persistent kernarg slab + completion signal.
// Enforces HOST ring + optional VRAM kernargs, PCI BDF GPU matching, monotonic HSA timestamp-tick
// deadline waits, queue poisoning on timeout, and strict drain-before-free teardown order.
class HsaReplayQueue {
public:
    HsaReplayQueue() = default;
    ~HsaReplayQueue();

    HsaReplayQueue(const HsaReplayQueue&) = delete;
    HsaReplayQueue& operator=(const HsaReplayQueue&) = delete;

    bool init(uint32_t min_ring_capacity,
              size_t kernarg_slab_bytes,
              std::string* err = nullptr,
              const PciBdf* target_pci = nullptr,
              const ReplayQueueOptions& options = {});

    void destroy() noexcept;

    bool is_ready() const noexcept {
        if (use_shared_queue_pool_) {
            return kernarg_slab_ != nullptr && !lifecycle_.is_poisoned();
        }
        return queue_ != nullptr && !lifecycle_.is_poisoned();
    }
    bool is_poisoned() const noexcept { return lifecycle_.is_poisoned(); }
    bool has_pending_work() const noexcept { return lifecycle_.is_awaiting_completion(); }
    uint64_t timestamp_freq_hz() const noexcept { return timestamp_freq_hz_; }
    const PciBdf& matched_pci() const noexcept { return matched_pci_; }
    hsa_agent_t gpu_agent() const noexcept { return gpu_agent_; }
    hsa_queue_t* queue() const noexcept { return queue_; }
    void* kernarg_slab() const noexcept { return kernarg_slab_; }
    size_t kernarg_slab_bytes() const noexcept { return kernarg_slab_bytes_; }
    bool kernargs_in_vram() const noexcept { return kernargs_in_vram_; }
    bool uses_shared_queue_pool() const noexcept { return use_shared_queue_pool_; }
    bool uses_adaptive_wait() const noexcept { return use_adaptive_wait_; }
    bool is_pool_quarantined() const noexcept { return pool_quarantined_; }
    bool unquiesced_leaked() const noexcept { return unquiesced_leaked_; }
    void mark_poisoned() noexcept { lifecycle_.mark_poisoned(); }
    hsa_signal_t completion_signal() const noexcept { return completion_signal_; }

    void mark_kernarg_slab_dirty() noexcept { kernarg_flush_.mark_dirty(); }
    const aql2_w81::KernargFlushStats& kernarg_flush_stats() const noexcept { return kernarg_flush_.stats(); }
    const aql2_w81::AdaptiveWaitStats& adaptive_wait_stats() const noexcept { return adaptive_wait_.stats(); }
    static aql2_w81::SharedQueuePoolStats shared_queue_pool_stats();

    // Refuses to reset if queue is poisoned or prior GPU work has not yet signaled completion.
    bool reset_completion_signal(hsa_signal_value_t value = 1, std::string* err = nullptr) noexcept;
    EmitResult emit_batch(const AqlReplayPlan& plan) noexcept;
    bool wait_completion(uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                         hsa_signal_value_t expected = 0,
                         std::string* err = nullptr) noexcept;
    bool wait_completion_adaptive(aql2_w81::GraphKind kind,
                                  uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                  hsa_signal_value_t expected = 0,
                                  std::string* err = nullptr) noexcept;
    ReplayOutcome replay_sync_pooled_ex(AqlReplayPlan& plan,
                                        aql2_w81::GraphKind kind,
                                        uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                        std::string* err = nullptr) noexcept;
    bool replay_sync_pooled(AqlReplayPlan& plan,
                            aql2_w81::GraphKind kind,
                            uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                            std::string* err = nullptr) noexcept;
    // Wave-151-A: split non-blocking submit + deferred completion wait (supports both dedicated & pooled queues).
    ReplayOutcome submit_async_ex(AqlReplayPlan& plan,
                                  aql2_w81::GraphKind kind,
                                  uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                  std::string* err = nullptr) noexcept;
    ReplayOutcome wait_pending_completion_ex(aql2_w81::GraphKind kind,
                                             uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                             std::string* err = nullptr) noexcept;
    bool has_pending_async() const noexcept { return async_pending_; }
    // Wave-152-B: true when the next submit must perform the PCIe BAR kernarg read-back flush
    // (slab in VRAM AND dirty-tracker set) — pure diagnostic read, no side effects.
    bool kernarg_flush_needed() const noexcept { return kernargs_in_vram_ && kernarg_flush_.is_dirty(); }

private:
    struct PooledLeaseHolder;
    // Wave-152-B: single-sourced submit-side flush decision (was 3 duplicated if/else blocks).
    // Decision table: w152b::should_flush_kernarg_slab(kernargs_in_vram_, kernarg_flush_.is_dirty(), skip_clean_kernarg_flush_).
    void flush_kernarg_slab_for_submit() noexcept;
    bool hsa_initialized_by_us_ = false;
    bool use_shared_queue_pool_ = false;
    bool skip_clean_kernarg_flush_ = false;
    bool use_adaptive_wait_ = false;
    bool pool_quarantined_ = false;
    bool unquiesced_leaked_ = false;
    bool async_pending_ = false;
    aql2_w81::GraphKind pending_kind_ = aql2_w81::GraphKind::BatchDecode;
    uint64_t pending_timeout_ns_ = kDefaultWaitTimeoutNs;
    std::unique_ptr<PooledLeaseHolder> pending_lease_;
    uint32_t min_ring_capacity_ = kMinRecommendedRingCapacity;
    uint64_t last_pooled_queue_uid_ = 0;
    uint64_t active_pooled_queue_uid_ = 0;
    uint64_t cached_read_index_ = 0;
    QueueLifecycleGuard lifecycle_{};
    aql2_w81::KernargSlabFlushTracker kernarg_flush_{};
    aql2_w81::AdaptiveWaitTracker adaptive_wait_{};
    uint64_t timestamp_freq_hz_ = 0;
    PciBdf matched_pci_{};
    hsa_agent_t gpu_agent_{};
    hsa_amd_memory_pool_t kernarg_pool_{};
    hsa_queue_t* queue_ = nullptr;
    void* kernarg_slab_ = nullptr;
    size_t kernarg_slab_bytes_ = 0;
    bool kernargs_in_vram_ = false;
    hsa_signal_t completion_signal_{};
};

// RAII wrapper for 2 HOST-ring HSA user-mode queues (q_main_ + q_aux_) sharing ONE VRAM kernarg slab,
// with reusable fork/join HSA sync signals and a master SYSTEM completion signal.
class HsaDualReplayQueue {
public:
    HsaDualReplayQueue() = default;
    ~HsaDualReplayQueue();

    HsaDualReplayQueue(const HsaDualReplayQueue&) = delete;
    HsaDualReplayQueue& operator=(const HsaDualReplayQueue&) = delete;

    bool init(uint32_t min_ring_capacity_q0,
              uint32_t min_ring_capacity_q1,
              size_t kernarg_slab_bytes,
              uint32_t sync_signal_count,
              std::string* err = nullptr,
              const PciBdf* target_pci = nullptr,
              const ReplayQueueOptions& options = ReplayQueueOptions::recommended_rdna3());

    void destroy() noexcept;

    bool is_ready() const noexcept { return q_main_ != nullptr && q_aux_ != nullptr && !lifecycle_.is_poisoned(); }
    bool is_poisoned() const noexcept { return lifecycle_.is_poisoned(); }
    bool has_pending_work() const noexcept { return lifecycle_.is_awaiting_completion(); }
    bool unquiesced_leaked() const noexcept { return unquiesced_leaked_; }
    void mark_poisoned() noexcept { lifecycle_.mark_poisoned(); }
    hsa_agent_t gpu_agent() const noexcept { return gpu_agent_; }
    void* kernarg_slab() const noexcept { return kernarg_slab_; }
    size_t kernarg_slab_bytes() const noexcept { return kernarg_slab_bytes_; }
    bool kernargs_in_vram() const noexcept { return kernargs_in_vram_; }
    bool uses_adaptive_wait() const noexcept { return use_adaptive_wait_; }
    uint64_t master_completion_handle() const noexcept { return master_signal_.handle; }
    const std::vector<uint64_t>& sync_signal_handles() const noexcept { return sync_handles_; }

    void mark_kernarg_slab_dirty() noexcept { kernarg_flush_.mark_dirty(); }
    const aql2_w81::KernargFlushStats& kernarg_flush_stats() const noexcept { return kernarg_flush_.stats(); }
    const aql2_w81::AdaptiveWaitStats& adaptive_wait_stats() const noexcept { return adaptive_wait_.stats(); }

    bool reset_signals(std::string* err = nullptr) noexcept;
    DualEmitResult emit_dual_batch(const AqlDualQueuePlan& plan) noexcept;
    bool wait_completion(uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                         hsa_signal_value_t expected = 0,
                         std::string* err = nullptr) noexcept;
    bool wait_completion_adaptive(aql2_w81::GraphKind kind,
                                  uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                  hsa_signal_value_t expected = 0,
                                  std::string* err = nullptr) noexcept;
    // Wave-151-A: split non-blocking submit + deferred completion wait.
    ReplayOutcome submit_async_ex(const AqlDualQueuePlan& plan,
                                  aql2_w81::GraphKind kind,
                                  uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                  std::string* err = nullptr) noexcept;
    ReplayOutcome wait_pending_completion_ex(aql2_w81::GraphKind kind,
                                             uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                             std::string* err = nullptr) noexcept;
    bool has_pending_async() const noexcept { return async_pending_; }
    // Wave-152-B: true when the next submit must perform the PCIe BAR kernarg read-back flush.
    bool kernarg_flush_needed() const noexcept { return kernargs_in_vram_ && kernarg_flush_.is_dirty(); }

private:
    // Wave-152-B: single-sourced submit-side flush decision (was 2 duplicated if/else blocks).
    void flush_kernarg_slab_for_submit() noexcept;
    bool hsa_initialized_by_us_ = false;
    bool skip_clean_kernarg_flush_ = false;
    bool use_adaptive_wait_ = false;
    bool unquiesced_leaked_ = false;
    bool async_pending_ = false;
    aql2_w81::GraphKind pending_kind_ = aql2_w81::GraphKind::BatchDecode;
    uint64_t pending_timeout_ns_ = kDefaultWaitTimeoutNs;
    uint64_t cached_read_index_main_ = 0;
    uint64_t cached_read_index_aux_ = 0;
    QueueLifecycleGuard lifecycle_{};
    aql2_w81::KernargSlabFlushTracker kernarg_flush_{};
    aql2_w81::AdaptiveWaitTracker adaptive_wait_{};
    uint64_t timestamp_freq_hz_ = 0;
    PciBdf matched_pci_{};
    hsa_agent_t gpu_agent_{};
    hsa_amd_memory_pool_t kernarg_pool_{};
    hsa_queue_t* q_main_ = nullptr;
    hsa_queue_t* q_aux_ = nullptr;
    void* kernarg_slab_ = nullptr;
    size_t kernarg_slab_bytes_ = 0;
    bool kernargs_in_vram_ = false;
    std::vector<hsa_signal_t> sync_signals_;
    std::vector<uint64_t> sync_handles_;
    hsa_signal_t master_signal_{};
};

// Clean 1-call Wave-77B integration facade for nemochonk_engine.cu:
// Handles 1-Queue (Tier1/Tier2) AND 2-Queue Fork/Join (Tier3), HOST ring + VRAM kernargs,
// dynamic COV5 code-object introspection, and fail-closed fallback to hipGraphLaunch.
class AqlReplaySession {
public:
    AqlReplaySession();
    ~AqlReplaySession();

    AqlReplaySession(const AqlReplaySession&) = delete;
    AqlReplaySession& operator=(const AqlReplaySession&) = delete;

    // 1. Initialize code-object catalog once per GPU agent (before capture).
    bool init_catalog(hsa_agent_t gpu_agent, std::string* err = nullptr);
    bool init_catalog_for_pci(const PciBdf* target_pci = nullptr, std::string* err = nullptr);
    hf::any_order::KernargSnapshotFn make_snapshot_fn(const Cov5PackOptions& opts = {});

    // 2. Build executable 1-queue or 2-queue replay session directly from graph_any_order::ExportedGraphPlan.
    // Returns false with diagnostic in `err` on any unsupported feature -> caller keeps hipGraphLaunch.
    bool build_from_exported_plan(const hf::any_order::ExportedGraphPlan& exported,
                                  AqlReplayMode mode,
                                  const PciBdf* target_pci = nullptr,
                                  std::string* err = nullptr,
                                  const ReplayQueueOptions& queue_opts = ReplayQueueOptions::recommended_rdna3());

    // Wave-151-A: non-blocking submit + deferred completion wait split.
    ReplayOutcome replay_submit_ex(aql2_w81::GraphKind kind,
                                   uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                   std::string* err = nullptr) noexcept;
    ReplayOutcome replay_wait_pending_ex(uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                         std::string* err = nullptr,
                                         w151a::DrainReason reason = w151a::DrainReason::Explicit) noexcept;
    bool has_pending_async() const noexcept { return async_fsm_.is_in_flight(); }

    // 3. Execute one full decode/verify graph step and wait for SYSTEM-scoped completion.
    //    `replay_sync_ex()` distinguishes NotSubmitted (safe hipGraphLaunch fallback) from
    //    SubmittedUnknown (timeout/post-submit error: MUST quarantine & abort, NO fallback).
    //    When NEFON_B4_AQL2_ASYNC_SUBMIT=1 and kind==BatchDecode, uses 1-step pipelined
    //    non-blocking submit (draining prior pending work first; current work drained on
    //    D2H/H2D/teardown barriers).
    ReplayOutcome replay_sync_ex(aql2_w81::GraphKind kind,
                                 uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                                 std::string* err = nullptr) noexcept;
    bool replay_sync(uint64_t timeout_ns = kDefaultWaitTimeoutNs, std::string* err = nullptr) noexcept;
    bool replay_sync(aql2_w81::GraphKind kind,
                     uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                     std::string* err = nullptr) noexcept;

    bool is_ready() const noexcept;
    bool kernargs_in_vram() const noexcept;
    AqlReplayMode active_mode() const noexcept { return mode_; }
    const AqlReplayPlan& single_plan() const noexcept { return single_plan_; }
    const AqlDualQueuePlan& dual_plan() const noexcept { return dual_plan_; }
    void destroy() noexcept;

private:
    static bool tls_drain_hook(void* ctx,
                               w151a::DrainReason reason,
                               char* err_buf,
                               size_t err_cap) noexcept;
    ReplayOutcome wait_pending_internal(uint64_t timeout_ns,
                                        std::string* err,
                                        w151a::DrainReason reason) noexcept;

    AqlReplayMode mode_ = AqlReplayMode::Off;
    AqlReplayPlan single_plan_;
    AqlDualQueuePlan dual_plan_;
    HsaReplayQueue single_queue_;
    HsaDualReplayQueue dual_queue_;
    w151a::AsyncReplayStateMachine async_fsm_{};
    aql2_w81::GraphKind last_async_kind_ = aql2_w81::GraphKind::BatchDecode;
    uint64_t last_async_timeout_ns_ = kDefaultWaitTimeoutNs;
    bool drain_hook_registered_ = false;
};
#endif

} // namespace aql_replay
} // namespace nemochonk
} // namespace hf
