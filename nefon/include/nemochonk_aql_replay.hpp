#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#endif

namespace hf {
namespace nemochonk {
namespace aql_replay {

// Feature-flag modes mapped to NEFON_AQL_REPLAY=0|1|2.
enum class AqlReplayMode : uint8_t {
    Off = 0,            // Fallback to hipGraphLaunch
    Tier1System = 1,    // Pre-baked hsa_queue_t AQL ring, SYSTEM fences, single doorbell
    Tier2Coalesced = 2, // AGENT/NONE fences on disjoint internal nodes + BARRIER bit, SYSTEM root/final
};

// Refinements for Tier-2. The defaults change nothing.
struct AqlCompileOptions {
    // Order the nodes by dependency depth instead of keeping the input order. The order is taken from the explicit
    // edges plus the buffer_accesses hazards in input order. One barrier per level, as few as the longest chain allows.
    bool level_schedule = false;
    // Only the packet that opens a wave (barrier bit) acquires; the rest of the wave uses NONE. An acquire fence
    // covers every dispatch of the agent that has not entered its active phase yet, so it covers the whole wave.
    bool one_acquire_per_wave = false;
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

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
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
    uint32_t required_ring_capacity = 0;
    uint32_t kernarg_slab_bytes = 0;
};

// Returns smallest power of 2 >= x (returns 0 on overflow).
uint32_t next_pow2_u32(uint32_t x) noexcept;

// Returns max(4096, next_pow2(2 * node_count)), or 0 on invalid/overflowing node_count.
uint32_t compute_required_ring_capacity(uint32_t node_count) noexcept;

// Checked 64-bit alignment helper rejecting overflow.
bool checked_align_up_u64(uint64_t value, uint64_t align, uint64_t* out) noexcept;

// Converts remaining nanoseconds into HSA system timestamp ticks without overflow.
uint64_t ns_to_hsa_ticks(uint64_t ns, uint64_t timestamp_freq_hz) noexcept;

struct AqlReplayPlan {
    AqlReplayMode mode = AqlReplayMode::Off;
    AqlCompileOptions options;
    std::vector<AqlPacketTemplate> packets; // Execution order [0..N-1]
    std::vector<uint32_t> exec_order;       // exec_index -> DependencyDag::nodes index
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

// Abstraction over an HSA user-mode queue ring so emission ordering & wraparound can be tested on CPU.
struct RingView {
    uint8_t* base_address = nullptr; // Must be 64-byte aligned, length capacity * 64 bytes
    uint32_t capacity = 0;           // Must be a power of 2
    std::function<uint64_t()> load_read_index;
    std::function<uint64_t()> load_write_index;
    std::function<void(uint64_t)> store_write_index_release;
    std::function<void(uint64_t)> ring_doorbell_release;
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

#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
struct ReplayQueueOptions {
    // Kernel arguments in VRAM. hipGraph does this whenever the CPU can reach all of VRAM (large BAR); with the slab in
    // host memory every kernel start waits for a PCIe read instead. Falls back to host memory without a large BAR.
    bool kernargs_in_vram = false;
};

// RAII wrapper for a real amdkfd HSA user-mode queue + persistent kernarg slab + completion signal.
// Enforces PCI BDF GPU matching, HSA timestamp-tick deadline waits, queue poisoning on timeout,
// and strict teardown order: inactivate/destroy queue -> destroy signal -> free kernarg slab.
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

    bool is_ready() const noexcept { return queue_ != nullptr && !poisoned_; }
    bool is_poisoned() const noexcept { return poisoned_; }
    bool has_pending_work() const noexcept { return awaiting_completion_; }
    uint64_t timestamp_freq_hz() const noexcept { return timestamp_freq_hz_; }
    const PciBdf& matched_pci() const noexcept { return matched_pci_; }
    hsa_agent_t gpu_agent() const noexcept { return gpu_agent_; }
    hsa_queue_t* queue() const noexcept { return queue_; }
    void* kernarg_slab() const noexcept { return kernarg_slab_; }
    size_t kernarg_slab_bytes() const noexcept { return kernarg_slab_bytes_; }
    bool kernargs_in_vram() const noexcept { return kernargs_in_vram_; }
    hsa_signal_t completion_signal() const noexcept { return completion_signal_; }

    // Refuses to reset if queue is poisoned or prior GPU work has not yet signaled completion.
    bool reset_completion_signal(hsa_signal_value_t value = 1, std::string* err = nullptr) noexcept;
    EmitResult emit_batch(const AqlReplayPlan& plan) noexcept;
    bool wait_completion(uint64_t timeout_ns = kDefaultWaitTimeoutNs,
                         hsa_signal_value_t expected = 0,
                         std::string* err = nullptr) noexcept;

private:
    bool hsa_initialized_by_us_ = false;
    bool poisoned_ = false;
    bool awaiting_completion_ = false;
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
#endif

} // namespace aql_replay
} // namespace nemochonk
} // namespace hf
