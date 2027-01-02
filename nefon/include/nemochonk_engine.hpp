#pragma once
#include "nemochonk_w124_b4_prefill_turbo.hpp"

#include "nemochonk_exemplar_draft.hpp"
#include "nemochonk_kv_scratch_mirror.hpp"
#include "nemochonk_lastkv_reclaim.hpp"
#include "arena_allocator.cuh"
#include "cache_scout.hpp"
#include "evict_planner.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_decensor.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_dsa_str.hpp"
#include "nemochonk_lora.hpp"
#include "nemochonk_moe_pool.cuh"
#include "nemochonk_quant.cuh"
#include "nemochonk_q4_trunk.cuh"
#include "nemochonk_runtime_lora.cuh"
#include "nemochonk_w132_a_per_row_lora.hpp"
#include "nemochonk_w134_c_zero_sync_draft_verify.hpp" // Wave-134-C: zero-sync draft->verify packet (pure C++20)
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"    // Wave-135-C: on-device decensor/LoRA-phase/SpecSplice (pure C++20)
#include "nemochonk_w136_b_mtp_turbo.hpp"              // Wave-136-B: MTP conf-stop + SpecSplice/EMA skip (pure C++20, default OFF)
#include "nemochonk_w136_c_gdp_launch_collapse.hpp"    // Wave-136-C: B=4 GDP launch-collapse audit + decay/beta fullocc (pure C++20)
#include "nemochonk_w138_f_graph_mem_healer.hpp"       // Wave-138-F: graph-pool trim/reset self-healer (pure C++20)
#include "nemochonk_w142_a_elastic12_draft.hpp"        // Wave-145-A: canonical-sort gate + key tracker (pure C++20)
#include "nemochonk_w143_e_b4_aql2_zero_exec.hpp"      // Wave-145-A: zero-exec plan validator (pure C++20)
#include "nemochonk_w153_a_aql2_verify_zeroexec_and_hybmin8.hpp" // Wave-153-A: BatchVerify zero-exec FSM + hybrid_min planner
#include "nemochonk_lora_singlepass.cuh"
#include "nemochonk_lora_qkv_2stage.cuh"
#include "nemochonk_lora_zero_qkv_hotswap.hpp"
#include "nemochonk_gdp_wy_shadow.cuh"
#include "nemochonk_lm_head_654_runtime.hpp"
#include "nemochonk_dp_mtp_tree.hpp"
#include "nemochonk_dh16_tree2.hpp"
#include "m56_fast_path.hpp"
#include "nemochonk_ingraph_step0.hpp"
#include "nemochonk_v4_ingraph_dice_nowait.hpp"
#include "nemochonk_mtp_wideres_tap.hpp"
#include "nemochonk_lazy_kv_ring.hpp"
#include "nemochonk_page_balsa64.cuh"
#include "prefix_disk_spill.hpp"
#include "prefix_hash.hpp"
#include "nemochonk_slot_prefix.hpp"
#include "nemochonk_audit_dump.hpp"
#include "nemochonk_avx512_indexer.hpp"
#include "nemochonk_router_thermo.hpp"
#include "nemochonk_router_int8.hpp"
#include "nemochonk_tool_schema_index.hpp"
#include "nemochonk_v4_nested_adapter.cuh"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w114_prefill_pack.hpp" // Wave-114 C: Step-5 exact byte math + NEFON_PREFILL_2048_PACK planner (pure C++20)
#include "nemochonk_w115_b4_spill_idx.hpp" // Wave-115 P0: W49A spilled B=4 host-idx stride + decode clock (pure C++20)
#include "nemochonk_w117_b4_spill_gpu_idx.hpp" // Wave-117 A: opt-in GPU idx for W49A spilled B=4 (pure C++20)
#include "nemochonk_w119_pro7_prefix_skip.hpp"
#include "nemochonk_w120_pro7_prefix_skip_http.hpp" // Wave-120 B: HTTP reset_before_prefill <-> Pro VII prefix skip (pure C++20)
#include "nemochonk_w120_sigusr1_backtrace.hpp" // Wave-120 B: lock-free SIGUSR1 live-deadlock stack dump probe (pure C++20)
#include "nemochonk_w119_rearm_scrub.hpp" // Wave-119 A: solo spill -> Hot-VRAM re-arm state scrub (pure C++20)
#include "nemochonk_w120_c_batch_rearm_guard.hpp" // Wave-120 C: legacy solo re-arm hook vs W49A batch-slot prefill (pure C++20)
#include "nemochonk_w124_decode.hpp"
#include "nemochonk_w123_b4_reuse_and_grid.hpp" // Wave-123-E: opt-in B=4 top-K reuse (idle Pro VII veto) + active-len scan grid (pure C++20)
#include "nemochonk_w123_b4_spill_graphs.hpp" // Wave-123 F: opt-in HIP graph capture/replay for W49A spilled B=4 verify & decode on fixed mapped pointers (pure C++20)
#include "nemochonk_w125_b4_vram_box64.hpp" // Wave-125-A: opt-in 17 MiB Box64 in XTX VRAM for the spilled B=4 DSA indexer (NEFON_B4_VRAM_BOX64_INDEX; pure C++20 + HIP launcher decl)
#include "nemochonk_w128_b_pkt_sampler.hpp"
#include "nemochonk_w138_c_graph_key_collapse.hpp" // Wave-138-C: per-field b4_spill_graph key churn histogram + safe pkt-collapse helpers (pure C++20)
#include "nemochonk_w125_b_specdepth_kvstash.hpp" // Wave-125-B: per-slot SpecDepth + V4 m=2..k active-row compaction + DSA K4V2 gather stash (pure C++20)
#include "nemochonk_w129_a_vram_idx_mtp_tau.hpp" // Wave-129A: Elastic XTX GDDR6 VRAM Index Pool for spilled B=4 + MTP-1L-only TVD=0 Top-K Tau/MinK (pure C++20)
#include "nemochonk_w144_a_pro7_segb4_splitk.hpp" // Wave-144-A: segB4 9-segment B=4 spill-graph policy + Pro-VII remote split-K M=12 online-LSE merge + bounded LRU cache (pure C++20, zero external deps)
#include "v4_macro_r2_w91_policy.hpp"
#include "nemochonk_v4_macro_zero_lmhead_halt.hpp"
#include "nemochonk_v4_speed_bridges.cuh"
#include "nemochonk_v4_leapstep.hpp"
#include "nemochonk_tool_tombstone.hpp"
#include "v4_pair_mall_policy.hpp"
#include "nemochonk_longctx_zero_collapse.hpp"
#if defined(__HIPCC__) || defined(__CUDACC__) || defined(NEFON_USE_HIP)
namespace hf::nemochonk::v4_speed {
void launch_w80_lc_rmsnorm_wht128(
    const uint16_t* blob, int m, int pair, const uint8_t* mask,
    const float* z1, const float* z2, const float* r1, const float* r2,
    const uint16_t* keep_f16, const float* routed_norm, const half* routed_suh,
    half* x_rot_out, float eps, const int32_t* d_early_stop,
    cudaStream_t stream, bool use_silu = false,
    void* multicta_scratch = nullptr, int multicta_cap_rows = 0);
void launch_w80_gate_early_stop_mshared(
    const uint16_t* blob, int m, const float* h, const float* scalars, float tau,
    float* scratch_mid, int32_t* scratch_done,
    uint8_t* mask_out, int32_t* d_early_stop, int32_t* counters,
    cudaStream_t stream);
void launch_w80_cd_dab_fused(
    const uint16_t* blob, int m, const uint8_t* mask,
    const float* base, const float* v4, float* out,
    cudaStream_t stream, float* scratch_mid = nullptr);
} // namespace hf::nemochonk::v4_speed
#endif
#include "nemochonk_v4_prefix_cache.hpp"
#include "nemochonk_v4_tail_snap_align.hpp"
#include "nemochonk_linear_kv_stage.hpp" // Wave-109 Track D: double-buffered linear pinned-bounce KV staging
#include "nemochonk_linear_idx_stage.hpp" // Wave-110 Track D: double-buffered linear pinned-bounce INT4 idx staging
#include "nemochonk_batch_unlock_policy.hpp"
#include "nemochonk_w127_a_ragged_k4.hpp"
#include "nemochonk_w126_a_router_m16_mtp.hpp" // Wave-126A: N48 root_row_mask + s_ids[256] + adaptive K=3 (M=16) + batched sparse MTP
#include "nemochonk_w127_b_mtp512_n48_trace.hpp" // Wave-127B: Zero-TTM-Cliff 512/512 MTP residency + N48 Stage-0 router trace hook
#include "nemochonk_fastloop_m8_wiring.hpp" // Wave-114-B: FastLoop M=8 host-side control plane (opt-in, read-only)
#include "nemochonk_fastloop_m8_fused.hpp" // Wave-116 Track A: FastLoop M=8 fused data-plane control core (opt-in, host-only)
#include "nemochonk_agentic_ttft.hpp"
#include "nemochonk_schnellspur.hpp"
#include "nemochonk_generation_policy.hpp"
#include "nemochonk_dh16_token_recycling.hpp"
#include "nemochonk_online_draft_ttt.hpp"
#include "safetensors_loader.hpp"
#include "session_parking.hpp"
#include "nemochonk_aql_replay.hpp" // Wave-77B: AqlReplaySession facade (HSA parts guarded by NEFON_HAS_HSA_RUNTIME)
#include "nemochonk_hugepage_pin.hpp" // Wave-79: opt-in 2-MiB THP/HugeTLB + MTYPE_NC pinned 8M KV/IdxK pools
#include "nemochonk_opticpak_runtime.hpp" // Wave-79/80: On-demand OpticPak 756x756 vision runtime (0 B permanent VRAM)
#include "nemochonk_opticpak_logm_merge.hpp" // Wave-95: Invention X post-prefill NoPE-DSA +ln(m) KV merge (0 B when OFF)
#include "nemochonk_omni_shm.hpp"         // Wave-80: Omni EmbedOverrideTable + OmniPrefillRequest + block digests
#include "nemochonk_mflashkv_gpu.cuh"     // Wave-79/80: opt-in 4-way CLOCK pure-GPU VRAM KV cache inside d_vram_idx_slab_
#include "nemochonk_lantern_hola_fas.hpp" // Wave-87 T3: opt-in Lantern-HOLA-FAS (GDP-H3 surprise + M18-2 u_l + Lantern)
#include "nemochonk_specdepth_policy.hpp" // Wave-92 Part A: opt-in Entropy-Coupled-SpecDepth (#7)
#include "nemochonk_surprise_kv_pool.hpp" // Wave-92 Part B: opt-in Surprise-Escalated-KV (#8)
#include "nemochonk_batch_mtp_slots.hpp"  // Wave-82 B3: pure-C++ per-slot Batch-MTP/DIG-MTP isolation state machine
#include "nemochonk_w81_gdp_router.cuh"   // Wave-81: opt-in 48-CTA GDP-H3 HalfDV & fused Router+MoE-Plan kernels
#include "nemochonk_wss_moe.hpp"         // Wave-87 T1: WSS-MoE Wiener-Sphere 28 KiB loader & singleton-prune config
#include "nemochonk_gdp_spectral_anchor.hpp" // Wave-88 T2: opt-in breaker-gated GDP-Spectral-Anchor loop-killer
#include "nemochonk_w146_a_f1_qkv_gate_and_mall_nt.hpp" // Wave-146-A: F1/F2/F3 live wiring + N101-H91C MALL NT guard
#include "nemochonk_tkm_mtp.hpp"           // Wave-96 T3: opt-in TKM-MTP (-0.625 MiB net VRAM, 512K-8M mirror)
#include "nemochonk_lend_mtp.hpp"          // Wave-108: opt-in LEND-DSA-MTP real-file loader & prefill skip
#include "nemochonk_sa_hcb_antiloop.hpp"   // Wave-96 T3: opt-in SA-HCB 3-layer anti-loop & DSA cycle-span mask
#include "nemochonk_dsa_gumbel_scale.hpp"  // Wave-96 T3: opt-in smooth 512K->8M alpha_h(T) Gumbel-tail scaling
#include "nemochonk_cow_prefix_arena.hpp"    // Wave-96 T4: opt-in CoW spilled-prefix reuse + dead MTP compaction + atomic NVMe spill
#include "nemochonk_ag_hybrid_transport.hpp" // Wave-97 T4 / Invention AG: opt-in position-free NoPE-DSA suffix transport
#include "nemochonk_ag_monoid.hpp"           // Wave-100 T5 / AG-Monoid: opt-in contractive rank-3 Householder-affine monoid teleportation
#include "nemochonk_super4096_8m.hpp"        // Wave-96 T4: opt-in Super4096-VRAM (<=16 MiB @ 8M) 2-level coarse indexer
#include "nemochonk_hsr_controller.hpp"      // Wave-97 T1: opt-in HSR Horizon-Speculative Retrieval (0 B perm VRAM, TVD=0)
#include "nemochonk_hsr_outer_loop.hpp"      // Wave-98 T1: live outer HSR macro-draft/verify orchestration loop
#include "nemochonk_dualccd_vcache_coindex.hpp" // Wave-98 T1: opt-in Dual-CCD 96 MiB 3D V-Cache 2M-8M CPU co-indexer
#include "nemochonk_apsc_hsr_blp.hpp"        // Wave-100 T2: opt-in APSC-HSR + BLP-Cert 0-FN async 8L co-indexing
#include "nemochonk_bp_ctc.hpp"              // Wave-100 T2: opt-in Tri-Stage BP-CTC counterfactual </think> probe
#include "nemochonk_ak5_gdp3_ring.hpp"       // Wave-97 T1: opt-in AK5 4-slot Host-RAM GDP3 loop-excision snapshot ring
#include "nemochonk_pro7_ipc_client.hpp"   // Wave-98 T2: opt-in Pro VII 16 GiB HBM2 Phase-B POSIX shm IPC client
#include "nemochonk_repo_kv_slab_5l.hpp"
#include "nemochonk_repo_kv_slab_5l_producer.hpp" // Wave-123 B: in-process slab producer
#include "nemochonk_w110b_v4_seg_graphs.hpp" // Wave-110B: V4 Segmented XTX HIP Graphs planner, eligibility, & keys
#include "nemochonk_w117_c_xtx_phase.hpp"    // Wave-117C: opt-in XTX/host 432K Pro VII per-phase profiler

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace hf {
namespace nemochonk {

// [W113_C_POLICY_BEGIN]
namespace w113c {
constexpr int root_tokens = 8192;
constexpr bool capture_root(int pos, int target) noexcept {
    return pos == root_tokens && target >= 2 * root_tokens;
}
constexpr bool small_prefix(int tokens) noexcept {
    return tokens > 0 && tokens <= 16384;
}
constexpr bool older_kv(bool shared, uint64_t stamp, bool other_shared, uint64_t other_stamp) noexcept {
    return shared != other_shared ? !shared : stamp < other_stamp;
}
constexpr bool entropy_copy(bool requested, bool mapped) noexcept {
    return requested && !mapped;
}
template<class Disk, class Cow, class Hash>
bool has_spilled_kv(const Disk& disk, const Cow& cow, const Hash& hash) {
    return disk.enabled() ? disk.has_kv(hash) : cow.enabled() && cow.has_block(hash);
}
// A checkpoint is usable only if every preceding KV block is recoverable.
// Later states can diagnose a gap, never bridge one.
template<class HasKv, class HasState>
bool collect_checkpoints(int blocks, HasKv has_kv, HasState has_state, std::vector<int>& out) {
    for (int b = 0; b < blocks; ++b) {
        if (!has_kv(b)) {
            for (; b < blocks; ++b) if (has_state(b)) return true;
            break;
        }
        if (has_state(b)) out.push_back(b);
    }
    return false;
}
} // namespace w113c
// [W113_C_POLICY_END]

// [W114_POLICY_BEGIN]
// Wave-114 P0 #2: decode checkpoints must not join the deferred prefill ladder (background
// prefix save + NVMe write-through) when there is nothing to save yet, or while it still runs.
namespace w114 {
enum class DecodeCkptAction : uint8_t { Proceed = 0, SkipNoBlock = 1, Postpone = 2 };
constexpr bool decode_ckpt_crosses_block(int old_pos, int new_pos, int blk) noexcept {
    return blk > 0 && (new_pos / blk) > ((old_pos > 0 ? old_pos : 0) / blk);
}
constexpr DecodeCkptAction decode_ckpt_action(bool enabled, bool is_decode, int old_pos, int new_pos,
                                              int blk, bool ladder_active) noexcept {
    if (!enabled || !is_decode || blk <= 0) return DecodeCkptAction::Proceed;
    if (!decode_ckpt_crosses_block(old_pos, new_pos, blk)) return DecodeCkptAction::SkipNoBlock;
    return ladder_active ? DecodeCkptAction::Postpone : DecodeCkptAction::Proceed;
}
// Lowest still-unsaved decode start position (-1 = none pending).
constexpr int decode_ckpt_effective_old(int old_pos, int pending_from) noexcept {
    return (pending_from >= 0 && pending_from < old_pos) ? pending_from : old_pos;
}
} // namespace w114
// [W114_POLICY_END]

namespace lastkv { struct RingView; }
namespace gdp_strider { template <std::size_t NumDsaLayers> class GdpGateStrider; }
namespace online_ttt {
template <std::size_t Rank, std::size_t RingCapacity, std::size_t HiddenDim, std::size_t MaxTopK, typename HiddenT>
class OnlineDraftTTTService;
}
namespace eg_looper { class EgLooperController; }
namespace longctx_8m_hub { class LongCtx8MHub; }
namespace cls_v2 { class ClsV2HippocampusRegister; }
namespace mflashkv {
class MFlashClockPageCache;
class MFlashSylvesterL4Predictor;
class MFlashLookaheadPredictor;
class MFlashPageIndex;
class AsyncPrefetchQueue;
class NvmeFileTier;
struct PrefetchBatchHandle;
struct MFlashKvPage4K;
}
namespace dfly21_rt { class DFly21LiteDrafter; }

struct NemoChonkCancelled : public std::exception {
    const char* what() const noexcept override { return "cancelled"; }
};

enum class NemoChonkBackboneQuant { Auto, FP8, Mixed, BF16 };

enum class NemoChonkKvMode : uint8_t { Auto = 0, FP8 = 1, K4V2 = 2 };

struct NemoChonkInitOptions {
    int device_id = 0;
    int max_seq_len = 32768;
    int prefill_chunk = 0; // 0 = auto (512 default; 256 for EXL3 >= 128K to guarantee 100% full-VRAM residency)
    int vram_arena_mib = 0;
    float moe_ram_gib = 0.0f;
    float moe_tail_skip = 0.0f;
    std::string kv_cache_mode = "auto";
    NemoChonkBackboneQuant backbone_quant = NemoChonkBackboneQuant::FP8;
    bool quantize_gdp_fp8 = true;
    bool quantize_lm_head_fp8 = true;
    bool q4_trunk = false;
    int max_batch_slots = 1;
    bool enable_spec_verify = true;
    bool enable_mtp = true;
    int mtp_draft_k = 0; // 0 = auto (NEFON_NEMOCHONK_DRAFT_K or default 3); 1..6 caps MTP draft depth
    int verify_k_max = 0; // 0 = auto (NEFON_VERIFY_K_MAX or mtp_draft_k, safe for 100% MoE VRAM residency); 1..MAX_SPEC_K
    int cpu_threads = 0;
    std::string prefix_disk_spill_dir;
    float prefix_disk_spill_gib = 0.0f; // 0 = auto max(4 GiB, 4 * kv_budget)
    size_t prefix_ring_ram_mib = 512;
    float prefix_kv_budget_gb = 4.0f;
    std::string lora_dir;
    float lora_scale = 1.0f;
    std::string lora_slot0_spec;      // --lora-slot0 <dir[:scale]> (reversible OPSDC alpha0 in [0.0, 1.15])
    std::string lora_slot1_spec;      // --lora-slot1 <dir[:scale]> (always-on Living Core delta_t)
    std::string opdiag_slot0_spec;    // --opdiag-slot0 <path[:scale]> (EXL3 scale-shadow delta safetensors)
    std::string opdiag_slot1_spec;    // --opdiag-slot1 <path[:scale]> (EXL3 scale-shadow delta safetensors)
    std::string opdiag_slot2_spec;    // --opdiag-slot2 <path[:scale]> (EXL3 scale-shadow delta safetensors)
    size_t lora_hotpool_mib = 128;    // NEFON_LORA_HOTPOOL_MIB (clamped [0, 1024])
    std::string runtime_lora_spec;
    float runtime_lora_scale = 1.0f;
    bool mask_reserved_992_995 = true; // Core v6 reserved Self-SoftCoT token IDs 992..995
    DecensorConfig decensor;
    std::string hot_file;
    std::string mslot_cache;
    bool dsa_kv_host = false;
};

struct NemoChonkPrefixCacheStats {
    bool enabled = false;
    int live_slots = 0;
    int max_slots = 0;
    size_t hits = 0;
    size_t misses = 0;
    size_t saves = 0;
    size_t cached_tokens = 0;
    size_t saved_tokens = 0;
    size_t evictions = 0;
    size_t disk_hits = 0;
    size_t ram_bytes = 0;
};

struct NemoChonkMoeStats {
    uint64_t hits_vram = 0;
    uint64_t hits_ram = 0;
    uint64_t hits_nvme = 0;
    uint64_t m1_graphs = 0;
    uint64_t shortcut_overlaps = 0;
    uint64_t s2_redirects = 0;
    uint64_t tail_skips = 0;
    uint64_t total_routed_slots = 0;
    uint64_t total_vram_hits = 0;
    uint64_t total_ram_misses = 0;
    uint64_t total_psr_reranks = 0;
    uint64_t dma_bytes = 0;
    size_t vram_bytes = 0;
    size_t ram_bytes = 0;
    size_t nvme_bytes = 0;
    int total_experts = 0;
    int vram_slots = 0;
    int ram_experts = 0;
    // Wave-127B: outside-arena 512/512 MTP residency telemetry
    bool   mtp_outside_arena_active = false;
    size_t mtp_outside_arena_bytes  = 0;
    double mtp_outside_probe_gbs    = 0.0;
    int    mtp_experts_resident     = 0;
    int    mtp_experts_total        = 0;
};

struct NemoChonkVerifyResult {
    int accepted = 0;
    int32_t next_token = 0;
};

// Wave-77B Track 1: pure-C++ policy of the AQL replay wiring in nemochonk_engine.cu. No HIP/HSA types, so the CPU test
// compiles this block verbatim: tests/test_w77b_engine_aql_wire_cpu.cpp includes the text between the two markers.
#if defined(__linux__) && defined(NEFON_HAS_HSA_RUNTIME)
#define NEFON_ENGINE_AQL_REPLAY 1
#else
#define NEFON_ENGINE_AQL_REPLAY 0
#endif
namespace aql_wire {
// [W77B_AQL_WIRE_BEGIN]
using aql_replay::AqlReplayMode;
using aql_replay::PciBdf;

enum class Kind : uint8_t { Verify = 0, M1 = 1, MacroR2 = 2, Draft = 3, BatchDecode = 4, BatchVerify = 5, Count = 6 };

inline constexpr const char* kind_name(Kind k) noexcept {
    switch (k) {
        case Kind::Verify: return "verify_whole";
        case Kind::M1: return "m1_whole";
        case Kind::MacroR2: return "verify_macro_r2";
        case Kind::Draft: return "draft_mtp";
        case Kind::BatchDecode: return "batch_decode";
        case Kind::BatchVerify: return "batch_verify";
        default: return "?";
    }
}

// NEFON_AQL_REPLAY: anything but 1..3 is Off (cudaGraphLaunch, as before Wave-77B).
inline constexpr AqlReplayMode clamp_mode(int env) noexcept {
    return (env >= 1 && env <= 3) ? static_cast<AqlReplayMode>(env) : AqlReplayMode::Off;
}

// Draft, BatchDecode, and BatchVerify graphs take 1-Queue Tier-2 when Tier-3 is requested (0 cross-queue sync tax).
inline constexpr AqlReplayMode mode_for(Kind k, AqlReplayMode m) noexcept {
    return (k == Kind::Draft || k == Kind::BatchDecode || k == Kind::BatchVerify)
               ? (m == AqlReplayMode::Tier3DualQueue ? AqlReplayMode::Tier2Coalesced : m)
               : m;
}

inline constexpr bool mtp_draft_default(AqlReplayMode m) noexcept { return m != AqlReplayMode::Off; }

inline std::string format_pci_bdf(const PciBdf& b) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", b.domain, b.bus, b.device, b.function);
    return buf;
}

inline constexpr bool pci_bdf_matches(const PciBdf& a, const PciBdf& b) noexcept {
    return a.domain == b.domain && a.bus == b.bus && a.device == b.device && a.function == b.function;
}

// Engine-wide state. `disabled` is for failures that no graph can survive (no HSA loader, no /dev/kfd); `kind_disabled`
// keeps one graph kind on cudaGraphLaunch after its build failed once, so a bad graph never rescans the code objects.
struct Policy {
    AqlReplayMode mode = AqlReplayMode::Off;
    bool mtp_draft = false;
    bool batch_decode = false;      // Wave-81 opt-in NEFON_AQL_BATCH_DECODE (default false)
    bool batch_verify_zero_exec = false; // Wave-153-A opt-in NEFON_B4_AQL2_VERIFY_ZERO_EXEC (default false)
    bool zerosync_bridge = false;   // Wave-81 opt-in NEFON_AQL_ZEROSYNC_BRIDGE (default false)
    bool shared_queue_pool = false; // Wave-81 opt-in NEFON_AQL_SHARED_QUEUE_POOL (default false)
    bool adaptive_wait = false;     // Wave-81 opt-in NEFON_AQL_ADAPTIVE_WAIT (default false)
    bool vram_kernargs = true;      // Wave-85 NEFON_AQL_VRAM_KERNARGS (default true = local GDDR6 VRAM slab)
    bool fast_preset = false;       // Wave-85 opt-in NEFON_AQL_FAST_PRESET (default false)
    uint8_t fence_opt = 0;          // Wave-85 opt-in NEFON_AQL_FENCE_OPT (0..2, default 0)
    bool disabled = false;
    uint8_t kind_disabled = 0;

    constexpr bool want_build(Kind k) const noexcept {
        if (mode == AqlReplayMode::Off || disabled ||
            (k != Kind::Draft && k != Kind::Verify && k != Kind::M1 &&
             k != Kind::MacroR2 && k != Kind::BatchDecode && k != Kind::BatchVerify)) {
            return false;
        }
        if ((kind_disabled >> static_cast<uint8_t>(k)) & 1u) return false;
        if (k == Kind::Draft) return mtp_draft;
        if (k == Kind::BatchDecode) return batch_decode;
        if (k == Kind::BatchVerify) return batch_verify_zero_exec;
        return true;
    }
    constexpr AqlReplayMode build_mode(Kind k) const noexcept { return mode_for(k, mode); }
    constexpr void on_env_failed() noexcept { disabled = true; }
    constexpr void on_build_failed(Kind k) noexcept { kind_disabled |= static_cast<uint8_t>(1u << static_cast<uint8_t>(k)); }
};

// One graph cache entry. The session exists exactly while its replay is usable: a failed build never attaches one, and a
// failed replay drops it, so a poisoned queue is never retried and the entry stays on cudaGraphLaunch.
template <class Session>
struct Slot {
    std::unique_ptr<Session> session;
    bool want_replay() const noexcept { return session != nullptr; }
    void attach(std::unique_ptr<Session> s) noexcept { session = std::move(s); }
    bool on_replay(bool ok) noexcept {
        if (!ok) session.reset();
        return ok;
    }
};
// [W77B_AQL_WIRE_END]
} // namespace aql_wire

// Wave-78 Track 3A: pure-C++ policy helpers for Hot-VRAM IdxK expansion (524K -> 2,097,152),
// exact 100% trunk+MTP expert reserve, DIG-MTP v2 (256 Sink + 8K/16K Sliding-Ring + 8-slot
// cyclic future-slot guard band), zero-churn hot-tier state machine, and native-8M decode gates.
// No CUDA/HIP types so tests/test_w78_engine_vram_idx_digmtp_cpu.cpp compiles this block verbatim.
namespace w78_t3a {
// [W78_T3A_POLICY_BEGIN]
inline constexpr int kMaxHotVramTierTokens = 2097152;
inline constexpr int kMinHotVramTierTokens = 65536;
inline constexpr int kHotVramSlabAutoDisableTokens = 524288;
inline constexpr int kDigMtpGuardSlots = 8;
inline constexpr int kDigMtpDefaultSinkLarge = 256;

inline constexpr int next_smaller_hot_rung(int rows) noexcept {
    constexpr int kRungs[] = {
        1572864, 1310720, 1048576, 786432, 524288, 393216, 262144, 131072, 65536};
    for (int r : kRungs) {
        if (rows > r) return r;
    }
    return 0;
}

// Extracts canonical "(layer_prefix, expert_id)" key from EXL3 expert tensor names so both
// `layers.L.feed_forward.experts.E.w1.trellis` and `model.mtp_layers.0.ffn.experts.w1_experts.E.trellis`
// account for 100% of trunk + MTP experts individually (never collapsing w1_experts/w2_experts).
inline bool extract_exl3_expert_key(
    std::string_view name, bool include_mtp, std::string& out_key)
{
    if (!include_mtp && name.find("mtp_layers.") != std::string_view::npos) {
        return false;
    }
    constexpr std::string_view kTag = ".experts.";
    const size_t tag = name.find(kTag);
    if (tag == std::string_view::npos) return false;
    std::string_view rest = name.substr(tag + kTag.size());
    constexpr std::string_view kW1 = "w1_experts.";
    constexpr std::string_view kW2 = "w2_experts.";
    if (rest.size() > kW1.size() && rest.substr(0, kW1.size()) == kW1) {
        rest.remove_prefix(kW1.size());
    } else if (rest.size() > kW2.size() && rest.substr(0, kW2.size()) == kW2) {
        rest.remove_prefix(kW2.size());
    }
    const size_t dot = rest.find('.');
    const std::string_view id = (dot == std::string_view::npos) ? rest : rest.substr(0, dot);
    if (id.empty()) return false;
    for (char c : id) {
        if (c < '0' || c > '9') return false;
    }
    out_key.clear();
    out_key.reserve(tag + kTag.size() + id.size());
    out_key.append(name.data(), tag + kTag.size());
    out_key.append(id.data(), id.size());
    return true;
}

// Reserves 100.0% of all trunk + MTP EXL3 experts (zero 2% tail trimming) plus per-expert
// descriptor structs and MoE pool scratch so raising NEFON_8M_HOT_VRAM_TIER_TOKENS never
// silently evicts a single expert.
inline size_t compute_expert_reserve_bytes(
    const std::vector<size_t>& aligned_expert_sizes,
    size_t expert_dev_struct_bytes,
    size_t moe_scratch_bytes = (4ULL << 20)) noexcept
{
    size_t total = aligned_expert_sizes.empty() ? 0ULL : moe_scratch_bytes;
    for (size_t sz : aligned_expert_sizes) {
        total += sz + expert_dev_struct_bytes;
    }
    return total;
}

// Computes exact safe 256-aligned Hot-VRAM tier token count up to 2,097,152, strictly bounded
// by remaining arena headroom after 100% experts + Step-5 buffers and pinned host budget.
inline int arm_hot_vram_tier_tokens(
    int max_seq_len,
    int req_hot_tokens,
    size_t arena_free_bytes,
    size_t expert_reserve_bytes,
    size_t reserve_step5_bytes,
    size_t idx_row_bytes,
    size_t kv_row_bytes,
    int n_idx_layers,
    int n_dsa_layers,
    size_t pinned_already_bytes,
    size_t pinned_cap_bytes,
    bool batch_slab_mode) noexcept
{
    if (batch_slab_mode || max_seq_len <= 1048576 || req_hot_tokens <= 0 ||
        n_idx_layers <= 0 || n_dsa_layers <= 0 ||
        idx_row_bytes == 0u || kv_row_bytes == 0u) {
        return 0;
    }
    const size_t total_reserve = expert_reserve_bytes + reserve_step5_bytes;
    if (arena_free_bytes <= total_reserve || pinned_already_bytes >= pinned_cap_bytes) {
        return 0;
    }
    const size_t avail_vram = arena_free_bytes - total_reserve;
    const size_t avail_pinned = pinned_cap_bytes - pinned_already_bytes;
    const size_t idx_rows = avail_vram / (idx_row_bytes * static_cast<size_t>(n_idx_layers));
    const size_t kv_rows  = avail_pinned / (kv_row_bytes * static_cast<size_t>(n_dsa_layers));
    const int clamped_req = std::clamp(req_hot_tokens, 0, std::min(kMaxHotVramTierTokens, max_seq_len));
    const size_t fit = std::min({static_cast<size_t>(clamped_req), idx_rows, kv_rows});
    const size_t aligned = (fit / 256u) * 256u;
    return (aligned >= static_cast<size_t>(kMinHotVramTierTokens)) ? static_cast<int>(aligned) : 0;
}

// ---- Wave-82 Track B1: Explicit W49A non-slab B=2..4 batch reserve & partitioning ----

inline constexpr size_t kW49aBatchSlackFloorBytes = 32ULL << 20;
inline constexpr size_t kW49aBatchSlackFloorMtpBytes = 48ULL << 20;

inline constexpr size_t w49a_batch_slack_floor_bytes(int batch_mtp_max_k) noexcept {
    return (batch_mtp_max_k >= 1) ? kW49aBatchSlackFloorMtpBytes : kW49aBatchSlackFloorBytes;
}

// Wave-108C: optional override via NEFON_W49A_BATCH_SLACK_FLOOR_MIB (0/unset = auto 32/48 MiB; nonzero clamped [12, 256] MiB).
inline size_t resolve_w49a_batch_slack_floor_bytes(int batch_mtp_max_k, const char* raw_mib) noexcept {
    if (!raw_mib || !raw_mib[0]) return w49a_batch_slack_floor_bytes(batch_mtp_max_k);
    char* end = nullptr;
    const long v = std::strtol(raw_mib, &end, 10);
    if (end == raw_mib || v <= 0) return w49a_batch_slack_floor_bytes(batch_mtp_max_k);
    const size_t clamped_mib = static_cast<size_t>(std::clamp<long>(v, 12L, 256L));
    return clamped_mib << 20;
}

inline constexpr int resolve_mtp_topk_override(int override_env, int model_top_k) noexcept {
    const int clamped = std::clamp(override_env, 0, 10);
    return (clamped > 0 && clamped < model_top_k) ? clamped : model_top_k;
}

enum class HotTierSpillDecision : uint8_t {
    NoOp = 0,
    SpillToPageable = 1,
    FailOtherSlotActive = 2,
};

inline constexpr HotTierSpillDecision decide_hot_tier_spill(
    bool hot_vram_tier_active,
    int needed_end,
    int hot_vram_tier_tokens,
    bool w49a_batch_decode,
    int max_batch_slots,
    bool other_batch_slot_active) noexcept
{
    if (!hot_vram_tier_active || needed_end <= hot_vram_tier_tokens) {
        return HotTierSpillDecision::NoOp;
    }
    if (w49a_batch_decode && max_batch_slots > 1 && other_batch_slot_active) {
        return HotTierSpillDecision::FailOtherSlotActive;
    }
    return HotTierSpillDecision::SpillToPageable;
}
inline constexpr int    kW49aBatchMinSlotHotTokens = 256;
inline constexpr int    kW49aBatchMaxSlots = 4;
inline constexpr size_t kW49aBatchLegacyPktBytes = 1280ULL;
inline constexpr size_t kW49aBatchV4M2SlotBytes = 7913472ULL;        // 7.546875 MiB (8 pairs)
inline constexpr size_t kW49aBatchV4GhostLogBytes = 983808ULL;       // 8 * 122,976 B = 0.938232 MiB
inline constexpr size_t kW49aBatchV4DraftDeltaSlotBytes = 985088ULL; // 8 * 123,136 B = 0.939453 MiB

struct W49aBatchReserveInput {
    int    max_batch_slots = 1;
    int    max_seq_len = 0;
    int    orig_spec_ring_slots = 4;
    int    new_ring_slots = 4;
    bool   baseline_deltalog_active = false;
    bool   deltalog_batch_active = false;  // Wave-84 Track C: NEFON_GDP_DELTALOG_BATCH=1
    size_t gdp_slot_bytes = 0;             // (gdp_state_elems + gdp_conv_elems) * 4
    size_t baseline_deltalog_bytes = 0;    // 32 * 3 * 122,976 B when active
    size_t deltalog_batch_bytes = 0;       // 32 * (orig_spec_ring_slots-1) * row_bytes when batch DeltaLog ON
    bool   v4_enabled = false;
    bool   wy_shadow_active = false;
    bool   wy_force_batch_only = false;
    size_t wy_arena_bytes_new = 0;         // scratch + commit_cache + qkv_hist for new wy_max_m
    size_t wy_arena_bytes_baseline = 0;    // baseline B=1 wy arena bytes (0 if V4 disabled it at B=1)
    bool   mtp_loaded = false;
    int    dig_window = 0;
    bool   dig_outside_arena = false;
    int    batch_mtp_max_k = 0;
    size_t dsa_kv_row_bytes = 256;
    size_t mtp_idx_k_row_bytes = 72;
    int    hidden_dim = 4096;
    int    vocab_size = 129280;
    int    verify_buf_rows = 8;
    bool   zerosync_bridge_active = false;
    size_t slack_floor_bytes = kW49aBatchSlackFloorBytes;
};

struct W49aBatchReserveBreakdown {
    size_t pre_hot_ring_delta_bytes = 0;
    size_t pre_hot_wy_delta_bytes = 0;
    size_t post_hot_dig_delta_bytes = 0;
    size_t outside_v4_m2_delta_bytes = 0;
    size_t outside_v4_draft_delta_bytes = 0;
    size_t outside_bmtp_ctrl_bytes = 0;
    size_t outside_verify_exp_bytes = 0;
    size_t outside_pkt_bytes = 0;
    size_t pre_hot_arena_delta_bytes = 0;
    size_t total_outside_delta_bytes = 0;
    size_t total_device_delta_bytes = 0;
    size_t slack_floor_bytes = 0;
};

inline size_t w49a_batch_mtp_ctrl_outside_bytes(
    int B, int K, int hidden_dim, int max_batch_slots_const = 4, int max_batch_spec_m = 16) noexcept
{
    if (B <= 1 || K <= 0 || hidden_dim <= 0) return 0ULL;
    const size_t H = static_cast<size_t>(hidden_dim);
    const size_t m_spec = static_cast<size_t>(B) * static_cast<size_t>(K + 1);
    const size_t b_h_bytes = static_cast<size_t>(B) * H * sizeof(float);
    const size_t cat_bytes = m_spec * (2ULL * H) * sizeof(float);
    // Exact mirror of nemochonk_engine.cu Batch-MTP control allocations (outside arena_).
    constexpr size_t kCtrlStructBytes = 1024ULL; // BatchMtpDraftCtrl conservative upper bound
    return 6ULL * b_h_bytes + cat_bytes +
           static_cast<size_t>(max_batch_slots_const) * (sizeof(int32_t) + sizeof(float) + sizeof(int32_t)) +
           kCtrlStructBytes + static_cast<size_t>(max_batch_spec_m) * 2ULL * sizeof(float);
}

inline size_t w49a_batch_verify_exp_outside_bytes(
    int B, int K, int hidden_dim, int vocab_size, int verify_buf_rows,
    bool include_topk_lp = false) noexcept
{
    if (B <= 1 || K <= 0 || hidden_dim <= 0 || vocab_size <= 0) return 0ULL;
    const int m_spec = B * (K + 1);
    if (m_spec <= verify_buf_rows) return 0ULL;
    const size_t ms = static_cast<size_t>(m_spec);
    constexpr size_t kArgmaxStage1Chunks = 512ULL;
    constexpr size_t kGpuSampleRowOutBytes = 16ULL;
    size_t bytes =
        ms * static_cast<size_t>(vocab_size) * sizeof(float) +
        ms * static_cast<size_t>(hidden_dim) * sizeof(float) +
        ms * kArgmaxStage1Chunks * (sizeof(float) + sizeof(int32_t)) +
        ms * (sizeof(int32_t) + kGpuSampleRowOutBytes);
    if (include_topk_lp) {
        constexpr size_t kTopKLogprobRowOutBytes = 256ULL;
        bytes += ms * (kTopKLogprobRowOutBytes + sizeof(int32_t));
    }
    return bytes;
}

inline W49aBatchReserveBreakdown compute_w49a_batch_reserve(
    const W49aBatchReserveInput& in) noexcept
{
    W49aBatchReserveBreakdown out{};
    if (in.max_batch_slots <= 1) return out;

    const int eff_orig_slots = std::max(1, in.orig_spec_ring_slots);
    const int eff_new_slots = std::max(eff_orig_slots, in.new_ring_slots);
    const size_t baseline_gdp = in.baseline_deltalog_active
        ? (in.gdp_slot_bytes + in.baseline_deltalog_bytes)
        : (static_cast<size_t>(eff_orig_slots) * in.gdp_slot_bytes);
    const size_t new_gdp = static_cast<size_t>(eff_new_slots) * in.gdp_slot_bytes +
        (in.deltalog_batch_active ? in.deltalog_batch_bytes : 0ULL);
    out.pre_hot_ring_delta_bytes = (new_gdp > baseline_gdp) ? (new_gdp - baseline_gdp) : 0ULL;

    if (in.wy_shadow_active) {
        const size_t base_wy = in.wy_force_batch_only ? 0ULL : in.wy_arena_bytes_baseline;
        out.pre_hot_wy_delta_bytes = (in.wy_arena_bytes_new > base_wy)
            ? (in.wy_arena_bytes_new - base_wy)
            : 0ULL;
    }

    if (in.mtp_loaded && in.batch_mtp_max_k > 0 && in.dig_window > 0 &&
        in.dig_window < in.max_seq_len && !in.dig_outside_arena) {
        const size_t extra_slots = static_cast<size_t>(in.max_batch_slots - 1);
        out.post_hot_dig_delta_bytes =
            extra_slots * static_cast<size_t>(in.dig_window) *
            (in.dsa_kv_row_bytes + in.mtp_idx_k_row_bytes);
    }

    if (in.v4_enabled) {
        const size_t base_v4 = in.baseline_deltalog_active
            ? (kW49aBatchV4M2SlotBytes + kW49aBatchV4GhostLogBytes)
            : (static_cast<size_t>(eff_orig_slots) * kW49aBatchV4M2SlotBytes);
        const size_t new_v4 = static_cast<size_t>(eff_new_slots) * kW49aBatchV4M2SlotBytes +
            (in.deltalog_batch_active ? kW49aBatchV4GhostLogBytes : 0ULL);
        out.outside_v4_m2_delta_bytes = (new_v4 > base_v4) ? (new_v4 - base_v4) : 0ULL;
        if (in.batch_mtp_max_k > 0) {
            const size_t total_drafts =
                static_cast<size_t>(in.max_batch_slots) * static_cast<size_t>(in.batch_mtp_max_k);
            out.outside_v4_draft_delta_bytes = total_drafts * kW49aBatchV4DraftDeltaSlotBytes;
        }
    }

    out.outside_bmtp_ctrl_bytes =
        w49a_batch_mtp_ctrl_outside_bytes(in.max_batch_slots, in.batch_mtp_max_k, in.hidden_dim);
    out.outside_verify_exp_bytes =
        w49a_batch_verify_exp_outside_bytes(
            in.max_batch_slots, in.batch_mtp_max_k, in.hidden_dim, in.vocab_size, in.verify_buf_rows);
    out.outside_pkt_bytes = in.zerosync_bridge_active ? 0ULL : kW49aBatchLegacyPktBytes;

    out.pre_hot_arena_delta_bytes = out.pre_hot_ring_delta_bytes + out.pre_hot_wy_delta_bytes;
    out.total_outside_delta_bytes =
        out.outside_v4_m2_delta_bytes + out.outside_v4_draft_delta_bytes +
        out.outside_bmtp_ctrl_bytes + out.outside_verify_exp_bytes + out.outside_pkt_bytes;
    out.total_device_delta_bytes =
        out.pre_hot_arena_delta_bytes + out.post_hot_dig_delta_bytes + out.total_outside_delta_bytes;
    out.slack_floor_bytes = in.slack_floor_bytes;
    return out;
}

inline int snap_hot_vram_rung_for_batch(int fit_tokens, int max_batch_slots) noexcept {
    if (fit_tokens <= 0 || max_batch_slots < 2 || max_batch_slots > kW49aBatchMaxSlots) return 0;
    const int unit = 256 * max_batch_slots;
    constexpr int kRungs[] = {
        1572864, 1310720, 1048576, 786432, 524288, 393216, 262144, 196608, 163840, 131072, 65536};
    for (int r : kRungs) {
        if (r <= fit_tokens && (r % unit) == 0 && (r / max_batch_slots) >= kW49aBatchMinSlotHotTokens) {
            return r;
        }
    }
    const int aligned = (fit_tokens / unit) * unit;
    return (aligned >= kMinHotVramTierTokens && (aligned / max_batch_slots) >= kW49aBatchMinSlotHotTokens)
        ? aligned
        : 0;
}

// Batch-aware W49A arming: preserves 100% expert_reserve_bytes + reserve_step5_bytes +
// post_hot_dig_delta_bytes + slack_floor_bytes (default 32 MiB; 48 MiB when batch_mtp_max_k >= 1). Auto-trims hot_tokens
// cleanly to a batch-divisible rung (e.g. 524,288 -> 262,144). Sets out_shortfall=true
// if even 0 hot tokens cannot satisfy the reserve (fail-closed!).
inline int arm_hot_vram_tier_tokens_for_batch(
    int max_seq_len,
    int req_hot_tokens,
    int max_batch_slots,
    size_t arena_free_bytes,
    size_t expert_reserve_bytes,
    size_t reserve_step5_bytes,
    size_t post_hot_dig_delta_bytes,
    size_t slack_floor_bytes,
    size_t idx_row_bytes,
    size_t kv_row_bytes,
    int n_idx_layers,
    int n_dsa_layers,
    size_t pinned_already_bytes,
    size_t pinned_cap_bytes,
    bool batch_slab_mode,
    bool& out_shortfall) noexcept
{
    out_shortfall = false;
    if (batch_slab_mode || max_batch_slots < 2 || max_batch_slots > kW49aBatchMaxSlots ||
        max_seq_len <= 1048576 || req_hot_tokens <= 0 ||
        n_idx_layers <= 0 || n_dsa_layers <= 0 ||
        idx_row_bytes == 0u || kv_row_bytes == 0u) {
        return 0;
    }
    const size_t total_reserve =
        expert_reserve_bytes + reserve_step5_bytes + post_hot_dig_delta_bytes + slack_floor_bytes;
    if (arena_free_bytes < total_reserve || pinned_already_bytes >= pinned_cap_bytes) {
        out_shortfall = true;
        return 0;
    }
    const size_t avail_vram = arena_free_bytes - total_reserve;
    const size_t avail_pinned = pinned_cap_bytes - pinned_already_bytes;
    const size_t idx_rows = avail_vram / (idx_row_bytes * static_cast<size_t>(n_idx_layers));
    const size_t kv_rows  = avail_pinned / (kv_row_bytes * static_cast<size_t>(n_dsa_layers));
    const int clamped_req = std::clamp(req_hot_tokens, 0, std::min(kMaxHotVramTierTokens, max_seq_len));
    const size_t fit = std::min({static_cast<size_t>(clamped_req), idx_rows, kv_rows});
    const int snapped = snap_hot_vram_rung_for_batch(static_cast<int>(fit), max_batch_slots);
    if (snapped <= 0) {
        out_shortfall = true;
        return 0;
    }
    return snapped;
}

struct W49aSlotPartition {
    int slot_stride = 0;
    int begin = 0;
    int end = 0;
};

inline constexpr W49aSlotPartition compute_w49a_slot_partition(
    int total_rows, int max_batch_slots, int slot) noexcept
{
    if (total_rows <= 0 || max_batch_slots <= 0 || slot < 0 || slot >= max_batch_slots) {
        return {};
    }
    const int stride = ((total_rows / max_batch_slots) / 256) * 256;
    if (stride <= 0) return {};
    return W49aSlotPartition{stride, slot * stride, (slot + 1) * stride};
}

// Encodes (slot_id[r], row_len[r] >= 2048) for up to 16 packed rows in disjoint-slot mode
// so graph capture never aliases slot_idx_ptr offsets or per-row hist11 flags.
inline constexpr uint64_t pack_disjoint_slot_perm_key(
    const int32_t* slot_ids, const int32_t* row_lens, int count) noexcept
{
    if (!slot_ids || !row_lens || count <= 0) return 0ULL;
    const int n = (count < 16) ? count : 16;
    uint64_t key = 0ULL;
    for (int i = 0; i < n; ++i) {
        const uint64_t s = static_cast<uint64_t>(slot_ids[i] & 0x3);
        const uint64_t h = (row_lens[i] >= 2048) ? 1ULL : 0ULL;
        const uint64_t nib = s | (h << 2) | (1ULL << 3); // bit 3 = occupied row marker
        key |= (nib << (i * 4));
    }
    return key;
}

inline constexpr bool w49a_non_slab_batch_ready_check(
    bool initialized,
    bool w49a_batch_decode,
    bool batch_slab_mode,
    int  max_batch_slots,
    bool longctx_pageable_8m_active,
    bool hot_vram_tier_active,
    int  hot_vram_tier_tokens,
    int  slot_hot_vram_cap,
    int  pageable_slot_cap,
    bool has_hot_idx_ptr,
    bool has_hot_kv_ptr,
    bool idx_points_to_hot,
    bool kv_points_to_hot,
    bool dsa_idx_is_host,
    bool has_batch_pkt) noexcept
{
    return initialized && w49a_batch_decode && !batch_slab_mode &&
           max_batch_slots >= 2 && max_batch_slots <= kW49aBatchMaxSlots &&
           longctx_pageable_8m_active && hot_vram_tier_active &&
           hot_vram_tier_tokens > 0 && slot_hot_vram_cap > 0 &&
           pageable_slot_cap > 0 && has_hot_idx_ptr && has_hot_kv_ptr &&
           idx_points_to_hot && kv_points_to_hot && !dsa_idx_is_host &&
           has_batch_pkt;
}

inline constexpr bool w49a_batch_graph_allowed(
    bool w49a_hot_ok, int B, int batch_mtp_max_k, bool wy_shadow_active, bool is_verify) noexcept
{
    if (!w49a_hot_ok || B < 2 || B > kW49aBatchMaxSlots) return false;
    if (!is_verify) {
        return true; // B=2..4 decode graph unlocked on W49A hot tier
    }
    // B=2, K=1, WY=0 verify graph unlocked on W49A hot tier.
    return (B == 2) && (batch_mtp_max_k <= 1) && !wy_shadow_active;
}

// Wave-86 T3: opt-in W49A B=2..4, K=1..4 verify/draft graph gate (WY-shadow buffers are
// device-allocated and static, so graphs remain safe). Legacy =0 delegates untouched.
inline constexpr bool w49a_batch_graph_allowed_turbo(
    bool w49a_hot_ok, int B, int batch_mtp_max_k, bool wy_shadow_active,
    bool is_verify, bool b4_studio_turbo) noexcept
{
    if (!b4_studio_turbo) {
        return w49a_batch_graph_allowed(w49a_hot_ok, B, batch_mtp_max_k, wy_shadow_active, is_verify);
    }
    return w49a_hot_ok && B >= 2 && B <= kW49aBatchMaxSlots && batch_mtp_max_k >= 0 &&
           (batch_mtp_max_k <= 3 || (batch_mtp_max_k == 4 && B <= 4));
}

// Wave-86 T3: canonical ascending slot_id order collapses B! permutations into 1 graph key.
inline constexpr int canonicalize_batch_slot_order(
    const int32_t* slot_ids, int B, int* out_perm) noexcept
{
    if (!slot_ids || !out_perm || B <= 0) return 0;
    for (int i = 0; i < B; ++i) out_perm[i] = i;
    for (int i = 1; i < B; ++i) {
        const int key_idx = out_perm[i];
        const int32_t key_slot = slot_ids[key_idx];
        int j = i - 1;
        while (j >= 0 && slot_ids[out_perm[j]] > key_slot) {
            out_perm[j + 1] = out_perm[j];
            --j;
        }
        out_perm[j + 1] = key_idx;
    }
    return B;
}

inline int resolve_vram_idx_slab_mib(
    int hot_vram_tier_tokens, const char* env_primary, const char* env_alias,
    bool hot_plus_mflash_slab = false) noexcept
{
    const long long max_mib = hot_plus_mflash_slab ? 256LL : 128LL;
    auto parse_clamped = [max_mib](const char* s, int def_v) noexcept -> int {
        if (!s || !s[0]) return def_v;
        char* endp = nullptr;
        const long long v = std::strtoll(s, &endp, 10);
        if (endp == s || *endp != '\0') return def_v;
        return static_cast<int>(std::clamp<long long>(v, 0, max_mib));
    };
    const int def_val = hot_plus_mflash_slab ? 132 : 72;
    if (env_primary && env_primary[0]) return parse_clamped(env_primary, def_val);
    if (env_alias && env_alias[0])     return parse_clamped(env_alias, def_val);
    if (hot_plus_mflash_slab) return 132;
    return (hot_vram_tier_tokens >= kHotVramSlabAutoDisableTokens) ? 0 : 72;
}

// Wave-80/81 Pillar 3: post-spill VRAM slab selector.
// ALWAYS prefer dedicated d_vram_idx_slab_ whenever it exists and fits min_needed_bytes
// (preserving Dual-Zone hot_vram_dual_zone_valid_rows_ for decode!).
// Only alias post-spill d_dsa_idx_k_hot_ when d_vram_idx_slab_ is absent (auto-disabled
// for hot >= 524K) OR genuinely too small for min_needed_bytes.
inline uint8_t* effective_vram_idx_slab(
    uint8_t* d_slab, size_t slab_bytes,
    uint8_t* d_hot, bool spilled, size_t hot_bytes,
    size_t& out_bytes,
    size_t min_needed_bytes = 0ULL) noexcept
{
    const bool slab_ok = (d_slab != nullptr && slab_bytes > 0ULL);
    const bool slab_fits = slab_ok && (min_needed_bytes == 0ULL || slab_bytes >= min_needed_bytes);
    if (slab_fits) {
        out_bytes = slab_bytes;
        return d_slab;
    }
    if (spilled && d_hot != nullptr && hot_bytes >= 2ULL * (4096ULL * 72ULL) &&
        (!slab_ok || hot_bytes > slab_bytes)) {
        out_bytes = hot_bytes;
        return d_hot;
    }
    if (slab_ok) {
        out_bytes = slab_bytes;
        return d_slab;
    }
    out_bytes = 0ULL;
    return nullptr;
}

// Wave-81: Mode-B slab compaction activates ONLY when total_pos exceeds P1-C single-shot
// capacity (e.g. >872K with mFlashKV-GPU or >1.04M without); <= single-shot capacity keeps
// P1-C async overlap + Dual-Zone intact.
inline constexpr bool w80_prefill_use_mode_b_over_p1c_single(
    bool p1c_single_fits, int total_pos, int p1c_single_rows) noexcept
{
    return !p1c_single_fits && total_pos > p1c_single_rows;
}

// Wave-81: Mode-A zero-regression adaptive pruning gate. Requires >= min_skip_pct% block
// skip on a probe chunk to stay active; otherwise bypasses tile_screen + M=64 fragmentation
// (letting full-speed OpusK2 + Q-Fold run with 0% regression) until total_pos doubles.
inline constexpr int kW80ModeAMinSkipPct = 25;

inline constexpr bool w80_mode_a_probe_should_keep_active(
    int64_t sum_active_blocks, int64_t sum_possible_blocks,
    int min_skip_pct = kW80ModeAMinSkipPct) noexcept
{
    if (sum_possible_blocks <= 0 || sum_active_blocks < 0) return false;
    if (sum_active_blocks >= sum_possible_blocks) return false;
    const int64_t skipped = sum_possible_blocks - sum_active_blocks;
    return (skipped * 100LL) >= (sum_possible_blocks * static_cast<int64_t>(min_skip_pct));
}

// Wave-83 P1: Mode-B zero-regression bypass — skip H2D/D2D slab compaction, orig-base upload,
// and Dual-Zone invalidation whenever dead-slab skip is below threshold (e.g. 41/41 = 0.00%).
inline constexpr int kW80ModeBMinSlabSkipPct = 10;

inline constexpr bool w80_mode_b_should_compact(
    uint32_t active_slabs, int num_slabs,
    uint64_t active_rows, int total_pos,
    int min_skip_pct = kW80ModeBMinSlabSkipPct) noexcept
{
    if (num_slabs <= 0 || total_pos <= 0 || active_slabs == 0u || active_rows == 0ULL) return false;
    if (active_slabs >= static_cast<uint32_t>(num_slabs)) return false;
    const int64_t skipped_slabs = static_cast<int64_t>(num_slabs) - static_cast<int64_t>(active_slabs);
    if ((skipped_slabs * 100LL) < (static_cast<int64_t>(num_slabs) * static_cast<int64_t>(min_skip_pct))) {
        return false;
    }
    if (active_rows >= static_cast<uint64_t>(total_pos)) return false;
    return true;
}

inline constexpr int w80_mode_a_next_probe_pos(int current_total_pos) noexcept {
    if (current_total_pos <= 0) return 32768;
    return (current_total_pos > (INT32_MAX / 2))
        ? INT32_MAX
        : (current_total_pos * 2);
}

// ---- DIG-MTP v2: 256 Sink + Sliding-Ring + 8-Slot Cyclic Future-Slot Guard Band ----

inline int resolve_dig_mtp_sink(
    int window, bool dig_active, bool batch_slab, const char* env_val) noexcept
{
    if (!dig_active || batch_slab || window <= 0) return 0;
    const int def_sink = (window > 2048) ? kDigMtpDefaultSinkLarge : 0;
    int req = def_sink;
    if (env_val && env_val[0]) {
        char* endp = nullptr;
        const long long v = std::strtoll(env_val, &endp, 10);
        if (endp != env_val && *endp == '\0') {
            req = static_cast<int>(std::clamp<long long>(v, 0, 65536));
        }
    }
    const int max_sink = std::max(0, std::min(window / 2, window - 256));
    return std::clamp(req, 0, max_sink);
}

inline constexpr bool dig_mtp_use_outside_arena(
    int window, bool dig_active, bool kv_is_ring, bool batch_slab) noexcept
{
    return dig_active && kv_is_ring && !batch_slab && window > 2048;
}

inline constexpr int dig_mtp_eff_guard(int cap, int sink, bool kv_is_ring) noexcept {
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    const int ring = cap - s;
    return (kv_is_ring && ring > kDigMtpGuardSlots) ? kDigMtpGuardSlots : 0;
}

inline constexpr int dig_mtp_mqa_topk(
    int cap, int topk, int sink, bool dig_active, bool kv_is_ring) noexcept
{
    if (!dig_active) return topk;
    if (kv_is_ring && cap <= topk) {
        const int g = dig_mtp_eff_guard(cap, sink, kv_is_ring);
        return std::max(1, cap - g);
    }
    return std::min(topk, cap);
}

inline constexpr int dig_mtp_phys_slot(int pos, int cap, int sink) noexcept {
    if (cap <= 0 || pos < 0) return 0;
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    if (pos < s) return pos;
    const int ring = cap - s;
    return s + ((pos - s) % ring);
}

// True iff physical slot `slot` in [0, cap) is safe to attend at current logical cursor `base`:
//   - pinned sink slots [0, S) are ALWAYS valid once written (slot <= base);
//   - ring slots [S, cap) are excluded whenever they fall inside the G-slot forward cyclic
//     guard band phys(base + 1 .. base + G) once base + G >= cap (catching BOTH wrap-boundary
//     base in [cap - G, cap - 1] and wrapped base >= cap, where rejected drafts from a prior
//     M<=8 verify round live!).
inline constexpr bool dig_mtp_slot_is_valid(
    int slot, int base, int cap, int sink, int guard) noexcept
{
    if (cap <= 0 || base < 0 || slot < 0 || slot >= cap || slot > base) return false;
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    if (slot < s) return true;
    const int ring = cap - s;
    const int g = (guard > 0 && guard < ring) ? guard : 0;
    if (g == 0 || base + g < cap) return true;
    const int base_u = (base - s) % ring;
    const int u = slot - s;
    int fwd = u - base_u;
    if (fwd < 0) fwd += ring;
    return (fwd == 0) || (fwd > g);
}

// Computes the skipped middle interval [out_sink_end, out_tail_start) during fresh prefill of `end`
// tokens so DIG-MTP v2 populates BOTH the pinned sink [0, S) AND the full trailing ring
// [end - 1 - (W - S), end - 1), skipping the overwritten middle (95%+ at 335K).
inline constexpr bool dig_mtp_prefill_skip_window(
    int end, int cap, int sink, int& out_sink_end, int& out_tail_start) noexcept
{
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    const int ring = cap - s;
    if (end <= 1 || cap <= 0 || ring <= 0 || end - 1 <= cap) {
        out_sink_end = 0;
        out_tail_start = 0;
        return false;
    }
    out_sink_end = s;
    const int tail = end - 1 - ring;
    out_tail_start = (tail > s) ? tail : s;
    return out_tail_start > out_sink_end;
}

struct DigMtpBatchSlice {
    int src_off = 0;
    int dst_slot = 0;
    int len = 0;
};

// Splits a contiguous logical write [kv_pos, kv_pos + count) into 0..3 contiguous physical writes
// into a Sink+Ring buffer of capacity `cap` and pinned sink `sink`, guaranteeing sink slots [0, S)
// are never overwritten by ring wraparound.
inline int dig_mtp_batch_write_slices(
    int kv_pos, int count, int cap, int sink, DigMtpBatchSlice out[3]) noexcept
{
    if (count <= 0 || cap <= 0 || kv_pos < 0) return 0;
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    const int ring = cap - s;
    int n_out = 0;
    int sink_n = 0;
    if (s > 0 && kv_pos < s) {
        sink_n = std::min(count, s - kv_pos);
        out[n_out++] = DigMtpBatchSlice{0, kv_pos, sink_n};
    }
    const int rem_n = count - sink_n;
    if (rem_n > 0 && ring > 0) {
        const int rem_pos = kv_pos + sink_n; // >= s
        const int r_skip = (rem_n > ring) ? (rem_n - ring) : 0;
        const int r_write = rem_n - r_skip;
        const int src_off = sink_n + r_skip;
        const int dst0 = s + ((rem_pos + r_skip - s) % ring);
        const int first_n = std::min(r_write, cap - dst0);
        const int second_n = r_write - first_n;
        if (first_n > 0) {
            out[n_out++] = DigMtpBatchSlice{src_off, dst0, first_n};
        }
        if (second_n > 0) {
            out[n_out++] = DigMtpBatchSlice{src_off + first_n, s, second_n};
        }
    }
    return n_out;
}

// ---- Bug B1: Zero-Churn Hot-Tier State Machine (eliminates 44x rows=0 double graph wipes) ----
struct HotTierZeroChurnState {
    int hot_tokens = 0;
    bool armed = false;
    bool active = false;
    bool spilled = false;
    bool rearm_pending = false;
    uint64_t spill_calls = 0;
    uint64_t zero_row_spills = 0;
    uint64_t graph_wipes = 0;

    void init(int tokens) noexcept {
        hot_tokens = tokens;
        armed = (tokens > 0);
        active = armed;
        spilled = false;
        rearm_pending = false;
    }

    // On reset_sequence(): if previously spilled, stay in pageable mode and defer hot re-arm
    // until the next request's target length is known (0 graph wipes, 0 bogus re-arm+spill!).
    void on_reset_sequence() noexcept {
        if (!armed) return;
        if (spilled) {
            rearm_pending = true;
        }
    }

    // On spill_hot_tier_to_pageable(valid_rows): transitions hot -> pageable once.
    bool on_spill(int valid_rows) noexcept {
        if (!active) return false;
        active = false;
        spilled = true;
        rearm_pending = false;
        ++spill_calls;
        if (valid_rows <= 0) ++zero_row_spills;
        ++graph_wipes;
        return true;
    }

    // Re-arms hot tier from spilled state ONLY when the upcoming sequence actually fits <= hot_tokens.
    bool rearm_from_spilled() noexcept {
        rearm_pending = false;
        if (!armed || active) return false;
        active = true;
        spilled = false;
        ++graph_wipes;
        return true;
    }

    // Called at restore_longest_prefix(restored_tokens, max_restore_tokens).
    // Returns +1 if spilled, -1 if re-armed hot, 0 if no tier transition (0 graph wipes!).
    int on_restore_prefix(int restored_tokens, int max_restore_tokens, int resident_end) noexcept {
        if (!armed) return 0;
        if (active && restored_tokens > hot_tokens) {
            on_spill(resident_end);
            return +1;
        }
        if (spilled) {
            if (restored_tokens <= hot_tokens && max_restore_tokens <= hot_tokens) {
                rearm_from_spilled();
                return -1;
            }
            rearm_pending = false;
        }
        return 0;
    }

    // Called when starting a fresh sequence of known length `target_tokens` (e.g. eval_prefill
    // after a prefix miss, or direct forward_chunk at cur_pos == 0).
    int on_begin_sequence(int target_tokens) noexcept {
        if (!armed || !rearm_pending) return 0;
        if (target_tokens <= hot_tokens) {
            rearm_from_spilled();
            return -1;
        }
        rearm_pending = false;
        return 0;
    }
};

// ---- Native-8M Decode / V4 / mFlashKV Pure Policy Gates ----

inline constexpr bool want_cpu_avx512_m1_eligible(
    int M, bool cpu_avx512_flag, bool has_indexer, bool dsa_idx_is_host,
    bool idx_native_pool_active, bool has_linear_host_idx_cache,
    bool idx_int4, int past_len, int min_pos, int num_dsa_layers) noexcept
{
    return (M == 1) && cpu_avx512_flag && has_indexer &&
           dsa_idx_is_host && !idx_native_pool_active && has_linear_host_idx_cache &&
           idx_int4 && (past_len + 1 >= min_pos) && (num_dsa_layers > 0);
}

inline constexpr bool mflashkv_bypass_under_native_pin(
    bool has_native_kv_pool, bool has_native_idx_pool,
    bool batch_slab_mode, bool cpu_mqa_explicit) noexcept
{
    return has_native_kv_pool && has_native_idx_pool && !batch_slab_mode && !cpu_mqa_explicit;
}

inline constexpr bool v4_early_stop_tier_eligible(
    bool pageable_8m_active, bool kv_native_rows_ok, bool idx_native_rows_ok) noexcept
{
    return !pageable_8m_active || (kv_native_rows_ok && idx_native_rows_ok);
}

inline constexpr bool m1_v4_eu_stash_eligible(
    int M, bool v4_loop_enabled, bool v4_m2_reuse_m1_topk,
    bool dsa_kv_is_host, bool mqa_use_topk, bool has_raw_topk,
    bool has_eu_staging, size_t eu_staging_bytes, int topk_cap, size_t kv_row_bytes) noexcept
{
    if (M != 1 || !v4_loop_enabled || !v4_m2_reuse_m1_topk || !dsa_kv_is_host ||
        !mqa_use_topk || !has_raw_topk || !has_eu_staging ||
        topk_cap <= 0 || kv_row_bytes == 0 || (kv_row_bytes & 3u) != 0u) {
        return false;
    }
    const auto al256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t need = al256(static_cast<size_t>(topk_cap) * kv_row_bytes) +
                        al256(static_cast<size_t>(topk_cap) * sizeof(int32_t));
    return need <= eu_staging_bytes;
}
// [W78_T3A_POLICY_END]
} // namespace w78_t3a

// Wave-78 Track 3B + Wave-79: pure-C++ policy & layout helpers for:
//   D1: NEFON_DSA_DUAL_ZONE_IDX (default 1) post-spill Dual-Zone [0..H) VRAM + [H..seq) PCIe split
//   D2: NEFON_DSA_SID64_DECODE (default 0) GpuSid64 + AnchorDelta-Sub15 carving inside 72 MiB slab
//   D3: NEFON_KV_HUGEPAGE_PIN (default 0) HugePagePinnedPool (2 MiB PDB0 MTYPE_NC) opt-in policy
// Zero CUDA/HIP types so tests/test_w78_sid64_engine_wire_cpu.cpp compiles this block verbatim.
namespace w78_t3b {
// [W78_T3B_POLICY_BEGIN]
inline constexpr int    kSid64BlockSize          = 64;
inline constexpr int    kSid64HeadDim            = 128;
inline constexpr int    kSid64Heads              = 4;
inline constexpr int    kSid64MaxVerifyM         = 8;
inline constexpr int    kSid64NumAnchors         = 2;
inline constexpr size_t kSid64Meta8Bytes         = 8ULL;
inline constexpr size_t kSid64AnchorQBytes       = 2112ULL;
inline constexpr size_t kSid64CtrlBytes          = 64ULL;
inline constexpr size_t kSid64SubAlignBytes      = 256ULL;
inline constexpr size_t kSid64PrefillSlabAlign   = 131072ULL * 72ULL; // 9 MiB (kSlabRowsSmall * 72 B)
inline constexpr size_t kSid64DefaultSlabBudget  = 72ULL << 20;       // 72 MiB outside-arena slab
inline constexpr int    kSid64MinBlocks          = 64;                // 4,096 tokens minimum

inline constexpr size_t sid64_align_up(size_t n, size_t a = kSid64SubAlignBytes) noexcept {
    if (a == 0ULL) return n;
    const size_t mask = a - 1ULL;
    if (n > (static_cast<size_t>(-1) - mask)) return 0ULL;
    return (n + mask) & ~mask;
}

// ---- D1: Post-Spill Dual-Zone Split Math & Zero-Stale Watermark Rules ----

struct DualZoneSplit {
    bool active = false;
    int  hot_prefix_end = 0; // [0..hot_prefix_end) in VRAM d_dsa_idx_k_hot_, [hot_prefix_end..seq) in PCIe
};

inline constexpr DualZoneSplit compute_dual_zone_split(
    bool   env_dual_zone_enabled,
    bool   idx_native_active,
    bool   idx_int4,
    int    idx_h,
    int    idx_d,
    bool   has_hot_buffer,
    int    hot_tier_tokens,
    int    valid_hot_rows,
    size_t kv_row_offset,
    int    idx_o,
    int    num_idx_layers) noexcept
{
    if (!env_dual_zone_enabled || !idx_native_active || !idx_int4 ||
        idx_h != kSid64Heads || idx_d != kSid64HeadDim || !has_hot_buffer ||
        hot_tier_tokens <= 0 || valid_hot_rows <= 0 ||
        kv_row_offset != 0ULL || idx_o < 0 || idx_o >= num_idx_layers) {
        return DualZoneSplit{false, 0};
    }
    const int clamped = (valid_hot_rows < hot_tier_tokens) ? valid_hot_rows : hot_tier_tokens;
    return DualZoneSplit{clamped > 0, clamped};
}

inline constexpr int dual_zone_watermark_on_reset() noexcept {
    return 0;
}

inline constexpr int dual_zone_watermark_on_spill(int valid_rows, int hot_tier_tokens) noexcept {
    if (hot_tier_tokens <= 0 || valid_rows <= 0) return 0;
    return (valid_rows < hot_tier_tokens) ? valid_rows : hot_tier_tokens;
}

inline constexpr int dual_zone_watermark_on_truncate(int cur_valid, int new_len) noexcept {
    if (cur_valid <= 0 || new_len <= 0) return 0;
    return (cur_valid < new_len) ? cur_valid : new_len;
}

inline constexpr int dual_zone_watermark_on_restore(
    int restored_tokens, bool mirrored_to_hot, int hot_tier_tokens) noexcept
{
    if (!mirrored_to_hot || hot_tier_tokens <= 0 || restored_tokens <= 0) return 0;
    return (restored_tokens < hot_tier_tokens) ? restored_tokens : hot_tier_tokens;
}

// ---- D2: GpuSid64 + AnchorDelta-Sub15 Carving Inside Existing 72 MiB d_vram_idx_slab_ ----

inline int resolve_vram_idx_slab_mib_with_sid64(
    int hot_vram_tier_tokens,
    const char* env_primary,
    const char* env_alias,
    bool sid64_decode_enabled,
    bool hot_plus_mflash_slab = false) noexcept
{
    const long long max_mib = hot_plus_mflash_slab ? 256LL : 128LL;
    auto parse_clamped = [max_mib](const char* s, int def_v) noexcept -> int {
        if (!s || !s[0]) return def_v;
        char* endp = nullptr;
        const long long v = std::strtoll(s, &endp, 10);
        if (endp == s || *endp != '\0') return def_v;
        return static_cast<int>(std::clamp<long long>(v, 0, max_mib));
    };
    const int def_val = hot_plus_mflash_slab ? 132 : 72;
    if (env_primary && env_primary[0]) return parse_clamped(env_primary, def_val);
    if (env_alias && env_alias[0])     return parse_clamped(env_alias, def_val);
    if (hot_plus_mflash_slab) return 132;
    if (sid64_decode_enabled) return 72;
    return (hot_vram_tier_tokens >= 524288) ? 0 : 72;
}

// Wave-96: Exact VRAM reserve deducted from arena_free_now during Hot-VRAM sizing when
// NEFON_HOT_PLUS_MFLASH_SLAB=1 so BOTH Hot-VRAM (e.g. 393K-524K) AND outside-arena
// d_vram_idx_slab_ (e.g. 132 MiB = mFlashKV-GPU + 4Mi Box64) coexist with zero OOM/overlap.
inline size_t compute_hot_plus_mflash_slab_reserve_bytes(
    bool hot_plus_mflash_slab,
    int hot_vram_tier_tokens_req,
    const char* env_primary,
    const char* env_alias,
    bool sid64_or_mflash_requested,
    size_t idx_row_bytes) noexcept
{
    if (!hot_plus_mflash_slab || idx_row_bytes == 0ULL) return 0ULL;
    const int req_mib = resolve_vram_idx_slab_mib_with_sid64(
        hot_vram_tier_tokens_req, env_primary, env_alias,
        sid64_or_mflash_requested, /*hot_plus_mflash_slab=*/true);
    if (req_mib <= 0) return 0ULL;
    const size_t align_bytes = 131072ULL * idx_row_bytes;
    const size_t raw_bytes = static_cast<size_t>(req_mib) << 20;
    const size_t slab_bytes = (raw_bytes / align_bytes) * align_bytes;
    return (slab_bytes >= 2ULL * align_bytes) ? slab_bytes : 0ULL;
}

struct Sid64SlabPlan {
    bool   valid = false;
    int    num_layers = 0;
    int    topk = 0;
    int    max_blocks = 0;
    int    max_tokens = 0;
    size_t total_slab_bytes = 0;
    size_t prefill_bytes = 0;         // [0 .. prefill_bytes) reserved for p1c prefill slab (disjoint!)
    size_t sid64_base_off = 0;        // == sid64_align_up(prefill_bytes)
    size_t sid64_used_bytes = 0;      // strictly <= total_slab_bytes - sid64_base_off
    size_t centroids_off = 0;         // [L][centroids_layer_stride]
    size_t centroids_layer_stride = 0;
    size_t meta8_off = 0;             // [L][meta8_layer_stride]
    size_t meta8_layer_stride = 0;
    size_t anc_bmax_off = 0;          // [L][anc_bmax_layer_stride] (2 * max_blocks * sizeof(uint16_t))
    size_t anc_bmax_layer_stride = 0;
    size_t anc_q_off = 0;             // [L][anc_q_layer_stride] (2 * 2112 B)
    size_t anc_q_layer_stride = 0;
    size_t prev_topk_off = 0;         // [L][prev_topk_layer_stride] (topk * sizeof(int32_t))
    size_t prev_topk_layer_stride = 0;
    size_t ctrl_off = 0;              // [L][ctrl_layer_stride] (64 B aligned to 256 B)
    size_t ctrl_layer_stride = 0;
    size_t active_blocks_off = 0;     // shared 1-layer [max_blocks * sizeof(int32_t)]
    size_t active_blocks_bytes = 0;
    size_t warm_tau_off = 0;          // shared 1-layer [kSid64MaxVerifyM * sizeof(float)]
    size_t warm_tau_bytes = 0;
};

inline constexpr size_t sid64_required_bytes_for_blocks(
    int num_layers, int topk, int blocks) noexcept
{
    if (num_layers <= 0 || topk <= 0 || blocks <= 0) return 0ULL;
    const size_t L = static_cast<size_t>(num_layers);
    const size_t B = static_cast<size_t>(blocks);
    const size_t K = static_cast<size_t>(topk);
    const size_t cent_l  = sid64_align_up(B * static_cast<size_t>(kSid64HeadDim));
    const size_t meta_l  = sid64_align_up(B * kSid64Meta8Bytes);
    const size_t bmax_l  = sid64_align_up(B * static_cast<size_t>(kSid64NumAnchors) * sizeof(uint16_t));
    const size_t ancq_l  = sid64_align_up(static_cast<size_t>(kSid64NumAnchors) * kSid64AnchorQBytes);
    const size_t ptopk_l = sid64_align_up(K * sizeof(int32_t));
    const size_t ctrl_l  = sid64_align_up(kSid64CtrlBytes);
    const size_t act_b   = sid64_align_up(B * sizeof(int32_t));
    const size_t tau_b   = sid64_align_up(static_cast<size_t>(kSid64MaxVerifyM) * sizeof(float));
    return L * (cent_l + meta_l + bmax_l + ancq_l + ptopk_l + ctrl_l) + act_b + tau_b;
}

// Carves disjoint [prefill_slab | GpuSid64] inside `total_slab_bytes` (0.00 MiB new VRAM).
// Every sub-buffer & per-layer slice is 256-byte aligned and non-overlapping for RegionTable.
inline Sid64SlabPlan carve_sid64_in_slab(
    size_t total_slab_bytes,
    int    num_layers,
    int    topk,
    int    max_seq_len,
    size_t prefill_align_bytes = kSid64PrefillSlabAlign) noexcept
{
    Sid64SlabPlan p{};
    p.total_slab_bytes = total_slab_bytes;
    p.num_layers = num_layers;
    p.topk = topk;
    if (total_slab_bytes == 0ULL || num_layers <= 0 || topk <= 0 || max_seq_len <= 0) {
        return p;
    }

    // Reserve lower half (aligned to prefill ring unit, >= 2 slots) for p1c prefill when slab >= 36 MiB;
    // for smaller slabs (< 36 MiB), dedicate the full slab to GpuSid64 so prefill never clobbers it.
    size_t prefill_bytes = 0ULL;
    if (prefill_align_bytes > 0ULL && total_slab_bytes >= 4ULL * prefill_align_bytes) {
        prefill_bytes = ((total_slab_bytes / 2ULL) / prefill_align_bytes) * prefill_align_bytes;
    }
    const size_t sid64_base = sid64_align_up(prefill_bytes);
    if (sid64_base >= total_slab_bytes) return p;
    const size_t budget = total_slab_bytes - sid64_base;

    const int max_seq_blocks = static_cast<int>(
        std::min<int64_t>(
            (static_cast<int64_t>(max_seq_len) + kSid64BlockSize - 1LL) / kSid64BlockSize,
            static_cast<int64_t>(std::numeric_limits<int>::max() / kSid64BlockSize)));
    if (max_seq_blocks <= 0) return p;

    int lo = 0;
    int hi = max_seq_blocks;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) / 2);
        if (sid64_required_bytes_for_blocks(num_layers, topk, mid) <= budget) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if (lo < kSid64MinBlocks && lo < max_seq_blocks) {
        return p; // slab too small to cover even 4K tokens -> fail closed
    }
    if (lo <= 0) return p;

    const size_t L = static_cast<size_t>(num_layers);
    const size_t B = static_cast<size_t>(lo);
    const size_t K = static_cast<size_t>(topk);

    p.prefill_bytes = prefill_bytes;
    p.sid64_base_off = sid64_base;
    p.max_blocks = lo;
    p.max_tokens = lo * kSid64BlockSize;

    p.centroids_layer_stride = sid64_align_up(B * static_cast<size_t>(kSid64HeadDim));
    p.meta8_layer_stride     = sid64_align_up(B * kSid64Meta8Bytes);
    p.anc_bmax_layer_stride  = sid64_align_up(B * static_cast<size_t>(kSid64NumAnchors) * sizeof(uint16_t));
    p.anc_q_layer_stride     = sid64_align_up(static_cast<size_t>(kSid64NumAnchors) * kSid64AnchorQBytes);
    p.prev_topk_layer_stride = sid64_align_up(K * sizeof(int32_t));
    p.ctrl_layer_stride      = sid64_align_up(kSid64CtrlBytes);
    p.active_blocks_bytes    = sid64_align_up(B * sizeof(int32_t));
    p.warm_tau_bytes         = sid64_align_up(static_cast<size_t>(kSid64MaxVerifyM) * sizeof(float));

    size_t cur = sid64_base;
    p.centroids_off     = cur; cur += L * p.centroids_layer_stride;
    p.meta8_off         = cur; cur += L * p.meta8_layer_stride;
    p.anc_bmax_off      = cur; cur += L * p.anc_bmax_layer_stride;
    p.anc_q_off         = cur; cur += L * p.anc_q_layer_stride;
    p.prev_topk_off     = cur; cur += L * p.prev_topk_layer_stride;
    p.ctrl_off          = cur; cur += L * p.ctrl_layer_stride;
    p.active_blocks_off = cur; cur += p.active_blocks_bytes;
    p.warm_tau_off      = cur; cur += p.warm_tau_bytes;

    p.sid64_used_bytes = cur - sid64_base;
    p.valid = (cur <= total_slab_bytes) && (p.max_blocks > 0);
    return p;
}

inline constexpr bool sid64_decode_step_eligible(
    bool   sid64_active,
    bool   idx_native_active,
    bool   dsa_sparse_mode,
    bool   idx_int4,
    int    idx_h,
    int    idx_d,
    int    M,
    int    past_len,
    int    topk,
    int    max_tokens,
    int    idx_o,
    int    num_layers,
    size_t kv_row_offset,
    bool   audit_enabled) noexcept
{
    return sid64_active && idx_native_active && dsa_sparse_mode && idx_int4 &&
           idx_h == kSid64Heads && idx_d == kSid64HeadDim &&
           M >= 1 && M <= kSid64MaxVerifyM &&
           past_len >= 0 && topk > 0 &&
           (past_len + M > topk) &&
           (past_len + M <= max_tokens) &&
           idx_o >= 0 && idx_o < num_layers &&
           kv_row_offset == 0ULL && !audit_enabled;
}

inline constexpr bool sid64_prefill_eager_eligible(
    bool prefill_eager_enabled,
    bool eager_i4_fast_fits,
    bool base_eligible) noexcept
{
    return prefill_eager_enabled && eager_i4_fast_fits && base_eligible;
}

inline constexpr int sid64_built_blocks_on_truncate(int cur_built, int new_len) noexcept {
    if (cur_built <= 0 || new_len <= 0) return 0;
    const int full = new_len >> 6;
    return (cur_built < full) ? cur_built : full;
}

// ---- D3: Wave-79 HugePagePinnedPool Opt-In Policy (NEFON_KV_HUGEPAGE_PIN, default 0) ----

struct HugePagePinDecision {
    bool use_hugepage_pool = false;
    bool request_noncoherent = false;
};

inline constexpr int kHugePageBatchUnlockMaxSlots = 4;

inline constexpr HugePagePinDecision resolve_hugepage_pin_policy(
    bool env_hugepage_pin,
    bool native_pin_active,
    bool is_native_linux,
    bool batch_slab_mode,
    int  max_batch_slots,
    bool env_noncoherent,
    bool batch_hugepage_unlock = false) noexcept
{
    if (!env_hugepage_pin || !native_pin_active || !is_native_linux || batch_slab_mode) {
        return HugePagePinDecision{false, false};
    }
    if (max_batch_slots > 1) {
        if (!batch_hugepage_unlock || max_batch_slots > kHugePageBatchUnlockMaxSlots) {
            return HugePagePinDecision{false, false};
        }
    }
    return HugePagePinDecision{true, env_noncoherent};
}

// ---- P1-3 (Carbon Audit): DIG-MTP Multi-Turn Restore Cursor & Valid-Floor Masking ----

struct DigMtpRestoreState {
    int mtp_kv_pos = 0;
    int valid_floor_pos = 0;
};

// When a DIG-MTP ring is cleared during restore_longest_prefix / load_session / resume_parked_session,
// preserve mtp_kv_pos = restored_tokens - 1 whenever restored_tokens > mqa_topk (guaranteed sparse MQA),
// so mtp_kv_pos_ == past_len - 1 stays TRUE (keeping in-graph v_mtp_spec + v_greedy_commit enabled AND
// preventing Turn >= 2 writes from clobbering pinned sink [0..sink)), while valid_floor_pos masks every
// unpopulated ring/sink slot < valid_floor_pos to -1.
inline constexpr DigMtpRestoreState resolve_dig_mtp_restore_cursor(
    int  restored_tokens,
    int  cap,
    int  topk,
    int  sink,
    bool dig_active,
    bool kv_is_ring) noexcept
{
    if (!dig_active || !kv_is_ring || restored_tokens <= 0 || cap <= 0 || topk <= 0) {
        return DigMtpRestoreState{0, 0};
    }
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    const int ring = cap - s;
    const int guard = (ring > 8) ? 8 : 0;
    const int mqa_topk = (cap <= topk) ? ((cap - guard > 1) ? (cap - guard) : 1) : ((topk < cap) ? topk : cap);
    if (restored_tokens > mqa_topk) {
        const int pos = restored_tokens - 1;
        return DigMtpRestoreState{pos, pos};
    }
    return DigMtpRestoreState{0, 0};
}

// Exact mirror of nemochonk_remap_mtp_dig_topk_kernel's validity predicate with valid_floor_pos.
inline constexpr bool dig_mtp_slot_valid_with_floor(
    int slot, int base, int cap, int sink, int guard, int valid_floor_pos) noexcept
{
    if (cap <= 0 || base < 0 || slot < 0 || slot >= cap || slot > base) return false;
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    const int ring = cap - s;
    const int g = (guard > 0 && guard < ring) ? guard : 0;
    if (slot < s) {
        return (valid_floor_pos <= 0) ? true : (slot >= valid_floor_pos);
    }
    if (ring <= 0) return false;
    const int base_u = (base >= s) ? ((base - s) % ring) : 0;
    const int u = slot - s;
    int fwd = u - base_u;
    if (fwd < 0) fwd += ring;
    if (g > 0 && base + g >= cap && fwd >= 1 && fwd <= g) return false;
    if (valid_floor_pos > 0) {
        int diff = base_u - u;
        if (diff < 0) diff += ring;
        const int mapped = base - diff;
        if (mapped < s || mapped < valid_floor_pos || mapped > base) return false;
    }
    return true;
}
// [W78_T3B_POLICY_END]
} // namespace w78_t3b
namespace gsk { struct GskSidPruneResult; }

class NemoChonkEngine {
public:
    static constexpr int MAX_SPEC_K = 16;
    static constexpr int DEFAULT_MAX_SPEC_K = 6;
    static constexpr int MIN_VERIFY_BUF_ROWS = 8; // B=8 single-batch decode buffers (+0.5625 MiB d_logits_)
    static constexpr int MAX_BATCH_SLOTS = 8;
    static constexpr int MAX_BATCH_SPEC_M = 16;

    struct BatchMtpDraftResult {
        int64_t draft_ids[MAX_BATCH_SLOTS][4] = {};
        int draft_k[MAX_BATCH_SLOTS] = {};
        // Wave-134-C (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY): true when this step skipped the Draft host
        // sync. draft_ids/draft_k are then EMPTY: the caller must pass draft_ids == draft_k == nullptr
        // to forward_batch_verify (fixed-layout packet + device pack), and read the real per-slot
        // draft counts/ids from BatchMtpVerifyResult::draft_k/draft_ids after the Verify sync.
        bool zero_sync = false;
    };

    struct BatchMtpVerifyResult {
        int64_t emitted[MAX_BATCH_SLOTS][5] = {}; // four accepted drafts plus bonus
        int n_emitted[MAX_BATCH_SLOTS] = {};
        int n_accepted[MAX_BATCH_SLOTS] = {};
        TopKLogprobRowOut lp_rows[MAX_BATCH_SPEC_M] = {};
        int row_off[MAX_BATCH_SLOTS] = {};
        bool has_topk_lp = false;
        // False when some slot ran out of MTP KV suffix rows and this round's MTP rows were not written.
        // Later drafts would read stale rows, so the caller must stop drafting for this cohort.
        bool mtp_ok = false;
        // Wave-134-C: real per-slot draft count/ids of a zero-sync step, filled after the Verify sync
        // Wave-134-C: real per-slot draft count/ids of a zero-sync step, filled after the Verify sync
        // from the synced BatchMtpDraftCtrl (legacy steps leave them zeroed).
        int32_t draft_k[MAX_BATCH_SLOTS] = {};
        int64_t draft_ids[MAX_BATCH_SLOTS][4] = {};
        // Wave-135-C: per-slot SpecSplice count b4_splice::Round::select would have merged on a zero-sync
        // step with NEFON_B4_SPECSPLICE_K4=1 (0 = MTP ids used / no splice / legacy step). Filled after the
        // Verify sync from the synced ctrl; the caller writes it back into splice.suffix.draft_k for stats.
        int32_t splice_k[MAX_BATCH_SLOTS] = {};
        // Wave-137-B: per-slot SymbolTrie decision on a zero-sync step (NEFON_B4_ZERO_SYNC_TRIE_FUSION).
        // trie_k[b] = number of trie tokens placed at the front (0 = none). trie_mtp_highconf_skip[b] is
        // 1 when a trie candidate existed but raw out_draft_probs[b][0] >= mtp_prob_max kept FastMTP.
        int32_t trie_k[MAX_BATCH_SLOTS] = {};
        uint8_t trie_mtp_highconf_skip[MAX_BATCH_SLOTS] = {};
    };

    NemoChonkEngine();
    ~NemoChonkEngine();
    const lastkv::Adapter* lastkv_adapter() const noexcept { return lastkv_.get(); }
    // LastKV device state is available after init_lastkv_device().
    const lastkv::DeviceState* lastkv_device_state() const noexcept { return lastkv_dev_.get(); }
    // Layer eligibility only. run_mixer also validates residency and packet geometry.
    lastkv::Route lastkv_route(int qo) const noexcept;
    // Wave-121 Track C: the same decision plus the validated causal split of the query block
    // t0 .. t0+rows-1 (decode: rows = MTP block 1..8; prefill: t0 = chunk start, rows = chunk length).
    lastkv::RoutePlan lastkv_route_plan(int qo, uint32_t t0, uint32_t rows, bool prefill) const noexcept;

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    void init(const std::string& model_dir, const NemoChonkInitOptions& opt = {});
    void release();
    bool is_initialized() const;
    const NemoChonkConfig& config() const;
    const std::string& model_dir() const noexcept { return model_dir_; }
    int max_seq_len() const;
    int current_seq_len() const;
    int max_batch_slots() const noexcept { return max_batch_slots_; }
    int batch_suffix_cap() const noexcept { return slot_suffix_cap_; }
    bool batch_slab_mode() const noexcept { return batch_slab_mode_; }
    bool w49a_batch_decode_enabled() const noexcept { return w49a_batch_decode_; }
    bool non_slab_batch_ready() const noexcept {
        return w78_t3a::w49a_non_slab_batch_ready_check(
                   initialized_, w49a_batch_decode_, batch_slab_mode_, max_batch_slots_,
                   longctx_pageable_8m_active_, hot_vram_tier_active_, hot_vram_tier_tokens_,
                   slot_hot_vram_cap_, pageable_slot_cap_,
                   d_dsa_idx_k_hot_ != nullptr, d_dsa_kv_hot_ != nullptr,
                   d_dsa_idx_k_cache_ == d_dsa_idx_k_hot_, d_dsa_kv_cache_ == d_dsa_kv_hot_,
                   dsa_idx_is_host_, h_batch_pkt_ != nullptr && d_batch_pkt_ != nullptr) ||
               (initialized_ && w49a_batch_spilled_host_active());
    }
    bool hot_vram_tier_configured() const noexcept {
        return hot_vram_tier_tokens_ > 0 && d_dsa_idx_k_hot_ != nullptr &&
               h_dsa_kv_hot_ != nullptr && d_dsa_kv_hot_ != nullptr;
    }
    bool batch_disjoint_ready() const noexcept {
        return w49a_batch_disjoint_active();
    }
    // W108-E (P0-2): true when a spilled W49A 2-tier engine can safely re-arm Hot-VRAM
    // for an idle <slot_hot_vram_cap batch request instead of staying stuck solo forever.
    bool can_rearm_hot_vram_for_batch(size_t needed_tokens) const noexcept {
        return initialized_ && w49a_batch_decode_ && !batch_slab_mode_ &&
               max_batch_slots_ >= 2 && max_batch_slots_ <= w78_t3a::kW49aBatchMaxSlots &&
               longctx_pageable_8m_active_ && !hot_vram_tier_active_ && hot_vram_tier_spilled_ &&
               hot_vram_tier_tokens_ > 0 && slot_hot_vram_cap_ > 0 && pageable_slot_cap_ > 0 &&
               d_dsa_idx_k_hot_ != nullptr && h_dsa_kv_hot_ != nullptr && d_dsa_kv_hot_ != nullptr &&
               h_batch_pkt_ != nullptr && d_batch_pkt_ != nullptr &&
               needed_tokens >= 2u && needed_tokens <= static_cast<size_t>(slot_hot_vram_cap_);
    }
    bool try_rearm_hot_vram_for_batch(size_t needed_tokens);
    bool batch_decensor_per_row_supported() const noexcept { return true; }
    int slot_slab_cap() const noexcept { return slot_slab_cap_; }
    int slot_hot_vram_cap() const noexcept { return slot_hot_vram_cap_; }
    int pageable_slot_cap() const noexcept { return pageable_slot_cap_; }
    bool batch_hugepage_and_unlock() const noexcept { return batch_hugepage_and_unlock_; }
    int batch_max_slot_tokens() const noexcept { return batch_max_slot_tokens_; }
    int batch_unlocked_slot_cap() const noexcept { return batch_unlocked_slot_cap_; }
    // Wave-114 P0 #1: operator per-slot ceiling honoured by every B=2..4 capacity decision.
    int batch_operator_slot_cap() const noexcept {
        return batch_hugepage_and_unlock_ ? batch_max_slot_tokens_ : 0;
    }
    bool batch_hugepage_partition_ok() const noexcept { return batch_hugepage_partition_ok_; }
    bool batch_host_2mib_spill_ready() const noexcept {
        return !lastkv_compact_active() &&  // consumer rings cannot fill a linear host partition
               (batch_hugepage_and_unlock_ || pro7_b4_multi_slot_enabled_) &&
               batch_hugepage_partition_ok_ &&
               d_dsa_kv_pageable_ != nullptr && d_dsa_idx_k_pageable_ != nullptr &&
               pageable_slot_cap_ > 0;
    }
    bool pro7_b4_multi_slot_enabled() const noexcept { return pro7_b4_multi_slot_enabled_; }
    bool pro7_b4_multi_slot_active() const noexcept {
        return pro7_b4_multi_slot_enabled_ && pro7_ipc_connected() &&
               pro7_client_.supports_multi_slot() &&
               pro7_client_.num_slots() >= static_cast<uint32_t>(std::max(1, max_batch_slots_)) &&
               pro7_client_.slot_stride() > 0ull;
    }
    bool pro7_prefill_dsa_offload_enabled() const noexcept { return pro7_prefill_dsa_offload_enabled_; }
    bool pro7_rolm_lend_rpc_enabled() const noexcept { return pro7_rolm_lend_rpc_enabled_; }
    int batch_effective_max_slot_cap() const noexcept {
        pro7_ipc::BatchSlotEffectiveCapInput in{};
        in.batch_slab_mode = batch_slab_mode_;
        in.w49a_batch_hot_active = w49a_batch_hot_active();
        in.w49a_batch_spilled_active = w49a_batch_spilled_host_active();
        in.batch_host_2mib_spill_ready = batch_host_2mib_spill_ready();
        in.batch_hugepage_and_unlock = batch_hugepage_and_unlock_;
        in.pro7_b4_multi_slot_active = pro7_b4_multi_slot_active();
        in.slot_slab_cap = slot_slab_cap_;
        in.slot_hot_vram_cap = slot_hot_vram_cap_;
        in.slot_suffix_cap = slot_suffix_cap_;
        in.pageable_slot_cap = pageable_slot_cap_;
        in.batch_unlocked_slot_cap = batch_unlocked_slot_cap_;
        in.pro7_slot_stride = pro7_client_.slot_stride();
        in.needed_end = 0;
        in.operator_slot_cap = batch_operator_slot_cap();
        return pro7_ipc::resolve_batch_effective_slot_cap(in).max_admissible_cap;
    }
    uint64_t batch_multislot_host_spills() const noexcept { return batch_multislot_host_spills_; }
    uint64_t batch_spill_backpressure_count() const noexcept { return batch_spill_backpressure_count_; }
    bool batch_exact_suffix_merge() const noexcept { return batch_exact_suffix_merge_; }
    void prefill_into_slot(int slot, const int64_t* tokens, int count);
    void prefill_slot_range(int slot, const int64_t* tokens, int start_tok, int end_tok,
                            w124::Prefill* request = nullptr);
    bool slot_prefill_resumable() const noexcept;
    bool slot_prefill_mtp_safe() const noexcept;
    int slot_prefill_v4_tail_tokens() const noexcept { return v4_loop_enabled_ ? v4_prefill_tail_tokens_ : 0; }
    struct BatchPrefixStats {
        bool enabled = false;
        std::atomic<uint64_t> restore_hits{}, restore_misses{}, tokens_reused{}, checkpoints_saved{}, fallbacks{};
    };
    const BatchPrefixStats& batch_prefix_stats() const noexcept { return batch_prefix_; }
    int restore_longest_prefix_into_slot(int slot, const int64_t* tokens, int count, int shared,
                                         uint64_t tag = 0, int max_restore = 0) noexcept;
    void checkpoint_slot_prefix(int slot, const int64_t* tokens, int end, int restored,
                                uint64_t tag = 0, std::shared_ptr<std::vector<uint8_t>> staged = {}) noexcept;
    void copy_slot_prefix_from(int src_slot, int dst_slot, int prefix_len);
    void fork_batch_slots_from_live(const int32_t* slot_ids, int B);
    void set_batch_slot_phase(int slot, uint8_t phase);
    void set_batch_slot_decensor_think(int slot, bool in_think);
    void set_batch_slot_v4_skip(int slot, bool skip);
    void set_batch_slot_stop_tok(int slot, int32_t stop_tok);
    // Wave-107 T1: per-slot mid-generation cue/clock append & transactional GDP3 tool-peek snapshot.
    struct BatchSlotToolPeekSnap {
        bool active = false;
        bool used_shared_big = false;
        int slot = -1;
        int pos = 0;
        uint8_t phase = 0;
        bool decensor_think = false;
        bool v4_skip = false;
        int32_t batch_mtp_suffix_valid = 0;
        int32_t saved_cur_pos = 0;
        bool trunk_hid_valid = false;
        std::vector<float> h_trunk_hid;
        std::vector<float> h_ssm;
        std::vector<float> h_conv;
        std::vector<float> h_v4_ssm;
        std::vector<float> h_v4_conv;
        size_t sb_ssm_off = 0;
        size_t sb_conv_off = 0;
        size_t sb_v4_ssm_off = 0;
        size_t sb_v4_conv_off = 0;
        size_t ssm_bytes = 0;
        size_t conv_bytes = 0;
        size_t v4_ssm_bytes = 0;
        size_t v4_conv_bytes = 0;
    };
    void append_tokens_to_slot(int slot, int start_pos, const int64_t* tokens, int count);
    bool snapshot_batch_slot_gdp(int slot, int pos, BatchSlotToolPeekSnap& out) noexcept;
    bool restore_batch_slot_gdp(int slot, BatchSlotToolPeekSnap& snap) noexcept;
    void discard_batch_slot_gdp(BatchSlotToolPeekSnap& snap) noexcept;
    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t* suffix_lens,
        int shared_prefix_len,
        int B,
        bool all_greedy,
        const NemoChonkSampleParams* row_sp,
        int32_t* out_tokens,
        bool return_logits = false);
    int batch_mtp_max_k() const noexcept { return batch_mtp_max_k_; }
    int b4_splice_budget(int B) const noexcept {
        const int verify_rows = elastic12_ && d_batch_verify_logits_ && d_batch_verify_hiddens_
            ? batch_mtp_max_spec_m_ : verify_buf_rows_;
        int rows = std::min({MAX_BATCH_SPEC_M, batch_mtp_max_spec_m_, verify_rows, max_chunk_});
        if (v4_loop_enabled_) rows = std::min(rows, v4_scratch_rows_);
        if (elastic12_) rows = std::min(rows, 12);
        return std::min({12, rows - B, batch_gdp_delta_max_drafts_});
    }
    // Hetero verify has shared_prefix_len=0. Reserve the pending row too.
    int b4_splice_limit(int slot, int msuf, bool guarded) const noexcept {
        if (msuf < 0 || slot < 0 || slot >= max_batch_slots_ ||
            (guarded && (!d_batch_slot_stop_toks_ || !h_batch_slot_stop_toks_)) ||
            !d_mtp_kv_cache_ || !d_mtp_idx_k_cache_ ||
            (batch_mtp_isolated_ && batch_mtp_slots_.slot(slot).eos_finished)) return 0;
        const int cap = std::min(batch_mtp_max_k_, (ragged_k4_ || elastic12_) ? 4 : 3);
        if (batch_mtp_slot_ring_active()) return cap;
        const int rows = batch_mtp_isolated_ ? batch_mtp_slots_.mtp_slice_cap()
                                            : std::min(mtp_kv_cap_, mtp_idx_cap_) / max_batch_slots_;
        return std::min(cap, rows - msuf - 1);
    }
    void clear_spliced_draft_prob(int slot) noexcept {
        last_batch_draft_prob_valid_[slot] = false;
    }
    float last_batch_draft_prob(int slot) const noexcept {
        return (slot >= 0 && slot < MAX_BATCH_SLOTS) ? last_batch_draft_prob_[slot] : 0.0f;
    }
    bool last_batch_draft_prob_valid(int slot) const noexcept {
        return (slot >= 0 && slot < MAX_BATCH_SLOTS) && last_batch_draft_prob_valid_[slot];
    }
    bool batch_mtp_isolated() const noexcept { return batch_mtp_isolated_; }
    const batch_mtp_iso::BatchMtpSlotStateManager& batch_mtp_slots() const noexcept { return batch_mtp_slots_; }
    BatchMtpDraftResult draft_mtp_batch(
        const int32_t* slot_ids,
        const int64_t* last_tokens,
        const int32_t* mtp_suffix_lens,
        int shared_prefix_len,
        int B,
        int max_k,
        const int32_t* slot_max_k_override = nullptr);
    BatchMtpVerifyResult forward_batch_verify(
        const int32_t* slot_ids,
        const int64_t* pending_tokens,
        const int64_t draft_ids[][4],
        const int32_t* draft_k,
        const int32_t* suffix_lens,
        const int32_t* mtp_suffix_lens,
        int shared_prefix_len,
        int B,
        const NemoChonkSampleParams* slot_sample_params,
        bool want_topk_logprobs,
        int top_logprobs_k);
    int mtp_kv_pos() const { return mtp_kv_pos_; }
    int mtp_dig_window() const noexcept { return mtp_dig_window_; }
    int mtp_dig_sink() const noexcept { return mtp_dig_sink_; }
    int mtp_idx_cap() const noexcept { return mtp_idx_cap_; }
    int mtp_kv_cap() const noexcept { return mtp_kv_cap_; }
    int mtp_window_tokens() const noexcept { return mtp_window_tokens_; }
    int mtp_kv_logical_pos() const noexcept { return mtp_kv_logical_pos_; }
    int mtp_kv_valid_begin() const noexcept { return mtp_kv_valid_begin_; }
    bool dig_mtp_active() const noexcept { return mtp_idx_cap_ > 0 && mtp_idx_cap_ < max_seq_len_; }
    bool mtp_kv_is_ring() const noexcept { return mtp_kv_cap_ > 0 && mtp_kv_cap_ < max_seq_len_; }
    bool dsa_idx_is_host() const noexcept { return dsa_idx_is_host_; }
    bool dsa_idx_cpu_avx512_enabled() const noexcept { return dsa_idx_cpu_avx512_; }
    int dsa_idx_cpu_min_pos() const noexcept { return dsa_idx_cpu_min_pos_; }
    int dsa_idx_cpu_threads() const noexcept { return dsa_idx_cpu_threads_; }
    bool dsa_sid_gpu_enabled() const noexcept { return sid_gpu_active_; }
    bool router_thermo_enabled() const noexcept { return router_thermo_active_; }
    bool moe_hotperm_active() const noexcept { return moe_hotperm_active_; }
    double moe_hotperm_top32_pct() const noexcept { return moe_hotperm_top32_pct_; }
    double moe_hotperm_top64_pct() const noexcept { return moe_hotperm_top64_pct_; }
    const std::vector<std::vector<int32_t>>& moe_hotperm_inv_perm() const noexcept { return moe_hotperm_inv_perm_; }
    bool mslot_v3_lora_enabled() const noexcept { return mslot_v3_lora_; }
    bool has_per_head_alpha() const noexcept { return has_per_head_alpha_; }
    int dsa_per_head_alpha_n0() const noexcept { return dsa_per_head_alpha_n0_; }
    bool dsa_dynamic_pos_topk() const noexcept { return dsa_dynamic_pos_topk_; }
    int dsa_dynamic_k_min() const noexcept { return dsa_dynamic_k_min_; }
    // Wave-47 Bucket B (A7/A8'/A9'): atomic <tools> KV-position pinning API.
    void set_atomic_tool_pins(const std::vector<std::pair<int32_t, int32_t>>& ranges);
    void clear_atomic_tool_pins() noexcept;
    void maybe_inject_tool_pins_row0(int32_t* sel_ids, int32_t* sel_cnt, int32_t causal_end, int32_t cap) noexcept;
    bool has_mtp() const;
    int mtp_draft_k() const { return mtp_draft_k_; }
    float vram_tail_gbps() const noexcept { return static_cast<float>(vram_tail_gbps_); }
    bool wddm_eviction_detected() const noexcept { return wddm_eviction_detected_; }
    int prefill_done_toks() const noexcept { return prefill_done_toks_.load(std::memory_order_relaxed); }
    int prefill_total_toks() const noexcept { return prefill_total_toks_.load(std::memory_order_relaxed); }
    void set_prefill_progress_cb(std::function<void(int done, int total)> cb) {
        prefill_progress_cb_ = std::move(cb);
    }
    bool agspec_sam_enabled() const noexcept { return agspec_sam_enabled_; }
    void agspec_reset_session();
    void agspec_ingest_tokens(const int64_t* tokens, int count);
    int agspec_propose_draft(const int64_t* ctx, int ctx_len, int max_k, int64_t* out_ids, float* out_conf = nullptr);
    void agspec_observe_outcome(int accepted, int drafted) noexcept;
    bool chdsg_spec_verify_enabled() const noexcept { return chdsg_spec_verify_; }
    void record_chdsg_tree_outcome(int verified_k, int accepted_k, float verify_ms) noexcept;
    int verify_k_max() const noexcept { return verify_k_max_; }
    int verify_capacity() const noexcept {
        if (!opt_.enable_spec_verify) return 0;
        const int buf_k = std::max(0, verify_buf_rows_ - 1);
        if (gdp_wy_shadow_active_) {
            const int wy_cap = (gdp_wy_max_m_ > 0 ? gdp_wy_max_m_ : kGdpWyShadowPrepLdsSafeMaxM) - 1;
            return std::min({verify_k_max_, MAX_SPEC_K, wy_cap, buf_k});
        }
        if (gdp_deltalog_active_) {
            const int dl_cap = std::max(1, gdp_deltalog_max_m_) - 1;
            return std::min({verify_k_max_, MAX_SPEC_K, dl_cap, buf_k});
        }
        return (gdp_ring_slots_ > 1)
            ? std::min({verify_k_max_, MAX_SPEC_K, gdp_ring_slots_ - 1, buf_k})
            : 0;
    }
    int max_verify_m_cap() const noexcept {
        const int cap_k = verify_capacity();
        if (cap_k <= 0 || verify_buf_rows_ <= 1) return 0;
        return std::min({MAX_SPEC_K + 1, verify_buf_rows_, cap_k + 1});
    }
    int max_chunk() const noexcept { return max_chunk_; }
    static int resolve_runtime_max_spec_k(const char* max_spec_env = nullptr,
                                          const char* infgram_env = nullptr) noexcept;
    static int resolve_mtp_draft_k(int opt_draft_k, int cfg_mtp_depth, const char* env_val = nullptr) noexcept;
    static int resolve_verify_k_max(int opt_verify_k_max, int mtp_draft_k, const char* env_val = nullptr) noexcept;
    void set_spec_thresholds(float spec_min, float spec_chain1, float spec_chain2) noexcept {
        spec_min_ = spec_min;
        spec_chain1_ = spec_chain1;
        spec_chain2_ = spec_chain2;
    }
    float spec_min() const noexcept { return spec_min_; }
    float spec_chain1() const noexcept { return spec_chain1_; }
    float spec_chain2() const noexcept { return spec_chain2_; }
    bool spec_always_d0() const noexcept { return spec_always_d0_; }
    void set_spec_always_d0(bool enabled) noexcept { spec_always_d0_ = enabled; }
    float last_draft_prob() const noexcept { return last_draft_prob_; }
    int32_t last_draft_d0_token() const noexcept { return last_draft_d0_tok_; }
    float last_draft_d0_prob() const noexcept { return last_draft_d0_prob_; }
    float last_logits_top1_prob();
    int draft_shortlist_size() const noexcept { return draft_sl_n_; }
    bool draft_shortlist_ready() const noexcept { return draft_sl_ready_; }
    bool mtp_graphs_enabled() const noexcept { return use_mtp_graphs_; }
    void set_mtp_graphs_enabled(bool enabled);
    uint64_t mtp_graph_launches() const noexcept { return mtp_graph_launches_; }
    uint64_t mtp_chain_launches() const noexcept { return mtp_chain_launches_; }
    int mtp_chain_k() const noexcept { return mtp_chain_k_; }
    void set_mtp_chain_k(int k) noexcept { mtp_chain_k_ = k; }
    bool turbochip_v3_enabled() const noexcept { return turbochip_v3_enabled_; }
    void set_turbochip_v3_enabled(bool enabled) noexcept {
        if (turbochip_v3_enabled_ != enabled) {
            turbochip_v3_enabled_ = enabled;
        }
    }
    bool turbochip_v3_bellman() const noexcept { return turbochip_v3_bellman_; }
    float turbochip_v3_gate_a() const noexcept { return turbochip_v3_gate_a_; }
    float turbochip_v3_gate_b0() const noexcept { return turbochip_v3_gate_b0_; }
    void set_turbochip_v3_bellman(bool bellman, float gate_a = 0.23f, float gate_b0 = 0.46f) noexcept {
        turbochip_v3_bellman_ = bellman;
        turbochip_v3_gate_a_ = gate_a;
        turbochip_v3_gate_b0_ = gate_b0;
    }
    uint64_t turbo_v3_launches() const noexcept { return turbo_v3_launches_; }
    uint64_t turbo_v3_steps_run() const noexcept { return turbo_v3_steps_run_; }
    uint64_t turbo_v3_steps_skipped() const noexcept { return turbo_v3_steps_skipped_; }
    // Wave-114 P0 #3: export the B=4 SpecDepth route split (Base 1x1 vs full V4) so
    // b4_4x_max vs b4_4x_base_none can be attributed live without a rebuild.
    bool     b4_specdepth_enabled() const noexcept { return b4_specdepth_enabled_; }
    uint64_t b4_specdepth_steps_base() const noexcept { return b4_specdepth_steps_base_; }
    uint64_t b4_specdepth_steps_v4() const noexcept { return b4_specdepth_steps_v4_; }
    // Wave-136-A GDP batch-parallel telemetry.
    uint64_t b4_gdp_par_spectral_calls() const noexcept { return b4_gdp_par_spectral_calls_; }
    uint64_t b4_gdp_par_ghost_calls() const noexcept { return b4_gdp_par_ghost_calls_; }
    uint64_t b4_gdp_par_fallbacks() const noexcept { return b4_gdp_par_fallbacks_; }
    // Wave-148-A: per-flag live telemetry for W146-A F1/F2/F3 (calls, fallbacks, last reject reason).
    uint64_t    w146_f1_calls() const noexcept { return w146_f1_calls_; }
    uint64_t    w146_f1_fallbacks() const noexcept { return w146_f1_fallbacks_; }
    const char* w146_f1_last_reject_reason() const noexcept { return w146a::f1_reject_name(w146_f1_last_reject_); }
    uint64_t    w146_f2_calls() const noexcept { return w146_f2_calls_; }
    uint64_t    w146_f2_fallbacks() const noexcept { return w146_f2_fallbacks_; }
    const char* w146_f2_last_reject_reason() const noexcept { return w146a::f2_reject_name(w146_f2_last_reject_); }
    uint64_t    w146_f3_calls() const noexcept { return w146_f3_calls_; }
    uint64_t    w146_f3_fallbacks() const noexcept { return w146_f3_fallbacks_; }
    const char* w146_f3_last_reject_reason() const noexcept { return w146a::f3_reject_name(w146_f3_last_reject_); }
    // Wave-115 P1 telemetry accessors.
    float    b4_specdepth_h_easy_nats() const noexcept { return b4_specdepth_h_easy_nats_; }
    float    b4_specdepth_h_easy_persistent_nats() const noexcept { return b4_specdepth_h_easy_persistent_nats_; }
    bool     b4_specdepth_allow_persistent() const noexcept { return b4_specdepth_allow_persistent_; }
    uint64_t b4_specdepth_persistent_steps() const noexcept { return b4_specdepth_persistent_steps_; }
    uint64_t b4_specdepth_reject_count(int i) const noexcept {
        return (i >= 0 && i < hf::nemochonk::w111::kB4SpecDepthRejectCount) ? b4_specdepth_reject_counts_[i] : 0u;
    }
    uint64_t b4_specdepth_h_hist(int i) const noexcept {
        return (i >= 0 && i < hf::nemochonk::w111::kB4SpecDepthHistBuckets) ? b4_specdepth_h_hist_[i] : 0u;
    }
    // Wave-125-B telemetry (exported under /api/stats -> batch_unlock).
    bool     b4_per_row_specdepth_enabled() const noexcept { return b4_per_row_specdepth_enabled_; }
    bool     b4_kv_stash_enabled() const noexcept { return b4_kv_stash_enabled_; }
    bool     b4_kv_stash_all_m_enabled() const noexcept { return b4_kv_stash_all_m_; }
    uint64_t b4_specdepth_mixed_steps() const noexcept { return b4_specdepth_mixed_steps_; }
    uint64_t b4_specdepth_rows_saved() const noexcept { return b4_specdepth_rows_saved_; }
    uint64_t b4_specdepth_nodraft_rescued() const noexcept { return b4_specdepth_nodraft_rescued_; }
    uint64_t b4_specdepth_compact_fallbacks() const noexcept { return b4_specdepth_compact_fallbacks_; }
    uint64_t b4_specdepth_slot_reason(int i) const noexcept {
        return (i >= 0 && i < hf::nemochonk::w125b::kB4SlotReasonCount) ? b4_specdepth_slot_reasons_[i] : 0u;
    }
    // Wave-134-D
    bool     b4_specdepth_nodraft_ema_enabled() const noexcept { return b4_specdepth_nodraft_ema_enabled_; }
    float    b4_specdepth_hysteresis_nats() const noexcept { return b4_specdepth_hysteresis_nats_; }
    uint64_t b4_specdepth_nodraft_ema_rescued() const noexcept { return b4_specdepth_nodraft_ema_rescued_; }
    uint64_t b4_specdepth_hysteresis_holds() const noexcept { return b4_specdepth_hysteresis_holds_; }
    bool     b4_v4_selfcost_m3_enabled() const noexcept { return b4_v4_selfcost_m3_enabled_; }
    float    b4_v4_selfcost_tau_ratio() const noexcept { return b4_v4_selfcost_tau_ratio_; }
    uint64_t b4_v4_selfcost_m3_checked() const noexcept { return b4_v4_selfcost_m3_checked_; }
    uint64_t b4_v4_selfcost_m3_skipped() const noexcept { return b4_v4_selfcost_m3_skipped_; }
    uint64_t b4_kv_stash_gathers() const noexcept { return b4_kv_stash_gathers_; }
    uint64_t b4_kv_stash_reuses() const noexcept { return b4_kv_stash_reuses_; }
    uint64_t b4_kv_stash_pcie_bytes_saved() const noexcept { return b4_kv_stash_pcie_bytes_saved_; }
    bool     b4_m1_kv_dedup_enabled() const noexcept { return b4_m1_kv_dedup_enabled_; }
    uint64_t b4_m1_kv_dedup_steps() const noexcept { return b4_m1_kv_dedup_steps_; }
    uint64_t b4_m1_kv_dedup_fallbacks() const noexcept { return b4_m1_kv_dedup_fallbacks_; }
    // True once the d_idx_scores_ tail of d_shared_big_ hosts the W125-B control region (+ KV stash).
    bool     b4_ctrl_region_ready() const noexcept { return b4_ctrl_base_ != nullptr; }
    size_t   b4_ctrl_region_bytes() const noexcept { return b4_ctrl_bytes_; }
    // Wave-126A telemetry (exported under /api/stats -> batch_unlock).
    bool b4_elastic12_enabled() const noexcept { return elastic12_; }
    uint64_t b4_elastic12_steps() const noexcept { return elastic12_steps_.load(std::memory_order_relaxed); }
    uint64_t b4_elastic12_k3_slots() const noexcept { return elastic12_k3_.load(std::memory_order_relaxed); }
    uint64_t b4_elastic12_k4_slots() const noexcept { return elastic12_k4_.load(std::memory_order_relaxed); }
    uint64_t b4_elastic12_rows_redistributed() const noexcept { return elastic12_rows_.load(std::memory_order_relaxed); }
    bool b4_mtp_ragged_k4_enabled() const noexcept { return ragged_k4_; }
    uint64_t b4_mtp_ragged_k4_slots() const noexcept { return ragged_k4_slots_.load(std::memory_order_relaxed); }
    uint64_t b4_mtp_ragged_k1_slots() const noexcept { return ragged_k1_slots_.load(std::memory_order_relaxed); }
    uint64_t b4_mtp_ragged_budget_trims() const noexcept { return ragged_trims_.load(std::memory_order_relaxed); }
    bool     b4_mtp_adaptive_k3_enabled() const noexcept { return b4_mtp_adaptive_k3_enabled_; }
    uint64_t b4_mtp_k3_slots_promoted() const noexcept { return b4_mtp_k3_slots_promoted_; }
    uint64_t b4_mtp_k3_slots_held_k2() const noexcept { return b4_mtp_k3_slots_held_k2_; }
    bool     b4_router_root_mask_active() const noexcept { return max_batch_slots_ > 1; }
    bool     b4_mtp_sparse_batched_enabled() const noexcept { return b4_mtp_sparse_batched_enabled_; }
    uint64_t b4_mtp_sparse_batched_calls() const noexcept { return b4_mtp_sparse_batched_calls_; }
    uint64_t b4_mtp_sparse_batched_fallbacks() const noexcept { return b4_mtp_sparse_batched_fallbacks_; }
    // Wave-136-B Lever 2 (default OFF): device-side low-conf pass-2 skip.
    bool     b4_mtp_conf_stop_enabled() const noexcept { return b4_mtp_conf_stop_tau_ > 0.0f; }
    float    b4_mtp_conf_stop_tau() const noexcept { return b4_mtp_conf_stop_tau_; }
    uint64_t b4_mtp_conf_stop_slots() const noexcept { return b4_mtp_conf_stop_slots_; }
    uint64_t b4_mtp_conf_stop_full_pass_skips() const noexcept { return b4_mtp_conf_stop_full_pass_skips_; }
    uint64_t b4_mtp_conf_stop_steps() const noexcept { return b4_mtp_conf_stop_steps_; }
    struct MtpProfileStats {
        uint64_t draft_calls = 0;
        uint64_t draft_steps_run = 0;
        uint64_t draft_emitted = 0;
        double   draft_ms = 0.0;
        uint64_t shortlist_refreshes = 0;
        double   shortlist_ms = 0.0;
        uint64_t verify_calls = 0;
        uint64_t verify_acc = 0;
        double   verify_ms = 0.0;
        double   verify_gpu_ms = 0.0;
        uint64_t verify_calls_by_m[16] = {};
        double   verify_gpu_ms_by_m[16] = {};
        uint64_t mtp_kv_eager_calls = 0;
        double   mtp_kv_eager_ms = 0.0;
        double   draft_gpu_ms = 0.0;           // W45-3: GPU-only (cudaEvent) time of the draft_mtp segments
        uint64_t draft_graph_submissions = 0;  // W45-3: cudaGraphLaunch count in draft_mtp (V3/chain/per-step), not steps
    };
    bool dp_mtp_tree_enabled() const noexcept { return dp_mtp_tree_enabled_; }
    dp_tree::DpTreeTopoId dp_mtp_tree_topo_id() const noexcept { return dp_mtp_tree_policy_.current_topo_id(); }
    bool lora_int8_device_enabled() const noexcept { return lora_int8_device_enabled_; }
    bool longctx_pageable_8m_active() const noexcept { return longctx_pageable_8m_active_; }
    bool lm_head_654_active() const noexcept { return lm_head_654_active_; }
    bool lm_head_654_draft_top6_active() const noexcept { return d_mtp_draft_logits_ != nullptr; }
    bool draft_head_16k_active() const noexcept { return draft_head_16k_active_; }
    bool mtp_profile_enabled() const noexcept { return mtp_profile_enabled_; }
    void reset_mtp_profile() noexcept {
        mtp_prof_ = {};
        if (d_v4_es_counters_) (void)cudaMemsetAsync(d_v4_es_counters_, 0, 2 * sizeof(int32_t), stream_);
    }
    MtpProfileStats mtp_profile_stats() const noexcept { return mtp_prof_; }
    void dump_mtp_profile() const;
    bool has_mapped_embeddings() const noexcept { return d_tok_emb_mapped_ != nullptr; }
    bool verify_graphs_enabled() const noexcept { return use_verify_graphs_; }
    void set_verify_graphs_enabled(bool enabled);
    uint64_t verify_graph_launches() const noexcept { return verify_graph_launches_; }
    bool w2_sparse_enabled() const noexcept { return moe_pool_.w2_sparse_enabled(); }
    bool save_hot_file(const std::string& path = {}) const { return moe_pool_.save_hot_file(path); }
    bool has_lora() const { return has_lora_; }
    bool has_runtime_lora() const noexcept { return has_runtime_lora_; }
    bool has_any_runtime_lora() const noexcept { return has_runtime_lora_ || has_slot0_ || has_slot1_; }
    bool has_active_runtime_lora() const noexcept { return active_runtime_lora_idx_ != 0; }
    // Engine owner only. HTTP admission must use the locked adapter snapshot.
    bool has_effective_runtime_lora() const noexcept {
        return RuntimeLoRAState{has_runtime_lora_, active_runtime_lora_idx_, has_slot0_, has_slot1_}
            .has_effective_runtime_lora();
    }
    bool has_effective_runtime_lora_snapshot() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return has_effective_runtime_lora();
    }
    // Slot 0 (OPSDC Always-On Reversible Adapter, alpha0 in [0.0, 1.15])
    bool has_slot0() const noexcept { return has_slot0_; }
    bool set_slot0_alpha(float alpha);
    Slot0Status slot0_status() const;
    // Slot 1 (Living Core delta_t Locked Always-On Adapter)
    bool has_slot1() const noexcept { return has_slot1_; }
    Slot1Status slot1_status() const;
    // Slot 2 (Domain Cartridge Hot-Pool)
    Slot2Status slot2_status(const std::string& pinned_name = {}) const;
    // OP-Diag EXL3 Scale-Shadow Status (0.00 ms/step, 0.00 MiB extra VRAM)
    OpDiagPoolStatus opdiag_status() const { return moe_pool_.opdiag_status(); }
    size_t lora_hotpool_cap_mib() const noexcept { return lora_hotpool_cap_mib_; }
    size_t lora_hotpool_used_bytes() const noexcept { return lora_hotpool_used_bytes_; }
    // Core v6 Reserved Token IDs 992..995 Sampler Mask
    bool mask_reserved_992_995() const noexcept { return mask_reserved_992_995_; }
    void set_mask_reserved_992_995(bool enabled);
    struct ActiveLoRASnapshot {
        std::string name;
        LoRAPhaseGate phase = LoRAPhaseGate::All;
    };
    bool set_active_runtime_lora(const std::string& name, int phase_override = -1);
    std::string active_runtime_lora_name() const {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return active_runtime_lora_name_;
    }
    LoRAPhaseGate active_runtime_lora_phase_gate() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return active_runtime_lora_phase_gate_;
    }
    ActiveLoRASnapshot active_runtime_lora_snapshot() const {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return ActiveLoRASnapshot{active_runtime_lora_name_, active_runtime_lora_phase_gate_};
    }
    const std::vector<std::string>& runtime_lora_names() const noexcept { return runtime_lora_names_; }
    const std::vector<LoRAPhaseGate>& runtime_lora_phase_gates() const noexcept { return runtime_lora_phase_gates_; }
    LoRAPhaseGate runtime_lora_phase_gate(const std::string& name) const noexcept;
    // Wave-110 C: per-step resident-LoRA selection for mixed :answer B=4 cohorts.
    // runtime_lora_index_of("") == 0 (Base); unknown names -> -1.
    int runtime_lora_index_of(const std::string& name) const;
    bool per_row_lora_enabled() const noexcept { return per_row_enabled_; }
    bool row_lora_compatible(int id) const noexcept {
        return id == 0 || (id > 0 && size_t(id) < row_ranks_.size() && row_ranks_[id] != 0);
    }
    bool begin_row_lora(const int* slots, const int* ids, int count, int unparked);
    void end_row_lora() noexcept { per_row_active_ = false; }
    uint64_t mixed_lora_steps() const noexcept { return mixed_steps_.load(std::memory_order_relaxed); }
    uint64_t unparked_lora_slots() const noexcept { return unparked_slots_.load(std::memory_order_relaxed); }
    bool expert_hits_enabled() const noexcept { return d_expert_hit_counts_ != nullptr; }
    std::vector<uint32_t> expert_hits() const;
    std::vector<uint32_t> expert_hits_snapshot() const;
    bool runtime_lora_hot_resident(const std::string& name) const;
    // True when rows of a slot using `name` would carry LoRA at `phase` (0/1/2).
    bool runtime_lora_phase_applies(const std::string& name, int phase) const noexcept;
    // lora_phase_gate_bitmask() of `name`'s gate (0 for Base): bit p set = LoRA applies at phase p.
    int runtime_lora_gate_mask(const std::string& name) const noexcept;
    // Wave-110 C: isolated-DIG per-slot MTP ring mode (post-prefill cursor != 0) and sticky re-arm.
    bool batch_mtp_slot_ring_active() const noexcept {
        return batch_mtp_isolated_ && dig_mtp_active() && batch_mtp_slots_.mtp_slice_cap() > 0;
    }
    int batch_mtp_slice_cap() const noexcept { return batch_mtp_slots_.mtp_slice_cap(); }
    bool hot_vram_rearm_pending() const noexcept { return hot_vram_rearm_pending_; }
    size_t runtime_lora_vram_bytes() const noexcept { return runtime_lora_vram_bytes_; }
    // Wave-95 (Invention AH): Zero-QKV cartridge hot-swap KV preservation (default OFF).
    bool zero_qkv_kv_preserve_enabled() const noexcept { return zero_qkv_policy_.enabled; }
    int lora_hotswap_tail_tokens() const noexcept { return zero_qkv_policy_.tail_tokens; }
    float lora_hotswap_max_norm() const noexcept { return static_cast<float>(zero_qkv_policy_.max_norm_threshold); }
    bool last_lora_swap_preserved_kv() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return zero_qkv_last_swap_preserved_kv_;
    }
    size_t last_lora_swap_preserved_tokens() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return zero_qkv_last_swap_preserved_tokens_;
    }
    uint64_t zero_qkv_hotswap_hits() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return zero_qkv_hotswap_hits_;
    }
    uint64_t zero_qkv_hotswap_rejects() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return zero_qkv_hotswap_rejects_;
    }
    bool runtime_lora_zero_qkv_certified(const std::string& name) const noexcept {
        if (!zero_qkv_certs_ready_) return false;
        if (name.empty()) {
            return !runtime_lora_zero_qkv_certs_.empty() &&
                   runtime_lora_zero_qkv_certs_[0].certified &&
                   slot0_qkv_leak_free_ && slot1_qkv_leak_free_;
        }
        auto it = runtime_lora_index_.find(name);
        if (it == runtime_lora_index_.end()) return false;
        const size_t idx = static_cast<size_t>(it->second);
        return idx < runtime_lora_zero_qkv_certs_.size() &&
               runtime_lora_zero_qkv_certs_[idx].certified &&
               slot0_qkv_leak_free_ && slot1_qkv_leak_free_;
    }
    bool has_decensor_loaded() const noexcept { return decensor_gpu_.is_uploaded(); }
    bool has_decensor() const noexcept { return decensor_gpu_.is_uploaded() && decensor_cfg_.is_enabled(); }
    // Wave-79/80: On-demand OpticPak 756x756 Vision Runtime (0 B permanent VRAM).
    bool has_vision() const noexcept { return opticpak_.is_ready(); }
    opticpak::OpticPakStatusSnapshot vision_status() const { return opticpak_.status(); }
    bool try_lookup_cached_vision_bytes(
        const uint8_t* bytes,
        size_t size,
        opticpak::OpticPakEncodedImage& out,
        uint32_t override_max_side = 0u) const {
        return initialized_ && opticpak_.is_ready() &&
               opticpak_.lookup_cached_image_bytes(bytes, size, out, override_max_side);
    }
    bool encode_vision_data_uri(
        std::string_view data_uri,
        opticpak::OpticPakEncodedImage& out,
        std::string& err,
        uint32_t override_max_side = 0u);
    bool encode_vision_bytes(
        const uint8_t* bytes,
        size_t size,
        opticpak::OpticPakEncodedImage& out,
        std::string& err,
        uint32_t override_max_side = 0u);
    bool warmup_vision(
        const std::vector<std::pair<uint32_t, uint32_t>>& sizes,
        double& gpu_ms,
        std::string& err,
        const std::function<bool()>& cancel_check = nullptr);
    DecensorRuntimeStatus decensor_status() const;
    bool set_decensor_runtime(
        bool enabled,
        float think_strength = -1.0f,
        float answer_strength = -1.0f,
        float strength_scale = -1.0f);
    bool decensor_in_think() const noexcept { return decensor_in_think_; }
    void set_decensor_think_mode(bool in_think_mode);
    void set_think_token_ids(int64_t open_id, int64_t close_id) noexcept {
        think_open_id_ = open_id;
        think_close_id_ = close_id;
    }
    void set_chat_phase_token_ids(int64_t inst_open_id, int64_t inst_close_id, int64_t eos_id) noexcept {
        inst_open_id_ = inst_open_id;
        inst_close_id_ = inst_close_id;
        phase_eos_id_ = eos_id;
        if (history_ids_.empty()) {
            lora_phase_state_ = (inst_open_id_ >= 0 && inst_close_id_ >= 0) ? 0u : 2u;
        }
    }
    void set_lora_tool_calls_id(int64_t tool_calls_id) noexcept { tool_calls_id_ = tool_calls_id; }
    int64_t lora_tool_calls_id() const noexcept { return tool_calls_id_; }
    void set_lora_answer_skip_tool_calls(bool skip) noexcept { lora_answer_skip_tool_calls_ = skip; }
    bool lora_answer_skip_tool_calls() const noexcept { return lora_answer_skip_tool_calls_; }
    void set_lora_expect_think(bool expect_think) noexcept { lora_expect_think_ = expect_think; }
    int64_t think_open_id() const noexcept { return think_open_id_; }
    int64_t think_close_id() const noexcept { return think_close_id_; }
    void set_greedy_banned_token(int32_t tok) noexcept { greedy_banned_tok_ = tok; }
    int32_t greedy_banned_token() const noexcept { return greedy_banned_tok_; }
    // Second, independent greedy ban ([THINK] at reasoning_effort=none); -1 = off.
    void set_greedy_banned_token2(int32_t tok) noexcept { greedy_banned_tok2_ = tok; }
    void set_v4_skip_request(bool skip) noexcept { v4_skip_request_ = skip; }
    bool v4_skip_request() const noexcept { return v4_skip_request_; }
    bool v4_loop_enabled() const noexcept { return v4_loop_enabled_; }
    bool v4_micro_m3_available() const noexcept { return v4_bank_micro_.erase0_b_m3 != nullptr; }
    int v4_prev_draft_prob_count() const noexcept { return v4_prev_draft_prob_count_; }
    const float* v4_prev_draft_probs() const noexcept { return v4_prev_draft_probs_; }
    // Wave-96: exact Shannon entropy H_DH20K from draft_head_16k/20k (0 when OFF).
    bool specdepth_exact_entropy_enabled() const noexcept { return specdepth_exact_entropy_; }
    int v4_prev_draft_entropy_count() const noexcept { return v4_prev_draft_entropy_count_; }
    const float* v4_prev_draft_entropies() const noexcept { return v4_prev_draft_entropies_; }
    int v4_specdepth_k_micro_override() const noexcept { return v4_specdepth_k_micro_override_; }
    int v4_specdepth_r_macro_override() const noexcept { return v4_specdepth_r_macro_override_; }
    void set_specdepth_prefix_isolation(bool enabled, uint64_t salt) noexcept {
        specdepth_prefix_isolate_ = enabled;
        specdepth_prefix_salt_ = enabled ? salt : 0ULL;
    }
    bool surprise_kv_active() const noexcept { return surprise_kv_active_; }
    const hf::nemochonk::surprise_kv::SurpriseKVConfig& surprise_kv_config() const noexcept {
        return surprise_kv_cfg_;
    }
    // Wave-92 Part A: transient RAII per-verify override — NEVER mutates v4_skip_request_
    // or v4_request_effort_tier_ (preserves prefix-cache seed hashes & schnellspur eligibility!).
    struct ScopedSpecDepthOverride {
        NemoChonkEngine& eng;
        int prev_k;
        int prev_r;
        ScopedSpecDepthOverride(NemoChonkEngine& e, int k_mic, int r_mac) noexcept
            : eng(e),
              prev_k(e.v4_specdepth_k_micro_override_),
              prev_r(e.v4_specdepth_r_macro_override_) {
            eng.v4_specdepth_k_micro_override_ = std::clamp(k_mic, 0, 3);
            eng.v4_specdepth_r_macro_override_ = std::clamp(r_mac, 0, 2);
        }
        ~ScopedSpecDepthOverride() noexcept {
            eng.v4_specdepth_k_micro_override_ = prev_k;
            eng.v4_specdepth_r_macro_override_ = prev_r;
        }
        ScopedSpecDepthOverride(const ScopedSpecDepthOverride&) = delete;
        ScopedSpecDepthOverride& operator=(const ScopedSpecDepthOverride&) = delete;
    };
    schnellspur::V4BurstPolicyInput schnellspur_policy_input() const noexcept {
        schnellspur::V4BurstPolicyInput vin{};
        vin.initialized = initialized_;
        vin.in_guest_mode = in_guest_mode_;
        vin.batch_slab_mode = batch_slab_mode_;
        vin.has_runtime_lora = has_effective_runtime_lora();
        vin.dola_active = dola_active_;
        vin.v4_loop_enabled = v4_loop_enabled_;
        vin.v4_skip_request_active = (v4_skip_on_effort_none_ && v4_skip_request_);
        return vin;
    }
    bool can_verify_schnellspur() const noexcept {
        return schnellspur::can_verify_schnellspur(schnellspur_policy_input());
    }
    bool can_verify_schnellspur_v4(int draft_k = hf::nemochonk::schnellspur::kV4MinBurstK) const noexcept {
        const bool v4_macro_active =
            in_v4_macro_r2_ ||
            (v4_macro_rtr_ro_active_ && active_v4_macro_policy().allow_macro);
        const int eff_k_micro_raw = v4_request_policy_set_
            ? std::min(v4_k_micro_, v4_request_policy_.k_micro)
            : v4_k_micro_;
        const int eff_k_micro = std::clamp(
            (eff_k_micro_raw >= 3 && v4_bank_micro_.erase0_b_m3 == nullptr) ? 2 : eff_k_micro_raw,
            1, 3);
        const int c_dim = cfg_.gdp_n_qk_heads * cfg_.gdp_qk_head_dim +
                          cfg_.gdp_n_qk_heads * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim +
                          cfg_.gdp_n_v_heads * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
        auto vin = schnellspur_policy_input();
        vin.v4_macro_active_for_request = v4_macro_active;
        vin.draft_k = draft_k;
        vin.v4_scratch_rows = v4_scratch_rows_;
        vin.max_chunk = max_chunk_;
        vin.eff_k_micro = eff_k_micro;
        vin.v4_readonly_ghost = v4_readonly_ghost_;
        vin.gdp_decode_fused = gdp_decode_fused_;
        vin.gdp_deltalog_active = gdp_deltalog_active_;
        vin.gdp_ring_slot = gdp_ring_slot_;
        vin.h3_shape_ok = (cfg_.gdp_conv_kernel_size == 4 &&
                           cfg_.gdp_n_qk_heads > 0 && cfg_.gdp_n_qk_heads == cfg_.gdp_n_v_heads &&
                           cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 &&
                           cfg_.gdp_num_householder > 0 && cfg_.gdp_num_householder <= 8 &&
                           c_dim > 0);
        vin.deltalog_ptrs_ready = (d_gdp_deltalog_ != nullptr && d_v4_gdp_deltalog_m0_ != nullptr &&
                                   gdp_deltalog_row_elems_ > 0);
        vin.strides_aligned16 = ((v4_ssm_layer_elems_ | v4_conv_layer_elems_ |
                                  gdp_deltalog_row_elems_ | static_cast<size_t>(std::max(0, c_dim))) & 3u) == 0u;
        return hf::nemochonk::schnellspur::v4_single_pass_burst_eligible(vin);
    }
    bool can_verify_schnellspur_v4_two_stage() const noexcept {
        return schnellspur::can_verify_schnellspur_v4_two_stage(schnellspur_policy_input(), verify_buf_rows_);
    }
    int verify_buf_rows() const noexcept { return verify_buf_rows_; }
    bool verify_schnellspur_burst(
        int64_t pending_token,
        const int64_t* draft_ids,
        int draft_k,
        hf::nemochonk::schnellspur::EngineBurstOut& out);
    bool verify_schnellspur_burst_sampled(
        int64_t pending_token,
        const int64_t* draft_ids,
        int draft_k,
        const hf::nemochonk::schnellspur::SampledBurstParams& sp,
        hf::nemochonk::schnellspur::EngineBurstOut& out);
    // Wave-64 P0 #2: pass request reasoning_effort scalar [0..1] and calibrated auto tau
    // (honored whenever NEFON_V4_PRE_BLOCK2_TAU is unset/auto).
    void set_v4_request_effort(float effort_scalar, float auto_tau) noexcept {
        v4_request_effort_scalar_ = std::isfinite(effort_scalar) ? std::clamp(effort_scalar, 0.0f, 1.0f) : 0.50f;
        v4_request_auto_tau_ = std::isfinite(auto_tau) ? std::clamp(auto_tau, 0.0f, 1.0f) : 0.675f;
    }
    // Wave-65: resolve per-request V4EffortLoopPolicy via v4_nested::resolve_v4_effort_policy.
    void set_v4_request_effort_tier(v4_nested::V4EffortTier tier) noexcept;
    v4_nested::V4EffortTier v4_request_effort_tier() const noexcept { return v4_request_effort_tier_; }
    v4_nested::V4EffortTier active_v4_canonical_prefix_tier() const noexcept {
        return v4_nested::canonical_v4_prefix_tier(v4_request_effort_tier_);
    }
    bool v4_none_adaptive() const noexcept { return v4_none_adaptive_; }
    bool v4_skip_on_effort_none() const noexcept { return v4_skip_on_effort_none_; }
    // Wave-81 Astra §5.3/§9.1: expose effective armed hot-tier token capacity to HTTP/planners/logs.
    int effective_hot_vram_tokens() const noexcept { return hot_vram_tier_tokens_; }
    bool hot_vram_tier_active() const noexcept { return hot_vram_tier_active_; }
    bool aql_state_poisoned() const noexcept { return aql_state_poisoned_; }
    // Wave-98 T3: read-only state getters for perf_audit silent-fallback checker.
    int vram_idx_slab_mib() const noexcept { return vram_idx_slab_mib_; }
    bool hot_plus_mflash_slab_enabled() const noexcept { return hot_plus_mflash_slab_; }
    bool mflashkv_gpu_requested() const noexcept { return mflashkv_gpu_requested_; }
    bool mflashkv_gpu_enabled() const noexcept { return mflashkv_gpu_enabled_; }
    bool box64_decode_requested() const noexcept { return dsa_sid64_box64_decode_; }
    bool prefill_box64_requested() const noexcept { return dsa_prefill_box64_ != 0; }
    int v4_pair_mall_cache() const noexcept { return v4_pair_mall_cache_; }
    bool v4_halt_tap_parity() const noexcept { return v4_halt_tap_parity_; }
    bool aql_replay_requested() const noexcept { return aql_.mode != aql_replay::AqlReplayMode::Off; }
    bool aql_replay_active() const noexcept {
        return aql_.mode != aql_replay::AqlReplayMode::Off && !aql_.disabled && !aql_state_poisoned_;
    }
    const v4_nested::V4EffortLoopPolicy& active_v4_effort_policy() const noexcept { return v4_request_policy_; }
    // Wave-81 Astra §5.1: pure canonical V4 prefix-cache class derivation (Max == Persistent).
    static uint64_t compute_v4_prefix_class_id_u64(
        uint64_t base_class_id_u64,
        v4_nested::V4EffortTier tier,
        int eff_k,
        bool skip_req) noexcept
    {
        const v4_nested::V4EffortTier canon = v4_nested::canonical_v4_prefix_tier(tier);
        const uint64_t req_mix = v4_prefix::splitmix64(
            0x5736374546465254ULL ^
            static_cast<uint64_t>(canon) ^
            (static_cast<uint64_t>(eff_k) << 8) ^
            (static_cast<uint64_t>(skip_req ? 1u : 0u) << 16));
        const uint64_t id = v4_prefix::splitmix64(base_class_id_u64 ^ req_mix);
        return (id != 0ULL) ? id : v4_prefix::kV4NonZeroFallbackId;
    }
    // Wave-65: optional lossless DH16 token recycling (NEFON_DH16_RECYCLING=1; 0 B when off).
    size_t propose_dh16_recycled_candidates(int64_t prev_global_id, int64_t* out_global_ids, size_t max_out) noexcept;
    float active_v4_pre_block2_tau() const noexcept {
        return v4_pre_block2_tau_explicit_ ? v4_pre_block2_tau_ : v4_request_auto_tau_;
    }
    int32_t greedy_banned_token2() const noexcept { return greedy_banned_tok2_; }
    int gdp_ring_slots() const noexcept { return gdp_ring_slots_; }
    int gdp_ring_slot() const noexcept { return gdp_ring_slot_; }
    size_t arena_used_bytes() const noexcept { return arena_.used(); }
    size_t arena_capacity_bytes() const noexcept { return arena_.capacity(); }

    size_t prefix_match_len(
        const int64_t* tokens,
        size_t n_tokens,
        const omni::EmbedOverrideTable* mm_overrides = nullptr) const;
    // Wave-81 Astra §5.1: race-free Append probe for a specific effective V4 tier (never mutates engine state).
    size_t prefix_match_len_for_effort(
        const int64_t* tokens,
        size_t n_tokens,
        v4_nested::V4EffortTier tier,
        bool skip_req,
        const omni::EmbedOverrideTable* mm_overrides = nullptr) const;
    void set_pending_prefix_breakpoints(std::vector<int> offsets);
    size_t pin_prefix_boundaries(
        const int64_t* tokens,
        size_t n_tokens,
        const std::vector<int>& offsets,
        const omni::EmbedOverrideTable* mm_overrides = nullptr);
    static constexpr int prefix_block_tokens() noexcept { return PREFIX_BLOCK_TOKENS; }

    // ---- W51: pure policy helpers (CPU-unit-tested in test_w49a_8m_zero_stall_cpu) ----
    // Parses "123"/"-4" (surrounding whitespace ignored); empty/garbage -> default, then clamp.
    static int parse_env_int(const char* s, int default_val, int lo, int hi) noexcept {
        if (!s || !s[0]) return default_val;
        int v = 0;
        bool neg = false;
        bool any = false;
        for (const char* p = s; *p; ++p) {
            if (*p >= '0' && *p <= '9') {
                v = (v > 100000000) ? 100000000 : (v * 10 + (*p - '0'));
                any = true;
            } else if (*p == '-' && p == s) {
                neg = true;
            } else if ((*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') && !any) {
                continue;
            } else {
                break;
            }
        }
        if (!any) return default_val;
        if (neg) v = -v;
        return v < lo ? lo : (v > hi ? hi : v);
    }
    // Bounded turn leases for pinned prefix blocks (NEFON_PREFIX_PIN_LEASE_TURNS, default 16,
    // <= 0 = legacy permanent pins). A pin stamped at turn T is released once the pin-turn
    // clock reaches T + lease, so idle chats stop starving the ring while their blocks stay
    // reusable until LRU needs the space.
    static constexpr bool prefix_pin_lease_expired(uint64_t pin_turn, uint64_t now_turn, int lease_turns) noexcept {
        return lease_turns > 0 && pin_turn + uint64_t(lease_turns) <= now_turn;
    }
    static int resolve_prefix_pin_lease_turns(const char* env_val) noexcept {
        return parse_env_int(env_val, 16, 0, 1000000);
    }
    // Ignore trivial chat-template boilerplate prefix hits (NEFON_PREFIX_MIN_HIT_TOKENS,
    // default 128, 0 = legacy): port of nefon v0.6.6 7cb1dd5.
    static constexpr size_t apply_prefix_min_hit_tokens(size_t hit_tokens, int min_hit_tokens) noexcept {
        return (min_hit_tokens > 0 && hit_tokens < static_cast<size_t>(min_hit_tokens)) ? 0 : hit_tokens;
    }
    static int resolve_prefix_min_hit_tokens(const char* env_val) noexcept {
        return parse_env_int(env_val, 128, 0, 100000000);
    }
    // MFlashKV page-cache budget (NEFON_MFLASHKV_CACHE_MIB): explicit env always wins; unset
    // => 128 MiB on hosts with >= 32 GiB RAM, else 64 MiB; always clamped to [8, 512].
    static int mflashkv_cache_mib_from_env(const char* env_val, uint64_t host_total_ram_bytes) noexcept {
        if (env_val && env_val[0]) return parse_env_int(env_val, 64, 8, 512);
        return (host_total_ram_bytes >= (32ULL << 30)) ? 128 : 64;
    }
    // Wave-75 pure policy helpers (CPU-unit-tested in test_w75_longctx_v4_ss_cpu).
    static constexpr bool ro_skip_kv_eligible(
        bool dsa_read_only, bool flag_enabled, bool audit_enabled) noexcept {
        return dsa_read_only && flag_enabled && !audit_enabled;
    }
    static constexpr bool env_idx_native_pin_default(
        bool kv_native_pin_on, bool is_native_linux, const char* idx_env_override) noexcept {
        if (idx_env_override && idx_env_override[0]) {
            return (idx_env_override[0] == '1' || idx_env_override[0] == 't' ||
                    idx_env_override[0] == 'T' || idx_env_override[0] == 'y' ||
                    idx_env_override[0] == 'Y');
        }
        return kv_native_pin_on && is_native_linux;
    }
    static constexpr bool native_8m_graph_eligible(
        bool pageable_8m, bool kv_native_pool, bool idx_native_pool,
        bool cpu_mqa_active, int dsa_stride_kv,
        bool want_cpu_avx512_m1, bool want_sid_gpu_m1) noexcept {
        return pageable_8m && kv_native_pool && idx_native_pool &&
               !cpu_mqa_active && (dsa_stride_kv < 2) &&
               !want_cpu_avx512_m1 && !want_sid_gpu_m1;
    }
    static constexpr bool vram_idx_slab_single_shot_eligible(
        bool has_slab, bool sid_prune_on, int total_pos, int slab_rows) noexcept {
        return has_slab && !sid_prune_on && total_pos > 0 && slab_rows > 0 && total_pos <= slab_rows;
    }
    // Wave-77 F4C: V4 3x2 rtr_ro macro pass eligibility & default-OFF invariant.
    static constexpr bool v4_macro_rtr_ro_eligible(
        bool flag_enabled,
        bool v4_allow_macro,
        bool v4_loop_enabled,
        bool v4_readonly_ghost,
        bool gdp_deltalog_active,
        bool bank_p2_loaded,
        bool wide_res_fp24,
        bool core_v7_40blk) noexcept {
        return flag_enabled && v4_allow_macro && v4_loop_enabled &&
               v4_readonly_ghost && gdp_deltalog_active && bank_p2_loaded &&
               wide_res_fp24 && core_v7_40blk;
    }
    hf::v4_macro_r2_w91::EffortMacroPolicy active_v4_macro_policy() const noexcept {
        return hf::v4_macro_r2_w91::resolve_effort_macro_policy(
            static_cast<int>(v4_request_effort_tier_), v4_request_policy_set_, v4_macro_tau_,
            v4_macro_enable_high_, v4_macro_tau_high_, v4_macro_tau_max_, v4_macro_tau_persistent_);
    }
    float active_v4_macro_tau() const noexcept { return active_v4_macro_policy().macro_tau; }
    bool any_v4_macro_tau_positive() const noexcept {
        return v4_macro_tau_ > 0 || v4_macro_tau_high_ > 0 ||
               v4_macro_tau_max_ > 0 || v4_macro_tau_persistent_ > 0;
    }
    bool v4_macro_effort_overridden() const noexcept {
        return !v4_macro_enable_high_ || v4_macro_tau_high_ >= 0 ||
               v4_macro_tau_max_ >= 0 || v4_macro_tau_persistent_ >= 0;
    }
    // Wave-77 Deliverable 2: MTP-4b RWF + Wiener logit fusion helpers (0 B VRAM when defaults 0.0 / 1.0).
    static constexpr float kMtpRwfValidFloor = -1.0e30f;
    static inline float clamp_mtp_rwf_w(float w) noexcept {
        if (!std::isfinite(w)) return 0.0f;
        return std::clamp(w, 0.0f, 0.25f);
    }
    static inline float clamp_wiener_alpha(float a) noexcept {
        if (!std::isfinite(a)) return 1.0f;
        return std::clamp(a, 0.5f, 1.0f);
    }
    static inline void rwf_wiener_fuse_full_cpu(
        const float* z_trunk,
        const float* z_mtp,
        float* z_out,
        int V,
        float rwf_w_raw,
        float wiener_alpha_raw) noexcept {
        if (!z_trunk || !z_out || V <= 0) return;
        const float w = clamp_mtp_rwf_w(rwf_w_raw);
        const float a = clamp_wiener_alpha(wiener_alpha_raw);
        if (w == 0.0f && a == 1.0f) {
            if (z_out != z_trunk) std::memcpy(z_out, z_trunk, size_t(V) * sizeof(float));
            return;
        }
        const bool blend = (w > 0.0f && z_mtp != nullptr);
        const float one_m_w = 1.0f - w;
        for (int v = 0; v < V; ++v) {
            float z = z_trunk[v];
            if (blend) {
                const float zm = z_mtp[v];
                if (std::isfinite(zm) && zm > kMtpRwfValidFloor) {
                    z = one_m_w * z + w * zm;
                }
            }
            z_out[v] = (a != 1.0f) ? (a * z) : z;
        }
    }
    static inline void rwf_wiener_fuse_dh16_cpu(
        const float* z_trunk,
        const float* z_mtp_dh16,
        const uint32_t* local_to_global,
        float* z_out,
        int V,
        int dh16_v,
        float rwf_w_raw,
        float wiener_alpha_raw) noexcept {
        if (!z_trunk || !z_out || V <= 0) return;
        const float w = clamp_mtp_rwf_w(rwf_w_raw);
        const float a = clamp_wiener_alpha(wiener_alpha_raw);
        if (w == 0.0f && a == 1.0f) {
            if (z_out != z_trunk) std::memcpy(z_out, z_trunk, size_t(V) * sizeof(float));
            return;
        }
        if (a != 1.0f) {
            for (int v = 0; v < V; ++v) z_out[v] = a * z_trunk[v];
        } else if (z_out != z_trunk) {
            std::memcpy(z_out, z_trunk, size_t(V) * sizeof(float));
        }
        if (w > 0.0f && z_mtp_dh16 != nullptr && local_to_global != nullptr && dh16_v > 0) {
            const float one_m_w = 1.0f - w;
            const float aw = a * w;
            for (int li = 0; li < dh16_v; ++li) {
                const uint32_t gid = local_to_global[li];
                if (gid >= static_cast<uint32_t>(V)) continue;
                const float zm = z_mtp_dh16[li];
                if (std::isfinite(zm) && zm > kMtpRwfValidFloor) {
                    z_out[gid] = one_m_w * z_out[gid] + aw * zm;
                }
            }
        }
    }
    // Bulk VRAM stage of the DSA layer's visible K4V2 rows before the prefill sparse-MQA launch
    // (NEFON_DSA_MQA_VRAM_STAGE: unset/-1 = auto i.e. on when the KV cache lives in zero-copy
    // host RAM and either the 8M pageable path is off or the driver-pinned native KV pool is active;
    // 0 = off; 1 = on). 0 B extra VRAM: the stage is the idle d_scratch_bf16_ pool.
    static constexpr bool mqa_vram_stage_eligible(
        int env_val, bool kv_is_host, bool pageable_8m, int m_rows, bool sparse,
        bool have_stage, bool prefetch_active, bool capturing,
        size_t visible_end_rows, size_t row_bytes, size_t stage_cap_bytes,
        bool kv_native_pool = false, bool runtime_lora_active = false) noexcept {
        return mqa_vram_stage_eligible_policy(
            env_val, kv_is_host, pageable_8m, m_rows, sparse,
            have_stage, prefetch_active, capturing,
            visible_end_rows, row_bytes, stage_cap_bytes,
            kv_native_pool, runtime_lora_active);
    }
    void capture_prefix_snapshot();
    void capture_hot_tail_snapshot();
    bool agentic_ttft_turbo_enabled() const noexcept { return agentic_ttft_turbo_; }
    agentic_ttft::HotTailRingStats hot_tail_ring_stats() const;
    void commit_decode_checkpoint();
    void reset_sequence();
    void reset_sequence(int slot);
    void truncate_to(int new_len);
    bool rollback_last_verify(int consumed);
    uint64_t model_fp() const noexcept { return model_fp_; }
    uint64_t weights_tokenizer_fp() const noexcept { return weights_tokenizer_fp_; }

    // Whole-session SSD cache limit hooks (Design D).
    bool spill_enabled() const noexcept { return disk_spill_.enabled(); }
    std::string spill_dir() const { return disk_spill_.dir(); }
    uint64_t spill_budget_bytes() const noexcept { return disk_spill_.budget_bytes(); }
    uint64_t spill_used_bytes() const noexcept { return disk_spill_.total_bytes(); }
    size_t spill_session_count() const { return disk_spill_.num_sessions(); }
    PrefixDiskSpill::TrimPreview preview_spill_trim(uint64_t new_limit_bytes) const {
        return disk_spill_.preview_trim(new_limit_bytes);
    }
    bool set_spill_budget_bytes(uint64_t new_limit_bytes, bool persist = true) {
        return disk_spill_.set_budget_bytes(new_limit_bytes, persist);
    }

    // ResidentMap + 4x ParkedSession guest isolation & multi-agent switching.
    bool session_parking_enabled() const noexcept { return session_parking_enabled_; }
    SessionDecision classify_session_request(
        const int64_t* tokens,
        size_t n_tokens,
        int max_tokens,
        const omni::EmbedOverrideTable* mm_overrides = nullptr);
    int park_current_session(int exclude_slot = -1);
    bool resume_parked_session(
        int slot,
        const int64_t* tokens,
        size_t n_tokens,
        const omni::EmbedOverrideTable* mm_overrides = nullptr);
    bool begin_guest();
    void end_guest();
    bool in_guest_mode() const noexcept { return in_guest_mode_; }
    int pending_hot_resume_slot() const noexcept { return pending_hot_resume_slot_; }
    void set_pending_hot_resume_slot(int slot) noexcept {
        pending_hot_resume_slot_ = (slot >= 0 && slot < SessionParkingPolicy::kMaxParkedSlots) ? slot : -1;
    }
    void clear_session_on_error() noexcept;
    const ResidentMap& resident_map() const noexcept { return resident_; }
    // Wave-96 T4 telemetry accessors (read-only; 0 B overhead when default OFF).
    cow_prefix::CowArenaStats cow_prefix_arena_stats() const noexcept { return cow_prefix_arena_.stats(); }
    bool prefix_cow_spilled_reuse_enabled() const noexcept { return prefix_cow_spilled_reuse_enabled_; }
    bool dsa_super4096_8m_enabled() const noexcept { return dsa_super4096_8m_enabled_; }
    size_t super4096_8m_vram_bytes() const noexcept { return super4096_8m_vram_bytes_; }
    // Wave-97 T4 / Invention AG telemetry accessors (0 B overhead when default OFF).
    bool ag_hybrid_transport_enabled() const noexcept { return ag_hybrid_enabled_; }
    ag_hybrid::AgHybridStats ag_hybrid_stats() const noexcept { return ag_hybrid_stats_; }
    // Wave-100 T5 / AG-Monoid telemetry & cache accessors (0 B RAM/VRAM when default OFF).
    bool ag_monoid_enabled() const noexcept { return ag_monoid_enabled_; }
    ag_monoid::AgMonoidStats ag_monoid_stats() const noexcept {
        return ag_monoid_enabled_ ? ag_monoid_cache_.stats() : ag_monoid_stats_;
    }
    ag_monoid::AgMonoidDocumentCache& ag_monoid_cache() noexcept { return ag_monoid_cache_; }
    const ag_monoid::AgMonoidDocumentCache& ag_monoid_cache() const noexcept { return ag_monoid_cache_; }
    Hash128 active_adapter_hash() const noexcept {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        return active_runtime_lora_hash_;
    }
    Hash128 active_decensor_hash_val() const noexcept { return active_decensor_hash_; }

    void eval_prefill(
        const int64_t* tokens,
        int n_tokens,
        int start_pos = 0,
        const std::function<bool()>& cancel_check = nullptr,
        bool cancel_at_chunk_boundary_only = false);

    // Wave-80: Multimodal prefill with vision/audio embedding overrides and media-aware prefix hashing.
    void eval_prefill_omni(
        const omni::OmniPrefillRequest& req,
        const std::function<bool()>& cancel_check = nullptr);

    // Exact reused token count from the most recent eval_prefill() call (Sprint C PrefixXray).
    int last_prefill_reused() const noexcept { return last_prefill_reused_; }
    int last_prefill_common() const noexcept { return last_prefill_common_; }
    int last_prefill_restored() const noexcept { return last_prefill_restored_; }
    int last_prefix_first_diff() const noexcept { return last_prefix_first_diff_; }
    const char* last_prefix_miss_reason() const noexcept { return last_prefix_miss_reason_; }
    bool last_prefill_ckpt_evicted() const noexcept { return last_prefill_ckpt_evicted_; }
    std::string pci_bus_id() const { return pci_bus_id_; }

    int32_t eval_step(int64_t token, int pos, bool return_logits = true);

    int32_t sample_last_logits_gpu(const NemoChonkSampleParams& sp);
    // top_logprobs > 0 also fills host_verify_topk_logprobs()[0] (see below).
    int32_t eval_step_sampled(int64_t token, int pos, const NemoChonkSampleParams& sp, int top_logprobs = 0);

    NemoChonkVerifyResult verify_draft_tokens(
        int64_t pending_token,
        const int64_t* draft_ids,
        int draft_k,
        bool return_logits = true,
        int top_logprobs = 0);

    NemoChonkVerifyResult verify_draft_tokens_sampled(
        int64_t pending_token,
        const int64_t* draft_ids,
        int draft_k,
        const NemoChonkSampleParams& sp,
        bool return_logits = false,
        int top_logprobs = 0);

    // Packet #18 / 3D: legal-token masks for the rows of the NEXT verify_draft_tokens_sampled() call, so that
    // grammar-constrained output (response_format) can be speculated. One-shot: the next call consumes it.
    // `fill(masks, stride_words, K)` runs on the host while the verify graph is in flight. It writes rows 0..K
    // (row i = legal set after drafts[0..i)) and must not touch the GPU.
    using VerifyRowMaskFill = std::function<void(uint32_t* masks, int stride_words, int K)>;
    void set_next_verify_row_masks(int stride_words, VerifyRowMaskFill fill);
    bool can_verify_masked(int draft_k) const noexcept {
        return initialized_ && opt_.enable_spec_verify && (gdp_ring_slots_ > 1 || gdp_deltalog_active_) &&
               (!gdp_deltalog_active_ || gdp_ring_slot_ == 0) &&
               draft_k > 0 && draft_k <= verify_capacity() && cur_pos_ + draft_k + 1 <= max_seq_len_;
    }

    // Wave-84 Track D: Hybrid 2-Branch DH16/SAM Speculative Tree Verification on M56_FAST_PATH.
    bool dh16_tree2_enabled() const noexcept { return dh16_tree2_enabled_; }
    const dh16_tree2::Dh16Tree2Config& dh16_tree2_config() const noexcept { return dh16_tree2_cfg_; }
    const dh16_tree2::Dh16Top2& last_draft_top2() const noexcept { return last_draft_top2_; }
    bool can_verify_tree(int M) const noexcept {
        return initialized_ && dh16_tree2_enabled_ && opt_.enable_spec_verify && !lastkv_compact_active() &&
               !v4_loop_enabled_ && !gdp_wy_shadow_active_ &&
               !pageable_8m_runtime_active() && !cpu_mqa_runtime_active() &&
               d_dsa_kv_cache_ != nullptr && kv_row_offset_ == 0ULL && !batch_slab_mode_ &&
               (gdp_deltalog_active_ ? (gdp_ring_slot_ == 0) : (gdp_ring_slots_ >= M)) &&
               M >= 3 && M <= dh16_tree2::kMaxTreeM &&
               M <= verify_capacity() + 1 && cur_pos_ + M <= max_seq_len_;
    }
    NemoChonkVerifyResult verify_draft_tree(
        const dh16_tree2::TwoBranchTree& tree,
        int64_t* out_accepted_tokens = nullptr,
        int* out_accepted_count = nullptr,
        bool return_logits = false,
        int top_logprobs = 0);

    // GPU top-k logprobs (NEFON_GPU_TOPK_LOGPROBS). When a verify call gets top_logprobs > 0 with
    // return_logits == false, rows [0..accepted] of host_verify_topk_logprobs() hold the emitted token's
    // logprob plus the top-k list, taken from the raw logits (before penalties / logit bias, T = 1).
    // The pointer is stable after init(); its contents are valid until the next verify call.
    bool gpu_topk_logprobs_enabled() const noexcept {
        return gpu_topk_logprobs_enabled_ && d_verify_topk_lp_ != nullptr &&
               h_verify_topk_lp_ != nullptr && d_verify_lp_tgt_ids_ != nullptr;
    }
    const TopKLogprobRowOut* host_verify_topk_logprobs() const noexcept { return h_verify_topk_lp_; }

    int draft_mtp(
        int64_t last_token,
        int pos,
        int max_k,
        std::vector<int64_t>& out_draft_ids);

    // Wave-82 P0: coupled DICE round RNG staging (must run BEFORE draft_mtp / draft_mtp_batch
    // so draft and verify share the exact same Gumbel-Max field for round seed S_t).
    bool dice_coupled_seed_enabled() const noexcept { return dice_coupled_seed_enabled_; }
    void prepare_dice_round(
        uint64_t rng_seed,
        float temperature,
        float min_p = 0.0f,
        bool allow_dice = true) noexcept;
    void prepare_dice_batch_slots(
        const int32_t* slot_ids,
        const NemoChonkSampleParams* row_sp,
        int B,
        bool allow_dice) noexcept;
    void prepare_nowait_batch_uniform(float neg_strength) noexcept;
    bool b4_studio_turbo_enabled() const noexcept { return b4_studio_turbo_enabled_; }
    // Wave-83 Track 2: V4 ring/DeltaLog in-graph sampled DICE commit + static in-graph nowait_bias.
    bool v4_sampled_ingraph_commit_enabled() const noexcept { return v4_sampled_ingraph_commit_; }
    bool dh16_nowait_bias_enabled() const noexcept { return dh16_nowait_bias_enabled_; }
    void set_nowait_bias_tokens(const std::vector<int32_t>& token_ids);
    void set_step_nowait_bias_from_sample_params(const NemoChonkSampleParams& sp) noexcept;
    void clear_step_nowait_bias() noexcept;
    void set_next_round_dice_seed(uint64_t next_seed, bool valid) noexcept;

    const float* host_logits() const;
    // W12-2: Per-row host verify logits [0..last_logits_rows_-1] for exact OpenAI logprobs + full MTP speed.
    const float* host_verify_logits_row(int row) const noexcept {
        if (row < 0 || row >= last_logits_rows_ || h_verify_logits_.empty()) return nullptr;
        const size_t off = static_cast<size_t>(row) * static_cast<size_t>(cfg_.vocab_size);
        return (off + static_cast<size_t>(cfg_.vocab_size) <= h_verify_logits_.size())
            ? (h_verify_logits_.data() + off) : nullptr;
    }
    NemoChonkPrefixCacheStats prefix_cache_stats() const;
    NemoChonkMoeStats moe_stats() const;
    // Refreshes cached MoE stats snapshot (blocking GPU->host copy inside moe_pool_).
    // Call ONLY at safe idle / turn-end boundaries; never from HTTP GET or SSE threads.
    void refresh_moe_stats_snapshot() noexcept;
    // Returns last refreshed MoE stats snapshot with zero CUDA/HIP calls.
    NemoChonkMoeStats cached_moe_stats() const noexcept;

    void set_gdp_decay_shift(float shift);
    float gdp_decay_shift() const { return gdp_decay_shift_; }
    // Wave-88 T2: breaker-gated GDP-Spectral-Anchor (default OFF = 0 B VRAM, 0 overhead)
    bool gdp_spectral_anchor_enabled() const noexcept {
        return gdp_spectral_anchor_cfg_.enabled &&
               d_gdp_spectral_anchor_flag_ != nullptr &&
               d_gdp_spectral_anchor_mask_ != nullptr &&
               gdp_spectral_anchor_mask_.valid();
    }
    bool gdp_spectral_anchor_armed() const noexcept {
        return gdp_spectral_anchor_enabled() && gdp_spectral_anchor_pulse_.armed();
    }
    int gdp_spectral_anchor_pulse_steps() const noexcept {
        return gdp_spectral_anchor_cfg_.pulse_steps;
    }
    bool arm_gdp_spectral_anchor(int steps = 0) noexcept;
    void disarm_gdp_spectral_anchor() noexcept;
    // Wave-96 T3: SA-HCB NoPE-DSA Duplicate-Cycle Span Mask (0 B VRAM; default inactive).
    void set_dsa_cycle_span_mask(int32_t lo, int32_t hi, int steps = 64) noexcept;
    void clear_dsa_cycle_span_mask() noexcept;
    bool dsa_cycle_span_mask_armed() const noexcept {
        return dsa_cycle_mask_lo_ >= 0 &&
               dsa_cycle_mask_hi_ > dsa_cycle_mask_lo_ &&
               dsa_cycle_mask_steps_left_ > 0;
    }
    int32_t dsa_cycle_mask_lo() const noexcept { return dsa_cycle_mask_lo_; }
    int32_t dsa_cycle_mask_hi() const noexcept { return dsa_cycle_mask_hi_; }
    // Wave-100 (Invention BC/BD): Quad-Aligned 512 B Tool-Span-Tombstone (0 B perm VRAM; default OFF).
    bool dsa_tool_tombstone_enabled() const noexcept { return dsa_tool_tombstone_enabled_; }
    bool dsa_tool_tombstone_armed() const noexcept {
        return dsa_tool_tombstone_enabled_ && dsa_tool_tombstone_count_ > 0;
    }
    int32_t dsa_tool_tombstone_count() const noexcept { return dsa_tool_tombstone_count_; }
    hf::nemochonk::tool_tombstone::TombstoneBuildResult set_dsa_tool_tombstones(
        const std::vector<hf::nemochonk::tool_tombstone::ToolTombstoneSpan>& raw_spans,
        int32_t current_seq_len) noexcept;
    void clear_dsa_tool_tombstones() noexcept;
    // Wave-100 (Deliverable 2): Real-File LeapStep macro_r1_to_r2 status accessors (default OFF).
    bool v4_leapstep_active() const noexcept { return v4_leapstep_active_; }
    hf::nemochonk::v4_leapstep::LeapStepRank v4_leapstep_rank() const noexcept { return v4_leapstep_rank_; }
    // Wave-96 T3: TKM-MTP & Smooth Gumbel alpha_h(T) status accessors.
    bool tkm_mtp_active() const noexcept {
        return tkm_mtp_enabled_ && !batch_slab_mode_ &&
               d_mtp_mirror_kv_ != nullptr &&
               d_mtp_mirror_pos_ != nullptr &&
               d_mtp_kv_pageable_ != nullptr;
    }
    bool lend_mtp_active() const noexcept {
        return lend_mtp_near_window_ > 0 && !batch_slab_mode_ && !in_guest_mode_;
    }
    int lend_mtp_near_window() const noexcept { return lend_mtp_near_window_; }
    const lend_mtp::LendMtpOverlay& lend_mtp_overlay() const noexcept { return lend_mtp_overlay_; }
    uint64_t tkm_mirror_gather_calls() const noexcept { return tkm_mirror_gather_calls_; }
    bool dsa_gumbel_alpha_scale_enabled() const noexcept { return dsa_gumbel_alpha_scale_enabled_; }
    float dsa_gumbel_beta() const noexcept { return dsa_gumbel_beta_; }
    // Wave-97 T1: Horizon-Speculative Retrieval (HSR) & AK5 Host-RAM GDP3 Excision Ring (both default OFF).
    bool hsr_enabled() const noexcept { return hsr_enabled_; }
    bool hot_vram_tier_spilled() const noexcept { return hot_vram_tier_spilled_; }
    bool hsr_needs_v4_gdp_banks() const noexcept {
        return v4_loop_enabled_ && !v4_readonly_ghost_;
    }
    bool hsr_eligible() const noexcept {
        if (!hsr_enabled_ || !hot_vram_tier_spilled_ || batch_slab_mode_ ||
            ag_hybrid_sequence_tainted_ ||
            !mflashkv_gpu_enabled_ || mflashkv_gpu_dirty_from_prefill_ ||
            kv_mode_ != NemoChonkKvMode::K4V2 || dsa_kv_row_bytes_ != 256ULL ||
            d_shared_big_ == nullptr || d_gdp_state_ == nullptr || d_gdp_conv_state_ == nullptr) {
            return false;
        }
        const bool need_v4 = hsr_needs_v4_gdp_banks();
        if (need_v4 && (d_v4_gdp_state_ == nullptr || d_v4_gdp_conv_state_ == nullptr ||
                        v4_gdp_state_stride_ == 0 || v4_gdp_conv_stride_ == 0)) {
            return false;
        }
        const size_t v4_ssm_bytes = need_v4 ? (v4_gdp_state_stride_ * sizeof(float)) : 0ULL;
        const size_t v4_conv_bytes = need_v4 ? (v4_gdp_conv_stride_ * sizeof(float)) : 0ULL;
        return hf::nemochonk::hsr::plan_shared_big_gdp_snapshot_slice(
            shared_big_elems_ * sizeof(float), 0ULL,
            gdp_state_elems_ * sizeof(float), gdp_conv_elems_ * sizeof(float),
            v4_ssm_bytes, v4_conv_bytes).valid;
    }
    bool hsr_vram_only_dsa_mode() const noexcept { return hsr_vram_only_dsa_mode_; }
    bool hsr_snapshot_valid() const noexcept { return hsr_snapshot_valid_; }
    bool set_hsr_vram_only_dsa_mode(bool on) noexcept;
    bool hsr_snapshot_gdp_to_shared_big(int max_draft_m = 0) noexcept;
    bool hsr_restore_gdp_from_shared_big() noexcept;
    bool hsr_last_draft_query(const float*& out_q, int& out_dim) const noexcept {
        if (!hsr_last_q_valid_ || !h_hsr_last_q_ || hsr_last_q_dim_ <= 0) return false;
        out_q = h_hsr_last_q_;
        out_dim = hsr_last_q_dim_;
        return true;
    }
    double hsr_estimated_t_scan_ms() const noexcept;
    hf::nemochonk::hsr::HsrStats hsr_stats() const noexcept { return hsr_ctrl_.stats(); }
    hf::nemochonk::hsr::HsrDinkelbachController& hsr_controller() noexcept { return hsr_ctrl_; }
    const hf::nemochonk::hsr::HsrDinkelbachController& hsr_controller() const noexcept { return hsr_ctrl_; }

    // Wave-98 T1: opt-in Dual-CCD 96 MiB 3D V-Cache Temporal-Lookahead 2M-8M CPU Co-Indexer (default OFF).
    bool dsa_dualccd_vcache_coindex_enabled() const noexcept {
        return dsa_dualccd_vcache_coindex_enabled_ && dualccd_coindexer_ != nullptr;
    }
    hf::nemochonk::dualccd_coindex::DualCcdVcacheCoIndexer* dualccd_coindexer() noexcept {
        return dualccd_coindexer_.get();
    }
    const hf::nemochonk::dualccd_coindex::DualCcdVcacheCoIndexer* dualccd_coindexer() const noexcept {
        return dualccd_coindexer_.get();
    }
    hf::nemochonk::dualccd_coindex::DualCcdCoIndexStats dualccd_vcache_coindex_stats() const noexcept {
        return dualccd_coindexer_ ? dualccd_coindexer_->stats()
                                  : hf::nemochonk::dualccd_coindex::DualCcdCoIndexStats{};
    }

    // Wave-100 T2: opt-in APSC-HSR + BLP-Cert asynchronous 8L query streaming & 0-FN Pareto cert (default OFF).
    bool hsr_apsc_pipeline_enabled() const noexcept {
        return hsr_apsc_pipeline_enabled_ && apsc_pipeline_ != nullptr;
    }
    bool apsc_begin_round(int32_t pos_start, int max_drafts) noexcept;
    bool apsc_on_draft_step(int step_idx) noexcept;
    void apsc_flush_drafts(int drafted_count, double draft_ms) noexcept;
    void apsc_end_round() noexcept;
    hf::nemochonk::apsc_hsr::ApscBlpStats apsc_hsr_blp_stats() const noexcept {
        return apsc_pipeline_
            ? apsc_pipeline_->stats(hsr_apsc_pipeline_enabled_)
            : hf::nemochonk::apsc_hsr::ApscBlpStats{};
    }

    // Wave-100 T2: opt-in Tri-Stage BP-CTC zero-VRAM counterfactual </think> M=1 probe reusing
    // W97-T1's d_shared_big_ GDP3 snapshot (0 B extra VRAM; restores exact [THINK] state immediately).
    bool probe_think_close_counterfactual(
        int64_t think_close_id,
        hf::nemochonk::bp_ctc::BpCtcProbeInput& out_probe) noexcept;

    // W106 T6: 0-byte-extra-VRAM persistent-mode tool-turn peek transaction reusing
    // W97-T1's d_shared_big_ GDP3 snapshot. Commits in-place on [TOOL_CALLS] (0 extra forward
    // pass, 0 rollback) or restores exact pre-[/THINK] state in ~36 us on final-answer prose.
    struct ToolPeekSnapshot {
        bool active = false;
        size_t saved_scores_bytes = 0;
        bool saved_use_m1_graphs = false;
        bool saved_has_dfly21_h = false;
        bool saved_dfly21_topk_valid[2] = {false, false};
        int saved_last_logits_rows = 0;
        int saved_last_logits_selected_row = 0;
        bool saved_cls_v2_pending_valid = false;
        bool backed_up_local_hid = false;
        bool backed_up_dfly_h1 = false;
    };
    bool begin_tool_peek(ToolPeekSnapshot& snap, int max_peek_tokens = 1) noexcept;
    bool step_tool_peek(int64_t tok_id, int32_t* h_argmax_out, bool return_logits) noexcept;
    void commit_tool_peek(ToolPeekSnapshot& snap, const int64_t* peeked_toks, int n_peeked) noexcept;
    void rollback_tool_peek(ToolPeekSnapshot& snap) noexcept;

    bool ak5_gdp3_ring_enabled() const noexcept { return ak5_enabled_ && ak5_ring_.allocated(); }
    int ak5_ring_interval() const noexcept { return ak5_ring_.interval(); }
    uint64_t ak5_generation() const noexcept { return ak5_generation_; }
    size_t ak5_allocated_host_bytes() const noexcept { return ak5_ring_.allocated_host_bytes(); }
    uint64_t ak5_captures() const noexcept { return ak5_ring_.captures(); }
    uint64_t ak5_rollbacks() const noexcept { return ak5_ring_.rollbacks(); }
    bool ak5_rollback_gdp3_to_pre_loop(int32_t t_loop_start) noexcept;
    // Wave-98 T2: Radeon Pro VII (16 GiB HBM2) Phase-B IPC client status (0 B VRAM when OFF).
    pro7_ipc::Pro7IpcClient& pro7_client() noexcept { return pro7_client_; }
    bool pro7_ipc_connected() const noexcept {
        // A repo ingest owns the sidecar: no session append, attend or prefill offload may run.
        return pro7_dual_gpu_enabled_ && !repo_slab_5l_ingesting_.load(std::memory_order_relaxed) &&
               pro7_client_.connected();
    }
    // Wave-123 B (NEFON_PRO7_REPO_KV_SLAB_5L, default 0): prefills a BOS-stripped repo in an isolated
    // guest sequence and streams its K4V2 + I4 rows of qo 3..7 into the mounted slab. The caller holds
    // the engine (turn gate). The live session is parked, or dropped when parking is unavailable.
    // Never throws for a refused or aborted ingest; an incomplete slab is never queryable.
    repo_kv_slab_5l::IngestResult ingest_repo_kv_slab_5l(
        const repo_kv_slab_5l::RepoSlab5LMeta& meta,
        std::span<const int32_t> tokens,
        int64_t bos_token_id,
        const std::function<bool()>& cancel_check = nullptr);
    // Wave-120 B: must the HTTP `reset_before_prefill` (plan_nemochonk_prefill: prefix_hit >
    // live current_seq_len) be DEFERRED into eval_prefill_impl so W119b-A can evaluate the
    // resident Pro VII prefix candidate? Returns false (=> caller runs the eager reset, which is
    // bit-identical to the previous behaviour) unless NEFON_PRO7_PREFIX_SKIP_REUPLOAD=1, a chain
    // is staged and the live history shares >= 1 block with the prompt. On true it
    // records the deferral (pro7_http_defer_ + a per-request flag consumed by eval_prefill_impl,
    // which then performs the identical reset itself via `if (cur_pos_ > 0)
    // reset_sequence_impl(preserve)` and fail-closes through RestoreGuard on any miss/exception).
    bool pro7_prefix_skip_defers_http_reset(const int64_t* tokens, int n_tokens,
                                            const omni::EmbedOverrideTable* mm_overrides) noexcept;
    hf::nemochonk::pro7_ipc::Pro7Stats pro7_dual_gpu_stats() const noexcept {
        auto stats = pro7_client_.stats(pro7_dual_gpu_enabled_);
        stats.prefix_skip_enabled = pro7_prefix_.enabled;
        stats.prefix_skip_hits = pro7_prefix_.hits.load(std::memory_order_relaxed);
        stats.prefix_skip_rows_saved = pro7_prefix_.saved.load(std::memory_order_relaxed);
        stats.prefix_skip_fallbacks = pro7_prefix_.fallbacks.load(std::memory_order_relaxed);
        stats.prefix_skip_http_defers = pro7_http_defer_.defers.load(std::memory_order_relaxed);
        stats.prefix_skip_http_fallbacks = pro7_http_defer_.fallbacks.load(std::memory_order_relaxed);
        stats.stage_d2h_opt = pro7_stage_d2h_opt_;
        return stats;
    }
    uint64_t w119_rearm_scrub_count() const noexcept {
        return w119_rearm_scrubs_.load(std::memory_order_relaxed);
    }
    // Wave-123-E: lock-free /api/stats snapshot (NEFON_B4_LOCAL_TOPK_REUSE / NEFON_B4_ACTIVE_LEN_SCAN_GRID).
    bool b4_pkt_indexer_enabled() const noexcept { return b4_pkt_indexer_enabled_; }
    uint64_t b4_pkt_indexer_calls() const noexcept { return b4_pkt_indexer_calls_.load(std::memory_order_relaxed); }
    uint64_t b4_pkt_indexer_fallbacks() const noexcept { return b4_pkt_indexer_fallbacks_.load(std::memory_order_relaxed); }
    uint64_t b4_pkt_indexer_perm_collapsed() const noexcept { return b4_pkt_indexer_perm_collapsed_.load(std::memory_order_relaxed); }
    bool b4_pkt_sampler_enabled() const noexcept { return b4_pkt_sampler_enabled_; }
    uint64_t b4_pkt_sampler_calls() const noexcept { return b4_pkt_sampler_calls_.load(std::memory_order_relaxed); }
    uint64_t b4_pkt_sampler_fallbacks() const noexcept { return b4_pkt_sampler_fallbacks_.load(std::memory_order_relaxed); }
    bool b4_pkt_sampler_row_bans_enabled() const noexcept { return b4_pkt_sampler_row_bans_enabled_; }
    uint64_t b4_pkt_sampler_row_bans_steps() const noexcept { return b4_pkt_sampler_row_bans_steps_.load(std::memory_order_relaxed); }
    // Wave-134-C: lock-free /api/stats snapshot (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, default OFF).
    hf::nemochonk::w134c::Telemetry w134c_b4_zero_sync_dv_telemetry() const noexcept {
        hf::nemochonk::w134c::Telemetry t{};
        t.enabled = b4_zero_sync_dv_enabled_;
        t.steps = b4_zero_sync_dv_steps_.load(std::memory_order_relaxed);
        t.fallbacks = b4_zero_sync_dv_fallbacks_.load(std::memory_order_relaxed);
        t.syncs_saved = b4_zero_sync_dv_syncs_saved_.load(std::memory_order_relaxed);
        for (int i = 0; i < hf::nemochonk::w134c::kIneligibleCount; ++i) {
            t.reject_counts[i] = b4_zero_sync_dv_reject_counts_[i].load(std::memory_order_relaxed);
        }
        return t;
    }
    // Wave-135-C: lock-free /api/stats snapshot (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE, default OFF).
    hf::nemochonk::w135c::Telemetry w135c_b4_zero_sync_live_phase_telemetry() const noexcept {
        hf::nemochonk::w135c::Telemetry t{};
        t.enabled = b4_zero_sync_live_phase_enabled_;
        t.steps = b4_zero_sync_live_phase_steps_.load(std::memory_order_relaxed);
        t.splice_merged_slots = b4_zero_sync_splice_merged_slots_.load(std::memory_order_relaxed);
        t.dv_trie_fusion_enabled = b4_zero_sync_dv_trie_fusion_enabled_;
        t.trie_fused_slots = b4_zero_sync_trie_fused_slots_.load(std::memory_order_relaxed);
        t.trie_mtp_highconf_skips = b4_zero_sync_trie_mtp_highconf_skips_.load(std::memory_order_relaxed);
        return t;
    }
    // Wave-135-C: the batch-MTP owner publishes THIS step's raw CPU SpecSplice suffix BEFORE calling
    // draft_mtp_batch (every NEFON_B4_SPECSPLICE_K4 step, also when every lookup returned 0, so a stale
    // suffix can never be consumed). draft_mtp_batch validates it for eligibility (slot_ids / B /
    // suffix_k <= K); forward_batch_verify consumes it one-shot on a zero-sync step.
    void publish_b4_zero_sync_splice_override(
        const int32_t* slot_ids, int B, int budget, bool keep_shape, const BatchMtpDraftResult& suffix,
        bool trie_fusion = false, float trie_mtp_prob_max = 0.75f,
        const int32_t* trie_k = nullptr, const int32_t (*trie_ids)[4] = nullptr) noexcept;
    // Wave-137-B: publish SymbolTrie candidates when SpecSplice is disabled (no splice block ran).
    void publish_b4_zero_sync_trie_override(
        const int32_t* slot_ids, int B, float mtp_prob_max,
        const int32_t* trie_k, const int32_t (*trie_ids)[4]) noexcept;
    hf::nemochonk::w123::B4ReuseTelemetry b4_reuse_telemetry() const noexcept {
        hf::nemochonk::w123::B4ReuseTelemetry t{};
        t.local_topk_reuse_enabled = b4_local_topk_reuse_;
        t.active_len_grid_enabled  = b4_active_len_grid_;
        t.topk_reuse_hits          = b4_topk_reuse_hits_.load(std::memory_order_relaxed);
        t.topk_reuse_veto_pro7     = b4_topk_reuse_veto_pro7_.load(std::memory_order_relaxed);
        t.topk_reuse_veto_mismatch = b4_topk_reuse_veto_mismatch_.load(std::memory_order_relaxed);
        t.idx_scans_m1             = b4_idx_scans_m1_.load(std::memory_order_relaxed);
        t.idx_scans_m2m3           = b4_idx_scans_m2m3_.load(std::memory_order_relaxed);
        return t;
    }
    // Wave-125-A: lock-free /api/stats snapshot (NEFON_B4_VRAM_BOX64_INDEX, default OFF).
    hf::nemochonk::w125::B4VramBox64Telemetry w125_b4_vram_box64_telemetry() const noexcept;
    bool w125_b4_vram_box64_enabled() const noexcept { return w125_b4_box64_enabled_ && w125_b4_box64_alloc_ok_; }
    uint64_t w125_b4_vram_box64_bytes() const noexcept { return w125_b4_box64_bytes_; }
    // Wave-127B: Zero-TTM-Cliff 512/512 outside-arena MTP residency & N48 Stage-0 router trace getters.
    bool   w127b_mtp_outside_arena_active() const noexcept { return moe_pool_.mtp_outside_arena_active(); }
    size_t w127b_mtp_outside_arena_bytes() const noexcept { return moe_pool_.mtp_outside_arena_bytes(); }
    double w127b_mtp_outside_probe_gbs() const noexcept { return moe_pool_.mtp_outside_probe_gbs(); }
    int    w127b_mtp_experts_resident() const noexcept { return moe_pool_.mtp_experts_resident(); }
    int    w127b_mtp_experts_total() const noexcept { return moe_pool_.mtp_experts_total(); }
    bool   n48_router_trace_active() const noexcept { return n48_router_trace_.active(); }
    // Wave-129A: Elastic Zero-TTM-Cliff XTX GDDR6 VRAM Index Pool + MTP-1L-only Top-K Tau/MinK getters.
    bool     w129a_b4_vram_idx_pool_active() const noexcept { return b4_vram_idx_pool_active_; }
    int      w129a_b4_vram_idx_slot_cap() const noexcept { return b4_vram_idx_slot_cap_; }
    int      w129a_b4_vram_idx_hot_layers() const noexcept { return b4_vram_idx_hot_layers_; }
    double   w129a_b4_vram_idx_outside_mib() const noexcept { return double(b4_vram_idx_outside_bytes_) / (1024.0 * 1024.0); }
    double   w129a_b4_vram_idx_total_mib() const noexcept { return double(b4_vram_idx_total_bytes_) / (1024.0 * 1024.0); }
    double   w129a_b4_vram_idx_probe_gbs() const noexcept { return b4_vram_idx_probe_gbs_; }
    uint64_t w129a_b4_vram_idx_steps() const noexcept { return b4_vram_idx_steps_.load(std::memory_order_relaxed); }
    uint64_t w129a_b4_vram_idx_host_fallbacks() const noexcept { return b4_vram_idx_host_fallbacks_.load(std::memory_order_relaxed); }
    uint64_t w129a_b4_vram_idx_catchup_syncs() const noexcept { return b4_vram_idx_catchup_syncs_.load(std::memory_order_relaxed); }
    uint64_t w129a_b4_vram_idx_pcie_bytes_saved() const noexcept { return b4_vram_idx_pcie_bytes_saved_.load(std::memory_order_relaxed); }
    // Wave-130-D: Hybrid split-tail GDDR6+Host index scan telemetry.
    bool     w130d_b4_vram_idx_split_tail_enabled() const noexcept { return b4_vram_idx_pool_active_ && b4_vram_idx_split_tail_enabled_; }
    uint64_t w130d_b4_vram_idx_split_tail_steps() const noexcept { return b4_vram_idx_split_tail_steps_.load(std::memory_order_relaxed); }
    uint64_t w130d_b4_vram_idx_split_tail_host_bytes() const noexcept { return b4_vram_idx_split_tail_host_bytes_.load(std::memory_order_relaxed); }
    float    w129a_mtp_only_topk_tau() const noexcept { return mtp_only_topk_tau_; }
    int      w129a_mtp_only_min_k() const noexcept { return mtp_only_min_k_; }
    // Wave-123 F (Astra 6.3 High Rank C): NEFON_B4_SPILLED_VERIFY_GRAPH telemetry for /api/stats.
    bool w123_b4_spilled_verify_graph_enabled() const noexcept { return w123_b4_spilled_verify_graph_; }
    bool w125_b4_sb_per_row_decensor_enabled() const noexcept { return b4_sb_per_row_decensor_enabled_; }
    bool w125_b4_spill_graph_churn_fix_enabled() const noexcept { return b4_spill_graph_churn_fix_; }
    uint64_t w123_b4_spill_graph_attempts() const noexcept { return w123_b4_spill_graph_stats_.attempts.load(std::memory_order_relaxed); }
    uint64_t w123_b4_spill_graph_hits() const noexcept { return w123_b4_spill_graph_stats_.hits.load(std::memory_order_relaxed); }
    uint64_t w123_b4_spill_graph_captures() const noexcept { return w123_b4_spill_graph_stats_.captures.load(std::memory_order_relaxed); }
    uint64_t b4_spill_graph_cache_evictions() const noexcept { return b4_verify_evictions_.load(std::memory_order_relaxed); }
    uint64_t b4_spill_graph_live_entries() const noexcept { return b4_verify_live_.load(std::memory_order_relaxed); }
    int b4_spill_graph_cache_cap() const noexcept {
        return static_cast<int>(batch_verify_graph_cache_[0].size());
    }
    bool w133e_b4_graph_collapse_slot_mask_enabled() const noexcept { return b4_graph_collapse_slot_mask_; }
    bool w133e_b4_pkt_bans_unified_enabled() const noexcept { return b4_pkt_bans_unified_; }
    int  w133e_b4_graph_global_cap() const noexcept { return b4_graph_global_cap_; }
    uint64_t b4_spill_graph_slot_mask_collapsed() const noexcept { return b4_spill_graph_slot_mask_collapsed_.load(std::memory_order_relaxed); }
    uint64_t b4_spill_graph_global_evictions() const noexcept { return b4_spill_graph_global_evictions_.load(std::memory_order_relaxed); }
        // ---- Wave-145-A telemetry (read by /api/stats; the http_server JSON lines are added by Engine) ----
        bool b4_aql2_zero_exec_enabled() const noexcept { return b4_aql2_zero_exec_live_enabled_; }
        uint64_t b4_aql2_zero_exec_captures() const noexcept { return b4_aql2_zero_exec_captures_.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_zero_exec_replays() const noexcept { return b4_aql2_zero_exec_replays_.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_zero_exec_fallbacks() const noexcept { return b4_aql2_zero_exec_fallbacks_.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_zero_exec_instantiates_skipped() const noexcept { return b4_aql2_zero_exec_instantiates_skipped_.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_zero_exec_evictions() const noexcept { return b4_aql2_zero_exec_evictions_.load(std::memory_order_relaxed); }
        // Packed w143e::PlanReject (low byte) | policy-reject flag (bit 8). "none" when 0.
        uint32_t b4_aql2_zero_exec_reject_code() const noexcept { return b4_aql2_zero_exec_reject_reason_.load(std::memory_order_relaxed); }
        const char* b4_aql2_zero_exec_reject_reason() const noexcept;
        // ---- Wave-153-A Pillar 1 telemetry (batch_verify_graph_cache_ AQL-2 Zero-Exec) ----
        bool b4_aql2_verify_zero_exec_enabled() const noexcept { return b4_aql2_verify_zero_exec_enabled_; }
        uint64_t b4_aql2_verify_zero_exec_captures() const noexcept { return b4_aql2_verify_zero_exec_stats_.captures.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_verify_zero_exec_replays() const noexcept { return b4_aql2_verify_zero_exec_stats_.replays.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_verify_zero_exec_execs_freed() const noexcept { return b4_aql2_verify_zero_exec_stats_.execs_freed.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_verify_zero_exec_fallbacks() const noexcept { return b4_aql2_verify_zero_exec_stats_.fallbacks.load(std::memory_order_relaxed); }
        uint64_t b4_aql2_verify_zero_exec_evictions() const noexcept { return b4_aql2_verify_zero_exec_stats_.evictions.load(std::memory_order_relaxed); }
        uint32_t b4_aql2_verify_zero_exec_reject_code() const noexcept { return b4_aql2_verify_zero_exec_reject_reason_.load(std::memory_order_relaxed); }
        bool b4_elastic12_canonical_sort_active() const noexcept { return b4_elastic12_canonical_sort_enabled_; }
        uint64_t b4_elastic12_kmin1_enforced() const noexcept { return b4_elastic12_kmin1_enforced_.load(std::memory_order_relaxed); }
        uint64_t b4_elastic12_canonical_collapses() const noexcept { return b4_elastic12_canonical_collapses_.load(std::memory_order_relaxed); }
        uint32_t b4_elastic12_canonical_keys_observed() const noexcept { return b4_elastic12_canonical_keys_observed_.load(std::memory_order_relaxed); }
        uint32_t b4_elastic12_canonical_verdict() const noexcept { return b4_elastic12_canonical_last_verdict_.load(std::memory_order_relaxed); }
        const char* b4_elastic12_canonical_verdict_name() const noexcept;
    int b4_graph_mem_trim_interval() const noexcept { return b4_graph_mem_trim_interval_; }
    int b4_graph_reset_min_free_mib() const noexcept { return b4_graph_reset_min_free_mib_; }
    uint64_t b4_graph_mem_trim_calls() const noexcept { return b4_graph_mem_healer_.stats().trim_calls; }
    uint64_t b4_graph_low_vram_resets() const noexcept { return b4_graph_mem_healer_.stats().low_vram_resets; }
    uint64_t b4_graph_mem_last_free_mib() const noexcept { return b4_graph_mem_healer_.stats().last_free_mib; }         // effective min(hip,sysfs)
    uint64_t b4_graph_mem_last_hip_free_mib() const noexcept { return b4_graph_mem_healer_.stats().last_hip_free_mib; }
    uint64_t b4_graph_mem_last_sysfs_free_mib() const noexcept { return b4_graph_mem_healer_.stats().last_sysfs_free_mib; }
    // Wave-140C: full-scope graph-mem healer + bounded seg8m cache telemetry
    bool b4_graph_heal_full_scope() const noexcept { return b4_graph_heal_full_scope_; }
    int seg8m_graph_cache_cap() const noexcept { return seg8m_graph_cache_cap_; }
    uint64_t seg8m_graph_evictions() const noexcept { return seg8m_graph_evictions_.load(std::memory_order_relaxed); }
    uint64_t b4_graph_mem_last_reset_recovered_mib() const noexcept { return b4_graph_mem_last_reset_recovered_mib_.load(std::memory_order_relaxed); }
    uint64_t b4_graph_mem_total_recovered_mib() const noexcept { return b4_graph_mem_total_recovered_mib_.load(std::memory_order_relaxed); }
    // Wave-144-A: segB4 (NEFON_B4_SEG_PRO7_SPLITK=1) live telemetry for /api/stats (lock-free reads).
    bool w144a_segb4_enabled() const noexcept { return w144a_segb4_enabled_; }
    int w144a_segb4_cache_cap() const noexcept { return segb4_graph_cache_.cap(); }
    size_t w144a_segb4_live_graphs() const noexcept { return segb4_graph_cache_.size(); }
    uint64_t w144a_segb4_steps() const noexcept { return w144a::w144a_segb4_steps.load(std::memory_order_relaxed); }
    uint64_t w144a_segb4_segments_replayed() const noexcept { return w144a::w144a_segb4_segments_replayed.load(std::memory_order_relaxed); }
    uint64_t w144a_segb4_pro7_rpcs() const noexcept { return w144a::w144a_segb4_pro7_rpcs.load(std::memory_order_relaxed); }
    uint64_t w144a_segb4_fallbacks() const noexcept { return w144a::w144a_segb4_fallbacks.load(std::memory_order_relaxed); }
    uint64_t w144a_segb4_captures() const noexcept { return w144a::w144a_segb4_captures.load(std::memory_order_relaxed); }
    uint64_t w144a_segb4_evictions() const noexcept { return w144a::w144a_segb4_evictions.load(std::memory_order_relaxed); }
    // Wave-138-C: per-field b4_spill_graph key churn histogram (miss-capture only)
    // + safe packet-driven key-collapse (default OFF).
    bool w138c_b4_graph_key_pkt_collapse_enabled() const noexcept { return b4_graph_key_pkt_collapse_; }
    uint64_t b4_spill_graph_key_pkt_collapsed() const noexcept { return b4_spill_graph_key_pkt_collapsed_.load(std::memory_order_relaxed); }
    const hf::nemochonk::w138c::B4GraphKeyChurnStats& w138c_b4_graph_key_churn() const noexcept { return b4_graph_key_churn_; }
    uint64_t w123_b4_spill_graph_rejects() const noexcept { return w123_b4_spill_graph_stats_.rejects.load(std::memory_order_relaxed); }
    uint64_t w123_b4_spill_graph_destroy_calls() const noexcept { return w123_b4_spill_graph_stats_.destroy_calls.load(std::memory_order_relaxed); }
    uint64_t w123_b4_spill_graph_destroy_skipped() const noexcept { return w123_b4_spill_graph_stats_.destroy_skipped.load(std::memory_order_relaxed); }
    uint64_t w123_b4_spill_graph_reject_count(int r) const noexcept { return w123_b4_spill_graph_stats_.reject_count(r); }
    int w123_b4_spill_graph_last_reject() const noexcept { return w123_b4_spill_graph_stats_.last_reject.load(std::memory_order_relaxed); }
    static const char* w123_b4_spill_graph_reject_str(int r) noexcept {
        return (r >= 0 && r < hf::nemochonk::w123::kB4SpillGraphRejectCount) ? hf::nemochonk::w123::kB4SpillGraphRejectStr[r] : "out_of_range";
    }
    // Wave-123 F: full eligibility (fail closed) for capturing/replaying THIS step's batch graph on the
    // W49A spilled tier. Pure host-side query over engine state + h_batch_pkt_; no GPU work, no sync.
    hf::nemochonk::w123::B4SpillGraphEligibility w123_b4_spilled_graph_eligibility(
        int M, bool dsa_sparse_mode, bool check_local_scan_only = false) const noexcept;
    // Wave-120 C: times the legacy solo re-arm hook was refused inside a W49A batch-slot prefill.
    uint64_t w120_rearm_hook_suppressed() const noexcept {
        return w120_rearm_hook_suppressed_.load(std::memory_order_relaxed);
    }
    // Wave-117C: NEFON_PRO7_XTX_PHASE_TIMING=1 per-phase XTX/host decode-round profile (lock-free read).
    hf::nemochonk::w117c::XtxPhaseSnapshot pro7_xtx_phase_snapshot() const noexcept {
        return pro7_xtx_phase_.snapshot();
    }
    bool statetier_int8() const { return statetier_int8_; }
    bool q4_trunk() const { return use_q4_trunk_; }
    bool is_moe_exl3() const { return moe_pool_.is_exl3_mode(); }
    NemoChonkKvMode kv_mode() const { return kv_mode_; }
    bool kv_eden_unbiased() const noexcept { return kv_eden_unbiased_; }
    bool dsa_kv_is_host() const noexcept { return dsa_kv_is_host_; }
    bool idx_int4() const noexcept { return idx_int4_; }
    bool idx_scores_aliased() const noexcept {
        return d_idx_scores_ != nullptr && d_buf_qkv_ != nullptr &&
               (d_idx_scores_ == d_buf_qkv_ ||
                (d_shared_big_ != nullptr &&
                 d_idx_scores_ >= d_shared_big_ &&
                 d_idx_scores_ < d_shared_big_ + shared_big_elems_));
    }
    int idx_score_rows() const noexcept { return idx_score_rows_; }
    int moe_super_batch() const noexcept { return moe_super_batch_; }
    bool ingraph_mtp_kv_enabled() const noexcept { return ingraph_mtp_kv_; }
    bool mtp_ingraph_step0_enabled() const noexcept { return mtp_ingraph_step0_enabled_; }
    bool mtp_ingraph_step0_dice_enabled() const noexcept { return mtp_ingraph_step0_dice_enabled_; }
    bool last_verify_ingraph_step0() const noexcept { return last_verify_ingraph_step0_; }
    bool last_verify_ingraph_sampled_commit_ring() const noexcept { return last_verify_ingraph_sampled_commit_ring_; }
    bool last_verify_ingraph_sampled_commit_deltalog() const noexcept { return last_verify_ingraph_sampled_commit_deltalog_; }
    uint64_t mtp_ingraph_step0_hits() const noexcept { return mtp_ingraph_step0_hits_; }
    uint64_t mtp_ingraph_step0_early_exits() const noexcept { return mtp_ingraph_step0_early_exits_; }
    int vocab_ema_stride() const noexcept { return vocab_ema_stride_; }
    bool gdp_decode_fused_enabled() const noexcept { return gdp_decode_fused_; }
    bool dsa_idx_bf16_fused_enabled() const noexcept { return dsa_idx_bf16_fused_; }
    bool dsa_kv_cross_prefetch_enabled() const noexcept { return dsa_kv_cross_prefetch_; }
    bool prefill_chunk_graph_enabled() const noexcept { return prefill_chunk_graph_enabled_; }
    uint64_t prefill_chunk_graph_launches() const noexcept { return prefill_chunk_graph_launches_; }
    uint64_t dsa_prefill_flushes() const noexcept { return dsa_prefill_flushes_; }
    bool moe_shexp_parallel_dag_enabled() const noexcept { return moe_shexp_parallel_dag_; }
    int gdp_cder_mode() const noexcept { return gdp_cder_mode_; }
    bool gdp_wy_shadow_active() const noexcept { return gdp_wy_shadow_active_; }
    bool gdp_deltalog_active() const noexcept { return gdp_deltalog_active_; }
    int gdp_deltalog_max_m() const noexcept { return gdp_deltalog_max_m_; }
    bool dsa_str_pointer_copy_enabled() const noexcept { return dsa_str_pointer_copy_enabled_; }
    uint64_t dsa_str_hits() const noexcept { return dsa_str_hits_; }
    uint64_t dsa_str_oov_rescues() const noexcept { return dsa_str_oov_rescues_; }
    uint64_t dsa_str_cont_ext() const noexcept { return dsa_str_cont_ext_; }
    bool v4_macro_rtr_ro_enabled() const noexcept { return v4_macro_rtr_ro_enabled_; }
    bool v4_macro_rtr_ro_active() const noexcept { return v4_macro_rtr_ro_active_; }
    bool v4_allow_macro() const noexcept { return v4_allow_macro_; }
    int v4_macro_scratch_rows() const noexcept { return v4_macro_scratch_rows_; }
    float v4_macro_tau() const noexcept { return v4_macro_tau_; }
    bool v4_macro_enable_high() const noexcept { return v4_macro_enable_high_; }
    float v4_macro_tau_high() const noexcept { return v4_macro_tau_high_; }
    float v4_macro_tau_max() const noexcept { return v4_macro_tau_max_; }
    float v4_macro_tau_persistent() const noexcept { return v4_macro_tau_persistent_; }
    uint64_t v4_macro_r2_checked() const noexcept { return verify_macro_r2_checked_.load(std::memory_order_relaxed); }
    uint64_t v4_macro_r2_launches() const noexcept { return verify_macro_r2_graph_launches_.load(std::memory_order_relaxed); }
    uint64_t v4_macro_r2_skipped_inactive() const noexcept { return verify_macro_r2_skipped_inactive_.load(std::memory_order_relaxed); }
    uint64_t v4_macro_r2_skipped_effort() const noexcept { return verify_macro_r2_skipped_effort_.load(std::memory_order_relaxed); }
    uint64_t v4_macro_r2_skipped_m_cap() const noexcept { return verify_macro_r2_skipped_m_cap_.load(std::memory_order_relaxed); }
    uint64_t v4_macro_r2_skipped_nongraph() const noexcept { return verify_macro_r2_skipped_nongraph_.load(std::memory_order_relaxed); }
    uint64_t v4_macro_r2_batch_steps() const noexcept { return verify_macro_r2_batch_steps_.load(std::memory_order_relaxed); }
    // Wave-111C: live /health telemetry for V4 Segmented XTX HIP Graphs + Mid-MoE || Pro7 overlap.
    w110b_v4_seg::V4SegTelemetrySnapshot v4_seg_graph_telemetry() const noexcept {
        w110b_v4_seg::V4SegTelemetrySnapshot s{};
        s.seg8m_enabled = seg8m_graphs_enabled_;
        s.v4_seg_enabled = v4_seg_graphs_enabled_;
        s.moe_overlap_enabled = v4_seg_moe_pro7_overlap_;
        s.tail_ingraph_enabled = v4_seg_tail_ingraph_commit_;
        s.in_graph_staging_enabled = v4_seg_in_graph_staging_;
        s.hits = v4_seg_graph_hits_.load(std::memory_order_relaxed);
        s.misses = v4_seg_graph_misses_.load(std::memory_order_relaxed);
        s.last_reject_reason = v4_seg_graph_last_reject_reason_.load(std::memory_order_relaxed);
        s.dsa_hits = v4_seg_dsa_hits_.load(std::memory_order_relaxed);
        s.dsa_misses = v4_seg_dsa_misses_.load(std::memory_order_relaxed);
        s.dsa_last_reject_reason = v4_seg_dsa_last_reject_reason_.load(std::memory_order_relaxed);
        s.moe_overlap_launches = v4_seg_moe_overlap_launches_.load(std::memory_order_relaxed);
        s.tail_ingraph_commits = v4_seg_tail_ingraph_commits_.load(std::memory_order_relaxed);
        s.tail_ingraph_step0 = v4_seg_tail_ingraph_step0_.load(std::memory_order_relaxed);
        s.seg8m_captured = seg8m_captured_atomic_.load(std::memory_order_relaxed);
        s.seg8m_launches = seg8m_launches_atomic_.load(std::memory_order_relaxed);
        s.single_gdp_captured = seg8m_single_gdp_captured_atomic_.load(std::memory_order_relaxed);
        s.single_gdp_launches = seg8m_single_gdp_launches_atomic_.load(std::memory_order_relaxed);
        s.v4_pair_captured = seg8m_v4_pair_captured_atomic_.load(std::memory_order_relaxed);
        s.v4_pair_launches = seg8m_v4_pair_launches_atomic_.load(std::memory_order_relaxed);
        s.dsa_pre_captured = seg8m_dsa_pre_captured_atomic_.load(std::memory_order_relaxed);
        s.dsa_pre_launches = seg8m_dsa_pre_launches_atomic_.load(std::memory_order_relaxed);
        s.dsa_mid_moe_captured = seg8m_dsa_mid_moe_captured_atomic_.load(std::memory_order_relaxed);
        s.dsa_mid_moe_launches = seg8m_dsa_mid_moe_launches_atomic_.load(std::memory_order_relaxed);
        s.dsa_post_captured = seg8m_dsa_post_captured_atomic_.load(std::memory_order_relaxed);
        s.dsa_post_launches = seg8m_dsa_post_launches_atomic_.load(std::memory_order_relaxed);
        s.tail_captured = seg8m_tail_captured_atomic_.load(std::memory_order_relaxed);
        s.tail_launches = seg8m_tail_launches_atomic_.load(std::memory_order_relaxed);
        s.captures_total =
            static_cast<uint64_t>(s.seg8m_captured) +
            static_cast<uint64_t>(s.single_gdp_captured) +
            static_cast<uint64_t>(s.v4_pair_captured) +
            static_cast<uint64_t>(s.dsa_pre_captured) +
            static_cast<uint64_t>(s.dsa_mid_moe_captured) +
            static_cast<uint64_t>(s.dsa_post_captured) +
            static_cast<uint64_t>(s.tail_captured);
        s.launches_total =
            s.seg8m_launches + s.single_gdp_launches + s.v4_pair_launches +
            s.dsa_pre_launches + s.dsa_mid_moe_launches + s.dsa_post_launches + s.tail_launches;
        return s;
    }
    // Wave-114-B: live /health + /api/stats telemetry for the opt-in FastLoop (arXiv:2612.43564)
    // Mixed-Depth M=8 wavefront control plane (NEFON_V4_FASTLOOP_M8, default 0). Read-only
    // observer: with the flag OFF every counter stays 0 and the token stream is unchanged.
    bool fastloop_m8_enabled() const noexcept { return fastloop_m8_enabled_; }
    fastloop_m8_wiring::TelemetrySnapshot fastloop_m8_telemetry() const noexcept { return fastloop_m8_.telemetry(); }
    // Wave-116 Track A: FastLoop M=8 FUSED data-plane control core (NEFON_V4_FASTLOOP_M8_FUSED, default 0).
    // Host-only classifier: evaluates the data-plane gates per solo verify step and counts the steps
    // whose fused row-split graph would be admissible. The emitter is not wired (emitter_wired = 0), so
    // every step stays on the bit-identical sequential r=1 + r=2 path with the flag OFF or ON.
    bool fastloop_m8_fused_enabled() const noexcept { return fastloop_m8_fused_enabled_; }
    fastloop_m8_fused::FusedTelemetrySnapshot fastloop_m8_fused_telemetry() const noexcept { return fastloop_m8_fused_.telemetry(); }
    int kv_mirror_rows() const noexcept { return kv_mirror_.rows(); }
    // Wave-110 Track D: live proof whether solo decode actually runs on the VRAM KV mirror.
    bool kv_mirror_active() const noexcept { return kv_mirror_.active(); }
    const char* kv_mirror_step_blocker() const noexcept {
        return KvScratchMirror::step_blocker_name(kv_mirror_last_step_blocker_);
    }
    float mtp_rwf_w() const noexcept { return mtp_rwf_w_; }
    float wiener_alpha() const noexcept { return wiener_alpha_; }
    int gdp_wy_committed_idx() const noexcept { return gdp_wy_host_committed_idx_; }
    bool page_balsa64_active() const noexcept { return page_balsa64_active_; }
    int page_balsa64_max_pages() const noexcept { return pb64_max_pages_; }
    uint64_t page_balsa64_prune_calls() const noexcept { return pb64_prune_calls_; }

    void save_session(const std::string& path);
    bool load_session(const std::string& path);

private:
    std::unique_ptr<lastkv::Adapter> lastkv_;
    // Wave-120 Track A: LastKV device adapter (single outside-arena cudaMalloc after arena_.freeze(),
    // so the expert pool and .mslot arena layout are untouched by construction).
    std::unique_ptr<lastkv::DeviceState> lastkv_dev_;
    uint8_t* d_lastkv_dev_buf_ = nullptr;      // [matrices | q_proj | o_proj | idx_proj (v2)]
    uint64_t  lastkv_dev_buf_bytes_ = 0;
    float*    d_lastkv_q_proj_ = nullptr;      // [kMaxM * 16, 256] f32, graph-capture-safe fixed address
    float*    d_lastkv_o_proj_ = nullptr;      // [kMaxM * 16, 256] f32
    float*    d_lastkv_idx_proj_ = nullptr;    // v2.1: [16, 4, 128] f32
    void init_lastkv_device();
    void release_lastkv_device() noexcept;
    // Wave-123 Track A: compact per-layer hot tier (NEFON_LASTKV_RECLAIM=1, nemochonk_lastkv_reclaim.hpp).
    struct BlockWeights;
    struct BatchDecodePacket;
    struct LastkvRun { int slot = 0, row = 0, past = 0, rows = 0; };  // consecutive rows of one slot
    lastkv::HotLayout hot_layout_;
    uint8_t* d_lastkv_stage_ = nullptr;        // VRAM staging window, outside the arena
    lastkv::StageLayout lastkv_stage_{};
    uint8_t* h_lastkv_undo_ = nullptr;         // pinned host undo rings (kernels only)
    uint8_t* d_lastkv_undo_ = nullptr;
    lastkv::UndoLayout lastkv_undo_{};
    std::vector<lastkv::LayerLedger> lastkv_ledger_;  // [slot * 8 + qo]; donors use .end only
    bool lastkv_compact_active() const noexcept { return hot_layout_.active; }
    // Counts the refusal and throws. Callers check every run before they touch a ring row.
    [[noreturn]] void lastkv_compact_refuse(const char* path, const std::string& why) const;
    void init_lastkv_reclaim(bool requested);
    void release_lastkv_reclaim() noexcept;
    int lastkv_collect_runs(int M, int past_len, const BatchDecodePacket* d_batch_pkt, LastkvRun* out, int cap) const;
    void lastkv_compact_note_donor_write(int qo, int M, int past_len, const BatchDecodePacket* d_batch_pkt);
    void run_lastkv_compact_consumer(
        const BlockWeights& bw, int qo, int M, int past_len, bool read_only, bool idx_k_ready,
        int mqa_splits, const float* dsa_head_alpha, const BatchDecodePacket* d_batch_pkt);
    void lastkv_compact_copy_slot(int src_slot, int dst_slot, int prefix_len);
    // Longest sequence the hot tier can hold. The compact tier bounds solo runs by one slot as well.
    int hot_sequence_cap() const noexcept {
        return hot_layout_.active ? int(hot_layout_.slot_hot_cap) : hot_vram_tier_tokens_;
    }
    lastkv::RingView lastkv_ring_view(int qo, int slot, bool idx) const noexcept;
    // Byte offset of layer qo in the active tier. Uniform stride unless the compact tier is live.
    size_t dsa_kv_layer_off(size_t qo) const noexcept { return hot_layout_.kv_off(int(qo), dsa_kv_layer_bytes_); }
    size_t dsa_idx_k_layer_off(size_t qo) const noexcept { return hot_layout_.idx_off(int(qo), dsa_idx_k_layer_bytes_); }
    uint8_t* hot_kv_layer_ptr(size_t qo) const noexcept {
        return d_dsa_kv_hot_ + hot_layout_.kv_off(int(qo), dsa_kv_hot_layer_bytes_);
    }
    uint8_t* hot_idx_layer_ptr(size_t qo) const noexcept {
        return d_dsa_idx_k_hot_ + hot_layout_.idx_off(int(qo), dsa_idx_k_hot_layer_bytes_);
    }
    static constexpr int PREFIX_BLOCK_TOKENS = 256;

    struct WideConnectionWeights {
        float* read_logit = nullptr;      // [num_residuals] F32
        float* write_logit = nullptr;     // [num_residuals] F32
        float* retention_logit = nullptr; // [num_residuals] F32
        float* norm_w = nullptr;          // [dim] F32
    };

    struct BlockWeights {
        NemoChonkBlockSpec spec{};

        WideConnectionWeights attn_conn;

        // GDP mixer weights
        MatrixWeight gdp_wqkv{};          // [C, dim] MXFP8 or BF16 (packed wq + wk + wv)
        MatrixWeight gdp_wq{};            // [q_dim, dim] optional separate Q (EXL3 / PyTorch layout)
        MatrixWeight gdp_wk{};            // [k_dim, dim] optional separate K (EXL3 / PyTorch layout)
        MatrixWeight gdp_wv{};            // [v_dim, dim] optional separate V (EXL3 / PyTorch layout)
        MatrixWeight gdp_wo_gate{};       // [v_dim, dim] MXFP8 or BF16
        MatrixWeight gdp_w_decay{};       // [v_heads, dim] BF16
        MatrixWeight gdp_w_beta{};        // [v_heads * R, dim] BF16
        MatrixWeight gdp_wo{};            // [dim, v_dim] MXFP8 or BF16
        float* gdp_conv_w = nullptr;      // [C, conv_k] F32 (packed q_conv1d + k_conv1d + v_conv1d)
        float* gdp_a_log = nullptr;       // [v_heads] F32
        float* gdp_dt_bias = nullptr;     // [v_heads] F32
        float* gdp_o_norm = nullptr;      // [v_dim] F32

        // DSA mixer weights
        MatrixWeight dsa_wq{};            // [q_dim, dim]
        MatrixWeight dsa_wk{};            // [kv_dim, dim]
        MatrixWeight dsa_wv{};            // [kv_dim, dim]
        MatrixWeight dsa_wo{};            // [dim, q_dim]
        float* idx_q_in_norm_w = nullptr; // [dim] F32
        float* idx_q_in_norm_b = nullptr; // [dim] F32
        MatrixWeight idx_wq_b{};          // [idx_h * idx_d, dim]
        MatrixWeight idx_wk{};            // [idx_d, dim] BF16
        MatrixWeight idx_weights_proj{};  // [idx_h, dim] BF16
        float* idx_k_norm_w = nullptr;    // [idx_d] F32
        float* idx_k_norm_b = nullptr;    // [idx_d] F32

        // FFN / Shortcut-MoE weights
        WideConnectionWeights ffn_conn;
        MatrixWeight dense_w1{};          // [hidden_dim, dim]
        MatrixWeight dense_w2{};          // [dim, hidden_dim]

        float* shortcut_read_logit = nullptr; // [num_residuals] F32
        float* shortcut_norm_w = nullptr;     // [dim] F32
        int num_experts = 0;                  // per-layer routed expert count E_l (layer-adaptive REAM)
        MatrixWeight gate{};                  // [num_experts, dim] BF16
        router_int8::RouterInt8Weight gate_int8{}; // Wave-89 T5: optional PhTr+MC INT8 gate (0 B when OFF)
        float* router_biases = nullptr;       // [num_experts] F32 (optional)
        MatrixWeight routed_down{};           // [latent_dim, dim] BF16
        float* routed_norm = nullptr;         // [latent_dim] F32
        MatrixWeight routed_up{};             // [dim, latent_dim] BF16
        MatrixWeight shexp_w1{};              // [sh_ff, dim]
        MatrixWeight shexp_w2{};              // [dim, sh_ff]

        // Runtime Multi-LoRA target slot indices (-1 = untargeted by all loaded runtime LoRAs)
        int lora_slot_gdp_wq = -1;
        int lora_slot_gdp_wk = -1;
        int lora_slot_gdp_wv = -1;
        int lora_slot_gdp_wo_gate = -1;
        int lora_slot_gdp_wo = -1;
        int lora_slot_dsa_wq = -1;
        int lora_slot_dsa_wk = -1;
        int lora_slot_dsa_wv = -1;
        int lora_slot_dsa_wo = -1;
        int lora_slot_idx_wq_b = -1;
        int lora_slot_idx_wk = -1;
        int lora_slot_dense_w1 = -1;
        int lora_slot_dense_w2 = -1;
        int lora_slot_shexp_w1 = -1;
        int lora_slot_shexp_w2 = -1;
        int lora_slot_routed_down = -1;
        int lora_slot_routed_up = -1;
    };

    struct MtpWeights {
        bool loaded = false;
        bool is_moe = true;
        bool has_shortcut = true;
        float* norm_e = nullptr;          // [dim] F32
        float* norm_h = nullptr;          // [dim] F32
        MatrixWeight mtp_linear{};        // [dim, 2 * dim]
        float* norm = nullptr;            // [dim] F32

        float* attn_norm = nullptr;       // [dim] F32
        MatrixWeight wq{};
        MatrixWeight wk{};
        MatrixWeight wv{};
        MatrixWeight wo{};
        float* idx_q_in_norm_w = nullptr;
        float* idx_q_in_norm_b = nullptr;
        MatrixWeight idx_wq_b{};
        MatrixWeight idx_wk{};
        MatrixWeight idx_weights_proj{};
        float* idx_k_norm_w = nullptr;
        float* idx_k_norm_b = nullptr;

        float* ffn_norm = nullptr;        // [dim] F32
        float* shortcut_norm = nullptr;   // [dim] F32
        int num_experts = 0;              // MTP routed expert count (may differ from trunk REAM)
        MatrixWeight gate{};
        float* router_biases = nullptr;
        MatrixWeight routed_down{};
        float* routed_norm = nullptr;
        MatrixWeight routed_up{};
        MatrixWeight shexp_w1{};
        MatrixWeight shexp_w2{};
        MatrixWeight dense_w1{};
        MatrixWeight dense_w2{};
    };

    struct PrefixKvChunk {
        std::shared_ptr<std::vector<uint8_t>> data;
        uint64_t slot_checksum = 0;
        Hash128 parent_hash{};
        int block_idx = -1;
        std::vector<int64_t> tokens;
        uint64_t last_use = 0;
        bool dirty_spill = true;
        bool reused_root = false;
        bool pinned = false;
        uint64_t pin_turn = 0; // W51: pin-turn clock stamp of the bounded lease (0 = never pinned)
    };

    struct PrefixStateEntry {
        std::shared_ptr<std::vector<uint8_t>> state_bytes;
        uint64_t slot_checksum = 0;
        Hash128 parent_hash{};
        int block_idx = -1;
        int prefix_len = 0;
        CkptKind kind = CkptKind::Prompt;
        uint64_t last_use = 0;
        bool reused_root = false;
        bool dirty_spill = true;
        bool pinned = false;
        uint64_t pin_turn = 0; // W51: pin-turn clock stamp of the bounded lease (0 = never pinned)
    };

    enum ProfPhase : uint8_t {
        kProfDense = 0,
        kProfMoe = 1,
        kProfGdp = 2,
        kProfDsa = 3,
        kProfNorms = 4,
        kProfLmHead = 5,
        kProfOther = 6,
        // ---- Wave-29 WS-A-1: DSA sub-buckets (APPENDED; indices 0..6 are untouched) ----
        // kProfDsa stays the residual bucket for DSA code that is not covered by a sub-mark
        // (e.g. the W14-4 unpinned-mmap pageable branch, or an early return). The printed
        // dsa= figure is the sum of kProfDsa + the four sub-buckets, so it stays directly
        // comparable with pre-Wave-29 prefill-prof lines.
        kProfDsaKvStage = 7,  // DSA KV quant-store / host-KV staging issued before the indexer
        kProfDsaProj    = 8,  // indexer q/k/weights projections + dsa_idx_q_prepare
        kProfDsaIdx     = 9,  // indexer-K store + k2/SID/PB64 scan + exact top-k
        kProfDsaMqa     = 10, // sparse MQA (FA2) + union/host-KV staging + next-layer prefetch
        kProfGdpConv1d  = 11, // GDP prefill sub-buckets (closing marks; kProfGdp keeps the residual)
        kProfGdpGates   = 12,
        kProfGdpWyC16   = 13,
        kProfGdpRecurrence = 14,
        kProfGdpGateNorm = 15,
        kNumProfPhases = 16
    };
    static constexpr int PROF_EVENT_CAP = 768;

    // Wave-77B: one HSA AQL replay session per graph cache entry (non-null => replay_sync() instead of cudaGraphLaunch).
    // It is destroyed with the entry, which the destroy_*_graphs() calls do before moe_pool_.release() and arena_.release().
#if NEFON_ENGINE_AQL_REPLAY
    using AqlSession = hf::nemochonk::aql_replay::AqlReplaySession;
#else
    struct AqlSession {}; // no HSA runtime: the slots stay empty and every graph runs through cudaGraphLaunch
#endif
    using AqlSessionPtr = std::unique_ptr<AqlSession>;

    struct M1WholeGraphEntry {
        cudaGraphExec_t exec = nullptr;
        int regime = -1;
        int32_t banned_tok = -2;
        int32_t banned_tok2 = -2;
        bool dev_emb = false;
        int lora_variant = 0; // 0=none/inactive fused path, 1+adapter_idx=active LoRA path
        bool skip_argmax = false; // true when sampled M=1 reads d_logits_ directly via GPU sampler
        bool dynamic_pos_topk = false;
        int dynamic_k_min = 256;
        bool stride_is_refresh = false;
        int stride_r_base = -2; // -2=non-stride, -1=pure_stride refresh, >=0=pure_stride reuse r_base
        bool v4_active = true;
        int v4_k_micro = 1;
        float v4_gate_tau = -1.0f;
        int dual_zone_hot_rows = 0; // Wave-78 Track 3B: hot_prefix_end baked into graph (0 = single-zone PCIe)
        bool sid64_active = false;  // Wave-78 Track 3B: GpuSid64 + AnchorDelta-Sub15 captured in graph
        bool macro_r2_topk_reuse = false; // Wave-96: V4 3x2 Macro Pass-2 TopK reuse baked into graph
        bool ingraph_step0 = false; // Wave-82 P07a: Step-0 MTP completion captured in verify_whole tail
        bool ingraph_step0_use_sl = false;
        bool ingraph_step0_dice_16k = false;
        bool ingraph_step0_dice_dh16_fix = false;
        bool ingraph_step0_mask_reserved = false;
        int32_t ingraph_step0_banned_tok = -1;
        int32_t ingraph_step0_banned_tok2 = -1;
        uint64_t last_use = 0;
        aql_wire::Slot<AqlSession> aql;
    };
    static constexpr int M1_WHOLE_GRAPH_CACHE_SLOTS = 16;

    struct MtpDraftGraphEntry {
        cudaGraphExec_t exec = nullptr;
        int g_idx = -1;
        int regime = -1;
        bool use_sl = false;
        bool dsa_str = false;
        bool dice_16k = false;
        bool dice_dh16_fix = false;
        int dice_pos_off = -1;
        int tap_depth = -1;
        bool mask_reserved = false;
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        bool dh16_nowait = false;
        uint64_t last_use = 0;
        aql_wire::Slot<AqlSession> aql;
    };
    static constexpr int MTP_DRAFT_GRAPH_CACHE_SLOTS = 8;

    struct MtpChainGraphEntry {
        cudaGraphExec_t exec = nullptr;
        int is_cont = -1;
        int len = 0;
        int regime = -1;
        bool use_sl = false;
        bool dsa_str = false;
        bool dice_16k = false;
        bool dice_dh16_fix = false;
        int dice_base_d = -1;
        int tap_base_d = -1;
        bool mask_reserved = false;
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        bool dh16_nowait = false;
        uint64_t last_use = 0;
        aql_wire::Slot<AqlSession> aql;
    };
    static constexpr int MTP_CHAIN_GRAPH_CACHE_SLOTS = 16;

    struct TurboV3GraphEntry {
        cudaGraphExec_t exec = nullptr;
        int base_d = -1;
        int len = 0;
        int k_steps = 0;
        int regime = -1;
        int lora_variant = 0; // current_lora_graph_variant()
        bool use_sl = false;
        bool bellman = false;
        float spec_min = 0.0f;
        float spec_chain1 = 0.0f;
        float spec_chain2 = 0.0f;
        bool spec_always_d0 = false;
        float gate_a = 0.0f;
        float gate_b0 = 0.0f;
        bool dsa_str = false;
        bool dice_16k = false;
        bool dice_dh16_fix = false;
        bool mask_reserved = false;
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        bool dh16_nowait = false;
        uint64_t last_use = 0;
        aql_wire::Slot<AqlSession> aql;
    };
    static constexpr int TURBO_V3_GRAPH_CACHE_SLOTS = 16;

    struct VerifyGraphEntry {
        float v4_macro_tau = -1.0f;
        bool macro_tau_positive = false;
        cudaGraphExec_t exec = nullptr;
        int regime = -1;
        int32_t banned_tok = -2;
        int32_t banned_tok2 = -2;
        bool dev_emb = false;
        int lora_variant = 0; // 0=none/inactive fused path, 1+adapter_idx=active LoRA path
        bool skip_argmax = false; // true when sampled verify reads d_logits_ directly via GPU sampler
        // Sampler params baked into the graph when the sampler is captured (v_mtp_mode 4 or 5); else all 0.
        float sample_temp = 0.0f;
        int   sample_top_k = 0;
        float sample_top_p = 0.0f;
        float sample_min_p = 0.0f;
        bool ingraph_nowait = false;
        bool dynamic_pos_topk = false;
        int dynamic_k_min = 256;
        bool stride_is_refresh = false;
        int stride_r_base = -2; // -2=non-stride, -1=pure_stride refresh, >=0=pure_stride reuse r_base
        bool v4_active = true;
        int v4_k_micro = 1;
        float v4_gate_tau = -1.0f;
        int dual_zone_hot_rows = 0; // Wave-78 Track 3B: hot_prefix_end baked into graph (0 = single-zone PCIe)
        bool sid64_active = false;  // Wave-78 Track 3B: GpuSid64 + AnchorDelta-Sub15 captured in graph
        bool macro_r2_topk_reuse = false; // Wave-96: V4 3x2 Macro Pass-2 TopK reuse baked into graph
        bool ingraph_step0 = false; // Wave-82 P07a: Step-0 MTP completion captured in verify_whole tail
        bool ingraph_step0_use_sl = false;
        bool ingraph_step0_dice_16k = false;
        bool ingraph_step0_dice_dh16_fix = false;
        bool ingraph_step0_dice_next_seed = false;
        bool ingraph_step0_mask_reserved = false;
        bool ingraph_step0_nowait_dh16 = false;
        int32_t ingraph_step0_banned_tok = -1;
        int32_t ingraph_step0_banned_tok2 = -1;
        uint64_t last_use = 0;
        aql_wire::Slot<AqlSession> aql;
    };
    static constexpr int VERIFY_GRAPH_CACHE_SLOTS = 16;

    struct alignas(256) BatchDecodePacket {
        int32_t  token_ids[MAX_BATCH_SPEC_M];
        int32_t  gdp_slots[MAX_BATCH_SPEC_M];
        int32_t  write_pos[MAX_BATCH_SPEC_M];      // S_base + slot * S_cap + suffix_len[b] + k
        int32_t  row_lens[MAX_BATCH_SPEC_M];       // P + suffix_len[b] + k + 1
        int32_t  prefix_lens[MAX_BATCH_SPEC_M];    // P (shared prompt len)
        int32_t  slot_phys_base[MAX_BATCH_SPEC_M]; // S_base + slot * S_cap
        int32_t  suffix_lens[MAX_BATCH_SPEC_M];    // suffix_len[b] + k + 1
        int32_t  row_last_pos[MAX_BATCH_SPEC_M];   // row_lens[b] - 1 (inclusive last index for *_dpos scorers)
        int32_t  draft_delta_idx[MAX_BATCH_SPEC_M]; // -1 for row_k==0 (in-place commit), >=0 delta slot
        int32_t  mtp_write_pos[MAX_BATCH_SPEC_M];  // per-row MTP KV/idx suffix write pos
        int32_t  row_k_idx[MAX_BATCH_SPEC_M];      // 0..draft_k[b] within slot
        int32_t  slot_ids[MAX_BATCH_SLOTS];        // active GDP slot ids for delta commit
        int32_t  slot_draft_base[MAX_BATCH_SLOTS]; // starting delta index per slot (-1 if dk==0)
        int32_t  slot_accept_counts[MAX_BATCH_SLOTS]; // accepted draft counts [0..K]
        int32_t  row_off[MAX_BATCH_SLOTS];         // starting flat row index per slot
        int32_t  slot_dk[MAX_BATCH_SLOTS];         // draft count per slot (verify)
        int32_t  verify_draft_ids[MAX_BATCH_SPEC_M]; // draft checked by each row, -1 on a slot's last row
        int32_t  shared_prefix_pos;                // P - 1 (cohort mode); -1 in slab mode
        int32_t  scan_len;                         // explicit shared-prefix scan length (0 in slab mode; H1)
        uint8_t  slab_mode;                        // 1 = disjoint per-slot slabs (no suffix-append)
        uint64_t row_seeds[MAX_BATCH_SPEC_M];
        uint8_t  lora_phase[MAX_BATCH_SPEC_M];     // per-row LoRA phase (0=Prompt, 1=Think, 2=Answer)
        float    decensor_mode_s[MAX_BATCH_SPEC_M]; // per-row effective decensor mode strength (W83-T1)
        // Host-resolved row descriptors use the existing 128 B of packet tail padding.
        const RuntimeLoRASlotDesc* row_tables[MAX_BATCH_SPEC_M];
    };
    static_assert(sizeof(BatchDecodePacket) == 1280u,
                  "BatchDecodePacket must stay 1280 B (fits NefonAqlBridgePage::batch_pkt_h2d[1536])");

    struct BatchGraphEntry {
        cudaGraphExec_t exec = nullptr;
        hf::nemochonk::w123::B4SpillGraphKeyExt w123{}; // Wave-123 F: tier/stride/bucket/slots/adapter/depth/gen (never alias hot & spilled)
        int regime = -1;
        int prefix_k = 0;
        int max_suf_append = 0;
        int lora_variant = 0;
        bool lora_active = false;
        bool has_decensor = false;
        bool wide_res_fp24 = false;
        int v4_k_micro = 0;
        bool mask_reserved = true;
        bool fused_argmax = false;
        bool slab_mode = false;
        bool exact_suffix_merge = false;
        uint64_t slot_perm_key = 0;
        int32_t banned_tok = -2;
        int32_t banned_tok2 = -2;
        uint64_t last_use = 0;
        aql_wire::Slot<AqlSession> aql;
        // Wave-145-A (W143-E zero-exec): `exec == nullptr` is no longer the miss sentinel. A slot is live when it
        // owns a hipGraphExec_t OR a built AQL session (zero-exec skips the instantiate, so exec stays null).
        bool is_live() const noexcept { return exec != nullptr || aql.want_replay(); }
        bool is_zero_exec() const noexcept { return exec == nullptr && aql.want_replay(); }
    };
    static constexpr int BATCH_GRAPH_CACHE_SLOTS = w124::decode_slots;
    static constexpr int BATCH_MTP_GRAPH_CACHE_SLOTS = w124::mtp_slots;
    static constexpr int BATCH_VERIFY_GRAPH_CACHE_MAX_SLOTS = hf::nemochonk::w126a::kAdaptiveK3GraphSlots;

    // Post-arena sidecar control block for graph-captured DICE inside Batch-MTP draft
    // (kept separate from BatchMtpDraftCtrl in nemochonk_kernels.cuh).
    struct alignas(64) BatchMtpDiceCtrl {
        uint64_t dice_seeds[MAX_BATCH_SLOTS];
        float    dice_inv_temps[MAX_BATCH_SLOTS];
        float    dice_min_p_logs[MAX_BATCH_SLOTS];
        int32_t  dice_pos_offsets[8][MAX_BATCH_SLOTS];
    };

    // Everything a captured batched draft chain bakes in; positions, tokens and want_k live in BatchMtpDraftCtrl.
    struct BatchMtpDraftGraphKey {
        int eff_k = 0;
        int dsa_regime = -1;
        int prefix_k = 0;
        int max_suf_append = 0;
        int head_mode = -1; // 0 full head, 1 M654 full, 2 M654 Tier-6, 3 16K draft head
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        bool mask_reserved = false;
        bool spec_always_d0 = false;
        bool dice_16k = false;
        bool dice_dh16_fix = false;
        bool slab_mode = false;
        bool exact_suffix_merge = false;
        uint64_t slot_perm_key = 0; // Wave-86 T3: disjoint per-slot ptr/hist11 isolation
        bool v4_loop_enabled = false;
        bool nowait_dh16 = false;
        bool sparse_batched = false; // Wave-126A: isolate NEFON_B4_MTP_SPARSE_BATCHED=1 captured graphs
        float spec_min = 0.0f;
        float spec_chain1 = 0.0f;
        float spec_chain2 = 0.0f;
        float conf_stop_tau = 0.0f; // W136-B Lever 2 (default OFF): graph bakes conf-stop tau
        int kv_base = 0; // W46-B4WIN: rows re-based out of the MTP cache base (baked into every captured pointer)
        bool operator==(const BatchMtpDraftGraphKey&) const = default;
    };
    struct BatchMtpDraftGraphEntry {
        cudaGraphExec_t exec = nullptr;
        BatchMtpDraftGraphKey key{};
        uint64_t last_use = 0;
    };

    struct BatchVerifySampleKey {
        float temperature = 0.0f;
        float top_p = 0.0f;
        float min_p = 0.0f;
        int top_k = 0;
        bool operator==(const BatchVerifySampleKey&) const = default;
    };
    // Per-slot draft counts are read from the packet, so greedy and uniform-sampled graphs depend on M only.
    // slot_dk_packed is non-zero only when slots sample with different parameters (one launch per slot).
    struct BatchVerifyGraphKey {
        bool prefix_only = false;
        int M = 0;
        int sample_mode = 0; // 0 greedy, 1 one sampler launch per slot, 2 one packed sampler launch, 3 packet-driven per-row sampler
        uint32_t slot_dk_packed = 0;
        int dsa_regime = -1;
        int prefix_k = 0;
        int max_suf_append = 0;
        int lora_variant = 0;
        bool lora_active = false;
        bool all_mtp_fit = false;
        bool do_lp = false;
        bool mask_reserved = false;
        bool slab_mode = false;
        bool exact_suffix_merge = false;
        uint64_t slot_perm_key = 0;
        int eff_lp_k = 0;
        int32_t banned_tok = -1;
        int32_t banned_tok2 = -1;
        bool pkt_row_bans = false;
        bool has_decensor = false;
        bool wide_res_fp24 = false;
        int v4_k_micro = 0;
        bool dice_active = false;
        bool cg_ass_active = false;
        bool nowait_in_graph = false;
        bool nowait_per_row = false;
        BatchVerifySampleKey sample[MAX_BATCH_SLOTS] = {};
        hf::nemochonk::w123::B4SpillGraphKeyExt w123{}; // Wave-123 F: tier/stride/bucket/slots/adapter/depth/gen (never alias hot & spilled)
        // Mixed verify only. Packet mode keys the compact launch width, legacy keys baked counts.
        uint32_t b4_hard_mask = 0;
        // Wave-126A: baked router root_row_mask (non-zero ONLY when NEFON_MOE_TOPK_TAU_DRAFT < 0.9999f).
        uint32_t router_root_row_mask = 0;
        bool operator==(const BatchVerifyGraphKey&) const = default;
    };
    struct BatchVerifyGraphEntry {
        cudaGraphExec_t exec = nullptr;
        BatchVerifyGraphKey key{};
        uint64_t last_use = 0;
        uint64_t stash_gathers = 0, stash_reuses = 0, stash_bytes = 0;
        // Wave-153-A Pillar 1: AQL-2 Zero-Exec slot mirroring BatchGraphEntry.
        aql_wire::Slot<AqlSession> aql;
        [[nodiscard]] bool is_live() const noexcept { return aql.want_replay() || exec != nullptr; }
        [[nodiscard]] bool is_zero_exec() const noexcept { return aql.want_replay() && exec == nullptr; }
    };

    struct EngineStreamIndexState {
        bool   enabled          = true;
        size_t scores_buf_bytes = 0;
    };

    struct EngineBlock3State {
        bool     exact_union_enabled      = true;  // NEFON_DSA_EXACT_UNION_VERIFY (default 1)
        bool     dsa_all_sparse_ctx       = false; // mixed-row guard (past_len >= cfg_.dsa_topk)
        bool     mtp_trunk_seeded_enabled = false; // NEFON_MTP_TRUNK_SEEDED_UNION (default 0)
        int32_t* d_mtp_seed_idx           = nullptr;
        int32_t* d_mtp_seed_cnt           = nullptr;
        int      mtp_seed_cap             = 0;
    };

    struct PrefillChunkGraphEntry {
        cudaGraphExec_t exec = nullptr;
        int start_block = -1;
        int end_block = -1;        // exclusive
        int batch_m = 0;           // M (forward_chunk) or M_wide (forward_prefill_superbatch)
        bool is_superbatch = false;
        int gdp_ring_slot = -1;    // covers host-side slot offset (e.g. gdp_wy_wmma_c16_)
        int active_lora_idx = 0;   // active_runtime_lora_idx_
        int lora_variant = 0;      // current_lora_graph_variant()
        bool lora_batch_active = false;
        bool has_lora_think_ptr = false;
        uint32_t mb_lora_mask = 0; // per-microbatch active bitmask in superbatch mode
        uint64_t v4_class_hi = 0;  // W56B: V4 adapter/mode isolation
        uint64_t v4_class_lo = 0;
        bool pageable_8m_active = false; // Wave-80 P2-D: isolate hot vs spilled GDP prefill graphs
        uint64_t last_use = 0;
    };
    static constexpr int PREFILL_CHUNK_GRAPH_CACHE_SLOTS = 48;

    // Wave-55B: equality is structural. No truncated hashes or packed shape fields.
    struct SbFfnGraphKey {
        int block, wide, chunk, lora_idx, lora_variant, cublas_mode;
        bool decensor, dec_valid, think, fp24, hoist, half, full;
        bool k3, direct_i8, w1_i8, w2_i8, w2_i8_215_unified, atomic_y, shexp_par, hot_tier;
        bool moe_atomic_y, mr_i8, compact, w94_opt;
        bool w100_walls;
        int pwss_k;
        uint64_t dec_hi, dec_lo;
        std::array<const void*, 10> bindings;
        bool operator==(const SbFfnGraphKey&) const = default;
    };
    struct SbFfnGraphEntry {
        SbFfnGraphKey key{};
        cudaGraphExec_t exec = nullptr;
        bool fuse_out = false, fuse_chunk1 = false;
    };
    std::array<SbFfnGraphEntry, 8> sb_ffn_graphs_{};
    bool sb_ffn_graph_enabled_ = false;
    bool sb_shexp_parallel_ = false;
    uint64_t sb_shexp_overlaps_ = 0, sb_ffn_captures_ = 0, sb_ffn_launches_ = 0;
    void destroy_sb_ffn_graphs() noexcept;
    enum class SbPhase : uint8_t { All, Mixer, Ffn };
    bool run_sb_ffn_graphed(int b, int wide, int chunk,
        const float* r1, const float* nw1, float* out1,
        const float* r2, const float* nw2, float* out2);

    void init_impl(const std::string& model_dir, const NemoChonkInitOptions& opt, bool allow_mslot);
    MatrixWeight upload_matrix(const std::string& name, int rows, int cols, bool quantize_fp8);
    MatrixWeight upload_matrix_auto(const std::string& prefix_no_suffix, int rows, int cols, bool try_fp8);
    MatrixWeight upload_packed_bf16_3(
        const std::string& n0, int r0,
        const std::string& n1, int r1,
        const std::string& n2, int r2,
        int cols,
        bool quantize_fp8 = false);
    float* upload_f32(const std::string& name, size_t expected_elems);
    float* upload_packed_f32_3(
        const std::string& n0, size_t e0,
        const std::string& n1, size_t e1,
        const std::string& n2, size_t e2);

    void lookup_embeddings_to_device(
        const int64_t* tokens, int M, float* d_dst_dim, int64_t slice_logical_pos = -1);
    void scatter_mm_overrides_for_slice(float* d_dst, int64_t slice_logical_pos, int cm);
    void init_opticpak_if_enabled();
    void eval_prefill_impl(
        const int64_t* tokens,
        int n_tokens,
        int start_pos,
        const omni::EmbedOverrideTable* mm_overrides,
        bool force_v4_k1_on_mm_prefill,
        const std::function<bool()>& cancel_check,
        bool cancel_at_chunk_boundary_only);
    void stage_prefill_token_ids(const int64_t* tokens, int count);
    void wait_clear_kv_prefetch();
    // Drops the cross-layer KV prefetch bookkeeping. The caller has already ordered stream_ after the copy.
    void clear_kv_prefetch_state() noexcept;
    // Bytes of d_scratch_bf16_, counted from its base, that the MoE pool writes for a prefill of M tokens.
    // SIZE_MAX when the active MoE path is not bounded by the grouped-prefill layout.
    size_t moe_prefill_scratch_high_water(const BlockWeights& bw, int M) const;
    // Lowest offset in d_scratch_bf16_ that stays untouched by blocks [first_block, next DSA block).
    size_t kv_prefetch_scratch_floor(int first_block, int M_moe) const;
    bool stage_kv_prefix(int qo, int past, int rows, size_t floor);
    // w1 LoRA + clamped ReLU2 + w2 input rotation in one kernel, then the w2 GEMM on the FP16 result.
    // Expects the w1 base output in inter. Returns false, with nothing launched, if it does not apply.
    bool try_lora_relu2_wht_w2(
        int slot_w1, int slot_w2, const MatrixWeight& w2,
        const float* x, float* inter, float* y, int M, int in_dim, int ff_dim,
        size_t scratch_avail_bytes, bool lora_tmp_in_scratch) const;
    void populate_mtp_kv_batch(const int64_t* tokens, const float* d_h_prev, int count, int start_kv_pos);
    void mtp_advance_cursor(int delta) noexcept;
    int mtp_prefill_sink_end() const noexcept {
        if (lend_mtp_active()) return 0;
        if (mtp_window_tokens_ > 0 || batch_slab_mode_ || in_guest_mode_) return 0;
        if (mtp_kv_is_ring() && dig_mtp_active() && mtp_dig_sink_ > 0 && mtp_dig_sink_ < mtp_dig_window_) {
            return mtp_dig_sink_;
        }
        return 0;
    }
    int mtp_prefill_skip_before(int end) const noexcept {
        if (end < 0) return 0;
        if (tkm_mtp_active()) return 0;
        if (lend_mtp_active()) {
            return lend_mtp::lend_prefill_skip_before(end, lend_mtp_near_window_);
        }
        if (mtp_window_tokens_ > 0) {
            return std::max(0, end - 1 - mtp_window_tokens_);
        }
        if (mtp_kv_is_ring() && dig_mtp_active() && !batch_slab_mode_ && !in_guest_mode_ && mtp_dig_window_ > 0) {
            int sink_end = 0;
            int tail_start = 0;
            if (w78_t3a::dig_mtp_prefill_skip_window(end, mtp_dig_window_, mtp_dig_sink_, sink_end, tail_start)) {
                return tail_start;
            }
        }
        return 0;
    }
    void mtp_populate_prefill_slice(
        const int64_t* tokens, const float* d_h_prev, int count, int window_start, bool apply_window);
    void refresh_draft_shortlist();
    void sync_decensor_think_mode_from_history();
    void restore_committed_verify_phase(int n_acc, const int64_t* toks);
    void stage_runtime_lora_think_flags(
        const int64_t* tokens, int M, bool save_spec_hist, int64_t peek_next_tok = -1,
        bool is_prefill = false);
    void sync_gdp_ring_slot_to_device();
    void commit_gdp_wy_shadow_verify(int old_slot, int M, int accept_count);
    void commit_gdp_deltalog_verify(int M, int n_acc);
    void commit_gdp_deltalog_tree_verify(const dh16_tree2::GdpTreePath& tree_path);
    void release_dh16_tree2() noexcept;
    void dispatch_lm_head_m654(const float* x_f32, float* d_logits_out, int M) const;
    bool can_use_m654_fused_argmax(int M) const noexcept;
    void dispatch_lm_head_m654_argmax(
        const float* x_f32, int M, int32_t* d_argmax_out,
        int32_t banned_tok, int32_t banned_tok2) const;
    // M=1 draft head on the Tier-6 rows only; writes d_mtp_draft_logits_ (all other rows stay -inf).
    void dispatch_lm_head_m654_draft_top6(const float* x_f32, const int32_t* d_early_stop = nullptr) const;
    void dispatch_router_gate(const BlockWeights& bw, const float* x_in, float* y_out, int M,
                              __nv_bfloat16* scratch, const int32_t* d_early_stop = nullptr,
                              int nt_override = -1) const;
    void release_m654_slabs() noexcept;
    // Finds, validates and uploads the tiered lm_head next to (not inside) arena_. Returns false, with nothing
    // left allocated, if it is missing or unusable. out_hash identifies the head for the .mslot fingerprint.
    bool try_load_m654_head(const std::string& model_dir, uint64_t& out_hash);
    void release_mtp_diagsplit() noexcept;
    bool try_load_mtp_diagsplit(const std::string& model_dir);
    void maybe_launch_mtp_diagsplit_add(
        const float* d_cat_in, float* d_y, int M, const int32_t* d_early_stop = nullptr) const;
    void release_draft_head_16k() noexcept;
    bool apply_k1s_int8_stage2_if_active(
        int slot,
        const float* d_acc_base_in,
        const uint16_t* d_svh_f16,
        const int32_t* d_s_q8,
        const float* d_s_scales,
        float* d_y_out,
        uint32_t M) const;
    void refresh_page_balsa64_tail_pages(int start_tok, int count);
    void invalidate_sid_block_summaries() noexcept;
    static constexpr uint8_t lora_phase_gate_bitmask(LoRAPhaseGate gate) noexcept {
        switch (gate) {
            case LoRAPhaseGate::ThinkOnly:  return 1u << 1;
            case LoRAPhaseGate::AnswerOnly: return 1u << 2;
            case LoRAPhaseGate::All:
            default:                        return 0x7u;
        }
    }
    inline bool slot0_slot_active(int slot) const noexcept {
        if (in_v4_micro_m2_ || !has_slot0_ || slot0_alpha_ <= 0.0f || slot < 0) return false;
        if (static_cast<size_t>(slot) >= host_slot0_table_.size()) return false;
        const auto& desc = host_slot0_table_[static_cast<size_t>(slot)];
        return desc.rank > 0 && desc.scale != 0.0f;
    }
    inline bool slot1_slot_active(int slot) const noexcept {
        if (in_v4_micro_m2_ || !has_slot1_ || slot < 0) return false;
        if (static_cast<size_t>(slot) >= host_slot1_table_.size()) return false;
        const auto& desc = host_slot1_table_[static_cast<size_t>(slot)];
        return desc.rank > 0 && desc.scale != 0.0f;
    }
    inline bool slot2_slot_active(int slot) const noexcept {
        if (in_v4_micro_m2_ || !has_runtime_lora_ || !lora_batch_active_ || slot < 0) return false;
        if (per_row_active_) return size_t(slot) < row_targets_.size() && row_targets_[slot];
        if (active_runtime_lora_idx_ <= 0 ||
            static_cast<size_t>(active_runtime_lora_idx_) >= host_lora_slot_tables_.size()) {
            return false;
        }
        const auto& tbl = host_lora_slot_tables_[static_cast<size_t>(active_runtime_lora_idx_)];
        if (static_cast<size_t>(slot) >= tbl.size()) return false;
        const auto& desc = tbl[static_cast<size_t>(slot)];
        return desc.rank > 0 && desc.scale != 0.0f;
    }
    inline bool runtime_lora_effective_active() const noexcept {
        if (per_row_active_ && !in_v4_micro_m2_) return true;
        return RuntimeLoRAState{
            has_runtime_lora_, active_runtime_lora_idx_, has_slot0_ && slot0_alpha_ > 0.0f, has_slot1_}
            .is_effective_for_batch(lora_batch_active_, in_v4_micro_m2_);
    }
    inline int current_lora_graph_variant() const noexcept {
        const int s0 = (has_slot0_ && slot0_alpha_ > 0.0f) ? 1 : 0;
        const int s1 = has_slot1_ ? 2 : 0;
        // Task variants start at 8. Reserve bit 2 alone for the resident target union.
        const int s2 = per_row_active_ ? 4 : (has_runtime_lora_ && lora_batch_active_ && active_runtime_lora_idx_ > 0)
            ? ((1 + active_runtime_lora_idx_) << 2)
            : 0;
        const int v4 = v4_loop_enabled_
            ? (((v4_k_micro_ & 0x7) << 16) |
               ((static_cast<int>(v4_m2_ffn_mode_) & 0x7) << 19) |
               ((wide_res_fp24_ ? 1 : 0) << 22) |
               ((v4_micro_skip_tau_ > 0.0f ? 1 : 0) << 23) |
               ((static_cast<int>(v4_prefill_m2_ffn_mode_) & 0x7) << 24))
            : 0;
        return s0 | s1 | s2 | v4;
    }
    inline bool runtime_lora_slot_active(int slot) const noexcept {
        return slot0_slot_active(slot) || slot1_slot_active(slot) || slot2_slot_active(slot);
    }
    inline void apply_runtime_lora_if_targeted(
        int slot, const float* x, float* y, int M, int in_dim, int out_dim, int y_stride = 0) const
    {
        const bool s0 = slot0_slot_active(slot);
        const bool s1 = slot1_slot_active(slot);
        const bool s2 = slot2_slot_active(slot);
        if (!s0 && !s1 && !s2) {
            return;
        }
        const bool any_i8 = (s0 && slot0_i8_active_) || (s1 && slot1_i8_active_);
        if (s2 && per_row_active_ && !any_i8) {
            launch_nemochonk_row_lora(s0 ? d_slot0_slots_ : nullptr, s1 ? d_slot1_slots_ : nullptr,
                d_batch_pkt_->row_tables, slot, x, y, M, in_dim, out_dim, d_lora_tmp_, runtime_lora_max_rank_,
                stream_, y_stride, active_lora_row_think_flags_);
            return;
        }
        // Block-1B fast path: single-launch fused A+B (304 -> 152 for 1 slot, 912 -> 152 for 3 slots).
        if (!any_i8 &&
            lora_single_pass_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            M >= 1 && M <= kLoraSinglePassMaxM &&
            runtime_lora_max_rank_ > 0 &&
            runtime_lora_max_rank_ <= kLoraSinglePassMaxRank &&
            (!s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            launch_nemochonk_lora_singlepass_add_3slot(
                s0 ? d_slot0_slots_ : nullptr,
                s1 ? d_slot1_slots_ : nullptr,
                s2 ? d_slot2_active_table_ptr_ : nullptr,
                slot, x, y, M, in_dim, out_dim,
                d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        if (!any_i8 &&
            (int(s0) + int(s1) + int(s2)) >= 1 &&
            lora_fused_multislot_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            (!s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            launch_nemochonk_runtime_lora_add_3slot(
                s0 ? d_slot0_slots_ : nullptr,
                s1 ? d_slot1_slots_ : nullptr,
                s2 ? d_slot2_active_table_ptr_ : nullptr,
                slot, x, y, M, in_dim, out_dim,
                d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        if (s0) {
            if (slot0_i8_active_) {
                launch_nemochonk_runtime_lora_i8_add(
                    d_slot0_i8_slots_, slot, x, y, M, in_dim, out_dim,
                    d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                    active_lora_row_think_flags_);
            } else {
                launch_nemochonk_runtime_lora_add(
                    d_slot0_slots_, slot, x, y, M, in_dim, out_dim,
                    d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                    active_lora_row_think_flags_);
            }
        }
        if (s1) {
            if (slot1_i8_active_) {
                launch_nemochonk_runtime_lora_i8_add(
                    d_slot1_i8_slots_, slot, x, y, M, in_dim, out_dim,
                    d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                    active_lora_row_think_flags_);
            } else {
                launch_nemochonk_runtime_lora_add(
                    d_slot1_slots_, slot, x, y, M, in_dim, out_dim,
                    d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                    active_lora_row_think_flags_);
            }
        }
        if (s2) {
            if (per_row_active_) {
                launch_nemochonk_row_lora(nullptr, nullptr, d_batch_pkt_->row_tables, slot, x, y,
                    M, in_dim, out_dim, d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride, active_lora_row_think_flags_);
                return;
            }
            if (d_slot2_active_table_ptr_ != nullptr) {
                launch_nemochonk_runtime_lora_add_indirect(
                    d_slot2_active_table_ptr_, slot, x, y, M, in_dim, out_dim,
                    d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                    active_lora_row_think_flags_);
            } else {
                launch_nemochonk_runtime_lora_add(
                    d_active_lora_slots_, slot, x, y, M, in_dim, out_dim,
                    d_lora_tmp_, runtime_lora_max_rank_, stream_, y_stride,
                    active_lora_row_think_flags_);
            }
        }
    }
    inline void apply_runtime_lora_if_targeted_stream(
        int slot, const float* x, float* y, int M, int in_dim, int out_dim,
        cudaStream_t target_stream, float* override_tmp, int y_stride = 0) const
    {
        if (target_stream == nullptr && override_tmp == nullptr) {
            apply_runtime_lora_if_targeted(slot, x, y, M, in_dim, out_dim, y_stride);
            return;
        }
        cudaStream_t s = (target_stream != nullptr) ? target_stream : stream_;
        float* tmp = (override_tmp != nullptr) ? override_tmp : d_lora_tmp_;
        const bool s0 = slot0_slot_active(slot);
        const bool s1 = slot1_slot_active(slot);
        const bool s2 = slot2_slot_active(slot);
        if (!s0 && !s1 && !s2) {
            return;
        }
        const bool any_i8 = (s0 && slot0_i8_active_) || (s1 && slot1_i8_active_);
        if (s2 && per_row_active_ && !any_i8) {
            launch_nemochonk_row_lora(s0 ? d_slot0_slots_ : nullptr, s1 ? d_slot1_slots_ : nullptr,
                d_batch_pkt_->row_tables, slot, x, y, M, in_dim, out_dim, tmp, runtime_lora_max_rank_,
                s, y_stride, active_lora_row_think_flags_);
            return;
        }
        if (!any_i8 &&
            lora_single_pass_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            M >= 1 && M <= kLoraSinglePassMaxM &&
            runtime_lora_max_rank_ > 0 &&
            runtime_lora_max_rank_ <= kLoraSinglePassMaxRank &&
            (!s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            launch_nemochonk_lora_singlepass_add_3slot(
                s0 ? d_slot0_slots_ : nullptr,
                s1 ? d_slot1_slots_ : nullptr,
                s2 ? d_slot2_active_table_ptr_ : nullptr,
                slot, x, y, M, in_dim, out_dim,
                tmp, runtime_lora_max_rank_, s, y_stride,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        if (!any_i8 &&
            (int(s0) + int(s1) + int(s2)) >= 1 &&
            lora_fused_multislot_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            (!s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            launch_nemochonk_runtime_lora_add_3slot(
                s0 ? d_slot0_slots_ : nullptr,
                s1 ? d_slot1_slots_ : nullptr,
                s2 ? d_slot2_active_table_ptr_ : nullptr,
                slot, x, y, M, in_dim, out_dim,
                tmp, runtime_lora_max_rank_, s, y_stride,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        if (s0) {
            if (slot0_i8_active_) {
                launch_nemochonk_runtime_lora_i8_add(
                    d_slot0_i8_slots_, slot, x, y, M, in_dim, out_dim,
                    tmp, runtime_lora_max_rank_, s, y_stride,
                    active_lora_row_think_flags_);
            } else {
                launch_nemochonk_runtime_lora_add(
                    d_slot0_slots_, slot, x, y, M, in_dim, out_dim,
                    tmp, runtime_lora_max_rank_, s, y_stride,
                    active_lora_row_think_flags_);
            }
        }
        if (s1) {
            if (slot1_i8_active_) {
                launch_nemochonk_runtime_lora_i8_add(
                    d_slot1_i8_slots_, slot, x, y, M, in_dim, out_dim,
                    tmp, runtime_lora_max_rank_, s, y_stride,
                    active_lora_row_think_flags_);
            } else {
                launch_nemochonk_runtime_lora_add(
                    d_slot1_slots_, slot, x, y, M, in_dim, out_dim,
                    tmp, runtime_lora_max_rank_, s, y_stride,
                    active_lora_row_think_flags_);
            }
        }
        if (s2) {
            if (per_row_active_) {
                launch_nemochonk_row_lora(nullptr, nullptr, d_batch_pkt_->row_tables, slot, x, y,
                    M, in_dim, out_dim, tmp, runtime_lora_max_rank_, s, y_stride, active_lora_row_think_flags_);
                return;
            }
            if (d_slot2_active_table_ptr_ != nullptr) {
                launch_nemochonk_runtime_lora_add_indirect(
                    d_slot2_active_table_ptr_, slot, x, y, M, in_dim, out_dim,
                    tmp, runtime_lora_max_rank_, s, y_stride,
                    active_lora_row_think_flags_);
            } else {
                launch_nemochonk_runtime_lora_add(
                    d_active_lora_slots_, slot, x, y, M, in_dim, out_dim,
                    tmp, runtime_lora_max_rank_, s, y_stride,
                    active_lora_row_think_flags_);
            }
        }
    }
    inline void apply_runtime_lora_clamped_relu2_if_targeted(
        int slot, const float* x, float* y, int M, int in_dim, int out_dim,
        float clamp_scale, cudaStream_t target_stream = nullptr, float* override_tmp = nullptr) const
    {
        cudaStream_t s = (target_stream != nullptr) ? target_stream : stream_;
        float* tmp = (override_tmp != nullptr) ? override_tmp : d_lora_tmp_;
        const bool s0 = slot0_slot_active(slot);
        const bool s1 = slot1_slot_active(slot);
        const bool s2 = slot2_slot_active(slot);
        const bool any_i8 = (s0 && slot0_i8_active_) || (s1 && slot1_i8_active_);
        if (!(s2 && per_row_active_) && !any_i8 && (s0 || s1 || s2) &&
            lora_fused_clamped_relu2_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            (!s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                s0 ? d_slot0_slots_ : nullptr,
                s1 ? d_slot1_slots_ : nullptr,
                s2 ? d_slot2_active_table_ptr_ : nullptr,
                slot, x, y, M, in_dim, out_dim, clamp_scale,
                tmp, runtime_lora_max_rank_, s, /*y_stride=*/0,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        apply_runtime_lora_if_targeted_stream(slot, x, y, M, in_dim, out_dim, s, tmp, 0);
        launch_clamped_relu2_inplace(y, size_t(M) * size_t(out_dim), clamp_scale, s);
    }
    inline void apply_runtime_lora_qkv_if_targeted(
        int slot_q, float* y_q, int out_q, int stride_q,
        int slot_k, float* y_k, int out_k, int stride_k,
        int slot_v, float* y_v, int out_v, int stride_v,
        const float* x, int M, int in_dim) const
    {
        const bool q_s0 = slot0_slot_active(slot_q);
        const bool q_s1 = slot1_slot_active(slot_q);
        const bool q_s2 = slot2_slot_active(slot_q);
        const bool k_s0 = slot0_slot_active(slot_k);
        const bool k_s1 = slot1_slot_active(slot_k);
        const bool k_s2 = slot2_slot_active(slot_k);
        const bool v_s0 = slot0_slot_active(slot_v);
        const bool v_s1 = slot1_slot_active(slot_v);
        const bool v_s2 = slot2_slot_active(slot_v);
        const bool q_act = q_s0 || q_s1 || q_s2;
        const bool k_act = k_s0 || k_s1 || k_s2;
        const bool v_act = v_s0 || v_s1 || v_s2;
        const int active_targets = int(q_act) + int(k_act) + int(v_act);
        if (active_targets == 0) {
            return;
        }
        const bool any_s0 = q_s0 || k_s0 || v_s0;
        const bool any_s1 = q_s1 || k_s1 || v_s1;
        const bool any_s2 = q_s2 || k_s2 || v_s2;
        const bool any_i8 = (any_s0 && slot0_i8_active_) || (any_s1 && slot1_i8_active_);
        // Block-1B horizontal shared-x {wq, wk, wv} fusion (152 -> 136 nodes across 8 DSA groups).
        if (!(any_s2 && per_row_active_) && !any_i8 &&
            active_targets >= 2 &&
            lora_single_pass_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            M >= 1 && M <= kLoraSinglePassMaxM &&
            runtime_lora_max_rank_ > 0 &&
            runtime_lora_max_rank_ <= kLoraSinglePassMaxRank &&
            (!any_s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            launch_nemochonk_lora_singlepass_qkv_3slot(
                any_s0 ? d_slot0_slots_ : nullptr,
                any_s1 ? d_slot1_slots_ : nullptr,
                any_s2 ? d_slot2_active_table_ptr_ : nullptr,
                q_act ? slot_q : -1, y_q, out_q, stride_q,
                k_act ? slot_k : -1, y_k, out_k, stride_k,
                v_act ? slot_v : -1, y_v, out_v, stride_v,
                x, M, in_dim,
                d_lora_tmp_, runtime_lora_max_rank_, stream_,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        // Block-1C (W3A-1): 2-stage horizontal {wq, wk, wv} + vertical 3-slot fusion (default 1).
        if (!(any_s2 && per_row_active_) && !any_i8 &&
            active_targets >= 2 &&
            lora_qkv_2stage_enabled() &&
            lora_coalesced_mtiled_enabled() &&
            M >= 1 && M <= kLoraQkv2StageMaxM &&
            max_chunk_ > 0 &&
            runtime_lora_max_rank_ > 0 &&
            d_lora_tmp_ != nullptr &&
            (!any_s2 || d_slot2_active_table_ptr_ != nullptr))
        {
            const size_t tmp_capacity_floats =
                3 * static_cast<size_t>(max_chunk_) * static_cast<size_t>(runtime_lora_max_rank_);
            launch_nemochonk_lora_qkv_2stage_3slot(
                any_s0 ? d_slot0_slots_ : nullptr,
                any_s1 ? d_slot1_slots_ : nullptr,
                any_s2 ? d_slot2_active_table_ptr_ : nullptr,
                q_act ? slot_q : -1, y_q, out_q, stride_q,
                k_act ? slot_k : -1, y_k, out_k, stride_k,
                v_act ? slot_v : -1, y_v, out_v, stride_v,
                x, M, in_dim,
                d_lora_tmp_, runtime_lora_max_rank_, tmp_capacity_floats, stream_,
                active_lora_row_think_flags_, /*d_early_stop=*/nullptr);
            return;
        }
        apply_runtime_lora_if_targeted(slot_q, x, y_q, M, in_dim, out_q, stride_q);
        apply_runtime_lora_if_targeted(slot_k, x, y_k, M, in_dim, out_k, stride_k);
        apply_runtime_lora_if_targeted(slot_v, x, y_v, M, in_dim, out_v, stride_v);
    }
    void recompute_combined_lora_hash_locked() noexcept {
        const Hash128 eff_slot2_hash =
            zero_qkv::should_exclude_slot2_from_prefix_hash(
                lora_answer_decode_only_enabled_,
                active_runtime_lora_idx_ == 0,
                active_runtime_lora_phase_gate_ == LoRAPhaseGate::AnswerOnly)
                ? Hash128{}
                : slot2_active_hash_;
        active_runtime_lora_hash_ = combine_3slot_adapter_hash(
            slot0_content_hash_, slot0_alpha_, slot1_hash_, eff_slot2_hash);
    }
    float* current_gdp_state() const noexcept {
        return d_gdp_state_ ? (d_gdp_state_ + size_t(gdp_ring_slot_) * gdp_state_elems_) : nullptr;
    }
    float* current_gdp_conv_state() const noexcept {
        return d_gdp_conv_state_ ? (d_gdp_conv_state_ + size_t(gdp_ring_slot_) * gdp_conv_elems_) : nullptr;
    }
    void run_gpu_sampler(
        int M,
        const NemoChonkSampleParams& sp,
        const int64_t* draft_ids,
        int draft_k,
        GpuSampleRowOut* out_host,
        int top_logprobs = 0,
        bool already_sampled = false); // true: d_sample_out_ was written by the verify graph
    bool want_gpu_topk_logprobs(int top_logprobs, bool return_logits, int M) const noexcept {
        return top_logprobs > 0 && !return_logits && gpu_topk_logprobs_enabled() && M <= verify_buf_rows_;
    }
    // Queues the extraction and its D2H copy on stream_; the caller synchronizes.
    void queue_topk_logprobs(const float* d_logits, int M, int top_logprobs, const int32_t* d_target_ids);
    void destroy_m1_graphs(
        bool keep_prefill_gdp_graphs = false,
        hf::nemochonk::w123::B4SpillGraphInvalidateReason reason =
            hf::nemochonk::w123::B4SpillGraphInvalidateReason::Mandatory);
    void destroy_m1_dsa_graphs();
    void destroy_mtp_graphs();
    void destroy_verify_graphs(
        hf::nemochonk::w123::B4SpillGraphInvalidateReason reason =
            hf::nemochonk::w123::B4SpillGraphInvalidateReason::Mandatory);
    void destroy_batch_graphs();
    void destroy_batch_graphs_with_reason(hf::nemochonk::w123::B4SpillGraphInvalidateReason reason);
    hf::nemochonk::w123::B4SpillGraphInvariant current_b4_spill_graph_invariant() const noexcept;
    void destroy_prefill_chunk_graphs();
    bool prefill_chunk_graph_segment_ok(int start_b, int end_b, int batch_m, int past_len, bool dsa_ffn = false) const noexcept;
    void init_seg8m_graphs_if_enabled();
    void destroy_seg8m_graphs() noexcept;
    // ---- W144-A: segB4 9-segment B=4 spill graphs (NEFON_B4_SEG_PRO7_SPLITK=1, default OFF) ----
    // Captures the non-DSA block runs of the spilled B=4 body as bounded HIP graphs; DSA blocks and
    // V4 pairs stay eager so the Pro VII batch RPC runs BETWEEN graph launches (never inside
    // cudaStreamBeginCapture). Mirrors run_seg8m_graphed; the fail-closed capture guards
    // (w51_stream_is_capturing) in the RPC paths are untouched.
    void destroy_segb4_graphs() noexcept;             // W140-C full-scope heal sweep + W123 invalidation
    void w144a_init_segb4();                          // env + plan + cache cap (init_impl, after blocks_)
    w144a::SegB4StepPlan w144a_segb4_step_plan(int M, bool w123_eligible, bool pro7_remote_intent) const noexcept;
    void w144a_segb4_begin_step(int M, int shared_prefix_len, bool use_sparse_mqa, bool use_hist11, int mqa_splits,
                                int batch_prefix_k, int batch_max_suf_append, int max_row_len,
                                uint64_t slot_perm_key, bool gdp_commit, bool step_v4_active) noexcept;
    void w144a_segb4_end_step() noexcept;
    // End (exclusive) of the capturable plain-block run starting at b (stops at DSA blocks and V4
    // pair starts, like the pair-aware walk); == b when nothing can be captured.
    int w144a_segb4_run_end(int b) const noexcept;
    void run_segb4_segment_graphed(int lo, int hi);  // capture (on miss) + launch [lo, hi); may throw via HF_CUDA_CHECK
    // Boundary hooks for the eager block walk (driving the pure state machine + telemetry).
    void w144a_segb4_on_dsa_block_begin(int dsa_ordinal) noexcept;
    void w144a_segb4_on_dsa_block_end() noexcept;
    void w144a_segb4_poison_() noexcept;            // boundary machine Invalid -> plain eager for the rest of the step
    void w144a_segb4_note_rpc_fired() noexcept { w144a_segb4_dsa_rpc_fired_ = true; }
    bool w144a_segb4_step_active() const noexcept { return w144a_segb4_step_active_; }
    // INV-24A: remote split-K prefix RPC (non-causal) + online-LSE merge with the tail result.
    bool w144a_pro7_splitk_prefix_merge(int qo, int M, uint32_t prefix_end,
                                        const float* q_attn_host, const float* q_idx_host, const float* w_proj_host,
                                        uint32_t eff_topk, int32_t mask_lo, int32_t mask_hi,
                                        float* out_o_f32, float* out_lse_f32, size_t total_q, size_t heads) noexcept;
    void init_gdp_4out_bf16_flag() noexcept;
    void init_w81_gdp_router_if_enabled();
    void release_w81_gdp_router() noexcept;
    void init_wss_moe_if_enabled();
    void release_wss_moe() noexcept;
    const half* wss_phi_row_for_layer(int moe_ord) const noexcept {
        if (!d_wss_moe_phi_fp16_ || moe_ord < 0 || moe_ord >= wss_moe_num_layers_) return nullptr;
        return d_wss_moe_phi_fp16_ + static_cast<size_t>(moe_ord) * static_cast<size_t>(wss_moe_num_experts_);
    }
    const half* wss_nu_row_for_layer(int moe_ord) const noexcept {
        if (!d_wss_moe_nu_fp16_ || moe_ord < 0 || moe_ord >= wss_moe_num_layers_) return nullptr;
        return d_wss_moe_nu_fp16_ + static_cast<size_t>(moe_ord) * static_cast<size_t>(wss_moe_num_experts_);
    }
    void init_gdp_spectral_anchor_if_enabled();
    void release_gdp_spectral_anchor() noexcept;
    void consume_gdp_spectral_anchor_steps(int committed_tokens) noexcept;
    // Wave-146-A: live F2/F3/F1 & N101-H91C MALL NT helpers (0 B extra VRAM when default OFF).
    void init_w146a_gdp_if_enabled();
    void release_w146a_gdp() noexcept;
    bool gdp_f3_inv_rms_ready(int M) const noexcept {
        return gdp_f3_valid_ && gdp_f3_valid_m_ == M && d_gdp_f3_inv_rms_ != nullptr;
    }
    const float* gdp_f3_inv_rms_ptr() const noexcept { return d_gdp_f3_inv_rms_; }
    const float* gdp_f3_sum_sq_ptr() const noexcept { return d_gdp_f3_sum_sq_; }
    // Wave-96 T3 helpers (zero allocation when default OFF).
    void init_tkm_mtp_if_enabled(int max_seq_len);
    void init_lend_mtp_if_enabled();
    void release_tkm_mtp() noexcept;
    void init_hsr_and_ak5_if_enabled();
    void release_hsr_and_ak5() noexcept;
    void init_dualccd_vcache_coindex_if_enabled();
    void release_dualccd_vcache_coindex() noexcept;
    // Wave-98 T2 helpers (0 B VRAM, zero overhead when NEFON_PRO7_DUAL_GPU=0).
    int pro7_min_pos_ = 0;
    bool pro7_stream_prefill_ = false;
    int pro7_stream_min_tokens_ = -1;  // NEFON_PRO7_STREAM_MIN_TOKENS (-1: follow pro7_effective_min_pos())
    int pro7_effective_min_pos() const noexcept {
        const bool native_whole_ready =
            !batch_slab_mode_ &&
            (d_dsa_kv_pageable_ != nullptr) &&
            (d_dsa_idx_k_pageable_ != nullptr) &&
            !dsa_mqa_cpu_avx512_explicit_;
        return longctx_w108h::resolve_pro7_effective_min_pos(
            pro7_min_pos_, hot_vram_tier_tokens_,
            // W109 Opus P1: the scratch mirror is only eligible while the hot tier is armed; once
            // pos > HOT the tier spills and the mirror refuses the step, so mirror rows > HOT
            // (W109-E: 73,728 > 65,536) must not lift the Pro VII floor (would strand (HOT, rows]
            // on the slow host-DDR5 path).
            (hot_vram_tier_tokens_ > 0 ? std::min(kv_mirror_.rows(), hot_vram_tier_tokens_)
                                       : kv_mirror_.rows()),
            cfg_.dsa_topk,
            native_whole_ready, pro7_native_auto_min_pos_);
    }
    bool pro7_remote(int end) const noexcept {
        return !lastkv_compact_active() && pro7_ipc_connected() && end > pro7_effective_min_pos() &&
               static_cast<uint64_t>(end) <= pro7_client_.max_tokens();
    }
    // Wave-106: prefill-time stream upload gate. The last local token count may differ from the decode
    // gate (NEFON_PRO7_STREAM_MIN_TOKENS), so an upload never fires for prompts that fit the XTX mirror.
    bool pro7_stream_remote(int end) const noexcept {
        return !lastkv_compact_active() && pro7_ipc_connected() && end > pro7_ipc::effective_stream_min_tokens(
                                               pro7_stream_min_tokens_, pro7_effective_min_pos()) &&
               static_cast<uint64_t>(end) <= pro7_client_.max_tokens();
    }
    // Wave-106: at most one immutable-prefix upload in flight; the final chunk uploads after Token-0
    // logits are on the host. Every reader of pro7_synced_rows_ / issuer of a Pro VII RPC joins first.
    void pro7_join_upload() noexcept;
    struct RepoSlab5LIngestAborted {};  // unwinds eval_prefill after a failed slab Append
    void repo_slab_5l_stream_rows();    // sends the rows of the prefill passes finished so far
    repo_kv_slab_5l::RepoSlabRowStream* repo_slab_5l_stream_ = nullptr; // set only during an ingest
    std::atomic<bool> repo_slab_5l_ingesting_{false};
    void reset_sequence_impl(bool preserve_pro7);
    struct Pro7RestoreGuard;
    bool pro7_begin_restore(int common_toks, bool state_matches, bool has_mm);
    void pro7_check_restore(std::span<const Hash128> hashes,
        const std::vector<std::shared_ptr<std::vector<uint8_t>>>& buffers,
        const std::vector<int>& copied);
    void init_pro7_dual_gpu_if_enabled() noexcept;
    void release_pro7_dual_gpu() noexcept;
    bool pro7_maybe_reconnect_on_reset() noexcept;
    void pro7_sync_truncate_if_needed(int target_pos) noexcept;
    void pro7_sync_truncate_slot_if_needed(int slot, int target_pos) noexcept;
    bool pro7_sync_append_layer_rows(
        int qo, uint32_t start_pos, uint32_t count,
        const uint8_t* h_kv_layer, const uint8_t* h_idx_layer,
        uint32_t slot_id = 0u) noexcept;
    bool pro7_try_attend_and_merge_decode_layer(
        int qo, int M, int past_len, int remote_end, bool dsa_read_only,
        const uint8_t* h_kv_layer, const uint8_t* h_idx_layer,
        int hot_prefix_end,
        float* out_o_f32, float* out_lse_f32,
        bool rolm_stash_topk = false,
        bool rolm_reuse_stash = false,
        bool reuse_m1_q_idx = false,
        bool q_already_staged = false) noexcept;
    bool pro7_try_attend_batch_slots_layer(
        int qo, int idx_o, int M, bool dsa_read_only,
        const uint8_t* h_kv_base, const uint8_t* h_idx_base,
        size_t slot_phys_stride,
        bool use_native_2mib) noexcept;
    // Wave-123-E Fix A1: pure predictor of the side-effect-free gate of
    // pro7_try_attend_batch_slots_layer() for the CURRENT (layer, packet). Evaluated at the
    // V4_M2_REUSE_M1_TOPK decision so an idle / structurally-unusable sidecar stops vetoing local
    // top-K reuse. Only consulted when NEFON_B4_LOCAL_TOPK_REUSE=1 (legacy veto otherwise).
    bool b4_packet_will_use_pro7_route(int qo, int idx_o, int M, bool dsa_sparse_mode,
                                       bool batch_native_2mib, int batch_slot_cap) const noexcept;
    bool pro7_try_attend_prefill_chunk_layer(
        int qo, int M, int past_len, int total_pos, bool dsa_read_only,
        const uint8_t* h_kv_layer, const uint8_t* h_idx_layer,
        int hot_prefix_end,
        float* out_o_f32, float* out_lse_f32) noexcept;
    bool pro7_try_attend_lend_donor_far(
        int slot_id, int donor_qo, int M, uint32_t far_end_excl,
        const float* d_q_ptr, float* out_o_f32, float* out_lse_f32) noexcept;
    int ensure_w49a_batch_slot_capacity(int needed_end);
    void ak5_maybe_capture_snapshot(int32_t prev_pos, int32_t new_pos) noexcept;
    void consume_dsa_cycle_span_mask_steps(int committed_tokens) noexcept;
    void maybe_update_dsa_gumbel_alpha(int total_pos) noexcept;
    void init_dfly21_if_enabled();
    void release_dfly21() noexcept;
    void init_dola_apc_if_enabled();
    void release_dola_apc() noexcept;
    bool dispatch_dola_apc_if_active(
        const float* h1_src, float* d_logits_io, int M, int32_t* d_argmax_out) const;
    void apply_r3s_steering_if_enabled();
    void init_w33_flags_and_buffers();
    void release_w33_buffers() noexcept;
    void destroy_dfly21_graphs() noexcept;
    // Wave-140C: post-sync, non-capturing full-scope graph-cache destroy + trim + recovered-MiB telemetry.
    void destroy_all_graph_caches_for_vram_heal();
    void wr_init(const float* emb, int M, size_t row_off = 0) const;
    void wr_read(const float* rl, const float* nw, float* out, int M, size_t row_off = 0) const;
    void wr_dual_read(const float* rl1, const float* nw1, float* out1,
                      const float* rl2, const float* nw2, float* out2,
                      int M, size_t row_off = 0) const;
    void wr_write(const float* upd1, const float* upd2,
                  const float* wl, const float* retl,
                  int M, size_t row_off = 0) const;
    void wr_write_dual_read(const float* upd1, const float* upd2,
                            const float* wl, const float* retl,
                            const float* rl1, const float* nw1, float* out1,
                            const float* rl2, const float* nw2, float* out2,
                            int M, size_t row_off = 0, int read_lim = -1) const;
    // Sprint-2D: split-plane FP24 equivalent of
    // launch_wide_res_write_decensor_and_dual_read_rmsnorm. Keeps the fused
    // kernel's ordering (write -> decensor -> dual read) across three launches,
    // which is what lets --decensor coexist with NEFON_WIDE_RES_FP24=1.
    // `read_lim` bounds the RMSNorm read only, never the decensor: every written
    // row is decensored, exactly as the fused FP32 kernel does.
    // Pass rl1 == nullptr or out1 == nullptr to skip the read stage entirely.
    // Sprint-2C: runs the certified 0-FN SID block screen once per 64-query tile
    // of an M > 1 prefill chunk and fills `out_view` with the per-tile block lists
    // for the DSA-Indexer v2 Stage-1 scan. Returns false (and leaves `out_view`
    // untouched) whenever the feature is gated off or any precondition fails, in
    // which case the caller must run the bit-identical dense scan.
    bool build_prefill_sid_prune(
        const uint8_t* idx_k_cache,
        int idx_o,
        int past_len,
        int M,
        int total_pos,
        int idx_h,
        int idx_d,
        DsaSidPruneView& out_view);
    void wr_write_decensor_dual_read_fp24(
        const float* upd1, const float* upd2,
        const float* wl, const float* retl,
        int block_idx,
        const float* rl1, const float* nw1, float* out1,
        const float* rl2, const float* nw2, float* out2,
        int M, size_t row_off = 0, int read_lim = -1) const;
    void log_and_reset_dfly21_stats() noexcept;
    void capture_dfly21_block_hidden(int b, int M, bool is_verify, bool last_row_only) noexcept;
    void capture_dfly21_final_hidden(int M, bool is_verify, bool last_row_only) noexcept;
    void capture_dfly21_dsa_topk(int qo, int M, bool is_verify) noexcept;
    void commit_dfly21_verify_row(int row) noexcept;
    int draft_dfly21(int64_t last_token, int max_k, std::vector<int64_t>& out_draft_ids);
    void run_seg8m_graphed(int seg_idx, int M, int past_len, bool save_spec_hist, bool with_dev_emb_preamble = false);
    void run_seg8m_single_gdp_graphed(int b, int M, int past_len, bool save_spec_hist);
    bool try_run_dsa_block_pro7_segmented_graphed(
        int b, int M, int past_len, bool save_spec_hist, bool read_already_done,
        const float* next_r1, const float* next_nw1, float* next_out1,
        const float* next_r2, const float* next_nw2, float* next_out2,
        bool dsa_use_dpos, bool dsa_read_only,
        v4_nested::M2FfnMode v4_ffn_override,
        int v4_capture_routes_slot, int v4_reuse_routes_slot,
        int v4_speed_pair_slot, int v4_speed_role);
    uint32_t compute_superbatch_lora_mask(int M_wide, int S) const noexcept;
    void run_prefill_gdp_segment_graphed(
        int start_b, int end_b, int batch_m, int S, int past_len, bool is_superbatch);
    void check_cancelled(const std::function<bool()>& cancel_check);

    void prof_reset_totals() noexcept;
    void prof_start_chunk();
    void prof_mark(ProfPhase phase);
    void prof_flush();
    void prof_print_summary() const;
    void decode_prof_begin(int M);
    void decode_prof_end(int m_bin);
    void decode_prof_print_summary() const;
    void resolve_prefix_hashes_locked(
        const int64_t* tokens,
        int max_blocks,
        std::vector<Hash128>& out_hashes,
        const std::vector<Hash128>* omni_digests = nullptr,
        const Hash128* seed_override = nullptr,
        const Hash128* state_override = nullptr) const;

    void run_mixer(
        const BlockWeights& bw, int M, int past_len, bool save_spec_hist,
        bool dsa_use_dpos = false, bool dsa_sparse_mode = false,
        bool dsa_use_hist11 = false, int dsa_mqa_splits = 1,
        int next_dsa_qo = -1, bool sb_first_mb = true, bool sb_last_mb = true,
        int sb_total_m = 0,
        const BatchDecodePacket* d_batch_pkt = nullptr,
        int batch_prefix_k = 0,
        int batch_max_suf_append = 0,
        int batch_max_row_len = 0,
        // M=1: gdp_w_decay/w_beta or idx_wk outputs were already produced by the caller's gate launch.
        bool small_proj_done = false,
        // Wave-47A: V4-Nested-Exact 2x1 micro-pass flags (default false = zero overhead).
        bool gdp_use_v4_m2_lane = false,
        bool dsa_read_only = false,
        half* defer_wo_f16_dst = nullptr,
        const void* defer_wo_scratch_lim = nullptr);
    void run_block_multi(
        int b, int M, int past_len, bool save_spec_hist, bool read_already_done,
        const float* next_r1, const float* next_nw1, float* next_out1,
        const float* next_r2, const float* next_nw2, float* next_out2,
        bool dsa_use_dpos = false, bool dsa_sparse_mode = false,
        bool dsa_use_hist11 = false, int dsa_mqa_splits = 1,
        int next_dsa_qo = -1,
        const BatchDecodePacket* d_batch_pkt = nullptr,
        int batch_prefix_k = 0,
        int batch_max_suf_append = 0,
        int batch_max_row_len = 0,
        bool gdp_use_v4_m2_lane = false,
        bool dsa_read_only = false,
        v4_nested::M2FfnMode v4_ffn_override = v4_nested::M2FfnMode::Full,
        int v4_capture_routes_slot = -1,
        int v4_reuse_routes_slot = -1,
        int v4_speed_pair_slot = -1,
        int v4_speed_role = 0);
    // W56B: merged parameter set. The batch-packet group comes from the B=1..4 decode/verify
    // pack; use_seg8m_pair_graphs / m2_ffn_override come from the 8M-segment-graph + superbatch
    // pack. Both groups are defaulted, so every pre-existing call site is unchanged.
    void run_v4_pair_micro_loop(
        int b, int M, int past_len, bool save_spec_hist,
        bool dsa_use_dpos, bool dsa_sparse_mode, bool dsa_use_hist11, int dsa_mqa_splits,
        const float* next_r1, const float* next_nw1, float* next_out1,
        const float* next_r2, const float* next_nw2, float* next_out2,
        const BatchDecodePacket* d_batch_pkt = nullptr,
        int batch_prefix_k = 0,
        int batch_max_suf_append = 0,
        int batch_max_row_len = 0,
        bool use_seg8m_pair_graphs = false,
        int m2_ffn_override = -1);
    void run_block_superbatch(
        int b, int M_wide, int S, int past_len, int next_dsa_qo,
        bool first_chunk_already_read = false,
        const float* next_r1 = nullptr, const float* next_nw1 = nullptr, float* next_out1 = nullptr,
        const float* next_r2 = nullptr, const float* next_nw2 = nullptr, float* next_out2 = nullptr,
        bool* did_fuse_next_read = nullptr, SbPhase phase = SbPhase::All,
        bool* dual_ready = nullptr);
    BatchGdpDeltaOut batch_gdp_delta_for_layer(int gdp_ordinal) const noexcept;
    BatchGdpDeltaOut v4_batch_gdp_delta_for_pair(int pair_slot) const noexcept;
    void release_batch_mtp_buffers() noexcept;
    void forward_prefill_superbatch(
        const int64_t* tokens,
        int M_wide,
        bool compute_logits,
        bool return_logits,
        const std::function<bool()>& cancel_check,
        bool skip_host_sync_if_no_copy,
        int64_t peek_next_tok = -1,
        int prefill_abs_end = -1);
    void forward_chunk(
        const int64_t* tokens,
        int M,
        bool compute_logits,
        bool return_logits,
        bool all_token_logits,
        bool save_spec_hist,
        int32_t* h_argmax_out,
        const std::function<bool()>& cancel_check,
        bool skip_host_sync_if_no_copy = false,
        int64_t peek_next_tok = -1,
        const NemoChonkSampleParams* in_graph_sp = nullptr,
        bool caller_needs_logits = true,
        int prefill_abs_end = -1);

    void save_prefix_boundaries(
        int old_pos, int new_pos, int ring_base_slot = -1, CkptKind kind = CkptKind::Prompt,
        bool capture_state = true);
    bool save_prefix_boundaries_deferred_async(
        int old_pos, int new_pos,
        std::shared_ptr<std::vector<uint8_t>> extra_state = nullptr);
    bool queue_async_prefix_state_stage(int ring_slot);
    void join_deferred_ladder() noexcept;
    std::shared_ptr<std::vector<uint8_t>> capture_slot_state(int ring_slot, uint64_t v4_class);
    void save_prefix_state_at_slot(
        const Hash128& h, int prefix_len, int ring_slot, CkptKind kind = CkptKind::Prompt,
        Hash128 parent_hash = {}, std::shared_ptr<std::vector<uint8_t>> staged = {});
    void touch_chain_root_last_locked(const std::vector<Hash128>& hashes, int n_blocks);
    void set_current_leaf(Hash128 n) noexcept;
    void record_session_manifest(
        Hash128 leaf, const std::vector<Hash128>& blocks, const std::vector<Hash128>& states);
    void dirty_kv_write(int pos, int m, int mtp_pos = -1, int mtp_m = 0) noexcept;
    void gather_indexer_blocks_to_pending(
        const std::vector<int>& block_ids,
        std::vector<std::vector<uint8_t>>& dst_bufs,
        size_t idx_base_off,
        size_t mtp_base_off,
        size_t mtp_idx_rb);
    void scatter_indexer_blocks_from_restore(
        const std::vector<int>& copy_blocks,
        const std::vector<std::shared_ptr<std::vector<uint8_t>>>& restore_bufs,
        size_t idx_base_off,
        size_t mtp_base_off,
        size_t mtp_idx_rb);
    void free_parked_session_slots() noexcept;
    int restore_longest_prefix(
        const int64_t* tokens,
        int max_restore_tokens,
        const std::vector<Hash128>* omni_digests = nullptr);
    int restore_longest_prefix_impl(
        const int64_t* tokens,
        int max_restore_tokens,
        const std::vector<Hash128>* omni_digests,
        const Hash128* seed_override,
        const Hash128* state_override,
        uint64_t v4_cid_override,
        bool use_v4_cid_override,
        bool is_zero_qkv_override);
    double lookup_zero_qkv_pair_diff_norm(int idx_a, int idx_b) const noexcept {
        if (idx_a == idx_b) return 0.0;
        if (idx_a == 0 && idx_b > 0 && size_t(idx_b) < runtime_lora_zero_qkv_certs_.size()) {
            return runtime_lora_zero_qkv_certs_[size_t(idx_b)].max_norm;
        }
        if (idx_b == 0 && idx_a > 0 && size_t(idx_a) < runtime_lora_zero_qkv_certs_.size()) {
            return runtime_lora_zero_qkv_certs_[size_t(idx_a)].max_norm;
        }
        const int lo = std::min(idx_a, idx_b);
        const int hi = std::max(idx_a, idx_b);
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(hi));
        auto it = runtime_lora_pair_diff_norms_.find(key);
        return (it != runtime_lora_pair_diff_norms_.end()) ? it->second : -1.0;
    }
    bool zero_qkv_pair_allowed(
        int owner_idx,
        int target_idx,
        int owner_v4_depth,
        int cur_v4_depth,
        uint64_t owner_v4_cid,
        uint64_t cur_v4_cid,
        double& out_pair_diff,
        const char** out_reason = nullptr) const noexcept
    {
        out_pair_diff = -1.0;
        if (!zero_qkv_policy_.enabled || !zero_qkv_certs_ready_) {
            if (out_reason) *out_reason = zero_qkv_policy_.enabled ? "missing_qkv_scan" : "disabled";
            return false;
        }
        if (owner_idx < 0 || target_idx < 0 ||
            size_t(owner_idx) >= runtime_lora_zero_qkv_certs_.size() ||
            size_t(target_idx) >= runtime_lora_zero_qkv_certs_.size()) {
            if (out_reason) *out_reason = "missing_qkv_scan";
            return false;
        }
        if (v4_loop_enabled_ && v4_prefix_cache_enabled_ && owner_v4_cid != cur_v4_cid) {
            if (out_reason) *out_reason = "v4_depth_changed";
            return false;
        }
        const double pair_diff = lookup_zero_qkv_pair_diff_norm(owner_idx, target_idx);
        if (pair_diff < 0.0) {
            if (out_reason) *out_reason = "pair_diff_unavailable";
            return false;
        }
        out_pair_diff = pair_diff;
        const bool fixed_ok = slot0_qkv_leak_free_ && slot1_qkv_leak_free_;
        const auto dec = zero_qkv::evaluate_hotswap_pair_for_depths(
            runtime_lora_zero_qkv_certs_[size_t(owner_idx)],
            runtime_lora_zero_qkv_certs_[size_t(target_idx)],
            owner_v4_depth, cur_v4_depth,
            zero_qkv_policy_, pair_diff, fixed_ok);
        if (out_reason) *out_reason = dec.reason;
        return dec.eligible;
    }
    struct CommittedMediaSpan;
    int restore_hot_tail_snapshot(
        const int64_t* tokens,
        int max_restore_tokens,
        const std::vector<Hash128>* omni_digests,
        const std::vector<CommittedMediaSpan>* media_spans);
    size_t hot_tail_match_len_locked(
        const int64_t* tokens,
        size_t n_tokens,
        const std::vector<Hash128>* omni_digests,
        const std::vector<agentic_ttft::HotMediaSpan>* media_spans,
        size_t aligned_hit_tokens,
        const Hash128* seed_override = nullptr,
        uint64_t v4_cid_override = 0,
        bool use_v4_cid_override = false) const;
    struct EvictedKvVictim {
        Hash128 hash{};
        std::shared_ptr<std::vector<uint8_t>> data;
        Hash128 parent_hash{};
        int block_idx = -1;
        uint64_t last_use = 0;
    };
    struct EvictedStateVictim {
        Hash128 hash{};
        std::shared_ptr<std::vector<uint8_t>> state_bytes;
        int prefix_len = 0;
        uint64_t last_use = 0;
    };
    void evict_prefix_kv_if_needed(size_t incoming_bytes, std::vector<EvictedKvVictim>* out_victims = nullptr);
    void evict_prefix_state_if_needed(size_t incoming_bytes, std::vector<EvictedStateVictim>* out_victims = nullptr);
    void flush_evicted_kv_victims(const std::vector<EvictedKvVictim>& victims);
    void flush_evicted_state_victims(const std::vector<EvictedStateVictim>& victims);
    void flush_dirty_prefix_to_disk();

    SafetensorsLoader st_;
    NemoChonkConfig cfg_{};
    NemoChonkInitOptions opt_{};
    std::string model_dir_;
    std::unique_ptr<SwiftLoRAStack> active_lora_stack_;
    bool has_lora_ = false;
    static constexpr int kLoraThinkRingSlots = 8;
    bool per_row_enabled_ = false, per_row_active_ = false;
    std::atomic<uint64_t> mixed_steps_{0}, unparked_slots_{0};
    std::vector<uint8_t> row_ranks_, row_targets_;
    w132a::RuntimeLoRASlotDesc slot_loras_[MAX_BATCH_SLOTS]{};
    void set_row_table(int row, int slot, uint8_t phase) {
        const auto desc = slot_loras_[slot];
        const auto gate = desc.lora_idx ? uint32_t(runtime_lora_phase_gates_[desc.lora_idx - 1]) : 0u;
        h_batch_pkt_->row_tables[row] = w132a::resolve_row(desc, phase, gate, d_slot2_tables_.data());
    }
    uint32_t* d_expert_hit_counts_ = nullptr;
    uint32_t* h_expert_hit_counts_ = nullptr;
    mutable std::mutex expert_hits_shadow_mtx_;
    mutable std::vector<uint32_t> expert_hits_shadow_;
    mutable uint32_t expert_hits_refresh_counter_ = 0;
    void publish_expert_hits_shadow(const uint32_t* src, size_t n) const;
    void count_experts(int layer, const int32_t* ids, int n) const;
    bool has_runtime_lora_ = false;
    std::vector<std::string> runtime_lora_names_;
    std::vector<float> runtime_lora_scales_;                  // [0] = 0.0f, [1..N] = user scale
    std::vector<LoRAPhaseGate> runtime_lora_phase_gates_;     // [0..N-1] default phase gate per adapter
    std::unordered_map<std::string, int> runtime_lora_index_; // name -> table idx (1..N; base "" = 0)
    std::vector<Hash128> runtime_lora_hashes_;                // [0] = {0,0}, [1..N] = blake3(content_hash:scale_bits:phase_mask)
    std::vector<Hash128> runtime_lora_content_hashes_;        // [0] = {0,0}, [1..N] = blake3(adapter tensor contents)
    std::vector<std::vector<RuntimeLoRASlotDesc>> host_lora_slot_tables_; // [N+1][num_target_slots]
    std::vector<RuntimeLoRASlotDesc> scratch_lora_slot_table_;
    RuntimeLoRASlotDesc* d_active_lora_slots_ = nullptr;
    __nv_bfloat16* d_runtime_lora_weights_ = nullptr;
    float* d_lora_tmp_ = nullptr;
    uint8_t* d_lora_row_think_flags_ = nullptr;
    const uint8_t* active_lora_row_think_flags_ = nullptr;
    const uint8_t* active_lora_row_phase_host_ = nullptr;
    uint8_t* h_lora_row_think_flags_ = nullptr;
    int lora_row_think_cap_ = 0;
    int lora_think_ring_slot_ = 0;
    uint8_t lora_phase_state_ = 2u; // 0=Prompt, 1=Think, 2=Answer
    uint8_t lora_batch_phase_mask_ = 0u;
    bool lora_batch_active_ = false;
    uint8_t verify_row_phases_[MAX_SPEC_K + 1] = {};
    int verify_row_phases_count_ = 0;
    bool verify_row_decensor_think_[MAX_SPEC_K + 1] = {};
    int verify_row_decensor_count_ = 0;
    int m1_lora_graph_variant_ = -1;
    bool lora_expect_think_ = false;
    int64_t inst_open_id_ = -1;
    int64_t inst_close_id_ = -1;
    int64_t phase_eos_id_ = -1;
    int64_t tool_calls_id_ = -1;
    bool lora_answer_skip_tool_calls_ = true;
    int runtime_lora_num_slots_ = 0;
    int runtime_lora_max_rank_ = 0;
    mutable std::mutex active_lora_mtx_;
    int active_runtime_lora_idx_ = 0;
    LoRAPhaseGate active_runtime_lora_phase_gate_ = LoRAPhaseGate::All;
    std::string active_runtime_lora_name_;
    Hash128 active_runtime_lora_hash_{};
    Hash128 slot2_active_hash_{};
    Hash128 active_prefix_adapter_hash_{};
    Hash128 last_prefix_adapter_hash_{};
    size_t runtime_lora_vram_bytes_ = 0;

    // Wave-95 (Invention AH): Zero-QKV cartridge hot-swap KV preservation state.
    zero_qkv::ZeroQkvHotswapPolicy zero_qkv_policy_{};
    bool zero_qkv_certs_ready_ = false;
    bool slot0_qkv_leak_free_ = true;
    bool slot1_qkv_leak_free_ = true;
    std::vector<zero_qkv::ZeroQkvHotswapCert> runtime_lora_zero_qkv_certs_;
    std::unordered_map<uint64_t, double> runtime_lora_pair_diff_norms_;
    bool zero_qkv_hotswap_pending_ = false;
    bool zero_qkv_trunk_owner_valid_ = false;
    int zero_qkv_owner_lora_idx_ = 0;
    LoRAPhaseGate zero_qkv_owner_phase_ = LoRAPhaseGate::All;
    Hash128 zero_qkv_owner_prefix_seed_{};
    Hash128 zero_qkv_owner_prefix_state_{};
    uint64_t zero_qkv_owner_v4_class_id_u64_ = 0ULL;
    int zero_qkv_owner_v4_depth_ = 1;
    bool lora_answer_decode_only_enabled_ = false; // NEFON_LORA_ANSWER_DECODE_ONLY (W108-E P0-1)
    bool in_prefill_eval_ = false;                // true inside eval_prefill_impl()
    bool zero_qkv_last_swap_preserved_kv_ = false;
    size_t zero_qkv_last_swap_preserved_tokens_ = 0;
    uint64_t zero_qkv_hotswap_hits_ = 0;
    uint64_t zero_qkv_hotswap_rejects_ = 0;

    // 3-Slot Stacking: Slot 0 (OPSDC reversible) + Slot 1 (Living Core delta_t) + Slot 2 (Hot-Pool)
    bool has_slot0_ = false;
    std::string slot0_name_;
    float slot0_alpha_ = 0.0f;
    float slot0_base_scale_ = 1.0f;
    size_t slot0_vram_bytes_ = 0;
    Hash128 slot0_content_hash_{};
    std::vector<RuntimeLoRASlotDesc> host_slot0_base_table_;
    std::vector<RuntimeLoRASlotDesc> host_slot0_table_;
    RuntimeLoRASlotDesc* d_slot0_slots_ = nullptr;
    __nv_bfloat16* d_slot0_weights_ = nullptr;
    bool slot0_outside_arena_ = false;
    bool slot1_outside_arena_ = false;
    bool slot2_outside_arena_ = false;
    bool slot2_cold_outside_arena_ = false;
    size_t slot2_weights_outside_bytes_ = 0;
    size_t slot2_active_slots_outside_bytes_ = 0;
    size_t slot2_cold_weights_outside_bytes_ = 0;
    size_t slot2_cold_slots_outside_bytes_ = 0;

    bool has_slot1_ = false;
    std::string slot1_name_;
    float slot1_scale_ = 0.0f;
    size_t slot1_vram_bytes_ = 0;
    Hash128 slot1_hash_{};
    std::vector<RuntimeLoRASlotDesc> host_slot1_table_;
    RuntimeLoRASlotDesc* d_slot1_slots_ = nullptr;
    __nv_bfloat16* d_slot1_weights_ = nullptr;
    // Wave-58 Cassette Patch 3B (NEFON_LORA_AUTO_INT8=1, outside arena)
    bool lora_auto_int8_ = false;
    bool slot0_i8_active_ = false;
    bool slot1_i8_active_ = false;
    std::vector<RuntimeLoRAInt8SlotDesc> host_slot0_i8_table_;
    std::vector<float> host_slot0_i8_b_sc_raw_;
    std::vector<float> host_slot0_i8_b_sc_eff_;
    size_t slot0_i8_b_sc_base_ = 0;
    RuntimeLoRAInt8SlotDesc* d_slot0_i8_slots_ = nullptr;
    int8_t* d_slot0_i8_weights_ = nullptr;
    float* d_slot0_i8_scales_ = nullptr;
    std::vector<RuntimeLoRAInt8SlotDesc> host_slot1_i8_table_;
    RuntimeLoRAInt8SlotDesc* d_slot1_i8_slots_ = nullptr;
    int8_t* d_slot1_i8_weights_ = nullptr;
    float* d_slot1_i8_scales_ = nullptr;

    size_t lora_hotpool_cap_mib_ = kDefaultLoraHotPoolMiB;
    size_t lora_hotpool_used_bytes_ = 0;
    std::vector<bool> slot2_resident_;
    std::vector<RuntimeLoRASlotDesc*> d_slot2_tables_;
    const RuntimeLoRASlotDesc** d_slot2_active_table_ptr_ = nullptr;
    const RuntimeLoRASlotDesc** h_slot2_active_table_ptr_ = nullptr;
    bool slot2_ptr_mapped_ = false;
    std::vector<std::vector<uint16_t>> host_slot2_cold_weights_;
    __nv_bfloat16* d_slot2_cold_weights_ = nullptr;
    RuntimeLoRASlotDesc* d_slot2_cold_slots_ = nullptr;
    int loaded_cold_slot2_idx_ = -1;
    std::vector<RuntimeLoRASlotDesc> scratch_slot2_cold_table_;

    bool mask_reserved_992_995_ = true;
    bool shexp_hoist_ = true;
    bool routed_down_hoist_ = true;  // NEFON_PREFILL_HOIST_ROUTED_DOWN
    bool sb_hoist_dense_ffn_ = false; // NEFON_SB_HOIST_DENSE_FFN (default 0)
    bool sb_hoist_wo_ = false;        // NEFON_SB_HOIST_WO (default 0)
    // Wave-114 C: NEFON_PREFILL_2048_PACK=1 (default 0) relocates the (chunk, SB)-scaled Step-5
    // activation I/O {d_streams_hi/lo, d_mixed, d_sc_in, d_ffn_in, d_sublayer_y, d_moe_in/out} into
    // ONE outside-arena cudaMalloc when the requested (chunk, SB) does not fit in-arena, so
    // chunk=2048/SB=4096 coexists with 14,848/14,848 resident experts at arena<=22,700 MiB.
    bool   prefill_pack_enabled_ = false;        // NEFON_PREFILL_2048_PACK
    bool   prefill_pack_hint_ = false;           // hot-tier arming: cudaMemGetInfo says the pack fits
    bool   prefill_pack_engaged_ = false;        // Step 5: pack allocated and buffers carved from it
    size_t prefill_pack_min_free_bytes_ = 1150ULL << 20; // NEFON_PREFILL_2048_PACK_MIN_FREE_MIB
    size_t prefill_pack_bytes_ = 0;              // real bytes outside the arena (0 when not engaged)
    void*  prefill_pack_base_ = nullptr;         // cudaMalloc base (released in release_prefill_pack())
    size_t prefill_pack_free_at_alloc_ = 0;      // cudaMemGetInfo free measured right before the pack
    bool decode_fp8_multi_ = true;   // NEFON_DECODE_FP8_MULTI
    bool decode_f23_fusion_ = false; // NEFON_DECODE_F23_FUSION (default 0)
    bool moe_w2_epilogue_ = false;   // NEFON_MOE_W2_EPILOGUE (default 0)
    bool disable_sb_kv_prefetch_fix_ = false;
    bool disable_session_checksum_ = false;
    bool session_atomic_delta_ = false;
    // Only the unmodified live continuation of this committed generation may append.
    struct SessionCursor {
        std::string path;
        uint64_t generation = 0, count = 0;
        int pos = -1, mtp_pos = 0;
        Hash128 base_hash{};
    } session_cursor_;
    StaticGpuArena arena_;
    NemoChonkMoePool moe_pool_;

    cudaStream_t stream_ = nullptr;
    cudaStream_t kv_stage_stream_ = nullptr;
    cudaEvent_t ev_kv_stage_start_ = nullptr;
    cudaEvent_t ev_kv_stage_done_ = nullptr;
    // Wave-80 P2-B: dedicated events for async p1c_vram_single idx_k slab prefetch on kv_stage_stream_.
    cudaEvent_t ev_idx_slab_start_ = nullptr;
    cudaEvent_t ev_idx_slab_done_ = nullptr;
    // Wave-100 P04 (Wall #3B): lazy-created non-blocking SDMA0 double-buffer Key-Outer prefetch.
    cudaStream_t sdma_prefetch_stream_ = nullptr;
    cudaEvent_t ev_sdma_pf_start_[2] = {nullptr, nullptr};
    cudaEvent_t ev_sdma_pf_done_[2] = {nullptr, nullptr};
    uint8_t* d_sdma_pf_buf_[2] = {nullptr, nullptr};
    size_t sdma_pf_buf_bytes_[2] = {0, 0};
    bool sdma_pf_inflight_[2] = {false, false};
    bool sdma_pf_start_recorded_[2] = {false, false};
    int sdma_pf_owner_idx_o_[2] = {-1, -1};
    int sdma_pf_owner_dsa_qo_[2] = {-1, -1};
    int sdma_pf_owner_rows_[2] = {0, 0};
    int sdma_pf_active_slot_ = -1;
    void ensure_sdma_prefetch_stream();
    void destroy_sdma_prefetch_resources() noexcept;
    void schedule_sdma_key_outer_prefetch(int next_idx_o, int next_dsa_qo, int base_past, int next_m);
    void wait_consume_sdma_key_outer_prefetch(int idx_o, int qo);
    void release_sdma_prefetch_slot(int slot);
    bool moe_shexp_parallel_dag_ = false;
    cudaStream_t shexp_stream_ = nullptr;
    std::vector<cudaEvent_t> ev_shexp_fork_;
    std::vector<cudaEvent_t> ev_shexp_join_;
    bool moe_verify_overlap_ = false;
    cudaStream_t moe_verify_stream_ = nullptr;
    std::vector<cudaEvent_t> ev_moe_router_done_;
    std::vector<cudaEvent_t> ev_moe_done_;
    __nv_bfloat16* d_shexp_scratch_bf16_ = nullptr;
    size_t shexp_scratch_bf16_elems_ = 0;
    float* d_shexp_lora_tmp_ = nullptr;
    int shexp_lora_tmp_rank_ = 0;
    float* d_shexp_routed_out_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    bool initialized_ = false;
    int max_seq_len_ = 0;
    int max_batch_slots_ = 1;
    int slot_suffix_cap_ = 4096;
    bool batch_slab_mode_ = false;
    bool w49a_batch_decode_ = false;
    int slot_slab_cap_ = 0;
    int slot_hot_vram_cap_ = 0;
    int pageable_slot_cap_ = 0;
    bool batch_hugepage_and_unlock_ = false;
    int batch_max_slot_tokens_ = batch_unlock::kLegacySlotCapTokens;
    int batch_unlocked_slot_cap_ = 0;
    bool batch_hugepage_partition_ok_ = false;
    uint64_t batch_multislot_host_spills_ = 0;
    uint64_t batch_spill_backpressure_count_ = 0;
    uint64_t w49a_last_batch_reserve_bytes_ = 0;
    uint64_t w49a_last_arena_slack_bytes_ = 0;
    bool batch_exact_suffix_merge_ = false;
    size_t kv_row_offset_ = 0;
    int kv_row_cap_ = 0;
    inline bool w49a_batch_hot_active() const noexcept {
        return w49a_batch_decode_ && !batch_slab_mode_ &&
               max_batch_slots_ >= 2 && max_batch_slots_ <= w78_t3a::kW49aBatchMaxSlots &&
               longctx_pageable_8m_active_ && hot_vram_tier_active_ &&
               hot_vram_tier_tokens_ > 0 && slot_hot_vram_cap_ > 0 &&
               d_dsa_idx_k_hot_ != nullptr && d_dsa_kv_hot_ != nullptr &&
               d_dsa_idx_k_cache_ == d_dsa_idx_k_hot_ && d_dsa_kv_cache_ == d_dsa_kv_hot_ &&
               !dsa_idx_is_host_;
    }
    // Wave-108-A live P0 fix: once W49A multi-slot hot tier spills into disjoint 2-MiB host partitions,
    // keep B=4 batching active (eliminates non_batch_reason=pageable_8m_no_nonslab_batch after >16K/65K spill!).
    inline bool w49a_batch_spilled_host_active() const noexcept {
        return w49a_batch_decode_ && !batch_slab_mode_ &&
               max_batch_slots_ >= 2 && max_batch_slots_ <= w78_t3a::kW49aBatchMaxSlots &&
               longctx_pageable_8m_active_ && !hot_vram_tier_active_ && hot_vram_tier_spilled_ &&
               batch_host_2mib_spill_ready() &&
               h_dsa_kv_pageable_ != nullptr && h_dsa_idx_k_pageable_ != nullptr &&
               h_batch_pkt_ != nullptr && d_batch_pkt_ != nullptr;
    }
    inline bool w49a_batch_disjoint_active() const noexcept {
        return w49a_batch_hot_active() || w49a_batch_spilled_host_active();
    }
    inline int batch_active_slot_phys_stride() const noexcept {
        if (batch_slab_mode_) return slot_slab_cap_;
        if (w49a_batch_hot_active()) return slot_hot_vram_cap_;
        if (w49a_batch_spilled_host_active()) return pageable_slot_cap_;
        return slot_suffix_cap_;
    }
    BatchDecodePacket* h_batch_pkt_ = nullptr;
    BatchDecodePacket* d_batch_pkt_ = nullptr;
    uint8_t batch_slot_phase_[MAX_BATCH_SLOTS] = {};
    // Wave-23 Breakthrough A: Batch-MTP buffers allocated strictly OUTSIDE arena_ (.mslot v3 safe).
    int batch_mtp_max_k_ = 0;
    int batch_mtp_max_spec_m_ = 0;
    int batch_gdp_delta_max_drafts_ = 0;
    bool batch_gdp_delta_use_wy_alias_ = false;
    bool active_batch_gdp_delta_active_ = false;
    size_t batch_gdp_delta_layer_bytes_ = 0;
    size_t batch_gdp_delta_kn_off_ = 0;
    size_t batch_gdp_delta_dv_off_ = 0;
    size_t batch_gdp_delta_g_off_ = 0;
    size_t batch_gdp_delta_qkv_off_ = 0;
    float* d_batch_last_trunk_hidden_ = nullptr;  // [max_batch_slots_, H]
    float* d_batch_mtp_hidden_ = nullptr;         // [max_batch_slots_, H]
    float* d_batch_mtp_x_ = nullptr;              // [max_batch_slots_, H]
    float* d_batch_mtp_res_ = nullptr;            // [max_batch_slots_, H]
    float* d_batch_mtp_normed_ = nullptr;         // [max_batch_slots_, H]
    float* d_batch_mtp_sc_in_ = nullptr;          // [max_batch_slots_, H]
    float* d_batch_mtp_cat_ = nullptr;            // [MAX_BATCH_SPEC_M, 2 * H]
    int32_t* d_batch_draft_toks_ = nullptr;       // [MAX_BATCH_SLOTS]
    int32_t* h_batch_draft_toks_ = nullptr;       // [MAX_BATCH_SLOTS] pinned
    float* d_batch_draft_probs_ = nullptr;        // [MAX_BATCH_SLOTS]
    float* h_batch_draft_probs_ = nullptr;        // [MAX_BATCH_SLOTS] pinned
    int32_t* d_batch_row_gather_ids_ = nullptr;   // [MAX_BATCH_SLOTS]
    int32_t* h_batch_row_gather_ids_ = nullptr;   // [MAX_BATCH_SLOTS] pinned
    BatchMtpDraftCtrl* d_batch_mtp_ctrl_ = nullptr; // graph-captured draft chain state
    BatchMtpDraftCtrl* h_batch_mtp_ctrl_ = nullptr; // pinned
    float* d_batch_ban_saved_ = nullptr;          // [MAX_BATCH_SPEC_M][2] banned logits kept for logprobs
    float* d_batch_lp_raw_logits_ = nullptr;      // lazily allocated unbiased logits for logprobs with user bias
    // Allocated outside arena_ ONLY when batch_mtp_max_spec_m_ > verify_buf_rows_.
    float* d_batch_verify_logits_ = nullptr;
    float* d_batch_verify_hiddens_ = nullptr;
    float* d_batch_argmax_stage_vals_ = nullptr;
    int32_t* d_batch_argmax_stage_idx_ = nullptr;
    int32_t* d_batch_argmax_ = nullptr;
    int32_t* h_batch_verify_argmax_ = nullptr;
    GpuSampleRowOut* d_batch_sample_out_ = nullptr;
    GpuSampleRowOut* h_batch_sample_out_ = nullptr;
    TopKLogprobRowOut* d_batch_verify_topk_lp_ = nullptr;
    TopKLogprobRowOut* h_batch_verify_topk_lp_ = nullptr;
    int32_t* d_batch_verify_lp_tgt_ids_ = nullptr;
    int max_chunk_ = 512;
    int moe_super_batch_ = 0;
    int cur_pos_ = 0;
    std::atomic<int> cur_pos_atomic_{0};
    void set_cur_pos(int p) noexcept {
        if (fastloop_window_.pos >= 0) fastloop_window_.pos = -1;
        if (p < session_cursor_.pos) session_cursor_.pos = -1;
        cur_pos_ = p;
        cur_pos_atomic_.store(p, std::memory_order_relaxed);
    }
    int mtp_kv_pos_ = 0;
    // Wave-110 C: when >0, populate_mtp_kv_batch() writes the prefill's MTP KV/IdxK rows into
    // the isolated-DIG slot ring [base, base + cap) instead of the solo ring layout (pos % mtp_kv_cap_).
    int mtp_populate_slice_base_ = 0;
    int mtp_populate_slice_cap_ = 0;
    int mtp_dig_window_ = 0;
    int mtp_dig_sink_ = 0;
    int mtp_idx_cap_ = 0;
    int mtp_kv_cap_ = 0;
    bool mtp_kv_outside_arena_ = false;
    size_t mtp_kv_alloc_bytes_ = 0;
    bool mtp_idx_outside_arena_ = false;
    size_t mtp_idx_alloc_bytes_ = 0;
    int mtp_window_tokens_ = 0;
    bool mtp_window_batch_ = false;
    uint64_t mtp_window_gen_ = 0;
    uint64_t batch_mtp_window_gen_ = 0;
    int batch_mtp_prefix_len_ = -1;
    int batch_mtp_suffix_valid_[MAX_BATCH_SLOTS] = {};
    bool batch_mtp_isolated_ = false; // NEFON_BATCH_MTP_ISOLATED (default 0)
    batch_mtp_iso::BatchMtpSlotStateManager batch_mtp_slots_{};
    int mtp_kv_logical_pos_ = 0;
    int mtp_kv_valid_begin_ = 0;
    bool mtp_window_draft_blocked_ = false;
    int32_t* d_mtp_idx_pos_ = nullptr; // [MAX_SPEC_K + 3]: [0..K] ring write, [K+1] score pos, [K+2] valid_floor_pos (P1-3)
    int32_t mtp_dig_valid_floor_pos_ = 0;  // Logical floor for cleared DIG-MTP ring after restore/load (0 = full history valid)
    void set_mtp_dig_valid_floor(int floor_pos) noexcept;
    int mtp_draft_k_ = 3;
    int verify_k_max_ = 3;
    int runtime_max_spec_k_ = DEFAULT_MAX_SPEC_K;
    int verify_buf_rows_ = MIN_VERIFY_BUF_ROWS;
    bool lm_head_654_active_ = false;
    bool lm_head_654_fused_argmax_ = false;
    lm_head_654::Tiered654LmHeadRuntime lm_head_654_rt_;
    // Direct M654 device slabs (avoids redundant rt_.d_logits_/d_h_ and duplicate w_output_ upload).
    lm_head_654::Tiered654Header m654_header_{};
    uint32_t* d_m654_w6_ = nullptr;
    uint32_t* d_m654_w5_ = nullptr;
    uint32_t* d_m654_w4_ = nullptr;
    float*    d_m654_row_sc_ = nullptr;
    uint32_t* d_m654_inv_perm_ = nullptr;
    uint64_t  m654_device_bytes_ = 0u;
    float*    d_mtp_draft_logits_ = nullptr; // [vocab] -inf outside Tier-0 (NEFON_LM_HEAD_654_DRAFT_TOP6)
    // Wave-88 T1: MTP-DiagSplit (+6 KiB F16 on disk -> 12 KiB F32 outside StaticGpuArena, .mslot-safe)
    bool      mtp_diagsplit_active_ = false;
    float*    d_mtp_diag_h_ = nullptr;
    uint64_t  mtp_diagsplit_device_bytes_ = 0u;
    // Core v7 W19-C07 L3-resident 16K draft head (cudaMalloc outside arena; fail-closed opt-in)
    bool      draft_head_16k_active_ = false;
    void*     d_dh16_weights_ = nullptr;
    float*    d_dh16_row_scale_ = nullptr;
    uint32_t* d_dh16_local_to_global_ = nullptr;
    int       dh16_format_code_ = -1;
    int       dh16_draft_vocab_ = 0;
    uint64_t  dh16_device_bytes_ = 0u;
    // W11-3 Blocker 5: opt-in INT8 LoRA Stage-2 runtime manager + DP-MTP Tree policy
    bool lora_int8_device_enabled_ = false;
    RuntimeLoRAManager rt_lora_;
    bool dp_mtp_tree_enabled_ = false;
    bool dh16_tree2_enabled_ = false;
    dh16_tree2::Dh16Tree2Config dh16_tree2_cfg_{};
    dh16_tree2::TreeVerifyMeta active_tree_meta_{};
    dh16_tree2::Dh16Top2 last_draft_top2_{};
    int32_t* d_dh16_top2_tok2_ = nullptr;
    float*   d_dh16_top2_prob2_ = nullptr;
    int32_t* h_dh16_top2_tok2_ = nullptr;
    float*   h_dh16_top2_prob2_ = nullptr;
    // Wave-96: NEFON_SPECDEPTH_EXACT_ENTROPY (default 0; 32 B outside arena only when enabled).
    bool     specdepth_exact_entropy_ = false;
    float*   d_dh16_entropy_out_ = nullptr;
    float*   h_dh16_entropy_out_ = nullptr;
    bool     dh16_entropy_mapped_ = false;
    dp_tree::DpMtpTreePolicy dp_mtp_tree_policy_{};
    // R12-2 / W14-4 Pre-Flight 4M/8M Unpinned DDR5 Router (NEFON_LONGCTX_PAGEABLE_8M=1)
    bool longctx_pageable_8m_active_ = false;
    LazyChunkedKvPool lazy_kv_pool_{};
    LazyChunkedKvPool lazy_idx_pool_{};
    size_t pageable_kv_stage_bytes_ = 0;
    size_t pageable_idx_stage_bytes_ = 0;
    uint8_t* h_dsa_kv_pageable_ = nullptr;       // mmap+THP unpinned DDR5 (0 B pinned!)
    size_t dsa_kv_pageable_bytes_ = 0;
    uint8_t* h_dsa_idx_k_pageable_ = nullptr;    // mmap+THP unpinned DDR5 (0 B pinned!)
    size_t dsa_idx_k_pageable_bytes_ = 0;
    uint8_t* h_pageable_kv_bounce_ = nullptr;    // <= 16 MiB pinned staging bounce
    uint8_t* d_pageable_kv_bounce_ = nullptr;    // mapped device view of h_pageable_kv_bounce_
    size_t pageable_kv_bounce_bytes_ = 0;
    int pageable_kv_bounce_rows_ = 0;
    uint8_t* h_pageable_idx_bounce_ = nullptr;   // <= 16 MiB pinned staging bounce
    uint8_t* d_pageable_idx_bounce_ = nullptr;   // mapped device view of h_pageable_idx_bounce_
    size_t pageable_idx_bounce_bytes_ = 0;
    int pageable_idx_bounce_rows_ = 0;
    // Wave-49A Item 1: Zero-sync circular pinned append ring (kills 8x/step 1,312 B sync barrier on stride_reuse)
    static constexpr int kPageableAppendRingSlots = 4;
    static constexpr int kPageableAppendMaxM      = 8;
    static constexpr int kPageableAppendMaxLayers = 8;
    struct PageableAppendMeta {
        bool     active      = false;
        bool     has_kv      = false;
        bool     has_idx     = false;
        int      dst_past    = 0;
        int      M           = 0;
        int      idx_o       = -1;
        uint8_t* h_kv_layer  = nullptr;
        uint8_t* h_idx_layer = nullptr;
    };
    uint8_t*     h_kv_append_ring_  = nullptr;
    uint8_t*     d_kv_append_ring_  = nullptr;
    uint8_t*     h_idx_append_ring_ = nullptr;
    uint8_t*     d_idx_append_ring_ = nullptr;
    cudaEvent_t  ev_append_ring_[kPageableAppendRingSlots][kPageableAppendMaxLayers] = {};
    PageableAppendMeta append_ring_meta_[kPageableAppendRingSlots][kPageableAppendMaxLayers] = {};
    uint32_t     append_ring_cursor_[kPageableAppendMaxLayers] = {};
    std::mutex   append_ring_mtx_;
    int          cpu_spin_us_ = 200; // NEFON_8M_CPU_SPIN_US

    void init_pageable_append_ring();
    void release_pageable_append_ring() noexcept;
    void flush_pageable_append_slot_locked(int slot, int qo);
    void flush_pageable_append_layer(int qo);
    void flush_all_pageable_append_rings();
    void discard_all_pageable_append_rings() noexcept;

    // Wave-49A Item 4: 2-Tier Hot-VRAM (<=256K) -> Lazy-Spill (4M/8M) Zero-Start-Hit (default 0 opt-in)
    int      hot_vram_tier_tokens_ = 0;
    bool     hot_vram_tier_active_ = false;
    bool     hot_vram_tier_spilled_ = false;
    bool     hot_vram_rearm_pending_ = false;
    bool     dsa_dual_zone_idx_ = true;             // Wave-78 Track 3B D1: NEFON_DSA_DUAL_ZONE_IDX (default 1)
    int      hot_vram_dual_zone_valid_rows_ = 0;    // Strict valid watermark [0..H) mirrored in d_dsa_idx_k_hot_ post-spill
    bool     rqbalsa18_inplace_enabled_ = false;    // Wave-96 T2: NEFON_DSA_RQBALSA18_INPLACE_2M (default 0)
    bool     rqbalsa18_morphed_ = false;            // true iff d_dsa_idx_k_hot_ holds 18 B RqBalsa18Row sketches
    int      rqbalsa18_cap_tokens_ = 0;             // (hot_vram_tier_tokens_ * 72) / 18 = 4 * hot_vram_tier_tokens_
    std::vector<int32_t> rqbalsa18_layer_valid_rows_; // per-indexer-layer valid sketch watermark [0..V)
    void reset_rqbalsa18_state() noexcept;
    bool maybe_morph_hot_to_rqbalsa18(int n_rows);
    bool try_launch_rqbalsa18_decode_idx(
        const uint8_t* idx_k_cache, int idx_o, int past_len, const int32_t* d_pos,
        int M, int idx_h, int idx_d, bool dsa_read_only, bool uniform_prefix_len,
        bool dsa_sparse_mode, bool idx_native, size_t scores_buf_bytes,
        const int32_t* d_early_stop);
    bool     dsa_mqa_cpu_avx512_explicit_ = false;
    uint8_t* d_dsa_idx_k_hot_ = nullptr;
    uint8_t* h_dsa_kv_hot_ = nullptr;
    uint8_t* d_dsa_kv_hot_ = nullptr;
    size_t   dsa_kv_hot_layer_bytes_ = 0;
    size_t   dsa_idx_k_hot_layer_bytes_ = 0;
    size_t   dsa_kv_pageable_layer_bytes_ = 0;
    size_t   dsa_idx_k_pageable_layer_bytes_ = 0;
    uint64_t hot_tier_spill_count_ = 0;
    double   hot_tier_last_spill_ms_ = 0.0;
    // W108-E (P0-4): Host-side V4 m=1 -> m=2/m=3 top-K reuse stash for unpinned pageable_8m CPU path.
    bool                 v4_m2_cpu_topk_valid_ = false;
    int                  v4_m2_cpu_stash_qo_ = -1;
    int                  v4_m2_cpu_stash_m_ = 0;
    int                  v4_m2_cpu_stash_past_len_ = -1;
    int                  v4_m2_cpu_stash_topk_cap_ = 0;
    std::vector<int32_t> h_v4_m2_cpu_topk_;
    std::vector<int32_t> h_v4_m2_cpu_counts_;

    bool local_spill_step(int past, int m) const noexcept {
        return longctx_w108h::local_spill_step(past, m, hot_vram_tier_tokens_,
            hot_vram_tier_spilled_ && pageable_8m_runtime_active(),
            batch_slab_mode_ || active_batch_num_slots_ > 1 || in_guest_mode_ || kv_row_offset_ != 0,
            pro7_remote(past + m));
    }
    int local_idx_bucket(int past, int m) const noexcept;
    bool snapshot_m1_allowed(int steps) const noexcept;
    inline bool pageable_8m_runtime_active() const noexcept {
        return longctx_pageable_8m_active_ && !hot_vram_tier_active_;
    }
    inline bool cpu_mqa_runtime_active() const noexcept {
        if (kv_native_pool_active() && idx_native_pool_active() && !dsa_mqa_cpu_avx512_explicit_) {
            return false;
        }
        return dsa_mqa_cpu_avx512_ && (pageable_8m_runtime_active() || dsa_mqa_cpu_avx512_explicit_);
    }
    inline int dsa_active_row_cap() const noexcept {
        return hot_vram_tier_active_ ? hot_vram_tier_tokens_ : max_seq_len_;
    }
    // Native-Linux pack / B: copy of the DSA KV in the idle super-batch scratch. While it is active,
    // dsa_kv_is_host_ is false and dsa_kv_layer_dev() points into VRAM.
    // Native-Linux pack / H: scratch of the routed projections in passes of up to 8 rows, see init_moe_branch_scratch().
    __nv_bfloat16* d_moe_branch_scratch_ = nullptr;
    void init_moe_branch_scratch();
    void release_prefill_pack() noexcept; // Wave-114 C: cudaFree the NEFON_PREFILL_2048_PACK block
    // Wave-114 C: Step-5 dims snapshot from cfg_ (pure; callable at hot-tier arming and Step 5).
    hf::nemochonk::w114::Step5Dims w114_step5_dims() const noexcept;
    __nv_bfloat16* routed_scratch(int M) const noexcept {
        const int cap_m = hf::nemochonk::w111::b4_m16_splitk_enabled() ? hf::nemochonk::w111::kB4TurboMaxM : 8;
        return (d_moe_branch_scratch_ != nullptr && M <= cap_m) ? d_moe_branch_scratch_ : d_scratch_bf16_;
    }
    // Wave-106 Track 9 / Wave-111 Track A: disjoint small-pass (M<=8, or M<=16 under NEFON_B4_M16_SPLITK=1)
    // scratch slice inside d_scratch_bf16_[0..36 MiB), strictly below pool_ws ([end - 32 MiB, end - 16 MiB)).
    // Falls back to d_scratch_bf16_ when flag is off.
    __nv_bfloat16* trunk_scratch(hf::any_order::TrunkScratchSlot slot, int M) const noexcept {
        const int cap_m = hf::nemochonk::w111::b4_m16_splitk_enabled() ? hf::nemochonk::w111::kB4TurboMaxM : 8;
        if (!hf::any_order::trunk_scratch_narrow_enabled() ||
            d_moe_branch_scratch_ == nullptr || d_scratch_bf16_ == nullptr ||
            kv_prefetch_active_ || M < 1 || M > cap_m) {
            return d_scratch_bf16_;
        }
        const size_t off = hf::any_order::trunk_scratch_slot_offset(slot);
        const size_t need = off + hf::any_order::trunk_scratch_slot_bytes(slot);
        if (need > scratch_bf16_elems_ * sizeof(__nv_bfloat16)) return d_scratch_bf16_;
        const uintptr_t sc_addr = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
        const uintptr_t moe_addr = reinterpret_cast<uintptr_t>(d_moe_branch_scratch_);
        constexpr size_t kPoolPart = 16ULL << 20;
        if (moe_addr < sc_addr + kPoolPart || need > (moe_addr - kPoolPart) - sc_addr) return d_scratch_bf16_;
        return reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(d_scratch_bf16_) + off);
    }
    KvScratchMirror kv_mirror_;
    int kv_mirror_keep_rows_ = 0;
    bool kv_mirror_solo_b4_ = false;
    // Wave-110 Track D: last reason the VRAM KV mirror was refused for a pass (/health telemetry).
    KvScratchMirror::StepBlocker kv_mirror_last_step_blocker_ = KvScratchMirror::StepBlocker::Disabled;
    uint8_t* d_kv_mirror_extra_ = nullptr;
    uint8_t* dsa_kv_layer_dev(int qo) const noexcept {
        return kv_mirror_.active() ? kv_mirror_.layer(qo) : d_dsa_kv_cache_ + dsa_kv_layer_off(size_t(qo));
    }
    bool kv_mirror_has_other_active_slot() const noexcept {
        if (!w49a_batch_decode_ || max_batch_slots_ <= 1) return false;
        for (int s = 1; s < max_batch_slots_ && s < MAX_BATCH_SLOTS; ++s) {
            if (batch_slot_phase_[s] != 0u) return true;
        }
        return false;
    }
    static size_t kv_mirror_extra_bytes();
    void init_kv_scratch_mirror(int m_wide);
    void kv_mirror_step(int past_len, int M);
    void kv_mirror_release(bool scratch_lost);

    // Native-Linux pack / F + Wave-75 (NEFON_KV_NATIVE_PIN + NEFON_IDX_NATIVE_PIN):
    // Driver-allocated noncoherent mapped pools readable & writable directly by the GPU up to 8M.
    // Wave-79: opt-in HugePagePinnedPool (NEFON_KV_HUGEPAGE_PIN=1) for 2-MiB PDB0 MTYPE_NC pools.
    hf::nemochonk::hugepage_pin::HugePagePinnedPool kv_native_hugepage_pool_;
    hf::nemochonk::hugepage_pin::HugePagePinnedPool idx_native_hugepage_pool_;
    hf::nemochonk::hugepage_pin::HugePagePinnedPool hot_kv_hugepage_pool_; // Wave-81: 2-MiB MADV_HUGEPAGE pool for h_dsa_kv_hot_
    uint8_t* d_dsa_kv_pageable_ = nullptr;      // device address of h_dsa_kv_pageable_, nullptr = unpinned mmap
    uint8_t* d_dsa_idx_k_pageable_ = nullptr;   // device address of h_dsa_idx_k_pageable_, nullptr = unpinned mmap
    bool kv_native_noncoherent_ = false;        // actual flag granted by hipHostMalloc for KV pool
    bool idx_native_noncoherent_ = false;       // actual flag granted by hipHostMalloc for idx pool
    bool hot_kv_noncoherent_ = false;           // actual flag granted by hipHostMalloc for h_dsa_kv_hot_
    bool hot_kv_aliases_pageable_ = false;      // Wave-81: h_dsa_kv_hot_ zero-copy aliases kv_native_hugepage_pool_ (kv_8m)
    bool kv_native_writes_pending_ = false;     // GPU stored KV rows CPU has not waited for yet
    bool idx_native_writes_pending_ = false;    // GPU stored idx rows CPU has not waited for yet
    // Wave-75 P1-C: outside-arena VRAM idx slab (default 72 MiB = 1M single-shot, 0 evicted experts).
    // Wave-78 Track 3B D2: opt-in NEFON_DSA_SID64_DECODE=1 carves GpuSid64 + AnchorDelta-Sub15 inside d_vram_idx_slab_.
    // Wave-80 P2-B: residency tag + async kv_stage_stream_ prefetch + optional post-spill hot-tier alias.
    uint8_t* d_vram_idx_slab_ = nullptr;
    size_t vram_idx_slab_bytes_ = 0;
    size_t vram_idx_slab_prefill_bytes_ = 0;
    int vram_idx_slab_single_rows_ = 0;         // total rows fitting in one full prefill slab shot
    int vram_idx_slab_mib_ = 0;
    bool p1c_vram_single_cache_enabled_ = true;       // NEFON_P1C_VRAM_SINGLE_CACHE (default 1)
    bool p1c_idx_slab_async_prefetch_enabled_ = true; // NEFON_P1C_IDX_ASYNC_PREFETCH (default 1)
    bool p1c_idx_slab_hot_alias_enabled_ = false;     // NEFON_IDX_VRAM_SLAB_HOT_ALIAS (default 0)
    bool dsa_auto_unique_stage_ = true;               // NEFON_DSA_AUTO_UNIQUE_STAGE (default 1)
    bool w51_ladder_async_ = true;                    // NEFON_PREFIX_LADDER_ASYNC (default 1)
    bool prefix_snap_async_short_ = false;            // Wave-108: NEFON_PREFIX_SNAP_ASYNC_SHORT (default 0)
    int  prefix_snap_async_short_max_ = 1024;         // Wave-108: NEFON_PREFIX_SNAP_ASYNC_SHORT_MAX (default 1024)
    int p1c_slab_owner_idx_o_ = -1;
    int p1c_slab_owner_rows_ = 0;
    uint64_t p1c_slab_owner_row_offset_ = 0;
    uint64_t p1c_slab_gen_ = 0;
    bool p1c_slab_prefetch_inflight_ = false;
    int p1c_slab_prefetch_idx_o_ = -1;
    int p1c_slab_prefetch_rows_ = 0;
    uint64_t p1c_slab_prefetch_row_offset_ = 0;
    std::thread deferred_ladder_thread_;
    std::atomic<bool> deferred_ladder_active_{false};
    int deferred_ladder_end_pos_ = 0;
    int decode_ckpt_pending_from_ = -1;  // Wave-114 P0 #2: postponed Decode checkpoint start (-1 = none)
    std::thread pro7_upload_thread_;  // Wave-106: Pro VII stream-prefill upload worker (joined by pro7_join_upload)
    double prefix_save_drain_ms_ = 0.0;  // Wave-106: GPU drain time inside save_prefix_boundaries (telemetry split)
    void invalidate_p1c_vram_slab_tag(bool wait_inflight = true) noexcept;
    bool resolve_p1c_vram_slab_target(
        uint8_t*& out_ptr, size_t& out_bytes, int& out_single_rows, bool& out_is_hot_alias) const noexcept;
    bool dsa_sid64_decode_ = false;             // NEFON_DSA_SID64_DECODE (default 0 opt-in)
    bool dsa_sid64_prefill_eager_ = false;      // NEFON_DSA_SID64_PREFILL_EAGER (default 0: fall back to dz_eager on prefill tail)
    bool dsa_sid64_diag_ = false;               // NEFON_DSA_SID64_DIAG (default 0: zero-overhead opt-in diag dump)
    bool dsa_sid64_box64_decode_ = false;       // NEFON_DSA_SID64_BOX64_DECODE (default 0: exact Box64 136 B/blk decode bounds)
    bool sid64_active_ = false;
    bool sid64_box64_active() const noexcept {
        return sid64_active_ && dsa_sid64_box64_decode_;
    }
    void sid64_resolve_box64_targets(
        int idx_o, uint8_t*& out_mm, void*& out_meta8, bool& out_using_prefill_buf) const noexcept;
    void diag_dump_sid64_step(
        const char* tag, int idx_o, int past_len, int M, int topk, int hpe,
        const float* d_tau, const Sid64LayerCtrl* d_ctrl) const noexcept;
    bool sid64_rollback_pending_ = false;
    uint32_t sid64_rollback_pending_mask_ = 0u; // Wave-83 S1: per-layer rollback reset bits
    bool sid64_prefill_is_final_chunk_ = false;
    bool sid64_layer_needs_reset(int idx_o) const noexcept {
        if (idx_o >= 0 && idx_o < 32) {
            return (sid64_rollback_pending_mask_ & (1u << static_cast<uint32_t>(idx_o))) != 0u;
        }
        return sid64_rollback_pending_;
    }
    void clear_sid64_layer_rollback(int idx_o) noexcept {
        if (idx_o >= 0 && idx_o < 32) {
            sid64_rollback_pending_mask_ &= ~(1u << static_cast<uint32_t>(idx_o));
            sid64_rollback_pending_ = (sid64_rollback_pending_mask_ != 0u);
        }
    }
    void set_all_sid64_rollback_pending(int num_layers) noexcept {
        if (num_layers <= 0) {
            sid64_rollback_pending_mask_ = 0u;
            sid64_rollback_pending_ = false;
            return;
        }
        sid64_rollback_pending_mask_ = (num_layers >= 32)
            ? 0xFFFFFFFFu
            : ((1u << static_cast<uint32_t>(num_layers)) - 1u);
        sid64_rollback_pending_ = true;
    }
    w78_t3b::Sid64SlabPlan sid64_plan_{};
    std::vector<int32_t> sid64_host_built_blocks_;
    bool mflashkv_gpu_requested_ = false;       // NEFON_MFLASHKV_GPU (default 0 opt-in)
    bool hot_plus_mflash_slab_ = false;         // Wave-96: NEFON_HOT_PLUS_MFLASH_SLAB (default 0 opt-in)
    bool w96_mall_color_opt_ = false;           // Wave-96: NEFON_W96_MALL_COLOR_OPT (default 0 opt-in)
    bool prefill_wideres_mall_tile_ = false;    // Wave-98: NEFON_PREFILL_WIDERES_MALL_TILE (default 0 opt-in)
    bool prefill_w100_walls_ = false;           // Wave-100 P04: NEFON_PREFILL_W100_WALLS (default 0 opt-in)
    size_t last_expert_reserve_bytes_ = 0;      // Wave-109 Track D: exact Step-4B expert reserve subtracted in Step-5 W100 planner
    bool prefill_sdma_key_outer_ = false;       // Wave-100 P04: NEFON_PREFILL_SDMA_KEY_OUTER (default 0 opt-in)
    int  prefill_wss_moe_k_ = 0;                // Wave-100 P04: NEFON_PREFILL_WSS_MOE_K (0=off, 6..9=active)
    int  prefill_prompt_len_for_pwss_ = 0;      // >0 strictly during eval_prefill prompt passes (0 in decode)
    bool mflashkv_gpu_enabled_ = false;
    bool mflashkv_gpu_dirty_from_prefill_ = false;
    bool mflashkv_nope_fas_gpu_requested_ = false; // NEFON_MFLASHKV_NOPE_FAS_GPU (default 0 opt-in)
    bool mflashkv_nope_fas_gpu_active_ = false;
    float* d_mflashkv_nope_fas_u_ = nullptr;       // [num_dsa_layers, 256] FP32 (8 KiB outside arena)
    size_t mflashkv_nope_fas_u_bytes_ = 0;
    hf::nemochonk::mflashkv_gpu::MFlashKvGpuSlab mflashkv_gpu_slab_{};

    int8_t* sid64_centroids_layer(int idx_o) const noexcept {
        return (sid64_active_ && d_vram_idx_slab_ && idx_o >= 0 && idx_o < sid64_plan_.num_layers)
            ? reinterpret_cast<int8_t*>(d_vram_idx_slab_ + sid64_plan_.centroids_off +
                                        size_t(idx_o) * sid64_plan_.centroids_layer_stride)
            : nullptr;
    }
    Sid64Meta8* sid64_meta8_layer(int idx_o) const noexcept {
        return (sid64_active_ && d_vram_idx_slab_ && idx_o >= 0 && idx_o < sid64_plan_.num_layers)
            ? reinterpret_cast<Sid64Meta8*>(d_vram_idx_slab_ + sid64_plan_.meta8_off +
                                            size_t(idx_o) * sid64_plan_.meta8_layer_stride)
            : nullptr;
    }
    uint16_t* sid64_anc_bmax_layer(int idx_o) const noexcept {
        return (sid64_active_ && d_vram_idx_slab_ && idx_o >= 0 && idx_o < sid64_plan_.num_layers)
            ? reinterpret_cast<uint16_t*>(d_vram_idx_slab_ + sid64_plan_.anc_bmax_off +
                                          size_t(idx_o) * sid64_plan_.anc_bmax_layer_stride)
            : nullptr;
    }
    Sid64AnchorQ* sid64_anc_q_layer(int idx_o) const noexcept {
        return (sid64_active_ && d_vram_idx_slab_ && idx_o >= 0 && idx_o < sid64_plan_.num_layers)
            ? reinterpret_cast<Sid64AnchorQ*>(d_vram_idx_slab_ + sid64_plan_.anc_q_off +
                                              size_t(idx_o) * sid64_plan_.anc_q_layer_stride)
            : nullptr;
    }
    int32_t* sid64_prev_topk_layer(int idx_o) const noexcept {
        return (sid64_active_ && d_vram_idx_slab_ && idx_o >= 0 && idx_o < sid64_plan_.num_layers)
            ? reinterpret_cast<int32_t*>(d_vram_idx_slab_ + sid64_plan_.prev_topk_off +
                                         size_t(idx_o) * sid64_plan_.prev_topk_layer_stride)
            : nullptr;
    }
    Sid64LayerCtrl* sid64_ctrl_layer(int idx_o) const noexcept {
        return (sid64_active_ && d_vram_idx_slab_ && idx_o >= 0 && idx_o < sid64_plan_.num_layers)
            ? reinterpret_cast<Sid64LayerCtrl*>(d_vram_idx_slab_ + sid64_plan_.ctrl_off +
                                                size_t(idx_o) * sid64_plan_.ctrl_layer_stride)
            : nullptr;
    }
    int32_t* sid64_active_blocks_ptr() const noexcept {
        return (sid64_active_ && d_vram_idx_slab_)
            ? reinterpret_cast<int32_t*>(d_vram_idx_slab_ + sid64_plan_.active_blocks_off)
            : nullptr;
    }
    float* sid64_warm_tau_ptr() const noexcept {
        return (sid64_active_ && d_vram_idx_slab_)
            ? reinterpret_cast<float*>(d_vram_idx_slab_ + sid64_plan_.warm_tau_off)
            : nullptr;
    }
    void reset_sid64_state() noexcept;
    void clamp_sid64_for_rollback(int target_pos, bool defer_device_clamp) noexcept;
    void ensure_sid64_built_for_decode(int cur_pos);
    void sid64_note_decode_built(int end_pos) noexcept;

    // Wave-80 Pillar 3: opt-in NEFON_DSA_PREFILL_SID64_SPARSE (0=off, 1=Mode-A + Mode-B).
    int                   dsa_prefill_sid64_sparse_ = 0;
    int                   w80_num_layers_ = 0;
    int                   w80_max_blocks_ = 0;
    int                   w80_max_slabs_ = 0;
    int                   w80_tile_cap_ = 0;
    int                   w80_tau_cap_m_ = 0;
    int8_t*               d_w80_sid64_cent_ = nullptr;
    Sid64Meta8*           d_w80_sid64_meta_ = nullptr;
    Sid64LayerCtrl*       d_w80_sid64_ctrl_ = nullptr;
    int8_t*               d_w80_super_cent_ = nullptr;
    Sid64Meta8*           d_w80_super_meta_ = nullptr;
    uint32_t*             d_w80_slab_orig_base_ = nullptr;
    uint8_t*              d_w80_slab_mask_ = nullptr;
    float*                d_w80_prefill_tau_ = nullptr;
    int32_t*              d_w80_tile_active_blocks_ = nullptr;
    int32_t*              d_w80_tile_active_count_ = nullptr;
    int32_t*              d_w80_overflow_flag_ = nullptr;
    std::vector<int32_t>  w80_sid64_built_blocks_;
    std::vector<int32_t>  w80_super_built_slabs_;
    std::vector<uint8_t>  h_w80_slab_mask_;
    std::vector<uint32_t> h_w80_slab_orig_base_;
    std::vector<int32_t>  h_w80_tile_active_count_;
    std::vector<int32_t>  w80_mode_a_bypass_until_pos_;
    std::vector<int32_t>  w80_mode_a_probe_done_pos_;
    int                   w80_mode_a_min_skip_pct_ = w78_t3a::kW80ModeAMinSkipPct;
    bool                  w80_mode_a_logged_ = false;
    bool                  w80_mode_a_bypass_logged_ = false;
    bool                  w80_mode_b_logged_ = false;
    bool                  w80_hot_alias_logged_ = false;

    void init_w80_prefill_sid64_buffers();
    void release_w80_prefill_sid64_buffers() noexcept;
    void reset_w80_prefill_sid64_state() noexcept;
    bool ensure_w80_sid64_and_super_built(
        const uint8_t* idx_k_cache,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int total_pos,
        int8_t*& out_cent,
        Sid64Meta8*& out_meta,
        int8_t*& out_super_cent,
        Sid64Meta8*& out_super_meta,
        int& out_built_blocks);
    bool build_w80_prefill_sid64_mode_a(
        const uint8_t* idx_k_cache,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int M,
        int total_pos,
        size_t score_buf_bytes,
        DsaSidPruneView& out_view);
    bool run_w80_prefill_sid64_mode_b(
        const uint8_t* idx_k_cache,
        const uint8_t* h_idx_l,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int M,
        int total_pos,
        float* score_buf,
        size_t score_buf_bytes,
        bool skip_dsa_prefill_sync);

    // Wave-85 Track 6: opt-in NEFON_DSA_PREFILL_BOX64 & NEFON_PREFILL_GPU_PINNED_KV_GATHER (default 0).
    int                   dsa_prefill_box64_ = 0;
    bool                  prefill_gpu_pinned_kv_gather_ = false;
    bool                  prefill_gpu_pinned_kv_gather_logged_ = false;
    bool                  prefill_gpu_pinned_kv_gather_fallback_logged_ = false;
    bool                  prefill_linear_kv_stage_ = true;       // Wave-109 Track D: NEFON_PREFILL_LINEAR_KV_STAGE (default 1)
    bool                  prefill_linear_kv_stage_logged_ = false;
    bool                  prefill_linear_idx_stage_ = true;       // Wave-110 Track D: NEFON_PREFILL_LINEAR_IDX_STAGE (default 1)
    bool                  prefill_linear_idx_stage_logged_ = false;
    // Wave-108H: Long-Context Zero-Collapse state (0 B extra VRAM).
    bool                  w49a_native_pin_coexist_ = true;
    bool                  w117_b4_spill_gpu_idx_ = false;   // Wave-117 A: NEFON_B4_SPILL_GPU_IDX (default OFF)
    uint64_t              w117_b4_spill_gpu_idx_steps_ = 0;
    uint64_t              w117_b4_spill_gpu_idx_fallbacks_ = 0;
    // Wave-123-E (Astra Rank A+B, both default OFF): NEFON_B4_LOCAL_TOPK_REUSE lets the read-only V4
    // micro-passes reuse the m=1 top-K on a batch packet unless the Pro VII multi-slot RPC would really
    // fire (idle sidecar no longer forces 24 -> 8 PCIe index scans per deep round); the m=1 stash is
    // validated against the identical packet (b4_stash_record_*). NEFON_B4_ACTIVE_LEN_SCAN_GRID hands
    // the live scan length instead of the physical slot cap to the stream-index partitioner.
    bool                  b4_local_topk_reuse_ = false;
    bool                  b4_active_len_grid_  = false;
    // Wave-143-C (default OFF): NEFON_B4_V4_COMPACT_PRO7_UNLOCK lifts the W125-B1 Pro-VII multi-slot
    // veto in b4_step_compaction_eligible() WITHOUT requiring NEFON_B4_LOCAL_TOPK_REUSE, by making the
    // m=1 top-K reuse opt-in effective inside a compacted pass only. Sound because a compacted pass is
    // dsa_read_only, b4_packet_will_use_pro7_route() is forced false while b4_pair_compact_.active, and
    // the only remote multi-slot RPC requires !v4_m2_reuse_topk_here (see
    // nemochonk_w143_c_elastic12_v4compact_gdp.hpp for the [C] proof).
    bool                  b4_v4_compact_pro7_unlock_ = false;
    // Wave-143-C (default OFF): NEFON_B4_GDP_FULLOCC_EARLY_STOP routes the M=9..16 decay+beta pair to
    // the early-stop-capable full-occupancy kernel instead of falling back to the 3-CTA legacy path.
    bool                  b4_gdp_fullocc_early_stop_ = false;
    bool b4_pkt_indexer_enabled_ = false;
    int b4_pkt_partitions_ = 0; // scoped to forward_batch_verify, zero selects legacy
    int b4_pkt_max_slot_rows_ = 0; // scoped to forward_batch_verify, [1..5]
    std::atomic<uint64_t> b4_pkt_indexer_calls_{0};
    std::atomic<uint64_t> b4_pkt_indexer_fallbacks_{0};
    std::atomic<uint64_t> b4_pkt_indexer_perm_collapsed_{0};
    bool b4_pkt_sampler_enabled_ = false;
    std::atomic<uint64_t> b4_pkt_sampler_calls_{0};
    std::atomic<uint64_t> b4_pkt_sampler_fallbacks_{0};
    bool b4_pkt_sampler_row_bans_enabled_ = false;
    std::atomic<uint64_t> b4_pkt_sampler_row_bans_steps_{0};
    hf::nemochonk::w128b::B4RowSampleParam* h_b4_row_sample_params_ = nullptr;
    hf::nemochonk::w128b::B4RowSampleParam* d_b4_row_sample_params_ = nullptr;
    int                   b4_pcie_min_ctas_ = 0;
    bool                  b4_graph_bias_fix_ = false;
    hf::nemochonk::w123::B4TopkStashRecord v4_m2_stash_pkt_{};
    std::atomic<uint64_t> b4_topk_reuse_hits_{0};
    std::atomic<uint64_t> b4_topk_reuse_veto_pro7_{0};
    std::atomic<uint64_t> b4_topk_reuse_veto_mismatch_{0};
    std::atomic<uint64_t> b4_idx_scans_m1_{0};
    std::atomic<uint64_t> b4_idx_scans_m2m3_{0};
    bool                  w123_b4_spilled_verify_graph_ = false;   // Wave-123 F: NEFON_B4_SPILLED_VERIFY_GRAPH (default OFF)
    bool b4_sb_short256_ = false, b4_sb_dual_fuse_ = false;
    bool                  b4_sb_per_row_decensor_enabled_ = false; // Wave-125 C: NEFON_B4_SB_PER_ROW_DECENSOR (default OFF)
    bool                  b4_spill_graph_churn_fix_ = false;       // Wave-125 C: NEFON_B4_SPILL_GRAPH_CHURN_FIX (default OFF)
    bool                  b4_graph_collapse_slot_mask_ = false;    // Wave-133E: NEFON_B4_GRAPH_COLLAPSE_SLOT_MASK (default OFF)
    bool                  b4_graph_key_pkt_collapse_ = false;       // Wave-138-C: NEFON_B4_VERIFY_KEY_PKT_COLLAPSE (default OFF)
    int                   b4_graph_global_cap_ = 0;                // Wave-133E: NEFON_B4_GRAPH_GLOBAL_CAP (0=disabled)
    bool                  b4_pkt_bans_unified_ = false;            // Wave-133E: NEFON_B4_PKT_BANS_UNIFIED (default OFF)
    int                   b4_graph_mem_trim_interval_ = 0;         // Wave-138F: NEFON_B4_GRAPH_MEM_TRIM_INTERVAL (0=OFF)
    int                   b4_graph_reset_min_free_mib_ = 0;        // Wave-138F: NEFON_B4_GRAPH_RESET_MIN_FREE_MIB (0=OFF)
    int                   b4_graph_mem_check_steps_ = 128;         // Wave-138F: NEFON_B4_GRAPH_MEM_CHECK_STEPS
    hf::nemochonk::w138f::GraphMemHealer b4_graph_mem_healer_{};  // Wave-138F: post-sync trim/reset controller (default OFF)
    bool                  b4_graph_heal_full_scope_ = false;       // Wave-140C: NEFON_B4_GRAPH_HEAL_FULL_SCOPE (default OFF)
    int                   seg8m_graph_cache_cap_ = 0;              // Wave-140C: NEFON_SEG8M_GRAPH_CACHE_CAP (0=legacy uncapped)
    std::atomic<uint64_t> seg8m_graph_evictions_{0};               // Wave-140C: bounded seg8m FIFO evictions
    std::atomic<uint64_t> b4_graph_mem_last_reset_recovered_mib_{0}; // Wave-140C: last heal SYSFS recovered MiB
    std::atomic<uint64_t> b4_graph_mem_total_recovered_mib_{0};   // Wave-140C: cumulative SYSFS recovered MiB
    hf::nemochonk::w123::B4SpillGraphInvalidateReason pending_b4_spill_inv_reason_ =
        hf::nemochonk::w123::B4SpillGraphInvalidateReason::Mandatory;
    hf::nemochonk::w123::B4SpillGraphInvariant w123_b4_spill_graph_captured_inv_{};
    hf::nemochonk::w123::B4SpillGraphStats w123_b4_spill_graph_stats_{};
    // Wave-125-A: NEFON_B4_VRAM_BOX64_INDEX (default OFF). 17.00 MiB Box64 (8 DSA layers x 4 slots x
    // 4,096 x 64-token blocks x 136 B = 17,825,792 B) + ~81 KiB scratch, cudaMalloc'd at init ONLY
    // when the flag is "1" (outside the 22,700 MiB arena; NEVER evicts trunk / MTP experts). Flag OFF
    // leaves the legacy linear PCIe scan bit-identical (no allocation, no kernel, no host state).
    bool                  w125_b4_box64_enabled_ = false;
    bool                  w125_b4_box64_alloc_ok_ = false;
    int                   w125_b4_box64_layers_ = 0;
    int                   w125_b4_box64_slots_ = 0;
    int                   w125_b4_box64_max_blocks_ = 0;
    int                   w125_b4_box64_tau_tokens_ = hf::nemochonk::w125::kDefaultTauTokens;
    size_t                w125_b4_box64_bytes_ = 0;
    size_t                w125_b4_box64_box_bytes_ = 0;
    uint8_t*              d_w125_box64_minmax_ = nullptr;   // [layers][slots][max_blocks][128]
    void*                 d_w125_box64_meta_raw_ = nullptr; // Box64Meta8 [layers][slots][max_blocks]
    hf::nemochonk::w125::W125Box64Ctrl* d_w125_box64_ctrl_ = nullptr;  // [layers][slots] watermark words
    void*                 d_w125_box64_scratch_raw_ = nullptr;
    hf::nemochonk::w125::W125Box64Scratch w125_box64_scratch_{};
    std::vector<int32_t>  h_w125_box64_valid_;      // host mirror of valid_full_blocks (always <= device word)
    std::vector<uint8_t>  h_w125_box64_ctrl_dirty_; // deferred H2D push (never inside a graph capture)
    std::atomic<uint64_t> w125_b4_box64_scans_{0};
    std::atomic<uint64_t> w125_b4_box64_fallbacks_{0};
    std::atomic<uint64_t> w125_b4_box64_builds_{0};
    std::atomic<uint64_t> w125_b4_box64_dev_fb_{0};
    std::atomic<uint64_t> w125_b4_box64_fb_overflow_{0};
    std::atomic<uint64_t> w125_b4_box64_fb_bypass_{0};
    std::atomic<uint64_t> w125_b4_box64_fb_toolong_{0};
    std::atomic<uint64_t> w125_b4_box64_dev_scans_{0};
    std::atomic<uint64_t> w125_b4_box64_dev_total_{0};
    std::atomic<uint64_t> w125_b4_box64_dev_active_{0};
    std::chrono::steady_clock::time_point w125_b4_box64_last_poll_{};
    std::atomic<uint64_t> w119_rearm_scrubs_{0};
    // Wave-120 C: >0 while prefill_slot_range()/append_tokens_to_slot() (W49A batch slots) is on the
    // stack; the legacy deferred Hot-VRAM re-arm hook must not fire there (see nemochonk_w120_c_batch_rearm_guard.hpp).
    int                   batch_slot_prefill_depth_ = 0;
    bool                  slot_range_active_ = false;
    std::atomic<uint64_t> w120_rearm_hook_suppressed_{0};
    // Wave-120 C opt-in diagnostic (NEFON_W120_SLOT_PARTITION_PROBE=1, default OFF): after each slot
    // prefill log CPU checksums of that slot's pageable rows on both sides of slot_hot_vram_cap_.
    bool                  w120_slot_partition_probe_ = false;
    int                   w120_slot_partition_probe_span_ = 0;
    void w120_slot_partition_probe(int slot, int start_tok, int end_tok) noexcept;
    // Scope guard: >0 while a W49A batch slot prefill (prefill_slot_range / append_tokens_to_slot) is on the stack.
    using BatchSlotPrefillScope = slot_prefix::Scope;
    BatchPrefixStats batch_prefix_;
    bool slot_prefix_compatible(int slot, int count) const;
    void transfer_slot_block(int slot, int stride, int b, uint8_t* payload, bool restore);
    // Wave-120 C: deferred Hot-VRAM re-arm decision for forward_chunk() / forward_prefill_superbatch().
    // Solo requests behave exactly as at cf400f4 (w110c::should_rearm_hot_vram_now); inside a W49A batch
    // slot prefill the hook never fires: the runner's admission already chose the tier and
    // prefill_slot_range() derived kv_row_offset_ from the stride of the tier active on entry.
    bool deferred_rearm_hook_now(int target_tokens) noexcept {
        const hf::nemochonk::w120c::RearmHookInput in{
            hot_vram_rearm_pending_, hot_vram_tier_active_, target_tokens, hot_vram_tier_tokens_,
            w49a_batch_decode_, max_batch_slots_, batch_slot_prefill_depth_};
        if (hf::nemochonk::w120c::batch_slot_prefill_active(in) &&
            hf::nemochonk::w120c::solo_rearm_wants(in)) {
            w120_rearm_hook_suppressed_.fetch_add(1, std::memory_order_relaxed);
        }
        return hf::nemochonk::w120c::rearm_hook_fires(in);
    }
    bool                  p1c_auto_hot_alias_with_remirror_ = true;
    bool                  p1c_hot_alias_env_forced_off_ = false;
    bool                  p1c_hot_alias_dirtied_dual_zone_ = false;
    int                   pro7_native_auto_min_pos_ = longctx_w108h::kDefaultPro7NativeWholeGraphFloor;
    uint64_t              forward_chunk_seq_id_ = 0;
    struct Pro7V4M1QueryStash {
        uint64_t seq_id = 0;
        int past_len = -1;
        int m = 0;
        std::vector<float> q_idx;
        std::vector<float> w_proj;
    };
    std::array<Pro7V4M1QueryStash, 8> pro7_v4_m1_q_stash_{};
    void maybe_remirror_dual_zone_before_decode(int M);
    int                   w85_box64_num_layers_ = 0;
    int                   w85_box64_max_blocks_ = 0;
    int                   w85_box64_max_slabs_ = 0;
    int                   w85_box64_tile_cap_ = 0;
    int                   w85_box64_tau_cap_m_ = 0;
    uint8_t*              d_w85_box64_minmax_ = nullptr;
    void*                 d_w85_box64_meta8_ = nullptr;
    uint32_t*             d_w85_box64_slab_orig_base_ = nullptr;
    uint8_t*              d_w85_box64_slab_mask_ = nullptr;
    float*                d_w85_box64_tau_ = nullptr;
    int32_t*              d_w85_box64_tile_active_blocks_ = nullptr;
    int32_t*              d_w85_box64_tile_active_count_ = nullptr;
    int32_t*              d_w85_box64_overflow_flag_ = nullptr;
    std::vector<int32_t>  w85_box64_built_blocks_;
    std::vector<uint8_t>  h_w85_box64_slab_mask_;
    std::vector<uint32_t> h_w85_box64_slab_orig_base_;
    std::vector<int32_t>  h_w85_box64_tile_active_count_;
    std::vector<int32_t>  w85_box64_bypass_until_pos_;
    std::vector<int32_t>  w85_box64_probe_done_pos_;
    // W108-F: Pinned host probe buffers + per-layer events (0 blocking cudaStreamSynchronize).
    int32_t*              h_w85_box64_pinned_tile_active_count_ = nullptr;
    uint8_t*              h_w85_box64_pinned_slab_mask_ = nullptr;
    std::vector<int32_t>  h_w85_box64_probe_tile_cap_;
    std::vector<cudaEvent_t> ev_w85_box64_mode_a_;
    std::vector<cudaEvent_t> ev_w85_box64_slab_;
    std::vector<uint8_t>  w85_box64_mode_a_inflight_;
    std::vector<uint64_t> w85_box64_mode_a_probe_gen_;
    std::vector<int32_t>  w85_box64_mode_a_probe_pos_;
    std::vector<int32_t>  w85_box64_mode_a_probe_tiles_;
    std::vector<int64_t>  w85_box64_mode_a_probe_possible_;
    std::vector<uint8_t>  w85_box64_slab_inflight_;
    std::vector<uint64_t> w85_box64_slab_probe_gen_;
    std::vector<int32_t>  w85_box64_slab_probe_pos_;
    std::vector<int32_t>  w85_box64_slab_probe_slabs_;
    std::vector<uint32_t> w85_box64_slab_probe_vslab_rows_;
    std::vector<uint8_t>  w85_box64_slab_confirmed_;
    uint64_t              w85_box64_state_gen_ = 1ULL;
    bool                  w85_box64_mode_a_logged_ = false;
    bool                  w85_box64_mode_a_bypass_logged_ = false;
    bool                  w85_box64_mode_b_logged_ = false;
    bool                  w85_box64_mode_b_bypass_logged_ = false;
    bool                  w85_box64_ring_logged_ = false;
    // Wave-96 T4: opt-in Super4096-VRAM (<= 16 MiB @ 8M) 2-level coarse indexer (default OFF).
    bool                  dsa_super4096_8m_enabled_ = false;
    int                   w85_box64_alloc_max_tokens_ = 0;
    super4096_8m::Super4096Summary* d_super4096_8m_summaries_ = nullptr;
    size_t                super4096_8m_vram_bytes_ = 0;

    void init_w85_prefill_box64_buffers();
    void release_w85_prefill_box64_buffers() noexcept;
    void reset_w85_prefill_box64_state() noexcept;
    void poll_w85_box64_mode_a_probe(int idx_o) noexcept;
    void poll_w85_box64_slab_probe(int idx_o) noexcept;
    bool ensure_w85_box64_built(
        const uint8_t* idx_k_cache,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int total_pos,
        int& out_built_blocks);
    bool build_w85_prefill_box64_mode_a(
        const uint8_t* idx_k_cache,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int M,
        int total_pos,
        size_t score_buf_bytes,
        DsaSidPruneView& out_view);
    bool run_w85_prefill_box64_mode_b(
        const uint8_t* idx_k_cache,
        const uint8_t* h_idx_l,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int M,
        int total_pos,
        float* score_buf,
        size_t score_buf_bytes,
        bool skip_dsa_prefill_sync);
    bool build_w85_prefill_box64_slab_mask(
        const uint8_t* idx_k_cache,
        const uint8_t* dz_hot_ptr,
        int dz_hot_prefix_end,
        int idx_o,
        int past_len,
        int M,
        int total_pos,
        int eval_format,
        uint32_t vslab_rows,
        hf::nemochonk::gsk::GskSidPruneResult& out_res);

    bool kv_native_pool_active() const noexcept {
        return d_dsa_kv_pageable_ != nullptr && pageable_8m_runtime_active() &&
               dsa_kv_is_host_ && !batch_slab_mode_;
    }
    bool idx_native_pool_active() const noexcept {
        return d_dsa_idx_k_pageable_ != nullptr && pageable_8m_runtime_active() &&
               dsa_idx_is_host_ && !batch_slab_mode_;
    }
    bool kv_native_rows(int M) const noexcept {
        return kv_native_pool_active() && M >= 1 && (M > 8 || dsa_stride_kv_ < 2);
    }
    bool idx_native_rows(int M) const noexcept {
        return idx_native_pool_active() && M >= 1 && (M > 8 || dsa_stride_kv_ < 2);
    }
    uint8_t* alloc_native_kv_pool(size_t bytes);
    uint8_t* alloc_native_idx_pool(size_t bytes);
    void init_vram_idx_slab();
    void release_vram_idx_slab() noexcept;
    void kv_native_wait();
    void idx_native_wait();
    void native_pools_sync_for_cpu(bool need_kv, bool need_idx);

    void activate_hot_vram_tier_pointers() noexcept;
    void activate_pageable_8m_pointers() noexcept;
    void rearm_hot_vram_tier_from_spilled();
    // Wave-119 A: drop every solo-derived offset-0 cache that reset_sequence() kept for the
    // (now discarded) CoW arena, so a B=4 cohort after a solo >hot turn starts like a fresh boot.
    void scrub_solo_spill_state_for_rearm() noexcept;
    void maybe_spill_hot_tier_to_pageable(int needed_end);
    void spill_hot_tier_to_pageable(int valid_rows);
    void spill_hot_tier_multislot_to_pageable();
    int psr_cap_ = 0;
    int psr_protect_ = 2;
    bool psr_strict_zero_ = false;
    bool psr_mtp_enabled_ = false;
    bool mtp_resident_only_psr_ = false;

    // Host-RAM token embeddings (mmap pointer into st_) + optional zero-copy mapped device view
    const void* tok_emb_ptr_ = nullptr;
    void* tok_emb_reg_ptr_ = nullptr;
    size_t tok_emb_reg_bytes_ = 0;
    void* h_tok_emb_pinned_ = nullptr;
    const void* d_tok_emb_mapped_ = nullptr;
    int tok_emb_dtype_code_ = 0; // 0=BF16, 1=F32, 2=F16
    std::string tok_emb_dtype_;
    bool tok_emb_wide_ = false;
    float* h_emb_buf_ = nullptr; // [max_chunk_, dim or residual_dim] pinned

    // Top-level readout & trunk weights
    float* d_final_read_logit_ = nullptr;
    float* d_final_norm_w_ = nullptr;
    MatrixWeight w_output_{};
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_{};

    // Recurrent GDP states (Zero-Copy State Ring) & DSA KV/Indexer caches
    size_t gdp_state_elems_ = 0;
    size_t gdp_conv_elems_ = 0;
    int gdp_heads_total_ = 0;
    int gdp_ring_slots_ = 1;
    int gdp_ring_slot_ = 0;
    int32_t* d_gdp_ring_slot_ = nullptr; // [1] device scalar for graph-safe Zero-Copy GDP ring
    size_t gdp_state_q_bytes_ = 0;
    size_t gdp_state_s_bytes_ = 0;
    bool statetier_int8_ = false;
    float gdp_decay_shift_ = 0.0f;
    int gdp_cder_mode_ = 0;
    bool gdp_wy_shadow_active_ = false;
    bool gdp_wy_shadow_batch_only_ = false;
    bool gdp_deltalog_enabled_ = false;
    bool gdp_deltalog_batch_enabled_ = false;
    bool gdp_deltalog_active_ = false;
    int gdp_deltalog_max_m_ = 0;
    int gdp_deltalog_max_drafts_ = 0;
    size_t gdp_deltalog_row_elems_ = 0;
    size_t gdp_deltalog_layer_elems_ = 0;
    size_t gdp_deltalog_saved_base_bytes_ = 0;
    float* d_gdp_deltalog_ = nullptr;        // [num_gdp_layers, max_drafts, row_elems] in arena_
    float* d_v4_gdp_deltalog_m0_ = nullptr;  // [kNumL3Pairs, row_elems] via cudaMalloc + RegionTable
    size_t v4_gdp_deltalog_m0_bytes_ = 0;
    size_t v4_gdp_deltalog_saved_bytes_ = 0;
    int gdp_wy_max_m_ = 0;
    int gdp_wy_host_committed_idx_ = 0;
    void* d_gdp_wy_layer_scratch_ = nullptr;
    size_t gdp_wy_layer_scratch_bytes_ = 0;
    GdpWyShadowCommitCacheLayout gdp_wy_commit_layout_{};
    uint8_t* d_gdp_wy_commit_cache_ = nullptr;
    float* d_gdp_wy_qkv_raw_hist_ = nullptr;
    size_t gdp_wy_qkv_raw_stride_elems_ = 0;
    int32_t* d_gdp_wy_committed_idx_ = nullptr;
    int32_t* d_gdp_wy_old_idx_ = nullptr;
    int32_t* d_gdp_wy_accept_count_ = nullptr;
    float* d_gdp_state_ = nullptr;       // [gdp_ring_slots_, gdp_state_elems_]
    float* d_gdp_conv_state_ = nullptr;  // [gdp_ring_slots_, gdp_conv_elems_]

    // Native-Linux pack / D (NEFON_PREFIX_SNAP_INLINE): a prefix snapshot needs the recurrent state at a 256-token boundary.
    // Instead of ending the prefill pass there and running the tail as a second pass, only the GDP recurrence stops at
    // the boundary: its state is copied to a ring slot that is idle during prefill, everything else runs in one pass.
    bool snap_inline_ = false;
    bool snap_saving_ = false;           // save_prefix_boundaries reads snap_slot() and d_snap_trunk_hidden_
    int snap_split_pos_ = -1;            // boundary inside the running pass (absolute position), -1 = none
    float* d_snap_trunk_hidden_ = nullptr;
    bool snap_inline_usable() const noexcept;
    int snap_slot() const noexcept { return (gdp_ring_slot_ + 1) % std::max(1, gdp_ring_slots_); }
    // Rows of a pass [past_len, past_len + M) that lie before the boundary, 0 if the boundary is not inside.
    int snap_split_rows(int past_len, int M) const noexcept {
        return (snap_split_pos_ > past_len && snap_split_pos_ < past_len + M) ? snap_split_pos_ - past_len : 0;
    }
    void copy_gdp_layer_to_snap_slot(float* ssm, size_t ssm_stride, float* conv, size_t conv_stride);
    void copy_snap_trunk_hidden(const float* d_hidden_rows, int first_pos, int rows);
    int8_t* d_gdp_state_q_ = nullptr;
    float* d_gdp_state_s_ = nullptr;

    // Page-BALSA-64 certified 0-FN page indexer (strictly gated on NEFON_DSA_PAGE_BALSA64=1)
    bool page_balsa64_active_ = false;
    bool pb64_prune_consumer_ready_ = false; // Stage-2 hook: enable once active_pages scorer consumer is wired
    int pb64_max_pages_ = 0;
    int pb64_num_layers_ = 0;
    page_balsa64::PageBalsa64Entry* d_pb64_pages_ = nullptr;
    int32_t* d_pb64_active_pages_ = nullptr;
    int32_t* d_pb64_active_count_ = nullptr;
    int32_t* d_pb64_overflow_flag_ = nullptr;
    float* d_pb64_warm_tau_ = nullptr;
    int32_t* d_pb64_tau_active_ = nullptr;
    int32_t* d_pb64_prev_topk_ = nullptr;
    int32_t* d_pb64_prev_counts_ = nullptr;
    int32_t pb64_last_active_count_ = 0;
    int32_t pb64_last_pruned_pages_ = 0;
    uint64_t pb64_prune_calls_ = 0;

    // Wire A: Opt-in Ryzen 7950X3D AVX-512 0-FN SID-Cache CPU Co-Processor Indexer (NEFON_DSA_IDX_CPU_AVX512=1)
    bool dsa_idx_cpu_avx512_ = false;
    int dsa_idx_cpu_min_pos_ = 131072;
    int dsa_idx_cpu_threads_ = 16;
    std::unique_ptr<avx512_idx::Avx512SidIndexer> avx512_indexer_;
    std::vector<std::vector<avx512_idx::Avx512BlockSummary>> cpu_idx_summaries_;
    std::vector<int32_t> cpu_idx_built_blocks_;
    // Wave-115 P0 (BUG 1): W49A spilled B=4 per-(indexer layer, slot) AVX-512 block summaries and
    // built counters for run_avx512_slab_batch_idx() when batch_slab_mode_ = 0. Own storage (capacity
    // reserved once => stable base for the superblock registry); never aliases cpu_idx_summaries_,
    // which the solo/prefill path rebuilds at [0..) for whichever slot it is prefilling.
    std::vector<std::vector<avx512_idx::Avx512BlockSummary>> w115_b4_idx_sums_;
    std::vector<int32_t> w115_b4_idx_built_;
    int32_t w115_b4_idx_blks_per_slot_ = 0;
    void w115_b4_idx_ensure_storage(int32_t blks_per_slot);
    void w115_b4_idx_invalidate_slot(int slot, int32_t keep_rows) noexcept;
    void w115_b4_idx_invalidate_all() noexcept;
    // Wave-125-A: NEFON_B4_VRAM_BOX64_INDEX (default OFF). Allocation / lifecycle, the Wave-115
    // invalidation hooks (lower the per-(layer, slot) watermark), host-driven bulk builds (prefill /
    // restore / append; eager paths only, never inside a graph capture) and the per-run pruned scan.
    void init_w125_b4_vram_box64_buffers();
    void release_w125_b4_vram_box64_buffers() noexcept;
    void reset_w125_b4_vram_box64_state() noexcept;
    void w125_b4_box64_invalidate_slot(int slot, int32_t keep_rows) noexcept;
    void w125_b4_box64_invalidate_all() noexcept;
    void w125_b4_box64_push_ctrl(bool force) noexcept;
    void w125_b4_box64_host_build(int slot, size_t slot_row_base, int start_tok, int end_tok) noexcept;
    void w125_b4_box64_poll_dev_stats() noexcept;
    // Wave-127B: Zero-TTM-Cliff 512/512 MTP residency + N48 Stage-0 router trace helpers.
    void init_w127b_n48_router_trace();
    void init_w127b_mtp_outside_arena();
    void maybe_record_n48_router_logits(
        const float* d_logits,
        int M,
        int E,
        int layer_idx,
        uint32_t root_row_mask,
        bool force_draft) noexcept;
    hf::nemochonk::w127b::MtpOutsideArenaResult w127b_mtp_outside_res_{};
    hf::nemochonk::w127b::N48RouterTraceWriter  n48_router_trace_;
    uint64_t                                    n48_router_trace_step_id_ = 0;
    std::vector<float>                          n48_router_trace_host_buf_;
    // Wave-129A: Elastic XTX GDDR6 VRAM Index Pool for spilled B=4 + MTP-1L-only Top-K Tau/MinK.
    void init_w129a_b4_vram_idx_pool();
    void release_w129a_b4_vram_idx_pool() noexcept;
    void w129a_b4_vram_idx_invalidate_all() noexcept;
    void w129a_b4_vram_idx_invalidate_slot(int slot, int32_t keep_rows) noexcept;
    void w129a_b4_vram_idx_on_multislot_spill();
    void w129a_b4_vram_idx_sync_slot_range(int slot, int start_tok, int end_tok, bool sync_stream = false);
    bool w129a_b4_vram_idx_prepare_step(int M, bool disjoint_slot_mode, bool use_sparse_mqa,
                                        bool step_v4_active, int topk_cap,
                                        bool allow_split_tail = false);
    uint8_t* w129a_b4_vram_idx_layer_ptr(int idx_o) const noexcept;
    bool                                         b4_vram_idx_pool_active_ = false;
    int                                          b4_vram_idx_slot_cap_ = 0;
    int                                          b4_vram_idx_num_slots_ = 0;
    int                                          b4_vram_idx_layer_rows_ = 0;
    size_t                                       b4_vram_idx_layer_bytes_ = 0;
    int                                          b4_vram_idx_hot_layers_ = 0;
    size_t                                       b4_vram_idx_outside_bytes_ = 0;
    size_t                                       b4_vram_idx_total_bytes_ = 0;
    double                                       b4_vram_idx_probe_gbs_ = 0.0;
    uint8_t*                                     d_b4_vram_idx_outside_slab_ = nullptr;
    BatchDecodePacket*                           h_b4_vram_idx_pkt_ = nullptr;
    BatchDecodePacket*                           d_b4_vram_idx_pkt_ = nullptr;
    hf::nemochonk::w129a::B4VramIdxWatermarkTracker b4_vram_idx_tracker_{};
    bool                                         b4_vram_idx_step_active_ = false;
    bool                                         b4_vram_idx_split_tail_enabled_ = false;
    bool                                         b4_vram_idx_split_tail_step_active_ = false;
    int                                          b4_vram_idx_step_m_ = 0;
    std::atomic<uint64_t>                        b4_vram_idx_steps_{0};
    std::atomic<uint64_t>                        b4_vram_idx_host_fallbacks_{0};
    std::atomic<uint64_t>                        b4_vram_idx_catchup_syncs_{0};
    std::atomic<uint64_t>                        b4_vram_idx_pcie_bytes_saved_{0};
    std::atomic<uint64_t>                        b4_vram_idx_split_tail_steps_{0};
    std::atomic<uint64_t>                        b4_vram_idx_split_tail_host_bytes_{0};
    float                                        mtp_only_topk_tau_ = 0.0f;
    int                                          mtp_only_min_k_ = 0;
    bool w125_b4_box64_try_pruned_scan(const float* iq_sb, const float* iw_sb, const uint8_t* slot_idx_ptr,
                                       float* d_scores_scratch, size_t scores_buf_bytes,
                                       int32_t* topk_sb, int32_t* cnt_sb, const int32_t* d_past_len_sb,
                                       int scan_cap, int m_now, int topk_cap, int idx_h, int idx_d, int row_bytes,
                                       int b4_idx_vram, int run_start, int idx_o, int live_scan_len) noexcept;
    float* h_cpu_idx_q_ = nullptr;
    float* h_cpu_idx_w_ = nullptr;
    int32_t* h_cpu_idx_topk_ = nullptr;
    int32_t* h_cpu_idx_count_ = nullptr;
    // W14-4: W14-1 AVX-512 EDEN-K4V2 CPU Sparse MQA (NEFON_DSA_MQA_CPU_AVX512=0/1; auto-ON for 4M/8M unpinned DDR5)
    bool dsa_mqa_cpu_avx512_ = false;
    struct CpuMqaState;
    std::unique_ptr<CpuMqaState> cpu_mqa_state_;
    float* h_cpu_mqa_q_ = nullptr;         // [n_heads * head_dim] pinned
    float* h_cpu_mqa_out_ = nullptr;       // [n_heads * head_dim] pinned
    int32_t* h_cpu_mqa_topk_ = nullptr;    // [dsa_topk] pinned
    int32_t* h_cpu_mqa_count_ = nullptr;   // [1] pinned
    std::vector<int32_t> h_cpu_mqa_dense_ids_;
    std::vector<float> h_cpu_mqa_prefill_q_;
    std::vector<float> h_cpu_mqa_prefill_out_;
    std::vector<float> h_cpu_mqa_prefill_idx_q_;
    std::vector<float> h_cpu_mqa_prefill_idx_w_;
    std::vector<int32_t> h_cpu_mqa_prefill_topk_;
    std::vector<int32_t> h_cpu_mqa_prefill_counts_;
    std::vector<float> h_dsa_per_head_alpha_;

    // Wire B: Opt-in Live GPU SID-Cache 2-stage 0-FN block-skip indexer (NEFON_DSA_SID_GPU=1)
    bool sid_gpu_active_ = false;
    int sid_gpu_block_size_ = 256;
    int sid_gpu_max_blocks_ = 0;
    int sid_gpu_num_layers_ = 0;
    SidBlockSummary288* d_sid_gpu_summaries_ = nullptr;
    int32_t* d_sid_gpu_active_blocks_ = nullptr;
    int32_t* d_sid_gpu_active_count_ = nullptr;
    // Sprint-2C: the two buffers above hold one row per screened 64-query tile.
    // Decode (M == 1) only ever uses row 0, so with
    // NEFON_DSA_PREFILL_SID_PRUNE=0 this stays 1 and the VRAM cost is unchanged.
    int sid_gpu_active_tiles_ = 1;
    bool dsa_prefill_sid_prune_ = false;
    bool dsa_sid_skip_log_ = false;
    bool dsa_sid_skip_logged_ = false;
    std::vector<int32_t> sid_gpu_built_blocks_;

    // Wire C: Opt-in MoE Router-Thermo boot-time folding overlay (NEFON_ROUTER_THERMO_PATH)
    bool router_thermo_active_ = false;
    size_t router_thermo_layers_folded_ = 0;
    size_t router_thermo_experts_folded_ = 0;

    // Wave-89 T5: Opt-in Router-PhantomFold INT8 (NEFON_ROUTER_PHANTOMFOLD_INT8 / NEFON_ROUTER_INT8_PATH)
    bool router_int8_active_ = false;
    size_t router_int8_layers_ = 0;
    size_t router_int8_bytes_ = 0;
    size_t router_int8_saved_bytes_ = 0;

    // Wave-135-A (CONTRACT_12a): load-time frequency-ordered expert+router-column permutation (TVD=0).
    // Default OFF (NEFON_MOE_HOTPERM_HITS_JSON=""). 0 B extra VRAM, 0 kernel changes.
    bool moe_hotperm_active_ = false;
    double moe_hotperm_top32_pct_ = 0.0;
    double moe_hotperm_top64_pct_ = 0.0;
    std::vector<std::vector<int32_t>> moe_hotperm_perm_;     // [moe_layer][new_e] -> old_e
    std::vector<std::vector<int32_t>> moe_hotperm_inv_perm_; // [moe_layer][old_e] -> new_e

    // Wire D: Opt-in .mslot v3 3-LoRA identity-fingerprinted fast boot (NEFON_MSLOT_V3_LORA=1)
    bool mslot_v3_lora_ = false;

    NemoChonkKvMode kv_mode_ = NemoChonkKvMode::FP8;
    bool kv_eden_unbiased_ = false;
    bool dsa_kv_is_host_ = false;
    bool dsa_idx_is_host_ = false;
    bool dsa_prefill_nosync_ = false;
    bool prefill_chunk_graph_enabled_ = false;
    int dsa_host_stage_opt_ = 1; // 0=legacy full-prefix, 1=unique top-K stage, 2=direct zero-copy sparse
    bool idx_int4_ = false;
    bool has_per_head_alpha_ = false;
    int dsa_per_head_alpha_n0_ = 262144;
    float* d_dsa_per_head_alpha_ = nullptr; // [num_dsa_layers * n_heads] when opt-in NEFON_DSA_PER_HEAD_ALPHA active
    bool dsa_dynamic_pos_topk_ = false;
    int dsa_dynamic_k_min_ = 256;
    CoreV6AuditDumper audit_dumper_;
    size_t dsa_kv_row_bytes_ = 0;
    size_t dsa_idx_k_row_bytes_ = 0;
    size_t mtp_idx_k_row_bytes_ = 0;
    size_t dsa_kv_layer_bytes_ = 0;
    size_t dsa_idx_k_layer_bytes_ = 0;
    std::vector<int> blk_indexer_ordinal_; // [num_blocks] -> 0..num_idx-1 or -1
    int num_indexer_layers_ = 0;
    uint8_t* h_dsa_kv_cache_ = nullptr;
    uint8_t* d_dsa_kv_cache_ = nullptr;
    uint8_t* h_dsa_idx_k_cache_ = nullptr;
    uint8_t* d_dsa_idx_k_cache_ = nullptr;

    // MTP KV & Indexer K cache + hidden state
    int mtp_kv_batch_cap_ = 1;
    uint8_t* h_mtp_kv_cache_ = nullptr;
    uint8_t* d_mtp_kv_cache_ = nullptr;
    uint8_t* h_mtp_idx_k_cache_ = nullptr;
    uint8_t* d_mtp_idx_k_cache_ = nullptr;
    float* d_last_trunk_hidden_ = nullptr; // [dim]
    float* d_mtp_hidden_ = nullptr;        // [dim]
    float* d_mtp_cat_ = nullptr;           // [mtp_kv_batch_cap_, 2 * dim]
    float* d_mtp_x_ = nullptr;             // [dim]
    float* d_mtp_res_ = nullptr;           // [dim]
    float* d_mtp_normed_ = nullptr;        // [dim]
    float* d_mtp_sc_in_ = nullptr;         // [dim]
    float* d_verify_hiddens_ = nullptr;    // [MAX_SPEC_K + 1, dim]
    float* h_mtp_emb_buf_ = nullptr;       // [mtp_kv_batch_cap_, dim] pinned host staging for MTP KV prefill/update

    // Activation & GEMM scratch buffers
    bool wide_res_fp24_ = false;
    float* d_streams_ = nullptr;           // [max_chunk_, residual_dim] (FP32 path)
    uint16_t* d_streams_hi_ = nullptr;     // [max_chunk_, residual_dim] (FP24 hi plane: bits 31..16)
    uint8_t*  d_streams_lo_ = nullptr;     // [max_chunk_, residual_dim] (FP24 lo plane: bits 15..8)
    float* d_mixed_ = nullptr;             // [max_chunk_, dim]
    float* d_sc_in_ = nullptr;             // [max_chunk_, dim]
    float* d_ffn_in_ = nullptr;            // [max_chunk_, dim]
    float* d_sublayer_y_ = nullptr;        // [max_chunk_, dim]
    float* d_ffn_inter_ = nullptr;         // [max_chunk_, hidden_dim]
    float* d_shexp_inter_ = nullptr;       // [max_chunk_, sh_ff]
    float* d_shexp_out_ = nullptr;         // [max_chunk_, dim]
    float* d_moe_in_ = nullptr;            // [max_chunk_, moe_latent_dim]
    float* d_moe_out_ = nullptr;           // [max_chunk_, moe_latent_dim]
    float* d_routed_out_ = nullptr;        // [max_chunk_, dim]
    float* d_router_logits_ = nullptr;     // [max_chunk_, moe_num_experts]
    int32_t* d_topk_ids_ = nullptr;        // [max_chunk_, moe_top_k]
    float* d_topk_weights_ = nullptr;      // [max_chunk_, moe_top_k]

    float* d_shared_big_ = nullptr;        // lifetime-disjoint alias pool for qkv/ffn/dsa when !need_gdp_qkv_tmp
    size_t shared_big_elems_ = 0;
    float* d_buf_qkv_ = nullptr;           // [max_chunk_, gdp_qkv_dim]
    float* d_gdp_qkv_tmp_ = nullptr;       // aliased into d_ffn_inter_ (saves 33 MiB) or fallback
    int gdp_qkv_tmp_chunk_ = 0;
    float* d_buf_zgate_ = nullptr;         // [max_chunk_, gdp_v_dim]
    float* d_buf_decay_ = nullptr;         // [max_chunk_, gdp_n_v_heads]
    float* d_buf_beta_ = nullptr;          // [max_chunk_, gdp_n_v_heads * gdp_num_householder]
    float* d_buf_g_ = nullptr;             // [max_chunk_, gdp_n_v_heads]
    float* d_buf_beta_sig_ = nullptr;      // [max_chunk_, gdp_n_v_heads * gdp_num_householder]
    float* d_buf_gdp_out_ = nullptr;       // [max_chunk_, gdp_v_dim]

    float* d_dsa_q_ = nullptr;             // [max_chunk_, q_dim]
    float* d_dsa_k_ = nullptr;             // [max_chunk_, kv_dim]
    float* d_dsa_v_ = nullptr;             // [max_chunk_, kv_dim]
    float* d_dsa_attn_out_ = nullptr;      // [max_chunk_, q_dim]
    float* d_idx_q_in_ = nullptr;          // [max_chunk_, dim]
    float* d_idx_q_ = nullptr;             // [max_chunk_, dsa_n_heads * dsa_head_dim]
    float* d_idx_k_ = nullptr;             // [max_chunk_, dsa_head_dim]
    float* d_idx_w_ = nullptr;             // [max_chunk_, dsa_n_heads]
    float* d_idx_w_scaled_ = nullptr;      // [max_chunk_, dsa_n_heads]
    float* d_idx_scores_ = nullptr;        // [idx_score_rows_, max_seq_len_] (aliased into d_buf_qkv_ when fits)
    int idx_score_rows_ = 0;
    int32_t* d_idx_topk_ = nullptr;        // [max_chunk_, dsa_topk]
    int32_t* d_idx_counts_ = nullptr;      // [max_chunk_]
    // W44-2 NEFON_DSA_INDEX_CACHE_MASK (default 0 = disabled; 0 B when off)
    int dsa_index_cache_mask_ = 0;
    int idx_cache_cap_rows_ = 0;
    int32_t* d_idx_topk_cache_ = nullptr;
    int32_t* d_idx_counts_cache_ = nullptr;
    uint64_t dsa_index_cache_pass_id_ = 0;
    bool dsa_index_cache_valid_ = false;
    uint64_t dsa_index_cache_tag_pass_ = 0;
    int dsa_index_cache_tag_past_ = 0;
    int dsa_index_cache_tag_m_ = 0;
    int dsa_index_cache_tag_topk_ = 0;
    int dsa_index_cache_tag_src_qo_ = -1;
    // Wave-82 P07b: opt-in 1-warp NoPE-DSA pointer-copy OOV rescue & contiguous continuation (0 B VRAM)
    bool dsa_str_pointer_copy_enabled_ = false;
    uint64_t dsa_str_hits_ = 0;
    uint64_t dsa_str_oov_rescues_ = 0;
    uint64_t dsa_str_cont_ext_ = 0;

    float* d_logits_ = nullptr;            // [MAX_SPEC_K + 1, vocab_size]
    float* d_argmax_scratch_ = nullptr;    // max(standard argmax+prob, lm_screen, nanospec)
    float* d_argmax_stage_vals_ = nullptr; // [MAX_SPEC_K + 1, 64] two-stage argmax scratch
    int32_t* d_argmax_stage_idx_ = nullptr;// [MAX_SPEC_K + 1, 64] two-stage argmax scratch
    int32_t* d_argmax_ = nullptr;          // [MAX_SPEC_K + 1]
    uint32_t* d_draft_pairs_ = nullptr;    // [2 * MAX_SPEC_K] packed {int32_t tok, float prob} per draft step
    uint32_t* d_draft_pair_ = nullptr;     // alias to d_draft_pairs_ (step 0 / single-pair helpers)
    int32_t* d_mtp_ctrl_ = nullptr;        // [2] contiguous {last_tok, kv_pos} for single 8B H2D
    int32_t* d_mtp_tok_in_ = nullptr;      // alias to d_mtp_ctrl_[0]
    int32_t* d_mtp_pos_ = nullptr;         // dedicated device scalar kv_pos (alias to d_mtp_ctrl_[1])
    int32_t* h_mtp_ctrl_ = nullptr;        // [2] pinned host {last_tok, kv_pos}
    int32_t* h_mtp_pos_ = nullptr;         // alias to h_mtp_ctrl_[1]
    TurboV3DraftCtrl* d_turbo_v3_ctrl_ = nullptr; // 128B device control block for TurboChip v3
    TurboV3DraftCtrl* h_turbo_v3_ctrl_ = nullptr; // 128B pinned host control block for TurboChip v3
    int32_t* d_dsa_ctrl_ = nullptr;        // [MAX_SPEC_K + 2] contiguous {past_len, tok_0..tok_M-1}
    int32_t* d_dsa_pos_ = nullptr;         // dedicated device scalar past_len (alias to d_dsa_ctrl_[0])
    int32_t* d_dsa_toks_ = nullptr;        // alias to d_dsa_ctrl_[1]
    int32_t* h_dsa_ctrl_ = nullptr;        // [MAX_SPEC_K + 2] pinned host {past_len, tok_0..tok_M-1}
    int32_t* h_dsa_pos_ = nullptr;         // alias to h_dsa_ctrl_[0]
    int32_t* d_mtp_tok_ids_ = nullptr;     // [MAX_SPEC_K + 1] device token IDs for populate_mtp_kv_batch
    int32_t* h_mtp_tok_ids_ = nullptr;     // [MAX_SPEC_K + 1] pinned host token IDs for populate_mtp_kv_batch
    static constexpr int PF_TOK_RING_SLOTS = 4;
    int32_t* h_pf_tok_ids_ring_[PF_TOK_RING_SLOTS] = {};
    cudaEvent_t ev_pf_tok_ids_[PF_TOK_RING_SLOTS] = {};
    int32_t* d_pf_tok_ids_ = nullptr;
    int pf_tok_ids_cap_ = 0;
    int pf_tok_ids_slot_ = 0;
    int32_t* h_verify_argmax_ = nullptr;   // [MAX_SPEC_K + 1] pinned host buffer for zero-stall verify argmax D2H
    uint32_t* h_draft_pairs_ = nullptr;    // [2 * MAX_SPEC_K] pinned host pairs for single D2H readout
    uint32_t* h_draft_pair_ = nullptr;     // alias to h_draft_pairs_
    int32_t* d_sample_draft_ids_ = nullptr;   // [MAX_SPEC_K] device draft IDs for GPU sampler
    int32_t* h_sample_draft_ids_ = nullptr;   // [MAX_SPEC_K] pinned host staging for async H2D (A5)
    GpuSampleRowOut* d_sample_out_ = nullptr; // [MAX_SPEC_K + 1] device output for GPU sampler
    GpuSampleRowOut* h_sample_out_ = nullptr; // [MAX_SPEC_K + 1] pinned host output for GPU sampler
    VerifyRowMaskFill next_row_mask_fill_;    // packet #18 / 3D, see set_next_verify_row_masks()
    uint32_t* h_row_masks_ = nullptr;         // pinned [MAX_SPEC_K + 1][row_mask_stride_]
    uint32_t* d_row_masks_ = nullptr;
    int row_mask_stride_ = 0;
    // Allocated outside arena_ so the .mslot arena layout does not change.
    bool gpu_topk_logprobs_enabled_ = false;  // NEFON_GPU_TOPK_LOGPROBS
    TopKLogprobRowOut* d_verify_topk_lp_ = nullptr; // [verify_buf_rows_]
    TopKLogprobRowOut* h_verify_topk_lp_ = nullptr; // [verify_buf_rows_] pinned
    int32_t* d_verify_lp_tgt_ids_ = nullptr;        // [verify_buf_rows_] emitted token per row
    bool sampled_ingraph_wy_ = false;         // NEFON_SAMPLED_INGRAPH_WY
    bool v4_sampled_ingraph_commit_ = false;  // NEFON_V4_SAMPLED_INGRAPH_COMMIT (Wave-83 Track 2)
    bool dh16_nowait_bias_enabled_ = false;   // NEFON_DH16_NOWAIT_BIAS (Wave-83 Track 2)
    bool b4_studio_turbo_enabled_ = false;    // NEFON_B4_STUDIO_TURBO (Wave-86 T3)
    float batch_nowait_strength_uniform_ = 0.0f; // <0 only when all active batch slots share static nowait_bias
    bool sampler_scratch_warm_ = false;       // sampler scratch must exist before graph capture
    uint64_t* d_sample_row_seeds_ = nullptr;  // [verify_buf_rows_] (the sampler reads one seed per row)
    uint64_t* h_sample_row_seeds_ = nullptr;  // [verify_buf_rows_] pinned
    // Wave-83 Track 2: static device-side hesitation bias table (outside arena_, < 1 KiB total).
    std::vector<int32_t> nowait_bias_ids_host_;
    std::vector<uint16_t> nowait_bias_dh16_ids_host_;
    int32_t*  d_nowait_bias_ids_ = nullptr;
    uint16_t* d_nowait_bias_dh16_ids_ = nullptr;
    int32_t*  d_nowait_bias_count_ = nullptr;
    int32_t*  d_nowait_bias_dh16_count_ = nullptr;
    float*    d_nowait_bias_strength_ = nullptr;
    float*    h_nowait_bias_strength_pinned_ = nullptr;
    float*    d_nowait_bias_row_strength_ = nullptr;         // [MAX_BATCH_SPEC_M], alias of d_nowait_bias_strength_ + 1
    float*    h_nowait_bias_row_strength_pinned_ = nullptr;  // [MAX_BATCH_SPEC_M], alias of h_nowait_bias_strength_pinned_ + 1
    float     nowait_bias_uploaded_strength_ = 0.0f;
    float     nowait_bias_cur_strength_ = 0.0f;
    bool      nowait_bias_buffers_ready_ = false;
    int       active_batch_num_slots_ = 0;
    bool      active_batch_v4_ro_ghost_ = false;
    bool      b4_specdepth_enabled_ = false;
    float     b4_specdepth_h_easy_nats_ = hf::nemochonk::w111::kB4SpecDepthDefaultHEasyNats;
    uint64_t  b4_specdepth_steps_base_ = 0;
    uint64_t  b4_specdepth_steps_v4_ = 0;
    // Wave-136-A: host-side GDP batch-parallel dispatch counters (no per-layer GPU atomics).
    uint64_t  b4_gdp_par_spectral_calls_ = 0;  // batch_parallel calls with spectral anchor armed
    uint64_t  b4_gdp_par_ghost_calls_ = 0;     // batch_parallel calls in V4 RO-ghost mode
    uint64_t  b4_gdp_par_fallbacks_ = 0;       // batch path fell back to serial GDP kernel
    // Wave-115 P1: persistent participation gate + exact reject-reason / worst-H_min telemetry.
    bool      b4_specdepth_allow_persistent_ = false;
    float     b4_specdepth_h_easy_persistent_nats_ = hf::nemochonk::w111::kB4SpecDepthDefaultHEasyNats;
    uint64_t  b4_specdepth_reject_counts_[hf::nemochonk::w111::kB4SpecDepthRejectCount] = {};
    uint64_t  b4_specdepth_h_hist_[hf::nemochonk::w111::kB4SpecDepthHistBuckets] = {};
    uint64_t  b4_specdepth_persistent_steps_ = 0;
    // Wave-126A: exact router root_row_mask for solo (1u) or B>1 packets (including compacted W125-B1 packets).
    uint32_t active_router_root_row_mask(const BatchDecodePacket* d_batch_pkt, int M) const noexcept {
        if (d_batch_pkt == nullptr || h_batch_pkt_ == nullptr || M <= 1) {
            return hf::nemochonk::w126a::kDefaultSoloRootRowMask;
        }
        return hf::nemochonk::w126a::compute_root_row_mask_from_row_k(h_batch_pkt_->row_k_idx, M);
    }
    // ---- Wave-126A: adaptive K=3 (M=16) & batched sparse MTP drafting (default OFF) ----
    bool elastic12_ = false;
    std::atomic<uint64_t> elastic12_steps_{0}, elastic12_k3_{0}, elastic12_k4_{0}, elastic12_rows_{0};
    bool ragged_k4_ = false;
    float ragged_hi_ = 0.88f, ragged_mid_ = 0.78f, ragged_lo_ = 0.35f;
    w127a::History ragged_history_[MAX_BATCH_SLOTS]{};
    std::atomic<uint64_t> ragged_k4_slots_{0}, ragged_k1_slots_{0}, ragged_trims_{0};
    bool      b4_mtp_adaptive_k3_enabled_ = false;
    // ---- Wave-134-C: Zero-Sync draft->verify (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, default OFF) ----
    // draft_mtp_batch sets `pending` on an eligible step (Draft sync skipped); forward_batch_verify
    // consumes it ONLY when called with draft_k == nullptr and validates B/slot_ids/K against it.
    // Any later draft_mtp_batch call clears a stale pending slot (no cross-step leakage).
    struct W134cPendingZeroSync {
        bool active = false;
        int B = 0;
        int K = 0;  // uniform want_k (== chain_k) of the draft step; also max(want_k[b]) for ragged
        int32_t slot_ids[MAX_BATCH_SLOTS] = {};
        int32_t want_k[MAX_BATCH_SLOTS] = {};  // Wave-137-D Fix 2: per-slot want_k (ragged zero-sync)
        bool conf_stop_pending = false; // W136-B: drain conf_stop_slots/full from h_batch_mtp_ctrl_ after sync
    };
    bool b4_zero_sync_dv_enabled_ = false;
    bool b4_zero_sync_dv_splice_on_ = false;
    bool b4_zero_sync_phase_barrier_enabled_ = false; // Wave-137-D Fix 1
    bool b4_zero_sync_ragged_want_k_enabled_ = false; // Wave-137-D Fix 2
    W134cPendingZeroSync w134c_pending_{};
    std::atomic<uint64_t> b4_zero_sync_dv_steps_{0};
    std::atomic<uint64_t> b4_zero_sync_dv_fallbacks_{0};
    std::atomic<uint64_t> b4_zero_sync_dv_syncs_saved_{0};
    // Wave-136-E: per-reason fallback histogram (indexed by w134c::Ineligible). 0 B VRAM.
    std::atomic<uint64_t> b4_zero_sync_dv_reject_counts_[hf::nemochonk::w134c::kIneligibleCount]{};
    // ---- Wave-135-C: Full-Live Zero-Sync (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE, default OFF) ----
    // Effective only with W134-C on: lifts its decensor / per-row-LoRA / SpecSplice fail-closed gates by
    // computing those per-row inputs on device (w134c_pack_verify_draft_pkt_kernel) and replaying the host
    // state after the Verify sync. `w135c_splice_` is the caller-published SpecSplice suffix (see
    // publish_b4_zero_sync_splice_override).
    bool b4_zero_sync_live_phase_enabled_ = false;
    hf::nemochonk::w135c::SpliceOverride w135c_splice_{};
    std::atomic<uint64_t> b4_zero_sync_live_phase_steps_{0};
    std::atomic<uint64_t> b4_zero_sync_splice_merged_slots_{0};
    bool b4_zero_sync_dv_trie_fusion_enabled_ = false;  // W137-B (NEFON_B4_ZERO_SYNC_TRIE_FUSION)
    std::atomic<uint64_t> b4_zero_sync_trie_fused_slots_{0};       // W137-B: slots where trie front was used
    std::atomic<uint64_t> b4_zero_sync_trie_mtp_highconf_skips_{0}; // W137-B: trie candidate blocked by p0 gate
    // Engine-owner-thread helpers (pure reads of the owner state).
    bool w135c_lora_phase_tracking() const noexcept;          // condition of forward_batch_verify's LoRA host loop
    bool w135c_lora_batch_active_root_guaranteed(const int32_t* slot_ids, const int64_t* pending_tokens, int B) const noexcept;
    bool w135c_lora_batch_active_ambiguous(const int32_t* slot_ids, const int64_t* pending_tokens, int B) const noexcept;  // the one non-draft-id-independent lora_batch_active_ corner
    bool w135c_splice_override_ok(const int32_t* slot_ids, int B, const int32_t* want_k) const noexcept;
    float     b4_mtp_k3_prob_tau_ = hf::nemochonk::w126a::kDefaultK3ProbTau;
    uint64_t  b4_mtp_k3_slots_promoted_ = 0;
    uint64_t  b4_mtp_k3_slots_held_k2_ = 0;
    bool      b4_mtp_sparse_batched_enabled_ = false;
    uint64_t  b4_mtp_sparse_batched_calls_ = 0;
    uint64_t  b4_mtp_sparse_batched_fallbacks_ = 0;
    // ---- Wave-136-B Lever 2: device-side conf-stop (NEFON_B4_MTP_CONF_STOP_TAU, default OFF) ----
    float     b4_mtp_conf_stop_tau_ = 0.0f;
    uint64_t  b4_mtp_conf_stop_slots_ = 0;        // slots stopped at K=1 due to p0 < tau
    uint64_t  b4_mtp_conf_stop_full_pass_skips_ = 0; // steps where ALL slots stopped after pass-0
    uint64_t  b4_mtp_conf_stop_steps_ = 0;        // draft steps where >=1 slot conf-stopped at pass-0
    // ---- Wave-125-B1: per-slot SpecDepth + V4 m=2..k active-row compaction (NEFON_B4_PER_ROW_SPECDEPTH, default OFF) ----
    bool      b4_per_row_specdepth_enabled_ = false;
    // ---- Wave-125-B2: DSA K4V2 gather stash across V4 m=1 -> m=2 -> m=3 (NEFON_B4_KV_GATHER_STASH, default OFF) ----
    bool      b4_kv_stash_enabled_ = false;
    uint64_t  b4_specdepth_mixed_steps_ = 0;
    uint64_t  b4_specdepth_rows_saved_ = 0;
    uint64_t  b4_specdepth_nodraft_rescued_ = 0;
    uint64_t  b4_specdepth_compact_fallbacks_ = 0;
    uint64_t  b4_specdepth_slot_reasons_[hf::nemochonk::w125b::kB4SlotReasonCount] = {};
    // ---- Wave-134-D: NoDraft EMA rescue + per-slot hysteresis (default OFF, 0 B extra VRAM) ----
    bool      b4_specdepth_nodraft_ema_enabled_ = false;
    float     b4_specdepth_hysteresis_nats_ = 0.0f;
    float     b4_specdepth_slot_ema_h_[MAX_BATCH_SLOTS] = {};
    bool      b4_specdepth_slot_ema_valid_[MAX_BATCH_SLOTS] = {};
    uint8_t   b4_specdepth_prev_easy_[MAX_BATCH_SLOTS] = {};
    uint64_t  b4_specdepth_nodraft_ema_rescued_ = 0;   // NoDraft slots rescued as Easy by EMA
    uint64_t  b4_specdepth_hysteresis_holds_ = 0;       // slots held Easy by hysteresis band
    void b4_specdepth_reset_slot_ema_(int slot) noexcept {
        if (slot >= 0 && slot < MAX_BATCH_SLOTS) {
            b4_specdepth_slot_ema_h_[slot] = 0.0f;
            b4_specdepth_slot_ema_valid_[slot] = false;
            b4_specdepth_prev_easy_[slot] = 0u;
        }
    }
    void b4_specdepth_reset_all_slot_ema_() noexcept {
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) b4_specdepth_reset_slot_ema_(s);
    }
    void b4_specdepth_update_slot_ema_(int slot, float p0) noexcept {
        if (slot < 0 || slot >= MAX_BATCH_SLOTS) return;
        if (!std::isfinite(p0) || p0 <= 0.0f) return;
        const float clamped = std::clamp(p0, 1e-7f, 1.0f);
        const float h = -std::log(clamped);
        if (!std::isfinite(h) || h < 0.0f) return;
        constexpr float kAlpha = hf::nemochonk::w111::kB4SpecDepthNoDraftEmaAlpha;
        if (!b4_specdepth_slot_ema_valid_[slot]) {
            b4_specdepth_slot_ema_h_[slot] = h;
            b4_specdepth_slot_ema_valid_[slot] = true;
        } else {
            b4_specdepth_slot_ema_h_[slot] = kAlpha * h + (1.0f - kAlpha) * b4_specdepth_slot_ema_h_[slot];
        }
    }
    // ---- Wave-134-D: CONTRACT_06 Self-Cost m=3 skip gate (default OFF, 0 extra lm_head calls) ----
    bool      b4_v4_selfcost_m3_enabled_ = false;
    float     b4_v4_selfcost_tau_ratio_ = 0.50f;
    uint64_t  b4_v4_selfcost_m3_checked_ = 0;
    uint64_t  b4_v4_selfcost_m3_skipped_ = 0;
    float*    d_b4_v4_selfcost_norm_ = nullptr; // [2] e1,e2 scratch (8B) when enabled
    uint64_t  b4_kv_stash_gathers_ = 0;
    uint64_t  b4_kv_stash_reuses_ = 0;
    uint64_t  b4_kv_stash_pcie_bytes_saved_ = 0;
    bool      b4_m1_kv_dedup_enabled_ = false;
    uint64_t  b4_m1_kv_dedup_steps_ = 0;
    uint64_t  b4_m1_kv_dedup_fallbacks_ = 0;
    unsigned long long* d_b4_m1_kv_dedup_hash_ = nullptr; // W138-G v2: 4*4096*8 B = 128 KiB, 0 B arena
    size_t    b4_m1_kv_dedup_hash_bytes_ = 0;
    // Control region carved from the lifetime-dead d_idx_scores_ tail of d_shared_big_ (0 B extra VRAM):
    // row map | compacted BatchDecodePacket | LC-DMoE speed-blob mirror | compacted m=1 top-K stash |
    // compacted pending-m1 FFN planes | K4V2 KV stash (8.00 MiB).
    uint8_t*  b4_ctrl_base_ = nullptr;                       // == reinterpret_cast<uint8_t*>(d_idx_scores_) (tail alias only)
    size_t    b4_ctrl_bytes_ = 0;                            // idx_score_elems * sizeof(float)
    hf::nemochonk::w125b::B4CompactCtrlLayout b4_ctrl_layout_{};
    bool      b4_idx_scores_is_shared_big_tail_ = false;     // false in the need_gdp_qkv_tmp layout (aliases d_buf_qkv_!)
    size_t    b4_shared_big_bytes_ = 0;                      // lifetime-proof inputs (see nemochonk_w125_b_*.hpp)
    size_t    b4_dsa_alias_need_bytes_ = 0;
    hf::nemochonk::w125b::B4PktLayout b4_pkt_layout_{};             // offsetof-based BatchDecodePacket row-array map
    int       b4_kv_stash_rows_cap_ = 0;                     // <= 16
    uint8_t*  d_kv_stash_ = nullptr;                         // b4_ctrl_base_ + b4_ctrl_layout_.off_kv_stash
    bool      b4_kv_stash_layer_valid_ = false;              // host: this layer's m=1 gather ran (capture / eager)
    int       b4_kv_stash_layer_m_ = 0;
    // Per-step compaction context (set by forward_batch_verify, consumed by run_v4_pair_micro_loop).
    bool      b4_compact_step_active_ = false;               // this verify step compacts a MIXED hard set
    uint32_t  b4_compact_step_mask_ = 0;                     // hard slot mask (verify graph key)
    int       b4_compact_step_m_ = 0;                        // full M of the step
    int       b4_compact_step_rows_ = 0;                     // M_hard
    int       b4_compact_step_eff_k_ = 1;                    // eff_k_micro the step will run
    hf::nemochonk::w125b::B4HardRows b4_compact_step_hard_rows_{};
    hf::nemochonk::w125b::B4PktLayout* d_b4_pkt_layout_ = nullptr;
    int32_t* d_b4_hard_rows_ = nullptr;
    int32_t* d_mtp_dig_batch_pos_ = nullptr;
    bool b4_kv_stash_all_m_ = false;
    bool b4_verify_key_slim_ = false;
    bool b4_kv_stash_mixed_ = false;
    int       active_v4_pair_eff_k_micro_ = 1;               // eff_k_micro of the pair loop in progress (W125-B2 trigger)
    // Saved originals of every row-position-indexed pointer swapped during a compacted pair (RAII-style).
    struct B4PairCompactionState {
        bool active = false;
        int M = 0;                 // original M
        int M_hard = 0;
        float* d_mixed = nullptr;
        float* d_sc_in = nullptr;
        uint16_t* streams_hi = nullptr;
        uint8_t* streams_lo = nullptr;
        float* streams = nullptr;
        uint16_t* speed_hk = nullptr;
        float* speed_z1 = nullptr;
        float* speed_r1 = nullptr;
        int32_t* raw_topk = nullptr;
        int32_t* raw_counts = nullptr;
        BatchDecodePacket* d_pkt = nullptr;
        BatchDecodePacket* h_pkt = nullptr;
        const uint8_t* lora_row_flags = nullptr;
        const uint8_t* lora_row_flags_host = nullptr;
        const float* decensor_row_s = nullptr;
        int stash_m = 0;
        bool raw_topk_valid = false;
        hf::nemochonk::w123::B4TopkStashRecord stash_pkt{};
        // Pair-boundary pre-read deferred out of the compacted last pass (done for ALL M rows after scatter).
        const float* next_r1 = nullptr; const float* next_nw1 = nullptr; float* next_out1 = nullptr;
        const float* next_r2 = nullptr; const float* next_nw2 = nullptr; float* next_out2 = nullptr;
    };
    B4PairCompactionState b4_pair_compact_{};
    BatchDecodePacket h_batch_pkt_compact_{};                // host mirror of the compacted packet (capture / eager host logic)
    // Methods (defined in nemochonk_engine.cu).
    // Wave-143-C: the ONE derivation of the isolated slot manager config (Elastic-12 aware). Both
    // configure() sites (ctor and init_pro7_dual_gpu_if_enabled) call this so the per-slot cap can no
    // longer be latched from the pre-promotion batch_mtp_max_k_.
    [[nodiscard]] batch_mtp_iso::BatchMtpSlotStateManager::Config make_batch_mtp_iso_config() const noexcept;
    void b4_setup_ctrl_region(size_t idx_score_bytes, bool idx_scores_is_shared_big_tail,
                              size_t shared_big_bytes, size_t dsa_alias_need_bytes) noexcept;
    [[nodiscard]] bool b4_step_compaction_eligible(int M, int B, int max_row_len = -1) const noexcept;
    [[nodiscard]] bool b4_pair_compaction_eligible(int M, bool pair_graph_on, int eff_m2_mode) const noexcept;
    void b4_pair_compaction_enter(int ps, int M_full, int eff_k_micro);
    void b4_pair_compaction_gather(int ps, const float* pending_upd1, const float* pending_upd2,
                                   int pending_has);
    void b4_pair_compaction_exit();
    // Exception safety: restores every swapped pointer WITHOUT GPU work (used by the scope guard only).
    void b4_pair_compaction_restore() noexcept;
    [[nodiscard]] bool b4_kv_stash_step_eligible(int M, int mqa_splits) const noexcept;
    [[nodiscard]] bool b4_kv_stash_mqa_here(int qo, int idx_o, int M, bool dsa_sparse_mode, int mqa_splits,
                                            bool reuse_here, bool m1_pass, bool batch_native_2mib,
                                            int batch_slot_cap) noexcept;
    void init_nowait_bias_buffers();
    void release_nowait_bias_buffers() noexcept;
    void upload_nowait_bias_strength(float strength) noexcept;
    void upload_nowait_bias_row_strengths(const float* row_vals, int M) noexcept;
    void rebuild_dh16_nowait_local_ids_locked();
    int32_t* d_pen_ids_ = nullptr;
    int32_t* d_pen_counts_ = nullptr;
    int pen_cap_ = 0;
    int32_t* d_bias_ids_ = nullptr;
    float* d_bias_vals_ = nullptr;
    int bias_cap_ = 0;
    float* d_q4_argmax_vals_ = nullptr;    // [q4_trunk_argmax_scratch_elems(vocab_size)] when w_output_.is_q4
    int32_t* d_q4_argmax_idx_ = nullptr;   // [q4_trunk_argmax_scratch_elems(vocab_size)] when w_output_.is_q4
    float* d_q4_argmax_sumexp_ = nullptr;  // [q4_trunk_argmax_scratch_elems(vocab_size)] when w_output_.is_q4
    __nv_bfloat16* d_scratch_bf16_ = nullptr;
    size_t scratch_bf16_elems_ = 0;

    // Confidence-Gated Adaptive MTP thresholds (Feature 1)
    float spec_min_ = 0.30f;
    float spec_chain1_ = 0.85f;
    float spec_chain2_ = 0.70f;
    bool spec_always_d0_ = false;
    float last_draft_prob_ = 1.0f;
    int32_t last_draft_d0_tok_ = -1;
    float last_draft_d0_prob_ = 0.0f;
    int last_logits_rows_ = 0;
    int last_logits_selected_row_ = 0;

    // Adaptive 32K EMA + Prompt-History MTP Draft Shortlist (Feature 2)
    int draft_sl_n_ = 0;                   // 0 = disabled (full vocab), default 32768
    float draft_sl_decay_ = 0.99f;
    bool draft_sl_ready_ = false;
    int draft_sl_since_ = 0;
    int draft_sl_refreshes_ = 0;
    float* d_vocab_ema_ = nullptr;         // [vocab_size] GPU softmax EMA
    int32_t* d_sl_ids_ = nullptr;          // [draft_sl_n_] sorted token IDs (Q4/FP8/BF16)
    int32_t* d_sl_block_ids_ = nullptr;    // [draft_sl_n_ / 128] sorted WHT-128 block IDs (EXL3)
    uint8_t* d_sl_q4_ = nullptr;           // [draft_sl_n_, dim / 2] gathered Q4Sym32 shortlist rows
    uint16_t* d_sl_scales_ = nullptr;      // [draft_sl_n_, dim / 32] gathered Q4Sym32 shortlist scales
    std::vector<float> h_sl_ema_;
    std::vector<int32_t> h_sl_ids_;
    float* h_sl_ema_pinned_ = nullptr;     // [vocab_size] pinned host buffer for zero-bounce EMA D2H
    int32_t* h_sl_ids_pinned_ = nullptr;   // [draft_sl_n_ or num_blocks] pinned host buffer for zero-bounce shortlist H2D
    std::vector<int64_t> last_draft_ids_;

    // Optional Q4Sym32 Dense Trunk (NEFON_NEMOCHONK_Q4_TRUNK=1)
    bool use_q4_trunk_ = false;
    bool use_q4_lm_head_ = false;
    bool has_exl3_backbone_ = false;
    size_t q4_trunk_matrices_ = 0;
    size_t q4_trunk_vram_bytes_ = 0;
    size_t q4_trunk_mxfp8_equiv_bytes_ = 0;

    // Optional LM-Head Screen (MXFP4 2-stage) & MTP NanoSpec Sub-Vocab Head
    NemoChonkLmHeadScreen lm_head_screen_;
    NemoChonkMtpNanoSpec mtp_nanospec_;

    // Optional Runtime Conditional Decensoring (nemochonk_decensor_v1 / prose_pc32_gs_v1)
    DecensorConfig decensor_cfg_;
    DecensorGpuState decensor_gpu_;
    std::string decensor_map_name_;
    double decensor_vram_kib_ = 0.0;
    float decensor_saved_strength_scale_ = 1.0f;
    Hash128 decensor_map_content_hash_{};
    Hash128 active_decensor_hash_{};
    bool decensor_in_think_ = false;
    bool batch_slot_decensor_think_[MAX_BATCH_SLOTS] = {};
    bool batch_slot_v4_skip_[MAX_BATCH_SLOTS] = {};
    int32_t batch_slot_stop_tok_[MAX_BATCH_SLOTS];
    int32_t* d_batch_slot_stop_toks_ = nullptr; // [MAX_BATCH_SLOTS] outside arena_ (Wave-108C)
    int32_t* h_batch_slot_stop_toks_ = nullptr; // [MAX_BATCH_SLOTS] pinned
    bool batch_slot_stop_toks_dirty_ = false;
    const float* active_decensor_row_mode_s_ = nullptr;
    int active_decensor_row_mode_stride_ = 0;
    // Wave-125 C (NEFON_B4_SB_PER_ROW_DECENSOR=1): per-row mode strength staging buffer for
    // forward_prefill_superbatch (allocated outside arena_ only when flag=1 && decensor loaded; 0 B when OFF).
    static constexpr int SB_DECENSOR_RING_SLOTS = 4;
    float* d_sb_decensor_row_mode_s_ = nullptr;
    float* h_sb_decensor_row_mode_ring_[SB_DECENSOR_RING_SLOTS] = {};
    cudaEvent_t ev_sb_decensor_row_mode_[SB_DECENSOR_RING_SLOTS] = {};
    bool sb_decensor_row_mode_event_recorded_[SB_DECENSOR_RING_SLOTS] = {};
    int sb_decensor_row_mode_cap_ = 0;
    int sb_decensor_row_mode_slot_ = 0;
    int64_t think_open_id_ = 34;
    int64_t think_close_id_ = 35;
    void recompute_decensor_hash() noexcept;

    // Host history, logits, and telemetry
    std::vector<int64_t> history_ids_;
    std::vector<float> h_logits_;
    std::vector<float> h_verify_logits_;
    uint64_t m1_graph_launches_ = 0;
    uint64_t shortcut_overlaps_ = 0;
    std::atomic<uint64_t> cached_m1_graphs_{0};
    std::atomic<uint64_t> cached_shortcut_overlaps_{0};
    static NemoChonkMoeStats convert_moe_cache_stats(
        const MoeCacheStats& ms, uint64_t m1_graphs, uint64_t shortcut_overlaps) noexcept;
    uint64_t dsa_prefill_flushes_ = 0;
    int last_prefill_reused_ = 0;
    int last_prefill_common_ = 0;
    int last_prefill_restored_ = 0;
    int last_prefix_first_diff_ = -1;
    const char* last_prefix_miss_reason_ = "none";
    bool last_prefill_ckpt_evicted_ = false;
    bool last_restore_had_evicted_ = false;
    std::string pci_bus_id_;

    // ---- Wave-77B/81: Frontier-1 HSA AQL replay + opt-in Zero-Sync Bridge (NEFON_AQL_REPLAY=0..3, default 0) ----
    aql_wire::Policy aql_{};
    aql_replay::PciBdf aql_target_pci_{}; // the HIP device's BDF; every HSA queue and code object binds to it
    hf::nemochonk::aql2_w81::NefonAqlBridgePage* h_aql_bridge_ = nullptr;
    hf::nemochonk::aql2_w81::NefonAqlBridgePage* d_aql_bridge_ = nullptr;
    hf::nemochonk::aql2_w81::BridgeStreamTracker aql_stream_tracker_{};
    bool aql_bridge_bound_ = false;
    bool aql3_lmhead_mtp_overlap_ = false;
    bool aql_state_poisoned_ = false;
    bool aql_bridge_quarantined_ = false;
    std::vector<AqlSessionPtr> aql_quarantined_sessions_;
    bool aql_last_verify_used_replay_ = false;
    double aql_last_replay_ms_ = 0.0;
    void init_aql_replay();               // env + PCI BDF; logs one line when active
    void init_aql_zerosync_bridge();      // opt-in NEFON_AQL_ZEROSYNC_BRIDGE=1 coherent 4-KiB bridge page
    void release_aql_zerosync_bridge() noexcept;
    bool ptr_in_aql_bridge(const void* p) const noexcept {
        if (!d_aql_bridge_ || !p) return false;
        const uintptr_t base = reinterpret_cast<uintptr_t>(d_aql_bridge_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        return addr >= base && addr < base + sizeof(hf::nemochonk::aql2_w81::NefonAqlBridgePage);
    }
    // Before cudaStreamBeginCapture: a session whose snapshot function packs COV5 kernargs during capture, or null when
    // this graph kind stays on cudaGraphLaunch (plan and snapshot are left untouched then).
    AqlSessionPtr aql_begin_capture(aql_wire::Kind kind, hf::any_order::ExportedGraphPlan* plan,
                                     hf::any_order::KernargSnapshotFn* snapshot_fn);
    // After cudaStreamEndCapture: compiles the exported plan, or logs once and keeps cudaGraphLaunch for this kind.
    // Wave-145-A: returns true iff an AQL session was built AND attached (slot.want_replay() afterwards).
    // With NEFON_B4_AQL2_ZERO_EXEC_LIVE=1 the B=4 BatchDecode caller may run this BEFORE cudaGraphInstantiate and,
    // on true + a validated plan, skip the instantiate entirely (zero hipGraphExec_t VRAM).
    bool aql_end_capture(aql_wire::Kind kind, int m, AqlSessionPtr sess, const hf::any_order::ExportedGraphPlan& plan,
                         aql_wire::Slot<AqlSession>& slot, bool coarse_tail_overlap = false);
    // replay_sync() when the entry has a session (stream_ drained only when dirty/non-bridge), else cudaGraphLaunch.
    // Returns true iff AQL replay executed; a failed replay drops the session and falls back to cudaGraphLaunch.
    // Wave-145-A zero-exec: `exec` may be null when slot.want_replay(). On NotSubmitted with a null exec nothing can
    // be launched: if `eager_fallback` is given it is set true (caller re-runs the body uncaptured) and false is
    // returned; without it the call throws. cudaGraphLaunch(nullptr) is never reached. SubmittedUnknown is
    // unchanged (quarantine + abort, no fallback).
    bool launch_graph_aql(aql_wire::Slot<AqlSession>& slot, cudaGraphExec_t exec, const char* kind,
                          hf::nemochonk::aql2_w81::GraphKind graph_kind = hf::nemochonk::aql2_w81::GraphKind::Verify,
                          bool bridge_active = false,
                          bool caller_needs_h2d = true,
                          bool caller_needs_v4_memset = true,
                          bool caller_needs_d2h = true,
                          bool* eager_fallback = nullptr);
    // Wave-153-A Pillar 1: dedicated synchronous BatchVerify AQL-2 replay helper (0 RAW/WAW hazard).
    bool launch_batch_verify_graph_aql(aql_wire::Slot<AqlSession>& slot, cudaGraphExec_t exec,
                                       bool* out_eager_rerun = nullptr);

    // M=1, MTP & M=2..7 Verify HIP/CUDA Graphs (with fixed-size LRU caches)
    bool use_m1_graphs_ = false;
    bool use_mtp_graphs_ = false;
    bool use_verify_graphs_ = false;
    bool use_graph_cache_ = true;
    bool fuse_graph_ac_ = true;
    bool ingraph_mtp_kv_ = true;
    bool skip_mtp_row0_ = true;
    int mtp_row0_valid_pos_ = -1;
    int64_t mtp_row0_valid_tok_ = -1;
    int vocab_ema_stride_ = 4;
    uint64_t vocab_ema_round_ = 0;
    bool last_verify_ingraph_mtp_kv_ = false;
    bool last_verify_ingraph_greedy_commit_ = false;
    bool last_verify_ingraph_sampled_commit_ = false; // sampler + commit ran inside the verify graph
    bool last_verify_ingraph_sampled_commit_ring_ = false;     // Wave-83 Track 2: ordinary ring in-graph commit
    bool last_verify_ingraph_sampled_commit_deltalog_ = false; // Wave-83 Track 2: DeltaLog in-graph commit
    // Wave-82 P07a: opt-in In-Graph Step-0 MTP Completion (`NEFON_MTP_INGRAPH_STEP0=0`, 0 B extra VRAM)
    bool mtp_ingraph_step0_enabled_ = false;
    bool mtp_ingraph_step0_dice_enabled_ = false;
    bool last_verify_ingraph_step0_ = false;
    bool last_verify_ingraph_step0_from_bridge_ = false;
    float last_verify_ingraph_step0_nowait_strength_ = 0.0f;
    bool last_verify_ingraph_step0_dice_next_seed_ = false;
    uint64_t last_verify_ingraph_step0_next_seed_ = 0ULL;
    uint64_t next_round_dice_seed_ = 0ULL;
    bool next_round_dice_seed_valid_ = false;
    bool ingraph_step0_valid_ = false;
    int32_t ingraph_step0_kv_pos_ = -1;
    int64_t ingraph_step0_tok_in_ = -1;
    int32_t ingraph_step0_tok_out_ = -1;
    float ingraph_step0_prob_ = 0.0f;
    float ingraph_step0_entropy_ = -1.0f;       // Wave-112 Track A: exact DH16 entropy captured with step0
    bool ingraph_step0_entropy_valid_ = false;
    int ingraph_step0_lora_variant_ = -1;
    bool ingraph_step0_use_sl_ = false;
    int ingraph_step0_sl_refreshes_ = -1;
    bool ingraph_step0_dice_16k_ = false;
    float ingraph_step0_dice_temp_ = 0.0f;
    float ingraph_step0_dice_min_p_ = 0.0f;
    bool ingraph_step0_dice_dh16_fix_ = false;
    uint64_t ingraph_step0_dice_seed_ = 0;
    bool ingraph_step0_mask_reserved_ = false;
    int32_t ingraph_step0_banned_tok_ = -1;
    int32_t ingraph_step0_banned_tok2_ = -1;
    float ingraph_step0_nowait_strength_ = 0.0f;
    uint64_t mtp_ingraph_step0_hits_ = 0;
    uint64_t mtp_ingraph_step0_early_exits_ = 0;
    void invalidate_ingraph_step0() noexcept {
        last_verify_ingraph_step0_ = false;
        last_verify_ingraph_step0_from_bridge_ = false;
        last_verify_ingraph_step0_nowait_strength_ = 0.0f;
        last_verify_ingraph_step0_dice_next_seed_ = false;
        last_verify_ingraph_step0_next_seed_ = 0ULL;
        ingraph_step0_valid_ = false;
        ingraph_step0_entropy_ = -1.0f;
        ingraph_step0_entropy_valid_ = false;
    }
    void emit_ingraph_step0_mtp_tail(
        bool sp0, bool h11_0, int spl0, bool use_sl,
        bool dice_16k, const uint64_t* d_dice_seed, float dice_inv_temp,
        float dice_min_p_log, bool dice_dh16_fix, bool nowait_dh16 = false);
    void latch_ingraph_step0_after_verify(
        int n_acc, int64_t next_tok, bool is_sampled, float sample_temp, float sample_min_p,
        uint64_t sample_seed, bool use_sl, int sl_refreshes, bool dice_16k, int lora_var,
        float nowait_strength = 0.0f);
    // O(1) partial verify rollback state (A1 + P1-1)
    bool last_verify_valid_ = false;
    int last_verify_base_pos_ = 0;
    int last_verify_old_ring_slot_ = 0;
    int last_verify_old_mtp_kv_pos_ = 0;
    int last_verify_old_mtp_logical_pos_ = 0;
    int last_verify_old_hashed_blocks_ = 0;
    Hash128 last_verify_old_rolling_hash_{};
    int last_verify_n_acc_ = 0;
    int last_verify_m_ = 0;
    int64_t last_verify_toks_[MAX_SPEC_K + 1] = {};
    uint8_t last_verify_row_phases_[MAX_SPEC_K + 1] = {};
    int last_verify_row_phases_count_ = 0;
    bool last_verify_row_decensor_[MAX_SPEC_K + 1] = {};
    int last_verify_row_decensor_count_ = 0;
    bool gdp_decode_fused_ = true;
    bool gdp_wy_prefill_ = false;
    bool gdp_wy_wmma_c16_ = false;
    bool gdp_wy_fp16_bt16_ = false;
    bool gdp_wy_wmma_bt32_ = false;
    bool gdp_wy_bt32_fused_bf16_ = false;
    bool gdp_qkv_bf16_compact_ = false;
    bool gdp_wy_fp16_qkv_ = false;
    bool gdp_qkv_fp16_compact_ = false;
    size_t gdp_qkv_buf_bytes_ = 0;
    bool dsa_idx_bf16_fused_ = true;
    bool dsa_kv_cross_prefetch_ = true;
    bool kv_prefetch_active_ = false;
    // W51: bulk VRAM stage of the visible K4V2 rows before the prefill sparse-MQA launch.
    std::atomic<uint64_t> dsa_mqa_vram_stage_steps_{0};
    std::atomic<uint64_t> dsa_mqa_vram_stage_bytes_{0};
    int kv_prefetch_qo_ = -1;
    int kv_prefetch_past_len_ = -1;
    int kv_prefetch_m_ = 0;
    uint8_t* kv_prefetch_ptr_ = nullptr;
    size_t kv_prefetch_safe_bottom_ = 0;
    int m1_dsa_graph_regime_ = -1;
    bool m1_dsa_graph_dyn_pos_topk_ = false;
    int m1_dsa_graph_dyn_k_min_ = 256;
    bool m1_gdp_graph_cder_dynamic_ = false;
    std::vector<cudaGraphExec_t> m1_graph_a_; // Shortcut-MoE pre-dispatch
    std::vector<cudaGraphExec_t> m1_graph_b_; // GDP/DSA + FFN/SharedExp + LaunchM1Hits (+ optional next Graph A)
    std::vector<cudaGraphExec_t> m1_graph_c_; // Shortcut-MoE epilogue + fused next wide_res read (+ optional next Graph A)
    cudaGraphExec_t m1_head_logits_graph_ = nullptr;
    int32_t m1_head_logits_graph_banned_tok_ = -2;
    int32_t m1_head_logits_graph_banned_tok2_ = -2;
    cudaGraphExec_t m1_head_argmax_graph_ = nullptr;
    int32_t m1_head_argmax_graph_banned_tok_ = -2;
    int32_t m1_head_argmax_graph_banned_tok2_ = -2;
    M1WholeGraphEntry m1_whole_graph_cache_[2][M1_WHOLE_GRAPH_CACHE_SLOTS] = {};
    uint64_t m1_whole_graph_clock_ = 0;
    MtpDraftGraphEntry mtp_draft_graph_cache_[MTP_DRAFT_GRAPH_CACHE_SLOTS] = {};
    uint64_t mtp_draft_graph_clock_ = 0;
    MtpChainGraphEntry mtp_chain_graph_cache_[MTP_CHAIN_GRAPH_CACHE_SLOTS] = {};
    uint64_t mtp_chain_graph_clock_ = 0;
    TurboV3GraphEntry turbo_v3_graph_cache_[TURBO_V3_GRAPH_CACHE_SLOTS] = {};
    uint64_t turbo_v3_graph_clock_ = 0;
    bool turbochip_v3_enabled_ = false;
    bool turbochip_v3_bellman_ = false;
    float turbochip_v3_gate_a_ = 0.23f;
    float turbochip_v3_gate_b0_ = 0.46f;
    uint64_t turbo_v3_launches_ = 0;
    uint64_t turbo_v3_steps_run_ = 0;
    uint64_t turbo_v3_steps_skipped_ = 0;
    bool mtp_profile_enabled_ = false;
    MtpProfileStats mtp_prof_{};
    cudaEvent_t verify_prof_ev_start_ = nullptr;
    cudaEvent_t verify_prof_ev_end_ = nullptr;
    cudaEvent_t draft_gpu_ev_start_ = nullptr; // W45-3: draft_mtp GPU-only bracket (created only under NEFON_MTP_PROFILE=1)
    cudaEvent_t draft_gpu_ev_end_ = nullptr;
    bool verify_prof_ev_active_ = false;
    bool verify_prof_ev_end_recorded_ = false;
    int mtp_chain_k_ = 0; // 0 = auto (k_steps when spec_min<=0; env NEFON_NEMOCHONK_MTP_CHAIN_K)
    uint64_t mtp_graph_launches_ = 0;
    uint64_t mtp_chain_launches_ = 0;
    VerifyGraphEntry verify_graph_cache_[MAX_SPEC_K + 2][VERIFY_GRAPH_CACHE_SLOTS] = {};
    VerifyGraphEntry verify_macro_r2_graph_cache_[MAX_SPEC_K + 2][VERIFY_GRAPH_CACHE_SLOTS] = {};
    uint64_t verify_graph_clock_ = 0;
    uint64_t verify_graph_launches_ = 0;
    std::atomic<uint64_t> verify_macro_r2_checked_{0};
    std::atomic<uint64_t> verify_macro_r2_graph_launches_{0};
    std::atomic<uint64_t> verify_macro_r2_skipped_inactive_{0};
    std::atomic<uint64_t> verify_macro_r2_skipped_effort_{0};
    std::atomic<uint64_t> verify_macro_r2_skipped_m_cap_{0};
    std::atomic<uint64_t> verify_macro_r2_skipped_nongraph_{0};
    std::atomic<uint64_t> verify_macro_r2_batch_steps_{0};
    std::vector<std::array<BatchGraphEntry, BATCH_GRAPH_CACHE_SLOTS>> batch_graph_cache_{MAX_BATCH_SLOTS + 1};
    uint64_t batch_graph_clock_ = 0;
    bool use_batch_mtp_graphs_ = true;            // NEFON_BATCH_MTP_GRAPHS
    std::vector<std::array<BatchMtpDraftGraphEntry, BATCH_MTP_GRAPH_CACHE_SLOTS>> batch_mtp_draft_graph_cache_{MAX_BATCH_SLOTS + 1};
    std::vector<std::vector<BatchVerifyGraphEntry>> batch_verify_graph_cache_{MAX_BATCH_SLOTS + 1};
    std::atomic<uint64_t> b4_verify_evictions_{0}, b4_verify_live_{0};
    std::atomic<uint64_t> b4_spill_graph_slot_mask_collapsed_{0};  // Wave-133E
    std::atomic<uint64_t> b4_spill_graph_global_evictions_{0};     // Wave-133E
    std::atomic<uint64_t> b4_spill_graph_key_pkt_collapsed_{0};   // Wave-138-C
    hf::nemochonk::w138c::B4GraphKeyChurnStats b4_graph_key_churn_{}; // Wave-138-C (miss-capture only)
        // ---- Wave-145-A Pillar 1: W143-E zero-hipGraphExec B=4 AQL-2 live wiring (NEFON_B4_AQL2_ZERO_EXEC_LIVE) ----
        bool b4_aql2_zero_exec_live_enabled_ = false;           // flag mirror (requires AQL BatchDecode + Wave-85 fast preset)
        uint32_t b4_aql2_ring_size_ = 0u;                        // NEFON_B4_AQL2_RING_SIZE (0 = unset/invalid)
        std::atomic<uint64_t> b4_aql2_zero_exec_captures_{0};   // captures that skipped cudaGraphInstantiate
        std::atomic<uint64_t> b4_aql2_zero_exec_replays_{0};    // AQL replays that ran on a zero-exec slot
        std::atomic<uint64_t> b4_aql2_zero_exec_fallbacks_{0};  // NotSubmitted on a zero-exec slot -> eager re-run
        std::atomic<uint64_t> b4_aql2_zero_exec_instantiates_skipped_{0}; // == captures (explicit for /api/stats)
        std::atomic<uint32_t> b4_aql2_zero_exec_reject_reason_{0}; // w143e::PlanReject | policy reject (<<8) ; 0 = none
        std::atomic<uint64_t> b4_aql2_zero_exec_evictions_{0};  // zero-exec slots released by destroy/heal paths
        // ---- Wave-153-A Pillar 1: batch_verify_graph_cache_ AQL-2 Zero-Exec state ----
        bool b4_aql2_verify_zero_exec_enabled_ = false;
        hf::nemochonk::w153a::VerifyZeroExecStats b4_aql2_verify_zero_exec_stats_{};
        std::atomic<uint32_t> b4_aql2_verify_zero_exec_reject_reason_{0};
        // ---- Wave-145-A Pillar 2: W144-B canonical sorted Elastic-12 keys (NEFON_B4_ELASTIC12_CANONICAL_SORT) ----
        bool b4_elastic12_canonical_sort_enabled_ = false;
        std::atomic<uint64_t> b4_elastic12_kmin1_enforced_{0};  // plans changed by the k_min=1 fairness floor
        std::atomic<uint64_t> b4_elastic12_canonical_collapses_{0}; // key relabels actually applied (gate == CollapseOk)
        std::atomic<uint32_t> b4_elastic12_canonical_keys_observed_{0}; // distinct canonical keys seen (<= 39)
        std::atomic<uint32_t> b4_elastic12_canonical_last_verdict_{0}; // w142a::CanonicalSortVerdict of the last gate
        hf::nemochonk::w142a::CanonicalKeyTracker b4_elastic12_canonical_keys_{}; // decode-thread only
    uint64_t batch_mtp_graph_clock_ = 0;
    // Wave-123 F: bumped by destroy_batch_graphs() (reached via destroy_m1_graphs on spill / rearm, and by
    // reset_sequence_impl / set_mtp_graphs_enabled / init_impl / set_mask_reserved_992_995) and baked into
    // every batch verify/decode graph key so a graph captured under an earlier generation is never replayed.
    uint32_t batch_graph_gen_ = 0;
    // Wave-125 C: dedicated spilled-tier generation bumped only when spilled batch graphs are destroyed.
    uint32_t batch_graph_gen_spilled_ = 0;
    EngineStreamIndexState stream_idx_state_{};
    EngineBlock3State block3_state_{};
    PrefillChunkGraphEntry prefill_chunk_graph_cache_[PREFILL_CHUNK_GRAPH_CACHE_SLOTS] = {};
    uint64_t prefill_chunk_graph_clock_ = 0;
    uint64_t prefill_chunk_graph_launches_ = 0;
    int32_t greedy_banned_tok_ = -1;
    int32_t greedy_banned_tok2_ = -1;
    bool has_greedy_ban() const noexcept { return greedy_banned_tok_ >= 0 || greedy_banned_tok2_ >= 0; }

    // Prefill P0 Phase Profiler (NEFON_NEMOCHONK_PREFILL_PROFILE=1, default 0)
    bool prefill_profile_enabled_ = false;
    bool prof_chunk_active_ = false;
    std::vector<cudaEvent_t> prof_events_;
    ProfPhase prof_phases_[PROF_EVENT_CAP] = {};
    int prof_count_ = 0;
    double prof_ms_[kNumProfPhases] = {};
    int prof_tokens_ = 0;
    int prof_chunks_ = 0;

    // W39-3: opt-in 6-bucket decode X-ray profiler (NEFON_DECODE_BUCKET_PROFILE=1, default 0)
    bool decode_bucket_prof_enabled_ = false;
    bool decode_prof_call_active_ = false;
    int decode_prof_m_bin_ = 0;
    double decode_prof_cur_ms_[kNumProfPhases] = {};
    uint64_t decode_prof_calls_[9] = {};
    double decode_prof_total_ms_[9] = {};
    double decode_prof_dense_ms_[9] = {};
    double decode_prof_moe_ms_[9] = {};
    double decode_prof_gdp_ms_[9] = {};
    double decode_prof_dsa_ms_[9] = {};
    double decode_prof_norms_ms_[9] = {};
    double decode_prof_lm_head_ms_[9] = {};
    double decode_prof_other_ms_[9] = {};

    // Host-RAM Prefix Cache + Disk Spill + CacheScout
    mutable std::mutex prefix_mtx_;
    bool prefix_ring_enabled_ = false;
    bool prefix_fast_lookup_ = true;
    bool prefix_disk_writethrough_ = true;
    int prefix_hashed_blocks_ = 0;
    Hash128 active_adapter_state_hash() const noexcept {
        Hash128 rt{};
        {
            std::lock_guard<std::mutex> lk(active_lora_mtx_);
            rt = active_runtime_lora_hash_;
        }
        return Hash128{
            rt.hi ^ active_decensor_hash_.hi,
            rt.lo ^ active_decensor_hash_.lo
        };
    }
    int active_v4_eff_k_micro_for(v4_nested::V4EffortTier tier, bool policy_set, bool skip_req) const noexcept {
        if (!v4_loop_enabled_) return 1;
        if (v4_skip_on_effort_none_ && skip_req) return 1;
        const v4_nested::V4EffortTier canon = v4_nested::canonical_v4_prefix_tier(tier);
        v4_nested::V4EffortPolicyOptions opts{};
        opts.none_adaptive = v4_none_adaptive_ && !v4_skip_on_effort_none_;
        opts.allow_macro = v4_allow_macro_;
        opts.depth_contrastive_gamma = v4_dc_gamma_;
        opts.depth_contrastive_alpha = v4_dc_alpha_;
        const int policy_k = policy_set
            ? v4_nested::resolve_v4_effort_policy(canon, opts).k_micro
            : v4_k_micro_;
        const int raw = policy_set ? std::min(v4_k_micro_, policy_k) : v4_k_micro_;
        return std::clamp(
            (raw >= 3 && v4_bank_micro_.erase0_b_m3 == nullptr) ? 2 : raw,
            1, 3);
    }
    int active_v4_eff_k_micro() const noexcept {
        return active_v4_eff_k_micro_for(
            v4_request_effort_tier_, v4_request_policy_set_, v4_skip_request_);
    }
    uint64_t active_v4_prefix_class_id_u64_for(
        v4_nested::V4EffortTier tier, bool policy_set, bool skip_req) const noexcept
    {
        if (!v4_loop_enabled_ || !v4_prefix_cache_enabled_) return v4_cache_class_id_u64_;
        const bool eff_skip = (v4_skip_on_effort_none_ && skip_req);
        const int eff_k = active_v4_eff_k_micro_for(tier, policy_set, skip_req);
        if (!policy_set && eff_k == v4_k_micro_ && !eff_skip) {
            return v4_cache_class_id_u64_;
        }
        // Opus #19 + W81 Astra §5.1: canonicalize Max/Persistent to one state class while
        // isolating distinct effective V4 tiers, k_micro, and skip_req.
        return compute_v4_prefix_class_id_u64(v4_cache_class_id_u64_, tier, eff_k, eff_skip);
    }
    uint64_t active_v4_prefix_class_id_u64() const noexcept {
        return active_v4_prefix_class_id_u64_for(
            v4_request_effort_tier_, v4_request_policy_set_, v4_skip_request_);
    }
    Hash128 active_v4_prefix_class_hash_for(
        v4_nested::V4EffortTier tier, bool policy_set, bool skip_req) const noexcept
    {
        if (!v4_loop_enabled_ || !v4_prefix_cache_enabled_) return v4_cache_class_hash_;
        const bool eff_skip = (v4_skip_on_effort_none_ && skip_req);
        const int eff_k = active_v4_eff_k_micro_for(tier, policy_set, skip_req);
        if (!policy_set && eff_k == v4_k_micro_ && !eff_skip) {
            return v4_cache_class_hash_;
        }
        const uint64_t cid = active_v4_prefix_class_id_u64_for(tier, policy_set, skip_req);
        return Hash128{
            v4_cache_class_hash_.hi ^ cid,
            v4_cache_class_hash_.lo ^ v4_prefix::splitmix64(cid ^ 0x9E3779B97F4A7C15ULL)
        };
    }
    Hash128 active_v4_prefix_class_hash() const noexcept {
        return active_v4_prefix_class_hash_for(
            v4_request_effort_tier_, v4_request_policy_set_, v4_skip_request_);
    }
    Hash128 active_prefix_state_hash_for(
        v4_nested::V4EffortTier tier, bool policy_set, bool skip_req) const noexcept
    {
        const Hash128 ah = active_adapter_state_hash();
        const Hash128 v4h = active_v4_prefix_class_hash_for(tier, policy_set, skip_req);
        return Hash128{
            ah.hi ^ atomic_tool_pin_hash_.hi ^ v4h.hi,
            ah.lo ^ atomic_tool_pin_hash_.lo ^ v4h.lo
        };
    }
    Hash128 active_prefix_state_hash() const noexcept {
        return active_prefix_state_hash_for(
            v4_request_effort_tier_, v4_request_policy_set_, v4_skip_request_);
    }
    Hash128 active_prefix_seed_hash_for(
        v4_nested::V4EffortTier tier, bool policy_set, bool skip_req) const noexcept
    {
        const Hash128 ah = active_prefix_state_hash_for(tier, policy_set, skip_req);
        const uint64_t sd_hi = specdepth_prefix_isolate_ ? specdepth_prefix_salt_ : 0ULL;
        const uint64_t sd_lo = specdepth_prefix_isolate_
            ? v4_prefix::splitmix64(specdepth_prefix_salt_ ^ 0x9E3779B97F4A7C15ULL)
            : 0ULL;
        return Hash128{
            model_fp_hash_.hi ^ ah.hi ^ sd_hi,
            model_fp_hash_.lo ^ ah.lo ^ sd_lo
        };
    }
    Hash128 active_prefix_seed_hash() const noexcept {
        // model_fp_hash_ already folds boot-time active_opdiag_hash_ (0 when dormant),
        // so all readers (disk spill, prefix chains, classify_session_request, and
        // save_session/load_session hdr.model_fp) stay symmetric without double-XOR.
        // atomic_tool_pin_hash_ is {0,0} when no tool pins are active.
        return active_prefix_seed_hash_for(
            v4_request_effort_tier_, v4_request_policy_set_, v4_skip_request_);
    }
    uint64_t model_fp_ = 0;
    uint64_t weights_tokenizer_fp_ = 0;
    Hash128 model_fp_hash_{};
    Hash128 active_opdiag_hash_{};
    Hash128 folded_lora_fp_hash_{};
    Hash128 prefix_rolling_hash_{};
    std::vector<Hash128> last_prefix_hashes_;
    std::vector<int64_t> last_prefix_tokens_;
    std::unordered_map<Hash128, PrefixKvChunk, Hash128Hasher> prefix_kv_ring_;
    std::unordered_map<Hash128, PrefixStateEntry, Hash128Hasher> prefix_state_ring_;
    uint64_t prefix_pin_turns_ = 0; // W51: pin-turn clock for bounded prefix pin leases (prefix_mtx_)
    std::vector<uint8_t> h_kv_pack_stage_;
    uint8_t* h_prefix_stage_ = nullptr; // pinned host staging for 24 GB/s prefix state & KV D2H
    size_t h_prefix_stage_bytes_ = 0;
    uint8_t* h_idx_stage_ = nullptr;    // pinned gather/scatter staging for DSA+MTP indexer rows (1 copy/layer)
    size_t h_idx_stage_bytes_ = 0;
    size_t prefix_kv_bytes_used_ = 0;
    size_t prefix_kv_bytes_budget_ = 0;
    size_t prefix_state_bytes_used_ = 0;
    size_t prefix_state_bytes_budget_ = 0;
    size_t prefix_protect_recent_ = 0;
    size_t kv_block_payload_bytes_ = 0;
    size_t state_payload_bytes_ = 0;
    size_t base_state_payload_bytes_ = 0;
    bool has_rolling_decode_ckpt_ = false;
    Hash128 rolling_decode_hash_{};
    int rolling_decode_pos_ = 0;
    Hash128 current_session_leaf_{};
    mutable uint64_t prefix_clock_ = 0;
    mutable size_t prefix_hits_ = 0;
    mutable size_t prefix_misses_ = 0;
    mutable size_t prefix_saves_ = 0;
    mutable size_t prefix_saved_tokens_ = 0;
    mutable size_t prefix_evictions_ = 0;
    mutable size_t prefix_disk_hits_ = 0;
    mutable PrefixDiskSpill disk_spill_;
    std::unique_ptr<CacheScout> cache_scout_;
    std::vector<int> pending_prefix_breakpoints_;
    // Wave-86 T4: opt-in agentic TTFT turbo (0 B RAM/VRAM when NEFON_AGENTIC_TTFT_TURBO=0).
    bool agentic_ttft_turbo_ = false;
    int agentic_single_pass_tail_max_ = 0;
    mutable agentic_ttft::HotTailSnapshotRing hot_tail_ring_{};
    mutable agentic_ttft::MultiChainFastHashCache multi_fast_hash_cache_{};
    // Wave-96 T4: opt-in generation-tagged CoW spilled-prefix reuse & dead-MTP compaction (default OFF).
    bool prefix_cow_spilled_reuse_enabled_ = false;
    bool cow_pending_meta_invalidate_ = false;
    std::string prefix_spilled_nvme_dir_;
    cow_prefix::CowPrefixBlockLayout cow_prefix_layout_{};
    mutable cow_prefix::CowPrefixArena cow_prefix_arena_{};
    mutable cow_prefix::CowNvmeSpillStore cow_nvme_spill_{};
    cow_prefix::CowPrefixContextTag active_cow_prefix_tag_for(
        const Hash128* seed_override = nullptr,
        const Hash128* state_override = nullptr,
        uint64_t v4_cid_override = 0ULL,
        bool use_v4_cid_override = false) const noexcept;
    bool cow_spilled_reuse_eligible(int max_restore_tokens) const noexcept;
    int cow_current_meta_built_blocks() const noexcept;
    void cow_clamp_meta_built_blocks(int keep_blocks) noexcept;
    void cow_flush_pending_meta_invalidate() noexcept;
    // Wave-97 T4 / Invention AG: opt-in position-free NoPE-DSA KV+IdxK suffix transport (default OFF).
    bool ag_hybrid_enabled_ = false;
    bool ag_hybrid_sequence_tainted_ = false;
    ag_hybrid::AgHybridConfig ag_hybrid_cfg_{};
    mutable ag_hybrid::AgHybridStats ag_hybrid_stats_{};
    // Wave-100 T5 / AG-Monoid: opt-in rank-3 Householder-affine monoid cache (0 B when OFF).
    bool ag_monoid_enabled_ = false;
    ag_monoid::AgMonoidConfig ag_monoid_cfg_{};
    ag_monoid::AgMonoidDocumentCache ag_monoid_cache_{};
    mutable ag_monoid::AgMonoidStats ag_monoid_stats_{};
    bool try_ag_hybrid_transport_in_prefill(
        const int64_t* tokens,
        int n_tokens,
        bool state_matches,
        bool has_mm,
        int& out_eval_offset);

    // ResidentMap + 4x ParkedSession Guest Isolation
    ResidentMap resident_;
    bool session_parking_enabled_ = true;
    std::array<ParkedSession, SessionParkingPolicy::kMaxParkedSlots> parked_sessions_{};
    SessionParkingPolicy parking_policy_{};
    uint64_t parked_clock_ = 0;
    bool in_guest_mode_ = false;
    int guest_parked_slot_ = -1;
    int pending_hot_resume_slot_ = -1;
    int guest_max_extent_ = 0;

    // ---- Wave-81: opt-in FusedHalfDV48 epilogue scratch (0 B when off) & Router+MoE-Plan mode ----
    float* d_gdp_gate_sq_tmp_ = nullptr;
    uint32_t* d_gdp_gate_done_tmp_ = nullptr;
    size_t gdp_gate_sq_bytes_ = 0;
    size_t gdp_gate_done_bytes_ = 0;
    int gdp_gate_max_m_ = 0; // W108-G: allocated row capacity (8 at default K_MAX=3, up to 16 at K_MAX=15)
    int router_moe_plan_fuse_mode_ = 0; // 0=off, 1=router+plan, 2=router+plan+WHT128 prerot

    // ---- Wave-87 T1 (WSS-MoE): outside-arena 28 KiB phi (+ optional 28 KiB nu) & singleton prune cfg ----
    half* d_wss_moe_phi_fp16_ = nullptr;
    half* d_wss_moe_nu_fp16_ = nullptr;
    size_t wss_moe_phi_bytes_ = 0;
    size_t wss_moe_nu_bytes_ = 0;
    int wss_moe_num_layers_ = 0;
    int wss_moe_num_experts_ = 0;
    bool wss_moe_singleton_prune_enabled_ = false;
    float wss_moe_singleton_eps_ = wss_moe::kWssMoeDefaultSingletonEps;

    // ---- Wave-88 T2: opt-in GDP-Spectral-Anchor (0 B when off; 100 B outside arena_ when on) ----
    gdp_spectral_anchor::Config gdp_spectral_anchor_cfg_{};
    gdp_spectral_anchor::HeadMask gdp_spectral_anchor_mask_{};
    gdp_spectral_anchor::PulseController gdp_spectral_anchor_pulse_{};
    uint32_t* d_gdp_spectral_anchor_flag_ = nullptr; // 4 B device trigger
    uint32_t* d_gdp_spectral_anchor_mask_ = nullptr; // 96 B device bitmask (32x24)
    size_t gdp_spectral_anchor_mask_bytes_ = 0;
    uint32_t h_gdp_spectral_anchor_flag_val_ = 0u;

    // ---- Wave-146-A: opt-in F2 (BS_INT16 WY-LDS), F3 (fused gate+res+sum_sq), F1, N101-H91C ----
    bool b4_gdp_wy_bs_int16_lds_ = false;
    bool b4_gdp_f3_fused_out_res_sumsq_ = false;
    bool b4_gdp_f1_coltiled_qkv_gate_ = false;
    bool b4_mall_nt_tier2_bypass_ = false;
    int16_t* d_gdp_state_q_i16_ = nullptr;
    int8_t*  d_gdp_state_exp2_i8_ = nullptr;
    float*   d_gdp_f2_pack_buf_ = nullptr;
    float*   d_gdp_f2_out_buf_ = nullptr;
    uint8_t* d_gdp_spectral_anchor_byte_mask_ = nullptr;
    size_t   gdp_state_q_i16_bytes_ = 0;
    size_t   gdp_state_exp2_i8_bytes_ = 0;
    size_t   gdp_f2_pack_buf_bytes_ = 0;
    size_t   gdp_f2_out_buf_bytes_ = 0;
    size_t   gdp_spectral_anchor_byte_mask_bytes_ = 0;
    w146a::F2PackLayout gdp_f2_pack_layout_{};
    int      gdp_f2_max_b_ = 0;
    int      gdp_f2_max_c_ = 0;
    std::vector<uint8_t> h_gdp_spectral_anchor_byte_mask_;
    float*   d_gdp_f3_x_out_ = nullptr;
    float*   d_gdp_f3_sum_sq_ = nullptr;
    float*   d_gdp_f3_inv_rms_ = nullptr;
    size_t   gdp_f3_x_out_bytes_ = 0;
    size_t   gdp_f3_sum_sq_bytes_ = 0;
    size_t   gdp_f3_inv_rms_bytes_ = 0;
    bool     gdp_f3_valid_ = false;
    int      gdp_f3_valid_m_ = 0;
    bool     gdp_spectral_anchor_has_nonzero_mask_ = false;
    // ---- Wave-148-A: per-flag live telemetry counters & last reject reasons ----
    uint64_t              w146_f1_calls_ = 0;
    uint64_t              w146_f1_fallbacks_ = 0;
    w146a::F1RejectReason w146_f1_last_reject_ = w146a::F1RejectReason::None;
    uint64_t              w146_f2_calls_ = 0;
    uint64_t              w146_f2_fallbacks_ = 0;
    w146a::F2RejectReason w146_f2_last_reject_ = w146a::F2RejectReason::None;
    uint64_t              w146_f3_calls_ = 0;
    uint64_t              w146_f3_fallbacks_ = 0;
    w146a::F3RejectReason w146_f3_last_reject_ = w146a::F3RejectReason::None;

    // ---- Wave-96 T3: opt-in TKM-MTP (-0.625 MiB net VRAM), SA-HCB cycle mask, Gumbel alpha_h(T) ----
    bool tkm_mtp_enabled_ = false;
    int lend_mtp_near_window_ = 0;
    bool lend_mtp_loaded_ = false;
    lend_mtp::LendMtpOverlay lend_mtp_overlay_{};
    hf::nemochonk::hugepage_pin::HugePagePinnedPool mtp_tkm_hugepage_pool_;
    uint8_t* h_mtp_kv_pageable_ = nullptr;
    uint8_t* d_mtp_kv_pageable_ = nullptr;
    size_t   mtp_kv_pageable_bytes_ = 0;
    bool     mtp_kv_pageable_is_hip_host_ = false;
    uint8_t* d_mtp_mirror_kv_ = nullptr;     // 512 KiB outside arena_
    int32_t* d_mtp_mirror_pos_ = nullptr;    // 8 KiB outside arena_
    int32_t* d_mtp_mirror_count_ = nullptr;  // 4 B outside arena_
    int32_t* d_tkm_step_pos_ = nullptr;      // 4 B outside arena_
    int32_t* d_tkm_trunk_topk_ = nullptr;    // 8 KiB outside arena_
    int32_t* d_tkm_trunk_count_ = nullptr;   // 4 B outside arena_
    int      tkm_trunk_topk_cap_ = 0;
    bool     tkm_trunk_topk_valid_ = false;
    uint64_t tkm_mirror_gather_calls_ = 0;

    int32_t dsa_cycle_mask_lo_ = -1;
    int32_t dsa_cycle_mask_hi_ = -1;
    int     dsa_cycle_mask_steps_left_ = 0;

    // Wave-100 (Invention BC/BD): Quad-Aligned 512 B Tool-Span-Tombstone (0 B permanent VRAM).
    bool dsa_tool_tombstone_enabled_ = false;
    hf::nemochonk::tool_tombstone::ToolTombstoneTable dsa_tool_tombstones_{};
    int32_t dsa_tool_tombstone_count_ = 0;

    bool               dsa_gumbel_alpha_scale_enabled_ = false;
    float              dsa_gumbel_beta_ = 0.0f;
    std::vector<float> h_dsa_gumbel_base_8m_alpha_;
    int                dsa_gumbel_last_pos_ = -1;
    bool               dsa_gumbel_alpha_dirty_ = false;

    // ---- Wave-97 T1: opt-in HSR (0 B extra permanent VRAM) + AK5 Host-RAM GDP3 Excision Ring ----
    bool                                        hsr_enabled_ = false;
    bool                                        hsr_vram_only_dsa_mode_ = false;
    bool                                        hsr_snapshot_valid_ = false;
    int32_t                                     hsr_snap_pos_ = 0;
    int                                         hsr_snap_ring_slot_ = 0;
    int                                         hsr_snap_max_m_ = 0;
    int                                         hsr_snap_mtp_kv_pos_ = 0;
    int                                         hsr_snap_mtp_kv_logical_pos_ = 0;
    int                                         hsr_snap_hashed_blocks_ = 0;
    Hash128                                     hsr_snap_rolling_hash_{};
    size_t                                      hsr_snap_history_omni_len_ = 0;
    std::vector<CommittedMediaSpan>             hsr_snap_media_spans_;
    float*                                      h_hsr_snap_trunk_hid_ = nullptr;
    size_t                                      hsr_snap_trunk_hid_elems_ = 0;
    bool                                        hsr_snap_trunk_hid_valid_ = false;
    // Wave-110 Track D: host-memory GDP3 snapshot vectors (0 B VRAM, reused across peeks) for the
    // tool-peek / BP-CTC fallback when d_shared_big_ is too small for the VRAM tail slice.
    std::vector<float>                         h_hsr_snap_ssm_;
    std::vector<float>                         h_hsr_snap_conv_;
    std::vector<float>                         h_hsr_snap_v4_ssm_;
    std::vector<float>                         h_hsr_snap_v4_conv_;
    bool hsr_snapshot_gdp_to_host(const hf::nemochonk::hsr::HsrSnapshotSlicePlan& plan, int slot) noexcept;
    bool hsr_restore_gdp_from_host(const hf::nemochonk::hsr::HsrSnapshotSlicePlan& plan, int slot) noexcept;
    float*                                      h_hsr_last_q_ = nullptr;
    int                                         hsr_last_q_dim_ = 0;
    bool                                        hsr_last_q_valid_ = false;
    hf::nemochonk::hsr::HsrConfig               hsr_cfg_{};
    hf::nemochonk::hsr::HsrSnapshotSlicePlan    hsr_snap_plan_{};
    hf::nemochonk::hsr::HsrDinkelbachController hsr_ctrl_{};

    // ---- Wave-98 T1: opt-in Dual-CCD 96 MiB 3D V-Cache 2M-8M CPU Co-Indexer (0 threads when OFF) ----
    bool                                        dsa_dualccd_vcache_coindex_enabled_ = false;
    std::unique_ptr<hf::nemochonk::dualccd_coindex::DualCcdVcacheCoIndexer> dualccd_coindexer_;

    // ---- Wave-100 T2: opt-in APSC-HSR + BLP-Cert (default OFF, 0 B extra permanent GPU VRAM) ----
    void init_apsc_hsr_blp_if_enabled();
    void release_apsc_hsr_blp() noexcept;
    bool hsr_snapshot_gdp_to_shared_big_impl(int max_draft_m, bool require_hsr_spilled) noexcept;
    bool try_resolve_apsc_blp_verify(
        int qo, int idx_o, int past_len, int M, int idx_h, int idx_d, bool dsa_sparse_mode) noexcept;
    bool                                        hsr_apsc_pipeline_enabled_ = false;
    bool                                        apsc_round_active_ = false;
    bool                                        apsc_verify_active_ = false;
    int32_t                                     apsc_round_pos_start_ = 0;
    int                                         apsc_round_drafted_ = 0;
    int                                         apsc_verify_row_offset_ = 0;
    uint32_t                                    apsc_step_layer_mask_ = 0u;
    std::unique_ptr<hf::nemochonk::apsc_hsr::ApscHsrPipeline> apsc_pipeline_;
    float*                                      h_apsc_draft_q_ = nullptr; // [8 * 512] pinned host
    float*                                      h_apsc_draft_w_ = nullptr; // [8 * 4] pinned host
    std::vector<float>                          h_apsc_ver_q_;
    std::vector<float>                          h_apsc_ver_w_;
    std::vector<int32_t>                        h_apsc_ver_topk_;
    std::vector<int32_t>                        h_apsc_ver_counts_;
    std::vector<float>                          h_bp_ctc_h39_;
    std::vector<float>                          h_bp_ctc_snap_hid_;
    std::vector<float>                          h_bp_ctc_snap_dfly_h1_;

    bool                                        ak5_enabled_ = false;
    uint64_t                                    ak5_generation_ = 1;
    int32_t                                     ak5_last_hashed_pos_ = 0;
    uint64_t                                    ak5_last_prefix_hash_ = hf::nemochonk::ak5::kPrefixHashBasis;
    cudaEvent_t                                 ev_ak5_d2h_done_ = nullptr;
    hf::nemochonk::ak5::Ak5Gdp3SnapshotRing     ak5_ring_{};

    // ---- Wave-98 T2 + Wave-108-A: opt-in Pro VII Phase-B POSIX shm IPC client (default OFF) ----
    bool                                                  pro7_dual_gpu_enabled_ = false;
    bool                                                  pro7_b4_multi_slot_enabled_ = false;
    bool                                                  pro7_prefill_dsa_offload_enabled_ = false;
    bool                                                  pro7_rolm_lend_rpc_enabled_ = false;
    bool                                                  pro7_box64_enabled_ = false;
    bool                                                  pro7_pipeline_append_query_ = true;
    // Wave-118-A: NEFON_PRO7_LAZY_TRUNCATE=1 folds rollback truncate_sequence into the next append.
    bool                                                  pro7_lazy_truncate_ = false;
    // Wave-117C: zero-copy O/LSE unpack when hot_prefix_end == 0 (NEFON_PRO7_DIRECT_OUT, default 1)
    // + opt-in per-phase profiler (NEFON_PRO7_XTX_PHASE_TIMING, default 0).
    bool                                                  pro7_direct_out_ = true;
    hf::nemochonk::w117c::XtxPhaseTimer                   pro7_xtx_phase_{};
    bool                                                  pro7_needs_reconnect_ = false;
    // Wave-109-F: Reusable ~272 KiB pinned host staging slab (0 B GPU VRAM) eliminating
    // synchronous unpinned host-bounce staging on every Pro VII decode D2H/H2D transfer.
    float*                                                pro7_h_stage_pinned_ = nullptr;
    float*                                                pro7_h_q_attn_pinned_ = nullptr;
    float*                                                pro7_h_q_idx_pinned_ = nullptr;
    float*                                                pro7_h_w_proj_pinned_ = nullptr;
    float*                                                pro7_h_o_out_pinned_ = nullptr;
    // Wave-111C: zero-timing event recorded right after Pre-Pro7 + pinned D2H so XTX Mid-MoE
    // executes in 100% hardware parallel with Pro VII Op 2 / Op 9 RPCs.
    cudaEvent_t                                           ev_pro7_q_ready_ = nullptr;
    static constexpr size_t kPro7PinnedQAttnElems =
        static_cast<size_t>(hf::pro7_sidecar::kMaxDecodeM) * hf::pro7_sidecar::kQHeads * hf::pro7_sidecar::kHeadDim;
    static constexpr size_t kPro7PinnedQIdxElems =
        static_cast<size_t>(hf::pro7_sidecar::kMaxDecodeM) * hf::pro7_sidecar::kIdxHeads * hf::pro7_sidecar::kIdxDim;
    static constexpr size_t kPro7PinnedWProjElems = 64u; // >= 8 * 4 = 32 floats, 256 B aligned
    float* pro7_stage_q_attn_ptr(size_t elems) {
        if (pro7_h_q_attn_pinned_ && elems <= kPro7PinnedQAttnElems) return pro7_h_q_attn_pinned_;
        if (pro7_h_q_attn_.size() < elems) pro7_h_q_attn_.resize(elems);
        return pro7_h_q_attn_.data();
    }
    float* pro7_stage_q_idx_ptr(size_t elems) {
        if (pro7_h_q_idx_pinned_ && elems <= kPro7PinnedQIdxElems) return pro7_h_q_idx_pinned_;
        if (pro7_h_q_idx_.size() < elems) pro7_h_q_idx_.resize(elems);
        return pro7_h_q_idx_.data();
    }
    float* pro7_stage_w_proj_ptr(size_t elems) {
        if (pro7_h_w_proj_pinned_ && elems <= kPro7PinnedWProjElems) return pro7_h_w_proj_pinned_;
        if (pro7_h_w_proj_.size() < elems) pro7_h_w_proj_.resize(elems);
        return pro7_h_w_proj_.data();
    }
    float* pro7_stage_o_out_ptr(size_t elems) {
        if (pro7_h_o_out_pinned_ && elems <= kPro7PinnedQAttnElems) return pro7_h_o_out_pinned_;
        if (pro7_h_o_out_.size() < elems) pro7_h_o_out_.resize(elems);
        return pro7_h_o_out_.data();
    }
    // Wave-123 C: short/hot XTX session + slot-0-acquired 5L Repo-KV slab. d_dsa_attn_out_ holds the
    // session attention and d_pro7_repo_lse_ its exported LSE; stages Q / Q_idx / W_proj, scans the whole
    // mounted slab [0, repo_tokens) with Op 18 and merges online (FP32 LSE) back into d_dsa_attn_out_.
    // Fails closed: a rejected scan leaves the session output untouched.
    bool pro7_repo_slab_5l_merge_short_decode(int qo, int M) noexcept;
    // [kMaxDecodeM * kQHeads] f32: the session MQA's LSE export (Wave-121 Track C out_lse), device side.
    // Allocated with the pinned staging slab on connect, freed with it; nullptr when Pro VII is off.
    float*                                                d_pro7_repo_lse_ = nullptr;
    std::string                                           pro7_shm_name_;
    uint32_t                                              pro7_timeout_ms_ = hf::nemochonk::pro7_ipc::kDefaultTimeoutMs;
    uint32_t                                              pro7_append_timeout_ms_ = hf::nemochonk::pro7_ipc::kDefaultAppendTimeoutMs;
    hf::nemochonk::pro7_ipc::Pro7IpcClient                pro7_client_{};
    nemochonk::w119b::ResidentPrefix pro7_prefix_;
    nemochonk::w120b::HttpResetDeferCounters pro7_http_defer_{}; // Wave-120 B: HTTP reset deferrals / late fallbacks
    bool pro7_http_deferred_ = false; // engine-thread-only: set by pro7_prefix_skip_defers_http_reset(), consumed at eval_prefill_impl entry
    // Wave-120 B: NEFON_PRO7_STAGE_D2H_OPT=1 splits stage_d2h into stage_sync_wait (XTX Pre-Pro7
    // graph drain) + stage_copy (explicit pinned D2H) with a second zero-timing event recorded
    // before the explicit copies. Default 0 keeps the single ev_pro7_q_ready_ sync byte-identical.
    bool pro7_stage_d2h_opt_ = false;
    cudaEvent_t                                           ev_pro7_pre_done_ = nullptr;
    bool pro7_restore_pending_ = false;
    uint32_t pro7_restore_common_ = 0;
    uint32_t pro7_restore_rows_ = 0;
    std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>    pro7_synced_rows_{};
    std::array<std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>, hf::pro7_sidecar::kMaxPro7Slots>
                                                          pro7_slot_synced_rows_{};
    std::array<std::array<uint32_t, hf::pro7_sidecar::kDsaLayers>, hf::pro7_sidecar::kMaxPro7Slots>
                                                          pro7_slot_stash_gen_{};
    std::vector<float>                                    pro7_h_q_attn_;
    std::vector<float>                                    pro7_h_q_idx_;
    std::vector<float>                                    pro7_h_w_proj_;
    std::vector<float>                                    pro7_h_o_rem_;
    std::vector<float>                                    pro7_h_o_out_;
    std::vector<float>                                    pro7_h_lse_rem_;
    std::vector<float>                                    pro7_h_lse_out_;

    // ---- Wave-29 WS-A-2: fused prefill MTP-KV populate (append-only, end of private section) ----
    // [mtp_kv_batch_cap_ + 1, dim] FP32 staging that splices the previous chunk's
    // d_last_trunk_hidden_ (row 0) in front of d_mixed_[0 .. cm-2] so the whole readout
    // slice becomes ONE contiguous h_prev pointer. This removes the degenerate count=1
    // populate_mtp_kv_batch() call (~11 launches + a full M=1 mtp_linear weight dequant per
    // slice, ~44 wasted M=1 launches per 1K tokens at M_wide=1024 / S=256).
    //
    // Deliberately allocated with cudaMalloc OUTSIDE arena_ (the .mslot v3 "pattern 1" of
    // the Wave-29 plan §1.7): the arena layout and therefore the .mslot v3 fingerprint stay
    // byte-identical, so no cached .mslot is invalidated. 3.01 MiB at mtp_kv_batch_cap_=256.
    float* ws_a_d_mtp_hprev_ = nullptr;
    size_t ws_a_mtp_hprev_rows_ = 0;

    // ---- Wave-29 WS-D-2: opt-in 3 -> 1 decode graph collapse per MoE block ----
    // NEFON_DECODE_BLOCK_GRAPH_FUSE=1 (default 0 = OFF, bit-for-bit the legacy path).
    // One cudaGraphExec per block holding Graph A + Graph B + Graph C back to back. Only
    // ever taken when moe_pool_.is_strict_full_vram_exl3() proves that both host calls that
    // sit between the three graphs (begin_route_m1_async / finish_m1_layer) are no-ops, so
    // the merged capture is launch-for-launch identical to the 3-graph sequence.
    // MUST be invalidated wherever m1_graph_{a,b,c}_ are (it contains all three).
    bool ws_d_decode_block_graph_fuse_ = false;
    std::vector<cudaGraphExec_t> ws_d_m1_graph_abc_;

    // ---- Wave-29 Workstream B: NEFON_DSA_STRIDE_KV (0|2|3) + GDP-Gate-Strider (post-arena_) ----
    void release_dsa_stride_buffers() noexcept;
    void reset_dsa_stride_state(int slot = -1) noexcept;
    bool dsa_stride_eligible_for_step(int M, int past_len, const BatchDecodePacket* d_batch_pkt) const noexcept;
    int dsa_stride_kv_ = 0;
    float dsa_stride_cos_tau_ = 0.88f;
    int dsa_stride_anchor_cap_ = kDsaStrideDefaultAnchorCap;
    int dsa_stride_max_recent_ = 32;
    int dsa_stride_num_layers_ = 0;
    int dsa_stride_num_slots_ = 0;
    uint8_t* d_stride_w_kv_ = nullptr;
    uint8_t* d_stride_r_kv_ = nullptr;
    float* d_stride_q_anchor_ = nullptr;
    int32_t* d_stride_anchor_pos_ = nullptr;
    int32_t* d_stride_anchor_count_ = nullptr;
    int32_t* d_stride_need_refresh_ = nullptr;
    int32_t* d_stride_recent_count_ = nullptr;
    float* d_stride_cos_out_ = nullptr;
    int32_t* h_stride_need_refresh_ = nullptr;
    float* h_stride_cos_out_ = nullptr;
    int32_t* h_stride_anchor_pos_pinned_ = nullptr;
    int32_t* h_stride_anchor_cnt_pinned_ = nullptr;
    std::vector<int32_t> stride_host_anchor_pos_;
    std::vector<int32_t> stride_host_recent_len_;
    std::unique_ptr<gdp_strider::GdpGateStrider<8>> gdp_strider_;
    uint64_t stride_retrieve_steps_ = 0;
    uint64_t stride_reuse_steps_ = 0;

    // ---- Wave-29 W29-2/W29-8: CG-ASS dead-lane gating + FPS-Slate cost hook (post-arena_) ----
    void release_cg_ass_buffers() noexcept;
    bool cg_ass_enable_ = false;
    float cg_ass_tau_moe_ = 0.35f;
    int cg_ass_max_union_ = -1;
    bool active_cg_ass_verify_ = false;
    uint8_t* d_cg_ass_slot_active_ = nullptr; // [32 B]: [0..7]=slot flags, [16..31]=row token_active
    uint8_t* h_cg_ass_slot_active_ = nullptr; // [32 B] pinned
    float last_batch_draft_prob_[MAX_BATCH_SLOTS] = {};
    bool last_batch_draft_prob_valid_[MAX_BATCH_SLOTS] = {};
    uint64_t cg_ass_masked_slots_ = 0;
    uint64_t cg_ass_active_slots_ = 0;
    uint64_t cg_ass_verify_rounds_ = 0;

    // ---- Wave-29 Opt-In Hooks: Online Draft-TTT (W28-4), EG-Looper (W29-6), LongCtx8MHub (W29B-4) ----
    void release_online_ttt() noexcept;
    void maybe_push_online_ttt_reject(int n_acc, int K, int32_t target_global_id, int64_t draft_global_id);
    // Packet #18: Exemplar Draft Memory (NEFON_EDM_DRAFT: 0 = off, 1 = correct drafts, 2 = observe only and report R).
    void init_exemplar_draft_if_enabled();
    void release_exemplar_draft() noexcept;
    void observe_exemplar_draft(const int64_t* draft_ids, int K, int n_acc, int64_t correction);
    // Wave-65: non-blocking 64-slot pinned-FP16 async ring (NEFON_ONLINE_TTT_ASYNC_RING=1).
    void init_online_ttt_async_if_enabled();
    void release_online_ttt_async() noexcept;
    void flush_online_ttt_async_pending() noexcept;
    void maybe_push_online_ttt_async_sample(
        int row_idx, bool accepted, int32_t target_global_id, int64_t draft_global_id,
        const TopKLogprobRowOut* topk_row, const float* row_logits_f32) noexcept;
    void maybe_upload_online_ttt_snapshot_async() noexcept;
    // Wave-65: DH16 token recycling (NEFON_DH16_RECYCLING=1).
    void init_dh16_recycling_if_enabled();
    void release_dh16_recycling() noexcept;
    void record_dh16_recycling_feedback(
        int64_t prev_global_id, int64_t rejected_draft_global_id, bool rejected,
        float delta_t_moe_ms, float tps) noexcept;
    void maybe_step_eg_looper(int block_idx, const float* d_topk_weights_row, int k);
    void init_longctx_8m_hub_if_enabled();
    void log_and_reset_longctx_8m_stats() noexcept;
    void ingest_longctx_8m_tokens(const int64_t* tokens, int n, int base_pos);
    void maybe_inject_hashneedle_row0(int32_t* sel_ids, int32_t* sel_cnt, int32_t causal_end, int32_t cap) noexcept;
    // Wave-47 Bucket B (A7/A8'/A9'): atomic <tools> KV-position pin state (fixed arena addresses before freeze).
    std::vector<std::pair<int32_t, int32_t>> atomic_tool_pins_;
    std::vector<int32_t> atomic_tool_pin_positions_;
    std::vector<int32_t> atomic_tool_pin_scratch_;
    Hash128 atomic_tool_pin_hash_{};
    int32_t* d_atomic_tool_pins_ = nullptr;          // arena, 256 ints
    int32_t* d_atomic_tool_pin_count_ = nullptr;     // arena, 1 int
    int32_t* h_atomic_tool_pins_pinned_ = nullptr;   // pinned host mirror, 256 ints
    int32_t* h_atomic_tool_pin_count_pinned_ = nullptr; // pinned host mirror, 1 int
    bool atomic_tool_pins_device_nonzero_ = false;
    bool online_draft_ttt_enabled_ = false;
    std::unique_ptr<online_ttt::OnlineDraftTTTService<8, 256, 3072, 32, uint16_t>> online_ttt_;
    std::unordered_map<uint32_t, int32_t> dh16_global_to_local_;
    std::vector<uint32_t> dh16_local_to_global_host_;
    std::vector<float> online_ttt_h_host_;
    std::unique_ptr<edm::Memory> edm_;
    bool edm_apply_ = false;
    float edm_tau_ = 0.85f;
    int edm_draft_kvp_ = -1;             // MTP KV position of draft step 0 of the last draft_mtp() call
    int32_t* d_edm_keys_ = nullptr;      // [768][256] dwords, INT8 keys, transposed
    int32_t* d_edm_ring_ = nullptr;      // [16][768] dwords, the last DH16 inputs
    edm::Meta* d_edm_meta_ = nullptr;
    edm::Meta* h_edm_meta_ = nullptr;    // pinned
    edm::Hit* h_edm_hits_ = nullptr;     // mapped [16], written by the kernel, read after the sync of draft_mtp()
    edm::Hit* d_edm_hits_ = nullptr;
    uint64_t online_ttt_pushed_ = 0;
    uint64_t online_ttt_seq_ = 0;
    // Wave-65: non-blocking 64-slot pinned-FP16 async ring + 304 KiB snapshot publisher.
    bool online_ttt_async_ring_enabled_ = false;
    uint16_t* h_online_ttt_fp16_slab_pinned_ = nullptr;
    std::unique_ptr<online_ttt::AsyncFp16SampleRing64> online_ttt_async_ring_;
    std::unique_ptr<online_ttt::Fp16SnapshotPublisher> online_ttt_fp16_pub_;
    std::unique_ptr<online_ttt::OnlineDraftLoRA<online_ttt::kDhPubRank>> online_ttt_async_trainer_;
    std::thread online_ttt_async_worker_;
    std::atomic<bool> online_ttt_async_stop_{false};
    cudaEvent_t online_ttt_slot_ev_[online_ttt::kAsyncRingSlots]{};
    online_ttt::AsyncSampleMeta online_ttt_pending_meta_[online_ttt::kAsyncRingSlots]{};
    uint64_t online_ttt_async_write_idx_ = 0;
    uint64_t online_ttt_async_commit_idx_ = 0;
    uint16_t* h_online_ttt_pub_a_pinned_ = nullptr;
    uint16_t* h_online_ttt_pub_b_pinned_ = nullptr;
    uint16_t* d_online_ttt_pub_a_ = nullptr;
    uint16_t* d_online_ttt_pub_b_ = nullptr;
    uint64_t online_ttt_uploaded_gen_ = 0;
    float online_ttt_pub_scale_ = 1.0f;
    // Wave-65: DH16 token recycling (128 KiB host when enabled, 0 B VRAM).
    bool dh16_recycling_enabled_ = false;
    std::unique_ptr<dh16_recycling::Dh16TokenRecycler> dh16_recycler_;
    uint64_t dh16_recycle_proposed_ = 0;
    // Wave-65: Dense-MTP EXL3 non-temporal load override (-1 default, 0 disable NT, 1 force NT).
    int mtp_dense_nt_override_ = -1;
    bool eg_looper_enabled_ = false;
    std::unique_ptr<eg_looper::EgLooperController> eg_looper_;
    std::vector<float> eg_looper_w_host_;
    // Wave-47A/56B: V4-Nested-Exact 2x1 + FP24 / B=1..4 / Halt / MicroSkip / PrefixCache.
    // (0 B allocated when NEFON_V4_K_MICRO == 1; all of it lives outside arena_.)
    static bool v4_requested_early() noexcept;
    void init_v4_nested_if_enabled();
    void release_v4_nested() noexcept;
    void init_v4_leapstep_if_enabled();
    void release_v4_leapstep() noexcept;
    bool v4_leapstep_step_active(int M, bool step_v4_active, bool macro_r2_ran) const noexcept;
    void capture_v4_leapstep_h_prev(int M) const;
    const float* apply_v4_leapstep_for_lm_head(
        const float* d_f_src, int M, bool step_v4_active, bool macro_r2_ran) const;
    int mtp_moe_nt_override() const noexcept {
        return hf::v4_pair_mall::resolve_mtp_19e_nt_override(
            v4_loop_enabled_, v4_pair_mall_cache_, w96_mall_color_opt_);
    }
    void mirror_v4_m2_gdp_from_m1(int slot = 0);
    double probe_vram_tail_gbps(bool log_result = true) noexcept;
    const int32_t* maybe_eval_v4_early_stop_after_b1(int M, bool step_v4_active) noexcept;
    struct PendingWrFold {
        bool armed = false;
        bool has = false;
        const float* upd1 = nullptr;
        const float* upd2 = nullptr;
        const float* wl = nullptr;
        const float* retl = nullptr;
    };
    bool v4_loop_enabled_ = false;
    bool v4_none_adaptive_ = false;
    bool v4_allow_macro_ = false;
    bool v4_lc_use_silu_ = false;
    float v4_dc_gamma_ = 0.0f;
    float v4_dc_alpha_ = 0.10f;
    bool v4_gate_h1_only_ = true;
    bool v4_request_policy_set_ = false;
    v4_nested::V4EffortTier v4_request_effort_tier_ = v4_nested::V4EffortTier::Medium;
    v4_nested::V4EffortLoopPolicy v4_request_policy_{};
    float* d_v4_dc_base_ = nullptr;
    bool v4_skip_on_effort_none_ = false;
    bool v4_skip_request_ = false;
    int v4_specdepth_k_micro_override_ = 0; // Wave-92 Part A: 0 = legacy, else {1,2,3}
    int v4_specdepth_r_macro_override_ = 0; // Wave-92 Part A: 0 = legacy, else {1,2}
    bool specdepth_prefix_isolate_ = false;
    uint64_t specdepth_prefix_salt_ = 0;
    float v4_proxy_early_exit_tau_ = 0.0f;
    bool v4_proxy_warned_ = false;
    int32_t* d_v4_early_stop_ = nullptr;
    int32_t* d_v4_es_counters_ = nullptr;  // MTP profiling only: [gate decisions, all-row skips]
    const int32_t* v4_step_early_stop_ = nullptr;
    const int32_t* active_v4_early_stop_ = nullptr;
    PendingWrFold v4_pending_wr_capture_{};
    bool v4_prefix_cache_enabled_ = true;
    int v4_k_micro_ = 1;
    int v4_prefill_tail_tokens_ = 0;
    int v4_tail_snap_align_ = 0;  // Wave-106: NEFON_V4_TAIL_SNAP_ALIGN (0 = off)
    bool v4_prefill_k1_bypass_ = false;
    bool in_v4_micro_m2_ = false;
    bool v4_m2_reuse_m1_topk_ = false;
    bool v4_adapter_fuse_ = true;
    bool v4_readonly_ghost_ = false;
    bool v4_dsa_ro_skip_kv_ = true;
    int v4_pair_mall_cache_ = 0;  // Wave-90 T2: NEFON_V4_PAIR_MALL_CACHE in {0, 1, 2} (default 0)
    bool v4_mall_shexp_reuse_ = false;  // W106-T10: NEFON_V4_MALL_SHEXP_REUSE (default 0)
    hf::v4_pair_mall::V4PairMallNtPolicy active_v4_pair_mall_nt_{};
    // Wave-100 (Deliverable 2): Real-File LeapStep macro_r1_to_r2 (0 B VRAM when OFF).
    // Modell Safety Addendum: `d_v4_leapstep_h_out_` is strictly separate from `d_mixed_`
    // and fed EXCLUSIVELY to `lm_head`; raw `d_mixed_` (`h_39`) stays untouched for MTP-4b & stage15_halt.
    bool v4_leapstep_active_ = false;
    hf::nemochonk::v4_leapstep::LeapStepRank v4_leapstep_rank_ =
        hf::nemochonk::v4_leapstep::LeapStepRank::Invalid;
    int v4_leapstep_rank_dim_ = 0;
    int v4_leapstep_max_m_ = 0;
    uint16_t* d_v4_leapstep_u_ = nullptr;      // U [rank, 3072] or C [3072, 3072] BF16
    uint16_t* d_v4_leapstep_v_ = nullptr;      // V [3072, rank] BF16 (nullptr for full)
    float* d_v4_leapstep_z_ = nullptr;         // [max_m, rank] FP32 scratch (nullptr for full)
    float* d_v4_leapstep_h_prev_ = nullptr;    // [max_m, 3072] FP32 scratch for x_entry readout
    float* d_v4_leapstep_h_out_ = nullptr;     // [max_m, 3072] FP32 separate lm_head-only output
    size_t v4_leapstep_u_bytes_ = 0;
    size_t v4_leapstep_v_bytes_ = 0;
    size_t v4_leapstep_z_bytes_ = 0;
    size_t v4_leapstep_h_prev_bytes_ = 0;
    size_t v4_leapstep_h_out_bytes_ = 0;
    // Wave-77 F4C: opt-in V4 3x2 rtr_ro macro-ready pass (0 B VRAM & 0 graph nodes when OFF).
    bool v4_macro_rtr_ro_enabled_ = false;
    bool v4_macro_rtr_ro_active_ = false;
    float v4_macro_tau_ = 0.0f;
    bool v4_macro_enable_high_ = true;
    float v4_macro_tau_high_ = -1.0f;
    float v4_macro_tau_max_ = -1.0f;
    float v4_macro_tau_persistent_ = -1.0f;
    bool in_v4_macro_r2_ = false;
    v4_nested::V4MacroBankDevice v4_bank_p2_{};
    v4_nested::V4MacroBankDevice v4_bank_ref_{};
    std::vector<int> v4_macro_nonpair_slot_by_gdp_ord_;
    int v4_macro_num_nonpair_gdp_ = 0;
    float* d_v4_macro_pre_gdp_state_ = nullptr;
    float* d_v4_macro_pre_gdp_conv_ = nullptr;
    float* d_v4_macro_gdp_dl_m0_ = nullptr;
    size_t v4_macro_pre_gdp_state_bytes_ = 0;
    size_t v4_macro_pre_gdp_conv_bytes_ = 0;
    size_t v4_macro_gdp_dl_m0_bytes_ = 0;
    float* d_v4_macro_x_entry_ = nullptr;
    float* d_v4_macro_s_cur_ = nullptr;
    float* d_v4_macro_s_ar_ = nullptr;
    float* d_v4_macro_s_marlin_ = nullptr;
    float* d_v4_macro_marlin_topk_v_ = nullptr;
    int32_t* d_v4_macro_marlin_topk_i_ = nullptr;
    size_t v4_macro_marlin_topk_bytes_ = 0;
    bool v4_macro_p0b_enabled_ = false;
    bool v4_macro_p0b_full_enabled_ = false;
    v4_nested::V4MacroP0bDevice v4_macro_p0b_{};
    void* d_v4_macro_tmp_ = nullptr;
    size_t v4_macro_x_bytes_ = 0;
    size_t v4_macro_tmp_bytes_ = 0;
    int v4_macro_scratch_rows_ = 0;
    uint8_t* d_v4_macro_row_mask_ = nullptr;
    int32_t* d_v4_macro_escalate_flag_ = nullptr;
    int32_t* h_v4_macro_escalate_flag_ = nullptr;
    // Wave-87 T2: Stage-1.5 halt_head tap-parity (D2) & Zero-LMHead certified Pass-3 skip (D1).
    bool v4_halt_tap_parity_ = false;
    // Wave-91 T2: opt-in zero-KL-drift V4 3x2 rtr_ro optimizations (NEFON_V4_MACRO_R2_W91_OPT=1, default 0).
    bool v4_macro_r2_w91_opt_ = false;
    // Wave-96: NEFON_V4_MACRO_R2_TOPK_REUSE (default 0; 8 x max_M x topk allocated only when enabled).
    bool v4_macro_r2_topk_reuse_ = false;
    bool v4_macro_r2_topk_active_here_ = false;
    int32_t* d_v4_macro_r2_topk_idx_ = nullptr;
    int32_t* d_v4_macro_r2_topk_counts_ = nullptr;
    size_t v4_macro_r2_topk_idx_bytes_ = 0;
    size_t v4_macro_r2_topk_counts_bytes_ = 0;
    int v4_macro_r2_topk_cap_m_ = 0;
    const float* active_v4_macro_next_film_gamma_ = nullptr;
    const float* active_v4_macro_next_film_beta_ = nullptr;
    bool v4_zero_lmhead_cert_skip_ = false;
    bool v4_zero_lmhead_cert_skip_active_ = false;
    float v4_zero_lmhead_eps_ = 0.05f;
    float v4_zero_lmhead_rmax_ = 0.0f;
    float v4_zero_lmhead_banach_l_ = 0.6f;
    uint8_t* d_v4_cert_mask_ = nullptr;       // [8, 8] bytes (64 B, allocated only when cert_skip active)
    int32_t* d_v4_p3_skip_all_ = nullptr;     // [8] int32 (32 B, pair-local Pass-3 early-exit flag)
    // Wave-93 T1 (W93-R2-A): Sound post-Block-39 V4 3x2 Zero-LMHead macro-halt cert (strictly default-off).
    bool v4_macro_zero_lmhead_halt_ = false;
    bool v4_macro_zero_lmhead_halt_active_ = false;
    float v4_macro_zero_lmhead_delta_h_ = 0.0f;
    std::string v4_zero_lmhead_norms_path_;
    float v4_macro_zlh_r_max_ = hf::nemochonk::v4_macro_zlh::kDefaultScalarRMax;
    float v4_macro_zlh_r_max2_ = hf::nemochonk::v4_macro_zlh::kDefaultScalarRMax;
    int32_t v4_macro_zlh_r_max_id_ = -1;
    float* d_v4_macro_zlh_row_l2_ = nullptr;  // [vocab_size] FP32 (+576 KiB for V=147456 when norms file loaded)
    size_t v4_macro_zlh_row_l2_bytes_ = 0;
    bool v4_macro_rtr_ro_step_active(int M) const noexcept;
    // Wave-114-B: read-only FastLoop M=8 control-plane hook (no-op unless NEFON_V4_FASTLOOP_M8=1).
    // Called after the sampler decided n_acc; never touches GPU state, tokens, commits or launches.
    void fastloop_m8_observe_verify_step(
        int M, int K, int n_acc, int64_t base_pos, const int64_t* toks,
        bool grammar_row_mask, float temperature) noexcept;
    // Wave-116 Track A: FastLoop M=8 fused data-plane gate classifier (no-op unless NEFON_V4_FASTLOOP_M8_FUSED=1).
    // Called right after the W114-B observer; never touches GPU state, tokens, commits or launches.
    void fastloop_m8_fused_observe_verify_step(
        int M, int K, int n_acc, int64_t base_pos, const int64_t* toks,
        bool grammar_row_mask, float temperature) noexcept;
    fastloop_m8_fused::FusedController::StepInput fastloop_step_input(
        int M, int64_t base_pos, bool grammar_row_mask, float temperature) noexcept;
    void destroy_v4_macro_r2_graphs() noexcept;
    // Wave-121 Track A: one captured graph per FastLoop round (NEFON_V4_FASTLOOP_M8_GRAPH=1).
    struct FastloopRound {
        int past_len = 0;
        bool sparse = false, hist11 = false;
        int mqa_splits = 1;
        bool fused_argmax = false;
        fastloop_m8_fused::FastLoopM8FusedGraphKey key{};
    };
    void destroy_fastloop_m8_graphs() noexcept;
    bool fastloop_graph_gates_ok(int past_len, int M) const noexcept;
    int fastloop_graph_draft(fastloop_m8_fused::DraftMode mode);
    void emit_fastloop_round(const FastloopRound& r, const std::function<void(int)>& emit_trunk);
    bool launch_fastloop_round(const FastloopRound& r, const std::function<void(int)>& emit_trunk);
    void finish_fastloop_round(int k_micro, int tier);
    void run_block_fastloop_m8(
        int b, int past_len_back,
        const float* next_r1, const float* next_nw1, float* next_out1,
        const float* next_r2, const float* next_nw2, float* next_out2,
        bool dsa_sparse_mode, bool dsa_use_hist11, int dsa_mqa_splits,
        int v4_speed_pair_slot, int v4_speed_role);
    void emit_v4_macro_mtp_prep_and_kv(int M, bool batch_dig);
    void emit_v4_macro_r2_body(
        int M, int past_len, bool v_sparse, bool v_hist11, int v_mqa_splits,
        bool v_fused_argmax, bool v_skip_argmax, bool v_mtp_spec, bool v_greedy_commit,
        float step_v4_macro_tau);
    // Wave-77 Deliverable 2: opt-in MTP-4b RWF + Wiener logit fusion (0 B VRAM when defaults 0.0 / 1.0).
    float mtp_rwf_w_ = 0.0f;
    float wiener_alpha_ = 1.0f;
    int mtp_rwf_valid_row_ = -1;
    void apply_mtp_rwf_wiener_if_enabled(
        float* d_logits, int M, bool in_verify,
        const float* d_mtp_dh16_logits = nullptr) const;
    struct SchnellspurBuffers {
        float*   d_pre_gdp       = nullptr;
        float*   d_pre_conv      = nullptr;
        float*   d_pre_trunk_hid = nullptr;
        float*   d_pre_v4_gdp    = nullptr;
        float*   d_pre_v4_conv   = nullptr;
        // Wave-89 Track 3: lazily allocated ONLY when NEFON_SCHNELLSPUR_V4=1 &&
        // v4_readonly_ghost_ && gdp_deltalog_active_ (0 B when flags are 0).
        // Single-pair sliced DeltaLog-Ghost scratch for K<=32 (M<=33, 5 slices x <=8 rows).
        float*   d_v4_burst_pre_ssm  = nullptr;
        float*   d_v4_burst_pre_conv = nullptr;
        float*   d_v4_burst_dl_m0    = nullptr;
        float*   d_v4_burst_dl_rows  = nullptr;
        int32_t* d_argmax        = nullptr;
        size_t   pre_gdp_elems       = 0;
        size_t   pre_conv_elems      = 0;
        size_t   pre_trunk_hid_elems = 0;
        size_t   pre_v4_gdp_elems    = 0;
        size_t   pre_v4_conv_elems   = 0;
        size_t   v4_burst_pre_ssm_elems  = 0;
        size_t   v4_burst_pre_conv_elems = 0;
        size_t   v4_burst_dl_m0_elems    = 0;
        size_t   v4_burst_dl_rows_elems  = 0;
        bool     allocated           = false;
    };
    SchnellspurBuffers ss_{};
    bool in_schnellspur_v4_burst_ = false;
    bool ensure_schnellspur_buffers(bool need_v4_burst_ghost = false) noexcept;
    void release_schnellspur_buffers() noexcept;
    void compute_schnellspur_argmax(int M, int32_t* h_argmax_out);
    bool compute_schnellspur_sampled_verify(
        const int64_t* draft_ids,
        int draft_k,
        const hf::nemochonk::schnellspur::SampledBurstParams& sp,
        int& out_accepted_len,
        int32_t& out_bonus_token,
        uint64_t& out_rng_state);
    bool verify_schnellspur_burst_impl(
        int64_t pending_token,
        const int64_t* draft_ids,
        int draft_k,
        const hf::nemochonk::schnellspur::SampledBurstParams* sampled_params,
        hf::nemochonk::schnellspur::EngineBurstOut& out);
    double vram_tail_gbps_ = 0.0;
    bool wddm_eviction_detected_ = false;
    std::atomic<int> prefill_done_toks_{0};
    std::atomic<int> prefill_total_toks_{0};
    std::function<void(int done, int total)> prefill_progress_cb_;
    bool agspec_sam_enabled_ = false;
    struct AgspecState;
    std::unique_ptr<AgspecState> agspec_;
    bool chdsg_spec_verify_ = false;
    CostBasedDraftPlanner chdsg_tree_planner_{};
    TreeNodeSpec chdsg_last_tree_nodes_[CostBasedDraftPlanner::MAX_K]{};
    int chdsg_last_tree_count_ = 0;
    uint8_t chdsg_last_tree_mask_ = 0;
    bool in_v4_micro_m1_pair_ = false;
    bool v4_m2_raw_topk_valid_ = false;
    bool v4_m2_eu_stash_valid_ = false;
    int v4_m2_stash_qo_ = -1;
    int v4_m2_stash_m_ = 0;
    void* d_v4_m2_topk_slab_ = nullptr;
    uint8_t* d_v4_m2_eu_staging_ = nullptr;
    size_t v4_m2_eu_staging_bytes_ = 0;
    const uint8_t* v4_m2_eu_kv_ptr_ = nullptr;
    const int32_t* v4_m2_eu_topk_ptr_ = nullptr;
    uint8_t* d_v4_m2_eu_kv_ = nullptr;
    int32_t* d_v4_m2_eu_topk_ = nullptr;
    int32_t* d_v4_m2_raw_topk_ = nullptr;
    int32_t* d_v4_m2_raw_counts_ = nullptr;
    size_t v4_m2_topk_slab_bytes_ = 0;
    size_t v4_m2_eu_kv_bytes_ = 0;
    size_t v4_m2_eu_topk_bytes_ = 0;
    int v4_m2_raw_topk_cap_m_ = 0; // Wave-80 P2-A: lifted up to 256 rows for prefill tail reuse
    v4_nested::M2FfnMode v4_m2_ffn_mode_ = v4_nested::M2FfnMode::Full;
    v4_nested::M2FfnMode v4_prefill_m2_ffn_mode_ = v4_nested::M2FfnMode::Full;
    float v4_halt_tau_ = 0.0f;
    float v4_micro_skip_tau_ = 0.0f;
    bool v4_bank_bf16_ = false;
    bool v4_w80_fused_ = false;              // Wave-80 V4 Sub-11ms fused M-shared + Q1 LC-DMoE (NEFON_V4_W80_FUSED=1)
    bool v4_w84_fused_m4_ = false;           // Wave-84 Track A fused single-launch BF16 M=4..6 (NEFON_V4_W84_FUSED_M4=1)
    bool v4_bridges_multicta_ = false;       // W106-T10: NEFON_V4_BRIDGES_MULTICTA (default 0)
    float* d_v4_routed_out_ = nullptr;       // [8, 3072] FP32 (96 KiB, RegionTable + QueueAffinity::RoutedMoE)
    size_t v4_routed_out_bytes_ = 0;
    v4_nested::V4MicroBankDevice v4_bank_micro_{};
    // Optional PostHocHaltHead device weights (null unless the adapter carries them).
    void* d_v4_halt_base_ = nullptr;
    size_t v4_halt_bytes_ = 0;
    v4_nested::HaltHeadView v4_halt_dev_{};
    int* d_v4_any_active_ = nullptr;
    uint8_t* d_v4_micro_skip_flags_ = nullptr;
    std::string v4_cache_class_id_;
    uint64_t v4_cache_class_id_u64_ = 0;
    Hash128 v4_cache_class_hash_{};
    float* d_v4_gdp_state_ = nullptr;
    float* d_v4_gdp_conv_state_ = nullptr;
    size_t v4_ssm_layer_elems_ = 0;
    size_t v4_conv_layer_elems_ = 0;
    size_t v4_gdp_state_stride_ = 0;
    size_t v4_gdp_conv_stride_ = 0;
    float* d_v4_pair_p_ = nullptr;
    float* d_v4_pair_tmp_ = nullptr;
    int32_t* d_v4_m1_topk_ids_ = nullptr;
    float* d_v4_m1_topk_w_ = nullptr;
    int v4_scratch_rows_ = 0;
    // Dedicated 8-pair m2 Batch-MTP delta slab (never aliases the canonical idle ring or WY shadow).
    uint8_t* d_v4_batch_gdp_delta_slab_ = nullptr;
    size_t v4_batch_gdp_delta_slab_bytes_ = 0;
    size_t v4_batch_gdp_delta_layer_bytes_ = 0;
    size_t v4_batch_gdp_delta_kn_off_ = 0;
    size_t v4_batch_gdp_delta_dv_off_ = 0;
    size_t v4_batch_gdp_delta_g_off_ = 0;
    size_t v4_batch_gdp_delta_qkv_off_ = 0;
    int v4_batch_gdp_delta_max_drafts_ = 0;
    // Wave-58/64 V4 Same-Step Commit/Ghost Speed Bridges (NEFON_V4_SPEED_BRIDGES=1 opt-in)
    bool v4_speed_enabled_ = false;
    bool v4_speed_has_gate_ = false;
    bool v4_speed_has_lc_ = false;
    bool v4_speed_has_cd_ = false;
    bool v4_speed_has_dh_ = false;
    int v4_speed_dh_cols_ = 0;               // 16384 when v4_cd_dab U_cd [16384,16] loaded
    float v4_pre_block2_tau_ = 0.50f;
    bool v4_pre_block2_tau_explicit_ = false;
    float v4_request_effort_scalar_ = 0.50f;  // none=0.0, low=0.25, med=0.50, high=0.75, max/persist=1.0
    float v4_request_auto_tau_ = 0.675f;      // auto tau when NEFON_V4_PRE_BLOCK2_TAU is unset
    bool v4_speed_mask_computed_for_step_ = false;
    int v4_speed_row_cap_ = 0;
    uint16_t* d_v4_speed_blob_ = nullptr;    // arena-allocated before freeze()
    uint16_t* d_v4_h_keep_fp16_ = nullptr;   // [8, v4_speed_row_cap_, 768] FP16 bits
    float* d_v4_z1_ = nullptr;               // [8, v4_speed_row_cap_, 768] FP32
    float* d_v4_r1_ = nullptr;               // [8, v4_speed_row_cap_, 512] FP32
    uint8_t* d_v4_speed_mask_ = nullptr;     // [v4_speed_row_cap_] active byte mask
    float* d_v4_cd_out_ = nullptr;           // [v4_speed_row_cap_, 3072] FP32
    float* d_v4_dh_delta_ = nullptr;         // [v4_speed_row_cap_, 16384] FP32
    float* d_v4_speed_mid_ = nullptr;        // [v4_speed_row_cap_, 64] FP32 (2-stage CD/DH + W80 gate scratch)
    size_t v4_speed_mid_bytes_ = 0;
    void* d_v4_lc_mcta_scratch_ = nullptr;   // W106-T10: ~27 KiB LC-DMoE multi-CTA scratch (only when NEFON_V4_BRIDGES_MULTICTA=1)
    size_t v4_lc_mcta_scratch_bytes_ = 0;
    int32_t* d_v4_gate_done_ = nullptr;      // [1] lock-free last-CTA arrival counter for W80 M-shared gate
    float* d_v4_gate_scalars_ = nullptr;     // [v4_gate_scalars_cap_rows_, 4] FP32 (128 B @ M<=8, 256 B @ M<=16 outside arena_)
    float* h_v4_gate_scalars_pinned_ = nullptr; // [v4_gate_scalars_cap_rows_, 4] FP32 pinned host staging
    int v4_gate_scalars_cap_rows_ = 0;       // W108-G: allocated row cap (max(8, verify_buf_rows_))
    float v4_prev_draft_probs_[8] = {};      // causal per-draft-step top-1 probs from previous draft
    int v4_prev_draft_prob_count_ = 0;
    float v4_prev_draft_entropies_[8] = {};  // Wave-96: exact Shannon entropy H_DH20K per draft step
    int v4_prev_draft_entropy_count_ = 0;
    float v4_prev_step_entropy_ = 0.0f;      // causal previous target step nat entropy [0, 12]
    void upload_v4_gate_scalars(int M) noexcept;
    void update_v4_prev_step_entropy_from_logits(const float* logits, int V) noexcept;
    void update_v4_prev_step_entropy_from_topk(const TopKLogprobRowOut& row) noexcept;
    void sync_v4_speed_mask_row0(int src_row) noexcept;
    void release_v4_speed_bridges() noexcept;

    // Wave-85 T3: EAGLE-3 WideRes-Tap MTP-v5 residual adapter (NEFON_MTP_WIDERES_TAP_ENABLE=1 + PATH)
    // Zero B VRAM, 0 files opened, 0 extra launches when OFF.
    void init_mtp_wideres_tap_if_enabled();
    void release_mtp_wideres_tap() noexcept;
    bool mtp_wideres_tap_needs_mid_hiddens() const noexcept {
        return mtp_wideres_tap_active_ && mtp_wideres_tap_cfg_.needs_mid_hiddens();
    }
    bool mtp_wideres_tap_needs_depth_key() const noexcept {
        return mtp_wideres_tap_active_ && mtp_wideres_tap_cfg_.needs_depth_graph_key();
    }
    void capture_mtp_wideres_tap_mid_hidden(int b, int M, bool last_row_only) noexcept;
    void prepare_mtp_wideres_tap_from_row(int wr_row, int mid_row, const float* h39_src) noexcept;
    void prepare_mtp_wideres_tap_from_greedy(int M, const int32_t* d_argmax, const int32_t* d_toks) noexcept;
    void prepare_mtp_wideres_tap_from_dacc(int M, const int32_t* d_wy_accept_count) noexcept;
    void prepare_mtp_wideres_tap_from_sampled(int M, const GpuSampleRowOut* d_sample_out) noexcept;
    void apply_mtp_wideres_tap_residual(const float*& h_prev, int depth, const int32_t* d_early_stop) noexcept;
    bool mtp_wideres_tap_active_ = false;
    mtp_wideres_tap::TapConfig mtp_wideres_tap_cfg_{};
    mtp_wideres_tap::TapVramBudget mtp_wideres_tap_budget_{};
    int eagle3_tap_row_cap_ = 0;
    uint16_t* d_eagle3_w_down_ = nullptr;   // BF16 [rank, in_streams * dim]
    uint16_t* d_eagle3_w_up_ = nullptr;     // BF16 [dim, rank]
    float* d_tap_verify_h12_ = nullptr;     // FP32 [row_cap, dim] (multitap / hybrid only)
    float* d_tap_verify_h27_ = nullptr;     // FP32 [row_cap, dim] (multitap / hybrid only)
    float* d_eagle3_last_tap_ = nullptr;    // FP32 [in_streams, dim] (RMS-normed)
    float* d_eagle3_z_ = nullptr;           // FP32 [rank]
    float* d_eagle3_delta_ = nullptr;       // FP32 [dim]
    float* d_eagle3_out_ = nullptr;         // FP32 [dim]
    int longctx_8m_l3_mode_ = 0; // 0=off, 1=vcache, 2=hashneedle, 3=hybrid
    std::unique_ptr<longctx_8m_hub::LongCtx8MHub> longctx_8m_hub_;
    std::vector<int32_t> longctx_8m_tok_i32_;
    std::vector<int32_t> longctx_8m_hist_i32_;
    int32_t longctx_8m_recent_toks_[4] = {0, 0, 0, 0};
    int longctx_8m_recent_count_ = 0;
    std::vector<int32_t> longctx_8m_vcache_built_blocks_;
    uint64_t longctx_8m_ingested_ = 0;
    uint64_t longctx_8m_hn_queries_ = 0;
    uint64_t longctx_8m_hn_hits_ = 0;
    uint64_t longctx_8m_hn_injected_ = 0;
    uint64_t longctx_8m_vc_queries_ = 0;
    uint64_t longctx_8m_vc_blocks_scanned_ = 0;
    float vcache_alpha_ = 0.10f;

    // ---- W30B-Wire: CLS-v2 Hippocampus Register + MFlashKV (ALL default OFF, outside arena_) ----
    void init_cls_v2_hippocampus_if_enabled();
    void release_cls_v2_hippocampus() noexcept;
    void log_and_reset_cls_v2_hippocampus_stats() noexcept;
    void admit_cls_v2_tokens(const int64_t* tokens, int n, int base_pos,
                             const float* top4_probs_opt = nullptr, float p_actual_opt = 0.0f) noexcept;
    void update_cls_v2_pending_from_topk_lp(const TopKLogprobRowOut& row) noexcept;
    void update_cls_v2_pending_from_logits(const float* logits, int V, int64_t actual_tok = -1) noexcept;
    void admit_cls_v2_verify_rows(const int64_t* toks, int n_emit, int base_pos,
                                  const TopKLogprobRowOut* lp_rows,
                                  const float* host_logits_base, int V) noexcept;
    void maybe_inject_cls_v2_row0(int32_t* sel_ids, int32_t* sel_cnt, int32_t causal_end, int32_t cap) noexcept;
    bool cls_v2_hippo_enabled_ = false;
    std::unique_ptr<cls_v2::ClsV2HippocampusRegister> cls_v2_hippo_;
    std::vector<uint32_t> cls_v2_pinned_scratch_;
    std::vector<int32_t> cls_v2_hist_i32_;
    std::vector<int32_t> cls_v2_peak_positions_;
    float cls_v2_pending_top4_[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    float cls_v2_pending_p_actual_ = 0.25f;
    bool cls_v2_pending_valid_ = false;
    int32_t cls_v2_recent_toks_[4] = {0, 0, 0, 0};
    int cls_v2_recent_count_ = 0;
    uint64_t cls_v2_bloom_checks_ = 0;
    uint64_t cls_v2_spills_ = 0;
    uint64_t cls_v2_injected_ = 0;

    void init_mflashkv_if_enabled();
    void release_mflashkv() noexcept;
    void log_and_reset_mflashkv_stats() noexcept;
    void reset_mflashkv_state() noexcept;
    void mflashkv_build_layer_pages(int qo, int idx_o, int past_len, int end_pos,
                                    int slot = 0, int slab_base = 0) noexcept;
    void mflashkv_maybe_issue_lookahead(int cur_block_idx, int M, int past_len,
                                        const int32_t* slot_ids = nullptr,
                                        const int32_t* row_lens = nullptr);
    bool mflashkv_try_consume_layer(int qo, int idx_o, int M, int past_len,
                                    const float* q4_f32, const float* w4_f32,
                                    int32_t* out_topk_ids, int32_t* out_cnt, int topk_cap,
                                    int slot = 0, int slab_base = 0,
                                    bool update_last_q = true) noexcept;
    size_t mflashkv_sl_idx(int slot, int qo) const noexcept {
        const size_t n_dsa = static_cast<size_t>(std::max(1, cfg_.num_dsa_layers));
        const int s = (slot >= 0 && slot < mflashkv_num_slots_) ? slot : 0;
        return static_cast<size_t>(s) * n_dsa + static_cast<size_t>(qo);
    }
    void run_avx512_slab_batch_idx(
        int qo, int idx_o, int M, int idx_h, int idx_d, int topk_cap,
        bool idx_pageable, bool allow_mflashkv,
        const int32_t** out_host_sel_matrix, const int32_t** out_host_sel_counts,
        bool upload_to_device);
    int32_t& cpu_idx_built_blocks_at(int idx_o, int slot = 0) noexcept {
        const int n_s = batch_slab_mode_ ? std::max(1, max_batch_slots_) : 1;
        const int s = (slot >= 0 && slot < n_s) ? slot : 0;
        return cpu_idx_built_blocks_[static_cast<size_t>(idx_o) * static_cast<size_t>(n_s) + static_cast<size_t>(s)];
    }
    bool mflashkv_enabled_ = false;
    int mflashkv_num_slots_ = 1;
    int mflashkv_cache_mib_ = 64;
    std::string mflashkv_nvme_path_;
    std::unique_ptr<mflashkv::MFlashClockPageCache> mflashkv_cache_;
    std::unique_ptr<mflashkv::MFlashLookaheadPredictor> mflashkv_pred_;
    std::unique_ptr<mflashkv::AsyncPrefetchQueue> mflashkv_ioq_;
    std::unique_ptr<mflashkv::NvmeFileTier> mflashkv_nvme_;
    std::vector<mflashkv::MFlashPageIndex> mflashkv_indexes_;
    std::vector<int32_t> mflashkv_built_pages_;
    std::vector<float> mflashkv_last_q4_;
    std::vector<float> mflashkv_last_w4_;
    std::vector<uint8_t> mflashkv_has_last_q_;
    std::vector<std::vector<uint32_t>> mflashkv_pref_ids_;
    std::vector<std::vector<uint32_t>> mflashkv_pref_pins_;
    std::vector<std::shared_ptr<mflashkv::PrefetchBatchHandle>> mflashkv_pending_;
    std::vector<std::vector<uint32_t>> mflashkv_fetch_ids_;
    std::vector<std::vector<mflashkv::MFlashKvPage4K*>> mflashkv_fetch_dsts_;
    std::vector<std::function<bool(uint32_t, mflashkv::MFlashKvPage4K*)>> mflashkv_read_fns_;
    std::vector<uint32_t> mflashkv_resel_ids_;
    std::vector<uint32_t> mflashkv_resel_slots_;
    size_t mflashkv_pages_per_layer_ = 0;
    uint64_t mflashkv_steps_ = 0;
    uint64_t mflashkv_cache_lookups_ = 0;
    uint64_t mflashkv_cache_hits_ = 0;
    uint64_t mflashkv_rescued_pages_ = 0;
    double mflashkv_sum_io_ms_ = 0.0;
    double mflashkv_sum_exposed_ms_ = 0.0;
    // W51: wall time actually blocked in mflashkv_ioq_->wait_batch (host-side measurement).
    double mflashkv_sum_io_block_ms_ = 0.0;
    uint64_t mflashkv_io_blocks_ = 0;
    std::string mflashkv_l4_wq_path_;
    std::unique_ptr<mflashkv::MFlashSylvesterL4Predictor> mflashkv_sylvester_l4_;
    std::vector<int> mflashkv_dsa_block_idx_;
    std::vector<std::vector<float>> mflashkv_l4_q_norm_w_;
    std::vector<std::vector<float>> mflashkv_l4_q_norm_b_;
    float* h_mflashkv_src_pinned_ = nullptr; // [dim] pinned D2H scratch (only when Sylvester L-4 loaded)
    uint64_t mflashkv_sylvester_l4_queries_ = 0;

    // Wave-49A Item 5: Zero-sync event-driven async MFlashKV L-4 lookahead worker
    struct MFlashLookaheadJob {
        int qo = -1;
        int idx_o = -1;
        int M = 0;
        int past_len = 0;
        int copy_rows = 0;
        bool use_sylvester = false;
        bool batched_slots = false;
        int32_t slot_ids[8] = {};
        int32_t row_lens[8] = {};
        uint64_t epoch = 0;
    };
    bool mflashkv_async_lookahead_ = true; // NEFON_MFLASHKV_ASYNC_PREFETCH (default 1)
    static constexpr int kMFlashMaxDsaLayers = 8;
    float*      h_mflashkv_src_ring_[kMFlashMaxDsaLayers] = {};
    cudaEvent_t ev_mflashkv_src_[kMFlashMaxDsaLayers] = {};
    std::mutex  mflashkv_la_mtx_;
    std::condition_variable mflashkv_la_cv_;
    std::condition_variable mflashkv_la_done_cv_;
    std::deque<MFlashLookaheadJob> mflashkv_la_queue_;
    std::thread mflashkv_la_thread_;
    bool        mflashkv_la_stop_ = false;
    uint64_t    mflashkv_issued_epoch_[kMFlashMaxDsaLayers] = {};
    std::atomic<uint64_t> mflashkv_done_epoch_[kMFlashMaxDsaLayers]{};
    std::exception_ptr mflashkv_la_error_[kMFlashMaxDsaLayers]{}; // published with done_epoch
    std::mutex  mflashkv_cache_mtx_;

    void mflashkv_start_lookahead_worker();
    void mflashkv_stop_lookahead_worker() noexcept;
    void mflashkv_wait_layer_lookahead(int qo) noexcept;
    void mflashkv_drain_all_lookahead() noexcept;
    void mflashkv_execute_lookahead_job(const MFlashLookaheadJob& job);

    // ---- W31-3: Opt-in per-segment HIP graphs for non-DSA GDP segments on 8M pageable (default OFF) ----
    struct Seg8mBlockRange {
        int start = 0; // inclusive
        int end = 0;   // exclusive
    };
    // W56B: equality is structural. active_slot is GONE from the key on purpose -- seg8m is now
    // restricted to M <= min(verify_buf_rows_, 8), where can_run_wy_wmma (M >= 32) never fires and
    // every GDP kernel reads d_gdp_ring_slot_ / d_gdp_wy_committed_idx_ through a device pointer.
    // So the ring slot is never baked into a capture, and one graph serves all ring rotations.
    struct Seg8mGraphKey {
        int seg_idx = -1;
        int M = 0;
        bool save_spec_hist = false;
        int lora_variant = 0;
        bool has_think_ptr = false;
        bool wide_res_fp24 = false;
        bool has_decensor = false;
        bool decensor_in_think = false;
        bool v4_enabled = false;
        bool v4_active_here = false;
        bool in_v4_macro_r2 = false;
        uint64_t decensor_hi = 0;
        uint64_t decensor_lo = 0;
        uint64_t v4_class_hi = 0;
        uint64_t v4_class_lo = 0;
        const void* streams_ptr = nullptr;
        const void* streams_hi_ptr = nullptr;
        const void* streams_lo_ptr = nullptr;
        // Wave-111C: support spectral-anchor pulse & fused embed+wr_init preamble in seg8m[0].
        bool gdp_spectral_anchor_armed = false;
        bool has_dev_emb_preamble = false;
        bool operator==(const Seg8mGraphKey&) const = default;
    };
    struct Seg8mGraphEntry {
        Seg8mGraphKey key{};
        cudaGraphExec_t exec = nullptr;
    };
    struct Seg8mV4PairGraphKey {
        int pair_slot = -1;   // 0..7
        int stage = -1;       // 0=Gdp1, 1=Mid(P+K1+Gdp2), 2=Post(K2+NextRead), 13=Fused c2_r3+Gdp3
        int M = 0;
        bool save_spec_hist = false;
        int m2_ffn_mode = 0;
        int lora_variant = 0;
        bool has_think_ptr = false;
        bool wide_res_fp24 = false;
        bool has_decensor = false;
        bool decensor_in_think = false;
        uint64_t decensor_hi = 0;
        uint64_t decensor_lo = 0;
        uint64_t v4_class_hi = 0;
        uint64_t v4_class_lo = 0;
        const void* next_r1 = nullptr;
        const void* next_r2 = nullptr;
        const void* streams_ptr = nullptr;
        const void* streams_hi_ptr = nullptr;
        const void* streams_lo_ptr = nullptr;
        int eff_k_micro = 2;
        bool restore_rows = false;
        bool v4_lc_use_silu = false;
        // Wave-110B: complete V4 dynamic state in pair graph key (zero cross-request poisoning)
        float v4_gate_tau = -1.0f;
        float v4_halt_tau = 0.0f;
        float v4_micro_skip_tau = 0.0f;
        bool v4_speed_pair_ok = false;
        bool v4_tau0_fast = false;
        int v4_pair_mall_cache = 0;
        bool c2_r3_fused = false;
        bool ps0_gate_folded = false;
        bool v4_w80_fused = false;
        bool v4_w84_fused_m4 = false;
        bool v4_bank_bf16 = false;
        bool gdp_spectral_anchor_armed = false;
        bool operator==(const Seg8mV4PairGraphKey&) const = default;
    };
    struct Seg8mV4PairGraphEntry {
        Seg8mV4PairGraphKey key{};
        cudaGraphExec_t exec = nullptr;
    };
    struct Seg8mDsaPreGraphEntry {
        w110b_v4_seg::V4SegDsaPreGraphKey key{};
        cudaGraphExec_t exec = nullptr;
    };
    struct Seg8mDsaMidMoeGraphEntry {
        w110b_v4_seg::V4SegDsaMidMoeGraphKey key{};
        cudaGraphExec_t exec = nullptr;
    };
    struct Seg8mDsaPostGraphEntry {
        w110b_v4_seg::V4SegDsaPostGraphKey key{};
        cudaGraphExec_t exec = nullptr;
    };
    struct Seg8mTailGraphEntry {
        w110b_v4_seg::V4SegTailGraphKey key{};
        cudaGraphExec_t exec = nullptr;
    };
    bool seg8m_graphs_enabled_ = false;
    bool v4_seg_graphs_enabled_ = false;
    bool v4_seg_moe_pro7_overlap_ = false;
    bool v4_seg_tail_ingraph_commit_ = false;
    bool v4_seg_in_graph_staging_ = false;
    bool seg8m_dsa_pro7_graph_active_ = false;
    bool seg8m_v4_active_here_ = false;
    std::vector<Seg8mBlockRange> seg8m_ranges_;
    std::vector<Seg8mGraphEntry> seg8m_graph_cache_;
    std::vector<Seg8mGraphEntry> seg8m_single_gdp_graph_cache_;
    std::vector<Seg8mV4PairGraphEntry> seg8m_v4_pair_graph_cache_;
    std::vector<Seg8mDsaPreGraphEntry> seg8m_dsa_pre_graph_cache_;
    std::vector<Seg8mDsaMidMoeGraphEntry> seg8m_dsa_mid_moe_graph_cache_;
    std::vector<Seg8mDsaPostGraphEntry> seg8m_dsa_post_graph_cache_;
    std::vector<Seg8mTailGraphEntry> seg8m_tail_graph_cache_;
    // ---- W144-A: segB4 state (NEFON_B4_SEG_PRO7_SPLITK=1, default OFF; 0 B VRAM when OFF) ----
    struct SegB4GraphKey {
        int lo = -1;                          // inclusive block index of the captured run
        int hi = -1;                          // exclusive block index
        int M = 0;
        int prefix_k = 0;                     // batch_prefix_k (host scalar into run_block_multi)
        int max_suf_append = 0;               // batch_max_suf_append
        int lora_variant = 0;
        bool lora_active = false;
        bool has_decensor = false;
        bool decensor_in_think = false;
        bool wide_res_fp24 = false;
        int v4_k_micro = 0;
        bool mask_reserved = false;
        bool gdp_spectral_anchor_armed = false;
        const void* streams_ptr = nullptr;
        const void* streams_hi_ptr = nullptr;
        const void* streams_lo_ptr = nullptr;
        const void* batch_pkt_ptr = nullptr;  // d_batch_pkt_ (fixed boot-registered device packet)
        uint64_t slot_perm_key = 0;           // bd_slot_perm_key / verify perm key
        hf::nemochonk::w123::B4SpillGraphKeyExt w123{};  // tier/stride/bucket/slots/adapter/depth/gen/vram_idx_pool
        bool operator==(const SegB4GraphKey&) const = default;
    };
    bool w144a_segb4_enabled_ = false;        // NEFON_B4_SEG_PRO7_SPLITK
    int  w144a_segb4_cache_cap_ = hf::nemochonk::w144a::kSegB4CacheCapMax;  // always bounded (<= 32)
    hf::nemochonk::w144a::SegB4Plan w144a_segb4_plan_{};   // 9-segment plan over blocks_ (init-time)
    std::vector<hf::nemochonk::w144a::SegB4BlockSpec> w144a_segb4_specs_;  // init-time block topology mirror
    hf::nemochonk::w144a::SegB4GraphCache<SegB4GraphKey, cudaGraphExec_t> segb4_graph_cache_{hf::nemochonk::w144a::kSegB4CacheCapMax};
    // Per-step executor state (engine thread only).
    bool w144a_segb4_step_active_ = false;    // this step runs the 9-segment executor
    bool w144a_segb4_dsa_rpc_fired_ = false;  // in-body batch RPC succeeded for the current DSA block
    bool w144a_segb4_poisoned_ = false;       // state machine went Invalid: eager for the rest of the step
    hf::nemochonk::w144a::SegB4Boundary w144a_segb4_boundary_{};  // pure state machine instance
    hf::nemochonk::w144a::SegB4StepReject w144a_segb4_last_reject_ = hf::nemochonk::w144a::SegB4StepReject::Disabled;
    // Host scalars the captured run_block_multi body is keyed on (saved at begin_step).
    int w144a_segb4_M_ = 0;
    int w144a_segb4_past_len_ = 0;
    int w144a_segb4_mqa_splits_ = 1;
    bool w144a_segb4_sparse_ = false;
    bool w144a_segb4_hist11_ = false;
    int w144a_segb4_prefix_k_ = 0;
    int w144a_segb4_max_suf_append_ = 0;
    int w144a_segb4_max_row_len_ = 0;
    uint64_t w144a_segb4_perm_key_ = 0;
    bool w144a_segb4_gdp_commit_ = false;
    bool w144a_segb4_v4_active_ = false;    // step_v4_active (local of the caller) for pair-aware runs / key
    w110b_v4_seg::V4SegInvalidationSnapshot seg8m_inval_snap_{};
    int seg8m_lora_variant_ = -1;
    bool seg8m_has_think_ptr_ = false;
    Hash128 seg8m_v4_class_hash_{};
    int seg8m_captured_ = 0;
    uint64_t seg8m_launches_ = 0;
    int seg8m_v4_pair_captured_ = 0;
    uint64_t seg8m_v4_pair_launches_ = 0;
    int seg8m_single_gdp_captured_ = 0;
    uint64_t seg8m_single_gdp_launches_ = 0;
    int seg8m_dsa_pre_captured_ = 0;
    uint64_t seg8m_dsa_pre_launches_ = 0;
    int seg8m_dsa_mid_moe_captured_ = 0;
    uint64_t seg8m_dsa_mid_moe_launches_ = 0;
    int seg8m_dsa_post_captured_ = 0;
    uint64_t seg8m_dsa_post_launches_ = 0;
    int seg8m_tail_captured_ = 0;
    uint64_t seg8m_tail_launches_ = 0;
    // Wave-111C: lock-free telemetry counters for /health (zero overhead on hot path).
    std::atomic<uint64_t> v4_seg_graph_hits_{0};
    std::atomic<uint64_t> v4_seg_graph_misses_{0};
    std::atomic<const char*> v4_seg_graph_last_reject_reason_{"none"};
    std::atomic<uint64_t> v4_seg_dsa_hits_{0};
    std::atomic<uint64_t> v4_seg_dsa_misses_{0};
    // Wave-114-B: FastLoop M=8 control plane (opt-in; host-only; zero kernel / VRAM change).
    bool fastloop_m8_enabled_ = false;
    fastloop_m8_wiring::Controller fastloop_m8_{};
    // FUSED arms the observer. EXEC also reserves one bounded solo DeltaLog state slot.
    bool fastloop_m8_fused_enabled_ = false;
    fastloop_m8_fused::FusedController fastloop_m8_fused_{};
    fastloop_m8_fused::ExecWindow fastloop_window_{};
    struct FastloopDraft {
        std::vector<int64_t> ids;
        dh16_tree2::Dh16Top2 top2{};
        int32_t tok = -1;
        float prob = 0, last_prob = 0;
        int np = 0, ne = 0;
        float probs[8]{}, entropy[8]{};
        void swap_with(NemoChonkEngine& e) noexcept {
            std::swap(ids, e.last_draft_ids_);
            std::swap(top2, e.last_draft_top2_);
            std::swap(tok, e.last_draft_d0_tok_);
            std::swap(prob, e.last_draft_d0_prob_);
            std::swap(last_prob, e.last_draft_prob_);
            std::swap(np, e.v4_prev_draft_prob_count_);
            std::swap(ne, e.v4_prev_draft_entropy_count_);
            std::swap(probs, e.v4_prev_draft_probs_);
            std::swap(entropy, e.v4_prev_draft_entropies_);
        }
    } fastloop_draft_;
    float* d_fastloop_shadow_ = nullptr;
    bool fastloop_candidate_ = false, fastloop_ran_ = false;
    fastloop_m8_fused::DraftMode fastloop_draft_mode_ = fastloop_m8_fused::DraftMode::Host;
    // Buffers the two windows address through different rows while the fused trunk is captured.
    struct FastloopView {
        float *mixed, *sc_in, *streams, *x_entry, *s_cur, *gdp, *conv, *dl;
        uint16_t* hi;
        uint8_t* lo;
        int32_t *toks, *pos;
    };
    FastloopView fastloop_view() const noexcept;
    void set_fastloop_view(const FastloopView& v) noexcept;
    FastloopView fastloop_front_{};
    bool fastloop_fused_trunk_ = false;   // run_block_multi hands first passes to run_block_fastloop_m8
    bool fastloop_front_all_sparse_ = false;
    static constexpr int kFastloopGraphSlots = 8;
    fastloop_m8_fused::GraphCache<cudaGraphExec_t, kFastloopGraphSlots> fastloop_graphs_{};
    std::atomic<const char*> v4_seg_dsa_last_reject_reason_{"none"};
    std::atomic<uint64_t> v4_seg_moe_overlap_launches_{0};
    std::atomic<uint64_t> v4_seg_tail_ingraph_commits_{0};
    std::atomic<uint64_t> v4_seg_tail_ingraph_step0_{0};
    std::atomic<int> seg8m_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_launches_atomic_{0};
    std::atomic<int> seg8m_single_gdp_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_single_gdp_launches_atomic_{0};
    std::atomic<int> seg8m_v4_pair_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_v4_pair_launches_atomic_{0};
    std::atomic<int> seg8m_dsa_pre_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_dsa_pre_launches_atomic_{0};
    std::atomic<int> seg8m_dsa_mid_moe_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_dsa_mid_moe_launches_atomic_{0};
    std::atomic<int> seg8m_dsa_post_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_dsa_post_launches_atomic_{0};
    std::atomic<int> seg8m_tail_captured_atomic_{0};
    std::atomic<uint64_t> seg8m_tail_launches_atomic_{0};
    bool sb_second_chunk_ready_ = false;

    // ---- W31B-3C: Opt-in BF16 QKV output from gdp_4out -> gdp_wy_fused_conv_gates_c16_bf16 (default OFF) ----
    bool gdp_4out_bf16_ = false;

    // ---- W31B-3C: Opt-in DFly2.1-Lite INT8 Parallel Block-8 Drafter (post-arena, default OFF) ----
    bool dfly21_active_ = false;
    bool has_dfly21_h_ = false;
    int dfly21_max_k_ = 4;
    float dfly21_conf_gamma_ = 0.7325f;
    int dfly21_b0_ = 0;
    int dfly21_b1_ = 19;
    int dfly21_b2_ = 39;
    std::string dfly21_path_;
    std::unique_ptr<dfly21_rt::DFly21LiteDrafter> dfly21_drafter_;
    float* d_dfly21_verify_h0_ = nullptr;   // [verify_buf_rows_, dim]
    float* d_dfly21_verify_h1_ = nullptr;   // [verify_buf_rows_, dim]
    float* d_dfly21_verify_h2_ = nullptr;   // [verify_buf_rows_, dim]
    float* d_dfly21_last_h0_ = nullptr;     // [dim]
    float* d_dfly21_last_h1_ = nullptr;     // [dim]
    float* d_dfly21_last_h2_ = nullptr;     // [dim]
    float* d_dfly21_anchor_emb_ = nullptr;  // [dim]
    int32_t* d_dfly21_anchor_tok_ = nullptr;// [1]
    float* d_dfly21_corr_h_ = nullptr;      // [8, dim]
    float* d_dfly21_conf_ = nullptr;        // [8]
    int32_t* d_dfly21_draft_toks_ = nullptr;// [8]
    int32_t* d_dfly21_verify_topk_[2] = {nullptr, nullptr}; // [verify_buf_rows_, dsa_topk]
    int32_t* d_dfly21_verify_cnt_[2] = {nullptr, nullptr};  // [verify_buf_rows_]
    int32_t* d_dfly21_last_topk_[2] = {nullptr, nullptr};   // [dsa_topk]
    int32_t* d_dfly21_last_cnt_[2] = {nullptr, nullptr};    // [1]
    bool dfly21_verify_topk_valid_[2] = {false, false};
    bool dfly21_last_topk_valid_[2] = {false, false};
    float* h_dfly21_conf_pinned_ = nullptr;       // [8]
    int32_t* h_dfly21_toks_pinned_ = nullptr;     // [8]
    int32_t* h_dfly21_anchor_tok_pinned_ = nullptr; // [1]
    uint64_t dfly21_calls_ = 0;
    uint64_t dfly21_emitted_ = 0;
    double dfly21_sum_ms_ = 0.0;

    // ---- W32C-5: Opt-in DoLa-APC on tiered M654 head + block-19 h1 (post-arena, default OFF) ----
    bool dola_active_ = false;
    float dola_alpha_ = 0.0f;
    float dola_beta_ = 0.10f;
    int32_t* d_m654_fwd_perm_ = nullptr; // [vocab_size] global_tok -> srow
    float* d_dola_h1_norm_ = nullptr;    // [verify_buf_rows_, dim]
    size_t dola_device_bytes_ = 0;

    // ---- W33-5: Opt-in DICE (TVD=0) + DFly2.1 16K/Graph + shexp_hoist_half + 8M query_topk_batch (ALL default OFF) ----
    bool dice_quota_enabled_ = false;
    bool dice_coupled_seed_enabled_ = true;
    bool dice_dh16_fix_enabled_ = true;
    uint64_t dice_single_seed_ = 0ULL;
    float dice_single_temp_ = 0.0f;
    float dice_single_min_p_ = 0.0f;
    bool dice_single_valid_ = false;
    uint64_t* d_dice_single_seed_ = nullptr; // [1]
    uint64_t* h_dice_single_seed_pinned_ = nullptr; // [1]
    float* d_dice_single_inv_temp_ = nullptr; // [1]
    float* h_dice_single_inv_temp_pinned_ = nullptr; // [1]
    float* d_dice_single_min_p_log_ = nullptr; // [1]
    float* h_dice_single_min_p_log_pinned_ = nullptr; // [1]
    uint64_t dice_slot_seed_[MAX_BATCH_SLOTS] = {};
    float dice_slot_temp_[MAX_BATCH_SLOTS] = {};
    float dice_slot_min_p_[MAX_BATCH_SLOTS] = {};
    bool dice_slot_valid_[MAX_BATCH_SLOTS] = {};
    uint64_t* d_dice_batch_seeds_ = nullptr; // [MAX_BATCH_SLOTS]
    uint64_t* h_dice_batch_seeds_pinned_ = nullptr; // [MAX_BATCH_SLOTS]
    BatchMtpDiceCtrl* d_batch_mtp_dice_ctrl_ = nullptr; // post-arena, allocated iff NEFON_DICE_QUOTA_ENABLE=1
    BatchMtpDiceCtrl* h_batch_mtp_dice_ctrl_ = nullptr;

    bool dfly21_use_draft16k_ = false;
    bool dfly21_graph_enabled_ = false;
    int32_t* d_dfly21_past_len_ = nullptr; // [1]
    int32_t* h_dfly21_past_len_pinned_ = nullptr; // [1]
    struct Dfly21GraphEntry {
        int m_draft = 0;
        int head_mode = 0;
        int topk_mask = 0;
        bool mask_res = false;
        int32_t ban1 = -1;
        int32_t ban2 = -1;
        cudaGraphExec_t exec = nullptr;
    };
    std::vector<Dfly21GraphEntry> dfly21_graph_cache_;
    uint64_t dfly21_graph_launches_ = 0;

    bool shexp_hoist_half_ = false;
    bool longctx_8m_query_topk_batch_ = false;

    // ---- Wave-79/80: On-Demand OpticPak 756x756 Vision Runtime & Media-Aware Prefix Identity ----
    struct CommittedMediaSpan {
        int32_t seq_start = 0;
        int32_t seq_len = 0;
        Hash128 content_hash{};
        Hash128 projector_hash{};
        bool operator==(const CommittedMediaSpan& o) const noexcept {
            return seq_start == o.seq_start && seq_len == o.seq_len &&
                   content_hash == o.content_hash && projector_hash == o.projector_hash;
        }
    };
    opticpak::OpticPakRuntime opticpak_;
    bool opticpak_borrow_arena_ = true;
    const omni::EmbedOverrideTable* active_mm_overrides_ = nullptr;
    std::vector<Hash128> history_omni_digests_;
    std::vector<CommittedMediaSpan> history_media_spans_;
    std::vector<Hash128> last_prefix_omni_digests_;

    // ---- Wave-95 (Invention X): OpticPak Post-Prefill NoPE-DSA +ln(m) KV Merge (0 B when OFF) ----
    void init_opticpak_logm_if_enabled();
    void release_opticpak_logm() noexcept;
    void clear_opticpak_logm_state_async() noexcept;
    void apply_opticpak_logm_kv_merge_post_prefill(
        const int64_t* tokens,
        int n_tokens,
        const omni::EmbedOverrideTable* mm_overrides,
        int prefill_start_pos,
        int prefill_end_pos);
    const float* kv_logm_bias_layer(int qo) const noexcept {
        return (kv_logm_has_active_merges_ && d_kv_logm_bias_ != nullptr && qo >= 0 && qo < cfg_.num_dsa_layers)
            ? (d_kv_logm_bias_ + size_t(qo) * size_t(kv_logm_bias_row_cap_))
            : nullptr;
    }
    const int32_t* kv_logm_canon_layer(int qo) const noexcept {
        return (kv_logm_has_active_merges_ && d_kv_logm_canon_ != nullptr && qo >= 0 && qo < cfg_.num_dsa_layers)
            ? (d_kv_logm_canon_ + size_t(qo) * size_t(kv_logm_bias_row_cap_))
            : nullptr;
    }
    bool opticpak_logm_kv_merge_enabled_ = false;
    double opticpak_logm_delta_ = ::hf::nemochonk::opticpak_logm::kDefaultEnvDelta;
    bool opticpak_av_backsub_enabled_ = false;
    double opticpak_av_delta_ = ::hf::nemochonk::opticpak_logm::kAvDefaultEnvDelta;
    bool kv_logm_has_active_merges_ = false;
    bool kv_logm_buffers_clean_ = true;
    bool kv_logm_skip_warned_ = false;
    int kv_logm_bias_row_cap_ = 0;
    float* d_kv_logm_bias_ = nullptr;
    int32_t* d_kv_logm_canon_ = nullptr;
    size_t kv_logm_bias_bytes_ = 0;
    size_t kv_logm_canon_bytes_ = 0;
    uint64_t kv_logm_merged_frames_ = 0;
    uint64_t kv_logm_input_img_tokens_ = 0;
    uint64_t kv_logm_kept_img_tokens_ = 0;
    uint64_t kv_logm_av_subsumed_anchors_ = 0;
    uint64_t kv_logm_av_resize_resets_ = 0;
    std::vector<int32_t> kv_logm_merged_span_starts_;
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    ::hf::nemochonk::opticpak_logm::AvBackSubSession kv_logm_av_session_;
#endif

    // ---- Wave-87 T3: Lantern-HOLA-FAS state (0 B VRAM when NEFON_MFLASHKV_LANTERN_HOLA_FAS=0) ----
    void init_lantern_hola_fas_if_enabled();
    void release_lantern_hola_fas() noexcept;
    void invalidate_mflashkv_gpu_all_dispatch() noexcept;
    bool lantern_hola_fas_requested_ = false;
    bool lantern_hola_fas_active_ = false;
    float* d_lhf_u_rot_ = nullptr;
    size_t lhf_u_rot_bytes_ = 0;
    float* d_lhf_psi_partials_ = nullptr;
    size_t lhf_psi_partials_bytes_ = 0;
    hf::nemochonk::lantern_hola_fas::LanternHolaLayerStats* d_lhf_layer_stats_ = nullptr;
    size_t lhf_layer_stats_bytes_ = 0;
    hf::nemochonk::lantern_hola_fas::LanternHolaGpuCtx lhf_ctx_{};
    std::vector<int32_t> lhf_dsa_ord_for_gdp_;
    // ---- Wave-92 Part B: Surprise-KV Tier-0 state (0 B VRAM delta over W87-T3) ----
    hf::nemochonk::surprise_kv::SurpriseKVConfig surprise_kv_cfg_{};
    bool surprise_kv_active_ = false;
};

// Test entry point forwarding directly to the engine's internal two-stage argmax launcher.
void launch_nemochonk_argmax_batch_for_test(
    const float* d_logits,
    int32_t* d_out_argmax,
    int M,
    int V,
    cudaStream_t stream,
    int banned_tok,
    float* d_stage_vals,
    int32_t* d_stage_idx,
    bool mask_reserved_992_995 = false,
    int banned_tok2 = -1);

} // namespace nemochonk
} // namespace hf
