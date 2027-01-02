#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "nemochonk_dsa_str.hpp"
#include "nemochonk_w142_b_deltakv_2q_cache.hpp"
#include "nemochonk_w144_c_gdp_flush4_and_hetstate.hpp" // Wave-144-C: flush4 pulse & het-state INT8_SYM (pure C++20)
#include "nemochonk_w145_c_wy_gdp_lds_and_f3.hpp"      // Wave-145-C: F2 BS_INT16_POW2 WY LDS & F3 fused gate+res+sum_sq (pure C++20)
#include "nemochonk_dh16_tree2.hpp"
#include "nemochonk_tool_tombstone.hpp"
#include "wide_res_fp24.cuh"
#include "nemochonk_w125_b_specdepth_kvstash.hpp" // Wave-125-B: B4PktLayout / B4HardRows (pure C++20)
#include "nemochonk_w128_b_pkt_sampler.hpp"       // Wave-128B: B4RowSampleParam (pure C++20)
#include "nemochonk_w134_c_zero_sync_draft_verify.hpp" // Wave-134-C: zero-sync draft->verify packet pack (pure C++20)
#include "nemochonk_w135_c_zero_sync_live_phase.hpp"    // Wave-135-C: on-device decensor/LoRA-phase/SpecSplice (pure C++20)

// Scalar-L0 Predicated Early-Exit for TurboChip v3 multi-step draft graphs.
#ifndef MEGA_EARLY_EXIT_IF_STOPPED
#if defined(__HIP_PLATFORM_AMD__)
#define MEGA_EARLY_EXIT_IF_STOPPED(d_stop_ptr) \
  do { \
    if ((d_stop_ptr) != nullptr) { \
      const int _ms_st = __builtin_amdgcn_readfirstlane( \
          __scoped_atomic_load_n(const_cast<int32_t*>(d_stop_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)); \
      if (_ms_st != 0) return; \
    } \
  } while (0)
#else
#define MEGA_EARLY_EXIT_IF_STOPPED(d_stop_ptr) \
  do { \
    if ((d_stop_ptr) != nullptr && *((const volatile int32_t*)(d_stop_ptr)) != 0) return; \
  } while (0)
#endif
#endif

namespace hf {
namespace nemochonk {

struct MatrixWeight;

// 64-byte-aligned control block for TurboChip v3 single-graph predicated multi-step drafting.
struct alignas(64) TurboV3DraftCtrl {
    int32_t  tok_in;
    int32_t  kv_pos;
    int32_t  stop_flag;    // 0 = active, 1 = early-stopped (set atomically by gate kernel)
    int32_t  n_emit;       // count of emitted draft tokens [0..k_steps]
    float    cum_prob;     // cumulative survival S_d
    int32_t  steps_run;    // telemetry: how many steps actually executed
    int32_t  pad[2];
    uint32_t pairs[12];    // up to 6x {int32_t tok, float prob}
};
static_assert(sizeof(TurboV3DraftCtrl) == 128, "TurboV3DraftCtrl must be 128 bytes");

// Control block of the graph-captured batched MTP draft chain (one per engine, allocated outside arena_).
// The host fills it once per round; batch_mtp_draft_step_advance_and_gate_kernel then steps it on the GPU.
inline constexpr int kBatchMtpMaxSlots = 8;
struct alignas(256) BatchMtpDraftCtrl {
    int32_t token_ids[kBatchMtpMaxSlots];      // next input token
    int32_t slot_ids[kBatchMtpMaxSlots];       // gather/scatter row in the per-slot hidden pools
    int32_t write_pos[kBatchMtpMaxSlots];      // physical MTP KV/idx row written by the next step
    int32_t row_lens[kBatchMtpMaxSlots];
    int32_t prefix_lens[kBatchMtpMaxSlots];
    int32_t slot_phys_base[kBatchMtpMaxSlots];
    int32_t suffix_lens[kBatchMtpMaxSlots];
    int32_t row_last_pos[kBatchMtpMaxSlots];   // row_lens[b] - 1 (inclusive last index for *_dpos scorers)
    int32_t shared_prefix_pos;
    int32_t scan_len;                          // explicit shared-prefix scan len (0 in slab mode; H1)
    int32_t slab_mode;                         // 1 = disjoint per-slot slabs (no suffix-append)
    int32_t all_stopped;                       // 1 once every slot has stopped
    int32_t want_k[kBatchMtpMaxSlots];
    int32_t stop_flag[kBatchMtpMaxSlots];
    int32_t n_emit[kBatchMtpMaxSlots];
    float   cum_prob[kBatchMtpMaxSlots];
    int32_t out_draft_ids[kBatchMtpMaxSlots][4];
    float   out_draft_probs[kBatchMtpMaxSlots][4];
    int32_t dig_cap, dig_sink;
    int32_t dig_pos[kBatchMtpMaxSlots]; // absolute position, even after row_lens saturates
    // Wave-136-B Lever 2 (default OFF): per-round conf-stop counters (device-filled, host-read after D2H).
    int32_t conf_stop_slots;  // slots stopped at K=1 because p0 < tau (step-0 only)
    int32_t conf_stop_full;   // 1 when ALL active slots conf-stopped at step 0
    // Wave-137-D Fix 1 (NEFON_B4_ZERO_SYNC_PHASE_BARRIER, default OFF): stop drafting before
    // emitting a phase-change token (think_open/think_close or gate-specific inst_close) so the
    // draft chain cannot cross into a gated LoRA phase. -1 = disabled (bit-identical).
    int32_t phase_stop_tok_a = -1;
    int32_t phase_stop_tok_b = -1;

    __host__ __device__ void set_dig_row(int b, int pos, bool stopped) noexcept {
        dig_pos[b] = pos;
        const int offset = pos < dig_sink ? pos : dig_sink + (pos - dig_sink) % (dig_cap - dig_sink);
        // KV and index writers ignore negative positions. A stopped row must not rewrite its last KV.
        write_pos[b] = stopped ? -1 : slot_phys_base[b] + offset;
        row_last_pos[b] = pos < dig_cap ? pos : dig_cap - 1;
        row_lens[b] = row_last_pos[b] + 1;
        suffix_lens[b] = pos + 1;
    }
};
static_assert(sizeof(BatchMtpDraftCtrl) == 768);

// Shared host+device decision logic for TurboChip v3 gate kernel (bellman=false matches
// legacy host process_draft_pair bit-for-bit; bellman=true applies Gate A/B on S_d).
// Returns: 1 = continue, 0 = stop (keep n_emit), -1 = abort at d==0 (n_emit = 0).
__host__ __device__ __forceinline__ int turbo_v3_gate_step_decision(
    int step_d, int k_steps, float prob, float& cum_prob, int32_t& n_emit,
    bool bellman_mode, float spec_min, float spec_chain1, float spec_chain2,
    float gate_a, float gate_b0, bool spec_always_d0 = false) noexcept
{
    cum_prob *= prob;
    if (!bellman_mode) {
        if (spec_min > 0.0f) {
            if (step_d == 0) {
                if (!spec_always_d0 && prob < spec_min) {
                    n_emit = 0;
                    return -1;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps || prob < spec_chain1) {
                    return 0;
                }
            } else if (step_d < 3) {
                if (prob < spec_chain2) {
                    return 0;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps) {
                    return 0;
                }
                if (step_d == 1) {
                    if (prob < spec_chain1) return 0;
                } else {
                    if (prob < 0.78f || cum_prob < 0.48f) return 0;
                }
            } else {
                if (prob < 0.65f) {
                    return 0;
                }
                n_emit = step_d + 1;
                if (step_d + 1 >= k_steps) {
                    return 0;
                }
                const float next_p_min = (step_d == 3) ? 0.82f : 0.85f;
                const float next_c_min = (step_d == 3) ? 0.42f : 0.36f;
                if (prob < next_p_min || cum_prob < next_c_min) {
                    return 0;
                }
            }
        } else {
            n_emit = step_d + 1;
            if (step_d + 1 >= k_steps) {
                return 0;
            }
        }
        return 1;
    }

    // Gate A (Pre-Verify Prune): do NOT emit step_d if cumulative survival S_d < gate_a
    // (unless spec_always_d0 forces step 0 to emit).
    if (!(spec_always_d0 && step_d == 0) && cum_prob < gate_a) {
        return 0;
    }
    n_emit = step_d + 1;
    // Gate B (Chain Continue): tau_b(d) = gate_b0 + 0.03 * d
    const float tau_b = gate_b0 + 0.03f * static_cast<float>(step_d);
    if (step_d + 1 >= k_steps || cum_prob < tau_b) {
        return 0;
    }
    return 1;
}

void launch_inc_i32_pred(
    int32_t* d_pos,
    const int32_t* d_stop,
    cudaStream_t stream);

void launch_turbo_v3_gate(
    TurboV3DraftCtrl* d_ctrl,
    int step_d,
    int k_steps,
    bool bellman_mode,
    float spec_min,
    float spec_chain1,
    float spec_chain2,
    float gate_a,
    float gate_b0,
    cudaStream_t stream,
    bool spec_always_d0 = false);

// One launch: applies the legacy draft gate per live slot, records emitted drafts and advances
// token/positions of slots that continue. Stopped slots keep their positions (their rows are recomputed
// in place, never past the last accepted write position).
void launch_batch_mtp_draft_step_advance_and_gate(
    BatchMtpDraftCtrl* d_ctrl,
    const int32_t* d_toks,   // [B] argmax of this step; < 0 = no valid token, stops the slot
    const float* d_probs,    // [B]
    int B,
    int step,
    float spec_min,
    float spec_chain1,
    float spec_chain2,
    bool spec_always_d0,
    cudaStream_t stream,
    bool advance_row_last_pos = false,
    float conf_stop_tau = 0.0f);          // W136-B Lever 2 (default OFF): stop at step 0 when p0 < tau

// Leading accepted drafts per slot. Exactly one of d_argmax / d_sample_out is non-null.
// Slot b owns rows [row_off[b], row_off[b] + slot_dk[b]]; row r verifies d_token_ids[r + 1].
struct GpuSampleRowOut;
void launch_batch_compute_accept_counts(
    const int32_t* d_argmax,
    const GpuSampleRowOut* d_sample_out,
    const int32_t* d_token_ids,
    const int32_t* d_row_off,
    const int32_t* d_slot_dk,
    int32_t* d_accept_counts,
    int B,
    cudaStream_t stream,
    const int32_t* d_slot_stop_toks = nullptr);

// Wave-135-C: BatchDecodePacket::row_tables holds pointers to the runtime-LoRA table descriptor type
// defined in nemochonk_runtime_lora.cuh (NOT the per-slot w132a::RuntimeLoRASlotDesc); pointer-only use here.
struct RuntimeLoRASlotDesc;  // (we are inside namespace hf::nemochonk)
// Wave-134-C (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY): raw view into BatchDecodePacket's draft rows.
// Pointers are supplied by the engine as direct member addresses of the device BatchDecodePacket;
// the kernel only touches these five arrays.
// Wave-135-C: three optional per-row arrays (decensor_mode_s, lora_phase, row_tables) patched on device
// from the same ctrl when `live` is passed; nullptr there keeps the W134-C five-array contract.
struct W134cVerifyPktView {
    int32_t* token_ids = nullptr;            // [MAX_BATCH_SPEC_M]
    int32_t* verify_draft_ids = nullptr;     // [MAX_BATCH_SPEC_M]
    const int32_t* row_off = nullptr;        // [MAX_BATCH_SLOTS]
    int32_t* slot_dk = nullptr;              // [MAX_BATCH_SLOTS] in: host K (or 0 = masked); out: dk_eff
    const int32_t* slot_ids = nullptr;       // [MAX_BATCH_SLOTS]
    // ---- Wave-135-C (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE), only read when `live != nullptr` ----
    float* decensor_mode_s = nullptr;        // [MAX_BATCH_SPEC_M]
    uint8_t* lora_phase = nullptr;           // [MAX_BATCH_SPEC_M]
    const hf::nemochonk::RuntimeLoRASlotDesc** row_tables = nullptr;  // [MAX_BATCH_SPEC_M] (BatchDecodePacket::row_tables type)
};

// Patches the fixed-layout verify packet's draft rows straight from the device draft ctrl
// (no host round trip). One block of 32 threads, one thread per slot. Launch AFTER the packet
// H2D and BEFORE the first verify kernel that reads token_ids (stream-ordered on `stream`).
// Throws std::invalid_argument on null pointers / B or K out of range. Never captured in a graph.
// Wave-135-C: `live` (nullptr = W134-C behaviour, bit-identical) additionally arms the on-device
// decensor think-state / per-row LoRA phase + row_tables / SpecSplice merge; see
// nemochonk_w135_c_zero_sync_live_phase.hpp.
void launch_w134c_pack_verify_draft_pkt(
    BatchMtpDraftCtrl* d_ctrl,
    const W134cVerifyPktView& pkt,
    int B,
    int K,
    int vocab,
    cudaStream_t stream,
    const hf::nemochonk::w135c::LivePhaseArgs* live = nullptr);

// ============================================================================
// NemoChonk (Mistral-5) Kernel & CPU Reference Declarations
// Supports both NVIDIA CUDA and AMD HIP (NEFON_USE_HIP=1 via hip_compat).
// ============================================================================

// Byte stride helpers for DSA FP8 & KVarN K4V2 caches:
//   FP8 KV row (D=256, group=128): 256 B K + 256 B V + 4 * float UE8M0 scales = 528 B
//   K4V2 KV row (D=256, group=32): 128 B K4 + 64 B V2 + 8*2 B Ks + 8*2 B Vs + 8*2 B Vzp = 240 B
//   Idx K row (idx_d=128):         128 B K + 1 * float UE8M0 scale          = 132 B
constexpr int DSA_KV_QUANT_GROUP = 128;
constexpr int DSA_KV_K4V2_GROUP  = 32;

__host__ __device__ __forceinline__ size_t dsa_kv_row_bytes(int D) {
    const size_t n_groups = static_cast<size_t>((D + DSA_KV_QUANT_GROUP - 1) / DSA_KV_QUANT_GROUP);
    return static_cast<size_t>(2) * static_cast<size_t>(D) + static_cast<size_t>(2) * n_groups * sizeof(float);
}

__host__ __device__ __forceinline__ constexpr size_t dsa_kv_row_bytes_k4v2(int D) noexcept {
    const size_t n_groups = static_cast<size_t>((D + DSA_KV_K4V2_GROUP - 1) / DSA_KV_K4V2_GROUP);
    const size_t k_packed = static_cast<size_t>((D + 1) / 2);
    const size_t v_packed = static_cast<size_t>((D + 3) / 4);
    const size_t meta_bytes = static_cast<size_t>(3) * n_groups * sizeof(uint16_t); // Ks, Vs, Vzp (FP16)
    return (k_packed + v_packed + meta_bytes + static_cast<size_t>(15)) & ~static_cast<size_t>(15);
}

// W39-2 (Opus #4 1c-2): cache-line-aligned row stride for K4V2 buffers (payload stays 240 B for D=256).
// Keeps K4 [0..128) on 2 aligned 64 B lines and Ks/Vs [+192..224) inside 1 aligned 64 B line.
__host__ __device__ __forceinline__ constexpr size_t dsa_kv_row_stride_k4v2(int D) noexcept {
    const size_t raw = dsa_kv_row_bytes_k4v2(D);
    return (D == 256 && raw == 240) ? 256 : raw;
}

__host__ __device__ __forceinline__ size_t dsa_idx_k_row_bytes(int idx_d) {
    return static_cast<size_t>(idx_d) + sizeof(float);
}

// WHT-128 group-32 symmetric INT4 indexer K row (idx_d=128):
// 64 B packed nibbles + 4 * FP16 group-32 scales = 72 B (8-byte aligned, +3 dB SQNR vs per-row).
__host__ __device__ __forceinline__ size_t dsa_idx_k_row_bytes_i4(int idx_d) {
    const size_t n_groups = static_cast<size_t>((idx_d + 31) / 32);
    return static_cast<size_t>((idx_d + 1) / 2) + n_groups * sizeof(uint16_t);
}

// Coarse 3-bucket Split-KV split count for DSA MQA (eliminates 56 graph re-captures in [256, 2048)).
inline int compute_dsa_mqa_splits_bucketed(int est_sel, int M, int head_dim, int n_heads) noexcept {
    if (head_dim != 256 || n_heads > 32 || M <= 0 || M > 16 || est_sel < 256) return 1;
    const int max_s_for_m = (64 / M > 1) ? (64 / M) : 1;
    if (est_sel < 1024) {
        const int mid = (16 / M > 4) ? (16 / M) : 4;
        return (mid < max_s_for_m) ? mid : max_s_for_m;
    }
    return max_s_for_m;
}

__device__ __forceinline__ int batch_logical_to_phys(
    int logical_pos, int prefix_len, int slot_phys_base) noexcept {
    return (logical_pos < prefix_len) ? logical_pos : (slot_phys_base + (logical_pos - prefix_len));
}

// ============================================================================
// 1. Wide Residual (num_residuals=3, max_forget=0.1f)
// ============================================================================

// Broadcasts emb [M, H] -> streams [M, num_res, H].
void launch_wide_res_init(
    const float* emb,
    float* streams,
    int M, int H, int num_res,
    cudaStream_t stream);

// Weighted sum across residual streams with sigmoid(read_logit[s]) + RMSNorm.
// norm_w [H] is 1-centered RMSNorm weight (optional nullptr -> unit weight).
void launch_wide_res_read_rmsnorm(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream);

// Updates residual streams in-place:
//   u = update + (extra_update ? extra_update : 0)
//   w_s = 2 * sigmoid(write_logit[s])
//   ret_s = 1 - max_forget * sigmoid(-retention_logit[s])
//   streams[m, s, d] = streams[m, s, d] * ret_s + u * w_s
void launch_wide_res_write(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream);

// Fused WideWrite + 1 or 2 WideRead+RMSNorm targets in a single kernel launch.
// out2 / read_logit2 / norm_w2 are optional (pass nullptr for single-read mode).
// If read_logit1 == nullptr || out1 == nullptr, safely falls back to wide_res_write (+ optional read2).
void launch_wide_res_write_and_dual_read_rmsnorm(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    int read_limit_m = -1);

// Fused WideWrite + Runtime Decensor (mean_r(streams) projection, rank <= 8) + 1 or 2 WideRead+RMSNorm
// in a single portable CUDA+HIP kernel launch (zero extra global reads/writes of residual streams).
void launch_wide_res_write_decensor_and_dual_read_rmsnorm(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* decensor_dirs_k_dim,
    const float* decensor_taus_k,
    const float* decensor_layer_weight,
    const float* decensor_mode_strength,
    int decensor_rank,
    float decensor_threshold_scale,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    int read_limit_m = -1,
    int decensor_mode_stride = 0);

// Opt-in BF16 wide residual helpers (additive; default FP32 signatures above remain unchanged).
// Streams [M, num_res, H] are stored as IEEE-754 BF16 (uint16_t bits) while updates,
// decensor projections, and RMSNorms accumulate in FP32.
void launch_wide_res_init_bf16(
    const float* emb,
    uint16_t* streams_bf16,
    int M, int H, int num_res,
    cudaStream_t stream);

void launch_wide_res_read_rmsnorm_bf16(
    const uint16_t* streams_bf16,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream);

void launch_wide_res_write_bf16(
    uint16_t* streams_bf16,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream);

void launch_wide_res_write_and_dual_read_rmsnorm_bf16(
    uint16_t* streams_bf16,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream);

void launch_wide_res_write_decensor_and_dual_read_rmsnorm_bf16(
    uint16_t* streams_bf16,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* decensor_dirs_k_dim,
    const float* decensor_taus_k,
    const float* decensor_layer_weight,
    const float* decensor_mode_strength,
    int decensor_rank,
    float decensor_threshold_scale,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream);

// Opt-in Split-Plane FP24 (E8M15) wide-residual helpers (additive; BF16/FP32 signatures remain unchanged).
// Each residual scalar is split into streams_hi (top 16 bits, uint16_t) + streams_lo (bits 15..8,
// uint8_t) with exact FP32 round-to-nearest-even at bit 7; finite overflow saturates to max finite
// E8M15, Inf/NaN hi-bits kept; RMSNorm/updates accumulate in FP32.
// wide_res_fp32_to_fp24_rne and wide_res_fp24_to_fp32 live in wide_res_fp24.cuh.

void launch_wide_res_init_fp24(
    const float* emb,
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    int M, int H, int num_res,
    cudaStream_t stream);

void launch_wide_res_read_rmsnorm_fp24(
    const uint16_t* streams_hi,
    const uint8_t* streams_lo,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_wide_res_write_fp24(
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_wide_res_write_and_dual_read_rmsnorm_fp24(
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Wave-91 T2 (P1-6): fused optional FP24 residual write + P0-B pass_film_r2 + dual RMSNorm read (H=3072, R=3).
// Returns true if launched, false if shape/alignment preconditions are unmet (caller falls back to unfused path).
bool launch_wide_res_write_film_dual_read_fp24(
    uint16_t* streams_hi,
    uint8_t* streams_lo,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* film_gamma,
    const float* film_beta,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// ============================================================================
// 2. Clamped Squared-ReLU, RMSNorm, LayerNorm, Vector Add
// ============================================================================

// In-place: c = clamp_scale * tanh(x / clamp_scale); r = max(0, c); x = r * r.
void launch_clamped_relu2_inplace(
    float* x,
    size_t n,
    float clamp_scale,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Standard LayerNorm: (x - mean) * rsqrt(var + eps) * w + b (w and b optional nullptr).
void launch_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int M, int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_vec_add_f32(
    const float* a,
    const float* b,
    float* out,
    size_t n,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// ---- TurboChip v3 M=1 Fused Step Kernels (all support d_early_stop) ----
// 1. Fuses norm_e(e) -> out_2h[0..H) and norm_h(h) -> out_2h[H..2H).
//    When w_e (or w_h) is nullptr, copies e (or h) unnormalized to match legacy emit_mtp_step_body.
void launch_rmsnorm_concat_pair_f32(
    const float* e,
    const float* w_e,
    const float* h,
    const float* w_h,
    float* out_2h,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Batched M-row sibling of launch_rmsnorm_concat_pair_f32 (for B=2..4 batch-MTP draft prep).
// For each row m in [0, M): norm(e[m, H], w_e) -> out_2h[m, 0..H), norm(h[m, H], w_h) -> out_2h[m, H..2H).
void launch_rmsnorm_concat_pair_batch_f32(
    const float* e,
    const float* w_e,
    const float* h,
    const float* w_h,
    float* out_2h,
    int M, int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// 2. Fuses two RMSNorms sharing input x (reads x once -> y1 = norm(x, w1), y2 = norm(x, w2)).
void launch_dual_rmsnorm_f32(
    const float* x,
    const float* w1,
    float* y1,
    const float* w2,
    float* y2,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// 3. Fuses res_inplace += addend and y_normed = rmsnorm(res_inplace, w, eps).
void launch_add_rmsnorm_f32(
    float* res_inplace,
    const float* addend,
    const float* w,
    float* y_normed,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// 4. Fuses res_inplace += a + b and y_normed = rmsnorm(res_inplace, w, eps).
void launch_add2_rmsnorm_f32(
    float* res_inplace,
    const float* a,
    const float* b,
    const float* w,
    float* y_normed,
    int H, float eps,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// ============================================================================
// 3. GDP (Gated Delta Product: H_QK=24, H_V=24, DK=128, DV=64, R=3, conv_k=4)
// ============================================================================

// Causal depthwise conv1d over C channels with SiLU(dot) applied in-place to qkv_f32 [M, C].
// conv_w_f32: [C, conv_k], conv_state_f32: [C, conv_k - 1] updated in-place.
// state_hist: optional [(M - 1) * hist_stride] rollback snapshots at m * hist_stride + c * (conv_k - 1) + k for m < M - 1.
// Zero-Copy Ring mode: when ring_slots > 1 && d_ring_slot != nullptr, reads slot *d_ring_slot and
//   - if state_hist == conv_state_f32 (spec-verify ring): writes step m state into slot (*d_ring_slot + m) % ring_slots
//   - if state_hist == nullptr (normal M=1/prefill): updates slot *d_ring_slot in-place.
void launch_gdp_conv1d_silu(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    cudaStream_t stream,
    float* state_hist = nullptr,
    size_t hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1);

// Computes GDP decay g[M, V_HEADS] and update step sizes beta[M, V_HEADS, num_householder]:
//   g[m, h] = -exp(a_log[h]) * softplus(decay_raw[m, h] + dt_bias[h]) (clamped >= lower_bound if has_lower_bound)
//   beta[m, h, u] = sigmoid(beta_raw[m, h, u])
// Selective Slow-Head Critical-Decay-Extension Ratio (CDER) for >256K GDP extrapolation.
// When gdp_cder_ratio == 1.0f (default, L <= 262144), returns g bit-exact untouched.
__host__ __device__ __forceinline__ float apply_gdp_cder_f32(float g, float gdp_cder_ratio) noexcept {
    if (gdp_cder_ratio > 0.0f && gdp_cder_ratio < 1.0f && g < 0.0f) {
        constexpr float kGdpCderGRef = 0.01005033585f; // -ln(0.99)
        const float ratio_g = (-g) / kGdpCderGRef;
        const float r_eff = 1.0f - (1.0f - gdp_cder_ratio) / (1.0f + ratio_g * ratio_g);
        g *= r_eff;
    }
    return g;
}

void launch_gdp_compute_gates(
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float* g_out,
    float* beta_out,
    int M, int V_HEADS, int num_householder,
    cudaStream_t stream,
    float decay_shift = 0.0f,
    float gdp_cder_ratio = 1.0f);

// GDP Householder-R recurrence with state [H_V, DV, DK] FP32.
// qkv_convolved [M, H_QK*DK + H_QK*R*DK + H_V*R*DV]: head-major, Householder-inner for k [h,u,dk] and v [h,u,dv].
// state_hist: optional [(M - 1) * hist_stride] snapshots at m * hist_stride + h * DV * DK + ... for m < M - 1.
// Zero-Copy Ring mode: when ring_slots > 1 && d_ring_slot != nullptr, reads slot *d_ring_slot and
//   - if state_hist == state_f32 (spec-verify ring): writes step m state into slot (*d_ring_slot + m) % ring_slots
//   - if state_hist == nullptr (normal M=1/prefill): updates slot *d_ring_slot in-place.
void launch_gdp_recurrence_h3(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    float* state_hist = nullptr,
    size_t hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1);

// Wave-23 C1: gfx1100 barrier-decoupled GDP-H3 prefill (DV_SPLITS=8, 192 CTAs, CHUNK=8,
// LDS-staged coalesced float4 output). When decay_raw, beta_raw, and a_log are all non-null,
// fuses g_exp/beta computation directly in-register; otherwise uses precomputed g_f32/beta_f32.
void launch_gdp_recurrence_h3_prefill_v2(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    const float* decay_raw = nullptr,
    const float* beta_raw = nullptr,
    const float* a_log = nullptr,
    const float* dt_bias = nullptr,
    bool has_lower_bound = false,
    float lower_bound = 0.0f,
    float decay_shift = 0.0f,
    float gdp_cder_ratio = 1.0f,
    size_t hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1);

// 2D-parallel conv1d_silu_k4 prefill launcher with optional caller-supplied halo scratch.
// Required halo elements (floats): ((M + 63) / 64) * 3 * C (only used when conv_k == 4 && M > 8 && state_hist == nullptr).
constexpr size_t gdp_conv1d_k4_halo_elems(int M, int C) noexcept {
    return static_cast<size_t>((M > 0 ? (M + 63) / 64 : 0)) * static_cast<size_t>(3) * static_cast<size_t>(C > 0 ? C : 0);
}

void launch_gdp_conv1d_silu_2d(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    float* d_halo_scratch,
    size_t halo_scratch_elems,
    cudaStream_t stream,
    float* state_hist = nullptr,
    size_t hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1);

// Required halo elements (halfs) for launch_gdp_conv1d_silu_2d_fp16:
//   gy <= 1 (M <= 64): 0 (single tile reads/writes exact FP32 conv_state directly, race-free).
//   gy >= 2 (M >  64): (gy + 1) * 3 * C halfs (tile 0 stores exact FP32 conv_state in slots [0..1],
//                      tiles 1..gy-1 store 3 raw FP16 rows each in slot ty+1).
constexpr size_t gdp_conv1d_k4_halo_fp16_elems(int M, int C) noexcept {
    if (M <= 64 || C <= 0) return 0;
    const size_t gy = static_cast<size_t>((M + 63) / 64);
    return (gy + 1ULL) * static_cast<size_t>(3) * static_cast<size_t>(C);
}

// W92-P1: FP16 QKV variant of conv1d_silu_k4 (conv_k must be 4).
// Reads/writes packed half QKV [M, C] with exact FP32 conv_w and FP32 conv_state (zero cross-chunk drift),
// clamping packed outputs to [-65504.0f, +65504.0f] with NaN -> 0.0f.
// Optional caller-supplied halo scratch (16 B aligned) uses gdp_conv1d_k4_halo_fp16_elems(M, C) halfs;
// falls back to the 1D kernel (0 extra VRAM) when M <= 8, state_hist != nullptr, unaligned, or halo is unavailable.
void launch_gdp_conv1d_silu_2d_fp16(
    half* qkv_f16,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    half* d_halo_scratch,
    size_t halo_scratch_elems,
    cudaStream_t stream,
    float* state_hist = nullptr,
    size_t hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1);

// Compact per-slot speculative draft-delta output for B=2..4, K=1..2 Batch-MTP.
// Committed row (d_row_draft_idx[m] < 0, i.e. row_k == 0) flushes updated state in-place to slot_b;
// draft rows (d_row_draft_idx[m] >= 0) emit exact FP32 (Kn, DV, g_exp, qkv_raw) without overwriting slot_b.
struct BatchGdpDeltaOut {
    float* kn = nullptr;        // [max_draft_rows, H_V, R=3, DK=128] FP32
    float* dv = nullptr;        // [max_draft_rows, H_V, R=3, DV=64]  FP32
    float* g_exp = nullptr;     // [max_draft_rows, H_V]              FP32
    float* qkv_raw = nullptr;   // [max_draft_rows, C=16896]          FP32 (optional, may be nullptr if conv updated elsewhere)
    const int32_t* d_row_draft_idx = nullptr; // [M]: -1 for row_k==0 (commit in-place to slot_b!), >=0 index into [0..max_draft_rows-1] for draft rows (do NOT overwrite slot_b!)
    int max_draft_rows = 0;
};
// graph_any_order.hpp reads the buffer pointers of this struct by offset.
static_assert(offsetof(BatchGdpDeltaOut, qkv_raw) == 24 && offsetof(BatchGdpDeltaOut, d_row_draft_idx) == 32 &&
              sizeof(BatchGdpDeltaOut) == 48);

// Wave-76B Frontier 3: DeltaLog-GDP3 compact per-row layout (all sub-offsets 16B-aligned).
// One row stores (kn[H_V,R,DK], dv[H_V,R,DV], g_exp[H_V], qkv_raw[C]) in FP32.
// Core v7 (H_V=24, DK=128, DV=64, R=3, C=16896): 30,744 floats = 122,976 B/row (8.04x smaller than 966 KiB state).
struct GdpDeltaLogLayout {
    size_t kn_off = 0;
    size_t dv_off = 0;
    size_t g_off = 0;
    size_t qkv_off = 0;
    size_t row_elems = 0;
};

inline constexpr GdpDeltaLogLayout compute_gdp_deltalog_layout(int H_V, int DK, int DV, int R, int C) noexcept {
    const auto align4 = [](size_t n) noexcept -> size_t { return (n + 3ULL) & ~3ULL; };
    GdpDeltaLogLayout l{};
    const size_t kn = static_cast<size_t>(H_V) * static_cast<size_t>(R) * static_cast<size_t>(DK);
    const size_t dv = static_cast<size_t>(H_V) * static_cast<size_t>(R) * static_cast<size_t>(DV);
    const size_t ge = static_cast<size_t>(H_V);
    const size_t qk = static_cast<size_t>(C);
    l.kn_off = 0;
    l.dv_off = align4(kn);
    l.g_off = l.dv_off + align4(dv);
    l.qkv_off = l.g_off + align4(ge);
    l.row_elems = l.qkv_off + align4(qk);
    return l;
}

// Wave-88 T2: optional breaker-gated GDP-Spectral-Anchor arguments (nullptr = 0-ULP legacy path).
struct GdpSpectralAnchorArgs {
    const uint32_t* d_flag = nullptr; // 4 B device trigger (0 = disarmed, !=0 = active pulse)
    const uint32_t* d_mask = nullptr; // packed bitmask (24 uint32_t = 96 B for Core v7 32x24)
    int mask_words = 0;               // bounds guard for d_mask
    int layer_idx = -1;               // GDP ordinal [0..num_gdp_layers-1]
    float alpha_damp = 0.95f;         // clamped [0.5, 1.0]
};

// Fused GDP decode chain (conv1d_silu_k4 + compute_gates + recurrence_h3 [+ optional z_gate*silu + o_norm])
// for M <= 8, conv_k == 4, H_QK == H_V, DK == 128, DV == 64, num_householder <= 8.
// Uses 1 CTA per head (zero inter-CTA conv_state ring races; collapses 3-4 launches -> 1 launch!).
// Falls back cleanly to the separate launchers for unsupported shapes.
void launch_gdp_decode_fused_h3(
    const float* qkv_raw_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder, int conv_k,
    cudaStream_t stream,
    float* conv_state_hist = nullptr,
    size_t conv_hist_stride = 0,
    float* ssm_state_hist = nullptr,
    size_t ssm_hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1,
    const float* z_gate_f32 = nullptr,
    const float* o_norm_w = nullptr,
    float norm_eps = 1e-5f,
    float* qkv_tmp_f32 = nullptr,
    float* g_tmp_f32 = nullptr,
    float* beta_tmp_f32 = nullptr,
    float gdp_cder_ratio = 1.0f,
    const int32_t* d_gdp_slot_ids = nullptr,
    const BatchGdpDeltaOut* batch_delta = nullptr,
    float* d_pre_conv_out = nullptr,
    float* d_pre_ssm_out = nullptr,
    float* dl_rows = nullptr,
    float* dl_v4_m0 = nullptr,
    int dl_max_draft_rows = 0,
    int dl_commit_m0_only = 0,
    float* gate_sq_tmp = nullptr,
    uint32_t* gate_done_tmp = nullptr,
    float* d_hola_psi_partials = nullptr,
    const GdpSpectralAnchorArgs* spectral_anchor = nullptr);

// Wave-111 Track A: Parallel dim3(H_V, B) single-launch Full GDP-H3 kernel for B=1..4 multi-slot
// decode/verify (96 CTAs @ B=4 = 1 CTA/CU, fuses PrepareQK + Recurrence + z_gate/RMSNorm) AND
// exact B=4 V4 READ_ONLY_GHOST reusing canonical m=1 pre-state + deltas (0 B extra VRAM).
bool launch_gdp_decode_fused_h3_batch_parallel(
    const float* qkv_raw_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state_f32,
    float* out_f32,
    int B, int M, int H_QK, int H_V, int DK, int DV, int num_householder, int conv_k,
    size_t conv_slot_stride,
    size_t ssm_slot_stride,
    const int32_t* d_slot_ids,
    const int32_t* d_row_off,
    cudaStream_t stream,
    const float* z_gate_f32 = nullptr,
    const float* o_norm_w = nullptr,
    float norm_eps = 1e-5f,
    float gdp_cder_ratio = 1.0f,
    const BatchGdpDeltaOut* batch_delta = nullptr,
    bool read_only_ghost = false,
    float* pre_conv_dst = nullptr,
    float* pre_ssm_dst = nullptr,
    const float* pre_conv_src = nullptr,
    const float* pre_ssm_src = nullptr,
    size_t pre_conv_slot_stride = 0,
    size_t pre_ssm_slot_stride = 0,
    const BatchGdpDeltaOut* v4_m0_delta = nullptr,
    const int32_t* d_early_stop = nullptr,
    const GdpSpectralAnchorArgs* spectral_anchor = nullptr);

// Wave-58 / Opus #16/#17/#18 / W59D / W65B: strictly read-only R=3..8 Householder ghost readout (M = 1..8).
// W65B P0 fix (true base_state_ghost):
//   - Row m == 0 loads Pass-1's exact pre-batch snapshot (C_before(0), S_before(0)) from (d_pre_conv_in, d_pre_ssm_in).
//   - Row m > 0  loads Pass-1's exact post-row-(m-1) snapshot (C_before(m), S_before(m)) from ring slot (cur_slot + m - 1) % ring_slots.
//   - When (dl_v4_m0_in != nullptr) and (M == 1 || (dl_rows_in != nullptr && dl_max_draft_rows >= M - 1)),
//     DeltaLog-GDP3 advances (s0a..s1b, qk_h, vh) in registers from Pass-1's compact DeltaLog instead of reloading ring slots.
//   - Runs backward adjoint on s_qcur[128] with ZERO cross-row VGPR state mutation and ZERO HBM mutation of conv/ssm/pre state.
// Requires non-null 16B-aligned (d_pre_conv_in, d_pre_ssm_in), and either DeltaLog pointers or ring_slots >= M (with non-null d_ring_slot and non-zero strides) when M > 1.
// Returns false if unsupported, missing pre-state pointers, or if ring_slots < M for M > 1 without DeltaLog.
bool launch_gdp_decode_fused_h3_ghost_readonly(
    const float* qkv_raw_f32,
    const float* conv_w_f32,
    const float* conv_state_f32,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    const float* ssm_state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder, int conv_k,
    cudaStream_t stream,
    const float* z_gate_f32 = nullptr,
    const float* o_norm_w = nullptr,
    float norm_eps = 1e-5f,
    float gdp_cder_ratio = 1.0f,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1,
    size_t conv_hist_stride = 0,
    size_t ssm_hist_stride = 0,
    const int32_t* d_early_stop = nullptr,
    const float* d_pre_conv_in = nullptr,
    const float* d_pre_ssm_in = nullptr,
    const float* dl_rows_in = nullptr,
    const float* dl_v4_m0_in = nullptr,
    int dl_max_draft_rows = 0,
    float* gate_sq_tmp = nullptr,
    uint32_t* gate_done_tmp = nullptr,
    const GdpSpectralAnchorArgs* spectral_anchor = nullptr);

// Wave-76B Frontier 3: single 32-layer mega-kernel committing accepted DeltaLog rows j=0..n_acc-1
// (corresponding to verify rows m=1..n_acc) in-place onto single-slot SSM and conv state.
// Launches dim3(H_V * (DV / 16), num_layers), 256 (dim3(96, 32), 256 for Core v7).
// When n_acc <= 0, returns true immediately with 0 GPU work.
bool launch_gdp_deltalog_commit_all32(
    float* ssm_state_slot0,
    float* conv_state_slot0,
    const float* dl_base,
    int num_layers,
    int n_acc,
    int max_draft_rows,
    int H_V, int DK, int DV, int R, int C, int conv_k,
    cudaStream_t stream);

// Wave-83 Track 2: HIP-Graph-capturable twin of launch_gdp_deltalog_commit_all32 that derives
// n_acc on device (from d_sample_out[j].accepted != 0 when non-null, else d_argmax[j] == d_toks[1 + j]).
bool launch_gdp_deltalog_commit_all32_ingraph(
    float* ssm_state_slot0,
    float* conv_state_slot0,
    const float* dl_base,
    int num_layers,
    const GpuSampleRowOut* d_sample_out,
    const int32_t* d_argmax,
    const int32_t* d_toks,
    int K,
    int max_draft_rows,
    int H_V, int DK, int DV, int R, int C, int conv_k,
    cudaStream_t stream);

// Wave-84 Track D: 2-branch speculative tree GDP-H3 decode & DeltaLog commit + DSA tree mask/compact.
bool launch_gdp_decode_fused_h3_tree(
    const float* qkv_raw_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float decay_shift,
    float* ssm_state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder, int conv_k,
    cudaStream_t stream,
    float* conv_state_hist,
    size_t conv_hist_stride,
    float* ssm_state_hist,
    size_t ssm_hist_stride,
    const int32_t* d_ring_slot,
    int ring_slots,
    const float* z_gate_f32,
    const float* o_norm_w,
    float norm_eps,
    float gdp_cder_ratio,
    float* dl_rows,
    float* dl_v4_m0,
    int dl_max_draft_rows,
    int dl_commit_m0_only,
    const hf::nemochonk::dh16_tree2::TreeVerifyMeta& tree_meta);

bool launch_gdp_deltalog_commit_tree_all32(
    float* ssm_state_slot0,
    float* conv_state_slot0,
    const float* dl_base,
    int num_layers,
    const hf::nemochonk::dh16_tree2::GdpTreePath& tree_path,
    int max_draft_rows,
    int H_V, int DK, int DV, int R, int C, int conv_k,
    cudaStream_t stream);

void launch_dsa_idx_tree_merge_ancestors(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    const int32_t* d_past_len,
    int M, int idx_h, int idx_d, int topk,
    bool idx_int4,
    const hf::nemochonk::dh16_tree2::TreeVerifyMeta& tree_meta,
    cudaStream_t stream);

void launch_dsa_sparse_mqa_tree_k4v2(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len,
    const int32_t* d_past_len,
    int M, int n_heads, int D, int topk_cap, float scale,
    bool eden_unbiased, uint32_t layer_idx,
    const float* d_head_alpha,
    const hf::nemochonk::dh16_tree2::TreeVerifyMeta& tree_meta,
    cudaStream_t stream);

void launch_dsa_sparse_mqa_tree_fp8(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len,
    const int32_t* d_past_len,
    int M, int n_heads, int D, int topk_cap, float scale,
    const float* d_head_alpha,
    const hf::nemochonk::dh16_tree2::TreeVerifyMeta& tree_meta,
    cudaStream_t stream);

void launch_dsa_kv_compact_tree_all_layers(
    uint8_t* d_kv_cache_base,
    size_t kv_layer_bytes,
    size_t kv_row_bytes,
    uint8_t* d_idx_k_cache_base,
    size_t idx_layer_bytes,
    size_t idx_row_bytes,
    int num_layers,
    int base_pos,
    const hf::nemochonk::dh16_tree2::GdpTreePath& tree_path,
    cudaStream_t stream);

// Wave-58 / Opus Package #12 §3: 0-ring-slot GDP-H3 tree-verify kernels (<= 16 nodes).
struct GdpTreeTopology {
    uint32_t anc[16];  // bit u of anc[t]: node u is on root..t path (unused nodes: 0)
};

struct GdpTreeAcceptOut {
    int32_t  node;
    uint32_t accepted;
    uint32_t next_token;
};

// S0 [heads, 128, dv] stays strictly read-only during verify; Yout [heads, 48, dv] logs deltas.
bool launch_gdp_tree_verify(
    const float* state_f32,
    const half* K_f16,
    const half* V_f16,
    const float* beta_f32,
    const float* decay_f32,
    const half* Q_f16,
    const GdpTreeTopology* d_tree,
    float* out_f32,
    float* Yout_f32,
    int heads,
    int dv,
    cudaStream_t stream);

// Commits the accepted node (*d_node >= 0) across all layers & heads in a single launch.
bool launch_gdp_tree_commit(
    float* state_f32,
    const half* K_f16,
    const float* Y_f32,
    const float* decay_f32,
    const GdpTreeTopology* d_tree,
    const int32_t* d_node,
    int layers,
    int heads,
    int dv,
    cudaStream_t stream);

// Causal width-4 convolution along tree paths (x: [19, ch], w: [4, ch], y: [16, ch]).
bool launch_gdp_tree_conv(
    const half* x_f16,
    const half* w_f16,
    const GdpTreeTopology* d_tree,
    half* y_f16,
    int ch,
    cudaStream_t stream);

// Walks the tree matching draft[c] == y[parent(c)] and writes accepted node/count/next_token.
bool launch_gdp_tree_accept(
    const uint32_t* d_y_tokens,
    const uint32_t* d_draft_tokens,
    const GdpTreeTopology* d_tree,
    GdpTreeAcceptOut* d_out,
    cudaStream_t stream);

// Wave-58 / Gemini Package #15 DD4: speculative M<=8 CH-DSG sparse tree verification.
// 1 CTA = 8 Wave32s, <= 256 allowed IDs/row, exact TVD=0 masked softmax + SpecInfer residual
// rejection (when draft_probs != nullptr) or Gumbel-Max (when draft_probs == nullptr).
bool launch_ch_dsg_sparse_verify_m8(
    const float* logits_f32,
    int V,
    const int32_t* allowed_ids,
    const int32_t* allowed_counts,
    int allowed_stride,
    const float* draft_probs,         // optional [M, allowed_stride] aligned to allowed_ids
    const int32_t* parent,            // [M], parent[0] = -1, parent[c] < c
    const int32_t* draft_toks,        // [M]
    float inv_temp,                   // <= 0 = greedy argmax over allowed IDs
    uint64_t seed,
    const int32_t* row_pos,           // optional [M] absolute positions
    int M,
    int32_t* out_node,                // [1]
    int32_t* out_accepted,            // [1]
    int32_t* out_tokens,              // [M] (emits accepted + 1 tokens)
    int32_t* out_bonus,               // [1]
    cudaStream_t stream);

// Commits accepted speculative draft deltas [0..d_accept_counts[b]-1] in-place onto
// ssm_state_pool[slot_b] (and optionally shifts conv_state_pool[slot_b], layout [C, conv_k-1]).
// Early-exits with 0 B touched when d_accept_counts[b] == 0.
void launch_gdp_batch_delta_commit(
    float* ssm_state_pool,       // [ring_slots, H_V, DV=64, DK=128]
    float* conv_state_pool,      // [ring_slots, C, conv_k-1] (optional, may be nullptr)
    const BatchGdpDeltaOut& delta,
    const int32_t* d_slot_ids,         // [B] physical GDP slot id per active batch slot
    const int32_t* d_slot_draft_base,  // [B] starting draft_idx in delta arrays for slot b
    const int32_t* d_accept_counts,    // [B] number of accepted drafts in [0..K] for slot b
    int B, int H_V, int C, int conv_k, int ssm_slot_stride_elems, int conv_slot_stride_elems,
    cudaStream_t stream);

// Pure-FP32 Chunkwise WY (BT=16) GDP-H3 prefill (0.00 MiB extra VRAM using caller-supplied d_scratch).
// Scratch sizing helper returns required bytes for processing M tokens in one WY block (pass <= M to sub-chunk).
size_t gdp_wy_scratch_bytes(int M, int H_V, int DK, int DV, int num_householder);

void launch_gdp_recurrence_h3_wy_fp32(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    void* d_scratch,
    size_t scratch_bytes,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream,
    size_t hist_stride = 0,
    const int32_t* d_ring_slot = nullptr,
    int ring_slots = 1);

// Direct f32 x bf16 -> f32 linear and fused pair for skinny N <= 128 at any M (implemented in nemochonk_quant.cu).
// Eliminates f32_to_bf16 casts and skinny cublasGemmEx calls for GDP w_decay/w_beta (N=24,72) & idx_weights_proj (N=4).
void launch_bf16_linear_direct_small_n(
    const uint16_t* W_bf16,
    const float* x_f32,
    float* y_f32,
    int M,
    int N,
    int K,
    bool add_to_y,
    cudaStream_t stream,
    int nt_override = -1);

void launch_bf16_linear_pair_direct_small_n(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    cudaStream_t stream,
    int nt_override = -1);

// W36-3 F2: fused multi-output MXFP8/BF16 decode GEMV for M = 1..8 projections in one launch.
//   y_f32[i][M, N_i] = W_i[N_i, K_i] * x_f32[i][M, K_i]  (row-major, overwrites y).
// M == 1 forwards to launch_fp8_linear_multi_m1() unchanged (identical ISA/speed).
// M = 2..8 uses one kernel launch for all projections and all tokens (grid.y-free token reuse:
// each warp loads 4 weight rows once and accumulates all M tokens), 0 extra VRAM, graph-capturable.
// Returns false without launching anything for unsupported weights (EXL3/Q4/misaligned/bad K),
// M outside 1..8, or overlapping outputs/inputs; the caller must then use launch_linear.
[[nodiscard]] bool launch_fp8_linear_multi_decode(
    const MatrixWeight* const* weights,
    const float* const* x_f32,
    float* const* y_f32,
    int M,
    int count,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Same-shape overload where every projection reads the same x_f32[M, K].
[[nodiscard]] bool launch_fp8_linear_multi_decode(
    const MatrixWeight* const* weights,
    const float* x_f32,
    float* const* y_f32,
    int M,
    int count,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Mamba2 norm_before_gate=False:
//   1) val = out_f32[m, h, d] * silu(z_gate_f32[m, h, d])
//   2) Group RMSNorm over d in 0..DV-1, scaled by o_norm_w[h * DV + d].
void launch_gdp_mamba2_gate_and_norm(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    int M, int V_HEADS, int DV, float eps,
    cudaStream_t stream);

// STATETIER Value-Axis INT8 GDP state compression/decompression:
// state_f32 is [num_heads_total, DV, DK]. Each (head_idx, dk) row of DV floats
// stores an IEEE-754 FP32 scale = (amax > 0 ? max(amax / 127.0f, 1e-30f) : 0.0f) and INT8 elements.
void launch_gdp_state_quant_vaxis_i8(
    const float* state_f32,
    int8_t* out_q,
    float* out_scale_f32,
    int num_heads_total,
    int DK,
    int DV,
    cudaStream_t stream = nullptr);

void launch_gdp_state_dequant_vaxis_i8(
    const int8_t* q_in,
    const float* scale_f32,
    float* out_state_f32,
    int num_heads_total,
    int DK,
    int DV,
    cudaStream_t stream = nullptr);

// ============================================================================
// 4. DSA Sparse MQA + FP8 KV/Indexer (n_heads=16, n_kv_heads=1, D=256)
// ============================================================================

// Quantizes K [M, D] and V [M, D] per 128-element group with power-of-2 UE8M0 float scale,
// writing 528-byte rows (for D=256) at past_len + m in kv_cache_bytes.
void launch_dsa_kv_quant_store_fp8(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    cudaStream_t stream);

// Prepares indexer queries and scales weights: iw_scaled = iw_in / sqrt(idx_h * idx_d).
// When idx_int4=true (idx_d==128), also applies orthogonal 128-point WHT in-place/out-of-place to iq.
void launch_dsa_idx_q_prepare(
    const float* iq_in,
    const float* iw_in,
    float* iq_out,
    float* iw_scaled_out,
    int M, int idx_h, int idx_d,
    cudaStream_t stream,
    bool idx_int4 = false,
    const int32_t* d_early_stop = nullptr);

// W36-3 F3: single-kernel DSA indexer-query prologue fusion (replaces 3 launches: LayerNorm -> idx_wq_b -> prepare).
//   q_out[M, idx_h*idx_d] = prepare( w_idx_wq_b[N, H] * LayerNorm(x[M, H], norm_w[H], norm_b[H], norm_eps) )
//   iw_scaled_out[M, idx_h] = idx_w[M, idx_h] / sqrt(idx_h * idx_d)
// prepare is WHT-128 (in-place-equivalent) when idx_int4 && idx_d == 128, otherwise identity.
// Supports MXFP8 and BF16 w_idx_wq_b, K = H multiple of 32 (FP8) / 8 (BF16); dynamic shared = H*4 bytes
// (+512 B for idx_wq_b WHT-128 prepare), must be <= 48 KiB.
// 0 extra VRAM, no host sync/readback, HIP-Graph-capturable. Does NOT apply runtime LoRA: the caller
// must fall back to the 3-launch path when runtime LoRA targets idx_wq_b. Returns false without launching
// anything if unsupported (EXL3/Q4, shape mismatch, alignment, shared-memory limit, invalid args).
[[nodiscard]] bool launch_dsa_idx_q_prologue_fused(
    const float* x,
    const float* q_in_norm_w,
    const float* q_in_norm_b,
    const MatrixWeight& w_idx_wq_b,
    const float* idx_w,
    float* q_out,
    float* idx_w_scaled_out,
    int M, int idx_h, int idx_d, float norm_eps,
    bool idx_int4,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr);

// Applies LayerNorm(idx_d, norm_eps) with weight+bias, FP8 per-token power-of-2 quant,
// writing 132-byte rows (for idx_d=128) at past_len + m in idx_k_cache_bytes.
void launch_dsa_idx_k_quant_store_fp8(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d,
    cudaStream_t stream);

// Applies LayerNorm(128, norm_eps) + orthogonal 128-point WHT + symmetric INT4 [-7,7] quant,
// writing 68-byte rows at past_len + m in idx_k_cache_bytes.
void launch_dsa_idx_k_quant_store_i4(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d,
    cudaStream_t stream);

// Returns true when a dense non-dpos VRAM-KV prefill micro-batch needs a WSL2/DXG
// stream flush because the indexer scorer returns early before maybe_sync_dsa_idx_amd.
inline bool dsa_prefill_needs_flush(bool dpos, bool kv_host, int M,
                                    int total_pos, int topk) noexcept {
    return !dpos && !kv_host && M > 8 && total_pos <= topk;
}
void launch_dsa_prefill_flush(cudaStream_t stream, int M);

// Scores indexer keys and selects exact Top-K indices per token m.
// Dense fast-path when past_len + M <= topk: sets d_topk_counts[m] = past_len + m + 1.
// d_scores_scratch must hold at least M * (past_len + M) floats when past_len + M > topk.
void launch_dsa_idx_score_topk(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4 = false,
    bool already_flushed = false, // WSL2: caller already drained the stream for this micro-batch
    const int32_t* d_row_lens = nullptr);

// BF16-score variant (uint16_t*): halves scores buffer traffic and doubles idx_score_rows_ in the same 16 MiB.
// Fuses hist11 accumulation into the WMMA INT4 epilogue when NEFON_DSA_IDX_BF16_FUSED != 0 (default 1).
// d_scores_bf16_scratch must hold at least M * (past_len + M) uint16_t elements when past_len + M > topk.
void launch_dsa_idx_score_topk_bf16(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    uint16_t* d_scores_bf16_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4 = true,
    bool already_flushed = false,
    const int32_t* d_row_lens = nullptr);

// Max rows supported by the multi-CTA hist11 fast top-K scratch pool (DsaFastScratch).
constexpr int DSA_FAST_MAX_M_PUBLIC = 64;
constexpr int DSA_STREAM_KEY_BLOCK_PUBLIC = 65536;
constexpr int DSA_STREAM_MAX_K_PUBLIC = 2048;

// StreamIndex (Key-Outer M_Q=64 x B_K=65536) DSA indexer launchers.
// Work for arbitrary context lengths L (no 4M cap) with fixed score buffer bytes:
//   - Prefill BF16: <= 8 MiB (64 x 65536 x 2 B)
//   - Prefill FP32: <= 16 MiB (64 x 65536 x 4 B)
//   - Decode M<=8:  0 score writes (partition-merge directly into d_scores_scratch!)
// `scores_buf_bytes` is the exact byte capacity of `d_scores_scratch` / `d_scores_bf16_scratch`.
// ----------------------------------------------------------------------------
// Sprint-2C: certified 0-FN SID active-block prune inputs for the DSA-Indexer v2
// Stage-1 candidate scan (NEFON_DSA_PREFILL_SID_PRUNE=1).
//
// The block screen is only 0-FN for the queries it was screened for, and the v2
// Stage-1 CTA shares one key strip across MQ = kV2GroupQueries = 64 queries, so
// the list is stored per 64-query tile: row t covers queries [64*t, 64*t + 64).
// The K2 warm-topk launcher clamps its query group to 64 while a valid view is
// attached, so one scan call consumes exactly one screened row.
//
// `valid() == false` (the default) keeps the scan on the dense path, bit-identical
// to a build without this struct.
// ----------------------------------------------------------------------------
struct DsaSidPruneView {
    const int32_t*  d_active_blocks     = nullptr; // [tiles][row_stride] ascending block ids
    const int32_t*  d_active_count      = nullptr; // Optional [tiles] exact device-side counts
    int             max_active_blocks   = 0;       // Host upper bound on entries per tile
    int             row_stride          = 0;       // Elements between tile rows (>= max_active_blocks)
    int             sid_block_size      = 256;     // Keys per SID block (power of two, >= 64)
    // Wave-80 Pillar 3 optional extensions (default values preserve legacy ABI & behavior).
    const float*    d_warm_tau          = nullptr; // Optional [M] certified lower-bound tau_q
    const uint32_t* d_slab_orig_base    = nullptr; // Optional [num_compact_slabs] compact->orig 4096-row slab bases (Mode B)
    int             num_compact_slabs   = 0;
    int             compact_active_rows = 0;       // Active row count in compacted VRAM slab (Mode B)
    bool            force_v2_inline     = false;   // Force OpusK2 V2_INLINE Q12 path

    bool valid() const noexcept {
        return d_active_blocks != nullptr && max_active_blocks > 0 &&
               row_stride >= max_active_blocks && sid_block_size >= 64 &&
               (sid_block_size & (sid_block_size - 1)) == 0;
    }
    bool has_w80_mode_b() const noexcept {
        return d_slab_orig_base != nullptr && num_compact_slabs > 0 && compact_active_rows > 0;
    }
};

// W50 GSK: Key-Outer prefill scan over an UNPINNED (DDR5) idx layer, staged slab-by-slab through
// device-mapped pinned memory (0 B extra VRAM / pinned). For slab s (rows [s*slab_rows,
// min((s+1)*slab_rows, total_rows))) slab_base() makes the slab GPU-readable and returns its DEVICE
// base; the launcher biases the base by -s*slab_rows*row_bytes so every scorer (i4-WMMA, K2 dense,
// scalar) keeps addressing keys by ABSOLUTE row j and the emitted Top-K ids stay absolute. Rows below
// the slab are never dereferenced (j >= k_start >= s*slab_rows). A slab boundary is just another key
// chunk boundary for the running-list merge. slab_done() runs once after the last kernel of the call
// was enqueued on `stream` (event bookkeeping for slice reuse across calls).
struct DsaIdxSlabSource {
    void*          ctx          = nullptr;
    const uint8_t* (*slab_base)(void* ctx, int slab_idx) noexcept = nullptr;
    void           (*slab_done)(void* ctx, cudaStream_t stream) noexcept = nullptr;
    int            slab_rows    = 0;     // rows per slab
    int            total_rows   = 0;     // prefix extent to cover (past_len + M)
    int            row_bytes    = 72;    // dsa_idx_k_row_bytes_i4(128)
    // Wave-67A optional 0-FN slab skip mask (nullptr = all slabs active).
    const uint8_t* active_mask  = nullptr; // [ceil(total_rows / slab_rows)], 1 = active, 0 = skip
    int            active_slabs = 0;       // length of active_mask
};

// Wave-67A: true when the compiled INT4 WMMA indexer scorer is available on the active device.
bool dsa_idx_wmma_i4_supported() noexcept;
void launch_dsa_idx_score_topk_stream(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4 = false,
    bool already_flushed = false,
    const int32_t* d_row_lens = nullptr,
    const DsaSidPruneView* sid_prune = nullptr,
    int sid_prune_tile0 = 0,
    const DsaIdxSlabSource* slab_src = nullptr);

void launch_dsa_idx_score_topk_stream_bf16(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    uint16_t* d_scores_bf16_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4 = true,
    bool already_flushed = false,
    const int32_t* d_row_lens = nullptr,
    const DsaSidPruneView* sid_prune = nullptr,
    int sid_prune_tile0 = 0,
    const DsaIdxSlabSource* slab_src = nullptr);

// INT4 H4 D128 only. Slot-grouped dim3(P, B) 1x-PCIe-sweep packet-driven indexer.
// P is the validated per-slot partition count; max_slot_rows in [1..5] bounds
// every slot's row count across all replays of a captured graph.
// Wave-130-D split-tail: when vram==true and cold_cache!=nullptr, tokens [0, hot_prefix_cap)
// read from cache (GDDR6 at d_slot_phys_base) and tokens [hot_prefix_cap, seq_len) read from
// cold_cache (Host-DDR5 at d_cold_slot_phys_base) with zero per-token branching on full tiles.
void launch_dsa_idx_score_topk_stream_dpos_pkt(
    const float* iq, const float* iw, const uint8_t* cache, float* scores,
    int32_t* indices, int32_t* counts, const int32_t* d_slot_phys_base,
    const int32_t* d_row_last_pos, const int32_t* d_row_off,
    size_t idx_row_bytes, int B, int M, int max_slot_rows, int topk,
    int P, bool vram, cudaStream_t stream,
    const uint8_t* cold_cache = nullptr,
    const int32_t* d_cold_slot_phys_base = nullptr,
    int hot_prefix_cap = 0);

void launch_dsa_idx_score_topk_stream_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    bool sparse_mode, bool use_hist11, int max_seq_cap,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    int M = 1,
    bool idx_int4 = false,
    const int32_t* d_early_stop = nullptr,
    bool uniform_prefix_len = false,
    int idx_is_vram = -1);

// Wave-6: DSA 0-Plateau Dynamic Positive-Support Top-K Truncation (NEFON_DSA_DYNAMIC_POS_TOPK=1).
// Graph-safe, zero-sync per-row post-pass that rescores only the already-selected
// d_topk_idx[m, 0..cnt-1] (cnt <= topk), keeps:
//   - attention sinks (pos < 4),
//   - recent local window (pos >= seq_len - 128), and
//   - every selected entry with indexer score > 0.0f,
// padded in stable order up to at least clamp(k_min, 64, 2048) (capped by min(topk, seq_len)).
// Compacts kept indices into d_topk_idx[m, 0..K_eff-1], writes -1 sentinels to [K_eff, topk),
// and updates d_topk_counts[m] = K_eff so sparse MQA / host-staging never fetch truncated rows.
// When d_past_len != nullptr, reads seq_len = *d_past_len + m + 1 on device (HIP Graph safe).
void launch_dsa_dynamic_pos_topk_truncate(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int past_len, int M, int idx_h, int idx_d, int topk,
    int k_min, bool idx_int4,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Wave-47 A9': graph-safe per-row atomic <tools> KV-position injector.
// One CTA per row i in [0, n_rows); causal end = (d_past ? *d_past : past_len_fallback) + i + 1 (exclusive).
// Device pin count *d_n_pins == 0 is an immediate no-op so the launch can be captured unconditionally.
// All-or-nothing per row: validates ids in [0, end), deduplicates pins, counts free + evictable slots
// (protecting sinks [0..3], recency [end-256..end), and all requested pins), and skips the whole group
// if new_pins > free + evictable. Pins are absolute KV positions (never vocab IDs).
void launch_tool_pin_inject_rows(
    int32_t* d_sel_ids,
    int32_t* d_sel_cnt,
    const int32_t* d_pins,
    const int32_t* d_n_pins,
    const int32_t* d_past,
    int32_t n_rows,
    int32_t stride_L,
    int32_t cap,
    cudaStream_t stream,
    int32_t past_len_fallback = 0);

// Causal NoPE MQA (n_kv_heads=1) over FP8 KV cache with online softmax in FP32.
// Dense when past_len + m + 1 <= topk_cap; otherwise attends over d_topk_idx[m, 0..topk_cap-1].
void launch_dsa_sparse_mqa_fp8(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    const float* d_head_alpha = nullptr);

// Group-32 packed K4V2 (4-bit symmetric K + 2-bit asymmetric V, 240 B/tok for D=256) DSA KV store.
// When eden_unbiased=true (and D==256), uses opt-in EDEN-unbiased (arXiv:2604.18555) WHT-256
// Max-1960 Lloyd-Max + exact unbiased scale stored in the same 240 B/tok slot (0 extra bytes).
void launch_dsa_kv_quant_store_k4v2(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D,
    cudaStream_t stream,
    bool eden_unbiased = false,
    uint32_t layer_idx = 0);

// Causal NoPE MQA (n_kv_heads=1) over group-32 packed K4V2 KV cache with online softmax in FP32.
// Opt-in NEFON_DSA_MQA_QGROUP=2|4 (default 0 = unchanged) groups adjacent prefill queries over the
// exact deduplicated union of their Top-K rows (Core v7: M>=16, n_heads=16, D=256, EDEN K4V2).
void launch_dsa_sparse_mqa_k4v2(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    const float* d_head_alpha = nullptr,
    bool eden_unbiased = false,
    uint32_t layer_idx = 0,
    const int32_t* d_early_stop = nullptr,
    const float* d_kv_logm_bias = nullptr,
    const int32_t* d_kv_logm_canon = nullptr,
    int kv_logm_cap = 0);

// WP#12 Track 2: merge two partial MQA outputs still in rotated WHT-256 space, then apply one
// inverse WHT-256 (1/16) into o_out. Inputs/outputs: O [B, n_heads, 256], m/l [B, n_heads].
void launch_dsa_mqa_online_lse_wht256_merge(
    const float* o_pref_rot,
    const float* m_pref,
    const float* l_pref,
    const float* o_tail_rot,
    const float* m_tail,
    const float* l_tail,
    float* o_out,
    int B, int n_heads,
    cudaStream_t stream);

// Device-position (M=1..8 Graph-Capturable) DSA overloads: read past_len from *d_past_len on GPU.
// Call warmup_dsa_fast_scratch(stream) once outside graph capture before capturing sparse/split-KV graphs.
void warmup_dsa_fast_scratch(cudaStream_t stream);

void launch_dsa_kv_quant_store_fp8_dpos(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    const int32_t* d_past_len, int max_seq, int D,
    cudaStream_t stream,
    int M = 1,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_write_pos = nullptr);

void launch_dsa_kv_quant_store_k4v2_dpos(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    const int32_t* d_past_len, int max_seq, int D,
    cudaStream_t stream,
    int M = 1,
    const int32_t* d_early_stop = nullptr,
    bool eden_unbiased = false,
    uint32_t layer_idx = 0,
    const int32_t* d_write_pos = nullptr,
    int dig_cap = 0,
    int dig_sink = 0);

void launch_dsa_idx_k_quant_store_fp8_dpos(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    const int32_t* d_past_len, int max_seq, int idx_d,
    cudaStream_t stream,
    int M = 1,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_write_pos = nullptr);

void launch_dsa_idx_k_quant_store_i4_dpos(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    const int32_t* d_past_len, int max_seq, int idx_d,
    cudaStream_t stream,
    int M = 1,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_write_pos = nullptr,
    int dig_cap = 0,
    int dig_sink = 0);

// Wave-89 Track 1 (NEFON_MTP_W89_TURBO=1): single-launch M=1 DIG-16K INT4 indexer
// (fuses idx_q_prepare_wht128 + score + 4-pass 8-bit MSB radix Top-K + inline DIG-MTP v2 remap).
bool launch_dsa_idx_m1_dig16k_fused(
    const float* iq_in,
    const float* iw_in,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_pos_ptr,
    int cap, int idx_h, int idx_d, int topk,
    bool kv_is_ring, int sink_slots, int guard_slots,
    const int32_t* d_valid_floor_pos,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_dsa_append_batch_suffix_topk(
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_prefix_lens,
    const int32_t* d_suffix_lens,
    int B, int topk_cap, int max_suffix_append,
    cudaStream_t stream);

// Wave-48A (Blocker 2 Option 2): Exact segmented Top-K merge for non-slab P>0 cohorts.
// Re-scores the `prev_cnt` (<= topk_cap) winning prefix keys from [0, P) and scores ALL
// `S_b = d_suffix_lens[b]` suffix keys at physical `d_slot_phys_base[b] + [0, S_b)`, then
// selects the exact global top-min(topk_cap, prev_cnt + S_b) ordered by
// (score DESC, logical_pos ASC) using a 6-pass 11-bit radix threshold in 8 KiB LDS.
// Returns false (no launch) if scratch_bytes is insufficient or geometry is unsupported.
bool launch_dsa_idx_score_merge_batch_suffix(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_prefix_lens,
    const int32_t* d_suffix_lens,
    const int32_t* d_slot_phys_base,
    void* d_scratch,
    size_t scratch_bytes,
    int B, int idx_h, int idx_d, int topk_cap, int max_suffix_len,
    bool idx_int4,
    cudaStream_t stream);

void launch_dsa_idx_score_topk_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* d_scores_scratch,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    bool sparse_mode, bool use_hist11, int max_seq_cap,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    int M = 1,
    bool idx_int4 = false,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_row_lens = nullptr,
    bool uniform_prefix_len = false);

void launch_dsa_sparse_mqa_fp8_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    int M = 1,
    const int32_t* d_early_stop = nullptr,
    const float* d_head_alpha = nullptr,
    const int32_t* d_row_lens = nullptr,
    const int32_t* d_prefix_lens = nullptr,
    const int32_t* d_slot_phys_base = nullptr,
    int kv_row_cap = 0);

void launch_dsa_logm_canon_dedup_topk(
    int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_kv_logm_canon,
    int past_len,
    const int32_t* d_past_len,
    int M, int topk_cap, int kv_logm_cap,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Wave-96 T3: SA-HCB 0 B-VRAM NoPE-DSA Duplicate-Cycle Span Mask.
// Masks out positions in [mask_lo, mask_hi) by writing -1 into d_topk_idx (already skipped by all MQA kernels).
// Zero launches when mask_lo < 0 || mask_hi <= mask_lo.
void launch_dsa_apply_cycle_span_mask(
    int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int past_len,
    int M,
    int topk_cap,
    int32_t mask_lo,
    int32_t mask_hi,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Wave-100 (Invention BC/BD): 0 B-VRAM Quad-Aligned 512 B Tool-Span-Tombstone Mask.
// Passes the 64-span 512 B POD table by value in constant kernarg memory (0 B perm VRAM, 0 sync)
// and masks any tombstoned token index in d_topk_idx to -1 (skipped with -inf weight by MQA).
void launch_dsa_apply_tool_tombstone_mask(
    int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int past_len,
    int M,
    int topk_cap,
    const hf::nemochonk::tool_tombstone::ToolTombstoneTable& table,
    int32_t span_count,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// Wave-96 T3: TKM-MTP GPU mirror index builder, 16-B coalesced PCIe gather, and draft step cursor.
void launch_tkm_mtp_build_mirror_pos(
    const int32_t* d_trunk_topk,
    const int32_t* d_trunk_count,
    const int32_t* d_past_len,
    int host_past_len,
    int trunk_topk_cap,
    int max_total_rows,
    int sink_rows,
    int local_rows,
    int long_range_budget,
    int32_t* d_mirror_pos,
    int32_t* d_mirror_count,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_tkm_mtp_gather_mirror_kv(
    const uint8_t* d_host_mtp_kv_linear,
    const int32_t* d_mirror_pos,
    const int32_t* d_mirror_count,
    uint8_t* d_mirror_kv,
    int max_mirror_rows,
    int max_seq_len,
    int row_bytes,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_tkm_mtp_set_step_pos(
    const int32_t* d_mirror_count,
    int step_d,
    int max_mirror_rows,
    int32_t* d_step_pos_out,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// out_lse (Wave-121 Track C, optional): [M * n_heads] FP32 log-sum-exp of each query head's scaled
// logits over its selected rows, -inf when no row was selected. nullptr (default) launches exactly the
// kernels it always did. Non-null always takes the split-KV path and throws std::invalid_argument for
// calls lastkv::k4v2_lse_export_supported() rejects.
void launch_dsa_sparse_mqa_k4v2_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    int M = 1,
    const int32_t* d_early_stop = nullptr,
    const float* d_head_alpha = nullptr,
    bool eden_unbiased = false,
    uint32_t layer_idx = 0,
    const int32_t* d_row_lens = nullptr,
    const int32_t* d_prefix_lens = nullptr,
    const int32_t* d_slot_phys_base = nullptr,
    int kv_row_cap = 0,
    bool m1_fused_w89 = false,
    int dig_cap_clamp = 0,
    const float* d_kv_logm_bias = nullptr,
    const int32_t* d_kv_logm_canon = nullptr,
    int kv_logm_cap = 0,
    float* out_lse = nullptr);

// ---- Wave-140-A: fused last-CTA DSA MQA split-reduce telemetry (NEFON_B4_DSA_MQA_M12_FUSED_REDUCE) ----
// Host-side relaxed counters; 0 when the flag is OFF and nothing fell through the planner.
uint64_t w140a_dsa_mqa_fused_calls() noexcept;           // fused kernel launches (one launch replaces main + reduce)
uint64_t w140a_dsa_mqa_fused_launches_saved() noexcept;  // == calls: the eliminated dsa_mqa_split_reduce_d256_kernel launches
uint64_t w140a_dsa_mqa_fused_fallbacks() noexcept;       // flag ON but solve_plan() returned use_fused = false (legacy path)
// Wave-141-A: which planner reason produced the fallback (index == hf::nemochonk::w140a::PlanReason).
// 0 <= reason < w140a::kPlanReasonCount; out-of-range indices read as 0 / "?".
uint64_t w140a_dsa_mqa_fallback_reason_count(int reason) noexcept;
const char* w140a_dsa_mqa_fallback_reason_name(int reason) noexcept;

// ---- Wave-125-B2: linear VRAM K4V2 gather stash for the active DSA layer (B=2..4 batch packets) ----
// Gathers, for every row r < M and every VALID selected position k < min(counts[r], topk_cap), the
// 256-byte K4V2 row kv_cache_bytes[phys_p * 256] (phys_p via batch_logical_to_phys, exactly the MQA
// kernel's addressing/validity) into the linear stash slot kv_stash[(r * topk_cap + k) * 256].
// 128-bit vectorized copies; invalid entries are left untouched (never read by the MQA).
void launch_dsa_kv_stash_gather(
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_row_lens,
    const int32_t* d_prefix_lens,
    const int32_t* d_slot_phys_base,
    int kv_row_cap,
    uint8_t* kv_stash,
    int M, int topk_cap,
    cudaStream_t stream);
// Wave-142-B. Reserve layout.bytes() aligned to 16 before arena freeze.
// Serialize init, bumps and gathers on the owning stream. Bump before reuse,
// remapping or modifying any committed KV (including shared prefix aliases).
// d_rows[M] and optional d_stats are device-resident, stable through replay.
// False means no launch, use the legacy gather.
void launch_deltakv_2q_init(void* arena, w142b::DeltaKv2QLayout layout,
                           w142b::Stats* d_stats, cudaStream_t stream);
void launch_deltakv_2q_bump_slot_gen(void* arena, int slot, cudaStream_t stream);
bool launch_dsa_kv_stash_gather_deltakv_2q(
    const uint8_t* kv, w142b::Gather g, uint8_t* stash, const w142b::Row* d_rows,
    int layer, void* arena, w142b::DeltaKv2QLayout layout, w142b::Stats* d_stats,
    cudaStream_t stream);

// Wave-135-B: two-phase same-slot m=1 gather.  The root row is gathered first;
// draft rows reuse root-stash rows through a device hash table and fetch only
// misses from the host PCIe KV source.  Returns false for invalid/fail-closed
// arguments so the engine can retain the legacy gather.
// Wave-138-G (v2): full-occupancy 2-pass L2-resident hash (d_dedup_hash,
// 4*4096*8 B = 128 KiB, 0 B LDS / 0 B arena impact).
bool launch_dsa_kv_stash_gather_m1_dedup(
    const uint8_t* kv_cache_bytes, const int32_t* d_topk_idx,
    const int32_t* d_topk_counts, const int32_t* d_row_lens,
    const int32_t* d_prefix_lens, const int32_t* d_slot_phys_base,
    const int32_t* d_row_off, const int32_t* d_row_k_idx,
    const int32_t* d_slot_dk, int kv_row_cap, uint8_t* kv_stash,
    unsigned long long* d_dedup_hash,
    int M, int B, int topk_cap, cudaStream_t stream);

// Unless allow_all_m forces the base stash path for 1..16 rows, match the base
// dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel for (M, n_heads, mqa_splits) -- i.e. NOT the M<=8 par
// kernel, NOT the h32 WMMA split kernel, NOT the M>=16 WMMA FA2 kernel. The stash launcher only
// exists for the base kernel, so the engine must consult this before using the stash.
bool dsa_sparse_mqa_k4v2_dpos_kvstash_eligible(int M, int n_heads, int mqa_splits, bool allow_all_m = false);

// dsa_sparse_mqa_k4v2_eden_d256_kvstash_kernel: a byte-for-byte copy of the base kvreuse kernel
// (FAST_EXP2 / TRACK_STR_TOP8 folded to false) whose only difference is the KV byte source: each selected
// row's 256 bytes are read from kv_stash[(stash_m * topk_cap + k) * 256], using the original m=1 row.
// Identical math and validity -> bit-identical output; the legacy kernel is textually untouched.
void launch_dsa_sparse_mqa_k4v2_dpos_kvstash(
    const float* q_in,
    const uint8_t* kv_stash,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    int M,
    const int32_t* d_early_stop,
    const float* d_head_alpha,
    uint32_t layer_idx,
    const int32_t* d_row_lens,
    const int32_t* d_prefix_lens,
    const int32_t* d_slot_phys_base,
    int kv_row_cap, const int32_t* d_row_map = nullptr, bool allow_all_m = false);

// ---- Wave-125-B1: V4 m=2..k active-row compaction control (single thread, graph-safe) ----
// B4PktLayout / B4HardRows / B4PktRowArrayDesc: see nemochonk_w125_b_specdepth_kvstash.hpp (pure C++20).
// Materializes, inside the lifetime-dead d_idx_scores_ tail (rebuilt per V4 pair, 0 host syncs):
//   d_row_map[i] (i < n_hard)  : original flat row index of compacted row i (hard slots in slot order)
//   d_pkt_out                  : copy of *d_pkt_in with every [16] row array compacted to the first
//                                n_hard rows (slot arrays copied verbatim; row_off[b] remapped as a
//                                monotonic prefix sum so gdp_decode_fused_h3_batch_parallel_kernel
//                                computes n_rows = row_off[b+1] - row_off[b] == 0 for easy slots
//                                and == hard_rows[b] for hard slots).
// Writes n_hard to *d_n_hard (device; the host already knows it as the baked sum).
void launch_b4_compaction_build(
    const void* d_pkt_in,      // BatchDecodePacket (device)
    void* d_pkt_out,           // BatchDecodePacket (device)
    int M, int B,
    const hf::nemochonk::w125b::B4PktLayout& layout,
    const hf::nemochonk::w125b::B4HardRows& hard_rows,
    const hf::nemochonk::w125b::B4PktLayout* d_layout,
    const int32_t* d_hard_rows,
    int32_t* d_row_map,        // [16]
    int32_t* d_n_hard,         // [1]
    cudaStream_t stream);

// Row gather/scatter of byte planes (row_bytes multiple of 16; throws otherwise):
// dst[i] = src[row_map[i]] for i < n (gather) / dst[row_map[i]] = src[i] (scatter). 128-bit vectorized.
void launch_b4_rows_gather_bytes(const uint8_t* src, const int32_t* d_row_map, int n, int row_bytes,
                                 uint8_t* dst, cudaStream_t stream);
void launch_b4_rows_scatter_bytes(const uint8_t* src, const int32_t* d_row_map, int n, int row_bytes,
                                  uint8_t* dst, cudaStream_t stream);
// Scalar int32 row gather (e.g. d_v4_m2_raw_counts_): dst[i] = src[row_map[i]] for i < n (n <= 32).
void launch_b4_rows_gather_i32(const int32_t* src, const int32_t* d_row_map, int n,
                               int32_t* dst, cudaStream_t stream);
// Wave-82 P07b: 1-warp NoPE-DSA Pointer-Copy Top-8 extractor (M=1, n_heads<=16, D=256, EDEN K4V2).
void launch_dsa_sparse_mqa_k4v2_eden_str_dpos(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    const int32_t* d_past_len, int mqa_splits,
    int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    uint32_t layer_idx,
    const int32_t* d_early_stop,
    void* d_str_scratch,
    size_t str_scratch_bytes,
    hf::nemochonk::dsa_str::Top8* d_str_top8_out,
    const int32_t* d_logical_pos,
    int32_t host_logical_pos,
    int32_t cap,
    int32_t sink_slots,
    int32_t guard_slots,
    bool dig_active,
    bool kv_is_ring,
    const int32_t* d_valid_floor_pos);

void launch_dsa_sparse_mqa_k4v2_eden_str(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    float* out_f32,
    int past_len, int n_heads, int D, int topk_cap, float scale,
    cudaStream_t stream,
    uint32_t layer_idx,
    void* d_str_scratch,
    size_t str_scratch_bytes,
    hf::nemochonk::dsa_str::Top8* d_str_top8_out,
    int32_t host_logical_pos,
    int32_t cap,
    int32_t sink_slots,
    int32_t guard_slots,
    bool dig_active,
    bool kv_is_ring,
    const int32_t* d_valid_floor_pos);

// ============================================================================
// Wave-29 Workstream B: NEFON_DSA_STRIDE_KV (0|2|3) + StrideMTP-ZeroPCIe
// Graph-capturable, zero-sync device kernels for contiguous GPU [W | R] reuse.
// Strictly additive: 100% of existing signatures and ABIs are preserved.
// ============================================================================

inline constexpr int kDsaStrideK4V2RowPayloadBytes = 240;
inline constexpr int kDsaStrideK4V2RowBytes = 256; // W39-2: 256 B cache-line-aligned row stride (payload stays 240 B)
inline constexpr int kDsaStrideDefaultAnchorCap = 2048;
inline constexpr int kDsaStrideDefaultMaxRecent = 16;

// (a) Gathers up to `topk_cap` (<= 2048) selected 240 B K4V2/EDEN-K4V2 rows from
// host-pinned or GPU KV cache (`kv_cache_bytes`) into contiguous GPU working-set `W`
// (`d_workset_kv`, 480 KiB/layer @ topk_cap=2048) via vectorized 15 x uint4 loads/stores
// (2 rows/warp = 30/32 active lanes, 0 flat_loads on 16-byte aligned pointers).
// When `d_need_refresh != nullptr && *d_need_refresh == 0`, returns immediately (0 PCIe reads)
// and leaves `d_workset_kv` and `*d_anchor_count_out` untouched.
// When `d_topk_idx == nullptr`, gathers dense rows [0, min(seq_len, topk_cap)).
void launch_dsa_stride_gather_k4v2(
    const uint8_t* kv_cache_bytes,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    uint8_t* d_workset_kv,
    int topk_cap,
    int past_len,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_need_refresh = nullptr,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_prefix_lens = nullptr,
    const int32_t* d_slot_phys_base = nullptr,
    int kv_row_cap = 0,
    int32_t* d_anchor_count_out = nullptr);

// (b) 1-CTA (1 Wave32, 0 B LDS, 0 CTA barriers, < 3 us, zero host sync) graph-capturable
// cosine-drift & stride-schedule gate:
//   need_refresh = (stride <= 1) || (anchor_pos < 0) || (cur_past_len < anchor_pos)
//               || (cur_past_len - anchor_pos >= stride)
//               || !isfinite(cos(qbar_t, q_anchor)) || (cos(qbar_t, q_anchor) < cos_tau)
// When `idx_heads > 1`, averages `q_t[idx_heads, dim]` in registers into `qbar[dim]`.
// When `update_anchor_on_refresh && need_refresh`, writes `qbar -> q_anchor` and
// `*d_anchor_pos = cur_past_len` in the same launch.
void launch_dsa_stride_cosine_gate(
    const float* q_t,
    float* q_anchor,
    int dim,
    const int32_t* d_past_len,
    int past_len,
    int32_t* d_anchor_pos,
    int stride,
    float cos_tau,
    int32_t* d_need_refresh,
    cudaStream_t stream,
    bool update_anchor_on_refresh = true,
    const int32_t* d_early_stop = nullptr,
    int idx_heads = 1,
    float* d_cos_out = nullptr);

// (c) Graph-capturable, zero-PCIe sparse MQA over contiguous GPU `[W | R]` for K4V2 (D=256,
// both EDEN-unbiased and uniform, plus general-D fallback):
//   - `W` (`d_workset_kv`): `n_anchor` gathered anchor rows (capped at `anchor_cap`).
//     `n_anchor = *d_anchor_count` if non-null, else `min(seq_len, anchor_cap)`.
//   - `R` (`d_recent_kv`): newly appended rows since anchor (capped at `max_recent`).
//     If `d_recent_kv == nullptr && max_recent > 0`, defaults to `d_workset_kv + anchor_cap * 240`
//     (single contiguous `[W | R]` allocation). Pass `max_recent = 0` when `d_workset_kv` holds `W` only.
//   - `n_recent = *d_recent_count` if non-null, else `seq_len - (*d_anchor_pos + 1)` if
//     `d_anchor_pos != nullptr && *d_anchor_pos >= 0`, else 0; clamped to `[0, max_recent]`.
//   - Optional `d_anchor_topk_idx`: masks out anchor slots with id < 0 or >= seq_len.
void launch_dsa_sparse_mqa_k4v2_stride_reuse(
    const float* q_in,
    const uint8_t* d_workset_kv,
    const uint8_t* d_recent_kv,
    const int32_t* d_anchor_count,
    const int32_t* d_anchor_pos,
    float* out_f32,
    const int32_t* d_past_len,
    int past_len,
    int mqa_splits,
    int M,
    int n_heads,
    int D,
    int anchor_cap,
    int max_recent,
    float scale,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    const float* d_head_alpha = nullptr,
    bool eden_unbiased = false,
    uint32_t layer_idx = 0,
    const int32_t* d_row_lens = nullptr,
    const int32_t* d_recent_count = nullptr,
    const int32_t* d_anchor_topk_idx = nullptr);

// Ultra-Long Prefill Host-KV Staging (Zero-Extra-VRAM):
// When total_pos * row_bytes > staging_bytes and all queries are sparse (past_len >= topk_cap),
// gathers only the unique selected top-K KV rows into `staging_buf` in strictly ascending order
// (guaranteeing remapped_slot <= orig_pos < seq_len) and remaps `d_topk_idx` -> `out_remapped_topk`.
// Sync-free by default when pigeonhole-safe (M * topk_cap <= max_unique_cap): launches a fixed-grid
// indirect gather reading *d_unique_cnt on GPU (0 D2H readback, 0 stream sync).
// Falls back to the legacy synced path only when M * topk_cap > max_unique_cap or NEFON_DSA_STAGE_UNIQUE_SYNC=1.
// Returns true on success (bit-exact vs direct host KV); returns false if unique rows exceed capacity.
bool launch_dsa_stage_unique_host_kv(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream);

// Helper: compute pigeonhole-safe sub-batch size M_sub such that M_sub * topk_cap <= max_unique_cap.
int dsa_stage_unique_max_sub_m(
    int total_pos, int topk_cap, size_t row_bytes, size_t staging_bytes);

// Sync-free GPU-only indirect gather with optional current-chunk VRAM bypass.
// Caller guarantees M * topk_cap <= max_unique_cap (tile via dsa_stage_unique_max_sub_m).
// Returns false (0 kernels launched) if arguments are invalid or pigeonhole condition fails.
// Launches fixed-grid gather reading *d_unique_cnt directly on GPU (0 D2H, 0 stream sync).
bool launch_dsa_stage_unique_host_kv_nosync(
    const uint8_t* kv_cache_host_dev,
    const uint8_t* d_cur_kv,     // nullable: VRAM tx buf covering [cur_kv_past, cur_kv_past + cur_kv_m)
    int cur_kv_past,
    int cur_kv_m,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream);

// Block-3A: Graph-Capture-Safe, Zero-Sync, Zero-Atomic Exact Union Verify
// Supports M in [2..11], K in [1..4096], arbitrary int32_t context length (3 passes <= 16,777,215, 4 passes above).
// Carves all buffers inside `staging_buf` (d_scratch_bf16_, 0.0 MiB extra VRAM).
// Caller MUST guarantee every row m in [0..M-1] is strictly sparse (past_len >= topk_cap).
// Returns false (zero kernels launched) if arguments are unsupported or `staging_bytes` is insufficient.
bool launch_dsa_exact_union_host_kv_dpos(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream,
    const int32_t** out_unique_pos = nullptr,
    const int32_t** out_d_union_count = nullptr,
    const int32_t* d_early_stop = nullptr);

bool launch_dsa_exact_union_host_kv(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    size_t row_bytes,
    void* staging_buf,
    size_t staging_bytes,
    const uint8_t*& out_staged_kv,
    const int32_t*& out_remapped_topk,
    cudaStream_t stream,
    const int32_t** out_unique_pos = nullptr,
    const int32_t** out_d_union_count = nullptr);

// Block-3B: Opt-in Trunk-Seeded MTP Candidate Union (zero-sync, graph-capture-safe)
// Builds strictly ascending deduplicated U union [max(0, eff_past + M - 256), eff_past + M).
void launch_dsa_mtp_seed_build_from_union_dpos(
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    const int32_t* d_past_len,
    int M,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

void launch_dsa_mtp_seed_build_from_union(
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    int past_len,
    int M,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream);

// Deduplicates d_topk_idx[M, topk_cap] via `staging_buf` (no compact_kv needed) and appends recent 256 window tokens.
bool launch_dsa_mtp_seed_build_from_topk_dpos(
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    void* staging_buf,
    size_t staging_bytes,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

bool launch_dsa_mtp_seed_build_from_topk(
    const int32_t* d_topk_idx,
    const int32_t* d_topk_counts,
    int past_len,
    int max_seq_len,
    int M,
    int topk_cap,
    void* staging_buf,
    size_t staging_bytes,
    int max_seed_cap,
    int32_t* d_seed_idx,
    int32_t* d_seed_cnt,
    cudaStream_t stream);

// Scores Layer-9 MTP indexer queries ONLY against `d_cand_idx[0..*d_cand_cnt-1]` (i4 uses -7.5f offset; fp8 uses LUT)
// and selects exact Top-K (`topk`) under (score DESC, orig_token_idx ASC) with zero host syncs.
void launch_dsa_idx_score_topk_candidates_dpos(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* d_cand_idx,
    const int32_t* d_cand_cnt,
    int max_cand_cap,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4 = false,
    const int32_t* d_early_stop = nullptr);

void launch_dsa_idx_score_topk_candidates(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* d_cand_idx,
    const int32_t* d_cand_cnt,
    int max_cand_cap,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int past_len,
    int idx_h, int idx_d, int topk,
    cudaStream_t stream,
    bool idx_int4 = false);

// Stage-2 Page-BALSA-64 Active-Page Indexer Scorer (implemented in nemochonk_page_balsa64.cu).
// key_format: 0 = kF32, 1 = kFp8E4M3Fn, 2 = kInt4Wht128.
// Writes exact Core v6 FP32 scores into d_scores_out[m * score_stride + t] for surviving causal
// tokens and -FLT_MAX for pruned tokens (directly compatible with dsa_idx_topk_*).
// Falls back cleanly to full causal scan when *d_overflow_flag != 0 or *d_active_count <= 0.
void launch_dsa_idx_score_active_pages_pb64(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    int32_t key_format,
    const int32_t* d_active_pages,
    const int32_t* d_active_count,
    const int32_t* d_overflow_flag,
    int max_active_pages,
    int max_pages,
    float* d_scores_out,
    size_t score_stride,
    int past_len,
    int M,
    int idx_h,
    const int32_t* d_past_len,
    const int32_t* d_early_stop,
    cudaStream_t stream);

// ============================================================================
// R12-2: Live GPU SID-Cache Two-Stage 0-FN Block-Skip Indexer (WHT-128 INT4)
// ============================================================================

static constexpr uint32_t kSidFlagNone        = 0u;
static constexpr uint32_t kSidFlagVaultedInf  = 1u << 0; // Fail-closed: always keep block active
static constexpr uint32_t kSidFlagMutableTail = 1u << 1; // Fail-closed: partial/mutable tail block

struct alignas(16) SidBlockSummary288 {
    half     centroid[128]; // 256 B: FP16 mean of dequantized WHT-128 INT4 keys in block
    float    radius_l2;     //   4 B: max_{j in blk} ||k_j - c_half||_2 (measured vs stored FP16 centroid)
    float    max_norm_l2;   //   4 B: max_{j in blk} ||k_j||_2
    float    eps_i4_max;    //   4 B: max_{j in blk} sqrt(8 * sum_{g=0..3} s_g^2)
    uint32_t valid_count;   //   4 B: valid token count in block [0..B_blk]
    uint32_t flags;         //   4 B: bitmask of kSidFlag*
    uint32_t pad[3];        //  12 B: reserved
};
static_assert(sizeof(SidBlockSummary288) == 288, "SidBlockSummary288 must be exactly 288 bytes");

// Builds or updates SidBlockSummary288 summaries on GPU for newly written idx_int4 blocks
// [first_block, first_block + num_blocks) with B_blk tokens/block (e.g. 256 or 8192).
void launch_dsa_sid_build_block_summaries_i4(
    const uint8_t* idx_k_cache_bytes,
    SidBlockSummary288* summaries,
    int first_block,
    int num_blocks,
    int B_blk,
    int total_tokens,
    cudaStream_t stream,
    const uint8_t* block_vaulted_flags = nullptr,
    const int32_t* d_total_tokens = nullptr);

// Stage-1: Scores VRAM SidBlockSummary288 blocks against iq[M, 4, 128] + signed iw_scaled[M, 4],
// computes exact 0-FN Cauchy-Schwarz upper/lower bounds (fail-closed on VAULTED_INF/MUTABLE_TAIL/NaN),
// and compacts active block indices into d_active_blocks[0..*d_active_count).
// If *d_active_count > max_active_blocks, Stage-2 detects overflow and fails closed to full scan.
void launch_dsa_idx_score_sid_skip_stage1(
    const float* iq,
    const float* iw_scaled,
    const SidBlockSummary288* summaries,
    int32_t* d_active_blocks,
    int32_t* d_active_count,
    int max_active_blocks,
    int num_blocks,
    int B_blk,
    int past_len,
    int M,
    int topk,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_row_lens = nullptr,
    const float* d_tau_override = nullptr,
    bool include_eps_i4 = false,
    float* d_block_ubs = nullptr);

// Stage-2: Scores ONLY active blocks (d_active_blocks[0..*d_active_count)) using exact 72 B
// WHT-128 INT4 keys into the existing d_scores_out buffer (0 extra score buffer; directly
// compatible with dsa_idx_topk_*). Fails closed to full causal scan on overflow/invalid count.
void launch_dsa_idx_score_sid_skip_i4(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    const int32_t* d_active_blocks,
    const int32_t* d_active_count,
    int max_active_blocks,
    int num_blocks,
    int B_blk,
    float* d_scores_out,
    size_t score_stride,
    int past_len,
    int M,
    int idx_h,
    int topk,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_early_stop = nullptr,
    const int32_t* d_row_lens = nullptr,
    bool clear_skipped_to_neg_inf = true);

// ============================================================================
// Wave-78 Track 1: Multi-CTA Parallel Merge, Coalesced uint4 NT Decode Indexer
// (Dual-Zone Split + Active-Block-List), 0-FN GpuSid64 + AnchorDelta-Sub15,
// and 256-Thread 2-Rows/Warp NT Exact-Union KV Gather (100% Pure-Kernel, AQL-Safe)
// ============================================================================

inline constexpr int      kSid64BlockSize       = 64;
inline constexpr int      kSid64HeadDim         = 128;
inline constexpr int      kSid64Heads           = 4;
inline constexpr int      kSid64MaxVerifyM      = 8;
inline constexpr int      kSid64NumAnchors      = 2;
inline constexpr int      kSid64SeedTopBlocks   = 12;
inline constexpr int      kSid64SeedRecentKeys  = 256;
inline constexpr int      kSid64SeedSinks       = 128;
inline constexpr int      kSid64SeedTotalCap    = 2048 + kSid64SeedRecentKeys + kSid64SeedTopBlocks * kSid64BlockSize; // 3072
inline constexpr int      kSid64SeedSplits      = 16;   // Wave-83 D1: grid=(16, M) -> 64 CTAs @ M=4
inline constexpr int      kSid64SeedHistBins    = 2048; // 11-bit sortable-float histogram
inline constexpr int      kSid64KeepBitsWords   = 4096; // 16 KiB covers up to 8,388,608 tokens (131,072 blocks)
inline constexpr int      kStreamMergeParSplits = 16;

inline constexpr uint16_t kSid64CountMask       = 0x007Fu; // [6:0] valid token count in [0..64]
inline constexpr uint16_t kSid64FlagVaultedInf  = 0x8000u; // fail-closed: always keep block
inline constexpr uint16_t kSid64FlagMutable     = 0x4000u; // fail-closed: partial/tail block
inline constexpr uint16_t kSid64FlagSinkPin     = 0x2000u; // always keep block 0 (sinks)

// 8 B metadata paired with SoA int8_t centroid[128] (136 B/blk total).
struct alignas(8) Sid64Meta8 {
    uint16_t c_scale_f16;   // INT8 centroid scale: c_hat[d] = float(c_i8[d]) * c_scale
    uint16_t radius_f16;    // FP16 ceil(max_j ||k_j - c_hat||_2 * (1 + 1.6e-5) + 1e-7)
    uint16_t max_norm_f16;  // FP16 ceil(max_j ||k_j||_2 * (1 + 1.6e-5) + 1e-7)
    uint16_t flags_count;   // [6:0]=valid_count, [15]=VAULTED_INF, [14]=MUTABLE, [13]=SINK
};
static_assert(sizeof(Sid64Meta8) == 8 && alignof(Sid64Meta8) == 8, "Sid64Meta8 must be 8 B");

struct alignas(64) Sid64AnchorQ {
    float   q[kSid64Heads][kSid64HeadDim]; // 2048 B
    float   w[kSid64Heads];                //   16 B
    float   q_norm[kSid64Heads];           //   16 B
    int32_t valid_blocks;                  //    4 B: [0, valid_blocks) have certified anc_bmax[b]
    int32_t valid_flag;                    //    4 B: 1 = anchor populated, 0 = empty
    int32_t pad[6];                        //   24 B -> 2112 B
};
static_assert(sizeof(Sid64AnchorQ) == 2112 && alignof(Sid64AnchorQ) == 64, "Sid64AnchorQ must be 2112 B");

struct alignas(64) Sid64LayerCtrl {
    int32_t built_blocks;      // full 64-tok blocks built in centroids_i8 / meta8
    int32_t active_count;      // Stage-1 output: surviving block count
    int32_t overflow_flag;     // 1 => fail-closed full scan in Stage-2
    int32_t anc_write_slot;    // next anchor slot to update on refresh (0 or 1)
    int32_t refresh_this_step; // 1 => record certified UB / exact block max into anc_bmax[anc_write_slot]
    int32_t seed_blocks_cnt;   // reserved diagnostic counter
    int32_t pad[10];
};
static_assert(sizeof(Sid64LayerCtrl) == 64, "Sid64LayerCtrl must be 64 B");

// Multi-CTA 2-stage parallel merge over P partition Top-K lists (bit-exact vs legacy 1-CTA merge,
// with warp-ballot zero-score skip, 8-warp parallel prefix scan, and zero i/per_p division).
// If d_merge_tmp_k/j == nullptr, runs fast 1-CTA merge fallback (still warp-ballot + parallel scan).
// Optional d_prev_topk_out (length topk) writes row M-1's Top-K in-kernel (0 cudaMemcpyAsync!).
void launch_dsa_idx_stream_decode_merge_par(
    const uint32_t* all_k,
    const int32_t*  all_j,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    uint32_t* d_merge_tmp_k,   // optional: [M * S * topk] (or nullptr for 1-CTA fast path)
    int32_t*  d_merge_tmp_j,   // optional: [M * S * topk]
    int host_past_len,
    int M, int topk, int P,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    const int32_t* d_early_stop = nullptr,
    bool uniform_prefix_len = false,
    int merge_splits = kStreamMergeParSplits,
    const int32_t* d_num_active = nullptr,
    const int32_t* d_overflow_flag = nullptr,
    int active_block_size = kSid64BlockSize,
    int32_t* d_prev_topk_out = nullptr,
    Sid64LayerCtrl* d_sid64_ctrl = nullptr,
    int max_blocks = 0);

// Coalesced uint4 NT WHT-128 INT4 decode indexer (72 B/row, 64-row = 4,608 B = 9 x 32 x uint4).
// Supports:
//   (a) Dual-Zone Split-Pointer mode:
//       - Simple split: hot_prefix_end > 0, hot_ring_cap == 0 => [0, hot_prefix_end) from idx_k_hot
//       - Sink + circular ring: hot_ring_cap > 0 => [0, hot_sink_len) + recent ring from idx_k_hot
//   (b) Active-Block-List mode: d_active_blocks != nullptr && d_num_active != nullptr
//       (fails closed to full scan if d_overflow_flag != nullptr && *d_overflow_flag != 0).
//   (c) Optional d_warm_tau[M] lower-bound pre-seed (strictly <= true tau_2048).
//   (d) Optional exact anchor block-max tightening into d_anc_bmax_all[slot * max_blocks + b]
//       when d_sid64_ctrl->refresh_this_step != 0.
void launch_dsa_idx_stream_decode_i4_fast(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cold,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    int host_past_len,
    const int32_t* d_past_len,
    int max_seq_cap,
    int M, int topk,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool uniform_prefix_len = false,
    const uint8_t* idx_k_hot = nullptr,
    int hot_prefix_end = 0,
    int hot_sink_len = 0,
    int hot_ring_cap = 0,
    const int32_t* d_active_blocks = nullptr,
    const int32_t* d_num_active = nullptr,
    const int32_t* d_overflow_flag = nullptr,
    int active_block_size = kSid64BlockSize,
    const float* d_warm_tau = nullptr,
    int32_t* d_prev_topk_out = nullptr,
    uint16_t* d_anc_bmax_all = nullptr,
    Sid64LayerCtrl* d_sid64_ctrl = nullptr,
    int max_blocks = 0,
    // Wave-125-A: explicit residency of idx_k_cold when idx_k_hot == nullptr (1 = VRAM, 0 = host
    // pinned, -1 = probe as before). Skips the hipPointerGetAttributes probe for graph callers.
    int idx_is_vram = -1);

// GpuSid64 pure-kernel builder (100% AQL-safe: 0 cudaMemsetAsync / 0 cudaMemcpyAsync).
//   - If d_past_len != nullptr: incremental 1-CTA decode mode (handles rollback clamping of
//     built_blocks & anc_q[a].valid_blocks, builds newly completed 64-tok blocks, and resets
//     d_ctrl->active_count = 0, d_ctrl->overflow_flag = 0 in-kernel!).
//   - If d_past_len == nullptr: bulk build [first_block, first_block + num_blocks) (prefill/spill).
void launch_dsa_sid64_build_range(
    const uint8_t* idx_k_cold,
    int8_t* d_centroids_i8,
    Sid64Meta8* d_meta8,
    Sid64LayerCtrl* d_ctrl,
    int first_block,
    int num_blocks,
    int total_tokens,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    int M = 1,
    Sid64AnchorQ* d_anc_q = nullptr,
    const uint8_t* idx_k_hot = nullptr,
    int hot_prefix_end = 0,
    int hot_sink_len = 0,
    int hot_ring_cap = 0,
    const uint8_t* d_block_vaulted_flags = nullptr,
    const int32_t* d_early_stop = nullptr);

// GpuSid64 Stage-1a: All-8-Layer Pigeonhole Warm-Start tau_seed[0..M-1] (pure kernel, 0 sync).
// Scores <= 3,072 deduplicated valid causal keys (prev_topk + recent 256 + sinks 128 + strided)
// and emits exact downward-guarded tau_seed[m] <= true tau_2048[m] (or -FLT_MAX fail-closed).
void launch_dsa_sid64_seed_tau(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cold,
    const int32_t* d_prev_topk,
    float* d_warm_tau,
    int host_past_len,
    const int32_t* d_past_len,
    int M, int topk,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    const uint8_t* idx_k_hot = nullptr,
    int hot_prefix_end = 0,
    int hot_sink_len = 0,
    int hot_ring_cap = 0,
    Sid64LayerCtrl* d_ctrl = nullptr,
    void* d_seed_scratch = nullptr,
    size_t seed_scratch_bytes = 0ULL);

// GpuSid64 Stage-1b: 0-FN SubsetNorm15 + AnchorDelta-Sub15 block pruner (pure kernel, 0 sync).
// Evaluates min(U_abs, U_delta_0, U_delta_1) per 64-tok block, keeps all mutable/tail/sink/vaulted
// blocks unconditionally, writes certified UB into anc_bmax[slot] when refresh_this_step != 0.
// When d_keep_bits_scratch (16 KiB) is provided, runs Wave-83 96-CTA 32-lane warp-parallel
// bitmask pruning + 1-CTA parallel popcount prefix compaction emitting d_active_blocks[] in
// 100% strictly ascending block order (zero atomicAdd scrambling, cold-only pruning when
// hot_prefix_end > 0, and 75% cold-block fail-closed linear bypass via overflow_flag=1).
void launch_dsa_sid64_prune_blocks(
    const float* iq,
    const float* iw_scaled,
    const int8_t* d_centroids_i8,
    const Sid64Meta8* d_meta8,
    const float* d_warm_tau,
    Sid64AnchorQ* d_anc_q,
    uint16_t* d_anc_bmax_all,
    Sid64LayerCtrl* d_ctrl,
    int32_t* d_active_blocks,
    int max_active_blocks,
    int max_blocks,
    int host_past_len,
    const int32_t* d_past_len,
    int M, int topk,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool reset_ctrl = false,
    int hot_prefix_end = 0,
    void* d_keep_bits_scratch = nullptr,
    size_t keep_bits_scratch_bytes = 0ULL);

// End-of-prefill helper: seeds anchor slot 0 (exact FP16-ceil block maxima) + prev_topk[0..topk-1].
void launch_dsa_sid64_seed_anchor_from_prefill(
    const float* d_iq_last,
    const float* d_iw_last,
    const uint8_t* idx_k_src,
    const int32_t* d_topk_last,
    int32_t* d_prev_topk_out,
    Sid64AnchorQ* d_anc_q,
    uint16_t* d_anc_bmax_slot0,
    Sid64LayerCtrl* d_ctrl,
    int total_tokens,
    int topk,
    int max_blocks,
    cudaStream_t stream,
    const uint8_t* d_idx_k_hot = nullptr,
    int hot_tokens = 0,
    int hot_sink_len = 0,
    int hot_ring_cap = 0);

// Wave-92 Box64 0-FN decode upgrade (136 B/block binary-compatible w/ w85_prefill_box64).
// Pure-kernel, 0 Arg::Opaque, 0 Memset/Memcpy, 0 host sync inside graph capture.
void launch_dsa_box64_build_range(
    const uint8_t* idx_k_cold,
    uint8_t* d_box_minmax,
    void* d_box_meta8,
    Sid64LayerCtrl* d_ctrl,
    int first_block,
    int num_blocks,
    int total_tokens,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr,
    int M = 1,
    const uint8_t* idx_k_hot = nullptr,
    int hot_prefix_end = 0,
    int hot_sink_len = 0,
    int hot_ring_cap = 0,
    const uint8_t* d_block_vaulted_flags = nullptr,
    const int32_t* d_early_stop = nullptr);

void launch_dsa_box64_prune_blocks(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* d_box_minmax,
    const void* d_box_meta8,
    const float* d_warm_tau,
    Sid64LayerCtrl* d_ctrl,
    int32_t* d_active_blocks,
    int max_active_blocks,
    int max_blocks,
    int host_past_len,
    const int32_t* d_past_len,
    int M,
    int topk,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool reset_ctrl = false,
    int hot_prefix_end = 0,
    void* d_keep_bits_scratch = nullptr,
    size_t keep_bits_scratch_bytes = 0ULL);

void launch_dsa_box64_seed_prev_from_prefill(
    const int32_t* d_topk_last,
    int32_t* d_prev_topk_out,
    Sid64LayerCtrl* d_ctrl,
    int total_tokens,
    int topk,
    int max_blocks,
    cudaStream_t stream);

// 256-thread (8 warps, 2 rows/warp = 32/32 active lanes, 2-way ILP) NT gather for 256 B K4V2 rows.
void launch_dsa_eu_gather_rows_k4v2_256_nt(
    const uint8_t* kv_cache_host_dev,
    const int32_t* d_unique_pos,
    const int32_t* d_union_count,
    uint8_t* d_compact_kv,
    int max_union_slots,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);

// ============================================================================
// 4b. Portable GPU Sampler & Lossless Speculative Verification (CUDA + HIP)
// ============================================================================

struct NemoChonkSampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int   top_k = 0; // <= 0 disables top-k truncation (OpenAI behavior)
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t rng_seed = 0;

    // Optional sparse host penalty & logit-bias lists (applied on GPU in-place before sampling)
    const int32_t* penalty_token_ids = nullptr;
    const int32_t* penalty_token_counts = nullptr;
    int num_penalty_tokens = 0;
    const int32_t* logit_bias_ids = nullptr;
    const float*   logit_bias_vals = nullptr;
    int num_logit_bias = 0;
};

struct GpuSampleRowOut {
    int32_t token = 0;
    int32_t accepted = 0; // 1 if draft_ids[m] accepted, 0 otherwise
};

// Applies sparse logit bias + repetition/presence/frequency penalties in-place on d_logits [M, V],
// including exact incremental counts of d_draft_ids[0..m-1] for row m during speculative verify.
void launch_sampler_apply_penalties_bias(
    float* d_logits,
    int M, int V,
    const int32_t* d_pen_ids,
    const int32_t* d_pen_counts,
    int n_pen,
    const int32_t* d_draft_ids, // optional [M-1] for incremental counts on row m >= 1
    int n_drafts,
    const int32_t* d_bias_ids,
    const float* d_bias_vals,
    int n_bias,
    float rep_penalty,
    float pres_penalty,
    float freq_penalty,
    cudaStream_t stream);

// Core v6 reserved Self-SoftCoT token IDs (992..995): EXL3 decodes zeroed rows as 0.0,
// so sampling and argmax paths hard-mask [992..995] to -inf when enabled and V > 995.
inline constexpr int kReservedMaskLo = 992;
inline constexpr int kReservedMaskHi = 995;

__host__ __device__ __forceinline__ bool is_reserved_token_992_995(
    int tok_id, int vocab_size, bool enabled) noexcept
{
    return enabled && vocab_size > kReservedMaskHi &&
           tok_id >= kReservedMaskLo && tok_id <= kReservedMaskHi;
}

// Shared greedy-argmax skip rule (GPU kernels + CPU tests): up to two request-scoped banned
// tokens ([TOOL_CALLS] without tools, [THINK] at reasoning_effort=none) plus reserved IDs.
__host__ __device__ __forceinline__ bool is_argmax_masked_token(
    int tok_id, int vocab_size, int banned_tok, int banned_tok2, bool mask_reserved) noexcept
{
    return tok_id == banned_tok || tok_id == banned_tok2 ||
           is_reserved_token_992_995(tok_id, vocab_size, mask_reserved);
}

// Lowest token ID that is not request-banned (all-masked argmax fallback).
__host__ __device__ __forceinline__ int first_unbanned_token(
    int vocab_size, int banned_tok, int banned_tok2) noexcept
{
    int t = 0;
    while (t + 1 < vocab_size && (t == banned_tok || t == banned_tok2)) ++t;
    return t;
}

inline void mask_reserved_logits_992_995_host(
    float* logits, int M, int V, bool enabled) noexcept
{
    if (!enabled || !logits || M <= 0 || V <= kReservedMaskHi) return;
    for (int m = 0; m < M; ++m) {
        float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
        for (int t = kReservedMaskLo; t <= kReservedMaskHi; ++t) {
            row[t] = -std::numeric_limits<float>::infinity();
        }
    }
}

void launch_mask_reserved_logits_992_995(
    float* d_logits,
    int M,
    int V,
    cudaStream_t stream);

// Sets up to two banned tokens (and optionally the reserved IDs) to -inf in M rows with one launch.
// d_saved ([M][2], optional) receives the overwritten banned logits for launch_restore_banned_logits.
void launch_mask_banned_and_reserved_logits(
    float* d_logits,
    int M,
    int V,
    int32_t banned_tok,
    int32_t banned_tok2,
    bool mask_reserved_992_995,
    cudaStream_t stream,
    float* d_saved = nullptr);

void launch_restore_banned_logits(
    float* d_logits,
    int M,
    int V,
    int32_t banned_tok,
    int32_t banned_tok2,
    const float* d_saved,
    cudaStream_t stream);

// Wave-130C: Per-row packet-driven hard-ban + reserved masking/restore reading ban_a/ban_b
// from B4RowSampleParam[m] (bit-exact -INFINITY parity with launch_mask_banned_and_reserved_logits,
// 0 VGPR pressure on W128-B sampler kernels, 0 opaque graph_any_order args).
void launch_mask_banned_and_reserved_logits_pkt(
    float* d_logits,
    const hf::nemochonk::w128b::B4RowSampleParam* d_row_params,
    int M,
    int V,
    bool mask_reserved_992_995,
    cudaStream_t stream,
    float* d_saved = nullptr);

void launch_restore_banned_logits_pkt(
    float* d_logits,
    const hf::nemochonk::w128b::B4RowSampleParam* d_row_params,
    int M,
    int V,
    const float* d_saved,
    cudaStream_t stream);

// Batched argmax + exact softmax probability (one launch, one workgroup per row). Banned/reserved tokens
// are excluded from both the argmax and the softmax sum. A fully masked row yields token -1, prob 0.
void launch_argmax_prob_batch_f32(
    const float* d_logits,   // [M][V]
    int32_t* d_toks,         // [M]
    float* d_probs,          // [M]
    int M,
    int V,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr);

// The sampler mixes its launch-local row index into the RNG. This seed makes global row m_global of a
// packed launch draw exactly the numbers of row k_local of a per-slot launch seeded with `seed`.
inline constexpr uint64_t kSamplerRowMix = 0x517cc1b727220a95ULL;
constexpr uint64_t sampler_packed_row_seed(uint64_t seed, int m_global, int k_local) noexcept {
    return seed ^ (static_cast<uint64_t>(k_local + 1) * kSamplerRowMix) ^
           (static_cast<uint64_t>(m_global + 1) * kSamplerRowMix);
}

// Exact GPU Sampler + Lossless Speculative Verification over d_logits [M, V] (1 <= M <= 17).
// For each row m in [0..M-1]:
//   - If d_draft_ids != nullptr && m < n_drafts: tests lossless acceptance u < p_m(x_m),
//     emitting x_m on accept (out[m].accepted=1) or a sample from exact residual p'_m(v != x_m) on reject!
//   - Otherwise (non-speculative or bonus row m == n_drafts): samples y_m ~ p_m(v) directly.
// Supports exact temperature, top_k (>0 only), min_p, top_p, and greedy (temperature <= 1e-6f).
void launch_nemochonk_gpu_sample_verify(
    const float* d_logits,
    int M, int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed,
    const int32_t* d_draft_ids, // optional [n_drafts] on device
    int n_drafts,
    GpuSampleRowOut* d_out,     // [M] on device
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    const uint64_t* d_row_seeds = nullptr);

// DICE (Sync Gumbel-Max) exact verification (same ABI as launch_nemochonk_gpu_sample_verify).
// Stage 1 computes fta = argmax_v(scaled_t(v) + sampler_hash_gumbel(row_seed, m, v)) over the
// filtered support; finalize emits token=fta with accepted=(draft_m >= 0 && fta == draft_m).
// Emitting fta on both hit and miss makes the output marginal exactly p_target (TVD = 0).
//
// Seed contract shared with launch_dice_draft_argmax_gumbel:
//   Verify row m uses row_seed = (d_row_seeds ? d_row_seeds[m] : rng_seed) and hashes
//   sampler_hash_gumbel(row_seed, m, full_vocab_token_v), where m is the verify-launch local row
//   index (0..M-1) and full_vocab_token_v is the token ID in [0, V).
//   Draft row r uses row_seed = d_row_seeds[r * row_seed_stride] and hashes
//   sampler_hash_gumbel(row_seed, r + pos_offset, global_v), where global_v = map[v] or v.
//   For bit-exact DICE coupling, supply identical row_seed for the matching pair, set
//   r + pos_offset == verify m, use the same V/V_full token IDs and the same masked/banned set.
//   When per-row unique seeds are already aligned with draft rows, pass row_seed_stride=1 and
//   pos_offset=0 (m_salt=0), matching sampler_packed_row_seed / kSamplerRowMix. For a 1-row draft
//   targeting verify-local row m, pass M=1, pos_offset=m, and a seed pointer whose element 0 is that
//   verify row's seed. Never mix sampler_packed_row_seed's global row M with a different local m.
void launch_nemochonk_gpu_sample_verify_dice(
    const float* d_logits,
    int M, int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed,
    const int32_t* d_draft_ids,
    int n_drafts,
    GpuSampleRowOut* d_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    const uint64_t* d_row_seeds = nullptr);

// Wave-128B: Device-packet-driven per-row verify sampler (handles arbitrary per-row
// temperature / top_k / top_p / min_p / rng_seed / row_k / greedy / DICE in one fixed
// HIP-Graph-capturable launch sequence with zero opaque args).
void launch_nemochonk_gpu_sample_verify_pkt(
    const float* d_logits,
    int M, int V,
    const hf::nemochonk::w128b::B4RowSampleParam* d_row_params,
    const int32_t* d_draft_ids,
    int n_drafts,
    GpuSampleRowOut* d_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false);

// Wave-83 Track 2: HIP-Graph-capturable static uniform logit-bias kernel for nowait_bias.
// Exits immediately when d_bias_strength[0] == 0.0f (outside [THINK]).
void launch_nemochonk_apply_static_bias(
    float* d_logits,
    int M, int V,
    const int32_t* d_bias_ids,
    const int32_t* d_bias_count,
    const float* d_bias_strength,
    int32_t banned_tok,
    int32_t banned_tok2,
    cudaStream_t stream);

// Wave-111 Track A: HIP-Graph-capturable per-row static logit-bias kernel for mixed-slot
// nowait_bias (e.g. 2x max [-1.0] + 2x persistent [0.0], or mixed [THINK]/Answer slots).
void launch_nemochonk_apply_static_bias_per_row(
    float* d_logits,
    int M, int V,
    const int32_t* d_bias_ids,
    const int32_t* d_bias_count,
    const float* d_row_strengths,
    int32_t banned_tok,
    int32_t banned_tok2,
    cudaStream_t stream);

// Converts sampling min_p in (0, 1) to its log cutoff ln(min_p) for temperature-scaled logits
// (l_v / T >= max(l) / T + ln(min_p) <=> l_v >= max(l) + T * ln(min_p)); returns -inf when disabled.
__host__ __device__ inline float dice_min_p_log_cutoff(float min_p) noexcept {
    // IEEE-754: (min_p > 0.0f && min_p < 1.0f) is already false for NaN, -inf, and +inf.
    if (!(min_p > 0.0f && min_p < 1.0f)) return -__builtin_huge_valf();
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return logf(min_p);
#else
    return std::log(min_p);
#endif
}

// DICE draft argmax under the exact same sampler_hash_gumbel field (0 B RNG state transfer).
// d_draft_logits is [M, V_draft]; d_draft_to_full_id is optional [V_draft] mapping local draft IDs
// to full-vocab IDs (nullptr => identity, e.g. V_draft == V_full == 147456; for 16K draft head
// V_draft=16384, V_full=147456). Writes full-vocab IDs (or -1 if no allowed candidate) to d_out_tokens[M].
// row_seed for row r = d_row_seeds[r * row_seed_stride]; hash row argument =
//   broadcast_pos_offset ? pos_offset : (r + pos_offset).
// Pass broadcast_pos_offset=true for batched same-temp draft_mtp_batch launches where every row
// targets the same verify-local position `step` (not `r + step`).
// Optional banned_tok/banned_tok2/mask_reserved_992_995 must match the verify call for coupling.
// No scratch/allocation/host sync -> safe inside HIP Graph capture.
void launch_dice_draft_argmax_gumbel(
    const float* d_draft_logits,
    const int32_t* d_draft_to_full_id,
    int32_t* d_out_tokens,
    int M, int V_draft, int V_full,
    float temperature,
    const uint64_t* d_row_seeds,
    int row_seed_stride,
    int pos_offset,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    bool broadcast_pos_offset = false);

struct alignas(16) TopKLogprobRowOut {
    int32_t target_id;
    float   target_logprob;
    int32_t top_ids[20];
    float   top_logprobs[20];
};
void launch_extract_topk_logprobs(
    const float* d_logits,
    int M, int V, int top_k,
    const int32_t* d_target_ids,
    TopKLogprobRowOut* d_out_rows,
    cudaStream_t stream);

// Exact single-row softmax top-1 probability reduction (zero 1-MB D2H).
// Writes top1_prob in [0, 1] into d_out_prob (1 float).
// Scratch requirement: at least 128 floats (64 block max + 64 block sumexp).
void launch_logits_row_top1_prob_f32(
    const float* d_logits_row,
    int V,
    float* d_scratch,
    float* d_out_prob,
    cudaStream_t stream);

// ============================================================================
// 5. Latent-MoE Router (NORMALIZED_SIGMOID + router_biases, routed_scale=3.16f)
// ============================================================================

void launch_nemochonk_router_topk(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    const half* wss_phi_row = nullptr,
    uint32_t root_row_mask = 1u,
    float mtp_only_tau_override = 0.0f,
    int mtp_only_min_k_override = 0);

// PSR Training-Free Cache-Prior Reranking (arXiv:2610.34721) over Tier-0 VRAM residency:
//   - Always keeps top `psr_protect` (default 2) experts unchanged.
//   - Counts cold (`expert_to_slot[e] < 0`) experts among ranks `psr_protect..top_k-1`.
//   - If cold count > `psr_cap` (> 0), keeps the highest-scoring `psr_cap` cold experts and
//     deterministically replaces the lowest-scoring excess cold experts with the highest-scoring
//     VRAM-resident experts (`expert_to_slot[e] >= 0`) not already in `topk_ids`.
//   - Renormalizes `topk_weights` using NORMALIZED_SIGMOID (`w / sum(w) * routed_scale`).
//   - `psr_cap <= 0` is a strict no-op (bit-exact baseline).
void launch_nemochonk_psr_rerank(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    const int32_t* expert_to_slot,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    uint64_t* d_rerank_count,
    cudaStream_t stream,
    bool allow_zero_cap = false,
    const int32_t* d_early_stop = nullptr);

// Pure-CPU reference implementation of PSR cache-prior reranking (returns total experts replaced).
uint64_t nemochonk_psr_rerank_cpu(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    const int32_t* expert_to_slot,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k,
    int psr_cap, int psr_protect,
    bool allow_zero_cap = false);

// ============================================================================
// 6. Deterministic CPU FP32 Reference Implementations
// ============================================================================
namespace cpu_ref {

void wide_res_init_cpu(
    const float* emb,
    float* streams,
    int M, int H, int num_res);

void wide_res_read_rmsnorm_cpu(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    float* out,
    int M, int H, int num_res, float eps);

// Convenience alias matching (M, num_residuals, dim, eps) parameter ordering.
void wide_res_read_rmsnorm(
    const float* residuals,
    const float* read_logits,
    const float* norm_w,
    float* out_normed,
    int M, int num_residuals, int dim, float eps);

void wide_res_write_cpu(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res);

void wide_res_write_and_dual_read_rmsnorm_cpu(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps);

void clamped_relu2_cpu(
    float* x,
    size_t n,
    float clamp_scale);

void rmsnorm_f32_cpu(
    const float* x,
    const float* w,
    float* out,
    int M, int H, float eps);

void layernorm_f32_cpu(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int M, int H, float eps);

void vec_add_f32_cpu(
    const float* a,
    const float* b,
    float* out,
    size_t n);

void gdp_conv1d_silu_cpu(
    float* qkv_f32,
    const float* conv_w_f32,
    float* conv_state_f32,
    int M, int C, int conv_k,
    float* state_hist = nullptr,
    size_t hist_stride = 0);

void gdp_compute_gates_cpu(
    const float* decay_raw,
    const float* beta_raw,
    const float* a_log,
    const float* dt_bias,
    bool has_lower_bound,
    float lower_bound,
    float* g_out,
    float* beta_out,
    int M, int V_HEADS, int num_householder,
    float decay_shift = 0.0f,
    float gdp_cder_ratio = 1.0f);

void gdp_recurrence_h3_cpu(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    float* state_hist = nullptr,
    size_t hist_stride = 0);

void gdp_mamba2_gate_and_norm_cpu(
    float* out_f32,
    const float* z_gate_f32,
    const float* o_norm_w,
    int M, int V_HEADS, int DV, float eps);

void gdp_state_quant_vaxis_i8_cpu(
    const float* state_f32,
    int8_t* out_q,
    float* out_scale_f32,
    int num_heads_total,
    int DK,
    int DV);

void gdp_state_dequant_vaxis_i8_cpu(
    const int8_t* q_in,
    const float* scale_f32,
    float* out_state_f32,
    int num_heads_total,
    int DK,
    int DV);

void dsa_kv_quant_store_fp8_cpu(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D);

void dsa_idx_q_prepare_cpu(
    const float* iq_in,
    const float* iw_in,
    float* iq_out,
    float* iw_scaled_out,
    int M, int idx_h, int idx_d);

void dsa_idx_k_quant_store_fp8_cpu(
    const float* ik_in,
    const float* k_norm_w,
    const float* k_norm_b,
    float norm_eps,
    uint8_t* idx_k_cache_bytes,
    int past_len, int M, int max_seq, int idx_d);

void dsa_idx_score_topk_cpu(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_k_cache_bytes,
    float* scores_scratch,
    int32_t* topk_idx,
    int32_t* topk_counts,
    int past_len, int M, int idx_h, int idx_d, int topk);

void dsa_sparse_mqa_cpu(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale);

void dsa_kv_quant_store_k4v2_cpu(
    const float* k_in,
    const float* v_in,
    uint8_t* kv_cache_bytes,
    int past_len, int M, int max_seq, int D);

void dsa_sparse_mqa_k4v2_cpu(
    const float* q_in,
    const uint8_t* kv_cache_bytes,
    const int32_t* topk_idx,
    const int32_t* topk_counts,
    float* out_f32,
    int past_len, int M, int n_heads, int D, int topk_cap, float scale);

void router_topk_cpu(
    const float* router_logits,
    const float* router_biases,
    bool bias_on_logits,
    float routed_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int M, int num_experts, int top_k);

using ::hf::nemochonk::nemochonk_psr_rerank_cpu;

} // namespace cpu_ref

// Wave-59 F1 Track B (implemented in nemochonk_gdp_wy_wmma.cu): opt-in BT=16 (N=48)
// FP16->FP32 WMMA chunkwise WY GDP-H3 prefill. Uses decay-to-chunk-end (<= 1.0) only
// (never divides by running decay) with FP32 state S and ldexpf overflow guard.
namespace gdp_wy_wmma {
bool launch_gdp_wy_wmma_bt16_fp16(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream) noexcept;
bool launch_gdp_wy_wmma_bt32(
    const float* qkv_convolved,
    const float* g_f32,
    const float* beta_f32,
    float* T_scratch,
    size_t scratch_bytes,
    float* state_f32,
    float* out_f32,
    int M, int H_QK, int H_V, int DK, int DV, int num_householder,
    cudaStream_t stream) noexcept;

} // namespace gdp_wy_wmma

// Wave-143-C: W136-C full-occupancy M=9..16 decay+beta BF16 pair GEMV with the legacy
// MEGA_EARLY_EXIT_IF_STOPPED() contract (NEFON_B4_GDP_FULLOCC_EARLY_STOP=1, default "0").
// Bit-identical twin of w136c_bf16_pair_fullocc_kernel (nemochonk_quant.cu) plus one predicated
// top-of-kernel exit; returns false (nothing launched) when the shape is ineligible.
bool launch_bf16_pair_fullocc_early_stop(
    const uint16_t* W0_bf16, int N0, float* y0_f32,
    const uint16_t* W1_bf16, int N1, float* y1_f32,
    const float* x_f32,
    int M,
    int K,
    const int32_t* d_early_stop,
    cudaStream_t stream,
    int nt_override);

// Wave-144-C: Zero-VRAM GDP-H3 flush4 (gamma>=1) task-reset pulse and zero-SVD
// Het-Precision (FP32_slow + INT8_SYM_fast) pack/unpack launchers.
namespace w144c {

Flush4Status launch_gdp_h3_flush4_pulse(
    float* state,
    int n_heads,
    int elems_per_head,
    const float* d_head_log_decay_g,
    const uint8_t* d_fast_head_mask,
    const Flush4Policy& policy,
    cudaStream_t stream) noexcept;

HetStateStatus launch_gdp_hetstate_pack(
    const float* d_state_f32,
    int n_heads,
    int dv,
    int dk,
    const uint8_t* d_fast_head_mask,
    const int32_t* d_head_slot,
    int slow_heads,
    int fast_heads,
    float* d_slow_ssm_f32,
    int8_t* d_fast_ssm_q,
    float* d_fast_ssm_scales,
    cudaStream_t stream) noexcept;

HetStateStatus launch_gdp_hetstate_unpack(
    const float* d_slow_ssm_f32,
    const int8_t* d_fast_ssm_q,
    const float* d_fast_ssm_scales,
    int n_heads,
    int dv,
    int dk,
    const uint8_t* d_fast_head_mask,
    const int32_t* d_head_slot,
    int slow_heads,
    int fast_heads,
    float* d_state_f32_out,
    cudaStream_t stream) noexcept;

} // namespace w144c

// Wave-145-C: N96-H45A / N97-H49A F2 BLOCK_SCALED_INT16_POW2 Chunkwise-WY
// GDP-H3 LDS kernel (w/ HET_FP32_SLOW79 safe bypass) and F3 fused
// O_proj_post + SiLU Gate + Residual + RMSNorm sum_sq launcher.
namespace w145c {

Status launch_gdp_h3_wy_bs_int16_lds(
    const float* d_q_f32,
    const float* d_k_f32,
    const float* d_v_f32,
    const float* d_g_log_f32,
    const float* d_beta_f32,
    int16_t* d_state_q_i16,
    int8_t* d_state_exp2_i8,
    const uint8_t* d_slow_head_fp32_mask,
    float* d_state_f32_slow,
    float* d_out_f32,
    int B,
    int C,
    int n_heads,
    int DK,
    int DV,
    int R,
    cudaStream_t stream) noexcept;

Status launch_gdp_f3_gate_res_sumsq(
    const float* d_o_proj_f32,
    const float* d_z_gate_f32,
    const float* d_x_in_f32,
    float* d_x_out_f32,
    float* d_sum_sq_out,
    float* d_inv_rms_out,
    int M,
    int H,
    float eps,
    cudaStream_t stream) noexcept;

} // namespace w145c

} // namespace nemochonk
} // namespace hf
