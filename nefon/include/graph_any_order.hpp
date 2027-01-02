#pragma once
// ============================================================================
// Native-Linux pack / A: barrier elision for captured decode graphs (NEFON_GRAPH_ANY_ORDER=1)
//
// HIP gives every kernel of a stream the AQL barrier bit, so each kernel waits until the one before it
// has drained. Many neighbours in the verify pass do not touch each other's buffers (router top-k and the
// GDP projections, shared-expert w2 and the MoE grouping, ...). hipExtLaunchKernel(.., hipExtAnyOrderLaunch)
// clears the barrier bit, and hipGraph keeps that flag when the launch is captured.
//
// This header is pure C++: signature parsing, buffer regions and the group rule. The HIP side (link-time
// wrappers of hipLaunchKernel & co.) is csrc/runtime/graph_any_order.cu.
//
// Rule: a kernel joins the open group (no barrier) only if it conflicts with no kernel in it. Two kernels
// conflict if they share a buffer region and at least one of them writes it. Reads and writes come from the
// const-ness of the pointer parameters. Everything the analysis cannot see keeps its barrier (fail closed):
// unknown struct parameters, pointers outside known allocations, kernels that talk through __device__ globals.
//
// Only for captures with small M (decode, verify, MTP). Prefill workspaces run across the border of
// d_shared_big_ and d_scratch_bf16_, so regions would not be a safe unit there.
// ============================================================================
#include "mtp_norm_tail.hpp"
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hf::any_order {

// Optional 2-queue affinity hint used by Frontier-1 2-Queue HSA AQL DAG compilation.
// Main (Queue 0): Mixer (GDP/DSA) + Shared Expert + Wide-Res + Dense + LMHead.
// RoutedMoE (Queue 1): Routed MoE / LC-DMoE branch (routed_down, router, group_experts, moe_w1/w2, routed_up, lc_kernel).
// MtpTail (Queue 1 in coarse_tail_mode only): data-independent post-Layer-39 MTP Step-0 prep overlapped with lm_head.
enum class QueueAffinity : uint8_t { Main = 0, RoutedMoE = 1, MtpTail = 2 };

struct Region { uintptr_t lo = 0, hi = 0; };
struct Access {
    Region r;
    bool write = false;
    bool soft = false; // read of a result whose producer may still run, see PlanItem::soft
    uintptr_t at = 0;  // the pointer itself
};

// ---------------------------------------------------------------- kernel signatures
enum class Arg : uint8_t { Value, Read, Write, Exl3Multi, GdpDelta, GroupPlan, Fp8Multi, Tail, Fp24Planes, W363Fp8, MtpTail, LastKvMerge, Opaque };

struct Signature {
    std::vector<Arg> args;
    bool opaque = false;       // cannot be analysed -> always a barrier
    bool uses_globals = false; // reads or writes a mutable __device__ variable
    int bank_arg = -1;         // position of the `done_bank` argument, see kBankUsers
};

// Kernels that exchange data through __device__ globals instead of arguments.
// tests/test_graph_any_order_cpu.cpp fails if a source file adds one that is missing here.
inline constexpr std::string_view kGlobalUsers[] = {
    "split_h_k1", "split_h_k2",               // g_wr_split_sq1/2 (nemochonk_kernels.cu)
    "draft_head_16k_",                         // g_dh16_part_*     (nemochonk_v7_rdna3_kernels.cu)
    "pb64_score_active_pages_",                // launch counter    (nemochonk_page_balsa64.cu)
    "moe_router_top8_m1_hip_fused",            // g_moe_router_m1_done
    "dsa_idx_m1_dig16k_fused_",                // g_dig16k_hist / g_dig16k_arr (nemochonk_kernels.cu)
    "dsa_sparse_mqa_k4v2_eden_d256_m1_fused_", // g_mqa_m1_arr (nemochonk_kernels.cu)
    "dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_", // g_w140a_mqa_arr (nemochonk_kernels.cu, Wave-140-A)
    "gdn_conv1d_silu_register_sweep", "qsa_",  // Qwen4 path
};

// Kernels that count their finished workgroups in g_exl3_splitk_done[done_bank]. Two that overlap in one bank would mix
// their counts, and an epilogue would run too early. So inside a group the wrapper gives every kernel but the first a bank
// of its own. The first keeps the bank the engine chose: 0, or 1 on the aux stream.
inline constexpr std::string_view kBankUsers[] = {
    "exl3_splitk_f32_lds_kernel", "exl3_rmsnorm_splitk_f32_lds_kernel", "exl3_multi_splitk_f32_lds_kernel",
    "exl3_splitk_m1_mtp_tail_kernel", "exl3_splitk_m1_mtp_pairnorm_tail_kernel",
    "exl3_splitk_f32_lds_m16_tail_kernel"};
inline constexpr int kCounterBanks = 8;                 // moe_trellis_verify_internal.cuh checks the array against it
inline constexpr int kMaxGroup = kCounterBanks - 1;
inline constexpr int bank_for(int position) noexcept { return position + 1; } // position 1, 2, ... inside the group
inline constexpr uint32_t kAllCounterBanksMask = (1u << kCounterBanks) - 1u;

// Claims a unique counter bank in [0, kCounterBanks) from `mask`.
// Returns -1 when all banks are already occupied in the current open wave (caller must emit a barrier and reset `mask`).
inline constexpr int assign_wave_bank(uint32_t& mask, int preferred) noexcept {
    if (preferred >= 0 && preferred < kCounterBanks) {
        const uint32_t bit = 1u << static_cast<uint32_t>(preferred);
        if ((mask & bit) == 0u) {
            mask |= bit;
            return preferred;
        }
    }
    const uint32_t free_bits = (~mask) & kAllCounterBanksMask;
    if (free_bits == 0u) return -1;
    const int chosen = std::countr_zero(free_bits);
    mask |= (1u << static_cast<uint32_t>(chosen));
    return chosen;
}

// Wave-141-B: Patch-J (WideResTail) and Patch-L (LoraTail) count 1 arrival per 128-col block (gridDim.x).
// Multi-row-group launches (gridDim.z > 1, e.g. W137-C/W140-D ordered mtp_linear 3072x6144) emit gridDim.z
// completions per column block and would fire the tail early -> fail closed when gridDim.z > 1.
inline constexpr bool tail_producer_grid_safe(uint32_t grid_z) noexcept { return grid_z <= 1u; }

inline bool is_scalar_type(std::string_view t) noexcept {
    static constexpr std::string_view k[] = {
        "int", "unsigned int", "float", "bool", "unsigned long", "long", "unsigned short", "short",
        "unsigned char", "signed char", "char", "double", "unsigned long long", "long long", "half", "__half"};
    return std::find(std::begin(k), std::end(k), t) != std::end(k);
}

inline Arg classify_param(std::string_view t) noexcept {
    while (!t.empty() && t.front() == ' ') t.remove_prefix(1);
    while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
    if (t.find('*') != std::string_view::npos) {
        // "float const*" reads, "float*" writes. A pointer to pointers hides buffers behind one level.
        // The LoRA slot tables hold pointers too, but only to adapter weights, which no kernel of a graph writes.
        constexpr std::string_view slot = "RuntimeLoRASlotDesc const*";
        if (const size_t p = t.find(slot); p != std::string_view::npos && t.substr(p + slot.size()) == " const*") return Arg::Read;
        if (t.find('*') != t.rfind('*')) return Arg::Opaque;
        return t.find(" const*") != std::string_view::npos ? Arg::Read : Arg::Write;
    }
    if (is_scalar_type(t)) return Arg::Value;
    if (t.size() >= 19 && t.substr(t.size() - 19) == "Exl3MultiKernelArgs") return Arg::Exl3Multi;
    if (t.size() >= 16 && t.substr(t.size() - 16) == "BatchGdpDeltaOut") return Arg::GdpDelta;
    if (t.size() >= 17 && t.substr(t.size() - 17) == "Exl3GroupPlanView") return Arg::GroupPlan;
    if (t.size() >= 14 && t.substr(t.size() - 14) == "Fp8MultiM1Args") return Arg::Fp8Multi;
    if (t.size() >= 11 && t.substr(t.size() - 11) == "WideResTail") return Arg::Tail; // empty until the graph pass fills it in
    if (t.size() >= 8 && t.substr(t.size() - 8) == "LoraTail") return Arg::Tail;
    if (t.size() >= 10 && t.substr(t.size() - 10) == "FP24Planes") return Arg::Fp24Planes; // { uint16_t* hi; uint8_t* lo; }
    if (t.size() >= 11 && t.substr(t.size() - 11) == "W363Fp8Args") return Arg::W363Fp8; // W363Fp8Proj p[8]; int count; float clamp_scale;
    if (t.size() >= 11 && t.substr(t.size() - 11) == "MtpNormTail") return Arg::MtpTail; // Wave-83 Track 5 M=1 MTP norm tail
    // Wave-108C: zero-pointer trivially copyable by-value POD structs (dh16_tree2.hpp: TreeVerifyMeta=28 B, GdpTreePath=12 B).
    // Exact qualified/::suffix match prevents accidentally accepting unrelated *TreeVerifyMeta/*GdpTreePath structs.
    auto has_exact_struct = [&](std::string_view qualified, std::string_view bare) noexcept {
        if (t == bare || t == qualified) return true;
        return t.size() > bare.size() + 2 &&
               t.substr(t.size() - bare.size()) == bare &&
               t.substr(t.size() - bare.size() - 2, 2) == "::";
    };
    if (has_exact_struct("hf::nemochonk::dh16_tree2::TreeVerifyMeta", "TreeVerifyMeta")) return Arg::Value;
    if (has_exact_struct("hf::nemochonk::dh16_tree2::GdpTreePath", "GdpTreePath")) return Arg::Value;
    // Wave-141-B: audited zero-pointer trivially copyable by-value POD structs (exact qualified match only):
    //   - B4PktLayout / B4HardRows (nemochonk_w125_b_specdepth_kvstash.hpp, b4_compaction_baked_kernel)
    //   - ToolTombstoneTable (nemochonk_tool_tombstone.hpp, 512 B, dsa_apply_tool_tombstone_mask_kernel)
    //   - FarLseBias (nemochonk_lastkv_device.cuh, 64 B, lastkv_online_lse_merge_kernel)
    //   - Pro7Codebook (nemochonk_engine.cu, 80 B, pro7_prefix_partials)
    if (t == "hf::nemochonk::w125b::B4PktLayout" ||
        t == "hf::nemochonk::w125b::B4HardRows" ||
        t == "hf::nemochonk::tool_tombstone::ToolTombstoneTable" ||
        t == "hf::nemochonk::lastkv::FarLseBias" ||
        t == "hf::nemochonk::Pro7Codebook") return Arg::Value;
    // Wave-141-B: exact qualified match for LastKV merge struct (4 const float* reads + 2 float* writes).
    if (t == "hf::nemochonk::lastkv::MergeArgs") return Arg::LastKvMerge;
    return Arg::Opaque;
}

// `dem` is a demangled kernel, e.g. "void ns::f<4, true>(float const*, int, float*)".
inline Signature parse_signature(std::string_view dem) {
    Signature s;
    const size_t end = dem.rfind(')');
    if (end == std::string_view::npos) { s.opaque = true; return s; }
    int depth = 0;
    size_t open = std::string_view::npos;
    for (size_t i = end + 1; i-- > 0;) {
        if (dem[i] == ')') ++depth;
        else if (dem[i] == '(' && --depth == 0) { open = i; break; }
    }
    if (open == std::string_view::npos) { s.opaque = true; return s; }
    for (std::string_view g : kGlobalUsers)
        if (dem.substr(0, open).find(g) != std::string_view::npos) s.uses_globals = true;
    const std::string_view params = dem.substr(open + 1, end - open - 1);
    int angle = 0;
    size_t b = 0;
    for (size_t i = 0; i <= params.size(); ++i) {
        if (i == params.size() || (params[i] == ',' && angle == 0)) {
            const std::string_view p = params.substr(b, i - b);
            if (!p.empty() && p != "void") {
                s.args.push_back(classify_param(p));
                if (s.args.back() == Arg::Opaque) s.opaque = true;
            }
            b = i + 1;
        } else if (params[i] == '<' || params[i] == '(') ++angle;
        else if (params[i] == '>' || params[i] == ')') --angle;
    }
    for (std::string_view g : kBankUsers) {
        if (dem.substr(0, open).find(g) == std::string_view::npos) continue;
        // the signature ends with (.., const int32_t* d_early_stop, int done_bank), then WideResTail and LoraTail if it has them
        size_t n = s.args.size();
        std::string_view head = params;
        while (n > 0 && s.args[n - 1] == Arg::Tail) { --n; head = head.substr(0, head.rfind(',')); }
        const bool as_expected = n >= 2 && s.args[n - 1] == Arg::Value && s.args[n - 2] == Arg::Read &&
                                 head.substr(head.rfind(',') + 1).find("int") != std::string_view::npos;
        if (as_expected) s.bank_arg = static_cast<int>(n) - 1;
        else s.uses_globals = true;
    }
    return s;
}

// ---------------------------------------------------------------- buffer regions
// Sub-allocations of the static arena. A pointer anywhere inside one stands for the whole sub-allocation.
class RegionTable {
public:
    void add(const void* p, size_t n) {
        if (!p || !n) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
        v_.insert(std::upper_bound(v_.begin(), v_.end(), lo,
                                   [](uintptr_t a, const Region& r) { return a < r.lo; }), Region{lo, lo + n});
    }
    void drop(const void* p, size_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + n;
        std::erase_if(v_, [&](const Region& r) { return r.lo >= lo && r.hi <= hi; });
    }
    // Cuts the region around `at` in two. Only valid if no kernel that starts below `at` reaches beyond it.
    bool split(const void* at) {
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t a = reinterpret_cast<uintptr_t>(at);
        for (size_t i = 0; i < v_.size(); ++i) {
            if (a <= v_[i].lo || a >= v_[i].hi) continue;
            const Region hi{a, v_[i].hi};
            v_[i].hi = a;
            v_.insert(std::upper_bound(v_.begin(), v_.end(), a, [](uintptr_t x, const Region& r) { return x < r.lo; }), hi);
            return true;
        }
        return false;
    }
    bool find(const void* p, Region& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        auto it = std::upper_bound(v_.begin(), v_.end(), a, [](uintptr_t x, const Region& r) { return x < r.lo; });
        if (it == v_.begin()) return false;
        --it;
        if (a >= it->hi) return false;
        out = *it;
        return true;
    }
    // Tag a memory span with a 2-queue affinity hint (e.g. MoE branch scratch / pool_ws / routed_out -> RoutedMoE).
    // Independent of v_ so existing region resolution and splitting remain 100% unchanged.
    void tag_affinity(const void* p, size_t n, QueueAffinity q) {
        if (!p || !n) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + n;
        std::erase_if(affinities_, [&](const AffinitySpan& s) { return s.r.lo == lo && s.r.hi == hi; });
        affinities_.push_back(AffinitySpan{Region{lo, hi}, q});
    }
    void drop_affinity(const void* p, size_t n) {
        if (!p || !n) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p), hi = lo + n;
        std::erase_if(affinities_, [&](const AffinitySpan& s) { return s.r.lo >= lo && s.r.hi <= hi; });
    }
    void clear_affinities() {
        std::lock_guard<std::mutex> lk(mu_);
        affinities_.clear();
    }
    std::vector<Region> affinity_regions(QueueAffinity q) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Region> out;
        for (const auto& s : affinities_) {
            if (s.q == q) out.push_back(s.r);
        }
        return out;
    }
    static RegionTable& arena() { static RegionTable t; return t; }
private:
    struct AffinitySpan { Region r; QueueAffinity q; };
    mutable std::mutex mu_;
    std::vector<Region> v_;
    std::vector<AffinitySpan> affinities_;
};

// Byte offsets inside Exl3MultiKernelArgs / BatchGdpDeltaOut / Exl3GroupPlanView / Fp8MultiM1Args. static_asserts sit next to the
// structs.
inline constexpr size_t kExl3MultiReads = 12, kExl3MultiWritesOff = 96, kExl3MultiWrites = 8;
inline constexpr size_t kExl3MultiCountOff = 248, kExl3MultiKOff = 252, kExl3MultiTotalNOff = 256;
inline constexpr size_t kExl3MultiGdnOff = 264, kExl3MultiGdnReads = 2, kExl3MultiGdnWrites = 3;
// Wave-83 Track 5: 10 disjoint 4 MiB MTP scratch slices carved inside d_scratch_bf16_ (>= 64 MiB, 0 B extra VRAM).
inline constexpr size_t kMtpScratchSlotBytes = 4ULL << 20;
inline constexpr size_t kMtpScratchSlots = 10;
// Wave-106: bytes a pass of up to 8 rows may use at the start of d_scratch_bf16_: the MTP scratch slices
// above, or the <= 32 MiB pageable KV stage; every mixer / LM-head scratch is smaller. The MoE-branch
// scratch (init_moe_branch_scratch) is carved behind them, so the smallest d_scratch_bf16_ that keeps
// NEFON_GRAPH_LEVEL_ORDER alive is this start region + 16 MiB expert pool + 16 MiB routed projections
// + 4 KiB alignment (72 MiB). The old 96 MiB floor silently dropped level order at PREFILL_CHUNK=1024
// (scratch_bf16 92.5 MiB), costing 162 tok/s.
inline constexpr size_t kSmallPassScratchStartBytes = kMtpScratchSlots * kMtpScratchSlotBytes;
inline constexpr size_t kMoeBranchPartBytes = 16ULL << 20;
inline constexpr size_t kMoeBranchScratchMinCapBytes =
    kSmallPassScratchStartBytes + 2 * kMoeBranchPartBytes + 4096;
// Audited draft_mtp kernel basenames (all verified opaque=0 against megaslot-serve __device_stub__ symbols).
inline constexpr std::string_view kMtpKnownKernels[] = {
    "nemochonk_embed_lookup_rows_kernel", "nemochonk_inc_i32_pred_kernel",
    "w80_v4_cd_dab_fused_kernel", "w80_v4_cd_dab_s1_kernel", "w80_v4_cd_dab_s2_kernel",
    "dh_stage1_kernel", "dh_stage2_kernel",
    "rmsnorm_concat_pair_f32_kernel", "dual_rmsnorm_f32_kernel", "rmsnorm_f32_f4_kernel",
    "nemochonk_mtp_diagsplit_add_kernel",
    "add_rmsnorm_f32_kernel", "add2_rmsnorm_f32_kernel", "layernorm_f32_kernel",
    "exl3_splitk_f32_lds_kernel", "exl3_multi_splitk_f32_lds_kernel",
    "exl3_rmsnorm_splitk_f32_lds_kernel", "exl3_splitk_m1_mtp_tail_kernel",
    "exl3_splitk_m1_mtp_pairnorm_tail_kernel",
    "exl3_splitk_f32_lds_m16_tail_kernel",
    "wht128_in_multi_f32_kernel", "wht128_reduce_out_svh_kernel", "exl3_transposed_mma_fast_kernel",
    "nemochonk_router_topk_w32_e512_fast_kernel", "nemochonk_router_topk_w32_e512_kernel",
    "nemochonk_psr_rerank_kernel", "nemochonk_set_mtp_dig_pos_kernel", "nemochonk_remap_mtp_dig_topk_kernel",
    "dsa_kv_quant_store_k4v2_eden_d256_kernel", "dsa_idx_q_prepare_kernel",
    "dsa_idx_k_quant_store_i4_d128_kernel", "dsa_idx_stream_decode_i4_fast_kernel",
    "dsa_idx_m1_dig16k_fused_kernel",
    "dsa_idx_stream_decode_merge_par_stage1_kernel", "dsa_idx_stream_decode_merge_par_stage2_kernel",
    "dsa_idx_stream_decode_merge_fast_kernel", "dsa_idx_dense_counts_kernel",
    "deltakv_2q_init_kernel", "deltakv_2q_bump_slot_gen_kernel",
    "dsa_kv_stash_gather_deltakv_2q_kernel",
    "dsa_sparse_mqa_k4v2_eden_d256_kvreuse_kernel", "dsa_mqa_split_reduce_d256_kernel",
    "dsa_sparse_mqa_k4v2_eden_d256_m1_fused_kernel",
    "dsa_sparse_mqa_k4v2_eden_d256_lastcta_fused_kernel",
    "w136c_bf16_pair_fullocc_kernel",
    "w143c_bf16_pair_fullocc_early_stop_kernel",
    "dsa_str_reduce_top8_w32_kernel", "nemochonk_exl3_moe_w1_fused_m1_2n_kernel",
    "nemochonk_exl3_moe_w2_splitk_2n_kernel", "nemochonk_exl3_moe_w1w2_fused_m1_kernel",
    "draft_head_16k_stage1_kernel",
    "draft_head_16k_stage2_kernel", "draft_head_16k_dice_stage2_kernel",
    "draft_head_16k_m1_fused_stage12_kernel", "nemochonk_turbo_v3_gate_kernel",
};
inline std::string_view kernel_basename(std::string_view demangled_name) noexcept;
inline bool is_known_mtp_kernel(std::string_view dem) noexcept {
    // Wave-141-B: match Wave-138-A MTP occupancy kernels only with their namespace qualifier so
    // generic basenames (input_kernel / add_norm_kernel) never falsely match unrelated kernels.
    if (dem.find("w138a::input_kernel(") != std::string_view::npos ||
        dem.find("w138a::add_norm_kernel(") != std::string_view::npos) {
        return true;
    }
    const std::string_view base = kernel_basename(dem);
    for (std::string_view k : kMtpKnownKernels) {
        if (base == k) return true;
    }
    return false;
}
inline bool parse_template_arg_token(std::string_view dem, std::string_view kernel_tok,
                                      size_t arg_idx, std::string_view& out) noexcept {
    const size_t at = dem.find(kernel_tok);
    if (at == std::string_view::npos) return false;
    size_t b = at + kernel_tok.size();
    int angle = 0;
    size_t cur = 0;
    for (size_t i = b; i < dem.size(); ++i) {
        const char ch = dem[i];
        if (ch == '<' || ch == '(') { ++angle; continue; }
        if (angle > 0 && (ch == '>' || ch == ')')) { --angle; continue; }
        if ((ch == ',' || ch == '>') && angle == 0) {
            if (cur == arg_idx) {
                std::string_view tok = dem.substr(b, i - b);
                while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
                while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
                out = tok;
                return !tok.empty();
            }
            if (ch == '>') return false;
            ++cur;
            b = i + 1;
        }
    }
    return false;
}
inline bool parse_template_bool_arg(std::string_view dem, std::string_view kernel_tok,
                                    size_t arg_idx, bool& out) noexcept {
    std::string_view tok;
    if (!parse_template_arg_token(dem, kernel_tok, arg_idx, tok)) return false;
    if (tok == "true") { out = true; return true; }
    if (tok == "false") { out = false; return true; }
    return false;
}

// Wave-106 Track 9: opt-in trunk decode (M<=8) scratch narrowing & disjoint sub-slice coloring
// (NEFON_GRAPH_TRUNK_SCRATCH_NARROW=0 default). Every slice lives strictly inside the first 36 MiB
// of d_scratch_bf16_ (<= kMtpScratchSlots * kMtpScratchSlotBytes = 40 MiB), strictly below
// init_moe_branch_scratch()'s [end - 32 MiB, end) pool_ws + d_moe_branch_scratch_ partition.
inline constexpr size_t kTrunkScratchMaxNarrowBytes = 16ULL << 20;
enum class TrunkScratchSlot : uint8_t {
    Primary  = 0, // [ 0,  8 MiB): gdp_4out (<=4.73 MiB@M=8), dsa_wq (<=3 MiB), shexp/dense/lm_head
    DsaKv    = 1, // [ 8, 12 MiB): dsa_wk+wv fused / dsa_wk / gdp_wk (<=0.5 MiB@M=8)
    DsaV     = 2, // [12, 16 MiB): dsa_wv / gdp_wv
    AuxGate  = 3, // [16, 20 MiB): gdp_wo_gate / idx_wq_b
    IdxWk    = 4, // [20, 24 MiB): idx_wk
    IdxWProj = 5, // [24, 28 MiB): idx_weights_proj
    GdpDecay = 6, // [28, 32 MiB): gdp_w_decay
    GdpBeta  = 7, // [32, 36 MiB): gdp_w_beta
};
inline constexpr size_t trunk_scratch_slot_offset(TrunkScratchSlot s) noexcept {
    switch (s) {
        case TrunkScratchSlot::Primary:  return 0ULL;
        case TrunkScratchSlot::DsaKv:    return 8ULL  << 20;
        case TrunkScratchSlot::DsaV:     return 12ULL << 20;
        case TrunkScratchSlot::AuxGate:  return 16ULL << 20;
        case TrunkScratchSlot::IdxWk:    return 20ULL << 20;
        case TrunkScratchSlot::IdxWProj: return 24ULL << 20;
        case TrunkScratchSlot::GdpDecay: return 28ULL << 20;
        case TrunkScratchSlot::GdpBeta:  return 32ULL << 20;
    }
    return 0ULL;
}
inline constexpr size_t trunk_scratch_slot_bytes(TrunkScratchSlot s) noexcept {
    return (s == TrunkScratchSlot::Primary) ? (8ULL << 20) : (4ULL << 20);
}
inline constexpr size_t kTrunkScratchTotalBytes = 36ULL << 20;
static_assert(kTrunkScratchTotalBytes <= kMtpScratchSlots * kMtpScratchSlotBytes);
static_assert(trunk_scratch_slot_offset(TrunkScratchSlot::DsaKv) ==
              trunk_scratch_slot_offset(TrunkScratchSlot::Primary) + trunk_scratch_slot_bytes(TrunkScratchSlot::Primary));
static_assert(trunk_scratch_slot_offset(TrunkScratchSlot::GdpBeta) + trunk_scratch_slot_bytes(TrunkScratchSlot::GdpBeta) ==
              kTrunkScratchTotalBytes);
// Bounds-checked proof that a small-pass (M<=8) routed_down / gate / routed_down+gate EXL3 call
// fits strictly inside d_moe_branch_scratch_ (16 MiB) across every ScratchBumpAllocator branch.
inline constexpr bool routed_multi_fits_moe_ws_for_cap(int M, int K, int total_N, int max_m) noexcept {
    if (M < 1 || M > max_m || K < 1 || K > 8192 || total_N < 1 || total_N > 4096) return false;
    const size_t k_blocks = static_cast<size_t>((K + 127) / 128);
    const size_t n_blocks = static_cast<size_t>((total_N + 127) / 128);
    const size_t x_rot = ((2ULL * static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t)) + 255ULL) & ~255ULL;
    const size_t max_kg = std::min<size_t>(32ULL, std::max<size_t>(k_blocks, 16ULL));
    const size_t part_cap = std::min<size_t>(
        16ULL << 20, max_kg * static_cast<size_t>(M) * static_cast<size_t>(total_N) * sizeof(float));
    const size_t xsum = n_blocks * max_kg * static_cast<size_t>(M) * sizeof(float);
    return (x_rot + 256ULL + part_cap + xsum) <= (16ULL << 20);
}
inline constexpr bool routed_multi_fits_moe_ws(int M, int K, int total_N) noexcept {
    return routed_multi_fits_moe_ws_for_cap(M, K, total_N, 8);
}
// Wave-111 Track A: B=4 M<=16 routed_down+gate fits cleanly inside 16 MiB d_moe_branch_scratch_
// (at M=12..16, K=3072, total_N=1280: <= 2.08 MiB << 16 MiB).
inline constexpr bool routed_multi_fits_moe_ws_b4(int M, int K, int total_N) noexcept {
    return routed_multi_fits_moe_ws_for_cap(M, K, total_N, 16);
}
inline constexpr size_t kGdpDeltaWrites = 4, kGdpDeltaReads = 1;
inline constexpr size_t kGroupPlanReads = 7; // Exl3GroupPlanView: nothing but const pointers
inline constexpr size_t kFp8MultiProj = 48, kFp8MultiReads = 3, kFp8MultiMax = 8; // {weights, scales, x, y, 4 ints} per projection, then their number
// Byte offsets inside W363Fp8Proj / W363Fp8Args (static_asserts sit next to the structs in nemochonk_kernels.cu).
inline constexpr size_t kW363Fp8MultiMax = 8;
inline constexpr size_t kW363Fp8ProjBytes = 48;
inline constexpr size_t kW363Fp8ProjYOff = 24;
inline constexpr size_t kW363Fp8CountOff = kW363Fp8MultiMax * kW363Fp8ProjBytes; // 384
inline constexpr size_t kW363Fp8ArgsBytes = kW363Fp8CountOff + 8;                  // 392
// Byte offsets inside hf::nemochonk::lastkv::MergeArgs (4 const float* reads + 2 float* writes = 48 B).
inline constexpr size_t kLastKvMergeReads = 4, kLastKvMergeWritesOff = 32, kLastKvMergeWrites = 2;

// Resolve = bool(const void* ptr, Region& out). Returns false if some buffer cannot be placed.
template <typename Resolve>
bool collect_accesses(const Signature& s, void* const* args, Resolve&& resolve, std::vector<Access>& out,
                      bool allow_w363 = true, std::string_view demangled = {}, bool allow_mtp_known = false,
                      bool allow_trunk_narrow = false, int max_narrow_m = 8) {
    out.clear();
    if (s.opaque) return false;
    auto add = [&](const void* p, bool w) {
        if (!p) return true;
        Region r;
        if (!resolve(p, r)) return false;
        out.push_back({r, w, false, reinterpret_cast<uintptr_t>(p)});
        return true;
    };
    auto add_n = [&](const void* base, size_t off, size_t n, bool w) {
        for (size_t i = 0; i < n; ++i) {
            const void* p;
            std::memcpy(&p, static_cast<const char*>(base) + off + i * sizeof(void*), sizeof(p));
            if (!add(p, w)) return false;
        }
        return true;
    };
    std::vector<int> arg_acc_idx(s.args.size(), -1);
    for (size_t i = 0; i < s.args.size(); ++i) {
        bool ok = true;
        switch (s.args[i]) {
            case Arg::Value: break;
            case Arg::Read:
                arg_acc_idx[i] = static_cast<int>(out.size());
                ok = add(*static_cast<void* const*>(args[i]), false);
                if (ok && static_cast<size_t>(arg_acc_idx[i]) == out.size()) arg_acc_idx[i] = -1;
                break;
            case Arg::Write:
                arg_acc_idx[i] = static_cast<int>(out.size());
                ok = add(*static_cast<void* const*>(args[i]), true);
                if (ok && static_cast<size_t>(arg_acc_idx[i]) == out.size()) arg_acc_idx[i] = -1;
                break;
            case Arg::Exl3Multi:
                ok = add_n(args[i], 0, kExl3MultiReads, false) &&
                     add_n(args[i], kExl3MultiWritesOff, kExl3MultiWrites, true) &&
                     add_n(args[i], kExl3MultiGdnOff, kExl3MultiGdnReads, false) &&
                     add_n(args[i], kExl3MultiGdnOff + 8 * kExl3MultiGdnReads, kExl3MultiGdnWrites, true);
                break;
            case Arg::GdpDelta:
                ok = add_n(args[i], 0, kGdpDeltaWrites, true) && add_n(args[i], 8 * kGdpDeltaWrites, kGdpDeltaReads, false);
                break;
            case Arg::GroupPlan: ok = add_n(args[i], 0, kGroupPlanReads, false); break;
            case Arg::Fp8Multi: {
                int n;
                std::memcpy(&n, static_cast<const char*>(args[i]) + kFp8MultiProj * kFp8MultiMax, sizeof(n));
                ok = n >= 0 && n <= static_cast<int>(kFp8MultiMax);
                for (int k = 0; ok && k < n; ++k)
                    ok = add_n(args[i], kFp8MultiProj * static_cast<size_t>(k), kFp8MultiReads, false) &&
                         add_n(args[i], kFp8MultiProj * static_cast<size_t>(k) + 8 * kFp8MultiReads, 1, true);
                break;
            }
            case Arg::Tail: {
                const void* used;
                std::memcpy(&used, args[i], sizeof(used));
                ok = used == nullptr; // a kernel that already carries a tail is not analysed again
                break;
            }
            case Arg::Fp24Planes:
                // Conservative: both split planes ({hi, lo}) treated as write accesses so no reader/writer reorders across them.
                ok = add_n(args[i], 0, 2, true);
                break;
            case Arg::W363Fp8: {
                if (!allow_w363 || !args[i]) { ok = false; break; }
                int count = 0;
                std::memcpy(&count, static_cast<const char*>(args[i]) + kW363Fp8CountOff, sizeof(int));
                if (count < 0 || count > static_cast<int>(kW363Fp8MultiMax)) { ok = false; break; }
                for (int j = 0; j < count && ok; ++j) {
                    const size_t base = static_cast<size_t>(j) * kW363Fp8ProjBytes;
                    ok = add_n(args[i], base + 0, 3, false) &&            // W, ue8m0, x (Read)
                         add_n(args[i], base + kW363Fp8ProjYOff, 1, true); // y (Write)
                }
                break;
            }
            case Arg::MtpTail: {
                if (!allow_mtp_known || !args[i]) { ok = false; break; }
                int32_t mode = 0;
                std::memcpy(&mode, static_cast<const char*>(args[i]) + mtp_tail_meta::kModeOff, sizeof(int32_t));
                if (mode == static_cast<int32_t>(MtpNormTailMode::None)) break;
                if (mode == static_cast<int32_t>(MtpNormTailMode::DualNorm)) {
                    ok = add_n(args[i], mtp_tail_meta::kResOrXOff, 1, false) &&
                         add_n(args[i], mtp_tail_meta::kNormW1Off, 2, false) &&
                         add_n(args[i], mtp_tail_meta::kOut1Off, 2, true);
                } else if (mode == static_cast<int32_t>(MtpNormTailMode::AddNorm)) {
                    ok = add_n(args[i], mtp_tail_meta::kResOrXOff, 1, true) &&
                         add_n(args[i], mtp_tail_meta::kAddendOff, 1, false) &&
                         add_n(args[i], mtp_tail_meta::kNormW1Off, 1, false) &&
                         add_n(args[i], mtp_tail_meta::kOut1Off, 1, true);
                } else if (mode == static_cast<int32_t>(MtpNormTailMode::Add2Norm)) {
                    ok = add_n(args[i], mtp_tail_meta::kResOrXOff, 1, true) &&
                         add_n(args[i], mtp_tail_meta::kAddendOff, 2, false) &&
                         add_n(args[i], mtp_tail_meta::kNormW1Off, 1, false) &&
                         add_n(args[i], mtp_tail_meta::kOut1Off, 1, true);
                } else {
                    ok = false;
                }
                break;
            }
            case Arg::LastKvMerge:
                ok = args[i] != nullptr &&
                     add_n(args[i], 0, kLastKvMergeReads, false) &&
                     add_n(args[i], kLastKvMergeWritesOff, kLastKvMergeWrites, true);
                break;
            case Arg::Opaque: ok = false; break;
        }
        if (!ok) return false;
    }
    // Wave-83 Track 5 + Wave-106 Track 9: exact byte-span narrowing for disjoint 4 MiB MTP scratch slices
    // and (opt-in NEFON_GRAPH_TRUNK_SCRATCH_NARROW=1) trunk decode scratch slices inside d_scratch_bf16_.
    // Never narrows outside the enclosing RegionTable/HIP allocation; any unexpected layout keeps full region.
    if ((allow_mtp_known || allow_trunk_narrow) && !demangled.empty()) {
        const size_t max_narrow_bytes = allow_trunk_narrow ? kTrunkScratchMaxNarrowBytes : kMtpScratchSlotBytes;
        auto narrow_arg = [&](size_t arg_i, size_t bytes) {
            if (bytes == 0 || bytes > max_narrow_bytes || arg_i >= arg_acc_idx.size()) return;
            const int ai = arg_acc_idx[arg_i];
            if (ai < 0) return;
            Access& a = out[static_cast<size_t>(ai)];
            if (a.at >= a.r.lo && a.at < a.r.hi && bytes <= (a.r.hi - a.at)) {
                a.r = Region{a.at, a.at + bytes};
            }
        };
        auto read_i = [&](size_t arg_i) -> int {
            int v = 0;
            std::memcpy(&v, args[arg_i], sizeof(int));
            return v;
        };
        auto parse_bool_or_default = [&](std::string_view tok, size_t idx, bool& val) -> bool {
            std::string_view raw;
            if (!parse_template_arg_token(demangled, tok, idx, raw)) { val = false; return true; }
            if (raw == "true") { val = true; return true; }
            if (raw == "false") { val = false; return true; }
            return false;
        };
        const int eff_max_m = (max_narrow_m >= 1 && max_narrow_m <= 16) ? max_narrow_m : 8;
        if (demangled.find("exl3_splitk_f32_lds_kernel<") != std::string_view::npos && s.args.size() >= 16) {
            bool opt1 = false, ffn_rot = false, prerot = false;
            const bool ok_opt1 = parse_bool_or_default("exl3_splitk_f32_lds_kernel<", 11, opt1);
            const bool have_ffn = parse_template_bool_arg(demangled, "exl3_splitk_f32_lds_kernel<", 6, ffn_rot);
            const bool have_pre = parse_template_bool_arg(demangled, "exl3_splitk_f32_lds_kernel<", 7, prerot);
            const int M = read_i(10), K = read_i(11), N = read_i(12), kg = read_i(13);
            const bool opt1_ok = ok_opt1 && (!opt1 || allow_trunk_narrow);
            if (opt1_ok && M >= 1 && M <= eff_max_m && K > 0 && K <= 65536 && N > 0 && N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(5, size_t(kg) * size_t(M) * size_t(N) * sizeof(float));
                if (have_ffn && ffn_rot) narrow_arg(7, size_t(M) * size_t(N) * sizeof(uint16_t));
                if (have_pre && prerot) narrow_arg(1, size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (demangled.find("exl3_rmsnorm_splitk_f32_lds_kernel<") != std::string_view::npos && s.args.size() == 14) {
            const int M = read_i(8), K = read_i(9), N = read_i(10), kg = read_i(11);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536 && N > 0 && N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(6, size_t(kg) * size_t(M) * size_t(N) * sizeof(float));
            }
        } else if (demangled.find("exl3_multi_splitk_f32_lds_kernel<") != std::string_view::npos &&
                   s.args.size() == 7 && s.args[1] == Arg::Exl3Multi) {
            bool prerot = false, bf4b = false, opt1 = false;
            std::string_view nw_tok;
            const bool have_nw = parse_template_arg_token(demangled, "exl3_multi_splitk_f32_lds_kernel<", 0, nw_tok);
            const bool have_pre = parse_template_bool_arg(demangled, "exl3_multi_splitk_f32_lds_kernel<", 6, prerot);
            const bool ok_bf4b = parse_bool_or_default("exl3_multi_splitk_f32_lds_kernel<", 7, bf4b);
            const bool ok_opt1 = parse_bool_or_default("exl3_multi_splitk_f32_lds_kernel<", 8, opt1);
            int count = 0, K = 0, total_N = 0;
            std::memcpy(&count, static_cast<const char*>(args[1]) + kExl3MultiCountOff, sizeof(int));
            std::memcpy(&K, static_cast<const char*>(args[1]) + kExl3MultiKOff, sizeof(int));
            std::memcpy(&total_N, static_cast<const char*>(args[1]) + kExl3MultiTotalNOff, sizeof(int));
            const int M = read_i(3), kg = read_i(4);
            const bool bf_ok = ok_bf4b && (!bf4b || (allow_trunk_narrow && have_nw && nw_tok == "8" && (total_N & 127) == 0));
            const bool opt1_ok = ok_opt1 && (!opt1 || allow_trunk_narrow);
            if (bf_ok && opt1_ok && M >= 1 && M <= eff_max_m && count >= 1 && count <= 4 &&
                K > 0 && K <= 65536 && total_N > 0 && total_N <= 65536 && kg >= 1 && kg <= 64) {
                const size_t xsum_floats = bf4b ? (size_t(total_N >> 7) * size_t(kg) * size_t(M)) : 0ULL;
                narrow_arg(2, (size_t(kg) * size_t(M) * size_t(total_N) + xsum_floats) * sizeof(float));
                if (have_pre && prerot) narrow_arg(0, size_t(count) * size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (demangled.find("wht128_in_multi_f32_kernel(") != std::string_view::npos &&
                   s.args.size() == 5 && s.args[1] == Arg::Exl3Multi) {
            int count = 0, K = 0;
            std::memcpy(&count, static_cast<const char*>(args[1]) + kExl3MultiCountOff, sizeof(int));
            std::memcpy(&K, static_cast<const char*>(args[1]) + kExl3MultiKOff, sizeof(int));
            const int M = read_i(3);
            if (M >= 1 && M <= eff_max_m && count >= 1 && count <= 4 && K > 0 && K <= 65536) {
                narrow_arg(2, size_t(count) * size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("wht128_in_multi_f32_shared_x_kernel(") != std::string_view::npos &&
                   s.args.size() == 5 && s.args[1] == Arg::Exl3Multi) {
            int count = 0, K = 0;
            std::memcpy(&count, static_cast<const char*>(args[1]) + kExl3MultiCountOff, sizeof(int));
            std::memcpy(&K, static_cast<const char*>(args[1]) + kExl3MultiKOff, sizeof(int));
            const int M = read_i(3);
            if (M >= 1 && M <= eff_max_m && count >= 1 && count <= 4 && K > 0 && K <= 65536) {
                narrow_arg(2, size_t(count) * size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("exl3_transposed_mma_fast_kernel<") != std::string_view::npos &&
                   s.args.size() == 10) {
            bool split_k_partial = false;
            const bool have_sk = parse_template_bool_arg(demangled, "exl3_transposed_mma_fast_kernel<", 2, split_k_partial);
            const int M = read_i(5), K = read_i(6), N = read_i(7), kg = read_i(8);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536 && N > 0 && N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(0, size_t(M) * size_t(K) * sizeof(uint16_t));
                if (have_sk && split_k_partial) narrow_arg(3, size_t(kg) * size_t(M) * size_t(N) * sizeof(float));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("wht128_reduce_out_svh_kernel<") != std::string_view::npos &&
                   s.args.size() == 8) {
            const int M = read_i(4), N = read_i(5), kg = read_i(6);
            if (M >= 1 && M <= eff_max_m && N > 0 && N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(0, size_t(kg) * size_t(M) * size_t(N) * sizeof(float));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("wht128_reduce_multi_svh_kernel(") != std::string_view::npos &&
                   s.args.size() == 5 && s.args[1] == Arg::Exl3Multi) {
            int total_N = 0;
            std::memcpy(&total_N, static_cast<const char*>(args[1]) + kExl3MultiTotalNOff, sizeof(int));
            const int M = read_i(2), kg = read_i(3);
            if (M >= 1 && M <= eff_max_m && total_N > 0 && total_N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(0, size_t(kg) * size_t(M) * size_t(total_N) * sizeof(float));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("wht128_in_single_f32_kernel(") != std::string_view::npos &&
                   s.args.size() == 6) {
            const int M = read_i(3), K = read_i(4);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536) {
                narrow_arg(2, size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("exl3_rmsnorm_prerot_f32_kernel(") != std::string_view::npos &&
                   s.args.size() == 8) {
            const int M = read_i(5), K = read_i(6);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536) {
                narrow_arg(4, size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("nemochonk_wht128_in_f32_to_f16_kernel(") != std::string_view::npos &&
                   s.args.size() == 5 && s.args[2] == Arg::Write && s.args[3] == Arg::Value && s.args[4] == Arg::Value) {
            const int M = read_i(3), K = read_i(4);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536 && (K & 127) == 0) {
                narrow_arg(2, size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("nemochonk_clamped_relu2_wht128_in_f32_to_f16_kernel(") != std::string_view::npos &&
                   s.args.size() == 6 && s.args[2] == Arg::Write && s.args[3] == Arg::Value && s.args[4] == Arg::Value) {
            const int M = read_i(3), K = read_i(4);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536 && (K & 127) == 0) {
                narrow_arg(2, size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_trunk_narrow &&
                   demangled.find("nemochonk_clamped_relu2_wht128_in_f16_inplace_kernel(") != std::string_view::npos &&
                   s.args.size() == 5 && s.args[0] == Arg::Write && s.args[2] == Arg::Value && s.args[3] == Arg::Value) {
            const int M = read_i(2), K = read_i(3);
            if (M >= 1 && M <= eff_max_m && K > 0 && K <= 65536 && (K & 127) == 0) {
                narrow_arg(0, size_t(M) * size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_mtp_known &&
                   demangled.find("exl3_splitk_m1_mtp_tail_kernel<") != std::string_view::npos &&
                   s.args.size() == 13 && s.args[10] == Arg::MtpTail) {
            bool prerot = false;
            const bool have_pre = parse_template_bool_arg(demangled, "exl3_splitk_m1_mtp_tail_kernel<", 1, prerot);
            const int K = read_i(7), N = read_i(8), kg = read_i(9);
            if (K > 0 && K <= 65536 && N > 0 && N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(5, size_t(kg) * size_t(N) * sizeof(float));
                if (have_pre && prerot) narrow_arg(1, size_t(K) * sizeof(uint16_t));
            }
        } else if (allow_mtp_known &&
                   demangled.find("exl3_splitk_m1_mtp_pairnorm_tail_kernel<") != std::string_view::npos &&
                   s.args.size() == 16 && s.args[13] == Arg::MtpTail) {
            const int H = read_i(9), N = read_i(10), kg = read_i(11);
            if (H > 0 && H <= 4096 && N > 0 && N <= 65536 && kg >= 1 && kg <= 64) {
                narrow_arg(7, size_t(kg) * size_t(N) * sizeof(float));
            }
        }
    }
    if (s.uses_globals) out.push_back({Region{1, 2}, true}); // pseudo region shared by all of them
    return true;
}

// ---------------------------------------------------------------- the group rule
class Group {
public:
    explicit Group(int max_size = 4) : max_(std::max(1, max_size)) {}
    // Returns true if the kernel may run without a barrier. `known` = collect_accesses() succeeded.
    bool admit(const std::vector<Access>& a, bool known) {
        if (known && size_ > 0 && size_ < max_ && !conflicts(a)) {
            acc_.insert(acc_.end(), a.begin(), a.end());
            ++size_;
            return true;
        }
        acc_ = a;
        size_ = known ? 1 : 0; // an unknown kernel runs alone: the next one needs a barrier as well
        bank_mask_ = 0u;
        return false;
    }
    int claim_bank(int preferred) noexcept { return assign_wave_bank(bank_mask_, preferred); }
    void close() { acc_.clear(); size_ = 0; bank_mask_ = 0u; }
    int size() const noexcept { return size_; }
private:
    bool conflicts(const std::vector<Access>& a) const noexcept {
        for (const Access& x : a)
            for (const Access& y : acc_)
                if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        return false;
    }
    std::vector<Access> acc_;
    int size_ = 0, max_;
    uint32_t bank_mask_ = 0u;
};

// ---------------------------------------------------------------- level order (NEFON_GRAPH_LEVEL_ORDER=1)
// The group rule keeps the launch order, so a kernel can only join its neighbours. But the MoE branch and the mixer branch
// of a block are independent as a whole, and in launch order one waits for the other. plan_levels() sorts a captured list
// into dependency levels: a level holds kernels that do not touch each other's buffers, and only its first kernel carries
// the barrier bit. Conflicting kernels never change their relative order.
struct PlanItem {
    std::vector<Access> acc;
    bool known = true;       // false: runs alone, and nothing moves across it (copies, opaque kernels)
    uint64_t threads = 0;    // small kernels start first inside a level, a large one would fill the queue ahead of them
    int soft = -1;           // the item behind the accesses marked soft. It may run beside this one, but not after it
                             // (graph_tail_fusion.hpp)
    int soft_lora = -1;      // the same for LoRA stage 1 (graph_lora_fusion.hpp)
    bool light = false;      // tiny kernel, does not count for the width of a level
};
struct LevelPlan {
    std::vector<int> order;       // indices into the captured list
    std::vector<uint8_t> barrier; // parallel to order: 1 = waits for everything before it
    int levels = 0;               // number of barriers, the one of the very first kernel included
};
inline LevelPlan plan_levels(const std::vector<PlanItem>& items, int max_width = 8) {
    struct Slot { Region r; int write = 0, read = 0, writer = -1; }; // last level that wrote / read the region, last writer
    const int n = static_cast<int>(items.size());
    std::vector<Slot> slots;
    std::vector<int> level(static_cast<size_t>(n), 0);
    int floor = 0, top = 0; // nothing may be placed at or below floor
    for (int i = 0; i < n; ++i) {
        const PlanItem& it = items[static_cast<size_t>(i)];
        int lv = floor + 1;
        if (!it.known) {
            lv = top + 1;
            floor = lv;
        } else {
            for (const Access& a : it.acc)
                for (const Slot& s : slots)
                    if (a.r.lo < s.r.hi && s.r.lo < a.r.hi) {
                        const int gap = (a.soft && s.writer >= 0 && (s.writer == it.soft || s.writer == it.soft_lora)) ? 0 : 1;
                        lv = std::max(lv, a.write ? 1 + std::max(s.write, s.read) : gap + s.write);
                    }
            for (const Access& a : it.acc) {
                Slot* own = nullptr;
                for (Slot& s : slots) if (s.r.lo == a.r.lo && s.r.hi == a.r.hi) { own = &s; break; }
                if (!own) { slots.push_back(Slot{a.r, 0, 0}); own = &slots.back(); }
                int& at = a.write ? own->write : own->read;
                at = std::max(at, lv);
                if (a.write) own->writer = i;
            }
        }
        level[static_cast<size_t>(i)] = lv;
        top = std::max(top, lv);
    }
    LevelPlan p;
    p.order.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p.order[static_cast<size_t>(i)] = i;
    std::stable_sort(p.order.begin(), p.order.end(), [&](int a, int b) {
        const size_t x = static_cast<size_t>(a), y = static_cast<size_t>(b);
        return level[x] != level[y] ? level[x] < level[y] : items[x].threads < items[y].threads;
    });
    p.barrier.assign(static_cast<size_t>(n), 0);
    int width = 0; // kernels since the last barrier, tiny ones not counted
    for (int k = 0; k < n; ++k) {
        const size_t i = static_cast<size_t>(p.order[static_cast<size_t>(k)]);
        const bool first = k == 0 || level[i] != level[static_cast<size_t>(p.order[static_cast<size_t>(k - 1)])];
        const bool wait = first || (!items[i].light && width >= std::max(1, max_width));
        if (wait) width = 0;
        p.barrier[static_cast<size_t>(k)] = wait;
        p.levels += wait;
        width += !items[i].light;
    }
    return p;
}

// ---------------------------------------------------------------- Frontier-1 AQL Export Bridge (opt-in)
// Mechanically classifies whether a captured kernel belongs to the Routed-MoE / LC-DMoE branch (Queue 1)
// vs the primary Mixer + Shared-Expert + Wide-Res + Dense trunk (Queue 0). This is strictly an affinity
// HINT: the 2-queue AQL compiler independently proves zero RAW/WAR/WAW hazards and disjoint counter banks.
// Extracts the unqualified kernel basename with trailing parameter list "(...)",
// trailing template argument list "<...>", return type, and namespace qualifiers stripped.
// Example: "void hf::nemochonk::w81_gdp_router::w81_router_topk_and_moe_plan_kernel<false, (ns::gdp_t)0>(float*)"
//       -> "w81_router_topk_and_moe_plan_kernel"
inline std::string_view kernel_basename(std::string_view demangled_name) noexcept {
    auto trim_right = [](std::string_view sv) noexcept {
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' || sv.back() == '\r')) {
            sv.remove_suffix(1);
        }
        return sv;
    };
    auto strip_trailing_token = [&](std::string_view sv, std::string_view tok) noexcept {
        if (sv.size() >= tok.size() && sv.substr(sv.size() - tok.size()) == tok) {
            const size_t cut = sv.size() - tok.size();
            if (cut == 0 || sv[cut - 1] == ' ' || sv[cut - 1] == ')') {
                return trim_right(sv.substr(0, cut));
            }
        }
        return sv;
    };
    std::string_view fn = trim_right(demangled_name);
    // Strip trailing linker/compiler suffixes such as "[clone .kd]", "noexcept", "const".
    if (!fn.empty() && fn.back() == ']') {
        int depth = 0;
        for (size_t i = fn.size(); i-- > 0;) {
            if (fn[i] == ']') ++depth;
            else if (fn[i] == '[' && --depth == 0) { fn = trim_right(fn.substr(0, i)); break; }
        }
    }
    fn = strip_trailing_token(fn, "noexcept");
    fn = strip_trailing_token(fn, "const");
    // Strip only a trailing parameter list "(...)" using balanced backward matching,
    // NOT find('(') — otherwise "(anonymous namespace)" truncates the kernel name.
    if (!fn.empty() && fn.back() == ')') {
        int depth = 0;
        for (size_t i = fn.size(); i-- > 0;) {
            if (fn[i] == ')') ++depth;
            else if (fn[i] == '(' && --depth == 0) { fn = trim_right(fn.substr(0, i)); break; }
        }
    }
    // Strip trailing template arguments "<...>" using balanced backward matching so
    // namespace tokens inside template arguments (e.g. "(ns::gdp_enum)0") cannot hijack rfind("::").
    if (!fn.empty() && fn.back() == '>') {
        int depth = 0;
        for (size_t i = fn.size(); i-- > 0;) {
            if (fn[i] == '>') ++depth;
            else if (fn[i] == '<' && --depth == 0) { fn = trim_right(fn.substr(0, i)); break; }
        }
    }
    // Pick the RIGHTMOST separator among "::" and whitespace so BOTH:
    //   - "void (anonymous namespace)::my_kernel" (rightmost is "::") AND
    //   - "ns::gdp_ret_t my_router_topk_kernel" / "std::enable_if<...>::type my_kernel" (rightmost is ' ')
    // strip return types and namespaces cleanly without leaking "::" from a namespaced return type.
    size_t start = 0;
    if (const size_t sep = fn.rfind("::"); sep != std::string_view::npos) {
        start = std::max(start, sep + 2);
    }
    if (const size_t sp = fn.rfind(' '); sp != std::string_view::npos) {
        start = std::max(start, sp + 1);
    }
    fn = fn.substr(start);
    while (!fn.empty() && (fn.front() == '*' || fn.front() == '&')) {
        fn.remove_prefix(1);
    }
    return fn;
}

inline QueueAffinity classify_queue_affinity(std::string_view demangled_name,
                                             const std::vector<Access>& acc,
                                             const std::vector<Region>& moe_regions) noexcept {
    // Wave-81 Astra W81-03b fix: classify strictly on kernel_basename() (namespace, return type,
    // template args, and params stripped) so "w81_gdp_router::w81_router_topk_and_moe_plan_kernel"
    // matches on "w81_router_topk_and_moe_plan_kernel" (RoutedMoE / Queue 1) instead of "gdp_"
    // inside its enclosing namespace.
    // Verified buffer dependencies in nemochonk_engine.cu:30935 & nemochonk_moe_pool.cu:13257-13290:
    //   - Reads:  d_router_logits_ (written earlier by bw.gate on Q0), biases, d_early_stop,
    //             optional d_moe_in_/d_exl3_expert_table_.
    //   - Writes: d_topk_ids_, d_topk_weights_, d_plan (and optional d_x_rot) inside d_small_ws_
    //             (pool_ws, explicitly tagged QueueAffinity::RoutedMoE at nemochonk_engine.cu:19354)
    //             or verify_overlap_ws_.
    //   - Never consumed by run_mixer() or any interceptor (gated off when router_moe_plan_fuse runs).
    // Therefore w81_router_topk_and_moe_plan_kernel MUST classify as QueueAffinity::RoutedMoE (Q1),
    // matching legacy nemochonk_router_topk_* kernels, while w81_gdp_decode_fused_h3_* stays Main (Q0).
    const std::string_view base = kernel_basename(demangled_name);
    // Wide-res updates and standalone shared-expert / mixer / mFlashKV-GPU kernels stay on Queue 0.
    // (Wave-81 P1-6: keep mflashkv_gpu_* and mflashkv_eu_* on Queue 0 even when their exact-union
    // staging buffer aliases d_scratch_bf16_ overlapping a RoutedMoE affinity span.)
    static constexpr std::string_view kMainForced[] = {
        "wide_res_", "gdp_", "dsa_", "mflashkv_gpu_", "mflashkv_eu_",
        "lm_head", "embed_lookup", "nefon_any_order_fence",
    };
    for (std::string_view tok : kMainForced) {
        if (base.find(tok) != std::string_view::npos) return QueueAffinity::Main;
    }
    // Any WRITE into a registered RoutedMoE workspace region tags the kernel for Queue 1.
    for (const Access& a : acc) {
        if (!a.write) continue;
        for (const Region& mr : moe_regions) {
            if (a.r.lo < mr.hi && mr.lo < a.r.hi) return QueueAffinity::RoutedMoE;
        }
    }
    // Fallback name match for unambiguous Routed-MoE / LC-DMoE kernels.
    static constexpr std::string_view kMoeTokens[] = {
        "router_topk", "moe_router", "group_experts", "moe_w1_", "moe_w2_",
        "exl3_moe_", "wss_moe_", "w100_", "w140b_", "w142d_", "w143b_", "lc_dmoe", "lc_kernel", "w80_v4_lc_",
        "v4_speed_f32_to_f16", "keep_and_mask",
        "routed_down", "routed_up",
    };
    for (std::string_view tok : kMoeTokens) {
        if (base.find(tok) != std::string_view::npos) return QueueAffinity::RoutedMoE;
    }
    return QueueAffinity::Main;
}

struct ExportedGraphNode {
    enum class Kind : uint8_t { Kernel = 0, Memcpy = 1, Memset = 2 };
    Kind kind = Kind::Kernel;
    const void* host_fn = nullptr;
    std::string mangled_name;
    std::string demangled_name;
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;    // workgroup counts (dim3 grid)
    uint32_t block_x = 1, block_y = 1, block_z = 1; // workgroup sizes (dim3 block)
    uint32_t dynamic_lds_bytes = 0;
    uint32_t original_index = 0;
    uint32_t level_order_index = 0;
    uint8_t level_barrier = 1;
    bool known_accesses = false;
    bool uses_globals = false;
    bool is_lora_stage1 = false;
    bool has_fused_tail = false;
    int bank_arg_index = -1;        // explicit parameter index of done_bank, or -1
    int assigned_bank = 0;          // counter bank chosen during single-queue capture
    int soft_partner_exec_idx = -1; // Patch-J dual-producer partner in level-sorted order (or -1)
    int soft_lora_exec_idx = -1;    // Patch-L stage1 partner in level-sorted order (or -1)
    QueueAffinity queue_hint = QueueAffinity::Main;
    std::vector<Access> accesses;

    // Populated if a KernargSnapshotFn callback was supplied to Scope (live inside sorted_copy).
    bool kernarg_packed = false;
    uint64_t kernel_object = 0;
    uint32_t kernarg_size = 0;
    uint32_t group_segment_size = 0;
    uint32_t private_segment_size = 0;
    uint32_t bank_arg_byte_offset = std::numeric_limits<uint32_t>::max();
    std::vector<uint8_t> packed_kernarg;
    std::string pack_error;
};

// Invoked inside graph_any_order::sorted_copy() while void** kernelParams and fused WideResTail /
// LoraTail structs are live on the stack. Returns true on successful COV5 kernarg packing.
using KernargSnapshotFn = std::function<bool(ExportedGraphNode& node, void* const* kernel_params)>;

struct ExportedGraphPlan {
    bool valid = false;
    bool sorted = false;
    bool has_non_kernel_commands = false;
    bool has_unknown_kernels = false;
    bool all_kernargs_packed = false;
    size_t fused_tails = 0;
    size_t fused_loras = 0;
    int level_barriers = 0;
    std::vector<ExportedGraphNode> nodes;                 // in level-sorted execution order [0..M-1]
    std::vector<std::pair<uint32_t, uint32_t>> dep_edges; // exact RAW/WAR/WAW/serial edges (exec indices)
    std::string fallback_reason;
};

// Computes exact dependency edges (u -> v in level-sorted execution order) from post-fusion PlanItems
// and their LevelPlan permutation. Respects soft atomic-tail pairs (no hard barrier between partners),
// while propagating post-tail consumer edges from BOTH dual-producer partners so a 2-queue scheduler
// always joins both Queue 0 and Queue 1 before any post-tail consumer runs.
inline void build_exported_dependency_edges(const std::vector<PlanItem>& items,
                                            const LevelPlan& plan,
                                            std::vector<std::pair<uint32_t, uint32_t>>* out_edges) {
    if (!out_edges) return;
    out_edges->clear();
    const size_t n = items.size();
    if (n == 0 || plan.order.size() != n) return;

    std::vector<uint32_t> item_to_exec(n, 0u);
    for (size_t exec_idx = 0; exec_idx < n; ++exec_idx) {
        const int item_idx = plan.order[exec_idx];
        if (item_idx < 0 || static_cast<size_t>(item_idx) >= n) return;
        item_to_exec[static_cast<size_t>(item_idx)] = static_cast<uint32_t>(exec_idx);
    }

    std::unordered_set<uint64_t> seen;
    seen.reserve(n * 4u + 1u);
    const auto add_edge = [&](size_t u_item, size_t v_item) {
        const uint32_t ue = item_to_exec[u_item];
        const uint32_t ve = item_to_exec[v_item];
        if (ue >= ve) return;
        const uint64_t key = (static_cast<uint64_t>(ue) << 32) | static_cast<uint64_t>(ve);
        if (seen.insert(key).second) out_edges->emplace_back(ue, ve);
    };

    int last_serial = -1;
    for (size_t v = 0; v < n; ++v) {
        const PlanItem& iv = items[v];
        if (!iv.known) {
            const size_t start = (last_serial >= 0) ? static_cast<size_t>(last_serial) : 0u;
            for (size_t u = start; u < v; ++u) add_edge(u, v);
            last_serial = static_cast<int>(v);
            continue;
        }
        if (last_serial >= 0) add_edge(static_cast<size_t>(last_serial), v);
        const size_t start = (last_serial >= 0) ? static_cast<size_t>(last_serial + 1) : 0u;
        for (size_t u = start; u < v; ++u) {
            const PlanItem& iu = items[u];
            if (!iu.known) continue;
            bool hard_conflict = false;
            for (const Access& b : iv.acc) {
                for (const Access& a : iu.acc) {
                    if (!(a.write || b.write)) continue;
                    if (!(a.r.lo < b.r.hi && b.r.lo < a.r.hi)) continue;
                    // Soft read between atomic-tail partners (Patch J / Patch L): coordinated in hardware.
                    if (b.soft && !b.write && a.write &&
                        (static_cast<int>(u) == iv.soft || static_cast<int>(u) == iv.soft_lora)) {
                        continue;
                    }
                    hard_conflict = true;
                    break;
                }
                if (hard_conflict) break;
            }
            if (hard_conflict) {
                add_edge(u, v);
                // If u carries a Patch-J or Patch-L atomic tail with partner p, either u or p may be the
                // last arriving CTA that executes the tail writes, so v MUST wait for BOTH u and p!
                if (iu.soft >= 0 && static_cast<size_t>(iu.soft) < n) {
                    add_edge(static_cast<size_t>(iu.soft), v);
                }
                if (iu.soft_lora >= 0 && static_cast<size_t>(iu.soft_lora) < n) {
                    add_edge(static_cast<size_t>(iu.soft_lora), v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- engine side
// Put one right after cudaStreamBeginCapture() of a decode graph. No-op unless NEFON_GRAPH_ANY_ORDER=1 or
// NEFON_GRAPH_LEVEL_ORDER=1, and the wrappers are linked in.
class Scope {
public:
    explicit Scope(void* stream);
    // Opt-in overload for Frontier-1 AQL replay: exports the fused, level-sorted command DAG and optionally
    // snapshots COV5-packed kernargs during capture without changing the existing hipGraph path.
    Scope(void* stream, ExportedGraphPlan* export_out, KernargSnapshotFn snapshot_fn = {});
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
private:
    void* stream_ = nullptr;
};

// Wave-92 T3: RAII thread-local tag marking launches inside a capture scope (e.g. QueueAffinity::MtpTail)
// without kernel-name false positives on trunk ops. Zero-cost when QueueAffinity::Main.
class ScopedQueueTag {
public:
    explicit ScopedQueueTag(QueueAffinity tag) noexcept;
    ~ScopedQueueTag() noexcept;
    ScopedQueueTag(const ScopedQueueTag&) = delete;
    ScopedQueueTag& operator=(const ScopedQueueTag&) = delete;
private:
    uint8_t prev_ = 0u;
    bool active_ = false;
};

struct Stats { uint64_t kernels = 0, elided = 0, fences = 0, unknown = 0, reordered_graphs = 0, kept_graphs = 0, fused_tails = 0, fused_loras = 0; };
Stats stats() noexcept;
bool level_order_enabled() noexcept; // NEFON_GRAPH_LEVEL_ORDER=1 and the wrappers are linked in
bool lora_tail_enabled() noexcept;   // NEFON_GRAPH_LORA_TAIL=1 on top of NEFON_GRAPH_TAIL_FUSION=1
bool trunk_scratch_narrow_enabled() noexcept; // NEFON_GRAPH_TRUNK_SCRATCH_NARROW=1 (Wave-106 Track 9)

// Loads this TU's code object into the HSA executable table before a HsaCodeObjectCatalog scan runs, so the
// synthesized nefon_lora_stage1_kernel variants are indexed even on the very first LoRA-Tail capture. No-op
// without HIP.
#if defined(NEFON_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
void preload_synthesized_kernels() noexcept;
#else
inline void preload_synthesized_kernels() noexcept {}
#endif
} // namespace hf::any_order
