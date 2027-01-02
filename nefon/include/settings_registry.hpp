#pragma once

// Central registry for the fork's `NEFON_*` runtime environment flags.
//
// Waves 1-3 grew this fork to ~110 opt-in `NEFON_*` switches that are read with plain
// `std::getenv()` at very different places. That made three classes of mistakes easy:
//   1. a typo (`NEFON_MTP_NANOSPEC_CAPP`) silently keeping the feature off,
//   2. an out-of-range value (`NEFON_MTP_NANOSPEC_CAP=99999`) silently clamped or ignored,
//   3. two switches that fight each other (`NEFON_DRAFT_HEAD_Q4` + `NEFON_LM_HEAD_SCREEN`)
//      silently paying for both code paths.
// This header centralises the metadata (type, default, range, enum, mutually-exclusive
// pairs) and provides validate / banner / JSON-export helpers. It is host-only C++ with no
// GPU includes, so it is unit-testable on a CPU-only build and cheap to call at startup.
//
// Usage in main_serve.cpp:
//     const auto rep = hf::settings::validate_env();
//     std::fputs(hf::settings::banner(rep).c_str(), stderr);
//     if (dump_json) std::fputs(hf::settings::to_json(rep).c_str(), stdout);
//
// The registry is documentation-grade metadata: `default_value` is what the registry
// assumes when the variable is unset, mirroring the code default for every flag it
// documents. `reserved = true` marks a name that is accepted but not wired to a code path
// yet; setting it produces a warning instead of silence.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// POSIX/Windows process environment table. Declared in the global namespace with C
// language linkage so it binds to the libc symbol, not to a namespace-local entity.
#if defined(_WIN32)
extern "C" char** _environ;
#else
extern "C" char** environ;
#endif

namespace hf {
namespace settings {

enum class Type { Bool, Int, Float, String };

inline const char* type_name(Type t) {
    switch (t) {
        case Type::Bool:   return "bool";
        case Type::Int:    return "int";
        case Type::Float:  return "float";
        case Type::String: return "string";
    }
    return "unknown";
}

struct Spec {
    const char* name = "";
    Type type = Type::Bool;
    const char* default_value = "0";
    bool has_range = false;
    double min_value = 0.0;
    double max_value = 0.0;
    const char* enum_values = "";  // '|' separated, empty = unrestricted
    const char* doc = "";
    bool reserved = false;         // accepted, validated, but not wired to a code path
};

// Two switches that should not be enabled at the same time.
struct Conflict {
    const char* a = "";
    const char* b = "";
    const char* severity = "warning";  // "warning" | "error"
    const char* message = "";
};

namespace detail {

// Every string field is normalised to a real empty string: a nullptr would turn the
// "has an enum restriction" check into a null dereference.
inline const char* nn(const char* v) { return v != nullptr ? v : ""; }

inline Spec mk_bool(const char* n, const char* def, const char* doc, bool reserved = false) {
    Spec s;
    s.name = nn(n);
    s.type = Type::Bool;
    s.default_value = nn(def);
    s.doc = nn(doc);
    s.reserved = reserved;
    return s;
}

inline Spec mk_int(const char* n, const char* def, double lo, double hi,
                   const char* doc, bool reserved = false) {
    Spec s;
    s.name = nn(n);
    s.type = Type::Int;
    s.default_value = nn(def);
    s.has_range = true;
    s.min_value = lo;
    s.max_value = hi;
    s.doc = nn(doc);
    s.reserved = reserved;
    return s;
}

inline Spec mk_float(const char* n, const char* def, double lo, double hi,
                     const char* doc, bool reserved = false) {
    Spec s;
    s.name = nn(n);
    s.type = Type::Float;
    s.default_value = nn(def);
    s.has_range = true;
    s.min_value = lo;
    s.max_value = hi;
    s.doc = nn(doc);
    s.reserved = reserved;
    return s;
}

inline Spec mk_str(const char* n, const char* def, const char* enums,
                   const char* doc, bool reserved = false) {
    Spec s;
    s.name = nn(n);
    s.type = Type::String;
    s.default_value = nn(def);
    s.enum_values = nn(enums);  // nullptr = unrestricted
    s.doc = nn(doc);
    s.reserved = reserved;
    return s;
}

}  // namespace detail

// Every runtime `NEFON_*` switch this checkout knows about. Compile-time macros
// (NEFON_USE_HIP, NEFON_VERSION, NEFON_HIP_WMMA_*, NEFON_HAS_*) are deliberately absent.
inline const std::vector<Spec>& registry() {
    static const std::vector<Spec> reg = {
        // ---- speculative draft: curated vocabulary + compact draft head (this PR) ----
        detail::mk_str("NEFON_DRAFT_VOCAB_FILE", "", nullptr,
                       "Path to a curated draft vocabulary (raw little-endian int32 IDs); "
                       "restricts the draft LM-head rows and remaps drafted IDs to full vocab"),
        detail::mk_bool("NEFON_DRAFT_HEAD_Q4", "0",
                        "Opt-in symmetric Q4_0 block-32 planar draft LM-head (~117 MiB for "
                        "106K x 2048 instead of ~220 MiB INT8); target output.weight untouched"),
        detail::mk_int("NEFON_DRAFT_HEAD_Q4_ROWS", "106496", 1024, 262144,
                       "Row count for the Q4_0 draft head when no curated vocab file is given"),
        detail::mk_bool("NEFON_LM_HEAD_SCREEN", "0",
                        "Reserved: dense draft-row screen before the Q4_0 head", true),
        // ---- NanoSpec sub-vocab INT8 MTP head ----
        detail::mk_bool("NEFON_MTP_NANOSPEC", "0",
                        "Wave-2 NanoSpec sub-vocab INT8 MTP LM-head (active FIFO over the "
                        "curated/first rows)"),
        detail::mk_int("NEFON_MTP_NANOSPEC_CAP", "3072", 512, 8192,
                       "Active GPU sub-vocab capacity, rounded to 128 and clamped"),
        detail::mk_int("NEFON_MTP_NANOSPEC_CORE", "0", 0, 8192,
                       "Static core size (0 = min(cap/2, 2048) clamped [256, cap/2])"),
        detail::mk_bool("NEFON_MTP_FAST_DRAFT", "0",
                        "Zero-sync GPU token chain for the MTP draft step"),
        detail::mk_bool("NEFON_MTP_EVICT", "0",
                        "EVICT-lite MTP cost/utility eviction planner"),
        detail::mk_float("NEFON_MTP_EVICT_ALPHA", "0.5", 0.0, 1.0,
                         "EVICT-lite cost/utility mixing weight"),
        detail::mk_int("NEFON_MTP_EVICT_PROBE", "0", 0, 64,
                       "EVICT-lite probe width (0 = planner default)"),
        detail::mk_bool("NEFON_MTP_RING", "1",
                        "Windowed-MTP sliding sink+ring KV (0 = strict linear baseline)"),
        detail::mk_int("NEFON_MTP_SINK", "128", 0, 65536,
                       "Windowed-MTP sink tokens kept outside the ring"),
        detail::mk_int("NEFON_MTP_IDX_REUSE", "0", 0, 3,
                       "MTP step-0 QSA indexer selection reuse mode"),
        detail::mk_int("NEFON_MTP_DIG_WINDOW", "0", 0, 65536,
                       "Wave-7E/108: opt-in DIG-MTP rolling ring window for MTP DSA indexer K cache "
                       "(0 = disabled / full max_seq; valid positive [128, 65536]; "
                       "W=2048 saves 71.86 MiB VRAM at 1M INT4)"),
        detail::mk_int("NEFON_MTP_LEND_NEAR_WINDOW", "0", 0, 1024,
                       "Wave-108: opt-in LEND-DSA-MTP sliding near window size (0 = disabled / DIG-MTP; "
                       "valid positive [64, 1024], recommended 128; sink=0, skips prefill middle slices)"),
        detail::mk_str("NEFON_LASTKV_ADAPTER_PATH", "", nullptr,
                       "LastKV safetensors: v1 step-0, or v2 (adds M_idx; step-0 or trained). Host validation and "
                       "capacity planning only unless NEFON_LASTKV_DEVICE_ENABLE=1 (empty = off)"),
        detail::mk_bool("NEFON_LASTKV_DEVICE_ENABLE", "0",
                        "Wave-120 Track A: opt-in LastKV device adapter upload + gfx1100 projection kernel "
                        "self-check at init (default 0 = zero device allocation, zero kernel launch, zero "
                        "hot-VRAM change). Requires NEFON_LASTKV_ADAPTER_PATH"),
        detail::mk_bool("NEFON_LASTKV_ROUTING_ENABLE", "0",
                        "LastKV v2.1 eager hot K4V2 decode on 8L storage (solo or disjoint slots). "
                        "Requires DEVICE_ENABLE and passed device probes. Disables decode graphs."),
        detail::mk_bool("NEFON_LASTKV_RECLAIM", "0",
                        "Wave-123 Track A: opt-in compact hot tier. Donor layers keep linear rows, consumer layers a "
                        "5,120-row ring, in the unchanged 131,072-token budget: slot_hot_cap 115,112 (8to2l) or "
                        "224,905 (8to1l) at B=4, 506,530 or 1,007,141 solo. Requires ROUTING_ENABLE; B=1 or B=4. "
                        "Turns off spill to pageable, prefix and session restore and the KV mirror; default 0"),
        detail::mk_str("NEFON_MTP_LEND_PATH", "", nullptr,
                       "Wave-108: optional path to lend_dsa_mtp_v1 safetensors overlay (default empty = off; "
                       "zero-copy verified against donor qo in Core v7.5-S/v8)"),
        detail::mk_int("NEFON_MTP_DIG_SINK", "256", 0, 4096,
                       "Wave-78 Track 3A (DIG-MTP v2): number of leading sink rows preserved outside the DIG-MTP ring (default 256 when DIG-MTP active)"),
        detail::mk_int("NEFON_MTP_TOPK_OVERRIDE", "0", 0, 10,
                       "Wave-82 opt-in lossless MTP draft MoE top-k override (0 = model default moe_top_k=10; 1..10 clamps active draft experts while verify stays exact at full top-k)"),
        // ---- DFlash-2 / DSpark drafters ----
        detail::mk_bool("NEFON_DF2_FUSED_KV", "1",
                        "Fused Q8 K/V projection in the DFlash-2 tap ingest"),
        detail::mk_bool("NEFON_NO_DFLASH2", "0", "Disable the DFlash-2 drafter"),
        detail::mk_bool("NEFON_DSPARK", "0", "Force the DSpark drafter on"),
        detail::mk_bool("NEFON_NO_DSPARK", "0", "Disable the DSpark drafter"),
        detail::mk_bool("NEFON_DSPARK_PROF", "0", "DSpark per-stage profiling"),
        detail::mk_bool("NEFON_DSPARK_STOCH_ALL", "0",
                        "DSpark stochastic sampling for all draft slots"),
        detail::mk_bool("NEFON_DSPARK_UNEMBED_I8", "0", "DSpark INT8 unembed table"),
        detail::mk_bool("NEFON_GAAD_LITE", "1",
                        "GaaD-lite XML <tool_call> jump-forward drafter (0 = exact baseline)"),
        // ---- KV cache / tiers ----
        detail::mk_str("NEFON_KV_CACHE", "int8",
                       "int8|kvarn-k4v2|kvarn_k4v2_g128|k4v2|kvarn-k4v4|kvarn_k4v4_g128|k4v4",
                       "KV cache compression mode"),
        detail::mk_str("NEFON_TIER2_EVICT", "clock-lfu", "clock-lfu|lru|LRU|1|0",
                       "Tier-2 VRAM hot-block eviction policy"),
        detail::mk_bool("NEFON_PURE_LRU", "0",
                        "Reserved alias for NEFON_TIER2_EVICT=lru (PureLRU tier-2 policy)",
                        true),
        detail::mk_bool("NEFON_TIER2_VRAM_OPT", "1", "Tier-2 VRAM hot-block optimisation"),
        detail::mk_int("NEFON_T2_VRAM_IDX", "0", -1, 1048576,
                       "Tier-2 VRAM index slot override (0 = auto)"),
        detail::mk_int("NEFON_T2_CACHE_BLKS", "-1", -1, 1048576,
                       "Tier-2 hot-block cache size in blocks (-1 = auto)"),
        detail::mk_bool("NEFON_T2_IDX_INT8", "1", "Tier-2 index pool in INT8"),
        detail::mk_bool("NEFON_STATETIER_INT8", "0",
                        "Value-axis INT8 recurrent-state tier (0 = FP32 baseline)"),
        detail::mk_bool("NEFON_KVARN_PP_SCALE", "0", "KVarN per-page scaling"),
        detail::mk_bool("NEFON_KVARN_HOIST_WHT", "0", "KVarN hoisted WHT-128 rotation"),
        detail::mk_bool("NEFON_NO_PREFIX_CACHE", "0", "Disable the PHOTON prefix ring"),
        detail::mk_bool("NEFON_PREFIX_TAIL_CACHE", "0", "Tail-only prefix ring caching"),
        detail::mk_bool("NEFON_PREFIX_PROMPT_SUBTAIL", "0",
                        "Prompt subtail prefix capture"),
        detail::mk_bool("NEFON_PREFIX_ASYNC_DMA", "0", "Async prefix-ring DMA"),
        detail::mk_bool("NEFON_PREFIX_DIFF_LOG", "0", "Verbose prefix diff logging"),
        detail::mk_bool("NEFON_CACHE_SCOUT", "0", "CacheScout async prefetch worker"),
        // ---- attention / kernels ----
        detail::mk_bool("NEFON_QSA_IDX_INT8", "1",
                        "Symmetric per-block INT8 QSA indexer keys"),
        detail::mk_bool("NEFON_QSA_IDX_REG_F16", "0", "FP16 QSA indexer register pool"),
        detail::mk_bool("NEFON_QSA_FUSED_INDEXER", "0", "Fused QSA indexer pass"),
        detail::mk_bool("NEFON_QSA_FUSED_IDX_PF", "0", "Fused QSA indexer prefill"),
        detail::mk_int("NEFON_QSA_LORA_BATCH", "0", 0, 4096,
                       "QSA LoRA micro-batch override (0 = auto)"),
        detail::mk_bool("NEFON_QSA_Q_F16_DIRECT", "0", "Direct FP16 Q capture"),
        detail::mk_bool("NEFON_QSA_UNION8_GROUP", "0", "Union8 grouped QSA indexer"),
        detail::mk_bool("NEFON_GDN_FUSE_CONV_SWEEP", "1",
                        "GDN M=1 Conv1d+Sweep fusion (0 = unfused baseline)"),
        detail::mk_bool("NEFON_HIP_GDN_FUSED_CONV_NORM", "0",
                        "GDN fused conv + norm for M=1"),
        detail::mk_bool("NEFON_HIP_GDN_BYPASS_SCATTER", "0", "GDN scatter bypass"),
        detail::mk_bool("NEFON_HIP_GDN_PREFILL_FUSED_WHT", "0",
                        "GDN prefill fused WHT-128"),
        detail::mk_bool("NEFON_HC_INT4", "0",
                        "WHT-128 rotated INT4-g32 HC-mixer down/up weights"),
        detail::mk_int("NEFON_HC_INT4_PIN_EDGES", "0", 0, 1,
                       "Pin HC INT4 4-bit edge groups (0 = INT4 only interior)"),
        detail::mk_bool("NEFON_PLE_PROJ_INT8", "0",
                        "Per-row symmetric INT8 PLE key/value projections"),
        detail::mk_float("NEFON_THINK_GDN_KAPPA", "1", 1.0, 3.0,
                         "Think-scoped GDN log-decay kappa"),
        detail::mk_int("NEFON_THINK_GDN_GRACE", "0", 0, 4096,
                       "Think-scoped GDN decay grace tokens"),
        detail::mk_bool("NEFON_THINK_QUOTED_CLOSE_GUARD", "1",
                        "Keep inline quoted [/THINK] mentions inside reasoning and suppress stray special [/THINK] tokens outside [THINK]"),
        detail::mk_float("NEFON_OVERTHINK_PENALTY", "0.0", -20.0, 20.0,
                         "Think-scoped logit penalty on overthinking markers (0 = off)"),
        detail::mk_str("NEFON_OVERTHINK_MARKERS", "", nullptr,
                       "Comma-separated overthinking marker strings (default built-in set)"),
        detail::mk_bool("NEFON_COPRUNE", "0", "CoPrune+ safe verify worklist pruning"),
        detail::mk_int("NEFON_COPRUNE_KMIN", "3", 1, 128, "CoPrune+ minimum experts kept"),
        detail::mk_float("NEFON_COPRUNE_WMIN", "0.18", 0.0, 1.0,
                         "CoPrune+ router-weight floor"),
        detail::mk_float("NEFON_COPRUNE_LAMBDA", "0.75", 0.0, 1.0,
                         "CoPrune+ cost/utility mixing weight"),
        detail::mk_int("NEFON_COPRUNE_PROTECT_HEAD", "2", 0, 64,
                       "CoPrune+ protected leading experts"),
        detail::mk_int("NEFON_COPRUNE_PROTECT_TAIL", "2", 0, 64,
                       "CoPrune+ protected trailing experts"),
        detail::mk_bool("NEFON_S2_MOE_REDIRECT", "0",
                        "S2-MoE weak singleton tail expert redirect"),
        detail::mk_float("NEFON_S2_MOE_THRESH", "0.0", 0.0, 1.0,
                         "S2-MoE redirect weight threshold"),
        detail::mk_bool("NEFON_HIP_NONTEMPORAL_W", "1",
                        "Non-temporal (SLC=1) streaming weight loads on HIP (default 1 for M<=7 after A/B; set 0 to disable)"),
        detail::mk_int("NEFON_HIP_NONTEMPORAL_MAX_M", "7", 1, 8,
                       "Maximum M for HIP non-temporal weight loads (default 7, clamped [1, 8])"),
        detail::mk_bool("NEFON_CUDA_NONTEMPORAL_W", "0",
                        "Opt-in CUDA __ldcs streaming weight loads for M=1 only"),
        detail::mk_bool("NEFON_HIP_FUSE_EPILOGUE", "0", "Fused GEMM epilogue"),
        detail::mk_bool("NEFON_M1_MIXED_BPW_FAST", "1",
                        "Fused M=1 MoE fast path for mixed-BPW EXL3 layers"),
        detail::mk_bool("NEFON_HIP_HC_RMS4_SINGLEPASS", "0",
                        "Single-pass HC RMS+WHT"),
        detail::mk_bool("NEFON_HIP_MOE_VERIFY_XPF", "0", "MoE verify expert prefetch"),
        detail::mk_bool("NEFON_HIP_MTP_FUSED_NORM_WHT", "0",
                        "Fused MTP input norm + suh*WHT-128"),
        detail::mk_bool("NEFON_HIP_PREFILL_MULTI_WHT", "0",
                        "Multi-row WHT for prefill"),
        // ---- runtime / scheduling ----
        detail::mk_bool("NEFON_NO_GRAPH", "0", "Disable CUDA/HIP graph capture"),
        detail::mk_bool("NEFON_NO_Q4_DECODE", "0", "Disable Q4 decode shadows"),
        detail::mk_bool("NEFON_NO_INT8_DECODE", "0", "Disable INT8 decode shadows"),
        detail::mk_int("NEFON_MAX_BATCH", "1", 1, 8, "Decoder batch slots when auto-sizing"),
        detail::mk_str("NEFON_MODEL_DIR", "", nullptr,
                       "Model directory override used by the loader"),
        detail::mk_bool("NEFON_PROFILE_QWEN4EXP", "0", "Qwen4Exp decode profiling"),
        detail::mk_bool("NEFON_VISION_DEBUG", "0", "Vision tower debug dumps"),
        // ---- Inkling-2 drafter / engine ----
        detail::mk_bool("NEFON_INK2_PHOTON", "0", "Inkling-2 PHOTON prefill"),
        detail::mk_int("NEFON_INK2_PHOTON_THRESHOLD", "0", 0, 1048576,
                       "Inkling-2 PHOTON minimum prompt length"),
        detail::mk_int("NEFON_INK2_PHOTON_REFRESH_SPANS", "0", 0, 4096,
                       "Inkling-2 PHOTON span refreshes"),
        detail::mk_bool("NEFON_INK2_PROF", "0", "Inkling-2 profiling"),
        detail::mk_bool("NEFON_INK2_LAYER_PROF", "0", "Inkling-2 per-layer profiling"),
        detail::mk_bool("NEFON_INK2_DEC_PROF", "0", "Inkling-2 decode profiling"),
        detail::mk_bool("NEFON_INK2_MOE_PROF", "0", "Inkling-2 MoE profiling"),
        detail::mk_bool("NEFON_INK2_BF16_KV", "0", "Inkling-2 BF16 KV cache"),
        detail::mk_bool("NEFON_INK2_MG_BF16", "0", "Inkling-2 BF16 merge gate"),
        detail::mk_bool("NEFON_INK2_MOE_SPLITK", "0", "Inkling-2 MoE split-K"),
        detail::mk_bool("NEFON_INK2_Q4_EXPERTS", "0", "Inkling-2 Q4 experts"),
        detail::mk_bool("NEFON_INK2_SPARSE_KV", "0", "Inkling-2 sparse KV"),
        detail::mk_bool("NEFON_INK2_SPARSE_PREFILL", "0", "Inkling-2 sparse prefill"),
        detail::mk_bool("NEFON_INK2_TREE", "0", "Inkling-2 tree decode"),
        detail::mk_bool("NEFON_INK2_DFLASH2", "0", "Inkling-2 embedded DFlash-2 drafter"),
        detail::mk_bool("NEFON_INK2_FA_BQ", "0", "Inkling-2 FA block-quant K/V"),
        detail::mk_int("NEFON_INK2_ATTN_SPLITS", "0", 0, 64,
                       "Inkling-2 attention split count (0 = auto)"),
        // ---- Qwen4Exp engine ----
        detail::mk_bool("NEFON_QWEN4EXP_PHOTON", "0", "Qwen4Exp PHOTON prefill"),
        detail::mk_int("NEFON_QWEN4EXP_PHOTON_C", "0", 0, 8,
                       "Qwen4Exp PHOTON compression factor (0 = auto)"),
        detail::mk_int("NEFON_QWEN4EXP_PHOTON_THRESHOLD", "0", 0, 1048576,
                       "Qwen4Exp PHOTON minimum prompt length"),
        detail::mk_int("NEFON_QWEN4EXP_PHOTON_REFRESH_SPANS", "0", 0, 4096,
                       "Qwen4Exp PHOTON span refreshes"),
        detail::mk_int("NEFON_QWEN4EXP_PREFIX_SLOTS", "0", 0, 4096,
                       "Qwen4Exp prefix slots"),
        detail::mk_int("NEFON_QWEN4EXP_PINNED_SLOTS", "0", 0, 4096,
                       "Qwen4Exp pinned host slots"),
        detail::mk_bool("NEFON_QWEN4EXP_PIN_MMAP", "0", "Qwen4Exp pinned mmap windows"),
        detail::mk_bool("NEFON_QWEN4EXP_NO_PIN_MMAP", "0",
                        "Disable Qwen4Exp pinned mmap windows"),
        detail::mk_bool("NEFON_QWEN4EXP_HIP_GRAPH", "0", "Qwen4Exp HIP graph capture"),
        detail::mk_bool("NEFON_QWEN4EXP_NO_HIP_GRAPH", "0",
                        "Disable Qwen4Exp HIP graph capture"),
        detail::mk_bool("NEFON_QWEN4EXP_NO_PREFETCH", "0", "Disable Qwen4Exp prefetch"),
        detail::mk_bool("NEFON_QWEN4EXP_NO_RAM_CACHE", "0",
                        "Disable the Qwen4Exp RAM expert cache"),
        detail::mk_bool("NEFON_QWEN4EXP_CPU_MISS", "0", "Qwen4Exp CPU-miss telemetry"),
        detail::mk_bool("NEFON_QWEN4EXP_UNIFORM_VRAM", "0",
                        "Uniform Qwen4Exp VRAM residency"),
        detail::mk_bool("NEFON_QWEN4EXP_TAIL_SKIP", "0", "Qwen4Exp cold-tail skip"),
        detail::mk_bool("NEFON_QWEN4EXP_HC_Q4", "0", "Qwen4Exp Q4 HC mixer"),
        detail::mk_bool("NEFON_QWEN4EXP_NO_HC_Q8", "0", "Disable Qwen4Exp Q8 HC mixer"),
        // ---- Strata/PolyStrata agent serving & prefix cache ----
        detail::mk_bool("NEFON_RESTORE_REASONING", "1",
                        "Exact-prefix multi-turn reasoning restoration (0 = disabled)"),
        detail::mk_int("NEFON_RESTORE_REASONING_ENTRIES", "4096", 0, 1048576,
                       "Max LRU entries in reasoning restoration cache"),
        detail::mk_bool("NEFON_CACHE_MESSAGE_BOUNDARY", "1",
                        "Save extra PrefixRing checkpoint before final user turn (>=8K)"),
        // ---- Constrained decoding (JSON Schema / Qwen4 XML tool grammar) ----
        detail::mk_bool("NEFON_CONSTRAINED_GRAMMAR", "1",
                        "Native C++20 constrained grammar for response_format json_object/json_schema"),
        detail::mk_bool("NEFON_TOOL_GRAMMAR", "0",
                        "Automatic Qwen4 XML tool-call grammar on forced/required tool calls"),
        detail::mk_bool("NEFON_SPEC_GRAMMAR", "0",
                        "Packet #18 (3D): opt-in speculative decoding inside response_format output, one legal-token mask per verified row (default 0 = M=1 with host sampling)"),
        // ---- CH-DSG Tool Grounding & SAM-Branch SpecDec (0-CU, 0 B VRAM) ----
        detail::mk_bool("NEFON_SAM_BRANCH_SPEC", "0",
                        "Opt-in LiveTokenSAM arbitrary-length suffix branch in SpecDec draft planner (default 0)"),
        detail::mk_bool("NEFON_CH_DSG_ENABLE", "0",
                        "Opt-in Context-Harvested Byte-Trie + LiveByteSAM tool-argument hard-grounding (default 0)"),
        detail::mk_bool("NEFON_LORA_OUTSIDE_ARENA", "1",
                        "Allocate Slot 0/1/2 runtime LoRA weight/slot buffers outside the static VRAM arena so W49A and MTP experts keep full headroom (default 1)"),
        // ---- Batch-MTP & MoE offload / host memory hardening ----
        detail::mk_bool("NEFON_BATCH_MTP", "0",
                        "Multi-slot batched MTP speculative decode lane"),
        detail::mk_bool("NEFON_BATCH_FIXED_BUCKETS", "0",
                        "Round batch-MTP decode groups into fixed {1,2,4,6,8} buckets"),
        detail::mk_int("NEFON_BATCH_MTP_MAX_K", "3", 0, 7,
                       "Hard cap on per-slot draft_k in batch-MTP ladder"),
        detail::mk_str("NEFON_BATCH_SPEC_LADDER", "3,3,2,2,1,1,0,0", nullptr,
                       "CSV draft-width ladder for c=1..8 active batch-MTP slots"),
        detail::mk_bool("NEFON_ALLOW_THP", "0",
                        "Opt out of Linux MADV_NOHUGEPAGE guard on host RAM/mmap pools"),
        detail::mk_bool("NEFON_EXPDEC", "0",
                        "EXPDEC LDS activation staging for grouped MoE verify kernels"),
        detail::mk_int("NEFON_MOE_WARM_PIN_MIB", "0", 0, 131072,
                       "Pinned host-RAM budget (MiB) for pre-packed top cold MoE experts"),
        detail::mk_int("NEFON_MOE_WARM_PIN_MAX", "4096", 1, 1048576,
                       "Max entries in MoE warm-pin host mirror"),
        detail::mk_str("NEFON_MOE_HOTPERM_HITS_JSON", "", nullptr,
                       "Wave-135-A (CONTRACT_12a): path to /api/expert-hits JSON for load-time TVD=0 frequency-ordered expert+router-column permutation (default OFF = bit-identical legacy boot; .mslot bypassed when set)"),
        detail::mk_bool("NEFON_PLE_AHEAD", "0",
                        "Async worker prefetching next-step PLE rows off the critical path"),
        // ---- NemoChonk-Nano-95B engine ----
        detail::mk_str("NEFON_NEMOCHONK_KV_MODE", "auto", "auto|fp8|k4v2",
                       "NemoChonk DSA KV-cache mode (auto switches to k4v2 >= 64K)"),
        detail::mk_bool("NEFON_KV_EDEN_UNBIASED", "0",
                        "Wave-7A: opt-in EDEN-unbiased (arXiv:2604.18555) WHT-256 Max-1960 Lloyd-Max + unbiased scale inside K4V2 (0 B extra; default 0 = 0-ULP uniform K4V2)"),
        detail::mk_float("NEFON_NEMOCHONK_MOE_RAM_GIB", "0", 0.0, 512.0,
                         "NemoChonk host-RAM MoE budget override in GiB (0 = auto)"),
        detail::mk_int("NEFON_NEMOCHONK_PIN_SUPER_EXPERTS", "32", 0, 512,
                       "Top-N super-experts pinned in Tier-0 VRAM per MoE layer"),
        detail::mk_bool("NEFON_NEMOCHONK_GDP_FP8", "1",
                        "Quantize NemoChonk GDP projections to MXFP8"),
        detail::mk_bool("NEFON_NEMOCHONK_LM_HEAD_FP8", "1",
                        "Quantize NemoChonk LM-head to MXFP8"),
        detail::mk_bool("NEFON_NEMOCHONK_ENABLE_MTP", "1",
                        "Enable NemoChonk native 3-token MTP drafting"),
        detail::mk_bool("NEFON_NEMOCHONK_NO_HIP_GRAPH", "0",
                        "Disable NemoChonk per-block HIP graph capture"),
        detail::mk_bool("NEFON_NEMOCHONK_DEBUG_BLOCKS", "0",
                        "Log NemoChonk block-by-block debug telemetry"),
        detail::mk_bool("NEFON_NEMOCHONK_ASYNC_CPU_DISPATCH", "1",
                        "Run NemoChonk CPU MoE miss dispatch on async worker"),
        detail::mk_int("NEFON_NEMOCHONK_CPU_MISS_CAP", "0", 0, 1024,
                       "Max experts routed to CPU miss pool per layer (0 = auto)"),
        detail::mk_bool("NEFON_NEMOCHONK_CPU_MISS", "1",
                        "Enable AVX-512 CPU miss evaluation for cold MXFP4 experts"),
        detail::mk_bool("NEFON_NEMOCHONK_CPU_VERIFY_MISS", "1",
                        "Route M=2..8 MTP verify misses to AVX-512 CPU pool"),
        detail::mk_str("NEFON_NEMOCHONK_MOE_EVICT", "lfu_lru", "lfu_lru|pure_lru",
                       "NemoChonk Tier-0 VRAM MoE eviction policy"),
        detail::mk_str("NEFON_NEMOCHONK_EVICT", "lfu_lru", "lfu_lru|pure_lru",
                       "Alias for NEFON_NEMOCHONK_MOE_EVICT"),
        detail::mk_bool("NEFON_NEMOCHONK_NO_RAM_CACHE", "0",
                        "Disable NemoChonk warm host-RAM expert cache"),
        detail::mk_bool("NEFON_NEMOCHONK_NO_PREFETCH", "0",
                        "Disable NemoChonk async MoE prefetch"),
        detail::mk_str("NEFON_NEMOCHONK_PIN_MMAP", "1", "0|1|off|on|sync",
                       "NemoChonk pinned mmap mode for cold expert shards"),
        detail::mk_bool("NEFON_NEMOCHONK_NO_PIN_MMAP", "0",
                        "Disable NemoChonk pinned mmap windows"),
        detail::mk_bool("NEFON_NEMOCHONK_ASYNC_HIP_REG", "0",
                        "Allow background hipHostRegister on NemoChonk shards"),
        detail::mk_bool("NEFON_NEMOCHONK_UNIFORM_VRAM", "0",
                        "Uniform Tier-0 VRAM expert allocation across NemoChonk layers"),
        detail::mk_bool("NEFON_NEMOCHONK_HOST_POOL", "0",
                        "Enable NemoChonk dedicated pinned host pool mirror"),
        detail::mk_float("NEFON_NEMOCHONK_S2_REDIRECT", "0.0", 0.0, 1.0,
                         "NemoChonk S2-MoE cold-expert redirect threshold"),
        detail::mk_float("NEFON_NEMOCHONK_TAIL_SKIP", "0.0", 0.0, 1.0,
                         "NemoChonk cold-tail expert skip threshold"),
        detail::mk_float("NEFON_NEMOCHONK_W2_ACT_THRESH", "0.0", 0.0, 10.0,
                         "NemoChonk Squared-ReLU w2 zero-skip activation threshold"),
        detail::mk_bool("NEFON_NEMOCHONK_LM_SCREEN", "0",
                        "Enable opt-in 2-bit LM-head screen on NemoChonk"),
        detail::mk_bool("NEFON_NEMOCHONK_MTP_NANOSPEC", "0",
                        "Enable opt-in NanoSpec sub-vocab MTP head on NemoChonk"),
        detail::mk_int("NEFON_NEMOCHONK_MTP_NANOSPEC_CAP", "3072", 64, 262144,
                       "NemoChonk NanoSpec sub-vocab capacity"),
        detail::mk_int("NEFON_NEMOCHONK_MTP_NANOSPEC_CORE", "-1", -1, 262144,
                       "NemoChonk NanoSpec core rows (-1 = auto)"),
        detail::mk_bool("NEFON_NEMOCHONK_Q4_TRUNK", "0",
                        "Quantize NemoChonk dense trunk + LM-head to Q4Sym32"),
        detail::mk_int("NEFON_NEMOCHONK_DRAFT_K", "0", 0, 6,
                       "NemoChonk MTP draft depth override (0 = auto)"),
        detail::mk_bool("NEFON_NEMOCHONK_MOE_STATS", "0",
                        "Print periodic NemoChonk MoE cache telemetry"),
        detail::mk_bool("NEFON_NEMOCHONK_BELADY_EVICT", "1",
                        "Enable Belady farthest-future eviction in NemoChonk MoE pool"),
        detail::mk_str("NEFON_NEMOCHONK_PSR_CAP", "0", nullptr,
                       "NemoChonk PSR cache-prior rerank cap (0..10 or strict0)"),
        detail::mk_int("NEFON_NEMOCHONK_PSR_PROTECT", "2", 0, 16,
                       "NemoChonk PSR protected top-k slots"),
        detail::mk_bool("NEFON_NEMOCHONK_PSR_STRICT_ZERO", "0",
                        "Force strict-zero PSR rerank (0 misses; auto-enabled on >=92% EXL3)"),
        detail::mk_bool("NEFON_NEMOCHONK_PSR_MTP", "0",
                        "Enable PSR rerank on MTP MoE layer"),
        detail::mk_bool("NEFON_NEMOCHONK_NGRAM_FIRST", "1",
                        "Check 4-gram prompt/history draft before MTP draft"),
        detail::mk_float("NEFON_NEMOCHONK_SPEC_MIN", "0.30", 0.0, 1.0,
                         "Confidence-gated MTP min top-1 prob for Draft 0 (0 = fixed-K)"),
        detail::mk_float("NEFON_NEMOCHONK_SPEC_CHAIN1", "0.85", 0.0, 1.0,
                         "Confidence-gated MTP min prob to chain next draft"),
        detail::mk_float("NEFON_NEMOCHONK_SPEC_CHAIN2", "0.70", 0.0, 1.0,
                         "Confidence-gated MTP min prob to keep chained draft"),
        detail::mk_int("NEFON_NEMOCHONK_DRAFT_SHORTLIST", "32768", 0, 262144,
                       "Adaptive EMA+history MTP draft shortlist size (0 = full vocab)"),
        detail::mk_float("NEFON_NEMOCHONK_DRAFT_SHORTLIST_DECAY", "0.99", 0.5, 0.9999,
                         "EMA decay factor for adaptive MTP draft shortlist"),
        detail::mk_bool("NEFON_NEMOCHONK_W2_SPARSE", "1",
                        "Enable 86%-sparse column-major MXFP4 W2 GPU kernel on Tier-0 VRAM"),
        detail::mk_bool("NEFON_NEMOCHONK_W2_SPARSITY_PROBE", "0",
                        "Diagnostic: measure real post-ClampedReLU2 zero element & block-32 %"),
        detail::mk_str("NEFON_NEMOCHONK_HOT_FILE", "", nullptr,
                       "Binary expert-cache persistence path (--hot-file)"),
        detail::mk_str("NEFON_NEMOCHONK_LORA_RUNTIME", "", nullptr,
                       "Named runtime Multi-LoRA specs: name=dir[:scale],... (--lora-runtime)"),
        detail::mk_float("NEFON_NEMOCHONK_XC_HALF", "48.0", 1.0, 10000.0,
                         "Half-life in tokens for fast Tier-0 MoE expert cache decay"),
        detail::mk_str("NEFON_NEMOCHONK_KV_HOST", "auto", "auto|0|1|off|on|false|true",
                       "Zero-copy pinned host-RAM DSA+MTP KV cache (auto enables at >=131072 on EXL3)"),
        detail::mk_str("NEFON_NEMOCHONK_IDX_HOST", "auto", "auto|0|1|off|on|false|true",
                       "Zero-copy pinned host-RAM DSA+MTP indexer K cache (auto=VRAM for <=1M, Host RAM for >1M)"),
        detail::mk_str("NEFON_NEMOCHONK_IDX_INT4", "auto", "auto|0|1|off|on|false|true",
                       "WHT-128 symmetric INT4 DSA indexer K cache (auto enables at >=131072 on EXL3)"),
        detail::mk_bool("NEFON_NEMOCHONK_MAPPED_EMB", "1",
                        "Zero-copy mapped host token embeddings for device-side lookup"),
        detail::mk_bool("NEFON_NEMOCHONK_MAPPED_EMB_MMAP", "0",
                        "Allow cudaHostRegister directly on mmap-backed tok_embeddings.weight (default 0 on HIP/Linux <= 2.5 GiB to avoid amdkfd 4-KiB cross-tensor overlap; uses pinned-mapped copy instead)"),
        detail::mk_bool("NEFON_MAPPED_EMB_MMAP_ALIGNED_AUTO", "0",
                        "Wave-90: when NEFON_NEMOCHONK_MAPPED_EMB_MMAP is unset, auto-enable zero-copy cudaHostRegister on tok_embeddings.weight ONLY when file_offset % 4096 == 0 and no neighbor tensor in the shard shares any 4-KiB page (fail-closed to pinned-mapped; default 0)"),
        detail::mk_int("NEFON_NEMOCHONK_PREFILL_CHUNK", "0", 0, 65536,
                       "NemoChonk prefill chunk size override (0 = auto; clamped [128, 2048] with arena headroom guard)"),
        detail::mk_bool("NEFON_NEMOCHONK_PREFILL_PROFILE", "0",
                        "Enable per-stage NemoChonk prefill timing breakdown"),
        detail::mk_bool("NEFON_NEMOCHONK_ASYNC_DMA_PROMOTE", "1",
                        "Async DMA promotion of warm MoE experts into Tier-0 VRAM"),
        detail::mk_bool("NEFON_NEMOCHONK_ASYNC_PIN_REG", "0",
                        "Allow background pin/register of cold MoE expert shard windows"),
        detail::mk_bool("NEFON_NEMOCHONK_ASYNC_VERIFY_DISPATCH", "1",
                        "Run M=2..8 verify CPU MoE misses on async worker pool"),
        detail::mk_bool("NEFON_NEMOCHONK_FUSE_GRAPH_AC", "1",
                        "Fuse NemoChonk M=1 graph segments A and C"),
        detail::mk_bool("NEFON_NEMOCHONK_M1_WHOLE_GRAPH", "1",
                        "Capture whole-model M=1 graph when MoE fits in VRAM"),
        detail::mk_int("NEFON_NEMOCHONK_MTP_CHAIN_K", "1", 0, 6,
                       "Chained MTP draft step count override (0 = auto, default 1 after A/B)"),
        detail::mk_bool("NEFON_NEMOCHONK_MTP_GRAPHS", "1",
                        "Enable HIP/CUDA graph capture for NemoChonk MTP draft steps"),
        detail::mk_bool("NEFON_NEMOCHONK_Q4_LM_HEAD", "1",
                        "Quantize NemoChonk LM-head to Q4Sym32 when Q4 trunk is enabled"),
        detail::mk_bool("NEFON_NEMOCHONK_SPEC_VERIFY", "1",
                        "Enable speculative multi-token verification on NemoChonk"),
        detail::mk_bool("NEFON_NEMOCHONK_VERIFY_GRAPHS", "1",
                        "Enable HIP/CUDA graph capture for M=2..7 speculative verify"),
        detail::mk_bool("NEFON_NEMOCHONK_SUFFIX_HYBRID", "1",
                        "Enable hybrid prompt suffix + MTP drafting on NemoChonk"),
        detail::mk_int("NEFON_NEMOCHONK_ADAEDL_MAX_K", "6", 0, 6,
                       "Maximum adaptive draft burst depth (AdaEDL) on NemoChonk"),
        detail::mk_int("NEFON_VRAM_RESERVE_MIB", "-1", -1, 65536,
                       "VRAM reserve headroom override in MiB (-1 = auto)"),
        // ---- EXL3 decode/verify & MoE kernel knobs ----
        detail::mk_int("NEFON_EXL3_FUSED_SK", "2", 0, 2,
                       "EXL3 split-K fusion mode (0=3-kernel, 1=2-kernel LDS-WHT, 2=1-kernel fused)"),
        detail::mk_int("NEFON_EXL3_MMODE", "1", 0, 1,
                       "HIP EXL3 M=2..8 mode (0=legacy WMMA, 1=register-tiled fdot2)"),
        detail::mk_bool("NEFON_EXL3_M4_NW4", "0",
                        "Use 4 warps/CTA in fused M=2..8 EXL3 verify kernels on HIP (opt-in)"),
        detail::mk_bool("NEFON_EXL3_HIP_SK_FP16", "1",
                        "Use coalesced FP16 split-K partials in HIP EXL3 prefill GEMM"),
        detail::mk_bool("NEFON_EXL3_HIP_BM256_RELAX", "1",
                        "Relax BM=256 auto heuristic in HIP EXL3 prefill GEMM (c256 >= 1.5*WGP)"),
        detail::mk_int("NEFON_EXL3_HIP_MULTI_BM256", "1", 0, 2,
                       "BM=256 multi-output prefill super-GEMM threshold (0=off, 1=1.5*WGP, 2=1.0*WGP)"),
        detail::mk_int("NEFON_EXL3_TARGET_CTAS", "0", 0, 16384,
                       "Override split-K target CTA count for single-output EXL3 linear (0 = auto)"),
        detail::mk_int("NEFON_EXL3_MULTI_TARGET_CTAS", "0", 0, 16384,
                       "Override split-K target CTA count for multi-output EXL3 linear (0 = auto)"),
        detail::mk_int("NEFON_EXL3_KG2_M1", "8", 1, 16,
                       "EXL3 MoE W2 split-K factor for M=1 decode"),
        detail::mk_int("NEFON_EXL3_KG2_MB", "4", 1, 16,
                       "EXL3 MoE W2 split-K factor for M>1 verify"),
        detail::mk_int("NEFON_EXL3_KG2_PREFILL", "0", 0, 8,
                       "EXL3 MoE W2 split-K factor for prefill (0 = auto)"),
        detail::mk_bool("NEFON_EXL3_PREFILL_GROUPED", "1",
                        "Enable grouped EXL3 MoE prefill kernel"),
        detail::mk_int("NEFON_EXL3_PREFILL_WMMA", "1", 0, 2,
                       "EXL3 MoE prefill WMMA mode (0=off, 1=auto, 2=force)"),
        detail::mk_bool("NEFON_EXL3_MOE_TWOBUCKET", "0",
                        "Split EXL3 MoE decode/verify worklist into two count buckets (opt-in)"),
        detail::mk_bool("NEFON_EXL3_MOE_W2_RED_10W", "0",
                        "Enable 10-warp balanced EXL3 MoE W2 reduction kernel (opt-in)"),
        detail::mk_bool("NEFON_EXL3_MOE_2B_VARA", "0",
                        "Enable zero-shuffle VarA 2-bit decode in EXL3 MoE kernels (registry default 0; gfx1100 HIP builds default ON at runtime when unset - set 0 to opt out)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_NT", "0",
                        "Enable non-temporal streaming weight loads in EXL3 MoE prefill (opt-in)"),
        detail::mk_bool("NEFON_EXL3_MOE_FUSED_W1W2", "0",
                        "Fuse W1->ClampedReLU2->W2 in grouped EXL3 MoE prefill (0 MiB d_a1_rot; opt-in)"),
        detail::mk_bool("NEFON_EXL3_MOE_ATOMIC_Y", "0",
                        "Use float atomicAdd output accumulation in fused EXL3 MoE prefill"),
        detail::mk_bool("NEFON_EXL3_W2_2N_M1", "1",
                        "Enable 2N contiguous EXL3 MoE W2 kernel for M=1"),
        detail::mk_bool("NEFON_EXL3_W2_2N_MB", "1",
                        "Enable 2N contiguous EXL3 MoE W2 kernel for M>1"),
        detail::mk_bool("NEFON_EXL3_MOE_W2_FUSED_SK", "0",
                        "Fuse EXL3 MoE W2 split-K reduction epilogue (opt-in; default 0 on HIP)"),
        detail::mk_bool("NEFON_EXL3_MOE_W2_A1_LDS", "1",
                        "LDS-stage a1_rot in grouped EXL3 MoE W2 decode/verify"),
        detail::mk_bool("NEFON_EXL3_MOE_W2_X_PREFETCH", "0",
                        "Register-ring activation prefetch in grouped EXL3 MoE W2"),
        detail::mk_bool("NEFON_EXL3_MOE_TWOBUCKET_FUSED", "0",
                        "W36-2: allow NEFON_EXL3_MOE_TWOBUCKET=1 to compose with W2_FUSED_SK (default 0)"),
        detail::mk_bool("NEFON_MOE_W2_EPILOGUE", "0",
                        "W37-2B F4: fuse RMSNorm + EXL3 routed_up epilogue for decode M<=8 (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PERSISTENT_DECODE", "0",
                        "W38: persistent EXL3 MoE decode worklist (default 0 = legacy grid)"),
        detail::mk_bool("NEFON_EXL3_MULTI_LDS_WHT", "0",
                        "W37-3 F5: LDS-WHT singleton groups in multi-output EXL3 verify kernel (default 0)"),
        detail::mk_int("NEFON_MOE_TOPK_MIN_K", "6", 4, 10,
                       "Adaptive router top-k minimum active experts (default 6, range 4..10)"),
        detail::mk_float("NEFON_MOE_TOPK_TAU_DRAFT", "1.0", 0.5, 1.0,
                         "Adaptive router top-k threshold for draft/verify rows (default 1.0)"),
        detail::mk_int("NEFON_MOE_TOPK_MIN_K_DRAFT", "6", 3, 10,
                       "Adaptive router top-k minimum active experts for draft/verify rows (default 6)"),
        detail::mk_float("NEFON_MTP_ONLY_TOPK_TAU", "0", 0.0, 1.0,
                         "Wave-129A: MTP-1L-only router top-k probability-mass threshold applied strictly inside draft_mtp_batch (0 = OFF, inherits NEFON_MOE_TOPK_TAU_DRAFT bit-identically; 0.50..1.00 e.g. 0.70 shrinks MTP working set <= 96 MiB L3 Infinity Cache with 100% TVD=0 and 0 verify graph keys)"),
        detail::mk_int("NEFON_MTP_ONLY_MIN_K", "0", 0, 10,
                       "Wave-129A: MTP-1L-only minimum active routed experts applied strictly inside draft_mtp_batch (0 = OFF, inherits NEFON_MOE_TOPK_MIN_K_DRAFT bit-identically; 3..10 e.g. 3)"),
        detail::mk_int("NEFON_B4_VRAM_IDX_POOL_TOKENS", "0", 0, 524288,
                       "Wave-129A: Elastic Zero-TTM-Cliff per-slot INT4-128 DSA index token cap in RX 7900 XTX GDDR6 VRAM for spilled B=4 decode (0 = OFF; e.g. 131072 / 196608 / 262144 reuses idle 72 MiB d_dsa_idx_k_hot_ + TTM-guarded outside-arena GDDR6 slab with seamless Host-DDR5 fallback above cap)"),
        detail::mk_int("NEFON_B4_VRAM_IDX_MIN_FREE_MIB", "0", 0, 16384,
                       "Wave-129A: minimum free GDDR6 VRAM (MiB) enforced before and after allocating outside-arena NEFON_B4_VRAM_IDX_POOL_TOKENS slab (0 = auto 450 MiB safe floor)"),
        detail::mk_float("NEFON_B4_VRAM_IDX_PROBE_MIN_GBS", "0", 0.0, 2000.0,
                         "Wave-129A: minimum one-way GDDR6 D2D bandwidth (GB/s) required on the start->end residency probe of NEFON_B4_VRAM_IDX_POOL_TOKENS outside-arena slab before committing (0 = auto 250 GB/s safe floor; immediate cudaFree rollback on TTM spill)"),
        detail::mk_bool("NEFON_B4_VRAM_IDX_SPLIT_TAIL", "0",
                        "Wave-130-D: Hybrid split-tail GDDR6+Host index scan for NEFON_B4_VRAM_IDX_POOL_TOKENS (0 = OFF, fail-closed CapExceeded > slot_cap; 1 = keep [0..slot_cap) in 960 GB/s GDDR6 across all slots and read only overflow tail [slot_cap..row_len) from Host-DDR5 via W128-C dual-pointer packet indexer with zero graph-key flips and 0 B extra VRAM)"),
        detail::mk_int("NEFON_DSA_HOST_STAGE_OPT", "0", 0, 2,
                       "DSA host-KV prefill staging mode: 0=async full-prefix H2D into scratch (fastest <=256K), 1=unique-gather, 2=direct zero-copy sparse"),
        detail::mk_bool("NEFON_DSA_KV_CROSS_PREFETCH", "1",
                        "Cross-layer async prefetch of next DSA host KV layer into top of d_scratch_bf16_ when NEFON_DSA_HOST_STAGE_OPT=0"),
        detail::mk_bool("NEFON_PREFIX_FAST_LOOKUP", "1",
                        "Cache BLAKE3 chain hashes in prefix ring for O(blocks) restore lookup"),
        detail::mk_bool("NEFON_PREFIX_DISK_WRITETHROUGH", "1",
                        "Async write-through new prefix KV/state blocks to NVMe spill dir"),
        detail::mk_str("NEFON_API_KEY", "", nullptr,
                       "Optional API key required on HTTP endpoints (except /health and OPTIONS); supports Bearer and x-api-key"),
        // ---- NemoChonk Speed8 engine & kernel knobs ----
        detail::mk_bool("NEFON_NEMOCHONK_GRAPH_CACHE", "1",
                        "Enable fixed-size LRU graph caches for NemoChonk M=1, MTP, and Verify graphs"),
        detail::mk_bool("NEFON_NEMOCHONK_INGRAPH_MTP_KV", "1",
                        "Speculatively populate all M MTP KV rows and commit greedy verify state inside verify_graph_cache_[M] (default 1)"),
        detail::mk_bool("NEFON_NEMOCHONK_SKIP_MTP_ROW0", "1",
                        "Skip redundant MTP-KV row 0 populate when already computed by draft step 0 (default 1)"),
        detail::mk_bool("NEFON_TWO_STAGE_ARGMAX", "1",
                        "Use two-stage 64-chunk parallel argmax for M<=7 and V>=4096 (default 1)"),
        detail::mk_bool("NEFON_NEMOCHONK_EVICT_PLANNER", "1",
                        "Enable cost-based multi-source EVICT draft planner with k=0 baseline (default 1)"),
        detail::mk_int("NEFON_NEMOCHONK_VOCAB_EMA_STRIDE", "4", 0, 1024,
                       "Throttle draft-shortlist vocab_softmax_ema_f32 to every N verify rounds (0/1=every round)"),
        detail::mk_int("NEFON_NEMOCHONK_MOE_SUPER_BATCH", "1024", 0, 16384,
                       "EXL3 prefill MoE super-batch width (0=disabled, max 8192; steps down 8192/6144/4096/2048/1024 to fit VRAM)"),
        detail::mk_bool("NEFON_GDP_DECODE_FUSED", "1",
                        "Fuse GDP conv1d+gates+recurrence+zgate+o_norm into 1 kernel for M<=8"),
        detail::mk_bool("NEFON_GDP_CONV1D_2D", "1",
                        "Enable 2D-parallel GDP conv1d_silu_k4 prefill kernel for M>8"),
        detail::mk_bool("NEFON_GDP_PREFILL_C8", "0",
                        "Opt-in CHUNK=8 2-row/thread GDP-H3 prefill kernel for A/B benchmarking"),
        detail::mk_bool("NEFON_GDP_WY_PREFILL", "0",
                        "Opt-in pure-FP32 chunkwise WY (BT=16) GDP-H3 prefill kernel"),
        detail::mk_bool("NEFON_ROUTER_TOPK_W32", "1",
                        "Single-warp E<=512 router top-K fast path (default 1, 0 = 256-thread kernel)"),
        detail::mk_bool("NEFON_BF16_DIRECT_SMALL_N", "1",
                        "Enable direct f32 x bf16 small-N (N<=128) prefill kernel"),
        // ---- DSA indexer & MQA knobs ----
        detail::mk_bool("NEFON_DSA_IDX_SYNC", "0",
                        "Force stream sync before DSA indexer scoring (default 1 on Windows, M>=9 on WSL2/DXG, 0 on native Linux KFD)"),
        detail::mk_bool("NEFON_DSA_IDX_SYNC_EACH_CHUNK", "0",
                        "WSL2/DXG: drain the stream before every DSA scorer chunk (old behaviour) instead of once per layer and micro-batch"),
        detail::mk_bool("NEFON_DSA_IDX_MT4", "0",
                        "Score 33..64 DSA rows with the MAX_MT=4 WMMA kernel (spills VGPRs) instead of two 32-row tiles"),
        detail::mk_bool("NEFON_DSA_IDX_SPLIT_HIST", "0",
                        "Build the DSA top-k histogram in a separate LDS pass (A/B against the fused global-atomic version)"),
        detail::mk_int("NEFON_PREFIX_DISK_QUEUE_MIB", "256", 0, 8192,
                       "Byte cap (MiB) for deferred background PrefixDiskSpill write-through queue (0=minimal 6-entry)"),
        detail::mk_str("NEFON_EFFORT_SWITCH_MODE", "exact", nullptr,
                       "Mid-chat effort switching mode: exact (default), append (cache-preserving), cap, or hybrid"),
        detail::mk_int("NEFON_EFFORT_MAX_TO_HIGH_CAP", "4096", 1, 65536,
                       "Fixed think-token cap when lowering max -> high in cap/hybrid effort mode"),
        detail::mk_bool("NEFON_DISABLE_SESSION_PARKING", "0",
                        "Disable ResidentMap + 4x ParkedSession guest isolation and fall back to COLD prefix ring"),
        detail::mk_str("NEFON_LORA_PINNED", "", nullptr,
                       "Server-level pinned runtime LoRA adapter inherited by untagged requests (--lora-pinned)"),
        detail::mk_bool("NEFON_DSA_IDX_TILED", "1",
                        "Enable tiled-16 DSA indexer score kernel for M>8"),
        detail::mk_bool("NEFON_DSA_IDX_WMMA", "1",
                        "Enable WMMA INT4 DSA indexer score kernel for M>8 on HIP"),
        detail::mk_bool("NEFON_DSA_IDX_BF16_FUSED", "1",
                        "Use BF16 score buffer + fused hist11 accumulation in DSA prefill indexer"),
        detail::mk_bool("NEFON_DSA_MQA_WMMA", "1",
                        "Enable WMMA FA2 DSA sparse MQA kernel for M>=16"),
        detail::mk_bool("NEFON_DSA_MQA_COOP_LOAD", "0",
                        "W38: cooperative-load DSA sparse MQA kernel path (default 0 = legacy)"),
        // ---- SNES Studio Console v4 UI & Living Core ----
        detail::mk_bool("NEFON_UI_LIVE_MONITOR", "1",
                        "Capture prompt/reasoning/content text in /api/live-session (0 strips text while keeping telemetry)"),
        detail::mk_str("NEFON_LIVING_CORE_DIR", "data/living_core", nullptr,
                       "Directory containing Living Core JSON status files and pending_action.json queue (--living-core-dir)"),
        detail::mk_bool("NEFON_LIVING_CORE_READONLY", "0",
                        "Disable POST /v1/living-core/* mutation endpoints with HTTP 403 (--living-core-readonly)"),
        detail::mk_bool("NEFON_GUEST_PREEMPT", "0",
                        "Deprecated/disabled pending redesign: mid-decode preemption bypassed safely; high-priority requests use TurnGate::Priority::High queuing (MEGASLOT_GUEST_PREEMPT / NEFON_GUEST_PREEMPT)"),
        // ---- TurboChip v3 predicated multi-step draft graph & MTP micro-profiler ----
        detail::mk_bool("NEFON_TURBOCHIP_V3", "0",
                        "Opt-in TurboChip v3 single-graph multi-step predicated MTP draft with Scalar-L0 early-exit (default 0 = legacy MTP_CHAIN_K path)"),
        detail::mk_bool("NEFON_TURBOCHIP_V3_BELLMAN", "0",
                        "Enable closed-form Bellman cumulative survival gates inside TurboChip v3 (0 = exact host process_draft_pair parity)"),
        detail::mk_float("NEFON_TURBOCHIP_V3_GATE_A", "0.23", 0.0, 1.0,
                         "TurboChip v3 Bellman Gate A pre-verify cumulative survival prune threshold"),
        detail::mk_float("NEFON_TURBOCHIP_V3_GATE_B0", "0.46", 0.0, 1.0,
                         "TurboChip v3 Bellman Gate B base chain-continue threshold (+0.03 per step d)"),
        detail::mk_bool("NEFON_NEMOCHONK_SPEC_ALWAYS_D0", "0",
                        "Never abort MTP draft step d=0 when prob < spec_min (emits d0; still honors spec_chain1/spec_chain2; default 0 = legacy)"),
        detail::mk_bool("NEFON_MTP_PROFILE", "0",
                        "Log per-turn draft/shortlist/verify/kv timing breakdown to stderr"),
        detail::mk_bool("NEFON_DECODE_BUCKET_PROFILE", "0",
                        "W39-3: opt-in 6-bucket decode X-ray profiler (M<=8, graphs off; default 0)"),
        detail::mk_bool("NEFON_MOE_PF_SUBPROF", "0",
                        "W39: opt-in fine-grained MoE prefill sub-bucket profiler (default 0)"),
        detail::mk_int("NEFON_EXL3_MOE_PF_GRP_PAIRS", "0", 0, 32768,
                       "W39: opt-in MoE prefill tiled-group pair cap override (0 = legacy default; 1024..32768)"),
        detail::mk_int("NEFON_MTP_VERIFY_K_MAX", "0", 0, 15,
                       "W38 / W108-G: opt-in single-stream verify K override (0 = legacy; 1..15 => M=K+1<=16)"),
        detail::mk_int("NEFON_VERIFY_K_MAX", "0", 0, 15,
                       "Wave-83 P0 / W108-G: alias for NEFON_MTP_VERIFY_K_MAX single-stream verify K override (0 = auto; 1..15 => M=K+1<=16)"),
        // ---- .mslot hashed GPU-arena fast boot cache ----
        detail::mk_str("NEFON_MSLOT_CACHE", "", nullptr,
                       "Path to .mslot GPU-arena fast-boot cache file or directory (auto-resolves <dir>/megaslot_<fp16hex>.mslot; --mslot-cache)"),
        detail::mk_bool("NEFON_MSLOT_VERIFY", "0",
                        "Verify full .mslot payload BLAKE3-256 checksum on warm load (0 = fast header/metadata/bounds validation, 1 = full payload verify)"),
        detail::mk_int("NEFON_MSLOT_STAGING_MIB", "256", 32, 768,
                       "Total double-buffered pinned host staging budget (MiB) for .mslot disk<->GPU DMA (2 x N/2 MiB)"),
        // ---- Pillar #3: 3-Slot Runtime-LoRA + Hot-Pool + Reserved Token Mask + M1 Engine Flags ----
        detail::mk_str("NEFON_LORA_SLOT0", "", nullptr,
                       "Always-on reversible Slot 0 (OPSDC) runtime LoRA adapter: <dir[:scale]> (--lora-slot0)"),
        detail::mk_str("NEFON_LORA_SLOT1", "", nullptr,
                       "Always-on locked Slot 1 (Living Core delta_t) runtime LoRA adapter: <dir[:scale]> (--lora-slot1)"),
        detail::mk_int("NEFON_LORA_HOTPOOL_MIB", "128", 0, 1024,
                       "VRAM hot-pool budget (MiB) for resident Slot 2 adapters enabling 0 us pointer swap"),
        detail::mk_bool("NEFON_MASK_RESERVED_992_995", "1",
                        "Hard-mask Core v6 reserved Self-SoftCoT token IDs 992..995 to -inf in sampling/argmax when V > 995"),
        detail::mk_bool("NEFON_NO_WEB_UI", "0",
                        "Headless mode: disable /, /ui Web UI HTML routes (404 JSON) while keeping API routes active (--no-web-ui)"),
        detail::mk_str("NEFON_STUDIO_URL", "http://127.0.0.1:4482", nullptr,
                       "Base URL of megaslot-studio for the Web UI STUDIO CHAT link and health probe (--studio-url)"),
        // ---- Long-Context 4M Blueprint (Blocks 1-3) & Multi-Slot / Session-Slots (P2-A/B/C) ----
        detail::mk_bool("NEFON_LORA_COALESCED_MTILED", "1",
                        "Block 1: enable coalesced M-tiled transposed-B HIP Runtime LoRA kernels (default 1)"),
        detail::mk_bool("NEFON_LORA_FUSED_MULTISLOT", "1",
                        "P2-B: enable fused vertical 3-slot Runtime LoRA dispatch (912 -> 304 launches; default 1)"),
        detail::mk_bool("NEFON_LORA_SINGLE_PASS", "0",
                        "Block-1B: opt-in single-launch fused A+B + horizontal QKV Runtime LoRA (default 0; 2-stage P2-B is faster on gfx1100 96 CUs at r=64)"),
        detail::mk_bool("NEFON_LORA_QKV_2STAGE", "1",
                        "Block-1C: enable 2-stage horizontal {wq,wk,wv} + vertical 3-slot LoRA (912 -> 144 launches @ 100% 96-CU occupancy; default 1)"),
        detail::mk_bool("NEFON_DSA_STREAM_INDEX", "1",
                        "Block 2: enable fixed 8 MiB StreamIndex DSA scorer + >599K overflow fix (default 1)"),
        detail::mk_bool("NEFON_DSA_EXACT_UNION_VERIFY", "1",
                        "Block 3A: enable Exact Union Verify M<=11 with bit-exact k=2048 indirect remap (default 1)"),
        detail::mk_bool("NEFON_MTP_TRUNK_SEEDED_UNION", "0",
                        "Block 3B: opt-in Trunk-Seeded MTP candidate union indexing (default 0)"),
        detail::mk_bool("NEFON_DSA_WBALSA", "0",
                        "Block 4A: opt-in W-BALSA certified upper-bound DSA pruning (default 0)"),
        detail::mk_bool("NEFON_DSA_HOMOTHETIC_K", "0",
                        "Block 5A: opt-in homothetic context-scaled DSA top-k schedule (default 0)"),
        detail::mk_bool("NEFON_DSA_LAYER_ALLOC_K", "0",
                        "Block 5A: opt-in per-layer DSA top-k budget allocation (default 0)"),
        detail::mk_bool("NEFON_DSA_RELAY", "0",
                        "Block 5B: opt-in RELAY multi-hop evidence replay for DSA (default 0)"),
        detail::mk_bool("NEFON_DSA_RQBALSA_4M", "0",
                        "Block 6A: opt-in RQ-BALSA 4M+ native DSA index profile (default 0)"),
        detail::mk_bool("NEFON_DSA_RQBALSA18_INPLACE_2M", "0",
                        "Wave-96 T2: opt-in zero-new-VRAM in-place morph of d_dsa_idx_k_hot_ (288 MiB: 524K x 72B INT4 -> 2.0Mi x 18B RqBalsa18 0-FN sketches) at spill (default 0)"),
        detail::mk_bool("NEFON_HOT_SLOTS_INDIRECT", "0",
                        "Block 6A: opt-in 1-level indirect DeviceHotSlotTable across 8 hot slots (default 0)"),
        detail::mk_bool("NEFON_DELTA_SEAM_INJECT", "0",
                        "Block 7A: opt-in Delta-Seam W=32..128 SA-HYPIC anchor injection (default 0)"),
        detail::mk_bool("NEFON_MCARD_ISOLATED_HEAP", "0",
                        "Block 7A: opt-in .mcard disjoint K_card heap isolation (default 0)"),
        detail::mk_str("NEFON_DELTA_SEAM_DIR", "", nullptr,
                       "Wave 4A: allowed root directory confining Delta-Seam kv_block_path and mcard_path reads (empty fails closed)"),
        // ---- Wave-3B / Block-1D / Wave-4A runtime toggles ----
        detail::mk_bool("NEFON_DSA_PAGE_BALSA64", "0",
                        "Wave 3B: opt-in Page-BALSA-64 certified DSA block pruning (default 0)"),
        detail::mk_bool("NEFON_DSA_PAGE_BALSA64_LOG", "0",
                        "Wave 4C: log Page-BALSA-64 refresh and Stage-2 telemetry diagnostics (default 0)"),
        detail::mk_bool("NEFON_DSA_DYNAMIC_POS_TOPK", "0",
                        "Wave 6: opt-in DSA 0-Plateau dynamic positive-support top-K truncation (keeps sinks pos<4, local window seq_len-128, score>0, floored at NEFON_DSA_DYNAMIC_K_MIN; default 0 = 0-ULP no-op)"),
        detail::mk_int("NEFON_DSA_DYNAMIC_K_MIN", "256", 64, 2048,
                       "Wave 6: minimum effective top-K floor when NEFON_DSA_DYNAMIC_POS_TOPK=1 (default 256, range 64..2048)"),
        detail::mk_str("NEFON_DSA_PER_HEAD_ALPHA", "", nullptr,
                       "Wave 4C/6: opt-in named preset ('core_v6_8m') or CSV of 16 or 128 positive per-head alpha_h attention scales for DSA logits when L > 262144 (empty/1.0 = 0-ULP no-op)"),
        detail::mk_str("NEFON_COREV6_AUDIT_DUMP", "", nullptr,
                       "Wave 4C: optional Core-v6 audit dump path or enable switch (empty/0 = off)"),
        detail::mk_bool("NEFON_ALLOW_EXTRAP_CTX", "0",
                        "Wave 4C: opt-in context extrapolation above native max_position_embeddings (up to 8M tokens; default 0)"),
        detail::mk_int("NEFON_HTTP_MAX_PAYLOAD_MIB", "64", 64, 512,
                       "Wave 4C: HTTP server max request payload size in MiB for 1M..8M prompts (default 64, range 64..512)"),
        detail::mk_bool("NEFON_GDP_WY_SHADOW", "0",
                        "Wave 3B: opt-in GDP-H3 chunkwise WY shadow-slot recurrence (default 0)"),
        detail::mk_int("NEFON_GDP_CDER_MODE", "0", 0, 1,
                       "Wave 3B: GDP-H3 CDER mode (0=off, 1=selective slow-head smooth alpha_ref=0.99)"),
        detail::mk_bool("NEFON_GDP_VGPR_FOLD", "0",
                        "Wave 4D: opt-in K3 GDP-Left-Fold 0-LDS VGPR-state HIP kernel for "
                        "MegaSlot Core v6 (gfx1100). Resolved ONCE at init: input preparation "
                        "and lazy-commit semantics are incompatible with the default GDP-H3 "
                        "recurrence path, so toggling requires a restart with fresh state"),
        detail::mk_bool("NEFON_LORA_FUSED_CLAMPED_RELU2", "1",
                        "Block 1D: enable fused clamped-ReLU2 in Runtime LoRA (default 1)"),
        detail::mk_bool("NEFON_LORA_VEC4", "1",
                        "Block 1D: enable vec4 vectorized loads/stores in Runtime LoRA kernels (default 1)"),
        detail::mk_bool("NEFON_MOE_SHEXP_PARALLEL_DAG", "0",
                        "Wave 4A: opt-in parallel DAG overlap for MoE shared expert (default 0)"),
        detail::mk_bool("NEFON_OPDIAG_SHADOW", "0",
                        "P2-A: opt-in 28.875 MiB FP32-base host shadow for 0-ULP-drift OP-Diag EXL3 scale hot-swap (default 0)"),
        detail::mk_str("NEFON_OPDIAG_SLOT0", "", nullptr,
                       "Optional OP-Diag EXL3 scale-shadow delta safetensors for slot 0: <path[:scale]> (0.00 ms/step, 0.00 MiB VRAM; --opdiag-slot0)"),
        detail::mk_str("NEFON_OPDIAG_SLOT1", "", nullptr,
                       "Optional OP-Diag EXL3 scale-shadow delta safetensors for slot 1: <path[:scale]> (0.00 ms/step, 0.00 MiB VRAM; --opdiag-slot1)"),
        detail::mk_str("NEFON_OPDIAG_SLOT2", "", nullptr,
                       "Optional OP-Diag EXL3 scale-shadow delta safetensors for slot 2: <path[:scale]> (0.00 ms/step, 0.00 MiB VRAM; --opdiag-slot2)"),
        detail::mk_bool("NEFON_TOOLWAIT_PREEMPT", "1",
                        "P2-C: keep active 4M primary session hot in DDR5 during tool waits with 0 B eviction (default 1)"),
        detail::mk_int("NEFON_TOOLWAIT_TTL_MS", "30000", 1000, 300000,
                       "P2-C: TOOL_WAIT_HOT crash-safety TTL in milliseconds before parking primary session (default 30000)"),
        detail::mk_bool("NEFON_WARM_CHUNK_PREEMPT", "1",
                        "P2-C: preempt /api/warm cleanly at 512-token chunk boundaries without losing progress (default 1)"),
        detail::mk_int("NEFON_PERSISTENT_MAX_NUDGES", "6", 0, 32,
                       "Maximum continuous persistent-reasoning verification nudges per turn (tool turns capped at 3; default 6)"),
        detail::mk_bool("NEFON_PERSISTENT_CONTENT_ANTI_LOOP", "1",
                        "Legacy alias for NEFON_CONTENT_LOOP_GUARD (default 1; honored when NEFON_CONTENT_LOOP_GUARD is unset)"),
        detail::mk_bool("NEFON_PERSISTENT_TOOL_PEEK", "1",
                        "W106 T6: 1-token peek after [/THINK] on active-tool persistent turns; bypasses verify cue injection when Token +1 is [TOOL_CALLS] (optional 1-token ASCII whitespace allowed; default 1)"),
        // ---- W5-LoopFix: universal content loop guard & tool-call stream flood guard ----
        detail::mk_bool("NEFON_CONTENT_LOOP_GUARD", "1",
                        "Universal content-phase anti-loop guard across all effort tiers (none/low/high/max/persist; default 1)"),
        detail::mk_int("NEFON_MAX_TOOL_CALLS_PER_TURN", "16", 1, 64,
                       "Maximum completed [TOOL_CALLS] blocks allowed in a single generation turn (default 16, clamped [1, 64])"),
        detail::mk_int("NEFON_MAX_IDENTICAL_TOOL_CALLS", "3", 2, 16,
                       "Stop cleanly at the balanced close of the N-th identical [TOOL_CALLS] block in one turn (default 3, clamped [2, 16])"),
        // ---- W106 T12: multi-agent SSE queue keepalive & whitespace-normalized loop breaker ----
        detail::mk_int("NEFON_SSE_QUEUE_KEEPALIVE_S", "15", 0, 300,
                       "W106 T12: interval in seconds for SSE ': queued\\n\\n' heartbeats while a streaming request waits in queue or prefill (0 disables; default 15, clamped [0, 300])"),
        detail::mk_bool("NEFON_CONTENT_LOOP_WS_NORM", "1",
                        "W106 T12: whitespace-normalized repeating-cycle hard loop-breaker for answer and tool-call phases (catches growing-indent loops; default 1)"),
        detail::mk_bool("NEFON_CONTENT_LOOP_MUTATED_SUFFIX", "1",
                        "W109: mutated-suffix hard loop-breaker for answer and tool-call phases (1..3-token lexical motif x16 streak, or <8% lexical 4-gram diversity over the last 1024 tokens after 512; default 1)"),
        // ---- Wave-118 Track C: [THINK] loop hard-close escalation + think safety cap ----
        detail::mk_bool("NEFON_THINK_LOOP_HARDCLOSE", "1",
                        "W118-C: [THINK] hard-close escalation (spectral_anchor at most once per turn, any re-trigger or >=256-token post-anchor ordinal continuation forces [/THINK]; 1..3-token motif x16 and 64..1024-token verbatim long-period loops force [/THINK] / hard-abort content; 0 restores pre-W118 semantics; default 1)"),
        detail::mk_int("NEFON_THINK_SAFETY_MAX_TOKENS", "16384", 0, 16777216,
                       "W118-C: per-request [THINK] token safety cap for low/medium/high/max/xhigh; cleanly force-closes [/THINK] when reached (0 disables; any finite think budget > 0 from the request or /api/config takes precedence; default 16384)"),
        detail::mk_int("NEFON_THINK_SAFETY_MAX_TOKENS_PERSISTENT", "32768", 0, 16777216,
                       "W118-C: [THINK] token safety cap for persistent requests (0 disables; default 32768)"),
        // ---- Wave-136-D: CONTRACT_13 Conformal Joint Think-Stopper (default OFF, 0 B VRAM) ----
        detail::mk_bool("NEFON_CONFORMAL_THINK_STOP", "0",
                        "W136-D: opt-in CONTRACT_13 conformal joint think-stopper (joint entropy+draft_accept+SpecSplice repeat ring window; entropy_only is hard-killed). Default 0 = bit-identical legacy think handling"),
        detail::mk_int("NEFON_CONFORMAL_THINK_FLOOR_NORMAL", "64", 0, 65536,
                       "W136-D: minimum think tokens before normal-tier conformal stop/ramp may fire (default 64, clamped [0, 65536])"),
        detail::mk_int("NEFON_CONFORMAL_THINK_FLOOR_HARD", "256", 0, 65536,
                       "W136-D: minimum think tokens before hard-tier conformal stop/ramp may fire (default 256, clamped [0, 65536]); extreme repeat >=0.70 may bypass floor"),
        // ---- W5-PersistV3: cue-free persistent mode + think-exit telemetry ----
        detail::mk_bool("NEFON_PERSIST_V3", "0",
                        "W5-PersistV3: cue-free persistent mode (zero verification cue tokens injected; deadline, loop guard, flood guard and telemetry stay active; default 0)"),
        detail::mk_float("NEFON_PERSIST_EXIT_LAMBDA", "0.0", 0.0, 1.0,
                         "W5-PersistV3 think-exit threshold lambda in [0,1]; 0.0 = shadow telemetry only (never forces think close; default 0.0)"),
        // ---- W14-1 Fast-Apply file-buffer drafter opt-in ----
        detail::mk_bool("NEFON_FAST_APPLY_DRAFT", "0",
                        "W14-1: opt-in Fast-Apply file-buffer drafter + unified lossless multi-source speculative scheduler (default 0)"),
        // ---- W4D-4 tombstone-journal HTTP bridge opt-in ----
        detail::mk_str("NEFON_TOMBSTONE_JOURNAL", "0", nullptr,
                       "Opt-in tombstone-journal HTTP bridge (W4D-4): 0/off/false/no/empty = disabled (zero overhead); 1/on/true/yes = enabled in-memory; any other value = enabled with that directory as snapshot_path (load_on_init + persist_on_close)"),
        // ---- Wave-7E: INT8 LoRA & InfGram 4KiB drafter opt-in switches ----
        detail::mk_bool("NEFON_LORA_PREFER_INT8", "0",
                        "W7-5: prefer adapter_model.int8.safetensors over BF16 when both exist in an adapter directory (default 0)"),
        detail::mk_bool("NEFON_LORA_INT8_DEVICE", "0",
                        "W7-16: keep nemochonk_lora_int8_v1 weights packed in compact INT8+FP16 Int8Payload without FP32 expansion (default 0)"),
        detail::mk_bool("NEFON_INFGRAM_DRAFTER", "0",
                        "W7-15: opt-in InfGram 4KiB continuation-page + Fixed-Share(1/T) server shadow drafter & /api/infgram/ingest (default 0)"),
        // ---- W7-21: Adaptive MTP draft length K*(alpha) opt-in ----
        detail::mk_bool("NEFON_MTP_ADAPTIVE_K", "0",
                        "W7-21: opt-in adaptive MTP draft length K*(alpha) controller calibrated to Core-v6 MoE expert-union scaling gamma=0.7325 (default 0 = disabled)"),
        // ---- Wave-8A/8B: Core-v7 lm_head 6/5/4 & PF-1/PF-3 Prefill Turbos ----
        detail::mk_str("NEFON_LM_HEAD_TIERED_654_PATH", "", nullptr,
                       "Explicit M654 lm_head file (.m654 or .safetensors) for NEFON_LM_HEAD_TIERED_654=1; empty = search output_654.m654, companion/lm_head_tiered_654.safetensors, lm_head_tiered_654.safetensors in the model dir"),
        detail::mk_bool("NEFON_LM_HEAD_TIERED_654", "0",
                        "W8-1: opt-in Tiered 6/5/4 lm_head runtime loader (-53.44 MiB VRAM vs 6.0 bpw; default 0)"),
        detail::mk_bool("NEFON_LM_HEAD_TIERED_854", "0",
                        "Wave-88 T1: opt-in Tiered 8/5/4 lm_head support (tier0_bits=8 aligned to draft_head_16k; default 0)"),
        detail::mk_bool("NEFON_MTP_DIAGSPLIT_ENABLE", "0",
                        "Wave-88 T1: opt-in MTP-DiagSplit diagonal skip y += d_h * h_norm on mtp_linear [3072, 6144] (default 0)"),
        detail::mk_str("NEFON_MTP_DIAGSPLIT_PATH", "", nullptr,
                       "Wave-88 T1: explicit safetensors path containing mtp_linear.diag_h (F16/BF16/F32 [H]) when NEFON_MTP_DIAGSPLIT_ENABLE=1"),
        detail::mk_bool("NEFON_SHEXP_HOIST", "1",
                        "W8-8 (PF-1 GO #2): hoist shexp_w1/w2 + routed_up from 2x512 to 1xM_wide=1024 reusing d_shared_big_ (+0 MiB VRAM; default 1)"),
        detail::mk_bool("NEFON_PREFILL_HOIST_ROUTED_DOWN", "1",
                        "Run MoE routed_down + gate + router top-k once per two prefill micro-batches (no LoRA/decensor; default 1)"),
        detail::mk_bool("NEFON_DECODE_FP8_MULTI", "1",
                        "Fuse small BF16/FP8 projections (gate, GDP decay/beta, indexer key, MTP) and DSA wk+wv in decode (default 1)"),
        detail::mk_bool("NEFON_DECODE_F23_FUSION", "0",
                        "W36-4: opt-in F2 multi-output decode GEMV (M=2..8) and F3 fused DSA indexer Q prologue (M<=8); default 0"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_STRIP_BAL", "0",
                        "Balanced strip scheduling in EXL3 MoE prefill (default 0)"),
        detail::mk_bool("NEFON_DISABLE_SUPERBATCH_KV_PREFETCH_FIX", "0",
                        "W8-8 (PF-3): escape hatch to disable cross-layer host-KV prefetch across wide MoE superbatches (default 0)"),
        detail::mk_bool("NEFON_MOE_PF_LEGACY_MODE", "0",
                        "W8-6 (PF-1 GO #1): escape hatch to revert EXL3 MoE prefill to legacy 10-case switch / SW_SLOTS=1 path (default 0)"),
        // ---- Wave-9: PF-9 D1 2-Pass Coarse-to-Fine Prefill (opt-in, default 0) ----
        detail::mk_bool("NEFON_2PASS_PREFILL", "0",
                        "W9-2 (PF-9 D1): opt-in 2-pass coarse-to-fine BM25 + DF-filtered 3-hop prefill compression with fail-closed fallback (default 0 = 0% overhead/change)"),
        detail::mk_int("NEFON_2PASS_BUDGET_TOKENS", "65536", 8192, 262144,
                       "W9-2 (PF-9 D1): target prompt token budget above which NEFON_2PASS_PREFILL=1 engages (default 65536, range [8192, 262144])"),
        // ---- Waves 10-12: MTP chain, WY WMMA, DSA CPU/SID/sync, Router-Thermo, mslot v3, boot & MoE ----
        detail::mk_int("NEFON_MTP_CHAIN_K", "1", 0, 6,
                       "MTP draft steps per chained graph (default 1; 0 = up to 3, all when spec_min <= 0; NEFON_MTP_CHAIN_AUTO=1 = min(6, max_spec_k))"),
        detail::mk_bool("NEFON_GDP_WY_WMMA_C16", "0",
                        "W8-10: opt-in Split-FP16-3 Block-WY WMMA C*=16 GDP-H3 prefill kernel for M>=32, M%16==0 (default 0)"),
        detail::mk_bool("NEFON_GDP_WY_AFFINE_SCAN", "0",
                        "Sprint-3A: opt-in GDP-H3 C16 affine prefix scan for WY WMMA calls with M>4096 (default 0)"),
        detail::mk_bool("NEFON_DSA_KEY_OUTER", "0",
                        "Opt-in key-outer tiled DSA StreamIndex prefill scorer (default 0)"),
        detail::mk_bool("NEFON_DSA_IDX_CPU_AVX512", "0",
                        "Wire A: opt-in AVX-512 0-FN SID-Cache CPU co-processor DSA indexer (default 0)"),
        detail::mk_int("NEFON_DSA_IDX_CPU_THREADS", "16", 1, 128,
                       "Wire A: worker thread count for NEFON_DSA_IDX_CPU_AVX512 (default 16, clamped [1, 128])"),
        detail::mk_int("NEFON_DSA_IDX_CPU_MIN_POS", "131072", 256, 8388608,
                       "Wire A: minimum token position to engage NEFON_DSA_IDX_CPU_AVX512 (default 131072, min 256)"),
        detail::mk_bool("NEFON_DSA_MQA_CPU_AVX512", "0",
                        "W14-1/W14-4: opt-in AVX-512 EDEN-K4V2 CPU sparse MQA (auto-ON when NEFON_LONGCTX_PAGEABLE_8M=1 at max_seq > 1M; default 0)"),
        detail::mk_bool("NEFON_DSA_SID_GPU", "0",
                        "Wire B: opt-in live GPU SID-Cache 2-stage 0-FN block-skip DSA indexer (default 0)"),
        detail::mk_str("NEFON_ROUTER_THERMO_PATH", "", nullptr,
                       "Wire C: optional MoE Router-Thermo boot-time folding overlay safetensors path (empty = off)"),
        detail::mk_bool("NEFON_MSLOT_V3_LORA", "0",
                        "Wire D: opt-in .mslot v3 3-LoRA identity-fingerprinted fast boot (default 0)"),
        detail::mk_bool("NEFON_LONGCTX_PAGEABLE_8M", "0",
                        "R12-2: opt-in pageable host KV/indexer router for max_seq > 1M up to 8M tokens (default 0)"),
        detail::mk_bool("NEFON_INFGRAM_LIVE_DRAFT", "0",
                        "R11-3: opt-in live InfGram drafting when CLM misses (default 0 = shadow-only telemetry)"),
        detail::mk_bool("NEFON_DP_MTP_TREE", "0",
                        "W11-3: opt-in DP-MTP Tree speculative policy (zero extra VRAM; default 0)"),
        detail::mk_bool("NEFON_LOADER_ASYNC_H2D", "1",
                        "Async H2D staging in safetensors loader (default 1; set 0 to force sync)"),
        detail::mk_bool("NEFON_SPILL_FAST_INIT", "1",
                        "Parallel header pread() scan during PrefixDiskSpill startup (default 1; set 0 for sequential)"),
        detail::mk_bool("NEFON_MOE_EXL3_ROCB_G8", "0",
                        "R10-1: opt-in hybrid MoE G=8 fused EXL3 dequant + hipblasGemmStridedBatchedEx (default 0)"),
        detail::mk_int("NEFON_MOE_EXL3_ROCB_MSTAR", "128", 1, 4096,
                       "R10-1: hot-expert token crossover M* for NEFON_MOE_EXL3_ROCB_G8 (default 128, clamped [1, 4096])"),
        detail::mk_bool("NEFON_MOE_EXL3_HIPBLASLT", "1",
                        "W10-1: allow hipBLASLt strided batched HH_HH inside ROCB_G8 MoE path (default 1; set 0 for rocBLAS)"),
        detail::mk_bool("NEFON_MOE_OPUS_K1_WMMA", "0",
                        "W15-2: opt-in Opus 5.6 K1 single-pass fused EXL3-to-WMMA MoE prefill with W2 2^-3/2^6 overflow guard (default 0)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_SCAN", "0",
                        "W15-1: opt-in Opus 5.6 K2 INT4-WMMA DSA prefill scan + warm-threshold candidate filter (default 0)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_TWOSTAGE", "1",
                        "Two-stage Opus-K2 DSA scan when NEFON_DSA_OPUS_K2_SCAN=1 (default 1, 0 = single stage)"),
        detail::mk_int("NEFON_DSA_OPUS_K2_QBITS", "12", 8, 12,
                       "W15-1: query quantization bits for NEFON_DSA_OPUS_K2_SCAN (8 = 122.9 TOPS fast, 12 = 81.9 TOPS exact; default 12)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_STRICT_FALLBACK", "0",
                        "W16-2: sync-check K2 candidate overflow to retry dense scan instead of zero-sync row rescue (default 0)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_WARM_TAU", "0",
                        "W16-2: opt-in K2 warm-tau candidate-only Top-K path (default 0 = K2 dense INT4-WMMA + hist11)"),
        detail::mk_int("NEFON_DSA_OPUS_K2_RECENT_MULT", "1", 1, 8,
                       "W16-2: recent causal window multiplier for cold-tile warm-tau seeding in K2 candidate Top-K (default 1)"),
        detail::mk_bool("NEFON_OPUS_K3_FUSED_WHT", "0",
                        "W15-3: opt-in Opus 5.6 K3 fused Wide-Residual + RMSNorm + suh + WHT-128 prefill kernel (default 0)"),
        detail::mk_bool("NEFON_EXL3_BIAS_FREE", "1",
                        "Bias-free integer EXL3 tile decoding in dense prefill GEMMs (default 1; 0 = legacy decode)"),
        detail::mk_bool("NEFON_EXL3_DEQUANT_BIAS_FREE", "1",
                        "Bias-free decoding in EXL3 full-matrix dequant (unset follows NEFON_EXL3_BIAS_FREE)"),
        detail::mk_bool("NEFON_BF16_WMMA_PREFILL", "1",
                        "WMMA kernel for BF16 prefill GEMMs on gfx1100 (default 1; 0 = scalar path)"),
        detail::mk_str("NEFON_BF16_WMMA_SPLIT_X", "", nullptr,
                       "Force X-splitting in the BF16 WMMA prefill kernel on (1) or off (0); unset = per-call default"),
        detail::mk_bool("NEFON_EXL3_MOE_BIAS_FREE", "1",
                        "Bias-free EXL3 decoding in WMMA MoE prefill (default 1 on gfx11, 0 elsewhere)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_TM128", "1",
                        "128-row expert tiles in WMMA MoE prefill for M >= 1024 (default 1 on gfx11, 0 elsewhere)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_PARTIALS_F16", "1",
                        "FP16 W2 partials for tiled-group MoE prefill (default 1 on gfx11, 0 elsewhere)"),
        detail::mk_str("NEFON_MOE_PREFILL_TILED_GROUPS", "", nullptr,
                       "Tiled-group MoE prefill: unset = auto (M >= 2048 and untiled does not fit), 1 = whenever untiled does not fit, 0 = off"),
        detail::mk_int("NEFON_EXL3_PF_MAX_GRP_PAIRS", "8448", 1024, 16384,
                       "Expert-pair cap per group in tiled-group MoE prefill"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_BM256", "0",
                        "BM=256 double-buffered MoE prefill kernels for large expert tiles (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_ATOMIC_Y", "0",
                        "Tiled-group W2 adds into y atomically instead of writing partials (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_NT_PARTIALS", "1",
                        "Wave-20: non-temporal glc+slc+dlc stores for write-only MoE prefill d_partials (default 1)"),
        detail::mk_int("NEFON_EXL3_MOE_PF_SPLIT_BM", "0", 0, 3,
                       "Wave-20: dedicated BM=64/BM=128 split MoE prefill kernels (0=off, 1=W1, 2=W2, 3=both; default 0)"),
        detail::mk_bool("NEFON_GPU_TOPK_LOGPROBS", "1",
                        "Wave-21: extract top-k logprobs on the GPU (176 B/row) instead of copying full verify logits (default 1)"),
        detail::mk_bool("NEFON_SAMPLED_INGRAPH_WY", "1",
                        "Wave-21: run the sampler and GDP-WY commit inside the verify graph for sampled MTP rounds without penalties/bias (default 1)"),
        detail::mk_bool("NEFON_LM_HEAD_654_DRAFT_TOP6", "1",
                        "Wave-21: MTP drafts use only the Tier-6 hot-vocab rows of the M654 lm_head (needs NEFON_LM_HEAD_TIERED_654=1; default 1)"),
        detail::mk_bool("NEFON_DSA_MQA_H32", "1",
                        "Wave-20: 32-head KV-sharing EDEN-K4V2 sparse MQA kernel for 2x fewer random KV reads (default 1)"),
        detail::mk_int("NEFON_DSA_MQA_WMMA_MIN_M", "16", 1, 64,
                       "Wave-22/23: minimum M to route EDEN-K4V2 sparse MQA to Split-K 32-head WMMA FA2 (default 16, clamped [1, 64])"),
        detail::mk_bool("NEFON_EXL3_SHEXP_BM128", "0",
                        "BM=128 for shexp_w1-shaped 5-bit layers when the BM=256 grid leaves WGPs idle (default 0)"),
        detail::mk_bool("NEFON_EXL3_HIP_SK_1WAVE", "1",
                        "BM=256 Split-K=2 EXL3 prefill GEMM sized to fill all WGPs in one wave (default 1)"),
        detail::mk_bool("NEFON_GDP_WY_PAR_SCAN", "1",
                        "Two-pass parallel scan in GDP-WY stage 2+3 for M >= 512 (default 1)"),
        detail::mk_bool("NEFON_LORA_FUSED_RELU2_WHT", "1",
                        "Fuse w1 LoRA stage 2 + clamped ReLU2 + w2 WHT-128 input rotation in prefill (default 1)"),
        detail::mk_bool("NEFON_OPUS_K3_DUAL_READ", "1",
                        "With NEFON_OPUS_K3_FUSED_WHT: one stream pass for both MoE-block reads and for dense write + read (default 1)"),
        detail::mk_bool("NEFON_DSA_K2_WIDE_SCRATCH", "1",
                        "Give the DSA prefill scorer the free space around its score buffer for fewer key sweeps (default 1)"),
        detail::mk_bool("NEFON_DRAFT_HEAD_16K", "0",
                        "Reduced 16K-token draft head (default 0)"),
        detail::mk_str("NEFON_DRAFT_HEAD_16K_PATH", "", nullptr,
                       "Optional path to Core v7 16K L3-resident draft head (.safetensors or .dh16); "
                       "empty auto-checks <model_dir>/{companion/,}draft_head_16k.{safetensors,dh16}"),
        detail::mk_bool("NEFON_LORA_PREFILL_WMMA", "1",
                        "W15-6: hardware FP16 WMMA 3-LoRA prefill kernel replacing scalar FP32 SIMT loop (default 1; set 0 to force legacy SIMT)"),
        detail::mk_int("NEFON_EXL3_M5_W2_SHIFT", "0", 0, 8,
                       "W15-6: Opus 5.6 Top-12 #2 power-of-2 shift for W2 FP16 overflow protection in HF_EXL3_CUBLAS=5 (0 = off, 6 = 2^-3/2^6)"),
        detail::mk_bool("NEFON_LOADER_PREFETCH_SHARDS", "0",
                        "W15-7: async background sequential POSIX_FADV_SEQUENTIAL + WILLNEED shard prefetcher during boot (default 0)"),
        detail::mk_bool("NEFON_EXL3_DISABLE_BIAS_FREE", "0",
                        "W15-4: escape hatch to disable Opus 5.6 bias-free integer-only EXL3 tile decoding (default 0)"),
        detail::mk_bool("NEFON_MOE_FAST_BOOT_H2D", "1",
                        "W13-1: batched async pinned H2D MoE expert upload at boot (default 1; set 0 for legacy sync)"),
        detail::mk_bool("NEFON_OPDIAG_FAST_D2H", "1",
                        "W13-1: batched GPU gather + 1 bulk async D2H/layer for OpDiag shadow capture (default 1; set 0 for legacy sync)"),
        detail::mk_bool("NEFON_MOE_TWOBUCKET", "0",
                        "W13-1: opt-in alias for NEFON_EXL3_MOE_TWOBUCKET on HIP (default 0)"),
        detail::mk_bool("NEFON_MOE_W2_FUSED_SK", "0",
                        "W13-1: opt-in alias for NEFON_EXL3_MOE_W2_FUSED_SK on HIP (default 0)"),
        detail::mk_bool("NEFON_CLM_COLD_FAST_ATTACH", "0",
                        "W13-3B: opt-in fast sampled validation on cold Tier-2 .clm attach instead of full 303MB FNV-1a scan (default 0)"),
        detail::mk_bool("NEFON_DSA_PREFILL_NOSYNC", "0",
                        "W13-2: opt-in skip of prefill maybe_sync_dsa_idx_amd when dsa_kv_is_host && !dsa_idx_is_host (default 0)"),
        detail::mk_bool("NEFON_PREFILL_CHUNK_GRAPH", "0",
                        "W14-2 (R14-4): opt-in cached HIP graph capture/replay for position-independent contiguous GDP-H3 + MoE/Dense prefill segments between DSA layers (default 0)"),
        // ---- Wave-19: B=4..8 shared-prefix continuous batching & .mslot page-cache warm-up ----
        detail::mk_int("NEFON_NEMOCHONK_MAX_BATCH", "1", 1, 8,
                       "Wave-19: max concurrent shared-prefix batch decode slots (default 1 = untouched single-stream, clamp [1, 8])"),
        detail::mk_int("NEFON_BATCH_SUFFIX_CAP", "4096", 256, 32768,
                       "Wave-19: per-slot suffix KV/indexer row capacity when max_batch_slots > 1 (default 4096, clamp [256, 32768])"),
        detail::mk_bool("NEFON_BATCH_SLAB_MODE", "0",
                        "Wave-48A: partition KV/idx pool into B disjoint 256-aligned per-slot slabs (P=0, zero suffix-append; default 0)"),
        detail::mk_int("NEFON_BATCH_SLAB_CAP", "0", 0, 8388608,
                       "Wave-48A: per-slot slab token capacity when NEFON_BATCH_SLAB_MODE=1 (0 = max_seq_len / max_batch_slots, aligned up to 256)"),
        detail::mk_bool("NEFON_BATCH_EXACT_SUFFIX_MERGE", "0",
                        "Wave-48A: exact segmented Top-K merge for non-slab P>0 batch cohorts (fixes P=3000 S=1->1537 and S=513 early drop; default 0)"),
        detail::mk_int("NEFON_BATCH_COALESCE_MS", "0", 0, 20,
                       "Wave-19: HTTP micro-batch coalescing window in ms for shared-prefix requests (default 0, clamp [0, 20])"),
        detail::mk_bool("NEFON_MSLOT_PAGECACHE_WARMUP", "1",
                        "Wave-19: opt-out background POSIX_FADV_WILLNEED warm-up for .mslot page cache after save/cold load (default 1)"),
        // ---- Wave-23: GDP-H3 prefill v2, BF16 pair WMMA, batch-MTP & pageable tiled gather ----
        detail::mk_bool("NEFON_GDP_PREFILL_V2", "0",
                        "Wave-23: opt-in DV_SPLITS=8 + coalesced float4 + fused gates GDP-H3 prefill kernel (default 0; bisect showed c16 faster on gfx1100)"),
        detail::mk_bool("NEFON_BF16_PAIR_WMMA", "1",
                        "Wave-23: split-x BF16 WMMA for small-N pair projections such as gdp_w_decay/beta (default 1)"),
        detail::mk_bool("NEFON_BATCH_MTP_DIG_GRAPH", "0",
                        "Capture isolated Batch-MTP DIG chains with device-side ring advancement (up to four slots)"),
        detail::mk_bool("NEFON_BATCH_MTP_GRAPHS", "1",
                        "Run Batch-MTP draft chains and packed verify rounds as captured GPU graphs with one host sync each (default 1, 0 = eager path)"),
        detail::mk_int("NEFON_BATCH_MTP_K", "0", 0, 4,
                       "Batch MTP steps (default 0, legacy cap 3). Ragged K4 promotes requests 2..4 for B=2..4."),
        detail::mk_bool("NEFON_BATCH_MTP_ISOLATED", "0",
                        "Wave-82 B3: fail-closed per-slot Batch-MTP/DIG-MTP state isolation, wrap-safe ring cursors, staggered EOS reset, and no silent K reduction (default 0)"),
        detail::mk_bool("NEFON_B4_PREFILL_SUPERBATCH", "0",
                        "W124: slot-aware wide prefix prefill and effort-aware V4 tail"),
        detail::mk_bool("NEFON_B4_SB_SHORT_RANGE_256", "0",
                        "W126: allow full 256-row prefix tiles at arbitrary slot offsets"),
        detail::mk_bool("NEFON_B4_SB_DUAL_FUSE_OUT", "0",
                        "W126: preserve both GDP microbatch reads during slot prefill"),
        detail::mk_bool("NEFON_B4_PREFILL_INTERLEAVE_ADAPTIVE", "0",
                        "W126: checkpoint idle interleaved prefill every 4096 rows, cap busy slices at 2048"),
        detail::mk_bool("NEFON_B4_PREFILL_INTERLEAVE", "0",
                        "W124: yield to decoding siblings between slot prefill slices"),
        detail::mk_int("NEFON_B4_PREFILL_INTERLEAVE_TOKENS", "2048", 256, 262144,
                       "W124: maximum slice size, rounded down to a 256-token boundary"),
        detail::mk_bool("NEFON_B4_SLOT_PREFIX_CACHE", "0",
                        "Reuse aligned RAM and disk prefix checkpoints in disjoint batch slots"),
        detail::mk_bool("NEFON_B4_MTP_SLOT_RING_PREFILL", "1",
                        "W110-C: route the isolated-DIG slot prefill MTP KV/IdxK populate into the slot's ring slice and seed the post-prefill MTP cursor at the prompt tail so Batch-MTP drafts attend the prompt context (default 1; 0 restores context-free drafting)"),
        detail::mk_bool("NEFON_PAGEABLE_TILED_GATHER", "1",
                        "Wave-23: zero-VRAM tiled union sparse-gather for 8M 128K+ prefill (default 1)"),
        // ---- Wave-29: StrideKV / StrideMTP-ZeroPCIe, CG-ASS, DeepConf-CB4, decode graph & gdp_4out ----
        detail::mk_int("NEFON_DSA_STRIDE_KV", "0", 0, 16,
                       "Wave-29: StrideKV periodic DSA anchor reuse stride s (0=off, 2..16=stride s, clamped [0, 16])"),
        detail::mk_float("NEFON_DSA_STRIDE_COS_TAU", "0.88", -1.0, 1.0,
                         "Wave-29: StrideKV cosine-drift force-refresh threshold on pooled query qbar (default 0.88; <= -1 disables drift guard & host sync)"),
        detail::mk_bool("NEFON_CG_ASS_ENABLE", "0",
                        "Wave-29: CG-ASS whole-row dead-lane gating for fixed-M graphed Batch-MTP verify (default 0)"),
        detail::mk_float("NEFON_CG_ASS_BATCH_SKIP_TAU", "0.45", 0.0, 1.0,
                         "Wave-29B: CG-ASS batch-level adaptive skip-spec EMA threshold for sampled B>=2 batches (0=disable, default 0.45)"),
        detail::mk_bool("NEFON_DEEPCONF_ENABLE", "0",
                        "Wave-29: DeepConf-CB4 confidence scoring/pruning integration (default 0)"),
        detail::mk_bool("NEFON_DECODE_BLOCK_GRAPH_FUSE", "0",
                        "Wave-29: fuse per-block M=1 decode HIP graphs 3->1 (default 0)"),
        detail::mk_bool("NEFON_GDP_4OUT_REV_TILEM", "1",
                        "Wave-29: bit-exact gdp_4out reverse tile-M scheduling to fix producer/consumer L2 inversion (default 1)"),
        // ---- Wave-29B: Q-FOLD-EXACT, MALL-pinned MoE, CG-ASS tuning, Online Draft-TTT, EG-Looper, 8M L3 Hub ----
        detail::mk_bool("NEFON_DSA_QFOLD_SCAN", "0",
                        "Wave-29B: opt-in W28-5 Q-FOLD-EXACT 4->1 linear pre-screen + bit-exact Q12 Stage-2 DSA indexer (default 0)"),
        detail::mk_int("NEFON_DSA_QFOLD_TOPK_B", "4096", 2048, 8192,
                       "Wave-29B: Q-FOLD-EXACT Stage-1 candidate budget B per query row (default 4096, clamp [2048, 8192])"),
        detail::mk_int("NEFON_DSA_QFOLD_MIN_K", "8192", 0, 16777216,
                       "Wave-29B: minimum key count n_keys to engage Q-FOLD-EXACT Stage-1 screen (default 8192)"),
        detail::mk_float("NEFON_DSA_QFOLD_MIN_RHO", "0.65", 0.0, 1.0,
                         "Wave-29B: block-granular head alignment threshold rho for Q-FOLD-EXACT (<=0 skips gate; default 0.65)"),
        detail::mk_int("NEFON_DSA_MQA_QGROUP", "0", 0, 4,
                       "Wave-30: opt-in lossless query-group union sparse MQA K4V2 prefill kernel (0=off, 2|4=group size)"),
        detail::mk_bool("NEFON_EXL3_MOE_MALL_CAP", "0",
                        "Wave-29B: pin EXL3 MoE prefill a1_rot tiled groups to <=32 MiB (4096 pairs) inside 96 MiB MALL with NT weights (default 0)"),
        detail::mk_int("NEFON_EXL3_MOE_PF_MAX_GRP_PAIRS", "8448", 1024, 8448,
                       "Wave-29B: explicit cap on routed pairs per tiled EXL3 MoE prefill group (default 8448, clamp [1024, 8448])"),
        detail::mk_int("NEFON_EXL3_MOE_PF_HOT_MIN_PAIRS", "129", 128, 256,
                       "Wave-30: minimum pairs/expert to route into BM=256 hot-tier bucket when NEFON_EXL3_MOE_PF_BM256=1 (default 129, clamp [128, 256])"),
        detail::mk_float("NEFON_CG_ASS_TAU_MOE", "0.35", -1.0, 2.0,
                         "Wave-29B: CG-ASS marginal-utility draft threshold tau_MoE for dead-lane gating in Batch-MTP (default 0.35)"),
        detail::mk_int("NEFON_CG_ASS_MAX_UNION", "-1", -1, 512,
                       "Wave-29B: optional MoE-Spec per-layer unique-expert union cap for CG-ASS verify (-1 = disabled, clamp [-1, 512])"),
        detail::mk_bool("NEFON_ONLINE_DRAFT_TTT", "0",
                        "Wave-29B: opt-in CCD1 async online low-rank LoRA TTT for 16K draft head (default 0)"),
        detail::mk_int("NEFON_EDM_DRAFT", "0", 0, 2,
                        "Packet #18: Exemplar Draft Memory for the 16K draft head (0 = off, 1 = correct repeated draft mistakes, 2 = observe only and report the repeat rate R)"),
        detail::mk_float("NEFON_EDM_TAU", "0.85", 0.0, 1.0,
                        "Packet #18: cosine threshold of the Exemplar Draft Memory (default 0.85)"),
        detail::mk_bool("NEFON_EG_LOOPER", "0",
                        "Wave-29B: opt-in Entropy-Gated Ghost Looper v2 over blocks[16..23] with frozen intermediate GDP writes (default 0)"),
        detail::mk_str("NEFON_LONGCTX_8M_L3_MODE", "off", "off|vcache|hashneedle|hybrid",
                       "Wave-29B: 96 MiB 7950X3D L3 V-Cache long-context hub mode (off|vcache|hashneedle|hybrid, default off)"),
        detail::mk_int("NEFON_VCACHE_TOP_BLOCKS", "256", 64, 512,
                       "Wave-30: VCache-Wave2 Stage-1 shortlisted 128-tok block count for 8M L3 coarse-to-fine retrieval (default 256, clamp [64, 512])"),
        detail::mk_float("NEFON_VCACHE_ALPHA", "0.10", 0.0, 1.0,
                         "Wave-30C: VCache-Wave2 Stage-1 shortlist radius weight alpha (0=pure centroid dot, 0.10 default, 1.0=worst-case UB)"),
        detail::mk_bool("NEFON_GDP_WY_SHADOW_BATCH_ONLY", "0",
                        "Wave-30C: keep fast 32-kernel fused GDP ring for single-stream decode while using WY shadow alias only for Batch-MTP (default 0)"),
        detail::mk_bool("NEFON_8M_SEGMENT_GRAPHS", "1",
                        "Wave-31/49A: per-segment HIP graph capture/replay for contiguous GDP+MoE blocks between DSA layers on 8M pageable (default 1; 0=rollback)"),
        detail::mk_bool("NEFON_XTX_SPILL_GRID", "0", "Size solo native dual-zone I4 partitions in 64K buckets after 131K HOT"),
        detail::mk_bool("NEFON_XTX_SPILL_SNAPSHOT", "0", "Allow native whole M1 for host-backed solo BP-CTC and tool snapshots"),
        detail::mk_bool("NEFON_XTX_SPILL_STAGE", "0", "Allow linear INT4 index staging for unpinned solo verify after 131K HOT"),
        detail::mk_bool("NEFON_XTX_SPILL_TRACE", "0", "Log solo spill graph decisions and index staging per call"),
        detail::mk_bool("NEFON_V4_SEGMENT_GRAPHS", "1",
                        "Wave-110B: per-segment XTX HIP graphs for V4 decode (M=1) and verify (M=2..8) across Pro VII >HOT and 8M pageable (non-pair GDP segments, V4 pair stages w/ fused c2_r3, Pre/Post-Pro7 DSA graphs, and LM-head tail; default 1 when NEFON_8M_SEGMENT_GRAPHS=1, 0=rollback)"),
        detail::mk_bool("NEFON_V4_SEG_MOE_PRO7_OVERLAP", "1",
                        "Wave-111C: async dual-GPU hardware overlap of Shortcut-MoE (512E MoE on m=1, LC-dMoE on m=2..3) on XTX while Pro VII executes Op 2 / Op 9 RPCs using cudaEventSynchronize on ev_pro7_q_ready_ instead of full stream drain (0 B VRAM, bit-exact; default 1 when NEFON_V4_SEGMENT_GRAPHS=1, 0=rollback)"),
        detail::mk_bool("NEFON_V4_SEG_TAIL_INGRAPH_COMMIT", "1",
                        "Wave-111C: fuse nowait_bias + GPU DICE/greedy sampler + batched DIG-MTP KV populate + DeltaLog-GDP3 commit + In-Graph Step-0 MTP draft directly into seg8m_tail_graph_cache_ for M=2..8 segmented verify (0 B VRAM; default 1 when NEFON_V4_SEGMENT_GRAPHS=1, 0=rollback)"),
        detail::mk_bool("NEFON_V4_SEG_IN_GRAPH_STAGING", "1",
                        "Wave-111C: capture pinned Q/IdxQ/W D2H inside Pre-Pro7, pinned O H2D inside Post-Pro7, and embed_lookup+wide_res_init_and_read inside seg8m[0] (eliminates 64 eager hipMemcpyAsync + 3 preamble launches/round; default 1 when NEFON_V4_SEGMENT_GRAPHS=1, 0=rollback)"),
        detail::mk_int("NEFON_8M_CPU_SPIN_US", "200", 0, 2000,
                       "Wave-49A: spin-wait window in microseconds for persistent 8M CPU MQA/gather worker pool before CV sleep (default 200, clamp [0, 2000])"),
        detail::mk_int("NEFON_8M_HOT_VRAM_TIER_TOKENS", "0", 0, 2097152,
                       "Wave-49A/78: opt-in 2-tier Hot-VRAM idx_k + mapped-pinned KV tier row cap on 8M pageable boots before lazy spill (default 0=off, up to 2097152)"),
        detail::mk_bool("NEFON_W49A_BATCH_DECODE", "0",
                        "Wave-82 B1: opt-in non-slab W49A 8M + Hot-VRAM multi-slot batch route (B=2..4) with explicit batch reserve, 128 MiB slack floor, disjoint per-slot KV/IDX/hot partitions, and batch graph capture (default 0=off)"),
        detail::mk_int("NEFON_W49A_BATCH_SLACK_FLOOR_MIB", "0", 0, 256,
                       "Wave-108C: optional override for W49A batch post-hot arena slack floor in MiB (0 = auto 32 MiB K=0 / 48 MiB K>=1; nonzero clamped [12, 256] MiB)"),
        detail::mk_bool("NEFON_8M_GPU_SLAB_KO", "1",
                        "W50 GSK: GPU slab Key-Outer prefill scan for unpinned DDR5 idx layers past bounce rows using idle 16 MiB/layer pinned slices (0 B extra VRAM; default 1 when pageable 8M active, 0=AVX-512 fallback)"),
        detail::mk_bool("NEFON_LM_HEAD_654_FUSED_ARGMAX", "0",
                        "Wave-31: opt-in fused FP32->FP16 + tiered 6/5/4 lm_head + reserved-mask + argmax (no HBM logits write) for greedy M=1..4 (default 0)"),
        detail::mk_int("NEFON_DSA_QFOLD_SAMPLE_K", "0", 0, 8192,
                       "Wave-31: Q-FOLD strided sample count override (0 = auto 4096 up to 196608 keys else 8192, >0 clamped [1024, 8192])"),
        detail::mk_int("NEFON_DSA_QFOLD_MQ", "32", 16, 64,
                       "Wave-31: Q-FOLD Stage-1 query-block amortization M_Q (16, 32 default, or 64)"),
        detail::mk_bool("NEFON_GDP_4OUT_BF16", "0",
                        "Wave-31B: opt-in BF16 QKV output from gdp_4out directly into launch_gdp_wy_fused_conv_gates_c16_bf16 (-1.5..-2.2 ms/1K prefill, default 0)"),
        detail::mk_bool("NEFON_CLS_V2_HIPPOCAMPUS", "0",
                        "Wave-30B: opt-in Hybrid CLS-v2 pure-neural Intrinsic Salience + 128B Bloom SPILL constant-memory Hippocampus (default 0)"),
        detail::mk_bool("NEFON_MFLASHKV_ENABLE", "0",
                        "Wave-30B: opt-in MFlashKV L-4 lookahead async prefetch + shared CLOCK page cache + in-VRAM reselect (default 0)"),
        detail::mk_int("NEFON_MFLASHKV_CACHE_MIB", "128", 8, 512,
                       "Wave-30B/W51: MFlashKV shared GPU CLOCK page-cache budget in MiB (unset => 128 on >= 32 GiB hosts else 64; explicit env wins; clamp [8, 512])"),
        detail::mk_str("NEFON_MFLASHKV_NVME_PATH", "", nullptr,
                       "Wave-30B: optional NVMe backing file/device path for MFlashKV 4KiB 16-tok K4V2 pages (empty = DDR5 tier)"),
        detail::mk_str("NEFON_MFLASHKV_L4_WQ_PATH", "", nullptr,
                       "Wave-31B: optional path to ClosedForm-EXL3 Sylvester MFlashKV L-4 idx_wq_b.safetensors (24 MiB BF16 learned lookahead)"),
        detail::mk_bool("NEFON_MFLASHKV_ASYNC_PREFETCH", "1",
                        "Wave-49A: zero-sync event-driven background thread MFlashKV L-4 lookahead (default 1; 0=legacy sync)"),
        detail::mk_bool("NEFON_DFLY21_ENABLE", "0",
                        "Wave-31B: opt-in DFly2.1-Lite INT8 Parallel Block-8 Drafter (148.1 MiB post-arena, default 0)"),
        detail::mk_str("NEFON_DFLY21_PATH", "", nullptr,
                       "Wave-31B: path to dfly21_lite_int8.safetensors for DFly2.1-Lite Parallel Block-8 Drafter"),
        detail::mk_int("NEFON_DFLY21_MAX_K", "4", 1, 8,
                       "Wave-31B: maximum parallel draft tokens K per DFly2.1-Lite step (default 4, clamp [1, 8])"),
        detail::mk_float("NEFON_DFLY21_CONF_GAMMA", "0.7325", 0.0, 1.0,
                         "Wave-31B: DFly2.1-Lite ConfidenceHead stopping threshold gamma (default 0.7325)"),
        detail::mk_int("NEFON_EXL3_SK_TARGET", "0", 0, 4096,
                       "Wave-32: override decode split-K target CTAs in get_hip_splitk_target_ctas (0 = default 576, try 1152/1536/2304 to lift 6-wave cap)"),
        detail::mk_bool("NEFON_EXL3_MR_WHT_I8", "0",
                        "Wave-32C: opt-in WP#11/12 MR-WHT-I8 x EXL3 mul1 zero-LUT v_wmma_i32_16x16x16_iu8 prefill GEMM (default 0)"),
        detail::mk_float("NEFON_DOLA_ALPHA", "0.0", 0.0, 2.0,
                         "Wave-32C: opt-in DoLa-APC layer-contrastive decoding strength on block-19 h1 over top-64 APC M654 candidates (0.0 = OFF)"),
        detail::mk_float("NEFON_DOLA_BETA", "0.10", 0.001, 1.0,
                         "Wave-32C: DoLa-APC Adaptive Plausibility Constraint beta threshold (default 0.10)"),
        detail::mk_str("NEFON_R3S_DELTA_READ", "", nullptr,
                       "Wave-32C: opt-in R3S zero-cost residual read_logit steering ('d0,d1,d2' global or 9 comma-separated banded floats, empty = OFF)"),
        detail::mk_str("NEFON_R3S_DELTA_RET", "", nullptr,
                       "Wave-32C: opt-in R3S zero-cost residual retention_logit steering (clamped [-4.0, +2.0] for 8M contraction safety, empty = OFF)"),
        detail::mk_float("NEFON_MOE_TOPK_TAU", "1.0", 0.5, 1.0,
                         "Wave-32C: opt-in WP#11 Track 5.1 dynamic router cumulative-mass K-down pruning threshold (1.0 = OFF, try 0.90..0.95)"),
        detail::mk_bool("NEFON_DICE_QUOTA_ENABLE", "0",
                        "Wave-33: opt-in exact DICE (Sync Gumbel-Max TVD=0) coupled draft/verify sampling (default 0)"),
        detail::mk_bool("NEFON_DICE_COUPLED_SEED", "1",
                        "Wave-82 P0: draw and stage round RNG seed S_t before draft_mtp/draft_mtp_batch so draft and verify share the exact same Gumbel-Max field (default 1; 0 = legacy 1-round seed lag A/B)"),
        detail::mk_bool("NEFON_DICE_DH16_FIX", "1",
                        "Wave-82 P0: apply min_p truncation and temperature-scaled peak softmax prob (1/Z_T) in DH16 DICE draft head so valid non-top-1 Gumbel wins are not aborted by T=1 chain2 (default 1; 0 = legacy A/B)"),
        detail::mk_bool("NEFON_DFLY21_USE_DRAFT16K", "0",
                        "Wave-33: opt-in DFly2.1 16K Draft-Head projection instead of full 654 head (default 0)"),
        detail::mk_bool("NEFON_DFLY21_GRAPH", "0",
                        "Wave-33: opt-in HIP graph capture for DFly2.1 forward + head + argmax per M_draft (default 0)"),
        detail::mk_bool("NEFON_SHEXP_HOIST_HALF", "0",
                        "Wave-33: opt-in 2x(M_wide/2) half-batch shexp_hoist when 1xM_wide exceeds d_shared_big_ (+0.00 MiB VRAM, default 0)"),
        detail::mk_bool("NEFON_8M_QUERY_TOPK_BATCH", "0",
                        "Wave-33/W46A: 8M pageable prefill query_topk_batch, 16-query summary pass for M > 1 (W46A: default auto-ON under NEFON_LONGCTX_PAGEABLE_8M=1, explicit 0 opts out)"),
        detail::mk_int("NEFON_AVX512_SPIN_POLLS", "0", 0, 4096,
                       "W46A: AVX-512 indexer worker spin-poll bound before parking on the atomic wait (0 = park immediately, max 4096)"),
        detail::mk_bool("NEFON_DSA_SORT_TOPK", "0",
                        "Wave-33: opt-in ascending 2048-key bitonic sort of DSA indexer Top-K indices (default 0; off avoids 66-barrier idx cost)"),
        detail::mk_bool("NEFON_WIDE_RES_FP24", "0",
                        "Wave-34: opt-in Split-Plane FP24 (E8M15) d_streams_ wide-residual buffer (-72.00 MiB VRAM @ M_wide=8192, R=3, default 0)"),
        detail::mk_bool("NEFON_PIN_CCD0", "0",
                        "Wave-34: opt-in dynamic 3D V-Cache CCD0 thread affinity pinning for host worker pools (default 0)"),
        detail::mk_bool("NEFON_NO_PREFILL_SRPT", "0",
                        "Wave-47: disable SRPT intra-tier turn-gate scheduling (revert to FIFO, default 0)"),
        detail::mk_int("NEFON_SRPT_AGING_MS", "2000", 0, 600000,
                       "Wave-47: starvation-aging threshold (ms) for SRPT turn-gate reordering (default 2000, max 600000)"),
        detail::mk_bool("NEFON_BG_CHUNK_YIELD", "1",
                        "Wave-47: yield Background prefill jobs cleanly at chunk boundaries when High/Normal arrives (default 1)"),
        detail::mk_bool("NEFON_ATOMIC_TOOL_PIN", "0",
                        "Wave-47: opt-in atomic <tools> BM25+MMR KV position pinning in DSA sparse attention (default 0)"),
        detail::mk_str("NEFON_V4_NESTED_ADAPTER", "", nullptr,
                       "Wave-47A: path to V4-Nested-Exact adapter safetensors (empty = disabled, K=1 exact bypass)"),
        detail::mk_int("NEFON_V4_K_MICRO", "1", 1, 3,
                       "Wave-47A: micro-loop depth over the 8 L3 GDP+DSA pairs (1 = bit-exact bypass; 2 = 2x1)"),
        detail::mk_str("NEFON_V4_M2_FFN_MODE", "full", "full|shared_only|skip|reuse_routes",
                       "Wave-47A: block b+1 FFN mode during micro-pass m=2 (full|shared_only|skip|reuse_routes)"),
        detail::mk_str("NEFON_V4_PREFILL_M2_MODE", "same", "same|full|shared_only|skip|reuse_routes",
                       "Wave-56B: override block b+1 FFN mode on m=2 during prefill chunks (same = match NEFON_V4_M2_FFN_MODE)"),
        detail::mk_int("NEFON_V4_PREFILL_TAIL_TOKENS", "0", 0, 16384,
                       "Wave-56B: V4 tail-only prefill window in tokens (0 = full-prompt V4 K=2; >0 runs pure K=1 SuperBatch before final tail, mirror-seeds S_m2/conv_m2 from m1, then runs V4 K=2 on tail + decode)"),
        detail::mk_int("NEFON_V4_TAIL_SNAP_ALIGN", "0", 0, 16384,
                       "Wave-106: snap V4 prefill tail start up to the final 256-token snapshot boundary when the remaining tail is >= N tokens and fits one V4 pass (0 = off)"),
        detail::mk_int("NEFON_V4_PREFILL_SLICE_ROWS", "256", 256, 2048,
                       "Wave-56B: requested V4 pair-slicing scratch width in rows (clamped to max_chunk and guarded by free VRAM; widening reduces MoE calls during V4 prefill)"),
        detail::mk_bool("NEFON_V4_PREFIX_CACHE", "1",
                        "Wave-56B: persist/restore the V4 8-pair m2 GDP+conv banks alongside canonical state in the prefix cache (default 1)"),
        detail::mk_float("NEFON_V4_HALT_TAU", "0.0", 0.0, 1.0,
                         "Wave-56B: PostHocHaltHead macro early-exit sigmoid threshold in [0, 1] (0.0 = disabled; >0 requires calibrated r>=2 macro banks)"),
        detail::mk_float("NEFON_V4_MICRO_SKIP_TAU", "0.0", 0.0, 1.0,
                         "Wave-56B: tok_gate_net max-sigmoid micro-combine bypass threshold in [0, 1] (0.0 = disabled; below tau restores P)"),
        detail::mk_bool("NEFON_OMNI_ENABLE", "0",
                        "Phase-A Omni: enable the Omni multimodal front-end (default 0)"),
        detail::mk_bool("NEFON_OMNI_STRICT_SEED_HASH", "1",
                        "Phase-A Omni: require an exact seed-hash match on Omni artifacts (default 1)"),
        // ---- Wave-79/80: On-Demand OpticPak 756x756 Vision Runtime (0 B permanent VRAM) ----
        detail::mk_str("NEFON_VISION_OPTICPAK_DIR", "", nullptr,
                       "Optional directory containing OpticPak vision_mmproj_ema_bf16.safetensors (+ optional reentry/twin_heads); 0 B permanent VRAM"),
        detail::mk_bool("NEFON_VISION_OPTICPAK_REENTRY", "0",
                        "Alias for NEFON_OPTICPAK_REENTRY_ENABLE: opt-in C-2b Layer 30->22 anchored re-entry pass (default 0 for Stufe-2 30L single-pass parity)"),
        detail::mk_str("NEFON_VISION_MMPROJ_PATH", "", nullptr,
                       "Path to OpticPak vision_mmproj_ema_bf16.safetensors (0 B permanent VRAM; enables health.vision=true)"),
        detail::mk_str("NEFON_OPTICPAK_REENTRY_PATH", "", nullptr,
                       "Optional path to opticpak_anchored_reentry_ema_bf16.safetensors"),
        detail::mk_str("NEFON_OPTICPAK_TWIN_HEADS_PATH", "", nullptr,
                       "Optional path to vision_twin_heads.safetensors"),
        detail::mk_int("NEFON_OPTICPAK_MAX_IMAGE_SIZE", "756", 28, 1540,
                       "Max image side (28-aligned, [28, 1540], default 756)"),
        detail::mk_bool("NEFON_OPTICPAK_REENTRY_ENABLE", "0",
                        "Opt-in C-2b Layer 30->22 anchored re-entry pass (default 0 for Stufe-2 30L single-pass parity)"),
        detail::mk_bool("NEFON_OPTICPAK_BORROW_ARENA", "1",
                        "Borrow idle prefill scratch pools for 0 B hipMalloc vision encoding"),
        detail::mk_str("NEFON_OPTICPAK_STREAM_MODE", "auto", "auto|full|sublayer|single",
                       "OpticPak weight streaming mode: auto|full|sublayer|single"),
        detail::mk_bool("NEFON_OPTICPAK_ASYNC_PIPELINE", "0",
                        "Wave-81/82: opt-in chunked L3-resident pinned ring + 4-thread parallel H2D/compute overlap + dynamic single-pass FFN tile rows (default 0, decoupled from wmma_attn/prefetch, 0 B perm VRAM)"),
        detail::mk_bool("NEFON_OPTICPAK_RING_16M", "1",
                        "Wave-83: when NEFON_OPTICPAK_ASYNC_PIPELINE=1, use 3x16 MiB (48 MiB) V-Cache-resident pinned ring instead of 4x8 MiB (halves event syncs & eliminates 8 KiB layer-tail slot; default 1, 0 B perm VRAM)"),
        detail::mk_bool("NEFON_OPTICPAK_WMMA_ATTN", "0",
                        "Wave-81/82: opt-in gfx1100 BF16 WMMA FlashAttention (v_wmma_f32_16x16x16_bf16_w32, base-2 online softmax) + vectorized vec4 BF16 elementwise kernels + fused wo beta=1 (default 0, decoupled from async_pipeline, 0 B perm VRAM)"),
        detail::mk_int("NEFON_OPTICPAK_LRU_CAP", "256", 0, 4096,
                       "Wave-82: max encoded-image entries in host-DDR5 OpticPak LRU cache ([0, 4096], default 256, 0=disabled, 0 B perm VRAM)"),
        detail::mk_bool("NEFON_OPTICPAK_PREFETCH", "0",
                        "Wave-82: opt-in background MADV_SEQUENTIAL page-touch prefetch thread on OpticPak mmap open (decoupled from async_pipeline, no MADV_WILLNEED, default 0, 0 B perm VRAM)"),
        detail::mk_bool("NEFON_OPTICPAK_BOOT_WARMUP", "0",
                        "Wave-82: opt-in joinable Background dry-run encode_vision_bytes warmup launched before svr.listen() (warms page cache, PTEs, ring, module, Tensile .co & plan cache; default 0, 0 B perm VRAM)"),
        detail::mk_str("NEFON_OPTICPAK_WARMUP_SIZES", "1280x720", nullptr,
                       "Wave-82: comma-separated WxH synthetic 24-bit BMP sizes for NEFON_OPTICPAK_BOOT_WARMUP=1 (default 1280x720)"),
        detail::mk_bool("NEFON_OPTICPAK_W90_TURBO", "0",
                        "Wave-90: opt-in direct gfx1100 BF16 WMMA GEMM (bypasses hipBLASLt/rocRoller 1.82s per-shape JIT & MT64x96 regression), fused W1+W3+SwiGLU, XOR-swizzled WMMA FlashAttn v2 (-2 KiB LDS, occ 5->6, 4x fewer write bank conflicts 16->4), and multi-viewport default warmup 640x360,1280x720,1280x800 (default 0, 0 B perm VRAM)"),
        detail::mk_bool("NEFON_OPTICPAK_LOGM_KV_MERGE", "0",
                        "Wave-95 (Invention X): opt-in post-prefill NoPE-DSA weighted-LogM +ln(m) KV merge on per-frame [IMG] spans (0 B extra VRAM and 0% change when 0; preserves 100% 2D grounding during trunk prefill)"),
        detail::mk_float("NEFON_OPTICPAK_LOGM_DELTA", "0.05", 0.0, 0.25,
                         "Wave-95 (Invention X): L2 merge tolerance delta for NEFON_OPTICPAK_LOGM_KV_MERGE=1 (0.0 = exact duplicate-patch lossless merge; registry range [0.0, 0.25], clamped to proven safe ceiling 0.05 at runtime)"),
        detail::mk_bool("NEFON_OPTICPAK_AV_BACKSUB", "0",
                        "Wave-97 (Invention AV): opt-in cross-turn Backward-Subsumption visual-diff KV merge on top of NEFON_OPTICPAK_LOGM_KV_MERGE=1 (keeps Turn t 100% fresh with 0.0 px drift, tombstones unchanged Turn t-1 slots, m_cap=2, 0 B extra VRAM; default 0)"),
        detail::mk_float("NEFON_OPTICPAK_AV_DELTA", "0.05", 0.0, 0.25,
                         "Wave-97 (Invention AV): per-patch L2 match tolerance for NEFON_OPTICPAK_AV_BACKSUB=1 (0.0 = exact match; registry range [0.0, 0.25], clamped to proven safe ceiling 0.05 at runtime)"),
        detail::mk_bool("NEFON_OPTICPAK_AU_INT8", "0",
                        "Wave-97 (Invention AU): opt-in nemochonk_vision_mmproj_v2_quant Group-128 symmetric INT8 ViT loader & Mode-A fused dequant+BF16 WMMA execution (3.110 -> 1.610 GiB, 208.0 -> 105.6 MiB double-buffer scratch, 0 B perm VRAM; default 0 keeps v1 BF16 276-tensor path bit-identical)"),
        detail::mk_bool("NEFON_OPTICPAK_AU_INT8_NATIVE_WMMA", "0",
                        "Wave-97 (Invention AU): opt-in Mode-B native gfx1100 INT8 WMMA (v_wmma_i32_16x16x16_iu8) with per-group-128 dynamic activation quantization when NEFON_OPTICPAK_AU_INT8=1 (default 0 uses Mode-A zero-act-loss BF16 WMMA)"),
        detail::mk_bool("NEFON_GDP_WY_SPLIT3_LEGACY", "0",
                        "Sprint-1A: revert GDP-WY prefill from single-plane FP16 WMMA + FP32 state back to legacy Split-FP16-3 (default 0)"),
        // ---- Wave-58 Phase A/B: Multi-CTA MoE plan, W2 IU8 fold, GDP-WY BT16, LoRA auto-INT8, V4 speed bridges, CH-DSG ----
        detail::mk_bool("NEFON_MOE_PLAN_MULTICTA", "0",
                        "Wave-58: multi-CTA MoE expert histogram/plan builder when E<=512 and tp>=8192 (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W2_IU8_FOLD", "0",
                        "Wave-58: plain-fold PER_KB IU8 W2 prefill kernel (512 threads, unchanged W1; default 0)"),
        detail::mk_bool("NEFON_GDP_WY_FP16_BT16", "0",
                        "Wave-59 F1: opt-in BT=16 (N=48) FP16->FP32 WMMA chunkwise WY GDP-H3 prefill (default 0)"),
        detail::mk_bool("NEFON_GDP_WY_WMMA_BT32", "0",
                        "Wave-64 Track 1: opt-in Full-WMMA BT=32 (N=96) Block-WY GDP-H3 prefill (default 0)"),
        detail::mk_bool("NEFON_LORA_AUTO_INT8", "0",
                        "Wave-58 Cassette Patch 3B: opt-in boot-time per-rank INT8 quantization for Slot 0/1 LoRA outside arena (default 0)"),
        detail::mk_bool("NEFON_LORA_ANSWER_DECODE_ONLY", "0",
                        "W108-E (P0-1): suppress Slot-2 :answer LoRAs during prefill so Base and all :answer cartridges keep 100% Base prefill fast paths, bit-identical prefill KV/GDP, shared prefix cache hashes, and zero-wipe hot-swaps while still applying :answer LoRA on generated ph=2 decode tokens (default 0)"),
        detail::mk_bool("NEFON_B4_ALLOW_SHARED_LORA", "0",
                        "W108-E (P0-3): allow B=2..4 HeteroStreamBatchRunner cohorts sharing an identical canonical runtime LoRA stack ID without requiring NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1; divergent LoRA/Base mixes fail closed to solo (default 0)"),
        detail::mk_bool("NEFON_B4_PER_ROW_TASK_LORA", "0",
                        "W132-A: decode mixed resident certified task adapters with per-row selection"),
        detail::mk_bool("NEFON_EXPERT_HIT_COUNTERS", "0",
                        "W132-A: count trunk router selections and expose /api/expert-hits"),
        detail::mk_bool("NEFON_B4_MIXED_RESIDENT_LORA", "0",
                        "W110-C: admit B=2..4 cohorts whose hot-pool-resident :answer cassettes differ and select the active slot-2 table per decode step from the rows that apply LoRA (parking conflicting slots for that tick; default 0 = fail closed to solo on divergent_lora_stack)"),
        detail::mk_bool("NEFON_W49A_REARM_ON_DRAIN", "1",
                        "W110-C: re-arm a spilled W49A Hot-VRAM tier when the heterogeneous runner drains idle (the deferred re-arm stays pending across non-fitting requests; default 1, 0 = admission-time only)"),
        detail::mk_bool("NEFON_V4_SPEED_BRIDGES", "0",
                        "Wave-58: opt-in V4 same-step Commit/Ghost speed bridges (PreBlock2Gate + LC-DMoE + CD-DAB; default 0)"),
        detail::mk_str("NEFON_V4_PRE_BLOCK2_GATE_PATH", "", nullptr,
                       "Wave-58: safetensors path for V4 pre_block2_gate bridge (empty = absent)"),
        detail::mk_str("NEFON_V4_LC_DMOE_PATH", "", nullptr,
                       "Wave-58: safetensors path for V4 lc_dmoe bridge (max_novel_experts=0; empty = absent)"),
        detail::mk_str("NEFON_V4_CD_DAB_PATH", "", nullptr,
                       "Wave-58: safetensors path for V4 cd_dab bridge (empty = absent)"),
        detail::mk_float("NEFON_V4_PRE_BLOCK2_TAU", "0.50", 0.0, 1.0,
                         "Wave-58: pre_block2_gate sigmoid threshold in [0, 1] (default 0.50)"),
        detail::mk_bool("NEFON_CHDSG_SPEC_VERIFY", "0",
                        "Wave-58: opt-in CH-DSG speculative verify mode (default 0)"),
        detail::mk_bool("NEFON_EXL3_GDP_WAVE_OWNED", "0",
                        "EXL3 prefill: opt-in wave-owned GDP GEMM (default 0; standard BM256 faster on gfx1100)"),
        detail::mk_bool("NEFON_EXL3_HIP_MULTI_MIXED", "1",
                        "EXL3 prefill: allow mixed-BPW multi-output HIP kernels (default 1)"),
        detail::mk_bool("NEFON_EXL3_M5_CLAMP_F16", "1",
                        "EXL3 prefill: clamp mode-5 FP16 weight chunk activations to FP16 range (default 1)"),
        detail::mk_int("NEFON_EXL3_M5_MAX_W_MB", "76", 16, 80,
                       "EXL3 prefill: mode-5 FP16 weight chunk cap in MiB (default 76, range 16..80)"),
        detail::mk_bool("NEFON_EXL3_MIXED_MULTI_LEGACY", "0",
                        "EXL3 prefill: revert mixed multi-output kernel to legacy dispatch (default 0)"),
        detail::mk_bool("NEFON_EXL3_MULTI_REVERSE_M", "1",
                        "EXL3 prefill: honor reverse-M multi-output launch requests (default 1)"),
        detail::mk_bool("NEFON_MOE_EXL3_ROCB_FP16_OUT", "1",
                        "MoE EXL3 ROCB-G8: write FP16 intermediate outputs (default 1)"),
        detail::mk_bool("NEFON_MOE_EXL3_ROCB_PINGPONG", "1",
                        "MoE EXL3 ROCB-G8: enable 2-stream ping-pong group overlap (default 1)"),
        detail::mk_bool("NEFON_MOE_VERIFY_FORCE_M8", "0",
                        "MoE verify: force grp_max_m=8 at M=5..7 instead of 4-pair group capacity (default 0)"),
        detail::mk_bool("NEFON_MOE_VERIFY_CAP_M4", "0",
                        "Wave-64 Cliff D-2: opt-in legacy grp_max_m=4 cap at M=5..7 (default 0 = grp_max_m<=8)"),
        detail::mk_int("NEFON_EXL3_M58_SMEM_CAP", "32", 16, 48,
                       "Wave-64 Cliff B: HIP register-tiled dot2 Split-K LDS cap in KiB for M>=5 (default 32, range 16..48)"),
        detail::mk_bool("NEFON_MOE_VERIFY_PREROT", "1",
                        "MoE verify: pre-rotate W1 inputs in parallel with block-0 grouping (default 1)"),
        detail::mk_bool("NEFON_DEEPCONF_ALLOW_SINGLE", "0",
                        "Wave-34: allow DeepConf early-pruning on single-stream n=1 requests (default 0; persistent mode is always protected)"),
        detail::mk_bool("NEFON_WIDE_RES_SPLIT_H", "0",
                        "W40-B1: Split-H deterministic 2-kernel wide-res FP24 RMSNorm for M<=8 (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_W1_2N", "0",
                        "W40-A1: 2-tile/warp (128B full-line) MoE W1 decode kernel (default 0)"),
        // ---- Wave-42/43: routed_up split-K, M1 NW4, BK32 MR-WHT-I8, LM-head fast batch, shexp 8192, FP24 dual-read ----
        detail::mk_bool("NEFON_ROUTED_UP_SK", "1",
                        "W42-4A: opt-out of routed_up split-K scratch in fused RMSNorm epilogue (default 1)"),
        detail::mk_int("NEFON_ROUTED_UP_KG", "0", 0, 32,
                       "Wave-42: override routed_up fused split-K k_grid (0 = auto; >0 applied if dividing K/128 and within 16 MiB cap)"),
        detail::mk_bool("NEFON_EXL3_M1_SMALL_NW4", "1",
                        "Wave-42: 4 warps/CTA for M=1 fused-reduce EXL3 verify kernel when n_blocks128 <= 12 on HIP (default 1)"),
        detail::mk_bool("NEFON_EXL3_MR_WHT_I8_BK32", "0",
                        "W43-1: opt-in BK=32 3-CTA/WGP MR-WHT-I8 prefill GEMM on HIP (default 0 = BK=64 faster by 115ms on 138K)"),
        detail::mk_bool("NEFON_LM_HEAD_654_FAST_BATCH", "1",
                        "W43-2: high-bandwidth zero-LDS 2-row ping-pong tiered 6/5/4 argmax kernel for BM in {1..4} (default 1; cuts M=4 lm_head 1.11->0.45ms)"),
        detail::mk_bool("NEFON_SHEXP_FULL_8192", "0",
                        "W43-3: opt-in full 1x8192 shexp scratch-reuse layout (default 0 = balanced 2x4096)"),
        detail::mk_bool("NEFON_FP24_DUAL_READ_ONCE", "1",
                        "W43-3: single-pass FP24 split-plane dual read in wr_dual_read when NEFON_WIDE_RES_FP24=1 and M>=64 (default 1)"),
        // ---- Wave-44: MoE top-K renorm mode, Windowed-MTP tokens, DSA index-cache mask, QFOLD stage-2 exact row ----
        detail::mk_int("NEFON_MOE_TOPK_RENORM_MODE", "0", 0, 1,
                       "W44-3: MoE K-Down renorm divisor when topk_tau < 1 (0=kept_sum legacy, 1=full top-K sum_w per arXiv:2609.04575)"),
        detail::mk_int("NEFON_MTP_WINDOW_TOKENS", "0", 0, 1048576,
                       "W44-2: opt-in Windowed-MTP sliding KV window tokens for prefill/draft (0=disabled, e.g. 4096/8192 per arXiv:2607.21535)"),
        detail::mk_bool("NEFON_MTP_WINDOW_BATCH", "0",
                        "W46B: opt-in Windowed-MTP shared prefix together with batched MTP drafting (needs NEFON_MTP_WINDOW_TOKENS and --max-batch > 1; fixed retained prefix + slot suffix semantics, default 0)"),
        detail::mk_int("NEFON_DSA_INDEX_CACHE_MASK", "0", 0, 255,
                       "W44-2: opt-in 8-bit DSA layer fresh-indexer bitmask (0/255=disabled; bit0 must be 1, e.g. 219=0xDB per arXiv:2603.12201)"),
        detail::mk_bool("NEFON_DSA_QFOLD_STAGE2_EXACT_ROW", "1",
                        "W44-1: exact per-row candidate rescore in QFOLD Stage-2 (default 1 fixes cross-row WMMA mismatch; 0=legacy)"),
        detail::mk_bool("NEFON_DSA_MQA_WMMA_FAST_K4", "0",
                        "W44-4: opt-in zero-LDS v_perm_b32 K4 EDEN decode + hi0/hi1 half-split + 4-bank #3582-free WMMA FA2 prefill kernel (default 0 = legacy)"),
        detail::mk_bool("NEFON_DSA_MQA_WMMA_FAST_K4_I8QK", "0",
                        "Wave-56B: opt-in INT8 Q*K WMMA path inside FAST_K4 DSA sparse MQA prefill kernel (default 0 = FP16 Q*K)"),
        // ---- Wave-45: iu8 BK=64 K-loop interleave, FAST_K4 V lookahead, MTP dense FP8 ----
        detail::mk_bool("NEFON_EXL3_MR_WHT_I8_INTERLEAVE", "0",
                        "W45-1: opt-in Phase-3 interleaving inside iu8 BK=64 prefill GEMM K-loop (default 0 = legacy)"),
        detail::mk_bool("NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD", "1",
                        "W45-2: 1-subtile V2 gather lookahead inside FAST_K4 WMMA FA2 prefill kernel (default 1; 0=non-lookahead; legacy alias: NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD)"),
        detail::mk_bool("NEFON_DSA_PREFILL_MQA_W93_WMMA", "0",
                        "W92-P3: opt-in 0-ULP gfx1100 MQA prefill kernel (V<=96 7 CTAs/WGP, 0 buffer_gl0_inv, 0 ds_swizzle, DPP xor1, permlanex16 xor16, 8-sub V2 burst, 0-way s_vt[8][34][16]; default 0 = legacy)"),
        detail::mk_bool("NEFON_PREFILL_W94_OPT", "0",
                        "W94-T3: opt-in prefill 7K-wall ISA opts (MoE W2 out_mode=3 hardware global_atomic_add_f32 replacing CAS retry loops [FTZ on subnormals, RNE on normals]; OpusK2 V2_INLINE Q8R/Q12 pure-LDS barriers; wide_res run_rows/f4_fp24 pure-LDS barriers; default 0 = legacy)"),
        detail::mk_int("NEFON_MTP_DENSE_FP8", "0", 0, 2,
                       "W45-3: opt-in MXFP8 conversion for BF16 MTP dense weights (0=BF16 legacy, 1=routed_down+up, 2=+gate+idx_wk)"),
        // ---- Wave-46C: Opus-K2 0-ULP sample-4K / wave-packed rescore + iu8 BM256 2-pass epilogue ----
        detail::mk_bool("NEFON_DSA_OPUS_K2_SAMPLE_4K", "1",
                        "W46-SAMPLE-4K: cap Opus-K2 strided sample_k at 4096 for n_keys <= 262144 (default 1; 0=legacy 8192 above 131K)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_RSC_PACK", "0",
                        "W46-RSC-PACK: opt-in wave-compacted Q12 rescore in opus_k2_twostage_q8_scan_kernel (default 0 = legacy faster on gfx1100; 1=experimental)"),
        detail::mk_bool("NEFON_EXL3_MR_WHT_I8_EPI2", "1",
                        "W46-EPI2: 2-pass full-width BM=256 epilogue in MR-WHT-I8 prefill GEMM (default 1, 0-ULP; 0=legacy 4-pass)"),
        // ---- Sprint-1B Part 2: DSA-Indexer v2 (MQ=64 shared key tile + decoupled Stage-2 Q12) ----
        detail::mk_bool("NEFON_DSA_OPUS_K2_V2", "0",
                        "Sprint-1B: opt-in DSA-Indexer v2 (MQ=64 key-sharing pure-WMMA Stage-1 + decoupled coalesced Stage-2 Q12 rescore, 0-FN, 0-ULP, 0 MiB VRAM delta; default 0)"),
        // ---- Sprint-1B Part 1 + Part 3 / Wave-48B / Wave-64 Cliff D-1 ----
        detail::mk_bool("NEFON_EXL3_MOE_COMPACT_WORKLIST", "1",
                        "Wave-64 Cliff D-1: wave-compacted MoE expert worklist with T-A13 cnt==1 containment (default 1; 0=legacy twobucket)"),
        detail::mk_bool("NEFON_EXL3_MOE_BF_W1_UNIQ1", "0",
                        "Sprint-2A T-A13 bisect gate: opt-in BIAS_FREE in w1_fused_uniq1_2n_kernel (default 0 restores 352742e 151.9 tok/s dispatch)"),
        detail::mk_bool("NEFON_EXL3_MOE_BF_W2_UNIQ1", "0",
                        "Sprint-2A T-A13 bisect gate: opt-in BIAS_FREE in w2_splitk_2n_uniq1_kernel (default 0 restores 352742e 151.9 tok/s dispatch)"),
        detail::mk_bool("NEFON_OPUS_K3_DIRECT_I8", "0",
                        "Sprint-1B Part 3: fuse Opus-K3 fused_norm_wht straight to prequantized INT8 and feed exl3_linear_clamped_relu2_wht128_prequant_i8 at shexp_w1/dense_w1 prefill (0 B extra VRAM, exact fallback when ineligible; default 0)"),
        detail::mk_bool("NEFON_HETERO_BATCH_RUNNER", "0",
                        "Wave-48B: opt-in heterogeneous batch runner (mixed prefill/decode slots in one step; default 0)"),
        detail::mk_int("NEFON_HETERO_SOLO_BYPASS_COALESCE_US", "6000", 0, 8000,
                       "Wait for another generation before solo bypass (microseconds; W110-C default 6000 so four staggered arrivals coalesce, zero disables)"),
        detail::mk_bool("NEFON_HETERO_SOLO_BYPASS", "0",
                        "Skip both batching queues for a lone generation request when the heterogeneous runner is idle"),
        detail::mk_bool("NEFON_HETERO_STUDIO_BATCH", "0",
                        "Wave-82 Track B2: opt-in continuous heterogeneous streaming batcher for Studio agents (lifts exclusions on stream, tools, mixed prompts/lengths, nowait_bias, think_budget, and think_early_exit; keeps media/persistent/grammar solo; default 0)"),
        detail::mk_bool("NEFON_B4_STUDIO_TURBO", "0",
                        "Wave-86 T3: opt-in B=2..4 Studio batch turbo (lifts advisory cache_breakpoints & inactive-LoRA rejects, adds continuous streaming Batch-MTP + exact all_greedy fast path, unlocks W49A B=2..4 K=1..3 verify & draft graphs with any_order scope, static in-graph nowait_bias=1.0, DH16 nowait draft, mixed T=0.6/T=0.0 DICE draft fix, and canonical slot ordering; default 0)"),
        detail::mk_bool("NEFON_B4_PERSISTENT_BATCH", "0",
                        "Wave-107 T1: opt-in per-slot persistent_mode inside B=4 HeteroStreamBatchRunner (requires NEFON_HETERO_STUDIO_BATCH=1 and NEFON_B4_STUDIO_TURBO=1; isolates per-slot PersistentVerifyController, mid-gen cue/clock injection via append_tokens_to_slot, transactional tool_calls peek bypass, and batch_slot_v4_skip=false; default 0 = solo fallback)"),
        detail::mk_bool("NEFON_B4_MTP_V4_OCCUPANCY_FUSE", "0",
                        "Wave-138-A: fuse B4 K2 draft inputs and residual norms, reuse full-grid GDP on V4 micro passes (HIP)"),
        // ---- Wave-139-B: CONTRACT_16 (same-prefix KV-dedup + DFlash + W137 guards) ----
        detail::mk_bool("NEFON_W139_SAMEPREFIX_DFLASH_GUARDS", "0",
                        "Wave-139-B / CONTRACT_16: default-OFF same-prefix KV-dedup TVD=0 guard, DFlash acceptance gate, and W137 zero-sync/ragged/SVD hard guards (0 B VRAM, CPU foundation)"),
        // ---- Wave-139-C: CONTRACT_17 (GDP-H3 FP8 fork + HotPerm cadence) + CONTRACT_18 (W138-F VRAM drift self-healer parity) ----
        detail::mk_bool("NEFON_W139_FP8_FORK_AND_HEALER_CONTRACTS", "0",
                        "Wave-139-C (CONTRACT_17/18): default-OFF foundation contract for GDP-H3 FP8 fork + HotPerm cadence and W138-F 24h VRAM-drift self-healer parity (0 B VRAM, CPU-only contract/header+test)"),
        // ---- Wave-139-D: CONTRACT_19 (W138-F trim-85%/<0.5% overhead + B=4 6.2 GB/s roofline + Spot Young/Daly fault-tree) ----
        detail::mk_bool("NEFON_W139_TRIM85_ROOFLINE_GATE", "0",
                        "Wave-139-D: W138-F trim-85%/<0.5% overhead + B=4 6.2 GB/s PCIe x4 roofline + spot Young/Daly fault-tree gate (default 0 = OFF)"),
        // ---- Wave-140-E: CONTRACT_21 (draft surprise alarm + Cap top-k drop + 4x256K KV slab) + CONTRACT_23 (3.443B 7-wave K*_strict=63 MALL gate + ST06 two-pass + W140 lever rank) ----
        detail::mk_bool("NEFON_W140_CONTRACTS_21_23_GUARDS", "0",
                        "Wave-140-E (CONTRACT_21/23): default-OFF foundation contract for the calibrated draft/verify surprise alarm state machine, downward-only zero-straggler top-k drop SSOT (bases {8,10}, crossover q=0.171840350), 4x256K Pro-VII elastic KV slab ledger (8447 MiB, 656/2624 B/tok, TTM_CLIFF_KILL), the 3,442,861,919 7-wave SSOT ledger with exact K*_strict=63 MALL 96 MiB byte gate (Top-63 PASS / Top-64 KILL), the ST06 4E/(1+3E) two-pass gate (E=1 KILL, E>=2 COND GO), the entropy-indexed K*(H) selector with mandatory 27x tail-bucket (H=5.0 KILL), and the Wave-140 B=4 5-lever ranking gate (#1 L1 Delta-KV iff T_spill>=2.500 ms else #1 L3 Launch Collapse; L2 Cap-8 KILL); 0 B VRAM, CPU-only header+test, no engine wiring"),
        // ---- Wave-141-C: CONTRACT_20 (B=4 K2/K3 law + W138-G occupancy/A-B gate + mixed-k57 L3) + CONTRACT_24 (Delta-KV + FP8 net saving + 28 KiB think-only router bias + $0 bare-Lean RLVR) ----
        detail::mk_bool("NEFON_W141_CONTRACTS_20_24_GUARDS", "0",
                        "Wave-141-C (CONTRACT_20/24): default-OFF foundation contract for the B=4 MTP K2/K3 threshold law + W138-G occupancy/measured 1:1 A/B gate + mixed-k57 L3 mall comparison, and the Delta-KV hidden-step policy + GDP-H3 FP8 -60.4 MiB net VRAM saving + 28 KiB think-only router bias + $0 bare-Lean 4.37.1 RLVR (0 B VRAM, CPU-only header + parity test)"),
        // ---- Wave-141-D: CONTRACT_22 (W139-E SYSFS KFD-drift pool-reset guard + ST06 exact tail-bucket sparse Top-K QAD + W139 B=4 roofline) ----
        detail::mk_bool("NEFON_W141_CONTRACT_22_GUARD", "0",
                        "Wave-141-D / CONTRACT_22: default-OFF foundation for the W139-E SYSFS KFD-drift pool-reset guard (10 MiB alert, 10 min cooldown, 140 MiB blind-spot margin, Zero-Idle window, prefix-compaction A/B), the ST06 exact tail-bucket sparse Top-K QAD calculator + K gate (4/3 offline-teacher ceiling), token focusing (1.90 cap), replay mix (0.30 pp drift cap at 20 % prose) and the Spot-vs-OD Young/Daly gate, plus the W139 B=4 Amdahl roofline and PCIe x4 6.2 GB/s wire cap (0 B VRAM, CPU-only contract header+test)"),
        // ---- Wave-142-C: CONTRACT_26 + CONTRACT_27 (W140-C zero-drift/FP8/Lean + Pro-VII/W140-D/DE-EN) ----
        detail::mk_bool("NEFON_W142_CONTRACTS_26_27_GUARDS", "0",
                        "Wave-142-C / CONTRACT_26 + CONTRACT_27: default-OFF foundation contract for the W140-C 24 h zero-drift gate (K_lru=4, T_heal=20 ms, alpha_leak=0, hit_loss=0.0333 %, min_free=49.9457 MiB >= 32 MiB => COND GO; no-heal and hit_loss >= 0.5 % KILL; alpha_leak floors 1.43399/1.36977/2.00217 %), the GDPH3-FP8 portfolio (A COND GO, B KILL by 0.045 MiB, C COND GO 96.9101 min cushion), the $0 bare Lean 4.37.1 curriculum (400 tokens KILL, 180/220 COND GO, q_hack=0 mandatory) with the J(k,p) information-gain scheduler, plus the Pro-VII async coprocessor roles A GO / B KILL (25.024574 % XTX tax) / C COND GO, the KV 6.20M -> 4.50M slab ledger (11.612903 GiB, 4,680.803 MiB freed, 0 MiB XTX), the W140-D shape Pareto B1-B4 COND GO vs B5 KILL and the DE/EN QAD minimax weights at p_prose=0.200; CPU-only foundation, no GPU, 0 B VRAM, default 0 = OFF"),
        // ---- Wave-141-F: CONTRACT_25 (Wave-140 roofline + Top-62 MALL lock + ST06 A/B/C + Lean W*) ----
        detail::mk_bool("NEFON_W141_CONTRACT_25_GUARD", "0",
                        "Wave-141-F / CONTRACT_25: default-OFF foundation contract for the N83-Pi129 Wave-140 launch/roofline (L_rem=833.4/898, crossovers 46.77/52.55/74.91 us > 18 us grid => KILL), L1 Delta-KV + TVD=0 mandate, FP8 K_idx=32 free=92.5625 MiB, think-bias beta=0.05 KILL, Top-62 MALL LOCK (98,724,336 B, slack 1,938,960 B) vs Top-63/64 KILL, ST06 Policy A/B/C and Lean W*=2 gates; CPU-only foundation, 0 B VRAM, default 0 = OFF"),
        detail::mk_bool("NEFON_B4_PERSISTENT_BMTP", "0",
                        "Wave-108C: opt-in Batch-MTP K>=1 for persistent_mode slots in B=4 HeteroStreamBatchRunner (requires NEFON_HETERO_STUDIO_BATCH=1, NEFON_B4_STUDIO_TURBO=1, and NEFON_B4_PERSISTENT_BATCH=1; truncates per-slot accept_k before [/THINK] on GPU+host so DeltaLog-GDP3 never commits past [/THINK]; default 0 = mixed-cohort where non-persistent slots keep Batch-MTP and persistent slots run dk=0)"),
        detail::mk_bool("NEFON_B4_HYBRID_MOE_W100", "0",
                        "Wave-100 P1: opt-in B=4 M_tot=8..16 two-bucket hybrid MoE (cnt<=6 2n pipe + split LDS, 7<=cnt<=16 IU8 V_WMMA <=4 KiB LDS, pregroup M<=16, MALL-pinned MTP M<=4, disjoint-slab draft_mtp_batch graph; default 0 = bit-identical f90c8858)"),
        detail::mk_bool("NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS", "0",
                        "Wave-130B: opt-in W100 two-bucket MoE dead-launch elimination (requires NEFON_B4_HYBRID_MOE_W100=1; skips the provably-empty Bucket-B hot W1/W2 IU8-WMMA launches when M_tot <= 6 since cnt <= M_tot < 7 and the Bucket-A cnt 3..6 warm W2 lane when M_tot <= 2; plan bytes, kernels, numerics and TVD identical, 0 B VRAM; default 0 = bit-identical 7330681)"),
        detail::mk_bool("NEFON_W130B_MOE_W100_PAR_GROUPER", "0",
                        "Wave-130B: opt-in parallel 32-lane CAS/ballot two-bucket MoE grouper for W100 block 0 (requires NEFON_B4_HYBRID_MOE_W100=1 and E <= 1024; replaces the ~120-pair serial 9-bank ballot loop of w100_group_twobucket_and_prerot_kernel with 4 rounds of atomicCAS claim + creator ballot + lane-match rank; emits the byte-identical W100TwoBucketPlanDev, 0 B VRAM, 0/0 spills; default 0 = bit-identical 7330681 legacy serial grouper)"),
        detail::mk_bool("NEFON_B4_W100_FUSED_W2_LANES", "0",
                        "Wave-140-B: opt-in W100 two-bucket MoE FUSED cold-W2 lanes (requires NEFON_B4_HYBRID_MOE_W100=1; replaces the sequential Bucket-A W2 fast (cnt<=2, 4 KiB LDS) + warm (cnt 3..6, 12 KiB LDS) launches by ONE partitioned-grid kernel with blockIdx.y < fast_ctas on the verbatim fast body and the rest on the verbatim warm body, dynamic LDS max(4096, 12288) = 12,288 B for every CTA; identical work items + identical device functions + legacy d_done_counters arrival protocol => byte-identical d_partials/y_out, 0 B VRAM, HIP-graph capture-safe, -1 launch per MoE layer (168 -> 140/step @ 28 layers); fail-closed to the two legacy launches when the warm lane is provably empty (NEFON_W130B_MOE_W100_SKIP_DEAD_BUCKETS, M_tot <= 2) or the fused LDS exceeds 64 KiB; default 0 = bit-identical ac22eaa)"),
        detail::mk_bool("NEFON_B4_W100_FUSED_HOT_COLD", "0",
                        "Wave-142-D: opt-in W100 two-bucket MoE HOT16+COLD launch/barrier collapse (requires NEFON_B4_HYBRID_MOE_W100=1; PILLAR A folds the Bucket-A cold W1 pipe (cnt<=6) and the Bucket-B hot16 IU8-V_WMMA W1 (7<=cnt<=16) into ONE 1-D partitioned-grid kernel, blockIdx.x < cold_ctas on the verbatim cold body and the rest on the verbatim hot16 body modulo the n_nb stride; PILLAR B folds the cold W2 lanes (fast|warm) and the hot16 W2 role into ONE 2-D partitioned-grid kernel, blockIdx.y < fast_ctas / < fast_ctas+warm_ctas / else, blockIdx.x == nb in every role; disjoint a1_rot/d_partials writers + the untouched d_done_counters arrival protocol (per-nb total (num_cold+num_hot)*k_grid) and an arrival-order-independent fused reduce => 0-ULP, 0 B VRAM, HIP-graph capture-safe, -2 launches per MoE layer (168 -> 112/step @ 28 layers, -1 when NEFON_B4_W100_FUSED_W2_LANES=1); fail-closed on gfx1100 ELF budget (0/0 spills, <=128 VGPR, fused LDS <= 64 KiB, no dominant-lane occupancy regression) or provably empty hot lane; default 0 = bit-identical 5c32991)"),
        detail::mk_bool("NEFON_B4_W100_PERSISTENT_MEGA_MOE", "0",
                        "Wave-143-B: opt-in W100 two-bucket MoE PERSISTENT SINGLE-KERNEL mega-MoE (requires NEFON_B4_HYBRID_MOE_W100=1; collapses the per-layer chain to ONE launch with grouper -> BARRIER -> W1 -> BARRIER -> W2 (84 -> 28 launches + 28 graph barriers per decode step @ 28 layers), or TWO launches (legacy grouper + W1 -> BARRIER -> W2, 84 -> 56) when the grouper fold is inadmissible; every phase runs the verbatim W140-B/W142-D force-inlined device body, only re-strided over the resident CTAs, so the work-item set and the ascending-k FMA order are unchanged => 0-ULP; grid = (L >> 7, Y) with gridDim.x == n_nb_w2 so the cold-W2 body's blockIdx.x still is nb, and grid.y chosen so grid_ctas <= 96 CUs x ctas_per_cu of the compiled gfx1100 ELF (192 CTAs at the measured 2 CTAs/CU) => every CTA is simultaneously resident and the generation-stamped sense-reversing device-scope release/acquire barrier cannot deadlock; the 8 B of barrier state live in the provably dead tail (words 16/17) of the already allocated d_done_counters slab, zeroed once at pool init and NEVER host-reset, so it behaves identically on every HIP-graph replay with no cudaMemset, no allocation and 0 B extra persistent VRAM; fail-closed to the legacy stages when the flag is off, the modes disagree, the hot lane is provably empty, the ELF shows a spill / private segment / >2 CTAs-per-CU budget, or the required grid would exceed the guaranteed resident capacity; default 0 = bit-identical dispatch of NEFON_B4_W100_FUSED_HOT_COLD)"),
        detail::mk_bool("NEFON_B4_MSWF_WATERFILL", "0",
                        "Wave-100 MSWF-XUC: opt-in Dinkelbach-Knapsack marginal-survival heterogeneous draft-length water-filling (K_b in [0..8] inside M_tot<=16) + anchor-protected cross-slot WSS-MoE mask planner + /api/stats mswf_xuc telemetry (default 0 = uniform bmtp_k)"),
        detail::mk_bool("NEFON_AVX512_SUPERBLOCKS", "1",
                        "Wave-48B: AVX-512 host indexer superblock tiling (default 1, 0 = per-block scan)"),
        // ---- W51: bulk DSA-MQA VRAM stage + bounded prefix pin leases + boilerplate-hit gate ----
        detail::mk_bool("NEFON_DSA_OPUS_K2_V2_INLINE", "0", "Inline Opus K2 V2 selection"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_V2_INLINE_Q8R", "0",
                        "W92-P2: Q8 upper-bound screen (57.01 KiB LDS, 2 CTAs/WGP) + lazy L1 0-ULP Q12 rescore inside Opus K2 V2_INLINE (0-FN, 0-ULP; requires V2_INLINE=1, QBITS=12; default 0)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_PIGEONHOLE_TAU", "0", "W53C: deterministic 0-FN pigeonhole tau_exact seeding (|S_0|=3072, rank_z=0)"),
        // ---- W54B: L7b GDP wo fusion, L8b step 2-4 graphs, Astra-Med routed-MoE W1 IU8 / 2-stream ----
        detail::mk_bool("NEFON_GDP_WO_FUSED_I8", "0",
                        "W54B L7b: opt-in fused gdp mamba2 gate+RMSNorm + WHT-128 -> prequantized INT8 feeding gdp_wo (2 adjacent DV=64 heads = 1 exact WHT-128 block per Wave32; -54.2 GB HBM, -2,176 launches, 0-ULP; default 0)"),
        detail::mk_bool("NEFON_SHEXP_PARALLEL_STREAM", "0",
                        "Wave-55B: overlap eligible eager shared-expert prefill with routed MoE (default 0)"),
        detail::mk_bool("NEFON_DSA_MOE_STEP24_GRAPHS", "0",
                        "Wave-55B: cache Steps 2-4 of DSA+MoE superbatches with NEFON_PREFILL_CHUNK_GRAPH (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W1_IU8", "0",
                        "W54B: opt-in routed-MoE prefill W1 direct-IU8 BK=64 path (Astra-Med; default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W1_IU8_B0", "0",
                        "W56B P3: extend the routed-MoE prefill W1 direct-IU8 path to the non-hot bucket(0) tiles via a BM=128 instantiation (requires NEFON_EXL3_MOE_PF_W1_IU8=1; a1 stays FP16 there; default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W1_IU8_BM128", "0",
                        "Wave-84 Track E: extend routed-MoE prefill W1 Direct-IU8 to ALL non-hot tiles using 3-bucket BM=256/128 (32 KiB LDS + dead-row skip) / BM=64 (24 KiB LDS, 256T) (requires NEFON_EXL3_MOE_PF_W1_IU8=1; a1 stays FP16 on b1/b0; default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W84_OPT", "0",
                        "Wave-84 Track E: bit-exact 4-band descending LPT tile ordering inside nemochonk_exl3_moe_build_tile_groups_kernel (0 extra launches, 0 extra VRAM; default 0)"),
        detail::mk_bool("NEFON_SHEXP_FUSED_I8_EPI", "0",
                        "W56B P2 (L9b): opt-in fused per-128-col INT8 epilogue on the shared-expert/dense W1 GEMM feeding a PER_KB IU8 W2 consumer (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_2STREAM", "0",
                        "W54B: opt-in routed-MoE prefill hot/non-hot dual-stream overlap (Astra-Med; default 0)"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_DEBUG", "0", "Log Opus K2 dispatch diagnostics"),
        detail::mk_bool("NEFON_DSA_OPUS_K2_LPT_DESC", "0",
                        "Wave-82 WP#18 M18-6: opt-in descending LPT query-block dispatch in causal Opus-K2 prefill indexer kernels (0 = ascending legacy, 1 = longest causal blocks first, bit-exact)"),
        detail::mk_bool("NEFON_MFLASHKV_NVME_DOUBLE_BUF", "0", "NVMe worker ping-pong buffers (auto on native Linux when unset)"),
        detail::mk_bool("NEFON_MFLASHKV_NVME_FORCE_WSL", "0", "Allow explicitly enabled NVMe double buffering on WSL"),
        detail::mk_bool("NEFON_SESSION_ATOMIC_DELTA", "0", "Append generation-scoped session deltas to checksummed checkpoints"),
        detail::mk_bool("NEFON_DSA_MQA_VRAM_STAGE", "1",
                        "W51: bulk-stage the DSA layer's visible K4V2 rows into the idle d_scratch_bf16_ pool (0 B extra VRAM) before the prefill sparse-MQA launch; auto-on for zero-copy host KV with M>=16 when the rows fit, bit-exact, 0 = off"),
        detail::mk_int("NEFON_PREFIX_PIN_LEASE_TURNS", "16", 0, 1000000,
                       "W51: bounded turn leases for pinned prefix blocks; a pin is released after N pin_prefix_boundaries() calls of other chats (0 = legacy permanent pins)"),
        detail::mk_int("NEFON_PREFIX_MIN_HIT_TOKENS", "128", 0, 100000000,
                       "W51: ignore shorter chat-template boilerplate hits in prefix_match_len (0 = legacy; hits are multiples of 256 tokens)"),
        detail::mk_bool("NEFON_PREFIX_LADDER_DEFER", "0",
                        "W51: opt-in deferred prefix-ladder capture during long prefill; KV/idx blocks are flushed after the final chunk without state snapshots for deferred spans, removing the mid-prefill GPU drains (default 0)"),
        detail::mk_bool("NEFON_PREFILL_WALL", "1",
                        "W51: print the [prefill-wall] line (tokens, wall, residual, ladder ms, chunk-graph launches) after each prefill (default 1)"),
        detail::mk_bool("NEFON_MFLASHKV_DDR5_INDEX_ONLY", "0",
                        "W51/Astra rank 1: MFlashKV pure-DDR5 index-only mode; cache misses become payload-less admissions and the issue loops skip the page fetch, never enabled while an NVMe path is configured (default 0)"),
        detail::mk_float("NEFON_MFLASHKV_TEMPORAL_BOOST", "0.0", 0.0, 1.0,
                         "W51/Astra rank 3: MFlashKV temporal bonus for pages of the previous committed (slot, layer) selection during the L-4 candidate re-rank (0 = off)"),
        detail::mk_bool("NEFON_MFLASHKV_DEMAND_CLOCK", "0",
                        "W51/Astra rank 2: MFlashKV demand-weighted CLOCK; only a confirmed consumer sets the reference bit and bumps the saturating use counter (default 0)"),
        // ---- Sprint-2C: certified 0-FN SID active-block pruning ----
        detail::mk_bool("NEFON_DSA_PREFILL_SID_PRUNE", "0",
                        "Sprint-2C: opt-in certified 0-FN SID active-block pruning for M>1 prefill chunks (per-64-query-tile block screen feeds DSA-Indexer v2 Stage-1; default 0 = bit-identical dense scan)"),
        detail::mk_bool("NEFON_DSA_SID_SKIP_LOG", "0",
                        "Sprint-2C: one-shot stderr telemetry of the measured SID active-block fraction per layer (default 0)"),
        // ---- Sprint-2A / Sprint-2B (kernel work in flight; flags registered so .mslot folds them) ----
        detail::mk_bool("NEFON_EXL3_MOE_PF_W2_IU8", "0",
                        "Sprint-2B: opt-in IU8 BK=64 prefill kernel for the routed MoE W2 projection (default 0 = FP16 path)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W2_IU8_ALL", "0",
                        "Wave-73: extend routed MoE W2 IU8 BK=64 coverage to both hot BM=256 and non-hot BM=128 buckets (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_NBLOCK_OUTER", "0",
                        "Sprint-2A: opt-in N-Block-Outer/K-contiguous MoE weight repack with warp-private LDS staging (loader-time permutation, 0 B extra VRAM; default 0)"),
        // ---- Wave-59: opt-in blueprint features (header-only planners landed; all default 0) ----
        detail::mk_bool("NEFON_TRIE_AUTOMATON", "0",
                        "Wave-59: opt-in stateless workspace/tool/symbol trie automaton for constrained decoding (default 0)"),
        detail::mk_bool("NEFON_PRO7_IDLE_SLEEP", "0",
                        "Park the Pro VII poller after 50 ms idle (set in sidecar environment)"),
        detail::mk_bool("NEFON_SERVE_IDLE_PARK", "0",
                        "Park the streaming batch worker on no progress until notified or timed out"),
        detail::mk_bool("NEFON_PRO7_DUAL_GPU", "0",
                        "Wave-59: opt-in RX 7900 XTX + Radeon Pro VII dual-GPU layer-split plan (default 0)"),
        detail::mk_int("NEFON_PRO7_MIN_POS", "0", 0, 8388608,
                       "Last local token count (0 uses larger of hot tier and KV mirror, else DSA top-k)"),
        detail::mk_bool("NEFON_PRO7_STREAM_PREFILL", "0",
                        "Mirror completed host KV chunks to Pro VII during long prefill"),
        detail::mk_int("NEFON_PRO7_STREAM_MIN_TOKENS", "-1", -1, 8388608,
                       "Wave-106: prefill stream-upload threshold in tokens (-1 follows NEFON_PRO7_MIN_POS / hot tier / KV mirror; the last chunk uploads after Token 0)"),
        detail::mk_str("NEFON_PRO7_SHM_NAME", "", nullptr,
                       "Wave-98: POSIX shm path/name created by megaslot-pro7-sidecar (default empty = /dev/shm/megaslot_pro7.shm when NEFON_PRO7_DUAL_GPU=1)"),
        detail::mk_int("NEFON_PRO7_TIMEOUT_MS", "250", 10, 5000,
                       "Wave-98: bounded IPC RPC timeout in milliseconds before fail-closed fallback to local XTX (default 250, range 10..5000)"),
        detail::mk_int("NEFON_PRO7_APPEND_TIMEOUT_MS", "2500", 250, 30000,
                       "Wave-108-A: dedicated bulk AppendKvChunk / ResetSeq IPC timeout in milliseconds (separate from decode timeout so 65K+ W49A spills never trip 250 ms decode timeout; default 2500, range 250..30000)"),
        detail::mk_bool("NEFON_PRO7_B4_MULTI_SLOT", "0",
                        "Wave-108-A: opt-in B=4 disjoint multi-slot Radeon Pro VII HBM2 partitioning (4 x 1,550,208 tok = 6.20M @ 738.1 GB/s) + single-RPC DsaDecodeBatchSlots (default 0)"),
        detail::mk_bool("NEFON_PRO7_PREFILL_DSA_OFFLOAD", "0",
                        "Wave-108-A: opt-in long-context Prefill NoPE-DSA offload (past_len >= 32768) to Radeon Pro VII HBM2 via sub_m=8 tiled DsaPrefillChunk (default 0)"),
        detail::mk_bool("NEFON_PRO7_ROLM_LEND_RPC", "0",
                        "Wave-108-A: opt-in zero-indexer-scan ROLM V4 Pass-2 (DsaDecodeRolmR2=9 + kPro7FlagStashTopk) and LEND donor qo=7 far-query fast-path on Pro VII HBM2 (default 0)"),
        detail::mk_bool("NEFON_PRO7_PREFIX_SKIP_REUPLOAD", "0",
                        "Reuse verified Pro VII resident blocks during solo prefix restore"),
        detail::mk_bool("NEFON_B4_SPILL_GPU_IDX", "0",
                        "Run B=4 index top-k on GPU after host spill"),
        detail::mk_bool("NEFON_B4_LOCAL_TOPK_REUSE", "0",
                        "Wave-123-E: opt-in V4 m=2/m=3 reuse of the m=1 top-K on B=4 batch packets unless the Pro VII multi-slot RPC would really fire (idle sidecar no longer forces 24 -> 8 PCIe index scans per deep round; stash validated against the identical packet; default 0)"),
        detail::mk_bool("NEFON_B4_PKT_DRIVEN_INDEXER", "0",
                        "Wave-128A: scan disjoint B=4 verify rows from the device packet and reuse compatible graphs"),
        detail::mk_bool("NEFON_B4_PKT_DRIVEN_SAMPLER", "0",
                        "Wave-128B: single-launch device-packet-driven per-row verify sampler unlocking perm_collapsed and slot_dk_packed=0 for sampled multi-slot batches (default 0)"),
        detail::mk_bool("NEFON_B4_PKT_SAMPLER_ROW_BANS", "0",
                        "Wave-130C: opt-in per-row hard-ban promotion (<=2 hard bans per slot, even heterogeneous across <think>/Answer slots, with or without static nowait_bias) inside B4RowSampleParam when NEFON_B4_PKT_DRIVEN_SAMPLER=1, unlocking 100% perm_collapsed & full verify graphs with 0-byte struct growth (default 0)"),
        detail::mk_bool("NEFON_B4_ACTIVE_LEN_SCAN_GRID", "0",
                        "Wave-123-E: opt-in right-sized B=4 stream-index scan grid (pass the live row length instead of the physical slot cap to the partitioner; 192 -> length/topk CTAs, min 8; default 0)"),
        detail::mk_bool("NEFON_B4_GRAPH_BIAS_FIX", "0",
                        "Capture batch verify through the head and apply dynamic biases eagerly"),
        detail::mk_int("NEFON_B4_PCIE_SCAN_MIN_CTAS", "0", 0, 192,
                       "Minimum host index partitions for the active-length grid, subject to scratch and slot capacity"),
        detail::mk_bool("NEFON_RECLAIM_DEAD_VRAM", "0",
                        "Omit unused solo WY and unreachable FastLoop arena storage"),
        detail::mk_bool("NEFON_B4_SPILLED_VERIFY_GRAPH", "0",
                        "Wave-123 F (Astra Rank C): opt-in HIP graph capture & replay for W49A spilled B=4 (32K-262K) local GPU verify & decode on the fixed boot-registered mapped host pointers; requires NEFON_B4_SPILL_GPU_IDX=1, fails closed to the eager path on CPU-idx fallback, CPU MQA, tier transition or any step Pro VII would really serve (default 0)"),
        detail::mk_bool("NEFON_B4_VRAM_BOX64_INDEX", "0",
                        "Wave-125-A: opt-in 17.00 MiB Box64 in XTX VRAM (8 DSA layers x 4 slots x 4,096 x 64-token blocks x 136 B) pruning 85-95% of the spilled B=4 PCIe I4 index reads with a 0-FN outward screen + the untouched exact fast kernel on the active-block list (HIP-graph safe, fail-closed to the exact linear scan; 0 MTP expert evictions; default 0 = legacy scan bit-identical)"),
        detail::mk_int("NEFON_B4_VRAM_BOX64_TAU_TOKENS", "4096", 1024, 16384,
                        "Wave-125-A: recent-window sample (tokens) for the 0-FN pigeonhole tau of NEFON_B4_VRAM_BOX64_INDEX; rounded up to > dsa_topk, multiple of 64"),
        detail::mk_bool("NEFON_B4_SB_PER_ROW_DECENSOR", "0",
                        "Wave-125 C: opt-in per-row decensor mode strengths in forward_prefill_superbatch plus 256-aligned unaligned prologue split in prefill_slot_range, eliminating decensor_mode and repeated alignment superbatch fallbacks while keeping bit-exact per-row think/base strengths (default 0)"),
        detail::mk_bool("NEFON_B4_SPILL_GRAPH_CHURN_FIX", "0",
                        "Wave-125 C: opt-in fail-closed preservation of W49A spilled B=4 verify/decode HIP graphs across hot<->spilled tier toggles when mapped backing pointers and stride are unchanged, plus merged 64K..256K spilled active_len_bucket with matched 262K scan-grid capture bound (default 0)"),
        detail::mk_bool("NEFON_B4_GRAPH_COLLAPSE_SLOT_MASK", "0",
                        "Wave-133E: opt-in collapse of BatchVerifyGraphKey.w123.active_slot_mask to 0 when perm_collapsed!=0 (slot IDs not baked as host scalars in captured emit_* body); reduces spilled verify graph-key fanout (default 0)"),
        detail::mk_int("NEFON_B4_GRAPH_GLOBAL_CAP", "0", 0, 256,
                        "Wave-133E: global live spilled-verify graph cap across batch_verify_graph_cache_[1..MAX_BATCH_SLOTS] (0=disabled/legacy per-bucket only; >0 clamped to [16,256] and LRU-evicts spilled entries globally before capture)"),
        detail::mk_bool("NEFON_B4_PKT_BANS_UNIFIED", "0",
                        "Wave-133E: opt-in shared-ban collapse for spilled verify graph keys by routing safe sampled non-fused-argmax no-nowait shared bans through pkt row bans (key.banned_tok/banned_tok2=-1); fail-closed when nowait_in_graph/fused-argmax/unsampled (default 0)"),
        // ---- Wave-138-F: 24h+ Zero-VRAM-Drift Self-Healing (default OFF)
        detail::mk_int("NEFON_B4_GRAPH_MEM_TRIM_INTERVAL", "0", 0, 1000000,
                        "Wave-138F: opt-in post-sync hipDeviceGraphMemTrim(0) every N global B=4 spilled-graph evictions (0=disabled; >0 fires only after cudaStreamSynchronize and never while capturing; 0 B extra VRAM)"),
        detail::mk_int("NEFON_B4_GRAPH_RESET_MIN_FREE_MIB", "0", 0, 1048576,
                        "Wave-138F: opt-in low-free-VRAM recovery threshold in MiB (0=disabled; >0 checks free VRAM throttled every NEFON_B4_GRAPH_MEM_CHECK_STEPS post-sync steps and, on <threshold with 60s cooldown, destroys cached b4 spill graphs then hipDeviceGraphMemTrim(0); 0 B extra VRAM)"),
        detail::mk_int("NEFON_B4_GRAPH_MEM_CHECK_STEPS", "128", 1, 1000000,
                        "Wave-138F: post-sync step throttle for NEFON_B4_GRAPH_RESET_MIN_FREE_MIB free-VRAM checks (default 128; <0.5% amortized overhead)"),
        detail::mk_bool("NEFON_B4_GRAPH_HEAL_FULL_SCOPE", "0",
                        "Wave-140C: opt-in full-scope post-sync graph-cache heal (0=legacy W138-F batch-only; 1=destroy_all_graph_caches_for_vram_heal() also destroys verify/macro_r2/mtp_solo/prefill_chunk/sb_ffn/seg8m/dfly21/fastloop caches then hipDeviceGraphMemTrim(0) and records recovered SYSFS MiB; post-sync non-capturing only; 0 B extra VRAM)"),
        detail::mk_int("NEFON_SEG8M_GRAPH_CACHE_CAP", "0", 0, 4096,
                        "Wave-140C: bounded LRU/FIFO cap for each of the 7 seg8m graph caches (0=legacy uncapped push_back; >0 evicts oldest cudaGraphExec_t before push_back and increments seg8m_graph_evictions; e.g. 32 on Rocket; 0 B extra VRAM)"),
        detail::mk_bool("NEFON_B4_SEG_PRO7_SPLITK", "0",
                        "Wave-144-A (INV-24A Part 2): opt-in segB4 9-segment B=4 spill-graph executor for W49A spilled B=4 (M<=kMaxDecodeM=12) steps that Pro VII would really serve: the non-DSA block runs between the 8 DSA layers are captured as bounded HIP graphs (cap <= 32, honours NEFON_SEG8M_GRAPH_CACHE_CAP, swept by the W140-C heal) while DSA blocks and V4 pairs stay eager so the Pro-VII batch RPC runs BETWEEN graph launches (never inside cudaStreamBeginCapture; the fail-closed capture guards are untouched). Tolerates B4SpillGraphReject::Pro7WouldDispatch / B4VramIdxStepReject::Pro7WouldDispatch ONLY when this flag is 1; a tolerated remote step is never whole-body captured. Also rewires the solo decode hot-prefix PCIe K4V2 gather into a second NON-causal Pro-VII RPC merged online with the existing FP64 LSE primitive (O_rem, m_rem, l_rem). Fail-closed to the legacy path on Pro VII disconnected, M > 12, b4_pair_compact_.active, non-9-segmentable topology or any unmet invariant. Requires NEFON_B4_SPILLED_VERIFY_GRAPH=1. 0 B VRAM when OFF. Default 0 = bit-identical legacy"),
        detail::mk_bool("NEFON_B4_VERIFY_KEY_PKT_COLLAPSE", "0",
                        "Wave-138-C/W138F-fix: opt-in fail-closed packet-driven verify graph-key collapse for b4_spill_graph captures. Collapses only provably non-baked key field sample[] when pkt_sampler_active; b4_hard_mask is FAIL-CLOSED (never collapsed: M_hard/packed row identity is baked as host scalar/grid count in compacted V4 capture; collapse-to-0 caused live sq_intr hang). active_len_bucket/router_root_row_mask/slot_dk_packed(mode1) also fail-closed. Default 0 = bit-identical legacy key"),
        // ---- Wave-134-E: CONTRACT_10 + CONTRACT_11 3-Way Zero-VRAM Draft Fusion + DSA DeadSpan / Calibrated-K
        detail::mk_bool("NEFON_B4_THREEWAY_DRAFT_FUSION", "0",
                        "Wave-134E: opt-in Stage-2 CPU SymbolTrie between SpecSplice and FastMTP in the B=4 hetero batch verify (CpuSymbolSchemaTrieDrafter, flat-array trie, 0 B XTX VRAM, < 5 us/lookup); fires only on slots where SpecSplice did not, front-splices up to draft_k trie tokens (FastMTP pads the tail), preserves the exact per-slot draft_k shape (M <= 12 hard cliff, 0 extra HIP graph keys), phase-barrier + exact-verify gated (TVD=0); default 0 = bit-identical legacy"),
        detail::mk_int("NEFON_B4_THREEWAY_MIN_DEPTH", "2", 1, 8,
                        "W135-D: minimum SymbolTrie suffix depth for W134-E threeway fusion (1=allow bigrams; 2 rejects noisy depth-1 bigrams on live silicon; default 2)"),
        detail::mk_int("NEFON_B4_THREEWAY_MIN_COUNT", "2", 1, 1000,
                        "W135-D: minimum best_out_count at the matched SymbolTrie node for W134-E threeway fusion (2 rejects one-off 1/1 accidental counts; default 2)"),
        detail::mk_float("NEFON_B4_THREEWAY_MIN_CONF", "0.85", 0.50, 1.00,
                        "W135-D: minimum best_out_count/ctx_total confidence for W134-E threeway fusion (only override FastMTP on deterministic symbol/JSON/path chains; default 0.85)"),
        detail::mk_float("NEFON_B4_THREEWAY_MTP_PROB_MAX", "0.75", 0.0, 1.0,
                        "W135-D: skip SymbolTrie override when FastMTP has a valid draft prob >= this threshold (preserves high-confidence FastMTP; default 0.75)"),
        detail::mk_float("NEFON_B4_THREEWAY_EMA_FLOOR", "0.60", 0.0, 0.99,
                        "W135-D: per-slot online SymbolTrie acceptance EMA floor (alpha=0.15, init=0.75); after >=12 drafted tokens if EMA < floor enter 32-step cooldown (self-protection; default 0.60)"),
        detail::mk_bool("NEFON_B4_THREEWAY_FULL_COVER_SKIP_MTP", "0",
                        "Wave-137-E: opt-in skip of draft_mtp_batch when B4 threeway fusion is enabled and every active slot is already fully covered for its want_k by SpecSplice or a high-confidence W135-D SymbolTrie candidate (EMA/backoff/gates/phase-barrier pass); saves ~3.5-4.0 ms GPU draft time, 100% TVD=0 (exact verify unchanged), 0 extra graph keys, 0 shape mutation (M<=12); default 0 = bit-identical legacy"),
        // ---- Wave-143-A: Zero-GPU-Cost CCD0 V-Cache Grammar/Suffix Drafter + certified K=0 MTP
        detail::mk_bool("NEFON_B4_VCACHE_GRAMMAR_DRAFTER", "0",
                        "Wave-143A: opt-in async CCD0-pinned (7950X3D 96 MB 3D V-Cache) three-source host drafter for the B=4 hetero batch: tool-call JSON/agent-envelope grammar automaton + rolling 8..2-gram BPE suffix index (<=64K-token window/slot) + cross-slot shared repo-symbol table. Fixed 9.03 MiB arena (<=16 MiB), zero heap churn on the decode path, 0 B GPU VRAM, 0 kernel launches, 0 new GPU syncs. Drafts only feed the unchanged exact verify, so TVD=0 by construction; default 0 = bit-identical legacy"),
        detail::mk_bool("NEFON_B4_VCACHE_K0_MTP_BYPASS", "0",
                        "Wave-143A: opt-in certified K=0 MTP bypass - skip the whole GPU MTP draft pass (-3.5 ms/step) when EVERY active slot is fully covered by a high-confidence host draft, its per-slot online acceptance EMA >= NEFON_B4_VCACHE_DRAFTER_EMA_FLOOR (0.78), and the anti-starvation cap NEFON_B4_VCACHE_MAX_CONSEC_K0 (4) has not been reached; any rejection drops back to K>=2 immediately. Requires NEFON_B4_VCACHE_GRAMMAR_DRAFTER=1; Elastic-12 safe (k<=4, sum(1+k)<=12), zero-sync safe (adds no GPU sync); 100% TVD=0"),
        detail::mk_float("NEFON_B4_VCACHE_DRAFTER_EMA_FLOOR", "0.78", 0.0, 1.0,
                        "Wave-143A: per-slot online acceptance EMA floor for the certified K=0 MTP bypass (alpha=0.15, init=0.75); below it the bypass is refused and K>=2 MTP runs; default 0.78"),
        detail::mk_int("NEFON_B4_VCACHE_MAX_CONSEC_K0", "4", 1, 64,
                        "Wave-143A: anti-starvation hard cap on consecutive K=0 MTP bypass steps per slot (never bypass more than N in a row; default 4)"),
        // ---- Wave-144-B: N91-Inv30B domain/runlen K=0 gate (always-on in the strict K=0 path) + N92-H9B hybrid ----
        detail::mk_bool("NEFON_B4_VCACHE_ACCEPT_GATED_HYBRID", "0",
                        "Wave-144B (N92-H9B): opt-in acceptance-gated hybrid fill for the CCD0 V-Cache drafter (requires the W143-A drafter flag): keep TWO per-slot online acceptance EMAs (p_vc for V-Cache-filled steps, p_mtp for MTP-filled steps, alpha=0.15) and hand a slot to the V-Cache draft only while p_vc >= p_mtp, filling the EXACT MTP shape (draft_k never changes: M<=12, 0 extra graph keys, 0 B VRAM, 100% TVD=0). Fail-closed: MTP is the default while evidence is missing; N94-H24B cost-aware Kmax (stkCA) lets V-Cache take the whole shape only when round(p_vc*shape)==shape and forces one MTP probe step after 4 consecutive V-Cache fills; prose/unknown domains never take V-Cache. Projected [SIM] Coding +30.8%%, JSON +15.0%%, Lean/Prose 0.0%% regression (mixed 406.0 -> 495.9 tok/s), live NOT RUN; default 0 = bit-identical legacy"),
        detail::mk_bool("NEFON_DSA_DEADSPAN_MASK", "0",
                        "Wave-134E: opt-in DSADeadSpanMaskManager (CONTRACT_10 s2): dead token spans [start,end) project only onto fully-dead 256-token blocks (256 B/slot @ 512K, 1 KiB for B=4); system-pin + recent window + needle-guard blocks strictly protected, 0 prefix-cache invalidation; default 0 = legacy (library only until the live indexer hook is wired)"),
        detail::mk_bool("NEFON_DSA_ADAPTIVE_K_CALIBRATED", "0",
                        "Wave-134E: opt-in CalibratedDSAAdaptiveKController (CONTRACT_11 b): adaptive DSA top-K only for calibrated indexers (ce/hybrid_ce_margin/margin_platt_recalibrated) with ece <= 0.05, else fail-closed K=64; ctx >= 512K && tau > 0.10 kill; mandatory Sink(2)+Recency(4)+Top-2 needle guards; 72 B/tok IdxK floor <= 4.5556x; default 0 = legacy (library only until the live indexer hook is wired)"),
        detail::mk_bool("NEFON_PRO7_DIRECT_OUT", "1",
                        "Unpack Pro VII output directly when there is no hot prefix"),
        detail::mk_bool("NEFON_PRO7_XTX_PHASE_TIMING", "0",
                        "Profile XTX and host phases of Pro VII decode"),
        detail::mk_bool("NEFON_W112_MOE_GRID_CAP", "1",
                        "Cap MoE W1 and W2 grid dimensions"),
        detail::mk_bool("NEFON_PRO7_LAZY_TRUNCATE", "0",
                        "Wave-118-A: fold Pro VII rollback truncate_sequence/truncate_slot into the next contiguous AppendKvChunk instead of a blocking RPC (default 0 = eager truncate)"),
        detail::mk_bool("NEFON_PRO7_STAGE_D2H_OPT", "0",
                        "Wave-120 B: split xtx_phase stage_d2h into stage_sync_wait (XTX Pre-Pro7 graph drain) + stage_copy (explicit pinned D2H window) with a second zero-timing event; audit proved the 1,038 us is unavoidable compute wait, so this is telemetry only (default 0)"),
        detail::mk_bool("NEFON_SIGUSR1_BACKTRACE", "1",
                        "Wave-120 B: install the zero-overhead SIGUSR1/SIGUSR2 live-deadlock stack-dump handler at startup (kill -USR1 <pid>; default 1, 0 = not installed)"),
        detail::mk_str("NEFON_SIGUSR1_LOG", "/tmp/megaslot_4481_sigusr1.log", nullptr,
                       "Wave-120 B: log file for the SIGUSR1 backtrace dumps (default /tmp/megaslot_4481_sigusr1.log)"),
        detail::mk_bool("NEFON_PRO7_REPO_KV_SLAB_5L", "0",
                        "Wave-116-B/120-C: opt-in 5L Late-Mount Repo-KV Slab (sidecar control plane + megaslot-serve /api/repo_kv_slab_5l/* routes; default 0 = routes answer 200 {\"enabled\":false})"),
        detail::mk_int("NEFON_PRO7_REPO_KV_SLAB_5L_TOKENS", "0", 0, 16777216,
                        "Wave-116-B: default repo tokens of a 5L slab mount (0 = 2M)"),
        detail::mk_bool("NEFON_PRO7_ELASTIC_SLAB_PLANNER", "0",
                        "Wave-138-E: opt-in Pro-VII 16 GiB HBM2 elastic slab planner + cross-layer prefetch / effort-router guards (default 0 = OFF, 0 B XTX VRAM, foundation only)"),
        detail::mk_bool("NEFON_W120_SLOT_PARTITION_PROBE", "0",
                        "Wave-120-C: opt-in CPU checksum of each prefilled slot's pageable rows on both sides of slot_hot_vram_cap_ (diagnostic for the solo-432K -> B=4 slot0 needle; default 0 = zero cost)"),
        detail::mk_int("NEFON_W120_SLOT_PARTITION_PROBE_SPAN", "65536", 0, 8388608,
                        "Wave-120-C: end row of the probe's upper region [slot_hot_vram_cap_, span) (default 65536)"),
        detail::mk_bool("NEFON_PRO7_PIPELINE_APPEND_QUERY", "1",
                        "Wave-110B: pipeline Pro VII AppendKvChunk + DsaDecodeStep back-to-back on the FIFO SPSC command ring (2 in-flight, eliminates 8 OCuLink RTTs/round; default 1, 0=sync rollback)"),
        detail::mk_bool("NEFON_PRO7_BOX64", "0",
                        "Wave-109-F: enable Box64 cold-block pruning on Pro VII HBM2 decode/batch/prefill (default 0: WHT-128 isotropic keys have ~0% 0-FN skip rate, so disabling saves +2 grid barriers & 640-byte/block uncoalesced UB scans per RPC)"),
        detail::mk_bool("NEFON_PRO7_PAGE_SUMMARY_OUTLIER", "0",
                        "Wave-144-D (N92-H6A): opt-in Mean+Top1-Outlier (k_out) 64-token page-summary indexer for Pro-VII 4x1M Split-K (272 B/page INT8 = 34 B/tok across 8L; default 0 = off)"),
        detail::mk_bool("NEFON_PRO7_JOINT_RETRIEVAL_GATE", "0",
                        "Wave-144-D (N93-H15A): opt-in joint retrieval gate firing c_hi=0.25 iff (H_q fires AND delta_page >= tau_page=0.20), failing closed to c=0.0 on noise/non-finite (default 0 = off)"),
        detail::mk_bool("NEFON_PRO7_K2V2_COLD_LAYOUT", "0",
                        "Wave-144-D (N91-Inv24C): opt-in K2V2 group=64 cold-tier KV layout helper (152 B payload / 160 B aligned row stride, -37.5% vs K4V2 256 B; default 0 = off)"),
        detail::mk_bool("NEFON_PRO7_2LEVEL_BOX2048_INT4", "0",
                        "Wave-145-D (N97-H52B): opt-in 2LEVEL_BOX2048 outward INT8 super-block + asymmetric INT4 n_ret=3 page-summary index for Pro-VII 4x2M (54.47 MiB compact / 54.60 MiB aligned << 148.725 MiB Opt-A, 0 false prunes; default 0 = off)"),
        detail::mk_bool("NEFON_PRO7_OCULINK_64K_PREEMPT", "0",
                        "Wave-145-D (N97-Neon7 V12-B): opt-in OCuLink ZC_RING_PREEMPT DMA slicer at S*=64 KiB (clamped [64, 128] KiB, hard-rejects unchunked > 256 KiB under active P0; default 0 = off)"),
        detail::mk_bool("NEFON_PRO7_R4_DEFICIT_ARBITER", "0",
                        "Wave-145-D (N96-H43B): opt-in DEFICIT_WEIGHTED_PREEMPT R4 4-tier Pro-VII arbiter (P0/P1/P2/P3, weights 5/3/2 + 3.5 ms aging + paced P0; default 0 = off)"),
        detail::mk_bool("NEFON_B4_PRO7_SLOTWISE_E16", "0",
                        "Wave-146-B (N96-H39B): opt-in Slotwise-Pro7 (DsaDecodeSlotwise=19) + Elastic-16 hot-XTX coordinator (n_sp<=2 && R<=12 packs spilled rows into 1 RPC while XTX stays M<=16; n_sp>=3 || R>12 downshifts fail-closed to Elastic-12; default 0 = off)"),
        detail::mk_bool("NEFON_PRO7_ASYNC_OPTICPAK", "0",
                        "Wave-99 (Invention AX): opt-in async Radeon Pro VII W8A16 (v_dot2_f32_f16) Playwright/B=4 vision overlap queue (~0.35-0.51 ms XTX stall vs 62-95 ms, 0 B permanent XTX VRAM; hard-kills sync single-frame Pro VII offload and fails closed to local XTX OpticPak; default 0)"),
        detail::mk_bool("NEFON_PRO7_SHADOW_HEAD", "0",
                        "Wave-109C: opt-in Radeon Pro VII P7-FP16-ShadowHead sparse Top-512 verification & async entropy/KL alarm (Pro7Opcode 12..13; 0 B extra VRAM when disabled; default 0)"),
        detail::mk_bool("NEFON_PRO7_FOU_B4", "0",
                        "Wave-109C: opt-in Radeon Pro VII FoU-B4 closed-loop branch scoring & HARD_SELECT decision (Pro7Opcode 16; +0 B permanent HBM2, SplitMix64 tie-break; default 0)"),
        detail::mk_bool("NEFON_PRO7_LIVEMEM", "0",
                        "Wave-109C: opt-in Radeon Pro VII P7-LiveMem / MemCards 3.0 (450 cards, 82.95 MiB) & 5L Repo-KV Slab + BC/BD Age-0 Tombstone side-band Online-LSE (Pro7Opcode 17..18; 0 B CoW mutation; default 0)"),
        detail::mk_str("NEFON_WSP2_SURGERY_PATH", "", nullptr,
                       "Wave-108K: optional path to wsp2_surgery_pack_v1.safetensors (S1 Thinkingless 2.0 + S2 Anti-Sycophancy + S4 dead-token rescue; default empty = off, 0 B VRAM)"),
        detail::mk_bool("NEFON_AGSPEC_SAM", "0",
                        "Wave-59: opt-in AGSPEC emission-form live D-SAM + SpecSplice prefix-trie dedup + TLAR gate (default 0)"),
        detail::mk_int("NEFON_AGSPEC_SESSION_WINDOW", "8192", 256, 65536,
                       "Wave-64 Track 5: AGSPEC-SAM cyclic session ring window in tokens (default 8192, range 256..65536)"),
        detail::mk_bool("NEFON_SINKLOOP_AFFINE", "0",
                        "Wave-59: opt-in SinkLoop 4-BOS anchor pinning + pre-RoPE affine calibration for V4 tail-only prefill (default 0)"),
        detail::mk_bool("NEFON_V4_M2_REUSE_M1_TOPK", "0",
                        "Wave-59: opt-in V4 reuse of the m=1 DSA top-K/counts for the read-only m=2 pass (<= 4.50 MiB slab; default 0)"),
        detail::mk_bool("NEFON_V4_READONLY_GHOST", "0",
                        "Wave-59: opt-in V4 read-only ghost m=2 pass (no KV/idx writes; default 0)"),
        detail::mk_bool("NEFON_GRAPH_ANY_ORDER", "0",
                        "Native-Linux pack / A: drop the AQL barrier bit between independent neighbour kernels when a decode graph is captured (HIP only; default 0)"),
        detail::mk_bool("NEFON_GRAPH_TAIL_FUSION", "0",
                        "Native-Linux pack / J: the last workgroup of a projection also runs the residual update and norm behind it, 72 kernels and barriers less per verify pass (needs NEFON_GRAPH_LEVEL_ORDER=1; default 0)"),
        detail::mk_bool("NEFON_GRAPH_TAIL_FUSION_W82_GAPS", "0",
                        "Wave-82 Patch-J gaps G1/G2/G3: opt-in Decensor tail fusion (G1), V4 write-only tail fusion (G2), and M>=1 fp24 dual-read fusion (G3); bit-exact (G1/G2 require NEFON_GRAPH_TAIL_FUSION=1; default 0)"),
        detail::mk_bool("NEFON_GRAPH_TAIL_DECENSOR", "0",
                        "Wave-83 Track 4A: standalone opt-in gate for fusing the 12 Decensor residual-norm updates into Patch-J WideResTail independently of G2/G3 (needs NEFON_GRAPH_LEVEL_ORDER=1 and NEFON_GRAPH_TAIL_FUSION=1; bit-exact; default 0)"),
        detail::mk_bool("NEFON_GRAPH_LORA_TAIL", "0",
                        "Native-Linux pack / L: LoRA stage 1 runs beside its projection and stage 2 as the tail of it, no barrier of their own (decode graphs, needs NEFON_GRAPH_TAIL_FUSION=1; default 0)"),
        detail::mk_bool("NEFON_WIDE_RES_FAST_ROW", "0",
                        "Native-Linux pack / J: residual update and norm for H=3072 with all loads issued at once, same bits as the default kernel (default 0)"),
        detail::mk_int("NEFON_PROMPT_CPU_CACHE_MIB", "0", 0, 4096,
                       "Native-Linux pack / I: RAM for the tokens of unchanged chat messages, also keeps the copy index between calls (64 is plenty for a few agent sessions; default 0 = off)"),
        detail::mk_int("NEFON_SEGMENT_CACHE_MAX_MSG_MIB", "64", 1, 512,
                       "Wave-96 T4: max single-message SegmentTokenCache entry size in MiB (default 64, range 1..512 for 8M prompts)"),
        detail::mk_bool("NEFON_TEKKEN_PARALLEL_ENCODE", "0",
                        "Wave-96 T4: opt-in 16-thread flat-table chunked Tekken BPE encoder for inputs >= 64 KiB (100% bit-exact token IDs; default 0)"),
        detail::mk_bool("NEFON_TEKKEN_BIN_CACHE", "0",
                        "Wave-98 T3: opt-in mmap-friendly binary .tekken.bin cache (MSLOTKB1 + CRC32C + provenance) for fast cold boot (default 0 = JSON parse)"),
        detail::mk_str("NEFON_TEKKEN_BIN_CACHE_DIR", "", nullptr,
                       "Wave-98 T3: optional directory for .tekken.bin cache files (empty = alongside tekken.json, falling back to XDG cache or /tmp)"),
        detail::mk_bool("NEFON_IDLE_GAP_SCHEDULER", "0",
                        "Wave-98 T3: opt-in single low-priority preemptible background scheduler harvesting tool-call idle gaps (0 threads when 0; default 0)"),
        detail::mk_int("NEFON_IDLE_GAP_DELAY_MS", "250", 50, 5000,
                       "Wave-98 T3: idle wait delay in ms after last active request finishes before running background micro-chunks (50..5000; default 250)"),
        detail::mk_bool("NEFON_PERF_AUDIT_HEADER", "0",
                        "Wave-98 T3: opt-in X-MegaSlot-Perf-Audit response header and startup stderr conflict audit across 8 silent-fallback traps (default 0)"),
        detail::mk_bool("NEFON_PREFIX_COW_SPILLED_REUSE", "0",
                        "Wave-96 T4: opt-in generation-tagged CoW spilled-prefix reuse (>=512K->8M 0 B copy/H2D Turn-2 resume) and dead MTP padding compaction (-11.1% prefix block bytes; default 0)"),
        // ---- Wave-101 NimbleChonk verified steals [S1]-[S4] (strictly default 0) ----
        detail::mk_bool("NEFON_GDP_FP64_EXP_DECAY", "0",
                        "Wave-101 [S1]: opt-in 6th-order FP64 Horner Taylor exp(g) for GDP-H3 slow heads (|g| < 0.03125, alpha > 0.969) eliminating compounding __expf drift over 100K-8M tokens (0-ULP vs exp(double); default 0)"),
        detail::mk_bool("NEFON_REASONING_RESTORE_CACHE", "0",
                        "Wave-101 [S2]: opt-in ReasoningRestoreCache + 8-slot rolling pre_gen_pos turn-anchor rewind + last_miss_reason prefix_rescue diagnostics in nemochonk_http_server (default 0)"),
        detail::mk_str("NEFON_REASONING_RESTORE_PATH", "", nullptr,
                       "Optional ReasoningRestoreCache journal path when NEFON_REASONING_RESTORE_CACHE=1 (empty keeps the cache in memory)"),
        detail::mk_int("NEFON_DEFAULT_PREFIX_STATE_MIB", "-1", -1, 1048576,
                       "State ring MiB unless --prefix-ring-gib is explicit (-1 auto, 0 off, 8192 on >=48 GiB hosts)"),
        detail::mk_int("NEFON_PREFIX_PROTECT_RECENT", "3", 0, 100000000,
                       "Number of recent non-root prefix-state entries to protect during eviction independent of reasoning cache (0 uses legacy LRU)"),
        detail::mk_bool("NEFON_NVME_ODIRECT_PIPE", "0",
                        "Wave-101 [S3]: opt-in SSE4.2 seeded CRC32C + O_DIRECT 4-KiB-aligned 2x16 MiB double-buffered Pipe + durable=false batched syncfs() for CowNvmeSpillStore (default 0)"),
        detail::mk_bool("NEFON_NVME_ANCESTOR_GC", "0",
                        "Wave-101 [S4]: opt-in ancestor-superseding NVMe GC skipping redundant prefix spills and unlinking single-child strict-prefix ancestors while preserving branch forks and refcount>1 pins (default 0)"),
        detail::mk_str("NEFON_PREFIX_SPILLED_NVME_DIR", "", nullptr,
                       "Wave-96 T4: optional atomic sparse NVMe spill directory (temp+fsync+rename + CRC32C) for NEFON_PREFIX_COW_SPILLED_REUSE=1 (prevents 1.45M silent truncation; default empty = off)"),
        detail::mk_bool("NEFON_DSA_SUPER4096_8M", "0",
                        "Wave-96 T4: opt-in 2-level Super4096-VRAM (<=16 MiB @ 8M, 0-FN) coarse indexer unlocking NEFON_DSA_PREFILL_SID64_MAX_TOKENS ceiling up to 8,388,608 (default 0)"),
        detail::mk_bool("NEFON_AG_HYBRID_TRANSPORT", "0",
                        "Wave-97 T4 / Invention AG: opt-in position-free NoPE-DSA KV+IdxK suffix transport across middle file edits with bounded GDP-H3 causal healing window (default 0)"),
        detail::mk_bool("NEFON_AG_HYBRID_ALPHA_DKLD_GUARD", "0",
                        "Wave-144-C / N91-Inv25A: opt-in fail-closed (alpha, max_r, delta_kld) safety guard for AG-Hybrid-Transport (default 0 = legacy planner unchanged)"),
        detail::mk_int("NEFON_AG_HEAL_WINDOW_TOKENS", "512", 64, 4096,
                       "Wave-97 T4 / Invention AG: bounded GDP-H3 causal healing suffix window W_heal in tokens (64..4096; default 512)"),
        detail::mk_float("NEFON_AG_MAX_EDIT_RATIO", "0.10", 0.01, 0.35,
                         "Wave-97 T4 / Invention AG: fail-closed maximum edited middle-span ratio max(old_edit, new_edit)/max(T_old, T_new) (0.01..0.35; default 0.10)"),
        detail::mk_bool("NEFON_AG_MONOID_TELEPORT", "0",
                        "Wave-100 T5 / AG-Monoid: opt-in contractive rank-3 Householder-affine monoid state teleportation for exact middle-edit anchor delta propagation and arbitrary-order multi-file RAG assembly (0 B VRAM; default 0)"),
        detail::mk_int("NEFON_AG_MONOID_ANCHOR_HEADS", "79", 1, 768,
                       "Wave-100 T5 / AG-Monoid: number of HL_0>=1000 GDP-H3 anchor heads retaining FP16 M_seg transition matrices (1..768; default 79 = 2.47 MiB host RAM/doc)"),
        detail::mk_bool("NEFON_BATCH_SHARED_COW_PREFIX", "0",
                        "Wave-97 T4: opt-in B=2..4 shared CoW prefix tree prefill deduplication and refcounted block isolation (default 0)"),
        detail::mk_bool("NEFON_BATCH_COW_INTERLEAVE_FSM", "0",
                        "Wave-145-B (N96-H41A): opt-in guarded CoW-under-interleave 4-state FSM (OWNER_PREFILLING -> SEALED_RO -> SHARED -> COW_SPLIT, +FREED) over exact 256-tok blocks; lets a follower attach ONLY to SEALED_RO/SHARED blocks of a still-prefilling slot whose cursor sits exactly on the 256 boundary (bit-exact GDP-H3 fork, 0 RAW/UAF/TVD), falls back to independent prefill otherwise; requires NEFON_BATCH_SHARED_COW_PREFIX=1 and the resumable prefill path (NEFON_B4_PREFILL_INTERLEAVE=1 or NEFON_B4_PREFILL_SUPERBATCH=1); 0 B VRAM; default 0 = OFF (static planner veto unchanged)"),
        detail::mk_bool("NEFON_BATCH_HUGEPAGE_AND_UNLOCK", "0",
                        "Wave-99: opt-in B=2..4 multi-agent Studio unlocks (2-MiB HugePagePinnedPool + native pin for max_batch_slots>1 with disjoint per-slot partitions, 65.5K->262K/524K budget-guarded slot cap lift, shared-LoRA & per-slot grammar batching, safe multi-slot spill guard; default 0)"),
        detail::mk_int("NEFON_BATCH_MAX_SLOT_TOKENS", "65536", 65536, 524288,
                       "Wave-99: per-slot maximum token capacity cap when NEFON_BATCH_HUGEPAGE_AND_UNLOCK=1 (default 65536, range 65536..524288; fail-closed clamped to available VRAM/host-RAM pool capacity)"),
        detail::mk_bool("NEFON_W49A_NATIVE_PIN_COEXIST", "1",
                        "Wave-108H: keep native-Linux 1G/2M HugePagePinnedPool + NEFON_KV_NATIVE_PIN + NEFON_IDX_NATIVE_PIN active under NEFON_W49A_BATCH_DECODE=1 even when NEFON_BATCH_HUGEPAGE_AND_UNLOCK=0 (keeps B=2..4 capped in Hot-VRAM while solo >65K turns run zero-collapse GPU-pinned prefill/decode; default 1)"),
        detail::mk_bool("NEFON_P1C_AUTO_HOT_ALIAS_WITH_REMIRROR", "1",
                        "Wave-108H: auto-enable post-spill P1-C single-shot HBM idx_k prefill aliasing onto idle d_dsa_idx_k_hot_ when outside-arena d_vram_idx_slab_ is 0 MiB, with automatic Dual-Zone [0..min(pos,HOT)) H2D re-mirror before decode (0 B extra VRAM; default 1)"),
        detail::mk_int("NEFON_PRO7_NATIVE_AUTO_MIN_POS", "393216", 0, 8388608,
                       "Wave-108H: auto Dual-GPU decode/stream crossover floor when NEFON_PRO7_MIN_POS=0 and native-pinned whole-graph XTX decode is active (keeps 65K..393K in 0-sync XTX verify_whole/m1_whole and offloads >393K..6.20M to Pro VII 16 GiB HBM2; 0 = legacy hot_vram_tier_tokens floor; default 393216)"),
        detail::mk_bool("NEFON_GRAPH_LEVEL_ORDER", "0",
                        "Native-Linux pack / H: capture decode graphs a second time in dependency levels, so that the MoE branch overlaps the mixer branch (HIP only, includes NEFON_GRAPH_ANY_ORDER; default 0)"),
        detail::mk_int("NEFON_GRAPH_ANY_ORDER_MAX", "4", 1, 7,
                       "Native-Linux pack / A: largest number of kernels that may overlap in one barrier group (default 4)"),
        detail::mk_bool("NEFON_KV_SCRATCH_MIRROR", "0",
                        "Native-Linux pack / B: keep the first KV rows in the idle super-batch scratch during decode and small prefill chunks (0 B extra VRAM; needs host KV; default 0)"),
        detail::mk_bool("NEFON_KV_SCRATCH_MIRROR_SOLO_B4", "1",
                        "Wave-109 E: allow NEFON_KV_SCRATCH_MIRROR=1 to mirror solo slot-0 KV rows into idle prefill scratch inside W49A B=4 servers (0 B extra VRAM; auto-released on prefill/batch/spill; default 1)"),
        detail::mk_int("NEFON_KV_SCRATCH_MIRROR_KEEP", "2048", 64, 2048,
                       "Native-Linux pack / B: scratch rows left to forward_chunk (default prefill chunk; 64 = more KV rows, but every chunk above 64 tokens drops the mirror)"),
        detail::mk_int("NEFON_KV_SCRATCH_MIRROR_EXTRA_MIB", "0", 0, 4096,
                       "Native-Linux pack / B: VRAM added to the mirror, allocated outside the arena (448 = all KV rows of a 262,144-token context in VRAM during decode; default 0)"),
        detail::mk_bool("NEFON_PREFILL_2048_PACK", "0",
                        "Wave-114 C: when 1, relocate the (chunk, SB)-scaled Step-5 activation I/O {d_streams_hi/lo, d_mixed, d_sc_in, d_ffn_in, d_sublayer_y, d_moe_in/out} into ONE outside-arena cudaMalloc so chunk=2048/SB=4096 (or 1024/4096) fits in arena<=22,700 MiB with 14,848/14,848 experts; engages ONLY when the requested pair does not fit in-arena and the pack leaves >= NEFON_PREFILL_2048_PACK_MIN_FREE_MIB free (otherwise byte-identical to legacy; default 0)"),
        detail::mk_int("NEFON_PREFILL_2048_PACK_MIN_FREE_MIB", "1150", 0, 8192,
                       "Wave-114 C: minimum cudaMemGetInfo free VRAM that must remain AFTER the NEFON_PREFILL_2048_PACK cudaMalloc at Step 5 (measured before the later ~364 MiB of V4/Batch-MTP/draft-head outside-arena allocations; W113 live step-5 free ~=1,376-1,382 MiB; 1150 blocks SB>=6144, (2048,4096) needs 228 -> set 1140 to engage deterministically; end-init free drops by the pack bytes, W105 TTM cliff observed near 712 MiB free)"),
        detail::mk_bool("NEFON_DSA_UNION_BITMAP", "0",
                        "Native-Linux pack / C: exact union of the DSA top-k rows in one bitmap kernel instead of 13 radix-sort kernels (host KV only; same rows; default 0)"),
        detail::mk_bool("NEFON_DSA_HOT_DECODE_W90_OPT", "0",
                        "Wave-90 T1: 32K-524K Hot-VRAM DSA decode rocket (SUBWARP=1 0-barrier hist11 + MALL uint4 select + 2-barrier bitmap union; 0 B extra VRAM; default 0)"),
        detail::mk_bool("NEFON_PREFIX_SNAP_INLINE", "0",
                        "Native-Linux pack / D: take the prefix snapshot out of the running prefill pass instead of splitting the pass at the last 256-token boundary (one trunk pass less per turn; default 0)"),
        detail::mk_int("NEFON_DSA_STREAM_KEY_BLOCK", "65536", 65536, 262144,
                       "Native-Linux pack / G: keys per chunk of the prefill indexer (262144 = no chunk merges up to 262,144 tokens, 32 MiB score buffer inside d_shared_big_)"),
        detail::mk_bool("NEFON_KV_NATIVE_PIN", "0",
                        "Native-Linux pack / F: allocate the 4M/8M KV pool from the driver so that decode after the hot-tier spill gathers its rows on the GPU instead of running the CPU attention (native Linux only, pins the whole pool, default 0)"),
        detail::mk_bool("NEFON_KV_NATIVE_PIN_NONCOHERENT", "0",
                        "Wave-73: allocate NEFON_KV_NATIVE_PIN pool with hipHostMallocNonCoherent (HIP only; 2.38x faster host-KV in nlprobe; adds device sync + seq_cst fences at CPU/GPU handoffs; default 0)"),
        detail::mk_bool("NEFON_DSA_LITETOPK_UNION", "0",
                        "Wave-59: opt-in DSA LiteTopK union selection for spec-decode verify packets (default 0)"),
        detail::mk_bool("NEFON_8M_GSK_DOUBLE_BUF", "0",
                        "Wave-59C: opt-in W50 GSK double-buffered slab staging (4096/8192-row ping-pong slots inside the existing idx bounce slices, 0 B extra VRAM; default 0)"),
        detail::mk_int("NEFON_8M_GSK_SLAB_ROWS", "4096", 4096, 8192,
                       "Wave-66: GSK double-buffered slab size in rows (4096 or 8192, clamped to bounce_rows/2 aligned to 512; default 4096)"),
        // ---- Wave-59C/D: V4 adapter launch fusion + DD3 SuperBatch hoists (wired in nemochonk_engine.cu) ----
        detail::mk_bool("NEFON_V4_ADAPTER_FUSE", "1",
                        "Wave-59C: V4 adapter launch fusion (snapshot+K1+wr_read and K2+wr_dual_read in single CTAs, 48->24 launches/pair-step; default 1)"),
        detail::mk_bool("NEFON_V4_SKIP_ON_EFFORT_NONE", "0",
                        "Wave-62: skip V4 m=2 micro-loop via 1-bit v4_active graph key when reasoning_effort=none (exact Base 919-node speed; default 0)"),
        detail::mk_float("NEFON_V4_PROXY_EARLY_EXIT_TAU", "0.0", 0.0, 1.0,
                         "Wave-62: interim proxy early-exit tau running stage15 halt_head once on h_1 (before Pair 0) to drive d_v4_early_stop_ (default 0.0 = off)"),
        detail::mk_bool("NEFON_SB_HOIST_DENSE_FFN", "0",
                        "Wave-59D DD3 hoist #3: 2x4096 fused FP16 Dense FFN (4 dense blocks) staged in dead d_shared_big_ (default 0)"),
        detail::mk_bool("NEFON_SB_HOIST_WO", "0",
                        "Wave-59D DD3 hoist #4: 1x8192 GDP/DSA wo via a 48 MiB FP16 chunk stash at the top of d_shared_big_ (default 0)"),
        // ---- Wave-65: real V4 3x1 loop, effort policy, Opus #18 M-invariant gate, DH16 recycling & async FP16 TTT ring ----
        detail::mk_bool("NEFON_V4_NONE_ADAPTIVE", "0",
                        "Wave-65: allow reasoning_effort=none to run adaptive selective 2x1 gating instead of strict 1x1 bypass (default 0)"),
        detail::mk_bool("NEFON_V4_ALLOW_MACRO", "0",
                        "Wave-65: opt-in macro-loop escalation (3x2/3x4) on high/max/persistent; default 0 keeps Opus #18 3x1"),
        detail::mk_bool("NEFON_V4_LC_USE_SILU", "0",
                        "Wave-65: use SiLU activation instead of clamped ReLU2 inside V4 LC-DMoE (default 0)"),
        detail::mk_float("NEFON_V4_DC_GAMMA", "0.0", 0.0, 2.0,
                         "Wave-65: V4 depth-contrastive extrapolation gain gamma (0.0 = disabled)"),
        detail::mk_float("NEFON_V4_DC_ALPHA", "0.10", 0.0, 1.0,
                         "Wave-65: V4 depth-contrastive companion alpha parameter (default 0.10)"),
        detail::mk_bool("NEFON_V4_GATE_H1_ONLY", "1",
                        "Wave-65 Opus #18: pack M-invariant PreBlock2Gate scalars [0,0,0,effort_scalar] (default 1; 0 = legacy 4-scalar entropy vector)"),
        detail::mk_bool("NEFON_DH16_RECYCLING", "0",
                        "Wave-65: opt-in lossless 128 KiB DH16 token recycling adjacency matrix with BreakEvenGate (default 0)"),
        detail::mk_bool("NEFON_ONLINE_TTT_ASYNC_RING", "0",
                        "Wave-65: opt-in non-blocking 64-slot pinned-FP16 async ring (384 KiB) + 304 KiB snapshot publisher for OnlineDraftTTT (default 0)"),
        detail::mk_int("NEFON_MTP_DENSE_NT_OVERRIDE", "0", -1, 1,
                       "Wave-65/76A: Dense-MTP EXL3 non-temporal load override (-1 = legacy auto, 0 = disable NT for MALL hit [default], 1 = force NT)"),
        detail::mk_bool("NEFON_MTP_INGRAPH_STEP0", "0",
                        "Wave-82 P07a: opt-in in-graph Step-0 MTP completion in verify_whole post-commit tail (0 B VRAM, default 0)"),
        detail::mk_bool("NEFON_V4_SAMPLED_INGRAPH_COMMIT", "0",
                        "Wave-83 Track 2: opt-in in-graph sampled DICE commit on V4 ring/DeltaLog (v_sampled_commit_ring), static in-graph nowait_bias, and V4 unlock for NEFON_MTP_INGRAPH_STEP0 (default 0)"),
        detail::mk_bool("NEFON_DH16_NOWAIT_BIAS", "0",
                        "Wave-83 Track 2: opt-in static device-side hesitation bias inside DH16 draft head matching verify-side nowait_bias during [THINK] (TVD=0, default 0)"),
        detail::mk_bool("NEFON_MTP_INGRAPH_STEP0_DICE", "0",
                        "Wave-84 TB: opt-in S_{t+1} pre-staged seed enabling NEFON_MTP_INGRAPH_STEP0=1 with NEFON_DICE_COUPLED_SEED=1 at T>0 (TVD=0 exact, 0 extra H2D; default 0)"),
        detail::mk_bool("NEFON_MTP_WIDERES_TAP_ENABLE", "0",
                        "Wave-85 T3: enable EAGLE-3 WideRes-Tap MTP-v5 residual adapter (0 = OFF / 0 B VRAM / 0 extra launches)"),
        detail::mk_str("NEFON_MTP_WIDERES_TAP_PATH", "", nullptr,
                       "Wave-85 T3: path to eagle3_wideres_tap_bf16.safetensors (empty = OFF; requires NEFON_MTP_WIDERES_TAP_ENABLE=1)"),
        // ---- Wave-67A / Wave-69 registered runtime flags ----
        detail::mk_bool("NEFON_SB_HOIST_DENSE", "0",
                        "Wave-67A: alias for NEFON_SB_HOIST_DENSE_FFN (2x4096 fused FP16 Dense FFN hoist; default 0)"),
        detail::mk_bool("NEFON_SB_HOIST_GATE", "0",
                        "Wave-67A: opt-in LoRA-safe Gate-only Step 1 SuperBatch hoist (default 0)"),
        detail::mk_bool("NEFON_SB_HOIST_ROUTED_UP", "0",
                        "Wave-67A: opt-in Base routed_up 1x8192 SuperBatch hoist (default 0)"),
        detail::mk_bool("NEFON_V4_ADAPTER_FUSED", "1",
                        "Wave-67A: primary spelling of NEFON_V4_ADAPTER_FUSE (V4 adapter launch fusion; default 1)"),
        detail::mk_bool("NEFON_8M_GSK_SID_PRUNE", "0",
                        "Wave-67A: opt-in 8M GSK SID active-block pruning (default 0)"),
        detail::mk_int("NEFON_AQL_REPLAY", "0", 0, 3,
                       "Wave-67A/77/81: opt-in AMDKFD HSA AQL replay mode (0=hipGraphLaunch, 1=Tier1System, 2=Tier2Coalesced w/ 8-bank done_bank remap, 3=Tier3DualQueueForkJoin)"),
        detail::mk_int("NEFON_V4_DC_GAMMA_ALLOW_UNSAFE", "0", 0, 1,
                       "Wave-67A: Opus #19 kill-guard override allowing non-zero NEFON_V4_DC_GAMMA (default 0)"),
        // ---- Wave-70B registered runtime flags ----
        detail::mk_bool("NEFON_SCHNELLSPUR", "0",
                        "Wave-70: opt-in lossless Schnellspur long-copy burst verification (K=16..64; default 0)"),
        detail::mk_bool("NEFON_V4_DSA_RO_SKIP_KV", "1",
                        "Wave-70B Astra #4B: skip dead wk/wv/idx_wk projections on read-only V4 DSA m>=2 passes (default 1; 0 = legacy)"),
        detail::mk_int("NEFON_EXL3_GDP_PREROT", "0", 0, 2,
                       "Wave-71A Astra #2B: opt-in pre-rotated shared-x WHT-128 reuse across multi-output EXL3 projections (0=off, 1=auto, 2=force; default 0)"),
        detail::mk_bool("NEFON_EXL3_ROUTED_UP_PRENORM", "0",
                        "Wave-71A Astra #2C: opt-in pre-normalized + pre-rotated routed_up EXL3 dispatch eliminating redundant per-CTA RMSNorm/WHT (default 0)"),
        detail::mk_bool("NEFON_MOE_VERIFY_OVERLAP", "1",
                        "Wave-71A Astra #1: concurrent routed-MoE verify fork/join overlapping Mixer+SharedExpert (default 1)"),
        // ---- Wave-73 registered runtime flags ----
        detail::mk_int("NEFON_EXL3_MOE_2N_GRID", "0", 0, 2048,
                       "Wave-73 Track 1: target CTA count for 2n routed MoE decode kernels (0=legacy 192, 1=auto 768, >=48=explicit)"),
        detail::mk_bool("NEFON_EXL3_MOE_2N_TUNED", "0",
                        "Wave-73 Track 1: coalesced 1-load + deep vmcnt(3)/vmcnt(1) + 16 CTA/WGP tuned 2n routed MoE kernels (default 0)"),
        detail::mk_int("NEFON_EXL3_KGRID_FULLWAVE", "0", 0, 2,
                       "Wave-73 Track 2: full-wave k_grid for N=3072 EXL3 decode (0=legacy 144 CTAs, 1=288 CTAs, 2=96 CTAs)"),
        detail::mk_int("NEFON_GDP_H3_FULL_VERIFY", "0", 0, 3,
                       "Wave-73/81 Track 2: fuse PrepareQK+HalfDV+gate_and_norm into single launch (0=off, 1=Full M2..4, 2=Full M1..8, 3=Wave-81 48-CTA FusedHalfDV48)"),
        detail::mk_bool("NEFON_GDP_H3_SPLIT_W81", "0",
                        "Wave-81: opt-in 48-CTA SplitHalfDV replacement for H3Stage::HalfDV (75/83 VGPR, 2.6 KiB LDS; default 0)"),
        detail::mk_bool("NEFON_GDP_H3_FUSED48", "0",
                        "Wave-81: opt-in single-launch 48-CTA FusedHalfDV48 replacement for PrepareQK+HalfDV+gate_and_norm (alias for NEFON_GDP_H3_FULL_VERIFY=3; default 0)"),
        detail::mk_bool("NEFON_GDP_H3_VERIFY_OPT", "0",
                        "Wave-85: opt-in VOPD-free GDP-H3 decode/verify optimization (fixed FusedHalfDV48 <=120 VGPR + LDS gate reuse + 96-CTA QuarterDV READ_ONLY_GHOST + fast DeltaLog commit; default 0)"),
        detail::mk_bool("NEFON_GDP_H3_FLUSH4_RESET", "0",
                        "Wave-144-C / N91-Inv21C: opt-in zero-VRAM GDP-H3 flush4 (gamma=4) task-reset decay pulse on fast heads only (default 0; preserves slow heads and conv state; 0 graph-key growth)"),
        detail::mk_bool("NEFON_W144_GDP3_HETSTATE_INT8", "0",
                        "Wave-144-C / N93-H17A: opt-in zero-SVD het-precision ak5_gdp3_ring (FP32 slow-79 + INT8_SYM fast-689 + het-conv, ~10.05 MiB, 3.005x, R_max=12 in 128 MiB; default 0)"),
        detail::mk_bool("NEFON_ROUTER_TOPK_FAST", "0",
                        "Wave-73 Track 2: coalesced float4 + in-register rank-sort 512E router top-K kernel (default 0)"),
        detail::mk_int("NEFON_ROUTER_MOE_PLAN_FUSE", "0", 0, 2,
                       "Wave-81: opt-in fused router_topk + exl3_moe_group_experts (-28 launches/barriers per verify step; 0=off, 1=router+plan, 2=router+plan+WHT128 prerot; default 0)"),
        // ---- Wave-88 T2: GDP-Spectral-Anchor (breaker-gated [THINK] loop-killer, default OFF) ----
        detail::mk_bool("NEFON_GDP_SPECTRAL_ANCHOR", "0",
                        "Wave-88 T2: opt-in breaker-gated GDP-H3 Band(HL<hl_max) write-freeze (beta=0, alpha*=alpha_damp) triggered on soft [THINK] loops before hard close (0 B when off; default 0)"),
        detail::mk_float("NEFON_GDP_SPECTRAL_ANCHOR_HL_MAX", "100.0", 0.0, 1000000.0,
                         "Wave-88 T2: GDP-H3 decay half-life cutoff (tokens) for spectral-anchor loop band mask (default 100.0; leaves all HL>=200 needle heads 0-ULP untouched)"),
        detail::mk_float("NEFON_GDP_SPECTRAL_ANCHOR_ALPHA_DAMP", "0.95", 0.5, 1.0,
                         "Wave-88 T2: multiplicative alpha damping applied alongside beta=0 on masked Band(HL<hl_max) heads during active recovery pulse (clamped [0.5, 1.0]; default 0.95)"),
        detail::mk_str("NEFON_GDP_SPECTRAL_ANCHOR_MASK_PATH", "", nullptr,
                       "Wave-88 T2: optional override path for GDP-Spectral-Anchor 96 B bitmask (raw binary, hex, or 0/1 text; default empty = auto-computed from A_log/dt_bias at boot)"),
        // ---- Wave-74 registered runtime flags ----
        detail::mk_int("NEFON_EXL3_MULTI_KG2", "0", 0, 2,
                       "Wave-74 Track B: GDP 4-out full-wave split-K + bias-free 4b decode + swizzled s_x ds_load_b128 (0=legacy k_grid=4, 1=k_grid=2/288 CTAs, 2=k_grid=1/144 CTAs)"),
        detail::mk_bool("NEFON_LM_HEAD_654_DOT2", "0",
                        "Wave-74 Track B: opt-in lm_head_tiered_654_fast_argmax dot2 + 16-bit hash + 256-thread (10 w/S at BM=4; default 0)"),
        // ---- Wave-89 T5: M854 int8_sym zero-LDS Tier-0 + Router-PhantomFold INT8 (all default 0) ----
        detail::mk_bool("NEFON_LM_HEAD_854_INT8_SYM", "0",
                        "Wave-89 T5: opt-in M854 Tier-0 per-row symmetric INT8 zero-LDS lm_head path (267.56 MiB iso_854 / 253.13 MiB safe_pareto_854; default 0)"),
        detail::mk_bool("NEFON_ROUTER_PHANTOMFOLD_INT8", "0",
                        "Wave-89 T5: opt-in Router-PhantomFold PhTr+MC per-row symmetric INT8 across all 28 MoE routers (+41.78 MiB VRAM freed, 2x less router HBM; default 0)"),
        detail::mk_str("NEFON_ROUTER_INT8_PATH", "", nullptr,
                       "Wave-89 T5: optional pre-folded PhTr+MC INT8 router safetensors sidecar; empty = boot-time per-row INT8 quantization from BF16 gate.weight"),
        detail::mk_int("NEFON_LM_HEAD_654_DOT2_W86_OPT", "0", 0, 2,
                       "Wave-86 T2: opt-in lm_head_654_dot2 gfx1100 kernel (0=legacy 1152x256, 1=576x512 16w/SIMD + cross-pair prefetch + stage2_576, 2=1152x256 + cross-pair prefetch; default 0)"),
        detail::mk_int("NEFON_W363_FP8_W86_OPT", "0", 0, 3,
                       "Wave-86 T2: opt-in vectorized/unrolled w363_fp8_linear_multi_decode (0=legacy, 1=auto 384/192/128x4, 2=128x4 unrolled bit-exact, 3=128x2 304WG; default 0)"),
        detail::mk_bool("NEFON_EXL3_5B_FULLWAVE", "0",
                        "Wave-74 Track B: opt-in 5-bit EXL3 full-wave split-K (576->384 Dense W1/W2, 384->192 Shexp/DSA 5b; Patch J intact; default 0)"),
        detail::mk_bool("NEFON_V4_TAU0_FAST", "1",
                        "Wave-74 Track A: tau==0 V4 3x1 fast cascade skipping dead row_gate/pair_es checks (default 1)"),
        detail::mk_bool("NEFON_V4_ZERO_COPY_Z1R1", "1",
                        "Wave-74 Track A: zero-copy V4 m1 z1/r1 capture redirecting MoE inputs directly to speed buffers (default 1)"),
        detail::mk_bool("NEFON_TAIL_FUSION_ARGMAX_LEVEL", "1",
                        "Wave-74 Track A: Patch J f.last=argmax(base_level) overlap fix for Shexp W1 + routed_up (default 1)"),
        detail::mk_bool("NEFON_DECENSOR_FUSED_WR", "1",
                        "Wave-74 Track A: fused FP24 wide_res write+decensor+dual_read & block-0 init+read hotspot kernels (default 1)"),
        // ---- Wave-75 registered runtime flags ----
        detail::mk_bool("NEFON_EXL3_MOE_W2_2N_ALL_LDS", "0",
                        "Wave-75 Track 1: opt-in LDS staging for cnt>=1 in W2 2n (default 0; +0.13 ms on gfx1100 vs hot-L2 __ldg)"),
        detail::mk_bool("NEFON_EXL3_MOE_SORT_CNT_DESC", "1",
                        "Wave-75 Track 1: cnt-descending unique-expert warp-ballot sort for routed MoE 2n wave-tail balance (default 1)"),
        detail::mk_bool("NEFON_EXL3_MOE_W1_2N_V2", "0",
                        "Wave-75 Track 1: opt-in W1 2n V2 with raw_buffer_load_b32 & XOR-2 s_x swizzle (default 0; +0.14 ms on gfx1100)"),
        detail::mk_bool("NEFON_GRAPH_W363_KNOWN", "1",
                        "Wave-75 Track 1: classify W363Fp8Args as known in Patch H graph_any_order eliminating 13 opaque serialization walls (default 1)"),
        detail::mk_bool("NEFON_GRAPH_MTP_KNOWN", "0",
                        "Wave-83 Track 5: disjoint 4 MiB MTP scratch slices + exact EXL3 partials/MtpNormTail spans in graph_any_order (0 B extra VRAM; default 0)"),
        detail::mk_bool("NEFON_GRAPH_TRUNK_SCRATCH_NARROW", "0",
                        "Wave-106 Track 9: opt-in trunk decode (M<=8) EXL3 partials/rotation byte-span narrowing in graph_any_order, disjoint mixer scratch slots inside d_scratch_bf16_[0..36 MiB), and routed_scratch(M) for rd_gate_fused_exl3/launch_gate/lc_sc (0 B extra VRAM; default 0)"),
        detail::mk_bool("NEFON_MTP_GRAPH_OPT", "0",
                        "Wave-83 Track 5: bit-exact M=1 MTP fusions (DH16 stage1+stage2+turbo_v3_gate, routed_norm+up, EXL3+dual/add/add2 RMSNorm tails; default 0)"),
        detail::mk_bool("NEFON_MTP_W89_TURBO", "0",
                        "Wave-89 Track 1: lossless M=1 MTP sub-0.18ms rocket (PairNorm+mtp_linear+DualNorm, MoE NT=0 + fused W1+ReLU2+W2, 1-launch DIG-16K idx+qprep+remap, 1-launch MQA+reduce, inline DIG phys_slot, DH16 fused w/ EDM; 0 B extra VRAM; default 0)"),
        detail::mk_bool("NEFON_B4_DSA_MQA_M12_FUSED_REDUCE", "0",
                        "Wave-140-A: DSA MQA M=12 full-occupancy fused last-CTA split-reduce (kvreuse<true> + split_reduce -> 1 launch, -8 launches/step over 8 DSA layers; want_s 5->8 = 96 CTAs = 100 % of 96 CUs, same split_m/l/o scratch (M*n_heads*want_s <= 2048 slots), 512 B self-resetting __device__ arrival counters, graph-replay safe; 0-ULP vs legacy reduce for identical splits; default 0 = legacy bit-identical)"),
        detail::mk_bool("NEFON_DSA_MQA_FAST_PAR", "0",
                        "Wave-75 Track 1: opt-in head-group parallel + exp2f DSA sparse MQA k4v2 decode kernel (default 0)"),
        detail::mk_int("NEFON_DSA_MQA_QGROUPS", "0", 0, 16,
                       "Wave-75 Track 1: Q-head CTA groups for DSA sparse MQA k4v2 (0=auto: 1 if FAST_PAR=0 else 8; accepts 1|2|4|8|16)"),
        detail::mk_bool("NEFON_IDX_NATIVE_PIN", "0",
                        "Wave-75 Track 2: driver-pinned noncoherent 4.5 GiB DSA indexer pool (default follows NEFON_KV_NATIVE_PIN on native Linux)"),
        detail::mk_int("NEFON_IDX_VRAM_SLAB_MIB", "72", 0, 256,
                       "Wave-75 Track 2: outside-arena VRAM indexer slab in MiB for post-spill K2-warm prefill (default 72 = 1M single-shot when idx native pin active, 0=off; up to 256 with NEFON_HOT_PLUS_MFLASH_SLAB=1)"),
        detail::mk_bool("NEFON_SCHNELLSPUR_V4_ROUTE_A", "0",
                        "Wave-75 Track 2: opt-in lossless two-stage Schnellspur draft-then-V4-verify across effort=low/high/max (default 0)"),
        detail::mk_bool("NEFON_SCHNELLSPUR_SAMPLED", "0",
                        "Wave-89 Track 3: opt-in lossless TVD=0 point-mass speculative rejection sampling for Schnellspur (T>0, min_p, top_p, top_k, nowait_bias, penalties, grammar; default 0)"),
        detail::mk_bool("NEFON_SCHNELLSPUR_V4", "0",
                        "Wave-89 Track 3: opt-in single-pass V4 2x1/3x1 Schnellspur burst verification (K=8..32, sliced DeltaLog-Ghost, fail-closed on macro r=2 / v4_scratch_rows<M; default 0)"),
        // ---- Wave-76A registered runtime flags ----
        detail::mk_bool("NEFON_V4_BANK_BF16", "0",
                        "Wave-76A Track 2 (F4B): opt-in BF16 V4 bank_micro with 48-CTA tiled kernels + fused combine(m=2)+reentry(m=3) (default 0)"),
        detail::mk_str("NEFON_PREFIX_FP_OVERRIDE", "", nullptr,
                       "Wave-76A Track 2 (Opus #23 IntactKV): optional 32-hex Hash128 override for prefix spill-dir fingerprint matching (use isolated --prefix-spill-dir)"),
        // ---- Wave-76B registered runtime flags ----
        detail::mk_bool("NEFON_GDP_DELTALOG", "0",
                        "Wave-76B Track 1 (Frontier 3): opt-in DeltaLog-GDP3 Stage A (1-slot m=0 in-place + 1-launch 32L commit + DeltaLog V4 READ_ONLY_GHOST, -101 MiB VRAM; default 0)"),
        detail::mk_bool("NEFON_GDP_DELTALOG_BATCH", "0",
                        "Wave-84 Track C: opt-in DeltaLog-GDP3 on MAX_BATCH>1 servers (keeps live sequence slots 0..B-1 + adds 12.20 MiB slot-0 DeltaLog so solo B=1 verify & V4 3x2 rtr_ro stay unlocked; default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W2_IU8_215", "0",
                        "Wave-76B Track 2: opt-in routed-MoE prefill W2 IU8 WMMA for mixed w2_mode==215 & w2_mode==2 (Core v7++; default 0)"),
        detail::mk_bool("NEFON_EVICT_CAPTURE_GUARD", "1",
                        "Wave-76B Track 2: guard CostBasedDraftPlanner latency EMA against one-time cold HIP graph-capture spikes (default 1)"),
        detail::mk_bool("NEFON_EVICT_UTILITY_V2", "0",
                        "Wave-84 TB: opt-in utility-per-ms M=2..6 CostBasedDraftPlanner with unobserved-width scaling and periodic upward-K probing when K=1 acceptance is high (default 0)"),
        detail::mk_bool("NEFON_LORA_BORN_RULE", "0",
                        "Wave-76B Track 2 (Modell Top-5 #2): opt-in Born-Rule L2 amplitude gating (sqrt-normalized weights) for multi-slot Runtime LoRA (default 0)"),
        // ---- Wave-77 registered runtime flags ----
        detail::mk_bool("NEFON_V4_MACRO_RTR_RO", "0",
                        "Wave-77 Track 1 (Frontier 4C): opt-in V4 3x2 rtr_ro macro pass (macro_k_micro=1, dsa_read_only, DeltaLog-Ghost all 32 GDP layers; default 0)"),
        detail::mk_bool("NEFON_V4_FASTLOOP_M8", "0",
                        "Wave-114-B: opt-in FastLoop (arXiv:2612.43564) Mixed-Depth M=8 wavefront host-side control plane. Read-only observer behind the V4 3x2 r=1 + r=2 verify: per-step eligibility (B=1, M=4, no Pro VII remote, effort high/max/persistent, no grammar mask, +0 B VRAM proof), exact 2-slot prefix commit/rollback shadow (a=n_acc+1) and /health + /api/stats telemetry (fastloop_m8_steps/lookahead_hits/rollbacks/reject_reason). 0 kernel, graph, token or VRAM change; falls back to the sequential passes whenever ineligible (default 0)"),
        detail::mk_bool("NEFON_V4_FASTLOOP_M8_EXEC", "0",
                        "Enable eager solo V4 greedy M=4+4 execution with FASTLOOP_M8_FUSED. Requires DeltaLog, fixed macro depth and shadow capacity. Default off."),
        detail::mk_bool("NEFON_V4_FASTLOOP_M8_GRAPH", "0",
                        "Capture each FastLoop M=8 round (r=2 front, MTP draft, r=1 back) as one graph with no host sync inside the round. Requires NEFON_V4_FASTLOOP_M8_FUSED=1 and NEFON_V4_FASTLOOP_M8_EXEC=1. Default off."),
        detail::mk_bool("NEFON_V4_FASTLOOP_M8_FUSED", "0",
                        "Build and validate the solo FastLoop M=8 plan. Execution also requires NEFON_V4_FASTLOOP_M8_EXEC=1. Default off."),
        detail::mk_float("NEFON_V4_MACRO_TAU", "0.0", 0.0, 1.0,
                         "Wave-77 Track 1: Stage-1.5 halt threshold for selective V4 3x2 r=2 macro escalation (0.0 = unconditional when NEFON_V4_MACRO_RTR_RO=1)"),
        detail::mk_bool("NEFON_V4_MACRO_ENABLE_HIGH", "1",
                        "Allow High effort to escalate to r=2 when macro is enabled"),
        detail::mk_float("NEFON_V4_MACRO_TAU_HIGH", "-1.0", -1.0, 1.0,
                         "HIGH Stage-1.5 threshold (<0 inherits NEFON_V4_MACRO_TAU, 0 unconditional, >0 adaptive)"),
        detail::mk_float("NEFON_V4_MACRO_TAU_MAX", "-1.0", -1.0, 1.0,
                         "MAX Stage-1.5 threshold (<0 inherits NEFON_V4_MACRO_TAU, 0 unconditional, >0 adaptive)"),
        detail::mk_float("NEFON_V4_MACRO_TAU_PERSISTENT", "-1.0", -1.0, 1.0,
                         "PERSISTENT Stage-1.5 threshold (<0 inherits NEFON_V4_MACRO_TAU, 0 unconditional, >0 adaptive)"),
        detail::mk_bool("NEFON_V4_MACRO_P0B_HOOKS", "0",
                        "Wave-84 Track F: opt-in r=2 PassBlockAttnRes + PerBlockPassFiLM parity hooks for Session-2 V4 3x2 rtr_ro adapters (default 0)"),
        detail::mk_bool("NEFON_V4_MACRO_P0B_FULL", "0",
                        "Wave-85 T2: opt-in full P0-B parity hooks (pass_attnres, pass_film, dsa_qo_p2, dsa_qo_ref, marlin_bridge, good_readers, sinkloop_affine; 208/208 tensors, default 0)"),
        detail::mk_bool("NEFON_V4_MACRO_R2_W91_OPT", "0",
                        "Wave-91 T2: opt-in zero-KL-drift V4 3x2 rtr_ro optimizations (skip dead Pass-1 lm_head/argmax/vh-copy at TAU=0 & duplicate Pass-1 MTP at TAU>0, fused wr_write_film_dual_read_fp24 for p0b_film, batched 2-launch DIG-MTP KV/idx_k stores; default 0)"),
        detail::mk_float("NEFON_MTP_RWF_W", "0.0", 0.0, 0.25,
                         "Wave-77 Track 1 (Modell Top-5 #1): opt-in Residual-Weight Fusion blending already-computed MTP-4b logits into trunk logits (default 0.0)"),
        detail::mk_float("NEFON_WIENER_ALPHA", "1.0", 0.5, 1.0,
                         "Wave-77 Track 1 (Modell Top-5 #1): opt-in Wiener logit shrinkage factor prior to sampling/min-p (default 1.0 = off)"),
        // ---- Wave-77B registered runtime flags ----
        detail::mk_bool("NEFON_AQL_MTP_DRAFT", "1",
                        "Wave-77B Track 1: run MTP draft graphs on 1-Queue Tier2Coalesced HSA AQL replay whenever NEFON_AQL_REPLAY > 0 (default 1)"),
        detail::mk_bool("NEFON_AQL_ZEROSYNC_BRIDGE", "0",
                        "Wave-81 Track 2: opt-in 4-KiB coherent NefonAqlBridgePage + hip_stream_dirty_ guard skipping steady-state H2D/Memset/D2H & cudaStreamSynchronize under NEFON_AQL_REPLAY>0 (default 0)"),
        detail::mk_bool("NEFON_AQL_SHARED_QUEUE_POOL", "0",
                        "Wave-81 Track 2: opt-in process-shared HsaReplayQueue pool per PCI BDF + dirty-flagged VRAM kernarg BAR flush skip under NEFON_AQL_REPLAY>0 (default 0)"),
        detail::mk_bool("NEFON_AQL_ADAPTIVE_WAIT", "0",
                        "Wave-81 Track 2: opt-in EMA-guided 2-phase HSA_WAIT_STATE_ACTIVE/BLOCKED completion wait under NEFON_AQL_REPLAY>0 (default 0)"),
        detail::mk_bool("NEFON_AQL_BATCH_DECODE", "0",
                        "Wave-81 Track 2: opt-in 1-Queue AQL-2 replay for forward_batch_decode (B=2..4) under NEFON_AQL_REPLAY>0 (default 0)"),
        detail::mk_bool("NEFON_AQL_VRAM_KERNARGS", "1",
                        "Wave-85: place persistent HSA AQL kernarg slabs in coarse-grained local GDDR6 VRAM instead of PCIe system DDR5 (default 1)"),
        detail::mk_int("NEFON_AQL_FENCE_OPT", "0", 0, 2,
                       "Wave-85: opt-in AQL fence scope optimization under NEFON_AQL_REPLAY>=2 (0=conservative [default], 1=HSA post-barrier root SYSTEM acquire dedup, 2=gfx1100 GL2-coherent intra-graph AGENT release elision)"),
        detail::mk_bool("NEFON_AQL_FAST_PRESET", "0",
                        "Wave-85: opt-in umbrella preset enabling NEFON_AQL_ZEROSYNC_BRIDGE + NEFON_AQL_ADAPTIVE_WAIT + NEFON_AQL_SHARED_QUEUE_POOL + NEFON_AQL_FENCE_OPT>=1 unless individually overridden (default 0)"),
        detail::mk_bool("NEFON_AQL3_LMHEAD_MTP_OVERLAP", "0",
                        "Wave-92 T3: opt-in coarse 1-fork/1-join AQL-3 tail overlap (lm_head on Q0 || data-independent MTP Step-0 prep on Q1) + batched dig_mtp 2M->2 KV store in verify_whole (requires NEFON_AQL_REPLAY>=2; default 0)"),
        // ---- Wave-143-E (INV-24B): B=4 M=12 Zero-hipGraphExec Static HSA AQL-2 Replay ----
        detail::mk_bool("NEFON_B4_AQL2_ZERO_EXEC", "0",
                        "Wave-143-E (INV-24B): opt-in zero-hipGraphExec static AQL-2 replay for B=4 M=12 spill-graphs (requires Wave-85 fast preset: VRAM kernargs, fence_opt=2, shared queue pool; default 0)"),
        detail::mk_int("NEFON_B4_AQL2_RING_SIZE", "8192", 4096, 32768,
                       "Wave-143-E (INV-24B): configurable power-of-two HSA AQL-2 ring capacity for B=4 M=12 replay (default 8192, range 4096..32768)"),
        detail::mk_bool("NEFON_B4_AQL2_ZERO_EXEC_LIVE", "0",
                        "Wave-145-A Pillar 1 (W143-E live wiring): opt-in zero-hipGraphExec B=4 AQL-2 replay on the live batch_decode graph cache. With NEFON_AQL_REPLAY>0 + NEFON_AQL_BATCH_DECODE=1, a capture whose exported plan is pure-kernel (no Memset/Memcpy, all COV5 kernargs packed) and whose W143-E policy validates (Wave-85 fast preset) builds its AQL session BEFORE the instantiate, skips cudaGraphInstantiate entirely and destroys cudaGraph_t at once (0 B hipGraphExec_t VRAM). Any doubt fails closed to the legacy instantiate. A zero-exec slot that hits an AQL NotSubmitted (0 packets rung) re-runs the body uncaptured; cudaGraphLaunch(nullptr) is never reached; SubmittedUnknown quarantines as before. Telemetry: b4_aql2_zero_exec_{enabled,captures,replays,fallbacks,instantiates_skipped,reject_reason,evictions}. Default 0 = bit-identical"),
        detail::mk_bool("NEFON_B4_AQL2_VERIFY_ZERO_EXEC", "0",
                        "Wave-153-A Pillar 1: opt-in zero-hipGraphExec static AQL-2 replay on batch_verify_graph_cache_ (requires NEFON_AQL_REPLAY>0 + Wave-85 fast preset: VRAM kernargs, fence_opt>=2, shared queue pool). Pure-kernel plans build an AQL session before instantiate, skip cudaGraphInstantiate (freeing ~40..150 MiB hipGraphExec_t VRAM), and replay synchronously via GraphKind::Verify before D2H readback (0 RAW/WAW hazard). Any doubt fails closed to legacy cudaGraphInstantiate/cudaGraphLaunch. Default 0 = bit-identical"),
        detail::mk_bool("NEFON_MULT_KV_SHADOW", "0",
                        "Wave-77B Track 2 (Opus #19 5B): opt-in zero-mutation Multiplicity KV shadow-log telemetry for repeated >=16-tok spans (default 0)"),
        // ---- Wave-78 & Wave-79B registered runtime flags ----
        detail::mk_float("NEFON_V4_MAX_AUTO_TAU", "0.0", 0.0, 1.0,
                         "Wave-78 Track 2: default PreBlock2Gate tau for effort=max/persistent (default 0.0 unlocks 40 V4 fusions)"),
        detail::mk_bool("NEFON_DSA_DUAL_ZONE_IDX", "1",
                        "Wave-78 Track 3B: split post-spill decode indexer across Hot-VRAM [0..H) + PCIe [H..seq) instead of abandoning Hot-VRAM (default 1)"),
        detail::mk_bool("NEFON_DSA_STR_POINTER_COPY", "0",
                        "Wave-82 P07b: opt-in 1-warp NoPE-DSA pointer-copy OOV rescue & contiguous continuation in MTP drafting (0 B VRAM, TVD=0, default 0)"),
        // ---- Wave-96 T3: TKM-MTP + SA-HCB Anti-Loop + Smooth Gumbel alpha_h(T) ----
        detail::mk_bool("NEFON_MTP_TKM_MIRROR", "0",
                        "Wave-96 T3: opt-in Trunk-TopK-Mirrored MTP replacing 16K IdxK cache (-1.125 MiB) with 2048-row K4V2 mirror (512 KiB VRAM, -0.625 MiB net) + linear DDR5 HugePage-Pin archive (default 0)"),
        detail::mk_bool("NEFON_SA_HCB_ANTILOOP", "0",
                        "Wave-96 T3: opt-in 3-layer 0.00ms SA-HCB anti-loop (CompactTokenSAM + Sentence SimHash-64 + h_39 JL-64) coupled to GDP-Spectral-Anchor & NoPE-DSA duplicate-cycle span mask (default 0)"),
        detail::mk_bool("NEFON_DSA_GUMBEL_ALPHA_SCALE", "0",
                        "Wave-96 T3 + AJ4/AJ5: opt-in smooth 64K->8M Inverse-Mills alpha_h(T)=clamp(1+beta_h*max(0,lambda_mills(T)-2.2522),0.55,1.45) on retrieval heads + HL>=1000 prefill beta-deadzone (default 0)"),
        detail::mk_float("NEFON_DSA_GUMBEL_BETA", "0.0", -0.5, 0.5,
                         "Wave-96 T3 + AJ4/AJ5: optional signed uniform beta override in [-0.5,0.5] for NEFON_DSA_GUMBEL_ALPHA_SCALE on the retrieval-head mask (0.0 = per-head derived slope, <0 cools, >0 warms)"),
        // ---- Wave-97 T1: HSR Horizon-Speculative Retrieval + AK5 Host-RAM GDP3 Excision Ring (all default 0) ----
        detail::mk_bool("NEFON_HSR_HORIZON_SPEC", "0",
                        "Wave-97 T1: opt-in Horizon-Speculative Retrieval (HSR) exact TVD=0 two-timescale long-context self-speculation borrowing unused d_shared_big_ tail for GDP3 snapshot (0 B extra permanent VRAM, default 0)"),
        detail::mk_int("NEFON_HSR_MAX_K1", "16", 4, 24,
                       "Wave-97 T1: max inner VRAM-only mFlashKV draft horizon K_1 for HSR Dinkelbach controller (4..24, default 16)"),
        detail::mk_float("NEFON_HSR_DRIFT_TAU", "0.18", 0.05, 0.5,
                         "Wave-97 T1: DSA query-cosine drift threshold delta_r=1-cos(q_cur,q_anchor) triggering HSR early flush (0.05..0.5, default 0.18)"),
        detail::mk_bool("NEFON_AK5_GDP3_EXCISION_RING", "0",
                        "Wave-97 T1: opt-in AK5 4-slot pinned Host-RAM GDP3 loop-excision snapshot ring (4 x ~31.65 MiB host when ON, 0 B VRAM, 0 B RAM when OFF, default 0)"),
        detail::mk_int("NEFON_AK5_RING_INTERVAL", "1024", 256, 4096,
                       "Wave-97 T1: token interval between async D2H GDP3 snapshots into the 4-slot AK5 Host-RAM ring (256..4096, default 1024)"),
        detail::mk_int("NEFON_AK5_SHORT_SPAN_INTERVAL", "0", 0, 64,
                       "Wave-133-C: opt-in short-span AK5 snapshot interval for monotone-oracle rewind (0=OFF legacy 256..4096 path; when enabled clamped [8,64], recommended 12; 0 B XTX VRAM, default 0)"),
        // ---- Wave-98 T1: Dual-CCD 96 MiB 3D V-Cache Temporal-Lookahead 2M-8M CPU Co-Indexer (default 0) ----
        detail::mk_bool("NEFON_DSA_DUALCCD_VCACHE_COINDEX", "0",
                        "Wave-98 T1: opt-in 14-physical-core Dual-CCD (CCD0 {1..6} 96 MiB V-Cache prefetch <=64 MiB + CCD1 {8..15} high-clock) lock-free 0-FN AVX-512 INT4 2M-8M CPU co-indexer (0 threads when OFF, default 0)"),
        // ---- Wave-99 Patch 01: Invention AW (SPRT-Latent-Backtrack) + UAM-Tree x WSS-MoE (A3B2) (all default 0) ----
        detail::mk_bool("NEFON_SPRT_LATENT_BACKTRACK", "0",
                        "Wave-99 Patch 01 (Invention AW): opt-in Wald-SPRT + Page-CUSUM latent derailment detector over rolling checkpoints coupled to AK5 GDP3 rollback + AK5b 1-step junction ban + AR forward-progress veto (0 B VRAM, default 0)"),
        detail::mk_int("NEFON_SPRT_CHECKPOINT_STRIDE", "32", 16, 128,
                       "Wave-99 Patch 01 (Invention AW): token stride between SPRT-Latent-Backtrack checkpoints (16..128, default 32)"),
        detail::mk_bool("NEFON_UAM_TREE_A3B2", "0",
                        "Wave-99 Patch 01: opt-in UAM-Tree x WSS-MoE balanced M=6 sibling tree A3B2 (parent={-1,0,1,2,0,4}) enabled when WSS-MoE eps>=0.25 or uncertain fork p1 in [0.30,0.72] & p2>=0.15 (TVD=0, fail-closed, default 0)"),
        // ---- Wave-100 T2: APSC-HSR + BLP-Cert & Tri-Stage BP-CTC (all default OFF) ----
        detail::mk_bool("NEFON_HSR_APSC_PIPELINE", "0",
                        "Wave-100 T2: opt-in APSC-HSR + BLP-Cert asynchronous G=8 micro-batched 8L (q_draft,w_draft) streaming into 14T DualCcdVcacheCoIndexer + 16-bin Cauchy-Schwarz Pareto supershortlist (K_sup=4096) & exact 0-FN block-localized fallback (0 B extra VRAM, 100% TVD=0, default 0)"),
        detail::mk_bool("NEFON_PERSISTENT_BP_CTC", "0",
                        "Wave-100 T2: opt-in Tri-Stage BP-CTC for effort=max/persistent unlocking SpecDepth (allow_persistent) + Verbatim/Deterministic 1x1 bypass + Banach-Pinsker Counterfactual </think> Convergence Probe reusing d_shared_big_ GDP snapshot (0 B extra VRAM, default 0)"),
        detail::mk_int("NEFON_BP_CTC_PROBE_STRIDE", "64", 32, 128,
                       "Wave-100 T2: token stride between Banach-Pinsker Counterfactual </think> convergence probes inside [THINK] when NEFON_PERSISTENT_BP_CTC=1 (32..128, default 64)"),
        // ---- Wave-102 Patch 01: Invention BP (BP-1S Deferred Audit + BP-3 Tekken Safety LUT) & D6 BN Dot2 M<=16 (all default OFF) ----
        detail::mk_str("NEFON_BP3_TEKKEN_LUT_PATH", "", nullptr,
                       "Wave-102 BP-3: optional path to prebuilt 294,912 B Tekken-v15 uint16 safety bitmask LUT (empty = build in-memory from loaded TekkenTokenizer when NEFON_BP1S_DEFERRED_AUDIT=1, 0 B GPU VRAM)"),
        detail::mk_bool("NEFON_BP1S_DEFERRED_AUDIT", "0",
                        "Wave-102 BP-1S: opt-in piggybacked W2-IU8 deferred logit audit post-</think> on Grammar Spec-Pack / SpecSplice-K12 + BP-3 certified runs >= NEFON_BP1S_MIN_SKIP (hard-killed in [THINK], TVD=0 exact rollback, default 0)"),
        detail::mk_int("NEFON_BP1S_MIN_SKIP", "4", 4, 16,
                       "Wave-102 BP-1S: minimum certified safe-skip span length L_min (4..16, strictly rejecting L_skip <= 3, default 4)"),
        detail::mk_bool("NEFON_BP1S_REAL_EXEC", "0",
                        "Wave-108 D BP-1S: opt-in real piggybacked M<=16 speculative skip execution (requires NEFON_BP1S_DEFERRED_AUDIT=1; batches L_skip in [NEFON_BP1S_MIN_SKIP, min(max_verify_m-1, 12)] BP-3-safe grammar/copy/CLM tokens + trailing M_unc MTP drafts into ONE verify call, clamped to engine max_verify_m_cap(); TVD=0 exact rollback, default 0)"),
        detail::mk_bool("NEFON_TRELLIS_VERIFY_DOT2_M16", "0",
                        "Enable HIP dot2 through M=16 for EXL3 fast, split-K and multi-output verify kernels"),
        detail::mk_bool("NEFON_EXL3_DOT2_MCAP12_M9_12", "0",
                        "Wave-130A: opt-in exact HIP_M_CAP=12 for M in [9,12] in EXL3 dot2 verify kernels (fast/split-K/multi-output); removes 4 dead accumulator rows vs the W124-A2 MCAP=16 at B=4 K=2 (M=12); bit-exact per-row dot2 chains (TVD=0), default 0 = legacy MCAP=16"),
        detail::mk_bool("NEFON_DSA_SID64_DECODE", "0",
                        "Wave-78 Track 3B: opt-in 0-FN GpuSid64 + AnchorDelta-Sub15 GPU block pruner inside idle 72 MiB VRAM slab for post-spill decode (default 0)"),
        detail::mk_bool("NEFON_DSA_SID64_PREFILL_EAGER", "0",
                        "Wave-92: opt-in gate for use_sid64_eager on prefill tail chunks (M<=8, !dsa_use_dpos); default 0 falls back to proven dz_eager while keeping use_sid64_dpos decode active"),
        detail::mk_bool("NEFON_DSA_SID64_DIAG", "0",
                        "Wave-92: opt-in diagnostic dump for Sid64/Box64 decode (s_tau, s_ctrl, active_count, overflow_flag, d_idx_topk_ min/max/oob/fnv64); default 0 has zero overhead"),
        detail::mk_bool("NEFON_DSA_SID64_BOX64_DECODE", "0",
                        "Wave-92: opt-in exact 0-FN Box64 (136 B/block outward per-channel [min, max]) bounding in SID64_DECODE instead of loose Sid64Meta8 L2-ball; default 0"),
        detail::mk_int("NEFON_DSA_PREFILL_SID64_SPARSE", "0", 0, 1,
                       "Wave-80 Pillar 3: opt-in 1M 0-FN prefill GpuSid64 screener + CompactActiveSlabPlan -> OpusK2 V2_INLINE SPARSE=true (0=off, 1=Mode-A hot<=512K + Mode-B spilled 512K-2M+; default 0)"),
        detail::mk_int("NEFON_EXL3_MULTI_BF4B", "-1", -1, 2,
                       "Wave-79B: 45-70 VGPR BIASFREE_4B multi-splitk mode decoupled from NEFON_EXL3_MULTI_KG2 (-1=legacy, 0=off, 1=GDP 4-out @ k_grid=4, 2=all_n_128)"),
        detail::mk_bool("NEFON_KV_HUGEPAGE_PIN", "0",
                        "Wave-79: opt-in 2-MiB MAP_PRIVATE+MADV_HUGEPAGE + hipHostRegister(Mapped|CoarseGrained=0xA) MTYPE_NC 8M KV/IdxK pools (512x fewer GPU PTEs; default 0)"),
        detail::mk_bool("NEFON_DH16_DOT2", "1",
                        "Wave-79B: FP16 h_lds (6 KiB) + v_dot2_f32_f16 DH16 EXL3 draft head stage-1 (0=legacy FP32 fallback; default 1)"),
        // ---- Wave-80 registered runtime flags ----
        detail::mk_bool("NEFON_V4_W80_FUSED", "0",
                        "Wave-80 V4 Sub-11ms: opt-in M-shared BF16 bank_micro + d_row_mask + fold_m2_wr(u1+u2) + WAR-free c2_r3 + fused LC-RMSNorm-WHT128 + Q1 AQL-3 overlap + fused gate/CD-DAB (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_PF_W2_IU8_215_UNIFIED", "0",
                        "Wave-80 Pillar 1-B: opt-in single-pass unified K_BITS=215 W2 IU8 WMMA (BM=256/128/64 5 CTA/WGP, zero inner FOLD drains, W1 FP16 epilogue; default 0)"),
        detail::mk_bool("NEFON_GDP_WY_BT32_FUSED_BF16", "0",
                        "Wave-80 Pillar 1-D: opt-in fused conv1d+SiLU+gates+BF16 QKV GDP-WY BT=32 prefill (lifts !gdp_qkv_is_bf16 & !pageable_8m_runtime_active(), compact BF16 QKV buffer; default 0)"),
        detail::mk_bool("NEFON_GDP_WY_FP16_QKV", "0",
                        "W92-P1: Standalone clamped FP16 QKV (66 MiB < 96 MiB MALL) for GDP 4-out -> conv1d_2d_fp16 -> BT=32 W89 (clamped +/-65504, NaN->0, no bt32_fused_bf16 recompute; requires NEFON_GDP_WY_WMMA_BT32=1, mutex with NEFON_GDP_WY_BT32_FUSED_BF16=1; default 0)"),
        detail::mk_int("NEFON_V4_M2_REUSE_M1_TOPK_MAX_M", "256", 8, 256,
                       "Wave-80 P2-A: max rows M eligible for NEFON_V4_M2_REUSE_M1_TOPK reuse in V4 prefill tail (8=legacy decode-only, 256=full tail; default 256)"),
        detail::mk_bool("NEFON_P1C_VRAM_SINGLE_CACHE", "1",
                        "Wave-80 P2-B: residency tag on p1c_vram_single VRAM idx slab skipping redundant per-microbatch/m2 H2D DMAs (default 1)"),
        detail::mk_bool("NEFON_P1C_IDX_ASYNC_PREFETCH", "1",
                        "Wave-80 P2-B: async kv_stage_stream_ prefetch of next DSA layer idx_k into p1c_vram_single slab across GDP/MoE blocks (default 1)"),
        detail::mk_bool("NEFON_IDX_VRAM_SLAB_HOT_ALIAS", "0",
                        "Wave-80 P2-B: opt-in post-spill alias of idle d_dsa_idx_k_hot_ when d_vram_idx_slab_ is auto-disabled at hot_vram_tier>=512K (default 0)"),
        detail::mk_bool("NEFON_DSA_AUTO_UNIQUE_STAGE", "1",
                        "Wave-80 P2-C: auto unique-row host-KV staging when M<=512 & total_pos>=131K or M<=2048 & total_pos>=393K, bypassing full-prefix PCIe copy (default 1)"),
        detail::mk_bool("NEFON_PREFIX_LADDER_ASYNC", "1",
                        "Wave-80 P2-D: offload end-of-prefill deferred prefix-ladder KV/idx capture to background CPU thread when pools are host-resident (default 1)"),
        detail::mk_bool("NEFON_PREFIX_SNAP_ASYNC_SHORT", "0",
                        "Wave-108: opt-in deferral of non-split end-of-prefill prompt boundary saves on short/medium fresh prompts (<= NEFON_PREFIX_SNAP_ASYNC_SHORT_MAX) until after Token-0 logits return, queueing pinned async D2H state capture with zero mid-prompt sync stall (default 0)"),
        detail::mk_int("NEFON_PREFIX_SNAP_ASYNC_SHORT_MAX", "1024", 0, 4096,
                       "Wave-108: maximum fresh-prompt token length eligible for NEFON_PREFIX_SNAP_ASYNC_SHORT=1 (default 1024)"),
        detail::mk_int("NEFON_DSA_PREFILL_SID64_MAX_TOKENS", "2097152", 65536, 8388608,
                       "Wave-80C P1-3: max sequence length pre-allocated for NEFON_DSA_PREFILL_SID64_SPARSE buffers (default 2M saves 115 MiB VRAM vs 8M)"),
        detail::mk_bool("NEFON_MFLASHKV_GPU", "0",
                        "Wave-79/80: opt-in 4-way set-associative pure-GPU CLOCK VRAM KV cache inside d_vram_idx_slab_ (0.00 MiB new VRAM, O(1) epoch invalidation, AQL/hipGraph safe; default 0)"),
        detail::mk_str("NEFON_MFLASHKV_NOPE_FAS_PATH", "", nullptr,
                       "Wave-83 M18-2: optional path to nope_fas_u_v75s.safetensors ([8, 256] BF16 = 4 KiB u_l vectors for NoPE-FAS-KV Priority-CLOCK scoring; default empty = off)"),
        detail::mk_int("NEFON_MFLASHKV_GPU_SETS", "8192", 1024, 16384,
                       "Wave-79/80: power-of-2 sets per DSA layer for mFlashKV-GPU (8192 = 62.752 MiB, 4096 = 31.377 MiB leaving 40.623 MiB for 2M+ GpuSid64)"),
        detail::mk_bool("NEFON_MFLASHKV_NOPE_FAS_GPU", "0",
                        "Wave-84 Track C: opt-in GPU NoPE-FAS-KV 2-bit Priority-CLOCK eviction inside mFlashKV-GPU using pre-rotated [num_dsa_layers, 256] FP32 u_l table (8 KiB outside arena; default 0)"),
        // ---- Wave-81 registered runtime flags (opt-in, default 0) ----
        detail::mk_bool("NEFON_EXL3_MOE_W2_2N_UNIFIED", "0",
                        "Wave-81: opt-in unified-215 W2 2n L0-I$ shrink (<32 KB, 2-SGPR shift cascade) + isolated cnt==1 DEPTH=4 global-pipelined loop without ALL_LDS (default 0)"),
        detail::mk_bool("NEFON_EXL3_MOE_W2_2N_PIPE", "0",
                        "Wave-83 Track 4B: opt-in software-pipelined unified-215 MoE-W2 2n kernel eliminating inner-loop and drain s_waitcnt vmcnt(0) stalls via clamped raw_buffer_load_b32 4-deep ring and overlapped uint4 staging (bit-exact; default 0)"),
        detail::mk_int("NEFON_EXL3_MOE_W2_W92_DYN_LDS", "0", 0, 3,
                       "Wave-92 T2: opt-in MoE-W2 2n optimization bitmask (0=off legacy baseline, 1=isolated cnt==1 do_a1_lds=true at DEPTH=2 with 0 extra LDS, 2=graph-safe self-resetting atomic dynamic next_uk work-stealing across persistent CTAs, 3=both; default 0)"),
        detail::mk_bool("NEFON_EXL3_SPLITK_OPT1", "0",
                        "Wave-81 OPT-1: opt-in M=2..4 exl3_splitk/multi_splitk 4-tile b4 s_clause 0x3 + 4-deep b5/b8 u2_double_pp + 8-warp (m, k_half) parallel split-K epilogue (default 0; keeps BIASFREE_4B=false)"),
        // ---- Wave-86 Track 1 registered runtime flag (opt-in, default 0) ----
        detail::mk_bool("NEFON_EXL3_MULTI_W86_OPT_M12", "0",
                        "Wave-133-A: extend MULTI_W86_OPT to fused 4-bit dot2 M=7..16 at the existing split-K grid when padded LDS fits"),
        detail::mk_int("NEFON_EXL3_MULTI_W86_OPT", "0", 0, 2,
                       "Wave-86 T1: opt-in bit-exact gfx1100 exl3_multi_splitk_f32_lds<8,*,4> optimizer (0=off, 1=4-tile PP no-sched_barrier + 16B-aligned padded swizzled s_x ds_load_b128 + div-free pipelined WHT-in + 4-tile pre0 + release-only arrive + raw_buf epilogue + SGPR constants at legacy k_grid, 2=+GDP 4-out k_grid=8 1152 CTAs 3.00 exact waves)"),
        // ---- Wave-82 P1 #3 registered runtime flag (opt-in, default 0) ----
        detail::mk_bool("NEFON_M56_FAST_PATH", "0",
                        "Wave-82 P1 #3: opt-in fast path closing all 5 verified M<=4 cliffs for M=5..6 verify (MoE dispatch_mm {5,6} + DEEP15 + TUNED/W81, LM head dot2 M=5..6 + DSA tiled5/6, 5B_FULLWAVE Rule 2, SPLITK_OPT1/MULTI_KG2/MULTI_BF4B M=5..6, V4_W80_FUSED gate M=5..6; default 0 = 100% bit-identical legacy)"),
        // ---- Wave-85 Track 4 registered runtime flags (opt-in, default 0) ----
        detail::mk_bool("NEFON_EXL3_MOE_W1_2N_PIPE", "0",
                        "Wave-85 T4: opt-in pipelined raw_buffer_load_b32 4-deep clamped-soffset ring W1 2n kernel with in-loop FIFO prefetch, hoisted ds_bpermute addresses, single-slot refill, and linear s_x staging (M=2..6, BM in {2,15,215}; default 0)"),
        detail::mk_bool("NEFON_EXL3_SPLITK_PIPE", "0",
                        "Wave-85 T4: opt-in bit-exact 0-ULP Exl3HipLoopsW85 clamped-soffset raw_buffer_load ring (decode-before-refill u2, no sched_barrier, no extra s_barrier, no s_x epilogue round-trip) + 2-quad pipelined raw_buffer_load_b128 split-K epilogue for exl3_splitk/multi_splitk (M=2..6, B in {4,5,8}; default 0)"),
        detail::mk_bool("NEFON_EXL3_SPLITK_PIPE_W92", "0",
                        "Wave-92 T1: opt-in bit-exact extension of W85_PIPE (raw_buffer_load ring + pipelined b128 epilogue) to NT=false (W90-T2 V4 pair 96 MiB MALL cache reuse), HAS_TAIL=true / HAS_LORA=true (Patch J/L for shexp_w2/routed_up), and inline RMSNorm+WHT-128 prologue for routed_up eliminating exl3_rmsnorm_prerot (M=2..6, B in {4,5,8}; default 0)"),
        // ---- Wave-84 Track A registered runtime flag (opt-in, default 0) ----
        detail::mk_bool("NEFON_V4_W84_FUSED_M4", "0",
                        "Wave-84 Track A: opt-in single-launch BF16 fused reentry/combine/c2_r3 with native d_row_mask + fold_m2_wr(u1+u2) + fused wr_dual_read + fused-reduce routed_up for V4 3x1 M=4..6 (0 = 100% bit-identical 1862bc2)"),
        // ---- Wave-90 Track 2 registered runtime flag (opt-in, default 0) ----
        detail::mk_int("NEFON_V4_PAIR_MALL_CACHE", "0", 0, 2,
                       "Wave-90 T2: opt-in 0-ULP pair-local 96 MiB MALL cache-reuse policy inside run_v4_pair_micro_loop (0=legacy NT=1 bit-identical to 47b90ed, 1=NT=0 across m=1..k_micro keeping 512E routed MoE & non-reused weights NT=1, 2=NT=0 on m<k_micro + NT=1 on m==k_micro for 0/0/1 silicon A/B; with NEFON_W96_MALL_COLOR_OPT=1 also forces b1_shexp to slc)"),
        // ---- Wave-96 Zoom-Out P0, MALL-Coloring, Topology, SpecDepth, Bellman & Macro-R2 flags (all default 0) ----
        detail::mk_bool("NEFON_HOT_PLUS_MFLASH_SLAB", "0",
                        "Wave-96: decouple HOT_VRAM_TOKENS>=262144 from NEFON_IDX_VRAM_SLAB_MIB so Hot-VRAM and mFlashKV-GPU+Box64 slab (up to 256 MiB, e.g. 132 MiB) coexist cleanly with arena reserve accounting (default 0)"),
        detail::mk_bool("NEFON_CPU_GATHER_PHYSICAL_CORES", "0",
                        "Wave-96: detect Linux physical core + dual-CCD L3 topology for GatherThreadPool pinning (0 SMT sibling collisions across CCD0+CCD1; default 0 = legacy)"),
        detail::mk_bool("NEFON_W96_MALL_COLOR_OPT", "0",
                        "Wave-96/Wave-100: RDNA3 gfx1100 slc+dlc (aux=6) MALL bypass on 1-touch IdxK loads (hot_w90, OpusK2, RqBalsa18 stage2), 1-touch 32L GDP ssm_state/conv_state/DeltaLog R/W (incl. spectral_anchor), v4_speed_bridges, 512E MoE scales/prerot/w2_reduce, and V4_PAIR_MALL_CACHE=2 b1_shexp + MTP 19E experts (default 0)"),
        // ---- W106-Track-10: V4 MALL b1_shexp reuse & multi-CTA V4 micro-loop bridges (both default 0) ----
        detail::mk_bool("NEFON_V4_MALL_SHEXP_REUSE", "0",
                        "W106-T10: override NEFON_W96_MALL_COLOR_OPT=1 b1_shexp NT=1 bypass inside NEFON_V4_PAIR_MALL_CACHE=2 so b1_shexp (15.03 MiB) is MALL-cached (NT=0) on m<k_micro and streamed (NT=1) only on final pass m==k_micro, keeping all other W96 bypasses and MTP 19E NT=1 intact (default 0)"),
        detail::mk_bool("NEFON_V4_BRIDGES_MULTICTA", "0",
                        "W106-T10: opt-in multi-CTA split for 4-CTA V4 micro-loop kernels: LC-DMoE+RMSNorm+WHT128 (4->80/48 CTAs @ M=4, ~27 KiB scratch), CD-DAB (1..4->16..64/24..96 CTAs), W84 BF16 reentry (4->48 CTAs via existing t12), and LeapStep stage1 split-D=4 (r256: 32->128 CTAs, 12 KiB LDS) (default 0)"),
        // ---- Wave-100 Patch 01: Real-File V4 LeapStep macro_r1_to_r2 & Invention BC/BD Tool-Span-Tombstone (all default OFF) ----
        detail::mk_str("NEFON_V4_LEAPSTEP_PATH", "", nullptr,
                       "Wave-100: optional path to leapstep_v4_ridge.safetensors (schema_version=leapstep_v4_ridge_v1) for readout-space macro_r1_to_r2 BF16 LeapStep on V4 3x1 (0 B VRAM & no-op when empty; with rtr_ro, requires an explicit effort override)"),
        detail::mk_str("NEFON_V4_LEAPSTEP_RANK", "r256", "r128|r256|full",
                       "Wave-100: BF16 operator rank for NEFON_V4_LEAPSTEP_PATH (r128=1.5 MiB, r256=3.0 MiB, full=18.0 MiB MALL-resident; default r256)"),
        detail::mk_bool("NEFON_DSA_TOOL_TOMBSTONE", "0",
                        "Wave-100 (Invention BC/BD): opt-in Quad-Aligned 512 B (64 disjoint spans) NoPE-DSA tool-span-tombstone masking with Age>=2048 guard (0 B perm VRAM, 100% CoW prefix hit; request tombstone_spans strictly ignored when 0)"),
        detail::mk_bool("NEFON_PREFILL_WIDERES_MALL_TILE", "0",
                        "Wave-98: sub-tile WideRes reads/writes/updates above 2048 rows (<=54 MiB FP24 / <=72 MiB FP32 <= 96 MiB gfx1100 MALL) across [0,2048) and [2048,N) with 0-ULP row-independent parity and 0 B new VRAM (default 0)"),
        detail::mk_bool("NEFON_DECODE_CKPT_DEFER_LADDER", "1",
                        "Wave-114 P0 #2: Decode prefix checkpoints skip (no new 256-token block) or postpone (deferred prefill ladder still saving) instead of joining the background prefix-save thread inside the timed decode loop (0 = legacy always-join)"),
        detail::mk_bool("NEFON_SPECDEPTH_MAPPED_ENTROPY", "1",
                        "Use coherent mapped HIP entropy output at the draft completion fence (0 uses explicit D2H)"),
        detail::mk_bool("NEFON_SPECDEPTH_EXACT_ENTROPY", "0",
                        "Wave-96: accumulate exact Shannon entropy H_DH20K inside draft_head_16k/20k softmax reduction and feed SpecDepth Rung A0 exact_h (default 0 = legacy H_min(p1))"),
        detail::mk_bool("NEFON_BELLMAN_SPEC_CHAIN", "0",
                        "Wave-96: live regime cost-coupled Bellman break-even survival gate for MTP spec_chain1/spec_chain2 (fail-closed fallback when obs insufficient; default 0)"),
        detail::mk_bool("NEFON_SPECSPLICE_K12", "0",
                        "Wave-97: opt-in SpecSplice-K12 suffix-match splicer closing the K in [4..15] dead zone between MTP (K<=3) and Schnellspur (K>=16) with TVD=0 exact verification and isolated acceptance stats (default 0)"),
        detail::mk_int("NEFON_SPECSPLICE_MAX_K", "12", 5, 15,
                       "Wave-97: max speculative draft length K in [5..15] for NEFON_SPECSPLICE_K12=1 (clamped to engine max_verify_m-1 at runtime; default 12)"),
        detail::mk_bool("NEFON_V4_MACRO_R2_TOPK_REUSE", "0",
                        "Wave-96: cache V4 3x2 Macro Pass-1 per-layer TopK (8 x max_M x topk) and reuse directly in Macro Pass 2 post-spill to skip the 2nd cold PCIe IdxK scan (default 0)"),
        // ---- Wave-85 Track 6 registered runtime flags (opt-in, default 0) ----
        detail::mk_bool("NEFON_DSA_PREFILL_BOX64", "0",
                        "Wave-85 Track 6: opt-in 0-FN Box64 (136 B/blk outward per-channel min/max, W83-T3 binary-compatible) pruning for post-spill prefill indexer (p1c K2-warm Mode-A, Mode-B compaction, p1c_vram_ring Key-Outer; bypasses if <15% skippable; default 0)"),
        detail::mk_bool("NEFON_PREFILL_GPU_PINNED_KV_GATHER", "0",
                        "Wave-85 Track 6: opt-in 1-bit-bitmap coalesced uint4 NT GPU gather reading selected top-K KV pages from native-pinned host KV pool straight into VRAM KV stage during post-spill prefill (fail-closed CPU fallback if !kv_native_pinned; default 0)"),
        // ---- Wave-84 Track D registered runtime flags (opt-in, default 0) ----
        detail::mk_bool("NEFON_DH16_TREE2_ENABLE", "0",
                        "Wave-84 Track D: opt-in Hybrid 2-Branch DH16/SAM Speculative Tree Verification on M56_FAST_PATH (0 extra DH16 launches, GDP-DeltaLog fork reload + DSA causal tree mask, TVD=0; default 0)"),
        detail::mk_float("NEFON_DH16_TREE2_P_LO", "0.30", 0.0, 1.0,
                         "Wave-84 Track D: lower p_top1 gate for 2-branch DH16/SAM tree activation (default 0.30)"),
        detail::mk_float("NEFON_DH16_TREE2_P_HI", "0.72", 0.0, 1.0,
                         "Wave-84 Track D: upper p_top1 gate for 2-branch DH16/SAM tree activation (default 0.72)"),
        detail::mk_float("NEFON_DH16_TREE2_P2_MIN", "0.15", 0.0, 1.0,
                         "Wave-84 Track D: minimum p_top2 probability for 2-branch DH16/SAM tree activation (default 0.15)"),
        // ---- Wave-86 T4: Agentic Multi-Turn Warm-Prefix TTFT & Medium-Chunk Prefill Turbo (opt-in, default 0) ----
        detail::mk_bool("NEFON_AGENTIC_TTFT_TURBO", "0",
                        "Wave-86 T4: opt-in agentic multi-turn warm-prefix TTFT turbo (unsplit medium incremental prefill + after-Token-0 prompt-end DDR5 HotTailSnapshotRing + MultiChainFastHashCache + deepest-newest state-ring LRU; default 0 = 0 B RAM/VRAM overhead, bit-identical legacy)"),
        detail::mk_int("NEFON_PREFIX_HOT_SNAPSHOT_RING", "8", 0, 32,
                       "Wave-86 T4: max in-RAM DDR5 prompt-end unaligned hot snapshots when NEFON_AGENTIC_TTFT_TURBO=1 (default 8; 0 B when turbo=0)"),
        detail::mk_int("NEFON_PREFIX_HOT_SNAPSHOT_MAX_MIB", "384", 0, 4096,
                       "Wave-86 T4: max DDR5 RAM budget in MiB for HotTailSnapshotRing when NEFON_AGENTIC_TTFT_TURBO=1 (default 384 MiB)"),
        detail::mk_int("NEFON_AGENTIC_SINGLE_PASS_TAIL_MAX", "512", 0, 2048,
                       "Wave-86 T4: max incremental warm-prefix token count executed in one unsplit pass without mid-turn sync checkpointing when NEFON_AGENTIC_TTFT_TURBO=1 (default 512; keeps superbatch at m=512)"),
        // ---- Wave-87 Track 1 (WSS-MoE, Lean 4.37.1 T16-T20) registered runtime flags ----
        detail::mk_str("NEFON_WSS_MOE_WIENER_PATH", "", nullptr,
                       "Wave-87 T1: optional path to wss_moe_phi.safetensors ([28, 512] FP16 = 28 KiB Wiener-Sphere shrinkage table phi* = 1/(1+delta), optional nu_fp16 = 28 KiB; allocated outside StaticGpuArena; default empty = off)"),
        detail::mk_bool("NEFON_WSS_MOE_SINGLETON_PRUNE", "0",
                        "Wave-87 T1: opt-in batch-aware singleton-only L1/tangent-sphere MoE pruner for M>=2 verify waves (keeps all shared multi-row experts and each row top-1 untouched; default 0 = off)"),
        detail::mk_float("NEFON_WSS_MOE_SINGLETON_EPS", "0.05", 0.0, 0.35,
                         "Wave-87 T1: certified tangent-sphere epsilon budget (cos >= sqrt(1 - eps^2)) for NEFON_WSS_MOE_SINGLETON_PRUNE, clamped to [0.0, 0.35] (default 0.05)"),
        // ---- Wave-87 Track 2 registered runtime flags (strictly default-off) ----
        detail::mk_bool("NEFON_V4_ZERO_LMHEAD_CERT_SKIP", "0",
                        "Wave-87 T2 (Invention G): opt-in Zero-LMHead certified Pass-3 skip gate inside V4 3x1 micro-loop using exact lm_head row-norm ball R_max & Popoviciu/Banach bounds (0 extra lm_head passes, 0 host syncs; fail-closed if uncalibrated; default 0)"),
        detail::mk_float("NEFON_V4_ZERO_LMHEAD_EPS", "0.05", 0.0, 1.0,
                         "Wave-87 T2 (Invention G): certified TV upper-bound skip threshold eps (0.5 * R_max * d_eff <= eps) when NEFON_V4_ZERO_LMHEAD_CERT_SKIP=1 (default 0.05)"),
        detail::mk_float("NEFON_V4_ZERO_LMHEAD_RMAX", "0.0", 0.0, 1000.0,
                         "Wave-87 T2 (Invention G): exact lm_head origin row-norm upper bound R_max = max_v ||w_v||_2 (e.g. 1.6970 for Core v7.5-S; 0.0 = auto raw BF16/F32 scan else fail-closed)"),
        detail::mk_float("NEFON_V4_ZERO_LMHEAD_BANACH_L", "0.6", 0.0, 0.95,
                         "Wave-87 T2 (Invention G): Banach contraction constant L in [0, 0.95] yielding infinite-horizon tail factor L/(1-L) (default 0.6 => 1.5x)"),
        detail::mk_bool("NEFON_V4_HALT_TAP_PARITY", "0",
                        "Wave-87 T2 (D2): opt-in Stage-1.5 halt_head tap-parity fix moving v4_macro_halt_gate_kernel from Block-37 output / Block-38 input (pre-coda) to post-Block-39 readout hidden h39_p1 matching training/calibration (default 0 = legacy B37)"),
        // ---- Wave-93 Track 1 (W93-R2-A): Sound post-Block-39 V4 3x2 Zero-LMHead macro-halt cert (strictly default-off) ----
        detail::mk_bool("NEFON_V4_MACRO_ZERO_LMHEAD_HALT", "0",
                        "Wave-93 T1 (W93-R2-A): opt-in mathematically sound post-Block-39 V4 3x2 r=2 macro-loop skip certificate reusing Pass-1 full-vocab logits (0 extra matmuls; fail-closed if delta_h<=0 or TAU==0.0; default 0)"),
        detail::mk_str("NEFON_V4_ZERO_LMHEAD_NORMS_PATH", "", nullptr,
                       "Wave-93 T1 (W93-R2-A): optional path to zero_lmhead_v4_norms.safetensors for exact per-row row_l2_fp32 (+576 KiB VRAM; empty = scalar R_max=1.69701612 fallback)"),
        detail::mk_float("NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H", "0.0", 0.0, 20.0,
                         "Wave-93 T1 (W93-R2-A): calibrated upper bound on ||h^(r=2) - h^(r=1)||_2 at post-Block-39 readout in [0.0, 20.0] (fail-closed 0.0 = never skips)"),
        detail::mk_bool("NEFON_LORA_BORN_USER_SCALE_NORM", "0",
                        "Wave-87 T2 (D3): opt-in user_scale-normalized Born-Rule gating when NEFON_LORA_BORN_RULE=1 so mixed r=32/r=40 rsLoRA cassettes receive exact requested user_scale mass (33.3%/33.3%/33.3% on :1/:1/:1; default 0 = legacy base*user)"),
        // ---- Wave-95 (Invention AH): Zero-QKV LoRA Cartridge Hot-Swap KV Preservation ----
        detail::mk_bool("NEFON_LORA_ZERO_QKV_KV_PRESERVE", "0",
                        "Wave-95 (Invention AH): opt-in Zero-QKV LoRA cartridge hot-swap KV preservation (default 0 = full prefix invalidation)"),
        detail::mk_int("NEFON_LORA_HOTSWAP_TAIL_TOKENS", "512", 64, 4096,
                       "Wave-95 (Invention AH): trailing token window W re-prefilled under the new LoRA cartridge to refresh fast GDP-H3 heads (default 512, range 64..4096)"),
        detail::mk_float("NEFON_LORA_HOTSWAP_MAX_NORM", "0.18", 0.01, 1.0,
                         "Wave-95 (Invention AH): AH4 fail-closed spectral norm bound on w_s * max ||DeltaW||_2 (default 0.18, range 0.01..1.0)"),
        detail::mk_bool("NEFON_LORA_SPLIT_TRAILING_INST_CLOSE", "0",
                        "Wave-106 Track 4: isolate a trailing [/INST] token on :answer cassettes (effort=none) at a 16-row boundary so it does not activate LoRA for the whole preceding prefill chunk (default 0)"),
        // ---- Wave-87 T3 registered runtime flag (opt-in, default 0) ----
        detail::mk_bool("NEFON_MFLASHKV_LANTERN_HOLA_FAS", "0",
                        "Wave-87 T3: opt-in Lantern-HOLA-FAS (GDP-H3 surprise Tier-1 needle pin + M18-2 u_l 3-bit FAS Priority-CLOCK in existing 32-bit meta_l [18+3+1+9+1, 0 B row delta]; default 0 = bit-identical legacy)"),
        // ---- Wave-89 Track 2 registered runtime flag (opt-in, default 0) ----
        detail::mk_bool("NEFON_PREFILL_W89_NONMOE_OPT", "0",
                        "Wave-89 Track 2: opt-in non-MoE prefill optimization (dense MR-WHT-I8 BM=256 BK=64 zero-copy ping-pong + compact EPI2 epilogue + GDP-WY BT=32 FP16 T/GP, 7-barrier scale reduction, div-free V loads, un-fenced Stage-1 WMMA; 0 = 100% bit-identical legacy)"),
        // ---- Wave-91 Track 3 (W91-P1) registered runtime flag (opt-in, default 0) ----
        detail::mk_bool("NEFON_PREFILL_W91_W2_IU8", "0",
                        "Wave-91 Track 3 (W91-P1): opt-in routed-MoE W2 IU8 (BM=256/128, 512T, PER_KB=false, FOLD=false, BM=128 32 KiB LDS; pure K15, K2, and 2-pass non-branching 215; bucket 0 <=64 rows falls back to FP16 db_w2<64>; W1 stays fast FP16 a1) + W89 zero-copy bank-colored A[3]/B[2][4] ring on W2 and W1 BM=128 (0 = bit-identical legacy)"),
        // ---- Wave-92: Core v7.5-S companion parity 9/9 (SpecDepth #7 + Surprise-KV #8, all default OFF) ----
        detail::mk_str("NEFON_SPECDEPTH_POLICY_PATH", "", nullptr,
                       "Wave-92 Part A: path to Entropy-Coupled-SpecDepth policy JSON (specdepth_policy_v1.json; empty = OFF, 0 B VRAM, bit-identical legacy)"),
        detail::mk_bool("NEFON_SPECDEPTH_ALLOW_PERSISTENT", "0",
                        "Wave-92 Part A: allow SpecDepth dynamic depth overrides during persistent_mode (default 0 keeps persistent requests at full V4 depth)"),
        detail::mk_str("NEFON_SURPRISE_KV_POLICY_PATH", "", nullptr,
                       "Wave-92 Part B: path to Surprise-Escalated-KV policy JSON (surprise_kv_policy_p02_v1.json / p05; empty = OFF, 0 B base metadata delta, bit-identical W87-T3)"),
        // ---- Wave-95 (Invention AD): Grammar-Forced Zero-Verify Speculative Packing ----
        detail::mk_bool("NEFON_GRAMMAR_SPEC_PACK", "0",
                        "Wave-95 (Invention AD): opt-in Mode-1 M=4 zero-graph grammar-forced speculative packing "
                        "(skips MTP draft steps on H=0 forced grammar tokens, preserves TVD=0 exact grammar-masked "
                        "DICE/greedy verify and rollback, 0 B VRAM, 0 new HIP graphs; default 0 = OFF)"),
        // ---- Wave-95 Part B: Invention AB Dual-Knob Compute Allocator (default OFF, 0 B VRAM) ----
        detail::mk_str("NEFON_DUAL_KNOB_POLICY_PATH", "", nullptr,
                       "Wave-95 Part B: path to Dual-Knob Compute Allocator policy JSON (dual_knob_policy_v1.json; empty = OFF, 0 B VRAM, bit-identical legacy; alpha_wsp forced 0.0f until Schur-WSP cassette resident)"),
        // ---- Wave-100 Patch 04: Prefill 10K+ Wall-Breaker (all strictly default OFF) ----
        detail::mk_bool("NEFON_PREFILL_W100_WALLS", "0",
                        "Wave-100 P04: opt-in lossless prefill wall-breaker enabling budget-safe SB=8192 superbatch sizing (0 B extra permanent VRAM, pairs with WideRes<=2048 MALL tiling), dynamic BM=32/64 (16-row n_m16 exit) W2-IU8 bucket(0) kernel (0% FP16 fallback), and compact 1,064-insn from_prep GDP-WY dispatch for M>=1024 (default 0 = bit-identical legacy)"),
        detail::mk_bool("NEFON_PREFILL_SDMA_KEY_OUTER", "0",
                        "Wave-100 P04: opt-in dedicated non-blocking SDMA0 side-stream double-buffered async Box64-filtered Key-Outer (IdxK+K4V2) prefetch hiding PCIe stalls across the 9-block non-DSA compute window (lazy-created only when 1; default 0 = off)"),
        detail::mk_int("NEFON_PREFILL_WSS_MOE_K", "0", 0, 10,
                       "Wave-100 P04 Tier-2: opt-in prefill WSS-MoE Wiener tail pruning (0 = off, 6..9 = prune interior prompt tokens [sink_guard..T-query_tail_guard) from k=10 to k_pf with exact weight renormalization while strictly pinning k=10 on [0..256), [T-512..T), and 100% of decode steps; recommended 7 for 10,300+ tok/s)"),
        // ---- Wave-106 Track 11: Tool-safe :answer LoRA + sticky auto-cassette router + 450-MemCards auto-injector ----
        detail::mk_bool("NEFON_LORA_ANSWER_SKIP_TOOL_CALLS", "1",
                        "Wave-106 T11: when 1 (default), transition LoRA phase state to ph=0u immediately upon [TOOL_CALLS] during prefill and decode so :answer cassettes turn OFF for tool-call JSON syntax (100% Base model) and re-enable cleanly after [/THINK] on prose/code answers"),
        detail::mk_bool("NEFON_LORA_AUTO_ROUTE", "0",
                        "Wave-106 T11: opt-in sticky first-user-message auto-cassette router (routes Lean/Math -> slot3b, HIP/CUDA/MLSys -> slot3a when loaded and no explicit lora_adapter/:slot or pinned_lora is active; emits X-MegaSlot-LoRA header; default 0 = off)"),
        detail::mk_str("NEFON_MEMCARD_INDEX_PATH", "", nullptr,
                       "Wave-106 T11: optional path to unified MemCards JSON index (e.g. /mnt/models/companions/memcards/memcards_450_index.json; empty = off, 0 B VRAM, fails closed if missing/invalid)"),
        detail::mk_int("NEFON_MEMCARD_TOP_K", "3", 0, 8,
                       "Wave-106 T11: maximum MemCards auto-injected from NEFON_MEMCARD_INDEX_PATH into the first substantive user message (0 = off, default 3, range [0, 8])"),
        detail::mk_int("NEFON_MEMCARD_MAX_CHARS", "1800", 256, 8192,
                       "Wave-106 T11: maximum formatted <memcards> block length in bytes/chars for engine auto-injection (default 1800, range [256, 8192])"),
        // ---- Wave-109 Track D: Linear KV staging + MemCards effort=none safety + step-0 empty-EOS guard ----
        detail::mk_bool("NEFON_PREFILL_LINEAR_KV_STAGE", "1",
                        "Wave-109 Track D: when 1 (default), stream pageable KV linearly via existing 16 MiB double-buffered pinned bounce into d_scratch_bf16_ when full_bytes <= scratch (70K..404K in B=4 mode, 0 B extra VRAM/pinned RAM), avoiding random CPU 8-thread tiled gather & overlapping re-copies"),
        detail::mk_bool("NEFON_MEMCARD_SKIP_EFFORT_NONE", "1",
                        "Wave-109 Track D: when 1 (default), skip engine MemCard auto-injection when reasoning_effort==none (prevents 0-token <EOS> misfires and unprompted context pollution when no [THINK] block is present; explicit X-MegaSlot-MemCards: force or =0 restores legacy behavior)"),
        detail::mk_bool("NEFON_STEP0_EMPTY_EOS_GUARD", "1",
                        "Wave-109 Track D: when 1 (default), if step-0 decode emits raw <EOS> on a non-tool, non-grammar turn with max_tokens>0 and no stop sequences, mask <EOS> for step 0 only and resample top-1 non-EOS token (0 overhead when step 0 != EOS)"),
        // ---- Wave-110 Track D: linear INT4 idx staging (328K prefill fix) + host GDP snapshot fallback for tool-peek / BP-CTC ----
        detail::mk_bool("NEFON_PREFILL_LINEAR_IDX_STAGE", "1",
                        "Wave-110 Track D: when 1 (default), above pageable_idx_bounce_rows_ (16 MiB / 72 B = 233,016 rows) stream the whole INT4 idx-K layer of each DSA indexer pass linearly via the existing 2 x 8 MiB pinned bounce ping-pong into d_scratch_bf16_ when full_bytes <= scratch (233K..1.3M rows, 0 B extra VRAM/pinned RAM), so the exact GPU scan (Opus K2 / WMMA) reads VRAM-resident keys instead of CPU AVX-512 brute-force top-K (950 q x 328K keys x 8 layers = 5.9 s) or the GSK PCIe slab Key-Outer scan; takes priority over NEFON_8M_GPU_SLAB_KO while the layer fits, GSK stays for larger layers"),
        // ---- Wave-111 Track A: B=4 54.2ms -> <20ms (350-450+ agg tok/s) Turbo Suite ----
        detail::mk_bool("NEFON_B4_EXL3_SINGLE_M12_FUSED", "0",
                        "Wave-137 C: fuse single-output EXL3 M=9..12 WHT and ordered split-K on gfx11 with M16 dot2 and MCAP12"),
        detail::mk_bool("NEFON_B4_EXL3_SINGLE_M12_RESIDUAL_FUSED", "0",
                        "Wave-139 A (default 0): when 1, allow the W137-C M=9..12 single-out 1-launch fused split-K path to serve d_early_stop and/or add_to_y (residual-add via tmp + post-add, same M<=8 wrapper pattern; no kernel ABI change). Limited/prefill scratch stays on legacy path. 0 B extra VRAM, 0 spills target."),
        detail::mk_bool("NEFON_B4_EXL3_FUSED_EXPAND_MULTI", "0",
                        "Wave-140 D (default 0): when 1, widen the W137-C M=9..12 ordered 1-launch single-out path to every Core v7.5-S EXL3 shape with a legacy decode split-K and a 64-aligned split width (mtp_linear 3072x6144, gdp wq/wk/wv/wo_gate, idx 128/512x3072, and the 8-bit routed_down 768x3072 / kv 256x3072 via a new ordered B=8 instantiation at 0/0 spills; closes the no_plan=kShape/kBits fallbacks) and collapse mixed-(bits,K) multi-output bundle singletons onto the same kernel when NEFON_EXL3_MULTI_LDS_WHT=0 (legacy 3-launch path, 0-ULP). lm_head (grid==1 K1) and routed_up 3072x768 (width 96) stay on legacy. Requires NEFON_B4_EXL3_SINGLE_M12_FUSED=1. 0 B extra VRAM."),
        detail::mk_bool("NEFON_B4_M12_TAIL_AND_ROUTED_UP", "0",
                        "Wave-141 E (default 0): when 1, (a) dispatch the ordered M=9..12 1-launch EXL3 kernel with HAS_TAIL=true for the N=3072 single-out shapes (gdp_wo/dsa_wo/shexp_w2/dense_w2/mtp_linear/gdp_wq) whenever row_groups==1, so graph_tail_fusion can fuse their residual update back into the projection (launch still passes tail_desc=nullptr => 0-ULP when no fusion happens), and (b) release routed_up_sk_scratch_ptr up to M<=12 so the 28 trunk-MoE routed_up projections (3072x768, 8b) stay on the fused RMSNorm+split-K path instead of falling back to 4 launches. Requires NEFON_B4_M16_SPLITK=1 and NEFON_GRAPH_TAIL_FUSION=1 for (a). 0 B extra VRAM, 0 spills target."),
        detail::mk_bool("NEFON_B4_EXL3_MIXED_MULTI_M12", "0",
                        "Wave-142 E (default 0): when 1, (a) close the last M=9..12 EXL3 no_plan hole by planning routed_up (N=3072, K=768, bpw 2..6+8, 28 trunk-MoE + 1 MTP instance per verify step) on the ordered 1-launch kernel with the LEGACY divisor split count (exl3_pick_m4_nw_cta 4 -> base_ctas 48 -> exl3_pick_fused_sk_kgrid 3 -> width 256) instead of the W137-C power-of-two decode rule (which yields width 96 and cannot fit the kernel's WHT-128 LDS window), and (b) publish the mixed-bitrate multi-output verdict for bundles such as Core v7.5-S dsa_3out {5b N=4096 + 8b N=256 + 8b N=256}: a single fused launch is NOT 0-ULP because the W32-2 groups use different split counts (wq 8 vs wk/wv 24), so the partition stays legacy and the wave records w142e_mixed_savable_launches / split_mismatch instead of guessing. Requires NEFON_B4_EXL3_SINGLE_M12_FUSED=1. 0 B extra VRAM, 0 spills target."),
        detail::mk_bool("NEFON_B4_EXL3_M16_FUSED", "0",
                        "Wave-143 F (default 0): Elastic-16 breakthrough foundation unlocking fused 1-launch ordered EXL3 single-out + residual + routed_up + HAS_TAIL for M=13..16 via row_groups>=2 tiling (rows_per_group<=8, LDS<=24 KiB<=32,256 B). Non-tail calls reuse existing 0/0-spill CAP_MODE=-12 kernels; N=3072 HAS_TAIL calls use exl3_splitk_f32_lds_m16_tail_kernel with a disjoint row-group join barrier keeping WideResTail arrivals==N>>7 (24). Zero change to M<=12 when OFF or ON. 0 B extra persistent VRAM, 0/0 spills."),
        detail::mk_bool("NEFON_B4_M16_SPLITK", "1",
                        "Wave-111 Track A: when 1 (default), unblock EXL3 Split-K decode/multi-linear/FFN/RMSNorm-linear and NEFON_GRAPH_TRUNK_SCRATCH_NARROW up to M<=16 (eliminating the M=9..16 BM=64/256 prefill fallback cliff on B=4 K=2 M=12 verify)"),
        detail::mk_bool("NEFON_B4_GDP_PARALLEL", "1",
                        "Wave-111 Track A: when 1 (default), dispatch B=2..4 multi-slot GDP-H3 across dim3(H_V, B) single-launch Full CTAs (96 CTAs @ B=4, 1 CTA/CU) instead of 3 serial kernels reloading 4 slot states inside 24-48 CTAs"),
        detail::mk_bool("NEFON_B4_V4_RO_GHOST", "1",
                        "Wave-111 Track A: when 1 (default), run B=4 V4 m=2,3 GDP passes in exact READ_ONLY_GHOST mode reusing canonical m=1 pre-state and deltas (0 B extra VRAM, kills double-advancing d_v4_gdp_state_ corruption at k_micro=3)"),
        detail::mk_bool("NEFON_B4_GDP_PARALLEL_SPECTRAL", "0",
                        "Wave-136-A: when 1 (opt-in, default 0), pass GDP-Spectral-Anchor mask/flag into the B=4 batch-parallel GDP-H3 kernel so anchor recovery is applied on batch/ghost paths when NEFON_GDP_SPECTRAL_ANCHOR is armed (CMP_GDP_MASK live); flag=0 runtime path stays 0-ULP identical. 0 B extra VRAM."),
        detail::mk_bool("NEFON_B4_GDP_PARALLEL_COMPACT", "0",
                        "Wave-136-A: when 1 (opt-in, default 0), allow B=4 batch-parallel GDP-H3 dispatch when mixed compaction yields M_hard < B rows (some slots empty). Relaxes the M<B plan guard; the kernel already handles per-slot row_off/n_rows=0. Restores 96-CTA occupancy on compacted ghost m=2/m=3 instead of 24-CTA serial fallback."),
        detail::mk_bool("NEFON_B4_SPECDEPTH", "0",
                        "Wave-111 Track A: when 1 (opt-in), route B=4 V4 verify steps to the Base 1x1 graph (0 B extra VRAM, 0 new graphs) whenever all active non-persistent slots have unanimous easy draft entropy H_min(p0) <= NEFON_B4_SPECDEPTH_H_EASY"),
        detail::mk_float("NEFON_B4_SPECDEPTH_H_EASY", "0.15", 0.0, 2.0,
                         "Wave-111 Track A: maximum per-slot draft min-entropy (nats, -ln(p0)) for NEFON_B4_SPECDEPTH=1 to route a B=4 V4 verify step to Base 1x1 (default 0.15 nats ~= p0 >= 0.86)"),
        detail::mk_int("NEFON_SPECDEPTH_LONGCTX_BYPASS_POS", "0", 0, 8388608,
                       "Wave-115 P0 #1: when > 0, SpecDepth rounds at pos >= value fall back to the exact W109 routing (no policy override, base V4 depth); 0 = OFF"),
        detail::mk_bool("NEFON_B4_SPECDEPTH_ALLOW_PERSISTENT", "0",
                        "Wave-115 P1: when 1 (opt-in), persistent stop-guarded slots take part in the unanimous B=4 SpecDepth vote (each must satisfy H_min <= NEFON_B4_SPECDEPTH_H_EASY_PERSISTENT) instead of forcing the whole cohort to full V4; default 0 = W111..W114 behaviour"),
        detail::mk_str("NEFON_B4_SPECDEPTH_H_EASY_PERSISTENT", "", nullptr,
                       "Wave-115 P1: per-slot H_min threshold (nats) for persistent slots when NEFON_B4_SPECDEPTH_ALLOW_PERSISTENT=1; empty = NEFON_B4_SPECDEPTH_H_EASY; clamped to <= H_EASY (never looser)"),
        detail::mk_bool("NEFON_B4_PER_ROW_SPECDEPTH", "0",
                        "Wave-125-B1: when 1 (opt-in, needs NEFON_B4_SPECDEPTH=1), decide B=4 SpecDepth PER SLOT (no batch-worst-H poisoning; a NoDraft slot fails closed alone) and on MIXED steps compact only the hard slots' rows (M_hard of M) through the V4 m=2..k micro-passes (easy slots keep their exact m=1 1x base state; 0 B extra VRAM; hard_mask keyed in the verify graph); aligns the implicit H_EASY default with the launcher (0.20 nats). Default 0 = legacy batch vote bit-identical"),
        detail::mk_bool("NEFON_B4_SPECDEPTH_NODRAFT_EMA", "0",
                        "Wave-134-D: when 1 (opt-in, default 0), a slot with NoDraft (slot_dk<=0 / invalid draft prob) uses its per-slot EMA of draft entropy (alpha=0.35, reset on slot prefix restore/reset). If EMA is valid and ema_h <= h_easy (with hysteresis when enabled) classify as Easy instead of fail-closed Hard; fail-closed to Hard when EMA invalid or ema_h > threshold. 0 B extra VRAM"),
        detail::mk_float("NEFON_B4_SPECDEPTH_HYSTERESIS", "0.0", 0.0, 0.25,
                         "Wave-134-D: optional Schmitt-trigger hysteresis band (nats) on B=4 SpecDepth h_easy per slot; when a slot was previously Easy it stays Easy up to h_easy + hysteresis (prevents Easy<->Hard flapping/graph churn). 0.0 = OFF/bit-identical legacy"),
        detail::mk_bool("NEFON_B4_V4_MICRO_LAUNCH_COLLAPSE", "0",
                        "Wave-138-D HIP B4 ghost pairs: fold FP32 snapshots into reentry and m2 mask into LC keep"),
        detail::mk_bool("NEFON_B4_V4_SELFCOST_M3_SKIP", "0",
                        "Wave-134-D: when 1 (opt-in, default 0), use CONTRACT_06 Self-Cost E_k=||F(x_k)||_2 (0 lm_head calls) to skip V4 m=3 when E_2 <= tau_ratio*E_1; eager-only and fail-closed on graph capture/unsafe contexts. 0 extra lm_head, 8B scratch"),
        detail::mk_float("NEFON_B4_V4_SELFCOST_TAU_RATIO", "0.50", 0.05, 0.95,
                         "Wave-134-D: Self-Cost m=3 skip convergence ratio (E_2 <= tau_ratio * E_1 => skip m=3). Default 0.50 per CONTRACT_06"),
        detail::mk_bool("NEFON_B4_COMPACT_PKT_DRIVEN", "0",
                        "Upload mixed verify hard rows each step and key spilled compaction by row count"),
        detail::mk_bool("NEFON_B4_GRAPH_CACHE_512", "0",
                        "Raise verify graph capacity per batch size from 128 to 512"),
        detail::mk_int("NEFON_B4_GRAPH_CACHE_CAP", "0", 0, 1048576,
                       "Wave-131-B: opt-in per-bucket verify graph cache cap; 0 = legacy, >0 clamps to [8,512] slots (default 0)"),
        detail::mk_int("NEFON_B4_SOLO_STARVATION_MS", "0", 0, 86400000,
                       "Wave-131-B: pause B=4 admission while the oldest solo waiter reaches this many ms; 0 = legacy (default 0)"),
        detail::mk_bool("NEFON_B4_KV_STASH_ALL_M", "0",
                        "Force base stash MQA for 1..16 eligible rows including compact passes and M=16"),
        detail::mk_bool("NEFON_B4_VERIFY_KEY_SLIM", "0",
                        "Omit redundant draft counts only for prefix graphs with all slot boundaries keyed"),
        detail::mk_bool("NEFON_B4_KV_STASH_MIXED", "0",
                        "Reuse B4_KV_GATHER_STASH through the mixed SpecDepth row map"),
        detail::mk_bool("NEFON_B4_DELTAKV_2Q_CACHE", "0",
                        "Wave-142-B: opt in to cross-step 2Q AnchorPin K4V2 stash gathering for spilled B=4"),
        detail::mk_bool("NEFON_B4_KV_GATHER_STASH", "0",
                        "Wave-125-B2: when 1 (opt-in), on spilled B=4 verify (host DDR5 K4V2 KV) with NEFON_B4_LOCAL_TOPK_REUSE=1 gather each active DSA layer's selected K4V2 rows ONCE at V4 m=1 into a linear VRAM stash (<= 8.00 MiB aliased inside the lifetime-dead d_idx_scores_ tail of d_shared_big_, 0 B extra VRAM) and let the m=1/m=2/m=3 MQA kernels read it linearly (bit-identical, -67% PCIe K4V2 gather traffic). Default 0 = legacy direct Host DDR5 MQA"),
        detail::mk_bool("NEFON_B4_M1_KV_DEDUP", "0",
                        "Wave-135-B: same-slot m=1 PCIe KV-gather deduplication against the existing d_kv_stash_ root rows (4096-slot open-addressed LDS hash, 32 KiB LDS, 0 B extra VRAM, bit-identical output). Requires NEFON_B4_KV_STASH_ALL_M=1 and topk<=2048; otherwise fail closed to the legacy gather. Default 0 = legacy behavior"),
        // ---- Wave-126A: N48 Stage-1 router fixes, adaptive K=3 (M=16) & batched sparse MTP drafting ----
        detail::mk_bool("NEFON_B4_SPECSPLICE_K4", "0",
                        "Use slot-local exact suffix proposals in hetero batch verify. K=4 requires ragged K4."),
        detail::mk_int("NEFON_B4_SPECSPLICE_MIN_ANCHOR", "4", 2, 6,
                        "Wave-134-A: opt-in minimum exact suffix anchor length (2..6); default 4 = W132-B legacy"),
        detail::mk_int("NEFON_B4_SPECSPLICE_PROMPT_WINDOW", "16384", 4096, 131072,
                        "Wave-134-A: opt-in trailing prompt-token window indexed by B4 SpecSplice; default 16384 = W132-B legacy"),
        detail::mk_bool("NEFON_B4_SPECSPLICE_ALLOW_K1", "0",
                        "Wave-134-A: opt-in exact K=1 splice hits when keep_shape preserves M=1; default 0 = W132-B legacy"),
        detail::mk_bool("NEFON_B4_SPECSPLICE_SKIP_MTP_WITH_EMA", "0",
                        "Wave-136-B Lever 1 (default OFF): when B4 SpecSplice has a usable hit for every drafting slot and SpecDepth is on with W134-D NoDraft EMA (or SpecDepth is off), skip draft_mtp_batch entirely; 100% TVD=0 (verify unchanged)"),
        detail::mk_bool("NEFON_B4_MTP_RAGGED_K4", "0",
                        "Schedule K=1..4 within 12 drafts and 16 packed rows. Overrides adaptive K3."),
        detail::mk_float("NEFON_B4_MTP_RAGGED_K4_PROB_HI", "0.88", 0.0, 1.0,
                         "Prior draft probability at or above which to request four drafts"),
        detail::mk_float("NEFON_B4_MTP_RAGGED_K4_PROB_MID", "0.78", 0.0, 1.0,
                         "Prior draft probability at or above which to request three drafts"),
        detail::mk_float("NEFON_B4_MTP_RAGGED_K4_PROB_LO", "0.35", 0.0, 1.0,
                         "Prior draft probability below which to request one draft"),
        detail::mk_bool("NEFON_B4_MTP_ADAPTIVE_K3", "0",
                        "Wave-126A: opt-in per-slot adaptive K=3 (M=16) Batch-MTP on B=4: auto-raises verify_buf_rows_>=16, validates M=16 invariants, expands batch_verify_graph_cache_ to 256 slots, and promotes slot b to K=3 only when last_batch_draft_prob_[slot] >= NEFON_B4_MTP_K3_PROB_TAU (otherwise holds at K=2); default 0 = bit-identical legacy"),
        detail::mk_float("NEFON_B4_MTP_K3_PROB_TAU", "0.60", 0.0, 1.0,
                         "Wave-126A: minimum prior-step per-slot draft probability for NEFON_B4_MTP_ADAPTIVE_K3=1 to promote slot b from K=2 to K=3 (default 0.60, clamped [0.0, 1.0])"),
        detail::mk_bool("NEFON_B4_MTP_SPARSE_BATCHED", "0",
                        "Wave-126A: opt-in batched multi-row sparse MTP indexer remap + MQA launch inside draft_mtp_batch (replaces serial per-slot for(sb=0..n_act-1) loops when eligible; fail-closed to legacy loop); default 0 = legacy serial loop"),
        detail::mk_float("NEFON_B4_MTP_CONF_STOP_TAU", "0.0", 0.0, 0.99,
                         "Wave-136-B Lever 2 (default OFF): stop B4 MTP drafting after pass-0 when p0 < tau (NaN/Inf fail-closed stop); 0.0 = legacy K=2 path unchanged, 100% TVD=0"),
        // ---- Wave-112 Track A: B=4 450+ agg tok/s + 100K HOT decode fix + Hot-VRAM spill auto-rearm ----
        detail::mk_bool("NEFON_CG_ASS_FORCE_FULL_VRAM", "0",
                        "Wave-112 Track A: when 0 (default), bypass NEFON_CG_ASS_ENABLE on full-VRAM EXL3 B=4 batches where est_round_save==0.00ms (prevents discarding ~21% of drafts and restores fused_router_plan_dispatched across all 28 MoE layers); set 1 to force legacy full-VRAM cg_ass masking"),
        detail::mk_int("NEFON_V4_MACRO_R2_TOPK_REUSE_MIN_POS", "8192", 0, 8388608,
                       "Wave-112 Track A: minimum context position for Pass-2 Macro-r=2 DSA top-K reuse on XTX HOT VRAM (default 8192; 0 disables HOT reuse while preserving spilled >hot_vram reuse)"),
        detail::mk_int("NEFON_SPECDEPTH_LONGCTX_NO_M1_POS", "32768", 0, 8388608,
                       "Wave-112 Track A: minimum context position above which SpecDepth upgrades Hard_3x2_M1 (eff_dk=0) to Hard_3x2_M4 (keeping speculative drafts so DSA indexer bandwidth is amortized over M=4; 0 disables upgrade)"),
        // ---- Wave-127B: Zero-TTM-Cliff 512/512 Outside-Arena MTP Residency + N48 Stage-0 Router Trace ----
        detail::mk_bool("NEFON_MTP_FULL_512_OUTSIDE_ARENA", "0",
                        "Wave-127B: opt-in Zero-TTM-Cliff 512/512 MTP residency: uploads remaining cold MTP experts (~202 MiB) into a single outside-arena cudaMalloc at end-init (after all other outside-arena allocations), guarded by free-VRAM floor + GDDR6 D2D bandwidth probe rollback; eliminates MTP psr_reranks (default 0 = bit-identical legacy)"),
        detail::mk_int("NEFON_MTP_OUTSIDE_MIN_FREE_MIB", "650", 0, 16384,
                       "Wave-127B: minimum cudaMemGetInfo free VRAM (MiB) required to remain AFTER allocating the outside-arena cold-MTP slab (default 650 MiB; fail-closed / rollback below floor)"),
        detail::mk_float("NEFON_MTP_OUTSIDE_PROBE_MIN_GBS", "250", 0.0, 2000.0,
                         "Wave-127B: minimum one-way GDDR6 D2D bandwidth (GB/s) from the 16-32 MiB residency probe on the outside-arena cold-MTP slab; immediately frees and rolls back on TTM spill (default 250 GB/s)"),
        detail::mk_str("NEFON_N48_ROUTER_TRACE_PATH", "", nullptr,
                       "Wave-127B / N48 Contract 05 §3 Stage-0 Measurement Gate: opt-in output file path for compact binary FP16 router-logit trace capture (28x512 FP16 logits/tok; disables HIP graphs while active; empty = OFF with zero VRAM / zero file I/O / zero hot-path overhead)"),
        detail::mk_int("NEFON_N48_ROUTER_TRACE_MAX_TOKENS", "2048", 1, 1048576,
                       "Wave-127B / N48 Contract 05 §3: maximum decoded tokens to capture in NEFON_N48_ROUTER_TRACE_PATH before flushing, closing, and auto-disabling trace capture (default 2048)"),
        // ---- Wave-133-D: CONTRACT_06 PCA-16 lm_head cert + Self-Cost E_k loop + LiveMem ZOH (default OFF, 0 B VRAM) ----
        detail::mk_bool("NEFON_PCA16_LMHEAD_CERT", "0",
                        "Wave-133-D / CONTRACT_06: opt-in PCA-16 TVD=0 lm_head tail certifier (subset-only hot path: hot_rows + certified pruned tail rows only, no full W@x; 34 B/row tail sketch, 131072 rows = 4,456,448 B = 4.25 MiB; row-list cap 16384 fail-closed; nucleus without sidecar_exact_z_tail fail-closed; default 0 = bit-identical)"),
        detail::mk_bool("NEFON_SELFCOST_LOOP_EXIT", "0",
                        "Wave-133-D / CONTRACT_06: opt-in Self-Cost E_k=||F(x_k)||_2 loop controller (0 lm_head calls, 0 B extra VRAM; trained loop only; hard k<=4; tau_ratio=0.5; early exit or divergence guard; default 0 = bit-identical)"),
        // ---- Wave-134-C: Zero-Sync B=4 draft->verify device packet (default OFF, bit-identical legacy) ----
        detail::mk_bool("NEFON_B4_ZERO_SYNC_DRAFT_VERIFY", "0",
                        "Wave-134-C: opt-in 2->1 host sync/step for B=4 graph-draft MTP: on eligible steps (captured graph draft with uniform want_k == K for all slots, no decensor, no per-row LoRA phase, no W49A hot tier, NEFON_B4_SPECSPLICE_K4=0) draft_mtp_batch skips its cudaStreamSynchronize and a 1-block kernel packs the verify draft rows straight from the device BatchMtpDraftCtrl (fixed layout M=B*(K+1), 100% TVD=0, fail-closed to the legacy 2-sync path otherwise); default 0 = bit-identical legacy"),
        // ---- Wave-135-C: Full-Live Zero-Sync (sub-flag of W134-C, default OFF, bit-identical legacy / W134-C) ----
        detail::mk_bool("NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE", "0",
                        "Wave-135-C: opt-in sub-flag of NEFON_B4_ZERO_SYNC_DRAFT_VERIFY (both must be 1): lifts W134-C's decensor / per-row-LoRA / NEFON_B4_SPECSPLICE_K4 fail-closed gates by computing decensor_mode_s, lora_phase, row_tables and the SpecSplice merge inside the 1x32 pack kernel on device and replaying batch_slot_phase_ / batch_slot_decensor_think_ on the host after the Verify sync (bit-identical state transition, 100% TVD=0). Still fail-closed: a single slot-2 LoRA gated think/answer (lora_batch_active_ graph key would depend on the unsynced draft rows) and a splice suffix longer than K. Default 0 = bit-identical"),
        // ---- Wave-137-D: 99.9% Live Zero-Sync (sub-flags of W134-C/W135-C, default OFF) ----
        detail::mk_bool("NEFON_B4_ZERO_SYNC_PHASE_BARRIER", "0",
                        "Wave-137-D Fix 1: opt-in sub-flag of NEFON_B4_ZERO_SYNC_DRAFT_VERIFY (requires W135-C live phase path): stop the batched MTP draft gate before emitting a phase-changing token (think_open/think_close and gate-specific inst_close when !expect_think) so no draft row can cross into a gated LoRA phase; enables AllSlotsGuaranteedInactive classification (lora_batch_active_ deterministically false) for Think-phase homogeneous gated adapters, lifting the lora_batch_active_ambiguous fallback (93.2%%). 0 B VRAM, 0 B struct growth (BatchMtpDraftCtrl tail padding). Default 0 = bit-identical"),
        detail::mk_bool("NEFON_B4_ELASTIC12_DRAFT", "0",
                        "Redistribute up to 12 packed verify rows on isolated DIG with ragged zero-sync and four batch slots"),
        detail::mk_bool("NEFON_B4_ELASTIC12_CANONICAL_SORT", "0",
                        "Wave-144B (N94-H23B): opt-in canonical sorted B=4 Elastic-12 graph keys + fairness floor k_min=1: a plan's per-slot depths are sorted descending and packed into one uint32 key so every slot permutation of the same depth multiset maps to ONE graph key. EXACT enumerated cardinality (CPU-test + static_assert proven): rows=B+sum(k)<=12, k in [0,4] -> 355 unsorted tuples collapse to 39 canonical keys; with the fairness floor k_min=1 -> 66 collapse to 11 keys (never starves a drafting slot at k=0). The mission's 125 -> 11 / 5 is NOT reproduced (11 matches only the k_min=1 model). Wave-145-A Pillar 2 LIVE hookup: (1) the k_min=1 fairness floor is applied to the live allocate_elastic12 plan in draft_mtp_batch (TVD=0, fail-closed when the floor cannot be met); (2) the verify graph key is relabeled to the canonical sorted tuple ONLY behind the fail-closed w142a::canonical_sort_gate, which refuses wherever a kernel bakes k[b] as a host scalar (sample_mode 1 per-slot sampler loop: rows=1+slot_dk[b], row_off[b]; disjoint per-row slot map) because a replay across slot permutations would sample the wrong rows. Telemetry: b4_elastic12_canonical_sort_active, b4_elastic12_canonical_keys_observed, b4_elastic12_kmin1_enforced, b4_elastic12_canonical_collapses, b4_elastic12_canonical_verdict. Default 0 = bit-identical legacy"),
        detail::mk_bool("NEFON_B4_ZERO_SYNC_RAGGED_WANT_K", "0",
                        "Wave-137-D Fix 2: opt-in sub-flag of NEFON_B4_ZERO_SYNC_DRAFT_VERIFY (requires W135-C live phase path): allow non-uniform per-slot want_k in the zero-sync verify packet (ragged row_off/M layout, per-slot clamp in pack kernel) so mixed want_k steps (e.g. {2,2,0,2}) take the zero-sync path instead of falling back. 0 B VRAM. Default 0 = bit-identical (uniform want_k only)"),
        // ---- Wave-137-B: Zero-Sync 3-Way Draft Fusion (sub-flag of W135-C, default OFF, bit-identical legacy / W135-C) ----
        detail::mk_bool("NEFON_B4_ZERO_SYNC_TRIE_FUSION", "0",
                        "Wave-137-B: opt-in sub-flag of NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE (both must be 1): on zero-sync B=4 steps, publish pre-draft host SymbolTrie candidates (already-committed tokens only) into the W135-C SpliceOverride and merge them on device inside w134c_pack_verify_draft_pkt_kernel with the same priority cascade as W134-E/W135-D (SpecSplice > SymbolTrie [mtp_prob_max gate on out_draft_probs[b][0]] > FastMTP), preserving exact shape M=B*(K+1) (0 extra HIP graph keys, 0 extra H2D copies, 0 extra syncs, 0 B extra VRAM, 100% TVD=0). Post-Verify sync replays the same pure decision helper for telemetry/EMA parity. Default 0 = bit-identical"),
        // ---- Wave-134-B (CONTRACT_09): JCGA-EXL3 guard + B4-ZeroWeight-Think (0 B, default OFF) ----
        detail::mk_bool("NEFON_B4_ZEROWEIGHT_THINK", "0",
                        "Wave-134-B / CONTRACT_09: opt-in B4-ZeroWeight-Think hybrid Exec/AST + MoE-CD branch selector and headroom controller (0 B extra weights; default 0 = OFF)"),
        detail::mk_bool("NEFON_JCGA_EXL3_GUARD", "0",
                        "Wave-134-B / CONTRACT_09: opt-in JCGA-EXL3 dual-guarded suh/svh scale + cold-tier verifier (0 B VRAM, 0 kernel changes; default 0 = OFF)"),
        // ---- Wave-136-C: B=4 GDP-32L Launch Collapse (default OFF, bit-identical legacy) ----
        detail::mk_bool("NEFON_B4_GDP_LAUNCH_COLLAPSE", "0",
                        "Wave-136-C: opt-in B=4 GDP decode/verify (d_batch_pkt path, 9<=M<=16) decay+beta BF16 pair GEMV full-occupancy dispatch: the legacy M>8 path runs bf16_linear_direct_small_n_pair_kernel on ceil(M/4)=3 CTAs at M=12 (3.1% of 96 CUs, all 576 KiB of w_decay+w_beta streamed per CTA); with the flag the bit-identical 64-thread w136c_bf16_pair_fullocc_kernel runs dim3(ceil(N_tot/8), M)=144 CTAs (0 B VRAM, 0-ULP per element: same 8-lane FMA chain + same 8-lane shuffle butterfly). Audit [C]: gdp_decode_fused_h3_batch_parallel_kernel already fuses g/beta_sig/z-gate/RMSNorm inline and NEFON_GDP_WO_FUSED_I8 is prefill-only (M>=256), so 0 launches are collapsible around fused_h3 (b4_gdp_launches_saved stays 0, truthfully); default 0 = legacy bit-identical"),
        // ---- Wave-143-C: Elastic-12 isolated-slot capacity + Pro-VII V4 compaction + W136-C early stop (default OFF) ----
        detail::mk_bool("NEFON_B4_V4_COMPACT_PRO7_UNLOCK", "0",
                        "Wave-143-C: opt-in lift of the W125-B1 Pro-VII multi-slot veto on V4 B4HardRows per-row compaction (M=12 -> M_hard) WITHOUT requiring NEFON_B4_LOCAL_TOPK_REUSE: inside a compacted pass the m=1 top-K reuse is forced on and the Pro-VII route is provably dead (b4_packet_will_use_pro7_route() returns false while b4_pair_compact_.active, the remote batch RPC requires !v4_m2_reuse_topk_here, try_pro7_replay requires d_batch_pkt == nullptr), so the compacted m=2..k passes run exactly today's proven local-XTX DSA path. Still requires NEFON_B4_PER_ROW_SPECDEPTH=1 (that gate is untouched); fail-closed on any stash/packet mismatch. 0 B VRAM. Default 0 = bit-identical legacy veto"),
        detail::mk_bool("NEFON_B4_GDP_FULLOCC_EARLY_STOP", "0",
                        "Wave-143-C: opt-in d_early_stop support for the W136-C M=9..16 decay+beta full-occupancy kernel (requires NEFON_B4_GDP_LAUNCH_COLLAPSE=1): the M=12 V4 m=3 pass always carries active_v4_early_stop_, which used to reject the 144-CTA kernel as EarlyStop (wave-141 soak: 220,880 fallbacks, launches_saved=0). With the flag the bit-identical w143c_bf16_pair_fullocc_early_stop_kernel adds the same MEGA_EARLY_EXIT_IF_STOPPED() top-of-kernel test the M<=8 split-K path already honours (flag set -> store nothing, flag clear -> 0-ULP), so M=12 gets 96-CU occupancy instead of 3 CTAs (3.1%). M<=8 keeps bf16_gemv_pair_splitk_kernel untouched. 0 B VRAM. Default 0 = legacy EarlyStop rejection"),
        // ---- Wave-145-C (N96-H45A / N97-H49A): F2 BLOCK_SCALED_INT16_POW2 WY LDS + F3 fused gate+res+sum_sq (default OFF) ----
        detail::mk_bool("NEFON_B4_GDP_WY_BS_INT16_LDS", "0",
                        "Wave-145-C (N96-H45A F2 + N97-H49A GO_TOP1): opt-in BLOCK_SCALED_INT16_POW2 Chunkwise-WY GDP-H3 LDS kernel (2 B/elem + 64 B per-row pow2 int8 exponents, 25,536 B static LDS <= 25,920 B -> 2 CTAs/CU on gfx1100, optional HET_FP32_SLOW79 exact-FP32 slow-head bypass, 0 overflow at |S|=80K, 0% swamping vs BF16, >=7x tighter than FP16). Default 0 = legacy path"),
        detail::mk_bool("NEFON_B4_GDP_F3_FUSED_OUT_RES_SUMSQ", "0",
                        "Wave-145-C (N96-H45A F3): opt-in fused O_proj_post + SiLU gate + residual add + deterministic FP32 RMSNorm sum_sq/inv_rms kernel (M in [1..16], H=3072, 36 B LDS, 0/0 spills). Default 0 = legacy path"),
        // ---- Wave-146-A: F1 Col-Tiled QKV+Gate + N101-H91C NT Tier-2 MALL Guard (default OFF) ----
        detail::mk_bool("NEFON_B4_GDP_F1_COLTILED_QKV_GATE", "0",
                        "Wave-146-A (N96-H45A F1): opt-in column-tiled QKV+Z-Gate+Decay+Beta BF16 fused projection kernel (<= 104 VGPR, <= 8 KiB LDS, 0/0 spills on gfx1100; direct F2-packed output eliminates F2 pack adapter when both F1+F2 are ON). Default 0 = legacy path"),
        detail::mk_bool("NEFON_B4_GDP_F1_EXL3_SWZ", "0",
                        "Wave-151-B (N113-H213 F1-EXL3): opt-in C4_K64_SWZ fused EXL3 mul1 unpack + col-tiled QKV+Z-Gate+Decay+Beta Wave32 kernel (stride=36 swizzled LDS <= 2 KiB, 0 BC, 0/0 spills on gfx1100). Default 0 = legacy path"),
        detail::mk_bool("NEFON_B4_MALL_NT_TIER2_BYPASS", "0",
                        "Wave-146-A (N101-H91C): opt-in Non-Temporal Tier-2 MALL bypass guard enforcing 48.0 + 18.0 + 5.06 = 71.06 MiB <= 96 MiB resident MALL budget (forces nt_override=1 on Tier-2 27.56 MiB streaming weights and rejects double-resident scratch aliases). Default 0 = legacy path"),
        // ---- Wave-138-B / CONTRACT_14: GDP-H3 fork planner + per-row 2-LoRA routing (default OFF) ----
        detail::mk_bool("NEFON_GDPH3_FORK_PLANNER", "0",
                        "Wave-138-B / CONTRACT_14: opt-in GDP-H3 CoW NoPE-DSA fork placement planner (XTX->Pro7->DDR5 pinned fail-closed; hard-kills independent_kv_bank; 0 B VRAM, 0 B runtime overhead when OFF; default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_PER_ROW_2LORA_DOMAIN_ROUTE", "0",
                        "Wave-138-B / CONTRACT_14: opt-in B=4 IsoTopK guard + per-row 2-LoRA domain router (cpp20/hip/python->slot3a, lean4/math->slot3b, general/de_en->base; unified-LoRA cosine crossover + DE/EN drift hard gates; 0 B runtime delta, 0 cohort parking; default 0 = OFF)"),
        // ---- Wave-144-E (N95-H30B / N95-H30C): Zero-VRAM RCU V-Cache Trie + Smooth NoPE-DSA n_ret(L) (default OFF) ----
        detail::mk_bool("NEFON_B4_VCACHE_SHARED_RCU_TRIE", "0",
                        "Wave-144-E (INV-H30B): opt-in 7950X3D CCD0 96 MiB V-Cache lock-free EPOCH_TAGGED_RCU shared repo suffix-trie (exact 16 B slot, DELTA_10% RCU double-buffer, 48 MiB shared / 16 MiB per-slot cap, hard-kill >= 64 MiB or FULL_COPY_2x >= 32 MiB, 0.00% stale, TVD=0; default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_SMOOTH_NOPE_DSA_NRET", "0",
                        "Wave-144-E (INV-H30C): opt-in context-adaptive smooth NoPE-DSA n_ret(L)/W_loc(L) scheduler with Delta_hyst=2048 hysteresis and PIN_RESCUE_FOLD (H_q AND delta_page >= 0.20) in an exact 64 B CRC-sealed device control struct (0 extra HIP graph keys; default 0 = OFF)"),
        // ---- Wave-146-C (N98-H70A / N101-H96C / N96-H37B): Global Cold + 2 MiB RCU + L2-Only Mixed INT8 LoRA (default OFF) ----
        detail::mk_bool("NEFON_MOE_GLOBAL_COLD_SELECTOR", "0",
                        "Wave-146-C (N98-H70A): opt-in global (layer, expert) cold-expert selector ranked by live hit counts with deterministic (hits, l*E+e) tie-break and HotPerm inv_perm remapping (0 B extra VRAM, TVD=0, fail-closed on non-uniform E; default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_VCACHE_RCU_HUGEPAGE", "0",
                        "Wave-146-C (N101-H96C): opt-in RAII 2 MiB Hugepage backing (MAP_HUGETLB -> mmap+MADV_HUGEPAGE 2 MiB aligned fallback -> munmap) for RcuTrieSlab (default 0 = OFF, keeps std::vector backing)"),
        detail::mk_bool("NEFON_B4_LORA_INT8_L2_MALL_BYPASS", "0",
                        "Wave-146-C (N96-H37B): opt-in 64 B per-row mixed-adapter INT8_PER_RANK LoRA path with gfx1100 disassembly-verified slc=1, glc=0, dlc=0 (CPOL=0b100) L2-only weight loads (0 extra HIP graph keys; default 0 = OFF)"),
        // ---- Wave-146-D (N102-Z8 / N101-H96A / V20-C1): Wave32 rANS, Slow-79 Kahan + Fast-689 BLK-INT8, Whittle B=4 Scheduler (default OFF) ----
        detail::mk_bool("NEFON_OCULINK_WAVE32_RANS", "0",
                        "Wave-146-D (N102-Z8): opt-in bit-exact Wave32 interleaved 12-bit rANS codec with 16 KiB packed LDS LUT and fail-closed raw bypass for OCuLink K4V2/K2V2 transfer (default 0 = OFF)"),
        detail::mk_bool("NEFON_GDP_SLOW79_KAHAN_FAST689_INT8", "0",
                        "Wave-146-D (N101-H96A): opt-in hetero GDP-H3 state compression with slow-79 1-scalar Kahan residual (FP16_ERRFB) and fast-689 BLK-INT8(s=2^e) (-44.15% HBM main state, 96.00 -> 53.61 MiB B=4; default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_WHITTLE_PREFIX_SCHEDULER", "0",
                        "Wave-146-D (V20-C1): opt-in zero-allocation RMAB Whittle-index B=4 prefix-aware cache eviction (O(log N) log-domain min-heap) and starvation-free batch admission scheduler (default 0 = OFF)"),
        // ---- Wave-147-A (ZOOM24-2): Exact Linear-Time SAM/DAWG Substring-Splice KV Reuse (default OFF) ----
        detail::mk_bool("NEFON_B4_SAM_DAWG_SUBSTRING_SPLICE", "0",
                        "Wave-147-A (ZOOM24-2): opt-in exact linear-time Myhill-Nerode SAM/DAWG substring-splice KV reuse engine with mandatory GDP-H3 boundary-heal gate L_min* = k_b + 32 tokens (0.22-7.0 MiB CCD0 L3; default 0 = OFF)"),
        // ---- Wave-147-B (V22-A / H161A): Hybrid Symplectic Stormer-Verlet Slow-79 + Entropy-Gated Dyn-K Router (default OFF) ----
        detail::mk_bool("NEFON_GDP_SYMPLECTIC_VERLET_SLOW79", "0",
                        "Wave-147-B (V22-A): opt-in hybrid GDP-H3 state stepper applying volume-preserving symplectic Stormer-Verlet (Kick-Drift-Kick, det(J)=1) to the 79 spectral anchor heads and dissipative decay to the 689 fast heads (0 B extra VRAM; default 0 = legacy path)"),
        detail::mk_bool("NEFON_MOE_ENTROPY_DYNK_ROUTER", "0",
                        "Wave-147-B (H161A): opt-in Wave32 entropy-gated dynamic-K (K in {6,8,10}) MoE router TopK kernel (E=512, M in [1..16], single launch, fail-closed K=10 on NaN/Inf/high entropy, hard-rejects uniform K=6; default 0 = fixed K=10 path)"),
        // ---- Wave-147-C (ZOOM24-3 / V22-C): Exact Hawkes Avalanche Governor + Blackwell 4D Multi-SLA Controller (default OFF) ----
        detail::mk_bool("NEFON_B4_HAWKES_BLACKWELL_GOV", "0",
                        "Wave-147-C (ZOOM24-3 / V22-C): opt-in zero-alloc exact Hawkes self-exciting avalanche pacing governor and vector-valued Blackwell Approachability 4D multi-SLA :4481 advisory telemetry in /api/stats (default 0 = OFF)"),
        // ---- Wave-148-B (H177B): Log-Space 5-State HMM Joint (M, K, R, alpha_wsp) Controller (default OFF) ----
        detail::mk_bool("NEFON_B4_HMM_JOINT_CONTROLLER", "0",
                        "Wave-148-B (H177B): opt-in zero-alloc log-space 5-state HMM joint (M, K, R, alpha_wsp) controller advisory telemetry in /api/stats with asymmetric DEEP_PROOF guard (default 0 = OFF)"),
        // ---- Wave-147-D (V22-B1 / V22-B2 / H161C): BvN TDM Switch, GF(256) Fountain, HYBRID_MIN Cold Floor (default OFF) ----
        detail::mk_bool("NEFON_OCULINK_BVN_TDM_SWITCH", "0",
                        "Wave-147-D (V22-B1): opt-in exact Birkhoff-von Neumann doubly-stochastic OCuLink/DMA TDM switch (Hopcroft-Karp peeling + Caratheodory K<=(N-1)^2+1, 0 collisions, 100% asymptotic capacity; default 0 = OFF)"),
        detail::mk_bool("NEFON_OCULINK_GF256_FOUNTAIN", "0",
                        "Wave-147-D (V22-B2): opt-in rateless GF(256) (poly=0x11D) fountain 0-RTT KV-page streamer with full-pivot Gauss-Jordan decode (default 0 = OFF)"),
        detail::mk_int("NEFON_MOE_GLOBAL_COLD_MIN_PER_LAYER", "0", 0, 512,
                       "Wave-147-D (H161C): opt-in per-layer minimum cold-expert floor (HYBRID_MIN*) for global cold-expert selector (0 = OFF / pure global; fail-closed if L*min > cold_slots)"),
        // ---- Wave-148-C (ZOOM30-1 / ZOOM30-3): FastCDC Dual-Mask 1K Chunking + SG/RANSAC_300 Telemetry (default OFF) ----
        detail::mk_bool("NEFON_PREFIX_FASTCDC_CHUNK1K", "0",
                        "Wave-148-C (ZOOM30-1): opt-in exact Gear dual-mask normalized FastCDC prefix KV chunker (avg=1024, nc=2, GDP-H3 guard avg>=512 / band [1024,2048]; default 0 = OFF)"),
        detail::mk_bool("NEFON_TELEMETRY_SG_RANSAC_FILTER", "0",
                        "Wave-148-C (ZOOM30-3): opt-in exact Savitzky-Golay (MGS QR) and deterministic RANSAC_300 spike-proof thermal/latency telemetry filter (default 0 = OFF)"),
        // ---- Wave-148-D (V23-C / V23-B1 / V23-B2): SNF Lattice Verifier, Edmonds Matroid Co-Scheduler, Lovasz Submodular Cache (default OFF) ----
        detail::mk_bool("NEFON_SNF_LATTICE_CONFLICT_CERT", "0",
                        "Wave-148-D (V23-C): opt-in exact __int128 HNF/SNF gfx1100 32-bank LDS & 24-ch GDDR6 zero-conflict compiler verifier (gcd(det(A), 96)==1, zero floats; default 0 = OFF)"),
        detail::mk_bool("NEFON_DUALGPU_EDMONDS_MATROID_SCHED", "0",
                        "Wave-148-D (V23-B1): opt-in exact Edmonds/Frank weighted matroid-intersection dual-GPU co-scheduler (Partition M1 intersect Transversal/Graphic M2; default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_LOVASZ_SUBMOD_CACHE", "0",
                        "Wave-148-D (V23-B2): opt-in exact continuous Lovasz-extension submodular B=4 cache selector and projected-subgradient SFM (default 0 = OFF)"),
        // ---- Wave-149-A (H180A / V24-B): Parseval WHT-64 NoPE-DSA Q·K^T + VALU Minimax Remez exp/SiLU (default OFF) ----
        detail::mk_bool("NEFON_DSA_PARSEVAL_WHT64_NOPE", "0",
                        "Wave-149-A (H180A): opt-in Parseval WHT-64 fused NoPE-DSA Q·K^T kernel using 27 B/key (2-bit Lloyd-Max + FP16 scale + 3 FP16 outliers; 4.74x compression, 7.11x VGPR reduction, strictly fail-closed on RoPE layers; default 0 = OFF)"),
        detail::mk_bool("NEFON_VALU_REMEZ_EXP_SILU", "0",
                        "Wave-149-A (V24-B): opt-in gfx1100 VALU minimax Remez deg 5/7 range-reduced exp(-x) (0 SFU), even Remez deg 6 SiLU(x) (5 VALU, 0 SFU), and wide-tail Pade [3/4] exp(-x) on [0,16] (default 0 = OFF)"),
        // ---- Wave-149-B (V25-A / V25-C1 / V25-C2): Precond PDHG Allocator, Exact Rational Sturm, Per-Chip Dilworth Queues (default OFF) ----
        detail::mk_bool("NEFON_DUALGPU_PDHG_ALLOC", "0",
                        "Wave-149-B (V25-A): opt-in exact preconditioned Pock-Chambolle PDHG multi-scale dual-GPU allocator (O(nnz), 0 matrix inversions, Banert-2023/CP-2011 stability guard; default 0 = OFF)"),
        detail::mk_bool("NEFON_STURM_EXACT_POLE_CERT", "0",
                        "Wave-149-B (V25-C1): opt-in exact zero-float arbitrary-precision rational Sturm real-root and pole isolator (default 0 = OFF)"),
        detail::mk_bool("NEFON_KFD_PERCHIP_DILWORTH_QUEUES", "0",
                        "Wave-149-B (V25-C2): opt-in exact per-chip Dilworth DAG minimum KFD-queue decomposition via Hopcroft-Karp + Konig antichain (default 0 = OFF)"),
        // ---- Wave-149-C (ZOOM31-1 / ZOOM31-2 / ZOOM31-3): Hodge-DEC Thrash Auditor, O(n) PAVA Calibrator, D* Lite Replanner (default OFF) ----
        detail::mk_bool("NEFON_TIER_HODGE_THRASH_AUDIT", "0",
                        "Wave-149-C (ZOOM31-1): opt-in exact Helmholtz-Hodge DEC simplicial flow decomposition auditor for cyclic tier-thrash recovery where div(f) is blind (default 0 = OFF)"),
        detail::mk_bool("NEFON_SPEC_PAVA_ISOTONIC_CALIB", "0",
                        "Wave-149-C (ZOOM31-2): opt-in zero-alloc exact O(n) weighted PAVA isotonic calibrator with KKT verifier, min_cal>=500 overfit guard, and conformal margin +delta_n (default 0 = OFF)"),
        detail::mk_bool("NEFON_FABRIC_DSTAR_LITE_ROUTE", "0",
                        "Wave-149-C (ZOOM31-3): opt-in exact incremental D* Lite link-spike replanner with k_m key shift and >=5% storm crossover guard falling back to scratch Dijkstra (default 0 = OFF)"),
        // ---- Wave-149-D (V24-A / V24-C1 / V24-C2): LLL+Babai EXL3, Shapley-Folkman Allocator, Kemeny Tier Cut (default OFF) ----
        detail::mk_bool("NEFON_EXL3_LLL_BABAI_QUANT", "0",
                        "Wave-149-D (V24-A): opt-in exact LLL (delta=3/4) + Babai nearest-plane Hessian-skewed EXL3 lattice quantizer with Bareiss |det(U)|==1 and off-diagonal kappa gate (default 0 = OFF)"),
        detail::mk_bool("NEFON_MOE_SHAPLEY_FOLKMAN_ALLOC", "0",
                        "Wave-149-D (V24-C1): opt-in exact Shapley-Folkman Dantzig-Wolfe 14,336-expert allocator (d=3 budgets, Caratheodory reduction n_frac<=3; default 0 = OFF)"),
        detail::mk_bool("NEFON_MOE_KEMENY_TIER_CUT", "0",
                        "Wave-149-D (V24-C2): opt-in exact Perron-Frobenius / Drazin A^# directed Kemeny-minimizing cross-chip MoE tier cut (default 0 = OFF)"),
        // ---- Wave-150-B (H154): Pro-VII Opcode 20 DiffCacheKvRefresh + Dirty/Border 0xC000 (default OFF) ----
        detail::mk_bool("NEFON_PRO7_DIFFCACHE_KV_REFRESH", "0",
                        "Wave-150-B (H154): opt-in Pro-VII Opcode 20 DiffCacheKvRefresh (0xC000 Dirty/Border flags, selective dirty+1-hop border HBM2 refresh, 0 B extra XTX VRAM; default 0 = off)"),
        // ---- Wave-150-C (H199A / H198A): Fused Gate+Up+SwiGLU Wave32 + 1.58b Ternary QAT B=8 M=6 (default OFF) ----
        detail::mk_bool("NEFON_FFN_FUSED_GATE_UP_SWIGLU", "0",
                        "Wave-150-C (H199A): opt-in gfx1100 Wave32 fused Gate+Up+SwiGLU kernel (<=40 VGPR, 32-bank padded LDS <=8 KiB, optional WHT-64 NoPE input, fail-closed on Fused-All-3 and RoPE+WHT64; default 0 = OFF)"),
        detail::mk_bool("NEFON_DRAFT_TERNARY_1P58B_B8M6", "0",
                        "Wave-150-C (H198A): opt-in 1.58-bit ternary QAT draft (3^5=243<=256 base-3 packing, 1.725 bpw w/ FP16 g=128 scale, B=8 M=6 T=48<64 WMMA cliff guard, TOP64 TVD=0 verifier; default 0 = OFF)"),
        // ---- Wave-150-D (CONTRACT_50 V26 + Z32): Safeguarded AA(m), Octagon DBM, Lugannani-Rice, Blahut-Arimoto + GMRES(20)+ILU(0) (default OFF) ----
        detail::mk_bool("NEFON_SOLVER_SAFEGUARDED_AA", "0",
                        "Wave-150-D (V26-A): opt-in safeguarded Anderson Acceleration AA(m) (m in {2..8}, MGS2 QR, Pollack-Rebholz / Zhang-O'Donoghue-Boyd residual safeguard with damped Picard fallback; default 0 = OFF)"),
        detail::mk_bool("NEFON_VRAM_OCTAGON_DBM_CERT", "0",
                        "Wave-150-D (V26-B): opt-in zero-float exact int64 Octagon DBM (Mine 2006) relational hardware envelope certifier (XTX/Pro-VII/CCD0/OCuLink; default 0 = OFF)"),
        detail::mk_bool("NEFON_SLA_LUGANNANI_RICE_TAIL", "0",
                        "Wave-150-D (V26-C): opt-in exact Lugannani-Rice saddlepoint extreme-tail risk estimator (10^-3..10^-12 with removable-singularity series near t*->0; default 0 = OFF)"),
        detail::mk_bool("NEFON_RATE_DIST_BLAHUT_ARIMOTO", "0",
                        "Wave-150-D (Z32): opt-in exact discrete Blahut-Arimoto rate-distortion/capacity allocator and restarted GMRES(20)+ILU(0) non-symmetric Krylov solver (default 0 = OFF)"),
        // ---- Wave-151-A: AQL-2 Non-Blocking Submit/Wait Split + Bounded SIGTERM Shutdown ----
        detail::mk_bool("NEFON_B4_AQL2_ASYNC_SUBMIT", "0",
                        "Wave-151-A Pillar 1: opt-in 1-step pipelined non-blocking AQL-2 submit/wait split for BatchDecode with low-latency bounded HSA_WAIT_STATE_ACTIVE spin + 50 us micro-yield (eliminates 7 ms /dev/kfd BLOCKED sleep while draining deterministically on D2H/H2D/teardown barriers). Default 0 = legacy synchronous replay"),
        detail::mk_int("NEFON_SHUTDOWN_JOIN_TIMEOUT_MS", "2000", 50, 30000,
                       "Wave-151-A Pillar 2: bounded shutdown join timeout in milliseconds for HeteroStreamBatchRunner::stop() and SIGTERM SignalWatcher hard watchdog (default 2000, range 50..30000)"),
        // ---- Wave-151-C (N112-Z36 / N113-H213): GP Matern-5/2 Auto-Tuner, 256-Particle OCuLink Filter, RCU-Capped HotPerm Swapper (default OFF) ----
        detail::mk_bool("NEFON_B4_GP_MATERN52_AUTOTUNER", "0",
                        "Wave-151-C (N112-Z36): opt-in exact isotropic/ARD Matern-5/2 3D Gaussian Process Expected-Improvement Bayesian online auto-tuner for (M, global_cap, T_reset) with Zero-TTM-Cliff feasibility mask (default 0 = OFF)"),
        detail::mk_bool("NEFON_OCULINK_PARTICLE_FILTER_256", "0",
                        "Wave-151-C (N112-Z36): opt-in zero-alloc 256-particle Kitagawa systematic-resampling state-space filter for bimodal OCuLink latency/glitch regime tracking (default 0 = OFF)"),
        detail::mk_bool("NEFON_MOE_RCU_CAPPED_HOTPERM_SWAP", "0",
                        "Wave-151-C (N113-H213): opt-in bounded-DMA (<=128 cold / <=256 hot per epoch) 2-tier SPLIT(1.00, 0.90) / SPLIT_AW(0.90, 0.50) double-buffered RCU HotPerm swapper (default 0 = OFF)"),
        // ---- Wave-151-D (N113-Z37): Exact Dykstra Polytope Projection, BH/BY-FDR Expert-Drift, STOMP Matrix Profile (default OFF) ----
        detail::mk_bool("NEFON_ALLOC_DYKSTRA_PROJECTION", "0",
                        "Wave-151-D (N113-Z37): opt-in exact Boyle-Dykstra alternating projection onto intersecting box and hardware half-space constraints (XTX/Pro-VII/OCuLink/CCD0) with KKT certification (default 0 = OFF)"),
        detail::mk_bool("NEFON_MOE_BH_BY_FDR_DRIFT", "0",
                        "Wave-151-D (N113-Z37): opt-in exact Benjamini-Hochberg (BH) and Benjamini-Yekutieli (BY) FDR live MoE expert-drift detector with Laplace Mills-ratio log-p tail (default 0 = OFF)"),
        detail::mk_bool("NEFON_TELEMETRY_STOMP_DISCORD", "0",
                        "Wave-151-D (N113-Z37): opt-in exact O(n^2) STOMP Matrix Profile motif and amplitude-matched shape-discord telemetry engine with flatline sigma-floor guard (default 0 = OFF)"),
        // ---- Wave-152-B: AQL-2 Turbo Spin Last-1.5% Gap Killer + Op 20 Diff-Cache-KV Host-Side IPC Client ----
        detail::mk_int("NEFON_B4_AQL2_TURBO_SPIN_US", "400", 0, 5000,
                       "Wave-152-B Pillar 1: pure user-space HSA_WAIT_STATE_ACTIVE spin window in microseconds before the first 50 us micro-yield on every BatchDecode async drain when NEFON_B4_AQL2_ASYNC_SUBMIT=1 (default 400 replaces the fixed 150 us of Wave-151-A; 0 = yield every poll). Fast decode steps (remaining <= spin) complete with ZERO OS scheduler wakeup jitter; slow steps still yield bounded (default 400, range 0..5000)"),
        detail::mk_bool("NEFON_PRO7_DIFFCACHE_CLIENT_ENABLE", "0",
                        "Wave-152-B Pillar 2: opt-in host-side Pro7IpcClient::diffcache_kv_refresh_slot (Pro7Opcode::DiffCacheKvRefresh=20, 0xC000 Dirty/Border). Fail-closed on missing kPro7CapDiffCacheKv sidecar capability bit; sorts + validates spans locally with the sidecar's own pro7_validate_diffcache_hdr_and_spans before staging into the 140 KiB SHM slot (default 0 = OFF)"),
        // ---- Wave-152-C (V29 + V30): Zolo-PD polar, Ruiz-Knight equilibration, Eisenberg-Gale Fisher allocator, Bunch-Kaufman + Hager-Higham (default OFF) ----
        detail::mk_bool("NEFON_QUANT_ZOLOPD_POLAR_ROT", "0",
                        "Wave-152-C (V29-A): opt-in exact Zolo-PD polar decomposition A = U H (Nakatsukasa-Freund 2016: AGM elliptic K(k), Landen sn/cn/dn, Zolotarev poles r = 8 at kappa = 1e10, <= 2 iterations to ||U^T U - I||_F <= 1e-13) for EXL3 weight-tile orthogonal rotation (default 0 = OFF)"),
        detail::mk_bool("NEFON_QUANT_RUIZ_KNIGHT_EQUIL", "0",
                        "Wave-152-C (V30-B): opt-in Ruiz-Knight L_2 matrix equilibration D_r A D_c (symmetric Newton-CG core + alternating Sinkhorn sweeps, rows/cols to unit L_2 norm at 1e-12, fail-closed zero-row/reducible clamp) as EXL3 quantization conditioning with D^-1 absorbed into FP16 suh/svh (default 0 = OFF)"),
        detail::mk_bool("NEFON_ALLOC_EISENBERG_GALE_FISHER", "0",
                        "Wave-152-C (V30-C): opt-in exact Eisenberg-Gale Fisher market equilibrium allocator (proportional-response mirror ascent + active-set price polish; KKT-certified market clearing, 0.00% budget burn, envy-free, Pareto-optimal) for XTX VRAM / Pro-VII KV / OCuLink slots across Pi-swarm agents (default 0 = OFF)"),
        detail::mk_bool("NEFON_DIAG_BUNCH_KAUFMAN_HAGER", "0",
                        "Wave-152-C (V29-B): opt-in exact Bunch-Kaufman P A P^T = L B L^T symmetric-indefinite factorization with Sylvester inertia and Hager-Higham block t = 4 matrix-free ||H^-1||_1 / kappa_1 estimator (<= 5 block solve steps) for live Hessian diagnostics (default 0 = OFF)"),
        // ---- Wave-152-D (Z38/Z41/Z42 + H231): Streaming Telemetry, Zero-Overhead Filters & Causal Per-Layer Adaptive HotPerm (default OFF) ----
        detail::mk_bool("NEFON_TELEMETRY_GK_DDSKETCH", "0",
                        "Wave-152-D (Z38/Z41): opt-in exact Greenwald-Khanna (2001) epsilon-quantile summary (epsilon=0.005) + exact DDSketch (alpha=0.01, gamma=(1+alpha)/(1-alpha), collapsing-lowest) with bit-identical 8-worker merge for latency telemetry (default 0 = OFF)"),
        detail::mk_bool("NEFON_PREFIX_BINARY_FUSE8", "0",
                        "Wave-152-D (Z42): opt-in exact 3-wise XOR BinaryFuse8 prefix/chunk membership filter (~9 bits/key, FPR ~1/256, 0 false negatives, 3 contiguous-segment reads) replacing 8-probe Bloom lookups (default 0 = OFF)"),
        detail::mk_bool("NEFON_DRIFT_ADWIN_BANDTPOMPE", "0",
                        "Wave-152-D (Z42): opt-in exact ADWIN2 exponential-histogram drift detector (Hoeffding/Bernstein cut) + Bandt-Pompe d=4 permutation-entropy loop discriminator for decode trajectories (default 0 = OFF)"),
        detail::mk_bool("NEFON_MOE_PER_LAYER_JSD_HOTPERM", "0",
                        "Wave-152-D (H231): opt-in causal per-layer JSD-adaptive HotPerm planner (alpha_l in [0.15, 0.85] from cross-layer min-max of JSD(history, latest), no lookahead) over the 28-layer expert-hit telemetry (default 0 = OFF)"),
        // ---- Wave-153-E: MegaSlot Adaptation of oMLX #7347 (default OFF) ----
        detail::mk_bool("NEFON_B4_BLOCK_VERIFY_2403", "0",
                        "Wave-153-E: opt-in exact Sun et al. (2024) Block Verification (arXiv:2403.10444, TVD=0) with dense and O(k) point-mass copy paths (default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_TOOL_TEXT_UNESCAPE_COPY", "0",
                        "Wave-153-E: opt-in zero-<regex> lazy JSON unescape and tool line-number prefix stripping over 8192-token blocks feeding RCU-Trie/SpecSplice (default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_MTP_COPY_FOLLOW", "0",
                        "Wave-153-E: opt-in MtpCopyFollowChainer follow() extension after FastMTP drafts using ((16,10),(8,5),(4,3)) thresholds with phase-barrier guard (default 0 = OFF)"),
        detail::mk_bool("NEFON_SCHNELLSPUR_V2_WIDE_256", "0",
                        "Wave-153-E: opt-in B=1 solo sampled Schnellspur v2 Wide-Copy K=15->31->63->127->255 prefill-verify FSM with 32L GDP-H3 VRAM snapshot guard (default 0 = OFF)"),
        // ---- Wave-153-B (N113-H252B / H260B / H258A): Dual-Sink FP16 Anchors + OCuLink ALP_RD Scales & M-Step Coalescer (default OFF) ----
        detail::mk_bool("NEFON_DSA_DUAL_SINK_FP16_ANCHORS", "0",
                        "Wave-153-B (N113-H252B/H260B): opt-in 4 BOS + K8/K12 dynamic secondary attention-sink Ruiz-equalized FP16 anchors across 8 NoPE-DSA layers (<=144 KiB; default 0 = OFF)"),
        detail::mk_int("NEFON_DSA_DUAL_SINK_K_DYNAMIC", "8", 0, 12,
                       "Wave-153-B (N113-H260B): number of dynamic secondary attention-sink FP16 anchor slots per NoPE-DSA layer (default 8, range 0..12; K_s=4->80 KiB, K_s=8->112 KiB, K_s=12->144 KiB)"),
        detail::mk_bool("NEFON_PRO7_OCULINK_ALPRD_SCALES", "0",
                        "Wave-153-B (N113-H258A): opt-in 0-ULP lossless ALP_RD bit-split dictionary codec for FP16/BF16 KV scale transport over OCuLink (RAW fallback, 0% bloat; default 0 = OFF)"),
        detail::mk_bool("NEFON_PRO7_OCULINK_COALESCE_MSTEP", "0",
                        "Wave-153-B (N113-H258A): opt-in commit-only M-step multi-layer OCuLink append coalescer preserving 64-B AppendChunkHdr ABI (default 0 = OFF)"),
        // ---- Wave-153-C (N113-H250B / N113-H246B / N114-H274): Roaring Hybrid, SIEVE_GHOST, AnchorHash 4K, Fenwick Seqlock (default OFF) ----
        detail::mk_bool("NEFON_DSA_ROARING_HYBRID_C2", "0",
                        "Wave-153-C (N113-H250B): opt-in zero-bloat Truncated-c2 Hybrid Roaring with 2-bit-per-block FSM-LUT summary for sparse DSA/FSM masks (default 0 = OFF)"),
        detail::mk_bool("NEFON_KV_SIEVE_GHOST_EVICT", "0",
                        "Wave-153-C (N113-H246B): opt-in O(1) SIEVE_GHOST KV/prefix eviction cache with 0.1C Small probation and 1.0C key-only Ghost admission filter (default 0 = OFF)"),
        detail::mk_bool("NEFON_PRO7_ANCHORHASH_4K", "0",
                        "Wave-153-C (N114-H274A): opt-in <= 4 KiB L1D-resident AnchorHash minimal-disruption consistent shard router (default 0 = OFF)"),
        detail::mk_bool("NEFON_PREFIX_FENWICK_SEQLOCK", "0",
                        "Wave-153-C (N114-H274C): opt-in 112 KiB uint64 Fenwick Binary Indexed Tree with acquire/release Seqlock lock-free prefix accounting (default 0 = OFF)"),
        // ---- Wave-153-D (N113-Z47/Z48/V33/Z52): BBRv1+CoDel, TLSF O(1), Homa SRPT, 16 MiB Bip Buffer (default OFF) ----
        detail::mk_bool("NEFON_OCULINK_BBR_CODEL_CTRL", "0",
                        "Wave-153-D (N113-Z47): opt-in OCuLink PCIe Gen4x4 BBR v1 + CoDel AQM (target=400 us, interval=10 ms) congestion & queue-delay controller (default 0 = OFF)"),
        detail::mk_bool("NEFON_ARENA_TLSF_SUBALLOC", "0",
                        "Wave-153-D (N113-Z48): opt-in O(1) Two-Level Segregated Fit (TLSF) arena sub-allocator with out-of-band metadata and boundary-tag coalescing (default 0 = OFF)"),
        detail::mk_bool("NEFON_B4_HOMA_SRPT_SCHED", "0",
                        "Wave-153-D (N113-Z48): opt-in Homa-style receiver-driven SRPT RPC scheduler with unscheduled bytes and starvation-preventing aging floor (default 0 = OFF)"),
        detail::mk_bool("NEFON_IPC_BIP_BUFFER_16M", "0",
                        "Wave-153-D (N114-Z52): opt-in 16 MiB Simon Cooke Bipartite Buffer zero-wrap-memcpy contiguous IPC/DMA ring buffer (default 0 = OFF)"),
        // ---- Wave-154-D (CONTRACT_53 / N114-B144): Eytzinger+PEF+WM, SuRF, FASTER HybridLog+CPR, FSST, BitWeaving (default OFF) ----
        detail::mk_bool("NEFON_INDEX_EYTZINGER_PEF_WM", "0",
                        "Wave-154-D (H293-1): opt-in 1-indexed branchless EytzingerBfsIndex + PartitionedEliasFanoCodec + WaveletMatrix512 (sigma=512) MoE/DSA indexing pack (default 0 = OFF)"),
        detail::mk_bool("NEFON_PREFIX_SURF_RANGE_FILTER", "0",
                        "Wave-154-D (Z57-1): opt-in LOUDS-Sparse SuRF range filter (Base/Hash8/Real8) with FN=0 guarantee for prefix/KV lookup & range pruning (default 0 = OFF)"),
        detail::mk_bool("NEFON_KV_FASTER_HYBRIDLOG_CPR", "0",
                        "Wave-154-D (Z57-2): opt-in FASTER-style 3-region HybridLog with in-place mutable updates and fuzzy CPR checkpoint FSM (default 0 = OFF)"),
        detail::mk_bool("NEFON_KV_FSST_RANDOM_CODEC", "0",
                        "Wave-154-D (Z58-1): opt-in FSST Fast Static Symbol Table (<=255 1..8-B symbols, escape 0xFF) O(1) random-access metadata key codec (default 0 = OFF)"),
        detail::mk_bool("NEFON_DSA_BITWEAVING_SWAR", "0",
                        "Wave-154-D (Z58-2): opt-in BitWeaving/H delimiter-bit SWAR (zero inter-slot carry) + BitWeaving/V MSB early-prune column scanner for k in {4,8,12} (default 0 = OFF)"),
    };
    return reg;
}

// ---- lookup -------------------------------------------------------------------------

inline const Spec* find_spec(const std::string& name) {
    for (const auto& s : registry()) {
        if (name == s.name) return &s;
    }
    return nullptr;
}

inline int edit_distance(const std::string& a, const std::string& b) {
    const size_t n = a.size();
    const size_t m = b.size();
    if (n == 0) return static_cast<int>(m);
    if (m == 0) return static_cast<int>(n);
    std::vector<int> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = static_cast<int>(j);
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= m; ++j) {
            const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[m];
}

// Closest registered names for a typo, best first.
inline std::vector<std::string> suggest(const std::string& name, int max_results = 3,
                                        int max_distance = 4) {
    std::vector<std::pair<int, std::string>> scored;
    for (const auto& s : registry()) {
        const int d = edit_distance(name, s.name);
        if (d <= max_distance) scored.emplace_back(d, s.name);
    }
    std::sort(scored.begin(), scored.end());
    std::vector<std::string> out;
    for (const auto& s : scored) {
        if (static_cast<int>(out.size()) >= max_results) break;
        out.push_back(s.second);
    }
    return out;
}

// ---- value parsing ------------------------------------------------------------------

inline std::string lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline bool parse_int(const std::string& raw, long long* out) {
    if (raw.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != '\0' || errno == ERANGE) return false;
    if (out) *out = v;
    return true;
}

inline bool parse_float(const std::string& raw, double* out) {
    if (raw.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str() || *end != '\0' || errno == ERANGE) return false;
    if (out) *out = v;
    return true;
}

inline bool parse_bool(const std::string& raw, bool* out) {
    const std::string v = lower_copy(raw);
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        if (out) *out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no" || v.empty()) {
        if (out) *out = false;
        return true;
    }
    // Most call sites read the flag with std::atoi(), so any other integer is legal and
    // simply means "non-zero = on". Only genuinely unparsable text is an error.
    long long n = 0;
    if (parse_int(v, &n)) {
        if (out) *out = (n != 0);
        return true;
    }
    return false;
}

// ---- report -------------------------------------------------------------------------

struct Entry {
    const Spec* spec = nullptr;
    std::string raw;        // environment value (empty when unset)
    bool present = false;   // environment variable exists
    bool valid = true;      // value parsed as the declared type
    bool in_range = true;   // parsed value is inside range/enum (fake values are clamped)
    bool active = false;    // bool: parses true; other types: present and non-empty
    std::string error;      // fatal message when !valid
    std::string warning;    // non-fatal message when !in_range
};

struct Report {
    std::vector<Entry> entries;
    std::vector<std::string> errors;    // invalid values, error-level conflicts
    std::vector<std::string> warnings;  // warnings, reserved flags, redundant pairs
    std::vector<std::string> unknown;   // NEFON_* names that are not in the registry
    std::vector<std::string> active;    // "NAME=value" of everything active
    int registered = 0;

    bool ok() const { return errors.empty(); }

    const Entry* find(const std::string& name) const {
        for (const auto& e : entries) {
            if (e.spec && name == e.spec->name) return &e;
        }
        return nullptr;
    }

    bool is_active(const std::string& name) const {
        const Entry* e = find(name);
        return e != nullptr && e->active;
    }

    std::string value_of(const std::string& name, const char* fallback = "") const {
        const Entry* e = find(name);
        if (e == nullptr) return std::string(fallback);
        if (e->present && e->valid) return e->raw;
        return std::string(fallback);
    }
};

namespace detail {

inline bool starts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

inline std::string trim(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

#if defined(_WIN32)
inline char** environ_table() { return ::_environ; }
#else
inline char** environ_table() { return ::environ; }
#endif

}  // namespace detail

// Snapshot of the current process environment as "NAME=VALUE" strings.
inline std::vector<std::string> current_environment() {
    std::vector<std::string> out;
    char** env = detail::environ_table();
    if (env == nullptr) return out;
    for (char** it = env; *it != nullptr; ++it) out.emplace_back(*it);
    return out;
}

// Map primary MEGASLOT_* names onto the legacy NEFON_* registry names.
// When both spellings are present, MEGASLOT_* wins. The raw MEGASLOT_* entries
// are dropped so the legacy-prefixed validator sees exactly one canonical value
// and never reports a known switch as an unknown variable.
inline std::vector<std::string> normalize_environment(const std::vector<std::string>& env) {
    std::vector<std::string> out;
    out.reserve(env.size());
    for (const auto& kv : env) {
        if (detail::starts_with(kv, "MEGASLOT_")) continue;
        out.push_back(kv);
    }
    for (const auto& kv : env) {
        if (!detail::starts_with(kv, "MEGASLOT_")) continue;
        const size_t at = kv.find('=');
        if (at == std::string::npos) continue;
        const std::string legacy = std::string("NEFON_") + kv.substr(9, at - 9);
        std::vector<std::string> next;
        next.reserve(out.size() + 1);
        for (const auto& cur : out) {
            if (cur.compare(0, legacy.size() + 1, legacy + "=") == 0) continue;
            next.push_back(cur);
        }
        next.push_back(legacy + kv.substr(at));
        out.swap(next);
    }
    return out;
}

// Legacy spelling aliases resolved onto one canonical registry entry.
struct LegacyAlias {
    const char* legacy;
    const char* canonical;
};

inline const std::vector<LegacyAlias>& legacy_aliases() {
    static const std::vector<LegacyAlias> a = {
        {"NEFON_DSA_MQA_WMMA_FAST_K4_VLOOKAHEAD", "NEFON_DSA_MQA_FAST_K4_VLOOKAHEAD"},
    };
    return a;
}

// Conflicting / redundant switch pairs.
inline const std::vector<Conflict>& conflicts() {
    static const std::vector<Conflict> c = {
        {"NEFON_DRAFT_HEAD_Q4", "NEFON_LM_HEAD_SCREEN", "warning",
         "Q4_0 draft head and the dense draft-row screen both scan the draft rows; "
         "enable only one of them"},
        {"NEFON_DRAFT_HEAD_Q4", "NEFON_MTP_NANOSPEC", "warning",
         "the Q4_0 planar draft head supersedes the INT8 NanoSpec FIFO sub-vocab; "
         "NEFON_MTP_NANOSPEC_CAP/CORE are ignored in Q4 mode"},
        {"NEFON_MTP_RING", "NEFON_MTP_SINK", "warning",
         "NEFON_MTP_SINK needs the windowed-MTP ring (NEFON_MTP_RING=1)"},
        {"NEFON_PURE_LRU", "NEFON_TIER2_EVICT", "warning",
         "NEFON_PURE_LRU duplicates NEFON_TIER2_EVICT=lru"},
        {"NEFON_COPRUNE", "NEFON_S2_MOE_REDIRECT", "warning",
         "both CoPrune+ and S2-MoE rewrite the verify expert worklist; the savings do "
         "not compose"},
        {"NEFON_GDN_FUSE_CONV_SWEEP", "NEFON_HIP_GDN_FUSED_CONV_NORM", "warning",
         "two different GDN M=1 conv fusions; pick one"},
        {"NEFON_KV_CACHE", "NEFON_STATETIER_INT8", "warning",
         "NEFON_STATETIER_INT8 quantizes the recurrent state on top of the KV mode"},
        {"NEFON_V4_SKIP_ON_EFFORT_NONE", "NEFON_V4_NONE_ADAPTIVE", "warning",
         "Direct effort=none (NEFON_V4_SKIP_ON_EFFORT_NONE=1) rejects unsupported "
         "NEFON_V4_NONE_ADAPTIVE=1 override"},
        {"NEFON_B4_ZERO_SYNC_DRAFT_VERIFY", "NEFON_B4_SPECSPLICE_K4", "warning",
         "SpecSplice selects/overrides MTP draft ids on the host and needs the synced draft ids; "
         "NEFON_B4_SPECSPLICE_K4=1 forces the legacy 2-sync path (zero-sync never engages) unless "
         "NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE=1 (Wave-135-C merges the splice on device)"},
    };
    return c;
}

// Validate an environment snapshot. `entries` of the snapshot must be "NAME=VALUE".
inline Report validate(const std::vector<std::string>& env) {
    Report rep;
    std::vector<std::string> norm_env = normalize_environment(env);
    // Wave-81 Astra §9.1: resolve legacy spelling aliases onto their canonical entry,
    // warn on legacy alias use, and reject conflicting dual definitions.
    for (const auto& al : legacy_aliases()) {
        const std::string leg_pfx = std::string(al.legacy) + "=";
        const std::string can_pfx = std::string(al.canonical) + "=";
        bool has_leg = false, has_can = false;
        std::string leg_val, can_val;
        for (const auto& kv : norm_env) {
            if (detail::starts_with(kv, leg_pfx.c_str())) {
                has_leg = true;
                leg_val = detail::trim(kv.substr(leg_pfx.size()));
            } else if (detail::starts_with(kv, can_pfx.c_str())) {
                has_can = true;
                can_val = detail::trim(kv.substr(can_pfx.size()));
            }
        }
        if (!has_leg) continue;
        std::vector<std::string> next;
        next.reserve(norm_env.size() + 1);
        for (const auto& kv : norm_env) {
            if (detail::starts_with(kv, leg_pfx.c_str())) continue;
            next.push_back(kv);
        }
        if (has_can) {
            if (leg_val != can_val) {
                rep.errors.push_back(
                    std::string(al.legacy) + "=" + leg_val +
                    " conflicts with canonical " + al.canonical + "=" + can_val);
            } else {
                rep.warnings.push_back(
                    std::string(al.legacy) + " is a deprecated alias for " +
                    al.canonical + " (canonical value retained)");
            }
        } else {
            rep.warnings.push_back(
                std::string(al.legacy) + " is a deprecated alias for " +
                al.canonical + " (mapped to canonical spelling)");
            next.push_back(can_pfx + leg_val);
        }
        norm_env.swap(next);
    }
    const auto& reg = registry();
    rep.registered = static_cast<int>(reg.size());
    rep.entries.reserve(reg.size());

    for (const auto& spec : reg) {
        Entry e;
        e.spec = &spec;
        for (const auto& kv : norm_env) {
            if (!detail::starts_with(kv, spec.name)) continue;
            const size_t at = kv.find('=');
            if (at == std::string::npos) continue;
            if (at != std::strlen(spec.name)) continue;
            e.present = true;
            e.raw = detail::trim(kv.substr(at + 1));
            break;
        }

        if (e.present) {
            switch (spec.type) {
                case Type::Bool: {
                    bool b = false;
                    if (!parse_bool(e.raw, &b)) {
                        e.valid = false;
                        e.error = std::string(spec.name) + "=\"" + e.raw +
                                  "\" is not a boolean (use 0/1)";
                    }
                    e.active = e.valid && b;
                    break;
                }
                case Type::Int: {
                    long long v = 0;
                    if (!parse_int(e.raw, &v)) {
                        e.valid = false;
                        e.error = std::string(spec.name) + "=\"" + e.raw +
                                  "\" is not an integer";
                    } else if (spec.has_range &&
                               (static_cast<double>(v) < spec.min_value ||
                                static_cast<double>(v) > spec.max_value)) {
                        e.in_range = false;
                        char buf[192];
                        std::snprintf(buf, sizeof(buf),
                                      "%s=%lld outside [%.0f, %.0f] (the code clamps it)",
                                      spec.name, v, spec.min_value, spec.max_value);
                        e.warning = buf;
                    }
                    e.active = e.valid;
                    break;
                }
                case Type::Float: {
                    double v = 0.0;
                    if (!parse_float(e.raw, &v)) {
                        e.valid = false;
                        e.error = std::string(spec.name) + "=\"" + e.raw +
                                  "\" is not a number";
                    } else if (spec.has_range &&
                               (v < spec.min_value || v > spec.max_value)) {
                        e.in_range = false;
                        char buf[192];
                        std::snprintf(buf, sizeof(buf),
                                      "%s=%.6g outside [%.6g, %.6g] (the code clamps it)",
                                      spec.name, v, spec.min_value, spec.max_value);
                        e.warning = buf;
                    }
                    e.active = e.valid;
                    break;
                }
                case Type::String: {
                    if (!e.raw.empty() && spec.enum_values != nullptr &&
                        spec.enum_values[0] != '\0') {
                        bool found = false;
                        std::string list(spec.enum_values);
                        size_t pos = 0;
                        while (pos <= list.size()) {
                            const size_t bar = list.find('|', pos);
                            const std::string opt =
                                list.substr(pos, bar == std::string::npos ? std::string::npos
                                                                          : bar - pos);
                            if (opt == e.raw) {
                                found = true;
                                break;
                            }
                            if (bar == std::string::npos) break;
                            pos = bar + 1;
                        }
                        if (!found) {
                            e.in_range = false;
                            e.warning = std::string(spec.name) + "=\"" + e.raw +
                                        "\" is not one of: " + list;
                        }
                    }
                    e.active = e.valid && !e.raw.empty();
                    break;
                }
            }
            if (!e.valid) rep.errors.push_back(e.error);
            if (!e.valid || !e.in_range) {
                if (!e.warning.empty()) rep.warnings.push_back(e.warning);
            }
            if (e.active) rep.active.push_back(std::string(spec.name) + "=" + e.raw);
            if (e.active && spec.reserved) {
                rep.warnings.push_back(std::string(spec.name) +
                                       " is reserved (no code path reads it yet)");
            }
        } else {
            e.active = false;
        }
        rep.entries.push_back(std::move(e));
    }

    // Unknown NEFON_* names (almost always a typo) with a suggestion.
    for (const auto& kv : norm_env) {
        const size_t at = kv.find('=');
        if (at == std::string::npos) continue;
        const std::string name = kv.substr(0, at);
        if (!detail::starts_with(name, "NEFON_")) continue;
        if (find_spec(name) != nullptr) continue;
        // Skip compile-time macros that look like env vars.
        if (name == "NEFON_USE_HIP" || name == "NEFON_VERSION") continue;
        std::string msg = name;
        const auto cands = suggest(name);
        if (!cands.empty()) {
            msg += " (did you mean ";
            for (size_t i = 0; i < cands.size(); ++i) {
                if (i) msg += " or ";
                msg += cands[i];
            }
            msg += "?)";
        } else {
            msg += " is not a known NEFON_* flag";
        }
        rep.unknown.push_back(msg);
    }

    // Mutual-exclusion / redundancy checks.
    for (const auto& c : conflicts()) {
        const Entry* ea = rep.find(c.a);
        const Entry* eb = rep.find(c.b);
        if (ea == nullptr || eb == nullptr) continue;
        if (!ea->active || !eb->active) continue;
        std::string msg = c.message;
        if (std::strcmp(c.severity, "error") == 0) {
            rep.errors.push_back(msg);
        } else {
            rep.warnings.push_back(msg);
        }
    }

    return rep;
}

inline Report validate_env() { return validate(current_environment()); }

// ---- output -------------------------------------------------------------------------

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

inline std::string to_json(const Report& rep, bool include_registry = false) {
    std::string j = "{\n";
    j += "  \"registered\": " + std::to_string(rep.registered) + ",\n";
    j += "  \"errors_count\": " + std::to_string(rep.errors.size()) + ",\n";
    j += "  \"warnings_count\": " + std::to_string(rep.warnings.size()) + ",\n";
    j += "  \"unknown_count\": " + std::to_string(rep.unknown.size()) + ",\n";
    j += "  \"active_count\": " + std::to_string(rep.active.size()) + ",\n";

    auto emit_list = [&](const char* key, const std::vector<std::string>& list, bool last) {
        j += "  \"";
        j += key;
        j += "\": [";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) j += ", ";
            j += "\"" + json_escape(list[i]) + "\"";
        }
        j += std::string("]") + (last ? "\n" : ",\n");
    };
    emit_list("errors", rep.errors, false);
    emit_list("warnings", rep.warnings, false);
    emit_list("unknown", rep.unknown, false);

    j += "  \"settings\": {\n";
    bool first = true;
    for (const auto& e : rep.entries) {
        if (!e.present) continue;
        if (!first) j += ",\n";
        first = false;
        j += "    \"";
        j += e.spec->name;
        j += "\": {\"type\": \"";
        j += type_name(e.spec->type);
        j += "\", \"value\": \"" + json_escape(e.raw) + "\", \"active\": ";
        j += e.active ? "true" : "false";
        j += ", \"valid\": ";
        j += e.valid ? "true" : "false";
        j += ", \"default\": \"" + json_escape(e.spec->default_value) + "\"";
        if (e.spec->has_range) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), ", \"min\": %.6g, \"max\": %.6g",
                          e.spec->min_value, e.spec->max_value);
            j += buf;
        }
        if (e.spec->enum_values[0] != '\0') {
            j += ", \"enum\": \"" + json_escape(e.spec->enum_values) + "\"";
        }
        if (e.spec->reserved) j += ", \"reserved\": true";
        if (!e.valid) j += ", \"error\": \"" + json_escape(e.error) + "\"";
        if (!e.in_range) j += ", \"in_range\": false, \"warning\": \"" +
                              json_escape(e.warning) + "\"";
        j += "}";
    }
    if (!first) j += "\n";
    j += "  }";

    if (include_registry) {
        j += ",\n  \"registry\": [\n";
        for (size_t i = 0; i < registry().size(); ++i) {
            const auto& s = registry()[i];
            j += "    {\"name\": \"";
            j += s.name;
            j += "\", \"type\": \"";
            j += type_name(s.type);
            j += "\", \"default\": \"" + json_escape(s.default_value) + "\"}";
            j += (i + 1 == registry().size() ? "\n" : ",\n");
        }
        j += "  ]";
    }
    j += "\n}\n";
    return j;
}

// Compact JSON object for `GET /health`: counts, the active switches and any problem.
inline std::string health_json(const Report& rep) {
    std::string j = "{";
    char head[256];
    std::snprintf(head, sizeof(head),
                  "\"registered\": %d, \"active_count\": %zu, \"warnings_count\": %zu, "
                  "\"errors_count\": %zu, \"unknown_count\": %zu",
                  rep.registered, rep.active.size(), rep.warnings.size(), rep.errors.size(),
                  rep.unknown.size());
    j += head;

    j += ", \"active\": {";
    bool first = true;
    for (const auto& a : rep.active) {
        const size_t at = a.find('=');
        if (at == std::string::npos) continue;
        if (!first) j += ", ";
        first = false;
        j += "\"" + a.substr(0, at) + "\": \"" + json_escape(a.substr(at + 1)) + "\"";
    }
    j += "}";

    auto emit_list = [&](const char* key, const std::vector<std::string>& list) {
        j += ", \"";
        j += key;
        j += "\": [";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i) j += ", ";
            j += "\"" + json_escape(list[i]) + "\"";
        }
        j += "]";
    };
    emit_list("warnings", rep.warnings);
    emit_list("unknown", rep.unknown);
    j += "}";
    return j;
}

// Compact startup banner: one header line plus the active switches; problems always shown.
inline std::string banner(const Report& rep, size_t max_active_lines = 24) {
    std::string out;
    char head[192];
    std::snprintf(head, sizeof(head),
                  "[settings] %d MEGASLOT_*/NEFON_* flags registered, %zu active, %zu warning(s), "
                  "%zu error(s)",
                  rep.registered, rep.active.size(), rep.warnings.size(),
                  rep.errors.size());
    out += head;
    out += "\n";
    size_t shown = 0;
    for (const auto& a : rep.active) {
        if (shown >= max_active_lines) {
            out += "[settings]   ... " + std::to_string(rep.active.size() - shown) +
                   " more (--dump-settings)\n";
            break;
        }
        out += "[settings]   " + a + "\n";
        ++shown;
    }
    for (const auto& e : rep.errors) out += "[settings] error: " + e + "\n";
    for (const auto& w : rep.warnings) out += "[settings] warning: " + w + "\n";
    for (const auto& u : rep.unknown) out += "[settings] unknown: " + u + "\n";
    return out;
}

// Real Core-v6 CV6DUMP1 Gate-4 per-head alpha_h(8M) calibration preset (8 x 16 = 128 DSA heads).
// 39/128 sharp heads (> 1.0), 89/128 == 1.0, L4 all 1.0, max 2.0006 (L0 H2).
inline constexpr const char* kDsaPerHeadAlphaCoreV68mCsv =
    "1.0000,1.4651,2.0006,1.0000,1.0000,1.0000,1.0000,1.7286,1.0000,1.0000,1.6232,1.5246,1.0000,1.0000,1.9688,1.0000,"
    "1.0000,1.0000,1.4541,1.5175,1.0000,1.5396,1.6016,1.0000,1.5511,1.4691,1.8227,1.7450,1.0000,1.0000,1.0000,1.0000,"
    "1.0000,1.0000,1.0000,1.5359,1.5897,1.0000,1.0000,1.0000,1.5173,1.0000,1.4828,1.0000,1.4235,1.0000,1.4182,1.4413,"
    "1.3664,1.0000,1.3766,1.0000,1.4726,1.5170,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,"
    "1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,"
    "1.0000,1.4324,1.0000,1.4877,1.0000,1.0000,1.0000,1.4005,1.0000,1.4300,1.0000,1.0000,1.4400,1.0000,1.0000,1.5879,"
    "1.0000,1.4911,1.3950,1.0000,1.0000,1.0000,1.4133,1.4573,1.0000,1.4392,1.0000,1.3840,1.0000,1.0000,1.0000,1.5032,"
    "1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.0000,1.4892,1.0000,1.0000,1.0000,1.0000";

// Expands named NEFON_DSA_PER_HEAD_ALPHA presets (case-insensitive, trimmed).
// Empty/whitespace returns "", explicit CSV passes through unchanged, unknown preset
// names pass through unchanged so parse_dsa_per_head_alpha rejects them cleanly.
inline std::string expand_dsa_per_head_alpha_preset(const char* raw) {
    if (raw == nullptr) return {};
    const char* b = raw;
    while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    if (b == e) return {};
    std::string trimmed(b, static_cast<size_t>(e - b));
    std::string lower = trimmed;
    for (char& c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (lower == "core_v6_8m") {
        return std::string(kDsaPerHeadAlphaCoreV68mCsv);
    }
    return trimmed;
}

inline constexpr int kDsaDynamicKMinDefault = 256;
inline constexpr int kDsaDynamicKMinLo = 64;
inline constexpr int kDsaDynamicKMinHi = 2048;
inline constexpr int kDsaDynamicSinkTokens = 4;
inline constexpr int kDsaDynamicRecentWindow = 128;

// Wave-81 Astra §9.1: structured resolved-setting telemetry helper (no raw prompts/secrets).
struct ResolvedSetting {
    const char* name = "";
    std::string requested;
    const char* origin = "default";
    std::string resolved;
    bool eligible = true;
    bool selected = true;
    uint64_t calls = 0;
    const char* fallback_reason = "none";
};

inline std::string format_resolved_setting(const ResolvedSetting& s) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "%s requested=%s origin=%s resolved=%s eligible=%d selected=%d calls=%llu fallback=%s",
        s.name ? s.name : "",
        s.requested.c_str(),
        s.origin ? s.origin : "default",
        s.resolved.c_str(),
        s.eligible ? 1 : 0,
        s.selected ? 1 : 0,
        static_cast<unsigned long long>(s.calls),
        s.fallback_reason ? s.fallback_reason : "none");
    return std::string(buf);
}

inline std::string format_runtime_resolved_summary(
    int dig_window,
    int dig_sink,
    int hot_vram_tokens,
    bool hot_vram_active,
    int mtp_window_tokens,
    const char* non_batch_reason = "none")
{
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "dig_window=%d dig_sink=%d hot_vram_tokens=%d hot_vram_active=%d mtp_window=%d non_batch_reason=%s",
        dig_window,
        dig_sink,
        hot_vram_tokens,
        hot_vram_active ? 1 : 0,
        mtp_window_tokens,
        (non_batch_reason && non_batch_reason[0]) ? non_batch_reason : "none");
    return std::string(buf);
}

}  // namespace settings
}  // namespace hf
