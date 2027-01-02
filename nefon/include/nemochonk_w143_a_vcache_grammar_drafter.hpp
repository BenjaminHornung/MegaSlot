#pragma once

// Wave-143-A: Zero-GPU-Cost 7950X3D CCD0 V-Cache Async AST/JSON-Tool-Grammar +
//             BPE-Suffix Drafter with Certified K=0 MTP Bypass. Default OFF.
//
// WHY THIS IS TVD=0 BY CONSTRUCTION
//   The drafter never touches the target model, the sampler, or the verify math. It only
//   proposes token ids into the ordinary speculative draft slot that the engine already
//   verifies exactly (forward_batch_verify + apply_speculative_phase_barrier). A wrong
//   draft costs wasted verify rows and nothing else, so the sampled distribution is
//   bit-identical to a no-draft run. Acceptance is only ever granted by the target.
//
// THREE SOURCES (all host-resident, 0 B GPU VRAM, 0 kernel launches, 0 new GPU syncs)
//   1. GrammarAutomaton        - structural continuation of tool-call JSON / agent envelopes /
//                                markdown fences / C++/Python syntax, resolved to EXACT token ids
//                                through the bound vocabulary. No hardcoded token ids anywhere in
//                                this file: fragments are greedily BPE-matched against the vocab's
//                                own text, so any vocabulary works. Fail-closed (silent) until a
//                                vocabulary is bound.
//   2. SuffixNgramIndex        - 8-gram..2-gram longest-match-first index over a rolling
//                                <= 64K-token window per slot, partitioned per n-gram length so
//                                short contexts (where SpecSplice and SymbolTrie miss) keep their
//                                own capacity.
//   3. SharedSymbolTable       - token-space identifier/path/header continuations observed in ANY
//                                of the 4 slots, so one pi agent's repo symbols accelerate all 4.
//                                Cross-slot suggestions are capped per step (kMaxCrossSlotDraft) and
//                                still 100% target-verified, so there is zero quality leakage.
//
// ASYNC WORKER
//   One background thread pinned to the CCD0 cores (0-7, the only CCD with the 96 MB 3D
//   V-Cache on a 7950X3D), running DURING the GPU's 40-50 ms verify window. The decode thread
//   publishes committed tokens and reads drafts with O(1) atomics only - never a mutex, never a
//   syscall, never an allocation:
//       producer: ring[head & mask] = tok; head.store(h+1, release)      (no notify)
//       consumer: head.load(acquire) -> drain ring                       (bounded poll, 200 us)
//       drafts:   seqlock (seq odd = writer active) + epoch tag, so a stale snapshot belonging
//                 to a previous request can never be consumed.
//   Per-token publish deliberately does NOT touch the condition variable: the worker runs off
//   the critical path inside the verify window, so a bounded 200 us poll is strictly cheaper
//   than a CV notify on the decode thread. reset/seed (once per request) do notify.
//
// CERTIFIED K=0 MTP BYPASS
//   When EVERY active slot is fully covered by a high-confidence host draft AND its per-slot
//   online acceptance EMA is >= ema_floor AND the anti-starvation guard allows it, the GPU MTP
//   draft pass is skipped entirely (mtp_steps -> 0, -3.5 ms/step of GPU draft time) and the
//   exact host drafts are fed into the unchanged verify. Any rejection drops back to K>=2
//   immediately and resets the consecutive-skip counter; max_consec_k0 additionally hard-caps
//   consecutive K=0 steps per slot.
//
// Pure C++20 header, zero external dependencies (no CUDA/HIP/torch/engine/tokenizer headers),
// no <regex>, and it never declares anything in the top-level `nemochonk` namespace.
//
// All runtime flags default disabled -> bit-identical legacy behaviour.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <vector>

#include "nemochonk_w144_b_k0_domain_and_sorted_e12.hpp"
#if defined(__linux__)
#include <sched.h>
#endif

namespace hf::nemochonk::w143a {

// Wave-144-B (N91-Inv30B / N92-H9B): the domain enum, the fail-closed domain/runlen predicate, the
// acceptance-gated hybrid policy and the Elastic-12 canonical key live in the pure w144b header so
// they can be unit-tested without the drafter. Re-exported here for K0SlotInput / evaluate_k0.
using DraftDomain = ::hf::nemochonk::w144b::DraftDomain;

// ==========================================================================================
// Constants / arena budget
// ==========================================================================================

inline constexpr const char* kEnvEnable = "NEFON_B4_VCACHE_GRAMMAR_DRAFTER";
inline constexpr const char* kEnvK0Bypass = "NEFON_B4_VCACHE_K0_MTP_BYPASS";
inline constexpr const char* kEnvEmaFloor = "NEFON_B4_VCACHE_DRAFTER_EMA_FLOOR";
inline constexpr const char* kEnvMaxConsecK0 = "NEFON_B4_VCACHE_MAX_CONSEC_K0";

inline constexpr int kSlots = 4;          // B=4 studio hetero batch
inline constexpr int kMaxDraft = 4;       // Elastic-12 ceiling per slot: want_k <= 4
inline constexpr int kSpecMCeiling = 12;  // W142-A Elastic-12 hard occupancy cliff

inline constexpr uint32_t kRingToks = 1u << 16;  // 64K-token rolling window per slot
inline constexpr uint32_t kRingMask = kRingToks - 1u;

inline constexpr int kSuffixNMin = 2;
inline constexpr int kSuffixNMax = 8;

// Per-n-gram-length set counts (2-way set associative). Short contexts get the most capacity
// because they are exactly the ones SpecSplice/SymbolTrie miss.
inline constexpr int kSuffixSetCount[9] = {0, 0, 16384, 8192, 8192, 4096, 4096, 4096, 4096};
inline constexpr int kSuffixSetsTotal = 49152;  // sum of kSuffixSetCount[2..8]
inline constexpr int kWays = 2;
inline constexpr int kSuffixEntriesPerSlot = kSuffixSetsTotal * kWays;  // 98304

inline constexpr uint32_t kTextRingBytes = 1u << 13;  // 8 KiB decoded-text tail per slot

inline constexpr int kSharedSetCount = 16384;
inline constexpr int kSharedEntries = kSharedSetCount * kWays;  // 32768
inline constexpr int kMaxCrossSlotDraft = 2;                    // diversity guard
inline constexpr uint32_t kSharedPrevTag = 0xA5A5A5A5u;         // "follows token X" key space

inline constexpr int kRevEntries = 65536;    // vocab text -> id reverse index
inline constexpr int kRevMaxBytes = 16;      // longest single-token fragment we index
inline constexpr int kMaxFragments = 48;     // curated structural fragment table
inline constexpr int kMaxFragmentTokens = 4; // greedy BPE split budget per fragment

inline constexpr uint64_t kArenaBudgetBytes = 16ull * 1024ull * 1024ull;

inline constexpr uint64_t static_footprint_bytes() noexcept {
    const uint64_t suffix = static_cast<uint64_t>(kSlots) * kSuffixEntriesPerSlot * 16ull;
    const uint64_t ring = static_cast<uint64_t>(kSlots) * kRingToks * 4ull;
    const uint64_t text = static_cast<uint64_t>(kSlots) * kTextRingBytes;
    const uint64_t shared = static_cast<uint64_t>(kSharedEntries) * 16ull;
    const uint64_t rev = static_cast<uint64_t>(kRevEntries) * 24ull;
    return suffix + ring + text + shared + rev;
}

static_assert(static_footprint_bytes() <= kArenaBudgetBytes,
              "W143-A drafter arena exceeded the 16 MiB CCD0 V-Cache budget");

// CCD0 = physical cores 0..7 on a Ryzen 9 7950X3D (the CCD that owns the 96 MB stacked L3).
inline constexpr int kCcd0Cores = 8;
inline constexpr uint64_t kCcd0MaskBits = (1ull << kCcd0Cores) - 1ull;

// ==========================================================================================
// Small helpers
// ==========================================================================================

[[nodiscard]] inline bool parse_bool_env(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    char b[6] = {};
    int n = 0;
    for (const char* p = raw; *p != '\0' && n < 5; ++p) {
        b[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
    }
    auto is = [&](const char* lit) noexcept {
        int i = 0;
        for (; i < n && lit[i] != '\0'; ++i) {
            if (b[i] != lit[i]) return false;
        }
        return i == n && lit[i] == '\0';
    };
    return is("1") || is("on") || is("true") || is("yes");
}

[[nodiscard]] inline double parse_double_env(const char* raw, double fallback) noexcept {
    if (!raw || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || !std::isfinite(v)) return fallback;
    return v;
}

[[nodiscard]] inline int parse_int_env(const char* raw, int fallback) noexcept {
    if (!raw || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw) return fallback;
    return static_cast<int>(v);
}

// Deterministic 64->32 bit mixer (splitmix64 finaliser). No <random>, no seeds, no state.
[[nodiscard]] inline uint32_t mix32(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    const uint32_t h = static_cast<uint32_t>(x ^ (x >> 32));
    return h == 0u ? 1u : h;  // 0 is the empty-bucket tag
}

[[nodiscard]] inline uint32_t hash_ids(const int32_t* ids, int n) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(n);
    for (int i = 0; i < n; ++i) {
        h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(ids[i]))) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    return mix32(h);
}

[[nodiscard]] inline uint32_t hash_bytes(const uint8_t* p, int n) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < n; ++i) {
        h = (h ^ static_cast<uint64_t>(p[i])) * 0x100000001b3ull;
    }
    return mix32(h ^ static_cast<uint64_t>(n));
}

[[nodiscard]] inline bool is_ident_byte(unsigned char c) noexcept {
    return std::isalnum(c) != 0 || c == '_' || c == '$';
}

// Identifier / path / header characters: what a repo symbol looks like once tokenised.
[[nodiscard]] inline bool is_symbol_byte(unsigned char c) noexcept {
    return std::isalnum(c) != 0 || c == '_' || c == '/' || c == '.' || c == ':' || c == '-' ||
           c == '<' || c == '>' || c == '#' || c == '~';
}

// ==========================================================================================
// Telemetry
// ==========================================================================================

struct Telemetry {
    std::atomic<uint64_t> proposals{0};      // draft snapshots that carried tokens
    std::atomic<uint64_t> accepted{0};       // draft tokens the target accepted
    std::atomic<uint64_t> k0_skips{0};       // certified K=0 MTP bypass steps
    std::atomic<uint64_t> k0_rejections{0};  // K=0 steps that hit any rejection
    std::atomic<uint64_t> grammar_hits{0};   // steps whose primary source was the grammar
    std::atomic<uint64_t> suffix_hits{0};    // steps whose primary source was the suffix index
    std::atomic<uint64_t> cross_hits{0};     // steps whose primary source was the shared table
    std::atomic<uint64_t> published{0};      // tokens published by the decode thread
    std::atomic<uint64_t> dropped{0};        // tokens dropped on ring overrun (bounded memory)
    std::atomic<uint64_t> resets{0};
    std::atomic<uint32_t> async_ready{0};
    std::atomic<uint32_t> ccd0_pinned{0};
    std::atomic<uint32_t> grammar_available{0};
    std::atomic<uint32_t> enabled{0};
    std::atomic<uint32_t> k0_enabled{0};
    // ---- Wave-144-B ----
    std::atomic<uint64_t> k0_domain_rejected{0};  // K=0 refusals attributed to the N91 domain/runlen gate
    std::atomic<uint64_t> hybrid_vc_wins{0};       // slots handed to the V-Cache draft on EMA evidence
    std::atomic<uint64_t> hybrid_mtp_wins{0};      // slots kept on MTP although V-Cache was a candidate
    std::atomic<uint64_t> hybrid_probes{0};        // bounded V-Cache exploration fills (bootstrap)
    std::atomic<uint32_t> hybrid_enabled{0};
};

[[nodiscard]] inline Telemetry& telemetry() noexcept {
    static Telemetry t;
    return t;
}

// ==========================================================================================
// Fixed-layout index entries
// ==========================================================================================

struct RevEntry {
    uint8_t bytes[kRevMaxBytes] = {};
    uint8_t len = 0;
    uint8_t pad0 = 0;
    int16_t pad1 = 0;
    int32_t id = -1;
};
static_assert(sizeof(RevEntry) == 24, "RevEntry must stay 24 bytes");

// `tag` 0 means empty; `total` counts observations of this context so `count/total` is a real
// confidence, not a guess.
struct NgramEntry {
    uint32_t tag = 0;
    int32_t next = -1;
    uint16_t count = 0;
    uint16_t total = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(NgramEntry) == 16, "NgramEntry must stay 16 bytes");

enum class Source : uint8_t { None = 0, Grammar = 1, Suffix = 2, CrossSlot = 3 };

struct Draft {
    int32_t ids[kMaxDraft] = {};
    int k = 0;
    float confidence = 0.0f;
    Source source = Source::None;
    uint32_t epoch = 0;
    bool ready = false;
};

// ==========================================================================================
// Grammar automaton (source 1)
// ==========================================================================================

struct GrammarState {
    bool in_string = false;
    bool escaped = false;
    int brace_depth = 0;
    int bracket_depth = 0;
    bool last_colon = false;
    bool last_comma = false;
    bool last_open_brace = false;
    bool last_open_bracket = false;
    bool last_open_paren = false;
    bool last_line_start = true;
    bool last_was_ident = false;
    int indent = 0;
    bool in_fence = false;
};

// Scan a decoded text tail (oldest first) and derive the structural state at its end.
[[nodiscard]] inline GrammarState scan_grammar_state(const char* s, size_t n) noexcept {
    GrammarState st{};
    size_t i = 0;
    bool at_line_start = true;
    int line_indent = 0;
    while (i < n) {
        const char c = s[i];
        if (c == '\n') {
            at_line_start = true;
            line_indent = 0;
            st.last_colon = st.last_comma = false;
            st.last_open_brace = st.last_open_bracket = st.last_open_paren = false;
            st.last_was_ident = false;
            ++i;
            continue;
        }
        if (at_line_start && (c == ' ' || c == '\t')) {
            if (c == ' ') ++line_indent;
            ++i;
            continue;
        }
        if (at_line_start) {
            at_line_start = false;
            st.indent = line_indent;
        }
        if (c == ' ' || c == '\t' || c == '\r') {
            ++i;  // mid-line whitespace is not a structural event: `a, ` is still "after comma"
            continue;
        }
        if (!st.in_string && c == '`' && i + 2 < n && s[i + 1] == '`' && s[i + 2] == '`') {
            st.in_fence = !st.in_fence;
            st.last_colon = st.last_comma = false;
            st.last_open_brace = st.last_open_bracket = st.last_open_paren = false;
            st.last_was_ident = false;
            i += 3;
            continue;
        }
        if (st.in_string) {
            if (st.escaped) {
                st.escaped = false;
            } else if (c == '\\') {
                st.escaped = true;
            } else if (c == '"') {
                st.in_string = false;
            }
            st.last_colon = st.last_comma = false;
            st.last_open_brace = st.last_open_bracket = st.last_open_paren = false;
            st.last_was_ident = false;
            ++i;
            continue;
        }
        if (c == '"') {
            st.in_string = true;
            st.last_colon = st.last_comma = false;
            st.last_open_brace = st.last_open_bracket = st.last_open_paren = false;
            st.last_was_ident = false;
            ++i;
            continue;
        }
        st.last_open_brace = (c == '{');
        st.last_open_bracket = (c == '[');
        st.last_open_paren = (c == '(');
        st.last_colon = (c == ':');
        st.last_comma = (c == ',');
        st.last_was_ident = is_ident_byte(static_cast<unsigned char>(c));
        if (c == '{') ++st.brace_depth;
        if (c == '}' && st.brace_depth > 0) --st.brace_depth;
        if (c == '[') ++st.bracket_depth;
        if (c == ']' && st.bracket_depth > 0) --st.bracket_depth;
        ++i;
    }
    st.last_line_start = at_line_start;
    if (at_line_start) st.indent = line_indent;
    return st;
}

// ==========================================================================================
// Certified K=0 MTP bypass policy (pure, stateless, unit-testable)
// ==========================================================================================

struct K0Config {
    bool enabled = false;
    double ema_floor = 0.78;
    int max_consec_k0 = 4;    // anti-starvation hard cap
    int min_draft_k = 2;      // legacy struct default (a 1-token host draft is not worth a K=0 step)
    double min_confidence = 0.60;
    // Wave-144-B (N91-Inv30B): when set, decide_k0() applies the fail-closed domain/runlen
    // predicate and floors min_draft_k at w144b::kK0StrictMinDraftK (3). The PRODUCTION path
    // (config_from_env -> strict_gated_k0_config) always sets it; a bare `K0Config{}` keeps the
    // W143-A legacy behaviour so the existing W143-A unit tests are unaffected.
    bool domain_gate = false;
};

// The strict, production K=0 configuration: domain gate ON and min_draft_k >= 3 (N91: coding/JSON
// need host_k >= 3, Lean >= 4; prose/unknown/short-run never certify).
[[nodiscard]] inline K0Config strict_gated_k0_config(K0Config k) noexcept {
    k.domain_gate = true;
    k.min_draft_k = std::max(k.min_draft_k, w144b::kK0StrictMinDraftK);
    return k;
}
struct K0SlotInput {
    int want_k = 0;              // Elastic-12 slot target (0 = slot not drafting)
    int host_k = 0;              // host draft length actually available
    double acc_ema = 0.75;       // per-slot online acceptance EMA
    int consec_k0 = 0;           // consecutive K=0 steps already taken by this slot
    bool last_rejected = false;  // previous step had any rejection (immediate backoff)
    float confidence = 0.0f;
    // Wave-144-B (N91-Inv30B). `domain` comes from request metadata ONLY (active LoRA cassette /
    // JSON-tool schema); `runlen` is the current-turn committed token count. Defaults are the
    // fail-closed pair (Unknown, 0): a caller that supplies no metadata never certifies K=0
    // under the domain gate.
    DraftDomain domain = DraftDomain::Unknown;
    int runlen = 0;
};
struct K0Decision {
    bool skip = false;
    int k[kSlots] = {};
    int total_rows = 0;
    const char* reason = "off";
};

[[nodiscard]] inline double clamp_ema_floor(double v) noexcept {
    if (!(v >= 0.0) || v > 1.0) return 0.78;  // catches NaN
    return v;
}

[[nodiscard]] inline int clamp_max_consec_k0(int v) noexcept { return std::clamp(v, 1, 64); }

// Fail-closed in every direction: any missing signal, any doubt, any budget shortfall -> no skip.
// Budget arithmetic mirrors the SpecSplice select(skip=true) reserve rule so that the Elastic-12
// invariant rows == B + sum(k) <= 12 and k <= 4 survives unchanged.
[[nodiscard]] inline K0Decision decide_k0(const K0Config& cfg, const K0SlotInput* in, int B,
                                          int budget) noexcept {
    K0Decision out{};
    if (!cfg.enabled) return out;
    if (!in || B < 1 || B > kSlots) {
        out.reason = "shape";
        return out;
    }
    if (!(cfg.ema_floor >= 0.0) || cfg.ema_floor > 1.0) {
        out.reason = "ema_floor_invalid";
        return out;
    }
    const int max_consec = clamp_max_consec_k0(cfg.max_consec_k0);
    // Wave-144-B: the strict gated path floors min_draft_k at 3 (N91); the legacy struct default
    // (min_draft_k = 2, domain_gate = false) is bit-identical to W143-A.
    const int min_k = std::clamp(
        cfg.domain_gate ? std::max(cfg.min_draft_k, w144b::kK0StrictMinDraftK) : cfg.min_draft_k, 1,
        kMaxDraft);
    int budget_left = budget - 2 * B;
    if (budget_left < 0) {
        out.reason = "budget_reserve";
        return out;
    }
    int total = B;
    for (int b = 0; b < B; ++b) {
        const K0SlotInput& s = in[b];
        if (s.want_k < 1 || s.want_k > kMaxDraft) {
            out.reason = "not_drafting";
            return out;
        }
        if (s.last_rejected) {
            out.reason = "rejection_backoff";
            return out;
        }
        if (s.consec_k0 >= max_consec) {
            out.reason = "anti_starvation";
            return out;
        }
        if (!(s.acc_ema >= cfg.ema_floor)) {
            out.reason = "ema_floor";
            return out;
        }
        if (!(static_cast<double>(s.confidence) >= cfg.min_confidence)) {
            out.reason = "confidence_floor";
            return out;
        }
        // Wave-144-B (N91-Inv30B): fail-closed domain / run-length gate, then domain-specific depth.
        // Prose and Unknown metadata never certify K=0, whatever EMA / confidence / coverage say.
        if (cfg.domain_gate) {
            const w144b::DomainGateResult g = w144b::k0_domain_gate(s.domain, s.runlen, s.host_k);
            if (!g.allowed) {
                out.reason = g.reason;
                return out;
            }
        }
        const int need = std::min(s.want_k, min_k);
        if (s.host_k < need || s.host_k < s.want_k) {
            out.reason = "not_covered";
            return out;
        }
        const int old = 2;  // parity with select(skip=true) slot reservation
        const int k = std::min(s.host_k, old + std::max(0, budget_left));
        if (k < s.want_k || k < min_k) {
            out.reason = "budget_k";
            return out;
        }
        budget_left += old - k;
        out.k[b] = k;
        total += k;
    }
    if (total > kSpecMCeiling) {
        out.reason = "elastic12_ceiling";
        return out;
    }
    out.skip = true;
    out.total_rows = total;
    out.reason = "certified";
    return out;
}

// ==========================================================================================
// Curated structural fragment table (text only - never a token id)
// ==========================================================================================

namespace detail {

enum FragIdx : int {
    FQuote = 0,       // "
    FQuoteColon,      // ":
    FQuoteColonSp,    // ": 
    FQuoteComma,      // ",
    FQuoteColonObj,   // ": {
    FQuoteColonArr,   // ": [
    FObjOpenQuoted,   // {"
    FName,            // "name"
    FArguments,       // "arguments"
    FParameters,      // "parameters"
    FObjOpen,         // {
    FObjClose,        // }
    FArrOpen,         // [
    FArrClose,        // ]
    FComma,           // ,
    FColon,           // :
    FCommaNl,         // ,\n
    FCommaNlIndent,   // ,\n[2]
    FNull,            // null
    FTrue,            // true
    FFalse,           // false
    FZero,            // 0
    FOne,             // 1
    FNl,              // \n
    FNl2,             // \n[2]
    FNl4,             // \n[4]
    FNl6,             // \n[6]
    FNl8,             // \n[8]
    FSp2,             // [2]
    FSp4,             // [4]
    FFence,           // ```
    FFenceNl,         // \n```\n
    FFenceNlOpen,     // \n```
    FParen,           // (
    FParenClose,      // )
    FParenSemi,       // );
    FParenSemiNl,     // );\n
    FObjOpenNl,       // [1]{\n
    FObjCloseNl,      // }\n
    FColonNl,         // :\n
    FReturn,          // [4]return[1]
    FAssigned,        // [1]=[1]
    FArrow,           // [1]->[1]
    FSp1,             // [1]
    FragCount
};

inline constexpr const char* kFragText[FragCount] = {
    "\"",       "\":",     "\": ",       "\",",     "\": {",     "\": [",
    "{\"",      "\"name\"", "\"arguments\"", "\"parameters\"", "{\n", "}", "[", "]",
    ",",        ":",       ",\n",        ",\n  ",   "null",      "true", "false",
    "0",        "1",
    "\n",       "\n  ",    "\n    ",     "\n      ", "\n        ", "  ", "    ",
    "```",      "\n```\n", "\n```",
    "(",        ")",       ");",         ");\n",    " {\n",      "}\n",
    ":\n",      "    return ", " = ",    " -> ",
    " ",
};

static_assert(static_cast<int>(sizeof(kFragText) / sizeof(kFragText[0])) == FragCount,
              "W143-A fragment table / enum drift");

}  // namespace detail

// ==========================================================================================
// Slot channel: the only object shared between the decode thread and the worker
// ==========================================================================================

// Producer = decode thread (pub_head / pub_breaks / epoch only).
// Consumer = the single background worker (everything else).
// Draft payload fields are relaxed atomics; the `seq` seqlock is what gives the reader a
// consistent tuple, so there is no data race even under ThreadSanitizer.
struct alignas(64) SlotChannel {
    // ---- decode thread -> worker (O(1), lock free) ----
    std::atomic<uint32_t> pub_head{0};
    std::atomic<uint32_t> pub_breaks{0};
    std::atomic<uint32_t> epoch{0};
    std::vector<int32_t> ring;  // kRingToks: written by the producer, read by the worker

    // ---- worker-only state ----
    uint32_t cons = 0;
    uint32_t cons_breaks = 0;
    uint32_t seen_epoch = 0;
    std::vector<NgramEntry> ngram;  // kSuffixEntriesPerSlot
    std::vector<char> text;         // kTextRingBytes
    uint32_t text_pos = 0;
    uint32_t tail_len = 0;      // committed tokens seen since the last reset
    int32_t ctx[kSuffixNMax] = {};  // newest kSuffixNMax committed tokens (worker context)
    int ctx_len = 0;
    int32_t sym_run[kSuffixNMax] = {};
    int sym_run_len = 0;
    int32_t prev_tok = -1;  // token before the current one (any kind), for run-start keying

    // ---- worker -> decode thread (seqlock + epoch tag) ----
    std::atomic<uint32_t> seq{0};
    std::atomic<int32_t> a_k{0};
    std::atomic<float> a_conf{0.0f};
    std::atomic<uint8_t> a_source{0};
    std::atomic<uint32_t> a_epoch{0};
    std::atomic<int32_t> a_ids[kMaxDraft] = {};

    // ---- decode-thread-only per-slot self-protection (no sharing) ----
    double ema = 0.75;
    int consec_k0 = 0;
    bool last_rejected = false;
    // ---- Wave-144-B (decode-thread-only) ----
    uint32_t run_tokens = 0;                  // committed tokens since the last reset (N91 runlen)
    w144b::HybridAccountant hybrid{};         // N92-H9B: the ONE VC/MTP acceptance accountant
};

// ==========================================================================================
// The drafter
// ==========================================================================================

class VCacheGrammarDrafter {
public:
    struct Config {
        bool enabled = false;
        bool k0_enabled = false;
        int worker_sleep_us = 200;  // idle poll interval (bounded latency, off critical path)
        bool share_symbols = true;
        int suffix_min_count = 2;   // shallow contexts need recurrence (mirrors W135-D)
        // A context's entry is created exactly one step AFTER it is first needed, so a context can
        // only match by repeating. A single observation of a LONG context is therefore strong
        // evidence, while a single observation of a bigram is noise: that is the whole tradeoff.
        int suffix_long_ctx = 6;
        double suffix_min_conf = 0.34;
        int grammar_max_tokens = 2;
        // Structural prior. Raised only if a caller wants structure to outrank measured chains.
        float grammar_confidence = 0.55f;
        int ccd0_first_core = 0;
        int ccd0_cores = kCcd0Cores;
        // Tests and offline replays drive process_slot() on the calling thread instead of
        // spawning the CCD0 worker, so a measurement is bit-reproducible.
        bool spawn_worker = true;
        K0Config k0{};
        // Wave-144-B (N92-H9B, NEFON_B4_VCACHE_ACCEPT_GATED_HYBRID): per-slot V-Cache-vs-MTP
        // choice by online acceptance EMA. Independent of k0_enabled: it fills the EXACT MTP shape.
        bool hybrid_enabled = false;
        w144b::HybridConfig hybrid{};
    };

    VCacheGrammarDrafter() = default;
    explicit VCacheGrammarDrafter(const Config& cfg) { start(cfg); }
    ~VCacheGrammarDrafter() { stop(); }

    VCacheGrammarDrafter(const VCacheGrammarDrafter&) = delete;
    VCacheGrammarDrafter& operator=(const VCacheGrammarDrafter&) = delete;

    [[nodiscard]] static Config config_from_env() {
        Config c;
        c.enabled = parse_bool_env(std::getenv(kEnvEnable));
        c.k0_enabled = parse_bool_env(std::getenv(kEnvK0Bypass));
        K0Config k{};
        k.enabled = c.k0_enabled;
        k.ema_floor = clamp_ema_floor(parse_double_env(std::getenv(kEnvEmaFloor), 0.78));
        k.max_consec_k0 = clamp_max_consec_k0(parse_int_env(std::getenv(kEnvMaxConsecK0), 4));
        // Wave-144-B: the production K=0 path is STRICT (N91 domain/runlen gate + min_draft_k >= 3).
        c.k0 = strict_gated_k0_config(k);
        c.hybrid_enabled = parse_bool_env(std::getenv(w144b::kEnvAcceptGatedHybrid));
        c.hybrid.enabled = c.enabled && c.hybrid_enabled;
        return c;
    }

    // ------------------------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------------------------
    void start(const Config& cfg) {
        stop();
        cfg_ = cfg;
        k0_ = cfg.k0;
        k0_.enabled = cfg.enabled && cfg.k0_enabled;
        allocate();
        auto& t = telemetry();
        t.enabled.store(cfg_.enabled ? 1u : 0u, std::memory_order_relaxed);
        t.k0_enabled.store(k0_enabled() ? 1u : 0u, std::memory_order_relaxed);
        t.hybrid_enabled.store(cfg_.enabled && cfg_.hybrid_enabled ? 1u : 0u, std::memory_order_relaxed);
        if (!cfg_.enabled || !cfg_.spawn_worker) return;
        stop_.store(false, std::memory_order_relaxed);
        work_seq_.store(0, std::memory_order_relaxed);
        worker_ = std::thread([this] { worker_loop(); });
    }

    void stop() noexcept {
        if (!worker_.joinable()) return;
        stop_.store(true, std::memory_order_release);
        work_seq_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
        worker_.join();
    }

    [[nodiscard]] bool enabled() const noexcept { return cfg_.enabled; }
    [[nodiscard]] bool k0_enabled() const noexcept { return cfg_.enabled && cfg_.k0_enabled; }
    // Wave-144-B (N92-H9B): acceptance-gated hybrid fill is armed.
    [[nodiscard]] bool hybrid_enabled() const noexcept { return cfg_.enabled && cfg_.hybrid_enabled; }
    [[nodiscard]] const w144b::HybridConfig& hybrid_config() const noexcept { return cfg_.hybrid; }
    [[nodiscard]] bool running() const noexcept { return worker_.joinable(); }
    [[nodiscard]] bool ccd0_pinned() const noexcept {
        return telemetry().ccd0_pinned.load(std::memory_order_relaxed) != 0u;
    }
    [[nodiscard]] bool grammar_available() const noexcept { return vocab_bound_; }
    [[nodiscard]] int vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] const Config& config() const noexcept { return cfg_; }
    [[nodiscard]] uint64_t footprint_bytes() const noexcept { return static_footprint_bytes(); }

    // ------------------------------------------------------------------------------------
    // Wave-144-B (#53): reverse-index load / probe-depth audit. The RevEntry index is open-addressed
    // with an 8-probe linear loop, so the 2-way suffix table's layout says nothing about it. This
    // walks the LIVE table and reports the probe depth (home slot -> actual slot) of every occupied
    // entry, so high load factors are measured instead of inferred. Read-only; do not race
    // bind_vocab(). `dropped` counts vocabulary pieces that found no free slot within 8 probes.
    // ------------------------------------------------------------------------------------
    struct RevIndexStats {
        int capacity = 0;
        int used = 0;
        int dropped = 0;
        int max_probe = 0;   // 0 = home slot; <= 7 by construction of the 8-probe insert
        int p99_probe = 0;
        int p999_probe = 0;
        double load_factor = 0.0;
    };

    [[nodiscard]] RevIndexStats rev_index_stats() const noexcept {
        RevIndexStats s{};
        s.capacity = kRevEntries;
        if (rev_.size() != static_cast<size_t>(kRevEntries)) return s;
        int hist[16] = {};
        for (int i = 0; i < kRevEntries; ++i) {
            const RevEntry& e = rev_[static_cast<size_t>(i)];
            if (e.id < 0 || e.len == 0) continue;
            ++s.used;
            const uint32_t h = mix32(hash_bytes(e.bytes, e.len)) & (kRevEntries - 1);
            int depth = static_cast<int>((static_cast<uint32_t>(i) - h) & (kRevEntries - 1));
            if (depth > 15) depth = 15;
            ++hist[depth];
            s.max_probe = std::max(s.max_probe, depth);
        }
        s.dropped = rev_dropped_;
        s.load_factor = static_cast<double>(s.used) / static_cast<double>(kRevEntries);
        int seen = 0;
        bool has99 = false;
        bool has999 = false;
        for (int d = 0; d < 16; ++d) {
            seen += hist[d];
            if (!has99 && seen * 100 >= s.used * 99) { s.p99_probe = d; has99 = true; }
            if (!has999 && seen * 1000 >= s.used * 999) { s.p999_probe = d; has999 = true; }
        }
        return s;
    }

    // Synchronous ingest + draft for one slot. Only call this when no worker is running
    // (spawn_worker=false) or from inside the worker; otherwise it races with the worker.
    bool drain_now(int slot) noexcept {
        if (slot < 0 || slot >= kSlots) return false;
        return process_slot(slot);
    }
    [[nodiscard]] int slot_tokens(int slot) const noexcept {
        if (slot < 0 || slot >= kSlots) return 0;
        return static_cast<int>(ch_[static_cast<size_t>(slot)].tail_len);
    }

    // ------------------------------------------------------------------------------------
    // Vocabulary binding (grammar source). `token_bytes` must outlive the drafter.
    // One pass, 1.5 MiB fixed reverse index, no copies of the vocabulary itself.
    // ------------------------------------------------------------------------------------
    void bind_vocab(const std::vector<std::string>* token_bytes) {
        if (!token_bytes || token_bytes->empty()) return;
        vocab_ = token_bytes;
        rev_.assign(static_cast<size_t>(kRevEntries), RevEntry{});
        rev_dropped_ = 0;
        int used = 0;
        int V = 0;
        for (size_t id = 0; id < token_bytes->size(); ++id) {
            const std::string& s = (*token_bytes)[id];
            if (s.empty() || s.size() > static_cast<size_t>(kRevMaxBytes)) continue;
            bool ascii = true;
            for (char ch : s) {
                const unsigned char u = static_cast<unsigned char>(ch);
                if (u > 127 || u < 9) {
                    ascii = false;
                    break;
                }
            }
            if (!ascii) continue;
            V = std::max(V, static_cast<int>(id) + 1);
            if (used >= kRevEntries) continue;  // deterministic first-wins fill
            RevEntry e;
            e.len = static_cast<uint8_t>(s.size());
            std::memcpy(e.bytes, s.data(), s.size());
            e.id = static_cast<int32_t>(id);
            const uint32_t h = mix32(hash_bytes(e.bytes, e.len)) & (kRevEntries - 1);
            bool placed = false;  // W144-B (#53): exact count of 8-probe insert failures
            for (int probe = 0; probe < 8; ++probe) {
                RevEntry& cur = rev_[(h + static_cast<uint32_t>(probe)) & (kRevEntries - 1)];
                if (cur.id < 0) {
                    cur = e;
                    ++used;
                    placed = true;
                    break;
                }
                if (cur.len == e.len && std::memcmp(cur.bytes, e.bytes, e.len) == 0) {
                    placed = true;  // duplicate piece: already indexed under an earlier id
                    break;
                }
            }
            if (!placed) ++rev_dropped_;
        }
        vocab_size_ = V;
        vocab_bound_ = used > 0;
        rebuild_fragments();
        telemetry().grammar_available.store(vocab_bound_ ? 1u : 0u, std::memory_order_relaxed);
    }

    // ------------------------------------------------------------------------------------
    // Decode-thread API: O(1), atomics only, never blocks, never allocates
    // ------------------------------------------------------------------------------------
    void publish_token(int slot, int64_t tok) noexcept {
        if (slot < 0 || slot >= kSlots) return;
        if (tok < 0 || tok > 0x7fffffff) return;
        SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        if (ch.run_tokens != 0xffffffffu) ++ch.run_tokens;  // W144-B: N91 runlen (decode thread only)
        const uint32_t h = ch.pub_head.load(std::memory_order_relaxed);
        ch.ring[h & kRingMask] = static_cast<int32_t>(tok);
        ch.pub_head.store(h + 1u, std::memory_order_release);
        telemetry().published.fetch_add(1, std::memory_order_relaxed);
        // No CV notify here on purpose: the worker polls off the critical path.
    }

    // Seed a prompt tail (once per request). Overflow keeps the newest kRingToks tokens and
    // forces a chain break so the drafter never chains across a dropped prefix.
    void seed_prompt(int slot, const int64_t* toks, size_t n) noexcept {
        if (slot < 0 || slot >= kSlots || !toks || n == 0) return;
        SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        const size_t keep = std::min<size_t>(n, kRingToks);
        if (keep < n) ch.pub_breaks.fetch_add(1, std::memory_order_relaxed);
        uint32_t h = ch.pub_head.load(std::memory_order_relaxed);
        for (size_t i = n - keep; i < n; ++i) {
            const int64_t t = toks[i];
            ch.ring[h & kRingMask] = (t < 0 || t > 0x7fffffff) ? -1 : static_cast<int32_t>(t);
            ++h;
        }
        ch.pub_head.store(h, std::memory_order_release);
        telemetry().published.fetch_add(static_cast<uint64_t>(keep), std::memory_order_relaxed);
        wake();
    }

    void reset_slot(int slot) noexcept {
        if (slot < 0 || slot >= kSlots) return;
        SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        ch.consec_k0 = 0;
        ch.last_rejected = false;
        // Wave-144-B: new request -> runlen and the hybrid cadence counters restart; the VC/MTP
        // acceptance EMAs persist (per-slot drafter statistics, exactly like `ema`).
        ch.run_tokens = 0;
        ch.hybrid.reset_cadence();
        ch.epoch.fetch_add(1, std::memory_order_release);
        telemetry().resets.fetch_add(1, std::memory_order_relaxed);
        wake();
    }

    // Read the worker's precomputed draft. Non-blocking; `ready == false` means "fall back".
    [[nodiscard]] Draft read_draft(int slot) const noexcept {
        Draft d{};
        if (slot < 0 || slot >= kSlots) return d;
        const SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        const uint32_t want_epoch = ch.epoch.load(std::memory_order_acquire);
        for (int attempt = 0; attempt < 8; ++attempt) {
            const uint32_t s1 = ch.seq.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0u) continue;
            const int k = ch.a_k.load(std::memory_order_relaxed);
            const float conf = ch.a_conf.load(std::memory_order_relaxed);
            const uint8_t src = ch.a_source.load(std::memory_order_relaxed);
            const uint32_t ep = ch.a_epoch.load(std::memory_order_relaxed);
            int32_t ids[kMaxDraft];
            for (int i = 0; i < kMaxDraft; ++i) ids[i] = ch.a_ids[i].load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (ch.seq.load(std::memory_order_relaxed) != s1) continue;
            if (ep != want_epoch) return d;  // stale snapshot for a previous request
            d.k = std::clamp(k, 0, kMaxDraft);
            for (int i = 0; i < d.k; ++i) d.ids[i] = ids[i];
            d.confidence = conf;
            d.source = static_cast<Source>(src);
            d.epoch = ep;
            d.ready = true;
            return d;
        }
        return d;
    }

    // ------------------------------------------------------------------------------------
    // Per-slot online self-protection (decode thread only)
    // ------------------------------------------------------------------------------------
    void note_verify(int slot, int drafted, int accepted, bool k0_step) noexcept {
        if (slot < 0 || slot >= kSlots) return;
        SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        if (drafted > 0) {
            const double sample = static_cast<double>(std::clamp(accepted, 0, drafted)) /
                                  static_cast<double>(drafted);
            constexpr double kAlpha = 0.15;
            ch.ema = kAlpha * sample + (1.0 - kAlpha) * ch.ema;
            telemetry().accepted.fetch_add(
                static_cast<uint64_t>(std::clamp(accepted, 0, drafted)), std::memory_order_relaxed);
            if (sample >= 0.999) {
                ch.last_rejected = false;
            } else {
                ch.last_rejected = true;
            }
        }
        // The consecutive-skip counter is incremented once, by evaluate_k0(), at the moment the
        // bypass is actually taken - never here, or one step would count twice and the guard
        // would latch. This accountant only ever DEFENDS: any rejection drops the slot back to
        // K>=2 immediately, and any normal (K>=2) step clears the streak, so the contract is
        // "at most max_consec K=0 steps out of every max_consec+1".
        if (k0_step) {
            const bool clean = drafted > 0 && accepted >= drafted;
            if (!clean) {
                ch.consec_k0 = 0;
                ch.last_rejected = true;
                telemetry().k0_rejections.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            ch.consec_k0 = 0;
        }
    }

    [[nodiscard]] double acc_ema(int slot) const noexcept {
        return (slot >= 0 && slot < kSlots) ? ch_[static_cast<size_t>(slot)].ema : 0.0;
    }
    [[nodiscard]] int consec_k0(int slot) const noexcept {
        return (slot >= 0 && slot < kSlots) ? ch_[static_cast<size_t>(slot)].consec_k0 : 0;
    }
    void set_k0_config(const K0Config& k) noexcept { k0_ = k; }
    [[nodiscard]] const K0Config& k0_config() const noexcept { return k0_; }

    // Build the K=0 decision from the live per-slot drafts. Decode-thread only.
    //
    // Wave-144-B (N91-Inv30B): `slot_of_row` maps batch row b -> drafter slot (the server's dec[]);
    // nullptr keeps the legacy identity mapping so the W143-A unit tests are unaffected.
    // `domains[b]` is the request-derived domain of row b; nullptr yields Unknown, which the
    // strict domain gate refuses (fail closed): forgetting metadata can never certify K=0.
    [[nodiscard]] K0Decision evaluate_k0(int B, const int* want_k, const Draft* drafts, int budget,
                                         const int* slot_of_row = nullptr,
                                         const DraftDomain* domains = nullptr) noexcept {
        K0Decision out{};
        if (!k0_enabled() || !drafts || !want_k || B < 1 || B > kSlots) return out;
        K0SlotInput in[kSlots];
        int slot[kSlots] = {};
        for (int b = 0; b < B; ++b) {
            slot[b] = slot_of_row ? std::clamp(slot_of_row[b], 0, kSlots - 1) : b;
            const SlotChannel& ch = ch_[static_cast<size_t>(slot[b])];
            in[b].want_k = want_k[b];
            in[b].host_k = drafts[b].ready ? drafts[b].k : 0;
            in[b].acc_ema = ch.ema;
            in[b].consec_k0 = ch.consec_k0;
            in[b].last_rejected = ch.last_rejected;
            in[b].confidence = drafts[b].ready ? drafts[b].confidence : 0.0f;
            in[b].domain = domains ? domains[b] : DraftDomain::Unknown;
            in[b].runlen = static_cast<int>(std::min<uint32_t>(ch.run_tokens, 0x7fffffffu));
        }
        out = decide_k0(k0_, in, B, budget);
        if (out.skip) {
            telemetry().k0_skips.fetch_add(1, std::memory_order_relaxed);
            for (int b = 0; b < B; ++b) {
                SlotChannel& ch = ch_[static_cast<size_t>(slot[b])];
                if (ch.consec_k0 < 1 << 20) ch.consec_k0 += 1;
            }
        } else if (w144b::is_domain_reject_reason(out.reason)) {
            telemetry().k0_domain_rejected.fetch_add(1, std::memory_order_relaxed);
        }
        return out;
    }

    // ------------------------------------------------------------------------------------
    // Wave-144-B (N92-H9B + N94-H24B): acceptance-gated hybrid fill. Decode-thread only.
    // ------------------------------------------------------------------------------------
    struct HybridPlan {
        bool use_vc[kSlots] = {};
        int k[kSlots] = {};
        int32_t ids[kSlots][kMaxDraft] = {};
        int vc_wins = 0;   // slots handed to V-Cache on EMA evidence
        int probes = 0;    // bounded bootstrap exploration fills
    };

    struct HybridSlotState {
        double p_vc = 0.0;
        double p_mtp = 0.0;
        int n_vc = 0;
        int n_mtp = 0;
        int consec_vc = 0;
        int since_vc = 0;
        int runlen = 0;
    };

    [[nodiscard]] HybridSlotState hybrid_state(int slot) const noexcept {
        HybridSlotState s{};
        if (slot < 0 || slot >= kSlots) return s;
        const SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        s.p_vc = ch.hybrid.p_vc;
        s.p_mtp = ch.hybrid.p_mtp;
        s.n_vc = ch.hybrid.n_vc;
        s.n_mtp = ch.hybrid.n_mtp;
        s.consec_vc = ch.hybrid.consec_vc;
        s.since_vc = ch.hybrid.since_vc;
        s.runlen = static_cast<int>(std::min<uint32_t>(ch.run_tokens, 0x7fffffffu));
        return s;
    }

    // Per-slot V-Cache-vs-MTP choice for the EXACT MTP shape `mtp_k[b]`. A V-Cache-winning slot
    // only has its token ids replaced (never draft_k), so M <= 12 and the graph key stay untouched.
    [[nodiscard]] HybridPlan evaluate_hybrid_fill(int B, const int* mtp_k,
                                                  const int* slot_of_row = nullptr,
                                                  const DraftDomain* domains = nullptr) noexcept {
        HybridPlan out{};
        if (!hybrid_enabled() || !mtp_k || B < 1 || B > kSlots) return out;
        w144b::HybridConfig hc = cfg_.hybrid;
        hc.enabled = true;
        for (int b = 0; b < B; ++b) {
            const int sl = slot_of_row ? std::clamp(slot_of_row[b], 0, kSlots - 1) : b;
            const SlotChannel& ch = ch_[static_cast<size_t>(sl)];
            const Draft d = read_draft(sl);
            const w144b::HybridSlotInput in = ch.hybrid.input(d.ready ? d.k : 0, mtp_k[b]);
            const DraftDomain dom = domains ? domains[b] : DraftDomain::Unknown;
            const w144b::HybridDecision dec = w144b::decide_hybrid_fill(hc, in, dom);
            if (!dec.use_vc) {
                if (std::strcmp(dec.reason, "mtp_wins") == 0) {
                    telemetry().hybrid_mtp_wins.fetch_add(1, std::memory_order_relaxed);
                }
                continue;
            }
            out.use_vc[b] = true;
            out.k[b] = std::min(dec.k, kMaxDraft);
            for (int j = 0; j < out.k[b]; ++j) out.ids[b][j] = d.ids[j];
            if (std::strcmp(dec.reason, "vc_probe") == 0) {
                ++out.probes;
                telemetry().hybrid_probes.fetch_add(1, std::memory_order_relaxed);
            } else {
                ++out.vc_wins;
                telemetry().hybrid_vc_wins.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return out;
    }

    // Post-verify accountant for the two hybrid EMAs. Call once per step and slot with the source
    // that ACTUALLY filled the slot: V-Cache (hybrid fill or a certified K=0 step) or MTP.
    void note_hybrid_verify(int slot, int drafted, int accepted, bool used_vc) noexcept {
        if (slot < 0 || slot >= kSlots) return;
        SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        ch.hybrid.note(used_vc, drafted, accepted);
    }

private:
    // ---- reverse index helpers ----
    [[nodiscard]] int32_t lookup_token_text(const char* p, int n) const noexcept {
        if (!vocab_bound_ || n <= 0 || n > kRevMaxBytes) return -1;
        uint8_t key[kRevMaxBytes] = {};
        std::memcpy(key, p, static_cast<size_t>(n));
        const uint32_t h = mix32(hash_bytes(key, n)) & (static_cast<uint32_t>(kRevEntries) - 1u);
        for (int probe = 0; probe < 8; ++probe) {
            const RevEntry& cur = rev_[static_cast<size_t>(
                (h + static_cast<uint32_t>(probe)) & (static_cast<uint32_t>(kRevEntries) - 1u))];
            if (cur.id < 0) return -1;
            if (cur.len == n && std::memcmp(cur.bytes, key, static_cast<size_t>(n)) == 0) {
                return cur.id;
            }
        }
        return -1;
    }

    // Greedy longest-match BPE split of a structural fragment using the bound vocabulary.
    // A partial split is accepted: it is still an exact deterministic continuation.
    [[nodiscard]] int encode_fragment(const char* t, int n, int32_t* out) const noexcept {
        int produced = 0;
        int i = 0;
        while (i < n && produced < kMaxFragmentTokens) {
            int take = 0;
            int32_t id = -1;
            const int max_len = std::min(n - i, kRevMaxBytes);
            for (int len = max_len; len >= 1; --len) {
                const int32_t got = lookup_token_text(t + i, len);
                if (got >= 0) {
                    take = len;
                    id = got;
                    break;
                }
            }
            if (take == 0 || id < 0) break;  // fail-closed at the first unresolvable byte
            out[produced++] = id;
            i += take;
        }
        return produced;
    }

    struct Fragment {
        int32_t ids[kMaxFragmentTokens] = {};
        int n = 0;  // 0 = fragment could not be resolved against this vocabulary
    };

    void add_fragment(int idx, const char* text) noexcept {
        Fragment& f = frag_[static_cast<size_t>(idx)];
        f.n = 0;
        const int n = static_cast<int>(std::strlen(text));
        const int got = encode_fragment(text, n, f.ids);
        if (got <= 0) return;
        f.n = got;
    }

    // Indexed BY ENUM VALUE, never compacted: an unresolvable fragment leaves a hole instead of
    // shifting every later selector onto the wrong fragment.
    void rebuild_fragments() noexcept {
        n_fragments_ = 0;
        for (int i = 0; i < static_cast<int>(detail::FragCount); ++i) {
            add_fragment(i, detail::kFragText[i]);
            if (frag_[static_cast<size_t>(i)].n > 0) ++n_fragments_;
        }
    }

    // ---- state ----
    Config cfg_{};
    K0Config k0_{};
    std::atomic<bool> stop_{true};
    std::thread worker_;
    std::mutex wake_mu_;
    std::condition_variable cv_;
    std::atomic<uint32_t> work_seq_{0};

    std::array<SlotChannel, kSlots> ch_{};
    std::vector<NgramEntry> shared_;
    std::vector<RevEntry> rev_;
    const std::vector<std::string>* vocab_ = nullptr;
    bool vocab_bound_ = false;
    int vocab_size_ = 0;
    std::array<Fragment, static_cast<size_t>(detail::FragCount)> frag_{};
    int n_fragments_ = 0;
    int rev_dropped_ = 0;  // W144-B (#53): eligible pieces that found no slot within 8 probes

    void allocate() {
        for (int s = 0; s < kSlots; ++s) {
            SlotChannel& ch = ch_[static_cast<size_t>(s)];
            ch.ring.assign(kRingToks, -1);
            ch.ngram.assign(static_cast<size_t>(kSuffixEntriesPerSlot), NgramEntry{});
            ch.text.assign(kTextRingBytes, '\0');
            for (int i = 0; i < kMaxDraft; ++i) ch.a_ids[i].store(0, std::memory_order_relaxed);
        }
        shared_.assign(static_cast<size_t>(kSharedEntries), NgramEntry{});
        if (rev_.empty()) rev_.assign(static_cast<size_t>(kRevEntries), RevEntry{});
    }

    void wake() noexcept {
        work_seq_.fetch_add(1, std::memory_order_release);
        cv_.notify_one();
    }

    // ---- CCD0 pinning ----
#if defined(__linux__) && defined(__USE_GNU)
    [[nodiscard]] bool pin_to_ccd0() noexcept {
        cpu_set_t set;
        CPU_ZERO(&set);
        const int first = std::max(0, cfg_.ccd0_first_core);
        const int count = std::clamp(cfg_.ccd0_cores, 1, kCcd0Cores);
        for (int i = 0; i < count; ++i) CPU_SET(first + i, &set);
        if (sched_setaffinity(0, sizeof(set), &set) != 0) return false;
        cpu_set_t got;
        CPU_ZERO(&got);
        if (sched_getaffinity(0, sizeof(got), &got) != 0) return false;
        return CPU_ISSET(first, &got) != 0;
    }
#else
    [[nodiscard]] bool pin_to_ccd0() noexcept { return false; }  // graceful fallback
#endif

    // ---- n-gram index (per length partition, 2-way set associative) ----
    [[nodiscard]] static int ng_off(int n) noexcept {
        int off = 0;
        for (int i = kSuffixNMin; i < n; ++i) off += kSuffixSetCount[i] * kWays;
        return off;
    }

    template <int NMin>
    static void tbl_insert(std::vector<NgramEntry>& tbl, int n, uint32_t tag,
                           int32_t next) noexcept {
        if (n < NMin || n > kSuffixNMax) return;
        const int off = ng_off(n);
        const int sets = kSuffixSetCount[n];
        const int base = off + static_cast<int>(tag % static_cast<uint32_t>(sets)) * kWays;
        int best = base;
        for (int w = 0; w < kWays; ++w) {
            const NgramEntry& e = tbl[static_cast<size_t>(base + w)];
            if (e.tag == tag || e.tag == 0u) {
                best = base + w;
                break;
            }
            if (e.total < tbl[static_cast<size_t>(best)].total) best = base + w;
        }
        NgramEntry& e = tbl[static_cast<size_t>(best)];
        const uint32_t tot = static_cast<uint32_t>(e.total);
        if (e.tag == tag) {
            if (e.next == next) {
                if (e.count < 0xffffu) ++e.count;
            } else {
                e.next = next;
                e.count = 1;
            }
            e.total = static_cast<uint16_t>(std::min<uint32_t>(tot + 1u, 0xffffu));
        } else {
            e.tag = tag;
            e.next = next;
            e.count = 1;
            e.total = 1;
        }
    }

    template <int NMin>
    [[nodiscard]] static const NgramEntry* tbl_find(const std::vector<NgramEntry>& tbl, int n,
                                                    uint32_t tag) noexcept {
        if (n < NMin || n > kSuffixNMax) return nullptr;
        const int off = ng_off(n);
        const int sets = kSuffixSetCount[n];
        const int base = off + static_cast<int>(tag % static_cast<uint32_t>(sets)) * kWays;
        for (int w = 0; w < kWays; ++w) {
            const NgramEntry& e = tbl[static_cast<size_t>(base + w)];
            if (e.tag == tag) return &e;
        }
        return nullptr;
    }

    // Shared table uses its own flat 2-way index so that 1-token keys (a whole symbol) work.
    static void shared_insert(std::vector<NgramEntry>& tbl, uint32_t tag, int32_t next) noexcept {
        const int base = static_cast<int>(tag % static_cast<uint32_t>(kSharedSetCount)) * kWays;
        int best = base;
        for (int w = 0; w < kWays; ++w) {
            const NgramEntry& e = tbl[static_cast<size_t>(base + w)];
            if (e.tag == tag || e.tag == 0u) {
                best = base + w;
                break;
            }
            if (e.total < tbl[static_cast<size_t>(best)].total) best = base + w;
        }
        NgramEntry& e = tbl[static_cast<size_t>(best)];
        const uint32_t tot = static_cast<uint32_t>(e.total);
        if (e.tag == tag) {
            if (e.next == next) {
                if (e.count < 0xffffu) ++e.count;
            } else {
                e.next = next;
                e.count = 1;
            }
            e.total = static_cast<uint16_t>(std::min<uint32_t>(tot + 1u, 0xffffu));
        } else {
            e.tag = tag;
            e.next = next;
            e.count = 1;
            e.total = 1;
        }
    }

    [[nodiscard]] static const NgramEntry* shared_find(const std::vector<NgramEntry>& tbl,
                                                       uint32_t tag) noexcept {
        const int base = static_cast<int>(tag % static_cast<uint32_t>(kSharedSetCount)) * kWays;
        for (int w = 0; w < kWays; ++w) {
            const NgramEntry& e = tbl[static_cast<size_t>(base + w)];
            if (e.tag == tag) return &e;
        }
        return nullptr;
    }

    // ---- decoded text tail (worker only) ----
    void append_text(SlotChannel& ch, const char* s, int n) noexcept {
        for (int i = 0; i < n; ++i) {
            ch.text[ch.text_pos & (kTextRingBytes - 1u)] = s[i];
            ++ch.text_pos;
        }
    }

    [[nodiscard]] int sample_text(const SlotChannel& ch, char* out, int cap) const noexcept {
        const uint32_t have = std::min<uint32_t>(ch.text_pos, kTextRingBytes);
        const uint32_t take = std::min<uint32_t>(have, static_cast<uint32_t>(cap));
        const uint32_t start = ch.text_pos - take;
        for (uint32_t i = 0; i < take; ++i) out[i] = ch.text[(start + i) & (kTextRingBytes - 1u)];
        return static_cast<int>(take);
    }

    [[nodiscard]] const char* token_text(int32_t id) const noexcept {
        if (!vocab_) return nullptr;
        if (id < 0 || static_cast<size_t>(id) >= vocab_->size()) return nullptr;
        return (*vocab_)[static_cast<size_t>(id)].c_str();
    }

    // ---- source 2: rolling suffix chain ----
    // The ANCHOR step needs recurrence (count >= suffix_min_count) before we trust a context at
    // all. Continuation steps are grounded in that anchor, so a single unambiguous observation
    // (count 1 of total 1) is enough: that is what turns a 1-token hit into a 4-token chain on
    // the second pass instead of stopping dead at the anchor.
    [[nodiscard]] int suffix_chain(const SlotChannel& ch, const int32_t* ctx, int n_ctx,
                                   int32_t* out, int k_max, float& conf) const noexcept {
        int32_t cur[kSuffixNMax + kMaxDraft] = {};
        const int base = std::min(n_ctx, kSuffixNMax);
        for (int i = 0; i < base; ++i) cur[i] = ctx[i];
        int len = base;
        int produced = 0;
        conf = 1.0f;
        const int min_count = std::max(1, cfg_.suffix_min_count);
        const int long_ctx = std::clamp(cfg_.suffix_long_ctx, kSuffixNMin, kSuffixNMax);
        while (produced < k_max) {
            const NgramEntry* hit = nullptr;
            for (int n = std::min(len, kSuffixNMax); n >= kSuffixNMin; --n) {
                const uint32_t tag = hash_ids(cur + (len - n), n);
                const NgramEntry* e = tbl_find<kSuffixNMin>(ch.ngram, n, tag);
                if (!e || e->next < 0) continue;
                const int need = (produced == 0 && n < long_ctx) ? min_count : 1;
                if (e->count >= static_cast<uint16_t>(need)) {
                    hit = e;
                    break;
                }
            }
            if (!hit) break;
            const float step = (hit->total > 0)
                                   ? static_cast<float>(hit->count) / static_cast<float>(hit->total)
                                   : 0.0f;
            if (static_cast<double>(step) + 1e-6 < cfg_.suffix_min_conf) break;
            conf = std::min(conf, step);
            out[produced++] = hit->next;
            if (len < kSuffixNMax + kMaxDraft) {
                cur[len++] = hit->next;
            } else {
                for (int i = 1; i < len; ++i) cur[i - 1] = cur[i];
                cur[len - 1] = hit->next;
            }
        }
        return produced;
    }

    // ---- source 1: structural grammar ----
    [[nodiscard]] Draft grammar_draft(const SlotChannel& ch, int k_max) const noexcept {
        Draft d{};
        if (!vocab_bound_ || n_fragments_ <= 0 || k_max <= 0) return d;
        char text[kTextRingBytes + 1];
        const int n = sample_text(ch, text, static_cast<int>(kTextRingBytes));
        if (n <= 0) return d;
        text[n] = '\0';
        const GrammarState st = scan_grammar_state(text, static_cast<size_t>(n));

        int order[8] = {};
        int n_order = 0;
        auto pick = [&](int idx) {
            if (n_order < 8 && idx >= 0 && idx < static_cast<int>(detail::FragCount) &&
                frag_[static_cast<size_t>(idx)].n > 0) {
                order[n_order++] = idx;
            }
        };
        if (st.in_string) {
            pick(detail::FQuote);
            pick(detail::FQuoteColonSp);
        } else if (st.last_colon) {
            pick(detail::FSp1);       // `"name": "..."` -> a space, then a quote
            pick(detail::FQuote);
            pick(detail::FObjOpen);
            pick(detail::FArrOpen);
        } else if (st.last_comma) {
            pick(detail::FQuote);
            pick(detail::FNl);
            pick(detail::FSp1);
            pick(detail::FObjClose);
        } else if (st.last_open_brace) {
            pick(detail::FQuote);     // `{"name"` beats a pretty-printed newline in tool calls
            pick(detail::FNl);
            pick(detail::FQuoteColonObj);
            pick(detail::FObjClose);
        } else if (st.last_open_bracket) {
            pick(detail::FQuote);
            pick(detail::FObjOpen);
            pick(detail::FArrClose);
        } else if (st.last_open_paren) {
            pick(detail::FParenClose);
            pick(detail::FParenSemi);
            pick(detail::FParenSemiNl);
        } else if (st.in_fence) {
            pick(detail::FNl);
            pick(detail::FFence);
            pick(detail::FNl4);
        } else if (st.last_line_start) {
            pick(detail::FSp4);
            pick(detail::FNl2);
            pick(detail::FQuote);
            pick(detail::FQuoteComma);
        } else if (st.last_was_ident) {
            pick(detail::FQuoteComma);
            pick(detail::FNl);
            pick(detail::FNl2);
        } else {
            pick(detail::FObjClose);
            pick(detail::FArrClose);
            pick(detail::FNl);
            pick(detail::FQuote);
        }

        int32_t ids[kMaxDraft] = {};
        int k = 0;
        for (int i = 0; i < n_order && k < k_max; ++i) {
            const Fragment& f = frag_[static_cast<size_t>(order[i])];
            if (f.n <= 0) continue;
            bool dup = false;
            for (int j = 0; j < k; ++j) {
                if (ids[j] == f.ids[0]) dup = true;
            }
            if (dup) continue;
            for (int t = 0; t < f.n && k < k_max; ++t) ids[k++] = f.ids[t];
        }
        if (k <= 0) return d;
        d.k = k;
        for (int i = 0; i < k; ++i) d.ids[i] = ids[i];
        d.source = Source::Grammar;
        // A structural guess, not a measurement: deliberately below a confidently measured
        // suffix/shared chain (count/total), which must win whenever it exists.
        d.confidence = cfg_.grammar_confidence;
        return d;
    }

    // ---- source 3: cross-slot shared symbol chain ----
    [[nodiscard]] Draft shared_draft(const SlotChannel& ch, int k_max) const noexcept {
        Draft d{};
        if (!cfg_.share_symbols || shared_.empty() || k_max <= 0) return d;
        const int cap = std::min(k_max, kMaxCrossSlotDraft);
        int32_t cur[8 + kMaxDraft] = {};
        int len = 0;
        for (int i = 0; i < ch.sym_run_len && len < 8; ++i) cur[len++] = ch.sym_run[i];
        if (len == 0) {
            // No open symbol run: ask the shared table what follows the previous token.
            if (ch.prev_tok < 0) return d;
            const NgramEntry* e = shared_find(shared_, hash_ids(&ch.prev_tok, 1) ^ kSharedPrevTag);
            if (!e || e->next < 0 || e->count < 2 || e->total == 0) return d;
            const float step = static_cast<float>(e->count) / static_cast<float>(e->total);
            if (step < 0.5f) return d;
            d.ids[0] = e->next;
            d.k = 1;
            d.source = Source::CrossSlot;
            d.confidence = step;
            return d;
        }
        int produced = 0;
        float conf = 1.0f;
        while (produced < cap) {
            const NgramEntry* hit = nullptr;
            for (int n = std::min(len, kSuffixNMax); n >= 1; --n) {
                const uint32_t tag = hash_ids(cur + (len - n), n);
                const NgramEntry* e = shared_find(shared_, tag);
                if (!e || e->next < 0) continue;
                const int need = (produced != 0 || n < 4) ? 2 : 1;  // same rule, tighter depth
                if (e->count >= static_cast<uint16_t>(need)) {
                    hit = e;
                    break;
                }
            }
            if (!hit) break;
            const float step = (hit->total > 0)
                                   ? static_cast<float>(hit->count) / static_cast<float>(hit->total)
                                   : 0.0f;
            if (step < 0.5f) break;
            conf = std::min(conf, step);
            d.ids[produced++] = hit->next;
            if (len < 8 + kMaxDraft) cur[len++] = hit->next;
        }
        if (produced <= 0) return Draft{};
        d.k = produced;
        d.source = Source::CrossSlot;
        d.confidence = conf;
        return d;
    }

    // ------------------------------------------------------------------------------------
    // Worker
    // ------------------------------------------------------------------------------------
    void worker_loop() noexcept {
        telemetry().ccd0_pinned.store(pin_to_ccd0() ? 1u : 0u, std::memory_order_relaxed);
        uint32_t seen_seq = work_seq_.load(std::memory_order_acquire);
        const auto period = std::chrono::microseconds(std::max(50, cfg_.worker_sleep_us));
        while (!stop_.load(std::memory_order_acquire)) {
            bool did = false;
            for (int s = 0; s < kSlots; ++s) did = process_slot(s) || did;
            if (did) continue;
            std::unique_lock<std::mutex> lk(wake_mu_);
            cv_.wait_for(lk, period, [&] {
                return stop_.load(std::memory_order_acquire) ||
                       work_seq_.load(std::memory_order_acquire) != seen_seq;
            });
            seen_seq = work_seq_.load(std::memory_order_acquire);
        }
    }

    void reset_slot_state(SlotChannel& ch) noexcept {
        ch.cons = ch.pub_head.load(std::memory_order_acquire);
        ch.cons_breaks = ch.pub_breaks.load(std::memory_order_acquire);
        std::fill(ch.ngram.begin(), ch.ngram.end(), NgramEntry{});
        std::fill(ch.text.begin(), ch.text.end(), '\0');
        ch.text_pos = 0;
        ch.tail_len = 0;
        ch.ctx_len = 0;
        ch.sym_run_len = 0;
        ch.prev_tok = -1;
        publish_snapshot(ch, Draft{}, ch.epoch.load(std::memory_order_acquire));
    }

    void publish_snapshot(SlotChannel& ch, const Draft& d, uint32_t epoch) noexcept {
        ch.seq.fetch_add(1u, std::memory_order_acq_rel);  // odd: writer active
        std::atomic_thread_fence(std::memory_order_release);
        ch.a_k.store(d.k, std::memory_order_relaxed);
        ch.a_conf.store(d.confidence, std::memory_order_relaxed);
        ch.a_source.store(static_cast<uint8_t>(d.source), std::memory_order_relaxed);
        ch.a_epoch.store(epoch, std::memory_order_relaxed);
        for (int i = 0; i < kMaxDraft; ++i) {
            ch.a_ids[i].store(d.ids[i], std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_release);
        ch.seq.fetch_add(1u, std::memory_order_acq_rel);  // even: stable
    }

    bool process_slot(int slot) noexcept {
        SlotChannel& ch = ch_[static_cast<size_t>(slot)];
        bool did = false;
        const uint32_t epoch = ch.epoch.load(std::memory_order_acquire);
        if (epoch != ch.seen_epoch) {
            reset_slot_state(ch);
            ch.seen_epoch = epoch;
            did = true;
        }
        const uint32_t breaks = ch.pub_breaks.load(std::memory_order_acquire);
        if (breaks != ch.cons_breaks) {
            ch.cons_breaks = breaks;
            ch.ctx_len = 0;  // discontinuity: never chain across a dropped prefix
            ch.sym_run_len = 0;
        }
        const uint32_t head = ch.pub_head.load(std::memory_order_acquire);
        if (head != ch.cons) {
            const uint32_t avail = head - ch.cons;
            if (avail > kRingToks) {
                telemetry().dropped.fetch_add(avail - kRingToks, std::memory_order_relaxed);
                ch.cons = head - kRingToks;
                ch.ctx_len = 0;
                ch.sym_run_len = 0;
            }
            while (ch.cons != head) {
                ingest(ch, ch.ring[ch.cons & kRingMask]);
                ++ch.cons;
            }
            did = true;
        }
        if (!did) return false;

        Draft g = grammar_draft(ch, cfg_.grammar_max_tokens);
        float sconf = 0.0f;
        Draft s{};
        s.k = suffix_chain(ch, ch.ctx, ch.ctx_len, s.ids, kMaxDraft, sconf);
        s.confidence = sconf;
        if (s.k > 0) s.source = Source::Suffix;
        Draft c = shared_draft(ch, kMaxDraft);

        // Pick ONE chain. Chains are never spliced into each other's middle: consistency beats
        // length, because the target truncates at the first mismatch anyway.
        // Highest measured confidence wins; the grammar prior only wins when nothing else
        // produced a chain. Ties cannot happen between distinct chains in practice, and a
        // strict '>' keeps the earlier (suffix) source on an exact tie.
        auto rank = [](const Draft& a) noexcept {
            if (a.k <= 0) return -1.0f;
            return a.confidence;
        };
        Draft best{};
        if (rank(g) > rank(best)) best = g;
        if (rank(s) > rank(best)) best = s;
        if (rank(c) > rank(best)) best = c;

        if (best.k == 1 && ch.ctx_len > 0) {
            // Extend a 1-token chain via the suffix index so K=0 can ever apply.
            int32_t ext[kSuffixNMax + kMaxDraft] = {};
            int n_ext = 0;
            for (int i = 0; i < ch.ctx_len && n_ext < kSuffixNMax; ++i) ext[n_ext++] = ch.ctx[i];
            ext[n_ext++] = best.ids[0];
            float econf = 0.0f;
            int32_t extra[kMaxDraft] = {};
            const int ne = suffix_chain(ch, ext + std::max(0, n_ext - kSuffixNMax),
                                        std::min(n_ext, kSuffixNMax), extra, kMaxDraft - best.k,
                                        econf);
            for (int i = 0; i < ne && best.k < kMaxDraft; ++i) best.ids[best.k++] = extra[i];
            if (ne > 0) best.confidence = std::min(best.confidence, econf);
        }

        best.epoch = epoch;
        publish_snapshot(ch, best, epoch);
        auto& t = telemetry();
        t.async_ready.store(1u, std::memory_order_relaxed);
        if (best.k > 0) {
            t.proposals.fetch_add(1, std::memory_order_relaxed);
            if (best.source == Source::Grammar) {
                t.grammar_hits.fetch_add(1, std::memory_order_relaxed);
            } else if (best.source == Source::Suffix) {
                t.suffix_hits.fetch_add(1, std::memory_order_relaxed);
            } else if (best.source == Source::CrossSlot) {
                t.cross_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return true;
    }

    void ingest(SlotChannel& ch, int32_t tok) noexcept {
        if (tok >= 0) {
            // 1. Token-space n-gram index over the last 2..8 context tokens.
            for (int n = kSuffixNMin; n <= std::min(ch.ctx_len, kSuffixNMax); ++n) {
                const uint32_t tag = hash_ids(ch.ctx + (ch.ctx_len - n), n);
                tbl_insert<kSuffixNMin>(ch.ngram, n, tag, tok);
            }
            // 2. Decoded text tail + symbol-run tracking (needs a bound vocabulary).
            const char* txt = token_text(tok);
            const int tl = txt ? static_cast<int>(std::strlen(txt)) : 0;
            if (tl > 0) {
                append_text(ch, txt, tl);
                bool all_symbol = true;
                for (int i = 0; i < tl; ++i) {
                    if (!is_symbol_byte(static_cast<unsigned char>(txt[i]))) {
                        all_symbol = false;
                        break;
                    }
                }
                if (all_symbol) {
                    // 3. Cross-slot shared symbol table, keyed in token space. Two key spaces:
                    //    (i) the trailing symbol run (identifier/path continuation), and
                    //    (ii) the single preceding token, which is how a run of length 1 (e.g. a
                    //         symbol that follows whitespace) becomes learnable at all.
                    if (cfg_.share_symbols) {
                        for (int n = 1; n <= ch.sym_run_len; ++n) {
                            shared_insert(shared_,
                                          hash_ids(ch.sym_run + (ch.sym_run_len - n), n), tok);
                        }
                        if (ch.sym_run_len == 0 && ch.prev_tok >= 0) {
                            shared_insert(shared_, hash_ids(&ch.prev_tok, 1) ^ kSharedPrevTag, tok);
                        }
                    }
                    if (ch.sym_run_len < kSuffixNMax) {
                        ch.sym_run[ch.sym_run_len++] = tok;
                    } else {
                        for (int i = 1; i < kSuffixNMax; ++i) ch.sym_run[i - 1] = ch.sym_run[i];
                        ch.sym_run[kSuffixNMax - 1] = tok;
                    }
                } else {
                    ch.sym_run_len = 0;
                }
            } else {
                ch.sym_run_len = 0;
            }
            if (ch.ctx_len < kSuffixNMax) {
                ch.ctx[ch.ctx_len++] = tok;
            } else {
                for (int i = 1; i < kSuffixNMax; ++i) ch.ctx[i - 1] = ch.ctx[i];
                ch.ctx[kSuffixNMax - 1] = tok;
            }
        }
        ch.prev_tok = tok;
        ++ch.tail_len;
    }
};

}  // namespace hf::nemochonk::w143a
