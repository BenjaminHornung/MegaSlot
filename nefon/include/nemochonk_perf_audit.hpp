#pragma once

// ============================================================================
// Wave-98 T3: Fail-Fast Silent-Fallback Conflict Checker &
//             X-MegaSlot-Perf-Audit Compact HTTP Header Formatter
//
// Strictly header-only pure C++20 (zero heavy dependencies).
// Header emission on /v1/chat/completions & /v1/messages and boot stderr
// logging are strictly gated by NEFON_PERF_AUDIT_HEADER=1 (default "0").
//
// Audits ALL 9 verified silent-fallback & sabotage traps:
//   1. EDM_KILLS_INGRAPH_STEP0
//   2. HOT_KILLS_MFLASH_BOX64
//   3. SLAB_ALIGNMENT_UNDERFLOW
//   4. V4_MALL_CACHE_MODE1_THRASH
//   5. SPECDEPTH_HMIN_MISMATCH
//   6. MIXED_LORA_MISSING_BORN_NORM
//   7. V4_HALT_MISSING_TAP_PARITY
//   8. AQL_SILENT_GRAPH_FALLBACK
//   9. OPTICPAK_W8A8_NATIVE_WMMA_KILLED
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace hf {
namespace nemochonk {
namespace perf_audit {

inline constexpr size_t kTotalAuditChecks  = 9u;
inline constexpr size_t kMaxHeaderValueLen = 256u;

struct AuditInputs {
    bool  edm_draft = false;
    bool  mtp_ingraph_step0 = false;
    int   hot_vram_tokens = 0;
    int   idx_vram_slab_mib = 0;
    bool  hot_plus_mflash_slab = false;
    bool  mflashkv_requested = false;
    bool  box64_requested = false;
    bool  v4_active = false;
    int   v4_pair_mall_cache = 0;
    bool  specdepth_active = false;
    bool  specdepth_exact_entropy = false;
    bool  multi_lora_active = false;
    bool  born_user_scale_norm = false;
    float v4_macro_tau = 0.0f;
    bool  v4_halt_tap_parity = false;
    bool  aql_requested = false;
    bool  aql_actually_active = false;
    bool  opticpak_au_int8 = false;
    bool  opticpak_au_int8_native_wmma = false;
    bool any_v4_macro_tau_positive = false;
};

struct Finding {
    const char* code = "";
    const char* severity = "warn"; // "conflict" or "warn"
    std::string message;
    const char* recommendation = "";
};

struct AuditReport {
    bool                 ok = true;
    size_t               checks_run = kTotalAuditChecks;
    size_t               conflict_count = 0u;
    size_t               warn_count = 0u;
    std::vector<Finding> findings;
    std::string          header_value = "ok";
    AuditInputs          inputs{};
};

inline bool parse_bool_env(const char* s) noexcept {
    if (!s || s[0] == '\0') return false;
    return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
}

inline int parse_int_env(const char* s, int def_val) noexcept {
    if (!s || s[0] == '\0') return def_val;
    char* endp = nullptr;
    const long v = std::strtol(s, &endp, 10);
    if (endp == s || *endp != '\0') return def_val;
    return static_cast<int>(v);
}

inline float parse_float_env(const char* s, float def_val) noexcept {
    if (!s || s[0] == '\0') return def_val;
    char* endp = nullptr;
    const float v = std::strtof(s, &endp);
    if (endp == s || *endp != '\0') return def_val;
    return v;
}

inline std::string sanitize_header_token(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if ((uc >= 'A' && uc <= 'Z') ||
            (uc >= 'a' && uc <= 'z') ||
            (uc >= '0' && uc <= '9') ||
            uc == '_') {
            out.push_back(c);
        }
    }
    return out;
}

// Guarantees single-line ASCII, zero CR/LF/control chars, and length <= kMaxHeaderValueLen (256 B).
inline std::string format_header_value(const std::vector<Finding>& findings) {
    if (findings.empty()) {
        return "ok";
    }
    std::string prefix = "warn=" + std::to_string(findings.size()) + ";codes=";
    std::string out = prefix;
    size_t appended = 0u;
    for (size_t i = 0; i < findings.size(); ++i) {
        const std::string code = sanitize_header_token(findings[i].code ? findings[i].code : "");
        if (code.empty()) continue;
        const size_t remaining = findings.size() - i;
        const std::string sep = (appended > 0u) ? "," : "";
        const std::string overflow_tag = (remaining > 1u)
            ? (",+" + std::to_string(remaining - 1u))
            : std::string{};
        if (out.size() + sep.size() + code.size() + overflow_tag.size() <= kMaxHeaderValueLen) {
            out += sep;
            out += code;
            ++appended;
        } else {
            const std::string more = (appended > 0u ? ",+" : "+") + std::to_string(remaining);
            if (out.size() + more.size() <= kMaxHeaderValueLen) {
                out += more;
            }
            break;
        }
    }
    // Defensive final scrub (zero CRLF or control chars ever).
    out.erase(std::remove_if(out.begin(), out.end(), [](unsigned char c) {
        return c < 0x20u || c == 0x7Fu;
    }), out.end());
    if (out.size() > kMaxHeaderValueLen) {
        out.resize(kMaxHeaderValueLen);
    }
    return out;
}

inline AuditReport evaluate(const AuditInputs& in) {
    AuditReport r;
    r.inputs = in;
    r.checks_run = kTotalAuditChecks;

    auto add = [&](const char* code, const char* severity, std::string msg, const char* rec) {
        if (std::strcmp(severity, "conflict") == 0) ++r.conflict_count;
        else ++r.warn_count;
        r.findings.push_back(Finding{code, severity, std::move(msg), rec});
    };

    // 1. EDM_KILLS_INGRAPH_STEP0
    if (in.edm_draft && in.mtp_ingraph_step0) {
        add("EDM_KILLS_INGRAPH_STEP0",
            "conflict",
            "NEFON_EDM_DRAFT=1 conflicts with NEFON_MTP_INGRAPH_STEP0=1 and silently disables in-graph Step-0",
            "Set NEFON_EDM_DRAFT=0 or NEFON_MTP_INGRAPH_STEP0=0");
    }

    // 2. HOT_KILLS_MFLASH_BOX64
    if (in.hot_vram_tokens >= 262144 && in.idx_vram_slab_mib == 0 &&
        (in.mflashkv_requested || in.box64_requested)) {
        add("HOT_KILLS_MFLASH_BOX64",
            "conflict",
            "hot_vram_tokens=" + std::to_string(in.hot_vram_tokens) +
                " with idx_vram_slab_mib=0 silently disables requested mFlashKV-GPU/Box64",
            "Enable NEFON_HOT_PLUS_MFLASH_SLAB=1 with NEFON_IDX_VRAM_SLAB_MIB=135 (multiple of 9)");
    }

    // 3. SLAB_ALIGNMENT_UNDERFLOW (exact W96-T1 catch: e.g. 132 -> 126 < 135 MiB)
    if (in.idx_vram_slab_mib > 0 && (in.idx_vram_slab_mib % 9 != 0) && in.hot_plus_mflash_slab) {
        const int aligned = (in.idx_vram_slab_mib / 9) * 9;
        add("SLAB_ALIGNMENT_UNDERFLOW",
            "conflict",
            "idx_vram_slab_mib=" + std::to_string(in.idx_vram_slab_mib) +
                " is not divisible by 9 under NEFON_HOT_PLUS_MFLASH_SLAB=1 (floors to " +
                std::to_string(aligned) + " MiB)",
            "Set NEFON_IDX_VRAM_SLAB_MIB to a multiple of 9 (e.g. 135 MiB)");
    }

    // 4. V4_MALL_CACHE_MODE1_THRASH
    if (in.v4_active && in.v4_pair_mall_cache == 1) {
        add("V4_MALL_CACHE_MODE1_THRASH",
            "warn",
            "NEFON_V4_PAIR_MALL_CACHE=1 causes MALL cache thrash under V4 pair loops",
            "Set NEFON_V4_PAIR_MALL_CACHE=2 (NT=0 on m<k_micro, NT=1 on final micro-pass)");
    }

    // 5. SPECDEPTH_HMIN_MISMATCH
    if (in.specdepth_active && !in.specdepth_exact_entropy) {
        add("SPECDEPTH_HMIN_MISMATCH",
            "warn",
            "SpecDepth is active without NEFON_SPECDEPTH_EXACT_ENTROPY=1 (using legacy H_min(p1) proxy)",
            "Enable NEFON_SPECDEPTH_EXACT_ENTROPY=1 for exact Shannon entropy routing");
    }

    // 6. MIXED_LORA_MISSING_BORN_NORM
    if (in.multi_lora_active && !in.born_user_scale_norm) {
        add("MIXED_LORA_MISSING_BORN_NORM",
            "warn",
            "Multiple runtime LoRAs active without NEFON_LORA_BORN_USER_SCALE_NORM=1",
            "Enable NEFON_LORA_BORN_USER_SCALE_NORM=1 so mixed-rank cassettes get balanced scale mass");
    }

    // 7. V4_HALT_MISSING_TAP_PARITY
    if ((in.v4_macro_tau > 0.0f || in.any_v4_macro_tau_positive) && !in.v4_halt_tap_parity) {
        add("V4_HALT_MISSING_TAP_PARITY",
            "conflict",
            "Positive V4 macro tau"
                " without NEFON_V4_HALT_TAP_PARITY=1 reads pre-coda B37 instead of post-B39 readout",
            "Enable NEFON_V4_HALT_TAP_PARITY=1 when any macro tau is positive");
    }

    // 8. AQL_SILENT_GRAPH_FALLBACK
    if (in.aql_requested && !in.aql_actually_active) {
        add("AQL_SILENT_GRAPH_FALLBACK",
            "conflict",
            "NEFON_AQL_REPLAY was requested but AQL replay is inactive (fell back to hipGraphLaunch)",
            "Inspect HSA/AQL init diagnostics or set NEFON_AQL_REPLAY=0");
    }

    // 9. OPTICPAK_W8A8_NATIVE_WMMA_KILLED (Modell Neon N22-3 30L proof: W8A8 collapses to 6.3-13.0 dB vs W8A16 30.45 dB)
    if (in.opticpak_au_int8 && in.opticpak_au_int8_native_wmma) {
        add("OPTICPAK_W8A8_NATIVE_WMMA_KILLED",
            "conflict",
            "NEFON_OPTICPAK_AU_INT8_NATIVE_WMMA=1 (naive PTQ W8A8) collapses to 6.3-13.0 dB over 30 OpticPak layers due to L29 60,773x massive activations",
            "Set NEFON_OPTICPAK_AU_INT8_NATIVE_WMMA=0 to use Mode A W8A16 (30.45 dB, worst_tok_cos=0.9985, 117.2 -> 60.7 ms PCIe)");
    }

    r.ok = r.findings.empty();
    r.header_value = format_header_value(r.findings);
    return r;
}

inline void log_report_to_stderr(const AuditReport& r) noexcept {
    if (r.ok) {
        std::fprintf(stderr, "[PERF-AUDIT] ok (0 conflicts across %zu checks, header=\"%s\")\n",
                     r.checks_run, r.header_value.c_str());
        std::fflush(stderr);
        return;
    }
    for (const auto& f : r.findings) {
        const char* tag = (std::strcmp(f.severity, "conflict") == 0) ? "CONFLICT" : "WARN";
        std::fprintf(stderr, "[PERF-AUDIT][%s] %s: %s (fix: %s)\n",
                     tag, f.code, f.message.c_str(), f.recommendation);
    }
    std::fprintf(stderr, "[PERF-AUDIT] summary: conflicts=%zu warns=%zu header=\"%s\"\n",
                 r.conflict_count, r.warn_count, r.header_value.c_str());
    std::fflush(stderr);
}

} // namespace perf_audit
} // namespace nemochonk
} // namespace hf
