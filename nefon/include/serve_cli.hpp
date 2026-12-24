#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "env_compat.hpp"
#include "nemochonk_8m_runtime_bridge.hpp"
#include "nemochonk_prefill_planner.hpp"

namespace hf {

// ============================================================================
// Pure CPU / Stdlib-only Workstation Preflight Doctor & 8M Budget CLI helpers
// (0% GPU, no CUDA/HIP calls, no model load)
// ============================================================================

struct PreflightDoctorHostSnapshot {
    double      mem_total_gib       = 0.0;
    double      mem_available_gib   = 0.0;
    bool        meminfo_ok          = false;
    std::string hip_visible_devices;
    bool        hip_env_set         = false;
    uint32_t    hw_threads          = 0u;
    uint32_t    cpu_threads_checked = hf::nemochonk::prefill_plan::kRyzen7950X3DCcdCores;
    bool        eden_unbiased       = false; // NEFON_KV_EDEN_UNBIASED (live 1M K4V2 slot allocates 240 B/tok/layer)
    bool        enable_dig_mtp      = true;
    uint32_t    dig_mtp_window      = hf::nemochonk::prefill_plan::kDefaultDigMtpWindow;
    uint32_t    target_ctx          = hf::nemochonk::prefill_plan::kNative1MContext;
    bool        enable_door2        = false;
    double      pinned_budget_gib   = hf::nemochonk::prefill_plan::kWsl2PinnedCapGiB;
    double      vram_total_mib      = hf::nemochonk::prefill_plan::kRx7900XtxVramMiB;
    double      vram_arena_mib      = 23300.0;
    bool        igpu_present        = true;
};

namespace preflight_detail {

inline std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8u);
    for (unsigned char c : sv) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline bool parse_env_bool_truthy(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') return false;
    std::string s(val);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return (s == "1" || s == "true" || s == "on" || s == "yes");
}

inline void write_budget_json(std::ostringstream& oss,
                              const char* label,
                              const hf::nemochonk::rt8m::EightMBudgetReport& b,
                              bool trailing_comma) {
    oss << "    \"" << label << "\": {\n"
        << "      \"max_ctx_tokens\": " << b.max_ctx_tokens << ",\n"
        << "      \"num_dsa_layers\": " << b.num_dsa_layers << ",\n"
        << "      \"row_bytes\": " << b.row_bytes << ",\n"
        << std::fixed << std::setprecision(3)
        << "      \"l1_split_orvq_vram_mib\": " << b.l1_split_orvq_vram_mib << ",\n"
        << "      \"hot_kv_vram_mib\": " << b.hot_kv_vram_mib << ",\n"
        << "      \"sid_cache_vram_mib\": " << b.sid_cache_vram_mib << ",\n"
        << "      \"total_vram_extra_mib\": " << b.total_vram_extra_mib << ",\n"
        << "      \"pinned_staging_mib\": " << b.pinned_staging_mib << ",\n"
        << "      \"tombstone_bitmap_mib\": " << b.tombstone_bitmap_mib << ",\n"
        << "      \"pageable_ddr5_gib\": " << b.pageable_ddr5_gib << ",\n"
        << "      \"vram_safe\": " << (b.vram_safe ? "true" : "false") << ",\n"
        << "      \"ddr5_safe\": " << (b.ddr5_safe ? "true" : "false") << ",\n"
        << "      \"pinned_safe\": " << (b.pinned_safe ? "true" : "false") << ",\n"
        << "      \"all_safe\": " << (b.all_safe ? "true" : "false") << "\n"
        << "    }" << (trailing_comma ? "," : "") << "\n";
}

} // namespace preflight_detail

// Lightweight pure flag scanner (callable without pulling in http_server.hpp / GPU headers).
inline bool has_preflight_doctor_flag(int argc, const char* const* argv) noexcept {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] != nullptr && std::string_view(argv[i]) == "--preflight-doctor") {
            return true;
        }
    }
    return false;
}

inline int preflight_doctor_exit_code(
    const hf::nemochonk::prefill_plan::PreflightReport& report) noexcept {
    return (report.fail_count == 0u) ? 0 : 2;
}

inline PreflightDoctorHostSnapshot probe_preflight_host_snapshot() {
    using namespace hf::nemochonk::prefill_plan;

    PreflightDoctorHostSnapshot snap{};

#if defined(__linux__)
    {
        std::ifstream meminfo("/proc/meminfo");
        if (meminfo.is_open()) {
            std::string line;
            uint64_t total_kb = 0u;
            uint64_t avail_kb = 0u;
            bool got_total = false;
            bool got_avail = false;
            while (std::getline(meminfo, line)) {
                if (!got_total && line.rfind("MemTotal:", 0) == 0) {
                    std::istringstream iss(line.substr(9));
                    if (iss >> total_kb) got_total = true;
                } else if (!got_avail && line.rfind("MemAvailable:", 0) == 0) {
                    std::istringstream iss(line.substr(13));
                    if (iss >> avail_kb) got_avail = true;
                }
                if (got_total && got_avail) break;
            }
            if (got_total) {
                snap.mem_total_gib = static_cast<double>(total_kb) / (1024.0 * 1024.0);
                snap.mem_available_gib = got_avail
                    ? (static_cast<double>(avail_kb) / (1024.0 * 1024.0))
                    : 0.0;
                snap.meminfo_ok = true;
            }
        }
    }
#elif defined(_WIN32)
    {
        MEMORYSTATUSEX msx{};
        msx.dwLength = sizeof(msx);
        if (GlobalMemoryStatusEx(&msx)) {
            snap.mem_total_gib = static_cast<double>(msx.ullTotalPhys) / kBytesPerGiB;
            snap.mem_available_gib = static_cast<double>(msx.ullAvailPhys) / kBytesPerGiB;
            snap.meminfo_ok = true;
        }
    }
#endif

    if (const char* hip_env = std::getenv("HIP_VISIBLE_DEVICES"); hip_env != nullptr) {
        snap.hip_env_set = true;
        snap.hip_visible_devices = hip_env;
    }

    snap.hw_threads = std::thread::hardware_concurrency();
    if (snap.hw_threads > 0u) {
        snap.cpu_threads_checked = std::min(snap.hw_threads, kRyzen7950X3DCcdCores);
    }

    if (const char* eden_env = hf::env::get("NEFON_KV_EDEN_UNBIASED"); eden_env != nullptr) {
        snap.eden_unbiased = preflight_detail::parse_env_bool_truthy(eden_env);
    }

    if (const char* dig_env = hf::env::get("NEFON_MTP_DIG_WINDOW"); dig_env != nullptr && dig_env[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(dig_env, &end, 10);
        if (end != dig_env && v >= 0L) {
            if (v == 0L) {
                snap.enable_dig_mtp = false;
                snap.dig_mtp_window = 0u;
            } else {
                snap.enable_dig_mtp = true;
                snap.dig_mtp_window = static_cast<uint32_t>(v);
            }
        }
    }

    return snap;
}

inline hf::nemochonk::prefill_plan::WorkstationProbeMetrics to_probe_metrics(
    const PreflightDoctorHostSnapshot& snap) {
    using namespace hf::nemochonk::prefill_plan;

    WorkstationProbeMetrics m{};
    m.wsl_ram_gib         = snap.mem_total_gib;
    m.pinned_budget_gib   = snap.pinned_budget_gib;
    m.vram_total_mib      = snap.vram_total_mib;
    m.target_ctx          = snap.target_ctx;
    // Live engine allocates 240 B/tok/layer in the K4V2 slot even when eden_unbiased=true;
    // the 8M EightMRuntimePipeline packed 196 B budget is reported separately below.
    m.kv_bytes_per_tok    = snap.eden_unbiased
        ? kDefaultKvBytesPerTokPerLayer
        : kDefaultKvBytesPerTokPerLayer;
    m.enable_door2        = snap.enable_door2;
    m.hip_visible_devices = snap.hip_visible_devices;
    m.cpu_threads         = snap.cpu_threads_checked;
    m.vram_arena_mib      = snap.vram_arena_mib;
    m.enable_dig_mtp      = snap.enable_dig_mtp;
    m.igpu_present        = snap.igpu_present;
    return m;
}

inline std::string build_preflight_doctor_json(
    const PreflightDoctorHostSnapshot& snap,
    int* out_exit_code = nullptr) {
    using namespace hf::nemochonk::prefill_plan;

    const WorkstationProbeMetrics metrics = to_probe_metrics(snap);
    const PreflightReport report = WorkstationPreflightDoctor::evaluate(metrics);
    const int exit_code = preflight_doctor_exit_code(report);
    if (out_exit_code != nullptr) {
        *out_exit_code = exit_code;
    }

    const DigMtpVramDelta dig_delta = LayerStreamKvH2DSchedule::compute_dig_mtp_vram_delta(
        kNative1MContext, kDsaLayersTrunk, true, snap.enable_dig_mtp,
        snap.dig_mtp_window, kDefaultDigMtpWindow, kDefaultIdxInt4BytesPerTokPerLayer);

    LayerStreamConfig h2d_1m_cfg{};
    h2d_1m_cfg.seq_len = kNative1MContext;
    h2d_1m_cfg.max_ctx_len = kNative1MContext;
    h2d_1m_cfg.kv_bytes_per_tok_per_layer = metrics.kv_bytes_per_tok;
    const auto h2d_1m = LayerStreamKvH2DSchedule::plan(h2d_1m_cfg);

    LayerStreamConfig h2d_131k_cfg = h2d_1m_cfg;
    h2d_131k_cfg.seq_len = 131072u;
    const auto h2d_131k = LayerStreamKvH2DSchedule::plan(h2d_131k_cfg);

    // Default-constructed EightMRuntimePipeline performs zero heap allocation and 0% GPU work;
    // budget_report() is pure arithmetic over default 8-layer EDEN-196B workstation constants.
    const hf::nemochonk::rt8m::EightMRuntimePipeline rt_pipe;
    const auto b1m = rt_pipe.budget_report(static_cast<uint64_t>(kNative1MContext));
    const auto b4m = rt_pipe.budget_report(static_cast<uint64_t>(kExtrap4MContext));
    const auto b8m = rt_pipe.budget_report(static_cast<uint64_t>(kExtrap8MContext));

    std::ostringstream oss;
    oss << "{\n"
        << "  \"overall_status\": \"" << to_string(report.overall_status) << "\",\n"
        << "  \"exit_code\": " << exit_code << ",\n"
        << "  \"pass_count\": " << report.pass_count << ",\n"
        << "  \"warn_count\": " << report.warn_count << ",\n"
        << "  \"fail_count\": " << report.fail_count << ",\n"
        << "  \"host\": {\n"
        << "    \"meminfo_ok\": " << (snap.meminfo_ok ? "true" : "false") << ",\n"
        << std::fixed << std::setprecision(2)
        << "    \"mem_total_gib\": " << snap.mem_total_gib << ",\n"
        << "    \"mem_available_gib\": " << snap.mem_available_gib << ",\n"
        << "    \"hip_visible_devices\": \"" << preflight_detail::json_escape(snap.hip_visible_devices) << "\",\n"
        << "    \"hip_env_set\": " << (snap.hip_env_set ? "true" : "false") << ",\n"
        << "    \"hw_threads\": " << snap.hw_threads << ",\n"
        << "    \"cpu_threads_checked\": " << snap.cpu_threads_checked << ",\n"
        << "    \"eden_unbiased\": " << (snap.eden_unbiased ? "true" : "false") << ",\n"
        << "    \"kv_bytes_per_tok\": " << metrics.kv_bytes_per_tok << ",\n"
        << "    \"dig_mtp_enabled\": " << (snap.enable_dig_mtp ? "true" : "false") << ",\n"
        << "    \"dig_mtp_window\": " << snap.dig_mtp_window << ",\n"
        << "    \"target_ctx\": " << snap.target_ctx << ",\n"
        << "    \"enable_door2\": " << (snap.enable_door2 ? "true" : "false") << ",\n"
        << "    \"pinned_budget_gib\": " << snap.pinned_budget_gib << ",\n"
        << "    \"vram_total_mib\": " << snap.vram_total_mib << ",\n"
        << "    \"vram_arena_mib\": " << snap.vram_arena_mib << "\n"
        << "  },\n"
        << "  \"estimates\": {\n"
        << "    \"vram_mib\": " << report.estimated_vram_mib << ",\n"
        << "    \"host_pageable_gib\": " << report.estimated_host_pageable_gib << ",\n"
        << "    \"host_pinned_gib\": " << report.estimated_host_pinned_gib << ",\n"
        << "    \"dig_mtp_vram_saved_mib\": " << dig_delta.idx_vram_saved_mib << ",\n"
        << "    \"h2d_1m_ms\": " << h2d_1m.streamed_total_h2d_ms << ",\n"
        << "    \"h2d_131k_ms\": " << h2d_131k.streamed_total_h2d_ms << "\n"
        << "  },\n"
        << "  \"checks\": [\n";

    for (size_t i = 0; i < report.checks.size(); ++i) {
        const auto& c = report.checks[i];
        oss << "    {\n"
            << "      \"id\": \"" << preflight_detail::json_escape(c.id) << "\",\n"
            << "      \"status\": \"" << to_string(c.status) << "\",\n"
            << "      \"summary\": \"" << preflight_detail::json_escape(c.summary) << "\",\n"
            << "      \"remediation\": \"" << preflight_detail::json_escape(c.remediation) << "\"\n"
            << "    }" << (i + 1u < report.checks.size() ? "," : "") << "\n";
    }

    oss << "  ],\n"
        << "  \"context_budgets\": {\n";
    preflight_detail::write_budget_json(oss, "1M", b1m, true);
    preflight_detail::write_budget_json(oss, "4M", b4m, true);
    preflight_detail::write_budget_json(oss, "8M", b8m, false);
    oss << "  }\n"
        << "}\n";

    return oss.str();
}

} // namespace hf

#if !defined(NEFON_SERVE_CLI_PREFLIGHT_ONLY)

#include "http_server.hpp"
#include "hyperfold_config.hpp"
#if defined(_WIN32)
#include "win_compat.hpp"
#endif

namespace hf {

struct ServeCliOptions {
    std::string model_dir;
    EngineRuntimeConfig ecfg;
    ServerConfig scfg;
    bool show_help = false;
    bool show_version = false;
    std::vector<std::string> unknown_flags;

    // User-selectable optimization & PHOTON path overrides (CLI flags take precedence over env vars)
    std::string prefill_profile;        // "", "default", "lossless", "photon-dsa", "photon-dsa-fast"
    int prefill_chunk = 0;              // 0 = unset; else 512..2048
    int exl3_cublas_mode = -1;          // -1 = unset; 0=native trellis, 1=fp16 cublas, 2=fp16+wht, 3=bit-exact fp32 lossless
    int moe_fused_gather = -1;          // -1 = unset; 0/1
    int moe_tile_m = 0;                 // 0 = unset; 16/32/64
    int photon_dsa = -1;                // -1 = unset; 0/1
    int photon_dsa_min_tail = -1;       // -1 = unset; >= 0
    int photon_dsa_budget = -1;         // -1 = unset; >= 0
    int photon_dsa_turn_budget = -1;    // -1 = unset; >= 0
    int photon_dsa_max_coh = -1;        // -1 = unset; >= 1
    float photon_comp_bias = -1.0f;     // <0 = unset; >= 0.0
    int photon_v4_mask = -1;            // -1 = unset; 0/1
    int photon_dsa_debug = -1;          // -1 = unset; 0/1
    bool vram_arena_explicit = false;
    bool photon_threshold_explicit = false;

    // Qwen4Exp (Qwen3.8-Flash-Next) tuning & speculative drafter flags
    float moe_tail_skip = 0.0f;         // 0.0 = 100% lossless; e.g. 0.06 skips cold VRAM misses with weight < 0.06
    std::string hc_quant = "q8";        // "q8" (default, lossless), "q4" (-300 MiB opt-in), "bf16"
    std::string draft_model_path;       // Optional compact GGUF draft model for speculative decoding
    std::string mmproj_path;            // Optional GGUF multimodal vision projector (mmproj-*.gguf)
    int photon_compress = 0;            // 0 = default (4); 2, 4, or 8 for Qwen4Exp Post-L2 PHOTON

    // NemoChonk runtime conditional decensoring & expert cache persistence
    std::string decensor_map_path;
    float decensor_strength = 1.0f;
    float decensor_think_strength = -1.0f;
    float decensor_answer_strength = -1.0f;
    float decensor_threshold_scale = 1.0f;
    std::string hot_file;               // --hot-file: persist & preload Tier-0 hot MoE experts
    std::string mslot_cache;            // --mslot-cache: .mslot hashed GPU-arena fast-boot file or dir
    std::string runtime_lora_spec;      // --lora-runtime name=dir[:scale][:phase=all|think|answer],... (repeatable)
    std::string lora_slot0_spec;        // --lora-slot0 dir[:scale] (OPSDC always-on reversible alpha0 in [0.0, 1.15])
    std::string lora_slot1_spec;        // --lora-slot1 dir[:scale] (Living Core delta_t always-on)
    std::string opdiag_slot0_spec;      // --opdiag-slot0 path[:scale] (EXL3 scale-shadow delta safetensors)
    std::string opdiag_slot1_spec;      // --opdiag-slot1 path[:scale] (EXL3 scale-shadow delta safetensors)
    std::string opdiag_slot2_spec;      // --opdiag-slot2 path[:scale] (EXL3 scale-shadow delta safetensors)
    std::string pinned_lora;            // --lora-pinned <name>: untagged requests inherit this adapter
    int dsa_kv_host = -1;               // --dsa-kv-host / --no-dsa-kv-host: -1 = unset (auto)
    bool prefix_ring_gib_explicit = false;
    bool no_web_ui_explicit = false;
    bool studio_url_explicit = false;

    // PolyStrata draft-head upgrades (MTP + DFlash-2); all opt-in, target verify untouched.
    std::string draft_vocab_file;       // --draft-vocab-file: curated draft rows (raw int32 IDs)
    int draft_head_q4 = -1;             // --draft-head-q4 / --no-draft-head-q4: -1 = unset
    int draft_head_q4_rows = 0;         // --draft-head-q4-rows: 0 = unset (registry default)
    int verify_k_max = 0;               // --verify-k-max: 0 = auto (NEFON_VERIFY_K_MAX or mtp_draft_k); 1..6
    bool dump_settings = false;         // --dump-settings: print the NEFON_* registry JSON and exit
    bool preflight_doctor = false;      // --preflight-doctor: run CPU-only host preflight + 1M/4M/8M budget JSON and exit
    bool clm_spec_explicit = false;     // tracks whether --clm-spec or --no-clm-spec was explicitly passed
    bool living_core_dir_explicit = false;
    bool living_core_readonly_explicit = false;
};

inline void apply_serve_cli_env(const ServeCliOptions& opt) {
    auto set_i = [](const char* k, int v) {
        std::string s = std::to_string(v);
        if (hf::env::is_legacy_name(k)) hf::env::set(k, s.c_str());
        else setenv(k, s.c_str(), 1);
    };
    auto set_f = [](const char* k, float v) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.4g", static_cast<double>(v));
        if (hf::env::is_legacy_name(k)) hf::env::set(k, buf);
        else setenv(k, buf, 1);
    };

    // 1. Apply high-level profile presets first (explicit individual flags override these below)
    if (opt.prefill_profile == "default") {
        setenv("HF_PREFILL_CHUNK", "1024", 1);
        setenv("HF_EXL3_CUBLAS", "0", 1);
        setenv("HF_MOE_FUSED_GATHER", "0", 1);
        setenv("HF_PHOTON_DSA", "0", 1);
        hf::env::unset("NEFON_INK2_PHOTON");
    } else if (opt.prefill_profile == "lossless") {
        setenv("HF_PREFILL_CHUNK", "2048", 1);
        setenv("HF_EXL3_CUBLAS", "3", 1);
#if !defined(NEFON_USE_HIP)
        setenv("HF_MOE_TILE_M", "32", 1);
#endif
        setenv("HF_MOE_FUSED_GATHER", "1", 1);
        hf::env::unset("NEFON_INK2_PHOTON");
    } else if (opt.prefill_profile == "photon") {
        hf::env::set("NEFON_INK2_PHOTON", "1");
    } else if (opt.prefill_profile == "photon-dsa") {
        setenv("HF_PREFILL_CHUNK", "2048", 1);
        setenv("HF_EXL3_CUBLAS", "3", 1);
#if !defined(NEFON_USE_HIP)
        setenv("HF_MOE_TILE_M", "32", 1);
#endif
        setenv("HF_MOE_FUSED_GATHER", "1", 1);
        setenv("HF_PHOTON_DSA", "1", 1);
        hf::env::set("NEFON_INK2_PHOTON", "1");
    } else if (opt.prefill_profile == "photon-dsa-fast") {
        setenv("HF_PREFILL_CHUNK", "2048", 1);
        setenv("HF_EXL3_CUBLAS", "3", 1);
#if !defined(NEFON_USE_HIP)
        setenv("HF_MOE_TILE_M", "32", 1);
#endif
        setenv("HF_MOE_FUSED_GATHER", "1", 1);
        setenv("HF_PHOTON_DSA", "1", 1);
        setenv("HF_PHOTON_DSA_MIN_TAIL", "12288", 1);
        setenv("HF_PHOTON_DSA_BUDGET", "72", 1);
        setenv("HF_PHOTON_DSA_TURN_BUDGET", "72", 1);
        setenv("HF_PHOTON_DSA_MAX_COH", "2", 1);
        setenv("HF_PHOTON_COMP_BIAS", "2.0", 1);
        hf::env::set("NEFON_INK2_PHOTON", "1");
    }
    if (opt.photon_threshold_explicit) {
        set_i("NEFON_INK2_PHOTON_THRESHOLD", opt.ecfg.photon_threshold);
    }

    // 2. Apply explicit individual CLI overrides
    if (opt.prefill_chunk > 0)          set_i("HF_PREFILL_CHUNK", opt.prefill_chunk);
    if (opt.exl3_cublas_mode >= 0) {
        set_i("HF_EXL3_CUBLAS", opt.exl3_cublas_mode);
        setenv("HF_EXL3_CUBLAS_EXPLICIT", "1", 1);
    }
    if (opt.moe_fused_gather >= 0)      set_i("HF_MOE_FUSED_GATHER", opt.moe_fused_gather);
    if (opt.moe_tile_m > 0)             set_i("HF_MOE_TILE_M", opt.moe_tile_m);
    if (opt.photon_dsa >= 0)            set_i("HF_PHOTON_DSA", opt.photon_dsa);
    if (opt.photon_dsa_min_tail >= 0)   set_i("HF_PHOTON_DSA_MIN_TAIL", opt.photon_dsa_min_tail);
    if (opt.photon_dsa_budget >= 0)     set_i("HF_PHOTON_DSA_BUDGET", opt.photon_dsa_budget);
    if (opt.photon_dsa_turn_budget >= 0) set_i("HF_PHOTON_DSA_TURN_BUDGET", opt.photon_dsa_turn_budget);
    if (opt.photon_dsa_max_coh >= 0)    set_i("HF_PHOTON_DSA_MAX_COH", opt.photon_dsa_max_coh);
    if (opt.photon_comp_bias >= 0.0f)   set_f("HF_PHOTON_COMP_BIAS", opt.photon_comp_bias);
    if (opt.photon_v4_mask >= 0)        set_i("HF_PHOTON_V4_MASK", opt.photon_v4_mask);
    if (opt.photon_dsa_debug > 0)       setenv("HF_PHOTON_DSA_DEBUG", "1", 1);
    else if (opt.photon_dsa_debug == 0) unsetenv("HF_PHOTON_DSA_DEBUG");
    if (!opt.ecfg.kv_cache_mode.empty() && opt.ecfg.kv_cache_mode != "int8") {
        hf::env::set("NEFON_KV_CACHE", opt.ecfg.kv_cache_mode.c_str());
    }

    // 3. PolyStrata draft-head upgrades (curated draft vocabulary + compact Q4_0 head).
    if (!opt.draft_vocab_file.empty()) {
        hf::env::set("NEFON_DRAFT_VOCAB_FILE", opt.draft_vocab_file.c_str());
    }
    if (opt.draft_head_q4 >= 0)         set_i("NEFON_DRAFT_HEAD_Q4", opt.draft_head_q4);
    if (opt.draft_head_q4_rows > 0)     set_i("NEFON_DRAFT_HEAD_Q4_ROWS", opt.draft_head_q4_rows);
    if (!opt.hot_file.empty()) {
        hf::env::set("NEFON_NEMOCHONK_HOT_FILE", opt.hot_file.c_str());
    }
    if (!opt.mslot_cache.empty()) {
        hf::env::set("NEFON_MSLOT_CACHE", opt.mslot_cache.c_str());
    }
    if (!opt.runtime_lora_spec.empty()) {
        hf::env::set("NEFON_NEMOCHONK_LORA_RUNTIME", opt.runtime_lora_spec.c_str());
    }
    if (!opt.lora_slot0_spec.empty()) {
        hf::env::set("NEFON_LORA_SLOT0", opt.lora_slot0_spec.c_str());
    }
    if (!opt.lora_slot1_spec.empty()) {
        hf::env::set("NEFON_LORA_SLOT1", opt.lora_slot1_spec.c_str());
    }
    if (!opt.opdiag_slot0_spec.empty()) {
        hf::env::set("NEFON_OPDIAG_SLOT0", opt.opdiag_slot0_spec.c_str());
    }
    if (!opt.opdiag_slot1_spec.empty()) {
        hf::env::set("NEFON_OPDIAG_SLOT1", opt.opdiag_slot1_spec.c_str());
    }
    if (!opt.opdiag_slot2_spec.empty()) {
        hf::env::set("NEFON_OPDIAG_SLOT2", opt.opdiag_slot2_spec.c_str());
    }
    if (opt.no_web_ui_explicit) {
        set_i("NEFON_NO_WEB_UI", opt.scfg.no_web_ui ? 1 : 0);
    }
    if (opt.studio_url_explicit && !opt.scfg.studio_url.empty()) {
        hf::env::set("NEFON_STUDIO_URL", opt.scfg.studio_url.c_str());
    }
    if (!opt.pinned_lora.empty()) {
        hf::env::set("NEFON_LORA_PINNED", opt.pinned_lora.c_str());
    }
    if (opt.dsa_kv_host >= 0) {
        set_i("NEFON_NEMOCHONK_KV_HOST", opt.dsa_kv_host);
    }
    if (opt.living_core_dir_explicit && !opt.scfg.living_core_dir.empty()) {
        hf::env::set("NEFON_LIVING_CORE_DIR", opt.scfg.living_core_dir.c_str());
    }
    if (opt.living_core_readonly_explicit) {
        set_i("NEFON_LIVING_CORE_READONLY", opt.scfg.living_core_readonly ? 1 : 0);
    }
}

inline ServeCliOptions parse_serve_cli(int argc, const char* const* argv) {
    ServeCliOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--version") {
            opt.show_version = true;
            return opt;
        }
        else if (a == "--model" || a == "-m") opt.model_dir = next();
        else if (a == "--host") opt.scfg.host = next();
        else if (a == "--port") opt.scfg.port = std::stoi(next());
        else if (a == "--model-id") opt.scfg.model_id = next();
        else if (a == "--device") { int d = std::stoi(next()); opt.ecfg.device_id = d; opt.scfg.device_id = d; }
        else if (a == "--no-prefix-ring") opt.ecfg.alloc_prefix_ring = false;
        else if (a == "--prefix-ring-gib") {
            opt.ecfg.prefix_ring_gib = static_cast<size_t>(std::stoull(next()));
            opt.prefix_ring_gib_explicit = true;
        }
        else if (a == "--prefix-ring-file") { opt.ecfg.prefix_ring_file = next(); opt.ecfg.alloc_prefix_ring = true; }
        else if (a == "--mmap-ngram") opt.ecfg.mmap_ngram = true;
        else if (a == "--prefix-kv-pct") {
            int pct = std::stoi(next());
            if (pct < 50 || pct > 92) throw std::invalid_argument("--prefix-kv-pct must be in [50, 92]");
            opt.ecfg.prefix_kv_pct = pct;
        }
        else if (a == "--prefix-spill-dir") opt.ecfg.prefix_spill_dir = next();
        else if (a == "--prefix-spill-gib") {
            size_t gib = static_cast<size_t>(std::stoull(next()));
            if (gib < 1) throw std::invalid_argument("--prefix-spill-gib must be >= 1");
            opt.ecfg.prefix_spill_gib = gib;
        }
        // --ssd-kv-dir / --ssd-kv-gib are the 3-tier research names of the L3 spillover (same mechanism).
        else if (a == "--ssd-kv-dir") opt.ecfg.prefix_spill_dir = next();
        else if (a == "--ssd-kv-gib") {
            size_t gib = static_cast<size_t>(std::stoull(next()));
            if (gib < 1) throw std::invalid_argument("--ssd-kv-gib must be >= 1");
            opt.ecfg.prefix_spill_gib = gib;
        }
        else if (a == "--tier2-kv") opt.ecfg.alloc_tier2_cold_kv = true;
        else if (a == "--tier2-max-tokens") opt.ecfg.tier2_max_tokens = std::stoi(next());
        else if (a == "--t2-cache-blks") opt.ecfg.t2_cache_blks = std::stoi(next());
        else if (a == "--t2-idx-fp16") { opt.ecfg.t2_idx_int8 = false; opt.ecfg.t2_idx_explicit = true; }
        else if (a == "--t2-idx-int8") { opt.ecfg.t2_idx_int8 = true; opt.ecfg.t2_idx_explicit = true; }
        else if (a == "--min-vram") opt.ecfg.min_vram = true;
        else if (a == "--mtp") opt.ecfg.load_mtp = true;
        // Multi-slot batch-MTP speculative lane (needs --mtp; MEGASLOT_BATCH_MTP=1, legacy NEFON_BATCH_MTP=1).
        else if (a == "--batch-mtp") { opt.ecfg.batch_mtp = true; hf::env::set("NEFON_BATCH_MTP", "1"); }
        else if (a == "--dfly2") { opt.ecfg.load_dfly2 = true; opt.ecfg.dfly2_path = next(); }
        else if (a == "--dflash2") { opt.ecfg.load_dflash2 = true; opt.ecfg.dflash2_path = next(); }
        else if (a == "--draft-k") { opt.ecfg.dfly2_draft_k = std::stoi(next()); opt.ecfg.dfly2_draft_k_explicit = true; }
        else if (a == "--verify-k-max") {
            int vk = std::stoi(next());
            if (vk < 1 || vk > 6) throw std::invalid_argument("--verify-k-max must be in [1, 6]");
            opt.verify_k_max = vk;
        }
        else if (a == "--no-ngram-draft") { opt.ecfg.ngram_draft = false; opt.scfg.ngram_draft = false; }
        else if (a == "--photon") { opt.ecfg.load_photon = true; opt.ecfg.photon_path = next(); }
        else if (a == "--lora") opt.ecfg.lora_dir = next();
        else if (a == "--lora-runtime") {
            const std::string spec = next();
            if (!spec.empty()) {
                if (!opt.runtime_lora_spec.empty()) opt.runtime_lora_spec.push_back(',');
                opt.runtime_lora_spec += spec;
            }
        }
        else if (a == "--lora-slot0") {
            opt.lora_slot0_spec = next();
        }
        else if (a == "--lora-slot1") {
            opt.lora_slot1_spec = next();
        }
        else if (a == "--opdiag-slot0") {
            opt.opdiag_slot0_spec = next();
        }
        else if (a == "--opdiag-slot1") {
            opt.opdiag_slot1_spec = next();
        }
        else if (a == "--opdiag-slot2") {
            opt.opdiag_slot2_spec = next();
        }
        else if (a == "--no-web-ui") {
            opt.scfg.no_web_ui = true;
            opt.no_web_ui_explicit = true;
        }
        else if (a == "--studio-url") {
            opt.scfg.studio_url = next();
            opt.studio_url_explicit = true;
        }
        else if (a == "--lora-pinned") {
            opt.pinned_lora = next();
            opt.scfg.pinned_lora = opt.pinned_lora;
        }
        else if (a == "--lora-scale") {
            float sc = std::stof(next());
            if (!(sc >= 0.0f && sc <= 8.0f)) throw std::invalid_argument("--lora-scale must be in [0.0, 8.0]");
            opt.ecfg.lora_scale = sc;
        }
        else if (a == "--photon-threshold") {
            int thr = std::stoi(next());
            if (thr < 1) throw std::invalid_argument("--photon-threshold must be >= 1");
            opt.ecfg.photon_threshold = thr;
            opt.photon_threshold_explicit = true;
        }
        else if (a == "--photon-front-exact") opt.ecfg.photon_front_exact = std::stoi(next());
        else if (a == "--photon-lazy-bursts") {
            int lb = std::stoi(next());
            if (lb < 0) throw std::invalid_argument("--photon-lazy-bursts must be >= 0");
            opt.ecfg.photon_lazy_bursts = lb;
        }
        else if (a == "--photon-lazy-tiles") {
            int lt = std::stoi(next());
            if (lt < 1) throw std::invalid_argument("--photon-lazy-tiles must be >= 1");
            opt.ecfg.photon_lazy_tiles = lt;
        }
        else if (a == "--photon-mode-b") opt.ecfg.photon_mode_b = true;
        else if (a == "--photon-c") {
            int pc = std::stoi(next());
            if (pc != 2 && pc != 4 && pc != 8) {
                throw std::invalid_argument("--photon-c must be 2, 4, or 8");
            }
            opt.photon_compress = pc;
        }
        else if (a == "--prefill-profile") {
            std::string p = next();
            if (p != "default" && p != "lossless" && p != "photon" && p != "photon-dsa" && p != "photon-dsa-fast") {
                throw std::invalid_argument("--prefill-profile must be one of: default, lossless, photon, photon-dsa, photon-dsa-fast");
            }
            opt.prefill_profile = p;
        }
        else if (a == "--prefill-chunk") {
            int ch = std::stoi(next());
            if (ch < 64 || ch > 4096) throw std::invalid_argument("--prefill-chunk must be in [64, 4096]");
            opt.prefill_chunk = ch;
            opt.ecfg.max_prefill_chunk = ch;
        }
        else if (a == "--exl3-cublas") {
            int m = std::stoi(next());
            if (m < 0 || m > 3) throw std::invalid_argument("--exl3-cublas must be 0..3");
            opt.exl3_cublas_mode = m;
        }
        else if (a == "--moe-fused-gather") opt.moe_fused_gather = 1;
        else if (a == "--no-moe-fused-gather") opt.moe_fused_gather = 0;
        else if (a == "--moe-tile-m") {
            int tm = std::stoi(next());
            if (tm != 16 && tm != 32 && tm != 64) throw std::invalid_argument("--moe-tile-m must be 16, 32, or 64");
            opt.moe_tile_m = tm;
        }
        else if (a == "--photon-dsa") opt.photon_dsa = 1;
        else if (a == "--no-photon-dsa") opt.photon_dsa = 0;
        else if (a == "--photon-dsa-min-tail") {
            int mt = std::stoi(next());
            if (mt < 0) throw std::invalid_argument("--photon-dsa-min-tail must be >= 0");
            opt.photon_dsa_min_tail = mt;
        }
        else if (a == "--photon-dsa-budget") {
            int b = std::stoi(next());
            if (b < 0) throw std::invalid_argument("--photon-dsa-budget must be >= 0");
            opt.photon_dsa_budget = b;
        }
        else if (a == "--photon-dsa-turn-budget") {
            int tb = std::stoi(next());
            if (tb < 0) throw std::invalid_argument("--photon-dsa-turn-budget must be >= 0");
            opt.photon_dsa_turn_budget = tb;
        }
        else if (a == "--photon-dsa-max-coh") {
            int mc = std::stoi(next());
            if (mc < 1) throw std::invalid_argument("--photon-dsa-max-coh must be >= 1");
            opt.photon_dsa_max_coh = mc;
        }
        else if (a == "--photon-comp-bias") {
            float cb = std::stof(next());
            if (cb < 0.0f) throw std::invalid_argument("--photon-comp-bias must be >= 0");
            opt.photon_comp_bias = cb;
        }
        else if (a == "--photon-v4-mask") opt.photon_v4_mask = 1;
        else if (a == "--no-photon-v4-mask") opt.photon_v4_mask = 0;
        else if (a == "--photon-dsa-debug") opt.photon_dsa_debug = 1;
        else if (a == "--vram-kv-cap") opt.ecfg.vram_kv_cap_override = std::stoi(next());
        else if (a == "--vram-arena-mib") {
            size_t mib = static_cast<size_t>(std::stoull(next()));
            if (mib == 0) throw std::invalid_argument("--vram-arena-mib must be > 0");
            opt.ecfg.vram_arena_mib = mib;
            opt.ecfg.vram_arena_explicit = true;
            opt.vram_arena_explicit = true;  // keep ServeCliOptions flag in sync for main_serve.cpp arena sizing
        }
        else if (a == "--moe-ram-gib") opt.ecfg.moe_ram_gib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--moe-tail-skip") {
            float ts = std::stof(next());
            if (!(ts >= 0.0f) || ts > 0.5f) throw std::invalid_argument("--moe-tail-skip must be in [0.0, 0.5]");
            opt.moe_tail_skip = ts;
        }
        else if (a == "--hc-quant") {
            std::string q = next();
            if (q != "q8" && q != "q4" && q != "bf16") {
                throw std::invalid_argument("--hc-quant must be one of: q8, q4, bf16");
            }
            opt.hc_quant = q;
        }
        else if (a == "--draft-model") opt.draft_model_path = next();
        else if (a == "--draft-vocab-file") opt.draft_vocab_file = next();
        else if (a == "--draft-head-q4") opt.draft_head_q4 = 1;
        else if (a == "--no-draft-head-q4") opt.draft_head_q4 = 0;
        else if (a == "--draft-head-q4-rows") {
            int n = std::stoi(next());
            if (n < 1024) throw std::invalid_argument("--draft-head-q4-rows must be >= 1024");
            opt.draft_head_q4_rows = n;
        }
        else if (a == "--dump-settings") opt.dump_settings = true;
        else if (a == "--preflight-doctor") opt.preflight_doctor = true;
        else if (a == "--mmproj") opt.mmproj_path = next();
        else if (a == "--max-context") opt.scfg.max_context_override = std::stoi(next());
        else if (a == "--default-max-tokens") {
            int dmt = std::stoi(next());
            if (dmt < 1) throw std::invalid_argument("--default-max-tokens must be >= 1");
            opt.scfg.default_max_tokens = dmt;
            if (opt.scfg.cap_max_tokens < dmt) opt.scfg.cap_max_tokens = dmt;
        }
        else if (a == "--cap-max-tokens") {
            int cap = std::stoi(next());
            if (cap < 1) throw std::invalid_argument("--cap-max-tokens must be >= 1");
            opt.scfg.cap_max_tokens = cap;
        }
        else if (a == "--think-budget") opt.scfg.think_budget = std::stoi(next());
        else if (a == "--think-budget-from-effort") opt.scfg.think_budget_from_effort = true;
        else if (a == "--nowait-bias") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 20.0f) throw std::invalid_argument("--nowait-bias must be in [0.0, 20.0]");
            opt.scfg.nowait_bias = f;
        }
        else if (a == "--think-close-ramp") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 20.0f) throw std::invalid_argument("--think-close-ramp must be in [0.0, 20.0]");
            opt.scfg.think_close_ramp = f;
        }
        else if (a == "--mtp-think-exit-prob") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 1.0f) throw std::invalid_argument("--mtp-think-exit-prob must be in [0.0, 1.0]");
            opt.scfg.mtp_think_exit_prob = f;
        }
        else if (a == "--entropy-think-exit") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 2.0f) throw std::invalid_argument("--entropy-think-exit must be in [0.0, 2.0]");
            opt.scfg.entropy_think_exit = f;
        }
        else if (a == "--think-exit-min-tokens") {
            int n = std::stoi(next());
            if (n < 0) throw std::invalid_argument("--think-exit-min-tokens must be >= 0");
            opt.scfg.think_exit_min_tokens = n;
        }
        else if (a == "--entropy-think-exit-steps") {
            int n = std::stoi(next());
            if (n < 1) throw std::invalid_argument("--entropy-think-exit-steps must be >= 1");
            opt.scfg.entropy_think_exit_steps = n;
        }
        else if (a == "--no-vision") opt.scfg.vision_enabled = false;
        else if (a == "--vision-max-attachments") {
            int n = std::stoi(next());
            if (n < 1) throw std::invalid_argument("--vision-max-attachments must be >= 1");
            opt.scfg.vision_max_attachments = n;
        }
        else if (a == "--vision-max-pixels") {
            long long n = std::stoll(next());
            if (n < 1024 || n > 16777216) throw std::invalid_argument("--vision-max-pixels must be in [1024, 16777216]");
            opt.scfg.vision_max_pixels = n;
        }
        else if (a == "--vision-min-pixels") {
            long long n = std::stoll(next());
            if (n < 1024 || n > 16777216) throw std::invalid_argument("--vision-min-pixels must be in [1024, 16777216]");
            opt.scfg.vision_min_pixels = n;
        }
        else if (a == "--vision-video-side") {
            int n = std::stoi(next());
            if (n < 128 || n > 4096) throw std::invalid_argument("--vision-video-side must be in [128, 4096]");
            opt.scfg.vision_video_side = n;
        }
        else if (a == "--vision-video-fps") {
            double f = std::stod(next());
            if (!(f >= 0.0) || f > 60.0) throw std::invalid_argument("--vision-video-fps must be in [0, 60]");
            opt.scfg.vision_video_fps = f;
        }
        else if (a == "--vision-allow-http") opt.scfg.vision_allow_http = true;
        else if (a == "--vision-allow-local-files") opt.scfg.vision_allow_local_files = true;
        else if (a == "--web-tools") { opt.scfg.web_fetch_enabled = true; opt.scfg.web_search_enabled = true; }
        else if (a == "--no-web-tools") { opt.scfg.web_fetch_enabled = false; opt.scfg.web_search_enabled = false; }
        else if (a == "--web-search") opt.scfg.web_search_enabled = true;
        else if (a == "--no-web-search") opt.scfg.web_search_enabled = false;
        else if (a == "--session-resume") opt.ecfg.session_resume = true;
        else if (a == "--memory-dir") opt.scfg.memory_dir = next();
        else if (a == "--memory-acl") opt.scfg.memory_acl = next();
        else if (a == "--memory-acl-strict-chat") opt.scfg.memory_acl_strict_chat = true;
        else if (a == "--living-core-dir") {
            opt.scfg.living_core_dir = next();
            opt.living_core_dir_explicit = true;
        }
        else if (a == "--living-core-readonly") {
            opt.scfg.living_core_readonly = true;
            opt.living_core_readonly_explicit = true;
        }
        else if (a == "--gpu-telemetry-file") {
            opt.scfg.gpu_telemetry_file = next();
        }
        else if (a == "--max-batch") {
            int mb = std::stoi(next());
            if (mb < 1 || mb > 8) throw std::invalid_argument("--max-batch must be in [1, 8]");
            opt.ecfg.max_batch_slots = mb;
        }
        else if (a == "--kv-cache") {
            std::string v = next();
            if (v != "int8" && v != "kvarn-k4v2" && v != "kvarn_k4v2_g128" && v != "k4v2" &&
                v != "kvarn-k4v4" && v != "kvarn_k4v4_g128" && v != "k4v4") {
                throw std::invalid_argument("--kv-cache must be int8, kvarn-k4v2, or kvarn-k4v4");
            }
            opt.ecfg.kv_cache_mode = v;
        }
        else if (a == "--decensor") opt.decensor_map_path = next();
        else if (a == "--decensor-strength") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 10.0f) throw std::invalid_argument("--decensor-strength must be in [0.0, 10.0]");
            opt.decensor_strength = f;
        }
        else if (a == "--decensor-think-strength") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 10.0f) throw std::invalid_argument("--decensor-think-strength must be in [0.0, 10.0]");
            opt.decensor_think_strength = f;
        }
        else if (a == "--decensor-answer-strength") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 10.0f) throw std::invalid_argument("--decensor-answer-strength must be in [0.0, 10.0]");
            opt.decensor_answer_strength = f;
        }
        else if (a == "--decensor-threshold-scale") {
            float f = std::stof(next());
            if (!(f >= 0.0f) || f > 10.0f) throw std::invalid_argument("--decensor-threshold-scale must be in [0.0, 10.0]");
            opt.decensor_threshold_scale = f;
        }
        else if (a == "--hot-file") opt.hot_file = next();
        else if (a == "--mslot-cache") opt.mslot_cache = next();
        else if (a == "--dsa-kv-host") opt.dsa_kv_host = 1;
        else if (a == "--no-dsa-kv-host") opt.dsa_kv_host = 0;
        else if (a == "--clm-path") opt.scfg.clm_path = next();
        else if (a == "--clm-cold-path") opt.scfg.clm_cold_path = next();
        else if (a == "--clm-spec") { opt.scfg.clm_spec_enabled = true; opt.clm_spec_explicit = true; }
        else if (a == "--no-clm-spec") { opt.scfg.clm_spec_enabled = false; opt.clm_spec_explicit = true; }
        else if (a == "--clm-residual") opt.scfg.clm_residual_enabled = true;
        else if (a == "--help" || a == "-h") {
            opt.show_help = true;
            return opt;
        }
        else {
            opt.unknown_flags.push_back(a);
        }
    }
    // Opt-in --min-vram preset: activates minimal-VRAM 500K context mode (Tier-2 DRAM + INT8 idx + tight arena)
    // without changing any defaults when --min-vram is NOT passed.
    if (opt.ecfg.min_vram) {
        opt.ecfg.alloc_tier2_cold_kv = true;
        if (!opt.ecfg.t2_idx_explicit) opt.ecfg.t2_idx_int8 = true;
        if (opt.ecfg.tier2_max_tokens <= 0) opt.ecfg.tier2_max_tokens = 512000;
        if (opt.ecfg.vram_kv_cap_override <= 0) opt.ecfg.vram_kv_cap_override = 2048;
        if (opt.ecfg.t2_cache_blks < 0) opt.ecfg.t2_cache_blks = 12288;
    }
    if (!opt.clm_spec_explicit) {
        opt.scfg.clm_spec_enabled = (!opt.scfg.clm_path.empty() || !opt.scfg.clm_cold_path.empty());
    }
    if (!opt.living_core_dir_explicit) {
        if (const char* lcd = hf::env::get("NEFON_LIVING_CORE_DIR"); lcd && lcd[0] != '\0') {
            opt.scfg.living_core_dir = lcd;
        }
    }
    if (!opt.living_core_readonly_explicit) {
        if (const char* lcr = hf::env::get("NEFON_LIVING_CORE_READONLY"); lcr && lcr[0] != '\0') {
            opt.scfg.living_core_readonly = (std::string(lcr) == "1" || std::string(lcr) == "true" ||
                                             std::string(lcr) == "on" || std::string(lcr) == "yes");
        }
    }
    if (opt.lora_slot0_spec.empty()) {
        if (const char* s0 = hf::env::get("NEFON_LORA_SLOT0"); s0 && s0[0] != '\0') {
            opt.lora_slot0_spec = s0;
        }
    }
    if (opt.lora_slot1_spec.empty()) {
        if (const char* s1 = hf::env::get("NEFON_LORA_SLOT1"); s1 && s1[0] != '\0') {
            opt.lora_slot1_spec = s1;
        }
    }
    if (opt.opdiag_slot0_spec.empty()) {
        if (const char* od0 = hf::env::get("NEFON_OPDIAG_SLOT0"); od0 && od0[0] != '\0') {
            opt.opdiag_slot0_spec = od0;
        }
    }
    if (opt.opdiag_slot1_spec.empty()) {
        if (const char* od1 = hf::env::get("NEFON_OPDIAG_SLOT1"); od1 && od1[0] != '\0') {
            opt.opdiag_slot1_spec = od1;
        }
    }
    if (opt.opdiag_slot2_spec.empty()) {
        if (const char* od2 = hf::env::get("NEFON_OPDIAG_SLOT2"); od2 && od2[0] != '\0') {
            opt.opdiag_slot2_spec = od2;
        }
    }
    if (!opt.no_web_ui_explicit) {
        if (const char* nw = hf::env::get("NEFON_NO_WEB_UI"); nw && nw[0] != '\0') {
            opt.scfg.no_web_ui = (std::string(nw) == "1" || std::string(nw) == "true" ||
                                  std::string(nw) == "on" || std::string(nw) == "yes");
        }
    }
    if (!opt.studio_url_explicit) {
        if (const char* su = hf::env::get("NEFON_STUDIO_URL"); su && su[0] != '\0') {
            opt.scfg.studio_url = su;
        }
    }
    if (opt.pinned_lora.empty()) {
        if (const char* lp = hf::env::get("NEFON_LORA_PINNED"); lp && lp[0] != '\0') {
            opt.pinned_lora = lp;
            opt.scfg.pinned_lora = lp;
        }
    }
    if (opt.scfg.gpu_telemetry_file.empty()) {
        if (const char* gtf = hf::env::get("NEFON_GPU_TELEMETRY_FILE"); gtf && gtf[0] != '\0') {
            opt.scfg.gpu_telemetry_file = gtf;
        }
    }
    opt.scfg.photon_threshold = opt.ecfg.photon_threshold;
    if (opt.scfg.vision_min_pixels > opt.scfg.vision_max_pixels)
        throw std::invalid_argument("--vision-min-pixels must not exceed --vision-max-pixels");
    if (!opt.ecfg.prefix_ring_file.empty() && !opt.ecfg.prefix_spill_dir.empty())
        throw std::invalid_argument("--prefix-ring-file and --prefix-spill-dir are mutually exclusive");
    return opt;
}

inline void print_serve_usage() {
    std::printf("Usage: megaslot-serve --model <dir> [--host 127.0.0.1] [--port 8902] "
                "[--model-id <name>] [--device 0] [--vram-arena-mib 24256] "
                "[--no-prefix-ring] [--prefix-ring-gib 24] [--prefix-ring-file <path>] [--prefix-kv-pct 67] "
                "[--prefix-spill-dir <path>] [--prefix-spill-gib 64] [--mmap-ngram] "
                "[--tier2-kv] [--tier2-max-tokens <tok>] [--t2-cache-blks <N>] [--t2-idx-int8|--t2-idx-fp16] [--min-vram] "
                "[--ssd-kv-dir <path> (= --prefix-spill-dir)] [--ssd-kv-gib <N>] [--mtp] [--batch-mtp] [--no-ngram-draft] "
                "[--dfly2 <path.hfd>] [--dflash2 <dir>] [--draft-k 5] [--verify-k-max <1..6>] [--photon <path.hfp>] [--lora <dir>] [--lora-slot0 <dir[:scale]>] [--lora-slot1 <dir[:scale]>] [--opdiag-slot0 <path[:scale]>] [--opdiag-slot1 <path[:scale]>] [--opdiag-slot2 <path[:scale]>] [--lora-runtime <name=dir[:scale],...>] [--lora-pinned <name>] [--lora-scale 1.0] [--no-web-ui] [--studio-url <url>] "
                "[--photon-threshold 8192] [--photon-front-exact 512] [--photon-lazy-bursts <N>] [--photon-lazy-tiles <N>] [--photon-mode-b] "
                "[--prefill-profile <default|lossless|photon|photon-dsa|photon-dsa-fast>] "
                "[--prefill-chunk <N>] [--exl3-cublas <0..3>] [--moe-fused-gather|--no-moe-fused-gather] [--moe-tile-m <16|32|64>] "
                "[--photon-dsa|--no-photon-dsa] [--photon-dsa-min-tail <tok>] [--photon-dsa-budget <tiles>] "
                "[--photon-dsa-turn-budget <tiles>] [--photon-dsa-max-coh <N>] [--photon-comp-bias <float>] "
                "[--photon-v4-mask|--no-photon-v4-mask] [--photon-dsa-debug] "
                "[--vram-kv-cap <tok>] [--max-context <tok>] [--default-max-tokens 4096] "
                "[--kv-cache <int8|kvarn-k4v2|kvarn-k4v4>] [--max-batch <1..8>] [--moe-ram-gib <GiB>] "
                "[--hc-quant <q8|q4|bf16>] [--moe-tail-skip <float>] [--draft-model <path.gguf>] "
                "[--think-budget <tok>] [--think-budget-from-effort] [--nowait-bias <float>] [--think-close-ramp <float>] "
                "[--mtp-think-exit-prob <float>] [--entropy-think-exit <float>] [--think-exit-min-tokens <N>] [--entropy-think-exit-steps <N>] [--session-resume]\n"
                "       Runtime conditional decensoring (NemoChonk): [--decensor <map_dir_or_safetensors>] "
                "[--decensor-strength 1.0] [--decensor-think-strength <f>] [--decensor-answer-strength <f>] [--decensor-threshold-scale 1.0]\n"
                "       Expert cache persistence (NemoChonk): [--hot-file <path> (= MEGASLOT_NEMOCHONK_HOT_FILE)]\n"
                "       Fast GPU-arena boot cache (NemoChonk): [--mslot-cache <path_or_dir> (= MEGASLOT_MSLOT_CACHE)]\n"
                "       Long-context VRAM savings (NemoChonk): [--dsa-kv-host | --no-dsa-kv-host (= MEGASLOT_NEMOCHONK_KV_HOST)]\n"
                "       2-Tier .clm Sidecar (NemoChonk): [--clm-path <path>] [--clm-cold-path <path>] "
                "[--clm-spec | --no-clm-spec] [--clm-residual]\n"
                "       Draft LM-head (PolyStrata, opt-in; the exact target output.weight is never modified):\n"
                "       [--draft-vocab-file <draft_vocab.bin> (= MEGASLOT_DRAFT_VOCAB_FILE)] "
                "[--draft-head-q4 (= MEGASLOT_DRAFT_HEAD_Q4=1)] [--draft-head-q4-rows 106496]\n"
                "       [--dump-settings] prints the MEGASLOT_*/NEFON_* settings registry as JSON and exits\n"
                "       [--preflight-doctor] runs CPU-only host preflight + 1M/4M/8M budget JSON and exits (0=PASS/WARN, 2=FAIL)\n"
                "       Living Core & UI: [--living-core-dir <path> (= MEGASLOT_LIVING_CORE_DIR)] "
                "[--living-core-readonly (= MEGASLOT_LIVING_CORE_READONLY=1)] "
                "[--gpu-telemetry-file <path> (= MEGASLOT_GPU_TELEMETRY_FILE)]\n"
                "       Web UI tools (off by default): [--web-tools | --no-web-tools] [--web-search | --no-web-search]\n"
                "       Multimodal (image/video requests; inline base64 data URIs only by default):\n"
                "       [--no-vision] [--vision-max-attachments 16] [--vision-max-pixels 589824] [--vision-min-pixels 65536]\n"
                "       [--vision-video-side 448] [--vision-video-fps 2] [--vision-allow-http] [--vision-allow-local-files]\n\n"
                "       Images are resized with the checkpoint's smart_resize (sides are multiples of\n"
                "       32, pixel count within [--vision-min-pixels, --vision-max-pixels]); larger budgets read\n"
                "       smaller text but the CPU vision tower's cost grows with the pixel count.\n"
                "       Small images are scaled up to --vision-min-pixels (the checkpoint's floor, 256x256):\n"
                "       raise it (e.g. 230400 = 480x480, so a 448x448 scan gets 265 tokens instead of 196) when\n"
                "       small sharp text must be read; the tower's cost grows with the pixel count.\n"
                "       Videos are sampled at --vision-video-fps (0 = spread 16 frames over the clip),\n"
                "       at most 16 frames per clip; the vision tower cost grows with the frame count.\n");
}

} // namespace hf

#endif // !defined(NEFON_SERVE_CLI_PREFLIGHT_ONLY)
