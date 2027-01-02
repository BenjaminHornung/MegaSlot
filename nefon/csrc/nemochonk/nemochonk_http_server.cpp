#include "nemochonk_http_server.hpp"
#include "nemochonk_w137_c_exl3_single_m12.hpp"
#include "nemochonk_w138_d_v4_micro_collapse.hpp"
#include "nemochonk_w139_a_exl3_m12_residual.hpp"
#include "nemochonk_w140_b_w100_fused_w2.hpp"
#include "nemochonk_w140_d_exl3_fused_expand.hpp"
#include "nemochonk_w142_d_w100_moe_fusion.hpp"
#include "nemochonk_w142_e_exl3_mixed_and_noplan.hpp"
#include "nemochonk_w143_b_persistent_mega_moe.hpp"
#include "nemochonk_w143_f_exl3_m16_fused.hpp"
#include "nemochonk_w142_a_elastic12_draft.hpp" // Wave-144-B: canonical sorted Elastic-12 key count (/api/stats)
#include "nemochonk_w147_c_hawkes_blackwell_gov.hpp" // Wave-147-C: opt-in Hawkes + Blackwell 4D /api/stats telemetry (default OFF)
#include "nemochonk_w148_b_hmm_controller.hpp" // Wave-148-B: live W147-C hooks + opt-in H177B HMM telemetry (default OFF)
namespace hf::nemochonk {
uint64_t w140a_dsa_mqa_fused_calls() noexcept;
uint64_t w140a_dsa_mqa_fused_launches_saved() noexcept;
uint64_t w140a_dsa_mqa_fused_fallbacks() noexcept;
}
#include "nemochonk_lastkv_device.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_w118_think_hardclose.hpp"
#include "nemochonk_w120_pro7_prefix_skip_http.hpp" // Wave-120 B: HTTP reset_before_prefill <-> Pro VII prefix skip
#include "nemochonk_repo_kv_slab_5l_wiring.hpp" // Wave-120 C: 5L Repo-KV Slab live HTTP routes (NEFON_PRO7_REPO_KV_SLAB_5L, default OFF)
#include "nemochonk_repo_kv_slab_5l_ingest_http.hpp" // Wave-123 B: POST /api/repo_kv_slab_5l/ingest
#include "env_compat.hpp"
#include "nemochonk_w138_a_mtp_v4_occupancy.hpp"
#include "evict_planner.hpp"
#include "gaad_lite_drafter.hpp"
#include "nemochonk_2pass_prefill.hpp"
#include "nemochonk_tool_schema_index.hpp"
#include "nemochonk_adaptive_mtp_k.hpp"
#include "nemochonk_agspec_sam.hpp"
#include "nemochonk_dh16_tree2.hpp"
#include "nemochonk_grammar_spec_pack.hpp"
#include "nemochonk_hsr_outer_loop.hpp"
#include "nemochonk_mswf_xuc.hpp"
#include "m56_fast_path.hpp"
#include "nemochonk_ch_dsg_sam.hpp"
#include "nemochonk_schnellspur.hpp"
#include "nemochonk_1m_safety.hpp"
#include "server_helpers.hpp"
#include "nemochonk_omni_shm.hpp"   // Wave-56 Phase-A: typed media parts, media policy, media identity
#include "think_budget.hpp"
// W29-4: DeepConf-CB4 + Self-Certainty (TopKLogprobRowOut already defined via
// nemochonk_engine.hpp -> nemochonk_kernels.cuh; skip the host fallback copy).
#define NEMOCHONK_DEEPCONF_KERNELS_HEADER_INCLUDED 1
#include "nemochonk_deepconf.hpp"
#ifndef NEFON_VERSION
#define NEFON_VERSION "dev"
#endif
#define CPPHTTPLIB_TCP_NODELAY true
#include "httplib.h"
#include "json.hpp"
#include "web_tools.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <numeric>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hf {
namespace nemochonk {

namespace {

constexpr int kMaxSpecDraft = 16;

// Wave-148-B: opt-in live W147-C Hawkes + Blackwell hooks & H177B HMM telemetry (both default OFF).
inline bool w148b_hawkes_gov_enabled() noexcept {
    static const bool on = []() noexcept {
        const bool e = perf_audit::parse_bool_env(
            hf::env::get("NEFON_B4_HAWKES_BLACKWELL_GOV"));
        w148b::live_gov_observer().set_enabled(e);
        return e;
    }();
    return on;
}

inline bool w148b_hmm_ctl_enabled() noexcept {
    static const bool on = perf_audit::parse_bool_env(
        hf::env::get("NEFON_B4_HMM_JOINT_CONTROLLER"));
    return on;
}

inline uint8_t w148b_classify_msg_channel(const nlohmann::json& msgs) noexcept {
    if (!msgs.is_array() || msgs.empty()) return 0u;
    const auto& last = msgs.back();
    if (!last.is_object()) return 0u;
    const auto it = last.find("role");
    if (it != last.end() && it->is_string()) {
        const std::string& r = it->get_ref<const std::string&>();
        if (r == "tool" || r == "function") return 1u;
    }
    return 0u;
}

inline void w148b_observe_completion(double prefill_ms,
                                     double decode_ms,
                                     double batch_agg_tps,
                                     std::size_t gen_tokens,
                                     std::size_t prompt_tokens,
                                     std::size_t reused_tokens) noexcept {
    if (!w148b_hawkes_gov_enabled()) return;
    const double agg_tps = (batch_agg_tps > 0.0)
        ? batch_agg_tps
        : ((decode_ms > 0.0 && gen_tokens > 1)
               ? (static_cast<double>(gen_tokens - 1) / (decode_ms * 1e-3))
               : 0.0);
    const double hit_frac = (prompt_tokens > 0)
        ? (static_cast<double>(reused_tokens) / static_cast<double>(prompt_tokens))
        : 0.0;
    (void)w148b::live_gov_observer().observe_physical(
        prefill_ms, agg_tps, w148b::kNominalTJuncC, hit_frac);
}

// Wave-56 Phase-A / Wave-80 GAP-01/07: Anthropic media pre-scan. Runs BEFORE
// convert_anthropic_to_openai() so audio/video/V-JEPA/inputs_embeds can never be flattened away.
// When `allow_vision_images` is true (OpticPak vision loaded), base64/url `image` blocks pass
// through to convert_anthropic_to_openai() -> extract_openai_vision_images() without requiring
// NEFON_OMNI_ENABLE=1. Pure text bodies return false without allocating anything.
bool omni_anthropic_media_reject(
    const nlohmann::json& body,
    std::string* message,
    bool allow_vision_images = false) {
    omni::OmniMediaLog log;
    omni::omni_scan_anthropic_messages(body.value("messages", nlohmann::json::array()), &log);
    if (!log.has_media()) return false;
    if (allow_vision_images) {
        bool all_images = true;
        for (const auto& p : log.parts) {
            if (p.kind != omni::OmniPartKind::ImageData && p.kind != omni::OmniPartKind::ImageUrl) {
                all_images = false;
                break;
            }
        }
        if (all_images) return false;
    }
    const omni::OmniMediaDecision d = omni::omni_decide_media(log);
    if (d.verdict == omni::OmniMediaVerdict::Allow) return false;
    if (message) *message = d.message;
    return true;
}

// Wave-79/80: Native OpticPak 756x756 vision extraction, fast CPU header-only token planning,
// DDR5 LRU-first encode orchestration, and sentinel-split token splicing helpers.
// Zero allocations and zero JSON copies on pure-text requests.
struct OpticPakExtractedImages {
    bool has_images = false;
    std::string sentinel_prefix;
    std::vector<std::vector<uint8_t>> raw_images;
    nlohmann::json sanitized_json;
};

static std::string make_unique_vision_sentinel_prefix(const std::string& raw_body, uint64_t rid) {
    uint64_t salt = rid ^ (static_cast<uint64_t>(std::time(nullptr)) << 16);
    for (int attempt = 0; attempt < 64; ++attempt) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "\x1eNEFON_OPTICPAK_IMG_%016llx_",
                      static_cast<unsigned long long>(salt + static_cast<uint64_t>(attempt)));
        std::string cand(buf);
        if (raw_body.find(cand) == std::string::npos) return cand;
    }
    return "\x1eNEFON_OPTICPAK_IMG_FALLBACK_";
}

// Scans OpenAI `messages` (and any unconverted Anthropic `type:"image"` blocks) for base64 data:
// image parts when vision is loaded. Returns false + out_err (HTTP 400) on unsupported media,
// remote URLs, or malformed payloads. Pure-text messages return true with out.has_images = false.
static bool extract_openai_vision_images(
    const nlohmann::json& messages,
    const std::string& raw_body,
    uint64_t rid,
    bool vision_ready,
    OpticPakExtractedImages& out,
    std::string& out_err)
{
    out = {};
    out_err.clear();
    if (!messages.is_array()) return true;

    bool any_media = false;
    for (const auto& m : messages) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& part : m["content"]) {
            omni::OmniMediaPart mp;
            if (omni::omni_classify_openai_part(part, &mp) ||
                (part.is_object() && part.value("type", "") == "image")) {
                any_media = true;
                break;
            }
        }
        if (any_media) break;
    }
    if (!any_media || !vision_ready) {
        return true; // Pure text (or vision disabled -> existing omni policy rejects cleanly).
    }

    out.sentinel_prefix = make_unique_vision_sentinel_prefix(raw_body, rid);
    out.sanitized_json = messages;
    for (auto& m : out.sanitized_json) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        std::vector<size_t> img_part_positions;
        size_t last_non_img_pos = std::string::npos;
        const size_t n_parts = m["content"].size();
        for (size_t pi = 0; pi < n_parts; ++pi) {
            auto& part = m["content"][pi];
            omni::OmniMediaPart mp;
            const bool is_openai_media = omni::omni_classify_openai_part(part, &mp);
            const bool is_raw_anth_image = !is_openai_media && part.is_object() && part.value("type", "") == "image";
            if (!is_openai_media && !is_raw_anth_image) {
                last_non_img_pos = pi;
                continue;
            }

            std::string uri;
            if (is_raw_anth_image) {
                if (!part.contains("source") || !part["source"].is_object()) {
                    out_err = "image block missing 'source' object";
                    out = {};
                    return false;
                }
                const auto& src = part["source"];
                const std::string stype = src.value("type", "");
                if (stype == "base64") {
                    const std::string data = src.value("data", "");
                    std::string mtype = src.value("media_type", "image/png");
                    if (mtype.empty()) mtype = "image/png";
                    if (data.empty()) {
                        out_err = "base64 image block has empty 'data'";
                        out = {};
                        return false;
                    }
                    uri = "data:" + mtype + ";base64," + data;
                } else if (stype == "url") {
                    uri = src.value("url", "");
                    if (uri.rfind("data:", 0) != 0) {
                        out_err = "image source.type='url' requires a base64 data: URI (remote URLs are disabled)";
                        out = {};
                        return false;
                    }
                } else {
                    out_err = "image block requires source.type='base64' (got '" + stype + "')";
                    out = {};
                    return false;
                }
            } else {
                if (mp.kind != omni::OmniPartKind::ImageUrl) {
                    out_err = "unsupported media part type '" + mp.type_str +
                              "': OpticPak vision supports base64 data: image_url parts only";
                    out = {};
                    return false;
                }
                uri = mp.source_url;
                if (uri.empty() && part.contains("image_url") && part["image_url"].is_string()) {
                    uri = part["image_url"].get<std::string>();
                }
                if (uri.rfind("data:", 0) != 0) {
                    out_err = "image_url must use a base64 data:image/... URI (remote URLs are disabled)";
                    out = {};
                    return false;
                }
            }

            std::string mime;
            std::vector<uint8_t> raw_bytes;
            std::string perr;
            if (!opticpak::parse_image_data_uri(uri, mime, raw_bytes, perr)) {
                out_err = "invalid image_url data URI: " + perr;
                out = {};
                return false;
            }
            const size_t img_idx = out.raw_images.size();
            out.raw_images.push_back(std::move(raw_bytes));
            nlohmann::json repl = {
                {"type", "text"},
                {"text", out.sentinel_prefix + std::to_string(img_idx) + "\x1e"}
            };
            if (part.contains("cache_control")) {
                repl["cache_control"] = part["cache_control"];
            }
            part = std::move(repl);
            img_part_positions.push_back(pi);
        }
        // Mistral-v15 / Stufe-2 Train-vs-Serve parity: when a user message places trailing
        // image_url part(s) strictly AFTER text (e.g. Studio `[text, image_url]`), place the
        // image sentinel(s) BEFORE the text inside `[INST]` while preserving interleaved layouts.
        if (m.value("role", "") == "user" && !img_part_positions.empty() &&
            last_non_img_pos != std::string::npos && img_part_positions.front() > last_non_img_pos) {
            nlohmann::json reordered = nlohmann::json::array();
            for (size_t pi : img_part_positions) {
                reordered.push_back(std::move(m["content"][pi]));
            }
            for (size_t pi = 0; pi < n_parts; ++pi) {
                if (pi < img_part_positions.front()) {
                    reordered.push_back(std::move(m["content"][pi]));
                }
            }
            m["content"] = std::move(reordered);
        }
    }
    out.has_images = !out.raw_images.empty();
    return true;
}

// Wave-80 GAP-04: Pure-CPU (< 0.05 ms, 0 GPU, 0 inflate) exact Pixtral placeholder token planner
// using sniff_image_header() + compute_aspect_preserving_plan() + build_pixtral_image_tokens().
static bool plan_vision_placeholder_tokens_fast(
    const std::vector<uint8_t>& raw_bytes,
    uint32_t max_side,
    std::vector<int64_t>& out_tokens,
    std::string& out_err)
{
    out_tokens.clear();
    out_err.clear();
    if (raw_bytes.size() < 8u) {
        out_err = "encoded image buffer is empty or too small";
        return false;
    }
    if (raw_bytes.size() > opticpak::kMaxEncodedImageBytes) {
        out_err = "encoded image exceeds 64 MiB safety limit";
        return false;
    }
    if ((raw_bytes.size() >= 12u && std::memcmp(raw_bytes.data(), "RIFF", 4) == 0 &&
         std::memcmp(raw_bytes.data() + 8, "WEBP", 4) == 0) ||
        (raw_bytes.size() >= 6u && (std::memcmp(raw_bytes.data(), "GIF87a", 6) == 0 ||
                                    std::memcmp(raw_bytes.data(), "GIF89a", 6) == 0))) {
        out_err = "OpticPak built-in decoder supports PNG, JPEG, BMP, and PPM; convert WebP/GIF to PNG or JPEG";
        return false;
    }
    uint32_t img_w = 0, img_h = 0;
    opticpak::ImageHeaderInfo hdr{};
    if (opticpak::sniff_image_header(raw_bytes.data(), raw_bytes.size(), hdr) &&
        hdr.format != opticpak::ImageFormat::Webp &&
        hdr.width > 0u && hdr.height > 0u) {
        img_w = hdr.width;
        img_h = hdr.height;
    } else {
        opticpak::RgbImage rgb;
        if (!opticpak::decode_image_bytes_to_rgb24(raw_bytes.data(), raw_bytes.size(), rgb, out_err)) {
            return false;
        }
        img_w = rgb.width;
        img_h = rgb.height;
    }
    opticpak::AspectResizePlan plan{};
    if (!opticpak::compute_aspect_preserving_plan(img_h, img_w, max_side, plan)) {
        out_err = "failed to compute aspect-preserving image resize plan";
        return false;
    }
    out_tokens = opticpak::build_pixtral_image_tokens(plan.merged_h, plan.merged_w);
    return !out_tokens.empty();
}

// Fast CPU-only tokenizer for /v1/tokenize & /v1/messages/count_tokens (< 0.05 ms/image, 0 GPU).
static std::vector<int64_t> render_vision_placeholder_ids_fast(
    const Mistral5ChatEncoder& chat,
    const TekkenTokenizer& tok,
    const nlohmann::json& sanitized_msgs,
    const nlohmann::json& prompt_tools,
    const ChatEncodeOptions& copts,
    const std::string& sentinel_prefix,
    const std::vector<std::vector<uint8_t>>& raw_images,
    uint32_t max_side)
{
    std::vector<std::vector<int64_t>> img_toks(raw_images.size());
    for (size_t i = 0; i < raw_images.size(); ++i) {
        std::string perr;
        if (!plan_vision_placeholder_tokens_fast(raw_images[i], max_side, img_toks[i], perr)) {
            throw std::runtime_error("invalid image payload: " + perr);
        }
    }
    std::vector<int64_t> out_ids;
    const auto segs = chat.encode_segments(sanitized_msgs, prompt_tools, copts);
    for (const auto& seg : segs) {
        if (seg.allow_special) {
            auto piece = tok.tokenize_segment(seg.text, true);
            out_ids.insert(out_ids.end(), piece.begin(), piece.end());
            continue;
        }
        size_t pos = 0;
        while (pos < seg.text.size()) {
            const size_t hit = seg.text.find(sentinel_prefix, pos);
            if (hit == std::string::npos) {
                auto piece = tok.tokenize_segment(std::string_view(seg.text).substr(pos), false);
                out_ids.insert(out_ids.end(), piece.begin(), piece.end());
                break;
            }
            if (hit > pos) {
                auto piece = tok.tokenize_segment(std::string_view(seg.text).substr(pos, hit - pos), false);
                out_ids.insert(out_ids.end(), piece.begin(), piece.end());
            }
            const size_t ns = hit + sentinel_prefix.size();
            const size_t ed = seg.text.find('\x1e', ns);
            if (ed == std::string::npos) throw std::runtime_error("opticpak: malformed internal image sentinel");
            const size_t idx = static_cast<size_t>(std::stoull(seg.text.substr(ns, ed - ns)));
            if (idx >= img_toks.size()) throw std::runtime_error("opticpak: image sentinel index out of range");
            out_ids.insert(out_ids.end(), img_toks[idx].begin(), img_toks[idx].end());
            pos = ed + 1u;
        }
    }
    return out_ids;
}

// Mirrors Mistral5ChatEncoder's reorder_tool_results() index map so cache_control msg_ends
// match render_tokens_with_boundaries() even when parallel tool results are reordered.
static std::vector<size_t> compute_reordered_tool_indices(const nlohmann::json& messages) {
    std::vector<size_t> orig_idx;
    if (!messages.is_array()) return orig_idx;
    const size_t n = messages.size();
    orig_idx.reserve(n);
    std::unordered_map<std::string, size_t> id_index;
    auto extract_id = [](const nlohmann::json& obj, const char* primary, const char* fallback) -> std::string {
        const nlohmann::json* v = nullptr;
        if (obj.contains(primary) && !obj[primary].is_null()) v = &obj[primary];
        else if (fallback && obj.contains(fallback) && !obj[fallback].is_null()) v = &obj[fallback];
        if (!v) return "";
        return v->is_string() ? v->get<std::string>() : v->dump();
    };
    size_t i = 0;
    while (i < n) {
        const auto& m = messages[i];
        const std::string role = m.is_object() ? m.value("role", "") : "";
        if (role == "assistant") {
            id_index.clear();
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                const auto& tcs = m["tool_calls"];
                for (size_t pos = 0; pos < tcs.size(); ++pos) {
                    if (!tcs[pos].is_object()) continue;
                    std::string cid = extract_id(tcs[pos], "id", "call_id");
                    if (!cid.empty() && !id_index.count(cid)) id_index.emplace(std::move(cid), pos);
                }
            }
            orig_idx.push_back(i++);
            continue;
        }
        if (role != "tool") {
            orig_idx.push_back(i++);
            continue;
        }
        struct RunItem { size_t pos; size_t orig; };
        std::vector<RunItem> run;
        bool unresolved = false;
        while (i < n && messages[i].is_object() && messages[i].value("role", "") == "tool") {
            std::string cid = extract_id(messages[i], "tool_call_id", "id");
            auto it = cid.empty() ? id_index.end() : id_index.find(cid);
            if (it == id_index.end()) {
                unresolved = true;
                run.push_back({0, i});
            } else {
                run.push_back({it->second, i});
            }
            ++i;
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                return (a.pos != b.pos) ? (a.pos < b.pos) : (a.orig < b.orig);
            });
        }
        for (const auto& it : run) orig_idx.push_back(it.orig);
    }
    return orig_idx;
}

// Wave-80/82: LRU-first image encoder helper used by /v1/chat/completions, /v1/messages,
// and /api/warm. Checks host-DDR5 LRU (default 256 entries, NEFON_OPTICPAK_LRU_CAP) WITHOUT
// acquiring turn_gate_; acquires turn_gate_ ONLY for cache-missed images so historical
// screenshots incur < 0.3 ms CPU and 0 GPU work!
static bool encode_vision_images_lru_first(
    NemoChonkEngine& engine,
    PriorityTurnGate& turn_gate,
    const std::vector<std::vector<uint8_t>>& raw_images,
    RequestPriority prio,
    const std::function<bool()>& cancel_fn,
    std::vector<opticpak::OpticPakEncodedImage>& out_imgs,
    size_t& out_gpu_encodes,
    size_t& out_cache_hits,
    double& out_total_ms,
    std::string& out_err,
    bool& out_cancelled,
    pro7_async_vision::Pro7AsyncVisionQueue* pro7_async_q = nullptr,
    pro7_async_vision::OverlapContext pro7_overlap_ctx =
        pro7_async_vision::OverlapContext::SyncSingleFrameBlocking)
{
    out_imgs.assign(raw_images.size(), opticpak::OpticPakEncodedImage{});
    out_gpu_encodes = 0;
    out_cache_hits = 0;
    out_total_ms = 0.0;
    out_err.clear();
    out_cancelled = false;
    if (raw_images.empty()) return true;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> cached_mask(raw_images.size(), 0u);
    size_t missing = 0;
    for (size_t i = 0; i < raw_images.size(); ++i) {
        if (engine.try_lookup_cached_vision_bytes(
                raw_images[i].data(), raw_images[i].size(), out_imgs[i])) {
            cached_mask[i] = 1u;
            ++out_cache_hits;
        } else {
            ++missing;
        }
    }
    // Wave-99 (Invention AX): optional async Pro VII W8A16 overlap path (0 overhead when OFF/nullptr).
    // Hard-kills SyncSingleFrameBlocking and fails closed to local XTX OpticPakRuntime on timeout/disconnect.
    if (missing > 0 && pro7_async_q != nullptr && pro7_async_q->is_enabled() &&
        pro7_async_q->is_connected() && !pro7_async_q->is_canary_tripped()) {
        struct PendingPro7Ticket {
            size_t idx = 0;
            opticpak::AspectResizePlan plan{};
            pro7_async_vision::VisionEmbedTicket ticket{};
        };
        std::vector<PendingPro7Ticket> submitted;
        submitted.reserve(missing);
        const auto vstat = engine.vision_status();
        const uint32_t max_side = (vstat.max_image_size >= opticpak::kVitMergeUnit)
            ? vstat.max_image_size
            : opticpak::kOpticPakDefaultMaxSide;
        for (size_t i = 0; i < raw_images.size(); ++i) {
            if (cached_mask[i]) continue;
            opticpak::RgbImage rgb;
            std::string derr;
            if (!opticpak::decode_image_bytes_to_rgb24(
                    raw_images[i].data(), raw_images[i].size(), rgb, derr)) {
                continue;
            }
            opticpak::AspectResizePlan plan{};
            if (!opticpak::compute_aspect_preserving_plan(rgb.height, rgb.width, max_side, plan)) {
                continue;
            }
            pro7_async_vision::Pro7VisionJobRequest jreq{};
            jreq.width            = plan.dst_width;
            jreq.height           = plan.dst_height;
            jreq.overlap_ctx      = pro7_overlap_ctx;
            jreq.precision        = pro7_async_vision::VisionPrecisionMode::W8A16_VDot2F32F16;
            jreq.overlap_slack_ms = -1.0;
            jreq.rgb_data         = rgb.rgb.data();
            jreq.rgb_bytes        = rgb.rgb.size();
            auto tk = pro7_async_q->submit(jreq);
            if (tk.valid()) {
                submitted.push_back(PendingPro7Ticket{i, plan, std::move(tk)});
            }
        }
        for (auto& pt : submitted) {
            if (cancel_fn && cancel_fn()) {
                pt.ticket.cancel();
                out_cancelled = true;
                return false;
            }
            if (pt.ticket.wait_with_timeout(2000u) == pro7_async_vision::TicketWaitStatus::Ready) {
                std::vector<uint16_t> fp16;
                pro7_async_vision::VisionEmbedMeta meta{};
                if (pt.ticket.consume_fp16_embeddings(fp16, meta) &&
                    meta.num_merged_tokens == pt.plan.num_img_tokens()) {
                    auto& dst = out_imgs[pt.idx];
                    dst.plan               = pt.plan;
                    dst.embeds_fp16        = std::move(fp16);
                    dst.placeholder_tokens = opticpak::build_pixtral_image_tokens(pt.plan.merged_h, pt.plan.merged_w);
                    dst.content_hash       = opticpak::detail::sha256_fingerprint_128(
                        raw_images[pt.idx].data(), raw_images[pt.idx].size());
                    dst.projector_hash     = engine.vision_status().projector_hash;
                    cached_mask[pt.idx]    = 1u;
                    --missing;
                    ++out_gpu_encodes;
                }
            } else {
                pt.ticket.cancel();
            }
        }
    }
    if (missing > 0) {
        PriorityTurnGate::Lease enc_lease = turn_gate.acquire(prio, cancel_fn);
        if (!enc_lease.acquired()) {
            out_cancelled = true;
            return false;
        }
        for (size_t i = 0; i < raw_images.size(); ++i) {
            if (cached_mask[i]) continue;
            if (cancel_fn && cancel_fn()) {
                out_cancelled = true;
                return false;
            }
            if (!engine.encode_vision_bytes(
                    raw_images[i].data(), raw_images[i].size(), out_imgs[i], out_err)) {
                return false;
            }
            if (out_imgs[i].stats.used_encode_cache) {
                ++out_cache_hits;
            } else {
                ++out_gpu_encodes;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    out_total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

// Renders sanitized messages into prompt_ids by splitting around image sentinels BEFORE BPE
// tokenization (zero cross-boundary BPE merge!), splicing [IMG]/[IMG_BREAK]/[IMG_END] placeholders,
// and assembling a validated EmbedOverrideTable with content_hash + projector_hash.
static void render_vision_prompt_and_overrides(
    const Mistral5ChatEncoder& chat,
    const TekkenTokenizer& tok,
    const nlohmann::json& sanitized_msgs,
    const nlohmann::json& prompt_tools,
    const ChatEncodeOptions& copts,
    const std::string& sentinel_prefix,
    const std::vector<opticpak::OpticPakEncodedImage>& enc_imgs,
    std::vector<int64_t>& out_prompt_ids,
    std::shared_ptr<omni::EmbedOverrideTable>& out_mm_table,
    std::vector<int>* out_msg_ends = nullptr,
    int* out_tools_end = nullptr,
    turn_anchor::TurnRender* turn = nullptr)
{
    out_prompt_ids.clear();
    if (out_msg_ends) out_msg_ends->clear();
    if (out_tools_end) *out_tools_end = 0;

    std::vector<size_t> orig_indices;
    size_t rendered_msg_idx = 0;
    if (out_msg_ends && sanitized_msgs.is_array()) {
        orig_indices = compute_reordered_tool_indices(sanitized_msgs);
        out_msg_ends->assign(sanitized_msgs.size(), 0);
    }

    auto mm = std::make_shared<omni::EmbedOverrideTable>();
    mm->hidden_dim = omni::kOmniHiddenDim;
    size_t total_img_rows = 0;
    for (const auto& ei : enc_imgs) total_img_rows += ei.plan.num_img_tokens();
    mm->override_seq_pos.reserve(total_img_rows);
    mm->override_phase.reserve(total_img_rows);
    mm->owned_embeds_fp16.reserve(total_img_rows * omni::kOmniHiddenDim);
    mm->spans.reserve(enc_imgs.size());
    mm->vision_spans.reserve(enc_imgs.size());

    auto append_image = [&](size_t img_idx) {
        if (img_idx >= enc_imgs.size()) {
            throw std::runtime_error("opticpak: image sentinel index out of range");
        }
        const auto& ei = enc_imgs[img_idx];
        const int32_t seq_start = static_cast<int32_t>(out_prompt_ids.size());
        const int32_t seq_len = static_cast<int32_t>(ei.placeholder_tokens.size());
        const int32_t embed_offset = mm->n_overrides;
        int32_t embed_count = 0;
        for (int32_t j = 0; j < seq_len; ++j) {
            const int64_t tid = ei.placeholder_tokens[static_cast<size_t>(j)];
            out_prompt_ids.push_back(tid);
            if (tid == omni::kOmniTokImg) {
                mm->override_seq_pos.push_back(seq_start + j);
                mm->override_phase.push_back(omni::kOmniPhaseVision);
                ++embed_count;
            }
        }
        if (embed_count != static_cast<int32_t>(ei.plan.num_img_tokens()) ||
            ei.embeds_fp16.size() != static_cast<size_t>(embed_count) * omni::kOmniHiddenDim) {
            throw std::runtime_error("opticpak: placeholder/embedding row count mismatch");
        }
        mm->owned_embeds_fp16.insert(
            mm->owned_embeds_fp16.end(), ei.embeds_fp16.begin(), ei.embeds_fp16.end());

        omni::VisionSpanMeta vm;
        vm.seq_start = seq_start;
        vm.seq_len = seq_len;
        vm.embed_count = embed_count;
        vm.grid_t = 1;
        vm.grid_h = static_cast<int32_t>(ei.plan.merged_h);
        vm.grid_w = static_cast<int32_t>(ei.plan.merged_w);
        vm.encoder_id = omni::kOmniEncoderPixtralFp16;
        vm.mode_flags = ei.stats.reentry_applied ? 0x1u : 0x0u;
        vm.frame_ts_ms = -1;
        vm.mrope_position_delta = 0;
        vm.content_hash = Hash128{ei.content_hash.hi, ei.content_hash.lo};
        vm.projector_hash = Hash128{ei.projector_hash.hi, ei.projector_hash.lo};

        omni::MultimodalSpan sp;
        sp.modality = omni::OmniModality::VisionImage;
        sp.seq_start = seq_start;
        sp.seq_len = seq_len;
        sp.embed_offset = embed_offset;
        sp.embed_count = embed_count;
        sp.meta_index = static_cast<int32_t>(mm->vision_spans.size());
        sp.lora_phase_id = omni::kOmniPhaseVision;

        mm->vision_spans.push_back(vm);
        mm->spans.push_back(sp);
        mm->n_overrides += embed_count;
        if (turn) turn->hit.images.push_back({static_cast<size_t>(seq_start), img_idx, static_cast<size_t>(seq_len)});
    };

    turn_anchor::render_vision_tokens(chat, tok, sanitized_msgs, prompt_tools, copts,
        sentinel_prefix, turn, out_prompt_ids,
        [&](size_t i) { return i < enc_imgs.size() ? enc_imgs[i].placeholder_tokens.size() : 0u; },
        append_image, [&](const std::string& tag) {
            if (out_tools_end && tag == "[/AVAILABLE_TOOLS]") {
                *out_tools_end = static_cast<int>(out_prompt_ids.size());
            }
            if (out_msg_ends &&
                (tag == "[/SYSTEM_PROMPT]" || tag == "[/INST]" ||
                 tag == "</s>" || tag == "[/TOOL_RESULTS]")) {
                if (rendered_msg_idx < orig_indices.size() &&
                    orig_indices[rendered_msg_idx] < out_msg_ends->size()) {
                    (*out_msg_ends)[orig_indices[rendered_msg_idx]] = static_cast<int>(out_prompt_ids.size());
                } else {
                    out_msg_ends->push_back(static_cast<int>(out_prompt_ids.size()));
                }
                ++rendered_msg_idx;
            }
        });

    std::string val_err;
    if (!mm->validate(out_prompt_ids.data(), static_cast<int>(out_prompt_ids.size()),
                      omni::kOmniTokImg, omni::kOmniTokAudio, &val_err)) {
        throw std::runtime_error(val_err);
    }
    out_mm_table = std::move(mm);
}

struct RestoreTurn {
    nlohmann::json messages;
    turn_anchor::TurnRender render;

    void restore(ReasoningRestoreCache& cache, turn_anchor::TurnAnchorRewindRing& ring,
                 const nlohmann::json& input, const ChatEncodeOptions& opts, OpticPakExtractedImages& vision) {
        messages = input;
        if (!opts.preserve_thinking) {
            cache.note_opt_out();
            return;
        }
        const auto count = cache.restore_messages(messages);
        ring.note_reasoning_restored(count);
        if (count && vision.has_images) {
            for (size_t i = 0; i < messages.size(); ++i)
                if (messages[i].contains("reasoning_content"))
                    vision.sanitized_json[i]["reasoning_content"] = messages[i]["reasoning_content"];
        }
    }

    void finish(ReasoningRestoreCache& cache, turn_anchor::TurnAnchorRewindRing& ring,
                const std::string& path, const std::vector<int64_t>& ids, size_t reused,
                const std::string& content, const nlohmann::json& calls,
                const std::string& reasoning, httplib::Response* response) const {
        if (cache.record_turn(messages, content, calls, reasoning) &&
            !path.empty() && !cache.save_to_file(path))
            std::fprintf(stderr, "[NemoChonkServer] reasoning cache snapshot write failed\n");
        if (!render.eligible) return;
        const auto& hit = render.hit;
        const bool verified = ring.confirm_rewind(hit, reused);
        // SSE headers have already gone out by the time prefill is verified.
        if (response && hit.rewound)
            response->set_header("X-MegaSlot-Prefix-Rescue", verified
                ? "rewind:" + std::to_string(hit.rewind_pre_gen_pos) : "miss:not_resident");
        render.record(ring, ids);
    }
};

struct AtomicToolPinLeaseGuard {
    NemoChonkEngine& eng;
    explicit AtomicToolPinLeaseGuard(NemoChonkEngine& e) noexcept : eng(e) {
        eng.clear_atomic_tool_pins();
    }
    ~AtomicToolPinLeaseGuard() noexcept {
        eng.clear_atomic_tool_pins();
    }
    AtomicToolPinLeaseGuard(const AtomicToolPinLeaseGuard&) = delete;
    AtomicToolPinLeaseGuard& operator=(const AtomicToolPinLeaseGuard&) = delete;
};

struct ToolTombstoneLeaseGuard {
    NemoChonkEngine& eng;
    explicit ToolTombstoneLeaseGuard(NemoChonkEngine& e) noexcept : eng(e) {
        eng.clear_dsa_tool_tombstones();
    }
    ~ToolTombstoneLeaseGuard() noexcept {
        eng.clear_dsa_tool_tombstones();
    }
    ToolTombstoneLeaseGuard(const ToolTombstoneLeaseGuard&) = delete;
    ToolTombstoneLeaseGuard& operator=(const ToolTombstoneLeaseGuard&) = delete;
};

static void parse_optional_tombstone_spans(
    const nlohmann::json& body,
    bool enabled,
    std::vector<hf::nemochonk::tool_tombstone::ToolTombstoneSpan>& out)
{
    out.clear();
    if (!enabled) return;
    auto it = body.find("tombstone_spans");
    if (it == body.end() || !it->is_array()) return;
    out.reserve(std::min<size_t>(it->size(), 256u));
    for (const auto& item : *it) {
        if (!item.is_array() || item.size() != 2) continue;
        if (!item[0].is_number_integer() || !item[1].is_number_integer()) continue;
        const int64_t s = item[0].get<int64_t>();
        const int64_t e = item[1].get<int64_t>();
        if (s < 0 || e <= s || e > INT32_MAX) continue;
        out.push_back({static_cast<int32_t>(s), static_cast<int32_t>(e)});
    }
}

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t& rng) {
    return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static std::string make_req_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chatcmpl-nc-%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

static std::string make_anthropic_msg_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "msg_nc_%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

static ChatEncodeOptions to_nemochonk_chat_opts(const hf::ChatEncodeOptions& src) {
    ChatEncodeOptions dst;
    dst.add_generation_prompt = src.add_generation_prompt;
    dst.enable_thinking = src.enable_thinking;
    dst.reasoning_effort = src.reasoning_effort;
    dst.preserve_thinking = src.preserve_thinking;
    return dst;
}

static float json_float_or(const nlohmann::json& obj, const char* key, float def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number()) return it->get<float>();
    return def;
}

static int json_int_or(const nlohmann::json& obj, const char* key, int def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number_integer()) return it->get<int>();
    return def;
}

static bool has_stop_match(const std::string& text, const std::vector<std::string>& stops,
                           size_t& cut_pos, std::string& matched) {
    cut_pos = std::string::npos;
    matched.clear();
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (cut_pos == std::string::npos || pos < cut_pos)) {
            cut_pos = pos;
            matched = s;
        }
    }
    return cut_pos != std::string::npos;
}

static std::vector<std::string> parse_stops(const nlohmann::json& body, const char* key) {
    std::vector<std::string> out;
    if (!body.contains(key)) return out;
    const auto& s = body[key];
    if (s.is_string()) {
        if (!s.get<std::string>().empty()) out.push_back(s.get<std::string>());
    } else if (s.is_array()) {
        for (const auto& item : s) {
            if (item.is_string() && !item.get<std::string>().empty()) {
                out.push_back(item.get<std::string>());
            }
        }
    }
    return out;
}

// R11-1: Configurable HTTP read/write timeouts for 512K/1M/4M/8M cold prefills.
// Default 3600s when max_ctx > 1048576, else 1800s; override via NEFON_HTTP_TIMEOUT_SEC (clamped [60, 86400]).
static int resolve_http_timeout_sec(int max_ctx) noexcept {
    const int default_sec = (max_ctx > kNative1MSeqLen) ? 3600 : 1800;
    const char* raw = hf::env::get("NEFON_HTTP_TIMEOUT_SEC");
    if (!raw || raw[0] == '\0') return default_sec;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &end, 10);
    if (errno != 0 || end == raw) return default_sec;
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0' || v <= 0) return default_sec;
    return static_cast<int>(std::clamp<long>(v, 60L, 86400L));
}

// R11-3: Opt-in NEFON_INFGRAM_LIVE_DRAFT=1 (default 0 = shadow-only telemetry).
static bool resolve_infgram_live_draft_from_env() noexcept {
    const char* s = hf::env::get("NEFON_INFGRAM_LIVE_DRAFT");
    if (!s || !s[0]) return false;
    return std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 ||
           std::strcmp(s, "on") == 0 || std::strcmp(s, "yes") == 0;
}

// Chains lock-free RCU InfGramAdapter lookups into a multi-token continuation draft
// when CLM misses and NEFON_INFGRAM_LIVE_DRAFT=1 is active.
static int fill_infgram_continuation_draft(
    const InfGramServerAdapter& adapter,
    const int64_t* history,
    size_t hist_len,
    int max_k,
    int32_t* out_buf,
    size_t* out_matched_len = nullptr,
    uint16_t min_scale = 8u) noexcept
{
    if (out_matched_len) *out_matched_len = 0;
    if (!adapter.enabled() || !history || !out_buf || max_k <= 0) return 0;
    if (hist_len < infgram::kScales[0]) return 0;

    constexpr size_t kTailCap = 32;
    uint32_t tail[kTailCap] = {};
    size_t tail_len = std::min(hist_len, kTailCap);
    const size_t base = hist_len - tail_len;
    for (size_t i = 0; i < tail_len; ++i) {
        const int64_t t = history[base + i];
        if (t < 0 || t > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            return 0;
        }
        tail[i] = static_cast<uint32_t>(t);
    }

    int written = 0;
    uint16_t first_scale = 0;
    for (int step = 0; step < max_k; ++step) {
        const InfGramProposal prop = adapter.propose_next_token(tail, tail_len);
        if (prop.decision != InfGramProposal::Decision::Hit) break;
        if (step == 0 && prop.matched_scale < min_scale) break;
        if (prop.proposed_token > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) break;
        if (step == 0) first_scale = prop.matched_scale;

        out_buf[written++] = static_cast<int32_t>(prop.proposed_token);
        if (tail_len < kTailCap) {
            tail[tail_len++] = prop.proposed_token;
        } else {
            std::memmove(tail, tail + 1, (kTailCap - 1) * sizeof(uint32_t));
            tail[kTailCap - 1] = prop.proposed_token;
        }
    }
    if (out_matched_len && written > 0) {
        *out_matched_len = static_cast<size_t>(std::max<uint16_t>(
            first_scale, static_cast<uint16_t>(kClmSpecMinSuffixLen)));
    }
    return written;
}

// W5-PersistV3: resolve NEFON_PERSIST_V3 (default 0) and NEFON_PERSIST_EXIT_LAMBDA
// (default 0.0 = shadow telemetry only, clamped [0,1]).
static bool resolve_persist_v3_from_env() noexcept {
    const char* s = hf::env::get("NEFON_PERSIST_V3");
    if (!s || !s[0]) return false;
    return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0 ||
             std::strcmp(s, "false") == 0 || std::strcmp(s, "no") == 0);
}

static float resolve_persist_exit_lambda_from_env() noexcept {
    const char* s = hf::env::get("NEFON_PERSIST_EXIT_LAMBDA");
    if (!s || !s[0]) return 0.0f;
    const float v = std::strtof(s, nullptr);
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, 0.0f, 1.0f);
}

// W9-2 (PF-9 D1): resolve NEFON_2PASS_PREFILL (default 0) and
// NEFON_2PASS_BUDGET_TOKENS (default 65536, clamped [8192, 262144]).
static bool resolve_2pass_prefill_from_env() noexcept {
    const char* s = hf::env::get("NEFON_2PASS_PREFILL");
    if (!s || !s[0]) return false;
    return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0 ||
             std::strcmp(s, "false") == 0 || std::strcmp(s, "no") == 0);
}

static size_t resolve_2pass_budget_tokens_from_env() noexcept {
    const char* s = hf::env::get("NEFON_2PASS_BUDGET_TOKENS");
    if (!s || !s[0]) return prefill_2pass::kDefaultBudgetTokens;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE) {
        return prefill_2pass::kDefaultBudgetTokens;
    }
    return prefill_2pass::clamp_budget_tokens(v);
}

// Extract tail query text when the longest context lives inside the final user message.
static std::string extract_2pass_tail_query(std::string_view text) {
    if (text.empty()) return {};
    const size_t tail_len = std::min<size_t>(text.size(), 1024);
    const std::string_view tail = text.substr(text.size() - tail_len);
    std::string lo;
    lo.resize(tail.size());
    for (size_t i = 0; i < tail.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(tail[i]);
        lo[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    }
    static constexpr const char* kMarkers[] = {
        "\nquestion:", "\nfrage:", "\nquery:", "\ntask:", "\naufgabe:",
    };
    size_t best_pos = std::string::npos;
    for (const char* m : kMarkers) {
        const size_t p = lo.rfind(m);
        if (p != std::string::npos && (best_pos == std::string::npos || p > best_pos)) {
            best_pos = p + 1;
        }
    }
    if (best_pos != std::string::npos) return std::string(tail.substr(best_pos));
    const size_t para = tail.rfind("\n\n");
    if (para != std::string::npos && para + 2 < tail.size()) {
        return std::string(tail.substr(para + 2));
    }
    const size_t fallback_len = std::min<size_t>(tail.size(), 512);
    return std::string(tail.substr(tail.size() - fallback_len));
}

// Runs opt-in D1 2-pass coarse-to-fine compression on the largest non-system message.
// System prompts, head 4K, tail 8K, and the final user question remain untouched.
static bool try_compress_messages_2pass(
    const nlohmann::json& messages,
    size_t budget_tokens,
    nlohmann::json& out_messages) {
    if (!messages.is_array() || messages.empty()) return false;

    size_t last_user_idx = messages.size();
    size_t best_msg_idx = messages.size();
    int best_part_idx = -1; // -1 means message["content"] is a string
    size_t best_len = 0;

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (!m.is_object()) continue;
        const std::string role = m.value("role", "");
        if (role == "user") last_user_idx = i;
        if (role == "system" || role == "developer") continue;
        const auto cit = m.find("content");
        if (cit == m.end() || cit->is_null()) continue;
        if (cit->is_string()) {
            const size_t len = cit->get_ref<const std::string&>().size();
            if (len > best_len) {
                best_len = len;
                best_msg_idx = i;
                best_part_idx = -1;
            }
        } else if (cit->is_array()) {
            for (size_t p = 0; p < cit->size(); ++p) {
                const auto& part = (*cit)[p];
                if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                    const size_t len = part["text"].get_ref<const std::string&>().size();
                    if (len > best_len) {
                        best_len = len;
                        best_msg_idx = i;
                        best_part_idx = static_cast<int>(p);
                    }
                }
            }
        }
    }

    if (best_msg_idx >= messages.size() || best_len == 0) return false;

    const auto& target_msg = messages[best_msg_idx];
    const std::string& target_text = (best_part_idx < 0)
        ? target_msg["content"].get_ref<const std::string&>()
        : target_msg["content"][static_cast<size_t>(best_part_idx)]["text"].get_ref<const std::string&>();

    std::string query_text = extract_last_user_message_text(messages);
    if (best_msg_idx == last_user_idx || query_text.size() > 2048) {
        query_text = extract_2pass_tail_query(
            (best_msg_idx == last_user_idx) ? std::string_view(target_text)
                                            : std::string_view(query_text));
    }

    prefill_2pass::Config pcfg;
    pcfg.budget_tokens = budget_tokens;
    pcfg.force_enable = true; // caller already verified exact prompt_tokens > budget_tokens

    const prefill_2pass::Result pr = prefill_2pass::TwoPassPrefillIndex::compress(
        target_text, query_text, pcfg);
    std::fprintf(stderr,
                 "[2pass-prefill] D1 reduced %zu -> %zu chars (hops=%d, bypassed=%d, flags=%s, chunks=%zu/%zu, build=%.2fms, query=%.2fms)\n",
                 pr.input_chars,
                 pr.output_chars,
                 pr.hop_rounds,
                 pr.bypassed ? 1 : 0,
                 pr.flags.to_string().c_str(),
                 pr.selected_chunks,
                 pr.total_chunks,
                 pr.index_build_ms,
                 pr.query_ms);
    std::fflush(stderr);
    if (pr.bypassed) return false;

    out_messages = messages;
    if (best_part_idx < 0) {
        out_messages[best_msg_idx]["content"] = pr.output;
    } else {
        out_messages[best_msg_idx]["content"][static_cast<size_t>(best_part_idx)]["text"] = pr.output;
    }
    return true;
}

static bool configure_persistent_params(
    const nlohmann::json& body,
    bool req_persistent,
    const std::string& eff_norm,
    NemoChonkGenParams& params,
    std::string& out_err)
{
    if (!parse_persistent_tool_nudges_from_json(body, params.persistent_tool_nudges, out_err)) {
        return false;
    }
    // W5-PersistV3 / Astra-H2 Fix #4: resolve env defaults + per-request JSON overrides
    // ONLY when persistent_mode is active (never leak V3 switches into non-persistent turns).
    params.persist_v3 = false;
    params.persist_exit_lambda = 0.0f;
    params.persist_round = 0;
    params.persist_difficulty_locked = false;
    params.persist_tool_nudges_override = -1;
    if (body.is_object()) {
        auto it_tn = body.find("persistent_tool_nudges");
        if (it_tn != body.end() && !it_tn->is_null()) {
            // Record the explicit override ([0,32]); ONLY caps active-tool turns (never text turns).
            params.persist_tool_nudges_override =
                std::clamp(params.persistent_tool_nudges, 0, PersistentVerifyController::kMaxToolNudgesCap);
        }
    }
    // P1 (Opus Packet #8): detect client-side tool exhaustion up front so the persistent
    // verifier never keeps nudging "call the appropriate tool" after the client disabled
    // tools (Studio "[STUDIO NOTICE: Tool budget" notice or tool_choice=="none").
    params.persistent_tools_budget_exhausted = messages_indicate_tool_budget_exhausted(body);
    params.persistent_tool_choice_none = tool_choice_json_is_none(body);
    params.persistent_mode = req_persistent && (eff_norm != "none");
    if (params.persistent_mode) {
        // -1 disables ThinkBudget completely (0 means half of max_tokens!).
        params.think_budget = -1;
        params.client_think_budget = 0;
        params.nowait_bias = 0.0f;
        params.think_close_ramp = 0.0f;
        params.mtp_think_exit_prob = 0.0f;
        params.entropy_think_exit = 0.0f;
        params.persist_v3 = resolve_persist_v3_from_env();
        params.persist_exit_lambda = resolve_persist_exit_lambda_from_env();
        if (body.is_object()) {
            auto it_v3 = body.find("persist_v3");
            if (it_v3 != body.end() && it_v3->is_boolean()) {
                params.persist_v3 = it_v3->get<bool>();
            }
            auto it_round = body.find("persist_round");
            if (it_round != body.end() && it_round->is_number_integer()) {
                params.persist_round = std::max(0, it_round->get<int>());
            }
            auto it_lock = body.find("persist_difficulty_locked");
            if (it_lock != body.end() && it_lock->is_boolean()) {
                params.persist_difficulty_locked = it_lock->get<bool>();
            }
        }

        // Default sentinel -1 activates autonomous Astra-style continuous mode.
        // Explicit persistent_verify_passes >= 0 preserves fixed-pass behavior.
        if (body.contains("persistent_verify_passes") && body["persistent_verify_passes"].is_number_integer()) {
            const int vp = body["persistent_verify_passes"].get<int>();
            params.persistent_verify_passes = (vp < 0) ? -1 : std::clamp(vp, 0, 32);
        } else {
            params.persistent_verify_passes = -1;
        }
        const int env_max_nudges = resolve_persistent_max_nudges_from_env();
        params.persistent_max_checks = std::clamp(
            json_int_or(body, "persistent_max_checks", env_max_nudges), 0, 32);
        params.persistent_min_headroom = std::clamp(
            json_int_or(body, "persistent_min_headroom", 256), 64, 4096);
        params.persistent_timeout_s = extract_persistent_deadline_seconds(body);
        params.persistent_clock_interval_s = extract_persistent_clock_interval_seconds(body);
        if (body.contains("persistent_verify_cue") && body["persistent_verify_cue"].is_string()) {
            params.persistent_verify_cue = body["persistent_verify_cue"].get<std::string>();
        }
    } else if (body.contains("persistent_verify_passes")) {
        params.persistent_verify_passes = std::clamp(
            json_int_or(body, "persistent_verify_passes", 0), 0, 32);
        params.persistent_min_headroom = std::clamp(
            json_int_or(body, "persistent_min_headroom", 256), 64, 4096);
        if (body.contains("persistent_verify_cue") && body["persistent_verify_cue"].is_string()) {
            params.persistent_verify_cue = body["persistent_verify_cue"].get<std::string>();
        }
    } else {
        params.persistent_verify_passes = 0;
    }
    return true;
}

static int client_think_budget(const nlohmann::json& body) {
    const nlohmann::json* v = nullptr;
    if (body.contains("thinking_budget")) {
        v = &body["thinking_budget"];
    } else if (body.contains("thinking") && body["thinking"].is_object() &&
               body["thinking"].contains("budget_tokens")) {
        v = &body["thinking"]["budget_tokens"];
    }
    return (v && v->is_number_integer()) ? std::max(0, v->get<int>()) : 0;
}

static void set_prefix_hit_headers(httplib::Response& res, size_t prompt_tokens, size_t hit_tokens) {
    res.set_header("X-Nefon-Prefix-Hit", std::to_string(hit_tokens));
    res.set_header("X-Nefon-Prefix-Prompt", std::to_string(prompt_tokens));
    res.set_header("X-Nefon-Prefix-Class", prefix_hit_class_name(classify_prefix_hit(prompt_tokens, hit_tokens)));
}

static void set_cache_breakpoint_header(httplib::Response& res, const std::vector<int>& offsets) {
    if (offsets.empty()) return;
    std::string v;
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (i > 0) v.push_back(',');
        v += std::to_string(offsets[i]);
    }
    res.set_header("X-Nefon-Cache-Breakpoints", v);
}

struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true); }
    ~BusyGuard() { flag.store(false); }
};

// ============================================================================
// C++20 Concept-Guided Adapters for NemoChonkEngine Contract
// ============================================================================

template <typename Eng>
size_t engine_prefix_match_len(const Eng& eng,
                               const std::vector<int32_t>& ids32,
                               const std::vector<int64_t>& ids64) {
    if constexpr (requires { eng.prefix_match_len(ids32.data(), static_cast<int>(ids32.size())); }) {
        return static_cast<size_t>(eng.prefix_match_len(ids32.data(), static_cast<int>(ids32.size())));
    } else if constexpr (requires { eng.prefix_match_len(ids64.data(), static_cast<int>(ids64.size())); }) {
        return static_cast<size_t>(eng.prefix_match_len(ids64.data(), static_cast<int>(ids64.size())));
    } else if constexpr (requires { eng.prefix_match_len(ids64.data(), ids64.size()); }) {
        return static_cast<size_t>(eng.prefix_match_len(ids64.data(), ids64.size()));
    } else if constexpr (requires { eng.prefix_match_len(ids32); }) {
        return static_cast<size_t>(eng.prefix_match_len(ids32));
    } else {
        return static_cast<size_t>(eng.prefix_match_len(ids64));
    }
}


template <typename Eng>
int32_t engine_eval_prefill(Eng& eng,
                            const int32_t* ptr32,
                            const int64_t* ptr64,
                            int n,
                            int start_pos,
                            bool return_logits,
                            bool& got_logits,
                            const std::function<bool()>& cancel_check = nullptr,
                            bool cancel_at_chunk_boundary_only = false) {
    got_logits = return_logits;
    auto run_fn = [&](auto&& fn) -> int32_t {
        using Ret = decltype(fn(return_logits));
        if constexpr (std::is_void_v<Ret>) {
            got_logits = true;
            fn(true);
            return -1;
        } else {
            return static_cast<int32_t>(fn(return_logits));
        }
    };
    const bool disable_prefill_cancel = []() {
        const char* v = hf::env::get("NEFON_DISABLE_PREFILL_CANCEL");
        if (!v || v[0] == '\0') return false;
        return std::string(v) == "1" || std::string(v) == "true";
    }();
    if constexpr (requires { eng.eval_prefill(ptr64, n, start_pos, std::function<bool()>{}, false); }) {
        got_logits = true;
        eng.eval_prefill(
            ptr64, n, start_pos,
            disable_prefill_cancel ? std::function<bool()>{} : cancel_check,
            cancel_at_chunk_boundary_only);
        return -1;
    } else if constexpr (requires { eng.eval_prefill(ptr64, n, start_pos, std::function<bool()>{}); }) {
        got_logits = true;
        eng.eval_prefill(ptr64, n, start_pos, disable_prefill_cancel ? std::function<bool()>{} : cancel_check);
        return -1;
    } else if constexpr (requires { eng.eval_prefill(ptr32, n, start_pos, return_logits); }) {
        return run_fn([&](bool rl) { return eng.eval_prefill(ptr32, n, start_pos, rl); });
    } else if constexpr (requires { eng.eval_prefill(ptr64, n, start_pos, return_logits); }) {
        return run_fn([&](bool rl) { return eng.eval_prefill(ptr64, n, start_pos, rl); });
    } else if constexpr (requires { eng.eval_prefill(ptr32, n, return_logits); }) {
        return run_fn([&](bool rl) { return eng.eval_prefill(ptr32, n, rl); });
    } else if constexpr (requires { eng.eval_prefill(ptr64, n, return_logits); }) {
        return run_fn([&](bool rl) { return eng.eval_prefill(ptr64, n, rl); });
    } else {
        std::vector<int32_t> v32(ptr32, ptr32 + n);
        if constexpr (requires { eng.eval_prefill(v32, start_pos, return_logits); }) {
            return run_fn([&](bool rl) { return eng.eval_prefill(v32, start_pos, rl); });
        } else if constexpr (requires { eng.eval_prefill(v32, return_logits); }) {
            return run_fn([&](bool rl) { return eng.eval_prefill(v32, rl); });
        } else {
            std::vector<int64_t> v64(ptr64, ptr64 + n);
            return run_fn([&](bool rl) { return eng.eval_prefill(v64, rl); });
        }
    }
}

template <typename Eng>
int engine_draft_mtp(Eng& eng, int64_t last_tok, int pos, int max_k, int32_t* out32) {
    if (max_k <= 0) return 0;
    if constexpr (requires { eng.draft_mtp(static_cast<int32_t>(last_tok), pos, max_k, out32); }) {
        return static_cast<int>(eng.draft_mtp(static_cast<int32_t>(last_tok), pos, max_k, out32));
    } else if constexpr (requires { eng.draft_mtp(last_tok, pos, max_k, static_cast<int64_t*>(nullptr)); }) {
        std::vector<int64_t> tmp64(static_cast<size_t>(max_k));
        int n = static_cast<int>(eng.draft_mtp(last_tok, pos, max_k, tmp64.data()));
        const int take = std::clamp(n, 0, max_k);
        for (int i = 0; i < take; ++i) out32[i] = static_cast<int32_t>(tmp64[static_cast<size_t>(i)]);
        return take;
    } else if constexpr (requires(std::vector<int32_t>& v) { eng.draft_mtp(static_cast<int32_t>(last_tok), pos, max_k, v); }) {
        std::vector<int32_t> tmp32;
        int n = static_cast<int>(eng.draft_mtp(static_cast<int32_t>(last_tok), pos, max_k, tmp32));
        const int take = std::clamp(std::min(n, static_cast<int>(tmp32.size())), 0, max_k);
        for (int i = 0; i < take; ++i) out32[i] = tmp32[static_cast<size_t>(i)];
        return take;
    } else {
        std::vector<int64_t> tmp64;
        int n = static_cast<int>(eng.draft_mtp(last_tok, pos, max_k, tmp64));
        const int take = std::clamp(std::min(n, static_cast<int>(tmp64.size())), 0, max_k);
        for (int i = 0; i < take; ++i) out32[i] = static_cast<int32_t>(tmp64[static_cast<size_t>(i)]);
        return take;
    }
}

template <typename Eng>
bool engine_dice_coupled_seed_enabled(const Eng& eng) noexcept {
    if constexpr (requires { eng.dice_coupled_seed_enabled(); }) {
        return static_cast<bool>(eng.dice_coupled_seed_enabled());
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
bool engine_dh16_tree2_enabled(const Eng& eng) noexcept {
    if constexpr (requires { eng.dh16_tree2_enabled(); }) {
        return static_cast<bool>(eng.dh16_tree2_enabled());
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
void engine_prepare_dice_round(
    Eng& eng,
    const NemoChonkSampleParams& sp,
    bool allow_dice) noexcept
{
    if constexpr (requires { eng.prepare_dice_round(sp.rng_seed, sp.temperature, sp.min_p, allow_dice); }) {
        eng.prepare_dice_round(sp.rng_seed, sp.temperature, sp.min_p, allow_dice);
    } else {
        (void)eng;
        (void)sp;
        (void)allow_dice;
    }
}

template <typename Eng>
void engine_register_nowait_tokens(
    Eng& eng,
    const std::vector<int32_t>& ids)
{
    if constexpr (requires { eng.set_nowait_bias_tokens(ids); }) {
        eng.set_nowait_bias_tokens(ids);
    } else {
        (void)eng;
        (void)ids;
    }
}

template <typename Eng>
void engine_set_step_nowait_bias(
    Eng& eng,
    const NemoChonkSampleParams& sp) noexcept
{
    if constexpr (requires { eng.set_step_nowait_bias_from_sample_params(sp); }) {
        eng.set_step_nowait_bias_from_sample_params(sp);
    } else {
        (void)eng;
        (void)sp;
    }
}

template <typename Eng>
void engine_clear_step_nowait_bias(Eng& eng) noexcept {
    if constexpr (requires { eng.clear_step_nowait_bias(); }) {
        eng.clear_step_nowait_bias();
    } else {
        (void)eng;
    }
}

template <typename Eng>
bool engine_mtp_ingraph_step0_dice_enabled(const Eng& eng) noexcept {
    if constexpr (requires {
        eng.mtp_ingraph_step0_enabled();
        eng.mtp_ingraph_step0_dice_enabled();
        eng.dice_coupled_seed_enabled();
    }) {
        return static_cast<bool>(eng.mtp_ingraph_step0_enabled()) &&
               static_cast<bool>(eng.mtp_ingraph_step0_dice_enabled()) &&
               static_cast<bool>(eng.dice_coupled_seed_enabled());
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
bool engine_last_verify_ingraph_step0(const Eng& eng) noexcept {
    if constexpr (requires { eng.last_verify_ingraph_step0(); }) {
        return static_cast<bool>(eng.last_verify_ingraph_step0());
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
void engine_set_next_round_dice_seed(Eng& eng, uint64_t next_seed, bool valid) noexcept {
    if constexpr (requires { eng.set_next_round_dice_seed(next_seed, valid); }) {
        eng.set_next_round_dice_seed(next_seed, valid);
    } else {
        (void)eng;
        (void)next_seed;
        (void)valid;
    }
}

template <typename Eng>
void engine_prepare_dice_batch_slots(
    Eng& eng,
    const int32_t* slot_ids,
    const NemoChonkSampleParams* row_sp,
    int B,
    bool allow_dice) noexcept
{
    if constexpr (requires { eng.prepare_dice_batch_slots(slot_ids, row_sp, B, allow_dice); }) {
        eng.prepare_dice_batch_slots(slot_ids, row_sp, B, allow_dice);
    } else {
        (void)eng;
        (void)slot_ids;
        (void)row_sp;
        (void)B;
        (void)allow_dice;
    }
}

struct VerifyOut {
    int32_t accepted[kMaxSpecDraft] = {};
    int n_accepted = 0;
    int32_t next_tok = 0;
};

template <typename Eng>
VerifyOut engine_try_verify_dh16_tree2(
    Eng& eng,
    int64_t pending,
    const int32_t* draft_buf,
    int dk,
    int max_m,
    const hf::nemochonk::ch_dsg::LiveTokenSAM* sam,
    const std::vector<int64_t>& history,
    const std::function<int(const int32_t*, int)>& trim_barrier,
    bool return_logits,
    int top_logprobs,
    bool& out_used_tree)
{
    out_used_tree = false;
    VerifyOut out;
    if constexpr (requires {
        eng.dh16_tree2_enabled();
        eng.dh16_tree2_config();
        eng.last_draft_top2();
        eng.can_verify_tree(max_m);
        eng.verify_draft_tree(std::declval<const hf::nemochonk::dh16_tree2::TwoBranchTree&>(),
                              static_cast<int64_t*>(nullptr), static_cast<int*>(nullptr),
                              return_logits, top_logprobs);
    }) {
        if (!eng.dh16_tree2_enabled()) return out;
        const auto& cfg = eng.dh16_tree2_config();
        const auto& top2 = eng.last_draft_top2();
        if (!top2.should_branch(cfg)) return out;
        // Require Branch A root to agree with draft_buf[0] (never override pointer-copy / barrier-trimmed draft).
        if (dk < 1 || draft_buf[0] != top2.tok1) return out;
        int32_t b_tok2[1] = {top2.tok2};
        if (trim_barrier(b_tok2, 1) != 1) return out;

        const int cap_m = std::min(max_m, cfg.allow_m6 ? 6 : 5);
        if (!eng.can_verify_tree(cap_m)) return out;

        int32_t a_cont[hf::nemochonk::dh16_tree2::kMaxTreeM] = {};
        const int a_cont_len = std::max(0, std::min(dk - 1, cap_m - 2));
        for (int i = 0; i < a_cont_len; ++i) a_cont[i] = draft_buf[1 + i];

        int32_t b_cont[hf::nemochonk::dh16_tree2::kMaxTreeM] = {};
        int b_cont_len = 0;
        double b_cont_prob = static_cast<double>(cfg.alpha_cont_default);
        if (sam != nullptr && !sam->empty()) {
            int32_t tail[16] = {};
            const size_t n_h = std::min<size_t>(history.size(), 15u);
            const size_t h_off = history.size() - n_h;
            for (size_t i = 0; i < n_h; ++i) tail[i] = static_cast<int32_t>(history[h_off + i]);
            tail[n_h] = top2.tok2;
            int b_ml = 0;
            b_cont_len = sam->query_continuation(tail, n_h + 1, /*min_match_len=*/2, /*max_draft_k=*/2, b_cont, &b_ml);
            b_cont_len = trim_barrier(b_cont, b_cont_len);
            if (b_cont_len > 0) b_cont_prob = static_cast<double>(cfg.sam_cont_prob);
        }

        const auto tree = hf::nemochonk::dh16_tree2::build_optimal_2branch_tree(
            pending, top2, a_cont, a_cont_len, b_cont, b_cont_len, cap_m,
            static_cast<double>(cfg.alpha_cont_default), b_cont_prob);
        if (!tree.valid() || !eng.can_verify_tree(tree.M)) return out;

        int64_t acc64[hf::nemochonk::dh16_tree2::kMaxTreeM] = {};
        int n_acc = 0;
        const NemoChonkVerifyResult vr = eng.verify_draft_tree(
            tree, acc64, &n_acc, return_logits, top_logprobs);
        out.n_accepted = std::clamp(n_acc, 0, static_cast<int>(hf::nemochonk::dh16_tree2::kMaxTreeM));
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[static_cast<size_t>(i)] = static_cast<int32_t>(acc64[i]);
        }
        out.next_tok = vr.next_token;
        out_used_tree = true;
    } else {
        (void)eng; (void)pending; (void)draft_buf; (void)dk; (void)max_m;
        (void)sam; (void)history; (void)trim_barrier; (void)return_logits; (void)top_logprobs;
    }
    return out;
}

// Wave-99 Patch 01: UAM-Tree x WSS-MoE Balanced M=6 Sibling Tree (`A3B2`) dispatch helper.
// Strictly opt-in behind NEFON_UAM_TREE_A3B2=1; fail-closed when OFF, when cost-benefit gate
// rejects, or when engine tree-verify path is unavailable (e.g. can_verify_tree(6) == false).
template <typename Eng>
VerifyOut engine_try_verify_uam_tree_a3b2(
    Eng& eng,
    bool uam_enabled,
    bool wss_moe_enabled,
    float wss_moe_eps,
    const CostBasedDraftPlanner* evict_planner,
    int64_t pending,
    const int32_t* draft_buf,
    int dk,
    const hf::nemochonk::ch_dsg::LiveTokenSAM* sam,
    const std::vector<int64_t>& history,
    const std::function<int(const int32_t*, int)>& trim_barrier,
    bool return_logits,
    int top_logprobs,
    bool& out_used_tree,
    bool& out_gate_rejected,
    int& out_win_branch)
{
    out_used_tree = false;
    out_gate_rejected = false;
    out_win_branch = 0;
    VerifyOut out;
    if (!uam_enabled) return out;

    if constexpr (requires {
        eng.last_draft_top2();
        eng.can_verify_tree(hf::nemochonk::uam_tree::kNumNodes);
        eng.verify_draft_tree(std::declval<const hf::nemochonk::dh16_tree2::TwoBranchTree&>(),
                              static_cast<int64_t*>(nullptr), static_cast<int*>(nullptr),
                              return_logits, top_logprobs);
    }) {
        if (!eng.can_verify_tree(hf::nemochonk::uam_tree::kNumNodes)) return out;
        const auto& top2 = eng.last_draft_top2();
        if (!top2.finite_valid() || dk < hf::nemochonk::uam_tree::kBranchALen ||
            draft_buf[0] != top2.tok1) {
            return out;
        }
        int32_t b_tok2[1] = {top2.tok2};
        if (trim_barrier(b_tok2, 1) != 1) return out;

        int32_t b_cont[2] = {};
        int b_cont_len = 0;
        float b_cont_prob = hf::nemochonk::uam_tree::kDefaultContProb;
        if (sam != nullptr && !sam->empty()) {
            int32_t tail[16] = {};
            const size_t n_h = std::min<size_t>(history.size(), 15u);
            const size_t h_off = history.size() - n_h;
            for (size_t i = 0; i < n_h; ++i) tail[i] = static_cast<int32_t>(history[h_off + i]);
            tail[n_h] = top2.tok2;
            int b_ml = 0;
            b_cont_len = sam->query_continuation(tail, n_h + 1, /*min_match_len=*/2, /*max_draft_k=*/1, b_cont, &b_ml);
            b_cont_len = trim_barrier(b_cont, b_cont_len);
            if (b_cont_len > 0) b_cont_prob = 0.78f;
        }
        // Fail-closed: A3B2 requires a valid second-level sibling token b2 (never invent dummy tokens).
        if (b_cont_len < 1 || b_cont[0] < 0) return out;

        hf::nemochonk::uam_tree::UamTreeGateInput gin{};
        gin.enabled = true;
        gin.wss_moe_enabled = wss_moe_enabled;
        gin.wss_moe_eps = wss_moe_eps;
        gin.p_top1 = top2.p1;
        gin.p_top2 = top2.p2;
        gin.b_cont = b_cont_prob;
        bool gate_ok = hf::nemochonk::uam_tree::should_use_uam_tree_a3b2(gin);
        if (gate_ok && evict_planner != nullptr) {
            const auto adv = evict_planner->evaluate_uam_tree_a3b2(
                /*enabled=*/true, wss_moe_enabled, wss_moe_eps,
                top2.p1, top2.p2, /*embed_cos=*/0.0f, b_cont_prob);
            gate_ok = adv.recommend_a3b2;
        }
        if (!gate_ok) {
            out_gate_rejected = true;
            return out;
        }

        const auto a3b2 = hf::nemochonk::uam_tree::UamTreeA3B2::build(
            pending,
            draft_buf[0], draft_buf[1], draft_buf[2],
            top2.tok2, b_cont[0]);
        if (!a3b2.valid()) return out;
        const auto tree = a3b2.to_dh16_two_branch_tree();
        if (!tree.valid() || !eng.can_verify_tree(tree.M)) return out;

        int64_t acc64[hf::nemochonk::dh16_tree2::kMaxTreeM] = {};
        int n_acc = 0;
        const NemoChonkVerifyResult vr = eng.verify_draft_tree(
            tree, acc64, &n_acc, return_logits, top_logprobs);
        out.n_accepted = std::clamp(n_acc, 0, static_cast<int>(hf::nemochonk::dh16_tree2::kMaxTreeM));
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[static_cast<size_t>(i)] = static_cast<int32_t>(acc64[i]);
        }
        out.next_tok = vr.next_token;
        out_used_tree = true;
        if (out.n_accepted > 0) {
            out_win_branch = (out.accepted[0] == top2.tok2) ? 2 : 1;
        }
    } else {
        (void)eng; (void)wss_moe_enabled; (void)wss_moe_eps; (void)evict_planner;
        (void)pending; (void)draft_buf; (void)dk; (void)sam; (void)history;
        (void)trim_barrier; (void)return_logits; (void)top_logprobs;
    }
    return out;
}

template <typename Eng>
constexpr bool engine_verify_draft_supports_topk_logprobs() noexcept {
    return (requires(Eng& e, int32_t pending, const int32_t* draft32, int k, bool return_logits, int top_logprobs) {
                e.verify_draft_tokens(pending, draft32, k, return_logits, top_logprobs);
            }) ||
           (requires(Eng& e, int64_t pending, const int64_t* draft64, int k, bool return_logits, int top_logprobs) {
                e.verify_draft_tokens(pending, draft64, k, return_logits, top_logprobs);
            });
}

template <typename Eng>
VerifyOut engine_verify_draft(Eng& eng,
                              int64_t pending,
                              const int32_t* draft32,
                              int k,
                              int pre_pos,
                              bool return_logits,
                              int top_logprobs = 0) {
    VerifyOut out;
    auto invoke = [&]() {
        if (top_logprobs > 0) {
            if constexpr (requires { eng.verify_draft_tokens(static_cast<int32_t>(pending), draft32, k, return_logits, top_logprobs); }) {
                return eng.verify_draft_tokens(static_cast<int32_t>(pending), draft32, k, return_logits, top_logprobs);
            } else if constexpr (requires { eng.verify_draft_tokens(pending, static_cast<const int64_t*>(nullptr), k, return_logits, top_logprobs); }) {
                std::vector<int64_t> d64(draft32, draft32 + k);
                return eng.verify_draft_tokens(pending, d64.data(), k, return_logits, top_logprobs);
            }
        }
        if constexpr (requires { eng.verify_draft_tokens(static_cast<int32_t>(pending), draft32, k, return_logits); }) {
            return eng.verify_draft_tokens(static_cast<int32_t>(pending), draft32, k, return_logits);
        } else if constexpr (requires { eng.verify_draft_tokens(pending, static_cast<const int64_t*>(nullptr), k, return_logits); }) {
            std::vector<int64_t> d64(draft32, draft32 + k);
            return eng.verify_draft_tokens(pending, d64.data(), k, return_logits);
        } else if constexpr (requires { eng.verify_draft_tokens(static_cast<int32_t>(pending), std::vector<int32_t>{}, k, return_logits); }) {
            std::vector<int32_t> d32(draft32, draft32 + k);
            return eng.verify_draft_tokens(static_cast<int32_t>(pending), d32, k, return_logits);
        } else {
            std::vector<int64_t> d64(draft32, draft32 + k);
            return eng.verify_draft_tokens(pending, d64, k, return_logits);
        }
    };

    auto vr = invoke();
    using R = decltype(vr);
    if constexpr (std::is_integral_v<R>) {
        out.next_tok = static_cast<int32_t>(vr);
        out.n_accepted = std::clamp(eng.current_seq_len() - pre_pos - 1, 0, k);
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[i] = draft32[i];
        }
    } else if constexpr (requires { vr.tokens; vr.count; }) {
        const int cnt = std::max(1, vr.count);
        if constexpr (requires { vr.n_accepted; }) {
            out.n_accepted = std::clamp(static_cast<int>(vr.n_accepted), 0, std::min(k, cnt - 1));
        } else {
            out.n_accepted = std::clamp(cnt - 1, 0, k);
        }
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[i] = static_cast<int32_t>(vr.tokens[i]);
        }
        out.next_tok = static_cast<int32_t>(vr.tokens[cnt - 1]);
    } else if constexpr (requires { vr.accepted; vr.next_token; }) {
        out.n_accepted = std::clamp(static_cast<int>(vr.accepted), 0, k);
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[i] = draft32[i];
        }
        out.next_tok = static_cast<int32_t>(vr.next_token);
    } else if constexpr (requires { vr.n_accepted; vr.next_token; }) {
        out.n_accepted = std::clamp(static_cast<int>(vr.n_accepted), 0, k);
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[i] = draft32[i];
        }
        out.next_tok = static_cast<int32_t>(vr.next_token);
    } else if constexpr (requires { vr.n_accepted; vr.next_tok; }) {
        out.n_accepted = std::clamp(static_cast<int>(vr.n_accepted), 0, k);
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[i] = draft32[i];
        }
        out.next_tok = static_cast<int32_t>(vr.next_tok);
    } else if constexpr (requires { vr.size(); vr[0]; }) {
        const int cnt = std::max(1, static_cast<int>(vr.size()));
        out.n_accepted = std::clamp(cnt - 1, 0, k);
        for (int i = 0; i < out.n_accepted; ++i) {
            out.accepted[i] = static_cast<int32_t>(vr[static_cast<size_t>(i)]);
        }
        out.next_tok = static_cast<int32_t>(vr[static_cast<size_t>(cnt - 1)]);
    }
    return out;
}

template <typename Eng>
constexpr bool engine_has_verify_row_logits() noexcept {
    return (requires(const Eng& e, int row) { e.host_verify_logits_row(row); }) ||
           (requires(const Eng& e, int row) { e.host_logits_row(row); }) ||
           (requires(const Eng& e, int row) { e.verify_logits_row(row); }) ||
           (requires(const Eng& e) { e.host_verify_logits(); });
}

template <typename Eng>
constexpr bool engine_has_gpu_topk_logprobs_api() noexcept {
    return requires(const Eng& ce) {
        { ce.gpu_topk_logprobs_enabled() } -> std::convertible_to<bool>;
        { ce.host_verify_topk_logprobs() } -> std::convertible_to<const TopKLogprobRowOut*>;
    };
}

template <typename Eng>
bool engine_gpu_topk_lp_enabled(const Eng& eng) noexcept {
    if constexpr (engine_has_gpu_topk_logprobs_api<Eng>()) {
        return eng.gpu_topk_logprobs_enabled();
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
const TopKLogprobRowOut* engine_verify_topk_logprob_row(const Eng& eng, int row) noexcept {
    if (row < 0) return nullptr;
    if constexpr (engine_has_gpu_topk_logprobs_api<Eng>()) {
        const TopKLogprobRowOut* rows = eng.host_verify_topk_logprobs();
        return rows ? (rows + row) : nullptr;
    } else {
        (void)eng;
        return nullptr;
    }
}

template <typename Eng>
constexpr bool engine_has_schnellspur_burst() noexcept {
    return requires(Eng& e, int64_t pending_tok, const int64_t* draft_ids, int draft_k,
                    schnellspur::EngineBurstOut& out) {
        { e.verify_schnellspur_burst(pending_tok, draft_ids, draft_k, out) } -> std::convertible_to<bool>;
    };
}

template <typename Eng>
constexpr bool engine_has_schnellspur_sampled_burst() noexcept {
    return requires(Eng& e, int64_t pending_tok, const int64_t* draft_ids, int draft_k,
                    const schnellspur::SampledBurstParams& sp, schnellspur::EngineBurstOut& out) {
        { e.verify_schnellspur_burst_sampled(pending_tok, draft_ids, draft_k, sp, out) } -> std::convertible_to<bool>;
    };
}

template <typename Eng>
bool engine_schnellspur_can_verify(const Eng& eng) noexcept {
    if constexpr (requires(const Eng& ce) { { ce.can_verify_schnellspur() } -> std::convertible_to<bool>; }) {
        return eng.can_verify_schnellspur();
    } else {
        (void)eng;
        return true;
    }
}

template <typename Eng>
bool engine_schnellspur_can_verify_v4(const Eng& eng, int draft_k) noexcept {
    if constexpr (requires(const Eng& ce, int k) { { ce.can_verify_schnellspur_v4(k) } -> std::convertible_to<bool>; }) {
        return eng.can_verify_schnellspur_v4(draft_k);
    } else {
        (void)eng;
        (void)draft_k;
        return false;
    }
}

template <typename Eng>
bool engine_schnellspur_mask_reserved_992_995(const Eng& eng) noexcept {
    if constexpr (requires(const Eng& ce) { { ce.mask_reserved_992_995() } -> std::convertible_to<bool>; }) {
        return eng.mask_reserved_992_995();
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
bool engine_schnellspur_can_v4_two_stage(const Eng& eng) noexcept {
    if constexpr (requires(const Eng& ce) { { ce.can_verify_schnellspur_v4_two_stage() } -> std::convertible_to<bool>; }) {
        return eng.can_verify_schnellspur_v4_two_stage();
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
int engine_verify_buf_rows(const Eng& eng) noexcept {
    if constexpr (requires(const Eng& ce) { { ce.verify_buf_rows() } -> std::convertible_to<int>; }) {
        return eng.verify_buf_rows();
    } else {
        (void)eng;
        return 7;
    }
}

template <typename Eng>
int engine_max_verify_m_cap(const Eng& eng) noexcept {
    if constexpr (requires(const Eng& ce) { { ce.max_verify_m_cap() } -> std::convertible_to<int>; }) {
        return eng.max_verify_m_cap();
    } else {
        const int vcap = eng.verify_capacity();
        const int vrows = engine_verify_buf_rows(eng);
        if (vcap <= 0 || vrows <= 1) return 0;
        return std::min({kMaxSpecDraft, vrows, vcap + 1});
    }
}

template <typename Eng>
bool engine_schnellspur_v4_enabled(const Eng& eng) noexcept {
    if constexpr (requires(const Eng& ce) { { ce.v4_loop_enabled() } -> std::convertible_to<bool>; }) {
        return eng.v4_loop_enabled();
    } else if constexpr (requires(const Eng& ce) { ce.active_v4_effort_policy(); }) {
        const auto& pol = eng.active_v4_effort_policy();
        return pol.k_micro > 1 || pol.k_macro > 1;
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
constexpr bool engine_verify_draft_sampled_supports_logits() noexcept {
    return requires(Eng& e,
                    int64_t pending,
                    const int64_t* draft64,
                    int k,
                    const NemoChonkSampleParams& sp,
                    bool return_logits) {
        e.verify_draft_tokens_sampled(pending, draft64, k, sp, return_logits);
    };
}

template <typename Eng>
constexpr bool engine_verify_draft_sampled_supports_topk_logprobs() noexcept {
    return requires(Eng& e,
                    int64_t pending,
                    const int64_t* draft64,
                    int k,
                    const NemoChonkSampleParams& sp,
                    bool return_logits,
                    int top_logprobs) {
        e.verify_draft_tokens_sampled(pending, draft64, k, sp, return_logits, top_logprobs);
    };
}

template <typename Eng>
NemoChonkVerifyResult engine_verify_draft_sampled(Eng& eng,
                                                  int64_t pending,
                                                  const int64_t* draft64,
                                                  int k,
                                                  const NemoChonkSampleParams& sp,
                                                  bool return_logits,
                                                  int top_logprobs = 0) {
    if constexpr (engine_verify_draft_sampled_supports_topk_logprobs<Eng>()) {
        return eng.verify_draft_tokens_sampled(pending, draft64, k, sp, return_logits, top_logprobs);
    } else if constexpr (engine_verify_draft_sampled_supports_logits<Eng>()) {
        (void)top_logprobs;
        return eng.verify_draft_tokens_sampled(pending, draft64, k, sp, return_logits);
    } else {
        (void)return_logits;
        (void)top_logprobs;
        return eng.verify_draft_tokens_sampled(pending, draft64, k, sp);
    }
}

template <typename Eng>
const float* engine_verify_row_logits(const Eng& eng, int row, int vocab_size) noexcept {
    if (row < 0 || vocab_size <= 0) return nullptr;
    if constexpr (requires { eng.host_verify_logits_row(row); }) {
        return eng.host_verify_logits_row(row);
    } else if constexpr (requires { eng.host_logits_row(row); }) {
        return eng.host_logits_row(row);
    } else if constexpr (requires { eng.verify_logits_row(row); }) {
        return eng.verify_logits_row(row);
    } else if constexpr (requires { eng.host_verify_logits(); }) {
        const float* base = eng.host_verify_logits();
        if (!base) return nullptr;
        return base + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
    } else {
        (void)eng;
        return nullptr;
    }
}

template <typename Eng>
void engine_try_load_session(Eng& eng, const std::string& path) {
    if (path.empty()) return;
    if constexpr (requires { eng.load_session(path); }) {
        (void)eng.load_session(path);
    }
}

template <typename Eng>
void engine_try_save_session(Eng& eng, const std::string& path) {
    if (path.empty()) return;
    if constexpr (requires { eng.save_session(path); }) {
        (void)eng.save_session(path);
    }
}

template <typename Eng>
constexpr bool engine_supports_batch_decode() noexcept {
    return requires(const Eng& ce,
                    Eng& e,
                    const int32_t* slot_ids,
                    const int64_t* tokens,
                    const int32_t* suffix_lens,
                    const NemoChonkSampleParams* row_sp,
                    int32_t* out_tokens,
                    int slot,
                    uint8_t phase) {
        ce.max_batch_slots();
        ce.batch_suffix_cap();
        e.fork_batch_slots_from_live(slot_ids, int{});
        e.set_batch_slot_phase(slot, phase);
        e.forward_batch_decode(slot_ids, tokens, suffix_lens, int{}, int{}, bool{}, row_sp, out_tokens);
    };
}

template <typename Eng>
int engine_max_batch_slots(const Eng& eng) noexcept {
    if constexpr (requires { eng.max_batch_slots(); }) {
        return std::max(1, static_cast<int>(eng.max_batch_slots()));
    } else {
        (void)eng;
        return 1;
    }
}

template <typename Eng>
int engine_batch_suffix_cap(const Eng& eng) noexcept {
    if constexpr (requires { eng.batch_suffix_cap(); }) {
        return std::max(0, static_cast<int>(eng.batch_suffix_cap()));
    } else {
        (void)eng;
        return 0;
    }
}

template <typename Eng>
void engine_fork_batch_slots(Eng& eng, const int32_t* slot_ids, int B) {
    if constexpr (requires { eng.fork_batch_slots_from_live(slot_ids, B); }) {
        eng.fork_batch_slots_from_live(slot_ids, B);
    } else {
        (void)eng;
        (void)slot_ids;
        (void)B;
        throw std::runtime_error("NemoChonkEngine batch decode API unavailable");
    }
}

template <typename Eng>
void engine_set_batch_slot_phase(Eng& eng, int slot, uint8_t phase) noexcept {
    if constexpr (requires { eng.set_batch_slot_phase(slot, phase); }) {
        eng.set_batch_slot_phase(slot, phase);
    } else {
        (void)eng;
        (void)slot;
        (void)phase;
    }
}

template <typename Eng>
void engine_set_batch_slot_decensor_think(Eng& eng, int slot, bool in_think) noexcept {
    if constexpr (requires { eng.set_batch_slot_decensor_think(slot, in_think); }) {
        eng.set_batch_slot_decensor_think(slot, in_think);
    } else {
        (void)eng;
        (void)slot;
        (void)in_think;
    }
}

template <typename Eng>
void engine_set_batch_slot_v4_skip(Eng& eng, int slot, bool skip) noexcept {
    if constexpr (requires { eng.set_batch_slot_v4_skip(slot, skip); }) {
        eng.set_batch_slot_v4_skip(slot, skip);
    } else {
        (void)eng;
        (void)slot;
        (void)skip;
    }
}

template <typename Eng>
void engine_set_batch_slot_stop_tok(Eng& eng, int slot, int32_t stop_tok) noexcept {
    if constexpr (requires { eng.set_batch_slot_stop_tok(slot, stop_tok); }) {
        eng.set_batch_slot_stop_tok(slot, stop_tok);
    } else {
        (void)eng;
        (void)slot;
        (void)stop_tok;
    }
}

template <typename Eng>
void engine_forward_batch_decode(Eng& eng,
                                 const int32_t* slot_ids,
                                 const int64_t* tokens,
                                 const int32_t* suffix_lens,
                                 int shared_prefix_len,
                                 int B,
                                 bool all_greedy,
                                 const NemoChonkSampleParams* row_sp,
                                 int32_t* out_tokens) {
    if constexpr (requires {
            eng.forward_batch_decode(
                slot_ids, tokens, suffix_lens, shared_prefix_len, B, all_greedy, row_sp, out_tokens);
        }) {
        eng.forward_batch_decode(
            slot_ids, tokens, suffix_lens, shared_prefix_len, B, all_greedy, row_sp, out_tokens);
    } else {
        (void)eng;
        (void)slot_ids;
        (void)tokens;
        (void)suffix_lens;
        (void)shared_prefix_len;
        (void)B;
        (void)all_greedy;
        (void)row_sp;
        (void)out_tokens;
        throw std::runtime_error("NemoChonkEngine batch decode API unavailable");
    }
}

// W29-4: batch decode variant that asks the engine to copy per-slot logits into
// host_verify_logits_rows() when supported (DeepConf telemetry/pruning on the
// plain forward_batch_decode path, i.e. without Batch-MTP logprob rows).
template <typename Eng>
bool engine_forward_batch_decode_with_logits(Eng& eng,
                                             const int32_t* slot_ids,
                                             const int64_t* tokens,
                                             const int32_t* suffix_lens,
                                             int shared_prefix_len,
                                             int B,
                                             bool all_greedy,
                                             const NemoChonkSampleParams* row_sp,
                                             int32_t* out_tokens) {
    if constexpr (requires {
            eng.forward_batch_decode(slot_ids, tokens, suffix_lens, shared_prefix_len,
                                     B, all_greedy, row_sp, out_tokens, true);
        }) {
        eng.forward_batch_decode(slot_ids, tokens, suffix_lens, shared_prefix_len,
                                 B, all_greedy, row_sp, out_tokens, true);
        return true;
    } else {
        engine_forward_batch_decode(eng, slot_ids, tokens, suffix_lens, shared_prefix_len,
                                    B, all_greedy, row_sp, out_tokens);
        return false;
    }
}

template <typename Eng>
constexpr bool engine_supports_batch_mtp() noexcept {
    return requires(const Eng& ce,
                    Eng& e,
                    const int32_t* slot_ids,
                    const int64_t* tokens,
                    const int64_t draft_ids[][4],
                    const int32_t* i32p,
                    const NemoChonkSampleParams* sp) {
        ce.batch_mtp_max_k();
        e.draft_mtp_batch(slot_ids, tokens, i32p, int{}, int{}, int{}, i32p);
        e.forward_batch_verify(slot_ids, tokens, draft_ids, i32p, i32p, i32p, int{}, int{}, sp, bool{}, int{});
    };
}

template <typename Eng>
int engine_batch_mtp_max_k(const Eng& eng) noexcept {
    if constexpr (requires { eng.batch_mtp_max_k(); }) {
        return std::max(0, static_cast<int>(eng.batch_mtp_max_k()));
    } else {
        (void)eng;
        return 0;
    }
}

// Only the packed Batch-MTP verify round returns per-row top-k logprobs; forward_batch_decode does not.
template <typename Eng>
bool engine_supports_batch_logprobs(const Eng& eng) noexcept {
    if constexpr (engine_supports_batch_mtp<Eng>()) {
        return engine_batch_mtp_max_k(eng) > 0 && engine_gpu_topk_lp_enabled(eng);
    } else {
        (void)eng;
        return false;
    }
}

template <typename Eng>
NemoChonkEngine::BatchMtpDraftResult engine_draft_mtp_batch(
    Eng& eng,
    const int32_t* slot_ids,
    const int64_t* last_tokens,
    const int32_t* mtp_suffix_lens,
    int shared_prefix_len,
    int B,
    int max_k,
    const int32_t* slot_max_k_override)
{
    if constexpr (requires {
            eng.draft_mtp_batch(slot_ids, last_tokens, mtp_suffix_lens,
                                shared_prefix_len, B, max_k, slot_max_k_override);
        }) {
        return eng.draft_mtp_batch(slot_ids, last_tokens, mtp_suffix_lens,
                                   shared_prefix_len, B, max_k, slot_max_k_override);
    } else {
        (void)eng;
        (void)slot_ids;
        (void)last_tokens;
        (void)mtp_suffix_lens;
        (void)shared_prefix_len;
        (void)B;
        (void)max_k;
        (void)slot_max_k_override;
        return NemoChonkEngine::BatchMtpDraftResult{};
    }
}

template <typename Eng>
NemoChonkEngine::BatchMtpVerifyResult engine_forward_batch_verify(
    Eng& eng,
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
    int top_logprobs_k)
{
    if constexpr (requires {
            eng.forward_batch_verify(slot_ids, pending_tokens, draft_ids, draft_k,
                                     suffix_lens, mtp_suffix_lens, shared_prefix_len, B,
                                     slot_sample_params, want_topk_logprobs, top_logprobs_k);
        }) {
        return eng.forward_batch_verify(slot_ids, pending_tokens, draft_ids, draft_k,
                                        suffix_lens, mtp_suffix_lens, shared_prefix_len, B,
                                        slot_sample_params, want_topk_logprobs, top_logprobs_k);
    } else {
        (void)eng;
        (void)slot_ids;
        (void)pending_tokens;
        (void)draft_ids;
        (void)draft_k;
        (void)suffix_lens;
        (void)mtp_suffix_lens;
        (void)shared_prefix_len;
        (void)B;
        (void)slot_sample_params;
        (void)want_topk_logprobs;
        (void)top_logprobs_k;
        throw std::runtime_error("NemoChonkEngine batch-MTP API unavailable");
    }
}

// Wave-78 T2 (Neon #4 Bug V2): effort=max / persistent run the full V4 3x1 with every Wave-74/76A
// fusion unlocked. can_fuse_c2_r3, fold_m2_wr and v4_fuse_combine all require tau == 0 (no
// restore_rows / row_gate); the former 0.095f bought 0.0% early-stop post-spill (15800/28290 still
// gate on !pageable_8m_runtime_active()) while spawning 16 restore kernels per round
// (+0.9..1.2 ms/round). This matches v4_nested::resolve_v4_effort_policy(Max).pre_block2_tau == 0.
// An explicit NEFON_V4_PRE_BLOCK2_TAU still wins inside the engine; NEFON_V4_MAX_AUTO_TAU
// (0..1, default 0) is the opt-out back to a gated max.
static float resolve_v4_max_auto_tau() noexcept {
    static const float v = []() {
        const char* s = hf::env::get("NEFON_V4_MAX_AUTO_TAU");
        if (!s || !s[0]) return 0.0f;
        const float f = std::strtof(s, nullptr);
        return std::isfinite(f) ? std::clamp(f, 0.0f, 1.0f) : 0.0f;
    }();
    return v;
}

// Wave-64/65: map normalized reasoning_effort (+ persistent_mode) via v4_nested::parse_v4_effort_tier
// to V4EffortTier, locked PreBlock2Gate effort scalar [0..1], and calibrated auto tau
// (when NEFON_V4_PRE_BLOCK2_TAU is unset).
static hf::nemochonk::v4_nested::V4EffortTier resolve_v4_effort_scalar_and_tau(
    const std::string& effort, bool persistent_mode,
    float& out_effort_scalar, float& out_auto_tau) noexcept
{
    using hf::nemochonk::v4_nested::V4EffortTier;
    V4EffortTier tier = V4EffortTier::Medium;
    if (effort == "none") {
        tier = V4EffortTier::None;
    } else if (persistent_mode) {
        tier = V4EffortTier::Persistent;
    } else if (!hf::nemochonk::v4_nested::parse_v4_effort_tier(effort, tier)) {
        tier = V4EffortTier::Medium;
    } else if (effort.empty()) {
        tier = V4EffortTier::Medium;
    }
    const auto pol = hf::nemochonk::v4_nested::resolve_v4_effort_policy(tier);
    out_effort_scalar = pol.effort_scalar;
    // Wave-81 Astra §3.1: single authoritative auto-tau shared with nemochonk_v4_nested_adapter.cuh
    // (Low=0.65, High=0.375, Max/Persistent=resolve_v4_max_auto_tau() [default 0.0], None=1.0, Medium=0.635).
    out_auto_tau = hf::nemochonk::v4_nested::resolve_v4_policy_auto_tau(tier, resolve_v4_max_auto_tau());
    return tier;
}

struct GreedyBanGuard {
    NemoChonkEngine& eng;
    GreedyBanGuard(NemoChonkEngine& e, int32_t tok, int32_t tok2,
                   float effort_scalar = 0.50f, float auto_tau = 0.635f,
                   hf::nemochonk::v4_nested::V4EffortTier tier = hf::nemochonk::v4_nested::V4EffortTier::Medium)
        : eng(e) {
        eng.set_greedy_banned_token(tok);
        eng.set_greedy_banned_token2(tok2);
        eng.set_v4_request_effort_tier(tier);
        eng.set_v4_skip_request(
            (tok2 >= 0 || tier == hf::nemochonk::v4_nested::V4EffortTier::None) &&
            !(eng.v4_none_adaptive() && !eng.v4_skip_on_effort_none()));
        eng.set_v4_request_effort(effort_scalar, auto_tau);
    }
    ~GreedyBanGuard() {
        eng.set_greedy_banned_token(-1);
        eng.set_greedy_banned_token2(-1);
        eng.set_v4_skip_request(false);
        eng.set_v4_request_effort_tier(hf::nemochonk::v4_nested::V4EffortTier::Medium);
        eng.set_v4_request_effort(0.50f, 0.635f);
    }
    GreedyBanGuard(const GreedyBanGuard&) = delete;
    GreedyBanGuard& operator=(const GreedyBanGuard&) = delete;
};

struct ExtractedMoeStats {
    uint64_t vram_hits = 0;
    uint64_t ram_misses = 0;
    uint64_t nvme_misses = 0;
    uint64_t dma_bytes = 0;
    uint64_t s2_redirects = 0;
    uint64_t tail_skips = 0;
    uint64_t psr_reranks = 0;
    uint64_t m1_graphs = 0;
    uint64_t shortcut_overlaps = 0;
    size_t vram_bytes = 0;
    size_t ram_bytes = 0;
    size_t nvme_bytes = 0;
    int total_experts = 0;
    int vram_slots = 0;
    int ram_experts = 0;
    bool   mtp_outside_arena_active = false;
    size_t mtp_outside_arena_bytes  = 0;
    double mtp_outside_probe_gbs    = 0.0;
    int    mtp_experts_resident     = 0;
    int    mtp_experts_total        = 0;
};

template <typename MoeStatsObj>
ExtractedMoeStats extract_moe_stats_fields(const MoeStatsObj& ms) {
    ExtractedMoeStats s;
    if constexpr (requires { ms.hits_vram; }) s.vram_hits = ms.hits_vram;
    else if constexpr (requires { ms.vram_hits; }) s.vram_hits = ms.vram_hits;
    if constexpr (requires { ms.hits_ram; }) s.ram_misses = ms.hits_ram;
    else if constexpr (requires { ms.ram_misses; }) s.ram_misses = ms.ram_misses;
    else if constexpr (requires { ms.ram_hits; }) s.ram_misses = ms.ram_hits;
    if constexpr (requires { ms.hits_nvme; }) s.nvme_misses = ms.hits_nvme;
    else if constexpr (requires { ms.nvme_misses; }) s.nvme_misses = ms.nvme_misses;
    if constexpr (requires { ms.dma_bytes; }) s.dma_bytes = ms.dma_bytes;
    if constexpr (requires { ms.s2_redirects; }) s.s2_redirects = ms.s2_redirects;
    if constexpr (requires { ms.tail_skips; }) s.tail_skips = ms.tail_skips;
    if constexpr (requires { ms.total_psr_reranks; }) s.psr_reranks = ms.total_psr_reranks;
    if constexpr (requires { ms.m1_graphs; }) s.m1_graphs = ms.m1_graphs;
    if constexpr (requires { ms.shortcut_overlaps; }) s.shortcut_overlaps = ms.shortcut_overlaps;
    if constexpr (requires { ms.vram_bytes; }) s.vram_bytes = ms.vram_bytes;
    if constexpr (requires { ms.ram_bytes; }) s.ram_bytes = ms.ram_bytes;
    if constexpr (requires { ms.nvme_bytes; }) s.nvme_bytes = ms.nvme_bytes;
    if constexpr (requires { ms.total_experts; }) s.total_experts = ms.total_experts;
    if constexpr (requires { ms.vram_slots; }) s.vram_slots = ms.vram_slots;
    if constexpr (requires { ms.ram_experts; }) s.ram_experts = ms.ram_experts;
    if constexpr (requires { ms.mtp_outside_arena_active; }) s.mtp_outside_arena_active = ms.mtp_outside_arena_active;
    if constexpr (requires { ms.mtp_outside_arena_bytes; }) s.mtp_outside_arena_bytes = ms.mtp_outside_arena_bytes;
    if constexpr (requires { ms.mtp_outside_probe_gbs; }) s.mtp_outside_probe_gbs = ms.mtp_outside_probe_gbs;
    if constexpr (requires { ms.mtp_experts_resident; }) s.mtp_experts_resident = ms.mtp_experts_resident;
    if constexpr (requires { ms.mtp_experts_total; }) s.mtp_experts_total = ms.mtp_experts_total;
    return s;
}

template <typename Eng>
ExtractedMoeStats get_moe_stats(const Eng& eng) {
    return extract_moe_stats_fields(eng.moe_stats());
}

template <typename Eng>
ExtractedMoeStats get_cached_moe_stats(const Eng& eng) {
    if constexpr (requires { eng.cached_moe_stats(); }) {
        return extract_moe_stats_fields(eng.cached_moe_stats());
    } else {
        return extract_moe_stats_fields(eng.moe_stats());
    }
}

struct ExtractedPrefixStats {
    bool enabled = false;
    int live_slots = 0;
    int max_slots = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t saves = 0;
    size_t cached_tokens = 0;
    size_t saved_tokens = 0;
    size_t evictions = 0;
    size_t disk_hits = 0;
    size_t ram_bytes = 0;
};

template <typename Eng>
ExtractedPrefixStats get_prefix_stats(const Eng& eng) {
    ExtractedPrefixStats s;
    const auto ps = eng.prefix_cache_stats();
    if constexpr (requires { ps.enabled; }) s.enabled = ps.enabled;
    if constexpr (requires { ps.live_slots; }) s.live_slots = ps.live_slots;
    if constexpr (requires { ps.max_slots; }) s.max_slots = ps.max_slots;
    if constexpr (requires { ps.hits; }) s.hits = ps.hits;
    if constexpr (requires { ps.misses; }) s.misses = ps.misses;
    if constexpr (requires { ps.saves; }) s.saves = ps.saves;
    if constexpr (requires { ps.cached_tokens; }) s.cached_tokens = ps.cached_tokens;
    if constexpr (requires { ps.saved_tokens; }) s.saved_tokens = ps.saved_tokens;
    if constexpr (requires { ps.evictions; }) s.evictions = ps.evictions;
    if constexpr (requires { ps.disk_hits; }) s.disk_hits = ps.disk_hits;
    if constexpr (requires { ps.ram_bytes; }) s.ram_bytes = ps.ram_bytes;
    return s;
}

// ============================================================================
// ThinkBudget & ToolChoiceForce (Mistral-5 [THINK]..[/THINK] & [TOOL_CALLS])
// ============================================================================

struct ThinkBudget {
    bool enabled = false;
    bool in_think = false;
    ThinkBudgetMode mode = ThinkBudgetMode::Off;
    int limit = -1; // -1 = unlimited, 0 = zero think (direct answer), >0 = finite cap
    int used = 0;
    int64_t open_id = 34;
    int64_t close_id = 35;
    int64_t tool_calls_id = -1;
    std::vector<int64_t> forced;
    std::vector<int64_t> early_close_forced;
    std::vector<int64_t> think_loop_close_forced;
    bool fired = false;

    static ThinkBudget make(bool thinking_enabled,
                            int cfg_budget,
                            int client_budget,
                            int max_tokens,
                            const TekkenTokenizer& tok,
                            bool has_tools = false) {
        ThinkBudget b;
        if (!thinking_enabled) {
            b.mode = ThinkBudgetMode::Off;
            b.limit = 0;
            return b;
        }
        b.enabled = true;
        b.open_id = tok.think_open_id();
        b.close_id = tok.think_close_id();
        b.tool_calls_id = has_tools ? tok.tool_calls_id() : -1;
        // Avoid a close-cost cliff right above 256: keep the short phrase until max_tokens >= 512.
        const char* close_phrase = (max_tokens < 512)
            ? "\n[/THINK]"
            : "\n\nI have reached my thinking budget, so I will stop reasoning here and act on what I have.\n[/THINK]";
        const std::vector<int64_t> close_toks = tok.tokenize_segment(close_phrase, /*allow_special=*/true);
        const int close_cost = static_cast<int>(close_toks.size());
        const ThinkBudgetPlan plan =
            resolve_think_budget_plan(true, cfg_budget, client_budget, max_tokens, close_cost);
        b.mode = plan.mode;
        b.limit = plan.limit;
        if (plan.is_unlimited()) return b;
        b.forced = close_toks;
        return b;
    }

    void ensure_early_close_tokens(const TekkenTokenizer& tok) {
        if (early_close_forced.empty()) {
            early_close_forced = tok.tokenize_segment("\n[/THINK]", /*allow_special=*/true);
        }
        if (think_loop_close_forced.empty()) {
            think_loop_close_forced = tok.tokenize_segment("\n\n[/THINK]", /*allow_special=*/true);
        }
    }

    void observe(int64_t t) {
        if (!enabled) return;
        if (t == open_id) {
            in_think = true;
        } else if (t == close_id) {
            in_think = false;
        } else if (in_think) {
            ++used;
        }
    }

    bool due() const {
        if (!enabled || !in_think || mode == ThinkBudgetMode::Unlimited) return false;
        if (mode == ThinkBudgetMode::Zero || mode == ThinkBudgetMode::Off) return true;
        return limit >= 0 && used >= limit;
    }

    // Think tokens left before due() fires; INT_MAX while unlimited.
    int remaining() const {
        if (!enabled || !in_think || mode == ThinkBudgetMode::Unlimited) {
            return std::numeric_limits<int>::max();
        }
        if (mode == ThinkBudgetMode::Zero || mode == ThinkBudgetMode::Off) return 0;
        return std::max(0, limit - used);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close_with(NemoChonkEngine& eng,
                          int64_t& pending,
                          int max_ctx,
                          EvalNextFn&& eval_next,
                          EmitFn&& emit,
                          const std::vector<int64_t>& close_toks,
                          const std::vector<int64_t>* extra_after = nullptr,
                          PendingForceCloseKind pending_kind = PendingForceCloseKind::AlreadyEmitted) {
        return think_force_close_exec(
            eng, pending, max_ctx,
            std::forward<EvalNextFn>(eval_next),
            std::forward<EmitFn>(emit),
            close_toks, extra_after, pending_kind,
            in_think, fired, close_id, /*tool_calls_id=*/-1);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close_after_emitted(NemoChonkEngine& eng,
                                   int64_t& pending,
                                   int max_ctx,
                                   EvalNextFn&& eval_next,
                                   EmitFn&& emit,
                                   const std::vector<int64_t>& close_toks,
                                   const std::vector<int64_t>* extra_after = nullptr) {
        return force_close_with(
            eng, pending, max_ctx,
            std::forward<EvalNextFn>(eval_next),
            std::forward<EmitFn>(emit),
            close_toks, extra_after, PendingForceCloseKind::AlreadyEmitted);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close_replace_unemitted(NemoChonkEngine& eng,
                                       int64_t& pending,
                                       int max_ctx,
                                       EvalNextFn&& eval_next,
                                       EmitFn&& emit,
                                       const std::vector<int64_t>& close_toks,
                                       const std::vector<int64_t>* extra_after = nullptr) {
        return force_close_with(
            eng, pending, max_ctx,
            std::forward<EvalNextFn>(eval_next),
            std::forward<EmitFn>(emit),
            close_toks, extra_after, PendingForceCloseKind::UnemittedCandidate);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close(NemoChonkEngine& eng,
                     int64_t& pending,
                     int max_ctx,
                     EvalNextFn&& eval_next,
                     EmitFn&& emit,
                     const std::vector<int64_t>* extra_after = nullptr) {
        return force_close_after_emitted(eng, pending, max_ctx, std::forward<EvalNextFn>(eval_next),
                                         std::forward<EmitFn>(emit), forced, extra_after);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close_early(NemoChonkEngine& eng,
                           int64_t& pending,
                           int max_ctx,
                           EvalNextFn&& eval_next,
                           EmitFn&& emit,
                           const std::vector<int64_t>* extra_after = nullptr) {
        const auto& toks = early_close_forced.empty() ? forced : early_close_forced;
        return force_close_after_emitted(eng, pending, max_ctx, std::forward<EvalNextFn>(eval_next),
                                         std::forward<EmitFn>(emit), toks, extra_after);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close_early_replace_unemitted(NemoChonkEngine& eng,
                                             int64_t& pending,
                                             int max_ctx,
                                             EvalNextFn&& eval_next,
                                             EmitFn&& emit,
                                             const std::vector<int64_t>* extra_after = nullptr) {
        const auto& toks = early_close_forced.empty() ? forced : early_close_forced;
        return force_close_replace_unemitted(eng, pending, max_ctx, std::forward<EvalNextFn>(eval_next),
                                             std::forward<EmitFn>(emit), toks, extra_after);
    }

    template <class EvalNextFn, class EmitFn>
    bool force_close_think_loop(NemoChonkEngine& eng,
                                int64_t& pending,
                                int max_ctx,
                                EvalNextFn&& eval_next,
                                EmitFn&& emit,
                                const std::vector<int64_t>* extra_after = nullptr) {
        const auto& toks = !think_loop_close_forced.empty()
            ? think_loop_close_forced
            : (early_close_forced.empty() ? forced : early_close_forced);
        return force_close_after_emitted(eng, pending, max_ctx, std::forward<EvalNextFn>(eval_next),
                                         std::forward<EmitFn>(emit), toks, extra_after);
    }
};

struct ToolChoiceForce {
    bool waiting_close = false;
    bool triggered = false;
    int64_t open_id = 34;
    int64_t close_id = 35;
    std::vector<int64_t> tokens;

    static ToolChoiceForce make(bool thinking_enabled,
                                const std::vector<int64_t>& forced_ids,
                                const TekkenTokenizer& tok) {
        ToolChoiceForce f;
        if (thinking_enabled && !forced_ids.empty()) {
            f.waiting_close = true;
            f.open_id = tok.think_open_id();
            f.close_id = tok.think_close_id();
            f.tokens = forced_ids;
        }
        return f;
    }

    bool active() const { return waiting_close; }
    bool due() const { return triggered && !tokens.empty(); }

    void observe(int64_t tok_id, int emitted_count) {
        if (!waiting_close) return;
        if (tok_id == close_id) {
            waiting_close = false;
            triggered = true;
        } else if (emitted_count == 1 && tok_id != open_id) {
            // Model skipped [THINK] on token 0; do not wait indefinitely for [/THINK].
            waiting_close = false;
        }
    }

    const std::vector<int64_t>* consume_for_think_close() {
        if (!waiting_close) return nullptr;
        waiting_close = false;
        triggered = false;
        return &tokens;
    }

    template <class EvalNextFn, class EmitFn>
    bool inject(NemoChonkEngine& eng,
                int64_t& pending,
                int max_ctx,
                EvalNextFn&& eval_next,
                EmitFn&& emit) {
        triggered = false;
        if (tokens.empty()) return true;
        std::vector<int64_t> seq;
        seq.reserve(tokens.size() + 1);
        seq.push_back(pending);
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        if (eng.current_seq_len() + static_cast<int>(seq.size()) + 1 > max_ctx) return false;

        int64_t next_tok = 0;
        for (size_t i = 0; i < seq.size(); ++i) {
            const bool is_last = (i + 1 == seq.size());
            next_tok = eval_next(seq[i], eng.current_seq_len(), is_last);
        }
        for (int64_t t : tokens) {
            if (!emit(t)) return false;
        }
        pending = next_tok;
        return true;
    }
};

// O(1) Rolling-Hash Suffix / Prompt-Lookup Drafter (PLD) over the ENTIRE 256K prompt + history!
// 2-way associative 32K-bucket hash tables for 4-gram and 3-gram end-positions (<512 KiB, L2-resident):
//   - build() indexes 200K tokens in ~0.5 ms once before decode;
//   - push_pos() updates in ~5 ns per emitted token;
//   - draft() finds exact 4..6-gram (or 3-gram) matches anywhere in the 256K prompt in <1 us;
//   - extend() appends lossless suffix continuations onto MTP drafts up to K=6 at ZERO GPU cost!
class PromptSuffixIndex {
public:
    static constexpr uint32_t kBuckets = 1u << 20; // 2 x 8 MiB host RAM; 32,768 buckets forgot most 4-grams after ~64K tokens
    static constexpr uint32_t kMask = kBuckets - 1u;
    static constexpr int32_t kEmpty = -1;
    static constexpr int kMaxMatchLen = 32; // Opus #20: matched_len >= 32 hits 8 more tokens at 81% vs 16% at 6-7

    struct Slot2 {
        int32_t p0 = kEmpty; // most recent end index
        int32_t p1 = kEmpty; // second most recent end index
    };

    PromptSuffixIndex() : tab4_(kBuckets), tab3_(kBuckets) {}

    static inline uint32_t hash3(int64_t a, int64_t b, int64_t c) noexcept {
        uint64_t h = static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(c) * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<uint32_t>(h ^ (h >> 27)) & kMask;
    }

    static inline uint32_t hash4(int64_t a, int64_t b, int64_t c, int64_t d) noexcept {
        uint64_t h = static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(c) * 0x94D049BB133111EBULL;
        h ^= static_cast<uint64_t>(d) * 0xD6E8FEB86659FD93ULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return static_cast<uint32_t>(h ^ (h >> 27)) & kMask;
    }

    void build(const std::vector<int64_t>& history) {
        const int n = static_cast<int>(history.size());
        for (int i = 2; i < n; ++i) {
            insert_at(history, i);
        }
        indexed_len_ = n;
    }

    // Native-Linux pack / I: goes on with an index built for a history that shares its first `common` tokens with this one.
    // Leftover entries behind `common` cannot give a wrong draft, every lookup compares the tokens before it uses a position.
    // They only take the place of better ones, so SuffixIndexLease starts over when there are too many.
    void extend(const std::vector<int64_t>& history, int common) {
        const int n = static_cast<int>(history.size());
        for (int i = std::max(2, std::min(indexed_len_, common)); i < n; ++i) insert_at(history, i);
        indexed_len_ = n;
        forget_source();
    }

    void sync(const std::vector<int64_t>& history) {
        const int n = static_cast<int>(history.size());
        // Keep the very last position out until the next token arrives so we don't self-match end-of-history.
        const int target = n - 1;
        while (indexed_len_ < target) {
            if (indexed_len_ >= 2) insert_at(history, indexed_len_);
            ++indexed_len_;
        }
    }

    // Lookup suffix tail[0..tail_len-1] in `history` (positions < max_end_pos).
    // Prefers longest exact match (up to kMaxMatchLen=32 -> min_ng) and most recent occurrence.
    // Callers feeding EVICT must clamp via suffix_source_for_match_len(), which buckets >= 6 into Suffix6.
    int query_tail(const std::vector<int64_t>& history,
                   const int64_t* tail, int tail_len,
                   int max_end_pos, int max_draft,
                   int32_t* out_draft, int min_ng = 3,
                   int* out_matched_len = nullptr) const {
        if (out_matched_len) *out_matched_len = 0;
        const int n_hist = static_cast<int>(history.size());
        if (tail_len < min_ng || max_draft <= 0 || n_hist < min_ng + 1) return 0;
        const int limit = std::min(max_end_pos, n_hist - 1);

        int best_p = -1;
        int best_ng = 0;

        auto eval_cand = [&](int32_t p, int req_ng) {
            if (p < req_ng - 1 || p >= limit) return;
            // Verify exact match backwards up to min(kMaxMatchLen, tail_len, p + 1)
            const int max_chk = std::min({kMaxMatchLen, tail_len, p + 1});
            int matched = 0;
            while (matched < max_chk &&
                   history[static_cast<size_t>(p - matched)] == tail[tail_len - 1 - matched]) {
                ++matched;
            }
            if (matched >= req_ng && (matched > best_ng || (matched == best_ng && p > best_p))) {
                best_ng = matched;
                best_p = p;
            }
        };

        if (tail_len >= 4) {
            const Slot2& s4 = tab4_[hash4(tail[tail_len - 4], tail[tail_len - 3],
                                          tail[tail_len - 2], tail[tail_len - 1])];
            eval_cand(s4.p0, 4);
            eval_cand(s4.p1, 4);
        }
        if (best_p < 0 && min_ng <= 3 && tail_len >= 3) {
            const Slot2& s3 = tab3_[hash3(tail[tail_len - 3], tail[tail_len - 2],
                                          tail[tail_len - 1])];
            eval_cand(s3.p0, 3);
            eval_cand(s3.p1, 3);
        }
        if (best_p < 0) return 0;

        const int avail = std::min(max_draft, n_hist - (best_p + 1));
        for (int k = 0; k < avail; ++k) {
            out_draft[k] = static_cast<int32_t>(history[static_cast<size_t>(best_p + 1 + k)]);
        }
        if (out_matched_len) *out_matched_len = best_ng;
        last_start_ = best_p + 1;
        return avail;
    }

    // Sticky source: continue exactly where the last accepted copy stopped. Self-checking: it only fires while the
    // last kStickyCheck tokens of the history equal the tokens in front of the remembered position, so an early
    // stop, a rollback or an injected token simply falls back to query_tail().
    static constexpr int kStickyCheck = 8;
    int query_source(const std::vector<int64_t>& history, int max_draft, int32_t* out_draft,
                     int* out_matched_len = nullptr) {
        if (out_matched_len) *out_matched_len = 0;
        const int n = static_cast<int>(history.size());
        if (max_draft <= 0 || n < kStickyCheck || src_ < kStickyCheck || src_ >= n - 1 ||
            !std::equal(history.end() - kStickyCheck, history.end(), history.begin() + (src_ - kStickyCheck))) {
            src_ = -1;
            return 0;
        }
        const int avail = std::min(max_draft, n - src_);
        for (int k = 0; k < avail; ++k) out_draft[k] = static_cast<int32_t>(history[static_cast<size_t>(src_ + k)]);
        if (out_matched_len) {
            const int max_chk = std::min({kMaxMatchLen, src_, n});
            int matched = kStickyCheck;
            while (matched < max_chk &&
                   history[static_cast<size_t>(src_ - 1 - matched)] ==
                       history[static_cast<size_t>(n - 1 - matched)]) {
                ++matched;
            }
            *out_matched_len = matched;
        }
        last_start_ = src_;
        return avail;
    }
    // Call once per verify round: accepted copied tokens plus the one token the model emitted itself.
    void note_accepted(int n_accepted) noexcept { src_ = (last_start_ >= 0) ? last_start_ + n_accepted + 1 : -1; }
    void forget_source() noexcept { src_ = -1; last_start_ = -1; }

private:
    inline void insert_at(const std::vector<int64_t>& h, int p) noexcept {
        if (p >= 2) {
            Slot2& s3 = tab3_[hash3(h[static_cast<size_t>(p - 2)],
                                    h[static_cast<size_t>(p - 1)],
                                    h[static_cast<size_t>(p)])];
            if (s3.p0 != p) { s3.p1 = s3.p0; s3.p0 = p; }
        }
        if (p >= 3) {
            Slot2& s4 = tab4_[hash4(h[static_cast<size_t>(p - 3)],
                                    h[static_cast<size_t>(p - 2)],
                                    h[static_cast<size_t>(p - 1)],
                                    h[static_cast<size_t>(p)])];
            if (s4.p0 != p) { s4.p1 = s4.p0; s4.p0 = p; }
        }
    }

    std::vector<Slot2> tab4_;
    std::vector<Slot2> tab3_;
    int indexed_len_ = 0;
    int src_ = -1;                 // next source position of a running copy, -1 = none
    mutable int last_start_ = -1;  // source position of the draft handed out last
};

// Native-Linux pack / I (NEFON_PROMPT_CPU_CACHE_MIB > 0): the copy index outlives the request. Rebuilding it for 230,000 tokens
// took 5 ms per call. One index is kept. A request that finds it in use builds its own.
class SuffixIndexLease {
public:
    SuffixIndexLease(const std::vector<int64_t>& history, bool wanted) : history_(history) {
        if (wanted && prompt_cpu_cache_mib() > 0) {
            std::vector<int64_t> old;
            {
                std::lock_guard<std::mutex> lk(kept().mu);
                index_ = std::move(kept().index);
                old.swap(kept().history);
                stale_ = index_ ? kept().stale : 0;
            }
            keep_ = true;
            if (index_) {
                const size_t lim = std::min(old.size(), history.size());
                const auto diff = std::mismatch(old.begin(), old.begin() + static_cast<std::ptrdiff_t>(lim), history.begin());
                const size_t common = static_cast<size_t>(diff.first - old.begin());
                stale_ += old.size() - common;
                if (stale_ <= kMaxStale) {
                    index_->extend(history, static_cast<int>(common));
                    return;
                }
                stale_ = 0;
            }
        }
        index_ = std::make_unique<PromptSuffixIndex>();
        if (wanted) index_->build(history);
    }
    ~SuffixIndexLease() {
        if (!keep_) return;
        try {
            std::vector<int64_t> h = history_;
            std::lock_guard<std::mutex> lk(kept().mu);
            kept().index = std::move(index_);
            kept().history = std::move(h);
            kept().stale = stale_;
        } catch (...) {} // no memory for the copy: the next request builds a new index
    }
    SuffixIndexLease(const SuffixIndexLease&) = delete;
    SuffixIndexLease& operator=(const SuffixIndexLease&) = delete;
    PromptSuffixIndex& operator*() const noexcept { return *index_; }

    static int prompt_cpu_cache_mib() {
        static const int v = []() {
            const char* s = hf::env::get("NEFON_PROMPT_CPU_CACHE_MIB");
            return (s && s[0]) ? std::clamp(std::atoi(s), 0, 4096) : 0;
        }();
        return v;
    }

private:
    static constexpr size_t kMaxStale = 2000; // indexed tokens that are no longer part of the history
    struct Kept { std::mutex mu; std::unique_ptr<PromptSuffixIndex> index; std::vector<int64_t> history; size_t stale = 0; };
    static Kept& kept() { static Kept k; return k; }
    const std::vector<int64_t>& history_;
    std::unique_ptr<PromptSuffixIndex> index_;
    size_t stale_ = 0;
    bool keep_ = false;
};

static GaaDLiteDrafter make_gaad_drafter(const TekkenTokenizer& tok,
                                         const nlohmann::json& tools,
                                         const std::string& forced_tool_name,
                                         bool enabled) {
    if (!enabled || !gaad_lite_enabled() || !tools.is_array() || tools.empty()) {
        return GaaDLiteDrafter{};
    }
    return GaaDLiteDrafter(
        GaaDLiteDrafter::extract_tools(tools),
        [&tok](const std::string& text) -> std::vector<int> {
            const std::vector<int64_t> ids = tok.tokenize_segment(text, /*allow_special=*/true);
            return std::vector<int>(ids.begin(), ids.end());
        },
        forced_tool_name);
}

static std::string build_mistral5_forced_prefix(const ToolChoiceSpec& tc_spec,
                                                const TekkenTokenizer& tok,
                                                std::vector<int64_t>& out_ids) {
    out_ids.clear();
    if (!tc_spec.forces_tool()) return {};
    if (tc_spec.mode == ToolChoiceMode::Named && !tc_spec.function_name.empty()) {
        auto p1 = tok.tokenize_segment("[TOOL_CALLS]", /*allow_special=*/true);
        auto p2 = tok.tokenize_segment(tc_spec.function_name, /*allow_special=*/false);
        auto p3 = tok.tokenize_segment("[ARGS]", /*allow_special=*/true);
        out_ids.insert(out_ids.end(), p1.begin(), p1.end());
        out_ids.insert(out_ids.end(), p2.begin(), p2.end());
        out_ids.insert(out_ids.end(), p3.begin(), p3.end());
        return "[TOOL_CALLS]" + tc_spec.function_name + "[ARGS]";
    }
    out_ids = tok.tokenize_segment("[TOOL_CALLS]", /*allow_special=*/true);
    return "[TOOL_CALLS]";
}

static void parse_mistral5_non_stream(
    const std::string& raw_text,
    bool tools_enabled,
    bool allow_parallel_tools,
    const nlohmann::json& tools,
    const std::string& id_prefix,
    std::string& out_reasoning,
    std::string& out_clean_content,
    nlohmann::json& out_tool_calls,
    bool clean_eos = false)
{
    if (tools_enabled) {
        const std::string parse_in = clean_eos ? (raw_text + "</s>") : raw_text;
        parse_mistral5_response(parse_in, out_reasoning, out_clean_content, out_tool_calls, id_prefix, &tools);
        enforce_tool_call_cap(out_tool_calls, allow_parallel_tools);
    } else {
        out_tool_calls = nlohmann::json::array();
        Mistral5StreamParser sp(false);
        auto [r1, c1] = sp.feed(raw_text);
        auto [r2, c2] = sp.finish();
        out_reasoning = trim_ascii_ws(r1 + r2);
        std::string body = c1 + c2;
        static constexpr std::string_view kEos = "</s>";
        while (body.size() >= kEos.size() &&
               body.compare(body.size() - kEos.size(), kEos.size(), kEos) == 0) {
            body.resize(body.size() - kEos.size());
        }
        out_clean_content = trim_ascii_ws(body);
    }
}

// ============================================================================
// W29-4: DeepConf-CB4 + Self-Certainty server wiring helpers (0 CU, host-only)
// ============================================================================
namespace dc = ::hf::nemochonk::deepconf;

inline constexpr double kDeepConfServerDefaultTau = 12.0;

inline bool deepconf_env_flag_enabled() noexcept {
    const char* v = hf::env::get("NEFON_DEEPCONF_ENABLE");
    if (!v || v[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

inline double deepconf_env_tau_value() noexcept {
    const char* v = hf::env::get("NEFON_DEEPCONF_TAU");
    if (!v || v[0] == '\0') return 0.0;
    char* end = nullptr;
    const double t = std::strtod(v, &end);
    if (end == v || !std::isfinite(t) || t <= 0.0) return 0.0;
    return t;
}

// W34-3: cached opt-in for pruning single-stream requests (default false).
inline bool deepconf_env_allow_single() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = hf::env::get("NEFON_DEEPCONF_ALLOW_SINGLE");
        if (!v || v[0] == '\0') return false;
        auto eq_ci = [](const char* a, const char* b) noexcept {
            while (*a && *b) {
                if (std::tolower(static_cast<unsigned char>(*a)) !=
                    std::tolower(static_cast<unsigned char>(*b))) {
                    return false;
                }
                ++a;
                ++b;
            }
            return *a == '\0' && *b == '\0';
        };
        return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
    }();
    return enabled;
}

inline bool deepconf_persistent_active(const NemoChonkGenParams& p) noexcept {
    return p.persistent_mode || is_persistent_effort_string(p.reasoning_effort);
}

// Hard safety floor: no pruning for persistent reasoning, and no pruning for
// single-stream requests (n <= 1 && active_batch_size <= 1) unless explicitly
// opted in via NEFON_DEEPCONF_ALLOW_SINGLE=1. Telemetry remains active.
inline bool deepconf_prune_allowed(const NemoChonkGenParams& p, int n, int active_batch_size) noexcept {
    if (deepconf_persistent_active(p)) return false;
    if (n > 1 || active_batch_size > 1) return true;
    return deepconf_env_allow_single();
}

// W29B-6: Adaptive batch-level skip-spec env knobs (opt-in via NEFON_CG_ASS_ENABLE).
inline bool cg_ass_env_flag_enabled() noexcept {
    const char* v = hf::env::get("NEFON_CG_ASS_ENABLE");
    if (!v || v[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes");
}

inline float cg_ass_batch_skip_tau_value() noexcept {
    const char* v = hf::env::get("NEFON_CG_ASS_BATCH_SKIP_TAU");
    if (!v || v[0] == '\0') return 0.45f;
    char* end = nullptr;
    const float t = std::strtof(v, &end);
    if (end == v || !std::isfinite(t)) return 0.45f;
    return std::clamp(t, 0.0f, 1.0f);
}

struct DeepConfEntryLps {
    std::array<float, dc::kDeepConfMaxTopK> lps{};
    int k = 0;
};

inline DeepConfEntryLps deepconf_lps_from_entry(const TokenLogprobEntry& e) noexcept {
    DeepConfEntryLps out{};
    const size_t take = std::min<size_t>(e.top_logprobs.size(), dc::kDeepConfMaxTopK);
    for (size_t i = 0; i < take; ++i) {
        out.lps[i] = static_cast<float>(e.top_logprobs[i].logprob);
    }
    out.k = static_cast<int>(take);
    return out;
}

inline DeepConfEntryLps deepconf_lps_from_row(const TopKLogprobRowOut& row) noexcept {
    DeepConfEntryLps out{};
    for (size_t i = 0; i < dc::kDeepConfMaxTopK; ++i) {
        out.lps[i] = row.top_logprobs[i];
    }
    out.k = static_cast<int>(dc::kDeepConfMaxTopK);
    return out;
}

inline DeepConfEntryLps deepconf_lps_from_logits(const float* logits, int vocab_size,
                                                 int64_t tok_id) {
    DeepConfEntryLps out{};
    if (!logits || vocab_size <= 0) return out;
    const int k = std::min(vocab_size, static_cast<int>(dc::kDeepConfMaxTopK));
    if (k <= 0) return out;
    const TokenLogprobEntry e = compute_token_logprob_host(
        logits, vocab_size, tok_id, k, [](int64_t) { return std::string(); });
    return deepconf_lps_from_entry(e);
}

inline bool deepconf_push_tracker_lps(dc::DeepConfSlotTracker& tr,
                                      const DeepConfEntryLps& e, int vocab_size,
                                      double& entropy_sum, uint64_t& entropy_count) noexcept {
    if (e.k <= 0) return false;
    const dc::TokenMetrics m = dc::token_metrics_from_topk(e.lps.data(), e.k, vocab_size);
    if (!m.valid) return false;
    if (!tr.push_metrics(m.token_confidence, m.self_certainty)) return false;
    if (std::isfinite(m.shannon_entropy)) {
        entropy_sum += m.shannon_entropy;
        ++entropy_count;
    }
    return true;
}

template <typename CoordinatorT>
inline bool deepconf_push_lps(CoordinatorT& coord, int slot,
                              const DeepConfEntryLps& e, int vocab_size,
                              double& entropy_sum, uint64_t& entropy_count) noexcept {
    return deepconf_push_tracker_lps(coord.tracker(slot), e, vocab_size,
                                     entropy_sum, entropy_count);
}

} // namespace

std::string format_nemochonk_prometheus_metrics(const NemoChonkMetricsSnapshot& snap) {
    const uint64_t tot_lookups = snap.moe.hits_vram + snap.moe.hits_ram + snap.moe.hits_nvme;
    const double hit_rate = (tot_lookups > 0) ? (double(snap.moe.hits_vram) / double(tot_lookups)) : 0.0;
    const uint64_t out_toks = snap.output_tokens_total;
    const uint64_t reas_toks = snap.reasoning_tokens_total;

    std::string o;
    o.reserve(4096);
    char buf[512];
    auto metric = [&](const char* type, const char* name, const char* help, double v) {
        const int n = std::snprintf(
            buf, sizeof buf,
            "# HELP nefon_%s %s\n# TYPE nefon_%s %s\nnefon_%s %.17g\n",
            name, help, name, type, name, v);
        if (n > 0) {
            o.append(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))));
        }
    };

    metric("counter", "requests_total", "Requests accepted for generation.", double(snap.requests_total));
    metric("counter", "requests_completed_total", "Requests that ran to completion.", double(snap.requests_completed_total));
    metric("counter", "errors_total", "Rejected or failed requests.", double(snap.errors_total));
    metric("counter", "requests_cancelled_total", "Requests cancelled by a client disconnect mid-run.", double(snap.requests_cancelled_total));
    metric("counter", "requests_zero_output_total", "Completed requests with no output token.", double(snap.requests_zero_output_total));
    metric("counter", "prompt_tokens_total", "Prompt tokens received.", double(snap.prompt_tokens_total));
    metric("counter", "prefix_hit_tokens_total", "Prompt tokens restored from cache instead of prefilled.", double(snap.prefix_hit_tokens_total));
    metric("counter", "prefix_full_hits_total", "Requests classified as full prefix hits.", double(snap.prefix_full_hits_total));
    metric("counter", "prefix_cold_total", "Requests classified as cold prefix misses.", double(snap.prefix_cold_total));
    metric("counter", "prefix_mismatch_early_total", "Requests classified as early prefix mismatch.", double(snap.prefix_mismatch_early_total));
    metric("counter", "prefix_mismatch_late_total", "Requests classified as late prefix mismatch.", double(snap.prefix_mismatch_late_total));
    metric("counter", "output_tokens_total", "Tokens generated.", double(out_toks));
    metric("counter", "reasoning_tokens_total", "Generated tokens inside [THINK] blocks.", double(reas_toks));
    metric("counter", "content_tokens_total", "Generated tokens outside [THINK] blocks.", double(out_toks >= reas_toks ? out_toks - reas_toks : 0));
    metric("counter", "prefill_seconds_total", "Time from request start to the first token.", snap.prefill_seconds_total);
    metric("counter", "decode_seconds_total", "Decode time after the first token.", snap.decode_seconds_total);
    metric("counter", "decode_tokens_total", "Tokens produced in decode_seconds_total.", double(snap.decode_tokens_total));
    metric("counter", "spec_steps_total", "Speculative decode steps.", double(snap.spec_steps_total));
    metric("counter", "spec_accepted_tokens_total", "Draft tokens accepted over all speculative steps.", double(snap.spec_accepted_tokens_total));
    metric("counter", "m1_steps_total", "Plain single-token decode steps.", double(snap.m1_steps_total));
    metric("counter", "think_budget_forced_total", "Requests whose reasoning was cut by the thinking budget.", double(snap.think_budget_forced_total));
    metric("counter", "clm_draft_hits_total", "CLM sidecar suffix draft proposals submitted for verification.", double(snap.clm_draft_hits_total));
    metric("counter", "clm_draft_accepts_total", "CLM sidecar suffix draft proposals with >=1 accepted token.", double(snap.clm_draft_accepts_total));
    metric("counter", "clm_residual_fires_total", "CLM sidecar residual logit overrides applied.", double(snap.clm_residual_fires_total));

    metric("gauge", "busy", "1 while a request is generating.", snap.busy ? 1.0 : 0.0);
    metric("gauge", "seq_len", "Live sequence length in engine.", double(snap.seq_len));
    metric("gauge", "effective_max_context_tokens", "Context limit in effect.", double(snap.effective_max_context_tokens));
    metric("gauge", "device_memory_used_bytes", "Device memory in use.", double(snap.device_memory_used_bytes));
    metric("gauge", "device_memory_total_bytes", "Device memory total.", double(snap.device_memory_total_bytes));
    metric("gauge", "vram_tail_gbps", "Engine-measured VRAM tail residency bandwidth in GB/s (WDDM).", snap.vram_tail_gbps);
    metric("gauge", "wddm_eviction_detected", "1 once the engine detected a WDDM VRAM eviction.", snap.wddm_eviction_detected ? 1.0 : 0.0);

    // MoE 3-tier pool telemetry (VRAM / Host RAM / NVMe mmap + S2-MoE & tail-skip)
    metric("gauge", "moe_vram_hit_rate", "Tier-0 VRAM MoE expert cache hit rate.", hit_rate);
    metric("counter", "moe_vram_hits_total", "Tier-0 VRAM MoE expert cache hits.", double(snap.moe.hits_vram));
    metric("counter", "moe_ram_hits_total", "Tier-1 host RAM MoE expert cache hits.", double(snap.moe.hits_ram));
    metric("counter", "moe_nvme_hits_total", "Tier-2 NVMe mmap MoE expert cache hits.", double(snap.moe.hits_nvme));
    metric("counter", "moe_s2_redirects_total", "S2-MoE verify-time tail expert redirects to VRAM.", double(snap.moe.s2_redirects));
    metric("counter", "moe_tail_skips_total", "Low-weight MoE tail expert skips.", double(snap.moe.tail_skips));
    metric("counter", "moe_psr_reranks_total", "PSR cache-prior reranked cold expert slots.", double(snap.moe.total_psr_reranks));
    metric("counter", "moe_dma_bytes_total", "Host-to-device MoE expert DMA bytes transferred.", double(snap.moe.dma_bytes));
    metric("counter", "moe_m1_graphs_total", "M=1 HIP/CUDA graph decode step launches.", double(snap.moe.m1_graphs));
    metric("counter", "moe_shortcut_overlaps_total", "Shortcut-MoE overlap launches.", double(snap.moe.shortcut_overlaps));
    metric("gauge", "moe_vram_slots", "Total Tier-0 VRAM MoE expert slots across all layers.", double(snap.moe.vram_slots));
    metric("gauge", "moe_total_experts", "Total MoE experts managed across all layers.", double(snap.moe.total_experts));
    metric("gauge", "moe_ram_experts", "MoE experts resident in Tier-1 host RAM pool.", double(snap.moe.ram_experts));
    metric("gauge", "moe_vram_bytes", "Tier-0 VRAM MoE expert cache capacity in bytes.", double(snap.moe.vram_bytes));
    metric("gauge", "moe_ram_bytes", "Tier-1 host RAM MoE expert cache size in bytes.", double(snap.moe.ram_bytes));
    metric("gauge", "moe_nvme_bytes", "Total MoE expert weight footprint in NVMe mmap in bytes.", double(snap.moe.nvme_bytes));
    metric("gauge", "moe_mtp_outside_arena_active", "1 when Wave-127B outside-arena 512/512 MTP residency slab is active.", snap.moe.mtp_outside_arena_active ? 1.0 : 0.0);
    metric("gauge", "moe_mtp_outside_arena_mib", "Outside-arena cold-MTP expert slab size in MiB.", double(snap.moe.mtp_outside_arena_bytes) / 1048576.0);
    metric("gauge", "moe_mtp_outside_probe_gbs", "One-way GDDR6 D2D residency probe bandwidth in GB/s for outside-arena MTP slab.", snap.moe.mtp_outside_probe_gbs);
    metric("gauge", "moe_mtp_experts_resident", "Number of MTP routed experts resident in VRAM.", double(snap.moe.mtp_experts_resident));
    metric("gauge", "moe_mtp_experts_total", "Total MTP routed experts.", double(snap.moe.mtp_experts_total));

    // KV & recurrent state quantization + host prefix cache telemetry
    metric("gauge", "kv_mode_k4v2", "1 when NemoChonk DSA KV cache uses K4V2 quantization (0 for FP8).", snap.kv_mode == NemoChonkKvMode::K4V2 ? 1.0 : 0.0);
    metric("gauge", "statetier_int8", "1 when GDP StateTier INT8 compression is enabled.", snap.statetier_int8 ? 1.0 : 0.0);
    metric("counter", "prefix_cache_hits_total", "NemoChonk host prefix cache block hits.", double(snap.prefix_cache.hits));
    metric("counter", "prefix_cache_misses_total", "NemoChonk host prefix cache block misses.", double(snap.prefix_cache.misses));
    metric("gauge", "prefix_cache_cached_tokens", "Tokens currently cached in NemoChonk prefix KV ring.", double(snap.prefix_cache.cached_tokens));
    metric("counter", "prefix_cache_saved_tokens_total", "Cumulative prompt tokens saved by NemoChonk prefix cache.", double(snap.prefix_cache.saved_tokens));
    metric("counter", "prefix_cache_evictions_total", "NemoChonk prefix cache evictions.", double(snap.prefix_cache.evictions));
    metric("counter", "mult_kv_shadow_candidates_total", "Prompt tokens whose >= 16-token context recurred earlier (Multiplicity-KV merge candidates; NEFON_MULT_KV_SHADOW=1).", double(snap.mult_kv_shadow_candidates_total));
    metric("counter", "mult_kv_shadow_tokens_total", "Prompt tokens scanned by the Multiplicity-KV shadow telemetry (NEFON_MULT_KV_SHADOW=1).", double(snap.mult_kv_shadow_tokens_total));
    metric("counter", "prefix_cache_disk_hits_total", "NemoChonk prefix disk spill hits.", double(snap.prefix_cache.disk_hits));
    return o;
}

NemoChonkHttpServer::NemoChonkHttpServer(
    NemoChonkEngine& engine,
    const TekkenTokenizer& tok,
    const ServerConfig& cfg,
    std::string session_file,
    int mtp_draft_k)
    : engine_(engine), tok_(tok), chat_(tok), cfg_(cfg), session_file_(std::move(session_file)),
      pinned_lora_(cfg.pinned_lora),
      mult_kv_shadow_(mult_kv_shadow_env_enabled(hf::env::get("NEFON_MULT_KV_SHADOW"))),
      living_core_(cfg_.living_core_dir, cfg_.living_core_readonly),
      gpu_telemetry_(cfg_.gpu_telemetry_file, cfg_.living_core_dir,
                     engine_.is_initialized() ? engine_.pci_bus_id() : std::string{}),
      b4_studio_turbo_enabled_(parse_b4_studio_turbo_env()),
      b4_persistent_batch_enabled_(parse_b4_persistent_batch_env()),
      b4_persistent_bmtp_enabled_(parse_b4_persistent_bmtp_env()),
      batch_shared_cow_prefix_enabled_(parse_batch_shared_cow_prefix_env()),
      batch_hugepage_and_unlock_enabled_(parse_batch_hugepage_and_unlock_env()),
      pro7_async_opticpak_enabled_(parse_pro7_async_opticpak_env()),
      hetero_studio_batch_enabled_(parse_hetero_studio_batch_env() || b4_studio_turbo_enabled_),
      hetero_runner_enabled_(parse_hetero_batch_runner_env() || hetero_studio_batch_enabled_),
      b4_solo_starvation_threshold_ms_(perf_audit::parse_int_env(hf::env::get("NEFON_B4_SOLO_STARVATION_MS"), 0)),
      hetero_solo_bypass_enabled_(perf_audit::parse_bool_env(hf::env::get("NEFON_HETERO_SOLO_BYPASS"))),
      hetero_solo_bypass_coalescer_(hetero_runner_enabled_ && hetero_solo_bypass_enabled_
          ? auto_route::parse_int_clamped(hf::env::get("NEFON_HETERO_SOLO_BYPASS_COALESCE_US"),
                                         kDefaultSoloBypassCoalesceUs, 0, kMaxSoloBypassCoalesceUs)
          : 0),
      reasoning_restore_cache_enabled_(turn_anchor::reasoning_restore_cache_env_enabled())
{
    reasoning_restore_cache_.set_enabled(reasoning_restore_cache_enabled_);
    if (reasoning_restore_cache_enabled_) {
        if (const char* path = hf::env::get("NEFON_REASONING_RESTORE_PATH"); path && *path) {
            reasoning_restore_path_ = path;
            if (!reasoning_restore_cache_.load_from_file(reasoning_restore_path_))
                std::fprintf(stderr, "[NemoChonkServer] reasoning snapshot absent or invalid, starting empty\n");
        }
        std::fprintf(stderr,
                     "[NemoChonkServer] Wave-101 [S2] NEFON_REASONING_RESTORE_CACHE=1 armed (cap=%zu, turn_anchor_ring=%zu)\n",
                     reasoning_restore_cache_.capacity(), turn_anchor::TurnAnchorRewindRing::kCapacity);
        std::fflush(stderr);
    }
    if (pro7_async_opticpak_enabled_) {
        pro7_async_vision_ = std::make_unique<pro7_async_vision::Pro7AsyncVisionQueue>();
        pro7_async_vision_->start(/*enabled=*/true, /*initially_connected=*/false);
    }
    if (const int mib = SuffixIndexLease::prompt_cpu_cache_mib(); mib > 0) {
        const char* ms = hf::env::get("NEFON_SEGMENT_CACHE_MAX_MSG_MIB");
        const bool has_msg_ovr = (ms && ms[0] != '\0');
        const int max_msg_mib = has_msg_ovr ? std::clamp(std::atoi(ms), 1, 512) : 64;
        const size_t eff_cache_mib = has_msg_ovr
            ? std::max(static_cast<size_t>(mib), static_cast<size_t>(max_msg_mib))
            : static_cast<size_t>(mib);
        tok_.set_segment_cache_bytes(eff_cache_mib << 20);
        tok_.set_segment_cache_max_msg_bytes(static_cast<size_t>(max_msg_mib) << 20);
        std::fprintf(stderr,
                     "[NemoChonkServer] NEFON_PROMPT_CPU_CACHE_MIB=%d (eff=%zu MiB, max_msg=%d MiB): tokens of unchanged messages and the copy index stay between calls\n",
                     mib, eff_cache_mib, max_msg_mib);
        std::fflush(stderr);
    }
    if (pinned_lora_.empty()) {
        if (const char* lp = hf::env::get("NEFON_LORA_PINNED"); lp && lp[0] != '\0') {
            pinned_lora_ = lp;
        }
    }
    {
        RuntimeConfig init_rc;
        init_rc.turbo = resolve_initial_turbo_tier(
            cfg_.ngram_draft,
            cfg_.clm_spec_enabled,
            (!cfg_.clm_path.empty() || !cfg_.clm_cold_path.empty()));
        init_rc.evict = []() {
            const char* s = hf::env::get("NEFON_NEMOCHONK_EVICT_PLANNER");
            if (!s || !s[0]) return true;
            return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
        }();
        init_rc.clm_spec = cfg_.clm_spec_enabled;
        init_rc.clm_autosave = true;
        init_rc.think_budget = (cfg_.think_budget > 0) ? cfg_.think_budget : 0;
        init_rc.nowait_bias = cfg_.nowait_bias;   // Wave-77B: live-tunable via /api/config (per-request body still wins)
        init_rc.default_effort = "high";
        if (tok_.vocab_size() > 0) {
            std::string def_eff = tok_.default_reasoning_effort();
            for (char& c : def_eff) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (def_eff == "none" || def_eff == "low" || def_eff == "high" ||
                def_eff == "max" || def_eff == "persistent") {
                init_rc.default_effort = def_eff;
            }
        }
        const EffortSwitchMode em = resolve_effort_switch_mode_from_env();
        init_rc.effort_switch_mode = effort_switch_mode_name(em);
        if (engine_.has_slot0()) {
            const float a0 = engine_.slot0_status().alpha;
            if (a0 > 0.0f) slot0_saved_alpha_.store(a0, std::memory_order_relaxed);
        }
        init_rc.spill_limit_gib = engine_.spill_enabled()
            ? std::max<uint64_t>(1, (engine_.spill_budget_bytes() + (1ULL << 30) - 1) >> 30)
            : 0;
        init_rc.pinned_lora = pinned_lora_;
        init_rc.living_core_readonly = cfg_.living_core_readonly;
        rt_cfg_.store(std::move(init_rc));
    }
    if (guest_preempt_enabled()) {
        std::fprintf(stderr,
                     "[NemoChonkServer] Note: MEGASLOT_GUEST_PREEMPT/NEFON_GUEST_PREEMPT=1 "
                     "token-boundary preemption is disabled pending redesign; "
                     "using safe TurnGate::Priority::High queuing instead.\n");
        std::fflush(stderr);
    }
    tool_wait_arb_.configure(toolwait_preempt_enabled(), toolwait_ttl_ms_from_env(), kDefaultGuestBudgetBytes);
    if (mult_kv_shadow_.enabled()) {
        std::fprintf(stderr,
                     "[NemoChonkServer] NEFON_MULT_KV_SHADOW=1: token-repeat shadow telemetry on "
                     "(match_len>=%u; zero KV mutation, zero logit change, zero GPU sync)\n",
                     mult_kv_shadow_.match_len_min());
        std::fflush(stderr);
    }
    gpu_telemetry_.start();
    if (engine_.spill_enabled() && !engine_.spill_dir().empty()) {
        effort_log_path_ = (std::filesystem::path(engine_.spill_dir()) / "effort_log.bin").string();
    } else if (!session_file_.empty()) {
        effort_log_path_ = session_file_ + ".effort_log.bin";
    }
    if (!effort_log_path_.empty()) {
        (void)effort_log_.load_from_file(effort_log_path_);
    }
    engine_.set_think_token_ids(tok_.think_open_id(), tok_.think_close_id());
    engine_.set_chat_phase_token_ids(tok_.inst_open_id(), tok_.inst_close_id(), tok_.eos_token_id());
    engine_.set_lora_tool_calls_id(tok_.tool_calls_id());
    b4_allow_shared_lora_enabled_ = parse_b4_allow_shared_lora_env() || engine_.per_row_lora_enabled();
    if (const char* w110_mixed = hf::env::get("NEFON_B4_MIXED_RESIDENT_LORA");
        w110_mixed && w110_mixed[0] != '\0') {
        b4_mixed_resident_lora_enabled_ = perf_audit::parse_bool_env(w110_mixed);
    } else {
        b4_mixed_resident_lora_enabled_ = hf::nemochonk::w110c::kDefaultB4MixedResidentLora;
    }
    b4_mixed_resident_lora_enabled_ |= engine_.per_row_lora_enabled();
    lora_auto_route_enabled_ = auto_route::parse_bool_flag(hf::env::get("NEFON_LORA_AUTO_ROUTE"), false);
    if (const char* mc_path = hf::env::get("NEFON_MEMCARD_INDEX_PATH"); mc_path && mc_path[0] != '\0') {
        memcard_index_path_ = mc_path;
    }
    memcard_top_k_ = auto_route::parse_int_clamped(hf::env::get("NEFON_MEMCARD_TOP_K"), 3, 0, 8);
    memcard_max_chars_ = auto_route::parse_int_clamped(hf::env::get("NEFON_MEMCARD_MAX_CHARS"), 1800, 256, 8192);
    memcard_skip_effort_none_ = auto_route::parse_bool_flag(hf::env::get("NEFON_MEMCARD_SKIP_EFFORT_NONE"), true);
    step0_empty_eos_guard_enabled_ = auto_route::parse_bool_flag(hf::env::get("NEFON_STEP0_EMPTY_EOS_GUARD"), true);
    if (!memcard_index_path_.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string mc_err;
        if (memcard_index_.load_json(memcard_index_path_, &mc_err)) {
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                "[NemoChonkServer] Wave-106 T11 MemCards READY (0 B VRAM): %zu cards from %s in %.2f ms (top_k=%d, max_chars=%d)\n",
                memcard_index_.size(), memcard_index_path_.c_str(), load_ms, memcard_top_k_, memcard_max_chars_);
        } else {
            std::fprintf(stderr,
                "[NemoChonkServer] Wave-106 T11 MemCards FAIL-CLOSED (0 injection): %s (%s)\n",
                mc_err.c_str(), memcard_index_path_.c_str());
        }
        std::fflush(stderr);
    }
    if (lora_auto_route_enabled_) {
        std::fprintf(stderr,
            "[NemoChonkServer] Wave-106 T11 NEFON_LORA_AUTO_ROUTE=1 sticky first-user-message cassette router active\n");
        std::fflush(stderr);
    }
    const int cfg_depth = engine_.is_initialized() ? engine_.config().mtp_depth : 3;
    const int eng_dk = (mtp_draft_k > 0)
        ? mtp_draft_k
        : (engine_.is_initialized() ? engine_.mtp_draft_k() : 0);
    mtp_draft_k_ = NemoChonkEngine::resolve_mtp_draft_k(
        eng_dk, cfg_depth, hf::env::get("NEFON_NEMOCHONK_DRAFT_K"));
    if (!session_file_.empty()) {
        engine_try_load_session(engine_, session_file_);
    }
    if (cfg_.nowait_bias > 0.0f) {
        engine_register_nowait_tokens(engine_, ensure_nowait_tokens());
    }
    bp_ctc_enabled_ = resolve_bp_ctc_enabled_from_env();
    bp_ctc_probe_stride_ = resolve_bp_ctc_probe_stride_from_env();
    if (bp_ctc_enabled_) {
        std::fprintf(stderr,
            "[NemoChonkServer] Wave-100 T2 NEFON_PERSISTENT_BP_CTC ACTIVE (0 B extra VRAM): probe_stride=%d\n",
            bp_ctc_probe_stride_);
        std::fflush(stderr);
    }
    bp1s_enabled_ = resolve_bp1s_deferred_audit_from_env();
    bp1s_real_exec_enabled_ = resolve_bp1s_real_exec_from_env();
    bp1s_min_skip_ = resolve_bp1s_min_skip_from_env();
    bp3_lut_path_ = resolve_bp3_tekken_lut_path_from_env();
    if (bp1s_enabled_ || bp1s_real_exec_enabled_ || !bp3_lut_path_.empty()) {
        const auto lut = ensure_bp3_lut();
        std::fprintf(stderr,
            "[NemoChonkServer] Wave-102/108 BP-1S/BP-3 %s (0 B GPU VRAM): enabled=%d real_exec=%d min_skip=%d lut=%s source=%s\n",
            lut ? "READY" : "FAIL-CLOSED",
            bp1s_enabled_ ? 1 : 0,
            (bp1s_enabled_ && bp1s_real_exec_enabled_) ? 1 : 0,
            bp1s_min_skip_,
            lut ? "loaded" : "missing",
            bp3_lut_path_.empty() ? "in-memory-tekken" : bp3_lut_path_.c_str());
        std::fflush(stderr);
    }
    if (const char* sd_env = hf::env::get("NEFON_SPECDEPTH_POLICY_PATH"); sd_env && sd_env[0] != '\0') {
        std::string sd_err;
        if (!specdepth::load_specdepth_policy_json(sd_env, specdepth_policy_, sd_err)) {
            std::fprintf(stderr,
                "[NemoChonkServer][WARN] NEFON_SPECDEPTH_POLICY_PATH rejected (fail-closed, 0 B delta): '%s' (%s)\n",
                sd_env, sd_err.c_str());
            std::fflush(stderr);
        } else {
            const char* ap_env = hf::env::get("NEFON_SPECDEPTH_ALLOW_PERSISTENT");
            const bool ap_explicit =
                (ap_env && ap_env[0] != '\0' && std::strcmp(ap_env, "0") != 0 &&
                 std::strcmp(ap_env, "false") != 0 && std::strcmp(ap_env, "off") != 0);
            specdepth_policy_.persistent_bp_ctc_enabled = bp_ctc_enabled_;
            specdepth_policy_.allow_persistent = ap_explicit || bp_ctc_enabled_;
            specdepth_policy_.macro_r2_available = engine_.v4_macro_rtr_ro_active();
            specdepth_policy_.max_k_micro_available = engine_.v4_micro_m3_available() ? 3 : 2;
            if (!engine_.v4_loop_enabled()) {
                specdepth_policy_.enabled = false;
                std::fprintf(stderr,
                    "[NemoChonkServer][WARN] Wave-92 SpecDepth disabled: engine v4_loop_enabled=false\n");
                std::fflush(stderr);
            } else {
                engine_.set_specdepth_prefix_isolation(true, specdepth_policy_.prefix_isolation_salt());
                std::fprintf(stderr,
                    "[NemoChonkServer] Wave-92 SpecDepth ON: mode=%s easy=%s allowed_M=[1,4] "
                    "hard_r_macro=%d (macro_avail=%d) max_k_micro=%d allow_persistent=%d signal=h_min_p1 extra_vram=0 B\n",
                    specdepth_policy_.effective_mode.c_str(),
                    specdepth_policy_.easy_depth.c_str(),
                    specdepth_policy_.effective_hard_r_macro(),
                    specdepth_policy_.macro_r2_available ? 1 : 0,
                    specdepth_policy_.max_k_micro_available,
                    specdepth_policy_.allow_persistent ? 1 : 0);
                std::fflush(stderr);
            }
        }
    }
    if (const char* dk_env = hf::env::get("NEFON_DUAL_KNOB_POLICY_PATH"); dk_env && dk_env[0] != '\0') {
        std::string dk_err;
        if (!dual_knob::load_dual_knob_policy_json(dk_env, dual_knob_policy_, dk_err)) {
            std::fprintf(stderr,
                "[NemoChonkServer][WARN] NEFON_DUAL_KNOB_POLICY_PATH rejected (fail-closed, 0 B delta): '%s' (%s)\n",
                dk_env, dk_err.c_str());
            std::fflush(stderr);
        } else if (specdepth_policy_.enabled) {
            dual_knob_policy_.enabled = false;
            std::fprintf(stderr,
                "[NemoChonkServer][WARN] Wave-95 Dual-Knob disabled: NEFON_SPECDEPTH_POLICY_PATH already active (keeping SpecDepth)\n");
            std::fflush(stderr);
        } else if (!engine_.v4_loop_enabled()) {
            dual_knob_policy_.enabled = false;
            std::fprintf(stderr,
                "[NemoChonkServer][WARN] Wave-95 Dual-Knob disabled: engine v4_loop_enabled=false\n");
            std::fflush(stderr);
        } else {
            const char* ap_env = hf::env::get("NEFON_SPECDEPTH_ALLOW_PERSISTENT");
            const bool ap_explicit =
                (ap_env && ap_env[0] != '\0' && std::strcmp(ap_env, "0") != 0 &&
                 std::strcmp(ap_env, "false") != 0 && std::strcmp(ap_env, "off") != 0);
            dual_knob_policy_.allow_persistent = ap_explicit || bp_ctc_enabled_;
            dual_knob_policy_.macro_r2_available = engine_.v4_macro_rtr_ro_active();
            dual_knob_policy_.max_k_micro_available = engine_.v4_micro_m3_available() ? 3 : 2;
            dual_knob_policy_.wsp_loaded = false;  // alpha_wsp strictly forced 0.0f until Schur-WSP cassette resident
            engine_.set_specdepth_prefix_isolation(true, dual_knob_policy_.prefix_isolation_salt());
            std::fprintf(stderr,
                "[NemoChonkServer] Wave-95 Dual-Knob ON: mode=%s allowed_M=[1,4] "
                "hard_k_micro=%u hard_r_macro=%u (macro_avail=%d) max_k_micro=%d "
                "allow_persistent=%d wsp_loaded=0 extra_vram=0 B\n",
                dual_knob_policy_.effective_mode.c_str(),
                static_cast<unsigned>(dual_knob_policy_.policy.hard_k_micro),
                static_cast<unsigned>(dual_knob_policy_.policy.hard_r_macro),
                dual_knob_policy_.macro_r2_available ? 1 : 0,
                dual_knob_policy_.max_k_micro_available,
                dual_knob_policy_.allow_persistent ? 1 : 0);
            std::fflush(stderr);
        }
    }
    if (!cfg_.clm_path.empty() || !cfg_.clm_cold_path.empty()) {
        ClmConfig ccfg;
        ccfg.vocab_size = static_cast<uint32_t>(std::max(0, tok_.vocab_size()));
        if (ccfg.vocab_size == 0 && engine_.is_initialized()) {
            ccfg.vocab_size = static_cast<uint32_t>(std::max(0, engine_.config().vocab_size));
        }
        if (engine_.is_initialized()) {
            // P1-3: Use weights+tokenizer-only fingerprint so KV/state/decensor changes don't invalidate .clm.
            ccfg.model_hash64 = engine_.weights_tokenizer_fp();
        }
        clm_ = std::make_unique<ClmSidecar>(ccfg);
        clm_denylist_ = build_clm_control_denylist(tok_);
        if (!cfg_.clm_cold_path.empty()) {
            std::string err;
            if (!clm_->attach_cold_tier2(cfg_.clm_cold_path, &err)) {
                std::fprintf(stderr, "[NemoChonkServer] Warning: failed to attach CLM Tier-2 (%s): %s\n",
                             cfg_.clm_cold_path.c_str(), err.c_str());
            }
        }
        if (!cfg_.clm_path.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(cfg_.clm_path, ec) && !ec) {
                std::string err;
                if (!clm_->load_tier1(cfg_.clm_path, &err)) {
                    // P1-3 + R1: Never silently overwrite an existing .clm file (or an earlier .bak) on load failure/mismatch.
                    std::string bak_suffix = ".bak";
                    {
                        std::ifstream hdr_in(cfg_.clm_path, std::ios::binary);
                        ClmHeader old_hdr{};
                        if (hdr_in.read(reinterpret_cast<char*>(&old_hdr), sizeof(old_hdr)) &&
                            std::memcmp(old_hdr.magic, kClmMagic, sizeof(kClmMagic)) == 0 &&
                            old_hdr.model_hash64 != 0) {
                            char hbuf[24];
                            std::snprintf(hbuf, sizeof(hbuf), ".bak.%016llx",
                                          static_cast<unsigned long long>(old_hdr.model_hash64));
                            bak_suffix = hbuf;
                        }
                    }
                    std::string bak_path = cfg_.clm_path + bak_suffix;
                    std::error_code eec;
                    if (std::filesystem::exists(bak_path, eec) && !eec) {
                        const auto ts = static_cast<unsigned long long>(
                            std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count());
                        bak_path += "." + std::to_string(ts);
                    }
                    std::error_code rec;
                    if (std::filesystem::exists(bak_path, eec) && !eec) {
                        clm_save_disabled_ = true;
                        std::fprintf(stderr,
                            "[NemoChonkServer] Warning: failed to load CLM Tier-1 (%s): %s; "
                            "backup target %s already exists; disabling CLM saves to preserve file!\n",
                            cfg_.clm_path.c_str(), err.c_str(), bak_path.c_str());
                    } else {
                        std::filesystem::rename(cfg_.clm_path, bak_path, rec);
                        if (rec) {
                            clm_save_disabled_ = true;
                            std::fprintf(stderr,
                                "[NemoChonkServer] Warning: failed to load CLM Tier-1 (%s): %s; "
                                "rename to %s failed (%s); disabling CLM saves to preserve file!\n",
                                cfg_.clm_path.c_str(), err.c_str(), bak_path.c_str(), rec.message().c_str());
                        } else {
                            std::fprintf(stderr,
                                "[NemoChonkServer] Warning: failed to load CLM Tier-1 (%s): %s; "
                                "backed up existing file to %s.\n",
                                cfg_.clm_path.c_str(), err.c_str(), bak_path.c_str());
                        }
                    }
                }
            }
        }
        if (!cfg_.clm_path.empty() && !clm_save_disabled_) {
            start_clm_save_worker();
        }
        std::fprintf(stdout,
                     "[NemoChonkServer] CLM sidecar ready (tier1=%zu, tier2=%zu, hash=%016llx, spec=%s, residual=%s, autosave=%d, denylist=%zu)\n",
                     clm_->tier1_size(), clm_->tier2_size(),
                     static_cast<unsigned long long>(ccfg.model_hash64),
                     cfg_.clm_spec_enabled ? "on" : "off",
                     cfg_.clm_residual_enabled ? "on" : "off",
                     std::max(1, cfg_.clm_autosave_every),
                     clm_denylist_.size());
        std::fflush(stdout);
    }
    if (infgram_drafter_enabled_) {
        std::fprintf(stdout,
                     "[NemoChonkServer] InfGram 4 KiB shadow drafter enabled (max_corpus_tokens=%zu, max_file_slots=%zu)\n",
                     infgram_adapter_.config().max_corpus_tokens,
                     infgram_adapter_.config().max_file_slots);
        std::fflush(stdout);
    }
    {
        const bool ig_on = idle_gap::parse_bool_env(hf::env::get("NEFON_IDLE_GAP_SCHEDULER"));
        const int ig_delay_ms = idle_gap::parse_delay_ms_env(hf::env::get("NEFON_IDLE_GAP_DELAY_MS"));
        idle_gap_scheduler_.configure(ig_on, ig_delay_ms);
        if (ig_on) {
            std::fprintf(stderr,
                         "[NemoChonkServer] Wave-98 idle-gap scheduler ON (delay_ms=%d, lazy single SCHED_IDLE thread)\n",
                         ig_delay_ms);
            std::fflush(stderr);
        }
    }
    perf_audit_header_enabled_ = perf_audit::parse_bool_env(hf::env::get("NEFON_PERF_AUDIT_HEADER"));
    perf_audit_report_ = build_perf_audit_report();
    if (perf_audit_header_enabled_) {
        perf_audit::log_report_to_stderr(perf_audit_report_);
    }
}

perf_audit::AuditReport NemoChonkHttpServer::build_perf_audit_report() const {
    perf_audit::AuditInputs in;
    in.edm_draft = (perf_audit::parse_int_env(hf::env::get("NEFON_EDM_DRAFT"), 0) != 0);
    in.mtp_ingraph_step0 = engine_.is_initialized()
        ? engine_.mtp_ingraph_step0_enabled()
        : perf_audit::parse_bool_env(hf::env::get("NEFON_MTP_INGRAPH_STEP0"));
    in.hot_vram_tokens = engine_.is_initialized()
        ? engine_.effective_hot_vram_tokens()
        : perf_audit::parse_int_env(hf::env::get("NEFON_HOT_VRAM_TOKENS"), 0);
    in.hot_plus_mflash_slab = engine_.is_initialized()
        ? engine_.hot_plus_mflash_slab_enabled()
        : perf_audit::parse_bool_env(hf::env::get("NEFON_HOT_PLUS_MFLASH_SLAB"));
    in.mflashkv_requested = engine_.is_initialized()
        ? engine_.mflashkv_gpu_requested()
        : perf_audit::parse_bool_env(hf::env::get("NEFON_MFLASHKV_GPU"));
    in.box64_requested = engine_.is_initialized()
        ? (engine_.box64_decode_requested() || engine_.prefill_box64_requested())
        : (perf_audit::parse_bool_env(hf::env::get("NEFON_DSA_SID64_BOX64_DECODE")) ||
           perf_audit::parse_bool_env(hf::env::get("NEFON_DSA_PREFILL_BOX64")));
    in.idx_vram_slab_mib = engine_.is_initialized()
        ? engine_.vram_idx_slab_mib()
        : w78_t3b::resolve_vram_idx_slab_mib_with_sid64(
              in.hot_vram_tokens,
              hf::env::get("NEFON_IDX_VRAM_SLAB_MIB"),
              hf::env::get("NEFON_8M_VRAM_IDX_SLAB_MIB"),
              perf_audit::parse_bool_env(hf::env::get("NEFON_DSA_SID64_DECODE")),
              in.hot_plus_mflash_slab);
    in.v4_active = engine_.is_initialized()
        ? engine_.v4_loop_enabled()
        : false;
    in.v4_pair_mall_cache = engine_.is_initialized()
        ? engine_.v4_pair_mall_cache()
        : perf_audit::parse_int_env(hf::env::get("NEFON_V4_PAIR_MALL_CACHE"), 0);
    in.specdepth_active = specdepth_policy_.enabled;
    in.specdepth_exact_entropy = engine_.is_initialized()
        ? engine_.specdepth_exact_entropy_enabled()
        : perf_audit::parse_bool_env(hf::env::get("NEFON_SPECDEPTH_EXACT_ENTROPY"));
    in.multi_lora_active = (engine_.runtime_lora_names().size() > 1u);
    in.born_user_scale_norm = perf_audit::parse_bool_env(hf::env::get("NEFON_LORA_BORN_USER_SCALE_NORM"));
    in.v4_macro_tau = engine_.is_initialized()
        ? engine_.v4_macro_tau()
        : perf_audit::parse_float_env(hf::env::get("NEFON_V4_MACRO_TAU"), 0.0f);
    in.any_v4_macro_tau_positive = engine_.is_initialized()
        ? engine_.any_v4_macro_tau_positive()
        : (in.v4_macro_tau > 0.0f ||
           perf_audit::parse_float_env(hf::env::get("NEFON_V4_MACRO_TAU_HIGH"), -1.0f) > 0.0f ||
           perf_audit::parse_float_env(hf::env::get("NEFON_V4_MACRO_TAU_MAX"), -1.0f) > 0.0f ||
           perf_audit::parse_float_env(hf::env::get("NEFON_V4_MACRO_TAU_PERSISTENT"), -1.0f) > 0.0f);
    in.v4_halt_tap_parity = engine_.is_initialized()
        ? engine_.v4_halt_tap_parity()
        : perf_audit::parse_bool_env(hf::env::get("NEFON_V4_HALT_TAP_PARITY"));
    in.aql_requested = engine_.is_initialized()
        ? engine_.aql_replay_requested()
        : (perf_audit::parse_int_env(hf::env::get("NEFON_AQL_REPLAY"), 0) > 0);
    in.aql_actually_active = engine_.is_initialized()
        ? engine_.aql_replay_active()
        : false;
    const bool env_au_int8 = perf_audit::parse_bool_env(hf::env::get("NEFON_OPTICPAK_AU_INT8"));
    const bool env_au_wmma = perf_audit::parse_bool_env(hf::env::get("NEFON_OPTICPAK_AU_INT8_NATIVE_WMMA"));
    if (engine_.is_initialized() && engine_.has_vision()) {
        const auto vst = engine_.vision_status();
        in.opticpak_au_int8 = vst.au_int8_active || env_au_int8;
        in.opticpak_au_int8_native_wmma = vst.au_int8_native_wmma || env_au_wmma;
    } else {
        in.opticpak_au_int8 = env_au_int8;
        in.opticpak_au_int8_native_wmma = env_au_wmma;
    }
    return perf_audit::evaluate(in);
}

NemoChonkHttpServer::~NemoChonkHttpServer() {
    stop();
    stop_clm_save_worker();
    if (!effort_log_path_.empty()) {
        (void)effort_log_.save_to_file(effort_log_path_);
    }
    const bool need_session = !session_file_.empty() && engine_.is_initialized();
    const bool need_clm = (clm_ != nullptr) && !cfg_.clm_path.empty() && !clm_saved_on_stop_.load(std::memory_order_relaxed);
    if (need_session || need_clm) {
        auto lease = turn_gate_.acquire(RequestPriority::High, nullptr, 25, /*allow_after_stop=*/true);
        if (lease) {
            if (need_clm) save_clm_tier1_on_shutdown();
            if (need_session) {
                try {
                    engine_try_save_session(engine_, session_file_);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[NemoChonkServer] session save skipped: %s\n", e.what());
                }
            }
        }
    }
}

void NemoChonkHttpServer::start_clm_save_worker() {
    if (!clm_) return;
    std::lock_guard<std::mutex> lk(clm_save_mtx_);
    if (clm_save_thread_.joinable() || clm_save_stop_) return;
    clm_save_pending_ = false;
    clm_save_thread_ = std::thread([this]() {
        while (true) {
            ClmIngestJob job;
            bool has_job = false;
            bool do_save = false;
            {
                std::unique_lock<std::mutex> lk(clm_save_mtx_);
                clm_save_cv_.wait(lk, [this]() {
                    return clm_save_stop_ || clm_save_pending_ || !clm_ingest_queue_.empty();
                });
                if (!clm_ingest_queue_.empty()) {
                    job = std::move(clm_ingest_queue_.front());
                    clm_ingest_queue_.pop_front();
                    has_job = true;
                } else if (clm_save_pending_) {
                    clm_save_pending_ = false;
                    do_save = true;
                } else if (clm_save_stop_) {
                    break;
                }
            }
            if (has_job) {
                try {
                    process_clm_ingest_job(job);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[NemoChonkServer] CLM ingest error (%s): %s\n",
                                 job.path.c_str(), e.what());
                } catch (...) {
                    std::fprintf(stderr, "[NemoChonkServer] CLM ingest unknown error (%s)\n",
                                 job.path.c_str());
                }
                continue;
            }
            if (do_save && clm_ && !cfg_.clm_path.empty() && !clm_save_disabled_) {
                try {
                    std::string clm_err;
                    if (!clm_->save_tier1_atomic(cfg_.clm_path, &clm_err)) {
                        std::fprintf(stderr, "[NemoChonkServer] Async CLM autosave failed (%s): %s\n",
                                     cfg_.clm_path.c_str(), clm_err.c_str());
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[NemoChonkServer] Async CLM autosave exception (%s): %s\n",
                                 cfg_.clm_path.c_str(), e.what());
                } catch (...) {
                    std::fprintf(stderr, "[NemoChonkServer] Async CLM autosave unknown exception (%s)\n",
                                 cfg_.clm_path.c_str());
                }
            }
        }
    });
}

bool NemoChonkHttpServer::enqueue_clm_ingest_jobs(std::vector<ClmIngestJob> jobs, bool* shutting_down) {
    if (shutting_down) *shutting_down = false;
    if (!clm_ || jobs.empty()) return true;
    start_clm_save_worker();
    {
        std::lock_guard<std::mutex> lk(clm_save_mtx_);
        if (clm_save_stop_) {
            if (shutting_down) *shutting_down = true;
            return false;
        }
        if (clm_ingest_queue_.size() + jobs.size() > kMaxClmIngestQueue) {
            return false;
        }
        for (auto& j : jobs) {
            clm_ingest_queue_.push_back(std::move(j));
        }
    }
    clm_save_cv_.notify_one();
    return true;
}

void NemoChonkHttpServer::process_clm_ingest_job(ClmIngestJob& job) {
    if (!clm_) return;
    std::vector<ClmRecordKey> new_keys;
    size_t replaced = 0;
    auto ingest_sliced = [&](const std::vector<int32_t>& toks) {
        if (toks.size() <= kClmSpecMinSuffixLen) return;
        size_t pos = 0;
        while (pos < toks.size()) {
            const size_t ctx_start = (pos > kClmSpecMaxSuffixLen) ? (pos - kClmSpecMaxSuffixLen) : 0;
            const size_t slice_end = std::min(toks.size(), pos + kClmIngestSliceTokens);
            const size_t first_target = pos - ctx_start;
            replaced += clm_->record_token_sequence(
                toks.data() + ctx_start,
                slice_end - ctx_start,
                job.scope_id,
                first_target,
                /*replace=*/true,
                &new_keys);
            pos = slice_end;
            if (pos < toks.size()) {
                std::this_thread::yield();
            }
        }
    };
    ingest_sliced(job.raw_tokens);
    ingest_sliced(job.esc_tokens);
    if (!job.path.empty()) {
        const auto stale = clm_ingest_tracker_.update_file(job.scope_id, job.path, job.rev, std::move(new_keys));
        if (!stale.empty()) {
            replaced += clm_->clear_spec_for_keys(stale);
        }
    }
    if (replaced > 0) {
        clm_ingest_replaced_.fetch_add(static_cast<uint64_t>(replaced), std::memory_order_relaxed);
    }
}

void NemoChonkHttpServer::stop_clm_save_worker() {
    std::thread t;
    {
        std::lock_guard<std::mutex> lk(clm_save_mtx_);
        clm_save_stop_ = true;
        if (clm_save_thread_.joinable()) {
            t = std::move(clm_save_thread_);
        }
    }
    clm_save_cv_.notify_all();
    if (t.joinable()) {
        t.join();
    }
}

void NemoChonkHttpServer::trigger_clm_async_save() {
    if (!clm_ || cfg_.clm_path.empty() || clm_save_disabled_) return;
    {
        std::lock_guard<std::mutex> lk(clm_save_mtx_);
        if (clm_save_stop_ || !clm_save_thread_.joinable()) return;
        clm_save_pending_ = true;
    }
    clm_save_cv_.notify_one();
}

void NemoChonkHttpServer::save_clm_tier1_on_shutdown() {
    if (!clm_ || cfg_.clm_path.empty() || clm_save_disabled_) return;
    if (clm_saved_on_stop_.exchange(true, std::memory_order_acq_rel)) return;
    std::string err;
    if (!clm_->save_tier1_atomic(cfg_.clm_path, &err)) {
        std::fprintf(stderr, "[NemoChonkServer] CLM shutdown save failed (%s): %s\n",
                     cfg_.clm_path.c_str(), err.c_str());
        std::fflush(stderr);
    } else {
        std::fprintf(stdout, "[NemoChonkServer] Saved CLM Tier-1 (%zu entries) to %s\n",
                     clm_->tier1_size(), cfg_.clm_path.c_str());
        std::fflush(stdout);
    }
}

void NemoChonkHttpServer::refresh_vram_snapshot() noexcept {
    if (!engine_.is_initialized()) return;
    (void)cudaSetDevice(cfg_.device_id);
    size_t free_b = 0;
    size_t tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && tot_b > 0) {
        cached_vram_free_bytes_.store(free_b, std::memory_order_relaxed);
        cached_vram_total_bytes_.store(tot_b, std::memory_order_relaxed);
    }
    engine_.refresh_moe_stats_snapshot();
}

void NemoChonkHttpServer::start_opticpak_warmup() {
    if (!engine_.has_vision() ||
        !mult_kv_shadow_env_enabled(hf::env::get("NEFON_OPTICPAK_BOOT_WARMUP")) ||
        stop_requested_.load(std::memory_order_acquire)) {
        return;
    }
    const char* sz_env = hf::env::get("NEFON_OPTICPAK_WARMUP_SIZES");
    const bool w90_turbo = mult_kv_shadow_env_enabled(hf::env::get("NEFON_OPTICPAK_W90_TURBO"));
    const char* default_sizes = w90_turbo ? opticpak::kOpticPakW90DefaultWarmupSizes : "1280x720";
    const auto sizes = opticpak::parse_opticpak_warmup_sizes(sz_env ? sz_env : "", default_sizes);
    if (sizes.empty()) return;
    (void)opticpak_warmup_.start([this, sizes](const std::atomic<bool>& stop_flag) {
        std::atomic<bool> preempted{false};
        auto cancel_fn = [this, &stop_flag, &preempted]() {
            return stop_flag.load(std::memory_order_acquire) ||
                   stop_requested_.load(std::memory_order_acquire) ||
                   preempted.load(std::memory_order_acquire);
        };
        if (stop_flag.load(std::memory_order_acquire) ||
            stop_requested_.load(std::memory_order_acquire)) {
            return;
        }
        auto lease = turn_gate_.acquire(
            RequestPriority::Background,
            [this, &stop_flag]() {
                return stop_flag.load(std::memory_order_acquire) ||
                       stop_requested_.load(std::memory_order_acquire);
            },
            25, /*allow_after_stop=*/false, &preempted);
        if (!lease.acquired() || cancel_fn()) return;
        double gpu_ms = 0.0;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = engine_.warmup_vision(sizes, gpu_ms, err, cancel_fn);
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (ok) {
            std::fprintf(stderr,
                "[opticpak] boot warmup: %zu encode(s) ok in %.1f ms (gpu %.1f ms, 0 B perm VRAM)\n",
                sizes.size(), wall_ms, gpu_ms);
        } else if (err != "cancelled") {
            std::fprintf(stderr,
                "[opticpak] boot warmup: %zu encode(s) FAILED in %.1f ms: %s\n",
                sizes.size(), wall_ms, err.c_str());
        }
        std::fflush(stderr);
    });
}

void NemoChonkHttpServer::stop_opticpak_warmup() {
    opticpak_warmup_.stop();
}

void NemoChonkHttpServer::stop() {
    stop_requested_.store(true);
    idle_gap_scheduler_.stop();
    opticpak_warmup_.request_cancel();
    turn_gate_.notify_stop();
    batch_cohorts_.notify_all();
    stop_hetero_batch_runner();
    stop_opticpak_warmup();
    if (pro7_async_vision_) {
        pro7_async_vision_->stop();
    }
    live_monitor_.notify_stop();
    gpu_telemetry_.stop();
    if (void* p = svr_ptr_.load(std::memory_order_acquire)) {
        static_cast<httplib::Server*>(p)->stop();
    }
}

std::shared_ptr<const GrammarVocabIndex> NemoChonkHttpServer::ensure_grammar_vocab() {
    std::call_once(grammar_vocab_once_, [this]() {
        grammar_vocab_ = build_tekken_grammar_vocab(tok_);
    });
    return grammar_vocab_;
}

// Wave-143-A (default OFF): construct, bind and start the CCD0-pinned host drafter.
// Called at most once (vcache_arm_once_). Returns immediately when the flag is off, so the
// default path adds exactly one call_once test per admitted request and nothing else.
// The grammar source holds a NON-owning pointer into grammar_vocab_->token_bytes; the
// shared_ptr member above outlives vcache_drafter_ (declared after it), so the pointer stays
// valid for the whole server lifetime. The suffix / cross-slot sources need no vocabulary.
void NemoChonkHttpServer::vcache_drafter_arm() {
    if (vcache_drafter_) return;
    w143a::VCacheGrammarDrafter::Config cfg = w143a::VCacheGrammarDrafter::config_from_env();
    if (!cfg.enabled) {
        w143a::telemetry().enabled.store(0u, std::memory_order_relaxed);
        return;
    }
    auto drafter = std::make_unique<w143a::VCacheGrammarDrafter>();
    const auto vocab = ensure_grammar_vocab();
    drafter->bind_vocab(vocab ? &vocab->token_bytes : nullptr);
    drafter->start(cfg);
    std::fprintf(stderr,
                 "[W143-A] CCD0 V-Cache drafter armed: arena=%llu B (%.2f MiB), vocab=%d, "
                 "grammar=%s, ccd0_pinned=%d, k0_bypass=%d\n",
                 static_cast<unsigned long long>(drafter->footprint_bytes()),
                 static_cast<double>(drafter->footprint_bytes()) / (1024.0 * 1024.0),
                 drafter->vocab_size(), drafter->grammar_available() ? "on" : "off",
                 drafter->ccd0_pinned() ? 1 : 0, drafter->k0_enabled() ? 1 : 0);
    vcache_drafter_ = std::move(drafter);
}

// WAVE-145-B (default OFF): arm the CCD0 EPOCH_TAGGED_RCU shared repo suffix-trie behind
// NEFON_B4_VCACHE_SHARED_RCU_TRIE=1. The exact 96 MiB L3 budget planner is the ONLY gate:
// 48 MiB DELTA_10% with the W143-A 9.03 MiB shared base -> ws 79.03 / peak 83.83 / margin +12.17 MiB;
// >= 64 MiB or FULL_COPY_2x >= 32 MiB or peak > 96 MiB are hard-rejected (fail-closed, never armed).
// The single background writer thread is pinned to the CCD0 cores (0-7) that own the 3D V-Cache.
void NemoChonkHttpServer::rcu_repo_trie_arm() {
    if (rcu_repo_trie_ || !b4_vcache_shared_rcu_trie_enabled_) return;
    w144e::VcacheRcuBudgetRequest req{};
    req.requested_cap_mib = w144e::kRcuOptimalSharedCapMiB;   // 48 MiB
    req.w143a_base_mib    = w144e::kW143ABaseSharedMiB;       // 9.03 MiB (shared W143-A base)
    req.w143a_per_slot    = false;
    req.mode              = w144e::RcuUpdateMode::Delta10Pct;
    auto bridge = std::make_unique<w144e::RcuRepoTrieBridge>();
    const w144e::VcacheRcuBudgetDecision dec = bridge->arm(req);
    if (!dec.ok || !bridge->armed()) {
        std::fprintf(stderr,
                     "[W145-B] RCU repo-trie NOT armed: budget %s (cap=%.2f MiB peak=%.2f MiB)\n",
                     w144e::rcu_cap_status_name(dec.status), req.requested_cap_mib, dec.peak_ws_mib);
        return;
    }
    uint64_t ccd0_mask = 0;
#if defined(__linux__)
    ccd0_mask = 0xFFull; // CCD0 = physical cores 0..7 on the 7950X3D (96 MB stacked L3)
#endif
    bridge->start_writer(ccd0_mask);
    std::fprintf(stderr,
                 "[W145-B] CCD0 RCU repo-trie armed: cap=%.2f MiB budget=%zu B (%.2f MiB) ws=%.2f "
                 "peak=%.2f margin=%.2f MiB delta=%.2f MiB writer=%s\n",
                 dec.effective_cap_mib, bridge->budget_bytes(),
                 static_cast<double>(bridge->budget_bytes()) / (1024.0 * 1024.0),
                 dec.working_set_mib, dec.peak_ws_mib, dec.margin_mib, dec.delta_overhead_mib,
                 bridge->writer_running() ? "on" : "off");
    rcu_repo_trie_ = std::move(bridge);
}

std::shared_ptr<const std::array<std::uint16_t, ::nefon::bp3::kVocabSize>>
NemoChonkHttpServer::ensure_bp3_lut() {
    std::call_once(bp3_lut_once_, [this]() {
        auto lut = std::make_shared<std::array<std::uint16_t, ::nefon::bp3::kVocabSize>>();
        ::nefon::bp3::LutStatus st = ::nefon::bp3::LutStatus::WrongSize;
        bool ok = false;
        if (!bp3_lut_path_.empty()) {
            ok = ::nefon::bp3::load_lut_file(bp3_lut_path_.c_str(), *lut, &st);
        } else {
            st = ::nefon::bp3::build_lut_from_tekken(tok_, *lut);
            ok = (st == ::nefon::bp3::LutStatus::Ok);
        }
        if (ok) {
            bp3_lut_ = std::move(lut);
        } else {
            std::fprintf(stderr,
                "[NemoChonkServer][WARN] BP-3 Tekken safety LUT validation failed (status=%u, fail-closed): '%s'\n",
                static_cast<unsigned>(st),
                bp3_lut_path_.empty() ? "<in-memory>" : bp3_lut_path_.c_str());
            std::fflush(stderr);
        }
    });
    return bp3_lut_;
}

const std::vector<int32_t>& NemoChonkHttpServer::ensure_nowait_tokens() {
    std::call_once(nowait_tokens_once_, [this]() {
        nowait_tokens_ = resolve_nowait_token_ids(tok_);
    });
    return nowait_tokens_;
}

// Wave-77B: opt-in NEFON_MULT_KV_SHADOW=1 per-request shadow log (see count_mult_kv_shadow_candidates).
void NemoChonkHttpServer::log_mult_kv_shadow(uint64_t rid, const int64_t* ids, size_t n, size_t prefix_hit) {
    try {
        const MultKvShadowReport r = mult_kv_shadow_.record(ids, n, prefix_hit);
        std::fprintf(stderr,
                     "[NemoChonkServer] mult_kv_shadow rid=%llu prompt_tokens=%llu prefix_hit=%llu "
                     "candidates=%llu spans=%llu est_kv_reduction=%.4f (match_len>=%u)\n",
                     static_cast<unsigned long long>(rid),
                     static_cast<unsigned long long>(r.prompt_tokens),
                     static_cast<unsigned long long>(r.prefix_hit_tokens),
                     static_cast<unsigned long long>(r.repeat_candidates),
                     static_cast<unsigned long long>(r.repeat_spans),
                     r.est_kv_reduction, mult_kv_shadow_.match_len_min());
        std::fflush(stderr);
    } catch (const std::exception& e) {
        // Telemetry must never fail a request (only std::bad_alloc is possible here).
        std::fprintf(stderr, "[NemoChonkServer] mult_kv_shadow rid=%llu skipped: %s\n",
                     static_cast<unsigned long long>(rid), e.what());
    }
}

int NemoChonkHttpServer::effective_max_ctx() const {
    const int kv_cap = engine_.batch_slab_mode()
        ? std::min(engine_.max_seq_len(), engine_.slot_slab_cap()) : engine_.max_seq_len();
    if (cfg_.max_context_override > 0) return std::min(kv_cap, cfg_.max_context_override);
    return kv_cap;
}

size_t NemoChonkHttpServer::live_progress_seq_len() const {
    const int cur = std::max(0, engine_.current_seq_len());
    const int done = engine_.prefill_done_toks();
    const int total = engine_.prefill_total_toks();
    // Only lift while a prefill is in flight; afterwards cur_pos is authoritative (rollbacks, truncation).
    return static_cast<size_t>((total > done) ? std::max(cur, done) : cur);
}

int32_t NemoChonkHttpServer::sample_logits(
    const float* logits,
    int vocab_size,
    const NemoChonkGenParams& params,
    const std::vector<int64_t>& gen_ids,
    uint64_t& rng_state,
    int32_t banned_tok,
    int32_t banned_tok2,
    const uint32_t* grammar_mask) const
{
    return sample_logits_host(
        logits, vocab_size, params, gen_ids, rng_state, banned_tok, banned_tok2, grammar_mask,
        engine_.mask_reserved_992_995(), static_cast<int32_t>(tok_.eos_token_id()));
}

int32_t sample_logits_host(
    const float* logits,
    int vocab_size,
    const NemoChonkGenParams& params,
    const std::vector<int64_t>& gen_ids,
    uint64_t& rng_state,
    int32_t banned_tok,
    int32_t banned_tok2,
    const uint32_t* grammar_mask,
    bool mask_reserved_992_995,
    int32_t eos_id)
{
    const bool mask_res = mask_reserved_992_995 && (vocab_size > kReservedMaskHi);
    auto mask_allows = [grammar_mask, vocab_size, mask_res](int i) noexcept -> bool {
        if (mask_res && is_reserved_token_992_995(i, vocab_size, true)) return false;
        return !grammar_mask || (((grammar_mask[i >> 5] >> (i & 31)) & 1u) != 0u);
    };
    // Banned tokens are skipped outright below, so no bias or penalty can resurrect them.
    const bool has_bias = !params.logit_bias.empty();
    const bool has_penalties = !gen_ids.empty() &&
                               (std::fabs(params.repetition_penalty - 1.0f) > 1e-5f ||
                                std::fabs(params.presence_penalty) > 1e-5f ||
                                std::fabs(params.frequency_penalty) > 1e-5f);
    std::vector<float> buf;
    const float* lptr = logits;
    if (has_bias || has_penalties) {
        buf.assign(logits, logits + vocab_size);
        // P2-2: Apply repetition/presence/frequency penalties FIRST, then logit_bias /
        // hard-bans SECOND — matching GPU launch_sampler_apply_penalties_bias so
        // multiplicative penalties can never weaken or flip a hard ban.
        if (has_penalties) {
            std::unordered_map<int32_t, int> counts;
            counts.reserve(gen_ids.size());
            for (int64_t id : gen_ids) {
                if (id >= 0 && id < vocab_size) ++counts[static_cast<int32_t>(id)];
            }
            for (const auto& [tok, cnt] : counts) {
                float v = buf[tok];
                if (std::fabs(params.repetition_penalty - 1.0f) > 1e-5f) {
                    v = (v > 0.0f) ? (v / params.repetition_penalty) : (v * params.repetition_penalty);
                }
                v -= params.presence_penalty;
                v -= params.frequency_penalty * static_cast<float>(cnt);
                buf[tok] = v;
            }
        }
        if (!params.logit_bias.empty()) {
            for (const auto& [tok, bias] : params.logit_bias) {
                if (tok >= 0 && tok < vocab_size) {
                    // Hard-ban sentinel (<= -1e29f): assign directly so large positive
                    // logits or prior penalties can never lift a banned token (matches
                    // GPU sampler_apply_bias_kernel: b <= -1e29f ? -1e30f : dst + b).
                    buf[tok] = (bias <= -1e29f) ? -1e30f : (buf[tok] + bias);
                }
            }
        }
        lptr = buf.data();
    }

    // Greedy fast path (also exact when top_k == 1): single O(V) argmax scan,
    // zero heap allocation, zero sort, zero exp().
    if (params.temperature <= 1e-6f || params.top_k == 1) {
        int32_t best = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (i == banned_tok || i == banned_tok2) continue;
            if (!mask_allows(i)) continue;
            if (best < 0 || lptr[i] > best_v) {
                best_v = lptr[i];
                best = i;
            }
        }
        return (best >= 0) ? best : eos_id;
    }

    const float inv_t = 1.0f / params.temperature;
    std::vector<std::pair<float, int32_t>> top;
    if (params.top_k > 1 && params.top_k <= 256) {
        // Bounded min-heap single O(V) pass: avoids allocating/sorting 147K pairs.
        const size_t target_k = static_cast<size_t>(params.top_k);
        top.reserve(target_k);
        auto worse = [](const auto& a, const auto& b) noexcept { return a.first > b.first; };
        for (int i = 0; i < vocab_size; ++i) {
            if (i == banned_tok || i == banned_tok2) continue;
            if (!mask_allows(i)) continue;
            const float v = lptr[i];
            if (top.size() < target_k) {
                top.emplace_back(v, i);
                if (top.size() == target_k) {
                    std::make_heap(top.begin(), top.end(), worse);
                }
            } else if (v > top[0].first) {
                std::pop_heap(top.begin(), top.end(), worse);
                top.back() = {v, i};
                std::push_heap(top.begin(), top.end(), worse);
            }
        }
        if (top.empty()) return eos_id;
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        // Pass 1: find max allowed logit so Pass 2 skips negligible tail tokens
        // (avoids sorting & exp() over all 147K vocab entries).
        float max_scan = -std::numeric_limits<float>::infinity();
        bool any_allowed = false;
        bool all_finite = true;
        for (int i = 0; i < vocab_size; ++i) {
            if (i == banned_tok || i == banned_tok2) continue;
            if (!mask_allows(i)) continue;
            const float v = lptr[i];
            if (!std::isfinite(v)) {
                all_finite = false;
            }
            if (!any_allowed || v > max_scan) {
                max_scan = v;
                any_allowed = true;
            }
        }
        if (!any_allowed) return eos_id;

        const bool can_prune = all_finite && std::isfinite(max_scan);
        if (can_prune) {
            float neg_cut = 25.0f; // exp(-25) = 1.39e-11 (max total tail < 2.1e-6 at V=147K)
            if (params.min_p > 0.0f && params.min_p < 1.0f) {
                const float min_p_neg = -std::log(params.min_p) + 1e-4f;
                if (min_p_neg >= 0.0f && min_p_neg < neg_cut) {
                    neg_cut = min_p_neg;
                }
            }
            top.reserve(grammar_mask ? 256u : 1024u);
            for (int i = 0; i < vocab_size; ++i) {
                if (i == banned_tok || i == banned_tok2) continue;
                if (!mask_allows(i)) continue;
                const float v = lptr[i];
                if ((v - max_scan) * inv_t >= -neg_cut) {
                    top.emplace_back(v, i);
                }
            }
        } else {
            top.reserve(grammar_mask ? 1024u : static_cast<size_t>(vocab_size));
            for (int i = 0; i < vocab_size; ++i) {
                if (i == banned_tok || i == banned_tok2) continue;
                if (!mask_allows(i)) continue;
                top.emplace_back(lptr[i], i);
            }
        }
        if (top.empty()) return eos_id;

        const int avail = static_cast<int>(top.size());
        const bool use_topk = (params.top_k > 0 && params.top_k < avail);
        const int K_sel = use_topk ? params.top_k : avail;
        if (use_topk) {
            std::nth_element(top.begin(), top.begin() + K_sel, top.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            top.resize(static_cast<size_t>(K_sel));
        }
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const int K = static_cast<int>(top.size());
    const float max_l = top[0].first;
    std::vector<float> probs(static_cast<size_t>(K));
    double sum = 0.0;
    for (int i = 0; i < K; ++i) {
        const float p = std::exp((top[i].first - max_l) * inv_t);
        probs[static_cast<size_t>(i)] = p;
        sum += p;
    }
    if (!(sum > 0.0)) return top[0].second;
    const double inv_sum = 1.0 / sum;

    int keep = K;
    if (params.min_p > 0.0f && params.min_p < 1.0f) {
        const float thresh = probs[0] * params.min_p;
        for (int i = 1; i < keep; ++i) {
            if (probs[static_cast<size_t>(i)] < thresh) {
                keep = i;
                break;
            }
        }
    }
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += probs[static_cast<size_t>(i)] * inv_sum;
            if (cum >= static_cast<double>(params.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    keep = std::max(1, keep);
    double sub_sum = 0.0;
    for (int i = 0; i < keep; ++i) sub_sum += probs[static_cast<size_t>(i)];
    const double r = uniform01(rng_state) * sub_sum;
    double acc = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (acc >= r) return top[static_cast<size_t>(i)].second;
    }
    return top[static_cast<size_t>(keep - 1)].second;
}

NemoChonkHttpServer::EffortResolution NemoChonkHttpServer::resolve_effort_for_request(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    ChatEncodeOptions& copts,
    int max_tokens,
    const std::string& eff_norm,
    const RuntimeConfig* rc,
    std::optional<EffortSwitchMode> mode_override,
    const std::string* vision_sentinel_prefix,
    const std::vector<opticpak::OpticPakEncodedImage>* vision_enc_imgs,
    bool persistent_mode)
{
    EffortResolution er;
    er.effective_effort = eff_norm;
    EffortSwitchMode mode = resolve_effort_switch_mode_from_env();
    if (mode_override.has_value()) {
        mode = *mode_override;
    } else if (rc) {
        mode = parse_effort_switch_mode(rc->effort_switch_mode);
    }

    bool in_tool_loop = false;
    const auto keys = compute_effort_user_keys(messages, tools, &in_tool_loop);
    if (mode == EffortSwitchMode::Exact || mode == EffortSwitchMode::Cap || mode == EffortSwitchMode::Hybrid) {
        const auto pol = resolve_effort_switch_policy(effort_log_, keys, eff_norm, mode, max_tokens);
        copts.effort_layout = pol.layout;
        er.effective_effort = pol.effective_effort;
        er.header_value = pol.header_value;
        er.cap_think_budget = pol.cap_think_budget;
        return er;
    }

    const uint8_t want_id = effort_string_to_id(eff_norm);
    // EffortSwitchMode::Append (Wave-80 GAP-03/04 + W81 Astra §5.1): media-aware, race-free probe
    // using EACH candidate's actual resulting effective V4 tier (not a single global eff_norm tier).
    auto cached_fn = [&](const EffortLog::Layout& candidate) -> size_t {
        if (!engine_.is_initialized()) return 0;
        const std::string cand_eff = (want_id == 0u || candidate.empty())
            ? eff_norm
            : std::string(effort_id_to_string(candidate.back()));
        hf::nemochonk::v4_nested::V4EffortTier cand_tier = hf::nemochonk::v4_nested::V4EffortTier::Medium;
        if (eff_norm == "none" || cand_eff == "none") {
            cand_tier = hf::nemochonk::v4_nested::V4EffortTier::None;
        } else if (persistent_mode) {
            cand_tier = hf::nemochonk::v4_nested::V4EffortTier::Persistent;
        } else if (!hf::nemochonk::v4_nested::parse_v4_effort_tier(cand_eff, cand_tier)) {
            cand_tier = hf::nemochonk::v4_nested::V4EffortTier::Medium;
        }
        const bool cand_skip = (cand_tier == hf::nemochonk::v4_nested::V4EffortTier::None &&
                                !(engine_.v4_none_adaptive() && !engine_.v4_skip_on_effort_none()));
        ChatEncodeOptions probe = copts;
        probe.effort_layout = candidate;
        try {
            if (vision_sentinel_prefix && !vision_sentinel_prefix->empty() &&
                vision_enc_imgs && !vision_enc_imgs->empty()) {
                std::vector<int64_t> ids;
                std::shared_ptr<omni::EmbedOverrideTable> mm;
                render_vision_prompt_and_overrides(
                    chat_, tok_, messages, tools, probe,
                    *vision_sentinel_prefix, *vision_enc_imgs, ids, mm);
                return engine_.prefix_match_len_for_effort(
                    ids.data(), ids.size(), cand_tier, cand_skip, mm.get());
            }
            const auto ids = chat_.render_tokens(messages, tools, probe);
            return engine_.prefix_match_len_for_effort(
                ids.data(), ids.size(), cand_tier, cand_skip);
        } catch (...) {
            return 0;
        }
    };
    const auto plan = effort_log_.plan(keys, want_id, in_tool_loop, cached_fn);
    copts.effort_layout = plan.layout;
    if (plan.pending) {
        er.effective_effort = plan.layout.empty() ? eff_norm : std::string(effort_id_to_string(plan.layout.back()));
        if (want_id == 1u) {
            // Lowering to "low" mid-tool-loop applies 768 token cap immediately via ThinkBudget!
            er.cap_think_budget = kEffortLowThinkCapTokens;
            er.header_value = format_effort_response_header(eff_norm, "capped");
        } else {
            er.header_value = format_effort_response_header(eff_norm, "pending");
        }
        if (want_id == 0u) {
            // [THINK] is hard-banned for "none" even while the old header is still active, so
            // run as a non-thinking turn (forced tools must not wait for a [/THINK]).
            er.effective_effort = eff_norm;
        }
    } else if (plan.switched) {
        er.header_value = format_effort_response_header(eff_norm, "appended");
        if (!effort_log_path_.empty()) {
            (void)effort_log_.save_to_file(effort_log_path_);
        }
    } else {
        er.header_value = format_effort_response_header(eff_norm, "exact");
    }
    return er;
}

// ============================================================================
// Wave-48B / Wave-82 Track B2: HeteroBatchRunner wrapper around the mockable
// header-only HeteroStreamBatchRunner<ServerHeteroBackend>.
// ============================================================================
namespace {

struct ServerHeteroBackend {
    NemoChonkHttpServer& owner;
    PriorityTurnGate& turn_gate;
    BatchCircuitBreaker& circuit_breaker;
    BatchTelemetryCounters& telemetry;
    int device_id = 0;

    void on_worker_thread_init() noexcept {
        (void)cudaSetDevice(device_id);
    }

    int max_batch_slots() const noexcept {
        return engine_max_batch_slots(owner_engine());
    }

    int slot_cap() const noexcept {
        return engine_hetero_slot_cap(owner_engine(), owner_effective_max_ctx());
    }

    int slot_hot_vram_cap() const noexcept {
        return owner_engine().slot_hot_vram_cap();
    }

    bool batch_host_2mib_spill_ready() const noexcept {
        return owner_engine().batch_host_2mib_spill_ready();
    }

    int vocab_size() const noexcept {
        return owner_engine().config().vocab_size;
    }

    bool has_effective_runtime_lora() const noexcept {
        return owner_engine().has_effective_runtime_lora_snapshot();
    }

    bool matches_lora_stack(std::string_view expected) const {
        const auto cur = owner_engine().active_runtime_lora_snapshot();
        return expected == batch_unlock::make_canonical_lora_stack_id(cur.name, static_cast<int>(cur.phase));
    }

    // Wave-110 C: isolated-DIG per-slot MTP ring (post-prefill cursor != 0), sticky re-arm on
    // runner drain, and per-step resident-LoRA selection for mixed :answer cohorts.
    bool batch_mtp_slot_ring_active() const noexcept { return owner_engine().batch_mtp_slot_ring_active(); }
    void rearm_hot_vram_for_idle_batch() {
        auto& e = owner_engine();
        if (!hf::nemochonk::w110c::should_rearm_on_runner_drain(
                e.hot_vram_rearm_pending(), false, /*env_enabled=*/true)) {
            return;
        }
        const int cap = e.slot_hot_vram_cap();
        if (cap >= 2) (void)e.try_rearm_hot_vram_for_batch(static_cast<size_t>(cap));
    }
    // Wave-112 Track A (P0 #4): called under engine lease right before starting a fresh B=4 cohort
    // when active_slots == 0. If a preceding solo >131K turn spilled Hot-VRAM while short requests
    // were waiting for the engine lease, immediately re-arm Hot-VRAM before prefill_into_slot().
    bool ensure_hot_vram_ready_for_batch_cohort(size_t max_needed_tokens) {
        auto& e = owner_engine();
        const size_t needed = std::max<size_t>(2u, max_needed_tokens);
        const auto act = hf::nemochonk::w111::resolve_b4_cohort_hot_vram_action(
            e.batch_slab_mode(),
            e.hot_vram_tier_configured(),
            e.hot_vram_tier_active(),
            e.batch_disjoint_ready(),
            needed,
            e.slot_hot_vram_cap());
        if (act == hf::nemochonk::w111::B4CohortHotVramAction::ReadyAsIs) {
            return true;
        }
        if (act == hf::nemochonk::w111::B4CohortHotVramAction::RearmHotVram) {
            invalidate_live_exact();
            (void)e.try_rearm_hot_vram_for_batch(needed);
            return e.batch_slab_mode() || e.batch_disjoint_ready();
        }
        return false;
    }
    bool lora_hot_resident(std::string_view name) const {
        const std::string n(name);
        return owner_engine().runtime_lora_hot_resident(n);
    }
    bool begin_row_lora(const int* slots, const int* ids, int count, int unparked) {
        return owner_engine().begin_row_lora(slots, ids, count, unparked);
    }
    void end_row_lora() noexcept { owner_engine().end_row_lora(); }
    int runtime_lora_index(std::string_view name) const {
        return owner_engine().runtime_lora_index_of(std::string(name));
    }
    bool lora_phase_applies(std::string_view name, int phase) const noexcept {
        return owner_engine().runtime_lora_phase_applies(std::string(name), phase);
    }
    int lora_gate_mask(std::string_view name) const noexcept {
        return owner_engine().runtime_lora_gate_mask(std::string(name));
    }
    void set_active_lora(std::string_view name) {
        if (!owner_engine().set_active_runtime_lora(std::string(name), -1)) {
            throw std::runtime_error("NemoChonkHttpServer: set_active_runtime_lora failed for '" +
                                     std::string(name) + "'");
        }
    }
    void get_greedy_bans(int32_t& out_a, int32_t& out_b) const noexcept {
        out_a = owner_engine().greedy_banned_token();
        out_b = owner_engine().greedy_banned_token2();
    }

    void set_greedy_bans(int32_t ba, int32_t bb) noexcept {
        owner_engine().set_greedy_banned_token(ba);
        owner_engine().set_greedy_banned_token2(bb);
    }

    int batch_mtp_max_k() const noexcept {
        return engine_batch_mtp_max_k(owner_engine());
    }
    NemoChonkEngine& splice_engine() noexcept { return owner_engine(); }

    void prepare_dice_batch_slots(const int32_t* slot_ids,
                                  const NemoChonkSampleParams* row_sp,
                                  int B,
                                  bool allow_dice) noexcept {
        engine_prepare_dice_batch_slots(owner_engine(), slot_ids, row_sp, B, allow_dice);
    }

    void prepare_nowait_batch_uniform(float neg_strength) noexcept {
        if constexpr (requires { owner_engine().prepare_nowait_batch_uniform(neg_strength); }) {
            owner_engine().prepare_nowait_batch_uniform(neg_strength);
        } else {
            (void)neg_strength;
        }
    }

    NemoChonkEngine::BatchMtpDraftResult draft_mtp_batch(
        const int32_t* slot_ids,
        const int64_t* last_tokens,
        const int32_t* mtp_suffix_lens,
        int shared_prefix_len,
        int B,
        int max_k,
        const int32_t* slot_max_k_override)
    {
        return engine_draft_mtp_batch(
            owner_engine(), slot_ids, last_tokens, mtp_suffix_lens,
            shared_prefix_len, B, max_k, slot_max_k_override);
    }

    NemoChonkEngine::BatchMtpVerifyResult forward_batch_verify(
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
        int top_logprobs_k)
    {
        return engine_forward_batch_verify(
            owner_engine(), slot_ids, pending_tokens, draft_ids, draft_k,
            suffix_lens, mtp_suffix_lens, shared_prefix_len, B,
            slot_sample_params, want_topk_logprobs, top_logprobs_k);
    }

    void set_lora_expect_think(bool v) noexcept {
        owner_engine().set_lora_expect_think(v);
    }

    bool slot_prefix_enabled() const noexcept { return owner_engine().batch_prefix_stats().enabled; }
    bool slot_prefill_resumable() const noexcept { return owner_engine().slot_prefill_resumable(); }
    int slot_prefill_v4_tail_tokens() const noexcept { return owner_engine().slot_prefill_v4_tail_tokens(); }
    int restore_longest_prefix_into_slot(int slot, const int64_t* tokens, int count, int shared,
                                         uint64_t tag = 0, int max_restore = 0) {
        return owner_engine().restore_longest_prefix_into_slot(slot, tokens, count, shared, tag, max_restore);
    }
    void checkpoint_slot_prefix(int slot, const int64_t* tokens, int end, int restored, uint64_t tag = 0,
                                std::shared_ptr<std::vector<uint8_t>> staged = {}) {
        owner_engine().checkpoint_slot_prefix(slot, tokens, end, restored, tag, std::move(staged));
    }
    void prefill_into_slot(int slot, const int64_t* tokens, int count) {
        owner_engine().prefill_into_slot(slot, tokens, count);
    }

    void prefill_slot_range(int slot, const int64_t* tokens, int start_tok, int end_tok,
                            w124::Prefill* request = nullptr) {
        owner_engine().prefill_slot_range(slot, tokens, start_tok, end_tok, request);
    }

    using BatchSlotToolPeekSnap = NemoChonkEngine::BatchSlotToolPeekSnap;

    void append_tokens_to_slot(int slot, int start_pos, const int64_t* tokens, int count) {
        owner_engine().append_tokens_to_slot(slot, start_pos, tokens, count);
    }

    bool snapshot_batch_slot_gdp(int slot, int pos, BatchSlotToolPeekSnap& out) noexcept {
        return owner_engine().snapshot_batch_slot_gdp(slot, pos, out);
    }

    bool restore_batch_slot_gdp(int slot, BatchSlotToolPeekSnap& snap) noexcept {
        return owner_engine().restore_batch_slot_gdp(slot, snap);
    }

    void discard_batch_slot_gdp(BatchSlotToolPeekSnap& snap) noexcept {
        owner_engine().discard_batch_slot_gdp(snap);
    }

    void copy_slot_prefix_from(int src_slot, int dst_slot, int prefix_len) {
        owner_engine().copy_slot_prefix_from(src_slot, dst_slot, prefix_len);
    }

    void set_batch_slot_phase(int slot, uint8_t phase) noexcept {
        engine_set_batch_slot_phase(owner_engine(), slot, phase);
    }

    void set_batch_slot_decensor_think(int slot, bool in_think) noexcept {
        engine_set_batch_slot_decensor_think(owner_engine(), slot, in_think);
    }

    void set_batch_slot_v4_skip(int slot, bool skip) noexcept {
        engine_set_batch_slot_v4_skip(owner_engine(), slot, skip);
    }

    void set_batch_slot_stop_tok(int slot, int32_t stop_tok) noexcept {
        engine_set_batch_slot_stop_tok(owner_engine(), slot, stop_tok);
    }

    void forward_batch_decode(
        const int32_t* slot_ids,
        const int64_t* tokens,
        const int32_t* suffix_lens,
        int shared_prefix_len,
        int B,
        bool all_greedy,
        const NemoChonkSampleParams* row_sp,
        int32_t* out_tokens,
        bool return_logits)
    {
        owner_engine().forward_batch_decode(
            slot_ids, tokens, suffix_lens, shared_prefix_len,
            B, all_greedy, row_sp, out_tokens, return_logits);
    }

    const float* host_verify_logits_row(int batch_idx) const noexcept {
        return owner_engine().host_verify_logits_row(batch_idx);
    }

    bool is_stop_token(int64_t tok) const noexcept {
        return owner_tok().is_stop_token(tok);
    }

    void reset_sequence() {
        owner_engine().reset_sequence();
    }

    void reset_slot(int slot) {
        owner_engine().reset_sequence(slot);
    }

    void clear_session_on_error() noexcept {
        owner_engine().clear_session_on_error();
    }

    PriorityTurnGate::Lease acquire_lease(
        RequestPriority prio,
        const std::function<bool()>& stop_pred,
        std::atomic<bool>* bg_preempted)
    {
        return turn_gate.acquire(prio, stop_pred, 25, /*allow_after_stop=*/false, bg_preempted);
    }

    void invalidate_live_exact() { owner_live_exact_clear(); }

    void record_batch_success() noexcept { circuit_breaker.record_success(); }
    void record_batch_failure() noexcept {
        (void)circuit_breaker.record_failure(NemoChonkHttpServer::scheduler_now_ms());
        telemetry.record_fallback();
    }
    void record_batch_step(int B, double step_us) noexcept { telemetry.record_batch_step(B, step_us); }
    void record_preemption() noexcept { telemetry.record_preemption(); }
    void set_active_slots(int n) noexcept { telemetry.set_active_slots(n); }
    void set_last_batch_mode(bool is_hetero, int peak_b) noexcept {
        telemetry.set_last_batch_mode(is_hetero, peak_b);
    }

    NemoChonkEngine& owner_engine() const noexcept { return *engine_ptr; }
    const TekkenTokenizer& owner_tok() const noexcept { return *tok_ptr; }
    int owner_effective_max_ctx() const noexcept { return max_ctx_fn(); }
    void owner_live_exact_clear() const { clear_live_exact_fn(); }

    NemoChonkEngine* engine_ptr = nullptr;
    const TekkenTokenizer* tok_ptr = nullptr;
    std::function<int()> max_ctx_fn;
    std::function<void()> clear_live_exact_fn;
};

} // namespace

class NemoChonkHttpServer::HeteroBatchRunner {
public:
    using Base = HeteroStreamBatchRunner<ServerHeteroBackend>;
    using Options = Base::Options;
    using Request = Base::Request;

    HeteroBatchRunner(NemoChonkHttpServer& owner, Options opt)
        : backend_{
              owner,
              owner.turn_gate_,
              owner.batch_circuit_breaker_,
              owner.batch_telemetry_,
              owner.cfg_.device_id,
              &owner.engine_,
              &owner.tok_,
              [&owner]() { return owner.effective_max_ctx(); },
              [&owner]() { owner.live_exact_clear(); }},
          runner_(backend_, opt) {}

    ~HeteroBatchRunner() { stop(); }

    HeteroBatchRunner(const HeteroBatchRunner&) = delete;
    HeteroBatchRunner& operator=(const HeteroBatchRunner&) = delete;

    void start() { runner_.start(); }
    void stop() { runner_.stop(); }
    // Wave-143-A: forward the server-owned drafter to the templated runner.
    void set_vcache_drafter(w143a::VCacheGrammarDrafter* d) noexcept { runner_.set_vcache_drafter(d); }
    // WAVE-145-B: server-owned CCD0 RCU repo-trie bridge (non-owning pointer in the runner).
    void set_rcu_repo_trie(w144e::RcuRepoTrieBridge* b) noexcept { runner_.set_rcu_repo_trie(b); }
    bool submit(Request&& req, std::shared_ptr<SlotMailbox>& out_mailbox) {
        return runner_.submit(std::move(req), out_mailbox);
    }
    bool stopping() const noexcept { return runner_.stopping(); }
    int active_slot_count() const noexcept { return runner_.active_slot_count(); }
    void notify_solo_starvation_changed() { runner_.notify_solo_starvation_changed(); }
    // W108-Opus guardrail: forward W108-E P0-2 idle probe (the wrapper previously lacked it -> build break).
    bool is_idle_for_rearm() const { return runner_.is_idle_for_rearm(); }
    bool can_bypass_for_solo(const std::atomic<size_t>& in_flight) const {
        return runner_.can_bypass_for_solo(in_flight);
    }
    std::vector<LiveSessionMonitor::QueuedRequestInfo> queued_snapshot() const {
        return runner_.queued_snapshot();
    }
    batch_cow::BatchCowPrefixStats batch_cow_prefix_stats() const noexcept {
        return runner_.batch_cow_prefix_stats();
    }
    // WAVE-145-B: lock-free /api/stats forwards.
    batch_cow::GuardedFsmStats batch_cow_fsm_stats() const noexcept {
        return runner_.batch_cow_fsm_stats();
    }
    Base::W145bZeroSyncStats w145b_zero_sync_stats() const noexcept {
        return runner_.w145b_zero_sync_stats();
    }
    // WAVE-153-E: lock-free oMLX #7347 adaptation telemetry forward.
    nlohmann::json w153e_stats_json() const {
        return runner_.w153e_stats_json();
    }
    // WAVE-154-B: lock-free SIEVE_GHOST prefix eviction telemetry forward.
    nlohmann::json kv_sieve_ghost_stats_json() const {
        return runner_.kv_sieve_ghost_stats_json();
    }
    void active_lora_cohort_snapshot(bool& out_locked, std::string& out_stack_id) const {
        runner_.active_lora_cohort_snapshot(out_locked, out_stack_id);
    }
    Base::BatchUnlockRuntimeStats batch_unlock_stats() const noexcept {
        return runner_.batch_unlock_stats();
    }

private:
    ServerHeteroBackend backend_;
    Base runner_;
};

std::shared_ptr<NemoChonkHttpServer::HeteroBatchRunner>
NemoChonkHttpServer::ensure_hetero_batch_runner() {
    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
    if (!hetero_runner_) {
        if (stop_requested_.load(std::memory_order_acquire) || !engine_.is_initialized()) {
            return nullptr;
        }
        if (engine_batch_route_reject_reason(engine_, /*require_hetero_slot_prefill=*/true)[0] != '\0') {
            return nullptr;
        }
        HeteroBatchRunner::Options opt;
        opt.b4_allow_shared_lora = b4_allow_shared_lora_enabled_;
        opt.max_slots = std::clamp(engine_.max_batch_slots(), 1,
                                   HeteroBatchScheduler::kMaxSlots);
        opt.slot_cap = engine_hetero_slot_cap(engine_, effective_max_ctx());
        opt.cow_prefill_limit = engine_.batch_max_slot_tokens();
        opt.empty_eos_guard = step0_empty_eos_guard_enabled_;
        opt.prefill_chunk_tokens = 1024;
        opt.mailbox_capacity = 64;
        opt.mailbox_resume_watermark = 16;
        opt.studio_mode = hetero_studio_batch_enabled_;
        opt.b4_studio_turbo = b4_studio_turbo_enabled_;
        opt.prefill_superbatch = perf_audit::parse_bool_env(hf::env::get("NEFON_B4_PREFILL_SUPERBATCH"));
        opt.interleave_adaptive = perf_audit::parse_bool_env(hf::env::get("NEFON_B4_PREFILL_INTERLEAVE_ADAPTIVE"));
        if (perf_audit::parse_bool_env(hf::env::get("NEFON_B4_PREFILL_INTERLEAVE")))
            opt.interleave_tokens = w124::slice_budget(hf::env::get("NEFON_B4_PREFILL_INTERLEAVE_TOKENS"));
        opt.batch_shared_cow_prefix = batch_shared_cow_prefix_enabled_;
        // WAVE-145-B (N96-H41A, default OFF): guarded CoW-under-interleave 4-state FSM. Effective only
        // together with NEFON_BATCH_SHARED_COW_PREFIX=1 inside the resumable (superbatch/interleave)
        // prefill path; the static planner veto above is intentionally kept.
        opt.batch_cow_interleave_fsm = batch_cow_interleave_fsm_enabled_;
        opt.batch_hugepage_and_unlock = batch_hugepage_and_unlock_enabled_;
        opt.kv_sieve_ghost = parse_kv_sieve_ghost_evict_env();
        opt.b4_persistent_batch = b4_persistent_batch_gate_active(
            hetero_studio_batch_enabled_, b4_studio_turbo_enabled_, b4_persistent_batch_enabled_);
        opt.b4_persistent_bmtp = b4_persistent_bmtp_gate_active(
            hetero_studio_batch_enabled_, b4_studio_turbo_enabled_,
            b4_persistent_batch_enabled_, b4_persistent_bmtp_enabled_);
        // W110-C: mixed hot-pool-resident :answer cohorts + sticky hot-VRAM re-arm on drain.
        opt.mixed_resident_lora = b4_mixed_resident_lora_enabled_;
        if (const char* w110_rearm = hf::env::get("NEFON_W49A_REARM_ON_DRAIN");
            w110_rearm && w110_rearm[0] != '\0') {
            opt.rearm_hot_vram_on_drain = perf_audit::parse_bool_env(w110_rearm);
        } else {
            opt.rearm_hot_vram_on_drain = hf::nemochonk::w110c::kDefaultRearmOnDrain;
        }

        opt.solo_starvation_paused = [this]() {
            if (b4_solo_starvation_threshold_ms_ <= 0) return false;
            const bool active =
                turn_gate_.oldest_solo_wait_ms() >= b4_solo_starvation_threshold_ms_;
            if (active) {
                if (!b4_solo_starvation_active_.exchange(true, std::memory_order_acq_rel)) {
                    b4_solo_starvation_yields_.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                b4_solo_starvation_active_.store(false, std::memory_order_release);
            }
            return active;
        };
        if (opt.slot_cap < 2) return nullptr;
        hetero_runner_ = std::make_shared<HeteroBatchRunner>(*this, opt);
        hetero_runner_->start();
        // Wave-143-A (default OFF): arm the CCD0 drafter exactly once, before the first request
        // can be admitted, and hand the runner its non-owning pointer. The server owns it
        // because only the server has the decoded vocabulary the grammar source needs.
        std::call_once(vcache_arm_once_, [this]() {
            vcache_drafter_arm();
            rcu_repo_trie_arm(); // WAVE-145-B (default OFF): independent of the W143-A flag
        });
        hetero_runner_->set_vcache_drafter(vcache_drafter_.get());
        hetero_runner_->set_rcu_repo_trie(rcu_repo_trie_.get());
    }
    return hetero_runner_;
}

void NemoChonkHttpServer::stop_hetero_batch_runner() {
    std::shared_ptr<HeteroBatchRunner> runner;
    {
        std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
        runner = hetero_runner_;
    }
    if (runner) runner->stop();
}

std::vector<LiveSessionMonitor::QueuedRequestInfo>
NemoChonkHttpServer::collect_queued_snapshot() const {
    std::vector<LiveSessionMonitor::QueuedRequestInfo> out = turn_gate_.queued_snapshot();
    std::shared_ptr<HeteroBatchRunner> runner;
    {
        std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
        runner = hetero_runner_;
    }
    if (runner) {
        auto hq = runner->queued_snapshot();
        out.insert(out.end(),
                   std::make_move_iterator(hq.begin()),
                   std::make_move_iterator(hq.end()));
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].queue_position = i + 1;
    }
    return out;
}

bool NemoChonkHttpServer::can_bypass_hetero_for_solo() {
    if (!hetero_solo_bypass_enabled_) return false;
    const auto is_idle = [this] {
        std::shared_ptr<HeteroBatchRunner> runner;
        {
            std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
            runner = hetero_runner_;
            if (!runner) return should_bypass_hetero_for_solo(true, 0, 0, in_flight_generation_requests_.load());
        }
        return runner->can_bypass_for_solo(in_flight_generation_requests_);
    };
    if (!is_idle()) return false;
    auto& coalescer = hetero_solo_bypass_coalescer_;
    return !coalescer.enabled() || (coalescer.remains_solo(in_flight_generation_requests_) && is_idle());
}

void NemoChonkHttpServer::notify_solo_starvation_changed() {
    std::shared_ptr<HeteroBatchRunner> runner;
    {
        std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
        runner = hetero_runner_;
    }
    if (runner) runner->notify_solo_starvation_changed();
}

bool NemoChonkHttpServer::try_run_hetero_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const NemoChonkGenParams& params,
    const nlohmann::json& tools,
    const std::string& forced_tool_name,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    bool is_anthropic,
    bool is_stream,
    const std::function<bool()>& cancel_check,
    const std::function<bool(size_t)>& on_prefill_done,
    uint64_t live_turn_seq,
    const std::shared_ptr<const RuntimeConfig>&,
    const std::string& client_name,
    const std::function<void(const TokenLogprobEntry&)>& on_logprob,
    NemoChonkGenResult& out,
    std::string* out_reject_reason)
{
    auto reject = [&](const char* reason) -> bool {
        if (out_reject_reason && reason && reason[0]) *out_reject_reason = reason;
        return false;
    };
    if (!hetero_runner_enabled_) return reject("batch_disabled_or_b1");
    if (stop_requested_.load(std::memory_order_relaxed)) return reject("server_stopping");
    const char* route_rej = engine_batch_route_reject_reason(engine_, /*require_hetero_slot_prefill=*/true);
    const bool route_spilled_rearmable =
        (std::strcmp(route_rej, "pageable_8m_no_nonslab_batch") == 0) &&
        engine_.can_rearm_hot_vram_for_batch(prompt_ids.size() + 1u);
    if (route_rej[0] != '\0' && !route_spilled_rearmable) return reject(route_rej);
    if (!batch_circuit_breaker_.allow(scheduler_now_ms())) return reject("batch_cooldown");

    const bool allow_persistent_b4 = b4_persistent_batch_gate_active(
        hetero_studio_batch_enabled_, b4_studio_turbo_enabled_, b4_persistent_batch_enabled_);
    const bool has_tools = (tools.is_array() && !tools.empty());
    const bool forced_tool = !forced_tool_name.empty();
    const bool clm_res_active = (clm_ && cfg_.clm_residual_enabled);
    const bool shared_lora_cohort_on =
        batch_hugepage_and_unlock_enabled_ || b4_allow_shared_lora_enabled_;
    std::string req_lora_stack_id;
    if (hetero_studio_batch_enabled_) {
        const auto cur_lora = engine_.active_runtime_lora_snapshot();
        // Wave-112 Track A (P0 #2): params.lora_adapter has already been resolved against
        // pinned_adapter & auto_route. Empty params.lora_adapter explicitly requests Base "",
        // NOT whatever stale solo adapter (e.g., slot3b) remained on GPU from the previous turn!
        const std::string eff_adapter = params.lora_adapter;
        if (engine_.per_row_lora_enabled() &&
            (params.lora_phase_override >= 0 ||
             !engine_.row_lora_compatible(engine_.runtime_lora_index_of(eff_adapter)))) {
            return reject("runtime_lora");
        }
        const int eff_phase = (params.lora_phase_override >= 0)
            ? params.lora_phase_override
            : static_cast<int>(eff_adapter.empty()
                                   ? LoRAPhaseGate::All
                                   : (eff_adapter == cur_lora.name
                                          ? cur_lora.phase
                                          : engine_.runtime_lora_phase_gate(eff_adapter)));
        req_lora_stack_id = batch_unlock::make_canonical_lora_stack_id(eff_adapter, eff_phase);
        bool cohort_locked = false;
        std::string cohort_stack_id;
        // Wave-110 C: NEFON_B4_MIXED_RESIDENT_LORA=1 admits a divergent cassette when both it
        // and the currently active one are hot-pool resident (0 us pointer swap); the runner
        // then selects the adapter per decode step from the rows that actually apply LoRA.
        const bool mixed_resident_lora =
            b4_mixed_resident_lora_enabled_ && params.lora_phase_override < 0 &&
            ((engine_.per_row_lora_enabled() && params.lora_adapter.empty()) ||
             engine_.runtime_lora_index_of(params.lora_adapter) > 0) &&
            engine_.runtime_lora_hot_resident(params.lora_adapter) &&
            engine_.runtime_lora_hot_resident(cur_lora.name);
        if (shared_lora_cohort_on) {
            std::shared_ptr<HeteroBatchRunner> cur_r;
            {
                std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                cur_r = hetero_runner_;
            }
            if (cur_r) {
                cur_r->active_lora_cohort_snapshot(cohort_locked, cohort_stack_id);
            }
            // Wave-111 / Wave-112 Track A: allow any idle LoRA transition ("" -> slot3a,
            // slot3b -> "", slot3b -> slot3a) via 0 us hot-pool pointer swap / unload under
            // engine lease while remaining strictly fail-closed ("divergent_lora_stack")
            // whenever a live cohort is locked to a different stack_id!
            hf::nemochonk::w111::IdleLoraCohortAdmissionInput adm_in{};
            adm_in.req_adapter = params.lora_adapter;
            adm_in.cur_gpu_adapter = cur_lora.name;
            adm_in.req_phase_override = params.lora_phase_override;
            adm_in.cur_gpu_phase = static_cast<int>(cur_lora.phase);
            adm_in.req_stack_id = req_lora_stack_id;
            adm_in.cohort_locked = cohort_locked;
            adm_in.cohort_stack_id = cohort_stack_id;
            adm_in.req_hot_resident = !params.lora_adapter.empty() &&
                                      engine_.runtime_lora_hot_resident(params.lora_adapter);
            adm_in.shared_lora_cohort_on = shared_lora_cohort_on;
            adm_in.mixed_resident_lora = mixed_resident_lora;
            const auto adm = hf::nemochonk::w111::resolve_idle_lora_cohort_admission(adm_in);
            if (!adm.allow) {
                return reject(adm.reject_reason);
            }
        }
        const bool lora_blocks = engine_.has_slot0() || engine_.has_slot1() ||
                                 !eff_adapter.empty() ||
                                 (!shared_lora_cohort_on && !cur_lora.name.empty());
        const char* studio_rej = hetero_studio_reject_reason(
            params, prompt_ids.size(), forced_tool,
            lora_blocks, engine_.has_decensor_loaded(), clm_res_active,
            engine_batch_decensor_per_row_supported(engine_),
            /*allow_advisory_cache_breakpoints=*/b4_studio_turbo_enabled_,
            /*batch_unlock_enabled=*/batch_hugepage_and_unlock_enabled_,
            req_lora_stack_id,
            cohort_locked && !mixed_resident_lora,
            cohort_stack_id,
            /*b4_persistent_batch=*/allow_persistent_b4,
            /*allow_shared_lora=*/b4_allow_shared_lora_enabled_);
        if (studio_rej[0] != '\0') return reject(studio_rej);
    } else {
        if (!engine_.batch_slab_mode() || engine_.max_batch_slots() < 2 ||
            engine_.slot_slab_cap() < 2) return reject("batch_disabled_or_b1");
        if (prompt_ids.size() < 2) return reject("prompt_too_short");
        if (params.has_media || (params.mm_overrides && !params.mm_overrides->empty())) return reject("media");
        if (forced_tool || !params.forced_after_think.empty()) return reject("forced_tool");
        if (!params.lora_adapter.empty() || engine_.has_effective_runtime_lora_snapshot() ||
            engine_.has_decensor_loaded()) return reject("runtime_lora");
        if (params.response_format.active()) return reject("grammar");
        if (params.persistent_mode || params.persistent_verify_passes > 0) return reject("persistent");
        if (params.deepconf || params.deepconf_prune) return reject("deepconf");
        if (!params.cache_breakpoints.empty()) return reject("cache_breakpoints");
        if (params.nowait_bias > 0.0f || params.think_close_ramp > 0.0f ||
            params.mtp_think_exit_prob > 0.0f || params.entropy_think_exit > 0.0f) {
            return reject("think_exit_or_nowait");
        }
        if (clm_res_active) return reject("clm_residual");
        if (params.max_tokens <= 0) return reject("invalid_max_tokens");
    }

    // W108-E (P0-2): Request passed all batch eligibility gates; if W49A was left spilled
    // from an earlier >slot_hot_vram_cap solo turn, safely re-arm Hot-VRAM ONLY when idle
    // (0ms non-blocking turn_gate lease + empty HeteroBatchRunner under hetero_runner_mtx_).
    if (route_spilled_rearmable) {
        std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
        const char* recheck = engine_batch_route_reject_reason(engine_, /*require_hetero_slot_prefill=*/true);
        if (recheck[0] != '\0') {
            if (std::strcmp(recheck, "pageable_8m_no_nonslab_batch") != 0) return reject(recheck);
            // W108-Opus guardrail: never run cancel_check() (SSE keepalive socket write) while holding
            // hetero_runner_mtx_; a 0 ms probe needs no cancellation poll (the generation path polls it).
            auto rearm_lease = turn_gate_.acquire_for(
                params.priority, /*cancel_check=*/nullptr, /*timeout_ms=*/0);
            if (!rearm_lease || (hetero_runner_ && !hetero_runner_->is_idle_for_rearm())) {
                return reject("pageable_8m_no_nonslab_batch");
            }
            if (!engine_.try_rearm_hot_vram_for_batch(prompt_ids.size() + 1u)) {
                return reject("pageable_8m_no_nonslab_batch");
            }
        }
    }

    const int V = engine_.config().vocab_size;
    if (V <= 0) return reject("invalid_vocab");
    const int slot_cap = engine_hetero_slot_cap(engine_, effective_max_ctx());
    const int ctx_cap = effective_max_ctx();
    const int usable_cap = std::min(slot_cap, ctx_cap);
    const int prompt_len = static_cast<int>(prompt_ids.size());
    if (usable_cap <= prompt_len + 1) return reject("slot_context_full");
    const int max_new = std::min(params.max_tokens, usable_cap - prompt_len);
    if (max_new <= 0) return reject("slot_context_full");
    if (!hetero_studio_batch_enabled_ &&
        think_limit(params.think_budget, params.client_think_budget, max_new) > 0) {
        return reject("think_budget");
    }

    batch_telemetry_.record_eligible();

    const bool greedy = (params.temperature <= 1e-6f || params.top_k == 1);
    const int32_t banned_tok =
        (!has_tools && tok_.tool_calls_id() >= 0 && tok_.tool_calls_id() < V)
            ? static_cast<int32_t>(tok_.tool_calls_id())
            : -1;
    const RequestEffortPlan hetero_plan = resolve_request_effort_plan(
        params.reasoning_effort, params.effective_reasoning_effort);
    const int32_t banned_tok2 = resolve_think_open_ban(hetero_plan.effective_effort, tok_.think_open_id(), V);
    std::vector<int32_t> bias_ids;
    std::vector<float> bias_vals;
    build_base_logit_bias(params.logit_bias, V, banned_tok, banned_tok2, bias_ids, bias_vals);

    ThinkBudget tb = ThinkBudget::make(
        params.start_in_think, params.think_budget, params.client_think_budget, max_new, tok_, has_tools);
    tb.ensure_early_close_tokens(tok_);

    std::shared_ptr<HeteroBatchRunner> runner = ensure_hetero_batch_runner();
    if (!runner || runner->stopping()) return reject("runner_unavailable");

    HeteroBatchRunner::Request req;
    req.rid = rid;
    req.prompt = prompt_ids;
    req.params = params;
    req.rng_state = rng_state;
    req.max_new = max_new;
    req.greedy = greedy;
    req.has_tools = has_tools;
    req.start_in_think = params.start_in_think;
    req.session_key = make_scheduler_session_key(
        client_name, is_anthropic, prompt_ids, params.session_id);
    req.live_monitor = (live_turn_seq > 0) ? &live_monitor_ : nullptr;
    req.live_turn_seq = live_turn_seq;
    req.session_id = LiveSessionMonitor::sanitize_session_id(params.session_id);
    req.client_name = client_name.empty() ? (is_anthropic ? "anthropic-api" : "openai-api") : client_name;
    req.effort = hetero_plan.effective_effort.empty() ? params.reasoning_effort : hetero_plan.effective_effort;
    req.effort_plan = hetero_plan;
    req.banned_tok = banned_tok;
    req.banned_tok2 = banned_tok2;
    req.eos_id = static_cast<int32_t>(tok_.eos_token_id());
    if (shared_lora_cohort_on) {
        req.lora_stack_id = req_lora_stack_id;
    }
    // Wave-110 C / Wave-112 A (P0 #2): effective cassette for per-step/idle selection ("" = Base).
    req.lora_adapter = params.lora_adapter;
    if (batch_hugepage_and_unlock_enabled_) {
        if (params.response_format.active() && constrained_grammar_enabled()) {
            auto rag = std::make_shared<ReasoningAwareGrammar>();
            rag->configure(
                params.response_format,
                ensure_grammar_vocab(),
                params.start_in_think,
                tok_.think_open_id(),
                tok_.think_close_id());
            if (rag->has_grammar()) {
                req.grammar_hooks.should_mask  = [rag]() noexcept { return rag->should_mask(); };
                req.grammar_hooks.current_mask = [rag]() { return rag->current_mask(); };
                req.grammar_hooks.observe      = [rag](int64_t tid) { rag->observe(tid); };
            }
        }
    }
    req.bias_ids = std::move(bias_ids);
    req.bias_vals = std::move(bias_vals);
    req.think_enabled = tb.enabled;
    req.think_limit = (tb.mode == ThinkBudgetMode::Unlimited) ? -1 : tb.limit;
    req.think_open_id = tok_.think_open_id();
    req.think_close_id = tok_.think_close_id();
    req.tool_calls_id = tok_.tool_calls_id();
    req.think_close_toks = tb.forced.empty() ? tb.early_close_forced : tb.forced;
    req.early_close_toks = !tb.early_close_forced.empty() ? tb.early_close_forced : tb.forced;
    req.nowait_bias = std::max(0.0f, params.nowait_bias);
    req.think_close_ramp = std::max(0.0f, params.think_close_ramp);
    if (req.nowait_bias > 0.0f) {
        req.hesitation_ids = ensure_nowait_tokens();
    }
    req.mtp_think_exit_prob = params.mtp_think_exit_prob;
    req.entropy_think_exit = params.entropy_think_exit;
    req.think_exit_min_tokens = params.think_exit_min_tokens;
    req.think_exit_steps = params.entropy_think_exit_steps;
    req.think_quoted_close_guard_enabled = think_quoted_close_guard_enabled();
    if (req.think_quoted_close_guard_enabled) {
        req.decode_tok_fn = [this](int64_t tid) {
            return tok_.decode_one(tid, /*skip_special_tokens=*/false);
        };
    }
    const bool req_persistent_continuous = params.persistent_mode && params.persistent_verify_passes < 0;
    const bool req_persistent_fixed = params.persistent_verify_passes > 0;
    const bool req_persistent_enabled =
        allow_persistent_b4 && params.start_in_think && tok_.think_close_id() >= 0 &&
        (params.persistent_mode || req_persistent_fixed);
    if (req_persistent_enabled) {
        const bool persist_tools_active =
            has_tools && !params.persistent_tools_budget_exhausted && !params.persistent_tool_choice_none;
        const std::string cue_str = select_persistent_verify_cue(
            persist_tools_active, req_persistent_continuous, params.persistent_verify_cue);
        req.persistent_enabled = true;
        req.persistent_continuous = req_persistent_continuous;
        req.persistent_tools_active = persist_tools_active;
        req.persistent_tools_budget_notice =
            params.persistent_tools_budget_exhausted || params.persistent_tool_choice_none;
        req.persistent_tool_peek_enabled =
            resolve_persistent_tool_peek_from_env() &&
            !params.response_format.active();
        req.persistent_verify_passes = req_persistent_fixed
            ? std::clamp(params.persistent_verify_passes, 0, 32)
            : 0;
        req.persistent_max_checks = std::clamp(params.persistent_max_checks, 0, 32);
        req.persistent_max_continuous_nudges = resolve_persistent_max_nudges_from_env();
        req.persistent_max_tool_nudges = std::clamp(
            params.persistent_tool_nudges, 0, PersistentVerifyController::kMaxToolNudgesCap);
        req.persistent_min_headroom = std::max(64, params.persistent_min_headroom);
        req.persistent_timeout_s = std::clamp(params.persistent_timeout_s, 0.0, 86400.0);
        req.persistent_clock_interval_s = params.persistent_clock_interval_s;
        req.persistent_cue_text = cue_str;
        req.persistent_cue_ids = tok_.encode(cue_str, /*add_bos=*/false, /*add_eos=*/false);
        req.persistent_start_time = std::chrono::steady_clock::now();
        req.persistent_has_start_time = true;
        // Enforce persistent safety invariants matching configure_persistent_params().
        req.think_limit = -1;
        req.nowait_bias = 0.0f;
        req.think_close_ramp = 0.0f;
        req.mtp_think_exit_prob = 0.0f;
        req.entropy_think_exit = 0.0f;
    }
    // Wave-154-B: populate tokenizer callbacks for BOTH persistent requests AND non-persistent
    // requests whenever NEFON_B4_TOOL_TEXT_UNESCAPE_COPY=1 (zero cost when both are OFF).
    if (w154b::should_populate_tokenizer_callbacks(
            req.persistent_enabled, parse_b4_tool_text_unescape_copy_env())) {
        req.decode_one_fn = [this](int64_t tid) {
            return tok_.decode_one(tid, /*skip_special_tokens=*/false);
        };
        req.encode_fn = [this](const std::string& txt) {
            return tok_.encode(txt, /*add_bos=*/false, /*add_eos=*/false);
        };
    }

    std::shared_ptr<SlotMailbox> mailbox;
    if (!runner->submit(std::move(req), mailbox) || !mailbox) {
        return reject("runner_queue_full");
    }

    NemoChonkGenResult res;
    res.finish_reason.clear();
    res.batch_shared_prefix_len = 0;
    res.prefix_hit = 0;
    res.actual_reused_tokens = 0;

    const bool content_loop_guard_enabled =
        !params.response_format.active() && resolve_content_loop_guard_from_env();
    const bool content_loop_ws_norm_enabled =
        content_loop_guard_enabled && resolve_content_loop_ws_norm_from_env();
    const bool content_loop_mutated_suffix_enabled =
        content_loop_guard_enabled && resolve_content_loop_mutated_suffix_from_env();
    PersistentContentLoopGuard content_loop_guard;
    PersistentContentLoopGuard think_loop_guard;
    think_loop_guard.allow_tool_call_latch = false;
    think_loop_guard.inline_ordinal_enabled = true;
    think_loop_guard.fast_short_loop_enabled = true;
    think_loop_guard.ws_norm_enabled = false;
    if (content_loop_guard_enabled) {
        content_loop_guard.allow_tool_call_latch = has_tools;
        content_loop_guard.ws_norm_enabled = content_loop_ws_norm_enabled;
        content_loop_guard.mutated_suffix_enabled = content_loop_mutated_suffix_enabled;
        if (!params.prefill_forced_prefix.empty() || !params.forced_after_think.empty()) {
            content_loop_guard.note_tool_call_started();
        }
        if (!prompt_ids.empty()) {
            content_loop_guard.seed_prompt_echo_from_mistral_prompt(
                prompt_ids, tok_, params.last_user_text);
        }
    }
    ToolCallFloodGuard tc_flood_guard;
    if (has_tools) {
        tc_flood_guard.allowed_tools = &tools;
        tc_flood_guard.configure(
            resolve_max_tool_calls_per_turn_from_env(),
            resolve_max_identical_tool_calls_from_env(),
            params.allow_parallel_tools);
        if (!params.prefill_forced_prefix.empty()) {
            tc_flood_guard.seed_prefix(params.prefill_forced_prefix);
        }
    }

    std::string raw_text;
    std::string content_tail;
    std::string think_tail;
    std::string think_loop_reason;
    bool think_loop_force_close = false;
    bool think_loop_recovered = false;
    bool prompt_echo_warned = false;
    bool prefill_notified = false;
    bool stop_requested_by_consumer = false;
    bool aborted_by_consumer = false;
    bool consumer_forced_reason = false;
    const int64_t think_open = tok_.think_open_id();
    const int64_t think_close = tok_.think_close_id();
    hf::nemochonk::w118::ThinkHardClose w118_hc;  // Wave-118 Track C (B1/B2/B3 + ordinal runaway)
    w118_hc.configure(
        content_loop_guard_enabled &&
            hf::nemochonk::w118::parse_hardclose_switch(hf::env::get("NEFON_THINK_LOOP_HARDCLOSE")),
        hf::nemochonk::w118::resolve_think_safety_cap(
            params.persistent_mode, tb.limit,
            hf::env::get("NEFON_THINK_SAFETY_MAX_TOKENS"),
            hf::env::get("NEFON_THINK_SAFETY_MAX_TOKENS_PERSISTENT")));
    ThinkQuotedCloseGuard think_quoted_close_guard(think_quoted_close_guard_enabled());
    LiveSessionMonitor::StreamBatch live_batch(live_turn_seq > 0 ? &live_monitor_ : nullptr, live_turn_seq);

    auto mark_prefill_notified = [&]() {
        if (prefill_notified) return true;
        prefill_notified = true;
        if (on_prefill_done && !on_prefill_done(mailbox->cached_tokens.load())) {
            aborted_by_consumer = true;
            mailbox->request_abort();
            return false;
        }
        return true;
    };

    // If an exception escapes the consumer loop (callback throw, bad_alloc), the
    // slot must still be released instead of generating without a reader.
    struct AbortMailboxOnExit {
        std::shared_ptr<SlotMailbox> mb;
        bool armed = true;
        ~AbortMailboxOnExit() {
            if (armed && mb) {
                try {
                    mb->request_abort();
                } catch (...) {
                }
            }
        }
    } abort_on_exit{mailbox};

    // Console abort (active_ctl CAS) is single-turn by design and is not armed
    // for hetero streams; clients stop a hetero slot by disconnecting.
    HeteroTokenEvent ev;
    for (;;) {
        if (stop_requested_.load(std::memory_order_relaxed)) {
            mailbox->request_abort();
            aborted_by_consumer = true;
            break;
        }
        if (cancel_check && cancel_check()) {
            mailbox->request_abort();
            aborted_by_consumer = true;
            break;
        }
        const SlotMailbox::WaitStatus st =
            mailbox->wait_pop_for(ev, std::chrono::milliseconds(20));
        if (st == SlotMailbox::WaitStatus::Timeout) {
            continue;
        }
        if (st == SlotMailbox::WaitStatus::Aborted) {
            aborted_by_consumer = true;
            break;
        }
        if (st == SlotMailbox::WaitStatus::Finished) {
            break;
        }
        if (!mark_prefill_notified()) break;

        const int64_t tok_id = ev.token_id;
        if (tok_.is_stop_token(tok_id) ||
            should_stop_on_args_token(has_tools, tb.in_think, tok_id, tok_.args_id())) {
            res.finish_reason = "stop";
            consumer_forced_reason = true;
            stop_requested_by_consumer = true;
            mailbox->request_stop();
            break;
        }
        res.gen_ids.push_back(tok_id);
        if (ev.logprob) {
            TokenLogprobEntry lp = *ev.logprob;
            lp.token = tok_.decode_one(lp.token_id, /*skip_special_tokens=*/false);
            lp.bytes = token_utf8_bytes(lp.token);
            for (auto& item : lp.top_logprobs) {
                item.token = tok_.decode_one(item.token_id, /*skip_special_tokens=*/false);
                item.bytes = token_utf8_bytes(item.token);
            }
            if (params.return_logprobs) {
                res.logprobs.push_back(lp);
                if (on_logprob) on_logprob(lp);
            }
        }

        const bool was_in_think_before_obs = tb.in_think;
        const std::string piece = tok_.decode_one(tok_id, /*skip_special_tokens=*/false);
        const bool is_think_open_tok = (think_open >= 0 && tok_id == think_open);
        const bool is_think_close_tok = (think_close >= 0 && tok_id == think_close);
        const bool suppressed_quoted_close =
            was_in_think_before_obs && is_think_close_tok &&
            think_quoted_close_guard.should_suppress_close();
        const bool suppressed_stray_close =
            !was_in_think_before_obs && is_think_close_tok &&
            think_quoted_close_guard.should_suppress_stray_close();
        if (suppressed_quoted_close) {
            think_quoted_close_guard.record_suppressed_close(piece);
            if (tb.enabled) ++tb.used;
        } else if (suppressed_stray_close) {
            // Suppress stray special [/THINK] token outside [THINK].
        } else {
            tb.observe(tok_id);
        }
        if (!was_in_think_before_obs && tb.in_think) {
            think_quoted_close_guard.reset_context();
        } else if (tb.in_think && !suppressed_quoted_close) {
            think_quoted_close_guard.observe_text(is_think_open_tok ? std::string_view("[THINK]") : std::string_view(piece));
        }
        if (!was_in_think_before_obs && tb.in_think) {
            w118_hc.begin_think_segment();
        }
        if (content_loop_guard_enabled && !was_in_think_before_obs && tb.in_think) {
            think_loop_guard.reset();
            think_loop_guard.allow_tool_call_latch = false;
            think_loop_guard.inline_ordinal_enabled = true;
            think_loop_guard.fast_short_loop_enabled = true;
            think_tail.clear();
            think_loop_force_close = false;
            think_loop_recovered = false;
            think_loop_reason.clear();
        }

        if (!suppressed_stray_close) raw_text += piece;
        const bool is_content_token =
            !tb.in_think && !is_think_open_tok && !is_think_close_tok;
        bool force_stop = false;
        if (tb.in_think) {
            if (content_loop_guard_enabled && !think_loop_recovered &&
                tok_id != think_open && tok_id != think_close) {
                think_tail += piece;
                if (think_tail.size() > 2048) think_tail.erase(0, think_tail.size() - 2048);
                think_loop_guard.observe(tok_id, piece);
                if (think_loop_guard.due_for_check()) {
                    think_loop_guard.mark_checked();
                    if (think_loop_guard.check(think_tail)) {
                        const char* suf = content_loop_trigger_suffix(think_loop_guard.last_trigger);
                        think_loop_reason = std::string("think_loop:") + (suf && suf[0] ? suf : "exact");
                        think_loop_force_close = true;
                        think_loop_recovered = true;
                        res.recovered_loop = true;
                        force_stop = true;
                    }
                }
            }
            if (!think_loop_force_close && !think_loop_recovered &&
                tok_id != think_open && tok_id != think_close) {
                const auto w118_trig = w118_hc.observe_think(tok_id, piece);
                if (w118_trig != hf::nemochonk::w118::HardCloseTrigger::None) {
                    think_loop_reason = hf::nemochonk::w118::hard_close_reason(w118_trig);
                    think_loop_force_close = true;
                    think_loop_recovered = true;
                    res.recovered_loop = true;
                    force_stop = true;
                }
            }
        } else if (is_content_token) {
            content_tail += piece;
            if (content_tail.size() > 2048) content_tail.erase(0, content_tail.size() - 2048);
            if (content_loop_guard_enabled) {
                content_loop_guard.observe(tok_id, piece);
                if (!prompt_echo_warned && content_loop_guard.prompt_echo_warn()) {
                    prompt_echo_warned = true;
                    res.prompt_echo_warn = true;
                }
            }
        }
        telemetry_.add_output_tokens(1, tb.in_think ? 1 : 0);
        if (live_turn_seq > 0) {
            if (tb.in_think && (suppressed_quoted_close || (!is_think_open_tok && !is_think_close_tok))) {
                live_batch.push(piece, {}, 1, 0);
            } else if (is_content_token) {
                live_batch.push({}, piece, 0, 1);
            }
        }

        if (on_token && !on_token(tok_id)) {
            res.aborted = true;
            res.finish_reason = "stop";
            consumer_forced_reason = true;
            aborted_by_consumer = true;
            mailbox->request_abort();
            break;
        }
        if (!params.stop_sequences.empty()) {
            size_t cut_pos = std::string::npos;
            std::string matched;
            if (has_stop_match(raw_text, params.stop_sequences, cut_pos, matched)) {
                res.finish_reason = "stop";
                res.matched_stop_sequence = matched;
                consumer_forced_reason = true;
                stop_requested_by_consumer = true;
                mailbox->request_stop();
                break;
            }
        }
        if (has_tools && is_content_token && !piece.empty()) {
            const auto flood_sr = tc_flood_guard.observe(piece);
            if (flood_sr != ToolCallFloodGuard::StopReason::None) {
                res.finish_reason = "stop";
                consumer_forced_reason = true;
                if (flood_sr != ToolCallFloodGuard::StopReason::NonParallel) {
                    res.tool_flood_stopped = true;
                    res.loop_stop_reason = ToolCallFloodGuard::reason_name(flood_sr);
                }
                stop_requested_by_consumer = true;
                mailbox->request_stop();
                break;
            }
        }
        if (content_loop_guard_enabled && is_content_token) {
            bool loop_hit = false;
            if (content_loop_guard.ws_norm_hard_stop()) {
                content_loop_guard.last_trigger = ContentLoopTrigger::WsNormalized;
                loop_hit = true;
            } else if (content_loop_guard.mutated_suffix_hard_stop()) {
                content_loop_guard.last_trigger = ContentLoopTrigger::MutatedSuffix;
                loop_hit = true;
            } else if (content_loop_guard.prompt_echo_hard_stop() && !content_loop_guard.tool_call_active) {
                content_loop_guard.last_trigger = ContentLoopTrigger::PromptEcho;
                loop_hit = true;
            } else if (content_loop_guard.due_for_check()) {
                content_loop_guard.mark_checked();
                loop_hit = content_loop_guard.check(content_tail);
            }
            if (loop_hit) {
                const bool is_mutated_suffix =
                    (content_loop_guard.last_trigger == ContentLoopTrigger::MutatedSuffix);
                const bool is_ws_norm =
                    (content_loop_guard.last_trigger == ContentLoopTrigger::WsNormalized) || is_mutated_suffix;
                const std::string trig = content_loop_trigger_reason(content_loop_guard.last_trigger);
                res.loop_stop_reason = trig.empty() ? std::string("content_loop:exact") : trig;
                res.finish_reason = is_ws_norm ? "stop" : "length";
                if (is_mutated_suffix) {
                    std::fprintf(stderr,
                                 "[nemochonk][loop-guard] hard-aborted mutated-suffix loop "
                                 "(rid=%llu, kind=%s, period=%d, repeats=%d, div_permille=%d, in_tool_call=%d)\n",
                                 static_cast<unsigned long long>(rid),
                                 content_loop_guard.mutated_suffix_kind() == 1 ? "motif_streak" : "ngram4_diversity",
                                 content_loop_guard.mutated_suffix_period(),
                                 content_loop_guard.mutated_suffix_repeats(),
                                 content_loop_guard.mutated_suffix_diversity_permille(),
                                 content_loop_guard.tool_call_active ? 1 : 0);
                    std::fflush(stderr);
                } else if (is_ws_norm) {
                    std::fprintf(stderr,
                                 "[nemochonk][loop-guard] hard-aborted normalized answer loop "
                                 "(rid=%llu, period=%d, norm_bytes=%d, in_tool_call=%d)\n",
                                 static_cast<unsigned long long>(rid),
                                 content_loop_guard.ws_norm_period(),
                                 content_loop_guard.ws_norm_count(),
                                 content_loop_guard.tool_call_active ? 1 : 0);
                    std::fflush(stderr);
                }
                if (live_turn_seq > 0) {
                    live_monitor_.record_loop_guard(
                        live_turn_seq, res.loop_stop_reason,
                        is_mutated_suffix ? "hard-aborted mutated-suffix loop"
                                          : (is_ws_norm ? "hard-aborted normalized answer loop" : ""),
                        /*alert=*/true);
                }
                consumer_forced_reason = true;
                stop_requested_by_consumer = true;
                mailbox->request_stop();
                break;
            }
        }
        if (think_loop_force_close && force_stop) {
            if (hetero_studio_batch_enabled_) {
                mailbox->request_force_close_think();
                think_loop_force_close = false;
                continue;
            }
            res.loop_stop_reason = think_loop_reason;
            res.finish_reason = "length";
            consumer_forced_reason = true;
            stop_requested_by_consumer = true;
            mailbox->request_stop();
            break;
        }
    }

    abort_on_exit.armed = false;

    // Prefer the runner's terminal stats once available; never wait on a long
    // atomic prefill during client abort (runner frees the slot when it returns).
    HeteroFinishInfo fin = mailbox->finish_info();
    const bool wait_for_stats = stop_requested_by_consumer && !aborted_by_consumer;
    for (int i = 0; wait_for_stats && i < 50 && !mailbox->finished(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    fin = mailbox->finish_info();
    if (fin.retry_solo && !aborted_by_consumer) {
        return reject(fin.retry_solo_reason.empty() ? "divergent_lora_stack"
                                                    : fin.retry_solo_reason.c_str());
    }
    if (!consumer_forced_reason && !fin.finish_reason.empty()) {
        res.finish_reason = fin.finish_reason;
    }
    if (res.finish_reason.empty()) {
        res.finish_reason = fin.finish_reason.empty() ? "stop" : fin.finish_reason;
    }
    if (res.matched_stop_sequence.empty()) res.matched_stop_sequence = fin.matched_stop_sequence;
    res.aborted = res.aborted || fin.aborted || aborted_by_consumer;
    res.preempted = res.preempted || fin.preempted;
    res.queue_ms = fin.queue_ms;
    res.coalesce_wait_ms = fin.coalesce_wait_ms;
    res.coalesce_window_wait_ms = fin.coalesce_window_wait_ms;
    res.prefill_ms = fin.prefill_ms;
    res.decode_ms = fin.decode_ms;
    res.batch_size = fin.batch_size > 0 ? fin.batch_size : 1;
    res.batch_size_avg = fin.batch_size_avg > 0.0 ? fin.batch_size_avg : static_cast<double>(res.batch_size);
    res.batch_agg_tok_s = fin.batch_agg_tok_s;
    res.batch_mode = !fin.batch_mode.empty() ? fin.batch_mode : format_batch_mode(true, res.batch_size);
    res.batch_steps = fin.batch_steps;
    res.spec_steps = fin.spec_steps;
    res.spec_verified = fin.spec_verified;
    res.spec_accepted = fin.spec_accepted;
    if (res.spec_steps > 0) {
        res.mean_draft_k =
            static_cast<double>(res.spec_verified) / static_cast<double>(res.spec_steps);
        res.draft_accept_rate = (res.spec_verified > 0)
            ? static_cast<float>(static_cast<double>(res.spec_accepted) /
                                 static_cast<double>(res.spec_verified))
            : 0.0f;
    }
    res.batch_shared_prefix_len = fin.batch_shared_prefix_len;
    res.persistent_verify_passes_used = fin.persistent_verify_passes_used;
    res.persistent_cues_requested = fin.persistent_cues_requested;
    res.persistent_cues_started = fin.persistent_cues_started;
    res.persistent_cues_completed = fin.persistent_cues_completed;
    res.persistent_cues_interrupted = fin.persistent_cues_interrupted;
    res.persistent_tool_peek_bypasses = fin.persistent_tool_peek_bypasses;
    if (!fin.persistent_stop_reason.empty()) {
        res.persistent_stop_reason = fin.persistent_stop_reason;
    }
    res.non_batch_reason = (res.batch_size <= 1) ? "solo_hetero" : "";
    res.prefix_hit = fin.prefix_hit;
    if (res.prefix_hit) total_prefix_hit_tokens_.fetch_add(res.prefix_hit);
    res.reasoning_tokens = tb.used;
    res.think_tokens = tb.used;
    res.think_forced = res.think_forced || fin.think_forced;
    if (res.batch_size > 1) {
        batch_telemetry_.record_batched(res.batch_size_avg, res.coalesce_wait_ms, res.coalesce_window_wait_ms);
    } else {
        batch_telemetry_.record_solo("solo_hetero", res.coalesce_wait_ms, res.coalesce_window_wait_ms);
    }
    if (fin.has_final_rng) rng_state = fin.final_rng;
    // Engine/prefill failures propagate exactly like the solo path. A
    // consumer-initiated abort (disconnect, callback failure, server stop) is
    // not an error: the runner only records bookkeeping text for it.
    if (!aborted_by_consumer && !fin.error.empty()) throw std::runtime_error(fin.error);
    if (!prefill_notified && on_prefill_done && !aborted_by_consumer) {
        prefill_notified = true;
        if (!on_prefill_done(res.prefix_hit)) res.aborted = true;
    }

    total_prompt_tokens_.fetch_add(prompt_ids.size());
    total_output_tokens_.fetch_add(res.gen_ids.size());
    total_reasoning_tokens_.fetch_add(static_cast<uint64_t>(tb.used));
    total_prefill_us_.fetch_add(static_cast<uint64_t>(std::max(0.0, res.prefill_ms) * 1000.0));
    total_decode_us_.fetch_add(static_cast<uint64_t>(std::max(0.0, res.decode_ms) * 1000.0));
    if (res.gen_ids.size() > 1) total_decode_tokens_.fetch_add(res.gen_ids.size() - 1);
    if (res.aborted) cancelled_.fetch_add(1);
    else completed_.fetch_add(1);
    if (res.gen_ids.empty()) zero_output_.fetch_add(1);

    if (!res.aborted) {
        w148b_observe_completion(
            res.prefill_ms, res.decode_ms, res.batch_agg_tok_s,
            res.gen_ids.size(), prompt_ids.size(), res.prefix_hit);
        const std::string l_client =
            client_name.empty() ? (is_anthropic ? "anthropic-api" : "openai-api") : client_name;
        live_monitor_.record_ledger_turn(
            l_client, 0,
            static_cast<uint64_t>(prompt_ids.size()),
            static_cast<uint64_t>(res.gen_ids.size()),
            res.decode_ms / 1000.0, 0.0, 0, 0);
    }
    LiveTelemetry::RequestRecord rec;
    rec.id = rid;
    rec.ts_ms = LiveTelemetry::now_ms();
    rec.api = is_anthropic ? "anthropic" : "openai";
    rec.in_tokens = prompt_ids.size();
    rec.prefix_hit = res.prefix_hit;
    rec.out_tokens = res.gen_ids.size();
    rec.prefill_ms = res.prefill_ms;
    rec.decode_ms = res.decode_ms;
    rec.spec_steps = static_cast<int>(res.spec_steps);
    rec.spec_accepted = static_cast<int>(res.spec_accepted);
    rec.finish_reason = res.finish_reason;
    rec.stream = is_stream;
    log_ring_.push("request", {
        {"rid", rid},
        {"api", rec.api},
        {"in_tokens", rec.in_tokens},
        {"prefix_hit", rec.prefix_hit},
        {"out_tokens", rec.out_tokens},
        {"prefill_ms", rec.prefill_ms},
        {"decode_ms", rec.decode_ms},
        {"finish_reason", rec.finish_reason},
        {"stream", is_stream},
        {"batch_size", res.batch_size},
        {"batch_size_avg", res.batch_size_avg},
        {"batch_mode", res.batch_mode},
        {"batch_agg_tok_s", res.batch_agg_tok_s},
        {"batch_steps", res.batch_steps},
        {"batch_shared_prefix_len", res.batch_shared_prefix_len},
        {"non_batch_reason", res.non_batch_reason.empty() ? "none" : res.non_batch_reason},
        {"queue_ms", res.queue_ms},
        {"coalesce_wait_ms", res.coalesce_wait_ms},
        {"park_ms", 0.0}
    });
    telemetry_.record_history(std::move(rec));
    {
        std::lock_guard<std::mutex> lk(recent_effort_mtx_);
        if (recent_efforts_.size() >= 64) recent_efforts_.clear();
        recent_efforts_[rid] = params.persistent_mode ? std::string("persistent") : params.reasoning_effort;
    }
    if (live_turn_seq > 0) {
        live_batch.flush();
        live_monitor_.finish_turn(
            live_turn_seq,
            res.console_aborted ? "console_abort" : (res.aborted ? "cancelled" : res.finish_reason),
            res.prefill_ms,
            res.decode_ms,
            res.gen_ids.size(),
            static_cast<size_t>(std::max(0, tb.used)),
            static_cast<size_t>(res.spec_verified),
            static_cast<size_t>(res.spec_accepted),
            0.0);
    }
    out = std::move(res);
    return true;
}

NemoChonkGenResult NemoChonkHttpServer::run_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const NemoChonkGenParams& params,
    const nlohmann::json& tools,
    const std::string& forced_tool_name,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    bool is_anthropic,
    bool is_stream,
    const std::function<bool()>& cancel_check,
    const std::function<bool(size_t)>& on_prefill_done,
    uint64_t live_turn_seq,
    const std::shared_ptr<const RuntimeConfig>& rc,
    const std::string& client_name,
    const std::function<void(const TokenLogprobEntry&)>& on_logprob)
{
    return run_generation_impl(rid, prompt_ids, params, tools, forced_tool_name, rng_state, on_token,
                               is_anthropic, is_stream, cancel_check, on_prefill_done, live_turn_seq, rc,
                               client_name, on_logprob, /*allow_coalesce=*/true);
}

NemoChonkGenResult NemoChonkHttpServer::run_generation_impl(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const NemoChonkGenParams& params,
    const nlohmann::json& tools,
    const std::string& forced_tool_name,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    bool is_anthropic,
    bool is_stream,
    const std::function<bool()>& cancel_check,
    const std::function<bool(size_t)>& on_prefill_done,
    uint64_t live_turn_seq,
    const std::shared_ptr<const RuntimeConfig>& rc_in,
    const std::string& client_name,
    const std::function<void(const TokenLogprobEntry&)>& on_logprob,
    bool allow_coalesce)
{
    // Request-entry timestamp: the persistent wall-clock deadline must include prefill
    // (and any in-server queueing), not just the decode loop (Astra-style absolute deadline).
    const auto req_start_tp = std::chrono::steady_clock::now();
    // Wave-120 B: register THIS inference (httplib pool) thread as the compute worker for the
    // SIGUSR1 live-deadlock stack dump and link the LiveTelemetry atomics to it. Not installed
    // => slot -1 and every mirror is a single relaxed load.
    struct W120WorkerScope {
        hf::nemochonk::w120sig::ComputeWorkerGuard guard;
        LiveTelemetry& tel;
        W120WorkerScope(uint64_t req_id, uint32_t n, LiveTelemetry& t) noexcept : guard(req_id, n), tel(t) {
            tel.set_w120_worker_slot(guard.slot());
        }
        ~W120WorkerScope() { tel.set_w120_worker_slot(-1); }
    } w120_scope(rid, static_cast<uint32_t>(prompt_ids.size()), telemetry_);
    const std::shared_ptr<const RuntimeConfig> rc = rc_in ? rc_in : rt_cfg_.load();
    NemoChonkGenResult res;
    const bool deepconf_env_enabled = deepconf_env_flag_enabled();
    LiveSessionMonitor::TurnGuard gen_turn_guard(
        live_turn_seq > 0 ? &live_monitor_ : nullptr,
        live_turn_seq,
        "error");
    struct RealRequestWaitGuard {
        std::atomic<int>& cnt;
        bool active = true;
        explicit RealRequestWaitGuard(std::atomic<int>& c) noexcept : cnt(c) {
            cnt.fetch_add(1, std::memory_order_release);
        }
        void done() noexcept {
            if (active) {
                active = false;
                cnt.fetch_sub(1, std::memory_order_release);
            }
        }
        ~RealRequestWaitGuard() noexcept { done(); }
    } real_wait_guard(waiting_real_requests_);
    idle_gap::IdleGapScheduler::RequestGuard idle_gap_guard(idle_gap_scheduler_);

    // Wave-48B / Wave-82 Track B2: opt-in heterogeneous continuous streaming batching.
    std::string hetero_reject_reason;
    const bool solo_bypass = allow_coalesce && hetero_runner_enabled_ && can_bypass_hetero_for_solo();
    if (allow_coalesce && hetero_runner_enabled_ && !solo_bypass) {
        if (try_run_hetero_generation(
                rid, prompt_ids, params, tools, forced_tool_name, rng_state,
                on_token, is_anthropic, is_stream, cancel_check, on_prefill_done,
                live_turn_seq, rc, client_name, on_logprob, res, &hetero_reject_reason)) {
            if (res.preempted) gen_turn_guard.set_reason("preempted");
            else if (res.aborted) gen_turn_guard.set_reason("cancelled");
            else gen_turn_guard.dismiss();
            return res;
        }
    }

    const char* route_rej_now = engine_batch_route_reject_reason(engine_);
    const bool cb_open_now = !batch_circuit_breaker_.allow(scheduler_now_ms());
    if (solo_bypass) {
        res.non_batch_reason = "solo_bypass";
    } else if (!allow_coalesce) {
        res.non_batch_reason = "coalesce_disallowed";
    } else if (!hetero_reject_reason.empty() && hetero_studio_batch_enabled_) {
        res.non_batch_reason = hetero_reject_reason;
    } else if (route_rej_now[0] != '\0') {
        res.non_batch_reason = route_rej_now;
    } else if (cb_open_now) {
        res.non_batch_reason = "batch_cooldown";
    } else if (!batch_coalesce_active()) {
        res.non_batch_reason = "batch_disabled_or_b1";
    } else if (is_stream || on_token) {
        res.non_batch_reason = "stream";
    }
    if (allow_coalesce && !solo_bypass && hetero_reject_reason != "divergent_lora_stack" &&
        batch_coalesce_active() && !is_stream && !on_token) {
        const bool cohort_has_tools = (tools.is_array() && !tools.empty()) || !forced_tool_name.empty();
        const bool batch_lp_supported = engine_supports_batch_logprobs(engine_) && !on_logprob;
        const bool deepconf_wants_batch_lp =
            (params.deepconf || deepconf_env_enabled || params.deepconf_prune);
        const char* rej = batch_coalesce_reject_reason(
            params, prompt_ids.size(), cohort_has_tools, !forced_tool_name.empty(),
            is_stream, static_cast<bool>(on_token),
            (clm_ != nullptr) && cfg_.clm_residual_enabled,
            batch_lp_supported);
        if (rej[0] == '\0' && deepconf_wants_batch_lp && !batch_lp_supported) {
            rej = "deepconf";
        }
        if (rej[0] == '\0' && engine_.dsa_tool_tombstone_enabled() && !params.tombstone_spans.empty()) {
            rej = "tombstone_spans";
        }
        if (rej[0] != '\0') {
            res.non_batch_reason = rej;
        } else {
            BatchCoalesceJob job;
            job.rid = rid;
            job.prompt_ids = &prompt_ids;
            job.params = params;
            job.rng_state = &rng_state;
            job.cancel_check = cancel_check;
            job.live_turn_seq = live_turn_seq;
            job.rc = rc;
            job.client_name = client_name;
            job.is_anthropic = is_anthropic;
            const uint64_t cohort_key = batch_cohort_key(
                prompt_ids, params.lora_adapter, params.lora_phase_override,
                engine_.has_decensor() ? 1 : 0, static_cast<int>(params.priority),
                params.start_in_think, params.reasoning_effort);
            const int cohort_cap = batch_cohort_cap();
            const int coalesce_ms = resolve_batch_coalesce_ms();
            const auto cohort_tp0 = std::chrono::steady_clock::now();
            job.join_tp = cohort_tp0;
            bool is_leader = false;
            const std::shared_ptr<BatchCohortRegistry::Cohort> cohort =
                batch_cohorts_.join(cohort_key, prompt_ids, &job, cohort_cap, coalesce_ms, is_leader);
            if (!is_leader) {
                if (batch_cohorts_.wait_peer(cohort, job, cancel_check, stop_requested_)) {
                    NemoChonkGenResult parked = std::move(job.result);
                    if (!job.error.empty()) throw std::runtime_error(job.error);
                    if (parked.preempted) gen_turn_guard.set_reason("preempted");
                    else if (parked.aborted) gen_turn_guard.set_reason("cancelled");
                    else gen_turn_guard.dismiss();
                    return parked;
                }
                res.park_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - cohort_tp0).count();
                res.coalesce_wait_ms = res.park_ms;
                res.coalesce_window_wait_ms = 0.0;
            } else {
                struct CohortFinish {
                    BatchCohortRegistry& reg;
                    std::shared_ptr<BatchCohortRegistry::Cohort> cohort;
                    bool completed = false;
                    void done(const char* err) {
                        if (!completed) {
                            completed = true;
                            reg.complete(cohort, err);
                        }
                    }
                    ~CohortFinish() { done("batch cohort ended before completion"); }
                } cohort_finish{batch_cohorts_, cohort};
                const std::vector<BatchCoalesceJob*> members =
                    batch_cohorts_.wait_and_close(cohort, cohort_cap, cancel_check, stop_requested_);
                res.park_ms = std::max(0.0, std::chrono::duration<double, std::milli>(
                    cohort->close_tp - cohort_tp0).count());
                res.coalesce_wait_ms = res.park_ms;
                res.coalesce_window_wait_ms = 0.0;
                if (members.size() >= 2) {
                    run_cohort_batch(members, cohort->close_tp);
                    cohort_finish.done(nullptr);
                    NemoChonkGenResult mine = std::move(job.result);
                    if (!job.error.empty()) throw std::runtime_error(job.error);
                    if (mine.preempted) gen_turn_guard.set_reason("preempted");
                    else if (mine.aborted) gen_turn_guard.set_reason("cancelled");
                    else gen_turn_guard.dismiss();
                    return mine;
                }
                res.non_batch_reason = "solo_cohort";
            }
        }
    }
    res.batch_mode = "solo";
    res.batch_size_avg = 1.0;
    batch_telemetry_.record_solo(res.non_batch_reason, res.coalesce_wait_ms, res.coalesce_window_wait_ms);

    // `bg_preempted` MUST be declared before `lease` so `lease` releases (and clears
    // PriorityTurnGate::holder_preempt_flag_) before `bg_preempted` goes out of scope.
    std::atomic<bool> bg_preempted{false};
    const auto queue_tp0 = std::chrono::steady_clock::now();
    PriorityTurnGate::QueueMeta solo_qmeta;
    solo_qmeta.req_id = rid;
    solo_qmeta.session_id = LiveSessionMonitor::sanitize_session_id(params.session_id);
    solo_qmeta.client = client_name.empty() ? (is_anthropic ? "anthropic-api" : "openai-api") : client_name;
    solo_qmeta.effort = params.effective_reasoning_effort.empty()
        ? params.reasoning_effort
        : params.effective_reasoning_effort;
    solo_qmeta.prompt_tokens = prompt_ids.size();
    solo_qmeta.solo = true;
    PriorityTurnGate::Lease lease = turn_gate_.acquire(
        params.priority, cancel_check, 25, /*allow_after_stop=*/false, &bg_preempted,
        static_cast<uint32_t>(std::min<size_t>(prompt_ids.size(), 0xFFFFFFFFu)),
        std::move(solo_qmeta));
    notify_solo_starvation_changed();
    res.queue_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - queue_tp0).count();
    real_wait_guard.done();
    if (!lease) {
        res.aborted = true;
        res.finish_reason = "stop";
        cancelled_.fetch_add(1);
        zero_output_.fetch_add(1);
        gen_turn_guard.set_reason("cancelled");
        return res;
    }
    if (live_turn_seq > 0) {
        live_monitor_.assign_slot(live_turn_seq, 0, /*mark_prefill=*/false);
    }
    struct VramRefreshOnExit {
        NemoChonkHttpServer& self;
        bool enabled = false;
        ~VramRefreshOnExit() noexcept {
            if (enabled &&
                !self.busy_.load(std::memory_order_relaxed) &&
                !self.stop_requested_.load(std::memory_order_relaxed)) {
                self.refresh_vram_snapshot();
            }
        }
    } vram_refresh{*this, static_cast<bool>(lease) && engine_.is_initialized()};
    BusyGuard busy(busy_);
    LiveTelemetry::ActiveGuard active(telemetry_);
    struct GpuDutyGuard {
        GpuTelemetryMonitor& g;
        explicit GpuDutyGuard(GpuTelemetryMonitor& m) noexcept : g(m) { g.set_busy(true); }
        ~GpuDutyGuard() noexcept { g.set_busy(false); }
    } gpu_duty(gpu_telemetry_);
    struct ActiveCtlGuard {
        std::atomic<uint64_t>& ctl;
        std::atomic<uint64_t>& seq_out;
        uint64_t seq;
        ActiveCtlGuard(std::atomic<uint64_t>& c, std::atomic<uint64_t>& so, uint64_t s) noexcept
            : ctl(c), seq_out(so), seq(s) {
            if (seq > 0) {
                ctl.store(seq << 2, std::memory_order_release);
                seq_out.store(seq, std::memory_order_release);
            }
        }
        ~ActiveCtlGuard() noexcept {
            if (seq > 0) {
                uint64_t cur = ctl.load(std::memory_order_acquire);
                while ((cur >> 2) == seq && !ctl.compare_exchange_weak(
                           cur, 0ULL, std::memory_order_acq_rel, std::memory_order_acquire)) {}
                uint64_t expected = seq;
                (void)seq_out.compare_exchange_strong(expected, 0ULL, std::memory_order_acq_rel);
            }
        }
    } active_ctl_guard(active_ctl_, active_turn_seq_, live_turn_seq);
    auto combined_cancel = [&]() -> bool {
        if (should_yield_generate(false, bg_preempted.load(std::memory_order_acquire), false)) return true;
        if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlAbortBit)) return true;
        return cancel_check && cancel_check();
    };
    (void)cudaSetDevice(cfg_.device_id);
    // W47 A10': reset per lease on every path (including non-tool), and install pins before any prefix lookup.
    AtomicToolPinLeaseGuard tool_pin_guard(engine_);
    if (hf::nemochonk::tool_pin::atomic_tool_schema_enabled()) {
        engine_.set_atomic_tool_pins(
            hf::nemochonk::tool_pin::build_atomic_tool_pin_ranges_from_tokens(
                prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                [&](int64_t tid) { return tok_.decode_one(tid, false); }));
    }
    // Wave-100 (Invention BC/BD): install validated 512 B Tool-Span-Tombstone table without
    // modifying `prompt_ids` so CoW prefix cache stays 100.0% hit (0.000 ms re-prefill).
    ToolTombstoneLeaseGuard tool_tombstone_guard(engine_);
    if (engine_.dsa_tool_tombstone_enabled() && !params.tombstone_spans.empty()) {
        (void)engine_.set_dsa_tool_tombstones(
            params.tombstone_spans, static_cast<int32_t>(prompt_ids.size()));
    }

    if (engine_.has_runtime_lora() && engine_.session_parking_enabled() &&
        engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
        const auto& lnames = engine_.runtime_lora_names();
        const bool adapter_valid = params.lora_adapter.empty() ||
            (std::find(lnames.begin(), lnames.end(), params.lora_adapter) != lnames.end() &&
             params.lora_phase_override <= 2);
        if (adapter_valid) {
            LoRAPhaseGate req_phase = LoRAPhaseGate::All;
            if (!params.lora_adapter.empty()) {
                req_phase = (params.lora_phase_override >= 0 && params.lora_phase_override <= 2)
                    ? static_cast<LoRAPhaseGate>(params.lora_phase_override)
                    : engine_.runtime_lora_phase_gate(params.lora_adapter);
            }
            const auto cur_lora = engine_.active_runtime_lora_snapshot();
            if (cur_lora.name != params.lora_adapter || cur_lora.phase != req_phase) {
                const int parked = engine_.park_current_session();
                if (parked >= 0) {
                    engine_.set_pending_hot_resume_slot(parked);
                }
            }
        }
    }
    if (!engine_.set_active_runtime_lora(params.lora_adapter, params.lora_phase_override)) {
        throw std::runtime_error("Unknown runtime LoRA adapter '" + params.lora_adapter + "'");
    }
    engine_.set_lora_expect_think(params.start_in_think);
    last_expect_think_.store(params.start_in_think, std::memory_order_relaxed);
    const bool live_exact_reuse = live_exact_reusable(prompt_ids, params);
    if (!live_exact_reuse) live_exact_clear();

    // ResidentMap + 4x ParkedSession state machine (HOT / PARKED / Guest / COLD).
    struct GuestGuard {
        NemoChonkEngine& eng;
        bool active = false;
        ~GuestGuard() noexcept {
            if (active) {
                try { eng.end_guest(); } catch (...) {}
            }
        }
    } guest_guard{engine_, false};
    bool is_guest_run = false;
    const std::string req_session_key = make_scheduler_session_key(
        client_name, is_anthropic, prompt_ids, params.session_id);
    const uint64_t sched_now_ms = scheduler_now_ms();
    if (toolwait_preempt_enabled()) {
        (void)tool_wait_arb_.tick_ttl(sched_now_ms);
    }
    const size_t req_total_tokens = prompt_ids.size() + static_cast<size_t>(std::max(0, params.max_tokens));
    const uint64_t est_budget_bytes = static_cast<uint64_t>(req_total_tokens) * 64ULL;
    struct ToolWaitTurnGuard {
        ToolWaitArbitrator& arb;
        int slot_id = -1;
        std::string finish_reason = "stop";
        uint64_t ttl_ms = 0;
        bool active = false;
        ~ToolWaitTurnGuard() noexcept {
            if (active && slot_id >= 0) {
                (void)arb.finish_turn_by_slot(
                    slot_id, finish_reason, NemoChonkHttpServer::scheduler_now_ms(), ttl_ms);
            }
        }
    } tw_turn_guard{tool_wait_arb_, -1, "stop", 0, false};
    bool is_primary_cont = false;
    const bool req_has_mm = params.has_media || (params.mm_overrides && !params.mm_overrides->empty());
    if (engine_.session_parking_enabled() && !prompt_ids.empty()) {
        const SessionDecision sdec = live_exact_reuse
            ? SessionDecision{}
            : engine_.classify_session_request(
                  prompt_ids.data(), prompt_ids.size(), params.max_tokens, params.mm_overrides.get());
        is_primary_cont = live_exact_reuse ||
            (sdec.action == SessionAction::HotExtend) ||
            (sdec.action == SessionAction::ResumeParked &&
              sdec.parked_slot >= 0 &&
              sdec.parked_slot == engine_.pending_hot_resume_slot());
        ToolWaitGuestOutcome tw_out;
        if (toolwait_preempt_enabled()) {
            tw_out = evaluate_tool_wait_guest_policy(
                tool_wait_arb_,
                req_session_key,
                is_primary_cont,
                /*is_guest_eligible=*/(!req_has_mm && (sdec.action == SessionAction::RunGuest ||
                                       params.priority == RequestPriority::Background)),
                est_budget_bytes,
                sched_now_ms,
                req_total_tokens);
            if (tw_out.slot_admitted) {
                tw_turn_guard.slot_id = tw_out.slot_id;
                tw_turn_guard.active = true;
            }
        }
        if (!live_exact_reuse) {
            if (!req_has_mm && (sdec.action == SessionAction::RunGuest || tw_out.run_as_guest)) {
                if (engine_.begin_guest()) {
                    guest_guard.active = true;
                    is_guest_run = true;
                }
            } else if (sdec.action == SessionAction::ResumeParked) {
                if (engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
                    (void)engine_.park_current_session(sdec.parked_slot);
                }
                if (!engine_.resume_parked_session(
                        sdec.parked_slot, prompt_ids.data(), prompt_ids.size(), params.mm_overrides.get())) {
                    engine_.reset_sequence();
                }
            } else if (sdec.action == SessionAction::StartNew || (req_has_mm && sdec.action == SessionAction::RunGuest)) {
                if (engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
                    (void)engine_.park_current_session();
                }
            }
        }
    }
    if (toolwait_preempt_enabled() && !prompt_ids.empty()) {
        if (!tw_turn_guard.active) {
            ToolWaitArbitrator::IncomingRequest tw_req;
            tw_req.session_id = req_session_key;
            tw_req.label = client_name.empty() ? (is_anthropic ? "anthropic-api" : "openai-api") : client_name;
            tw_req.priority = (params.priority == RequestPriority::Background)
                ? SessionPriorityClass::Background
                : SessionPriorityClass::Interactive;
            // Never admit oversized requests as guests here; guest admission happens exclusively
            // in evaluate_tool_wait_guest_policy with the kGuestMaxTotalTokens cap enforced.
            const auto tw_st = tool_wait_arb_.status(sched_now_ms);
            const bool key_matches_primary =
                !tw_st.primary_session_id.empty() && (req_session_key == tw_st.primary_session_id);
            tw_req.is_guest_eligible = false;
            tw_req.is_tool_continuation = !is_guest_run && is_primary_cont && key_matches_primary;
            tw_req.request_4m_pin = !is_guest_run;
            tw_req.estimated_budget_bytes = est_budget_bytes;
            tw_req.kv_bytes = static_cast<uint64_t>(prompt_ids.size()) * 256ULL;
            const auto tw_admit = tool_wait_arb_.admit_request(tw_req, sched_now_ms);
            tw_turn_guard.slot_id = tw_admit.slot_id;
            tw_turn_guard.active = (tw_admit.slot_id >= 0);
        }
        {
            std::lock_guard<std::mutex> lk(last_turn_sess_mtx_);
            if (last_turn_sess_.size() > 64) last_turn_sess_.clear();
            last_turn_sess_[rid] = {req_session_key, is_guest_run};
        }
    }

    const int V = engine_.config().vocab_size;

    // W29-4: DeepConf-CB4 + Self-Certainty (single-stream slot 0; zero work when off).
    const bool deepconf_active = params.deepconf || deepconf_env_enabled;
    const uint32_t deepconf_window = static_cast<uint32_t>(
        std::clamp(params.deepconf_window, 1, static_cast<int>(dc::kDeepConfMaxWindow)));
    const uint32_t deepconf_tail_n =
        std::max<uint32_t>(1u, std::min<uint32_t>(64u, deepconf_window));
    const uint32_t deepconf_min_tokens =
        static_cast<uint32_t>(std::clamp(params.deepconf_min_tokens, 0, 4096));
    const double deepconf_env_tau = deepconf_env_tau_value();
    const double deepconf_tau =
        (std::isfinite(params.deepconf_tau) && params.deepconf_tau > 0.0)
            ? params.deepconf_tau
            : ((deepconf_env_tau > 0.0)
                   ? deepconf_env_tau
                   : (deepconf_env_enabled ? kDeepConfServerDefaultTau : 0.0));
    const bool deepconf_prune_active = deepconf_active && deepconf_tau > 0.0 &&
        ((params.deepconf_prune && params.deepconf_tau > 0.0) || deepconf_env_enabled) &&
        deepconf_prune_allowed(params, /*n=*/1, /*active_batch_size=*/1);
    std::unique_ptr<dc::DeepConfBatchCoordinator<8>> deepconf_coord;
    double deepconf_entropy_sum = 0.0;
    uint64_t deepconf_entropy_count = 0;
    if (deepconf_active) {
        dc::DeepConfCoordinatorConfig dcfg;
        dcfg.tracker.window = deepconf_window;
        dcfg.tracker.tail_n = deepconf_tail_n;
        dcfg.tracker.min_tokens = deepconf_min_tokens;
        deepconf_coord = std::make_unique<dc::DeepConfBatchCoordinator<8>>(dcfg);
        if (deepconf_prune_active) deepconf_coord->set_explicit_threshold(deepconf_tau);
    }

    // Zero-cost [TOOL_CALLS] (token ID 9) mask when no tools are provided:
    // suppresses spurious tool-call emissions without leaving the greedy fast-path or adding D2H.
    const bool has_tools = (tools.is_array() && !tools.empty()) || !forced_tool_name.empty();
    const int32_t banned_tok = (!has_tools && tok_.tool_calls_id() >= 0 && tok_.tool_calls_id() < V)
        ? static_cast<int32_t>(tok_.tool_calls_id())
        : -1;
    // Hard 0-think-token guard: [THINK] can never be sampled when "none" was requested.
    const RequestEffortPlan eff_plan = resolve_request_effort_plan(
        params.reasoning_effort, params.effective_reasoning_effort);
    const int32_t banned_tok2 = resolve_think_open_ban(eff_plan.effective_effort, tok_.think_open_id(), V);
    float v4_eff_scalar = 0.50f, v4_auto_tau = 0.635f;
    const auto v4_eff_tier = resolve_v4_effort_scalar_and_tau(
        eff_plan.effective_effort, params.persistent_mode, v4_eff_scalar, v4_auto_tau);
    struct BannedTokGuard {
        NemoChonkEngine& eng;
        BannedTokGuard(NemoChonkEngine& e, int32_t tok, int32_t tok2, float eff_s, float tau,
                       hf::nemochonk::v4_nested::V4EffortTier tier) : eng(e) {
            eng.set_greedy_banned_token(tok);
            eng.set_greedy_banned_token2(tok2);
            eng.set_v4_request_effort_tier(tier);
            eng.set_v4_skip_request(
                (tok2 >= 0 || tier == hf::nemochonk::v4_nested::V4EffortTier::None) &&
                !(eng.v4_none_adaptive() && !eng.v4_skip_on_effort_none()));
            eng.set_v4_request_effort(eff_s, tau);
        }
        ~BannedTokGuard() {
            eng.set_greedy_banned_token(-1);
            eng.set_greedy_banned_token2(-1);
            eng.set_v4_skip_request(false);
            eng.set_v4_request_effort_tier(hf::nemochonk::v4_nested::V4EffortTier::Medium);
            eng.set_v4_request_effort(0.50f, 0.635f);
        }
        BannedTokGuard(const BannedTokGuard&) = delete;
        BannedTokGuard& operator=(const BannedTokGuard&) = delete;
    } banned_guard(engine_, banned_tok, banned_tok2, v4_eff_scalar, v4_auto_tau, v4_eff_tier);

    // Reasoning-Aware Constrained Decoding (0.00 ms overhead when response_format is inactive).
    ReasoningAwareGrammar rag;
    if (params.response_format.active() && constrained_grammar_enabled()) {
        rag.configure(
            params.response_format,
            ensure_grammar_vocab(),
            params.start_in_think,
            tok_.think_open_id(),
            tok_.think_close_id());
    }
    const bool ch_dsg_enabled =
        hf::nemochonk::ch_dsg::ch_dsg_env_enabled() && !params.ch_dsg_tool_outputs.empty();
    hf::nemochonk::ch_dsg::ChDsgEngine ch_dsg_eng;
    if (ch_dsg_enabled) {
        std::vector<hf::nemochonk::ch_dsg::ToolOutputSpan> spans;
        std::vector<std::string_view> tnames;
        spans.reserve(params.ch_dsg_tool_outputs.size());
        for (const auto& s : params.ch_dsg_tool_outputs) spans.push_back({s, {}, {}, true});
        tnames.reserve(params.ch_dsg_tool_names.size());
        for (const auto& n : params.ch_dsg_tool_names) tnames.emplace_back(n);
        (void)ch_dsg_eng.harvest(spans.data(), spans.size(), tnames.data(), tnames.size());
    }

    // Opt-in NoWait hesitation suppression + [/THINK] prior ramp (default 0.0 = OFF).
    NoWaitBiasController nowait;
    nowait.nowait_bias = std::max(0.0f, params.nowait_bias);
    nowait.think_close_ramp = std::max(0.0f, params.think_close_ramp);
    nowait.think_close_id = static_cast<int32_t>(tok_.think_close_id());
    if (nowait.nowait_bias > 0.0f) {
        nowait.hesitation_ids = &ensure_nowait_tokens();
        engine_register_nowait_tokens(engine_, *nowait.hesitation_ids);
    }

    // Greedy argmax fast-path: skip copying/scanning 262,144 floats on CPU whenever
    // pure greedy decoding is requested and no penalty/logit-bias needs full logits.
    const bool base_greedy_fast_path =
        (params.temperature == 0.0f &&
         params.repetition_penalty == 1.0f &&
         params.presence_penalty == 0.0f &&
         params.frequency_penalty == 0.0f &&
         params.logit_bias.empty());
    const bool return_logits =
        !base_greedy_fast_path || rag.has_grammar() || params.return_logprobs || deepconf_active;

    telemetry_.begin_prefill(rid, is_anthropic, prompt_ids.size());

    std::vector<int32_t> prompt_ids32(prompt_ids.size());
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        prompt_ids32[i] = static_cast<int32_t>(prompt_ids[i]);
    }

    size_t raw_prefix_hit = 0;
    if (live_exact_reuse) {
        raw_prefix_hit = prompt_ids.size() - 1;
    } else if (!prompt_ids.empty() && !is_guest_run) {
        if (params.mm_overrides && !params.mm_overrides->empty()) {
            raw_prefix_hit = engine_.prefix_match_len(
                prompt_ids.data(), prompt_ids.size(), params.mm_overrides.get());
        } else {
            raw_prefix_hit = engine_prefix_match_len(engine_, prompt_ids32, prompt_ids);
        }
    }
    const NemoChonkPrefillPlan prefill_plan =
        plan_nemochonk_prefill(prompt_ids.size(), raw_prefix_hit, engine_.current_seq_len());
    const size_t prefix_hit = prefill_plan.prefix_hit;
    res.prefix_hit = prefix_hit;
    if (mult_kv_shadow_.enabled()) {
        log_mult_kv_shadow(rid, prompt_ids.data(), prompt_ids.size(), prefix_hit);
    }
    telemetry_.set_prefill_base(prefix_hit, prompt_ids.size());
    if (live_turn_seq > 0) {
        live_monitor_.mark_prefill_base(live_turn_seq, prefix_hit);
    }

    const auto tp0 = std::chrono::steady_clock::now();
    if (prefill_plan.reset_before_prefill) {
        // Wave-120 B: eager reset unless the engine defers it into eval_prefill_impl for W119b-A.
        engine_reset_before_prefill(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                    params.mm_overrides.get());
    } else if (prefill_plan.eval_start > 0 &&
               static_cast<int>(prefill_plan.eval_start) < engine_.current_seq_len()) {
        engine_.truncate_to(static_cast<int>(prefill_plan.eval_start));
    }

    if (!params.cache_breakpoints.empty()) {
        engine_.set_pending_prefix_breakpoints(params.cache_breakpoints);
    }

    const bool yield_at_boundary = prefill_boundary_cancel_only(params.priority);
    auto snapshot_committed_prefix = [&]() {
        if (!yield_at_boundary || engine_.current_seq_len() <= 0) return;
        const size_t committed = static_cast<size_t>(engine_.current_seq_len());
        engine_.capture_prefix_snapshot();
        if (!params.cache_breakpoints.empty()) {
            std::vector<int> done_bps;
            for (int bp : params.cache_breakpoints) {
                if (bp > 0 && static_cast<size_t>(bp) <= committed) done_bps.push_back(bp);
            }
            if (!done_bps.empty()) {
                (void)engine_.pin_prefix_boundaries(
                    prompt_ids.data(), committed, done_bps, params.mm_overrides.get());
            }
        }
        res.chunk_preempted = true;
    };

    const int suf_len = static_cast<int>(prompt_ids.size() - prefill_plan.eval_start);
    bool got_prefill_logits = false;
    int32_t first_argmax = -1;
    if (live_exact_reuse) {
        got_prefill_logits = true;
    } else if (suf_len > 0) {
        try {
            if (params.mm_overrides && !params.mm_overrides->empty()) {
                omni::OmniPrefillRequest oreq;
                oreq.tokens = prompt_ids.data();
                oreq.n_tokens = static_cast<int32_t>(prompt_ids.size());
                oreq.start_pos = static_cast<int32_t>(prefill_plan.eval_start);
                oreq.mm_overrides = params.mm_overrides.get();
                oreq.force_v4_k1_on_mm_prefill = true;
                oreq.cancel_at_chunk_boundary = yield_at_boundary;
                got_prefill_logits = true;
                engine_.eval_prefill_omni(oreq, combined_cancel);
                first_argmax = -1;
            } else {
                first_argmax = engine_eval_prefill(
                    engine_,
                    prompt_ids32.data() + prefill_plan.eval_start,
                    prompt_ids.data() + prefill_plan.eval_start,
                    suf_len,
                    static_cast<int>(prefill_plan.eval_start),
                    return_logits,
                    got_prefill_logits,
                    combined_cancel,
                    yield_at_boundary);
            }
        } catch (const NemoChonkCancelled&) {
            snapshot_committed_prefix();
            if (bg_preempted.load(std::memory_order_acquire)) {
                res.preempted = true;
                res.aborted = true;
                res.finish_reason = "stop";
                cancelled_.fetch_add(1);
                zero_output_.fetch_add(1);
                gen_turn_guard.set_reason("preempted");
                return res;
            }
            if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlAbortBit)) {
                res.console_aborted = true;
                res.aborted = false;
                res.finish_reason = "stop";
                cancelled_.fetch_add(1);
                gen_turn_guard.set_reason("console_abort");
                return res;
            }
            res.aborted = true;
            res.finish_reason = "stop";
            cancelled_.fetch_add(1);
            zero_output_.fetch_add(1);
            gen_turn_guard.set_reason("cancelled");
            return res;
        }
    }
    if (!params.cache_breakpoints.empty()) {
        (void)engine_.pin_prefix_boundaries(
            prompt_ids.data(), prompt_ids.size(), params.cache_breakpoints, params.mm_overrides.get());
    }
    const auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    const size_t actual_reused = live_exact_reuse
        ? prefix_hit
        : ((suf_len > 0)
            ? std::min(static_cast<size_t>(std::max(0, engine_.last_prefill_reused())), prompt_ids.size())
            : prefix_hit);
    if (!live_exact_reuse && !is_guest_run && suf_len > 0 && got_prefill_logits &&
        !params.response_format.active() && params.cache_breakpoints.empty() &&
        prompt_ids.size() >= kLiveExactReuseMinPromptTokens &&
        (prompt_ids.size() < static_cast<size_t>(engine_.prefix_block_tokens()) || params.max_tokens == 1) &&
        engine_.current_seq_len() == static_cast<int>(prompt_ids.size()) &&
        engine_.host_logits() != nullptr) {
        live_exact_record(prompt_ids, params.start_in_think, params);   // Wave-56 Phase-A: media identity travels with the logits
    }
    engine_.reset_mtp_profile();
    const bool ckpt_evicted = engine_.last_prefill_ckpt_evicted();
    res.prefix_hit = actual_reused;
    res.actual_reused_tokens = actual_reused;
    res.prefix_probed_tokens = raw_prefix_hit;
    res.prefix_matched_tokens = prefix_hit;
    res.prefix_restored_tokens = live_exact_reuse
        ? 0u
        : static_cast<size_t>(std::max(0, engine_.last_prefill_restored()));
    res.prefix_common_tokens = live_exact_reuse
        ? actual_reused
        : static_cast<size_t>(std::max(0, engine_.last_prefill_common()));
    res.prefix_replayed_tokens = (prompt_ids.size() > actual_reused) ? (prompt_ids.size() - actual_reused) : 0u;
    res.prefix_first_diff = live_exact_reuse ? -1 : engine_.last_prefix_first_diff();
    if (live_exact_reuse) {
        res.prefix_miss_reason = "live_exact";
    } else if (actual_reused >= prompt_ids.size()) {
        res.prefix_miss_reason = "none";
    } else if (ckpt_evicted && res.prefix_restored_tokens == 0) {
        res.prefix_miss_reason = "evicted";
    } else {
        const char* eng_reason = engine_.last_prefix_miss_reason();
        res.prefix_miss_reason = (eng_reason && eng_reason[0]) ? eng_reason : "none";
    }

    if (bg_preempted.load(std::memory_order_acquire)) {
        snapshot_committed_prefix();
        res.preempted = true;
        res.aborted = true;
        res.finish_reason = "stop";
        cancelled_.fetch_add(1);
        zero_output_.fetch_add(1);
        gen_turn_guard.set_reason("preempted");
        return res;
    }
    if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlAbortBit)) {
        res.console_aborted = true;
        res.aborted = false;
        res.finish_reason = "stop";
        cancelled_.fetch_add(1);
        gen_turn_guard.set_reason("console_abort");
        return res;
    }
    if (stop_requested_.load(std::memory_order_relaxed) || (cancel_check && cancel_check())) {
        res.aborted = true;
        res.finish_reason = "stop";
        cancelled_.fetch_add(1);
        zero_output_.fetch_add(1);
        gen_turn_guard.set_reason("cancelled");
        return res;
    }

    if (on_prefill_done && !on_prefill_done(actual_reused)) {
        res.aborted = true;
        res.finish_reason = "stop";
        cancelled_.fetch_add(1);
        zero_output_.fetch_add(1);
        gen_turn_guard.set_reason("cancelled");
        return res;
    }

    const bool has_penalties =
        (std::fabs(params.repetition_penalty - 1.0f) > 1e-5f ||
         std::fabs(params.presence_penalty) > 1e-5f ||
         std::fabs(params.frequency_penalty) > 1e-5f);
    std::vector<int32_t> base_bias_ids;
    std::vector<float>   base_bias_vals;
    build_base_logit_bias(params.logit_bias, V, banned_tok, banned_tok2, base_bias_ids, base_bias_vals);
    std::vector<int32_t> step_bias_ids;
    std::vector<float>   step_bias_vals;
    // Wave-99 Patch 01 (Invention AW / AK5b): optional 1-step junction token ban (-1 = inactive).
    int32_t sprt_junction_ban_tok = -1;
    float   sprt_last_accept_rate = -1.0f;

    std::unordered_map<int32_t, int32_t> pen_idx_map;
    std::vector<int32_t> pen_ids;
    std::vector<int32_t> pen_counts;
    auto record_pen_token = [&](int64_t tid) {
        if (!has_penalties || tid < 0 || tid >= V) return;
        const int32_t t32 = static_cast<int32_t>(tid);
        auto it = pen_idx_map.find(t32);
        if (it == pen_idx_map.end()) {
            pen_idx_map.emplace(t32, static_cast<int32_t>(pen_ids.size()));
            pen_ids.push_back(t32);
            pen_counts.push_back(1);
        } else {
            pen_counts[static_cast<size_t>(it->second)] += 1;
        }
    };
    // Wave-84 TB: 1-ahead lookahead seed S_{t+1} for NEFON_MTP_INGRAPH_STEP0_DICE=1 (TVD=0 exact).
    // Strictly dormant when NEFON_MTP_INGRAPH_STEP0_DICE=0 (0 extra splitmix64 calls).
    bool has_next_round_seed = false;
    uint64_t next_round_seed = 0ULL;
    float next_round_seed_temp = 0.0f;
    float next_round_seed_min_p = 0.0f;
    int next_round_seed_valid_for_pos = -1;
    auto invalidate_next_round_seed = [&]() noexcept {
        has_next_round_seed = false;
        next_round_seed = 0ULL;
        next_round_seed_temp = 0.0f;
        next_round_seed_min_p = 0.0f;
        next_round_seed_valid_for_pos = -1;
        engine_set_next_round_dice_seed(engine_, 0ULL, false);
    };
    struct NextRoundSeedGuard {
        decltype(invalidate_next_round_seed)& fn;
        ~NextRoundSeedGuard() { fn(); }
    } next_round_seed_guard{invalidate_next_round_seed};
    invalidate_next_round_seed();
    auto draw_round_seed = [&]() noexcept -> uint64_t {
        if (has_next_round_seed) {
            const uint64_t s = next_round_seed;
            const bool match =
                (engine_.current_seq_len() == next_round_seed_valid_for_pos) &&
                (std::fabs(next_round_seed_temp - params.temperature) <= 1e-7f) &&
                (std::fabs(next_round_seed_min_p - params.min_p) <= 1e-7f);
            has_next_round_seed = false;
            next_round_seed = 0ULL;
            next_round_seed_valid_for_pos = -1;
            if (match) return s;
        }
        return splitmix64(rng_state);
    };
    auto make_sample_params = [&](bool in_think_now, int think_used_now, int think_limit_now) -> NemoChonkSampleParams {
        NemoChonkSampleParams sp;
        sp.temperature = params.temperature;
        sp.top_p = params.top_p;
        sp.min_p = params.min_p;
        sp.top_k = params.top_k;
        sp.repetition_penalty = params.repetition_penalty;
        sp.presence_penalty = params.presence_penalty;
        sp.frequency_penalty = params.frequency_penalty;
        sp.rng_seed = draw_round_seed();
        sp.penalty_token_ids = pen_ids.empty() ? nullptr : pen_ids.data();
        sp.penalty_token_counts = pen_counts.empty() ? nullptr : pen_counts.data();
        sp.num_penalty_tokens = static_cast<int>(pen_ids.size());

        const bool add_nowait = nowait.active_now(in_think_now, think_used_now, think_limit_now);
        const bool add_sprt_jban = (sprt_junction_ban_tok >= 0 && sprt_junction_ban_tok < V);
        if (add_nowait || add_sprt_jban) {
            step_bias_ids = base_bias_ids;
            step_bias_vals = base_bias_vals;
            if (add_nowait) {
                nowait.append_active_biases(in_think_now, think_used_now, think_limit_now, V, banned_tok,
                                            step_bias_ids, step_bias_vals);
            }
            if (add_sprt_jban &&
                sprt_junction_ban_tok != banned_tok &&
                sprt_junction_ban_tok != banned_tok2) {
                step_bias_ids.push_back(sprt_junction_ban_tok);
                step_bias_vals.push_back(-1.0e9f);
            }
            sp.logit_bias_ids = step_bias_ids.empty() ? nullptr : step_bias_ids.data();
            sp.logit_bias_vals = step_bias_vals.empty() ? nullptr : step_bias_vals.data();
            sp.num_logit_bias = static_cast<int>(step_bias_ids.size());
        } else {
            sp.logit_bias_ids = base_bias_ids.empty() ? nullptr : base_bias_ids.data();
            sp.logit_bias_vals = base_bias_vals.empty() ? nullptr : base_bias_vals.data();
            sp.num_logit_bias = static_cast<int>(base_bias_ids.size());
        }
        return sp;
    };

    auto sample_grammar_step = [&](const uint32_t* gmask, bool allow_forced) -> int64_t {
        if (allow_forced) {
            int64_t forced = -1;
            if (rag.try_forced_token(gmask, forced) &&
                (banned_tok < 0 || forced != banned_tok) &&
                (banned_tok2 < 0 || forced != banned_tok2)) {
                return forced;
            }
        }
        return static_cast<int64_t>(
            sample_logits(engine_.host_logits(), V, params, res.gen_ids, rng_state, banned_tok, banned_tok2, gmask));
    };

    TokenLogprobEntry pending_logprob;
    bool has_pending_logprob = false;
    DeepConfEntryLps pending_dc_lp;
    int64_t pending_dc_token = -1;
    bool has_pending_dc_lp = false;

    auto feed_pending_deepconf_lps = [&](const DeepConfEntryLps& lps) {
        if (!deepconf_coord || !deepconf_active) return;
        (void)deepconf_push_lps(*deepconf_coord, 0, lps, V,
                                deepconf_entropy_sum, deepconf_entropy_count);
    };
    auto capture_pending_deepconf_logits = [&](int64_t tok_id, const float* logits) {
        if (!deepconf_active || !logits) {
            has_pending_dc_lp = false;
            return;
        }
        pending_dc_lp = deepconf_lps_from_logits(logits, V, tok_id);
        pending_dc_token = tok_id;
        has_pending_dc_lp = pending_dc_lp.k > 0;
    };
    auto capture_pending_deepconf_row = [&](int64_t tok_id, const TopKLogprobRowOut* row) {
        if (!deepconf_active || !row) {
            has_pending_dc_lp = false;
            return;
        }
        pending_dc_lp = deepconf_lps_from_row(*row);
        pending_dc_token = tok_id;
        has_pending_dc_lp = pending_dc_lp.k > 0;
    };
    auto capture_pending_logprob = [&](int64_t tok_id, const float* logits) {
        has_pending_dc_lp = false;
        if (params.return_logprobs && logits) {
            pending_logprob = compute_token_logprob_host(
                logits, V, tok_id, params.top_logprobs,
                [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
            has_pending_logprob = true;
        } else {
            has_pending_logprob = false;
        }
        if (deepconf_active && logits &&
            (!params.return_logprobs ||
             params.top_logprobs < static_cast<int>(dc::kDeepConfMaxTopK))) {
            capture_pending_deepconf_logits(tok_id, logits);
        }
    };
    auto capture_pending_logprob_topk = [&](int64_t tok_id, const TopKLogprobRowOut* row) {
        has_pending_dc_lp = false;
        if (params.return_logprobs && row) {
            pending_logprob = topk_logprob_row_to_entry(
                *row, V, tok_id, params.top_logprobs,
                [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
            has_pending_logprob = true;
        } else {
            has_pending_logprob = false;
        }
        if (deepconf_active && row &&
            (!params.return_logprobs ||
             params.top_logprobs < static_cast<int>(dc::kDeepConfMaxTopK))) {
            capture_pending_deepconf_row(tok_id, row);
        }
    };

    const float* const prefill_host_logits = live_exact_reuse ? live_exact_logits_.data() : engine_.host_logits();
    int64_t next_tok = 0;
    if (rag.should_mask()) {
        const uint32_t* gm = rag.current_mask();
        next_tok = sample_grammar_step(gm, /*allow_forced=*/true);
        capture_pending_logprob(next_tok, prefill_host_logits);
    } else if (params.return_logprobs) {
        next_tok = static_cast<int64_t>(sample_logits(prefill_host_logits, V, params, res.gen_ids, rng_state, banned_tok, banned_tok2));
        capture_pending_logprob(next_tok, prefill_host_logits);
    } else if (base_greedy_fast_path && !got_prefill_logits && first_argmax >= 0) {
        next_tok = static_cast<int64_t>(first_argmax);
    } else if (!base_greedy_fast_path && suf_len > 0 && !live_exact_reuse) {
        next_tok = static_cast<int64_t>(engine_.sample_last_logits_gpu(make_sample_params(false, 0, 0)));
    } else {
        next_tok = static_cast<int64_t>(sample_logits(prefill_host_logits, V, params, res.gen_ids, rng_state, banned_tok, banned_tok2));
    }
    if (deepconf_active && !has_pending_dc_lp &&
        !(params.return_logprobs && has_pending_logprob)) {
        capture_pending_deepconf_logits(next_tok, prefill_host_logits);
    }
    // Wave-109 Track D: rescue rare step-0 <EOS> misfire (e.g. effort=none + XML notes)
    // so valid non-tool requests never return completion_tokens=0, content="", finish_reason="stop".
    // Zero overhead in the normal path where next_tok != eos_token_id.
    if (should_guard_step0_empty_eos(
            step0_empty_eos_guard_enabled_,
            next_tok,
            tok_.eos_token_id(),
            has_tools,
            rag.has_grammar(),
            params.max_tokens,
            params.stop_sequences)) {
        int64_t alt = -1;
        const int32_t eos32 = static_cast<int32_t>(tok_.eos_token_id());
        const bool suppress_think =
            step0_empty_eos_suppresses_think(params.effective_reasoning_effort);
        const int64_t think_open_tok = tok_.think_open_id();
        const int64_t think_close_tok = tok_.think_close_id();
        auto is_suppressed_think = [&](int64_t t) noexcept -> bool {
            if (!suppress_think) return false;
            return (think_open_tok >= 0 && t == think_open_tok) ||
                   (think_close_tok >= 0 && t == think_close_tok);
        };
        if ((got_prefill_logits || live_exact_reuse) && prefill_host_logits != nullptr) {
            auto eos_params = params;
            if (eos32 >= 0 && eos32 < V) eos_params.logit_bias[eos32] = -1.0e9f;
            if (suppress_think) {
                if (think_open_tok >= 0 && think_open_tok < V) {
                    eos_params.logit_bias[static_cast<int32_t>(think_open_tok)] = -1.0e9f;
                }
                if (think_close_tok >= 0 && think_close_tok < V) {
                    eos_params.logit_bias[static_cast<int32_t>(think_close_tok)] = -1.0e9f;
                }
            }
            alt = static_cast<int64_t>(sample_logits(
                prefill_host_logits, V, eos_params, res.gen_ids, rng_state,
                banned_tok, banned_tok2));
            if (alt >= 0 && alt != tok_.eos_token_id() && !tok_.is_stop_token(alt) &&
                !is_suppressed_think(alt)) {
                next_tok = alt;
                capture_pending_logprob(next_tok, prefill_host_logits);
            }
        } else if (suf_len > 0 && !live_exact_reuse) {
            NemoChonkSampleParams sp_eos = make_sample_params(false, 0, 0);
            std::vector<int32_t> eos_bias_ids;
            std::vector<float> eos_bias_vals;
            if (sp_eos.num_logit_bias > 0 && sp_eos.logit_bias_ids && sp_eos.logit_bias_vals) {
                eos_bias_ids.assign(
                    sp_eos.logit_bias_ids, sp_eos.logit_bias_ids + sp_eos.num_logit_bias);
                eos_bias_vals.assign(
                    sp_eos.logit_bias_vals, sp_eos.logit_bias_vals + sp_eos.num_logit_bias);
            }
            append_step0_empty_eos_biases(
                eos32, params.effective_reasoning_effort,
                think_open_tok, think_close_tok, V,
                eos_bias_ids, eos_bias_vals);
            sp_eos.logit_bias_ids = eos_bias_ids.data();
            sp_eos.logit_bias_vals = eos_bias_vals.data();
            sp_eos.num_logit_bias = static_cast<int>(eos_bias_ids.size());
            alt = static_cast<int64_t>(engine_.sample_last_logits_gpu(sp_eos));
            if (alt >= 0 && alt != tok_.eos_token_id() && !tok_.is_stop_token(alt) &&
                !is_suppressed_think(alt)) {
                next_tok = alt;
            }
        }
        if (next_tok != tok_.eos_token_id()) {
            std::fprintf(stderr,
                "[NemoChonkServer] Wave-109 step0-empty-eos guard rescued rid=%llu eos=%lld -> tok=%lld (effort=%s, lora=%s)\n",
                static_cast<unsigned long long>(rid),
                static_cast<long long>(tok_.eos_token_id()),
                static_cast<long long>(next_tok),
                params.effective_reasoning_effort.c_str(),
                params.lora_adapter.c_str());
            std::fflush(stderr);
        }
    }

    telemetry_.mark_prefill_done(actual_reused, 1);
    if (live_turn_seq > 0) {
        (void)live_monitor_.record_prefix_xray(
            live_turn_seq,
            prompt_ids.data(),
            prompt_ids.size(),
            actual_reused,
            ckpt_evicted,
            [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); },
            res.prefill_ms);
        live_monitor_.mark_prefill_done(live_turn_seq, actual_reused, res.prefill_ms, params.start_in_think);
    }
    LiveSessionMonitor::StreamBatch live_batch(live_turn_seq > 0 ? &live_monitor_ : nullptr, live_turn_seq);

    const int ctx_cap = effective_max_ctx();
    const int max_new = std::max(1, std::min(params.max_tokens, ctx_cap - engine_.current_seq_len() - 1));

    ThinkBudget think_budget = ThinkBudget::make(
        params.start_in_think, params.think_budget, params.client_think_budget, max_new, tok_, has_tools);
    ThinkQuotedCloseGuard think_quoted_close_guard(think_quoted_close_guard_enabled());
    auto is_quoted_think_close_cand = [&](int64_t cand_tok) noexcept -> bool {
        return think_budget.in_think && tok_.think_close_id() >= 0 &&
               cand_tok == tok_.think_close_id() &&
               think_quoted_close_guard.should_suppress_close();
    };
    ThinkEarlyExitController early_exit;
    early_exit.mtp_think_exit_prob = params.persistent_mode ? 0.0f : std::clamp(params.mtp_think_exit_prob, 0.0f, 1.0f);
    early_exit.entropy_think_exit = params.persistent_mode ? 0.0f : std::clamp(params.entropy_think_exit, 0.0f, 2.0f);
    early_exit.min_think_tokens = std::max(0, params.think_exit_min_tokens);
    early_exit.entropy_steps = std::max(1, params.entropy_think_exit_steps);
    early_exit.think_close_id = tok_.think_close_id();
    if (early_exit.enabled() && think_budget.enabled) {
        think_budget.ensure_early_close_tokens(tok_);
    }

    PersistentVerifyController persistent_ctrl;
    const bool persistent_tool_peek_enabled = resolve_persistent_tool_peek_from_env();
    int64_t deferred_peek_toks[kMaxPersistentToolPeekWsTokens] = {-1, -1, -1};
    bool deferred_peek_has_lp[kMaxPersistentToolPeekWsTokens] = {};
    TokenLogprobEntry deferred_peek_lp[kMaxPersistentToolPeekWsTokens]{};
    bool deferred_peek_has_dc[kMaxPersistentToolPeekWsTokens] = {};
    int64_t deferred_peek_dc_token[kMaxPersistentToolPeekWsTokens] = {-1, -1, -1};
    DeepConfEntryLps deferred_peek_dc_lp[kMaxPersistentToolPeekWsTokens]{};
    int deferred_peek_head = 0;
    int deferred_peek_count = 0;
    const bool persistent_continuous = params.persistent_mode && params.persistent_verify_passes < 0;
    const bool persistent_fixed = params.persistent_verify_passes > 0;
    const bool persistent_enabled =
        params.start_in_think && tok_.think_close_id() >= 0 &&
        (params.persistent_mode || persistent_fixed);
    if (persistent_enabled) {
        persistent_ctrl.continuous = persistent_continuous;
        // tool_choice=="none" empties eff_tools before run_generation, so has_tools is false
        // on disabled-tool rounds and true when a tool schema is attached. With W4-PERSIST-2,
        // active-tool rounds allow up to max_tool_nudges (default 3, clamped [0, 32]) using a
        // tool-aware verification cue while keeping all tool-XML / close-think / post-think
        // hard disarms intact.
        // P1 (Opus Packet #8): a tool schema attached while the client has already disabled
        // tools — tool_choice=="none" or a "[STUDIO NOTICE: Tool budget" exhaustion notice in
        // the latest tool message — must NOT select the tool-aware cue ("call the appropriate
        // tool"), which contradicts the client's notice and fed the 2026-12-23 persist
        // echo-loop. Those rounds fall back to the no-tool (continuous) cue.
        const bool persist_tools_active =
            has_tools && !params.persistent_tools_budget_exhausted && !params.persistent_tool_choice_none;
        persistent_ctrl.has_active_tools = persist_tools_active;
        persistent_ctrl.tools_budget_notice =
            params.persistent_tools_budget_exhausted || params.persistent_tool_choice_none;
        persistent_ctrl.anti_loop_enabled = params.persistent_mode;
        if (persistent_ctrl.anti_loop_enabled && !prompt_ids.empty()) {
            persistent_ctrl.loop_detector.seed_prompt_tokens(prompt_ids.data(), prompt_ids.size());
        }
        persistent_ctrl.max_continuous_nudges = resolve_persistent_max_nudges_from_env();
        persistent_ctrl.max_checks = std::clamp(params.persistent_max_checks, 0, 32);
        persistent_ctrl.max_tool_nudges = std::clamp(
            params.persistent_tool_nudges, 0, PersistentVerifyController::kMaxToolNudgesCap);
        // Astra-H2 Fix #3 & #4: persistent_tool_nudges==0 ONLY caps active-tool turns via
        // effective_tool_nudge_cap() — NEVER suppress text verification cues. Likewise, V3
        // only suppresses cues once it is active AND has valid required features (checked
        // dynamically before should_intercept).
        persistent_ctrl.cues_suppressed = (persistent_ctrl.max_continuous_nudges == 0);
        persistent_ctrl.passes_remaining = persistent_fixed
            ? std::clamp(params.persistent_verify_passes, 0, 32)
            : 0;
        persistent_ctrl.min_headroom = std::max(64, params.persistent_min_headroom);
        persistent_ctrl.think_close_id = tok_.think_close_id();
        persistent_ctrl.timeout_s = std::clamp(params.persistent_timeout_s, 0.0, 86400.0);
        if (params.persistent_clock_interval_s > 0.0) {
            persistent_ctrl.clock_interval_s = std::clamp(params.persistent_clock_interval_s, 1.0, 86400.0);
        } else if (persistent_ctrl.timeout_s >= 60.0) {
            persistent_ctrl.clock_interval_s = std::max(30.0, persistent_ctrl.timeout_s / 4.0);
        }
        persistent_ctrl.next_clock_reminder_s = persistent_ctrl.clock_interval_s;
        if (persistent_continuous || persistent_fixed) {
            const std::string cue_str = select_persistent_verify_cue(
                persist_tools_active, persistent_continuous, params.persistent_verify_cue);
            persistent_ctrl.cue_ids = tok_.encode(cue_str, /*add_bos=*/false, /*add_eos=*/false);
            persistent_ctrl.cue_text = cue_str; // P2: verbatim cue-echo hard stop
        }
        // Legacy flag kept for PersistentVerifyController telemetry; the actual universal
        // content loop guard runs standalone below for ALL effort tiers.
        persistent_ctrl.content_anti_loop_enabled =
            !rag.has_grammar() && resolve_content_loop_guard_from_env();
        if (think_budget.enabled) {
            think_budget.ensure_early_close_tokens(tok_);
        }
    }
    // PR 3: Standalone universal content-phase anti-loop guard across ALL effort tiers
    // (none/low/high/max/persist). Disabled when response_format grammar is active so
    // structured JSON outputs are never cut. On no-tool turns (!has_tools), tool-call
    // marker latching is disabled so literal "[ARGS]"/"<invoke" prose cannot disarm it.
    const bool content_loop_guard_enabled =
        !rag.has_grammar() && resolve_content_loop_guard_from_env();
    const bool content_loop_ws_norm_enabled =
        content_loop_guard_enabled && resolve_content_loop_ws_norm_from_env();
    const bool content_loop_mutated_suffix_enabled =
        content_loop_guard_enabled && resolve_content_loop_mutated_suffix_from_env();
    PersistentContentLoopGuard content_loop_guard;
    if (content_loop_guard_enabled) {
        content_loop_guard.allow_tool_call_latch = has_tools;
        content_loop_guard.ws_norm_enabled = content_loop_ws_norm_enabled;
        content_loop_guard.mutated_suffix_enabled = content_loop_mutated_suffix_enabled;
        if (!params.prefill_forced_prefix.empty() || !params.forced_after_think.empty()) {
            content_loop_guard.note_tool_call_started();
        }
        if (!prompt_ids.empty()) {
            content_loop_guard.seed_prompt_echo_from_mistral_prompt(
                prompt_ids, tok_, params.last_user_text);
        }
    }
    bool prompt_echo_warn_notified = false;
    PersistentContentLoopGuard think_loop_guard;
    think_loop_guard.allow_tool_call_latch = false;
    think_loop_guard.inline_ordinal_enabled = true;
    think_loop_guard.fast_short_loop_enabled = true;
    think_loop_guard.ws_norm_enabled = false;
    std::string think_tail;
    bool think_loop_force_close = false;
    bool think_loop_recovered = false;
    bool think_loop_anchor_tried = false;
    std::string think_loop_reason;
    // Wave-118 Track C: [THINK] hard-close escalation (Bug A post-anchor latch + ordinal
    // persistence, B1 long-period block loop, B2 1..3-token motif streak, B3 think safety cap)
    // and content-phase long-period hard abort. NEFON_THINK_LOOP_HARDCLOSE=0 restores the
    // pre-W118 anchor/close semantics; the safety cap has its own 0 switch.
    hf::nemochonk::w118::ThinkHardClose w118_hc;
    w118_hc.configure(
        content_loop_guard_enabled &&
            hf::nemochonk::w118::parse_hardclose_switch(hf::env::get("NEFON_THINK_LOOP_HARDCLOSE")),
        hf::nemochonk::w118::resolve_think_safety_cap(
            persistent_enabled || params.persistent_mode, think_budget.limit,
            hf::env::get("NEFON_THINK_SAFETY_MAX_TOKENS"),
            hf::env::get("NEFON_THINK_SAFETY_MAX_TOKENS_PERSISTENT")));
    hf::nemochonk::w118::ContentLongPeriodAbort w118_content_lp;
    w118_content_lp.enabled = w118_hc.enabled;
    const bool sa_hcb_enabled = !rag.has_grammar() && resolve_sa_hcb_antiloop_from_env();
    hf::nemochonk::sa_hcb::SaHcbDetector sa_hcb_detector;
    const bool sprt_bt_enabled = !rag.has_grammar() && resolve_sprt_latent_backtrack_from_env();
    hf::nemochonk::sprt_backtrack::SprtLatentBacktrackDetector sprt_bt_detector;
    if (sprt_bt_enabled) {
        hf::nemochonk::sprt_backtrack::SprtBacktrackConfig scfg{};
        scfg.enabled = true;
        scfg.checkpoint_stride = resolve_sprt_checkpoint_stride_from_env();
        sprt_bt_detector.configure(scfg);
    }
    const bool uam_tree_a3b2_enabled = resolve_uam_tree_a3b2_from_env();
    bool uam_wss_moe_enabled = false;
    float uam_wss_moe_eps = 0.0f;
    if (uam_tree_a3b2_enabled) {
        resolve_wss_moe_singleton_from_env(uam_wss_moe_enabled, uam_wss_moe_eps);
    }
    hf::nemochonk::bp_ctc::BpCtcConfig bp_ctc_req_cfg{};
    bp_ctc_req_cfg.enabled = bp_ctc_enabled_ && think_budget.enabled &&
                             !engine_.batch_slab_mode() && !engine_.in_guest_mode() &&
                             (persistent_enabled || params.persistent_mode ||
                              think_budget.limit <= 0 || params.reasoning_effort == "max" ||
                              params.reasoning_effort == "xhigh");
    bp_ctc_req_cfg.probe_stride = bp_ctc_probe_stride_;
    hf::nemochonk::bp_ctc::BpCtcController bp_ctc_ctrl(bp_ctc_req_cfg);
    if (bp_ctc_req_cfg.enabled && think_budget.enabled) {
        think_budget.ensure_early_close_tokens(tok_);
    }
    if (content_loop_guard_enabled && think_budget.enabled) {
        think_budget.ensure_early_close_tokens(tok_);
    }

    // W5-PersistV3: think-exit tracker (shadow telemetry by default; lambda<=0 or missing
    // entropy/p_think_close features never triggers and never suppresses verify cues).
    PersistV3ThinkExitTracker persist_v3_tracker;
    persist_v3_tracker.configure(
        params.persist_v3 && params.persistent_mode, params.persist_exit_lambda,
        params.persist_round, params.persist_difficulty_locked);
    persist_v3_tracker.set_in_think(think_budget.in_think);
    // W7B: shadow-only ThinkBrake monitor (observes existing host_logits only — zero extra D2H).
    nefon::nemochonk::persist::ThinkBrakeMonitor think_brake;
    auto observe_think_brake_from_host_logits = [&](const float* lg) {
        if (!lg || !think_budget.in_think) return;
        const int64_t tc_id = tok_.think_close_id();
        if (tc_id < 0 || tc_id >= V) return;
        float top1 = lg[0];
        for (int i = 1; i < V; ++i) {
            if (lg[i] > top1) top1 = lg[i];
        }
        (void)think_brake.observe(static_cast<double>(top1), static_cast<double>(lg[tc_id]));
        if (persist_v3_tracker.persist_v3_enabled && std::isfinite(static_cast<double>(top1))) {
            double z = 0.0;
            double w_l = 0.0;
            const double m = static_cast<double>(top1);
            for (int i = 0; i < V; ++i) {
                const double li = static_cast<double>(lg[i]);
                if (!std::isfinite(li)) continue;
                const double e = std::exp(li - m);
                z += e;
                w_l += e * (li - m);
            }
            if (z > 0.0 && std::isfinite(z) && std::isfinite(w_l)) {
                const double log_z = std::log(z);
                const double p_close = std::clamp(
                    std::exp(static_cast<double>(lg[tc_id]) - m - log_z), 0.0, 1.0);
                const double entropy = std::max(0.0, log_z - (w_l / z));
                persist_v3_tracker.set_p_think_close(static_cast<float>(p_close));
                persist_v3_tracker.observe_entropy(static_cast<float>(entropy));
            }
        }
    };
    std::vector<std::pair<size_t, size_t>> synthetic_gen_ranges;
    auto record_synthetic_span = [&](size_t before) {
        if (res.gen_ids.size() > before) {
            synthetic_gen_ranges.emplace_back(before, res.gen_ids.size());
        }
    };

    // PR 2: Lightweight streaming [TOOL_CALLS] flood / duplicate guard (runs on active-tool turns).
    ToolCallFloodGuard tc_flood_guard;
    if (has_tools) {
        tc_flood_guard.allowed_tools = &tools;
        tc_flood_guard.configure(
            resolve_max_tool_calls_per_turn_from_env(),
            resolve_max_identical_tool_calls_from_env(),
            params.allow_parallel_tools);
        if (!params.prefill_forced_prefix.empty()) {
            tc_flood_guard.seed_prefix(params.prefill_forced_prefix);
        }
    }
    ToolChoiceForce force_tool = ToolChoiceForce::make(
        params.start_in_think, params.forced_after_think, tok_);

    GaaDLiteDrafter gaad = make_gaad_drafter(tok_, tools, forced_tool_name, /*enabled=*/!rag.has_grammar());

    std::vector<int64_t> history = prompt_ids;
    history.reserve(prompt_ids.size() + static_cast<size_t>(max_new));

    std::string raw_text;
    std::string content_tail;
    std::string last_think_piece;
    int emitted = 0;
    InfGramRequestShadow infgram_shadow;

    bool answer_started = false;
    bool rescue_after_think = false;
    auto eval_next_fn = [&](int64_t tok_in, int pos_in, bool is_last) -> int64_t {
        if (is_last && rescue_after_think && tok_in == tok_.think_close_id()) {
            rescue_after_think = false;
            invalidate_next_round_seed();
            (void)engine_.eval_step(static_cast<int32_t>(tok_in), pos_in, /*return_logits=*/true);
            auto guarded = params;
            guarded.logit_bias[static_cast<int32_t>(tok_.eos_token_id())] = -1.0e9f;
            const auto picked = sample_logits(engine_.host_logits(), V, guarded, res.gen_ids,
                                              rng_state, banned_tok, banned_tok2);
            capture_pending_logprob(picked, engine_.host_logits());
            return picked;
        }
        if (is_last && rag.has_grammar()) {
            const bool closing_think_to_body =
                (rag.phase() == ReasoningAwareGrammar::Phase::InThink && tok_in == tok_.think_close_id());
            if (rag.should_mask() || closing_think_to_body) {
                (void)engine_.eval_step(static_cast<int32_t>(tok_in), pos_in, /*return_logits=*/true);
                const uint32_t* gm = closing_think_to_body ? rag.body_mask_preview() : rag.current_mask();
                const int64_t picked = sample_grammar_step(gm, /*allow_forced=*/!closing_think_to_body);
                capture_pending_logprob(picked, engine_.host_logits());
                return picked;
            }
        }
        if (is_last && params.return_logprobs) {
            (void)engine_.eval_step(static_cast<int32_t>(tok_in), pos_in, /*return_logits=*/true);
            const int64_t picked = static_cast<int64_t>(
                sample_logits(engine_.host_logits(), V, params, res.gen_ids, rng_state, banned_tok, banned_tok2));
            capture_pending_logprob(picked, engine_.host_logits());
            return picked;
        }
        if (is_last && deepconf_active && !params.return_logprobs) {
            if (!base_greedy_fast_path) {
                const int dc_topk = engine_gpu_topk_lp_enabled(engine_)
                    ? static_cast<int>(dc::kDeepConfMaxTopK) : 0;
                const int64_t picked = static_cast<int64_t>(engine_.eval_step_sampled(
                    tok_in, pos_in, make_sample_params(false, 0, 0), dc_topk));
                if (dc_topk > 0) {
                    capture_pending_deepconf_row(picked, engine_verify_topk_logprob_row(engine_, 0));
                } else {
                    has_pending_dc_lp = false;
                }
                return picked;
            }
            const int64_t picked = static_cast<int64_t>(engine_.eval_step(
                static_cast<int32_t>(tok_in), pos_in, /*return_logits=*/true));
            capture_pending_deepconf_logits(picked, engine_.host_logits());
            return picked;
        }
        if (is_last && !base_greedy_fast_path) {
            return static_cast<int64_t>(engine_.eval_step_sampled(tok_in, pos_in, make_sample_params(false, 0, 0)));
        }
        return static_cast<int64_t>(engine_.eval_step(static_cast<int32_t>(tok_in), pos_in, false));
    };

    auto emit_one = [&](int64_t tok_id) -> bool {
        if (bg_preempted.load(std::memory_order_acquire)) {
            res.preempted = true;
            res.aborted = true;
            res.finish_reason = "stop";
            return false;
        }
        if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlAbortBit)) {
            res.console_aborted = true;
            res.aborted = false;
            res.finish_reason = "stop";
            return false;
        }
        if (stop_requested_.load(std::memory_order_relaxed) || (cancel_check && cancel_check())) {
            res.aborted = true;
            res.finish_reason = "stop";
            return false;
        }
        if (tok_.is_stop_token(tok_id) ||
            should_stop_on_args_token(has_tools, think_budget.in_think, tok_id, tok_.args_id())) {
            res.finish_reason = "stop";
            return false;
        }
        res.gen_ids.push_back(tok_id);
        const bool matched_pending_lp =
            has_pending_logprob && pending_logprob.token_id == tok_id;
        if (params.return_logprobs && matched_pending_lp) {
            res.logprobs.push_back(pending_logprob);
            if (on_logprob) on_logprob(pending_logprob);
            has_pending_logprob = false;
        }
        if (deepconf_active) {
            if (has_pending_dc_lp && pending_dc_token == tok_id) {
                feed_pending_deepconf_lps(pending_dc_lp);
            } else if (matched_pending_lp) {
                feed_pending_deepconf_lps(deepconf_lps_from_entry(pending_logprob));
            }
            has_pending_dc_lp = false;
        }
        record_pen_token(tok_id);
        history.push_back(tok_id);
        if (infgram_drafter_enabled_) {
            infgram_shadow.verify_actual(tok_id);
            infgram_shadow.prepare_next(infgram_adapter_, history.data(), history.size());
        }
        ++emitted;

        const bool was_in_think_before_obs = think_budget.in_think;
        const std::string piece = tok_.decode_one(tok_id, /*skip_special_tokens=*/false);
        const bool is_think_open_tok = (tok_.think_open_id() >= 0 && tok_id == tok_.think_open_id());
        const bool is_think_close_tok = (tok_.think_close_id() >= 0 && tok_id == tok_.think_close_id());
        const bool suppressed_quoted_close =
            was_in_think_before_obs && is_think_close_tok &&
            think_quoted_close_guard.should_suppress_close();
        const bool suppressed_stray_close =
            !was_in_think_before_obs && is_think_close_tok &&
            think_quoted_close_guard.should_suppress_stray_close();
        if (suppressed_quoted_close) {
            think_quoted_close_guard.record_suppressed_close(piece);
            if (think_budget.enabled) ++think_budget.used;
        } else if (suppressed_stray_close) {
            // Suppress stray special [/THINK] token outside [THINK].
        } else {
            think_budget.observe(tok_id);
        }
        if (!was_in_think_before_obs && think_budget.in_think) {
            think_quoted_close_guard.reset_context();
        } else if (think_budget.in_think && !suppressed_quoted_close) {
            think_quoted_close_guard.observe_text(is_think_open_tok ? std::string_view("[THINK]") : std::string_view(piece));
        }
        if (!was_in_think_before_obs && think_budget.in_think) {
            w118_hc.begin_think_segment();  // keeps the per-turn anchor latch + safety-cap count
        }
        if (content_loop_guard_enabled && !was_in_think_before_obs && think_budget.in_think) {
            think_loop_guard.reset();
            think_loop_guard.allow_tool_call_latch = false;
            think_tail.clear();
            think_loop_force_close = false;
            think_loop_recovered = false;
            think_loop_anchor_tried = false;
            think_loop_reason.clear();
            if (sa_hcb_enabled) sa_hcb_detector.reset();
            if (sprt_bt_enabled) {
                sprt_bt_detector.reset(static_cast<int32_t>(engine_.current_seq_len()));
                sprt_junction_ban_tok = -1;
            }
            if (bp_ctc_ctrl.config().enabled) bp_ctc_ctrl.reset();
        } else if (was_in_think_before_obs && !think_budget.in_think) {
            sprt_junction_ban_tok = -1;
            if (bp_ctc_ctrl.config().enabled) bp_ctc_ctrl.reset();
            if (engine_.gdp_spectral_anchor_armed()) {
                engine_.disarm_gdp_spectral_anchor();
            }
            if (engine_.dsa_cycle_span_mask_armed()) {
                engine_.clear_dsa_cycle_span_mask();
            }
        }
        // W5-PersistV3: track think-phase transitions + think tokens for the exit tracker.
        if (persist_v3_tracker.persist_v3_enabled || params.persist_exit_lambda > 0.0f) {
            persist_v3_tracker.set_in_think(think_budget.in_think);
        }
        if (!suppressed_quoted_close && !suppressed_stray_close) {
            force_tool.observe(tok_id, emitted);
            rag.observe(tok_id);
        }

        if (persistent_enabled && !suppressed_stray_close) {
            persistent_ctrl.observe_think_phase(think_budget.in_think, piece);
        }
        if (!suppressed_stray_close) raw_text += piece;
        const bool is_content_token =
            !think_budget.in_think &&
            !is_think_open_tok &&
            !is_think_close_tok;
        answer_started |= is_content_token;
        rescue_after_think = step0_empty_eos_guard_enabled_ && !tools.empty() &&
            !answer_started && was_in_think_before_obs && is_think_close_tok &&
            !think_budget.in_think && !rag.has_grammar() &&
            tok_.eos_token_id() >= 0 && tok_.eos_token_id() < V;
        if (think_budget.in_think) {
            last_think_piece = piece;
            // W5-PersistV3: feed think tokens + text to the exit tracker (shadow-safe).
            persist_v3_tracker.observe_think_token();
            persist_v3_tracker.observe_think_piece(piece);
            if (bp_ctc_ctrl.config().enabled && !persistent_ctrl.in_cue_injection &&
                tok_id != tok_.think_open_id() && tok_id != tok_.think_close_id()) {
                bp_ctc_ctrl.observe_think_token(piece);
            }
            if (persistent_enabled) {
                persistent_ctrl.observe_think_token(tok_id, piece, tok_.think_open_id());
            }
            if (sa_hcb_enabled && !persistent_ctrl.in_cue_injection &&
                !think_loop_recovered &&
                tok_id != tok_.think_open_id() && tok_id != tok_.think_close_id()) {
                const auto sa_act = sa_hcb_detector.observe(
                    static_cast<int32_t>(tok_id),
                    piece,
                    static_cast<int32_t>(engine_.current_seq_len()));
                if (sa_act.triggered) {
                    sa_hcb_triggers_.fetch_add(1, std::memory_order_relaxed);
                    if (sa_act.layer == hf::nemochonk::sa_hcb::TriggerLayer::SamExact) {
                        sa_hcb_sam_triggers_.fetch_add(1, std::memory_order_relaxed);
                    } else if (sa_act.layer == hf::nemochonk::sa_hcb::TriggerLayer::SimHash64) {
                        sa_hcb_simhash_triggers_.fetch_add(1, std::memory_order_relaxed);
                    } else if (sa_act.layer == hf::nemochonk::sa_hcb::TriggerLayer::JlCosine) {
                        sa_hcb_jl_triggers_.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (sa_act.escalate_gdp_anchor && engine_.gdp_spectral_anchor_enabled()) {
                        (void)engine_.arm_gdp_spectral_anchor(engine_.gdp_spectral_anchor_pulse_steps());
                    }
                    if (sa_act.dsa_cycle_mask_lo >= 0 && sa_act.dsa_cycle_mask_hi > sa_act.dsa_cycle_mask_lo) {
                        engine_.set_dsa_cycle_span_mask(
                            sa_act.dsa_cycle_mask_lo, sa_act.dsa_cycle_mask_hi, sa_act.mask_steps);
                    }
                    // Wave-97 T1: AK5 bit-exact pre-loop GDP3 rollback alongside SA-HCB duplicate-cycle span mask.
                    if (sa_act.t_loop_start >= 0 && engine_.ak5_gdp3_ring_enabled()) {
                        (void)engine_.ak5_rollback_gdp3_to_pre_loop(sa_act.t_loop_start);
                    }
                    if (live_turn_seq > 0) {
                        live_monitor_.record_loop_guard(
                            live_turn_seq,
                            std::string("sa_hcb:") + hf::nemochonk::sa_hcb::trigger_layer_name(sa_act.layer),
                            {}, /*alert=*/false);
                    }
                }
            }
            if (sprt_bt_enabled && !persistent_ctrl.in_cue_injection &&
                !think_loop_recovered &&
                tok_id != tok_.think_open_id() && tok_id != tok_.think_close_id()) {
                const int32_t cur_seq_pos = static_cast<int32_t>(engine_.current_seq_len());
                const float d0_p = std::clamp(engine_.last_draft_d0_prob(), 0.0f, 1.0f);
                const float aq_risk_est = (d0_p > 0.0f) ? (1.0f - d0_p) : 0.35f;
                const float mtp_ent_est = (engine_.v4_prev_draft_entropy_count() > 0 &&
                                           engine_.v4_prev_draft_entropies() != nullptr)
                    ? engine_.v4_prev_draft_entropies()[0]
                    : ((d0_p > 1e-4f) ? -std::log(d0_p) : 1.5f);
                const auto& t2 = engine_.last_draft_top2();
                const float mtp_mar_est = (t2.finite_valid() && t2.p2 > 1e-6f)
                    ? std::max(0.0f, std::log(std::max(t2.p1, 1e-6f) / t2.p2))
                    : ((d0_p > 0.0f) ? (3.0f * d0_p) : 1.5f);
                const auto sprt_act = sprt_bt_detector.observe_token(
                    static_cast<int32_t>(tok_id),
                    piece,
                    cur_seq_pos,
                    aq_risk_est,
                    mtp_ent_est,
                    mtp_mar_est,
                    sprt_last_accept_rate);
                if (sprt_act.checkpoint_evaluated && !sprt_act.nan_rejected) {
                    sprt_checkpoints_.fetch_add(1, std::memory_order_relaxed);
                }
                if (sprt_act.progress_vetoed) {
                    sprt_progress_vetoes_.fetch_add(1, std::memory_order_relaxed);
                }
                if (sprt_act.livelock_capped) {
                    sprt_livelock_caps_.fetch_add(1, std::memory_order_relaxed);
                }
                if (sprt_act.trigger) {
                    sprt_triggers_.fetch_add(1, std::memory_order_relaxed);
                    if (engine_.gdp_spectral_anchor_enabled()) {
                        (void)engine_.arm_gdp_spectral_anchor(engine_.gdp_spectral_anchor_pulse_steps());
                    }
                    int32_t mask_lo = -1, mask_hi = -1;
                    const int32_t span = std::max<int32_t>(1, cur_seq_pos - sprt_act.rollback_target_pos);
                    if (sprt_act.rollback_target_pos >= 0 &&
                        hf::nemochonk::sa_hcb::compute_dsa_cycle_span_mask(
                            sprt_act.rollback_target_pos, std::min<int32_t>(span, 32), cur_seq_pos,
                            mask_lo, mask_hi)) {
                        engine_.set_dsa_cycle_span_mask(
                            mask_lo, mask_hi, hf::nemochonk::sa_hcb::kDefaultMaskSteps);
                    }
                    if (sprt_act.rollback_target_pos >= 0 && engine_.ak5_gdp3_ring_enabled()) {
                        if (engine_.ak5_rollback_gdp3_to_pre_loop(sprt_act.rollback_target_pos)) {
                            sprt_ak5_rollbacks_.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (sprt_act.junction_banned_token >= 0 && sprt_act.junction_banned_token < V) {
                        sprt_junction_ban_tok = sprt_act.junction_banned_token;
                        sprt_junction_bans_.fetch_add(1, std::memory_order_relaxed);
                    }
                    // Wave-100 cross-patch guard (SPRT-Backtrack x BP-CTC): reset BP-CTC probe
                    // history on rollback so consecutive-probe convergence never bridges across a backtrack.
                    if (bp_ctc_ctrl.config().enabled) {
                        bp_ctc_ctrl.reset();
                    }
                    if (live_turn_seq > 0) {
                        live_monitor_.record_loop_guard(
                            live_turn_seq, "sprt_latent_backtrack", {}, /*alert=*/false);
                    }
                }
            }
            if (content_loop_guard_enabled && !persistent_ctrl.in_cue_injection &&
                !think_loop_recovered &&
                tok_id != tok_.think_open_id() && tok_id != tok_.think_close_id()) {
                think_tail += piece;
                if (think_tail.size() > 2048) {
                    think_tail.erase(0, think_tail.size() - 2048);
                }
                think_loop_guard.observe(tok_id, piece);
                if (think_loop_guard.due_for_check()) {
                    think_loop_guard.mark_checked();
                    if (think_loop_guard.check(think_tail)) {
                        const char* suf = content_loop_trigger_suffix(think_loop_guard.last_trigger);
                        think_loop_reason = std::string("think_loop:") + (suf && suf[0] ? suf : "exact");
                        // Wave-110 live catch (Local-Pi #6/#3b): pure 1-token direct streaks
                        // ("will will...", "relevant relevant...") ignore spectral_anchor damping;
                        // skip the futile retry and force-close [THINK] immediately.
                        bool pure_1tok_streak = false;
                        if (think_tail.size() >= 24) {
                            const size_t n = think_tail.size();
                            for (size_t p = 2; p <= 16 && p * 8 <= n; ++p) {
                                bool all_eq = true;
                                for (size_t k = 1; k < 8; ++k) {
                                    if (think_tail.compare(n - p, p, think_tail, n - (k + 1) * p, p) != 0) {
                                        all_eq = false;
                                        break;
                                    }
                                }
                                if (all_eq) {
                                    pure_1tok_streak = true;
                                    break;
                                }
                            }
                        }
                        // Wave-118 Bug A: spectral_anchor is armed at most ONCE per turn (latch survives
                        // [THINK] re-entry); any re-trigger afterwards force-closes [/THINK].
                        const auto w118_verdict = w118_hc.on_guard_trigger(
                            pure_1tok_streak, engine_.gdp_spectral_anchor_enabled(), think_loop_anchor_tried);
                        if (w118_verdict == hf::nemochonk::w118::ThinkHardClose::Verdict::ArmAnchor &&
                            engine_.arm_gdp_spectral_anchor(engine_.gdp_spectral_anchor_pulse_steps())) {
                            think_loop_anchor_tried = true;
                            w118_hc.note_anchor_armed();
                            think_loop_guard.reset();
                            think_loop_guard.allow_tool_call_latch = false;
                            think_loop_guard.inline_ordinal_enabled = true;
                            think_loop_guard.fast_short_loop_enabled = true;
                            think_tail.clear();
                            if (live_turn_seq > 0) {
                                live_monitor_.record_loop_guard(
                                    live_turn_seq, think_loop_reason + ":spectral_anchor", {}, /*alert=*/false);
                            }
                        } else {
                            if (w118_hc.last_verdict_post_anchor) think_loop_reason += ":post_anchor";
                            think_loop_force_close = true;
                            think_loop_recovered = true;
                            res.recovered_loop = true;
                            // Wave-118 Bug A(c): every close path (incl. mid-burst ones) must not
                            // re-inject persistent verify cues into this turn.
                            if (persistent_enabled && w118_hc.enabled) {
                                persistent_ctrl.disable_for_turn("think_loop_recovered");
                            }
                            if (live_turn_seq > 0) {
                                live_monitor_.record_loop_guard(live_turn_seq, think_loop_reason, {}, /*alert=*/true);
                            }
                        }
                    }
                }
            }
            // Wave-118 Track C: hard-close detectors + think safety cap (model tokens only).
            if (!persistent_ctrl.in_cue_injection && !think_loop_force_close && !think_loop_recovered &&
                tok_id != tok_.think_open_id() && tok_id != tok_.think_close_id()) {
                const auto w118_trig = w118_hc.observe_think(tok_id, piece);
                if (w118_trig != hf::nemochonk::w118::HardCloseTrigger::None) {
                    think_loop_reason = hf::nemochonk::w118::hard_close_reason(w118_trig);
                    think_loop_force_close = true;
                    think_loop_recovered = true;
                    res.recovered_loop = true;
                    if (persistent_enabled) {
                        persistent_ctrl.disable_for_turn("think_loop_recovered");
                    }
                    std::fprintf(stderr,
                                 "[nemochonk][loop-guard] W118 force-close [/THINK] "
                                 "(rid=%llu, reason=%s, think_tokens=%lld, period=%d, motif_period=%d)\n",
                                 static_cast<unsigned long long>(rid), think_loop_reason.c_str(),
                                 static_cast<long long>(w118_hc.think_tokens_total),
                                 w118_hc.long_period.period(), w118_hc.motif.period());
                    std::fflush(stderr);
                    if (live_turn_seq > 0) {
                        live_monitor_.record_loop_guard(live_turn_seq, think_loop_reason, {}, /*alert=*/true);
                    }
                }
            }
        } else if (is_content_token) {
            // content_tail stays capped at 2048 (it also feeds the GAAD drafter);
            // the content loop guard keeps its own bounded 8 KiB cue/notice tail
            // (B-3.1b), appended from every piece via observe below.
            content_tail += piece;
            if (content_tail.size() > 2048) {
                content_tail.erase(0, content_tail.size() - 2048);
            }
            if (ch_dsg_enabled && !piece.empty()) {
                ch_dsg_eng.tracker().observe_piece(piece);
            }
            if (content_loop_guard_enabled) {
                content_loop_guard.observe(tok_id, piece);
                w118_content_lp.observe(tok_id, piece, content_loop_guard.tool_call_active);
                if (!prompt_echo_warn_notified && content_loop_guard.prompt_echo_warn()) {
                    prompt_echo_warn_notified = true;
                    res.prompt_echo_warn = true;
                    if (live_turn_seq > 0) {
                        live_monitor_.record_loop_guard(
                            live_turn_seq, "prompt_echo_warn",
                            ">=256 contiguous prompt tokens", /*alert=*/false);
                    }
                }
            }
        }
        telemetry_.add_output_tokens(1, think_budget.in_think ? 1 : 0);
        if (live_turn_seq > 0) {
            if (think_budget.in_think) {
                live_batch.push(piece, {}, 1, 0);
            } else if (is_content_token) {
                live_batch.push({}, piece, 0, 1);
            }
        }

        if (on_token && !on_token(tok_id)) {
            res.aborted = true;
            res.finish_reason = "stop";
            return false;
        }
        if (!params.stop_sequences.empty()) {
            size_t cut_pos = std::string::npos;
            std::string matched;
            if (has_stop_match(raw_text, params.stop_sequences, cut_pos, matched)) {
                res.finish_reason = "stop";
                res.matched_stop_sequence = matched;
                return false;
            }
        }
        // PR 2: [TOOL_CALLS] flood / duplicate guard runs AFTER on_token so the closing '}'
        // of the last valid call still reaches SSE cleanly (never sets aborted=true).
        if (has_tools && is_content_token && !piece.empty()) {
            const auto flood_sr = tc_flood_guard.observe(piece);
            if (flood_sr != ToolCallFloodGuard::StopReason::None) {
                res.finish_reason = "stop";
                // P2-3: NonParallel (stopping after the 1st valid call because
                // parallel_tool_calls=false) is a NORMAL stop, NOT a flood error — do NOT
                // set tool_flood_stopped / loop_stop_reason so CLM learning stays enabled.
                if (flood_sr != ToolCallFloodGuard::StopReason::NonParallel) {
                    res.tool_flood_stopped = true;
                    res.loop_stop_reason = ToolCallFloodGuard::reason_name(flood_sr);
                    if (live_turn_seq > 0) {
                        live_monitor_.record_loop_guard(
                            live_turn_seq, res.loop_stop_reason,
                            tc_flood_guard.trigger_tool_name, /*alert=*/true);
                    }
                }
                return false;
            }
        }
        // PR 3: Universal content-phase anti-loop guard across ALL effort tiers
        // (Prong 1 exact <=512, Prong 2 heading-ordinal 4096-ring, Prong 3 strict prompt echo).
        // Gated on last_checked_tokens so non-content tokens cannot re-fire at the same tokens_seen.
        if (content_loop_guard_enabled && is_content_token) {
            bool loop_hit = false;
            bool w118_lp_hit = false;
            if (content_loop_guard.ws_norm_hard_stop()) {
                content_loop_guard.last_trigger = ContentLoopTrigger::WsNormalized;
                loop_hit = true;
            } else if (content_loop_guard.mutated_suffix_hard_stop()) {
                content_loop_guard.last_trigger = ContentLoopTrigger::MutatedSuffix;
                loop_hit = true;
            } else if (content_loop_guard.prompt_echo_hard_stop() && !content_loop_guard.tool_call_active) {
                content_loop_guard.last_trigger = ContentLoopTrigger::PromptEcho;
                loop_hit = true;
            } else if (w118_content_lp.hit() && !content_loop_guard.tool_call_active) {
                // Wave-118 Bug B1: verbatim long-period (64..1024-token) paragraph loop.
                w118_lp_hit = true;
                loop_hit = true;
            } else if (content_loop_guard.due_for_check()) {
                content_loop_guard.mark_checked();
                loop_hit = content_loop_guard.check(content_tail);
            }
            if (loop_hit) {
                const bool is_mutated_suffix = !w118_lp_hit &&
                    (content_loop_guard.last_trigger == ContentLoopTrigger::MutatedSuffix);
                const bool is_ws_norm = w118_lp_hit ||
                    (content_loop_guard.last_trigger == ContentLoopTrigger::WsNormalized) || is_mutated_suffix;
                const std::string trig = w118_lp_hit
                    ? std::string("content_loop:long_period_block")
                    : std::string(content_loop_trigger_reason(content_loop_guard.last_trigger));
                res.loop_stop_reason = trig.empty() ? std::string("content_loop:exact") : trig;
                if (persistent_enabled && persistent_ctrl.stop_reason.empty()) {
                    persistent_ctrl.stop_reason = res.loop_stop_reason;
                }
                res.finish_reason = is_ws_norm ? "stop" : "length";
                if (is_mutated_suffix) {
                    std::fprintf(stderr,
                                 "[nemochonk][loop-guard] hard-aborted mutated-suffix loop "
                                 "(rid=%llu, kind=%s, period=%d, repeats=%d, div_permille=%d, in_tool_call=%d)\n",
                                 static_cast<unsigned long long>(rid),
                                 content_loop_guard.mutated_suffix_kind() == 1 ? "motif_streak" : "ngram4_diversity",
                                 content_loop_guard.mutated_suffix_period(),
                                 content_loop_guard.mutated_suffix_repeats(),
                                 content_loop_guard.mutated_suffix_diversity_permille(),
                                 content_loop_guard.tool_call_active ? 1 : 0);
                    std::fflush(stderr);
                } else if (w118_lp_hit) {
                    std::fprintf(stderr,
                                 "[nemochonk][loop-guard] W118 hard-aborted long-period answer loop "
                                 "(rid=%llu, period=%d, copies=%d)\n",
                                 static_cast<unsigned long long>(rid),
                                 w118_content_lp.lp.period(), w118_content_lp.lp.copies());
                    std::fflush(stderr);
                } else if (is_ws_norm) {
                    std::fprintf(stderr,
                                 "[nemochonk][loop-guard] hard-aborted normalized answer loop "
                                 "(rid=%llu, period=%d, norm_bytes=%d, in_tool_call=%d)\n",
                                 static_cast<unsigned long long>(rid),
                                 content_loop_guard.ws_norm_period(),
                                 content_loop_guard.ws_norm_count(),
                                 content_loop_guard.tool_call_active ? 1 : 0);
                    std::fflush(stderr);
                }
                if (live_turn_seq > 0) {
                    live_monitor_.record_loop_guard(
                        live_turn_seq, res.loop_stop_reason,
                        is_mutated_suffix ? "hard-aborted mutated-suffix loop"
                                          : (w118_lp_hit ? "hard-aborted long-period answer loop"
                                                         : (is_ws_norm ? "hard-aborted normalized answer loop" : "")),
                        /*alert=*/true);
                }
                return false;
            }
        }
        if (emitted >= max_new) {
            res.finish_reason = "length";
            return false;
        }
        if (deepconf_prune_active && deepconf_coord) {
            const auto& dctr = deepconf_coord->tracker(0);
            if (dctr.token_count() >= deepconf_min_tokens && dctr.token_count() > 0) {
                const double g = dctr.group_conf();
                if (std::isfinite(g) && g < deepconf_tau) {
                    res.deepconf_pruned = true;
                    res.finish_reason = "deepconf_pruned";
                    return false;
                }
            }
        }
        return true;
    };

    const int rt_turbo = rc ? rc->turbo : 2;
    const bool can_mtp = (rt_turbo >= 1) && engine_.has_mtp();
    const bool can_ngram = (rt_turbo >= 2) && cfg_.ngram_draft;
    const bool can_clm_spec = (rt_turbo >= 2) && (clm_ != nullptr) && (rc ? rc->clm_spec : cfg_.clm_spec_enabled);
    const bool can_clm_residual = (clm_ != nullptr) && cfg_.clm_residual_enabled;
    const bool ngram_before_mtp = can_ngram && can_mtp && []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_NGRAM_FIRST");
        if (!s || !s[0]) return true;
        return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
    }();
    const bool suffix_hybrid = can_ngram && can_mtp && []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_SUFFIX_HYBRID");
        if (!s || !s[0]) return true;
        return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
    }();
    const int eng_vcap_cfg = engine_.verify_capacity();
    const int eng_vk_max = engine_.verify_k_max();
    const int eff_verify_k = std::min(kMaxSpecDraft, (eng_vk_max > 0) ? eng_vk_max : ((eng_vcap_cfg > 0) ? eng_vcap_cfg : 6));
    const int adaedl_max_k = [&]() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_ADAEDL_MAX_K");
        if (s && s[0]) return std::clamp(std::atoi(s), 0, eff_verify_k);
        // Default AdaEDL burst up to verify_capacity (bounded by eff_verify_k!)
        if (eng_vcap_cfg > 0) return std::min(eff_verify_k, eng_vcap_cfg);
        return (mtp_draft_k_ >= 3) ? std::min(eff_verify_k, 6) : mtp_draft_k_;
    }();
    const bool infgram_live_draft =
        infgram_drafter_enabled_ && infgram_adapter_.enabled() && resolve_infgram_live_draft_from_env();
    // Wave-60A: opt-in AGSPEC session-SAM drafter and CH-DSG tree outcome recording (both default off = 0 overhead).
    const bool agspec_live = engine_.agspec_sam_enabled();
    const bool chdsg_record = engine_.chdsg_spec_verify_enabled();
    const int eff_mtp_k = (eng_vcap_cfg > 0)
        ? std::min(std::max(mtp_draft_k_, adaedl_max_k), eng_vcap_cfg)
        : std::max(mtp_draft_k_, adaedl_max_k);
    const bool use_evict_planner = rc ? rc->evict : []() {
        const char* s = hf::env::get("NEFON_NEMOCHONK_EVICT_PLANNER");
        if (!s || !s[0]) return true;
        return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
    }();
    const bool adaptive_mtp_k_enabled = adaptive_mtp::parse_adaptive_mtp_k_env();
    // Avoid stacking AdaptiveMtpKController's hardcoded Core-v6 k=0/k=1 cap on top of
    // CostBasedDraftPlanner: capping Mtp at k=1 makes u(Mtp,1) < u0 < u(Mtp,3), tricking
    // the planner into k=0 and freezing AdaptiveMtpKController (ran_mtp_this_step == false).
    const bool adaptive_mtp_k_active = adaptive_mtp_k_enabled && !use_evict_planner;
    adaptive_mtp::AdaptiveMtpKController adaptive_mtp_ctrl;
    if (adaptive_mtp_k_active) {
        const int adaptive_k_cap = std::min({eff_mtp_k, eff_verify_k, max_new});
        adaptive_mtp_ctrl.reset(std::max(0, adaptive_k_cap));
    }
    const bool can_gaad = (rt_turbo >= 1) && gaad.enabled();
    // P2-4: Reuse server-level planner so learned hardware costs persist across requests.
    static const bool evict_capture_guard = []() {
        const char* s = hf::env::get("NEFON_EVICT_CAPTURE_GUARD");
        if (!s || !s[0]) return true;
        return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
    }();
    static const bool evict_utility_v2 = []() {
        const char* s = hf::env::get("NEFON_EVICT_UTILITY_V2");
        if (!s || !s[0]) return false;
        return std::strcmp(s, "0") != 0 && std::strcmp(s, "off") != 0 && std::strcmp(s, "false") != 0;
    }();
    evict_planner_.capture_guard_enabled = evict_capture_guard;
    evict_planner_.utility_v2_enabled = evict_utility_v2;
    evict_planner_.reset_session();
    // Wave-78 T2 + Carbon P1-6: key learned cost tables by dynamic hot-VRAM tier cap so
    // lifted NEFON_8M_HOT_VRAM_TIER_TOKENS (e.g. 524K..2M) or 0 (always spilled) map cleanly.
    static const int64_t evict_hot_tier_cap = []() -> int64_t {
        const char* s = hf::env::get("NEFON_8M_HOT_VRAM_TIER_TOKENS");
        if (!s || !s[0]) return CostBasedDraftPlanner::kRegimeHotTierMaxTokens;
        const int64_t v = std::atoll(s);
        return (v >= 0) ? std::min<int64_t>(v, 2097152) : CostBasedDraftPlanner::kRegimeHotTierMaxTokens;
    }();
    auto query_engine_hot_tier_cap = [](const auto& eng, int64_t env_cap) noexcept -> int64_t {
        if (eng.longctx_pageable_8m_active()) {
            // In 8M pageable mode, use the real runtime hot-tier state: 0 if currently spilled/disabled,
            // or the armed (possibly downshifted) hot-VRAM cap if active.
            if (!eng.hot_vram_tier_active()) return 0;
            const int64_t v = static_cast<int64_t>(eng.effective_hot_vram_tokens());
            if (v >= 0) return v;
            return (eng.max_seq_len() > 0)
                ? std::min<int64_t>(env_cap, static_cast<int64_t>(eng.max_seq_len()))
                : env_cap;
        }
        return (eng.max_seq_len() > 0) ? static_cast<int64_t>(eng.max_seq_len()) : env_cap;
    };
    const int evict_v4_tier = CostBasedDraftPlanner::v4_tier_bucket(static_cast<int>(v4_eff_tier));
    const bool evict_lora_active =
        engine_.has_lora() || engine_.has_effective_runtime_lora();
    const bool sd_effort_none = (v4_eff_tier == hf::nemochonk::v4_nested::V4EffortTier::None);
    const bool sd_persistent = params.persistent_mode || (v4_eff_tier == hf::nemochonk::v4_nested::V4EffortTier::Persistent);
    const bool sd_allow_persistent = specdepth_policy_.enabled
        ? specdepth_policy_.effective_allow_persistent()
        : dual_knob_policy_.allow_persistent;
    const bool sd_req_bypass = (!specdepth_policy_.enabled && !dual_knob_policy_.enabled) ||
                               sd_effort_none ||
                               (sd_persistent && !sd_allow_persistent) ||
                               engine_.batch_slab_mode() || engine_.in_guest_mode();
    evict_planner_.set_hot_tier_max_tokens(query_engine_hot_tier_cap(engine_, evict_hot_tier_cap));
    evict_planner_.set_cost_class(
        static_cast<int64_t>(history.size()), evict_v4_tier, evict_lora_active);
    auto& evict_planner = evict_planner_;
    // Wave-96: opt-in cost-coupled Bellman break-even survival gate for MTP spec_chain1/2 (default OFF).
    static const bool bellman_spec_chain_enabled = []() noexcept {
        const char* s = hf::env::get("NEFON_BELLMAN_SPEC_CHAIN");
        return s && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T');
    }();
    const float bellman_base_spec_min = engine_.spec_min();
    const float bellman_base_chain1 = engine_.spec_chain1();
    const float bellman_base_chain2 = engine_.spec_chain2();
    float bellman_cur_chain1 = bellman_base_chain1;
    float bellman_cur_chain2 = bellman_base_chain2;
    struct BellmanSpecChainRestoreGuard {
        std::decay_t<decltype(engine_)>& eng;
        bool active;
        float smin;
        float c1;
        float c2;
        ~BellmanSpecChainRestoreGuard() noexcept {
            if (active) eng.set_spec_thresholds(smin, c1, c2);
        }
    } bellman_restore_guard{engine_, bellman_spec_chain_enabled,
                            bellman_base_spec_min, bellman_base_chain1, bellman_base_chain2};

    const SuffixIndexLease suffix_lease(history, can_ngram);
    PromptSuffixIndex& suffix_idx = *suffix_lease;
    schnellspur::SchnellspurController schnellspur_ctrl;
    const bool sam_branch_enabled = can_ngram && hf::nemochonk::ch_dsg::sam_branch_spec_env_enabled();
    hf::nemochonk::ch_dsg::LiveTokenSAM token_sam;
    // Wave-78 T2 (Bug E2, verified): build(history) only indexes the last max_window_tokens_ tokens
    // (~17.8K of a 2 MiB cap: 335K -> corpus=17,824 in ~4 ms, pinned by test_w78_evict_regime_cpu),
    // and per-step sync(history) extends incrementally, so a 335K-8M chat pays no full-history scan.
    if (sam_branch_enabled) {
        token_sam.build(history);
    }
    if (infgram_drafter_enabled_) {
        if (prompt_ids.size() >= 5) {
            (void)infgram_adapter_.ingest_tokens_i64(prompt_ids);
        }
        infgram_shadow.prepare_next(infgram_adapter_, history.data(), history.size());
    }

    const auto td0 = std::chrono::steady_clock::now();
    if (persistent_enabled) {
        // B5 (Opus Window #1) deadline semantics: the clock starts at request entry
        // (req_start_tp), so the wall-clock deadline includes in-server queueing AND
        // prefill, not just the decode loop; td0 remains the decode-loop start for
        // decode_ms. A long cold prefill can consume the entire budget, so thinking
        // may close at the first decoded token (deadline_exceeded at first close).
        // persistent_timeout_s must be sent by the client for enforcement — 0 (or no
        // client value) disables the deadline entirely.
        persistent_ctrl.start_clock(req_start_tp);
    }
    uint64_t req_spec_steps = 0;
    uint64_t req_spec_verified = 0;
    uint64_t req_spec_accepted = 0;
    uint64_t req_spec_consumed = 0;
    uint64_t req_injected_tokens = 0;
    uint64_t req_m1_steps = 0;
    uint64_t req_clm_hits = 0;
    uint64_t req_clm_accepts = 0;
    uint64_t req_mtp_accepted_toks = 0;
    uint64_t req_clm_accepted_toks = 0;
    // Wave-95 (Invention AD): opt-in M=4 zero-graph grammar-forced speculative packing (default OFF).
    const bool grammar_spec_pack_req =
        hf::nemochonk::spec_grammar::grammar_spec_pack_env_enabled(hf::env::get("NEFON_GRAMMAR_SPEC_PACK"));
    // Wave-97: opt-in SpecSplice-K12 closing the K in [4..15] dead zone (default OFF, 0 alloc when OFF).
    const bool specsplice_k12_req = resolve_specsplice_k12_from_env();
    const int specsplice_max_k_req = specsplice_k12_req
        ? resolve_specsplice_max_k_from_env()
        : specsplice_k12::kDefaultMaxK;
    std::unique_ptr<specsplice_k12::BoundedSuffixAnchorTable> specsplice_table;
    if (specsplice_k12_req) {
        specsplice_table = std::make_unique<specsplice_k12::BoundedSuffixAnchorTable>();
        specsplice_table->sync(history);
    }
    uint64_t req_ss12_steps = 0;
    uint64_t req_ss12_drafted = 0;
    uint64_t req_ss12_accepted = 0;
    uint64_t req_ss12_mtp_splices = 0;
    uint64_t req_ss12_anchor_hits = 0;
    uint64_t req_ss12_clamped = 0;
    float gsp_alpha_ema = 0.55f;
    std::vector<uint32_t> gsp_mask_scratch;
    uint64_t req_gsp_steps = 0;
    uint64_t req_gsp_forced_toks = 0;
    uint64_t req_gsp_skipped_mtp_steps = 0;
    uint64_t req_gsp_early_flushes = 0;
    // Wave-102 Patch 01: opt-in BP-1S deferred audit controller (default OFF, zero alloc when OFF).
    std::shared_ptr<const std::array<std::uint16_t, ::nefon::bp3::kVocabSize>> bp1s_lut_ref;
    const bool bp1s_req_enabled =
        bp1s_enabled_ && !engine_.batch_slab_mode() && !engine_.in_guest_mode();
    if (bp1s_req_enabled) {
        bp1s_lut_ref = ensure_bp3_lut();
    }
    hf::nemochonk::bp1s::Bp1sConfig bp1s_cfg{};
    bp1s_cfg.enabled = bp1s_req_enabled && static_cast<bool>(bp1s_lut_ref);
    bp1s_cfg.real_exec_enabled = bp1s_cfg.enabled && bp1s_real_exec_enabled_;
    bp1s_cfg.min_skip = bp1s_min_skip_;
    bp1s_cfg.think_open_id = tok_.think_open_id();
    bp1s_cfg.think_close_id = tok_.think_close_id();
    hf::nemochonk::bp1s::Bp1sDeferredAuditController bp1s_ctrl(bp1s_cfg);
    bp1s_ctrl.set_in_think(think_budget.in_think);
    std::optional<::nefon::bp3::TekkenGuard> bp1s_guard;
    if (bp1s_cfg.enabled && bp1s_lut_ref) {
        bp1s_guard.emplace(std::span<const std::uint16_t>{*bp1s_lut_ref});
    }

    auto is_barrier_stop = [&](int64_t tid) noexcept {
        return tok_.is_stop_token(tid) ||
               should_stop_on_args_token(has_tools, think_budget.in_think, tid, tok_.args_id());
    };
    auto trim_draft_barrier = [&](const int32_t* buf, int dk) noexcept -> int {
        return apply_speculative_phase_barrier(
            buf, dk, tok_.think_open_id(), tok_.think_close_id(), tok_.eos_token_id(),
            is_barrier_stop);
    };

    auto check_persistent_cancel = [&]() noexcept -> bool {
        if (bg_preempted.load(std::memory_order_acquire)) {
            res.preempted = true;
            res.aborted = true;
            res.finish_reason = "stop";
            return true;
        }
        if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlAbortBit)) {
            res.console_aborted = true;
            res.aborted = false;
            res.finish_reason = "stop";
            return true;
        }
        if (stop_requested_.load(std::memory_order_relaxed) || (cancel_check && cancel_check())) {
            res.aborted = true;
            res.finish_reason = "stop";
            return true;
        }
        return false;
    };
    auto cue_cancel = [&]() noexcept -> bool {
        if (check_persistent_cancel()) return true;
        if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlCloseThinkBit)) {
            persistent_ctrl.disable_for_turn("close_think");
            return true;
        }
        return false;
    };

    while (emitted < max_new) {
        evict_planner.set_cost_class(
            static_cast<int64_t>(engine_.current_seq_len()) + 1, evict_v4_tier, evict_lora_active);
        if (bellman_spec_chain_enabled) {
            const auto bsc = evict_planner.compute_bellman_spec_chain(
                true, bellman_base_chain1, bellman_base_chain2);
            const float next_c1 = bsc.active
                ? hf::CostBasedDraftPlanner::quantize_bellman_threshold(bsc.chain1, 0.01f)
                : bellman_base_chain1;
            const float next_c2 = bsc.active
                ? hf::CostBasedDraftPlanner::quantize_bellman_threshold(bsc.chain2, 0.01f)
                : bellman_base_chain2;
            if (next_c1 != bellman_cur_chain1 || next_c2 != bellman_cur_chain2) {
                bellman_cur_chain1 = next_c1;
                bellman_cur_chain2 = next_c2;
                engine_.set_spec_thresholds(bellman_base_spec_min, bellman_cur_chain1, bellman_cur_chain2);
            }
        }
        if (persistent_enabled) {
            persistent_ctrl.cues_suppressed =
                (persistent_ctrl.max_continuous_nudges == 0) ||
                persist_v3_tracker.active_exit_ready();
            if (check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlCloseThinkBit)) {
                persistent_ctrl.disable_for_turn("close_think");
            }
        }
        if (persistent_enabled &&
            !is_quoted_think_close_cand(next_tok) &&
            persistent_ctrl.should_intercept(
                think_budget.in_think, next_tok, max_new - emitted,
                std::chrono::steady_clock::now(), check_persistent_cancel())) {
            bool bypassed_for_tool_call = false;
            PersistentToolPeekResult peek_res{};
            bool has_peek_lp[kMaxPersistentToolPeekTokens] = {};
            TokenLogprobEntry peek_lp[kMaxPersistentToolPeekTokens]{};
            bool has_peek_dc[kMaxPersistentToolPeekTokens] = {};
            DeepConfEntryLps peek_dc[kMaxPersistentToolPeekTokens]{};
            const int rem_out_now = max_new - emitted;
            const int ctx_rem_now = ctx_cap - engine_.current_seq_len();
            if (persistent_tool_peek_eligible(
                    persistent_tool_peek_enabled, persistent_enabled, persistent_ctrl,
                    tok_.think_close_id(), tok_.tool_calls_id(), next_tok,
                    rem_out_now, ctx_rem_now, force_tool.active(), rag.has_grammar())) {
                const int max_ws_peek = persistent_tool_peek_max_ws(rem_out_now, ctx_rem_now);
                const bool need_logits =
                    !base_greedy_fast_path || params.return_logprobs || deepconf_active;
                uint64_t peek_rng = rng_state;
                std::vector<int64_t> peek_gen_ids;
                if (has_penalties) {
                    peek_gen_ids = res.gen_ids;
                }
                auto peek_step = [&](int step_idx, int64_t in_tok, int64_t& out_tok) -> bool {
                    int32_t argmax_out = -1;
                    if (!engine_.step_tool_peek(in_tok, &argmax_out, need_logits)) {
                        return false;
                    }
                    if (!need_logits) {
                        out_tok = static_cast<int64_t>(argmax_out);
                        return true;
                    }
                    const float* lg = engine_.host_logits();
                    if (!lg) return false;
                    if (has_penalties) {
                        peek_gen_ids.push_back(in_tok);
                    }
                    if (base_greedy_fast_path) {
                        out_tok = static_cast<int64_t>(argmax_out);
                    } else {
                        const auto& hist_for_pen = has_penalties ? peek_gen_ids : res.gen_ids;
                        out_tok = static_cast<int64_t>(sample_logits(
                            lg, V, params, hist_for_pen, peek_rng, banned_tok, banned_tok2));
                    }
                    if (params.return_logprobs && step_idx >= 0 && step_idx < kMaxPersistentToolPeekTokens) {
                        peek_lp[step_idx] = compute_token_logprob_host(
                            lg, V, out_tok, params.top_logprobs,
                            [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
                        has_peek_lp[step_idx] = true;
                    }
                    if (deepconf_active && step_idx >= 0 && step_idx < kMaxPersistentToolPeekTokens &&
                        (!params.return_logprobs ||
                         params.top_logprobs < static_cast<int>(dc::kDeepConfMaxTopK))) {
                        DeepConfEntryLps dce = deepconf_lps_from_logits(lg, V, out_tok);
                        if (dce.k > 0) {
                            peek_dc[step_idx] = dce;
                            has_peek_dc[step_idx] = true;
                        }
                    }
                    return true;
                };
                ++persistent_ctrl.tool_peek_attempts;
                peek_res = execute_persistent_tool_peek(
                    engine_, tok_.think_close_id(), tok_.tool_calls_id(), max_ws_peek,
                    peek_step,
                    [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
                if (peek_res.outcome == PersistentToolPeekOutcome::BypassToolCall) {
                    bypassed_for_tool_call = true;
                    rng_state = peek_rng;
                    persistent_ctrl.cancel_pending_cue_for_tool_call();
                } else if (peek_res.outcome == PersistentToolPeekOutcome::NotAvailable ||
                           (peek_res.reason && std::strcmp(peek_res.reason, "ws_limit_exceeded") == 0)) {
                    ++persistent_ctrl.tool_peek_fallbacks;
                    std::fprintf(
                        stderr,
                        "[nemochonk][tool-peek] fallback rid=%llu reason=%s n_peek=%d tok0=%lld pos=%d ctx_rem=%d rem_out=%d\n",
                        static_cast<unsigned long long>(rid),
                        peek_res.reason ? peek_res.reason : "unknown",
                        peek_res.n_peek_tokens,
                        static_cast<long long>(peek_res.peek_tokens[0]),
                        engine_.current_seq_len(),
                        ctx_rem_now,
                        rem_out_now);
                    std::fflush(stderr);
                }
            }
            if (bypassed_for_tool_call) {
                live_exact_clear();
                invalidate_next_round_seed();
                if (!emit_one(next_tok)) break;
                has_pending_logprob = false;
                has_pending_dc_lp = false;
                next_tok = peek_res.peek_tokens[0];
                if (has_peek_lp[0]) {
                    pending_logprob = std::move(peek_lp[0]);
                    has_pending_logprob = true;
                }
                if (has_peek_dc[0]) {
                    pending_dc_token = peek_res.peek_tokens[0];
                    pending_dc_lp = peek_dc[0];
                    has_pending_dc_lp = true;
                }
                deferred_peek_head = 0;
                deferred_peek_count = 0;
                for (int k = 1; k < peek_res.n_engine_advanced && k < kMaxPersistentToolPeekTokens; ++k) {
                    const int slot_i = deferred_peek_count++;
                    deferred_peek_toks[slot_i] = peek_res.peek_tokens[k];
                    deferred_peek_has_lp[slot_i] = has_peek_lp[k];
                    if (has_peek_lp[k]) deferred_peek_lp[slot_i] = std::move(peek_lp[k]);
                    deferred_peek_has_dc[slot_i] = has_peek_dc[k];
                    if (has_peek_dc[k]) {
                        deferred_peek_dc_token[slot_i] = peek_res.peek_tokens[k];
                        deferred_peek_dc_lp[slot_i] = peek_dc[k];
                    }
                }
                continue;
            }
            live_exact_clear();
            const size_t gen_before = res.gen_ids.size();
            if (!persistent_ctrl.inject_cue(
                    engine_, next_tok, ctx_cap, eval_next_fn, emit_one, cue_cancel)) {
                record_synthetic_span(gen_before);
                req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                if (persistent_ctrl.stop_reason == "close_think" &&
                    !res.aborted && !res.console_aborted && !res.preempted && think_budget.in_think) {
                    think_budget.ensure_early_close_tokens(tok_);
                    const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                    const size_t fc_before = res.gen_ids.size();
                    persistent_ctrl.in_cue_injection = true;
                    const bool fc_ok = think_budget.force_close_early_replace_unemitted(
                        engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                    persistent_ctrl.in_cue_injection = false;
                    record_synthetic_span(fc_before);
                    req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - fc_before);
                    if (!fc_ok) break;
                    continue;
                }
                break;
            }
            record_synthetic_span(gen_before);
            think_loop_guard.reset();
            think_loop_guard.allow_tool_call_latch = false;
            think_tail.clear();
            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
            continue;
        }
        if (!emit_one(next_tok)) break;
        live_exact_clear();
        if (deferred_peek_count > 0) {
            const int slot_i = deferred_peek_head++;
            --deferred_peek_count;
            next_tok = deferred_peek_toks[slot_i];
            deferred_peek_toks[slot_i] = -1;
            if (deferred_peek_has_lp[slot_i]) {
                pending_logprob = std::move(deferred_peek_lp[slot_i]);
                has_pending_logprob = true;
                deferred_peek_has_lp[slot_i] = false;
            } else {
                has_pending_logprob = false;
            }
            if (deferred_peek_has_dc[slot_i]) {
                pending_dc_token = deferred_peek_dc_token[slot_i];
                pending_dc_lp = deferred_peek_dc_lp[slot_i];
                has_pending_dc_lp = true;
                deferred_peek_has_dc[slot_i] = false;
                deferred_peek_dc_token[slot_i] = -1;
            } else {
                has_pending_dc_lp = false;
            }
            if (deferred_peek_count == 0) deferred_peek_head = 0;
            continue;
        }
        // Wave-86 T4: Token 0 is already flushed on SSE; capture exact prompt-end DDR5 snapshot
        // (before [THINK] decode mutates cur_pos_) so next turn hits exact unaligned length.
        if (engine_.agentic_ttft_turbo_enabled() && !live_exact_reuse && !is_guest_run &&
            params.max_tokens > 1 && engine_.current_seq_len() > 0) {
            engine_.capture_hot_tail_snapshot();
        }

        if (think_loop_force_close && think_budget.in_think) {
            think_loop_force_close = false;
            res.recovered_loop = true;
            if (persistent_enabled) {
                persistent_ctrl.disable_for_turn("think_loop_recovered");
            }
            think_budget.ensure_early_close_tokens(tok_);
            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
            const size_t gen_before = res.gen_ids.size();
            persistent_ctrl.in_cue_injection = true;
            const bool fc_ok = think_budget.force_close_think_loop(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
            persistent_ctrl.in_cue_injection = false;
            record_synthetic_span(gen_before);
            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
            if (!fc_ok) {
                if (!res.aborted && !res.console_aborted && !res.preempted && !res.deepconf_pruned) {
                    res.finish_reason = "length";
                    res.loop_stop_reason = think_loop_reason;
                }
                break;
            }
            continue;
        }

        // W5-PersistV3: think-exit tracker. Shadow mode (lambda<=0 or missing required features)
        // never triggers. Active mode emits [/THINK] cleanly before evaluating (KV == Prompt + Stream).
        persist_v3_tracker.set_loop_veto(think_loop_force_close || think_loop_recovered);
        if (persist_v3_tracker.should_force_think_close() && think_budget.in_think) {
            persist_v3_tracker.mark_triggered();
            res.think_exit_triggered = true;
            const int64_t tc_id = tok_.think_close_id();
            if (tc_id >= 0) {
                const size_t gen_before = res.gen_ids.size();
                const std::vector<int64_t> tc_seq{tc_id};
                persistent_ctrl.in_cue_injection = true;
                const bool v3_ok = think_budget.force_close_after_emitted(
                    engine_, next_tok, ctx_cap, eval_next_fn, emit_one, tc_seq);
                persistent_ctrl.in_cue_injection = false;
                record_synthetic_span(gen_before);
                req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                if (!v3_ok) break;
                continue;
            }
        }

        // Wave-100 T2: Tri-Stage BP-CTC Stage B — Banach-Pinsker Counterfactual </think> Probe.
        // Default OFF (NEFON_PERSISTENT_BP_CTC=0). Reuses d_shared_big_ GDP snapshot (0 B VRAM).
        // Cross-patch precedence: defer when SPRT-Backtrack has armed a 1-step junction ban.
        if (bp_ctc_ctrl.should_probe(think_budget.in_think) &&
            !think_loop_force_close && !think_loop_recovered &&
            sprt_junction_ban_tok < 0 &&
            tok_.think_close_id() >= 0) {
            hf::nemochonk::bp_ctc::BpCtcProbeInput probe_in{};
            if (engine_.probe_think_close_counterfactual(tok_.think_close_id(), probe_in)) {
                bp_ctc_probes_run_.fetch_add(1, std::memory_order_relaxed);
                const auto bdec = bp_ctc_ctrl.observe_probe(probe_in);
                if (bdec.vetoed_contradiction) {
                    bp_ctc_vetoes_contradiction_.fetch_add(1, std::memory_order_relaxed);
                }
                if (bdec.trigger_early_close) {
                    bp_ctc_early_thinks_triggered_.fetch_add(1, std::memory_order_relaxed);
                    const uint64_t saved_est = hf::nemochonk::bp_ctc::estimate_bp_ctc_tokens_saved(
                        think_budget.used, think_budget.limit, std::max(0, max_new - emitted));
                    bp_ctc_tokens_saved_est_.fetch_add(saved_est, std::memory_order_relaxed);
                    res.think_exit_triggered = true;
                    think_budget.ensure_early_close_tokens(tok_);
                    const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                    const size_t gen_before = res.gen_ids.size();
                    persistent_ctrl.in_cue_injection = true;
                    const bool bp_ok = think_budget.force_close_early(
                        engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                    persistent_ctrl.in_cue_injection = false;
                    record_synthetic_span(gen_before);
                    req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                    if (!bp_ok) break;
                    continue;
                }
            }
        }

        if (persistent_enabled && persistent_ctrl.should_force_close_mid_think(think_budget.in_think)) {
            if (persistent_ctrl.stop_reason == "anti_loop") {
                res.recovered_loop = true;
                if (live_turn_seq > 0) {
                    live_monitor_.record_loop_guard(live_turn_seq, "think_anti_loop", {}, /*alert=*/true);
                }
            }
            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
            const size_t gen_before = res.gen_ids.size();
            persistent_ctrl.in_cue_injection = true;
            const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
            persistent_ctrl.in_cue_injection = false;
            record_synthetic_span(gen_before);
            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
            if (!fc_ok) break;
            continue;
        }

        if (persistent_enabled &&
            persistent_ctrl.clock_reminder_due(think_budget.in_think, last_think_piece)) {
            const std::string rem_txt = persistent_ctrl.peek_clock_reminder_text();
            const auto rem_ids = tok_.encode(rem_txt, /*add_bos=*/false, /*add_eos=*/false);
            const int need = static_cast<int>(rem_ids.size()) + std::max(64, persistent_ctrl.min_headroom);
            if (!rem_ids.empty() && (max_new - emitted) >= need) {
                persistent_ctrl.advance_clock_reminder();
                const size_t gen_before = res.gen_ids.size();
                const bool inj_ok = persistent_ctrl.inject_inline_after_emitted(
                    engine_, next_tok, ctx_cap, rem_ids, eval_next_fn, emit_one);
                record_synthetic_span(gen_before);
                req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                last_think_piece.clear();
                if (!inj_ok) break;
                think_loop_guard.reset();
                think_loop_guard.allow_tool_call_latch = false;
                think_tail.clear();
                continue;
            }
        }

        if (think_budget.due()) {
            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
            const size_t gen_before = res.gen_ids.size();
            const bool fc_ok = think_budget.force_close(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
            record_synthetic_span(gen_before);
            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
            if (!fc_ok) break;
            continue;
        }
        if (try_apply_close_think_override(
                active_ctl_, live_turn_seq, think_budget.in_think, persistent_enabled, persistent_ctrl)) {
            think_budget.ensure_early_close_tokens(tok_);
            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
            const size_t gen_before = res.gen_ids.size();
            const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
            record_synthetic_span(gen_before);
            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
            if (!fc_ok) break;
            continue;
        }

        if (force_tool.due()) {
            const size_t gen_before = res.gen_ids.size();
            const bool inj_ok = force_tool.inject(engine_, next_tok, ctx_cap, eval_next_fn, emit_one);
            record_synthetic_span(gen_before);
            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
            if (!inj_ok) break;
            continue;
        }

        if (rescue_after_think) {
            ++req_m1_steps;
            next_tok = eval_next_fn(next_tok, engine_.current_seq_len(), true);
            continue;
        }
        const bool step_ch_dsg = ch_dsg_enabled && !think_budget.in_think &&
            ch_dsg_eng.tracker().active_grounding_kind() != hf::nemochonk::ch_dsg::FieldGroundingKind::None;
        const bool step_grammar = rag.should_mask() || step_ch_dsg;
        // Wave-95 (Invention AD): fail-closed Mode-1 gate (0 behavior change when OFF, no grammar,
        // B > 1 batch/guest, persistent_mode, tree2, rwf, logprobs, DeepConf, or force_tool).
        const bool step_grammar_spec_pack_base =
            grammar_spec_pack_req && step_grammar && !step_ch_dsg && rag.can_speculate() &&
            !params.return_logprobs && !deepconf_active && !force_tool.active() &&
            !engine_.batch_slab_mode() && !engine_.in_guest_mode() &&
            !engine_dh16_tree2_enabled(engine_) &&
            (engine_.mtp_rwf_w() == 0.0f) &&
            !sd_persistent && !persistent_enabled;
        // Packet #18 (3D): inside the constrained body a drafted path is verified with one legal-token mask per row.
        const bool step_spec_grammar =
            step_grammar && !step_ch_dsg &&
            (spec_grammar_enabled() || step_grammar_spec_pack_base) &&
            rag.can_speculate() &&
            !params.return_logprobs && !deepconf_active;
        const bool step_nowait = nowait.active_now(think_budget.in_think, think_budget.used, think_budget.limit);
        const bool step_sprt_junction_ban = (sprt_junction_ban_tok >= 0 && sprt_junction_ban_tok < V);
        const bool step_greedy_fast = base_greedy_fast_path && !step_nowait && !step_grammar && !step_sprt_junction_ban;
        specdepth::SpecDepthDecision sd_dec{};
        auto count_specdepth_route = [&](specdepth::SpecDepthRoute r) noexcept {
            switch (r) {
                case specdepth::SpecDepthRoute::Easy_1x1_M4: specdepth_easy_rounds_.fetch_add(1, std::memory_order_relaxed); break;
                case specdepth::SpecDepthRoute::Med_3x1_M4:  specdepth_med_rounds_.fetch_add(1, std::memory_order_relaxed); break;
                case specdepth::SpecDepthRoute::Hard_3x2_M4: specdepth_hard_m4_rounds_.fetch_add(1, std::memory_order_relaxed); break;
                case specdepth::SpecDepthRoute::Hard_3x2_M1: specdepth_hard_m1_rounds_.fetch_add(1, std::memory_order_relaxed); break;
            }
        };

        const int pos = engine_.current_seq_len();
        const int rem_toks = max_new - emitted;
        const int think_headroom = (think_budget.in_think && think_budget.limit > 0)
            ? std::max(0, think_budget.limit - think_budget.used)
            : rem_toks;
        const int eng_vcap = engine_.verify_capacity();
        const int eng_chunk_cap = (engine_.max_chunk() > 0) ? (engine_.max_chunk() - 1) : kMaxSpecDraft;
        const int max_dk = std::min({
            kMaxSpecDraft,
            eng_vcap,
            eng_chunk_cap,
            ctx_cap - pos - 1,
            rem_toks - 1,
            think_headroom - 1});

        bool clm_residual_here = false;
        if (can_clm_residual && !step_sprt_junction_ban && history.size() >= kClmMinSuffixLen) {
            int32_t rctx[kClmMaxSuffixLen] = {};
            const size_t rlen = std::min<size_t>(kClmMaxSuffixLen, history.size());
            const size_t rbase = history.size() - rlen;
            for (size_t i = 0; i < rlen; ++i) rctx[i] = static_cast<int32_t>(history[rbase + i]);
            clm_residual_here = clm_->has_residual_candidate(
                rctx, rlen, params.clm_scope_id, think_budget.in_think, clm_denylist_);
        }

        bool ran_mtp_this_step = false;
        const int step_mtp_k_cap = adaptive_mtp_k_active
            ? std::min({eff_mtp_k, eff_verify_k, adaptive_mtp_ctrl.current_k()})
            : eff_mtp_k;
        using EngT = std::decay_t<decltype(engine_)>;
        const bool has_verify_row_logits = engine_has_verify_row_logits<EngT>();
        const bool deepconf_rows_wanted = params.return_logprobs || deepconf_active;
        const bool step_gpu_topk_lp_common =
            deepconf_rows_wanted &&
            !has_penalties &&
            params.logit_bias.empty() &&
            !step_grammar &&
            !step_nowait &&
            engine_gpu_topk_lp_enabled(engine_);
        const bool step_gpu_topk_lp = step_gpu_topk_lp_common &&
            (step_greedy_fast
                ? engine_verify_draft_supports_topk_logprobs<EngT>()
                : engine_verify_draft_sampled_supports_topk_logprobs<EngT>());
        const bool spec_logprobs_ok =
            !deepconf_rows_wanted ||
            step_gpu_topk_lp ||
            (has_verify_row_logits &&
             (step_greedy_fast ||
              (!step_grammar && !step_nowait && !has_penalties && params.logit_bias.empty() &&
               engine_verify_draft_sampled_supports_logits<EngT>())));
        // Wave-82 P0: draw round seed S_t lazily BEFORE draft_mtp so draft and verify share the
        // exact same Gumbel-Max field (NEFON_DICE_COUPLED_SEED=1; 0 restores legacy S_{t-1} != S_t).
        const int spec_requested_topk = params.return_logprobs
            ? std::clamp(params.top_logprobs, 1, kMaxTopLogprobs)
            : 0;
        const int spec_deepconf_topk = deepconf_active
            ? static_cast<int>(dc::kDeepConfMaxTopK) : 0;
        const int spec_verify_topk_lp = step_gpu_topk_lp
            ? std::max(spec_requested_topk, spec_deepconf_topk)
            : 0;
        bool has_round_sp = false;
        NemoChonkSampleParams round_sp{};
        auto ensure_round_sp = [&]() -> const NemoChonkSampleParams& {
            if (!has_round_sp) {
                round_sp = make_sample_params(think_budget.in_think, think_budget.used, think_budget.limit);
                has_round_sp = true;
            }
            return round_sp;
        };
        auto draft_mtp_coupled = [&](int64_t lt, int p, int mk, int32_t* buf) -> int {
            if (step_nowait) {
                engine_set_step_nowait_bias(engine_, ensure_round_sp());
            } else {
                engine_clear_step_nowait_bias(engine_);
            }
            if (!step_greedy_fast && engine_dice_coupled_seed_enabled(engine_)) {
                engine_prepare_dice_round(engine_, ensure_round_sp(), /*allow_dice=*/(spec_verify_topk_lp <= 0));
            }
            return engine_draft_mtp(engine_, lt, p, mk, buf);
        };
        // Wave-98 T1: Live outer HSR macro-draft/verify loop (100% TVD=0, fail-closed on any
        // ineligible mode, pre-spill, SpecSplice-K12, Grammar Spec-Pack, batch_slab_mode,
        // return_logprobs, ag_hybrid_sequence_tainted, or K_1* < 4).
        if (resolve_hsr_round_eligible(
                engine_.hsr_eligible(),
                params.return_logprobs,
                params.top_logprobs,
                specsplice_k12_req,
                grammar_spec_pack_req,
                engine_.batch_slab_mode(),
                engine_.in_guest_mode(),
                step_grammar || step_spec_grammar || step_grammar_spec_pack_base || step_ch_dsg,
                deepconf_active,
                force_tool.active(),
                clm_residual_here,
                has_penalties || !params.logit_bias.empty(),
                persistent_enabled || sd_persistent || step_nowait || step_sprt_junction_ban,
                think_loop_force_close || think_budget.due()) &&
            early_exit.entropy_think_exit <= 0.0f &&
            eng_vcap >= hf::nemochonk::hsr::kMinK1 &&
            eng_chunk_cap >= hf::nemochonk::hsr::kMinK1 &&
            rem_toks > hf::nemochonk::hsr::kMinK1 &&
            (ctx_cap - pos) > hf::nemochonk::hsr::kMinK1) {
            auto& hsr_ctrl = engine_.hsr_controller();
            if (hsr_ctrl.t_scan_ema_ms() <= 0.0) {
                hsr_ctrl.seed_timings(engine_.hsr_estimated_t_scan_ms());
            }
            struct EngineHsrOps {
                std::decay_t<decltype(engine_)>& eng;
                bool greedy;
                NemoChonkSampleParams base_sp;
                bool snapshot_gdp(int max_draft_m) noexcept {
                    return eng.hsr_snapshot_gdp_to_shared_big(max_draft_m);
                }
                bool set_vram_only(bool on) noexcept {
                    return eng.set_hsr_vram_only_dsa_mode(on);
                }
                void on_apsc_begin_round(int32_t pos_start, int max_drafts) noexcept {
                    if (eng.hsr_apsc_pipeline_enabled()) {
                        (void)eng.apsc_begin_round(pos_start, max_drafts);
                    }
                }
                bool on_apsc_draft_step(int step_idx) noexcept {
                    return eng.hsr_apsc_pipeline_enabled() ? eng.apsc_on_draft_step(step_idx) : false;
                }
                void on_apsc_flush_drafts(int drafted_count, double draft_ms) noexcept {
                    if (eng.hsr_apsc_pipeline_enabled()) {
                        eng.apsc_flush_drafts(drafted_count, draft_ms);
                    }
                }
                void on_apsc_end_round() noexcept {
                    if (eng.hsr_apsc_pipeline_enabled()) {
                        eng.apsc_end_round();
                    }
                }
                int64_t draft_step(
                    int64_t in_tok, int32_t p, float /*temp*/, uint64_t step_seed,
                    int /*step_idx*/, float& out_prob, const float*& out_q, int& out_q_dim)
                {
                    int64_t d_tok = 0;
                    if (greedy) {
                        d_tok = static_cast<int64_t>(eng.eval_step(in_tok, p, /*return_logits=*/false));
                    } else {
                        NemoChonkSampleParams sp_j = base_sp;
                        sp_j.rng_seed = step_seed;
                        d_tok = static_cast<int64_t>(eng.eval_step_sampled(in_tok, p, sp_j, /*top_logprobs=*/0));
                    }
                    out_prob = eng.last_logits_top1_prob();
                    if (!eng.hsr_last_draft_query(out_q, out_q_dim)) {
                        out_q = nullptr;
                        out_q_dim = 0;
                    }
                    return d_tok;
                }
                bool restore_gdp_and_rewind(int32_t /*pos_start*/) noexcept {
                    return eng.hsr_restore_gdp_from_shared_big();
                }
                bool verify_chunk(
                    int64_t pending_tok, const int64_t* drafts, int chunk_k,
                    float /*temp*/, uint64_t verify_round_seed, const uint64_t* /*step_seeds*/,
                    int step_offset, int& out_accepted, int64_t& out_next_tok)
                {
                    // W99-Carbon-2 P1-2: mix step_offset into sp_v.rng_seed via chunk-aligned seed
                    // derivation so draft_step(j, m=0) and verify_chunk(step_offset, r = j - step_offset)
                    // evaluate bit-identical sampler_hash_gumbel keys with zero cross-chunk seed reuse.
                    const uint64_t chunk_seed =
                        hf::nemochonk::hsr::hsr_derive_chunk_round_seed(verify_round_seed, step_offset);
                    if (chunk_k <= 0 || drafts == nullptr) {
                        if (greedy) {
                            out_next_tok = static_cast<int64_t>(
                                eng.eval_step(pending_tok, eng.current_seq_len(), /*return_logits=*/false));
                        } else {
                            NemoChonkSampleParams sp_v = base_sp;
                            sp_v.rng_seed = chunk_seed;
                            out_next_tok = static_cast<int64_t>(
                                eng.eval_step_sampled(pending_tok, eng.current_seq_len(), sp_v, /*top_logprobs=*/0));
                        }
                        out_accepted = 0;
                        return true;
                    }
                    if (greedy) {
                        const auto vr = eng.verify_draft_tokens(
                            pending_tok, drafts, chunk_k, /*return_logits=*/false, /*top_logprobs=*/0);
                        out_accepted = vr.accepted;
                        out_next_tok = vr.next_token;
                    } else {
                        NemoChonkSampleParams sp_v = base_sp;
                        sp_v.rng_seed = chunk_seed;
                        const auto vr = eng.verify_draft_tokens_sampled(
                            pending_tok, drafts, chunk_k, sp_v, /*return_logits=*/false, /*top_logprobs=*/0);
                        out_accepted = vr.accepted;
                        out_next_tok = vr.next_token;
                    }
                    return true;
                }
                double now_ms() const noexcept {
                    using clock = std::chrono::steady_clock;
                    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
                }
            } hsr_ops{engine_, step_greedy_fast, step_greedy_fast ? NemoChonkSampleParams{} : ensure_round_sp()};

            invalidate_next_round_seed();
            hf::nemochonk::hsr::HsrRoundRequest hreq{};
            hreq.pending_token = next_tok;
            hreq.pos_start = pos;
            hreq.post_spill = engine_.hot_vram_tier_spilled();
            hreq.max_emit = std::min(rem_toks, ctx_cap - pos);
            hreq.think_headroom = (think_budget.in_think && think_budget.limit > 0)
                ? std::max(0, think_budget.limit - think_budget.used)
                : -1;
            hreq.max_verify_k = std::min(eng_vcap, eng_chunk_cap);
            hreq.single_pass_only = true;
            hreq.temperature = step_greedy_fast ? 0.0f : params.temperature;
            hreq.drift_tau = hsr_ctrl.config().drift_tau;
            hreq.rng_state = &rng_state;
            hreq.is_stop_or_eos = [&](int64_t t) noexcept -> bool {
                return is_barrier_stop(t) ||
                       (tok_.eos_token_id() >= 0 && t == tok_.eos_token_id()) ||
                       (tok_.think_open_id() >= 0 && t == tok_.think_open_id()) ||
                       (tok_.think_close_id() >= 0 && t == tok_.think_close_id());
            };
            hreq.cancel_check = check_persistent_cancel;

            const auto hres = hf::nemochonk::hsr::run_hsr_macro_round(hsr_ctrl, hsr_ops, hreq);
            if (hres.cancelled) {
                break;
            }
            if (hres.restore_failed || hres.verify_failed) {
                res.aborted = true;
                res.finish_reason = "stop";
                break;
            }
            if (hres.engaged) {
                auto rollback_hsr_to = [&](int keep_drafts) {
                    if (!engine_.rollback_last_verify(keep_drafts)) {
                        engine_.truncate_to(pos + 1 + keep_drafts);
                    }
                };
                bool done = false;
                bool mid_burst_stop = false;
                bool think_loop_mid_close = false;
                bool reeval_boundary_m1 = false;
                int consumed = 0;
                for (int i = 0; i < hres.accepted_count; ++i) {
                    const int64_t acc_tok = hres.accepted_tokens[static_cast<size_t>(i)];
                    const bool was_grammar_off = !rag.should_mask();
                    if (!emit_one(acc_tok)) {
                        done = true;
                        break;
                    }
                    ++consumed;
                    if (think_loop_force_close && think_budget.in_think) {
                        rollback_hsr_to(std::max(0, consumed - 1));
                        next_tok = acc_tok;
                        think_loop_mid_close = true;
                        mid_burst_stop = true;
                        break;
                    }
                    const bool grammar_just_turned_on = (was_grammar_off && rag.should_mask());
                    if (think_budget.due() || force_tool.due() || grammar_just_turned_on || rescue_after_think) {
                        rollback_hsr_to(std::max(0, consumed - 1));
                        next_tok = acc_tok;
                        reeval_boundary_m1 = (!think_budget.due() && !force_tool.due());
                        mid_burst_stop = true;
                        break;
                    }
                }
                ++req_spec_steps;
                req_spec_verified += static_cast<uint64_t>(hres.drafted_count);
                req_spec_accepted += static_cast<uint64_t>(hres.accepted_count);
                req_spec_consumed += static_cast<uint64_t>(consumed);
                total_spec_steps_.fetch_add(1, std::memory_order_relaxed);
                total_spec_verified_.fetch_add(static_cast<uint64_t>(hres.drafted_count), std::memory_order_relaxed);
                total_spec_accepted_.fetch_add(static_cast<uint64_t>(consumed), std::memory_order_relaxed);
                if (live_turn_seq > 0) {
                    live_batch.push_spec(static_cast<size_t>(hres.drafted_count), static_cast<size_t>(consumed));
                }
                if (agspec_live && consumed > 0) {
                    engine_.agspec_ingest_tokens(hres.accepted_tokens.data(), consumed);
                }
                if (done) {
                    const int target_len = pos + 1 + consumed;
                    if (engine_.current_seq_len() > target_len) {
                        rollback_hsr_to(consumed);
                    }
                    break;
                }
                if (mid_burst_stop) {
                    if (think_loop_mid_close) {
                        think_loop_force_close = false;
                        res.recovered_loop = true;
                        think_budget.ensure_early_close_tokens(tok_);
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_think_loop(
                            engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            if (!res.aborted && !res.console_aborted && !res.preempted && !res.deepconf_pruned) {
                                res.finish_reason = "length";
                                res.loop_stop_reason = think_loop_reason;
                            }
                            break;
                        }
                    } else if (think_budget.due()) {
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        const bool fc_ok = think_budget.force_close(
                            engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) break;
                    } else if (force_tool.due()) {
                        const size_t gen_before = res.gen_ids.size();
                        const bool inj_ok = force_tool.inject(
                            engine_, next_tok, ctx_cap, eval_next_fn, emit_one);
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!inj_ok) break;
                    } else if (reeval_boundary_m1) {
                        const int bpos = engine_.current_seq_len();
                        ++req_m1_steps;
                        if (rescue_after_think) {
                            next_tok = eval_next_fn(next_tok, bpos, true);
                        } else if (rag.should_mask()) {
                            (void)engine_.eval_step(static_cast<int32_t>(next_tok), bpos, /*return_logits=*/true);
                            next_tok = sample_grammar_step(rag.current_mask(), /*allow_forced=*/true);
                        } else if (step_greedy_fast) {
                            next_tok = static_cast<int64_t>(engine_.eval_step(static_cast<int32_t>(next_tok), bpos, false));
                        } else {
                            next_tok = static_cast<int64_t>(engine_.eval_step_sampled(
                                next_tok, bpos, ensure_round_sp(), 0));
                        }
                    }
                    continue;
                }
                next_tok = hres.next_token;
                continue;
            }
        }

        if (!force_tool.active() && !step_sprt_junction_ban && (!step_grammar || step_spec_grammar) && !clm_residual_here &&
            spec_logprobs_ok &&
            max_dk >= 1 && (can_mtp || can_ngram || can_gaad || can_clm_spec)) {
            int32_t draft_buf[kMaxSpecDraft] = {};
            int dk = 0;
            bool used_gaad = false;
            bool agspec_draft_used = false;   // Wave-60A: the verified draft started with the AGSPEC proposal
            int agspec_drafted = 0;           // ... for this many tokens (TLAR observe window)
            bool clm_draft_used = false;
            bool used_hybrid_ext = false;
            int mtp_pre_ext_dk = 0;
            DraftSource chosen_src = DraftSource::None;
            bool chosen_is_probe = false;
            double chosen_draft_ms = 0.0;
            bool gsp_used_this_step = false;
            int gsp_n_forced = 0;
            int gsp_n_free = 0;
            bool specsplice_used_this_step = false;
            bool specsplice_clamped_step = false;
            specsplice_k12::SpecSplicePlan specsplice_plan_step{};
            bool bp1s_real_exec_used_this_step = false;
            hf::nemochonk::bp1s::Bp1sRealExecPlan bp1s_real_exec_plan_step{};
            int32_t clm_last_suffix[kClmSpecMaxSuffixLen] = {};
            size_t clm_last_suffix_len = 0;
            uint8_t clm_last_scope = params.clm_scope_id;

            if (can_ngram) {
                suffix_idx.sync(history);
                if (sam_branch_enabled) token_sam.sync(history);
            }
            const int n_hist = static_cast<int>(history.size());
            const int tail_n = std::min(PromptSuffixIndex::kMaxMatchLen, n_hist);
            const int64_t* tail_ptr = (tail_n > 0) ? (history.data() + (n_hist - tail_n)) : nullptr;

            // Wave-108 D: Real piggybacked BP-1S M<=16 TVD=0 execution (opt-in NEFON_BP1S_REAL_EXEC=1).
            // Collects contiguous BP-3-safe speculative tokens from grammar forced runs or SpecSplice/
            // SAM/Suffix/CLM copy chains up to N_skip in [bp1s_min_skip, min(max_verify_m_cap-1, 12)],
            // appends up to M_unc trailing MTP drafts inside max_verify_m_cap() <= 16, and verifies ALL
            // rows in ONE single forward_verify call (0 B extra VRAM, exact rollback on any mismatch).
            if (bp1s_cfg.real_exec_enabled && bp1s_guard.has_value() && !think_budget.in_think &&
                !step_ch_dsg && !params.return_logprobs && !deepconf_active &&
                !engine_.batch_slab_mode() && !engine_.in_guest_mode() &&
                !engine_.hsr_vram_only_dsa_mode() &&
                (!step_grammar || (step_spec_grammar && engine_.can_verify_masked(1)))) {
                hf::nemochonk::bp1s::Bp1sRealExecBounds re_bounds{};
                re_bounds.verify_capacity = eng_vcap;
                re_bounds.verify_buf_rows = engine_max_verify_m_cap(engine_);
                re_bounds.max_chunk_k = eng_chunk_cap;
                re_bounds.headroom_k = std::min({ctx_cap - pos - 1, rem_toks - 1, think_headroom - 1});
                re_bounds.min_skip = bp1s_min_skip_;
                re_bounds.max_skip_cap = hf::nemochonk::bp1s::kRealExecDefaultMaxSkip;
                re_bounds.max_m_unc = hf::nemochonk::bp1s::kDefaultMUnc;
                re_bounds.deltalog_or_rollback_ok =
                    !engine_.batch_slab_mode() && !engine_.in_guest_mode() &&
                    (!step_grammar || engine_.can_verify_masked(1));
                const int re_max_k = re_bounds.max_draft_k_cap();
                const int re_cand_cap = std::min({
                    re_max_k, hf::nemochonk::bp1s::kRealExecDefaultMaxSkip, kMaxSpecDraft});
                if (re_cand_cap >= bp1s_min_skip_) {
                    std::array<int32_t, kMaxSpecDraft> re_ids{};
                    int re_cand_n = 0;
                    auto re_src = hf::nemochonk::bp1s::Bp1sSkipSource::None;
                    const auto re_is_barrier = [&](int64_t tid) noexcept -> bool {
                        return is_barrier_stop(tid) ||
                               (tok_.think_open_id() >= 0 && tid == tok_.think_open_id()) ||
                               (tok_.think_close_id() >= 0 && tid == tok_.think_close_id()) ||
                               (tok_.eos_token_id() >= 0 && tid == tok_.eos_token_id());
                    };
                    if (step_spec_grammar && engine_.can_verify_masked(1)) {
                        const auto g_run = rag.collect_forced_run(
                            re_cand_cap, V, banned_tok, banned_tok2, engine_.mask_reserved_992_995(),
                            re_is_barrier, gsp_mask_scratch);
                        if (g_run.n_forced >= bp1s_min_skip_) {
                            re_cand_n = std::min(g_run.n_forced, re_cand_cap);
                            for (int i = 0; i < re_cand_n; ++i) {
                                re_ids[static_cast<size_t>(i)] = g_run.tokens[static_cast<size_t>(i)];
                            }
                            re_src = hf::nemochonk::bp1s::Bp1sSkipSource::GrammarForced;
                        }
                    }
                    if (re_cand_n < bp1s_min_skip_ && specsplice_table) {
                        specsplice_table->sync(history);
                        int32_t ss_tmp[specsplice_k12::kMaxMaxKEnv] = {};
                        int ss_anchor = 0;
                        const int ss_cap = std::min(re_cand_cap, static_cast<int>(specsplice_k12::kMaxMaxKEnv));
                        int ss_k = specsplice_table->query_longest_continuation(
                            history.data(), history.size(),
                            specsplice_k12::kAnchorMinN, specsplice_k12::kAnchorMaxN,
                            ss_cap, ss_tmp, &ss_anchor);
                        ss_k = trim_draft_barrier(ss_tmp, ss_k);
                        if (step_spec_grammar && ss_k > 0) {
                            ss_k = rag.legal_draft_prefix(ss_tmp, ss_k);
                        }
                        if (ss_k >= bp1s_min_skip_) {
                            re_cand_n = std::min(ss_k, re_cand_cap);
                            for (int i = 0; i < re_cand_n; ++i) re_ids[static_cast<size_t>(i)] = ss_tmp[i];
                            re_src = hf::nemochonk::bp1s::Bp1sSkipSource::SpecSplice;
                        }
                    }
                    if (re_cand_n < bp1s_min_skip_ && can_ngram && tail_n >= 3) {
                        int32_t ng_tmp[kMaxSpecDraft] = {};
                        int ng_ml = 0;
                        int ng_k = suffix_idx.query_source(history, re_cand_cap, ng_tmp, &ng_ml);
                        if (ng_k < bp1s_min_skip_) {
                            ng_k = suffix_idx.query_tail(
                                history, tail_ptr, tail_n, n_hist - 1, re_cand_cap, ng_tmp, /*min_ng=*/3, &ng_ml);
                        }
                        if (sam_branch_enabled) {
                            int32_t sam_tmp[kMaxSpecDraft] = {};
                            int sam_ml = 0;
                            const int sam_k = token_sam.query_continuation_i64(
                                history.data(), history.size(), /*min_match_len=*/4,
                                re_cand_cap, sam_tmp, &sam_ml);
                            if (sam_k >= bp1s_min_skip_ && sam_ml >= std::max(4, ng_ml)) {
                                std::memcpy(ng_tmp, sam_tmp, static_cast<size_t>(sam_k) * sizeof(int32_t));
                                ng_k = sam_k;
                            }
                        }
                        ng_k = trim_draft_barrier(ng_tmp, ng_k);
                        if (step_spec_grammar && ng_k > 0) {
                            ng_k = rag.legal_draft_prefix(ng_tmp, ng_k);
                        }
                        if (ng_k >= bp1s_min_skip_) {
                            re_cand_n = std::min(ng_k, re_cand_cap);
                            for (int i = 0; i < re_cand_n; ++i) re_ids[static_cast<size_t>(i)] = ng_tmp[i];
                            re_src = hf::nemochonk::bp1s::Bp1sSkipSource::SuffixOrSam;
                        }
                    }
                    if (re_cand_n < bp1s_min_skip_ && can_clm_spec &&
                        n_hist >= static_cast<int>(kClmSpecMinSuffixLen)) {
                        int32_t clm_ctx[kClmSpecMaxSuffixLen] = {};
                        const size_t c_len = std::min<size_t>(kClmSpecMaxSuffixLen, static_cast<size_t>(n_hist));
                        const size_t c_base = static_cast<size_t>(n_hist) - c_len;
                        for (size_t i = 0; i < c_len; ++i) {
                            clm_ctx[i] = static_cast<int32_t>(history[c_base + i]);
                        }
                        int32_t clm_tmp[kMaxSpecDraft] = {};
                        int clm_k = 0;
                        size_t clm_ml = 0;
                        uint8_t clm_sc = params.clm_scope_id;
                        const int clm_cap = std::min(re_cand_cap, static_cast<int>(kClmMaxSpecLen));
                        if (clm_->query_suffix_draft(
                                clm_ctx, c_len, params.clm_scope_id, clm_cap,
                                clm_tmp, clm_k, /*min_accept_rate=*/0.55f, &clm_ml, &clm_sc) &&
                            clm_k >= bp1s_min_skip_ && clm_ml >= kClmSpecMinSuffixLen && clm_ml <= c_len) {
                            clm_k = trim_draft_barrier(clm_tmp, clm_k);
                            if (step_spec_grammar && clm_k > 0) {
                                clm_k = rag.legal_draft_prefix(clm_tmp, clm_k);
                            }
                            if (clm_k >= bp1s_min_skip_) {
                                re_cand_n = std::min(clm_k, re_cand_cap);
                                for (int i = 0; i < re_cand_n; ++i) re_ids[static_cast<size_t>(i)] = clm_tmp[i];
                                re_src = hf::nemochonk::bp1s::Bp1sSkipSource::Clm;
                            }
                        }
                    }
                    if (re_cand_n >= bp1s_min_skip_ && re_src != hf::nemochonk::bp1s::Bp1sSkipSource::None) {
                        std::array<std::string, kMaxSpecDraft> re_strs{};
                        std::array<std::string_view, kMaxSpecDraft> re_views{};
                        std::array<bool, kMaxSpecDraft> re_copied{};
                        const size_t copy_win = std::min<size_t>(history.size(), 512u);
                        const size_t copy_base = history.size() - copy_win;
                        for (int bi = 0; bi < re_cand_n; ++bi) {
                            const int32_t tid = re_ids[static_cast<size_t>(bi)];
                            re_strs[static_cast<size_t>(bi)] = tok_.decode_one(tid, false);
                            re_views[static_cast<size_t>(bi)] = re_strs[static_cast<size_t>(bi)];
                            bool seen_in_ctx = false;
                            const int32_t prev_t = (bi > 0) ? re_ids[static_cast<size_t>(bi - 1)]
                                : (history.empty() ? -1 : static_cast<int32_t>(history.back()));
                            const int32_t next_t = (bi + 1 < re_cand_n) ? re_ids[static_cast<size_t>(bi + 1)] : -1;
                            for (size_t hi = copy_base; hi < history.size(); ++hi) {
                                if (history[hi] != static_cast<int64_t>(tid)) continue;
                                if ((hi > 0 && prev_t >= 0 && history[hi - 1] == static_cast<int64_t>(prev_t)) ||
                                    (hi + 1 < history.size() && next_t >= 0 && history[hi + 1] == static_cast<int64_t>(next_t))) {
                                    seen_in_ctx = true;
                                    break;
                                }
                            }
                            re_copied[static_cast<size_t>(bi)] = seen_in_ctx;
                        }
                        bp1s_ctrl.set_in_think(think_budget.in_think);
                        bp1s_real_exec_plan_step = bp1s_ctrl.plan_real_exec_skip(
                            re_bounds, re_src, think_budget.in_think,
                            std::span<const int32_t>(re_ids.data(), static_cast<size_t>(re_cand_n)),
                            std::span<const std::string_view>(re_views.data(), static_cast<size_t>(re_cand_n)),
                            std::span<const bool>(re_copied.data(), static_cast<size_t>(re_cand_n)),
                            /*lookahead_after_span=*/std::string_view{},
                            &(*bp1s_guard));
                        if (bp1s_real_exec_plan_step.bp3_vetoes > 0u) {
                            bp1s_bp3_bpe_vetoes_.fetch_add(
                                bp1s_real_exec_plan_step.bp3_vetoes, std::memory_order_relaxed);
                        }
                        if (bp1s_real_exec_plan_step.active) {
                            const int unc_budget = std::min(
                                re_bounds.max_m_unc,
                                std::max(0, re_max_k - bp1s_real_exec_plan_step.l_skip));
                            if (unc_budget > 0 && can_mtp && (!adaptive_mtp_k_active || step_mtp_k_cap >= 1)) {
                                int32_t mtp_buf[kMaxSpecDraft] = {};
                                const int mtp_req = std::min(
                                    max_dk, bp1s_real_exec_plan_step.l_skip + unc_budget);
                                const int mtp_n = draft_mtp_coupled(next_tok, pos, mtp_req, mtp_buf);
                                bool prefix_match = (mtp_n > bp1s_real_exec_plan_step.l_skip);
                                for (int i = 0; i < bp1s_real_exec_plan_step.l_skip && prefix_match; ++i) {
                                    prefix_match =
                                        (mtp_buf[i] == bp1s_real_exec_plan_step.draft_tokens[static_cast<size_t>(i)]);
                                }
                                if (prefix_match) {
                                    int end_k = trim_draft_barrier(mtp_buf, std::min(mtp_n, mtp_req));
                                    if (step_spec_grammar && end_k > bp1s_real_exec_plan_step.l_skip) {
                                        end_k = std::max(
                                            bp1s_real_exec_plan_step.l_skip,
                                            rag.legal_draft_prefix(mtp_buf, end_k));
                                    }
                                    const int tail_n_ok = end_k - bp1s_real_exec_plan_step.l_skip;
                                    if (tail_n_ok > 0) {
                                        (void)bp1s_ctrl.append_real_exec_tail(
                                            bp1s_real_exec_plan_step, re_bounds,
                                            std::span<const int32_t>(
                                                mtp_buf + bp1s_real_exec_plan_step.l_skip,
                                                static_cast<size_t>(tail_n_ok)));
                                    }
                                }
                            }
                            const int re_dk = bp1s_real_exec_plan_step.total_k;
                            if (re_dk >= bp1s_min_skip_ && re_dk <= max_dk &&
                                (!step_spec_grammar || engine_.can_verify_masked(re_dk))) {
                                for (int i = 0; i < re_dk; ++i) {
                                    draft_buf[i] = bp1s_real_exec_plan_step.draft_tokens[static_cast<size_t>(i)];
                                }
                                dk = re_dk;
                                bp1s_real_exec_used_this_step = true;
                                chosen_src = DraftSource::None;  // Keep EVICT MTP EMA isolated.
                                if (re_src == hf::nemochonk::bp1s::Bp1sSkipSource::GrammarForced) {
                                    gsp_used_this_step = true;
                                    gsp_n_forced = bp1s_real_exec_plan_step.l_skip;
                                    gsp_n_free = bp1s_real_exec_plan_step.m_unc;
                                }
                            } else {
                                bp1s_real_exec_plan_step.active = false;
                            }
                        }
                    }
                }
            }

            // Wave-95 (Invention AD): inspect grammar state BEFORE draft_mtp / EVICT.
            // Consecutive strictly H=0 forced tokens are packed directly at 0.00 ms, skipping MTP
            // draft calls when the M=4 window is full or Theorem AD4 selects early_flush.
            if (!bp1s_real_exec_used_this_step && step_grammar_spec_pack_base && engine_.can_verify_masked(1)) {
                const int gsp_budget = std::min({
                    max_dk,
                    eff_verify_k,
                    static_cast<int>(::nemochonk::grammar_spec::kVerifyK)});
                const auto gsp_is_barrier = [&](int64_t tid) noexcept -> bool {
                    return is_barrier_stop(tid) ||
                           (tok_.think_open_id() >= 0 && tid == tok_.think_open_id()) ||
                           (tok_.think_close_id() >= 0 && tid == tok_.think_close_id()) ||
                           (tok_.eos_token_id() >= 0 && tid == tok_.eos_token_id());
                };
                const auto gsp_run = rag.collect_forced_run(
                    gsp_budget, V, banned_tok, banned_tok2, engine_.mask_reserved_992_995(),
                    gsp_is_barrier, gsp_mask_scratch);
                if (gsp_run.n_forced > 0) {
                    const auto gsp_cfg = ::nemochonk::grammar_spec::make_default_m4_zero_graph_config(
                        /*use_v4_verify=*/false);
                    const auto gsp_dec = gsp_cfg.plan_grammar_verify_step(
                        static_cast<uint32_t>(gsp_run.n_forced), gsp_alpha_ema);
                    const int n_f = std::min({
                        static_cast<int>(gsp_dec.n_forced), gsp_run.n_forced, gsp_budget});
                    for (int i = 0; i < n_f; ++i) {
                        draft_buf[i] = gsp_run.tokens[static_cast<size_t>(i)];
                    }
                    dk = n_f;
                    const bool skip_mtp =
                        gsp_dec.early_flush || gsp_dec.n_mtp_draft == 0u || n_f >= gsp_budget;
                    bool gsp_skipped_mtp_this_step = false;
                    bool gsp_early_flush_this_step = false;
                    if (skip_mtp) {
                        // On early_flush (M=4, valid=2..3), dk = n_f runs exact M = valid_batch_tokens()
                        // so 0 unmasked pad slots ever enter 32L GDP-H3 or 8L NoPE-DSA.
                        gsp_early_flush_this_step = gsp_dec.early_flush;
                        gsp_skipped_mtp_this_step = true;
                    } else {
                        const int n_rem = std::min(
                            static_cast<int>(gsp_dec.n_mtp_draft), gsp_budget - n_f);
                        const int target_k = n_f + n_rem;
                        if (can_ngram && n_rem > 0 && n_hist >= 3) {
                            int64_t vtail[12];
                            int vn = 0;
                            const int keep_h = std::min(6, n_hist);
                            for (int i = n_hist - keep_h; i < n_hist; ++i) {
                                vtail[vn++] = history[static_cast<size_t>(i)];
                            }
                            for (int i = 0; i < n_f && vn < 12; ++i) {
                                vtail[vn++] = static_cast<int64_t>(draft_buf[i]);
                            }
                            const int extra_k = suffix_idx.query_tail(
                                history, vtail, vn, n_hist - 1, n_rem, draft_buf + n_f, /*min_ng=*/3);
                            if (extra_k > 0) {
                                const int trimmed = trim_draft_barrier(draft_buf, n_f + extra_k);
                                dk = std::max(n_f, rag.legal_draft_prefix(draft_buf, trimmed));
                            }
                        }
                        if (dk < target_k && can_mtp && (!adaptive_mtp_k_active || step_mtp_k_cap >= 1)) {
                            int32_t mtp_buf[kMaxSpecDraft] = {};
                            const int mtp_req = std::min(max_dk, target_k);
                            ran_mtp_this_step = true;
                            const int mtp_n = draft_mtp_coupled(next_tok, pos, mtp_req, mtp_buf);
                            bool prefix_match = (mtp_n > n_f);
                            for (int i = 0; i < n_f && prefix_match; ++i) {
                                prefix_match = (mtp_buf[i] == draft_buf[i]);
                            }
                            if (prefix_match) {
                                const int take_end = std::min(mtp_n, target_k);
                                const int trimmed = trim_draft_barrier(mtp_buf, take_end);
                                const int cand_dk = std::max(n_f, rag.legal_draft_prefix(mtp_buf, trimmed));
                                if (cand_dk > dk) {
                                    for (int i = n_f; i < cand_dk; ++i) {
                                        draft_buf[i] = mtp_buf[i];
                                    }
                                    dk = cand_dk;
                                }
                            }
                        } else {
                            gsp_skipped_mtp_this_step = true;
                        }
                    }
                    if (engine_.can_verify_masked(dk)) {
                        gsp_used_this_step = (dk >= 1);
                        gsp_n_forced = gsp_used_this_step ? std::min(n_f, dk) : 0;
                        gsp_n_free = gsp_used_this_step ? (dk - gsp_n_forced) : 0;
                        if (gsp_used_this_step && gsp_early_flush_this_step) ++req_gsp_early_flushes;
                        if (gsp_used_this_step && gsp_skipped_mtp_this_step) ++req_gsp_skipped_mtp_steps;
                    } else {
                        dk = 0;
                    }
                }
            }

            if (gsp_used_this_step || bp1s_real_exec_used_this_step) {
                // Forced-packed (and optional AD4-spliced) draft is ready; skip EVICT/MTP completely.
                // W108-Opus guardrail: a BP-1S real-exec SpecSplice/Suffix/SAM/CLM draft is final too --
                // without this the EVICT planner / legacy path silently overwrote draft_buf/dk while
                // bp1s_real_exec_used_this_step stayed true (SpecDepth bypassed, double MTP draft, bogus
                // real_exec_* / rollback telemetry on a draft BP-1S never planned).
            } else if (use_evict_planner) {
                // C2: Query BOTH suffix AND .clm candidates, then compare all sources (including MTP,
                // GAAD, and k=0 pure M=1) using CostBasedDraftPlanner before launching GPU draft work.
                int32_t suf_buf[kMaxSpecDraft] = {};
                int suf_dk = 0;
                int suf_matched_len = 0;
                bool suf_from_sticky = false;
                bool suf_from_sam = false;
                DraftSource suf_src = DraftSource::None;
                if (can_ngram && max_dk >= 2 && tail_n >= 3) {
                    const int min_ng = (tail_n >= 4) ? 3 : 3;
                    suf_dk = suffix_idx.query_source(
                        history, std::min(max_dk, eff_verify_k), suf_buf, &suf_matched_len);
                    if (suf_dk > 0) {
                        suf_from_sticky = true;
                    } else {
                        suf_dk = suffix_idx.query_tail(
                            history, tail_ptr, tail_n, n_hist - 1, std::min(max_dk, eff_verify_k),
                            suf_buf, min_ng, &suf_matched_len);
                    }
                    if (sam_branch_enabled) {
                        int32_t sam_buf[kMaxSpecDraft] = {};
                        int sam_ml = 0;
                        const int sam_dk = token_sam.query_continuation_i64(
                            history.data(), history.size(), /*min_match_len=*/4,
                            std::min(max_dk, eff_verify_k), sam_buf, &sam_ml);
                        if (sam_dk > 0 && sam_ml >= std::max(4, suf_matched_len)) {
                            std::memcpy(suf_buf, sam_buf, static_cast<size_t>(sam_dk) * sizeof(int32_t));
                            suf_dk = sam_dk;
                            suf_matched_len = sam_ml;
                            suf_from_sam = true;
                        }
                    }
                    suf_dk = trim_draft_barrier(suf_buf, suf_dk);
                    suf_src = suffix_source_for_match_len(suf_matched_len);
                }

                // Wave-70 Track A + Wave-89 Track 3: Opus #20 Schnellspur long-copy burst hook.
                //   - Base greedy (NEFON_SCHNELLSPUR=1, K in {16, 32, 64})
                //   - Sampled TVD=0 (NEFON_SCHNELLSPUR_SAMPLED=1: T>0, min_p, top_p, top_k,
                //     nowait_bias, penalties, logit_bias, speculative grammar)
                //   - V4 2x1/3x1 single-pass (NEFON_SCHNELLSPUR_V4=1, K in {8, 16, 32})
                // Falls through seamlessly to EVICT if gated or aborted.
                if constexpr (engine_has_schnellspur_burst<EngT>()) {
                    const auto& ss_cfg = schnellspur_ctrl.config();
                    const bool ss_can_single = engine_schnellspur_can_verify(engine_);
                    const bool ss_can_v4_rt_a = engine_schnellspur_can_v4_two_stage(engine_);
                    const bool ss_v4_on = engine_schnellspur_v4_enabled(engine_);
                    const int ss_v4_rows = (ss_v4_on && params.reasoning_effort != "none") ? 1 : 0;
                    const bool ss_v4_active = (ss_v4_rows > 0);
                    const bool ss_can_v4_burst =
                        ss_cfg.allow_v4_burst && ss_v4_active &&
                        engine_has_schnellspur_sampled_burst<EngT>() &&
                        engine_schnellspur_can_verify_v4(engine_, ss_cfg.v4_min_burst_k);
                    const bool ss_grammar_ok =
                        !step_grammar ||
                        (ss_cfg.allow_sampled_verify && !step_ch_dsg && rag.can_speculate() &&
                         engine_has_schnellspur_sampled_burst<EngT>());
                    const bool ss_mode_ok =
                        (step_greedy_fast && !step_grammar && !step_nowait &&
                         !has_penalties && params.logit_bias.empty() && params.temperature == 0.0f) ||
                        (ss_cfg.allow_sampled_verify && ss_grammar_ok &&
                         engine_has_schnellspur_sampled_burst<EngT>());
                    const int ss_min_req_k = ss_can_v4_burst ? ss_cfg.v4_min_burst_k : ss_cfg.min_burst_k;
                    const int ss_max_req_k = ss_can_v4_burst ? ss_cfg.v4_max_burst_k : schnellspur::kMaxBurstK;
                    if (schnellspur_ctrl.enabled() && suf_dk > 0 &&
                        suf_matched_len >= ss_cfg.min_match_len &&
                        ss_mode_ok && !deepconf_rows_wanted &&
                        (ss_can_single || ss_can_v4_burst || ss_can_v4_rt_a)) {
                        const int ss_headroom = std::min({
                            ss_max_req_k,
                            ctx_cap - pos - 1,
                            rem_toks - 1,
                            think_headroom - 1});
                        if (ss_headroom >= ss_min_req_k) {
                            int32_t ss_buf[schnellspur::kMaxBurstK] = {};
                            int ss_ml = 0;
                            int ss_avail = suf_from_sam
                                ? token_sam.query_continuation_i64(
                                      history.data(), history.size(), /*min_match_len=*/4,
                                      ss_headroom, ss_buf, &ss_ml)
                                : (suf_from_sticky
                                    ? suffix_idx.query_source(history, ss_headroom, ss_buf, &ss_ml)
                                    : suffix_idx.query_tail(history, tail_ptr, tail_n, n_hist - 1,
                                                            ss_headroom, ss_buf, /*min_ng=*/4, &ss_ml));
                            ss_avail = trim_draft_barrier(ss_buf, ss_avail);
                            if (step_grammar && ss_grammar_ok && ss_avail > 0) {
                                ss_avail = rag.legal_draft_prefix(ss_buf, ss_avail);
                            }
                            schnellspur::GateInput ss_in{};
                            ss_in.matched_len = std::max(suf_matched_len, ss_ml);
                            ss_in.available_draft_len = ss_avail;
                            ss_in.headroom = ss_headroom;
                            ss_in.is_sticky_source = suf_from_sticky;
                            ss_in.temperature = params.temperature;
                            ss_in.has_grammar = step_grammar;
                            ss_in.grammar_speculative_ok = ss_grammar_ok;
                            ss_in.has_penalties = has_penalties;
                            ss_in.has_logit_bias = !params.logit_bias.empty() || step_nowait;
                            ss_in.force_tool_active = force_tool.active();
                            ss_in.v4_enabled = ss_v4_on;
                            ss_in.v4_burst_engine_ok = ss_can_v4_burst;
                            ss_in.effort = params.reasoning_effort;
                            ss_in.active_v4_rows = ss_v4_rows;
                            if (evict_planner.t_m1_ms > 0.0f && std::isfinite(evict_planner.t_m1_ms)) {
                                ss_in.baseline_tok_per_ms = 0.0;
                            }
                            const auto ss_dec = schnellspur_ctrl.evaluate(ss_in);
                            const bool ss_k_ok = ss_dec.trigger &&
                                ss_dec.burst_k >= ss_min_req_k &&
                                ss_dec.burst_k <= ss_avail;
                            const bool ss_eng_ok = ss_dec.two_stage_v4
                                ? ss_can_v4_rt_a
                                : (ss_dec.v4_burst
                                       ? engine_schnellspur_can_verify_v4(engine_, ss_dec.burst_k)
                                       : ss_can_single);
                            if (ss_k_ok && ss_eng_ok) {
                                int64_t ss_draft64[schnellspur::kMaxBurstK] = {};
                                for (int i = 0; i < ss_dec.burst_k; ++i) {
                                    ss_draft64[i] = static_cast<int64_t>(ss_buf[i]);
                                }
                                if (ss_dec.two_stage_v4) {
                                    // Wave-75 Route A (NEFON_SCHNELLSPUR_V4_ROUTE_A=1):
                                    // Lossless two-stage draft-then-verify through the exact M<=7 V4 decode graphs.
                                    const int max_v4_verify_k = std::max(1, engine_verify_buf_rows(engine_) - 1);
                                    int64_t cur_pending = next_tok;
                                    int ss_acc = 0;
                                    int ss_consumed = 0;
                                    int ss_verify_calls = 0;
                                    int64_t ss_bonus = cur_pending;
                                    bool ss_done = false;
                                    bool ss_mid_stop = false;
                                    bool ss_intercepted = false;
                                    bool ss_peek_defer = false;
                                    bool ss_think_loop_close = false;
                                    bool ss_persistent_mid_close = false;
                                    bool ss_from_bonus = false;
                                    int64_t ss_stop_tok = -1;
                                    const auto rt0 = std::chrono::steady_clock::now();
                                    for (int off = 0; off < ss_dec.burst_k; ) {
                                        const int step_k = schnellspur::v4_two_stage_next_step_k(
                                            off, ss_dec.burst_k, max_v4_verify_k);
                                        if (step_k <= 0) break;
                                        const int chunk_base_pos = engine_.current_seq_len();
                                        const auto vr = engine_verify_draft(
                                            engine_, cur_pending, ss_buf + off, step_k, chunk_base_pos,
                                            /*return_logits=*/false, /*top_logprobs=*/0);
                                        ++ss_verify_calls;
                                        const int c_acc = std::clamp(vr.n_accepted, 0, step_k);
                                        ss_acc += c_acc;
                                        int c_consumed = 0;
                                        for (int i = 0; i < c_acc; ++i) {
                                            const int64_t acc_tok = ss_draft64[off + i];
                                            if (persistent_enabled && think_budget.in_think &&
                                                check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlCloseThinkBit)) {
                                                persistent_ctrl.disable_for_turn("close_think");
                                            }
                                            if (persistent_enabled &&
                                                !is_quoted_think_close_cand(acc_tok) &&
                                                persistent_ctrl.should_intercept(
                                                    think_budget.in_think, acc_tok, max_new - emitted,
                                                    std::chrono::steady_clock::now(), check_persistent_cancel())) {
                                                const int rem_out_now = max_new - emitted;
                                                const int ctx_rem_now = ctx_cap - (chunk_base_pos + 1 + c_consumed);
                                                if (persistent_tool_peek_eligible(
                                                        persistent_tool_peek_enabled, persistent_enabled, persistent_ctrl,
                                                        tok_.think_close_id(), tok_.tool_calls_id(), acc_tok,
                                                        rem_out_now, ctx_rem_now, force_tool.active(), rag.has_grammar())) {
                                                    const auto bpeek = classify_verify_batch_tool_peek(
                                                        ss_draft64 + off, c_acc, i, static_cast<int64_t>(vr.next_tok),
                                                        tok_.tool_calls_id(), persistent_tool_peek_max_ws(rem_out_now, ctx_rem_now),
                                                        [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
                                                    if (bpeek == VerifyBatchToolPeek::BypassToolCall) {
                                                        persistent_ctrl.cancel_pending_cue_for_tool_call();
                                                    } else if (bpeek == VerifyBatchToolPeek::NeedEnginePeek) {
                                                        ss_peek_defer = true;
                                                        ss_stop_tok = acc_tok;
                                                        ss_mid_stop = true;
                                                        break;
                                                    } else {
                                                        ss_intercepted = true;
                                                        ss_mid_stop = true;
                                                        break;
                                                    }
                                                } else {
                                                    ss_intercepted = true;
                                                    ss_mid_stop = true;
                                                    break;
                                                }
                                            }
                                            const bool was_grammar_off = !rag.should_mask();
                                            if (!emit_one(acc_tok)) {
                                                ss_done = true;
                                                break;
                                            }
                                            ++c_consumed;
                                            ++ss_consumed;
                                            const InnerBurstStopReason sr = check_inner_burst_post_emit_stop(
                                                think_loop_force_close, think_budget.in_think,
                                                persistent_enabled, persistent_ctrl,
                                                think_budget.due(), force_tool.due(),
                                                (was_grammar_off && rag.should_mask()), rescue_after_think);
                                            if (sr != InnerBurstStopReason::None) {
                                                ss_think_loop_close = (sr == InnerBurstStopReason::ThinkLoopClose);
                                                ss_persistent_mid_close = (sr == InnerBurstStopReason::PersistentMidClose);
                                                ss_stop_tok = acc_tok;
                                                ss_mid_stop = true;
                                                break;
                                            }
                                        }
                                        if (ss_done || ss_intercepted || ss_peek_defer) {
                                            const int target_len = chunk_base_pos + 1 + c_consumed;
                                            if (engine_.current_seq_len() > target_len) {
                                                if (!engine_.rollback_last_verify(c_consumed)) {
                                                    engine_.truncate_to(target_len);
                                                }
                                            }
                                            break;
                                        }
                                        if (ss_mid_stop) {
                                            const int target_len = chunk_base_pos + c_consumed;
                                            if (engine_.current_seq_len() > target_len) {
                                                if (c_consumed > 0) {
                                                    if (!engine_.rollback_last_verify(c_consumed - 1)) {
                                                        engine_.truncate_to(target_len);
                                                    }
                                                } else {
                                                    engine_.truncate_to(target_len);
                                                }
                                            }
                                            break;
                                        }
                                        ss_bonus = static_cast<int64_t>(vr.next_tok);
                                        if (c_acc < step_k) break;
                                        const int next_idx = off + step_k;
                                        if (next_idx >= ss_dec.burst_k) break;
                                        if (ss_bonus != ss_draft64[next_idx]) break;
                                        // Bonus token matched ss_draft64[next_idx] — emit it without feeding yet.
                                        if (persistent_enabled && think_budget.in_think &&
                                            check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlCloseThinkBit)) {
                                            persistent_ctrl.disable_for_turn("close_think");
                                        }
                                        if (persistent_enabled &&
                                            !is_quoted_think_close_cand(ss_bonus) &&
                                            persistent_ctrl.should_intercept(
                                                think_budget.in_think, ss_bonus, max_new - emitted,
                                                std::chrono::steady_clock::now(), check_persistent_cancel())) {
                                            const int rem_out_now = max_new - emitted;
                                            const int ctx_rem_now = ctx_cap - (chunk_base_pos + 1 + c_consumed);
                                            if (persistent_tool_peek_eligible(
                                                    persistent_tool_peek_enabled, persistent_enabled, persistent_ctrl,
                                                    tok_.think_close_id(), tok_.tool_calls_id(), ss_bonus,
                                                    rem_out_now, ctx_rem_now, force_tool.active(), rag.has_grammar())) {
                                                ss_peek_defer = true;
                                                ss_stop_tok = ss_bonus;
                                                ss_from_bonus = true;
                                                ss_mid_stop = true;
                                                break;
                                            }
                                            ss_intercepted = true;
                                            ss_from_bonus = true;
                                            ss_mid_stop = true;
                                            break;
                                        }
                                        const bool was_grammar_off = !rag.should_mask();
                                        if (!emit_one(ss_bonus)) {
                                            ss_done = true;
                                            break;
                                        }
                                        ++ss_acc;
                                        ++ss_consumed;
                                        const InnerBurstStopReason bsr = check_inner_burst_post_emit_stop(
                                            think_loop_force_close, think_budget.in_think,
                                            persistent_enabled, persistent_ctrl,
                                            think_budget.due(), force_tool.due(),
                                            (was_grammar_off && rag.should_mask()), rescue_after_think);
                                        if (bsr != InnerBurstStopReason::None) {
                                            ss_think_loop_close = (bsr == InnerBurstStopReason::ThinkLoopClose);
                                            ss_persistent_mid_close = (bsr == InnerBurstStopReason::PersistentMidClose);
                                            ss_stop_tok = ss_bonus;
                                            ss_from_bonus = true;
                                            ss_mid_stop = true;
                                            break;
                                        }
                                        cur_pending = ss_bonus;
                                        off = next_idx + 1;
                                    }
                                    (void)ss_from_bonus;
                                    const auto rt1 = std::chrono::steady_clock::now();
                                    const double rt_ms = std::chrono::duration<double, std::milli>(rt1 - rt0).count();
                                    suffix_idx.note_accepted(ss_acc);
                                    schnellspur_ctrl.record_outcome(
                                        ss_dec.burst_k, ss_acc, rt_ms, 0.0, ss_done || ss_mid_stop);
                                    req_spec_steps += static_cast<uint64_t>(std::max(1, ss_verify_calls));
                                    req_spec_verified += static_cast<uint64_t>(ss_dec.burst_k);
                                    req_spec_accepted += static_cast<uint64_t>(ss_acc);
                                    req_spec_consumed += static_cast<uint64_t>(ss_consumed);
                                    total_spec_steps_.fetch_add(
                                        static_cast<uint64_t>(std::max(1, ss_verify_calls)),
                                        std::memory_order_relaxed);
                                    total_spec_verified_.fetch_add(
                                        static_cast<uint64_t>(ss_dec.burst_k), std::memory_order_relaxed);
                                    total_spec_accepted_.fetch_add(
                                        static_cast<uint64_t>(ss_consumed), std::memory_order_relaxed);
                                    if (live_turn_seq > 0) {
                                        live_batch.push_spec(
                                            static_cast<size_t>(ss_dec.burst_k),
                                            static_cast<size_t>(ss_consumed));
                                    }
                                    if (agspec_live && ss_consumed > 0) {
                                        engine_.agspec_ingest_tokens(ss_draft64, ss_consumed);
                                    }
                                    if (ss_done) {
                                        suffix_idx.forget_source();
                                        break;
                                    }
                                    if (ss_mid_stop) {
                                        suffix_idx.forget_source();
                                        if (ss_peek_defer) {
                                            next_tok = ss_stop_tok;
                                            continue;
                                        }
                                        if (ss_intercepted) {
                                            const size_t gen_before = res.gen_ids.size();
                                            if (!persistent_ctrl.inject_cue(
                                                    engine_, next_tok, ctx_cap, eval_next_fn, emit_one, cue_cancel)) {
                                                record_synthetic_span(gen_before);
                                                req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                                break;
                                            }
                                            record_synthetic_span(gen_before);
                                            think_loop_guard.reset();
                                            think_loop_guard.allow_tool_call_latch = false;
                                            think_tail.clear();
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            continue;
                                        }
                                        next_tok = ss_stop_tok;
                                        if (ss_think_loop_close) {
                                            think_loop_force_close = false;
                                            res.recovered_loop = true;
                                            think_budget.ensure_early_close_tokens(tok_);
                                            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                                            const size_t gen_before = res.gen_ids.size();
                                            persistent_ctrl.in_cue_injection = true;
                                            const bool fc_ok = think_budget.force_close_think_loop(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                                            persistent_ctrl.in_cue_injection = false;
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!fc_ok) {
                                                if (!res.aborted && !res.console_aborted && !res.preempted && !res.deepconf_pruned) {
                                                    res.finish_reason = "length";
                                                    res.loop_stop_reason = think_loop_reason;
                                                }
                                                break;
                                            }
                                        } else if (ss_persistent_mid_close) {
                                            if (persistent_ctrl.stop_reason == "anti_loop") {
                                                res.recovered_loop = true;
                                                if (live_turn_seq > 0) {
                                                    live_monitor_.record_loop_guard(live_turn_seq, "think_anti_loop", {}, /*alert=*/true);
                                                }
                                            }
                                            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                                            const size_t gen_before = res.gen_ids.size();
                                            persistent_ctrl.in_cue_injection = true;
                                            const bool fc_ok = think_budget.force_close_early(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                                            persistent_ctrl.in_cue_injection = false;
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!fc_ok) break;
                                        } else if (think_budget.due()) {
                                            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                                            const size_t gen_before = res.gen_ids.size();
                                            const bool fc_ok = think_budget.force_close(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!fc_ok) break;
                                        } else if (force_tool.due()) {
                                            const size_t gen_before = res.gen_ids.size();
                                            const bool inj_ok = force_tool.inject(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one);
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!inj_ok) break;
                                        } else {
                                            const int bpos = engine_.current_seq_len();
                                            ++req_m1_steps;
                                            if (rescue_after_think) {
                                                next_tok = eval_next_fn(next_tok, bpos, true);
                                            } else if (rag.should_mask()) {
                                                (void)engine_.eval_step(static_cast<int32_t>(next_tok), bpos, true);
                                                next_tok = sample_grammar_step(rag.current_mask(), /*allow_forced=*/true);
                                            } else {
                                                next_tok = static_cast<int64_t>(
                                                    engine_.eval_step(static_cast<int32_t>(next_tok), bpos, false));
                                            }
                                        }
                                        continue;
                                    }
                                    next_tok = ss_bonus;
                                    continue;
                                }
                                schnellspur::EngineBurstOut ss_out{};
                                bool ss_ok = false;
                                if constexpr (engine_has_schnellspur_sampled_burst<EngT>()) {
                                    if (ss_dec.sampled || ss_dec.v4_burst) {
                                        struct SsNowaitCtx {
                                            const NoWaitBiasController* ctrl = nullptr;
                                            bool in_think = false;
                                            int think_used = 0;
                                            int think_limit = 0;
                                            int vocab_size = 0;
                                            int32_t banned_tok = -1;
                                        } nw_ctx{
                                            step_nowait ? &nowait : nullptr,
                                            think_budget.in_think,
                                            think_budget.used,
                                            think_budget.limit,
                                            V,
                                            banned_tok
                                        };
                                        auto append_nw = [](int row_idx, std::vector<int32_t>& ids,
                                                            std::vector<float>& vals, void* raw) {
                                            const auto* c = static_cast<const SsNowaitCtx*>(raw);
                                            if (!c || !c->ctrl) return;
                                            c->ctrl->append_active_biases(
                                                c->in_think, c->think_used + row_idx, c->think_limit,
                                                c->vocab_size, c->banned_tok, ids, vals);
                                        };
                                        std::vector<uint32_t> ss_row_masks;
                                        int ss_stride_words = 0;
                                        if (step_grammar && ss_grammar_ok) {
                                            const int mask_bits = std::max(V, rag.grammar()->vocab().vocab_size);
                                            ss_stride_words = (mask_bits + 31) / 32;
                                            ss_row_masks.assign(
                                                static_cast<size_t>(ss_dec.burst_k + 1) *
                                                    static_cast<size_t>(ss_stride_words),
                                                0u);
                                            rag.fill_row_masks(
                                                ss_buf, ss_dec.burst_k, ss_row_masks.data(), ss_stride_words);
                                        }
                                        schnellspur::SampledBurstParams ss_sp{};
                                        ss_sp.temperature = params.temperature;
                                        ss_sp.top_p = params.top_p;
                                        ss_sp.min_p = params.min_p;
                                        ss_sp.top_k = params.top_k;
                                        ss_sp.repetition_penalty = params.repetition_penalty;
                                        ss_sp.presence_penalty = params.presence_penalty;
                                        ss_sp.frequency_penalty = params.frequency_penalty;
                                        ss_sp.rng_seed = splitmix64(rng_state);
                                        ss_sp.history_ids = res.gen_ids.empty() ? nullptr : res.gen_ids.data();
                                        ss_sp.history_len = res.gen_ids.size();
                                        ss_sp.base_bias_ids = base_bias_ids.empty() ? nullptr : base_bias_ids.data();
                                        ss_sp.base_bias_vals = base_bias_vals.empty() ? nullptr : base_bias_vals.data();
                                        ss_sp.num_base_bias = static_cast<int>(base_bias_ids.size());
                                        ss_sp.append_row_bias = step_nowait ? +append_nw : nullptr;
                                        ss_sp.row_bias_ctx = step_nowait ? &nw_ctx : nullptr;
                                        ss_sp.grammar_row_masks = ss_row_masks.empty() ? nullptr : ss_row_masks.data();
                                        ss_sp.grammar_stride_words = ss_stride_words;
                                        ss_sp.eos_id = static_cast<int32_t>(tok_.eos_token_id());
                                        ss_sp.mask_reserved_992_995 = engine_schnellspur_mask_reserved_992_995(engine_);
                                        ss_sp.banned_tok = banned_tok;
                                        ss_sp.banned_tok2 = banned_tok2;
                                        ss_sp.allow_v4_burst = ss_dec.v4_burst;
                                        ss_ok = engine_.verify_schnellspur_burst_sampled(
                                            next_tok, ss_draft64, ss_dec.burst_k, ss_sp, ss_out);
                                        if (ss_ok && ss_out.sampled) {
                                            rng_state = ss_out.rng_state_out;
                                        }
                                    } else {
                                        ss_ok = engine_.verify_schnellspur_burst(
                                            next_tok, ss_draft64, ss_dec.burst_k, ss_out);
                                    }
                                } else {
                                    ss_ok = engine_.verify_schnellspur_burst(
                                        next_tok, ss_draft64, ss_dec.burst_k, ss_out);
                                }
                                if (ss_ok) {
                                    const int ss_acc = std::clamp(ss_out.accepted_len, 0, ss_dec.burst_k);
                                    suffix_idx.note_accepted(ss_acc);
                                    bool ss_done = false;
                                    bool ss_mid_stop = false;
                                    bool ss_intercepted = false;
                                    bool ss_peek_defer = false;
                                    bool ss_think_loop_close = false;
                                    bool ss_persistent_mid_close = false;
                                    int ss_consumed = 0;
                                    int64_t ss_stop_tok = -1;
                                    for (int i = 0; i < ss_acc; ++i) {
                                        const int64_t acc_tok = ss_draft64[i];
                                        if (persistent_enabled && think_budget.in_think &&
                                            check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlCloseThinkBit)) {
                                            persistent_ctrl.disable_for_turn("close_think");
                                        }
                                        if (persistent_enabled &&
                                            !is_quoted_think_close_cand(acc_tok) &&
                                            persistent_ctrl.should_intercept(
                                                think_budget.in_think, acc_tok, max_new - emitted,
                                                std::chrono::steady_clock::now(), check_persistent_cancel())) {
                                            const int rem_out_now = max_new - emitted;
                                            const int ctx_rem_now = ctx_cap - (pos + 1 + ss_consumed);
                                            if (persistent_tool_peek_eligible(
                                                    persistent_tool_peek_enabled, persistent_enabled, persistent_ctrl,
                                                    tok_.think_close_id(), tok_.tool_calls_id(), acc_tok,
                                                    rem_out_now, ctx_rem_now, force_tool.active(), rag.has_grammar())) {
                                                const auto bpeek = classify_verify_batch_tool_peek(
                                                    ss_draft64, ss_acc, i, static_cast<int64_t>(ss_out.bonus_token),
                                                    tok_.tool_calls_id(), persistent_tool_peek_max_ws(rem_out_now, ctx_rem_now),
                                                    [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
                                                if (bpeek == VerifyBatchToolPeek::BypassToolCall) {
                                                    persistent_ctrl.cancel_pending_cue_for_tool_call();
                                                } else if (bpeek == VerifyBatchToolPeek::NeedEnginePeek) {
                                                    ss_peek_defer = true;
                                                    ss_stop_tok = acc_tok;
                                                    ss_mid_stop = true;
                                                    break;
                                                } else {
                                                    ss_intercepted = true;
                                                    ss_mid_stop = true;
                                                    break;
                                                }
                                            } else {
                                                ss_intercepted = true;
                                                ss_mid_stop = true;
                                                break;
                                            }
                                        }
                                        const bool was_grammar_off = !rag.should_mask();
                                        if (!emit_one(acc_tok)) {
                                            ss_done = true;
                                            break;
                                        }
                                        ++ss_consumed;
                                        const InnerBurstStopReason sr = check_inner_burst_post_emit_stop(
                                            think_loop_force_close, think_budget.in_think,
                                            persistent_enabled, persistent_ctrl,
                                            think_budget.due(), force_tool.due(),
                                            (was_grammar_off && rag.should_mask()), rescue_after_think);
                                        if (sr != InnerBurstStopReason::None) {
                                            ss_think_loop_close = (sr == InnerBurstStopReason::ThinkLoopClose);
                                            ss_persistent_mid_close = (sr == InnerBurstStopReason::PersistentMidClose);
                                            ss_stop_tok = acc_tok;
                                            ss_mid_stop = true;
                                            break;
                                        }
                                    }
                                    schnellspur_ctrl.record_outcome(
                                        ss_dec.burst_k, ss_acc, ss_out.burst_ms, ss_out.replay_ms,
                                        ss_done || ss_mid_stop, ss_dec.v4_burst);
                                    ++req_spec_steps;
                                    req_spec_verified += static_cast<uint64_t>(ss_dec.burst_k);
                                    req_spec_accepted += static_cast<uint64_t>(ss_acc);
                                    req_spec_consumed += static_cast<uint64_t>(ss_consumed);
                                    total_spec_steps_.fetch_add(1, std::memory_order_relaxed);
                                    total_spec_verified_.fetch_add(
                                        static_cast<uint64_t>(ss_dec.burst_k), std::memory_order_relaxed);
                                    total_spec_accepted_.fetch_add(
                                        static_cast<uint64_t>(ss_consumed), std::memory_order_relaxed);
                                    if (live_turn_seq > 0) {
                                        live_batch.push_spec(
                                            static_cast<size_t>(ss_dec.burst_k),
                                            static_cast<size_t>(ss_consumed));
                                    }
                                    if (agspec_live && ss_consumed > 0) {
                                        engine_.agspec_ingest_tokens(ss_draft64, ss_consumed);
                                    }
                                    if (ss_done || ss_intercepted || ss_peek_defer) {
                                        suffix_idx.forget_source();
                                        const int target_len = pos + 1 + ss_consumed;
                                        if (engine_.current_seq_len() > target_len) {
                                            engine_.truncate_to(target_len);
                                        }
                                        if (ss_done) break;
                                        if (ss_peek_defer) {
                                            next_tok = ss_stop_tok;
                                            continue;
                                        }
                                        const size_t gen_before = res.gen_ids.size();
                                        if (!persistent_ctrl.inject_cue(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, cue_cancel)) {
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            break;
                                        }
                                        record_synthetic_span(gen_before);
                                        think_loop_guard.reset();
                                        think_loop_guard.allow_tool_call_latch = false;
                                        think_tail.clear();
                                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                        continue;
                                    }
                                    if (ss_mid_stop) {
                                        suffix_idx.forget_source();
                                        const int target_len = pos + ss_consumed;
                                        if (engine_.current_seq_len() > target_len) {
                                            engine_.truncate_to(target_len);
                                        }
                                        next_tok = ss_stop_tok;
                                        if (ss_think_loop_close) {
                                            think_loop_force_close = false;
                                            res.recovered_loop = true;
                                            think_budget.ensure_early_close_tokens(tok_);
                                            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                                            const size_t gen_before = res.gen_ids.size();
                                            persistent_ctrl.in_cue_injection = true;
                                            const bool fc_ok = think_budget.force_close_think_loop(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                                            persistent_ctrl.in_cue_injection = false;
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!fc_ok) {
                                                if (!res.aborted && !res.console_aborted && !res.preempted && !res.deepconf_pruned) {
                                                    res.finish_reason = "length";
                                                    res.loop_stop_reason = think_loop_reason;
                                                }
                                                break;
                                            }
                                        } else if (ss_persistent_mid_close) {
                                            if (persistent_ctrl.stop_reason == "anti_loop") {
                                                res.recovered_loop = true;
                                                if (live_turn_seq > 0) {
                                                    live_monitor_.record_loop_guard(live_turn_seq, "think_anti_loop", {}, /*alert=*/true);
                                                }
                                            }
                                            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                                            const size_t gen_before = res.gen_ids.size();
                                            persistent_ctrl.in_cue_injection = true;
                                            const bool fc_ok = think_budget.force_close_early(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                                            persistent_ctrl.in_cue_injection = false;
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!fc_ok) break;
                                        } else if (think_budget.due()) {
                                            const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                                            const size_t gen_before = res.gen_ids.size();
                                            const bool fc_ok = think_budget.force_close(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!fc_ok) break;
                                        } else if (force_tool.due()) {
                                            const size_t gen_before = res.gen_ids.size();
                                            const bool inj_ok = force_tool.inject(
                                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one);
                                            record_synthetic_span(gen_before);
                                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                                            if (!inj_ok) break;
                                        } else {
                                            const int bpos = engine_.current_seq_len();
                                            ++req_m1_steps;
                                            if (rescue_after_think) {
                                                next_tok = eval_next_fn(next_tok, bpos, true);
                                            } else if (rag.should_mask()) {
                                                (void)engine_.eval_step(static_cast<int32_t>(next_tok), bpos, true);
                                                next_tok = sample_grammar_step(rag.current_mask(), /*allow_forced=*/true);
                                            } else {
                                                next_tok = static_cast<int64_t>(
                                                    engine_.eval_step(static_cast<int32_t>(next_tok), bpos, false));
                                            }
                                        }
                                        continue;
                                    }
                                    next_tok = static_cast<int64_t>(ss_out.bonus_token);
                                    continue;
                                }
                                schnellspur_ctrl.record_abort();
                                suffix_idx.forget_source();
                            }
                        }
                    }
                } else {
                    (void)suf_from_sam;
                    (void)suf_from_sticky;
                }
                schnellspur_ctrl.tick_non_burst_step();

                // Wave-97: SpecSplice-K12 fills K in [4..max_k] dead zone after Schnellspur declines.
                auto try_specsplice_k12 = [&]() -> bool {
                    if (!specsplice_k12_req || !specsplice_table || engine_.hsr_vram_only_dsa_mode()) return false;
                    specsplice_k12::SpecSpliceGateInput sg{};
                    sg.enabled = true;
                    sg.grammar_or_spec_pack_active =
                        step_grammar || step_spec_grammar || step_grammar_spec_pack_base || step_ch_dsg;
                    sg.return_logprobs = params.return_logprobs;
                    sg.batch_slab_mode = engine_.batch_slab_mode();
                    sg.deepconf_active = deepconf_active;
                    sg.in_guest_mode = engine_.in_guest_mode();
                    sg.persistent_enabled = persistent_enabled || sd_persistent;
                    sg.force_tool_active = force_tool.active();
                    sg.max_verify_m = eng_vcap + 1;
                    sg.headroom_k = std::min({eng_chunk_cap, ctx_cap - pos - 1, rem_toks - 1, think_headroom - 1});
                    sg.max_k = specsplice_max_k_req;
                    sg.min_k = specsplice_k12::kMinSpliceK;
                    const auto sgr = specsplice_k12::evaluate_specsplice_gate(sg);
                    if (!sgr.allowed) return false;

                    specsplice_table->sync(history);
                    int32_t ss12_suf[specsplice_k12::kMaxMaxKEnv] = {};
                    int ss12_anchor = 0;
                    int ss12_suf_k = specsplice_table->query_longest_continuation(
                        history.data(), history.size(),
                        specsplice_k12::kAnchorMinN, specsplice_k12::kAnchorMaxN,
                        sgr.eff_max_k, ss12_suf, &ss12_anchor);
                    ss12_suf_k = trim_draft_barrier(ss12_suf, ss12_suf_k);
                    if (ss12_suf_k < specsplice_k12::kMinSpliceK) return false;

                    specsplice_k12::SpecSplicePlan plan{};
                    if (ss12_anchor >= 5 || !can_mtp || (adaptive_mtp_k_active && step_mtp_k_cap < 1)) {
                        // Exact 5/6-gram anchor hit bypasses MTP draft GPU cost (TVD=0 verified).
                        plan = specsplice_k12::splice_mtp_and_suffix(
                            nullptr, 0, ss12_suf, ss12_suf_k, ss12_anchor,
                            specsplice_k12::kMinSpliceK, sgr.eff_max_k, specsplice_k12::kAnchorMinN);
                    } else {
                        // Weak 4-gram anchor: require MTP prefix agreement before splicing.
                        int32_t ss12_mtp[specsplice_k12::kDefaultMtpPrefixCap] = {};
                        const int mtp_req = std::min({
                            specsplice_k12::kDefaultMtpPrefixCap, sgr.eff_max_k, step_mtp_k_cap});
                        const int mtp_n = draft_mtp_coupled(next_tok, pos, mtp_req, ss12_mtp);
                        const int mtp_trim = trim_draft_barrier(ss12_mtp, mtp_n);
                        plan = specsplice_k12::splice_mtp_and_suffix(
                            ss12_mtp, mtp_trim, ss12_suf, ss12_suf_k, ss12_anchor,
                            specsplice_k12::kMinSpliceK, sgr.eff_max_k, specsplice_k12::kAnchorMinN);
                    }
                    if (!plan.applied || plan.draft_k > eng_vcap) return false;
                    for (int i = 0; i < plan.draft_k; ++i) {
                        draft_buf[i] = plan.tokens[static_cast<size_t>(i)];
                    }
                    dk = trim_draft_barrier(draft_buf, plan.draft_k);
                    if (dk < specsplice_k12::kMinSpliceK) {
                        dk = 0;
                        return false;
                    }
                    plan.draft_k = dk;
                    specsplice_used_this_step = true;
                    specsplice_clamped_step = sgr.clamped_by_verify_m;
                    specsplice_plan_step = plan;
                    chosen_src = DraftSource::None;  // Keep EVICT MTP EMA isolated.
                    return true;
                };

                if (!try_specsplice_k12()) {
                int32_t clm_buf[kMaxSpecDraft] = {};
                int clm_dk = 0;
                bool clm_buf_from_infgram = false;
                size_t clm_matched_len = 0;
                uint8_t clm_matched_scope = params.clm_scope_id;
                int32_t clm_ctx[kClmSpecMaxSuffixLen] = {};
                size_t clm_ctx_len = 0;
                if (can_clm_spec && max_dk >= 2 && n_hist >= static_cast<int>(kClmSpecMinSuffixLen)) {
                    clm_ctx_len = std::min<size_t>(kClmSpecMaxSuffixLen, static_cast<size_t>(n_hist));
                    const size_t clm_base = static_cast<size_t>(n_hist) - clm_ctx_len;
                    for (size_t i = 0; i < clm_ctx_len; ++i) {
                        clm_ctx[i] = static_cast<int32_t>(history[clm_base + i]);
                    }
                    const int clm_max_k = std::min({max_dk, static_cast<int>(kClmMaxSpecLen), eff_verify_k});
                    if (clm_->query_suffix_draft(
                            clm_ctx, clm_ctx_len, params.clm_scope_id, clm_max_k,
                            clm_buf, clm_dk, /*min_accept_rate=*/0.55f,
                            &clm_matched_len, &clm_matched_scope) &&
                        clm_dk > 0) {
                        clm_dk = trim_draft_barrier(clm_buf, clm_dk);
                        if (clm_matched_len < kClmSpecMinSuffixLen || clm_matched_len > clm_ctx_len) {
                            clm_dk = 0;
                        }
                    } else {
                        clm_dk = 0;
                    }
                }
                if (clm_dk == 0 && infgram_live_draft && max_dk >= 2) {
                    size_t ig_matched_len = 0;
                    const int ig_max_k = std::min(max_dk, eff_verify_k);
                    clm_dk = fill_infgram_continuation_draft(
                        infgram_adapter_, history.data(), history.size(),
                        ig_max_k, clm_buf, &ig_matched_len);
                    if (clm_dk > 0) {
                        clm_dk = trim_draft_barrier(clm_buf, clm_dk);
                        if (clm_dk > 0) {
                            clm_buf_from_infgram = true;
                            clm_matched_len = std::min<size_t>(ig_matched_len, kClmSpecMaxSuffixLen);
                        }
                    }
                }
                bool clm_buf_from_agspec = false;
                float agspec_top_conf = 0.5f;
                if (clm_dk == 0 && agspec_live && max_dk >= 1) {
                    // Same slot as the InfGram live draft: a retrieval proposal competes as a CLM candidate.
                    int64_t ag_buf[kMaxSpecDraft] = {};
                    float ag_conf[kMaxSpecDraft] = {};
                    const int ag_k = engine_.agspec_propose_draft(
                        history.data(), n_hist, std::min(max_dk, eff_verify_k), ag_buf, ag_conf);
                    if (ag_k > 0) {
                        for (int i = 0; i < ag_k; ++i) clm_buf[i] = static_cast<int32_t>(ag_buf[i]);
                        clm_dk = trim_draft_barrier(clm_buf, ag_k);
                        if (clm_dk > 0) {
                            clm_buf_from_agspec = true;
                            agspec_top_conf = ag_conf[0];
                            // A SAM retrieval has no suffix match length: bucket by draft length (>= Clm4).
                            clm_matched_len = std::min<size_t>(
                                std::max<int>(clm_dk, static_cast<int>(kClmSpecMinSuffixLen)), kClmSpecMaxSuffixLen);
                        }
                    }
                }

                std::vector<int64_t> gaad_vec;
                int gaad_dk = 0;
                if (can_gaad && !think_budget.in_think) {
                    gaad_vec = gaad.draft(content_tail, max_dk, pos);
                    if (!gaad_vec.empty()) {
                        int32_t tmp_gaad[kMaxSpecDraft] = {};
                        const int gd_n = std::min(max_dk, static_cast<int>(gaad_vec.size()));
                        for (int i = 0; i < gd_n; ++i) tmp_gaad[i] = static_cast<int32_t>(gaad_vec[static_cast<size_t>(i)]);
                        gaad_dk = trim_draft_barrier(tmp_gaad, gd_n);
                    }
                }

                CostBasedDraftPlanner::Candidate cands[4];
                int n_cands = 0;
                if (suf_dk >= 1 && suf_src != DraftSource::None) {
                    // P2-6: Always include Suffix3 so the planner's probe budget decides.
                    cands[n_cands++] = {suf_src, suf_dk};
                }
                const DraftSource clm_src = (clm_dk >= 1) ? clm_source_for_match_len(clm_matched_len) : DraftSource::None;
                if (clm_dk >= 1 && clm_src != DraftSource::None) {
                    // P2-7: Bucket CLM by matched suffix length (Clm4/6/8/12).
                    cands[n_cands++] = {clm_src, clm_dk};
                }
                if (can_mtp && (!adaptive_mtp_k_active || step_mtp_k_cap >= 1)) {
                    cands[n_cands++] = {DraftSource::Mtp, std::min(max_dk, step_mtp_k_cap)};
                }
                if (gaad_dk >= 1) {
                    cands[n_cands++] = {DraftSource::Gaad, gaad_dk};
                }

                evict_planner.set_context_regime_for_round(
                    static_cast<int64_t>(pos), 1 + std::min(max_dk, eff_verify_k));
                const auto dec = evict_planner.choose_best(cands, n_cands, /*allow_probe=*/true);
                chosen_src = dec.source;
                chosen_is_probe = dec.is_probe;

                if (dec.source == suf_src && suf_dk >= 1 && dec.k >= 1) {
                    dk = std::min(dec.k, suf_dk);
                    for (int i = 0; i < dk; ++i) draft_buf[i] = suf_buf[i];
                } else if (dec.source == clm_src && clm_dk >= 1 && dec.k >= 1) {
                    dk = std::min(dec.k, clm_dk);
                    for (int i = 0; i < dk; ++i) draft_buf[i] = clm_buf[i];
                    if (clm_buf_from_agspec) {
                        agspec_draft_used = true;
                        agspec_drafted = dk;
                        // Wave-64 Track 5: auto-splice short 1..2 token SAM drafts up to K=3 (M=4)
                        // with MTP-4b so we never waste the dominated M=3 (K=2) verify slot.
                        const int splice_cap = std::min(max_dk, eff_verify_k);
                        const auto sp_plan = hf::nemochonk::agspec::plan_mtp_splice_fill(
                            static_cast<size_t>(dk), static_cast<size_t>(splice_cap));
                        if (sp_plan.needs_mtp_fill && can_mtp &&
                            (!adaptive_mtp_k_active || step_mtp_k_cap >= 1)) {
                            int32_t mtp_pad_buf[kMaxSpecDraft] = {};
                            const int mtp_req = std::min({static_cast<int>(sp_plan.target_k), max_dk, step_mtp_k_cap});
                            const int mtp_n = (mtp_req > dk)
                                ? draft_mtp_coupled(next_tok, pos, mtp_req, mtp_pad_buf)
                                : 0;
                            if (mtp_n > dk) {
                                const auto spliced = hf::nemochonk::agspec::splice_sam_pad_mtp_chain(
                                    draft_buf, static_cast<size_t>(dk), agspec_top_conf,
                                    mtp_pad_buf + dk, static_cast<size_t>(mtp_n - dk), nullptr,
                                    static_cast<size_t>(splice_cap), sp_plan.target_k);
                                if (spliced.total_k > static_cast<size_t>(dk)) {
                                    for (size_t si = 0; si < spliced.total_k; ++si) {
                                        draft_buf[si] = spliced.tokens[si];
                                    }
                                    dk = trim_draft_barrier(draft_buf, static_cast<int>(spliced.total_k));
                                    agspec_drafted = std::min(dk, static_cast<int>(spliced.sam_k));
                                }
                            }
                        }
                    } else if (!clm_buf_from_infgram) {
                        clm_draft_used = true;
                        clm_last_suffix_len = clm_matched_len;
                        clm_last_scope = clm_matched_scope;
                        const size_t soff = clm_ctx_len - clm_matched_len;
                        for (size_t i = 0; i < clm_matched_len; ++i) {
                            clm_last_suffix[i] = clm_ctx[soff + i];
                        }
                    }
                } else if (dec.source == DraftSource::Gaad && gaad_dk >= 1 && dec.k >= 1) {
                    dk = std::min(dec.k, gaad_dk);
                    for (int i = 0; i < dk; ++i) draft_buf[i] = static_cast<int32_t>(gaad_vec[static_cast<size_t>(i)]);
                    used_gaad = true;
                } else if (dec.source == DraftSource::Mtp && can_mtp && dec.k >= 1) {
                    ran_mtp_this_step = true;
                    int mtp_req_k = (dec.is_probe && dec.k <= 1) ? 1 : std::min({max_dk, step_mtp_k_cap, dec.k});
                    if (!sd_req_bypass && mtp_req_k > 0 && mtp_req_k != 3 && max_dk >= 3 && step_mtp_k_cap >= 3) {
                        mtp_req_k = 3; // SpecDepth allowed_M={1,4}: keep MTP proposals off M=2/3/5/6
                    }
                    const auto dm0 = std::chrono::steady_clock::now();
                    dk = draft_mtp_coupled(next_tok, pos, mtp_req_k, draft_buf);
                    const auto dm1 = std::chrono::steady_clock::now();
                    chosen_draft_ms = std::chrono::duration<double, std::milli>(dm1 - dm0).count();

                    if (early_exit.check_mtp_draft(
                            think_budget.in_think, think_budget.used,
                            engine_.last_draft_d0_token(), engine_.last_draft_d0_prob()) &&
                        next_tok != tok_.think_close_id()) {
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            break;
                        }
                        early_exit.reset();
                        continue;
                    }
                    if (dk == 0 && early_exit.entropy_think_exit > 0.0f &&
                        engine_.last_draft_d0_token() >= 0 &&
                        early_exit.observe_top1_prob(
                            think_budget.in_think, think_budget.used, engine_.last_draft_d0_prob()) &&
                        next_tok != tok_.think_close_id()) {
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            break;
                        }
                        early_exit.reset();
                        continue;
                    }

                    const int pre_ext_dk = dk;
                    dk = trim_draft_barrier(draft_buf, dk);
                    const bool mtp_hit_barrier = (dk < pre_ext_dk);
                    mtp_pre_ext_dk = dk;
                    if (dk == 0) {
                        if (!mtp_hit_barrier) {
                            // Record abstain cost + failed pos-0 survival so planner adapts quickly on cold prose.
                            evict_planner.record_draft_only(DraftSource::Mtp, 0, static_cast<float>(chosen_draft_ms), chosen_is_probe);
                        } else {
                            // Phase-barrier trim at pos 0 ([/THINK], [EOS], [ARGS]) is a valid stop, not an abstain.
                            evict_planner.record_barrier_draft_ms(static_cast<float>(chosen_draft_ms));
                        }
                    } else if (!dec.is_probe && !mtp_hit_barrier && suffix_hybrid &&
                               dk < (adaptive_mtp_k_active ? std::min({max_dk, eff_verify_k, step_mtp_k_cap}) : std::min(max_dk, eff_verify_k)) &&
                               n_hist >= 4) {
                        int64_t vtail[12];
                        int vn = 0;
                        const int keep_h = std::min(6, n_hist);
                        for (int i = n_hist - keep_h; i < n_hist; ++i) vtail[vn++] = history[static_cast<size_t>(i)];
                        for (int i = 0; i < dk && vn < 12; ++i) vtail[vn++] = static_cast<int64_t>(draft_buf[i]);
                        const int hybrid_cap = adaptive_mtp_k_active ? std::min({max_dk, eff_verify_k, step_mtp_k_cap}) : std::min(max_dk, eff_verify_k);
                        const int extra_cap = hybrid_cap - dk;
                        int ext_mlen = 0;
                        const int extra_k = suffix_idx.query_tail(
                            history, vtail, vn, n_hist - 1, extra_cap, draft_buf + dk, /*min_ng=*/4, &ext_mlen);
                        if (extra_k > 0 && ext_mlen >= 4 && evict_planner.should_extend_hybrid(dk, extra_k)) {
                            dk += extra_k;
                            used_hybrid_ext = true;
                        }
                    }
                }
                }  // if (!try_specsplice_k12())
            } else {
                // Legacy path (NEFON_NEMOCHONK_EVICT_PLANNER=0) for A/B comparison.
                if (ngram_before_mtp && max_dk >= 2 && tail_n >= 4) {
                    // O(1) 4..6-gram lookup across the prompt+history (zero draft GPU cost; verify still costs ~1.02 ms/row).
                    dk = suffix_idx.query_tail(history, tail_ptr, tail_n, n_hist - 1, std::min(max_dk, eff_verify_k), draft_buf, /*min_ng=*/4);
                    dk = trim_draft_barrier(draft_buf, dk);
                }
                int32_t clm_buf[kMaxSpecDraft] = {};
                int clm_dk = 0;
                if (dk < 2 && can_clm_spec && max_dk >= 2 && n_hist >= static_cast<int>(kClmSpecMinSuffixLen)) {
                    int32_t clm_ctx[kClmSpecMaxSuffixLen] = {};
                    const size_t clm_ctx_len = std::min<size_t>(kClmSpecMaxSuffixLen, static_cast<size_t>(n_hist));
                    const size_t clm_base = static_cast<size_t>(n_hist) - clm_ctx_len;
                    for (size_t i = 0; i < clm_ctx_len; ++i) {
                        clm_ctx[i] = static_cast<int32_t>(history[clm_base + i]);
                    }
                    size_t matched_len = 0;
                    uint8_t matched_scope = params.clm_scope_id;
                    const int clm_max_k = std::min({max_dk, static_cast<int>(kClmMaxSpecLen), eff_verify_k});
                    if (clm_->query_suffix_draft(
                            clm_ctx, clm_ctx_len, params.clm_scope_id, clm_max_k,
                            clm_buf, clm_dk, /*min_accept_rate=*/0.55f,
                            &matched_len, &matched_scope) &&
                        clm_dk > 0) {
                        clm_dk = trim_draft_barrier(clm_buf, clm_dk);
                        if (clm_dk > dk && matched_len >= kClmSpecMinSuffixLen && matched_len <= clm_ctx_len) {
                            for (int i = 0; i < clm_dk; ++i) draft_buf[i] = clm_buf[i];
                            dk = clm_dk;
                            clm_draft_used = true;
                            clm_last_suffix_len = matched_len;
                            clm_last_scope = matched_scope;
                            const size_t soff = clm_ctx_len - matched_len;
                            for (size_t i = 0; i < matched_len; ++i) {
                                clm_last_suffix[i] = clm_ctx[soff + i];
                            }
                        }
                    } else {
                        clm_dk = 0;
                    }
                }
                if (dk < 2 && clm_dk == 0 && infgram_live_draft && max_dk >= 2) {
                    const int ig_max_k = std::min(max_dk, eff_verify_k);
                    int ig_dk = fill_infgram_continuation_draft(
                        infgram_adapter_, history.data(), history.size(),
                        ig_max_k, clm_buf);
                    if (ig_dk > 0) {
                        ig_dk = trim_draft_barrier(clm_buf, ig_dk);
                        if (ig_dk > dk) {
                            for (int i = 0; i < ig_dk; ++i) draft_buf[i] = clm_buf[i];
                            dk = ig_dk;
                        }
                    }
                }
                if (dk < 2 && clm_dk == 0 && agspec_live && max_dk >= 1) {
                    int64_t ag_buf[kMaxSpecDraft] = {};
                    float ag_conf[kMaxSpecDraft] = {};
                    const int splice_cap = std::min(max_dk, eff_verify_k);
                    const int ag_k = engine_.agspec_propose_draft(
                        history.data(), n_hist, splice_cap, ag_buf, ag_conf);
                    if (ag_k > 0) {
                        for (int i = 0; i < ag_k; ++i) clm_buf[i] = static_cast<int32_t>(ag_buf[i]);
                        const int ag_dk = trim_draft_barrier(clm_buf, ag_k);
                        if (ag_dk > dk) {
                            for (int i = 0; i < ag_dk; ++i) draft_buf[i] = clm_buf[i];
                            dk = ag_dk;
                            agspec_draft_used = true;
                            agspec_drafted = ag_dk;
                            const auto sp_plan = hf::nemochonk::agspec::plan_mtp_splice_fill(
                                static_cast<size_t>(dk), static_cast<size_t>(splice_cap));
                            if (sp_plan.needs_mtp_fill && can_mtp &&
                                (!adaptive_mtp_k_active || step_mtp_k_cap >= 1)) {
                                int32_t mtp_pad_buf[kMaxSpecDraft] = {};
                                const int mtp_req = std::min({static_cast<int>(sp_plan.target_k), max_dk, step_mtp_k_cap});
                                const int mtp_n = (mtp_req > dk)
                                    ? draft_mtp_coupled(next_tok, pos, mtp_req, mtp_pad_buf)
                                    : 0;
                                if (mtp_n > dk) {
                                    const auto spliced = hf::nemochonk::agspec::splice_sam_pad_mtp_chain(
                                        draft_buf, static_cast<size_t>(dk), ag_conf[0],
                                        mtp_pad_buf + dk, static_cast<size_t>(mtp_n - dk), nullptr,
                                        static_cast<size_t>(splice_cap), sp_plan.target_k);
                                    if (spliced.total_k > static_cast<size_t>(dk)) {
                                        for (size_t si = 0; si < spliced.total_k; ++si) {
                                            draft_buf[si] = spliced.tokens[si];
                                        }
                                        dk = trim_draft_barrier(draft_buf, static_cast<int>(spliced.total_k));
                                        agspec_drafted = std::min(dk, static_cast<int>(spliced.sam_k));
                                    }
                                }
                            }
                        }
                    }
                }
                if (dk == 0 && can_mtp && (!adaptive_mtp_k_active || step_mtp_k_cap >= 1)) {
                    ran_mtp_this_step = true;
                    dk = draft_mtp_coupled(next_tok, pos, std::min(max_dk, step_mtp_k_cap), draft_buf);
                    if (early_exit.check_mtp_draft(
                            think_budget.in_think, think_budget.used,
                            engine_.last_draft_d0_token(), engine_.last_draft_d0_prob()) &&
                        next_tok != tok_.think_close_id()) {
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            break;
                        }
                        early_exit.reset();
                        continue;
                    }
                    if (dk == 0 && early_exit.entropy_think_exit > 0.0f &&
                        engine_.last_draft_d0_token() >= 0 &&
                        early_exit.observe_top1_prob(
                            think_budget.in_think, think_budget.used, engine_.last_draft_d0_prob()) &&
                        next_tok != tok_.think_close_id()) {
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            break;
                        }
                        early_exit.reset();
                        continue;
                    }
                    const int pre_ext_dk = dk;
                    dk = trim_draft_barrier(draft_buf, dk);
                    const bool mtp_hit_barrier = (dk < pre_ext_dk);
                    if (!mtp_hit_barrier && suffix_hybrid && dk >= 1 &&
                        dk < (adaptive_mtp_k_active ? std::min({max_dk, eff_verify_k, step_mtp_k_cap}) : std::min(max_dk, eff_verify_k)) &&
                        n_hist >= 4) {
                        int64_t vtail[12];
                        int vn = 0;
                        const int keep_h = std::min(6, n_hist);
                        for (int i = n_hist - keep_h; i < n_hist; ++i) vtail[vn++] = history[static_cast<size_t>(i)];
                        for (int i = 0; i < dk && vn < 12; ++i) vtail[vn++] = static_cast<int64_t>(draft_buf[i]);
                        const int hybrid_cap = adaptive_mtp_k_active ? std::min({max_dk, eff_verify_k, step_mtp_k_cap}) : std::min(max_dk, eff_verify_k);
                        const int extra_cap = hybrid_cap - dk;
                        const int extra_k = suffix_idx.query_tail(
                            history, vtail, vn, n_hist - 1, extra_cap, draft_buf + dk, /*min_ng=*/4);
                        dk += extra_k;
                    }
                }
                if (dk == 0 && can_ngram && max_dk >= 2 && tail_n >= 3) {
                    dk = suffix_idx.query_tail(history, tail_ptr, tail_n, n_hist - 1, std::min(max_dk, eff_verify_k), draft_buf, /*min_ng=*/3);
                }
                if (dk == 0 && can_gaad && !think_budget.in_think) {
                    auto gd = gaad.draft(content_tail, max_dk, pos);
                    if (!gd.empty()) {
                        dk = std::min(max_dk, static_cast<int>(gd.size()));
                        for (int i = 0; i < dk; ++i) draft_buf[i] = static_cast<int32_t>(gd[static_cast<size_t>(i)]);
                        used_gaad = true;
                    }
                }
            }
            // Final phase-barrier guard covering every draft source (MTP, suffix, hybrid, n-gram, GAAD).
            dk = trim_draft_barrier(draft_buf, dk);
            if (step_spec_grammar) {
                // Rows behind an illegal draft can never be accepted. dk == 0 falls through to the M=1 grammar step.
                dk = engine_.can_verify_masked(dk) ? rag.legal_draft_prefix(draft_buf, dk) : 0;
            }
            // W109-E: clamp BP-1S real-exec plan (and linked GSP counters) after BOTH barrier and
            // grammar trimming so non-grammar barrier trims never leave stale l_skip/m_unc/total_m.
            if (bp1s_real_exec_used_this_step) {
                if (dk < bp1s_min_skip_) {
                    bp1s_real_exec_used_this_step = false;
                    bp1s_real_exec_plan_step.active = false;
                    if (gsp_used_this_step &&
                        bp1s_real_exec_plan_step.source == hf::nemochonk::bp1s::Bp1sSkipSource::GrammarForced) {
                        gsp_used_this_step = false;
                        gsp_n_forced = 0;
                        gsp_n_free = 0;
                    }
                } else {
                    bp1s_real_exec_plan_step.l_skip = std::min(bp1s_real_exec_plan_step.l_skip, dk);
                    bp1s_real_exec_plan_step.m_unc = dk - bp1s_real_exec_plan_step.l_skip;
                    bp1s_real_exec_plan_step.total_k = dk;
                    bp1s_real_exec_plan_step.total_m = 1 + dk;
                    if (gsp_used_this_step &&
                        bp1s_real_exec_plan_step.source == hf::nemochonk::bp1s::Bp1sSkipSource::GrammarForced) {
                        gsp_n_forced = bp1s_real_exec_plan_step.l_skip;
                        gsp_n_free = bp1s_real_exec_plan_step.m_unc;
                    }
                }
            }

            const bool bp_verbatim_span = bp_ctc_enabled_ && (specsplice_used_this_step || gsp_used_this_step);
            const bool sd_bypass_now = sd_req_bypass ||
                                       bp1s_real_exec_used_this_step ||
                                       (step_spec_grammar && !bp_verbatim_span) ||
                                       deepconf_rows_wanted ||
                                       step_ch_dsg || (engine_.mtp_rwf_w() != 0.0f) ||
                                       (specsplice_used_this_step && !bp_verbatim_span);
            if (!sd_bypass_now) {
                specdepth::SpecDepthInput sd_in{};
                sd_in.dk = dk;
                sd_in.p1 = engine_.v4_prev_draft_probs();
                sd_in.p1_count = engine_.v4_prev_draft_prob_count();
                sd_in.effort_is_none = sd_effort_none;
                sd_in.persistent_mode = sd_persistent;
                sd_in.bypass_active = false;
                sd_in.mtp_draft_source = ran_mtp_this_step && !used_hybrid_ext && !agspec_draft_used && !clm_draft_used;
                sd_in.verbatim_deterministic_span = bp_verbatim_span;
                if (sd_in.mtp_draft_source && engine_.specdepth_exact_entropy_enabled() &&
                    engine_.v4_prev_draft_entropy_count() > 0) {
                    sd_in.exact_h = engine_.v4_prev_draft_entropies();
                    sd_in.exact_h_count = engine_.v4_prev_draft_entropy_count();
                }
                sd_dec = specdepth_policy_.enabled
                    ? specdepth::decide_specdepth_round(specdepth_policy_, sd_in)
                    : dual_knob::decide_dual_knob_round(dual_knob_policy_, sd_in);
                // Wave-112 Track A (P0 #3): at long context (>= 32K, e.g., 100K XTX HOT),
                // keep M=4 speculation on Hard rounds instead of dropping to Hard_3x2_M1 (dk=0).
                if (specdepth_policy_.enabled) {
                    sd_dec = hf::nemochonk::w111::adjust_specdepth_for_longctx(
                        sd_dec, pos, dk,
                        specdepth_policy_.effective_hard_r_macro(),
                        hf::nemochonk::w111::specdepth_longctx_no_m1_pos());
                    // Wave-115 P0 #1: opt-in W109-exact routing at long context (default OFF).
                    if (sd_dec.applied && hf::nemochonk::w111::specdepth_longctx_bypass(
                            static_cast<int>(pos), hf::nemochonk::w111::specdepth_longctx_bypass_pos())) {
                        sd_dec = specdepth::SpecDepthDecision{};
                        sd_dec.eff_dk = dk;
                        hf::nemochonk::w111::specdepth_longctx_bypass_rounds().fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (sd_dec.applied) {
                    dk = sd_dec.eff_dk;
                }
            } else if (!bp1s_real_exec_used_this_step && bp_verbatim_span && !sd_effort_none && dk > 0 &&
                       !engine_.batch_slab_mode() && !engine_.in_guest_mode() &&
                       !deepconf_rows_wanted && !step_ch_dsg && (engine_.mtp_rwf_w() == 0.0f)) {
                // Wave-100 T2 Stage A: even without a JSON SpecDepth policy file, verbatim
                // SpecSplice-K12 / Grammar Spec-Pack spans route cleanly to Base 1x1 when BP-CTC=1.
                sd_dec.applied = true;
                sd_dec.route = specdepth::SpecDepthRoute::Easy_1x1_M4;
                sd_dec.eff_dk = dk;
                sd_dec.k_micro_override = 1;
                sd_dec.r_macro_override = 1;
                sd_dec.evict_v4_tier_override = 0;
            }
            if (use_evict_planner && (sd_bypass_now || !sd_dec.applied)) {
                // Wave-93 P1-1: explicitly restore base evict_v4_tier on bypassed / unapplied rounds.
                evict_planner.set_cost_class(
                    static_cast<int64_t>(pos) + dk + 1, evict_v4_tier, evict_lora_active);
            }

            if (dk >= 1) {
                hf::nemochonk::bp1s::Bp1sPlan bp1s_plan_step{};
                if (!bp1s_real_exec_used_this_step && bp1s_cfg.enabled && bp1s_guard.has_value() && !think_budget.in_think &&
                    (step_grammar || specsplice_used_this_step || gsp_used_this_step) &&
                    dk >= bp1s_min_skip_) {
                    const int bp1s_cand_n = std::min(dk, kMaxSpecDraft);
                    std::array<int32_t, kMaxSpecDraft> bp1s_ids{};
                    std::array<std::string, kMaxSpecDraft> bp1s_strs{};
                    std::array<std::string_view, kMaxSpecDraft> bp1s_views{};
                    std::array<bool, kMaxSpecDraft> bp1s_copied{};
                    const size_t copy_win = std::min<size_t>(history.size(), 512u);
                    const size_t copy_base = history.size() - copy_win;
                    for (int bi = 0; bi < bp1s_cand_n; ++bi) {
                        const int32_t tid = draft_buf[bi];
                        bp1s_ids[static_cast<size_t>(bi)] = tid;
                        bp1s_strs[static_cast<size_t>(bi)] = tok_.decode_one(tid, false);
                        bp1s_views[static_cast<size_t>(bi)] = bp1s_strs[static_cast<size_t>(bi)];
                        bool seen_in_ctx = false;
                        const int32_t prev_t = (bi > 0) ? draft_buf[bi - 1]
                            : (history.empty() ? -1 : static_cast<int32_t>(history.back()));
                        const int32_t next_t = (bi + 1 < bp1s_cand_n) ? draft_buf[bi + 1] : -1;
                        for (size_t hi = copy_base; hi < history.size(); ++hi) {
                            if (history[hi] != static_cast<int64_t>(tid)) continue;
                            if ((hi > 0 && prev_t >= 0 && history[hi - 1] == static_cast<int64_t>(prev_t)) ||
                                (hi + 1 < history.size() && next_t >= 0 && history[hi + 1] == static_cast<int64_t>(next_t))) {
                                seen_in_ctx = true;
                                break;
                            }
                        }
                        bp1s_copied[static_cast<size_t>(bi)] = seen_in_ctx;
                    }
                    bp1s_guard->reset();
                    bp1s_ctrl.set_in_think(think_budget.in_think);
                    const int bp1s_m_unc = (bp1s_cand_n > bp1s_min_skip_)
                        ? std::clamp(bp1s_cand_n - bp1s_min_skip_, 1, 4)
                        : 1;
                    const int bp1s_skip_cap = (bp1s_cand_n > bp1s_min_skip_)
                        ? (bp1s_cand_n - bp1s_m_unc)
                        : bp1s_cand_n;
                    hf::nemochonk::bp1s::Bp1sCandidateSpan bp1s_span{};
                    bp1s_span.in_think = think_budget.in_think;
                    bp1s_span.structured_post_think = !think_budget.in_think;
                    bp1s_span.has_grammar_or_specsplice =
                        step_grammar || specsplice_used_this_step || gsp_used_this_step;
                    bp1s_span.m_unc = bp1s_m_unc;
                    bp1s_span.token_ids = std::span<const int32_t>(bp1s_ids.data(), static_cast<size_t>(bp1s_skip_cap));
                    bp1s_span.token_bytes = std::span<const std::string_view>(bp1s_views.data(), static_cast<size_t>(bp1s_skip_cap));
                    bp1s_span.ident_copied_flags = std::span<const bool>(bp1s_copied.data(), static_cast<size_t>(bp1s_skip_cap));
                    bp1s_plan_step = bp1s_ctrl.plan_piggybacked_sync(bp1s_span, &(*bp1s_guard));
                    if (bp1s_plan_step.bp3_vetoes > 0u) {
                        bp1s_bp3_bpe_vetoes_.fetch_add(bp1s_plan_step.bp3_vetoes, std::memory_order_relaxed);
                    }
                }
                VerifyOut vr{};
                const auto vt0 = std::chrono::steady_clock::now();
                const int requested_topk = params.return_logprobs
                    ? std::clamp(params.top_logprobs, 1, kMaxTopLogprobs)
                    : 0;
                const int deepconf_topk = deepconf_active
                    ? static_cast<int>(dc::kDeepConfMaxTopK) : 0;
                const int verify_topk_lp = step_gpu_topk_lp
                    ? std::max(requested_topk, deepconf_topk)
                    : 0;
                const bool verify_return_logits = deepconf_rows_wanted && !step_gpu_topk_lp;
                if (step_greedy_fast) {
                    bool used_tree2 = false;
                    if (!bp1s_real_exec_used_this_step && ran_mtp_this_step && !step_spec_grammar && !deepconf_rows_wanted) {
                        if (uam_tree_a3b2_enabled) {
                            uam_tree_a3b2_attempts_.fetch_add(1, std::memory_order_relaxed);
                            bool uam_gate_rej = false;
                            int uam_win_br = 0;
                            vr = engine_try_verify_uam_tree_a3b2(
                                engine_, uam_tree_a3b2_enabled, uam_wss_moe_enabled, uam_wss_moe_eps,
                                use_evict_planner ? &evict_planner : nullptr,
                                next_tok, draft_buf, dk,
                                sam_branch_enabled ? &token_sam : nullptr, history,
                                trim_draft_barrier, verify_return_logits, verify_topk_lp,
                                used_tree2, uam_gate_rej, uam_win_br);
                            if (used_tree2) {
                                uam_tree_a3b2_used_.fetch_add(1, std::memory_order_relaxed);
                                uam_tree_a3b2_accepted_tokens_.fetch_add(
                                    static_cast<uint64_t>(std::max(0, vr.n_accepted)),
                                    std::memory_order_relaxed);
                                if (uam_win_br == 1) {
                                    uam_tree_a3b2_branch_a_wins_.fetch_add(1, std::memory_order_relaxed);
                                } else if (uam_win_br == 2) {
                                    uam_tree_a3b2_branch_b_wins_.fetch_add(1, std::memory_order_relaxed);
                                }
                            } else if (uam_gate_rej) {
                                uam_tree_a3b2_gate_rejects_.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                        if (!used_tree2) {
                            const int tree_cap_m = std::min(eff_verify_k + 1, hf::m56::m56_fast_path_enabled() ? 6 : 5);
                            vr = engine_try_verify_dh16_tree2(
                                engine_, next_tok, draft_buf, dk, tree_cap_m,
                                sam_branch_enabled ? &token_sam : nullptr, history,
                                trim_draft_barrier, verify_return_logits, verify_topk_lp, used_tree2);
                        }
                    }
                    if (!used_tree2) {
                        std::optional<NemoChonkEngine::ScopedSpecDepthOverride> sd_ov;
                        if (sd_dec.applied) {
                            if (use_evict_planner && sd_dec.evict_v4_tier_override >= 0) {
                                evict_planner.set_cost_class(
                                    static_cast<int64_t>(pos) + dk + 1,
                                    sd_dec.evict_v4_tier_override,
                                    evict_lora_active);
                            }
                            count_specdepth_route(sd_dec.route);
                            sd_ov.emplace(engine_, sd_dec.k_micro_override, sd_dec.r_macro_override);
                        }
                        vr = engine_verify_draft(
                            engine_, next_tok, draft_buf, dk, pos,
                            /*return_logits=*/verify_return_logits,
                            verify_topk_lp);
                    } else if (use_evict_planner) {
                        // Wave-93 P1-1: tree2 bypasses ScopedSpecDepthOverride -> keep base evict_v4_tier.
                        evict_planner.set_cost_class(
                            static_cast<int64_t>(pos) + dk + 1, evict_v4_tier, evict_lora_active);
                    }
                } else {
                    int64_t draft64[kMaxSpecDraft] = {};
                    for (int i = 0; i < dk; ++i) draft64[i] = static_cast<int64_t>(draft_buf[i]);
                    if (step_spec_grammar) {
                        const int mask_bits = std::max(V, rag.grammar()->vocab().vocab_size);
                        engine_.set_next_verify_row_masks(
                            (mask_bits + 31) / 32,
                            [&rag, &draft_buf, gsp_used_this_step, mask_bits, banned_tok, banned_tok2](
                                uint32_t* masks, int stride_words, int K) {
                                rag.fill_row_masks(draft_buf, K, masks, stride_words);
                                if (gsp_used_this_step && (banned_tok >= 0 || banned_tok2 >= 0)) {
                                    for (int r = 0; r <= K; ++r) {
                                        hf::nemochonk::spec_grammar::clear_disallowed_bits_safe(
                                            masks + static_cast<size_t>(r) * static_cast<size_t>(stride_words),
                                            stride_words, mask_bits, banned_tok, banned_tok2);
                                    }
                                }
                            });
                    }
                    const auto& cur_verify_sp = ensure_round_sp();
                    const bool stage_next_seed =
                        engine_mtp_ingraph_step0_dice_enabled(engine_) &&
                        !step_spec_grammar && !has_penalties && params.logit_bias.empty() &&
                        verify_topk_lp <= 0 && (params.temperature > 1e-6f) && (dk >= 2);
                    if (stage_next_seed) {
                        next_round_seed = splitmix64(rng_state);
                        next_round_seed_temp = params.temperature;
                        next_round_seed_min_p = params.min_p;
                        has_next_round_seed = true;
                        engine_set_next_round_dice_seed(engine_, next_round_seed, true);
                    } else {
                        invalidate_next_round_seed();
                    }
                    std::optional<NemoChonkEngine::ScopedSpecDepthOverride> sd_ov;
                    if (sd_dec.applied) {
                        if (use_evict_planner && sd_dec.evict_v4_tier_override >= 0) {
                            evict_planner.set_cost_class(
                                static_cast<int64_t>(pos) + dk + 1,
                                sd_dec.evict_v4_tier_override,
                                evict_lora_active);
                        }
                        count_specdepth_route(sd_dec.route);
                        sd_ov.emplace(engine_, sd_dec.k_micro_override, sd_dec.r_macro_override);
                    }
                    const NemoChonkVerifyResult svr = engine_verify_draft_sampled(
                        engine_, next_tok, draft64, dk,
                        cur_verify_sp,
                        /*return_logits=*/verify_return_logits,
                        verify_topk_lp);
                    if (stage_next_seed && engine_last_verify_ingraph_step0(engine_)) {
                        next_round_seed_valid_for_pos = engine_.current_seq_len();
                    } else if (stage_next_seed) {
                        invalidate_next_round_seed();
                    }
                    vr.n_accepted = std::clamp(svr.accepted, 0, dk);
                    for (int i = 0; i < vr.n_accepted; ++i) vr.accepted[i] = draft_buf[i];
                    vr.next_tok = svr.next_token;
                }
                const auto vt1 = std::chrono::steady_clock::now();
                const double verify_ms = std::chrono::duration<double, std::milli>(vt1 - vt0).count();
                if (chdsg_record) {
                    // Wave-60A: CH-DSG tree outcome (no-op unless the engine's verify built a tree this step).
                    engine_.record_chdsg_tree_outcome(dk, vr.n_accepted, static_cast<float>(verify_ms));
                }
                if (agspec_draft_used && agspec_drafted > 0) {
                    // TLAR / scale learning on exactly the tokens AGSPEC proposed (prefix of the draft).
                    engine_.agspec_observe_outcome(std::min(vr.n_accepted, agspec_drafted), agspec_drafted);
                }

                if (chosen_src == DraftSource::Suffix3 || chosen_src == DraftSource::Suffix4 ||
                    chosen_src == DraftSource::Suffix5 || chosen_src == DraftSource::Suffix6) {
                    suffix_idx.note_accepted(vr.n_accepted);
                } else {
                    suffix_idx.forget_source();
                }

                if (gsp_used_this_step) {
                    ++req_gsp_steps;
                    req_gsp_forced_toks += static_cast<uint64_t>(std::min(vr.n_accepted, gsp_n_forced));
                    gsp_alpha_ema = hf::nemochonk::spec_grammar::update_free_alpha_ema(
                        gsp_alpha_ema, gsp_n_forced, gsp_n_free, vr.n_accepted);
                }
                if (bp1s_real_exec_used_this_step && bp1s_real_exec_plan_step.active) {
                    const auto bp1s_out = bp1s_ctrl.record_engine_verify_outcome(
                        pos, bp1s_real_exec_plan_step.l_skip, vr.n_accepted, static_cast<int32_t>(vr.next_tok));
                    bp1s_sync_rounds_.fetch_add(1, std::memory_order_relaxed);
                    bp1s_skipped_tokens_.fetch_add(static_cast<uint64_t>(bp1s_real_exec_plan_step.l_skip), std::memory_order_relaxed);
                    bp1s_verified_ok_.fetch_add(static_cast<uint64_t>(bp1s_out.verified_ok_count), std::memory_order_relaxed);
                    bp1s_real_exec_rounds_.fetch_add(1, std::memory_order_relaxed);
                    bp1s_real_exec_skipped_tokens_.fetch_add(static_cast<uint64_t>(bp1s_real_exec_plan_step.l_skip), std::memory_order_relaxed);
                    bp1s_real_exec_m_sum_.fetch_add(static_cast<uint64_t>(1 + dk), std::memory_order_relaxed);
                    if (bp1s_real_exec_plan_step.clamped_by_cap) {
                        bp1s_real_exec_clamped_.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!bp1s_out.all_ok && bp1s_out.first_mismatch_idx >= 0 &&
                        bp1s_out.first_mismatch_idx < bp1s_real_exec_plan_step.l_skip) {
                        bp1s_rollbacks_.fetch_add(1, std::memory_order_relaxed);
                        bp1s_real_exec_rollbacks_.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (bp1s_plan_step.active) {
                    const auto bp1s_out = bp1s_ctrl.record_engine_verify_outcome(
                        pos, bp1s_plan_step.l_skip, vr.n_accepted, static_cast<int32_t>(vr.next_tok));
                    bp1s_sync_rounds_.fetch_add(1, std::memory_order_relaxed);
                    bp1s_skipped_tokens_.fetch_add(static_cast<uint64_t>(bp1s_plan_step.l_skip), std::memory_order_relaxed);
                    bp1s_verified_ok_.fetch_add(static_cast<uint64_t>(bp1s_out.verified_ok_count), std::memory_order_relaxed);
                    if (!bp1s_out.all_ok && bp1s_out.first_mismatch_idx >= 0 &&
                        bp1s_out.first_mismatch_idx < bp1s_plan_step.l_skip) {
                        bp1s_rollbacks_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (specsplice_used_this_step) {
                    const int ss12_acc = std::min(vr.n_accepted, dk);
                    ++req_ss12_steps;
                    req_ss12_drafted += static_cast<uint64_t>(dk);
                    req_ss12_accepted += static_cast<uint64_t>(ss12_acc);
                    specsplice_steps_.fetch_add(1, std::memory_order_relaxed);
                    specsplice_drafted_.fetch_add(static_cast<uint64_t>(dk), std::memory_order_relaxed);
                    specsplice_accepted_.fetch_add(static_cast<uint64_t>(ss12_acc), std::memory_order_relaxed);
                    if (specsplice_plan_step.used_exact_anchor) {
                        ++req_ss12_anchor_hits;
                        specsplice_anchor_hits_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        ++req_ss12_mtp_splices;
                        specsplice_mtp_splices_.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (specsplice_clamped_step) {
                        ++req_ss12_clamped;
                        specsplice_clamped_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                // C3: Record EVERY (drafted, accepted) outcome including 0-accepted rounds!
                if (use_evict_planner && chosen_src != DraftSource::None) {
                    evict_planner.set_context_regime_for_round(static_cast<int64_t>(pos), dk + 1);
                    if (used_hybrid_ext && mtp_pre_ext_dk > 0 && dk > mtp_pre_ext_dk) {
                        // P1-2: verify_ms covers the full extended draft dk, NOT mtp_pre_ext_dk!
                        // Pass -1.0f for Mtp so verify_cost[mtp_pre_ext_dk] is never poisoned.
                        evict_planner.record_outcome(
                            DraftSource::Mtp, mtp_pre_ext_dk, std::min(vr.n_accepted, mtp_pre_ext_dk),
                            static_cast<float>(chosen_draft_ms), -1.0f, chosen_is_probe);
                        evict_planner.record_outcome(
                            DraftSource::Hybrid, dk, vr.n_accepted, 0.0f, static_cast<float>(verify_ms), false);
                    } else {
                        evict_planner.record_outcome(
                            chosen_src, dk, vr.n_accepted,
                            static_cast<float>(chosen_draft_ms), static_cast<float>(verify_ms), chosen_is_probe);
                    }
                }
                if (used_gaad) {
                    gaad.observe(pos, vr.n_accepted);
                }
                if (clm_draft_used) {
                    clm_draft_hits_.fetch_add(1, std::memory_order_relaxed);
                    ++req_clm_hits;
                    const bool clm_acc = (vr.n_accepted > 0);
                    if (clm_acc) {
                        clm_draft_accepts_.fetch_add(1, std::memory_order_relaxed);
                        ++req_clm_accepts;
                        req_clm_accepted_toks += static_cast<uint64_t>(vr.n_accepted);
                    }
                    (void)clm_->record_draft_outcome(
                        clm_last_suffix, clm_last_suffix_len, clm_last_scope, clm_acc);
                } else if (ran_mtp_this_step && vr.n_accepted > 0) {
                    req_mtp_accepted_toks += static_cast<uint64_t>(
                        used_hybrid_ext && mtp_pre_ext_dk > 0
                            ? std::min(vr.n_accepted, mtp_pre_ext_dk)
                            : vr.n_accepted);
                }
                if (ran_mtp_this_step) {
                    const int obs_dk = (used_hybrid_ext && mtp_pre_ext_dk > 0) ? mtp_pre_ext_dk : dk;
                    const int obs_acc = std::min(vr.n_accepted, obs_dk);
                    if (sprt_bt_enabled && obs_dk > 0) {
                        sprt_last_accept_rate = static_cast<float>(obs_acc) / static_cast<float>(obs_dk);
                    }
                    if (adaptive_mtp_k_active) {
                        (void)adaptive_mtp_ctrl.observe_verify_step(obs_dk, obs_acc);
                    }
                    for (int i = 0; i < obs_acc; ++i) {
                        persist_v3_tracker.observe_draft_accept(true);
                    }
                    if (obs_acc < obs_dk) {
                        persist_v3_tracker.observe_draft_accept(false);
                    }
                }

                auto rollback_verify_to = [&](int keep_drafts) {
                    if (!engine_.rollback_last_verify(keep_drafts)) {
                        engine_.truncate_to(pos + 1 + keep_drafts);
                    }
                };
                bool done = false;
                int consumed = 0;
                bool mid_burst_stop = false;
                bool reeval_boundary_m1 = false;
                bool persistent_intercepted = false;
                bool persistent_peek_defer = false;
                bool persistent_mid_close = false;
                bool think_loop_mid_close = false;
                for (int i = 0; i < vr.n_accepted; ++i) {
                    const int64_t acc_tok = static_cast<int64_t>(vr.accepted[i]);
                    if (persistent_enabled && think_budget.in_think &&
                        check_active_ctl_bit(active_ctl_, live_turn_seq, kActiveCtlCloseThinkBit)) {
                        persistent_ctrl.disable_for_turn("close_think");
                    }
                    if (persistent_enabled &&
                        !is_quoted_think_close_cand(acc_tok) &&
                        persistent_ctrl.should_intercept(
                            think_budget.in_think, acc_tok, max_new - emitted,
                            std::chrono::steady_clock::now(), check_persistent_cancel())) {
                        // Fallback only for unexpected mid-burst interruptions: normal phase-barrier
                        // drafting prevents [/THINK] from entering the draft batch in the first place.
                        const int rem_out_now = max_new - emitted;
                        const int ctx_rem_now = ctx_cap - (pos + 1 + consumed);
                        if (persistent_tool_peek_eligible(
                                persistent_tool_peek_enabled, persistent_enabled, persistent_ctrl,
                                tok_.think_close_id(), tok_.tool_calls_id(), acc_tok,
                                rem_out_now, ctx_rem_now, force_tool.active(), rag.has_grammar())) {
                            const auto bpeek = classify_verify_batch_tool_peek(
                                vr.accepted, vr.n_accepted, i, static_cast<int64_t>(vr.next_tok),
                                tok_.tool_calls_id(), persistent_tool_peek_max_ws(rem_out_now, ctx_rem_now),
                                [this](int64_t tid) { return tok_.decode_one(tid, /*skip_special_tokens=*/false); });
                            if (bpeek == VerifyBatchToolPeek::BypassToolCall) {
                                persistent_ctrl.cancel_pending_cue_for_tool_call();
                            } else if (bpeek == VerifyBatchToolPeek::NeedEnginePeek) {
                                if (deepconf_rows_wanted) {
                                    if (step_gpu_topk_lp) {
                                        capture_pending_logprob_topk(acc_tok, engine_verify_topk_logprob_row(engine_, i));
                                    } else {
                                        capture_pending_logprob(acc_tok, engine_verify_row_logits(engine_, i, V));
                                    }
                                }
                                rollback_verify_to(consumed);
                                next_tok = acc_tok;
                                persistent_peek_defer = true;
                                mid_burst_stop = true;
                                break;
                            } else {
                                rollback_verify_to(consumed);
                                persistent_intercepted = true;
                                mid_burst_stop = true;
                                break;
                            }
                        } else {
                            rollback_verify_to(consumed);
                            persistent_intercepted = true;
                            mid_burst_stop = true;
                            break;
                        }
                    }
                    const bool was_in_think = think_budget.in_think;
                    const bool was_grammar_off = !rag.should_mask();
                    if (deepconf_rows_wanted) {
                        if (step_gpu_topk_lp) {
                            capture_pending_logprob_topk(acc_tok, engine_verify_topk_logprob_row(engine_, i));
                        } else {
                            capture_pending_logprob(acc_tok, engine_verify_row_logits(engine_, i, V));
                        }
                    }
                    if (!emit_one(acc_tok)) {
                        done = true;
                        break;
                    }
                    ++consumed;
                    if (think_loop_force_close && think_budget.in_think) {
                        rollback_verify_to(std::max(0, consumed - 1));
                        next_tok = acc_tok;
                        think_loop_mid_close = true;
                        mid_burst_stop = true;
                        break;
                    }
                    if (persistent_enabled &&
                        persistent_ctrl.should_force_close_mid_think(think_budget.in_think)) {
                        rollback_verify_to(std::max(0, consumed - 1));
                        next_tok = acc_tok;
                        persistent_mid_close = true;
                        mid_burst_stop = true;
                        break;
                    }
                    const bool grammar_just_turned_on = (was_grammar_off && rag.should_mask());
                    const bool nowait_just_turned_off = (step_nowait && was_in_think && !think_budget.in_think);
                    if (think_budget.due() || force_tool.due() || grammar_just_turned_on ||
                        nowait_just_turned_off || rescue_after_think) {
                        // Roll back so vr.accepted[i] (just emitted) is pending evaluation,
                        // guaranteeing exact post-[/THINK] grammar masking / zero-bias re-sampling.
                        rollback_verify_to(std::max(0, consumed - 1));
                        next_tok = acc_tok;
                        reeval_boundary_m1 = (!think_budget.due() && !force_tool.due());
                        done = false;
                        mid_burst_stop = true;
                        break;
                    }
                }
                // Separate verified / accepted / consumed accounting cleanly.
                ++req_spec_steps;
                req_spec_verified += static_cast<uint64_t>(dk);
                req_spec_accepted += static_cast<uint64_t>(vr.n_accepted);
                req_spec_consumed += static_cast<uint64_t>(consumed);
                total_spec_steps_.fetch_add(1, std::memory_order_relaxed);
                total_spec_verified_.fetch_add(static_cast<uint64_t>(dk), std::memory_order_relaxed);
                total_spec_accepted_.fetch_add(static_cast<uint64_t>(consumed), std::memory_order_relaxed);
                if (live_turn_seq > 0) {
                    live_batch.push_spec(static_cast<size_t>(dk), static_cast<size_t>(consumed));
                }
                if (agspec_live && consumed > 0) {
                    // The engine ingests single-token steps into the AGSPEC corpus itself, but never the
                    // tokens a verify step commits; feed exactly those (post-rollback, so only real ones).
                    int64_t ag_toks[kMaxSpecDraft] = {};
                    const int n_ag = std::min(consumed, kMaxSpecDraft);
                    for (int i = 0; i < n_ag; ++i) ag_toks[i] = static_cast<int64_t>(vr.accepted[i]);
                    engine_.agspec_ingest_tokens(ag_toks, n_ag);
                }
                if (done) {
                    const int target_len = pos + 1 + consumed;
                    if (engine_.current_seq_len() > target_len) {
                        rollback_verify_to(consumed);
                    }
                    break;
                }
                if (mid_burst_stop) {
                    if (persistent_peek_defer) {
                        // Defer to top-of-loop execute_persistent_tool_peek() with next_tok == [/THINK].
                        continue;
                    }
                    if (persistent_intercepted) {
                        const size_t gen_before = res.gen_ids.size();
                        if (!persistent_ctrl.inject_cue(
                                engine_, next_tok, ctx_cap, eval_next_fn, emit_one, cue_cancel)) {
                            record_synthetic_span(gen_before);
                            req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                            break;
                        }
                        record_synthetic_span(gen_before);
                        think_loop_guard.reset();
                        think_loop_guard.allow_tool_call_latch = false;
                        think_tail.clear();
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                    } else if (think_loop_mid_close) {
                        think_loop_force_close = false;
                        res.recovered_loop = true;
                        think_budget.ensure_early_close_tokens(tok_);
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_think_loop(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            if (!res.aborted && !res.console_aborted && !res.preempted && !res.deepconf_pruned) {
                                res.finish_reason = "length";
                                res.loop_stop_reason = think_loop_reason;
                            }
                            break;
                        }
                    } else if (persistent_mid_close) {
                        if (persistent_ctrl.stop_reason == "anti_loop") {
                            res.recovered_loop = true;
                            if (live_turn_seq > 0) {
                                live_monitor_.record_loop_guard(live_turn_seq, "think_anti_loop", {}, /*alert=*/true);
                            }
                        }
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_early(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) break;
                    } else if (think_budget.due()) {
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        const bool fc_ok = think_budget.force_close(engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) break;
                    } else if (force_tool.due()) {
                        const size_t gen_before = res.gen_ids.size();
                        const bool inj_ok = force_tool.inject(engine_, next_tok, ctx_cap, eval_next_fn, emit_one);
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!inj_ok) break;
                    } else if (reeval_boundary_m1) {
                        // Evaluate the just-emitted boundary token (e.g. [/THINK]) once at M=1 so
                        // the first answer token is sampled with grammar mask ON and NoWait bias OFF.
                        const int bpos = engine_.current_seq_len();
                        ++req_m1_steps;
                        if (rescue_after_think) {
                            next_tok = eval_next_fn(next_tok, bpos, true);
                        } else if (rag.should_mask()) {
                            (void)engine_.eval_step(static_cast<int32_t>(next_tok), bpos, /*return_logits=*/true);
                            next_tok = sample_grammar_step(rag.current_mask(), /*allow_forced=*/true);
                            capture_pending_logprob(next_tok, engine_.host_logits());
                        } else if (params.return_logprobs) {
                            (void)engine_.eval_step(static_cast<int32_t>(next_tok), bpos, /*return_logits=*/true);
                            observe_think_brake_from_host_logits(engine_.host_logits());
                            next_tok = static_cast<int64_t>(
                                sample_logits(engine_.host_logits(), V, params, res.gen_ids, rng_state, banned_tok, banned_tok2));
                            capture_pending_logprob(next_tok, engine_.host_logits());
                        } else if (base_greedy_fast_path) {
                            if (deepconf_active) {
                                next_tok = static_cast<int64_t>(engine_.eval_step(
                                    static_cast<int32_t>(next_tok), bpos, /*return_logits=*/true));
                                capture_pending_deepconf_logits(next_tok, engine_.host_logits());
                            } else {
                                next_tok = static_cast<int64_t>(engine_.eval_step(static_cast<int32_t>(next_tok), bpos, false));
                            }
                        } else {
                            const int dc_topk = (deepconf_active && engine_gpu_topk_lp_enabled(engine_))
                                ? static_cast<int>(dc::kDeepConfMaxTopK) : 0;
                            next_tok = static_cast<int64_t>(engine_.eval_step_sampled(
                                next_tok, bpos,
                                make_sample_params(think_budget.in_think, think_budget.used, think_budget.limit),
                                dc_topk));
                            if (deepconf_active) {
                                if (dc_topk > 0) {
                                    capture_pending_deepconf_row(
                                        next_tok, engine_verify_topk_logprob_row(engine_, 0));
                                } else {
                                    has_pending_dc_lp = false;
                                }
                            }
                        }
                    }
                    continue;
                }
                next_tok = static_cast<int64_t>(vr.next_tok);
                if (deepconf_rows_wanted) {
                    if (step_gpu_topk_lp) {
                        capture_pending_logprob_topk(
                            next_tok, engine_verify_topk_logprob_row(engine_, vr.n_accepted));
                    } else {
                        const float* bonus_lg = engine_verify_row_logits(engine_, vr.n_accepted, V);
                        capture_pending_logprob(next_tok, bonus_lg ? bonus_lg : engine_.host_logits());
                    }
                }
                if (early_exit.entropy_think_exit > 0.0f &&
                    early_exit.eligible(think_budget.in_think, think_budget.used)) {
                    float p1 = engine_.last_logits_top1_prob();
                    if (p1 < 0.0f) p1 = engine_.last_draft_d0_prob();
                    if (early_exit.observe_top1_prob(think_budget.in_think, think_budget.used, p1) &&
                        next_tok != tok_.think_close_id()) {
                        // vr.next_tok is an UNEMITTED candidate: drop/replace it with close_toks + extra
                        // so KV_IDs == Prompt + ConfirmedStreamedIDs (zero invisible tokens).
                        has_pending_logprob = false;
                        has_pending_dc_lp = false;
                        const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                        const size_t gen_before = res.gen_ids.size();
                        persistent_ctrl.in_cue_injection = true;
                        const bool fc_ok = think_budget.force_close_early_replace_unemitted(
                            engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                        persistent_ctrl.in_cue_injection = false;
                        record_synthetic_span(gen_before);
                        req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                        if (!fc_ok) {
                            break;
                        }
                        early_exit.reset();
                    }
                }
                continue;
            }
        }

        // Standard M=1 step (zero-D2H greedy argmax fast-path, GPU sampler, OR grammar-masked host sample)
        std::optional<NemoChonkEngine::ScopedSpecDepthOverride> m1_sd_ov;
        if (sd_dec.applied) {
            // Wave-93 P0-2: M=1 eval_step has no emit_v4_macro_r2_body; cap r_macro & tier to <= 1.
            const int m1_r_macro = std::min(sd_dec.r_macro_override, 1);
            const int m1_evict_tier = std::min(sd_dec.evict_v4_tier_override, 1);
            if (use_evict_planner && m1_evict_tier >= 0) {
                evict_planner.set_cost_class(
                    static_cast<int64_t>(pos) + 1, m1_evict_tier, evict_lora_active);
            }
            count_specdepth_route(sd_dec.route);
            m1_sd_ov.emplace(engine_, sd_dec.k_micro_override, m1_r_macro);
        }
        if (adaptive_mtp_k_active && can_mtp && adaptive_mtp_ctrl.current_k() == 0) {
            (void)adaptive_mtp_ctrl.observe_verify_step(0, 0);
        }
        ++req_m1_steps;
        const auto m1_t0 = std::chrono::steady_clock::now();
        // P2-8: Observe M=1 top-1 probability whenever MTP did not run this step (e.g. planner picked k=0).
        const bool need_m1_top1 =
            early_exit.entropy_think_exit > 0.0f &&
            !ran_mtp_this_step &&
            early_exit.eligible(think_budget.in_think, think_budget.used);
        bool clm_eval_ran = false;
        bool clm_override_fired = false;
        int32_t clm_target_tok = -1;
        float clm_delta = 0.0f;
        if (can_clm_residual && !step_sprt_junction_ban && history.size() >= kClmMinSuffixLen) {
            int32_t clm_ctx[kClmMaxSuffixLen] = {};
            const size_t clm_ctx_len = std::min<size_t>(kClmMaxSuffixLen, history.size());
            const size_t clm_base = history.size() - clm_ctx_len;
            for (size_t i = 0; i < clm_ctx_len; ++i) {
                clm_ctx[i] = static_cast<int32_t>(history[clm_base + i]);
            }
            auto lazy_base_prob = [&](int32_t target_tok) -> float {
                if (!clm_eval_ran) {
                    (void)engine_.eval_step(static_cast<int32_t>(next_tok), pos, /*return_logits=*/true);
                    clm_eval_ran = true;
                }
                const float* lg = engine_.host_logits();
                if (!lg || target_tok < 0 || target_tok >= V) return 0.0f;
                float max_l = lg[0];
                for (int i = 1; i < V; ++i) {
                    if (lg[i] > max_l) max_l = lg[i];
                }
                double sum = 0.0;
                for (int i = 0; i < V; ++i) {
                    sum += std::exp(static_cast<double>(lg[i] - max_l));
                }
                if (!(sum > 0.0)) return 0.0f;
                return static_cast<float>(std::exp(static_cast<double>(lg[target_tok] - max_l)) / sum);
            };
            clm_override_fired = clm_->query_logit_override(
                clm_ctx, clm_ctx_len, params.clm_scope_id, think_budget.in_think,
                lazy_base_prob, clm_denylist_, clm_target_tok, clm_delta);
            if (clm_override_fired && (clm_target_tok == banned_tok || clm_target_tok == banned_tok2)) {
                clm_override_fired = false;
                clm_delta = 0.0f;
            }
            if (clm_override_fired) {
                clm_residual_fires_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        auto sample_ch_dsg_from_logits = [&](const float* lg, const NemoChonkGenParams& sp) -> int64_t {
            const auto gvocab = ensure_grammar_vocab();
            if (!lg || !gvocab) {
                return static_cast<int64_t>(sample_logits(lg, V, sp, res.gen_ids, rng_state, banned_tok, banned_tok2));
            }
            std::array<std::pair<float, int32_t>, 32> top32_heap{};
            for (auto& e : top32_heap) e = {-INFINITY, -1};
            for (int i = 0; i < V; ++i) {
                if (lg[i] > top32_heap[0].first) {
                    std::pop_heap(top32_heap.begin(), top32_heap.end(), std::greater<>{});
                    top32_heap.back() = {lg[i], i};
                    std::push_heap(top32_heap.begin(), top32_heap.end(), std::greater<>{});
                }
            }
            hf::nemochonk::ch_dsg::TokenCandidate cands[32];
            for (int i = 0; i < 32; ++i) {
                const int32_t tid = top32_heap[static_cast<size_t>(i)].second;
                cands[i] = {tid, (tid >= 0 && static_cast<size_t>(tid) < gvocab->token_bytes.size())
                                     ? std::string_view(gvocab->token_bytes[static_cast<size_t>(tid)])
                                     : std::string_view{}};
            }
            const auto mr = ch_dsg_eng.mask_topk_active(
                cands, 32, gvocab->token_bytes.data(), gvocab->token_bytes.size());
            if (!mr.should_mask) {
                return static_cast<int64_t>(sample_logits(lg, V, sp, res.gen_ids, rng_state, banned_tok, banned_tok2));
            }
            std::vector<uint32_t> mask(static_cast<size_t>(gvocab->mask_words()), 0u);
            if (mr.used_full_vocab_fallback) {
                for (int32_t tid : mr.fallback_allowed_ids) {
                    if (tid >= 0 && tid < V) mask[static_cast<size_t>(tid) >> 5] |= (1u << (tid & 31));
                }
            } else {
                for (int i = 0; i < 32; ++i) {
                    if (mr.topk_allowed_bits & (uint64_t{1} << i)) {
                        const int32_t tid = cands[i].token_id;
                        if (tid >= 0 && tid < V) mask[static_cast<size_t>(tid) >> 5] |= (1u << (tid & 31));
                    }
                }
            }
            return static_cast<int64_t>(
                sample_logits(lg, V, sp, res.gen_ids, rng_state, banned_tok, banned_tok2, mask.data()));
        };
        if (clm_eval_ran) {
            observe_think_brake_from_host_logits(engine_.host_logits());
            const bool rag_here = rag.should_mask();
            const uint32_t* gm = rag_here ? rag.current_mask() : nullptr;
            if (clm_override_fired || step_nowait) {
                NemoChonkGenParams tmp_params = params;
                if (clm_override_fired) {
                    tmp_params.logit_bias[clm_target_tok] += clm_delta;
                }
                if (step_nowait) {
                    std::vector<int32_t> nw_ids;
                    std::vector<float> nw_vals;
                    nowait.append_active_biases(
                        think_budget.in_think, think_budget.used, think_budget.limit,
                        V, banned_tok, nw_ids, nw_vals);
                    for (size_t i = 0; i < nw_ids.size(); ++i) {
                        tmp_params.logit_bias[nw_ids[i]] += nw_vals[i];
                    }
                }
                if (step_ch_dsg && !rag_here) {
                    next_tok = sample_ch_dsg_from_logits(engine_.host_logits(), tmp_params);
                } else {
                    next_tok = static_cast<int64_t>(
                        sample_logits(engine_.host_logits(), V, tmp_params, res.gen_ids, rng_state, banned_tok, banned_tok2, gm));
                }
            } else if (step_ch_dsg && !rag_here) {
                next_tok = sample_ch_dsg_from_logits(engine_.host_logits(), params);
            } else if (rag_here) {
                next_tok = sample_grammar_step(gm, /*allow_forced=*/true);
            } else {
                next_tok = static_cast<int64_t>(
                    sample_logits(engine_.host_logits(), V, params, res.gen_ids, rng_state, banned_tok, banned_tok2));
            }
            capture_pending_logprob(next_tok, engine_.host_logits());
        } else if (step_ch_dsg && !rag.should_mask()) {
            (void)engine_.eval_step(static_cast<int32_t>(next_tok), pos, /*return_logits=*/true);
            observe_think_brake_from_host_logits(engine_.host_logits());
            next_tok = sample_ch_dsg_from_logits(engine_.host_logits(), params);
            capture_pending_logprob(next_tok, engine_.host_logits());
        } else if (step_grammar) {
            (void)engine_.eval_step(static_cast<int32_t>(next_tok), pos, /*return_logits=*/true);
            observe_think_brake_from_host_logits(engine_.host_logits());
            next_tok = sample_grammar_step(rag.current_mask(), /*allow_forced=*/true);
            capture_pending_logprob(next_tok, engine_.host_logits());
        } else if (params.return_logprobs) {
            (void)engine_.eval_step(static_cast<int32_t>(next_tok), pos, /*return_logits=*/true);
            observe_think_brake_from_host_logits(engine_.host_logits());
            if (step_nowait || step_sprt_junction_ban) {
                NemoChonkGenParams tmp_params = params;
                if (step_nowait) {
                    std::vector<int32_t> nw_ids;
                    std::vector<float> nw_vals;
                    nowait.append_active_biases(
                        think_budget.in_think, think_budget.used, think_budget.limit,
                        V, banned_tok, nw_ids, nw_vals);
                    for (size_t i = 0; i < nw_ids.size(); ++i) {
                        tmp_params.logit_bias[nw_ids[i]] += nw_vals[i];
                    }
                }
                if (step_sprt_junction_ban) {
                    tmp_params.logit_bias[sprt_junction_ban_tok] = -1.0e9f;
                }
                next_tok = static_cast<int64_t>(
                    sample_logits(engine_.host_logits(), V, tmp_params, res.gen_ids, rng_state, banned_tok, banned_tok2));
            } else {
                next_tok = static_cast<int64_t>(
                    sample_logits(engine_.host_logits(), V, params, res.gen_ids, rng_state, banned_tok, banned_tok2));
            }
            capture_pending_logprob(next_tok, engine_.host_logits());
        } else if (step_greedy_fast && !need_m1_top1) {
            if (deepconf_active && !params.return_logprobs) {
                next_tok = static_cast<int64_t>(engine_.eval_step(
                    static_cast<int32_t>(next_tok), pos, /*return_logits=*/true));
                capture_pending_deepconf_logits(next_tok, engine_.host_logits());
            } else {
                next_tok = static_cast<int64_t>(engine_.eval_step(static_cast<int32_t>(next_tok), pos, false));
            }
        } else {
            const int dc_topk = (deepconf_active && engine_gpu_topk_lp_enabled(engine_))
                ? static_cast<int>(dc::kDeepConfMaxTopK) : 0;
            invalidate_next_round_seed();
            next_tok = static_cast<int64_t>(engine_.eval_step_sampled(
                next_tok, pos,
                ensure_round_sp(),
                dc_topk));
            if (deepconf_active) {
                if (dc_topk > 0) {
                    capture_pending_deepconf_row(next_tok, engine_verify_topk_logprob_row(engine_, 0));
                } else {
                    has_pending_dc_lp = false;
                }
            }
        }
        if (step_sprt_junction_ban) {
            // AK5b 1-step junction ban consumed on this pivot step.
            sprt_junction_ban_tok = -1;
        }
        if (use_evict_planner && !clm_eval_ran && !step_grammar) {
            // P2-4: Skip host-sampling grammar/CLM-residual steps so they don't skew T_m1.
            const auto m1_t1 = std::chrono::steady_clock::now();
            const double m1_ms = std::chrono::duration<double, std::milli>(m1_t1 - m1_t0).count();
            evict_planner.set_context_regime_for_round(static_cast<int64_t>(pos), 1);
            evict_planner.record_m1(static_cast<float>(m1_ms));
        }
        if (need_m1_top1 && !clm_eval_ran) {
            const float p1 = engine_.last_logits_top1_prob();
            if (p1 >= 0.0f &&
                early_exit.observe_top1_prob(think_budget.in_think, think_budget.used, p1) &&
                next_tok != tok_.think_close_id()) {
                // Newly predicted M1 `next_tok` is UNEMITTED: replace it with close_toks + extra
                // so KV_IDs == Prompt + ConfirmedStreamedIDs (zero invisible tokens).
                has_pending_logprob = false;
                has_pending_dc_lp = false;
                const std::vector<int64_t>* extra = force_tool.consume_for_think_close();
                const size_t gen_before = res.gen_ids.size();
                persistent_ctrl.in_cue_injection = true;
                const bool fc_ok = think_budget.force_close_early_replace_unemitted(
                    engine_, next_tok, ctx_cap, eval_next_fn, emit_one, extra);
                persistent_ctrl.in_cue_injection = false;
                record_synthetic_span(gen_before);
                req_injected_tokens += static_cast<uint64_t>(res.gen_ids.size() - gen_before);
                if (!fc_ok) {
                    break;
                }
                early_exit.reset();
            }
        }
    }

    const auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    // Snapshot completed prefix blocks at request-end AFTER stopping the decode timer
    // so prefix bookkeeping never distorts reported decode tok/s.
    if (!is_guest_run) {
        const auto t_ckpt0 = std::chrono::steady_clock::now();
        engine_.capture_prefix_snapshot();
        engine_.commit_decode_checkpoint();
        if (!params.cache_breakpoints.empty()) {
            (void)engine_.pin_prefix_boundaries(
                prompt_ids.data(), prompt_ids.size(), params.cache_breakpoints, params.mm_overrides.get());
        }
        res.checkpoint_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ckpt0).count();
    }
    std::fprintf(
        stderr,
        "[prefix_turn] rid=%llu rendered=%zu common=%zu probed=%zu matched=%zu restored=%zu "
        "actual_reused=%zu replayed=%zu first_diff=%d miss_reason=%s checkpoint_ms=%.3f "
        "non_batch_reason=%s hot_vram_tokens=%d\n",
        static_cast<unsigned long long>(rid),
        prompt_ids.size(),
        res.prefix_common_tokens,
        res.prefix_probed_tokens,
        res.prefix_matched_tokens,
        res.prefix_restored_tokens,
        res.actual_reused_tokens,
        res.prefix_replayed_tokens,
        res.prefix_first_diff,
        res.prefix_miss_reason.c_str(),
        res.checkpoint_ms,
        res.non_batch_reason.empty() ? "none" : res.non_batch_reason.c_str(),
        engine_.effective_hot_vram_tokens());
    std::fflush(stderr);
    // PR 3 + Astra-H2 Fix #6: Skip CLM learning on loop, recovered-loop, or tool-flood stops,
    // and exclude all synthetic cue/reminder/force-close token spans (0 synthetic tokens in CLM).
    // NEVER key on finish_reason == "length" (normal max_tokens learns).
    if (clm_ && can_clm_spec && !should_skip_clm_learning_for_result(res) && res.gen_ids.size() >= 6) {
        const auto clean_segs = extract_clean_clm_segments(
            prompt_ids, res.gen_ids, synthetic_gen_ranges, /*prompt_ctx_cap=*/12u, /*min_seg_tokens=*/6u);
        bool recorded_any = false;
        for (const auto& seg : clean_segs) {
            clm_->record_committed_tokens(
                seg.tokens.data(), seg.tokens.size(), params.clm_scope_id, seg.first_target_idx);
            recorded_any = true;
        }
        if (recorded_any && (rc ? rc->clm_autosave : true) && !cfg_.clm_path.empty() && !clm_save_disabled_) {
            const int save_every = std::max(1, cfg_.clm_autosave_every);
            if (clm_requests_since_save_.fetch_add(1, std::memory_order_relaxed) + 1 >= save_every) {
                clm_requests_since_save_.store(0, std::memory_order_relaxed);
                trigger_clm_async_save();
            }
        }
    }
    res.spec_steps = req_spec_steps;
    res.spec_verified = req_spec_verified;
    res.spec_accepted = req_spec_accepted;
    res.spec_consumed = req_spec_consumed;
    res.mean_draft_k = (req_spec_steps > 0)
        ? (static_cast<double>(req_spec_verified) / static_cast<double>(req_spec_steps))
        : 0.0;
    res.injected_tokens = req_injected_tokens;
    res.m1_steps = req_m1_steps;
    res.reasoning_tokens = think_budget.used;
    res.persistent_verify_passes_used = persistent_ctrl.passes_used;
    res.persistent_cues_requested = persistent_ctrl.cues_requested;
    res.persistent_cues_started = persistent_ctrl.cues_started;
    res.persistent_cues_completed = persistent_ctrl.cues_completed;
    res.persistent_cues_interrupted = persistent_ctrl.cues_interrupted;
    res.persistent_tool_peek_bypasses = persistent_ctrl.tool_peek_bypasses;
    if (persistent_enabled) {
        persistent_ctrl.update_elapsed(td1);
        res.persistent_elapsed_s = persistent_ctrl.elapsed_s;
        res.persistent_timeout_s = persistent_ctrl.timeout_s;
        res.persistent_stop_reason = persistent_ctrl.stop_reason;
        // B2 (Opus Window #1): surface the client tool-exhaustion signal (Studio budget
        // notice / tool_choice=="none") as a SEPARATE field. persistent_stop_reason is
        // never suffixed — Studio compares it exactly (e.g. == "deadline_exceeded").
        res.persistent_budget_notice = persistent_ctrl.tools_budget_notice;
    }
    res.think_forced = think_budget.fired;
    if (schnellspur_ctrl.stats().bursts_attempted > 0 || schnellspur_ctrl.stats().bursts_aborted > 0) {
        const auto& ss = schnellspur_ctrl.stats();
        std::fprintf(stderr,
            "[schnellspur] req=%llu bursts=%llu acc_tok=%llu avg_acc=%.2f full=%llu partial=%llu zero=%llu replayed=%llu aborted=%llu eff_tps=%.1f\n",
            static_cast<unsigned long long>(rid),
            static_cast<unsigned long long>(ss.bursts_attempted),
            static_cast<unsigned long long>(ss.bursts_accepted_tokens),
            ss.avg_burst_accept_len(),
            static_cast<unsigned long long>(ss.bursts_full_match),
            static_cast<unsigned long long>(ss.bursts_partial_match),
            static_cast<unsigned long long>(ss.bursts_zero_match),
            static_cast<unsigned long long>(ss.bursts_replayed),
            static_cast<unsigned long long>(ss.bursts_aborted),
            ss.effective_tok_per_ms() * 1000.0);
        std::fflush(stderr);
    }
    res.mtp_accepted_tokens = static_cast<size_t>(req_mtp_accepted_toks);
    res.clm_accepted_tokens = static_cast<size_t>(req_clm_accepted_toks);
    if (infgram_drafter_enabled_) {
        res.infgram_queries = infgram_shadow.queries;
        res.infgram_hits = infgram_shadow.hits;
        res.infgram_ood_skips = infgram_shadow.ood_skips;
        res.infgram_hit_rate = infgram_shadow.hit_rate();
    }
    // W5-PersistV3: copy think-exit tracker telemetry to the result.
    res.think_exit_score = persist_v3_tracker.think_exit_score;
    res.think_entropy_32 = persist_v3_tracker.think_entropy_32;
    res.draft_accept_rate = (req_spec_verified > 0)
        ? (static_cast<float>(req_spec_accepted) / static_cast<float>(req_spec_verified))
        : 0.0f;
    res.think_tokens = persist_v3_tracker.think_tokens;
    // W29-4: DeepConf-CB4 + Self-Certainty read-only telemetry.
    if (deepconf_active && deepconf_coord) {
        res.deepconf_active = true;
        const auto& dctr = deepconf_coord->tracker(0);
        if (dctr.token_count() > 0) {
            res.deepconf_group_conf = dctr.group_conf();
            res.deepconf_lowest_group_conf = dctr.effective_lowest_group_conf();
            res.deepconf_tail_conf = dctr.tail_conf();
            res.deepconf_self_certainty = dctr.mean_self_certainty();
        }
        if (deepconf_entropy_count > 0) {
            res.deepconf_mean_entropy =
                deepconf_entropy_sum / static_cast<double>(deepconf_entropy_count);
        }
    }
    // W7B: populate shadow-only ThinkBrake telemetry when observed with finite values.
    {
        const auto tb_snap = think_brake.snapshot();
        if (tb_snap.has_observation &&
            std::isfinite(tb_snap.last_margin) &&
            std::isfinite(tb_snap.ema_margin)) {
            res.think_brake_margin = static_cast<float>(tb_snap.last_margin);
            res.think_brake_ema_margin = static_cast<float>(tb_snap.ema_margin);
            res.think_brake_ready = tb_snap.triggered_ever;
        }
    }

    total_prompt_tokens_.fetch_add(prompt_ids.size());
    total_prefix_hit_tokens_.fetch_add(actual_reused);
    (void)prefix_telemetry_.record(prompt_ids.size(), actual_reused);
    total_output_tokens_.fetch_add(res.gen_ids.size());
    total_reasoning_tokens_.fetch_add(static_cast<uint64_t>(think_budget.used));
    total_m1_steps_.fetch_add(req_m1_steps);
    if (res.think_forced) total_think_forced_.fetch_add(1);
    if (res.gen_ids.empty()) zero_output_.fetch_add(1);
    total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0));
    total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0));
    if (res.gen_ids.size() > 1) {
        total_decode_tokens_.fetch_add(res.gen_ids.size() - 1);
    }
    if (res.aborted) cancelled_.fetch_add(1);
    else             completed_.fetch_add(1);

    if (!res.aborted) {
        w148b_observe_completion(
            res.prefill_ms, res.decode_ms, res.batch_agg_tok_s,
            res.gen_ids.size(), prompt_ids.size(), actual_reused);
        if (grammar_spec_pack_req && req_gsp_steps > 0) {
            std::fprintf(
                stderr,
                "[grammar_spec_pack] steps=%llu forced=%llu skipped_mtp=%llu early_flush=%llu\n",
                static_cast<unsigned long long>(req_gsp_steps),
                static_cast<unsigned long long>(req_gsp_forced_toks),
                static_cast<unsigned long long>(req_gsp_skipped_mtp_steps),
                static_cast<unsigned long long>(req_gsp_early_flushes));
        }
        if (specsplice_k12_req && req_ss12_steps > 0) {
            std::fprintf(
                stderr,
                "[specsplice_k12] steps=%llu drafted=%llu accepted=%llu mtp_splices=%llu anchor_hits=%llu clamped=%llu\n",
                static_cast<unsigned long long>(req_ss12_steps),
                static_cast<unsigned long long>(req_ss12_drafted),
                static_cast<unsigned long long>(req_ss12_accepted),
                static_cast<unsigned long long>(req_ss12_mtp_splices),
                static_cast<unsigned long long>(req_ss12_anchor_hits),
                static_cast<unsigned long long>(req_ss12_clamped));
        }
        engine_.dump_mtp_profile();
        const std::string l_client = client_name.empty() ? (is_anthropic ? "anthropic-api" : "openai-api") : client_name;
        live_monitor_.record_ledger_turn(
            l_client,
            static_cast<uint64_t>(actual_reused),
            static_cast<uint64_t>(prompt_ids.size()),
            static_cast<uint64_t>(res.gen_ids.size()),
            res.decode_ms / 1000.0,
            static_cast<double>(evict_planner_.t_m1_ms),
            req_mtp_accepted_toks,
            req_clm_accepted_toks);
    }

    LiveTelemetry::RequestRecord rec;
    rec.id = rid;
    rec.ts_ms = LiveTelemetry::now_ms();
    rec.api = is_anthropic ? "anthropic" : "openai";
    rec.in_tokens = prompt_ids.size();
    rec.prefix_hit = actual_reused;
    rec.out_tokens = res.gen_ids.size();
    rec.prefill_ms = res.prefill_ms;
    rec.decode_ms = res.decode_ms;
    rec.spec_steps = static_cast<int>(req_spec_steps);
    rec.spec_accepted = static_cast<int>(req_spec_consumed);
    rec.finish_reason = res.console_aborted ? "console_abort" : res.finish_reason;
    rec.stream = is_stream;
    log_ring_.push("request", {
        {"rid", rid},
        {"api", is_anthropic ? "anthropic" : "openai"},
        {"in_tokens", rec.in_tokens},
        {"prefix_hit", rec.prefix_hit},
        {"out_tokens", rec.out_tokens},
        {"prefill_ms", rec.prefill_ms},
        {"decode_ms", rec.decode_ms},
        {"finish_reason", rec.finish_reason},
        {"stream", is_stream},
        {"batch_size", res.batch_size},
        {"batch_size_avg", res.batch_size_avg},
        {"batch_mode", res.batch_mode},
        {"batch_agg_tok_s", res.batch_agg_tok_s},
        {"batch_steps", res.batch_steps},
        {"batch_shared_prefix_len", res.batch_shared_prefix_len},
        {"non_batch_reason", res.non_batch_reason.empty() ? "none" : res.non_batch_reason},
        {"queue_ms", res.queue_ms},
        {"coalesce_wait_ms", res.coalesce_wait_ms},
        {"park_ms", res.park_ms}
    });
    telemetry_.record_history(std::move(rec));
    {
        std::lock_guard<std::mutex> lk(recent_effort_mtx_);
        if (recent_efforts_.size() >= 64) {
            recent_efforts_.clear();
        }
        recent_efforts_[rid] = params.persistent_mode ? std::string("persistent") : params.reasoning_effort;
    }

    res.clm_hit_pct = (req_clm_hits > 0)
        ? (double(req_clm_accepts) / double(req_clm_hits)) * 100.0
        : 0.0;
    if (live_turn_seq > 0) {
        live_batch.flush();
        live_monitor_.finish_turn(
            live_turn_seq,
            res.console_aborted ? "console_abort" : (res.aborted ? "cancelled" : res.finish_reason),
            res.prefill_ms,
            res.decode_ms,
            res.gen_ids.size(),
            static_cast<size_t>(std::max(0, think_budget.used)),
            static_cast<size_t>(req_spec_verified),
            static_cast<size_t>(req_spec_accepted),
            res.clm_hit_pct);
        gen_turn_guard.dismiss();
    }

    // Promote to TOOL_WAIT_HOT strictly inside the TurnGate lease (tw_turn_guard destructs
    // before lease releases), so an already-queued request cannot sneak in ahead of promotion.
    if (toolwait_preempt_enabled() && tw_turn_guard.active && !is_guest_run &&
        !res.aborted && !res.preempted && !res.console_aborted && has_tools) {
        std::string tw_check_text;
        if (!forced_tool_name.empty() && !params.start_in_think) {
            tw_check_text = "[TOOL_CALLS]" + forced_tool_name + "[ARGS]";
        }
        tw_check_text += raw_text;
        std::string dummy_r, dummy_c;
        nlohmann::json parsed_tw_calls;
        parse_mistral5_response(tw_check_text, dummy_r, dummy_c, parsed_tw_calls, "tw_", &tools);
        if (parsed_tw_calls.is_array() && !parsed_tw_calls.empty()) {
            tw_turn_guard.finish_reason = "tool_calls";
            tw_turn_guard.ttl_ms = toolwait_ttl_ms_from_env();
            std::lock_guard<std::mutex> lk(last_turn_sess_mtx_);
            last_turn_sess_.erase(rid);
        }
    }

    return res;
}

bool NemoChonkHttpServer::batch_coalesce_active() const {
    using EngT = std::decay_t<decltype(engine_)>;
    if constexpr (!engine_supports_batch_decode<EngT>()) {
        return false;
    } else {
        const int coalesce_ms = resolve_batch_coalesce_ms();
        return coalesce_ms > 0 &&
               batch_circuit_breaker_.allow(scheduler_now_ms()) &&
               engine_batch_route_reject_reason(engine_)[0] == '\0';
    }
}

int NemoChonkHttpServer::batch_cohort_cap() const noexcept {
    return std::clamp(engine_max_batch_slots(engine_), 1, kBatchCoalesceMaxSlots);
}

bool NemoChonkHttpServer::live_exact_reusable(const std::vector<int64_t>& prompt_ids,
                                              const NemoChonkGenParams& params) {
    if (prompt_ids.size() < kLiveExactReuseMinPromptTokens) return false;
    if (params.response_format.active() || !params.cache_breakpoints.empty()) return false;
    if (!engine_.is_initialized() || engine_.in_guest_mode()) return false;
    if (engine_.current_seq_len() != static_cast<int>(prompt_ids.size())) return false;
    const int vocab_size = engine_.config().vocab_size;
    const Hash128 decensor_now = engine_.active_decensor_hash_val();
    const auto lora_now = engine_.active_runtime_lora_snapshot();
    const int ring_slot_now = engine_.gdp_ring_slot();
    bool req_v4_skip = false;
    const auto req_v4_tier = resolve_canonical_v4_key_from_params(
        params, engine_.v4_none_adaptive(), engine_.v4_skip_on_effort_none(), req_v4_skip);
    std::lock_guard<std::mutex> lk(live_exact_mtx_);
    if (!live_exact_valid_) return false;
    if (live_exact_tokens_.size() != prompt_ids.size()) return false;
    if (live_exact_logits_.size() != static_cast<size_t>(std::max(0, vocab_size))) return false;
    if (live_exact_tokens_ != prompt_ids) return false;
    if (!(live_exact_decensor_ == decensor_now)) return false;
    if (live_exact_lora_name_ != lora_now.name || live_exact_lora_phase_ != lora_now.phase) return false;
    if (live_exact_ring_slot_ != ring_slot_now) return false;
    if (!live_exact_v4_key_matches(live_exact_v4_tier_, live_exact_v4_skip_, req_v4_tier, req_v4_skip)) return false;
    const bool phase_sensitive = engine_.has_slot0() || engine_.has_slot1() ||
                                 !lora_now.name.empty() || engine_.has_decensor();
    if (phase_sensitive && live_exact_expect_think_ != params.start_in_think) return false;
    // Wave-56 Phase-A: token-only exact-logit reuse must never cross a media change. Media on
    // either side without a matching media identity disables reuse (plan W55 §3 "Live logits").
    if (params.has_media || live_exact_has_media_) {
        if (!(params.has_media && live_exact_has_media_ && params.media_identity == live_exact_media_identity_)) return false;
        if (params.media_identity.is_zero()) return false;   // media without an identity: fail closed
    }
    return true;
}

void NemoChonkHttpServer::live_exact_record(const std::vector<int64_t>& prompt_ids, bool expect_think,
                                            const NemoChonkGenParams& params) {
    const float* logits = engine_.host_logits();
    const int vocab_size = engine_.config().vocab_size;
    const auto lora_now = engine_.active_runtime_lora_snapshot();
    const Hash128 decensor_now = engine_.active_decensor_hash_val();
    const int ring_slot_now = engine_.gdp_ring_slot();
    bool rec_v4_skip = false;
    const auto rec_v4_tier = resolve_canonical_v4_key_from_params(
        params, engine_.v4_none_adaptive(), engine_.v4_skip_on_effort_none(), rec_v4_skip);
    std::lock_guard<std::mutex> lk(live_exact_mtx_);
    live_exact_valid_ = false;
    live_exact_tokens_.clear();
    live_exact_logits_.clear();
    if (!logits || vocab_size <= 0 || prompt_ids.size() < kLiveExactReuseMinPromptTokens) return;
    live_exact_tokens_ = prompt_ids;
    live_exact_logits_.assign(logits, logits + vocab_size);
    live_exact_lora_name_ = lora_now.name;
    live_exact_lora_phase_ = lora_now.phase;
    live_exact_decensor_ = decensor_now;
    live_exact_ring_slot_ = ring_slot_now;
    live_exact_expect_think_ = expect_think;
    live_exact_has_media_ = params.has_media;                 // Wave-56 Phase-A
    live_exact_media_identity_ = params.media_identity;
    live_exact_v4_tier_ = rec_v4_tier;
    live_exact_v4_skip_ = rec_v4_skip;
    live_exact_valid_ = true;
}

void NemoChonkHttpServer::live_exact_clear() {
    std::lock_guard<std::mutex> lk(live_exact_mtx_);
    live_exact_valid_ = false;
    live_exact_tokens_.clear();
    live_exact_logits_.clear();
    live_exact_has_media_ = false;                            // Wave-56 Phase-A
    live_exact_media_identity_ = {};
    live_exact_v4_tier_ = hf::nemochonk::v4_nested::V4EffortTier::Medium;
    live_exact_v4_skip_ = false;
}

void NemoChonkHttpServer::record_batch_row_stats(const BatchCoalesceJob& job,
                                                 const NemoChonkGenResult& res,
                                                 size_t actual_reused,
                                                 bool count_prefill_time)
{
    const size_t prompt_tokens = job.prompt_ids ? job.prompt_ids->size() : 0;
    total_prompt_tokens_.fetch_add(prompt_tokens);
    total_prefix_hit_tokens_.fetch_add(actual_reused);
    (void)prefix_telemetry_.record(prompt_tokens, actual_reused);
    total_output_tokens_.fetch_add(res.gen_ids.size());
    total_reasoning_tokens_.fetch_add(static_cast<uint64_t>(std::max(0, res.reasoning_tokens)));
    if (res.think_forced) total_think_forced_.fetch_add(1);
    if (res.gen_ids.empty()) zero_output_.fetch_add(1);
    if (count_prefill_time) total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0));
    total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0));
    if (res.gen_ids.size() > 1) total_decode_tokens_.fetch_add(res.gen_ids.size() - 1);
    if (res.aborted) cancelled_.fetch_add(1);
    else             completed_.fetch_add(1);

    const std::string client = job.client_name.empty()
        ? (job.is_anthropic ? "anthropic-api" : "openai-api")
        : job.client_name;
    if (!res.aborted) {
        w148b_observe_completion(
            res.prefill_ms, res.decode_ms, res.batch_agg_tok_s,
            res.gen_ids.size(), prompt_tokens, actual_reused);
        live_monitor_.record_ledger_turn(
            client,
            static_cast<uint64_t>(actual_reused),
            static_cast<uint64_t>(prompt_tokens),
            static_cast<uint64_t>(res.gen_ids.size()),
            res.decode_ms / 1000.0,
            0.0,
            0,
            0);
    }

    const std::shared_ptr<const RuntimeConfig> rc = job.rc ? job.rc : rt_cfg_.load();
    if (clm_ && rc->turbo >= 2 && rc->clm_spec &&
        !should_skip_clm_learning_for_result(res) && res.gen_ids.size() >= 6 && job.prompt_ids) {
        const size_t p_ctx = std::min<size_t>(12u, prompt_tokens);
        const size_t p_off = prompt_tokens - p_ctx;
        std::vector<int32_t> rec_ids32;
        rec_ids32.reserve(p_ctx + res.gen_ids.size());
        for (size_t i = 0; i < p_ctx; ++i) {
            rec_ids32.push_back(static_cast<int32_t>((*job.prompt_ids)[p_off + i]));
        }
        for (int64_t t : res.gen_ids) rec_ids32.push_back(static_cast<int32_t>(t));
        clm_->record_committed_tokens(rec_ids32.data(), rec_ids32.size(), job.params.clm_scope_id, p_ctx);
        if (rc->clm_autosave && !cfg_.clm_path.empty() && !clm_save_disabled_) {
            const int save_every = std::max(1, cfg_.clm_autosave_every);
            if (clm_requests_since_save_.fetch_add(1, std::memory_order_relaxed) + 1 >= save_every) {
                clm_requests_since_save_.store(0, std::memory_order_relaxed);
                trigger_clm_async_save();
            }
        }
    }

    LiveTelemetry::RequestRecord rec;
    rec.id = job.rid;
    rec.ts_ms = LiveTelemetry::now_ms();
    rec.api = job.is_anthropic ? "anthropic" : "openai";
    rec.in_tokens = prompt_tokens;
    rec.prefix_hit = actual_reused;
    rec.out_tokens = res.gen_ids.size();
    rec.prefill_ms = res.prefill_ms;
    rec.decode_ms = res.decode_ms;
    rec.spec_steps = 0;
    rec.spec_accepted = 0;
    rec.finish_reason = res.console_aborted ? "console_abort" : res.finish_reason;
    rec.stream = false;
    log_ring_.push("request", {
        {"rid", job.rid},
        {"api", rec.api},
        {"in_tokens", rec.in_tokens},
        {"prefix_hit", rec.prefix_hit},
        {"out_tokens", rec.out_tokens},
        {"prefill_ms", rec.prefill_ms},
        {"decode_ms", rec.decode_ms},
        {"finish_reason", rec.finish_reason},
        {"stream", false},
        {"batch_size", res.batch_size},
        {"batch_size_avg", res.batch_size_avg},
        {"batch_mode", res.batch_mode},
        {"batch_agg_tok_s", res.batch_agg_tok_s},
        {"batch_steps", res.batch_steps},
        {"batch_shared_prefix_len", res.batch_shared_prefix_len},
        {"non_batch_reason", res.non_batch_reason.empty() ? "none" : res.non_batch_reason},
        {"queue_ms", res.queue_ms},
        {"coalesce_wait_ms", res.coalesce_wait_ms},
        {"park_ms", res.park_ms}
    });
    telemetry_.record_history(std::move(rec));
    {
        std::lock_guard<std::mutex> lk(recent_effort_mtx_);
        if (recent_efforts_.size() >= 64) {
            recent_efforts_.clear();
        }
        recent_efforts_[job.rid] = job.params.persistent_mode ? std::string("persistent") : job.params.reasoning_effort;
    }
}

void NemoChonkHttpServer::run_cohort_batch(
    const std::vector<BatchCoalesceJob*>& members,
    std::chrono::steady_clock::time_point cohort_close_tp)
{
    const int B = static_cast<int>(members.size());
    std::atomic<bool> bg_preempted{false};
    const RequestPriority prio = members.front()->params.priority;
    size_t actual_reused = 0;
    size_t shared_prefix_len = 0;

    struct BatchRow {
        BatchCoalesceJob* job = nullptr;
        const NemoChonkGenParams* p = nullptr;
        NemoChonkGenResult res;
        std::vector<int64_t> gen_ids;
        std::string raw_text;
        std::string content_tail;
        std::string think_tail;
        std::string think_loop_reason;
        ThinkBudget tb;
        ThinkQuotedCloseGuard quoted_close_guard{false};
        PersistentContentLoopGuard loop_guard;
        PersistentContentLoopGuard think_loop_guard;
        std::vector<int64_t> force_toks;
        std::vector<int32_t> bias_ids;
        std::vector<float> bias_vals;
        uint64_t rng = 0;
        int64_t pending = 0;
        size_t force_pos = 0;
        int emitted = 0;
        int max_new = 0;
        int suffix_len = 0;
        int mtp_suffix_len = 0;
        int slot = 0;
        uint64_t steps = 0;
        bool greedy = true;
        bool finished = false;
        bool needs_fallback = false;
        bool think_loop_force_close = false;
        bool think_loop_recovered = false;
        bool prompt_echo_warned = false;
        hf::nemochonk::w118::ThinkHardClose w118_hc;  // Wave-118 Track C (B1/B2/B3 + ordinal runaway)
        bool pending_from_spec = false; // pending is the bonus/correction token of a drafted round
        bool has_pending_lp = false;
        TokenLogprobEntry pending_lp;   // logprobs of `pending` when the request asked for them
        // W29-4: DeepConf-CB4 + Self-Certainty per-slot state (inactive by default).
        bool deepconf_active = false;
        bool deepconf_prune_active = false;
        double deepconf_tau = 0.0;
        uint32_t deepconf_min_tokens = 64;
        double deepconf_entropy_sum = 0.0;
        uint64_t deepconf_entropy_count = 0;
        bool has_pending_dc_lp = false;
        int64_t pending_dc_token = -1;
        DeepConfEntryLps pending_dc_lp;
    };

    std::vector<BatchRow> rows;
    rows.reserve(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        rows.emplace_back();
        BatchRow& r = rows.back();
        r.job = members[static_cast<size_t>(i)];
        r.p = &r.job->params;
        r.slot = i;
        r.res.batch_size = B;
        r.res.batch_size_avg = static_cast<double>(B);
        r.res.batch_mode = format_batch_mode(false, B);
        r.res.park_ms = std::max(0.0, std::chrono::duration<double, std::milli>(
            cohort_close_tp - r.job->join_tp).count());
        r.res.coalesce_wait_ms = r.res.park_ms;
        r.res.coalesce_window_wait_ms = 0.0;
    }

    // W29-4: configure one DeepConf coordinator for the coalesced cohort only when
    // at least one member opted in (per-request deepconf or NEFON_DEEPCONF_ENABLE=1).
    const bool deepconf_env_enabled = deepconf_env_flag_enabled();
    const double deepconf_env_tau = deepconf_env_tau_value();
    std::unique_ptr<dc::DeepConfBatchCoordinator<8>> deepconf_coord;
    {
        bool any_deepconf = false;
        for (BatchRow& r : rows) {
            const NemoChonkGenParams& p = *r.p;
            r.deepconf_active = p.deepconf || deepconf_env_enabled;
            const double req_tau =
                (std::isfinite(p.deepconf_tau) && p.deepconf_tau > 0.0) ? p.deepconf_tau : 0.0;
            r.deepconf_tau = (req_tau > 0.0)
                ? req_tau
                : ((deepconf_env_tau > 0.0)
                       ? deepconf_env_tau
                       : (deepconf_env_enabled ? kDeepConfServerDefaultTau : 0.0));
            r.deepconf_prune_active = r.deepconf_active && r.deepconf_tau > 0.0 &&
                ((p.deepconf_prune && req_tau > 0.0) || deepconf_env_enabled) &&
                deepconf_prune_allowed(p, /*n=*/1, /*active_batch_size=*/B);
            r.deepconf_min_tokens =
                static_cast<uint32_t>(std::clamp(p.deepconf_min_tokens, 0, 4096));
            any_deepconf = any_deepconf || r.deepconf_active;
        }
        if (any_deepconf) {
            dc::DeepConfCoordinatorConfig dcfg;
            deepconf_coord = std::make_unique<dc::DeepConfBatchCoordinator<8>>(dcfg);
            for (BatchRow& r : rows) {
                if (!r.deepconf_active || r.slot < 0 || r.slot >= 8) continue;
                dc::DeepConfTrackerConfig tcfg;
                tcfg.window = static_cast<uint32_t>(
                    std::clamp(r.p->deepconf_window, 1, static_cast<int>(dc::kDeepConfMaxWindow)));
                tcfg.tail_n = std::max<uint32_t>(1u, std::min<uint32_t>(64u, tcfg.window));
                tcfg.min_tokens = r.deepconf_min_tokens;
                deepconf_coord->tracker(r.slot).reconfigure(tcfg);
                if (r.deepconf_prune_active && r.deepconf_tau > 0.0) {
                    deepconf_coord->set_explicit_threshold(r.deepconf_tau);
                }
            }
        }
    }

    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto all_members_cancelled = [&]() -> bool {
        for (const BatchCoalesceJob* j : members) {
            if (!(j->cancel_check && j->cancel_check())) return false;
        }
        return true;
    };
    auto cohort_cancel = [&]() -> bool {
        if (should_yield_generate(stop_requested_.load(std::memory_order_relaxed),
                                  bg_preempted.load(std::memory_order_acquire),
                                  false)) {
            return true;
        }
        return all_members_cancelled();
    };
    auto note_engine_failure = [&]() {
        batch_telemetry_.record_fallback();
        const bool opened = batch_circuit_breaker_.record_failure(scheduler_now_ms());
        if (opened) {
            std::fprintf(stderr,
                         "[NemoChonkServer] batch coalescing entering temporary cooldown "
                         "(fail_streak=%llu, remaining_ms=%llu; auto-recovers)\n",
                         static_cast<unsigned long long>(batch_circuit_breaker_.fail_streak()),
                         static_cast<unsigned long long>(
                             batch_circuit_breaker_.cooldown_remaining_ms(scheduler_now_ms())));
            std::fflush(stderr);
        }
    };

    {
        const auto queue_tp0 = std::chrono::steady_clock::now();
        const uint32_t cohort_hint = cohort_srpt_work_hint(members); // shared prompt counted once
        PriorityTurnGate::QueueMeta cohort_qmeta;
        if (!members.empty() && members.front()) {
            const BatchCoalesceJob* fm = members.front();
            cohort_qmeta.req_id = fm->rid;
            cohort_qmeta.session_id = LiveSessionMonitor::sanitize_session_id(fm->params.session_id);
            cohort_qmeta.client = fm->client_name.empty()
                ? (fm->is_anthropic ? "anthropic-api" : "openai-api")
                : fm->client_name;
            cohort_qmeta.effort = fm->params.effective_reasoning_effort.empty()
                ? fm->params.reasoning_effort
                : fm->params.effective_reasoning_effort;
            cohort_qmeta.prompt_tokens = fm->prompt_ids ? fm->prompt_ids->size() : 0;
        }
        PriorityTurnGate::Lease lease = turn_gate_.acquire(
            prio, cohort_cancel, 25, false, &bg_preempted, cohort_hint, std::move(cohort_qmeta));
        const double queue_ms = ms_since(queue_tp0);
        for (BatchRow& r : rows) {
            r.res.queue_ms = queue_ms;
        }
        if (!lease) {
            const bool preempt = bg_preempted.load(std::memory_order_acquire);
            for (BatchRow& r : rows) {
                r.res.aborted = true;
                r.res.preempted = preempt;
                r.res.finish_reason = "stop";
                r.finished = true;
                cancelled_.fetch_add(1);
                zero_output_.fetch_add(1);
            }
            for (BatchRow& r : rows) r.job->result = std::move(r.res);
            return;
        }

        struct VramRefreshOnExit {
            NemoChonkHttpServer& self;
            bool enabled = false;
            ~VramRefreshOnExit() noexcept {
                if (enabled &&
                    !self.busy_.load(std::memory_order_relaxed) &&
                    !self.stop_requested_.load(std::memory_order_relaxed)) {
                    self.refresh_vram_snapshot();
                }
            }
        } vram_refresh{*this, engine_.is_initialized()};
        BusyGuard busy(busy_);
        LiveTelemetry::ActiveGuard active(telemetry_);
        struct GpuDutyGuard {
            GpuTelemetryMonitor& g;
            explicit GpuDutyGuard(GpuTelemetryMonitor& m) noexcept : g(m) { g.set_busy(true); }
            ~GpuDutyGuard() noexcept { g.set_busy(false); }
        } gpu_duty(gpu_telemetry_);
        const uint64_t lead_turn_seq = members.front()->live_turn_seq;
        struct ActiveCtlGuard {
            std::atomic<uint64_t>& ctl;
            std::atomic<uint64_t>& seq_out;
            uint64_t seq;
            ActiveCtlGuard(std::atomic<uint64_t>& c, std::atomic<uint64_t>& so, uint64_t s) noexcept
                : ctl(c), seq_out(so), seq(s) {
                if (seq > 0) {
                    ctl.store(seq << 2, std::memory_order_release);
                    seq_out.store(seq, std::memory_order_release);
                }
            }
            ~ActiveCtlGuard() noexcept {
                if (seq > 0) {
                    uint64_t cur = ctl.load(std::memory_order_acquire);
                    while ((cur >> 2) == seq && !ctl.compare_exchange_weak(
                               cur, 0ULL, std::memory_order_acq_rel, std::memory_order_acquire)) {}
                    uint64_t expected = seq;
                    (void)seq_out.compare_exchange_strong(expected, 0ULL, std::memory_order_acq_rel);
                }
            }
        } active_ctl_guard(active_ctl_, active_turn_seq_, lead_turn_seq);
        (void)cudaSetDevice(cfg_.device_id);
        AtomicToolPinLeaseGuard tool_pin_guard(engine_);
        ToolTombstoneLeaseGuard tool_tombstone_guard(engine_);

        try {
            const BatchCoalesceJob* lead = members.front();
            const NemoChonkGenParams& lp = lead->params;
            const std::vector<int64_t>& prompt = *lead->prompt_ids;
            const int P = static_cast<int>(prompt.size());
            shared_prefix_len = prompt.size();
            if (hf::nemochonk::tool_pin::atomic_tool_schema_enabled()) {
                engine_.set_atomic_tool_pins(
                    hf::nemochonk::tool_pin::build_atomic_tool_pin_ranges_from_tokens(
                        prompt.data(), static_cast<int>(prompt.size()),
                        [&](int64_t tid) { return tok_.decode_one(tid, false); }));
            }

            if (engine_.has_runtime_lora() && engine_.session_parking_enabled() &&
                engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
                const auto& lnames = engine_.runtime_lora_names();
                const bool adapter_valid = lp.lora_adapter.empty() ||
                    (std::find(lnames.begin(), lnames.end(), lp.lora_adapter) != lnames.end() &&
                     lp.lora_phase_override <= 2);
                if (adapter_valid) {
                    LoRAPhaseGate req_phase = LoRAPhaseGate::All;
                    if (!lp.lora_adapter.empty()) {
                        req_phase = (lp.lora_phase_override >= 0 && lp.lora_phase_override <= 2)
                            ? static_cast<LoRAPhaseGate>(lp.lora_phase_override)
                            : engine_.runtime_lora_phase_gate(lp.lora_adapter);
                    }
                    const auto cur_lora = engine_.active_runtime_lora_snapshot();
                    if (cur_lora.name != lp.lora_adapter || cur_lora.phase != req_phase) {
                        const int parked = engine_.park_current_session();
                        if (parked >= 0) {
                            engine_.set_pending_hot_resume_slot(parked);
                        }
                    }
                }
            }
            if (!engine_.set_active_runtime_lora(lp.lora_adapter, lp.lora_phase_override)) {
                throw std::runtime_error("Unknown runtime LoRA adapter '" + lp.lora_adapter + "'");
            }
            engine_.set_lora_expect_think(lp.start_in_think);
            last_expect_think_.store(lp.start_in_think, std::memory_order_relaxed);

            const bool live_exact = live_exact_reusable(prompt, lp);
            if (!live_exact) {
                live_exact_clear();
            }

            int cohort_max_tokens = 0;
            for (const BatchCoalesceJob* j : members) {
                cohort_max_tokens = std::max(cohort_max_tokens, j->params.max_tokens);
            }
            if (!live_exact && engine_.session_parking_enabled()) {
                const SessionDecision sdec = engine_.classify_session_request(
                    prompt.data(), prompt.size(), cohort_max_tokens);
                if (sdec.action == SessionAction::ResumeParked) {
                    if (engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
                        (void)engine_.park_current_session(sdec.parked_slot);
                    }
                    if (!engine_.resume_parked_session(sdec.parked_slot, prompt.data(), prompt.size())) {
                        engine_.reset_sequence();
                    }
                } else if (sdec.action != SessionAction::HotExtend) {
                    if (engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
                        const int parked = engine_.park_current_session();
                        if (parked >= 0) {
                            engine_.set_pending_hot_resume_slot(parked);
                        }
                    }
                }
            }

            const int V = engine_.config().vocab_size;
            std::vector<int32_t> prompt_ids32(prompt.size());
            for (size_t i = 0; i < prompt.size(); ++i) {
                prompt_ids32[i] = static_cast<int32_t>(prompt[i]);
            }
            size_t raw_prefix_hit = 0;
            if (live_exact) {
                raw_prefix_hit = prompt.size() - 1;
            } else {
                raw_prefix_hit = engine_prefix_match_len(engine_, prompt_ids32, prompt);
            }
            const NemoChonkPrefillPlan prefill_plan =
                plan_nemochonk_prefill(prompt.size(), raw_prefix_hit, engine_.current_seq_len());
            const size_t prefix_hit = prefill_plan.prefix_hit;
            actual_reused = prefix_hit;
            if (mult_kv_shadow_.enabled()) {
                log_mult_kv_shadow(lead->rid, prompt.data(), prompt.size(), prefix_hit);
            }

            telemetry_.begin_prefill(lead->rid, lead->is_anthropic, prompt.size());
            telemetry_.set_prefill_base(prefix_hit, prompt.size());
            for (const BatchRow& r : rows) {
                if (r.job->live_turn_seq > 0) {
                    live_monitor_.assign_slot(r.job->live_turn_seq, r.slot, /*mark_prefill=*/false);
                    live_monitor_.mark_prefill_base(r.job->live_turn_seq, prefix_hit);
                }
            }

            const auto tp0 = std::chrono::steady_clock::now();
            bool ckpt_evicted = false;
            if (!live_exact) {
                live_exact_clear();
                if (prefill_plan.reset_before_prefill) {
                    // Wave-120 B: shared solo prefill of the cohort lead; defer for W119b-A when eligible.
                    engine_reset_before_prefill(engine_, prompt.data(), static_cast<int>(prompt.size()), nullptr);
                } else if (prefill_plan.eval_start > 0 &&
                           static_cast<int>(prefill_plan.eval_start) < engine_.current_seq_len()) {
                    engine_.truncate_to(static_cast<int>(prefill_plan.eval_start));
                }
                const int suf_len = static_cast<int>(prompt.size() - prefill_plan.eval_start);
                const bool yield_at_boundary = prefill_boundary_cancel_only(prio);
                const auto snapshot_cohort_prefix = [&]() {
                    if (!yield_at_boundary || !bg_preempted.load(std::memory_order_acquire) ||
                        engine_.current_seq_len() <= 0) {
                        return;
                    }
                    const size_t committed = static_cast<size_t>(engine_.current_seq_len());
                    engine_.capture_prefix_snapshot();
                    const auto& bps = lead->params.cache_breakpoints;
                    if (!bps.empty()) {
                        std::vector<int> done_bps;
                        for (int bp : bps) {
                            if (bp > 0 && static_cast<size_t>(bp) <= committed) done_bps.push_back(bp);
                        }
                        if (!done_bps.empty()) {
                            (void)engine_.pin_prefix_boundaries(prompt.data(), committed, done_bps);
                        }
                    }
                };
                try {
                    if (suf_len > 0) {
                        bool got_prefill_logits = false;
                        (void)engine_eval_prefill(
                            engine_,
                            prompt_ids32.data() + prefill_plan.eval_start,
                            prompt.data() + prefill_plan.eval_start,
                            suf_len,
                            static_cast<int>(prefill_plan.eval_start),
                            true,
                            got_prefill_logits,
                            cohort_cancel,
                            yield_at_boundary);
                    }
                    engine_.reset_mtp_profile();
                    ckpt_evicted = engine_.last_prefill_ckpt_evicted();
                    actual_reused = std::min<size_t>(
                        std::max(0, engine_.last_prefill_reused()), prompt.size());
                } catch (const NemoChonkCancelled&) {
                    snapshot_cohort_prefix();
                    throw;
                }
                if (cohort_cancel()) {
                    snapshot_cohort_prefix();
                    throw NemoChonkCancelled();
                }
            }
            const double prefill_ms = ms_since(tp0);
            if (cohort_cancel()) {
                throw NemoChonkCancelled();
            }

            telemetry_.mark_prefill_done(actual_reused, 1);
            if (lead_turn_seq > 0) {
                (void)live_monitor_.record_prefix_xray(
                    lead_turn_seq,
                    prompt.data(),
                    prompt.size(),
                    actual_reused,
                    ckpt_evicted,
                    [this](int64_t tid) { return tok_.decode_one(tid, false); },
                    prefill_ms);
            }
            std::vector<LiveSessionMonitor::StreamBatch> row_batches;
            row_batches.reserve(rows.size());
            for (const BatchRow& r : rows) {
                if (r.job->live_turn_seq > 0) {
                    live_monitor_.mark_prefill_done(
                        r.job->live_turn_seq, actual_reused, prefill_ms, r.p->start_in_think);
                }
                row_batches.emplace_back(
                    r.job->live_turn_seq > 0 ? &live_monitor_ : nullptr, r.job->live_turn_seq);
            }

            const float* const tail_logits = live_exact ? live_exact_logits_.data() : engine_.host_logits();
            if (!tail_logits) {
                throw std::runtime_error("batch coalescing: shared prefill produced no logits");
            }
            const int32_t banned_tok =
                (tok_.tool_calls_id() >= 0 && tok_.tool_calls_id() < V)
                    ? static_cast<int32_t>(tok_.tool_calls_id())
                    : -1;
            const RequestEffortPlan lp_plan = resolve_request_effort_plan(
                lp.reasoning_effort, lp.effective_reasoning_effort);
            const int32_t banned_tok2 = resolve_think_open_ban(lp_plan.effective_effort, tok_.think_open_id(), V);
            float lp_eff_s = 0.50f, lp_auto_tau = 0.635f;
            const auto lp_eff_tier = resolve_v4_effort_scalar_and_tau(
                lp_plan.effective_effort, lp.persistent_mode, lp_eff_s, lp_auto_tau);
            GreedyBanGuard ban_guard(engine_, banned_tok, banned_tok2, lp_eff_s, lp_auto_tau, lp_eff_tier);

            const int ctx_cap = effective_max_ctx();
            const int suffix_cap = engine_batch_suffix_cap(engine_);
            const bool loop_guard_enabled = resolve_content_loop_guard_from_env();
            const bool loop_ws_norm_enabled =
                loop_guard_enabled && resolve_content_loop_ws_norm_from_env();
            const bool loop_mutated_suffix_enabled =
                loop_guard_enabled && resolve_content_loop_mutated_suffix_from_env();
            const int64_t think_open = tok_.think_open_id();
            const int64_t think_close = tok_.think_close_id();
            const bool mask_reserved = engine_.mask_reserved_992_995();
            const int32_t eos_id = static_cast<int32_t>(tok_.eos_token_id());
            const auto decode_piece = [this](int64_t tid) {
                return tok_.decode_one(tid, /*skip_special_tokens=*/false);
            };
            DeepConfEntryLps shared_init_dc;
            if (deepconf_coord) {
                shared_init_dc = deepconf_lps_from_logits(tail_logits, V, -1);
            }

            for (BatchRow& r : rows) {
                int cap_new = std::min(r.p->max_tokens, ctx_cap - P - 1);
                if (suffix_cap > 0) cap_new = std::min(cap_new, suffix_cap);
                r.max_new = std::max(1, cap_new);
                r.tb = ThinkBudget::make(
                    lp.start_in_think, r.p->think_budget, r.p->client_think_budget, r.max_new, tok_, false);
                r.quoted_close_guard.reset(think_quoted_close_guard_enabled());
                r.think_loop_guard.allow_tool_call_latch = false;
                r.think_loop_guard.inline_ordinal_enabled = true;
                r.think_loop_guard.fast_short_loop_enabled = true;
                r.think_loop_guard.ws_norm_enabled = false;
                r.w118_hc.configure(
                    loop_guard_enabled &&
                        hf::nemochonk::w118::parse_hardclose_switch(hf::env::get("NEFON_THINK_LOOP_HARDCLOSE")),
                    hf::nemochonk::w118::resolve_think_safety_cap(
                        r.p->persistent_mode, r.tb.limit,
                        hf::env::get("NEFON_THINK_SAFETY_MAX_TOKENS"),
                        hf::env::get("NEFON_THINK_SAFETY_MAX_TOKENS_PERSISTENT")));
                if (loop_guard_enabled) {
                    r.loop_guard.allow_tool_call_latch = false;
                    r.loop_guard.ws_norm_enabled = loop_ws_norm_enabled;
                    r.loop_guard.mutated_suffix_enabled = loop_mutated_suffix_enabled;
                    r.loop_guard.seed_prompt_echo_from_mistral_prompt(prompt, tok_, r.p->last_user_text);
                }
                r.greedy = (r.p->temperature <= 1e-6f || r.p->top_k == 1);
                r.rng = *r.job->rng_state;
                r.pending = sample_logits_host(
                    tail_logits, V, *r.p, r.gen_ids, r.rng, banned_tok, banned_tok2, nullptr, mask_reserved, eos_id);
                if (r.p->return_logprobs) {
                    r.pending_lp = compute_token_logprob_host(
                        tail_logits, V, r.pending, r.p->top_logprobs, decode_piece);
                    r.has_pending_lp = true;
                }
                if (r.deepconf_active) {
                    r.pending_dc_lp = shared_init_dc;
                    r.pending_dc_token = r.pending;
                    r.has_pending_dc_lp = r.pending_dc_lp.k > 0;
                }
                if (banned_tok >= 0) {
                    r.bias_ids.push_back(banned_tok);
                    r.bias_vals.push_back(-1e30f);
                }
                if (banned_tok2 >= 0 && banned_tok2 != banned_tok) {
                    r.bias_ids.push_back(banned_tok2);
                    r.bias_vals.push_back(-1e30f);
                }
            }

            std::vector<int32_t> fork_ids(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) fork_ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            engine_fork_batch_slots(engine_, fork_ids.data(), B);

            const auto td0 = std::chrono::steady_clock::now();
            auto finalize_row = [&](BatchRow& r, const char* reason, bool aborted, bool preempted, bool console_aborted) {
                if (r.finished) return;
                r.finished = true;
                r.res.aborted = aborted;
                r.res.preempted = preempted;
                r.res.console_aborted = console_aborted;
                if (reason && reason[0]) r.res.finish_reason = reason;
                r.res.gen_ids = std::move(r.gen_ids);
                r.res.prefill_ms = prefill_ms;
                r.res.decode_ms = ms_since(td0);
                r.res.prefix_hit = actual_reused;
                r.res.actual_reused_tokens = actual_reused;
                r.res.batch_size = B;
                r.res.batch_size_avg = static_cast<double>(B);
                r.res.batch_mode = format_batch_mode(false, B);
                r.res.batch_steps = r.steps;
                if (r.res.decode_ms > 0.0) {
                    r.res.batch_agg_tok_s =
                        static_cast<double>(r.steps * static_cast<uint64_t>(B)) /
                        (r.res.decode_ms / 1000.0);
                }
                if (r.steps > 0) {
                    batch_telemetry_.record_batched(r.res.batch_size_avg, r.res.coalesce_wait_ms, r.res.coalesce_window_wait_ms);
                }
                r.res.batch_shared_prefix_len = shared_prefix_len;
                r.res.reasoning_tokens = r.tb.used;
                r.res.think_forced = r.tb.fired;
                if (r.res.spec_steps > 0) {
                    r.res.mean_draft_k =
                        static_cast<double>(r.res.spec_verified) / static_cast<double>(r.res.spec_steps);
                    r.res.draft_accept_rate = (r.res.spec_verified > 0)
                        ? static_cast<float>(static_cast<double>(r.res.spec_accepted) /
                                             static_cast<double>(r.res.spec_verified))
                        : 0.0f;
                }
                if (r.deepconf_active && deepconf_coord && r.slot >= 0 && r.slot < 8) {
                    r.res.deepconf_active = true;
                    const auto& dctr = deepconf_coord->tracker(r.slot);
                    if (dctr.token_count() > 0) {
                        r.res.deepconf_group_conf = dctr.group_conf();
                        r.res.deepconf_lowest_group_conf = dctr.effective_lowest_group_conf();
                        r.res.deepconf_tail_conf = dctr.tail_conf();
                        r.res.deepconf_self_certainty = dctr.mean_self_certainty();
                    }
                    if (r.deepconf_entropy_count > 0) {
                        r.res.deepconf_mean_entropy = r.deepconf_entropy_sum /
                            static_cast<double>(r.deepconf_entropy_count);
                    }
                }
                *r.job->rng_state = r.rng;
                if (r.job->live_turn_seq > 0) {
                    if (r.slot >= 0 && static_cast<size_t>(r.slot) < row_batches.size()) {
                        row_batches[static_cast<size_t>(r.slot)].flush();
                    }
                    live_monitor_.finish_turn(
                        r.job->live_turn_seq,
                        r.res.console_aborted ? "console_abort" : (r.res.aborted ? "cancelled" : r.res.finish_reason),
                        r.res.prefill_ms,
                        r.res.decode_ms,
                        r.res.gen_ids.size(),
                        static_cast<size_t>(std::max(0, r.tb.used)),
                        static_cast<size_t>(r.res.spec_verified),
                        static_cast<size_t>(r.res.spec_accepted),
                        0.0);
                }
                if (r.res.aborted && r.res.gen_ids.empty() && r.steps == 0) {
                    cancelled_.fetch_add(1);
                    zero_output_.fetch_add(1);
                }
            };

            // allow_force=false for tokens inside a verified burst: the engine has already committed the tokens
            // after them, so a forced close may only start once the burst's last token has been emitted.
            // Its trigger (budget, loop flag, control bit) persists until then.
            auto consume_emitted_token = [&](BatchRow& r, int idx, int64_t tok, int suf_delta,
                                             bool allow_force) -> bool {
                if (tok_.is_stop_token(tok)) {
                    finalize_row(r, "stop", false, false, false);
                    return false;
                }

                r.gen_ids.push_back(tok);
                ++r.emitted;
                if (r.has_pending_lp) {
                    if (r.p->return_logprobs && r.pending_lp.token_id == tok) {
                        r.res.logprobs.push_back(std::move(r.pending_lp));
                    }
                    r.has_pending_lp = false;
                }
                if (r.has_pending_dc_lp) {
                    if (r.deepconf_active && deepconf_coord && r.slot >= 0 && r.slot < 8 &&
                        r.pending_dc_token == tok) {
                        (void)deepconf_push_lps(*deepconf_coord, r.slot, r.pending_dc_lp, V,
                                                r.deepconf_entropy_sum, r.deepconf_entropy_count);
                    }
                    r.has_pending_dc_lp = false;
                }
                const bool was_in_think_before_obs = r.tb.in_think;
                const std::string piece = tok_.decode_one(tok, /*skip_special_tokens=*/false);
                const bool is_think_open_tok = (think_open >= 0 && tok == think_open);
                const bool is_think_close_tok = (think_close >= 0 && tok == think_close);
                const bool suppressed_quoted_close =
                    was_in_think_before_obs && is_think_close_tok &&
                    r.quoted_close_guard.should_suppress_close();
                const bool suppressed_stray_close =
                    !was_in_think_before_obs && is_think_close_tok &&
                    r.quoted_close_guard.should_suppress_stray_close();
                if (suppressed_quoted_close) {
                    r.quoted_close_guard.record_suppressed_close(piece);
                    if (r.tb.enabled) ++r.tb.used;
                } else if (suppressed_stray_close) {
                    // Suppress stray special [/THINK] token outside [THINK].
                } else {
                    r.tb.observe(tok);
                }
                if (!was_in_think_before_obs && r.tb.in_think) {
                    r.quoted_close_guard.reset_context();
                } else if (r.tb.in_think && !suppressed_quoted_close) {
                    r.quoted_close_guard.observe_text(is_think_open_tok ? std::string_view("[THINK]") : std::string_view(piece));
                }
                if (!was_in_think_before_obs && r.tb.in_think) {
                    r.w118_hc.begin_think_segment();
                }
                if (loop_guard_enabled && !was_in_think_before_obs && r.tb.in_think) {
                    r.think_loop_guard.reset();
                    r.think_loop_guard.allow_tool_call_latch = false;
                    r.think_loop_guard.inline_ordinal_enabled = true;
                    r.think_loop_guard.fast_short_loop_enabled = true;
                    r.think_tail.clear();
                    r.think_loop_force_close = false;
                    r.think_loop_recovered = false;
                    r.think_loop_reason.clear();
                }

                if (!suppressed_stray_close) r.raw_text += piece;
                const bool is_content_token =
                    !r.tb.in_think && !is_think_open_tok && !is_think_close_tok;
                if (r.tb.in_think) {
                    if (loop_guard_enabled && !r.think_loop_recovered &&
                        tok != think_open && tok != think_close) {
                        r.think_tail += piece;
                        if (r.think_tail.size() > 2048) {
                            r.think_tail.erase(0, r.think_tail.size() - 2048);
                        }
                        r.think_loop_guard.observe(tok, piece);
                        if (r.think_loop_guard.due_for_check()) {
                            r.think_loop_guard.mark_checked();
                            if (r.think_loop_guard.check(r.think_tail)) {
                                const char* suf = content_loop_trigger_suffix(r.think_loop_guard.last_trigger);
                                r.think_loop_reason = std::string("think_loop:") + (suf && suf[0] ? suf : "exact");
                                r.think_loop_force_close = true;
                                r.think_loop_recovered = true;
                                if (r.job->live_turn_seq > 0) {
                                    live_monitor_.record_loop_guard(
                                        r.job->live_turn_seq, r.think_loop_reason, {}, /*alert=*/true);
                                }
                            }
                        }
                    }
                    if (!r.think_loop_force_close && !r.think_loop_recovered &&
                        tok != think_open && tok != think_close) {
                        const auto w118_trig = r.w118_hc.observe_think(tok, piece);
                        if (w118_trig != hf::nemochonk::w118::HardCloseTrigger::None) {
                            r.think_loop_reason = hf::nemochonk::w118::hard_close_reason(w118_trig);
                            r.think_loop_force_close = true;
                            r.think_loop_recovered = true;
                            if (r.job->live_turn_seq > 0) {
                                live_monitor_.record_loop_guard(
                                    r.job->live_turn_seq, r.think_loop_reason, {}, /*alert=*/true);
                            }
                        }
                    }
                } else if (is_content_token) {
                    r.content_tail += piece;
                    if (r.content_tail.size() > 2048) {
                        r.content_tail.erase(0, r.content_tail.size() - 2048);
                    }
                    if (loop_guard_enabled) {
                        r.loop_guard.observe(tok, piece);
                        if (!r.prompt_echo_warned && r.loop_guard.prompt_echo_warn()) {
                            r.prompt_echo_warned = true;
                            r.res.prompt_echo_warn = true;
                            if (r.job->live_turn_seq > 0) {
                                live_monitor_.record_loop_guard(
                                    r.job->live_turn_seq, "prompt_echo_warn",
                                    ">=256 contiguous prompt tokens", /*alert=*/false);
                            }
                        }
                    }
                }

                telemetry_.add_output_tokens(1, r.tb.in_think ? 1 : 0);
                if (idx >= 0 && static_cast<size_t>(idx) < row_batches.size() && r.job->live_turn_seq > 0) {
                    if (r.tb.in_think && (suppressed_quoted_close || (!is_think_open_tok && !is_think_close_tok))) {
                        row_batches[static_cast<size_t>(idx)].push(piece, {}, 1, 0);
                    } else if (is_content_token) {
                        row_batches[static_cast<size_t>(idx)].push({}, piece, 0, 1);
                    }
                }

                if (!r.p->stop_sequences.empty()) {
                    size_t cut_pos = std::string::npos;
                    std::string matched;
                    if (has_stop_match(r.raw_text, r.p->stop_sequences, cut_pos, matched)) {
                        r.res.matched_stop_sequence = matched;
                        finalize_row(r, "stop", false, false, false);
                        return false;
                    }
                }
                if (loop_guard_enabled && is_content_token) {
                    bool loop_hit = false;
                    if (r.loop_guard.ws_norm_hard_stop()) {
                        r.loop_guard.last_trigger = ContentLoopTrigger::WsNormalized;
                        loop_hit = true;
                    } else if (r.loop_guard.mutated_suffix_hard_stop()) {
                        r.loop_guard.last_trigger = ContentLoopTrigger::MutatedSuffix;
                        loop_hit = true;
                    } else if (r.loop_guard.prompt_echo_hard_stop() && !r.loop_guard.tool_call_active) {
                        r.loop_guard.last_trigger = ContentLoopTrigger::PromptEcho;
                        loop_hit = true;
                    } else if (r.loop_guard.due_for_check()) {
                        r.loop_guard.mark_checked();
                        loop_hit = r.loop_guard.check(r.content_tail);
                    }
                    if (loop_hit) {
                        const bool is_mutated_suffix =
                            (r.loop_guard.last_trigger == ContentLoopTrigger::MutatedSuffix);
                        const bool is_ws_norm =
                            (r.loop_guard.last_trigger == ContentLoopTrigger::WsNormalized) || is_mutated_suffix;
                        const std::string trig = content_loop_trigger_reason(r.loop_guard.last_trigger);
                        r.res.loop_stop_reason = trig.empty() ? std::string("content_loop:exact") : trig;
                        if (is_mutated_suffix) {
                            std::fprintf(stderr,
                                         "[nemochonk][loop-guard] hard-aborted mutated-suffix loop "
                                         "(rid=%llu, kind=%s, period=%d, repeats=%d, div_permille=%d, in_tool_call=%d)\n",
                                         static_cast<unsigned long long>(r.job->rid),
                                         r.loop_guard.mutated_suffix_kind() == 1 ? "motif_streak" : "ngram4_diversity",
                                         r.loop_guard.mutated_suffix_period(),
                                         r.loop_guard.mutated_suffix_repeats(),
                                         r.loop_guard.mutated_suffix_diversity_permille(),
                                         r.loop_guard.tool_call_active ? 1 : 0);
                            std::fflush(stderr);
                        } else if (is_ws_norm) {
                            std::fprintf(stderr,
                                         "[nemochonk][loop-guard] hard-aborted normalized answer loop "
                                         "(rid=%llu, period=%d, norm_bytes=%d, in_tool_call=%d)\n",
                                         static_cast<unsigned long long>(r.job->rid),
                                         r.loop_guard.ws_norm_period(),
                                         r.loop_guard.ws_norm_count(),
                                         r.loop_guard.tool_call_active ? 1 : 0);
                            std::fflush(stderr);
                        }
                        if (r.job->live_turn_seq > 0) {
                            live_monitor_.record_loop_guard(
                                r.job->live_turn_seq, r.res.loop_stop_reason,
                                is_mutated_suffix ? "hard-aborted mutated-suffix loop"
                                                  : (is_ws_norm ? "hard-aborted normalized answer loop" : ""),
                                /*alert=*/true);
                        }
                        finalize_row(r, is_ws_norm ? "stop" : "length", false, false, false);
                        return false;
                    }
                }
                if (r.emitted >= r.max_new || (suffix_cap > 0 && r.suffix_len + 1 + suf_delta > suffix_cap)) {
                    finalize_row(r, "length", false, false, false);
                    return false;
                }
                if (r.deepconf_prune_active && deepconf_coord &&
                    r.slot >= 0 && r.slot < 8) {
                    const auto& dctr = deepconf_coord->tracker(r.slot);
                    if (dctr.token_count() >= r.deepconf_min_tokens && dctr.token_count() > 0) {
                        const double g = dctr.group_conf();
                        if (std::isfinite(g) && g < r.deepconf_tau) {
                            r.res.deepconf_pruned = true;
                            finalize_row(r, "deepconf_pruned", false, false, false);
                            return false;
                        }
                    }
                }

                if (allow_force && r.force_toks.empty()) {
                    if (r.think_loop_force_close && r.tb.in_think) {
                        r.think_loop_force_close = false;
                        r.tb.ensure_early_close_tokens(tok_);
                        const auto& close_seq = !r.tb.think_loop_close_forced.empty()
                            ? r.tb.think_loop_close_forced
                            : (!r.tb.early_close_forced.empty() ? r.tb.early_close_forced : r.tb.forced);
                        if (!close_seq.empty()) {
                            r.force_toks = close_seq;
                            r.force_pos = 0;
                            r.tb.in_think = false;
                            r.tb.fired = true;
                        }
                    } else if (r.tb.due()) {
                        if (!r.tb.forced.empty()) {
                            r.force_toks = r.tb.forced;
                            r.force_pos = 0;
                            r.tb.in_think = false;
                            r.tb.fired = true;
                        }
                    } else if (r.tb.in_think &&
                               check_active_ctl_bit(active_ctl_, r.job->live_turn_seq, kActiveCtlCloseThinkBit)) {
                        r.tb.ensure_early_close_tokens(tok_);
                        const auto& close_seq = !r.tb.early_close_forced.empty()
                            ? r.tb.early_close_forced
                            : r.tb.forced;
                        if (!close_seq.empty()) {
                            r.force_toks = close_seq;
                            r.force_pos = 0;
                            r.tb.in_think = false;
                            r.tb.fired = true;
                        }
                    }
                }
                return true;
            };

            std::vector<int> active;
            active.reserve(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) active.push_back(i);
            std::vector<int32_t> slot_ids(static_cast<size_t>(B));
            std::vector<int64_t> step_toks(static_cast<size_t>(B));
            std::vector<int32_t> step_suf_lens(static_cast<size_t>(B));
            std::vector<int32_t> step_mtp_suf_lens(static_cast<size_t>(B));
            std::vector<int32_t> slot_max_k(static_cast<size_t>(B));
            std::vector<NemoChonkSampleParams> row_sp(static_cast<size_t>(B));
            std::vector<int32_t> out_toks(static_cast<size_t>(B));
            const int bmtp_k = engine_supports_batch_mtp<std::decay_t<decltype(engine_)>>()
                ? engine_batch_mtp_max_k(engine_)
                : 0;
            const bool batch_lp_ok = engine_supports_batch_logprobs(engine_);
            bool bmtp_live = (bmtp_k > 0); // cleared once a round could not write its MTP KV rows
            // W29B-6: opt-in adaptive batch-level skip-spec (CG-ASS sampled B>=2 only).
            const bool cg_ass_batch_skip_env = cg_ass_env_flag_enabled();
            const float cg_ass_batch_skip_tau =
                cg_ass_batch_skip_env ? cg_ass_batch_skip_tau_value() : 0.0f;
            const bool cg_ass_batch_skip_enabled =
                cg_ass_batch_skip_env && cg_ass_batch_skip_tau > 0.0f;
            float batch_acc_ema = 0.65f;
            int cg_ass_skip_rounds = 0;
            double cg_ass_skip_round_sum = 0.0;
            static const bool mswf_waterfill_enabled = specsplice_k12::parse_bool_env(
                hf::env::get("NEFON_B4_MSWF_WATERFILL"));
            std::array<float, mswf_xuc::kMaxBatchSlots> mswf_alpha_ema = {0.65f, 0.65f, 0.65f, 0.65f};

            while (!active.empty()) {
                for (int idx : active) {
                    BatchRow& r = rows[static_cast<size_t>(idx)];
                    if (bg_preempted.load(std::memory_order_acquire)) {
                        finalize_row(r, "stop", true, true, false);
                        continue;
                    }
                    if (check_active_ctl_bit(active_ctl_, r.job->live_turn_seq, kActiveCtlAbortBit)) {
                        finalize_row(r, "stop", false, false, true);
                        continue;
                    }
                    if (stop_requested_.load(std::memory_order_relaxed) ||
                        (r.job->cancel_check && r.job->cancel_check())) {
                        finalize_row(r, "stop", true, false, false);
                        continue;
                    }
                    if (r.pending_from_spec) {
                        r.pending_from_spec = false;
                        if (!tok_.is_stop_token(r.pending)) r.res.spec_consumed += 1;
                    }
                    (void)consume_emitted_token(r, idx, r.pending, /*suf_delta=*/0, /*allow_force=*/true);
                }

                size_t keep = 0;
                for (size_t k = 0; k < active.size(); ++k) {
                    const int idx = active[k];
                    if (!rows[static_cast<size_t>(idx)].finished) {
                        active[keep++] = idx;
                    }
                }
                active.resize(keep);
                if (active.empty()) break;

                const int active_B = static_cast<int>(active.size());
                bool all_greedy = true;
                bool all_bmtp_eligible = (bmtp_live && active_B >= 2);
                bool sampler_plain = true;
                int lp_top_k = 0; // > 0 when some active row wants logprobs
                for (int k = 0; k < active_B; ++k) {
                    BatchRow& r = rows[static_cast<size_t>(active[static_cast<size_t>(k)])];
                    slot_ids[static_cast<size_t>(k)] = static_cast<int32_t>(r.slot);
                    step_toks[static_cast<size_t>(k)] = r.pending;
                    step_suf_lens[static_cast<size_t>(k)] = static_cast<int32_t>(r.suffix_len);
                    step_mtp_suf_lens[static_cast<size_t>(k)] = static_cast<int32_t>(r.mtp_suffix_len);
                    if (!r.greedy) all_greedy = false;
                    const bool has_pen =
                        (std::fabs(r.p->repetition_penalty - 1.0f) > 1e-5f) ||
                        (std::fabs(r.p->presence_penalty) > 1e-5f) ||
                        (std::fabs(r.p->frequency_penalty) > 1e-5f);
                    if (has_pen || !r.p->logit_bias.empty()) sampler_plain = false;
                    if (r.p->return_logprobs) lp_top_k = std::max({lp_top_k, 1, r.p->top_logprobs});
                    if (r.deepconf_active) {
                        lp_top_k = std::max({lp_top_k, 1, static_cast<int>(dc::kDeepConfMaxTopK)});
                    }
                    int wk = bmtp_k;
                    if (!r.force_toks.empty()) {
                        wk = 0;
                    } else {
                        wk = std::min(wk, std::max(0, r.max_new - r.emitted - 1));
                        // End the burst on the token that exhausts the think budget, not past it.
                        if (r.tb.in_think) wk = std::min(wk, std::max(0, r.tb.remaining() - 1));
                        if (suffix_cap > 0) {
                            wk = std::min(wk, std::max(0, suffix_cap - r.suffix_len - 2));
                        }
                    }
                    slot_max_k[static_cast<size_t>(k)] = static_cast<int32_t>(wk);
                    NemoChonkSampleParams sp{};
                    sp.temperature = r.greedy ? 0.0f : r.p->temperature;
                    sp.top_p = r.p->top_p;
                    sp.min_p = r.p->min_p;
                    sp.top_k = r.p->top_k;
                    sp.repetition_penalty = 1.0f;
                    sp.presence_penalty = 0.0f;
                    sp.frequency_penalty = 0.0f;
                    sp.rng_seed = r.greedy ? 0ULL : splitmix64(r.rng);
                    sp.logit_bias_ids = r.bias_ids.empty() ? nullptr : r.bias_ids.data();
                    sp.logit_bias_vals = r.bias_vals.empty() ? nullptr : r.bias_vals.data();
                    sp.num_logit_bias = static_cast<int>(r.bias_ids.size());
                    row_sp[static_cast<size_t>(k)] = sp;
                }

                all_bmtp_eligible = all_bmtp_eligible && sampler_plain;
                if (mswf_waterfill_enabled && all_bmtp_eligible && active_B >= 2 &&
                    active_B <= mswf_xuc::kMaxBatchSlots) {
                    mswf_xuc::MswfPlanInput mswf_in{};
                    mswf_in.B = active_B;
                    mswf_in.enforce_mtp_cap_without_tail = true;
                    mswf_in.global_max_m = mswf_xuc::kMaxTotalM;
                    for (int k = 0; k < active_B; ++k) {
                        mswf_in.alpha[static_cast<size_t>(k)] = mswf_alpha_ema[static_cast<size_t>(k)];
                        mswf_in.has_cpu_tail[static_cast<size_t>(k)] = false;
                        mswf_in.max_k_cap[static_cast<size_t>(k)] = slot_max_k[static_cast<size_t>(k)];
                    }
                    mswf_xuc::MswfCostModel mswf_model{};
                    mswf_model.mtp_k_cap = std::clamp(bmtp_k, 0, mswf_xuc::kMaxDraftK);
                    const auto mswf_plan = mswf_xuc::plan_mswf_draft_lengths(mswf_in, mswf_model);
                    if (mswf_plan.valid && !mswf_plan.fallback_nan) {
                        bool is_het = false;
                        int sum_k = 0;
                        const int k0 = mswf_plan.draft_k[0];
                        for (int k = 0; k < active_B; ++k) {
                            const int dk = std::min(mswf_plan.draft_k[static_cast<size_t>(k)],
                                                    slot_max_k[static_cast<size_t>(k)]);
                            slot_max_k[static_cast<size_t>(k)] = static_cast<int32_t>(dk);
                            mswf_last_k_[static_cast<size_t>(k)].store(dk, std::memory_order_relaxed);
                            sum_k += dk;
                            if (dk != k0) is_het = true;
                        }
                        for (int k = active_B; k < mswf_xuc::kMaxBatchSlots; ++k) {
                            mswf_last_k_[static_cast<size_t>(k)].store(0, std::memory_order_relaxed);
                        }
                        mswf_steps_.fetch_add(1, std::memory_order_relaxed);
                        if (is_het) mswf_het_steps_.fetch_add(1, std::memory_order_relaxed);
                        mswf_total_m_tot_.fetch_add(static_cast<uint64_t>(mswf_plan.chosen_m_tot),
                                                    std::memory_order_relaxed);
                        mswf_total_draft_k_.fetch_add(static_cast<uint64_t>(sum_k),
                                                      std::memory_order_relaxed);
                        mswf_last_m_tot_.store(mswf_plan.chosen_m_tot, std::memory_order_relaxed);
                    }
                }
                const bool want_lp = (lp_top_k > 0) && batch_lp_ok && sampler_plain;
                if (all_bmtp_eligible || want_lp) {
                    if (all_bmtp_eligible && !all_greedy && engine_dice_coupled_seed_enabled(engine_)) {
                        // Wave-82 P0: stage per-slot round RNG seed S_{t,b} BEFORE draft_mtp_batch
                        // so batch draft and verify share the exact same Gumbel-Max field.
                        engine_prepare_dice_batch_slots(
                            engine_, slot_ids.data(), row_sp.data(), active_B, /*allow_dice=*/!want_lp);
                    }
                    // Without drafts this is a plain batched decode step that also returns logprobs.
                    const NemoChonkEngine::BatchMtpDraftResult draft_res = all_bmtp_eligible
                        ? engine_draft_mtp_batch(
                              engine_,
                              slot_ids.data(),
                              step_toks.data(),
                              step_mtp_suf_lens.data(),
                              P,
                              active_B,
                              bmtp_k,
                              slot_max_k.data())
                        : NemoChonkEngine::BatchMtpDraftResult{};
                    const NemoChonkEngine::BatchMtpVerifyResult v_res = engine_forward_batch_verify(
                        engine_,
                        slot_ids.data(),
                        step_toks.data(),
                        draft_res.draft_ids,
                        draft_res.draft_k,
                        step_suf_lens.data(),
                        step_mtp_suf_lens.data(),
                        P,
                        active_B,
                        all_greedy ? nullptr : row_sp.data(),
                        want_lp,
                        lp_top_k);
                    if (!v_res.mtp_ok) bmtp_live = false;
                    if (mswf_waterfill_enabled && all_bmtp_eligible && active_B >= 2 &&
                        active_B <= mswf_xuc::kMaxBatchSlots) {
                        for (int k = 0; k < active_B; ++k) {
                            const int dk_r = std::max(0, static_cast<int>(draft_res.draft_k[k]));
                            if (dk_r > 0) {
                                const float obs = static_cast<float>(
                                    std::clamp(static_cast<int>(v_res.n_accepted[k]), 0, dk_r)) /
                                    static_cast<float>(dk_r);
                                mswf_alpha_ema[static_cast<size_t>(k)] = std::clamp(
                                    0.75f * mswf_alpha_ema[static_cast<size_t>(k)] + 0.25f * obs,
                                    0.0f, 0.99f);
                            }
                        }
                    }
                    int cg_ass_round_drafted = 0;
                    int cg_ass_round_accepted = 0;
                    if (cg_ass_batch_skip_enabled && !all_greedy && !want_lp &&
                        all_bmtp_eligible) {
                        for (int k = 0; k < active_B; ++k) {
                            if (slot_max_k[static_cast<size_t>(k)] <= 0) continue;
                            const int dk_r = std::max(0, draft_res.draft_k[k]);
                            cg_ass_round_drafted += dk_r;
                            cg_ass_round_accepted +=
                                std::clamp(static_cast<int>(v_res.n_accepted[k]), 0, dk_r);
                        }
                    }
                    for (int k = 0; k < active_B; ++k) {
                        const int idx = active[static_cast<size_t>(k)];
                        BatchRow& r = rows[static_cast<size_t>(idx)];
                        const int n_em = std::max(1, v_res.n_emitted[k]);
                        const bool drafted = all_bmtp_eligible && slot_max_k[static_cast<size_t>(k)] > 0;
                        if (drafted) {
                            const int dk_r = std::max(0, draft_res.draft_k[k]);
                            w124::stats.verify(dk_r, v_res.n_accepted[k]);
                            r.res.spec_steps += 1;
                            r.res.spec_verified += static_cast<uint64_t>(dk_r);
                            if (r.job->live_turn_seq > 0 && dk_r > 0) {
                                live_monitor_.record_spec_step(
                                    r.job->live_turn_seq, static_cast<size_t>(dk_r), 0);
                            }
                        }
                        r.suffix_len += n_em;
                        if (v_res.mtp_ok) r.mtp_suffix_len += n_em;
                        r.steps += 1;
                        const auto stage_logprob = [&](int j) {
                            r.has_pending_lp = false;
                            r.has_pending_dc_lp = false;
                            if ((!r.p->return_logprobs && !r.deepconf_active) || !v_res.has_topk_lp) return;
                            const TopKLogprobRowOut& row = v_res.lp_rows[v_res.row_off[k] + j];
                            if (r.p->return_logprobs) {
                                r.pending_lp = topk_logprob_row_to_entry(
                                    row, V, v_res.emitted[k][j],
                                    r.p->top_logprobs, decode_piece);
                                r.has_pending_lp = true;
                            }
                            if (r.deepconf_active) {
                                r.pending_dc_lp = deepconf_lps_from_row(row);
                                r.pending_dc_token = v_res.emitted[k][j];
                                r.has_pending_dc_lp = r.pending_dc_lp.k > 0;
                            }
                        };
                        if (!r.force_toks.empty()) {
                            r.has_pending_dc_lp = false;
                            if (r.force_pos < r.force_toks.size()) {
                                r.pending = r.force_toks[r.force_pos++];
                            } else {
                                r.force_toks.clear();
                                r.force_pos = 0;
                                engine_set_batch_slot_phase(engine_, r.slot, 2u);
                                r.pending = v_res.emitted[k][n_em - 1];
                                stage_logprob(n_em - 1);
                            }
                            continue;
                        }
                        // Tokens 0..n_em-2 are accepted drafts; the last one becomes the next pending token.
                        bool finished = false;
                        for (int j = 0; j < n_em - 1 && !finished; ++j) {
                            const int64_t tok = v_res.emitted[k][j];
                            if (!tok_.is_stop_token(tok)) {
                                r.res.spec_accepted += 1;
                                r.res.spec_consumed += 1;
                                if (r.job->live_turn_seq > 0) {
                                    live_monitor_.record_spec_step(r.job->live_turn_seq, 0, 1);
                                }
                            }
                            stage_logprob(j);
                            finished = !consume_emitted_token(
                                r, idx, tok, /*suf_delta=*/-(n_em - 1 - j), /*allow_force=*/false);
                        }
                        if (!finished) {
                            r.pending = v_res.emitted[k][n_em - 1];
                            r.pending_from_spec = drafted;
                            stage_logprob(n_em - 1);
                        }
                    }
                    if (cg_ass_batch_skip_enabled && !all_greedy && !want_lp &&
                        cg_ass_round_drafted > 0) {
                        const float round_acc = static_cast<float>(cg_ass_round_accepted) /
                                                static_cast<float>(cg_ass_round_drafted);
                        ++cg_ass_skip_rounds;
                        cg_ass_skip_round_sum += static_cast<double>(round_acc);
                        if (cg_ass_skip_rounds <= 4) {
                            batch_acc_ema = static_cast<float>(
                                cg_ass_skip_round_sum / static_cast<double>(cg_ass_skip_rounds));
                        } else {
                            batch_acc_ema = 0.75f * batch_acc_ema + 0.25f * round_acc;
                        }
                        if (bmtp_live && cg_ass_skip_rounds >= 4 &&
                            batch_acc_ema < cg_ass_batch_skip_tau) {
                            // Safety (verified in nemochonk_engine.cu): forward_batch_decode
                            // never writes MTP KV rows (only forward_batch_verify's
                            // emit_mtp_kv does), and the per-slot mtp_suffix_len only advances
                            // on verify rounds. Re-probing draft_mtp_batch after a skipped
                            // step would read/write stale MTP KV positions, so the skip is a
                            // one-way transition (same safe mechanism as !v_res.mtp_ok).
                            bmtp_live = false;
                            std::fprintf(stderr,
                                "[nemochonk] cg_ass batch skip-spec: ema=%.3f < tau=%.3f after %d rounds -> switching B=%d sampled batch to pure M=B decode\n",
                                static_cast<double>(batch_acc_ema),
                                static_cast<double>(cg_ass_batch_skip_tau),
                                cg_ass_skip_rounds,
                                active_B);
                            std::fflush(stderr);
                        }
                    }
                } else {
                    bool want_dc_logits = false;
                    for (int k = 0; k < active_B; ++k) {
                        const BatchRow& r = rows[static_cast<size_t>(active[static_cast<size_t>(k)])];
                        if (r.deepconf_active) {
                            want_dc_logits = true;
                            break;
                        }
                    }
                    bool got_dc_logits = false;
                    if (want_dc_logits) {
                        got_dc_logits = engine_forward_batch_decode_with_logits(
                            engine_,
                            slot_ids.data(),
                            step_toks.data(),
                            step_suf_lens.data(),
                            P,
                            active_B,
                            all_greedy,
                            all_greedy ? nullptr : row_sp.data(),
                            out_toks.data());
                    } else {
                        engine_forward_batch_decode(
                            engine_,
                            slot_ids.data(),
                            step_toks.data(),
                            step_suf_lens.data(),
                            P,
                            active_B,
                            all_greedy,
                            all_greedy ? nullptr : row_sp.data(),
                            out_toks.data());
                    }

                    for (int k = 0; k < active_B; ++k) {
                        BatchRow& r = rows[static_cast<size_t>(active[static_cast<size_t>(k)])];
                        r.suffix_len += 1;
                        r.steps += 1;
                        r.has_pending_lp = false;
                        r.has_pending_dc_lp = false;
                        if (r.force_pos < r.force_toks.size()) {
                            r.pending = r.force_toks[r.force_pos++];
                        } else if (!r.force_toks.empty()) {
                            r.force_toks.clear();
                            r.force_pos = 0;
                            engine_set_batch_slot_phase(engine_, r.slot, 2u);
                            r.pending = static_cast<int64_t>(out_toks[static_cast<size_t>(k)]);
                        } else {
                            r.pending = static_cast<int64_t>(out_toks[static_cast<size_t>(k)]);
                        }
                        if (r.deepconf_active && got_dc_logits &&
                            r.pending == static_cast<int64_t>(out_toks[static_cast<size_t>(k)])) {
                            const float* row_lg = engine_verify_row_logits(engine_, k, V);
                            if (row_lg) {
                                r.pending_dc_lp = deepconf_lps_from_logits(row_lg, V, r.pending);
                                r.pending_dc_token = r.pending;
                                r.has_pending_dc_lp = r.pending_dc_lp.k > 0;
                            }
                        }
                    }
                }
            }
            batch_circuit_breaker_.record_success();
            batch_telemetry_.set_last_batch_mode(false, B);
        } catch (const NemoChonkCancelled&) {
            const bool preempt = bg_preempted.load(std::memory_order_acquire);
            for (BatchRow& r : rows) {
                if (r.finished) continue;
                r.finished = true;
                if (preempt) r.res.preempted = true;
                r.res.aborted = true;
                r.res.finish_reason = "stop";
                r.res.batch_shared_prefix_len = shared_prefix_len;
                cancelled_.fetch_add(1);
                zero_output_.fetch_add(1);
            }
        } catch (const std::exception& e) {
            note_engine_failure();
            std::fprintf(stderr,
                         "[NemoChonkServer] batch cohort engine error (B=%d), falling back to B=1: %s\n",
                         B, e.what());
            std::fflush(stderr);
            for (BatchRow& r : rows) {
                if (r.finished) continue;
                r.finished = true;
                r.needs_fallback = true;
            }
        } catch (...) {
            note_engine_failure();
            std::fprintf(stderr,
                         "[NemoChonkServer] batch cohort engine error (B=%d), falling back to B=1\n",
                         B);
            std::fflush(stderr);
            for (BatchRow& r : rows) {
                if (r.finished) continue;
                r.finished = true;
                r.needs_fallback = true;
            }
        }
        try {
            engine_.reset_sequence();
        } catch (...) {
        }
        live_exact_clear();
    }

    const nlohmann::json no_tools = nlohmann::json::array();
    for (BatchRow& r : rows) {
        if (!r.needs_fallback) continue;
        BatchCoalesceJob* j = r.job;
        try {
            NemoChonkGenResult rerun = run_generation_impl(
                j->rid, *j->prompt_ids, j->params, no_tools, std::string(), *j->rng_state,
                nullptr, j->is_anthropic, false, j->cancel_check, nullptr, j->live_turn_seq,
                j->rc, j->client_name, nullptr, false);
            rerun.queue_ms = r.res.queue_ms;
            rerun.park_ms = r.res.park_ms;
            rerun.batch_size = B;
            rerun.batch_shared_prefix_len = shared_prefix_len;
            j->result = std::move(rerun);
        } catch (const std::exception& e) {
            j->error = e.what();
        } catch (...) {
            j->error = "batch fallback generation failed";
        }
    }

    bool first_stats = true;
    for (BatchRow& r : rows) {
        if (r.needs_fallback) continue;
        const bool reached_decode = !r.res.aborted || !r.res.gen_ids.empty() || r.steps > 0;
        if (reached_decode) {
            record_batch_row_stats(*r.job, r.res, actual_reused, first_stats);
            first_stats = false;
        }
        r.job->result = std::move(r.res);
    }
}

NemoChonkWarmResult NemoChonkHttpServer::run_prefill_only(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    RequestPriority prio,
    const std::vector<int>& cache_breakpoints,
    const std::function<bool()>& cancel_check,
    const std::string& lora_adapter,
    int lora_phase_override,
    const std::shared_ptr<const omni::EmbedOverrideTable>& mm_overrides)
{
    NemoChonkWarmResult wres;
    wres.prompt_tokens = prompt_ids.size();
    idle_gap::IdleGapScheduler::RequestGuard idle_gap_guard(idle_gap_scheduler_);
    // `bg_preempted` MUST be declared before `lease` so `lease` releases (and clears
    // PriorityTurnGate::holder_preempt_flag_) before `bg_preempted` goes out of scope.
    std::atomic<bool> bg_preempted{false};
    PriorityTurnGate::Lease lease = turn_gate_.acquire(
        prio, cancel_check, 25, /*allow_after_stop=*/false, &bg_preempted,
        static_cast<uint32_t>(std::min<size_t>(prompt_ids.size(), 0xFFFFFFFFu)));
    if (!lease) {
        wres.aborted = true;
        cancelled_.fetch_add(1);
        return wres;
    }
    auto combined_cancel = [&]() -> bool {
        if (bg_preempted.load(std::memory_order_acquire)) return true;
        if (waiting_real_requests_.load(std::memory_order_acquire) > 0) return true;
        return cancel_check && cancel_check();
    };
    struct VramRefreshOnExit {
        NemoChonkHttpServer& self;
        bool enabled = false;
        ~VramRefreshOnExit() noexcept {
            if (enabled &&
                !self.busy_.load(std::memory_order_relaxed) &&
                !self.stop_requested_.load(std::memory_order_relaxed)) {
                self.refresh_vram_snapshot();
            }
        }
    } vram_refresh{*this, engine_.is_initialized()};
    BusyGuard busy(busy_);
    LiveTelemetry::ActiveGuard active(telemetry_);
    (void)cudaSetDevice(cfg_.device_id);
    // W47 A10': reset per lease on /api/warm as well, installing pins before any prefix lookup.
    AtomicToolPinLeaseGuard tool_pin_guard(engine_);
    ToolTombstoneLeaseGuard tool_tombstone_guard(engine_);
    if (hf::nemochonk::tool_pin::atomic_tool_schema_enabled()) {
        engine_.set_atomic_tool_pins(
            hf::nemochonk::tool_pin::build_atomic_tool_pin_ranges_from_tokens(
                prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                [&](int64_t tid) { return tok_.decode_one(tid, false); }));
    }

    // Route /api/warm through SessionParking before switching LoRA or resetting sequence,
    // so background epoch pre-warming never silently evicts an active user chat!
    if (engine_.session_parking_enabled() && engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
        const int parked = engine_.park_current_session();
        if (parked >= 0) {
            engine_.set_pending_hot_resume_slot(parked);
        }
    }
    if (!engine_.set_active_runtime_lora(lora_adapter, lora_phase_override)) {
        throw std::runtime_error("Unknown runtime LoRA adapter '" + lora_adapter + "'");
    }

    telemetry_.begin_prefill(rid, /*is_anthropic=*/false, prompt_ids.size());

    std::vector<int32_t> prompt_ids32(prompt_ids.size());
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        prompt_ids32[i] = static_cast<int32_t>(prompt_ids[i]);
    }
    const bool has_mm = (mm_overrides && !mm_overrides->empty());
    size_t raw_prefix_hit = 0;
    if (!prompt_ids.empty()) {
        if (has_mm) {
            raw_prefix_hit = engine_.prefix_match_len(
                prompt_ids.data(), prompt_ids.size(), mm_overrides.get());
        } else {
            raw_prefix_hit = engine_prefix_match_len(engine_, prompt_ids32, prompt_ids);
        }
    }
    const NemoChonkPrefillPlan prefill_plan =
        plan_nemochonk_prefill(prompt_ids.size(), raw_prefix_hit, engine_.current_seq_len());
    wres.prefix_hit_tokens = prefill_plan.prefix_hit;

    const auto tp0 = std::chrono::steady_clock::now();
    if (prefill_plan.reset_before_prefill) {
        // Wave-120 B: eager reset unless the engine defers it into eval_prefill_impl for W119b-A.
        engine_reset_before_prefill(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                    mm_overrides.get());
    } else if (prefill_plan.eval_start > 0 &&
               static_cast<int>(prefill_plan.eval_start) < engine_.current_seq_len()) {
        engine_.truncate_to(static_cast<int>(prefill_plan.eval_start));
    }

    if (!cache_breakpoints.empty()) {
        engine_.set_pending_prefix_breakpoints(cache_breakpoints);
    }

    bool got_logits = false;
    live_exact_clear();
    run_warm_prefill_once(
        engine_,
        prompt_ids32,
        prompt_ids,
        prefill_plan,
        cache_breakpoints,
        /*boundary_cancel_only=*/warm_chunk_preempt_enabled(),
        combined_cancel,
        [&](const int32_t* p32, const int64_t* p64, int n, int start_pos,
            const std::function<bool()>& cc, bool boundary_only) {
            if (has_mm) {
                omni::OmniPrefillRequest oreq;
                oreq.tokens = prompt_ids.data();
                oreq.n_tokens = static_cast<int32_t>(prompt_ids.size());
                oreq.start_pos = start_pos;
                oreq.mm_overrides = mm_overrides.get();
                oreq.force_v4_k1_on_mm_prefill = true;
                oreq.cancel_at_chunk_boundary = boundary_only;
                got_logits = false;
                engine_.eval_prefill_omni(oreq, cc);
            } else {
                (void)engine_eval_prefill(
                    engine_, p32, p64, n, start_pos, /*return_logits=*/false, got_logits, cc, boundary_only);
            }
        },
        wres,
        has_mm ? mm_overrides.get() : nullptr);
    const auto tp1 = std::chrono::steady_clock::now();
    wres.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    if (wres.aborted) {
        cancelled_.fetch_add(1);
        return wres;
    }
    if (stop_requested_.load(std::memory_order_relaxed) || combined_cancel()) {
        wres.aborted = true;
        wres.cached = (wres.committed_tokens > 0);
        cancelled_.fetch_add(1);
        return wres;
    }

    if (!has_mm && got_logits && !engine_.in_guest_mode() &&
        prompt_ids.size() >= kLiveExactReuseMinPromptTokens &&
        prompt_ids.size() < static_cast<size_t>(engine_.prefix_block_tokens()) &&
        engine_.current_seq_len() == static_cast<int>(prompt_ids.size()) &&
        engine_.host_logits() != nullptr) {
        {
            NemoChonkGenParams warm_params;   // warm/prefill-only path: no generation params, no media
            live_exact_record(prompt_ids, last_expect_think_.load(std::memory_order_relaxed), warm_params);
        }
    }

    telemetry_.mark_prefill_done(wres.prefix_hit_tokens, 0);
    total_prompt_tokens_.fetch_add(prompt_ids.size());
    total_prefix_hit_tokens_.fetch_add(wres.prefix_hit_tokens);
    (void)prefix_telemetry_.record(prompt_ids.size(), wres.prefix_hit_tokens);
    total_prefill_us_.fetch_add(static_cast<uint64_t>(wres.prefill_ms * 1000.0));
    completed_.fetch_add(1);

    wres.ok = true;
    wres.cached = !prompt_ids.empty() &&
                  (engine_.current_seq_len() >= static_cast<int>(prompt_ids.size()) ||
                   engine_.prefix_cache_stats().enabled);
    return wres;
}

void NemoChonkHttpServer::run() {
    refresh_vram_snapshot();
    httplib::Server svr;
    // Wave-120 Track C: 5L Late-Mount Repo-KV Slab control plane (NEFON_PRO7_REPO_KV_SLAB_5L, default OFF).
    // One bridge for the server's lifetime; OFF leaves it unconfigured so every route answers the
    // deterministic 200 {"enabled":false} without touching state or a mutex.
    namespace slab5l_http = hf::nemochonk::repo_kv_slab_5l::http;
    const slab5l_http::WiringConfig repo_kv_slab_5l_wiring =
        slab5l_http::resolve_wiring(hf::env::get("NEFON_PRO7_REPO_KV_SLAB_5L"), hf::env::get("NEFON_PRO7_REPO_KV_SLAB_5L_TOKENS"));
    slab5l_http::RepoKvSlab5lHttpBridge repo_kv_slab_5l_bridge(&engine_.pro7_client());
    slab5l_http::configure_bridge(repo_kv_slab_5l_bridge, repo_kv_slab_5l_wiring);
    auto repo_kv_slab_5l_summary_json = [&]() -> nlohmann::json {
        const std::string raw = slab5l_http::summary_json(repo_kv_slab_5l_bridge, repo_kv_slab_5l_wiring);
        nlohmann::json j = nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
        return j.is_discarded() ? nlohmann::json{{"enabled", false}} : j;
    };
    svr_ptr_.store(&svr, std::memory_order_release);

    const int http_timeout_sec = resolve_http_timeout_sec(effective_max_ctx());
    svr.set_read_timeout(http_timeout_sec, 0);
    svr.set_write_timeout(http_timeout_sec, 0);
    svr.set_keep_alive_max_count(128);
    const size_t http_payload_max_bytes =
        resolve_http_payload_max_bytes(hf::env::get("NEFON_HTTP_MAX_PAYLOAD_MIB"));
    svr.set_payload_max_length(http_payload_max_bytes);
    const size_t http_threads = parse_http_thread_count();
    svr.new_task_queue = [http_threads] { return new httplib::ThreadPool(http_threads); };
    live_monitor_.set_max_context(static_cast<size_t>(std::max(0, effective_max_ctx())));
    live_monitor_.set_max_batch_slots(engine_max_batch_slots(engine_));

    std::string required_api_key;
    if (const char* ak = hf::env::get("NEFON_API_KEY"); ak && ak[0] != '\0') {
        required_api_key = trim_ascii_ws(ak);
    }
    const HostOriginPolicy host_origin_policy = HostOriginPolicy::from_env(cfg_.host);
    if (host_origin_policy.wildcard_bind) {
        std::fprintf(stderr,
                     "[NemoChonkServer] Wildcard bind (%s): IP-literal Host headers and same-origin requests allowed; set MEGASLOT_ALLOWED_HOSTS for custom hostnames.\n",
                     cfg_.host.c_str());
        std::fflush(stderr);
    }
    svr.set_pre_routing_handler([required_api_key, host_origin_policy](const httplib::Request& req, httplib::Response& res) {
        return apply_pre_routing_policy(req, res, host_origin_policy, required_api_key)
            ? httplib::Server::HandlerResponse::Handled
            : httplib::Server::HandlerResponse::Unhandled;
    });

    register_web_ui_routes(svr, cfg_.no_web_ui);
    web_tools::register_web_tool_routes(svr, cfg_.web_fetch_enabled, cfg_.web_search_enabled);
    log_ring_.push("server_start", {
        {"model", cfg_.model_id},
        {"host", cfg_.host},
        {"port", cfg_.port},
        {"max_ctx", effective_max_ctx()}
    });

    svr.Get("/api/live-session", [&](const httplib::Request& req, httplib::Response& res) {
        uint64_t since_seq = 0;
        if (req.has_param("since_seq")) {
            try {
                since_seq = std::stoull(req.get_param_value("since_seq"));
            } catch (...) {}
        }
        std::optional<uint64_t> since_trace;
        if (req.has_param("since_trace")) {
            try {
                since_trace = std::stoull(req.get_param_value("since_trace"));
            } catch (...) {}
        }
        const size_t seq_len = live_progress_seq_len();
        const size_t max_ctx = static_cast<size_t>(std::max(0, effective_max_ctx()));
        const std::string session_filter = req.has_param("session_id")
            ? req.get_param_value("session_id")
            : std::string{};
        const auto queued = collect_queued_snapshot();
        nlohmann::json ls = live_monitor_.to_json(
            since_seq, seq_len, since_trace, max_ctx, queued, session_filter);
        ls["vram_tail_gbps"] = std::round(engine_.vram_tail_gbps() * 10.0) / 10.0;
        ls["wddm_eviction_detected"] = engine_.wddm_eviction_detected();
        res.set_content(safe_json_dump(ls), "application/json");
    });

    auto make_living_core_snap = [&]() -> LivingCoreEngineSnapshot {
        const auto vram = cached_vram_snapshot();
        const auto ps = get_prefix_stats(engine_);
        LivingCoreEngineSnapshot snap;
        snap.model_id = cfg_.model_id;
        snap.busy = busy_.load();
        snap.vram_used_mib = vram.used_bytes / 1048576.0;
        snap.vram_total_mib = vram.total_bytes / 1048576.0;
        snap.context_seq_len = engine_.current_seq_len();
        snap.max_context = effective_max_ctx();
        snap.statetier_int8 = engine_.statetier_int8();
        snap.prefix_live_slots = ps.live_slots;
        snap.prefix_max_slots = ps.max_slots;
        snap.active_lora = engine_.active_runtime_lora_snapshot().name;
        snap.runtime_loras = engine_.runtime_lora_names();
        return snap;
    };
    svr.Get("/v1/living-core/status", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(living_core_.build_status_json(make_living_core_snap())), "application/json");
    });
    for (const char* act : {"harvest", "train-start", "remote-stop", "prepare-bundle", "rollback"}) {
        const std::string route = std::string("/v1/living-core/") + act;
        const std::string act_name(act);
        svr.Post(route, [this, act_name](const httplib::Request& req, httplib::Response& res) {
            const auto ar = living_core_.handle_action_raw(act_name, req.body);
            res.status = ar.http_status;
            res.set_content(safe_json_dump(ar.body), "application/json");
        });
    }

    svr.Post("/api/deltaseam/inject", [this](const httplib::Request& req, httplib::Response& res) {
        const auto out = deltaseam_service::handle_deltaseam_inject_json(deltaseam_svc_, req.body);
        res.status = out.http_status;
        res.set_content(safe_json_dump(out.body), "application/json");
    });
    svr.Get("/api/deltaseam/status", [this](const httplib::Request& req, httplib::Response& res) {
        const std::string sid = req.has_param("session_id") ? req.get_param_value("session_id") : std::string{};
        const auto out = deltaseam_service::handle_deltaseam_status_json(deltaseam_svc_, sid);
        res.status = out.http_status;
        res.set_content(safe_json_dump(out.body), "application/json");
    });
    svr.Post("/api/mcard/attach", [this](const httplib::Request& req, httplib::Response& res) {
        const auto out = deltaseam_service::handle_mcard_attach_json(deltaseam_svc_, req.body);
        res.status = out.http_status;
        res.set_content(safe_json_dump(out.body), "application/json");
    });
    svr.Post("/api/mcard/detach", [this](const httplib::Request& req, httplib::Response& res) {
        const auto out = deltaseam_service::handle_mcard_detach_json(deltaseam_svc_, req.body);
        res.status = out.http_status;
        res.set_content(safe_json_dump(out.body), "application/json");
    });
    svr.Post("/api/infgram/ingest", [this](const httplib::Request& req, httplib::Response& res) {
        if (!infgram_drafter_enabled_) {
            res.status = 503;
            res.set_content(safe_json_dump(build_infgram_disabled_response_json()), "application/json");
            return;
        }
        InfGramIngestRequest ireq;
        std::string err;
        if (!parse_infgram_ingest_request_json(req.body, ireq, err)) {
            res.status = 400;
            res.set_content(safe_json_dump({{"error", err}}), "application/json");
            return;
        }
        std::vector<uint32_t> toks;
        if (ireq.has_text) {
            const auto enc = tok_.encode(ireq.text, /*add_bos=*/false, /*add_eos=*/false);
            toks.reserve(enc.size());
            for (int64_t t : enc) {
                if (t >= 0 && t <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                    toks.push_back(static_cast<uint32_t>(t));
                }
            }
        } else {
            toks = std::move(ireq.token_ids);
        }
        if (toks.empty()) {
            res.status = 400;
            res.set_content(safe_json_dump({{"error", "No valid tokens to ingest"}}), "application/json");
            return;
        }
        const auto st = infgram_adapter_.ingest_tokens(toks, ireq.file_id, ireq.stride);
        res.status = 200;
        res.set_content(safe_json_dump(build_infgram_ingest_response_json(st)), "application/json");
    });

    auto decensor_status_json = [&]() -> nlohmann::json {
        const auto dst = engine_.decensor_status();
        return {
            {"loaded", dst.loaded},
            {"enabled", dst.enabled},
            {"map_name", dst.map_name},
            {"hotspots", dst.hotspots},
            {"rank", dst.rank},
            {"vram_kib", dst.vram_kib},
            {"strength_scale", std::round(dst.strength_scale * 1000.0) / 1000.0},
            {"think_strength", std::round(dst.think_strength * 1000.0) / 1000.0},
            {"answer_strength", std::round(dst.answer_strength * 1000.0) / 1000.0},
            {"threshold_scale", std::round(dst.threshold_scale * 1000.0) / 1000.0}
        };
    };

    auto build_spill_json = [&]() -> nlohmann::json {
        const bool sp_en = engine_.spill_enabled();
        if (!sp_en) {
            return {
                {"enabled", false},
                {"dir", ""},
                {"used_bytes", uint64_t{0}},
                {"limit_bytes", uint64_t{0}},
                {"session_count", size_t{0}},
                {"oldest_unix", int64_t{0}}
            };
        }
        const uint64_t lim = engine_.spill_budget_bytes();
        const auto prev = engine_.preview_spill_trim(lim);
        return {
            {"enabled", true},
            {"dir", engine_.spill_dir()},
            {"used_bytes", prev.used_bytes},
            {"limit_bytes", lim},
            {"session_count", prev.session_count},
            {"oldest_unix", prev.oldest_unix}
        };
    };

    auto build_config_json = [&]() -> nlohmann::json {
        const auto rc = rt_cfg_.load();
        const char* kv_mode_str = (engine_.kv_mode() == NemoChonkKvMode::K4V2)
            ? "k4v2"
            : ((engine_.kv_mode() == NemoChonkKvMode::FP8) ? "fp8" : "auto");
        return {
            {"ok", true},
            {"config", rc->to_json()},
            {"boot", {
                {"kv_cache", kv_mode_str},
                {"statetier_int8", engine_.statetier_int8()},
                {"mtp_draft_k", mtp_draft_k_},
                {"verify_k_max", engine_.verify_k_max()},
                {"verify_capacity", engine_.verify_capacity()},
                {"max_context", effective_max_ctx()},
                {"spill_path", engine_.spill_dir()},
                {"cors", host_origin_policy.allow_any_origin ? "any" : "same-origin"},
                {"api_key_set", !required_api_key.empty()},
                {"living_core_dir", living_core_.dir()},
                {"studio_url", cfg_.studio_url}
            }},
            {"spill", build_spill_json()}
        };
    };

    auto build_health_json = [&]() -> nlohmann::json {
        const auto vram = cached_vram_snapshot();
        nlohmann::json feats = nlohmann::json::array({
            "cancel", "think_budget", "moe_3tier_offload", "greedy_fast_path",
            "anthropic_cache_control", "priority_queue", "prefix_warm",
            "constrained_grammar", "nowait_bias", "think_early_exit",
            "persistent_reasoning", "ui_snapshot", "sse_stream",
            "active_ctl", "live_config", "prefix_xray", "daily_ledger",
            "gpu_telemetry"
        });
        if (engine_.has_mtp()) feats.push_back("mtp");
        if (mult_kv_shadow_.enabled()) feats.push_back("mult_kv_shadow");
        if (cfg_.ngram_draft) feats.push_back("ngram_draft");
        if (engine_.has_runtime_lora()) {
            feats.push_back("runtime_lora");
            feats.push_back("runtime_lora_phase_gate");
        }
        if (engine_.has_decensor_loaded()) {
            feats.push_back("runtime_decensor");
        }
        if (engine_.has_vision()) {
            feats.push_back("vision");
        }
        nlohmann::json rt_phases = nlohmann::json::object();
        for (const std::string& n : engine_.runtime_lora_names()) {
            rt_phases[n] = lora_phase_gate_name(engine_.runtime_lora_phase_gate(n));
        }
        const auto lora_snap = engine_.active_runtime_lora_snapshot();
        const auto tw_st = tool_wait_status();
        const auto vs = engine_.vision_status();
        const auto pro7_stats = engine_.pro7_dual_gpu_stats();
        const auto v4_seg_tel = engine_.v4_seg_graph_telemetry();
        return {
            {"w119_rearm_scrub_count", engine_.w119_rearm_scrub_count()},
            {"w120_rearm_hook_suppressed", engine_.w120_rearm_hook_suppressed()},
            {"repo_kv_slab_5l", repo_kv_slab_5l_summary_json()},
            {"status", "ok"},
            {"engine", "nemochonk"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"features", feats},
            {"lastkv", lastkv::health(engine_.lastkv_adapter(),
                                      engine_.lastkv_device_state() ? *engine_.lastkv_device_state()
                                                                     : lastkv::DeviceState{})},
            {"vision", engine_.has_vision()},
            {"vision_status", {
                {"ready", vs.ready},
                {"reentry_loaded", vs.reentry_loaded},
                {"reentry_enabled", vs.reentry_enabled},
                {"twin_heads_loaded", vs.twin_heads_loaded},
                {"max_image_size", vs.max_image_size},
                {"permanent_vram_bytes", vs.permanent_vram_bytes},
                {"host_mapped_mib", std::round(vs.host_mapped_bytes / 104857.6) / 10.0}
            }},
            {"has_mtp", engine_.has_mtp()},
            {"kv_mirror_rows", engine_.kv_mirror_rows()},
            // Wave-110 Track D: live proof whether solo decode inside B=4 actually runs on the VRAM KV mirror.
            {"kv_mirror_active", engine_.kv_mirror_active()},
            {"kv_mirror_step_blocker", engine_.kv_mirror_step_blocker()},
            // Wave-111C: live proof of V4 Segmented XTX HIP Graphs + Mid-MoE || Pro VII overlap + In-Graph Tail.
            {"v4_seg_graphs_enabled", v4_seg_tel.v4_seg_enabled},
            {"v4_seg_moe_overlap_enabled", v4_seg_tel.moe_overlap_enabled},
            {"v4_seg_tail_ingraph_enabled", v4_seg_tel.tail_ingraph_enabled},
            {"v4_seg_in_graph_staging_enabled", v4_seg_tel.in_graph_staging_enabled},
            {"v4_seg_graph_hits", v4_seg_tel.hits},
            {"v4_seg_graph_misses", v4_seg_tel.misses},
            {"v4_seg_graph_last_reject_reason", v4_seg_tel.last_reject_reason ? v4_seg_tel.last_reject_reason : "none"},
            {"v4_seg_dsa_hits", v4_seg_tel.dsa_hits},
            {"v4_seg_dsa_misses", v4_seg_tel.dsa_misses},
            {"v4_seg_dsa_last_reject_reason", v4_seg_tel.dsa_last_reject_reason ? v4_seg_tel.dsa_last_reject_reason : "none"},
            {"v4_seg_moe_overlap_launches", v4_seg_tel.moe_overlap_launches},
            {"v4_seg_tail_ingraph_commits", v4_seg_tel.tail_ingraph_commits},
            {"v4_seg_tail_ingraph_step0", v4_seg_tel.tail_ingraph_step0},
            {"v4_seg_graph_captures_total", v4_seg_tel.captures_total},
            {"v4_seg_graph_launches_total", v4_seg_tel.launches_total},
            {"v4_allow_macro", engine_.v4_allow_macro()},
            {"v4_macro_rtr_ro_enabled", engine_.v4_macro_rtr_ro_enabled()},
            {"v4_macro_rtr_ro_active", engine_.v4_macro_rtr_ro_active()},
            {"v4_macro_scratch_rows", engine_.v4_macro_scratch_rows()},
            {"v4_macro_enable_high", engine_.v4_macro_enable_high()},
            {"v4_macro_tau", engine_.v4_macro_tau()},
            {"v4_macro_tau_high", engine_.v4_macro_tau_high()},
            {"v4_macro_tau_max", engine_.v4_macro_tau_max()},
            {"v4_macro_tau_persistent", engine_.v4_macro_tau_persistent()},
            {"v4_macro_r2_checked", engine_.v4_macro_r2_checked()},
            {"v4_macro_r2_launches", engine_.v4_macro_r2_launches()},
            {"v4_macro_r2_skipped_inactive", engine_.v4_macro_r2_skipped_inactive()},
            {"v4_macro_r2_skipped_effort", engine_.v4_macro_r2_skipped_effort()},
            {"v4_macro_r2_skipped_m_cap", engine_.v4_macro_r2_skipped_m_cap()},
            {"v4_macro_r2_skipped_nongraph", engine_.v4_macro_r2_skipped_nongraph()},
            {"v4_macro_r2_batch_steps", engine_.v4_macro_r2_batch_steps()},
            // Wave-114-B: opt-in FastLoop (arXiv:2612.43564) Mixed-Depth M=8 control-plane telemetry.
            {"fastloop_m8", [&]() -> nlohmann::json {
                const fastloop_m8_wiring::TelemetrySnapshot t = engine_.fastloop_m8_telemetry();
                return nlohmann::json{
                    {"enabled", t.enabled},
                    {"steps", t.steps},
                    {"fallbacks", t.fallbacks},
                    {"lookahead_hits", t.lookahead_hits},
                    {"lookahead_hit_rate", fastloop_m8_wiring::lookahead_hit_rate(t)},
                    {"rollbacks", t.rollbacks},
                    {"pos_mismatches", t.pos_mismatches},
                    {"greedy_steps", t.greedy_steps},
                    {"sampled_steps", t.sampled_steps},
                    {"last_cutoff_a", t.last_cutoff_a},
                    {"reject_reason", t.reject_reason ? t.reject_reason : "none"},
                    {"wy_shadow_m8_bytes", t.wy_shadow_m8_bytes},
                    {"xtx_reserve_bytes", t.xtx_reserve_bytes},
                    {"shadow_committed_pos", t.shadow_committed_pos},
                    {"shadow_valid", t.shadow_valid}
                };
            }()},
            // Wave-116 Track A / Wave-117 Track B: FastLoop M=8 fused data-plane telemetry
            // (NEFON_V4_FASTLOOP_M8_FUSED, default 0). The header owns the schema (fastloop_m8_fused_v2) and
            // serializes it; this embeds it verbatim, so the CPU test proves exactly what /health exports.
            // With the flag OFF: enabled = false, every counter zero, emitter_mode "plan" (no kernel launched).
            {"fastloop_m8_fused", [&]() -> nlohmann::json {
                nlohmann::json j = nlohmann::json::parse(
                    fastloop_m8_fused::fused_telemetry_json(engine_.fastloop_m8_fused_telemetry()), nullptr, false);
                if (j.is_discarded()) return nlohmann::json{{"error", "serialize"}};
                return j;
            }()},
            {"mtp_draft_k", mtp_draft_k_},
            {"verify_k_max", engine_.verify_k_max()},
            {"verify_capacity", engine_.verify_capacity()},
            {"model_id", cfg_.model_id},
            {"model_path", engine_.model_dir()},
            {"runtime_loras", engine_.runtime_lora_names()},
            {"runtime_lora_phases", rt_phases},
            {"active_lora", lora_snap.name},
            {"active_lora_phase", lora_phase_gate_name(lora_snap.phase)},
            {"decensor_loaded", engine_.has_decensor_loaded()},
            {"decensor_enabled", engine_.has_decensor()},
            {"studio_url", cfg_.studio_url},
            {"tool_wait_hot", tw_st.tool_wait_hot},
            {"tool_wait_ttl_ms", tw_st.ttl_remaining_ms},
            {"warm_chunk_preempt", warm_chunk_preempt_enabled()},
            {"pro7_connected", pro7_stats.connected},
            {"pro7_reconnects", pro7_stats.reconnect_count},
            {"pro7_fallbacks", pro7_stats.fallback_count},
            {"vram_used_mib", std::round(vram.used_bytes / 104857.6) / 10.0},
            {"vram_total_mib", std::round(vram.total_bytes / 104857.6) / 10.0}
        };
    };

    auto build_clm_stats_json = [&]() -> nlohmann::json {
        const auto rc = rt_cfg_.load();
        size_t q_depth = 0;
        {
            std::lock_guard<std::mutex> lk(clm_save_mtx_);
            q_depth = clm_ingest_queue_.size();
        }
        return {
            {"enabled", clm_ != nullptr},
            {"tier1_entries", clm_ ? clm_->tier1_size() : 0},
            {"tier2_entries", clm_ ? clm_->tier2_size() : 0},
            {"vocab_size", clm_ ? clm_->vocab_size() : 0},
            {"clm_spec_enabled", clm_ != nullptr && rc->clm_spec},
            {"clm_residual_enabled", clm_ != nullptr && cfg_.clm_residual_enabled},
            {"clm_draft_hits", clm_draft_hits_.load()},
            {"clm_draft_accepts", clm_draft_accepts_.load()},
            {"clm_residual_fires", clm_residual_fires_.load()},
            {"clm_ingest_replaced", clm_ingest_replaced_.load()},
            {"clm_ingest_queue", q_depth},
            {"clm_path", cfg_.clm_path},
            {"clm_cold_path", cfg_.clm_cold_path}
        };
    };

    auto build_slots_json = [&]() -> nlohmann::json {
        const auto s0 = engine_.slot0_status();
        const auto s1 = engine_.slot1_status();
        const auto s2 = engine_.slot2_status(pinned_lora());
        return {
            {"slot0", {
                {"loaded", s0.loaded},
                {"name", s0.name},
                {"alpha", std::round(double(s0.alpha) * 1000.0) / 1000.0},
                {"vram_mib", std::round(s0.vram_mib * 100.0) / 100.0}
            }},
            {"slot1", {
                {"loaded", s1.loaded},
                {"name", s1.name},
                {"scale", std::round(double(s1.scale) * 1000.0) / 1000.0},
                {"vram_mib", std::round(s1.vram_mib * 100.0) / 100.0}
            }},
            {"slot2", {
                {"active", s2.active},
                {"pinned", s2.pinned},
                {"hotpool_mib", std::round(s2.hotpool_mib * 100.0) / 100.0},
                {"hotpool_cap_mib", s2.hotpool_cap_mib},
                {"adapters", s2.adapters}
            }}
        };
    };

    auto build_opdiag_json = [&]() -> nlohmann::json {
        auto round_mib = [](size_t bytes) -> double {
            return std::round((static_cast<double>(bytes) / (1024.0 * 1024.0)) * 10.0) / 10.0;
        };
        auto build_opdiag_for = [&round_mib](const auto& eng) -> nlohmann::json {
            if constexpr (requires { eng.opdiag_status(); }) {
                const auto od = eng.opdiag_status();
                size_t ff_bytes = 0;
                if constexpr (requires { od.ff_shadow_bytes; }) {
                    ff_bytes = static_cast<size_t>(od.ff_shadow_bytes);
                }
                int active_slots = 0;
                nlohmann::json slots_arr = nlohmann::json::array();
                for (size_t s = 0; s < od.slots.size(); ++s) {
                    const auto& sl = od.slots[s];
                    if (sl.active) ++active_slots;
                    const size_t slash_pos = sl.path.find_last_of("/\\");
                    const std::string slot_basename = (slash_pos == std::string::npos)
                        ? sl.path
                        : sl.path.substr(slash_pos + 1);
                    slots_arr.push_back({
                        {"slot", static_cast<int>(s)},
                        {"active", sl.active},
                        {"path", slot_basename},
                        {"scale", sl.scale},
                        {"clamp_limit", sl.clamp_limit},
                        {"num_tensors", sl.num_tensors},
                        {"num_layers", sl.num_layers},
                        {"has_4_scales", sl.has_4_scales},
                        {"payload_mib", round_mib(sl.payload_bytes)}
                    });
                }
                return {
                    {"shadow_enabled", od.enabled},
                    {"ff_shadow_enabled", od.ff_shadow_ready},
                    {"base_shadow_mib", round_mib(od.base_shadow_bytes)},
                    {"ff_shadow_mib", round_mib(ff_bytes)},
                    {"vram_extra_mib", round_mib(od.extra_vram_bytes)},
                    {"active_slots", active_slots},
                    {"swap_count", od.swap_count},
                    {"slots", std::move(slots_arr)}
                };
            } else {
                return {
                    {"shadow_enabled", false},
                    {"ff_shadow_enabled", false},
                    {"base_shadow_mib", 0.0},
                    {"ff_shadow_mib", 0.0},
                    {"vram_extra_mib", 0.0},
                    {"active_slots", 0},
                    {"swap_count", uint64_t{0}},
                    {"slots", nlohmann::json::array()}
                };
            }
        };
        return build_opdiag_for(engine_);
    };

    auto build_stats_json = [&]() -> nlohmann::json {
        const auto vram = cached_vram_snapshot();
        const auto ms = get_cached_moe_stats(engine_);
        const auto ps = get_prefix_stats(engine_);
        const auto rc = rt_cfg_.load();
        const uint64_t tot_lookups = ms.vram_hits + ms.ram_misses + ms.nvme_misses;
        const double hit_rate = (tot_lookups > 0) ? (double(ms.vram_hits) / double(tot_lookups)) : 0.0;
        const char* drafter_str = (rc->turbo == 0)
            ? "none (M=1)"
            : ((rc->turbo == 1)
                ? (engine_.has_mtp() ? "mtp" : "none")
                : (engine_.has_mtp()
                    ? ((cfg_.ngram_draft || (clm_ && rc->clm_spec)) ? "mtp+ngram" : "mtp")
                    : (cfg_.ngram_draft ? "ngram" : "none")));
        const char* kv_mode_str = (engine_.kv_mode() == NemoChonkKvMode::K4V2)
            ? "k4v2"
            : ((engine_.kv_mode() == NemoChonkKvMode::FP8) ? "fp8" : "auto");
        const auto qcounts = turn_gate_.queue_counts();
        nlohmann::json rt_phases_stats = nlohmann::json::object();
        for (const std::string& n : engine_.runtime_lora_names()) {
            rt_phases_stats[n] = lora_phase_gate_name(engine_.runtime_lora_phase_gate(n));
        }
        const auto lora_snap_stats = engine_.active_runtime_lora_snapshot();
        const auto slots = build_slots_json();
        const auto ds_status = deltaseam_svc_.status_json("");
        const nlohmann::json ds_summary = {
            {"zero_unload", ds_status.value("zero_unload", true)},
            {"noop_bypass", ds_status.value("noop_bypass", true)},
            {"delta_seam_inject", ds_status["feature_flags"].value("delta_seam_inject", false)},
            {"mcard_isolated_heap", ds_status["feature_flags"].value("mcard_isolated_heap", false)},
            {"allowed_block_dir_configured", ds_status.value("allowed_block_dir_configured", false)},
            {"max_total_k_card", ds_status["limits"].value("max_total_k_card", 768)},
            {"active_sessions", ds_status["counters"].value("active_sessions", uint64_t{0})},
            {"accepted_injects", ds_status["counters"].value("accepted_injects", uint64_t{0})},
            {"mcard_attaches", ds_status["counters"].value("mcard_attaches", uint64_t{0})},
            {"mcard_detaches", ds_status["counters"].value("mcard_detaches", uint64_t{0})}
        };
        return {
            {"engine", "nemochonk"},
            {"version", NEFON_VERSION},
            {"repo_kv_slab_5l", repo_kv_slab_5l_summary_json()}, // Wave-120 C: {"enabled":false} unless NEFON_PRO7_REPO_KV_SLAB_5L=1
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"vision", engine_.has_vision()},
            {"runtime_loras", engine_.runtime_lora_names()},
            {"runtime_lora_phases", rt_phases_stats},
            {"active_lora", lora_snap_stats.name},
            {"active_lora_phase", lora_phase_gate_name(lora_snap_stats.phase)},
            {"zero_qkv_kv_preserve", engine_.zero_qkv_kv_preserve_enabled()},
            {"zero_qkv_hotswap_hits", engine_.zero_qkv_hotswap_hits()},
            {"zero_qkv_hotswap_rejects", engine_.zero_qkv_hotswap_rejects()},
            {"zero_qkv_last_preserved_tokens", engine_.last_lora_swap_preserved_tokens()},
            {"ag_hybrid_transport", [&]() -> nlohmann::json {
                const auto ag = engine_.ag_hybrid_stats();
                return {
                    {"enabled", ag.enabled},
                    {"heal_window_tokens", ag.heal_window_tokens},
                    {"max_edit_ratio", ag.max_edit_ratio},
                    {"hits", ag.hits},
                    {"rejects", ag.rejects},
                    {"saved_tokens", ag.saved_tokens},
                    {"transported_tokens", ag.transported_tokens},
                    {"last_saved_tokens", ag.last_saved_tokens},
                    {"last_recompute_tokens", ag.last_recompute_tokens},
                    {"last_reason", ag.last_reason ? ag.last_reason : "disabled"}
                };
            }()},
            {"ag_monoid", [&]() -> nlohmann::json {
                const auto am = engine_.ag_monoid_stats();
                return {
                    {"enabled", am.enabled},
                    {"anchor_heads", am.anchor_heads},
                    {"edits_teleported", am.edits_teleported},
                    {"rag_docs_composed", am.rag_docs_composed},
                    {"rag_compose_calls", am.rag_compose_calls},
                    {"avg_compose_us", am.avg_compose_us},
                    {"last_compose_us", am.last_compose_us},
                    {"last_edit_us", am.last_edit_us},
                    {"cached_docs", am.cached_docs},
                    {"cached_edits", am.cached_edits},
                    {"host_ram_bytes", am.host_ram_bytes},
                    {"vram_bytes", am.vram_bytes},
                    {"rejects", am.rejects},
                    {"last_reason", am.last_reason ? am.last_reason : "disabled"}
                };
            }()},
            {"moe_hotperm_active", engine_.moe_hotperm_active()},
            {"moe_hotperm_top32_pct", engine_.moe_hotperm_top32_pct()},
            {"moe_hotperm_top64_pct", engine_.moe_hotperm_top64_pct()},
            {"batch_prefix_cache", [&]() -> nlohmann::json {
                const auto& p = engine_.batch_prefix_stats();
                return {{"enabled", p.enabled}, {"restore_hits", p.restore_hits.load()},
                        {"restore_misses", p.restore_misses.load()}, {"tokens_reused", p.tokens_reused.load()},
                        {"checkpoints_saved", p.checkpoints_saved.load()}, {"fallbacks", p.fallbacks.load()}};
            }()},
            {"batch_cow_prefix", [&]() -> nlohmann::json {
                batch_cow::BatchCowPrefixStats bc{};
                bc.enabled = batch_shared_cow_prefix_enabled_;
                std::shared_ptr<HeteroBatchRunner> r;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    r = hetero_runner_;
                }
                if (r) bc = r->batch_cow_prefix_stats();
                return {
                    {"enabled", bc.enabled},
                    {"plans_built", bc.plans_built},
                    {"shared_tokens_saved", bc.shared_tokens_saved},
                    {"prefill_tokens_executed", bc.prefill_tokens_executed},
                    {"cow_splits", bc.cow_splits},
                    {"live_blocks", bc.live_blocks},
                    {"total_refcount", bc.total_refcount},
                    {"active_slots", bc.active_slots},
                    {"blocks_allocated", bc.blocks_allocated},
                    {"blocks_freed", bc.blocks_freed}
                };
            }()},
            // WAVE-145-B (N96-H41A): guarded CoW-under-interleave 4-state FSM telemetry.
            {"batch_cow_fsm", [&]() -> nlohmann::json {
                batch_cow::GuardedFsmStats fs{};
                fs.enabled = batch_shared_cow_prefix_enabled_ && batch_cow_interleave_fsm_enabled_;
                std::shared_ptr<HeteroBatchRunner> r;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    r = hetero_runner_;
                }
                if (r) fs = r->batch_cow_fsm_stats();
                return {
                    {"cow_fsm_enabled", fs.enabled},
                    {"cow_fsm_blocks_sealed", fs.blocks_sealed},
                    {"cow_fsm_blocks_shared", fs.blocks_shared},
                    {"cow_fsm_cow_splits", fs.cow_splits},
                    {"cow_fsm_raw_blocked", fs.raw_blocked},
                    {"cow_fsm_tokens_saved", fs.tokens_saved},
                    {"cow_fsm_attaches", fs.attaches},
                    {"cow_fsm_uaf_blocked", fs.uaf_blocked},
                    {"cow_fsm_cancelled_unsealed", fs.cancelled_unsealed},
                    {"cow_fsm_blocks_allocated", fs.blocks_allocated},
                    {"cow_fsm_blocks_freed", fs.blocks_freed},
                    {"cow_fsm_live_blocks", fs.live_blocks},
                    {"cow_fsm_live_slots", fs.live_slots},
                    {"cow_fsm_total_refcount", fs.total_refcount}
                };
            }()},
            // WAVE-145-B (INV-H30B): CCD0 EPOCH_TAGGED_RCU shared repo suffix-trie live telemetry.
            {"b4_vcache_rcu_trie", [&]() -> nlohmann::json {
                w144e::RcuRepoTrieBridge::Stats rs{};
                rs.armed = false;
                std::shared_ptr<HeteroBatchRunner> rr;
                w144e::RcuRepoTrieBridge* bridge = nullptr;
                {   // armed inside ensure_hetero_batch_runner() under the same mutex
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    rr = hetero_runner_;
                    bridge = rcu_repo_trie_.get();
                }
                if (bridge) rs = bridge->stats();
                hf::nemochonk::HeteroStreamBatchRunner<ServerHeteroBackend>::W145bZeroSyncStats zs{};
                if (rr) zs = rr->w145b_zero_sync_stats();
                return {
                    {"b4_vcache_rcu_trie_enabled", rs.armed},
                    {"b4_vcache_rcu_trie_budget_bytes", rs.budget_bytes},
                    {"b4_vcache_rcu_trie_effective_cap_mib", rs.effective_cap_mib},
                    {"b4_vcache_rcu_trie_peak_ws_mib", rs.peak_ws_mib},
                    {"b4_vcache_rcu_trie_margin_mib", rs.margin_mib},
                    {"b4_vcache_rcu_trie_hits", rs.hits},
                    {"b4_vcache_rcu_trie_misses", rs.misses},
                    {"b4_vcache_rcu_trie_lookups", rs.lookups},
                    {"b4_vcache_rcu_trie_stale_filtered", rs.stale_filtered},
                    {"b4_vcache_rcu_trie_publishes", rs.publishes},
                    {"b4_vcache_rcu_trie_delta_inserts", rs.delta_inserts},
                    {"b4_vcache_rcu_trie_overflow_rejected", rs.overflow_rejected},
                    {"b4_vcache_rcu_trie_file_edits", rs.file_edits},
                    {"b4_vcache_rcu_trie_epoch_wraps", rs.epoch_wraps},
                    {"b4_vcache_rcu_trie_prompts", rs.prompts},
                    {"b4_vcache_rcu_trie_commits", rs.commits},
                    {"b4_vcache_rcu_trie_pushed", rs.pushed},
                    {"b4_vcache_rcu_trie_dropped", rs.dropped},
                    {"b4_vcache_rcu_trie_bumps", rs.bumps},
                    {"b4_vcache_rcu_trie_files_used", rs.files_used},
                    {"b4_vcache_rcu_trie_zs_armed_rows", rs.zs_armed_rows},
                    {"b4_vcache_rcu_trie_zs_fused_rows", rs.zs_fused_rows},
                    {"b4_vcache_rcu_trie_zs_rcu_drafted", rs.zs_rcu_drafted},
                    {"b4_vcache_rcu_trie_zs_rcu_accepted", rs.zs_rcu_accepted},
                    {"b4_vcache_rcu_trie_backoffs", rs.backoffs},
                    {"b4_vcache_zs_hybrid_armed_rows", zs.hybrid_armed_rows},
                    {"b4_vcache_zs_hybrid_fused_rows", zs.hybrid_fused_rows},
                    {"b4_vcache_zs_steps_injected", zs.steps_injected},
                    {"b4_vcache_zs_steps_eligible", zs.steps_eligible}
                };
            }()},
            // WAVE-153-E: MegaSlot adaptation of oMLX #7347 (Sun BlockVerify 2403, ToolText Unescape, MTP+Copy Follow, Schnellspur v2 Wide-256).
            {"w153e_block_copy_follow", [&]() -> nlohmann::json {
                std::shared_ptr<HeteroBatchRunner> rr;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    rr = hetero_runner_;
                }
                if (rr) return rr->w153e_stats_json();
                return nlohmann::json{
                    {"b4_block_verify_2403_enabled", false},
                    {"b4_tool_text_unescape_copy_enabled", false},
                    {"b4_mtp_copy_follow_enabled", false},
                    {"schnellspur_v2_wide_256_enabled", false}
                };
            }()},
            // WAVE-154-B (W153-C N113-H246B): opt-in lock-free SIEVE_GHOST KV/prefix eviction telemetry.
            {"kv_sieve_ghost", [&]() -> nlohmann::json {
                std::shared_ptr<HeteroBatchRunner> rr;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    rr = hetero_runner_;
                }
                if (rr) return rr->kv_sieve_ghost_stats_json();
                return nlohmann::json{
                    {"enabled", parse_kv_sieve_ghost_evict_env()},
                    {"hits", 0},
                    {"misses", 0},
                    {"ghost_hits", 0},
                    {"promotions", 0},
                    {"evictions", 0},
                    {"size", 0},
                    {"capacity", 0},
                    {"ghost_size", 0},
                    {"hit_pointer_mutations", 0}
                };
            }()},
            // WAVE-147-C (ZOOM24-3 / V22-C): opt-in Hawkes avalanche + Blackwell 4D multi-SLA advisory telemetry.
            {"hawkes_blackwell_gov", [&]() -> nlohmann::json {
                if (!w148b_hawkes_gov_enabled()) {
                    return nlohmann::json{{"enabled", false}};
                }
                const w147c::LiveGovSnapshot gs = w147c::live_gov_state().snapshot();
                return nlohmann::json{
                    {"enabled", true},
                    {"lambda_t", gs.lambda_t},
                    {"branching_ratio_hat", gs.branching_ratio_hat},
                    {"avalanche_throttles", gs.avalanche_throttles},
                    {"events_seen", gs.events_seen},
                    {"supercritical_fail_closed", gs.supercritical_fail_closed},
                    {"dist_to_sla", gs.dist_to_sla},
                    {"recommended_profile", gs.recommended_profile},
                    {"recommended_profile_name", w147c::action_name(gs.recommended_profile)},
                    {"worst_sla_margin", gs.worst_sla_margin}
                };
            }()},
            // WAVE-148-B (H177B): opt-in log-space 5-state HMM joint (M, K, R, alpha_wsp) advisory telemetry (default OFF).
            {"hmm_joint_controller", [&]() -> nlohmann::json {
                if (!w148b_hmm_ctl_enabled()) {
                    return nlohmann::json{{"enabled", false}};
                }
                w148b::live_hmm_state().set_enabled(true);
                const w148b::LiveHmmSnapshot hs = w148b::live_hmm_state().snapshot();
                return nlohmann::json{
                    {"enabled", true},
                    {"steps", hs.steps},
                    {"active_state", hs.active_state},
                    {"active_state_name", w148b::state_name(hs.active_state)},
                    {"m", hs.m},
                    {"k", hs.k},
                    {"r", hs.r},
                    {"alpha_wsp", hs.alpha_wsp},
                    {"dp_posterior", hs.dp_posterior},
                    {"dp_dwell", hs.dp_dwell},
                    {"mode_switches", hs.mode_switches},
                    {"posterior", hs.posterior}
                };
            }()},
            // WAVE-148-A: per-flag live telemetry for fixed F1/F2/F3 GDP-H3 wiring.
            {"w146_f1_f2_f3", nlohmann::json{
                {"f1_calls", engine_.w146_f1_calls()},
                {"f1_fallbacks", engine_.w146_f1_fallbacks()},
                {"f1_last_reject", engine_.w146_f1_last_reject_reason()},
                {"f2_calls", engine_.w146_f2_calls()},
                {"f2_fallbacks", engine_.w146_f2_fallbacks()},
                {"f2_last_reject", engine_.w146_f2_last_reject_reason()},
                {"f3_calls", engine_.w146_f3_calls()},
                {"f3_fallbacks", engine_.w146_f3_fallbacks()},
                {"f3_last_reject", engine_.w146_f3_last_reject_reason()}
            }},
            {"pro7_async_vision", [&]() -> nlohmann::json {
                const pro7_async_vision::Pro7AsyncVisionStats st = pro7_async_vision_
                    ? pro7_async_vision_->stats()
                    : pro7_async_vision::Pro7AsyncVisionStats{};
                return {
                    {"enabled", st.enabled},
                    {"connected", st.connected},
                    {"canary_tripped", st.canary_tripped},
                    {"submitted", st.submitted},
                    {"completed", st.completed},
                    {"consumed", st.consumed},
                    {"fallback_xtx", st.fallback_xtx},
                    {"rejected_sync_hard_kill", st.rejected_sync_hard_kill},
                    {"rejected_w8a8_hard_kill", st.rejected_w8a8_hard_kill},
                    {"rejected_queue_full", st.rejected_queue_full},
                    {"rejected_disconnected", st.rejected_disconnected},
                    {"timeouts", st.timeouts},
                    {"in_flight", st.in_flight},
                    {"permanent_xtx_vram_bytes", st.permanent_xtx_vram_bytes},
                    {"avg_pro7_exec_ms", st.avg_pro7_exec_ms},
                    {"avg_xtx_wait_stall_ms", st.avg_xtx_wait_stall_ms},
                    {"est_return_dma_756_ms", st.est_return_dma_756_ms},
                    {"est_return_dma_644_ms", st.est_return_dma_644_ms},
                    {"hbm2_partition", {
                        {"ok", st.hbm2_plan.ok},
                        {"total_mib", st.hbm2_plan.total_hbm2_bytes / pro7_async_vision::kMiB},
                        {"vit_weights_exact_bytes", st.hbm2_plan.vit_weights_exact_bytes},
                        {"vit_weights_budget_mib", st.hbm2_plan.vit_weights_budget_bytes / pro7_async_vision::kMiB},
                        {"vit_scratch_mib", st.hbm2_plan.vit_scratch_bytes / pro7_async_vision::kMiB},
                        {"rocm_driver_reserve_mib", st.hbm2_plan.rocm_driver_reserve_bytes / pro7_async_vision::kMiB},
                        {"post_vit_available_mib", st.hbm2_plan.post_vit_available_bytes / pro7_async_vision::kMiB},
                        {"max_dsa_kv_tokens_full", st.hbm2_plan.max_dsa_kv_tokens_full},
                        {"max_dsa_kv_tokens_pure", st.hbm2_plan.max_dsa_kv_tokens_pure}
                    }},
                    {"shadow_kl_canary", {
                        {"samples", st.canary.samples},
                        {"passes", st.canary.passes},
                        {"failures", st.canary.failures},
                        {"nan_inf_events", st.canary.nan_inf_events},
                        {"last_mean_cos", st.canary.last_mean_cos},
                        {"min_observed_cos", st.canary.min_observed_cos},
                        {"last_kl_div", st.canary.last_kl_div},
                        {"max_observed_kl_div", st.canary.max_observed_kl_div},
                        {"auto_disabled_by_canary", st.canary.auto_disabled_by_canary}
                    }}
                };
            }()},
            // Wave-114-B: live A/B instrument for the opt-in FastLoop M=8 wavefront (NEFON_V4_FASTLOOP_M8).
            // steps = eligible steps, lookahead_hits / steps = promotion rate (the data-plane gate).
            {"fastloop_m8", [&]() -> nlohmann::json {
                const fastloop_m8_wiring::TelemetrySnapshot t = engine_.fastloop_m8_telemetry();
                return nlohmann::json{
                    {"enabled", t.enabled},
                    {"steps", t.steps},
                    {"fallbacks", t.fallbacks},
                    {"lookahead_hits", t.lookahead_hits},
                    {"lookahead_hit_rate", fastloop_m8_wiring::lookahead_hit_rate(t)},
                    {"rollbacks", t.rollbacks},
                    {"lookahead_hit_rate", t.steps > 0 ? static_cast<double>(t.lookahead_hits) / static_cast<double>(t.steps) : 0.0},
                    {"pos_mismatches", t.pos_mismatches},
                    {"greedy_steps", t.greedy_steps},
                    {"sampled_steps", t.sampled_steps},
                    {"last_cutoff_a", t.last_cutoff_a},
                    {"reject_reason", t.reject_reason ? t.reject_reason : "none"},
                    {"wy_shadow_m8_bytes", t.wy_shadow_m8_bytes},
                    {"xtx_reserve_bytes", t.xtx_reserve_bytes},
                    {"wy_shadow_m8_mib", 31.05322265625},
                    {"xtx_reserve_mib", 31.162},
                    {"shadow_committed_pos", t.shadow_committed_pos},
                    {"shadow_valid", t.shadow_valid}
                };
            }()},
            // Wave-116 Track A / Wave-117 Track B: live A/B instrument for the fused FastLoop M=8 data plane
            // (NEFON_V4_FASTLOOP_M8_FUSED). Same fastloop_m8_fused_v2 object as /health: eligible_steps / steps =
            // data-plane gate pass rate, promote_rate = share of eligible steps that would promote the wavefront,
            // emit_steps = runnable steps whose M=8 emit plan validated (emitter_mode "plan": nothing is launched).
            {"fastloop_m8_fused", [&]() -> nlohmann::json {
                nlohmann::json j = nlohmann::json::parse(
                    fastloop_m8_fused::fused_telemetry_json(engine_.fastloop_m8_fused_telemetry()), nullptr, false);
                if (j.is_discarded()) return nlohmann::json{{"error", "serialize"}};
                return j;
            }()},
            {"batch_unlock", [&]() -> nlohmann::json {
                HeteroBatchRunner::Base::BatchUnlockRuntimeStats rs{};
                rs.enabled = batch_hugepage_and_unlock_enabled_;
                std::shared_ptr<HeteroBatchRunner> r;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    r = hetero_runner_;
                }
                if (r) rs = r->batch_unlock_stats();
                // Wave-123-E: one lock-free snapshot for the b4_* keys below.
                const hf::nemochonk::w123::B4ReuseTelemetry b4t = engine_.b4_reuse_telemetry();
                // Wave-125-A: lock-free snapshot for the b4_vram_box64_* keys below (NEFON_B4_VRAM_BOX64_INDEX).
                const hf::nemochonk::w125::B4VramBox64Telemetry w125t = engine_.w125_b4_vram_box64_telemetry();
                // Wave-134-C: lock-free snapshot for the b4_zero_sync_dv_* keys (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY).
                const hf::nemochonk::w134c::Telemetry w134ct = engine_.w134c_b4_zero_sync_dv_telemetry();
                // Wave-135-C: lock-free snapshot for the b4_zero_sync_live_phase_* keys (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE).
                const hf::nemochonk::w135c::Telemetry w135ct = engine_.w135c_b4_zero_sync_live_phase_telemetry();
                // Wave-136-C: B=4 GDP launch-collapse audit + decay/beta full-occupancy dispatch.
                const int w136c_enabled = hf::nemochonk::w136c::stats().enabled.load(std::memory_order_relaxed);
                const uint64_t w136c_saved = hf::nemochonk::w136c::stats().launches_saved.load(std::memory_order_relaxed);
                const uint64_t w136c_fullocc = hf::nemochonk::w136c::stats().decay_beta_fullocc_dispatches.load(std::memory_order_relaxed);
                const uint64_t w136c_ctas_before = hf::nemochonk::w136c::stats().decay_beta_fullocc_ctas_before.load(std::memory_order_relaxed);
                const uint64_t w136c_ctas_after = hf::nemochonk::w136c::stats().decay_beta_fullocc_ctas_after.load(std::memory_order_relaxed);
                const uint64_t w136c_fallbacks = hf::nemochonk::w136c::stats().ineligible_fallbacks.load(std::memory_order_relaxed);
                return {
                    {"enabled", engine_.batch_hugepage_and_unlock() || batch_hugepage_and_unlock_enabled_},
                    {"b4_per_row_lora_enabled", engine_.per_row_lora_enabled()},
                    {"b4_per_row_lora_mixed_steps", engine_.mixed_lora_steps()},
                    {"b4_per_row_lora_unparked_slots", engine_.unparked_lora_slots()},
                    {"b4_solo_starvation_ms", b4_solo_starvation_ms()},
                    {"b4_specsplice_enabled", b4_splice::enabled()},
                    {"b4_specsplice_steps", b4_splice::steps.load()},
                    {"b4_specsplice_spliced_slots", b4_splice::slots.load()},
                    {"b4_specsplice_mtp_skipped_steps", b4_splice::skipped.load()},
                    {"b4_specsplice_drafted", b4_splice::drafted.load()},
                    {"b4_specsplice_accepted", b4_splice::accepted.load()},
                    // Wave-134-E: 3-Way Zero-VRAM Draft Fusion telemetry (NEFON_B4_THREEWAY_DRAFT_FUSION, default OFF).
                    {"b4_threeway_fusion_enabled", w134e::threeway_stats().fusion_enabled.load()},
                    {"b4_threeway_trie_slots", w134e::threeway_telemetry().trie_slots.load()},
                    {"b4_threeway_trie_drafted", w134e::threeway_telemetry().trie_drafted.load()},
                    {"b4_threeway_trie_accepted", w134e::threeway_telemetry().trie_accepted.load()},
                    {"b4_threeway_trie_plus_mtp_slots", w134e::threeway_telemetry().trie_plus_mtp_slots.load()},
                    // W135-D: precision-gate skip counters (default OFF path never increments).
                    {"b4_threeway_mtp_highconf_skips", w134e::threeway_telemetry().mtp_highconf_skips.load()},
                    {"b4_threeway_trie_backoff_skips", w134e::threeway_telemetry().trie_backoff_skips.load()},
                    // Wave-137-E: full-cover MTP skip (opt-in, default OFF).
                    {"b4_threeway_full_cover_mtp_skipped_steps", w134e::threeway_telemetry().full_cover_mtp_skipped_steps.load()},
                    // Wave-143-A: CCD0 V-Cache grammar/suffix/cross-slot drafter + certified K=0 MTP.
                    {"b4_vcache_drafter_enabled", w143a::telemetry().enabled.load()},
                    {"b4_vcache_drafter_k0_enabled", w143a::telemetry().k0_enabled.load()},
                    {"b4_vcache_drafter_proposals", w143a::telemetry().proposals.load()},
                    {"b4_vcache_drafter_accepted", w143a::telemetry().accepted.load()},
                    {"b4_vcache_drafter_k0_skips", w143a::telemetry().k0_skips.load()},
                    {"b4_vcache_drafter_k0_rejections", w143a::telemetry().k0_rejections.load()},
                    {"b4_vcache_drafter_grammar_hits", w143a::telemetry().grammar_hits.load()},
                    {"b4_vcache_drafter_suffix_hits", w143a::telemetry().suffix_hits.load()},
                    {"b4_vcache_drafter_cross_slot_hits", w143a::telemetry().cross_hits.load()},
                    {"b4_vcache_drafter_async_ready", w143a::telemetry().async_ready.load()},
                    {"b4_vcache_drafter_ccd0_pinned", w143a::telemetry().ccd0_pinned.load()},
                    {"b4_vcache_drafter_grammar_available", w143a::telemetry().grammar_available.load()},
                    {"b4_vcache_drafter_tokens_published", w143a::telemetry().published.load()},
                    {"b4_vcache_drafter_tokens_dropped", w143a::telemetry().dropped.load()},
                    {"b4_vcache_drafter_arena_bytes", w143a::static_footprint_bytes()},
                    // Wave-144-B (N91-Inv30B / N92-H9B): strict K=0 domain gate + hybrid fill telemetry.
                    {"b4_vcache_k0_domain_rejected", w143a::telemetry().k0_domain_rejected.load()},
                    {"b4_vcache_hybrid_enabled", w143a::telemetry().hybrid_enabled.load()},
                    {"b4_vcache_hybrid_vc_wins", w143a::telemetry().hybrid_vc_wins.load()},
                    {"b4_vcache_hybrid_mtp_wins", w143a::telemetry().hybrid_mtp_wins.load()},
                    {"b4_vcache_hybrid_probes", w143a::telemetry().hybrid_probes.load()},
                    // Wave-134-C: Zero-Sync draft->verify (NEFON_B4_ZERO_SYNC_DRAFT_VERIFY, default OFF).
                    {"b4_zero_sync_dv_enabled", w134ct.enabled},
                    {"b4_zero_sync_dv_steps", w134ct.steps},
                    {"b4_zero_sync_dv_fallbacks", w134ct.fallbacks},
                    {"b4_zero_sync_dv_syncs_saved", w134ct.syncs_saved},
                    {"b4_zero_sync_dv_reject_hist", [&]() {
                        nlohmann::json h = nlohmann::json::object();
                        for (int i = 0; i < hf::nemochonk::w134c::kIneligibleCount; ++i) {
                            h[hf::nemochonk::w134c::ineligible_name(
                                static_cast<hf::nemochonk::w134c::Ineligible>(i))] = w134ct.reject_counts[i];
                        }
                        return h;
                    }()},
                    // Wave-135-C: Full-Live Zero-Sync (NEFON_B4_ZERO_SYNC_LIVE_PHASE_SPLICE, default OFF).
                    {"b4_zero_sync_live_phase_enabled", w135ct.enabled},
                    {"b4_zero_sync_live_phase_steps", w135ct.steps},
                    {"b4_zero_sync_splice_merged_slots", w135ct.splice_merged_slots},
                    // Wave-137-B: device-side 3-way draft fusion telemetry (default OFF).
                    {"b4_zero_sync_dv_trie_fusion_enabled", w135ct.dv_trie_fusion_enabled},
                    {"b4_zero_sync_trie_fused_slots", w135ct.trie_fused_slots},
                    {"b4_zero_sync_trie_mtp_highconf_skips", w135ct.trie_mtp_highconf_skips},
                    // Wave-136-C: B=4 GDP launch-collapse audit + M=9..16 decay/beta 144-CTA fullocc (0-ULP).
                    {"b4_mtp_v4_occ_fuse_enabled", hf::nemochonk::w138a::enabled()},
                    {"b4_mtp_v4_occ_fuse_dispatches", hf::nemochonk::w138a::dispatches.load(std::memory_order_relaxed)},
                    {"b4_mtp_v4_occ_fuse_launches_saved", hf::nemochonk::w138a::launches_saved.load(std::memory_order_relaxed)},
                    {"b4_mtp_v4_occ_fuse_ctas_before", hf::nemochonk::w138a::ctas_before.load(std::memory_order_relaxed)},
                    {"b4_mtp_v4_occ_fuse_ctas_after", hf::nemochonk::w138a::ctas_after.load(std::memory_order_relaxed)},
                    {"b4_gdp_launch_collapse_enabled", w136c_enabled},
                    {"b4_gdp_launches_saved", w136c_saved},
                    {"b4_gdp_decay_beta_fullocc_dispatches", w136c_fullocc},
                    {"b4_gdp_decay_beta_fullocc_ctas_before", w136c_ctas_before},
                    {"b4_gdp_decay_beta_fullocc_ctas_after", w136c_ctas_after},
                    {"b4_gdp_launch_collapse_fallbacks", w136c_fallbacks},
                    {"b4_solo_starvation_yields", b4_solo_starvation_yields()},
                    {"max_slot_tokens_cfg", engine_.batch_max_slot_tokens()},
                    {"effective_slot_cap", engine_hetero_slot_cap(engine_, effective_max_ctx())},
                    {"slot_hot_vram_cap", engine_.slot_hot_vram_cap()},
                    {"hugepage_partition_ok", engine_.batch_hugepage_partition_ok()},
                    {"host_2mib_spill_ready", engine_.batch_host_2mib_spill_ready()},
                    {"multislot_host_spills", engine_.batch_multislot_host_spills()},
                    {"engine_spill_backpressure", engine_.batch_spill_backpressure_count()},
                    {"w119_rearm_scrub_count", engine_.w119_rearm_scrub_count()},
                    {"w120_rearm_hook_suppressed", engine_.w120_rearm_hook_suppressed()},
                    // Wave-123-E (Astra Rank A+B): exact top-K reuse / scan-grid diagnostics for the live A/B.
                    {"b4_local_topk_reuse_enabled", b4t.local_topk_reuse_enabled},
                    {"b4_active_len_grid_enabled", b4t.active_len_grid_enabled},
                    {"b4_pkt_indexer_enabled", engine_.b4_pkt_indexer_enabled()},
                    {"b4_pkt_indexer_calls", engine_.b4_pkt_indexer_calls()},
                    {"b4_pkt_indexer_fallbacks", engine_.b4_pkt_indexer_fallbacks()},
                    {"b4_pkt_indexer_perm_collapsed", engine_.b4_pkt_indexer_perm_collapsed()},
                    {"b4_pkt_sampler_enabled", engine_.b4_pkt_sampler_enabled()},
                    {"b4_pkt_sampler_calls", engine_.b4_pkt_sampler_calls()},
                    {"b4_pkt_sampler_fallbacks", engine_.b4_pkt_sampler_fallbacks()},
                    {"b4_pkt_sampler_row_bans_enabled", engine_.b4_pkt_sampler_row_bans_enabled()},
                    {"b4_pkt_sampler_row_bans_steps", engine_.b4_pkt_sampler_row_bans_steps()},
                    {"b4_topk_reuse_hits", b4t.topk_reuse_hits},
                    {"b4_topk_reuse_veto_pro7", b4t.topk_reuse_veto_pro7},
                    {"b4_topk_reuse_veto_mismatch", b4t.topk_reuse_veto_mismatch},
                    {"b4_idx_scans_m1", b4t.idx_scans_m1},
                    {"b4_idx_scans_m2m3", b4t.idx_scans_m2m3},
                    {"b4_idx_scans_total", b4t.idx_scans_total()},
                    // Wave-125-A: NEFON_B4_VRAM_BOX64_INDEX (default OFF) -- 17 MiB Box64 in XTX VRAM pruning the
                    // spilled B=4 PCIe I4 index scan. scans = pruned scan launches (exact), fallbacks = host
                    // refusals + device overflow / <15 % skip bypass / > 262,144-token fail-closed,
                    // blocks_* = device counters folded at <= 2 Hz (prune ratio = 1 - active / total).
                    {"b4_vram_box64_enabled", w125t.enabled},
                    {"b4_vram_box64_bytes", w125t.bytes},
                    {"b4_vram_box64_box_bytes", w125t.box_bytes},
                    {"b4_vram_box64_scans", w125t.scans},
                    {"b4_vram_box64_fallbacks", w125t.fallbacks},
                    {"b4_vram_box64_fb_overflow", w125t.fb_overflow},
                    {"b4_vram_box64_fb_bypass", w125t.fb_bypass},
                    {"b4_vram_box64_fb_toolong", w125t.fb_toolong},
                    {"b4_vram_box64_dev_scans", w125t.dev_scans},
                    {"b4_vram_box64_blocks_total", w125t.blocks_total},
                    {"b4_vram_box64_blocks_active", w125t.blocks_active},
                    {"b4_vram_box64_builds_host", w125t.builds_host},
                    {"b4_vram_box64_tau_tokens", w125t.rebuild_tokens},
                    // Wave-123 F (Astra 6.3 High Rank C): NEFON_B4_SPILLED_VERIFY_GRAPH hit-rate telemetry
                    // for the live A/B on 4x 50K-183K spilled cohorts (attempts = spilled-tier steps the gate saw).
                    {"b4_spill_graph_enabled", engine_.w123_b4_spilled_verify_graph_enabled()},
                    {"b4_spill_graph_churn_fix_enabled", engine_.w125_b4_spill_graph_churn_fix_enabled()},
                    {"b4_spill_graph_attempts", engine_.w123_b4_spill_graph_attempts()},
                    {"b4_spill_graph_hits", engine_.w123_b4_spill_graph_hits()},
                    {"b4_spill_graph_captures", engine_.w123_b4_spill_graph_captures()},
                    {"b4_spill_graph_cache_evictions", engine_.b4_spill_graph_cache_evictions()},
                    {"b4_spill_graph_live_entries", engine_.b4_spill_graph_live_entries()},
                    {"b4_spill_graph_cache_cap", engine_.b4_spill_graph_cache_cap()},
                    {"b4_spill_graph_slot_mask_collapsed", engine_.b4_spill_graph_slot_mask_collapsed()},
                    {"b4_exl3_single_m12_fused_enabled", hf::nemochonk::w137c::enabled()},
                    {"b4_exl3_single_m12_residual_fused_enabled", hf::nemochonk::w139a::enabled()},
                    {"b4_exl3_single_m12_fused_calls", hf::nemochonk::w137c::b4_exl3_single_m12_fused_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_single_m12_launches_saved", hf::nemochonk::w137c::b4_exl3_single_m12_launches_saved.load(std::memory_order_relaxed)},
                    {"b4_exl3_single_m12_fallbacks", hf::nemochonk::w137c::b4_exl3_single_m12_fallbacks.load(std::memory_order_relaxed)},
                    {"b4_exl3_single_m12_fallback_reasons", {
                        {"limited", hf::nemochonk::w137c::b4_exl3_single_m12_fallback_reasons.limited.load(std::memory_order_relaxed)},
                        {"add_to_y", hf::nemochonk::w137c::b4_exl3_single_m12_fallback_reasons.add_to_y.load(std::memory_order_relaxed)},
                        {"d_early_stop", hf::nemochonk::w137c::b4_exl3_single_m12_fallback_reasons.d_early_stop.load(std::memory_order_relaxed)},
                        {"not_ready", hf::nemochonk::w137c::b4_exl3_single_m12_fallback_reasons.not_ready.load(std::memory_order_relaxed)},
                        {"no_plan", hf::nemochonk::w137c::b4_exl3_single_m12_fallback_reasons.no_plan.load(std::memory_order_relaxed)}
                    }},
                    // Wave-140-A: DSA MQA M=12 96-CU occupancy + fused last-CTA split-reduce
                    {"b4_dsa_mqa_m12_fused_calls", hf::nemochonk::w140a_dsa_mqa_fused_calls()},
                    {"b4_dsa_mqa_m12_fused_launches_saved", hf::nemochonk::w140a_dsa_mqa_fused_launches_saved()},
                    {"b4_dsa_mqa_m12_fused_fallbacks", hf::nemochonk::w140a_dsa_mqa_fused_fallbacks()},
                    // Wave-140-B: W100 Hybrid MoE fused cold-W2 (fast+warm) lanes
                    {"b4_w100_fused_w2_calls", hf::nemochonk::w140b::w140b_w100_fused_w2_calls_snapshot()},
                    {"b4_w100_fused_w2_launches_saved", hf::nemochonk::w140b::w140b_w100_fused_w2_launches_saved_snapshot()},
                    {"b4_w100_fused_w2_fallbacks", hf::nemochonk::w140b::w140b_w100_fused_w2_fallbacks_snapshot()},
                    // Wave-142-D: W100 Hybrid MoE fused Hot16+Cold W1 & W2 launches (6->3 per layer)
                    {"b4_w100_fused_hot_cold_w1_calls", hf::nemochonk::w142d::w142d_fused_w1_calls_snapshot()},
                    {"b4_w100_fused_hot_cold_w2_calls", hf::nemochonk::w142d::w142d_fused_w2_calls_snapshot()},
                    {"b4_w100_fused_hot_cold_launches_saved", hf::nemochonk::w142d::w142d_launches_saved_snapshot()},
                    {"b4_w100_fused_hot_cold_fallbacks", hf::nemochonk::w142d::w142d_fallbacks_snapshot()},
                    // Wave-143-B: W100 Persistent Single-Kernel Mega-MoE (84->28 launches/barriers)
                    {"b4_w100_persistent_mega_moe_calls", hf::nemochonk::w143b::w143b_persistent_calls_snapshot()},
                    {"b4_w100_persistent_mega_moe_launches_saved", hf::nemochonk::w143b::w143b_launches_saved_snapshot()},
                    {"b4_w100_persistent_mega_moe_barriers_saved", hf::nemochonk::w143b::w143b_barriers_saved_snapshot()},
                    {"b4_w100_persistent_mega_moe_fallbacks", hf::nemochonk::w143b::w143b_fallbacks_snapshot()},
                    // Wave-140-D: EXL3 ordered 8-bit routed_down + expanded shapes + multi mixed collapse
                    {"b4_exl3_fused_expand_enabled", hf::nemochonk::w140d::enabled()},
                    {"b4_exl3_fused_expand_single_calls", hf::nemochonk::w140d::w140d_single_expand_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_fused_expand_multi_calls", hf::nemochonk::w140d::w140d_multi_fused_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_fused_expand_launches_saved", hf::nemochonk::w140d::w140d_launches_saved.load(std::memory_order_relaxed)},
                    {"b4_exl3_fused_expand_fallbacks", hf::nemochonk::w140d::w140d_fallbacks.load(std::memory_order_relaxed)},
                    // Wave-142-E: EXL3 M=9..12 routed_up closure + mixed-bitrate multi telemetry
                    {"b4_exl3_w142e_enabled", hf::nemochonk::w142e::enabled()},
                    {"b4_exl3_w142e_closure_calls", hf::nemochonk::w142e::w142e_closure_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_w142e_closure_launches_saved", hf::nemochonk::w142e::w142e_closure_launches_saved.load(std::memory_order_relaxed)},
                    {"b4_exl3_w142e_closure_rejected", hf::nemochonk::w142e::w142e_closure_rejected.load(std::memory_order_relaxed)},
                    {"b4_exl3_w142e_mixed_bundles_seen", hf::nemochonk::w142e::w142e_mixed_bundles_seen.load(std::memory_order_relaxed)},
                    {"b4_exl3_w142e_mixed_savable_launches", hf::nemochonk::w142e::w142e_mixed_savable_launches.load(std::memory_order_relaxed)},
                    {"b4_exl3_w142e_mixed_split_mismatch", hf::nemochonk::w142e::w142e_mixed_split_mismatch.load(std::memory_order_relaxed)},
                    // Wave-143-F: Elastic-16 EXL3 M=13..16 fused single-out + HAS_TAIL telemetry
                    {"b4_exl3_m16_fused_enabled", hf::nemochonk::w143f::enabled()},
                    {"b4_exl3_m16_fused_calls", hf::nemochonk::w143f::w143f_m16_fused_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_m16_launches_saved", hf::nemochonk::w143f::w143f_m16_launches_saved.load(std::memory_order_relaxed)},
                    {"b4_exl3_m16_tail_calls", hf::nemochonk::w143f::w143f_m16_tail_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_m16_routed_up_calls", hf::nemochonk::w143f::w143f_m16_routed_up_calls.load(std::memory_order_relaxed)},
                    {"b4_exl3_m16_fallbacks", hf::nemochonk::w143f::w143f_m16_fallbacks.load(std::memory_order_relaxed)},
                    {"b4_exl3_m16_no_plan", hf::nemochonk::w143f::w143f_m16_no_plan.load(std::memory_order_relaxed)},
                    {"b4_exl3_fused_expand_single_no_plan", hf::nemochonk::w140d::w140d_single_no_plan.load(std::memory_order_relaxed)},
                    {"b4_exl3_fused_expand_grid1_k1_legacy", hf::nemochonk::w140d::w140d_grid1_k1_legacy.load(std::memory_order_relaxed)},
                    {"b4_spill_graph_global_cap", engine_.w133e_b4_graph_global_cap()},
                    {"b4_spill_graph_global_evictions", engine_.b4_spill_graph_global_evictions()},
                    // Wave-138F: 24h+ graph-pool fragmentation self-healer (default OFF).
                    // last_free_mib = effective min(hip,sysfs) used for reset decisions (W138F-fix).
                    {"b4_graph_mem_trim_interval", engine_.b4_graph_mem_trim_interval()},
                    {"b4_graph_reset_min_free_mib", engine_.b4_graph_reset_min_free_mib()},
                    {"b4_graph_mem_trim_calls", engine_.b4_graph_mem_trim_calls()},
                    {"b4_graph_low_vram_resets", engine_.b4_graph_low_vram_resets()},
                    {"b4_graph_mem_last_free_mib", engine_.b4_graph_mem_last_free_mib()},
                    {"b4_graph_mem_last_hip_free_mib", engine_.b4_graph_mem_last_hip_free_mib()},
                    {"b4_graph_mem_last_sysfs_free_mib", engine_.b4_graph_mem_last_sysfs_free_mib()},
                    // Wave-140C: full-scope heal + bounded seg8m graph-cache telemetry.
                    {"b4_graph_heal_full_scope", engine_.b4_graph_heal_full_scope()},
                    {"seg8m_graph_cache_cap", engine_.seg8m_graph_cache_cap()},
                    {"seg8m_graph_evictions", engine_.seg8m_graph_evictions()},
                    {"b4_graph_mem_last_reset_recovered_mib", engine_.b4_graph_mem_last_reset_recovered_mib()},
                    {"b4_graph_mem_total_recovered_mib", engine_.b4_graph_mem_total_recovered_mib()},
                    {"b4_graph_collapse_slot_mask_enabled", engine_.w133e_b4_graph_collapse_slot_mask_enabled()},
                    {"b4_pkt_bans_unified_enabled", engine_.w133e_b4_pkt_bans_unified_enabled()},
                    {"b4_graph_key_pkt_collapse_enabled", engine_.w138c_b4_graph_key_pkt_collapse_enabled()},
                    {"b4_spill_graph_key_pkt_collapsed", engine_.b4_spill_graph_key_pkt_collapsed()},
                    {"b4_spill_graph_key_churn", [&]() -> nlohmann::json {
                        const auto& c = engine_.w138c_b4_graph_key_churn();
                        auto field = [](const hf::nemochonk::w138c::FieldChurn& f) -> nlohmann::json {
                            return {
                                {"diff", f.diff.load(std::memory_order_relaxed)},
                                {"unique", f.unique.load(std::memory_order_relaxed)}
                            };
                        };
                        return {
                            {"total_miss_captures", c.total_miss_captures.load(std::memory_order_relaxed)},
                            {"M", field(c.M)},
                            {"slot_dk_packed", field(c.slot_dk_packed)},
                            {"sample", field(c.sample)},
                            {"slot_perm_key", field(c.slot_perm_key)},
                            {"active_len_bucket", field(c.active_len_bucket)},
                            {"active_slot_mask", field(c.active_slot_mask)},
                            {"b4_hard_mask", field(c.b4_hard_mask)},
                            {"router_root_row_mask", field(c.router_root_row_mask)},
                            {"lora_active", field(c.lora_active)},
                            {"lora_variant", field(c.lora_variant)},
                            {"adapter_hash", field(c.adapter_hash)},
                            {"graph_gen", field(c.graph_gen)},
                            {"vram_idx_pool", field(c.vram_idx_pool)},
                            {"bans", field(c.bans)},
                            {"other", field(c.other)}
                        };
                    }()},
                    {"b4_spill_graph_rejects", engine_.w123_b4_spill_graph_rejects()},
                    {"b4_spill_graph_destroy_calls", engine_.w123_b4_spill_graph_destroy_calls()},
                    {"b4_spill_graph_destroy_skipped", engine_.w123_b4_spill_graph_destroy_skipped()},
                    {"b4_sb_per_row_decensor_enabled", engine_.w125_b4_sb_per_row_decensor_enabled()},
                    {"b4_spill_graph_last_reject", [&]() -> nlohmann::json {
                        const int r = engine_.w123_b4_spill_graph_last_reject();
                        return {{"code", r}, {"reason", engine_.w123_b4_spill_graph_reject_str(r)}};
                    }()},
                    {"b4_spill_graph_reject_hist", [&]() -> nlohmann::json {
                        nlohmann::json j = nlohmann::json::object();
                        for (int i = 0; i < hf::nemochonk::w123::kB4SpillGraphRejectCount; ++i) {
                            j[hf::nemochonk::w123::kB4SpillGraphRejectStr[i]] = engine_.w123_b4_spill_graph_reject_count(i);
                        }
                        return j;
                    }()},
                    {"shared_lora_admits", rs.shared_lora_admits},
                    {"divergent_lora_rejects", rs.divergent_lora_rejects},
                    {"grammar_masked_steps", rs.grammar_masked_steps},
                    {"admission_spill_backpressure_rejects", rs.spill_backpressure_rejects},
                    {"operator_slot_cap", engine_.batch_operator_slot_cap()},
                    {"b4_specdepth_enabled", engine_.b4_specdepth_enabled()},
                    {"b4_specdepth_steps_base", engine_.b4_specdepth_steps_base()},
                    {"b4_specdepth_steps_v4", engine_.b4_specdepth_steps_v4()},
                    // Wave-136-A: GDP batch-parallel dispatch counters (host-side, no GPU atomics).
                    {"b4_gdp_par_spectral_calls", engine_.b4_gdp_par_spectral_calls()},
                    {"b4_gdp_par_ghost_calls", engine_.b4_gdp_par_ghost_calls()},
                    {"b4_gdp_par_fallbacks", engine_.b4_gdp_par_fallbacks()},
                    {"b4_gdp_par_spectral_enabled", hf::nemochonk::w111::b4_gdp_parallel_spectral_enabled()},
                    {"b4_gdp_par_compact_enabled", hf::nemochonk::w111::b4_gdp_parallel_compact_enabled()},
                    {"specdepth_longctx_bypass_pos", hf::nemochonk::w111::specdepth_longctx_bypass_pos()},
                    {"specdepth_longctx_bypass_rounds", hf::nemochonk::w111::specdepth_longctx_bypass_rounds().load(std::memory_order_relaxed)},
                    // Wave-115 P1: calibration telemetry (reject precedence + worst-slot H_min histogram).
                    {"b4_specdepth_h_easy", engine_.b4_specdepth_h_easy_nats()},
                    {"b4_specdepth_allow_persistent", engine_.b4_specdepth_allow_persistent()},
                    {"b4_specdepth_h_easy_persistent", engine_.b4_specdepth_h_easy_persistent_nats()},
                    {"b4_specdepth_persistent_steps", engine_.b4_specdepth_persistent_steps()},
                    {"b4_specdepth_reject", [&]() -> nlohmann::json {
                        nlohmann::json j = nlohmann::json::object();
                        for (int i = 0; i < hf::nemochonk::w111::kB4SpecDepthRejectCount; ++i) {
                            j[hf::nemochonk::w111::kB4SpecDepthRejectStr[i]] = engine_.b4_specdepth_reject_count(i);
                        }
                        return j;
                    }()},
                    {"b4_specdepth_worst_h_hist", [&]() -> nlohmann::json {
                        static constexpr const char* kLbl[hf::nemochonk::w111::kB4SpecDepthHistBuckets] = {
                            "le_0.05", "le_0.10", "le_0.15", "le_0.20", "le_0.30", "le_0.50", "le_1.00", "gt_1.00"};
                        nlohmann::json j = nlohmann::json::object();
                        for (int i = 0; i < hf::nemochonk::w111::kB4SpecDepthHistBuckets; ++i) {
                            j[kLbl[i]] = engine_.b4_specdepth_h_hist(i);
                        }
                        return j;
                    }()},
                    // Wave-125-B: per-slot SpecDepth + V4 m=2..k active-row compaction + DSA K4V2 gather stash.
                    {"b4_per_row_specdepth_enabled", engine_.b4_per_row_specdepth_enabled()},
                    {"b4_specdepth_mixed_steps", engine_.b4_specdepth_mixed_steps()},
                    {"b4_specdepth_rows_saved", engine_.b4_specdepth_rows_saved()},
                    {"b4_specdepth_nodraft_rescued", engine_.b4_specdepth_nodraft_rescued()},
                    {"b4_specdepth_compact_fallbacks", engine_.b4_specdepth_compact_fallbacks()},
                    // Wave-134-D
                    {"b4_specdepth_nodraft_ema_enabled", engine_.b4_specdepth_nodraft_ema_enabled()},
                    {"b4_specdepth_hysteresis_nats", engine_.b4_specdepth_hysteresis_nats()},
                    {"b4_specdepth_nodraft_ema_rescued", engine_.b4_specdepth_nodraft_ema_rescued()},
                    {"b4_specdepth_hysteresis_holds", engine_.b4_specdepth_hysteresis_holds()},
                    {"b4_v4_micro_collapse_enabled", w138d::enabled.load()},
                    {"b4_v4_micro_collapse_dispatches", w138d::dispatches.load()},
                    {"b4_v4_micro_collapse_launches_saved", w138d::launches_saved.load()},
                    {"b4_v4_micro_collapse_ctas_before", w138d::ctas_before.load()},
                    {"b4_v4_micro_collapse_ctas_after", w138d::ctas_after.load()},
                    {"b4_v4_selfcost_m3_enabled", engine_.b4_v4_selfcost_m3_enabled()},
                    {"b4_v4_selfcost_tau_ratio", engine_.b4_v4_selfcost_tau_ratio()},
                    {"b4_v4_selfcost_m3_checked", engine_.b4_v4_selfcost_m3_checked()},
                    {"b4_v4_selfcost_m3_skipped", engine_.b4_v4_selfcost_m3_skipped()},
                    {"b4_specdepth_slot_reason", [&]() -> nlohmann::json {
                        nlohmann::json j = nlohmann::json::object();
                        for (int i = 0; i < hf::nemochonk::w125b::kB4SlotReasonCount; ++i) {
                            j[hf::nemochonk::w125b::kB4SlotReasonStr[i]] = engine_.b4_specdepth_slot_reason(i);
                        }
                        return j;
                    }()},
                    {"b4_kv_stash_enabled", engine_.b4_kv_stash_enabled()},
                    {"b4_kv_stash_all_m_enabled", engine_.b4_kv_stash_all_m_enabled()},
                    {"b4_kv_stash_gathers", engine_.b4_kv_stash_gathers()},
                    {"b4_kv_stash_reuses", engine_.b4_kv_stash_reuses()},
                    {"b4_kv_stash_pcie_bytes_saved", engine_.b4_kv_stash_pcie_bytes_saved()},
                    {"b4_m1_kv_dedup_enabled", engine_.b4_m1_kv_dedup_enabled()},
                    {"b4_m1_kv_dedup_steps", engine_.b4_m1_kv_dedup_steps()},
                    {"b4_m1_kv_dedup_fallbacks", engine_.b4_m1_kv_dedup_fallbacks()},
                    {"b4_ctrl_region_ready", engine_.b4_ctrl_region_ready()},
                    {"b4_ctrl_region_bytes", engine_.b4_ctrl_region_bytes()},
                    // Wave-126A: N48 root_row_mask + adaptive K=3 (M=16) + batched sparse MTP drafting.
                    {"b4_elastic12_enabled", engine_.b4_elastic12_enabled()},
                    {"b4_elastic12_steps", engine_.b4_elastic12_steps()},
                    {"b4_elastic12_k3_slots", engine_.b4_elastic12_k3_slots()},
                    {"b4_elastic12_k4_slots", engine_.b4_elastic12_k4_slots()},
                    {"b4_elastic12_rows_redistributed", engine_.b4_elastic12_rows_redistributed()},
                    // Wave-144-B (N94-H23B): exact canonical sorted-key cardinality for the live floor mode
                    // (39 without the fairness floor, 11 with k_min = 1). Library + telemetry only.
                    {"b4_elastic12_canonical_sort", w143a::parse_bool_env(std::getenv(w144b::kEnvElastic12CanonicalSort))},
                    {"b4_elastic12_canonical_key_count", static_cast<uint64_t>(w142a::canonical_key_count(
                        w143a::parse_bool_env(std::getenv(w144b::kEnvElastic12CanonicalSort))))},
                    // Wave-145-A: Zero-hipGraphExec B=4 AQL-2 live replay + canonical Elastic-12 engine telemetry.
                    {"b4_aql2_zero_exec_enabled", engine_.b4_aql2_zero_exec_enabled()},
                    {"b4_aql2_zero_exec_captures", engine_.b4_aql2_zero_exec_captures()},
                    {"b4_aql2_zero_exec_replays", engine_.b4_aql2_zero_exec_replays()},
                    {"b4_aql2_zero_exec_fallbacks", engine_.b4_aql2_zero_exec_fallbacks()},
                    {"b4_aql2_zero_exec_instantiates_skipped", engine_.b4_aql2_zero_exec_instantiates_skipped()},
                    {"b4_aql2_zero_exec_reject_reason", engine_.b4_aql2_zero_exec_reject_reason()},
                    // Wave-153-A: Zero-hipGraphExec B=4 AQL-2 verify-cache telemetry.
                    {"b4_aql2_verify_zero_exec_enabled", engine_.b4_aql2_verify_zero_exec_enabled()},
                    {"b4_aql2_verify_zero_exec_captures", engine_.b4_aql2_verify_zero_exec_captures()},
                    {"b4_aql2_verify_zero_exec_replays", engine_.b4_aql2_verify_zero_exec_replays()},
                    {"b4_aql2_verify_zero_exec_execs_freed", engine_.b4_aql2_verify_zero_exec_execs_freed()},
                    {"b4_aql2_verify_zero_exec_fallbacks", engine_.b4_aql2_verify_zero_exec_fallbacks()},
                    {"b4_aql2_verify_zero_exec_evictions", engine_.b4_aql2_verify_zero_exec_evictions()},
                    {"b4_aql2_verify_zero_exec_reject_code", engine_.b4_aql2_verify_zero_exec_reject_code()},
                    {"b4_elastic12_canonical_sort_active", engine_.b4_elastic12_canonical_sort_active()},
                    {"b4_elastic12_canonical_keys_observed", engine_.b4_elastic12_canonical_keys_observed()},
                    {"b4_elastic12_kmin1_enforced", engine_.b4_elastic12_kmin1_enforced()},
                    {"b4_mtp_ragged_k4_enabled", engine_.b4_mtp_ragged_k4_enabled()},
                    {"b4_mtp_ragged_k4_slots", engine_.b4_mtp_ragged_k4_slots()},
                    {"b4_mtp_ragged_k1_slots", engine_.b4_mtp_ragged_k1_slots()},
                    {"b4_mtp_ragged_budget_trims", engine_.b4_mtp_ragged_budget_trims()},
                    {"b4_mtp_adaptive_k3_enabled", engine_.b4_mtp_adaptive_k3_enabled()},
                    {"b4_mtp_k3_slots_promoted", engine_.b4_mtp_k3_slots_promoted()},
                    {"b4_mtp_k3_slots_held_k2", engine_.b4_mtp_k3_slots_held_k2()},
                    {"b4_router_root_mask_active", engine_.b4_router_root_mask_active()},
                    {"b4_mtp_sparse_batched_enabled", engine_.b4_mtp_sparse_batched_enabled()},
                    {"b4_mtp_sparse_batched_calls", engine_.b4_mtp_sparse_batched_calls()},
                    {"b4_mtp_sparse_batched_fallbacks", engine_.b4_mtp_sparse_batched_fallbacks()},
                    // Wave-136-B: MTP conf-stop (default OFF) + SpecSplice/EMA full-skip lever.
                    {"b4_mtp_conf_stop_enabled", engine_.b4_mtp_conf_stop_enabled()},
                    {"b4_mtp_conf_stop_tau", engine_.b4_mtp_conf_stop_tau()},
                    {"b4_mtp_conf_stop_slots", engine_.b4_mtp_conf_stop_slots()},
                    {"b4_mtp_conf_stop_steps", engine_.b4_mtp_conf_stop_steps()},
                    {"b4_mtp_conf_stop_full_pass_skips", engine_.b4_mtp_conf_stop_full_pass_skips()},
                    {"b4_specsplice_skip_mtp_with_ema", b4_splice::skip_mtp_with_ema_enabled()},
                    // Wave-129A: Elastic XTX GDDR6 VRAM Index Pool + MTP-1L-only Top-K Tau/MinK telemetry.
                    {"b4_vram_idx_pool_enabled", engine_.w129a_b4_vram_idx_pool_active()},
                    {"b4_vram_idx_pool_slot_cap", engine_.w129a_b4_vram_idx_slot_cap()},
                    {"b4_vram_idx_pool_hot_layers", engine_.w129a_b4_vram_idx_hot_layers()},
                    {"b4_vram_idx_pool_outside_mib", engine_.w129a_b4_vram_idx_outside_mib()},
                    {"b4_vram_idx_pool_total_mib", engine_.w129a_b4_vram_idx_total_mib()},
                    {"b4_vram_idx_pool_probe_gbs", engine_.w129a_b4_vram_idx_probe_gbs()},
                    {"b4_vram_idx_pool_steps", engine_.w129a_b4_vram_idx_steps()},
                    {"b4_vram_idx_pool_host_fallbacks", engine_.w129a_b4_vram_idx_host_fallbacks()},
                    {"b4_vram_idx_pool_catchup_syncs", engine_.w129a_b4_vram_idx_catchup_syncs()},
                    {"b4_vram_idx_pool_pcie_bytes_saved", engine_.w129a_b4_vram_idx_pcie_bytes_saved()},
                    // Wave-130-D: Hybrid split-tail GDDR6+Host index scan telemetry.
                    {"b4_vram_idx_split_tail_enabled", engine_.w130d_b4_vram_idx_split_tail_enabled()},
                    {"b4_vram_idx_split_tail_steps", engine_.w130d_b4_vram_idx_split_tail_steps()},
                    {"b4_vram_idx_split_tail_host_bytes", engine_.w130d_b4_vram_idx_split_tail_host_bytes()},
                    {"mtp_only_topk_tau", engine_.w129a_mtp_only_topk_tau()},
                    {"mtp_only_min_k", engine_.w129a_mtp_only_min_k()}
                };
            }()},
            {"sa_hcb", {
                {"enabled", resolve_sa_hcb_antiloop_from_env()},
                {"triggers", sa_hcb_triggers_.load(std::memory_order_relaxed)},
                {"sam_exact", sa_hcb_sam_triggers_.load(std::memory_order_relaxed)},
                {"simhash64", sa_hcb_simhash_triggers_.load(std::memory_order_relaxed)},
                {"jl_cosine", sa_hcb_jl_triggers_.load(std::memory_order_relaxed)},
                {"cycle_mask_armed", engine_.dsa_cycle_span_mask_armed()},
                {"cycle_mask_lo", engine_.dsa_cycle_mask_lo()},
                {"cycle_mask_hi", engine_.dsa_cycle_mask_hi()}
            }},
            {"hsr", [&]() -> nlohmann::json {
                const auto hs = engine_.hsr_stats();
                return nlohmann::json{
                    {"enabled", engine_.hsr_enabled()},
                    {"eligible", engine_.hsr_eligible()},
                    {"vram_only_active", engine_.hsr_vram_only_dsa_mode()},
                    {"hsr_rounds", hs.hsr_rounds},
                    {"hsr_drafted", hs.hsr_drafted},
                    {"hsr_accepted", hs.hsr_accepted},
                    {"hsr_early_flushes", hs.hsr_early_flushes},
                    {"hsr_nan_flushes", hs.hsr_nan_flushes},
                    {"hsr_k1_star", hs.hsr_k1_star},
                    {"alpha_ema", hs.alpha_ema},
                    {"t_scan_ema_ms", hs.t_scan_ema_ms},
                    {"t_fast_ema_ms", hs.t_fast_ema_ms},
                    {"t_verify_per_tok_ema_ms", hs.t_verify_per_tok_ema_ms}
                };
            }()},
            {"apsc_hsr_blp", [&]() -> nlohmann::json {
                const auto ap = engine_.apsc_hsr_blp_stats();
                return nlohmann::json{
                    {"enabled", ap.enabled},
                    {"rounds", ap.rounds},
                    {"zero_fallback_certs", ap.zero_fallback_certs},
                    {"partial_fallback_blocks", ap.partial_fallback_blocks},
                    {"total_blocks", ap.total_blocks},
                    {"avg_overlap_ms", std::round(ap.avg_overlap_ms * 1000.0) / 1000.0}
                };
            }()},
            {"bp_ctc", {
                {"enabled", bp_ctc_enabled_},
                {"probe_stride", bp_ctc_probe_stride_},
                {"probes_run", bp_ctc_probes_run_.load(std::memory_order_relaxed)},
                {"early_thinks_triggered", bp_ctc_early_thinks_triggered_.load(std::memory_order_relaxed)},
                {"vetoes_contradiction", bp_ctc_vetoes_contradiction_.load(std::memory_order_relaxed)},
                {"tokens_saved_est", bp_ctc_tokens_saved_est_.load(std::memory_order_relaxed)}
            }},
            {"bp1s_deferred_audit", {
                {"enabled", bp1s_enabled_},
                {"real_exec_enabled", bp1s_enabled_ && bp1s_real_exec_enabled_},
                {"min_skip", bp1s_min_skip_},
                {"lut_loaded", static_cast<bool>(bp3_lut_)},
                {"lut_path", bp3_lut_path_},
                {"sync_rounds", bp1s_sync_rounds_.load(std::memory_order_relaxed)},
                {"skipped_tokens", bp1s_skipped_tokens_.load(std::memory_order_relaxed)},
                {"verified_ok", bp1s_verified_ok_.load(std::memory_order_relaxed)},
                {"rollbacks", bp1s_rollbacks_.load(std::memory_order_relaxed)},
                {"bp3_bpe_vetoes", bp1s_bp3_bpe_vetoes_.load(std::memory_order_relaxed)},
                {"real_exec_rounds", bp1s_real_exec_rounds_.load(std::memory_order_relaxed)},
                {"real_exec_skipped_tokens", bp1s_real_exec_skipped_tokens_.load(std::memory_order_relaxed)},
                {"real_exec_m_sum", bp1s_real_exec_m_sum_.load(std::memory_order_relaxed)},
                {"real_exec_rollbacks", bp1s_real_exec_rollbacks_.load(std::memory_order_relaxed)},
                {"real_exec_clamped", bp1s_real_exec_clamped_.load(std::memory_order_relaxed)}
            }},
            {"ak5_gdp3_ring", {
                {"enabled", engine_.ak5_gdp3_ring_enabled()},
                {"interval", engine_.ak5_ring_interval()},
                {"generation", engine_.ak5_generation()},
                {"host_bytes", engine_.ak5_allocated_host_bytes()},
                {"captures", engine_.ak5_captures()},
                {"rollbacks", engine_.ak5_rollbacks()}
            }},
            {"pro7_dual_gpu", [&]() -> nlohmann::json {
                const auto p7 = engine_.pro7_dual_gpu_stats();
                return nlohmann::json{
                    {"enabled", p7.enabled},
                    {"connected", p7.connected},
                    {"remote_tokens", p7.remote_tokens},
                    {"remote_calls", p7.remote_calls},
                    {"remote_timeouts", p7.remote_timeouts},
                    {"fallback_count", p7.fallback_count},
                    {"reconnect_count", p7.reconnect_count},
                    {"avg_rtt_us", p7.avg_rtt_us},
                    {"decode_rtt_us", p7.decode_rtt_us},
                    {"decode_calls", p7.decode_calls},
                    // Wave-123-E: DsaDecodeBatchSlots is counted separately from decode_calls
                    // (I 270-280/1305-1312/1350/2377); export it so the batch A/B is not judged blind.
                    {"batch_slot_calls", p7.batch_slot_calls},
                    {"append_rtt_us", p7.append_rtt_us},
                    {"append_calls", p7.append_calls},
                    {"rolm_rtt_us", p7.rolm_rtt_us},
                    {"rolm_calls", p7.rolm_calls},
                    // Wave-118-A: NEFON_PRO7_LAZY_TRUNCATE=1 rollback-truncate folding telemetry.
                    {"lazy_truncate_enabled", p7.lazy_truncate_enabled},
                    {"prefix_skip_enabled", p7.prefix_skip_enabled},
                    {"prefix_skip_hits", p7.prefix_skip_hits},
                    {"prefix_skip_rows_saved", p7.prefix_skip_rows_saved},
                    {"prefix_skip_fallbacks", p7.prefix_skip_fallbacks},
                    // Wave-120 B: HTTP reset_before_prefill deferrals into eval_prefill_impl.
                    {"prefix_skip_http_defers", p7.prefix_skip_http_defers},
                    {"prefix_skip_http_fallbacks", p7.prefix_skip_http_fallbacks},
                    {"stage_d2h_opt", p7.stage_d2h_opt},
                    {"lazy_truncates_deferred", p7.lazy_truncates_deferred},
                    {"lazy_truncates_folded", p7.lazy_truncates_folded},
                    {"lazy_truncates_flushed", p7.lazy_truncates_flushed},
                    // Wave-117C: NEFON_PRO7_XTX_PHASE_TIMING=1 per-phase XTX/host decode-round profile.
                    {"xtx_phase", [&]() -> nlohmann::json {
                        namespace w117c = hf::nemochonk::w117c;
                        const auto ph = engine_.pro7_xtx_phase_snapshot();
                        nlohmann::json j{{"enabled", ph.enabled}};
                        for (int i = 0; i < w117c::kNumXtxPhases; ++i) {
                            const auto p = static_cast<w117c::XtxPhase>(i);
                            const auto& st = ph.at(p);
                            const std::string nm = w117c::xtx_phase_name(p);
                            j[nm + "_us"] = std::round(st.total_us() * 10.0) / 10.0;
                            j[nm + "_calls"] = st.calls;
                            j[nm + "_avg_us"] = std::round(st.avg_us() * 100.0) / 100.0;
                            j[nm + "_max_us"] = std::round(st.max_us() * 10.0) / 10.0;
                        }
                        j["seg_hits"] = ph.count(w117c::XtxCounter::SegHits);
                        j["eager_layers"] = ph.count(w117c::XtxCounter::EagerLayers);
                        j["pipelined"] = ph.count(w117c::XtxCounter::Pipelined);
                        j["sync_appends"] = ph.count(w117c::XtxCounter::SyncAppends);
                        j["direct_out"] = ph.count(w117c::XtxCounter::DirectOut);
                        return j;
                    }()}
                };
            }()},
            {"sprt_backtrack", {
                {"enabled", resolve_sprt_latent_backtrack_from_env()},
                {"checkpoint_stride", resolve_sprt_checkpoint_stride_from_env()},
                {"checkpoints", sprt_checkpoints_.load(std::memory_order_relaxed)},
                {"triggers", sprt_triggers_.load(std::memory_order_relaxed)},
                {"ak5_rollbacks", sprt_ak5_rollbacks_.load(std::memory_order_relaxed)},
                {"progress_vetoes", sprt_progress_vetoes_.load(std::memory_order_relaxed)},
                {"livelock_caps", sprt_livelock_caps_.load(std::memory_order_relaxed)},
                {"junction_bans", sprt_junction_bans_.load(std::memory_order_relaxed)}
            }},
            {"uam_tree_a3b2", [&]() -> nlohmann::json {
                bool wss_on = false;
                float wss_eps = 0.0f;
                resolve_wss_moe_singleton_from_env(wss_on, wss_eps);
                return nlohmann::json{
                    {"enabled", resolve_uam_tree_a3b2_from_env()},
                    {"wss_moe_active", wss_on},
                    {"wss_moe_eps", wss_eps},
                    {"attempts", uam_tree_a3b2_attempts_.load(std::memory_order_relaxed)},
                    {"used", uam_tree_a3b2_used_.load(std::memory_order_relaxed)},
                    {"branch_a_wins", uam_tree_a3b2_branch_a_wins_.load(std::memory_order_relaxed)},
                    {"branch_b_wins", uam_tree_a3b2_branch_b_wins_.load(std::memory_order_relaxed)},
                    {"accepted_tokens", uam_tree_a3b2_accepted_tokens_.load(std::memory_order_relaxed)},
                    {"gate_rejects", uam_tree_a3b2_gate_rejects_.load(std::memory_order_relaxed)}
                };
            }()},
            {"specsplice", {
                {"enabled", resolve_specsplice_k12_from_env()},
                {"max_k", resolve_specsplice_max_k_from_env()},
                {"steps", specsplice_steps_.load(std::memory_order_relaxed)},
                {"drafted", specsplice_drafted_.load(std::memory_order_relaxed)},
                {"accepted", specsplice_accepted_.load(std::memory_order_relaxed)},
                {"mtp_splices", specsplice_mtp_splices_.load(std::memory_order_relaxed)},
                {"anchor_hits", specsplice_anchor_hits_.load(std::memory_order_relaxed)},
                {"clamped", specsplice_clamped_.load(std::memory_order_relaxed)}
            }},
            {"conformal_think_stop", {
                {"enabled", specsplice_k12::parse_bool_env(hf::env::get("NEFON_CONFORMAL_THINK_STOP"))},
                {"conformal_think_stop_enabled", specsplice_k12::parse_bool_env(hf::env::get("NEFON_CONFORMAL_THINK_STOP"))},
                {"conformal_think_stop_ramps", hf::nemochonk::w136d::telemetry().ramps.load(std::memory_order_relaxed)},
                {"conformal_think_stop_loop_catches", hf::nemochonk::w136d::telemetry().loop_catches.load(std::memory_order_relaxed)},
                {"conformal_think_stop_convergences", hf::nemochonk::w136d::telemetry().convergences.load(std::memory_order_relaxed)}
            }},
            {"mswf_xuc", [&]() -> nlohmann::json {
                const uint64_t steps = mswf_steps_.load(std::memory_order_relaxed);
                const uint64_t tot_m = mswf_total_m_tot_.load(std::memory_order_relaxed);
                const uint64_t tot_k = mswf_total_draft_k_.load(std::memory_order_relaxed);
                return nlohmann::json{
                    {"enabled", specsplice_k12::parse_bool_env(hf::env::get("NEFON_B4_MSWF_WATERFILL"))},
                    {"steps", steps},
                    {"het_steps", mswf_het_steps_.load(std::memory_order_relaxed)},
                    {"avg_m_tot", steps ? (double(tot_m) / double(steps)) : 0.0},
                    {"avg_draft_k", steps ? (double(tot_k) / double(steps)) : 0.0},
                    {"last_m_tot", mswf_last_m_tot_.load(std::memory_order_relaxed)},
                    {"last_k", {
                        mswf_last_k_[0].load(std::memory_order_relaxed),
                        mswf_last_k_[1].load(std::memory_order_relaxed),
                        mswf_last_k_[2].load(std::memory_order_relaxed),
                        mswf_last_k_[3].load(std::memory_order_relaxed)
                    }}
                };
            }()},
            {"prefix_rescue", turn_anchor_ring_.stats_json(reasoning_restore_cache_enabled_, reasoning_restore_cache_)},
            {"idle_gap_scheduler", [&]() -> nlohmann::json {
                const auto ig = idle_gap_scheduler_.stats();
                return nlohmann::json{
                    {"enabled", ig.enabled},
                    {"delay_ms", ig.delay_ms},
                    {"tasks_completed", ig.tasks_completed},
                    {"tasks_preempted", ig.tasks_preempted},
                    {"idle_windows_harvested", ig.idle_windows_harvested},
                    {"avg_preempt_us", std::round(ig.avg_preempt_us * 100.0) / 100.0},
                    {"max_preempt_us", std::round(ig.max_preempt_us * 100.0) / 100.0},
                    {"queued_tasks", ig.queued_tasks},
                    {"thread_started", ig.thread_started}
                };
            }()},
            {"perf_audit", [&]() -> nlohmann::json {
                const auto rep = build_perf_audit_report();
                nlohmann::json findings = nlohmann::json::array();
                for (const auto& f : rep.findings) {
                    findings.push_back({
                        {"code", f.code},
                        {"severity", f.severity},
                        {"message", f.message},
                        {"recommendation", f.recommendation}
                    });
                }
                return nlohmann::json{
                    {"header_enabled", perf_audit_header_enabled_},
                    {"ok", rep.ok},
                    {"checks_run", rep.checks_run},
                    {"conflict_count", rep.conflict_count},
                    {"warn_count", rep.warn_count},
                    {"total_findings", rep.findings.size()},
                    {"header_value", rep.header_value},
                    {"findings", std::move(findings)}
                };
            }()},
            {"slot0", slots["slot0"]},
            {"slot1", slots["slot1"]},
            {"slot2", slots["slot2"]},
            {"decensor", decensor_status_json()},
            {"opdiag", build_opdiag_json()},
            {"deltaseam", ds_summary},
            {"kv_cache", kv_mode_str},
            {"statetier_int8", engine_.statetier_int8()},
            {"drafter", drafter_str},
            {"turbo", rc->turbo},
            {"evict_enabled", rc->evict},
            {"mtp_draft_k", mtp_draft_k_},
            {"verify_k_max", engine_.verify_k_max()},
            {"verify_capacity", engine_.verify_capacity()},
            {"nowait_bias", rc->nowait_bias},
            {"think_close_ramp", cfg_.think_close_ramp},
            {"mtp_think_exit_prob", cfg_.mtp_think_exit_prob},
            {"entropy_think_exit", cfg_.entropy_think_exit},
            {"think_exit_min_tokens", cfg_.think_exit_min_tokens},
            {"entropy_think_exit_steps", cfg_.entropy_think_exit_steps},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", busy_.load()},
            {"active_turn_seq", active_turn_seq_.load(std::memory_order_acquire)},
            {"priority_queue", {
                {"high", qcounts.high},
                {"normal", qcounts.normal},
                {"background", qcounts.background}
            }},
            {"batch", batch_telemetry_.to_json(
                hetero_runner_enabled_ || batch_coalesce_active(),
                hetero_studio_batch_enabled_,
                engine_max_batch_slots(engine_),
                batch_circuit_breaker_,
                scheduler_now_ms())},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"vram", {
                {"used_mib", std::round(vram.used_bytes / 104857.6) / 10.0},
                {"total_mib", std::round(vram.total_bytes / 104857.6) / 10.0}
            }},
            {"moe_cache", {
                {"vram_mib", std::round((ms.vram_bytes / 1048576.0) * 10.0) / 10.0},
                {"ram_mib", std::round((ms.ram_bytes / 1048576.0) * 10.0) / 10.0},
                {"nvme_mib", std::round((ms.nvme_bytes / 1048576.0) * 10.0) / 10.0},
                {"vram_slots", ms.vram_slots},
                {"ram_experts", ms.ram_experts},
                {"total_experts", ms.total_experts},
                {"vram_hits", ms.vram_hits},
                {"ram_misses", ms.ram_misses},
                {"nvme_misses", ms.nvme_misses},
                {"s2_redirects", ms.s2_redirects},
                {"tail_skips", ms.tail_skips},
                {"psr_reranks", ms.psr_reranks},
                {"m1_graphs", ms.m1_graphs},
                {"shortcut_overlaps", ms.shortcut_overlaps},
                {"vram_hit_rate", std::round(hit_rate * 1000.0) / 1000.0},
                {"dma_gib", std::round((double(ms.dma_bytes) / (1024.0 * 1024.0 * 1024.0)) * 100.0) / 100.0},
                {"mtp_outside_arena_active", ms.mtp_outside_arena_active},
                {"mtp_outside_arena_mib", std::round((double(ms.mtp_outside_arena_bytes) / 1048576.0) * 100.0) / 100.0},
                {"mtp_outside_probe_gbs", std::round(ms.mtp_outside_probe_gbs * 10.0) / 10.0},
                {"mtp_experts_resident", ms.mtp_experts_resident},
                {"mtp_experts_total", ms.mtp_experts_total}
            }},
            {"context", {
                {"seq_len", engine_.current_seq_len()},
                {"max_context", effective_max_ctx()}
            }},
            {"prefix_ring", {
                {"enabled", ps.enabled},
                {"kv_live", ps.live_slots},
                {"kv_slots", ps.max_slots},
                {"hits", ps.hits},
                {"saves", ps.saves},
                {"hit_ratio", prefix_telemetry_.ratio()},
                {"spill_mib", std::round((double(ps.ram_bytes) / (1024.0 * 1024.0)) * 10.0) / 10.0}
            }},
            {"totals", {
                {"requests", req_count_.load()},
                {"completed", completed_.load()},
                {"errors", err_count_.load()},
                {"cancelled", cancelled_.load()},
                {"prompt_tokens", total_prompt_tokens_.load()},
                {"prefix_hit_tokens", total_prefix_hit_tokens_.load()},
                {"output_tokens", total_output_tokens_.load()},
                {"reasoning_tokens", total_reasoning_tokens_.load()},
                {"prefill_s", total_prefill_us_.load() / 1e6},
                {"decode_s", total_decode_us_.load() / 1e6},
                {"decode_tokens", total_decode_tokens_.load()},
                {"spec_steps", total_spec_steps_.load()},
                {"batch_spec_steps", w124::stats.steps.load()},
                {"batch_spec_verified", w124::stats.verified.load()},
                {"batch_spec_accepted", w124::stats.accepted.load()},
                {"b4_pf_superbatch_chunks", w124::stats.chunks.load()},
                {"b4_pf_superbatch_tokens", w124::stats.tokens.load()},
                {"b4_pf_superbatch_fallbacks", w124::stats.fallbacks.load()},
                {"b4_pf_sb_last_reject", w124::reasons[size_t(w124::stats.last.load())]},
                {"b4_pf_sb_reject_reason", [] {
                    auto counts = nlohmann::json::object();
                    for (size_t i = 1; i < std::size(w124::reasons); ++i)
                        counts[w124::reasons[i]] = w124::stats.rejects[i].load();
                    return counts;
                }()},
                {"b4_pf_dual_fuse_hits", w124::stats.dual_fuse_hits.load()},
                {"b4_pf_interleave_4096_slices", w124::stats.slices4096.load()},
                {"b4_pf_short_range_256_hits", w124::stats.short256_hits.load()},
                {"b4_pf_interleave_slices", w124::stats.slices.load()},
                {"b4_pf_interleave_yields", w124::stats.yields.load()},
                {"spec_verified", total_spec_verified_.load()},
                {"spec_accepted", total_spec_accepted_.load()}
            }},
            {"active", telemetry_.active_json(static_cast<size_t>(std::max(0, engine_.current_seq_len())))},
            {"medians", telemetry_.medians_json()},
            {"context_buckets", telemetry_.context_buckets_json()},
            {"recent", [&]() {
                nlohmann::json arr = telemetry_.recent_json();
                std::lock_guard<std::mutex> lk(recent_effort_mtx_);
                for (auto& item : arr) {
                    if (item.is_object() && item.contains("id") && item["id"].is_number_unsigned()) {
                        auto it = recent_efforts_.find(item["id"].get<uint64_t>());
                        if (it != recent_efforts_.end()) {
                            item["reasoning_effort"] = it->second;
                        }
                    }
                }
                return arr;
            }()}
        };
    };

    auto build_ui_snapshot_json = [&](uint64_t since_seq, std::optional<uint64_t> since_trace) -> nlohmann::json {
        const size_t seq_len = live_progress_seq_len();
        const size_t max_ctx = static_cast<size_t>(std::max(0, effective_max_ctx()));
        const auto queued = collect_queued_snapshot();
        nlohmann::json live_session_json = live_monitor_.to_json(
            since_seq, seq_len, since_trace, max_ctx, queued);
        live_session_json["vram_tail_gbps"] = std::round(engine_.vram_tail_gbps() * 10.0) / 10.0;
        live_session_json["wddm_eviction_detected"] = engine_.wddm_eviction_detected();
        const auto lc_full = living_core_.build_status_json(make_living_core_snap());
        nlohmann::json lc_summary = {
            {"ok", true},
            {"living_core_dir", lc_full.value("living_core_dir", "")},
            {"readonly", lc_full.value("readonly", false)},
            {"files_present", lc_full.value("files_present", nlohmann::json::object())},
            {"engine", lc_full.value("engine", nlohmann::json::object())},
            {"training_live_status", lc_full.value("training_live_status", nlohmann::json(nullptr))},
            {"staging_status", lc_full.value("staging_status", nlohmann::json(nullptr))},
            {"canary_report", lc_full.value("canary_report", nlohmann::json(nullptr))},
            {"memcard_status", lc_full.value("memcard_status", nlohmann::json(nullptr))}
        };
        const auto slots = build_slots_json();
        const auto tw_snap = tool_wait_status();
        return {
            {"health", build_health_json()},
            {"stats", build_stats_json()},
            {"live_session", live_session_json},
            {"clm_stats", build_clm_stats_json()},
            {"decensor", decensor_status_json()},
            {"opdiag", build_opdiag_json()},
            {"slot0", slots["slot0"]},
            {"slot1", slots["slot1"]},
            {"slot2", slots["slot2"]},
            {"config", build_config_json()},
            {"ledger", live_monitor_.ledger_json()},
            {"gpu_telemetry", gpu_telemetry_.to_json()},
            {"living_core_summary", std::move(lc_summary)},
            {"tool_wait", {
                {"enabled", tw_snap.enabled},
                {"tool_wait_hot", tw_snap.tool_wait_hot},
                {"ttl_remaining_ms", tw_snap.ttl_remaining_ms},
                {"guest_active", tw_snap.guest_active},
                {"primary_resume_pending", tw_snap.primary_resume_pending},
                {"warm_chunk_preempt", warm_chunk_preempt_enabled()}
            }},
            {"active_turn_seq", active_turn_seq_.load(std::memory_order_acquire)}
        };
    };

    // Upgrade 2: Live CRT Abort & Force-Close-Think with atomic CAS & 409 on stale turn_seq.
    auto handle_active_ctl = [&](const httplib::Request& req, httplib::Response& res, uint64_t bit, const char* name) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", std::string("Invalid JSON: ") + e.what()}}), "application/json");
            return;
        }
        if (!body.is_object() || !body.contains("turn_seq") || !body["turn_seq"].is_number_unsigned()) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", "Expected unsigned integer 'turn_seq'"}}), "application/json");
            return;
        }
        const uint64_t want_seq = body["turn_seq"].get<uint64_t>();
        if (!apply_active_ctl_command(active_ctl_, want_seq, bit)) {
            res.status = 409;
            res.set_content(safe_json_dump(nlohmann::json{{"error", "turn already finished"}}), "application/json");
            return;
        }
        live_monitor_.add_trace("CTL", std::string(name) + " turn #" + std::to_string(want_seq), "OK", "warn");
        res.status = 200;
        res.set_content(safe_json_dump(nlohmann::json{{"ok", true}, {"turn_seq", want_seq}, {"action", name}}), "application/json");
    };
    svr.Post("/api/active/abort", [&](const httplib::Request& req, httplib::Response& res) {
        handle_active_ctl(req, res, kActiveCtlAbortBit, "abort");
    });
    svr.Post("/api/active/close-think", [&](const httplib::Request& req, httplib::Response& res) {
        handle_active_ctl(req, res, kActiveCtlCloseThinkBit, "close_think");
    });

    // Upgrade 3: Unified GET /api/ui-snapshot & Capped SSE GET /api/live-session/stream (max 4 viewers).
    svr.Get("/api/ui-snapshot", [&](const httplib::Request& req, httplib::Response& res) {
        uint64_t since_seq = 0;
        if (req.has_param("since_seq")) {
            try { since_seq = std::stoull(req.get_param_value("since_seq")); } catch (...) {}
        }
        std::optional<uint64_t> since_trace;
        if (req.has_param("since_trace")) {
            try { since_trace = std::stoull(req.get_param_value("since_trace")); } catch (...) {}
        }
        res.set_content(safe_json_dump(build_ui_snapshot_json(since_seq, since_trace)), "application/json");
    });

    svr.Get("/api/live-session/stream", [&](const httplib::Request& req, httplib::Response& res) {
        auto viewer_guard = std::make_shared<SseViewerGuard>(sse_viewers_, kMaxSseViewers);
        if (!viewer_guard->acquired()) {
            res.status = 503;
            res.set_content("{\"error\":\"max SSE viewers reached (4)\"}", "application/json");
            return;
        }
        uint64_t init_since_seq = 0;
        if (req.has_param("since_seq")) {
            try { init_since_seq = std::stoull(req.get_param_value("since_seq")); } catch (...) {}
        }
        std::optional<uint64_t> init_since_trace;
        if (req.has_param("since_trace")) {
            try { init_since_trace = std::stoull(req.get_param_value("since_trace")); } catch (...) {}
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, viewer_guard, init_since_seq, init_since_trace, build_ui_snapshot_json](
                size_t, httplib::DataSink& sink) mutable -> bool {
                uint64_t since_seq = init_since_seq;
                std::optional<uint64_t> since_trace = init_since_trace;
                uint64_t last_ver = live_monitor_.version();
                SseFrameCoalescer coalescer(std::chrono::milliseconds(100));
                auto current_sse_state = [&]() -> SseStateKey {
                    return SseStateKey{
                        busy_.load(std::memory_order_relaxed),
                        active_turn_seq_.load(std::memory_order_relaxed),
                        telemetry_.active_phase()
                    };
                };
                auto emit_snapshot = [&]() -> bool {
                    const auto st = current_sse_state();
                    const uint64_t ver_before = live_monitor_.version();
                    const auto snap = build_ui_snapshot_json(since_seq, since_trace);
                    if (snap.contains("live_session") && snap["live_session"].is_object()) {
                        const auto& ls = snap["live_session"];
                        since_seq = ls.value("latest_seq", since_seq);
                        since_trace = ls.value("latest_trace_seq", since_trace.value_or(0));
                    }
                    last_ver = ver_before;
                    coalescer.mark_emitted(SseFrameCoalescer::Clock::now(), st);
                    const std::string frame = "event: snapshot\ndata: " + safe_json_dump(snap) + "\n\n";
                    return sink.write(frame.data(), frame.size());
                };
                bool first = true;
                int idle_ticks = 0;
                try {
                    while (!stop_requested_.load(std::memory_order_relaxed) && sink.is_writable()) {
                        if (first) {
                            first = false;
                            if (!emit_snapshot()) break;
                            idle_ticks = 0;
                        }
                        const auto wait_ms = coalescer.next_wait(
                            SseFrameCoalescer::Clock::now(), std::chrono::milliseconds(250));
                        const bool changed = live_monitor_.wait_for_update(
                            last_ver, wait_ms, stop_requested_);
                        if (stop_requested_.load(std::memory_order_relaxed) || !sink.is_writable()) break;
                        const uint64_t cur_ver = live_monitor_.version();
                        const bool has_new_ver = changed && (cur_ver != last_ver);
                        const auto cur_state = current_sse_state();
                        if (coalescer.should_emit(SseFrameCoalescer::Clock::now(), cur_state, has_new_ver)) {
                            if (!emit_snapshot()) break;
                            idle_ticks = 0;
                        } else if (has_new_ver) {
                            last_ver = cur_ver;
                        } else if (!coalescer.pending_dirty()) {
                            if (++idle_ticks >= 8) { // periodic keepalive every ~2 s
                                idle_ticks = 0;
                                static constexpr const char kPing[] = ": keepalive\n\n";
                                if (!sink.write(kPing, sizeof(kPing) - 1)) break;
                            }
                        }
                    }
                } catch (...) {}
                sink.done();
                return false;
            });
    });

    // Upgrade 4: Daily Savings Ledger endpoint.
    svr.Get("/api/ledger", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(live_monitor_.ledger_json()), "application/json");
    });

    // Live Runtime Config APIs (GET /api/config, GET /api/config/spill-preview, POST /api/config).
    svr.Get("/api/config", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(build_config_json()), "application/json");
    });

    svr.Get("/api/config/spill-preview", [&](const httplib::Request& req, httplib::Response& res) {
        double limit_gib = 0.0;
        if (!req.has_param("limit_gib")) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"Missing query param limit_gib\"}", "application/json");
            return;
        }
        try {
            limit_gib = std::stod(req.get_param_value("limit_gib"));
        } catch (...) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"Invalid limit_gib\"}", "application/json");
            return;
        }
        if (!std::isfinite(limit_gib) || limit_gib < 1.0 || limit_gib > 16384.0) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"limit_gib must be in [1, 16384]\"}", "application/json");
            return;
        }
        const uint64_t lim_bytes = static_cast<uint64_t>(std::llround(limit_gib * 1024.0 * 1024.0 * 1024.0));
        if (!engine_.spill_enabled()) {
            res.set_content(safe_json_dump(nlohmann::json{
                {"ok", true}, {"enabled", false}, {"used_bytes", uint64_t{0}},
                {"limit_bytes", lim_bytes}, {"session_count", size_t{0}},
                {"oldest_unix", int64_t{0}}, {"would_delete_sessions", size_t{0}},
                {"would_free_bytes", uint64_t{0}}
            }), "application/json");
            return;
        }
        const auto prev = engine_.preview_spill_trim(lim_bytes);
        res.set_content(safe_json_dump(nlohmann::json{
            {"ok", true},
            {"enabled", true},
            {"used_bytes", prev.used_bytes},
            {"limit_bytes", prev.limit_bytes},
            {"session_count", prev.session_count},
            {"oldest_unix", prev.oldest_unix},
            {"would_delete_sessions", prev.would_delete_sessions},
            {"would_free_bytes", prev.would_free_bytes}
        }), "application/json");
    });

    svr.Post("/api/config", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json patch;
        try {
            patch = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}), "application/json");
            return;
        }
        {
            std::lock_guard<std::mutex> cfg_lk(cfg_mut_mtx_);
            const auto cur = rt_cfg_.load();
            RuntimeConfig next;
            std::string err;
            bool lora_changed = false;
            bool spill_changed = false;
            const int st = RuntimeConfigStore::validate_and_merge(
                *cur, patch, engine_.runtime_lora_names(), next, err, lora_changed, spill_changed);
            if (st != 200) {
                res.status = st;
                res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", err}}), "application/json");
                return;
            }
            PriorityTurnGate::Lease lora_lease;
            if (lora_changed) {
                lora_lease = turn_gate_.acquire_for(RequestPriority::High, nullptr, 250);
                if (!lora_lease) {
                    res.status = 409;
                    res.set_content("{\"ok\":false,\"error\":\"Engine busy; retry pinned_lora change\"}", "application/json");
                    return;
                }
            }
            if (spill_changed && engine_.spill_enabled()) {
                const uint64_t new_bytes = next.spill_limit_gib << 30;
                if (!engine_.set_spill_budget_bytes(new_bytes, /*persist=*/true)) {
                    res.status = 500;
                    res.set_content("{\"ok\":false,\"error\":\"Failed to update SSD spill budget\"}", "application/json");
                    return;
                }
            }
            if (lora_changed) {
                std::lock_guard<std::mutex> lk(pinned_lora_mtx_);
                pinned_lora_ = next.pinned_lora;
            }
            if (next.living_core_readonly && !cur->living_core_readonly) {
                (void)living_core_.set_readonly(true);
            }
            rt_cfg_.store(std::move(next));
        }
        live_monitor_.notify_update();
        res.status = 200;
        res.set_content(safe_json_dump(build_config_json()), "application/json");
    });

    // Workspace -> .clm Hunk Ingest (async 2,048-token slices, raw + JSON-escaped, replace=true, draft-only).
    svr.Post("/v1/clm/ingest_workspace", [&](const httplib::Request& req, httplib::Response& res) {
        if (!clm_) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"CLM sidecar is not enabled\"}", "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}), "application/json");
            return;
        }
        if (!body.is_object() || !body.contains("files") || !body["files"].is_array()) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"Expected object with 'files' array\"}", "application/json");
            return;
        }
        if (body["files"].size() > kClmIngestMaxFiles) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{
                {"ok", false},
                {"error", "Ingest exceeds safe limit of 256 files"}
            }), "application/json");
            return;
        }
        const std::string workspace = body.value("workspace", "");
        const uint8_t scope_id = workspace.empty()
            ? parse_clm_scope_id(body)
            : derive_workspace_clm_scope(nlohmann::json::object(), workspace, nlohmann::json::array());

        std::vector<ClmIngestJob> jobs;
        size_t total_raw_bytes = 0;
        size_t total_tokens = 0;
        for (const auto& f : body["files"]) {
            if (!f.is_object()) continue;
            const std::string fpath = f.value("path", "");
            const std::string frev = f.value("rev", "");
            if (!f.contains("hunks") || !f["hunks"].is_array()) continue;
            ClmIngestJob job;
            job.scope_id = scope_id;
            job.path = fpath;
            job.rev = frev;
            for (const auto& hk : f["hunks"]) {
                if (!hk.is_string()) continue;
                const std::string raw = hk.get<std::string>();
                if (raw.empty()) continue;
                if (raw.size() > kClmIngestMaxRawBytes - total_raw_bytes) {
                    res.status = 400;
                    res.set_content(safe_json_dump(nlohmann::json{
                        {"ok", false},
                        {"error", "Ingest exceeds safe limit of 256 KiB raw text"}
                    }), "application/json");
                    return;
                }
                total_raw_bytes += raw.size();
                const auto raw_ids = tok_.encode(raw, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
                if (raw_ids.size() > kClmIngestMaxTokens - total_tokens) {
                    res.status = 400;
                    res.set_content(safe_json_dump(nlohmann::json{
                        {"ok", false},
                        {"error", "Ingest exceeds safe limit of 32,768 tokens"}
                    }), "application/json");
                    return;
                }
                total_tokens += raw_ids.size();
                for (int64_t tid : raw_ids) job.raw_tokens.push_back(static_cast<int32_t>(tid));
                const std::string esc = clm_json_escape(raw);
                const auto esc_ids = tok_.encode(esc, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
                if (esc_ids.size() > kClmIngestMaxTokens - total_tokens) {
                    res.status = 400;
                    res.set_content(safe_json_dump(nlohmann::json{
                        {"ok", false},
                        {"error", "Ingest exceeds safe limit of 32,768 tokens"}
                    }), "application/json");
                    return;
                }
                total_tokens += esc_ids.size();
                for (int64_t tid : esc_ids) job.esc_tokens.push_back(static_cast<int32_t>(tid));
            }
            if (!job.raw_tokens.empty() || !job.esc_tokens.empty() ||
                (!job.path.empty() && !job.rev.empty())) {
                jobs.push_back(std::move(job));
            }
        }

        const uint64_t replaced_before = clm_ingest_replaced_.load(std::memory_order_relaxed);
        bool shutting_down = false;
        if (!enqueue_clm_ingest_jobs(std::move(jobs), &shutting_down)) {
            res.status = shutting_down ? 503 : 429;
            res.set_content(safe_json_dump(nlohmann::json{
                {"ok", false},
                {"error", shutting_down
                    ? std::string("Server shutting down")
                    : ("CLM ingest queue full (max " + std::to_string(kMaxClmIngestQueue) + ")")}
            }), "application/json");
            return;
        }
        res.status = 200;
        res.set_content(safe_json_dump(nlohmann::json{
            {"ok", true},
            {"queued", true},
            {"scope_id", scope_id},
            {"tokens", total_tokens},
            {"replaced", replaced_before}
        }), "application/json");
    });

    svr.Get("/api/decensor", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(nlohmann::json{{"ok", true}, {"decensor", decensor_status_json()}}), "application/json");
    });

    svr.Post("/api/decensor", [&](const httplib::Request& req, httplib::Response& res) {
        if (!engine_.has_decensor_loaded()) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{
                {"ok", false},
                {"error", "No --decensor map loaded at startup"},
                {"decensor", decensor_status_json()}
            }), "application/json");
            return;
        }
        nlohmann::json body = nlohmann::json::object();
        if (!req.body.empty()) {
            try {
                body = nlohmann::json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}), "application/json");
                return;
            }
        }
        if (!body.is_object()) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Expected JSON object"}}), "application/json");
            return;
        }
        const auto cur = engine_.decensor_status();
        bool enabled = cur.enabled;
        if (body.contains("enabled")) {
            if (!body["enabled"].is_boolean()) {
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "'enabled' must be a boolean"}}), "application/json");
                return;
            }
            enabled = body["enabled"].get<bool>();
        }
        auto parse_opt_strength = [&](const char* key, float& out_val) -> bool {
            if (!body.contains(key)) return true;
            if (!body[key].is_number()) return false;
            const double v = body[key].get<double>();
            if (!std::isfinite(v) || v < 0.0 || v > 10.0) return false;
            out_val = static_cast<float>(v);
            return true;
        };
        float think_s = -1.0f;
        float answer_s = -1.0f;
        float scale_s = -1.0f;
        if (!parse_opt_strength("think_strength", think_s) ||
            !parse_opt_strength("answer_strength", answer_s) ||
            !parse_opt_strength("strength_scale", scale_s)) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Strength fields must be numbers in [0.0, 10.0]"}}), "application/json");
            return;
        }
        const bool decensor_wait_forever = []() {
            const char* v = hf::env::get("NEFON_DECENSOR_WAIT_FOREVER");
            return v && (std::string(v) == "1" || std::string(v) == "true");
        }();
        auto lease = decensor_wait_forever
            ? turn_gate_.acquire(RequestPriority::High, nullptr, 5000)
            : turn_gate_.acquire_for(RequestPriority::High, nullptr, 5000);
        if (!lease) {
            res.status = 409;
            res.set_content(safe_json_dump(nlohmann::json{
                {"ok", false},
                {"pending", false},
                {"error", "Engine busy — retry decensor toggle"}
            }), "application/json");
            return;
        }
        (void)cudaSetDevice(cfg_.device_id);
        const bool ok = engine_.set_decensor_runtime(enabled, think_s, answer_s, scale_s);
        res.status = ok ? 200 : 400;
        res.set_content(safe_json_dump(nlohmann::json{{"ok", ok}, {"decensor", decensor_status_json()}}), "application/json");
    });

    svr.Get("/api/slot0", [&](const httplib::Request&, httplib::Response& res) {
        const auto slots = build_slots_json();
        res.set_content(safe_json_dump(nlohmann::json{{"ok", true}, {"slot0", slots["slot0"]}}), "application/json");
    });

    svr.Post("/api/slot0", [&](const httplib::Request& req, httplib::Response& res) {
        auto status_fn = [&]() { return build_slots_json()["slot0"]; };
        auto apply_fn = [&](float alpha) -> bool {
            (void)cudaSetDevice(cfg_.device_id);
            const bool ok = engine_.set_slot0_alpha(alpha);
            if (ok && alpha > 0.0f) {
                slot0_saved_alpha_.store(alpha, std::memory_order_relaxed);
            }
            if (ok) live_monitor_.notify_update();
            return ok;
        };
        const auto out = handle_slot0_post(
            req.body,
            engine_.has_slot0(),
            slot0_saved_alpha_.load(std::memory_order_relaxed),
            turn_gate_,
            5000,
            status_fn,
            apply_fn);
        res.status = out.http_status;
        res.set_content(safe_json_dump(out.body), "application/json");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(build_health_json()), "application/json");
    });

    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        const auto vram = cached_vram_snapshot();

        NemoChonkMetricsSnapshot snap;
        snap.requests_total = req_count_.load();
        snap.requests_completed_total = completed_.load();
        snap.errors_total = err_count_.load();
        snap.requests_cancelled_total = cancelled_.load();
        snap.requests_zero_output_total = zero_output_.load();
        snap.prompt_tokens_total = total_prompt_tokens_.load();
        snap.prefix_hit_tokens_total = total_prefix_hit_tokens_.load();
        snap.prefix_full_hits_total = prefix_telemetry_.prefix_full_hits.load();
        snap.prefix_cold_total = prefix_telemetry_.prefix_cold.load();
        snap.prefix_mismatch_early_total = prefix_telemetry_.prefix_mismatch_early.load();
        snap.prefix_mismatch_late_total = prefix_telemetry_.prefix_mismatch_late.load();
        snap.output_tokens_total = total_output_tokens_.load();
        snap.reasoning_tokens_total = total_reasoning_tokens_.load();
        snap.prefill_seconds_total = total_prefill_us_.load() / 1e6;
        snap.decode_seconds_total = total_decode_us_.load() / 1e6;
        snap.decode_tokens_total = total_decode_tokens_.load();
        snap.spec_steps_total = total_spec_steps_.load();
        snap.spec_accepted_tokens_total = total_spec_accepted_.load();
        snap.m1_steps_total = total_m1_steps_.load();
        snap.think_budget_forced_total = total_think_forced_.load();
        snap.clm_draft_hits_total = clm_draft_hits_.load();
        snap.clm_draft_accepts_total = clm_draft_accepts_.load();
        snap.clm_residual_fires_total = clm_residual_fires_.load();
        snap.mult_kv_shadow_candidates_total = mult_kv_shadow_.candidates();
        snap.mult_kv_shadow_tokens_total = mult_kv_shadow_.tokens();
        snap.busy = busy_.load();
        snap.seq_len = engine_.current_seq_len();
        snap.effective_max_context_tokens = effective_max_ctx();
        snap.device_memory_used_bytes = vram.used_bytes;
        snap.device_memory_total_bytes = vram.total_bytes;
        snap.kv_mode = engine_.kv_mode();
        snap.statetier_int8 = engine_.statetier_int8();
        snap.vram_tail_gbps = engine_.vram_tail_gbps();
        snap.wddm_eviction_detected = engine_.wddm_eviction_detected();
        snap.moe = engine_.cached_moe_stats();
        snap.prefix_cache = engine_.prefix_cache_stats();

        res.set_content(format_nemochonk_prometheus_metrics(snap), "text/plain; version=0.0.4");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        const int ctx_len = effective_max_ctx();
        const int64_t ts = static_cast<int64_t>(std::time(nullptr));
        nlohmann::json models = make_models_response(cfg_.model_id, ctx_len, 0, ts);
        if (engine_.has_runtime_lora() && models.contains("data") && models["data"].is_array()) {
            for (const std::string& name : engine_.runtime_lora_names()) {
                models["data"].push_back({
                    {"id", cfg_.model_id + ":" + name},
                    {"object", "model"},
                    {"created", ts},
                    {"owned_by", "hyperfold-3090"},
                    {"parent", cfg_.model_id},
                    {"lora_adapter", name},
                    {"lora_phase", lora_phase_gate_name(engine_.runtime_lora_phase_gate(name))},
                    {"context_length", ctx_len},
                    {"max_model_len", ctx_len}
                });
            }
        }
        res.set_content(safe_json_dump(models), "application/json");
    });

    svr.Get("/api/expert-hits", [&](const httplib::Request&, httplib::Response& res) {
        const auto& cfg = engine_.config();
        const int width = cfg.max_moe_num_experts();
        std::vector<uint32_t> hits;
        bool is_snapshot = false;
        if (engine_.expert_hits_enabled()) {
            auto lease = turn_gate_.acquire_for(RequestPriority::High, nullptr, 15);
            if (lease) {
                if (cudaSetDevice(cfg_.device_id) != cudaSuccess) {
                    res.status = 500;
                    res.set_content(R"({"error":"Device unavailable"})", "application/json");
                    return;
                }
                hits = engine_.expert_hits();
            } else {
                hits = engine_.expert_hits_snapshot();
                is_snapshot = true;
            }
        }
        // Wave-135-A: if hotperm is active, runtime hit counters are in permuted (new_e) space.
        // Map back to original expert IDs for stable /api/expert-hits reporting.
        if (engine_.moe_hotperm_active() && !hits.empty()) {
            const auto& inv = engine_.moe_hotperm_inv_perm();
            std::vector<uint32_t> remapped(hits.size(), 0u);
            const int n_layers = cfg.num_moe_layers;
            bool ok = (static_cast<int>(inv.size()) == n_layers);
            for (int l = 0; ok && l < n_layers; ++l) {
                const auto& inv_l = inv[static_cast<size_t>(l)];
                if (static_cast<int>(inv_l.size()) != width) { ok = false; break; }
                for (int old_e = 0; old_e < width; ++old_e) {
                    const int32_t new_e = inv_l[static_cast<size_t>(old_e)];
                    if (new_e < 0 || new_e >= width) { ok = false; break; }
                    const size_t dst = static_cast<size_t>(l) * static_cast<size_t>(width) + static_cast<size_t>(old_e);
                    const size_t src = static_cast<size_t>(l) * static_cast<size_t>(width) + static_cast<size_t>(new_e);
                    remapped[dst] = hits[src];
                }
            }
            if (ok) hits.swap(remapped);
        }
        nlohmann::json counts = nlohmann::json::array();
        for (size_t off = 0; off < hits.size(); off += width)
            counts.push_back(std::vector<uint32_t>(hits.begin() + off, hits.begin() + off + width));
        const auto summary = hf::nemochonk::w132a::summarize(hits);
        res.set_content(safe_json_dump(nlohmann::json{
            {"enabled", engine_.expert_hits_enabled()}, {"snapshot", is_snapshot},
            {"total_layers", cfg.num_moe_layers},
            {"experts_per_layer", width}, {"total_hits", summary.total_hits},
            {"zero_hit_experts", summary.zero_hit_experts}, {"le25_hit_experts", summary.le25_hit_experts},
            {"moe_hotperm_active", engine_.moe_hotperm_active()},
            {"moe_hotperm_mapped_to_original", engine_.moe_hotperm_active()},
            {"counts", std::move(counts)}}), "application/json");
    });

    svr.Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(build_stats_json()), "application/json");
    });

    svr.Get("/api/queue", [&](const httplib::Request&, httplib::Response& res) {
        const auto qcounts = turn_gate_.queue_counts();
        const bool is_busy = busy_.load(std::memory_order_relaxed);
        ServerQueueSnapshot snap;
        snap.busy = is_busy;
        snap.queue_depth = qcounts.total();
        snap.queue_high = qcounts.high;
        snap.queue_normal = qcounts.normal;
        snap.queue_background = qcounts.background;
        snap.active_req_id = is_busy ? active_turn_seq_.load(std::memory_order_relaxed) : 0;
        snap.active_phase = server_phase_name(telemetry_.active_phase());
        const auto qpol = turn_gate_.srpt_policy();
        snap.waiting_real_requests = waiting_real_requests_.load(std::memory_order_relaxed);
        snap.prefill_srpt = qpol.prefill_srpt;
        snap.srpt_aging_ms = qpol.srpt_aging_ms;
        res.set_content(safe_json_dump(build_queue_snapshot_json(snap)), "application/json");
    });

    svr.Get("/api/logs", [&](const httplib::Request& req, httplib::Response& res) {
        size_t limit = 0;
        if (req.has_param("limit")) {
            limit = parse_logs_limit_param(req.get_param_value("limit"), log_ring_.capacity());
        }
        const auto events = log_ring_.snapshot(limit);
        nlohmann::json j = {
            {"events", events},
            {"count", events.size()},
            {"capacity", log_ring_.capacity()},
            {"total_pushed", log_ring_.total_pushed()}
        };
        res.set_content(safe_json_dump(j), "application/json");
    });

    svr.Post("/v1/tokenize", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }), "application/json");
            return;
        }
        TokenizeRequest parsed;
        std::string parse_err;
        if (!parse_tokenize_request(body, parsed, parse_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{
                {"error", {{"type", "invalid_request_error"}, {"message", parse_err}}}
            }), "application/json");
            return;
        }
        try {
            std::vector<int64_t> ids;
            if (parsed.is_messages) {
                ChatEncodeOptions copts;
                apply_live_default_effort(copts, rt_cfg_.load()->default_effort);
                OpticPakExtractedImages tok_vis;
                std::string tok_verr;
                if (!extract_openai_vision_images(
                        parsed.messages, req.body, 0, engine_.has_vision(), tok_vis, tok_verr)) {
                    throw std::runtime_error(tok_verr);
                }
                if (tok_vis.has_images) {
                    const uint32_t max_side = engine_.vision_status().max_image_size;
                    ids = render_vision_placeholder_ids_fast(
                        chat_, tok_, tok_vis.sanitized_json, parsed.tools, copts,
                        tok_vis.sentinel_prefix, tok_vis.raw_images, max_side);
                } else {
                    ids = chat_.render_tokens(parsed.messages, parsed.tools, copts);
                }
            } else {
                ids = tok_.tokenize_segment(parsed.text, parsed.add_special_tokens);
            }
            res.status = 200;
            res.set_content(safe_json_dump(build_tokenize_response(ids, cfg_.model_id)), "application/json");
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }), "application/json");
        }
    });

    svr.Get("/v1/status", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(build_stats_json()), "application/json");
    });

    svr.Get("/v1/clm/stats", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(safe_json_dump(build_clm_stats_json()), "application/json");
    });

    svr.Post("/v1/clm/record_fix", [&](const httplib::Request& req, httplib::Response& res) {
        if (!clm_) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "CLM sidecar is not enabled"}}),
                            "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}),
                            "application/json");
            return;
        }
        if (!body.is_object()) {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Expected JSON object"}}),
                            "application/json");
            return;
        }

        std::vector<int32_t> suffix32;
        if (body.contains("suffix_ids") && body["suffix_ids"].is_array()) {
            const auto& arr = body["suffix_ids"];
            suffix32.reserve(arr.size());
            for (const auto& item : arr) {
                if (!item.is_number_integer()) {
                    res.status = 400;
                    res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "suffix_ids must contain integers"}}),
                                    "application/json");
                    return;
                }
                suffix32.push_back(static_cast<int32_t>(item.get<int64_t>()));
            }
        } else if (body.contains("suffix_text") && body["suffix_text"].is_string()) {
            const auto enc = tok_.encode(body["suffix_text"].get<std::string>(),
                                         /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
            const size_t start = (enc.size() > kClmMaxSuffixLen) ? (enc.size() - kClmMaxSuffixLen) : 0;
            suffix32.reserve(enc.size() - start);
            for (size_t i = start; i < enc.size(); ++i) {
                suffix32.push_back(static_cast<int32_t>(enc[i]));
            }
        } else {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Provide suffix_ids or suffix_text"}}),
                            "application/json");
            return;
        }

        int32_t target_token = -1;
        if (body.contains("target_token") && body["target_token"].is_number_integer()) {
            target_token = static_cast<int32_t>(body["target_token"].get<int64_t>());
        } else if (body.contains("target_text") && body["target_text"].is_string()) {
            const auto enc = tok_.encode(body["target_text"].get<std::string>(),
                                         /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
            if (enc.size() != 1) {
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "target_text must tokenize to exactly 1 token"}}),
                                "application/json");
                return;
            }
            target_token = static_cast<int32_t>(enc[0]);
        } else {
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Provide target_token or target_text"}}),
                            "application/json");
            return;
        }

        const bool verified = body.value("verified", true);
        const bool answer_only = body.value("answer_only", true);
        const bool verified_recipe = body.value("verified_recipe", false);
        const uint8_t scope_id = static_cast<uint8_t>(std::clamp(json_int_or(body, "scope_id", 0), 0, 255));

        const bool ok = clm_->record_counterfactual_fix(
            suffix32.data(), suffix32.size(), scope_id,
            target_token, verified, answer_only, verified_recipe, clm_denylist_);
        res.set_content(safe_json_dump(nlohmann::json{{"ok", ok}}), "application/json");
    });

    // =========================================================================
    // POST /api/warm (Prefill-Only Prefix Warming, Background Priority)
    // =========================================================================
    svr.Post("/api/warm", [&](const httplib::Request& req, httplib::Response& res) {
        const uint64_t rid = ++req_count_;
        if (w148b_hawkes_gov_enabled()) {
            (void)w148b::live_gov_observer().observe_arrival(
                w148b::monotonic_time_sec(), 0u);
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}), "application/json");
            return;
        }
        if (!body.is_object()) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Request body must be a JSON object"}}), "application/json");
            return;
        }

        const RequestPriority prio = parse_request_priority_headers(
            req.get_header_value("X-MegaSlot-Priority"),
            req.get_header_value("X-Nefon-Priority"),
            body, RequestPriority::Background);

        std::vector<int64_t> prompt_ids;
        std::vector<int> cache_breaks;
        std::shared_ptr<omni::EmbedOverrideTable> warm_mm_table;
        std::optional<EffortSwitchMode> effort_mode_override;
        std::string eff_mode_err;
        if (!resolve_per_request_effort_mode(
                req.get_header_value("X-MegaSlot-Effort-Switch"), body, effort_mode_override, eff_mode_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", eff_mode_err}}), "application/json");
            return;
        }
        EffortResolution eff_res;
        bool has_effort_res = false;
        const auto rc_snap = rt_cfg_.load();
        const int warm_max_tokens = std::clamp(
            json_int_or(body, "max_completion_tokens",
                        json_int_or(body, "max_tokens", cfg_.default_max_tokens)),
            1, cfg_.cap_max_tokens);
        // Preemptible /api/warm cancel closure shared by image encode & prefill.
        auto warm_cancel = [this, &req]() -> bool {
            const bool conn_closed = req.is_connection_closed && req.is_connection_closed();
            return should_preempt_warm(
                stop_requested_.load(std::memory_order_relaxed),
                waiting_real_requests_.load(std::memory_order_acquire),
                conn_closed);
        };
        try {
            const WarmRequestFormat wfmt = detect_warm_request_format(body);
            if (wfmt == WarmRequestFormat::RawPrompt) {
                const std::string p = body["prompt"].get<std::string>();
                prompt_ids = tok_.encode(p, /*add_bos=*/true, /*add_eos=*/false, /*allow_special=*/true);
            } else if (wfmt == WarmRequestFormat::Anthropic) {
                std::string omni_msg;
                if (omni_anthropic_media_reject(body, &omni_msg, engine_.has_vision())) throw std::runtime_error(omni_msg);
                nlohmann::json o_msgs, o_tools;
                std::vector<int> msg_breaks;
                convert_anthropic_to_openai(body, o_msgs, o_tools, &msg_breaks);
                preserve_anthropic_tool_input_order(req.body, o_msgs);
                OpticPakExtractedImages warm_vis;
                std::string warm_verr;
                if (!extract_openai_vision_images(o_msgs, req.body, rid, engine_.has_vision(), warm_vis, warm_verr)) {
                    throw std::runtime_error(warm_verr);
                }
                const nlohmann::json& render_o_msgs = warm_vis.has_images ? warm_vis.sanitized_json : o_msgs;
                ToolChoiceSpec tc = parse_tool_choice(body, o_tools, true);
                (void)tc;
                const nlohmann::json& prompt_tools = prompt_tools_for_cache(o_tools);
                ChatEncodeOptions copts = to_nemochonk_chat_opts(parse_anthropic_think_opts(body));
                apply_live_default_effort(copts, rc_snap->default_effort);
                const bool anth_persistent = is_persistent_reasoning_request(body, copts.reasoning_effort);
                const bool anth_thinking_disabled =
                    body.contains("thinking") && body["thinking"].is_object() &&
                    body["thinking"].contains("type") && body["thinking"]["type"].is_string() &&
                    body["thinking"]["type"].get<std::string>() == "disabled";
                if (anth_persistent && !anth_thinking_disabled) {
                    copts.enable_thinking = true;
                    copts.preserve_thinking = true;
                }
                const std::string eff_norm = Mistral5ChatEncoder::normalize_reasoning_effort(
                    copts.enable_thinking, copts.reasoning_effort, rc_snap->default_effort);
                std::vector<int> msg_ends;
                int tools_end = 0;
                if (warm_vis.has_images) {
                    std::vector<opticpak::OpticPakEncodedImage> enc_imgs;
                    size_t gpu_enc = 0, cache_hits = 0;
                    double enc_ms = 0.0;
                    std::string eerr;
                    bool enc_cancelled = false;
                    if (!encode_vision_images_lru_first(
                            engine_, turn_gate_, warm_vis.raw_images, prio, warm_cancel,
                            enc_imgs, gpu_enc, cache_hits, enc_ms, eerr, enc_cancelled,
                            pro7_async_vision_.get(),
                            pro7_async_vision::OverlapContext::PlaywrightPrefetch)) {
                        if (enc_cancelled) {
                            cancelled_.fetch_add(1);
                            res.status = 409;
                            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"aborted", true}, {"reason", "preempted"}}), "application/json");
                            return;
                        }
                        throw std::runtime_error("OpticPak vision encode failed: " + eerr);
                    }
                    eff_res = resolve_effort_for_request(
                        render_o_msgs, prompt_tools, copts, warm_max_tokens, eff_norm, rc_snap.get(),
                        effort_mode_override, &warm_vis.sentinel_prefix, &enc_imgs, anth_persistent);
                    has_effort_res = true;
                    render_vision_prompt_and_overrides(
                        chat_, tok_, render_o_msgs, prompt_tools, copts,
                        warm_vis.sentinel_prefix, enc_imgs,
                        prompt_ids, warm_mm_table, &msg_ends, &tools_end);
                } else {
                    eff_res = resolve_effort_for_request(
                        o_msgs, prompt_tools, copts, warm_max_tokens, eff_norm, rc_snap.get(),
                        effort_mode_override, nullptr, nullptr, anth_persistent);
                    has_effort_res = true;
                    prompt_ids = chat_.render_tokens_with_boundaries(o_msgs, prompt_tools, copts, &msg_ends, &tools_end);
                }
                const auto cc = extract_anthropic_cache_control(body, msg_breaks);
                cache_breaks = resolve_cache_control_offsets(cc, msg_ends, tools_end, static_cast<int>(prompt_ids.size()));
            } else {
                const nlohmann::json messages = body.value("messages", nlohmann::json::array());
                const nlohmann::json tools = body.value("tools", nlohmann::json::array());
                OpticPakExtractedImages warm_vis;
                std::string warm_verr;
                if (!extract_openai_vision_images(messages, req.body, rid, engine_.has_vision(), warm_vis, warm_verr)) {
                    throw std::runtime_error(warm_verr);
                }
                const nlohmann::json& render_messages = warm_vis.has_images ? warm_vis.sanitized_json : messages;
                ToolChoiceSpec tc = parse_tool_choice(body, tools, false);
                (void)tc;
                const nlohmann::json& prompt_tools = prompt_tools_for_cache(tools);
                ChatEncodeOptions copts;
                copts.add_generation_prompt = true;
                if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
                    copts.enable_thinking = body["enable_thinking"].get<bool>();
                } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
                           body["chat_template_kwargs"].contains("enable_thinking") &&
                           body["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
                    copts.enable_thinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
                }
                if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
                    copts.reasoning_effort = body["reasoning_effort"].get<std::string>();
                } else if (body.contains("output_config") && body["output_config"].is_object() &&
                           body["output_config"].contains("effort") && body["output_config"]["effort"].is_string()) {
                    copts.reasoning_effort = body["output_config"]["effort"].get<std::string>();
                } else if (body.contains("reasoning") && body["reasoning"].is_object() &&
                           body["reasoning"].contains("effort") && body["reasoning"]["effort"].is_string()) {
                    copts.reasoning_effort = body["reasoning"]["effort"].get<std::string>();
                }
                apply_live_default_effort(copts, rc_snap->default_effort);
                const bool req_persistent = is_persistent_reasoning_request(body, copts.reasoning_effort);
                if (body.contains("preserve_thinking") && body["preserve_thinking"].is_boolean()) {
                    copts.preserve_thinking = body["preserve_thinking"].get<bool>();
                } else if (req_persistent) {
                    copts.preserve_thinking = true;
                }
                const std::string eff_norm = Mistral5ChatEncoder::normalize_reasoning_effort(
                    copts.enable_thinking, copts.reasoning_effort, rc_snap->default_effort);
                std::vector<int> msg_ends;
                int tools_end = 0;
                if (warm_vis.has_images) {
                    std::vector<opticpak::OpticPakEncodedImage> enc_imgs;
                    size_t gpu_enc = 0, cache_hits = 0;
                    double enc_ms = 0.0;
                    std::string eerr;
                    bool enc_cancelled = false;
                    if (!encode_vision_images_lru_first(
                            engine_, turn_gate_, warm_vis.raw_images, prio, warm_cancel,
                            enc_imgs, gpu_enc, cache_hits, enc_ms, eerr, enc_cancelled,
                            pro7_async_vision_.get(),
                            pro7_async_vision::OverlapContext::PlaywrightPrefetch)) {
                        if (enc_cancelled) {
                            cancelled_.fetch_add(1);
                            res.status = 409;
                            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"aborted", true}, {"reason", "preempted"}}), "application/json");
                            return;
                        }
                        throw std::runtime_error("OpticPak vision encode failed: " + eerr);
                    }
                    eff_res = resolve_effort_for_request(
                        render_messages, prompt_tools, copts, warm_max_tokens, eff_norm, rc_snap.get(),
                        effort_mode_override, &warm_vis.sentinel_prefix, &enc_imgs, req_persistent);
                    has_effort_res = true;
                    render_vision_prompt_and_overrides(
                        chat_, tok_, render_messages, prompt_tools, copts,
                        warm_vis.sentinel_prefix, enc_imgs,
                        prompt_ids, warm_mm_table, &msg_ends, &tools_end);
                } else {
                    eff_res = resolve_effort_for_request(
                        messages, prompt_tools, copts, warm_max_tokens, eff_norm, rc_snap.get(),
                        effort_mode_override, nullptr, nullptr, req_persistent);
                    has_effort_res = true;
                    prompt_ids = chat_.render_tokens_with_boundaries(messages, prompt_tools, copts, &msg_ends, &tools_end);
                }
                const auto cc = extract_anthropic_cache_control(body);
                cache_breaks = resolve_cache_control_offsets(cc, msg_ends, tools_end, static_cast<int>(prompt_ids.size()));
            }
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", e.what()}}), "application/json");
            return;
        }
        if (has_effort_res) {
            res.set_header("X-MegaSlot-Effort", eff_res.header_value);
        }

        if (static_cast<int>(prompt_ids.size()) >= effective_max_ctx() - 2) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", "Prompt exceeds max_context"}}), "application/json");
            return;
        }

        std::string req_lora_adapter;
        std::string req_lora_err;
        int req_lora_phase = -1;
        if (!resolve_requested_lora_adapter(
                body, cfg_.model_id, engine_.runtime_lora_names(), req_lora_adapter, req_lora_err, pinned_lora()) ||
            !resolve_requested_lora_phase(body, req_lora_phase, req_lora_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", req_lora_err}}), "application/json");
            return;
        }

        NemoChonkWarmResult wres;
        try {
            wres = run_prefill_only(
                rid, prompt_ids, prio, cache_breaks, warm_cancel, req_lora_adapter, req_lora_phase, warm_mm_table);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 500;
            res.set_content(safe_json_dump(nlohmann::json{{"ok", false}, {"error", e.what()}}), "application/json");
            return;
        }

        set_prefix_hit_headers(res, wres.prompt_tokens, wres.prefix_hit_tokens);
        set_cache_breakpoint_header(res, cache_breaks);
        if (wres.aborted) {
            res.status = 409;
            nlohmann::json out = {
                {"ok", false},
                {"aborted", true},
                {"reason", "preempted"},
                {"prompt_tokens", wres.prompt_tokens},
                {"prefix_hit_tokens", wres.prefix_hit_tokens},
                {"committed_tokens", wres.committed_tokens},
                {"chunk_preempted", wres.chunk_preempted},
                {"cached", wres.cached},
                {"prefill_ms", wres.prefill_ms},
                {"priority", request_priority_name(prio)}
            };
            res.set_content(safe_json_dump(out), "application/json");
            return;
        }
        nlohmann::json out = {
            {"ok", wres.ok},
            {"prompt_tokens", wres.prompt_tokens},
            {"prefix_hit_tokens", wres.prefix_hit_tokens},
            {"prefill_ms", wres.prefill_ms},
            {"cached", wres.cached},
            {"priority", request_priority_name(prio)}
        };
        res.set_content(safe_json_dump(out), "application/json");
    });

    // =========================================================================
    // POST /v1/chat/completions (OpenAI-Compatible Streaming & Non-Streaming)
    // =========================================================================
    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        auto generation_guard = std::make_shared<GenerationRequestGuard>(
            in_flight_generation_requests_, hetero_solo_bypass_coalescer_);
        const uint64_t rid = ++req_count_;
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", std::string("Invalid JSON: ") + e.what()}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }

        std::string n_err;
        if (!validate_openai_n_param(body, n_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", n_err}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }

        std::string req_lora_adapter;
        std::string req_lora_err;
        int req_lora_phase = -1;
        const char* req_lora_origin = "none";
        if (!resolve_requested_lora_adapter(
                body, cfg_.model_id, engine_.runtime_lora_names(), req_lora_adapter, req_lora_err, pinned_lora(), &req_lora_origin) ||
            !resolve_requested_lora_phase(body, req_lora_phase, req_lora_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", req_lora_err}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }

        const bool stream = body.value("stream", false);
        const bool include_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                                   body["stream_options"].value("include_usage", false);
        const nlohmann::json messages = body.value("messages", nlohmann::json::array());
        if (w148b_hawkes_gov_enabled()) {
            (void)w148b::live_gov_observer().observe_arrival(
                w148b::monotonic_time_sec(),
                w148b_classify_msg_channel(messages));
        }
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());

        const std::string mc_hdr_raw = req.get_header_value("X-MegaSlot-MemCards");
        const bool mc_hdr_off = auto_route::is_memcards_disabled_header(mc_hdr_raw);
        const bool mc_effort_none_skip = should_skip_memcards_for_effort(
            memcard_skip_effort_none_,
            peek_request_effort_is_none(body, rt_cfg_.load()->default_effort, /*is_anthropic=*/false),
            mc_hdr_raw);
        const bool want_first_user =
            (lora_auto_route_enabled_ && pinned_lora().empty() && std::strcmp(req_lora_origin, "none") == 0) ||
            (!memcard_index_.empty() && memcard_top_k_ > 0 && !mc_hdr_off && !mc_effort_none_skip);
        const std::string first_user_text = want_first_user
            ? auto_route::extract_first_substantive_user_text(extract_role_text_pairs(messages))
            : std::string{};
        if (lora_auto_route_enabled_ && pinned_lora().empty() && std::strcmp(req_lora_origin, "none") == 0) {
            const std::string auto_slot =
                auto_route::classify_auto_lora_slot(first_user_text, engine_.runtime_lora_names());
            if (!auto_slot.empty()) {
                req_lora_adapter = auto_slot;
                req_lora_origin = "auto";
            }
        }
        res.set_header("X-MegaSlot-LoRA", auto_route::format_lora_response_header(req_lora_adapter, req_lora_origin));

        nlohmann::json mc_messages;
        bool mc_injected = false;
        std::string memcards_hdr = "0";
        if (!memcard_index_.empty() && memcard_top_k_ > 0 && !mc_hdr_off) {
            if (messages_contain_memcards_tag(messages)) {
                memcards_hdr = "client-provided";
            } else if (mc_effort_none_skip) {
                memcards_hdr = "0 (effort=none)";
            } else if (!first_user_text.empty()) {
                const auto mc_res = memcard_index_.query_top_k(first_user_text, memcard_top_k_, memcard_max_chars_);
                if (!mc_res.block.empty()) {
                    mc_messages = messages;
                    if (prepend_memcards_to_first_substantive_user(mc_messages, mc_res.block)) {
                        mc_injected = true;
                        memcards_hdr = mc_res.header_value;
                    }
                }
            }
        }
        res.set_header("X-MegaSlot-MemCards", memcards_hdr);
        const nlohmann::json& eff_messages = mc_injected ? mc_messages : messages;

        OpticPakExtractedImages vision_ext;
        std::string vision_ext_err;
        if (!extract_openai_vision_images(
                eff_messages, req.body, rid, engine_.has_vision(), vision_ext, vision_ext_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", vision_ext_err}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }
        const nlohmann::json& render_messages = vision_ext.has_images ? vision_ext.sanitized_json : eff_messages;

        ToolChoiceSpec tc_spec;
        ResponseFormatSpec rf_spec;
        try {
            tc_spec = parse_tool_choice(body, tools, false);
            rf_spec = ResponseFormatSpec::parse(body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }
        // PR 1: Keep prompt_tools intact for KV-cache prefix parity & effort-key hashing even
        // when tool_choice == "none"; eff_tools stays empty so run_generation hard-bans [TOOL_CALLS]
        // and disables tool parsers/GaaD/persistent tool cues identically to no-tool turns.
        const nlohmann::json& prompt_tools = prompt_tools_for_cache(tools);
        const nlohmann::json eff_tools = active_tools_for_generation(tools, tc_spec);
        const bool allow_parallel = parse_allow_parallel_tool_calls(body, false);

        ChatEncodeOptions copts;
        copts.add_generation_prompt = true;
        if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
            copts.enable_thinking = body["enable_thinking"].get<bool>();
        } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
                   body["chat_template_kwargs"].contains("enable_thinking") &&
                   body["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
            copts.enable_thinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
        }
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            copts.reasoning_effort = body["reasoning_effort"].get<std::string>();
        } else if (body.contains("output_config") && body["output_config"].is_object() &&
                   body["output_config"].contains("effort") && body["output_config"]["effort"].is_string()) {
            copts.reasoning_effort = body["output_config"]["effort"].get<std::string>();
        } else if (body.contains("reasoning") && body["reasoning"].is_object() &&
                   body["reasoning"].contains("effort") && body["reasoning"]["effort"].is_string()) {
            copts.reasoning_effort = body["reasoning"]["effort"].get<std::string>();
        }
        const auto rc_snap = rt_cfg_.load();
        apply_live_default_effort(copts, rc_snap->default_effort);
        const bool req_persistent = is_persistent_reasoning_request(body, copts.reasoning_effort);
        if (body.contains("preserve_thinking") && body["preserve_thinking"].is_boolean()) {
            copts.preserve_thinking = body["preserve_thinking"].get<bool>();
        } else if (req_persistent) {
            copts.preserve_thinking = true;
        }

        const AnthropicCacheControlInfo cc_info = extract_anthropic_cache_control(body);
        const int req_max = json_int_or(body, "max_completion_tokens",
                                        json_int_or(body, "max_tokens", cfg_.default_max_tokens));
        const int eff_max_tokens = std::clamp(req_max, 1, cfg_.cap_max_tokens);
        std::string eff_norm;
        EffortResolution eff_res;
        std::vector<int64_t> prompt_ids;
        std::vector<int> cache_break_offsets;
        std::string forced_prefix;
        std::vector<int64_t> forced_ids;
        std::optional<EffortSwitchMode> effort_mode_override;
        std::string eff_mode_err;
        if (!resolve_per_request_effort_mode(
                req.get_header_value("X-MegaSlot-Effort-Switch"), body, effort_mode_override, eff_mode_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", eff_mode_err}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }
        std::shared_ptr<omni::EmbedOverrideTable> vision_mm_table;
        std::shared_ptr<RestoreTurn> rrc_msgs_ptr;
        if (reasoning_restore_cache_enabled_) {
            rrc_msgs_ptr = std::make_shared<RestoreTurn>();
            rrc_msgs_ptr->restore(reasoning_restore_cache_, turn_anchor_ring_, eff_messages, copts, vision_ext);
        }
        if (vision_ext.has_images) {
            const RequestPriority enc_prio = parse_request_priority_headers(
                req.get_header_value("X-MegaSlot-Priority"),
                req.get_header_value("X-Nefon-Priority"),
                body, RequestPriority::Normal);
            auto enc_cancel = [&req]() -> bool {
                return req.is_connection_closed && req.is_connection_closed();
            };
            std::vector<opticpak::OpticPakEncodedImage> enc_imgs;
            size_t gpu_enc = 0, cache_hits = 0;
            double total_enc_ms = 0.0;
            std::string eerr;
            bool enc_cancelled = false;
            const auto pro7_ctx_chat = [&]() {
                std::shared_ptr<HeteroBatchRunner> r;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    r = hetero_runner_;
                }
                if (r && r->active_slot_count() > 0) {
                    return pro7_async_vision::OverlapContext::BatchB4Concurrent;
                }
                if (busy_.load(std::memory_order_relaxed)) {
                    return pro7_async_vision::OverlapContext::ActiveXtxTextDecode;
                }
                return pro7_async_vision::OverlapContext::SyncSingleFrameBlocking;
            }();
            if (!encode_vision_images_lru_first(
                    engine_, turn_gate_, vision_ext.raw_images, enc_prio, enc_cancel,
                    enc_imgs, gpu_enc, cache_hits, total_enc_ms, eerr, enc_cancelled,
                    pro7_async_vision_.get(), pro7_ctx_chat)) {
                if (enc_cancelled) {
                    cancelled_.fetch_add(1);
                    res.status = 503;
                    res.set_content("{\"error\":{\"message\":\"Request cancelled or server shutting down\",\"type\":\"cancelled\"}}",
                                    "application/json");
                    return;
                }
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", "OpticPak vision encode failed: " + eerr}, {"type", "invalid_request_error"}}}}),
                                "application/json");
                return;
            }
            size_t total_img_toks = 0;
            bool any_borrowed = false, any_reentry = false, any_cached_bounce = false;
            for (const auto& ei : enc_imgs) {
                total_img_toks += ei.plan.num_img_tokens();
                any_borrowed = any_borrowed || ei.stats.used_borrowed_vram;
                any_reentry = any_reentry || ei.stats.reentry_applied;
                any_cached_bounce = any_cached_bounce || ei.stats.used_cached_pinned_bounce;
            }
            std::fprintf(stderr,
                "[opticpak] /v1/chat/completions encoded %zu image(s) (gpu=%zu, lru_hit=%zu): %zu [IMG] tokens in %.1f ms "
                "(borrowed=%d, reentry=%d, cached_bounce=%d, 0 B perm VRAM)\n",
                enc_imgs.size(), gpu_enc, cache_hits, total_img_toks, total_enc_ms,
                any_borrowed ? 1 : 0, any_reentry ? 1 : 0, any_cached_bounce ? 1 : 0);
            std::fflush(stderr);
            try {
                eff_norm = Mistral5ChatEncoder::normalize_reasoning_effort(
                    copts.enable_thinking, copts.reasoning_effort, rc_snap->default_effort);
                eff_res = resolve_effort_for_request(
                    render_messages, prompt_tools, copts, eff_max_tokens, eff_norm, rc_snap.get(),
                    effort_mode_override, &vision_ext.sentinel_prefix, &enc_imgs, req_persistent);
                if (rrc_msgs_ptr && !cc_info.has_any && !tc_spec.forces_tool())
                    rrc_msgs_ptr->render.prepare(turn_anchor_ring_, tok_, rrc_msgs_ptr->messages,
                        prompt_tools, copts, req.get_header_value("X-MegaSlot-Session"), true);
                if (cc_info.has_any) {
                    std::vector<int> msg_ends;
                    int tools_end = 0;
                    render_vision_prompt_and_overrides(
                        chat_, tok_, render_messages, prompt_tools, copts,
                        vision_ext.sentinel_prefix, enc_imgs,
                        prompt_ids, vision_mm_table, &msg_ends, &tools_end);
                    cache_break_offsets = resolve_cache_control_offsets(
                        cc_info, msg_ends, tools_end, static_cast<int>(prompt_ids.size()));
                } else {
                    render_vision_prompt_and_overrides(
                        chat_, tok_, render_messages, prompt_tools, copts,
                        vision_ext.sentinel_prefix, enc_imgs,
                        prompt_ids, vision_mm_table, nullptr, nullptr, rrc_msgs_ptr ? &rrc_msgs_ptr->render : nullptr);
                }
                if (tc_spec.forces_tool()) {
                    forced_prefix = build_mistral5_forced_prefix(tc_spec, tok_, forced_ids);
                    if (eff_res.effective_effort == "none") {
                        prompt_ids.insert(prompt_ids.end(), forced_ids.begin(), forced_ids.end());
                        forced_ids.clear();
                    }
                }
            } catch (const std::exception& e) {
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}), "application/json");
                return;
            }
        } else {
            try {
                eff_norm = Mistral5ChatEncoder::normalize_reasoning_effort(
                    copts.enable_thinking, copts.reasoning_effort, rc_snap->default_effort);
                const auto* chat_msgs_in = rrc_msgs_ptr ? &rrc_msgs_ptr->messages : &eff_messages;
                eff_res = resolve_effort_for_request(
                    *chat_msgs_in, prompt_tools, copts, eff_max_tokens, eff_norm, rc_snap.get(),
                    effort_mode_override, nullptr, nullptr, req_persistent);
                if (rrc_msgs_ptr && !cc_info.has_any && !tc_spec.forces_tool())
                    rrc_msgs_ptr->render.prepare(turn_anchor_ring_, tok_, rrc_msgs_ptr->messages,
                        prompt_tools, copts, req.get_header_value("X-MegaSlot-Session"), false);
                if (cc_info.has_any) {
                    std::vector<int> msg_ends;
                    int tools_end = 0;
                    prompt_ids = chat_.render_tokens_with_boundaries(*chat_msgs_in, prompt_tools, copts, &msg_ends, &tools_end);
                    cache_break_offsets = resolve_cache_control_offsets(
                        cc_info, msg_ends, tools_end, static_cast<int>(prompt_ids.size()));
                } else {
                    prompt_ids = rrc_msgs_ptr
                        ? rrc_msgs_ptr->render.render(chat_, *chat_msgs_in, prompt_tools, copts)
                        : chat_.render_tokens(*chat_msgs_in, prompt_tools, copts);
                }
                if (tc_spec.forces_tool()) {
                    forced_prefix = build_mistral5_forced_prefix(tc_spec, tok_, forced_ids);
                    if (eff_res.effective_effort == "none") {
                        prompt_ids.insert(prompt_ids.end(), forced_ids.begin(), forced_ids.end());
                        forced_ids.clear();
                    }
                }
            } catch (const std::exception& e) {
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}), "application/json");
                return;
            }
        }
        // Wave-56 Phase-A: media summary of the render that just succeeded (pure text -> 0 parts, identity {0,0}).
        const omni::OmniRenderMediaSummary omni_mm = omni::omni_last_render_media();
        res.set_header("X-MegaSlot-Effort", eff_res.header_value);
        if (perf_audit_header_enabled_) {
            res.set_header("X-MegaSlot-Perf-Audit", build_perf_audit_report().header_value);
        }

        // W9-2 (PF-9 D1): Opt-in 2-pass coarse-to-fine prompt compression BEFORE run_generation.
        // Zero overhead & zero behavior change when NEFON_2PASS_PREFILL=0 (default).
        // Wave-56/80: never re-render a media request through compression (it changes IDs and drops parts).
        if (resolve_2pass_prefill_from_env() && !omni_mm.has_media() && !vision_ext.has_images) {
            const size_t budget_tok = resolve_2pass_budget_tokens_from_env();
            if (prompt_ids.size() > budget_tok) {
                nlohmann::json compressed_msgs;
                if (try_compress_messages_2pass(eff_messages, budget_tok, compressed_msgs)) {
                    try {
                        std::vector<int64_t> comp_ids = chat_.render_tokens(compressed_msgs, prompt_tools, copts);
                        if (tc_spec.forces_tool() && eff_res.effective_effort == "none") {
                            std::vector<int64_t> comp_forced;
                            (void)build_mistral5_forced_prefix(tc_spec, tok_, comp_forced);
                            comp_ids.insert(comp_ids.end(), comp_forced.begin(), comp_forced.end());
                        }
                        if (comp_ids.size() < prompt_ids.size()) {
                            prompt_ids = std::move(comp_ids);
                            if (rrc_msgs_ptr) rrc_msgs_ptr->render.eligible = false;
                            cache_break_offsets.clear();
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[2pass-prefill] D1 re-render skipped: %s\n", e.what());
                        std::fflush(stderr);
                    }
                }
            }
        }

        if (rrc_msgs_ptr && rrc_msgs_ptr->render.eligible) {
            const auto& hit = rrc_msgs_ptr->render.hit;
            if (!hit.rewound) res.set_header("X-MegaSlot-Prefix-Rescue",
                hit.exact_continue ? "msg-continue" : "miss:" + hit.miss_reason.format_compact());
        }
        if (static_cast<int>(prompt_ids.size()) >= effective_max_ctx() - 2) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", "Prompt exceeds max_context"}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }

        NemoChonkGenParams params;
        if (vision_mm_table && !vision_mm_table->empty()) {
            params.has_media = true;
            params.media_identity = omni::omni_request_media_identity(*vision_mm_table);
            params.mm_overrides = vision_mm_table;
        } else {
            params.has_media = omni_mm.has_media();                 // Wave-56 Phase-A
            params.media_identity = omni_mm.identity;
        }
        params.max_tokens = eff_max_tokens;
        params.temperature = json_float_or(body, "temperature", 0.0f);
        params.top_p = json_float_or(body, "top_p", 0.95f);
        params.min_p = json_float_or(body, "min_p", 0.0f);
        params.top_k = json_int_or(body, "top_k", 0);
        params.repetition_penalty = json_float_or(body, "repetition_penalty", 1.0f);
        params.presence_penalty = json_float_or(body, "presence_penalty", 0.0f);
        params.frequency_penalty = json_float_or(body, "frequency_penalty", 0.0f);
        params.stop_sequences = parse_stops(body, "stop");
        params.allow_parallel_tools = allow_parallel;
        {
            const OpenAILogprobsOptions lp_opts = parse_openai_logprobs_options(body);
            params.return_logprobs = lp_opts.enabled;
            params.top_logprobs = lp_opts.top_logprobs;
        }
        {
            const OpenAIDeepConfOptions dc_opts = parse_openai_deepconf_options(body);
            params.deepconf = dc_opts.deepconf;
            params.deepconf_tau = dc_opts.tau;
            params.deepconf_window = dc_opts.window;
            params.deepconf_min_tokens = dc_opts.min_tokens;
            params.deepconf_prune = dc_opts.prune;
        }
        const auto req_plan = resolve_request_effort_plan(eff_norm, eff_res.effective_effort);
        params.reasoning_effort = req_plan.requested_effort;
        params.effective_reasoning_effort = req_plan.effective_effort;
        params.session_id = req.get_header_value("X-MegaSlot-Session");
        const auto req_rc = rt_cfg_.load();
        params.start_in_think = req_plan.start_in_think;
        params.think_budget = (req_rc->think_budget > 0) ? req_rc->think_budget : -1;
        params.forced_after_think = req_plan.start_in_think ? forced_ids : std::vector<int64_t>{};
        params.priority = parse_request_priority_headers(
            req.get_header_value("X-MegaSlot-Priority"),
            req.get_header_value("X-Nefon-Priority"),
            body, RequestPriority::Normal);
        params.cache_breakpoints = cache_break_offsets;
        params.response_format = std::move(rf_spec);
        params.nowait_bias = std::max(0.0f, json_float_or(body, "nowait_bias", req_rc->nowait_bias));
        params.think_close_ramp = std::max(0.0f, json_float_or(body, "think_close_ramp", cfg_.think_close_ramp));
        params.mtp_think_exit_prob = std::clamp(json_float_or(body, "mtp_think_exit_prob", cfg_.mtp_think_exit_prob), 0.0f, 1.0f);
        params.entropy_think_exit = std::clamp(json_float_or(body, "entropy_think_exit", cfg_.entropy_think_exit), 0.0f, 2.0f);
        params.think_exit_min_tokens = std::max(0, json_int_or(body, "think_exit_min_tokens", cfg_.think_exit_min_tokens));
        params.entropy_think_exit_steps = std::max(1, json_int_or(body, "entropy_think_exit_steps", cfg_.entropy_think_exit_steps));
        params.lora_adapter = req_lora_adapter;
        params.lora_phase_override = req_lora_phase;
        params.clm_scope_id = derive_workspace_clm_scope(
            body, req.get_header_value("X-MegaSlot-Workspace"), messages);
        std::string persistent_err;
        if (!configure_persistent_params(body, req_persistent, req_plan.effective_effort, params, persistent_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", persistent_err}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }

        int req_tb = params.persistent_mode ? 0 : client_think_budget(body);
        if (!params.persistent_mode && req_tb <= 0 && cfg_.think_budget_from_effort) {
            const std::string effort_key = copts.reasoning_effort.empty() ? eff_norm : copts.reasoning_effort;
            const int eb = effort_think_budget(effort_key, params.max_tokens);
            if (eb > 0) req_tb = eb;
        }
        if (eff_res.cap_think_budget > 0) {
            req_tb = (req_tb > 0) ? std::min(req_tb, eff_res.cap_think_budget) : eff_res.cap_think_budget;
        }
        params.client_think_budget = req_tb;

        if (body.contains("logit_bias") && body["logit_bias"].is_object()) {
            const int V = engine_.config().vocab_size;
            for (auto it = body["logit_bias"].begin(); it != body["logit_bias"].end(); ++it) {
                if (!it.value().is_number()) continue;
                try {
                    const int32_t tid = static_cast<int32_t>(std::stol(it.key()));
                    if (tid >= 0 && tid < V) {
                        params.logit_bias[tid] = it.value().get<float>();
                    }
                } catch (...) {}
            }
        }

        uint64_t rng = parse_request_seed(body, rid * 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(std::time(nullptr)));
        const std::string req_id = make_req_id(rid);
        const std::string model_out = body.value("model", cfg_.model_id);
        const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        const bool tools_enabled = eff_tools.is_array() && !eff_tools.empty();
        const std::string forced_tool_name = (tc_spec.mode == ToolChoiceMode::Named) ? tc_spec.function_name : "";
        const std::string prefill_forced_prefix = (eff_res.effective_effort == "none") ? forced_prefix : std::string{};
        params.prefill_forced_prefix = prefill_forced_prefix;
        params.last_user_text = extract_last_user_message_text(messages);
        parse_optional_tombstone_spans(body, engine_.dsa_tool_tombstone_enabled(), params.tombstone_spans);
        if (hf::nemochonk::ch_dsg::ch_dsg_env_enabled() && tools_enabled) {
            for (const auto& m : messages) {
                if (m.is_object() && m.value("role", "") == "tool" && m.contains("content") && m["content"].is_string()) {
                    params.ch_dsg_tool_outputs.push_back(m["content"].get<std::string>());
                }
            }
            for (const auto& t : eff_tools) {
                const auto& fn = (t.is_object() && t.contains("function") && t["function"].is_object()) ? t["function"] : t;
                if (fn.is_object() && fn.contains("name") && fn["name"].is_string()) {
                    params.ch_dsg_tool_names.push_back(fn["name"].get<std::string>());
                }
            }
        }

        LiveSessionMonitor::BeginTurnInfo lt;
        lt.req_id = rid;
        lt.slot_id = 0;
        lt.session_id = LiveSessionMonitor::sanitize_session_id(params.session_id);
        lt.client = LiveSessionMonitor::detect_client_name(
            req.get_header_value("X-MegaSlot-Client"),
            req.get_header_value("User-Agent"),
            "/v1/chat/completions");
        lt.endpoint = "/v1/chat/completions";
        lt.model = model_out;
        lt.effort = eff_norm;
        lt.active_lora = (engine_.per_row_lora_enabled() || b4_mixed_resident_lora_enabled_)
            ? req_lora_adapter
            : (req_lora_adapter.empty() ? engine_.active_runtime_lora_name() : req_lora_adapter);
        lt.prompt_preview = LiveSessionMonitor::extract_prompt_preview(messages);
        lt.incoming_tools = LiveSessionMonitor::extract_incoming_tools(render_messages);
        lt.prompt_tokens = prompt_ids.size();
        lt.is_linear_followup = (messages.is_array() && messages.size() >= 2);
        lt.starts_in_think = (eff_res.effective_effort != "none");
        const uint64_t live_turn_seq = live_monitor_.begin_turn(lt);

        const bool disable_nonstream_cancel = []() {
            const char* v = hf::env::get("NEFON_DISABLE_NONSTREAM_CANCEL");
            return v && (std::string(v) == "1" || std::string(v) == "true");
        }();
        auto nonstream_cancel = [&req, disable_nonstream_cancel]() -> bool {
            return !disable_nonstream_cancel && req.is_connection_closed && req.is_connection_closed();
        };

        if (!stream) {
            LiveSessionMonitor::TurnGuard route_guard(&live_monitor_, live_turn_seq, "cancelled");
            NemoChonkGenResult gres;
            try {
                gres = run_generation(rid, prompt_ids, params, eff_tools, forced_tool_name, rng,
                                      nullptr, false, false, nonstream_cancel, nullptr, live_turn_seq,
                                      req_rc, lt.client);
            } catch (const std::exception& e) {
                err_count_.fetch_add(1);
                route_guard.dismiss();
                live_monitor_.finish_turn(live_turn_seq, "error", 0.0, 0.0, 0, 0, 0, 0);
                std::fprintf(stderr, "[NemoChonkServer] /v1/chat/completions error (rid=%llu): %s\n",
                             static_cast<unsigned long long>(rid), e.what());
                std::fflush(stderr);
                res.status = 500;
                res.set_content(safe_json_dump(nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}),
                                "application/json");
                return;
            } catch (...) {
                err_count_.fetch_add(1);
                route_guard.dismiss();
                live_monitor_.finish_turn(live_turn_seq, "error", 0.0, 0.0, 0, 0, 0, 0);
                std::fprintf(stderr, "[NemoChonkServer] /v1/chat/completions unknown error (rid=%llu)\n",
                             static_cast<unsigned long long>(rid));
                std::fflush(stderr);
                res.status = 500;
                res.set_content("{\"error\":{\"message\":\"Internal server error\",\"type\":\"server_error\"}}",
                                "application/json");
                return;
            }
            if (gres.preempted) {
                route_guard.dismiss();
                (void)live_monitor_.finish_turn_if_active(live_turn_seq, "preempted");
                res.status = 503;
                res.set_content("{\"error\":\"preempted_by_higher_priority\"}",
                                "application/json");
                return;
            }
            if (gres.aborted) {
                route_guard.dismiss();
                (void)live_monitor_.finish_turn_if_active(live_turn_seq, "cancelled");
                res.status = 503;
                res.set_content("{\"error\":{\"message\":\"Request cancelled or server shutting down\",\"type\":\"cancelled\"}}",
                                "application/json");
                return;
            }
            std::string full_raw = Mistral5StreamParser::decode_tokens_with_think_guard(
                tok_, gres.gen_ids, prefill_forced_prefix);
            if (!gres.matched_stop_sequence.empty()) {
                const size_t p = full_raw.find(gres.matched_stop_sequence);
                if (p != std::string::npos) full_raw.resize(p);
            }

            std::string reasoning;
            std::string clean_content;
            nlohmann::json parsed_calls;
            const bool clean_eos = (gres.finish_reason == "stop" &&
                                    gres.matched_stop_sequence.empty() &&
                                    !gres.tool_flood_stopped &&
                                    gres.loop_stop_reason.empty() &&
                                    !gres.console_aborted);
            parse_mistral5_non_stream(
                full_raw, tools_enabled && !gres.console_aborted, allow_parallel, eff_tools,
                "call_" + std::to_string(rid) + "_",
                reasoning, clean_content, parsed_calls, clean_eos);
            if (gres.console_aborted) {
                parsed_calls = nlohmann::json::array();
                clean_content += "\n[Stopped from MegaSlot console]";
            }

            if (parsed_calls.is_array()) {
                for (const auto& tc : parsed_calls) {
                    if (tc.contains("function") && tc["function"].is_object()) {
                        live_monitor_.record_tool_call(
                            live_turn_seq,
                            tc["function"].value("name", ""),
                            tc["function"].value("arguments", ""));
                    }
                }
            }

            std::string finish = gres.console_aborted
                ? "stop"
                : ((parsed_calls.is_array() && !parsed_calls.empty()) ? "tool_calls" : gres.finish_reason);
            record_tool_wait_finish(rid, finish);
            live_monitor_.finish_turn(
                live_turn_seq, gres.console_aborted ? "console_abort" : finish, gres.prefill_ms, gres.decode_ms,
                gres.gen_ids.size(), static_cast<size_t>(std::max(0, gres.reasoning_tokens)),
                static_cast<size_t>(gres.spec_verified), static_cast<size_t>(gres.spec_accepted),
                gres.clm_hit_pct,
                reasoning, clean_content);

            nlohmann::json msg = {{"role", "assistant"}};
            if (!clean_content.empty() || !parsed_calls.is_array() || parsed_calls.empty()) {
                msg["content"] = clean_content;
            } else {
                msg["content"] = nullptr;
            }
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            if (parsed_calls.is_array() && !parsed_calls.empty()) msg["tool_calls"] = parsed_calls;

            const size_t new_prompt = (prompt_ids.size() > gres.prefix_hit) ? (prompt_ids.size() - gres.prefix_hit) : 0;
            const double prompt_tps = (gres.prefill_ms > 0.0 && new_prompt > 0)
                                          ? (double(new_prompt) / (gres.prefill_ms * 1e-3))
                                          : 0.0;
            const double tps = (gres.decode_ms > 0.0 && gres.gen_ids.size() > 1)
                                   ? (double(gres.gen_ids.size() - 1) / (gres.decode_ms * 1e-3))
                                   : 0.0;
            const double avg_acc = (gres.spec_steps > 0)
                                       ? (double(gres.spec_accepted) / double(gres.spec_steps))
                                       : 0.0;

            nlohmann::json usage_j = make_openai_usage(prompt_ids.size(), int(gres.gen_ids.size()), int(gres.prefix_hit));
            usage_j["completion_tokens_details"] = {
                {"reasoning_tokens", gres.reasoning_tokens}
            };
            nlohmann::json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", created_ts},
                {"model", model_out},
                {"choices", {{
                    {"index", 0},
                    {"message", std::move(msg)},
                    {"logprobs", build_openai_logprobs_json(params.return_logprobs, gres.logprobs)},
                    {"finish_reason", finish}
                }}},
                {"usage", std::move(usage_j)},
                {"timings", {
                    {"prompt_ms", gres.prefill_ms},
                    {"prompt_per_second", prompt_tps},
                    {"decode_ms", gres.decode_ms},
                    {"predicted_ms", gres.decode_ms},
                    {"tokens_per_second", tps},
                    {"predicted_per_second", tps},
                    {"spec_steps", gres.spec_steps},
                    {"spec_rounds", gres.spec_steps},
                    {"mean_draft_k", gres.mean_draft_k},
                    {"spec_verified", gres.spec_verified},
                    {"spec_accepted", gres.spec_accepted},
                    {"spec_consumed", gres.spec_consumed},
                    {"injected_tokens", gres.injected_tokens},
                    {"m1_steps", gres.m1_steps},
                    {"avg_accepted", avg_acc},
                    {"reasoning_tokens", gres.reasoning_tokens},
                    {"persistent_verify_passes", gres.persistent_verify_passes_used},
                    {"persistent_stop_reason", gres.persistent_stop_reason},
                    {"persistent_budget_notice", gres.persistent_budget_notice},
                    {"persistent_elapsed_s", gres.persistent_elapsed_s},
                    {"persistent_timeout_s", gres.persistent_timeout_s},
                    {"loop_stop_reason", gres.loop_stop_reason},
                    {"tool_flood_stopped", gres.tool_flood_stopped},
                    {"prompt_echo_warn", gres.prompt_echo_warn},
                    {"think_exit_score", gres.think_exit_score},
                    {"think_exit_triggered", gres.think_exit_triggered},
                    {"think_entropy_32", gres.think_entropy_32},
                    {"draft_accept_rate", gres.draft_accept_rate},
                    {"think_tokens", gres.think_tokens},
                    {"think_brake_margin", gres.think_brake_margin},
                    {"think_brake_ema_margin", gres.think_brake_ema_margin},
                    {"decode_tok_s", tps},
                    {"prefill_tok_s", prompt_tps}
                }}
            };
            append_infgram_timings_json(
                resp["timings"], gres.infgram_queries, gres.infgram_hits,
                gres.infgram_ood_skips, gres.infgram_hit_rate);
            append_batch_timing_json(resp["timings"], gres);
            append_deepconf_timings_json(resp["timings"], gres);
            if (rrc_msgs_ptr && !gres.console_aborted && !gres.aborted) {
                rrc_msgs_ptr->finish(reasoning_restore_cache_, turn_anchor_ring_, reasoning_restore_path_,
                    prompt_ids, gres.actual_reused_tokens, clean_content, parsed_calls, reasoning, &res);
            }
            set_prefix_hit_headers(res, prompt_ids.size(), gres.prefix_hit);
            set_cache_breakpoint_header(res, cache_break_offsets);
            res.set_content(safe_json_dump(resp), "application/json");
            return;
        }

        // OpenAI Streaming SSE
        set_cache_breakpoint_header(res, cache_break_offsets);
        auto stream_turn_guard = std::make_shared<LiveSessionMonitor::TurnGuard>(
            &live_monitor_, live_turn_seq, "cancelled");
        const int sse_queue_ka_s = resolve_sse_queue_keepalive_s_from_env();
        res.set_chunked_content_provider(
            "text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) mutable -> bool {
                (void)generation_guard; // Retain through deferred SSE delivery and disconnect.
                try {
                    auto send_chunk = [&](const nlohmann::json& delta, const nlohmann::json& finish_reason,
                                          const nlohmann::json* usage = nullptr,
                                          const nlohmann::json* logprobs = nullptr) -> bool {
                        nlohmann::json j = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", created_ts},
                            {"model", model_out},
                            {"choices", {{
                                {"index", 0},
                                {"delta", delta},
                                {"logprobs", logprobs ? *logprobs : nlohmann::json(nullptr)},
                                {"finish_reason", finish_reason}
                            }}}
                        };
                        if (usage) j["usage"] = *usage;
                        std::string line = "data: " + safe_json_dump(j) + "\n\n";
                        return sink.write(line.data(), line.size());
                    };

                    if (!send_chunk(nlohmann::json{{"role", "assistant"}}, nullptr)) {
                        sink.done();
                        return false;
                    }

                    Mistral5StreamParser sp(false);
                    Mistral5ToolCallStreamParser tc_parser(
                        eff_tools, "call_" + std::to_string(rid) + "_",
                        tools_enabled, allow_parallel ? 0 : 1);
                    StreamingStopWindow stop_win(params.stop_sequences);
                    SseKeepAlive keepalive(LiveTelemetry::now_ms());
                    SseQueueKeepAlive queue_ka(
                        LiveTelemetry::now_ms(),
                        static_cast<int64_t>(sse_queue_ka_s) * 1000,
                        sse_queue_ka_s > 0);
                    bool any_tool = false;
                    bool stop_cut = false;
                    std::string rrc_acc_reasoning;
                    std::string rrc_acc_content;
                    nlohmann::json rrc_acc_tools = nlohmann::json::array();

                    std::vector<TokenLogprobEntry> pending_lps;
                    auto take_pending_lps_json = [&]() -> nlohmann::json {
                        if (!params.return_logprobs || pending_lps.empty()) {
                            return nullptr;
                        }
                        nlohmann::json lp = build_openai_logprobs_json(true, pending_lps);
                        pending_lps.clear();
                        return lp;
                    };

                    auto emit_content = [&](const std::string& s) {
                        if (!s.empty()) {
                            if (rrc_msgs_ptr) rrc_acc_content += s;
                            if (params.return_logprobs && !pending_lps.empty()) {
                                const nlohmann::json lp = take_pending_lps_json();
                                (void)send_chunk(nlohmann::json{{"content", s}}, nullptr, nullptr, &lp);
                            } else {
                                (void)send_chunk(nlohmann::json{{"content", s}}, nullptr);
                            }
                            keepalive.mark_emitted(LiveTelemetry::now_ms());
                        }
                    };
                    auto emit_tool = [&](const nlohmann::json& tc) {
                        any_tool = true;
                        if (rrc_msgs_ptr) rrc_acc_tools.push_back(tc);
                        if (tc.contains("function") && tc["function"].is_object()) {
                            live_monitor_.record_tool_call(
                                live_turn_seq,
                                tc["function"].value("name", ""),
                                tc["function"].value("arguments", ""));
                        }
                        if (params.return_logprobs && !pending_lps.empty()) {
                            const nlohmann::json lp = take_pending_lps_json();
                            (void)send_chunk(nlohmann::json{{"tool_calls", nlohmann::json::array({tc})}}, nullptr, nullptr, &lp);
                        } else {
                            (void)send_chunk(nlohmann::json{{"tool_calls", nlohmann::json::array({tc})}}, nullptr);
                        }
                        keepalive.mark_emitted(LiveTelemetry::now_ms());
                    };
                    auto emit_parser_deltas = [&](const std::string& rd, const std::string& cd) -> bool {
                        if (!rd.empty()) {
                            if (rrc_msgs_ptr) rrc_acc_reasoning += rd;
                            if (params.return_logprobs && !pending_lps.empty()) {
                                const nlohmann::json lp = take_pending_lps_json();
                                if (!send_chunk(nlohmann::json{{"reasoning_content", rd}}, nullptr, nullptr, &lp)) return false;
                            } else {
                                if (!send_chunk(nlohmann::json{{"reasoning_content", rd}}, nullptr)) return false;
                            }
                            keepalive.mark_emitted(LiveTelemetry::now_ms());
                        }
                        if (!cd.empty()) {
                            std::string safe_cd;
                            if (stop_win.feed(cd, safe_cd)) {
                                stop_cut = true;
                            }
                            if (!safe_cd.empty()) tc_parser.feed(safe_cd, emit_content, emit_tool);
                        }
                        if (keepalive.due(LiveTelemetry::now_ms(), tc_parser.is_buffering())) {
                            const char* ping = SseKeepAlive::openai_ping_frame();
                            if (!sink.write(ping, std::char_traits<char>::length(ping))) return false;
                            keepalive.mark_emitted(LiveTelemetry::now_ms());
                        }
                        return true;
                    };
                    auto handle_piece = [&](const std::string& piece) -> bool {
                        if (piece.empty() || stop_cut) return true;
                        auto [rd, cd] = sp.feed(piece);
                        return emit_parser_deltas(rd, cd);
                    };

                    if (!prefill_forced_prefix.empty()) {
                        (void)handle_piece(prefill_forced_prefix);
                    }

                    Utf8StreamDecoder utf8;
                    auto gres = run_generation(
                        rid, prompt_ids, params, eff_tools, forced_tool_name, rng,
                        [&](int64_t tok_id) -> bool {
                            queue_ka.mark_started();
                            if (!sink.is_writable()) return false;
                            if (tok_.think_close_id() >= 0 && tok_id == tok_.think_close_id()) {
                                const std::string rem = utf8.flush();
                                if (!rem.empty() && !handle_piece(rem)) return false;
                                if (!stop_cut) {
                                    auto [rd, cd] = sp.feed_token(tok_id, tok_);
                                    if (!emit_parser_deltas(rd, cd)) return false;
                                }
                                return sink.is_writable();
                            }
                            const std::string piece = utf8.push(tok_.decode_one(tok_id, /*skip_special_tokens=*/false));
                            if (!handle_piece(piece)) return false;
                            return sink.is_writable();
                        },
                        false, true,
                        [&]() -> bool {
                            const int64_t now_ms = LiveTelemetry::now_ms();
                            const bool alive = queue_ka.poll(
                                now_ms,
                                [&]() { return sink.is_writable(); },
                                [&](const char* d, size_t n) {
                                    if (!sink.write(d, n)) return false;
                                    keepalive.mark_emitted(now_ms);
                                    return true;
                                });
                            return !alive;
                        },
                        [&](size_t) -> bool {
                            queue_ka.mark_started();
                            return sink.is_writable();
                        },
                        live_turn_seq,
                        req_rc,
                        lt.client,
                        params.return_logprobs
                            ? std::function<void(const TokenLogprobEntry&)>(
                                  [&](const TokenLogprobEntry& e) { pending_lps.push_back(e); })
                            : nullptr);

                    if (gres.preempted) {
                        stream_turn_guard->set_reason("preempted");
                        (void)live_monitor_.finish_turn_if_active(live_turn_seq, "preempted");
                        if (sink.is_writable()) {
                            static constexpr const char kPreempt[] =
                                "data: {\"error\":\"preempted_by_higher_priority\"}\n\ndata: [DONE]\n\n";
                            (void)sink.write(kPreempt, sizeof(kPreempt) - 1);
                        }
                        sink.done();
                        return false;
                    }
                    const std::string rem_u8 = utf8.flush();
                    if (!rem_u8.empty()) (void)handle_piece(rem_u8);
                    auto [rf, cf] = sp.finish();
                    if (!rf.empty()) {
                        if (rrc_msgs_ptr) rrc_acc_reasoning += rf;
                        if (params.return_logprobs && !pending_lps.empty()) {
                            const nlohmann::json lp = take_pending_lps_json();
                            (void)send_chunk(nlohmann::json{{"reasoning_content", rf}}, nullptr, nullptr, &lp);
                        } else {
                            (void)send_chunk(nlohmann::json{{"reasoning_content", rf}}, nullptr);
                        }
                    }
                    if (gres.console_aborted) {
                        tc_parser.discard_pending();
                        if (!cf.empty()) {
                            if (params.return_logprobs && !pending_lps.empty()) {
                                const nlohmann::json lp = take_pending_lps_json();
                                (void)send_chunk(nlohmann::json{{"content", cf}}, nullptr, nullptr, &lp);
                            } else {
                                (void)send_chunk(nlohmann::json{{"content", cf}}, nullptr);
                            }
                        }
                        (void)send_chunk(nlohmann::json{{"content", "\n[Stopped from MegaSlot console]"}}, nullptr);
                    } else {
                        if (!cf.empty() && !stop_cut) {
                            std::string safe_cf;
                            if (stop_win.feed(cf, safe_cf)) stop_cut = true;
                            if (!safe_cf.empty()) tc_parser.feed(safe_cf, emit_content, emit_tool);
                        }
                        if (!stop_cut) {
                            const std::string rem_stop = stop_win.flush();
                            if (!rem_stop.empty()) tc_parser.feed(rem_stop, emit_content, emit_tool);
                        }
                        const bool clean_eos = (gres.finish_reason == "stop" &&
                                                gres.matched_stop_sequence.empty() &&
                                                !gres.tool_flood_stopped &&
                                                gres.loop_stop_reason.empty() &&
                                                !stop_cut);
                        tc_parser.finish(emit_content, emit_tool, clean_eos);
                    }

                    const std::string finish = gres.console_aborted ? "stop" : (any_tool ? "tool_calls" : gres.finish_reason);
                    record_tool_wait_finish(rid, finish);
                    if (rrc_msgs_ptr && !gres.console_aborted && !gres.aborted) {
                        rrc_msgs_ptr->finish(reasoning_restore_cache_, turn_anchor_ring_, reasoning_restore_path_,
                            prompt_ids, gres.actual_reused_tokens, rrc_acc_content, rrc_acc_tools, rrc_acc_reasoning, nullptr);
                    }
                    if (params.return_logprobs && !pending_lps.empty()) {
                        const nlohmann::json lp = take_pending_lps_json();
                        (void)send_chunk(nlohmann::json::object(), finish, nullptr, &lp);
                    } else {
                        (void)send_chunk(nlohmann::json::object(), finish);
                    }
                    if (include_usage) {
                        const size_t new_prompt = (prompt_ids.size() > gres.prefix_hit) ? (prompt_ids.size() - gres.prefix_hit) : 0;
                        const double prompt_tps = (gres.prefill_ms > 0.0 && new_prompt > 0)
                                                      ? (double(new_prompt) / (gres.prefill_ms * 1e-3))
                                                      : 0.0;
                        const double tps = (gres.decode_ms > 0.0 && gres.gen_ids.size() > 1)
                                               ? (double(gres.gen_ids.size() - 1) / (gres.decode_ms * 1e-3))
                                               : 0.0;
                        const double avg_acc = (gres.spec_steps > 0)
                                                   ? (double(gres.spec_accepted) / double(gres.spec_steps))
                                                   : 0.0;
                        nlohmann::json usage = make_openai_usage(prompt_ids.size(), int(gres.gen_ids.size()), int(gres.prefix_hit));
                        usage["completion_tokens_details"] = {
                            {"reasoning_tokens", gres.reasoning_tokens}
                        };
                        nlohmann::json uj = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", created_ts},
                            {"model", model_out},
                            {"choices", nlohmann::json::array()},
                            {"usage", usage},
                            {"timings", {
                                {"prompt_ms", gres.prefill_ms},
                                {"prompt_per_second", prompt_tps},
                                {"decode_ms", gres.decode_ms},
                                {"predicted_ms", gres.decode_ms},
                                {"tokens_per_second", tps},
                                {"predicted_per_second", tps},
                                {"spec_steps", gres.spec_steps},
                                {"spec_rounds", gres.spec_steps},
                                {"mean_draft_k", gres.mean_draft_k},
                                {"spec_verified", gres.spec_verified},
                                {"spec_accepted", gres.spec_accepted},
                                {"spec_consumed", gres.spec_consumed},
                                {"injected_tokens", gres.injected_tokens},
                                {"m1_steps", gres.m1_steps},
                                {"avg_accepted", avg_acc},
                                {"reasoning_tokens", gres.reasoning_tokens},
                                {"persistent_verify_passes", gres.persistent_verify_passes_used},
                                {"persistent_stop_reason", gres.persistent_stop_reason},
                                {"persistent_budget_notice", gres.persistent_budget_notice},
                                {"persistent_elapsed_s", gres.persistent_elapsed_s},
                                {"persistent_timeout_s", gres.persistent_timeout_s},
                                {"loop_stop_reason", gres.loop_stop_reason},
                                {"tool_flood_stopped", gres.tool_flood_stopped},
                                {"prompt_echo_warn", gres.prompt_echo_warn},
                                {"think_exit_score", gres.think_exit_score},
                                {"think_exit_triggered", gres.think_exit_triggered},
                                {"think_entropy_32", gres.think_entropy_32},
                                {"draft_accept_rate", gres.draft_accept_rate},
                                {"think_tokens", gres.think_tokens},
                                {"think_brake_margin", gres.think_brake_margin},
                                {"think_brake_ema_margin", gres.think_brake_ema_margin},
                                {"decode_tok_s", tps},
                                {"prefill_tok_s", prompt_tps}
                            }}
                        };
                        append_infgram_timings_json(
                            uj["timings"], gres.infgram_queries, gres.infgram_hits,
                            gres.infgram_ood_skips, gres.infgram_hit_rate);
                        append_batch_timing_json(uj["timings"], gres);
                        append_deepconf_timings_json(uj["timings"], gres);
                        std::string uline = "data: " + safe_json_dump(uj) + "\n\n";
                        (void)sink.write(uline.data(), uline.size());
                    }
                    const std::string done = "data: [DONE]\n\n";
                    (void)sink.write(done.data(), done.size());
                    sink.done();
                    return true;
                } catch (const NemoChonkCancelled&) {
                    cancelled_.fetch_add(1);
                    zero_output_.fetch_add(1);
                    stream_turn_guard->set_reason("cancelled");
                    (void)live_monitor_.finish_turn_if_active(live_turn_seq, "cancelled");
                    if (sink.is_writable()) {
                        const std::string done = "data: [DONE]\n\n";
                        (void)sink.write(done.data(), done.size());
                    }
                    sink.done();
                    return false;
                } catch (const std::exception& e) {
                    err_count_.fetch_add(1);
                    stream_turn_guard->set_reason("error");
                    (void)live_monitor_.finish_turn_if_active(live_turn_seq, "error");
                    std::fprintf(stderr, "[NemoChonkServer] /v1/chat/completions stream error (rid=%llu): %s\n",
                                 static_cast<unsigned long long>(rid), e.what());
                    std::fflush(stderr);
                    if (sink.is_writable()) {
                        const std::string err_sse =
                            "data: " + safe_json_dump(nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}) +
                            "\n\ndata: [DONE]\n\n";
                        (void)sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                    return false;
                } catch (...) {
                    err_count_.fetch_add(1);
                    stream_turn_guard->set_reason("error");
                    (void)live_monitor_.finish_turn_if_active(live_turn_seq, "error");
                    std::fprintf(stderr, "[NemoChonkServer] /v1/chat/completions stream unknown error (rid=%llu)\n",
                                 static_cast<unsigned long long>(rid));
                    std::fflush(stderr);
                    if (sink.is_writable()) {
                        const std::string err_sse =
                            "data: {\"error\":{\"message\":\"Internal server error\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n";
                        (void)sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                    return false;
                }
            });
    });

    // =========================================================================
    // POST /v1/messages/count_tokens & POST /v1/messages (Anthropic Messages API)
    // =========================================================================
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            nlohmann::json body = nlohmann::json::parse(req.body);
            std::string omni_msg;
            if (omni_anthropic_media_reject(body, &omni_msg, engine_.has_vision())) {
                throw std::runtime_error(omni_msg);
            }
            nlohmann::json o_msgs, o_tools;
            convert_anthropic_to_openai(body, o_msgs, o_tools);
            OpticPakExtractedImages ct_vis;
            std::string ct_verr;
            if (!extract_openai_vision_images(o_msgs, req.body, 0, engine_.has_vision(), ct_vis, ct_verr)) {
                throw std::runtime_error(ct_verr);
            }
            ToolChoiceSpec tc = parse_tool_choice(body, o_tools, true);
            (void)tc;
            const nlohmann::json& prompt_tools = prompt_tools_for_cache(o_tools);
            ChatEncodeOptions copts = to_nemochonk_chat_opts(parse_anthropic_think_opts(body));
            apply_live_default_effort(copts, rt_cfg_.load()->default_effort);
            size_t total_toks = 0;
            if (ct_vis.has_images) {
                const uint32_t max_side = engine_.vision_status().max_image_size;
                auto pids = render_vision_placeholder_ids_fast(
                    chat_, tok_, ct_vis.sanitized_json, prompt_tools, copts,
                    ct_vis.sentinel_prefix, ct_vis.raw_images, max_side);
                total_toks = pids.size();
            } else {
                auto pids = chat_.render_tokens(o_msgs, prompt_tools, copts);
                total_toks = pids.size();
            }
            res.set_content(safe_json_dump(nlohmann::json{{"input_tokens", total_toks}}), "application/json");
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
        }
    });

    svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        auto generation_guard = std::make_shared<GenerationRequestGuard>(
            in_flight_generation_requests_, hetero_solo_bypass_coalescer_);
        const uint64_t rid = ++req_count_;
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
            return;
        }

        std::string req_lora_adapter;
        std::string req_lora_err;
        int req_lora_phase = -1;
        const char* req_lora_origin = "none";
        if (!resolve_requested_lora_adapter(
                body, cfg_.model_id, engine_.runtime_lora_names(), req_lora_adapter, req_lora_err, pinned_lora(), &req_lora_origin) ||
            !resolve_requested_lora_phase(body, req_lora_phase, req_lora_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", req_lora_err}}}}), "application/json");
            return;
        }

        // Wave-56/80 GAP-01/07: Allow Anthropic base64 image blocks (both user & tool_result)
        // when OpticPak vision is loaded; fail closed on non-image media or when vision is off.
        {
            std::string omni_msg;
            if (omni_anthropic_media_reject(body, &omni_msg, engine_.has_vision())) {
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", omni_msg}}}}), "application/json");
                return;
            }
        }
        nlohmann::json o_msgs, o_tools;
        std::vector<int> msg_breaks;
        convert_anthropic_to_openai(body, o_msgs, o_tools, &msg_breaks);
        if (w148b_hawkes_gov_enabled()) {
            (void)w148b::live_gov_observer().observe_arrival(
                w148b::monotonic_time_sec(),
                w148b_classify_msg_channel(o_msgs));
        }
        preserve_anthropic_tool_input_order(req.body, o_msgs);
        const AnthropicCacheControlInfo cc_info = extract_anthropic_cache_control(body, msg_breaks);

        const std::string anth_mc_hdr_raw = req.get_header_value("X-MegaSlot-MemCards");
        const bool anth_mc_hdr_off = auto_route::is_memcards_disabled_header(anth_mc_hdr_raw);
        const bool anth_mc_effort_none_skip = should_skip_memcards_for_effort(
            memcard_skip_effort_none_,
            peek_request_effort_is_none(body, rt_cfg_.load()->default_effort, /*is_anthropic=*/true),
            anth_mc_hdr_raw);
        const bool anth_want_first_user =
            (lora_auto_route_enabled_ && pinned_lora().empty() && std::strcmp(req_lora_origin, "none") == 0) ||
            (!memcard_index_.empty() && memcard_top_k_ > 0 && !anth_mc_hdr_off && !anth_mc_effort_none_skip);
        const std::string anth_first_user_text = anth_want_first_user
            ? auto_route::extract_first_substantive_user_text(extract_role_text_pairs(o_msgs))
            : std::string{};
        if (lora_auto_route_enabled_ && pinned_lora().empty() && std::strcmp(req_lora_origin, "none") == 0) {
            const std::string auto_slot =
                auto_route::classify_auto_lora_slot(anth_first_user_text, engine_.runtime_lora_names());
            if (!auto_slot.empty()) {
                req_lora_adapter = auto_slot;
                req_lora_origin = "auto";
            }
        }
        res.set_header("X-MegaSlot-LoRA", auto_route::format_lora_response_header(req_lora_adapter, req_lora_origin));

        nlohmann::json anth_mc_msgs;
        bool anth_mc_injected = false;
        std::string anth_memcards_hdr = "0";
        if (!memcard_index_.empty() && memcard_top_k_ > 0 && !anth_mc_hdr_off) {
            if (messages_contain_memcards_tag(o_msgs)) {
                anth_memcards_hdr = "client-provided";
            } else if (anth_mc_effort_none_skip) {
                anth_memcards_hdr = "0 (effort=none)";
            } else if (!anth_first_user_text.empty()) {
                const auto mc_res = memcard_index_.query_top_k(anth_first_user_text, memcard_top_k_, memcard_max_chars_);
                if (!mc_res.block.empty()) {
                    anth_mc_msgs = o_msgs;
                    if (prepend_memcards_to_first_substantive_user(anth_mc_msgs, mc_res.block)) {
                        anth_mc_injected = true;
                        anth_memcards_hdr = mc_res.header_value;
                    }
                }
            }
        }
        res.set_header("X-MegaSlot-MemCards", anth_memcards_hdr);
        const nlohmann::json& eff_o_msgs = anth_mc_injected ? anth_mc_msgs : o_msgs;

        OpticPakExtractedImages anth_vis;
        std::string anth_verr;
        if (!extract_openai_vision_images(eff_o_msgs, req.body, rid, engine_.has_vision(), anth_vis, anth_verr)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", anth_verr}}}}), "application/json");
            return;
        }
        const nlohmann::json& render_o_msgs = anth_vis.has_images ? anth_vis.sanitized_json : eff_o_msgs;

        ToolChoiceSpec tc_spec;
        ResponseFormatSpec rf_spec;
        try {
            tc_spec = parse_tool_choice(body, o_tools, true);
            rf_spec = ResponseFormatSpec::parse(body);
        } catch (const std::exception& e) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
            return;
        }
        // PR 1: Preserve [AVAILABLE_TOOLS] in prompt encoding & effort-key hashing when
        // tool_choice == "none"; eff_tools stays empty for generation & tool parsing.
        const nlohmann::json& prompt_tools = prompt_tools_for_cache(o_tools);
        const nlohmann::json eff_tools = active_tools_for_generation(o_tools, tc_spec);
        const bool allow_parallel = parse_allow_parallel_tool_calls(body, true);

        ChatEncodeOptions copts = to_nemochonk_chat_opts(parse_anthropic_think_opts(body));
        const auto rc_snap = rt_cfg_.load();
        apply_live_default_effort(copts, rc_snap->default_effort);
        const bool anth_persistent = is_persistent_reasoning_request(body, copts.reasoning_effort);
        const bool anth_thinking_disabled =
            body.contains("thinking") && body["thinking"].is_object() &&
            body["thinking"].contains("type") && body["thinking"]["type"].is_string() &&
            body["thinking"]["type"].get<std::string>() == "disabled";
        if (anth_persistent && !anth_thinking_disabled) {
            copts.enable_thinking = true;
            copts.preserve_thinking = true;
        }
        const int anth_max_tokens = std::clamp(json_int_or(body, "max_tokens", cfg_.default_max_tokens), 1, cfg_.cap_max_tokens);
        std::string eff_norm;
        EffortResolution eff_res;
        std::vector<int64_t> prompt_ids;
        std::vector<int> cache_break_offsets;
        std::string forced_prefix;
        std::vector<int64_t> forced_ids;
        std::optional<EffortSwitchMode> effort_mode_override;
        std::string eff_mode_err;
        if (!resolve_per_request_effort_mode(
                req.get_header_value("X-MegaSlot-Effort-Switch"), body, effort_mode_override, eff_mode_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", eff_mode_err}}}}), "application/json");
            return;
        }
        std::shared_ptr<omni::EmbedOverrideTable> anth_mm_table;
        std::shared_ptr<RestoreTurn> anth_rrc_msgs;
        if (reasoning_restore_cache_enabled_) {
            anth_rrc_msgs = std::make_shared<RestoreTurn>();
            anth_rrc_msgs->restore(reasoning_restore_cache_, turn_anchor_ring_, eff_o_msgs, copts, anth_vis);
        }
        if (anth_vis.has_images) {
            const RequestPriority enc_prio = parse_request_priority_headers(
                req.get_header_value("X-MegaSlot-Priority"),
                req.get_header_value("X-Nefon-Priority"),
                body, RequestPriority::Normal);
            auto enc_cancel = [&req]() -> bool {
                return req.is_connection_closed && req.is_connection_closed();
            };
            std::vector<opticpak::OpticPakEncodedImage> enc_imgs;
            size_t gpu_enc = 0, cache_hits = 0;
            double total_enc_ms = 0.0;
            std::string eerr;
            bool enc_cancelled = false;
            const auto pro7_ctx_anth = [&]() {
                std::shared_ptr<HeteroBatchRunner> r;
                {
                    std::lock_guard<std::mutex> lk(hetero_runner_mtx_);
                    r = hetero_runner_;
                }
                if (r && r->active_slot_count() > 0) {
                    return pro7_async_vision::OverlapContext::BatchB4Concurrent;
                }
                if (busy_.load(std::memory_order_relaxed)) {
                    return pro7_async_vision::OverlapContext::ActiveXtxTextDecode;
                }
                return pro7_async_vision::OverlapContext::SyncSingleFrameBlocking;
            }();
            if (!encode_vision_images_lru_first(
                    engine_, turn_gate_, anth_vis.raw_images, enc_prio, enc_cancel,
                    enc_imgs, gpu_enc, cache_hits, total_enc_ms, eerr, enc_cancelled,
                    pro7_async_vision_.get(), pro7_ctx_anth)) {
                if (enc_cancelled) {
                    cancelled_.fetch_add(1);
                    res.status = 503;
                    res.set_content("{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Request cancelled or server shutting down\"}}",
                                    "application/json");
                    return;
                }
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", "OpticPak vision encode failed: " + eerr}}}}),
                                "application/json");
                return;
            }
            size_t total_img_toks = 0;
            bool any_borrowed = false, any_reentry = false, any_cached_bounce = false;
            for (const auto& ei : enc_imgs) {
                total_img_toks += ei.plan.num_img_tokens();
                any_borrowed = any_borrowed || ei.stats.used_borrowed_vram;
                any_reentry = any_reentry || ei.stats.reentry_applied;
                any_cached_bounce = any_cached_bounce || ei.stats.used_cached_pinned_bounce;
            }
            std::fprintf(stderr,
                "[opticpak] /v1/messages encoded %zu image(s) (gpu=%zu, lru_hit=%zu): %zu [IMG] tokens in %.1f ms "
                "(borrowed=%d, reentry=%d, cached_bounce=%d, 0 B perm VRAM)\n",
                enc_imgs.size(), gpu_enc, cache_hits, total_img_toks, total_enc_ms,
                any_borrowed ? 1 : 0, any_reentry ? 1 : 0, any_cached_bounce ? 1 : 0);
            std::fflush(stderr);
            try {
                eff_norm = Mistral5ChatEncoder::normalize_reasoning_effort(
                    copts.enable_thinking, copts.reasoning_effort, rc_snap->default_effort);
                eff_res = resolve_effort_for_request(
                    render_o_msgs, prompt_tools, copts, anth_max_tokens, eff_norm, rc_snap.get(),
                    effort_mode_override, &anth_vis.sentinel_prefix, &enc_imgs, anth_persistent);
                if (anth_rrc_msgs && !cc_info.has_any && !tc_spec.forces_tool())
                    anth_rrc_msgs->render.prepare(turn_anchor_ring_, tok_, anth_rrc_msgs->messages,
                        prompt_tools, copts, req.get_header_value("X-MegaSlot-Session"), true);
                if (cc_info.has_any) {
                    std::vector<int> msg_ends;
                    int tools_end = 0;
                    render_vision_prompt_and_overrides(
                        chat_, tok_, render_o_msgs, prompt_tools, copts,
                        anth_vis.sentinel_prefix, enc_imgs,
                        prompt_ids, anth_mm_table, &msg_ends, &tools_end);
                    cache_break_offsets = resolve_cache_control_offsets(
                        cc_info, msg_ends, tools_end, static_cast<int>(prompt_ids.size()));
                } else {
                    render_vision_prompt_and_overrides(
                        chat_, tok_, render_o_msgs, prompt_tools, copts,
                        anth_vis.sentinel_prefix, enc_imgs,
                        prompt_ids, anth_mm_table, nullptr, nullptr, anth_rrc_msgs ? &anth_rrc_msgs->render : nullptr);
                }
                if (tc_spec.forces_tool()) {
                    forced_prefix = build_mistral5_forced_prefix(tc_spec, tok_, forced_ids);
                    if (eff_res.effective_effort == "none") {
                        prompt_ids.insert(prompt_ids.end(), forced_ids.begin(), forced_ids.end());
                        forced_ids.clear();
                    }
                }
            } catch (const std::exception& e) {
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
                return;
            }
        } else {
            try {
                eff_norm = Mistral5ChatEncoder::normalize_reasoning_effort(
                    copts.enable_thinking, copts.reasoning_effort, rc_snap->default_effort);
                const auto* anth_msgs_in = anth_rrc_msgs ? &anth_rrc_msgs->messages : &eff_o_msgs;
                eff_res = resolve_effort_for_request(
                    *anth_msgs_in, prompt_tools, copts, anth_max_tokens, eff_norm, rc_snap.get(),
                    effort_mode_override, nullptr, nullptr, anth_persistent);
                if (anth_rrc_msgs && !cc_info.has_any && !tc_spec.forces_tool())
                    anth_rrc_msgs->render.prepare(turn_anchor_ring_, tok_, anth_rrc_msgs->messages,
                        prompt_tools, copts, req.get_header_value("X-MegaSlot-Session"), false);
                if (cc_info.has_any) {
                    std::vector<int> msg_ends;
                    int tools_end = 0;
                    prompt_ids = chat_.render_tokens_with_boundaries(*anth_msgs_in, prompt_tools, copts, &msg_ends, &tools_end);
                    cache_break_offsets = resolve_cache_control_offsets(
                        cc_info, msg_ends, tools_end, static_cast<int>(prompt_ids.size()));
                } else {
                    prompt_ids = anth_rrc_msgs
                        ? anth_rrc_msgs->render.render(chat_, *anth_msgs_in, prompt_tools, copts)
                        : chat_.render_tokens(*anth_msgs_in, prompt_tools, copts);
                }
                if (tc_spec.forces_tool()) {
                    forced_prefix = build_mistral5_forced_prefix(tc_spec, tok_, forced_ids);
                    if (eff_res.effective_effort == "none") {
                        prompt_ids.insert(prompt_ids.end(), forced_ids.begin(), forced_ids.end());
                        forced_ids.clear();
                    }
                }
            } catch (const std::exception& e) {
                err_count_.fetch_add(1);
                res.status = 400;
                res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
                return;
            }
        }
        const omni::OmniRenderMediaSummary omni_mm = omni::omni_last_render_media();   // Wave-56 Phase-A
        res.set_header("X-MegaSlot-Effort", eff_res.header_value);
        if (perf_audit_header_enabled_) {
            res.set_header("X-MegaSlot-Perf-Audit", build_perf_audit_report().header_value);
        }

        if (anth_rrc_msgs && anth_rrc_msgs->render.eligible) {
            const auto& hit = anth_rrc_msgs->render.hit;
            if (!hit.rewound) res.set_header("X-MegaSlot-Prefix-Rescue",
                hit.exact_continue ? "msg-continue" : "miss:" + hit.miss_reason.format_compact());
        }
        if (static_cast<int>(prompt_ids.size()) >= effective_max_ctx() - 2) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", "Prompt exceeds max_context"}}}}), "application/json");
            return;
        }

        const bool stream = body.value("stream", false);
        NemoChonkGenParams params;
        if (anth_mm_table && !anth_mm_table->empty()) {
            params.has_media = true;
            params.media_identity = omni::omni_request_media_identity(*anth_mm_table);
            params.mm_overrides = anth_mm_table;
        } else {
            params.has_media = omni_mm.has_media();                 // Wave-56 Phase-A
            params.media_identity = omni_mm.identity;
        }
        params.max_tokens = anth_max_tokens;
        params.temperature = json_float_or(body, "temperature", 0.0f);
        params.top_p = json_float_or(body, "top_p", 0.95f);
        params.min_p = json_float_or(body, "min_p", 0.0f);
        params.top_k = json_int_or(body, "top_k", 0);
        params.repetition_penalty = json_float_or(body, "repetition_penalty", 1.0f);
        params.presence_penalty = json_float_or(body, "presence_penalty", 0.0f);
        params.frequency_penalty = json_float_or(body, "frequency_penalty", 0.0f);
        params.stop_sequences = parse_stops(body, "stop_sequences");
        params.allow_parallel_tools = allow_parallel;
        const auto req_plan = resolve_request_effort_plan(eff_norm, eff_res.effective_effort);
        params.reasoning_effort = req_plan.requested_effort;
        params.effective_reasoning_effort = req_plan.effective_effort;
        params.session_id = req.get_header_value("X-MegaSlot-Session");
        const auto req_rc = rt_cfg_.load();
        params.start_in_think = req_plan.start_in_think;
        params.think_budget = (req_rc->think_budget > 0) ? req_rc->think_budget : -1;
        params.client_think_budget = resolve_anthropic_think_budget(body, 0);
        if (!anth_persistent && params.client_think_budget <= 0 && cfg_.think_budget_from_effort) {
            const std::string effort_key = copts.reasoning_effort.empty() ? eff_norm : copts.reasoning_effort;
            const int eb = effort_think_budget(effort_key, params.max_tokens);
            if (eb > 0) params.client_think_budget = eb;
        }
        if (eff_res.cap_think_budget > 0) {
            params.client_think_budget = (params.client_think_budget > 0)
                ? std::min(params.client_think_budget, eff_res.cap_think_budget)
                : eff_res.cap_think_budget;
        }
        params.forced_after_think = req_plan.start_in_think ? forced_ids : std::vector<int64_t>{};
        params.priority = parse_request_priority_headers(
            req.get_header_value("X-MegaSlot-Priority"),
            req.get_header_value("X-Nefon-Priority"),
            body, RequestPriority::Normal);
        params.cache_breakpoints = cache_break_offsets;
        params.response_format = std::move(rf_spec);
        params.nowait_bias = std::max(0.0f, json_float_or(body, "nowait_bias", req_rc->nowait_bias));
        params.think_close_ramp = std::max(0.0f, json_float_or(body, "think_close_ramp", cfg_.think_close_ramp));
        params.mtp_think_exit_prob = std::clamp(json_float_or(body, "mtp_think_exit_prob", cfg_.mtp_think_exit_prob), 0.0f, 1.0f);
        params.entropy_think_exit = std::clamp(json_float_or(body, "entropy_think_exit", cfg_.entropy_think_exit), 0.0f, 2.0f);
        params.think_exit_min_tokens = std::max(0, json_int_or(body, "think_exit_min_tokens", cfg_.think_exit_min_tokens));
        params.entropy_think_exit_steps = std::max(1, json_int_or(body, "entropy_think_exit_steps", cfg_.entropy_think_exit_steps));
        params.lora_adapter = req_lora_adapter;
        params.lora_phase_override = req_lora_phase;
        params.clm_scope_id = derive_workspace_clm_scope(
            body, req.get_header_value("X-MegaSlot-Workspace"), o_msgs);
        std::string persistent_err;
        if (!configure_persistent_params(body, anth_persistent, req_plan.effective_effort, params, persistent_err)) {
            err_count_.fetch_add(1);
            res.status = 400;
            res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", persistent_err}}}}), "application/json");
            return;
        }

        const size_t max_cc_bp = cache_break_offsets.empty()
            ? 0u
            : static_cast<size_t>(cache_break_offsets.back());
        const bool prefix_cache_on = engine_.prefix_cache_stats().enabled;

        uint64_t rng = parse_request_seed(body, rid * 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(std::time(nullptr)));
        const std::string msg_id = make_anthropic_msg_id(rid);
        const std::string model_out = body.value("model", cfg_.model_id);
        const bool tools_enabled = eff_tools.is_array() && !eff_tools.empty();
        const std::string forced_tool_name = (tc_spec.mode == ToolChoiceMode::Named) ? tc_spec.function_name : "";
        const std::string prefill_forced_prefix = (eff_res.effective_effort == "none") ? forced_prefix : std::string{};
        params.prefill_forced_prefix = prefill_forced_prefix;
        params.last_user_text = extract_last_user_message_text(o_msgs);
        parse_optional_tombstone_spans(body, engine_.dsa_tool_tombstone_enabled(), params.tombstone_spans);

        LiveSessionMonitor::BeginTurnInfo lt;
        lt.req_id = rid;
        lt.slot_id = 0;
        lt.session_id = LiveSessionMonitor::sanitize_session_id(params.session_id);
        lt.client = LiveSessionMonitor::detect_client_name(
            req.get_header_value("X-MegaSlot-Client"),
            req.get_header_value("User-Agent"),
            "/v1/messages");
        lt.endpoint = "/v1/messages";
        lt.model = model_out;
        lt.effort = eff_norm;
        lt.active_lora = (engine_.per_row_lora_enabled() || b4_mixed_resident_lora_enabled_)
            ? req_lora_adapter
            : (req_lora_adapter.empty() ? engine_.active_runtime_lora_name() : req_lora_adapter);
        lt.prompt_preview = LiveSessionMonitor::extract_prompt_preview(o_msgs);
        lt.incoming_tools = LiveSessionMonitor::extract_incoming_tools(render_o_msgs);
        lt.prompt_tokens = prompt_ids.size();
        lt.is_linear_followup = (o_msgs.is_array() && o_msgs.size() >= 2);
        lt.starts_in_think = (eff_res.effective_effort != "none");
        const uint64_t live_turn_seq = live_monitor_.begin_turn(lt);

        const bool disable_nonstream_cancel = []() {
            const char* v = hf::env::get("NEFON_DISABLE_NONSTREAM_CANCEL");
            return v && (std::string(v) == "1" || std::string(v) == "true");
        }();
        auto nonstream_cancel = [&req, disable_nonstream_cancel]() -> bool {
            return !disable_nonstream_cancel && req.is_connection_closed && req.is_connection_closed();
        };

        if (!stream) {
            LiveSessionMonitor::TurnGuard route_guard(&live_monitor_, live_turn_seq, "cancelled");
            NemoChonkGenResult gres;
            try {
                gres = run_generation(rid, prompt_ids, params, eff_tools, forced_tool_name, rng,
                                      nullptr, true, false, nonstream_cancel, nullptr, live_turn_seq,
                                      req_rc, lt.client);
            } catch (const std::exception& e) {
                err_count_.fetch_add(1);
                route_guard.dismiss();
                live_monitor_.finish_turn(live_turn_seq, "error", 0.0, 0.0, 0, 0, 0, 0);
                res.status = 500;
                res.set_content(safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "api_error"}, {"message", e.what()}}}}), "application/json");
                return;
            } catch (...) {
                err_count_.fetch_add(1);
                route_guard.dismiss();
                live_monitor_.finish_turn(live_turn_seq, "error", 0.0, 0.0, 0, 0, 0, 0);
                res.status = 500;
                res.set_content("{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"Internal server error\"}}", "application/json");
                return;
            }
            if (gres.preempted) {
                route_guard.dismiss();
                (void)live_monitor_.finish_turn_if_active(live_turn_seq, "preempted");
                res.status = 503;
                res.set_content("{\"error\":\"preempted_by_higher_priority\"}",
                                "application/json");
                return;
            }
            if (gres.aborted) {
                route_guard.dismiss();
                (void)live_monitor_.finish_turn_if_active(live_turn_seq, "cancelled");
                res.status = 503;
                res.set_content("{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Request cancelled or server shutting down\"}}",
                                "application/json");
                return;
            }
            std::string full_raw = Mistral5StreamParser::decode_tokens_with_think_guard(
                tok_, gres.gen_ids, prefill_forced_prefix);
            if (!gres.matched_stop_sequence.empty()) {
                const size_t p = full_raw.find(gres.matched_stop_sequence);
                if (p != std::string::npos) full_raw.resize(p);
            }

            std::string reasoning;
            std::string clean_content;
            nlohmann::json parsed_calls;
            const bool clean_eos = (gres.finish_reason == "stop" &&
                                    gres.matched_stop_sequence.empty() &&
                                    !gres.tool_flood_stopped &&
                                    gres.loop_stop_reason.empty() &&
                                    !gres.console_aborted);
            parse_mistral5_non_stream(
                full_raw, tools_enabled && !gres.console_aborted, allow_parallel, eff_tools,
                "toolu_" + std::to_string(rid) + "_",
                reasoning, clean_content, parsed_calls, clean_eos);
            if (gres.console_aborted) {
                parsed_calls = nlohmann::json::array();
                clean_content += "\n[Stopped from MegaSlot console]";
            }

            if (parsed_calls.is_array()) {
                for (const auto& tc : parsed_calls) {
                    if (tc.contains("function") && tc["function"].is_object()) {
                        live_monitor_.record_tool_call(
                            live_turn_seq,
                            tc["function"].value("name", ""),
                            tc["function"].value("arguments", ""));
                    }
                }
            }

            nlohmann::json blocks = nlohmann::json::array();
            if (!reasoning.empty()) {
                blocks.push_back({{"type", "thinking"}, {"thinking", reasoning}});
            }
            if (!clean_content.empty()) {
                blocks.push_back({{"type", "text"}, {"text", clean_content}});
            }
            const size_t emitted_tool_blocks =
                append_anthropic_tool_use_blocks(parsed_calls, blocks);
            const bool has_tools = (emitted_tool_blocks > 0);
            if (blocks.empty()) {
                blocks.push_back({{"type", "text"}, {"text", ""}});
            }
            const std::string stop_reason = gres.console_aborted
                ? "end_turn"
                : (has_tools ? "tool_use" : (gres.finish_reason == "length" ? "max_tokens" : "end_turn"));
            record_tool_wait_finish(rid, stop_reason);
            live_monitor_.finish_turn(
                live_turn_seq, gres.console_aborted ? "console_abort" : stop_reason, gres.prefill_ms, gres.decode_ms,
                gres.gen_ids.size(), static_cast<size_t>(std::max(0, gres.reasoning_tokens)),
                static_cast<size_t>(gres.spec_verified), static_cast<size_t>(gres.spec_accepted),
                gres.clm_hit_pct,
                reasoning, clean_content);

            const AnthropicUsage usage = compute_anthropic_usage(
                prompt_ids.size(), gres.prefix_hit, gres.gen_ids.size(),
                cc_info.has_any, max_cc_bp, prefix_cache_on);

            nlohmann::json resp = {
                {"id", msg_id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model_out},
                {"content", std::move(blocks)},
                {"stop_reason", stop_reason},
                {"stop_sequence", gres.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gres.matched_stop_sequence)},
                {"usage", usage.to_json()}
            };
            if (anth_rrc_msgs && !gres.console_aborted && !gres.aborted) {
                anth_rrc_msgs->finish(reasoning_restore_cache_, turn_anchor_ring_, reasoning_restore_path_,
                    prompt_ids, gres.actual_reused_tokens, clean_content, parsed_calls, reasoning, &res);
            }
            set_prefix_hit_headers(res, prompt_ids.size(), gres.prefix_hit);
            set_cache_breakpoint_header(res, cache_break_offsets);
            res.set_content(safe_json_dump(resp), "application/json");
            return;
        }

        // Anthropic Streaming SSE
        set_cache_breakpoint_header(res, cache_break_offsets);
        auto stream_turn_guard = std::make_shared<LiveSessionMonitor::TurnGuard>(
            &live_monitor_, live_turn_seq, "cancelled");
        const bool disable_sse_ka = []() {
            const char* v = hf::env::get("NEFON_DISABLE_SSE_KEEPALIVE");
            return v && (std::string(v) == "1" || std::string(v) == "true");
        }();
        const int sse_queue_ka_s = resolve_sse_queue_keepalive_s_from_env();
        res.set_chunked_content_provider(
            "text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) mutable -> bool {
                (void)generation_guard; // Retain through deferred SSE delivery and disconnect.
                try {
                    auto send_ev = [&](const char* ev, const nlohmann::json& data) -> bool {
                        std::string s = std::string("event: ") + ev + "\ndata: " + safe_json_dump(data) + "\n\n";
                        return sink.write(s.data(), s.size());
                    };

                    bool msg_started = false;
                    AnthropicUsage start_usage{};
                    auto ensure_message_start = [&](size_t prefix_hit_val) -> bool {
                        if (msg_started) return true;
                        msg_started = true;
                        start_usage = compute_anthropic_usage(
                            prompt_ids.size(), prefix_hit_val, 0,
                            cc_info.has_any, max_cc_bp, prefix_cache_on);
                        return send_ev("message_start", {
                            {"type", "message_start"},
                            {"message", {
                                {"id", msg_id}, {"type", "message"}, {"role", "assistant"},
                                {"model", model_out}, {"content", nlohmann::json::array()},
                                {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                {"usage", start_usage.to_json()}
                            }}
                        });
                    };

                    int block_idx = 0;
                    int open_type = 0; // 0=none, 1=thinking, 2=text
                    SseKeepAlive keepalive(LiveTelemetry::now_ms());
                    SseQueueKeepAlive queue_ka(
                        LiveTelemetry::now_ms(),
                        static_cast<int64_t>(sse_queue_ka_s) * 1000,
                        !disable_sse_ka && sse_queue_ka_s > 0);
                    auto close_open = [&]() {
                        if (open_type != 0) {
                            (void)send_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx++}});
                            open_type = 0;
                        }
                    };
                    std::string restored_thinking, restored_text;
                    nlohmann::json restored_calls = nlohmann::json::array();
                    auto emit_thinking = [&](const std::string& s) {
                        if (s.empty()) return;
                        if (anth_rrc_msgs) restored_thinking += s;
                        if (open_type != 1) {
                            close_open();
                            (void)send_ev("content_block_start", {
                                {"type", "content_block_start"}, {"index", block_idx},
                                {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                            });
                            open_type = 1;
                        }
                        (void)send_ev("content_block_delta", {
                            {"type", "content_block_delta"}, {"index", block_idx},
                            {"delta", {{"type", "thinking_delta"}, {"thinking", s}}}
                        });
                        keepalive.mark_emitted(LiveTelemetry::now_ms());
                    };
                    auto emit_text = [&](const std::string& s) {
                        if (s.empty()) return;
                        if (anth_rrc_msgs) restored_text += s;
                        if (open_type != 2) {
                            close_open();
                            (void)send_ev("content_block_start", {
                                {"type", "content_block_start"}, {"index", block_idx},
                                {"content_block", {{"type", "text"}, {"text", ""}}}
                            });
                            open_type = 2;
                        }
                        (void)send_ev("content_block_delta", {
                            {"type", "content_block_delta"}, {"index", block_idx},
                            {"delta", {{"type", "text_delta"}, {"text", s}}}
                        });
                        keepalive.mark_emitted(LiveTelemetry::now_ms());
                    };
                    bool any_tool = false;
                    auto emit_tool = [&](const nlohmann::json& tc) {
                        any_tool = true;
                        if (anth_rrc_msgs) restored_calls.push_back(tc);
                        close_open();
                        const int idx = block_idx++;
                        const std::string args = tc["function"].value("arguments", "{}");
                        live_monitor_.record_tool_call(
                            live_turn_seq, tc["function"].value("name", ""), args);
                        (void)send_ev("content_block_start", {
                            {"type", "content_block_start"}, {"index", idx},
                            {"content_block", {
                                {"type", "tool_use"},
                                {"id", tc.value("id", "toolu_1")},
                                {"name", tc["function"].value("name", "")},
                                {"input", nlohmann::json::object()}
                            }}
                        });
                        (void)send_ev("content_block_delta", {
                            {"type", "content_block_delta"}, {"index", idx},
                            {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}
                        });
                        (void)send_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", idx}});
                        keepalive.mark_emitted(LiveTelemetry::now_ms());
                    };

                    Mistral5StreamParser sp(false);
                    Mistral5ToolCallStreamParser tc_parser(
                        eff_tools, "toolu_" + std::to_string(rid) + "_",
                        tools_enabled, allow_parallel ? 0 : 1);
                    StreamingStopWindow stop_win(params.stop_sequences);
                    bool stop_cut = false;

                    auto emit_parser_deltas = [&](const std::string& rd, const std::string& cd) -> bool {
                        emit_thinking(rd);
                        if (!cd.empty()) {
                            std::string safe_cd;
                            if (stop_win.feed(cd, safe_cd)) stop_cut = true;
                            if (!safe_cd.empty()) tc_parser.feed(safe_cd, emit_text, emit_tool);
                        }
                        if (keepalive.due(LiveTelemetry::now_ms(), tc_parser.is_buffering())) {
                            const char* ping = SseKeepAlive::anthropic_ping_frame();
                            if (!sink.write(ping, std::char_traits<char>::length(ping))) return false;
                            keepalive.mark_emitted(LiveTelemetry::now_ms());
                        }
                        return true;
                    };
                    auto handle_piece = [&](const std::string& piece) -> bool {
                        if (piece.empty() || stop_cut) return true;
                        auto [rd, cd] = sp.feed(piece);
                        return emit_parser_deltas(rd, cd);
                    };

                    Utf8StreamDecoder utf8;
                    auto gres = run_generation(
                        rid, prompt_ids, params, eff_tools, forced_tool_name, rng,
                        [&](int64_t tok_id) -> bool {
                            queue_ka.mark_started();
                            if (!sink.is_writable()) return false;
                            if (tok_.think_close_id() >= 0 && tok_id == tok_.think_close_id()) {
                                const std::string rem = utf8.flush();
                                if (!rem.empty() && !handle_piece(rem)) return false;
                                if (!stop_cut) {
                                    auto [rd, cd] = sp.feed_token(tok_id, tok_);
                                    if (!emit_parser_deltas(rd, cd)) return false;
                                }
                                return sink.is_writable();
                            }
                            const std::string piece = utf8.push(tok_.decode_one(tok_id, /*skip_special_tokens=*/false));
                            if (!handle_piece(piece)) return false;
                            return sink.is_writable();
                        },
                        true, true,
                        [&]() -> bool {
                            if (msg_started) return !sink.is_writable();
                            const int64_t now_ms = LiveTelemetry::now_ms();
                            const bool alive = queue_ka.poll(
                                now_ms,
                                [&]() { return sink.is_writable(); },
                                [&](const char* d, size_t n) {
                                    if (!sink.write(d, n)) return false;
                                    keepalive.mark_emitted(now_ms);
                                    return true;
                                });
                            return !alive;
                        },
                        [&](size_t phit) -> bool {
                            queue_ka.mark_started();
                            if (!ensure_message_start(phit)) return false;
                            if (!prefill_forced_prefix.empty()) {
                                return handle_piece(prefill_forced_prefix);
                            }
                            return true;
                        },
                        live_turn_seq,
                        req_rc,
                        lt.client);

                    if (gres.preempted) {
                        stream_turn_guard->set_reason("preempted");
                        (void)live_monitor_.finish_turn_if_active(live_turn_seq, "preempted");
                        if (sink.is_writable()) {
                            static constexpr const char kPreempt[] =
                                "event: error\ndata: {\"error\":\"preempted_by_higher_priority\"}\n\n"
                                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                            (void)sink.write(kPreempt, sizeof(kPreempt) - 1);
                        }
                        sink.done();
                        return false;
                    }
                    if (!msg_started) {
                        if (!ensure_message_start(gres.prefix_hit)) {
                            sink.done();
                            return false;
                        }
                    }

                    const std::string rem_u8 = utf8.flush();
                    if (!rem_u8.empty()) (void)handle_piece(rem_u8);
                    auto [rf, cf] = sp.finish();
                    emit_thinking(rf);
                    if (gres.console_aborted) {
                        tc_parser.discard_pending();
                        if (!cf.empty()) emit_text(cf);
                        emit_text("\n[Stopped from MegaSlot console]");
                    } else {
                        if (!cf.empty() && !stop_cut) {
                            std::string safe_cf;
                            if (stop_win.feed(cf, safe_cf)) stop_cut = true;
                            if (!safe_cf.empty()) tc_parser.feed(safe_cf, emit_text, emit_tool);
                        }
                        if (!stop_cut) {
                            const std::string rem_stop = stop_win.flush();
                            if (!rem_stop.empty()) tc_parser.feed(rem_stop, emit_text, emit_tool);
                        }
                        const bool clean_eos = (gres.finish_reason == "stop" &&
                                                gres.matched_stop_sequence.empty() &&
                                                !gres.tool_flood_stopped &&
                                                gres.loop_stop_reason.empty() &&
                                                !stop_cut);
                        tc_parser.finish(emit_text, emit_tool, clean_eos);
                    }
                    close_open();

                    const std::string stop_reason = gres.console_aborted
                        ? "end_turn"
                        : (any_tool ? "tool_use" : (gres.finish_reason == "length" ? "max_tokens" : "end_turn"));
                    record_tool_wait_finish(rid, stop_reason);
                    if (anth_rrc_msgs && !gres.console_aborted && !gres.aborted) {
                        anth_rrc_msgs->finish(reasoning_restore_cache_, turn_anchor_ring_, reasoning_restore_path_,
                            prompt_ids, gres.actual_reused_tokens, restored_text, restored_calls, restored_thinking, nullptr);
                    }
                    const AnthropicUsage final_usage = compute_anthropic_usage(
                        prompt_ids.size(), gres.prefix_hit, gres.gen_ids.size(),
                        cc_info.has_any, max_cc_bp, prefix_cache_on);
                    (void)send_ev("message_delta", {
                        {"type", "message_delta"},
                        {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", gres.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gres.matched_stop_sequence)}}},
                        {"usage", final_usage.to_json()}
                    });
                    (void)send_ev("message_stop", {{"type", "message_stop"}});
                    sink.done();
                    return true;
                } catch (const NemoChonkCancelled&) {
                    cancelled_.fetch_add(1);
                    zero_output_.fetch_add(1);
                    stream_turn_guard->set_reason("cancelled");
                    (void)live_monitor_.finish_turn_if_active(live_turn_seq, "cancelled");
                    if (sink.is_writable()) {
                        static constexpr const char kStop[] = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                        (void)sink.write(kStop, sizeof(kStop) - 1);
                    }
                    sink.done();
                    return false;
                } catch (const std::exception& e) {
                    err_count_.fetch_add(1);
                    stream_turn_guard->set_reason("error");
                    (void)live_monitor_.finish_turn_if_active(live_turn_seq, "error");
                    std::fprintf(stderr, "[NemoChonkServer] /v1/messages stream error (rid=%llu): %s\n",
                                 static_cast<unsigned long long>(rid), e.what());
                    std::fflush(stderr);
                    if (sink.is_writable()) {
                        const std::string err_sse =
                            "event: error\ndata: " + safe_json_dump(nlohmann::json{{"type", "error"}, {"error", {{"type", "api_error"}, {"message", e.what()}}}}) +
                            "\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                        (void)sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                    return false;
                } catch (...) {
                    err_count_.fetch_add(1);
                    stream_turn_guard->set_reason("error");
                    (void)live_monitor_.finish_turn_if_active(live_turn_seq, "error");
                    std::fprintf(stderr, "[NemoChonkServer] /v1/messages stream unknown error (rid=%llu)\n",
                                 static_cast<unsigned long long>(rid));
                    std::fflush(stderr);
                    if (sink.is_writable()) {
                        static constexpr const char kErr[] =
                            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"Internal server error\"}}\n\n"
                            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                        (void)sink.write(kErr, sizeof(kErr) - 1);
                    }
                    sink.done();
                    return false;
                }
            });
    });

    // Wave-120 Track C: 5L Repo-KV Slab live routes, registered last so every generation route
    // above is untouched. GET /api/repo_kv_slab_5l/status + POST .../{mount,acquire,release,
    // tombstone,compact}; every forwarded method goes through the bridge so a wrong method is
    // the bridge's 405. Unknown paths never reach here (httplib 404). Default OFF.
    {
        auto slab5l_handler = [&repo_kv_slab_5l_bridge](const httplib::Request& req, httplib::Response& res) {
            const bool ours = slab5l_http::serve_into(
                repo_kv_slab_5l_bridge, req.method, req.path, req.body,
                [&](int status) { res.status = static_cast<int>(status); },
                [&](std::string body, const char* content_type) { res.set_content(std::move(body), content_type); });
            if (!ours) res.status = 404;
        };
        for (size_t i = 0u; i < slab5l_http::kRouteCount; ++i) {
            const std::string path = slab5l_http::route_path(i);
            svr.Get(path, slab5l_handler);
            svr.Post(path, slab5l_handler);
            svr.Put(path, slab5l_handler);
            svr.Delete(path, slab5l_handler);
            svr.Patch(path, slab5l_handler);
        }
        // Wave-123 B: seventh route. Holds the turn gate like every other engine user, so it queues
        // behind a running generation and later requests queue behind it.
        auto slab5l_ingest = [this, &repo_kv_slab_5l_bridge](const httplib::Request& req, httplib::Response& res) {
            namespace r5 = hf::nemochonk::repo_kv_slab_5l;
            const auto cancelled = [&]() {
                return stop_requested_.load(std::memory_order_relaxed) ||
                       (req.is_connection_closed && req.is_connection_closed());
            };
            const auto run = [&](const r5::RepoSlab5LMeta& meta, std::span<const int32_t> tokens) {
                r5::IngestResult r;
                r.generation = meta.generation;
                idle_gap::IdleGapScheduler::RequestGuard idle_gap_guard(idle_gap_scheduler_);
                PriorityTurnGate::Lease lease = turn_gate_.acquire(
                    RequestPriority::Normal, cancelled, 25, /*allow_after_stop=*/false, /*preempt_flag=*/nullptr,
                    static_cast<uint32_t>(tokens.size()));
                if (!lease) {
                    r.error = r5::IngestError::Cancelled;
                    return r;
                }
                BusyGuard busy(busy_);
                (void)cudaSetDevice(cfg_.device_id);
                AtomicToolPinLeaseGuard tool_pin_guard(engine_);
                ToolTombstoneLeaseGuard tool_tombstone_guard(engine_);
                live_exact_clear();
                // Park under the session's own adapter before switching to the server default.
                if (engine_.current_seq_len() > 0 && !engine_.in_guest_mode()) {
                    const int parked = engine_.park_current_session();
                    if (parked >= 0) engine_.set_pending_hot_resume_slot(parked);
                    engine_.reset_sequence();
                }
                if (!engine_.set_active_runtime_lora(pinned_lora()))
                    throw std::runtime_error("repo ingest: pinned runtime LoRA is not loaded");
                engine_.set_lora_expect_think(false);
                return engine_.ingest_repo_kv_slab_5l(meta, tokens, tok_.bos_token_id(), cancelled);
            };
            const auto out = slab5l_http::serve_ingest(
                repo_kv_slab_5l_bridge, req.method, req.body, tok_.bos_token_id(), engine_.config().vocab_size,
                [&](std::string_view text) { return tok_.encode(text, /*add_bos=*/false, /*add_eos=*/false); }, run);
            res.status = out.status;
            res.set_content(out.body, out.content_type);
        };
        const std::string slab5l_ingest_path(slab5l_http::kIngestPath);
        svr.Get(slab5l_ingest_path, slab5l_ingest);
        svr.Post(slab5l_ingest_path, slab5l_ingest);
        svr.Put(slab5l_ingest_path, slab5l_ingest);
        svr.Delete(slab5l_ingest_path, slab5l_ingest);
        svr.Patch(slab5l_ingest_path, slab5l_ingest);
        if (repo_kv_slab_5l_wiring.enabled) {
            std::fprintf(stderr, "[NemoChonkServer] repo_kv_slab_5l HTTP control plane ON (7 routes, default_repo_tokens=%llu)\n",
                         static_cast<unsigned long long>(repo_kv_slab_5l_wiring.default_repo_tokens));
        } else {
            std::fprintf(stderr, "[NemoChonkServer] repo_kv_slab_5l HTTP control plane OFF (routes answer 200 {\"enabled\":false})\n");
        }
        std::fflush(stderr);
    }

    std::printf("[NemoChonkServer] Listening on http://%s:%d (model=%s, max_ctx=%d, mtp=%s)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str(), effective_max_ctx(),
                engine_.has_mtp() ? "on" : "off");
    std::fflush(stdout);
    start_opticpak_warmup();
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_.store(nullptr, std::memory_order_release);
    stop_opticpak_warmup();
    gpu_telemetry_.stop();
    live_monitor_.notify_stop();
    // P2-9: Join autosave worker BEFORE final shutdown save so no race can occur.
    stop_clm_save_worker();
    if (clm_ && !cfg_.clm_path.empty() && !clm_save_disabled_) {
        auto lease = turn_gate_.acquire(RequestPriority::High, nullptr, 25, /*allow_after_stop=*/true);
        if (lease) {
            save_clm_tier1_on_shutdown();
        }
    }
}

} // namespace nemochonk
} // namespace hf
