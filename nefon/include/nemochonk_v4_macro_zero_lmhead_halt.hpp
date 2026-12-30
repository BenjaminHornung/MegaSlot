#pragma once
// ============================================================================
// Wave-93 Track 1 (W93-R2-A): Sound Post-Block-39 V4 3x2 Zero-LMHead Macro-Halt Cert
//
// Pure C++20 host/device helper header (zero GPU SDK dependencies when compiled on CPU).
//
// Why post-Block-39 on V4 3x2 (and NOT mid-network ps=0..7 on V4 3x1):
//   - Pass-1 M854/M654/output.weight ALREADY computed exact full-vocab logits z^(r=1)
//     over all V = 147,456 tokens (0 extra matmuls, 0 OOV blind spot, 0 DH16 quant error,
//     0 mid-network Jacobian gap).
//   - Given top-1 (id1, z1) and top-2 (id2, z2) across all non-banned tokens, exact row-norm
//     bound R_pair(id1) = ||w_{id1}||_2 + max_{j != id1} ||w_j||_2 (or 2 * R_max in scalar
//     fallback mode when row_l2_fp32 is absent), and calibrated upper bound delta_h_max > 0
//     on ||h_39^(r=2) - h_39^(r=1)||_2:
//         argmax_v <w_v, h_39^(r=2)> == id1   if   (z1 - z2) > R_pair(id1) * delta_h_max.
//   - Note: delta_h_max is an explicit calibration parameter (fail-closed 0.0 -> never skips).
//   - Note: at M > 1, the separate r=2 macro graph is skipped on host/stream iff ALL M rows
//     have row_mask[m] == 0 (0 empty-kernel barriers).
// ============================================================================

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifndef NEFON_V4_ZLH_HD
#if defined(__HIPCC__) || defined(__CUDACC__)
#define NEFON_V4_ZLH_HD __host__ __device__
#else
#define NEFON_V4_ZLH_HD
#endif
#endif

namespace hf::nemochonk::v4_macro_zlh {

inline constexpr float kDefaultScalarRMax = 1.69701612f;  // Core v7.5-S exl3_output directed-upward R_max
inline constexpr uint32_t kDefaultVocabSize = 147456u;
inline constexpr uint32_t kDefaultHiddenDim = 3072u;
inline constexpr float kMaxDeltaH = 20.0f;
inline constexpr size_t kMaxSafetensorsHeaderBytes = 64ULL << 20;  // 64 MiB hard cap

struct ZeroLmHeadNormsHost {
    std::string schema_version;
    std::string source_kind;
    uint32_t vocab_size = 0;
    uint32_t hidden_dim = 0;
    float r_max = 0.0f;
    float r_max2 = 0.0f;
    int32_t r_max_id = -1;
    float r_center_max = 0.0f;
    float meta_r_max = 0.0f;
    bool has_meta_r_max = false;
    bool has_centered_norms = false;
    bool has_mean_row = false;
    std::vector<float> row_l2_fp32;
    std::vector<float> centered_row_l2_fp32;
    std::vector<float> mean_row_fp32;

    bool valid() const noexcept {
        return vocab_size >= 2u &&
               row_l2_fp32.size() == static_cast<size_t>(vocab_size) &&
               std::isfinite(r_max) && r_max > 0.0f &&
               std::isfinite(r_max2) && r_max2 >= 0.0f && r_max2 <= r_max &&
               r_max_id >= 0 && static_cast<uint32_t>(r_max_id) < vocab_size;
    }
};

struct Top2Result {
    int32_t id1 = -1;
    int32_t id2 = -1;
    float z1 = std::numeric_limits<float>::quiet_NaN();
    float z2 = std::numeric_limits<float>::quiet_NaN();
    bool valid = false;
};

struct TighteningStats {
    double scalar_2rmax = 0.0;
    double min_r_pair = 0.0;
    double p50_r_pair = 0.0;
    double p95_r_pair = 0.0;
    double max_r_pair = 0.0;
    double mean_r_pair = 0.0;
    double median_tightening_pct = 0.0;
    double mean_tightening_pct = 0.0;
    double max_id_tightening_pct = 0.0;
};

struct MacroZlhStepInput {
    bool active = false;
    bool step_v4_macro_r2 = false;
    float macro_tau = 0.0f;
    bool skip_p1_lmhead = false;
    bool sampled_commit_any = false;
    bool return_logits = false;
    bool caller_needs_logits = false;
    bool dola_active = false;
    bool rwf_verify_active = false;
    bool audit_enabled = false;
    bool has_logits_buf = false;
    bool has_row_mask = false;
    bool has_escalate_flag = false;
    int vocab_size = 0;
    int M = 0;
};

NEFON_V4_ZLH_HD inline bool zlh_isfinite(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

NEFON_V4_ZLH_HD inline bool zlh_isfinite_d(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

NEFON_V4_ZLH_HD inline bool zlh_isnan(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return isnan(x);
#else
    return std::isnan(x);
#endif
}

inline bool parse_delta_h_strict(const char* raw, float& out, std::string* err = nullptr) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        out = 0.0f;
        return true;
    }
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || *end != '\0' || errno == ERANGE ||
        !std::isfinite(v) || v < 0.0f || v > kMaxDeltaH) {
        if (err) {
            *err = std::string("invalid NEFON_V4_MACRO_ZERO_LMHEAD_DELTA_H='") + raw +
                   "' (expected finite float in [0.0, 20.0])";
        }
        return false;
    }
    out = (v == 0.0f) ? 0.0f : v;
    return true;
}

constexpr bool macro_zero_lmhead_halt_step_eligible(const MacroZlhStepInput& in) noexcept {
    return in.active &&
           in.step_v4_macro_r2 &&
           (in.macro_tau > 0.0f) &&
           !in.skip_p1_lmhead &&
           !in.sampled_commit_any &&
           !in.return_logits &&
           !in.caller_needs_logits &&
           !in.dola_active &&
           !in.rwf_verify_active &&
           !in.audit_enabled &&
           in.has_logits_buf &&
           in.has_row_mask &&
           in.has_escalate_flag &&
           (in.vocab_size >= 2) &&
           (in.M >= 1);
}

// Exact upper bound on ||w_{id1} - w_j||_2 over all j != id1 (in FP64 for zero rounding drift):
//   - With per-row table: ||w_{id1}||_2 + max_{j != id1} ||w_j||_2
//     (uses r_max2 when id1 == r_max_id, else r_max).
//   - Scalar fallback (row_l2_fp32 == nullptr): 2 * r_max.
// Returns +INFINITY on any invalid/non-finite/out-of-bounds/inconsistent input (fail-closed).
NEFON_V4_ZLH_HD inline double compute_r_pair_upper_f64(
    int32_t id1,
    const float* row_l2_fp32,
    uint32_t vocab_size,
    float r_max,
    float r_max2,
    int32_t r_max_id) noexcept
{
    if (!zlh_isfinite(r_max) || r_max <= 0.0f) {
        return static_cast<double>(INFINITY);
    }
    if (row_l2_fp32 == nullptr) {
        return 2.0 * static_cast<double>(r_max);
    }
    if (id1 < 0 || static_cast<uint32_t>(id1) >= vocab_size) {
        return static_cast<double>(INFINITY);
    }
    const float w1 = row_l2_fp32[id1];
    if (!zlh_isfinite(w1) || w1 < 0.0f || w1 > r_max) {
        return static_cast<double>(INFINITY);
    }
    const bool use_r_max2 =
        (id1 == r_max_id) && zlh_isfinite(r_max2) && (r_max2 >= 0.0f) && (r_max2 <= r_max);
    const float w_other = use_r_max2 ? r_max2 : r_max;
    return static_cast<double>(w1) + static_cast<double>(w_other);
}

NEFON_V4_ZLH_HD inline float compute_r_pair_upper(
    int32_t id1,
    const float* row_l2_fp32,
    uint32_t vocab_size,
    float r_max,
    float r_max2,
    int32_t r_max_id) noexcept
{
    const double d = compute_r_pair_upper_f64(id1, row_l2_fp32, vocab_size, r_max, r_max2, r_max_id);
    if (!zlh_isfinite_d(d) || d <= 0.0) return INFINITY;
    float f = static_cast<float>(d);
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    if (static_cast<double>(f) < d) f = std::nextafter(f, std::numeric_limits<float>::infinity());
#else
    if (static_cast<double>(f) < d) f = nextafterf(f, INFINITY);
#endif
    return f;
}

// Certified post-Block-39 argmax stability:
//   (z1 - z2) > R_pair(id1) * delta_h_max   (strict inequality, exact FP64 comparison).
// Fails closed on delta_h_max <= 0, NaN/Inf logits, ties (z1 == z2), invalid IDs, or bad norms.
NEFON_V4_ZLH_HD inline bool certify_top2_argmax_stable(
    int32_t id1, float z1,
    int32_t id2, float z2,
    const float* row_l2_fp32,
    uint32_t vocab_size,
    float r_max,
    float r_max2,
    int32_t r_max_id,
    float delta_h_max) noexcept
{
    if (vocab_size < 2u) return false;
    if (id1 < 0 || id2 < 0 || id1 == id2) return false;
    if (static_cast<uint32_t>(id1) >= vocab_size || static_cast<uint32_t>(id2) >= vocab_size) {
        return false;
    }
    if (!zlh_isfinite(z1) || !zlh_isfinite(z2)) return false;
    if (!zlh_isfinite(delta_h_max) || delta_h_max <= 0.0f) return false;

    const double margin = static_cast<double>(z1) - static_cast<double>(z2);
    if (!zlh_isfinite_d(margin) || !(margin > 0.0)) return false;

    const double r_pair =
        compute_r_pair_upper_f64(id1, row_l2_fp32, vocab_size, r_max, r_max2, r_max_id);
    if (!zlh_isfinite_d(r_pair) || !(r_pair > 0.0)) return false;

    const double bound = r_pair * static_cast<double>(delta_h_max);
    if (!zlh_isfinite_d(bound) || !(bound > 0.0)) return false;

    return margin > bound;
}

NEFON_V4_ZLH_HD inline void merge_top2_candidate(
    float& b1v, int32_t& b1i,
    float& b2v, int32_t& b2i,
    float cv, int32_t ci) noexcept
{
    if (ci < 0 || ci == b1i || ci == b2i) return;
    const bool better1 = (b1i < 0) || (cv > b1v) || (cv == b1v && ci < b1i);
    if (better1) {
        b2v = b1v;
        b2i = b1i;
        b1v = cv;
        b1i = ci;
    } else {
        const bool better2 = (b2i < 0) || (cv > b2v) || (cv == b2v && ci < b2i);
        if (better2) {
            b2v = cv;
            b2i = ci;
        }
    }
}

inline Top2Result find_top2_row_cpu(
    const float* logits,
    uint32_t vocab_size,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1) noexcept
{
    Top2Result out{};
    if (!logits || vocab_size < 2u || vocab_size > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return out;
    }
    float b1v = -std::numeric_limits<float>::infinity();
    float b2v = -std::numeric_limits<float>::infinity();
    int32_t b1i = -1;
    int32_t b2i = -1;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        const int32_t idx = static_cast<int32_t>(i);
        if (idx == banned_tok || idx == banned_tok2) continue;
        const float v = logits[i];
        if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) {
            return out;  // fail closed on any NaN / +Inf in the row
        }
        if (v == -std::numeric_limits<float>::infinity()) {
            continue;  // e.g. mask_reserved_logits_992_995
        }
        merge_top2_candidate(b1v, b1i, b2v, b2i, v, idx);
    }
    if (b1i < 0 || b2i < 0 || !std::isfinite(b1v) || !std::isfinite(b2v)) {
        return out;
    }
    out.id1 = b1i;
    out.id2 = b2i;
    out.z1 = b1v;
    out.z2 = b2v;
    out.valid = true;
    return out;
}

// Host reference mirroring v4_macro_zero_lmhead_halt_gate_kernel verbatim.
// Returns true iff r=2 macro replay is skipped (*escalate_flag == 0).
inline bool certify_batch_post_b39_cpu(
    const float* logits,
    uint32_t vocab_size,
    int M,
    int32_t banned_tok,
    int32_t banned_tok2,
    const float* row_l2_fp32,
    float r_max,
    float r_max2,
    int32_t r_max_id,
    float delta_h_max,
    uint8_t* row_mask,
    int32_t* escalate_flag,
    bool use_prev_mask = false) noexcept
{
    if (!escalate_flag) return false;
    if (!logits || !row_mask || M <= 0 || vocab_size < 2u) {
        *escalate_flag = 1;
        return false;
    }
    int any_esc = 0;
    for (int m = 0; m < M; ++m) {
        if (use_prev_mask && row_mask[m] == 0u) {
            continue;
        }
        const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(vocab_size);
        const Top2Result t2 = find_top2_row_cpu(row, vocab_size, banned_tok, banned_tok2);
        const bool cert = t2.valid && certify_top2_argmax_stable(
            t2.id1, t2.z1, t2.id2, t2.z2,
            row_l2_fp32, vocab_size, r_max, r_max2, r_max_id, delta_h_max);
        row_mask[m] = cert ? 0u : 1u;
        if (!cert) any_esc = 1;
    }
    *escalate_flag = any_esc;
    return (any_esc == 0);
}

inline TighteningStats compute_r_pair_tightening_stats(const ZeroLmHeadNormsHost& norms) {
    TighteningStats st{};
    if (!norms.valid()) return st;
    st.scalar_2rmax = 2.0 * static_cast<double>(norms.r_max);
    std::vector<double> rp;
    rp.reserve(norms.row_l2_fp32.size());
    double sum = 0.0;
    double mn = std::numeric_limits<double>::infinity();
    double mx = 0.0;
    for (uint32_t i = 0; i < norms.vocab_size; ++i) {
        const double r = compute_r_pair_upper_f64(
            static_cast<int32_t>(i), norms.row_l2_fp32.data(), norms.vocab_size,
            norms.r_max, norms.r_max2, norms.r_max_id);
        rp.push_back(r);
        sum += r;
        if (r < mn) mn = r;
        if (r > mx) mx = r;
    }
    std::sort(rp.begin(), rp.end());
    st.min_r_pair = mn;
    st.p50_r_pair = rp[rp.size() / 2u];
    st.p95_r_pair = rp[(rp.size() * 95u) / 100u];
    st.max_r_pair = mx;
    st.mean_r_pair = sum / static_cast<double>(rp.size());
    if (st.scalar_2rmax > 0.0) {
        st.median_tightening_pct = 100.0 * (1.0 - st.p50_r_pair / st.scalar_2rmax);
        st.mean_tightening_pct = 100.0 * (1.0 - st.mean_r_pair / st.scalar_2rmax);
        const double r_at_max = compute_r_pair_upper_f64(
            norms.r_max_id, norms.row_l2_fp32.data(), norms.vocab_size,
            norms.r_max, norms.r_max2, norms.r_max_id);
        st.max_id_tightening_pct = 100.0 * (1.0 - r_at_max / st.scalar_2rmax);
    }
    return st;
}

namespace detail {

struct StTensorDesc {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
    bool has_dtype = false;
    bool has_shape = false;
    bool has_offsets = false;
};

struct JsonCursor {
    const char* s = nullptr;
    size_t n = 0;
    size_t p = 0;

    void skip_ws() noexcept {
        while (p < n) {
            const unsigned char c = static_cast<unsigned char>(s[p]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p;
            else break;
        }
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p < n && s[p] == ch) {
            ++p;
            return true;
        }
        return false;
    }

    static int hex_val(char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= n || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < n) {
            const unsigned char c = static_cast<unsigned char>(s[p++]);
            if (c == '"') return true;
            if (c < 0x20u) return false;
            if (c == '\\') {
                if (p >= n) return false;
                const char e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4u > n) return false;
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const int hv = hex_val(s[p++]);
                            if (hv < 0) return false;
                            cp = (cp << 4) | static_cast<uint32_t>(hv);
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) noexcept {
        skip_ws();
        if (p >= n || s[p] < '0' || s[p] > '9') return false;
        const size_t start = p;
        if (s[p] == '0' && p + 1u < n && s[p + 1u] >= '0' && s[p + 1u] <= '9') {
            return false;
        }
        uint64_t val = 0;
        while (p < n && s[p] >= '0' && s[p] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s[p++] - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
            val = val * 10u + d;
        }
        if (p == start) return false;
        out = val;
        return true;
    }

    bool parse_metadata(std::map<std::string, std::string>& meta) {
        if (!consume('{')) return false;
        if (consume('}')) return true;
        while (true) {
            std::string k, v;
            if (!parse_string(k)) return false;
            if (!consume(':')) return false;
            if (!parse_string(v)) return false;
            if (!meta.emplace(std::move(k), std::move(v)).second) return false;
            if (consume('}')) return true;
            if (!consume(',')) return false;
        }
    }

    bool parse_tensor_desc(StTensorDesc& desc) {
        if (!consume('{')) return false;
        if (consume('}')) return false;
        while (true) {
            std::string field;
            if (!parse_string(field)) return false;
            if (!consume(':')) return false;
            if (field == "dtype") {
                if (desc.has_dtype || !parse_string(desc.dtype)) return false;
                desc.has_dtype = true;
            } else if (field == "shape") {
                if (desc.has_shape || !consume('[')) return false;
                if (!consume(']')) {
                    while (true) {
                        uint64_t dim = 0;
                        if (!parse_u64(dim)) return false;
                        desc.shape.push_back(dim);
                        if (consume(']')) break;
                        if (!consume(',')) return false;
                    }
                }
                desc.has_shape = true;
            } else if (field == "data_offsets") {
                if (desc.has_offsets || !consume('[')) return false;
                if (!parse_u64(desc.begin) || !consume(',') || !parse_u64(desc.end) || !consume(']')) {
                    return false;
                }
                desc.has_offsets = true;
            } else {
                return false;
            }
            if (consume('}')) break;
            if (!consume(',')) return false;
        }
        return desc.has_dtype && desc.has_shape && desc.has_offsets;
    }

    bool parse_header(
        std::map<std::string, std::string>& meta,
        std::map<std::string, StTensorDesc>& tensors)
    {
        if (!consume('{')) return false;
        if (consume('}')) return false;
        bool has_meta = false;
        while (true) {
            std::string key;
            if (!parse_string(key)) return false;
            if (!consume(':')) return false;
            if (key == "__metadata__") {
                if (has_meta || !parse_metadata(meta)) return false;
                has_meta = true;
            } else {
                StTensorDesc desc{};
                if (!parse_tensor_desc(desc)) return false;
                if (!tensors.emplace(std::move(key), std::move(desc)).second) return false;
            }
            if (consume('}')) break;
            if (!consume(',')) return false;
        }
        skip_ws();
        return p == n;
    }
};

inline bool parse_u64_exact_str(const std::string& s, uint64_t& out) noexcept {
    if (s.empty() || s[0] < '0' || s[0] > '9') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_f32_exact_str(const std::string& s, float& out) noexcept {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool read_f32_tensor_checked(
    std::ifstream& f,
    uint64_t data_base,
    uint64_t data_bytes,
    const std::string& name,
    const StTensorDesc& d,
    uint64_t expected_elems,
    bool require_nonneg,
    std::vector<float>& out,
    std::string* err)
{
    if (d.dtype != "F32") {
        if (err) *err = "tensor '" + name + "' must have dtype F32 (got '" + d.dtype + "')";
        return false;
    }
    if (d.shape.size() != 1u) {
        if (err) *err = "tensor '" + name + "' must be 1D";
        return false;
    }
    const uint64_t n = d.shape[0];
    if (n == 0u || (expected_elems > 0u && n != expected_elems)) {
        if (err) *err = "tensor '" + name + "' shape mismatch";
        return false;
    }
    if (n > (std::numeric_limits<uint64_t>::max() / sizeof(float))) {
        if (err) *err = "tensor '" + name + "' byte-size overflow";
        return false;
    }
    const uint64_t want_bytes = n * sizeof(float);
    if (d.begin > d.end || d.end > data_bytes || (d.end - d.begin) != want_bytes) {
        if (err) *err = "tensor '" + name + "' invalid data_offsets";
        return false;
    }
    if (data_base > std::numeric_limits<uint64_t>::max() - d.begin) {
        if (err) *err = "tensor '" + name + "' file-offset overflow";
        return false;
    }
    const uint64_t abs_off = data_base + d.begin;
    if (abs_off > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        want_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        if (err) *err = "tensor '" + name + "' exceeds stream limit";
        return false;
    }
    out.resize(static_cast<size_t>(n));
    f.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
    if (!f) {
        if (err) *err = "seek failed reading '" + name + "'";
        return false;
    }
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(want_bytes));
    if (!f || static_cast<uint64_t>(f.gcount()) != want_bytes) {
        if (err) *err = "short read for '" + name + "'";
        return false;
    }
    for (uint64_t i = 0; i < n; ++i) {
        const float v = out[static_cast<size_t>(i)];
        if (!std::isfinite(v)) {
            if (err) *err = "tensor '" + name + "' contains non-finite value";
            return false;
        }
        if (require_nonneg && v < 0.0f) {
            if (err) *err = "tensor '" + name + "' contains negative norm";
            return false;
        }
    }
    return true;
}

}  // namespace detail

// Fail-closed safetensors loader for zero_lmhead_v4_norms.safetensors:
//   - Required: lm_head.row_l2_fp32 [vocab_size] F32 (>= 0, finite, max > 0)
//   - Optional: lm_head.centered_row_l2_fp32 [vocab_size] F32 (>= 0, finite)
//   - Optional: lm_head.mean_row_fp32 [hidden_dim] F32 (finite)
inline bool load_zero_lmhead_norms_safetensors(
    const std::string& path,
    ZeroLmHeadNormsHost& out,
    std::string* err = nullptr,
    uint32_t expected_vocab = 0u,
    uint32_t expected_dim = 0u)
{
    out = ZeroLmHeadNormsHost{};
    if (path.empty()) {
        if (err) *err = "empty norms path";
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "cannot open '" + path + "'";
        return false;
    }
    const std::streamoff end_pos = f.tellg();
    if (end_pos < 8) {
        if (err) *err = "file too small (< 8 B): '" + path + "'";
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);
    uint8_t len_buf[8] = {};
    f.read(reinterpret_cast<char*>(len_buf), 8);
    if (!f || f.gcount() != 8) {
        if (err) *err = "failed reading safetensors header length";
        return false;
    }
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) {
        header_len |= static_cast<uint64_t>(len_buf[i]) << (i * 8);
    }
    if (header_len == 0u || header_len > kMaxSafetensorsHeaderBytes || header_len > file_size - 8u) {
        if (err) *err = "invalid safetensors header length";
        return false;
    }
    std::string header(static_cast<size_t>(header_len), '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!f || static_cast<uint64_t>(f.gcount()) != header_len) {
        if (err) *err = "failed reading safetensors JSON header";
        return false;
    }

    std::map<std::string, std::string> meta;
    std::map<std::string, detail::StTensorDesc> tensors;
    detail::JsonCursor cur{header.data(), header.size(), 0u};
    if (!cur.parse_header(meta, tensors)) {
        if (err) *err = "malformed safetensors JSON header";
        return false;
    }

    const auto it_row = tensors.find("lm_head.row_l2_fp32");
    if (it_row == tensors.end()) {
        if (err) *err = "missing required tensor 'lm_head.row_l2_fp32'";
        return false;
    }
    if (it_row->second.shape.size() != 1u ||
        it_row->second.shape[0] < 2u ||
        it_row->second.shape[0] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        if (err) *err = "invalid vocab_size in 'lm_head.row_l2_fp32'";
        return false;
    }
    const uint32_t vocab_size = static_cast<uint32_t>(it_row->second.shape[0]);
    if (expected_vocab > 0u && vocab_size != expected_vocab) {
        if (err) *err = "vocab_size mismatch in 'lm_head.row_l2_fp32'";
        return false;
    }

    const uint64_t data_base = 8u + header_len;
    const uint64_t data_bytes = file_size - data_base;

    ZeroLmHeadNormsHost tmp{};
    tmp.vocab_size = vocab_size;
    if (const auto it_sv = meta.find("schema_version"); it_sv != meta.end()) tmp.schema_version = it_sv->second;
    if (const auto it_sk = meta.find("source_kind"); it_sk != meta.end()) tmp.source_kind = it_sk->second;

    if (const auto it_mv = meta.find("vocab_size"); it_mv != meta.end()) {
        uint64_t mv = 0;
        if (!detail::parse_u64_exact_str(it_mv->second, mv) || mv != vocab_size) {
            if (err) *err = "metadata vocab_size mismatch";
            return false;
        }
    }
    uint32_t meta_dim = 0u;
    if (const auto it_md = meta.find("hidden_dim"); it_md != meta.end()) {
        uint64_t md = 0;
        if (!detail::parse_u64_exact_str(it_md->second, md) || md == 0u ||
            md > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            if (err) *err = "invalid metadata hidden_dim";
            return false;
        }
        meta_dim = static_cast<uint32_t>(md);
        if (expected_dim > 0u && meta_dim != expected_dim) {
            if (err) *err = "metadata hidden_dim mismatch";
            return false;
        }
        tmp.hidden_dim = meta_dim;
    } else if (expected_dim > 0u) {
        tmp.hidden_dim = expected_dim;
    }

    if (!detail::read_f32_tensor_checked(
            f, data_base, data_bytes, "lm_head.row_l2_fp32", it_row->second,
            vocab_size, /*require_nonneg=*/true, tmp.row_l2_fp32, err)) {
        return false;
    }

    float obs_max = -1.0f;
    float obs_max2 = -1.0f;
    int32_t obs_max_id = -1;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        const float v = tmp.row_l2_fp32[i];
        if (v > obs_max) {
            obs_max2 = obs_max;
            obs_max = v;
            obs_max_id = static_cast<int32_t>(i);
        } else if (v > obs_max2) {
            obs_max2 = v;
        }
    }
    if (!(obs_max > 0.0f) || obs_max_id < 0 || obs_max2 < 0.0f) {
        if (err) *err = "lm_head.row_l2_fp32 max norm must be strictly positive";
        return false;
    }

    tmp.r_max = obs_max;
    tmp.r_max2 = obs_max2;
    tmp.r_max_id = obs_max_id;
    if (const auto it_rm = meta.find("R_max"); it_rm != meta.end()) {
        float mr = 0.0f;
        if (!detail::parse_f32_exact_str(it_rm->second, mr) || mr <= 0.0f) {
            if (err) *err = "invalid metadata R_max";
            return false;
        }
        if (obs_max > mr + 1e-6f) {
            if (err) *err = "row_l2_fp32 max exceeds metadata R_max";
            return false;
        }
        tmp.meta_r_max = mr;
        tmp.has_meta_r_max = true;
        tmp.r_max = std::max(obs_max, mr);
    }

    if (const auto it_ctr = tensors.find("lm_head.centered_row_l2_fp32"); it_ctr != tensors.end()) {
        if (!detail::read_f32_tensor_checked(
                f, data_base, data_bytes, "lm_head.centered_row_l2_fp32", it_ctr->second,
                vocab_size, /*require_nonneg=*/true, tmp.centered_row_l2_fp32, err)) {
            return false;
        }
        float cmax = 0.0f;
        for (float v : tmp.centered_row_l2_fp32) {
            if (v > cmax) cmax = v;
        }
        tmp.r_center_max = cmax;
        tmp.has_centered_norms = true;
    }

    if (const auto it_mean = tensors.find("lm_head.mean_row_fp32"); it_mean != tensors.end()) {
        const uint64_t want_dim = (expected_dim > 0u) ? expected_dim : meta_dim;
        if (!detail::read_f32_tensor_checked(
                f, data_base, data_bytes, "lm_head.mean_row_fp32", it_mean->second,
                want_dim, /*require_nonneg=*/false, tmp.mean_row_fp32, err)) {
            return false;
        }
        if (tmp.hidden_dim == 0u) {
            tmp.hidden_dim = static_cast<uint32_t>(tmp.mean_row_fp32.size());
        }
        tmp.has_mean_row = true;
    }

    if (!tmp.valid()) {
        if (err) *err = "loaded norms failed final validity check";
        return false;
    }
    out = std::move(tmp);
    return true;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace dev_detail {

// Single-CTA deterministic post-Block-39 Zero-LMHead macro-halt gate (0 globals, 0 atomics, 0 Opaque).
// Reads Pass-1 exact full-vocab logits from d_logits_ (already produced by M854/M654/output.weight).
// Sets row_mask[m] = 0 iff certified stable (or preserved 0 when use_prev_mask != 0),
// and escalate_flag[0] = 0 iff ALL M rows have row_mask[m] == 0.
static __global__ __launch_bounds__(256) void v4_macro_zero_lmhead_halt_gate_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ row_l2_fp32,
    uint8_t* __restrict__ row_mask,
    int32_t* __restrict__ escalate_flag,
    int vocab_size,
    int M,
    int banned_tok,
    int banned_tok2,
    float r_max,
    float r_max2,
    int r_max_id,
    float delta_h_max,
    int use_prev_mask)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (logits == nullptr || row_mask == nullptr || escalate_flag == nullptr || M <= 0 || vocab_size < 2) {
        if (tid == 0 && escalate_flag != nullptr) *escalate_flag = 1;
        return;
    }

    __shared__ float s_b1v[256];
    __shared__ int32_t s_b1i[256];
    __shared__ float s_b2v[256];
    __shared__ int32_t s_b2i[256];
    __shared__ int s_bad[256];
    __shared__ int s_skip_row;

    int any_esc = 0;
    const uint32_t u_vocab = static_cast<uint32_t>(vocab_size);
    const int n_vec4 = vocab_size >> 2;

    for (int m = 0; m < M; ++m) {
        if (tid == 0) {
            s_skip_row = (use_prev_mask != 0 && row_mask[m] == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (s_skip_row != 0) {
            continue;
        }

        const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(vocab_size);
        float b1v = -INFINITY;
        float b2v = -INFINITY;
        int32_t b1i = -1;
        int32_t b2i = -1;
        int bad = 0;

        const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int v4 = tid; v4 < n_vec4; v4 += 256) {
                const float4 q = row4[v4];
                const int base = v4 << 2;
                const float vals[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int lane = 0; lane < 4; ++lane) {
                    const int idx = base + lane;
                    if (idx == banned_tok || idx == banned_tok2) continue;
                    const float v = vals[lane];
                    if (isnan(v) || v == INFINITY) {
                        bad = 1;
                    } else if (v != -INFINITY) {
                        merge_top2_candidate(b1v, b1i, b2v, b2i, v, idx);
                    }
                }
            }
            for (int idx = (n_vec4 << 2) + tid; idx < vocab_size; idx += 256) {
                if (idx == banned_tok || idx == banned_tok2) continue;
                const float v = row[idx];
                if (isnan(v) || v == INFINITY) {
                    bad = 1;
                } else if (v != -INFINITY) {
                    merge_top2_candidate(b1v, b1i, b2v, b2i, v, idx);
                }
            }
        } else {
            for (int idx = tid; idx < vocab_size; idx += 256) {
                if (idx == banned_tok || idx == banned_tok2) continue;
                const float v = row[idx];
                if (isnan(v) || v == INFINITY) {
                    bad = 1;
                } else if (v != -INFINITY) {
                    merge_top2_candidate(b1v, b1i, b2v, b2i, v, idx);
                }
            }
        }

        s_b1v[tid] = b1v;
        s_b1i[tid] = b1i;
        s_b2v[tid] = b2v;
        s_b2i[tid] = b2i;
        s_bad[tid] = bad;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float r1v = s_b1v[tid];
                int32_t r1i = s_b1i[tid];
                float r2v = s_b2v[tid];
                int32_t r2i = s_b2i[tid];
                merge_top2_candidate(r1v, r1i, r2v, r2i, s_b1v[tid + stride], s_b1i[tid + stride]);
                merge_top2_candidate(r1v, r1i, r2v, r2i, s_b2v[tid + stride], s_b2i[tid + stride]);
                s_b1v[tid] = r1v;
                s_b1i[tid] = r1i;
                s_b2v[tid] = r2v;
                s_b2i[tid] = r2i;
                s_bad[tid] |= s_bad[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const bool cert = (s_bad[0] == 0) && certify_top2_argmax_stable(
                s_b1i[0], s_b1v[0], s_b2i[0], s_b2v[0],
                row_l2_fp32, u_vocab, r_max, r_max2, r_max_id, delta_h_max);
            row_mask[m] = cert ? 0u : 1u;
            if (!cert) any_esc = 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        *escalate_flag = any_esc;
    }
}

}  // namespace dev_detail

inline void launch_v4_macro_zero_lmhead_halt_gate(
    const float* logits,
    const float* row_l2_fp32,
    uint8_t* row_mask,
    int32_t* escalate_flag,
    int vocab_size,
    int M,
    int banned_tok,
    int banned_tok2,
    float r_max,
    float r_max2,
    int r_max_id,
    float delta_h_max,
    bool use_prev_mask,
    cudaStream_t stream)
{
    if (!logits || !row_mask || !escalate_flag || M <= 0 || vocab_size < 2) return;
    dev_detail::v4_macro_zero_lmhead_halt_gate_kernel<<<1, 256, 0, stream>>>(
        logits, row_l2_fp32, row_mask, escalate_flag,
        vocab_size, M, banned_tok, banned_tok2,
        r_max, r_max2, r_max_id, delta_h_max, use_prev_mask ? 1 : 0);
}
#endif  // __HIPCC__ || __CUDACC__

}  // namespace hf::nemochonk::v4_macro_zlh
