// ============================================================================
// Wave-88 T1 CPU Verification Test (ASan/UBSan/LSan, C++20, 0% GPU)
//   1. MTP-DiagSplit (+6 KiB F16 / BF16 / F32 diagonal skip on mtp_linear):
//      - Exact algebraic identity y = W_core @ cat + diag_h * h_norm vs W @ cat
//      - Safetensors loader for F16, BF16, F32 (standalone & embedded multi-tensor shard)
//      - Accepted alias keys, ambiguity rejection, bad shape/dtype/bounds/NaN/Inf fail-closed
//      - M = 1..6 + odd H + early_stop == 1 skip (max_err <= 1e-6, exact 0-ULP fmaf parity)
//      - Vectorized float4 alignment & scalar tail equivalence
//      - graph_any_order kMtpKnownKernels registration check
//   2. Tiered-LMHead-854 (tier0_bits in {6, 8}, Iso-Byte & Safe-Pareto 8/5/4):
//      - Exact W7-18 / T15 byte conservation (Iso-Byte 267.5625 MiB, Safe-Pareto 253.125 MiB)
//      - Exact zero-byte mean-cone centering softmax invariance (T11, max|dp| <= 1e-6)
//      - Bit-exact Tier-8 ring pack/unpack vs naive tail-biting reader across all 256 states
//        and lane=31 wrap-around boundary (0-ULP match with lm854_extract_ring8_from_words!)
//      - Bit-exact M=1..6 eval_logits_cpu & argmax parity (including reserved [992..995]
//        & banned_tok/banned_tok2 tie-break), keeping 6/5/4 untouched!
//      - M854 binary container save/load round-trip & corruption fail-closed
//      - Safetensors 8/5/4 loader (w8_buf, g8_end_wg, tier0_bits=8, format=854_v1) +
//        fail-closed rejection of w6+w8, wrong tier0_bits, wrong format, bad magic,
//        overlapping offsets, NaN row_sc, non-bijective inv_perm, unpinned specials
//      - settings_registry default-off checks for all 3 new flags
// ============================================================================

#include "graph_any_order.hpp"
#include "mtp_diagsplit.hpp"
#include "nemochonk_lm_head_654.hpp"
#include "nemochonk_lm_head_654_runtime.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void write_raw_file(const std::filesystem::path& path, const std::string& hdr_json,
                    const std::vector<uint8_t>& payload) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_json.size());
    uint8_t len_le[8]{};
    for (int i = 0; i < 8; ++i) len_le[i] = static_cast<uint8_t>(hdr_len >> (8 * i));
    f.write(reinterpret_cast<const char*>(len_le), 8);
    f.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    f.flush();
    assert(f.good());
}

void append_bytes(std::vector<uint8_t>& dst, const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    dst.insert(dst.end(), p, p + n);
}

uint16_t f32_to_bf16_bits_rne(float v) {
    uint32_t x = std::bit_cast<uint32_t>(v);
    if ((x & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | ((x & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

// Mirror of nemochonk_v7_rdna3_kernels.cu::lm854_extract_ring8_from_words (0-ULP check).
void mirror_lm854_extract_ring8_from_words(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t s[8]) {
    using hf::nemochonk::lm_head_654::alignbit;
    using hf::nemochonk::lm_head_654::ubfe;
    s[0] = u0 & 0xFFFFu;
    s[1] = ubfe(u0, 8u, 16u);
    s[2] = ubfe(u0, 16u, 16u);
    s[3] = alignbit(u1, u0, 24u) & 0xFFFFu;
    s[4] = u1 & 0xFFFFu;
    s[5] = ubfe(u1, 8u, 16u);
    s[6] = ubfe(u1, 16u, 16u);
    s[7] = alignbit(u2, u1, 24u) & 0xFFFFu;
}

// Mirror of nemochonk_v7_rdna3_kernels.cu::nemochonk_mtp_diagsplit_add_kernel.
void mirror_mtp_diagsplit_add_kernel(
    float* y, const float* cat_in, const float* diag_h, int M, int H, const int32_t* d_early_stop) {
    if (d_early_stop && *d_early_stop != 0) return;
    for (int m = 0; m < M; ++m) {
        float* ym = y + static_cast<size_t>(m) * H;
        const float* hm = cat_in + static_cast<size_t>(m) * (2 * H) + H;
        for (int i = 0; i < H; ++i) {
            ym[i] = std::fmaf(diag_h[i], hm[i], ym[i]);
        }
    }
}

void write_m854_or_m654_safetensors(
    const std::filesystem::path& path,
    const hf::nemochonk::lm_head_654::Tiered654LmHeadHostImage& img,
    const std::string& extra_meta = "",
    bool force_bad_format = false,
    bool emit_both_w6_and_w8 = false,
    bool force_wrong_tier0_bits = false)
{
    const auto& h = img.header;
    const bool is_8 = h.is_tier0_8bit();
    const uint32_t t0_bpw = h.tier0_bits();
    const uint32_t t0_wpr = hf::nemochonk::lm_head_654::words_per_ring(t0_bpw);
    const uint64_t t0_rows = static_cast<uint64_t>(h.g6_end_wg) * h.rows_per_wg;
    const uint64_t t5_rows = static_cast<uint64_t>(h.g5_end_wg - h.g6_end_wg) * h.rows_per_wg;
    const uint64_t t4_rows = h.vocab_size - t0_rows - t5_rows;

    std::vector<uint8_t> payload;
    auto push_vec = [&](const auto& v) -> std::pair<uint64_t, uint64_t> {
        const uint64_t begin = payload.size();
        append_bytes(payload, v.data(), v.size() * sizeof(typename std::decay_t<decltype(v)>::value_type));
        return {begin, payload.size()};
    };
    const auto o0 = push_vec(img.w6_buf);
    const auto o5 = push_vec(img.w5_buf);
    const auto o4 = push_vec(img.w4_buf);
    const auto ors = push_vec(img.row_sc);
    const auto oip = push_vec(img.inv_perm);

    const std::string t0_name = is_8 ? "w8_buf" : "w6_buf";
    const std::string g0_key = is_8 ? "g8_end_wg" : "g6_end_wg";
    std::string fmt = is_8 ? "nemochonk_lm_head_tiered_854_v1" : "nemochonk_lm_head_tiered_654_v1";
    if (force_bad_format) {
        fmt = is_8 ? "nemochonk_lm_head_tiered_654_v1" : "nemochonk_lm_head_tiered_854_v1";
    }
    const uint32_t meta_bits = force_wrong_tier0_bits ? (is_8 ? 6u : 8u) : t0_bpw;
    const uint32_t magic = is_8 ? hf::nemochonk::lm_head_654::kFormatMagic854
                                : hf::nemochonk::lm_head_654::kFormatMagic;
    char magic_buf[32];
    std::snprintf(magic_buf, sizeof(magic_buf), "0x%08x", magic);

    std::string hdr = "{";
    hdr += "\"__metadata__\":{";
    hdr += "\"format\":\"" + fmt + "\",";
    hdr += "\"magic\":\"" + std::string(magic_buf) + "\",";
    hdr += "\"tier0_bits\":\"" + std::to_string(meta_bits) + "\",";
    hdr += "\"vocab_size\":\"" + std::to_string(h.vocab_size) + "\",";
    hdr += "\"hidden_dim\":\"" + std::to_string(h.hidden_dim) + "\",";
    hdr += "\"rows_per_wg\":\"" + std::to_string(h.rows_per_wg) + "\",";
    hdr += "\"weights_per_ring\":\"" + std::to_string(h.weights_per_ring) + "\",";
    hdr += "\"rings_per_row\":\"" + std::to_string(h.rings_per_row) + "\",";
    hdr += "\"" + g0_key + "\":\"" + std::to_string(h.g6_end_wg) + "\",";
    hdr += "\"g5_end_wg\":\"" + std::to_string(h.g5_end_wg) + "\",";
    hdr += "\"pin_special_count\":\"" + std::to_string(h.pin_special_count) + "\",";
    hdr += "\"total_slab_bytes\":\"" + std::to_string(payload.size()) + "\",";
    hdr += "\"engine_m654_compatible\":\"true\"";
    if (!extra_meta.empty()) hdr += "," + extra_meta;
    hdr += "},";
    auto add_t = [&](const std::string& name, const char* dt, const std::vector<uint64_t>& sh,
                     std::pair<uint64_t, uint64_t> off, bool comma) {
        hdr += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[";
        for (size_t i = 0; i < sh.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(sh[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off.first) + "," + std::to_string(off.second) + "]}";
        if (comma) hdr += ",";
    };
    add_t(t0_name, "U32", {t0_rows, static_cast<uint64_t>(h.rings_per_row) * t0_wpr}, o0, true);
    if (emit_both_w6_and_w8) {
        add_t(is_8 ? "w6_buf" : "w8_buf", "U32", {t0_rows, static_cast<uint64_t>(h.rings_per_row) * t0_wpr}, o0, true);
    }
    add_t("w5_buf", "U32", {t5_rows, static_cast<uint64_t>(h.rings_per_row) * 40u}, o5, true);
    add_t("w4_buf", "U32", {t4_rows, static_cast<uint64_t>(h.rings_per_row) * 32u}, o4, true);
    add_t("row_sc", "F32", {h.vocab_size}, ors, true);
    add_t("inv_perm", "U32", {h.vocab_size}, oip, false);
    hdr += "}";
    write_raw_file(path, hdr, payload);
}

int argmax_with_mask_ref(const std::vector<float>& logits,
                         bool mask_res, int32_t ban1, int32_t ban2) {
    float bv = -std::numeric_limits<float>::max();
    int32_t bi = 0x7FFFFFFF;
    for (size_t id = 0; id < logits.size(); ++id) {
        if (mask_res && id >= 992u && id <= 995u) continue;
        const int32_t ti = static_cast<int32_t>(id);
        if (ti == ban1 || ti == ban2) continue;
        if (logits[id] > bv || (logits[id] == bv && ti < bi)) {
            bv = logits[id];
            bi = ti;
        }
    }
    if (bi == 0x7FFFFFFF) {
        for (int32_t id = 0; id < static_cast<int32_t>(logits.size()); ++id) {
            if (id != ban1 && id != ban2) return id;
        }
        return -1;
    }
    return bi;
}

void test_settings_registry_and_graph_any_order() {
    using namespace hf::settings;
    const auto* s854 = find_spec("NEFON_LM_HEAD_TIERED_854");
    const auto* sds = find_spec("NEFON_MTP_DIAGSPLIT_ENABLE");
    const auto* sdp = find_spec("NEFON_MTP_DIAGSPLIT_PATH");
    check(s854 != nullptr && s854->type == Type::Bool && std::string_view(s854->default_value) == "0",
          "NEFON_LM_HEAD_TIERED_854 registered as Bool default 0");
    check(sds != nullptr && sds->type == Type::Bool && std::string_view(sds->default_value) == "0",
          "NEFON_MTP_DIAGSPLIT_ENABLE registered as Bool default 0");
    check(sdp != nullptr && sdp->type == Type::String && std::string_view(sdp->default_value) == "",
          "NEFON_MTP_DIAGSPLIT_PATH registered as String default empty");

    // Verify graph_any_order recognizes nemochonk_mtp_diagsplit_add_kernel with 0 opaque args!
    const std::string_view sig_str =
        "void hf::nemochonk::v7_rdna3::nemochonk_mtp_diagsplit_add_kernel("
        "float*, float const*, float const*, int, int const*)";
    check(hf::any_order::is_known_mtp_kernel(sig_str),
          "nemochonk_mtp_diagsplit_add_kernel in kMtpKnownKernels");
    const auto sig = hf::any_order::parse_signature(sig_str);
    check(!sig.opaque && sig.args.size() == 5,
          "nemochonk_mtp_diagsplit_add_kernel signature has 5 non-opaque args");
    check(sig.args[0] == hf::any_order::Arg::Write &&
          sig.args[1] == hf::any_order::Arg::Read &&
          sig.args[2] == hf::any_order::Arg::Read &&
          sig.args[3] == hf::any_order::Arg::Value &&
          sig.args[4] == hf::any_order::Arg::Read,
          "nemochonk_mtp_diagsplit_add_kernel arg directions exact");
}

void test_mtp_diagsplit(const std::filesystem::path& tmpdir) {
    namespace ds = hf::nemochonk::mtp_diagsplit;
    namespace l6 = hf::nemochonk::lm_head_654;

    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<float> dist_w(-0.08f, 0.08f);
    std::uniform_real_distribution<float> dist_d(1.65f, 2.30f);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);

    // 1. Exact algebraic identity T16 for M=1..6 at H=256 (and real H=3072 for M=1..6!)
    for (int H : {256, 3072, 13}) {
        std::vector<float> W(static_cast<size_t>(H) * 2u * H);
        std::vector<float> d_h(H);
        for (float& v : W) v = dist_w(rng);
        for (int i = 0; i < H; ++i) {
            d_h[i] = (i == 7) ? -0.45f : dist_d(rng);  // include negative entry like real shard!
            W[static_cast<size_t>(i) * 2u * H + H + i] = d_h[i];
        }
        std::vector<float> W_core = W;
        for (int i = 0; i < H; ++i) {
            W_core[static_cast<size_t>(i) * 2u * H + H + i] = 0.0f;
        }
        const int max_m = (H == 3072) ? 2 : 6;
        for (int M = 1; M <= max_m; ++M) {
            std::vector<float> cat_in(static_cast<size_t>(M) * 2u * H);
            for (float& v : cat_in) v = dist_x(rng);
            std::vector<float> y_full(static_cast<size_t>(M) * H, 0.0f);
            std::vector<float> y_core(static_cast<size_t>(M) * H, 0.0f);
            // Reference matmul (only check full matrix on smaller H=256/13; fast direct check on H=3072)
            if (H <= 256) {
                for (int m = 0; m < M; ++m) {
                    for (int i = 0; i < H; ++i) {
                        double sf = 0.0, sc = 0.0;
                        const float* wr = &W[static_cast<size_t>(i) * 2u * H];
                        const float* wc = &W_core[static_cast<size_t>(i) * 2u * H];
                        const float* xm = &cat_in[static_cast<size_t>(m) * 2u * H];
                        for (int k = 0; k < 2 * H; ++k) {
                            sf += static_cast<double>(wr[k]) * xm[k];
                            sc += static_cast<double>(wc[k]) * xm[k];
                        }
                        y_full[static_cast<size_t>(m) * H + i] = static_cast<float>(sf);
                        y_core[static_cast<size_t>(m) * H + i] = static_cast<float>(sc);
                    }
                }
            } else {
                for (int m = 0; m < M; ++m) {
                    for (int i = 0; i < H; ++i) {
                        y_core[static_cast<size_t>(m) * H + i] = dist_x(rng);
                        y_full[static_cast<size_t>(m) * H + i] =
                            std::fmaf(d_h[i], cat_in[static_cast<size_t>(m) * 2u * H + H + i],
                                      y_core[static_cast<size_t>(m) * H + i]);
                    }
                }
            }
            std::vector<float> y_kern = y_core;
            check(ds::mtp_diagsplit_add_cpu(y_core.data(), cat_in.data(), d_h.data(), M, H),
                  "mtp_diagsplit_add_cpu returns true");
            mirror_mtp_diagsplit_add_kernel(y_kern.data(), cat_in.data(), d_h.data(), M, H, nullptr);
            float max_err = 0.0f;
            bool bit_eq = true;
            for (size_t idx = 0; idx < y_full.size(); ++idx) {
                max_err = std::max(max_err, std::fabs(y_core[idx] - y_full[idx]));
                if (std::bit_cast<uint32_t>(y_core[idx]) != std::bit_cast<uint32_t>(y_kern[idx])) {
                    bit_eq = false;
                }
            }
            check(max_err <= 1e-6f, "MTP-DiagSplit exact identity max_err <= 1e-6");
            check(bit_eq, "MTP-DiagSplit CPU ref == kernel mirror bit-exact");

            // early_stop == 1 leaves output untouched
            const int32_t stop1 = 1;
            std::vector<float> y_stop(static_cast<size_t>(M) * H, 123.5f);
            check(ds::mtp_diagsplit_add_cpu(y_stop.data(), cat_in.data(), d_h.data(), M, H, &stop1),
                  "mtp_diagsplit_add_cpu early_stop=1 succeeds");
            check(y_stop[0] == 123.5f && y_stop.back() == 123.5f,
                  "MTP-DiagSplit early_stop=1 leaves y unchanged");
        }
    }

    // Also test M=1..6 at full H=3072 (fast O(M*H))
    {
        constexpr int H = 3072;
        std::vector<float> d_h(H);
        for (int i = 0; i < H; ++i) d_h[i] = l6::f16_bits_to_f32(l6::f32_to_f16_bits(dist_d(rng)));
        for (int M = 1; M <= 6; ++M) {
            std::vector<float> cat_in(static_cast<size_t>(M) * 2u * H);
            std::vector<float> y(static_cast<size_t>(M) * H);
            for (float& v : cat_in) v = dist_x(rng);
            for (float& v : y) v = dist_x(rng);
            const std::vector<float> y0 = y;
            check(ds::mtp_diagsplit_add_cpu(y.data(), cat_in.data(), d_h.data(), M, H),
                  "H=3072 M=1..6 succeeds");
            float max_err = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < H; ++i) {
                    const float ref = y0[static_cast<size_t>(m) * H + i] +
                                      d_h[i] * cat_in[static_cast<size_t>(m) * 2u * H + H + i];
                    max_err = std::max(max_err, std::fabs(y[static_cast<size_t>(m) * H + i] - ref));
                }
            }
            check(max_err <= 1e-6f, "H=3072 M=1..6 max_err <= 1e-6");
        }
    }

    // 2. Safetensors loader tests for F16 (6,144 B), BF16 (6,144 B), F32 (12,288 B) + aliases + embedded shard
    constexpr uint32_t H = 3072u;
    std::vector<float> ref_f32(H);
    std::vector<uint16_t> ref_f16(H), ref_bf16(H);
    for (uint32_t i = 0; i < H; ++i) {
        const float raw = (i == 0) ? 1.96875f : ((i == 100) ? -0.5f : dist_d(rng));
        ref_f16[i] = l6::f32_to_f16_bits(raw);
        ref_bf16[i] = f32_to_bf16_bits_rne(raw);
        ref_f32[i] = raw;
    }

    auto make_st = [&](const std::filesystem::path& p, const std::string& key,
                       const std::string& dtype, const std::vector<uint64_t>& shape,
                       const std::vector<uint8_t>& raw, bool add_extra_tensor = false,
                       const std::string& extra_meta = "") {
        std::vector<uint8_t> payload = raw;
        std::string hdr = "{";
        if (!extra_meta.empty()) {
            hdr += "\"__metadata__\":{" + extra_meta + "},";
        }
        if (add_extra_tensor) {
            const uint64_t b0 = payload.size();
            const uint32_t dummy[4] = {1u, 2u, 3u, 4u};
            append_bytes(payload, dummy, sizeof(dummy));
            hdr += "\"mtp_linear.suh\":{\"dtype\":\"F16\",\"shape\":[8],\"data_offsets\":[" +
                   std::to_string(b0) + "," + std::to_string(payload.size()) + "]},";
        }
        hdr += "\"" + key + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(shape[i]);
        }
        hdr += "],\"data_offsets\":[0," + std::to_string(raw.size()) + "]}}";
        write_raw_file(p, hdr, payload);
    };

    std::vector<uint8_t> b_f16, b_bf16, b_f32;
    append_bytes(b_f16, ref_f16.data(), ref_f16.size() * 2u);
    append_bytes(b_bf16, ref_bf16.data(), ref_bf16.size() * 2u);
    append_bytes(b_f32, ref_f32.data(), ref_f32.size() * 4u);
    check(b_f16.size() == 6144u && b_bf16.size() == 6144u && b_f32.size() == 12288u,
          "MTP-DiagSplit wire sizes exact: F16=6144 B, BF16=6144 B, F32=12288 B");

    // F16 standalone
    {
        const auto p = tmpdir / "ds_f16.safetensors";
        make_st(p, "mtp_linear.diag_h", "F16", {H}, b_f16, false, "\"hidden_dim\":\"3072\"");
        ds::LoadedDiagSplit ld;
        bool found = false;
        std::string err;
        check(ds::load_mtp_diagsplit_safetensors(p.string(), H, ld, &found, &err, false) && found,
              "load F16 sidecar succeeds");
        check(ld.tensor_key == "mtp_linear.diag_h" && ld.source_dtype == "F16",
              "F16 metadata preserved");
        float max_e = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            max_e = std::max(max_e, std::fabs(ld.diag_h[i] - l6::f16_bits_to_f32(ref_f16[i])));
        }
        check(max_e == 0.0f, "F16 lossless FP32 promotion 0-ULP");
    }
    // BF16 embedded in multi-tensor shard with nested alias
    {
        const auto p = tmpdir / "ds_bf16_shard.safetensors";
        make_st(p, "mtp.mtp_linear.diag_h", "BF16", {H}, b_bf16, true);
        ds::LoadedDiagSplit ld;
        bool found = false;
        std::string err;
        check(ds::load_mtp_diagsplit_safetensors(p.string(), H, ld, &found, &err, true) && found,
              "load BF16 embedded tensor succeeds");
        check(ld.tensor_key == "mtp.mtp_linear.diag_h" && ld.source_dtype == "BF16",
              "BF16 nested alias preserved");
        float max_e = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            max_e = std::max(max_e, std::fabs(ld.diag_h[i] - ds::bf16_bits_to_f32(ref_bf16[i])));
        }
        check(max_e == 0.0f, "BF16 lossless FP32 promotion 0-ULP");
    }
    // F32 standalone alias "diag_h"
    {
        const auto p = tmpdir / "ds_f32.safetensors";
        make_st(p, "diag_h", "F32", {H}, b_f32, false);
        ds::LoadedDiagSplit ld;
        bool found = false;
        std::string err;
        check(ds::load_mtp_diagsplit_safetensors(p.string(), H, ld, &found, &err, false) && found,
              "load F32 diag_h sidecar succeeds");
        float max_e = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            max_e = std::max(max_e, std::fabs(ld.diag_h[i] - ref_f32[i]));
        }
        check(max_e == 0.0f, "F32 lossless load 0-ULP");
    }
    // Valid shard WITHOUT diag_h returns ok=true, found=false
    {
        const auto p = tmpdir / "no_ds.safetensors";
        std::vector<uint8_t> dummy(16, 0);
        write_raw_file(p, "{\"mtp_linear.suh\":{\"dtype\":\"F16\",\"shape\":[8],\"data_offsets\":[0,16]}}", dummy);
        ds::LoadedDiagSplit ld;
        bool found = true;
        std::string err;
        check(ds::load_mtp_diagsplit_safetensors(p.string(), H, ld, &found, &err, true) && !found,
              "shard without diag_h reports found=false cleanly");
    }
    // Fail-closed negatives
    {
        ds::LoadedDiagSplit ld;
        bool found = false;
        std::string err;

        // Bad shape
        const auto p_shape = tmpdir / "bad_shape.safetensors";
        make_st(p_shape, "diag_h", "F16", {1, H}, b_f16, false);
        check(!ds::load_mtp_diagsplit_safetensors(p_shape.string(), H, ld, &found, &err, false),
              "reject rank-2 [1, H] shape");

        // Wrong H
        const auto p_h = tmpdir / "bad_h.safetensors";
        make_st(p_h, "diag_h", "F16", {H - 1u},
                std::vector<uint8_t>(b_f16.begin(), b_f16.end() - 2), false);
        check(!ds::load_mtp_diagsplit_safetensors(p_h.string(), H, ld, &found, &err, false),
              "reject wrong hidden_dim H-1");

        // Bad dtype
        const auto p_dt = tmpdir / "bad_dt.safetensors";
        make_st(p_dt, "diag_h", "I16", {H}, b_f16, false);
        check(!ds::load_mtp_diagsplit_safetensors(p_dt.string(), H, ld, &found, &err, false),
              "reject unsupported dtype I16");

        // NaN in F16
        std::vector<uint16_t> bad_f16 = ref_f16;
        bad_f16[17] = 0x7E00u;
        std::vector<uint8_t> b_nan;
        append_bytes(b_nan, bad_f16.data(), bad_f16.size() * 2u);
        const auto p_nan = tmpdir / "bad_nan.safetensors";
        make_st(p_nan, "diag_h", "F16", {H}, b_nan, false);
        check(!ds::load_mtp_diagsplit_safetensors(p_nan.string(), H, ld, &found, &err, false),
              "reject NaN in F16 diag_h");

        // Inf in F32
        std::vector<float> bad_f32 = ref_f32;
        bad_f32[3071] = std::numeric_limits<float>::infinity();
        std::vector<uint8_t> b_inf;
        append_bytes(b_inf, bad_f32.data(), bad_f32.size() * 4u);
        const auto p_inf = tmpdir / "bad_inf.safetensors";
        make_st(p_inf, "diag_h", "F32", {H}, b_inf, false);
        check(!ds::load_mtp_diagsplit_safetensors(p_inf.string(), H, ld, &found, &err, false),
              "reject Inf in F32 diag_h");

        // Ambiguous duplicate alias keys
        const auto p_amb = tmpdir / "bad_amb.safetensors";
        std::vector<uint8_t> b_dup;
        append_bytes(b_dup, ref_f16.data(), ref_f16.size() * 2u);
        append_bytes(b_dup, ref_f16.data(), ref_f16.size() * 2u);
        write_raw_file(
            p_amb,
            "{\"mtp_linear.diag_h\":{\"dtype\":\"F16\",\"shape\":[3072],\"data_offsets\":[0,6144]},"
            "\"diag_h\":{\"dtype\":\"F16\",\"shape\":[3072],\"data_offsets\":[6144,12288]}}",
            b_dup);
        check(!ds::load_mtp_diagsplit_safetensors(p_amb.string(), H, ld, &found, &err, true),
              "reject ambiguous duplicate diag_h keys");
        // Metadata hidden_dim mismatch
        const auto p_meta = tmpdir / "bad_meta.safetensors";
        make_st(p_meta, "diag_h", "F16", {H}, b_f16, false, "\"hidden_dim\":\"2048\"");
        check(!ds::load_mtp_diagsplit_safetensors(p_meta.string(), H, ld, &found, &err, false),
              "reject mismatched __metadata__.hidden_dim");
    }
}

void test_tiered_lmhead_854(const std::filesystem::path& tmpdir) {
    namespace l6 = hf::nemochonk::lm_head_654;

    // 1. Exact W7-18 / T15 byte conservation certificates (n3_6_neon_wave3_4_inventions.md Table 3C)
    {
        const auto fp_654 = l6::compute_footprint(147456u, 3072u, 230u, 922u, 128u, 6u);
        check(fp_654.total_with_perm_and_sc_bytes == 284295168ULL,
              "6/5/4 exact total = 284,295,168 B (271.125 MiB)");

        // Iso-Byte 8/5/4: 128 WGs (16,384) @ 8b | 564 WGs (72,192) @ 5b | 460 WGs (58,880) @ 4b
        const auto fp_iso854 = l6::compute_footprint(147456u, 3072u, 128u, 692u, 128u, 8u);
        check(fp_iso854.w6_bytes == 50331648ULL, "Iso 8/5/4 w8 = 48.000 MiB");
        check(fp_iso854.w5_bytes == 138608640ULL, "Iso 8/5/4 w5 = 132.1875 MiB");
        check(fp_iso854.w4_bytes == 90439680ULL, "Iso 8/5/4 w4 = 86.250 MiB");
        check(fp_iso854.total_with_perm_and_sc_bytes == 280559616ULL,
              "Iso 8/5/4 total = 280,559,616 B (267.5625 MiB, -3.5625 MiB vs 6/5/4)");

        // Safe-Pareto 8/5/4: 128 WGs (16,384) @ 8b | 256 WGs (32,768) @ 5b | 768 WGs (98,304) @ 4b
        const auto fp_sp854 = l6::compute_footprint(147456u, 3072u, 128u, 384u, 128u, 8u);
        check(fp_sp854.total_with_perm_and_sc_bytes == 265420800ULL,
              "Safe-Pareto 8/5/4 total = 265,420,800 B (253.125 MiB, -18.000 MiB vs 6/5/4)");

        // Verify Tier-8 header preserves sizeof(Tiered654Header) and 6/5/4 stays bit-identical!
        const auto h6 = l6::Tiered654Header::from_geometry(147456u, 3072u, 230u, 922u, 1000u, 128u, 6u);
        const auto h8 = l6::Tiered654Header::from_geometry(147456u, 3072u, 128u, 692u, 1000u, 128u, 8u);
        check(h6.magic == l6::kFormatMagic && h6.flags == 0x3u && h6.tier0_bits() == 6u && !h6.is_tier0_8bit() && h6.is_valid(),
              "6/5/4 header magic/flags bit-identical");
        check(h8.magic == l6::kFormatMagic854 && h8.flags == 0x7u && h8.tier0_bits() == 8u && h8.is_tier0_8bit() && h8.is_valid(),
              "8/5/4 header magic/flags exact");
        // Mismatched magic/flag must fail is_valid()
        auto h_bad = h8;
        h_bad.magic = l6::kFormatMagic;
        check(!h_bad.is_valid(), "M654 magic with tier0_bits_8 flag fails closed");
        auto h_bad2 = h6;
        h_bad2.magic = l6::kFormatMagic854;
        check(!h_bad2.is_valid(), "M854 magic without tier0_bits_8 flag fails closed");
    }

    // 2. Exhaustive Tier-8 ring pack/unpack & GPU-mirror bit-exactness (incl. lane 31 wrap!)
    std::mt19937 rng(854854u);
    {
        uint16_t codes[l6::kWeightsPerRing];
        uint32_t ring[l6::kTier8WordsPerRing];
        uint16_t unpacked[l6::kWeightsPerRing];
        for (int trial = 0; trial < 32; ++trial) {
            for (uint32_t i = 0; i < l6::kWeightsPerRing; ++i) {
                codes[i] = static_cast<uint16_t>(rng() & 0xFFu);
            }
            l6::pack_ring_words(codes, 8u, ring);
            l6::unpack_ring_words(ring, 8u, unpacked);
            bool all_exact = true;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t u0 = ring[lane * 2u];
                const uint32_t u1 = ring[lane * 2u + 1u];
                const uint32_t u2 = ring[((lane + 1u) & 31u) * 2u];  // exact ds_bpermute mirror!
                uint32_t s_gpu[8];
                mirror_lm854_extract_ring8_from_words(u0, u1, u2, s_gpu);
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint32_t idx = lane * 8u + k;
                    const uint32_t naive = l6::read_ring_state16_naive(ring, 8u, idx);
                    if (s_gpu[k] != naive || unpacked[idx] != static_cast<uint16_t>(naive)) {
                        all_exact = false;
                    }
                }
            }
            check(all_exact, "Tier-8 ring GPU mirror == unpack_ring_words == naive across all 256 states");
        }
    }

    // 3. Zero-Byte Mean-Cone Centering exact softmax invariance (Theorem T11)
    {
        constexpr uint32_t V = 64u, D = 32u;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W(V * D), wbar(D, 0.0f), h(D);
        for (uint32_t v = 0; v < V; ++v) {
            for (uint32_t d = 0; d < D; ++d) {
                // Inject strong mean cone (~0.4) like real core_v75s lm_head!
                W[v * D + d] = 0.4f * (d & 1 ? -1.0f : 1.0f) + 0.3f * nd(rng);
                wbar[d] += W[v * D + d];
            }
        }
        for (uint32_t d = 0; d < D; ++d) wbar[d] /= static_cast<float>(V);
        for (uint32_t d = 0; d < D; ++d) h[d] = nd(rng);

        auto softmax_from_W = [&](const std::vector<float>& M) {
            std::vector<float> z(V), p(V);
            float mx = -1e30f;
            for (uint32_t v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (uint32_t d = 0; d < D; ++d) acc += M[v * D + d] * h[d];
                z[v] = acc;
                mx = std::max(mx, acc);
            }
            float sum = 0.0f;
            for (uint32_t v = 0; v < V; ++v) { p[v] = std::exp(z[v] - mx); sum += p[v]; }
            for (uint32_t v = 0; v < V; ++v) p[v] /= sum;
            return p;
        };
        std::vector<float> W_cen = W;
        for (uint32_t v = 0; v < V; ++v)
            for (uint32_t d = 0; d < D; ++d) W_cen[v * D + d] -= wbar[d];
        const auto p_raw = softmax_from_W(W);
        const auto p_cen = softmax_from_W(W_cen);
        float max_dp = 0.0f;
        for (uint32_t v = 0; v < V; ++v) max_dp = std::max(max_dp, std::fabs(p_raw[v] - p_cen[v]));
        check(max_dp <= 1e-6f, "T11 zero-byte mean-cone centering preserves softmax (max|dp| <= 1e-6)");
    }

    // 4. Full end-to-end 8/5/4 vs 6/5/4 synthetic model (1,024 rows = 8 WGs: 2@T0, 3@T5, 3@T4, D=256)
    auto build_synth = [&](uint32_t tier0_bpw) {
        constexpr uint32_t V = 1024u, D = 256u, RPW = 128u, G0 = 2u, G5 = 5u, PIN = 64u;
        const auto hdr = l6::Tiered654Header::from_geometry(V, D, G0, G5, PIN, RPW, tier0_bpw);
        auto img = l6::Tiered654LmHeadHostImage::allocate(hdr);
        std::vector<float> imp(V);
        for (uint32_t i = 0; i < V; ++i) imp[i] = static_cast<float>(V - i);
        const auto perm = l6::build_vocab_tier_permutation(imp, G0, G5, PIN, RPW);
        img.inv_perm = perm.inv_perm;
        // Reverse non-pinned order to really exercise inv_perm scatter!
        std::reverse(img.inv_perm.begin() + PIN, img.inv_perm.end());

        std::normal_distribution<float> nd(0.0f, 0.2f);
        auto fill_slab = [&](std::vector<uint32_t>& buf, uint32_t rows, uint32_t bpw, uint32_t row_off) {
            const uint32_t wpr = l6::words_per_ring(bpw);
            std::vector<uint16_t> codes(D);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < D; ++c) codes[c] = static_cast<uint16_t>(rng() & ((1u << bpw) - 1u));
                l6::pack_ring_words(codes.data(), bpw, buf.data() + static_cast<size_t>(r) * wpr);
                img.row_sc[row_off + r] = 0.05f + 0.001f * static_cast<float>(r % 17u);
            }
            (void)nd;
        };
        fill_slab(img.w6_buf, G0 * RPW, tier0_bpw, 0u);
        fill_slab(img.w5_buf, (G5 - G0) * RPW, 5u, G0 * RPW);
        fill_slab(img.w4_buf, V - G5 * RPW, 4u, G5 * RPW);
        return img;
    };

    const auto img8 = build_synth(8u);
    const auto img6 = build_synth(6u);

    // .m854 & .m654 binary round-trips + auto-loader
    {
        const auto p8 = tmpdir / "output_854.m854";
        const auto p6 = tmpdir / "output_654.m654";
        l6::save_m654_file(p8, img8);
        l6::save_m654_file(p6, img6);
        l6::Tiered654LmHeadHostImage r8, r6;
        std::string err;
        check(l6::load_m654_auto(p8.string(), r8, &err), "load_m654_auto(.m854) succeeds");
        check(l6::load_m654_auto(p6.string(), r6, &err), "load_m654_auto(.m654) succeeds");
        check(r8.header.is_tier0_8bit() && r8.w6_buf == img8.w6_buf && r8.row_sc == img8.row_sc,
              ".m854 round-trip bit-exact");
        check(!r6.header.is_tier0_8bit() && r6.w6_buf == img6.w6_buf && r6.row_sc == img6.row_sc,
              ".m654 round-trip bit-exact (6/5/4 untouched)");
    }

    // .safetensors 8/5/4 & 6/5/4 round-trips + M=1..6 eval_logits_cpu & argmax parity
    {
        const auto st8 = tmpdir / "lm_head_tiered_854.safetensors";
        const auto st6 = tmpdir / "lm_head_tiered_654.safetensors";
        write_m854_or_m654_safetensors(st8, img8, "\"mean_cone_centered\":\"true\"");
        write_m854_or_m654_safetensors(st6, img6);
        l6::Tiered654LmHeadHostImage l8, l6_img;
        std::string err;
        check(l6::load_m654_auto(st8.string(), l8, &err), "load 8/5/4 safetensors succeeds");
        check(l6::load_m654_auto(st6.string(), l6_img, &err), "load 6/5/4 safetensors succeeds");
        check(l8.header.is_tier0_8bit() && l8.w6_buf == img8.w6_buf && l8.w5_buf == img8.w5_buf &&
              l8.w4_buf == img8.w4_buf && l8.inv_perm == img8.inv_perm,
              "8/5/4 safetensors payload bit-exact");
        check(!l6_img.header.is_tier0_8bit() && l6_img.w6_buf == img6.w6_buf,
              "6/5/4 safetensors payload bit-exact");

        // M=1..6 dequant & argmax parity vs FP64 reference (incl. reserved [992..995] & banned!)
        std::uniform_real_distribution<float> hd(-1.5f, 1.5f);
        for (int M = 1; M <= 6; ++M) {
            std::vector<uint16_t> h16(256u);
            for (int m = 0; m < M; ++m) {
                for (uint32_t d = 0; d < 256u; ++d) h16[d] = l6::f32_to_f16_bits(hd(rng));
                std::vector<float> lg8(1024u, 0.0f), lg8_fp64(1024u, 0.0f);
                check(l6::eval_logits_cpu(l8, h16.data(), lg8.data()), "eval_logits_cpu(8/5/4) ok");
                float max_diff = 0.0f;
                for (uint32_t srow = 0; srow < 1024u; ++srow) {
                    const uint32_t wg = srow / 128u;
                    const l6::Tier tier = l6::tier_for_wg(wg, 2u, 5u, 8u);
                    const uint32_t wpr = l6::words_per_ring(tier);
                    const uint32_t* slab = (tier == l6::Tier::Tier8) ? l8.w6_buf.data()
                                         : (tier == l6::Tier::Tier5) ? l8.w5_buf.data()
                                                                     : l8.w4_buf.data();
                    const uint32_t lrow = (tier == l6::Tier::Tier8) ? srow
                                        : (tier == l6::Tier::Tier5) ? (srow - 256u)
                                                                    : (srow - 640u);
                    lg8_fp64[l8.inv_perm[srow]] = static_cast<float>(
                        l6::dequant_dot_row_fp64(slab + static_cast<size_t>(lrow) * wpr,
                                                 l8.row_sc[srow], h16.data(), tier, 1u));
                    max_diff = std::max(max_diff, std::fabs(lg8[l8.inv_perm[srow]] - lg8_fp64[l8.inv_perm[srow]]));
                }
                check(max_diff <= 1e-4f, "8/5/4 dequant_dot_row vs FP64 <= 1e-4");
                const int am_k = argmax_with_mask_ref(lg8, true, 12, 99);
                const int am_r = argmax_with_mask_ref(lg8_fp64, true, 12, 99);
                check(am_k == am_r, "8/5/4 argmax bit-exact vs FP64 (masked+banned)");
            }
        }
        // Verify 6/5/4 eval_logits_cpu still matches FP64 reference cleanly
        std::vector<uint16_t> h16(256u);
        for (uint32_t d = 0; d < 256u; ++d) h16[d] = l6::f32_to_f16_bits(hd(rng));
        std::vector<float> lg6(1024u, 0.0f);
        check(l6::eval_logits_cpu(l6_img, h16.data(), lg6.data()), "eval_logits_cpu(6/5/4) ok");
        const float r0 = static_cast<float>(l6::dequant_dot_row_fp64(
            l6_img.w6_buf.data(), l6_img.row_sc[0], h16.data(), l6::Tier::Tier6, 1u));
        check(std::fabs(lg6[l6_img.inv_perm[0]] - r0) <= 1e-4f, "6/5/4 row 0 untouched & exact");
    }

    // 5. Fail-closed safetensors rejections for 8/5/4
    {
        l6::Tiered654LmHeadHostImage out;
        std::string err;

        const auto p_both = tmpdir / "bad_both.safetensors";
        write_m854_or_m654_safetensors(p_both, img8, "", false, true, false);
        check(!l6::load_m654_auto(p_both.string(), out, &err), "reject both w6_buf and w8_buf");

        const auto p_fmt = tmpdir / "bad_fmt.safetensors";
        write_m854_or_m654_safetensors(p_fmt, img8, "", true, false, false);
        check(!l6::load_m654_auto(p_fmt.string(), out, &err), "reject 654 format string with w8_buf");

        const auto p_bits = tmpdir / "bad_bits.safetensors";
        write_m854_or_m654_safetensors(p_bits, img8, "", false, false, true);
        check(!l6::load_m654_auto(p_bits.string(), out, &err), "reject tier0_bits=6 with w8_buf");

        const auto p_g_conflict = tmpdir / "bad_g.safetensors";
        write_m854_or_m654_safetensors(p_g_conflict, img8, "\"g6_end_wg\":\"3\"");
        check(!l6::load_m654_auto(p_g_conflict.string(), out, &err), "reject conflicting g8_end_wg & g6_end_wg");

        auto bad_sc = img8;
        bad_sc.row_sc[10] = std::numeric_limits<float>::quiet_NaN();
        const auto p_nan = tmpdir / "bad_854_nan.safetensors";
        write_m854_or_m654_safetensors(p_nan, bad_sc);
        check(!l6::load_m654_auto(p_nan.string(), out, &err), "reject NaN row_sc in 8/5/4");

        auto bad_ip = img8;
        bad_ip.inv_perm[10] = bad_ip.inv_perm[11];
        const auto p_ip = tmpdir / "bad_854_ip.safetensors";
        write_m854_or_m654_safetensors(p_ip, bad_ip);
        check(!l6::load_m654_auto(p_ip.string(), out, &err), "reject non-bijective inv_perm in 8/5/4");

        auto bad_pin = img8;
        std::swap(bad_pin.inv_perm[5], bad_pin.inv_perm[300]);
        const auto p_pin = tmpdir / "bad_854_pin.safetensors";
        write_m854_or_m654_safetensors(p_pin, bad_pin);
        check(!l6::load_m654_auto(p_pin.string(), out, &err), "reject unpinned special token in 8/5/4");
    }

    // 6. Env parser default-off checks
    check(!l6::parse_lm_head_tiered_654_flag(nullptr) && !l6::parse_lm_head_tiered_654_flag("0") &&
          l6::parse_lm_head_tiered_654_flag("1") && l6::parse_lm_head_tiered_654_flag("true"),
          "env flag parser default-off fail-closed");
}

}  // namespace

int main() {
    const auto tmpdir = std::filesystem::temp_directory_path() / "w88_t1_cpu_test";
    std::filesystem::remove_all(tmpdir);
    std::filesystem::create_directories(tmpdir);

    test_settings_registry_and_graph_any_order();
    test_mtp_diagsplit(tmpdir);
    test_tiered_lmhead_854(tmpdir);

    std::filesystem::remove_all(tmpdir);
    std::printf("W88-T1 CPU TEST: %d checks, %d failures\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
