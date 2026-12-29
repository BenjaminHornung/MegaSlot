// Wave-82 Quick Wins Bundle CPU test (ASan/UBSan/LSan clean, 0% GPU):
//   1. Win #1 (WP#18 M18-6): LPT Descending causal query-block mapping, WGP wave-fill simulation, registry check
//   2. Win #2 (Patch-J G1/G2/G3): ABI layout asserts, tail_match/tail_info/find_tails/apply_tails,
//      bit-exact fiber-harness equivalence for G1 Decensor tail (WideResTailSlot), G2 write-only tail,
//      arrival counter (single & dual producer), G3 single-pass dual-read, registry check
//   3. Win #3 (MTP Top-k override): clamping logic, unused-slot invalidation, K-override vs masked-slot
//      equivalence, verify full top-k preserved, registry check
#define HF_WIDE_RES_FUSED_CPU_TEST
#include "cpu_lanes.hpp"

#include "graph_tail_fusion.hpp"
#include "settings_registry.hpp"
#include "wide_res_rows.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace hf;
using namespace hf::any_order;

static int g_fail = 0;
static long g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail < 30) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// Compile-time ABI checks required by Wave-82 brief.
static_assert(sizeof(WideResTail) == 128);
static_assert(offsetof(WideResTail, arrivals) == 0);
static_assert(offsetof(WideResTail, max_forget) == 104);
static_assert(sizeof(WideResDecensorDesc) == 40);
static_assert(offsetof(WideResTailSlot, arrivals) == 0);
static_assert(offsetof(WideResTailSlot, dec) == 8);
static_assert(sizeof(WideResTailSlot) == 48);

// Exact reference helpers matching nemochonk_opus_k2_int4_scan.cu and nemochonk_kernels.cu.
static inline uint32_t ref_map_lpt_idx(uint32_t idx, uint32_t count, bool lpt_desc) noexcept {
    return (lpt_desc && count > 1u && idx < count) ? (count - 1u - idx) : idx;
}

static inline int ref_resolve_mtp_topk(int override_env, int model_topk) noexcept {
    const int clamped = std::clamp(override_env, 0, 10);
    return (clamped > 0 && clamped < model_topk) ? clamped : model_topk;
}

// Verbatim reference of wide_res_write_f4_fp24_kernel<3, false>.
static void ref_write_only_fp24(
    uint16_t* streams_hi, uint8_t* streams_lo,
    const float* update, const float* extra_update,
    const float* write_logit, const float* retention_logit,
    float max_forget, int M, int H, int num_res)
{
    for (int m = 0; m < M; ++m) {
        lanes::run(256, {m, 0, 0}, [&] {
            const int tid = threadIdx.x;
            __shared__ float s_w[32];
            __shared__ float s_ret[32];
            if (tid < num_res && tid < 32) {
                s_w[tid] = 2.0f * wide_res_rows::sigmoid(write_logit[tid]);
                s_ret[tid] = 1.0f - max_forget * wide_res_rows::sigmoid_neg(retention_logit[tid]);
            }
            __syncthreads();
            const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
            uint16_t* hi_base = streams_hi + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
            uint8_t* lo_base = streams_lo + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (extra_update) {
                    const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                    u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
                }
                for (int s = 0; s < num_res; ++s) {
                    const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
                    ushort4 h4 = *reinterpret_cast<const ushort4*>(hi_base + off);
                    uchar4 l4 = *reinterpret_cast<const uchar4*>(lo_base + off);
                    const float4 oldv = wide_res_rows::unpack(h4, l4);
                    const float4 upd = make_float4(
                        fmaf(oldv.x, s_ret[s], u.x * s_w[s]),
                        fmaf(oldv.y, s_ret[s], u.y * s_w[s]),
                        fmaf(oldv.z, s_ret[s], u.z * s_w[s]),
                        fmaf(oldv.w, s_ret[s], u.w * s_w[s]));
                    wide_res_rows::pack(upd, h4, l4);
                    *reinterpret_cast<ushort4*>(hi_base + off) = h4;
                    *reinterpret_cast<uchar4*>(lo_base + off) = l4;
                }
            }
        });
    }
}

// Verbatim reference of wide_res_dual_read_rmsnorm_f4_fp24_kernel<3> (single-pass G3).
static void ref_dual_read_single_pass(
    const uint16_t* hi, const uint8_t* lo,
    const float* rl1, const float* nw1, float* out1,
    const float* rl2, const float* nw2, float* out2,
    int M, int H, int num_res, float eps)
{
    for (int m = 0; m < M; ++m) {
        lanes::run(256, {m, 0, 0}, [&] {
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
            __shared__ float s_r1[32], s_r2[32], s_red1[8], s_red2[8];
            if (tid < num_res && tid < 32) {
                s_r1[tid] = wide_res_rows::sigmoid(rl1[tid]);
                s_r2[tid] = wide_res_rows::sigmoid(rl2[tid]);
            }
            __syncthreads();
            const uint16_t* hi_base = hi + static_cast<size_t>(m) * num_res * H;
            const uint8_t* lo_base = lo + static_cast<size_t>(m) * num_res * H;
            float4 mix1[3], mix2[3];
            float sq1 = 0.0f, sq2 = 0.0f;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f), a2 = a1;
                for (int s = 0; s < num_res; ++s) {
                    const size_t off = static_cast<size_t>(s) * H + d4;
                    const float4 sv = wide_res_rows::unpack(*reinterpret_cast<const ushort4*>(hi_base + off),
                                                            *reinterpret_cast<const uchar4*>(lo_base + off));
                    a1.x = fmaf(s_r1[s], sv.x, a1.x); a1.y = fmaf(s_r1[s], sv.y, a1.y);
                    a1.z = fmaf(s_r1[s], sv.z, a1.z); a1.w = fmaf(s_r1[s], sv.w, a1.w);
                    a2.x = fmaf(s_r2[s], sv.x, a2.x); a2.y = fmaf(s_r2[s], sv.y, a2.y);
                    a2.z = fmaf(s_r2[s], sv.z, a2.z); a2.w = fmaf(s_r2[s], sv.w, a2.w);
                }
                mix1[it] = a1; mix2[it] = a2;
                sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
                sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
            }
            sq1 = wide_res_rows::reduce_sum(sq1);
            sq2 = wide_res_rows::reduce_sum(sq2);
            if (lane == 0) { s_red1[warp] = sq1; s_red2[warp] = sq2; }
            __syncthreads();
            if (warp == 0) {
                const float t1 = wide_res_rows::reduce_sum((lane < 8) ? s_red1[lane] : 0.f);
                const float t2 = wide_res_rows::reduce_sum((lane < 8) ? s_red2[lane] : 0.f);
                if (lane == 0) {
                    s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
                    s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
                }
            }
            __syncthreads();
            const float i1 = s_red1[0], i2 = s_red2[0];
            const size_t tok = static_cast<size_t>(m) * H;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                const float4 n1 = nw1 ? *reinterpret_cast<const float4*>(nw1 + d4) : make_float4(1.f, 1.f, 1.f, 1.f);
                const float4 n2 = nw2 ? *reinterpret_cast<const float4*>(nw2 + d4) : make_float4(1.f, 1.f, 1.f, 1.f);
                *reinterpret_cast<float4*>(out1 + tok + d4) = make_float4(mix1[it].x * i1 * n1.x, mix1[it].y * i1 * n1.y, mix1[it].z * i1 * n1.z, mix1[it].w * i1 * n1.w);
                *reinterpret_cast<float4*>(out2 + tok + d4) = make_float4(mix2[it].x * i2 * n2.x, mix2[it].y * i2 * n2.y, mix2[it].z * i2 * n2.z, mix2[it].w * i2 * n2.w);
            }
        });
    }
}

static void ref_single_read_fp24(
    const uint16_t* hi, const uint8_t* lo,
    const float* rl, const float* nw, float* out,
    int M, int H, int num_res, float eps)
{
    for (int m = 0; m < M; ++m) {
        lanes::run(256, {m, 0, 0}, [&] {
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
            __shared__ float s_r[32], s_red[8];
            if (tid < num_res && tid < 32) s_r[tid] = wide_res_rows::sigmoid(rl[tid]);
            __syncthreads();
            const uint16_t* hi_base = hi + static_cast<size_t>(m) * num_res * H;
            const uint8_t* lo_base = lo + static_cast<size_t>(m) * num_res * H;
            float4 mix[3];
            float sq = 0.0f;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int s = 0; s < num_res; ++s) {
                    const size_t off = static_cast<size_t>(s) * H + d4;
                    const float4 sv = wide_res_rows::unpack(*reinterpret_cast<const ushort4*>(hi_base + off),
                                                            *reinterpret_cast<const uchar4*>(lo_base + off));
                    a.x = fmaf(s_r[s], sv.x, a.x); a.y = fmaf(s_r[s], sv.y, a.y);
                    a.z = fmaf(s_r[s], sv.z, a.z); a.w = fmaf(s_r[s], sv.w, a.w);
                }
                mix[it] = a;
                sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq))));
            }
            sq = wide_res_rows::reduce_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                const float t = wide_res_rows::reduce_sum((lane < 8) ? s_red[lane] : 0.f);
                if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(H) + eps);
            }
            __syncthreads();
            const float inv = s_red[0];
            const size_t tok = static_cast<size_t>(m) * H;
            for (int it = 0; it < 3; ++it) {
                const int d4 = (tid + it * 256) << 2;
                const float4 n = nw ? *reinterpret_cast<const float4*>(nw + d4) : make_float4(1.f, 1.f, 1.f, 1.f);
                *reinterpret_cast<float4*>(out + tok + d4) = make_float4(mix[it].x * inv * n.x, mix[it].y * inv * n.y, mix[it].z * inv * n.z, mix[it].w * inv * n.w);
            }
        });
    }
}

static void test_settings_registry() {
    auto find_spec = [](const char* name) -> const settings::Spec* {
        for (const auto& s : settings::registry()) {
            if (std::strcmp(s.name, name) == 0) return &s;
        }
        return nullptr;
    };
    const auto* s1 = find_spec("NEFON_DSA_OPUS_K2_LPT_DESC");
    CHECK(s1 && s1->type == settings::Type::Bool && std::strcmp(s1->default_value, "0") == 0,
          "NEFON_DSA_OPUS_K2_LPT_DESC missing or wrong default/type");
    const auto* s2 = find_spec("NEFON_GRAPH_TAIL_FUSION_W82_GAPS");
    CHECK(s2 && s2->type == settings::Type::Bool && std::strcmp(s2->default_value, "0") == 0,
          "NEFON_GRAPH_TAIL_FUSION_W82_GAPS missing or wrong default/type");
    const auto* s3 = find_spec("NEFON_MTP_TOPK_OVERRIDE");
    CHECK(s3 && s3->type == settings::Type::Int && std::strcmp(s3->default_value, "0") == 0 &&
          s3->has_range && s3->min_value == 0.0 && s3->max_value == 10.0,
          "NEFON_MTP_TOPK_OVERRIDE missing or wrong default/range");
}

static void test_win1_lpt_desc() {
    for (uint32_t count : {1u, 2u, 3u, 4u, 7u, 16u, 64u, 128u, 257u}) {
        std::vector<uint8_t> seen(count, 0);
        for (uint32_t i = 0; i < count; ++i) {
            CHECK(ref_map_lpt_idx(i, count, false) == i, "asc must be identity");
            const uint32_t d = ref_map_lpt_idx(i, count, true);
            CHECK(d == count - 1u - i, "desc must reverse");
            seen[d] = 1;
        }
        for (uint32_t i = 0; i < count; ++i) CHECK(seen[i] == 1, "desc must be bijection");
        CHECK(ref_map_lpt_idx(count, count, true) == count, "OOB must pass through");
    }
    // WGP greedy scheduling simulation: 256 causal query blocks across 48 WGPs.
    auto sim = [](uint32_t n_blocks, uint32_t past_blocks, int wgps, bool desc) {
        std::vector<double> wgp_end(static_cast<size_t>(wgps), 0.0);
        double total_work = 0.0;
        for (uint32_t i = 0; i < n_blocks; ++i) {
            const uint32_t qb = ref_map_lpt_idx(i, n_blocks, desc);
            const double work = static_cast<double>(past_blocks + qb + 1u);
            total_work += work;
            auto it = std::min_element(wgp_end.begin(), wgp_end.end());
            *it += work;
        }
        const double makespan = *std::max_element(wgp_end.begin(), wgp_end.end());
        return total_work / (makespan * wgps);
    };
    const double u_asc = sim(256u, 0u, 48, false);
    const double u_lpt = sim(256u, 0u, 48, true);
    const double u_asc_512 = sim(512u, 0u, 48, false);
    const double u_lpt_512 = sim(512u, 0u, 48, true);
    const double u_asc_ctx = sim(256u, 256u, 48, false);
    const double u_lpt_ctx = sim(256u, 256u, 48, true);
    std::printf("LPT causal WGP util (48 WGPs): 256/past0 asc=%.3f desc=%.3f | 512/past0 asc=%.3f desc=%.3f | 256/past256 asc=%.3f desc=%.3f\n",
                u_asc, u_lpt, u_asc_512, u_lpt_512, u_asc_ctx, u_lpt_ctx);
    CHECK(u_lpt > u_asc && u_lpt > 0.96, "expected LPT desc util > 0.96 and > asc (got asc=%.3f desc=%.3f)", u_asc, u_lpt);
    CHECK(u_lpt_512 > u_asc_512 && u_lpt_512 > 0.99, "expected LPT desc util > 0.99 at 512 blocks (got asc=%.3f desc=%.3f)", u_asc_512, u_lpt_512);
    CHECK(u_lpt_ctx > u_asc_ctx, "expected LPT desc util > asc with past=256 (got asc=%.3f desc=%.3f)", u_asc_ctx, u_lpt_ctx);
}

static void test_win2_graph_matching() {
    const std::string p_base = "void hf::exl3_splitk_f32_lds_kernel";
    const std::string p_sig = "(float const*, __half const*, unsigned short const*, __half const*, __half const*, float*, float*, __half*, __half const*, float, "
                              "int, int, int, int, int const*, int, hf::WideResTail, hf::LoraTail)";
    const std::string wo_name = "void hf::nemochonk::(anonymous namespace)::wide_res_write_f4_fp24_kernel";
    const std::string wo_sig = "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, int, int, int, int const*)";
    const std::string dec_name = "void hf::nemochonk::(anonymous namespace)::wide_res_write_decensor_and_dual_read_h3072_r3_fp24_kernel";
    const std::string dec_sig = "(unsigned short*, unsigned char*, float const*, float const*, float const*, float const*, float, "
                                "float const*, float const*, float const*, float const*, int, float, "
                                "float const*, float const*, float*, float const*, float const*, float*, int, float, int const*)";

    // ProducerCaps preserved
    auto c_ff = tail_producer_caps(p_base + "<4, 8, true, false, true, true, false, true, 4, false, false>" + p_sig,
                                   parse_signature(p_base + "<4, 8, true, false, true, true, false, true, 4, false, false>" + p_sig));
    CHECK(!c_ff.has_tail && !c_ff.has_lora, "slim producer caps");
    auto c_tf = tail_producer_caps(p_base + "<4, 8, true, false, true, true, false, true, 4, true, false>" + p_sig,
                                   parse_signature(p_base + "<4, 8, true, false, true, true, false, true, 4, true, false>" + p_sig));
    CHECK(c_tf.has_tail && !c_tf.has_lora, "tail-only producer caps");
    auto c_ft = tail_producer_caps(p_base + "<4, 8, true, false, true, true, false, true, 4, false, true>" + p_sig,
                                   parse_signature(p_base + "<4, 8, true, false, true, true, false, true, 4, false, true>" + p_sig));
    CHECK(!c_ft.has_tail && c_ft.has_lora, "lora-only producer caps");

    // Default w82_gaps=false rejects G1 & G2
    const std::string wo_ok = wo_name + "<3, false>" + wo_sig;
    const std::string dec_tt = dec_name + "<true, true>" + dec_sig;
    const std::string dec_tf = dec_name + "<true, false>" + dec_sig;
    const std::string dec_ff = dec_name + "<false, false>" + dec_sig;
    CHECK(tail_role(wo_ok, parse_signature(wo_ok), false) == TailRole::None, "G2 must be off by default");
    CHECK(tail_role(dec_tt, parse_signature(dec_tt), false) == TailRole::None, "G1<T,T> must be off by default");
    CHECK(tail_role(dec_tf, parse_signature(dec_tf), false) == TailRole::None, "G1<T,F> must be off by default");
    CHECK(tail_role(dec_ff, parse_signature(dec_ff), false) == TailRole::None, "G1<F,F> must be off by default");

    // w82_gaps=true matches exact signatures only
    auto mw = tail_match(wo_ok, parse_signature(wo_ok), true);
    CHECK(mw.role == TailRole::Update && mw.update_kind == TailUpdateKind::WriteOnly && !mw.has_out1 && !mw.has_out2, "G2 match");
    CHECK(tail_role(wo_name + "<4, false>" + wo_sig, parse_signature(wo_name + "<4, false>" + wo_sig), true) == TailRole::None, "G2 rejects H=4096");
    CHECK(tail_role(wo_name + "<3, true>" + wo_sig, parse_signature(wo_name + "<3, true>" + wo_sig), true) == TailRole::None, "G2 rejects CHECK_BOUNDS=true");
    auto mdtt = tail_match(dec_tt, parse_signature(dec_tt), true);
    CHECK(mdtt.role == TailRole::Update && mdtt.update_kind == TailUpdateKind::Decensor && mdtt.has_out1 && mdtt.has_out2, "G1<T,T> match");
    auto mdtf = tail_match(dec_tf, parse_signature(dec_tf), true);
    CHECK(mdtf.role == TailRole::Update && mdtf.update_kind == TailUpdateKind::Decensor && mdtf.has_out1 && !mdtf.has_out2, "G1<T,F> match");
    auto mdff = tail_match(dec_ff, parse_signature(dec_ff), true);
    CHECK(mdff.role == TailRole::Update && mdff.update_kind == TailUpdateKind::Decensor && !mdff.has_out1 && !mdff.has_out2, "G1<F,F> match");
    std::string bad_dec_sig = dec_sig;
    bad_dec_sig.replace(bad_dec_sig.find("int, float,"), 11, "int const*, float,");
    CHECK(tail_role(dec_name + "<true, true>" + bad_dec_sig, parse_signature(dec_name + "<true, true>" + bad_dec_sig), true) == TailRole::None,
          "G1 rejects wrong arg kinds");
    std::string short_dec_sig = dec_sig;
    short_dec_sig.replace(short_dec_sig.find(", int const*)"), 13, ")");
    CHECK(tail_role(dec_name + "<true, true>" + short_dec_sig, parse_signature(dec_name + "<true, true>" + short_dec_sig), true) == TailRole::None,
          "G1 rejects missing trailing arg");

    // make_tail_write_only / make_tail_decensor / tail_decensor_desc field integrity
    char buf[32]{};
    void* p[20];
    for (int i = 0; i < 20; ++i) p[i] = buf + i;
    float mf = 0.25f, ts = 1.25f, eps = 1e-6f;
    int K = 2, M = 4, H = 3072, R = 3;
    const void* es = buf + 30;
    void* wo_args[11] = {&p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &mf, &M, &H, &R, &es};
    TailInfo ti_wo = tail_info(TailRole::Update, wo_args, TailUpdateKind::WriteOnly, false, false);
    CHECK(ti_wo.role == TailRole::Update && ti_wo.update_kind == TailUpdateKind::WriteOnly &&
          ti_wo.in[0] == p[2] && ti_wo.in[1] == p[3] && ti_wo.rows == 4 && ti_wo.early_stop == es, "G2 tail_info");
    uint32_t c_wo = 0;
    WideResTail tw = make_tail_write_only(wo_args, &c_wo, 24);
    CHECK(tw.streams_hi == reinterpret_cast<uint16_t*>(p[0]) && tw.streams_lo == reinterpret_cast<uint8_t*>(p[1]) &&
          tw.update == reinterpret_cast<const float*>(p[2]) && tw.extra_update == reinterpret_cast<const float*>(p[3]) &&
          tw.out1 == nullptr && tw.out2 == nullptr && tw.H == 3072 && tw.rows == 4 && tw.total == 24 && tw.arrivals == &c_wo, "G2 make_tail");

    void* dec_args[22] = {&p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &mf,
                          &p[6], &p[7], &p[8], &p[9], &K, &ts,
                          &p[10], &p[11], &p[12], &p[13], &p[14], &p[15], &M, &eps, &es};
    TailInfo ti_dec = tail_info(TailRole::Update, dec_args, TailUpdateKind::Decensor, true, true);
    CHECK(ti_dec.role == TailRole::Update && ti_dec.update_kind == TailUpdateKind::Decensor &&
          ti_dec.in[0] == p[2] && ti_dec.in[1] == p[3] && ti_dec.rows == 4 && ti_dec.early_stop == es, "G1 tail_info");
    WideResTailSlot slot{};
    slot.dec = tail_decensor_desc(dec_args);
    WideResTail td = make_tail_decensor(dec_args, &slot.arrivals, 48);
    CHECK(td.H == kWideResTailHDecensor && td.arrivals == &slot.arrivals && td.total == 48 &&
          td.out1 == reinterpret_cast<float*>(p[12]) && td.out2 == reinterpret_cast<float*>(p[15]), "G1 make_tail_decensor");
    const auto* dp = reinterpret_cast<const WideResDecensorDesc*>(td.arrivals + 2);
    CHECK(dp->dirs == reinterpret_cast<const float*>(p[6]) && dp->taus == reinterpret_cast<const float*>(p[7]) &&
          dp->layer_w == reinterpret_cast<const float*>(p[8]) && dp->mode_s == reinterpret_cast<const float*>(p[9]) &&
          dp->K == 2 && dp->threshold_scale == 1.25f, "G1 descriptor via arrivals+2");
    K = 5;
    CHECK(tail_info(TailRole::Update, dec_args, TailUpdateKind::Decensor, true, true).role == TailRole::None, "G1 rejects K=5");
    K = 0;
    CHECK(tail_info(TailRole::Update, dec_args, TailUpdateKind::Decensor, true, true).role == TailRole::None, "G1 rejects K=0");
    K = 2;

    // Graph-pass test: 12 G1 Decensor + 16 G2 WriteOnly updates chained through the shared residual stream
    // with matching d_early_stop -> exact -28 nodes and exact -28 barriers! Also verify independent width=4 case.
    const uintptr_t es_addr = reinterpret_cast<uintptr_t>(es);
    const Region r_es{es_addr, es_addr + 4};
    const Region r_stream{0x2000000ULL, 0x2005000ULL};
    std::vector<PlanItem> items_chain, items_ind;
    std::vector<TailInfo> infos_chain, infos_ind;
    for (int i = 0; i < 28; ++i) {
        const uintptr_t base = 0x1000000ULL + static_cast<uintptr_t>(i) * 0x10000ULL;
        const Region r_y{base, base + 0x3000};
        const Region r_s{base + 0x4000, base + 0x9000};
        TailInfo pi;
        pi.role = TailRole::Producer;
        pi.out = reinterpret_cast<const void*>(base);
        pi.rows = 4; pi.blocks = 24; pi.early_stop = es;
        TailInfo ui;
        ui.role = TailRole::Update;
        ui.update_kind = (i < 12) ? TailUpdateKind::Decensor : TailUpdateKind::WriteOnly;
        ui.in[0] = reinterpret_cast<const void*>(base);
        ui.rows = 4; ui.early_stop = es;

        items_ind.push_back(PlanItem{{{r_y, true}, {r_es, false}}, true, 0});
        infos_ind.push_back(pi);
        items_ind.push_back(PlanItem{{{r_y, false}, {r_s, true}, {r_es, false}}, true, 0});
        infos_ind.push_back(ui);

        // Realistic chained trunk: each producer reads previous residual stream state; each update writes it.
        items_chain.push_back(PlanItem{{{r_stream, false}, {r_y, true}, {r_es, false}}, true, 0});
        infos_chain.push_back(pi);
        items_chain.push_back(PlanItem{{{r_y, false}, {r_stream, true}, {r_es, false}}, true, 0});
        infos_chain.push_back(ui);
    }
    const auto bp_ind = plan_levels(items_ind, 4);
    const auto f_ind = find_tails(items_ind, infos_ind, true);
    std::vector<int> orig_ind;
    const auto ai_ind = apply_tails(items_ind, infos_ind, f_ind, orig_ind);
    const auto ap_ind = plan_levels(ai_ind, 4);
    CHECK(f_ind.size() == 28 && items_ind.size() - ai_ind.size() == 28 && bp_ind.levels == 14 && ap_ind.levels == 7,
          "expected ind width=4: 28 fusions, 14->7 barriers (got f=%zu %d->%d)", f_ind.size(), bp_ind.levels, ap_ind.levels);

    const auto bp_ch = plan_levels(items_chain, 4);
    const auto f_ch = find_tails(items_chain, infos_chain, true);
    std::vector<int> orig_ch;
    const auto ai_ch = apply_tails(items_chain, infos_chain, f_ch, orig_ch);
    const auto ap_ch = plan_levels(ai_ch, 4);
    CHECK(f_ch.size() == 28 && items_chain.size() - ai_ch.size() == 28 && bp_ch.levels - ap_ch.levels == 28,
          "expected chained G1+G2: 28 fusions, -28 nodes, -28 barriers (got f=%zu %d->%d)", f_ch.size(), bp_ch.levels, ap_ch.levels);
    std::printf("Graph pass G1(12)+G2(16): %zu fusions, chained nodes %zu -> %zu, barriers %d -> %d (ind width=4: %d -> %d)\n",
                f_ch.size(), items_chain.size(), ai_ch.size(), bp_ch.levels, ap_ch.levels, bp_ind.levels, ap_ind.levels);

    // Fail-closed check: mismatched d_early_stop must reject fusion for G1 & G2.
    std::vector<PlanItem> items_bad = {items_chain[0], items_chain[1]};
    std::vector<TailInfo> infos_bad = {infos_chain[0], infos_chain[1]};
    infos_bad[1].early_stop = nullptr;
    CHECK(find_tails(items_bad, infos_bad, true).empty(), "G1 must fail closed on d_early_stop mismatch");
    infos_bad[1].update_kind = TailUpdateKind::WriteOnly;
    CHECK(find_tails(items_bad, infos_bad, true).empty(), "G2 must fail closed on d_early_stop mismatch");
}

static void test_win2_kernels_bitexact() {
    constexpr int H = kWideResTailH, R = kWideResTailStreams;
    std::mt19937 g(12345);
    std::normal_distribution<float> N(0.f, 1.f);
    auto fill_vec = [&](std::vector<float>& v, size_t n, float s) {
        v.resize(n);
        for (auto& x : v) x = N(g) * s;
    };

    // 1. G2 WriteOnly bit-exact vs wide_res_write_f4_fp24_kernel<3, false> (24 cases)
    for (int k = 0; k < 24; ++k) {
        const bool extra = (k & 1) != 0;
        const int M = 1 + (k % 4);
        const float scale = k < 8 ? 1.f : (k < 16 ? 1e-18f : 1e17f);
        const size_t n = size_t(M) * H;
        std::vector<uint16_t> hi0(n * R);
        std::vector<uint8_t> lo0(n * R);
        for (size_t i = 0; i < n * R; ++i) nemochonk::wide_res_fp32_to_fp24_rne(N(g) * scale, hi0[i], lo0[i]);
        std::vector<float> up, ex, wl, retl;
        fill_vec(up, n, scale); fill_vec(ex, n, scale * 0.3f);
        fill_vec(wl, R, 2.f); fill_vec(retl, R, 3.f);

        auto hi_ref = hi0, hi_got = hi0;
        auto lo_ref = lo0, lo_got = lo0;
        ref_write_only_fp24(hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                            wl.data(), retl.data(), 0.25f, M, H, R);
        WideResTail t{};
        t.streams_hi = hi_got.data(); t.streams_lo = lo_got.data();
        t.update = up.data(); t.extra_update = extra ? ex.data() : nullptr;
        t.write_logit = wl.data(); t.retention_logit = retl.data();
        t.max_forget = 0.25f; t.rows = M; t.H = H;
        lanes::run(256, {0, 0, 0}, [&] { wide_res_rows::run(t, 0, M); });
        CHECK(hi_ref == hi_got && lo_ref == lo_got, "G2 write_only mismatch k=%d", k);
    }

    // 2. G1 Decensor bit-exact vs write_decensor_and_dual_read_h3072_r3_fp24_row (<T,T>, <T,F>, <F,F>)
    int dec_fired = 0;
    for (int mode = 0; mode < 3; ++mode) {
        const bool has1 = (mode < 2);
        const bool has2 = (mode == 0);
        for (int M = 1; M <= 4; ++M) {
            const bool extra = (M & 1) == 0;
            const size_t n = size_t(M) * H;
            const int K = 2;
            std::vector<uint16_t> hi0(n * R);
            std::vector<uint8_t> lo0(n * R);
            for (size_t i = 0; i < n * R; ++i) nemochonk::wide_res_fp32_to_fp24_rne(N(g) + 0.5f, hi0[i], lo0[i]);
            std::vector<float> up, ex, wl, retl, r1, r2, n1, n2, dirs, taus;
            fill_vec(up, n, 1.f); fill_vec(ex, n, 0.4f);
            fill_vec(wl, R, 1.5f); fill_vec(retl, R, 1.0f);
            fill_vec(r1, R, 1.5f); fill_vec(r2, R, 1.5f);
            fill_vec(n1, H, 1.f); fill_vec(n2, H, 1.f);
            fill_vec(dirs, size_t(K) * H, 0.05f);
            taus = {-100.0f, -100.0f}; // guarantee excess > 0 so decensor path actually fires!
            float layer_w = 0.8f, mode_s = 1.0f;

            auto hi_ref = hi0, hi_got = hi0;
            auto lo_ref = lo0, lo_got = lo0;
            std::vector<float> o1_ref(n, -9.f), o2_ref(n, -9.f), o1_got(n, -9.f), o2_got(n, -9.f);

            for (int m = 0; m < M; ++m) {
                lanes::run(256, {m, 0, 0}, [&] {
                    if (has2)
                        nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, true, 4>(
                            hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                            wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f,
                            r1.data(), n1.data(), o1_ref.data(), r2.data(), n2.data(), o2_ref.data(), m, 1e-6f);
                    else if (has1)
                        nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, false, 4>(
                            hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                            wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f,
                            r1.data(), n1.data(), o1_ref.data(), nullptr, nullptr, nullptr, m, 1e-6f);
                    else
                        nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<false, false, 4>(
                            hi_ref.data(), lo_ref.data(), up.data(), extra ? ex.data() : nullptr,
                            wl.data(), retl.data(), 0.25f, dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, 1e-6f);
                });
            }

            WideResTailSlot slot{};
            slot.dec = {dirs.data(), taus.data(), &layer_w, &mode_s, K, 1.0f};
            WideResTail t{};
            t.arrivals = &slot.arrivals;
            t.streams_hi = hi_got.data(); t.streams_lo = lo_got.data();
            t.update = up.data(); t.extra_update = extra ? ex.data() : nullptr;
            t.write_logit = wl.data(); t.retention_logit = retl.data();
            t.read_logit1 = has1 ? r1.data() : nullptr; t.norm_w1 = has1 ? n1.data() : nullptr; t.out1 = has1 ? o1_got.data() : nullptr;
            t.read_logit2 = has2 ? r2.data() : nullptr; t.norm_w2 = has2 ? n2.data() : nullptr; t.out2 = has2 ? o2_got.data() : nullptr;
            t.max_forget = 0.25f; t.eps = 1e-6f; t.rows = M; t.H = kWideResTailHDecensor;
            t.total = extra ? 48 : 24;

            // Shuffled arrival counter test
            std::vector<int> order(static_cast<size_t>(t.total));
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), g);
            auto up_in = up, ex_in = ex;
            std::fill(up.begin(), up.end(), 1e9f);
            if (extra) std::fill(ex.begin(), ex.end(), 1e9f);
            for (size_t i = 0; i < order.size(); ++i) {
                const auto& src = order[i] < 24 ? up_in : ex_in;
                auto& dst = order[i] < 24 ? up : ex;
                const int col = (order[i] % 24) * 128;
                lanes::run(256, {0, 0, 0}, [&] {
                    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
                    if (warp < M) std::memcpy(&dst[size_t(warp) * H + size_t(col + lane * 4)],
                                              &src[size_t(warp) * H + size_t(col + lane * 4)], 16);
                    wide_res_rows::arrive_and_run_decensor(t);
                });
                if (i + 1 < order.size()) CHECK(hi_got == hi0 && slot.arrivals == i + 1, "G1 fired early");
            }
            CHECK(slot.arrivals == 0u, "G1 counter did not reset");
            CHECK(slot.dec.dirs == dirs.data() && slot.dec.K == K && slot.dec.threshold_scale == 1.0f, "G1 desc corrupted");
            CHECK(hi_ref == hi_got && lo_ref == lo_got, "G1 planes mismatch mode=%d M=%d", mode, M);
            CHECK(std::memcmp(o1_ref.data(), o1_got.data(), n * 4) == 0, "G1 out1 mismatch mode=%d M=%d", mode, M);
            CHECK(std::memcmp(o2_ref.data(), o2_got.data(), n * 4) == 0, "G1 out2 mismatch mode=%d M=%d", mode, M);

            // Confirm decensor actually changed streams compared to non-decensor write-only!
            auto hi_nd = hi0; auto lo_nd = lo0;
            ref_write_only_fp24(hi_nd.data(), lo_nd.data(), up_in.data(), extra ? ex_in.data() : nullptr,
                                wl.data(), retl.data(), 0.25f, M, H, R);
            if (hi_got != hi_nd || lo_got != lo_nd) ++dec_fired;
        }
    }
    CHECK(dec_fired == 12, "expected decensor to fire in all 12 G1 cases, fired=%d", dec_fired);

    // 3. G3 single-pass dual-read bit-exact vs two-pass read for M=1,2,4,7,8
    for (int M : {1, 2, 4, 7, 8}) {
        const size_t n = size_t(M) * H;
        std::vector<uint16_t> hi(n * R);
        std::vector<uint8_t> lo(n * R);
        for (size_t i = 0; i < n * R; ++i) nemochonk::wide_res_fp32_to_fp24_rne(N(g), hi[i], lo[i]);
        std::vector<float> r1, r2, n1, n2;
        fill_vec(r1, R, 2.f); fill_vec(r2, R, 2.f); fill_vec(n1, H, 1.f); fill_vec(n2, H, 1.f);
        std::vector<float> o1_1(n), o2_1(n), o1_2(n), o2_2(n);
        ref_dual_read_single_pass(hi.data(), lo.data(), r1.data(), n1.data(), o1_1.data(), r2.data(), n2.data(), o2_1.data(), M, H, R, 1e-6f);
        ref_single_read_fp24(hi.data(), lo.data(), r1.data(), n1.data(), o1_2.data(), M, H, R, 1e-6f);
        ref_single_read_fp24(hi.data(), lo.data(), r2.data(), n2.data(), o2_2.data(), M, H, R, 1e-6f);
        CHECK(std::memcmp(o1_1.data(), o1_2.data(), n * 4) == 0 &&
              std::memcmp(o2_1.data(), o2_2.data(), n * 4) == 0,
              "G3 dual-read mismatch M=%d", M);
    }
}

static void test_win3_mtp_topk_override() {
    CHECK(ref_resolve_mtp_topk(-5, 10) == 10, "negative -> default");
    CHECK(ref_resolve_mtp_topk(0, 10) == 10, "0 -> default");
    CHECK(ref_resolve_mtp_topk(1, 10) == 1, "1 -> 1");
    CHECK(ref_resolve_mtp_topk(4, 10) == 4, "4 -> 4");
    CHECK(ref_resolve_mtp_topk(6, 10) == 6, "6 -> 6");
    CHECK(ref_resolve_mtp_topk(10, 10) == 10, "10 -> 10");
    CHECK(ref_resolve_mtp_topk(99, 10) == 10, "99 -> clamped 10");
    CHECK(ref_resolve_mtp_topk(9, 8) == 8, "override > model_topk -> model_topk");

    // Simulate M=1 MoE aggregation: K=k_mtp direct vs K=10 with slots [k_mtp..9] invalidated (-1, 0.0f).
    constexpr int E = 64, L = 128, FULL_K = 10;
    std::mt19937 g(77);
    std::normal_distribution<float> N(0.f, 1.f);
    std::vector<std::vector<float>> expert_out(E, std::vector<float>(L));
    for (int e = 0; e < E; ++e) for (int d = 0; d < L; ++d) expert_out[e][d] = N(g);
    std::vector<int32_t> ids_full(FULL_K);
    std::vector<float> raw_w(FULL_K);
    for (int k = 0; k < FULL_K; ++k) { ids_full[k] = k * 3; raw_w[k] = std::exp(-0.2f * k); }

    for (int k_mtp : {1, 4, 6, 10}) {
        std::vector<int32_t> ids_masked(FULL_K, -1);
        std::vector<float> w_masked(FULL_K, 0.0f);
        float sum = 0.0f;
        for (int k = 0; k < k_mtp; ++k) sum += raw_w[k];
        for (int k = 0; k < k_mtp; ++k) { ids_masked[k] = ids_full[k]; w_masked[k] = raw_w[k] / sum; }
        std::vector<float> y_direct(L, 0.0f), y_masked(L, 0.0f);
        for (int k = 0; k < k_mtp; ++k)
            for (int d = 0; d < L; ++d) y_direct[d] += w_masked[k] * expert_out[ids_masked[k]][d];
        for (int k = 0; k < FULL_K; ++k) {
            const int e = ids_masked[k];
            if (e < 0 || e >= E) continue;
            for (int d = 0; d < L; ++d) y_masked[d] += w_masked[k] * expert_out[e][d];
        }
        CHECK(std::memcmp(y_direct.data(), y_masked.data(), L * 4) == 0,
              "Win #3 direct K=%d vs masked full-K mismatch", k_mtp);
    }
}

int main() {
    test_settings_registry();
    test_win1_lpt_desc();
    test_win2_graph_matching();
    test_win2_kernels_bitexact();
    test_win3_mtp_topk_override();
    std::printf("%s: %ld checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
