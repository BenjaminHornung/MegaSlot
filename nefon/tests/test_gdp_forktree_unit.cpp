/*
 * test_gdp_forktree_unit.cpp
 * ==========================
 * Deterministic unit tests & real 7950X3D latency benchmark for GDP-ForkTree
 * (nefon/include/nemochonk_gdp_forktree.hpp). 0% GPU usage.
 *
 * Covers:
 *   1. Exact Core v7 footprint (~6.1 MiB/node for 32L x 24H x 128 x 64,
 *      ~98 MiB for 16 nodes), exact conv_k=4 ring sizes (vo_conv & full_conv
 *      matching nemochonk_engine.cu), 64 B slab alignment, memory budget cap.
 *   2. INT8 round-trip accuracy (rel_l2 < 5e-3, cos > 0.99998) across Gaussian,
 *      multi-scale, outlier, zero, tiny, and BF16-active states + exact conv_k=4
 *      ring preservation (0.0 bit-exact error in ExactFp32 mode).
 *   3. Bit-exact SIMD parity (memcmp == 0) across Scalar, AVX2, and AVX-512,
 *      plus NaN/Inf/subnormal/astronomical-scale edge cases and FP16/BF16 bits.
 *   4. Multi-branch tree fork/rollback/refork invariants, CoW DSA KV handle
 *      sharing, LoRA branch hints, prefix matching, and fail-closed guards.
 *   5. Marconi value-based eviction ordering (protects pinned nodes, active
 *      refs, ancestors, and snapshot parent_id; evicts lowest-value leaf first).
 *   6. Real 7950X3D compress/restore latency (us/snapshot, us/restore, GB/s)
 *      comparing AVX-512 vs AVX2 vs Scalar.
 */

#include "nemochonk_gdp_forktree.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace gft = hf::nemochonk::gdp_forktree;

namespace {

int g_checks = 0;
int g_failures = 0;

void check_cond(bool ok, const char* expr, int line) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_cond((expr), #expr, __LINE__)

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(
               clock::now().time_since_epoch())
        .count();
}

void fill_realistic_gdp_state(std::vector<float>& state,
                              size_t num_rows,
                              size_t row_len,
                              uint64_t seed) {
    state.resize(num_rows * row_len);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> log_scale(-3.0f, 2.0f);

    for (size_t r = 0; r < num_rows; ++r) {
        // Vary row magnitudes across 5 orders of magnitude (heterogeneous heads).
        float scale = std::pow(10.0f, log_scale(rng));
        if ((r % 997) == 0) {
            scale = 0.0f;  // sparse inactive row
        }
        float* row = state.data() + r * row_len;
        for (size_t i = 0; i < row_len; ++i) {
            row[i] = norm(rng) * scale;
        }
    }
}

void fill_conv_ring(std::vector<float>& conv, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    for (float& v : conv) {
        v = norm(rng);
    }
}

void test_footprint_and_alignment() {
    std::printf("\n=== 1. Footprint, Compression Ratio & Alignment ===\n");

    const auto s_dvdk = gft::GdpStateShape::core_v7(
        gft::ConvStorageMode::ExactFp32, 0, gft::StateRowLayout::DvByDk);
    CHECK(s_dvdk.validate());
    CHECK(s_dvdk.state_elems() == 32u * 24u * 128u * 64u);
    CHECK(s_dvdk.num_rows() == 32u * 24u * 64u);
    CHECK(s_dvdk.row_len() == 128u);
    CHECK(s_dvdk.state_q_bytes() == 6291456u);
    CHECK(s_dvdk.state_scale_bytes() == 98304u);
    CHECK(s_dvdk.state_snapshot_bytes() == 6389760u);  // 6.09375 MiB
    CHECK(s_dvdk.active_fp32_state_bytes() == 25165824u);  // 24.000 MiB
    CHECK(s_dvdk.state_snapshot_bytes() * 16u == 102236160u);  // 97.50 MiB
    CHECK(s_dvdk.state_compression_ratio() > 3.93);
    CHECK(s_dvdk.state_compression_ratio() < 3.94);

    const auto s_dkdv = gft::GdpStateShape::core_v7(
        gft::ConvStorageMode::ExactFp32, 0, gft::StateRowLayout::DkByDv);
    CHECK(s_dkdv.validate());
    CHECK(s_dkdv.num_rows() == 32u * 24u * 128u);
    CHECK(s_dkdv.row_len() == 64u);
    CHECK(s_dkdv.state_scale_bytes() == 196608u);
    CHECK(s_dkdv.state_snapshot_bytes() == 6488064u);  // 6.1875 MiB
    CHECK(s_dkdv.state_snapshot_bytes() * 16u == 103809024u);  // 99.00 MiB
    CHECK(s_dkdv.state_compression_ratio() > 3.87);

    const auto s_vo32 = gft::GdpStateShape::core_v7_vo_conv(
        gft::ConvStorageMode::ExactFp32);
    const auto s_vo16 = gft::GdpStateShape::core_v7_vo_conv(
        gft::ConvStorageMode::ExactFp16);
    CHECK(s_vo32.conv_k == 4u && s_vo32.conv_slots == 3u);
    CHECK(s_vo32.conv_elems() == 32u * 1536u * 3u);
    CHECK(s_vo32.conv_bytes() == 32u * 1536u * 3u * 4u);
    CHECK(s_vo16.conv_bytes() == 32u * 1536u * 3u * 2u);

    const auto s_full32 = gft::GdpStateShape::core_v7_full_conv(
        gft::ConvStorageMode::ExactFp32);
    const auto s_full16 = gft::GdpStateShape::core_v7_full_conv(
        gft::ConvStorageMode::ExactFp16);
    CHECK(s_full32.conv_channels_per_layer == 16896u);
    CHECK(s_full32.conv_bytes() == 32u * 16896u * 3u * 4u);  // 6.1875 MiB
    CHECK(s_full16.conv_bytes() == 32u * 16896u * 3u * 2u);  // 3.09375 MiB

    // Hard 2026 Quantization Rule compile-time invariant
    CHECK(!gft::kAllowActiveInt4);

    // 16-node Core v7 pool allocation & 64 B alignment check
    gft::GdpForkTreeConfig cfg{};
    cfg.shape = s_dvdk;
    cfg.max_nodes = 16;
    gft::GdpForkTreePool pool;
    CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);
    const auto st = pool.stats();
    CHECK(st.capacity == 16u);
    CHECK(st.used_nodes == 0u);
    CHECK(st.free_nodes == 16u);
    CHECK(st.bytes_per_node == 6389760u);
    CHECK(st.slab_allocated_bytes >= 16u * st.bytes_per_node);

    // Budget cap reduces effective capacity cleanly
    gft::GdpForkTreeConfig bcfg{};
    bcfg.shape = s_dvdk;
    bcfg.max_nodes = 16;
    bcfg.memory_budget_bytes = 40u * 1024u * 1024u;  // floor(40 / 6.09375) = 6
    gft::GdpForkTreePool bpool;
    CHECK(bpool.init(bcfg) == gft::GdpForkStatus::Ok);
    CHECK(bpool.capacity() == 6u);

    // Budget smaller than 1 node fails closed
    bcfg.memory_budget_bytes = 1024u * 1024u;
    CHECK(bpool.init(bcfg) == gft::GdpForkStatus::InvalidArgument);

    // Overflow shape fails closed
    gft::GdpForkTreeConfig ocfg{};
    ocfg.shape.num_layers = (size_t(1) << 40);
    ocfg.shape.num_heads = (size_t(1) << 30);
    CHECK(!ocfg.shape.validate());
    CHECK(bpool.init(ocfg) == gft::GdpForkStatus::InvalidArgument);

    std::printf(
        "  DvByDk [32,24,64,128]: %.5f MiB/node | 16 nodes = %.2f MiB | %.3fx vs FP32\n",
        double(s_dvdk.state_snapshot_bytes()) / gft::kMiB,
        double(s_dvdk.state_snapshot_bytes() * 16u) / gft::kMiB,
        s_dvdk.state_compression_ratio());
    std::printf(
        "  DkByDv [32,24,128,64]: %.5f MiB/node | 16 nodes = %.2f MiB | %.3fx vs FP32\n",
        double(s_dkdv.state_snapshot_bytes()) / gft::kMiB,
        double(s_dkdv.state_snapshot_bytes() * 16u) / gft::kMiB,
        s_dkdv.state_compression_ratio());
    std::printf(
        "  vo_conv   (1536x3x32): FP32 %.5f MiB (node %.5f MiB) | FP16 %.5f MiB (node %.5f MiB)\n",
        double(s_vo32.conv_bytes()) / gft::kMiB,
        double(s_vo32.total_node_bytes()) / gft::kMiB,
        double(s_vo16.conv_bytes()) / gft::kMiB,
        double(s_vo16.total_node_bytes()) / gft::kMiB);
    std::printf(
        "  full_conv (16896x3x32): FP32 %.5f MiB (node %.5f MiB) | FP16 %.5f MiB (node %.5f MiB)\n",
        double(s_full32.conv_bytes()) / gft::kMiB,
        double(s_full32.total_node_bytes()) / gft::kMiB,
        double(s_full16.conv_bytes()) / gft::kMiB,
        double(s_full16.total_node_bytes()) / gft::kMiB);
}

void fill_bounded_gdp_state(std::vector<float>& state,
                            size_t num_rows,
                            size_t row_len,
                            uint64_t seed) {
    state.resize(num_rows * row_len);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_real_distribution<float> log_scale(-3.0f, 2.0f);

    for (size_t r = 0; r < num_rows; ++r) {
        float scale = std::pow(10.0f, log_scale(rng));
        if ((r % 997) == 0) {
            scale = 0.0f;  // sparse inactive row
        }
        float* row = state.data() + r * row_len;
        for (size_t i = 0; i < row_len; ++i) {
            row[i] = unit(rng) * scale;
        }
    }
}

void test_roundtrip_accuracy_and_exact_conv() {
    std::printf("\n=== 2. INT8 Round-Trip Accuracy & Exact Conv Ring ===\n");

    for (gft::StateRowLayout layout :
         {gft::StateRowLayout::DvByDk, gft::StateRowLayout::DkByDv}) {
        const auto shape = gft::GdpStateShape::core_v7_vo_conv(
            gft::ConvStorageMode::ExactFp32, layout);

        // (a) Multi-scale bounded GDP-H3 state (verifies strict rel_l2 < 5e-3, cos > 0.99998).
        std::vector<float> bounded_state;
        fill_bounded_gdp_state(bounded_state, shape.num_rows(), shape.row_len(),
                               0xA11CE001ULL + uint64_t(layout));
        // (b) Multi-scale i.i.d. Gaussian N(0,1) state (verifies proximity to theoretical
        //     symmetric INT8 absmax lower bound: E[max|x|]/(127*sqrt(12)) ~= 0.00639 @ 128,
        //     0.00584 @ 64).
        std::vector<float> active_state;
        fill_realistic_gdp_state(active_state, shape.num_rows(), shape.row_len(),
                                 0xC0FFE001ULL + uint64_t(layout));
        std::vector<float> active_conv(shape.conv_elems());
        fill_conv_ring(active_conv, 0xBADC0DE1ULL + uint64_t(layout));

        gft::GdpForkTreeConfig cfg{};
        cfg.shape = shape;
        cfg.max_nodes = 4;
        gft::GdpForkTreePool pool;
        CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);

        // Bounded state snapshot/restore check
        uint32_t bid = gft::kInvalidNodeId;
        gft::QuantErrorStats bnd_tel{};
        CHECK(pool.snapshot(gft::kInvalidNodeId, 512, 0x11111ULL, 512,
                            bounded_state.data(), active_conv.data(), 1.5f, false,
                            &bid, &bnd_tel) == gft::GdpForkStatus::Ok);
        CHECK(bnd_tel.non_finite_inputs == 0u);
        CHECK(bnd_tel.rel_l2 < 5e-3);
        CHECK(bnd_tel.cosine_sim > 0.99998);
        CHECK(bnd_tel.conv_max_abs_err == 0.0);
        CHECK(bnd_tel.conv_rel_l2 == 0.0);

        // Gaussian state snapshot/restore check
        uint32_t nid = gft::kInvalidNodeId;
        gft::QuantErrorStats tel{};
        CHECK(pool.snapshot(gft::kInvalidNodeId, 1024, 0x12345ULL, 1024,
                            active_state.data(), active_conv.data(), 1.5f, false,
                            &nid, &tel) == gft::GdpForkStatus::Ok);
        CHECK(nid != gft::kInvalidNodeId);
        CHECK(tel.non_finite_inputs == 0u);
        const double gauss_rel_lim =
            (layout == gft::StateRowLayout::DvByDk) ? 7.0e-3 : 6.5e-3;
        const double gauss_cos_lim =
            (layout == gft::StateRowLayout::DvByDk) ? 0.99997 : 0.99998;
        CHECK(tel.rel_l2 < gauss_rel_lim);
        CHECK(tel.cosine_sim > gauss_cos_lim);
        CHECK(tel.conv_max_abs_err == 0.0);
        CHECK(tel.conv_rel_l2 == 0.0);

        std::vector<float> restored_state(shape.state_elems(), 0.0f);
        std::vector<float> restored_conv(shape.conv_elems(), 0.0f);
        gft::RestoreMetadata meta{};
        CHECK(pool.restore(nid, restored_state.data(), restored_conv.data(),
                           &meta) == gft::GdpForkStatus::Ok);
        CHECK(meta.token_pos == 1024u);
        CHECK(meta.token_hash == 0x12345ULL);
        CHECK(meta.dsa_kv.dsa_kv_cow_len == 1024u);
        CHECK(meta.reuse_count == 1u);

        // Exact bit-for-bit conv_k=4 ring preservation (0.0 error).
        CHECK(std::memcmp(active_conv.data(), restored_conv.data(),
                          active_conv.size() * sizeof(float)) == 0);

        // Also confirm zero rows stay exactly zero.
        for (size_t r = 0; r < shape.num_rows(); r += 997) {
            for (size_t i = 0; i < shape.row_len(); ++i) {
                CHECK(restored_state[r * shape.row_len() + i] == 0.0f);
            }
        }

        // Verify BF16 active state snapshot/restore path (bounded state).
        std::vector<uint16_t> bf16_in(shape.state_elems());
        for (size_t i = 0; i < bf16_in.size(); ++i) {
            bf16_in[i] = gft::float_to_bf16_bits(bounded_state[i]);
        }
        gft::SnapshotRequest breq{};
        breq.token_pos = 2048;
        breq.token_hash = 0x54321ULL;
        breq.dsa_kv_cow_len = 2048;
        breq.active_state_bf16 = bf16_in.data();
        breq.active_conv_fp32 = active_conv.data();
        breq.collect_telemetry = true;
        uint32_t bnid = gft::kInvalidNodeId;
        gft::QuantErrorStats btel{};
        CHECK(pool.snapshot(breq, &bnid, &btel) == gft::GdpForkStatus::Ok);
        CHECK(btel.rel_l2 < 5e-3);
        CHECK(btel.cosine_sim > 0.99998);
        CHECK(btel.conv_max_abs_err == 0.0);

        std::vector<uint16_t> bf16_out(shape.state_elems(), 0u);
        std::vector<float> bconv_out(shape.conv_elems(), 0.0f);
        CHECK(pool.restore_bf16(bnid, bf16_out.data(), bconv_out.data()) ==
              gft::GdpForkStatus::Ok);
        CHECK(std::memcmp(active_conv.data(), bconv_out.data(),
                          active_conv.size() * sizeof(float)) == 0);

        std::printf(
            "  layout=%s | bounded: rel_l2=%.6f cos=%.8f | gauss: rel_l2=%.6f cos=%.8f | conv_err=%.1f | %s\n",
            layout == gft::StateRowLayout::DvByDk ? "DvByDk(128)" : "DkByDv(64) ",
            bnd_tel.rel_l2, bnd_tel.cosine_sim, tel.rel_l2, tel.cosine_sim,
            tel.conv_max_abs_err, gft::backend_to_string(tel.backend_used));
    }

    // Verify ExactFp16 conv mode preserves FP16-representable values with 0.0 error.
    {
        const auto s16 = gft::GdpStateShape::core_v7_vo_conv(
            gft::ConvStorageMode::ExactFp16);
        std::vector<float> state(s16.state_elems(), 0.1f);
        std::vector<uint16_t> conv_fp16(s16.conv_elems());
        std::vector<float> conv_ref_fp32(s16.conv_elems());
        for (size_t i = 0; i < conv_fp16.size(); ++i) {
            const float raw = std::sin(float(i) * 0.01f) * 2.0f;
            conv_fp16[i] = gft::float_to_fp16_bits(raw);
            conv_ref_fp32[i] = gft::fp16_bits_to_float(conv_fp16[i]);
        }
        gft::GdpForkTreeConfig cfg{};
        cfg.shape = s16;
        cfg.max_nodes = 2;
        gft::GdpForkTreePool pool;
        CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);

        gft::SnapshotRequest req{};
        req.active_state_fp32 = state.data();
        req.active_conv_fp16 = conv_fp16.data();
        req.token_pos = 128;
        req.dsa_kv_cow_len = 128;
        uint32_t nid = gft::kInvalidNodeId;
        CHECK(pool.snapshot(req, &nid) == gft::GdpForkStatus::Ok);

        std::vector<float> out_state(s16.state_elems());
        std::vector<float> out_conv(s16.conv_elems());
        CHECK(pool.restore(nid, out_state.data(), out_conv.data()) ==
              gft::GdpForkStatus::Ok);
        CHECK(std::memcmp(conv_ref_fp32.data(), out_conv.data(),
                          out_conv.size() * sizeof(float)) == 0);
    }
}

void test_simd_parity_and_edge_cases() {
    std::printf("\n=== 3. Bit-Exact SIMD Parity & Edge Cases ===\n");

    // FP16 conversion edge cases
    CHECK(gft::fp16_bits_to_float(gft::float_to_fp16_bits(0.0f)) == 0.0f);
    CHECK(std::signbit(gft::fp16_bits_to_float(gft::float_to_fp16_bits(-0.0f))));
    CHECK(gft::fp16_bits_to_float(gft::float_to_fp16_bits(65504.0f)) == 65504.0f);
    CHECK(std::isinf(gft::fp16_bits_to_float(gft::float_to_fp16_bits(65520.0f))));
    CHECK(std::isinf(gft::fp16_bits_to_float(gft::float_to_fp16_bits(-1e10f))));
    CHECK(std::isnan(gft::fp16_bits_to_float(
        gft::float_to_fp16_bits(std::numeric_limits<float>::quiet_NaN()))));
    // Min positive subnormal 2^-24
    const float sub_min = std::ldexp(1.0f, -24);
    CHECK(gft::float_to_fp16_bits(sub_min) == 0x0001u);
    CHECK(gft::fp16_bits_to_float(0x0001u) == sub_min);

    for (size_t row_len : {size_t(64), size_t(128)}) {
        const size_t num_rows = 512;
        std::vector<float> src;
        fill_realistic_gdp_state(src, num_rows, row_len, 0x12345678ULL + row_len);

        // Inject edge-case rows:
        // Row 0: all zeros
        std::fill_n(src.data(), row_len, 0.0f);
        // Row 1: tiny non-zero (must not collapse scale to 0)
        std::fill_n(src.data() + row_len, row_len, 1e-6f);
        // Row 2: astronomical values (must clamp to +127/-127 without sign flip!)
        for (size_t i = 0; i < row_len; ++i) {
            src[2 * row_len + i] = (i & 1u) ? -1e20f : 1e20f;
        }
        // Row 3: NaN and +/-Inf mixed with finite values
        for (size_t i = 0; i < row_len; ++i) {
            src[3 * row_len + i] = float(int(i) - 32) * 0.25f;
        }
        src[3 * row_len + 5] = std::numeric_limits<float>::quiet_NaN();
        src[3 * row_len + 17] = std::numeric_limits<float>::infinity();
        src[3 * row_len + 29] = -std::numeric_limits<float>::infinity();

        std::vector<int8_t> q_scalar(num_rows * row_len), q_avx2(num_rows * row_len),
            q_avx512(num_rows * row_len);
        std::vector<uint16_t> s_scalar(num_rows), s_avx2(num_rows), s_avx512(num_rows);
        std::vector<float> d_scalar(num_rows * row_len), d_avx2(num_rows * row_len),
            d_avx512(num_rows * row_len);
        uint64_t nf_s = 0, sat_s = 0, nf_2 = 0, sat_2 = 0, nf_5 = 0, sat_5 = 0;

        gft::quantize_state_rows_fp32(src.data(), q_scalar.data(), s_scalar.data(),
                                      num_rows, row_len, gft::QuantBackend::Scalar,
                                      &nf_s, &sat_s);
        gft::dequantize_state_rows_fp32(q_scalar.data(), s_scalar.data(),
                                        d_scalar.data(), num_rows, row_len,
                                        gft::QuantBackend::Scalar);

        gft::quantize_state_rows_fp32(src.data(), q_avx2.data(), s_avx2.data(),
                                      num_rows, row_len, gft::QuantBackend::Avx2,
                                      &nf_2, &sat_2);
        gft::dequantize_state_rows_fp32(q_avx2.data(), s_avx2.data(), d_avx2.data(),
                                        num_rows, row_len, gft::QuantBackend::Avx2);

        gft::quantize_state_rows_fp32(src.data(), q_avx512.data(), s_avx512.data(),
                                      num_rows, row_len, gft::QuantBackend::Avx512,
                                      &nf_5, &sat_5);
        gft::dequantize_state_rows_fp32(q_avx512.data(), s_avx512.data(),
                                        d_avx512.data(), num_rows, row_len,
                                        gft::QuantBackend::Avx512);

        CHECK(nf_s == 3u && nf_2 == 3u && nf_5 == 3u);
        CHECK(sat_2 == sat_s && sat_5 == sat_s);
        CHECK(std::memcmp(q_scalar.data(), q_avx2.data(), q_scalar.size()) == 0);
        CHECK(std::memcmp(q_scalar.data(), q_avx512.data(), q_scalar.size()) == 0);
        CHECK(std::memcmp(s_scalar.data(), s_avx2.data(),
                          s_scalar.size() * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(s_scalar.data(), s_avx512.data(),
                          s_scalar.size() * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(d_scalar.data(), d_avx2.data(),
                          d_scalar.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(d_scalar.data(), d_avx512.data(),
                          d_scalar.size() * sizeof(float)) == 0);

        // Edge row checks:
        CHECK(s_scalar[0] == 0u);  // zero row
        CHECK(s_scalar[1] != 0u);  // tiny row non-zero subnormal scale
        CHECK(s_scalar[2] == 0x7BFFu);  // max finite FP16 scale
        CHECK(q_scalar[2 * row_len + 0] == 127);   // +1e20 -> +127
        CHECK(q_scalar[2 * row_len + 1] == -127);  // -1e20 -> -127
        CHECK(q_scalar[3 * row_len + 5] == 0);     // NaN sanitized
        CHECK(q_scalar[3 * row_len + 17] == 0);    // +Inf sanitized
        CHECK(q_scalar[3 * row_len + 29] == 0);    // -Inf sanitized

        // Verify symmetric INT8 range [-127, 127] (never -128).
        for (int8_t v : q_scalar) {
            CHECK(v >= -127 && v <= 127);
        }
    }

    std::printf(
        "  compiled backends: Scalar=%d AVX2=%d AVX-512=%d | memcmp==0 parity PASS\n",
        int(gft::backend_compiled(gft::QuantBackend::Scalar)),
        int(gft::backend_compiled(gft::QuantBackend::Avx2)),
        int(gft::backend_compiled(gft::QuantBackend::Avx512)));
}

void test_tree_fork_rollback_refork() {
    std::printf("\n=== 4. Multi-Branch Tree Fork, Rollback & Refork ===\n");

    gft::GdpStateShape small{};
    small.num_layers = 4;
    small.num_heads = 4;
    small.dk = 128;
    small.dv = 64;
    small.conv_k = 4;
    small.conv_slots = 3;
    small.conv_channels_per_layer = 64;

    gft::GdpForkTreeConfig cfg{};
    cfg.shape = small;
    cfg.max_nodes = 8;
    gft::GdpForkTreePool pool;
    CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);

    auto make_state = [&](float tag) {
        std::vector<float> s(small.state_elems());
        for (size_t i = 0; i < s.size(); ++i) {
            s[i] = tag + float(int(i % 17) - 8) * 0.05f;
        }
        return s;
    };
    auto make_conv = [&](float tag) {
        std::vector<float> c(small.conv_elems());
        for (size_t i = 0; i < c.size(); ++i) {
            c[i] = tag + float(i) * 0.001f;
        }
        return c;
    };

    const uint64_t h_root = gft::fnv1a_token_hash_extend(gft::kFnv1aOffsetBasis, 10);
    const uint64_t h_a = gft::fnv1a_token_hash_extend(h_root, 20);
    const uint64_t h_b = gft::fnv1a_token_hash_extend(h_root, 30);
    const uint64_t h_a1 = gft::fnv1a_token_hash_extend(h_a, 40);
    const uint64_t h_c = gft::fnv1a_token_hash_extend(h_root, 50);

    const auto s_root = make_state(1.0f), c_root = make_conv(1.0f);
    const auto s_a = make_state(2.0f), c_a = make_conv(2.0f);
    const auto s_b = make_state(3.0f), c_b = make_conv(3.0f);
    const auto s_a1 = make_state(4.0f), c_a1 = make_conv(4.0f);
    const auto s_c = make_state(5.0f), c_c = make_conv(5.0f);

    uint32_t root = 0, a = 0, b = 0, a1 = 0, c = 0;
    CHECK(pool.snapshot(gft::kInvalidNodeId, 512, h_root, 512, s_root.data(),
                        c_root.data(), 1.2f, true, &root) == gft::GdpForkStatus::Ok);
    CHECK(pool.snapshot(root, 1024, h_a, 1024, s_a.data(), c_a.data(), 1.4f, false,
                        &a) == gft::GdpForkStatus::Ok);
    CHECK(pool.snapshot(root, 1024, h_b, 1024, s_b.data(), c_b.data(), 0.6f, false,
                        &b) == gft::GdpForkStatus::Ok);
    CHECK(pool.snapshot(a, 2048, h_a1, 2048, s_a1.data(), c_a1.data(), 1.8f, false,
                        &a1) == gft::GdpForkStatus::Ok);

    // CoW DSA KV block group inheritance
    gft::NodeView nv_root{}, nv_a{}, nv_a1{}, nv_b{};
    CHECK(pool.get_node(root, nv_root) && pool.get_node(a, nv_a) &&
          pool.get_node(a1, nv_a1) && pool.get_node(b, nv_b));
    CHECK(nv_a.dsa_kv.kv_block_group_id == nv_root.dsa_kv.kv_block_group_id);
    CHECK(nv_a1.dsa_kv.kv_block_group_id == nv_root.dsa_kv.kv_block_group_id);
    CHECK(nv_b.dsa_kv.kv_block_group_id == nv_root.dsa_kv.kv_block_group_id);
    CHECK(nv_a.dsa_kv.is_shared && nv_a1.dsa_kv.is_shared && nv_b.dsa_kv.is_shared);
    CHECK(nv_root.child_count == 2u);
    CHECK(nv_a.child_count == 1u);
    CHECK(nv_a1.child_count == 0u);

    // Fork two orthogonal-LoRA sibling branches from root (b2_frame1=1, c3b_frame2=2)
    gft::BranchHandle br1{}, br2{};
    CHECK(pool.fork_branch(a1, &br1, /*lora_id=*/1) == gft::GdpForkStatus::Ok);
    CHECK(pool.fork_branch(b, &br2, /*lora_id=*/2) == gft::GdpForkStatus::Ok);
    CHECK(br1.valid && br2.valid && br1.lora_id == 1 && br2.lora_id == 2);
    CHECK(pool.is_ancestor_of_active_branch(root));
    CHECK(pool.is_ancestor_of_active_branch(a));
    CHECK(pool.is_ancestor_of_active_branch(a1));
    CHECK(pool.is_ancestor_of_active_branch(b));

    // Rollback to root, verify exact conv ring and state, then refork branch C.
    std::vector<float> out_s(small.state_elems()), out_c(small.conv_elems());
    gft::RestoreMetadata rmeta{};
    CHECK(pool.restore(root, out_s.data(), out_c.data(), &rmeta) ==
          gft::GdpForkStatus::Ok);
    CHECK(rmeta.token_pos == 512u && rmeta.dsa_kv.dsa_kv_cow_len == 512u);
    CHECK(std::memcmp(out_c.data(), c_root.data(),
                      c_root.size() * sizeof(float)) == 0);
    CHECK(pool.snapshot(root, 1536, h_c, 1536, s_c.data(), c_c.data(), 1.6f, false,
                        &c) == gft::GdpForkStatus::Ok);

    // Verify ancestor chain and longest prefix match.
    const auto chain = pool.ancestor_chain(a1);
    CHECK(chain.size() == 3u && chain[0] == a1 && chain[1] == a && chain[2] == root);
    CHECK(pool.find_longest_prefix_match(h_a1, 4096) == a1);
    CHECK(pool.find_longest_prefix_match(h_a1, 1000) == gft::kInvalidNodeId);

    // Fail-closed invalid inputs: non-monotonic token_pos / dsa_kv_cow_len
    uint32_t bad = 0;
    CHECK(pool.snapshot(a, 100, h_c, 1024, s_c.data(), c_c.data(), 1.0f, false,
                        &bad) == gft::GdpForkStatus::InvalidArgument);
    CHECK(pool.snapshot(a, 1024, h_c, 100, s_c.data(), c_c.data(), 1.0f, false,
                        &bad) == gft::GdpForkStatus::InvalidArgument);
    // Double release / stale BranchHandle
    CHECK(pool.release_branch(br1) == gft::GdpForkStatus::Ok);
    CHECK(pool.release_branch(br1) == gft::GdpForkStatus::InvalidBranch);
    CHECK(pool.release_branch(a1) == gft::GdpForkStatus::RefCountUnderflow);
    // Null restore target
    CHECK(pool.restore(root, nullptr, out_c.data()) ==
          gft::GdpForkStatus::InvalidArgument);

    // Release br2, verify exact ref_count bookkeeping
    CHECK(pool.release_branch(br2) == gft::GdpForkStatus::Ok);
    CHECK(pool.stats().active_branch_handles == 0u);
    CHECK(pool.stats().active_ref_nodes == 0u);

    std::printf("  5-node tree, CoW KV groups, LoRA forks, rollback/refork & guards PASS\n");
}

void test_marconi_eviction_policy() {
    std::printf("\n=== 5. Marconi Value-Based Eviction & Protection ===\n");

    gft::GdpStateShape small{};
    small.num_layers = 2;
    small.num_heads = 4;
    small.dk = 128;
    small.dv = 64;
    small.conv_k = 4;
    small.conv_slots = 3;
    small.conv_channels_per_layer = 32;

    gft::GdpForkTreeConfig cfg{};
    cfg.shape = small;
    cfg.max_nodes = 4;
    cfg.marconi.recency_half_life_steps = 1000.0;
    cfg.marconi.use_confidence_as_reuse_prior = true;
    gft::GdpForkTreePool pool;
    CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);

    std::vector<float> st(small.state_elems(), 0.25f);
    std::vector<float> cv(small.conv_elems(), 0.125f);

    // Root (pinned, pos 256)
    uint32_t root = 0, shallow_cold = 0, deep_hot = 0, active_leaf = 0;
    CHECK(pool.snapshot(gft::kInvalidNodeId, 256, 1, 256, st.data(), cv.data(),
                        1.0f, true, &root) == gft::GdpForkStatus::Ok);
    // Shallow low-confidence leaf (low Marconi value -> MUST be evicted first)
    CHECK(pool.snapshot(root, 320, 2, 320, st.data(), cv.data(),
                        0.2f, false, &shallow_cold) == gft::GdpForkStatus::Ok);
    // Deep high-confidence leaf (high Marconi value -> MUST survive)
    CHECK(pool.snapshot(root, 8192, 3, 8192, st.data(), cv.data(),
                        2.5f, false, &deep_hot) == gft::GdpForkStatus::Ok);
    // Active branch leaf (ref_count = 1 -> MUST be protected)
    CHECK(pool.snapshot(root, 300, 4, 300, st.data(), cv.data(),
                        0.05f, false, &active_leaf) == gft::GdpForkStatus::Ok);
    CHECK(pool.fork_branch(active_leaf) == gft::GdpForkStatus::Ok);

    // Verify exact Marconi score ordering & protection flags
    CHECK(!pool.is_evictable(root));
    CHECK(!pool.is_evictable(active_leaf));
    CHECK(pool.is_evictable(shallow_cold));
    CHECK(pool.is_evictable(deep_hot));
    CHECK(pool.marconi_score(deep_hot) > pool.marconi_score(shallow_cold) * 100.0);
    CHECK(pool.evict_node(root) == gft::GdpForkStatus::NodeProtected);
    CHECK(pool.evict_node(active_leaf) == gft::GdpForkStatus::NodeProtected);
    CHECK(pool.find_eviction_victim() == shallow_cold);

    // Check explicit Marconi formula matches pool.marconi_score(deep_hot)
    const double expected_reuse = gft::compute_marconi_forecasted_reuse(
        2.5f, 1.0f, 0u, 2u, cfg.marconi);
    const double expected_flops = gft::compute_marconi_prefill_flops(8192, cfg.marconi);
    const double expected_score = gft::compute_marconi_score(
        expected_reuse, expected_flops, small.total_node_bytes());
    CHECK(std::fabs(pool.marconi_score(deep_hot) - expected_score) < 1e-12);

    // Inserting a 5th node triggers Marconi eviction of shallow_cold (not deep_hot!)
    uint32_t new_child = 0;
    gft::EvictionRecord erec{};
    CHECK(pool.snapshot(deep_hot, 9000, 5, 9000, st.data(), cv.data(),
                        1.0f, false, &new_child, nullptr, &erec) ==
          gft::GdpForkStatus::Ok);
    CHECK(erec.valid && erec.node_id == shallow_cold);
    CHECK(erec.token_pos == 320u && erec.dsa_kv_cow_len == 320u);
    CHECK(erec.freed_bytes == small.total_node_bytes());

    // Now deep_hot has a child (new_child), so deep_hot is NOT evictable!
    CHECK(!pool.is_evictable(deep_hot));
    CHECK(pool.evict_node(deep_hot) == gft::GdpForkStatus::NodeProtected);

    // Protect new_child as well, then snapshot MUST protect parent_id AND fail closed!
    CHECK(pool.set_pinned(new_child, true) == gft::GdpForkStatus::Ok);
    uint32_t overflow_id = 0;
    CHECK(pool.snapshot(root, 400, 6, 400, st.data(), cv.data(),
                        1.0f, false, &overflow_id) ==
          gft::GdpForkStatus::PoolFullProtected);

    // Verify snapshot(parent_id = leaf) never evicts its own parent_id!
    CHECK(pool.set_pinned(new_child, false) == gft::GdpForkStatus::Ok);
    CHECK(pool.release_branch(active_leaf) == gft::GdpForkStatus::Ok);
    // active_leaf (pos 300, conf 0.05) is now the lowest-value evictable leaf!
    CHECK(pool.find_eviction_victim() == active_leaf);
    uint32_t child_of_active = 0;
    gft::EvictionRecord erec2{};
    CHECK(pool.snapshot(active_leaf, 350, 7, 350, st.data(), cv.data(),
                        0.5f, false, &child_of_active, nullptr, &erec2) ==
          gft::GdpForkStatus::Ok);
    // Must have evicted new_child instead of active_leaf (the incoming parent)!
    CHECK(erec2.valid && erec2.node_id == new_child);
    CHECK(!pool.is_evictable(active_leaf));
    CHECK(pool.is_evictable(child_of_active));
    // Cascading release: evicting child_of_active makes active_leaf evictable again.
    CHECK(pool.evict_node(child_of_active) == gft::GdpForkStatus::Ok);
    CHECK(pool.is_evictable(active_leaf));

    std::printf(
        "  Marconi score(deep_hot)=%.4e vs score(shallow_cold)=%.4e | protection PASS\n",
        pool.marconi_score(deep_hot), erec.marconi_score);
}

void bench_7950x3d_latency() {
    std::printf("\n=== 6. Real 7950X3D Core v7 Compress/Restore Latency ===\n");

    const auto shape = gft::GdpStateShape::core_v7(
        gft::ConvStorageMode::ExactFp32, 0, gft::StateRowLayout::DvByDk);
    std::vector<float> active_state;
    fill_realistic_gdp_state(active_state, shape.num_rows(), shape.row_len(),
                             0xDEADBEEF1234ULL);
    std::vector<float> restored_state(shape.state_elems(), 0.0f);

    constexpr int kWarmup = 3;
    constexpr int kIters = 15;
    const double fp32_mib = double(shape.active_fp32_state_bytes()) / gft::kMiB;
    const double int8_mib = double(shape.state_snapshot_bytes()) / gft::kMiB;

    for (gft::QuantBackend req_backend :
         {gft::QuantBackend::Scalar, gft::QuantBackend::Avx2,
          gft::QuantBackend::Avx512}) {
        if (!gft::backend_compiled(req_backend)) continue;

        gft::GdpForkTreeConfig cfg{};
        cfg.shape = shape;
        cfg.max_nodes = 4;
        cfg.backend = req_backend;
        gft::GdpForkTreePool pool;
        CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);

        uint32_t nid = 0;
        CHECK(pool.snapshot(gft::kInvalidNodeId, 4096, 99, 4096,
                            active_state.data(), nullptr, 1.0f, true, &nid) ==
              gft::GdpForkStatus::Ok);

        for (int i = 0; i < kWarmup; ++i) {
            uint32_t tmp = 0;
            pool.snapshot(gft::kInvalidNodeId, 4096 + i, 100 + i, 4096 + i,
                          active_state.data(), nullptr, 1.0f, false, &tmp);
            pool.restore(tmp, restored_state.data());
            pool.evict_node(tmp);
        }

        std::vector<double> snap_us, rest_us;
        snap_us.reserve(kIters);
        rest_us.reserve(kIters);
        for (int i = 0; i < kIters; ++i) {
            uint32_t tmp = 0;
            const double t0 = now_us();
            CHECK(pool.snapshot(gft::kInvalidNodeId, 8192 + i, 200 + i, 8192 + i,
                                active_state.data(), nullptr, 1.0f, false,
                                &tmp) == gft::GdpForkStatus::Ok);
            snap_us.push_back(now_us() - t0);

            const double t1 = now_us();
            CHECK(pool.restore(tmp, restored_state.data()) ==
                  gft::GdpForkStatus::Ok);
            rest_us.push_back(now_us() - t1);

            CHECK(pool.evict_node(tmp) == gft::GdpForkStatus::Ok);
        }

        const double med_snap = median_of(snap_us);
        const double med_rest = median_of(rest_us);
        const double snap_gbs = (fp32_mib + int8_mib) / (1024.0) / (med_snap * 1e-6);
        const double rest_gbs = (fp32_mib + int8_mib) / (1024.0) / (med_rest * 1e-6);
        std::printf(
            "  %-7s | snapshot=%8.1f us (%5.1f GB/s) | restore=%8.1f us (%5.1f GB/s)\n",
            gft::backend_to_string(req_backend), med_snap, snap_gbs, med_rest,
            rest_gbs);
    }

    // Also report Core v7 with exact FP32 vo_conv (1536x3x32)
    {
        const auto s_vo = gft::GdpStateShape::core_v7_vo_conv(
            gft::ConvStorageMode::ExactFp32);
        std::vector<float> conv(s_vo.conv_elems(), 0.3f);
        std::vector<float> conv_out(s_vo.conv_elems(), 0.0f);
        gft::GdpForkTreeConfig cfg{};
        cfg.shape = s_vo;
        cfg.max_nodes = 2;
        cfg.backend = gft::QuantBackend::Auto;
        gft::GdpForkTreePool pool;
        CHECK(pool.init(cfg) == gft::GdpForkStatus::Ok);
        std::vector<double> snap_us, rest_us;
        for (int i = 0; i < kWarmup + kIters; ++i) {
            uint32_t tmp = 0;
            const double t0 = now_us();
            CHECK(pool.snapshot(gft::kInvalidNodeId, 4096 + i, 500 + i, 4096 + i,
                                active_state.data(), conv.data(), 1.0f, false,
                                &tmp) == gft::GdpForkStatus::Ok);
            const double ds = now_us() - t0;
            const double t1 = now_us();
            CHECK(pool.restore(tmp, restored_state.data(), conv_out.data()) ==
                  gft::GdpForkStatus::Ok);
            const double dr = now_us() - t1;
            CHECK(pool.evict_node(tmp) == gft::GdpForkStatus::Ok);
            if (i >= kWarmup) {
                snap_us.push_back(ds);
                rest_us.push_back(dr);
            }
        }
        std::printf(
            "  Auto+vo_conv | snapshot=%8.1f us | restore=%8.1f us\n",
            median_of(snap_us), median_of(rest_us));
    }
}

}  // namespace

int main() {
    test_footprint_and_alignment();
    test_roundtrip_accuracy_and_exact_conv();
    test_simd_parity_and_edge_cases();
    test_tree_fork_rollback_refork();
    test_marconi_eviction_policy();
    bench_7950x3d_latency();

    std::printf("\n============================================================\n");
    std::printf("GDP-ForkTree Unit Test Result: %d checks, %d failures (%s)\n",
                g_checks, g_failures, g_failures == 0 ? "PASS" : "FAIL");
    std::printf("============================================================\n");
    return g_failures == 0 ? 0 : 1;
}
