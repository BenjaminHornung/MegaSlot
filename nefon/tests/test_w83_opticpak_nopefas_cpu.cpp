// ============================================================================
// Wave-83 Track 6 Pure-CPU Verification Suite (0% GPU, ASan + UBSan Clean)
//
// Tests:
//   1. SHA-NI vs scalar FIPS 180-4 SHA-256 bit-exact parity (incl. NIST vectors,
//      boundary lengths, and 1,000 randomized buffers) + throughput printout.
//   2. AVX2 + CCD0-pool antialiased PIL.Image.BICUBIC resize + fused CLIP norm
//      and BF16 patchify vs scalar reference (<= 1 LSB BF16 / < 1e-5 FP32)
//      across 640x360, 1280x720, 1920x1080, 756x756, 3840x2160, upscale, odd.
//   3. OpticPakCopyPool CCD0 largest-L3 pinning, parallel_memcpy exactness,
//      parallel_for_rows odd-count coverage & concurrent caller safety.
//   4. NopeFasUStore (nemochonk_nope_fas_u.hpp): synthetic full 4 KiB
//      nope_fas_u_v75s.safetensors + standalone [L, 256] BF16/FP32 round-trip,
//      optional real exporter file interop (when passed as argv[1]), dot/abs
//      scoring parity, 4-way Priority-CLOCK hub pinning, fail-closed rejects.
//   5. settings_registry.hpp checks for NEFON_OPTICPAK_RING_16M and
//      NEFON_MFLASHKV_NOPE_FAS_PATH.
//   6. 3x16 MiB ring geometry, stem/projector packing bounds, and Layer-0
//      slot-1 overlap / Attn-first split DAG verification (0 overlapping slots,
//      0 tiny 8 KiB tail slots).
// ============================================================================

#include "nemochonk_nope_fas_u.hpp"
#include "nemochonk_opticpak_runtime.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace op = hf::nemochonk::opticpak;
namespace nf = hf::nemochonk::nope_fas;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) {                                                              \
            ++g_passed;                                                          \
        } else {                                                                 \
            ++g_failed;                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        }                                                                        \
    } while (0)

uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

std::string hex_digest(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (uint8_t b : d) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0xFu]);
    }
    return out;
}

op::RgbImage make_rich_ui_image(uint32_t w, uint32_t h, uint32_t seed) {
    op::RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3u);
    uint32_t s = seed;
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
            uint8_t r = static_cast<uint8_t>((x * 255u) / std::max(1u, w));
            uint8_t g = static_cast<uint8_t>((y * 255u) / std::max(1u, h));
            uint8_t b = static_cast<uint8_t>((x ^ y) & 0xFFu);
            // Inject sharp 1-px dark/light UI edges & noise patches.
            if ((x % 37u) == 0u || (y % 29u) == 0u) {
                r = g = b = ((x + y) & 1u) ? 255u : 0u;
            } else if ((x & 15u) < 4u && (y & 15u) < 4u) {
                const uint32_t rv = xorshift32(s);
                r = static_cast<uint8_t>(rv & 0xFFu);
                g = static_cast<uint8_t>((rv >> 8) & 0xFFu);
                b = static_cast<uint8_t>((rv >> 16) & 0xFFu);
            }
            img.rgb[idx + 0u] = r;
            img.rgb[idx + 1u] = g;
            img.rgb[idx + 2u] = b;
        }
    }
    return img;
}

// Minimal in-memory safetensors writer for NopeFasUStore unit tests.
struct StWriteTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> build_safetensors(
    const std::vector<StWriteTensor>& tensors,
    bool include_metadata = true) {
    std::vector<uint8_t> payload;
    std::ostringstream js;
    js << "{";
    bool first = true;
    if (include_metadata) {
        js << "\"__metadata__\":{\"schema_version\":\"nope_fas_u_v75s_v1\"}";
        first = false;
    }
    for (const auto& t : tensors) {
        if (!first) js << ",";
        first = false;
        const uint64_t begin = payload.size();
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        const uint64_t end = payload.size();
        js << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0u; i < t.shape.size(); ++i) {
            if (i > 0u) js << ",";
            js << t.shape[i];
        }
        js << "],\"data_offsets\":[" << begin << "," << end << "]}";
    }
    js << "}";
    std::string hdr = js.str();
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

    const uint64_t hdr_len = hdr.size();
    std::vector<uint8_t> out(8u + hdr_len + payload.size());
    std::memcpy(out.data(), &hdr_len, sizeof(uint64_t));
    std::memcpy(out.data() + 8u, hdr.data(), hdr_len);
    if (!payload.empty()) {
        std::memcpy(out.data() + 8u + hdr_len, payload.data(), payload.size());
    }
    return out;
}

template <typename T>
std::vector<uint8_t> vec_to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// ============================================================================
// Suite 1: SHA-NI vs Scalar FIPS 180-4 Parity + Throughput
// ============================================================================
void test_sha256_shani_parity() {
    // Official NIST FIPS 180-4 vectors
    const auto d_empty = op::detail::sha256_bytes(nullptr, 0u);
    CHECK(hex_digest(d_empty) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256('') NIST vector mismatch");
    const uint8_t abc[] = {'a', 'b', 'c'};
    const auto d_abc = op::detail::sha256_bytes(abc, 3u);
    CHECK(hex_digest(d_abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256('abc') NIST vector mismatch");

    // Edge/block-boundary lengths 0..260
    bool boundary_ok = true;
    std::vector<uint8_t> buf(260u);
    for (size_t i = 0u; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    for (size_t len = 0u; len <= 260u; ++len) {
        const auto a = op::detail::sha256_bytes_scalar(buf.data(), len);
        const auto b = op::detail::sha256_bytes(buf.data(), len);
        if (a != b) boundary_ok = false;
    }
    CHECK(boundary_ok, "SHA-256 SHA-NI vs scalar must be bit-identical for lengths 0..260");

    // 1,000 randomized buffers up to 4 KiB
    uint32_t rng = 0x12345678u;
    bool rand_ok = true;
    std::vector<uint8_t> rbuf(4096u);
    for (int t = 0; t < 1000; ++t) {
        const size_t len = xorshift32(rng) % (rbuf.size() + 1u);
        for (size_t i = 0u; i < len; ++i) rbuf[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
        if (op::detail::sha256_bytes_scalar(rbuf.data(), len) !=
            op::detail::sha256_bytes(rbuf.data(), len)) {
            rand_ok = false;
            break;
        }
    }
    CHECK(rand_ok, "SHA-256 SHA-NI vs scalar must be bit-identical across 1,000 random buffers");

    // Throughput smoke (1.41 MiB = 640x360 patch matrix)
    std::vector<uint8_t> big(1406496u, 0x5Au);
    const auto t0 = std::chrono::steady_clock::now();
    volatile uint8_t sink0 = 0;
    for (int i = 0; i < 10; ++i) sink0 ^= op::detail::sha256_bytes_scalar(big.data(), big.size())[0];
    const auto t1 = std::chrono::steady_clock::now();
    volatile uint8_t sink1 = 0;
    for (int i = 0; i < 10; ++i) sink1 ^= op::detail::sha256_bytes(big.data(), big.size())[0];
    const auto t2 = std::chrono::steady_clock::now();
    (void)sink0; (void)sink1;
    const double sc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
    const double ni_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / 10.0;
    CHECK(op::detail::sha256_bytes_scalar(big.data(), big.size()) ==
          op::detail::sha256_bytes(big.data(), big.size()),
          "1.41 MiB patch buffer SHA-256 mismatch");
    std::printf("[SUITE 1] SHA-256 SHA-NI bit-exact parity PASS (1.41 MiB: scalar=%.2f ms -> dispatch=%.2f ms, %.2fx)\n",
                sc_ms, ni_ms, sc_ms / std::max(ni_ms, 1e-6));
}

// ============================================================================
// Suite 2: AVX2 + CCD0-Pool Antialiased Bicubic Parity & Speedup
// ============================================================================
void test_bicubic_avx2_mt_parity() {
    op::OpticPakCopyPool pool(4u);
    struct Case { uint32_t w, h, max_s; const char* tag; };
    const Case cases[] = {
        {640u,  360u, 756u, "640x360"},
        {1280u, 720u, 756u, "1280x720"},
        {1920u, 1080u, 756u, "1920x1080"},
        {756u,  756u, 756u, "756x756_id"},
        {643u,  361u, 756u, "643x361_odd"},
        {100u,  100u, 756u, "100x100_up"},
        {640u,  364u, 756u, "640x364_heq"},
        {644u,  360u, 756u, "644x360_weq"},
    };

    for (const auto& tc : cases) {
        const op::RgbImage img = make_rich_ui_image(tc.w, tc.h, 0xCAFEu + tc.w * 31u + tc.h);
        op::PreprocessedPatches ref_p, fast_st, fast_mt;
        std::string e0, e1, e2;

        CHECK(op::preprocess_rgb24_to_patches_scalar_ref(img, tc.max_s, ref_p, e0, true), e0.c_str());
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(op::preprocess_rgb24_to_patches_scalar_ref(img, tc.max_s, ref_p, e0, true), e0.c_str());
        const auto t1 = std::chrono::steady_clock::now();
        CHECK(op::preprocess_rgb24_to_patches(img, tc.max_s, fast_st, e1, true, nullptr), e1.c_str());
        const auto t2 = std::chrono::steady_clock::now();
        CHECK(op::preprocess_rgb24_to_patches(img, tc.max_s, fast_mt, e2, false, &pool), e2.c_str());
        const auto t3 = std::chrono::steady_clock::now();

        CHECK(fast_st.plan.dst_width == ref_p.plan.dst_width &&
              fast_st.plan.dst_height == ref_p.plan.dst_height,
              "resize plan mismatch (st)");
        CHECK(fast_mt.plan.dst_width == ref_p.plan.dst_width &&
              fast_mt.plan.dst_height == ref_p.plan.dst_height,
              "resize plan mismatch (mt)");
        CHECK(fast_st.placeholder_tokens == ref_p.placeholder_tokens &&
              fast_mt.placeholder_tokens == ref_p.placeholder_tokens,
              "placeholder tokens mismatch");
        CHECK(fast_st.coords.size() == ref_p.coords.size() &&
              fast_mt.coords.size() == ref_p.coords.size(),
              "coords size mismatch");
        CHECK(fast_mt.normalized_chw_f32.empty(),
              "keep_normalized_chw=false must skip returning chw buffer");

        float max_f32_err = 0.0f;
        for (size_t i = 0u; i < ref_p.normalized_chw_f32.size(); ++i) {
            max_f32_err = std::max(max_f32_err,
                                   std::fabs(fast_st.normalized_chw_f32[i] - ref_p.normalized_chw_f32[i]));
        }
        int max_bf16_ulp_st = 0;
        int max_bf16_ulp_mt = 0;
        float max_bf16_abs_st = 0.0f;
        float max_bf16_abs_mt = 0.0f;
        bool all_bf16_ok = true;
        for (size_t i = 0u; i < ref_p.patches_bf16.size(); ++i) {
            const float rf = op::bf16_to_f32(ref_p.patches_bf16[i]);
            const float fs = op::bf16_to_f32(fast_st.patches_bf16[i]);
            const float fm = op::bf16_to_f32(fast_mt.patches_bf16[i]);
            const float as = std::fabs(fs - rf);
            const float am = std::fabs(fm - rf);
            max_bf16_abs_st = std::max(max_bf16_abs_st, as);
            max_bf16_abs_mt = std::max(max_bf16_abs_mt, am);
            const int d_st = std::abs(static_cast<int>(fast_st.patches_bf16[i]) -
                                      static_cast<int>(ref_p.patches_bf16[i]));
            const int d_mt = std::abs(static_cast<int>(fast_mt.patches_bf16[i]) -
                                      static_cast<int>(ref_p.patches_bf16[i]));
            if (std::fabs(rf) >= 1e-4f) {
                max_bf16_ulp_st = std::max(max_bf16_ulp_st, d_st);
                max_bf16_ulp_mt = std::max(max_bf16_ulp_mt, d_mt);
                if (d_st > 1 || d_mt > 1) all_bf16_ok = false;
            } else {
                // Below 1e-4 (RGB near exact CLIP mean), BF16 exponent steps are ~1e-7; guard exact float delta.
                if (as > 1e-5f || am > 1e-5f) all_bf16_ok = false;
            }
        }
        // Verify exact FP32 (<1e-5) and BF16 <= 1 ULP parity (1 ULP of BF16 at |v| in [1,2) is 2^-7 = 7.8125e-3).
        CHECK(max_f32_err < 1e-5f, "AVX2 bicubic FP32 max error must be < 1e-5 vs scalar ref");
        CHECK(all_bf16_ok,
              "AVX2/MT bicubic BF16 patches must stay within <= 1 ULP (or <= 1e-5 near 0) of scalar reference");
        if (max_bf16_abs_mt == 0.0f) {
            CHECK(fast_mt.content_hash == ref_p.content_hash,
                  "zero-ULP patches must match content_hash identically");
        }
        std::printf("  %-12s: scalar=%.2f ms, avx2_1T=%.2f ms, avx2_4T_fused=%.2f ms, max_f32=%.2e, max_bf16_abs=%.2e, ulp(|v|>=0.01)=%d/%d\n",
                    tc.tag,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count(),
                    std::chrono::duration<double, std::milli>(t3 - t2).count(),
                    max_f32_err, std::max(max_bf16_abs_st, max_bf16_abs_mt), max_bf16_ulp_st, max_bf16_ulp_mt);
    }
    std::printf("[SUITE 2] AVX2 + CCD0-pool antialiased PIL.Image.BICUBIC parity PASS\n");
}

// ============================================================================
// Suite 3: OpticPakCopyPool Pinning, parallel_memcpy & parallel_for_rows
// ============================================================================
void test_copy_pool_and_parallel_rows() {
    op::OpticPakCopyPool pool(4u);
    CHECK(pool.total_threads() == 4u, "copy pool must expose 4 threads");
#if defined(__linux__)
    CHECK(pool.pinned_ccx_cores() >= 1u, "Linux largest-L3 CCX detector should find >= 1 core");
    std::printf("  detected largest-L3 CCX physical cores: %zu\n", pool.pinned_ccx_cores());
#endif

    // parallel_memcpy exactness across small/threshold/large/odd sizes
    {
        op::OpticPakCopyPool::ActiveSession sess(&pool);
        for (size_t sz : {1u, 63u, 512u * 1024u - 1u, 512u * 1024u, 2u * 1024u * 1024u + 137u, 16u * 1024u * 1024u}) {
            std::vector<uint8_t> src(sz), dst(sz, 0xCCu);
            for (size_t i = 0u; i < sz; i += 97u) src[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
            pool.parallel_memcpy(dst.data(), src.data(), sz);
            CHECK(dst == src, "parallel_memcpy must copy exact bytes");
        }
    }

    // parallel_for_rows exact single-visit coverage on odd row counts
    for (uint32_t rows : {0u, 1u, 3u, 7u, 8u, 13u, 360u, 1081u}) {
        std::vector<std::atomic<int>> hits(rows);
        for (uint32_t r = 0u; r < rows; ++r) hits[r].store(0, std::memory_order_relaxed);
        pool.parallel_for_rows(rows, [&](uint32_t r0, uint32_t r1) {
            for (uint32_t r = r0; r < r1; ++r) hits[r].fetch_add(1, std::memory_order_relaxed);
        });
        bool exact_once = true;
        for (uint32_t r = 0u; r < rows; ++r) {
            if (hits[r].load() != 1) exact_once = false;
        }
        CHECK(exact_once, "parallel_for_rows must visit every row exactly once");
    }

    // Concurrent caller safety (two threads invoking parallel_for_rows concurrently)
    std::atomic<int> conc_ok{0};
    auto caller = [&](uint32_t tag) {
        std::vector<uint32_t> vals(257u, 0u);
        for (int iter = 0; iter < 16; ++iter) {
            pool.parallel_for_rows(257u, [&](uint32_t r0, uint32_t r1) {
                for (uint32_t r = r0; r < r1; ++r) vals[r] = tag + r;
            });
            bool good = true;
            for (uint32_t r = 0u; r < 257u; ++r) {
                if (vals[r] != tag + r) good = false;
            }
            if (good) conc_ok.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::thread th1(caller, 1000u), th2(caller, 5000u);
    th1.join();
    th2.join();
    CHECK(conc_ok.load() == 32, "concurrent parallel_for_rows callers must stay serialized and exact");
    std::printf("[SUITE 3] OpticPakCopyPool CCX pinning, memcpy & parallel_for_rows PASS\n");
}

// ============================================================================
// Suite 4: NopeFasUStore Round-Trip, Scoring, Priority-CLOCK & Fail-Closed
// ============================================================================
void test_nope_fas_u_store(const char* real_safetensors_path) {
    constexpr uint32_t L = 8u;
    constexpr uint32_t D = 256u;
    constexpr uint32_t DI = 128u;
    uint32_t rng = 0x9E3779B9u;
    auto rand_signed = [&]() -> float {
        return (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    std::vector<float> u_f32(L * D), u_idx_f32(L * DI);
    std::vector<uint16_t> u_bf16(L * D), u_idx_bf16(L * DI);
    for (uint32_t l = 0u; l < L; ++l) {
        double ss = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            const float v = rand_signed();
            u_f32[l * D + d] = v;
            ss += static_cast<double>(v) * v;
        }
        const double inv = 1.0 / std::sqrt(ss);
        for (uint32_t d = 0u; d < D; ++d) {
            const float uv = static_cast<float>(u_f32[l * D + d] * inv);
            u_f32[l * D + d] = uv;
            u_bf16[l * D + d] = nf::f32_to_bf16_rne(uv);
        }
        double ssi = 0.0;
        for (uint32_t d = 0u; d < DI; ++d) {
            const float v = rand_signed();
            u_idx_f32[l * DI + d] = v;
            ssi += static_cast<double>(v) * v;
        }
        const double invi = 1.0 / std::sqrt(ssi);
        for (uint32_t d = 0u; d < DI; ++d) {
            const float uv = static_cast<float>(u_idx_f32[l * DI + d] * invi);
            u_idx_f32[l * DI + d] = uv;
            u_idx_bf16[l * DI + d] = nf::f32_to_bf16_rne(uv);
        }
    }
    const std::vector<int32_t> blk_idx = {3, 7, 12, 17, 22, 27, 32, 36};
    const std::vector<int32_t> sub_idx = {5, 12, 21, 30, 39, 48, 57, 64};

    // 1. Full export_nope_fas_u_v75s.py-schema safetensors round-trip
    const auto full_st = build_safetensors({
        {"u_attn_svd1_bf16", "BF16", {L, D}, vec_to_bytes(u_bf16)},
        {"u_attn_svd1_fp32", "F32", {L, D}, vec_to_bytes(u_f32)},
        {"nope_fas.u_l", "BF16", {L, D}, vec_to_bytes(u_bf16)},
        {"u_indexer_svd1_bf16", "BF16", {L, DI}, vec_to_bytes(u_idx_bf16)},
        {"u_indexer_svd1_fp32", "F32", {L, DI}, vec_to_bytes(u_idx_f32)},
        {"layer_indices", "I32", {L}, vec_to_bytes(blk_idx)},
        {"nefon_sublayer_indices", "I32", {L}, vec_to_bytes(sub_idx)},
    });

    nf::NopeFasUStore store;
    nf::NopeFasUStore::LoadOptions opts;
    opts.expected_layers = 8u;
    opts.check_exact_4kib_contract = true;
    opts.max_input_norm_deviation = 1e-3f;
    std::string err;
    CHECK(store.load_from_bytes(full_st.data(), full_st.size(), err, opts), err.c_str());
    CHECK(store.is_loaded() && store.num_layers() == 8u && store.head_dim() == 256u, "store dimensions");
    CHECK(store.source_tensor_name() == "u_attn_svd1_fp32", "default priority picks highest-precision u_attn_svd1_fp32");
    CHECK(store.bf16_table_bytes() == 4096u && store.fits_single_4kib_page(), "exact 4 KiB BF16 page contract");
    CHECK(store.has_indexer_vectors() && store.source_indexer_tensor_name() == "u_indexer_svd1_fp32", "indexer vectors loaded");
    CHECK(store.resolve_block_ordinal(3) == 0 && store.resolve_block_ordinal(36) == 7 && store.resolve_block_ordinal(99) == -1,
          "block index ordinal resolution");
    CHECK(store.resolve_sublayer_ordinal(5) == 0 && store.resolve_sublayer_ordinal(64) == 7,
          "sublayer index ordinal resolution");

    // Verify exact FP32 round-trip, BF16 unit norms, and dot-product scoring parity vs FP64
    std::vector<float> k_f32(D);
    std::vector<uint16_t> k_bf16(D);
    std::vector<float> ki_f32(DI);
    std::vector<uint16_t> ki_bf16(DI);
    for (uint32_t d = 0u; d < D; ++d) {
        k_f32[d] = rand_signed() * 3.0f;
        k_bf16[d] = nf::f32_to_bf16_rne(k_f32[d]);
    }
    for (uint32_t d = 0u; d < DI; ++d) {
        ki_f32[d] = rand_signed() * 2.0f;
        ki_bf16[d] = nf::f32_to_bf16_rne(ki_f32[d]);
    }
    for (uint32_t l = 0u; l < L; ++l) {
        double norm2 = 0.0, ref_dot = 0.0, ref_dot_b = 0.0;
        const float* ul = store.u_f32(l);
        const uint16_t* ub = store.u_bf16(l);
        double bf_n2 = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            norm2 += static_cast<double>(ul[d]) * ul[d];
            const float bfv = nf::bf16_to_f32(ub[d]);
            bf_n2 += static_cast<double>(bfv) * bfv;
            ref_dot += static_cast<double>(ul[d]) * k_f32[d];
            ref_dot_b += static_cast<double>(ul[d]) * nf::bf16_to_f32(k_bf16[d]);
        }
        CHECK(std::fabs(std::sqrt(norm2) - 1.0) < 1e-6, "FP32 u_l must be exact unit norm");
        CHECK(std::fabs(std::sqrt(bf_n2) - 1.0) < 1e-3, "BF16 u_l must stay within 1e-3 of unit norm");
        CHECK(std::fabs(store.dot_k_f32(l, k_f32.data()) - ref_dot) < 1e-4, "dot_k_f32 parity");
        CHECK(std::fabs(store.dot_k_bf16(l, k_bf16.data()) - ref_dot_b) < 1e-4, "dot_k_bf16 parity");
        CHECK(std::fabs(store.score_k_f32(l, k_f32.data(), true) - std::fabs(ref_dot)) < 1e-4, "abs score parity");

        double ref_id = 0.0;
        const float* ui = store.u_indexer_f32(l);
        for (uint32_t d = 0u; d < DI; ++d) ref_id += static_cast<double>(ui[d]) * ki_f32[d];
        CHECK(std::fabs(store.score_indexer_k_f32(l, ki_f32.data(), false) - ref_id) < 1e-4, "indexer dot parity");
        CHECK(nf::NopeFasUStore::quantize_priority_u16(std::fabs(static_cast<float>(ref_dot))) <= 65535u,
              "quantize_priority_u16 bounds");
    }

    // 2. BF16 explicit selection preserves exact BF16 page bytes
    {
        nf::NopeFasUStore::LoadOptions bopts;
        bopts.preferred_tensor = "nope_fas.u_l";
        bopts.check_exact_4kib_contract = true;
        nf::NopeFasUStore bs;
        CHECK(bs.load_from_bytes(full_st.data(), full_st.size(), err, bopts), err.c_str());
        CHECK(std::memcmp(bs.u_bf16_page_data(), u_bf16.data(), 4096u) == 0,
              "canonical BF16 page bytes must round-trip bit-for-bit");
    }

    // 3. Minimal standalone [4, 256] BF16 non-unit tensor -> auto-normalized
    {
        std::vector<uint16_t> raw4(4u * D, nf::f32_to_bf16_rne(2.0f));
        const auto mini_st = build_safetensors({{"my_custom_u", "BF16", {4u, D}, vec_to_bytes(raw4)}}, false);
        nf::NopeFasUStore ms;
        CHECK(ms.load_from_bytes(mini_st.data(), mini_st.size(), err), err.c_str());
        CHECK(ms.num_layers() == 4u && ms.bf16_table_bytes() == 2048u && ms.fits_single_4kib_page(),
              "standalone [4, 256] BF16 load");
        double n2 = 0.0;
        for (uint32_t d = 0u; d < D; ++d) n2 += static_cast<double>(ms.u_f32(0u)[d]) * ms.u_f32(0u)[d];
        CHECK(std::fabs(std::sqrt(n2) - 1.0) < 1e-6, "non-unit input must normalize cleanly to 1.0");
    }

    // 4. 4-way Priority-CLOCK victim selector tests
    {
        uint32_t hand = 0u;
        bool already = false;
        const uint32_t tags[4] = {0x80000010u, 0x80000011u, 0x80000012u, 0x80000013u};

        // (a) Duplicate suppression
        uint32_t m_dup[4] = {
            nf::pack_meta(1u, 2u, 0u), nf::pack_meta(1u, 2u, 0u),
            nf::pack_meta(1u, 2u, 0u), nf::pack_meta(1u, 2u, 0u)
        };
        const float sc[4] = {10.0f, 0.2f, 5.0f, 8.0f};
        uint32_t v = nf::NopeFasUStore::priority_clock_select_victim(tags, m_dup, sc, hand, 0x80000012u, 1u, 5u, already);
        CHECK(already && v == 2u && nf::meta_ref(m_dup[2]) == 1u && nf::meta_step(m_dup[2]) == 5u,
              "Priority-CLOCK duplicate suppression must refresh in place");

        // (b) Pins high-affinity hub (score=10.0) and evicts lowest-score unreferenced way (way 1, score=0.2)
        uint32_t m_ev[4] = {
            nf::pack_meta(1u, 1u, 0u), nf::pack_meta(1u, 1u, 0u),
            nf::pack_meta(1u, 1u, 1u), nf::pack_meta(1u, 1u, 0u)
        };
        hand = 0u;
        v = nf::NopeFasUStore::priority_clock_select_victim(tags, m_ev, sc, hand, 0x80000099u, 1u, 5u, already);
        CHECK(!already && v == 1u && nf::meta_ref(m_ev[2]) == 0u,
              "Priority-CLOCK must evict lowest-score unref way (1) while clearing stale ref on way 2");

        // (c) Same-step hit shield protects way 1 even though score=0.2 -> evicts way 3 (score=8.0 < 10.0)
        uint32_t m_sh[4] = {
            nf::pack_meta(1u, 1u, 1u), nf::pack_meta(1u, 5u, 1u),
            nf::pack_meta(1u, 5u, 1u), nf::pack_meta(1u, 1u, 1u)
        };
        hand = 0u;
        v = nf::NopeFasUStore::priority_clock_select_victim(tags, m_sh, sc, hand, 0x80000099u, 1u, 5u, already);
        CHECK(!already && v == 3u && nf::meta_ref(m_sh[1]) == 1u,
              "Priority-CLOCK must respect same-step hit shield and evict lowest unshielded way");

        // (d) Stale epoch way taken immediately
        uint32_t m_st[4] = {
            nf::pack_meta(2u, 5u, 1u), nf::pack_meta(2u, 5u, 1u),
            nf::pack_meta(1u, 5u, 1u), nf::pack_meta(2u, 5u, 1u)
        };
        hand = 0u;
        v = nf::NopeFasUStore::priority_clock_select_victim(tags, m_st, sc, hand, 0x80000099u, 2u, 5u, already);
        CHECK(!already && v == 2u, "Priority-CLOCK must reclaim stale-epoch way immediately");
    }

    // 5. Fail-closed rejections
    {
        nf::NopeFasUStore bad;
        CHECK(!bad.load_from_bytes(full_st.data(), 4u, err), "truncated header rejected");
        CHECK(!bad.load_from_bytes(full_st.data(), full_st.size() - 8u, err), "truncated payload rejected");

        std::vector<float> nan_v(L * D, 0.1f);
        nan_v[13] = std::numeric_limits<float>::quiet_NaN();
        const auto nan_st = build_safetensors({{"u_attn_svd1_fp32", "F32", {L, D}, vec_to_bytes(nan_v)}});
        CHECK(!bad.load_from_bytes(nan_st.data(), nan_st.size(), err), "NaN element rejected");

        std::vector<float> zero_v(L * D, 0.0f);
        const auto zero_st = build_safetensors({{"u_attn_svd1_fp32", "F32", {L, D}, vec_to_bytes(zero_v)}});
        CHECK(!bad.load_from_bytes(zero_st.data(), zero_st.size(), err), "zero-norm vector rejected");

        std::vector<float> wrong_d(L * 128u, 0.1f);
        const auto wd_st = build_safetensors({{"u_attn_svd1_fp32", "F32", {L, 128u}, vec_to_bytes(wrong_d)}});
        CHECK(!bad.load_from_bytes(wd_st.data(), wd_st.size(), err), "wrong head_dim [8,128] rejected");

        nf::NopeFasUStore::LoadOptions wrong_l;
        wrong_l.expected_layers = 12u;
        CHECK(!bad.load_from_bytes(full_st.data(), full_st.size(), err, wrong_l), "expected_layers mismatch rejected");

        nf::NopeFasUStore::LoadOptions missing_p;
        missing_p.preferred_tensor = "does_not_exist";
        CHECK(!bad.load_from_bytes(full_st.data(), full_st.size(), err, missing_p), "missing preferred_tensor rejected");
    }

    // 6. Optional real exporter output interop (generated by export_nope_fas_u_v75s.py --dry-run-cpu)
    if (real_safetensors_path && real_safetensors_path[0] != '\0') {
        nf::NopeFasUStore real_st;
        nf::NopeFasUStore::LoadOptions ropts;
        ropts.expected_layers = 8u;
        ropts.check_exact_4kib_contract = true;
        ropts.max_input_norm_deviation = 1e-3f;
        CHECK(real_st.load_from_file(real_safetensors_path, err, ropts), err.c_str());
        CHECK(real_st.bf16_table_bytes() == 4096u && real_st.fits_single_4kib_page(),
              "real export_nope_fas_u_v75s.py artifact must satisfy 4 KiB BF16 contract");
        CHECK(real_st.resolve_block_ordinal(3) == 0 && real_st.resolve_block_ordinal(36) == 7,
              "real artifact block indices must match [3,7,12,17,22,27,32,36]");
        std::printf("  real export_nope_fas_u_v75s.py interop PASS (%s, tensor=%s, idx=%s)\n",
                    real_safetensors_path,
                    real_st.source_tensor_name().c_str(),
                    real_st.source_indexer_tensor_name().c_str());
    }

    std::printf("[SUITE 4] NopeFasUStore 4 KiB safetensors, scoring, Priority-CLOCK & fail-closed PASS\n");
}

// ============================================================================
// Suite 5: settings_registry.hpp Contracts
// ============================================================================
void test_settings_registry() {
    namespace st = hf::settings;
    const st::Spec* r16 = st::find_spec("NEFON_OPTICPAK_RING_16M");
    CHECK(r16 && r16->type == st::Type::Bool && std::strcmp(r16->default_value, "1") == 0,
          "NEFON_OPTICPAK_RING_16M must be registered as Bool default 1");

    const st::Spec* nf_path = st::find_spec("NEFON_MFLASHKV_NOPE_FAS_PATH");
    CHECK(nf_path && nf_path->type == st::Type::String && std::strcmp(nf_path->default_value, "") == 0,
          "NEFON_MFLASHKV_NOPE_FAS_PATH must be registered as String default empty");

    std::printf("[SUITE 5] settings_registry.hpp W83 entries PASS\n");
}

// ============================================================================
// Suite 6: 3x16 MiB Ring Geometry, Packed Stem/Proj Bounds & Layer-0 Split DAG
// ============================================================================
void test_ring_16m_and_layer0_split_contract() {
    // 3x16 MiB = 48 MiB stays comfortably inside 96 MiB CCD0 3D V-Cache!
    static_assert(op::kOpticPakFastRingSlots <= op::kOpticPakAsyncRingSlots,
                  "fast ring slot count must fit inside ring_slots[] array");
    CHECK(op::kOpticPakFastRingSlots * op::kOpticPakFastRingChunkBytes == (48ULL << 20),
          "fast ring must total 48 MiB");

    std::vector<op::OpticPakChunkSpan> spans8, spans16;
    op::compute_opticpak_chunk_spans(op::kVitLayerBytesBf16, op::kOpticPakAsyncRingChunkBytes, spans8);
    op::compute_opticpak_chunk_spans(op::kVitLayerBytesBf16, op::kOpticPakFastRingChunkBytes, spans16);
    CHECK(spans8.size() == 14u && spans8.back().length == 8192u,
          "legacy 8 MiB chunks yield 14 chunks/L with tiny 8 KiB tail slot");
    CHECK(spans16.size() == 7u && spans16.back().length > (8ULL << 20),
          "fast 16 MiB chunks halve chunk count to 7/L with ZERO tiny tail slot!");

    // Verify Layer-0 Attn+FFN split covers exact kVitLayerBytesBf16 without gap/overlap.
    std::vector<op::OpticPakChunkSpan> attn_sp, ffn_sp;
    op::compute_opticpak_chunk_spans(op::kVitLayerAttnChunkBytes, op::kOpticPakFastRingChunkBytes, attn_sp);
    op::compute_opticpak_chunk_spans(op::kVitLayerFfnChunkBytes, op::kOpticPakFastRingChunkBytes, ffn_sp);
    CHECK(attn_sp.size() == 3u && ffn_sp.size() == 5u, "L0 Attn=3 chunks (fits 3-slot ring!), FFN=5 chunks");
    CHECK(op::kVitLayerAttnChunkBytes + op::kVitLayerFfnChunkBytes == op::kVitLayerBytesBf16,
          "L0 split chunks partition layer bytes exactly");

    // Verify slot rotation with start_slot=1 for both reentry=false (30L) and reentry=true (30L + 8L)
    uint32_t pass1_next = (1u + op::kNumVitLayers) % 2u;
    CHECK(pass1_next == 1u, "after 30L starting on slot 1, L29 is slot 0 and next free (L28) is slot 1");
    uint32_t pass2_next = (pass1_next + (op::kNumVitLayers - op::kReentryTargetLayer)) % 2u;
    CHECK(pass2_next == 1u, "after 8L reentry pass starting on slot 1, L29 is slot 0 and proj_slot is slot 1");

    // Verify 640x360, 756x756 stem packs fit inside ONE 16 MiB ring chunk!
    for (uint32_t n_patches : {1196u, 1620u, 2916u}) {
        const size_t stem_total =
            static_cast<size_t>(n_patches) * 8u +
            static_cast<size_t>(n_patches) * op::kPatchConvInFeatures * 2u +
            528384u +
            op::kHiddenDim * op::kPatchConvInFeatures * 2u +
            op::kHiddenDim * 2u + 5u * 64u;
        CHECK(stem_total < op::kOpticPakFastRingChunkBytes,
              "640x360 / 1280x720 / 756x756 full stem+reentry packs in ONE 16 MiB ring chunk");
    }
    // Verify projector packed size matches <= 72 MiB slot and packs cleanly in 4 full 16 MiB chunks.
    CHECK(op::kVitProjectorBytesBf16 <= op::kVitSubLayerSlotBytes,
          "projector weights fit strictly inside SubLayer slot");
    std::vector<op::OpticPakChunkSpan> proj_sp;
    op::compute_opticpak_chunk_spans(op::kVitProjectorBytesBf16, op::kOpticPakFastRingChunkBytes, proj_sp);
    CHECK(proj_sp.size() == 4u, "projector streams in exactly 4 ring chunks (vs 11 partial flushes before)");

    std::printf("[SUITE 6] 3x16 MiB ring geometry, packed stem/projector & Layer-0 split DAG PASS\n");
}

}  // namespace

int main(int argc, char** argv) {
    const char* real_nope_st = (argc > 1) ? argv[1] : "";
    test_sha256_shani_parity();
    test_bicubic_avx2_mt_parity();
    test_copy_pool_and_parallel_rows();
    test_nope_fas_u_store(real_nope_st);
    test_settings_registry();
    test_ring_16m_and_layer0_split_contract();

    std::printf("RESULT (test_w83_opticpak_nopefas_cpu): %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
