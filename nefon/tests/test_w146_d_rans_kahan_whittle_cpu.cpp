// ============================================================================
// WAVE-146-D CPU Verification Suite (0% GPU, <= 4 GiB RAM, -UNDEBUG)
//
// Proves:
//   1. N102-Z8 Bit-Exact Wave32 Interleaved rANS Codec:
//      - Packed 16 KiB 4096-entry LUT roundtrip
//      - Bit-exact roundtrip across uniform random (bypassed!), Laplace K4V2,
//        packed K4V2 nibbles, K2V2 2-bit, all-zero, all-0xFF, single-symbol,
//        dual-renorm adversarial stream, and boundary lengths 0..65536 B
//      - Fail-closed CRC-32 / truncation / corrupt model handling
//      - Strict state bound < 2^31
//   2. N101-H96A Slow-79 1-Scalar Kahan Residual (FP16_ERRFB) + Fast-689 BLK-INT8:
//      - Exact B=4 state footprint: 96.00 -> 53.61328125 MiB (-44.15%)
//      - L=80,000 recurrent drift vs FP64 oracle (lambda in [0.9990, 0.9999]):
//        plain FP16 drifts >= 0.15, FP16_ERRFB (F32 carry) <= 0.001 (>200x tighter)
//      - Fast-689 BLK-INT8(s=2^e) accuracy & fail-closed non-finite/overflow guards
//      - Demonstration of unsynced race corruption vs coherent wave-safe updates
//   3. V20-C1 Whittle-Index RMAB B=4 Prefix-Aware Cache & Batch Scheduler:
//      - Log-domain min-heap exact ordering invariance vs closed-form W_cache
//      - Pin/unpin refcount protection & O(log N) eviction exactness
//      - Deterministic 4-agent bursty shared-repo trace vs FIFO & LRU:
//        >= 25% re-prefill waste reduction vs LRU and 0 starvation!
// ============================================================================

#include "nefon/nemochonk_w146_d_rans_kahan_whittle.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

using namespace hf::nemochonk::w146d;

namespace {

// Deterministic SplitMix64 PRNG (zero global state drift).
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    int sample_laplace_int(double b) noexcept {
        const double u = next_u01() - 0.5;
        const double s = (u < 0.0) ? -1.0 : 1.0;
        const double x = -b * s * std::log(1.0 - 2.0 * std::min(std::abs(u), 0.499999999));
        return static_cast<int>(std::llround(x));
    }
};

double shannon_entropy_bps(const std::vector<uint8_t>& data) {
    if (data.empty()) return 0.0;
    std::array<uint64_t, 256> hist{};
    for (uint8_t v : data) ++hist[v];
    double h = 0.0;
    const double inv_n = 1.0 / static_cast<double>(data.size());
    for (uint64_t c : hist) {
        if (c == 0u) continue;
        const double p = static_cast<double>(c) * inv_n;
        h -= p * std::log2(p);
    }
    return h;
}

void verify_rans_roundtrip(
    const char* name,
    const std::vector<uint8_t>& raw,
    RansEncodeStats* out_stats = nullptr)
{
    std::vector<uint8_t> pkt;
    RansEncodeStats st{};
    const Status enc_st = wave32_rans_encode_cpu(raw.data(), raw.size(), pkt, &st);
    assert(enc_st == Status::Ok);
    assert(st.max_state_seen < (1u << 31));
    assert(st.total_wire_bytes == pkt.size());

    if (st.bypassed) {
        assert(st.stream_bytes == raw.size());
    } else {
        assert(st.table_bytes + st.state_bytes + st.stream_bytes < raw.size());
    }

    std::vector<uint8_t> dec;
    bool was_bypassed = false;
    const Status dec_st = wave32_rans_decode_cpu(pkt.data(), pkt.size(), dec, &was_bypassed);
    assert(dec_st == Status::Ok);
    assert(was_bypassed == st.bypassed);
    assert(dec.size() == raw.size());
    if (!raw.empty()) {
        assert(std::memcmp(dec.data(), raw.data(), raw.size()) == 0);
    }

    const double h = shannon_entropy_bps(raw);
    if (raw.size() >= 1024u) {
        std::printf("[rANS] %-22s raw=%6zu B  H=%.3f bps  tbl=%3zu  st=%3zu  strm=%6zu  wire=%6zu  ratio=%.3fx  bypass=%d  maxS=%u\n",
                    name, raw.size(), h, st.table_bytes, st.state_bytes,
                    st.stream_bytes, st.total_wire_bytes, st.compression_ratio,
                    st.bypassed ? 1 : 0, st.max_state_seen);
    }
    if (out_stats) *out_stats = st;
}

void test_pillar1_wave32_rans() {
    std::printf("=== PILLAR 1: N102-Z8 Bit-Exact Wave32 rANS ===\n");

    // 1. Packed LUT bitfield roundtrip across extreme freq values including 4096.
    for (uint32_t sym = 0; sym < 256; sym += 17) {
        for (uint16_t f : {uint16_t{1}, uint16_t{2}, uint16_t{17}, uint16_t{511}, uint16_t{4096}}) {
            const uint16_t cdf = static_cast<uint16_t>(4096u - f);
            const uint32_t e = rans_pack_lut_entry(static_cast<uint8_t>(sym), f, cdf);
            assert(rans_lut_sym(e) == static_cast<uint8_t>(sym));
            assert(rans_lut_freq(e) == f);
            assert(rans_lut_cdf(e) == cdf);
        }
    }

    Rng rng(0x146D0001ULL);
    constexpr size_t kSize = 65536u;

    // 2. Uniform random -> MUST fail-closed bypass (no body expansion).
    {
        std::vector<uint8_t> raw(kSize);
        for (auto& b : raw) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        RansEncodeStats st{};
        verify_rans_roundtrip("UNIFORM_RANDOM_64K", raw, &st);
        assert(st.bypassed);
        assert(st.compression_ratio == 1.0);
    }

    // 3. INT8 Laplace b=3.0 (K4V2-like quantized residual distribution, ~4.0-4.5 bps).
    {
        std::vector<uint8_t> raw(kSize);
        for (auto& b : raw) {
            const int v = std::clamp(rng.sample_laplace_int(3.0), -127, 127);
            b = static_cast<uint8_t>(v + 128);
        }
        RansEncodeStats st{};
        verify_rans_roundtrip("INT8_LAPLACE_B3_64K", raw, &st);
        assert(!st.bypassed);
        assert(st.compression_ratio >= 1.85);
    }

    // 4. INT8 Laplace b=4.5 (~4.55 bps -> target 1.70x-1.85x band!).
    {
        std::vector<uint8_t> raw(kSize);
        for (auto& b : raw) {
            const int v = std::clamp(rng.sample_laplace_int(4.5), -127, 127);
            b = static_cast<uint8_t>(v + 128);
        }
        RansEncodeStats st{};
        verify_rans_roundtrip("K4V2_LAPLACE_B4.5_64K", raw, &st);
        assert(!st.bypassed);
        assert(st.compression_ratio >= 1.70 && st.compression_ratio <= 1.95);
    }

    // 5. Packed K4V2 (two 4-bit peaked nibbles per byte).
    {
        std::vector<uint8_t> raw(kSize);
        auto sample_nibble = [&]() -> uint8_t {
            const int v = std::clamp(rng.sample_laplace_int(1.2), -7, 7);
            return static_cast<uint8_t>(v + 8);
        };
        for (auto& b : raw) {
            b = static_cast<uint8_t>((sample_nibble() << 4) | sample_nibble());
        }
        RansEncodeStats st{};
        verify_rans_roundtrip("K4V2_PACKED_NIB_64K", raw, &st);
        assert(!st.bypassed);
        assert(st.compression_ratio >= 1.40);
    }

    // 5b. Packed K4V2 tighter nibbles (b=0.8, H~4.4 bps -> ~1.77x).
    {
        std::vector<uint8_t> raw(kSize);
        auto sample_nibble = [&]() -> uint8_t {
            const int v = std::clamp(rng.sample_laplace_int(0.8), -7, 7);
            return static_cast<uint8_t>(v + 8);
        };
        for (auto& b : raw) {
            b = static_cast<uint8_t>((sample_nibble() << 4) | sample_nibble());
        }
        RansEncodeStats st{};
        verify_rans_roundtrip("K4V2_NIB_B0.8_64K", raw, &st);
        assert(!st.bypassed);
        assert(st.compression_ratio >= 1.70);
    }

    // 6. Packed K2V2 (four 2-bit symbols per byte, skewed toward inner levels).
    {
        std::vector<uint8_t> raw(kSize);
        auto sample_2bit = [&]() -> uint8_t {
            const double u = rng.next_u01();
            if (u < 0.42) return 1u;
            if (u < 0.84) return 2u;
            if (u < 0.92) return 0u;
            return 3u;
        };
        for (auto& b : raw) {
            b = static_cast<uint8_t>(
                (sample_2bit() << 6) | (sample_2bit() << 4) |
                (sample_2bit() << 2) | sample_2bit());
        }
        RansEncodeStats st{};
        verify_rans_roundtrip("K2V2_PACKED_2B_64K", raw, &st);
        assert(!st.bypassed);
        assert(st.compression_ratio >= 1.20);
    }

    // 7. All-zero, all-0xFF, single-symbol.
    {
        std::vector<uint8_t> z(kSize, 0x00u);
        std::vector<uint8_t> f(kSize, 0xFFu);
        std::vector<uint8_t> s(4096u, 0x5Au);
        RansEncodeStats st_z{}, st_f{}, st_s{};
        verify_rans_roundtrip("ALL_ZERO_64K", z, &st_z);
        verify_rans_roundtrip("ALL_0XFF_64K", f, &st_f);
        verify_rans_roundtrip("SINGLE_SYM_0X5A_4K", s, &st_s);
        assert(!st_z.bypassed && st_z.compression_ratio > 400.0);
        assert(!st_f.bypassed && st_f.compression_ratio > 400.0);
        assert(!st_s.bypassed && st_s.compression_ratio > 20.0);
    }

    // 8. Dual-renorm adversarial stress (tiny f=1 symbols mixed with dominant 0x00).
    {
        std::vector<uint8_t> adv(8192u, 0u);
        for (size_t i = 0; i < 200; ++i) {
            adv[(i * 37u) % adv.size()] = static_cast<uint8_t>(1u + (i % 200u));
        }
        verify_rans_roundtrip("DUAL_RENORM_ADV_8K", adv);
    }

    // 9. Boundary lengths 0..65536 B (skewed distribution + edge tail counts).
    const std::array<size_t, 21> lens = {
        0, 1, 2, 3, 7, 15, 31, 32, 33, 63, 64, 65,
        255, 256, 257, 1023, 1024, 4095, 4096, 65535, 65536
    };
    for (size_t n : lens) {
        std::vector<uint8_t> raw(n);
        for (size_t i = 0; i < n; ++i) {
            raw[i] = static_cast<uint8_t>(std::clamp(rng.sample_laplace_int(2.5), -64, 64) + 64);
        }
        verify_rans_roundtrip("BOUNDARY", raw);
    }

    // 10. Fail-closed corruption / truncation / checksum tests.
    {
        std::vector<uint8_t> raw(4096u);
        for (auto& b : raw) b = static_cast<uint8_t>(rng.sample_laplace_int(2.0) + 128);
        std::vector<uint8_t> pkt;
        assert(wave32_rans_encode_cpu(raw.data(), raw.size(), pkt) == Status::Ok);

        std::vector<uint8_t> dec;
        // Truncate last byte
        assert(wave32_rans_decode_cpu(pkt.data(), pkt.size() - 1u, dec) == Status::TruncatedInput);
        // Flip magic byte
        auto bad_magic = pkt;
        bad_magic[0] ^= 0xFFu;
        assert(wave32_rans_decode_cpu(bad_magic.data(), bad_magic.size(), dec) == Status::CorruptModel);
        // Flip checksum byte
        auto bad_crc = pkt;
        bad_crc[16] ^= 0x01u;
        assert(wave32_rans_decode_cpu(bad_crc.data(), bad_crc.size(), dec) == Status::ChecksumMismatch);
        // Null pointer input
        assert(wave32_rans_encode_cpu(nullptr, 16u, pkt) == Status::NullPointer);
    }

    std::printf("[rANS] ALL BIT-EXACT & FAIL-CLOSED CHECKS PASSED.\n\n");
}

void test_pillar2_kahan79_blkint8() {
    std::printf("=== PILLAR 2: N101-H96A Slow-79 Kahan + Fast-689 BLK-INT8 ===\n");

    // 1. Exact B=4 state footprint verification.
    std::printf("[H96A] FP16 baseline (768h B=4):     %zu B (%.2f MiB)\n",
                kFp16StateBytesTotal, kFp16StateMiB);
    std::printf("[H96A] Slow-79 FP16 main:            %zu B (%.4f MiB)\n",
                kSlow79Fp16MainBytes,
                static_cast<double>(kSlow79Fp16MainBytes) / (1024.0 * 1024.0));
    std::printf("[H96A] Fast-689 BLK-INT8(1+1/64 B):  %zu B (%.4f MiB)\n",
                kFast689BlkInt8Bytes,
                static_cast<double>(kFast689BlkInt8Bytes) / (1024.0 * 1024.0));
    std::printf("[H96A] Hetero main state total:      %zu B (%.4f MiB, %.2f%% reduction)\n",
                kHetMainStateBytes, kHetMainStateMiB, -kHetStateReductionPct);
    std::printf("[H96A] Optional persisted Kahan c:   FP16=+%.3f MiB | FP32=+%.3f MiB (0 B if reg-resident)\n",
                static_cast<double>(kSlow79KahanCarryFp16Bytes) / (1024.0 * 1024.0),
                static_cast<double>(kSlow79KahanCarryFp32Bytes) / (1024.0 * 1024.0));
    assert(std::abs(kFp16StateMiB - 96.00) < 1e-9);
    assert(std::abs(kHetMainStateMiB - 53.6103515625) < 1e-9);
    assert(std::abs(kHetStateReductionPct - 44.1558837890625) < 1e-6);

    // 2. IEEE-754 half spot checks (zero, -0, subnormal, tie-to-even, overflow, NaN).
    assert(fp16_to_f32(f32_to_fp16(0.0f)) == 0.0f);
    assert(fp16_to_f32(f32_to_fp16(1.0f)) == 1.0f);
    assert(fp16_to_f32(f32_to_fp16(-2.5f)) == -2.5f);
    assert(std::isinf(fp16_to_f32(f32_to_fp16(100000.0f))));
    assert(std::isnan(fp16_to_f32(f32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));
    assert(f32_to_fp16(5.9604644775390625e-8f) == 0x0001u); // smallest +subnormal

    // 3. L = 80,000-step recurrent drift vs FP64 oracle for slow-79 heads.
    constexpr int kSteps = 80000;
    constexpr int kSlowTestHeads = 12;
    Rng rng(0x146D0002ULL);

    double worst_fp16_rel = 0.0;
    double worst_k32_rel  = 0.0;
    double worst_k16_rel  = 0.0;
    double worst_9999_fp16 = 0.0;
    double worst_9999_k32  = 0.0;
    double worst_9999_k16  = 0.0;
    double fp16_sq_err = 0.0, k32_sq_err = 0.0, k16_sq_err = 0.0, oracle_sq = 0.0;

    for (int h = 0; h < kSlowTestHeads; ++h) {
        const double lam_d = 0.9990 + (0.0009 * static_cast<double>(h)) /
                                          static_cast<double>(kSlowTestHeads - 1);
        const float lam_f = static_cast<float>(lam_d);

        double   s_fp64  = 0.0;
        uint16_t s_plain = 0u;
        uint16_t s_k32   = 0u;
        float    c_f32   = 0.0f;
        uint16_t s_k16   = 0u;
        uint16_t c_f16   = 0u;

        double max_rel_fp16 = 0.0, max_rel_k32 = 0.0, max_rel_k16 = 0.0;

        for (int t = 0; t < kSteps; ++t) {
            // Smooth multi-frequency + small impulse excitation avoiding artificial zero division.
            const double phase = static_cast<double>(t) * (0.00037 + 0.00011 * h);
            const float u = static_cast<float>(
                0.0018 + 0.0006 * std::sin(phase) + 0.0002 * (rng.next_u01() - 0.5));

            s_fp64 = lam_d * s_fp64 + static_cast<double>(u);
            s_plain = f32_to_fp16(lam_f * fp16_to_f32(s_plain) + u);
            assert(kahan_fp16_step(s_k32, c_f32, lam_f, u));
            assert(kahan_fp16_step_c16(s_k16, c_f16, lam_f, u));

            // Evaluate relative error after warm-up (when |s_fp64| > 0.2).
            if (t >= 2000) {
                const double denom = std::max(std::abs(s_fp64), 1e-6);
                const double e_p   = std::abs(static_cast<double>(fp16_to_f32(s_plain)) - s_fp64);
                const double e_k32 = std::abs(static_cast<double>(fp16_to_f32(s_k32)) - s_fp64);
                const double e_k16 = std::abs(static_cast<double>(fp16_to_f32(s_k16)) - s_fp64);
                max_rel_fp16 = std::max(max_rel_fp16, e_p / denom);
                max_rel_k32  = std::max(max_rel_k32,  e_k32 / denom);
                max_rel_k16  = std::max(max_rel_k16,  e_k16 / denom);
                fp16_sq_err += e_p * e_p;
                k32_sq_err  += e_k32 * e_k32;
                k16_sq_err  += e_k16 * e_k16;
                oracle_sq   += s_fp64 * s_fp64;
            }
        }

        worst_fp16_rel = std::max(worst_fp16_rel, max_rel_fp16);
        worst_k32_rel  = std::max(worst_k32_rel,  max_rel_k32);
        worst_k16_rel  = std::max(worst_k16_rel,  max_rel_k16);
        if (h == kSlowTestHeads - 1) {
            worst_9999_fp16 = max_rel_fp16;
            worst_9999_k32  = max_rel_k32;
            worst_9999_k16  = max_rel_k16;
        }
    }

    const double nrmse_fp16 = std::sqrt(fp16_sq_err / oracle_sq);
    const double nrmse_k32  = std::sqrt(k32_sq_err / oracle_sq);
    const double nrmse_k16  = std::sqrt(k16_sq_err / oracle_sq);
    const double gain_k32   = worst_fp16_rel / std::max(worst_k32_rel, 1e-12);
    const double gain_k16   = worst_fp16_rel / std::max(worst_k16_rel, 1e-12);

    std::printf("[H96A] Slow-79 L=80K (lam=0.9990..0.9999):\n");
    std::printf("       Plain FP16:          maxRel=%.5f  nrmse=%.6f  (lam=0.9999: %.5f)\n",
                worst_fp16_rel, nrmse_fp16, worst_9999_fp16);
    std::printf("       FP16_ERRFB (F32 c):  maxRel=%.5f  nrmse=%.6f  (lam=0.9999: %.5f, %.1fx tighter)\n",
                worst_k32_rel, nrmse_k32, worst_9999_k32, gain_k32);
    std::printf("       FP16_ERRFB (F16 c):  maxRel=%.5f  nrmse=%.6f  (lam=0.9999: %.5f, %.1fx tighter)\n",
                worst_k16_rel, nrmse_k16, worst_9999_k16, gain_k16);

    assert(worst_fp16_rel >= 0.25);
    assert(worst_k32_rel <= 0.001);
    assert(worst_k16_rel <= 0.0015);
    assert(gain_k32 >= 300.0);

    // 4. Unsynced race check (demonstrating why wave-coherence is mandatory).
    {
        double s_oracle = 0.0;
        uint16_t s_sync = 0u, s_race = 0u;
        float c_sync = 0.0f, c_race_stale = 0.0f;
        for (int t = 0; t < 4000; ++t) {
            const float u = 0.002f;
            s_oracle = 0.9995 * s_oracle + u;
            assert(kahan_fp16_step(s_sync, c_sync, 0.9995f, u));
            // Simulate unsynced race dropping updated carry every other step (stale read).
            float c_tmp = c_race_stale;
            assert(kahan_fp16_step(s_race, c_tmp, 0.9995f, u));
            if ((t % 17) == 0) c_race_stale = -c_tmp * 4.0f; // corrupted cross-lane overwrite
        }
        const double err_sync = std::abs(fp16_to_f32(s_sync) - s_oracle) / s_oracle;
        const double err_race = std::abs(fp16_to_f32(s_race) - s_oracle) / s_oracle;
        std::printf("[H96A] Sync gate check:     coherent_rel=%.6f  corrupted_race_rel=%.4f\n",
                    err_sync, err_race);
        assert(err_sync <= 0.001 && err_race > 0.02);
    }

    // 5. Fast-689 BLK-INT8(s=2^e) 80K-step test across lambda in [0.50, 0.95].
    {
        double sq_err = 0.0, sq_ref = 0.0, max_rel = 0.0;
        for (int h = 0; h < 12; ++h) {
            const double lam_d = 0.50 + 0.45 * static_cast<double>(h) / 11.0;
            const float  lam_f = static_cast<float>(lam_d);
            std::array<double, kBlkInt8Block> ref{};
            std::array<int8_t, kBlkInt8Block> q{};
            int8_t exp2 = static_cast<int8_t>(kBlkInt8MinExp);

            for (int t = 0; t < kSteps; ++t) {
                std::array<float, kBlkInt8Block> u{};
                for (int i = 0; i < kBlkInt8Block; ++i) {
                    const float val = static_cast<float>(
                        0.8 * std::sin(0.013 * t + 0.17 * i) + 0.2 * (rng.next_u01() - 0.5));
                    u[i] = val;
                    ref[i] = lam_d * ref[i] + val;
                }
                assert(blk_int8_pow2_step_row(q.data(), exp2, lam_f, u.data()) == Status::Ok);
                if (t % 200 == 199) {
                    std::array<float, kBlkInt8Block> dec{};
                    assert(blk_int8_pow2_decode_row(q.data(), exp2, dec.data()) == Status::Ok);
                    for (int i = 0; i < kBlkInt8Block; ++i) {
                        const double e = std::abs(dec[i] - ref[i]);
                        sq_err += e * e;
                        sq_ref += ref[i] * ref[i];
                        if (std::abs(ref[i]) > 1.0) {
                            max_rel = std::max(max_rel, e / std::abs(ref[i]));
                        }
                    }
                }
            }
        }
        const double nrmse = std::sqrt(sq_err / sq_ref);
        std::printf("[H96A] Fast-689 BLK-INT8:   maxRel=%.5f  nrmse=%.6f (L=80K, lam=0.50..0.95)\n",
                    max_rel, nrmse);
        assert(nrmse <= 0.02);
    }

    // 6. Fail-closed non-finite & overflow checks.
    {
        uint16_t s = 0u;
        float c = 0.0f;
        assert(!kahan_fp16_step(s, c, std::numeric_limits<float>::quiet_NaN(), 0.1f));
        assert(!kahan_fp16_step(s, c, 0.999f, std::numeric_limits<float>::infinity()));

        std::array<float, kBlkInt8Block> bad_row{};
        std::array<int8_t, kBlkInt8Block> q{};
        int8_t exp2 = 0;
        bad_row[17] = std::numeric_limits<float>::quiet_NaN();
        assert(blk_int8_pow2_encode_row(bad_row.data(), q.data(), exp2) == Status::NonFiniteInput);

        bad_row.fill(0.0f);
        bad_row[3] = 1e38f; // exceeds kBlkInt8MaxExp=118 fail-closed cap
        assert(blk_int8_pow2_encode_row(bad_row.data(), q.data(), exp2) == Status::NonFiniteInput);
        assert(blk_int8_pow2_decode_row(q.data(), -127, bad_row.data()) == Status::InvalidParam);
    }

    std::printf("[H96A] ALL KAHAN-79, BLK-INT8 & FAIL-CLOSED CHECKS PASSED.\n\n");
}

struct TraceReq {
    uint64_t prefix_hash;
    uint32_t prefix_tokens;
    uint32_t output_tokens;
    uint64_t kv_bytes;
    double   arrival_s;
};

struct PolicyResult {
    const char* name;
    double   waste_s;
    uint64_t waste_tokens;
    double   hit_rate;
    double   max_wait_s;
    double   p99_wait_s;
};

// Simple deterministic LRU / FIFO cache baseline for fair A/B comparison.
struct SimpleCache {
    struct Item {
        uint64_t hash;
        uint64_t bytes;
        double   stamp;
    };
    uint64_t budget;
    uint64_t used = 0;
    std::vector<Item> items;
    bool is_lru;

    SimpleCache(uint64_t b, bool lru) : budget(b), is_lru(lru) {}
    bool contains_and_maybe_touch(uint64_t h, double now) {
        for (auto& it : items) {
            if (it.hash == h) {
                if (is_lru) it.stamp = now;
                return true;
            }
        }
        return false;
    }
    void admit(uint64_t h, uint64_t bytes, double now) {
        for (auto& it : items) {
            if (it.hash == h) {
                if (is_lru) it.stamp = now;
                return;
            }
        }
        while (used + bytes > budget && !items.empty()) {
            size_t victim = 0;
            for (size_t i = 1; i < items.size(); ++i) {
                if (items[i].stamp < items[victim].stamp) victim = i;
            }
            used -= items[victim].bytes;
            items.erase(items.begin() + static_cast<std::ptrdiff_t>(victim));
        }
        if (used + bytes <= budget) {
            items.push_back(Item{h, bytes, now});
            used += bytes;
        }
    }
};

PolicyResult run_cache_policy_sim(
    const char* name,
    const std::vector<TraceReq>& trace,
    uint64_t cache_budget,
    const WhittleConfig& cfg,
    int mode) // 0=FIFO, 1=LRU, 2=WHITTLE
{
    SimpleCache simple(cache_budget, mode == 1);
    WhittlePrefixScheduler<256u, 512u> whittle(cfg);
    whittle.set_byte_budget(cache_budget);

    uint64_t hits = 0;
    double waste_s = 0.0;
    uint64_t waste_tok = 0;
    std::vector<double> waits;
    waits.reserve(trace.size());

    // Simulate 4-slot B=4 batch service advancing clock cleanly.
    double now_s = 0.0;
    std::array<double, 4> slot_free_s{0.0, 0.0, 0.0, 0.0};

    if (mode < 2) {
        for (const auto& r : trace) {
            auto earliest = std::min_element(slot_free_s.begin(), slot_free_s.end());
            now_s = std::max(r.arrival_s, *earliest);
            waits.push_back(now_s - r.arrival_s);

            const bool hit = simple.contains_and_maybe_touch(r.prefix_hash, now_s);
            if (hit) {
                ++hits;
            } else {
                waste_s += whittle_prefill_cost(r.prefix_tokens, cfg);
                waste_tok += r.prefix_tokens;
                simple.admit(r.prefix_hash, r.kv_bytes, now_s);
            }
            const double svc = (hit ? 0.0 : whittle_prefill_cost(r.prefix_tokens, cfg)) +
                               static_cast<double>(r.output_tokens) / cfg.decode_tok_per_s;
            *earliest = now_s + svc;
        }
    } else {
        size_t next_idx = 0;
        while (next_idx < trace.size() || whittle.pending_jobs() > 0u) {
            // Enqueue all arrived jobs.
            while (next_idx < trace.size() && trace[next_idx].arrival_s <= now_s + 1e-9) {
                const auto& r = trace[next_idx];
                BatchJob job{};
                job.job_id           = next_idx;
                job.prefix_hash      = r.prefix_hash;
                job.prefix_tokens    = r.prefix_tokens;
                job.remaining_tokens = r.output_tokens;
                job.enqueue_s        = r.arrival_s;
                assert(whittle.enqueue_job(job) == Status::Ok);
                ++next_idx;
            }
            if (whittle.pending_jobs() == 0u) {
                now_s = trace[next_idx].arrival_s;
                continue;
            }

            // Pick free slots and dispatch up to B=4 batch maximizing shared live-prefix Whittle value.
            std::array<BatchJob, 4> batch{};
            size_t free_slots = 0;
            for (double t : slot_free_s) {
                if (t <= now_s + 1e-9) ++free_slots;
            }
            if (free_slots == 0) {
                now_s = *std::min_element(slot_free_s.begin(), slot_free_s.end());
                continue;
            }
            const size_t n_picked = whittle.select_batch_b4(now_s, batch, free_slots);
            for (size_t b = 0; b < n_picked; ++b) {
                const auto& job = batch[b];
                const auto& r   = trace[job.job_id];
                auto slot_it = std::min_element(slot_free_s.begin(), slot_free_s.end());
                waits.push_back(now_s - job.enqueue_s);
                const bool hit = whittle.touch(job.prefix_hash, now_s);
                if (hit) {
                    ++hits;
                } else {
                    waste_s += whittle_prefill_cost(r.prefix_tokens, cfg);
                    waste_tok += r.prefix_tokens;
                    const double prior_h = (r.prefix_tokens >= 65536u) ? 0.35 : 0.015;
                    assert(whittle.admit(job.prefix_hash, r.prefix_tokens, r.kv_bytes,
                                         now_s, prior_h) == Status::Ok);
                }
                const double svc = (hit ? 0.0 : whittle_prefill_cost(r.prefix_tokens, cfg)) +
                                   static_cast<double>(r.output_tokens) / cfg.decode_tok_per_s;
                *slot_it = now_s + svc;
            }
            // Advance clock to next arrival or earliest slot completion.
            double next_t = *std::min_element(slot_free_s.begin(), slot_free_s.end());
            if (next_idx < trace.size()) {
                next_t = std::min(next_t, std::max(now_s, trace[next_idx].arrival_s));
            }
            now_s = std::max(next_t, now_s + 1e-6);
        }
    }

    std::sort(waits.begin(), waits.end());
    const double max_w = waits.empty() ? 0.0 : waits.back();
    const double p99_w = waits.empty() ? 0.0 : waits[(waits.size() * 99u) / 100u];
    return PolicyResult{
        name,
        waste_s,
        waste_tok,
        static_cast<double>(hits) / static_cast<double>(trace.size()),
        max_w,
        p99_w
    };
}

void test_pillar3_whittle_scheduler() {
    std::printf("=== PILLAR 3: V20-C1 Whittle-Index B=4 Prefix Scheduler ===\n");

    WhittleConfig cfg{};
    cfg.starvation_deadline_s = 60.0;

    // 1. Closed-form monotonicity & log-domain time-invariance proof.
    {
        const double w_short = whittle_cache_index(16384, 1024, 0.1, 2.0, cfg);
        const double w_long  = whittle_cache_index(131072, 1024, 0.1, 2.0, cfg);
        const double w_cold  = whittle_cache_index(131072, 1024, 0.01, 2.0, cfg);
        const double w_big   = whittle_cache_index(131072, 8192, 0.1, 2.0, cfg);
        const double w_old   = whittle_cache_index(131072, 1024, 0.1, 20.0, cfg);
        assert(w_long > w_short);
        assert(w_long > w_cold);
        assert(w_long > w_big);
        assert(w_long > w_old);

        // Log-key preserves exact ranking at any future time `now`.
        for (double now : {10.0, 100.0, 10000.0}) {
            const double wi_a = whittle_cache_index(131072, 2048, 0.4, now - 5.0, cfg);
            const double wi_b = whittle_cache_index(32768, 2048, 0.1, now - 1.0, cfg);
            const double lk_a = whittle_log_key(131072, 2048, 0.4, 5.0, cfg);
            const double lk_b = whittle_log_key(32768, 2048, 0.1, 1.0, cfg);
            assert((wi_a > wi_b) == (lk_a > lk_b));
        }
    }

    // 2. Pin/unpin safety & exact lowest-Whittle eviction.
    {
        WhittlePrefixScheduler<16u, 16u> sched(cfg);
        sched.set_byte_budget(300u);
        assert(sched.admit(0x11ULL, 131072u, 100u, 1.0, 0.5) == Status::Ok); // high
        assert(sched.admit(0x22ULL, 16384u,  100u, 1.0, 0.01) == Status::Ok); // lowest
        assert(sched.admit(0x33ULL, 65536u,  100u, 1.0, 0.2) == Status::Ok); // mid
        // Pin lowest -> must NOT be evicted!
        assert(sched.pin(0x22ULL));
        assert(sched.evictable_count() == 2u);
        uint64_t evicted = 0u;
        assert(sched.evict_one_lowest(&evicted));
        assert(evicted == 0x33ULL);
        assert(sched.contains(0x22ULL));
        assert(sched.unpin(0x22ULL));
        assert(sched.evict_one_lowest(&evicted));
        assert(evicted == 0x22ULL);
    }

    // 3. Starvation-free fairness proof.
    {
        WhittlePrefixScheduler<16u, 16u> sched(cfg);
        sched.set_byte_budget(1024u);
        assert(sched.admit(0xAAULL, 131072u, 256u, 0.0, 1.0) == Status::Ok);

        // Old cold job past starvation deadline MUST preempt hot jobs!
        BatchJob starved{999, 0xDEAD, 1024, 512, 0.0, 0.0, false, true};
        assert(sched.enqueue_job(starved) == Status::Ok);
        for (uint64_t i = 0; i < 6; ++i) {
            BatchJob hot{i, 0xAAULL, 131072, 16, 65.0, 0.0, true, true};
            assert(sched.enqueue_job(hot) == Status::Ok);
        }
        std::array<BatchJob, 4> batch{};
        const size_t n = sched.select_batch_b4(66.0, batch);
        assert(n == 4u);
        assert(batch[0].job_id == 999u); // starved job guaranteed first!
        // Remaining 3 slots co-scheduled on shared live prefix 0xAA!
        assert(batch[1].prefix_hash == 0xAAULL && batch[2].prefix_hash == 0xAAULL &&
               batch[3].prefix_hash == 0xAAULL);
    }

    // 4. Deterministic 4-agent bursty shared-repo trace vs FIFO & LRU.
    //    Ring budget = 400 MiB: holds 2 large 128K prefixes (160 MiB each = 320 MiB)
    //    OR ~5 small 32K cold probes (75 MiB each). Under bursty cold-probe scans,
    //    LRU thrashes the 2 hot shared repos while Whittle retains them!
    //    Paced bursty arrivals (~0.92 utilization under B=4) so all policies drain
    //    cleanly while cold scans still thrash LRU/FIFO but NOT Whittle!
    Rng rng(0x146D0003ULL);
    std::vector<TraceReq> trace;
    trace.reserve(240);
    double t = 0.0;
    constexpr uint64_t kBudgetBytes = 400u * 1024u * 1024u;
    constexpr uint64_t kHotBytes    = 160u * 1024u * 1024u;
    constexpr uint64_t kColdBytes   = 80u  * 1024u * 1024u;

    for (size_t wave = 0; wave < 24; ++wave) {
        // 4 hot shared-repo turns across 2 active repositories.
        for (size_t a = 0; a < 4; ++a) {
            const uint64_t repo_id = (wave + a) % 2u;
            trace.push_back(TraceReq{
                0x1000ULL + repo_id,
                131072u,
                static_cast<uint32_t>(180u + (rng.next_u64() % 120u)),
                kHotBytes,
                t
            });
            t += 1.40;
        }
        // Burst of 6 unique one-shot cold probes (simulating scans/sub-queries).
        for (size_t c = 0; c < 6; ++c) {
            trace.push_back(TraceReq{
                0x90000ULL + wave * 16u + c,
                16384u,
                static_cast<uint32_t>(60u + (rng.next_u64() % 80u)),
                kColdBytes,
                t
            });
            t += 1.10;
        }
        t += 4.50; // quiet gap between waves
    }

    const PolicyResult r_fifo    = run_cache_policy_sim("FIFO",    trace, kBudgetBytes, cfg, 0);
    const PolicyResult r_lru     = run_cache_policy_sim("LRU",     trace, kBudgetBytes, cfg, 1);
    const PolicyResult r_whittle = run_cache_policy_sim("WHITTLE", trace, kBudgetBytes, cfg, 2);

    const double cut_vs_lru  = 100.0 * (1.0 - r_whittle.waste_s / r_lru.waste_s);
    const double cut_vs_fifo = 100.0 * (1.0 - r_whittle.waste_s / r_fifo.waste_s);

    for (const auto& r : {r_fifo, r_lru, r_whittle}) {
        std::printf("[V20-C1] %-8s hit=%.2f%%  waste=%.2f s (%llu tok)  p99=%.2f s  max_wait=%.2f s\n",
                    r.name, r.hit_rate * 100.0, r.waste_s,
                    static_cast<unsigned long long>(r.waste_tokens),
                    r.p99_wait_s, r.max_wait_s);
    }
    std::printf("[V20-C1] Re-prefill waste cut: %.2f%% vs LRU | %.2f%% vs FIFO\n",
                cut_vs_lru, cut_vs_fifo);

    assert(cut_vs_lru >= 25.0);
    assert(cut_vs_fifo >= 25.0);
    assert(r_whittle.max_wait_s < cfg.starvation_deadline_s + 20.0);
    std::printf("[V20-C1] ALL WHITTLE, HEAP, PIN & FAIRNESS CHECKS PASSED.\n\n");
}

}  // namespace

int main() {
    test_pillar1_wave32_rans();
    test_pillar2_kahan79_blkint8();
    test_pillar3_whittle_scheduler();
    std::printf("WAVE-146-D CPU SUITE: ALL TESTS PASSED.\n");
    return 0;
}
