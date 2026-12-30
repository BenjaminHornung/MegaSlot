// ============================================================================
// Standalone C++20 CPU Verification Suite for megaslot-pro7-sidecar (0% GPU)
//
// Verifies:
//   1. Exact 64 B Pro7CmdDesc / Pro7RspDesc ABI, checksums, fail-closed bounds
//   2. Multi-threaded lock-free HostShmSpscRing handoff (ASan + UBSan + TSan!)
//   3. Exact HBM2 15,872 MiB arena capacities (k_pro=0 & k_pro=96) + RTT_crit
//   4. EDEN-K4V2 parity vs nemochonk_eden_kv.hpp + FWHT-256 + Rademacher signs
//   5. Surprise-KV p02 Y1 (336 B) & Dual (576 B) + SidePoolIndex collision safety
//   6. Box64 outward-box 0-FN pruning (50,000 adversarial trials!)
//   7. INT4 Q8 (sdot4 mirror) & Q12 (udot8 3-slice mirror) + split-KV softmax
//   8. Pop!_OS / ROCR_VISIBLE_DEVICES / iGPU / ECC preflight validation
// ============================================================================

#define PRO7_CPU_TEST
#include "pro7_dsa_kernels_gfx906.hpp"
#include "nemochonk_eden_kv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace hf::pro7_sidecar;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

// Scalar mirrors of gfx906 dot instructions & Box64 UB.
int32_t cpu_sdot4(int32_t a, int32_t b, int32_t c) noexcept {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFF);
        const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFF);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
}

uint32_t cpu_udot8(uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t acc = c;
    for (int i = 0; i < 8; ++i) {
        acc += ((a >> (i * 4)) & 0xFu) * ((b >> (i * 4)) & 0xFu);
    }
    return acc;
}

int32_t cpu_unpack_4nib_i8x4(uint32_t u16) noexcept {
    const int32_t b0 = static_cast<int32_t>((u16 & 0xFu) * 2u) - 15;
    const int32_t b1 = static_cast<int32_t>(((u16 >> 4) & 0xFu) * 2u) - 15;
    const int32_t b2 = static_cast<int32_t>(((u16 >> 8) & 0xFu) * 2u) - 15;
    const int32_t b3 = static_cast<int32_t>(((u16 >> 12) & 0xFu) * 2u) - 15;
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24);
}

uint32_t cpu_pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

float cpu_score_i4_q8_sdot4(const uint8_t* row72, const uint16_t* q_fp16, const float* w) noexcept {
    uint16_t sc16[4];
    std::memcpy(sc16, row72 + 64, 8);
    float total = 0.0f;
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const uint16_t* qh = q_fp16 + h * kIdxDim;
        float hdot = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const float g_sc = pro7_fp16_to_f32(sc16[g]);
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(pro7_fp16_to_f32(qh[g * 32 + i])));
            const float q_sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            int32_t acc = 0;
            for (int j = 0; j < 8; ++j) {
                uint16_t ku16 = 0;
                std::memcpy(&ku16, row72 + g * 16 + j * 2, 2);
                const int32_t k4 = cpu_unpack_4nib_i8x4(ku16);
                const int d = g * 32 + j * 4;
                const int8_t q0 = static_cast<int8_t>(std::nearbyint(pro7_fp16_to_f32(qh[d + 0]) * inv));
                const int8_t q1 = static_cast<int8_t>(std::nearbyint(pro7_fp16_to_f32(qh[d + 1]) * inv));
                const int8_t q2 = static_cast<int8_t>(std::nearbyint(pro7_fp16_to_f32(qh[d + 2]) * inv));
                const int8_t q3 = static_cast<int8_t>(std::nearbyint(pro7_fp16_to_f32(qh[d + 3]) * inv));
                acc = cpu_sdot4(static_cast<int32_t>(cpu_pack_i8x4(q0, q1, q2, q3)), k4, acc);
            }
            hdot += static_cast<float>(acc) * g_sc * (0.5f * q_sc);
        }
        total += w[h] * std::max(0.0f, hdot);
    }
    return total;
}

float cpu_score_i4_q12_udot8(const uint8_t* row72, const uint16_t* q_fp16, const float* w) noexcept {
    uint16_t sc16[4];
    std::memcpy(sc16, row72 + 64, 8);
    uint32_t k_sum[4] = {};
    for (int g = 0; g < 4; ++g) {
        for (int p = 0; p < 4; ++p) {
            uint32_t ku4 = 0;
            std::memcpy(&ku4, row72 + g * 16 + p * 4, 4);
            k_sum[g] = cpu_udot8(0x11111111u, ku4, k_sum[g]);
        }
    }
    float total = 0.0f;
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const uint16_t* qh = q_fp16 + h * kIdxDim;
        float hdot = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const float g_sc = pro7_fp16_to_f32(sc16[g]);
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(pro7_fp16_to_f32(qh[g * 32 + i])));
            const float q_sc = (amax > 0.0f) ? (amax / 2047.0f) : 0.0f;
            const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            uint32_t i_hi = 0, i_mid = 0, i_lo = 0;
            int32_t q_sum = 0;
            for (int p = 0; p < 4; ++p) {
                uint32_t ku4 = 0;
                std::memcpy(&ku4, row72 + g * 16 + p * 4, 4);
                uint32_t q_hi = 0, q_mid = 0, q_lo = 0;
                for (int n = 0; n < 8; ++n) {
                    int32_t qi = static_cast<int32_t>(std::nearbyint(pro7_fp16_to_f32(qh[g * 32 + p * 8 + n]) * inv));
                    qi = std::clamp(qi, -2047, 2047);
                    q_sum += qi;
                    const uint32_t qu = static_cast<uint32_t>(qi + 2048);
                    q_lo  |= (qu & 0xFu) << (n * 4);
                    q_mid |= ((qu >> 4) & 0xFu) << (n * 4);
                    q_hi  |= ((qu >> 8) & 0xFu) << (n * 4);
                }
                i_hi  = cpu_udot8(q_hi,  ku4, i_hi);
                i_mid = cpu_udot8(q_mid, ku4, i_mid);
                i_lo  = cpu_udot8(q_lo,  ku4, i_lo);
            }
            const int32_t raw = static_cast<int32_t>((i_hi << 8) + (i_mid << 4) + i_lo)
                              - static_cast<int32_t>(k_sum[g] << 11);
            const int32_t exact2 = (raw << 1) - 15 * q_sum;
            hdot += static_cast<float>(exact2) * g_sc * (0.5f * q_sc);
        }
        total += w[h] * std::max(0.0f, hdot);
    }
    return total;
}

float cpu_score_i4_exact_fp32(const uint8_t* row72, const uint16_t* q_fp16, const float* w) noexcept {
    uint16_t sc16[4];
    std::memcpy(sc16, row72 + 64, 8);
    float total = 0.0f;
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const uint16_t* qh = q_fp16 + h * kIdxDim;
        float hdot = 0.0f;
        for (uint32_t d = 0; d < kIdxDim; ++d) {
            const uint8_t b = row72[d >> 1];
            const uint32_t nib = (d & 1u) ? ((b >> 4) & 0xFu) : (b & 0xFu);
            const float kv = (static_cast<float>(nib) - 7.5f) * pro7_fp16_to_f32(sc16[d >> 5]);
            hdot += pro7_fp16_to_f32(qh[d]) * kv;
        }
        total += w[h] * std::max(0.0f, hdot);
    }
    return total;
}

void cpu_build_box64_block(
    const uint8_t* idx_i4,
    uint32_t total_tok,
    uint32_t blk,
    Box64Meta8& meta,
    uint8_t mm[128]) noexcept
{
    const uint32_t lo_t = blk * 64u;
    const uint32_t hi_t = std::min(lo_t + 64u, total_tok);
    if (hi_t - lo_t < 64u) {
        std::memset(mm, 0xF0, 128);
        meta = Box64Meta8{{0u, kBoxFlagMutable, (blk == 0u) ? kBoxFlagSinkPin : uint16_t{0u}, 0u}};
        return;
    }
    float lo[128], hi[128], gm[4] = {};
    for (int d = 0; d < 128; ++d) {
        lo[d] = std::numeric_limits<float>::max();
        hi[d] = -std::numeric_limits<float>::max();
    }
    for (uint32_t t = lo_t; t < hi_t; ++t) {
        const uint8_t* kr = idx_i4 + uint64_t{t} * 72ull;
        uint16_t sc16[4];
        std::memcpy(sc16, kr + 64, 8);
        float gs[4];
        for (int g = 0; g < 4; ++g) {
            gs[g] = pro7_fp16_to_f32(sc16[g]);
            gm[g] = std::max(gm[g], gs[g]);
        }
        for (int d = 0; d < 128; ++d) {
            const uint8_t b = kr[d >> 1];
            const uint32_t nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
            const float kv = (static_cast<float>(nib) - 7.5f) * gs[d >> 5];
            lo[d] = std::min(lo[d], kv);
            hi[d] = std::max(hi[d], kv);
        }
    }
    uint16_t mb[4];
    float mf[4];
    for (int g = 0; g < 4; ++g) {
        uint16_t h = pro7_f32_to_fp16(gm[g]);
        if (pro7_fp16_to_f32(h) < gm[g]) h = static_cast<uint16_t>(h + 1u);
        mb[g] = static_cast<uint16_t>(h & kBoxScaleMask);
        mf[g] = pro7_fp16_to_f32(mb[g]);
    }
    for (int d = 0; d < 128; ++d) {
        const float mg = mf[d >> 5];
        if (mg == 0.0f) {
            mm[d] = 0x77u;
        } else {
            int ln = std::clamp(static_cast<int>(std::floor(lo[d] / mg + 7.5f)), 0, 15);
            int hn = std::clamp(static_cast<int>(std::ceil(hi[d] / mg + 7.5f)), 0, 15);
            while (ln > 0 && (static_cast<float>(ln) - 7.5f) * mg > lo[d]) --ln;
            while (hn < 15 && (static_cast<float>(hn) - 7.5f) * mg < hi[d]) ++hn;
            mm[d] = static_cast<uint8_t>((ln & 0xFu) | ((hn & 0xFu) << 4));
        }
    }
    meta = Box64Meta8{{mb[0], mb[1], mb[2], static_cast<uint16_t>(mb[3] | kBoxFlagBuilt)}};
}

float cpu_box64_ub_0fn(
    const uint16_t* q_fp16,
    const float*    w,
    const Box64Meta8& meta,
    const uint8_t   mm[128],
    float           extra_q_rel_err) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if ((meta.g_scale_flags[3] & kBoxFlagBuilt) == 0u) return kInf;
    if ((meta.g_scale_flags[0] & kBoxFlagVaultedInf) != 0u) return kInf;
    if ((meta.g_scale_flags[1] & kBoxFlagMutable) != 0u) return kInf;
    if ((meta.g_scale_flags[2] & kBoxFlagSinkPin) != 0u) return kInf;
    constexpr float kMinNormal = 1.17549435e-38f;
    constexpr float kUnitRtz = 1.19209290e-7f;
    constexpr float kGamma128 = (128.0f * kUnitRtz) / (1.0f - 128.0f * kUnitRtz);
    constexpr float kRelGuard = 1.6e-5f;
    float mg[4];
    for (int g = 0; g < 4; ++g) mg[g] = pro7_fp16_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
    float kn2 = 0.0f;
    for (int d = 0; d < 128; ++d) {
        const uint8_t p = mm[d];
        if ((p & 0xFu) > (p >> 4)) return kInf;
        const float kl = (static_cast<float>(p & 0xFu) - 7.5f) * mg[d >> 5];
        const float kh = (static_cast<float>(p >> 4) - 7.5f) * mg[d >> 5];
        const float mx = std::max(std::fabs(kl), std::fabs(kh));
        kn2 += mx * mx;
    }
    const float k_norm = std::sqrt(kn2) * (1.0f + kRelGuard);
    const float k_ne = k_norm * (1.0f + 1.0e-5f);
    float ub = 0.0f, sum_aw = 0.0f, extra_err = 0.0f, awqn = 0.0f;
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const float wh = w[h];
        if (wh == 0.0f) continue;
        const float aw = std::fabs(wh);
        float dub = 0.0f, dlb = 0.0f, sab = 0.0f, qn2 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float qv = pro7_fp16_to_f32(q_fp16[h * 128 + d]);
            const uint8_t p = mm[d];
            const float kl = (static_cast<float>(p & 0xFu) - 7.5f) * mg[d >> 5];
            const float kh = (static_cast<float>(p >> 4) - 7.5f) * mg[d >> 5];
            const float t0 = qv * kl, t1 = qv * kh;
            dub += std::max(t0, t1);
            dlb += std::min(t0, t1);
            sab += std::max(std::fabs(t0), std::fabs(t1));
            qn2 += qv * qv;
        }
        const float q_norm = std::sqrt(qn2) * (1.0f + kRelGuard);
        const float s1 = q_norm * k_ne;
        const float s1_e = s1 * (1.0f + extra_q_rel_err);
        const float dot_e = kGamma128 * sab + 128.0f * kMinNormal;
        const float vh = (wh > 0.0f) ? std::max(0.0f, dub + dot_e) : std::max(0.0f, dlb - dot_e);
        ub += wh * vh;
        sum_aw += aw * vh;
        awqn += aw * q_norm;
        extra_err += aw * (extra_q_rel_err * s1 + kGamma128 * s1_e + 128.0f * kMinNormal);
    }
    return ub + kRelGuard * (sum_aw + awqn * k_norm) + extra_err * (1.0f + 1.0e-5f) + 16.0f * kMinNormal + 1.0e-6f;
}

void test_abi_and_validation() {
    CHECK(sizeof(Pro7CmdDesc) == 64 && alignof(Pro7CmdDesc) == 64);
    CHECK(sizeof(Pro7RspDesc) == 64 && alignof(Pro7RspDesc) == 64);
    CHECK(sizeof(Pro7ShmHeader) == 256 && alignof(Pro7ShmHeader) == 64);
    CHECK(sizeof(AppendChunkHdr) == 64);
    CHECK(sizeof(SkvRecordHdr) == 8);
    CHECK(sizeof(SkvResidualY1) == 336);
    CHECK(sizeof(SkvDualK8v8) == 576);
    CHECK(sizeof(Box64Meta8) == 8);
    CHECK(Pro7ShmLayout::kAppendSlabOffset == 0x008C5000ull);
    CHECK(Pro7ShmLayout::kQoSlabBytes == 64ull * 140ull * 1024ull);

    CHECK(decode_req_bytes(1) == 9232ull);
    CHECK(decode_rsp_bytes(1) == 8256ull);
    CHECK(wire_bytes_per_layer(1) == 17488ull);
    CHECK(wire_bytes_per_layer(4) == 69952ull);
    CHECK(wire_bytes_per_step(4) == 559616ull);

    // Valid decode cmd
    Pro7CmdDesc c{};
    c.seq = 1;
    c.payload_offset = 64;
    c.payload_bytes = static_cast<uint32_t>(decode_req_bytes(4));
    c.layer = 3;
    c.n_tokens = 4;
    c.past_len = 100000;
    c.topk = 2048;
    c.opcode = static_cast<uint16_t>(Pro7Opcode::DsaDecodeStep);
    c.flags = kPro7FlagEden | kPro7FlagBox64 | kPro7FlagSurpriseKv;
    sign_cmd(c);
    CHECK(verify_cmd(c));
    CHECK(validate_cmd(c, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));

    // Bit flip must fail checksum + validate_cmd
    Pro7CmdDesc bad = c;
    bad.layer ^= 1u;
    CHECK(!verify_cmd(bad));
    CHECK(!validate_cmd(bad, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));

    // Unaligned payload_offset
    bad = c; bad.payload_offset = 65; sign_cmd(bad);
    CHECK(!validate_cmd(bad, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));

    // OOB layer / M / past_len / topk
    bad = c; bad.layer = 8; sign_cmd(bad);
    CHECK(!validate_cmd(bad, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));
    bad = c; bad.n_tokens = 9; sign_cmd(bad);
    CHECK(!validate_cmd(bad, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));
    bad = c; bad.past_len = 6201032; sign_cmd(bad);
    CHECK(!validate_cmd(bad, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));
    bad = c; bad.topk = 4097; sign_cmd(bad);
    CHECK(!validate_cmd(bad, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));

    // Append validation
    Pro7CmdDesc app{};
    app.seq = 2;
    app.layer = 0;
    app.opcode = static_cast<uint16_t>(Pro7Opcode::AppendKvChunk);
    app.n_tokens = 64;
    app.past_len = 0;
    app.flags = kPro7FlagHasSkvRes;
    app.aux = 2;
    app.payload_bytes = static_cast<uint32_t>(append_payload_bytes(64, 2, false));
    sign_cmd(app);
    CHECK(validate_cmd(app, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));
    app.payload_bytes -= 1; sign_cmd(app);
    CHECK(!validate_cmd(app, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));

    // W94-T1 P0-4: DsaPrefillChunk must enforce past_len + n_tokens <= max_tokens
    Pro7CmdDesc pf{};
    pf.seq = 3;
    pf.payload_offset = 0;
    pf.layer = 0;
    pf.opcode = static_cast<uint16_t>(Pro7Opcode::DsaPrefillChunk);
    pf.n_tokens = 64;
    pf.past_len = 6201031 - 64;
    pf.topk = 2048;
    pf.payload_bytes = static_cast<uint32_t>(decode_req_bytes(64));
    sign_cmd(pf);
    CHECK(validate_cmd(pf, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));
    pf.past_len = 6201031 - 63; sign_cmd(pf);
    CHECK(!validate_cmd(pf, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 6201031));

    // Response validation
    Pro7RspDesc r{};
    r.seq = 1;
    r.payload_offset = 128;
    r.payload_bytes = static_cast<uint32_t>(decode_rsp_bytes(4));
    r.status = static_cast<uint32_t>(Pro7Status::Ok);
    sign_rsp(r);
    CHECK(verify_rsp(r));
    CHECK(validate_rsp(r, Pro7ShmLayout::kQoSlabBytes));
    r.status = 99; sign_rsp(r);
    CHECK(!validate_rsp(r, Pro7ShmLayout::kQoSlabBytes));
}

void test_spsc_ring_mt() {
    alignas(64) std::array<uint8_t, Pro7CmdRing::required_bytes()> cmd_buf{};
    alignas(64) std::array<uint8_t, Pro7RspRing::required_bytes()> rsp_buf{};
    auto* cmd_ring = Pro7CmdRing::init_in_place(cmd_buf.data(), cmd_buf.size());
    auto* rsp_ring = Pro7RspRing::init_in_place(rsp_buf.data(), rsp_buf.size());
    CHECK(cmd_ring != nullptr && rsp_ring != nullptr);
    CHECK(Pro7CmdRing::tail_offset() - Pro7CmdRing::head_offset() >= 64u);
    CHECK(Pro7CmdRing::slots_offset() - Pro7CmdRing::tail_offset() >= 64u);

    constexpr uint64_t kIters =
#if defined(__SANITIZE_THREAD__)
        100000ull;
#else
        200000ull;
#endif

    std::atomic<uint64_t> bad_cnt{0};
    std::thread consumer([&]() {
        uint64_t expect = 1;
        while (expect <= kIters) {
            Pro7CmdDesc c{};
            if (cmd_ring->try_pop(c)) {
                if (!verify_cmd(c) || c.seq != expect || c.aux != static_cast<uint32_t>(expect * 7u)) {
                    bad_cnt.fetch_add(1, std::memory_order_relaxed);
                }
                Pro7RspDesc r{};
                r.seq = c.seq;
                r.aux = c.aux ^ 0x5A5A5A5Au;
                r.layer = c.layer;
                r.status = 0;
                sign_rsp(r);
                while (!rsp_ring->try_push(r)) std::this_thread::yield();
                ++expect;
            }
        }
    });

    for (uint64_t i = 1; i <= kIters; ++i) {
        Pro7CmdDesc c{};
        c.seq = i;
        c.layer = static_cast<uint32_t>(i & 7u);
        c.opcode = static_cast<uint16_t>(Pro7Opcode::PingRttBench);
        c.aux = static_cast<uint32_t>(i * 7u);
        sign_cmd(c);
        while (!cmd_ring->try_push(c)) std::this_thread::yield();

        if ((i & 31u) == 0u) {
            Pro7RspDesc r{};
            while (rsp_ring->try_pop(r)) {
                if (!verify_rsp(r) || r.aux != (static_cast<uint32_t>(r.seq * 7u) ^ 0x5A5A5A5Au)) {
                    bad_cnt.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    consumer.join();
    // Drain remaining responses
    Pro7RspDesc r{};
    while (rsp_ring->try_pop(r)) {
        if (!verify_rsp(r) || r.aux != (static_cast<uint32_t>(r.seq * 7u) ^ 0x5A5A5A5Au)) {
            bad_cnt.fetch_add(1, std::memory_order_relaxed);
        }
    }
    CHECK(bad_cnt.load() == 0);
    CHECK(cmd_ring->size_approx() == 0 && rsp_ring->size_approx() == 0);
}

void test_arena_and_rtt_crit() {
    // Dedicated k_pro=0 with Box64 + SKV p02 Y1 + WS512 + HybTree
    Pro7ArenaConfig cfg0;
    cfg0.k_pro = 0;
    CHECK(std::fabs(Pro7ArenaConfig{}.enable_box64 ? Pro7Hbm2ArenaLayout::effective_bytes_per_tok(cfg0) - 2569.04 : 1.0) < 1e-9);
    CHECK(Pro7Hbm2ArenaLayout::analytic_max_tokens_rounded(cfg0) == 6201033ull);
    const auto lay0 = Pro7Hbm2ArenaLayout::build_max_fit(cfg0);
    CHECK(lay0.ok);
    CHECK(lay0.max_tokens == 6201031ull); // exact 256 B-aligned fail-closed physical cap (0.48-tok rounding vs linear 6,201,033)
    CHECK(lay0.aligned_total_bytes <= kArenaBytes);
    CHECK(!Pro7Hbm2ArenaLayout::build(lay0.max_tokens + 1ull, cfg0).ok);
    CHECK((lay0.off_k4v2 % 256ull) == 0 && (lay0.off_idx_i4 % 256ull) == 0);
    CHECK((lay0.off_box64_meta % 256ull) == 0 && (lay0.off_box64_minmax % 256ull) == 0);
    CHECK((lay0.off_skv_pool % 256ull) == 0 && (lay0.off_pin_bitmap % 256ull) == 0);
    CHECK((lay0.off_sp_index % 256ull) == 0 && (lay0.off_workspace % 256ull) == 0);
    CHECK(lay0.off_idx_i4 >= lay0.off_k4v2 + lay0.bytes_k4v2);
    CHECK(lay0.off_workspace + lay0.bytes_workspace <= kArenaBytes);

    // Hybrid k_pro=96 (3.535 GiB)
    Pro7ArenaConfig cfg96;
    cfg96.k_pro = 96;
    CHECK(Pro7Hbm2ArenaLayout::analytic_max_tokens_rounded(cfg96) == 4723563ull);
    const auto lay96 = Pro7Hbm2ArenaLayout::build_max_fit(cfg96);
    CHECK(lay96.ok);
    CHECK(lay96.max_tokens == 4723562ull);
    CHECK(lay96.aligned_total_bytes <= kArenaBytes);
    CHECK(!Pro7Hbm2ArenaLayout::build(lay96.max_tokens + 1ull, cfg96).ok);

    // Dual 576 B ledger check (~6,109,709 linear)
    Pro7ArenaConfig cfg_dual = cfg0;
    cfg_dual.dual_k8v8 = true;
    CHECK(std::fabs(Pro7Hbm2ArenaLayout::effective_bytes_per_tok(cfg_dual) - 2607.44) < 1e-9);
    CHECK(Pro7Hbm2ArenaLayout::analytic_max_tokens_rounded(cfg_dual) == 6109709ull);

    // W94-T1 P0-3: verify 4-byte uint32_t* alignment & zero ResetSeq OOB on pin_bitmap across all 8 layers x 4 layouts!
    Pro7ArenaConfig cfg96_dual = cfg96;
    cfg96_dual.dual_k8v8 = true;
    for (const auto& ac : {cfg0, cfg_dual, cfg96, cfg96_dual}) {
        const auto lay = Pro7Hbm2ArenaLayout::build_max_fit(ac);
        CHECK(lay.ok);
        const uint64_t stride = lay.bytes_pin_bitmap / kDsaLayers;
        CHECK((stride % sizeof(uint32_t)) == 0ull);
        CHECK(stride == lay.pin_words_per_layer * sizeof(uint32_t));
        for (uint32_t l = 0; l < kDsaLayers; ++l) {
            const uint64_t loff = lay.layer_pin_bitmap_off(l);
            CHECK((loff % sizeof(uint32_t)) == 0ull);
            CHECK(loff + lay.pin_words_per_layer * sizeof(uint32_t) <= lay.off_pin_bitmap + lay.bytes_pin_bitmap);
        }
    }

    // Pure K4V2+idx check (~6,382,492 linear)
    Pro7ArenaConfig cfg_pure = cfg0;
    cfg_pure.enable_box64 = false;
    cfg_pure.enable_skv = false;
    CHECK(Pro7Hbm2ArenaLayout::analytic_max_tokens_rounded(cfg_pure) == 6382492ull);

    // Theorem U1 RTT_crit check (matching W93-R3 §2.5 within 0.1 us)
    // Back-check V/L such that @ 750 GB/s, T_sync=0 -> 131.6 us, T_sync=8 -> 116.6 us
    constexpr double kBx750 = 750.0e9;
    constexpr double kBx550 = 550.0e9;
    constexpr double kBp = 750.0e9 / (0.875); // (B_x+B_p)/B_p = 1.875 -> 15 us @ T_sync=8 -> B_p = 857.14 GB/s
    constexpr double kVL = 51.5175e6; // 51.5175 MB -> 68.69 us @ 750 GB/s => 65 + 68.69 - 2.09 = 131.60 us
    const double rc_0 = shortcut_ep2_rtt_crit_us(65.0, kVL, kBx750, kBp, 2.09, 0.0);
    const double rc_8 = shortcut_ep2_rtt_crit_us(65.0, kVL, kBx750, kBp, 2.09, 8.0);
    CHECK(std::fabs(rc_0 - 131.6) < 0.05);
    CHECK(std::fabs(rc_8 - 116.6) < 0.05);
    (void)kBx550;
}

void test_eden_and_skv_parity() {
    namespace ekv = hf::nemochonk::eden_kv;

    // Codebook & Rademacher sign exactness vs nemochonk_eden_kv.hpp
    for (uint32_t c = 0; c < 16; ++c) CHECK(pro7_lloyd4(c) == ekv::kLloydMax4b[c]);
    for (uint32_t c = 0; c < 4; ++c)  CHECK(pro7_lloyd2(c) == ekv::kLloydMax2b[c]);
    for (uint32_t l = 0; l < 8; ++l) {
        const auto rk = ekv::make_rademacher_signs(l, ekv::kRoleKey);
        const auto rv = ekv::make_rademacher_signs(l, ekv::kRoleValue);
        for (uint32_t d = 0; d < 256; ++d) {
            CHECK(pro7_rademacher_sign(l, kEdenRoleKey, d) == rk[d]);
            CHECK(pro7_rademacher_sign(l, kEdenRoleValue, d) == rv[d]);
        }
    }

    // EDEN K4V2 rotated dot orthogonality & FWHT-256 self-inverse <= 1e-5
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::array<float, 256> q{}, k{}, v{}, q_rot{}, k_unrot{}, v_unrot{};
    for (size_t d = 0; d < 256; ++d) { q[d] = nd(rng); k[d] = nd(rng); v[d] = nd(rng); }
    const auto rk = ekv::make_rademacher_signs(3, ekv::kRoleKey);
    const auto rv = ekv::make_rademacher_signs(3, ekv::kRoleValue);

    ekv::EdenK4V2Slot slot{};
    ekv::pack_k4(k.data(), slot.k4.data(), &slot.k_scale_eff, rk);
    ekv::pack_v2(v.data(), slot.v2.data(), &slot.v_scale_eff, rv);
    ekv::rotate_query(q.data(), rk, q_rot.data());
    ekv::unpack_k4(slot.k4.data(), slot.k_scale_eff, rk, k_unrot.data());
    ekv::unpack_v2(slot.v2.data(), slot.v_scale_eff, rv, v_unrot.data());

    double dot_orig = 0.0, dot_rot = 0.0;
    const float ks = pro7_fp16_to_f32(slot.k_scale_eff);
    for (size_t d = 0; d < 256; ++d) {
        dot_orig += static_cast<double>(q[d]) * static_cast<double>(k_unrot[d]);
        const uint8_t nib = (d & 1u) ? (slot.k4[d >> 1] >> 4) : (slot.k4[d >> 1] & 0xFu);
        dot_rot += static_cast<double>(q_rot[d]) * static_cast<double>(pro7_lloyd4(nib) * ks);
    }
    CHECK(std::fabs(dot_orig - dot_rot) <= 1e-4);

    // Surprise-KV Y1 336 B residual split/merge exactness (0-bit loss over ALL [-128..127])
    for (int val = -128; val <= 127; ++val) {
        uint8_t kh = 0, kl = 0, vh = 0, vl = 0;
        y1_split_k8(static_cast<int8_t>(val), kh, kl);
        CHECK(y1_merge_k8(kh, kl) == static_cast<int8_t>(val));
        y1_split_v8(static_cast<int8_t>(val), vh, vl);
        CHECK(y1_merge_v8(vh, vl) == static_cast<int8_t>(val));
    }

    // Full SidePoolIndex + Y1 336 B + Dual 576 B collision-safe lookup parity
    constexpr uint32_t kSlots = 64;
    constexpr uint32_t kCap = 128;
    std::vector<uint32_t> sp_idx(kCap, kSidePoolEmptySlot);
    std::vector<uint32_t> pin_bm(64, 0u);
    std::vector<SkvResidualY1> pool_y1(kSlots);
    std::vector<uint8_t> base_k4v2(2048 * kK4V2RowBytes, 0u);
    std::vector<std::array<int8_t, 256>> ref_k8(kSlots), ref_v8(kSlots);

    std::uniform_int_distribution<int> id8(-128, 127);
    std::vector<uint32_t> pinned_toks;
    for (uint32_t s = 0; s < 40; ++s) {
        const uint32_t tok = s * 47u + 3u;
        pinned_toks.push_back(tok);
        auto& rec = pool_y1[s];
        rec = {};
        rec.tok_id = tok;
        rec.flags = kSkvFlagValid;
        rec.k8_scale_eff_fp16 = pro7_f32_to_fp16(0.05f);
        rec.v8_scale_eff_fp16 = pro7_f32_to_fp16(0.04f);
        uint8_t* brow = base_k4v2.data() + uint64_t{tok} * kK4V2RowBytes;
        for (uint32_t d = 0; d < 256; d += 4) {
            uint8_t v6s[4];
            for (uint32_t j = 0; j < 4; ++j) {
                const int8_t kv = static_cast<int8_t>(id8(rng));
                const int8_t vv = static_cast<int8_t>(id8(rng));
                ref_k8[s][d + j] = kv;
                ref_v8[s][d + j] = vv;
                uint8_t kh = 0, kl = 0, vh = 0, vl = 0;
                y1_split_k8(kv, kh, kl);
                y1_split_v8(vv, vh, vl);
                if (((d + j) & 1u) == 0u) {
                    brow[(d + j) >> 1] = kh;
                    rec.k4_lo[(d + j) >> 1] = kl;
                } else {
                    brow[(d + j) >> 1] |= static_cast<uint8_t>(kh << 4);
                    rec.k4_lo[(d + j) >> 1] |= static_cast<uint8_t>(kl << 4);
                }
                brow[128 + ((d + j) >> 2)] |= static_cast<uint8_t>(vh << (j * 2));
                v6s[j] = vl;
            }
            pack_4x_u6(v6s, rec.v6_lo + (d >> 2) * 3);
        }
        const uint32_t start = side_pool_bucket(tok, kCap);
        bool ins = false;
        for (uint32_t p = 0; p < 8; ++p) {
            const uint32_t idx = (start + p) % kCap;
            if (sp_idx[idx] == kSidePoolEmptySlot) {
                sp_idx[idx] = s;
                pin_bm[tok >> 5] |= (1u << (tok & 31u));
                ins = true;
                break;
            }
        }
        CHECK(ins);
    }

    float max_err = 0.0f;
    for (uint32_t si = 0; si < pinned_toks.size(); ++si) {
        const uint32_t tok = pinned_toks[si];
        CHECK(((pin_bm[tok >> 5] >> (tok & 31u)) & 1u) == 1u);
        const uint32_t start = side_pool_bucket(tok, kCap);
        int32_t found = -1;
        for (uint32_t p = 0; p < 8; ++p) {
            const uint32_t slot = sp_idx[(start + p) % kCap];
            if (slot == kSidePoolEmptySlot) break;
            if (pool_y1[slot].tok_id == tok) { found = static_cast<int32_t>(slot); break; }
        }
        CHECK(found == static_cast<int32_t>(si));
        const uint8_t* brow = base_k4v2.data() + uint64_t{tok} * kK4V2RowBytes;
        const auto& rec = pool_y1[static_cast<size_t>(found)];
        const float ks8 = pro7_fp16_to_f32(rec.k8_scale_eff_fp16);
        const float vs8 = pro7_fp16_to_f32(rec.v8_scale_eff_fp16);
        for (uint32_t d = 0; d < 256; ++d) {
            const uint8_t kb = brow[d >> 1];
            const uint8_t klb = rec.k4_lo[d >> 1];
            const uint8_t kh = (d & 1u) ? (kb >> 4) : (kb & 0xFu);
            const uint8_t kl = (d & 1u) ? (klb >> 4) : (klb & 0xFu);
            const int8_t mk = y1_merge_k8(kh, kl);
            const uint8_t vh = (brow[128 + (d >> 2)] >> ((d & 3u) * 2)) & 0x3u;
            const uint8_t vl = unpack_u6(rec.v6_lo, d);
            const int8_t mv = y1_merge_v8(vh, vl);
            max_err = std::max(max_err, std::fabs(mk * ks8 - ref_k8[si][d] * ks8));
            max_err = std::max(max_err, std::fabs(mv * vs8 - ref_v8[si][d] * vs8));
        }
    }
    CHECK(max_err <= 1e-5f);

    // W94-T1 P1-4: 64-probe SidePoolIndex at 2x load factor (load = 0.5) achieves 0 overflows over 50K random tokens
    {
        constexpr uint32_t kN = 50000u;
        constexpr uint32_t kCapStress = kN * 2u;
        std::vector<uint32_t> tbl(kCapStress, kSidePoolEmptySlot);
        uint32_t fails = 0;
        std::mt19937 rng_s(9401u);
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t tok = (rng_s() % 5000000u);
            const uint32_t sb = side_pool_bucket(tok, kCapStress);
            bool placed = false;
            for (uint32_t p = 0; p < kSkvMaxProbe; ++p) {
                const uint32_t idx = (sb + p) % kCapStress;
                if (tbl[idx] == kSidePoolEmptySlot) {
                    tbl[idx] = i;
                    placed = true;
                    break;
                }
            }
            if (!placed) ++fails;
        }
        CHECK(fails == 0u);
    }

    // Split-KV online-softmax combine parity vs single-pass FP32 softmax
    std::vector<float> logits(256), vals(256);
    for (size_t i = 0; i < 256; ++i) { logits[i] = nd(rng) * 3.0f; vals[i] = nd(rng); }
    double r_max = -1e300;
    for (float x : logits) r_max = std::max(r_max, static_cast<double>(x));
    double r_l = 0.0, r_o = 0.0;
    for (size_t i = 0; i < 256; ++i) {
        const double w = std::exp(static_cast<double>(logits[i]) - r_max);
        r_l += w; r_o += w * static_cast<double>(vals[i]);
    }
    const double r_out = r_o / r_l;
    const double r_lse = r_max + std::log(r_l);

    constexpr int kSplits = 15;
    float sm[kSplits], sl[kSplits], so[kSplits];
    for (int s = 0; s < kSplits; ++s) {
        const size_t b = (256u * s) / kSplits;
        const size_t e = (256u * (s + 1)) / kSplits;
        float ml = -3.4e38f, ll = 0.0f, ol = 0.0f;
        for (size_t i = b; i < e; ++i) {
            const float mn = std::max(ml, logits[i]);
            const float corr = (ll > 0.0f) ? std::exp(ml - mn) : 0.0f;
            const float pw = std::exp(logits[i] - mn);
            ll = ll * corr + pw;
            ol = ol * corr + pw * vals[i];
            ml = mn;
        }
        sm[s] = ml; sl[s] = ll; so[s] = ol;
    }
    float gm = -3.4e38f;
    for (int s = 0; s < kSplits; ++s) if (sl[s] > 0.0f) gm = std::max(gm, sm[s]);
    float gl = 0.0f, go = 0.0f;
    for (int s = 0; s < kSplits; ++s) {
        if (sl[s] <= 0.0f) continue;
        const float w = std::exp(sm[s] - gm);
        gl += sl[s] * w;
        go += so[s] * w;
    }
    CHECK(std::fabs(static_cast<double>(go / gl) - r_out) <= 1e-5);
    CHECK(std::fabs(static_cast<double>(gm + std::log(gl)) - r_lse) <= 1e-5);
}

void test_box64_0fn_and_int4_parity() {
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> unib(0, 15);
    std::uniform_real_distribution<float> scd(0.01f, 0.5f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr uint32_t kBlocks = 10;
    constexpr uint32_t kTokens = kBlocks * 64u;
    std::vector<uint8_t> idx_i4(kTokens * 72ull, 0u);
    for (uint32_t t = 0; t < kTokens; ++t) {
        uint8_t* row = idx_i4.data() + uint64_t{t} * 72ull;
        for (int b = 0; b < 64; ++b) {
            row[b] = static_cast<uint8_t>(unib(rng) | (unib(rng) << 4));
        }
        uint16_t sc16[4];
        for (int g = 0; g < 4; ++g) sc16[g] = pro7_f32_to_fp16(scd(rng));
        std::memcpy(row + 64, sc16, 8);
    }

    std::vector<Box64Meta8> metas(kBlocks);
    std::vector<uint8_t> mms(kBlocks * 128u);
    for (uint32_t b = 0; b < kBlocks; ++b) {
        cpu_build_box64_block(idx_i4.data(), kTokens, b, metas[b], mms.data() + b * 128u);
    }

    // Exact algebraic parity check of 3-slice udot8 Q12 vs naive int64 reference (0 integer error!)
    int64_t max_q12_int_err = 0;
    for (int t = 0; t < 200; ++t) {
        uint8_t row[72]{};
        for (int b = 0; b < 64; ++b) row[b] = static_cast<uint8_t>(unib(rng) | (unib(rng) << 4));
        for (int g = 0; g < 4; ++g) {
            int32_t qi[32];
            uint32_t ksum = 0, ihi = 0, imid = 0, ilo = 0;
            int32_t qsum = 0;
            int64_t ref2 = 0;
            for (int p = 0; p < 4; ++p) {
                uint32_t ku4 = 0;
                std::memcpy(&ku4, row + g * 16 + p * 4, 4);
                ksum = cpu_udot8(0x11111111u, ku4, ksum);
                uint32_t qhi = 0, qmid = 0, qlo = 0;
                for (int n = 0; n < 8; ++n) {
                    const int d = p * 8 + n;
                    qi[d] = std::uniform_int_distribution<int>(-2047, 2047)(rng);
                    qsum += qi[d];
                    const uint32_t u = (ku4 >> (n * 4)) & 0xFu;
                    ref2 += static_cast<int64_t>(qi[d]) * (2 * static_cast<int64_t>(u) - 15);
                    const uint32_t qu = static_cast<uint32_t>(qi[d] + 2048);
                    qlo  |= (qu & 0xFu) << (n * 4);
                    qmid |= ((qu >> 4) & 0xFu) << (n * 4);
                    qhi  |= ((qu >> 8) & 0xFu) << (n * 4);
                }
                ihi  = cpu_udot8(qhi,  ku4, ihi);
                imid = cpu_udot8(qmid, ku4, imid);
                ilo  = cpu_udot8(qlo,  ku4, ilo);
            }
            const int32_t raw = static_cast<int32_t>((ihi << 8) + (imid << 4) + ilo)
                              - static_cast<int32_t>(ksum << 11);
            const int64_t exact2 = (static_cast<int64_t>(raw) << 1) - 15LL * qsum;
            max_q12_int_err = std::max(max_q12_int_err, static_cast<int64_t>(std::llabs(exact2 - ref2)));
        }
    }
    CHECK(max_q12_int_err == 0);

    // 50,000 adversarial Box64 checks across random queries & signed weights (0 FN required!)
    int64_t fn_exact = 0, fn_q8 = 0, fn_q12 = 0;
    float max_q12_rel = 0.0f;
    uint16_t q_fp16[kIdxHeads * kIdxDim];
    float w[kIdxHeads];

    for (int trial = 0; trial < 50000; ++trial) {
        const uint32_t b = static_cast<uint32_t>(trial % kBlocks);
        const uint32_t tok = b * 64u + static_cast<uint32_t>((trial / kBlocks) % 64u);
        for (uint32_t i = 0; i < kIdxHeads * kIdxDim; ++i) q_fp16[i] = pro7_f32_to_fp16(nd(rng));
        for (uint32_t h = 0; h < kIdxHeads; ++h) w[h] = nd(rng);

        const uint8_t* row = idx_i4.data() + uint64_t{tok} * 72ull;
        const float s_ex = cpu_score_i4_exact_fp32(row, q_fp16, w);
        const float ub_ex = cpu_box64_ub_0fn(q_fp16, w, metas[b], mms.data() + b * 128u, 0.0f);
        if (s_ex > ub_ex) ++fn_exact;

        if (trial < 2000) {
            const float s_q8 = cpu_score_i4_q8_sdot4(row, q_fp16, w);
            const float s_q12 = cpu_score_i4_q12_udot8(row, q_fp16, w);
            const float ub_q8 = cpu_box64_ub_0fn(q_fp16, w, metas[b], mms.data() + b * 128u, 1.0f / 127.0f);
            const float ub_q12 = cpu_box64_ub_0fn(q_fp16, w, metas[b], mms.data() + b * 128u, 1.0f / 2047.0f);
            if (s_q8 > ub_q8) ++fn_q8;
            if (s_q12 > ub_q12) ++fn_q12;
            // Cancellation-free Cauchy-Schwarz relative error denominator: sum_h |w_h| * ||q_h||_2 * ||k||_2
            uint16_t sc16[4];
            std::memcpy(sc16, row + 64, 8);
            double kn2 = 0.0;
            for (uint32_t d = 0; d < kIdxDim; ++d) {
                const uint8_t bt = row[d >> 1];
                const uint32_t nib = (d & 1u) ? (bt >> 4) : (bt & 0xFu);
                const double kv = (static_cast<double>(nib) - 7.5) * static_cast<double>(pro7_fp16_to_f32(sc16[d >> 5]));
                kn2 += kv * kv;
            }
            const double kn = std::sqrt(kn2);
            double mag = 1.0;
            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                double qn2 = 0.0;
                for (uint32_t d = 0; d < kIdxDim; ++d) {
                    const double qv = static_cast<double>(pro7_fp16_to_f32(q_fp16[h * kIdxDim + d]));
                    qn2 += qv * qv;
                }
                mag += std::fabs(static_cast<double>(w[h])) * std::sqrt(qn2) * kn;
            }
            max_q12_rel = std::max(max_q12_rel, static_cast<float>(std::fabs(static_cast<double>(s_q12) - static_cast<double>(s_ex)) / mag));
        }
    }
    CHECK(fn_exact == 0);
    CHECK(fn_q8 == 0);
    CHECK(fn_q12 == 0);
    std::printf("  box64 0-FN (50K): fn_exact=%lld fn_q8=%lld fn_q12=%lld max_q12_int_err=%lld max_q12_rel=%.6e\n",
                static_cast<long long>(fn_exact), static_cast<long long>(fn_q8),
                static_cast<long long>(fn_q12), static_cast<long long>(max_q12_int_err),
                static_cast<double>(max_q12_rel));
    CHECK(max_q12_rel <= 1.0e-3f);

    // Flagged blocks (mutable / vaulted / sink / unbuilt) must fail-closed to +inf.
    for (uint32_t i = 0; i < kIdxHeads * kIdxDim; ++i) q_fp16[i] = pro7_f32_to_fp16(0.5f);
    for (uint32_t h = 0; h < kIdxHeads; ++h) w[h] = 1.0f;
    Box64Meta8 fm = metas[0];
    fm.g_scale_flags[1] |= kBoxFlagMutable;
    CHECK(std::isinf(cpu_box64_ub_0fn(q_fp16, w, fm, mms.data(), 0.0f)));
    fm = metas[0];
    fm.g_scale_flags[0] |= kBoxFlagVaultedInf;
    CHECK(std::isinf(cpu_box64_ub_0fn(q_fp16, w, fm, mms.data(), 0.0f)));
    fm = metas[0];
    fm.g_scale_flags[2] |= kBoxFlagSinkPin;
    CHECK(std::isinf(cpu_box64_ub_0fn(q_fp16, w, fm, mms.data(), 0.0f)));
    fm = metas[0];
    fm.g_scale_flags[3] &= ~kBoxFlagBuilt;
    CHECK(std::isinf(cpu_box64_ub_0fn(q_fp16, w, fm, mms.data(), 0.0f)));
}

void test_preflight_logic() {
    Pro7SidecarPreflightInput good;
    good.amd_agents = {"gfx906:sramecc+:xnack-"};
    good.env = {{"HSA_USERPTR_FOR_PAGED_MEM", "0"}, {"HSA_SVM_FOR_PAGED_MEM", "0"}};
    good.kernel_cmdline = "amdgpu.vm_fragment_size=9 ttm.pages_limit=6291456 pcie_aspm=off iommu=pt";
    good.os_id = "pop";
    good.cmdline_is_live_proc = true;
    good.memlock_unlimited = true;
    good.rocr_visible_set = true;
    good.rocr_visible_value = "GPU-0123456789abcdef";
    CHECK(evaluate_preflight(good).ok());

    auto bad = good;
    bad.amd_agents = {"gfx906:sramecc-:xnack-"};
    CHECK(evaluate_preflight(bad).has("ECC_OFF"));

    bad = good;
    bad.amd_agents = {"gfx906:sramecc+:xnack-", "gfx1036"};
    CHECK(evaluate_preflight(bad).has("IGPU_GFX1036"));

    bad = good;
    bad.cmdline_is_live_proc = false;
    CHECK(evaluate_preflight(bad).has("POP_CMDLINE_NOT_LIVE"));

    bad = good;
    bad.kernel_cmdline = "pcie_aspm=off iommu=pt";
    const auto r_cmd = evaluate_preflight(bad);
    CHECK(r_cmd.has("VM_FRAGMENT_SIZE") && r_cmd.has("TTM_PAGES_LIMIT"));

    bad = good;
    bad.rocr_visible_set = false;
    CHECK(evaluate_preflight(bad).has("ROCR_VISIBLE_UNSET"));

    bad = good;
    bad.env.emplace_back("HSA_OVERRIDE_GFX_VERSION", "9.0.6");
    CHECK(evaluate_preflight(bad).has("HSA_OVERRIDE_SET"));

    bad = good;
    bad.memlock_unlimited = false;
    bad.memlock_bytes = 1024;
    CHECK(evaluate_preflight(bad).has("ULIMIT_MEMLOCK"));
}

// CPU model of the byte histograms, Wave64 compaction and stable scatter.
void check_selection(const std::vector<float>& scores, uint32_t hot, uint32_t n,
                     uint32_t k, uint32_t m, uint32_t rows) {
    k = std::min(n, k);
    const uint32_t waves = 4 * ((kPro7GridCtas + rows - 1 - m) / rows);
    const uint32_t span = (n + waves - 1) / waves;
    std::vector<std::vector<uint32_t>> stripes(waves);
    std::vector<uint32_t> expected;
    for (uint32_t i = 0; i < n; ++i) {
        stripes[i / span].push_back(hot + i);
        expected.push_back(hot + i);
    }
    std::partial_sort(expected.begin(), expected.begin() + k, expected.end(),
        [&](uint32_t a, uint32_t b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
    expected.resize(k);

    uint32_t prefix = 0, mask = 0, rank = k;
    for (int shift : {24, 16, 8, 0}) {
        std::array<uint32_t, 256> hist{};
        for (auto& stripe : stripes) {
            std::vector<uint32_t> compact;
            for (auto id : stripe) {
                const uint32_t key = pro7_score_key(scores[id]);
                if (shift == 8 && key >= prefix) compact.push_back(id);
                if ((key & mask) == prefix) ++hist[(key >> shift) & 255u];
            }
            if (shift == 8 && compact.size() <= 1024) stripe.swap(compact);
        }
        for (int bin = 255; bin >= 0; --bin) {
            if (rank <= hist[bin]) {
                prefix |= uint32_t(bin) << shift;
                break;
            }
            rank -= hist[bin];
        }
        mask |= 255u << shift;
    }
    std::vector<uint32_t> actual(k, UINT32_MAX);
    uint32_t above = 0, same = 0;
    for (const auto& stripe : stripes) {
        for (auto id : stripe) {
            const uint32_t key = pro7_score_key(scores[id]);
            if (key > prefix) actual.at(above++) = id;
            if (key == prefix && same < rank) actual.at(k - rank + same++) = id;
        }
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    CHECK(actual == expected && above + same == k);
}

void test_radix_selection() {
    std::mt19937 rng(104);
    std::vector<float> scores(100000);
    for (int kind = 0; kind < 4; ++kind) {
        for (float& x : scores) {
            const float u = static_cast<float>(rng() % 1000000) / 1000000.0f;
            if (kind == 0) x = 2 * u - 1;
            if (kind == 1) x = u < 0.97f ? -1.0f : u;
            if (kind == 2) x = rng() & 1 ? -0.0f : 0.0f;
            if (kind == 3) x = 1.0f;
        }
        if (kind == 3) scores.back() = std::nextafter(1.0f, 2.0f);
        for (uint32_t k : {1u, 37u, 2048u, 4096u}) {
            check_selection(scores, 0, 100000, k, 0, 1);
            check_selection(scores, 13, 99987, k, 7, 8);
            for (uint32_t rows = 2; rows <= 7; ++rows)
                check_selection(scores, 0, 2049, k, rows - 1, rows);
        }
    }
    // A hotter prefix and higher-scoring future tokens must both be excluded.
    constexpr uint32_t past = 5000, hot = 2871;
    for (uint32_t i = 0; i < scores.size(); ++i) scores[i] = i < hot ? 1e6f : float(i);
    for (uint32_t m = 0; m < 4; ++m) {
        const uint32_t n = pro7_visible(past, hot, m, true);
        CHECK(hot + n == past + m + 1);
        CHECK(pro7_visible(past, hot, m, false) == past - hot);
        check_selection(scores, hot, n, 2048, m, 4);
        check_selection(scores, past, pro7_visible(past, past, m, true), 2048, m, 4);
    }
}

} // namespace

int main() {
    test_radix_selection();
    test_abi_and_validation();
    test_spsc_ring_mt();
    test_arena_and_rtt_crit();
    test_eden_and_skv_parity();
    test_box64_0fn_and_int4_parity();
    test_preflight_logic();
    std::printf("test_pro7_sidecar_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
