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
#include "nemochonk_pro7_ipc_client.hpp"
#include "pro7_brain_ext_protocol.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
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

void test_hybrid_and_replay() {
    namespace ipc = hf::nemochonk::pro7_ipc;
    static_assert(kShmAbiVer == 2 && static_cast<uint16_t>(Pro7Opcode::DsaDecodeRolmR2) == 9);
    Pro7CmdDesc cmd{};
    cmd.opcode = static_cast<uint16_t>(Pro7Opcode::AppendKvChunk);
    cmd.flags = kPro7FlagMultiSlot | kPro7FlagHasSkvRes;
    cmd.payload_offset = 3 * Pro7ShmLayout::kAppendSlotBytes;
    for (uint32_t bytes : {1408u, 8191u, 8192u, 1310720u}) {
        cmd.payload_bytes = bytes;
        route_append(cmd, false);
        CHECK(verify_cmd(cmd) && (cmd.flags & kPro7FlagCoherentAppend));
        route_append(cmd, true);
        CHECK(verify_cmd(cmd));
        CHECK(cmd.flags == (kPro7FlagMultiSlot | kPro7FlagHasSkvRes |
                            (bytes < 8192 ? kPro7FlagCoherentAppend : 0u)));
    }
    CHECK(append_host_offset(63, cmd.payload_offset, true) + 8192 == kSmallAppendBytes);
    CHECK(append_host_offset(64, cmd.payload_offset, true) == 0);
    CHECK(append_host_offset(64, cmd.payload_offset, false) == cmd.payload_offset);

    ipc::Pro7RttCounters counters;
    ipc::Pro7Stats s{};
    counters.record(ipc::RttBucket::Append, 7000);
    counters.snapshot(s);
    CHECK(s.append_calls == 1 && s.append_rtt_us == 7 && s.avg_rtt_us == 7);
    CHECK(s.decode_calls == 0 && s.rolm_rtt_us == 0);
    counters.record(ipc::RttBucket::Control, 999000);
    counters.record(ipc::RttBucket::Query, 100000);
    counters.record(ipc::RttBucket::Decode, 20000);
    counters.record(ipc::RttBucket::Rolm, 1000);
    counters.record(ipc::RttBucket::Rolm, 3000);
    counters.snapshot(s);
    CHECK(s.query_calls == 4 && s.avg_rtt_us == 31 && s.avg_query_rtt_us == 31);
    CHECK(s.decode_calls == 1 && s.decode_rtt_us == 20);
    CHECK(s.rolm_calls == 2 && s.rolm_rtt_us == 2);
    CHECK(s.append_calls == 1 && s.avg_append_rtt_us == 7);

    CHECK(!ipc::reuse_v4_topk(false, false, false, true, 42));
    CHECK(!ipc::reuse_v4_topk(true, false, true, false, 42));
    CHECK(!ipc::reuse_v4_topk(true, false, true, true, 0));
    CHECK(ipc::reuse_v4_topk(true, false, true, true, 42));
    CHECK(ipc::reuse_v4_topk(true, true, false, false, 42));
    cmd = {};
    cmd.seq = 1;
    cmd.opcode = static_cast<uint16_t>(Pro7Opcode::DsaDecodeRolmR2);
    cmd.n_tokens = 4;
    cmd.topk = 1024;
    cmd.aux = 42;
    cmd.payload_bytes = decode_q_attn_bytes(4);
    sign_cmd(cmd);
    CHECK(validate_cmd(cmd, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 114326));
    cmd.payload_bytes--;
    sign_cmd(cmd);
    CHECK(!validate_cmd(cmd, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes, 114326));
}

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

    // Wave-109-F (F4): 3-pass 11+11+10 high-radix selection (2048 + 2048 + 1024 bins)
    CHECK(kPro7RadixMaxBins == 2048u);
    uint32_t prefix = 0, mask = 0, rank = k;
    constexpr struct { int shift; uint32_t bins; uint32_t bmask; } kPasses[3] = {
        {21, 2048u, 2047u}, {10, 2048u, 2047u}, {0, 1024u, 1023u}
    };
    for (int p = 0; p < 3; ++p) {
        const int shift = kPasses[p].shift;
        const uint32_t bins = kPasses[p].bins;
        const uint32_t bmask = kPasses[p].bmask;
        std::vector<uint32_t> hist(bins, 0u);
        for (auto& stripe : stripes) {
            std::vector<uint32_t> compact;
            for (auto id : stripe) {
                const uint32_t key = pro7_score_key(scores[id]);
                if (p == 1 && key >= prefix) compact.push_back(id);
                if ((key & mask) == prefix) ++hist[(key >> shift) & bmask];
            }
            if (p == 1 && compact.size() <= 1024) stripe.swap(compact);
        }
        for (int bin = static_cast<int>(bins) - 1; bin >= 0; --bin) {
            if (rank <= hist[static_cast<size_t>(bin)]) {
                prefix |= static_cast<uint32_t>(bin) << shift;
                break;
            }
            rank -= hist[static_cast<size_t>(bin)];
        }
        mask |= bmask << shift;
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
    CHECK(pro7_visible(past, past + 2u, 0u, true) == 0u);
    CHECK(pro7_visible(past, past + 2u, 2u, true) == 1u);
    for (uint32_t i = 0; i < scores.size(); ++i) scores[i] = i < hot ? 1e6f : float(i);
    for (uint32_t m = 0; m < 4; ++m) {
        const uint32_t n = pro7_visible(past, hot, m, true);
        CHECK(hot + n == past + m + 1);
        CHECK(pro7_visible(past, hot, m, false) == past - hot);
        check_selection(scores, hot, n, 2048, m, 4);
        check_selection(scores, past, pro7_visible(past, past, m, true), 2048, m, 4);
    }
}

void test_w109_f_f16c_and_lloyd2() {
    namespace ipc = hf::nemochonk::pro7_ipc;
    // 1. Exhaustive 65,536-pattern parity for fp16_to_f32_bulk_checked & f32_to_fp16_bulk
    std::vector<uint16_t> finite_h;
    finite_h.reserve(65536);
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        if ((h & 0x7C00u) != 0x7C00u) finite_h.push_back(static_cast<uint16_t>(h));
    }
    std::vector<float> f_bulk(finite_h.size(), 0.0f);
    CHECK(ipc::fp16_to_f32_bulk_checked(
        f_bulk.data(), reinterpret_cast<const uint8_t*>(finite_h.data()), finite_h.size()));
    for (size_t i = 0; i < finite_h.size(); ++i) {
        const float ref = pro7_fp16_to_f32(finite_h[i]);
        uint32_t ub = 0, ur = 0;
        std::memcpy(&ub, &f_bulk[i], 4);
        std::memcpy(&ur, &ref, 4);
        CHECK(ub == ur);
    }
    std::vector<uint16_t> h_rt(finite_h.size(), 0u);
    ipc::f32_to_fp16_bulk(reinterpret_cast<uint8_t*>(h_rt.data()), f_bulk.data(), f_bulk.size());
    for (size_t i = 0; i < finite_h.size(); ++i) {
        CHECK(h_rt[i] == finite_h[i]);
    }
    // Unaligned lengths 1..23 & non-finite rejection at every lane 0..15
    for (size_t n = 1; n <= 23; ++n) {
        std::vector<float> src(n);
        std::vector<uint16_t> dst_h(n);
        std::vector<float> dst_f(n);
        for (size_t i = 0; i < n; ++i) src[i] = static_cast<float>(i) * 0.375f - 3.25f;
        ipc::f32_to_fp16_bulk(reinterpret_cast<uint8_t*>(dst_h.data()), src.data(), n);
        for (size_t i = 0; i < n; ++i) CHECK(dst_h[i] == pro7_f32_to_fp16(src[i]));
        CHECK(ipc::fp16_to_f32_bulk_checked(
            dst_f.data(), reinterpret_cast<const uint8_t*>(dst_h.data()), n));
        for (size_t i = 0; i < n; ++i) CHECK(dst_f[i] == pro7_fp16_to_f32(dst_h[i]));
    }
    const uint16_t bad_vals[4] = {0x7C00u, 0xFC00u, 0x7E00u, 0x7C01u};
    for (uint16_t bad : bad_vals) {
        for (size_t lane = 0; lane < 17; ++lane) {
            std::vector<uint16_t> h(19, 0x3C00u);
            std::vector<float> f(19, 0.0f);
            h[lane] = bad;
            CHECK(!ipc::fp16_to_f32_bulk_checked(
                f.data(), reinterpret_cast<const uint8_t*>(h.data()), h.size()));
        }
    }
    // 2. Branchless Lloyd-Max 2-bit exact parity (mirrors pro7_lloyd2_fast in pro7_dsa_kernels_gfx906.cu)
    auto lloyd2_fast = [](uint32_t c) noexcept -> float {
        const float mag = (((c ^ (c >> 1)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
        return (c & 2u) ? mag : -mag;
    };
    for (uint32_t c = 0; c < 4; ++c) {
        CHECK(lloyd2_fast(c) == pro7_lloyd2(c));
    }
}

// ============================================================================
// Wave-109 Track C: Pro7Opcode 12..18 Verification Suite (0% GPU)
// ============================================================================

void test_w109c_op12_18_validation() {
    // 1. Unified contiguous opcode table 0..18 (0 collisions with Wave-108A 0..11)
    CHECK(static_cast<uint16_t>(Pro7Opcode::Noop) == 0u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::DsaDecodeRolmR2) == 9u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::DsaDecodeBatchSlots) == 10u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::ConfigureSlots) == 11u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::ShadowHeadSparse512) == 12u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::ShadowHeadAsyncAlarm) == 13u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::Ttt20GroundedStep) == 14u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::MultimodalDispatch) == 15u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::FouB4BranchScoreAndDecide) == 16u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::LiveMemKeyScan) == 17u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::LiveMemSidebandLse) == 18u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::DsaDecodeSlotwise) == 19u);
    CHECK(static_cast<uint16_t>(Pro7Opcode::DiffCacheKvRefresh) == 20u);
    CHECK(kPro7MaxOpcode == 20u);
    CHECK(kShmAbiVer == 2u);

    constexpr uint64_t qsb = Pro7ShmLayout::kQoSlabBytes;
    constexpr uint64_t asb = Pro7ShmLayout::kAppendSlabBytes;
    constexpr uint64_t max_tok = 6201031ull;

    // 2. Op 12/13 ShadowHead: fail-closed when capability bit is OFF (default!)
    {
        Pro7CmdDesc cmd{};
        cmd.seq = 100u;
        cmd.payload_offset = 0ull;
        cmd.payload_bytes = static_cast<uint32_t>(shadowhead_req_bytes(1u, 3072u, 512u, kShFlagReturnLogits));
        cmd.layer = kLayerAll;
        cmd.n_tokens = 1u;
        cmd.topk = 512u;
        cmd.opcode = static_cast<uint16_t>(Pro7Opcode::ShadowHeadSparse512);
        cmd.aux = kShFlagReturnLogits;
        sign_cmd(cmd);
        CHECK(!validate_cmd(cmd, qsb, asb, max_tok, 1u, max_tok, 0u)); // disabled -> fail closed!
        CHECK(validate_cmd(cmd, qsb, asb, max_tok, 1u, max_tok, kPro7CapShadowHead));

        // Bad topk (513) rejected
        cmd.topk = 513u; sign_cmd(cmd);
        CHECK(!validate_cmd(cmd, qsb, asb, max_tok, 1u, max_tok, kPro7CapShadowHead));

        // ShadowHead header validation (supports d=3072 and d=4096)
        Pro7ShadowHeadReqHdr sh{};
        sh.n_rows = 1u; sh.candidate_k = 512u; sh.hidden_dim = 4096u;
        sh.vocab_size = kShadowHeadVocabSize; sh.flags = kShFlagReturnLogits;
        sh.kl_weight = 8.0f; sh.margin_threshold = 1.25f;
        sh.entropy_threshold = 2.0f; sh.kl_threshold = 0.05f;
        sh.combined_threshold = 2.4f; sh.min_entropy_loop = 0.08f;
        sh.checksum = splitmix64_hash_56b(&sh);
        CHECK(validate_shadowhead_req_hdr(sh));
        sh.hidden_dim = 3072u; sh.checksum = splitmix64_hash_56b(&sh);
        CHECK(validate_shadowhead_req_hdr(sh));
        sh.hidden_dim = 3073u; sh.checksum = splitmix64_hash_56b(&sh);
        CHECK(!validate_shadowhead_req_hdr(sh));
        sh.hidden_dim = 3072u; sh.candidate_k = 513u; sh.checksum = splitmix64_hash_56b(&sh);
        CHECK(!validate_shadowhead_req_hdr(sh));
    }

    // 3. Op 14 TTT-20 & Op 15 Multimodal: fail-closed grounded-only & bounds validation
    {
        Pro7Ttt20StepReq t{};
        t.source_class = static_cast<uint32_t>(Pro7Ttt20SourceClass::UnitTestPass);
        t.module_mask = kTtt20AllModulesMask;
        t.rank = kTtt20Rank;
        t.ring_slot = 0u;
        t.rho_step = 0.08f;
        t.cma32_eps_used = 0.10f;
        t.checksum = splitmix64_hash_56b(&t);
        CHECK(validate_ttt20_req(t));
        // Reject ungrounded sources
        for (auto bad_src : {Pro7Ttt20SourceClass::Unknown, Pro7Ttt20SourceClass::SelfGenerated,
                             Pro7Ttt20SourceClass::UnverifiedDraft, Pro7Ttt20SourceClass::UnverifiedThink}) {
            t.source_class = static_cast<uint32_t>(bad_src);
            t.checksum = splitmix64_hash_56b(&t);
            CHECK(!validate_ttt20_req(t));
        }
        t.source_class = static_cast<uint32_t>(Pro7Ttt20SourceClass::CompilerPass);
        t.rho_step = 0.081f; t.checksum = splitmix64_hash_56b(&t);
        CHECK(!validate_ttt20_req(t));
        t.rho_step = 0.08f; t.cma32_eps_used = 0.101f; t.checksum = splitmix64_hash_56b(&t);
        CHECK(!validate_ttt20_req(t));

        Pro7CmdDesc c14{};
        c14.seq = 101u; c14.layer = kLayerAll; c14.payload_bytes = sizeof(Pro7Ttt20StepReq);
        c14.opcode = static_cast<uint16_t>(Pro7Opcode::Ttt20GroundedStep);
        sign_cmd(c14);
        CHECK(!validate_cmd(c14, qsb, asb, max_tok, 1u, max_tok, 0u));
        CHECK(validate_cmd(c14, qsb, asb, max_tok, 1u, max_tok, kPro7CapTtt20));

        Pro7MultimodalReq mm{};
        mm.input_bytes = 2048u; mm.modality = 0u; mm.precision = 0u;
        mm.checksum = splitmix64_hash_56b(&mm);
        CHECK(validate_multimodal_req(mm));
        mm.modality = 4u; mm.checksum = splitmix64_hash_56b(&mm);
        CHECK(!validate_multimodal_req(mm));
        mm.modality = 1u; mm.input_bytes = 0u; mm.checksum = splitmix64_hash_56b(&mm);
        CHECK(!validate_multimodal_req(mm));

        Pro7CmdDesc c15{};
        c15.seq = 102u; c15.layer = kLayerAll; c15.payload_bytes = sizeof(Pro7MultimodalReq);
        c15.opcode = static_cast<uint16_t>(Pro7Opcode::MultimodalDispatch);
        sign_cmd(c15);
        CHECK(!validate_cmd(c15, qsb, asb, max_tok, 1u, max_tok, 0u));
        CHECK(validate_cmd(c15, qsb, asb, max_tok, 1u, max_tok, kPro7CapMultimodal));
    }

    // 4. Op 16 FoU-B4: exact 74,048 B / 256 B ABI + KILL #7 CowLatentMerge rejection
    {
        CHECK(sizeof(Pro7FouB4Req) == 74048u);
        CHECK(sizeof(Pro7FouB4Rsp) == 256u);
        CHECK(kFouB4ReqBytes <= Pro7ShmLayout::kQoSlotBytes);
        CHECK(kFouB4ExtraHbm2Bytes == 0ull);

        Pro7CmdDesc c16{};
        c16.seq = 103u; c16.layer = kLayerAll; c16.n_tokens = 4u;
        c16.payload_bytes = static_cast<uint32_t>(kFouB4ReqBytes);
        c16.opcode = static_cast<uint16_t>(Pro7Opcode::FouB4BranchScoreAndDecide);
        sign_cmd(c16);
        CHECK(!validate_cmd(c16, qsb, asb, max_tok, 1u, max_tok, 0u));
        CHECK(validate_cmd(c16, qsb, asb, max_tok, 1u, max_tok, kPro7CapFouB4));
        // Wrong payload size rejected fail-closed
        c16.payload_bytes = static_cast<uint32_t>(kFouB4ReqBytes - 64u); sign_cmd(c16);
        CHECK(!validate_cmd(c16, qsb, asb, max_tok, 1u, max_tok, kPro7CapFouB4));

        auto req = std::make_unique<Pro7FouB4Req>();
        std::memset(req.get(), 0, sizeof(*req));
        req->hdr.seq = 7u;
        req->hdr.pos = 128u;
        req->hdr.l_fork = 32u;
        req->hdr.alive_mask = 0xFu;
        req->hdr.collapse_mode = static_cast<uint16_t>(Pro7FouCollapseMode::HardSelect);
        sign_fou_b4_req(*req);
        CHECK(validate_fou_b4_req(*req));

        // KILL #7: CowLatentMerge MUST be rejected fail-closed!
        req->hdr.collapse_mode = static_cast<uint16_t>(Pro7FouCollapseMode::CowLatentMerge);
        sign_fou_b4_req(*req);
        CHECK(!validate_fou_b4_req_hdr(req->hdr));
        CHECK(!validate_fou_b4_req(*req));
        Pro7FouB4Rsp bad_rsp{};
        CHECK(!fou_b4_decide_cpu(*req, bad_rsp));
        CHECK(bad_rsp.status == static_cast<uint32_t>(Pro7Status::BadDesc));
        CHECK(bad_rsp.collapse_mode == static_cast<uint32_t>(Pro7FouCollapseMode::HardSelect));

        // Corrupt 1 payload byte -> payload SplitMix64 mismatch rejected
        req->hdr.collapse_mode = static_cast<uint16_t>(Pro7FouCollapseMode::HardSelect);
        sign_fou_b4_req(*req);
        req->branches[2].wideres_fp16[17] ^= 0x0001u;
        CHECK(!validate_fou_b4_req(*req));
    }

    // 5. Op 17/18 LiveMem + 5L Repo-KV Slab + BC/BD Age-0 Tombstone validation
    {
        Pro7LiveMemProbeReqHdr pr{};
        pr.n_cards = kLiveMemMcard3Count;
        pr.d_key = kLiveMemDKey256;
        pr.layer_mask = kLiveMemActiveLayerMask;
        pr.topk_cards = 8u;
        pr.flags = kLiveMemFlagBosStripped | kLiveMemFlagCosine;
        pr.checksum = splitmix64_hash_56b(&pr);
        CHECK(validate_livemem_probe_req_hdr(pr));
        // d_key = 128 allowed; naive d_key = 3072 rejected!
        pr.d_key = kLiveMemDKey128; pr.checksum = splitmix64_hash_56b(&pr);
        CHECK(validate_livemem_probe_req_hdr(pr));
        pr.d_key = kLiveMemRejectedNaiveDKey; pr.checksum = splitmix64_hash_56b(&pr);
        CHECK(!validate_livemem_probe_req_hdr(pr));
        // Missing BOS-strip flag rejected (KILL-1)
        pr.d_key = kLiveMemDKey256; pr.flags = kLiveMemFlagCosine; pr.checksum = splitmix64_hash_56b(&pr);
        CHECK(!validate_livemem_probe_req_hdr(pr));

        Pro7CmdDesc c17{};
        c17.seq = 104u; c17.layer = kLayerAll; c17.n_tokens = 1u; c17.topk = 8u;
        c17.aux = kLiveMemDKey256; c17.flags = kLiveMemFlagBosStripped;
        c17.payload_bytes = static_cast<uint32_t>(livemem_probe_req_bytes(kLiveMemDKey256));
        c17.opcode = static_cast<uint16_t>(Pro7Opcode::LiveMemKeyScan);
        sign_cmd(c17);
        CHECK(!validate_cmd(c17, qsb, asb, max_tok, 1u, max_tok, 0u));
        CHECK(validate_cmd(c17, qsb, asb, max_tok, 1u, max_tok, kPro7CapLiveMem));
        c17.aux = 3072u; sign_cmd(c17);
        CHECK(!validate_cmd(c17, qsb, asb, max_tok, 1u, max_tok, kPro7CapLiveMem));

        Pro7LiveMemAttnReqHdr ar{};
        ar.n_tokens = 1u; ar.n_cards = 3u; ar.total_card_tokens = 390u;
        ar.layer_qo = 7u; ar.flags = kLiveMemFlagBosStripped;
        ar.eta = 1.0f; ar.beta_bias = -1.2f; ar.kv_flags = kPro7FlagEden;
        ar.checksum = splitmix64_hash_56b(&ar);
        CHECK(validate_livemem_attn_req_hdr(ar));
        // Early layer qo=0 (Megatron L5) rejected in 5L zeroshot/Repo-KV mode
        ar.layer_qo = 0u; ar.checksum = splitmix64_hash_56b(&ar);
        CHECK(!validate_livemem_attn_req_hdr(ar));
        // D6 bounds: n_cards=4 rejected in MemCards mode, allowed in 5L Repo-KV Slab mode
        ar.layer_qo = 5u; ar.n_cards = 4u; ar.checksum = splitmix64_hash_56b(&ar);
        CHECK(!validate_livemem_attn_req_hdr(ar));
        ar.flags = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagBcbdTombstone;
        ar.n_tombstone_spans = 4u; ar.checksum = splitmix64_hash_56b(&ar);
        CHECK(validate_livemem_attn_req_hdr(ar));
        // Over 64 tombstone spans rejected
        ar.n_tombstone_spans = 65u; ar.checksum = splitmix64_hash_56b(&ar);
        CHECK(!validate_livemem_attn_req_hdr(ar));
        // eta > 2.0 rejected
        ar.n_tombstone_spans = 4u; ar.eta = 2.05f; ar.checksum = splitmix64_hash_56b(&ar);
        CHECK(!validate_livemem_attn_req_hdr(ar));

        Pro7CmdDesc c18{};
        c18.seq = 105u; c18.layer = 7u; c18.n_tokens = 1u;
        c18.flags = kLiveMemFlagBosStripped | kLiveMemFlagBcbdTombstone;
        c18.payload_bytes = static_cast<uint32_t>(livemem_attn_req_bytes(1u, true));
        c18.opcode = static_cast<uint16_t>(Pro7Opcode::LiveMemSidebandLse);
        sign_cmd(c18);
        CHECK(!validate_cmd(c18, qsb, asb, max_tok, 1u, max_tok, 0u));
        CHECK(validate_cmd(c18, qsb, asb, max_tok, 1u, max_tok, kPro7CapLiveMem));
        c18.layer = 1u; sign_cmd(c18); // qo=1 (L12) rejected without ST15 flag
        CHECK(!validate_cmd(c18, qsb, asb, max_tok, 1u, max_tok, kPro7CapLiveMem));
    }
}

void test_w109c_shadowhead_parity() {
    std::mt19937 rng(10901);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    for (uint32_t D : {3072u, 4096u}) {
        constexpr uint32_t K = 64u;
        std::vector<uint16_t> h_fp16(D);
        std::vector<uint16_t> w_cand_fp16(K * D);
        std::vector<uint32_t> cand_ids(K);
        for (uint32_t d = 0u; d < D; ++d) h_fp16[d] = pro7_f32_to_fp16(dist(rng));
        for (uint32_t k = 0u; k < K; ++k) {
            cand_ids[k] = (k == 7u) ? (kShadowHeadTail4bStart + 42u) : (100u + k * 13u);
            for (uint32_t d = 0u; d < D; ++d) {
                w_cand_fp16[k * D + d] = pro7_f32_to_fp16(dist(rng));
            }
        }
        // Bias tail-4b candidate k=7 strongly so FP16 ShadowHead rescues it over EXL3 top-1 (k=0)
        for (uint32_t d = 0u; d < D; ++d) {
            w_cand_fp16[7u * D + d] = h_fp16[d];
        }

        // Wave64 mirror (64-lane interleaved accumulation + butterfly reduction) vs FP64 reference
        std::vector<float> logits_wave64(K, 0.0f);
        std::vector<double> logits_fp64(K, 0.0);
        double max_abs_err = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            std::array<float, 64> lanes{};
            double ref = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                const float hv = pro7_fp16_to_f32(h_fp16[d]);
                const float wv = pro7_fp16_to_f32(w_cand_fp16[k * D + d]);
                lanes[d & 63u] = std::fma(hv, wv, lanes[d & 63u]);
                ref += static_cast<double>(hv) * static_cast<double>(wv);
            }
            // Butterfly sum
            for (int off = 32; off >= 1; off >>= 1) {
                for (int l = 0; l < off; ++l) lanes[l] += lanes[l + off];
            }
            logits_wave64[k] = lanes[0];
            logits_fp64[k] = ref;
            max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(lanes[0]) - ref));
        }
        CHECK(max_abs_err < 1.0e-4);

        // Argmax flips from EXL3 candidate 0 to tail-4b candidate 7 (token 49194 >= 49152)
        const uint32_t best_k = static_cast<uint32_t>(
            std::max_element(logits_wave64.begin(), logits_wave64.end()) - logits_wave64.begin());
        CHECK(best_k == 7u);
        CHECK(cand_ids[best_k] == kShadowHeadTail4bStart + 42u);

        // Verify TVD vs FP64 softmax is ~0.0 (< 1e-6)
        double m64 = *std::max_element(logits_fp64.begin(), logits_fp64.end());
        float m32 = *std::max_element(logits_wave64.begin(), logits_wave64.end());
        double s64 = 0.0, s32 = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            s64 += std::exp(logits_fp64[k] - m64);
            s32 += std::exp(static_cast<double>(logits_wave64[k] - m32));
        }
        double tvd = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const double p64 = std::exp(logits_fp64[k] - m64) / s64;
            const double p32 = std::exp(static_cast<double>(logits_wave64[k] - m32)) / s32;
            tvd += 0.5 * std::fabs(p64 - p32);
        }
        CHECK(tvd < 1.0e-6);
    }
}

void test_w109c_fou_b4_determinism() {
    auto req = std::make_unique<Pro7FouB4Req>();
    std::memset(req.get(), 0, sizeof(*req));
    req->hdr.seq = 42u;
    req->hdr.pos = 512u;
    req->hdr.l_fork = 64u;
    req->hdr.step_in_fork = 64u;
    req->hdr.alive_mask = 0xFu;
    req->hdr.rewinds_used = 0u;
    req->hdr.tokens_since_rewind = 32u;
    req->hdr.flags = kFouFlagVerbalTransfer;
    req->hdr.collapse_mode = static_cast<uint16_t>(Pro7FouCollapseMode::HardSelect);
    req->hdr.anchor_pos = 480u;

    // Construct controlled WideRes vectors:
    //   branch 0: +1 on [0..4607], 0 on [4608..9215]
    //   branch 1: +1 on [0..4607], 0 on [4608..9215] (cosine == +1.0 vs branch 0)
    //   branch 2: 0 on [0..4607], +1 on [4608..9215] (cosine ==  0.0 vs branch 0 -> diverse!)
    //   branch 3: -1 on [0..4607], 0 on [4608..9215] (cosine == -1.0 vs branch 0)
    const uint16_t h_pos1 = pro7_f32_to_fp16(1.0f);
    const uint16_t h_neg1 = pro7_f32_to_fp16(-1.0f);
    for (uint32_t k = 0u; k < kFouB4WideResElems / 2u; ++k) {
        req->branches[0].wideres_fp16[k] = h_pos1;
        req->branches[1].wideres_fp16[k] = h_pos1;
        req->branches[3].wideres_fp16[k] = h_neg1;
    }
    for (uint32_t k = kFouB4WideResElems / 2u; k < kFouB4WideResElems; ++k) {
        req->branches[2].wideres_fp16[k] = h_pos1;
    }

    // Branch 0 best (score 1.2), Branch 2 diverse runner-up (score 0.85, dup=0.0 < 0.70)
    req->branches[0].telemetry_f32[0] = 1.20f; req->branches[0].telemetry_f32[1] = 0.05f;
    req->branches[1].telemetry_f32[0] = 0.40f; req->branches[1].telemetry_f32[1] = 0.10f;
    req->branches[2].telemetry_f32[0] = 0.85f; req->branches[2].telemetry_f32[1] = 0.05f;
    req->branches[3].telemetry_f32[0] = 0.30f; req->branches[3].telemetry_f32[1] = 0.20f;
    sign_fou_b4_req(*req);

    Pro7FouB4Rsp rsp{};
    CHECK(fou_b4_decide_cpu(*req, rsp));
    CHECK(validate_fou_b4_rsp(rsp));
    CHECK(rsp.action == static_cast<uint32_t>(Pro7FouAction::CollapseHardSelect));
    CHECK(rsp.collapse_mode == static_cast<uint32_t>(Pro7FouCollapseMode::HardSelect));
    CHECK(rsp.winner_branch == 0u);
    CHECK(rsp.alive_mask == 0x1u);
    CHECK(rsp.verbal_transfer_branch == 2); // L_fork=64 >= 48 && dup=0.0 < 0.70 && score >= 0.50!
    CHECK(std::fabs(rsp.dup[0][1] - 1.0f) < 1.0e-5f);
    CHECK(std::fabs(rsp.dup[0][2] - 0.0f) < 1.0e-5f);
    CHECK(std::fabs(rsp.dup[0][3] + 1.0f) < 1.0e-5f);

    // SplitMix64 deterministic tie-break: 4 identical-score branches across 64 (seq, pos) pairs
    for (uint32_t b = 0u; b < 4u; ++b) {
        req->branches[b].telemetry_f32[0] = 1.0f;
        req->branches[b].telemetry_f32[1] = 0.1f;
        req->branches[b].telemetry_f32[2] = 0.0f;
    }
    std::array<uint32_t, 4> wins{};
    for (uint32_t trial = 0u; trial < 64u; ++trial) {
        req->hdr.seq = 1000u + trial;
        req->hdr.pos = 200u + trial * 3u;
        req->hdr.anchor_pos = 100u;
        sign_fou_b4_req(*req);
        Pro7FouB4Rsp r1{}, r2{};
        CHECK(fou_b4_decide_cpu(*req, r1));
        CHECK(fou_b4_decide_cpu(*req, r2));
        CHECK(std::memcmp(&r1, &r2, sizeof(r1)) == 0); // Bit-exact determinism!
        // Winner must match highest fou_b4_tiebreak_key
        uint32_t exp_w = 0u;
        for (uint32_t b = 1u; b < 4u; ++b) {
            if (fou_b4_tiebreak_key(req->hdr.seq, req->hdr.pos, b) >
                fou_b4_tiebreak_key(req->hdr.seq, req->hdr.pos, exp_w)) {
                exp_w = b;
            }
        }
        CHECK(r1.winner_branch == exp_w);
        ++wins[r1.winner_branch];
    }
    // Tie-break distributes across all 4 branches (not stuck on branch 0)
    CHECK(wins[0] > 0u && wins[1] > 0u && wins[2] > 0u && wins[3] > 0u);

    // Anti-Livelock Hysteresis: all doomed -> TriggerRewindAk5 (span clamped <= 64)
    for (uint32_t b = 0u; b < 4u; ++b) {
        req->branches[b].telemetry_f32[1] = 0.95f;
        req->branches[b].telemetry_f32[6] = 12345.0f;
    }
    req->hdr.pos = 500u;
    req->hdr.anchor_pos = 300u; // raw span 200 -> clamped to 64 -> target 436
    req->hdr.rewinds_used = 2u;
    req->hdr.tokens_since_rewind = 16u;
    sign_fou_b4_req(*req);
    Pro7FouB4Rsp rew{};
    CHECK(fou_b4_decide_cpu(*req, rew));
    CHECK(rew.action == static_cast<uint32_t>(Pro7FouAction::TriggerRewindAk5));
    CHECK(rew.rewind_target_pos == 436);
    CHECK(rew.ban_token_id == 12345);

    // Exhausted rewind budget (rewinds_used == 3) blocks TriggerRewindAk5 fail-closed!
    req->hdr.rewinds_used = 3u;
    sign_fou_b4_req(*req);
    Pro7FouB4Rsp norew{};
    CHECK(fou_b4_decide_cpu(*req, norew));
    CHECK(norew.action != static_cast<uint32_t>(Pro7FouAction::TriggerRewindAk5));
}

void test_w109c_livemem_and_repo_slab() {
    // 1. MemCards 3.0 exact 82.9512 MiB footprint (0.54% of 15 GiB Pro VII HBM2)
    CHECK(kLiveMemMcard3Count == 450u);
    CHECK(kLiveMemMcard3TokensBosStripped == 34848u);
    CHECK(kLiveMemMcard3Bytes8L == 86980608ull);
    const double mib = static_cast<double>(kLiveMemMcard3Bytes8L) / static_cast<double>(kMiB);
    CHECK(std::fabs(mib - 82.951171875) < 1.0e-9);
    const double pct_15g = 100.0 * static_cast<double>(kLiveMemMcard3Bytes8L) / (15.0 * static_cast<double>(kGiB));
    CHECK(pct_15g > 0.53 && pct_15g < 0.55);

    // 2. BC/BD Age-0 Tombstone 512 B POD filtering
    Pro7BcbdTombstoneOverlay tomb{};
    std::memset(&tomb, 0, sizeof(tomb));
    tomb.spans[0] = {100u, 140u};
    tomb.spans[1] = {300u, 320u};
    CHECK(!bcbd_is_tombstoned(tomb, 2u, 99u));
    CHECK(bcbd_is_tombstoned(tomb, 2u, 100u));
    CHECK(bcbd_is_tombstoned(tomb, 2u, 139u));
    CHECK(!bcbd_is_tombstoned(tomb, 2u, 140u));
    CHECK(bcbd_is_tombstoned(tomb, 2u, 310u));

    // 3. Online-LSE side-band merge parity (< 1e-5 vs monolithic FP64 concat) + 0 B CoW prefix mutation!
    std::mt19937 rng(10918);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    constexpr size_t L_cow = 64u, L_card = 48u, D = kHeadDim;
    std::vector<float> q(kQHeads * D), k_cow(L_cow * D), v_cow(L_cow * D);
    std::vector<float> k_card(L_card * D), v_card(L_card * D);
    for (float& x : q) x = nd(rng);
    for (float& x : k_cow) x = nd(rng);
    for (float& x : v_cow) x = nd(rng);
    for (float& x : k_card) x = nd(rng);
    for (float& x : v_card) x = nd(rng);

    const uint64_t cow_k_hash_before = splitmix64_hash_bytes(k_cow.data(), k_cow.size() * sizeof(float));
    const uint64_t cow_v_hash_before = splitmix64_hash_bytes(v_cow.data(), v_cow.size() * sizeof(float));

    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const double eta_bias = -1.2; // beta_bias - eta
    auto run_part = [&](const std::vector<float>& K, const std::vector<float>& V, size_t L,
                        std::vector<float>& O_out, std::vector<float>& lse_out, double bias) {
        O_out.assign(kQHeads * D, 0.0f);
        lse_out.assign(kQHeads, 0.0f);
        for (size_t h = 0; h < kQHeads; ++h) {
            std::vector<double> logits(L);
            double mx = -1e300;
            for (size_t t = 0; t < L; ++t) {
                double s = 0.0;
                for (size_t d = 0; d < D; ++d) s += double(q[h * D + d]) * double(K[t * D + d]);
                logits[t] = s * scale + bias;
                mx = std::max(mx, logits[t]);
            }
            double sum = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t t = 0; t < L; ++t) {
                const double w = std::exp(logits[t] - mx);
                sum += w;
                for (size_t d = 0; d < D; ++d) acc[d] += w * double(V[t * D + d]);
            }
            lse_out[h] = static_cast<float>(mx + std::log(sum));
            for (size_t d = 0; d < D; ++d) O_out[h * D + d] = static_cast<float>(acc[d] / sum);
        }
    };

    std::vector<float> o_cow, lse_cow, o_card, lse_card;
    run_part(k_cow, v_cow, L_cow, o_cow, lse_cow, 0.0);
    run_part(k_card, v_card, L_card, o_card, lse_card, eta_bias);

    std::vector<float> o_merged(kQHeads * D), lse_merged(kQHeads);
    hf::nemochonk::pro7_ipc::merge_local_remote_lse_f32(
        o_cow.data(), lse_cow.data(), o_card.data(), lse_card.data(),
        o_merged.data(), lse_merged.data(), kQHeads, D);

    // Monolithic FP64 reference over [k_cow || k_card] with eta_bias on card slice
    double max_o_err = 0.0, max_lse_err = 0.0;
    for (size_t h = 0; h < kQHeads; ++h) {
        std::vector<double> logits(L_cow + L_card);
        double mx = -1e300;
        for (size_t t = 0; t < L_cow; ++t) {
            double s = 0.0;
            for (size_t d = 0; d < D; ++d) s += double(q[h * D + d]) * double(k_cow[t * D + d]);
            logits[t] = s * scale;
            mx = std::max(mx, logits[t]);
        }
        for (size_t t = 0; t < L_card; ++t) {
            double s = 0.0;
            for (size_t d = 0; d < D; ++d) s += double(q[h * D + d]) * double(k_card[t * D + d]);
            logits[L_cow + t] = s * scale + eta_bias;
            mx = std::max(mx, logits[L_cow + t]);
        }
        double sum = 0.0;
        std::vector<double> acc(D, 0.0);
        for (size_t t = 0; t < L_cow + L_card; ++t) {
            const double w = std::exp(logits[t] - mx);
            sum += w;
            const float* vp = (t < L_cow) ? &v_cow[t * D] : &v_card[(t - L_cow) * D];
            for (size_t d = 0; d < D; ++d) acc[d] += w * double(vp[d]);
        }
        const double ref_lse = mx + std::log(sum);
        max_lse_err = std::max(max_lse_err, std::fabs(double(lse_merged[h]) - ref_lse));
        for (size_t d = 0; d < D; ++d) {
            max_o_err = std::max(max_o_err, std::fabs(double(o_merged[h * D + d]) - acc[d] / sum));
        }
    }
    CHECK(max_o_err < 1.0e-5);
    CHECK(max_lse_err < 1.0e-5);
    // 0 B CoW prefix-KV mutation guaranteed!
    CHECK(splitmix64_hash_bytes(k_cow.data(), k_cow.size() * sizeof(float)) == cow_k_hash_before);
    CHECK(splitmix64_hash_bytes(v_cow.data(), v_cow.size() * sizeof(float)) == cow_v_hash_before);
}

void test_w109c_client_ipc_roundtrip() {
    // Pure-CPU mock sidecar over POSIX /dev/shm validating Pro7IpcClient Op 12..18 RPCs & cap gating!
    const std::string shm_path = "/dev/shm/megaslot_w109c_cpu_" + std::to_string(::getpid()) + ".shm";
    const int fd = ::open(shm_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    CHECK(fd >= 0);
    if (fd < 0) return;
    CHECK(::ftruncate(fd, static_cast<off_t>(Pro7ShmLayout::kTotalBytes)) == 0);
    void* map_p = ::mmap(nullptr, Pro7ShmLayout::kTotalBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(map_p != MAP_FAILED);
    if (map_p == MAP_FAILED) { ::close(fd); ::unlink(shm_path.c_str()); return; }

    auto* base = static_cast<uint8_t*>(map_p);
    std::memset(base + Pro7ShmLayout::kHeaderOffset, 0, sizeof(Pro7ShmHeader));
    auto* hdr = new (base + Pro7ShmLayout::kHeaderOffset) Pro7ShmHeader{};
    auto* cmd_ring = Pro7CmdRing::init_in_place(base + Pro7ShmLayout::kCmdRingOffset, Pro7ShmLayout::kCmdRingRegion);
    auto* rsp_ring = Pro7RspRing::init_in_place(base + Pro7ShmLayout::kRspRingOffset, Pro7ShmLayout::kRspRingRegion);
    uint8_t* qo_slab = base + Pro7ShmLayout::kQoSlabOffset;

    const uint32_t test_caps = kPro7CapMultiSlot | kPro7CapRolmR2 | kPro7CapPrefillOffload |
                               kPro7CapShadowHead | kPro7CapFouB4 | kPro7CapLiveMem;
    hdr->magic0 = kShmMagic0;
    hdr->magic1 = kShmMagic1;
    hdr->abi_ver = kShmAbiVer;
    hdr->flags = test_caps;
    hdr->arena_bytes = kArenaBytes;
    hdr->max_ctx = 6201031ull;
    hdr->ready_flag.store(1u, std::memory_order_release);
    hdr->shutdown_flag.store(0u, std::memory_order_release);

    std::atomic<bool> stop{false};
    std::thread mock_sidecar([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            Pro7CmdDesc c{};
            if (!cmd_ring->try_pop(c)) {
                std::this_thread::yield();
                continue;
            }
            const auto op = static_cast<Pro7Opcode>(c.opcode);
            Pro7RspDesc r{};
            r.seq = c.seq;
            r.payload_offset = c.payload_offset;
            r.layer = c.layer;
            r.status = static_cast<uint32_t>(Pro7Status::Ok);

            if (!validate_cmd(c, Pro7ShmLayout::kQoSlabBytes, Pro7ShmLayout::kAppendSlabBytes,
                              hdr->max_ctx, 1u, hdr->max_ctx, test_caps)) {
                r.status = static_cast<uint32_t>(Pro7Status::BadDesc);
            } else if (op == Pro7Opcode::PingRttBench) {
                r.payload_bytes = c.payload_bytes;
                r.aux = c.aux;
            } else if (op == Pro7Opcode::ShadowHeadSparse512 || op == Pro7Opcode::ShadowHeadAsyncAlarm) {
                Pro7ShadowHeadReqHdr req_h{};
                std::memcpy(&req_h, qo_slab + c.payload_offset, sizeof(req_h));
                Pro7ShadowHeadRspHdr rsp_h{};
                rsp_h.seq = c.seq;
                rsp_h.n_rows = req_h.n_rows;
                rsp_h.candidate_k = req_h.candidate_k;
                rsp_h.top1_token_id = kShadowHeadTail4bStart + 7u;
                rsp_h.exl3_top1_id = 100u;
                rsp_h.alarm_flags = kShAlarmTop1Flip;
                rsp_h.status = static_cast<uint32_t>(Pro7Status::Ok);
                rsp_h.margin_diff = 0.85f;
                rsp_h.entropy_fp16 = 1.12f;
                rsp_h.kl_fp16_exl3 = 0.03f;
                rsp_h.combined_score = 1.36f;
                rsp_h.checksum = splitmix64_hash_56b(&rsp_h);
                std::memcpy(qo_slab + c.payload_offset, &rsp_h, sizeof(rsp_h));
                float* ldst = reinterpret_cast<float*>(qo_slab + c.payload_offset + sizeof(rsp_h));
                for (uint32_t i = 0u; i < req_h.n_rows * req_h.candidate_k; ++i) ldst[i] = 0.25f * float(i);
                r.payload_bytes = static_cast<uint32_t>(
                    shadowhead_rsp_bytes(req_h.n_rows, req_h.candidate_k, kShFlagReturnLogits));
            } else if (op == Pro7Opcode::FouB4BranchScoreAndDecide) {
                auto freq = std::make_unique<Pro7FouB4Req>();
                std::memcpy(freq.get(), qo_slab + c.payload_offset, sizeof(*freq));
                Pro7FouB4Rsp frsp{};
                const bool ok = fou_b4_decide_cpu(*freq, frsp);
                r.status = ok ? static_cast<uint32_t>(Pro7Status::Ok) : static_cast<uint32_t>(Pro7Status::BadDesc);
                std::memcpy(qo_slab + c.payload_offset, &frsp, sizeof(frsp));
                r.payload_bytes = ok ? static_cast<uint32_t>(kFouB4RspBytes) : 0u;
            } else if (op == Pro7Opcode::LiveMemKeyScan) {
                Pro7LiveMemProbeReqHdr ph{};
                std::memcpy(&ph, qo_slab + c.payload_offset, sizeof(ph));
                Pro7LiveMemProbeRsp prsp{};
                prsp.seq = c.seq;
                prsp.n_scanned = ph.n_cards;
                prsp.topk_returned = std::min(ph.topk_cards, 3u);
                prsp.d_key = ph.d_key;
                prsp.status = static_cast<uint32_t>(Pro7Status::Ok);
                prsp.flags = ph.flags;
                for (uint32_t i = 0u; i < kLiveMemMaxTopKCards; ++i) { prsp.card_ids[i] = -1; prsp.card_scores[i] = -1e30f; }
                prsp.card_ids[0] = 42; prsp.card_scores[0] = 0.98f;
                prsp.card_ids[1] = 17; prsp.card_scores[1] = 0.87f;
                prsp.card_ids[2] = 301; prsp.card_scores[2] = 0.76f;
                sign_livemem_probe_rsp(prsp);
                std::memcpy(qo_slab + c.payload_offset, &prsp, sizeof(prsp));
                r.payload_bytes = sizeof(prsp);
            } else if (op == Pro7Opcode::LiveMemSidebandLse) {
                const uint64_t rb = decode_rsp_bytes(c.n_tokens);
                std::memset(qo_slab + c.payload_offset, 0, static_cast<size_t>(decode_attn_out_bytes(c.n_tokens)));
                float* ldst = reinterpret_cast<float*>(qo_slab + c.payload_offset + decode_attn_out_bytes(c.n_tokens));
                for (uint32_t i = 0u; i < c.n_tokens * kQHeads; ++i) ldst[i] = -1.25f;
                r.payload_bytes = static_cast<uint32_t>(rb);
            } else if (op == Pro7Opcode::Shutdown) {
                sign_rsp(r);
                while (!rsp_ring->try_push(r)) std::this_thread::yield();
                break;
            }
            sign_rsp(r);
            while (!rsp_ring->try_push(r) && !stop.load(std::memory_order_acquire)) std::this_thread::yield();
        }
    });

    {
        hf::nemochonk::pro7_ipc::Pro7IpcClient client;
        CHECK(client.connect(shm_path, 250u, 2500u));
        CHECK(client.supports_shadow_head());
        CHECK(client.supports_fou_b4());
        CHECK(client.supports_livemem());
        CHECK(!client.supports_ttt20());
        CHECK(!client.supports_multimodal());

        // Env opt-in default OFF blocks all new RPCs when check_env_optin == true!
        std::vector<uint16_t> h_fp16(3072u, pro7_f32_to_fp16(0.5f));
        std::vector<uint32_t> cids(16u, 100u);
        std::vector<float> logits(16u, 0.0f);
        Pro7ShadowHeadRspHdr sh_rsp{};
        CHECK(!client.shadow_head_score_topk(1u, 3072u, 16u, h_fp16.data(), cids.data(), logits.data(), sh_rsp));

        // Explicit bypass (check_env_optin=false) succeeds end-to-end over SHM!
        CHECK(client.shadow_head_score_topk(1u, 3072u, 16u, h_fp16.data(), cids.data(), logits.data(), sh_rsp,
                                            nullptr, kShadowHeadVocabSize, false, 8.0f, 1.25f, false));
        CHECK(sh_rsp.top1_token_id == kShadowHeadTail4bStart + 7u);
        CHECK((sh_rsp.alarm_flags & kShAlarmTop1Flip) != 0u);
        CHECK(std::fabs(logits[4] - 1.0f) < 1.0e-5f);

        // Op 16 FoU-B4 roundtrip
        auto freq = std::make_unique<Pro7FouB4Req>();
        std::memset(freq.get(), 0, sizeof(*freq));
        freq->hdr.seq = 99u; freq->hdr.pos = 64u; freq->hdr.l_fork = 32u; freq->hdr.step_in_fork = 32u;
        freq->hdr.alive_mask = 0xFu;
        freq->hdr.collapse_mode = static_cast<uint16_t>(Pro7FouCollapseMode::HardSelect);
        freq->branches[1].telemetry_f32[0] = 2.0f;
        sign_fou_b4_req(*freq);
        Pro7FouB4Rsp frsp{};
        CHECK(client.fou_b4_branch_decide(*freq, frsp, false));
        CHECK(frsp.winner_branch == 1u);
        CHECK(frsp.action == static_cast<uint32_t>(Pro7FouAction::CollapseHardSelect));

        // Op 17 LiveMem probe roundtrip (d_key=256 passes, d_key=3072 fails closed!)
        std::vector<uint16_t> qkey(256u, pro7_f32_to_fp16(0.25f));
        Pro7LiveMemProbeRsp prsp{};
        CHECK(!client.livemem_probe(qkey.data(), 3072u, 450u, 3u, prsp, kLiveMemActiveLayerMask,
                                    kLiveMemFlagBosStripped | kLiveMemFlagCosine, false));
        CHECK(client.livemem_probe(qkey.data(), 256u, 450u, 3u, prsp, kLiveMemActiveLayerMask,
                                   kLiveMemFlagBosStripped | kLiveMemFlagCosine, false));
        CHECK(prsp.topk_returned == 3u && prsp.card_ids[0] == 42);

        // Op 18 LiveMem side-band attention roundtrip (with BC/BD Age-0 Tombstone)
        std::vector<float> q_attn(kQHeads * kHeadDim, 0.1f);
        std::vector<float> o_out(kQHeads * kHeadDim, -1.0f);
        std::vector<float> lse_out(kQHeads, 0.0f);
        Pro7LiveMemCardSpan spans[2] = {
            {0u, 78u, kLiveMemFlagBosStripped, -1.2f},
            {78u, 104u, kLiveMemFlagBosStripped, -1.2f},
        };
        Pro7BcbdTombstoneOverlay tomb{};
        std::memset(&tomb, 0, sizeof(tomb));
        tomb.spans[0] = {10u, 20u};
        CHECK(client.livemem_attn(7u, 1u, q_attn.data(), spans, 2u, o_out.data(), lse_out.data(),
                                  0.5f, -1.2f, kLiveMemFlagBosStripped, &tomb, 1u, kPro7FlagEden, false));
        CHECK(std::fabs(lse_out[0] + 1.25f) < 1.0e-5f);

        const auto st = client.stats(true);
        CHECK(st.shadow_head_calls == 1u);
        CHECK(st.fou_b4_calls == 1u);
        CHECK(st.livemem_probe_calls == 1u);
        CHECK(st.livemem_attn_calls == 1u);
        client.disconnect(true);
    }

    stop.store(true, std::memory_order_release);
    mock_sidecar.join();
    ::munmap(map_p, Pro7ShmLayout::kTotalBytes);
    ::close(fd);
    ::unlink(shm_path.c_str());
}

// ============================================================================
// Wave-110 Track A: Exact Numerical Parity & 203K Top-K CPU Verification Suite
// ============================================================================

void test_w110a_expand_i4_even_odd_and_q8_parity() {
    // 1. Exhaustive 65,536-word nibble parity of pro7_expand_i4_even / pro7_expand_i4_odd
    for (uint32_t lo = 0u; lo <= 0xFFFFu; ++lo) {
        const uint32_t hi = (lo * 2654435761u) >> 16;
        const uint32_t w = lo | (hi << 16);
        const int32_t ke = pro7_expand_i4_even(w);
        const int32_t ko = pro7_expand_i4_odd(w);
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte = (w >> (b * 8)) & 0xFFu;
            const int8_t exp_e = static_cast<int8_t>(static_cast<int>(byte & 0xFu) * 2 - 15);
            const int8_t exp_o = static_cast<int8_t>(static_cast<int>((byte >> 4) & 0xFu) * 2 - 15);
            const int8_t got_e = static_cast<int8_t>((static_cast<uint32_t>(ke) >> (b * 8)) & 0xFFu);
            const int8_t got_o = static_cast<int8_t>((static_cast<uint32_t>(ko) >> (b * 8)) & 0xFFu);
            CHECK(got_e == exp_e);
            CHECK(got_o == exp_o);
        }
    }

    // 2. Bit-exact sdot4 parity of even/odd de-interleaved Q8 + g-outer M=4 scan vs baseline cpu_score_i4_q8_sdot4
    std::mt19937 rng(11001);
    std::uniform_int_distribution<int> unib(0, 15);
    std::uniform_real_distribution<float> scd(0.005f, 0.75f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr uint32_t M = 4u;
    std::vector<uint16_t> q_fp16(M * kIdxHeads * kIdxDim);
    std::vector<int8_t> q8_eo(M * kIdxHeads * kIdxDim);
    std::vector<float> q_sc_half(M * kIdxHeads * 4u);
    std::vector<float> w(M * kIdxHeads);
    for (auto& q : q_fp16) q = pro7_f32_to_fp16(nd(rng));
    for (auto& x : w) x = nd(rng);

    for (uint32_t grp = 0u; grp < M * kIdxHeads * 4u; ++grp) {
        const uint32_t base = grp * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            amax = std::max(amax, std::fabs(pro7_fp16_to_f32(q_fp16[base + i])));
        }
        const float q_sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
        q_sc_half[grp] = q_sc * 0.5f;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t d0 = base + p * 8u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                int32_t q0 = std::clamp(static_cast<int32_t>(std::nearbyint(pro7_fp16_to_f32(q_fp16[d0 + j * 2u + 0u]) * inv)), -127, 127);
                int32_t q1 = std::clamp(static_cast<int32_t>(std::nearbyint(pro7_fp16_to_f32(q_fp16[d0 + j * 2u + 1u]) * inv)), -127, 127);
                q8_eo[d0 + j]      = static_cast<int8_t>(q0);
                q8_eo[d0 + 4u + j] = static_cast<int8_t>(q1);
            }
        }
    }

    int32_t max_int_err = 0;
    float max_diff = 0.0f;
    for (int tok = 0; tok < 512; ++tok) {
        uint8_t row[72]{};
        for (int b = 0; b < 64; ++b) row[b] = static_cast<uint8_t>(unib(rng) | (unib(rng) << 4));
        uint16_t sc16[4];
        for (int g = 0; g < 4; ++g) sc16[g] = pro7_f32_to_fp16(scd(rng));
        std::memcpy(row + 64, sc16, 8);

        float hdot[M][4]{};
        for (uint32_t g = 0u; g < 4u; ++g) {
            uint32_t kw[4];
            std::memcpy(kw, row + g * 16u, 16);
            int32_t ke[4], ko[4];
            for (int p = 0; p < 4; ++p) {
                ke[p] = pro7_expand_i4_even(kw[p]);
                ko[p] = pro7_expand_i4_odd(kw[p]);
            }
            const float gs = pro7_fp16_to_f32(sc16[g]);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t h = 0u; h < kIdxHeads; ++h) {
                    const int8_t* qp = q8_eo.data() + (m * kIdxHeads + h) * kIdxDim + g * 32u;
                    int32_t acc = 0;
                    int32_t ref_acc = 0;
                    for (int p = 0; p < 4; ++p) {
                        int32_t qe_w = 0, qo_w = 0;
                        std::memcpy(&qe_w, qp + p * 8 + 0, 4);
                        std::memcpy(&qo_w, qp + p * 8 + 4, 4);
                        acc = cpu_sdot4(qe_w, ke[p], acc);
                        acc = cpu_sdot4(qo_w, ko[p], acc);
                        // Compare exact int32 dot against standard pro7_expand_i4 on consecutive pairs
                        const uint16_t u16_lo = static_cast<uint16_t>(kw[p] & 0xFFFFu);
                        const uint16_t u16_hi = static_cast<uint16_t>(kw[p] >> 16);
                        const int32_t k_lo = pro7_expand_i4(u16_lo);
                        const int32_t k_hi = pro7_expand_i4(u16_hi);
                        const int32_t q_lo = static_cast<int32_t>(cpu_pack_i8x4(qp[p*8+0], qp[p*8+4], qp[p*8+1], qp[p*8+5]));
                        const int32_t q_hi = static_cast<int32_t>(cpu_pack_i8x4(qp[p*8+2], qp[p*8+6], qp[p*8+3], qp[p*8+7]));
                        ref_acc = cpu_sdot4(q_lo, k_lo, ref_acc);
                        ref_acc = cpu_sdot4(q_hi, k_hi, ref_acc);
                    }
                    max_int_err = std::max(max_int_err, std::abs(acc - ref_acc));
                    hdot[m][h] = std::fma(static_cast<float>(acc), gs * q_sc_half[(m * kIdxHeads + h) * 4u + g], hdot[m][h]);
                }
            }
        }
        for (uint32_t m = 0u; m < M; ++m) {
            float got = 0.0f;
            for (uint32_t h = 0u; h < kIdxHeads; ++h) got = std::fma(w[m * kIdxHeads + h], std::max(0.0f, hdot[m][h]), got);
            const float ref = cpu_score_i4_q8_sdot4(row, q_fp16.data() + m * kIdxHeads * kIdxDim, w.data() + m * kIdxHeads);
            max_diff = std::max(max_diff, std::fabs(got - ref));
        }
    }
    std::printf("  w110a even/odd i4 sdot4 parity (512 tok x M=4): max_int_err=%d max_f32_diff=%.3e\n",
                max_int_err, static_cast<double>(max_diff));
    CHECK(max_int_err == 0);
    CHECK(max_diff < 1.0e-4f);
}

void fwht256(std::array<float, 256>& v) {
    for (size_t len = 1; len < 256; len <<= 1) {
        for (size_t i = 0; i < 256; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (float& x : v) x *= (1.0f / 16.0f);
}

void test_w110a_wht_domain_mqa_and_exp2_parity() {
    // Full CPU parity proof: WHT-domain EDEN K4V2 MQA (forward-WHT Q once * log2(e)/16,
    // 15-split online-softmax with exp2 in WHT domain, combine + inverse-WHT O once)
    // vs naive FP64 per-key unrotated reference (unpack_k4 + unpack_v2 per key!).
    namespace ekv = hf::nemochonk::eden_kv;
    std::mt19937 rng(11002);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    constexpr float kInvSqrtD = 1.0f / 16.0f;
    constexpr uint32_t kN = 2048u;
    constexpr uint32_t kSplits = 15u;

    double worst_o_err = 0.0;
    double worst_lse_err = 0.0;

    // Test 5 regimes: 0=random, 1=large logits (±40), 2=all-negative, 3=single spike, 4=empty-tail splits (N=7)
    for (int regime = 0; regime < 5; ++regime) {
        const uint32_t N = (regime == 4) ? 7u : kN;
        const uint32_t layer = static_cast<uint32_t>(regime & 7);
        const auto rk = ekv::make_rademacher_signs(layer, ekv::kRoleKey);
        const auto rv = ekv::make_rademacher_signs(layer, ekv::kRoleValue);

        std::vector<uint8_t> k4v2(N * kK4V2RowBytes, 0u);
        std::vector<std::array<float, 256>> k_unrot(N), v_unrot(N);
        std::array<float, 256> q_base{};
        for (size_t d = 0; d < 256; ++d) {
            const float qf = pro7_fp16_to_f32(pro7_f32_to_fp16(nd(rng) * (regime == 1 ? 6.0f : 1.0f)));
            q_base[d] = qf;
        }

        for (uint32_t t = 0u; t < N; ++t) {
            std::array<float, 256> kf{}, vf{};
            for (size_t d = 0; d < 256; ++d) {
                if (regime == 2) kf[d] = -std::fabs(q_base[d]) * 0.5f - 0.1f;
                else if (regime == 3 && t == N / 2u) kf[d] = q_base[d] * 3.0f;
                else kf[d] = nd(rng);
                vf[d] = nd(rng);
            }
            uint8_t* row = k4v2.data() + uint64_t{t} * kK4V2RowBytes;
            uint16_t ks_fp16 = 0u, vs_fp16 = 0u;
            ekv::pack_k4(kf.data(), row, &ks_fp16, rk);
            ekv::pack_v2(vf.data(), row + 128, &vs_fp16, rv);
            std::memcpy(row + 192, &ks_fp16, 2);
            std::memcpy(row + 208, &vs_fp16, 2);
            ekv::unpack_k4(row, ks_fp16, rk, k_unrot[t].data());
            ekv::unpack_v2(row + 128, vs_fp16, rv, v_unrot[t].data());
        }

        // Naive FP64 per-key unrotated reference
        std::vector<double> ref_logits(N);
        double ref_max = -1e300;
        for (uint32_t t = 0u; t < N; ++t) {
            double dot = 0.0;
            for (size_t d = 0; d < 256; ++d) dot += double(q_base[d]) * double(k_unrot[t][d]);
            ref_logits[t] = dot * double(kInvSqrtD);
            ref_max = std::max(ref_max, ref_logits[t]);
        }
        double ref_sum = 0.0;
        std::array<double, 256> ref_o{};
        for (uint32_t t = 0u; t < N; ++t) {
            const double w = std::exp(ref_logits[t] - ref_max);
            ref_sum += w;
            for (size_t d = 0; d < 256; ++d) ref_o[d] += w * double(v_unrot[t][d]);
        }
        for (size_t d = 0; d < 256; ++d) ref_o[d] /= ref_sum;
        const double ref_lse = ref_max + std::log(ref_sum);

        // W110-A WHT-domain split + exp2 + combine mirror
        std::array<float, 256> q_rot{};
        for (size_t d = 0; d < 256; ++d) {
            q_rot[d] = q_base[d] * (kInvSqrtD * kLog2E) * pro7_rademacher_sign(layer, kEdenRoleKey, static_cast<uint32_t>(d));
        }
        fwht256(q_rot);

        std::array<float, kSplits> sm{}, sl{};
        std::array<std::array<float, 256>, kSplits> so{};
        const uint32_t chunk = (N + kSplits - 1u) / kSplits;
        for (uint32_t s = 0u; s < kSplits; ++s) {
            const uint32_t beg = s * chunk;
            const uint32_t end = std::min(N, beg + chunk);
            float m_loc = -3.402823466e+38f;
            float l_loc = 0.0f;
            std::array<float, 256> o_loc{};
            for (uint32_t t = beg; t < end; ++t) {
                const uint8_t* row = k4v2.data() + uint64_t{t} * kK4V2RowBytes;
                uint16_t ks_h = 0u, vs_h = 0u;
                std::memcpy(&ks_h, row + 192, 2);
                std::memcpy(&vs_h, row + 208, 2);
                const float ks = pro7_fp16_to_f32(ks_h);
                const float vs = pro7_fp16_to_f32(vs_h);
                float dot = 0.0f;
                for (size_t d = 0; d < 256; ++d) {
                    const uint8_t nib = (d & 1u) ? (row[d >> 1] >> 4) : (row[d >> 1] & 0xFu);
                    dot = std::fma(q_rot[d], pro7_lloyd4(nib) * ks, dot);
                }
                const float mn = std::max(m_loc, dot);
                const float corr = (l_loc > 0.0f) ? std::exp2(m_loc - mn) : 0.0f;
                const float pw = std::exp2(dot - mn);
                l_loc = std::fma(l_loc, corr, pw);
                for (size_t d = 0; d < 256; ++d) {
                    const uint32_t c2 = (row[128 + (d >> 2)] >> ((d & 3u) * 2u)) & 0x3u;
                    const float vv = pro7_lloyd2(c2) * vs;
                    o_loc[d] = std::fma(pw, vv, o_loc[d] * corr);
                }
                m_loc = mn;
            }
            sm[s] = (l_loc > 0.0f) ? (m_loc * kLn2) : -3.402823466e+38f;
            sl[s] = l_loc;
            so[s] = o_loc;
        }

        // Combine
        float gm = -3.402823466e+38f;
        for (uint32_t s = 0u; s < kSplits; ++s) if (sl[s] > 0.0f) gm = std::max(gm, sm[s]);
        float gl = 0.0f;
        std::array<float, 256> go{};
        for (uint32_t s = 0u; s < kSplits; ++s) {
            if (sl[s] <= 0.0f) continue;
            const float w = std::exp2((sm[s] - gm) * kLog2E);
            gl = std::fma(sl[s], w, gl);
            for (size_t d = 0; d < 256; ++d) go[d] = std::fma(so[s][d], w, go[d]);
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        for (float& x : go) x *= inv_l;
        fwht256(go);
        for (size_t d = 0; d < 256; ++d) go[d] *= pro7_rademacher_sign(layer, kEdenRoleValue, static_cast<uint32_t>(d));
        const float got_lse = gm + std::log(gl);

        for (size_t d = 0; d < 256; ++d) {
            worst_o_err = std::max(worst_o_err, std::fabs(double(go[d]) - ref_o[d]));
        }
        worst_lse_err = std::max(worst_lse_err, std::fabs(double(got_lse) - ref_lse));
    }
    std::printf("  w110a WHT-domain MQA parity (5 regimes, N=2048, 15 splits): max_o_err=%.3e max_lse_err=%.3e\n",
                worst_o_err, worst_lse_err);
    CHECK(worst_o_err < 1.0e-5);
    CHECK(worst_lse_err < 1.0e-4);
}

void test_w110a_box64_wave64_0fn() {
    // 50,000 adversarial trials for cooperative Wave64 binary-tree Box64 0-FN pruner
    std::mt19937 rng(11003);
    std::uniform_int_distribution<int> unib(0, 15);
    std::uniform_real_distribution<float> scd(0.01f, 0.5f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr uint32_t kBlocks = 10u;
    constexpr uint32_t kTokens = kBlocks * 64u;
    std::vector<uint8_t> idx_i4(kTokens * 72ull, 0u);
    for (uint32_t t = 0u; t < kTokens; ++t) {
        uint8_t* row = idx_i4.data() + uint64_t{t} * 72ull;
        for (int b = 0; b < 64; ++b) row[b] = static_cast<uint8_t>(unib(rng) | (unib(rng) << 4));
        uint16_t sc16[4];
        for (int g = 0; g < 4; ++g) sc16[g] = pro7_f32_to_fp16(scd(rng));
        std::memcpy(row + 64, sc16, 8);
    }
    std::vector<Box64Meta8> metas(kBlocks);
    std::vector<uint8_t> mms(kBlocks * 128u);
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        cpu_build_box64_block(idx_i4.data(), kTokens, b, metas[b], mms.data() + b * 128u);
    }

    auto wave64_sum_arr = [](std::array<float, 64> lanes) -> float {
        for (int off = 32; off >= 1; off >>= 1) {
            for (int l = 0; l < off; ++l) lanes[l] += lanes[l + off];
        }
        return lanes[0];
    };

    int64_t fn_w64 = 0;
    uint16_t q_fp16[kIdxHeads * kIdxDim];
    float w[kIdxHeads], q_norm[kIdxHeads];
    constexpr float kMinNormal = 1.17549435e-38f;
    constexpr float kUnitRtz   = 1.19209290e-7f;
    constexpr float kGamma128  = (128.0f * kUnitRtz) / (1.0f - 128.0f * kUnitRtz);
    constexpr float kRelGuard  = 1.6e-5f;

    for (int trial = 0; trial < 50000; ++trial) {
        const uint32_t b = static_cast<uint32_t>(trial % kBlocks);
        const uint32_t tok = b * 64u + static_cast<uint32_t>((trial / kBlocks) % 64u);
        for (uint32_t i = 0u; i < kIdxHeads * kIdxDim; ++i) q_fp16[i] = pro7_f32_to_fp16(nd(rng));
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            w[h] = nd(rng);
            float qn2 = 0.0f;
            for (uint32_t d = 0u; d < kIdxDim; ++d) {
                const float qv = pro7_fp16_to_f32(q_fp16[h * kIdxDim + d]);
                qn2 = std::fma(qv, qv, qn2);
            }
            q_norm[h] = std::sqrt(qn2) * (1.0f + kRelGuard);
        }

        const Box64Meta8& meta = metas[b];
        const uint8_t* mm = mms.data() + b * 128u;
        float mg[4];
        for (int g = 0; g < 4; ++g) mg[g] = pro7_fp16_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & kBoxScaleMask));
        std::array<float, 64> kn_lanes{};
        for (uint32_t l = 0u; l < 64u; ++l) {
            const float sc = mg[l >> 4];
            const uint8_t p0 = mm[l * 2u], p1 = mm[l * 2u + 1u];
            const float mx0 = std::max(std::fabs((float(p0 & 0xFu) - 7.5f) * sc), std::fabs((float(p0 >> 4) - 7.5f) * sc));
            const float mx1 = std::max(std::fabs((float(p1 & 0xFu) - 7.5f) * sc), std::fabs((float(p1 >> 4) - 7.5f) * sc));
            kn_lanes[l] = std::fma(mx0, mx0, mx1 * mx1);
        }
        const float k_norm = std::sqrt(wave64_sum_arr(kn_lanes)) * (1.0f + kRelGuard);
        const float k_ne = k_norm * (1.0f + 1.0e-5f);

        float ub = 0.0f, sum_aw = 0.0f, extra_err = 0.0f, awqn = 0.0f;
        const float extra_rel = 1.0f / 127.0f;
        for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const float wh = w[h];
            if (wh == 0.0f) continue;
            const float aw = std::fabs(wh);
            std::array<float, 64> dub_l{}, dlb_l{}, sab_l{};
            for (uint32_t l = 0u; l < 64u; ++l) {
                const float sc = mg[l >> 4];
                const uint8_t p0 = mm[l * 2u], p1 = mm[l * 2u + 1u];
                const float q0 = pro7_fp16_to_f32(q_fp16[h * kIdxDim + l * 2u]);
                const float q1 = pro7_fp16_to_f32(q_fp16[h * kIdxDim + l * 2u + 1u]);
                const float a0 = q0 * (float(p0 & 0xFu) - 7.5f) * sc, b0 = q0 * (float(p0 >> 4) - 7.5f) * sc;
                const float a1 = q1 * (float(p1 & 0xFu) - 7.5f) * sc, b1 = q1 * (float(p1 >> 4) - 7.5f) * sc;
                dub_l[l] = std::max(a0, b0) + std::max(a1, b1);
                dlb_l[l] = std::min(a0, b0) + std::min(a1, b1);
                sab_l[l] = std::max(std::fabs(a0), std::fabs(b0)) + std::max(std::fabs(a1), std::fabs(b1));
            }
            const float dub = wave64_sum_arr(dub_l);
            const float dlb = wave64_sum_arr(dlb_l);
            const float sab = wave64_sum_arr(sab_l);
            const float s1 = q_norm[h] * k_ne;
            const float s1_e = s1 * (1.0f + extra_rel);
            const float dot_e = std::fma(kGamma128, sab, 128.0f * kMinNormal);
            const float vh = (wh > 0.0f) ? std::max(0.0f, dub + dot_e) : std::max(0.0f, dlb - dot_e);
            ub = std::fma(wh, vh, ub);
            sum_aw = std::fma(aw, vh, sum_aw);
            awqn = std::fma(aw, q_norm[h], awqn);
            extra_err += aw * (extra_rel * s1 + std::fma(kGamma128, s1_e, 128.0f * kMinNormal));
        }
        ub += kRelGuard * (sum_aw + awqn * k_norm) + extra_err * (1.0f + 1.0e-5f) + 16.0f * kMinNormal + 1.0e-6f;
        const float sc_q8 = cpu_score_i4_q8_sdot4(idx_i4.data() + uint64_t{tok} * 72ull, q_fp16, w);
        if (sc_q8 > ub) ++fn_w64;
    }
    CHECK(fn_w64 == 0);
}

void test_w110a_radix_select_203k_exact() {
    // 203,217-token exact bit-identical Top-K parity of W110-A 3-pass radix + 2-peel ballot-dedup
    // + (idx, key) cap=512 LDS cache + lossless dense fallback vs std::partial_sort!
    std::mt19937 rng(11004);
    constexpr uint32_t kPast = 203217u;
    std::vector<float> scores(kPast);

    auto run_w110a_select_and_verify = [&](uint32_t hot, uint32_t n, uint32_t k, uint32_t m, uint32_t rows) {
        const uint32_t k_eff = std::min(n, k);
        const uint32_t waves = 4u * ((kPro7GridCtas + rows - 1u - m) / rows);
        const uint32_t span = (n + waves - 1u) / waves;
        constexpr uint32_t cap = 512u;

        std::vector<uint32_t> expected(n);
        for (uint32_t i = 0u; i < n; ++i) expected[i] = hot + i;
        std::partial_sort(expected.begin(), expected.begin() + k_eff, expected.end(),
            [&](uint32_t a, uint32_t b) {
                const uint32_t ka = pro7_score_key(scores[a]);
                const uint32_t kb = pro7_score_key(scores[b]);
                return (ka == kb) ? (a < b) : (ka > kb);
            });
        expected.resize(k_eff);

        // Mirror W110-A pro7_select with 2-peel wave64 histogram + (idx, key) cap=512 LDS cache!
        std::vector<std::vector<uint32_t>> idx_cache(waves), key_cache(waves);
        std::vector<uint32_t> kept(waves, 0u);
        uint32_t prefix = 0u, mask = 0u, rank = k_eff;
        constexpr uint32_t kShifts[3] = {21u, 10u, 0u};
        constexpr uint32_t kBins[3]   = {2048u, 2048u, 1024u};

        for (uint32_t p = 0u; p < 3u; ++p) {
            const uint32_t shift = kShifts[p];
            const uint32_t nbins = kBins[p];
            const uint32_t bmask = nbins - 1u;
            std::vector<uint32_t> ghist(nbins, 0u);
            for (uint32_t w = 0u; w < waves; ++w) {
                const uint32_t beg = std::min(n, w * span);
                const uint32_t len = std::min(span, n - beg);
                const bool use_cache = (p == 2u) && (kept[w] <= cap);
                const uint32_t cnt = use_cache ? kept[w] : len;
                // Process in 64-lane waves to mirror 2-peel ballot-dedup exactly
                for (uint32_t i = 0u; i < cnt; i += 64u) {
                    uint32_t b0 = UINT32_MAX, b1 = UINT32_MAX;
                    uint32_t c0 = 0u, c1 = 0u;
                    for (uint32_t l = 0u; l < 64u && (i + l) < cnt; ++l) {
                        const uint32_t j = use_cache ? idx_cache[w][i + l] : (beg + i + l);
                        const uint32_t key = use_cache ? key_cache[w][i + l] : pro7_score_key(scores[hot + j]);
                        if (p == 1u && key >= prefix) {
                            if (kept[w] < cap) {
                                idx_cache[w].push_back(j);
                                key_cache[w].push_back(key);
                            }
                            ++kept[w];
                        }
                        if ((key & mask) == prefix) {
                            const uint32_t bin = (key >> shift) & bmask;
                            if (b0 == UINT32_MAX || bin == b0) { b0 = bin; ++c0; }
                            else if (b1 == UINT32_MAX || bin == b1) { b1 = bin; ++c1; }
                            else ++ghist[bin];
                        }
                    }
                    if (c0) ghist[b0] += c0;
                    if (c1) ghist[b1] += c1;
                }
            }
            for (int bin = static_cast<int>(nbins) - 1; bin >= 0; --bin) {
                if (rank <= ghist[static_cast<size_t>(bin)]) {
                    prefix |= static_cast<uint32_t>(bin) << shift;
                    break;
                }
                rank -= ghist[static_cast<size_t>(bin)];
            }
            mask |= bmask << shift;
        }

        std::vector<uint32_t> actual(k_eff, UINT32_MAX);
        uint32_t above = 0u, same = 0u;
        for (uint32_t w = 0u; w < waves; ++w) {
            const uint32_t beg = std::min(n, w * span);
            const uint32_t len = std::min(span, n - beg);
            const bool use_cache = (kept[w] <= cap);
            const uint32_t cnt = use_cache ? kept[w] : len;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t j = use_cache ? idx_cache[w][i] : (beg + i);
                const uint32_t key = use_cache ? key_cache[w][i] : pro7_score_key(scores[hot + j]);
                if (key > prefix) actual.at(above++) = hot + j;
                else if (key == prefix && same < rank) actual.at(k_eff - rank + same++) = hot + j;
            }
        }
        std::sort(expected.begin(), expected.end());
        std::sort(actual.begin(), actual.end());
        CHECK(above + same == k_eff);
        CHECK(actual == expected);
    };

    // 6 adversarial 203,217-token distributions:
    // 0: normal, 1: 70% ReLU zeros, 2: all negative, 3: heavy ties at cutoff, 4: flat plateau (kept > 512!), 5: NaN/-0/+0/skewed
    std::normal_distribution<float> nd(0.0f, 5.0f);
    for (int dist_kind = 0; dist_kind < 6; ++dist_kind) {
        for (uint32_t i = 0u; i < kPast; ++i) {
            if (dist_kind == 0) scores[i] = nd(rng);
            else if (dist_kind == 1) scores[i] = ((rng() % 10u) < 7u) ? 0.0f : std::fabs(nd(rng));
            else if (dist_kind == 2) scores[i] = -std::fabs(nd(rng)) - 0.001f;
            else if (dist_kind == 3) scores[i] = (i % 4u == 0u) ? 3.5f : ((i % 7u == 0u) ? 4.0f : 1.0f);
            else if (dist_kind == 4) scores[i] = 1.0f;
            else {
                const uint32_t r = rng() % 100u;
                if (r == 0u) scores[i] = std::numeric_limits<float>::quiet_NaN();
                else if (r < 25u) scores[i] = -0.0f;
                else if (r < 50u) scores[i] = +0.0f;
                else scores[i] = std::exp(static_cast<float>(r % 12u) - 4.0f) * ((r & 1u) ? 1.0f : -1.0f);
            }
        }
        run_w110a_select_and_verify(0u, kPast, 2048u, 0u, 4u);
        run_w110a_select_and_verify(16384u, kPast - 16384u, 2048u, 3u, 4u);
        if (dist_kind == 1 || dist_kind == 4) {
            run_w110a_select_and_verify(0u, kPast, 1u, 0u, 1u);
            run_w110a_select_and_verify(0u, kPast, 4096u, 0u, 1u);
        }
    }
    std::printf("  w110a 203,217-tok exact radix top-K (6 adversarial dists, cap=512 + dense fallback): PASS\n");
}

// ============================================================================
// Wave-111 Track B: 411,203-tok M=4 P1 #3 Parity & Exact Tie-Order Suite
// ============================================================================
void test_w111b_411k_p1_3_parity() {
    // 1. Exact 4-lane Lloyd-Max 2-bit ds_bpermute LUT parity
    const float lloyd2_lut[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
    for (uint32_t c = 0u; c < 4u; ++c) {
        const float mag = (((c ^ (c >> 1)) & 1u) != 0u) ? 0.4527800f : 1.5104176f;
        const float exp_v = (c & 2u) ? mag : -mag;
        CHECK(lloyd2_lut[c] == exp_v);
    }

    // 2. cap=704 fits inside existing Pro7PhaseScratch::scan (q_idx_fp16 aliased with {q8, q_sc})
    constexpr size_t kQIdxBytes = size_t{kMaxDecodeM} * kIdxHeads * kIdxDim * sizeof(uint16_t);
    constexpr size_t kQ8ScBytes = size_t{kMaxDecodeM} * kIdxHeads * kIdxDim * sizeof(int8_t) +
                                  size_t{kMaxDecodeM} * kIdxHeads * 4u * sizeof(float);
    constexpr size_t kScanBytes =
        (kQIdxBytes > kQ8ScBytes ? kQIdxBytes : kQ8ScBytes) +
        size_t{kMaxDecodeM} * kIdxHeads * sizeof(float) +
        size_t{kMaxDecodeM} * kIdxHeads * sizeof(float) +
        size_t{kMaxDecodeM} * sizeof(uint32_t) +
        4u * 288u * 16u;
    constexpr size_t kSel704Bytes =
        4u * 704u * sizeof(uint32_t) * 2u +
        size_t{kPro7RadixMaxBins} * sizeof(uint32_t) +
        4u * sizeof(uint32_t) + 2u * sizeof(uint32_t);
    CHECK(kSel704Bytes <= kScanBytes);

    // 3. Wave64 bin-0 collapse + 1-peel histogram exactness across 6 adversarial waves
    for (int mode = 0; mode < 6; ++mode) {
        uint32_t bins_got[2048]{}, bins_ref[2048]{};
        bool active[64];
        uint32_t lane_bin[64];
        for (uint32_t l = 0u; l < 64u; ++l) {
            active[l] = (mode == 5) ? ((l % 3u) != 0u) : true;
            if (mode == 0) lane_bin[l] = 0u;
            else if (mode == 1) lane_bin[l] = (l & 1u) ? 0u : 777u;
            else if (mode == 2) lane_bin[l] = (l < 32u) ? 0u : (100u + l);
            else if (mode == 3) lane_bin[l] = (l < 40u) ? 1234u : (200u + l);
            else if (mode == 4) lane_bin[l] = (l * 29u + 1u) & 2047u;
            else lane_bin[l] = (l % 4u == 0u) ? 0u : ((l % 5u == 0u) ? 511u : (l * 17u) & 2047u);
            if (active[l]) ++bins_ref[lane_bin[l]];
        }
        uint64_t rem = 0ull, m0z = 0ull;
        for (uint32_t l = 0u; l < 64u; ++l) {
            if (active[l]) rem |= (1ull << l);
            if (active[l] && lane_bin[l] == 0u) m0z |= (1ull << l);
        }
        if (rem) {
            if (m0z) {
                bins_got[0] += static_cast<uint32_t>(__builtin_popcountll(m0z));
                rem &= ~m0z;
            }
            if (rem) {
                const uint32_t l0 = static_cast<uint32_t>(__builtin_ctzll(rem));
                const uint32_t b0 = lane_bin[l0];
                uint64_t m0 = 0ull;
                for (uint32_t l = 0u; l < 64u; ++l) {
                    if (active[l] && lane_bin[l] != 0u && lane_bin[l] == b0) m0 |= (1ull << l);
                }
                bins_got[b0] += static_cast<uint32_t>(__builtin_popcountll(m0));
                for (uint32_t l = 0u; l < 64u; ++l) {
                    if (active[l] && lane_bin[l] != 0u && lane_bin[l] != b0) ++bins_got[lane_bin[l]];
                }
            }
        }
        CHECK(std::memcmp(bins_got, bins_ref, sizeof(bins_got)) == 0);
    }

    // 4. 411,203-tok M=4 causal uint4 coalesced select (cap=704 & dense >704) exact ascending tie order
    constexpr uint32_t kPast = 411203u;
    constexpr uint32_t kM = 4u;
    constexpr uint32_t kTopK = 2048u;
    constexpr uint32_t kCap = 704u;
    constexpr uint32_t kWaves = 60u; // 60 CTAs / M=4 = 15 CTAs * 4 waves
    std::vector<uint32_t> keys(kPast + kM, 0u);
    for (int dist = 0; dist < 3; ++dist) {
        // dist=0: kept in (512, 704] (~583/wave); dist=1: dense >704 (~1140/wave); dist=2: unaligned + odd tail
        for (uint32_t t = 0u; t < kPast + kM; ++t) {
            if (dist == 0) {
                // 60 waves @ 411,203 tok => ~6,854 tok/wave; ~1/11 => ~623 survivors/wave in (512, 704]!
                keys[t] = (t % 1024u == 0u) ? pro7_score_key(4.0f)
                        : ((t % 11u == 0u) ? pro7_score_key(1.5f) : pro7_score_key(0.0f));
            } else if (dist == 1) {
                keys[t] = (t % 2048u == 0u) ? pro7_score_key(4.0f)
                        : ((t % 3u != 0u) ? pro7_score_key(1.5f) : pro7_score_key(0.0f));
            } else {
                keys[t] = (t == 411206u || t == 411203u || t == 0u) ? pro7_score_key(9.0f)
                        : ((t % 7u == 0u) ? pro7_score_key(2.0f) : pro7_score_key(-0.0f));
            }
        }
        const uint32_t hot = (dist == 2) ? 1u : 0u;
        for (uint32_t m = 0u; m < kM; ++m) {
            const uint32_t n = (kPast - hot) + m + 1u;
            const uint32_t span = (n + kWaves - 1u) / kWaves;
            const uint32_t k_eff = std::min(kTopK, n);
            uint32_t rank = k_eff, prefix = 0u, mask = 0u;
            std::vector<uint32_t> kept(kWaves, 0u);
            std::vector<std::vector<uint32_t>> ic(kWaves), kc(kWaves);
            constexpr uint32_t kShifts[3] = {21u, 10u, 0u};
            constexpr uint32_t kBins[3] = {2048u, 2048u, 1024u};
            for (uint32_t p = 0u; p < 3u; ++p) {
                std::vector<uint32_t> ghist(kBins[p], 0u);
                const uint32_t shift = kShifts[p], bmask = kBins[p] - 1u;
                for (uint32_t w = 0u; w < kWaves; ++w) {
                    const uint32_t beg = std::min(n, w * span);
                    const uint32_t len = std::min(span, n - beg);
                    if (p == 2u && kept[w] <= kCap) {
                        for (uint32_t i = 0u; i < kept[w]; ++i) {
                            const uint32_t key = kc[w][i];
                            if ((key & mask) == prefix) ++ghist[(key >> shift) & bmask];
                        }
                    } else {
                        for (uint32_t i = 0u; i < len; ++i) {
                            const uint32_t j = beg + i;
                            const uint32_t key = keys[hot + j];
                            if (p == 1u && key >= prefix) {
                                if (kept[w] < kCap) { ic[w].push_back(j); kc[w].push_back(key); }
                                ++kept[w];
                            }
                            if ((key & mask) == prefix) ++ghist[(key >> shift) & bmask];
                        }
                    }
                }
                for (int bin = int(kBins[p]) - 1; bin >= 0; --bin) {
                    if (ghist[size_t(bin)] >= rank) { prefix |= uint32_t(bin) << shift; break; }
                    rank -= ghist[size_t(bin)];
                }
                mask |= bmask << shift;
            }
            if (dist == 0 && m == 0u) CHECK(kept[0] > 512u && kept[0] <= kCap);
            if (dist == 1 && m == 0u) CHECK(kept[0] > kCap);

            std::vector<int32_t> ids(k_eff, -1);
            std::vector<uint32_t> w_above(kWaves, 0u), w_same(kWaves, 0u);
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const uint32_t beg = std::min(n, w * span), len = std::min(span, n - beg);
                const bool uc = kept[w] <= kCap;
                const uint32_t cnt = uc ? kept[w] : len;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t key = uc ? kc[w][i] : keys[hot + beg + i];
                    if (key > prefix) ++w_above[w];
                    else if (key == prefix) ++w_same[w];
                }
            }
            uint32_t ab = 0u, sm = 0u;
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const uint32_t beg = std::min(n, w * span), len = std::min(span, n - beg);
                const bool uc = kept[w] <= kCap;
                const uint32_t cnt = uc ? kept[w] : len;
                uint32_t a = ab, s = sm;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t j = uc ? ic[w][i] : (beg + i);
                    const uint32_t key = uc ? kc[w][i] : keys[hot + j];
                    if (key > prefix) ids[a++] = int32_t(hot + j);
                    else if (key == prefix && s < rank) ids[k_eff - rank + s++] = int32_t(hot + j);
                }
                ab += w_above[w];
                sm += w_same[w];
            }
            uint32_t gt = 0u;
            for (uint32_t t = hot; t < hot + n; ++t) if (keys[t] > prefix) ++gt;
            const uint32_t need_ties = k_eff - gt;
            uint32_t ti = 0u;
            for (uint32_t t = hot; t < hot + n && ti < need_ties; ++t) {
                if (keys[t] == prefix) {
                    CHECK(ids[gt + ti] == int32_t(t));
                    ++ti;
                }
            }
            CHECK(ti == need_ties);
        }
    }

    // 5. 4-token FlashAttention-2 tile online softmax vs 1-token scalar reference (137 tok/split = n_splits=15)
    std::mt19937 rng(0x111B4112u);
    std::uniform_real_distribution<float> sd(-8.0f, 8.0f);
    std::uniform_real_distribution<float> vd(-1.5f, 1.5f);
    double max_o_diff = 0.0, max_l_diff = 0.0;
    for (uint32_t trial = 0u; trial < 4u; ++trial) {
        const uint32_t len = (trial == 0u) ? 137u : ((trial == 1u) ? 136u : ((trial == 2u) ? 16u : 5u));
        std::vector<float> scores(len), vals(len * 4u);
        for (uint32_t i = 0u; i < len; ++i) {
            scores[i] = sd(rng) * 1.4426950408889634f;
            for (int d = 0; d < 4; ++d) vals[i * 4u + d] = vd(rng);
        }
        // Reference 1-token online softmax
        float m1 = -3.402823466e+38f, l1 = 0.0f, o1[4] = {};
        for (uint32_t i = 0u; i < len; ++i) {
            const float mn = std::fmax(m1, scores[i]);
            const float c = (l1 > 0.0f) ? std::exp2(m1 - mn) : 0.0f;
            const float p = std::exp2(scores[i] - mn);
            l1 = l1 * c + p;
            for (int d = 0; d < 4; ++d) o1[d] = o1[d] * c + p * vals[i * 4u + d];
            m1 = mn;
        }
        // 4-token FlashAttention-2 tile online softmax
        float m4 = -3.402823466e+38f, l4 = 0.0f, o4[4] = {};
        uint32_t i = 0u;
        for (; i + 4u <= len; i += 4u) {
            const float mn = std::fmax(m4, std::fmax(std::fmax(scores[i], scores[i + 1u]),
                                                     std::fmax(scores[i + 2u], scores[i + 3u])));
            const float c = (l4 > 0.0f) ? std::exp2(m4 - mn) : 0.0f;
            const float p0 = std::exp2(scores[i + 0u] - mn);
            const float p1 = std::exp2(scores[i + 1u] - mn);
            const float p2 = std::exp2(scores[i + 2u] - mn);
            const float p3 = std::exp2(scores[i + 3u] - mn);
            l4 = std::fma(l4, c, (p0 + p1) + (p2 + p3));
            for (int d = 0; d < 4; ++d) {
                o4[d] = std::fma(p3, vals[(i + 3u) * 4u + d],
                        std::fma(p2, vals[(i + 2u) * 4u + d],
                        std::fma(p1, vals[(i + 1u) * 4u + d],
                        std::fma(p0, vals[(i + 0u) * 4u + d], o4[d] * c))));
            }
            m4 = mn;
        }
        for (; i < len; ++i) {
            const float mn = std::fmax(m4, scores[i]);
            const float c = (l4 > 0.0f) ? std::exp2(m4 - mn) : 0.0f;
            const float p = std::exp2(scores[i] - mn);
            l4 = std::fma(l4, c, p);
            for (int d = 0; d < 4; ++d) o4[d] = std::fma(p, vals[i * 4u + d], o4[d] * c);
            m4 = mn;
        }
        for (int d = 0; d < 4; ++d) {
            max_o_diff = std::max(max_o_diff, std::fabs(double(o4[d] / l4) - double(o1[d] / l1)));
        }
        const double lse1 = double(m1) * 0.6931471805599453 + std::log(double(l1));
        const double lse4 = double(m4) * 0.6931471805599453 + std::log(double(l4));
        max_l_diff = std::max(max_l_diff, std::fabs(lse4 - lse1));
    }
    CHECK(max_o_diff < 1e-5);
    CHECK(max_l_diff < 1e-5);
    std::printf("  w111b 411,203-tok M=4 P1 #3 parity (lloyd2 LUT, cap=704, uint4 tie-order, 4-tok softmax): PASS (max_o=%.2e max_l=%.2e)\n",
                max_o_diff, max_l_diff);
}

void test_w112b_416k_m4_parity() {
    // 1. Exact bit-for-bit parity of pro7_lloyd2_fast 4-VALU constants vs pro7_lloyd2
    static constexpr float kLloyd2Ref[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
    for (uint32_t code = 0u; code < 4u; ++code) {
        const uint32_t mag = (((code ^ (code >> 1)) & 1u) != 0u) ? 0x3ee7d2c8u : 0x3fc1555du;
        const uint32_t sgn = ((code & 2u) ^ 2u) << 30;
        const float got = pro7_u32_to_f32(mag | sgn);
        CHECK(pro7_f32_to_u32(got) == pro7_f32_to_u32(kLloyd2Ref[code]));
        CHECK(pro7_f32_to_u32(got) == pro7_f32_to_u32(pro7_lloyd2(code)));
    }

    // 2. cap=960 LDS invariant (no bins[2048] inside tile.sel!)
    constexpr size_t kSelBytes = sizeof(uint32_t) * 4u * 960u * 2u + sizeof(uint32_t) * 7u;
    static_assert(kSelBytes <= 32768u - 1024u, "cap=960 tile.sel must fit comfortably under 32 KiB LDS");
    CHECK(kSelBytes == 30748u);

    // 3. Odd-stride (stride % 4 == 3, congruent to live max_tokens=6,201,031!) 416,186-tok M=4
    //    exact select parity: fused ghist[0] Pass 0, early unique_cut (p=0/1/2), cap=960 cache,
    //    dense >960 fallback, and 100% exact ascending tie order across ALL 4 rows!
    constexpr uint32_t kHot = 0u;
    constexpr uint32_t kPast = 416186u;
    constexpr uint32_t kM = 4u;
    constexpr uint32_t kTopK = 2048u;
    constexpr uint32_t kWaves = 60u;
    constexpr uint32_t kCap = 960u;
    // Stride % 4 == 3 forces rows m=1,2,3 to be 12/8/4-byte offset from 16B boundary!
    constexpr uint32_t kStride = kPast + 5u; // 416,191 % 4 == 3 (matches live max_tokens=6,201,031)
    static_assert((kStride & 3u) == 3u, "test stride must match live odd max_tokens mod 4");
    std::vector<uint32_t> arena(size_t{kM} * kStride, 0u);
    std::mt19937 krng(0x112B4161u);
    // Test 4 regimes:
    //   m=0: sparse needles + 70% ReLU zeros (bin=1024 in Pass 0!) -> unique_cut or cached
    //   m=1: 45,000 tokens in winning 11-bit bin -> kept in (704, 960] -> cap=960 cache HIT!
    //   m=2: 120,000 identical ties at cutoff -> dense >960 fallback + exact ascending tie order!
    //   m=3: unique single high cutoff score in Pass 0/1 -> unique_cut 1-pass scatter!
    for (uint32_t i = 0u; i < kPast + kM; ++i) {
        // m=0: ReLU zeros + positive tail
        if (i < kPast + 1u) {
            const uint32_t r = krng();
            float s = ((r % 10u) < 7u) ? 0.0f : (0.1f + float(r & 0xFFFFu) * 1.0e-3f);
            arena[0u * kStride + i] = pro7_score_key(s);
        }
        // m=1: ~46,240 tokens spread uniformly across ALL 60 waves (~770/wave in (704,960]!) sharing top-11 bits
        if (i < kPast + 2u) {
            float s = ((i % 9u) == 0u) ? (4.0f + float(krng() & 0x3FFFFu) * 1.0e-6f) : 0.0f;
            if ((i % 5000u) == 17u) s = 20.0f + float(i);
            arena[1u * kStride + i] = pro7_score_key(s);
        }
        // m=2: 120,000 exact ties at 2.5f + 500 higher + rest 0.0f -> dense >960 + ascending tie order!
        if (i < kPast + 3u) {
            float s = (i < 500u) ? (10.0f + float(i)) : ((i < 120500u) ? 2.5f : 0.0f);
            arena[2u * kStride + i] = pro7_score_key(s);
        }
        // m=3: 2047 tokens > 100.0f, 1 unique token at 50.0f, rest in [0..1) -> Pass-0 unique_cut!
        if (i < kPast + 4u) {
            float s = (i < 2047u) ? (100.0f + float(i) * 0.01f)
                    : ((i == 2047u) ? 50.0f : (float(krng() & 0xFFFu) * 1.0e-4f));
            arena[3u * kStride + i] = pro7_score_key(s);
        }
    }
    // Check alignment peel + fused ghist[0] + early unique_cut + exact ascending tie order
    for (uint32_t m = 0u; m < kM; ++m) {
        const uint32_t n = pro7_visible(kPast, kHot, m, true);
        const uint32_t k_eff = std::min(n, kTopK);
        const uint32_t* keys = arena.data() + size_t{m} * kStride;
        const uint32_t span = (n + kWaves - 1u) / kWaves;
        // Verify odd-stride peel_n aligns (keys + begin + peel_n) to 16B for EVERY wave!
        for (uint32_t w = 0u; w < kWaves; ++w) {
            const uint32_t begin = std::min(n, w * span);
            const uint32_t len = std::min(span, n - begin);
            const uint32_t ptr_mis = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(keys + begin) & 15u) >> 2);
            const uint32_t peel_n = std::min(len, (4u - ptr_mis) & 3u);
            if (len > peel_n) {
                CHECK((reinterpret_cast<uintptr_t>(keys + begin + peel_n) & 15u) == 0u);
            }
        }
        // Fused Pass-0 ghist[0]
        std::array<uint32_t, 2048> g0{};
        for (uint32_t i = 0u; i < n; ++i) ++g0[keys[i] >> 21];
        uint32_t prefix = 0u, mask = 0u, rank = k_eff;
        bool unique_cut = false, ran_p1 = false;
        {
            uint32_t run = 0u;
            for (int b = 2047; b >= 0; --b) {
                if (run + g0[b] >= rank) {
                    prefix = uint32_t(b) << 21;
                    rank -= run;
                    mask = 0xFFE00000u;
                    unique_cut = (g0[b] == 1u);
                    break;
                }
                run += g0[b];
            }
        }
        if (m == 3u) CHECK(unique_cut);
        std::vector<uint32_t> kept(kWaves, 0u);
        std::vector<std::vector<uint32_t>> ic(kWaves), kc(kWaves);
        if (!unique_cut) {
            ran_p1 = true;
            std::array<uint32_t, 2048> g1{};
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const uint32_t begin = std::min(n, w * span), len = std::min(span, n - begin);
                for (uint32_t i = 0u; i < len; ++i) {
                    const uint32_t key = keys[begin + i];
                    if (key >= prefix) {
                        if (kept[w] < kCap) { ic[w].push_back(begin + i); kc[w].push_back(key); }
                        ++kept[w];
                    }
                    if ((key & mask) == prefix) ++g1[(key >> 10) & 2047u];
                }
            }
            if (m == 1u) {
                bool saw_704_960 = false;
                for (uint32_t w = 0u; w < kWaves; ++w) if (kept[w] > 704u && kept[w] <= kCap) saw_704_960 = true;
                CHECK(saw_704_960);
            }
            if (m == 2u) {
                bool saw_overflow = false;
                for (uint32_t w = 0u; w < kWaves; ++w) if (kept[w] > kCap) saw_overflow = true;
                CHECK(saw_overflow);
            }
            uint32_t run = 0u;
            for (int b = 2047; b >= 0; --b) {
                if (run + g1[b] >= rank) {
                    prefix |= uint32_t(b) << 10;
                    rank -= run;
                    mask |= 2047u << 10;
                    unique_cut = (g1[b] == 1u);
                    break;
                }
                run += g1[b];
            }
        }
        if (!unique_cut) {
            std::array<uint32_t, 1024> g2{};
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const bool uc = kept[w] <= kCap;
                const uint32_t cnt = uc ? kept[w] : std::min(span, n - std::min(n, w * span));
                const uint32_t begin = std::min(n, w * span);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t key = uc ? kc[w][i] : keys[begin + i];
                    if ((key & mask) == prefix) ++g2[key & 1023u];
                }
            }
            uint32_t run = 0u;
            for (int b = 1023; b >= 0; --b) {
                if (run + g2[b] >= rank) {
                    prefix |= uint32_t(b);
                    rank -= run;
                    mask = 0xFFFFFFFFu;
                    unique_cut = (g2[b] == 1u);
                    break;
                }
                run += g2[b];
            }
        }
        std::vector<int32_t> ids(k_eff, -1);
        if (unique_cut) {
            uint32_t fast_cnt = 0u;
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const bool uc = ran_p1 && (kept[w] <= kCap);
                const uint32_t begin = std::min(n, w * span);
                const uint32_t cnt = uc ? kept[w] : std::min(span, n - begin);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t j = uc ? ic[w][i] : (begin + i);
                    const uint32_t km = (uc ? kc[w][i] : keys[j]) & mask;
                    if (km > prefix) ids[fast_cnt++] = int32_t(j);
                    else if (km == prefix) ids[k_eff - 1u] = int32_t(j);
                }
            }
            CHECK(fast_cnt == k_eff - 1u);
        } else {
            std::vector<uint32_t> wa(kWaves, 0u), ws(kWaves, 0u);
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const bool uc = ran_p1 && (kept[w] <= kCap);
                const uint32_t begin = std::min(n, w * span);
                const uint32_t cnt = uc ? kept[w] : std::min(span, n - begin);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t key = uc ? kc[w][i] : keys[begin + i];
                    if (key > prefix) ++wa[w];
                    else if (key == prefix) ++ws[w];
                }
            }
            uint32_t ab = 0u, sm = 0u;
            for (uint32_t w = 0u; w < kWaves; ++w) {
                const bool uc = ran_p1 && (kept[w] <= kCap);
                const uint32_t begin = std::min(n, w * span);
                const uint32_t cnt = uc ? kept[w] : std::min(span, n - begin);
                uint32_t a = ab, s = sm;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t j = uc ? ic[w][i] : (begin + i);
                    const uint32_t key = uc ? kc[w][i] : keys[j];
                    if (key > prefix) ids[a++] = int32_t(j);
                    else if (key == prefix && s < rank) ids[k_eff - rank + s++] = int32_t(j);
                }
                ab += wa[w]; sm += ws[w];
            }
        }
        // Verify exact Top-K set + ascending tie order against full reference!
        uint32_t gt = 0u;
        for (uint32_t t = 0u; t < n; ++t) if ((keys[t] & mask) > prefix) ++gt;
        if (unique_cut) {
            for (uint32_t i = 0u; i < gt; ++i) CHECK((keys[ids[i]] & mask) > prefix);
            CHECK((keys[ids[k_eff - 1u]] & mask) == prefix);
        } else {
            const uint32_t need_ties = k_eff - gt;
            uint32_t ti = 0u;
            for (uint32_t t = 0u; t < n && ti < need_ties; ++t) {
                if (keys[t] == prefix) {
                    CHECK(ids[gt + ti] == int32_t(t));
                    ++ti;
                }
            }
            CHECK(ti == need_ties);
        }
    }

    std::printf("  w112b 416,186-tok M=4 odd-stride parity (lloyd2 bits, cap=960, fused ghist0, unique_cut, tie-order): PASS\n");
}

} // namespace







// ============================================================================
// W114-A: 60-CTA x 4 x Wave64 CPU fiber emulator for the REAL gfx906 kernel.
//
// WHY: every earlier "parity" test in this file is a pure C++ re-implementation of the
// select algorithm. None compiled pro7_dsa_kernels_gfx906.cu, so none could see LDS union
// layouts, grid-barrier generation asymmetry, scatter ORDER, fast_cnt lifetimes or the actual
// scan/split bit patterns of the kernel (which is exactly how W112/W113 shipped). This
// emulator compiles the real kernel file for the host (PRO7_CPU_TEST) and executes it with
// 60 CTAs x 256 lane-fibers (ucontext) in deterministic lockstep: every wave intrinsic is a
// 64-lane rendezvous, __syncthreads a 256-lane rendezvous, the d_bar_cnt atomicAdd a 60-CTA
// rendezvous; an unreachable rendezvous is reported as a DEADLOCK with per-CTA state.
// Scope: sequentially consistent (L1/L2/K$ cache-coherence effects are out of scope by design).
// ============================================================================
#include <cstdlib>
#include <functional>
#include <string>
#include <csignal>
#include <execinfo.h>
#include <sanitizer/asan_interface.h>
#include <sys/mman.h>
#include <ucontext.h>

#ifndef PRO7_KERNEL_CU
#define PRO7_KERNEL_CU "pro7_dsa_kernels_gfx906.cu"
#endif
// PRO7_EMU_EXPECT: 0 = clean kernel (W114-A / 6d0bb2f), 1 = W113 (d89a409) Bug #2 signature,
//                  2 = W112 (0f405b5) barrier-asymmetry deadlock.
#ifndef PRO7_EMU_EXPECT
#define PRO7_EMU_EXPECT 0
#endif
// W112/W113 kernels expect ghist[0] pre-filled by their fused scan + a zeroed fast_cnt.
#if PRO7_EMU_EXPECT != 0
#define PRO7_EMU_FUSED_PASS0 1
#endif

// ------------------------------------------------------------------ HIP shim
#ifndef PRO7_CPU_TEST
#define PRO7_CPU_TEST 1
#endif
#define __device__
#define __host__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __constant__ static const
#define __launch_bounds__(...)

void pro7_emu_wave_sync();   // LDS tile write -> read rendezvous (64 lanes)
void pro7_emu_yield();       // cooperative barrier spin

struct dim3 { uint32_t x, y, z; };
extern dim3 threadIdx, blockIdx, blockDim, gridDim;
struct __attribute__((aligned(16))) uint4 { uint32_t x, y, z, w; };
struct __attribute__((aligned(16))) int4 { int32_t x, y, z, w; };
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };
struct __attribute__((aligned(8))) uint2 { uint32_t x, y; };
struct __attribute__((aligned(8))) int2 { int32_t x, y; };
struct __attribute__((aligned(8))) float2 { float x, y; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
inline int2 make_int2(int32_t x, int32_t y) { return {x, y}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
template <class T> constexpr T min(T a, T b) { return a < b ? a : b; }
template <class T> constexpr T max(T a, T b) { return a > b ? a : b; }
inline uint32_t __popc(uint32_t x) { return static_cast<uint32_t>(__builtin_popcount(x)); }
inline uint32_t __popcll(unsigned long long x) { return static_cast<uint32_t>(__builtin_popcountll(x)); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline int __clz(uint32_t x) { return x ? __builtin_clz(x) : 32; }
inline uint32_t __brev(uint32_t x) { return static_cast<uint32_t>(__builtin_bswap32(x)); }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4u); return u; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4u); return f; }
inline long long __double_as_longlong(double d) { long long v; std::memcpy(&v, &d, 8u); return v; }
inline double __longlong_as_double(long long v) { double d; std::memcpy(&d, &v, 8u); return d; }
inline void __threadfence() {}
inline bool isfinite(float f) { return std::isfinite(f); }
inline bool isinf(float f) { return std::isinf(f); }
inline bool isnan(float f) { return std::isnan(f); }
inline void __threadfence_system() {}
inline void __syncwarp() {}

enum class EmuPark { kRun = 0, kIntrinsic, kSync, kWaveSync, kBarrier, kYield, kDone };
struct EmuWave { uint64_t exch[64]; uint64_t res[64]; int src[64]; int parked; int kind; };
extern EmuWave* g_emu_waves;   // [cta * 4 + wave]
extern int g_emu_cta, g_emu_tid;
void pro7_emu_park_intrinsic();
void pro7_emu_park_sync();
inline void __syncthreads() { pro7_emu_park_sync(); }

template <class T> inline uint64_t emu_bits(T v) { uint64_t u = 0; std::memcpy(&u, &v, sizeof(T)); return u; }
template <class T> inline T emu_val(uint64_t u) { T v{}; std::memcpy(&v, &u, sizeof(T)); return v; }
template <class T> __attribute__((noinline)) T __shfl(T var, int src, int) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = emu_bits(var); w.src[lane] = src; w.kind = 1; pro7_emu_park_intrinsic();
    return emu_val<T>(w.res[lane]);
}
template <class T> __attribute__((noinline)) T __shfl_xor(T var, int lanemask, int) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = emu_bits(var); w.src[lane] = (lane ^ lanemask) & 63; w.kind = 1; pro7_emu_park_intrinsic();
    return emu_val<T>(w.res[lane]);
}
template <class T> __attribute__((noinline)) T __shfl_up(T var, unsigned delta, int) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = emu_bits(var); w.src[lane] = static_cast<int>(lane) - static_cast<int>(delta); w.kind = 2;
    pro7_emu_park_intrinsic();
    return emu_val<T>(w.res[lane]);
}
template <class T> __attribute__((noinline)) T __shfl_down(T var, unsigned delta, int) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = emu_bits(var); w.src[lane] = static_cast<int>(lane) + static_cast<int>(delta); w.kind = 3;
    pro7_emu_park_intrinsic();
    return emu_val<T>(w.res[lane]);
}
__attribute__((noinline)) inline unsigned long long __ballot(bool pred) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = pred ? 1u : 0u; w.kind = 4; pro7_emu_park_intrinsic();
    return w.res[lane];
}
__attribute__((noinline)) inline int __any(bool pred) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = pred ? 1u : 0u; w.kind = 5; pro7_emu_park_intrinsic();
    return static_cast<int>(w.res[lane]);
}
__attribute__((noinline)) inline int __all(bool pred) {
    EmuWave& w = g_emu_waves[g_emu_cta * 4 + (g_emu_tid >> 6)];
    const int lane = g_emu_tid & 63;
    w.exch[lane] = pred ? 1u : 0u; w.kind = 6; pro7_emu_park_intrinsic();
    return static_cast<int>(w.res[lane]);
}

extern uint32_t* g_emu_bar_cnt;
void pro7_emu_park_barrier();
template <class T> inline T atomicAdd(T* p, T v) {
    if constexpr (sizeof(T) == 4u && std::is_unsigned_v<T>) {
        if (p == g_emu_bar_cnt) { const T r = __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); pro7_emu_park_barrier(); return r; }
    }
    return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
template <class T> inline T atomicSub(T* p, T v) { return __atomic_fetch_sub(p, v, __ATOMIC_SEQ_CST); }
template <class T> inline T atomicMax(T* p, T v) { return __atomic_fetch_max(p, v, __ATOMIC_SEQ_CST); }
template <class T> inline T atomicMin(T* p, T v) { return __atomic_fetch_min(p, v, __ATOMIC_SEQ_CST); }
template <class T> inline T atomicAnd(T* p, T v) { return __atomic_fetch_and(p, v, __ATOMIC_SEQ_CST); }
template <class T> inline T atomicOr(T* p, T v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
template <class T> inline T atomicXor(T* p, T v) { return __atomic_fetch_xor(p, v, __ATOMIC_SEQ_CST); }
inline float atomicAdd(float* p, float v) {
    uint32_t old = __atomic_load_n(reinterpret_cast<uint32_t*>(p), __ATOMIC_SEQ_CST);
    for (;;) {
        const uint32_t nv = __float_as_uint(__uint_as_float(old) + v);
        uint32_t exp = old;
        if (__atomic_compare_exchange_n(reinterpret_cast<uint32_t*>(p), &exp, nv, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) break;
        old = exp;
    }
    return __uint_as_float(old);
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#include PRO7_KERNEL_CU
#pragma GCC diagnostic pop

dim3 threadIdx{0, 0, 0}, blockIdx{0, 0, 0}, blockDim{256, 1, 1}, gridDim{60, 1, 1};   // file scope (one object with the extern decls)
EmuWave g_wave_storage[60 * 4];
int g_emu_cta = 0, g_emu_tid = 0;              // file scope: shared with the shim intrinsics
EmuWave* g_emu_waves = g_wave_storage;
uint32_t* g_emu_bar_cnt = nullptr;

// ---------------------------------------------------------------- emulator
namespace pro7emu {
using hf::pro7_sidecar::Pro7SharedScratch;
constexpr int kCtas = 60, kTpC = 256, kStackBytes = 256 * 1024;
void* g_sched_stack = nullptr;
void* g_sched_fake = nullptr;
const void* g_old_bottom = nullptr; size_t g_old_size = 0;
uint64_t g_barrier_events = 0;

struct Fiber { void* sp; ucontext_t ctx; int cta, tid; EmuPark state; const void* site; void* stack; void* fake; bool entered; };
std::vector<Fiber> g_fibers;
Fiber* g_cur = nullptr;
int g_cta_sync_parked[kCtas];
int g_wave_sync_parked[kCtas * 4];
int g_barrier_parked;
std::atomic<bool> g_failed{false};
std::string g_fail_msg;
std::function<void(int)> g_body;       // per-CTA op sequence
void fiber_entry();

#if defined(__x86_64__) && defined(__linux__)
// Register-only SysV context switch (~20 ns): no signal mask, no ucontext syscall overhead.
alignas(16) void* g_sched_sp = nullptr;
// Register-only SysV context switch (~20 ns), defined in top-level asm so the compiler adds NO
// prologue/epilogue (an in-function `ret` would otherwise pop a prologue-saved rbp as return address).
extern "C" void emu_swap(void* save_sp, void* new_sp);
__asm__(
    ".text\n"
    ".globl emu_swap\n"
    ".type emu_swap, @function\n"
    "emu_swap:\n"
    "   push %rbp\n   push %rbx\n   push %r12\n   push %r13\n   push %r14\n   push %r15\n"
    "   mov  %rsp, (%rdi)\n"
    "   mov  %rsi, %rsp\n"
    "   pop  %r15\n   pop  %r14\n   pop  %r13\n   pop  %r12\n   pop  %rbx\n   pop  %rbp\n"
    "   ret\n"
    ".size emu_swap, .-emu_swap\n");
void fiber_init(Fiber& f) {
    // Stack grows down. From f.sp upward: [pad][r15][r14][r13][r12][rbx][rbp][ret=fiber_entry].
    // Return slot at top-16 (16-aligned) => after `ret` rsp == top-8 == 8 (mod 16), exactly the SysV
    // callee-entry alignment (as if `call` had pushed the return address); first push stays in the map.
    std::uintptr_t top = (reinterpret_cast<std::uintptr_t>(f.stack) + kStackBytes) & ~std::uintptr_t{15};
    std::uint64_t* fr = reinterpret_cast<std::uint64_t*>(top) - 10;   // fr[8] = top-16 = return slot
    for (int i = 0; i <= 7; ++i) fr[i] = 0ull;
    fr[8] = reinterpret_cast<std::uint64_t>(&fiber_entry);
    f.sp = fr + 2;   // emu_swap pops 6 regs then ret
}
void emu_to_fiber(Fiber& f) { emu_swap(&g_sched_sp, f.sp); }
void emu_to_sched() { emu_swap(&g_cur->sp, g_sched_sp); }
#else
ucontext_t g_sched;
void emu_swap_ctx(ucontext_t* a, ucontext_t* b) { swapcontext(a, b); }
void fiber_trampoline() { fiber_entry(); }
void fiber_init(Fiber& f) { getcontext(&f.ctx); f.ctx.uc_stack.ss_sp = f.stack; f.ctx.uc_stack.ss_size = kStackBytes; f.ctx.uc_link = &g_sched; makecontext(&f.ctx, fiber_trampoline, 0); }
void emu_to_fiber(Fiber& f) { emu_swap_ctx(&g_sched, &f.ctx); }
void emu_to_sched() { emu_swap_ctx(&g_cur->ctx, &g_sched); }
#endif

void asan_start(void** save, const void* bottom, size_t size) {
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
    __sanitizer_start_switch_fiber(save, bottom, size);
#else
    (void)save; (void)bottom; (void)size;
#endif
#else
    (void)save; (void)bottom; (void)size;
#endif
}
void asan_finish(void* fake) {
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
    __sanitizer_finish_switch_fiber(fake, &g_old_bottom, &g_old_size);
#else
    (void)fake;
#endif
#else
    (void)fake;
#endif
}
} // namespace pro7emu

namespace pro7emu {
void segv_handler(int sig, siginfo_t* si, void* ucv) {
    // Diagnostics only: report whether the fault is on a fiber stack or the scheduler stack.
    void* bt[48]; int n = backtrace(bt, 48);
    ucontext_t* uc = (ucontext_t*)ucv; void* rsp = (void*)uc->uc_mcontext.gregs[REG_RSP]; void* rip = (void*)uc->uc_mcontext.gregs[REG_RIP];
    const Fiber* inf = nullptr;
    for (const auto& f : g_fibers) if ((char*)rsp >= (char*)f.stack && (char*)rsp < (char*)f.stack + kStackBytes) inf = &f;
    std::fprintf(stderr, "SIGNAL %d addr=%p rip=%p rsp=%p on=%s cta=%d tid=%d | g_cur cta=%d tid=%d state=%d sp=%p stack=[%p,%p)\n", sig, si->si_addr, rip, rsp,
                 inf ? "FIBER" : "SCHED", inf ? inf->cta : -1, inf ? inf->tid : -1, g_cur ? g_cur->cta : -1, g_cur ? g_cur->tid : -1, g_cur ? (int)g_cur->state : -1,
                 g_cur ? g_cur->sp : nullptr, g_cur ? g_cur->stack : nullptr, g_cur ? (char*)g_cur->stack + kStackBytes : nullptr);
    backtrace_symbols_fd(bt, n, 2);
    _exit(99);
}
void fiber_entry() {
    if (!g_cur->entered) {
        g_cur->entered = true;
        struct sigaction sa{}; sa.sa_sigaction = segv_handler; sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, nullptr); sigaction(SIGBUS, &sa, nullptr);
    }
    asan_finish(g_cur->fake);
    const int cta = g_cur->cta;
    g_body(cta);
    g_cur->state = EmuPark::kDone;
    // switch back to the scheduler; this fiber is never resumed
    asan_start(&g_cur->fake, g_sched_stack, static_cast<size_t>(kStackBytes));
    emu_to_sched();
    std::abort();
}
void release_cta_sync(int cta) {
    for (int t = 0; t < kTpC; ++t) {
        Fiber& f = g_fibers[cta * kTpC + t];
        if (f.state == EmuPark::kSync) f.state = EmuPark::kRun;
    }
    g_cta_sync_parked[cta] = 0;
}
void release_barrier() {
    for (auto& f : g_fibers) if (f.state == EmuPark::kBarrier) f.state = EmuPark::kRun;
    g_barrier_parked = 0;
}
bool all_done() {
    for (const auto& f : g_fibers) if (f.state != EmuPark::kDone) return false;
    return true;
}
// Scheduler -> fiber (saves scheduler sp, resumes fiber). Returns once the fiber yielded.
void resume(Fiber& f) {
    threadIdx = {static_cast<uint32_t>(f.tid), 0, 0};
    blockIdx = {static_cast<uint32_t>(f.cta), 0, 0};
    g_emu_cta = f.cta; g_emu_tid = f.tid; g_cur = &f;
    asan_start(&g_sched_fake, f.stack, static_cast<size_t>(kStackBytes));
    emu_to_fiber(f);
    asan_finish(g_sched_fake);
}
// Fiber -> scheduler (any park kind).
void yield_to_sched() {
    asan_start(&g_cur->fake, g_sched_stack, static_cast<size_t>(kStackBytes));
    emu_to_sched();
    asan_finish(g_cur->fake);
}
bool emu_run() {
    for (int c = 0; c < kCtas; ++c) g_cta_sync_parked[c] = 0;
    for (int c = 0; c < kCtas * 4; ++c) g_wave_sync_parked[c] = 0;
    g_barrier_parked = 0; g_barrier_events = 0;
    for (auto& w : g_wave_storage) { w.parked = 0; w.kind = 0; }
    g_fibers.clear(); g_fibers.resize(kCtas * kTpC);
    for (auto& f : g_fibers) {
        f.cta = static_cast<int>(&f - g_fibers.data()) / kTpC;
        f.tid = static_cast<int>(&f - g_fibers.data()) % kTpC;
        f.stack = mmap(nullptr, kStackBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (f.stack == MAP_FAILED) { g_fail_msg = "mmap failed"; return false; }
        f.state = EmuPark::kRun; f.site = nullptr; f.fake = nullptr; f.sp = nullptr; f.entered = false;
        fiber_init(f);
    }
    uint64_t last_events = 0;
    while (!all_done()) {
        uint64_t events = g_barrier_events;
        for (auto& f : g_fibers) {
            if (f.state != EmuPark::kRun) continue;
            resume(f);
            events = g_barrier_events;
        }
        // Yielded fibers (barrier spin) become runnable again for the next round.
        for (auto& f : g_fibers) if (f.state == EmuPark::kYield) f.state = EmuPark::kRun;
        if (g_failed) break;
        if (events == last_events && !all_done()) {
            // No rendezvous was satisfied in a whole scheduler round -> deadlock.
            std::string msg = "DEADLOCK: no rendezvous satisfied in a full scheduler round (d_bar_cnt=" +
                              std::to_string(g_emu_bar_cnt ? *g_emu_bar_cnt : 0u) + "). Per-CTA parked lanes [sync/intrinsic/barrier/yield/done]:";
            for (int c = 0; c < kCtas && c < 16; ++c) {
                int s = 0, i = 0, b = 0, y = 0, d = 0;
                for (int t = 0; t < kTpC; ++t) {
                    switch (g_fibers[c * kTpC + t].state) {
                        case EmuPark::kSync: ++s; break;
                        case EmuPark::kIntrinsic: ++i; break;
                        case EmuPark::kBarrier: ++b; break;
                        case EmuPark::kYield: ++y; break;
                        case EmuPark::kDone: ++d; break;
                        default: break;
                    }
                }
                msg += " cta" + std::to_string(c) + "=" + std::to_string(s) + "/" + std::to_string(i) + "/" + std::to_string(b) + "/" + std::to_string(y) + "/" + std::to_string(d);
            }
            g_fail_msg = msg; g_failed = true; break;
        }
        last_events = events;
    }
    for (auto& f : g_fibers) if (f.stack && f.stack != MAP_FAILED) munmap(f.stack, kStackBytes);
    if (g_failed && g_fail_msg.empty()) g_fail_msg = "emulator failed";
    return !g_failed;
}
} // namespace pro7emu

void pro7_emu_park_intrinsic() {
    using namespace pro7emu;
    const int wi = g_emu_cta * 4 + (g_emu_tid >> 6);
    EmuWave& w = g_emu_waves[wi];
    g_cur->state = EmuPark::kIntrinsic;
    const void* site = __builtin_return_address(0);
    g_cur->site = site;
    w.parked++;
    if (w.parked == 64) {
        for (int l = 0; l < 64; ++l) {
            const Fiber& f = g_fibers[g_emu_cta * kTpC + (g_emu_tid >> 6) * 64 + l];
            if (f.state != EmuPark::kIntrinsic || f.site != site) {
                g_failed = true; g_fail_msg = "DIVERGENT wave intrinsic: lanes of one wave parked at different sites";
            }
        }
        switch (w.kind) {
            case 1:   // shfl / shfl_xor
                for (int l = 0; l < 64; ++l) w.res[l] = w.exch[w.src[l] & 63];
                break;
            case 2:   // shfl_up (out of range -> own value)
                for (int l = 0; l < 64; ++l) w.res[l] = (w.src[l] >= 0) ? w.exch[w.src[l]] : w.exch[l];
                break;
            case 3:   // shfl_down (out of range -> own value)
                for (int l = 0; l < 64; ++l) w.res[l] = (w.src[l] < 64) ? w.exch[w.src[l]] : w.exch[l];
                break;
            case 4: {   // ballot
                uint64_t m = 0;
                for (int l = 0; l < 64; ++l) m |= (w.exch[l] ? 1ull : 0ull) << l;
                for (int l = 0; l < 64; ++l) w.res[l] = m;
                break;
            }
            case 5: {   // any
                uint64_t o = 0;
                for (int l = 0; l < 64; ++l) o |= w.exch[l];
                for (int l = 0; l < 64; ++l) w.res[l] = (o != 0u) ? 1u : 0u;
                break;
            }
            case 6: {   // all
                uint64_t a = 1;
                for (int l = 0; l < 64; ++l) a &= w.exch[l];
                for (int l = 0; l < 64; ++l) w.res[l] = (a != 0u) ? 1u : 0u;
                break;
            }
            default:
                g_failed = true; g_fail_msg = "unknown intrinsic kind";
                break;
        }
        w.parked = 0; ++g_barrier_events;
        for (int l = 0; l < 64; ++l) {
            Fiber& f = g_fibers[g_emu_cta * kTpC + (g_emu_tid >> 6) * 64 + l];
            if (f.state == EmuPark::kIntrinsic) f.state = EmuPark::kRun;
        }
    }
    yield_to_sched();
}
void pro7_emu_park_sync() {
    using namespace pro7emu;
    g_cur->state = EmuPark::kSync;
    if (++g_cta_sync_parked[g_emu_cta] == kTpC) { release_cta_sync(g_emu_cta); ++g_barrier_events; }
    yield_to_sched();
}
void pro7_emu_wave_sync() {
    using namespace pro7emu;   // s_waitcnt lgkmcnt(0): per-WAVE LDS counter -> 64-lane rendezvous
    const int wi = g_emu_cta * 4 + (g_emu_tid >> 6);
    g_cur->state = EmuPark::kWaveSync;
    if (++g_wave_sync_parked[wi] == 64) {
        g_wave_sync_parked[wi] = 0; ++g_barrier_events;
        for (int l = 0; l < 64; ++l) {
            Fiber& f = g_fibers[g_emu_cta * kTpC + (g_emu_tid >> 6) * 64 + l];
            if (f.state == EmuPark::kWaveSync) f.state = EmuPark::kRun;
        }
    }
    yield_to_sched();
}
void pro7_emu_park_barrier() {
    using namespace pro7emu;
    g_cur->state = EmuPark::kBarrier;
    if (++g_barrier_parked == kCtas) { release_barrier(); ++g_barrier_events; }
    yield_to_sched();
}
void pro7_emu_yield() {
    using namespace pro7emu;
    g_cur->state = EmuPark::kYield;
    yield_to_sched();
}

// ------------------------------------------------------------------ test rig
namespace {
using namespace hf::pro7_sidecar;

struct EmuRig {
    Pro7DeviceState st{};
    uint32_t stride = 0;           // max_tokens (score stride)
    std::vector<uint32_t> bar_cnt, hist, scores, skv_hits, split_m_dummy;
    std::vector<float> split_m, split_l, split_o;
    std::vector<uint16_t> query;   // [M][16][256] Q  + [M][4][128] q_idx
    std::vector<float> wproj;      // [M][4]
    std::vector<uint8_t> idx_i4;   // [max_tokens][72]
    std::vector<uint8_t> k4v2;     // [max_tokens][240]
    std::vector<int32_t> ids;      // [kMaxDecodeM][kMaxTopK]
    std::vector<uint16_t> a_out;   // [M][16][256]
    std::vector<float> l_out;      // [M][16]
    std::vector<uint8_t> sh_raw;   // 60 x Pro7SharedScratch
    bool run_scan = true, run_select = true, run_mqa = true;
    uint32_t M = 1, past = 0, hot = 0, topk = 2048, flags = kPro7FlagEden | kPro7FlagCausal, layer = 0;
    bool causal = true;

    EmuRig(uint32_t max_tokens) : stride(max_tokens) {
        bar_cnt.assign(2, 0u); hist.assign(2u * kPro7GridCtas * kPro7RadixMaxBins + 1u, 0u);
        scores.assign(size_t{kMaxDecodeM} * stride, 0u); skv_hits.assign(1, 0u);
        split_m.assign(kPro7GridCtas * kQHeads, 0.f); split_l.assign(kPro7GridCtas * kQHeads, 0.f);
        split_o.assign(size_t{kPro7GridCtas} * kQHeads * kHeadDim, 0.f);
        query.assign(size_t{kMaxDecodeM} * (kQHeads * kHeadDim + kIdxHeads * kIdxDim), 0);
        wproj.assign(size_t{kMaxDecodeM} * kIdxHeads, 0.f);
        idx_i4.assign(size_t{stride} * 72u, 0u); k4v2.assign(size_t{stride} * 240u, 0u);
        ids.assign(size_t{kMaxDecodeM} * kMaxTopK, -1); a_out.assign(size_t{kMaxDecodeM} * kQHeads * kHeadDim, 0);
        l_out.assign(size_t{kMaxDecodeM} * kQHeads, 0.f);
        sh_raw.resize(size_t{kPro7GridCtas} * sizeof(Pro7SharedScratch) + 64u);
        st.d_bar_cnt = bar_cnt.data(); st.d_hist = hist.data(); st.d_scores = scores.data();
        st.d_topk_ids = ids.data(); st.d_split_m = split_m.data(); st.d_split_l = split_l.data();
        st.d_split_o = split_o.data(); st.d_query = query.data(); st.d_skv_hits = skv_hits.data();
        st.profile_decode = false;
        for (auto& lp : st.layers) { lp.k4v2 = k4v2.data(); lp.idx_i4 = idx_i4.data(); lp.max_tokens = stride; }
    }
    Pro7SharedScratch& sh(int cta) { return *reinterpret_cast<Pro7SharedScratch*>(sh_raw.data() + static_cast<size_t>(cta) * sizeof(Pro7SharedScratch)); }
    void fill_ctx() {
        std::fill(sh_raw.begin(), sh_raw.end(), 0u);
        for (int c = 0; c < 60; ++c) {
            Pro7SharedScratch& s = sh(c);
            s.ctx.st = &st; s.ctx.dual_k8v8 = 0u; s.ctx.local_gen = 0u; s.ctx.cur_num_slots = 1u; s.ctx.cur_slot_stride = stride;
            s.ctx.dsa_layer = layer; s.ctx.it_slot = 0u; s.ctx.it_tok_base = 0u; s.ctx.it_m = M; s.ctx.it_past = past;
            s.ctx.it_topk = topk; s.ctx.it_eff_topk = topk; s.ctx.it_flags = flags; s.ctx.it_aux = hot; s.ctx.it_use_stash = 0u;
            s.ctx.it_q_idx = query.data() + size_t{M} * kQHeads * kHeadDim;
            s.ctx.it_w_proj = wproj.data();
            s.ctx.it_a_out = a_out.data(); s.ctx.it_l_out = l_out.data();
#if defined(PRO7_EMU_FUSED_PASS0)
            s.ctx.it_hist_zeroed = 1u;  // W112/W113: emulate "dispatch zeroed d_hist" (rig zeroes below)
#endif
        }
        std::fill(bar_cnt.begin(), bar_cnt.end(), 0u);
        std::fill(hist.begin(), hist.end(), 0u);
        std::fill(skv_hits.begin(), skv_hits.end(), 0u);
        g_emu_bar_cnt = bar_cnt.data();
    }
    bool run(const char* tag) {
        pro7emu::g_sched_stack = mmap(nullptr, pro7emu::kStackBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        pro7emu::g_sched_fake = nullptr;
        pro7emu::g_body = [&](int cta) {
            Pro7SharedScratch& s = sh(cta);
            if (run_scan) hf::pro7_sidecar::pro7_op_dsa_scan(s);
            if (run_select) hf::pro7_sidecar::pro7_op_dsa_select(s);
            if (run_mqa) hf::pro7_sidecar::pro7_op_dsa_mqa_combine(s);
        };
        pro7emu::g_failed = false; pro7emu::g_fail_msg.clear();
        const bool ok = pro7emu::emu_run();
        munmap(pro7emu::g_sched_stack, pro7emu::kStackBytes);
        if (!ok) std::printf("    [emu:%s] %s\n", tag, pro7emu::g_fail_msg.c_str());
        return ok;
    }
};

// --------------------------------------------------------------- references
// 6d0bb2f scan math, re-derived independently on the host from the Q8/even-odd layouts.
void ref_scan_keys(const EmuRig& r, std::vector<std::vector<uint32_t>>& keys) {
    const uint32_t M = r.M, past = r.past, hot = r.hot; const bool causal = r.causal;
    const uint16_t* qi = r.query.data() + size_t{M} * kQHeads * kHeadDim;   // q_idx fp16 [M][4][128]
    std::vector<int8_t> q8(size_t{M} * kIdxHeads * kIdxDim);
    std::vector<float> qsc(size_t{M} * kIdxHeads * 4u);
    for (uint32_t grp = 0; grp < M * kIdxHeads * 4u; ++grp) {
        const uint32_t base = grp * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) amax = fmaxf(amax, fabsf(pro7_fp16_to_f32(qi[base + i])));
        const float q_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
        qsc[grp] = q_sc * 0.5f;
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t d0 = base + p * 8u;
            for (uint32_t j = 0; j < 4u; ++j) {
                int32_t q0 = static_cast<int32_t>(rintf(pro7_fp16_to_f32(qi[d0 + j * 2u + 0u]) * inv_sc));
                int32_t q1 = static_cast<int32_t>(rintf(pro7_fp16_to_f32(qi[d0 + j * 2u + 1u]) * inv_sc));
                q0 = (q0 > 127) ? 127 : ((q0 < -127) ? -127 : q0);
                q1 = (q1 > 127) ? 127 : ((q1 < -127) ? -127 : q1);
                q8[d0 + j] = static_cast<int8_t>(q0);       // even dims of chunk p
                q8[d0 + 4u + j] = static_cast<int8_t>(q1);   // odd dims of chunk p
            }
        }
    }
    keys.assign(M, {});
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t n = pro7_visible(past, hot, m, causal);
        keys[m].assign(n, 0u);
        for (uint32_t j = 0; j < n; ++j) {
            const uint8_t* row72 = r.idx_i4.data() + size_t{hot + j} * 72u;
            const uint2* row_u2 = reinterpret_cast<const uint2*>(row72);
            const uint2 sc_u2 = row_u2[8];
            const float gs[4] = {pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.x & 0xFFFFu)),
                                 pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.x >> 16)),
                                 pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.y & 0xFFFFu)),
                                 pro7_fp16_to_f32(static_cast<uint16_t>(sc_u2.y >> 16))};
            float total = 0.0f;
            for (uint32_t h = 0; h < kIdxHeads; ++h) {
                float hd = 0.0f;
                for (uint32_t g = 0; g < 4u; ++g) {
                    const int32_t ke[4] = {pro7_expand_i4_even(row_u2[g * 2u + 0u].x), pro7_expand_i4_odd(row_u2[g * 2u + 0u].x),
                                           pro7_expand_i4_even(row_u2[g * 2u + 0u].y), pro7_expand_i4_odd(row_u2[g * 2u + 0u].y)};
                    const int32_t k2e = pro7_expand_i4_even(row_u2[g * 2u + 1u].x), k2o = pro7_expand_i4_odd(row_u2[g * 2u + 1u].x);
                    const int32_t k3e = pro7_expand_i4_even(row_u2[g * 2u + 1u].y), k3o = pro7_expand_i4_odd(row_u2[g * 2u + 1u].y);
                    const int8_t* qm = q8.data() + (m * kIdxHeads + h) * kIdxDim + g * 32u;
                    const int32_t* qh = reinterpret_cast<const int32_t*>(qm);
                    int32_t acc = pro7_sdot4(qh[0], ke[0], 0);
                    acc = pro7_sdot4(qh[1], ke[1], acc);
                    acc = pro7_sdot4(qh[2], ke[2], acc);
                    acc = pro7_sdot4(qh[3], ke[3], acc);
                    acc = pro7_sdot4(qh[4], k2e, acc);
                    acc = pro7_sdot4(qh[5], k2o, acc);
                    acc = pro7_sdot4(qh[6], k3e, acc);
                    acc = pro7_sdot4(qh[7], k3o, acc);
                    hd = fmaf(static_cast<float>(acc), gs[g] * qsc[(m * kIdxHeads + h) * 4u + g], hd);
                }
                total = fmaf(r.wproj[m * kIdxHeads + h], fmaxf(0.0f, hd), total);
            }
            keys[m][j] = pro7_score_key(total);
        }
    }
}

// 6d0bb2f Top-K semantics: ids = [all keys > cutoff key, ascending token index] ++
// [keys == cutoff key, first (k_eff - #greater) in ascending index]. Deterministic, no atomics.
std::vector<int32_t> ref_topk(const std::vector<uint32_t>& keys, uint32_t k, uint32_t hot) {
    const uint32_t n = static_cast<uint32_t>(keys.size());
    const uint32_t k_eff = std::min(n, k);
    std::vector<uint32_t> sorted(keys);
    std::sort(sorted.begin(), sorted.end(), std::greater<uint32_t>());
    if (!k_eff) return {};
    const uint32_t cutoff = sorted[k_eff - 1u];
    std::vector<int32_t> out; out.reserve(k_eff);
    uint32_t greater = 0u;
    for (uint32_t i = 0; i < n && out.size() < k_eff; ++i) if (keys[i] > cutoff) { out.push_back(static_cast<int32_t>(hot + i)); ++greater; }
    const uint32_t need_ties = k_eff - greater;
    uint32_t ties = 0u;
    for (uint32_t i = 0; i < n && ties < need_ties; ++i) if (keys[i] == cutoff) { out.push_back(static_cast<int32_t>(hot + i)); ++ties; }
    return out;
}

struct IdCompare { uint32_t set_mismatch = 0u, order_violations = 0u; };
IdCompare compare_ids(const int32_t* got, const std::vector<int32_t>& ref) {
    IdCompare c;
    std::vector<int32_t> a(got, got + ref.size()), b = ref;
    std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
    c.set_mismatch = static_cast<uint32_t>(a != b);
    uint32_t asc = 0u;   // descending steps in the kernel's "greater" prefix = ascending-order violations
    for (size_t i = 1; i < ref.size(); ++i) if (got[i] < got[i - 1]) ++asc;
    c.order_violations = static_cast<uint32_t>(memcmp(got, ref.data(), ref.size() * sizeof(int32_t)) != 0) ? (asc ? asc : 1u) : 0u;
    return c;
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

void fill_random(EmuRig& r, uint32_t n_tok, std::mt19937& rng) {
    std::uniform_real_distribution<float> scales(1.0e-3f, 2.0e-2f), w(-1.5f, 1.5f);
    auto rnd_fp16 = [&](float lo, float hi) { std::uniform_real_distribution<float> d(lo, hi); return pro7_f32_to_fp16(d(rng)); };
    for (uint32_t t = 0; t < std::min(n_tok + 16u, r.stride); ++t) {
        uint8_t* row = r.idx_i4.data() + size_t{t} * 72u;
        for (uint32_t g = 0; g < 4u; ++g) {
            for (uint32_t b = 0; b < 16u; ++b) row[g * 16u + b] = static_cast<uint8_t>(rng() & 0xFFu);
            const uint16_t h = pro7_f32_to_fp16(scales(rng));
            row[64 + g * 2u] = static_cast<uint8_t>(h & 0xFFu); row[65 + g * 2u] = static_cast<uint8_t>(h >> 8);
        }
        uint8_t* kv = r.k4v2.data() + size_t{t} * 240u;
        for (uint32_t b = 0; b < 192u; ++b) kv[b] = static_cast<uint8_t>(rng() & 0xFFu);
        const uint16_t ks = pro7_f32_to_fp16(scales(rng)), vs = pro7_f32_to_fp16(scales(rng));
        kv[192] = static_cast<uint8_t>(ks & 0xFFu); kv[193] = static_cast<uint8_t>(ks >> 8);
        kv[208] = static_cast<uint8_t>(vs & 0xFFu); kv[209] = static_cast<uint8_t>(vs >> 8);
        for (uint32_t b = 210; b < 240u; ++b) kv[b] = 0u;
    }
    const uint32_t M = r.M;
    for (size_t i = 0; i < r.query.size(); ++i) r.query[i] = rnd_fp16(-1.0f, 1.0f);
    for (uint32_t m = 0; m < M; ++m) for (uint32_t h = 0; h < kIdxHeads; ++h) r.wproj[m * kIdxHeads + h] = w(rng);
}

// Four tokens per CTA force the EDEN sum16 path. Match c647693's per-key
// rounding and Wave64 addition order independently for every split output.
[[maybe_unused]] void test_w115b_split_parity() {
    constexpr uint32_t n = 4 * kPro7GridCtas;
    EmuRig r(n + 1);
    r.run_scan = r.run_select = false;
    r.past = r.topk = n;
    std::mt19937 rng(11502);
    fill_random(r, n, rng);
    for (uint32_t t = 0; t < n; ++t) r.ids[t] = t;
    r.fill_ctx();
    CHECK(r.run("split"));
    uint32_t bad = 0;
    auto compare = [&](float got, float ref) { bad += pro7_f32_to_u32(got) != pro7_f32_to_u32(ref); };
    auto scale = [](const uint8_t* p) { return pro7_fp16_to_f32(p[0] | (p[1] << 8)); };
    for (uint32_t h = 0; h < kQHeads; ++h) {
        std::array<float, 256> q;
        for (uint32_t d = 0; d < kHeadDim; ++d)
            q[d] = pro7_fp16_to_f32(r.query[h * kHeadDim + d]) * (1.4426950408889634f / 16.f)
                 * pro7_rademacher_sign(r.layer, kEdenRoleKey, d);
        fwht256(q);
        for (uint32_t s = 0; s < kPro7GridCtas; ++s) {
            const uint32_t slot = s * kQHeads + h;
            float dot[4], v[4][256];
            for (int u = 0; u < 4; ++u) {
                const auto* row = r.k4v2.data() + (4 * s + u) * kK4V2RowBytes;
                float lanes[64] = {};
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    const float k = pro7_lloyd4((row[d/2] >> (4*(d%2))) & 15) * scale(row + 192);
                    lanes[d/4] = std::fma(q[d], k, lanes[d/4]);
                    v[u][d] = pro7_lloyd2((row[128 + d/4] >> (2*(d%4))) & 3) * scale(row + 208);
                }
                for (int stride = 32; stride; stride /= 2)
                    for (int i = 0; i < stride; ++i) lanes[i] += lanes[i + stride];
                dot[u] = lanes[0];
            }
            const float m = *std::max_element(dot, dot + 4);
            compare(r.split_m[slot], m * 0.6931471805599453f);
            float o[256] = {}, p[4];
            for (int u = 0; u < 4; ++u) {
                p[u] = exp2f(dot[u] - m);
                for (uint32_t d = 0; d < kHeadDim; ++d) o[d] = std::fma(p[u], v[u][d], o[d]);
            }
            compare(r.split_l[slot], (p[0] + p[1]) + (p[2] + p[3]));
            for (uint32_t d = 0; d < kHeadDim; ++d) compare(r.split_o[slot * kHeadDim + d], o[d]);
        }
    }
    std::printf("  w115b EDEN split m/l/o bit_mismatch=%u\n", bad);
    CHECK(bad == 0);
}

uint32_t env_u32(const char* name, uint32_t dflt) { const char* v = std::getenv(name); return (v && *v) ? static_cast<uint32_t>(std::strtoul(v, nullptr, 10)) : dflt; }

// ------------------------------------------------- (A) crafted-key select: order + symmetry
// Drives pro7_op_dsa_select on the REAL kernel with adversarial key distributions for M = 1..4
// (unique cutoff at pass 0/1/2, 120K exact ties -> dense fallback, cap 960/961 boundary, ReLU-zero
// plateau, all-equal, k_eff == n, descending ramp) at odd stride = n + 5 (rows 1..3 misaligned).
void test_w114a_fiber_select_symmetry() {
    constexpr uint32_t kPast = 150'003u, kTopK = 2048u, kHot = 0u;
    uint32_t total_set = 0u, total_order = 0u, runs = 0u, deadlocks = 0u;
    for (uint32_t M = 1u; M <= 4u; ++M) {
        const uint32_t stride = kPast + 5u;
        EmuRig r(stride);
        r.M = M; r.past = kPast; r.hot = kHot; r.topk = kTopK; r.causal = true; r.flags = kPro7FlagEden | kPro7FlagCausal;
        r.run_scan = false; r.run_mqa = false;
        std::mt19937 rng(0x57114Au + M);
        std::vector<std::vector<uint32_t>> keys(M);
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t n = pro7_visible(kPast, kHot, m, true);
            keys[m].resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                float s = 0.0f;
                switch ((m + 0u) % 4u) {
                    case 0u:   // ReLU zeros + tail
                        s = ((rng() % 10u) < 7u) ? 0.0f : (0.1f + float(rng() & 0xFFFFu) * 1.0e-3f);
                        break;
                    case 1u:   // ~17K tokens in the winning 11-bit bin (cap region)
                        s = ((i % 9u) == 0u) ? (4.0f + float(rng() & 0x3FFFFu) * 1.0e-6f) : 0.0f;
                        if ((i % 5000u) == 17u) s = 20.0f + float(i);
                        break;
                    case 2u:   // 120K exact ties at 2.5 -> dense fallback
                        s = (i < 500u) ? (10.0f + float(i)) : ((i < 120500u) ? 2.5f : 0.0f);
                        break;
                    case 3u:   // unique cutoff (bucket_freq == 1 at pass 0)
                        s = (i < 2047u) ? (100.0f + float(i) * 0.01f)
                                        : ((i == 2047u) ? 50.0f : float(rng() & 0xFFFu) * 1.0e-4f);
                        break;
                    default: break;
                }
                keys[m][i] = pro7_score_key(s);
            }
            // Extra regimes layered on every row at disjoint token ranges (k_eff < 2047 keeps them out of the top):
            if (n > 20000u) {
                for (uint32_t i = 10000u; i < 11000u; ++i) keys[m][i] = pro7_score_key(3.0f);   // 1,000 ties at 3.0
            }
            if (m == 0u) {  // descending ramp of 961 (> cap) distinct keys in the top bucket
                for (uint32_t i = 0; i < 961u && i < n; ++i) keys[m][i] = pro7_score_key(500.0f + float(2000u - i));
            }
        }
        r.fill_ctx();
        std::fill(r.scores.begin(), r.scores.end(), 0u);
        for (uint32_t m = 0; m < M; ++m) for (uint32_t j = 0; j < keys[m].size(); ++j) r.scores[size_t{m} * stride + j] = keys[m][j];
        std::fill(r.ids.begin(), r.ids.end(), -1);
#if defined(PRO7_EMU_FUSED_PASS0)
        for (uint32_t m = 0; m < M; ++m) for (uint32_t j = 0; j < keys[m].size(); ++j) ++r.hist[m * kPro7RadixMaxBins + (keys[m][j] >> 21)];
#endif
        const bool ok = r.run("select-crafted");
        ++runs; if (!ok) ++deadlocks;
        for (uint32_t m = 0; m < M; ++m) {
            const auto ref = ref_topk(keys[m], kTopK, kHot);
            const IdCompare c = compare_ids(r.ids.data() + size_t{m} * kMaxTopK, ref);
            total_set += c.set_mismatch; total_order += c.order_violations;
            if ((c.set_mismatch || c.order_violations) && std::getenv("PRO7_EMU_DEBUG")) {
                for (size_t i = 0; i < ref.size(); ++i) if (r.ids[size_t{m} * kMaxTopK + i] != ref[i]) {
                    std::printf("    [dbg M=%u m=%u] first diff at %zu: got=%d ref=%d\n", M, m, i, r.ids[size_t{m} * kMaxTopK + i], ref[i]);
                    break;
                }
            }
        }
    }
    // All-equal and k_eff == n edge regimes (M = 3, past = 777, topk = 4096 -> avail <= topk handled by scan; here topk < avail)
    {
        constexpr uint32_t kP = 4094u;   // avail = 4097 > topk = 4096 -> select runs; rows 0,1 have k_eff == n
        const uint32_t stride = kP + 5u; EmuRig r(stride);
        r.M = 3u; r.past = kP; r.hot = 0u; r.topk = 4096u; r.run_scan = false; r.run_mqa = false;
        r.fill_ctx(); std::fill(r.scores.begin(), r.scores.end(), pro7_score_key(1.25f));
        std::vector<std::vector<uint32_t>> keys(3u);
        for (uint32_t m = 0; m < 3u; ++m) { keys[m].assign(pro7_visible(kP, 0u, m, true), pro7_score_key(1.25f));
            if (m == 1u) for (uint32_t i = 0; i < keys[m].size(); ++i) keys[m][i] = pro7_score_key(float(static_cast<int>(i % 7u) - 3)); }
        std::fill(r.ids.begin(), r.ids.end(), -1);
        for (uint32_t m = 0; m < 3u; ++m) for (uint32_t j = 0; j < keys[m].size(); ++j) r.scores[size_t{m} * stride + j] = keys[m][j];
#if defined(PRO7_EMU_FUSED_PASS0)
        for (uint32_t m = 0; m < 3u; ++m) for (auto k : keys[m]) ++r.hist[m * kPro7RadixMaxBins + (k >> 21)];
#endif
        const bool ok = r.run("select-k==n"); ++runs; if (!ok) ++deadlocks;
        for (uint32_t m = 0; m < 3u; ++m) {
            const auto ref = ref_topk(keys[m], 4096u, 0u);
            const IdCompare c = compare_ids(r.ids.data() + size_t{m} * kMaxTopK, ref);
            total_set += c.set_mismatch; total_order += c.order_violations;
        }
    }
    std::printf("  w114a fiber select (60 CTA, crafted keys, M=1..4 + k_eff==n): runs=%u deadlocks=%u set_mismatch=%u order_violations=%u\n",
                runs, deadlocks, total_set, total_order);
#if PRO7_EMU_EXPECT == 0
    CHECK(deadlocks == 0u); CHECK(total_set == 0u); CHECK(total_order == 0u);
#elif PRO7_EMU_EXPECT == 1
    CHECK(deadlocks == 0u);                 // W113-B catch-up loop is symmetric (no deadlock) ...
    CHECK(total_set == 0u);                 // ... and the Top-K SET is exact ...
    CHECK(total_order > 0u);                // ... but unique_cut's atomicAdd scatter breaks ascending order (Bug #2)
    std::printf("  [W113 d89a409 Bug #2 REPRODUCED] unique_cut scatter: %u ascending-order violations vs 6d0bb2f reference\n", total_order);
#elif PRO7_EMU_EXPECT == 2
    CHECK(deadlocks > 0u);
    std::printf("  [W112 0f405b5 Bug #2 REPRODUCED] grid-barrier asymmetry deadlock: %u/%u runs deadlocked\n", deadlocks, runs);
#endif
}

// ---------------------------------------------- (B) full pipeline parity: scan -> select -> MQA
void test_w114a_fiber_pipeline_parity() {
    const uint32_t past_default = env_u32("PRO7_EMU_PAST", 48'643u);
    const bool full = env_u32("PRO7_EMU_FULL", 0u) != 0u;
    uint32_t score_bits_bad = 0u, set_bad = 0u, order_bad = 0u, nan_out = 0u, deadlocks = 0u, runs = 0u, n_keys = 0u;
    const char* dump_path = std::getenv("PRO7_EMU_DUMP");
    FILE* dump = dump_path ? std::fopen(dump_path, "a") : nullptr;
    struct Case { uint32_t M, past, layer; };
    std::vector<Case> cases;
    std::vector<bool> mqa;   // MQA split+combine emulation costs ~1,000x more wave intrinsics per key than select
    // Default matrix: scan+select on every layer x M at `past`; MQA on layers {0,7} x M {1,4}.
    for (uint32_t layer = 0; layer < kDsaLayers; ++layer)
        for (uint32_t M = 1u; M <= 4u; ++M) { cases.push_back({M, past_default, layer}); mqa.push_back((layer == 0u || layer == 7u) && (M == 1u || M == 4u)); }
    if (full) {   // live sizes past = 419,403..419,556 with the 64-aligned HOT=131,072 prefix
        for (uint32_t M = 1u; M <= 4u; ++M) { cases.push_back({M, 419'403u + M, (M * 2u + 1u) % kDsaLayers}); mqa.push_back(M == 4u || M == 2u); }
        cases.push_back({4u, 419'556u, 7u}); mqa.push_back(true);
    }
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        const uint32_t hot = (c.past > 300'000u) ? 131'072u : 0u;   // 64-aligned HOT prefix like the live engine
        const uint32_t stride = c.past + 5u;                        // odd max_tokens congruent to 6,201,031 mod 4
        EmuRig r(stride);
        r.M = c.M; r.past = c.past; r.hot = hot; r.topk = 2048u; r.causal = true; r.layer = c.layer;
        r.flags = kPro7FlagEden | kPro7FlagCausal | (hot ? kPro7FlagHotPrefix : 0u);
        r.run_mqa = mqa[ci];
        std::mt19937 rng(0xBEEF ^ (c.M * 131u) ^ c.past ^ (c.layer * 7919u));
        fill_random(r, c.past + c.M, rng);
        r.fill_ctx();
        const bool ok = r.run("pipeline"); ++runs; if (!ok) ++deadlocks;
        std::vector<std::vector<uint32_t>> keys;
        ref_scan_keys(r, keys);
        for (uint32_t m = 0; m < c.M; ++m) {
            const uint32_t n = pro7_visible(c.past, hot, m, true);
            for (uint32_t j = 0; j < n; ++j) {
                ++n_keys;
                if (r.scores[size_t{m} * stride + j] != keys[m][j]) ++score_bits_bad;
            }
            const auto ref = ref_topk(keys[m], 2048u, hot);
            if (ref.size() == static_cast<size_t>(std::min(n, 2048u))) {
                const IdCompare cmp = compare_ids(r.ids.data() + size_t{m} * kMaxTopK, ref);
                set_bad += cmp.set_mismatch; order_bad += cmp.order_violations;
            }
            for (uint32_t h = 0; h < kQHeads; ++h) {
                if (!std::isfinite(r.l_out[size_t{m} * kQHeads + h])) ++nan_out;
                for (uint32_t d = 0; d < kHeadDim; ++d) { const uint16_t v = r.a_out[(size_t{m} * kQHeads + h) * kHeadDim + d]; if ((v & 0x7C00u) == 0x7C00u) ++nan_out; }
            }
        }
        if (dump) {
            uint64_t hs = fnv1a(r.scores.data(), size_t{c.M} * stride * 4u);
            uint64_t hi = fnv1a(r.ids.data(), size_t{c.M} * kMaxTopK * 4u);
            uint64_t ha = fnv1a(r.a_out.data(), r.a_out.size() * 2u), hl = fnv1a(r.l_out.data(), r.l_out.size() * 4u);
            std::fprintf(dump, "layer=%u M=%u past=%u hot=%u mqa=%u scores=%016llx ids=%016llx attn=%016llx lse=%016llx\n",
                         c.layer, c.M, c.past, hot, r.run_mqa ? 1u : 0u, (unsigned long long)hs, (unsigned long long)hi, (unsigned long long)ha, (unsigned long long)hl);
        }
    }
    if (dump) std::fclose(dump);
    std::printf("  w114a fiber pipeline (scan->select->MQA, 60 CTA): runs=%u deadlocks=%u keys=%u score_bit_mismatch=%u set_mismatch=%u order_violations=%u nonfinite_out=%u%s\n",
                runs, deadlocks, n_keys, score_bits_bad, set_bad, order_bad, nan_out, full ? " [FULL 419K]" : "");
#if PRO7_EMU_EXPECT == 0
    CHECK(deadlocks == 0u); CHECK(score_bits_bad == 0u); CHECK(set_bad == 0u); CHECK(order_bad == 0u); CHECK(nan_out == 0u);
#elif PRO7_EMU_EXPECT == 1
    CHECK(deadlocks == 0u); CHECK(score_bits_bad == 0u);   // W112 scan IS bit-exact vs 6d0bb2f (forensics: the scan math was never the bug)
    CHECK(set_bad == 0u);
    std::printf("  [W113 d89a409] pipeline order_violations=%u (attn digest differs vs 6d0bb2f via split ks-factoring: see dump diff)\n", order_bad);
#elif PRO7_EMU_EXPECT == 2
    CHECK(deadlocks > 0u);
#endif
}
void test_w143d_m12_single_pass_parity() {
    static_assert(kMaxDecodeM == 12u);
    static_assert(kShmAbiVer == 2u);
    static_assert(sizeof(Pro7SharedScratch) <= 32768u);

    uint32_t runs = 0, deadlocks = 0, score_bits_bad = 0, set_bad = 0, order_bad = 0, nan_out = 0;
    const uint32_t stride = 16640u;
    const uint32_t ms[] = {1u, 8u, 9u, 12u};
    const uint32_t topks[] = {512u, 2048u, 4096u};
    for (uint32_t M : ms) {
        CHECK(((M + kMaxDecodeM - 1u) / kMaxDecodeM) == 1u);
        for (uint32_t topk : topks) {
            EmuRig r(stride);
            r.M = M; r.past = 4501u; r.hot = 128u; r.topk = topk; r.causal = true; r.layer = 3u;
            r.flags = kPro7FlagEden | kPro7FlagCausal | kPro7FlagHotPrefix;
            r.run_mqa = (topk == 512u || topk == 2048u);
            std::mt19937 rng(0x143D00u ^ (M * 97u) ^ topk);
            fill_random(r, r.past + r.M, rng);
            r.fill_ctx();
            const bool ok = r.run("pipeline"); ++runs; if (!ok) ++deadlocks;
            std::vector<std::vector<uint32_t>> keys;
            ref_scan_keys(r, keys);
            for (uint32_t m = 0; m < M; ++m) {
                const uint32_t n = pro7_visible(r.past, r.hot, m, true);
                for (uint32_t j = 0; j < n; ++j) {
                    if (r.scores[size_t{m} * stride + j] != keys[m][j]) ++score_bits_bad;
                }
                const auto ref = ref_topk(keys[m], topk, r.hot);
                if (ref.size() == static_cast<size_t>(std::min(n, topk))) {
                    const IdCompare cmp = compare_ids(r.ids.data() + size_t{m} * kMaxTopK, ref);
                    set_bad += cmp.set_mismatch; order_bad += cmp.order_violations;
                }
                if (r.run_mqa) {
                    for (uint32_t h = 0; h < kQHeads; ++h) {
                        if (!std::isfinite(r.l_out[size_t{m} * kQHeads + h])) ++nan_out;
                        for (uint32_t d = 0; d < kHeadDim; ++d) {
                            const uint16_t v = r.a_out[(size_t{m} * kQHeads + h) * kHeadDim + d];
                            if ((v & 0x7C00u) == 0x7C00u) ++nan_out;
                        }
                    }
                }
            }
        }
    }
    // M=12 Box64 (past=16512 >= 16384) for both Q8 (!use_q12, reads global q_idx) and Q12 (uses LDS q_idx_fp16).
    for (uint32_t use_q12 : {0u, 1u}) {
        EmuRig r(stride);
        r.M = 12u; r.past = 16512u; r.hot = 64u; r.topk = 512u; r.causal = true; r.layer = 5u;
        r.flags = kPro7FlagEden | kPro7FlagCausal | kPro7FlagHotPrefix | kPro7FlagBox64 |
                  (use_q12 ? kPro7FlagQ12Udot8 : 0u);
        r.run_mqa = true;
        std::mt19937 rng(0xB6412u ^ use_q12);
        fill_random(r, r.past + r.M, rng);
        r.fill_ctx();
        const bool ok = r.run("pipeline"); ++runs; if (!ok) ++deadlocks;
        for (uint32_t m = 0; m < 12u; ++m) {
            for (uint32_t h = 0; h < kQHeads; ++h) {
                if (!std::isfinite(r.l_out[size_t{m} * kQHeads + h])) ++nan_out;
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    const uint16_t v = r.a_out[(size_t{m} * kQHeads + h) * kHeadDim + d];
                    if ((v & 0x7C00u) == 0x7C00u) ++nan_out;
                }
            }
        }
    }
    std::printf("  w143d M=1/8/9/12 single-pass + M=12 Box64(Q8+Q12): runs=%u deadlocks=%u score_bit_mismatch=%u set_mismatch=%u order_violations=%u nonfinite_out=%u sizeof(Pro7SharedScratch)=%zu\n",
                runs, deadlocks, score_bits_bad, set_bad, order_bad, nan_out, sizeof(Pro7SharedScratch));
    CHECK(deadlocks == 0u); CHECK(score_bits_bad == 0u); CHECK(set_bad == 0u); CHECK(order_bad == 0u); CHECK(nan_out == 0u);
}
void test_w150b_diffcache_op20() {
    CHECK(static_cast<uint16_t>(Pro7Opcode::DiffCacheKvRefresh) == 20u);
    CHECK(kPro7MaxOpcode == 20u);
    CHECK(kPro7FlagDiffDirty == 0x4000u);
    CHECK(kPro7FlagDiffBorder == 0x8000u);
    CHECK(kPro7FlagDiffDirtyPlusBorder == 0xC000u);
    CHECK(kPro7CapDiffCacheKv == (1u << 26));
    CHECK(sizeof(Pro7DiffSpan) == 8u);
    CHECK(sizeof(Pro7DiffCacheKvHdr) == 256u);

    constexpr uint64_t qsb = Pro7ShmLayout::kQoSlabBytes;
    constexpr uint64_t asb = Pro7ShmLayout::kAppendSlabBytes;
    constexpr uint64_t max_tok = 6201031ull;

    // Dirty/Border bits must be rejected on non-Opcode-20.
    Pro7CmdDesc c0{};
    c0.seq = 1u;
    c0.opcode = static_cast<uint16_t>(Pro7Opcode::Noop);
    c0.flags = kPro7FlagDiffDirtyPlusBorder;
    sign_cmd(c0);
    CHECK(!validate_cmd(c0, qsb, asb, max_tok, 1u, max_tok, kPro7CapDiffCacheKv));

    // Valid Opcode 20 roundtrip (metadata-only).
    Pro7DiffSpan spans[2]{};
    spans[0] = Pro7DiffSpan{3u, 1u, kDiffSpanFlagBorder};
    spans[1] = Pro7DiffSpan{4u, 2u, kDiffSpanFlagDirty};
    Pro7DiffCacheKvHdr hdr{};
    hdr.magic = kDiffCacheMagic;
    hdr.version = kDiffCacheVersion;
    hdr.slot_id = 0u;
    hdr.num_layers = kDsaLayers;
    hdr.block_size = 16u;
    hdr.num_dirty_spans = 1u;
    hdr.num_border_spans = 1u;
    hdr.max_border_per_block = 9u;
    hdr.total_refresh_tokens = 3u;
    hdr.base_kv_pos = 0u;
    hdr.window_len = 16u;
    hdr.flags = kPro7FlagDiffDirtyPlusBorder;
    sign_diffcache_hdr(hdr, spans, 2u);

    Pro7CmdDesc c20{};
    c20.seq = 200u;
    c20.payload_offset = 0ull;
    c20.payload_bytes = static_cast<uint32_t>(diffcache_meta_bytes(2u));
    c20.layer = kLayerAll;
    c20.n_tokens = 3u;
    c20.past_len = 16u;
    c20.flags = kPro7FlagDiffDirtyPlusBorder;
    c20.opcode = static_cast<uint16_t>(Pro7Opcode::DiffCacheKvRefresh);
    sign_cmd(c20);
    CHECK(!validate_cmd(c20, qsb, asb, max_tok, 1u, max_tok, 0u));
    CHECK(validate_cmd(c20, qsb, asb, max_tok, 1u, max_tok, kPro7CapDiffCacheKv));
    CHECK(pro7_validate_diffcache_hdr_and_spans(hdr, spans, 2u, c20, 1u, max_tok));

    // Reject missing kPro7FlagDiffDirty.
    c20.flags = kPro7FlagDiffBorder;
    sign_cmd(c20);
    CHECK(!validate_cmd(c20, qsb, asb, max_tok, 1u, max_tok, kPro7CapDiffCacheKv));
}

} // namespace

int main() {
    test_hybrid_and_replay();
    test_w109_f_f16c_and_lloyd2();
    for (uint32_t word = 0; word <= 0xffffu; ++word)
        CHECK(pro7_expand_i4(static_cast<uint16_t>(word)) == cpu_unpack_4nib_i8x4(word));
    test_radix_selection();
    test_w110a_expand_i4_even_odd_and_q8_parity();
    test_w110a_wht_domain_mqa_and_exp2_parity();
    test_w110a_box64_wave64_0fn();
    test_w110a_radix_select_203k_exact();
    test_w111b_411k_p1_3_parity();
    test_w112b_416k_m4_parity();
#if PRO7_EMU_EXPECT == 0
    test_w115b_split_parity();
#endif
    test_w114a_fiber_select_symmetry();
    test_w114a_fiber_pipeline_parity();
    test_w143d_m12_single_pass_parity();
    test_abi_and_validation();
    test_spsc_ring_mt();
    test_arena_and_rtt_crit();
    test_eden_and_skv_parity();
    test_box64_0fn_and_int4_parity();
    test_preflight_logic();
    test_w109c_op12_18_validation();
    test_w109c_shadowhead_parity();
    test_w109c_fou_b4_determinism();
    test_w109c_livemem_and_repo_slab();
    test_w109c_client_ipc_roundtrip();
    test_w150b_diffcache_op20();
    std::printf("test_pro7_sidecar_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
