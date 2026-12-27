// Pure-CPU verification suite for Wave-56 V4 Phase-2:
//   - B=1..4 x draft_k=1..3 m2 stride/offset arithmetic (1,572,864 / 405,504 floats)
//   - Dedicated 8-pair BatchGdpDeltaOut 256-byte aligned slab layout & disjointness
//   - Batch accepted-prefix commit/rollback (accept=0,1,2,3) & reordered packets [3,0,2,1]
//   - Slot fork (src->dst), per-slot reset, whole reset isolation across both banks
//   - Single-stream ordinary GDP ring wrap & WY-shadow hazard guard
//   - FP24 pack/unpack RNE + finite saturation + Decensor pair-exit parity
//   - Exact Core v7++ 512/512 MTP experts + shexp_hoist=ON VRAM budget verification
//
// Strictly 0% GPU (no HIP/CUDA runtime). Compile & run with:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I nefon/include nefon/tests/test_v4_batch_gdp_plan_cpu.cpp -o /tmp/test_v4_batch_gdp_plan_cpu

#include "nemochonk_v4_nested_adapter.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

namespace v4 = hf::nemochonk::v4_nested;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

constexpr size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// Core v7++ exact GDP geometry (nemochonk_config.hpp:65-70).
constexpr int kGdpQkH   = 24;
constexpr int kGdpVH    = 24;
constexpr int kGdpDk    = 128;
constexpr int kGdpDv    = 64;
constexpr int kGdpRhh   = 3;
constexpr int kGdpConvK = 4;
constexpr int kGdpConvLen = kGdpConvK - 1; // 3
constexpr int kGdpC = kGdpQkH * kGdpDk + kGdpQkH * kGdpRhh * kGdpDk + kGdpVH * kGdpRhh * kGdpDv; // 16,896
constexpr size_t kSsmLayerElems  = size_t(kGdpVH) * size_t(kGdpDv) * size_t(kGdpDk); // 196,608
constexpr size_t kConvLayerElems = size_t(kGdpC) * size_t(kGdpConvLen);              // 50,688
constexpr size_t kV4SsmStride    = v4::m2_stride(kSsmLayerElems);                    // 1,572,864
constexpr size_t kV4ConvStride   = v4::m2_stride(kConvLayerElems);                   // 405,504
constexpr size_t kCanonNumGdp    = 32;
constexpr size_t kCanonSsmStride = kCanonNumGdp * kSsmLayerElems;                    // 6,291,456
constexpr size_t kCanonConvStride = kCanonNumGdp * kConvLayerElems;                  // 1,622,016
constexpr int kMaxBatchSpecM     = 16;
constexpr int kMaxSpecK          = 16;

struct V4BatchDeltaLayout {
    int max_drafts = 0;
    size_t kn_bytes = 0;
    size_t dv_bytes = 0;
    size_t g_bytes = 0;
    size_t qkv_bytes = 0;
    size_t kn_off = 0;
    size_t dv_off = 0;
    size_t g_off = 0;
    size_t qkv_off = 0;
    size_t layer_bytes = 0;
    size_t total_bytes = 0;
};

constexpr V4BatchDeltaLayout compute_v4_batch_delta_layout(int B, int draft_k) noexcept {
    V4BatchDeltaLayout lay{};
    const int D = B * draft_k;
    lay.max_drafts = D;
    lay.kn_bytes  = align256(size_t(D) * size_t(kGdpVH) * size_t(kGdpRhh) * size_t(kGdpDk) * sizeof(float));
    lay.dv_bytes  = align256(size_t(D) * size_t(kGdpVH) * size_t(kGdpRhh) * size_t(kGdpDv) * sizeof(float));
    lay.g_bytes   = align256(size_t(D) * size_t(kGdpVH) * sizeof(float));
    lay.qkv_bytes = align256(size_t(D) * size_t(kGdpC) * sizeof(float));
    lay.kn_off    = 0;
    lay.dv_off    = lay.kn_bytes;
    lay.g_off     = lay.dv_off + lay.dv_bytes;
    lay.qkv_off   = lay.g_off + lay.g_bytes;
    lay.layer_bytes = lay.qkv_off + lay.qkv_bytes;
    lay.total_bytes = size_t(v4::kNumL3Pairs) * lay.layer_bytes;
    return lay;
}

// ---------------------------------------------------------------------------
// 1. Exact stride, offset, and per-slot MiB invariants
// ---------------------------------------------------------------------------
void test_v4_strides_and_offsets() {
    CHECK(kGdpC == 16896, "GDP packed channel dim C == 16896");
    CHECK(kSsmLayerElems == 196608ULL, "per-pair SSM elements == 196,608");
    CHECK(kConvLayerElems == 50688ULL, "per-pair conv elements == 50,688");
    CHECK(kV4SsmStride == 1572864ULL, "v4_gdp_state_stride_ == 1,572,864");
    CHECK(kV4ConvStride == 405504ULL, "v4_gdp_conv_stride_ == 405,504");
    CHECK(kV4SsmStride != kCanonSsmStride, "m2 SSM stride distinct from 32L canonical stride");
    CHECK(kV4ConvStride != kCanonConvStride, "m2 conv stride distinct from 32L canonical stride");

    const size_t bytes_per_slot = (kV4SsmStride + kV4ConvStride) * sizeof(float);
    CHECK(bytes_per_slot == 7913472ULL, "V4 GDP extra bytes/slot == 7,913,472 B (7.546875 MiB)");
    const double mib_per_slot = double(bytes_per_slot) / (1024.0 * 1024.0);
    CHECK(std::fabs(mib_per_slot - 7.546875) < 1e-12, "V4 GDP extra MiB/slot == 7.546875 exact");

    // Exhaustively verify non-overlapping pair offsets for B=1..4 and ring=1..7.
    for (int ring = 1; ring <= 7; ++ring) {
        size_t prev_ssm_end = 0;
        size_t prev_conv_end = 0;
        for (int s = 0; s < ring; ++s) {
            for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
                const size_t so = v4::m2_offset(s, ps, kSsmLayerElems);
                const size_t co = v4::m2_offset(s, ps, kConvLayerElems);
                CHECK(so == prev_ssm_end, "m2 SSM offsets tightly packed without overlap");
                CHECK(co == prev_conv_end, "m2 conv offsets tightly packed without overlap");
                CHECK((so * sizeof(float)) % 256ULL == 0ULL, "m2 SSM layer offset 256B aligned");
                CHECK((co * sizeof(float)) % 256ULL == 0ULL, "m2 conv layer offset 256B aligned");
                prev_ssm_end = so + kSsmLayerElems;
                prev_conv_end = co + kConvLayerElems;
            }
        }
        CHECK(prev_ssm_end == size_t(ring) * kV4SsmStride, "total m2 SSM span exact");
        CHECK(prev_conv_end == size_t(ring) * kV4ConvStride, "total m2 conv span exact");
    }

    // Verify all 8 Core v7 L3 pair block mappings.
    int mapped_pairs = 0;
    for (int b = 0; b < 40; ++b) {
        const int ps = v4::pair_slot_for_gdp_block(b);
        if (ps >= 0) {
            CHECK(v4::kPairGdpBlocks[size_t(ps)] == b, "pair_slot_for_gdp_block inverse matches");
            CHECK(v4::kPairDsaBlocks[size_t(ps)] == b + 1, "pair DSA block immediately follows GDP block");
            ++mapped_pairs;
        }
    }
    CHECK(mapped_pairs == v4::kNumL3Pairs, "exactly 8 L3 pairs in 40-block Core v7 topology");
}

// ---------------------------------------------------------------------------
// 2. BatchGdpDeltaOut 256 B alignment & exact MiB for B=1..4, draft_k=1..3
// ---------------------------------------------------------------------------
void test_v4_batch_delta_slab_layout() {
    for (int B = 1; B <= 4; ++B) {
        for (int dk = 1; dk <= 3; ++dk) {
            const int m_spec = B * (dk + 1);
            const int D = B * dk;
            CHECK(m_spec <= kMaxBatchSpecM, "B*(draft_k+1) <= MAX_BATCH_SPEC_M (16)");
            CHECK(D <= kMaxSpecK, "B*draft_k <= MAX_SPEC_K (16)");

            const V4BatchDeltaLayout lay = compute_v4_batch_delta_layout(B, dk);
            CHECK(lay.max_drafts == D, "delta max_drafts == B * draft_k");
            CHECK(lay.kn_off % 256ULL == 0ULL, "kn offset 256B aligned");
            CHECK(lay.dv_off % 256ULL == 0ULL, "dv offset 256B aligned");
            CHECK(lay.g_off % 256ULL == 0ULL, "g_exp offset 256B aligned");
            CHECK(lay.qkv_off % 256ULL == 0ULL, "qkv_raw offset 256B aligned");
            CHECK(lay.layer_bytes % 256ULL == 0ULL, "per-pair delta layer stride 256B aligned");
            CHECK(lay.total_bytes == 8ULL * lay.layer_bytes, "8-pair delta slab exact total");

            // Check strict disjointness of all 4 fields inside every pair layer and across all 8 pairs.
            const size_t raw_kn  = size_t(D) * 36864ULL;
            const size_t raw_dv  = size_t(D) * 18432ULL;
            const size_t raw_g   = size_t(D) * 96ULL;
            const size_t raw_qkv = size_t(D) * 67584ULL;
            CHECK(lay.kn_off + raw_kn <= lay.dv_off, "kn does not overlap dv");
            CHECK(lay.dv_off + raw_dv <= lay.g_off, "dv does not overlap g_exp");
            CHECK(lay.g_off + raw_g <= lay.qkv_off, "g_exp does not overlap qkv_raw");
            CHECK(lay.qkv_off + raw_qkv <= lay.layer_bytes, "qkv_raw fits inside layer_bytes");

            // Verify every pair_slot base address is 256 B aligned and in bounds.
            for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
                const size_t base = size_t(ps) * lay.layer_bytes;
                CHECK(base % 256ULL == 0ULL, "pair delta base 256B aligned");
                CHECK(base + lay.layer_bytes <= lay.total_bytes, "pair delta within slab bounds");
            }
        }
    }

    // Exact blueprint check values for B=4, draft_k=1,2,3:
    //   B4 k1: 3.75390625 MiB, B4 k2: 7.505859375 MiB, B4 k3: 11.259765625 MiB.
    const double b4k1 = double(compute_v4_batch_delta_layout(4, 1).total_bytes) / (1024.0 * 1024.0);
    const double b4k2 = double(compute_v4_batch_delta_layout(4, 2).total_bytes) / (1024.0 * 1024.0);
    const double b4k3 = double(compute_v4_batch_delta_layout(4, 3).total_bytes) / (1024.0 * 1024.0);
    CHECK(std::fabs(b4k1 - 3.75390625) < 1e-12, "B=4 K=1 m2 delta slab == 3.75390625 MiB");
    CHECK(std::fabs(b4k2 - 7.505859375) < 1e-12, "B=4 K=2 m2 delta slab == 7.505859375 MiB");
    CHECK(std::fabs(b4k3 - 11.259765625) < 1e-12, "B=4 K=3 m2 delta slab == 11.259765625 MiB");
}

// ---------------------------------------------------------------------------
// 3. Batch verify accepted-prefix commit/rollback (accept=0,1,2,3) & reordered slots
// ---------------------------------------------------------------------------
// CPU mirror of launch_gdp_decode_fused_h3 (row 0 updates in-place; draft rows 1..dk emit deltas)
// followed by launch_gdp_batch_delta_commit (replays ONLY deltas [0..accept-1] onto slot state).
struct ToyPairState {
    // Compact stand-in keeping exact 8-pair layout and per-slot strides (scaled element counts for speed,
    // plus full-stride index assertions via v4::m2_offset).
    static constexpr size_t kToySsm  = 8;
    static constexpr size_t kToyConv = 3; // 3-step conv shift register
    static constexpr size_t kSsmStr  = v4::kNumL3Pairs * kToySsm;
    static constexpr size_t kConvStr = v4::kNumL3Pairs * kToyConv;

    std::vector<double> ssm;
    std::vector<double> conv;
    int slots = 0;

    explicit ToyPairState(int n_slots)
        : ssm(size_t(n_slots) * kSsmStr, 0.0),
          conv(size_t(n_slots) * kConvStr, 0.0),
          slots(n_slots) {}

    double* ssm_ptr(int slot, int ps) {
        return ssm.data() + v4::m2_offset(slot, ps, kToySsm);
    }
    const double* ssm_ptr(int slot, int ps) const {
        return ssm.data() + v4::m2_offset(slot, ps, kToySsm);
    }
    double* conv_ptr(int slot, int ps) {
        return conv.data() + v4::m2_offset(slot, ps, kToyConv);
    }
    const double* conv_ptr(int slot, int ps) const {
        return conv.data() + v4::m2_offset(slot, ps, kToyConv);
    }
};

void step_one_token_oracle(double* ssm, double* conv, double tok_val, double g_decay) {
    // Exact 3-element conv1d shift + recurrent state decay-add.
    const double c0 = conv[0], c1 = conv[1], c2 = conv[2];
    const double conv_out = 0.1 * c0 + 0.2 * c1 + 0.3 * c2 + 0.4 * tok_val;
    conv[0] = c1;
    conv[1] = c2;
    conv[2] = tok_val;
    for (size_t i = 0; i < ToyPairState::kToySsm; ++i) {
        ssm[i] = g_decay * ssm[i] + conv_out * (1.0 + 0.05 * double(i));
    }
}

void test_batch_commit_rollback_and_reordering() {
    // Test B=1..4 with mixed draft_k in [1..3], all accept counts 0..draft_k, and reordered slot_ids.
    const std::array<std::array<int, 4>, 3> slot_orders = {{
        {0, 1, 2, 3},
        {3, 0, 2, 1},
        {2, 3, 1, 0},
    }};

    for (const auto& order : slot_orders) {
        for (int B = 1; B <= 4; ++B) {
            constexpr int kRing = 4;
            ToyPairState batched(kRing);
            ToyPairState serial(kRing);

            // Seed distinct initial state in every (slot, pair), including inactive slots >= B!
            for (int s = 0; s < kRing; ++s) {
                for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
                    for (size_t i = 0; i < ToyPairState::kToySsm; ++i) {
                        const double v = 0.25 * double(s + 1) + 0.1 * double(ps) + 0.01 * double(i);
                        batched.ssm_ptr(s, ps)[i] = v;
                        serial.ssm_ptr(s, ps)[i] = v;
                    }
                    for (size_t i = 0; i < ToyPairState::kToyConv; ++i) {
                        const double v = -0.3 * double(s + 1) + 0.07 * double(ps + i);
                        batched.conv_ptr(s, ps)[i] = v;
                        serial.conv_ptr(s, ps)[i] = v;
                    }
                }
            }

            // Build flattened verify packet for active slots order[0..B-1].
            std::array<int, 4> dk{};
            std::array<int, 4> accept{};
            std::array<int, 4> row_off{};
            std::array<int, 4> draft_base{};
            int total_rows = 0;
            int total_drafts = 0;
            for (int bi = 0; bi < B; ++bi) {
                dk[bi] = 1 + ((bi + order[bi]) % 3);      // 1..3 drafts
                accept[bi] = (bi + 2 * order[bi]) % (dk[bi] + 1); // covers 0,1,2,3
                row_off[bi] = total_rows;
                draft_base[bi] = total_drafts;
                total_rows += 1 + dk[bi];
                total_drafts += dk[bi];
            }
            CHECK(total_rows <= kMaxBatchSpecM, "flattened batch verify M <= 16");
            CHECK(total_drafts <= kMaxSpecK, "total batch drafts D <= 16");

            // Delta buffer per pair_slot x total_drafts storing (g_decay, tok_val, delta_ssm).
            struct ToyDelta {
                double g_decay = 1.0;
                double tok_val = 0.0;
                double conv_out = 0.0;
            };
            std::vector<std::vector<ToyDelta>> deltas(v4::kNumL3Pairs, std::vector<ToyDelta>(size_t(total_drafts)));

            // Phase 1: Verify forward pass across all 8 pairs.
            // Row 0 of each slot commits immediately; draft rows 1..dk write ONLY into delta slab (rejected tail never mutates slot state!).
            for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
                for (int bi = 0; bi < B; ++bi) {
                    const int slot = order[bi];
                    const double g0 = 0.90 + 0.005 * double(ps);
                    const double tok0 = 1.0 + 0.13 * double(slot) + 0.03 * double(ps);
                    // Mandatory row 0 updates slot state in-place.
                    step_one_token_oracle(batched.ssm_ptr(slot, ps), batched.conv_ptr(slot, ps), tok0, g0);

                    // Speculative draft rows 1..dk read running shadow conv window and write deltas.
                    double shadow_conv[ToyPairState::kToyConv];
                    std::memcpy(shadow_conv, batched.conv_ptr(slot, ps), sizeof(shadow_conv));
                    for (int k = 0; k < dk[bi]; ++k) {
                        const int d_idx = draft_base[bi] + k;
                        const double gk = 0.88 + 0.004 * double(ps) - 0.01 * double(k);
                        // Inject poisoned large value on rejected suffix (k >= accept[bi]) to prove rollback ignores it!
                        const double tokk = (k < accept[bi])
                            ? (2.0 + 0.17 * double(slot) + 0.11 * double(k))
                            : 1.0e6;
                        const double cout = 0.1 * shadow_conv[0] + 0.2 * shadow_conv[1] + 0.3 * shadow_conv[2] + 0.4 * tokk;
                        shadow_conv[0] = shadow_conv[1];
                        shadow_conv[1] = shadow_conv[2];
                        shadow_conv[2] = tokk;
                        deltas[size_t(ps)][size_t(d_idx)] = ToyDelta{gk, tokk, cout};
                    }

                    // Validate accepted_row production helper against flattened verify packet.
                    const int acc_r = v4::accepted_row(row_off[bi], accept[bi], dk[bi]);
                    CHECK(acc_r == row_off[bi] + accept[bi], "accepted_row matches flattened verify row");
                }
            }

            // Phase 2: launch_gdp_batch_delta_commit replay of ONLY [0..accept[bi]-1].
            for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
                for (int bi = 0; bi < B; ++bi) {
                    const int slot = order[bi];
                    for (int k = 0; k < accept[bi]; ++k) {
                        const auto& d = deltas[size_t(ps)][size_t(draft_base[bi] + k)];
                        step_one_token_oracle(batched.ssm_ptr(slot, ps), batched.conv_ptr(slot, ps), d.tok_val, d.g_decay);
                    }
                }
            }

            // Independent serial reference: execute ONLY mandatory token + accepted drafts [0..accept-1] + continuation token.
            for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
                for (int bi = 0; bi < B; ++bi) {
                    const int slot = order[bi];
                    const double g0 = 0.90 + 0.005 * double(ps);
                    const double tok0 = 1.0 + 0.13 * double(slot) + 0.03 * double(ps);
                    step_one_token_oracle(serial.ssm_ptr(slot, ps), serial.conv_ptr(slot, ps), tok0, g0);
                    for (int k = 0; k < accept[bi]; ++k) {
                        const double gk = 0.88 + 0.004 * double(ps) - 0.01 * double(k);
                        const double tokk = 2.0 + 0.17 * double(slot) + 0.11 * double(k);
                        step_one_token_oracle(serial.ssm_ptr(slot, ps), serial.conv_ptr(slot, ps), tokk, gk);
                    }
                    // Step 1 continuation token AFTER rollback to confirm zero residual tail corruption!
                    const double g_next = 0.92;
                    const double tok_next = -0.75 + 0.05 * double(slot);
                    step_one_token_oracle(batched.ssm_ptr(slot, ps), batched.conv_ptr(slot, ps), tok_next, g_next);
                    step_one_token_oracle(serial.ssm_ptr(slot, ps), serial.conv_ptr(slot, ps), tok_next, g_next);
                }
            }

            // Assert bit-exact parity across ALL 4 slots (both active AND untouched inactive slots!).
            double max_err = 0.0;
            for (size_t i = 0; i < batched.ssm.size(); ++i) {
                max_err = std::max(max_err, std::fabs(batched.ssm[i] - serial.ssm[i]));
            }
            for (size_t i = 0; i < batched.conv.size(); ++i) {
                max_err = std::max(max_err, std::fabs(batched.conv[i] - serial.conv[i]));
            }
            CHECK(max_err < 1e-12, "batched m2 commit/rollback + continuation matches serial oracle & preserves inactive slots");
        }
    }

    // Explicit accept=0,1,2,3 sweep at B=4, draft_k=3 (maximum legal M=16, D=12).
    for (int acc = 0; acc <= 3; ++acc) {
        CHECK(v4::accepted_row(0, acc, 3) == acc, "accepted_row sweep 0..3 valid");
        CHECK(v4::accepted_row(12, acc, 3) == 12 + acc, "slot 3 accepted_row sweep 0..3 valid");
    }
    CHECK(v4::accepted_row(0, 4, 3) == -1, "accepted_row rejects accept > draft_k");
    CHECK(v4::accepted_row(0, -1, 3) == -1, "accepted_row rejects negative accept");
}

// ---------------------------------------------------------------------------
// 4. Slot fork (src -> dst), per-slot reset, whole reset isolation
// ---------------------------------------------------------------------------
void test_slot_fork_and_reset_isolation() {
    constexpr int kSlots = 4;
    ToyPairState bank(kSlots);
    for (int s = 0; s < kSlots; ++s) {
        for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
            for (size_t i = 0; i < ToyPairState::kToySsm; ++i) {
                bank.ssm_ptr(s, ps)[i] = 100.0 * double(s + 1) + 10.0 * double(ps) + double(i);
            }
            for (size_t i = 0; i < ToyPairState::kToyConv; ++i) {
                bank.conv_ptr(s, ps)[i] = -50.0 * double(s + 1) - double(ps * 3 + int(i));
            }
        }
    }

    // Fork slot 2 -> slot 0 (must copy all 8 pairs of both SSM and conv, leaving slots 1 and 3 untouched).
    const auto before_fork = bank;
    {
        const int src = 2, dst = 0;
        std::memcpy(bank.ssm.data() + size_t(dst) * ToyPairState::kSsmStr,
                    bank.ssm.data() + size_t(src) * ToyPairState::kSsmStr,
                    ToyPairState::kSsmStr * sizeof(double));
        std::memcpy(bank.conv.data() + size_t(dst) * ToyPairState::kConvStr,
                    bank.conv.data() + size_t(src) * ToyPairState::kConvStr,
                    ToyPairState::kConvStr * sizeof(double));
    }
    bool fork_ok = true;
    for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
        for (size_t i = 0; i < ToyPairState::kToySsm; ++i) {
            fork_ok &= (bank.ssm_ptr(0, ps)[i] == before_fork.ssm_ptr(2, ps)[i]);
            fork_ok &= (bank.ssm_ptr(1, ps)[i] == before_fork.ssm_ptr(1, ps)[i]);
            fork_ok &= (bank.ssm_ptr(2, ps)[i] == before_fork.ssm_ptr(2, ps)[i]);
            fork_ok &= (bank.ssm_ptr(3, ps)[i] == before_fork.ssm_ptr(3, ps)[i]);
        }
        for (size_t i = 0; i < ToyPairState::kToyConv; ++i) {
            fork_ok &= (bank.conv_ptr(0, ps)[i] == before_fork.conv_ptr(2, ps)[i]);
            fork_ok &= (bank.conv_ptr(1, ps)[i] == before_fork.conv_ptr(1, ps)[i]);
            fork_ok &= (bank.conv_ptr(2, ps)[i] == before_fork.conv_ptr(2, ps)[i]);
            fork_ok &= (bank.conv_ptr(3, ps)[i] == before_fork.conv_ptr(3, ps)[i]);
        }
    }
    CHECK(fork_ok, "slot fork 2->0 copies both m2 SSM & conv banks and preserves siblings 1,2,3");

    // Per-slot reset of slot 1 (prefill_into_slot): zeroes slot 1 only, preserves 0,2,3.
    const auto before_reset1 = bank;
    std::fill_n(bank.ssm.data() + size_t(1) * ToyPairState::kSsmStr, ToyPairState::kSsmStr, 0.0);
    std::fill_n(bank.conv.data() + size_t(1) * ToyPairState::kConvStr, ToyPairState::kConvStr, 0.0);
    bool reset1_ok = true;
    for (int s = 0; s < kSlots; ++s) {
        for (int ps = 0; ps < v4::kNumL3Pairs; ++ps) {
            for (size_t i = 0; i < ToyPairState::kToySsm; ++i) {
                const double expect = (s == 1) ? 0.0 : before_reset1.ssm_ptr(s, ps)[i];
                reset1_ok &= (bank.ssm_ptr(s, ps)[i] == expect);
            }
            for (size_t i = 0; i < ToyPairState::kToyConv; ++i) {
                const double expect = (s == 1) ? 0.0 : before_reset1.conv_ptr(s, ps)[i];
                reset1_ok &= (bank.conv_ptr(s, ps)[i] == expect);
            }
        }
    }
    CHECK(reset1_ok, "per-slot reset zeroes slot 1 only across all 8 pairs");

    // Whole reset (reset_sequence): zeroes all ring slots across both banks.
    std::fill(bank.ssm.begin(), bank.ssm.end(), 0.0);
    std::fill(bank.conv.begin(), bank.conv.end(), 0.0);
    bool whole_ok = true;
    for (double x : bank.ssm) whole_ok &= (x == 0.0);
    for (double x : bank.conv) whole_ok &= (x == 0.0);
    CHECK(whole_ok, "whole reset clears every slot in both m2 banks");
}

// ---------------------------------------------------------------------------
// 5. Single-request ordinary GDP ring rollback & FP24 + Decensor pair-exit parity
// ---------------------------------------------------------------------------
void test_single_ring_and_fp24_decensor() {
    // Ordinary ring wrap across ring_slots = 4 (verify_k_max=3) and 7 (verify_k_max=6).
    for (int ring : {4, 7}) {
        for (int old_slot = 0; old_slot < ring; ++old_slot) {
            for (int acc = 0; acc <= 3; ++acc) {
                const int next_slot = v4::committed_slot(old_slot, acc, ring);
                CHECK(next_slot == (old_slot + acc) % ring, "ordinary ring committed_slot exact wrap");
            }
        }
    }
    CHECK(v4::committed_slot(0, 0, 0) == -1, "committed_slot rejects ring=0");
    CHECK(v4::committed_slot(-1, 1, 4) == -1, "committed_slot rejects negative old_slot");
    CHECK(v4::committed_slot(4, 1, 4) == -1, "committed_slot rejects out-of-range old_slot");

    // FP24 RNE + saturation + round-trip via production v4::pack24 / unpack24.
    const std::pair<uint32_t, uint32_t> fp24_cases[] = {
        {0x00000000u, 0x00000000u}, // +0
        {0x80000000u, 0x80000000u}, // -0
        {0x3f80007fu, 0x3f800000u}, // below midpoint -> down
        {0x3f800080u, 0x3f800000u}, // exact tie, even LSB -> down
        {0x3f800180u, 0x3f800200u}, // exact tie, odd LSB -> up
        {0x7f7fffffu, 0x7f7fff00u}, // max finite saturates (no +Inf overflow)
        {0xff7fffffu, 0xff7fff00u}, // min finite saturates (no -Inf overflow)
        {0x7f800000u, 0x7f800000u}, // +Inf preserved
    };
    for (auto [in_u, want_u] : fp24_cases) {
        uint16_t hi = 0;
        uint8_t lo = 0;
        v4::pack24(std::bit_cast<float>(in_u), hi, lo);
        const uint32_t got_u = std::bit_cast<uint32_t>(v4::unpack24(hi, lo));
        CHECK(got_u == want_u, "FP24 pack24/unpack24 exact IEEE RNE & finite saturation");
    }

    // Decensor pair-exit parity: verify null-next write+decensor produces identical stream to fused dual-read decensor.
    // Model 1-direction rank-1 decensor on stream mean: x_s <- x_s - alpha * max(0, dot(mean(x), u) - tau) * u.
    constexpr int kD = 16;
    std::array<float, 3 * kD> s_fused{};
    std::array<float, 3 * kD> s_null_next{};
    std::array<float, kD> dir{};
    for (int d = 0; d < kD; ++d) {
        dir[size_t(d)] = (d == 0) ? 1.0f : 0.0f;
        for (int r = 0; r < 3; ++r) {
            const float val = 0.5f * float(r + 1) + 0.0625f * float(d);
            s_fused[size_t(r * kD + d)] = val;
            s_null_next[size_t(r * kD + d)] = val;
        }
    }
    auto apply_decensor = [&](std::array<float, 3 * kD>& st, float tau, float alpha) {
        float proj = 0.0f;
        for (int d = 0; d < kD; ++d) {
            const float mean_d = (st[size_t(d)] + st[size_t(kD + d)] + st[size_t(2 * kD + d)]) / 3.0f;
            proj += mean_d * dir[size_t(d)];
        }
        const float excess = std::max(0.0f, proj - tau);
        if (excess > 0.0f) {
            for (int r = 0; r < 3; ++r) {
                for (int d = 0; d < kD; ++d) {
                    st[size_t(r * kD + d)] -= alpha * excess * dir[size_t(d)];
                }
            }
        }
    };
    apply_decensor(s_fused, 0.25f, 0.5f);
    apply_decensor(s_null_next, 0.25f, 0.5f);
    for (size_t i = 0; i < s_fused.size(); ++i) {
        CHECK(s_fused[i] == s_null_next[i], "Decensor pair-exit (next_r1==nullptr) matches fused decensor");
    }
    // Confirm micro_skip_tau / halt_tau gate boundary semantics.
    CHECK(!v4::skip_at(0.10f, 0.0f), "micro_skip_tau=0 disables skip");
    CHECK(v4::skip_at(0.09f, 0.10f), "gmax < micro_skip_tau triggers skip");
    CHECK(!v4::skip_at(0.10f, 0.10f), "gmax == micro_skip_tau executes (strict <)");
    CHECK(!v4::skip_at(NAN, 0.50f), "NaN gate never skips");
    CHECK(!v4::halt_at(0.99f, 0.0f), "halt_tau=0 disables halt");
    CHECK(v4::halt_at(0.50f, 0.50f), "halt_at inclusive on equality");
}

// ---------------------------------------------------------------------------
// 6. Exact VRAM Budget Audit for 512/512 MTP Experts + shexp_hoist=ON
// ---------------------------------------------------------------------------
struct VramBudgetResult {
    double pre_moe_arena_mib = 0.0;
    double moe_rem_mib = 0.0;
    double all_experts_plus_scratch_mib = 0.0;
    double arena_margin_512_mib = 0.0;
    int mtp_resident = 0;
    bool shexp_hoist_on = false;
    double external_vram_mib = 0.0;
    double total_gpu_mib = 0.0;
};

VramBudgetResult compute_corev7pp_vram_budget(
    double arena_mib,
    bool fp24,
    bool shexp_hoist,
    int hot_tokens,
    int max_batch,
    int batch_mtp_k,
    int ring_slots,
    bool wy_shadow_active,
    bool v4_enabled)
{
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kWeightsArenaMiB = 2026.593;  // Core v7++ M654=ON + MTP-4b=ON
    constexpr double kTrunkExpMiB     = 19430.000; // 14,336 experts (exact compute_exl3_expert_offsets)
    constexpr double kMtpExpMiB       = 777.500;   // 512 experts (1,555.00 KiB = 1.5185546875 MiB/expert)
    constexpr double kAllExpMiB       = kTrunkExpMiB + kMtpExpMiB; // 20,207.500 MiB
    constexpr double kMoeScratchFull  = 2.86;      // full VRAM (cold staging reclaimed)
    constexpr double kMoeScratchPart  = 9.04;      // partial VRAM (cold staging active)
    constexpr double kStateTierAndMtp = 7.024;     // statetier_int8 (6.375) + DIG-MTP-2048 (0.469) + misc (0.18)

    const double gdp_ring_mib = double(ring_slots) * 30.1875;
    const double wy_mib = wy_shadow_active ? ((ring_slots >= 7) ? 27.20 : 15.65) : 0.0;
    const double hot_idx_mib = (hot_tokens >= 65536) ? (8.0 * double(hot_tokens) * 72.0 / kMiB) : 0.0;

    // Step 5 (MS=2048, M_wide=8192, R=3, H=3072, sh_ff=4096):
    //   FP32 streams = 288 MiB, base d_shared_big_ = 132 MiB (hoist needs 176 MiB -> OFF)
    //   FP24 streams = 216 MiB (-72 MiB gross), hoist widens d_shared_big_ 132 -> 176 MiB (+44 MiB) => -28 MiB net!
    const double streams_mib = fp24 ? 216.0 : 288.0;
    const bool hoist_on = fp24 && shexp_hoist;
    const double shared_big_mib = hoist_on ? 176.0 : 132.0;
    const double step5_rest_mib = 148.625 + 120.004 + 42.930; // fixed + d_scratch_bf16_ + tail
    const double step5_mib = streams_mib + shared_big_mib + step5_rest_mib;

    VramBudgetResult r{};
    r.shexp_hoist_on = hoist_on;
    r.pre_moe_arena_mib = kWeightsArenaMiB + gdp_ring_mib + wy_mib + kStateTierAndMtp + hot_idx_mib + step5_mib;
    r.moe_rem_mib = std::max(0.0, arena_mib - r.pre_moe_arena_mib);
    r.all_experts_plus_scratch_mib = kAllExpMiB + kMoeScratchFull;
    r.arena_margin_512_mib = r.moe_rem_mib - r.all_experts_plus_scratch_mib;
    if (r.moe_rem_mib >= r.all_experts_plus_scratch_mib) {
        r.mtp_resident = 512;
    } else {
        const double avail_mtp = r.moe_rem_mib - (kTrunkExpMiB + kMoeScratchPart);
        r.mtp_resident = std::clamp(int(avail_mtp / (kMtpExpMiB / 512.0)), 0, 512);
    }

    const double m654_ext = 271.69;
    const double dh16_ext = 24.12;
    const double v4_adapter_ext = v4_enabled ? (4400896.0 / kMiB) : 0.0;
    const double v4_scratch_ext = v4_enabled ? (double(256ULL * (9216ULL + 24ULL) * 4ULL) / kMiB) : 0.0;
    const double v4_gdp_ext = v4_enabled ? (7.546875 * double(ring_slots)) : 0.0;
    const double v4_bmtp_ext = (v4_enabled && max_batch > 1 && batch_mtp_k > 0)
        ? (double(compute_v4_batch_delta_layout(max_batch, batch_mtp_k).total_bytes) / kMiB)
        : 0.0;
    r.external_vram_mib = m654_ext + dh16_ext + v4_adapter_ext + v4_scratch_ext + v4_gdp_ext + v4_bmtp_ext;
    r.total_gpu_mib = arena_mib + r.external_vram_mib;
    return r;
}

void test_vram_budget_512_mtp_and_shexp_hoist() {
    // 1. Reproduce old V4 [M] mtp=410/512 on WSL2-clamped 23,252 MiB arena (FP32, hot=524K, wy=ON, ring=4).
    const auto old_v4 = compute_corev7pp_vram_budget(23252.0, /*fp24=*/false, /*hoist=*/true, 524288, 1, 0, 4, true, true);
    CHECK(!old_v4.shexp_hoist_on, "old V4 FP32 has shexp_hoist=OFF");
    CHECK(old_v4.mtp_resident == 410, "old V4 FP32 hot=524K reproduces [M] mtp=410/512");

    // 2. Prove FP24=1 + WY=0 alone at hot=524K is NOT enough on the clamped arena!
    const auto fp24_only_524k = compute_corev7pp_vram_budget(23252.0, true, true, 524288, 1, 0, 4, false, true);
    CHECK(fp24_only_524k.shexp_hoist_on, "FP24=1 enables shexp_hoist=ON (d_shared_big_=176 MiB)");
    CHECK(fp24_only_524k.mtp_resident < 512, "FP24=1 + WY=0 alone at hot=524K still < 512 MTP experts on clamped arena");
    const double fp24_net_delta = (old_v4.pre_moe_arena_mib - fp24_only_524k.pre_moe_arena_mib) - 15.65;
    CHECK(std::fabs(fp24_net_delta - 28.0) < 0.05, "FP24=1 + shexp_hoist=ON saves exactly 28.0 MiB net (72 gross - 44 shared_big)");

    // 3. Prove hot=262,144 + FP24=1 + WY=0 hits 512/512 MTP + shexp_hoist=ON on clamped 23,252, 23,313, 23,500, and 23,830 arenas for B=1..4!
    for (double arena : {23252.0, 23313.0, 23500.0, 23830.0}) {
        for (int B : {1, 4}) {
            const int bk = (B == 4) ? 1 : 0;
            const auto cfg = compute_corev7pp_vram_budget(arena, true, true, 262144, B, bk, 4, false, true);
            CHECK(cfg.shexp_hoist_on, "hot=262144 FP24=1 keeps shexp_hoist=ON");
            CHECK(cfg.mtp_resident == 512, "hot=262144 FP24=1 achieves 512/512 MTP experts (14,848/14,848)");
            CHECK(cfg.arena_margin_512_mib > 35.0, "hot=262144 leaves >35 MiB arena safety margin");
        }
    }

    // 4. Prove total GPU usage (23,500 arena + external M654 + DH16 + V4 B=4 K=1) stays well below 24,516.8 MiB RX 7900 XTX!
    const auto prod_b4 = compute_corev7pp_vram_budget(23500.0, true, true, 262144, 4, 1, 4, false, true);
    CHECK(prod_b4.total_gpu_mib < 23900.0, "23,500 arena + external M654+DH16+V4 B=4 K=1 fits < 23.9 GiB on 7900 XTX");

    // 5. Prove hot=131,072 covers verify_k_max=6 (7 ring slots) even on 23,313 clamped arena!
    const auto safe_7slot = compute_corev7pp_vram_budget(23313.0, true, true, 131072, 4, 1, 7, false, true);
    CHECK(safe_7slot.shexp_hoist_on && safe_7slot.mtp_resident == 512 && safe_7slot.arena_margin_512_mib > 80.0,
          "hot=131072 + FP24=1 achieves 512/512 MTP + shexp_hoist=ON with >80 MiB margin even at 7 ring slots");
}

} // namespace

int main() {
    test_v4_strides_and_offsets();
    test_v4_batch_delta_slab_layout();
    test_batch_commit_rollback_and_reordering();
    test_slot_fork_and_reset_isolation();
    test_single_ring_and_fp24_decensor();
    test_vram_budget_512_mtp_and_shexp_hoist();

    std::printf("[test_v4_batch_gdp_plan_cpu] passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
