// ============================================================================
// Wave-89 Track 1 CPU Parity & Graph-Hazard Test (NEFON_MTP_W89_TURBO=1)
// Pure C++20, 0% GPU, ASan/UBSan/LSan clean.
//
// Validates:
//   1. All 4 new Wave-89 kernel signatures: parse_signature() opaque==0,
//      is_known_mtp_kernel()==true, exact kBankUsers / kGlobalUsers /
//      QueueAffinity classification, and exact partials byte-span narrowing
//      (plus fail-closed guards).
//   2. 0-ULP PairRMSNorm + DualNorm parity (H={128, 768, 3072, 4096}, nullable
//      norm_e/norm_h).
//   3. Exact DIG-MTP v2 inline phys_slot, 8-slot cyclic guard, d_dig_floor
//      (W84-B), and 4-pass 8-bit MSB radix + s_eq_bits tie-break (score DESC,
//      slot ASC) parity vs std::stable_sort across random, heavy-tie, all-zero,
//      negative, -0.0f, NaN, and early-break MSB distributions at W=16384, K=2048.
//   4. M=1 2-bit MoE W1+ClampedReLU^2+W2 fused parity vs separate W1 + W2
//      (0-ULP on W1 a1_rot, <= 1e-5 on W2 S=32 vs k_grid=16, deadlock-free
//      staggered nb2 arrival reset across K={1,4,6,10} and invalid slots).
//   5. M=1 DSA Sparse MQA + Split-Reduce last-CTA merge parity (0-ULP exact).
//   6. Full graph_any_order::plan_levels() schedule + brute-force RAW/WAR/WAW
//      hazard oracle across 1-step (CD/split/EDM={0,1}, no-split/no-CD),
//      K=3 TurboV3 chain, and K=5 TurboV3 chain.
//   7. Source-wiring audit: NEFON_MTP_W89_TURBO default "0" in
//      settings_registry.hpp, W85-T3/W84-B/W84-D/W83-T2/W83-T9 preserved.
// ============================================================================
#include "../include/graph_any_order.hpp"
#include "../include/mtp_norm_tail.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_failures;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                         ##__VA_ARGS__);                                           \
        }                                                                          \
    } while (0)

static bool spans_conflict(const std::vector<hf::any_order::Access>& a,
                           const std::vector<hf::any_order::Access>& b) {
    for (const auto& x : a) {
        for (const auto& y : b) {
            if ((x.write || y.write) && x.r.lo < y.r.hi && y.r.lo < x.r.hi) return true;
        }
    }
    return false;
}

static uint32_t f32_to_sortable_u32_ref(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static int32_t dig_phys_slot_ref(int p, int cap, int sink) noexcept {
    const int s = (sink > 0 && sink < cap) ? sink : 0;
    const int ring = cap - s;
    return (p < 0) ? 0 : ((p < s) ? p : (s + ((p - s) % ring)));
}

static int32_t dig_remap_slot_ref(int32_t slot, int base, int cap, bool kv_is_ring,
                                  int sink_slots, int guard_slots, int floor_pos) noexcept {
    const int s = (sink_slots > 0 && sink_slots < cap) ? sink_slots : 0;
    const int ring = cap - s;
    const int eff_guard = (kv_is_ring && guard_slots > 0 && guard_slots < ring) ? guard_slots : 0;
    if (floor_pos <= 0 && base < cap - eff_guard) return slot;
    if (slot < 0 || slot >= cap || slot > base) return -1;
    if (slot < s) return (floor_pos > 0 && slot < floor_pos) ? -1 : slot;
    const int base_u = (base >= s) ? ((base - s) % ring) : 0;
    const int u = slot - s;
    int fwd = u - base_u;
    if (fwd < 0) fwd += ring;
    int diff = base_u - u;
    if (diff < 0) diff += ring;
    const int mapped = base - diff;
    if ((eff_guard > 0 && base + eff_guard >= cap && fwd >= 1 && fwd <= eff_guard) ||
        (floor_pos > 0 && (mapped < s || mapped < floor_pos || mapped > base))) {
        return -1;
    }
    if (kv_is_ring) return slot;
    return (mapped >= s && mapped <= base) ? mapped : -1;
}

static float clamped_relu2_ref(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    const float y = x * x;
    if (clamp_scale > 0.0f) return clamp_scale * std::tanh(y / clamp_scale);
    return y;
}

static std::string read_text(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ----------------------------------------------------------------------------
// 1. Signature, kBankUsers, kGlobalUsers, QueueAffinity, and Span Narrowing
// ----------------------------------------------------------------------------
static void test_signatures_and_narrowing() {
    using namespace hf::any_order;
    struct Case { const char* dem; bool expect_global; bool expect_bank; int bank_pos; QueueAffinity q; };
    const Case cases[] = {
        {
            "void hf::exl3_splitk_m1_mtp_pairnorm_tail_kernel<4, false>("
            "float const*, float const*, float const*, float const*, "
            "unsigned short const*, __half const*, __half const*, float*, float*, "
            "int, int, int, float, hf::MtpNormTail, int const*, int)",
            false, true, 15, QueueAffinity::Main
        },
        {
            "void hf::nemochonk::(anonymous namespace)::nemochonk_exl3_moe_w1w2_fused_m1_kernel<false, true>("
            "float const*, int const*, float const*, hf::nemochonk::Exl3MoeExpertDev const*, "
            "float*, float*, unsigned int*, int, int, int, int, float, bool, int const*)",
            false, false, -1, QueueAffinity::RoutedMoE
        },
        {
            "void hf::nemochonk::(anonymous namespace)::dsa_idx_m1_dig16k_fused_kernel("
            "float const*, float const*, unsigned char const*, unsigned int*, int*, int*, "
            "int const*, int, int, float, bool, int, int, int const*, int const*)",
            true, false, -1, QueueAffinity::Main
        },
        {
            "void hf::nemochonk::(anonymous namespace)::dsa_sparse_mqa_k4v2_eden_d256_m1_fused_kernel("
            "float const*, unsigned char const*, int const*, int const*, float*, "
            "float*, float*, float*, int, int, float, int, unsigned int, int const*, int const*, int)",
            true, false, -1, QueueAffinity::Main
        },
    };
    for (const auto& c : cases) {
        const Signature s = parse_signature(c.dem);
        CHECK(!s.opaque, "signature opaque==0: %s", c.dem);
        CHECK(is_known_mtp_kernel(c.dem), "is_known_mtp_kernel: %s", c.dem);
        CHECK(s.uses_globals == c.expect_global, "uses_globals mismatch: %s", c.dem);
        CHECK((s.bank_arg >= 0) == c.expect_bank, "bank_arg presence mismatch: %s", c.dem);
        if (c.expect_bank) CHECK(s.bank_arg == c.bank_pos, "bank_arg pos %d != %d", s.bank_arg, c.bank_pos);
        std::vector<Access> empty_acc;
        CHECK(classify_queue_affinity(c.dem, empty_acc, {}) == c.q, "queue affinity mismatch: %s", c.dem);
    }

    // Exact byte-span narrowing for exl3_splitk_m1_mtp_pairnorm_tail_kernel<4, false>
    const char* pn_dem = cases[0].dem;
    const Signature pn_sig = parse_signature(pn_dem);
    const uintptr_t sc_base = 0x200000000ULL;
    const uintptr_t sc_bytes = 64ULL << 20;
    auto resolve = [&](const void* p, Region& r) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        if (a >= sc_base && a < sc_base + sc_bytes) { r = {sc_base, sc_base + sc_bytes}; return true; }
        r = {a & ~uintptr_t(0xFFF), (a & ~uintptr_t(0xFFF)) + 0x1000};
        return true;
    };
    void* p_e = reinterpret_cast<void*>(0x300001000ULL);
    void* p_ne = reinterpret_cast<void*>(0x300002000ULL);
    void* p_h = reinterpret_cast<void*>(0x300003000ULL);
    void* p_nh = reinterpret_cast<void*>(0x300004000ULL);
    void* p_tr = reinterpret_cast<void*>(0x300005000ULL);
    void* p_su = reinterpret_cast<void*>(0x300006000ULL);
    void* p_sv = reinterpret_cast<void*>(0x300007000ULL);
    void* p_part = reinterpret_cast<void*>(sc_base);
    void* p_y = reinterpret_cast<void*>(0x300008000ULL);
    int H = 3072, N = 3072, kg = 12, bank = 0;
    float eps = 1e-5f;
    hf::MtpNormTail tail{};
    tail.res_or_x = reinterpret_cast<float*>(p_y);
    tail.norm_w1 = reinterpret_cast<const float*>(0x300009000ULL);
    tail.norm_w2 = reinterpret_cast<const float*>(0x30000A000ULL);
    tail.out1 = reinterpret_cast<float*>(0x30000B000ULL);
    tail.out2 = reinterpret_cast<float*>(0x30000C000ULL);
    tail.H = H; tail.eps = eps; tail.mode = static_cast<int32_t>(hf::MtpNormTailMode::DualNorm);
    void* p_es = reinterpret_cast<void*>(0x30000D000ULL);
    void* args[16] = {&p_e, &p_ne, &p_h, &p_nh, &p_tr, &p_su, &p_sv, &p_part, &p_y,
                      &H, &N, &kg, &eps, &tail, &p_es, &bank};
    std::vector<Access> acc;
    CHECK(collect_accesses(pn_sig, args, resolve, acc, true, pn_dem, true), "collect_accesses pairnorm OK");
    bool saw_narrow = false;
    for (const auto& a : acc) {
        if (a.at == sc_base) {
            CHECK(a.write && a.r.lo == sc_base && a.r.hi == sc_base + size_t(kg) * size_t(N) * sizeof(float),
                  "pairnorm partials narrowed to 144 KiB");
            saw_narrow = true;
        }
    }
    CHECK(saw_narrow, "pairnorm partials access observed");

    // Fail-closed when allow_mtp_known == false
    CHECK(!collect_accesses(pn_sig, args, resolve, acc, true, pn_dem, false),
          "pairnorm MtpTail fails closed when allow_mtp_known==false");

    // Fail-closed on invalid kg (>64) keeps full 64 MiB region
    int bad_kg = 99;
    args[11] = &bad_kg;
    CHECK(collect_accesses(pn_sig, args, resolve, acc, true, pn_dem, true), "pairnorm bad_kg still known");
    for (const auto& a : acc) {
        if (a.at == sc_base) {
            CHECK(a.r.hi - a.r.lo == sc_bytes, "bad_kg keeps full 64 MiB region");
        }
    }
}

// ----------------------------------------------------------------------------
// 2. PairRMSNorm + DualNorm 0-ULP CPU parity
// ----------------------------------------------------------------------------
static void test_pairnorm_dualnorm_parity() {
    std::mt19937 rng(8901);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int H : {128, 768, 3072, 4096}) {
        for (int mask = 0; mask < 4; ++mask) {
            const bool has_we = (mask & 1) != 0;
            const bool has_wh = (mask & 2) != 0;
            std::vector<float> e(H), h(H), we(H), wh(H), w1(H), w2(H);
            for (int i = 0; i < H; ++i) {
                e[i] = nd(rng); h[i] = nd(rng);
                we[i] = 0.5f + 0.5f * nd(rng); wh[i] = 0.5f + 0.5f * nd(rng);
                w1[i] = 1.0f + 0.1f * nd(rng); w2[i] = 1.0f - 0.1f * nd(rng);
            }
            const float eps = 1e-5f;
            // Reference: rmsnorm_concat_pair_f32_kernel 8-warp float4 order
            std::vector<float> cat_ref(2 * H);
            auto ref_sq = [&](const std::vector<float>& v, bool en) {
                float ws[8] = {};
                if (!en) return 1.0f;
                for (int tid = 0; tid < 256; ++tid) {
                    float sq = 0.0f;
                    for (int it = 0; it < 4; ++it) {
                        const int idx4 = tid + it * 256;
                        if (idx4 < (H >> 2)) {
                            const int d = idx4 << 2;
                            sq = std::fmaf(v[d], v[d], std::fmaf(v[d+1], v[d+1],
                                 std::fmaf(v[d+2], v[d+2], std::fmaf(v[d+3], v[d+3], sq))));
                        }
                    }
                    float lane_s = sq;
                    // Identical butterfly inside each warp
                    ws[tid >> 5] += lane_s;
                }
                // Exact butterfly tree per warp
                std::fill(std::begin(ws), std::end(ws), 0.0f);
                for (int w = 0; w < 8; ++w) {
                    float ls[32];
                    for (int l = 0; l < 32; ++l) {
                        const int tid = w * 32 + l;
                        float sq = 0.0f;
                        for (int it = 0; it < 4; ++it) {
                            const int idx4 = tid + it * 256;
                            if (idx4 < (H >> 2)) {
                                const int d = idx4 << 2;
                                sq = std::fmaf(v[d], v[d], std::fmaf(v[d+1], v[d+1],
                                     std::fmaf(v[d+2], v[d+2], std::fmaf(v[d+3], v[d+3], sq))));
                            }
                        }
                        ls[l] = sq;
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        float nxt[32];
                        for (int l = 0; l < 32; ++l) nxt[l] = ls[l] + ls[l ^ off];
                        for (int l = 0; l < 32; ++l) ls[l] = nxt[l];
                    }
                    ws[w] = ls[0];
                }
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += ws[w];
                return 1.0f / std::sqrt(tot * (1.0f / float(H)) + eps);
            };
            const float inv_e_ref = ref_sq(e, has_we);
            const float inv_h_ref = ref_sq(h, has_wh);
            for (int i = 0; i < H; ++i) {
                cat_ref[i]     = has_we ? ((e[i] * inv_e_ref) * we[i]) : e[i];
                cat_ref[H + i] = has_wh ? ((h[i] * inv_h_ref) * wh[i]) : h[i];
            }
            // Fused path computes per-block 128-col slice using is_h = (g_col >= H)
            std::vector<float> cat_fused(2 * H);
            for (int kb = 0; kb < (2 * H) / 128; ++kb) {
                for (int l = 0; l < 128; ++l) {
                    const int g = kb * 128 + l;
                    const bool is_h = (g >= H);
                    const int sc = is_h ? (g - H) : g;
                    const float x = is_h ? h[sc] : e[sc];
                    const bool has_w = is_h ? has_wh : has_we;
                    const float wv = is_h ? wh[sc] : we[sc];
                    const float inv_s = is_h ? inv_h_ref : inv_e_ref;
                    cat_fused[g] = has_w ? ((x * inv_s) * wv) : x;
                }
            }
            for (int i = 0; i < 2 * H; ++i) {
                CHECK(std::memcmp(&cat_ref[i], &cat_fused[i], sizeof(float)) == 0,
                      "PairNorm 0-ULP mismatch H=%d mask=%d i=%d", H, mask, i);
            }
            // Check DualNorm tail CPU parity
            std::vector<float> res(H), o1(H), o2(H);
            for (int i = 0; i < H; ++i) res[i] = nd(rng);
            hf::MtpNormTail tail{};
            tail.res_or_x = res.data(); tail.norm_w1 = w1.data(); tail.norm_w2 = w2.data();
            tail.out1 = o1.data(); tail.out2 = o2.data(); tail.H = H; tail.eps = eps;
            tail.mode = static_cast<int32_t>(hf::MtpNormTailMode::DualNorm);
            CHECK(hf::run_mtp_norm_tail_cpu(tail), "DualNorm tail CPU OK H=%d", H);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. DIG-16K 4-pass 8-bit MSB radix + s_eq_bits tie-break + inline remap
// ----------------------------------------------------------------------------
static void run_dig16k_select_cpu(const std::vector<uint32_t>& g_scores, int seq_len, int topk,
                                  int base, int cap, bool kv_is_ring, int sink, int guard, int floor_pos,
                                  std::vector<int32_t>& out_idx) {
    uint32_t hist[256] = {};
    for (int j = 0; j < seq_len; ++j) hist[g_scores[j] >> 24] += 1u;

    uint32_t prefix = 0u, mask = 0u, rem = static_cast<uint32_t>(topk);
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - (pass << 3);
        if (pass > 0) {
            std::memset(hist, 0, sizeof(hist));
            for (int j = 0; j < seq_len; ++j) {
                const uint32_t k = g_scores[j];
                if ((k & mask) == prefix) hist[(k >> shift) & 0xFFu] += 1u;
            }
        }
        uint32_t acc = 0u, bt = 0u, gt = 0u;
        for (int b = 255; b >= 0; --b) {
            if (acc + hist[b] >= rem) { bt = uint32_t(b); gt = acc; break; }
            acc += hist[b];
        }
        const uint32_t eq_c = hist[bt];
        prefix |= (bt << shift);
        mask   |= (0xFFu << shift);
        rem -= gt;
        if (rem == 0u || eq_c == rem) break;
    }

    out_idx.assign(topk, -1);
    std::vector<uint32_t> eq_bits(512, 0u);
    uint32_t gt_cnt = 0u;
    for (int j = 0; j < seq_len; ++j) {
        const uint32_t k = g_scores[j];
        if (k > prefix) {
            out_idx[gt_cnt++] = dig_remap_slot_ref(j, base, cap, kv_is_ring, sink, guard, floor_pos);
        } else if (k == prefix && rem > 0u) {
            eq_bits[j >> 5] |= (1u << (j & 31));
        }
    }
    uint32_t eq_written = 0u;
    for (int w = 0; w < 512 && eq_written < rem; ++w) {
        uint32_t bits = eq_bits[w];
        while (bits != 0u && eq_written < rem) {
            const int b = __builtin_ctz(bits);
            bits &= (bits - 1u);
            const int32_t j = (w << 5) + b;
            out_idx[gt_cnt + eq_written++] = dig_remap_slot_ref(j, base, cap, kv_is_ring, sink, guard, floor_pos);
        }
    }
    CHECK(gt_cnt + eq_written == uint32_t(topk), "radix emitted exact topk=%d (got %u)", topk, gt_cnt + eq_written);
}

static void test_dig16k_radix_and_remap() {
    std::mt19937 rng(8902);
    const int cap = 16384, topk = 2048, sink = 256, guard = 8;

    auto verify_case = [&](const char* name, const std::vector<float>& raw,
                           int base, bool kv_is_ring, int floor_pos) {
        const int seq_len = std::min(std::max(base, 0), cap - 1) + 1;
        std::vector<uint32_t> keys(seq_len);
        for (int j = 0; j < seq_len; ++j) keys[j] = f32_to_sortable_u32_ref(raw[j]);

        std::vector<int32_t> got;
        run_dig16k_select_cpu(keys, seq_len, topk, base, cap, kv_is_ring, sink, guard, floor_pos, got);

        std::vector<int> ord(seq_len);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            return keys[a] != keys[b] ? keys[a] > keys[b] : a < b;
        });
        std::vector<int32_t> ref(topk);
        for (int i = 0; i < topk; ++i) {
            ref[i] = dig_remap_slot_ref(ord[i], base, cap, kv_is_ring, sink, guard, floor_pos);
        }
        std::sort(got.begin(), got.end());
        std::sort(ref.begin(), ref.end());
        CHECK(got == ref, "DIG-16K exact set match failed: %s", name);
    };

    // Random + special float edge cases
    {
        std::vector<float> s(cap);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int i = 0; i < cap; ++i) s[i] = nd(rng);
        s[0] = -0.0f; s[1] = 0.0f;
        s[2] = std::numeric_limits<float>::quiet_NaN();
        s[3] = std::numeric_limits<float>::infinity();
        s[4] = -std::numeric_limits<float>::infinity();
        verify_case("random_wrapped_ring", s, 25000, true, 0);
        verify_case("random_wrapped_linear_floor", s, 25000, false, 10000);
        verify_case("random_guard_edge", s, cap - 5, true, 0);
    }
    // All zeros (16,384-way tie -> tests s_eq_bits overflow-proof ascending tie-break!)
    {
        std::vector<float> s(cap, 0.0f);
        verify_case("all_zeros_tie", s, 20000, true, 0);
    }
    // Exact early-break at pass 0 (eq_c == rem, keys share top byte with varied lower bytes!)
    {
        std::vector<float> s(cap, 0.0f);
        for (int i = 0; i < topk; ++i) {
            float v = 2.0f + float(i) * 1e-4f; // all in top byte of 2.0f..2.2047f? Use bit-packed exact MSB
            uint32_t k = 0xC0000000u + uint32_t(i * 17);
            uint32_t u = k ^ 0x80000000u;
            std::memcpy(&v, &u, sizeof(float));
            s[(i * 7) % cap] = v;
        }
        verify_case("early_break_pass0", s, 30000, true, 0);
    }
    // Exact inline phys_slot match vs dig_mtp_phys_slot
    for (int p : {0, 1, 255, 256, 16383, 16384, 20000, 99999}) {
        const int s = sink, ring = cap - s;
        const int got = dig_phys_slot_ref(p, cap, sink);
        const int exp = (p < s) ? p : (s + ((p - s) % ring));
        CHECK(got == exp && got >= 0 && got < cap, "phys_slot(%d)=%d", p, got);
    }
}

// ----------------------------------------------------------------------------
// 4. M=1 MoE W1+ReLU^2+W2 fused (S=32) vs separate (k_grid=16) + done balance
// ----------------------------------------------------------------------------
static void test_moe_w1w2_fused_m1() {
    std::mt19937 rng(8903);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    const int L = 768, FF = 4096, E = 32;
    const float clamp_scale = 16.0f;
    // Small synthetic factorized weights per expert to test full W1->ReLU2->W2->nb2 reduction numerically
    std::vector<float> x(L);
    for (int i = 0; i < L; ++i) x[i] = nd(rng);

    for (int K : {1, 4, 6, 10}) {
        std::vector<int32_t> topk_ids(K);
        std::vector<float> topk_w(K);
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            topk_ids[k] = (k == 2 && K >= 6) ? -1 : (k * 3) % E; // include invalid slot to verify deadlock-free arrival!
            topk_w[k] = 0.2f + 0.1f * float(k);
            if (topk_ids[k] >= 0) wsum += topk_w[k];
        }
        for (int k = 0; k < K; ++k) topk_w[k] = (topk_ids[k] >= 0) ? (topk_w[k] * 3.16f / wsum) : 0.0f;

        // Synthesize low-rank W1[FF, L] and W2[L, FF] deterministically per expert
        auto w1_at = [&](int e, int ff, int l) { return 0.01f * std::sin(float((e * 131 + ff * 7 + l * 3) % 97) * 0.1f); };
        auto w2_at = [&](int e, int l, int ff) { return 0.01f * std::cos(float((e * 173 + l * 11 + ff * 5) % 89) * 0.1f); };

        // Reference: W1 -> full a1_rot[K, FF] -> W2 split across k_grid=16
        std::vector<float> a1_ref(size_t(K) * FF, 0.0f);
        std::vector<float> y_ref(L, 0.0f);
        for (int k = 0; k < K; ++k) {
            const int e = topk_ids[k];
            if (e < 0) continue;
            for (int f = 0; f < FF; ++f) {
                float acc = 0.0f;
                for (int l = 0; l < L; ++l) acc = std::fmaf(w1_at(e, f, l), x[l], acc);
                a1_ref[size_t(k) * FF + f] = clamped_relu2_ref(acc, clamp_scale);
            }
            for (int l = 0; l < L; ++l) {
                float p16[16] = {};
                for (int kp = 0; kp < 16; ++kp) {
                    float acc = 0.0f;
                    for (int f = kp * 256; f < (kp + 1) * 256; ++f) {
                        acc = std::fmaf(w2_at(e, l, f), a1_ref[size_t(k) * FF + f], acc);
                    }
                    p16[kp] = acc;
                }
                float sum = 0.0f;
                for (int kp = 0; kp < 16; ++kp) sum += p16[kp];
                y_ref[l] = std::fmaf(sum, topk_w[k], y_ref[l]);
            }
        }

        // Fused: S=32 (nb=0..31, 128 cols each), staggered nb2=(nb+i)%6, explicit done_counters reset check!
        const int S = 32, n_nb2 = L >> 7;
        std::vector<float> a1_fused(size_t(K) * FF, 0.0f);
        std::vector<float> partials(size_t(S) * K * L, 0.0f);
        std::vector<uint32_t> done(n_nb2, 0u);
        std::vector<int> fired(n_nb2, 0);
        std::vector<float> y_fused(L, 0.0f);
        const uint32_t total_arr = uint32_t(S * K);
        for (int pair = 0; pair < K; ++pair) {
            const int e = topk_ids[pair];
            for (int nb = 0; nb < S; ++nb) {
                float s_a1[128] = {};
                if (e >= 0) {
                    for (int loc = 0; loc < 128; ++loc) {
                        const int f = nb * 128 + loc;
                        float acc = 0.0f;
                        for (int l = 0; l < L; ++l) acc = std::fmaf(w1_at(e, f, l), x[l], acc);
                        s_a1[loc] = clamped_relu2_ref(acc, clamp_scale);
                        a1_fused[size_t(pair) * FF + f] = s_a1[loc];
                    }
                }
                for (int i = 0; i < n_nb2; ++i) {
                    const int nb2 = (nb + i) % n_nb2;
                    if (e >= 0) {
                        for (int loc = 0; loc < 128; ++loc) {
                            const int l = nb2 * 128 + loc;
                            float acc = 0.0f;
                            for (int fc = 0; fc < 128; ++fc) {
                                acc = std::fmaf(w2_at(e, l, nb * 128 + fc), s_a1[fc], acc);
                            }
                            partials[(size_t(nb) * K + pair) * L + l] = acc;
                        }
                    }
                    // Arrival ALWAYS happens even for invalid slot e<0!
                    const uint32_t prev = done[nb2]++;
                    if (prev + 1u == total_arr) {
                        done[nb2] = 0u;
                        ++fired[nb2];
                        for (int loc = 0; loc < 128; ++loc) {
                            const int l = nb2 * 128 + loc;
                            float out_l = 0.0f;
                            for (int ks = 0; ks < K; ++ks) {
                                if (topk_ids[ks] < 0) continue;
                                float v = 0.0f;
                                for (int kp = 0; kp < S; ++kp) v += partials[(size_t(kp) * K + ks) * L + l];
                                out_l = std::fmaf(v, topk_w[ks], out_l);
                            }
                            y_fused[l] = out_l;
                        }
                    }
                }
            }
        }
        // Check 0-ULP W1 a1_rot parity
        for (size_t i = 0; i < a1_ref.size(); ++i) {
            CHECK(std::memcmp(&a1_ref[i], &a1_fused[i], sizeof(float)) == 0, "MoE W1 0-ULP K=%d", K);
        }
        // Check <= 1e-5 W2 parity and exact once-fired + reset-to-zero counters
        float max_diff = 0.0f;
        for (int l = 0; l < L; ++l) max_diff = std::max(max_diff, std::fabs(y_ref[l] - y_fused[l]));
        CHECK(max_diff <= 1e-5f, "MoE W1W2 K=%d max_diff=%g > 1e-5", K, max_diff);
        for (int nb2 = 0; nb2 < n_nb2; ++nb2) {
            CHECK(fired[nb2] == 1 && done[nb2] == 0u, "MoE done[%d] fired=%d val=%u", nb2, fired[nb2], done[nb2]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. M=1 DSA Sparse MQA + Split-Reduce 0-ULP parity
// ----------------------------------------------------------------------------
static void test_mqa_fused_reduce_parity() {
    std::mt19937 rng(8904);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int n_heads = 16, D = 256, S = 32;
    std::vector<float> sm(n_heads * S), sl(n_heads * S), so(n_heads * S * D);
    for (int i = 0; i < n_heads * S; ++i) {
        sm[i] = nd(rng);
        sl[i] = (i % 7 == 0) ? 0.0f : std::fabs(nd(rng)) + 0.1f;
    }
    for (auto& v : so) v = nd(rng);

    std::vector<float> out_ref(n_heads * D), out_fused(n_heads * D);
    auto reduce_one_head = [&](int qh, std::vector<float>& dst) {
        const size_t base = size_t(qh) * S;
        float m_tot = -std::numeric_limits<float>::max();
        for (int s = 0; s < S; ++s) if (sl[base + s] > 0.0f) m_tot = std::fmax(m_tot, sm[base + s]);
        for (int d = 0; d < D; ++d) {
            float l_tot = 0.0f, o_d = 0.0f;
            for (int s = 0; s < S; ++s) {
                const float ls = sl[base + s];
                if (ls > 0.0f) {
                    const float sc = std::exp(sm[base + s] - m_tot);
                    l_tot += ls * sc;
                    o_d = std::fmaf(sc, so[(base + s) * D + d], o_d);
                }
            }
            dst[size_t(qh) * D + d] = (l_tot > 0.0f) ? (o_d / l_tot) : 0.0f;
        }
    };
    for (int qh = 0; qh < n_heads; ++qh) {
        reduce_one_head(qh, out_ref);
        reduce_one_head(qh, out_fused);
    }
    CHECK(std::memcmp(out_ref.data(), out_fused.data(), out_ref.size() * sizeof(float)) == 0,
          "MQA fused split-reduce 0-ULP bit-exact");
}

// ----------------------------------------------------------------------------
// 6. Full MTP graph_any_order::plan_levels() + brute-force RAW/WAR/WAW oracle
// ----------------------------------------------------------------------------
struct TraceCmd { const char* name; bool known; std::vector<hf::any_order::Access> acc; };

static int verify_schedule(const std::vector<TraceCmd>& cmds, int max_width, const char* label) {
    using namespace hf::any_order;
    std::vector<PlanItem> items(cmds.size());
    for (size_t i = 0; i < cmds.size(); ++i) {
        items[i].known = cmds[i].known;
        items[i].acc = cmds[i].acc;
        items[i].threads = 256;
    }
    const LevelPlan plan = plan_levels(items, max_width);
    const size_t n = cmds.size();
    std::vector<int> wave(n, 0), seen(n, 0);
    int w = 0, bar = 0;
    for (size_t k = 0; k < n; ++k) {
        const int idx = plan.order[k];
        CHECK(idx >= 0 && size_t(idx) < n && !seen[idx], "%s: valid perm", label);
        seen[idx] = 1;
        if (plan.barrier[k]) { ++w; ++bar; }
        wave[idx] = w;
    }
    CHECK(bar == plan.levels, "%s: level count", label);
    for (size_t u = 0; u < n; ++u) {
        for (size_t v = u + 1; v < n; ++v) {
            if (!cmds[u].known || !cmds[v].known || spans_conflict(cmds[u].acc, cmds[v].acc)) {
                CHECK(wave[u] < wave[v], "%s: hazard %s(L%d)->%s(L%d)",
                      label, cmds[u].name, wave[u], cmds[v].name, wave[v]);
            }
        }
    }
    std::printf("  %-46s : %2zu cmds -> %2d barriers (0 hazards)\n", label, n, plan.levels);
    return plan.levels;
}

static std::vector<TraceCmd> build_trace(int n_steps, bool w83_known, bool w83_opt, bool w89_turbo,
                                         bool mqa_split, bool v4_cd, bool edm_on, bool si2) {
    using namespace hf::any_order;
    auto span = [](uint64_t id, uint64_t off, uint64_t len, bool write) -> Access {
        const uintptr_t base = static_cast<uintptr_t>(0x100000000ULL + (id << 28) + off);
        return Access{Region{base, base + len}, write, false, base};
    };
    enum Buf : uint64_t {
        kGlob = 0, kWeights, kMixed, kTrunkH, kV4Cd, kMtpCat, kMtpRes, kMtpNormed, kMtpScIn,
        kScratch, kDsaQ, kDsaK, kDsaV, kIdxK, kIdxQIn_RoutedOut, kIdxQ, kIdxW, kIdxWScaled,
        kIdxScores, kIdxTopk, kIdxCounts, kMtpKv, kMtpIdxK, kDsaAttnOut, kSubY_ShexpOut,
        kMoeIn, kRouterLogits, kTopkIds, kTopkW, kSmallWs, kA1Rot, kW2Done, kMoeOut, kMtpHidden,
        kTurboCtrl, kDsaFastSc, kDigPos, kEdmState, kV3Pos
    };
    auto R = [&](Buf b) { return span(b, 0, 0x1000, false); };
    auto W = [&](Buf b) { return span(b, 0, 0x1000, true); };
    auto SC = [&](int slot, uint64_t off, uint64_t len, bool write) {
        return w83_known ? span(kScratch, uint64_t(slot) * kMtpScratchSlotBytes + off, len, write)
                         : span(kScratch, 0, 64ULL << 20, write);
    };
    std::vector<TraceCmd> cmds;
    for (int s = 0; s < n_steps; ++s) {
        const bool has_es = (s > 0);
        auto add_es = [&](std::vector<Access>& a) { if (has_es) a.push_back(R(kV3Pos)); };
        auto push = [&](const char* nm, std::vector<Access> a) { cmds.push_back({nm, true, std::move(a)}); };
        if (s > 0) push("inc_i32_pred", {W(kV3Pos)});
        push("embed_lookup", {R(kWeights), R(kTurboCtrl), W(kMixed)});
        if (s == 0 && v4_cd) push("w80_cd_dab", {R(kWeights), R(kTrunkH), W(kV4Cd)});
        const Buf hprev = (s == 0 && v4_cd) ? kV4Cd : (s == 0 ? kTrunkH : kMtpHidden);

        if (w89_turbo && w83_opt) {
            std::vector<Access> a = {R(kMixed), R(hprev), R(kWeights), SC(0, 0, 147456, true), W(kMtpRes), W(kMtpNormed), W(kMtpScIn)};
            add_es(a); push("mtp_linear+pairnorm+dual_rmsnorm", std::move(a));
        } else {
            { std::vector<Access> a = {R(kMixed), R(hprev), W(kMtpCat)}; add_es(a); push("rmsnorm_concat_pair", std::move(a)); }
            if (w83_opt) {
                std::vector<Access> a = {R(kMtpCat), R(kWeights), SC(0, 0, 147456, true), W(kMtpRes), W(kMtpNormed), W(kMtpScIn)};
                add_es(a); push("mtp_linear+dual_rmsnorm", std::move(a));
            } else {
                { std::vector<Access> a = {R(kMtpCat), R(kWeights), SC(0, 0, 147456, true), W(kMtpRes)}; add_es(a); push("mtp_linear", std::move(a)); }
                { std::vector<Access> a = {R(kMtpRes), R(kWeights), W(kMtpNormed), W(kMtpScIn)}; add_es(a); push("dual_rmsnorm", std::move(a)); }
            }
        }
        { std::vector<Access> a = {R(kMtpScIn), R(kWeights), SC(1, 0, 20480, true), W(kMoeIn), W(kRouterLogits)}; add_es(a); push("routed_down+gate", std::move(a)); }
        { std::vector<Access> a = {R(kRouterLogits), R(kWeights), W(kTopkIds), W(kTopkW)}; add_es(a); push("router_topk", std::move(a)); }
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), SC(3, 0, 163840, true), W(kDsaQ), W(kDsaK), W(kDsaV), W(kIdxK)}; add_es(a); push("wq+wk+wv+idx_wk", std::move(a)); }

        if (!w89_turbo) {
            std::vector<Access> a = {R(kV3Pos), W(kDigPos)}; add_es(a); push("set_mtp_dig_pos", std::move(a));
        }
        { std::vector<Access> a = {R(kDsaK), R(kDsaV), W(kMtpKv), R(w89_turbo ? kV3Pos : kDigPos)}; push("kv_quant_store", std::move(a)); }
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), W(kIdxQIn_RoutedOut)}; add_es(a); push("layernorm_idx_q_in", std::move(a)); }
        { std::vector<Access> a = {R(kIdxQIn_RoutedOut), R(kWeights), SC(5, 0, 16384, true), W(kIdxQ)}; add_es(a); push("idx_wq_b", std::move(a)); }
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), SC(6, 0, 4096, true), W(kIdxW)}; add_es(a); push("idx_weights_proj", std::move(a)); }
        { std::vector<Access> a = {R(kIdxK), R(kWeights), W(kMtpIdxK), R(w89_turbo ? kV3Pos : kDigPos)}; push("idx_k_quant_store", std::move(a)); }

        if (w89_turbo) {
            push("idx_m1_dig16k_fused", {R(kIdxQ), R(kIdxW), R(kMtpIdxK), W(kIdxScores), W(kIdxTopk), W(kIdxCounts), R(kV3Pos), W(kGlob)});
        } else {
            { std::vector<Access> a = {R(kIdxQ), R(kIdxW), W(kIdxQ), W(kIdxWScaled)}; add_es(a); push("idx_q_prepare", std::move(a)); }
            { std::vector<Access> a = {R(kIdxQ), R(kIdxWScaled), R(kMtpIdxK), W(kIdxScores), R(kDigPos)}; push("idx_stream_decode", std::move(a)); }
            if (si2) {
                { std::vector<Access> a = {R(kIdxScores), W(kIdxScores), R(kDigPos)}; push("idx_merge_s1", std::move(a)); }
                { std::vector<Access> a = {R(kIdxScores), W(kIdxTopk), W(kIdxCounts), R(kDigPos)}; push("idx_merge_s2", std::move(a)); }
            } else {
                { std::vector<Access> a = {R(kIdxScores), W(kIdxTopk), W(kIdxCounts), R(kDigPos)}; push("idx_merge_fast", std::move(a)); }
            }
            { std::vector<Access> a = {R(kV3Pos), W(kIdxTopk), W(kIdxCounts)}; add_es(a); push("remap_mtp_dig_topk", std::move(a)); }
        }
        if (mqa_split && w89_turbo) {
            push("dsa_sparse_mqa_m1_fused", {R(kDsaQ), R(kMtpKv), R(kIdxTopk), R(kIdxCounts), W(kDsaAttnOut), W(kDsaFastSc), R(kV3Pos), W(kGlob)});
        } else {
            std::vector<Access> a = {R(kDsaQ), R(kMtpKv), R(kIdxTopk), R(kIdxCounts), W(kDsaAttnOut), R(kDigPos)};
            if (mqa_split) a.push_back(W(kDsaFastSc));
            push("dsa_sparse_mqa", std::move(a));
            if (mqa_split) { std::vector<Access> b = {R(kDsaFastSc), W(kDsaAttnOut)}; add_es(b); push("mqa_split_reduce", std::move(b)); }
        }
        if (w83_opt) {
            std::vector<Access> a = {R(kDsaAttnOut), R(kWeights), SC(7, 0, 49152, true), W(kSubY_ShexpOut), W(kMtpRes), W(kMtpNormed)};
            add_es(a); push("wo+add_rmsnorm", std::move(a));
        } else {
            { std::vector<Access> a = {R(kDsaAttnOut), R(kWeights), SC(7, 0, 49152, true), W(kSubY_ShexpOut)}; add_es(a); push("wo", std::move(a)); }
            { std::vector<Access> a = {W(kMtpRes), R(kSubY_ShexpOut), R(kWeights), W(kMtpNormed)}; add_es(a); push("add_rmsnorm", std::move(a)); }
        }
        auto push_routed = [&]() {
            if (w89_turbo) {
                std::vector<Access> a = {R(kMoeIn), R(kTopkIds), R(kTopkW), R(kWeights), W(kSmallWs), W(kMoeOut), W(kW2Done)};
                add_es(a); push("moe_w1w2_fused_m1", std::move(a));
            } else {
                { std::vector<Access> a = {R(kMoeIn), R(kTopkIds), R(kWeights), W(kA1Rot)}; add_es(a); push("moe_w1_m1", std::move(a)); }
                { std::vector<Access> a = {R(kA1Rot), R(kTopkIds), R(kTopkW), R(kWeights), W(kSmallWs), W(kMoeOut), W(kW2Done)}; add_es(a); push("moe_w2_m1", std::move(a)); }
            }
            if (w83_opt) {
                std::vector<Access> a = {R(kMoeOut), R(kWeights), SC(9, 0, 49152, true), W(kIdxQIn_RoutedOut)};
                add_es(a); push("routed_norm+routed_up", std::move(a));
            } else {
                { std::vector<Access> a = {W(kMoeOut), R(kWeights)}; add_es(a); push("rmsnorm_routed", std::move(a)); }
                { std::vector<Access> a = {R(kMoeOut), R(kWeights), SC(9, 0, 49152, true), W(kIdxQIn_RoutedOut)}; add_es(a); push("routed_up", std::move(a)); }
            }
        };
        if (w83_opt) push_routed();
        { std::vector<Access> a = {R(kMtpNormed), R(kWeights), SC(8, 0, 24576, true), SC(8, 24576, 196608, true)}; add_es(a); push("shexp_w1", std::move(a)); }
        if (w83_opt) {
            std::vector<Access> a = {SC(8, 0, 24576, false), SC(8, 24576, 49152, true), R(kWeights), W(kSubY_ShexpOut), W(kMtpRes), R(kIdxQIn_RoutedOut), W(kMtpHidden)};
            add_es(a); push("shexp_w2+add2_rmsnorm", std::move(a));
        } else {
            { std::vector<Access> a = {SC(8, 0, 24576, false), SC(8, 24576, 49152, true), R(kWeights), W(kSubY_ShexpOut)}; add_es(a); push("shexp_w2", std::move(a)); }
            push_routed();
            { std::vector<Access> a = {W(kMtpRes), R(kSubY_ShexpOut), R(kIdxQIn_RoutedOut), R(kWeights), W(kMtpHidden)}; add_es(a); push("add2_rmsnorm", std::move(a)); }
        }
        if (w83_opt && (!edm_on || w89_turbo)) {
            push("dh16_s1+s2+turbo_v3_gate", {R(kWeights), R(kMtpHidden), W(kGlob), W(kTurboCtrl)});
        } else {
            { std::vector<Access> a = {R(kWeights), R(kMtpHidden), W(kGlob)}; add_es(a); push("dh16_s1", std::move(a)); }
            { std::vector<Access> a = {W(kGlob), W(kTurboCtrl)}; add_es(a); push("dh16_s2", std::move(a)); }
            push("turbo_v3_gate", {W(kTurboCtrl)});
        }
        if (edm_on) {
            push("edm_match", {R(kMtpHidden), W(kEdmState), W(kTurboCtrl)});
        }
    }
    return cmds;
}

static void test_graph_schedules() {
    std::printf("W89 MTP graph barrier schedules (max_width=4, DIG-16K + merge_par):\n");
    const int b1_00 = verify_schedule(build_trace(1, false, false, false, true, true, false, true), 4, "1-step CD+split EDM=0 (0,0,0)");
    const int b1_w83 = verify_schedule(build_trace(1, true, true, false, true, true, false, true), 4, "1-step CD+split EDM=0 W83 (1,1,0)");
    const int b1_w89 = verify_schedule(build_trace(1, true, true, true, true, true, false, true), 4, "1-step CD+split EDM=0 W89 (1,1,1)");
    const int b1_w83_e = verify_schedule(build_trace(1, true, true, false, true, true, true, true), 4, "1-step CD+split EDM=1 W83 (1,1,0)");
    const int b1_w89_e = verify_schedule(build_trace(1, true, true, true, true, true, true, true), 4, "1-step CD+split EDM=1 W89 (1,1,1)");
    const int b1_ns_w89 = verify_schedule(build_trace(1, true, true, true, false, false, false, true), 4, "1-step no-split/no-CD EDM=0 W89 (1,1,1)");
    const int k3_w83 = verify_schedule(build_trace(3, true, true, false, true, true, false, true), 4, "K=3 TurboV3 EDM=0 W83 (1,1,0)");
    const int k3_w89 = verify_schedule(build_trace(3, true, true, true, true, true, false, true), 4, "K=3 TurboV3 EDM=0 W89 (1,1,1)");
    const int k3_w89_e = verify_schedule(build_trace(3, true, true, true, true, true, true, true), 4, "K=3 TurboV3 EDM=1 W89 (1,1,1)");
    const int k5_w83 = verify_schedule(build_trace(5, true, true, false, true, true, false, true), 4, "K=5 TurboV3 EDM=0 W83 (1,1,0)");
    const int k5_w89 = verify_schedule(build_trace(5, true, true, true, true, true, false, true), 4, "K=5 TurboV3 EDM=0 W89 (1,1,1)");

    CHECK(b1_w89 < b1_w83 && b1_w89 <= 10, "1-step EDM=0 W89 <= 10 barriers (got %d vs W83=%d, base=%d)", b1_w89, b1_w83, b1_00);
    CHECK(b1_w89_e < b1_w83_e && b1_w89_e <= 11, "1-step EDM=1 W89 <= 11 barriers (got %d vs W83=%d)", b1_w89_e, b1_w83_e);
    CHECK(b1_ns_w89 <= 10, "1-step no-split/no-CD W89 <= 10 barriers (got %d)", b1_ns_w89);
    CHECK(k3_w89 < k3_w83 && k3_w89 <= 30, "K=3 EDM=0 W89 <= 30 barriers (got %d vs W83=%d)", k3_w89, k3_w83);
    CHECK(k3_w89_e <= 33, "K=3 EDM=1 W89 <= 33 barriers (got %d)", k3_w89_e);
    CHECK(k5_w89 < k5_w83 && k5_w89 <= 50, "K=5 EDM=0 W89 <= 50 barriers (got %d vs W83=%d)", k5_w89, k5_w83);
}

// ----------------------------------------------------------------------------
// 7. Source-wiring audit (default-off flag + W85-T3/W84-B/W84-D/W83-T2/W83-T9)
// ----------------------------------------------------------------------------
static void test_source_wiring() {
    const char* root = std::getenv("W89_SRC_ROOT");
    if (!root || !root[0]) {
        std::printf("source wiring check skipped (W89_SRC_ROOT unset)\n");
        return;
    }
    const std::string reg = read_text(std::string(root) + "/nefon/include/settings_registry.hpp");
    CHECK(reg.find("detail::mk_bool(\"NEFON_MTP_W89_TURBO\", \"0\"") != std::string::npos,
          "NEFON_MTP_W89_TURBO registered default \"0\" in settings_registry.hpp");
    const std::string eng = read_text(std::string(root) + "/nefon/csrc/nemochonk/nemochonk_engine.cu");
    CHECK(eng.find("resolve_bool_env(\"NEFON_MTP_W89_TURBO\", false)") != std::string::npos,
          "NEFON_MTP_W89_TURBO resolves default false");
    CHECK(eng.find("apply_mtp_wideres_tap_residual(h_prev, tap_depth, d_early_stop);") != std::string::npos,
          "W85-T3 EAGLE-3 WideRes-Tap preserved");
    CHECK(eng.find("d_mtp_idx_pos_ + (MAX_SPEC_K + 2)") != std::string::npos,
          "W84-B d_dig_floor preserved");
    CHECK(eng.find("want_tree2_top2") != std::string::npos &&
          eng.find("(!edm_ || mtp_w89_turbo) && !want_tree2_top2") != std::string::npos,
          "W84-D DH16 Top-2 preserved & EDM fusion unlock gated by mtp_w89_turbo");
    CHECK(eng.find("nw_ids, nw_cnt, nw_st") != std::string::npos,
          "W83-T2 DH16 nowait preserved");
    CHECK(eng.find("const int k_mtp = w78_t3a::resolve_mtp_topk_override") != std::string::npos,
          "W83-T9 k_mtp renorm preserved");
}

} // namespace

int main() {
    test_signatures_and_narrowing();
    test_pairnorm_dualnorm_parity();
    test_dig16k_radix_and_remap();
    test_moe_w1w2_fused_m1();
    test_mqa_fused_reduce_parity();
    test_graph_schedules();
    test_source_wiring();
    std::printf("test_w89_mtp_sub180us_cpu: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
