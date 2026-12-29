// Wave-73 Track 3 CPU test (0% GPU):
//   1. W2 IU8 BM=256 vs BM=128 geometry, env bool parsing, and bucket eligibility matrix.
//   2. PAIRS=1 vs PAIRS=2 plan-entry bounds safety (ASan catches any u+1 read on single-tile inputs).
//   3. Per-row and per-64-column symmetric INT8 quant/dequant + ZW/SW centering error bounds.
//   4. Patch-F NEFON_KV_NATIVE_PIN_NONCOHERENT host/GPU coherence state machine & SbFfnGraphKey flag.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kHipHostMallocMapped = 0x02u;
constexpr uint32_t kHipHostMallocNonCoherent = 0x80000000u;
constexpr float kExl3Mul1KinvF32 = 0.00676727294921875f;  // match 4 * kinv = 0.027069091796875f
constexpr float kExl3Mul1SwU8F32 = 4.0f * kExl3Mul1KinvF32;
constexpr float kExl3Mul1ZwU8F32 = 127.69219f;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

bool parse_bool_ci(const char* s, bool def_val = false) {
    if (!s || s[0] == '\0') return def_val;
    auto eq_ci = [](const char* a, const char* b) -> bool {
        while (*a && *b) {
            unsigned char ca = static_cast<unsigned char>(*a++);
            unsigned char cb = static_cast<unsigned char>(*b++);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(s, "0") || eq_ci(s, "false") || eq_ci(s, "off") || eq_ci(s, "no")) return false;
    if (eq_ci(s, "1") || eq_ci(s, "true") || eq_ci(s, "on") || eq_ci(s, "yes")) return true;
    return s[0] != '0';
}

struct W2EnvState {
    const char* w2_iu8;
    const char* w2_iu8_all;
    bool is_gfx12;
    bool epi2_en;
};

bool w2_bm256_eligible(const W2EnvState& env, int FF, int L, int E, int grid_u,
                       int out_mode, bool has_topk_w, int K) {
    const bool all_en = parse_bool_ci(env.w2_iu8_all, false);
    const bool iu8_en = parse_bool_ci(env.w2_iu8, false) || all_en;
    if (!iu8_en || env.is_gfx12 || !env.epi2_en) return false;
    if (FF != 4096 || L != 768 || E <= 0 || grid_u <= 0) return false;
    if (out_mode < 0 || out_mode > 3) return false;
    if (out_mode == 3 && (!has_topk_w || K <= 0)) return false;
    return true;
}

bool w2_bm128_eligible(const W2EnvState& env, int FF, int L, int E, int grid_u,
                       int out_mode, bool has_topk_w, int K) {
    return parse_bool_ci(env.w2_iu8_all, false) &&
           w2_bm256_eligible(env, FF, L, E, grid_u, out_mode, has_topk_w, K);
}

template <int BM, bool PER_KB, bool FOLD>
constexpr bool check_w2_geometry() {
    static_assert(BM == 256 || BM == 128);
    static_assert(!FOLD || (PER_KB && BM == 256));
    constexpr int T = (BM == 256 && PER_KB && !FOLD) ? 1024 : 512;
    constexpr int WAVES = T / 32;
    constexpr int WPN = WAVES / 8;
    constexpr int SUB = 32 / WAVES;
    constexpr int PAIRS = BM / 128;
    constexpr int STRIPS = BM / (16 * (WAVES / 2));
    constexpr int A_ROWS = T / 4;
    constexpr int A_PASS = BM / A_ROWS;
    constexpr int EP_RW = 128 / WAVES;
    static_assert(16 * (WAVES / 2) * STRIPS == BM);
    static_assert(8 * WPN * SUB == 32);
    static_assert(A_ROWS * A_PASS == BM);
    static_assert(EP_RW * WAVES == 128);
    static_assert((PAIRS == 1 && STRIPS == 1 && A_PASS == 1) || PAIRS == 2);
    return true;
}

static_assert(check_w2_geometry<256, false, false>());
static_assert(check_w2_geometry<256, true, false>());
static_assert(check_w2_geometry<256, true, true>());
static_assert(check_w2_geometry<128, false, false>());
static_assert(check_w2_geometry<128, true, false>());

void test_eligibility_and_bool_parsing() {
    check(!parse_bool_ci(nullptr), "null bool defaults false");
    check(!parse_bool_ci(""), "empty bool defaults false");
    check(!parse_bool_ci("0") && !parse_bool_ci("false") && !parse_bool_ci("FALSE") &&
          !parse_bool_ci("off") && !parse_bool_ci("no"), "falsy strings parse false");
    check(parse_bool_ci("1") && parse_bool_ci("true") && parse_bool_ci("TRUE") &&
          parse_bool_ci("on") && parse_bool_ci("YES"), "truthy strings parse true");

    const W2EnvState off{"0", "0", false, true};
    check(!w2_bm256_eligible(off, 4096, 768, 256, 32, 2, true, 8), "default off disables bm256");
    check(!w2_bm128_eligible(off, 4096, 768, 256, 32, 2, true, 8), "default off disables bm128");

    const W2EnvState legacy_on{"1", "0", false, true};
    check(w2_bm256_eligible(legacy_on, 4096, 768, 256, 32, 2, true, 8), "W2_IU8=1 enables bm256");
    check(!w2_bm128_eligible(legacy_on, 4096, 768, 256, 32, 2, true, 8), "W2_IU8=1 alone keeps bm128 off");

    const W2EnvState all_on{"0", "1", false, true};
    check(w2_bm256_eligible(all_on, 4096, 768, 256, 32, 2, true, 8), "W2_IU8_ALL=1 enables bm256");
    check(w2_bm128_eligible(all_on, 4096, 768, 256, 32, 2, true, 8), "W2_IU8_ALL=1 enables bm128");

    const W2EnvState both_false{"false", "FALSE", false, true};
    check(!w2_bm256_eligible(both_false, 4096, 768, 256, 32, 2, true, 8), "false strings disable bm256");
    check(!w2_bm128_eligible(both_false, 4096, 768, 256, 32, 2, true, 8), "false strings disable bm128");

    const W2EnvState gfx12{"1", "1", true, true};
    check(!w2_bm256_eligible(gfx12, 4096, 768, 256, 32, 2, true, 8), "gfx12 rejected");
    check(!w2_bm128_eligible(gfx12, 4096, 768, 256, 32, 2, true, 8), "gfx12 rejected for bm128");

    const W2EnvState no_epi2{"1", "1", false, false};
    check(!w2_bm256_eligible(no_epi2, 4096, 768, 256, 32, 2, true, 8), "epi2=0 rejected");
    check(!w2_bm128_eligible(no_epi2, 4096, 768, 256, 32, 2, true, 8), "epi2=0 rejected for bm128");

    check(!w2_bm128_eligible(all_on, 2048, 768, 256, 32, 2, true, 8), "bad FF rejected");
    check(!w2_bm128_eligible(all_on, 4096, 1024, 256, 32, 2, true, 8), "bad L rejected");
    check(!w2_bm128_eligible(all_on, 4096, 768, 0, 32, 2, true, 8), "E<=0 rejected");
    check(!w2_bm128_eligible(all_on, 4096, 768, 256, 0, 2, true, 8), "grid_u<=0 rejected");
    check(!w2_bm128_eligible(all_on, 4096, 768, 256, 32, -1, true, 8), "out_mode<0 rejected");
    check(!w2_bm128_eligible(all_on, 4096, 768, 256, 32, 4, true, 8), "out_mode>3 rejected");
    check(!w2_bm128_eligible(all_on, 4096, 768, 256, 32, 3, false, 8), "out_mode=3 requires topk_w");
    check(!w2_bm128_eligible(all_on, 4096, 768, 256, 32, 3, true, 0), "out_mode=3 requires K>0");
    check(w2_bm128_eligible(all_on, 4096, 768, 256, 32, 3, true, 8), "out_mode=3 valid accepted");
}

template <int PAIRS>
int simulate_plan_rows(const int32_t* uniq_cnt, const int32_t* uniq_base,
                       const int32_t* uniq_pairs, int tile_m, int u,
                       std::vector<int>& out_pair_ids, std::vector<int>& out_bases) {
    out_pair_ids.clear();
    out_bases.clear();
    const int cnt0 = uniq_cnt[u];
    const int base0 = uniq_base[u];
    const int cnt1 = (PAIRS == 2) ? uniq_cnt[u + 1] : 0;
    const int base1 = (PAIRS == 2) ? uniq_base[u + 1] : base0;
    const int total_r = cnt0 + ((PAIRS == 2 && cnt1 > 0) ? cnt1 : 0);
    for (int rr = 0; rr < total_r; ++rr) {
        const bool is_t1 = (PAIRS == 2) && (rr >= cnt0);
        const int p = is_t1 ? 1 : 0;
        const int r = is_t1 ? (rr - cnt0) : rr;
        const int base = is_t1 ? base1 : base0;
        out_pair_ids.push_back(uniq_pairs[(u + p) * tile_m + r]);
        out_bases.push_back(base);
    }
    return total_r;
}

void test_pairs_bounds_safety() {
    constexpr int kTileM = 128;
    // Exact 1-entry allocations: under ASan any accidental u+1 access crashes immediately.
    for (int cnt0 : {1, 63, 64, 65, 127, 128}) {
        std::vector<int32_t> uniq_cnt(1, cnt0);
        std::vector<int32_t> uniq_base(1, 32);
        std::vector<int32_t> uniq_pairs(kTileM, -1);
        for (int r = 0; r < cnt0; ++r) uniq_pairs[r] = 1000 + r;
        std::vector<int> ids, bases;
        const int total = simulate_plan_rows<1>(
            uniq_cnt.data(), uniq_base.data(), uniq_pairs.data(), kTileM, 0, ids, bases);
        check(total == cnt0, "PAIRS=1 visits exactly cnt0 rows");
        bool ok = (static_cast<int>(ids.size()) == cnt0);
        for (int r = 0; r < cnt0; ++r) {
            if (ids[r] != 1000 + r || bases[r] != 32) ok = false;
        }
        check(ok, "PAIRS=1 maps only tile u entries");
    }

    // PAIRS=2 spans entry u and u+1 cleanly (full pair and partial tail pair).
    for (int cnt1 : {1, 37, 128}) {
        std::vector<int32_t> uniq_cnt = {128, cnt1};
        std::vector<int32_t> uniq_base = {0, 128};
        std::vector<int32_t> uniq_pairs(2 * kTileM, -1);
        for (int r = 0; r < 128; ++r) uniq_pairs[r] = 2000 + r;
        for (int r = 0; r < cnt1; ++r) uniq_pairs[kTileM + r] = 3000 + r;
        std::vector<int> ids, bases;
        const int total = simulate_plan_rows<2>(
            uniq_cnt.data(), uniq_base.data(), uniq_pairs.data(), kTileM, 0, ids, bases);
        check(total == 128 + cnt1, "PAIRS=2 visits cnt0 + cnt1 rows");
        check(ids[0] == 2000 && bases[0] == 0 && ids[128] == 3000 && bases[128] == 128,
              "PAIRS=2 maps both slots correctly");
    }
}

struct QuantErrorStats {
    double snr_db;
    double max_abs_err;
};

QuantErrorStats eval_w2_iu8_quant(const std::vector<float>& x, const std::vector<uint8_t>& wu8,
                                  int group_cols) {
    const int K = static_cast<int>(x.size());
    assert(K == 4096 && static_cast<int>(wu8.size()) == K);
    assert(K % group_cols == 0);
    // Exact FP32 reference using the U8 codebook centered at ZW and scaled by SW.
    double ref = 0.0;
    double sig2 = 0.0;
    for (int k = 0; k < K; ++k) {
        const float w_f = kExl3Mul1SwU8F32 * (static_cast<float>(wu8[k]) - kExl3Mul1ZwU8F32);
        ref += static_cast<double>(x[k]) * static_cast<double>(w_f);
    }
    sig2 = ref * ref;

    // Simulate integer WMMA dot + ZW zero-point subtraction per group.
    double got = 0.0;
    int64_t worst_group_acc = 0;
    for (int g0 = 0; g0 < K; g0 += group_cols) {
        float mx = 0.0f;
        for (int k = g0; k < g0 + group_cols; ++k) {
            mx = std::fmax(mx, std::fabs(x[k]));
        }
        const float sx = mx * (1.0f / 127.0f);
        const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int32_t acc = 0;
        int32_t rsum = 0;
        for (int k = g0; k < g0 + group_cols; ++k) {
            const int32_t q = std::max(-127, std::min(127, static_cast<int32_t>(std::nearbyint(x[k] * inv_s))));
            rsum += q;
            acc += q * static_cast<int32_t>(wu8[k]);
        }
        worst_group_acc = std::max<int64_t>(worst_group_acc, std::llabs(acc));
        const float corr = sx * (kExl3Mul1ZwU8F32 * static_cast<float>(rsum));
        got += static_cast<double>(std::fma(sx, static_cast<float>(acc), -corr));
    }
    got *= static_cast<double>(kExl3Mul1SwU8F32);
    check(worst_group_acc <= std::numeric_limits<int32_t>::max(), "int32 accumulator stays in range");
    const double err = std::fabs(got - ref);
    const double snr = (err > 0.0 && sig2 > 0.0) ? (10.0 * std::log10(sig2 / (err * err))) : 120.0;
    return {snr, err};
}

void test_quant_error_bounds() {
    // 1. Worst-case int32 bound: 4096 * 127 * 255 = 132,648,960 << 2,147,483,647.
    constexpr int64_t kMaxDot = 4096LL * 127LL * 255LL;
    check(kMaxDot == 132648960LL && kMaxDot < std::numeric_limits<int32_t>::max(),
          "W2 FF=4096 worst-case INT32 dot fits comfortably");

    // 2. Zero row produces exact zero output with no NaN/Inf.
    std::vector<float> zero_x(4096, 0.0f);
    std::vector<uint8_t> weights(4096, 128u);
    const auto zst = eval_w2_iu8_quant(zero_x, weights, 4096);
    check(zst.max_abs_err == 0.0 && std::isfinite(zst.snr_db), "zero row exact zero");

    // 3. Random Gaussian activation rows: verify per-row and per-64-col accuracy bounds.
    std::mt19937 rng(0x57373u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> wd(0, 255);
    double sum_err2_row = 0.0, sum_err2_kb = 0.0, sum_sig2 = 0.0;
    for (int row = 0; row < 64; ++row) {
        std::vector<float> x(4096);
        std::vector<uint8_t> w(4096);
        double ref = 0.0;
        for (int k = 0; k < 4096; ++k) {
            x[k] = nd(rng);
            w[k] = static_cast<uint8_t>(wd(rng));
            ref += static_cast<double>(x[k]) *
                   static_cast<double>(kExl3Mul1SwU8F32 * (static_cast<float>(w[k]) - kExl3Mul1ZwU8F32));
        }
        const auto st_row = eval_w2_iu8_quant(x, w, 4096);
        const auto st_kb = eval_w2_iu8_quant(x, w, 64);
        sum_err2_row += st_row.max_abs_err * st_row.max_abs_err;
        sum_err2_kb += st_kb.max_abs_err * st_kb.max_abs_err;
        sum_sig2 += ref * ref;
    }
    const double snr_row = 10.0 * std::log10(sum_sig2 / sum_err2_row);
    const double snr_kb = 10.0 * std::log10(sum_sig2 / sum_err2_kb);
    check(snr_row > 30.0, "per-row W2 IU8 SNR > 30 dB on Gaussian inputs");
    check(snr_kb > 35.0, "per-64-col W2 IU8 SNR > 35 dB on Gaussian inputs");

    // 4. Outlier spike row: per-64-col MUST beat per-row quantization dramatically.
    std::vector<float> spk_x(4096);
    std::vector<uint8_t> spk_w(4096);
    double spk_err2_row = 0.0, spk_err2_kb = 0.0;
    for (int row = 0; row < 32; ++row) {
        for (int k = 0; k < 4096; ++k) {
            spk_x[k] = nd(rng) * ((k < 64) ? 16.0f : 1.0f);
            spk_w[k] = static_cast<uint8_t>(wd(rng));
        }
        const auto r = eval_w2_iu8_quant(spk_x, spk_w, 4096);
        const auto kb = eval_w2_iu8_quant(spk_x, spk_w, 64);
        spk_err2_row += r.max_abs_err * r.max_abs_err;
        spk_err2_kb += kb.max_abs_err * kb.max_abs_err;
    }
    check(spk_err2_kb < spk_err2_row, "per-64-col beats per-row on outlier activations");
}

struct PatchFSim {
    bool pin_env = false;
    bool noncoherent_env = false;
    bool native_linux = true;
    bool batch_slab = false;
    bool driver_refuse = false;
    bool ddr5_index_only = false;

    uint32_t last_alloc_flags = 0;
    bool d_ptr_valid = false;
    bool writes_pending = false;
    bool noncoherent_active = false;
    int stream_syncs = 0;
    int device_syncs = 0;
    int cpu_fences = 0;

    void alloc_pool() {
        d_ptr_valid = false;
        noncoherent_active = false;
        last_alloc_flags = 0;
        if (!pin_env || !native_linux || batch_slab) return;
        uint32_t flags = kHipHostMallocMapped;
        bool nc = false;
        if (noncoherent_env) {
            flags |= kHipHostMallocNonCoherent;
            nc = true;
        }
        last_alloc_flags = flags;
        if (driver_refuse) return;
        d_ptr_valid = true;
        noncoherent_active = nc;
    }

    void sync_for_cpu() {
        const bool nc = d_ptr_valid && noncoherent_env;
        if (nc) {
            ++device_syncs;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            ++cpu_fences;
        } else {
            ++stream_syncs;
        }
        writes_pending = false;
    }

    void kv_native_wait() {
        if (!writes_pending) return;
        sync_for_cpu();
    }

    void gpu_write_rows() {
        if (d_ptr_valid) writes_pending = true;
    }

    void cpu_write_rows() {
        if (d_ptr_valid && noncoherent_env) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            ++cpu_fences;
        }
    }

    void mflashkv_issue_lookahead() {
        if (d_ptr_valid && noncoherent_env && writes_pending && !ddr5_index_only) {
            kv_native_wait();
        }
    }
};

void test_patch_f_noncoherent_invariants() {
    // Coherent default.
    PatchFSim c;
    c.pin_env = true;
    c.noncoherent_env = false;
    c.alloc_pool();
    check(c.d_ptr_valid && c.last_alloc_flags == kHipHostMallocMapped && !c.noncoherent_active,
          "default NEFON_KV_NATIVE_PIN=1 stays coherent");
    c.gpu_write_rows();
    c.kv_native_wait();
    check(!c.writes_pending && c.stream_syncs == 1 && c.device_syncs == 0,
          "coherent kv_native_wait uses stream sync only");

    // Non-coherent opt-in.
    PatchFSim nc;
    nc.pin_env = true;
    nc.noncoherent_env = true;
    nc.alloc_pool();
    check(nc.d_ptr_valid &&
          nc.last_alloc_flags == (kHipHostMallocMapped | kHipHostMallocNonCoherent) &&
          nc.noncoherent_active,
          "NEFON_KV_NATIVE_PIN_NONCOHERENT=1 ORs hipHostMallocNonCoherent");

    nc.gpu_write_rows();
    nc.mflashkv_issue_lookahead();
    check(!nc.writes_pending && nc.device_syncs == 1 && nc.cpu_fences == 1,
          "mflashkv lookahead flushes noncoherent GPU writes when !ddr5_index_only");

    nc.ddr5_index_only = true;
    nc.gpu_write_rows();
    nc.mflashkv_issue_lookahead();
    check(nc.writes_pending && nc.device_syncs == 1,
          "mflashkv index-only skips mid-decode device sync");

    nc.kv_native_wait();
    check(!nc.writes_pending && nc.device_syncs == 2 && nc.cpu_fences == 2,
          "noncoherent kv_native_wait performs device sync + seq_cst fence");

    nc.cpu_write_rows();
    check(nc.cpu_fences == 3, "noncoherent CPU write emits seq_cst fence");

    // Driver refusal fallback cleanly clears d_ptr_valid and noncoherent_active.
    PatchFSim ref;
    ref.pin_env = true;
    ref.noncoherent_env = true;
    ref.driver_refuse = true;
    ref.alloc_pool();
    check(!ref.d_ptr_valid && !ref.noncoherent_active, "driver refusal falls back to mmap cleanly");

    // Graph key w2_i8 toggles when NEFON_EXL3_MOE_PF_W2_IU8_ALL flips.
    auto graph_w2_i8 = [](const char* w2, const char* w2_all) {
        return parse_bool_ci(w2, false) || parse_bool_ci(w2_all, false);
    };
    check(!graph_w2_i8("0", "0") && graph_w2_i8("1", "0") &&
          graph_w2_i8("0", "1") && graph_w2_i8("1", "1"),
          "SbFfnGraphKey::w2_i8 tracks both W2_IU8 and W2_IU8_ALL");
}

}  // namespace

int main() {
    test_eligibility_and_bool_parsing();
    test_pairs_bounds_safety();
    test_quant_error_bounds();
    test_patch_f_noncoherent_invariants();
    std::printf("test_w73_prefill_w2_iu8_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
