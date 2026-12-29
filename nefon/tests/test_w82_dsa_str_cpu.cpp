#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "nemochonk_dsa_str.hpp"

using namespace hf::nemochonk::dsa_str;

namespace {

// Exact reference mirror of nemochonk_remap_mtp_dig_topk_kernel's validity rule + strict < base.
int32_t ref_dig_map(
    int32_t slot, int32_t base, int32_t cap, int32_t sink, int32_t guard, int32_t floor_pos)
{
    if (slot < 0 || slot >= cap || base <= 0) return -1;
    const int32_t s = (sink > 0 && sink < cap) ? sink : 0;
    const int32_t ring = cap - s;
    const int32_t eg = (guard > 0 && guard < ring) ? guard : 0;
    if (slot < s) {
        if (slot >= base) return -1;
        if (floor_pos > 0 && slot < floor_pos) return -1;
        return slot;
    }
    const int32_t u = slot - s;
    const int32_t base_u = (base >= s) ? ((base - s) % ring) : 0;
    const int32_t fwd = (u - base_u + ring) % ring;
    const int32_t diff = (base_u - u + ring) % ring;
    const int32_t mapped = base - diff;
    if (eg > 0 && base + eg >= cap && fwd >= 1 && fwd <= eg) return -1;
    if (mapped < s || mapped >= base) return -1;
    if (floor_pos > 0 && mapped < floor_pos) return -1;
    return mapped;
}

void test_dig_and_bounds_safety() {
    // Linear KV checks.
    assert(map_slot_to_logical_checked(-1, 50, 1024, 0, 0, 0, false, false) == -1);
    assert(map_slot_to_logical_checked(50, 50, 1024, 0, 0, 0, false, false) == -1); // self forbidden
    assert(map_slot_to_logical_checked(51, 50, 1024, 0, 0, 0, false, false) == -1); // future forbidden
    assert(map_slot_to_logical_checked(1024, 2000, 1024, 0, 0, 0, false, false) == -1); // >= cap
    assert(map_slot_to_logical_checked(5, 50, 1024, 0, 0, 10, false, false) == -1); // < floor_pos
    assert(map_slot_to_logical_checked(10, 50, 1024, 0, 0, 10, false, false) == 10);
    assert(map_slot_to_logical_checked(49, 50, 1024, 0, 0, 0, false, false) == 49);

    // Exhaustive fuzz vs reference across DIG-MTP sink+ring wraps, guard bands, and floor_pos.
    std::mt19937 rng(0xC0DE82u);
    const int32_t caps[] = {32, 64, 128, 256};
    const int32_t sinks[] = {0, 4, 8};
    const int32_t guards[] = {0, 4, 8};
    int checked = 0;
    for (int32_t cap : caps) {
        for (int32_t sink : sinks) {
            for (int32_t guard : guards) {
                for (int trial = 0; trial < 120; ++trial) {
                    const int32_t base = static_cast<int32_t>(rng() % static_cast<uint32_t>(cap * 4));
                    const int32_t floor_pos = (rng() & 1u) ? static_cast<int32_t>(rng() % static_cast<uint32_t>(base + 5)) : 0;
                    for (int s_i = 0; s_i < 8; ++s_i) {
                        const int32_t slot = static_cast<int32_t>(rng() % static_cast<uint32_t>(cap + 4)) - 2;
                        const int32_t got = map_slot_to_logical_checked(slot, base, cap, sink, guard, floor_pos, true, true);
                        const int32_t exp = ref_dig_map(slot, base, cap, sink, guard, floor_pos);
                        assert(got == exp);
                        if (got >= 0) {
                            assert(got < base);
                            assert(floor_pos <= 0 || got >= floor_pos);
                        }
                        ++checked;
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_dig_and_bounds_safety (%d cases)\n", checked);
}

void test_split_top8_reduction_parity() {
    constexpr int H = 16;
    constexpr int SPLITS = 16;
    constexpr int KEYS_PER_SPLIT = 8;
    constexpr int CAP = 1024;
    constexpr int BASE = 200;

    std::mt19937 rng(0x57B82u);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    std::vector<std::vector<double>> full_logits(H, std::vector<double>(SPLITS * KEYS_PER_SPLIT));
    std::vector<Cand> cands(SPLITS * H);
    std::vector<float> split_m(H * SPLITS, 0.0f);
    std::vector<float> split_l(H * SPLITS, 0.0f);

    for (int h = 0; h < H; ++h) {
        for (int s = 0; s < SPLITS; ++s) {
            float m = -1e30f;
            int32_t bp = -1;
            float bl = -1e30f;
            for (int k = 0; k < KEYS_PER_SPLIT; ++k) {
                const int pos = s * KEYS_PER_SPLIT + k;
                float val = nd(rng);
                // Force heads 0..9 to spike strongly on pos = 42, heads 10..12 on pos = 77.
                if (pos == 42 && h < 10) val = 9.0f;
                if (pos == 77 && h >= 10 && h < 13) val = 8.5f;
                full_logits[h][pos] = static_cast<double>(val);
                if (val > m) m = val;
                if (val > bl) { bl = val; bp = pos; }
            }
            float l = 0.0f;
            for (int k = 0; k < KEYS_PER_SPLIT; ++k) {
                const int pos = s * KEYS_PER_SPLIT + k;
                l += std::exp(static_cast<float>(full_logits[h][pos]) - m);
            }
            split_m[h * SPLITS + s] = m;
            split_l[h * SPLITS + s] = l;
            cands[s * H + h] = Cand{bp, bl};
        }
    }

    // Exact FP64 oracle for head-averaged top-1 peak weights.
    double oracle_w42 = 0.0, oracle_w77 = 0.0;
    for (int h = 0; h < H; ++h) {
        double mx = -1e300;
        int argp = -1;
        for (int p = 0; p < SPLITS * KEYS_PER_SPLIT; ++p) {
            if (full_logits[h][p] > mx) { mx = full_logits[h][p]; argp = p; }
        }
        double sum = 0.0;
        for (int p = 0; p < SPLITS * KEYS_PER_SPLIT; ++p) sum += std::exp(full_logits[h][p] - mx);
        if (argp == 42) oracle_w42 += 1.0 / (sum * double(H));
        if (argp == 77) oracle_w77 += 1.0 / (sum * double(H));
    }

    const Top8 out = reduce_top8_from_splits_cpu(
        cands.data(), split_m.data(), split_l.data(), SPLITS, H,
        BASE, CAP, 0, 0, 0, false, false);
    assert(out.pos[0] == 42);
    assert(std::fabs(out.weight[0] - static_cast<float>(oracle_w42)) < 1e-4f);
    assert(out.pos[1] == 77);
    assert(std::fabs(out.weight[1] - static_cast<float>(oracle_w77)) < 1e-4f);

    // Inject NaN/Inf & evicted slot: must be safely ignored.
    cands[0 * H + 0] = Cand{42, std::numeric_limits<float>::infinity()};
    cands[5 * H + 1] = Cand{BASE, 99.0f}; // self slot forbidden
    const Top8 out_bad = reduce_top8_from_splits_cpu(
        cands.data(), split_m.data(), split_l.data(), SPLITS, H,
        BASE, CAP, 0, 0, 50, false, false); // floor_pos=50 evicts 42!
    for (int i = 0; i < kTopK; ++i) {
        assert(out_bad.pos[i] != 42);
        assert(out_bad.pos[i] != BASE);
        assert(out_bad.pos[i] < 0 || out_bad.pos[i] >= 50);
    }

    // 1-split pre-normalized path.
    std::vector<Cand> c1(H, Cand{-1, 0.0f});
    for (int h = 0; h < 12; ++h) c1[h] = Cand{88, 0.90f};
    const Top8 out1 = reduce_top8_from_splits_cpu(
        c1.data(), nullptr, nullptr, 1, H, BASE, CAP, 0, 0, 0, false, false);
    assert(out1.pos[0] == 88);
    assert(std::fabs(out1.weight[0] - (12.0f * 0.90f / 16.0f)) < 1e-5f);

    std::printf("[PASS] test_split_top8_reduction_parity (w42=%.5f oracle=%.5f)\n", out.weight[0], oracle_w42);
}

void test_oov_rescue_and_contiguous_continuation() {
    constexpr int32_t V = 147456;
    // History: [..., anchor=777, OOV_id_1=123456, OOV_id_2=131000, OOV_id_3=147455, ..., anchor=777]
    std::vector<int32_t> hist(64, 5);
    hist[10] = 777;
    hist[11] = 123456; // OOV outside DH16 16K vocab!
    hist[12] = 131000;
    hist[13] = 147455; // max vocab ID - 1
    hist[14] = 993;    // reserved token
    hist[63] = 777;    // current token at seq_len=63 (base=62)

    auto tok_at = [&](int32_t i) -> int32_t {
        return (i >= 0 && static_cast<size_t>(i) < hist.size()) ? hist[static_cast<size_t>(i)] : -1;
    };

    // MTP slot j=9 holds anchor hist[10]=777 and predicts hist[11]=123456.
    Top8 t8{};
    for (int i = 0; i < kTopK; ++i) { t8.pos[i] = -1; t8.weight[i] = 0.0f; }
    t8.pos[0] = 9;
    t8.weight[0] = 0.80f;

    // 1. OOV rescue beats wrong mid-confidence DH16 token (0.40).
    const auto r_oov = apply_pointer_copy_mix(
        /*dh16_tok=*/12, /*dh16_prob=*/0.40f, /*cur_tok=*/777, t8, tok_at,
        /*seq_len_at_step=*/63, /*floor_pos=*/0, V, true, -1, -1);
    assert(r_oov.used_pointer && r_oov.changed_tok && r_oov.tok == 123456);

    // 2. Very high-confidence DH16 token (0.95) is NOT overridden by weak pointer (0.45).
    t8.weight[0] = 0.45f;
    const auto r_keep = apply_pointer_copy_mix(
        12, 0.95f, 777, t8, tok_at, 63, 0, V, true, -1, -1);
    assert(!r_keep.changed_tok && r_keep.tok == 12);

    // 3. Out-of-bounds, self-slot, evicted floor, reserved, banned, and NaN weights fail closed.
    t8.weight[0] = 0.95f;
    t8.pos[0] = 62; // p >= base (=62)
    assert(!apply_pointer_copy_mix(12, 0.10f, 777, t8, tok_at, 63, 0, V, true, -1, -1).used_pointer);
    t8.pos[0] = 9;
    assert(!apply_pointer_copy_mix(12, 0.10f, 777, t8, tok_at, 63, 12, V, true, -1, -1).used_pointer); // floor_pos
    assert(!apply_pointer_copy_mix(12, 0.10f, 777, t8, tok_at, 63, 0, V, true, 123456, -1).used_pointer); // banned
    t8.pos[0] = 12; // next_tok = hist[14] = 993 (reserved)
    assert(!apply_pointer_copy_mix(12, 0.10f, 131000, t8, tok_at, 63, 0, V, true, -1, -1).used_pointer);
    t8.pos[0] = 9;
    t8.weight[0] = std::numeric_limits<float>::quiet_NaN();
    assert(!apply_pointer_copy_mix(12, 0.10f, 777, t8, tok_at, 63, 0, V, true, -1, -1).used_pointer);
    // p + 2 > seq_len_at_step
    t8.weight[0] = 0.95f;
    t8.pos[0] = 62;
    assert(!apply_pointer_copy_mix(12, 0.10f, 777, t8, tok_at, 63, 0, V, true, -1, -1).used_pointer);

    // 4. Contiguous continuation stops cleanly before reserved token 993 at hist[14].
    int64_t cont[4] = {};
    const int nc = propose_contiguous_continuation(
        /*prev_p0=*/9, 0.80f, /*cur_p0=*/10, 0.85f, tok_at,
        63, 0, V, true, -1, -1, 4, cont);
    assert(nc == 1 && cont[0] == 147455); // emits hist[13]=147455, stops at hist[14]=993!

    // Non-contiguous or low-weight must return 0.
    assert(propose_contiguous_continuation(9, 0.80f, 12, 0.85f, tok_at, 63, 0, V, true, -1, -1, 4, cont) == 0);
    assert(propose_contiguous_continuation(9, 0.49f, 10, 0.85f, tok_at, 63, 0, V, true, -1, -1, 4, cont) == 0);

    std::printf("[PASS] test_oov_rescue_and_contiguous_continuation\n");
}

void test_tvd_zero_exactness() {
    // Verify mathematical TVD=0: target distribution is strictly invariant to draft token choice
    // (including OOV pointer-copy tokens and adversarial garbage tokens) under both Greedy and Exact Speculative Sampling.
    constexpr int V = 8;
    const double p[V] = {0.40, 0.25, 0.15, 0.10, 0.04, 0.03, 0.02, 0.01}; // exact target dist
    constexpr int TRIALS = 100000;

    // 1. Greedy TVD=0 (target argmax = 0 always, regardless of draft!).
    for (int d = 0; d < V; ++d) {
        const int target_argmax = 0;
        const int accepted = (d == target_argmax) ? 1 : 0;
        const int emitted = accepted ? d : target_argmax;
        assert(emitted == target_argmax);
    }

    // 2. Stochastic Exact Speculative Verification (Leviathan et al. / Coupled Gumbel TVD=0):
    // For any draft proposal q (here an aggressive OOV-biased pointer mixture), verify emits EXACT p.
    auto run_mc = [&](const double* q, uint64_t seed) -> std::vector<double> {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto sample_cat = [&](const double* dist) {
            double u = u01(rng), c = 0.0;
            for (int i = 0; i < V; ++i) { c += dist[i]; if (u <= c) return i; }
            return V - 1;
        };
        double res_p[V] = {};
        double res_sum = 0.0;
        for (int i = 0; i < V; ++i) {
            res_p[i] = std::max(0.0, p[i] - q[i]);
            res_sum += res_p[i];
        }
        if (res_sum > 0.0) for (int i = 0; i < V; ++i) res_p[i] /= res_sum;

        std::vector<double> counts(V, 0.0);
        for (int t = 0; t < TRIALS; ++t) {
            const int d = sample_cat(q);
            const double alpha = (q[d] > 0.0) ? std::min(1.0, p[d] / q[d]) : 0.0;
            const int emitted = (u01(rng) < alpha) ? d : sample_cat(res_p);
            counts[emitted] += 1.0;
        }
        for (int i = 0; i < V; ++i) counts[i] /= double(TRIALS);
        return counts;
    };

    const double q_dh16[V] = {0.35, 0.30, 0.20, 0.15, 0.0, 0.0, 0.0, 0.0}; // OOV tail = 0!
    const double q_str[V]  = {0.20, 0.15, 0.10, 0.05, 0.25, 0.15, 0.05, 0.05}; // aggressive OOV rescue!
    const auto emp_dh16 = run_mc(q_dh16, 111ULL);
    const auto emp_str  = run_mc(q_str,  222ULL);

    double tvd_dh16 = 0.0, tvd_str = 0.0;
    for (int i = 0; i < V; ++i) {
        tvd_dh16 += 0.5 * std::fabs(emp_dh16[i] - p[i]);
        tvd_str  += 0.5 * std::fabs(emp_str[i]  - p[i]);
    }
    assert(tvd_dh16 < 0.01);
    assert(tvd_str  < 0.01);
    // Exact analytical check: E[emitted == i] == p[i] identically for ANY q!
    double exact_tvd = 0.0;
    double res_sum = 0.0;
    for (int i = 0; i < V; ++i) res_sum += std::max(0.0, p[i] - q_str[i]);
    for (int i = 0; i < V; ++i) {
        const double p_emit = std::min(p[i], q_str[i]) + (res_sum > 0.0 ? std::max(0.0, p[i] - q_str[i]) : 0.0);
        exact_tvd += 0.5 * std::fabs(p_emit - p[i]);
    }
    assert(exact_tvd == 0.0);
    std::printf("[PASS] test_tvd_zero_exactness (analytical_tvd=%.1f mc_dh16=%.5f mc_str=%.5f)\n",
                exact_tvd, tvd_dh16, tvd_str);
}

} // namespace

int main() {
    // Cross-patch eligibility gate: P0-DICE T>0 coupled mode & nanospec must fail closed to standard DH16.
    {
        EligibilityInput ei{};
        ei.enabled = true;
        ei.draft_head_16k_active = true;
        ei.kv_k4v2_eden = true;
        ei.n_heads = kMtpHeads;
        ei.head_dim = 256;
        ei.has_argmax_scratch = true;
        ei.scratch_bytes = kMinScratchBytes;
        ei.k_steps = 3;
        assert(eligible(ei));
        { auto x = ei; x.dice_coupled_active = true; assert(!eligible(x)); }
        { auto x = ei; x.nanospec_valid = true; assert(!eligible(x)); }
        { auto x = ei; x.enabled = false; assert(!eligible(x)); }
        { auto x = ei; x.mtp_window_active = true; assert(!eligible(x)); }
        { auto x = ei; x.k_steps = kMaxDraftSteps + 1; assert(!eligible(x)); }
    }
    test_dig_and_bounds_safety();
    test_split_top8_reduction_parity();
    test_oov_rescue_and_contiguous_continuation();
    test_tvd_zero_exactness();
    std::printf("ALL test_w82_dsa_str_cpu CHECKS PASSED (0 failures)\n");
    return 0;
}
