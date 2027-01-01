// CPU + ASan/UBSan offline verification suite for Wave-125-A:
//   NEFON_B4_VRAM_BOX64_INDEX (17 MiB Box64 in XTX VRAM for the spilled B=4 DSA indexer)
//
// Zero GPU calls. Verifies:
//   1. VRAM budget math: 8 layers x 4 slots x 4,096 blocks x 136 B = 17,825,792 B == 17.00 MiB
//      ceiling (fits), anything larger fails closed; scratch accounting.
//   2. settings_registry.hpp: NEFON_B4_VRAM_BOX64_INDEX registered exactly once, Bool, default "0"
//      (OFF = legacy bit-identical), tau-window Int default/range, whole-registry name uniqueness.
//   3. 0-FN mathematical invariant of the outward ExactF32 Box64 upper bound (serial AND
//      lane-emulated evaluation) against the fast kernel's exact score order on random, clustered,
//      bursty, extreme-scale and degenerate INT4 key blocks; equivalence with the certified
//      w85_box64_compute_ub_0fn(kEvalExactF32) within 1e-4 relative.
//   4. Bit-identical Top-K between the Box64-pruned scan (K1..K5 decisions simulated on CPU:
//      pigeonhole tau, screen, overflow / <15 % bypass / too-long fail-closed) and brute-force
//      linear scan across 8K, 68K and 262,144-token slots, M = 1 / 3 / 8 rows, 6 key distributions.
//   5. Partial tail block (< 64 tokens) is ALWAYS in the active list; nothing beyond it is read.
//   6. Watermark lifecycle (ZERO STALE BOXES): prefill -> decode steps (K1 tail rebuild, accept /
//      reject rollback) -> truncation -> re-prefill -> W122 restore; at every point every trusted
//      block (b < valid) equals a fresh build of the current rows, and no stale box is ever trusted.
//   7. Overflow fail-closed (active list cap), <15 % skip adaptive bypass and > 262,144-token
//      fail-closed all degrade to the exact linear result; eligibility matrix.
//   8. Static graph-safety audit of the engine / kernel sources (no sync / memcpy / memset / malloc
//      in the pruned path; invalidation hooks present; legacy linear launcher untouched).
//
// Build: see nefon/CMakeLists.txt (test_w125_a_vram_box64_b4_cpu). argv[1] = nefon source root
// (optional; falls back to __FILE__-relative for the static audit).

#define W85_BOX64_STANDALONE_CPU_TEST 1
#include "nemochonk_prefill_box64.cuh"
#include "nemochonk_mall_w1w2_fused.cuh"
#include "nemochonk_vcache_wave2.hpp"
#include "nemochonk_w125_b4_vram_box64.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace b64 = hf::nemochonk::w85_prefill_box64;
namespace w125 = hf::nemochonk::w125;

static int g_pass = 0;
static int g_fail = 0;
static int g_skip = 0;

#define CHECK(cond, msg) do {                                        \
    if (cond) {                                                      \
        ++g_pass;                                                    \
    } else {                                                         \
        ++g_fail;                                                    \
        std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, msg); \
    }                                                                \
} while (0)

static std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static size_t count_substr(const std::string& hay, const std::string& needle) {
    size_t cnt = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++cnt;
        pos += needle.size();
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Synthetic INT4 indexer rows (64 B nibbles + 4 x fp16 group scales = 72 B)
// ---------------------------------------------------------------------------
enum class Dist { iid, clustered, bursty, extreme, identical, recency, tight };

struct Slot {
    std::vector<uint8_t> rows;   // capacity x 72
    int cap = 0;
    explicit Slot(int capacity) : rows(static_cast<size_t>(capacity) * w125::kRowBytesI4, 0), cap(capacity) {}
    uint8_t* row(int t) { return rows.data() + static_cast<size_t>(t) * w125::kRowBytesI4; }
    const uint8_t* row(int t) const { return rows.data() + static_cast<size_t>(t) * w125::kRowBytesI4; }
};

static uint16_t f32_to_fp16_bits_host(float f) { return b64::b64_f32_to_fp16_bits(f); }

static void write_row(uint8_t* r, const int8_t nib[128], const float sc[4]) {
    for (int d = 0; d < 128; d += 2) {
        const uint32_t lo = static_cast<uint32_t>(nib[d] & 0xF);
        const uint32_t hi = static_cast<uint32_t>(nib[d + 1] & 0xF);
        r[d >> 1] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int g = 0; g < 4; ++g) {
        const uint16_t h = f32_to_fp16_bits_host(sc[g]);
        std::memcpy(r + 64 + g * 2, &h, sizeof(h));
    }
}

// Fills rows [0, n). `q_dir` (may be null) makes the last `recency_span` rows correlate with a
// query direction so recent tokens score higher (realistic recency bias).
static void gen_rows(Slot& s, int n, Dist d, std::mt19937& rng, const float* q_dir = nullptr,
                     int recency_span = 0, int start = 0) {
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    std::normal_distribution<float> nf(0.0f, 1.0f);
    std::array<std::array<int8_t, 128>, 64> cent{};
    if (d == Dist::clustered) {
        for (auto& c : cent) for (auto& v : c) v = static_cast<int8_t>(8 + (rng() % 5) - 2);
    }
    int8_t nib[128];
    float sc[4];
    std::array<int8_t, 128> ident{};
    for (auto& v : ident) v = static_cast<int8_t>(8 + (rng() % 7) - 3);
    for (int t = start; t < n; ++t) {
        switch (d) {
            case Dist::iid:
                for (auto& v : nib) v = static_cast<int8_t>(rng() % 16);
                for (int g = 0; g < 4; ++g) sc[g] = 0.001f + 0.05f * uf(rng);
                break;
            case Dist::clustered: {
                const auto& c = cent[rng() % cent.size()];
                for (int i = 0; i < 128; ++i) nib[i] = static_cast<int8_t>(std::clamp<int>(c[i] + static_cast<int>(rng() % 3) - 1, 0, 15));
                for (int g = 0; g < 4; ++g) sc[g] = 0.01f + 0.02f * uf(rng);
                break;
            }
            case Dist::bursty:
                for (auto& v : nib) v = static_cast<int8_t>(7 + (rng() % 2));
                for (int g = 0; g < 4; ++g) sc[g] = 0.001f;
                if (rng() % 97 == 0) {           // ~1 % spikes
                    for (auto& v : nib) v = static_cast<int8_t>(rng() % 16);
                    for (int g = 0; g < 4; ++g) sc[g] = 0.05f + 0.1f * uf(rng);
                }
                break;
            case Dist::extreme:
                for (auto& v : nib) v = static_cast<int8_t>((rng() % 2) ? 0 : 15);
                for (int g = 0; g < 4; ++g) sc[g] = (rng() % 2) ? 65504.0f : 0.0f;
                break;
            case Dist::identical:
                for (int i = 0; i < 128; ++i) nib[i] = ident[i];
                for (int g = 0; g < 4; ++g) sc[g] = 0.02f;
                break;
            case Dist::tight: {
                // Low-entropy blocks: all 64 rows of a block share one centroid (axis-aligned box
                // degenerates to a point -> UB ~ exact score + guard) but centroids/scales differ
                // per block, so the pigeonhole tau can separate weak blocks from strong ones.
                {
                    std::mt19937 brng(static_cast<uint32_t>(t / 64) * 2654435761u + 12345u);
                    for (auto& v : nib) v = static_cast<int8_t>(brng() % 16);
                    const float bs = 0.004f + 0.03f * ((static_cast<float>(brng() % 1000)) / 1000.0f);
                    for (int g = 0; g < 4; ++g) sc[g] = bs;
                }
                break;
            }
            case Dist::recency: {
                for (auto& v : nib) v = static_cast<int8_t>(rng() % 16);
                for (int g = 0; g < 4; ++g) sc[g] = 0.001f + 0.006f * uf(rng);     // old keys: small magnitude
                if (q_dir != nullptr && t >= std::max(start, n - recency_span)) {
                    for (int i = 0; i < 128; ++i) {
                        const float v = q_dir[i];
                        nib[i] = static_cast<int8_t>(std::clamp<int>(8 + static_cast<int>(std::lround(v * 6.0f)), 0, 15));
                    }
                    for (int g = 0; g < 4; ++g) sc[g] = 0.03f;
                }
                break;
            }
        }
        write_row(s.row(t), nib, sc);
    }
}

struct BoxStore {
    std::vector<uint8_t> mm;         // blocks x 128
    std::vector<b64::Box64Meta8> meta;
    int blocks = 0;
    explicit BoxStore(int n) : mm(static_cast<size_t>(n) * 128, 0xF0), meta(n), blocks(n) {
        for (auto& m : meta) m = b64::Box64Meta8{{0u, 0u, 0u, 0u}};
    }
    uint8_t* minmax(int b) { return mm.data() + static_cast<size_t>(b) * 128; }
    const uint8_t* minmax(int b) const { return mm.data() + static_cast<size_t>(b) * 128; }
};

// CPU mirror of the Wave-85 builder (reference implementation of the 136 B box).
static void build_block_cpu(const Slot& s, int blk, int total_tokens, BoxStore& bx) {
    b64::w85_box64_build_block_cpu(s.rows.data(), total_tokens, blk, bx.minmax(blk), bx.meta[static_cast<size_t>(blk)]);
}

// ---------------------------------------------------------------------------
// Exact score in the fast kernel's fp32 order + sortable key
// ---------------------------------------------------------------------------
static uint32_t sortable(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static uint32_t key_of(float s) { return sortable(s); }

// Top-K by (key desc, j asc) over an index set.
static std::vector<int32_t> topk_pairs(const std::vector<std::pair<uint32_t, int32_t>>& c, int topk) {
    std::vector<std::pair<uint32_t, int32_t>> v = c;
    const size_t n = std::min<size_t>(v.size(), static_cast<size_t>(topk));
    std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n), v.end(),
                      [](const std::pair<uint32_t, int32_t>& a, const std::pair<uint32_t, int32_t>& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    v.resize(n);
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = v[i].second;
    return out;
}

// ---------------------------------------------------------------------------
// Lane-emulated ExactF32 Box64 UB (mirrors w125_b4_box64_screen_kernel's arithmetic)
// ---------------------------------------------------------------------------
static float warp_tree(std::array<float, 32> lane) {
    std::array<float, 32> nxt{};
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < 32; ++i) nxt[i] = lane[i] + lane[i ^ off];
        lane = nxt;
    }
    return lane[0];
}

static float ub_lane_emulated(const float* q4, const float* w4, const uint8_t* packed, const b64::Box64Meta8& meta,
                              bool& certified) {
    certified = false;
    if (!b64::b64_is_valid_full(meta)) return std::numeric_limits<float>::infinity();
    if ((meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u) return std::numeric_limits<float>::infinity();
    float mg[4];
    bool bad = false;
    for (int g = 0; g < 4; ++g) {
        mg[g] = b64::b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & b64::kBoxScaleMask));
        if (!std::isfinite(mg[g]) || mg[g] < 0.0f) bad = true;
    }
    if (bad) return std::numeric_limits<float>::infinity();
    // per-lane k_norm^2 partial (m2 = fmax(|klo0|,|khi0|)^2; fmaf chain) -> xor tree
    std::array<float, 32> m2{};
    std::array<std::array<float, 4>, 32> klo{}, khi{};
    bool ok = true;
    for (int l = 0; l < 32; ++l) {
        const int d0 = l * 4;
        const float sc = mg[d0 >> 5];
        for (int i = 0; i < 4; ++i) w125::decode_box_dim(packed[d0 + i], sc, klo[l][static_cast<size_t>(i)], khi[l][static_cast<size_t>(i)], ok);
        float x = std::fmax(std::fabs(klo[l][0]), std::fabs(khi[l][0])); x = x * x;
        float t = std::fmax(std::fabs(klo[l][1]), std::fabs(khi[l][1])); x = std::fmaf(t, t, x);
        t = std::fmax(std::fabs(klo[l][2]), std::fabs(khi[l][2])); x = std::fmaf(t, t, x);
        t = std::fmax(std::fabs(klo[l][3]), std::fabs(khi[l][3])); x = std::fmaf(t, t, x);
        m2[static_cast<size_t>(l)] = x;
    }
    const float m2_all = warp_tree(m2);
    if (!ok || !std::isfinite(m2_all)) return std::numeric_limits<float>::infinity();
    const float knorm = std::sqrt(m2_all) * (1.0f + b64::kRelGuardF32);
    if (!std::isfinite(knorm)) return std::numeric_limits<float>::infinity();
    const float k_ne = knorm * (1.0f + 1.0e-5f);
    float qn[4], awqn = 0.0f;
    for (int h = 0; h < 4; ++h) {
        std::array<float, 32> n2{};
        for (int l = 0; l < 32; ++l) {
            const int d0 = l * 4;
            const float* qh = q4 + h * 128 + d0;
            n2[static_cast<size_t>(l)] = std::fmaf(qh[0], qh[0], std::fmaf(qh[1], qh[1], std::fmaf(qh[2], qh[2], qh[3] * qh[3])));
        }
        const float n2_all = warp_tree(n2);
        qn[h] = std::isfinite(n2_all) ? (std::sqrt(n2_all) * (1.0f + b64::kRelGuardF32)) : std::numeric_limits<float>::infinity();
        awqn = std::fmaf(std::fabs(w4[h]), qn[h], awqn);
    }
    float ub = 0.0f, sum_aw = 0.0f, extra = 0.0f;
    for (int h = 0; h < 4; ++h) {
        std::array<float, 32> du{}, dl{}, sa{};
        for (int l = 0; l < 32; ++l) {
            const int d0 = l * 4;
            const float* qh = q4 + h * 128 + d0;
            w125::ub_lane_partials(qh[0], qh[1], qh[2], qh[3],
                             klo[l][0], klo[l][1], klo[l][2], klo[l][3],
                             khi[l][0], khi[l][1], khi[l][2], khi[l][3],
                             du[static_cast<size_t>(l)], dl[static_cast<size_t>(l)], sa[static_cast<size_t>(l)]);
        }
        if (!w125::ub_head_accumulate(w4[h], warp_tree(du), warp_tree(dl), warp_tree(sa), qn[h], k_ne, knorm, ub, sum_aw, extra)) {
            return std::numeric_limits<float>::infinity();
        }
    }
    const float r = w125::ub_finish(ub, sum_aw, extra, awqn, knorm);
    certified = std::isfinite(r);
    return r;
}

// Block max of the exact fast-kernel-order score over rows [tok_lo, min(tok_lo+64, n)).
static float block_max_exact(const Slot& s, int tok_lo, int n, const float* q4, const float* w4) {
    float best = -std::numeric_limits<float>::infinity();
    for (int t = tok_lo; t < std::min(tok_lo + 64, n); ++t) {
        const float v = w125::score_row_kernel_order(q4, w4, s.row(t));
        if (!std::isfinite(v)) return std::numeric_limits<float>::infinity();
        best = std::max(best, v);
    }
    return best;
}

// ---------------------------------------------------------------------------
// CPU simulation of K2..K5 + scan (one run: M rows, eff_past = row_last_pos of row 0)
// ---------------------------------------------------------------------------
struct PrunedResult {
    std::vector<int32_t> active;       // emitted block list
    bool overflow = false;             // list overflow -> linear
    bool bypass = false;               // <15 % skip -> linear
    bool toolong = false;              // eff_past + M > max_blocks * 64 -> linear
    int num_blocks = 0;
    float tau[8] = {};
    std::vector<float> ub;             // per block, max over rows (diagnostics)
};

static PrunedResult simulate_pruned(const Slot& s, const BoxStore& bx, int valid, int eff_past, int M, int topk,
                                    int tau_tokens, int max_blocks, int max_active,
                                    const std::vector<float>& q, const std::vector<float>& w) {
    PrunedResult r;
    const int total = eff_past + M;
    const int num_blocks = std::min(max_blocks, (total + 63) >> 6);
    r.num_blocks = num_blocks;
    r.ub.assign(static_cast<size_t>(num_blocks), -std::numeric_limits<float>::infinity());
    // K2/K3: recent-window pigeonhole tau per row.
    const w125::TauWindow win = w125::plan_tau_window(eff_past + 1, tau_tokens);
    for (int m = 0; m < M; ++m) {
        std::vector<uint32_t> hist(w125::kHistBins, 0u);
        uint32_t counted = 0u;
        for (int t = win.lo; t < win.lo + win.cnt; ++t) {
            const float v = w125::score_row_kernel_order(q.data() + static_cast<size_t>(m) * 512, w.data() + static_cast<size_t>(m) * 4, s.row(t));
            if (std::isfinite(v)) { hist[key_of(v) >> w125::kHistShift] += 1u; ++counted; }
        }
        float tau = -FLT_MAX;
        if (counted == static_cast<uint32_t>(win.cnt) && win.cnt >= topk) {
            uint32_t run = 0u;
            int cut = -1;
            for (int b = w125::kHistBins - 1; b >= 0; --b) {
                if (run + hist[static_cast<size_t>(b)] >= static_cast<uint32_t>(topk)) { cut = b; break; }
                run += hist[static_cast<size_t>(b)];
            }
            if (cut >= 0) tau = w125::tau_from_bin_lower_bound(b64::b64_hist_bin_lower_bound_f32(cut));
        }
        r.tau[m] = tau;
    }
    // K4: screen.
    for (int b = 0; b < num_blocks; ++b) {
        bool keep = w125::box_must_keep(b, valid, bx.meta[static_cast<size_t>(b)]);
        if (!keep) {
            for (int m = 0; m < M && !keep; ++m) {
                bool certified = false;
                const float ub = ub_lane_emulated(q.data() + static_cast<size_t>(m) * 512, w.data() + static_cast<size_t>(m) * 4,
                                                  bx.minmax(b), bx.meta[static_cast<size_t>(b)], certified);
                r.ub[static_cast<size_t>(b)] = std::max(r.ub[static_cast<size_t>(b)], certified ? ub : -std::numeric_limits<float>::infinity());
                if (!(ub < r.tau[m])) keep = true;   // inf / NaN-safe: anything not strictly below tau keeps
            }
        }
        if (keep) {
            if (static_cast<int>(r.active.size()) < max_active) r.active.push_back(b);
            else r.overflow = true;
        }
    }
    // K5: fail-closed finalize.
    if (total > max_blocks * 64) r.toolong = true;
    if (!r.overflow && !r.toolong && !w125::should_keep_active(static_cast<long long>(r.active.size()), static_cast<long long>(num_blocks))) {
        r.bypass = true;
    }
    return r;
}

static std::vector<int32_t> scan_over_blocks(const Slot& s, const std::vector<int32_t>& blocks, int vis, int topk,
                                             const float* q4, const float* w4) {
    std::vector<std::pair<uint32_t, int32_t>> c;
    c.reserve(static_cast<size_t>(topk) * 2);
    for (int b : blocks) {
        for (int t = b * 64; t < std::min(b * 64 + 64, vis); ++t) {
            c.emplace_back(key_of(w125::score_row_kernel_order(q4, w4, s.row(t))), t);
        }
    }
    return topk_pairs(c, topk);
}

static std::vector<int32_t> brute_force(const Slot& s, int vis, int topk, const float* q4, const float* w4) {
    std::vector<int32_t> all((vis + 63) >> 6);
    for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int32_t>(i);
    return scan_over_blocks(s, all, vis, topk, q4, w4);
}

static void random_query(std::mt19937& rng, std::vector<float>& q, std::vector<float>& w, int M, bool mixed_sign) {
    std::normal_distribution<float> nf(0.0f, 1.0f);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    q.assign(static_cast<size_t>(M) * 512, 0.0f);
    w.assign(static_cast<size_t>(M) * 4, 0.0f);
    for (auto& v : q) v = nf(rng);
    for (int m = 0; m < M; ++m) {
        float sum = 0.0f;
        for (int h = 0; h < 4; ++h) {
            float v = uf(rng);
            if (mixed_sign && (rng() % 3 == 0)) v = -v;
            w[static_cast<size_t>(m) * 4 + static_cast<size_t>(h)] = v;
            sum += std::fabs(v);
        }
        for (int h = 0; h < 4; ++h) w[static_cast<size_t>(m) * 4 + static_cast<size_t>(h)] /= sum;
    }
}

// ---------------------------------------------------------------------------
// 1. Budget math
// ---------------------------------------------------------------------------
static void test_budget() {
    constexpr size_t want = 17825792ull;
    CHECK(w125::box64_vram_bytes(8, 4, 4096) == want, "8 x 4 x 4096 x 136 B == 17,825,792 B");
    CHECK(want == w125::kBoxBudgetBytes, "17,825,792 B == 17.00 MiB ceiling");
    CHECK(w125::kBoxBytes == 136 && sizeof(b64::Box64Meta8) == 8, "136 B box = 128 B minmax + 8 B meta");
    CHECK(w125::box64_fits_budget(8, 4, 4096), "B=4 x 262,144 x 8 layers fits the 17.00 MiB budget");
    CHECK(!w125::box64_fits_budget(9, 4, 4096), "9 layers exceed the budget -> OFF");
    CHECK(!w125::box64_fits_budget(8, 5, 4096), "5 slots exceed the budget -> OFF");
    CHECK(!w125::box64_fits_budget(8, 4, 4097), "4,097 blocks/slot exceed the budget -> OFF");
    CHECK(!w125::box64_fits_budget(0, 4, 4096) && !w125::box64_fits_budget(8, 0, 4096), "zero layers/slots -> 0 bytes, not ok");
    CHECK(w125::kMaxBlocksPerSlot * 64 == 262144, "4,096 x 64 == 262,144 tokens per slot");
    CHECK(w125::kMaxSlots * w125::kMaxBlocksPerSlot == 16384, "16,384 blocks per layer (4 slots x 4,096); 131,072 blocks over 8 layers");
    CHECK(w125::box64_vram_bytes(8, 4, 4096) + w125::scratch_vram_bytes() < (17ull << 20) + (128ull << 10), "scratch < 128 KiB");
    CHECK(sizeof(w125::W125Box64Ctrl) == 16 && sizeof(w125::W125Box64DevStats) == 64, "ctrl/dev stats layouts");
    {
        size_t carved = 0;
        auto sim_carve = [&](size_t bytes) { carved += (bytes + 15u) & ~size_t(15u); };
        sim_carve(w125::tau_hist_words() * sizeof(uint32_t));
        sim_carve(static_cast<size_t>(w125::kMaxRunM) * sizeof(float));
        sim_carve(w125::active_list_capacity() * sizeof(int32_t));
        sim_carve(sizeof(int32_t));
        sim_carve(sizeof(int32_t));
        sim_carve(sizeof(w125::W125Box64DevStats));
        CHECK(carved <= w125::scratch_vram_bytes(), "16-B aligned scratch carve fits inside scratch_vram_bytes() (zero OOB)");
    }
}

// ---------------------------------------------------------------------------
// 2. Registry
// ---------------------------------------------------------------------------
static void test_registry() {
    const auto& reg = hf::settings::registry();
    const char* k = "NEFON_B4_VRAM_BOX64_INDEX";
    const char* kt = "NEFON_B4_VRAM_BOX64_TAU_TOKENS";
    int n = 0, nt = 0;
    for (const auto& s : reg) {
        if (std::strcmp(s.name, k) == 0) {
            ++n;
            CHECK(s.type == hf::settings::Type::Bool, "NEFON_B4_VRAM_BOX64_INDEX is Bool");
            CHECK(std::strcmp(s.default_value, "0") == 0, "NEFON_B4_VRAM_BOX64_INDEX default is 0 (OFF)");
            CHECK(!s.reserved, "NEFON_B4_VRAM_BOX64_INDEX is wired (not reserved)");
        }
        if (std::strcmp(s.name, kt) == 0) {
            ++nt;
            CHECK(s.type == hf::settings::Type::Int, "NEFON_B4_VRAM_BOX64_TAU_TOKENS is Int");
            CHECK(std::strcmp(s.default_value, "4096") == 0, "tau default 4096");
            CHECK(s.has_range && s.min_value == 1024 && s.max_value == 16384, "tau range [1024, 16384]");
        }
    }
    CHECK(n == 1, "NEFON_B4_VRAM_BOX64_INDEX registered exactly once");
    CHECK(nt == 1, "NEFON_B4_VRAM_BOX64_TAU_TOKENS registered exactly once");
    // Whole-registry uniqueness.
    std::vector<std::string> names;
    for (const auto& s : reg) names.emplace_back(s.name);
    std::sort(names.begin(), names.end());
    CHECK(std::adjacent_find(names.begin(), names.end()) == names.end(), "registry names unique");
    CHECK(w125::kDefaultTauTokens == 4096 && w125::kMinTauTokens == 1024 && w125::kMaxTauTokens == 16384, "tau constants mirror registry defaults");
}

// ---------------------------------------------------------------------------
// 3. 0-FN invariant of the outward bound
// ---------------------------------------------------------------------------
static const uint8_t* bx0_dummy_mm();

static void test_zero_fn_bound() {
    std::mt19937 rng(125125u);
    int certified_checks = 0;
    double max_slack_rel = 0.0;
    for (Dist d : {Dist::iid, Dist::clustered, Dist::bursty, Dist::extreme, Dist::identical, Dist::recency, Dist::tight}) {
        for (int trial = 0; trial < 12; ++trial) {
            Slot s(64 * 6);
            gen_rows(s, 64 * 6, d, rng);
            BoxStore bx(6);
            for (int b = 0; b < 6; ++b) build_block_cpu(s, b, 64 * 6, bx);
            for (int b = 0; b < 6; ++b) {
                const b64::Box64Meta8& meta = bx.meta[static_cast<size_t>(b)];
                CHECK((meta.g_scale_flags[3] & b64::kBoxFlagBuilt) != 0u, "full block is Built");
                CHECK((b == 0) ? ((meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u)
                               : ((meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) == 0u), "sink pin only on block 0");
                if (d == Dist::extreme && trial % 3 == 0) {
                    // Extreme scales can legitimately vault the box (fail closed): must be flagged.
                    if ((meta.g_scale_flags[0] & b64::kBoxFlagVaultedInf) != 0u) continue;
                }
                for (int qi = 0; qi < 4; ++qi) {
                    std::vector<float> q, w;
                    random_query(rng, q, w, 1, /*mixed_sign=*/(qi & 1) != 0);
                    const float* q4 = q.data();
                    const float* w4 = w.data();
                    const float bmax = block_max_exact(s, b * 64, 64 * 6, q4, w4);
                    bool ok_s = false;
                    const float ub_s = w125::ub_exact_f32_serial(q4, w4, bx.minmax(b), meta, false, ok_s);
                    bool ok_l = false;
                    const float ub_l = ub_lane_emulated(q4, w4, bx.minmax(b), meta, ok_l);
                    b64::W85PreparedQuery pq;
                    b64::w85_prepare_query_cpu(q4, w4, b64::kEvalExactF32, pq);
                    const float ub_c = b64::w85_box64_compute_ub_0fn(pq, bx.minmax(b), meta, b64::kEvalExactF32, false);
                    if (b == 0) {
                        // Sink-pinned block 0 is NEVER certified (always kept): fail closed by design.
                        CHECK(!ok_s && !ok_l && !std::isfinite(ub_c), "sink block 0 is never pruned (inf bound)");
                        continue;
                    }
                    if (!std::isfinite(bmax)) {
                        CHECK(!ok_s && !ok_l, "non-finite block max -> uncertified (keep)");
                        continue;
                    }
                    CHECK(ok_s && ok_l, "finite data -> certified bound");
                    CHECK(ub_s >= bmax, "serial ub >= block max (0-FN)");
                    CHECK(ub_l >= bmax, "lane-emulated ub >= block max (0-FN)");
                    CHECK(std::isfinite(ub_c) && ub_c >= bmax, "certified w85 ub >= block max (0-FN)");
                    CHECK(std::fabs(ub_s - ub_c) <= 1e-4f * std::max(1.0f, std::fabs(ub_c)), "serial ub == certified w85 ub (1e-4 rel)");
                    CHECK(std::fabs(ub_l - ub_c) <= 1e-4f * std::max(1.0f, std::fabs(ub_c)), "lane ub == certified w85 ub (1e-4 rel)");
                    if (std::fabs(bmax) > 1e-3f) max_slack_rel = std::max<double>(max_slack_rel, (double(ub_l) - double(bmax)) / std::fabs(double(bmax)));
                    ++certified_checks;
                }
            }
        }
    }
    CHECK(certified_checks > 400, "enough certified 0-FN bound checks");
    std::fprintf(stderr, "[info] w125: 0-FN bound checks=%d max relative slack (ub/max-1)=%.3f\n", certified_checks, max_slack_rel);
    // Degenerate metas: unbuilt / mutable / vaulted / inverted nibbles -> never certified.
    Slot s(64);
    gen_rows(s, 64, Dist::iid, rng);
    std::vector<float> q, w;
    random_query(rng, q, w, 1, false);
    {
        b64::Box64Meta8 m{{0u, 0u, 0u, 0u}};
        bool ok = true;
        CHECK(!std::isfinite(w125::ub_exact_f32_serial(q.data(), w.data(), bx0_dummy_mm(), m, true, ok)) && !ok, "unbuilt -> inf");
        CHECK(!std::isfinite(ub_lane_emulated(q.data(), w.data(), bx0_dummy_mm(), m, ok)) && !ok, "unbuilt -> inf (lane)");
    }
    {
        BoxStore bx(1);
        build_block_cpu(s, 0, 64, bx);
        b64::Box64Meta8 m = bx.meta[0];
        m.g_scale_flags[1] |= b64::kBoxFlagMutable;
        bool ok = true;
        CHECK(!std::isfinite(w125::ub_exact_f32_serial(q.data(), w.data(), bx.minmax(0), m, true, ok)), "mutable -> inf");
        m = bx.meta[0];
        m.g_scale_flags[0] |= b64::kBoxFlagVaultedInf;
        CHECK(!std::isfinite(w125::ub_exact_f32_serial(q.data(), w.data(), bx.minmax(0), m, true, ok)), "vaulted -> inf");
        CHECK(!std::isfinite(w125::ub_exact_f32_serial(q.data(), w.data(), bx.minmax(0), bx.meta[0], false, ok)), "sink pin w/o allow -> inf");
        std::vector<uint8_t> inv(128, 0x01u);   // lo=1 > hi=0 : inverted
        b64::Box64Meta8 mv = bx.meta[0];
        mv.g_scale_flags[2] &= static_cast<uint16_t>(~b64::kBoxFlagSinkPin);
        CHECK(!std::isfinite(w125::ub_exact_f32_serial(q.data(), w.data(), inv.data(), mv, true, ok)), "inverted nibbles -> inf");
    }
}

static const uint8_t* bx0_dummy_mm() {
    static std::vector<uint8_t> v(128, 0xF0u);
    return v.data();
}

// ---------------------------------------------------------------------------
// 4 + 5. Bit-identical Top-K pruned vs brute force; tail always kept
// ---------------------------------------------------------------------------
struct ParityStats { long long blocks_total = 0, blocks_active = 0, scans = 0, fb = 0; };

static void run_parity_case(const char* label, int n_tokens, int M, int topk, Dist d, std::mt19937& rng,
                            ParityStats& st, int tau_tokens = 4096, int max_active = w125::kMaxBlocksPerSlot + w125::kActiveListSlack,
                            bool mixed_sign = false) {
    Slot s(n_tokens + 64);
    std::vector<float> q_dir(128);
    if (d == Dist::recency) {
        std::normal_distribution<float> nf(0.0f, 1.0f);
        for (auto& v : q_dir) v = nf(rng);
    }
    gen_rows(s, n_tokens, d, rng, d == Dist::recency ? q_dir.data() : nullptr, 4096);
    const int max_blocks = w125::kMaxBlocksPerSlot;
    const int full_blocks = std::min(max_blocks, n_tokens >> 6);
    BoxStore bx(max_blocks);
    for (int b = 0; b < full_blocks; ++b) build_block_cpu(s, b, n_tokens, bx);
    const int valid = full_blocks;   // everything below the last full block was built by a host build
    std::vector<float> q, w;
    random_query(rng, q, w, M, mixed_sign);
    if (d == Dist::recency) {
        // Query heads follow q_dir (small noise) so the aligned recent keys score far above the
        // small-magnitude old keys: the regime where a VRAM Box64 screen can really prune.
        std::normal_distribution<float> nf(0.0f, 1.0f);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < 4; ++h) {
                for (int i = 0; i < 128; ++i) {
                    q[static_cast<size_t>(m) * 512 + static_cast<size_t>(h) * 128 + static_cast<size_t>(i)] =
                        q_dir[static_cast<size_t>(i)] * 4.0f + 0.25f * nf(rng);
                }
            }
        }
    }
    // eff_past = committed length L - 1 + ... : rows [0, eff_past + M) exist (committed + this step's rows).
    const int eff_past = n_tokens - M;        // rows [eff_past, eff_past + M) = this step's quant-store rows
    CHECK(eff_past + M == n_tokens, "row accounting");
    const PrunedResult r = simulate_pruned(s, bx, valid, eff_past, M, topk, tau_tokens, max_blocks, max_active, q, w);
    const bool linear = r.overflow || r.bypass || r.toolong;
    std::vector<int32_t> blocks;
    if (linear) {
        blocks.resize(static_cast<size_t>(r.num_blocks));
        for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = static_cast<int32_t>(i);
        ++st.fb;
    } else {
        blocks = r.active;
    }
    // Active list invariants: unique, < num_blocks, every block >= valid included, block 0 included.
    {
        std::vector<int32_t> sorted = r.active;
        std::sort(sorted.begin(), sorted.end());
        CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "active list has no duplicates");
        for (int b : sorted) CHECK(b >= 0 && b < r.num_blocks, "active block inside the scan range");
        if (!r.overflow) {
            CHECK(!sorted.empty() && sorted.front() == 0, "block 0 (sink) always in the active list");
            for (int b = valid; b < r.num_blocks; ++b) CHECK(std::binary_search(sorted.begin(), sorted.end(), b), "every block at/above the watermark is kept");
        }
    }
    // Partial tail (< 64 tokens): the last block must be kept and its tokens considered.
    const int tail_blocks = (n_tokens + 63) >> 6;
    if (n_tokens % 64 != 0 && !r.overflow) {
        bool tail_in = false;
        for (int b : r.active) if (b == tail_blocks - 1) tail_in = true;
        CHECK(tail_in, "partial tail block (< 64 tokens) is ALWAYS in the active list");
    }
    ++st.scans;
    st.blocks_total += r.num_blocks;
    st.blocks_active += linear ? r.num_blocks : static_cast<long long>(r.active.size());
    // Bit-identical Top-K per row.
    for (int m = 0; m < M; ++m) {
        const int vis = eff_past + m + 1;
        if (vis <= topk) continue;
        const float* q4 = q.data() + static_cast<size_t>(m) * 512;
        const float* w4 = w.data() + static_cast<size_t>(m) * 4;
        const std::vector<int32_t> ref = brute_force(s, vis, topk, q4, w4);
        const std::vector<int32_t> got = scan_over_blocks(s, blocks, vis, topk, q4, w4);
        CHECK(ref == got, label);
        if (!(ref == got)) {
            std::fprintf(stderr, "[FAIL] %s: n=%d M=%d m=%d dist=%d ref[0..3]=%d,%d,%d,%d got=%d,%d,%d,%d (sizes %zu/%zu)\n",
                         label, n_tokens, M, m, static_cast<int>(d), ref.size() > 3 ? ref[0] : -1, ref.size() > 3 ? ref[1] : -1,
                         ref.size() > 3 ? ref[2] : -1, ref.size() > 3 ? ref[3] : -1,
                         got.size() > 3 ? got[0] : -1, got.size() > 3 ? got[1] : -1, got.size() > 3 ? got[2] : -1, got.size() > 3 ? got[3] : -1,
                         ref.size(), got.size());
        }
    }
}

static void test_topk_parity() {
    ParityStats st_all, st_by[7];
    const Dist dists[7] = {Dist::iid, Dist::clustered, Dist::bursty, Dist::extreme, Dist::identical, Dist::recency, Dist::tight};
    const char* dname[7] = {"iid", "clustered", "bursty", "extreme", "identical", "recency", "tight"};
    const int topk = 2048;
    {   // 8K slots: many seeds, M = 1 / 3 / 8
        std::mt19937 rng(8008u);
        for (int di = 0; di < 7; ++di) {
            for (int M : {1, 3, 8}) {
                for (int seed = 0; seed < 2; ++seed) {
                    run_parity_case("8K parity", 8192 - (seed * 5), M, topk, dists[di], rng, st_by[di], 4096, w125::kMaxBlocksPerSlot + w125::kActiveListSlack, (seed & 1) != 0);
                }
            }
        }
    }
    {   // 68K slots
        std::mt19937 rng(68000u);
        for (int di = 0; di < 7; ++di) {
            run_parity_case("68K parity", 68 * 1024 - 37, 3, topk, dists[di], rng, st_by[di], 4096, w125::kMaxBlocksPerSlot + w125::kActiveListSlack, true);
        }
    }
    {   // 262,144-token slots (4,096 blocks: the full Box64 budget per (layer, slot))
        std::mt19937 rng(262144u);
        for (int di = 0; di < 7; ++di) {
            run_parity_case("262K parity", 262144 - (di == 0 ? 0 : 13), 3, topk, dists[di], rng, st_by[di], 4096, w125::kMaxBlocksPerSlot + w125::kActiveListSlack, (di & 1) != 0);
        }
    }
    for (int di = 0; di < 7; ++di) {
        st_all.scans += st_by[di].scans;
        st_all.blocks_total += st_by[di].blocks_total;
        st_all.blocks_active += st_by[di].blocks_active;
        st_all.fb += st_by[di].fb;
        std::fprintf(stderr, "[info] w125 [SIM] %-10s scans=%lld fallbacks(linear)=%lld blocks_total=%lld blocks_active=%lld prune=%.1f%%\n",
                     dname[di], st_by[di].scans, st_by[di].fb, st_by[di].blocks_total, st_by[di].blocks_active,
                     st_by[di].blocks_total ? 100.0 * double(st_by[di].blocks_total - st_by[di].blocks_active) / double(st_by[di].blocks_total) : 0.0);
    }
    CHECK(st_all.scans >= 40, "parity scans ran");
    std::fprintf(stderr, "[info] w125 [SIM] TOTAL scans=%lld fallbacks(linear)=%lld blocks_total=%lld blocks_active=%lld prune=%.1f%%\n",
                 st_all.scans, st_all.fb, st_all.blocks_total, st_all.blocks_active,
                 st_all.blocks_total ? 100.0 * double(st_all.blocks_total - st_all.blocks_active) / double(st_all.blocks_total) : 0.0);
}

static void test_wht_pruning() {
    constexpr int n = 12285;
    constexpr int M = 3;
    constexpr int topk = 2048;
    constexpr int full = n / w125::kBlockSize;
    constexpr int blocks = full + 1;
    std::mt19937 rng(12603u);
    std::normal_distribution<float> normal;
    std::array<float, 128> recent{};
    for (float& x : recent) x = normal(rng);
    Slot slot(n);
    BoxStore boxes(blocks);
    // Generate coherent but distinct context segments plus per-token noise. Recent
    // segments match the query direction. All keys use LayerNorm, WHT and group-32 INT4.
    for (int b = 0; b < blocks; ++b) {
        std::array<float, 128> center = recent;
        if (b < blocks - 64) {
            for (float& x : center) x = normal(rng);
        }
        for (int t = b * 64; t < std::min(n, (b + 1) * 64); ++t) {
            std::array<float, 128> key;
            float mean = 0.0f;
            for (size_t i = 0; i < key.size(); ++i) {
                key[i] = center[i] + 0.20f * normal(rng);
                mean += key[i] / 128.0f;
            }
            float var = 0.0f;
            for (float& x : key) {
                x -= mean;
                var += x * x / 128.0f;
            }
            const float rms = std::sqrt(var + 1.0e-5f);
            for (float& x : key) x /= rms;
            hf::nemochonk::mall_w1w2::wht128_f32_inplace(key.data());
            hf::nemochonk::vcache_wave2::pack_idx_k_72b(key.data(), slot.row(t));
        }
        build_block_cpu(slot, b, n, boxes);
    }
    boxes.meta[1].g_scale_flags[2] |= b64::kBoxFlagSinkPin;
    boxes.meta[2].g_scale_flags[0] |= b64::kBoxFlagVaultedInf;
    std::vector<float> q(M * 4 * 128), w(M * 4);
    for (int h = 0; h < M * 4; ++h) {
        float* qh = q.data() + h * 128;
        for (int i = 0; i < 128; ++i) qh[i] = recent[static_cast<size_t>(i)] + 0.12f * normal(rng);
        hf::nemochonk::mall_w1w2::wht128_f32_inplace(qh);
        w[static_cast<size_t>(h)] = 0.5f + 0.25f * static_cast<float>(h % 4);
    }
    const PrunedResult r = simulate_pruned(slot, boxes, full, n - M, M, topk, 4096, blocks, blocks, q, w);
    const int skipped = blocks - static_cast<int>(r.active.size());
    CHECK(!r.overflow && !r.bypass && !r.toolong && skipped * 100 > 30 * blocks, "WHT INT4 screen prunes >30% without fallback");
    for (int b : {0, 1, 2, full}) {
        CHECK(std::find(r.active.begin(), r.active.end(), b) != r.active.end(), "WHT INT4 screen retains sink, pin, invalid block and partial tail");
    }
    for (int m = 0; m < M; ++m) {
        const int vis = n - M + m + 1;
        const float* q4 = q.data() + m * 4 * 128;
        const float* w4 = w.data() + m * 4;
        CHECK(scan_over_blocks(slot, r.active, vis, topk, q4, w4) == brute_force(slot, vis, topk, q4, w4),
              "WHT INT4 active list preserves every exact top-k ID and its ordering");
    }
    std::fprintf(stderr, "[info] w126 [SIM] WHT INT4 scan skipped %d/%d blocks (%.1f%%)\n",
                 skipped, blocks, 100.0 * skipped / blocks);
}

// ---------------------------------------------------------------------------
// 6. Watermark lifecycle (ZERO STALE BOXES)
// ---------------------------------------------------------------------------
struct ModelState {
    Slot s;
    BoxStore bx;
    int valid = 0;       // trusted leading full blocks (host mirror == device word in this model)
    int L = 0;           // committed rows [0, L)
    int written = 0;     // rows that physically exist [0, written)
    explicit ModelState(int cap) : s(cap), bx(w125::kMaxBlocksPerSlot) {}
    // K1 (device plan): rebuild tail + catch-up from the current rows; extend the watermark.
    void k1(int eff_past, int M) {
        const w125::TailPlan p = w125::plan_tail_rebuild(valid, eff_past, M, w125::kMaxBlocksPerSlot);
        for (int b = p.first; b < p.last_excl; ++b) build_block_cpu(s, b, p.total_tokens, bx);
        valid = std::max(valid, p.new_valid);
    }
    // Host-driven build (prefill / restore / append) of rows [start, end).
    void host_build(int start, int end) {
        const w125::BuildPlan p = w125::plan_host_build(valid, start, end, w125::kMaxBlocksPerSlot);
        for (int b = p.first_block; b < p.first_block + p.num_blocks; ++b) build_block_cpu(s, b, p.total_tokens, bx);
        valid = p.new_valid;
    }
    void invalidate(int keep_rows) { valid = w125::invalidate_valid(valid, keep_rows); }
    // Every trusted block must equal a fresh build of the CURRENT rows (no stale box trusted).
    bool trusted_boxes_fresh(int& bad_block) const {
        for (int b = 0; b < valid; ++b) {
            BoxStore f(1);
            // Build slot block b (row range from blk_idx = b) into slot 0 of the 1-block scratch store.
            b64::w85_box64_build_block_cpu(s.rows.data(), written, b, f.minmax(0), f.meta[0]);
            if (std::memcmp(f.minmax(0), bx.minmax(b), 128) != 0) { bad_block = b; return false; }
            if (f.meta[0].g_scale_flags[0] != bx.meta[static_cast<size_t>(b)].g_scale_flags[0] ||
                f.meta[0].g_scale_flags[1] != bx.meta[static_cast<size_t>(b)].g_scale_flags[1] ||
                f.meta[0].g_scale_flags[3] != bx.meta[static_cast<size_t>(b)].g_scale_flags[3]) { bad_block = b; return false; }
        }
        return true;
    }
};

static void test_lifecycle() {
    std::mt19937 rng(125250u);
    ModelState m(70000);
    int bad = -1;
    // (a) fresh prefill of 53,903 tokens (W124-D prompt), then host build.
    gen_rows(m.s, 53903, Dist::clustered, rng);
    m.written = 53903;
    m.L = 53903;
    m.host_build(0, 53903);
    CHECK(m.valid == 53903 / 64, "host build trusts every full block below end_tok");
    CHECK(m.trusted_boxes_fresh(bad), "after prefill every trusted box is fresh");
    // (b) 400 decode/verify steps with random acceptance 0..K (K = 2 => M = 3), drafts overwritten each step.
    const int K = 2;
    for (int step = 0; step < 400; ++step) {
        const int M = 1 + K;
        const int eff_past = m.L;                          // row 0 = bonus token at position L
        for (int t = eff_past; t < eff_past + M; ++t) {     // quant store of this step's rows
            int8_t nib[128];
            float sc[4];
            for (auto& v : nib) v = static_cast<int8_t>(rng() % 16);
            for (int g = 0; g < 4; ++g) sc[g] = 0.005f + 0.03f * (static_cast<float>(rng() % 1000) / 1000.0f);
            write_row(m.s.row(t), nib, sc);
        }
        m.written = std::max(m.written, eff_past + M);
        m.k1(eff_past, M);
        CHECK(m.trusted_boxes_fresh(bad), "decode step: every trusted box matches the current rows (no stale box)");
        if (!m.trusted_boxes_fresh(bad)) { std::fprintf(stderr, "[FAIL] stale trusted block %d at step %d\n", bad, step); break; }
        const int acc = static_cast<int>(rng() % (M + 1));   // 0..K accepted drafts (+ bonus)
        m.L = eff_past + std::min(M, acc + 1);              // bonus + accepted drafts committed
        CHECK(m.L <= m.written, "committed rows exist");
    }
    CHECK(m.L > 53903, "decode advanced the slot");
    // (c) Speculative rollback is implicit (rejected draft rows are simply overwritten next step,
    //     handled by K1). Explicit truncation to 20,000 rows: hook lowers the watermark.
    const int trunc = 20000;
    m.invalidate(trunc);
    CHECK(m.valid == trunc / 64, "truncation hook lowers the watermark to keep_rows / 64");
    CHECK(m.trusted_boxes_fresh(bad), "after truncation every trusted box is still fresh");
    // Next decode step at the truncated position: K1 must rebuild from the LOWERED watermark up to
    // the tail (catch-up), never trusting the stale blocks [trunc/64, old_valid).
    {
        const int M = 1 + K;
        const int eff_past = trunc;
        for (int t = eff_past; t < eff_past + M; ++t) {
            int8_t nib[128];
            float sc[4];
            for (auto& v : nib) v = static_cast<int8_t>(rng() % 16);
            for (int g = 0; g < 4; ++g) sc[g] = 0.01f;
            write_row(m.s.row(t), nib, sc);
        }
        m.written = std::max(m.written, eff_past + M);
        m.k1(eff_past, M);
        CHECK(m.trusted_boxes_fresh(bad), "after truncation + K1 catch-up every trusted box is fresh");
        if (!m.trusted_boxes_fresh(bad)) std::fprintf(stderr, "[FAIL] stale trusted block %d after truncation\n", bad);
        m.L = eff_past + 1;
    }
    // (d) Re-prefill continuation [20000, 45000) after the truncation: host build re-fills the gap.
    gen_rows(m.s, 45000, Dist::recency, rng, nullptr, 0, /*start=*/20000);   // continuation writes [20000, 45000) only
    m.written = 45000;
    m.L = 45000;
    m.host_build(20000, 45000);
    CHECK(m.valid == 45000 / 64, "host build after truncation re-fills [keep/64, end/64)");
    CHECK(m.trusted_boxes_fresh(bad), "after re-prefill every trusted box is fresh");
    // (e) W122 restore of a 32,768-token checkpoint into the same slot: rows [0, 32768) replaced.
    gen_rows(m.s, 32768, Dist::iid, rng);
    m.written = 32768;
    m.L = 32768;
    m.invalidate(0);
    CHECK(m.valid == 0, "restore invalidates from row 0");
    m.host_build(0, 32768);
    CHECK(m.valid == 512, "W122 restore rebuilds all 512 full blocks (warm hits prune immediately)");
    CHECK(m.trusted_boxes_fresh(bad), "after W122 restore every trusted box is fresh");
    // (f) Slot reset -> everything dropped.
    m.invalidate(0);
    CHECK(m.valid == 0 && m.trusted_boxes_fresh(bad), "reset drops every box");
    // Plan arithmetic edge cases.
    {
        const w125::TailPlan p = w125::plan_tail_rebuild(0, 0, 3, 4096);
        CHECK(p.first == 0 && p.full_upto == 0 && p.last_excl == 1 && p.total_tokens == 3, "fresh slot tail plan");
        const w125::TailPlan q = w125::plan_tail_rebuild(100, 6400, 3, 4096);   // eff_past 6400 = block 100 exactly
        CHECK(q.first == 99 && q.full_upto == 100 && q.last_excl == 101 && q.new_valid == 100, "tail plan at a block boundary");
        const w125::TailPlan r = w125::plan_tail_rebuild(100, 6401, 63, 4096);  // 6401 + 63 = 6464 = 101 blocks
        CHECK(r.full_upto == 101 && r.new_valid == 101 && r.first == 99, "tail plan extends watermark");
        const w125::TailPlan t = w125::plan_tail_rebuild(4096, 262140, 8, 4096);  // beyond the 262,144 ceiling
        CHECK(t.full_upto == 4096 && t.last_excl == 4096 && t.new_valid == 4096, "tail plan clamps to max_blocks");
        const w125::TailPlan u = w125::plan_tail_rebuild(50, 70000, 3, 4096);    // watermark far below the tail: catch-up range
        CHECK(u.first == 50 && u.last_excl > 1000, "catch-up starts at the lowered watermark");
        const w125::BuildPlan h = w125::plan_host_build(78, 5000, 9000, 4096);
        CHECK(h.first_block == 78 && h.num_blocks == 140 - 78 && h.total_tokens == 9000 && h.new_valid == 140, "host build re-fills from the lowered watermark");
        const w125::BuildPlan h2 = w125::plan_host_build(500, 100000, 100100, 4096);
        CHECK(h2.first_block == 500 && h2.new_valid == 1564 && h2.num_blocks == 1064, "host build from a stale-low host mirror");
    }
}

// ---------------------------------------------------------------------------
// 7. Fail-closed fallbacks + eligibility
// ---------------------------------------------------------------------------
static void test_fail_closed() {
    std::mt19937 rng(125700u);
    ParityStats st;
    // Overflow: a tiny active-list capacity forces overflow -> exact linear result.
    run_parity_case("overflow fail-closed", 8192, 3, 2048, Dist::recency, rng, st, 4096, /*max_active=*/4);
    run_parity_case("overflow fail-closed (cap 1)", 8192, 3, 2048, Dist::iid, rng, st, 4096, /*max_active=*/1);
    CHECK(st.fb >= 2, "overflow cases fell back to the exact linear scan");
    // Bypass: identical keys (0 % skippable) must bypass to linear and still match.
    ParityStats st2;
    run_parity_case("bypass identical", 8192, 3, 2048, Dist::identical, rng, st2);
    CHECK(st2.fb >= 1, "<15 % skip regime bypassed to linear");
    // tau window == topk: the sample minimum is still a valid 0-FN tau (parity must hold even in
    // this configuration the host eligibility rejects as `geometry`); nothing may go wrong.
    ParityStats st3;
    run_parity_case("tau == topk (rejected by eligibility, still exact)", 8192, 3, 2048, Dist::recency, rng, st3, /*tau_tokens=*/2048);
    CHECK(st3.scans == 1, "tau window == topk still produces an exact Top-K (fail-safe behind the host gate)");
    // should_keep_active thresholds.
    CHECK(!w125::should_keep_active(100, 100), "0 % skip -> bypass");
    CHECK(!w125::should_keep_active(86, 100), "14 % skip -> bypass");
    CHECK(w125::should_keep_active(85, 100), "15 % skip -> keep active list");
    CHECK(w125::should_keep_active(5, 100), "95 % skip -> keep");
    CHECK(!w125::should_keep_active(0, 0) && !w125::should_keep_active(-1, 10), "degenerate totals -> bypass");
    // Too long: device K5 rule mirrored + host eligibility.
    {
        w125::EligibilityInput in;
        in.enabled = true; in.idx_is_host = true; in.run_m = 3; in.topk = 2048; in.tau_tokens = 4096;
        in.live_scan_len = 262144; in.slot = 0; in.layer = 0; in.num_layers = 8;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::none, "262,144-token run is eligible");
        in.live_scan_len = 262145;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::too_long, "262,145-token run fails closed (too_long)");
        in.live_scan_len = 0;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::too_long, "zero-length run -> too_long (never pruned)");
        in.live_scan_len = 100000;
        in.enabled = false;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::disabled, "flag OFF -> disabled (legacy, not a fallback)");
        in.enabled = true; in.idx_is_host = false;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::geometry, "VRAM-resident idx -> geometry (not spilled)");
        in.idx_is_host = true; in.idx_int4 = false;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::geometry, "FP8 idx -> geometry");
        in.idx_int4 = true; in.idx_h = 8;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::geometry, "idx_h != 4 -> geometry");
        in.idx_h = 4; in.row_bytes = 80;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::geometry, "row bytes != 72 -> geometry");
        in.row_bytes = 72; in.run_m = 9;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::geometry, "M > 8 -> geometry");
        in.run_m = 8; in.tau_tokens = 2048;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::geometry, "tau window <= topk -> geometry");
        in.tau_tokens = 4096; in.slot = 4;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::no_state, "slot out of range -> no_state");
        in.slot = 0; in.layer = 8;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::no_state, "layer out of range -> no_state");
        in.layer = 7; in.has_state = false;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::no_state, "missing state -> no_state");
        in.has_state = true;
        CHECK(w125::check_eligibility(in) == w125::B4Box64Fallback::none, "valid spilled run -> none");
        // Device K5 too-long rule: total > max_blocks * 64 -> overflow flag (linear).
        Slot s(64 * 4);
        gen_rows(s, 64 * 4, Dist::iid, rng);
        BoxStore bx(4);
        for (int b = 0; b < 4; ++b) build_block_cpu(s, b, 64 * 4, bx);
        std::vector<float> q, w;
        random_query(rng, q, w, 3, false);
        const PrunedResult r = simulate_pruned(s, bx, 4, /*eff_past=*/254, 3, 2048, 2048, /*max_blocks=*/4, 9999, q, w);
        CHECK(r.toolong, "K5 rule: eff_past + M > max_blocks * 64 -> fail closed (254 + 3 = 257 > 256)");
    }
    // Exponential probe backoff arithmetic (device-only state; a backoff step is an exact linear scan).
    {
        int streak = 0;
        CHECK(w125::next_probe_backoff(0, streak, true) == 1 && streak == 1, "1st bypass -> skip the next 1 scan");
        CHECK(w125::next_probe_backoff(0, streak, true) == 2 && streak == 2, "2nd bypass -> skip the next 2 scans");
        CHECK(w125::next_probe_backoff(0, streak, true) == 4 && streak == 3, "3rd bypass -> skip the next 4 scans (exponential)");
        CHECK(w125::next_probe_backoff(4, streak, true) == 3 && streak == 3, "backoff countdown 4 -> 3 (streak held)");
        CHECK(w125::next_probe_backoff(1, streak, true) == 0 && streak == 3, "backoff countdown 1 -> 0 (probe again next scan)");
        int b = 0;
        for (int k = 4; k <= 7; ++k) { b = w125::next_probe_backoff(0, streak, true); }
        CHECK(b == 64 && streak == 7, "7th bypass -> 64-scan backoff (2^6)");
        for (int i = 0; i < 100; ++i) b = w125::next_probe_backoff(0, streak, true);
        CHECK(b == 64 && streak == w125::kMaxProbeBackoff, "streak saturates at the backoff ceiling (64)");
        CHECK(w125::next_probe_backoff(0, streak, false) == 0 && streak == 0, "a pruned scan resets the streak");
        // Amortised: in a permanent zero-skip regime the probe runs once per 65 scans after the
        // 1+2+4+8+16+32+64 ramp (never stuck; <= 64-step recovery when the regime starts pruning).
        streak = 0; b = 0;
        int probes = 0;
        for (int i = 0; i < 10000; ++i) {
            if (b > 0) { --b; continue; }
            ++probes; b = w125::next_probe_backoff(0, streak, true);
        }
        CHECK(probes < 200, "10,000 zero-skip steps probe < 200 times (overhead amortised away)");
        // Recovery bound: a pruned result during a probe immediately clears the backoff.
        CHECK(w125::next_probe_backoff(0, streak, false) == 0, "probe that prunes clears the backoff at once");
    }
    // tau helpers.
    CHECK(w125::clamp_tau_tokens(0, 2048) == 4096 && w125::clamp_tau_tokens(2048, 2048) == 2112, "clamp_tau_tokens default / lift above topk");
    CHECK(w125::clamp_tau_tokens(999999, 2048) == 16384 && w125::clamp_tau_tokens(5, 2048) == 2112, "clamp_tau_tokens clamps to [1024, 16384] then above topk");
    {
        const w125::TauWindow w0 = w125::plan_tau_window(100000, 4096);
        CHECK(w0.lo == 95904 && w0.cnt == 4096 && (w0.lo % 2) == 0, "tau window = last 4096 rows below vis_min, even base");
        const w125::TauWindow w1 = w125::plan_tau_window(1001, 4096);
        CHECK(w1.lo == 0 && w1.cnt == 1001, "short slot: window is [0, vis_min)");
        const w125::TauWindow w2 = w125::plan_tau_window(0, 4096);
        CHECK(w2.lo == 0 && w2.cnt == 0, "empty slot: empty window");
        for (int vis = 1; vis < 5000; vis += 7) {
            const w125::TauWindow w = w125::plan_tau_window(vis, 4096);
            CHECK(w.lo <= vis && w.cnt == vis - w.lo && w.cnt <= 4096 && (w.lo % 2) == 0, "tau window invariants");
        }
    }
    // tau_from_bin_lower_bound monotone and <= lb.
    for (float lb : {1.0f, 0.5f, 100.0f, -3.0f, 1e-5f}) {
        const float t = w125::tau_from_bin_lower_bound(lb);
        CHECK(t <= lb, "tau <= bin lower bound (0-FN)");
    }
    CHECK(w125::tau_from_bin_lower_bound(-3.402823466e+38f) == -3.0e38f, "bottom bin -> no-prune tau");
}

// ---------------------------------------------------------------------------
// 8. Static source audit
// ---------------------------------------------------------------------------
static void test_static_audit(const std::filesystem::path& repo_root) {
    const std::filesystem::path eng = repo_root / "csrc" / "nemochonk" / "nemochonk_engine.cu";
    const std::filesystem::path hpp = repo_root / "include" / "nemochonk_engine.hpp";
    const std::filesystem::path kcu = repo_root / "csrc" / "nemochonk" / "nemochonk_kernels.cu";
    const std::filesystem::path kch = repo_root / "include" / "nemochonk_kernels.cuh";
    const std::filesystem::path wcu = repo_root / "csrc" / "nemochonk" / "nemochonk_w125_b4_vram_box64.cu";
    const std::filesystem::path wh = repo_root / "include" / "nemochonk_w125_b4_vram_box64.hpp";
    const std::filesystem::path http = repo_root / "csrc" / "nemochonk" / "nemochonk_http_server.cpp";
    const std::string e = read_file_str(eng), h = read_file_str(hpp), k = read_file_str(kcu), kc = read_file_str(kch),
                      w = read_file_str(wcu), whs = read_file_str(wh), hp = read_file_str(http);
    if (e.empty() || h.empty() || k.empty() || kc.empty() || w.empty() || whs.empty() || hp.empty()) {
        ++g_skip;
        std::fprintf(stderr, "[SKIP] static audit: sources not readable under %s\n", repo_root.string().c_str());
        return;
    }
    // (a) New HIP TU: no sync / memcpy / memset / malloc / host alloc anywhere (graphs + arena invariant).
    for (const char* bad : {"cudaMemcpy", "cudaMemset", "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", "cudaFree",
                            "hipMemcpy", "hipMemset", "hipStreamSynchronize", "hipMalloc", "cudaHostAlloc"}) {
        CHECK(count_substr(w, bad) == 0, bad);
    }
    CHECK(count_substr(w, "__launch_bounds__") == 5, "5 launch-bounded kernels (K1..K5)");
    CHECK(count_substr(w, "s_keep = s_must;") == 1, "K4 passes mandatory retention to the active list");
    CHECK(count_substr(w, "launch_dsa_idx_stream_decode_i4_fast(") == 2, "pruned scan feeds the untouched fast kernel (+ linear fail-closed)");
    CHECK(count_substr(w, "/*idx_is_vram=*/0)") == 2, "explicit host-residency (no pointer probe) in graph path");
    // (b) The fast kernel itself is untouched: no active-list / ctrl plumbing was added to it.
    const size_t kbegin = k.find("void dsa_idx_stream_decode_i4_fast_kernel(");
    const size_t kend = k.find("\n}\n", kbegin);
    CHECK(kbegin != std::string::npos && kend != std::string::npos, "fast kernel found");
    CHECK(count_substr(k.substr(kbegin, kend - kbegin), "idx_is_vram") == 0, "fast kernel body has no Wave-125-A edits");
    CHECK(count_substr(k, "nullptr, nullptr, nullptr, 64, nullptr, nullptr, nullptr, 0); break;") == 8, "legacy linear launcher switch still passes nullptr active args (8 M cases)");
    CHECK(count_substr(k, "const bool cold_is_dev = (idx_is_vram >= 0) ? (idx_is_vram > 0) : is_ptr_device_memory(idx_k_cold);") == 1, "i4_fast launcher residency probe made explicit, legacy -1 default");
    CHECK(count_substr(kc, "    int idx_is_vram = -1);") == 2, "i4_fast declaration default idx_is_vram = -1 (legacy callers unchanged; same default as the legacy _impl)");
    {
        const size_t fb = kc.find("void launch_dsa_idx_stream_decode_i4_fast(");
        const size_t fe = kc.find(");", fb);
        CHECK(fb != std::string::npos && fe != std::string::npos && kc.substr(fb, fe - fb).find("int idx_is_vram = -1") != std::string::npos,
              "i4_fast declaration carries the explicit idx_is_vram default");
    }
    // (c) Engine: the pruned path has no sync / memcpy / malloc; hooks are wired; OFF => early return.
    const size_t tb = e.find("bool NemoChonkEngine::w125_b4_box64_try_pruned_scan(");
    const size_t te = e.find("\nhf::nemochonk::w125::B4VramBox64Telemetry NemoChonkEngine::w125_b4_vram_box64_telemetry()", tb);
    CHECK(tb != std::string::npos && te != std::string::npos, "try_pruned_scan found");
    const std::string tbody = e.substr(tb, te - tb);
    for (const char* bad : {"cudaMemcpy", "cudaMemset", "Synchronize", "cudaMalloc", "cudaFree", "cudaHostAlloc"}) {
        CHECK(count_substr(tbody, bad) == 0, bad);
    }
    CHECK(count_substr(tbody, "if (!w125_b4_box64_enabled_ || !w125_b4_box64_alloc_ok_) return false;") == 1, "flag OFF => legacy path, no fallback counted");
    CHECK(count_substr(tbody, "check_eligibility(in)") == 1 && count_substr(tbody, "launch_w125_b4_box64_pruned_scan(") == 1, "eligibility then launch");
    CHECK(count_substr(e, "if (!w125_b4_box64_try_pruned_scan(") == 1, "exactly one pruned call site in run_mixer");
    CHECK(count_substr(e, "launch_dsa_idx_score_topk_stream_dpos(") >= 4, "legacy stream_dpos launcher still present (fallback + other paths)");
    CHECK(count_substr(e, "void NemoChonkEngine::init_w125_b4_vram_box64_buffers() {") == 1 &&
          count_substr(e, "resolve_bool_env(\"NEFON_B4_VRAM_BOX64_INDEX\", false)") == 1, "flag read once with default false");
    CHECK(count_substr(e, "if (!w125_b4_box64_enabled_) return;   // default OFF") == 1, "OFF => zero allocation");
    CHECK(count_substr(e, "!w125ns::box64_fits_budget(layers, slots, mb)) {") == 1, "init enforces the 17.00 MiB budget (fail-closed)");
    CHECK(count_substr(e, "init_w125_b4_vram_box64_buffers();") == 1 && count_substr(e, "release_w125_b4_vram_box64_buffers();  // Wave-125-A: cudaFree") == 1, "init/destructor wired");
    CHECK(count_substr(e, "w51_stream_is_capturing(stream_)) return;") >= 3, "host build / push / poll refuse to run inside a capture");
    // Invalidation hooks: every Wave-115 per-slot hook has a Wave-125-A twin.
    CHECK(count_substr(e, "w115_b4_idx_invalidate_slot(") == 7 && count_substr(e, "w125_b4_box64_invalidate_slot(") == 7, "every W115 per-slot hook (6 sites + definition) has a W125 twin (6 sites + definition)");
    CHECK(count_substr(e, "w115_b4_idx_invalidate_all();") <= count_substr(e, "w125_b4_box64_invalidate_all();") + 1, "every W115 all-hook has a W125 twin (+ reset via invalidate_sid_block_summaries)");
    CHECK(count_substr(e, "w125_b4_box64_invalidate_all();  // Wave-125-A: every path that drops the SID summaries") == 1, "reset_sequence_impl covered via invalidate_sid_block_summaries");
    CHECK(count_substr(e, "w125_b4_box64_host_build(slot, kv_row_offset_, start_tok, count);") == 1, "prefill_slot_range builds after superbatch + chunks");
    CHECK(count_substr(e, "w125_b4_box64_host_build(slot, kv_row_offset_, start_pos, start_pos + count);") == 1, "append_tokens_to_slot builds");
    CHECK(count_substr(e, "w125_b4_box64_host_build(slot, static_cast<size_t>(slot) * static_cast<size_t>(stride), 0, n);") == 1, "W122 restore builds [0, n)");
    CHECK(count_substr(e, "w125_b4_box64_poll_dev_stats();") == 1 && count_substr(e, "w125_b4_box64_poll_dev_stats() noexcept {") == 1, "device stats folded once per drained step");
    CHECK(count_substr(h, "hf::nemochonk::w125::B4VramBox64Telemetry w125_b4_vram_box64_telemetry() const noexcept;") == 1, "engine declares the telemetry snapshot");
    // (d) /api/stats keys.
    for (const char* key : {"\"b4_vram_box64_enabled\"", "\"b4_vram_box64_bytes\"", "\"b4_vram_box64_scans\"",
                            "\"b4_vram_box64_fallbacks\"", "\"b4_vram_box64_blocks_total\"", "\"b4_vram_box64_blocks_active\""}) {
        CHECK(count_substr(hp, key) == 1, key);
    }
    CHECK(count_substr(hp, "{\"batch_unlock\", [&]() -> nlohmann::json {") == 1, "keys live under batch_unlock");
    // (e) Header invariants: box layout mirrors the certified Wave-85 layout; default OFF constant.
    CHECK(w125::kBlockSize == b64::kBlockSize && w125::kHeadDim == b64::kHeadDim && w125::kHeads == b64::kHeads, "layout constants re-exported from Wave-85");
    CHECK(count_substr(whs, "NEFON_B4_VRAM_BOX64_INDEX") >= 1, "header documents the flag");
}

int main(int argc, char** argv) {
    std::filesystem::path repo_root;
    if (argc > 1) {
        repo_root = std::filesystem::path(argv[1]);
    } else {
        repo_root = std::filesystem::path(__FILE__).parent_path().parent_path();
    }
    std::fprintf(stderr, "[w125-a] budget\n");
    test_budget();
    std::fprintf(stderr, "[w125-a] registry\n");
    test_registry();
    std::fprintf(stderr, "[w125-a] zero-FN bound\n");
    test_zero_fn_bound();
    std::fprintf(stderr, "[w125-a] lifecycle\n");
    test_lifecycle();
    std::fprintf(stderr, "[w125-a] fail-closed + eligibility\n");
    test_fail_closed();
    std::fprintf(stderr, "[w125-a] Top-K parity (8K / 68K / 262K)\n");
    test_topk_parity();
    test_wht_pruning();
    std::fprintf(stderr, "[w125-a] static audit (%s)\n", repo_root.string().c_str());
    test_static_audit(repo_root);

    std::fprintf(stderr, "\n==================== W125-A SUMMARY ====================\n");
    std::fprintf(stderr, "PASS: %d  FAIL: %d  SKIP: %d\n", g_pass, g_fail, g_skip);
    std::fprintf(stderr, "========================================================\n");
    return g_fail == 0 ? 0 : 1;
}
