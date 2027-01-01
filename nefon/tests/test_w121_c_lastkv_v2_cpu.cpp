// Standalone Linux CPU test for Wave-121 Track C (LastKV v2: M_idx loader and projection mirror,
// causal split, online-LSE merge, LSE export math, v2 device buffer, /health). Self-contained with
// in-memory safetensors; pass the v2 contract directory as argv[1] or in LASTKV_V2_DIR to also load
// the two certified step-0 files.
#include "nemochonk_lastkv_adapter.hpp"
#include "nemochonk_lastkv_device.hpp"
#include "nemochonk_lastkv_device.cuh"
#include "settings_registry.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

#ifdef NDEBUG
#error Run the LastKV v2 test with assertions enabled
#endif

namespace lk = hf::nemochonk::lastkv;
namespace v2 = hf::core_v8::lastkv_v2;
using Json = nlohmann::json;

static uint64_t g_checks = 0;
#define CHECK(c) do { ++g_checks; assert(c); } while (0)

static constexpr float kInf = std::numeric_limits<float>::infinity();
static constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

static uint64_t next_u64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static float uniform(uint64_t& s, float lo, float hi) {
    return lo + (hi - lo) * float(double(next_u64(s) >> 11) * 0x1p-53);
}
static uint32_t bits(float f) { return lk::lse_f32_bits(f); }

// ---------------------------------------------------------------------------
// In-memory safetensors fixture
// ---------------------------------------------------------------------------
struct Fixture {
    bool two = true;
    std::string step0 = "true", schema = "lastkv_nope_dsa_v2", idx_dtype = "BF16";
    int idx_dim = 128;
    std::function<uint16_t(int q, char which, int row, int col)> entry;  // null = identity
    float alpha = 0.f, bias = 0.f;

    std::string build() const {
        Json root;
        root["__metadata__"] = {{"mode", two ? "8to2l" : "8to1l"}, {"step0_identity", step0},
            {"schema_version", schema}, {"exl3_mul1_locked", "true"}, {"head_dim", "256"}, {"h_q", "16"},
            {"h_kv", "1"}, {"qk_rope_head_dim", "0"}, {"sink_tokens", "1024"}, {"chunk_size", "2048"},
            {"donor_qos", two ? "3,7" : "7"}, {"consumer_qos", two ? "0,1,2,4,5,6" : "0,1,2,3,4,5,6"},
            {"idx_dim", "128"}, {"s_recent", "5120"}, {"contract", "nemochonk_lastkv_v2_contract.hpp"}};
        std::string data;
        auto add = [&](const std::string& name, const std::string& dtype, const Json& shape, const void* p, size_t n) {
            root[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {data.size(), data.size() + n}}};
            data.append(static_cast<const char*>(p), n);
        };
        const auto mode = two ? lk::Mode::two : lk::Mode::one;
        for (bool matrices : {false, true})
            for (int q = 0; q < 8; ++q) {
                const int d = lk::donor(mode, q);
                if (d == q) continue;
                const auto pre = "lastkv.consumer_qo" + std::to_string(q) + ".donor_qo" + std::to_string(d) + ".";
                if (!matrices) {
                    std::array<float, 16> b;
                    b.fill(bias);
                    add(pre + "alpha_logit", "F32", {1}, &alpha, 4);
                    add(pre + "far_lse_bias", "F32", {16}, b.data(), 64);
                    continue;
                }
                auto mat = [&](const char* name, char which, int dim, const std::string& dtype) {
                    std::vector<uint16_t> m(size_t(dim) * size_t(dim));
                    for (int r = 0; r < dim; ++r)
                        for (int c = 0; c < dim; ++c)
                            m[size_t(r) * size_t(dim) + size_t(c)] =
                                entry ? entry(q, which, r, c) : uint16_t(r == c ? 0x3f80 : 0);
                    add(pre + name, dtype, {dim, dim}, m.data(), m.size() * 2);
                };
                mat("m_idx", 'i', idx_dim, idx_dtype);
                mat("m_k", 'k', 256, "BF16");
                mat("m_v", 'v', 256, "BF16");
            }
        const auto header = root.dump();
        const uint64_t len = header.size();
        std::string out(reinterpret_cast<const char*>(&len), 8);
        return out + header + data;
    }
};

static std::unique_ptr<lk::Adapter> load_bytes(const std::string& bytes) {
    std::FILE* f = std::tmpfile();
    assert(f && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size() && std::fflush(f) == 0);
    struct Close { std::FILE* f; ~Close() { std::fclose(f); } } close{f};
    return lk::load(("/proc/self/fd/" + std::to_string(fileno(f))).c_str());
}
static bool rejected(const std::string& bytes) {
    try { (void)load_bytes(bytes); } catch (const std::exception&) { return true; }
    return false;
}

// Small asymmetric residual: ||M - I||_2 <= ||M - I||_F < 1, distinct per layer and matrix.
static uint16_t trained_entry(int q, char which, int row, int col) {
    uint64_t s = uint64_t(q) << 40 | uint64_t(uint8_t(which)) << 32 | uint64_t(row) << 16 | uint64_t(col);
    return lk::f32_to_bf16_rne((row == col ? 1.f : 0.f) + uniform(s, -0.004f, 0.004f));
}

// ---------------------------------------------------------------------------
// 1. Loader
// ---------------------------------------------------------------------------
static void check_step0(const lk::Adapter& a) {
    CHECK(a.contract_version == 2 && a.step0_identity);
    int consumers = 0;
    for (int q = 0; q < 8; ++q) {
        const auto& l = a.layers[size_t(q)];
        if (lk::donor(a.mode, q) == q) { CHECK(l.m_idx.empty() && l.m_k.empty() && l.m_v.empty()); continue; }
        ++consumers;
        CHECK(l.m_idx.size() == 128 * 128 && l.m_k.size() == 65536 && l.m_v.size() == 65536);
        for (size_t i = 0; i < l.m_idx.size(); ++i) CHECK(l.m_idx[i] == v2::step0_identity_bits(i, 128));
        for (size_t i = 0; i < 65536; ++i)
            CHECK(l.m_k[i] == v2::step0_identity_bits(i, 256) && l.m_v[i] == l.m_k[i]);
        CHECK(l.alpha_logit == 0.f);
        for (float b : l.far_lse_bias) CHECK(b == 0.f);
    }
    CHECK(consumers == int(v2::num_consumers(lk::contract_mode(a.mode))));
    const auto packed = lk::pack_device_matrices_v2(a);
    CHECK(packed.size() * 2 == lk::matrix_buffer_v2(a.mode).matrix_bytes);
}

static void check_loader() {
    for (bool two : {true, false}) {
        Fixture f;
        f.two = two;
        const auto bytes = f.build();
        check_step0(*load_bytes(bytes));
        CHECK(rejected(bytes.substr(0, bytes.size() - 1)));
        CHECK(rejected(bytes + "x"));
        for (auto [needle, repl] : std::map<std::string, std::string>{
                 {"m_idx", "m_idy"}, {"[128,128]", "[128,129]"}, {"5120", "5121"}, {"_v2\"", "_v3\""},
                 {"\"step0_identity\":\"true\"", "\"step0_identity\":\"TRUE\""}}) {
            auto bad = bytes;
            bad.replace(bad.find(needle), needle.size(), repl);
            CHECK(rejected(bad));
        }
    }
    Fixture f;
    f.schema = "lastkv_nope_dsa_v1";  // v2 payload may not masquerade as v1
    CHECK(rejected(f.build()));
    f = {}; f.idx_dtype = "F16"; CHECK(rejected(f.build()));
    f = {}; f.idx_dim = 64; CHECK(rejected(f.build()));
    f = {}; f.alpha = 0.5f; CHECK(rejected(f.build()));
    f = {}; f.bias = -0.f; CHECK(rejected(f.build()));
    // A trained payload labelled step-0 is rejected, each matrix on its own.
    for (char target : {'i', 'k', 'v'}) {
        f = {};
        f.entry = [target](int q, char w, int r, int c) {
            return uint16_t(q == 6 && w == target && r == 3 && c == 5 ? 1 : r == c ? 0x3f80 : 0);
        };
        CHECK(rejected(f.build()));
    }
}

static void check_trained() {
    Fixture f;
    f.step0 = "false"; f.entry = trained_entry; f.alpha = 0.25f; f.bias = -0.5f;
    const auto a = load_bytes(f.build());
    CHECK(a->contract_version == 2 && !a->step0_identity);
    CHECK(a->layers[0].alpha_logit == 0.25f && a->layers[6].far_lse_bias[15] == -0.5f);
    CHECK(a->layers[1].m_idx[3 * 128 + 7] == trained_entry(1, 'i', 3, 7));
    CHECK(a->layers[1].m_k[3 * 256 + 7] == trained_entry(1, 'k', 3, 7));
    CHECK(a->layers[1].m_v[3 * 256 + 7] == trained_entry(1, 'v', 3, 7));
    // A step-0 payload labelled trained is inside the envelope.
    Fixture id; id.step0 = "false";
    CHECK(load_bytes(id.build())->step0_identity == false);
    for (float bad : {kNaN, kInf}) {
        auto g = f; g.bias = bad; CHECK(rejected(g.build()));
        g = f; g.alpha = bad; CHECK(rejected(g.build()));
    }
    for (char target : {'i', 'k', 'v'})
        for (uint16_t payload : {uint16_t(0x7fc0), uint16_t(0xff80), uint16_t(0x4040) /* 3.0: ||R||_2 = 2 */}) {
            auto g = f;
            g.entry = [=](int q, char w, int r, int c) {
                return q == 5 && w == target && r == 9 && c == 9 ? payload : trained_entry(q, w, r, c);
            };
            CHECK(rejected(g.build()));
        }
    // Spectral bound: M = 0 and M = 2I sit exactly on ||R||_2 = 1. A rank-one residual of norm 1.02
    // spread over every entry (max entry 0.008, Frobenius far inside sqrt(128)) is rejected, 0.98 passes.
    std::vector<uint16_t> m(128 * 128, 0);
    CHECK(lk::trained_matrix_ok(m, 128));
    for (size_t i = 0; i < 128; ++i) m[i * 129] = 0x4000;
    CHECK(lk::trained_matrix_ok(m, 128));
    m[1] = 0x3e00;
    CHECK(!lk::trained_matrix_ok(m, 128));
    for (float norm : {0.98f, 1.02f}) {
        for (size_t i = 0; i < m.size(); ++i)
            m[i] = lk::f32_to_bf16_rne((i % 129 == 0 ? 1.f : 0.f) + norm / 128.f);
        // BF16 rounds 1 + 0.0077 to 1.0078125, a diagonal shift below 2e-4; neither verdict moves.
        CHECK(lk::trained_matrix_ok(m, 128) == (norm < 1.f));
    }
    CHECK(!lk::trained_matrix_ok(m, 256));
}

// ---------------------------------------------------------------------------
// 2. M_idx projection mirror and pack orientation
// ---------------------------------------------------------------------------
static size_t projection_diff_bits(const lk::Adapter& a, uint64_t seed) {
    const auto mb = lk::matrix_buffer_v2(a.mode);
    const auto packed = lk::pack_device_matrices_v2(a);
    const auto core = lk::pack_device_matrices(a);
    CHECK(std::equal(core.begin(), core.end(), packed.begin()));  // v1 block is an unchanged prefix
    std::vector<float> x(16 * 128), y(16 * 128);
    size_t diff = 0;
    for (int q = 0; q < 8; ++q) {
        const uint64_t off = mb.m_idx_t_offset[size_t(q)];
        if (lk::donor(a.mode, q) == q) { CHECK(off == lk::kNoOffset); continue; }
        for (auto& v : x) v = uniform(seed, -2.f, 2.f);
        const auto& m = a.layers[size_t(q)].m_idx;
        lk::cpu_project_idx_rows(x.data(), 16, packed.data() + off / 2, y.data());
        for (size_t r = 0; r < 16; ++r)
            for (size_t n = 0; n < 128; ++n) {
                // Independent oracle straight from the definition X @ M^T, untransposed storage.
                float acc = 0.f;
                for (size_t k = 0; k < 128; ++k)
                    acc = std::fmaf(x[r * 128 + k], lk::bf16_to_f32(m[n * 128 + k]), acc);
                diff += size_t(std::popcount(bits(acc) ^ bits(y[r * 128 + n])));
                if (a.step0_identity) CHECK(y[r * 128 + n] == x[r * 128 + n]);
                ++g_checks;
            }
    }
    return diff;
}

static void check_projection() {
    for (bool two : {true, false}) {
        Fixture f; f.two = two;
        CHECK(projection_diff_bits(*load_bytes(f.build()), 1) == 0);
        f.step0 = "false"; f.entry = trained_entry;
        const auto a = load_bytes(f.build());
        CHECK(projection_diff_bits(*a, 2) == 0);
        // Reading the matrix untransposed must be visible.
        std::vector<float> x(128), right(128), wrong(128);
        uint64_t s = 3;
        for (auto& v : x) v = uniform(s, -2.f, 2.f);
        const auto packed = lk::pack_device_matrices_v2(*a);
        lk::cpu_project_idx_rows(x.data(), 1, packed.data() + lk::matrix_buffer_v2(a->mode).m_idx_t_offset[0] / 2, right.data());
        lk::cpu_project_idx_rows(x.data(), 1, a->layers[0].m_idx.data(), wrong.data());
        float dev = 0.f;
        for (size_t i = 0; i < 128; ++i) dev = std::max(dev, std::abs(right[i] - wrong[i]));
        CHECK(dev > 1e-3f);
        auto broken = *a;
        broken.layers[2].m_idx[17] = 0x7f80;
        bool threw = false;
        try { (void)lk::pack_device_matrices_v2(broken); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        broken.layers[2].m_idx.clear();
        threw = false;
        try { (void)lk::pack_device_matrices_v2(broken); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
}

// ---------------------------------------------------------------------------
// 3. Causal split and routing controller
// ---------------------------------------------------------------------------
static void check_split() {
    using E = v2::SplitError;
    const lk::DeviceState off;
    CHECK(lk::causal_split_self_test());
    for (uint32_t t0 : {0u, 1u, 100u, 5111u, 5112u, 5118u, 5119u, 5120u, 6000u, 131072u, 8000000u})
        for (uint32_t m = 1; m <= 8; ++m) {
            const auto p = lk::plan_route(off, lk::Mode::two, 0, t0, m, false);
            CHECK(p.split_ok && !p.route.active);
            for (uint32_t t = t0; t < t0 + m; ++t) {
                const auto s = v2::decode_split(t, 5120, m);
                CHECK(v2::validate_causal_split(s) == E::none);
                CHECK(s.far_count + s.local_count == t + 1 && s.far_count == s.local_start);
                CHECK(s.far_count <= t0);                       // nothing from the running block
                CHECK((s.far_count == 0) == (t < 5120));        // cold start
                CHECK(s.local_count == std::min(t + 1, 5120u));
            }
        }
    for (uint32_t c : {0u, 2048u, 4096u, 5120u, 5121u, 20000u, 1000000u})
        for (uint32_t n : {1u, 500u, 2048u}) {
            const auto p = lk::plan_route(off, lk::Mode::one, 2, c, n, true);
            CHECK(p.split_ok && p.last.far_count <= c && p.first.far_count == p.last.far_count);
            CHECK(p.last.t == c + n - 1 && p.last.local_start == (c > 5120 ? c - 5120 : 0));
        }
    CHECK(v2::validate_causal_split({6000, 881, 882, 5120, 1, false}) == E::donor_overlap);
    CHECK(v2::validate_causal_split({6000, 881, 880, 5120, 1, false}) == E::causal_gap);
    CHECK(v2::validate_causal_split({6000, 881, 881, 5119, 1, false}) == E::partition_incomplete);
    CHECK(v2::validate_causal_split({6000, 6001, 6001, 1, 1, false}) == E::same_step_donor_read);
    CHECK(v2::validate_causal_split({6000, 881, 881, 0, 1, false}) == E::local_branch_empty);
    for (uint32_t m : {0u, 9u}) {
        CHECK(v2::validate_causal_split(v2::decode_split(6000, 5120, m)) == E::mtp_block_out_of_range);
        CHECK(lk::plan_route(off, lk::Mode::two, 0, 6000, m, false).error == E::mtp_block_out_of_range);
    }
    CHECK(!lk::plan_route(off, lk::Mode::two, 0, 0xFFFFFFFEu, 8, false).split_ok);  // no wraparound
    // Legal per row for the contract, illegal for the block: with a 4-row window, row t0+7 would read
    // donor rows t0 .. t0+3 that donors 3/7 have not stored yet.
    CHECK(v2::is_valid_causal_split(v2::decode_split(6007, 4, 8)));
    CHECK(lk::plan_route(off, lk::Mode::two, 0, 6000, 8, false, 4).error == E::same_step_donor_read);

    // The route opens only with a live gate, a ready validator, a consumer layer and a legal split.
    lk::DeviceState on;
    on.routing_active = true;
    CHECK(!lk::plan_route(on, lk::Mode::two, 0, 6000, 1, false).route.active);
    on.causal_split_ready = true;
    const auto p = lk::plan_route(on, lk::Mode::two, 0, 6000, 1, false);
    CHECK(p.route.active && p.route.donor_qo == 3);
    CHECK(!lk::plan_route(on, lk::Mode::two, 3, 6000, 1, false).route.active);
    CHECK(!lk::plan_route(on, lk::Mode::two, 0, 6000, 9, false).route.active);
    CHECK(!lk::plan_route(on, lk::Mode::full_8l, 0, 6000, 1, false).route.active);
}

// ---------------------------------------------------------------------------
// 4. Shared exp/log, online-LSE merge against dense joint attention, LSE export
// ---------------------------------------------------------------------------
static void check_math() {
    CHECK(lk::exp64_nonpos(0.0) == 1.0 && lk::exp64_nonpos(-701.0) == 0.0 && lk::log64_pos(1.0) == 0.0);
    uint64_t s = 11;
    double worst_e = 0, worst_l = 0;
    for (int i = 0; i < 200000; ++i) {
        const double x = -double(uniform(s, 0.f, i % 2 ? 1.f : 690.f));
        worst_e = std::max(worst_e, std::abs(lk::exp64_nonpos(x) / std::exp(x) - 1.0));
        const double y = double(uniform(s, 1.f, i % 2 ? 2.f : 1e6f));
        worst_l = std::max(worst_l, std::abs(lk::log64_pos(y) - std::log(y)) / std::max(1.0, std::log(y)));
    }
    CHECK(worst_e < 1e-15 && worst_l < 1e-15);
    std::printf("  exp64 max rel err %.2e, log64 max err %.2e vs libm\n", worst_e, worst_l);
}

// Softmax attention of one head over `n` rows of (logit, value[256]); dense FP64 reference.
static void attend(const std::vector<float>& logit, const std::vector<float>& val, size_t from, size_t to,
                   std::vector<double>& o, double& lse) {
    double m = -std::numeric_limits<double>::infinity(), l = 0;
    for (size_t i = from; i < to; ++i) m = std::max(m, double(logit[i]));
    o.assign(256, 0.0);
    for (size_t i = from; i < to; ++i) {
        const double w = std::exp(double(logit[i]) - m);
        l += w;
        for (size_t d = 0; d < 256; ++d) o[d] += w * double(val[i * 256 + d]);
    }
    for (auto& v : o) v /= l > 0 ? l : 1.0;
    lse = from == to ? -std::numeric_limits<double>::infinity() : m + std::log(l);
}

static void check_merge() {
    uint64_t s = 21;
    double max_do = 0, max_do_wide = 0, max_dlse = 0, max_contract = 0;
    const size_t n = 64;
    std::vector<float> logit(n), val(n * 256), ol(256), od(256), out(256), ref(256);
    std::vector<double> l64, d64, j64;
    for (int trial = 0; trial < 400; ++trial) {
        const float spread = trial % 3 == 0 ? 0.5f : trial % 3 == 1 ? 8.f : 60.f;
        for (auto& v : logit) v = uniform(s, -spread, spread);
        for (auto& v : val) v = uniform(s, -1.f, 1.f);
        const size_t far = trial % 10 == 0 ? 0 : 1 + size_t(next_u64(s) % (n - 1));
        double ll, ld, lj;
        attend(logit, val, far, n, l64, ll);
        attend(logit, val, 0, far, d64, ld);
        attend(logit, val, 0, n, j64, lj);
        for (size_t i = 0; i < 256; ++i) { ol[i] = float(l64[i]); od[i] = float(d64[i]); }
        const float fl = float(ll), fd = float(ld);
        float lse = 0, lse_ref = 0;
        lk::cpu_merge_rows(ol.data(), &fl, od.data(), &fd, {}, 1, out.data(), &lse);
        CHECK(v2::merge_local_donor_online_lse(ol.data(), fl, od.data(), fd, uint32_t(far), ref.data(), lse_ref));
        // The branch LSEs arrive rounded to FP32. An LSE error e moves O by at most e * |ol - od| / 4,
        // so 1e-6 is attainable for small |LSE| only; at |LSE| ~ 50 the rounding alone allows ~2e-6.
        // Both are checked: the flat 1e-6 up to spread 8, the derived rounding bound everywhere.
        auto half_ulp = [](float v) { return std::isinf(v) ? 0.0 : 0.5 * double(std::nextafter(std::abs(v), kInf) - std::abs(v)); };
        const double e_lse = half_ulp(fl) + half_ulp(fd);
        for (size_t i = 0; i < 256; ++i) {
            const double err = std::abs(double(out[i]) - j64[i]);
            CHECK(err <= 0.25 * e_lse * std::abs(l64[i] - d64[i]) + 1.2e-7);
            double& worst = spread > 8.f ? max_do_wide : max_do;
            worst = std::max(worst, err);
            max_contract = std::max(max_contract, std::abs(double(out[i]) - double(ref[i])));
        }
        max_dlse = std::max(max_dlse, std::abs(double(lse) - lj) / std::max(1.0, std::abs(lj)));
        if (far == 0) {
            CHECK(bits(lse) == bits(fl) && std::memcmp(out.data(), ol.data(), 1024) == 0);
        }
    }
    CHECK(max_do <= 1e-6 && max_dlse <= 1e-6 && max_contract <= 1.2e-7);
    std::printf("  merge vs dense joint attention: max|dO|=%.3g (|logit|<=8), %.3g (|logit|<=60, FP32 LSE rounding), max rel dLSE=%.3g; vs contract reference max|dO|=%.3g\n",
                max_do, max_do_wide, max_dlse, max_contract);

    auto kind = [](float a, float b, float bias = 0.f) { return lk::merge_row(a, b, bias).kind; };
    using K = lk::MergeKind;
    CHECK(kind(1.f, -kInf) == K::Local && kind(-kInf, 1.f) == K::Donor && kind(1.f, 2.f) == K::Both);
    for (auto [a, b] : {std::pair{kNaN, 1.f}, {1.f, kNaN}, {kInf, 1.f}, {1.f, kInf}, {-kInf, -kInf}, {kNaN, -kInf}}) {
        CHECK(kind(a, b) == K::Invalid);
        float lse = 0;
        lk::cpu_merge_rows(ol.data(), &a, od.data(), &b, {}, 1, out.data(), &lse);
        CHECK(bits(lse) == 0x7fc00000u);
        for (float v : out) CHECK(bits(v) == 0x7fc00000u);
        CHECK(!v2::merge_local_donor_online_lse(ol.data(), a, od.data(), b, 1, ref.data(), lse));
    }
    CHECK(kind(1.f, 2.f, kNaN) == K::Invalid);
    CHECK(lk::merge_row(-kInf, 1.5f, 0.25f).lse == 1.75f);
    // A non-finite payload poisons only when its branch contributes.
    const auto both = lk::merge_row(0.f, 0.f, 0.f), local = lk::merge_row(0.f, -kInf, 0.f);
    CHECK(std::isnan(lk::merge_value(both, kNaN, 1.f)) && std::isnan(lk::merge_value(both, 1.f, kInf)));
    CHECK(lk::merge_value(local, 3.f, kNaN) == 3.f && std::isnan(lk::merge_value(local, kInf, 0.f)));
    CHECK(lk::merge_value(both, 1.f, 3.f) == 2.f && std::abs(both.lse - float(std::log(2.0))) < 1e-7f);
    // The bias belongs to head r % 16 and equals shifting the donor LSE.
    std::array<float, 16> bias{};
    bias[1] = 2.f;
    std::vector<float> o2(18 * 256, 1.f), d2(18 * 256, 3.f), r2(18 * 256);
    std::vector<float> zl(18, 0.f), lo(18);
    lk::cpu_merge_rows(o2.data(), zl.data(), d2.data(), zl.data(), bias, 18, r2.data(), lo.data());
    CHECK(r2[0] == 2.f && r2[16 * 256] == 2.f && r2[256] > 2.7f && r2[256] == r2[17 * 256]);
    CHECK(bits(lo[1]) == bits(lk::merge_row(0.f, 2.f, 0.f).lse));
}

// The host mirror is the device oracle, so its bits may not depend on compiler or flags (-march=native
// enables FMA contraction). Inputs are exact grid values; the digest is pinned.
static void check_merge_digest() {
    std::vector<float> x, y;
    lk::self_check_rows(32, 1, x);
    lk::self_check_rows(32, 2, y);
    std::vector<float> ll(32), ld(32), o(32 * 256), lse(32);
    std::array<float, 16> bias{};
    for (size_t r = 0; r < 32; ++r) { ll[r] = 16.f * x[r * 256]; ld[r] = 16.f * y[r * 256]; bias[r & 15] = 0.125f * float(r & 15); }
    lk::cpu_merge_rows(x.data(), ll.data(), y.data(), ld.data(), bias, 32, o.data(), lse.data());
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto* v : {&o, &lse}) for (float f : *v) h = (h ^ bits(f)) * 0x100000001b3ull;
    std::printf("  merge mirror digest %016llx\n", static_cast<unsigned long long>(h));
    CHECK(h == 0x02521051a0b9a68aull);
}

static void check_lse_export() {
    // Emulate the split-KV scan (running max + rescaled FP32 sum), then reduce to the LSE.
    uint64_t s = 31;
    double worst = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const size_t n = 1 + size_t(next_u64(s) % 2048), splits = 1 + size_t(next_u64(s) % 64);
        const float spread = trial % 2 ? 2.f : 40.f;
        std::vector<float> p(n), m(splits), l(splits);
        for (auto& v : p) v = uniform(s, -spread, spread);
        double mx = -1e30, ref = 0;
        for (float v : p) mx = std::max(mx, double(v));
        for (float v : p) ref += std::exp(double(v) - mx);
        ref = mx + std::log(ref);
        for (size_t sp = 0; sp < splits; ++sp) {
            float m0 = -std::numeric_limits<float>::max(), l0 = 0.f;
            for (size_t i = n * sp / splits; i < n * (sp + 1) / splits; ++i) {
                const float mn = std::max(m0, p[i]);
                l0 = l0 * (l0 > 0.f ? std::exp(m0 - mn) : 0.f) + std::exp(p[i] - mn);
                m0 = mn;
            }
            m[sp] = m0; l[sp] = l0;
        }
        const double got = double(lk::lse_from_splits(m.data(), l.data(), int(splits)));
        worst = std::max(worst, std::abs(got - ref) / std::max(1.0, std::abs(ref)));
    }
    CHECK(worst <= 2e-6);
    std::printf("  K4V2 LSE export (split emulation) max rel dev %.3g vs dense FP64\n", worst);
    const float m[3] = {-std::numeric_limits<float>::max(), 2.f, -std::numeric_limits<float>::max()};
    const float none[3] = {0.f, 0.f, 0.f}, one[3] = {0.f, 1.f, 0.f}, bad[3] = {0.f, kNaN, 1.f};
    CHECK(lk::lse_is_neg_inf(lk::lse_from_splits(m, none, 3)));
    CHECK(lk::lse_from_splits(m, one, 3) == 2.f);
    CHECK(std::isnan(lk::lse_from_splits(m, bad, 3)));
    const float mnan[1] = {kNaN}, l1[1] = {1.f};
    CHECK(std::isnan(lk::lse_from_splits(mnan, l1, 1)));
    CHECK(lk::k4v2_lse_export_supported(8, 16, 256, false, 0) && lk::k4v2_lse_export_supported(64, 32, 256, false, 0));
    CHECK(!lk::k4v2_lse_export_supported(65, 16, 256, false, 0) && !lk::k4v2_lse_export_supported(1, 33, 256, false, 0));
    CHECK(!lk::k4v2_lse_export_supported(1, 16, 128, false, 0) && !lk::k4v2_lse_export_supported(1, 16, 256, true, 0));
    CHECK(!lk::k4v2_lse_export_supported(1, 16, 256, false, 128) && !lk::k4v2_lse_export_supported(0, 16, 256, false, 0));
}

// ---------------------------------------------------------------------------
// 5. Device buffer, launcher contract, /health, registry
// ---------------------------------------------------------------------------
static void check_buffer() {
    for (auto [mode, total] : {std::pair{lk::Mode::two, 2301952ull}, {lk::Mode::one, 2596864ull}}) {
        const auto mb = lk::matrix_buffer_v2(mode);
        CHECK(mb.total_bytes == total && total <= 2621440ull);
        uint64_t next = mb.core.matrix_bytes;
        for (size_t q = 0; q < 8; ++q) {
            if (mb.core.donor_of[q] == int(q)) { CHECK(mb.m_idx_t_offset[q] == lk::kNoOffset); continue; }
            CHECK(mb.m_idx_t_offset[q] == next && next % 8 == 0);
            next += 32768;
        }
        CHECK(mb.matrix_bytes == next && mb.q_proj_offset == next);
        CHECK(mb.o_proj_offset == next + 262144 && mb.idx_proj_offset == next + 524288);
        CHECK(mb.idx_proj_offset + 8192 == total);
        const auto v1 = lk::matrix_buffer_v2(mode, 1);
        CHECK(v1.total_bytes == lk::device_buffer_bytes(mode) && v1.idx_proj_offset == lk::kNoOffset);
        // M_idx leaves the hot-tier plan alone.
        const auto cap = uint32_t(lk::plan(mode).hot_tokens_cap);
        CHECK(lk::compact_layout(mode, cap).total_bytes == v2::compact_layout_solo(lk::contract_mode(mode)).total_bytes);
        for (uint32_t q = 0; q < 8; ++q) CHECK(int(v2::donor_of(lk::contract_mode(mode), q)) == lk::donor(mode, int(q)));
    }
    // 4 indexer heads: the contract's 16-row scratch stops at M = 4.
    CHECK(lk::idx_rows_fit_scratch(4, lk::kIdxHeads) && !lk::idx_rows_fit_scratch(5, lk::kIdxHeads));
    CHECK(lk::idx_rows_fit_scratch(16, 1) && !lk::idx_rows_fit_scratch(0, 4) && !lk::idx_rows_fit_scratch(1, 0));
}

static void check_launchers() {
    alignas(8) uint16_t b[8] = {};
    float x[4] = {}, y[4] = {}, z[4] = {};
    CHECK(lk::lastkv_project_128_args_valid(x, b, y, 1) && lk::lastkv_project_128_args_valid(x, b, y, 64));
    CHECK(!lk::lastkv_project_128_args_valid(x, b, y, 0) && !lk::lastkv_project_128_args_valid(x, b, y, 65));
    CHECK(!lk::lastkv_project_128_args_valid(x, b + 1, y, 1) && !lk::lastkv_project_128_args_valid(nullptr, b, y, 1));
    CHECK(!lk::launch_lastkv_project_128(x, b, y, 1, nullptr));  // CPU stub
    lk::MergeArgs a{x, y, x, y + 1, x, z};
    CHECK(lk::lastkv_merge_args_valid(a, 1) && lk::lastkv_merge_args_valid(a, 256));
    CHECK(!lk::lastkv_merge_args_valid(a, 0) && !lk::lastkv_merge_args_valid(a, 257));
    CHECK(!lk::launch_lastkv_online_lse_merge(a, {}, 1, nullptr));
    a.lse_out = y;  // the LSE output may not overwrite an input other threads still read
    CHECK(!lk::lastkv_merge_args_valid(a, 1));
    a.lse_out = nullptr;
    CHECK(!lk::lastkv_merge_args_valid(a, 1));
}

static void check_health() {
    Fixture f; f.two = false;
    const auto a = load_bytes(f.build());
    auto h = lk::health(a.get(), {});
    CHECK(h.at("contract_version") == 2 && h.at("contract_version_supported") == 2 && h.at("mode") == "8to1l");
    for (auto k : {"has_m_idx", "lse_export_ready", "causal_split_ready", "merge_self_check_pass",
                   "device_active", "routing_active", "reclaim_enabled"}) CHECK(h.at(k) == false);
    CHECK(h.at("step0_identity") == true && h.at("s_recent") == 5120 && h.at("device_bytes_planned") == 2596864);
    lk::DeviceState s;
    s.device_active = s.self_check_run = s.self_check_pass = true;
    s.has_m_idx = s.merge_self_check_pass = s.lse_export_ready = s.causal_split_ready = true;
    s.device_bytes = lk::matrix_buffer_v2(a->mode).total_bytes;
    h = lk::health(a.get(), s);
    for (auto k : {"has_m_idx", "lse_export_ready", "causal_split_ready", "merge_self_check_pass", "device_active"})
        CHECK(h.at(k) == true);
    // Ready building blocks never claim routing: every path stays gated with a reason.
    CHECK(h.at("routing_active") == false && h.at("device_bytes") == 2596864);
    CHECK(h.at("supported_paths").empty() && h.at("gated_paths").size() == lk::routing_paths().size());
    for (const auto& e : h.at("gated_paths")) CHECK(e.at("reason").get<std::string>().size() > 20);
    const auto g = lk::can_enable_lastkv_device(true, true, a.get(), {16, 256, 8, true});
    CHECK(g.device_upload_ok && !g.routing_ok && !g.reclaim_ok);
    h = lk::health(nullptr, {});
    CHECK(h.at("contract_version") == 0 && h.at("step0_identity").is_null() && h.at("device_bytes_planned") == 0);
    std::vector<std::string> names;
    for (const auto& spec : hf::settings::registry()) {
        names.emplace_back(spec.name);
        if (names.back() == "NEFON_LASTKV_DEVICE_ENABLE" || names.back() == "NEFON_LASTKV_RECLAIM")
            CHECK(std::string(spec.default_value) == "0");
    }
    std::sort(names.begin(), names.end());
    CHECK(std::adjacent_find(names.begin(), names.end()) == names.end());
}

static void check_certified(const std::string& dir) {
    for (auto [fn, mode] : {std::pair{"lastkv_v2_step0_8to2l.safetensors", lk::Mode::two},
                            {"lastkv_v2_step0_8to1l.safetensors", lk::Mode::one}}) {
        const auto a = lk::load((dir + "/" + fn).c_str());
        CHECK(a && a->mode == mode);
        check_step0(*a);
        const size_t diff = projection_diff_bits(*a, 41);
        CHECK(diff == 0);
        std::printf("  certified %s: M_k/M_v/M_idx verified, projection differing bits=%zu, device bytes=%llu\n", fn,
                    diff, static_cast<unsigned long long>(lk::matrix_buffer_v2(mode).total_bytes));
    }
}

int main(int argc, char** argv) {
    assert(argc <= 2);
    check_loader();
    check_trained();
    check_projection();
    check_split();
    check_math();
    check_merge();
    check_merge_digest();
    check_lse_export();
    check_buffer();
    check_launchers();
    check_health();
    const char* env = std::getenv("LASTKV_V2_DIR");
    const std::string dir = argc == 2 ? argv[1] : env ? env : "";
    if (!dir.empty()) check_certified(dir);
    std::printf("[W121-C LastKV v2 CPU] PASS checks=%llu%s\n", static_cast<unsigned long long>(g_checks),
                dir.empty() ? " (certified files NOT RUN: no directory given)" : " (+certified v2 files)");
    return 0;
}
