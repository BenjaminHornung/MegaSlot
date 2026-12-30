// Wave-88 T2: Standalone ASan/UBSan/LSan C++20 CPU verification for GDP-Spectral-Anchor.
//
// Proves:
//   1. Exact half-life formula HL = ln(2) / (-g_0), clamping, SpectralShift shift, and
//      override mask loading (96 B raw binary, ASCII hex, ASCII 0/1, malformed rejection).
//   2. Real Core v7++ (/mnt/models/core_v7pp_final_exl3/) 32x24=768 head census:
//      HL_0 < 100 vs HL_0 >= 200 vs HL_eff >= 200 (0 false-positive freezes of HL>=200 heads,
//      exact 96 B packed bitmask = 24 uint32_t words).
//   3. Exact 0-ULP bit-identity (memcmp == 0) when NEFON_GDP_SPECTRAL_ANCHOR=0 OR when
//      the 4 B device/host breaker flag == 0 (both Full forward and READ_ONLY_GHOST).
//   4. Full 768-head (or stratified 96-head across all 32 layers) P=50 [THINK] limit-cycle:
//      - Anti-myth T3: global alpha*0.95 wipes long-context needles AND raises loop cosine.
//      - Winning GDP-Spectral-Anchor (Band(HL_0<100), beta=0, alpha*=0.95): collapses
//        loop cosine & loop gain cleanly while maintaining 0.000000 (0-ULP exact!) delta
//        and 1.000000 needle retention on ALL HL_0 >= 200 needle heads!
//   5. DeltaLog-GDP3 commit/rollback & READ_ONLY_GHOST exact 0-ULP parity under armed anchor
//      across M=1..6 and n_acc=0..M-1.
//   6. PulseController state machine (arm, multi-token verify consume, transition 1->0, reset).
//   7. graph_any_order::parse_signature compatibility for both <false> and <true> kernels
//      (0 opaque args, 0 mutable __device__ globals, RegionTable resolves every pointer).
//
// Compile & run (0% GPU):
//   taskset -c 16-31 g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined
//     -Inefon/include nefon/tests/test_w88_gdp_spectral_anchor_cpu.cpp -o /tmp/test_w88_gdp_spectral_anchor_cpu
//   /tmp/test_w88_gdp_spectral_anchor_cpu

#include "graph_any_order.hpp"
#include "nemochonk_gdp_spectral_anchor.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace gsa = hf::nemochonk::gdp_spectral_anchor;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        if (cond) {                                                                    \
            ++g_pass;                                                                  \
        } else {                                                                       \
            ++g_fail;                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
        }                                                                              \
    } while (0)

static bool bit_equal_vec(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static float cosine_sim(const float* a, const float* b, int n) noexcept {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double d = std::sqrt(na * nb);
    return (d > 1e-30) ? static_cast<float>(dot / d) : 0.0f;
}

static float vec_norm(const float* a, int n) noexcept {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    return static_cast<float>(std::sqrt(s));
}

static void normalize_vec(float* a, int n) noexcept {
    const float nm = vec_norm(a, n);
    if (nm > 1e-12f) {
        for (int i = 0; i < n; ++i) a[i] /= nm;
    }
}

// Minimal dependency-free safetensors reader for real Core v7++ decay weights (read-only).
struct SimpleStEntry {
    std::string file;
    std::string dtype;
    uint64_t data_base = 0;
    uint64_t s0 = 0;
    uint64_t s1 = 0;
};

static bool load_minimal_json_str(const std::string& src, size_t& pos, std::string& out) {
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < src.size() && src[pos] != '"') {
        if (src[pos] == '\\' && pos + 1 < src.size()) {
            ++pos;
        }
        out.push_back(src[pos++]);
    }
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    return true;
}

static bool extract_json_string_field(
    const std::string& obj, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
    return load_minimal_json_str(obj, p, out);
}

static bool extract_json_u64_pair(
    const std::string& obj, const std::string& key, uint64_t& a, uint64_t& b) {
    const std::string needle = "\"" + key + "\"";
    size_t p = obj.find(needle);
    if (p == std::string::npos) return false;
    p = obj.find('[', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    char* e1 = nullptr;
    a = std::strtoull(obj.c_str() + p, &e1, 10);
    if (e1 == obj.c_str() + p) return false;
    p = obj.find(',', static_cast<size_t>(e1 - obj.c_str()));
    if (p == std::string::npos) return false;
    ++p;
    char* e2 = nullptr;
    b = std::strtoull(obj.c_str() + p, &e2, 10);
    return e2 != obj.c_str() + p;
}

static bool load_real_v7pp_decay_params(
    const std::string& model_dir,
    std::vector<float>& a_log_all,
    std::vector<float>& dt_bias_all,
    std::vector<float>& sig_dec_all,
    int& num_layers,
    int& heads_per_layer) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir);
    if (!fs::exists(dir / "model.safetensors.index.json")) return false;

    std::ifstream idx_in(dir / "model.safetensors.index.json");
    if (!idx_in) return false;
    const std::string idx_txt(
        (std::istreambuf_iterator<char>(idx_in)), std::istreambuf_iterator<char>());
    const size_t wm_pos = idx_txt.find("\"weight_map\"");
    if (wm_pos == std::string::npos) return false;
    const size_t brace = idx_txt.find('{', wm_pos);
    if (brace == std::string::npos) return false;

    std::unordered_map<std::string, std::string> wmap;
    size_t p = brace + 1;
    while (p < idx_txt.size()) {
        while (p < idx_txt.size() && (idx_txt[p] == ' ' || idx_txt[p] == '\n' || idx_txt[p] == '\r' || idx_txt[p] == '\t' || idx_txt[p] == ',')) ++p;
        if (p >= idx_txt.size() || idx_txt[p] == '}') break;
        std::string k, v;
        if (!load_minimal_json_str(idx_txt, p, k)) break;
        p = idx_txt.find(':', p);
        if (p == std::string::npos) break;
        ++p;
        while (p < idx_txt.size() && (idx_txt[p] == ' ' || idx_txt[p] == '\n' || idx_txt[p] == '\r' || idx_txt[p] == '\t')) ++p;
        if (!load_minimal_json_str(idx_txt, p, v)) break;
        wmap[k] = v;
    }

    std::vector<std::pair<int, std::string>> gdp_layers;
    for (const auto& [k, _] : wmap) {
        const std::string suf = ".attention.decay.A_log";
        if (k.rfind("layers.", 0) == 0 && k.size() > suf.size() &&
            k.compare(k.size() - suf.size(), suf.size(), suf) == 0) {
            const int li = std::atoi(k.c_str() + 7);
            gdp_layers.emplace_back(li, k.substr(0, k.size() - suf.size()));
        }
    }
    if (gdp_layers.empty()) return false;
    std::sort(gdp_layers.begin(), gdp_layers.end());

    // Cache safetensors headers once per shard file.
    std::unordered_map<std::string, std::pair<uint64_t, std::string>> shard_hdr;
    auto read_tensor = [&](const std::string& name, std::vector<float>& out) -> bool {
        auto it = wmap.find(name);
        if (it == wmap.end()) return false;
        const std::string& fn = it->second;
        if (shard_hdr.find(fn) == shard_hdr.end()) {
            std::ifstream sf(dir / fn, std::ios::binary);
            if (!sf) return false;
            uint64_t hlen = 0;
            sf.read(reinterpret_cast<char*>(&hlen), 8);
            if (!sf || hlen > (64ULL << 20)) return false;
            std::string h(static_cast<size_t>(hlen), '\0');
            sf.read(h.data(), static_cast<std::streamsize>(hlen));
            if (!sf) return false;
            shard_hdr[fn] = {8ULL + hlen, std::move(h)};
        }
        const auto& [base, hdr] = shard_hdr[fn];
        const std::string needle = "\"" + name + "\"";
        size_t pos = hdr.find(needle);
        if (pos == std::string::npos) return false;
        size_t ob = hdr.find('{', pos + needle.size());
        size_t oe = hdr.find('}', ob);
        if (ob == std::string::npos || oe == std::string::npos) return false;
        const std::string obj = hdr.substr(ob, oe - ob + 1);
        std::string dtype;
        uint64_t s0 = 0, s1 = 0;
        if (!extract_json_string_field(obj, "dtype", dtype) ||
            !extract_json_u64_pair(obj, "data_offsets", s0, s1) || s1 < s0) {
            return false;
        }
        const size_t nbytes = static_cast<size_t>(s1 - s0);
        std::ifstream sf(dir / fn, std::ios::binary);
        if (!sf) return false;
        sf.seekg(static_cast<std::streamoff>(base + s0));
        std::vector<uint8_t> raw(nbytes);
        sf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
        if (!sf) return false;
        if (dtype == "F32") {
            out.resize(nbytes / 4);
            std::memcpy(out.data(), raw.data(), out.size() * 4);
            return true;
        }
        if (dtype == "BF16") {
            const size_t n = nbytes / 2;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                uint16_t u16 = 0;
                std::memcpy(&u16, raw.data() + 2 * i, 2);
                const uint32_t u32 = static_cast<uint32_t>(u16) << 16;
                std::memcpy(&out[i], &u32, 4);
            }
            return true;
        }
        return false;
    };

    num_layers = static_cast<int>(gdp_layers.size());
    heads_per_layer = 0;
    a_log_all.clear();
    dt_bias_all.clear();
    sig_dec_all.clear();

    for (const auto& [li, pfx] : gdp_layers) {
        (void)li;
        std::vector<float> al, db, wd, gam;
        if (!read_tensor(pfx + ".attention.decay.A_log", al) ||
            !read_tensor(pfx + ".attention.decay.dt_bias", db) ||
            !read_tensor(pfx + ".attention.w_decay.weight", wd) ||
            !read_tensor(pfx + ".attention_norm.weight", gam)) {
            return false;
        }
        if (heads_per_layer == 0) heads_per_layer = static_cast<int>(al.size());
        if (static_cast<int>(al.size()) != heads_per_layer ||
            static_cast<int>(db.size()) != heads_per_layer ||
            gam.empty() || wd.size() != static_cast<size_t>(heads_per_layer) * gam.size()) {
            return false;
        }
        a_log_all.insert(a_log_all.end(), al.begin(), al.end());
        dt_bias_all.insert(dt_bias_all.end(), db.begin(), db.end());
        const size_t D = gam.size();
        for (int h = 0; h < heads_per_layer; ++h) {
            double ssq = 0.0;
            for (size_t j = 0; j < D; ++j) {
                const double v = static_cast<double>(wd[static_cast<size_t>(h) * D + j]) *
                                 static_cast<double>(gam[j]);
                ssq += v * v;
            }
            sig_dec_all.push_back(static_cast<float>(std::sqrt(ssq)));
        }
    }
    return true;
}

static void test_settings_and_clamping() {
    const auto* s_en = hf::settings::find_spec("NEFON_GDP_SPECTRAL_ANCHOR");
    const auto* s_hl = hf::settings::find_spec("NEFON_GDP_SPECTRAL_ANCHOR_HL_MAX");
    const auto* s_ad = hf::settings::find_spec("NEFON_GDP_SPECTRAL_ANCHOR_ALPHA_DAMP");
    const auto* s_mp = hf::settings::find_spec("NEFON_GDP_SPECTRAL_ANCHOR_MASK_PATH");
    CHECK(s_en != nullptr && std::string(s_en->default_value) == "0", "NEFON_GDP_SPECTRAL_ANCHOR default 0");
    CHECK(s_hl != nullptr && std::string(s_hl->default_value) == "100.0", "HL_MAX default 100.0");
    CHECK(s_ad != nullptr && std::string(s_ad->default_value) == "0.95", "ALPHA_DAMP default 0.95");
    CHECK(s_mp != nullptr && std::string(s_mp->default_value).empty(), "MASK_PATH default empty");

    CHECK(gsa::clamp_alpha_damp(0.1f) == 0.5f, "clamp low 0.5");
    CHECK(gsa::clamp_alpha_damp(1.5f) == 1.0f, "clamp high 1.0");
    CHECK(gsa::clamp_alpha_damp(std::numeric_limits<float>::quiet_NaN()) == 0.95f, "clamp NaN -> 0.95");
    CHECK(gsa::clamp_alpha_damp(0.95f) == 0.95f, "clamp nominal 0.95");
    CHECK(gsa::clamp_hl_max(-5.0f) == 0.0f, "hl_max clamp low");
    CHECK(gsa::clamp_hl_max(std::numeric_limits<float>::infinity()) == 100.0f, "hl_max non-finite");

    // Default env (unset) resolves strictly OFF.
    const gsa::Config cfg = gsa::resolve_config_from_env();
    CHECK(!cfg.enabled, "default config disabled");
    CHECK(cfg.hl_max == 100.0f, "default hl_max 100");
    CHECK(cfg.alpha_damp == 0.95f, "default alpha_damp 0.95");
    CHECK(cfg.pulse_steps == 64, "default pulse_steps 64");
}

static void test_half_life_formula_and_mask_io() {
    // Check HL = ln(2) / (-ln(alpha)) = ln(2) / (-g_0).
    // Choose a_log=0, dt_bias=ln(e^1 - 1) => softplus(dt_bias)=1 => g_0=-1 => HL=ln(2).
    const float db_sp1 = static_cast<float>(std::log(std::expm1(1.0)));
    const double hl1 = gsa::compute_half_life_tokens(0.0f, db_sp1, false, 0.0f);
    CHECK(std::abs(hl1 - gsa::kLn2) < 1e-6, "HL(g0=-1) = %.9f vs ln2=%.9f", hl1, gsa::kLn2);

    // lower_bound clamping: g_0 clamped to -0.001 => HL = ln(2)/0.001 = 693.147.
    const double hl_lb = gsa::compute_half_life_tokens(0.0f, db_sp1, true, -0.001f);
    CHECK(std::abs(hl_lb - gsa::kLn2 / 0.001) < 1e-3, "HL lower bound %.3f", hl_lb);

    // Exact g_0 == 0 (lower_bound = 0) => +inf (never frozen).
    const double hl_inf = gsa::compute_half_life_tokens(0.0f, db_sp1, true, 0.0f);
    CHECK(std::isinf(hl_inf) && hl_inf > 0.0, "HL(g0=0) == +inf");

    // Mask binary 96 B round-trip + hex + bitstring + malformed rejection.
    gsa::HeadMask m;
    m.reset(32, 24);
    CHECK(m.byte_size() == 96u, "32x24 mask == 96 B exact (got %zu)", m.byte_size());
    CHECK(m.words.size() == 24u, "32x24 mask == 24 uint32 words");
    for (int l = 0; l < 32; ++l) {
        for (int h = 0; h < 24; ++h) {
            m.set_bit(l, h, ((l * 7 + h * 3) % 5) < 3);
        }
    }
    m.recount_from_bits();

    const std::string base = "/tmp/w88_t2_mask_test_";
    const std::string bin_p = base + "bin.raw";
    const std::string hex_p = base + "hex.txt";
    const std::string txt_p = base + "bits.txt";
    const std::string bad_p = base + "bad.raw";
    {
        std::ofstream fb(bin_p, std::ios::binary);
        fb.write(reinterpret_cast<const char*>(m.words.data()), static_cast<std::streamsize>(m.byte_size()));
        std::ofstream fh(hex_p);
        fh << "0x";
        const auto* bytes = reinterpret_cast<const uint8_t*>(m.words.data());
        for (size_t i = 0; i < m.byte_size(); ++i) {
            char buf[3];
            std::snprintf(buf, sizeof(buf), "%02x", bytes[i]);
            fh << buf;
        }
        fh << "\n";
        std::ofstream ft(txt_p);
        for (int l = 0; l < 32; ++l) {
            for (int h = 0; h < 24; ++h) ft << (m.get_bit(l, h) ? '1' : '0');
            ft << '\n';
        }
        std::ofstream fbad(bad_p, std::ios::binary);
        fbad << "short";
    }
    std::string err;
    gsa::HeadMask lb, lh, lt, lbad;
    CHECK(gsa::HeadMask::load_override_mask(bin_p, 32, 24, lb, err) && lb.words == m.words, "bin 96B round-trip");
    CHECK(gsa::HeadMask::load_override_mask(hex_p, 32, 24, lh, err) && lh.words == m.words, "hex round-trip");
    CHECK(gsa::HeadMask::load_override_mask(txt_p, 32, 24, lt, err) && lt.words == m.words, "bitstring round-trip");
    CHECK(!gsa::HeadMask::load_override_mask(bad_p, 32, 24, lbad, err), "reject malformed mask");
    std::filesystem::remove(bin_p);
    std::filesystem::remove(hex_p);
    std::filesystem::remove(txt_p);
    std::filesystem::remove(bad_p);
}

static void test_pulse_controller() {
    gsa::PulseController pc;
    CHECK(!pc.armed(), "initially disarmed");
    CHECK(!pc.arm(64), "cannot arm when disabled");
    pc.enabled = true;
    CHECK(pc.arm(64), "first arm transitions 0->1");
    CHECK(pc.armed() && pc.steps_left == 64, "armed with 64 steps");
    CHECK(!pc.arm(32), "re-arm while active does not transition 0->1 and preserves max");
    CHECK(pc.steps_left == 64, "max steps preserved");
    CHECK(!pc.consume(5), "consume 5 leaves 59");
    CHECK(pc.steps_left == 59, "59 remaining");
    CHECK(!pc.consume(58), "consume 58 leaves 1");
    CHECK(pc.consume(6), "consume 6 clamps to 0 and transitions 1->0");
    CHECK(!pc.armed() && pc.steps_left == 0, "disarmed at 0");
    CHECK(pc.total_pulse_steps == 64, "exact 64 pulse steps tracked");
    CHECK(pc.arm(16), "re-arm after expiry transitions 0->1");
    CHECK(pc.reset(), "reset transitions 1->0");
    CHECK(!pc.armed() && !pc.reset(), "double reset is no-op");
}

static void test_real_census_and_loop_vs_needle(
    const std::vector<float>& a_log_all,
    const std::vector<float>& dt_bias_all,
    const std::vector<float>& sig_dec_all,
    int num_layers,
    int heads_per_layer,
    bool is_real)
{
    const gsa::HeadMask mask = gsa::HeadMask::build_from_decay_params(
        a_log_all.data(), dt_bias_all.data(), num_layers, heads_per_layer, false, 0.0f, 100.0f);
    CHECK(mask.byte_size() == 96u, "mask size 96 B exact (got %zu)", mask.byte_size());
    CHECK(mask.frozen_heads > 0 && mask.anchor_ge200_heads > 0, "non-empty loop & needle bands");

    int eff_lt100 = 0, eff_ge200 = 0, hl0_lt100_eff_ge200 = 0, eff_lt100_hl0_ge200 = 0;
    for (int l = 0; l < num_layers; ++l) {
        for (int h = 0; h < heads_per_layer; ++h) {
            const size_t idx = static_cast<size_t>(l) * heads_per_layer + h;
            const double hl0 = gsa::compute_half_life_tokens(a_log_all[idx], dt_bias_all[idx]);
            const double hle = gsa::compute_eff_half_life_tokens(a_log_all[idx], dt_bias_all[idx], sig_dec_all[idx]);
            if (hle < 100.0) ++eff_lt100;
            if (hle >= 200.0) ++eff_ge200;
            if (hl0 < 100.0 && hle >= 200.0) ++hl0_lt100_eff_ge200;
            if (hle < 100.0 && hl0 >= 200.0) ++eff_lt100_hl0_ge200;
        }
    }
    std::printf("[census %s] layers=%d heads=%d mask=%zuB | HL_0<100=%d/768 mid=%d/768 HL_0>=200=%d/768 | "
                "HL_eff<100=%d/768 HL_eff>=200=%d/768 | cross_conflict=%d/%d\n",
                is_real ? "REAL core_v7pp_final_exl3" : "synthetic",
                num_layers, heads_per_layer, mask.byte_size(),
                mask.frozen_heads, mask.mid_100_200_heads, mask.anchor_ge200_heads,
                eff_lt100, eff_ge200, hl0_lt100_eff_ge200, eff_lt100_hl0_ge200);
    if (is_real) {
        CHECK(num_layers == 32 && heads_per_layer == 24, "Core v7++ 32x24");
        CHECK(mask.frozen_heads == 509, "real HL_0<100 == 509 (got %d)", mask.frozen_heads);
        CHECK(mask.anchor_ge200_heads == 201, "real HL_0>=200 == 201 (got %d)", mask.anchor_ge200_heads);
        CHECK(hl0_lt100_eff_ge200 == 0 && eff_lt100_hl0_ge200 == 0,
              "zero HL_0<100 vs HL_eff>=200 cross-conflict");
    }

    // Build deterministic P=50 rank-24 [THINK] limit cycle (R=3, DK=128, DV=64) + orthogonal needle.
    constexpr int DK = 128, DV = 64, R = 3, P = 50, n_cyc = 5;
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Orthogonal needle vector (unit norm) + random basis of rank 24 strictly orthogonal to needle!
    std::vector<float> k_needle(DK), v_needle(DV);
    for (int i = 0; i < DK; ++i) k_needle[i] = nd(rng);
    normalize_vec(k_needle.data(), DK);
    for (int i = 0; i < DV; ++i) v_needle[i] = nd(rng);
    normalize_vec(v_needle.data(), DV);

    // Gram-Schmidt 24 basis vectors orthogonal to k_needle.
    std::vector<std::vector<float>> basis(24, std::vector<float>(DK));
    for (int b = 0; b < 24; ++b) {
        for (int i = 0; i < DK; ++i) basis[b][i] = nd(rng);
        float dot_n = 0.0f;
        for (int i = 0; i < DK; ++i) dot_n += basis[b][i] * k_needle[i];
        for (int i = 0; i < DK; ++i) basis[b][i] -= dot_n * k_needle[i];
        for (int prev = 0; prev < b; ++prev) {
            float dp = 0.0f;
            for (int i = 0; i < DK; ++i) dp += basis[b][i] * basis[prev][i];
            for (int i = 0; i < DK; ++i) basis[b][i] -= dp * basis[prev][i];
        }
        normalize_vec(basis[b].data(), DK);
    }

    // Generate 1 period of P=50 (q, k[R], v[R], decay_raw, beta_raw) inside the rank-24 subspace.
    std::vector<float> cyc_q(P * DK), cyc_k(P * R * DK), cyc_v(P * R * DV), cyc_dec(P, 0.0f), cyc_bet(P * R, 0.0f);
    for (int t = 0; t < P; ++t) {
        float* qt = &cyc_q[t * DK];
        for (int b = 0; b < 24; ++b) {
            const float c = nd(rng);
            for (int i = 0; i < DK; ++i) qt[i] += c * basis[b][i];
        }
        normalize_vec(qt, DK);
        for (int u = 0; u < R; ++u) {
            float* kt = &cyc_k[(t * R + u) * DK];
            for (int b = 0; b < 24; ++b) {
                const float c = nd(rng);
                for (int i = 0; i < DK; ++i) kt[i] += c * basis[b][i];
            }
            normalize_vec(kt, DK);
            float* vt = &cyc_v[(t * R + u) * DV];
            for (int i = 0; i < DV; ++i) vt[i] = nd(rng) * 0.25f;
            cyc_bet[t * R + u] = 0.0f; // sigmoid(0)=0.5 typical
        }
    }

    // Test ALL 768 real heads!
    // Plant needle S_0 = v_needle * k_needle^T, run 5 cycles of P=50:
    //   - baseline: flag=0
    //   - global_damp: force_global_alpha_damp=true (anti-myth T3)
    //   - anchor: flag=1, mask=Band(HL_0<100), beta=0, alpha*=0.95 (active for t >= P, i.e. 4 cycles)
    //   - disarmed: flag=0 passed explicitly with mask present (must be 0-ULP == baseline!)
    const uint32_t flag_off = 0u;
    const uint32_t flag_on = 1u;
    const int mask_words = static_cast<int>(mask.words.size());

    double sum_cos_base = 0.0, sum_cos_glob = 0.0, sum_cos_anch = 0.0;
    double sum_gain_base = 0.0, sum_gain_anch = 0.0;
    double min_ndl_glob = 1.0, min_ndl_anch = 1.0;
    double max_abs_delta_hl200 = 0.0;
    int cnt_fast = 0, cnt_long = 0;
    int ulp_fail_disarmed = 0, ulp_fail_hl200 = 0;

    for (int l = 0; l < num_layers; ++l) {
        for (int h = 0; h < heads_per_layer; ++h) {
            const size_t idx = static_cast<size_t>(l) * heads_per_layer + h;
            const float al = a_log_all[idx];
            const float db = dt_bias_all[idx];
            const double hl0 = gsa::compute_half_life_tokens(al, db);
            const bool is_fast = (hl0 < 100.0);
            const bool is_long = (hl0 >= 200.0);

            std::vector<float> s_base(DV * DK, 0.0f);
            for (int r = 0; r < DV; ++r) {
                for (int c = 0; c < DK; ++c) {
                    s_base[r * DK + c] = v_needle[r] * k_needle[c];
                }
            }
            // Warm up cycle 0 identically across all policies.
            auto r_warm = gsa::cpu_gdp_h3_head_step(
                s_base, cyc_q.data(), cyc_k.data(), cyc_v.data(),
                cyc_dec.data(), cyc_bet.data(), al, db, false, 0.0f, 0.0f,
                P, DK, DV, R, &flag_off, nullptr, 0, l, h, heads_per_layer, 0.95f);

            std::vector<float> s_dis = s_base;
            std::vector<float> s_glob = s_base;
            std::vector<float> s_anch = s_base;
            std::vector<float> o4_base, o5_base, o5_glob, o5_anch;

            for (int cyc = 1; cyc < n_cyc; ++cyc) {
                auto rb = gsa::cpu_gdp_h3_head_step(
                    s_base, cyc_q.data(), cyc_k.data(), cyc_v.data(),
                    cyc_dec.data(), cyc_bet.data(), al, db, false, 0.0f, 0.0f,
                    P, DK, DV, R, nullptr, nullptr, 0, l, h, heads_per_layer, 0.95f);
                auto rd = gsa::cpu_gdp_h3_head_step(
                    s_dis, cyc_q.data(), cyc_k.data(), cyc_v.data(),
                    cyc_dec.data(), cyc_bet.data(), al, db, false, 0.0f, 0.0f,
                    P, DK, DV, R, &flag_off, mask.words.data(), mask_words, l, h, heads_per_layer, 0.95f);
                auto rg = gsa::cpu_gdp_h3_head_step(
                    s_glob, cyc_q.data(), cyc_k.data(), cyc_v.data(),
                    cyc_dec.data(), cyc_bet.data(), al, db, false, 0.0f, 0.0f,
                    P, DK, DV, R, &flag_off, nullptr, 0, l, h, heads_per_layer, 0.95f,
                    /*force_global_alpha_damp=*/true);
                auto ra = gsa::cpu_gdp_h3_head_step(
                    s_anch, cyc_q.data(), cyc_k.data(), cyc_v.data(),
                    cyc_dec.data(), cyc_bet.data(), al, db, false, 0.0f, 0.0f,
                    P, DK, DV, R, &flag_on, mask.words.data(), mask_words, l, h, heads_per_layer, 0.95f);

                if (!bit_equal_vec(rd.out_f32, rb.out_f32) || !bit_equal_vec(s_dis, s_base)) {
                    ++ulp_fail_disarmed;
                }
                if (is_long) {
                    if (!bit_equal_vec(ra.out_f32, rb.out_f32) || !bit_equal_vec(s_anch, s_base)) {
                        ++ulp_fail_hl200;
                        for (size_t i = 0; i < s_base.size(); ++i) {
                            max_abs_delta_hl200 = std::max(max_abs_delta_hl200, static_cast<double>(std::abs(s_anch[i] - s_base[i])));
                        }
                    }
                }
                if (cyc == 3) o4_base = rb.out_f32;
                if (cyc == 4) {
                    o5_base = rb.out_f32;
                    o5_glob = rg.out_f32;
                    o5_anch = ra.out_f32;
                }
            }
            (void)r_warm;

            if (is_fast) {
                // Measure mean output cosine against baseline cycle-5 output & norm ratio across P steps.
                double cb = 0.0, cg = 0.0, ca = 0.0, gb = 0.0, ga = 0.0;
                for (int t = 0; t < P; ++t) {
                    cb += cosine_sim(&o4_base[t * DV], &o5_base[t * DV], DV);
                    cg += cosine_sim(&o4_base[t * DV], &o5_glob[t * DV], DV);
                    ca += cosine_sim(&o4_base[t * DV], &o5_anch[t * DV], DV);
                    const float nb = vec_norm(&o5_base[t * DV], DV);
                    const float na = vec_norm(&o5_anch[t * DV], DV);
                    gb += nb;
                    ga += na;
                }
                sum_cos_base += cb / P;
                sum_cos_glob += cg / P;
                sum_cos_anch += ca / P;
                sum_gain_base += gb / P;
                sum_gain_anch += ga / P;
                ++cnt_fast;
            }
            if (is_long) {
                // Measure needle readout ratio along k_needle relative to untouched baseline.
                auto read_ndl = [&](const std::vector<float>& S) -> double {
                    std::vector<float> o(DV, 0.0f);
                    for (int r = 0; r < DV; ++r) {
                        float acc = 0.0f;
                        for (int c = 0; c < DK; ++c) acc += S[r * DK + c] * k_needle[c];
                        o[r] = acc;
                    }
                    double dot = 0.0;
                    for (int r = 0; r < DV; ++r) dot += o[r] * v_needle[r];
                    return dot;
                };
                const double nb = read_ndl(s_base);
                const double ng = read_ndl(s_glob);
                const double na = read_ndl(s_anch);
                if (nb > 1e-6) {
                    min_ndl_glob = std::min(min_ndl_glob, ng / nb);
                    min_ndl_anch = std::min(min_ndl_anch, na / nb);
                }
                ++cnt_long;
            }
        }
    }

    const double mean_cos_base = sum_cos_base / cnt_fast;
    const double mean_cos_glob = sum_cos_glob / cnt_fast;
    const double mean_cos_anch = sum_cos_anch / cnt_fast;
    const double gain_ratio = sum_gain_anch / sum_gain_base;

    std::printf("[loop-kill %s] fast=%d long=%d | cyc4v5_cos: base=%.4f glob_damp=%.4f anchor=%.4f | "
                "fast_gain_ratio=%.6f | long_needle_min: glob_damp=%.2e anchor=%.6f | "
                "max_abs_delta_HL200=%.6f | disarmed_ulp_fail=%d hl200_ulp_fail=%d\n",
                is_real ? "REAL" : "SYNTH",
                cnt_fast, cnt_long,
                mean_cos_base, mean_cos_glob, mean_cos_anch,
                gain_ratio, min_ndl_glob, min_ndl_anch,
                max_abs_delta_hl200, ulp_fail_disarmed, ulp_fail_hl200);

    CHECK(ulp_fail_disarmed == 0, "disarmed flag must be 0-ULP exact across all %d heads", num_layers * heads_per_layer);
    CHECK(ulp_fail_hl200 == 0, "HL>=200 heads must be 0-ULP exact across all %d long heads", cnt_long);
    CHECK(min_ndl_anch == 1.0, "needle retention must be exact 1.000000 (got %.9f)", min_ndl_anch);
    CHECK(min_ndl_glob < 0.01, "global alpha*0.95 wipes needles (got %.6e)", min_ndl_glob);
    CHECK(gain_ratio < 0.01, "Band(HL<100) write-freeze collapses loop gain (got %.6f)", gain_ratio);
    CHECK(mean_cos_anch < 0.5, "Band(HL<100) write-freeze breaks loop recurrence (cos=%.4f)", mean_cos_anch);
}

static void test_deltalog_and_ghost_parity() {
    constexpr int DK = 128, DV = 64, R = 3;
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    gsa::HeadMask mask;
    mask.reset(32, 24);
    mask.set_bit(5, 3, true);  // frozen head
    mask.set_bit(5, 19, false); // untouched needle head
    const uint32_t flag_on = 1u;
    const uint32_t flag_off = 0u;

    for (int head : {3, 19}) {
        for (int M = 1; M <= 6; ++M) {
            std::vector<float> s_init(DV * DK);
            for (auto& x : s_init) x = nd(rng) * 0.1f;
            std::vector<float> q(M * DK), k(M * R * DK), v(M * R * DV), dec(M), bet(M * R);
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < DK; ++i) q[m * DK + i] = nd(rng);
                normalize_vec(&q[m * DK], DK);
                for (int i = 0; i < DK; ++i) q[m * DK + i] *= 0.08838834764831845f;
                for (int u = 0; u < R; ++u) {
                    for (int i = 0; i < DK; ++i) k[(m * R + u) * DK + i] = nd(rng);
                    normalize_vec(&k[(m * R + u) * DK], DK);
                    for (int i = 0; i < DV; ++i) v[(m * R + u) * DV + i] = nd(rng);
                    bet[m * R + u] = nd(rng);
                }
                dec[m] = nd(rng) * 0.2f;
            }

            // Pass 1 under armed spectral anchor
            std::vector<float> s_pass1 = s_init;
            auto r_p1 = gsa::cpu_gdp_h3_head_step(
                s_pass1, q.data(), k.data(), v.data(), dec.data(), bet.data(),
                -2.0f, -1.0f, false, 0.0f, 0.0f,
                M, DK, DV, R, &flag_on, mask.words.data(), static_cast<int>(mask.words.size()),
                5, head, 24, 0.95f);

            // Check that frozen head recorded exact dv == 0.0f on every row & substep.
            if (head == 3) {
                bool all_zero_dv = true;
                for (float dv : r_p1.dl_dv) {
                    if (dv != 0.0f) all_zero_dv = false;
                }
                CHECK(all_zero_dv, "frozen head DeltaLog dv must be exact 0.0f (M=%d)", M);
            } else {
                // Untouched head must be 0-ULP identical to disarmed flag_off!
                std::vector<float> s_off = s_init;
                auto r_off = gsa::cpu_gdp_h3_head_step(
                    s_off, q.data(), k.data(), v.data(), dec.data(), bet.data(),
                    -2.0f, -1.0f, false, 0.0f, 0.0f,
                    M, DK, DV, R, &flag_off, mask.words.data(), static_cast<int>(mask.words.size()),
                    5, head, 24, 0.95f);
                CHECK(bit_equal_vec(r_p1.out_f32, r_off.out_f32) && bit_equal_vec(s_pass1, s_off),
                      "untouched head 0-ULP vs flag_off (M=%d)", M);
            }

            // Verify DeltaLog commit for every n_acc in [0..M-1] is 0-ULP exact to sequential!
            for (int n_acc = 0; n_acc < M; ++n_acc) {
                std::vector<float> s_m0 = s_init;
                (void)gsa::cpu_gdp_h3_head_step(
                    s_m0, q.data(), k.data(), v.data(), dec.data(), bet.data(),
                    -2.0f, -1.0f, false, 0.0f, 0.0f,
                    1, DK, DV, R, &flag_on, mask.words.data(), static_cast<int>(mask.words.size()),
                    5, head, 24, 0.95f);
                std::vector<float> s_commit = s_m0;
                gsa::cpu_gdp_h3_deltalog_commit(s_commit, r_p1, n_acc, DK, DV, R);

                std::vector<float> s_seq = s_init;
                (void)gsa::cpu_gdp_h3_head_step(
                    s_seq, q.data(), k.data(), v.data(), dec.data(), bet.data(),
                    -2.0f, -1.0f, false, 0.0f, 0.0f,
                    1 + n_acc, DK, DV, R, &flag_on, mask.words.data(), static_cast<int>(mask.words.size()),
                    5, head, 24, 0.95f);
                CHECK(bit_equal_vec(s_commit, s_seq),
                      "DeltaLog commit 0-ULP (head=%d M=%d n_acc=%d)", head, M, n_acc);
            }

            // Verify READ_ONLY_GHOST backward-adjoint readout matches forward for every row m=0..M-1!
            std::vector<float> s_cur = s_init;
            for (int m = 0; m < M; ++m) {
                auto go = gsa::cpu_gdp_h3_head_ghost_readout(
                    s_cur, &q[m * DK], &k[m * R * DK], &v[m * R * DV],
                    dec[m], &bet[m * R], -2.0f, -1.0f, false, 0.0f, 0.0f,
                    DK, DV, R, &flag_on, mask.words.data(), static_cast<int>(mask.words.size()),
                    5, head, 24, 0.95f);
                float max_err = 0.0f;
                for (int r = 0; r < DV; ++r) {
                    max_err = std::max(max_err, std::abs(go[r] - r_p1.out_f32[m * DV + r]));
                }
                CHECK(max_err < 1e-5f, "ghost readout parity (head=%d M=%d m=%d max_err=%g)",
                      head, M, m, max_err);
                // Advance s_cur via DeltaLog for next row (exactly like dl_ghost).
                const float ge = r_p1.dl_g_exp[m];
                for (auto& x : s_cur) x *= ge;
                for (int u = 0; u < R; ++u) {
                    const float* ku = &r_p1.dl_kn[(m * R + u) * DK];
                    const float* dvu = &r_p1.dl_dv[(m * R + u) * DV];
                    for (int r = 0; r < DV; ++r) {
                        for (int c = 0; c < DK; ++c) {
                            s_cur[r * DK + c] = std::fmaf(dvu[r], ku[c], s_cur[r * DK + c]);
                        }
                    }
                }
            }
        }
    }
}

static void test_graph_any_order_signatures() {
    using namespace hf::any_order;
    const char* sig_fwd =
        "void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_spectral_anchor_kernel<false>("
        "float const*, float const*, float*, float const*, float const*, float const*, float const*, "
        "bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, "
        "int const*, int, float const*, float const*, float, float, int const*, float*, float*, "
        "float*, float*, int, int, unsigned int const*, unsigned int const*, int, int, float, float*)";
    const char* sig_ghost =
        "void hf::nemochonk::(anonymous namespace)::gdp_decode_fused_h3_spectral_anchor_kernel<true>("
        "float const*, float const*, float*, float const*, float const*, float const*, float const*, "
        "bool, float, float, float*, float*, int, int, int, float*, unsigned long, float*, unsigned long, "
        "int const*, int, float const*, float const*, float, float, int const*, float*, float*, "
        "float*, float*, int, int, unsigned int const*, unsigned int const*, int, int, float, float*)";

    for (const char* s : {sig_fwd, sig_ghost}) {
        const Signature sig = parse_signature(s);
        CHECK(!sig.opaque, "signature must not be opaque");
        CHECK(!sig.uses_globals, "signature must not use mutable globals");
        CHECK(sig.args.size() == 38, "expected 38 args (got %zu)", sig.args.size());
        CHECK(sig.args[32] == Arg::Read && sig.args[33] == Arg::Read, "flag/mask are Arg::Read");
        CHECK(sig.args[37] == Arg::Write, "d_hola_psi_partials is Arg::Write");
        for (Arg a : sig.args) CHECK(a != Arg::Opaque, "no Arg::Opaque arg");
    }

    // Check RegionTable resolves the 4 B flag & 96 B mask cleanly.
    uint32_t flag = 0u;
    uint32_t mask[24]{};
    RegionTable rt;
    rt.add(&flag, sizeof(flag));
    rt.add(mask, sizeof(mask));
    Region rf{}, rm{};
    CHECK(rt.find(&flag, rf) && rf.lo == reinterpret_cast<uintptr_t>(&flag), "RegionTable finds 4 B flag");
    CHECK(rt.find(mask, rm) && rm.lo == reinterpret_cast<uintptr_t>(mask), "RegionTable finds 96 B mask");
    rt.drop(&flag, sizeof(flag));
    rt.drop(mask, sizeof(mask));
}

int main() {
    test_settings_and_clamping();
    test_half_life_formula_and_mask_io();
    test_pulse_controller();
    test_deltalog_and_ghost_parity();
    test_graph_any_order_signatures();

    std::vector<float> a_log, dt_bias, sig_dec;
    int n_layers = 0, n_heads = 0;
    const bool got_real = load_real_v7pp_decay_params(
        "/mnt/models/core_v7pp_final_exl3", a_log, dt_bias, sig_dec, n_layers, n_heads);
    if (got_real) {
        test_real_census_and_loop_vs_needle(a_log, dt_bias, sig_dec, n_layers, n_heads, /*is_real=*/true);
    } else {
        std::printf("[note] /mnt/models/core_v7pp_final_exl3 unreadable; running synthetic 32x24 test\n");
        n_layers = 32; n_heads = 24;
        a_log.resize(n_layers * n_heads);
        dt_bias.resize(n_layers * n_heads);
        sig_dec.assign(n_layers * n_heads, 0.635f);
        std::mt19937 rng(42u);
        std::uniform_real_distribution<float> u(-5.0f, -1.0f);
        for (int i = 0; i < n_layers * n_heads; ++i) {
            a_log[i] = (i % 4 == 0) ? -7.5f : u(rng);
            dt_bias[i] = (i % 4 == 0) ? -2.0f : 0.0f;
        }
        test_real_census_and_loop_vs_needle(a_log, dt_bias, sig_dec, n_layers, n_heads, /*is_real=*/false);
    }

    std::printf("test_w88_gdp_spectral_anchor_cpu: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
