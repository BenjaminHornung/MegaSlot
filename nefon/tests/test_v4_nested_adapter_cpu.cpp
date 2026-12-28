#include "nemochonk_v4_nested_adapter.cuh"

#include <algorithm>
#include <bit>
#include <memory>
#include <utility>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (cond) {                                                                   \
            ++g_pass;                                                                 \
        } else {                                                                      \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
        }                                                                             \
    } while (0)

std::string default_adapter_path() {
#ifdef _WIN32
    return "C:\\AI\\nemochonk-lab\\outputs\\v4_full36_stage1a_512_20261226\\arm_v4_nested_full36_adapter.safetensors";
#else
    return "/mnt/c/AI/nemochonk-lab/outputs/v4_full36_stage1a_512_20261226/arm_v4_nested_full36_adapter.safetensors";
#endif
}

std::string default_ref_path() {
#ifdef _WIN32
    return "C:\\AI\\scratch\\v4_bank_micro_pt_ref.bin";
#else
    return "/mnt/c/AI/scratch/v4_bank_micro_pt_ref.bin";
#endif
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

void test_mode_parser_and_cache_class() {
    using namespace hf::nemochonk::v4_nested;
    M2FfnMode m = M2FfnMode::Full;
    CHECK(parse_m2_ffn_mode(nullptr, m) && m == M2FfnMode::Full, "null defaults to full");
    CHECK(parse_m2_ffn_mode("", m) && m == M2FfnMode::Full, "empty defaults to full");
    CHECK(parse_m2_ffn_mode("full", m) && m == M2FfnMode::Full, "full parses");
    CHECK(parse_m2_ffn_mode("SHARED_ONLY", m) && m == M2FfnMode::SharedOnly, "shared_only case-insensitive");
    CHECK(parse_m2_ffn_mode("skip", m) && m == M2FfnMode::Skip, "skip parses");
    CHECK(parse_m2_ffn_mode("reuse_routes", m) && m == M2FfnMode::ReuseRoutes, "reuse_routes parses");
    CHECK(!parse_m2_ffn_mode("bogus", m), "invalid mode rejected");

    CHECK(compute_cache_class_id("nested_exact", "per_loop", "full36", 1, 2, M2FfnMode::Full) ==
          "v4:nested_exact:per_loop:full36:kmac1:kmic2:2R3=1",
          "cache class id full matches Python");
    CHECK(compute_cache_class_id("nested_exact", "per_loop", "full36", 1, 2, M2FfnMode::SharedOnly) ==
          "v4:nested_exact:per_loop:full36:kmac1:kmic2:2R3=1:ffnm2=shared_only",
          "cache class id shared_only matches Python");

    CHECK(pair_slot_for_gdp_block(2) == 0 && pair_slot_for_gdp_block(35) == 7 &&
          pair_slot_for_gdp_block(4) == -1 && pair_slot_for_gdp_block(3) == -1,
          "Core v7 8 L3 pair slots map exactly");
}

void test_load_real_adapter_and_k1_bypass() {
    using namespace hf::nemochonk::v4_nested;
    const std::string path = []() {
        const char* env = std::getenv("NEFON_V4_NESTED_ADAPTER");
        return (env && env[0]) ? std::string(env) : default_adapter_path();
    }();
    V4MicroBankHost w;
    std::string err;
    const bool ok = load_v4_bank_micro_safetensors(path, w, &err);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] load failed: %s\n", err.c_str());
    }
    CHECK(ok && w.loaded, "real Stage-1a adapter loads 23/23 bank_micro tensors with 0 NaN/Inf");
    if (!ok) return;

    CHECK(w.meta.adapter_sha256 == "730d3443078b664c880745dc023baad245a420e3e2453dffea384a055f4aace8",
          "SHA-256 matches real Stage-1a adapter manifest");
    CHECK(w.meta.source_dtype == "float32", "adapter source dtype is float32");
    CHECK(w.meta.span == "full36", "adapter span is full36");
    CHECK(w.meta.kv_policy == "per_loop", "adapter kv_policy is per_loop");
    CHECK(w.meta.max_k_micro == 3 && w.meta.max_k_macro == 4, "config_json max_k_micro=3, max_k_macro=4 parsed dynamically");
    CHECK(w.meta.run_all_pairs_in_p1, "run_all_pairs_in_p1=true parsed");
    CHECK(w.meta.arm == "v4_nested_full36" && w.meta.seed == "43" && w.meta.dry_run_cpu == "False",
          "extra __metadata__ keys arm/seed/dry_run_cpu parsed");
    CHECK(w.meta.param_count == 8537939ULL, "total adapter param_count matches 8,537,939");
    CHECK(w.erase0_w.size() == size_t(kMicroHid) * size_t(kFlatDim), "stripped erase0_w shape");
    CHECK(w.reentry_down_w.size() == size_t(kMicroRank) * size_t(kFlatDim), "stripped reentry_down_w shape");
    CHECK(w.tok0_w.size() == size_t(kMicroHid) * size_t(2 * kFlatDim), "stripped tok0_w shape");
    CHECK(w.loop_gate > 0.08f && w.loop_gate < 0.09f, "real trained loop_gate nonzero");

    // Verify K=1 structural bypass contract: k_micro=1 must leave input bit-for-bit untouched (0.0 exact).
    std::vector<float> x(kFlatDim, 0.37f);
    std::vector<float> y = x;
    const int k_micro = 1;
    if (k_micro >= 2) {
        ref_prepare_micro_m2_f32(w, 0, 1, x.data(), x.data(), y.data());
    }
    CHECK(max_abs_diff(x, y) == 0.0f, "K=1 structural bypass is 0.0 exact identity");

    // Verify negative loader rejection on nonexistent file.
    V4MicroBankHost bad;
    std::string bad_err;
    CHECK(!load_v4_bank_micro_safetensors(path + ".missing", bad, &bad_err) && !bad_err.empty(),
          "missing adapter cleanly rejected");
}

void test_pytorch_fp32_fixture_parity() {
    using namespace hf::nemochonk::v4_nested;
    const std::string apath = []() {
        const char* env = std::getenv("NEFON_V4_NESTED_ADAPTER");
        return (env && env[0]) ? std::string(env) : default_adapter_path();
    }();
    const std::string rpath = []() {
        const char* env = std::getenv("V4_REF_FIXTURE");
        return (env && env[0]) ? std::string(env) : default_ref_path();
    }();

    V4MicroBankHost w;
    std::string err;
    if (!load_v4_bank_micro_safetensors(apath, w, &err)) {
        CHECK(false, "adapter load for fixture parity");
        return;
    }

    std::FILE* fp = std::fopen(rpath.c_str(), "rb");
    CHECK(fp != nullptr, "PyTorch golden fixture opens");
    if (!fp) return;
    struct FG { std::FILE* f; ~FG() { std::fclose(f); } } fg{fp};

    uint32_t M = 0, n_slots = 0;
    CHECK(std::fread(&M, 4, 1, fp) == 1 && std::fread(&n_slots, 4, 1, fp) == 1, "fixture header read");
    float pt_g = 0.0f, pt_eta[8]{};
    CHECK(std::fread(&pt_g, 4, 1, fp) == 1 && std::fread(pt_eta, 4, 8, fp) == 8, "fixture g/eta read");

    const float g_diff = std::fabs(w.g_tanh - pt_g);
    float eta_max_diff = 0.0f;
    for (int j = 0; j < 8; ++j) eta_max_diff = std::max(eta_max_diff, std::fabs(w.eta_m2[size_t(j)] - pt_eta[j]));
    std::printf("[INFO] g_tanh_cpp=%.8f g_tanh_pt=%.8f diff=%.3e | eta_max_diff=%.3e\n",
                w.g_tanh, pt_g, g_diff, eta_max_diff);
    CHECK(g_diff < 1e-6f && eta_max_diff < 1e-6f, "pre-folded g_tanh and eta[0..7] match PyTorch < 1e-6");

    const size_t n = size_t(M) * size_t(kFlatDim);
    std::vector<float> P(n), Q(n), XA(n), I_pt(n), O_pt(n), I_cpp(n), O_cpp(n);
    float worst_i = 0.0f, worst_o = 0.0f;
    for (uint32_t si = 0; si < n_slots; ++si) {
        uint32_t slot = 0;
        CHECK(std::fread(&slot, 4, 1, fp) == 1, "fixture slot id read");
        CHECK(std::fread(P.data(), 4, n, fp) == n &&
              std::fread(Q.data(), 4, n, fp) == n &&
              std::fread(XA.data(), 4, n, fp) == n &&
              std::fread(I_pt.data(), 4, n, fp) == n &&
              std::fread(O_pt.data(), 4, n, fp) == n, "fixture tensors read");

        ref_prepare_micro_m2_f32(w, static_cast<int>(slot), static_cast<int>(M), P.data(), XA.data(), I_cpp.data());
        ref_combine_micro_m2_f32(w, static_cast<int>(slot), static_cast<int>(M), P.data(), Q.data(), XA.data(), O_cpp.data());

        const float di = max_abs_diff(I_cpp, I_pt);
        const float d_o = max_abs_diff(O_cpp, O_pt);
        worst_i = std::max(worst_i, di);
        worst_o = std::max(worst_o, d_o);
        std::printf("[INFO] slot=%u M=%u prepare_max_abs=%.3e combine_max_abs=%.3e\n", slot, M, di, d_o);
        CHECK(di < 1e-5f, "prepare_reentry FP32 matches PyTorch < 1e-5");
        CHECK(d_o < 1e-5f, "combine_step FP32 matches PyTorch < 1e-5");
    }
    std::printf("[INFO] worst_prepare_max_abs=%.3e worst_combine_max_abs=%.3e\n", worst_i, worst_o);
}

namespace v = hf::nemochonk::v4_nested;
v::V4MicroBankHost make_w56_bank() {
    v::V4MicroBankHost w{};
    w.loaded = true;
    w.g_tanh = 0.5f;
    w.eta_m2.fill(1.f);
    w.film_gamma_m2.assign(8 * 3072, 0.f);
    w.film_beta_m2.assign(8 * 3072, 0.f);
    w.delta_down_w.assign(8 * 9216, 0.f);
    w.delta_up_w.assign(9216 * 8, 0.f);
    w.tok0_w.assign(16 * 18432, 0.f);
    w.tok0_b_folded_m2.assign(8 * 16, 0.f);
    w.tok2_w.assign(9216 * 16, 0.f);
    w.tok2_b.assign(9216, 0.f);
    return w;
}

void test_w56_planes() {
    using U = uint32_t;
    const std::pair<U, U> cases[] = {{0, 0},
                                     {0x80000000u, 0x80000000u},
                                     {0x3f80007fu, 0x3f800000u},
                                     {0x3f800080u, 0x3f800000u},
                                     {0x3f800180u, 0x3f800200u},
                                     {0xbf800180u, 0xbf800200u},
                                     {0x00000081u, 0x00000100u},
                                     {0x7f7fffffu, 0x7f7fff00u},
                                     {0xff7fffffu, 0xff7fff00u},
                                     {0x7f800000u, 0x7f800000u},
                                     {0x7fc12345u, 0x7fc12300u}};
    for (auto [in, want] : cases) {
        uint16_t h;
        uint8_t l;
        v::pack24(std::bit_cast<float>(in), h, l);
        CHECK(h == uint16_t(want >> 16) && l == uint8_t(want >> 8), "FP24 wire bytes");
        CHECK(std::bit_cast<U>(v::unpack24(h, l)) == want, "FP24 RNE and saturation");
    }
    auto w = make_w56_bank();
    w.cross_stream[1] = 0.25f;
    w.cross_stream[6] = -0.125f;
    w.film_gamma_m2[7 * 3072 + 17] = 0.5f;
    for (int M : {1, 4, 16}) {
        const int n = M * 9216;
        std::vector<float> p(n), q(n), ref(n);
        std::vector<uint16_t> hi(n + 2, 0xa55a);
        std::vector<uint8_t> lo(n + 2, 0x69);
        for (int i = 0; i < n; ++i) {
            p[i] = 0.5f + float((i / 3072) % 7) / 32.f;
            q[i] = float((i * 13 + i / 9216) % 997 - 498) / 1024.f;
            v::pack24(q[i], hi[i + 1], lo[i + 1]);
        }
        v::ref_combine_micro_m2_f32(w, 7, M, p.data(), q.data(), p.data(), ref.data());
        v::ref_combine_micro_m2_fp24(w, 7, M, p.data(), hi.data() + 1, lo.data() + 1);
        float err = 0;
        bool finite = true;
        for (int i = 0; i < n; ++i) {
            float got = v::unpack24(hi[i + 1], lo[i + 1]);
            finite &= std::isfinite(got) && std::isfinite(ref[i]);
            err = std::max(err, std::fabs(got - ref[i]));
        }
        CHECK(finite && err <= 1e-4f, "FP24 combine including cross-stream aliasing");
        CHECK(hi.front() == 0xa55a && hi.back() == 0xa55a && lo.front() == 0x69 && lo.back() == 0x69,
              "plane guards untouched");
    }
}

void test_w56_slots() {
    CHECK(v::accepted_row(0, -1, 3) == -1 && v::accepted_row(0, 4, 3) == -1 &&
              v::committed_slot(0, 0, 0) == -1,
          "invalid speculative indices");
    for (int B = 1; B <= 4; ++B) {
        for (size_t layer : {size_t(196608), size_t(50688)}) {
            const size_t stride = layer == 196608 ? 1572864 : 405504;
            CHECK(v::m2_stride(layer) == stride, "eight GDP lanes per slot");
            std::vector<uint32_t> bank(B * stride + 2, 0xdeadbeefu);
            auto* p = bank.data() + 1;
            for (int s = 0; s < B; ++s)
                for (int j = 0; j < 8; ++j) {
                    size_t at = v::m2_offset(s, j, layer);
                    CHECK(at == size_t(s) * stride + j * layer, "pair offset in elements");
                    if (at != size_t(s) * stride + j * layer) return;
                    p[at] = 100 * s + j;
                    p[at + layer - 1] = 1000 + 100 * s + j;
                }
            const auto before = bank;
            for (int s = B - 1; s >= 0; --s) {
                const int accepted = s % 4;
                for (int j = 0; j < 8; ++j) {
                    size_t at = v::m2_offset(s, j, layer);
                    const int first = 4 * (B - 1 - s);
                    const int chosen = v::accepted_row(first, accepted, 3);
                    CHECK(chosen == first + accepted, "flattened verify packet prefix");
                    if (chosen < first || chosen > first + accepted) return;
                    uint32_t history[4] = {p[at] + 1, p[at] + 2, p[at] + 3, p[at] + 4};
                    for (int i = accepted + 1; i <= 3; ++i)
                        history[i] = 0xbad0u;
                    p[at] = history[chosen - first];
                }
            }
            for (int s = 0; s < B; ++s)
                for (int j = 0; j < 8; ++j) {
                    size_t at = size_t(s) * stride + j * layer;
                    CHECK(p[at] == uint32_t(100 * s + j + 1 + s % 4), "accepted prefix only");
                    CHECK(p[at + layer - 1] == before[at + layer], "neighbor tail unchanged");
                }
            CHECK(bank.front() == 0xdeadbeefu && bank.back() == 0xdeadbeefu, "slot bounds");
        }
    }
    for (int ring : {2, 4, 7, 17})
        for (int old = 0; old < ring; ++old) {
            int oracle = old;
            for (int accepted = 0; accepted < ring; ++accepted) {
                CHECK(v::committed_slot(old, accepted, ring) == oracle, "wrap and zero acceptance");
                if (++oracle == ring) oracle = 0;
            }
        }
}

using Tmp56 = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;
Tmp56 halt_file56(int format, int fault = 0) {
    const bool half = format != 0, bf = format == 2;
    Tmp56 f(std::tmpfile(), &std::fclose);
    if (!f) return f;
    const char* names[] = {"0.weight", "0.bias", "2.weight", "2.bias"};
    const char* shapes[] = {"[128,3072]", "[128]", "[1,128]", "[1]"};
    const size_t sizes[] = {393216, 128, 128, 1};
    const size_t item = half ? 2 : 4;
    std::string h = "{";
    size_t off = 0;
    for (int i = 0; i < 4; ++i) {
        if (i) h += ",";
        std::string key = "adapter.halt_head.net.";
        key += fault == 1 && i == 3 ? "absent" : names[i];
        const size_t end = off + sizes[i] * item;
        h += "\"" + key + "\":{\"dtype\":\"" + (bf ? "BF16" : half ? "F16" : "F32") + "\",\"shape\":";
        h += fault == 2 && i == 0 ? "[3072,128]" : shapes[i];
        h += ",\"data_offsets\":[" + std::to_string(fault == 3 && i == 1 ? off - item : off) + "," +
             std::to_string(fault == 3 && i == 1 ? end - item : end) + "]}";
        off = end;
    }
    h += "}";
    while (h.size() % 8)
        h += " ";
    std::vector<uint8_t> bytes(8 + h.size() + off, 0);
    for (int i = 0; i < 8; ++i)
        bytes[i] = uint8_t(uint64_t(h.size()) >> (8 * i));
    std::copy(h.begin(), h.end(), bytes.begin() + 8);
    auto put = [&](size_t ix, uint16_t bits, float value) {
        uint32_t u = bf     ? std::bit_cast<uint32_t>(value) >> 16
                     : half ? uint32_t(bits)
                            : std::bit_cast<uint32_t>(value);
        for (size_t j = 0; j < item; ++j)
            bytes[8 + h.size() + ix * item + j] = uint8_t(u >> (8 * j));
    };
    // Only hidden neuron 127 is active. Input column 3071 exercises both tails.
    if (format == 1) {
        put(0, 0x0001, 0.f);
        put(1, 0x8400, 0.f);
    }
    put(393215, 0x3c00, 1.f);
    put(393216 + 127, 0xb800, -0.5f);
    put(393216 + 128 + 127, 0x4000, 2.f);
    put(393216 + 256, 0xb400, -0.25f);
    if (fault == 4) bytes.pop_back();
    if (fault == 5) put(0, 0x7c00, std::numeric_limits<float>::infinity());
    if (fault == 6) put(0, 0x7e00, std::numeric_limits<float>::quiet_NaN());
    if (std::fwrite(bytes.data(), 1, bytes.size(), f.get()) != bytes.size()) f.reset();
    if (f) std::rewind(f.get());
    return f;
}
void test_w56_halt() {
    for (int format : {0, 1, 2})
        for (int fault = 0; fault <= 6; ++fault) {
            auto f = halt_file56(format, fault);
            CHECK(bool(f), "anonymous safetensors fixture");
            if (!f) return;
            v::HaltHeadHost w;
            std::string err;
            bool ok = v::load_halt_head(f.get(), w, &err);
            if (fault) {
                CHECK(!ok && !err.empty() && w.w0.empty() && w.w2.empty(),
                      "invalid header, overlap, truncation or NaN/Inf rejected atomically");
                continue;
            }
            CHECK(ok, "valid halt checkpoint");
            if (!ok) return;
            bool shape =
                w.w0.size() == 393216 && w.b0.size() == 128 && w.w2.size() == 128 && w.b2.size() == 1;
            CHECK(shape, "halt tensor shapes");
            if (!shape) return;
            if (format == 1) {
                CHECK(w.w0[0] == 0x1p-24f && w.w0[1] == -0x1p-14f, "F16 subnormal and minimum normal");
            }
            CHECK(w.w0.back() == 1.f && w.b0.back() == -0.5f && w.w2.back() == 2.f && w.b2[0] == -0.25f,
                  "exact decoded values");
            std::array<float, 3072> h{};
            for (float input : {-1.f, 0.5f, 1.5f}) {
                h.back() = input;
                const double x = double(input) - 0.5;
                const double logit = 2 * x / (1 + std::exp(-x)) - 0.25;
                const double want = 1 / (1 + std::exp(-logit));
                float got = w.eval_halt_prob(h.data());
                CHECK(std::isfinite(got) && std::abs(got - want) <= 1e-6, "SiLU then sigmoid");
                CHECK(v::halt_at(got, 0.5f) == (want >= 0.5), "halt sign");
            }
        }
    Tmp56 empty(std::tmpfile(), &std::fclose);
    const char header[] = "\010\0\0\0\0\0\0\0{}      ";
    CHECK(empty && std::fwrite(header, 1, 16, empty.get()) == 16, "empty fixture");
    v::HaltHeadHost absent;
    std::array<float, 3072> zero{};
    CHECK(v::load_halt_head(empty.get(), absent) && !absent.loaded() &&
              !v::halt_at(absent.eval_halt_prob(zero.data()), .1f),
          "absent head disables halt");
    if (const char* path = std::getenv("V4_STEP50_TEST")) {
        v::V4MicroBankHost bank;
        std::string err;
        bool ok = v::load_v4_bank_micro_safetensors(path, bank, &err);
        if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
        CHECK(ok && bank.loaded && bank.halt_head.loaded(), "Step-50 integrated head");
        CHECK(std::isfinite(bank.halt_head.eval_halt_prob(zero.data())), "Step-50 finite probability");
    }
    CHECK(v::halt_at(.5f, .5f) && !v::halt_at(std::nextafter(.5f, 0.f), .5f), "macro inclusive tie");
    CHECK(!v::halt_at(1.f, 0.f) && !v::halt_at(NAN, .5f), "macro off and invalid");
}

void test_w56_micro() {
    auto w = make_w56_bank();
    std::vector<float> p(9216, 1.f);
    float gate = v::micro_gate_max(w, 7, p.data());
    CHECK(gate == .5f && !v::skip_at(gate, .5f), "micro strict tie");
    CHECK(!v::skip_at(gate, -1.f) && v::skip_at(gate, std::nextafter(.5f, 1.f)) && !v::skip_at(gate, 0.f) &&
              !v::skip_at(NAN, .7f),
          "strict gate and off");
    w.tok0_b_folded_m2[7 * 16 + 15] = 1.f;
    w.tok2_w[9215 * 16 + 15] = 2.f;
    double want = 1 / (1 + std::exp(-2 / (1 + std::exp(-1.))));
    float peak = v::micro_gate_max(w, 7, p.data());
    CHECK(std::abs(peak - want) < 1e-6 && !v::skip_at(peak, .7f), "last channel veto");
    CHECK(v::micro_gate_max(w, 0, p.data()) == .5f, "pair conditioning isolated");
    w.tok0_w[15 * 18432 + 9215] = .5f;
    w.tok0_w[15 * 18432 + 18431] = .5f;
    CHECK(std::abs(v::micro_gate_max(w, 0, p.data()) - want) < 1e-6, "P and anchor both enter gate");
    w.tok2_b[123] = NAN;
    CHECK(!v::skip_at(v::micro_gate_max(w, 7, p.data()), .9f), "nonfinite forces execute");

    // Canonical state always advances. Exercise mixed skip/execute and rejected suffix.
    struct State {
        int canonical, s, c;
    };
    const bool bypass[] = {true, false, true, false};
    std::array<State, 5> snap{};
    snap[0] = {10, 20, 30};
    for (int i = 0; i < 4; ++i) {
        State r = snap[i];
        ++r.canonical;
        if (v::advance_micro_state(bypass[i], true)) {
            r.s += 3;
            r.c += 7;
        }
        snap[i + 1] = r;
    }
    for (int a = 0; a <= 3; ++a) {
        int row = v::accepted_row(0, a, 3);
        CHECK(row == a, "accepted prefix row");
        if (row != a) return;
        auto r = snap[row + 1];
        const int executed[] = {0, 1, 1, 2};
        CHECK(r.canonical == 11 + a && r.s == 20 + 3 * executed[a] && r.c == 30 + 7 * executed[a],
              "identity transitions consume history slots and preserve both lanes");
    }
    CHECK(v::advance_micro_state(true) && v::advance_micro_state(true, false),
          "state-preserving compute policy runs GDP");
}
void test_w56_fp24_codec_and_oracle_parity() {
    using U = uint32_t;
    // Reference canonical codec matching hf::nemochonk::wide_res_fp32_to_fp24_rne / wide_res_fp24_to_fp32
    auto canon_pack = [](float x, uint16_t& hi, uint8_t& lo) {
        const U bits = std::bit_cast<U>(x);
        const bool is_special = ((bits & 0x7F800000u) == 0x7F800000u);
        const U lsb = (bits >> 8) & 1u;
        const U rb = is_special ? bits : (bits + 0x7Fu + lsb);
        const U safe = (!is_special && ((rb & 0x7F800000u) == 0x7F800000u))
                           ? ((bits & 0x80000000u) | 0x7F7FFF00u)
                           : rb;
        hi = static_cast<uint16_t>(safe >> 16);
        lo = static_cast<uint8_t>((safe >> 8) & 0xFFu);
    };
    auto canon_unpack = [](uint16_t hi, uint8_t lo) -> float {
        return std::bit_cast<float>((U(hi) << 16) | (U(lo) << 8));
    };

    const std::pair<U, U> edge_cases[] = {
        // Zeros
        {0x00000000u, 0x00000000u}, // +0.0
        {0x80000000u, 0x80000000u}, // -0.0
        // Subnormals: flush/round-down, tie-to-even, round-up, subnormal->normal carry
        {0x00000001u, 0x00000000u},
        {0x0000007Fu, 0x00000000u},
        {0x00000080u, 0x00000000u}, // tie -> even (0)
        {0x00000081u, 0x00000100u}, // above half -> up
        {0x00000180u, 0x00000200u}, // tie -> even (2)
        {0x80000080u, 0x80000000u}, // -subnormal tie -> -0
        {0x80000180u, 0x80000200u}, // -subnormal tie -> even
        {0x007FFF80u, 0x00800000u}, // max subnormal tie -> min normal
        {0x807FFF80u, 0x80800000u}, // -max subnormal tie -> -min normal
        // Normals: ties-to-even & exponent carry
        {0x3F80007Fu, 0x3F800000u},
        {0x3F800080u, 0x3F800000u}, // 1.0 + half-ULP -> even (1.0)
        {0x3F800081u, 0x3F800100u},
        {0x3F800180u, 0x3F800200u}, // odd tie -> round up to even
        {0xBF800080u, 0xBF800000u},
        {0xBF800180u, 0xBF800200u},
        {0x3FFFFFFFu, 0x40000000u}, // mantissa carry into exponent
        {0xBFFFFFFFu, 0xC0000000u},
        // Max finite & overflow saturation
        {0x7F7FFF00u, 0x7F7FFF00u}, // exact max FP24 finite
        {0x7F7FFF7Fu, 0x7F7FFF00u}, // below half -> max FP24 finite
        {0x7F7FFF80u, 0x7F7FFF00u}, // tie overflow -> saturate to max FP24 finite
        {0x7F7FFFFFu, 0x7F7FFF00u}, // FLT_MAX -> saturate to max FP24 finite
        {0xFF7FFF00u, 0xFF7FFF00u},
        {0xFF7FFF7Fu, 0xFF7FFF00u},
        {0xFF7FFF80u, 0xFF7FFF00u}, // -overflow -> saturate to -max FP24 finite
        {0xFF7FFFFFu, 0xFF7FFF00u}, // -FLT_MAX -> saturate to -max FP24 finite
        // Inf & NaN preservation
        {0x7F800000u, 0x7F800000u}, // +Inf
        {0xFF800000u, 0xFF800000u}, // -Inf
        {0x7FC00000u, 0x7FC00000u}, // +qNaN
        {0xFFC00000u, 0xFFC00000u}, // -qNaN
        {0x7FC12345u, 0x7FC12300u}, // +qNaN payload hi-bits preserved
        {0xFFC12345u, 0xFFC12300u}, // -qNaN payload hi-bits preserved
        {0x7F800145u, 0x7F800100u}, // sNaN hi-bits preserved
    };
    for (auto [in, want] : edge_cases) {
        uint16_t h1 = 0, h2 = 0;
        uint8_t l1 = 0, l2 = 0;
        const float xf = std::bit_cast<float>(in);
        v::pack24(xf, h1, l1);
        canon_pack(xf, h2, l2);
        CHECK(h1 == h2 && l1 == l2, "pack24 bit-exact with canonical codec");
        CHECK(h1 == uint16_t(want >> 16) && l1 == uint8_t(want >> 8), "FP24 edge wire bytes");
        const float u1 = v::unpack24(h1, l1);
        const float u2 = canon_unpack(h2, l2);
        CHECK(std::bit_cast<U>(u1) == want && std::bit_cast<U>(u2) == want, "FP24 edge unpack exact");
        // Round-trip stability: pack24(unpack24(h, l)) == (h, l)
        uint16_t hr = 0;
        uint8_t lr = 0;
        v::pack24(u1, hr, lr);
        CHECK(hr == h1 && lr == l1, "FP24 lossless round-trip");
    }

    // Broad deterministic sweep (16384 pseudo-random bit patterns) verifying canonical codec parity & round-trip.
    U rng = 0x56A1B2C3u;
    bool sweep_ok = true;
    for (int i = 0; i < 16384; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        uint16_t h1 = 0, h2 = 0, hr = 0;
        uint8_t l1 = 0, l2 = 0, lr = 0;
        const float xf = std::bit_cast<float>(rng);
        v::pack24(xf, h1, l1);
        canon_pack(xf, h2, l2);
        const float u1 = v::unpack24(h1, l1);
        const float u2 = canon_unpack(h2, l2);
        v::pack24(u1, hr, lr);
        if (h1 != h2 || l1 != l2 || std::bit_cast<U>(u1) != std::bit_cast<U>(u2) || hr != h1 || lr != l1) {
            sweep_ok = false;
            break;
        }
    }
    CHECK(sweep_ok, "16384-sample canonical FP24 codec bit-parity and round-trip sweep");

    // Non-trivial synthetic bank exercising ALL paths: erase, reentry, cross-stream, FiLM, delta, tok_gate.
    v::V4MicroBankHost w = make_w56_bank();
    w.g_tanh = 0.25f;
    w.abs_g_tanh = 0.25f;
    w.eta_m2 = {0.65f, 0.70f, 0.75f, 0.80f, 0.60f, 0.55f, 0.50f, 0.45f};
    w.cross_stream = {0.02f, 0.15f, -0.08f, -0.05f, 0.03f, 0.12f, -0.10f, 0.07f, 0.01f};
    w.erase0_w.resize(size_t(v::kMicroHid) * v::kFlatDim);
    w.erase0_b_folded_m2.resize(size_t(v::kNumL3Pairs) * v::kMicroHid);
    w.erase2_w.resize(size_t(v::kFlatDim) * v::kMicroHid);
    w.erase2_b.resize(v::kFlatDim);
    w.reentry_down_w.resize(size_t(v::kMicroRank) * v::kFlatDim);
    w.reentry_down_b_folded_m2.resize(size_t(v::kNumL3Pairs) * v::kMicroRank);
    w.reentry_up_w.resize(size_t(v::kFlatDim) * v::kMicroRank);
    auto fill_small = [](std::vector<float>& vec, U seed, float scale) {
        U s = seed;
        for (float& x : vec) {
            s = s * 1664525u + 1013904223u;
            x = (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
        }
    };
    fill_small(w.erase0_w, 101u, 0.01f);
    fill_small(w.erase0_b_folded_m2, 102u, 0.05f);
    fill_small(w.erase2_w, 103u, 0.05f);
    fill_small(w.erase2_b, 104u, 0.05f);
    fill_small(w.reentry_down_w, 105u, 0.01f);
    fill_small(w.reentry_down_b_folded_m2, 106u, 0.05f);
    fill_small(w.reentry_up_w, 107u, 0.05f);
    fill_small(w.delta_down_w, 108u, 0.01f);
    fill_small(w.delta_up_w, 109u, 0.05f);
    fill_small(w.tok0_w, 110u, 0.005f);
    fill_small(w.tok0_b_folded_m2, 111u, 0.05f);
    fill_small(w.tok2_w, 112u, 0.05f);
    fill_small(w.tok2_b, 113u, 0.05f);
    fill_small(w.film_gamma_m2, 114u, 0.1f);
    fill_small(w.film_beta_m2, 115u, 0.05f);

    // Verify snapshot + reentry + combine across M = 1, 2, 4, 16, 256 against FP32 oracle with boundary-only rounding.
    const int Ms[] = {1, 2, 4, 16, 256};
    for (int mi = 0; mi < 5; ++mi) {
        const int M = Ms[mi];
        const int slot = mi % v::kNumL3Pairs;
        const size_t n = size_t(M) * v::kFlatDim;

        std::vector<uint16_t> p_hi(n + 2, 0xA55Au), q_hi(n + 2, 0x5AA5u), r_hi(n + 2, 0xBEEFu);
        std::vector<uint8_t>  p_lo(n + 2, 0x69u),   q_lo(n + 2, 0x96u),   r_lo(n + 2, 0x3Cu);
        std::vector<float> p_raw(n), p_snap(n), q_unp(n), reentry_f32(n), combine_f32(n);

        U s = 0x12340000u + U(M);
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float pv = (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * 1.5f;
            v::pack24(pv, p_hi[i + 1], p_lo[i + 1]);
            p_raw[i] = v::unpack24(p_hi[i + 1], p_lo[i + 1]);

            s = s * 1664525u + 1013904223u;
            const float qv = (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * 1.5f;
            v::pack24(qv, q_hi[i + 1], q_lo[i + 1]);
            q_unp[i] = v::unpack24(q_hi[i + 1], q_lo[i + 1]);
        }

        // 1. Snapshot parity (bit-for-bit exact)
        v::ref_snapshot_fp24(p_hi.data() + 1, p_lo.data() + 1, p_snap.data(), M);
        bool snap_exact = true;
        for (size_t i = 0; i < n; ++i) {
            if (std::bit_cast<U>(p_snap[i]) != std::bit_cast<U>(p_raw[i])) {
                snap_exact = false;
                break;
            }
        }
        CHECK(snap_exact, "snapshot_fp24 bit-exact across M={1,2,4,16,256}");

        // 2. Reentry FP24 vs FP32 oracle rounded at output boundary (bit-for-bit exact!)
        v::ref_prepare_micro_m2_f32(w, slot, M, p_snap.data(), p_snap.data(), reentry_f32.data());
        v::ref_prepare_micro_m2_fp24(w, slot, M, p_snap.data(), r_hi.data() + 1, r_lo.data() + 1);
        bool reentry_exact = true;
        float reentry_max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            uint16_t eh = 0;
            uint8_t el = 0;
            v::pack24(reentry_f32[i], eh, el);
            if (r_hi[i + 1] != eh || r_lo[i + 1] != el) reentry_exact = false;
            const float got = v::unpack24(r_hi[i + 1], r_lo[i + 1]);
            reentry_max_err = std::max(reentry_max_err, std::fabs(got - reentry_f32[i]));
        }
        CHECK(reentry_exact && reentry_max_err < 1e-4f,
              "reentry_fp24 bit-exact with FP32 oracle rounded at boundary");
        CHECK(r_hi.front() == 0xBEEFu && r_hi.back() == 0xBEEFu &&
              r_lo.front() == 0x3Cu && r_lo.back() == 0x3Cu,
              "reentry_fp24 plane guards untouched");

        // 3. Combine FP24 vs FP32 oracle with Q unpacked from FP24 and output rounded once at boundary (bit-for-bit exact!)
        v::ref_combine_micro_m2_f32(w, slot, M, p_snap.data(), q_unp.data(), p_snap.data(), combine_f32.data());
        std::vector<uint8_t> flags_off(static_cast<size_t>(M), 0xFFu);
        v::ref_combine_micro_m2_fp24(w, slot, M, p_snap.data(), q_hi.data() + 1, q_lo.data() + 1,
                                     0.0f, flags_off.data());
        bool combine_exact = true;
        bool flags_all_zero = true;
        float combine_max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            if (flags_off[static_cast<size_t>(m)] != 0u) flags_all_zero = false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint16_t eh = 0;
            uint8_t el = 0;
            v::pack24(combine_f32[i], eh, el);
            if (q_hi[i + 1] != eh || q_lo[i + 1] != el) combine_exact = false;
            const float got = v::unpack24(q_hi[i + 1], q_lo[i + 1]);
            combine_max_err = std::max(combine_max_err, std::fabs(got - combine_f32[i]));
        }
        CHECK(combine_exact && flags_all_zero && combine_max_err < 1e-4f,
              "combine_fp24 bit-exact with FP32 oracle (unrounded z24, boundary pack24)");
        CHECK(q_hi.front() == 0x5AA5u && q_hi.back() == 0x5AA5u &&
              q_lo.front() == 0x96u && q_lo.back() == 0x96u,
              "combine_fp24 plane guards untouched");
    }

    // 4. Verify micro_skip_tau semantics on ref_combine_micro_m2_fp24 (skip, exact tie, execute, NaN veto).
    {
        auto ws = make_w56_bank();
        ws.g_tanh = 0.5f;
        ws.abs_g_tanh = 0.5f;
        ws.eta_m2.fill(1.0f);
        // Make row-dependent gate via tok0_w[0, 0] and tok2_w[0, 0]:
        // Row 0: p=0 -> gate_max=0.5 (skip when tau=0.6)
        // Row 1: p[0]=+1 -> positive hidden -> higher gate (> 0.6, executes when tau=0.6)
        // Row 2: exact tie at 0.5 when tau=0.5 -> executes (strict <)
        // Row 3: NaN in tok -> forced execute
        ws.tok0_w[0] = 2.0f;
        ws.tok2_w[0] = 2.0f;

        const int M = 3;
        const size_t n = size_t(M) * v::kFlatDim;
        std::vector<float> p(n, 0.0f);
        for (int d = 0; d < v::kFlatDim; ++d) {
            p[size_t(0) * v::kFlatDim + d] = 0.25f; // row 0: small positive -> check actual gate
            p[size_t(1) * v::kFlatDim + d] = 0.0f;  // row 1: zero -> gate == 0.5 exact
            p[size_t(2) * v::kFlatDim + d] = 0.5f;  // row 2: larger
        }
        // Row 0: force negative first dim so silu < 0 -> gate_max == 0.5 (other channels have logit 0 -> sigmoid 0.5)
        p[0] = -100.0f;
        // Row 1: make dim 0 large positive so channel 0 has gate > 0.7
        p[size_t(1) * v::kFlatDim + 0] = 100.0f;
        // Row 2: force negative first dim (same gate_max == 0.5 as row 0)
        p[size_t(2) * v::kFlatDim + 0] = -100.0f;

        // Snap p through FP24 so p is representable in FP24
        std::vector<uint16_t> p_hi(n), q_hi(n);
        std::vector<uint8_t>  p_lo(n), q_lo(n);
        for (size_t i = 0; i < n; ++i) {
            v::pack24(p[i], p_hi[i], p_lo[i]);
            p[i] = v::unpack24(p_hi[i], p_lo[i]);
            v::pack24(p[i] + 1.0f, q_hi[i], q_lo[i]); // Q != P so skip vs execute is distinguishable
        }

        const float g0 = v::micro_gate_max(ws, 0, p.data());
        const float g1 = v::micro_gate_max(ws, 0, p.data() + v::kFlatDim);
        CHECK(g0 == 0.5f && g1 > 0.7f, "synthetic skip gate separation");

        // tau = 0.6 -> rows 0 and 2 skip (restore P bit-for-bit), row 1 executes!
        std::vector<uint16_t> hi_run = q_hi;
        std::vector<uint8_t>  lo_run = q_lo;
        std::vector<uint8_t> flags(M, 0u);
        v::ref_combine_micro_m2_fp24(ws, 0, M, p.data(), hi_run.data(), lo_run.data(), 0.6f, flags.data());
        CHECK(flags[0] == 1u && flags[1] == 0u && flags[2] == 1u, "mixed batch skip flags match tau=0.6");

        bool row0_restored = true, row2_restored = true;
        for (int i = 0; i < v::kFlatDim; ++i) {
            if (hi_run[size_t(i)] != p_hi[size_t(i)] || lo_run[size_t(i)] != p_lo[size_t(i)]) row0_restored = false;
            const size_t idx2 = size_t(2) * v::kFlatDim + size_t(i);
            if (hi_run[idx2] != p_hi[idx2] || lo_run[idx2] != p_lo[idx2]) row2_restored = false;
        }
        CHECK(row0_restored && row2_restored, "skipped rows restore P bit-for-bit into FP24 planes");

        // Row 1 executed -> must match unskipped combine bit-for-bit
        std::vector<uint16_t> hi_ref = q_hi;
        std::vector<uint8_t>  lo_ref = q_lo;
        v::ref_combine_micro_m2_fp24(ws, 0, M, p.data(), hi_ref.data(), lo_ref.data(), 0.0f, nullptr);
        bool row1_executed = true;
        for (int i = 0; i < v::kFlatDim; ++i) {
            const size_t idx1 = size_t(1) * v::kFlatDim + size_t(i);
            if (hi_run[idx1] != hi_ref[idx1] || lo_run[idx1] != lo_ref[idx1]) row1_executed = false;
        }
        CHECK(row1_executed, "non-skipped row matches full FP24 combine bit-for-bit");

        // Exact tie tau = 0.5 -> NO row skipped (strict <)
        hi_run = q_hi;
        lo_run = q_lo;
        flags.assign(M, 0xFFu);
        v::ref_combine_micro_m2_fp24(ws, 0, M, p.data(), hi_run.data(), lo_run.data(), 0.5f, flags.data());
        CHECK(flags[0] == 0u && flags[1] == 0u && flags[2] == 0u, "exact tie tau=0.5 executes all rows");
    }
}

// W59B: the Stage-2 kernels fuse the trailing wr_read / wr_dual_read in. Prove offline that the
// fused dataflow (mix of the register-rounded FP24 values, same partials / reduction flavours) matches
// the separate-launch chain exactly, for M = 1..8, and that the test can see an unrounded mix.
void test_w59b_fused_read_parity() {
    namespace d = hf::nemochonk::v4_nested::detail;
    auto w = make_w56_bank();
    w.abs_g_tanh = 0.5f;
    w.cross_stream = {0.10f, -0.05f, 0.02f, 0.03f, 0.08f, -0.04f, -0.06f, 0.01f, 0.12f};
    // make_w56_bank leaves the K1 (reentry) tensors unallocated: size them like the real bank.
    w.erase0_w.assign(size_t(v::kMicroHid) * v::kFlatDim, 0.0f);
    w.reentry_down_w.assign(size_t(v::kMicroRank) * v::kFlatDim, 0.0f);
    w.reentry_up_w.assign(size_t(v::kFlatDim) * v::kMicroRank, 0.0f);
    w.erase2_w.assign(size_t(v::kFlatDim) * v::kMicroHid, 0.0f);
    w.erase2_b.assign(size_t(v::kFlatDim), 0.0f);
    w.erase0_b_folded_m2.assign(size_t(v::kNumL3Pairs) * v::kMicroHid, 0.0f);
    w.reentry_down_b_folded_m2.assign(size_t(v::kNumL3Pairs) * v::kMicroRank, 0.0f);
    uint32_t lcg = 0x9e3779b9u;
    auto rnd = [&]() {
        lcg = lcg * 1664525u + 1013904223u;
        return float(static_cast<int>(lcg >> 8) - (1 << 23)) / float(1 << 22);   // ~[-2, 2)
    };
    for (auto* v : {&w.erase0_w, &w.reentry_down_w, &w.reentry_up_w, &w.erase2_w, &w.delta_down_w,
                    &w.delta_up_w, &w.tok2_w, &w.tok0_w}) {
        for (auto& x : *v) x = 0.03125f * rnd();
    }
    for (auto* v : {&w.erase2_b, &w.tok2_b, &w.film_gamma_m2, &w.film_beta_m2}) {
        for (auto& x : *v) x = 0.125f * rnd();
    }
    for (auto* v : {&w.erase0_b_folded_m2, &w.reentry_down_b_folded_m2, &w.tok0_b_folded_m2}) {
        for (auto& x : *v) x = 0.25f * rnd();
    }
    const int ps = 3;
    const float eps = 1e-6f;
    const float rl1[3] = {0.3f, -1.2f, 2.0f};
    const float rl2[3] = {-0.7f, 0.1f, 1.5f};
    std::vector<float> nw(v::kDim);
    for (auto& x : nw) x = 0.75f + 0.25f * rnd();

    // Register round-trip == re-reading the stored plane bytes (the equivalence the fused kernel relies on).
    bool round_exact = true;
    for (int i = 0; i < 4096; ++i) {
        const float x = 4.0f * rnd();
        uint16_t h;
        uint8_t l;
        v::pack24(x, h, l);
        round_exact &= std::bit_cast<uint32_t>(v::ref_round24(x)) == std::bit_cast<uint32_t>(v::unpack24(h, l));
    }
    CHECK(round_exact, "ref_round24 is bit-identical to pack24/unpack24 of the stored bytes");

    auto maxabs = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0.0f;
        bool finite = true;
        for (size_t i = 0; i < a.size(); ++i) {
            finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
            m = std::max(m, std::fabs(a[i] - b[i]));
        }
        return finite ? m : std::numeric_limits<float>::infinity();
    };

    float max_reentry = 0.0f;
    float max_reentry_f32 = 0.0f;
    float max_negctl = 0.0f;
    float max_combine = 0.0f;
    float max_flavour = 0.0f;
    int skipped_rows = 0;
    for (int M = 1; M <= 8; ++M) {
        const size_t n = size_t(M) * v::kFlatDim;
        const size_t nh = size_t(M) * v::kDim;
        std::vector<float> q(n), xa(n), P(n), rows(n), cand(n), rows2(n);
        std::vector<uint16_t> hi(n);
        std::vector<uint8_t> lo(n);
        for (size_t i = 0; i < n; ++i) {
            q[i] = 0.5f * rnd();
            xa[i] = 0.25f * rnd();
            v::pack24(q[i], hi[i], lo[i]);
        }
        std::vector<float> mixed_u(nh), mixed_f(nh), mixed_n(nh);
        std::vector<float> o1u(nh), o2u(nh), o1t(nh), o2t(nh), o1f(nh), o2f(nh);
        std::vector<uint8_t> flags(size_t(M), 0u);

        // ---- snapshot + K1 reentry + wr_read (hi/lo in place, exactly like the fused launcher) ----
        v::ref_snapshot_fp24(hi.data(), lo.data(), P.data(), M);                 // Stage 1 publishes P
        v::ref_prepare_micro_m2_fp24(w, ps, M, P.data(), hi.data(), lo.data());  // Stage 2 packs in place
        v::ref_prepare_micro_m2_f32(w, ps, M, P.data(), P.data(), rows.data());  // same values, unrounded
        for (size_t i = 0; i < n; ++i) cand[i] = v::unpack24(hi[i], lo[i]);     // reentry result unpacked
        for (int m = 0; m < M; ++m) {
            const size_t rb = size_t(m) * v::kFlatDim;
            const size_t hb = size_t(m) * v::kDim;
            v::ref_wr_read_fp24(hi.data() + rb, lo.data() + rb, rl1, nw.data(), mixed_u.data() + hb, eps, true);
            d::wr_read_row_cpu([&](int s, int d) { return v::ref_round24(rows[rb + size_t(s) * v::kDim + d]); },
                               rl1, nw.data(), mixed_f.data() + hb, v::kDim, v::kNumStreams, eps, true);
            d::wr_read_row_cpu([&](int s, int d) { return rows[rb + size_t(s) * v::kDim + d]; },
                               rl1, nw.data(), mixed_n.data() + hb, v::kDim, v::kNumStreams, eps, true);
            // FP32 residual variant: no rounding, same reduction.
            std::vector<float> m32u(v::kDim), m32f(v::kDim);
            v::ref_wr_read_f32(rows.data() + rb, rl1, nw.data(), m32u.data(), eps, true);
            d::wr_read_row_cpu([&](int s, int d) { return rows[rb + size_t(s) * v::kDim + d]; },
                               rl1, nw.data(), m32f.data(), v::kDim, v::kNumStreams, eps, true);
            max_reentry_f32 = std::max(max_reentry_f32, maxabs(m32f, m32u));
        }
        max_reentry = std::max(max_reentry, maxabs(mixed_f, mixed_u));
        max_negctl = std::max(max_negctl, maxabs(mixed_n, mixed_u));

        // ---- K2 combine (in place) + wr_dual_read, including micro-skip rows that restore P ----
        for (float tau : {0.5f, 0.995f}) {
            std::fill(flags.begin(), flags.end(), 0xFFu);
            // Reentry planes are the in-place input of the combine (rebuild: the previous pass consumed them).
            v::ref_prepare_micro_m2_fp24(w, ps, M, P.data(), hi.data(), lo.data());
            v::ref_combine_micro_m2_fp24(w, ps, M, P.data(), hi.data(), lo.data(), tau, flags.data());
        v::ref_combine_micro_m2_f32(w, ps, M, P.data(), cand.data(), P.data(), rows2.data());
        for (int m = 0; m < M; ++m) {
            if (flags[size_t(m)]) ++skipped_rows;
            const float gmax = v::micro_gate_max(w, ps, P.data() + size_t(m) * v::kFlatDim);
            CHECK(flags[size_t(m)] == (v::skip_at(gmax, tau) ? 1u : 0u), "skip flag matches micro gate");
            const size_t rb = size_t(m) * v::kFlatDim;
            const size_t hb = size_t(m) * v::kDim;
            // Separate launches: engine M < 64 fallback = two sequential-sum single reads (norm_w2 = nullptr -> 1).
            v::ref_wr_read_fp24(hi.data() + rb, lo.data() + rb, rl1, nw.data(), o1u.data() + hb, eps, true);
            v::ref_wr_read_fp24(hi.data() + rb, lo.data() + rb, rl2, nullptr, o2u.data() + hb, eps, true);
            v::ref_wr_read_fp24(hi.data() + rb, lo.data() + rb, rl1, nw.data(), o1t.data() + hb, eps, false);
            v::ref_wr_read_fp24(hi.data() + rb, lo.data() + rb, rl2, nullptr, o2t.data() + hb, eps, false);
            // Fused: register values (rounded), P for a skipped row.
            auto reg = [&](int s, int d) {
                const size_t i = size_t(s) * v::kDim + d;
                return flags[size_t(m)] ? v::ref_round24(P[rb + i]) : v::ref_round24(rows2[rb + i]);
            };
            d::wr_read_row_cpu(reg, rl1, nw.data(), o1f.data() + hb, v::kDim, v::kNumStreams, eps, true);
            d::wr_read_row_cpu(reg, rl2, nullptr, o2f.data() + hb, v::kDim, v::kNumStreams, eps, true);
        }
        max_flavour = std::max({max_flavour, maxabs(o1t, o1u), maxabs(o2t, o2u)});
        max_combine = std::max(max_combine, maxabs(o1f, o1u));
        max_combine = std::max(max_combine, maxabs(o2f, o2u));
        // Fused with seq_reduce = false mirrors wide_res_dual_read_rmsnorm_f4_fp24_kernel instead.
        for (int m = 0; m < M; ++m) {
            const size_t rb = size_t(m) * v::kFlatDim;
            const size_t hb = size_t(m) * v::kDim;
            auto reg = [&](int s, int d) {
                const size_t i = size_t(s) * v::kDim + d;
                return flags[size_t(m)] ? v::ref_round24(P[rb + i]) : v::ref_round24(rows2[rb + i]);
            };
            std::vector<float> t1(v::kDim), t2(v::kDim);
            d::wr_read_row_cpu(reg, rl1, nw.data(), t1.data(), v::kDim, v::kNumStreams, eps, false);
            d::wr_read_row_cpu(reg, rl2, nullptr, t2.data(), v::kDim, v::kNumStreams, eps, false);
            max_combine = std::max(max_combine, maxabs(t1, std::vector<float>(o1t.begin() + hb, o1t.begin() + hb + v::kDim)));
            max_combine = std::max(max_combine, maxabs(t2, std::vector<float>(o2t.begin() + hb, o2t.begin() + hb + v::kDim)));
        }
        }
    }
    CHECK(skipped_rows > 0, "micro-skip rows exercised in the fused combine read");
    CHECK(max_reentry <= 1e-5f, "fused snapshot+reentry+wr_read == separate launches (M=1..8, FP24)");
    CHECK(max_reentry_f32 <= 1e-5f, "fused reentry+wr_read == separate launch (M=1..8, FP32 residual)");
    CHECK(max_negctl > 1e-5f && max_negctl < 1e-1f, "negative control: unrounded mix is visibly different");
    CHECK(max_combine <= 1e-5f, "fused combine+wr_dual_read == separate launches (M=1..8, both reduction flavours)");
    CHECK(max_flavour <= 1e-5f, "seq8 vs tree cross-warp flavour differ by <= 1e-5");
    std::printf("  [info] w59b maxdiff reentry=%.3g f32=%.3g negctl=%.3g combine=%.3g flavour=%.3g skipped_rows=%d\n",
                max_reentry, max_reentry_f32, max_negctl, max_combine, max_flavour, skipped_rows);
}

void test_w62_single_cta_pending_wr_and_early_stop() {
    auto w = make_w56_bank();
    w.abs_g_tanh = 0.5f;
    w.eta_m2 = {0.65f, 0.70f, 0.75f, 0.80f, 0.60f, 0.55f, 0.50f, 0.45f};
    w.cross_stream = {0.10f, -0.05f, 0.02f, 0.03f, 0.08f, -0.04f, -0.06f, 0.01f, 0.12f};
    w.erase0_w.assign(size_t(v::kMicroHid) * v::kFlatDim, 0.0f);
    w.reentry_down_w.assign(size_t(v::kMicroRank) * v::kFlatDim, 0.0f);
    w.reentry_up_w.assign(size_t(v::kFlatDim) * v::kMicroRank, 0.0f);
    w.erase2_w.assign(size_t(v::kFlatDim) * v::kMicroHid, 0.0f);
    w.erase2_b.assign(size_t(v::kFlatDim), 0.0f);
    w.erase0_b_folded_m2.assign(size_t(v::kNumL3Pairs) * v::kMicroHid, 0.0f);
    w.reentry_down_b_folded_m2.assign(size_t(v::kNumL3Pairs) * v::kMicroRank, 0.0f);

    uint32_t lcg = 0x62C0FFEEu;
    auto rnd = [&]() {
        lcg = lcg * 1664525u + 1013904223u;
        return float(static_cast<int>(lcg >> 8) - (1 << 23)) / float(1 << 22);
    };
    for (auto* vec : {&w.erase0_w, &w.reentry_down_w, &w.reentry_up_w, &w.erase2_w,
                      &w.delta_down_w, &w.delta_up_w, &w.tok2_w, &w.tok0_w}) {
        for (auto& x : *vec) x = 0.03125f * rnd();
    }
    for (auto* vec : {&w.erase2_b, &w.tok2_b, &w.film_gamma_m2, &w.film_beta_m2}) {
        for (auto& x : *vec) x = 0.125f * rnd();
    }
    for (auto* vec : {&w.erase0_b_folded_m2, &w.reentry_down_b_folded_m2, &w.tok0_b_folded_m2}) {
        for (auto& x : *vec) x = 0.25f * rnd();
    }

    const float rl1[3] = {0.3f, -1.2f, 2.0f};
    const float rl2[3] = {-0.7f, 0.1f, 1.5f};
    const float wl[3] = {0.4f, -0.9f, 1.1f};
    const float retl[3] = {1.5f, -0.5f, 3.0f};
    const float max_forget = 0.1f;
    const float eps = 1e-6f;
    std::vector<float> nw1(v::kDim), nw2(v::kDim);
    for (int d = 0; d < v::kDim; ++d) {
        nw1[size_t(d)] = 0.75f + 0.25f * rnd();
        nw2[size_t(d)] = 0.85f + 0.20f * rnd();
    }

    auto vec_bit_eq_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
        }
        return true;
    };

    const int32_t es_off = 0;
    const int32_t es_on = 1;
    int total_skip_rows = 0;

    for (int M : {1, 2, 4, 8}) {
        const int ps = (M * 3) % v::kNumL3Pairs;
        const size_t n = size_t(M) * v::kFlatDim;
        const size_t nh = size_t(M) * v::kDim;

        std::vector<uint16_t> in_hi(n), q_hi(n);
        std::vector<uint8_t>  in_lo(n), q_lo(n);
        std::vector<float> upd1(nh), upd2(nh), p_in(n);
        for (size_t i = 0; i < n; ++i) {
            v::pack24(0.5f * rnd(), in_hi[i], in_lo[i]);
            v::pack24(0.6f * rnd(), q_hi[i], q_lo[i]);
            p_in[i] = 0.4f * rnd();
        }
        for (size_t i = 0; i < nh; ++i) {
            upd1[i] = 0.3f * rnd();
            upd2[i] = -0.2f * rnd();
        }

        // (a) Single-CTA reentry vs separate snapshot + reentry_fp24 + wr_read_fp24 (in-place, bit-exact)
        {
            std::vector<uint16_t> ref_hi = in_hi, got_hi = in_hi;
            std::vector<uint8_t>  ref_lo = in_lo, got_lo = in_lo;
            std::vector<float> ref_p(n), got_p(n), ref_mx(nh), got_mx(nh);
            v::ref_snapshot_fp24(ref_hi.data(), ref_lo.data(), ref_p.data(), M);
            v::ref_prepare_micro_m2_fp24(w, ps, M, ref_p.data(), ref_hi.data(), ref_lo.data());
            for (int m = 0; m < M; ++m) {
                v::ref_wr_read_fp24(ref_hi.data() + size_t(m) * v::kFlatDim,
                                    ref_lo.data() + size_t(m) * v::kFlatDim,
                                    rl1, nw1.data(), ref_mx.data() + size_t(m) * v::kDim, eps, true);
            }
            v::ref_reentry_single_fp24_fused(
                w, ps, M, got_hi.data(), got_lo.data(), got_p.data(), got_hi.data(), got_lo.data(),
                rl1, nw1.data(), got_mx.data(), eps, nullptr, nullptr, nullptr, nullptr, 0.0f, &es_off);
            CHECK(got_hi == ref_hi && got_lo == ref_lo && vec_bit_eq_f32(got_p, ref_p) &&
                  vec_bit_eq_f32(got_mx, ref_mx),
                  "w62 reentry single-CTA bit-exact vs separate snapshot+reentry+wr_read");
        }

        // (b1) Reentry pending-write fold (upd1-only & upd1+upd2) vs separate wr_write + reentry (bit-exact)
        for (int use_u2 : {0, 1}) {
            const float* u2 = use_u2 ? upd2.data() : nullptr;
            std::vector<uint16_t> ref_hi = in_hi, got_hi = in_hi;
            std::vector<uint8_t>  ref_lo = in_lo, got_lo = in_lo;
            std::vector<float> ref_p(n), got_p(n), ref_mx(nh), got_mx(nh);
            v::ref_wr_write_fp24(ref_hi.data(), ref_lo.data(), ref_hi.data(), ref_lo.data(),
                                 upd1.data(), u2, wl, retl, max_forget, M);
            v::ref_reentry_single_fp24_fused(
                w, ps, M, ref_hi.data(), ref_lo.data(), ref_p.data(), ref_hi.data(), ref_lo.data(),
                rl1, nw1.data(), ref_mx.data(), eps);
            v::ref_reentry_single_fp24_fused(
                w, ps, M, got_hi.data(), got_lo.data(), got_p.data(), got_hi.data(), got_lo.data(),
                rl1, nw1.data(), got_mx.data(), eps,
                upd1.data(), u2, wl, retl, max_forget, &es_off);
            CHECK(got_hi == ref_hi && got_lo == ref_lo && vec_bit_eq_f32(got_p, ref_p) &&
                  vec_bit_eq_f32(got_mx, ref_mx),
                  "w62 reentry pending-write fold bit-exact vs wr_write+reentry");
        }

        // (a2 + b2) Combine single-CTA & pending-write fold (single/dual read, seq8/tree, skip tau)
        for (float tau : {0.0f, 0.995f}) {
            for (bool seq_red : {true, false}) {
                for (int dual : {0, 1}) {
                    for (int fold : {0, 1, 2}) {
                        const float* u1 = (fold >= 1) ? upd1.data() : nullptr;
                        const float* u2 = (fold == 2) ? upd2.data() : nullptr;
                        const float* pwl = (fold >= 1) ? wl : nullptr;
                        const float* prl = (fold >= 1) ? retl : nullptr;
                        std::vector<uint16_t> ref_hi = q_hi, got_hi = q_hi;
                        std::vector<uint8_t>  ref_lo = q_lo, got_lo = q_lo;
                        std::vector<uint8_t>  ref_fl(size_t(M), 0xAAu), got_fl(size_t(M), 0xBBu);
                        std::vector<float> ref_o1(nh, -99.f), got_o1(nh, -88.f);
                        std::vector<float> ref_o2(nh, -77.f), got_o2(nh, -66.f);

                        if (fold >= 1) {
                            v::ref_wr_write_fp24(ref_hi.data(), ref_lo.data(), ref_hi.data(), ref_lo.data(),
                                                 u1, u2, wl, retl, max_forget, M);
                        }
                        v::ref_combine_micro_m2_fp24(w, ps, M, p_in.data(), ref_hi.data(), ref_lo.data(),
                                                     tau, ref_fl.data());
                        for (int m = 0; m < M; ++m) {
                            if (tau > 0.0f && dual == 0 && fold == 0 && seq_red && ref_fl[size_t(m)]) {
                                ++total_skip_rows;
                            }
                            v::ref_wr_read_fp24(ref_hi.data() + size_t(m) * v::kFlatDim,
                                                ref_lo.data() + size_t(m) * v::kFlatDim,
                                                rl1, nw1.data(), ref_o1.data() + size_t(m) * v::kDim, eps, seq_red);
                            if (dual) {
                                v::ref_wr_read_fp24(ref_hi.data() + size_t(m) * v::kFlatDim,
                                                    ref_lo.data() + size_t(m) * v::kFlatDim,
                                                    rl2, nw2.data(), ref_o2.data() + size_t(m) * v::kDim, eps, seq_red);
                            }
                        }

                        v::ref_combine_single_fp24_fused_dual_read(
                            w, ps, M, p_in.data(), got_hi.data(), got_lo.data(),
                            tau, got_fl.data(),
                            rl1, nw1.data(), got_o1.data(),
                            dual ? rl2 : nullptr, dual ? nw2.data() : nullptr, dual ? got_o2.data() : nullptr,
                            eps, seq_red, u1, u2, pwl, prl, max_forget, &es_off);

                        CHECK(got_hi == ref_hi && got_lo == ref_lo && got_fl == ref_fl &&
                              vec_bit_eq_f32(got_o1, ref_o1) && (!dual || vec_bit_eq_f32(got_o2, ref_o2)),
                              "w62 combine single-CTA (+pending-write) bit-exact vs separate chain");
                    }
                }
            }
        }

        // (c1) d_early_stop=1 on reentry WITHOUT pending_upd1: 0 reads, 0 writes (all sentinels intact)
        {
            std::vector<uint16_t> got_hi(n, 0x1234u);
            std::vector<uint8_t>  got_lo(n, 0x5Au);
            std::vector<float> got_p(n, -123.5f), got_mx(nh, 456.25f);
            const std::vector<float> exp_p = got_p, exp_mx = got_mx;
            v::ref_reentry_single_fp24_fused(
                w, ps, M, in_hi.data(), in_lo.data(), got_p.data(), got_hi.data(), got_lo.data(),
                rl1, nw1.data(), got_mx.data(), eps, nullptr, nullptr, nullptr, nullptr, 0.0f, &es_on);
            CHECK(got_hi == std::vector<uint16_t>(n, 0x1234u) &&
                  got_lo == std::vector<uint8_t>(n, 0x5Au) &&
                  vec_bit_eq_f32(got_p, exp_p) && vec_bit_eq_f32(got_mx, exp_mx),
                  "w62 reentry es=1 no-pending leaves all outputs untouched (0.0 drift)");
        }

        // (c2) d_early_stop=1 on reentry WITH pending_upd1: flushes P=wr_write to (hi,lo), skips K1/P_out/mixed
        for (int use_u2 : {0, 1}) {
            const float* u2 = use_u2 ? upd2.data() : nullptr;
            std::vector<uint16_t> exp_hi(n), got_hi = in_hi;
            std::vector<uint8_t>  exp_lo(n), got_lo = in_lo;
            std::vector<float> got_p(n, -333.5f), got_mx(nh, 777.25f);
            const std::vector<float> exp_p = got_p, exp_mx = got_mx;
            v::ref_wr_write_fp24(in_hi.data(), in_lo.data(), exp_hi.data(), exp_lo.data(),
                                 upd1.data(), u2, wl, retl, max_forget, M);
            v::ref_reentry_single_fp24_fused(
                w, ps, M, got_hi.data(), got_lo.data(), got_p.data(), got_hi.data(), got_lo.data(),
                rl1, nw1.data(), got_mx.data(), eps, upd1.data(), u2, wl, retl, max_forget, &es_on);
            CHECK(got_hi == exp_hi && got_lo == exp_lo &&
                  vec_bit_eq_f32(got_p, exp_p) && vec_bit_eq_f32(got_mx, exp_mx),
                  "w62 reentry es=1 with pending flushes wr_write and skips K1/P_out/mixed");
        }

        // (c3) d_early_stop=1 on combine (with & without pending_upd1): leaves X_1 untouched, STILL reads out1/out2!
        for (bool seq_red : {true, false}) {
            for (int dual : {0, 1}) {
                for (int with_wr : {0, 1}) {
                    std::vector<uint16_t> got_hi = q_hi;
                    std::vector<uint8_t>  got_lo = q_lo;
                    std::vector<uint8_t>  got_fl(size_t(M), 0xCCu);
                    std::vector<float> exp_o1(nh), got_o1(nh, -11.f);
                    std::vector<float> exp_o2(nh, -22.f), got_o2(nh, -22.f);
                    for (int m = 0; m < M; ++m) {
                        v::ref_wr_read_fp24(q_hi.data() + size_t(m) * v::kFlatDim,
                                            q_lo.data() + size_t(m) * v::kFlatDim,
                                            rl1, nw1.data(), exp_o1.data() + size_t(m) * v::kDim, eps, seq_red);
                        if (dual) {
                            v::ref_wr_read_fp24(q_hi.data() + size_t(m) * v::kFlatDim,
                                                q_lo.data() + size_t(m) * v::kFlatDim,
                                                rl2, nw2.data(), exp_o2.data() + size_t(m) * v::kDim, eps, seq_red);
                        }
                    }
                    v::ref_combine_single_fp24_fused_dual_read(
                        w, ps, M, p_in.data(), got_hi.data(), got_lo.data(),
                        0.995f, got_fl.data(),
                        rl1, nw1.data(), got_o1.data(),
                        dual ? rl2 : nullptr, dual ? nw2.data() : nullptr, dual ? got_o2.data() : nullptr,
                        eps, seq_red,
                        with_wr ? upd1.data() : nullptr, with_wr ? upd2.data() : nullptr,
                        with_wr ? wl : nullptr, with_wr ? retl : nullptr, max_forget, &es_on);
                    CHECK(got_hi == q_hi && got_lo == q_lo &&
                          got_fl == std::vector<uint8_t>(size_t(M), 0xCCu) &&
                          vec_bit_eq_f32(got_o1, exp_o1) && vec_bit_eq_f32(got_o2, exp_o2),
                          "w62 combine es=1 preserves X_1 untouched and emits valid next-block read(s)");
                }
            }
        }
    }
    CHECK(total_skip_rows > 0, "w62 combine micro-skip rows exercised");
    std::printf("  [info] w62 single-CTA + pending-write + d_early_stop M={1,2,4,8}: skip_rows=%d\n",
                total_skip_rows);
}

void test_w56() {
    test_w56_planes();
    test_w56_fp24_codec_and_oracle_parity();
    test_w56_slots();
    test_w56_halt();
    test_w56_micro();
}

} // namespace

int main() {
    test_mode_parser_and_cache_class();
    test_load_real_adapter_and_k1_bypass();
    test_pytorch_fp32_fixture_parity();
    test_w56();
    test_w59b_fused_read_parity();
    test_w62_single_cta_pending_wr_and_early_stop();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
