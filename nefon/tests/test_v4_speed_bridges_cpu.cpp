#include "nemochonk_v4_speed_bridges.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace v = hf::nemochonk::v4_speed;

int checks = 0;
#define CHECK(expr)                                                         \
    do {                                                                    \
        ++checks;                                                          \
        if (!(expr)) {                                                      \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);   \
            std::exit(1);                                                  \
        }                                                                   \
    } while (false)

struct Tensor {
    std::string name;
    int rows;
    int cols = 0; // Zero means rank one.
    float value = 0.f;

    size_t size() const { return size_t(rows) * size_t(cols == 0 ? 1 : cols); }
};

    constexpr int dim = 3072;
    constexpr int latent = 768;
    constexpr int experts = 512;
    constexpr int vocab = 16384;
    constexpr size_t gate_aligned = 64 * (dim + 4);

std::vector<Tensor> gate_tensors() {
    return {
        {"pre_block2_gate.fc1.weight", 64, dim + 4},
        {"pre_block2_gate.fc1.bias", 64},
        {"pre_block2_gate.fc2.weight", 1, 64},
        {"pre_block2_gate.fc2.bias", 1},
        {"pre_block2_gate.slot_calib_bias", 1},
    };
}

std::vector<Tensor> lc_tensors() {
    std::vector<Tensor> tensors;
    for (int pair = 0; pair < 8; ++pair) {
        const auto prefix = "lc_dmoe.blocks." + std::to_string(pair) + ".";
        tensors.insert(tensors.end(), {
            {prefix + "norm_dz.weight", latent, 0, 1.f},
            {prefix + "norm_z2.weight", latent, 0, 1.f},
            {prefix + "norm_r.weight", experts, 0, 1.f},
            {prefix + "w_dz.weight", 80, latent, 0.125f},
            {prefix + "w_z2.weight", 80, latent, -0.5f},
            {prefix + "w_r.weight", 80, experts, 0.25f},
            {prefix + "w_out.weight", latent, 80, 0.5f},
            {prefix + "alpha", latent},
        });
    }
    return tensors;
}

std::vector<Tensor> cd_tensors() {
    return {
        {"cd_dab.A_cd.weight", 64, dim, 0.5f},
        {"cd_dab.B_cd.weight", dim, 64},
        {"cd_dab.gamma_cd", dim, 0, 1.f},
        {"cd_dab.beta_cd", dim},
        {"cd_dab.V_cd.weight", 16, dim, 0.25f},
        {"cd_dab.U_cd.weight", vocab, 16},
    };
}

// Independent wire writer. Serialized BF16 fixture values are exactly representable.
using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

template<class Sample>
File fixture(std::string_view schema, std::string_view dtype, std::string_view config,
             const std::vector<Tensor>& tensors, Sample sample) {
    File file(std::tmpfile(), &std::fclose);
    CHECK(file);
    const size_t width = dtype == "F32" ? 4 : 2;
    const auto type = dtype == "F32" ? "float32" : dtype == "F16" ? "float16" : "bfloat16";
    size_t elements = 0;
    for (const auto& t : tensors) elements += t.size();
    std::string header = "{\"__metadata__\":{\"schema_version\":\"" + std::string(schema)
        + "\",\"dtype\":\"" + type + "\",\"param_count\":\"" + std::to_string(elements)
        + "\",\"config_json\":\"" + std::string(config) + "\"}";
    size_t offset = 0;
    std::vector<uint8_t> payload(elements * width);
    for (size_t t = 0; t < tensors.size(); ++t) {
        const auto& tensor = tensors[t];
        const size_t end = offset + tensor.size() * width;
        header += ",\"" + tensor.name + "\":{\"dtype\":\"" + std::string(dtype)
            + "\",\"shape\":[" + std::to_string(tensor.rows);
        if (tensor.cols) header += "," + std::to_string(tensor.cols);
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";

        for (size_t i = 0; i < tensor.size(); ++i) {
            const uint32_t bits = sample(t, i, tensor.value);
            for (size_t b = 0; b < width; ++b) payload[offset++] = uint8_t(bits >> (8 * b));
        }
    }
    header += '}';
    while (header.size() % 8) header += ' ';
    std::array<uint8_t, 8> length{};
    for (size_t b = 0; b < length.size(); ++b) length[b] = uint8_t(uint64_t(header.size()) >> (8 * b));
    CHECK(std::fwrite(length.data(), 1, length.size(), file.get()) == length.size());
    CHECK(std::fwrite(header.data(), 1, header.size(), file.get()) == header.size());
    CHECK(std::fwrite(payload.data(), 1, payload.size(), file.get()) == payload.size());
    std::rewind(file.get());
    return file;
}

uint32_t exact_bf16(size_t, size_t, float value) {
    return std::bit_cast<uint32_t>(value) >> 16;
}

std::vector<uint16_t> read(File file, v::Kind kind) {
    std::vector<uint16_t> blob;
    std::string error;
    if (!v::load(file.get(), kind, blob, &error)) {
        std::fprintf(stderr, "Expected fixture to load: %s\n", error.c_str());
        std::exit(1);
    }
    ++checks;
    return blob;
}

void rejects(File file, v::Kind kind) {
    std::vector<uint16_t> blob;
    std::string error;
    CHECK(!v::load(file.get(), kind, blob, &error));
    CHECK(!error.empty());
}

constexpr std::string_view gate_schema = "v4_pre_block2_gate_v1";
constexpr std::string_view lc_schema = "v4_lc_dmoe_v1";
constexpr std::string_view cd_schema = "v4_cd_dab_v1";
constexpr std::string_view lc_config = R"({\"max_novel_experts\":0})";

void test_loader() {
    for (auto dtype : {"BF16", "F16", "F32"}) {
        const std::string_view type = dtype;
        const uint32_t one = type == "BF16" ? 0x3f80 : type == "F16" ? 0x3c00 : 0x3f800000;
        const uint32_t subnormal_reference = type == "F16" ? 1 :
            (type == "BF16" ? 0x3380 : 0x33800000);
        const uint32_t nan = type == "BF16" ? 0x7fc0 : type == "F16" ? 0x7e00 : 0x7fc00000;
        const uint32_t inf = type == "BF16" ? 0x7f80 : type == "F16" ? 0x7c00 : 0x7f800000;
        auto file = fixture(gate_schema, type, "{}", gate_tensors(), [=](size_t t, size_t i, float) {
            return t == 0 && i == 0 ? one : t == 0 && i == 1 ? subnormal_reference : 0u;
        });
        auto w = read(std::move(file), v::Kind::Gate);
        CHECK(w.size() == gate_aligned + 64 + 64 + 2);
        CHECK(v::fp32(w[0]) == 1.f);
        CHECK(v::fp32(w[1]) == 0x1p-24f);

        for (auto invalid : {nan, inf}) {
            rejects(fixture(gate_schema, type, "{}", gate_tensors(), [=](size_t t, size_t i, float) {
                return t == 4 && i == 0 ? invalid : 0u;
            }), v::Kind::Gate);
        }
    }
    rejects(fixture("v4_pre_block2_gate_v0", "BF16", "{}", gate_tensors(), exact_bf16), v::Kind::Gate);
    auto malformed = gate_tensors();
    std::swap(malformed[0].rows, malformed[0].cols);
    rejects(fixture(gate_schema, "BF16", "{}", malformed, exact_bf16), v::Kind::Gate);
    rejects(fixture(lc_schema, "BF16", R"({\"max_novel_experts\":1})", lc_tensors(), exact_bf16), v::Kind::LC);
}

void test_activation_and_sqnr() {
    for (float x : {-100.f, -7.f, -0.f, 0.125f, 0.5f, 7.f, 56.f, 100.f}) {
        const double t = std::max(0., 7. * std::tanh(double(x) / 7.));
        CHECK(std::abs(v::clamped_relu2_limit(x) - t * t) < 1e-5);
    }

    auto sample = [](size_t i) { return float(int(i * 7919 % 10007) - 5003) / 8111.f; };
    auto w = read(fixture(gate_schema, "F32", "{}", gate_tensors(), [&](size_t t, size_t i, float) {
        return t == 0 ? std::bit_cast<uint32_t>(sample(i)) : 0u;
    }), v::Kind::Gate);
    double signal = 0., noise = 0.;
    for (size_t i = 0; i < gate_aligned; ++i) {
        const double exact = sample(i);
        const double err = v::fp32(w[i]) - exact;
        signal += exact * exact;
        noise += err * err;
    }
    const double sqnr = 10. * std::log10(signal / noise);
    std::printf("F32 -> BF16 gate matrix SQNR %.3f dB\n", sqnr);
    CHECK(sqnr >= 50. && std::isfinite(sqnr));
}

void test_step_zero() {
    auto lc = read(fixture(lc_schema, "BF16", lc_config, lc_tensors(), exact_bf16), v::Kind::LC);
    auto cd = read(fixture(cd_schema, "BF16", R"({\"enable_dh_delta\":true})", cd_tensors(), exact_bf16),
                   v::Kind::CD);
    std::array<float, latent> z1{}, z2{}, keep{}, out{};
    std::array<float, experts> r1{}, r2{};
    z2.fill(0.5f);
    r2.fill(0.25f);
    for (int i = 0; i < latent; ++i) keep[i] = float(i - 381) / 512.f;
    keep.back() = -0.f;

    for (int pair = 0; pair < 8; ++pair) {
        out.fill(1.f);
        v::lc_cpu(lc.data(), pair, z1.data(), z2.data(), r1.data(), r2.data(), keep.data(), out.data());
        CHECK(std::memcmp(out.data(), keep.data(), sizeof(out)) == 0);
    }

    std::array<float, dim> base{}, ghost{}, draft{};
    std::vector<float> logits(vocab, -1.f);
    for (int i = 0; i < dim; ++i) base[i] = float(i - 1535) / 2048.f;
    base.back() = -0.f;
    ghost.fill(1.f);
    v::cd_cpu(cd.data(), base.data(), ghost.data(), draft.data());
    CHECK(std::memcmp(base.data(), draft.data(), sizeof(base)) == 0);
    // Wave-64 P0 #1: inline-2x1 base == nullptr step-0 exact identity (preserves -0.0f).
    std::array<float, dim> inline_v4 = base;
    draft.fill(1.f);
    v::cd_cpu(cd.data(), nullptr, inline_v4.data(), draft.data());
    CHECK(std::memcmp(inline_v4.data(), draft.data(), sizeof(inline_v4)) == 0);
    v::dh_cpu(cd.data(), ghost.data(), logits.data());
    CHECK(std::all_of(logits.begin(), logits.end(), [](float x) {
        return std::bit_cast<uint32_t>(x) == 0u;
    }));
    std::puts("Step-0 LCDMoE and CDDAB max absolute error 0.000000");
}

void test_nonzero_bridges() {
    auto gate_file = fixture(gate_schema, "BF16", "{}", gate_tensors(), [](size_t t, size_t, float) {
        return t == 4 ? 0x3f80u : 0u;
    });
    // Activate the last hidden unit and last channel of the last LC block.
    // These values exercise all three normalized projections and pair addressing.
    auto lc_file = fixture(lc_schema, "BF16", lc_config, lc_tensors(), [](size_t t, size_t i, float val) {
        const size_t field = t % 8;
        if (field < 3) return exact_bf16(t, i, val);
        if (t / 8 != 7) return 0u;
        if (field == 3 && i == size_t(80 * latent - 1)) return 0x3e80u;
        if (field == 4 && i == size_t(80 * latent - 1)) return 0x3f00u;
        if (field == 5 && i == size_t(80 * experts - 1)) return 0x3e80u;
        if (field == 6 && i == size_t(latent * 80 - 1)) return 0x3f00u;
        if (field == 7 && i == size_t(latent - 1)) return 0x3e00u;
        return 0u;
    });
    const std::array<size_t, 6> lengths{64*dim, dim*64, dim, dim, 16*dim, vocab*16};
    const std::array<uint32_t, 6> values{0x3f00u, 0x3e80u, 0x3f00u, 0xbe00u, 0x3f00u, 0x3e80u};
    auto cd_file = fixture(cd_schema, "BF16", R"({\"enable_dh_delta\":true})", cd_tensors(),
                           [&](size_t t, size_t i, float) {
        return i == lengths[t] - 1 ? values[t] : 0u;
    });
    std::vector<uint16_t> blob;
    std::string err;
    CHECK(v::load_blob(gate_file.get(), lc_file.get(), cd_file.get(), blob, &err));
    CHECK(blob.size() * sizeof(uint16_t) == (196994 + 8 * 228096 + 710656) * 2);
    CHECK(v::lc_offset == 196994 && v::cd_offset == 196994 + 8 * 228096);
    CHECK(v::fp32(blob[v::lc_offset - 1]) == 1.f);
    CHECK(v::fp32(blob[v::lc_offset]) == 1.f);
    CHECK(v::fp32(blob[v::cd_offset - 1]) == 0.125f);
    CHECK(v::fp32(blob[v::cd_offset]) == 0.f && v::fp32(blob.back()) == 0.25f);
    const uint16_t* lc = blob.data() + v::lc_offset;
    const uint16_t* cd = blob.data() + v::cd_offset;
    std::array<float, latent> z1{}, z2{}, keep{}, out{};
    std::array<float, experts> r1{}, r2{};
    z1.fill(0.25f);
    z2.fill(0.5f);
    r2.fill(0.125f);
    keep.fill(0.125f);
    auto rms = [](double x) { return x / std::sqrt(x*x + 1e-6); };
    const double pre = 0.25 * rms(0.25) + 0.5 * rms(0.5) + 0.25 * rms(0.125);
    const double clamped = 7. * std::tanh(pre / 7.);
    const double expected = 0.125 + 0.125 * 0.5 * clamped * clamped;
    v::lc_cpu(lc, 7, z1.data(), z2.data(), r1.data(), r2.data(), keep.data(), out.data());
    CHECK(std::abs(out.back() - expected) < 1e-6);
    CHECK(std::equal(keep.begin(), keep.end() - 1, out.begin()));
    v::lc_cpu(lc, 6, z1.data(), z2.data(), r1.data(), r2.data(), keep.data(), out.data());
    CHECK(out == keep);

    // Wave-66 Track C: self-contained lc_batch_cpu contract over mixed active/inactive rows
    // with garbage (NaN / -999) initial out; inactive rows must copy keep verbatim (incl. -0.0f)
    // and never touch z1/z2/r1/r2.
    {
        constexpr int M = 4;
        std::vector<float> z1b(M * latent, 0.f), z2b(M * latent, 0.f), keepb(M * latent, 0.f);
        std::vector<float> r1b(M * experts, 0.f), r2b(M * experts, 0.f);
        std::vector<float> outb(M * latent, std::numeric_limits<float>::quiet_NaN());
        for (int row = 0; row < M; ++row) {
            std::copy_n(z1.data(), latent, z1b.data() + size_t(row) * latent);
            std::copy_n(z2.data(), latent, z2b.data() + size_t(row) * latent);
            std::copy_n(r1.data(), experts, r1b.data() + size_t(row) * experts);
            std::copy_n(r2.data(), experts, r2b.data() + size_t(row) * experts);
            for (int i = 0; i < latent; ++i) {
                keepb[size_t(row) * latent + i] = 0.125f + float(row) * 0.25f;
            }
            keepb[size_t(row) * latent] = -0.0f;
        }
        const std::array<uint8_t, M> mix_mask{0u, 1u, 0u, 1u};
        v::lc_batch_cpu(lc, M, 7, mix_mask.data(), z1b.data(), z2b.data(), r1b.data(), r2b.data(),
                        keepb.data(), outb.data());
        for (int row = 0; row < M; ++row) {
            const size_t off = size_t(row) * latent;
            if (mix_mask[row] == 0u) {
                CHECK(std::memcmp(outb.data() + off, keepb.data() + off, latent * sizeof(float)) == 0);
            } else {
                const double exp_row = (0.125 + double(row) * 0.25) + 0.125 * 0.5 * clamped * clamped;
                CHECK(std::abs(outb[off + latent - 1] - exp_row) < 1e-6);
                CHECK(std::memcmp(outb.data() + off, keepb.data() + off,
                                  (latent - 1) * sizeof(float)) == 0);
            }
        }
        // All-inactive batch with null z1/z2/r1/r2 and garbage out.
        std::fill(outb.begin(), outb.end(), -999.f);
        const std::array<uint8_t, M> zero_mask{0u, 0u, 0u, 0u};
        v::lc_batch_cpu(lc, M, 7, zero_mask.data(), nullptr, nullptr, nullptr, nullptr,
                        keepb.data(), outb.data());
        CHECK(std::memcmp(outb.data(), keepb.data(), keepb.size() * sizeof(float)) == 0);
        // mask==nullptr executes every row.
        std::fill(outb.begin(), outb.end(), -999.f);
        v::lc_batch_cpu(lc, M, 7, nullptr, z1b.data(), z2b.data(), r1b.data(), r2b.data(),
                        keepb.data(), outb.data());
        for (int row = 0; row < M; ++row) {
            const size_t off = size_t(row) * latent;
            const double exp_row = (0.125 + double(row) * 0.25) + 0.125 * 0.5 * clamped * clamped;
            CHECK(std::abs(outb[off + latent - 1] - exp_row) < 1e-6);
        }
    }

    std::array<float, dim> base{}, ghost{}, draft{};
    base.fill(0.25f);
    ghost.fill(0.5f);
    CHECK(v::gate_cpu(blob.data(), base.data(), nullptr, 0.7f));
    v::cd_cpu(cd, base.data(), ghost.data(), draft.data());
    const double activation = 0.5 * rms(0.25);
    const double si = activation / (1. + std::exp(-activation));
    CHECK(std::abs(draft.back() - (0.25 + 0.5 * 0.25 * si - 0.125 * 0.25)) < 1e-6);
    CHECK(std::equal(base.begin(), base.end() - 1, draft.begin()));
    // Wave-64 P0 #1: inline-2x1 base == nullptr nonzero CD-DAB math check:
    //   x = RMSNorm(v4) -> mid = SiLU(A_cd(x)) -> y = B_cd(mid) -> d = gamma*y + beta*v4 -> out = v4 + d.
    std::array<float, dim> draft_inline{};
    v::cd_cpu(cd, nullptr, ghost.data(), draft_inline.data());
    const double act_in = 0.5 * rms(0.5);
    const double si_in = act_in / (1. + std::exp(-act_in));
    CHECK(std::abs(draft_inline.back() - (0.5 + 0.5 * 0.25 * si_in - 0.125 * 0.5)) < 1e-6);
    CHECK(std::equal(ghost.begin(), ghost.end() - 1, draft_inline.begin()));
    std::vector<float> logits(vocab);
    v::dh_cpu(cd, ghost.data(), logits.data());
    CHECK(logits.back() == 0.0625f);
    CHECK(std::all_of(logits.begin(), logits.end() - 1, [](float x) { return x == 0.f; }));
}

void test_gate_and_ghost() {
    auto weights = read(fixture(gate_schema, "BF16", "{}", gate_tensors(), [](size_t t, size_t i, float) {
        if (t == 0 && i < size_t(dim + 4)) return i == 0 || i >= size_t(dim) ? 0x3f80u : 0u;
        return t == 2 && i == 0 ? 0x3f80u : 0u;
    }), v::Kind::Gate);
    std::array<float, dim> h{};
    CHECK(v::gate_cpu(weights.data(), h.data(), nullptr, 0.5f));
    CHECK(!v::gate_cpu(weights.data(), h.data(), nullptr, std::nextafter(0.5f, 1.f)));
    for (int i = 0; i < 4; ++i) {
        std::array<float, 4> scalars{};
        scalars[i] = 4.f;
        CHECK(v::gate_cpu(weights.data(), h.data(), scalars.data(), 0.9f));
    }

    // Exercise the state policy on all five persistent banks. A Ghost row can
    // change the chosen logits, and only the Commit row may advance the state.
    constexpr std::array<int, 5> initial{11, 23, 37, 47, 53};
    auto run = [&](bool active) {
        auto persistent = initial;
        for (v::Row row : {v::Row::Commit, v::Row::Ghost}) {
            if (row == v::Row::Ghost && !active) continue;
            const int delta = row == v::Row::Commit ? 1 : 100;
            if (v::writes_state(row)) {
                for (auto& bank : persistent) bank += delta;
            }
        }
        CHECK(v::selected_logit(active, 1.f, 2.f) == (active ? 2.f : 1.f));
        return persistent;
    };
    constexpr std::array<int, 5> committed{12, 24, 38, 48, 54};
    CHECK(run(false) == committed);
    CHECK(run(true) == committed);
}

std::vector<Tensor> halt_tensors() {
    return {
        {"adapter.halt_head.net.0.bias", v::halt_hidden, 0, 0.f},
        {"adapter.halt_head.net.0.weight", v::halt_hidden, v::halt_dim, 0.f},
        {"adapter.halt_head.net.2.bias", 1, 0, 0.f},
        {"adapter.halt_head.net.2.weight", 1, v::halt_hidden, 0.f},
    };
}

void test_step200_halt_gate_synthetic_and_negative() {
    // 1. Valid synthetic Stage-1.5 checkpoint: exact FP32 math, threshold sweep, all-zero early exit.
    auto make_synth = [](auto sample, std::string_view schema = "trueloop_v4_stage15_halt_v1",
                         std::string_view extra_meta = "") {
        File file(std::tmpfile(), &std::fclose);
        CHECK(file);
        auto ts = halt_tensors();
        std::string header = "{\"__metadata__\":{\"schema_version\":\"" + std::string(schema) + "\"";
        if (!extra_meta.empty()) header += "," + std::string(extra_meta);
        header += "}";
        size_t offset = 0;
        size_t total = 0;
        for (const auto& t : ts) total += t.size();
        std::vector<uint8_t> payload(total * 4);
        for (size_t ti = 0; ti < ts.size(); ++ti) {
            const auto& t = ts[ti];
            const size_t end = offset + t.size() * 4;
            header += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(t.rows);
            if (t.cols) header += "," + std::to_string(t.cols);
            header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
            for (size_t i = 0; i < t.size(); ++i) {
                const uint32_t bits = std::bit_cast<uint32_t>(sample(ti, i));
                for (size_t b = 0; b < 4; ++b) payload[offset++] = uint8_t(bits >> (8 * b));
            }
        }
        header += '}';
        while (header.size() % 8) header += ' ';
        std::array<uint8_t, 8> length{};
        for (size_t b = 0; b < length.size(); ++b) length[b] = uint8_t(uint64_t(header.size()) >> (8 * b));
        CHECK(std::fwrite(length.data(), 1, length.size(), file.get()) == length.size());
        CHECK(std::fwrite(header.data(), 1, header.size(), file.get()) == header.size());
        CHECK(std::fwrite(payload.data(), 1, payload.size(), file.get()) == payload.size());
        std::rewind(file.get());
        return file;
    };

    // Only channel 0 of hidden unit 0 is active (+1.0), b2 = 0.0, w2[0] = 2.0:
    // logit(h0) = 2 * silu(h0).
    auto valid_file = make_synth(
        [](size_t ti, size_t i) -> float {
            if (ti == 1 && i == 0) return 1.0f;  // w0[0, 0]
            if (ti == 3 && i == 0) return 2.0f;  // w2[0]
            return 0.0f;
        },
        "trueloop_v4_stage15_halt_v1",
        R"("halt_threshold":"0.75")");
    std::vector<float> hw;
    float cal_tau = -1.f;
    std::string err;
    CHECK(v::load_step200_halt_head(valid_file.get(), hw, &cal_tau, &err));
    CHECK(hw.size() == size_t(v::halt_size));
    CHECK(std::abs(cal_tau - 0.75f) < 1e-7f);

    std::vector<float> hbatch(size_t(4) * size_t(v::halt_dim), 0.f);
    hbatch[0 * v::halt_dim] = 0.0f;   // silu=0 -> logit=0 -> prob=0.500000
    hbatch[1 * v::halt_dim] = 1.0f;   // silu=0.731059 -> logit=1.462117 -> prob=0.811856
    hbatch[2 * v::halt_dim] = -2.0f;  // silu=-0.238406 -> logit=-0.476812 -> prob=0.383005
    hbatch[3 * v::halt_dim] = 2.0f;   // silu=1.761594 -> logit=3.523188 -> prob=0.971340
    const std::array<double, 4> expected_p{
        0.5,
        1.0 / (1.0 + std::exp(-2.0 * (1.0 / (1.0 + std::exp(-1.0))))),
        1.0 / (1.0 + std::exp(-2.0 * (-2.0 / (1.0 + std::exp(2.0))))),
        1.0 / (1.0 + std::exp(-2.0 * (2.0 / (1.0 + std::exp(-2.0))))),
    };
    std::array<uint8_t, 4> mask{};
    std::array<float, 4> probs{};
    // All-zero early exit when tau <= min(prob)
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.30f, mask.data(), probs.data()) == 0);
    for (int r = 0; r < 4; ++r) {
        CHECK(mask[r] == 0u);
        CHECK(std::abs(double(probs[r]) - expected_p[r]) < 1e-6);
    }
    // Threshold sweep
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.45f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{0u, 0u, 1u, 0u}));
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.60f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{1u, 0u, 1u, 0u}));
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.90f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{1u, 1u, 1u, 0u}));
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 1.0f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{1u, 1u, 1u, 1u}));
    // Exact boundary: prob == tau -> easy (0); nextafter(prob, 1) -> hard (1).
    CHECK(v::halt_gate_cpu(hw.data(), hbatch.data(), 0.5f) == 0u);
    CHECK(v::halt_gate_cpu(hw.data(), hbatch.data(), std::nextafter(0.5f, 1.f)) == 1u);
    // NaN hidden fails open (mask=1, run m=2).
    std::vector<float> hnan(size_t(v::halt_dim), 0.f);
    hnan[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(v::halt_gate_cpu(hw.data(), hnan.data(), 0.0f) == 1u);

    // 2. Negative mutation tests: reject wrong schema, NaN/Inf weights, and detect perturbed weights.
    auto bad_schema = make_synth([](size_t, size_t) { return 0.f; }, "bad_schema_v0");
    CHECK(!v::load_step200_halt_head(bad_schema.get(), hw, nullptr, &err) && !err.empty());
    auto bad_nan = make_synth([](size_t ti, size_t i) {
        return (ti == 0 && i == 0) ? std::numeric_limits<float>::quiet_NaN() : 0.f;
    });
    CHECK(!v::load_step200_halt_head(bad_nan.get(), hw, nullptr, &err) && !err.empty());
    auto bad_inf = make_synth([](size_t ti, size_t i) {
        return (ti == 2 && i == 0) ? std::numeric_limits<float>::infinity() : 0.f;
    });
    CHECK(!v::load_step200_halt_head(bad_inf.get(), hw, nullptr, &err) && !err.empty());
    // Missing halt_head tensors inside valid schema must be rejected.
    {
        auto empty_valid = fixture("trueloop_v4_nested_v1", "F32", "{}", gate_tensors(), exact_bf16);
        CHECK(!v::load_step200_halt_head(empty_valid.get(), hw, nullptr, &err) && !err.empty());
    }
    // Mutating each of w0, b0, w2, b2 changes output probability.
    auto re_valid = make_synth([](size_t ti, size_t i) -> float {
        if (ti == 1 && i == 0) return 1.0f;
        if (ti == 3 && i == 0) return 2.0f;
        return 0.0f;
    });
    CHECK(v::load_step200_halt_head(re_valid.get(), hw, nullptr, &err));
    const float p_base = v::halt_head_prob_cpu(hw.data(), hbatch.data() + v::halt_dim);
    for (int off : {0, v::halt_b0, v::halt_w2, v::halt_b2}) {
        std::vector<float> mut = hw;
        mut[size_t(off)] += 0.25f;
        const float p_mut = v::halt_head_prob_cpu(mut.data(), hbatch.data() + v::halt_dim);
        CHECK(std::abs(p_mut - p_base) > 1e-3f);
    }
}

void test_step200_halt_gate_real_weights() {
    // Test against the real calibrated Stage-1.5 checkpoint when present on disk.
    const char* paths[] = {
        "/mnt/c/AI/nemochonk-lab/outputs/a100_v7pp_20261227/d6_v4_looper_200s/stage15_halt/stage15_halt_adapter.safetensors",
        "C:/AI/nemochonk-lab/outputs/a100_v7pp_20261227/d6_v4_looper_200s/stage15_halt/stage15_halt_adapter.safetensors",
    };
    std::FILE* raw = nullptr;
    for (const char* p : paths) {
        raw = std::fopen(p, "rb");
        if (raw) break;
    }
    if (!raw) {
        std::puts("Real stage15_halt_adapter.safetensors not present; skipping real-weight parity check");
        return;
    }
    File fp(raw, &std::fclose);
    std::vector<float> hw;
    float cal_tau = -1.f;
    std::string err;
    if (!v::load_step200_halt_head(fp.get(), hw, &cal_tau, &err)) {
        std::fprintf(stderr, "Real stage15_halt load failed: %s\n", err.c_str());
        std::exit(1);
    }
    ++checks;
    CHECK(hw.size() == size_t(v::halt_size));
    CHECK(std::abs(cal_tau - 1.0f) < 1e-6f);

    // Exact Python float64 reference probabilities computed from stage15_halt_adapter.safetensors:
    constexpr std::array<float, 4> scales{0.05f, 0.50f, 1.50f, -0.80f};
    constexpr std::array<double, 4> ref_prob{
        0.508688016, 0.573718894, 0.416232639, 0.387672160
    };
    std::vector<float> hbatch(size_t(4) * size_t(v::halt_dim));
    for (int row = 0; row < 4; ++row) {
        for (int j = 0; j < v::halt_dim; ++j) {
            hbatch[size_t(row) * size_t(v::halt_dim) + size_t(j)] =
                float(std::sin(double(row + 1) * double(j + 1) * 0.013) * double(scales[row]));
        }
    }
    std::array<uint8_t, 4> mask{};
    std::array<float, 4> probs{};
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.35f, mask.data(), probs.data()) == 0);
    CHECK((mask == std::array<uint8_t, 4>{0u, 0u, 0u, 0u}));
    double max_err = 0.0;
    for (int r = 0; r < 4; ++r) {
        max_err = std::max(max_err, std::abs(double(probs[r]) - ref_prob[r]));
    }
    std::printf("Real stage15_halt parity max_abs_err=%.3e\n", max_err);
    CHECK(max_err < 1e-5);
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.45f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{0u, 0u, 1u, 1u}));
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 0.55f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{1u, 0u, 1u, 1u}));
    CHECK(v::halt_gate_batch_cpu(hw.data(), 4, hbatch.data(), 1.0f, mask.data()) == 1);
    CHECK((mask == std::array<uint8_t, 4>{1u, 1u, 1u, 1u}));
}

// Host mirror of the Wave-69 device helpers (fp32_lo16 / fp32_hi16 / dot_bf16_lds)
// and 2-stage multi-CTA CD-DAB / DH16 + parallelized LC output projection.
float host_fp32_lo16(uint32_t p) { return std::bit_cast<float>(p << 16); }
float host_fp32_hi16(uint32_t p) { return std::bit_cast<float>(p & 0xffff0000u); }

template <int N>
float host_dot_bf16_lds(const uint16_t* row_w, const float* s_mid, int mode) {
    float acc = 0.f;
    if (mode == 2 && (N & 7) == 0 && (reinterpret_cast<uintptr_t>(row_w) & 15u) == 0u) {
        struct U4 { uint32_t x, y, z, w; };
        const auto* w4 = reinterpret_cast<const U4*>(row_w);
        for (int k = 0; k < N / 8; ++k) {
            const U4 p = w4[k];
            const int r = k * 8;
            acc = std::fma(host_fp32_lo16(p.x), s_mid[r + 0], acc);
            acc = std::fma(host_fp32_hi16(p.x), s_mid[r + 1], acc);
            acc = std::fma(host_fp32_lo16(p.y), s_mid[r + 2], acc);
            acc = std::fma(host_fp32_hi16(p.y), s_mid[r + 3], acc);
            acc = std::fma(host_fp32_lo16(p.z), s_mid[r + 4], acc);
            acc = std::fma(host_fp32_hi16(p.z), s_mid[r + 5], acc);
            acc = std::fma(host_fp32_lo16(p.w), s_mid[r + 6], acc);
            acc = std::fma(host_fp32_hi16(p.w), s_mid[r + 7], acc);
        }
        return acc;
    }
    if (mode >= 1 && (N & 1) == 0 && (reinterpret_cast<uintptr_t>(row_w) & 3u) == 0u) {
        const auto* w2 = reinterpret_cast<const uint32_t*>(row_w);
        for (int k = 0; k < N / 2; ++k) {
            const uint32_t p = w2[k];
            const int r = k * 2;
            acc = std::fma(host_fp32_lo16(p), s_mid[r + 0], acc);
            acc = std::fma(host_fp32_hi16(p), s_mid[r + 1], acc);
        }
        return acc;
    }
    for (int r = 0; r < N; ++r) {
        acc = std::fma(v::fp32(row_w[r]), s_mid[r], acc);
    }
    return acc;
}

void test_w69_two_stage_and_parallel_lc_parity() {
    // Verify production blob alignment assumptions (4 mod 16 bytes -> uint32_t aligned).
    CHECK(((size_t(v::lc_offset) * sizeof(uint16_t)) & 3u) == 0u);
    CHECK(((size_t(v::lc_offset + v::up) * sizeof(uint16_t)) & 3u) == 0u);
    CHECK(((size_t(v::cd_offset + v::cd_b) * sizeof(uint16_t)) & 3u) == 0u);
    CHECK(((size_t(v::cd_offset + v::cd_u) * sizeof(uint16_t)) & 3u) == 0u);

    // 1. Exact BF16 pair unpacking parity across edge cases.
    const std::array<uint16_t, 8> edge_bf16{
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3f80u, 0xbf80u, 0x7f7fu, 0xff7fu};
    for (size_t i = 0; i < edge_bf16.size(); i += 2) {
        uint32_t packed = uint32_t(edge_bf16[i]) | (uint32_t(edge_bf16[i + 1]) << 16);
        const float lo = host_fp32_lo16(packed);
        const float hi = host_fp32_hi16(packed);
        const float lo_ref = v::fp32(edge_bf16[i]);
        const float hi_ref = v::fp32(edge_bf16[i + 1]);
        CHECK(std::bit_cast<uint32_t>(lo) == std::bit_cast<uint32_t>(lo_ref));
        CHECK(std::bit_cast<uint32_t>(hi) == std::bit_cast<uint32_t>(hi_ref));
    }

    // 2. Deterministic pseudo-random BF16 blob + multi-row activations (m=4).
    auto rand_bf16 = [](uint64_t seed) -> uint16_t {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        const int v = int((seed * 2685821657736338717ULL) >> 53) - 1024;
        return v::bf16(float(v) / 4096.f);
    };
    alignas(16) std::vector<uint16_t> blob_storage(v::blob_bytes / sizeof(uint16_t), 0u);
    uint16_t* cd = blob_storage.data() + v::cd_offset;
    for (int i = 0; i < v::cd_size; ++i) {
        cd[i] = rand_bf16(uint64_t(i) + 17ULL);
    }
    // Force a few exact zero gamma/beta entries to test step-0 -0.0f preservation.
    cd[v::gamma_cd + 5] = 0u;
    cd[v::beta_cd + 5] = 0u;

    constexpr int M = 4;
    const std::array<uint8_t, M> mask{0u, 1u, 0u, 1u};
    std::vector<float> base(M * dim), v4(M * dim), mid_cd(M * 64, -123.f);
    std::vector<float> out_ref(M * dim, -999.f), out_2s(M * dim, 999.f);
    for (int r = 0; r < M; ++r) {
        for (int i = 0; i < dim; ++i) {
            base[size_t(r) * dim + i] = float(((r * 97 + i * 31) % 257) - 128) / 256.f;
            v4[size_t(r) * dim + i] = float(((r * 53 + i * 17) % 251) - 125) / 192.f;
        }
        base[size_t(r) * dim + 5] = -0.0f;
        v4[size_t(r) * dim + 5] = -0.0f;
    }

    // Check both HAS_BASE=true and HAS_BASE=false against cd_batch_cpu and exact 2-stage FMA math.
    for (bool has_base : {true, false}) {
        const float* base_ptr = has_base ? base.data() : nullptr;
        for (int mode = 0; mode <= 2; ++mode) {
            std::fill(mid_cd.begin(), mid_cd.end(), -123.f);
            std::fill(out_2s.begin(), out_2s.end(), 999.f);
            // Stage 1: <<<m, 256>>>
            for (int row = 0; row < M; ++row) {
                if (mask[row] == 0u) continue;
                float x[dim];
                for (int i = 0; i < dim; ++i) {
                    const size_t idx = size_t(row) * dim + i;
                    x[i] = has_base ? (v4[idx] - base[idx]) : v4[idx];
                }
                v::normalize(x, dim);
                for (int j = 0; j < 64; ++j) {
                    float a = v::dot(cd + size_t(j) * dim, x, dim);
                    mid_cd[size_t(row) * 64 + j] = v::lc_silu(a);
                }
            }
            // Stage 2: <<<dim3(12, m), 256>>>
            for (int row = 0; row < M; ++row) {
                for (int bx = 0; bx < 12; ++bx) {
                    for (int t = 0; t < 256; ++t) {
                        const int i = bx * 256 + t;
                        const size_t idx = size_t(row) * dim + i;
                        if (mask[row] == 0u) {
                            out_2s[idx] = has_base ? base[idx] : v4[idx];
                            continue;
                        }
                        const float y = host_dot_bf16_lds<64>(
                            cd + v::cd_b + size_t(i) * 64u, mid_cd.data() + size_t(row) * 64u, mode);
                        const float src = has_base ? base[idx] : v4[idx];
                        const float diff = has_base ? (v4[idx] - base[idx]) : v4[idx];
                        const float d = v::fp32(cd[v::gamma_cd + i]) * y +
                                        v::fp32(cd[v::beta_cd + i]) * diff;
                        out_2s[idx] = (d == 0.f) ? src : (src + d);
                    }
                }
            }
            // Verify inactive rows untouched by Stage 1, -0.0f preserved at idx 5, and tight parity vs cd_batch_cpu.
            v::cd_batch_cpu(cd, M, mask.data(), base_ptr, v4.data(), out_ref.data());
            float max_err = 0.f;
            for (int row = 0; row < M; ++row) {
                const size_t off = size_t(row) * dim;
                if (mask[row] == 0u) {
                    CHECK(mid_cd[size_t(row) * 64] == -123.f);
                    CHECK(std::memcmp(out_2s.data() + off, out_ref.data() + off, dim * sizeof(float)) == 0);
                } else {
                    CHECK(std::bit_cast<uint32_t>(out_2s[off + 5]) == 0x80000000u);
                    for (int i = 0; i < dim; ++i) {
                        max_err = std::max(max_err, std::abs(out_2s[off + i] - out_ref[off + i]));
                    }
                }
            }
            CHECK(max_err < 1e-5f);
            // Across all 3 alignment paths (scalar / uint32 / uint4), Stage 2 must be bit-identical.
            static std::vector<float> out_mode0;
            if (mode == 0) out_mode0 = out_2s;
            else CHECK(std::memcmp(out_2s.data(), out_mode0.data(), out_2s.size() * sizeof(float)) == 0);
        }
    }

    // 3. 2-stage DH16 (<<<m, 256>>> -> <<<dim3(64, m), 256>>>) parity vs dh_cpu.
    std::vector<float> mid_dh(M * 16, -77.f), delta_2s(M * vocab, 555.f), delta_ref(vocab, 0.f);
    for (int mode = 0; mode <= 2; ++mode) {
        std::fill(mid_dh.begin(), mid_dh.end(), -77.f);
        std::fill(delta_2s.begin(), delta_2s.end(), 555.f);
        for (int row = 0; row < M; ++row) {
            if (mask[row] == 0u) continue;
            for (int j = 0; j < 16; ++j) {
                mid_dh[size_t(row) * 16 + j] = v::dot(cd + v::cd_v + size_t(j) * dim,
                                                      v4.data() + size_t(row) * dim, dim);
            }
        }
        for (int row = 0; row < M; ++row) {
            for (int bx = 0; bx < 64; ++bx) {
                for (int t = 0; t < 256; ++t) {
                    const int i = bx * 256 + t;
                    const size_t idx = size_t(row) * vocab + i;
                    if (mask[row] == 0u) {
                        delta_2s[idx] = 0.f;
                        continue;
                    }
                    delta_2s[idx] = host_dot_bf16_lds<16>(
                        cd + v::cd_u + size_t(i) * 16u, mid_dh.data() + size_t(row) * 16u, mode);
                }
            }
        }
        for (int row = 0; row < M; ++row) {
            const size_t off = size_t(row) * vocab;
            if (mask[row] == 0u) {
                CHECK(mid_dh[size_t(row) * 16] == -77.f);
                CHECK(std::all_of(delta_2s.begin() + off, delta_2s.begin() + off + vocab,
                                  [](float x) { return std::bit_cast<uint32_t>(x) == 0u; }));
            } else {
                v::dh_cpu(cd, v4.data() + size_t(row) * dim, delta_ref.data());
                float max_err = 0.f;
                for (int i = 0; i < vocab; ++i) {
                    max_err = std::max(max_err, std::abs(delta_2s[off + i] - delta_ref[i]));
                }
                CHECK(max_err < 1e-5f);
            }
        }
        static std::vector<float> dh_mode0;
        if (mode == 0) dh_mode0 = delta_2s;
        else CHECK(std::memcmp(delta_2s.data(), dh_mode0.data(), delta_2s.size() * sizeof(float)) == 0);
    }

    // 4. Parallelized LC output projection (i = t, t+256, t+512, dot_bf16_lds<80>) parity vs lc_cpu.
    uint16_t* lc = blob_storage.data() + v::lc_offset;
    for (int i = 0; i < v::pair_size; ++i) {
        lc[i] = rand_bf16(uint64_t(i) + 99991ULL);
    }
    lc[v::alpha + 7] = 0u;
    std::array<float, latent> z1{}, z2{}, keep{}, out_lc_ref{}, out_lc_par{};
    std::array<float, experts> r1{}, r2{};
    for (int i = 0; i < latent; ++i) {
        z1[i] = float((i * 19) % 101 - 50) / 128.f;
        z2[i] = float((i * 23) % 103 - 51) / 128.f;
        keep[i] = float((i * 29) % 107 - 53) / 64.f;
    }
    keep[7] = -0.0f;
    for (int i = 0; i < experts; ++i) {
        r1[i] = float((i * 13) % 97 - 48) / 128.f;
        r2[i] = float((i * 11) % 89 - 44) / 128.f;
    }
    for (bool use_silu : {false, true}) {
        float x[2048], mid[80];
        for (int i = 0; i < latent; ++i) {
            x[i] = z2[i] - z1[i];
            x[latent + i] = z2[i];
        }
        for (int i = 0; i < experts; ++i) x[2 * latent + i] = r2[i] - r1[i];
        v::normalize(x, latent, lc);
        v::normalize(x + latent, latent, lc + latent);
        v::normalize(x + 2 * latent, experts, lc + 2 * latent);
        for (int j = 0; j < 80; ++j) {
            const float pre = v::dot(lc + v::dz + j * latent, x, latent) +
                              v::dot(lc + v::z2w + j * latent, x + latent, latent) +
                              v::dot(lc + v::rw + j * experts, x + 2 * latent, experts);
            mid[j] = use_silu ? v::lc_silu(pre) : v::clamped_relu2_limit(pre);
        }
        std::array<float, latent> out_mode0{};
        for (int mode = 0; mode <= 2; ++mode) {
            for (int t = 0; t < 256; ++t) {
                for (int i = t; i < latent; i += 256) {
                    const float a = v::fp32(lc[v::alpha + i]);
                    out_lc_par[i] = (a == 0.f)
                        ? keep[i]
                        : (keep[i] + a * host_dot_bf16_lds<80>(lc + v::up + size_t(i) * 80u, mid, mode));
                }
            }
            v::lc_cpu(lc, 0, z1.data(), z2.data(), r1.data(), r2.data(), keep.data(), out_lc_ref.data(), use_silu);
            CHECK(std::bit_cast<uint32_t>(out_lc_par[7]) == 0x80000000u);
            float max_err = 0.f;
            for (int i = 0; i < latent; ++i) {
                max_err = std::max(max_err, std::abs(out_lc_par[i] - out_lc_ref[i]));
            }
            CHECK(max_err < 1e-5f);
            if (mode == 0) out_mode0 = out_lc_par;
            else CHECK(std::memcmp(out_lc_par.data(), out_mode0.data(), sizeof(out_lc_par)) == 0);
        }
    }
    std::puts("Wave-69 2-stage CD/DH + parallel LC parity passed");
}
} // namespace

int main() {
    test_loader();
    test_activation_and_sqnr();
    test_step_zero();
    test_nonzero_bridges();
    test_gate_and_ghost();
    test_step200_halt_gate_synthetic_and_negative();
    test_step200_halt_gate_real_weights();
    test_w69_two_stage_and_parallel_lc_parity();
    std::printf("%d V4 speed bridge checks passed\n", checks);
}
