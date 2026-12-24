// ============================================================================
// W19-C07: Core v7 16K L3-Resident Draft-Head CPU Unit Test Suite
// ============================================================================
// Standalone C++20, 0% GPU, ASan + UBSan -Wall -Wextra -Werror:
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
//     g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined
//     -I nefon/include nefon/tests/test_draft_head_16k_cpu.cpp
//     -o /tmp/w19_c07_test_draft_head_16k_cpu
//   HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" /tmp/w19_c07_test_draft_head_16k_cpu
//
// Optional interop check against Python build_16k_draft_head_core_v7.py output:
//   /tmp/w19_c07_test_draft_head_16k_cpu --safetensors /path/to/draft_head_16k.safetensors
// ============================================================================

#include "nemochonk_draft_head_16k.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace dh = hf::nemochonk::draft_head_16k;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_raw_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_i32_le(std::vector<uint8_t>& out, int32_t v) {
    append_u32_le(out, std::bit_cast<uint32_t>(v));
}

void append_u64_le(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_f32_le(std::vector<uint8_t>& out, float v) {
    append_u32_le(out, std::bit_cast<uint32_t>(v));
}

void write_file(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    CHECK(static_cast<bool>(f));
    if (!data.empty()) {
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    f.flush();
    CHECK(static_cast<bool>(f));
}

std::vector<uint8_t> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    CHECK(static_cast<bool>(f));
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::vector<uint32_t> make_bijective_l2g(uint32_t full_vocab,
                                           uint32_t draft_vocab,
                                           uint32_t pin_count,
                                           uint32_t seed) {
    std::vector<uint32_t> l2g(draft_vocab, 0u);
    for (uint32_t i = 0u; i < pin_count; ++i) l2g[i] = i;
    std::vector<uint32_t> pool(full_vocab - pin_count);
    std::iota(pool.begin(), pool.end(), pin_count);
    std::mt19937 rng(seed);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (uint32_t i = pin_count; i < draft_vocab; ++i) l2g[i] = pool[i - pin_count];
    return l2g;
}

dh::DraftHead16kHostImage make_synthetic_image(dh::WeightFormat fmt,
                                               uint32_t full_vocab,
                                               uint32_t draft_vocab,
                                               uint32_t hidden_dim,
                                               uint32_t pin_count,
                                               uint32_t seed,
                                               bool include_bitset = true) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.25f);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.2f);
    std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);

    dh::DraftHead16kHostImage img{};
    img.full_vocab = full_vocab;
    img.draft_vocab = draft_vocab;
    img.hidden_dim = hidden_dim;
    img.pin_special_count = pin_count;
    img.format = fmt;
    if (dh::format_is_exl3(fmt)) {
        img.weights_per_ring = dh::exl3_weights_per_ring(hidden_dim);
        img.rings_per_row = hidden_dim / img.weights_per_ring;
    }

    uint64_t wb = 0ull;
    CHECK(dh::checked_weight_bytes(fmt, draft_vocab, hidden_dim, wb));
    img.weight_bytes.resize(static_cast<std::size_t>(wb));

    if (fmt == dh::WeightFormat::Bf16) {
        for (uint64_t i = 0u; i < static_cast<uint64_t>(draft_vocab) * hidden_dim; ++i) {
            const uint16_t b = dh::f32_to_bf16_rne(norm(rng));
            img.weight_bytes[static_cast<std::size_t>(i * 2u)] = static_cast<uint8_t>(b & 0xFFu);
            img.weight_bytes[static_cast<std::size_t>(i * 2u + 1u)] = static_cast<uint8_t>(b >> 8);
        }
    } else if (fmt == dh::WeightFormat::Fp16) {
        for (uint64_t i = 0u; i < static_cast<uint64_t>(draft_vocab) * hidden_dim; ++i) {
            const uint16_t h = dh::f32_to_f16_rne(norm(rng));
            img.weight_bytes[static_cast<std::size_t>(i * 2u)] = static_cast<uint8_t>(h & 0xFFu);
            img.weight_bytes[static_cast<std::size_t>(i * 2u + 1u)] = static_cast<uint8_t>(h >> 8);
        }
    } else if (fmt == dh::WeightFormat::Int8) {
        for (auto& b : img.weight_bytes) b = static_cast<uint8_t>(byte_dist(rng));
    } else if (fmt == dh::WeightFormat::Fp8E4M3) {
        for (auto& b : img.weight_bytes) {
            uint8_t x = static_cast<uint8_t>(byte_dist(rng));
            if (!dh::fp8_e4m3fn_is_finite(x)) x = 0x38u;  // 1.0 in E4M3FN
            b = x;
        }
    } else if (fmt == dh::WeightFormat::Fp8E5M2) {
        for (auto& b : img.weight_bytes) {
            uint8_t x = static_cast<uint8_t>(byte_dist(rng));
            if (!dh::fp8_e5m2_is_finite(x)) x = 0x3Cu;  // 1.0 in E5M2
            b = x;
        }
    } else {
        for (uint64_t i = 0u; i < wb / 4u; ++i) {
            const uint32_t w = u32_dist(rng);
            for (int k = 0; k < 4; ++k) {
                img.weight_bytes[static_cast<std::size_t>(i * 4u + k)] =
                    static_cast<uint8_t>((w >> (8 * k)) & 0xFFu);
            }
        }
    }

    if (dh::format_has_row_scale(fmt)) {
        img.row_scale.resize(draft_vocab);
        for (float& s : img.row_scale) s = sc_dist(rng);
    }

    img.local_to_global = make_bijective_l2g(full_vocab, draft_vocab, pin_count, seed ^ 0xA5A5u);
    std::vector<uint64_t> bits;
    std::string err;
    CHECK(dh::build_inverse_tables(img.local_to_global.data(), draft_vocab, full_vocab, pin_count,
                                   img.global_to_local, bits, (draft_vocab % 128u) == 0u, true,
                                   &err) == dh::Status::Ok);
    if (include_bitset) img.draft_head_bits = std::move(bits);
    return img;
}

struct StTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> raw;
};

std::vector<uint8_t> serialize_safetensors(
    const std::vector<std::pair<std::string, std::string>>& metadata,
    const std::vector<StTensorSpec>& tensors) {
    std::vector<uint8_t> payload;
    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    if (!metadata.empty()) {
        first = false;
        hdr << "\"__metadata__\":{";
        for (std::size_t i = 0u; i < metadata.size(); ++i) {
            if (i > 0u) hdr << ",";
            hdr << "\"" << metadata[i].first << "\":\"" << metadata[i].second << "\"";
        }
        hdr << "}";
    }
    for (const auto& t : tensors) {
        if (!first) hdr << ",";
        first = false;
        const uint64_t begin = payload.size();
        payload.insert(payload.end(), t.raw.begin(), t.raw.end());
        const uint64_t end = payload.size();
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t i = 0u; i < t.shape.size(); ++i) {
            if (i > 0u) hdr << ",";
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
    }
    hdr << "}";
    const std::string hstr = hdr.str();
    std::vector<uint8_t> out;
    out.reserve(8u + hstr.size() + payload.size());
    append_u64_le(out, hstr.size());
    out.insert(out.end(), hstr.begin(), hstr.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<uint8_t> image_to_safetensors(const dh::DraftHead16kHostImage& img,
                                          bool use_c07_aliases = false,
                                          bool include_bitset = true,
                                          bool include_metadata = true) {
    std::vector<std::pair<std::string, std::string>> meta;
    if (include_metadata) {
        meta.emplace_back("format", std::string(dh::kSafetensorsFormat));
        meta.emplace_back("weight_format", std::string(dh::format_name(img.format)));
        meta.emplace_back("vocab_size", std::to_string(img.full_vocab));
        meta.emplace_back("draft_vocab_size", std::to_string(img.draft_vocab));
        meta.emplace_back("pin_special_count", std::to_string(img.pin_special_count));
        meta.emplace_back("hidden_dim", std::to_string(img.hidden_dim));
        meta.emplace_back("weights_per_ring", std::to_string(img.weights_per_ring));
        meta.emplace_back("rings_per_row", std::to_string(img.rings_per_row));
    }

    std::vector<StTensorSpec> tensors;
    uint64_t w_cols = img.hidden_dim;
    if (dh::format_is_exl3(img.format)) {
        w_cols = static_cast<uint64_t>(img.rings_per_row) *
                 dh::exl3_words_per_ring(img.format, img.weights_per_ring);
    }
    tensors.push_back(StTensorSpec{
        "weight",
        std::string(dh::format_safetensors_dtype(img.format)),
        {img.draft_vocab, w_cols},
        img.weight_bytes,
    });
    if (dh::format_has_row_scale(img.format)) {
        std::vector<uint8_t> raw_sc;
        raw_sc.reserve(img.row_scale.size() * 4u);
        for (float s : img.row_scale) append_f32_le(raw_sc, s);
        tensors.push_back(StTensorSpec{"row_scale", "F32", {img.draft_vocab}, std::move(raw_sc)});
    }
    {
        std::vector<uint8_t> raw_l2g;
        raw_l2g.reserve(img.local_to_global.size() * 4u);
        for (uint32_t g : img.local_to_global) append_u32_le(raw_l2g, g);
        tensors.push_back(StTensorSpec{
            use_c07_aliases ? "local_to_global" : "new_to_full_id",
            "U32",
            {img.draft_vocab},
            std::move(raw_l2g),
        });
    }
    if (!img.global_to_local.empty()) {
        std::vector<uint8_t> raw_g2l;
        raw_g2l.reserve(img.global_to_local.size() * 4u);
        for (int32_t l : img.global_to_local) append_i32_le(raw_g2l, l);
        tensors.push_back(StTensorSpec{
            use_c07_aliases ? "global_to_local" : "full_to_draft_id",
            "I32",
            {img.full_vocab},
            std::move(raw_g2l),
        });
    }
    if (include_bitset && !img.draft_head_bits.empty()) {
        std::vector<uint8_t> raw_bits;
        raw_bits.reserve(img.draft_head_bits.size() * 8u);
        for (uint64_t w : img.draft_head_bits) append_u64_le(raw_bits, w);
        tensors.push_back(StTensorSpec{
            "draft_head_bits",
            "U64",
            {img.draft_head_bits.size()},
            std::move(raw_bits),
        });
    }
    return serialize_safetensors(meta, tensors);
}

// ----------------------------------------------------------------------------
// 1. Env gate tests (default 0 / OFF, MEGASLOT_* precedence)
// ----------------------------------------------------------------------------
void test_env_gate() {
    hf::env::unset(dh::kEnvDraftHead16k);
    CHECK(!dh::parse_draft_head_16k_env());
    CHECK(!dh::parse_draft_head_16k_flag(nullptr));
    CHECK(!dh::parse_draft_head_16k_flag("00000000000000000000000000001"));

    for (const char* v : {"", "0", "false", "FALSE", "off", "no", "garbage", "2", "-1", "01", "enabled"}) {
        hf::env::set(dh::kEnvDraftHead16k, v);
        CHECK(!dh::parse_draft_head_16k_env());
    }
    for (const char* v : {"1", "true", "TRUE", "Yes", "on", " true\t\n"}) {
        hf::env::set(dh::kEnvDraftHead16k, v);
        CHECK(dh::parse_draft_head_16k_env());
    }

    // MEGASLOT_DRAFT_HEAD_16K wins over NEFON_DRAFT_HEAD_16K in both directions.
    set_raw_env("NEFON_DRAFT_HEAD_16K", "1");
    set_raw_env("MEGASLOT_DRAFT_HEAD_16K", "0");
    CHECK(!dh::parse_draft_head_16k_env());
    set_raw_env("NEFON_DRAFT_HEAD_16K", "0");
    set_raw_env("MEGASLOT_DRAFT_HEAD_16K", "1");
    CHECK(dh::parse_draft_head_16k_env());
    hf::env::unset(dh::kEnvDraftHead16k);
    CHECK(!dh::parse_draft_head_16k_env());

    std::printf("[PASS] test_env_gate (NEFON_DRAFT_HEAD_16K default=0, MEGASLOT_* wins)\n");
}

// ----------------------------------------------------------------------------
// 2. Exact byte budgets, L3 MALL fit, format helpers & overflow guards
// ----------------------------------------------------------------------------
void test_byte_budgets_and_helpers() {
    CHECK(dh::kBudgetBf16.weight_bytes == 100663296ull);
    CHECK(dh::kBudgetBf16.total_resident_bytes == 100663296ull + 65536ull + 589824ull + 18432ull);
    CHECK(!dh::kBudgetBf16.fits_c07_33mib && !dh::kBudgetBf16.fits_rdna3_l3_96mib);

    CHECK(dh::kBudgetInt8.weight_bytes == 50331648ull);
    CHECK(dh::kBudgetFp8E4M3.weight_bytes == 50331648ull);
    CHECK(dh::kBudgetFp8E5M2.weight_bytes == 50331648ull);
    CHECK(!dh::kBudgetInt8.fits_c07_33mib && dh::kBudgetInt8.fits_rdna3_l3_96mib);
    CHECK(dh::kBudgetInt8.total_resident_bytes == 51070976ull);

    CHECK(dh::kBudgetExl3_6b.weight_bytes == 37748736ull);
    CHECK(!dh::kBudgetExl3_6b.fits_c07_33mib && dh::kBudgetExl3_6b.fits_rdna3_l3_96mib);
    CHECK(dh::kBudgetExl3_6b.total_resident_bytes == 38488064ull);

    CHECK(dh::kBudgetExl3_5b.weight_bytes == 31457280ull);
    CHECK(dh::kBudgetExl3_5b.draft_resident_bytes == 31588352ull);
    CHECK(dh::kBudgetExl3_5b.draft_resident_bytes * 9ull == dh::kFullW718SlabBytes);
    CHECK(dh::kBudgetExl3_5b.total_resident_bytes == 32196608ull);
    CHECK(dh::kBudgetExl3_5b.fits_c07_31p5mib && dh::kBudgetExl3_5b.fits_c07_33mib &&
          dh::kBudgetExl3_5b.fits_rdna3_l3_96mib);
    CHECK(dh::kBudgetExl3_5b.c07_33mib_headroom_bytes == 34603008 - 32196608);

    CHECK(dh::kBudgetExl3_4b.weight_bytes == 25165824ull);
    CHECK(dh::kBudgetExl3_4b.total_resident_bytes == 25905152ull);
    CHECK(dh::kBudgetExl3_4b.fits_c07_31p5mib && dh::kBudgetExl3_4b.fits_c07_33mib);

    CHECK(std::fabs(dh::kBudgetExl3_5b.vocab_reduction_factor - 9.0) < 1e-12);
    const double slab_ratio_all_tables =
        static_cast<double>(dh::kFullW718SlabBytes) /
        static_cast<double>(dh::kBudgetExl3_5b.total_resident_bytes);
    CHECK(slab_ratio_all_tables > 8.82 && slab_ratio_all_tables < 8.84);

    // Format name round-trip
    for (dh::WeightFormat fmt : {dh::WeightFormat::Bf16, dh::WeightFormat::Fp16,
                                 dh::WeightFormat::Int8, dh::WeightFormat::Fp8E4M3,
                                 dh::WeightFormat::Fp8E5M2, dh::WeightFormat::Exl3_6b,
                                 dh::WeightFormat::Exl3_5b, dh::WeightFormat::Exl3_4b}) {
        dh::WeightFormat parsed = dh::WeightFormat::Bf16;
        CHECK(dh::parse_format_name(dh::format_name(fmt), parsed));
        CHECK(parsed == fmt);
    }
    dh::WeightFormat bogus{};
    CHECK(!dh::parse_format_name("fp4_bad", bogus));
    CHECK(dh::exl3_weights_per_ring(3072u) == 256u);
    CHECK(dh::exl3_weights_per_ring(128u) == 128u);
    CHECK(dh::exl3_weights_per_ring(100u) == 0u);
    CHECK(dh::exl3_words_per_ring(dh::WeightFormat::Exl3_6b, 256u) == 48u);
    CHECK(dh::exl3_words_per_ring(dh::WeightFormat::Exl3_5b, 256u) == 40u);
    CHECK(dh::exl3_words_per_ring(dh::WeightFormat::Exl3_4b, 256u) == 32u);

    // Overflow safety
    uint64_t tmp = 0ull;
    CHECK(!dh::checked_mul_u64(std::numeric_limits<uint64_t>::max(), 2ull, tmp));
    CHECK(!dh::checked_add_u64(std::numeric_limits<uint64_t>::max(), 1ull, tmp));
    CHECK(!dh::checked_weight_bytes(dh::WeightFormat::Bf16, 0xFFFFFFFFu, 0xFFFFFFFFu, tmp));
    CHECK(!dh::checked_weight_bytes(dh::WeightFormat::Exl3_5b, 16384u, 100u, tmp));

    // Checksum known answers
    CHECK(dh::crc32_ieee("123456789", 9u) == 0xCBF43926u);
    CHECK(dh::fnv1a64_append(dh::kFnv1a64OffsetBasis, "", 0u) == 0xCBF29CE484222325ull);
    CHECK(dh::fnv1a64_append(dh::kFnv1a64OffsetBasis, "a", 1u) == 0xAF63DC4C8601EC8Cull);

    std::printf(
        "[PASS] test_byte_budgets_and_helpers "
        "(EXL3-5b w=%.2f MiB, total=%.3f MiB <= 31.5/33 MiB; slab_ratio=%.2fx)\n",
        static_cast<double>(dh::kBudgetExl3_5b.weight_bytes) / dh::kMiB,
        static_cast<double>(dh::kBudgetExl3_5b.total_resident_bytes) / dh::kMiB,
        slab_ratio_all_tables);
}

// ----------------------------------------------------------------------------
// 3. Scalar format conversions & finiteness checks
// ----------------------------------------------------------------------------
void test_scalar_converters() {
    CHECK(dh::bf16_to_f32(dh::f32_to_bf16_rne(1.5f)) == 1.5f);
    CHECK(!dh::bf16_is_finite(0x7F80u) && !dh::bf16_is_finite(0x7FC0u) && !dh::bf16_is_finite(0xFF80u));
    CHECK(dh::bf16_is_finite(0x7F7Fu));

    CHECK(dh::f16_to_f32(dh::f32_to_f16_rne(-2.25f)) == -2.25f);
    CHECK(dh::f16_to_f32(0x0001u) > 0.0f);  // smallest subnormal
    CHECK(!dh::f16_is_finite(0x7C00u) && !dh::f16_is_finite(0x7E00u) && !dh::f16_is_finite(0xFC00u));

    // OCP FP8 E4M3FN
    CHECK(dh::fp8_e4m3fn_to_f32(0x00u) == 0.0f);
    CHECK(dh::fp8_e4m3fn_to_f32(0x38u) == 1.0f);
    CHECK(dh::fp8_e4m3fn_to_f32(0x7Eu) == 448.0f);
    CHECK(dh::fp8_e4m3fn_to_f32(0xFEu) == -448.0f);
    CHECK(std::fabs(dh::fp8_e4m3fn_to_f32(0x01u) - std::ldexp(1.0f, -9)) < 1e-9f);
    CHECK(!dh::fp8_e4m3fn_is_finite(0x7Fu) && !dh::fp8_e4m3fn_is_finite(0xFFu));
    CHECK(std::isnan(dh::fp8_e4m3fn_to_f32(0x7Fu)));
    CHECK(dh::fp8_e4m3fn_is_finite(0x7Eu));

    // FP8 E5M2
    CHECK(dh::fp8_e5m2_to_f32(0x00u) == 0.0f);
    CHECK(dh::fp8_e5m2_to_f32(0x3Cu) == 1.0f);
    CHECK(dh::fp8_e5m2_to_f32(0x7Bu) == 57344.0f);
    CHECK(dh::fp8_e5m2_to_f32(0xFBu) == -57344.0f);
    CHECK(std::fabs(dh::fp8_e5m2_to_f32(0x01u) - std::ldexp(1.0f, -16)) < 1e-12f);
    CHECK(!dh::fp8_e5m2_is_finite(0x7Cu) && !dh::fp8_e5m2_is_finite(0xFCu));
    CHECK(!dh::fp8_e5m2_is_finite(0x7Du) && !dh::fp8_e5m2_is_finite(0xFFu));
    CHECK(std::isinf(dh::fp8_e5m2_to_f32(0x7Cu)) && std::isnan(dh::fp8_e5m2_to_f32(0x7Du)));

    // Exhaustive EXL3 mul1 codebook finiteness
    for (uint32_t s = 0u; s < 65536u; ++s) {
        CHECK(std::isfinite(dh::decode_mul1_f32(s)));
    }
    std::printf("[PASS] test_scalar_converters (BF16/FP16/FP8-E4M3/FP8-E5M2/mul1-65536)\n");
}

// ----------------------------------------------------------------------------
// 4. Strict bijection validator at production 147,456 -> 16,384 + negative cases
// ----------------------------------------------------------------------------
void test_vocab_bijection_validator() {
    const auto l2g = make_bijective_l2g(dh::kFullVocab, dh::kDraftVocab, dh::kSpecialPinCount, 2026u);
    std::vector<int32_t> g2l;
    std::vector<uint64_t> bits;
    std::string err;
    CHECK(dh::build_inverse_tables(l2g.data(), dh::kDraftVocab, dh::kFullVocab,
                                   dh::kSpecialPinCount, g2l, bits, true, true,
                                   &err) == dh::Status::Ok);
    CHECK(g2l.size() == dh::kFullVocab && bits.size() == dh::kDraftHeadBitsWords);

    dh::ValidationOptions opt{};
    opt.require_bitset = true;
    CHECK(dh::validate_vocab_map(l2g.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 g2l.data(), bits.data(), opt, &err) == dh::Status::Ok);

    // Hot-path lookup parity + OOB fail-closed
    for (uint32_t i = 0u; i < dh::kDraftVocab; ++i) {
        const uint32_t g = dh::map_local_to_global(i, l2g.data(), dh::kDraftVocab);
        CHECK(g == l2g[i]);
        CHECK(dh::map_global_to_local(g, g2l.data(), dh::kFullVocab) == static_cast<int32_t>(i));
        CHECK(dh::is_in_draft_head(g, bits.data(), dh::kFullVocab));
    }
    CHECK(dh::map_local_to_global(dh::kDraftVocab, l2g.data(), dh::kDraftVocab) == dh::kInvalidGlobalId);
    CHECK(dh::map_global_to_local(dh::kFullVocab, g2l.data(), dh::kFullVocab) == dh::kOovLocalId);
    CHECK(!dh::is_in_draft_head(dh::kFullVocab, bits.data(), dh::kFullVocab));
    CHECK(dh::map_local_to_global(0u, nullptr, dh::kDraftVocab) == dh::kInvalidGlobalId);
    CHECK(dh::map_global_to_local(0u, nullptr, dh::kFullVocab) == dh::kOovLocalId);
    CHECK(!dh::is_in_draft_head(0u, nullptr, dh::kFullVocab));

    // Duplicate global ID
    auto dup = l2g;
    dup[1500] = dup[1501];
    CHECK(dh::validate_vocab_map(dup.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 g2l.data(), bits.data(), opt, &err) == dh::Status::DuplicateId);

    // OOB global ID
    auto oob = l2g;
    oob[1500] = dh::kFullVocab;
    CHECK(dh::validate_vocab_map(oob.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 g2l.data(), bits.data(), opt, &err) == dh::Status::OutOfRangeId);

    // Unpinned special token
    auto unpin = l2g;
    std::swap(unpin[5], unpin[6]);
    CHECK(dh::validate_vocab_map(unpin.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 g2l.data(), bits.data(), opt, &err) == dh::Status::SpecialTokenNotPinned);

    // Broken inverse entry
    auto bad_g2l = g2l;
    bad_g2l[l2g[2000]] = -1;
    CHECK(dh::validate_vocab_map(l2g.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 bad_g2l.data(), bits.data(), opt, &err) == dh::Status::BrokenBijection);

    // OOV entry != -1 (e.g. -2)
    auto bad_oov = g2l;
    uint32_t first_oov = 0u;
    while (first_oov < dh::kFullVocab && g2l[first_oov] >= 0) ++first_oov;
    CHECK(first_oov < dh::kFullVocab);
    bad_oov[first_oov] = -2;
    CHECK(dh::validate_vocab_map(l2g.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 bad_oov.data(), bits.data(), opt, &err) == dh::Status::BrokenBijection);

    // Bitset disagreement
    auto bad_bits = bits;
    bad_bits[first_oov >> 6] ^= (1ull << (first_oov & 63u));
    CHECK(dh::validate_vocab_map(l2g.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 g2l.data(), bad_bits.data(), opt, &err) == dh::Status::BrokenBijection);

    // Non-multiple-of-64 full_vocab padding bit must be 0
    {
        const auto s_l2g = make_bijective_l2g(195u, 128u, 16u, 9u);
        std::vector<int32_t> s_g2l;
        std::vector<uint64_t> s_bits;
        CHECK(dh::build_inverse_tables(s_l2g.data(), 128u, 195u, 16u, s_g2l, s_bits, true, true,
                                       &err) == dh::Status::Ok);
        CHECK(s_bits.size() == 4u);
        CHECK(dh::validate_vocab_map(s_l2g.data(), 128u, 195u, 16u, s_g2l.data(), s_bits.data(),
                                     opt, &err) == dh::Status::Ok);
        s_bits[3] |= (1ull << 63);  // padding bit 255 >= 195
        CHECK(dh::validate_vocab_map(s_l2g.data(), 128u, 195u, 16u, s_g2l.data(), s_bits.data(),
                                     opt, &err) == dh::Status::BrokenBijection);
    }

    // Alignment, null, missing required tables
    CHECK(dh::validate_vocab_map(l2g.data(), 16383u, dh::kFullVocab, 16u, nullptr, nullptr,
                                 opt, &err) == dh::Status::InvalidGeometry);
    CHECK(dh::validate_vocab_map(nullptr, 128u, 256u, 16u, nullptr, nullptr,
                                 opt, &err) == dh::Status::InvalidArgument);
    CHECK(dh::validate_vocab_map(l2g.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 nullptr, bits.data(), opt, &err) == dh::Status::TensorMissing);
    CHECK(dh::validate_vocab_map(l2g.data(), dh::kDraftVocab, dh::kFullVocab, dh::kSpecialPinCount,
                                 g2l.data(), nullptr, opt, &err) == dh::Status::TensorMissing);

    std::printf("[PASS] test_vocab_bijection_validator (V=147,456 -> 16,384 exact + corruption matrix)\n");
}

// ----------------------------------------------------------------------------
// 5. Image validator across all 8 formats + NaN/Inf/scale/budget enforcement
// ----------------------------------------------------------------------------
void test_image_validator() {
    std::string err;
    for (dh::WeightFormat fmt : {dh::WeightFormat::Bf16, dh::WeightFormat::Fp16,
                                 dh::WeightFormat::Int8, dh::WeightFormat::Fp8E4M3,
                                 dh::WeightFormat::Fp8E5M2, dh::WeightFormat::Exl3_6b,
                                 dh::WeightFormat::Exl3_5b, dh::WeightFormat::Exl3_4b}) {
        const auto img = make_synthetic_image(fmt, 256u, 128u, 128u, 16u, 42u + static_cast<uint32_t>(fmt));
        dh::ValidationOptions opt{};
        opt.require_bitset = true;
        opt.require_c07_33mib = true;  // scaled geometry fits easily
        CHECK(dh::validate_image(img, opt, &err) == dh::Status::Ok);
    }

    // BF16 NaN & Inf rejected
    {
        auto img = make_synthetic_image(dh::WeightFormat::Bf16, 256u, 128u, 64u, 16u, 1u);
        img.weight_bytes[0] = 0xC0u;
        img.weight_bytes[1] = 0x7Fu;  // BF16 qNaN
        CHECK(dh::validate_image(img, {}, &err) == dh::Status::NonFiniteValue);
        img.weight_bytes[0] = 0x80u;
        img.weight_bytes[1] = 0xFFu;  // BF16 -Inf
        CHECK(dh::validate_image(img, {}, &err) == dh::Status::NonFiniteValue);
        img.weight_bytes[0] = 0x00u;
        img.weight_bytes[1] = 0x00u;
        img.row_scale.push_back(1.0f);  // unexpected scale
        CHECK(dh::validate_image(img, {}, &err) == dh::Status::TensorMismatch);
    }

    // FP8 E4M3 NaN & FP8 E5M2 Inf rejected
    {
        auto e4 = make_synthetic_image(dh::WeightFormat::Fp8E4M3, 256u, 128u, 64u, 16u, 2u);
        e4.weight_bytes[17] = 0x7Fu;  // E4M3FN NaN
        CHECK(dh::validate_image(e4, {}, &err) == dh::Status::NonFiniteValue);
        auto e5 = make_synthetic_image(dh::WeightFormat::Fp8E5M2, 256u, 128u, 64u, 16u, 3u);
        e5.weight_bytes[17] = 0xFCu;  // E5M2 -Inf
        CHECK(dh::validate_image(e5, {}, &err) == dh::Status::NonFiniteValue);
    }

    // row_scale NaN, Inf, negative rejected
    {
        auto img = make_synthetic_image(dh::WeightFormat::Int8, 256u, 128u, 64u, 16u, 4u);
        img.row_scale[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(dh::validate_image(img, {}, &err) == dh::Status::NonFiniteValue);
        img.row_scale[3] = std::numeric_limits<float>::infinity();
        CHECK(dh::validate_image(img, {}, &err) == dh::Status::NonFiniteValue);
        img.row_scale[3] = -0.1f;
        CHECK(dh::validate_image(img, {}, &err) == dh::Status::InvalidScale);
        dh::ValidationOptions relaxed{};
        relaxed.require_non_negative_row_scale = false;
        CHECK(dh::validate_image(img, relaxed, &err) == dh::Status::Ok);
    }

    // DH16 header budget gate rejects > 33 MiB payload at production geometry
    {
        auto check_hdr_budget = [](dh::WeightFormat fmt, dh::Status expect) {
            dh::Dh16Header h{};
            h.full_vocab = dh::kFullVocab;
            h.draft_vocab = dh::kDraftVocab;
            h.hidden_dim = dh::kHiddenDim;
            h.pin_special_count = dh::kSpecialPinCount;
            h.format = static_cast<uint32_t>(fmt);
            h.flags = dh::kDh16FlagHasGlobalToLocal | dh::kDh16FlagHasBitset |
                      dh::kDh16FlagSpecialPinned | dh::kDh16FlagAlign128;
            if (dh::format_has_row_scale(fmt)) h.flags |= dh::kDh16FlagHasRowScale;
            if (dh::format_is_exl3(fmt)) {
                h.weights_per_ring = 256u;
                h.rings_per_row = dh::kHiddenDim / 256u;
            }
            CHECK(dh::checked_weight_bytes(fmt, dh::kDraftVocab, dh::kHiddenDim, h.weight_bytes));
            h.row_scale_bytes = dh::row_scale_bytes(fmt, dh::kDraftVocab);
            h.local_to_global_bytes = dh::kLocalToGlobalBytes;
            h.global_to_local_bytes = dh::kGlobalToLocalBytes;
            h.bitset_bytes = dh::kDraftHeadBitsBytes;
            const auto hb = dh::encode_dh16_header(h);
            dh::Dh16Header out{};
            dh::ValidationOptions opt{};
            opt.require_c07_33mib = true;
            std::string e;
            CHECK(dh::decode_dh16_header(hb, out, opt, &e) == expect);
        };
        check_hdr_budget(dh::WeightFormat::Exl3_5b, dh::Status::Ok);
        check_hdr_budget(dh::WeightFormat::Exl3_4b, dh::Status::Ok);
        check_hdr_budget(dh::WeightFormat::Exl3_6b, dh::Status::BudgetExceeded);
        check_hdr_budget(dh::WeightFormat::Int8, dh::Status::BudgetExceeded);
        check_hdr_budget(dh::WeightFormat::Bf16, dh::Status::BudgetExceeded);
    }

    std::printf("[PASS] test_image_validator (8 formats + NaN/Inf/scale/33MiB budget gates)\n");
}

// ----------------------------------------------------------------------------
// 6. DH16 binary container round-trip & fail-closed corruption matrix
// ----------------------------------------------------------------------------
void test_dh16_container() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "w19_c07_dh16_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    std::string err;
    for (dh::WeightFormat fmt : {dh::WeightFormat::Exl3_5b, dh::WeightFormat::Int8,
                                 dh::WeightFormat::Fp8E4M3, dh::WeightFormat::Bf16}) {
        const auto img = make_synthetic_image(fmt, 512u, 128u, 256u, 16u, 100u + static_cast<uint32_t>(fmt));
        const fs::path p = dir / ("test_" + std::string(dh::format_name(fmt)) + ".dh16");
        dh::ValidationOptions opt{};
        opt.require_bitset = true;
        opt.require_c07_33mib = true;
        CHECK(dh::save_dh16_file(p, img, opt, &err) == dh::Status::Ok);

        dh::DraftHead16kHostImage back{};
        CHECK(dh::load_dh16_file(p, back, opt, &err) == dh::Status::Ok);
        CHECK(back.format == img.format);
        CHECK(back.full_vocab == img.full_vocab && back.draft_vocab == img.draft_vocab);
        CHECK(back.hidden_dim == img.hidden_dim && back.pin_special_count == img.pin_special_count);
        CHECK(back.weight_bytes == img.weight_bytes);
        CHECK(back.row_scale == img.row_scale);
        CHECK(back.local_to_global == img.local_to_global);
        CHECK(back.global_to_local == img.global_to_local);
        CHECK(back.draft_head_bits == img.draft_head_bits);
    }

    // Corruption matrix on EXL3-5b file
    const auto img = make_synthetic_image(dh::WeightFormat::Exl3_5b, 512u, 128u, 256u, 16u, 777u);
    const fs::path good = dir / "good.dh16";
    CHECK(dh::save_dh16_file(good, img, {}, &err) == dh::Status::Ok);
    const auto raw = read_file(good);

    auto expect_fail = [&](const char* name, std::vector<uint8_t> buf, dh::Status expect) {
        const fs::path q = dir / (std::string(name) + ".dh16");
        write_file(q, buf);
        dh::DraftHead16kHostImage tmp{};
        std::string e;
        CHECK(dh::load_dh16_file(q, tmp, {}, &e) == expect);
        fs::remove(q);
    };
    auto flip = [&](std::size_t off, uint8_t mask) {
        auto v = raw;
        v[off] ^= mask;
        return v;
    };

    expect_fail("bad_magic", flip(0u, 0xFFu), dh::Status::BadMagic);
    expect_fail("bad_version", flip(4u, 0x01u), dh::Status::UnsupportedVersion);
    expect_fail("hdr_field_flip", flip(12u, 0x01u), dh::Status::ChecksumMismatch);
    expect_fail("hdr_crc_flip", flip(88u, 0x01u), dh::Status::ChecksumMismatch);
    expect_fail("payload_weight_flip", flip(dh::kDh16HeaderSize + 10u, 0x01u), dh::Status::ChecksumMismatch);
    expect_fail("payload_tail_flip", flip(raw.size() - 1u, 0x01u), dh::Status::ChecksumMismatch);

    {
        auto v = raw;
        v.resize(64u);
        expect_fail("trunc_hdr", std::move(v), dh::Status::TruncatedOrTrailing);
    }
    {
        auto v = raw;
        v.resize(v.size() - 1u);
        expect_fail("trunc_payload", std::move(v), dh::Status::TruncatedOrTrailing);
    }
    {
        auto v = raw;
        v.push_back(0u);
        expect_fail("trailing_byte", std::move(v), dh::Status::TruncatedOrTrailing);
    }

    // Crafted valid CRC with non-zero reserved / padding / unknown flag / bad geometry
    auto craft_hdr = [&](auto mutator, dh::Status expect) {
        dh::Dh16HeaderBytes hb{};
        std::copy_n(raw.data(), dh::kDh16HeaderSize, hb.begin());
        mutator(hb);
        const uint32_t crc = dh::crc32_ieee(hb.data(), dh::kDh16HeaderCrcOffset);
        for (int i = 0; i < 4; ++i) hb[dh::kDh16HeaderCrcOffset + i] = static_cast<uint8_t>(crc >> (8 * i));
        auto v = raw;
        std::copy_n(hb.data(), dh::kDh16HeaderSize, v.begin());
        expect_fail("crafted", std::move(v), expect);
    };
    craft_hdr([](dh::Dh16HeaderBytes& hb) { hb[80] = 1u; }, dh::Status::CorruptHeader);     // reserved != 0
    craft_hdr([](dh::Dh16HeaderBytes& hb) { hb[127] = 1u; }, dh::Status::CorruptHeader);    // padding != 0
    craft_hdr([](dh::Dh16HeaderBytes& hb) { hb[31] = 0x80u; }, dh::Status::CorruptHeader);  // unknown flag
    craft_hdr([](dh::Dh16HeaderBytes& hb) { hb[24] = 99u; }, dh::Status::InvalidFormat);    // unknown format
    craft_hdr([](dh::Dh16HeaderBytes& hb) { hb[40] += 4u; }, dh::Status::InvalidGeometry);  // weight_bytes mismatch

    // Directory / nonexistent fail closed
    dh::DraftHead16kHostImage tmp{};
    CHECK(dh::load_dh16_file(dir, tmp, {}, &err) == dh::Status::IoError);
    CHECK(dh::load_dh16_file(dir / "missing.dh16", tmp, {}, &err) == dh::Status::IoError);

    // Optional bitset omitted round-trip
    const auto no_bits = make_synthetic_image(dh::WeightFormat::Exl3_5b, 256u, 128u, 128u, 8u, 55u, false);
    const fs::path p_nobits = dir / "nobits.dh16";
    CHECK(dh::save_dh16_file(p_nobits, no_bits, {}, &err) == dh::Status::Ok);
    CHECK(dh::load_dh16_file(p_nobits, tmp, {}, &err) == dh::Status::Ok);
    CHECK(tmp.draft_head_bits.empty());

    fs::remove_all(dir, ec);
    std::printf("[PASS] test_dh16_container (round-trip + 14 corruption/boundary cases)\n");
}

// ----------------------------------------------------------------------------
// 7. Safetensors loader round-trip & strict header/payload rejection matrix
// ----------------------------------------------------------------------------
void test_safetensors_loader() {
    std::string err;
    for (dh::WeightFormat fmt : {dh::WeightFormat::Bf16, dh::WeightFormat::Fp16,
                                 dh::WeightFormat::Int8, dh::WeightFormat::Fp8E4M3,
                                 dh::WeightFormat::Fp8E5M2, dh::WeightFormat::Exl3_6b,
                                 dh::WeightFormat::Exl3_5b, dh::WeightFormat::Exl3_4b}) {
        const auto img = make_synthetic_image(fmt, 384u, 128u, 256u, 16u, 300u + static_cast<uint32_t>(fmt));
        const auto st_core = image_to_safetensors(img, false, true, true);
        const auto st_alias = image_to_safetensors(img, true, false, true);

        dh::ValidationOptions opt{};
        opt.require_bitset = true;
        dh::DraftHead16kHostImage out{};
        CHECK(dh::load_draft_head_safetensors_bytes(st_core.data(), st_core.size(), out, opt, &err) ==
              dh::Status::Ok);
        CHECK(out.format == img.format && out.weight_bytes == img.weight_bytes);
        CHECK(out.local_to_global == img.local_to_global && out.global_to_local == img.global_to_local);
        CHECK(out.draft_head_bits == img.draft_head_bits && out.row_scale == img.row_scale);

        opt.require_bitset = false;
        CHECK(dh::load_draft_head_safetensors_bytes(st_alias.data(), st_alias.size(), out, opt, &err) ==
              dh::Status::Ok);
        CHECK(out.draft_head_bits.empty());
    }

    // Corrupt header & payload matrix
    dh::DraftHead16kHostImage out{};
    auto st_load = [&](const std::vector<uint8_t>& buf, dh::ValidationOptions opt = {}) {
        std::string e;
        return dh::load_draft_head_safetensors_bytes(buf.data(), buf.size(), out, opt, &e);
    };
    auto wrap_raw_hdr = [](std::string_view json, std::vector<uint8_t> payload) {
        std::vector<uint8_t> buf;
        append_u64_le(buf, json.size());
        buf.insert(buf.end(), json.begin(), json.end());
        buf.insert(buf.end(), payload.begin(), payload.end());
        return buf;
    };

    CHECK(st_load({1, 2, 3}) == dh::Status::TruncatedOrTrailing);
    CHECK(st_load(wrap_raw_hdr("", {})) == dh::Status::CorruptHeader);
    CHECK(st_load(wrap_raw_hdr("not json", {})) == dh::Status::CorruptHeader);
    CHECK(st_load(wrap_raw_hdr("{} trailing", {})) == dh::Status::CorruptHeader);
    CHECK(st_load(wrap_raw_hdr("{\"a\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1]},"
                               "\"a\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
                               {0})) == dh::Status::CorruptHeader);
    CHECK(st_load(wrap_raw_hdr("{\"__metadata__\":{\"format\":\"wrong_v99\"}}", {})) ==
          dh::Status::InvalidFormat);
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[1,2],\"data_offsets\":[0,2]},"
                               "\"local_to_global\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[1,5]}}",
                               {0, 0, 0, 0, 0})) == dh::Status::CorruptHeader);  // overlap
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[1,2],\"data_offsets\":[0,2]},"
                               "\"local_to_global\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[4,8]}}",
                               std::vector<uint8_t>(8, 0))) == dh::Status::CorruptHeader);  // gap
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[1,2],\"data_offsets\":[0,2]}}",
                               std::vector<uint8_t>(3, 0))) == dh::Status::TruncatedOrTrailing);
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[01,2],\"data_offsets\":[0,2]}}",
                               {0, 0})) == dh::Status::CorruptHeader);  // leading zero
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[1,2],\"data_offsets\":[2,1]}}",
                               {0, 0})) == dh::Status::CorruptHeader);  // begin > end
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[1,2],\"data_offsets\":[0,2]},"
                               "\"new_to_full_id\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[2,6]},"
                               "\"local_to_global\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[6,10]}}",
                               std::vector<uint8_t>(10, 0))) == dh::Status::TensorMismatch);  // dual key
    CHECK(st_load(wrap_raw_hdr("{\"weight\":{\"dtype\":\"I8\",\"shape\":[1,2],\"data_offsets\":[0,2]},"
                               "\"new_to_full_id\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[2,6]},"
                               "\"extra\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[6,7]}}",
                               std::vector<uint8_t>(7, 0))) == dh::Status::TensorMismatch);  // extra key

    // Header length extending past EOF
    {
        std::vector<uint8_t> buf;
        append_u64_le(buf, 1000ull);
        buf.push_back('{');
        CHECK(st_load(buf) == dh::Status::TruncatedOrTrailing);
    }

    // Payload with NaN in BF16 rejected through safetensors path
    {
        auto bad = make_synthetic_image(dh::WeightFormat::Bf16, 256u, 128u, 64u, 16u, 501u);
        bad.weight_bytes[4] = 0xC1u;
        bad.weight_bytes[5] = 0x7Fu;
        const auto buf = image_to_safetensors(bad);
        CHECK(st_load(buf) == dh::Status::NonFiniteValue);
    }

    // Duplicate ID inside safetensors rejected
    {
        auto bad = make_synthetic_image(dh::WeightFormat::Int8, 256u, 128u, 64u, 16u, 502u);
        bad.local_to_global[20] = bad.local_to_global[21];
        const auto buf = image_to_safetensors(bad);
        CHECK(st_load(buf) == dh::Status::DuplicateId);
    }

    // Missing row_scale on INT8 rejected
    {
        std::vector<uint8_t> raw_w(128u * 64u, 0u);
        std::vector<uint8_t> raw_l2g;
        for (uint32_t i = 0u; i < 128u; ++i) append_u32_le(raw_l2g, i);
        std::vector<uint8_t> raw_g2l;
        for (uint32_t i = 0u; i < 256u; ++i) append_i32_le(raw_g2l, i < 128u ? static_cast<int32_t>(i) : -1);
        const auto buf = serialize_safetensors(
            {{"format", "core_v7_draft_head_16k_v1"}, {"weight_format", "int8"}},
            {{"weight", "I8", {128, 64}, raw_w},
             {"new_to_full_id", "U32", {128}, raw_l2g},
             {"full_to_draft_id", "I32", {256}, raw_g2l}});
        CHECK(st_load(buf) == dh::Status::TensorMissing);
    }

    // max_file_bytes guard
    {
        const auto img = make_synthetic_image(dh::WeightFormat::Int8, 256u, 128u, 64u, 16u, 503u);
        const auto buf = image_to_safetensors(img);
        dh::ValidationOptions opt{};
        opt.max_file_bytes = buf.size() - 1u;
        CHECK(st_load(buf, opt) == dh::Status::BudgetExceeded);
    }

    std::printf("[PASS] test_safetensors_loader (8 formats + aliases + 18 corruption cases)\n");
}

// ----------------------------------------------------------------------------
// 8. Exact TV=0 lossless remap & rejection sampling verification
// ----------------------------------------------------------------------------
void test_tv0_lossless_remap_and_verify() {
    const auto l2g = make_bijective_l2g(dh::kFullVocab, dh::kDraftVocab, dh::kSpecialPinCount, 4242u);
    std::vector<int32_t> g2l;
    std::vector<uint64_t> bits;
    std::string err;
    CHECK(dh::build_inverse_tables(l2g.data(), dh::kDraftVocab, dh::kFullVocab,
                                   dh::kSpecialPinCount, g2l, bits, true, true,
                                   &err) == dh::Status::Ok);

    // Construct Zipf-like target over all 147,456 tokens (with significant OOV mass)
    std::mt19937_64 rng(987654321ull);
    std::normal_distribution<double> noise(0.0, 0.8);
    std::vector<double> p_full(dh::kFullVocab, 0.0);
    double p_sum = 0.0;
    for (uint32_t g = 0u; g < dh::kFullVocab; ++g) {
        const double w = (g < 16384u) ? (1.0 / (g + 10.0)) : (0.015 / ((g - 16384u) + 50.0));
        p_full[g] = w;
        p_sum += w;
    }
    for (double& p : p_full) p /= p_sum;

    // 8a. Target-restricted draft -> TV == 0, E[accept] == subset mass
    std::vector<double> q_local(dh::kDraftVocab, 0.0);
    double subset_mass = 0.0;
    for (uint32_t i = 0u; i < dh::kDraftVocab; ++i) {
        q_local[i] = p_full[l2g[i]];
        subset_mass += q_local[i];
    }
    dh::Tv0VerificationResult r1{};
    CHECK(dh::verify_tv0_lossless_analytic(p_full.data(), q_local.data(), l2g.data(), g2l.data(),
                                           dh::kDraftVocab, dh::kFullVocab, r1));
    CHECK(r1.exact_lossless && r1.tv_distance <= 1e-12 && r1.oov_max_abs_error <= 1e-12);
    CHECK(r1.oov_target_mass > 0.01);
    CHECK(std::fabs(r1.oov_emitted_mass - r1.oov_target_mass) <= 1e-12);
    CHECK(std::fabs(r1.expected_accept_rate - subset_mass) <= 1e-12);
    CHECK(std::fabs(r1.expected_accept_rate + r1.expected_reject_rate - 1.0) <= 1e-12);

    // 8b. Perturbed/mismatched draft -> STILL TV == 0 (only accept rate drops)
    std::vector<double> q_pert(dh::kDraftVocab, 0.0);
    for (uint32_t i = 0u; i < dh::kDraftVocab; ++i) {
        q_pert[i] = q_local[i] * std::exp(noise(rng));
    }
    dh::Tv0VerificationResult r2{};
    CHECK(dh::verify_tv0_lossless_analytic(p_full.data(), q_pert.data(), l2g.data(), g2l.data(),
                                           dh::kDraftVocab, dh::kFullVocab, r2));
    CHECK(r2.exact_lossless && r2.tv_distance <= 1e-12 && r2.expected_accept_rate < r1.expected_accept_rate);

    // 8c. OOV-dominated target (> 99.9% mass outside 16K) -> STILL TV == 0
    std::vector<double> p_oov(dh::kFullVocab, 0.0);
    for (uint32_t g = 0u; g < dh::kFullVocab; ++g) {
        p_oov[g] = (g2l[g] >= 0) ? 1e-9 : p_full[g];
    }
    dh::Tv0VerificationResult r3{};
    CHECK(dh::verify_tv0_lossless_analytic(p_oov.data(), q_local.data(), l2g.data(), g2l.data(),
                                           dh::kDraftVocab, dh::kFullVocab, r3));
    CHECK(r3.exact_lossless && r3.oov_target_mass > 0.99 && r3.oov_max_abs_error <= 1e-12);

    // 8d. Fail-closed TV=0 inputs
    {
        dh::Tv0VerificationResult r_bad{};
        auto bad_p = p_full;
        bad_p[10] = std::numeric_limits<double>::quiet_NaN();
        CHECK(!dh::verify_tv0_lossless_analytic(bad_p.data(), q_local.data(), l2g.data(), g2l.data(),
                                                dh::kDraftVocab, dh::kFullVocab, r_bad));
        auto neg_q = q_local;
        neg_q[3] = -1e-6;
        CHECK(!dh::verify_tv0_lossless_analytic(p_full.data(), neg_q.data(), l2g.data(), g2l.data(),
                                                dh::kDraftVocab, dh::kFullVocab, r_bad));
        std::vector<double> zeros(dh::kDraftVocab, 0.0);
        CHECK(!dh::verify_tv0_lossless_analytic(p_full.data(), zeros.data(), l2g.data(), g2l.data(),
                                                dh::kDraftVocab, dh::kFullVocab, r_bad));
    }

    // 8e. Monte Carlo online sample_verified_token + scatter + residual on V=512, D_v=64
    {
        constexpr uint32_t kV = 512u;
        constexpr uint32_t kDv = 64u;
        const auto sl2g = make_bijective_l2g(kV, kDv, 8u, 77u);
        std::vector<int32_t> sg2l;
        std::vector<uint64_t> sbits;
        CHECK(dh::build_inverse_tables(sl2g.data(), kDv, kV, 8u, sg2l, sbits, false, true, &err) ==
              dh::Status::Ok);

        std::normal_distribution<double> ldist(0.0, 1.5);
        std::vector<double> sp(kV, 0.0), sq(kDv, 0.0), sq_full(kV, 0.0), sres(kV, 0.0);
        double max_l = -1e30;
        for (uint32_t g = 0u; g < kV; ++g) { sp[g] = ldist(rng); max_l = std::max(max_l, sp[g]); }
        double sum_p = 0.0;
        for (double& x : sp) { x = std::exp(x - max_l); sum_p += x; }
        for (double& x : sp) x /= sum_p;
        double sum_q = 0.0;
        for (uint32_t i = 0u; i < kDv; ++i) {
            sq[i] = sp[sl2g[i]] * std::exp(0.35 * ldist(rng));
            sum_q += sq[i];
        }
        for (double& x : sq) x /= sum_q;
        CHECK(dh::scatter_draft_probs_to_full(sq.data(), sl2g.data(), kDv, sq_full.data(), kV));
        // Duplicate detection on scatter
        auto dup_sl2g = sl2g;
        dup_sl2g[10] = dup_sl2g[11];
        CHECK(!dh::scatter_draft_probs_to_full(sq.data(), dup_sl2g.data(), kDv, sq_full.data(), kV));
        CHECK(dh::scatter_draft_probs_to_full(sq.data(), sl2g.data(), kDv, sq_full.data(), kV));

        double res_mass = 0.0;
        CHECK(dh::compute_residual_probs(sp.data(), sq.data(), sl2g.data(), sg2l.data(), kDv, kV,
                                         sres.data(), &res_mass));
        CHECK(res_mass > 0.1 && res_mass < 0.99);
        double res_sum = std::accumulate(sres.begin(), sres.end(), 0.0);
        CHECK(std::fabs(res_sum - 1.0) < 1e-12);

        dh::Tv0VerificationResult sr{};
        CHECK(dh::verify_tv0_lossless_analytic(sp.data(), sq.data(), sl2g.data(), sg2l.data(), kDv, kV, sr));
        CHECK(sr.exact_lossless && sr.tv_distance <= 1e-12);

        std::discrete_distribution<uint32_t> draft_draw(sq.begin(), sq.end());
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        constexpr int kSamples = 150000;
        std::vector<double> emp(kV, 0.0);
        int accepted_cnt = 0;
        int oov_cnt = 0;
        for (int s = 0; s < kSamples; ++s) {
            const uint32_t draft_lid = draft_draw(rng);
            uint32_t out_gid = 0u;
            bool acc = false;
            CHECK(dh::sample_verified_token(sp.data(), sq.data(), sl2g.data(), sg2l.data(), kDv, kV,
                                            draft_lid, u01(rng), u01(rng), &out_gid, &acc));
            emp[out_gid] += 1.0;
            if (acc) ++accepted_cnt;
            if (sg2l[out_gid] == dh::kOovLocalId) ++oov_cnt;
        }
        for (double& x : emp) x /= static_cast<double>(kSamples);
        const double mc_tv = dh::total_variation_distance(emp.data(), sp.data(), kV);
        const double mc_acc = static_cast<double>(accepted_cnt) / static_cast<double>(kSamples);
        const double exp_oov = sr.oov_target_mass * static_cast<double>(kSamples);
        CHECK(mc_tv < 0.03);
        CHECK(std::fabs(mc_acc - sr.expected_accept_rate) < 0.01);
        CHECK(std::fabs(static_cast<double>(oov_cnt) - exp_oov) < 4.5 * std::sqrt(exp_oov + 1.0));
        // Invalid variate rejected
        uint32_t dummy = 0u;
        CHECK(!dh::sample_verified_token(sp.data(), sq.data(), sl2g.data(), sg2l.data(), kDv, kV,
                                         0u, 1.0, 0.5, &dummy));
        CHECK(!dh::sample_verified_token(sp.data(), sq.data(), sl2g.data(), sg2l.data(), kDv, kV,
                                         kDv, 0.5, 0.5, &dummy));
    }

    std::printf(
        "[PASS] test_tv0_lossless_remap_and_verify "
        "(V=147,456 TV=%.2e, oov_mass=%.4f, acc=%.4f -> pert %.4f)\n",
        r1.tv_distance, r1.oov_target_mass, r1.expected_accept_rate, r2.expected_accept_rate);
}

// ----------------------------------------------------------------------------
// 9. CPU reference matvec (all 8 formats), softmax, argmax & top-K scorer
// ----------------------------------------------------------------------------
void test_matvec_and_scorer() {
    std::mt19937 rng(314159u);
    std::normal_distribution<float> hdist(0.0f, 0.4f);

    // Reference check across all 8 formats (including 2-ring d=512 EXL3-5b!)
    auto check_fmt = [&](dh::WeightFormat fmt, uint32_t d) {
        const auto img = make_synthetic_image(fmt, 256u, 128u, d, 16u, 800u + d + static_cast<uint32_t>(fmt));
        std::vector<float> h(d);
        std::vector<uint16_t> h16(d);
        std::vector<float> h_scratch(d);
        for (uint32_t i = 0u; i < d; ++i) {
            h[i] = hdist(rng);
            h16[i] = dh::f32_to_f16_rne(h[i]);
        }
        std::vector<float> logits(128u, 0.0f);
        std::vector<float> logits16(128u, 0.0f);
        CHECK(dh::matvec_cpu(img.view(), h.data(), logits.data()));
        CHECK(dh::matvec_cpu_f16_in(img.view(), h16.data(), logits16.data(), h_scratch.data()));

        // Independent row-0..127 reference check
        for (uint32_t r = 0u; r < 128u; ++r) {
            double ref = 0.0;
            if (fmt == dh::WeightFormat::Bf16) {
                for (uint32_t i = 0u; i < d; ++i) {
                    const uint64_t o = (static_cast<uint64_t>(r) * d + i) * 2u;
                    const uint16_t b = static_cast<uint16_t>(img.weight_bytes[o]) |
                                       (static_cast<uint16_t>(img.weight_bytes[o + 1u]) << 8);
                    ref = std::fma(static_cast<double>(dh::bf16_to_f32(b)), static_cast<double>(h[i]), ref);
                }
            } else if (fmt == dh::WeightFormat::Fp16) {
                for (uint32_t i = 0u; i < d; ++i) {
                    const uint64_t o = (static_cast<uint64_t>(r) * d + i) * 2u;
                    const uint16_t b = static_cast<uint16_t>(img.weight_bytes[o]) |
                                       (static_cast<uint16_t>(img.weight_bytes[o + 1u]) << 8);
                    ref = std::fma(static_cast<double>(dh::f16_to_f32(b)), static_cast<double>(h[i]), ref);
                }
            } else if (fmt == dh::WeightFormat::Int8) {
                for (uint32_t i = 0u; i < d; ++i) {
                    const int8_t q = static_cast<int8_t>(img.weight_bytes[static_cast<uint64_t>(r) * d + i]);
                    ref = std::fma(static_cast<double>(q), static_cast<double>(h[i]), ref);
                }
                ref *= static_cast<double>(img.row_scale[r]);
            } else if (fmt == dh::WeightFormat::Fp8E4M3) {
                for (uint32_t i = 0u; i < d; ++i) {
                    ref = std::fma(static_cast<double>(dh::fp8_e4m3fn_to_f32(
                                       img.weight_bytes[static_cast<uint64_t>(r) * d + i])),
                                   static_cast<double>(h[i]), ref);
                }
                ref *= static_cast<double>(img.row_scale[r]);
            } else if (fmt == dh::WeightFormat::Fp8E5M2) {
                for (uint32_t i = 0u; i < d; ++i) {
                    ref = std::fma(static_cast<double>(dh::fp8_e5m2_to_f32(
                                       img.weight_bytes[static_cast<uint64_t>(r) * d + i])),
                                   static_cast<double>(h[i]), ref);
                }
                ref *= static_cast<double>(img.row_scale[r]);
            } else {
                const uint32_t bpw = dh::format_bits_per_weight(fmt);
                const uint32_t wpr_w = img.weights_per_ring;
                const uint32_t wpr_words = dh::exl3_words_per_ring(fmt, wpr_w);
                std::vector<uint32_t> ring(wpr_words);
                for (uint32_t rg = 0u; rg < img.rings_per_row; ++rg) {
                    const uint64_t ro = (static_cast<uint64_t>(r) * img.rings_per_row + rg) * wpr_words * 4u;
                    for (uint32_t w = 0u; w < wpr_words; ++w) {
                        uint32_t u = 0u;
                        for (int k = 0; k < 4; ++k) u |= static_cast<uint32_t>(img.weight_bytes[ro + w * 4u + k]) << (8 * k);
                        ring[w] = u;
                    }
                    for (uint32_t i = 0u; i < wpr_w; ++i) {
                        const uint32_t st = dh::read_ring_state16(ring.data(), bpw, wpr_w, i);
                        ref = std::fma(static_cast<double>(dh::decode_mul1_f32(st)),
                                       static_cast<double>(h[rg * wpr_w + i]), ref);
                    }
                }
                ref *= static_cast<double>(img.row_scale[r]);
            }
            CHECK(std::fabs(logits[r] - static_cast<float>(ref)) <= 1e-6f * (1.0f + std::fabs(logits[r])));
            CHECK(std::isfinite(logits16[r]));
        }

        // Fail-closed on NaN hidden input
        h[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!dh::matvec_cpu(img.view(), h.data(), logits.data()));
        h16[0] = 0x7E00u;  // FP16 NaN
        CHECK(!dh::matvec_cpu_f16_in(img.view(), h16.data(), logits16.data(), h_scratch.data()));
    };

    check_fmt(dh::WeightFormat::Bf16, 128u);
    check_fmt(dh::WeightFormat::Fp16, 128u);
    check_fmt(dh::WeightFormat::Int8, 128u);
    check_fmt(dh::WeightFormat::Fp8E4M3, 128u);
    check_fmt(dh::WeightFormat::Fp8E5M2, 128u);
    check_fmt(dh::WeightFormat::Exl3_6b, 512u);
    check_fmt(dh::WeightFormat::Exl3_5b, 512u);
    check_fmt(dh::WeightFormat::Exl3_5b, 128u);
    check_fmt(dh::WeightFormat::Exl3_4b, 256u);

    // Deterministic argmax, top-K tie-break (smaller global_id wins), softmax, full-logit remap
    const std::array<uint32_t, 6> l2g = {50u, 20u, 70u, 10u, 90u, 30u};
    const std::array<float, 6> logits = {1.0f, 3.5f, 2.0f, 3.5f, -0.5f, 3.5f};

    dh::ScoredToken top1{};
    CHECK(dh::argmax_local_and_global(logits.data(), 6u, l2g.data(), 100u, top1));
    CHECK(top1.local_id == 3u && top1.global_id == 10u && top1.logit == 3.5f);

    std::array<dh::ScoredToken, 8> tk{};
    uint32_t count = 0u;
    CHECK(dh::topk_local_and_global(logits.data(), 6u, l2g.data(), 100u, 4u, tk.data(), &count));
    CHECK(count == 4u);
    CHECK(tk[0].global_id == 10u && tk[1].global_id == 20u && tk[2].global_id == 30u && tk[3].global_id == 70u);

    // k > draft_vocab clamps cleanly
    CHECK(dh::topk_local_and_global(logits.data(), 6u, l2g.data(), 100u, 8u, tk.data(), &count));
    CHECK(count == 6u && tk[5].global_id == 90u);

    // Softmax normalization & shift invariance
    std::array<double, 6> p1{}, p2{};
    std::array<float, 6> shifted{};
    for (std::size_t i = 0u; i < 6u; ++i) shifted[i] = logits[i] + 500.0f;
    CHECK(dh::softmax_local_f64(logits.data(), 6u, p1.data(), 0.7f));
    CHECK(dh::softmax_local_f64(shifted.data(), 6u, p2.data(), 0.7f));
    CHECK(std::fabs(std::accumulate(p1.begin(), p1.end(), 0.0) - 1.0) < 1e-12);
    CHECK(dh::total_variation_distance(p1.data(), p2.data(), 6u) < 1e-12);

    // Full-logit remap (OOV = -Inf)
    std::vector<float> full_logits(100u, 0.0f);
    CHECK(dh::remap_logits_to_full(logits.data(), l2g.data(), 6u, full_logits.data(), 100u));
    CHECK(full_logits[10] == 3.5f && full_logits[90] == -0.5f && std::isinf(full_logits[0]) && full_logits[0] < 0.0f);

    // Fail-closed scorer inputs
    auto bad_logits = logits;
    bad_logits[2] = std::numeric_limits<float>::infinity();
    CHECK(!dh::argmax_local_and_global(bad_logits.data(), 6u, l2g.data(), 100u, top1));
    CHECK(!dh::topk_local_and_global(bad_logits.data(), 6u, l2g.data(), 100u, 3u, tk.data(), &count));
    CHECK(!dh::softmax_local_f64(bad_logits.data(), 6u, p1.data(), 1.0f));
    CHECK(!dh::softmax_local_f64(logits.data(), 6u, p1.data(), 0.0f));
    CHECK(!dh::topk_local_and_global(logits.data(), 6u, l2g.data(), 100u, 0u, tk.data(), &count));
    auto oob_l2g = l2g;
    oob_l2g[0] = 100u;
    CHECK(!dh::argmax_local_and_global(logits.data(), 6u, oob_l2g.data(), 100u, top1));
    CHECK(!dh::topk_local_and_global(logits.data(), 6u, oob_l2g.data(), 100u, 3u, tk.data(), &count));

    std::printf("[PASS] test_matvec_and_scorer (8 formats incl. 2-ring EXL3-5b + softmax/argmax/top-K)\n");
}

// Optional interop test against a real safetensors file emitted by
// C:\AI\nemochonk-lab\scripts\build_16k_draft_head_core_v7.py
void test_external_safetensors(const std::filesystem::path& path) {
    dh::DraftHead16kHostImage img{};
    dh::ValidationOptions opt{};
    opt.require_bitset = true;
    std::string err;
    const dh::Status st = dh::load_draft_head_safetensors_file(path, img, opt, &err);
    if (st != dh::Status::Ok) {
        std::fprintf(stderr, "External safetensors load failed (%.*s): %s\n",
                     static_cast<int>(dh::status_name(st).size()), dh::status_name(st).data(),
                     err.c_str());
    }
    CHECK(st == dh::Status::Ok);
    if (st == dh::Status::Ok) {
        std::vector<float> h(img.hidden_dim, 0.05f);
        std::vector<float> logits(img.draft_vocab, 0.0f);
        CHECK(dh::matvec_cpu(img.view(), h.data(), logits.data()));
        dh::ScoredToken top1{};
        CHECK(dh::argmax_local_and_global(logits.data(), img.draft_vocab,
                                          img.local_to_global.data(), img.full_vocab, top1));
        std::printf("[PASS] test_external_safetensors (%s, fmt=%.*s, V=%u->%u, d=%u, top1_gid=%u)\n",
                    path.filename().string().c_str(),
                    static_cast<int>(dh::format_name(img.format).size()),
                    dh::format_name(img.format).data(),
                    img.full_vocab, img.draft_vocab, img.hidden_dim, top1.global_id);
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_env_gate();
    test_byte_budgets_and_helpers();
    test_scalar_converters();
    test_vocab_bijection_validator();
    test_image_validator();
    test_dh16_container();
    test_safetensors_loader();
    test_tv0_lossless_remap_and_verify();
    test_matvec_and_scorer();

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--safetensors") {
            test_external_safetensors(argv[i + 1]);
            ++i;
        }
    }

    std::printf("SUMMARY: %d passed, %d failed\n", g_checks - g_failures, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
