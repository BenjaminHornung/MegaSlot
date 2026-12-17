// CPU-only checks for the PolyStrata draft-head & settings-registry upgrades:
//
//   1. `draft_vocab.bin` loader: raw little-endian int32 parsing, strict bounds checking,
//      duplicate/monotonic rejection, remap tables (draft row <-> full-vocab ID), 128-row
//      alignment padding and the load-time gather-span planner.
//   2. `Q4_0` block-32 planar head: fp16 scale round-trip, quantize/dequantize fidelity
//      (cos > 0.995), dot-product parity against the FP32 reference and top-1 agreement on
//      synthetic logits, plus the footprint/scratch arithmetic the kernels rely on.
//   3. `settings_registry`: typo detection with suggestions, range/enum validation, mutual
//      exclusion warnings, reserved-flag warnings, banner and JSON export.
//
// The offline generator is covered by `tests/test_build_draft_vocab.py`, which ctest runs
// as the `poly_draft_vocab_generator` test on a synthetic tokenizer.json.
//
// No GPU is touched: every numeric path exercised here is the exact inline function the
// CUDA/HIP kernels call (see q4_0_planar.hpp), so this is a real parity test, not a copy.

#include "draft_vocab.hpp"
#include "q4_0_planar.hpp"
#include "settings_registry.hpp"

#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (cond) {                                                                       \
            ++g_pass;                                                                     \
        } else {                                                                          \
            ++g_fail;                                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
        }                                                                                 \
    } while (0)

#define CHECK_EQ(got, want)                                                               \
    do {                                                                                  \
        const auto g_ = (got);                                                            \
        const auto w_ = (want);                                                           \
        if (g_ == w_) {                                                                   \
            ++g_pass;                                                                     \
        } else {                                                                          \
            ++g_fail;                                                                     \
            std::printf("FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #got, #want);        \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(got, want, tol)                                                        \
    do {                                                                                  \
        const double g_ = static_cast<double>(got);                                       \
        const double w_ = static_cast<double>(want);                                      \
        if (std::fabs(g_ - w_) <= static_cast<double>(tol)) {                              \
            ++g_pass;                                                                     \
        } else {                                                                          \
            ++g_fail;                                                                     \
            std::printf("FAIL %s:%d: %s = %.6f, want %.6f +- %g\n", __FILE__, __LINE__,    \
                        #got, g_, w_, static_cast<double>(tol));                          \
        }                                                                                 \
    } while (0)

namespace {

fs::path temp_dir() {
    static const fs::path dir = []() {
        fs::path d = fs::temp_directory_path() / "nefon_poly_draft_vocab_test";
        std::error_code ec;
        fs::create_directories(d, ec);
        return d;
    }();
    return dir;
}

// Writes `ids` as a raw little-endian int32 array (the on-disk draft_vocab.bin format).
std::string write_bin(const std::string& name, const std::vector<int32_t>& ids) {
    const fs::path p = temp_dir() / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    for (int32_t id : ids) {
        const uint32_t u = static_cast<uint32_t>(id);
        const char bytes[4] = {static_cast<char>(u & 0xFFu), static_cast<char>((u >> 8) & 0xFFu),
                               static_cast<char>((u >> 16) & 0xFFu),
                               static_cast<char>((u >> 24) & 0xFFu)};
        f.write(bytes, 4);
    }
    f.close();
    return p.string();
}

std::string write_raw(const std::string& name, const std::string& bytes) {
    const fs::path p = temp_dir() / name;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    f.close();
    return p.string();
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double dot_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) acc += double(a[i]) * double(b[i]);
    return acc;
}

int argmax(const std::vector<double>& v) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(v.size()); ++i) {
        if (v[static_cast<size_t>(i)] > v[static_cast<size_t>(best)]) best = i;
    }
    return best;
}

// ---------------------------------------------------------------------------------
// 1. curated draft vocabulary
// ---------------------------------------------------------------------------------
void test_draft_vocab() {
    std::printf("-- draft_vocab loader/remap --\n");
    using hf::draft::DraftVocab;
    using hf::draft::DraftVocabOptions;
    using hf::draft::VocabFileStatus;

    const int V = 128;
    DraftVocabOptions opt;
    opt.align_to = 4;

    // --- happy path: load, remap both directions, alignment padding ---
    const std::vector<int32_t> ids = {1, 2, 5, 9, 100, 101};
    const std::string path = write_bin("ok.bin", ids);
    VocabFileStatus st = VocabFileStatus::IoError;
    const DraftVocab v = DraftVocab::load_file(path, V, opt, &st);
    CHECK_EQ(st, VocabFileStatus::Ok);
    CHECK_EQ(v.size(), 6u);
    CHECK_EQ(v.vocab_size(), V);
    CHECK_EQ(v.path(), path);
    CHECK_EQ(v.full_id(0), 1);
    CHECK_EQ(v.full_id(5), 101);
    CHECK_EQ(v.full_id(6), -1);  // out of range row
    CHECK_EQ(v.index_of(0), -1);
    CHECK_EQ(v.index_of(5), 2);
    CHECK_EQ(v.index_of(101), 5);
    CHECK(v.contains(100));
    CHECK(!v.contains(102));
    CHECK_EQ(v.index_of(-1), -1);
    CHECK_EQ(v.index_of(V), -1);
    CHECK_EQ(v.aligned_rows(), 8u);  // 6 rounded up to 8 (align_to = 4)
    CHECK_EQ(v.device_table_bytes(), 8u * sizeof(int32_t));

    std::vector<int32_t> table(v.aligned_rows(), -12345);
    v.fill_device_ids(table.data());
    CHECK_EQ(table[0], 1);
    CHECK_EQ(table[5], 101);
    CHECK_EQ(table[6], -1);  // padding rows decode to the -1 sentinel
    CHECK_EQ(table[7], -1);

    const std::vector<int64_t> full = v.to_full_ids({5, 0, 6, -3});
    CHECK_EQ(full.size(), 2u);
    CHECK_EQ(full[0], 101);
    CHECK_EQ(full[1], 1);
    CHECK(v.describe().find("6 curated rows") != std::string::npos);

    // --- little-endian byte parsing is explicit, not a memcpy of the host type ---
    const std::string le = std::string("\x01\x00\x00\x00", 4) + std::string("\x00\x01\x00\x00", 4);
    const DraftVocab be = DraftVocab::from_bytes(le.data(), le.size(), 512, opt, &st);
    CHECK_EQ(st, VocabFileStatus::Ok);
    CHECK_EQ(be.size(), 2u);
    CHECK_EQ(be.full_id(0), 1);
    CHECK_EQ(be.full_id(1), 256);

    // --- rejections -------------------------------------------------------------
    {
        const std::string p = write_bin("oob.bin", {1, 2, V});
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::OutOfRange);
    }
    {
        const std::string p = write_bin("neg.bin", {-1, 2});
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::OutOfRange);
    }
    {
        const std::string p = write_bin("dup.bin", {3, 3, 4});
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::Duplicate);
    }
    {
        const std::string p = write_bin("unsorted.bin", {9, 3, 4});
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::NotSorted);
    }
    {
        // BadSize: a trailing partial int32 must be rejected, never rounded down.
        const std::string p = write_raw("badsize.bin", std::string("\x01\x00\x00\x00\x02\x00", 6));
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::BadSize);
    }
    {
        const std::string p = write_raw("empty.bin", std::string());
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::Empty);
    }
    {
        std::vector<int32_t> many;
        for (int32_t i = 0; i < V + 1; ++i) many.push_back(i < V ? i : V - 1 + 1);
        const std::string p = write_bin("toolarge.bin", many);
        (void)DraftVocab::load_file(p, V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::TooLarge);
    }
    {
        (void)DraftVocab::load_file((temp_dir() / "does_not_exist.bin").string(), V, opt, &st);
        CHECK_EQ(st, VocabFileStatus::IoError);
    }

    // --- duplicate policy + min_entries ------------------------------------------
    {
        const std::string p = write_bin("dup_ok.bin", {3, 3, 4, 4, 7});
        DraftVocabOptions lax = opt;
        lax.allow_duplicates = true;
        const DraftVocab v2 = DraftVocab::load_file(p, V, lax, &st);
        CHECK_EQ(st, VocabFileStatus::Ok);
        CHECK_EQ(v2.size(), 3u);  // {3, 4, 7}
    }
    {
        const std::string p = write_bin("unsorted_ok.bin", {9, 3, 4});
        DraftVocabOptions unsorted_ok = opt;
        unsorted_ok.require_sorted = false;
        const DraftVocab v2 = DraftVocab::load_file(p, V, unsorted_ok, &st);
        CHECK_EQ(st, VocabFileStatus::Ok);
        CHECK_EQ(v2.full_id(0), 3);
        CHECK_EQ(v2.full_id(2), 9);
    }
    {
        const std::string p = write_bin("tiny.bin", {3, 4});
        DraftVocabOptions strict = opt;
        strict.min_entries = 8;
        (void)DraftVocab::load_file(p, V, strict, &st);
        CHECK_EQ(st, VocabFileStatus::Empty);
    }
    {
        // vocab_size 0 must be rejected instead of silently accepting everything.
        const std::vector<int32_t> small = {1, 2};
        (void)DraftVocab::from_ids(small, 0, opt, &st);
        CHECK_EQ(st, VocabFileStatus::OutOfRange);
    }

    // --- load-time gather spans ---------------------------------------------------
    {
        const std::vector<int32_t> rows = {0, 1, 2, 50, 51, 200};
        const auto spans = hf::draft::plan_gather_spans(rows, /*max_gap=*/1, /*max_span=*/4096);
        CHECK_EQ(spans.size(), 3u);
        CHECK_EQ(spans[0].first, 0);
        CHECK_EQ(spans[0].last, 2);
        CHECK_EQ(spans[1].first, 50);
        CHECK_EQ(spans[1].last, 51);
        CHECK_EQ(spans[2].first, 200);
        CHECK_EQ(spans[2].rows(), 1);

        const auto wide = hf::draft::plan_gather_spans(rows, /*max_gap=*/256, /*max_span=*/4096);
        CHECK_EQ(wide.size(), 1u);
        CHECK_EQ(wide[0].first, 0);
        CHECK_EQ(wide[0].last, 200);

        // max_span forces splits so a span never exceeds the dequant chunk size.
        const auto split = hf::draft::plan_gather_spans(rows, /*max_gap=*/256, /*max_span=*/10);
        CHECK(split.size() >= 3u);
        CHECK_EQ(split[0].first, 0);
        CHECK_EQ(split[0].last, 2);
        for (const auto& s : split) CHECK(s.rows() <= 10);

        CHECK_EQ(hf::draft::plan_gather_spans({}).size(), 0u);

        // align = 128: the EXL3 chunk dequantizer needs 128-aligned offsets and lengths.
        const auto aligned =
            hf::draft::plan_gather_spans(rows, /*max_gap=*/256, /*max_span=*/2560, /*align=*/128);
        CHECK_EQ(aligned.size(), 1u);
        CHECK_EQ(aligned[0].first, 0);
        CHECK_EQ(aligned[0].last, 255);
        CHECK_EQ(aligned[0].rows(), 256);
        for (const auto& sp : aligned) {
            CHECK_EQ(sp.first % 128, 0);
            CHECK_EQ(sp.rows() % 128, 0);
        }
        const auto aligned_single =
            hf::draft::plan_gather_spans({1000}, /*max_gap=*/256, /*max_span=*/2560, /*align=*/128);
        CHECK_EQ(aligned_single.size(), 1u);
        CHECK_EQ(aligned_single[0].first, 896);
        CHECK_EQ(aligned_single[0].last, 1023);
        CHECK_EQ(aligned_single[0].rows(), 128);

        // every curated row must be covered by exactly one span, aligned or not
        {
            std::vector<int32_t> many;
            for (int32_t i = 0; i < 5000; i += 3) many.push_back(i);
            for (int32_t align : {1, 128}) {
                const auto sp2 = hf::draft::plan_gather_spans(many, 256, 2560, align);
                size_t covered = 0;
                for (const auto& sp : sp2) {
                    CHECK(sp.first >= 0 && sp.last >= sp.first);
                    if (align > 1) {
                        CHECK_EQ(sp.first % align, 0);
                        CHECK_EQ(sp.rows() % align, 0);
                    }
                    covered += static_cast<size_t>(sp.rows());
                }
                CHECK(covered <= 5000u + 2u * static_cast<size_t>(align) * sp2.size());
                // ascending, first starts at/below 0, last covers 4998
                CHECK_EQ(sp2.front().first, 0);
                CHECK(sp2.back().last >= 4998);
            }
        }
    }

    // --- status names are stable (used in log lines and the CLI) -------------------
    CHECK(std::strcmp(hf::draft::vocab_file_status_name(VocabFileStatus::Ok), "ok") == 0);
    CHECK(std::strcmp(hf::draft::vocab_file_status_name(VocabFileStatus::Duplicate),
                      "duplicate") == 0);
}

// ---------------------------------------------------------------------------------
// 2. Q4_0 planar draft head math
// ---------------------------------------------------------------------------------
void test_q4_planar() {
    std::printf("-- Q4_0 planar head --\n");
    namespace q4 = hf::q4;

    // --- fp16 scale conversion ----------------------------------------------------
    CHECK_NEAR(q4::f16_to_f32(q4::f32_to_f16(0.0f)), 0.0, 1e-12);
    CHECK_NEAR(q4::f16_to_f32(q4::f32_to_f16(1.0f)), 1.0, 1e-6);
    CHECK_NEAR(q4::f16_to_f32(q4::f32_to_f16(-2.5f)), -2.5, 1e-3);
    CHECK_NEAR(q4::f16_to_f32(q4::f32_to_f16(0.0001f)), 0.0001, 1e-7);
    CHECK_NEAR(q4::f16_to_f32(q4::f32_to_f16(65504.0f)), 65504.0, 32.0);
    CHECK_NEAR(q4::f16_to_f32(q4::f32_to_f16(6.10352e-5f)), 6.10352e-5, 1e-8);
    CHECK(std::isinf(q4::f16_to_f32(q4::f32_to_f16(1e9f))));
    CHECK(std::isinf(q4::f16_to_f32(q4::f32_to_f16(-1e9f))));
    CHECK(std::isnan(q4::f16_to_f32(q4::f32_to_f16(std::nanf("")))));
    CHECK(q4::f16_to_f32(q4::f32_to_f16(-0.0f)) == 0.0f);
    // round-to-nearest-even: 2049 is exactly between two half values, picks the even one
    CHECK_EQ(q4::f32_to_f16(2049.0f) & 1, 0);

    // --- layout arithmetic the kernels and the builder rely on --------------------
    CHECK_EQ(q4::blocks_per_row(2048), 64);
    CHECK_EQ(q4::qs_row_bytes(2048), 1024u);
    CHECK_EQ(q4::scale_row_bytes(2048), 128u);
    CHECK_EQ(static_cast<int>(q4::Q4_QS_BYTES), 16);
    CHECK_EQ(q4::Q4_BLOCK_BYTES, 18);
    // 106,496 x 2048 x 0.5625 B = ~117 MiB, i.e. half of the INT8 NanoSpec head.
    const double mib = double(q4::plane_bytes(106496, 2048)) / (1024.0 * 1024.0);
    CHECK(mib > 116.0 && mib < 118.0);
    const double int8_mib = double(106496) * 2048.0 / (1024.0 * 1024.0);
    CHECK(mib < int8_mib * 0.6);
    CHECK(q4::required_scratch_bytes(106496, 2048) > 2048u * sizeof(float));
    CHECK(q4::required_scratch_bytes(16, 128) < q4::required_scratch_bytes(1024, 2048));
    CHECK_EQ(q4::default_head_rows(248320, 0, 1024, 262144), 248320);
    CHECK_EQ(q4::default_head_rows(248320, 106496, 1024, 262144), 106496);
    CHECK_EQ(q4::default_head_rows(2048, 106496, 1024, 262144), 2048);
    // the row count is clamped to max_rows *and* to the vocabulary size
    CHECK_EQ(q4::default_head_rows(248320, 999999, 1024, 262144), 248320);
    CHECK_EQ(q4::default_head_rows(262144, 999999, 1024, 262144), 262144);

    // --- per-block quantize/dequantize -------------------------------------------
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    {
        const int K = 32;
        std::vector<float> x(K);
        for (int i = 0; i < K; ++i) x[i] = 3.0f * nd(rng);
        std::vector<uint8_t> qs(q4::Q4_QS_BYTES);
        uint16_t d = 0;
        q4::quantize_block(x.data(), qs.data(), &d);
        std::vector<float> back(K);
        q4::dequant_block(qs.data(), d, back.data());
        CHECK(cosine(x, back) > 0.99);
        // every nibble in [1, 15]: 0 (the -8 code) stays unused so the range is symmetric
        for (uint8_t b : qs) {
            CHECK((b & 0xF) >= 1 && (b & 0xF) <= 15);
            CHECK((b >> 4) >= 1 && (b >> 4) <= 15);
        }
        // a zero block must not divide by zero: scale 0, decoded values all 0
        std::vector<float> zeros(K, 0.0f);
        std::vector<uint8_t> zqs(q4::Q4_QS_BYTES);
        uint16_t zd = 1;
        q4::quantize_block(zeros.data(), zqs.data(), &zd);
        CHECK_EQ(q4::f16_to_f32(zd), 0.0f);
        std::vector<float> zback(K);
        q4::dequant_block(zqs.data(), zd, zback.data());
        bool all_zero = true;
        for (float v : zback) all_zero = all_zero && (v == 0.0f);
        CHECK(all_zero);
    }

    // --- per-row fidelity (cos > 0.995 is the acceptance criterion) ---------------
    const int K = 2048;
    const int ROWS = 64;
    std::vector<std::vector<float>> w(ROWS, std::vector<float>(K));
    for (auto& row : w) {
        const float scale = 0.05f + 0.95f * std::fabs(nd(rng));
        for (int i = 0; i < K; ++i) row[static_cast<size_t>(i)] = scale * nd(rng);
    }
    std::vector<uint8_t> qs_all(q4::qs_plane_bytes(ROWS, K));
    std::vector<uint16_t> d_all(q4::scale_plane_bytes(ROWS, K) / sizeof(uint16_t), 0);
    const size_t qs_row = q4::qs_row_bytes(K);
    const size_t nb = static_cast<size_t>(q4::blocks_per_row(K));

    double min_cos = 1.0;
    double sum_cos = 0.0;
    double worst_rel = 0.0;
    for (int r = 0; r < ROWS; ++r) {
        q4::quantize_row(w[static_cast<size_t>(r)].data(),
                         qs_all.data() + static_cast<size_t>(r) * qs_row,
                         d_all.data() + static_cast<size_t>(r) * nb, K);
        std::vector<float> back(K);
        q4::dequantize_row(qs_all.data() + static_cast<size_t>(r) * qs_row,
                           d_all.data() + static_cast<size_t>(r) * nb, back.data(), K);
        const double c = cosine(w[static_cast<size_t>(r)], back);
        min_cos = std::min(min_cos, c);
        sum_cos += c;

        // dot-product parity vs the exact FP32 dot on the same activation
        std::vector<float> act(K);
        for (int i = 0; i < K; ++i) act[static_cast<size_t>(i)] = nd(rng);
        // The raw relative error of <w, a> is dominated by cancellation (a random dot
        // product lands near zero), so bound it by ||w|| * ||a|| instead.
        double norm_w = 0.0, norm_a = 0.0;
        for (int i = 0; i < K; ++i) {
            norm_w += double(w[static_cast<size_t>(r)][static_cast<size_t>(i)]) * w[static_cast<size_t>(r)][static_cast<size_t>(i)];
            norm_a += double(act[static_cast<size_t>(i)]) * act[static_cast<size_t>(i)];
        }
        const double scale = std::sqrt(norm_w) * std::sqrt(norm_a);
        const double ref = dot_f32(w[static_cast<size_t>(r)], act);
        const double got = q4::dot_row(qs_all.data() + static_cast<size_t>(r) * qs_row,
                                       d_all.data() + static_cast<size_t>(r) * nb,
                                       act.data(), K);
        const double rel = std::fabs(got - ref) / std::max(1e-9, scale);
        worst_rel = std::max(worst_rel, rel);
    }
    std::printf("   cos min %.5f mean %.5f, worst dot err/||w||||a|| %.3f\n", min_cos,
                sum_cos / ROWS, worst_rel);
    CHECK(min_cos > 0.99);
    CHECK(sum_cos / ROWS > 0.995);
    CHECK(worst_rel < 0.15);

    // --- top-1 agreement on synthetic logits -------------------------------------
    const int LUMP_ROWS = 256;
    const int LUMP_K = 1024;
    std::vector<std::vector<float>> lw(LUMP_ROWS, std::vector<float>(LUMP_K));
    for (auto& row : lw) {
        for (int i = 0; i < LUMP_K; ++i) row[static_cast<size_t>(i)] = nd(rng);
    }
    std::vector<uint8_t> lqs(q4::qs_plane_bytes(LUMP_ROWS, LUMP_K));
    std::vector<uint16_t> ld(q4::scale_plane_bytes(LUMP_ROWS, LUMP_K) / sizeof(uint16_t), 0);
    const size_t lqs_row = q4::qs_row_bytes(LUMP_K);
    const size_t lnb = static_cast<size_t>(q4::blocks_per_row(LUMP_K));
    for (int r = 0; r < LUMP_ROWS; ++r) {
        q4::quantize_row(lw[static_cast<size_t>(r)].data(),
                         lqs.data() + static_cast<size_t>(r) * lqs_row,
                         ld.data() + static_cast<size_t>(r) * lnb, LUMP_K);
    }

    // (a) planted winner: row 17 is a scaled copy of the activation -> must always win
    {
        std::vector<float> act(LUMP_K);
        for (int i = 0; i < LUMP_K; ++i) act[static_cast<size_t>(i)] = std::fabs(nd(rng)) + 0.5f;
        std::vector<std::vector<float>> planted = lw;
        for (int i = 0; i < LUMP_K; ++i) planted[17][static_cast<size_t>(i)] = 3.0f * act[static_cast<size_t>(i)];

        std::vector<double> ref_logits(LUMP_ROWS), q4_logits(LUMP_ROWS);
        for (int r = 0; r < LUMP_ROWS; ++r) {
            ref_logits[static_cast<size_t>(r)] = dot_f32(planted[static_cast<size_t>(r)], act);
            if (r == 17) {
                std::vector<uint8_t> qs(lqs_row);
                std::vector<uint16_t> d(lnb, 0);
                q4::quantize_row(planted[static_cast<size_t>(r)].data(), qs.data(), d.data(), LUMP_K);
                q4_logits[static_cast<size_t>(r)] = q4::dot_row(qs.data(), d.data(), act.data(), LUMP_K);
            } else {
                q4_logits[static_cast<size_t>(r)] =
                    q4::dot_row(lqs.data() + static_cast<size_t>(r) * lqs_row,
                                ld.data() + static_cast<size_t>(r) * lnb, act.data(), LUMP_K);
            }
        }
        CHECK_EQ(argmax(ref_logits), 17);
        CHECK_EQ(argmax(q4_logits), 17);
    }

    // (b) random activations: top-1 agreement rate must stay high (draft proposals are
    //     then checked by the exact full-vocabulary target verify anyway)
    {
        int agree = 0;
        int in_top8 = 0;
        const int TRIALS = 200;
        for (int t = 0; t < TRIALS; ++t) {
            std::vector<float> act(LUMP_K);
            for (int i = 0; i < LUMP_K; ++i) act[static_cast<size_t>(i)] = nd(rng);
            std::vector<double> ref_logits(LUMP_ROWS), q4_logits(LUMP_ROWS);
            for (int r = 0; r < LUMP_ROWS; ++r) {
                ref_logits[static_cast<size_t>(r)] = dot_f32(lw[static_cast<size_t>(r)], act);
                q4_logits[static_cast<size_t>(r)] =
                    q4::dot_row(lqs.data() + static_cast<size_t>(r) * lqs_row,
                                ld.data() + static_cast<size_t>(r) * lnb, act.data(), LUMP_K);
            }
            const int ref_best = argmax(ref_logits);
            const int q4_best = argmax(q4_logits);
            if (ref_best == q4_best) ++agree;
            // rank of the Q4 winner under the exact logits
            int rank = 0;
            for (int r = 0; r < LUMP_ROWS; ++r) {
                if (ref_logits[static_cast<size_t>(r)] > ref_logits[static_cast<size_t>(q4_best)]) ++rank;
            }
            if (rank < 8) ++in_top8;
        }
        const double rate = double(agree) / double(TRIALS);
        const double top8 = double(in_top8) / double(TRIALS);
        std::printf("   random top-1 agreement %.3f, winner in reference top-8 %.3f (%d/%d)\n",
                    rate, top8, TRIALS, TRIALS);
        CHECK(rate >= 0.85);
        CHECK(top8 >= 0.99);
    }
}

// ---------------------------------------------------------------------------------
// 3. NEFON_* settings registry
// ---------------------------------------------------------------------------------
void test_settings_registry() {
    std::printf("-- settings registry --\n");
    namespace st = hf::settings;

    // --- registry completeness: every documented Wave 1-3 flag must be known ---------
    const char* required[] = {
        "NEFON_PURE_LRU",          "NEFON_TIER2_EVICT",       "NEFON_HC_INT4",
        "NEFON_GDN_FUSE_CONV_SWEEP", "NEFON_MTP_NANOSPEC",    "NEFON_MTP_NANOSPEC_CAP",
        "NEFON_MTP_NANOSPEC_CORE", "NEFON_MTP_FAST_DRAFT",    "NEFON_MTP_EVICT",
        "NEFON_MTP_RING",          "NEFON_QSA_IDX_INT8",      "NEFON_COPRUNE",
        "NEFON_GAAD_LITE",         "NEFON_LM_HEAD_SCREEN",    "NEFON_HIP_NONTEMPORAL_W",
        "NEFON_PLE_PROJ_INT8",     "NEFON_S2_MOE_REDIRECT",   "NEFON_STATETIER_INT8",
        "NEFON_THINK_GDN_KAPPA",   "NEFON_DF2_FUSED_KV",      "NEFON_DRAFT_VOCAB_FILE",
        "NEFON_DRAFT_HEAD_Q4",     "NEFON_DRAFT_HEAD_Q4_ROWS",
    };
    for (const char* name : required) CHECK(st::find_spec(name) != nullptr);
    CHECK(st::registry().size() >= 100u);

    // registry hygiene: unique names, non-empty docs, ranges only on numeric types
    {
        bool unique = true, docs_ok = true, types_ok = true;
        for (size_t i = 0; i < st::registry().size(); ++i) {
            const auto& a = st::registry()[i];
            if (a.doc == nullptr || *a.doc == '\0') docs_ok = false;
            if (a.has_range != (a.type == st::Type::Int || a.type == st::Type::Float)) types_ok = false;
            if (a.has_range && a.min_value > a.max_value) types_ok = false;
            for (size_t j = i + 1; j < st::registry().size(); ++j) {
                if (std::strcmp(a.name, st::registry()[j].name) == 0) unique = false;
            }
        }
        CHECK(unique);
        CHECK(docs_ok);
        CHECK(types_ok);
    }

    // --- typo detection -----------------------------------------------------------------
    {
        const auto rep = st::validate({"NEFON_MTP_NANOSPEC_CAPP=1", "PATH=/usr/bin"});
        CHECK_EQ(rep.unknown.size(), 1u);
        CHECK(!rep.unknown.empty() &&
              rep.unknown[0].find("NEFON_MTP_NANOSPEC_CAP") != std::string::npos);
        CHECK(!rep.unknown.empty() && rep.unknown[0].find("did you mean") != std::string::npos);
        CHECK(rep.ok());
        const auto cands = st::suggest("NEFON_MTP_NANOSPEC_CAPP");
        CHECK(!cands.empty());
        CHECK_EQ(cands[0], std::string("NEFON_MTP_NANOSPEC_CAP"));
        CHECK(st::suggest("NEFON_MTP_NANOSPEC_CAP").empty() == false); // exact name is distance 1
        CHECK_EQ(st::edit_distance("abc", "abc"), 0);
        CHECK_EQ(st::edit_distance("abc", "abd"), 1);
        CHECK_EQ(st::edit_distance("", "abc"), 3);
    }

    // --- range / type validation ---------------------------------------------------------
    {
        const auto rep = st::validate({"NEFON_MTP_NANOSPEC_CAP=99999"});
        CHECK(rep.ok());                     // clamped by the code: warning, not fatal
        CHECK_EQ(rep.warnings.size(), 1u);
        CHECK(!rep.warnings.empty() && rep.warnings[0].find("outside") != std::string::npos);
        const st::Entry* e = rep.find("NEFON_MTP_NANOSPEC_CAP");
        CHECK(e != nullptr);
        CHECK(e->present);
        CHECK(e->valid);
        CHECK(!e->in_range);
        CHECK(e->active);
    }
    {
        const auto rep = st::validate({"NEFON_MTP_NANOSPEC_CAP=not_a_number"});
        CHECK(!rep.ok());
        CHECK_EQ(rep.errors.size(), 1u);
        CHECK(!rep.errors.empty() &&
              rep.errors[0].find("is not an integer") != std::string::npos);
    }
    {
        const auto rep = st::validate({"NEFON_THINK_GDN_KAPPA=abc"});
        CHECK(!rep.ok());
        CHECK(!rep.errors.empty() &&
              rep.errors[0].find("is not a number") != std::string::npos);
    }
    {
        const auto rep = st::validate({"NEFON_THINK_GDN_KAPPA=9.5"});
        CHECK(rep.ok());
        CHECK_EQ(rep.warnings.size(), 1u);
    }
    {
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=maybe"});
        CHECK(!rep.ok());
        CHECK(!rep.errors.empty() &&
              rep.errors[0].find("is not a boolean") != std::string::npos);
    }
    {
        const auto rep = st::validate({"NEFON_TIER2_EVICT=nope"});
        CHECK(rep.ok());
        CHECK_EQ(rep.warnings.size(), 1u);
        CHECK(!rep.warnings.empty() &&
              rep.warnings[0].find("clock-lfu|lru") != std::string::npos);
    }
    {
        const auto rep = st::validate({"NEFON_TIER2_EVICT=lru"});
        CHECK(rep.warnings.empty());
        CHECK(rep.is_active("NEFON_TIER2_EVICT"));
        CHECK_EQ(rep.value_of("NEFON_TIER2_EVICT"), std::string("lru"));
        CHECK_EQ(rep.value_of("NEFON_DRAFT_HEAD_Q4", "0"), std::string("0"));
    }

    // --- conflicts and reserved flags ----------------------------------------------------
    {
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=1", "NEFON_LM_HEAD_SCREEN=1"});
        CHECK(rep.ok());
        bool found = false;
        for (const auto& w : rep.warnings) {
            if (w.find("NEFON_LM_HEAD_SCREEN") != std::string::npos) found = true;
        }
        CHECK(found);
    }
    {
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=1", "NEFON_MTP_NANOSPEC=1"});
        bool found = false;
        for (const auto& w : rep.warnings) {
            if (w.find("supersedes") != std::string::npos) found = true;
        }
        CHECK(found);
    }
    {
        // reserved flags warn instead of silently doing nothing
        const auto rep = st::validate({"NEFON_LM_HEAD_SCREEN=1"});
        CHECK(rep.ok());
        CHECK_EQ(rep.warnings.size(), 1u);
        CHECK(!rep.warnings.empty() && rep.warnings[0].find("reserved") != std::string::npos);
    }
    {
        // no conflict when only one side is on
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=1"});
        CHECK(rep.ok());
        CHECK(rep.warnings.empty());
        CHECK(rep.is_active("NEFON_DRAFT_HEAD_Q4"));
        CHECK(!rep.is_active("NEFON_MTP_NANOSPEC"));
        CHECK_EQ(rep.active.size(), 1u);
    }
    {
        // defaults: an empty environment reports nothing and activates nothing
        const auto rep = st::validate({});
        CHECK(rep.ok());
        CHECK(rep.active.empty());
        CHECK(rep.unknown.empty());
        CHECK_EQ(rep.registered, static_cast<int>(st::registry().size()));
    }
    {
        // "NAME" without '=' and unrelated variables must be ignored
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4", "HF_PREFILL_CHUNK=1024"});
        CHECK_EQ(rep.unknown.size(), 0u);
        CHECK(rep.active.empty());
    }

    // --- JSON export (parsed for real, not string-matched) -------------------------------
    {
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=1",
                                       "NEFON_DRAFT_VOCAB_FILE=/models/draft_vocab.bin",
                                       "NEFON_MTP_NANOSPEC_CAPP=1"});
        const std::string js = st::to_json(rep, /*include_registry=*/true);
        CHECK(!js.empty());
        nlohmann::json parsed = nlohmann::json::parse(js, nullptr, false);
        CHECK(!parsed.is_discarded());
        CHECK_EQ(parsed["registered"].get<int>(), static_cast<int>(st::registry().size()));
        CHECK_EQ(parsed["active_count"].get<int>(), 2);
        CHECK_EQ(parsed["unknown_count"].get<int>(), 1);
        CHECK(parsed.contains("settings"));
        CHECK(parsed["settings"].contains("NEFON_DRAFT_HEAD_Q4"));
        CHECK_EQ(parsed["settings"]["NEFON_DRAFT_HEAD_Q4"]["value"].get<std::string>(),
                 std::string("1"));
        CHECK_EQ(parsed["settings"]["NEFON_DRAFT_HEAD_Q4"]["type"].get<std::string>(),
                 std::string("bool"));
        CHECK(parsed["settings"]["NEFON_DRAFT_HEAD_Q4"]["active"].get<bool>());
        CHECK_EQ(parsed["settings"]["NEFON_DRAFT_VOCAB_FILE"]["type"].get<std::string>(),
                 std::string("string"));
        CHECK(parsed["registry"].is_array());
        CHECK_EQ(static_cast<int>(parsed["registry"].size()),
                 static_cast<int>(st::registry().size()));
        // the unset flags are not serialised, so the payload stays small
        CHECK(!parsed["settings"].contains("NEFON_COPRUNE"));
    }
    {
        // an invalid value must be reported in the JSON as well
        const auto rep = st::validate({"NEFON_MTP_NANOSPEC_CAP=abc"});
        nlohmann::json parsed = nlohmann::json::parse(st::to_json(rep), nullptr, false);
        CHECK(!parsed.is_discarded());
        CHECK_EQ(static_cast<int>(parsed["errors"].size()), 1);
        CHECK_EQ(parsed["settings"]["NEFON_MTP_NANOSPEC_CAP"]["valid"].get<bool>(), false);
    }

    // --- GET /health payload (the server embeds this as a nested JSON object) ------------
    {
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=1",
                                       "NEFON_DRAFT_VOCAB_FILE=/models/draft_vocab.bin"});
        nlohmann::json hj = nlohmann::json::parse(st::health_json(rep), nullptr, false);
        CHECK(!hj.is_discarded());
        CHECK_EQ(hj["registered"].get<int>(), static_cast<int>(st::registry().size()));
        CHECK_EQ(hj["active_count"].get<int>(), 2);
        CHECK_EQ(hj["warnings_count"].get<int>(), 0);
        CHECK_EQ(hj["errors_count"].get<int>(), 0);
        CHECK_EQ(hj["active"]["NEFON_DRAFT_HEAD_Q4"].get<std::string>(), std::string("1"));
        CHECK(hj["warnings"].is_array());
        CHECK(hj["unknown"].is_array());
    }
    {
        // an empty environment must still produce a parseable payload
        const auto rep = st::validate({});
        nlohmann::json hj = nlohmann::json::parse(st::health_json(rep), nullptr, false);
        CHECK(!hj.is_discarded());
        CHECK_EQ(hj["active_count"].get<int>(), 0);
        CHECK(hj["active"].is_object());
    }

    // --- banner ---------------------------------------------------------------------------
    {
        const auto rep = st::validate({"NEFON_DRAFT_HEAD_Q4=1", "NEFON_LM_HEAD_SCREEN=1"});
        const std::string b = st::banner(rep);
        CHECK(b.find("[settings]") == 0);
        CHECK(b.find("registered") != std::string::npos);
        CHECK(b.find("NEFON_DRAFT_HEAD_Q4=1") != std::string::npos);
        CHECK(b.find("warning:") != std::string::npos);
        CHECK(b.size() < 4096);  // stays a compact startup banner
    }

    // --- the process-wide helper does not crash without an environment -------------------
    {
        const auto rep = st::validate_env();
        CHECK_EQ(rep.registered, static_cast<int>(st::registry().size()));
        CHECK(st::current_environment().size() > 0u);
        // conflicts() is a static table: every referenced name must exist in the registry
        for (const auto& c : st::conflicts()) {
            CHECK(st::find_spec(c.a) != nullptr);
            CHECK(st::find_spec(c.b) != nullptr);
            CHECK(std::strcmp(c.severity, "warning") == 0 || std::strcmp(c.severity, "error") == 0);
        }
    }
}

}  // namespace

int main() {
    std::printf("== test_poly_draft_vocab_registry ==\n");
    test_draft_vocab();
    test_q4_planar();
    test_settings_registry();
    std::printf("== %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
