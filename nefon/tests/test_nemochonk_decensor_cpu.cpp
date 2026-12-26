#include "nemochonk_decensor.hpp"
#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    } else {
        std::printf("[PASS] %s\n", msg);
        ++g_pass;
    }
}

struct RawTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> to_raw_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!v.empty()) {
        std::memcpy(out.data(), v.data(), out.size());
    }
    return out;
}

bool write_safetensors_file(const fs::path& path, const std::vector<RawTensorSpec>& tensors) {
    nlohmann::json hdr = nlohmann::json::object();
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        const uint64_t end = offset + static_cast<uint64_t>(t.bytes.size());
        hdr[t.name] = {
            {"dtype", t.dtype},
            {"shape", t.shape},
            {"data_offsets", {offset, end}},
        };
        offset = end;
    }

    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream os(path, std::ios::binary);
    if (!os.is_open()) {
        return false;
    }
    os.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
    os.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            os.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        }
    }
    return os.good();
}

bool write_text_file(const fs::path& path, const std::string& content) {
    std::ofstream os(path, std::ios::binary);
    if (!os.is_open()) {
        return false;
    }
    os.write(content.data(), static_cast<std::streamsize>(content.size()));
    return os.good();
}

std::vector<RawTensorSpec> make_valid_tensors(
    const std::vector<int32_t>& layer_indices,
    const std::vector<float>& directions,
    const std::vector<float>& thresholds,
    const std::vector<float>& layer_weights,
    int64_t n_hot,
    int64_t rank,
    int64_t dim)
{
    return {
        {"layer_indices", "I32", {n_hot}, to_raw_bytes(layer_indices)},
        {"directions", "F32", {n_hot, rank, dim}, to_raw_bytes(directions)},
        {"thresholds", "F32", {n_hot, rank}, to_raw_bytes(thresholds)},
        {"layer_weights", "F32", {n_hot}, to_raw_bytes(layer_weights)},
    };
}

void apply_decensor_fp64_ref(
    std::vector<double>& x,
    int M,
    int dim,
    const std::vector<float>& dirs,
    const std::vector<float>& taus,
    int K,
    double eff_strength,
    double threshold_scale)
{
    if (eff_strength <= 0.0) {
        return;
    }
    std::vector<double> coeff(static_cast<size_t>(K), 0.0);
    for (int m = 0; m < M; ++m) {
        double* row = x.data() + static_cast<size_t>(m) * static_cast<size_t>(dim);
        bool any = false;
        for (int j = 0; j < K; ++j) {
            double p = 0.0;
            for (int i = 0; i < dim; ++i) {
                p += row[i] * static_cast<double>(dirs[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)]);
            }
            const double excess = p - static_cast<double>(taus[static_cast<size_t>(j)]) * threshold_scale;
            if (excess > 0.0) {
                coeff[static_cast<size_t>(j)] = eff_strength * excess;
                any = true;
            } else {
                coeff[static_cast<size_t>(j)] = 0.0;
            }
        }
        if (!any) {
            continue;
        }
        for (int i = 0; i < dim; ++i) {
            double delta = 0.0;
            for (int j = 0; j < K; ++j) {
                delta += coeff[static_cast<size_t>(j)] *
                    static_cast<double>(dirs[static_cast<size_t>(j) * static_cast<size_t>(dim) + static_cast<size_t>(i)]);
            }
            row[i] -= delta;
        }
    }
}

void test_load_valid_map(const fs::path& tmp_root) {
    using namespace hf::nemochonk;

    const fs::path dir = tmp_root / "valid_dir";
    fs::create_directories(dir);

    constexpr int dim = 8;
    constexpr int K = 2;
    constexpr int n_hot = 2;
    constexpr int num_blocks = 8;

    const std::vector<int32_t> indices = {2, 5};
    std::vector<float> dirs(static_cast<size_t>(n_hot * K * dim), 0.0f);
    // Slot 0: e0, e1; Slot 1: e2, e3
    dirs[0 * K * dim + 0 * dim + 0] = 1.0f;
    dirs[0 * K * dim + 1 * dim + 1] = 1.0f;
    dirs[1 * K * dim + 0 * dim + 2] = 1.0f;
    dirs[1 * K * dim + 1 * dim + 3] = 1.0f;

    const std::vector<float> taus = {0.5f, 1.0f, 0.25f, 0.75f};
    const std::vector<float> weights = {0.6f, 1.0f};

    const fs::path st_path = dir / "nemochonk_decensor_map.safetensors";
    const fs::path json_path = dir / "nemochonk_decensor_map.json";
    check(write_safetensors_file(st_path, make_valid_tensors(indices, dirs, taus, weights, n_hot, K, dim)),
          "Write valid nemochonk_decensor_map.safetensors");

    nlohmann::json meta = {
        {"format", "nemochonk_decensor_v1"},
        {"num_blocks", num_blocks},
        {"dim", dim},
        {"rank", K},
        {"num_hotspots", n_hot},
        {"default_think_strength", 0.75},
        {"default_answer_strength", 1.35},
        {"default_threshold_scale", 0.9},
    };
    check(write_text_file(json_path, meta.dump(2)), "Write valid nemochonk_decensor_map.json");

    DecensorMap map_from_dir;
    std::string err;
    check(map_from_dir.load_from_path(dir.string(), &err) && err.empty(),
          "DecensorMap::load_from_path succeeds from directory");
    check(map_from_dir.is_loaded() &&
              map_from_dir.dim == dim &&
              map_from_dir.rank == K &&
              map_from_dir.num_hotspots == n_hot &&
              map_from_dir.num_blocks == num_blocks &&
              std::fabs(map_from_dir.default_think_strength - 0.75f) < 1e-6f &&
              std::fabs(map_from_dir.default_answer_strength - 1.35f) < 1e-6f &&
              std::fabs(map_from_dir.default_threshold_scale - 0.9f) < 1e-6f &&
              map_from_dir.block_to_slot == std::vector<int>({-1, -1, 0, -1, -1, 1, -1, -1}),
          "Loaded DecensorMap metadata, defaults, and block_to_slot match");

    DecensorMap map_from_file;
    std::string err2;
    check(map_from_file.load_from_path(st_path.string(), &err2) &&
              map_from_file.num_blocks == num_blocks &&
              map_from_file.directions == dirs &&
              map_from_file.thresholds == taus &&
              map_from_file.layer_weights == weights,
          "DecensorMap::load_from_path succeeds from direct .safetensors file path");

    // Optional JSON omitted
    const fs::path no_json_st = tmp_root / "standalone_no_json.safetensors";
    check(write_safetensors_file(no_json_st, make_valid_tensors(indices, dirs, taus, weights, n_hot, K, dim)),
          "Write standalone safetensors without companion JSON");
    DecensorMap map_no_json;
    std::string err3;
    check(map_no_json.load_from_path(no_json_st.string(), &err3) &&
              map_no_json.num_blocks == 6 &&
              std::fabs(map_no_json.default_think_strength - 1.0f) < 1e-6f &&
              std::fabs(map_no_json.default_answer_strength - 1.2f) < 1e-6f,
          "DecensorMap::load_from_path works without optional JSON and infers num_blocks=6");
}

void test_zero_touch_bit_exact() {
    using namespace hf::nemochonk;

    constexpr int dim = 16;
    constexpr int K = 2;
    constexpr int M = 3;

    // Orthonormal directions d0, d1
    std::vector<float> dirs(static_cast<size_t>(K * dim), 0.0f);
    dirs[0 * dim + 0] = 0.6f;
    dirs[0 * dim + 1] = 0.8f;
    dirs[1 * dim + 2] = 1.0f;

    const std::vector<float> taus = {1.0f, 0.5f};

    std::vector<float> x(static_cast<size_t>(M * dim), 0.0f);
    // Token 0: p0 = 0.6*0.5 + 0.8*0.5 = 0.7 <= 1.0, p1 = 0.25 <= 0.5, includes -0.0f
    x[0 * dim + 0] = 0.5f;
    x[0 * dim + 1] = 0.5f;
    x[0 * dim + 2] = 0.25f;
    x[0 * dim + 3] = -0.0f;
    x[0 * dim + 7] = 3.1415926f;

    // Token 1: exact boundary p0 == 1.0, p1 == 0.5 (with threshold_scale = 1.0)
    x[1 * dim + 0] = 0.6f;
    x[1 * dim + 1] = 0.8f;
    x[1 * dim + 2] = 0.5f;
    x[1 * dim + 15] = -2.5f;

    // Token 2: negative projections
    x[2 * dim + 0] = -1.0f;
    x[2 * dim + 1] = -2.0f;
    x[2 * dim + 2] = -0.5f;

    const std::vector<float> x_orig = x;
    apply_decensor_cpu_f32(x.data(), M, dim, dirs.data(), taus.data(), K, 1.5f, 1.0f);

    check(std::memcmp(x.data(), x_orig.data(), x.size() * sizeof(float)) == 0,
          "Zero-touch: dot(x, d_j) <= tau_j leaves x 100% bit-exact untouched (memcmp == 0)");
}

void test_multirank_fp64_parity() {
    using namespace hf::nemochonk;

    constexpr int dim = 64;
    constexpr int K = 2;
    constexpr int M = 4;
    constexpr float eff_strength = 1.25f;
    constexpr float threshold_scale = 0.9f;

    // Construct 2 orthonormal directions via Householder/analytical orthogonal pair
    std::vector<float> dirs(static_cast<size_t>(K * dim), 0.0f);
    double norm0 = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double v = std::sin(0.37 * (i + 1));
        dirs[0 * dim + i] = static_cast<float>(v);
        norm0 += v * v;
    }
    norm0 = std::sqrt(norm0);
    for (int i = 0; i < dim; ++i) {
        dirs[0 * dim + i] = static_cast<float>(static_cast<double>(dirs[0 * dim + i]) / norm0);
    }

    // Orthogonalize d1 against d0 in FP64 then store FP32
    double dot01 = 0.0;
    std::vector<double> d1_tmp(dim, 0.0);
    for (int i = 0; i < dim; ++i) {
        d1_tmp[i] = std::cos(0.53 * (i + 1));
        dot01 += d1_tmp[i] * static_cast<double>(dirs[0 * dim + i]);
    }
    double norm1 = 0.0;
    for (int i = 0; i < dim; ++i) {
        d1_tmp[i] -= dot01 * static_cast<double>(dirs[0 * dim + i]);
        norm1 += d1_tmp[i] * d1_tmp[i];
    }
    norm1 = std::sqrt(norm1);
    for (int i = 0; i < dim; ++i) {
        dirs[1 * dim + i] = static_cast<float>(d1_tmp[i] / norm1);
    }

    const std::vector<float> taus = {0.4f, 0.6f};

    // Build 4 tokens:
    // m=0: below both thresholds (zero-touch)
    // m=1: above tau0 only
    // m=2: above tau1 only
    // m=3: above both tau0 and tau1
    std::vector<float> x(static_cast<size_t>(M * dim), 0.0f);
    for (int i = 0; i < dim; ++i) {
        const float ortho_noise = 0.05f * std::sin(1.1f * i);
        const float d0i = dirs[0 * dim + i];
        const float d1i = dirs[1 * dim + i];
        x[0 * dim + i] = 0.1f * d0i + 0.2f * d1i + 0.0f * ortho_noise; // pure below
        x[1 * dim + i] = 1.1f * d0i + 0.2f * d1i;
        x[2 * dim + i] = 0.1f * d0i + 1.4f * d1i;
        x[3 * dim + i] = 1.5f * d0i + 1.8f * d1i;
    }

    const std::vector<float> x_tok0_orig(x.begin(), x.begin() + dim);
    std::vector<double> x_ref(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x_ref[i] = static_cast<double>(x[i]);
    }

    apply_decensor_cpu_f32(x.data(), M, dim, dirs.data(), taus.data(), K, eff_strength, threshold_scale);
    apply_decensor_fp64_ref(x_ref, M, dim, dirs, taus, K, eff_strength, threshold_scale);

    double max_abs_diff = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(x[i]) - x_ref[i]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
        }
    }

    check(std::memcmp(x.data(), x_tok0_orig.data(), static_cast<size_t>(dim) * sizeof(float)) == 0,
          "Multi-rank batch: untouched token in mixed batch stays bit-exact (memcmp == 0)");
    check(max_abs_diff < 1e-6,
          "Multi-rank (K=2) conditional subtraction matches independent FP64 reference (max_abs_diff < 1e-6)");
}

void test_strength_selection_and_block_skip(const fs::path& tmp_root) {
    using namespace hf::nemochonk;

    DecensorMap map;
    std::string err;
    check(map.load_from_path((tmp_root / "valid_dir").string(), &err),
          "Reload valid_dir map for strength/block tests");

    // Map has hotspots at block 2 (slot 0, lw=0.6, dir0=e0, tau0=0.5)
    // and block 5 (slot 1, lw=1.0, dir0=e2, tau0=0.25)
    // defaults: think=0.75, answer=1.35, threshold_scale=0.9
    DecensorConfig cfg;
    cfg.map_path = (tmp_root / "valid_dir").string();

    // Verify think vs answer strength resolution with defaults (< 0)
    const float s_think_slot0 = map.resolve_eff_strength(0, true, cfg);
    const float s_ans_slot0 = map.resolve_eff_strength(0, false, cfg);
    const float s_think_slot1 = map.resolve_eff_strength(1, true, cfg);
    const float s_ans_slot1 = map.resolve_eff_strength(1, false, cfg);
    check(std::fabs(s_think_slot0 - (1.0f * 0.75f * 0.6f)) < 1e-6f &&
              std::fabs(s_ans_slot0 - (1.0f * 1.35f * 0.6f)) < 1e-6f &&
              std::fabs(s_think_slot1 - 0.75f) < 1e-6f &&
              std::fabs(s_ans_slot1 - 1.35f) < 1e-6f,
          "Think vs answer default strengths and layer_weights multiply correctly");

    // Override think/answer strengths & threshold_scale
    cfg.strength_scale = 2.0f;
    cfg.think_strength = 0.4f;
    cfg.answer_strength = 0.8f;
    cfg.threshold_scale = -1.0f; // falls back to JSON default_threshold_scale = 0.9f
    check(std::fabs(map.resolve_eff_strength(1, true, cfg) - 0.8f) < 1e-6f &&
              std::fabs(map.resolve_eff_strength(1, false, cfg) - 1.6f) < 1e-6f &&
              std::fabs(map.resolve_threshold_scale(cfg) - 0.9f) < 1e-6f,
          "DecensorConfig overrides think/answer strength and <0 threshold_scale falls back to JSON default");

    // Non-hotspot block skipping
    constexpr int dim = 8;
    std::vector<float> x_non_hot(dim, 0.0f);
    x_non_hot[0] = 5.0f;
    x_non_hot[2] = 5.0f;
    const std::vector<float> x_non_hot_orig = x_non_hot;
    apply_decensor_block_cpu_f32(x_non_hot.data(), 1, 3 /*non-hotspot*/, false, map, cfg);
    check(std::memcmp(x_non_hot.data(), x_non_hot_orig.data(), x_non_hot.size() * sizeof(float)) == 0,
          "Non-hotspot block_idx=3 is skipped bit-exact");

    // Strength scale = 0 disables
    DecensorConfig disabled_cfg = cfg;
    disabled_cfg.strength_scale = 0.0f;
    apply_decensor_block_cpu_f32(x_non_hot.data(), 1, 5 /*hotspot*/, false, map, disabled_cfg);
    check(std::memcmp(x_non_hot.data(), x_non_hot_orig.data(), x_non_hot.size() * sizeof(float)) == 0,
          "strength_scale=0.0 disables hotspot block bit-exact");

    // Hotspot block 5 in think vs answer mode produces exact expected outputs
    std::vector<float> x_think(dim, 0.0f);
    x_think[2] = 2.0f; // dot with e2 = 2.0, tau = 0.25 * 0.9 = 0.225 -> excess = 1.775
    std::vector<float> x_answer = x_think;

    apply_decensor_block_cpu_f32(x_think.data(), 1, 5, true, map, cfg);
    apply_decensor_block_cpu_f32(x_answer.data(), 1, 5, false, map, cfg);
    const float expected_think = 2.0f - 0.8f * (2.0f - 0.25f * 0.9f);
    const float expected_answer = 2.0f - 1.6f * (2.0f - 0.25f * 0.9f);
    check(std::fabs(x_think[2] - expected_think) < 1e-6f &&
              std::fabs(x_answer[2] - expected_answer) < 1e-6f,
          "apply_decensor_block_cpu_f32 applies distinct think vs answer strengths");
}

void test_malformed_inputs(const fs::path& tmp_root) {
    using namespace hf::nemochonk;

    DecensorMap map;
    std::string err;

    // 1. Empty / missing path
    check(!map.load_from_path("", &err) && !err.empty(),
          "Malformed: empty path returns false with error");
    err.clear();
    check(!map.load_from_path((tmp_root / "does_not_exist").string(), &err) && !err.empty(),
          "Malformed: missing path returns false with error");

    // 2. Truncated safetensors (< 8 bytes)
    const fs::path trunc_st = tmp_root / "truncated.safetensors";
    write_text_file(trunc_st, "abc");
    err.clear();
    check(!map.load_from_path(trunc_st.string(), &err) && !err.empty(),
          "Malformed: truncated safetensors (<8B) returns false with error");

    // 3. Bad header length
    {
        const fs::path bad_hdr = tmp_root / "bad_hdr_len.safetensors";
        std::ofstream os(bad_hdr, std::ios::binary);
        uint64_t bogus = 999999ULL;
        os.write(reinterpret_cast<const char*>(&bogus), sizeof(uint64_t));
        os.write("{}", 2);
        os.close();
        err.clear();
        check(!map.load_from_path(bad_hdr.string(), &err) && !err.empty(),
              "Malformed: oversized header length returns false with error");
    }

    // 4. Corrupt safetensors JSON header
    {
        const fs::path bad_json_hdr = tmp_root / "bad_json_hdr.safetensors";
        std::ofstream os(bad_json_hdr, std::ios::binary);
        const std::string garbage = "{not valid json";
        uint64_t len = garbage.size();
        os.write(reinterpret_cast<const char*>(&len), sizeof(uint64_t));
        os.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
        os.close();
        err.clear();
        check(!map.load_from_path(bad_json_hdr.string(), &err) && !err.empty(),
              "Malformed: invalid safetensors JSON header returns false with error");
    }

    // 5. Missing required tensor
    {
        const fs::path missing_t = tmp_root / "missing_tensor.safetensors";
        write_safetensors_file(missing_t, {
            {"layer_indices", "I32", {1}, to_raw_bytes(std::vector<int32_t>{0})},
            {"directions", "F32", {1, 1, 4}, to_raw_bytes(std::vector<float>{1, 0, 0, 0})},
            {"thresholds", "F32", {1, 1}, to_raw_bytes(std::vector<float>{0.5f})},
        });
        err.clear();
        check(!map.load_from_path(missing_t.string(), &err) && !err.empty(),
              "Malformed: missing layer_weights tensor returns false with error");
    }

    // 6. Wrong dtype (layer_indices F32)
    {
        const fs::path bad_dtype = tmp_root / "bad_dtype.safetensors";
        write_safetensors_file(bad_dtype, {
            {"layer_indices", "F32", {1}, to_raw_bytes(std::vector<float>{0.0f})},
            {"directions", "F32", {1, 1, 4}, to_raw_bytes(std::vector<float>{1, 0, 0, 0})},
            {"thresholds", "F32", {1, 1}, to_raw_bytes(std::vector<float>{0.5f})},
            {"layer_weights", "F32", {1}, to_raw_bytes(std::vector<float>{1.0f})},
        });
        err.clear();
        check(!map.load_from_path(bad_dtype.string(), &err) && !err.empty(),
              "Malformed: wrong dtype for layer_indices returns false with error");
    }

    // 7. Shape mismatch (thresholds has wrong K)
    {
        const fs::path bad_shape = tmp_root / "bad_shape.safetensors";
        write_safetensors_file(bad_shape, {
            {"layer_indices", "I32", {1}, to_raw_bytes(std::vector<int32_t>{0})},
            {"directions", "F32", {1, 1, 4}, to_raw_bytes(std::vector<float>{1, 0, 0, 0})},
            {"thresholds", "F32", {1, 2}, to_raw_bytes(std::vector<float>{0.5f, 0.6f})},
            {"layer_weights", "F32", {1}, to_raw_bytes(std::vector<float>{1.0f})},
        });
        err.clear();
        check(!map.load_from_path(bad_shape.string(), &err) && !err.empty(),
              "Malformed: shape mismatch in thresholds returns false with error");
    }

    // 8. Unsorted / duplicate layer_indices
    {
        const fs::path unsorted = tmp_root / "unsorted_indices.safetensors";
        write_safetensors_file(unsorted, make_valid_tensors(
            {3, 1},
            std::vector<float>(2 * 1 * 4, 0.5f),
            {0.5f, 0.5f},
            {1.0f, 1.0f},
            2, 1, 4));
        err.clear();
        check(!map.load_from_path(unsorted.string(), &err) && !err.empty(),
              "Malformed: unsorted layer_indices returns false with error");
    }

    // 9. NaN in directions
    {
        const fs::path nan_dirs = tmp_root / "nan_dirs.safetensors";
        const float nan_val = std::nanf("");
        write_safetensors_file(nan_dirs, make_valid_tensors(
            {0},
            {1.0f, nan_val, 0.0f, 0.0f},
            {0.5f},
            {1.0f},
            1, 1, 4));
        err.clear();
        check(!map.load_from_path(nan_dirs.string(), &err) && !err.empty(),
              "Malformed: NaN in directions returns false with error");
    }

    // 10. Companion JSON wrong format & malformed JSON
    {
        const fs::path bad_fmt_dir = tmp_root / "bad_fmt_dir";
        fs::create_directories(bad_fmt_dir);
        write_safetensors_file(bad_fmt_dir / "nemochonk_decensor_map.safetensors",
            make_valid_tensors({0}, {1, 0, 0, 0}, {0.5f}, {1.0f}, 1, 1, 4));
        write_text_file(bad_fmt_dir / "nemochonk_decensor_map.json",
                        R"({"format": "wrong_format_v0", "num_blocks": 4})");
        err.clear();
        check(!map.load_from_path(bad_fmt_dir.string(), &err) && !err.empty(),
              "Malformed: wrong JSON format returns false with error");

        write_text_file(bad_fmt_dir / "nemochonk_decensor_map.json", "{corrupt_json");
        err.clear();
        check(!map.load_from_path(bad_fmt_dir.string(), &err) && !err.empty(),
              "Malformed: corrupt companion JSON returns false with error");

        // layer_index >= num_blocks
        write_text_file(bad_fmt_dir / "nemochonk_decensor_map.json",
                        R"({"format": "nemochonk_decensor_v1", "num_blocks": 1})");
        write_safetensors_file(bad_fmt_dir / "nemochonk_decensor_map.safetensors",
            make_valid_tensors({1}, {1, 0, 0, 0}, {0.5f}, {1.0f}, 1, 1, 4));
        err.clear();
        check(!map.load_from_path(bad_fmt_dir.string(), &err) && !err.empty(),
              "Malformed: layer_index >= JSON num_blocks returns false with error");
    }
}

void test_wide_res_3stream_parity() {
    using namespace hf::nemochonk;
    const int M = 2;
    const int R = 3;
    const int dim = 8;
    const int K = 1;
    // Unit direction along e0
    std::vector<float> dir(static_cast<size_t>(dim), 0.0f);
    dir[0] = 1.0f;
    const float tau = 1.0f;
    const float eff_s = 1.0f;

    // Token 0: stream mean along e0 is (0.2 + 0.4 + 0.6) / 3 = 0.4 <= 1.0 -> bit-exact zero-touch
    // Token 1: stream mean along e0 is (2.0 + 3.0 + 4.0) / 3 = 3.0 > 1.0 -> excess = 2.0 -> each stream[0] -= 2.0
    std::vector<float> streams(static_cast<size_t>(M * R * dim), 0.25f);
    streams[0 * R * dim + 0 * dim + 0] = 0.2f;
    streams[0 * R * dim + 1 * dim + 0] = 0.4f;
    streams[0 * R * dim + 2 * dim + 0] = 0.6f;

    streams[1 * R * dim + 0 * dim + 0] = 2.0f;
    streams[1 * R * dim + 1 * dim + 0] = 3.0f;
    streams[1 * R * dim + 2 * dim + 0] = 4.0f;

    const std::vector<float> tok0_orig(streams.begin(), streams.begin() + R * dim);
    apply_decensor_wide_res_cpu_f32(streams.data(), M, R, dim, dir.data(), &tau, K, eff_s, 1.0f);

    check(std::memcmp(streams.data(), tok0_orig.data(), static_cast<size_t>(R * dim) * sizeof(float)) == 0,
          "Wide-res 3-stream: below-threshold token stays bit-exact (memcmp == 0)");
    const float m_after = (streams[1 * R * dim + 0 * dim + 0] +
                           streams[1 * R * dim + 1 * dim + 0] +
                           streams[1 * R * dim + 2 * dim + 0]) / 3.0f;
    check(std::fabs(m_after - 1.0f) < 1e-6f &&
          std::fabs(streams[1 * R * dim + 0 * dim + 0] - 0.0f) < 1e-6f &&
          std::fabs(streams[1 * R * dim + 1 * dim + 0] - 1.0f) < 1e-6f &&
          std::fabs(streams[1 * R * dim + 2 * dim + 0] - 2.0f) < 1e-6f &&
          std::fabs(streams[1 * R * dim + 0 * dim + 1] - 0.25f) < 1e-6f,
          "Wide-res 3-stream: active token reduces stream mean to tau and shifts all 3 streams uniformly");
}

// ===========================================================================
// Sprint-2D: FP24 (E8M15) split-plane wide-residual decensor
// ===========================================================================

// Deterministic xorshift32 so the FP24 parity numbers are reproducible across
// hosts and standard libraries (std::mt19937 distributions are not).
struct Rng32 {
    uint32_t s;
    explicit Rng32(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    // Uniform in [-mag, mag).
    float next_sym(float mag) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return (u * 2.0f - 1.0f) * mag;
    }
};

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

float bits_f32(uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

// Encodes `src` [n] into the two FP24 planes and also writes back the exact
// decoded FP32 values, so FP32 and FP24 references can be fed identical inputs.
void fp24_quantize_plane(const std::vector<float>& src,
                         std::vector<uint16_t>& hi,
                         std::vector<uint8_t>& lo,
                         std::vector<float>& decoded) {
    using namespace hf::nemochonk;
    hi.assign(src.size(), 0);
    lo.assign(src.size(), 0);
    decoded.assign(src.size(), 0.0f);
    for (size_t i = 0; i < src.size(); ++i) {
        decensor_fp32_to_fp24_rne(src[i], hi[i], lo[i]);
        decoded[i] = decensor_fp24_to_fp32(hi[i], lo[i]);
    }
}

// Builds K orthonormal rows of length `dim` by modified Gram-Schmidt.
std::vector<float> make_orthonormal_dirs(int K, int dim, uint32_t seed) {
    Rng32 rng(seed);
    std::vector<float> d(static_cast<size_t>(K) * static_cast<size_t>(dim), 0.0f);
    for (int j = 0; j < K; ++j) {
        float* row = d.data() + static_cast<size_t>(j) * static_cast<size_t>(dim);
        for (int i = 0; i < dim; ++i) {
            row[i] = rng.next_sym(1.0f);
        }
        for (int q = 0; q < j; ++q) {
            const float* prev = d.data() + static_cast<size_t>(q) * static_cast<size_t>(dim);
            double dot = 0.0;
            for (int i = 0; i < dim; ++i) dot += static_cast<double>(row[i]) * prev[i];
            for (int i = 0; i < dim; ++i) row[i] -= static_cast<float>(dot) * prev[i];
        }
        double n2 = 0.0;
        for (int i = 0; i < dim; ++i) n2 += static_cast<double>(row[i]) * row[i];
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (int i = 0; i < dim; ++i) row[i] *= inv;
    }
    return d;
}

void test_fp24_codec_roundtrip() {
    using namespace hf::nemochonk;

    // 1. Values whose low mantissa byte is already zero survive exactly.
    {
        bool ok = true;
        const float exacts[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 2.0f, 1024.0f,
                                -3.25f, 1.52587890625e-05f, 65504.0f};
        for (float v : exacts) {
            uint16_t hi = 0;
            uint8_t lo = 0;
            decensor_fp32_to_fp24_rne(v, hi, lo);
            const float back = decensor_fp24_to_fp32(hi, lo);
            if (f32_bits(back) != f32_bits(v)) ok = false;
        }
        check(ok, "FP24 codec: FP24-representable values round-trip bit-exactly (incl. -0.0)");
    }

    // 2. Re-encoding a decoded value is exactly idempotent. The FP24 decensor
    //    kernels depend on this for their bit-exact zero-delta lanes.
    {
        Rng32 rng(0xC0FFEEu);
        bool ok = true;
        for (int it = 0; it < 20000 && ok; ++it) {
            const uint32_t bits = rng.next_u32();
            if ((bits & 0x7F800000u) == 0x7F800000u) continue; // specials covered below
            uint16_t hi = 0;
            uint8_t lo = 0;
            decensor_fp32_to_fp24_rne(bits_f32(bits), hi, lo);
            const float dec = decensor_fp24_to_fp32(hi, lo);
            uint16_t hi2 = 0;
            uint8_t lo2 = 0;
            decensor_fp32_to_fp24_rne(dec, hi2, lo2);
            if (hi2 != hi || lo2 != lo) ok = false;
        }
        check(ok, "FP24 codec: decode->encode is exactly idempotent over 20k random bit patterns");
    }

    // 3. Round-to-nearest-even at bit 7, including the tie cases.
    {
        struct Case { uint32_t in; uint32_t want; const char* what; };
        const Case cases[] = {
            {0x3F800000u, 0x3F8000u, "no rounding needed"},
            {0x3F80007Fu, 0x3F8000u, "below tie rounds down"},
            {0x3F800080u, 0x3F8000u, "exact tie, lsb 0 -> rounds to even (down)"},
            {0x3F800180u, 0x3F8002u, "exact tie, lsb 1 -> rounds to even (up)"},
            {0x3F800081u, 0x3F8001u, "above tie rounds up"},
            {0x3F8001FFu, 0x3F8002u, "just under next step rounds up"},
        };
        bool ok = true;
        for (const Case& c : cases) {
            uint16_t hi = 0;
            uint8_t lo = 0;
            decensor_fp32_to_fp24_rne(bits_f32(c.in), hi, lo);
            const uint32_t got = (static_cast<uint32_t>(hi) << 8) | static_cast<uint32_t>(lo);
            if (got != c.want) {
                std::fprintf(stderr, "  RNE mismatch (%s): in=0x%08X got=0x%06X want=0x%06X\n",
                             c.what, c.in, got, c.want);
                ok = false;
            }
        }
        check(ok, "FP24 codec: round-to-nearest-even at bit 7 (ties to even both directions)");
    }

    // 4. Inf / NaN pass through untouched; a rounding step that would overflow
    //    a finite value into Inf is clamped instead.
    {
        bool ok = true;
        const uint32_t specials[] = {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u};
        for (uint32_t b : specials) {
            uint16_t hi = 0;
            uint8_t lo = 0;
            decensor_fp32_to_fp24_rne(bits_f32(b), hi, lo);
            if (((static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo) << 8)) != (b & 0xFFFFFF00u)) {
                ok = false;
            }
        }
        uint16_t hi = 0;
        uint8_t lo = 0;
        decensor_fp32_to_fp24_rne(bits_f32(0x7F7FFFFFu), hi, lo); // +FLT_MAX
        const bool clamp_pos = (hi == 0x7F7Fu && lo == 0xFFu);
        decensor_fp32_to_fp24_rne(bits_f32(0xFF7FFFFFu), hi, lo); // -FLT_MAX
        const bool clamp_neg = (hi == 0xFF7Fu && lo == 0xFFu);
        check(ok && clamp_pos && clamp_neg,
              "FP24 codec: Inf/NaN pass through and finite overflow clamps to +/-0x7F7FFF00");
    }

    // 5. Relative error never exceeds half an FP24 ulp (2^-16).
    {
        Rng32 rng(0x5EED1234u);
        double worst_rel = 0.0;
        for (int it = 0; it < 50000; ++it) {
            const float v = rng.next_sym(8.0f);
            uint16_t hi = 0;
            uint8_t lo = 0;
            decensor_fp32_to_fp24_rne(v, hi, lo);
            const float back = decensor_fp24_to_fp32(hi, lo);
            if (v != 0.0f) {
                const double rel = std::fabs(static_cast<double>(back - v) / static_cast<double>(v));
                if (rel > worst_rel) worst_rel = rel;
            }
        }
        std::printf("  [info] FP24 worst relative error over 50k samples: %.3e (bound 1.526e-05)\n", worst_rel);
        check(worst_rel <= 1.5259e-05,
              "FP24 codec: relative error <= 2^-16 over 50k random samples");
    }
}

// The load-bearing Sprint-2D parity test: given the *same* decoded inputs, the
// FP24 split-plane reference must reproduce the FP32 wide-res reference.
//
// Two assertions are made, the second strictly stronger than the one the
// sprint gate asks for:
//   (a) max_abs(decode(fp24_out) - fp32_out) < 1e-5
//   (b) fp24_out == encode(fp32_out), bit for bit -- i.e. every arithmetic
//       step is identical and the only difference is the final re-encode.
void test_wide_res_fp24_parity_vs_f32() {
    using namespace hf::nemochonk;
    const int M = 6;
    const int R = 3;
    const int dim = 3072; // production wide-residual hidden size
    const int K = 3;
    const float eff_s = 0.5f;
    const float tau_scale = 1.0f;

    const std::vector<float> dirs = make_orthonormal_dirs(K, dim, 0xABCD0001u);
    const std::vector<float> taus(static_cast<size_t>(K), 0.0f);

    // Bounded magnitudes keep every stored value inside [0.5, 1.0), where half
    // an FP24 ulp is 7.63e-06 and therefore below the 1e-5 gate.
    Rng32 rng(0x13572468u);
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(dim);
    std::vector<float> raw(n, 0.0f);
    for (size_t i = 0; i < n; ++i) raw[i] = rng.next_sym(0.30f);
    // Push even tokens above the threshold and odd tokens below it so both the
    // active and the bit-exact zero-touch branch are exercised.
    for (int m = 0; m < M; ++m) {
        const float bias = (m % 2 == 0) ? 0.20f : -0.20f;
        for (int r = 0; r < R; ++r) {
            float* row = raw.data() + (static_cast<size_t>(m) * R + r) * dim;
            for (int i = 0; i < dim; ++i) row[i] += bias * dirs[i];
        }
    }

    std::vector<uint16_t> hi;
    std::vector<uint8_t> lo;
    std::vector<float> decoded;
    fp24_quantize_plane(raw, hi, lo, decoded);
    const std::vector<uint16_t> hi_before = hi;
    const std::vector<uint8_t> lo_before = lo;

    std::vector<float> f32_out = decoded;
    apply_decensor_wide_res_cpu_f32(f32_out.data(), M, R, dim, dirs.data(), taus.data(), K, eff_s, tau_scale);
    apply_decensor_wide_res_fp24_cpu(hi.data(), lo.data(), M, R, dim, dirs.data(), taus.data(), K, eff_s, tau_scale);

    double max_abs = 0.0;
    bool bit_exact = true;
    double max_mag = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float got = decensor_fp24_to_fp32(hi[i], lo[i]);
        const double d = std::fabs(static_cast<double>(got) - static_cast<double>(f32_out[i]));
        if (d > max_abs) max_abs = d;
        if (std::fabs(static_cast<double>(f32_out[i])) > max_mag) max_mag = std::fabs(static_cast<double>(f32_out[i]));
        uint16_t eh = 0;
        uint8_t el = 0;
        decensor_fp32_to_fp24_rne(f32_out[i], eh, el);
        if (eh != hi[i] || el != lo[i]) bit_exact = false;
    }

    // Both branches must actually have been taken, or the test proves nothing.
    size_t changed_tokens = 0;
    size_t untouched_tokens = 0;
    const size_t tok_elems = static_cast<size_t>(R) * static_cast<size_t>(dim);
    for (int m = 0; m < M; ++m) {
        const size_t off = static_cast<size_t>(m) * tok_elems;
        const bool same_hi = std::memcmp(hi.data() + off, hi_before.data() + off, tok_elems * sizeof(uint16_t)) == 0;
        const bool same_lo = std::memcmp(lo.data() + off, lo_before.data() + off, tok_elems * sizeof(uint8_t)) == 0;
        if (same_hi && same_lo) ++untouched_tokens; else ++changed_tokens;
    }

    std::printf("  [info] wide-res FP24 parity: max_abs=%.3e  max|out|=%.3f  active_tokens=%zu  zero_touch_tokens=%zu\n",
                max_abs, max_mag, changed_tokens, untouched_tokens);
    check(changed_tokens > 0 && untouched_tokens > 0,
          "Wide-res FP24: both the active and the zero-touch branch are exercised");
    check(max_abs < 1e-5,
          "Wide-res FP24: max_abs vs FP32 wide-res decensor < 1e-5");
    check(bit_exact,
          "Wide-res FP24: output is bit-identical to encode(FP32 reference output)");
}

void test_wide_res_fp24_zero_touch_bit_exact() {
    using namespace hf::nemochonk;
    const int M = 3;
    const int R = 3;
    const int dim = 1024;
    const int K = 2;

    const std::vector<float> dirs = make_orthonormal_dirs(K, dim, 0x77770001u);
    // Threshold far above any achievable projection -> no token may be touched.
    const std::vector<float> taus(static_cast<size_t>(K), 1.0e6f);

    Rng32 rng(0x2468ACE0u);
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(dim);
    std::vector<float> raw(n, 0.0f);
    for (size_t i = 0; i < n; ++i) raw[i] = rng.next_sym(0.5f);

    std::vector<uint16_t> hi;
    std::vector<uint8_t> lo;
    std::vector<float> decoded;
    fp24_quantize_plane(raw, hi, lo, decoded);
    const std::vector<uint16_t> hi_before = hi;
    const std::vector<uint8_t> lo_before = lo;

    apply_decensor_wide_res_fp24_cpu(hi.data(), lo.data(), M, R, dim, dirs.data(), taus.data(), K, 1.0f, 1.0f);
    const bool untouched =
        std::memcmp(hi.data(), hi_before.data(), hi.size() * sizeof(uint16_t)) == 0 &&
        std::memcmp(lo.data(), lo_before.data(), lo.size()) == 0;
    check(untouched, "Wide-res FP24: below-threshold tokens stay bit-exact (memcmp == 0 on both planes)");

    // eff_strength <= 0 and K == 0 must also be complete no-ops.
    apply_decensor_wide_res_fp24_cpu(hi.data(), lo.data(), M, R, dim, dirs.data(), taus.data(), K, 0.0f, 1.0f);
    apply_decensor_wide_res_fp24_cpu(hi.data(), lo.data(), M, R, dim, dirs.data(), taus.data(), 0, 1.0f, 1.0f);
    apply_decensor_wide_res_fp24_cpu(nullptr, lo.data(), M, R, dim, dirs.data(), taus.data(), K, 1.0f, 1.0f);
    const bool still_untouched =
        std::memcmp(hi.data(), hi_before.data(), hi.size() * sizeof(uint16_t)) == 0 &&
        std::memcmp(lo.data(), lo_before.data(), lo.size()) == 0;
    check(still_untouched, "Wide-res FP24: disabled/degenerate arguments are complete no-ops");
}

// read_limit_m is what nemochonk_engine.cu:22448 passes: rows >= the limit are
// not part of the chunk yet and must not be read or written.
void test_wide_res_fp24_read_limit() {
    using namespace hf::nemochonk;
    const int M = 8;
    const int R = 3;
    const int dim = 1024;
    const int K = 1;
    const int limit = 5;

    const std::vector<float> dirs = make_orthonormal_dirs(K, dim, 0x31415926u);
    const std::vector<float> taus(static_cast<size_t>(K), 0.0f);

    Rng32 rng(0x0BADF00Du);
    const size_t tok_elems = static_cast<size_t>(R) * static_cast<size_t>(dim);
    const size_t n = static_cast<size_t>(M) * tok_elems;
    std::vector<float> raw(n, 0.0f);
    for (size_t i = 0; i < n; ++i) raw[i] = rng.next_sym(0.25f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            float* row = raw.data() + (static_cast<size_t>(m) * R + r) * dim;
            for (int i = 0; i < dim; ++i) row[i] += 0.25f * dirs[i]; // every token active
        }
    }

    std::vector<uint16_t> hi_full, hi_lim;
    std::vector<uint8_t> lo_full, lo_lim;
    std::vector<float> decoded;
    fp24_quantize_plane(raw, hi_full, lo_full, decoded);
    hi_lim = hi_full;
    lo_lim = lo_full;
    const std::vector<uint16_t> hi_before = hi_full;
    const std::vector<uint8_t> lo_before = lo_full;

    apply_decensor_wide_res_fp24_cpu(hi_full.data(), lo_full.data(), M, R, dim,
                                     dirs.data(), taus.data(), K, 0.5f, 1.0f, -1);
    apply_decensor_wide_res_fp24_cpu(hi_lim.data(), lo_lim.data(), M, R, dim,
                                     dirs.data(), taus.data(), K, 0.5f, 1.0f, limit);

    const size_t head = static_cast<size_t>(limit) * tok_elems;
    const bool head_matches =
        std::memcmp(hi_lim.data(), hi_full.data(), head * sizeof(uint16_t)) == 0 &&
        std::memcmp(lo_lim.data(), lo_full.data(), head) == 0;
    const size_t tail_off = head;
    const size_t tail = n - head;
    const bool tail_untouched =
        std::memcmp(hi_lim.data() + tail_off, hi_before.data() + tail_off, tail * sizeof(uint16_t)) == 0 &&
        std::memcmp(lo_lim.data() + tail_off, lo_before.data() + tail_off, tail) == 0;
    const bool full_run_changed_tail =
        std::memcmp(hi_full.data() + tail_off, hi_before.data() + tail_off, tail * sizeof(uint16_t)) != 0;

    check(head_matches, "Wide-res FP24 read_limit_m: rows [0, limit) match the unlimited run bit-for-bit");
    check(tail_untouched, "Wide-res FP24 read_limit_m: rows >= limit stay bit-exact untouched");
    check(full_run_changed_tail, "Wide-res FP24 read_limit_m: the unlimited run does modify those tail rows");

    // read_limit_m >= M behaves exactly like -1, and <= 0 is a no-op.
    std::vector<uint16_t> hi_big = hi_before;
    std::vector<uint8_t> lo_big = lo_before;
    apply_decensor_wide_res_fp24_cpu(hi_big.data(), lo_big.data(), M, R, dim,
                                     dirs.data(), taus.data(), K, 0.5f, 1.0f, M + 99);
    std::vector<uint16_t> hi_zero = hi_before;
    std::vector<uint8_t> lo_zero = lo_before;
    apply_decensor_wide_res_fp24_cpu(hi_zero.data(), lo_zero.data(), M, R, dim,
                                     dirs.data(), taus.data(), K, 0.5f, 1.0f, 0);
    check(std::memcmp(hi_big.data(), hi_full.data(), n * sizeof(uint16_t)) == 0 &&
          std::memcmp(lo_big.data(), lo_full.data(), n) == 0,
          "Wide-res FP24 read_limit_m: limit >= M is identical to limit == -1");
    check(std::memcmp(hi_zero.data(), hi_before.data(), n * sizeof(uint16_t)) == 0 &&
          std::memcmp(lo_zero.data(), lo_before.data(), n) == 0,
          "Wide-res FP24 read_limit_m: limit == 0 is a no-op");
}

// End-to-end quality check: an FP32 pipeline on un-quantized inputs vs the FP24
// pipeline. Unlike the parity test above this *does* include the input
// quantization error, so it bounds what switching the residual planes to FP24
// actually costs the decensor result.
void test_wide_res_fp24_end_to_end_quality() {
    using namespace hf::nemochonk;
    const int M = 4;
    const int R = 3;
    const int dim = 2048;
    const int K = 2;
    const float eff_s = 0.5f;

    const std::vector<float> dirs = make_orthonormal_dirs(K, dim, 0x0F0F1234u);
    const std::vector<float> taus(static_cast<size_t>(K), 0.0f);

    Rng32 rng(0xFEEDBEEFu);
    const size_t n = static_cast<size_t>(M) * static_cast<size_t>(R) * static_cast<size_t>(dim);
    std::vector<float> raw(n, 0.0f);
    for (size_t i = 0; i < n; ++i) raw[i] = rng.next_sym(0.25f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            float* row = raw.data() + (static_cast<size_t>(m) * R + r) * dim;
            for (int i = 0; i < dim; ++i) row[i] += 0.15f * dirs[i];
        }
    }

    std::vector<float> f32_out = raw;
    apply_decensor_wide_res_cpu_f32(f32_out.data(), M, R, dim, dirs.data(), taus.data(), K, eff_s, 1.0f);

    std::vector<uint16_t> hi;
    std::vector<uint8_t> lo;
    std::vector<float> decoded;
    fp24_quantize_plane(raw, hi, lo, decoded);
    apply_decensor_wide_res_fp24_cpu(hi.data(), lo.data(), M, R, dim, dirs.data(), taus.data(), K, eff_s, 1.0f);

    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float got = decensor_fp24_to_fp32(hi[i], lo[i]);
        const double d = std::fabs(static_cast<double>(got) - static_cast<double>(f32_out[i]));
        if (d > max_abs) max_abs = d;
    }
    std::printf("  [info] wide-res FP24 end-to-end (incl. input quantization): max_abs=%.3e\n", max_abs);
    check(max_abs < 1e-5, "Wide-res FP24: end-to-end max_abs vs an un-quantized FP32 pipeline < 1e-5");
}

} // namespace

int main() {
    const fs::path tmp_root = fs::temp_directory_path() / "test_nemochonk_decensor_cpu_tmp";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    test_load_valid_map(tmp_root);
    test_zero_touch_bit_exact();
    test_multirank_fp64_parity();
    test_strength_selection_and_block_skip(tmp_root);
    test_malformed_inputs(tmp_root);
    test_wide_res_3stream_parity();
    test_fp24_codec_roundtrip();
    test_wide_res_fp24_parity_vs_f32();
    test_wide_res_fp24_zero_touch_bit_exact();
    test_wide_res_fp24_read_limit();
    test_wide_res_fp24_end_to_end_quality();

    fs::remove_all(tmp_root, ec);

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
