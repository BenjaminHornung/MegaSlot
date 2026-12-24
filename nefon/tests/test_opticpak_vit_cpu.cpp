// Standalone CPU unit tests for OpticPak 756x756 ViT manifest validator,
// Opus Packet-#8 2x2 stroke-guard PDF patch pruner, and tiny-dim reference forward.
// Zero GPU dependency. Build with:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -fsanitize=address,undefined
//       -Inefon/include nefon/tests/test_opticpak_vit_cpu.cpp -o /tmp/test_opticpak_vit_cpu

#include "nemochonk_opticpak_vit.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace hf::nemochonk::opticpak;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_passed;                                                        \
        } else {                                                               \
            ++g_failed;                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        }                                                                      \
    } while (0)

const char* kRealMmprojPath =
    "/home/hornung/AI/nemochonk/models/Core-v6-NemoChonk-95B-REAP352-EXL3-2.675bpw/"
    "companion/opticpak_c2b_756/vision_mmproj_ema_bf16.safetensors";

std::vector<uint8_t> make_header_buf(const std::string& json) {
    const uint64_t len = static_cast<uint64_t>(json.size());
    std::vector<uint8_t> buf(8u + json.size());
    std::memcpy(buf.data(), &len, 8u);
    std::memcpy(buf.data() + 8u, json.data(), json.size());
    return buf;
}

bool read_real_header_prefix(const std::string& path,
                             std::string& out_json,
                             uint64_t& out_file_size) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const auto end_pos = f.tellg();
    if (end_pos < 8) return false;
    out_file_size = static_cast<uint64_t>(end_pos);
    f.seekg(0, std::ios::beg);
    uint64_t hlen = 0;
    if (!f.read(reinterpret_cast<char*>(&hlen), 8)) return false;
    if (hlen == 0 || hlen > kMaxSafetensorsHeader || hlen > out_file_size - 8) return false;
    out_json.resize(static_cast<size_t>(hlen));
    return static_cast<bool>(f.read(out_json.data(), static_cast<std::streamsize>(hlen)));
}

void replace_once(std::string& s, const std::string& from, const std::string& to) {
    const size_t pos = s.find(from);
    if (pos != std::string::npos) {
        s.replace(pos, from.size(), to);
    }
}

void test_real_mmproj_manifest() {
    OpticPakVitManifest manifest;
    VitManifestOptions opts;
    opts.require_exact_filesize = true;
    opts.enable_reentry_plan = true;

    const auto t0 = std::chrono::steady_clock::now();
    const LoadResult res = validate_vit_safetensors_header(kRealMmprojPath, manifest, opts);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK(res.ok, res.error.c_str());
    if (!res.ok) return;

    CHECK(manifest.valid, "manifest.valid must be true");
    CHECK(manifest.total_tensor_count() == 276ULL, "must verify 276/276 tensors");
    CHECK(manifest.file_size == 3339268144ULL, "file_size must match 3,339,268,144 B");
    CHECK(manifest.header_len == 36904ULL, "header_len must match 36,904 B");
    CHECK(manifest.format == "nemochonk_vision_mmproj_v1", "format tag mismatch");
    CHECK(manifest.mode == "detached_on_demand", "mode metadata mismatch");
    CHECK(manifest.trained_steps == 174ULL, "trained_steps must be 174");
    CHECK(std::fabs(manifest.ema_decay - 0.99) < 1e-6, "ema_decay must be 0.99");
    CHECK(manifest.non_layer_bytes() == kVitNonLayerBytesBf16, "non-layer bytes must be 67,428,352 B");

    bool all_layers_ok = true;
    for (uint32_t l = 0; l < kNumVitLayers; ++l) {
        const auto& sl = manifest.layers[l];
        if (sl.layer_idx != l || !sl.contiguous || sl.byte_size != kVitLayerBytesBf16) {
            all_layers_ok = false;
        }
        if (sl.file_offset_end > manifest.file_size ||
            sl.file_offset_begin < manifest.payload_offset) {
            all_layers_ok = false;
        }
    }
    CHECK(all_layers_ok, "all 30 ViT layers must be contiguous 104.01 MiB slices in bounds");

    CHECK(manifest.stream_plan.num_layers == 30u, "stream_plan must have 30 layers");
    CHECK(manifest.stream_plan.num_slots == 2u, "stream_plan must use 2 ping-pong slots");
    CHECK(manifest.stream_plan.slot_buffer_bytes == 218120192ULL,
          "double-buffer plan must be 218,120,192 B (208.02 MiB)");
    CHECK(manifest.stream_plan.within_vram_cap, "double-buffer plan must fit <= 212 MiB cap");
    CHECK(manifest.stream_plan.schedule.size() == 30u, "stream schedule must have 30 events");
    CHECK(manifest.stream_plan.schedule.back().apply_reentry_after,
          "final layer must flag apply_reentry_after when enable_reentry_plan=true");

    std::printf("[INFO] Real 276-tensor header validated in %.3f ms (0 B payload read), "
                "30x104.01 MiB layers, ping-pong=%.2f MiB <= 212 MiB cap\n",
                elapsed_ms,
                static_cast<double>(manifest.stream_plan.slot_buffer_bytes) / (1024.0 * 1024.0));
}

void test_fail_closed_header_rejections() {
    std::string orig_json;
    uint64_t fsize = 0;
    const bool got = read_real_header_prefix(kRealMmprojPath, orig_json, fsize);
    CHECK(got, "must read real header prefix for mutation tests");
    if (!got) return;

    OpticPakVitManifest m;

    // 1. Truncated file size (1 byte short).
    {
        auto buf = make_header_buf(orig_json);
        auto r = parse_vit_manifest_from_header_bytes(buf.data(), buf.size(), fsize - 1ULL, m);
        CHECK(!r.ok && !m.valid, "must reject truncated file size");
    }

    // 2. Bad format tag.
    {
        std::string bad = orig_json;
        replace_once(bad, "nemochonk_vision_mmproj_v1", "wrong_format_v0");
        auto buf = make_header_buf(bad);
        auto r = parse_vit_manifest_from_header_bytes(buf.data(), buf.size(), fsize, m);
        CHECK(!r.ok && !m.valid, "must reject wrong format tag");
    }

    // 3. Missing tensor (drop vision_encoder.ln_pre.weight entry).
    {
        std::string bad = orig_json;
        const std::string key = "\"vision_encoder.ln_pre.weight\":";
        const size_t kpos = bad.find(key);
        CHECK(kpos != std::string::npos, "sanity: ln_pre key present");
        if (kpos != std::string::npos) {
            const size_t close = bad.find("},", kpos);
            CHECK(close != std::string::npos, "sanity: ln_pre entry terminator present");
            if (close != std::string::npos) {
                bad.erase(kpos, (close + 2) - kpos);
                auto buf = make_header_buf(bad);
                auto r = parse_vit_manifest_from_header_bytes(buf.data(), buf.size(), fsize, m);
                CHECK(!r.ok && !m.valid, "must reject missing tensor (275/276)");
            }
        }
    }

    // 4. Bad shape ([2048,8192] -> [2048,8191]).
    {
        std::string bad = orig_json;
        replace_once(bad, "[2048,8192]", "[2048,8191]");
        auto buf = make_header_buf(bad);
        auto r = parse_vit_manifest_from_header_bytes(buf.data(), buf.size(), fsize, m);
        CHECK(!r.ok && !m.valid, "must reject bad tensor shape");
    }

    // 5. Wrong dtype (BF16 -> F32).
    {
        std::string bad = orig_json;
        replace_once(bad, "\"dtype\":\"BF16\"", "\"dtype\":\"F32\"");
        auto buf = make_header_buf(bad);
        auto r = parse_vit_manifest_from_header_bytes(buf.data(), buf.size(), fsize, m);
        CHECK(!r.ok && !m.valid, "must reject non-BF16 dtype");
    }

    // 6. Overlapping offset (pre_mm_projector_norm starts before patch_merger ends).
    {
        std::string bad = orig_json;
        replace_once(bad, "[33554432,33558528]", "[33554430,33558526]");
        auto buf = make_header_buf(bad);
        auto r = parse_vit_manifest_from_header_bytes(buf.data(), buf.size(), fsize, m);
        CHECK(!r.ok && !m.valid, "must reject overlapping offset");
    }

    // 7. Prefix buffer shorter than declared header_len.
    {
        auto buf = make_header_buf(orig_json);
        auto r = parse_vit_manifest_from_header_bytes(buf.data(), 64u, fsize, m);
        CHECK(!r.ok && !m.valid, "must reject truncated header prefix");
    }
}

void draw_rect_chw(std::vector<float>& img,
                   uint32_t H,
                   uint32_t W,
                   uint32_t y0,
                   uint32_t x0,
                   uint32_t h,
                   uint32_t w,
                   float val) {
    const size_t plane = static_cast<size_t>(H) * W;
    for (uint32_t c = 0; c < 3u; ++c) {
        for (uint32_t y = y0; y < y0 + h && y < H; ++y) {
            for (uint32_t x = x0; x < x0 + w && x < W; ++x) {
                img[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * W + x] = val;
            }
        }
    }
}

void test_pdf_patch_pruner() {
    constexpr uint32_t kSize = 756u;  // 54 x 54 = 2916 patches
    constexpr uint32_t kP = 14u;
    constexpr uint32_t kGrid = kSize / kP;  // 54

    // Pure white PDF page (RGB = 1.0).
    std::vector<float> page(3u * kSize * kSize, 1.0f);

    // Dense text lines inside a compact central block (rows 10..17, cols 10..29 -> ~160 patches).
    for (uint32_t pr = 10u; pr < 18u; ++pr) {
        for (uint32_t pc = 10u; pc < 30u; ++pc) {
            const uint32_t y = pr * kP + 3u;
            const uint32_t x = pc * kP + 1u;
            draw_rect_chw(page, kSize, kSize, y, x, 2u, 11u, 0.08f);
            draw_rect_chw(page, kSize, kSize, y + 6u, x + 1u, 1u, 10u, 0.12f);
        }
    }

    // Isolated pure-black 2x2 decimal point '.' at patch (row=40, col=42).
    const uint32_t dot_r = 40u, dot_c = 42u;
    draw_rect_chw(page, kSize, kSize, dot_r * kP + 6u, dot_c * kP + 6u, 2u, 2u, 0.0f);

    // Isolated faint antialiased 2x2 gray dot at patch (row=45, col=8), luma=0.65.
    const uint32_t faint_r = 45u, faint_c = 8u;
    draw_rect_chw(page, kSize, kSize, faint_r * kP + 5u, faint_c * kP + 7u, 2u, 2u, 0.65f);

    PdfPruneResult res;
    const bool ok = prune_pdf_patches_2x2_stroke_guard(page.data(), 3u, kSize, kSize, res);
    CHECK(ok, "prune_pdf_patches_2x2_stroke_guard must succeed");
    CHECK(res.grid_h == kGrid && res.grid_w == kGrid, "grid must be 54x54");
    CHECK(res.total_patches == 2916u, "total patches must be 2916");
    CHECK(res.prune_ratio >= 0.70f, "must prune >= 70% blank margin patches");

    const uint32_t dot_idx = dot_r * kGrid + dot_c;
    const uint32_t faint_idx = faint_r * kGrid + faint_c;
    CHECK(res.keep_mask[dot_idx] == 1u, "isolated 2x2 black decimal point MUST be kept");
    CHECK(res.keep_mask[faint_idx] == 1u, "isolated 2x2 faint gray dot MUST be kept");

    bool found_dot = false;
    bool found_faint = false;
    bool coords_valid = true;
    bool pixels_match = true;
    const size_t plane = static_cast<size_t>(kSize) * kSize;
    const size_t patch_stride = 3u * kP * kP;

    for (size_t i = 0; i < res.kept_coords.size(); ++i) {
        const auto& c = res.kept_coords[i];
        if (c.row >= kGrid || c.col >= kGrid || c.orig_index != c.row * kGrid + c.col) {
            coords_valid = false;
        }
        if (c.row == dot_r && c.col == dot_c && c.kept_by_dot_guard) found_dot = true;
        if (c.row == faint_r && c.col == faint_c && c.kept_by_dot_guard) found_faint = true;

        // Verify packed patch pixels match source patch exactly.
        const float* p = res.kept_patches_rgb.data() + i * patch_stride;
        for (uint32_t dy = 0; dy < kP; ++dy) {
            for (uint32_t dx = 0; dx < kP; ++dx) {
                const float src_r = page[(c.row * kP + dy) * kSize + (c.col * kP + dx)];
                const float src_b = page[2u * plane + (c.row * kP + dy) * kSize + (c.col * kP + dx)];
                if (p[dy * kP + dx] != src_r ||
                    p[2u * kP * kP + dy * kP + dx] != src_b) {
                    pixels_match = false;
                }
            }
        }
    }
    CHECK(found_dot, "dot coordinate (40, 42) must be present with kept_by_dot_guard=true");
    CHECK(found_faint, "faint dot coordinate (45, 8) must be present with kept_by_dot_guard=true");
    CHECK(coords_valid, "all kept_coords must preserve exact original (row, col) and orig_index");
    CHECK(pixels_match, "packed kept_patches_rgb must match original pixels exactly");

    // Verify 2x2 merge alignment mode keeps full 4-patch tiles.
    PdfPruneConfig aligned_cfg;
    aligned_cfg.align_to_2x2_merge = true;
    PdfPruneResult aligned_res;
    CHECK(prune_pdf_patches_2x2_stroke_guard(page.data(), 3u, kSize, kSize, aligned_res, aligned_cfg),
          "aligned prune must succeed");
    CHECK((aligned_res.kept_patches % 4u) == 0u,
          "align_to_2x2_merge must keep multiples of 4 patches");
    CHECK(aligned_res.keep_mask[dot_idx] == 1u, "aligned mode must keep decimal point");

    std::printf("[INFO] PDF pruner 756x756 (54x54=%u): kept=%u, pruned=%u (%.2f%% pruned), "
                "dot_guard_kept=%u, aligned_kept=%u\n",
                res.total_patches, res.kept_patches, res.pruned_patches,
                res.prune_ratio * 100.0f, res.dot_guard_kept, aligned_res.kept_patches);
}

std::vector<float> det_vec(size_t n, float scale, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        v[i] = u * scale;
    }
    return v;
}

void test_vit_block_and_projector_ref() {
    VitRefConfig cfg;
    cfg.hidden_dim = 16u;
    cfg.intermediate_dim = 32u;
    cfg.num_heads = 4u;
    cfg.head_dim = 4u;
    cfg.spatial_merge_size = 2u;
    cfg.adapter_hidden_dim = 24u;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.gelu_tanh_approx = true;

    VitBlockWeightsF32 w;
    w.attn_norm.assign(cfg.hidden_dim, 1.0f);
    w.ffn_norm.assign(cfg.hidden_dim, 1.0f);
    w.wq = det_vec(16u * 16u, 0.15f, 1u);
    w.wk = det_vec(16u * 16u, 0.15f, 2u);
    w.wv = det_vec(16u * 16u, 0.15f, 3u);
    w.wo = det_vec(16u * 16u, 0.15f, 4u);
    w.w1 = det_vec(32u * 16u, 0.12f, 5u);
    w.w2 = det_vec(16u * 32u, 0.12f, 6u);
    w.w3 = det_vec(32u * 16u, 0.12f, 7u);

    // 4x4 grid = 16 tokens with distinct (row, col).
    constexpr uint32_t kG = 4u;
    constexpr size_t kN = kG * kG;
    std::vector<PatchCoord> coords(kN);
    for (uint32_t r = 0; r < kG; ++r) {
        for (uint32_t c = 0; c < kG; ++c) {
            const size_t idx = static_cast<size_t>(r) * kG + c;
            coords[idx].row = r;
            coords[idx].col = c;
            coords[idx].orig_index = static_cast<uint32_t>(idx);
        }
    }

    const std::vector<float> x_in = det_vec(kN * cfg.hidden_dim, 0.5f, 11u);
    std::vector<float> x_out(kN * cfg.hidden_dim, 0.0f);

    CHECK(run_vit_block_cpu_ref(cfg, w, x_in.data(), coords.data(), kN, x_out.data()),
          "run_vit_block_cpu_ref must succeed");

    bool all_finite = true;
    double max_diff_from_in = 0.0;
    for (size_t i = 0; i < x_out.size(); ++i) {
        if (!std::isfinite(x_out[i])) all_finite = false;
        const double d = std::fabs(static_cast<double>(x_out[i]) - static_cast<double>(x_in[i]));
        if (d > max_diff_from_in) max_diff_from_in = d;
    }
    CHECK(all_finite, "ViT block outputs must all be finite");
    CHECK(max_diff_from_in > 1e-3, "ViT block must transform input meaningfully");

    // 2D RoPE sensitivity check: moving token 0 from (0,0) to (3,3) must change output.
    std::vector<PatchCoord> coords_moved = coords;
    coords_moved[0].row = 3u;
    coords_moved[0].col = 3u;
    std::vector<float> x_out_moved(kN * cfg.hidden_dim, 0.0f);
    CHECK(run_vit_block_cpu_ref(cfg, w, x_in.data(), coords_moved.data(), kN, x_out_moved.data()),
          "moved-coord ViT block must succeed");
    double rope_diff = 0.0;
    for (size_t i = 0; i < x_out.size(); ++i) {
        rope_diff += std::fabs(static_cast<double>(x_out[i]) - static_cast<double>(x_out_moved[i]));
    }
    CHECK(rope_diff > 1e-4, "2D RoPE must be sensitive to original (row, col) coordinates");

    // Pruned subset forward check (e.g. 3 sparse tokens preserving non-zero coordinates).
    std::vector<PatchCoord> sparse_coords = {coords[2], coords[9], coords[15]};
    std::vector<float> sparse_in(3u * cfg.hidden_dim);
    std::memcpy(sparse_in.data(), x_in.data() + 2u * 16u, 16u * sizeof(float));
    std::memcpy(sparse_in.data() + 16u, x_in.data() + 9u * 16u, 16u * sizeof(float));
    std::memcpy(sparse_in.data() + 32u, x_in.data() + 15u * 16u, 16u * sizeof(float));
    std::vector<float> sparse_out(3u * cfg.hidden_dim, 0.0f);
    CHECK(run_vit_block_cpu_ref(cfg, w, sparse_in.data(), sparse_coords.data(), 3u, sparse_out.data()),
          "sparse pruned ViT block must succeed");

    // Patch merger + pre_mm_projector_norm + vision_language_adapter (GELU tanh).
    ProjectorWeightsF32 proj;
    proj.merging_layer = det_vec(16u * 64u, 0.1f, 21u);
    proj.pre_mm_projector_norm.assign(16u, 1.0f);
    proj.adapter_w_in = det_vec(24u * 16u, 0.15f, 22u);
    proj.adapter_w_out = det_vec(24u * 24u, 0.12f, 23u);

    std::vector<float> merged_no_reentry;
    uint32_t mh = 0, mw = 0;
    CHECK(run_patch_merger_projector_cpu_ref(
              cfg, proj, x_out.data(), kG, kG, merged_no_reentry, mh, mw),
          "projector forward (no reentry) must succeed");
    CHECK(mh == 2u && mw == 2u, "4x4 grid with 2x2 merge must yield 2x2");
    CHECK(merged_no_reentry.size() == 4u * 24u, "projector output shape must be [4, 24]");

    // Active Layer 30 -> 22 re-entry hook test.
    OpticPakReentryWeights reentry;
    reentry.hidden_dim = 16u;
    reentry.rank = 4u;
    reentry.down_f32 = det_vec(4u * 16u, 0.2f, 31u);
    reentry.up_f32 = det_vec(16u * 4u, 0.2f, 32u);
    reentry.mu_f32 = det_vec(16u, 0.1f, 33u);
    reentry.loaded = true;

    std::vector<float> merged_alpha0;
    CHECK(run_patch_merger_projector_cpu_ref(
              cfg, proj, x_out.data(), kG, kG, merged_alpha0, mh, mw, &reentry, 0.0f),
          "projector forward (reentry alpha=0) must succeed");
    CHECK(merged_alpha0 == merged_no_reentry,
          "reentry alpha=0 must match dormant path bit-for-bit");

    std::vector<float> merged_alpha1;
    CHECK(run_patch_merger_projector_cpu_ref(
              cfg, proj, x_out.data(), kG, kG, merged_alpha1, mh, mw, &reentry, 1.0f),
          "projector forward (reentry alpha=1) must succeed");
    double reentry_diff = 0.0;
    bool proj_finite = true;
    for (size_t i = 0; i < merged_alpha1.size(); ++i) {
        if (!std::isfinite(merged_alpha1[i])) proj_finite = false;
        reentry_diff += std::fabs(
            static_cast<double>(merged_alpha1[i]) - static_cast<double>(merged_no_reentry[i]));
    }
    CHECK(proj_finite, "projector+reentry outputs must all be finite");
    CHECK(reentry_diff > 1e-3, "active reentry hook must modify projected output");

    // Odd grid size must fail closed for 2x2 merge.
    std::vector<float> bad_out;
    CHECK(!run_patch_merger_projector_cpu_ref(cfg, proj, x_out.data(), 3u, 4u, bad_out, mh, mw),
          "odd grid_h must fail closed in 2x2 patch merger");
}

}  // namespace

int main() {
    test_real_mmproj_manifest();
    test_fail_closed_header_rejections();
    test_pdf_patch_pruner();
    test_vit_block_and_projector_ref();

    std::printf("RESULT: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
